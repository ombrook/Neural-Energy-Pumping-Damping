import torch
import torch.nn as nn
from torchdiffeq import odeint

import numpy as np
import os
import wandb
import matplotlib.pyplot as plt

# Import the architecture and the physics model
# (Assumes your controller handles dim_xl=0 gracefully as discussed)
from EPDController import RadialController
from Model_InvPend import InvertedPendulumSystem

def pretrain_matching_conditions(system, controller, optimizer, steps=1000, device='cuda'):
    print("--- Phase 0: Pre-training Matching Conditions (Static) ---")
    system.train()
    
    for step in range(steps):
        optimizer.zero_grad()
        
        # Broad static scatter to warm up the landscape (mostly around upright position)
        theta_random = (torch.rand(256, 1, device=device) * np.pi) - (np.pi / 2.0)
        omega_random = (torch.rand(256, 1, device=device) * 4.0) - 2.0
        x_random = torch.cat([theta_random, omega_random], dim=1)
        
        dHddx = system._compute_Hd_grad(x_random)
        _, eta, u = system._controlled_dynamics(x_random, dHddx)
        
        # For the pendulum, eta is just the unactuated residual (1D)
        loss_eta = torch.mean(eta ** 2)
        loss_u = torch.mean(u ** 2)
        
        loss = loss_eta + 0.01 * loss_u
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), max_norm=1.0)
        optimizer.step()
        
        if step % 200 == 0:
            print(f"Pretrain Step {step:04d} | Loss Eta: {loss_eta.item():.6f} | Loss U: {loss_u.item():.6f}")

def train_pendulum():
    config = {
        "epochs": 500,
        "batch_size": 32,    # Run 32 trajectories simultaneously for stable gradients
        "lr": 1e-3,
        "gamma": 0.995,
        "h_dim": 128,
        "t_max": 15.0,      # Pendulum oscillations are slightly slower, need enough time
        "t_steps": 400,
        "theta_star": 0.25 * np.pi,  # The desired rocking amplitude (e.g., 45 degrees)
        "lambda_eta": 10.0, 
        "lambda_u": 0.0,   
        "lambda_track": 2.0,
        "track_tail_fraction": 0.3 # Look at the last 30% of the trajectory
    }
    
    wandb.init(project="EPD_Inverted_Pendulum", 
               name="Run 2", 
               config=config)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Arbitrary target energy (the NN will scale M_NN to make this match theta_star)
    target_energy = 0.5 
    
    controller = RadialController(
        state_dim=2, 
        dim_xl=0,            # NO regulated partition!
        target_energy=target_energy, 
        xp_eq=[0.0, 0.0],    # Centered exactly at upright equilibrium
        xl_eq=None,          # No xl
        h_dim=config["h_dim"], 
        lr=config["lr"], 
        gamma=config["gamma"],
        device=device
    )
    
    system = InvertedPendulumSystem(
        controller=controller, 
        batch_size=config["batch_size"], 
        device=device
    )

    # pretrain_matching_conditions(
    #     system, controller, controller.optimizer, 
    #     steps=1000, device=device
    # )

    print("\n--- Phase 1: Dynamic ODE Training ---")
    t_span = torch.linspace(0, config["t_max"], config["t_steps"]).to(device)
    
    best_loss = float('inf')
    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(config["epochs"]):
        controller.optimizer.zero_grad()
        
        b_size = config["batch_size"]
        
        # STRICT INITIALIZATION RANGE: Between 0.1*pi and 0.3*pi, with omega = 0
        theta_0 = torch.rand(b_size, 1, device=device) * (0.2 * np.pi) + (0.1 * np.pi)
        
        # Add a 50% chance to flip to the negative side so it learns symmetric behavior
        flip_mask = (torch.rand(b_size, 1, device=device) > 0.5).float() * 2.0 - 1.0
        theta_0 = theta_0 * flip_mask
        
        omega_0 = torch.zeros(b_size, 1, device=device)
        x0 = torch.cat([theta_0, omega_0], dim=1)
        
        system.eta_list = []
        system.u_list = []

        # x_traj shape: (Time_steps, batch_size, 2)
        x_traj = odeint(system, x0, t_span, method='rk4') 
        
        # Compute Physics Residual globally
        x_flat = x_traj.view(-1, 2) 
        dHddx_flat = system._compute_Hd_grad(x_flat)
        _, eta_flat, u_flat = system._controlled_dynamics(x_flat, dHddx_flat)
        
        loss_eta = torch.mean(eta_flat ** 2)
        loss_u = torch.mean(u_flat ** 2)

        # --- Amplitude Tracking Loss (Computed ONLY on the steady-state tail) ---
        tail_steps = int(config["t_steps"] * config["track_tail_fraction"])
        x_tail = x_traj[-tail_steps:, :, :]
        
        # Isolate the theta (angle) states over the tail window
        theta_tail = x_tail[:, :, 0] # Shape: (tail_steps, batch_size)
        
        # Find the peak amplitude reached by each trajectory in the batch
        # torch.max returns a tuple (values, indices), we take [0] for values
        peak_amplitudes = torch.max(torch.abs(theta_tail), dim=0)[0] 
        
        # Penalize deviation from the target amplitude (theta_star)
        loss_track = torch.mean((peak_amplitudes - config["theta_star"]) ** 2)
        
        total_loss = (config["lambda_eta"] * loss_eta) + (config["lambda_u"] * loss_u) + (config["lambda_track"] * loss_track)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(controller.parameters(), max_norm=1.0)
        controller.optimizer.step()
        
        if controller.scheduler:
            controller.scheduler.step()

        wandb.log({
            "epoch": epoch,
            "loss_total": total_loss.item(),
            "loss_eta": loss_eta.item(),
            "loss_track": loss_track.item(),
            "loss_u": loss_u.item(),
            "lr": controller.optimizer.param_groups[0]['lr']
        })

        if epoch % 10 == 0:
            print(f"Epoch {epoch:04d} | Total: {total_loss.item():.4f} | Eta: {loss_eta.item():.4f} | Track: {loss_track.item():.4f}")

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            controller.save("Inv_Pend_best", save_dir)
            
        if epoch % 20 == 0:
            _plot_trajectory(x_traj.detach().cpu().numpy(), config["theta_star"], epoch)

def _plot_trajectory(x_traj, theta_star, epoch):
    os.makedirs("plots", exist_ok=True)
    # Plot the first trajectory in the batch
    x = x_traj[:, 0, :]
    theta, omega = x[:, 0], x[:, 1]
    time_steps = np.arange(len(theta))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Phase Portrait
    ax1.plot(theta, omega, label='Pendulum Phase Trajectory', color='blue')
    ax1.axvline(theta_star, color='r', linestyle='--', alpha=0.5, label='$\pm \\theta_*$ (Target Limits)')
    ax1.axvline(-theta_star, color='r', linestyle='--', alpha=0.5)
    ax1.plot(0, 0, 'go', markersize=8, label='Upright Equilibrium')
    ax1.set_title("Phase Portrait ($\\theta$ vs $\\omega$)")
    ax1.set_xlabel("Angle $\\theta$ (rad)")
    ax1.set_ylabel("Velocity $\\omega$ (rad/s)")
    ax1.legend()
    
    # Plot 2: Time Series
    ax2.plot(time_steps, theta, label='Angle ($\\theta$)', color='purple')
    ax2.axhline(theta_star, color='r', linestyle='--')
    ax2.axhline(-theta_star, color='r', linestyle='--')
    ax2.set_title("Angle over Time")
    ax2.set_xlabel("Time Step")
    ax2.set_ylabel("Angle $\\theta$ (rad)")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(f"plots/epoch_{epoch}.png")
    plt.close()

if __name__ == "__main__":
    train_pendulum()