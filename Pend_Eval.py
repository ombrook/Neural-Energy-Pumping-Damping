import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
from torchdiffeq import odeint

# Import our custom architecture and pendulum physics model
from EPDController import RadialController
from Model_InvPend import InvertedPendulumSystem

def evaluate_and_plot_pendulum():
    # --- 1. Configuration (Must perfectly match Train_Pend_Batch.py!) ---
    theta_star = 0.25 * np.pi  # Target amplitude (45 degrees)
    target_energy = 0.5        # Arbitrary target energy from training
    h_dim = 128
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Evaluating on device: {device}")

    # --- 2. Initialize Architecture and Physics ---
    controller = RadialController(
        state_dim=2, 
        dim_xl=0,             # No regulated partition for this pendulum model
        target_energy=target_energy, 
        xp_eq=[0.0, 0.0],     # Upright equilibrium
        xl_eq=None,
        h_dim=h_dim, 
        device=device
    )
    
    # Load the trained weights
    try:
        controller.load("Inv_Pend_best", "checkpoints")
    except FileNotFoundError:
        print("Error: Could not find 'checkpoints/Inv_Pend_best.pth'.")
        print("Please ensure you have run the training script first!")
        return
    
    # Put controller in evaluation mode
    controller.eval()

    system = InvertedPendulumSystem(
        controller=controller, 
        batch_size=1, 
        device=device
    )
    system.eval()

    # --- 3. Simulate the Trajectory ---
    print("Simulating closed-loop dynamics...")
    
    # Start the pendulum from an offset angle (e.g., 0.1*pi) with zero velocity
    # x0 = torch.tensor([[0.1 * np.pi, 0.0]], device=device)
    x0 = torch.tensor([[np.pi , 0.01]], device=device)  # More challenging start
    
    t_max = 80.0  # Pendulum dynamics are slower, 30 seconds gives a good view
    t_steps = 1000*2
    t_span = torch.linspace(0, t_max, t_steps).to(device)

    with torch.no_grad():
        # Integrate dynamics using the trained network
        x_traj = odeint(system, x0, t_span, method='rk4')
    
    # Convert to numpy for plotting
    x_traj_np = x_traj.cpu().numpy()[:, 0, :] # Shape: (Time, State)
    t_np = t_span.cpu().numpy()
    
    theta = x_traj_np[:, 0]
    omega = x_traj_np[:, 1]

    # --- 4. Plotting ---
    print("Generating plots...")
    os.makedirs("evaluation_plots", exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Phase Portrait (Theta vs Omega)
    ax1.plot(theta, omega, label='Pendulum Phase Trajectory', color='blue', linewidth=2)
    
    # Draw the target amplitude bounds
    ax1.axvline(theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Target Limits ($\pm \\theta_*$)')
    ax1.axvline(-theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    # Mark the start point and equilibrium
    ax1.plot(theta[0], omega[0], 'go', markersize=8, label='Start Point')
    ax1.plot(0, 0, 'ko', markersize=6, label='Upright Equilibrium')
    
    ax1.set_title("Phase Portrait ($\\theta$ vs $\\omega$)")
    ax1.set_xlabel("Angle $\\theta$ (rad)")
    ax1.set_ylabel("Velocity $\\omega$ (rad/s)")
    ax1.grid(True)
    ax1.legend()

    # Plot 2: Time Series (Theta over Time)
    ax2.plot(t_np, theta, label='Pendulum Angle ($\\theta$)', color='purple', linewidth=2)
    
    # Draw the target amplitude bounds
    ax2.axhline(theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Target Amplitude')
    ax2.axhline(-theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax2.set_title("Pendulum Angle vs. Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Angle $\\theta$ (rad)")
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plot_path = "evaluation_plots/pendulum_rocking_orbit.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Plot successfully saved to: {plot_path}")
    plt.show()


    # fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    # labels = ["$(0.1\pi, 0)$", "$(0.3\pi, 0)$"]
    # colors = ['#1f77b4', '#ff7f0e'] # Standard Blue and Orange

   
    # # Top-Left: Phase Portrait
    # axs[0, 0].plot(theta[:, 1], omega[:, 1], label=labels[1], color=colors[1], linewidth=2)
    
    # # Top-Right: Control Input (u)
    # axs[0, 1].plot(t_np, u_traj[:, 1], label=labels[1], color=colors[1], linewidth=2)
    
    # # Bottom-Left: Hamiltonian (Hp)
    # axs[1, 0].plot(t_np, Hp_traj[:, 1], label=labels[1], color=colors[1], linewidth=2)
    
    # # Bottom-Right: Damping Matrix R22
    # # (Note: we plot -R22 to match the visual direction of the paper's graph if necessary, 
    # # but plotting raw R22 is better to verify it stays non-negative/goes to 0)
    # axs[1, 1].plot(t_np, R22_traj[:, 1], label=labels[1], color=colors[1], linewidth=2)

    # # --- Formatting Top Left ---
    # axs[0, 0].set_xlabel('$\\theta$ [rad]', fontsize=12)
    # axs[0, 0].set_ylabel('$\omega$ [rad/s]', fontsize=12)
    # axs[0, 0].set_xlim([-1, 1])
    # axs[0, 0].set_ylim([-1, 1])
    # axs[0, 0].grid(True)
    # axs[0, 0].axvline(theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Target Limits ($\pm \\theta_*$)')
    # axs[0, 0].axvline(-theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7)

    # # --- Formatting Top Right ---
    # axs[0, 1].set_xlabel('time [s]', fontsize=12)
    # axs[0, 1].set_ylabel('$u$ [m/s$^2$]', fontsize=12)
    # axs[0, 1].grid(True)
    
    # # --- Formatting Bottom Left ---
    # axs[1, 0].set_xlabel('time [s]', fontsize=12)
    # axs[1, 0].set_ylabel('$H_p$', fontsize=12)
    # # Mark our target energy
    # axs[1, 0].axhline(target_energy, color='k', linestyle='--', alpha=0.5, label='Target Energy ($H_p^*$)')
    # axs[1, 0].grid(True)

    # # --- Formatting Bottom Right ---
    # axs[1, 1].set_xlabel('time [s]', fontsize=12)
    # axs[1, 1].set_ylabel('$\mathcal{R}_{22}(x)$', fontsize=12)
    # axs[1, 1].grid(True)
    # axs[1, 1].legend(loc='lower right', fontsize=12)

    # plt.tight_layout()
    # plot_path = "evaluation_plots/generalised.png"
    # plt.savefig(plot_path, dpi=300)
    # print(f"Plot successfully saved to: {plot_path}")
    # plt.show()



# if __name__ == "__main__":
#     evaluate_and_plot_pendulum()

def animate_pendulum(theta, omega, theta_star, t_np, save_path="evaluation_plots/pendulum_swingup.gif"):
    """
    Creates a side-by-side animation of the physical pendulum and its phase portrait.
    """
    print("Generating animation... This might take a minute...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # --- Setup Physical Pendulum Axis ---
    L = 1.0  # Pendulum length for visualization
    ax1.set_xlim(-1.5 * L, 1.5 * L)
    ax1.set_ylim(-1.5 * L, 1.5 * L)
    ax1.set_aspect('equal')
    ax1.grid(True)
    ax1.set_title("Physical Pendulum (0 = Upright)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    
    # Draw the target amplitude bounds as faded red lines
    ax1.plot([0, L * np.sin(theta_star)], [0, L * np.cos(theta_star)], 'r--', alpha=0.5, lw=2)
    ax1.plot([0, L * np.sin(-theta_star)], [0, L * np.cos(-theta_star)], 'r--', alpha=0.5, lw=2)
    
    # Initialization of pendulum elements
    line_pend, = ax1.plot([], [], 'o-', lw=4, markersize=12, color='#1f77b4') # Rod and Bob
    pivot, = ax1.plot([0], [0], 'ko', markersize=6) # Pivot Point
    
    # --- Setup Phase Portrait Axis ---
    ax2.set_xlim(np.min(theta) - 0.2, np.max(theta) + 0.2)
    ax2.set_ylim(np.min(omega) - 0.5, np.max(omega) + 0.5)
    ax2.grid(True)
    ax2.set_title("Phase Portrait ($\\theta$ vs $\\omega$)")
    ax2.set_xlabel("Angle $\\theta$ (rad)")
    ax2.set_ylabel("Velocity $\\omega$ (rad/s)")
    
    # Target boundaries
    ax2.axvline(theta_star, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(-theta_star, color='red', linestyle='--', alpha=0.5)
    
    # Initialization of phase portrait elements
    line_phase, = ax2.plot([], [], '-', color='#1f77b4', alpha=0.6, lw=2) # The trail
    dot_phase, = ax2.plot([], [], 'ro', markersize=8) # The current state dot

    # --- Precompute Kinematics ---
    # theta=0 is upright (y=L), theta=pi is downright (y=-L)
    x_pend = L * np.sin(theta)
    y_pend = L * np.cos(theta)
    
    # Subsample frames to make the animation render faster (e.g., target 30-60 FPS)
    # The ODE solver generates a lot of steps, we don't need all of them for a smooth video.
    total_frames = len(t_np)
    step = max(1, total_frames // 300) 
    frame_indices = np.arange(0, total_frames, step)

    def init():
        line_pend.set_data([], [])
        line_phase.set_data([], [])
        dot_phase.set_data([], [])
        return line_pend, line_phase, dot_phase

    def update(frame_idx):
        # Update Physical Pendulum
        line_pend.set_data([0, x_pend[frame_idx]], [0, y_pend[frame_idx]])
        
        # Update Phase Portrait (draw trail up to current frame)
        line_phase.set_data(theta[:frame_idx], omega[:frame_idx])
        dot_phase.set_data([theta[frame_idx]], [omega[frame_idx]])
        
        return line_pend, line_phase, dot_phase

    # Calculate real-time interval between frames
    dt_ms = (t_np[step] - t_np[0]) * 1000 
    
    ani = animation.FuncAnimation(
        fig, update, frames=frame_indices, 
        init_func=init, blit=True, interval=dt_ms
    )
    
    # Save as GIF using pillow (built-in to most python environments, doesn't require ffmpeg)
    ani.save(save_path, writer='pillow', fps=int(1000/dt_ms))
    print(f"Animation successfully saved to: {save_path}")
    
    # Show the interactive plot window
    plt.show()

def evaluate_and_plot_pendulumFull():
    # --- 1. Configuration ---
    theta_star = 0.25 * np.pi  
    target_energy = 0.5        
    h_dim = 128
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Evaluating on device: {device}")

    # --- 2. Initialize Architecture and Physics ---
    controller = RadialController(
        state_dim=2, 
        dim_xl=0,             
        target_energy=target_energy, 
        xp_eq=[0.0, 0.0],     
        xl_eq=None,
        h_dim=h_dim, 
        device=device
    )
    
    try:
        controller.load("Inv_Pend_best", "checkpoints")
    except FileNotFoundError:
        print("Error: Could not find 'checkpoints/Inv_Pend_best.pth'.")
        return
    
    controller.eval()

    # Batch size of 2 so we can simulate both (0.1pi, 0) and (0.3pi, 0) simultaneously
    system = InvertedPendulumSystem(
        controller=controller, 
        batch_size=2, 
        device=device
    )
    system.eval()

    # --- 3. Simulate the Trajectory ---
    print("Simulating closed-loop dynamics for two initial conditions...")
    
    # Starting conditions exactly matching Figure 4 from Yi et al.
    # x0 = torch.tensor([
    #     [0.1 * np.pi, 0.0],  # Trajectory 1
    #     [0.3 * np.pi, 0.0]   # Trajectory 2
    # ], device=device)

    x0 = torch.tensor([
        [np.pi , 0.2],  # Trajectory 1
        [0.3 * np.pi, 0.0]   # Trajectory 2
    ], device=device)


    
    t_max = 50.0  # Matches the 15s x-axis in the paper
    t_steps = 1000*2
    t_span = torch.linspace(0, t_max, t_steps).to(device)

    with torch.no_grad():
        # Integrate dynamics (Gradient tracking OFF to save memory)
        # x_traj shape: (Time_steps, Batch_size, State_dim)
        x_traj = odeint(system, x0, t_span, method='rk4')
        
    # --- Extract Internal Variables (u, Hp, R22) ---
    # We are now OUTSIDE the no_grad() block. 
    # We must detach the trajectory and turn gradients back ON so we can compute the Hamiltonian slope.
    x_flat = x_traj.view(-1, 2).detach().requires_grad_(True)
    
    with torch.enable_grad():
        dHddx_flat = system._compute_Hd_grad(x_flat)
        
        # Get control input 'u'
        _, _, u_flat = system._controlled_dynamics(x_flat, dHddx_flat)
        
        # Get Hamiltonian matrices (Total_H = Hp since dim_xl = 0)
        Hp_flat, _, Rd_flat = controller.JdRdHd(x_flat)
        
    # Reshape back to (Time, Batch) for plotting
    # (Using .detach() here ensures we cleanly strip away the gradient history before converting to numpy)
    theta = x_traj[:, :, 0].detach().cpu().numpy()
    omega = x_traj[:, :, 1].detach().cpu().numpy()
    u_traj = u_flat.view(t_steps, 2).detach().cpu().numpy()
    Hp_traj = Hp_flat.view(t_steps, 2).detach().cpu().numpy()
    
    # R22 is the damping applied to the omega state (index 1 of the Rd diagonal)
    R22_traj = Rd_flat[:, 1, 1].view(t_steps, 2).detach().cpu().numpy()
        
    t_np = t_span.cpu().numpy()

    # --- 4. Plotting (Replicating Yi et al. Figure 4) ---
    print("Generating plots...")
    os.makedirs("evaluation_plots", exist_ok=True)
    
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    labels = ["$(0.1\pi, 0.01)$", "$(0.3\pi, 0)$"]
    labels = ["$(\pi, 0)$", "$(0.3\pi, 0)$"]
    colors = ['#1f77b4', '#ff7f0e'] # Standard Blue and Orange

    for i in range(1): # Change this to range(2) if you want to plot both trajectores.
        # Top-Left: Phase Portrait
        axs[0, 0].plot(theta[:, i], omega[:, i], label=labels[i], color=colors[i], linewidth=2)
        
        # Top-Right: Control Input (u)
        axs[0, 1].plot(t_np, u_traj[:, i], label=labels[i], color=colors[i], linewidth=2)
        
        # Bottom-Left: Hamiltonian (Hp)
        axs[1, 0].plot(t_np, Hp_traj[:, i], label=labels[i], color=colors[i], linewidth=2)
        
        # Bottom-Right: Damping Matrix R22
        # (Note: we plot -R22 to match the visual direction of the paper's graph if necessary, 
        # but plotting raw R22 is better to verify it stays non-negative/goes to 0)
        axs[1, 1].plot(t_np, R22_traj[:, i], label=labels[i], color=colors[i], linewidth=2)

    # --- Formatting Top Left ---
    axs[0, 0].set_xlabel('$\\theta$ [rad]', fontsize=12)
    axs[0, 0].set_ylabel('$\omega$ [rad/s]', fontsize=12)
    # axs[0, 0].set_xlim([-1, 1])
    # axs[0, 0].set_ylim([-1, 1])
    axs[0, 0].grid(True)
    axs[0, 0].axvline(theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Target Limits ($\pm \\theta_*$)')
    axs[0, 0].axvline(-theta_star, color='red', linestyle='--', linewidth=2, alpha=0.7)

    # --- Formatting Top Right ---
    axs[0, 1].set_xlabel('time [s]', fontsize=12)
    axs[0, 1].set_ylabel('$u$ [m/s$^2$]', fontsize=12)
    axs[0, 1].grid(True)
    
    # --- Formatting Bottom Left ---
    axs[1, 0].set_xlabel('time [s]', fontsize=12)
    axs[1, 0].set_ylabel('$H_p$', fontsize=12)
    # Mark our target energy
    axs[1, 0].axhline(target_energy, color='k', linestyle='--', alpha=0.5, label='Target Energy ($H_p^*$)')
    axs[1, 0].grid(True)

    # --- Formatting Bottom Right ---
    axs[1, 1].set_xlabel('time [s]', fontsize=12)
    axs[1, 1].set_ylabel('$\mathcal{R}_{22}(x)$', fontsize=12)
    axs[1, 1].grid(True)
    axs[1, 1].legend(loc='lower right', fontsize=12)

    plt.tight_layout()
    plot_path = "evaluation_plots/pendulum_validation_fig4.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Plot successfully saved to: {plot_path}")
    plt.show()

    # Animation
    animate_pendulum(theta[:, 0], omega[:, 0], theta_star, t_np, save_path="evaluation_plots/pendulum_swingup.gif")




if __name__ == "__main__":
    evaluate_and_plot_pendulumFull()