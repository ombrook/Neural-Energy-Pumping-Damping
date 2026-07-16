import torch
import torch.nn as nn
from torch.autograd import grad

class InvertedPendulumSystem(nn.Module):
    """
    Normalized Planar Inverted Pendulum Model for Passivity-Based Control.
    Based on Yi et al. (2020) Section 6.1, Eq (33).
    States: x = [theta, omega] (Angular Position, Angular Velocity)
    Inputs: u = [u] (Acceleration of the pivot)
    """
    def __init__(self, controller=None, batch_size=1, device='cuda'):
        super().__init__()
        
        self.device = device
        self.JdRdHd = controller  # The generalized EPD Controller
        self.batch_size = batch_size
        
        # Logging
        self.eta_list = []
        self.u_list = []

        # Clamping limit for ODE stability
        self.max_dx_dt = 1e4

    def forward(self, t, x):
        """
        Computes the time derivative of the state.
        x: [batch_size, 2] -> [theta, omega]
        """
        with torch.set_grad_enabled(True):
            x.requires_grad_(True)

            if self.JdRdHd is not None:
                # 1. Compute Gradients of the learned Hamiltonian
                dHddx = self._compute_Hd_grad(x)
                
                # 2. Extract control and controlled dynamics
                dxdt_controlled, eta, u = self._controlled_dynamics(x, dHddx)
            else:
                # Run pure unactuated physics
                dxdt_controlled = self._uncontrolled_dynamics(x)
                eta, u = torch.zeros_like(x), torch.zeros(x.shape[0], 1, device=self.device)

            # Store for loss calculations later
            self.eta_list.append(eta)
            self.u_list.append(u)

        return dxdt_controlled

    def _uncontrolled_dynamics(self, x):
        """
        Physical dynamics with u = 0.
        """
        theta = x[:, 0].view(-1, 1)
        omega = x[:, 1].view(-1, 1)

        d_theta = omega
        d_omega = torch.sin(theta)

        dxdt = torch.cat([d_theta, d_omega], dim=1)
        return dxdt.clamp(min=-self.max_dx_dt, max=self.max_dx_dt)

    def _controlled_dynamics(self, x, dHddx):
        """
        Calculates control input `u` and matches it against the EPD Network's desired field.
        """
        batch_size = x.shape[0]
        
        # 1. Get learned Port-Hamiltonian matrices from the network
        Hd, Jd, Rd = self.JdRdHd(x)
        
        # 2. Compute Desired Vector Field: F_desired = (Jd - Rd) @ gradients
        grads = dHddx.view(-1, 2, 1)
        F_desired = torch.matmul(Jd - Rd, grads) # Shape: (Batch, 2, 1)
        
        # 3. Construct Physical Matrices f(x) and g(x)
        theta = x[:, 0].view(-1, 1)
        omega = x[:, 1].view(-1, 1)

        # f(x) = [omega, sin(theta)]^T
        f_phys = torch.cat([
            omega,
            torch.sin(theta)
        ], dim=1).view(-1, 2, 1)

        # Unactuated residual (Desired - Physical)
        eta = F_desired[:, 0, 0] - f_phys[:, 0, 0] # Desired theta_dot - Physical theta_dot

        # Control input in actuated dimension (omega_dot)
        epsilon = 1e-6
        cos_theta = torch.cos(theta.squeeze(-1))
        # Use sign to maintain directionality when dodging the singularity
        safe_cos = cos_theta + epsilon * torch.sign(cos_theta + 1e-8) 

        u = (f_phys[:, 1, 0] - F_desired[:, 1, 0]) / safe_cos # Desired omega_dot - Physical omega_dot

        # TODO: Added clamping here POST-TRAINING to preven non-physical values when testing beyond training region.
        u = torch.clamp(u, min=-5, max=5)

        # 5. Actual trajectory
        theta_dot_actual = f_phys[:, 0, 0] # Physical theta_dot (unaffected by control)
        omega_dot_actual = f_phys[:, 1, 0] - cos_theta *  u # OR just F_desired[:, 1, 0] since we are directly applying the desired field as control

        dxdt_actual = torch.cat([theta_dot_actual.view(-1, 1), omega_dot_actual.view(-1, 1)], dim=1)

        return dxdt_actual.clamp(min=-self.max_dx_dt, max=self.max_dx_dt), eta.view(-1, 1), u.view(-1, 1)


        # # g(x) is 2x1 matrix: [0, -cos(theta)]^T
        # g = torch.zeros(batch_size, 2, 1, device=self.device)
        # g[:, 1, 0] = -torch.cos(theta.squeeze(-1))

        # # 4. Extract Control Input (u)
        # # We need to solve: g(x) * u = F_desired - f_phys
        # F_diff = F_desired - f_phys
        
        # # Normal Equations: (g^T g) u = g^T F_diff
        # g_T = g.transpose(1, 2)
        # g_T_g = torch.bmm(g_T, g) # Shape: (Batch, 1, 1)
        # g_T_F = torch.bmm(g_T, F_diff) # Shape: (Batch, 1, 1)
        
        # # NUMERICAL STABILITY TRICK:
        # # Since g_T_g is exactly cos^2(theta), it becomes singular at theta = +/- pi/2.
        # # Adding a tiny epsilon to the denominator prevents NaN explosions during exploration.
        # epsilon = 1e-6
        # u = g_T_F / (g_T_g + epsilon) # Shape: (Batch, 1, 1)

        # # 5. Compute Actual physical trajectory applied to the system
        # dx_dt_actual = f_phys + torch.bmm(g, u)

        # # 6. Calculate matching residual (eta = Desired - Actual)
        # eta = F_desired - dx_dt_actual

        # dx_dt_actual = dx_dt_actual.view(-1, 2).clamp(min=-self.max_dx_dt, max=self.max_dx_dt)

        # return dx_dt_actual, eta.view(-1, 2), u.view(-1, 1)

    def _compute_Hd_grad(self, x):
        """
        Computes the gradient of the learned Hamiltonian Hd w.r.t state x.
        """
        if self.JdRdHd is None:
            return None

        Hd, _, _ = self.JdRdHd(x)
        
        dHddx = grad(Hd.sum(), x, create_graph=True)[0]
        return dHddx