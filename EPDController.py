import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class EPD_NN_Architecture(nn.Module):
    """
    Generalized Architecture enforcing the Energy Pumping-and-Damping (EPD) theorems.
    Supports arbitrary dimensions partitioned into:
    - x_p (2D oscillating state)
    - x_l (dim_xl regulated state)
    h_dim = 128 originally, but can be tuned.
    """
    def __init__(self, dim_xl, target_energy, xp_eq=None, xl_eq=None, h_dim=256, device='cuda'):
        super(EPD_NN_Architecture, self).__init__()
        self.device = device
        self.dim_xl = dim_xl
        self.target_energy = target_energy

        # 1. Set Anchor Points (Default to origin) - Centre points to satisfy Assumption 2, isolated minima of H_p and H_l
        self.xp_eq = torch.tensor(xp_eq, device=device).float() if xp_eq is not None else torch.zeros(2, device=device)
        if self.dim_xl > 0:
            self.xl_eq = torch.tensor(xl_eq, device=device).float() if xl_eq is not None else torch.zeros(self.dim_xl, device=device)

        # 2. Oscillator Energy Network (H_p) - Input is always 2D, outputs scalar
        self.net_Hp = nn.Sequential(
            nn.Linear(2, h_dim), nn.Tanh(),
            nn.Linear(h_dim, h_dim), nn.Tanh(),
            nn.Linear(h_dim, 1)
        )

        # 3. Regulator Energy Network (H_l) - Input is dim_xl, outputs scalar
        if self.dim_xl > 0:
            self.net_Hl = nn.Sequential(
                nn.Linear(self.dim_xl, h_dim), nn.Tanh(),
                nn.Linear(h_dim, h_dim), nn.Tanh(),
                nn.Linear(h_dim, 1)
            )

        # 4. Damping Network (R) 
        # Outputs: 2 for K_pp gains, and dim_xl for R_ll diagonals
        self.net_R = nn.Sequential(
            nn.Linear(2 + self.dim_xl, h_dim), nn.Tanh(),
            nn.Linear(h_dim, 2 + self.dim_xl)
        )

        # 5. Interconnection Network (J)
        # Outputs: 1 scalar for J_pp, dim_xl for V, and num_j_ll for J_ll skew-symmetric core
        self.num_j_ll = self.dim_xl * (self.dim_xl - 1) // 2
        self.net_J = nn.Sequential(
            nn.Linear(2 + self.dim_xl, h_dim), nn.Tanh(),
            nn.Linear(h_dim, 1 + self.dim_xl + self.num_j_ll)
        )

        self._init_weights()

    def _init_weights(self):
        # Initialize output layers to zero/small values to start near natural physics
        for m in [self.net_Hp, self.net_R, self.net_J]:
            torch.nn.init.normal_(m[-1].weight, std=0.001)
            torch.nn.init.constant_(m[-1].bias, 0.0)
        if self.dim_xl > 0:
            torch.nn.init.normal_(self.net_Hl[-1].weight, std=0.001)
            torch.nn.init.constant_(self.net_Hl[-1].bias, 0.0)

    def forward(self, x):
        batch_size = x.shape[0]
        
        # --- Partition State ---
        x_p = x[:, :2]  # Oscillating state (see Section 3)

        # # --- 1. Compute H_p (Oscillator Energy) ---
        # x_p_error = x_p - self.xp_eq  # NOT actually error, just the distance to bottom of the well.
        # Hp_raw = self.net_Hp(x_p_error)
        
        # # ANCHORING: Mathematically guarantee minimum is at xp_eq
        # Hp = (Hp_raw ** 2) + 1e-4 * torch.sum(x_p_error ** 2, dim=1, keepdim=True)

        # # Gurantee |x_p|=beta_star is the target energy level surface.
        # # Hp = 0.5 * torch.sum(x_p_error ** 2, dim=1, keepdim=True)

        # # --- 2. Compute H_l (Regulator Energy) ---
        # if self.dim_xl > 0:
        #     x_l = x[:, 2:]
        #     x_l_error = x_l - self.xl_eq
        #     Hl_raw = self.net_Hl(x_l_error)
            
        #     # ANCHORING: Mathematically guarantee minimum is exactly at target equilibrium
        #     Hl = (Hl_raw ** 2) + 1e-4 * torch.sum(x_l_error ** 2, dim=1, keepdim=True)
        # else:
        #     Hl = torch.zeros_like(Hp)

        #TODO: Alternative strategy.

        # --- 1. Compute H_p ---
        x_p_error = x_p - self.xp_eq
        # Step A: Get a strictly positive scaling factor from the NN
        M_p = F.softplus(self.net_Hp(x_p_error)) #+ 1e-4 
        # Step B: Multiply the scaling factor by the squared error
        Hp = 0.5 * torch.sum(M_p * (x_p_error ** 2), dim=1, keepdim=True)
        # Hp = 0.5 * torch.sum((x_p_error ** 2), dim=1, keepdim=True)

        # --- 2. Compute H_l ---
        if self.dim_xl > 0:
            x_l = x[:, 2:]
            x_l_error = x_l - self.xl_eq
            # Step A: Get a strictly positive scaling factor from the NN
            M_l = F.softplus(self.net_Hl(x_l_error)) #+ 1e-4
            # Step B: Multiply the scaling factor by the squared error
            Hl = 0.5 * torch.sum(M_l * (x_l_error ** 2), dim=1, keepdim=True)
        else:
            Hl = torch.zeros_like(Hp)


        # Total Hamiltonian
        Total_H = Hp + Hl

        # --- 3. Construct R_d (Damping Matrix) ---
        R_out = self.net_R(x)
        
        # K_pp (>=0 gains)
        K_pp = F.softplus(R_out[:, :2]) # + 1e-4  # TODO: Add small bias to ensure positivity?
        
        # EPD Pumping-and-Damping construction: R_pp = K_pp * (Hp - H_target)
        Phi = Hp - self.target_energy
        R_pp_diag = K_pp * Phi 

        R_pp_diag = R_pp_diag * 1.0 # TODO: Cheeky post-training scaling to encourage faster convergence to target energy.

        R_diag_list = [R_pp_diag]


        if self.dim_xl > 0:
            # R_ll (Strictly positive semi-definite damping)
            R_ll_diag = F.softplus(R_out[:, 2:]) * 1.0 # + 1e-4 # TODO
            R_diag_list.append(R_ll_diag)

        # Assemble full block-diagonal R matrix
        R_diag_full = torch.cat(R_diag_list, dim=1)
        Rd = torch.diag_embed(R_diag_full)

        # --- 4. Construct J_d (Interconnection Matrix) ---
        J_out = self.net_J(x)

        # Core J_pp scalar (Satisfies H4)
        j12 = J_out[:, 0] + 1.0  # Bias ensures doesnt equal zero - is this actually true tho? # TODO: could this be causing a problem?
        zeros = torch.zeros_like(j12)
        row0 = torch.stack([zeros, j12], dim=1)
        row1 = torch.stack([-j12, zeros], dim=1)
        J_pp = torch.stack([row0, row1], dim=1)

        if self.dim_xl == 0:
            Jd = J_pp
        else:
            # ORTHOGONALITY TRICK: Find Gradient of Hp
            # create_graph=True allows the backward pass to compute Hessians later
            g = torch.autograd.grad(Hp.sum(), x_p, create_graph=True)[0]
            g1, g2 = g[:, 0], g[:, 1]
            
            # S is mathematically orthogonal to the gradient of Hp
            S = torch.stack([-g2, g1], dim=1)  # Shape: (Batch, 2)
            
            # V is the network's unconstrained cross-coupling prediction
            V = J_out[:, 1 : 1 + self.dim_xl]  # Shape: (Batch, dim_xl)
            
            # J_pl is outer product: S * V (guarantees grad(Hp)^T * J_pl = 0, satisfies H4)
            J_pl = torch.bmm(S.unsqueeze(2), V.unsqueeze(1))
            J_pl_T = J_pl.transpose(1, 2)
            
            # Construct J_ll (Learned skew-symmetric matrix instead of zeros)
            J_ll = torch.zeros(batch_size, self.dim_xl, self.dim_xl, device=self.device)
            if self.num_j_ll > 0:
                j_ll_params = J_out[:, 1 + self.dim_xl :]
                # Get the indices for the strictly upper triangular part
                triu_idx = torch.triu_indices(self.dim_xl, self.dim_xl, offset=1)
                J_ll[:, triu_idx[0], triu_idx[1]] = j_ll_params
                # Make it skew-symmetric algebraically: J - J^T
                J_ll = J_ll - J_ll.transpose(1, 2)
            
            # Assemble full skew-symmetric J matrix
            top_block = torch.cat([J_pp, J_pl], dim=2)
            bot_block = torch.cat([-J_pl_T, J_ll], dim=2)
            Jd = torch.cat([top_block, bot_block], dim=1)

        return Total_H, Jd, Rd


class RadialController(nn.Module):
    """
    The Manager: Responsible for initializing the architecture, optimizers, and schedulers.
    """
    def __init__(self, state_dim=4, dim_xl=2, target_energy=0.5, xp_eq=None, xl_eq=None, h_dim=128, lr=1e-3, gamma=0.999, device='cuda'):
        super(RadialController, self).__init__()
        self.device = device
        self.dim_xl = dim_xl
        self.target_energy = target_energy
        
        # 1. Initialize the EPD Enforced Neural Network Architecture
        self.JdRdHd = EPD_NN_Architecture(
            dim_xl=dim_xl, 
            target_energy=target_energy, 
            xp_eq=xp_eq,             # FIXED: Passed anchor points down
            xl_eq=xl_eq,             # FIXED: Passed anchor points down
            h_dim=h_dim, 
            device=device
        ).to(device)
        
        # 2. Setup Optimization Logic
        self.optimizer = torch.optim.AdamW(self.JdRdHd.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=gamma)

    def forward(self, x):
        return self.JdRdHd(x)
    
    def save(self, filename, directory):
        if not os.path.exists(directory):
            os.makedirs(directory)
        path = os.path.join(directory, filename + ".pth")
        payload = {
            'model_state': self.JdRdHd.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict() if self.scheduler else None
        }
        torch.save(payload, path)
        print(f"Saved checkpoint to {path}")

    def load(self, filename, directory):
        path = os.path.join(directory, filename + ".pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No checkpoint found at {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.JdRdHd.load_state_dict(checkpoint['model_state'])
        if 'optimizer_state' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        if 'scheduler_state' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state'])
        print(f"Loaded checkpoint from {path}")