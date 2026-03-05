import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniMambaBlock(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=8,     # state dimension (smaller than official)
        d_conv=3,
        expand=2,
        dt_min=0.001,
        dt_max=0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.expand = expand
        self.d_inner = d_model * expand
        self.d_state = d_state

        # Pre-norm
        self.norm = nn.LayerNorm(d_model)

        # Input projection → split into x and z branches
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner)

        # Depthwise causal convolution
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1
        )

        self.act = nn.SiLU()

        # Project to dt, B, C
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + 2 * d_state)

        # State matrix A (S4D style)
        A = torch.arange(1, d_state + 1).float()
        A = A.unsqueeze(0).repeat(self.d_inner, 1)  # (d_inner, d_state)
        self.A_log = nn.Parameter(torch.log(A))

        # Skip connection D
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model)

        # Stable dt initialization
        dt = torch.exp(
            torch.rand(self.d_inner) * (torch.log(torch.tensor(dt_max)) -
                                        torch.log(torch.tensor(dt_min)))
            + torch.log(torch.tensor(dt_min))
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

    def forward(self, x, return_dt=False):
        """
        x: (B, T, D)
        """
        residual = x
        x = self.norm(x)

        B, T, _ = x.shape

        # ----- Projection -----
        xz = self.in_proj(x)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        # ----- Depthwise Conv -----
        x_branch = x_branch.transpose(1, 2)
        x_branch = self.conv1d(x_branch)[..., :T]
        x_branch = x_branch.transpose(1, 2)
        x_branch = self.act(x_branch)

        # ----- Selective Params -----
        params = self.x_proj(x_branch)
        dt, B_t, C_t = torch.split(
            params, [self.d_inner, self.d_state, self.d_state], dim=-1
        )

        dt = F.softplus(dt + self.dt_bias.unsqueeze(0).unsqueeze(0))

        A = -torch.exp(self.A_log)

        # ----- SSM State Update (Loop — stable) -----
        h = torch.zeros(B, self.d_inner, self.d_state,
                        device=x.device)

        outputs = []

        for t in range(T):
            dt_t = dt[:, t]  # (B, d_inner)
            B_t_step = B_t[:, t]  # (B, d_state)
            C_t_step = C_t[:, t]  # (B, d_state)
            x_t = x_branch[:, t]  # (B, d_inner)

            # Discretization
            dA = torch.exp(
                dt_t.unsqueeze(-1) * A.unsqueeze(0)
            )
            dB = dt_t.unsqueeze(-1) * B_t_step.unsqueeze(1)

            h = h * dA + x_t.unsqueeze(-1) * dB

            y = torch.sum(h * C_t_step.unsqueeze(1), dim=-1)
            y = y + self.D * x_t

            outputs.append(y)

        y = torch.stack(outputs, dim=1)

        # ----- Gating -----
        y = y * self.act(z_branch)

        # ----- Output projection -----
        y = self.out_proj(y)

        if return_dt:
            return residual + y, dt

        return residual + y