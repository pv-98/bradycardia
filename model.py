import torch.nn as nn
from mamba import MiniMambaBlock as Mamba

class MiniMambaECG(nn.Module):
    def __init__(self, d_model=64, n_layers=2):
        super().__init__()

        self.input_proj = nn.Linear(1, d_model)

        self.layers = nn.ModuleList([
            Mamba(d_model)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, return_dt=False):
        x = self.input_proj(x)

        dt_list = []

        for layer in self.layers:
            if return_dt:
                x, dt = layer(x, return_dt=True)
                dt_list.append(dt)
            else:
                x = layer(x)

        x = self.norm(x)
        x = x.mean(dim=1)
        logits = self.head(x)

        if return_dt:
            return logits, dt_list

        return logits

