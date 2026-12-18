import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def softplus_inv(v):
    v = np.asarray(v, dtype=np.float64)
    return np.where(v > 20.0, v, np.log(np.expm1(np.minimum(v, 20.0))))


def mlp(n_in, n_out, h_dim, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, h_dim), nn.Tanh()]
        d = h_dim
    return nn.Sequential(*layers, nn.Linear(d, n_out))


class Head(nn.Module):
    """MLP head; positive heads return softplus(.) + floor (floor: scalar or one value per output).
    const=True replaces the MLP by learnable state-independent outputs (scalar-gain ablation)."""

    def __init__(self, n_in, n_out, h_dim, depth, positive=False, floor=0.0, const=False):
        super().__init__()
        self.positive, self.const = positive, const
        if const:
            self.c = nn.Parameter(torch.zeros(n_out))
        else:
            self.net = mlp(n_in, n_out, h_dim, depth)
        self.register_buffer("floor", torch.tensor(floor, dtype=torch.float32).expand(n_out).clone(), persistent=False)

    def forward(self, z):
        y = self.c.expand(z.shape[0], -1) if self.const else self.net(z)
        return F.softplus(y) + self.floor if self.positive else y

    @torch.no_grad()
    def init(self, scheme="xavier", out_std=None, value=None):
        """scheme: 'xavier' (Xavier weights, zero biases) or 'torch' (PyTorch default).
        out_std: final-layer weights ~ N(0, out_std) (0 -> zeros, i.e. output = bias at every state).
        value:   final-layer bias, given in OUTPUT units (post-softplus for positive heads)."""
        if self.const:
            if value is not None:
                v = np.broadcast_to(np.asarray(value, dtype=np.float64), self.c.shape)
                if self.positive:
                    v = softplus_inv(v - self.floor.cpu().numpy())
                self.c.copy_(torch.tensor(np.array(v), dtype=self.c.dtype))
            return
        if scheme == "xavier":
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        last = self.net[-1]
        if out_std is not None:
            nn.init.normal_(last.weight, std=out_std) if out_std > 0 else nn.init.zeros_(last.weight)
        if value is not None:
            v = np.broadcast_to(np.asarray(value, dtype=np.float64), last.bias.shape)
            if self.positive:
                v = softplus_inv(v - self.floor.cpu().numpy())
            last.bias.copy_(torch.tensor(np.array(v), dtype=last.bias.dtype))
