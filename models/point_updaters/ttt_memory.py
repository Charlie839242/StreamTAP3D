import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

TTTState = Dict[str, torch.Tensor]


class LinearFastWeightMemory(nn.Module):
    """
    A linear fast weight per head and per track (TTT-Linear written one token at a time, i.e. the delta rule):
    read is o = W q, and write takes one gradient step of the inner loss ||W k - v||^2 / 2 with step size beta in (0, 1),
        W <- W + beta (v - W k) k^T.
    With ||k|| = 1 the step only moves W k part of the way towards v, so the state stays bounded without any normalization.
    The learnable w is the initial state shared by all tracks. The state is kept and updated in fp32.
    State: {"w": (M, H, d, d)}, M tracks.
    """

    def __init__(self, dim: int, write_dim: int, head_dim: int, base_lr: float = 0.1):
        super().__init__()
        assert dim % head_dim == 0
        assert 0.0 < base_lr < 1.0, "base_lr is the initial beta of the delta rule and must be in (0, 1)"
        self.dim = dim
        self.num_heads = dim // head_dim
        self.head_dim = head_dim

        self.w = nn.Parameter(torch.zeros(self.num_heads, head_dim, head_dim))

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(write_dim, 2 * dim, bias=False)
        self.lr_fc = nn.Linear(write_dim, self.num_heads)
        self.base_lr_logit = math.log(base_lr / (1.0 - base_lr))
        self.o_norm = nn.RMSNorm(head_dim, eps=1e-5, elementwise_affine=True)
        self.c_proj = nn.Linear(dim, dim, bias=False)

    def init_state(self, num_tracks: int) -> TTTState:
        return {"w": self.w[None].expand(num_tracks, -1, -1, -1)}

    def read(self, x: torch.Tensor, state: TTTState) -> torch.Tensor:
        """
        x: (M, L, dim), L tokens of each of the M tracks; returns (M, L, dim)
        """
        with torch.autocast(device_type="cuda", enabled=False):
            q = F.silu(self.to_q(x.float()))
            q = rearrange(q, "m l (h d) -> m h l d", h=self.num_heads)
            q = q / (q.norm(dim=-1, keepdim=True) + 1e-5)
            out = torch.einsum("mhvk,mhlk->mhlv", state["w"], q)
            out = rearrange(self.o_norm(out), "m h l d -> m l (h d)")
            return self.c_proj(out)

    def write(self, write_token: torch.Tensor, state: TTTState) -> TTTState:
        """
        write_token: (M, write_dim), one token per track
        """
        with torch.autocast(device_type="cuda", enabled=False):
            write_token = write_token.float()
            k, v = rearrange(F.silu(self.to_kv(write_token)), "m (kv h d) -> kv m h d", kv=2, h=self.num_heads)
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-5)
            beta = torch.sigmoid(self.lr_fc(write_token) + self.base_lr_logit) # (M, H)
            w = state["w"]
            error = v - torch.einsum("mhvk,mhk->mhv", w, k)
            return {"w": w + (beta[..., None] * error)[..., :, None] * k[..., None, :]}

    def extra_repr(self) -> str:
        return f"heads={self.num_heads}, head_dim={self.head_dim}, base_lr={torch.sigmoid(torch.tensor(self.base_lr_logit)).item():.3g}"


def build_ttt_memory(ttt_type: str, dim: int, write_dim: int, head_dim: int, base_lr: float) -> nn.Module:
    """ttt_type "linear": LinearFastWeightMemory (delta rule), base_lr is the initial beta in (0, 1)."""
    if ttt_type == "linear":
        return LinearFastWeightMemory(dim, write_dim, head_dim=head_dim, base_lr=base_lr)
    else:
        raise ValueError(f"Unknown ttt_type: {ttt_type}")
