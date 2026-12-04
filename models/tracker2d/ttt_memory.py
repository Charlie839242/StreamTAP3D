# Per-track test-time training memory. Linear fast weights follow the delta rule.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def split_heads(x, num_heads):
    # (M, L, H * D) -> (M, H, L, D)
    batch, length, width = x.shape
    head_dim = width // num_heads
    return x.view(batch, length, num_heads, head_dim).permute(0, 2, 1, 3)


def merge_heads(x):
    # (M, H, L, D) -> (M, L, H * D)
    batch, num_heads, length, head_dim = x.shape
    return x.permute(0, 2, 1, 3).reshape(batch, length, num_heads * head_dim)


def split_kv(x, num_heads):
    # (M, 2 * H * D) -> k, v each (M, H, D)
    batch, width = x.shape
    head_dim = width // (2 * num_heads)
    kv = x.view(batch, 2, num_heads, head_dim).permute(1, 0, 2, 3)
    return kv[0], kv[1]


class LinearFastWeightMemory(nn.Module):
    def __init__(self, dim, write_dim, head_dim, base_lr=0.1):
        super().__init__()
        assert dim % head_dim == 0
        assert 0.0 < base_lr < 1.0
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

    def init_state(self, num_tracks):
        return {"w": self.w[None].expand(num_tracks, -1, -1, -1)}

    def read(self, x, state):
        # x: (M, L, dim) -> (M, L, dim). o = W q.
        with torch.autocast(device_type="cuda", enabled=False):
            q = F.silu(self.to_q(x.float()))
            q = split_heads(q, self.num_heads)
            q = q / (q.norm(dim=-1, keepdim=True) + 1e-5)
            out = torch.einsum("mhvk,mhlk->mhlv", state["w"], q)
            return self.c_proj(merge_heads(self.o_norm(out)))

    def write(self, write_token, state):
        # W <- W + beta (v - W k) k^T, with ||k|| = 1 and beta in (0, 1).
        with torch.autocast(device_type="cuda", enabled=False):
            write_token = write_token.float()
            k, v = split_kv(F.silu(self.to_kv(write_token)), self.num_heads)
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-5)
            beta = torch.sigmoid(self.lr_fc(write_token) + self.base_lr_logit)
            w = state["w"]
            error = v - torch.einsum("mhvk,mhk->mhv", w, k)
            return {"w": w + (beta[..., None] * error)[..., :, None] * k[..., None, :]}


def build_ttt_memory(ttt_type, dim, write_dim, head_dim, base_lr):
    if ttt_type == "linear":
        return LinearFastWeightMemory(dim, write_dim, head_dim, base_lr=base_lr)
    raise ValueError("unknown ttt_type %s" % ttt_type)
