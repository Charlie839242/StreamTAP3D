from typing import Optional, Tuple

import torch


def _align_l1_scale(
    x: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted-median scale minimizing sum(w * |a * x - y|)."""
    x, y, w = torch.broadcast_tensors(x, y, w)
    sign = torch.sign(x)
    x = x * sign
    y = y * sign
    y_div_x = y / x.clamp_min(eps)
    y_div_x, order = y_div_x.sort(dim=-1)
    wx = torch.gather(x * w, dim=-1, index=order)
    derivatives = 2 * wx.cumsum(dim=-1) - wx.sum(dim=-1, keepdim=True)
    search = torch.searchsorted(
        derivatives,
        torch.zeros_like(derivatives[..., :1]),
        side="left",
    ).clamp_max(derivatives.shape[-1] - 1)
    scale = y_div_x.gather(dim=-1, index=search).squeeze(-1)
    index = order.gather(dim=-1, index=search).squeeze(-1)
    loss = (w * (scale[..., None] * x - y).abs()).sum(dim=-1)
    return scale, loss, index


@torch.no_grad()
def align_points_l1_anchor(
    points_src: torch.Tensor,
    points_tgt: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    exp: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """L1 anchor search for isotropic scale + 3D shift: tgt ~= scale * src + shift.

    points_src, points_tgt: (M, 3). Every positive-weight point is tried as an anchor; the scale is the weighted
    median of the per-coordinate ratios after centering on that anchor, and the shift makes the anchor match exactly.
    """
    assert points_src.ndim == 2 and points_src.shape[-1] == 3, f"Expected src (M, 3), got {tuple(points_src.shape)}"
    assert points_src.shape == points_tgt.shape, "src and tgt must have the same shape"
    n = points_src.shape[0]
    assert n > 0, "Alignment requires at least one point"
    if weights is None:
        weights = torch.ones(n, device=points_src.device, dtype=points_src.dtype)
    weights = weights.to(device=points_src.device, dtype=points_src.dtype)
    anchor_index = torch.where(weights > 0)[0]
    assert anchor_index.numel() > 0, "Alignment requires at least one positive weight"

    chunk = max(1, (2**exp) // 2)
    losses = []
    ratio_indices = []
    for start in range(0, anchor_index.numel(), chunk):
        anchors = anchor_index[start : start + chunk]
        src_anchored = (points_src.unsqueeze(0) - points_src[anchors][:, None, :]).flatten(-2)
        tgt_anchored = (points_tgt.unsqueeze(0) - points_tgt[anchors][:, None, :]).flatten(-2)
        weight_anchored = weights.view(1, n, 1).expand(anchors.shape[0], n, 3).reshape(anchors.shape[0], n * 3)
        _, loss, index = _align_l1_scale(src_anchored, tgt_anchored, weight_anchored)
        losses.append(loss)
        ratio_indices.append(index)
    loss = torch.cat(losses, dim=0)
    ratio_index = torch.cat(ratio_indices, dim=0)
    # The last minimum, matching Track4World's scatter_min overwrite order
    best = int(torch.where(loss == loss.amin())[0][-1].item())

    index_2 = ratio_index[best]
    anchor_n = anchor_index[best]
    index_1 = anchor_n * 3 + index_2 % 3
    flat_src = points_src.reshape(-1)
    flat_tgt = points_tgt.reshape(-1)
    src_1, tgt_1 = flat_src[index_1], flat_tgt[index_1]
    src_2, tgt_2 = flat_src[index_2], flat_tgt[index_2]
    scale = (tgt_2 - tgt_1) / torch.where(src_2 != src_1, src_2 - src_1, torch.ones_like(src_2))
    shift = points_tgt[anchor_n] - scale * points_src[anchor_n]
    return scale, shift
