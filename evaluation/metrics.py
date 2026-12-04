import torch
from typing import Dict, Tuple
from datasets.datatypes import SliceData
from training.datatypes import Prediction
from . import tapvid3d_metrics
from .track_align import align_points_l1_anchor
from utils.common_utils import ensure_float32

OCCLUSION_THRESHOLD = 0.5


def _to_first_camera(points_world: torch.Tensor, extrinsics: torch.Tensor) -> torch.Tensor:
    """points_world: (b, t, n, 3); extrinsics: (b, t, 4, 4) world-to-camera. Returns the points in the frame-0 camera."""
    return torch.einsum(
        "b i j, b t n j -> b t n i",
        extrinsics[:, 0],
        torch.cat([points_world, torch.ones_like(points_world[..., :1])], dim=-1),
    )[..., :3]


def _align_first_camera_tracks(sample: SliceData, preds: Prediction) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns the GT and aligned predicted tracks in the frame-0 camera, both (b, t, n, 3)."""
    gt_tracks = _to_first_camera(sample.gt_trajs_3d, sample.gt_extrinsics)
    pred_tracks = _to_first_camera(preds.coords, sample.est_extrinsics)
    visible = sample.visibs & sample.valids
    aligned = []
    for b in range(pred_tracks.shape[0]):
        mask = visible[b] if visible[b].any() else torch.ones_like(visible[b])
        scale, shift = align_points_l1_anchor(pred_tracks[b][mask], gt_tracks[b][mask])
        aligned.append(pred_tracks[b] * scale + shift)
    return gt_tracks, torch.stack(aligned)


@ensure_float32(allow_cast=False)
def compute_metrics(
    sample: SliceData,
    preds: Prediction,
) -> Dict[str, torch.Tensor]:
    """3D APD, AJ, and OA at a visibility threshold of 0.5. Tracks are L1-aligned in the frame-0 camera."""
    gt_tracks_3d, pred_tracks_3d = _align_first_camera_tracks(sample, preds)
    pred_occluded = torch.sigmoid(preds.visibs) <= OCCLUSION_THRESHOLD
    raw = tapvid3d_metrics.compute_tapvid3d_metrics(
        gt_occluded=(~sample.visibs).cpu().numpy(),
        gt_tracks=gt_tracks_3d.cpu().numpy(),
        pred_occluded=pred_occluded.cpu().numpy(),
        pred_tracks=pred_tracks_3d.cpu().numpy(),
        query_points=sample.gt_query_point.cpu().numpy(),
        valids=sample.valids.cpu().numpy(),
    )
    return {
        f"tapvid3d_{key}": torch.tensor(value, device=sample.rgbs.device, dtype=torch.float32)
        for key, value in raw.items()
    }
