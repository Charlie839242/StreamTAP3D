"""WorldTrack mini clips at the ABot eval resolution.

Each clip is <data_root>/<name>/{rgb/%05d.jpg, depth/%05d.npy, cam/%05d.npz, traj/%05d.npz}.
Only the first 64 frames are read. A track is kept when it is visible on frame 0 and in at least
two frames. RGB is stretched with Lanczos to the ABot size, depth with nearest-neighbor, and
intrinsics with the (out - 1) / (src - 1) factors. orig_resolution stays the native size.
adt is 504x504. ds, po and ps are 280x504.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from datasets.datatypes import SliceData

WORLDTRACK_ROOT = Path(__file__).resolve().parents[1] / "data" / "worldtrack"
DATA_ROOTS = {
    "adt": str(WORLDTRACK_ROOT / "adt_mini"),
    "ds": str(WORLDTRACK_ROOT / "ds_mini"),
    "po": str(WORLDTRACK_ROOT / "po_mini"),
    "ps": str(WORLDTRACK_ROOT / "pstudio_mini"),
    "pstudio": str(WORLDTRACK_ROOT / "pstudio_mini"),
}
ABOT_RESOLUTION = {
    "adt": (504, 504),
    "ds": (280, 504),
    "po": (280, 504),
    "ps": (280, 504),
    "pstudio": (280, 504),
}
MAX_FRAMES = 64


def clean_depth(depth: np.ndarray) -> np.ndarray:
    depth = depth.astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
    return depth


def project_in_bounds(trajs_world: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """trajs_world (T, N, 3), intrinsics (T, 3, 3), extrinsics (T, 4, 4) world-to-camera. Returns (T, N)."""
    local = np.einsum("tij,tnj->tni", extrinsics[:, :3, :3], trajs_world) + extrinsics[:, None, :3, 3]
    z = local[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.einsum("tij,tnj->tni", intrinsics, local)[..., :2] / z[..., None]
    height, width = hw
    return (
        (z > 0)
        & np.isfinite(uv).all(axis=-1)
        & (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1)
        & (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1)
    )


def list_clips(name: str) -> List[Tuple[str, int]]:
    root = DATA_ROOTS[name]
    if not os.path.isdir(root):
        raise FileNotFoundError(f"WorldTrack root not found: {root}")
    clips = []
    for clip_name in sorted(os.listdir(root)):
        rgb_dir = os.path.join(root, clip_name, "rgb")
        if not os.path.isdir(rgb_dir):
            continue
        n_frames = sum(1 for filename in os.listdir(rgb_dir) if filename.lower().endswith(".jpg"))
        if n_frames <= 0:
            continue
        clips.append((os.path.join(root, clip_name), min(n_frames, MAX_FRAMES)))
    if not clips:
        raise RuntimeError(f"No WorldTrack clips under {root}")
    return clips


def scale_intrinsics_stretch(intrinsics: np.ndarray, src_hw, dst_hw) -> np.ndarray:
    """Intrinsics after a full-frame stretch, using (out - 1) / (src - 1) on each axis."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    scaled = np.array(intrinsics, dtype=np.float64, copy=True)
    scale_x = (dst_w - 1) / (src_w - 1)
    scale_y = (dst_h - 1) / (src_h - 1)
    scaled[..., 0, 0] *= scale_x
    scaled[..., 0, 2] *= scale_x
    scaled[..., 1, 1] *= scale_y
    scaled[..., 1, 2] *= scale_y
    return scaled.astype(np.float32)


def _load_frame(seq_dir: str, frame_id: int, resolution: Tuple[int, int]):
    rgb_path = os.path.join(seq_dir, "rgb", f"{frame_id:05d}.jpg")
    bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read {rgb_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    native_hw = rgb.shape[:2]
    depth_path = os.path.join(seq_dir, "depth", f"{frame_id:05d}.npy")
    if os.path.isfile(depth_path):
        depth = clean_depth(np.load(depth_path))
    else:
        depth = np.zeros(native_hw, dtype=np.float32)
    cam = np.load(os.path.join(seq_dir, "cam", f"{frame_id:05d}.npz"))
    intrinsics = cam["intrinsics"].astype(np.float32)
    extrinsics = np.linalg.inv(cam["pose"].astype(np.float64)).astype(np.float32)
    dst_h, dst_w = resolution
    if native_hw != (dst_h, dst_w):
        rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_LANCZOS4)
        depth = cv2.resize(depth, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST_EXACT)
        intrinsics = scale_intrinsics_stretch(intrinsics, native_hw, resolution)
    traj = np.load(os.path.join(seq_dir, "traj", f"{frame_id:05d}.npz"))
    return (
        np.ascontiguousarray(rgb),
        np.ascontiguousarray(depth.astype(np.float32)),
        np.ascontiguousarray(intrinsics.astype(np.float32)),
        extrinsics,
        traj["trajs_3d"].astype(np.float32),
        traj["valids"].astype(bool),
        traj["visibs"].astype(bool),
        np.asarray(native_hw, dtype=np.int32),
    )


def load_clip(seq_dir: str, seq_id: int, n_frames: int, resolution: Tuple[int, int]) -> Optional[SliceData]:
    resolution = (int(resolution[0]), int(resolution[1]))
    with ThreadPoolExecutor(max_workers=8) as executor:
        frames = list(executor.map(lambda frame_id: _load_frame(seq_dir, frame_id, resolution), range(n_frames)))
    rgbs = np.stack([frame[0] for frame in frames])
    depths = np.stack([frame[1] for frame in frames])
    intrinsics = np.stack([frame[2] for frame in frames])
    extrinsics = np.stack([frame[3] for frame in frames])
    trajs_3d = np.stack([frame[4] for frame in frames])
    valids = np.stack([frame[5] for frame in frames]) & np.isfinite(trajs_3d).all(axis=-1)
    trajs_3d = trajs_3d.copy()
    trajs_3d[~valids] = 0.0
    visibs = np.stack([frame[6] for frame in frames]) & valids & project_in_bounds(
        trajs_3d, intrinsics, extrinsics, rgbs.shape[1:3]
    )
    keep = np.flatnonzero(visibs[0] & (visibs.sum(axis=0) >= 2))
    if keep.size == 0:
        return None
    trajs_3d = np.ascontiguousarray(trajs_3d[:, keep])
    valids = np.ascontiguousarray(valids[:, keep])
    visibs = np.ascontiguousarray(visibs[:, keep])
    query_frames = (visibs & valids).argmax(axis=0).astype(np.float32)
    query_coords = trajs_3d[query_frames.astype(np.int64), np.arange(trajs_3d.shape[1])]
    query_point = np.concatenate([query_frames[:, None], query_coords], axis=-1).astype(np.float32)
    native = frames[0][7]
    if any(not np.array_equal(frame[7], native) for frame in frames[1:]):
        raise RuntimeError(f"{seq_dir} changes resolution inside the clip")
    gt_trajs = torch.from_numpy(trajs_3d)
    gt_depths = torch.from_numpy(depths)
    gt_intrinsics = torch.from_numpy(intrinsics)
    gt_extrinsics = torch.from_numpy(extrinsics)
    gt_query = torch.from_numpy(query_point)
    return SliceData(
        seq_name=os.path.basename(seq_dir),
        seq_id=torch.tensor(seq_id, dtype=torch.int32),
        sample_id=torch.tensor(seq_id, dtype=torch.int32),
        visibs=torch.from_numpy(visibs),
        valids=torch.from_numpy(valids),
        rgbs=torch.from_numpy(rgbs).permute(0, 3, 1, 2).float().div_(255.0),
        orig_resolution=torch.from_numpy(native.copy()),
        gt_query_point=gt_query,
        gt_intrinsics=gt_intrinsics,
        gt_extrinsics=gt_extrinsics,
        gt_trajs_3d=gt_trajs,
        gt_depths=gt_depths,
        est_query_point=gt_query.clone(),
        est_intrinsics=gt_intrinsics.clone(),
        est_extrinsics=gt_extrinsics.clone(),
        est_trajs_3d=gt_trajs.clone(),
        est_depths=gt_depths.clone(),
        same_scale=True,
    )
