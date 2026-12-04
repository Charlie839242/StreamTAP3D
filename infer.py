import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("ABOT_RECON_NO_TQDM", "1")
if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import av
import cv2
import numpy as np
import torch
from tqdm import tqdm

import torch.nn.functional as F

from models.abot import ABotFrameStream, load_abot, resize_depth
from models.streamtap3d import OnlineStepGraph, StreamTAP3D
from utils.visualize import render_panels, sample_mask_queries, scale_intrinsics_cv2

STEADY_FROM = 3

RESOLUTION = (384, 512)
NUM_ITERS = 4
TRACKER_CHECKPOINT = "checkpoints/tracker.pth"
ABOT_CHECKPOINT = "checkpoints/abot_recon.safetensors"
ABOT_ATTENTION_BACKEND = "paged"
VIDEO = "assets/skating.mp4"
QUERY_MASK = "assets/skating_mask.png"
NUM_POINTS = 256
MASK_MARGIN = 3
SEED = 42
FPS = 25
POINT_SIZE = 1
TRAJECTORY_LENGTH = 8
TRAJECTORY_ALPHA = 1.0
TRAJECTORY_WIDTH = 0.2
CONE_SIZE = 0.01
DISTANCE = 0.4
LIFT_HEIGHT = 0.1
TILT_DOWN_DEG = -4
Z_NEAR = 0.01
FILTER_SKY = False

CORR_FEATURE = {
    "name": "knn_corr_4d",
    "k_neighbors": 32,
    "posenc_mlp_layers": 3,
    "posenc_mlp_dim": 128,
    "transformer_dim": 128,
    "transformer_num_heads": 1,
    "transformer_head_dim": 128,
    "transformer_mlp_ratio": 1.0,
    "better_depth_downsample": True,
    "knn_backend": "torch",
}
POINT_UPDATER = {
    "name": "efficient_updateformer",
    "space_depth": 3,
    "time_depth": 3,
    "input_dim": 777,
    "hidden_size": 384,
    "output_dim": 5,
    "mlp_ratio": 4.0,
    "num_virtual_tracks": 64,
    "add_space_attn": True,
    "linear_layer_for_vis_conf": True,
}


def resolve(path):
    path = Path(str(path))
    return path if path.is_absolute() else ROOT / path


def read_video(path, hw):
    """Original frames and the same frames resized to hw, both (T, H, W, 3) uint8, plus the frame rate."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    container = av.open(str(path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else None
    original, resized = [], []
    for frame in container.decode(video=0):
        rgb = frame.to_ndarray(format="rgb24")
        original.append(rgb)
        resized.append(cv2.resize(rgb, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR))
    container.close()
    if not resized:
        raise ValueError(f"No frame decoded from {path}")
    return np.stack(resized), np.stack(original), fps


def _atempo_chain(ratio: float) -> str:
    """ffmpeg atempo accepts only [0.5, 2]. Chain filters when the ratio is outside that range."""
    if ratio <= 0:
        raise ValueError(f"atempo ratio must be > 0, got {ratio}")
    factors = []
    remaining = float(ratio)
    while remaining > 2.0 + 1e-6:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5 - 1e-6:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def mux_source_audio(output_path, source_path, frame_count, source_fps, output_fps):
    """Attach the source audio of the decoded frames onto the silent visualization mp4.

    Missing source fps, or a source fps that matches the output, copies the audio and trims it to the
    output length. Otherwise the clip is trimmed to the source time of those frames and time-stretched
    so it stays on the same frames.
    """
    output_path = Path(output_path)
    source_path = Path(source_path)
    with av.open(str(source_path)) as container:
        if not container.streams.audio:
            print(f"keep_audio: no audio in {source_path}", flush=True)
            return
    tmp = output_path.with_name(output_path.stem + ".audio" + output_path.suffix)
    same_rate = source_fps is None or abs(float(source_fps) - float(output_fps)) < 1e-3
    if same_rate:
        duration = frame_count / float(output_fps)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(output_path),
            "-i", str(source_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-t", f"{duration:.6f}",
            str(tmp),
        ]
    else:
        source_dur = frame_count / float(source_fps)
        ratio = float(output_fps) / float(source_fps)
        audio_filter = f"[1:a]atrim=0:{source_dur:.6f},asetpts=PTS-STARTPTS,{_atempo_chain(ratio)}[a]"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(output_path),
            "-i", str(source_path),
            "-filter_complex", audio_filter,
            "-map", "0:v:0", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac",
            "-shortest",
            str(tmp),
        ]
    try:
        subprocess.run(cmd, check=True)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, output_path)


def first_frame_depth_roi(depth: torch.Tensor) -> torch.Tensor:
    valid = depth[depth > 0]
    q25, q75 = torch.quantile(valid, 0.25), torch.quantile(valid, 0.75)
    return torch.stack([valid.new_tensor(1e-7), q75 + 1.5 * (q75 - q25)])


def build_model(image_hw):
    model = StreamTAP3D(
        image_size=tuple(image_hw),
        corr_levels=4,
        input_cache_size=15,
        ttt_layers=(0, 1, 2),
        ttt_type="linear",
        ttt_head_dim=32,
        ttt_base_lr=0.1,
        feature_dim=128,
        time_emb_len=16,
        corr_feature=CORR_FEATURE,
        point_updater=POINT_UPDATER,
    )
    blob = torch.load(resolve(TRACKER_CHECKPOINT), map_location="cpu", weights_only=False)
    model.load_state_dict(blob["weight"], strict=True)
    model = model.cuda().eval()
    return model


def encode_fnet(model, fnet_stream, rgb, previous_fnet):
    """This frame's feature map. The stream is synchronized with ABot of the same frame."""
    if previous_fnet is not None:
        fnet_stream.wait_event(previous_fnet)
    with torch.cuda.stream(fnet_stream):
        fnet = model.encode(rgb).detach().clone()
        fnet_ready = torch.cuda.Event()
        fnet_ready.record(fnet_stream)
    fnet_stream.synchronize()
    return fnet, fnet_ready


def scale_intrinsics_to_size(intrinsics, src_hw, dst_hw):
    """Scale K from src_hw to dst_hw with the (out - 1) / (src - 1) factors used by the eval stretch."""
    src_h, src_w = (int(src_hw[0]), int(src_hw[1]))
    dst_h, dst_w = (int(dst_hw[0]), int(dst_hw[1]))
    if (src_h, src_w) == (dst_h, dst_w):
        return intrinsics
    scaled = intrinsics.clone()
    scale_x = (dst_w - 1) / (src_w - 1)
    scale_y = (dst_h - 1) / (src_h - 1)
    scaled[..., 0, 0] *= scale_x
    scaled[..., 0, 2] *= scale_x
    scaled[..., 1, 1] *= scale_y
    scaled[..., 1, 2] *= scale_y
    return scaled


def resize_rgb_to_size(rgb, dst_hw):
    """Bilinear resize of (..., 3, H, W) RGB in [0, 1]."""
    dst_hw = (int(dst_hw[0]), int(dst_hw[1]))
    if tuple(int(size) for size in rgb.shape[-2:]) == dst_hw:
        return rgb
    lead = rgb.shape[:-3]
    flat = rgb.reshape(-1, *rgb.shape[-3:])
    resized = F.interpolate(flat, size=dst_hw, mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)
    return resized.reshape(*lead, resized.shape[1], *dst_hw)


def resize_depth_to_size(depth, dst_hw):
    """Resize depth, keeping invalid zeros at zero."""
    dst_hw = (int(dst_hw[0]), int(dst_hw[1]))
    if tuple(int(size) for size in depth.shape[-2:]) == dst_hw:
        return depth
    flat = depth.reshape(-1, *depth.shape[-2:]).float()
    resized = resize_depth(flat, dst_hw)
    return resized.reshape(*depth.shape[:-2], *dst_hw).to(dtype=depth.dtype)


def resized_tracker_geometry(geometry, tracker_hw):
    """Depth and intrinsics at tracker_hw. The camera pose stays as ABot produced it."""
    src_hw = tuple(int(size) for size in geometry["depth"].shape[-2:])
    tracker_hw = (int(tracker_hw[0]), int(tracker_hw[1]))
    if src_hw == tracker_hw:
        return geometry
    return {
        "depth": resize_depth_to_size(geometry["depth"], tracker_hw),
        "intrinsics": scale_intrinsics_to_size(geometry["intrinsics"], src_hw, tracker_hw),
        "c2w": geometry["c2w"],
    }


def launch_frame(abot, model, fnet_stream, rgb, previous, fnet_rgb=None):
    """One ABot frame and its feature map, in order. Frames 0-2 use this so capture sees a quiet GPU.

    fnet_rgb, when set, is the tracker-resolution frame. ABot still consumes rgb.
    """
    previous_abot, previous_fnet = previous
    fnet, fnet_ready = encode_fnet(model, fnet_stream, rgb if fnet_rgb is None else fnet_rgb, previous_fnet)
    if previous_abot is not None:
        torch.cuda.current_stream().wait_event(previous_abot)
    geometry = abot.step(rgb)
    geometry = {name: value.detach().clone() for name, value in geometry.items()}
    abot_ready = torch.cuda.Event()
    abot_ready.record()
    return geometry, fnet, abot_ready, fnet_ready


def _interval_overlap_ms(origin, a0, a1, b0, b1):
    a_start, a_end = origin.elapsed_time(a0), origin.elapsed_time(a1)
    b_start, b_end = origin.elapsed_time(b0), origin.elapsed_time(b1)
    return min(a_end, b_end) - max(a_start, b_start)


def split_square_focal(intrinsics, src_hw, dst_hw):
    """Give ABot's single focal the aspect of the stretch from src_hw to dst_hw.

    The geometric mean of fx and fy stays. fx / fy becomes scale_x / scale_y. A uniform stretch
    leaves the matrix unchanged.
    """
    src_h, src_w = (int(src_hw[0]), int(src_hw[1]))
    dst_h, dst_w = (int(dst_hw[0]), int(dst_hw[1]))
    if src_h <= 1 or src_w <= 1:
        raise ValueError(f"source resolution {src_hw} cannot define a stretch")
    scale_x = (dst_w - 1) / (src_w - 1)
    scale_y = (dst_h - 1) / (src_h - 1)
    ratio = scale_x / scale_y
    if abs(ratio - 1.0) < 1e-8:
        return intrinsics
    geometric = torch.sqrt(intrinsics[..., 0, 0] * intrinsics[..., 1, 1])
    root = ratio ** 0.5
    corrected = intrinsics.clone()
    corrected[..., 0, 0] = geometric * root
    corrected[..., 1, 1] = geometric / root
    return corrected


def track_overlapped(
    model,
    abot,
    rgbs,
    query_mask=None,
    num_points=NUM_POINTS,
    seed=SEED,
    num_iters=NUM_ITERS,
    mask_margin=MASK_MARGIN,
    world_queries=None,
    progress=True,
    tracker_hw=None,
    focal_src_hw=None,
    use_depth_roi=True,
):
    """
    Frames 0 and 1 run eagerly. Frame 2 captures the whole step and replays it, with the GPU otherwise idle.
    From frame 3, the feature map of frame t finishes, the previous frame's graph is replayed on track_stream, and
    ABot of frame t then runs on the current stream while that replay is in flight.

    world_queries, when set, receives the frame-0 ABot geometry and returns (N, 3) world points. Otherwise the
    points are sampled from query_mask. tracker_hw, when set, resizes the model input RGB, depth and intrinsics to
    that size. The returned geometries stay at the ABot resolution. focal_src_hw, when set, splits each frame's
    ABot focal to the aspect of the stretch from that native size. use_depth_roi keeps the frame-0 depth
    interquartile range; off uses every positive depth.
    """
    device = rgbs.device
    src_hw = tuple(int(size) for size in rgbs.shape[-2:])
    if tracker_hw is None:
        tracker_hw = src_hw
    else:
        tracker_hw = (int(tracker_hw[0]), int(tracker_hw[1]))
    separate = tracker_hw != src_hw
    tracker_rgbs = resize_rgb_to_size(rgbs, tracker_hw) if separate else rgbs
    if separate:
        torch.cuda.current_stream().synchronize()
    fnet_stream = torch.cuda.Stream(device=device)
    track_stream = torch.cuda.Stream(device=device)
    frames = rgbs.shape[0]
    pbar = tqdm(
        total=frames,
        desc="track",
        unit="frame",
        dynamic_ncols=True,
        mininterval=0.1,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
        disable=not progress,
    )
    abot.reset()
    worlds = [None] * frames
    visibs = [None] * frames
    geometries = []
    step_graph = None
    state = None

    def queue_track(t, geometry, fnet, abot_ready, fnet_ready):
        nonlocal step_graph
        replay_start, replay_end = torch.cuda.Event(True), torch.cuda.Event(True)
        with torch.cuda.stream(track_stream), torch.autocast("cuda", dtype=torch.bfloat16):
            track_stream.wait_event(abot_ready)
            track_stream.wait_event(fnet_ready)
            inputs = dict(
                rgb=tracker_rgbs[t][None],
                depth=geometry["depth"],
                intrinsics=geometry["intrinsics"],
                c2w=geometry["c2w"],
                fnet=fnet,
            )
            replay_start.record(track_stream)
            if t >= 2:
                if step_graph is None:
                    step_graph = OnlineStepGraph(model, state, inputs)
                world, vis = step_graph(**inputs)
            else:
                world, vis = model.step(state, **inputs)
            replay_end.record(track_stream)
            # Eager outputs are the state tensors. Later graph replays copy into that storage,
            # so frame 1 would otherwise become the last frame. Graph outputs are already cloned.
            if t < 2:
                world = world.detach().clone()
                vis = vis.detach().clone()
            worlds[t] = world
            visibs[t] = vis
        return replay_start, replay_end

    def handoff(geometry, fnet, abot_ready, fnet_ready):
        """Keep the ABot-resolution geometry. The model waits until a resized copy is ready."""
        if focal_src_hw is not None:
            geometry["intrinsics"] = split_square_focal(
                geometry["intrinsics"], focal_src_hw, geometry["depth"].shape[-2:],
            )
        geometries.append(geometry)
        if not separate:
            return geometry, fnet, abot_ready, fnet_ready
        resized = resized_tracker_geometry(geometry, tracker_hw)
        ready = torch.cuda.Event()
        ready.record()
        return resized, fnet, ready, fnet_ready

    launched = launch_frame(
        abot, model, fnet_stream, rgbs[0][None], (None, None),
        fnet_rgb=tracker_rgbs[0][None] if separate else None,
    )
    frame_geometry = launched[0]
    launched = handoff(*launched)
    if world_queries is None:
        if query_mask is None:
            raise ValueError("track_overlapped needs a query mask or world_queries")
        depth0 = frame_geometry["depth"].detach().float().cpu().numpy()
        intrinsics0 = frame_geometry["intrinsics"].detach().float().cpu().numpy()
        query_extrinsics = np.linalg.inv(frame_geometry["c2w"].detach().float().cpu().numpy())
        query = sample_mask_queries(str(query_mask), depth0, intrinsics0, query_extrinsics, num_points, seed, mask_margin)
        coords = torch.from_numpy(query[:, 1:]).to(device=device, dtype=torch.float32)
    else:
        coords = world_queries(frame_geometry)
        if not torch.is_tensor(coords):
            coords = torch.as_tensor(coords)
        coords = coords.to(device=device, dtype=torch.float32)
    if progress:
        pbar.write(f"queries {coords.shape[0]}")
    state = model.start(
        query_coords=coords,
        num_iters=num_iters,
        depth_roi=first_frame_depth_roi(launched[0]["depth"]) if use_depth_roi else None,
    )
    queue_track(0, *launched)
    track_stream.synchronize()
    pbar.update()
    previous = (launched[2], launched[3])

    warmup_end = min(STEADY_FROM, frames)
    for t in range(1, warmup_end):
        launched = launch_frame(
            abot, model, fnet_stream, rgbs[t][None], previous,
            fnet_rgb=tracker_rgbs[t][None] if separate else None,
        )
        launched = handoff(*launched)
        previous = (launched[2], launched[3])
        queue_track(t, *launched)
        track_stream.synchronize()
        pbar.update()

    steady_s = None
    overlaps = []
    if frames > STEADY_FROM:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        pending = None
        previous_fnet = previous[1]
        for t in range(STEADY_FROM, frames):
            origin = torch.cuda.Event(True)
            origin.record()
            fnet, fnet_ready = encode_fnet(model, fnet_stream, tracker_rgbs[t][None], previous_fnet)
            previous_fnet = fnet_ready
            replay_start = replay_end = None
            if pending is not None:
                track_stream.wait_event(origin)
                replay_start, replay_end = queue_track(*pending)
            abot_start, abot_end = torch.cuda.Event(True), torch.cuda.Event(True)
            abot_start.record()
            geometry = abot.step(rgbs[t][None])
            abot_end.record()
            geometry = {name: value.detach().clone() for name, value in geometry.items()}
            geometry, _fnet, abot_ready, _fnet_ready = handoff(geometry, fnet, None, fnet_ready)
            if not separate:
                abot_ready = torch.cuda.Event()
                abot_ready.record()
            if replay_start is not None:
                track_stream.synchronize()
                torch.cuda.current_stream().synchronize()
                overlaps.append(_interval_overlap_ms(origin, abot_start, abot_end, replay_start, replay_end))
            pending = (t, geometry, fnet, abot_ready, fnet_ready)
            done = t - STEADY_FROM + 1
            pbar.set_postfix(fps=f"{done / (time.perf_counter() - start):.2f}", refresh=False)
            pbar.update()
        queue_track(*pending)
        track_stream.synchronize()
        torch.cuda.synchronize(device)
        steady_s = time.perf_counter() - start
        steady_n = frames - STEADY_FROM
        steady_fps = steady_n / steady_s
        pbar.set_postfix(fps=f"{steady_fps:.2f}")
        pbar.close()
        if overlaps and min(overlaps) <= 0:
            raise SystemExit(f"ABot and replay did not overlap (n={len(overlaps)})")
        if progress and overlaps:
            overlap_ms = sum(overlaps) / len(overlaps)
            print(f"abot_replay_overlap_ms {overlap_ms:.2f} min {min(overlaps):.2f} n={len(overlaps)}", flush=True)
        if progress:
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"steady_frames {steady_n} steady_s {steady_s:.2f} steady_fps {steady_fps:.2f} peak_gb {peak:.2f}", flush=True)
    else:
        pbar.close()

    worlds = torch.stack(worlds, dim=0)
    visibs = torch.stack(visibs, dim=0)
    return worlds, visibs, geometries, steady_s


def parse_args():
    parser = argparse.ArgumentParser(description="StreamTAP3D world-coordinate inference")
    parser.add_argument("--video", default=VIDEO)
    parser.add_argument("--query-mask", default=QUERY_MASK)
    parser.add_argument("--output", default=None)
    parser.add_argument("--filter-sky", action="store_true", default=FILTER_SKY)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    image_hw = tuple(int(x) for x in RESOLUTION)
    video_path = resolve(args.video)
    frames, view_frames, video_fps = read_video(video_path, image_hw)
    model = build_model(image_hw)
    rgbs = torch.from_numpy(frames).permute(0, 3, 1, 2).cuda().float().div_(255.0)
    abot_net = load_abot(str(resolve(ABOT_CHECKPOINT)), ABOT_ATTENTION_BACKEND)
    abot = ABotFrameStream(abot_net, image_hw)
    print(
        f"video={video_path} frames={rgbs.shape[0]} infer_hw={image_hw} "
        f"view_hw={tuple(view_frames.shape[1:3])} num_points={NUM_POINTS} mask_margin={MASK_MARGIN}",
        flush=True,
    )

    with torch.inference_mode():
        worlds, visibs, geometries, _steady_s = track_overlapped(
            model, abot, rgbs, resolve(args.query_mask), NUM_POINTS, SEED, NUM_ITERS, MASK_MARGIN,
        )
    trajectories = worlds.permute(1, 0, 2).float().cpu().numpy()
    output_path = resolve(args.output) if args.output else ROOT / "outputs" / f"{video_path.stem}.mp4"
    intrinsics = torch.stack([frame["intrinsics"] for frame in geometries]).float().cpu().numpy()
    view_hw = tuple(view_frames.shape[1:3])
    view_intrinsics = scale_intrinsics_cv2(intrinsics, image_hw, view_hw)
    pixel_scale = max(view_hw[0] / image_hw[0], view_hw[1] / image_hw[1])
    out_fps = int(FPS) if FPS else (round(video_fps) if video_fps else 15)
    render_start = time.perf_counter()
    render_panels(
        images=frames,
        depths=torch.stack([frame["depth"] for frame in geometries]).float().cpu().numpy(),
        intrinsics=intrinsics,
        c2ws=torch.stack([frame["c2w"] for frame in geometries]).float().cpu().numpy(),
        trajectories=trajectories,
        output_path=output_path,
        view_images=view_frames,
        view_intrinsics=view_intrinsics,
        fps=out_fps,
        point_size=max(1, round(int(POINT_SIZE) * pixel_scale)),
        trajectory_length=int(TRAJECTORY_LENGTH),
        trajectory_alpha=float(TRAJECTORY_ALPHA),
        trajectory_width=max(1, round(float(TRAJECTORY_WIDTH) * pixel_scale)),
        distance=float(DISTANCE),
        lift_height=float(LIFT_HEIGHT),
        tilt_down_deg=float(TILT_DOWN_DEG),
        z_near=float(Z_NEAR),
        cone_size=float(CONE_SIZE),
        filter_sky=args.filter_sky,
    )
    mux_source_audio(output_path, video_path, frames.shape[0], video_fps, out_fps)
    print(
        f"wrote {output_path.resolve()} frames={frames.shape[0]} tracks={trajectories.shape[0]} "
        f"render_s {time.perf_counter() - render_start:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
