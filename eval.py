"""Evaluate the first 64 frames of WorldTrack mini clips.

ABot runs at the dataset resolution: 504x504 for adt, 280x504 for ds, po and ps. The model
runs at 384x512. Each frame uses its own intrinsics. Queries are the ground-truth tracks lifted
through the frame-0 ABot depth. Scores are the 3D APD, AJ, and OA.

  torchrun --nproc_per_node=8 eval.py
  torchrun --nproc_per_node=8 eval.py --datasets adt
"""

import argparse
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from datasets.datatypes import SliceData
from datasets.worldtrack import ABOT_RESOLUTION, DATA_ROOTS, list_clips, load_clip
from evaluation import metrics
from infer import (
    ABOT_ATTENTION_BACKEND,
    ABOT_CHECKPOINT,
    NUM_ITERS,
    RESOLUTION,
    build_model,
    load_abot,
    resolve,
    track_overlapped,
)
from models.abot import ABotFrameStream
from training.datatypes import Prediction
from utils.abot_eval_geometry import _lift_queries, apply_abot_geometry

DATASETS = ("adt", "ds", "po", "ps")
SUMMARY_COLUMNS = (
    ("3D APD", "tapvid3d_average_pts_within_thresh"),
    ("3D AJ", "tapvid3d_average_jaccard"),
    ("3D OA", "tapvid3d_occlusion_accuracy"),
)


def setup_distributed():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
    return dist.get_rank(), dist.get_world_size(), local_rank


def parse_datasets(text):
    chosen = []
    for name in text.split(","):
        name = name.strip()
        if not name:
            continue
        if name == "pstudio":
            name = "ps"
        if name not in DATA_ROOTS or name not in DATASETS:
            known = ", ".join(DATASETS)
            raise SystemExit(f"Unknown dataset '{name}'. Known names: {known}")
        if name not in chosen:
            chosen.append(name)
    if not chosen:
        raise SystemExit("Pass at least one dataset, for example --datasets adt,ds,po,ps")
    return chosen


def geometry_batch(frames):
    return {
        "depths": torch.stack([frame["depth"] for frame in frames], dim=0)[None],
        "intrinsics": torch.stack([frame["intrinsics"] for frame in frames], dim=0)[None],
        "c2w": torch.stack([frame["c2w"] for frame in frames], dim=0)[None],
    }


def world_queries(geometry, sample):
    lifted = _lift_queries(
        sample,
        geometry["depth"].float()[None],
        geometry["intrinsics"].float()[None],
        geometry["c2w"].float()[None],
    )
    return lifted[:, 1:]


def metric_row(value):
    array = value.detach().float().cpu().numpy() if torch.is_tensor(value) else value
    return np.asarray(array, dtype=np.float64).reshape(-1)


def pack_rows(rows):
    return np.stack([np.asarray(row, dtype=np.float64).reshape(-1) for row in rows], axis=0)


def gather_objects(payload, world_size):
    bucket = [None] * world_size
    dist.all_gather_object(bucket, payload)
    return bucket


def per_sequence(array):
    array = np.asarray(array)
    if array.ndim > 1 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim > 1:
        array = array.reshape(array.shape[0], -1).mean(axis=1)
    return array


def summarize(dataset_name, payloads):
    nonempty = [payload for payload in payloads if payload["seq_id"].size]
    if not nonempty:
        return {"dataset": dataset_name, "num_seqs": 0, "means": {}, "sequences": []}
    keys = set(nonempty[0])
    for payload in nonempty[1:]:
        if set(payload) != keys:
            raise RuntimeError(f"ranks reported different metric keys for {dataset_name}")
    arrays = {key: np.concatenate([payload[key] for payload in nonempty], axis=0) for key in keys}
    seq_ids = arrays.pop("seq_id").astype(np.int64).reshape(-1)
    means = {}
    per_seq = {}
    for key, value in arrays.items():
        flat = per_sequence(value)
        if flat.shape[0] != seq_ids.shape[0]:
            raise RuntimeError(f"{key} has {flat.shape[0]} rows, expected {seq_ids.shape[0]}")
        means[key] = float(np.mean(value))
        per_seq[key] = flat
    suffix_to_key = {}
    for _title, suffix in SUMMARY_COLUMNS:
        matches = [key for key in per_seq if key.endswith("/" + suffix)]
        if len(matches) != 1:
            raise RuntimeError(f"expected one {suffix} series, found {matches}")
        suffix_to_key[suffix] = matches[0]
    sequences = []
    for index, seq_id in enumerate(seq_ids.tolist()):
        row = {"seq_id": int(seq_id)}
        for title, suffix in SUMMARY_COLUMNS:
            row[title] = float(per_seq[suffix_to_key[suffix]][index])
        sequences.append(row)
    sequences.sort(key=lambda row: row["seq_id"])
    return {"dataset": dataset_name, "num_seqs": len(sequences), "means": means, "sequences": sequences}


def report(summary):
    dataset_name = summary["dataset"]
    print(f"Evaluation Results for {dataset_name}:", flush=True)
    if summary["num_seqs"] == 0:
        print("  no sequences", flush=True)
        print(f"{dataset_name} seqs 0", flush=True)
        return
    means = summary["means"]
    width = max(len(key) for key in means)
    for key, value in sorted(means.items()):
        print(f"  {key:<{width}}: {value:.4f}", flush=True)
    columns = ["seq_id"] + [title for title, _suffix in SUMMARY_COLUMNS]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for row in summary["sequences"]:
        cells = [str(row["seq_id"])] + [f"{row[title]:.4f}" for title in columns[1:]]
        rows.append("| " + " | ".join(cells) + " |")
    print("\n".join([header, separator, *rows]), flush=True)
    scores = "  ".join(
        f"{title} {means[f'{dataset_name}-metrics/mean/{suffix}']:.4f}"
        for title, suffix in SUMMARY_COLUMNS
    )
    print(f"{dataset_name} {scores}  seqs {summary['num_seqs']}", flush=True)


def print_metric_summary(summaries):
    rows = []
    for summary in summaries:
        name = summary["dataset"]
        means = summary["means"]
        values = []
        for _title, suffix in SUMMARY_COLUMNS:
            key = f"{name}-metrics/mean/{suffix}"
            values.append(float("nan") if key not in means else float(means[key]))
        rows.append((name, values))
    if len(rows) > 1:
        stacked = np.asarray([values for _name, values in rows], dtype=np.float64)
        rows.append(("average", stacked.mean(axis=0).tolist()))
    titles = [title for title, _suffix in SUMMARY_COLUMNS]
    name_width = max([len("dataset")] + [len(name) for name, _values in rows])
    width = 8
    header = f"{'dataset':<{name_width}}  " + "  ".join(f"{title:>{width}}" for title in titles)
    lines = ["Summary", header]
    for name, values in rows:
        cells = "  ".join(f"{value:{width}.4f}" for value in values)
        lines.append(f"{name:<{name_width}}  {cells}")
    print("\n".join(lines), flush=True)


def evaluate_dataset(name, model, abot, rank, world_size, device, tracker_hw):
    clips = list_clips(name)
    abot_hw = tuple(int(size) for size in abot.out_hw)
    indices = list(range(rank, len(clips), world_size))
    metric_rows = {}
    seq_ids = []
    progress = tqdm(indices, desc=f"rank {rank} {name}", dynamic_ncols=True, position=rank)
    for index in progress:
        seq_dir, n_frames = clips[index]
        started = time.perf_counter()
        clip = load_clip(seq_dir, index, n_frames, abot_hw)
        if clip is None:
            print(f"rank {rank}: skip {name} index {index}, no query tracks", flush=True)
            continue
        sample = SliceData.collate([clip]).to(device)
        native_hw = tuple(int(size) for size in sample.orig_resolution.reshape(-1)[:2])
        if tuple(sample.rgbs.shape[-2:]) != abot_hw:
            raise RuntimeError(f"{name} sample {index} is {tuple(sample.rgbs.shape[-2:])}, ABot resolution is {abot_hw}")
        if sample.gt_query_point.shape[1] == 0:
            print(f"rank {rank}: skip {name} index {index}, no query tracks", flush=True)
            continue
        with torch.inference_mode():
            worlds, visibs, frames, _steady_s = track_overlapped(
                model,
                abot,
                sample.rgbs[0],
                world_queries=lambda geometry, sample=sample: world_queries(geometry, sample),
                num_iters=NUM_ITERS,
                progress=False,
                tracker_hw=tracker_hw,
                focal_src_hw=native_hw,
                use_depth_roi=False,
            )
            tracked = apply_abot_geometry(sample, geometry_batch(frames))
            preds = Prediction(coords=worlds[None].float(), visibs=visibs[None].float())
            result = metrics.compute_metrics(sample=tracked, preds=preds)
        seq_id = int(sample.seq_id.reshape(-1)[0].item())
        seq_ids.append(np.int64(seq_id))
        for key, value in result.items():
            metric_rows.setdefault(f"{name}-metrics/mean/{key}", []).append(metric_row(value))
        elapsed = time.perf_counter() - started
        progress.set_postfix(seq=seq_id, tracks=int(sample.gt_query_point.shape[1]), fps=f"{preds.coords.shape[1] / elapsed:.2f}")
    progress.close()
    payload = {"seq_id": np.asarray(seq_ids, dtype=np.int64)}
    for key, rows in metric_rows.items():
        payload[key] = pack_rows(rows)
    return gather_objects(payload, world_size)


def main():
    parser = argparse.ArgumentParser(description="Evaluate StreamTAP3D on WorldTrack mini clips")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    args = parser.parse_args()
    names = parse_datasets(args.datasets)
    rank, world_size, _local_rank = setup_distributed()
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda", torch.cuda.current_device())
    tracker_hw = tuple(int(size) for size in RESOLUTION)
    model = build_model(tracker_hw)
    abot_net = load_abot(str(resolve(ABOT_CHECKPOINT)), ABOT_ATTENTION_BACKEND)
    if rank == 0:
        print(
            f"datasets={','.join(names)} tracker_hw={tracker_hw} max_frames=64 num_iters={NUM_ITERS} "
            f"world_size={world_size}",
            flush=True,
        )
    summaries = []
    for name in names:
        abot_hw = ABOT_RESOLUTION[name]
        abot = ABotFrameStream(abot_net, abot_hw)
        if rank == 0:
            print(f"{name} abot_hw={abot_hw} tracker_hw={tracker_hw}", flush=True)
        payloads = evaluate_dataset(name, model, abot, rank, world_size, device, tracker_hw)
        if rank == 0:
            summary = summarize(name, payloads)
            report(summary)
            summaries.append(summary)
    if rank == 0 and summaries:
        print_metric_summary(summaries)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
