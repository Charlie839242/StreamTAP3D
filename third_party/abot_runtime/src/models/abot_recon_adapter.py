from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Iterable

import torch
import torch.nn as nn


# abot_runtime/src/models -> third_party/ABot-Recon
ABOT_REPO_ROOT = Path(__file__).resolve().parents[3] / "ABot-Recon"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[4] / "checkpoints" / "abot_recon.safetensors"
# decode() concatenates the last two decoder layers (34+35) into 2048-d fused
# hidden and feeds that to point_decoder. Hook the input so we match depth.
FUSED_TOKEN_DIM = 2048
PATCH_START_IDX = 5


def resolve_abot_device(device: str) -> str:
    """Map bare 'cuda' onto this rank's GPU so DDP workers do not all init on cuda:0."""
    requested = str(device)
    if requested != "cuda":
        return requested
    if not torch.cuda.is_available():
        return "cpu"
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        return f"cuda:{int(local_rank)}"
    return f"cuda:{torch.cuda.current_device()}"


def _ensure_abot_import_path() -> None:
    root = str(ABOT_REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _hidden_from_pre_hook_inputs(inputs: object) -> torch.Tensor:
    if not isinstance(inputs, tuple) or not inputs:
        raise TypeError(
            "ABot point_decoder pre-hook expected a non-empty input tuple, got "
            f"{type(inputs).__name__}"
        )
    hidden = inputs[0]
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise TypeError(
            "ABot point_decoder pre-hook expected a 3D fused hidden tensor, got "
            f"{type(hidden).__name__}"
            + (f" shape {tuple(hidden.shape)}" if isinstance(hidden, torch.Tensor) else "")
        )
    if hidden.shape[-1] != FUSED_TOKEN_DIM:
        raise ValueError(
            "ABot fused tokens must have "
            f"{FUSED_TOKEN_DIM} channels, got {hidden.shape[-1]}"
        )
    return hidden


class ABotReconAdapter(nn.Module):
    """Frozen ABot-Recon geometry backend with LingBot-compatible outputs."""

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        attention_backend: str = "sdpa",
        amp_dtype: str = "bf16",
        loop_closure: bool = False,
        device: str = "cuda",
        network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.amp_dtype = str(amp_dtype)
        self.device_name = resolve_abot_device(device)
        self.patch_start_idx = PATCH_START_IDX
        if network is not None:
            self.network = network
        else:
            self.network = self._load_network(
                checkpoint=Path(checkpoint),
                attention_backend=attention_backend,
                amp_dtype=self.amp_dtype,
                loop_closure=loop_closure,
                device=self.device_name,
            )
        self.requires_grad_(False)
        self.train(False)

    @staticmethod
    def _load_network(
        *,
        checkpoint: Path,
        attention_backend: str,
        amp_dtype: str,
        loop_closure: bool,
        device: str,
    ) -> nn.Module:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"ABot-Recon checkpoint not found: {checkpoint}")
        _ensure_abot_import_path()
        from abot_recon.config import InferenceConfig
        from abot_recon.model import build_model

        config = InferenceConfig().override(
            checkpoint=checkpoint,
            attention_backend=attention_backend,
            amp_dtype=amp_dtype,
            loop_closure=loop_closure,
            device=device,
        )
        runtime = build_model(config)
        return runtime.network

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def _install_token_hooks(self) -> tuple[list[torch.utils.hooks.RemovableHandle], list[torch.Tensor]]:
        point_decoder = getattr(self.network, "point_decoder", None)
        if point_decoder is None:
            raise AttributeError(
                "ABot network has no point_decoder to collect fused 34+35 tokens from"
            )
        collected: list[torch.Tensor] = []

        def hook(_module, inputs):
            hidden = _hidden_from_pre_hook_inputs(inputs)
            collected.append(
                hidden.reshape(hidden.shape[0], 1, hidden.shape[1], hidden.shape[2])
            )

        handle = point_decoder.register_forward_pre_hook(hook)
        return [handle], collected

    def _stream_frames(self, images: torch.Tensor) -> Iterable[torch.Tensor]:
        for frame_idx in range(images.shape[1]):
            yield images[:, frame_idx : frame_idx + 1]

    def _infer(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        reset = getattr(self.network, "reset", None)
        if reset is not None:
            reset()
        else:
            manager = getattr(self.network, "_paged_manager", None)
            if manager is not None:
                manager.reset()

        handles, collected = self._install_token_hooks()
        dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        compute_dtype = dtype_map.get(self.amp_dtype, torch.bfloat16)
        device_type = "cuda" if images.device.type == "cuda" else "cpu"
        autocast_enabled = device_type == "cuda" and compute_dtype != torch.float32
        try:
            with torch.autocast(
                device_type=device_type,
                dtype=compute_dtype,
                enabled=autocast_enabled,
            ):
                raw = self.network.inference_stream_iter(
                    self._stream_frames(images),
                    num_frames=images.shape[1],
                    output_keys=("camera_poses", "local_points", "conf"),
                )
        finally:
            for handle in handles:
                handle.remove()

        if len(collected) != images.shape[1]:
            raise RuntimeError(
                "ABot point_decoder produced "
                f"{len(collected)} fused-token frames, expected {images.shape[1]}"
            )
        raw["aggregated_tokens_list"] = [torch.cat(collected, dim=1)]
        return raw

    @staticmethod
    def _as_local_points(local_points: torch.Tensor) -> torch.Tensor:
        if local_points.ndim != 5 or local_points.shape[-1] != 3:
            raise ValueError(
                f"Expected ABot local_points shape [B,S,H,W,3], got {tuple(local_points.shape)}"
            )
        return local_points

    @staticmethod
    def _as_camera_poses(camera_poses: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
        if camera_poses.ndim == 3 and camera_poses.shape[-2:] == (4, 4):
            camera_poses = camera_poses.unsqueeze(0)
        if camera_poses.shape != (batch_size, num_frames, 4, 4):
            raise ValueError(
                "Expected ABot camera_poses shape "
                f"[B,S,4,4]=[{batch_size},{num_frames},4,4], got {tuple(camera_poses.shape)}"
            )
        return camera_poses

    @staticmethod
    def _as_confidence(
        conf: torch.Tensor | None,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if conf is None:
            return torch.ones(batch_size, num_frames, height, width, device=device, dtype=dtype)
        if conf.ndim == 5 and conf.shape[-1] == 1:
            conf = conf[..., 0]
        if conf.shape != (batch_size, num_frames, height, width):
            raise ValueError(
                "Expected ABot confidence shape "
                f"[B,S,H,W]=[{batch_size},{num_frames},{height},{width}], got {tuple(conf.shape)}"
            )
        return torch.sigmoid(conf)
