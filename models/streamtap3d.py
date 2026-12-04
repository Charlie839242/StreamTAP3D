from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn

from types import SimpleNamespace
from utils.common_utils import project_queries, graph_safe_inverse

from .tracker2d import build_tracker2d
from .tracker3d import Tracker3D, invert_rigid


class _Tracker2DStepper:
    """One frame of the 2D branch, one iteration at a time, on a side CUDA stream unless inline.

    The updater and correlation run in bf16. The full-step graph uses inline: bf16 on a stream created during
    capture does not replay to the eager result.
    """

    def __init__(self, model: "StreamTAP3D", state: Dict[str, Any], frame_index: int, inline: bool = False):
        self.model = model
        self.state = state
        self.frame_index = frame_index
        self.stream = None if inline else model._tracker2d_side_stream(state["pred_coords"].device)
        self.frame = None
        self.started = False
        self.event = None
        self.pixels = None

    def launch(self):
        def run():
            if not self.started:
                self.frame = self.model.tracker2d.begin_frame(self.state, self.frame_index)
                self.started = True
            self.pixels = self.model.tracker2d.step_frame(self.frame)

        self.event = _run_tracker2d(self.stream, self.state["pred_coords"].device.type, run)

    def wait_pixels(self) -> torch.Tensor:
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)
        return self.pixels

    def finish(self):
        def run():
            self.model.tracker2d.end_frame(self.frame)

        self.event = _run_tracker2d(self.stream, self.state["pred_coords"].device.type, run)


def _tracker2d_autocast(device_type: str):
    """bf16 for the online updater and correlation.

    A capturing stream cannot keep the autocast weight cache: replay would reference casts freed after capture.
    """
    # The side stream is created during capture, and is_current_stream_capturing() can miss it.
    # A cached weight cast recorded there is freed before replay and the tracks come back wrong.
    return torch.autocast(
        device_type=device_type,
        dtype=torch.bfloat16,
        enabled=True,
        cache_enabled=False,
    )


def _run_tracker2d(stream, device_type: str, fn):
    """Queue ``fn`` on ``stream``. Returns an event the current stream can wait on, or None when inline."""
    if stream is None:
        with torch.no_grad():
            with _tracker2d_autocast(device_type):
                fn()
        return None
    with torch.cuda.stream(stream):
        with torch.no_grad():
            with _tracker2d_autocast("cuda"):
                fn()
    event = torch.cuda.Event()
    event.record(stream)
    return event


# end_frame replaces these. Predictions are written into the existing tensors.
_TRACKER2D_OWNED_KEYS = ("cache_vis", "cache_conf", "cache_corr", "cache_coords", "cache_valid")


def _tracker2d_owned(state: Any):
    """The cache and TTT tensors this step will read. end_frame assigns new ones."""
    t2d = state.tracker2d_state
    caches = {key: t2d[key] for key in _TRACKER2D_OWNED_KEYS}
    return caches, t2d.get("ttt_states")


def _commit_tracker2d_inplace(state: Any, caches: Dict[str, torch.Tensor], ttt):
    """Write end_frame's new tensors back into the ones this step read, and keep the state pointing at those."""
    t2d = state.tracker2d_state
    for key, original in caches.items():
        current = t2d[key]
        if current is not original:
            original.copy_(current)
            t2d[key] = original
    if ttt is not None and t2d.get("ttt_states") is not ttt:
        for old_layer, new_layer in zip(ttt, t2d["ttt_states"]):
            for name, old in old_layer.items():
                old.copy_(new_layer[name])
        t2d["ttt_states"] = ttt


class StreamTAP3D(nn.Module):
    """Streaming 3D point tracker in world coordinates, one frame per step, with isotropic normalization from frame 0.

    tracker2d (StreamTracker) tracks the queries in pixels. tracker3d (Tracker3D) refines them in 3D and snaps
    each iteration onto the rays of the 2D prediction.
    """

    def __init__(
        self,
        image_size: Tuple[int, int],
        corr_feature: dict,
        point_updater: dict,
        corr_levels: int = 4,
        time_emb_len: int = 16,
        input_cache_size: int = 15,
        ttt_layers: Tuple[int, ...] = (0, 1, 2),
        ttt_type: str = "linear",
        ttt_head_dim: int = 32,
        ttt_base_lr: float = 0.1,
        feature_dim: int = 128,
    ):
        super().__init__()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.tracker2d = build_tracker2d(self.image_size)
        self.tracker2d.eval()
        self.tracker3d = Tracker3D(
            image_size=self.image_size,
            corr_feature=corr_feature,
            point_updater=point_updater,
            corr_levels=corr_levels,
            time_emb_len=time_emb_len,
            input_cache_size=input_cache_size,
            ttt_layers=ttt_layers,
            ttt_type=ttt_type,
            ttt_head_dim=ttt_head_dim,
            ttt_base_lr=ttt_base_lr,
            feature_dim=feature_dim,
        )

    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """Finest feature map of this frame. rgb is (1, 3, H, W) in [0, 1], or already (1, 1, 3, H, W)."""
        video = (rgb.detach() * 255.0).float()
        if video.ndim == 4:
            video = video[None]
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            return self.tracker2d.encode_normalized(video).detach()

    def start(self, **kwargs):
        return self.online_start(**kwargs)

    def step(self, state, **kwargs):
        return self.online_step(state, **kwargs)

    def _tracker2d_side_stream(self, device: torch.device):
        """A non-default stream for the 2D branch. CPU execution stays on the current stream."""
        if device.type != "cuda":
            return None
        stream = getattr(self, "_tracker2d_stream", None)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._tracker2d_stream = stream
        return stream

    def _online_prepare_tracker2d(
        self,
        state: Any,
        fnet: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        inline: bool = False,
    ):
        """Build the Tracker2D state on frame 0, or point it at this frame's pyramid.

        extrinsics is world-to-camera for the frame-0 query projection, (1, 1, 4, 4).
        """
        pyramid = self.tracker2d.make_pyramid(fnet)
        if state.tracker2d_state is None:
            intrinsics_b = intrinsics[None, None].float() if intrinsics.ndim == 2 else intrinsics.float()
            pixels = project_queries(state.queries, intrinsics_b, extrinsics)
            tracker2d_state = self.tracker2d.build_state(pixels, pyramid)
            state.tracker2d_state = tracker2d_state
        else:
            state.tracker2d_state["fmaps_pyramid"] = pyramid
        if not inline:
            # the 2D branch reads the pyramid on its own stream; the pyramid was just built on the current one
            ready = torch.cuda.Event()
            ready.record()
            side = self._tracker2d_side_stream(fnet.device)
            if side is not None:
                side.wait_event(ready)
        return _Tracker2DStepper(self, state.tracker2d_state, state.frame_index, inline=inline)

    @torch.no_grad()
    def online_start(
        self,
        *,
        query_coords: torch.Tensor,
        num_iters: int,
        depth_roi: Optional[torch.Tensor] = None,
    ) -> Any:
        """
        Frame-by-frame tracking. query_coords (N, 3) are points of frame 0 in world coordinates.
        Pass frames to online_step in order. Normalization, query features and support points come from frame 0.
        """
        N = query_coords.shape[0]
        device = query_coords.device
        head_dim, tail_dim = self.tracker3d.input_cache_dims()
        return SimpleNamespace(
            num_iters=num_iters,
            depth_roi=depth_roi,
            queries=torch.cat([query_coords.new_zeros(1, N, 1), query_coords[None].float()], dim=-1),
            coords=query_coords[None, None].float().clone(),
            visibs=torch.zeros(1, 1, N, device=device, dtype=torch.float32),
            shared_corr_ctx=None,
            norm_stats=None,
            query_ctx=None,
            tracker2d_state=None,
            frame_index=0,
            cache_head=torch.zeros(N, self.tracker3d.input_cache_size, head_dim, device=device, dtype=torch.float32),
            cache_tail=torch.zeros(N, self.tracker3d.input_cache_size, tail_dim, device=device, dtype=torch.float32),
            cache_coords=torch.zeros(N, self.tracker3d.input_cache_size, 3, device=device, dtype=torch.float32),
            cache_valid=torch.zeros(N, self.tracker3d.input_cache_size, device=device, dtype=torch.bool),
            ttt_states=self.tracker3d.point_updater.ttt_init_states(N),
        )

    def _online_commit(self, state: Any, coords: torch.Tensor, visibs: torch.Tensor, memory_out: Dict[str, Any], inplace: bool):
        N = state.coords.shape[2]
        new_state = {"coords": coords, "visibs": visibs}
        frame_input = memory_out.pop("frame_input")
        for name, key in [("cache_head", "head"), ("cache_tail", "tail"), ("cache_coords", "coords")]:
            cache = getattr(state, name)
            new_state[name] = torch.cat([cache[:, 1:], frame_input[key][0, 0].float()[:, None]], dim=1)
        new_state["cache_valid"] = torch.cat([state.cache_valid[:, 1:], state.cache_valid.new_ones(N, 1)], dim=1)
        new_ttt = memory_out.pop("ttt_states")
        if inplace:
            for name, value in new_state.items():
                getattr(state, name).copy_(value)
            for old_layer, new_layer in zip(state.ttt_states, new_ttt):
                for key, value in new_layer.items():
                    old_layer[key].copy_(value)
        else:
            for name, value in new_state.items():
                setattr(state, name, value)
            state.ttt_states = new_ttt

    @torch.no_grad()
    def online_step(
        self,
        state: Any,
        *,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        fnet: torch.Tensor,
        inplace: bool = False,
        inline_tracker2d: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Track the next frame. rgb (1, 3, H, W) in [0, 1]; depth (H, W); intrinsics (3, 3); c2w (4, 4).
        fnet is this frame's shared visual encoder map (1, 1, C, H, W) or (1, C, H, W), already computed.
        inplace writes this frame into the existing state tensors. inline_tracker2d runs the 2D branch on the
        current stream; OnlineStepGraph uses both.
        Returns world coordinates (N, 3) and visibility logits (N,).
        The prediction stays in world coordinates. World-to-camera is the rigid inverse of c2w, which a CUDA graph can capture.
        """
        assert self.image_size == tuple(rgb.shape[-2:])
        fnet = fnet.detach()
        if fnet.ndim == 4:
            fnet = fnet[None]
        input_cache = {
            "head": state.cache_head.transpose(0, 1)[None],
            "tail": state.cache_tail.transpose(0, 1)[None],
            "coords": state.cache_coords.transpose(0, 1)[None],
            "valid": state.cache_valid[None],
        }
        memory_out = {}
        extrinsics = invert_rigid(c2w.float().view(1, 1, 4, 4))
        stepper = self._online_prepare_tracker2d(state, fnet, intrinsics, extrinsics, inline=inline_tracker2d)
        # end_frame assigns new cache tensors; the graph must copy them back into the ones this step reads
        owned = _tracker2d_owned(state) if inline_tracker2d else None
        # the first 2D iteration overlaps unproject and the 3D pyramid; the window joins it at the snap
        stepper.launch()
        norm_ctx = self.tracker3d.prepare_frame(state, fnet, depth, intrinsics, extrinsics=extrinsics)

        coords, visibs = self.tracker3d(
            norm_ctx=norm_ctx,
            num_iters=state.num_iters,
            coords_init=state.coords,
            visibs_init=state.visibs,
            track_mask=torch.ones(1, state.coords.shape[2], device=state.coords.device, dtype=torch.bool),
            memory_out=memory_out,
            input_cache=input_cache,
            ttt_states=state.ttt_states,
            snap_stepper=stepper,
        )
        self._online_commit(state, coords, visibs, memory_out, inplace)
        if owned is not None:
            _commit_tracker2d_inplace(state, *owned)
        state.frame_index += 1
        return coords[0, 0], visibs[0, 0]


def _slot_get(container, key):
    return container[key] if isinstance(container, dict) else getattr(container, key)


def _slot_set(container, key, value):
    if isinstance(container, dict):
        container[key] = value
    else:
        setattr(container, key, value)


class OnlineStepGraph:
    """
    StreamTAP3D.online_step of one tracking state, captured into a single CUDA graph.

    Build it on frame 2. Frame 0 has already run the pointops support search and the host syncs, and frame 1 has
    replaced every state tensor with a fresh contiguous one. Tracker2D stays on the capture stream so its bf16
    replay matches eager. The warmup and the capture both execute the step, and each result is discarded; the
    caller replays the frame it passed in.
    """

    def __init__(self, model: StreamTAP3D, state: Any, example_inputs: Dict[str, torch.Tensor]):
        assert getattr(model.tracker3d.corr_processor, "knn_backend", None) == "torch", "the online CUDA graph requires knn_backend=torch"
        assert state.shared_corr_ctx is not None and state.norm_stats is not None, "run frame 0 eagerly first"
        assert state.tracker2d_state is not None, "run frame 0 eagerly first"
        assert state.frame_index > 0, "capture after frame 0 so Tracker2D reads the previous prediction"
        self.model = model
        self.state = state
        self.static_inputs = {name: value.detach().clone() for name, value in example_inputs.items()}
        # capture is global, and frame 1 may still be finishing end_frame on the Tracker2D side stream
        torch.cuda.synchronize()
        owned = self._owned_tensors()
        assert all(tensor.is_contiguous() for _, _, tensor in owned), "run frame 1 eagerly first"
        snapshot = [tensor.clone() for _, _, tensor in owned]
        frame_index = state.frame_index

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._step()
        torch.cuda.current_stream().wait_stream(side)
        self._restore(owned, snapshot, frame_index)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        autocast_on = torch.is_autocast_enabled()
        autocast_dtype = torch.get_autocast_gpu_dtype() if autocast_on else torch.bfloat16
        with torch.autocast("cuda", enabled=autocast_on, dtype=autocast_dtype, cache_enabled=False):
            with torch.cuda.graph(self.graph):
                self.static_outputs = self._step()
        # capture executed the step; put the pre-step values back so the caller's replay is the one that counts
        self._restore(owned, snapshot, frame_index)
        state.frame_index = frame_index + 1
        del snapshot

    def _owned_tensors(self):
        """State tensors the step reads and writes. Feature pyramids are rebuilt from the static fnet and are not here."""
        state = self.state
        slots = []
        for name in ("coords", "visibs", "cache_head", "cache_tail", "cache_coords", "cache_valid"):
            slots.append((state, name))
        self._tracker_ttt = state.ttt_states
        for layer in self._tracker_ttt:
            for name in layer:
                slots.append((layer, name))
        t2d = state.tracker2d_state
        for key in _TRACKER2D_OWNED_KEYS + ("pred_coords", "pred_vis", "pred_conf"):
            slots.append((t2d, key))
        self._tracker2d_ttt = t2d.get("ttt_states")
        for layer in self._tracker2d_ttt or []:
            for name in layer:
                slots.append((layer, name))
        owned = []
        for container, key in slots:
            tensor = _slot_get(container, key)
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
                _slot_set(container, key, tensor)
            owned.append((container, key, tensor))
        return owned

    def _restore(self, owned, snapshot, frame_index: int):
        self.state.ttt_states = self._tracker_ttt
        if self._tracker2d_ttt is not None:
            self.state.tracker2d_state["ttt_states"] = self._tracker2d_ttt
        for (container, key, original), saved in zip(owned, snapshot):
            _slot_set(container, key, original)
            original.copy_(saved)
        self.state.frame_index = frame_index

    def _step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # linalg.inv cannot be captured. World-to-camera is the rigid inverse of c2w.
        # The 3x3 formula inverts the intrinsics.
        self.model.tracker3d._graph_safe_camera = True
        previous = graph_safe_inverse(True)
        try:
            # bf16 on a stream created during capture replays off the eager result. The capture stream matches.
            return self.model.step(
                self.state, **self.static_inputs, inplace=True, inline_tracker2d=True,
            )
        finally:
            self.model.tracker3d._graph_safe_camera = False
            graph_safe_inverse(previous)

    def __call__(self, **inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Same inputs and outputs as StreamTAP3D.online_step. Copies the inputs, then replays."""
        for name, value in inputs.items():
            self.static_inputs[name].copy_(value)
        self.graph.replay()
        return tuple(output.clone() for output in self.static_outputs)
