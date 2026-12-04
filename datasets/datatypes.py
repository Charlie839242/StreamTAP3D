from typing import List, Union
import torch
import dataclasses

EPS = 1e-6

@dataclasses.dataclass
class SliceData:
    seq_name: Union[str, List[str]]
    seq_id: torch.Tensor # (b)
    sample_id: torch.Tensor # (b)
    visibs: torch.Tensor # (t, n)
    valids: torch.Tensor # (t, n)
    rgbs: torch.Tensor # (t, 3, h, w)
    orig_resolution: torch.Tensor # (2)

    gt_query_point: torch.Tensor # (n, 3)
    gt_intrinsics: torch.Tensor # (t, 3, 3)
    gt_extrinsics: torch.Tensor # (t, 4, 4)
    gt_trajs_3d: torch.Tensor # (t, n, 3)
    gt_depths: torch.Tensor # (t, h, w)

    est_query_point: torch.Tensor # (n, 3)
    est_intrinsics: torch.Tensor # (t, 3, 3)
    est_extrinsics: torch.Tensor # (t, 4, 4)
    est_trajs_3d: torch.Tensor # (t, n, 3)
    est_depths: torch.Tensor # (t, h, w)

    same_scale: bool
    skip_post_init: bool = False
    
    @torch.no_grad()
    def __post_init__(self):
        if self.skip_post_init:
            return
        assert isinstance(self.seq_name, (str, list)), "seq_name must be a string or a list of strings"
        assert isinstance(self.seq_id, torch.Tensor) and self.seq_id.dtype == torch.int32, "seq_id must be a int32 tensor"
        assert isinstance(self.sample_id, torch.Tensor) and self.sample_id.dtype == torch.int32, "sample_id must be a int32 tensor"
        assert isinstance(self.visibs, torch.Tensor) and self.visibs.dtype == torch.bool, "visibs must be a boolean tensor"
        assert isinstance(self.valids, torch.Tensor) and self.valids.dtype == torch.bool, "valids must be a boolean tensor"
        assert isinstance(self.rgbs, torch.Tensor) and self.rgbs.dtype == torch.float32, "rgbs must be a float32 tensor"
        assert isinstance(self.orig_resolution, torch.Tensor) and self.orig_resolution.dtype == torch.int32, "orig_resolution must be a int32 tensor"

        if len(self.rgbs.shape) == 4:
            assert self.rgbs.shape[1] == 3 and len(self.rgbs.shape) == 4, "the shape of rgbs must be (t, 3, h, w)"
        else:
            assert self.rgbs.shape[2] == 3 and len(self.rgbs.shape) == 5, "the shape of rgbs must be (b, t, 3, h, w)"
        assert self.rgbs.max() <= 1.0 + EPS and self.rgbs.min() >= -EPS, "rgbs must be in the range of [0, 1]"

        assert isinstance(self.gt_trajs_3d, torch.Tensor) and self.gt_trajs_3d.dtype == torch.float32, "gt_trajs_3d must be a float32 tensor"
        assert isinstance(self.est_trajs_3d, torch.Tensor) and self.est_trajs_3d.dtype == torch.float32, "est_trajs_3d must be a float32 tensor"
        
        assert isinstance(self.gt_depths, torch.Tensor) and self.gt_depths.dtype == torch.float32, "gt_depths must be a float32 tensor"
        assert isinstance(self.est_depths, torch.Tensor) and self.est_depths.dtype == torch.float32, "est_depths must be a float32 tensor"
        
        assert isinstance(self.gt_intrinsics, torch.Tensor) and self.gt_intrinsics.dtype == torch.float32, "gt_intrinsics must be a float32 tensor"
        assert isinstance(self.gt_extrinsics, torch.Tensor) and self.gt_extrinsics.dtype == torch.float32, "gt_extrinsics must be a float32 tensor"
        assert isinstance(self.est_intrinsics, torch.Tensor) and self.est_intrinsics.dtype == torch.float32, "est_intrinsics must be a float32 tensor"
        assert isinstance(self.est_extrinsics, torch.Tensor) and self.est_extrinsics.dtype == torch.float32, "est_extrinsics must be a float32 tensor"
        assert isinstance(self.gt_query_point, torch.Tensor) and self.gt_query_point.dtype == torch.float32, "gt_query_point must be a float32 tensor"
        assert isinstance(self.est_query_point, torch.Tensor) and self.est_query_point.dtype == torch.float32, "est_query_point must be a float32 tensor"

        assert torch.allclose(self.gt_query_point[..., 0], torch.round(self.gt_query_point[..., 0])), "the first dimension of gt_query_point must be integer"

        assert torch.allclose(self.est_query_point[..., 0], torch.round(self.est_query_point[..., 0])), "the first dimension of est_query_point must be integer"
        assert torch.allclose(self.gt_query_point[..., 0], self.est_query_point[..., 0]), "gt_query_point and est_query_point must have the same query frame"
        
        if not torch.isfinite(self.est_depths).all():
            raise Exception("est_depths is not finite")
        assert torch.isfinite(self.gt_depths).all(), "gt_depths must be finite"
        assert torch.isfinite(self.est_depths).all(), "est_depths must be finite"
        assert self.gt_depths.min() >= 0.0, "gt_depths must be non-negative"
        assert self.est_depths.min() >= 0.0, "est_depths must be non-negative"

        assert self.rgbs.shape[-2:] == self.est_depths.shape[-2:], "rgbs and est_depths must have the same size"
        assert self.est_depths.shape == self.gt_depths.shape, "est_depths and gt_depths must have the same shape"

    @staticmethod
    def collate(batch: List['SliceData']) -> 'SliceData':
        kwargs = {}
        for field in dataclasses.fields(SliceData):
            if isinstance(getattr(batch[0], field.name), torch.Tensor):
                kwargs[field.name] = torch.stack([getattr(item, field.name) for item in batch])
            elif field.name in ['same_scale', 'skip_post_init']:
                assert all(getattr(item, field.name) == batch[0].__dict__[field.name] for item in batch), "all items in the batch must have the same value for the field"
                kwargs[field.name] = getattr(batch[0], field.name)
            else:
                kwargs[field.name] = [getattr(item, field.name) for item in batch]
        return SliceData(**kwargs)

    def to(self, device: Union[str, torch.device]) -> 'SliceData':
        def _to_device(x):
            if isinstance(x, torch.Tensor):
                return x.to(device)
            return x
        return SliceData(**{k: _to_device(v) for k, v in self.__dict__.items()}) # type: ignore

    def copy(self) -> 'SliceData':
        d = self.__dict__.copy()
        if "skip_post_init" in d:
            d["skip_post_init"] = True
        r = SliceData(**d)
        r.skip_post_init = self.skip_post_init
        return r
