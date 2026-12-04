import torch.nn as nn
from .efficient_updateformer import EfficientUpdateFormer

def load_point_updater(config: dict, **extra_kwargs) -> nn.Module:
    name = config["name"]
    kwargs = {k: v for k, v in config.items() if k != "name"}
    kwargs.update(extra_kwargs)
    if name == "efficient_updateformer":
        return EfficientUpdateFormer(**kwargs)
    else:
        raise ValueError(f"Unknown point updater: {name}")
