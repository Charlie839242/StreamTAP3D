from typing import Callable, List
from torch import nn


def build_mlp(
    input_size: int,
    output_size: int,
    hidden_size: int,
    n_layers: int,
    act_layer: Callable[[], nn.Module] = nn.GELU,
    last_act_layer: Callable[[], nn.Module] = nn.Identity,
    input_norm: Callable[[int], nn.Module] = nn.LayerNorm,
    output_norm: Callable[[int], nn.Module] = nn.Identity,
) -> nn.Module:
    layers: List[nn.Module] = [input_norm(input_size)] if input_norm is not None else []
    cur_size = input_size
    for _ in range(n_layers - 1):
        layers.append(nn.Linear(cur_size, hidden_size))
        layers.append(act_layer())
        cur_size = hidden_size
    layers.append(nn.Linear(cur_size, output_size))
    layers.append(last_act_layer())
    layers.append(output_norm(output_size))
    return nn.Sequential(*layers)
