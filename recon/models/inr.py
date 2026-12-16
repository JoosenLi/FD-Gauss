"""Hash-grid implicit neural representation baseline (tiny-cuda-nn), 3D."""

from __future__ import annotations
from typing import Any
import torch
from torch import Tensor, nn


def default_hashinr_config() -> dict[str, Any]:
    """Reconstruction utility."""
    return {
        "encoding": {
            "otype": "HashGrid",
            "n_levels": 8,
            "n_features_per_level": 2,
            "log2_hashmap_size": 11,
            "base_resolution": 16,
            "per_level_scale": 1.35,
        },
        "network": {
            "otype": "FullyFusedMLP",
            "activation": "ReLU",
            "output_activation": "None",
            "n_neurons": 32,
            "n_hidden_layers": 2,
        },
    }


class HashINR(nn.Module):
    """tiny-cuda-nn HashGrid + MLP mapping ``[Q, 3] -> [Q, 2]`` (complex)."""

    def __init__(self, config: dict[str, Any] | None = None, ndim: int = 3) -> None:
        super().__init__()
        import tinycudann as tcnn

        cfg = config or default_hashinr_config()
        self.ndim = int(ndim)
        self.net = tcnn.NetworkWithInputEncoding(
            n_input_dims=int(ndim),
            n_output_dims=2,
            encoding_config=cfg["encoding"],
            network_config=cfg["network"],
        )

    def forward(self, coords: Tensor) -> Tensor:
        x = (coords + 1.0) * 0.5
        with torch.cuda.device(coords.device):
            out = self.net(x.contiguous()).float()
        return torch.complex(out[..., 0], out[..., 1])

    def render_image(self, spatial_shape, cutoff_sigma: float = 0.0) -> Tensor:
        from ..coordinates import normalized_grid_coords

        shape = tuple((int(v) for v in spatial_shape))
        coords = normalized_grid_coords(shape, device=next(self.parameters()).device)
        return self.render_flat(coords).reshape(shape)

    def render_flat(self, coords: Tensor, chunk_size: int = 131072) -> Tensor:
        return torch.cat(
            [
                self(coords[s : s + chunk_size])
                for s in range(0, coords.shape[0], chunk_size)
            ],
            dim=0,
        )
