from typing import Sequence
import torch
from torch import Tensor


def normalized_grid_coords(
    spatial_shape: Sequence[int], device=None, dtype=torch.float32
) -> Tensor:
    """Return voxel-center coordinates on the normalized ``[-1, 1)`` grid, ``[prod, D]``.

    Axis ``a`` of size ``S`` maps index ``n`` to ``(n - S//2) / (Nmax/2)`` so the
    largest axis spans ``[-1, 1)``. Ordering is row-major (``indexing="ij"``),
    matching ``Tensor.reshape(*spatial_shape)``. Works for any dimension (2D and
    3D share this convention).
    """
    shape = tuple((int(v) for v in spatial_shape))
    n_max = max(shape)
    axes = [
        (torch.arange(s, device=device, dtype=dtype) - s // 2) / (n_max / 2.0)
        for s in shape
    ]
    grids = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([g.reshape(-1) for g in grids], dim=-1)


def voxel_average_3d(volume: Tensor) -> Tensor:
    """Average each 2 x 2 x 2 block onto the reconstruction grid."""
    x, y, z = (int(n) // 2 for n in volume.shape)
    return volume.reshape(x, 2, y, 2, z, 2).mean(dim=(1, 3, 5))
