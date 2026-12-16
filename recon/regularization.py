"""Complex Huber total variation for grid reconstructions."""

from __future__ import annotations
import torch
from torch import Tensor


def complex_huber_tv(image: Tensor, delta: float = 0.001) -> Tensor:
    """Isotropic Huber-smoothed total variation of a complex 2D image or 3D volume.

    ``TV = mean_j sqrt(sum_axes |d_axis_j|^2 + delta^2)`` over interior samples. The
    ``delta`` floor keeps it differentiable at zero gradient (Huber form). Suited to
    piecewise-constant objects (e.g. Shepp-Logan). The dimension is taken from
    ``image.ndim`` so 2D and 3D share one implementation.
    """
    ndim = image.ndim
    if ndim not in (2, 3):
        raise ValueError(f"complex_huber_tv expects a 2D or 3D array, got {ndim}D.")
    interior = tuple((slice(0, s - 1) for s in image.shape))
    mag2 = None
    for ax in range(ndim):
        d = torch.diff(image, dim=ax)
        term = d[interior].abs().square()
        mag2 = term if mag2 is None else mag2 + term
    return torch.sqrt(mag2 + float(delta) ** 2).mean()
