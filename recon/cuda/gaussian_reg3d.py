"""Wrappers for the fused 3D spatial-regularizer kernels.

The entry point deliberately takes *geometry*, not model parameters: ``Sigma^-1``
packed symmetric, plus the complex peak coefficient. Rebuilding those from
``(log_scale, quaternion, w)`` is an ``O(N)`` PyTorch expression that autograd
differentiates for free, which keeps the quaternion normalization Jacobian, the
scale clamp and the peak/integrated_mass convention in exactly one place --
:class:`recon.models.gaussian.StaticGaussian3D` -- instead of duplicating
them in CUDA as ``gaussian3d_extra_kernel.cu`` has to.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor

_SYM = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent
    return load(
        name="_demo_gaussian_reg3d",
        sources=[str(src / "gaussian_reg3d_kernel.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(int(os.environ.get("DEMO_VERBOSE_BUILD", "0"))),
    )


def pack_sym3(m: Tensor) -> Tensor:
    """``[N,3,3]`` symmetric -> ``[N,6]`` packed ``[xx, xy, xz, yy, yz, zz]``."""
    return torch.stack([m[:, i, j] for i, j in _SYM], dim=-1).contiguous()


class _GradRho(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pts, mu, kinv, c_real, c_imag, chunk):
        ext = _load_extension()
        gre, gim = ext.grad_rho_forward(
            pts.contiguous(),
            mu.contiguous(),
            kinv.contiguous(),
            c_real.contiguous(),
            c_imag.contiguous(),
            int(chunk),
        )
        ctx.save_for_backward(pts, mu, kinv, c_real, c_imag)
        return gre, gim

    @staticmethod
    def backward(ctx, g_re, g_im):
        pts, mu, kinv, c_real, c_imag = ctx.saved_tensors
        gmu, gkinv, gcr, gci = _load_extension().grad_rho_backward(
            g_re.contiguous(),
            g_im.contiguous(),
            pts.contiguous(),
            mu.contiguous(),
            kinv.contiguous(),
            c_real.contiguous(),
            c_imag.contiguous(),
        )
        return None, gmu, gkinv, gcr, gci, None


def grad_rho_cuda(
    pts: Tensor,
    mu: Tensor,
    kinv: Tensor,
    c_real: Tensor,
    c_imag: Tensor,
    chunk: int = 1024,
) -> tuple[Tensor, Tensor]:
    """``grad rho`` at ``pts`` [M,3] -> ``(real, imag)`` parts, each ``[M,3]``.

    ``kinv`` is ``Sigma^-1`` packed as [N,6]; ``c`` is the peak-height coefficient.
    """
    return _GradRho.apply(pts, mu, kinv, c_real, c_imag, chunk)
