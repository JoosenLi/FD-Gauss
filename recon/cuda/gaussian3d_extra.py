"""Differentiable, streaming 3D Gaussian volume rendering on CUDA."""

from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent
    return load(
        name="_demo_gaussian3d_extra",
        sources=[str(src / "gaussian3d_extra_kernel.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(int(os.environ.get("DEMO_VERBOSE_BUILD", "0"))),
    )


class _Eval3DFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        coords,
        mu,
        log_scale,
        quaternion,
        w_real,
        w_imag,
        amp_mode,
        mass_ref,
        min_scale,
        max_scale,
        cutoff_sigma,
    ):
        ext = _load_extension()
        (out_re, out_im) = ext.eval3d_forward(
            coords.contiguous(),
            mu.contiguous(),
            log_scale.contiguous(),
            quaternion.contiguous(),
            w_real.contiguous(),
            w_imag.contiguous(),
            int(amp_mode),
            float(mass_ref),
            float(min_scale),
            float(max_scale),
            float(cutoff_sigma),
        )
        ctx.save_for_backward(coords, mu, log_scale, quaternion, w_real, w_imag)
        ctx.cfg = (
            int(amp_mode),
            float(mass_ref),
            float(min_scale),
            float(max_scale),
            float(cutoff_sigma),
        )
        return torch.complex(out_re, out_im)

    @staticmethod
    def backward(ctx, grad_output):
        (coords, mu, log_scale, quaternion, w_real, w_imag) = ctx.saved_tensors
        (amp_mode, mass_ref, min_scale, max_scale, cutoff) = ctx.cfg
        g = grad_output.contiguous().reshape(-1)
        ext = _load_extension()
        (gmu, glogs, gquat, gwr, gwi) = ext.eval3d_backward(
            g.real.contiguous(),
            g.imag.contiguous(),
            coords.contiguous(),
            mu.contiguous(),
            log_scale.contiguous(),
            quaternion.contiguous(),
            w_real.contiguous(),
            w_imag.contiguous(),
            amp_mode,
            mass_ref,
            min_scale,
            max_scale,
            cutoff,
        )
        return (None, gmu, glogs, gquat, gwr, gwi, None, None, None, None, None)


def gaussian_eval3d_cuda(
    coords,
    mu,
    log_scale,
    quaternion,
    w_real,
    w_imag,
    amp_mode: int,
    mass_ref: float,
    min_scale: float,
    max_scale: float,
    cutoff_sigma: float = 0.0,
) -> torch.Tensor:
    """Streaming CUDA evaluation of 3D Gaussians at ``coords`` [Q, 3] -> complex [Q]."""
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(f"Expected coords shape (Q, 3), got {tuple(coords.shape)}.")
    return _Eval3DFunction.apply(
        coords,
        mu,
        log_scale,
        quaternion,
        w_real,
        w_imag,
        amp_mode,
        mass_ref,
        min_scale,
        max_scale,
        cutoff_sigma,
    )
