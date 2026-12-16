"""Autograd binding for the full-quaternion Gaussian Fourier CUDA kernel."""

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
        name="_demo_gaussian_ft3d",
        sources=[
            str(src / "gaussian_ft3d_api.cpp"),
            str(src / "gaussian_ft3d_kernel.cu"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(int(os.environ.get("DEMO_VERBOSE_BUILD", "0"))),
    )


class _GaussianFT3DQuatFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        traj,
        mu,
        log_scale,
        quaternion,
        w_real,
        w_imag,
        omega_scale,
        norm_factor,
        min_scale,
        max_scale,
    ):
        if not traj.is_cuda:
            raise ValueError("gaussian_fourier_quat3d_cuda expects CUDA tensors.")
        ext = _load_extension()
        (out_real, out_imag) = ext.forward_quat(
            traj.contiguous(),
            mu.contiguous(),
            log_scale.contiguous(),
            quaternion.contiguous(),
            w_real.contiguous(),
            w_imag.contiguous(),
            float(omega_scale),
            float(norm_factor),
            float(min_scale),
            float(max_scale),
        )
        ctx.save_for_backward(traj, mu, log_scale, quaternion, w_real, w_imag)
        ctx.cfg = (
            float(omega_scale),
            float(norm_factor),
            float(min_scale),
            float(max_scale),
        )
        return torch.complex(out_real, out_imag)

    @staticmethod
    def backward(ctx, grad_output):
        (traj, mu, log_scale, quaternion, w_real, w_imag) = ctx.saved_tensors
        (omega_scale, norm_factor, min_scale, max_scale) = ctx.cfg
        grad_output = grad_output.contiguous().reshape(-1)
        ext = _load_extension()
        (g_mu, g_log_scale, g_quat, g_wr, g_wi) = ext.backward_quat(
            grad_output.real.contiguous(),
            grad_output.imag.contiguous(),
            traj.contiguous(),
            mu.contiguous(),
            log_scale.contiguous(),
            quaternion.contiguous(),
            w_real.contiguous(),
            w_imag.contiguous(),
            omega_scale,
            norm_factor,
            min_scale,
            max_scale,
        )
        return (None, g_mu, g_log_scale, g_quat, g_wr, g_wi, None, None, None, None)


def gaussian_fourier_quat3d_cuda(
    traj: torch.Tensor,
    mu: torch.Tensor,
    log_scale: torch.Tensor,
    quaternion: torch.Tensor,
    w_real: torch.Tensor,
    w_imag: torch.Tensor,
    omega_scale: float,
    norm_factor: float = 1.0,
    min_scale: float = 0.0001,
    max_scale: float = 10000.0,
) -> torch.Tensor:
    """Fused CUDA full-quaternion 3D Gaussian Fourier transform -> complex [S]."""
    if traj.ndim != 2 or traj.shape[-1] != 3:
        raise ValueError(f"Expected traj shape (S, 3), got {tuple(traj.shape)}.")
    if tuple(quaternion.shape) != (mu.shape[0], 4):
        raise ValueError(
            f"Expected quaternion shape ({mu.shape[0]}, 4), got {tuple(quaternion.shape)}."
        )
    return _GaussianFT3DQuatFunction.apply(
        traj,
        mu,
        log_scale,
        quaternion,
        w_real,
        w_imag,
        float(omega_scale),
        float(norm_factor),
        float(min_scale),
        float(max_scale),
    )
