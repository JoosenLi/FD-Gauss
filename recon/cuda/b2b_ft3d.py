"""Wrapper for the fused multi-coil Gaussian FT used by the B2B baseline.

Same division of labour as :mod:`recon.cuda_analytic.gaussian_ktile3d`: the kernel sees
only ``Sigma``, ``mu``, a per-primitive amplitude and the per-coil complex weights, all
in trajectory units. Rebuilding those from the Cholesky factor ``L`` is an ``O(N)``
PyTorch expression, so autograd carries the triangular inverse and the ``1/det(L)``
amplitude without either entering CUDA.
"""

from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent
    return load(
        name="_demo_b2b_ft3d",
        sources=[str(src / "b2b_ft3d_kernel.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(int(os.environ.get("DEMO_VERBOSE_BUILD", "0"))),
    )


def pack_b2b_primitives(
    mu: Tensor, cov6: Tensor, amp: Tensor, omega_scale: float
) -> Tensor:
    """``[N, 12]``: ``(Sxx Syy Szz Sxy | Sxz Syz mux muy | muz amp - -)``.

    ``cov6`` is ``Sigma`` packed ``[xx, xy, xz, yy, yz, zz]``; ``omega_scale`` is folded
    in here so the kernel works directly in trajectory units.
    """
    s2 = float(omega_scale) ** 2
    (xx, xy, xz, yy, yz, zz) = (cov6[:, i] for i in range(6))
    zero = torch.zeros_like(amp)
    return torch.stack(
        [
            xx * s2,
            yy * s2,
            zz * s2,
            xy * s2,
            xz * s2,
            yz * s2,
            mu[:, 0] * omega_scale,
            mu[:, 1] * omega_scale,
            mu[:, 2] * omega_scale,
            amp,
            zero,
            zero,
        ],
        dim=-1,
    )


class _B2BFT(torch.autograd.Function):

    @staticmethod
    def forward(ctx, packed, w_real, w_imag, traj):
        ext = _load_extension()
        (out_r, out_i) = ext.b2b_forward(
            packed.contiguous(),
            w_real.contiguous(),
            w_imag.contiguous(),
            traj.contiguous(),
        )
        ctx.save_for_backward(packed, w_real, w_imag, traj)
        return torch.complex(out_r, out_i)

    @staticmethod
    def backward(ctx, grad_out):
        (packed, w_real, w_imag, traj) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        (g_prim, g_wr, g_wi) = _load_extension().b2b_backward(
            packed.contiguous(),
            w_real.contiguous(),
            w_imag.contiguous(),
            traj.contiguous(),
            grad_out.real.contiguous(),
            grad_out.imag.contiguous(),
        )
        return (g_prim, g_wr, g_wi, None)


def b2b_ft_cuda(packed: Tensor, w_real: Tensor, w_imag: Tensor, traj: Tensor) -> Tensor:
    """Predicted multi-coil k-space ``[C, M]`` for packed geometry and ``[N, C]`` weights."""
    return _B2BFT.apply(packed, w_real, w_imag, traj)
