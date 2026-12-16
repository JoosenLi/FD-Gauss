"""Tiled infinite-support Gaussian Fourier transform; no frequency culling."""

import os
from pathlib import Path
from functools import lru_cache
import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent
    return load(
        name="_demo_gaussian_ktile3d",
        sources=[str(src / "gaussian_ktile3d_kernel.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(int(os.environ.get("DEMO_VERBOSE_BUILD", "0"))),
    )


class _KTileFT(torch.autograd.Function):

    @staticmethod
    def forward(ctx, packed, traj, blk_cnt, cutoff, half_tau2):
        ext = _load_extension()
        (out_r, out_i) = ext.ktile_forward(
            packed.contiguous(), traj, blk_cnt, float(half_tau2)
        )
        ctx.save_for_backward(packed, traj, cutoff)
        ctx.half_tau2 = float(half_tau2)
        return torch.complex(out_r, out_i)

    @staticmethod
    def backward(ctx, grad_out):
        (packed, traj, cutoff) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        tg = torch.cat([traj, grad_out.real.unsqueeze(-1)], dim=-1).contiguous()
        g = _load_extension().ktile_backward(
            packed.contiguous(), tg, grad_out.imag.contiguous(), cutoff, ctx.half_tau2
        )
        return (g, None, None, None, None)


def pack_primitives(
    mu: Tensor, cov6: Tensor, c_real: Tensor, c_imag: Tensor, omega_scale: float
) -> Tensor:
    s2 = float(omega_scale) ** 2
    (xx, xy, xz, yy, yz, zz) = (cov6[:, i] for i in range(6))
    return torch.stack(
        [
            xx * s2,
            yy * s2,
            zz * s2,
            xy * s2,
            xz * s2,
            yz * s2,
            c_real,
            c_imag,
            mu[:, 0] * omega_scale,
            mu[:, 1] * omega_scale,
            mu[:, 2] * omega_scale,
            torch.zeros_like(c_real),
        ],
        dim=-1,
    )


def tiled_fourier(model, traj, omega_scale, amplitude):
    sigma = model.scale()
    rotation = model.rotation_matrix()
    covariance = (
        rotation @ torch.diag_embed(sigma.square()) @ rotation.transpose(-1, -2)
    )
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    cov6 = torch.stack([covariance[:, i, j] for i, j in pairs], dim=-1)
    weights = model.complex_weights() * amplitude
    packed = pack_primitives(model.mu, cov6, weights.real, weights.imag, omega_scale)
    count = torch.full(
        ((len(traj) + 255) // 256,),
        model.n_primitives,
        dtype=torch.int32,
        device=traj.device,
    )
    cutoff = torch.full(
        (model.n_primitives,), len(traj), dtype=torch.int32, device=traj.device
    )
    return _KTileFT.apply(packed, traj.contiguous(), count, cutoff, float("inf"))
