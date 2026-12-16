"""Continuous-domain Gaussian total variation."""

from __future__ import annotations

import torch
import torch.utils.checkpoint
from torch import Tensor


def _sum_chunked(block, n: int, chunk: int, zero: Tensor, checkpoint: bool) -> Tensor:
    """``sum_i block(lo_i, hi_i)`` with optional per-block recompute in backward.

    The penalty below is a sum of independent blocks, each far larger than its
    scalar output (``O(chunk * N)`` intermediates for a
    single number). Recomputing them in backward is what keeps peak memory at one
    block instead of all of them -- the difference between 0.2 GB and several GB
    at the training scale of this project.
    """
    total = zero
    for lo in range(0, n, int(chunk)):
        hi = min(lo + int(chunk), n)
        if checkpoint and torch.is_grad_enabled():
            total = total + torch.utils.checkpoint.checkpoint(
                block, lo, hi, use_reentrant=False
            )
        else:
            total = total + block(lo, hi)
    return total


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _model_atoms(model) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """``(c_real, c_imag, sigma, R)`` in peak-height convention; ``R`` may be None."""
    c_real, c_imag = model.peak_weight_components()
    rot = model.rotation_matrix() if hasattr(model, "rotation_matrix") else None
    return c_real, c_imag, model.scale(), rot


def _covariance(sigma: Tensor, rot: Tensor | None, inverse: bool = False) -> Tensor:
    """``Sigma = R diag(sigma^2) R^T`` (or its inverse) -> [N, d, d]."""
    diag = sigma.square().reciprocal() if inverse else sigma.square()
    cov = torch.diag_embed(diag)
    return cov if rot is None else rot @ cov @ rot.transpose(-1, -2)


def _cuda_ok(model, use_cuda: bool) -> bool:
    """The fused kernels are 3D full-covariance only; everything else falls back."""
    return (
        bool(use_cuda)
        and model.mu.is_cuda
        and model.mu.shape[-1] == 3
        and model.mu.dtype == torch.float32
        and getattr(model, "covariance_type", "") == "full_quaternion"
    )


# --------------------------------------------------------------------------- #
# unbiased continuous-domain TV -- O(M N)
# --------------------------------------------------------------------------- #
def _grad_rho_block(model, coords: Tensor) -> Tensor:
    """Analytic ``grad rho`` at ``[Q, d]`` -> complex ``[Q, d]``, one block, no chunking.

    ``grad g_n = -R diag(sigma^-2) R^T (r - mu_n) g_n``, evaluated in the
    primitive's own frame so no ``d x d`` inverse is ever formed. Infinite support:
    no render cutoff, unlike the rasterized path.
    """
    c_real, c_imag, sigma, rot = _model_atoms(model)
    diff = coords[:, None, :] - model.mu[None, :, :]  # [Q,N,d]
    loc = diff if rot is None else torch.einsum("qnj,njk->qnk", diff, rot)
    u = loc / sigma[None]  # R^T diff / sigma
    g = torch.exp(-0.5 * u.square().sum(-1))  # [Q,N]
    v = u / sigma[None]  # diag(sigma^-2) R^T diff
    if rot is not None:
        v = torch.einsum("njk,qnk->qnj", rot, v)  # back to world frame
    v = -v * g[..., None]  # grad g_n  [Q,N,d]
    return torch.complex(
        torch.einsum("qnd,n->qd", v, c_real), torch.einsum("qnd,n->qd", v, c_imag)
    )


def _grad_rho_cuda(model, coords: Tensor) -> tuple[Tensor, Tensor]:
    """Fused ``grad rho`` -> ``(real, imag)`` [Q, 3]; geometry rebuilt in PyTorch."""
    from .cuda.gaussian_reg3d import grad_rho_cuda, pack_sym3

    c_real, c_imag, sigma, rot = _model_atoms(model)
    kinv = pack_sym3(_covariance(sigma, rot, inverse=True))
    return grad_rho_cuda(coords.contiguous(), model.mu, kinv, c_real, c_imag)


def sampled_tv(
    model,
    n_samples: int = 4096,
    delta: float = 1e-3,
    generator: torch.Generator | None = None,
    half_width: float = 1.0,
    grid_spacing: float | None = None,
    chunk: int = 512,
    checkpoint: bool = True,
    use_cuda: bool = True,
    points: Tensor | None = None,
) -> Tensor:
    """Monte-Carlo ``mean_q sqrt(|grad rho(r_q)|^2 + delta^2)`` at uniform ``r_q``.

    An unbiased estimate of the same Huber-TV functional the rasterized version
    computes, but at continuous coordinates with the analytic gradient: no grid,
    no ``3 sigma`` render cutoff, no finite-difference bias. Its variance is
    absorbed by SGD exactly as the k-space minibatch's is -- the gradient of a
    sum over a uniformly drawn subset is unbiased either way.

    ``grid_spacing`` rescales to the finite-difference convention of
    :func:`recon.regularization.complex_huber_tv`, which measures
    ``diff`` (= ``h * d rho/dx``) rather than the derivative. Pass ``2 / tv_size``
    to keep an existing TV weight meaning the same thing; without it the term is
    ``1/h`` (~24x at ``tv_size=48``) larger and the comparison silently becomes a
    regularization-strength sweep instead of a functional comparison.
    """
    dev, d = model.mu.device, model.mu.shape[-1]
    if points is None:
        pts = (
            torch.rand(
                int(n_samples), d, device=dev, generator=generator, dtype=model.mu.dtype
            )
            * 2.0
            - 1.0
        ) * float(half_width)
    else:  # fixed points: deterministic A/B and reproducible runs
        pts = points
    m = pts.shape[0]
    h2 = 1.0 if grid_spacing is None else float(grid_spacing) ** 2

    if _cuda_ok(model, use_cuda):
        # the Huber reduction stays in PyTorch: it is O(M) on a [M,3] tensor, so
        # fusing it would save nothing and would put delta/h into the kernel
        gre, gim = _grad_rho_cuda(model, pts)
        mag2 = (gre.square() + gim.square()).sum(-1) * h2
        return torch.sqrt(mag2 + float(delta) ** 2).mean()

    def block(lo: int, hi: int) -> Tensor:
        mag2 = _grad_rho_block(model, pts[lo:hi]).abs().square().sum(-1) * h2
        return torch.sqrt(mag2 + float(delta) ** 2).sum()

    return _sum_chunked(block, m, chunk, model.mu.new_zeros(()), checkpoint) / m
