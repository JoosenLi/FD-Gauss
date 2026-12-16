"""Analytic 3D Gaussian Fourier transforms and Fourier-CSM frequency shifts."""

from __future__ import annotations
import math
from typing import Optional
import torch
from torch import Tensor
from .gaussian import StaticGaussian3D

_TWO_PI_32 = (2.0 * math.pi) ** 1.5


def resolve_frequency_scale_3d(
    model: StaticGaussian3D, frequency_scale="mri_nufft"
) -> float:
    """Map trajectory units to angular frequency: ``omega = scale * traj``."""
    if isinstance(frequency_scale, str):
        if frequency_scale.lower() != "mri_nufft":
            raise ValueError(f"unknown frequency_scale {frequency_scale!r}")
        return math.pi * max(model.spatial_shape)
    return float(frequency_scale)


def _amplitude(model: StaticGaussian3D, sigma: Tensor) -> Tensor:
    if model.amplitude_parameterization == "integrated_mass":
        return (
            torch.ones(model.n_primitives, device=sigma.device, dtype=sigma.dtype)
            * model.mass_reference_volume
        )
    return _TWO_PI_32 * sigma.prod(dim=-1)


def analytical_gaussian_fourier_3d(
    model: StaticGaussian3D,
    traj: Tensor,
    frequency_scale="mri_nufft",
    chunk_size: int = 4096,
    use_cuda: bool = False,
    use_tiled: bool = False,
) -> Tensor:
    """Predict object k-space by the infinite-support Gaussian Fourier transform."""
    if traj.ndim != 2 or traj.shape[-1] != 3:
        raise ValueError(f"Expected traj shape (S, 3), got {tuple(traj.shape)}.")
    omega_scale = resolve_frequency_scale_3d(model, frequency_scale)
    if use_tiled:
        if not traj.is_cuda:
            raise ValueError("Tiled Fourier transform requires CUDA.")
        from ..cuda.gaussian_ktile3d import tiled_fourier

        return tiled_fourier(model, traj, omega_scale, _amplitude(model, model.scale()))
    if use_cuda:
        if model.covariance_type != "full_quaternion":
            raise ValueError(
                "CUDA 3D Fourier supports full_quaternion covariance only."
            )
        if not traj.is_cuda:
            raise ValueError("use_cuda=True requires CUDA tensors.")
        from ..cuda import gaussian_fourier_quat3d_cuda

        (w_real, w_imag) = model.peak_weight_components()
        return gaussian_fourier_quat3d_cuda(
            traj,
            model.mu,
            model.log_scale,
            model.normalized_quaternion(),
            w_real.contiguous(),
            w_imag.contiguous(),
            omega_scale,
            1.0,
            model.min_scale,
            model.max_scale,
        )
    sigma = model.scale()
    amp = _amplitude(model, sigma)
    weights = model.complex_weights()
    rot = model.rotation_matrix()
    outputs = []
    for start in range(0, traj.shape[0], int(chunk_size)):
        k = traj[start : start + int(chunk_size)] * omega_scale
        phase = k @ model.mu.T
        k_local = (
            torch.einsum("sj,njk->snk", k, rot)
            if rot is not None
            else k[:, None, :].expand(-1, model.n_primitives, -1)
        )
        decay = 0.5 * (k_local * sigma[None, :, :]).square().sum(dim=-1)
        basis = torch.exp(-decay) * torch.exp(-1j * phase) * amp[None, :]
        outputs.append(basis @ weights)
    return torch.cat(outputs, dim=0)


def analytical_gaussian_fourier_basis_3d(
    model: StaticGaussian3D,
    traj: Tensor,
    frequency_scale="mri_nufft",
    chunk_size: int = 4096,
) -> Tensor:
    """Build the [S, N] complex basis for least-squares weight initialization."""
    omega_scale = resolve_frequency_scale_3d(model, frequency_scale)
    sigma = model.scale()
    amp = _amplitude(model, sigma)
    rot = model.rotation_matrix()
    outputs = []
    for start in range(0, traj.shape[0], int(chunk_size)):
        k = traj[start : start + int(chunk_size)] * omega_scale
        phase = k @ model.mu.T
        k_local = (
            torch.einsum("sj,njk->snk", k, rot)
            if rot is not None
            else k[:, None, :].expand(-1, model.n_primitives, -1)
        )
        decay = 0.5 * (k_local * sigma[None, :, :]).square().sum(dim=-1)
        outputs.append(torch.exp(-decay) * torch.exp(-1j * phase) * amp[None, :])
    return torch.cat(outputs, dim=0)


def shifted_coil_trajectory_3d(
    traj: Tensor, coil_freqs: Tensor, omega_scale: float
) -> Tensor:
    """Precompute the batched shifted trajectory ``[V*S, 3]`` for the coil shift trick.

    Worth more in 3D than in 2D: ``V = L^3`` (125 for L=5) rather than ``L^2``, so this
    tensor is both larger and rebuilt on every training step if not cached.
    """
    shifts = coil_freqs / float(omega_scale)
    return (traj[None, :, :] - shifts[:, None, :]).reshape(-1, 3).contiguous()


def coil_gaussian_fourier_3d(
    model: StaticGaussian3D,
    traj: Tensor,
    coil_freqs: Tensor,
    coil_coeffs: Tensor,
    use_cuda: bool = False,
    use_tiled: bool = False,
    batched_traj: Optional[Tensor] = None,
    freq_chunk: int = 0,
) -> Tensor:
    """Multi-coil 3D analytical FT via the sinusoidal-CSM shift trick -> [C, S].

    ``m_c(omega) = sum_v s_{c,v} rho_hat(omega - v)``; a shift ``v`` in angular units
    is a shift ``v / omega_scale`` in trajectory units. All ``V`` shifted copies are
    evaluated in one fused launch on the batched trajectory. ``freq_chunk > 0``
    processes the frequencies in groups instead, trading launches for peak memory --
    useful in 3D where ``V*S`` can be very large.
    """
    omega_scale = resolve_frequency_scale_3d(model, "mri_nufft")
    (v_count, s_count) = (int(coil_freqs.shape[0]), int(traj.shape[0]))
    coeffs = coil_coeffs.to(torch.complex64)
    if freq_chunk and freq_chunk < v_count:
        out = torch.zeros(
            coeffs.shape[0], s_count, dtype=torch.complex64, device=traj.device
        )
        for v0 in range(0, v_count, int(freq_chunk)):
            v1 = min(v0 + int(freq_chunk), v_count)
            bt = shifted_coil_trajectory_3d(traj, coil_freqs[v0:v1], omega_scale)
            pred = analytical_gaussian_fourier_3d(
                model, bt, use_cuda=use_cuda, use_tiled=use_tiled
            )
            out = out + coeffs[:, v0:v1] @ pred.reshape(v1 - v0, s_count)
        return out
    if batched_traj is None:
        batched_traj = shifted_coil_trajectory_3d(traj, coil_freqs, omega_scale)
    pred = analytical_gaussian_fourier_3d(
        model, batched_traj, use_cuda=use_cuda, use_tiled=use_tiled
    )
    return coeffs @ pred.reshape(v_count, s_count)
