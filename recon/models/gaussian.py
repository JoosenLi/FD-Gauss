"""Complex full-covariance 3D Gaussian primitives with explicit amplitude conventions."""

from __future__ import annotations
import math
from typing import Literal, Optional, Sequence
import torch
from torch import Tensor, nn
from ..coordinates import normalized_grid_coords

CovarianceType = Literal["full_quaternion"]
AmplitudeParam = Literal["integrated_mass", "peak"]
_TWO_PI_32 = (2.0 * math.pi) ** 1.5


def scale_from_log(log_scale: Tensor, min_scale: float, max_scale: float) -> Tensor:
    return torch.exp(log_scale).clamp(min_scale, max_scale)


def normalize_quaternion(quaternion: Tensor) -> Tensor:
    return quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-08)


def rotation_from_quaternion(quaternion: Tensor) -> Tensor:
    """Rotation ``R`` [N,3,3] from a (not necessarily unit) quaternion ``(w,x,y,z)``."""
    q = normalize_quaternion(quaternion)
    (w, x, y, z) = (q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    return torch.stack(
        [
            torch.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                dim=-1,
            ),
            torch.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                dim=-1,
            ),
            torch.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                dim=-1,
            ),
        ],
        dim=-2,
    )


class StaticGaussian3D(nn.Module):
    """A set of ``N`` complex-weighted anisotropic 3D Gaussians on a fixed FOV."""

    def __init__(
        self,
        n_primitives: int,
        spatial_shape: Sequence[int],
        covariance_type: CovarianceType = "full_quaternion",
        amplitude_parameterization: AmplitudeParam = "integrated_mass",
        init_scale: float = 0.05,
        min_scale: float = 0.004,
        max_scale: float = 0.5,
        weight_std: float = 0.0001,
        initial_mu: Optional[Tensor] = None,
        initial_weights: Optional[Tensor] = None,
        initial_log_scale: Optional[Tensor] = None,
        initial_quaternion: Optional[Tensor] = None,
        mass_reference_volume: Optional[float] = None,
    ) -> None:
        super().__init__()
        if len(spatial_shape) != 3:
            raise ValueError(
                f"Expected spatial_shape=(X,Y,Z), got {tuple(spatial_shape)}"
            )
        self.n_primitives = int(n_primitives)
        self.spatial_shape = tuple((int(v) for v in spatial_shape))
        self.covariance_type = str(covariance_type)
        if self.covariance_type != "full_quaternion":
            raise ValueError("This demo uses full-quaternion Gaussian covariance.")
        self.amplitude_parameterization = str(amplitude_parameterization)
        if self.amplitude_parameterization not in ("integrated_mass", "peak"):
            raise ValueError(
                f"amplitude_parameterization must be 'integrated_mass' or 'peak', got {self.amplitude_parameterization!r}"
            )
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        mu = (
            torch.rand(self.n_primitives, 3) * 2.0 - 1.0
            if initial_mu is None
            else initial_mu.detach().clone().to(torch.float32)
        )
        self.mu = nn.Parameter(mu)
        log_scale = (
            torch.full((self.n_primitives, 3), math.log(float(init_scale)))
            if initial_log_scale is None
            else initial_log_scale.detach().clone().to(torch.float32)
        )
        self.log_scale = nn.Parameter(log_scale)
        if self.covariance_type == "full_quaternion":
            if initial_quaternion is None:
                quat = torch.zeros(self.n_primitives, 4)
                quat[:, 0] = 1.0
            else:
                quat = initial_quaternion.detach().clone().to(torch.float32)
            self.quaternion = nn.Parameter(quat)
        else:
            self.quaternion = None
        if initial_weights is None:
            w_real = torch.randn(self.n_primitives) * float(weight_std)
            w_imag = torch.randn(self.n_primitives) * float(weight_std)
        else:
            w = initial_weights.detach().clone().to(torch.complex64)
            (w_real, w_imag) = (w.real.clone(), w.imag.clone())
        self.w_real = nn.Parameter(w_real)
        self.w_imag = nn.Parameter(w_imag)
        reference = (
            self.gaussian_volume_factor().median().detach()
            if mass_reference_volume is None
            else torch.tensor(float(mass_reference_volume))
        )
        self.register_buffer("mass_reference_volume", reference.clamp_min(1e-12))

    def scale(self) -> Tensor:
        return scale_from_log(self.log_scale, self.min_scale, self.max_scale)

    def normalized_quaternion(self) -> Optional[Tensor]:
        if self.quaternion is None:
            return None
        return normalize_quaternion(self.quaternion)

    def rotation_matrix(self) -> Optional[Tensor]:
        """Rotation ``R`` [N,3,3] from the unit quaternion ``(w, x, y, z)``."""
        if self.quaternion is None:
            return None
        return rotation_from_quaternion(self.quaternion)

    def gaussian_volume_factor(self, log_scale: Optional[Tensor] = None) -> Tensor:
        """Integral of an unnormalized 3D Gaussian atom = ``(2*pi)^{3/2} prod(sigma)``."""
        values = self.log_scale if log_scale is None else log_scale
        sigma = torch.exp(values).clamp(self.min_scale, self.max_scale)
        return _TWO_PI_32 * sigma.prod(dim=-1)

    def peak_weight_components(
        self, log_scale: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        if self.amplitude_parameterization == "peak":
            return (self.w_real, self.w_imag)
        factor = self.mass_reference_volume / self.gaussian_volume_factor(log_scale)
        return (self.w_real * factor, self.w_imag * factor)

    def complex_weights(self) -> Tensor:
        return torch.complex(self.w_real, self.w_imag)

    def _exponent(self, coords: Tensor) -> Tensor:
        """Gaussian exponent ``0.5 (r-mu)^T Sigma^-1 (r-mu)`` -> [Q, N]."""
        diff = coords[:, None, :] - self.mu[None, :, :]
        rot = self.rotation_matrix()
        if rot is not None:
            diff = torch.einsum("qnj,njk->qnk", diff, rot)
        normed = diff / self.scale()[None, :, :]
        return 0.5 * normed.square().sum(dim=-1)

    def forward(self, coords: Tensor) -> Tensor:
        """Evaluate rho at continuous coordinates ``coords`` [Q, 3] -> complex [Q]."""
        basis = torch.exp(-self._exponent(coords))
        (w_real, w_imag) = self.peak_weight_components()
        return torch.complex(basis @ w_real, basis @ w_imag)

    def forward_cuda(self, coords: Tensor, cutoff_sigma: float = 0.0) -> Tensor:
        """Fused CUDA evaluation at ``coords`` [Q, 3] (full_quaternion only).

        Streams over primitives, so memory is O(Q) rather than the O(Q*N) of the dense
        PyTorch path (which cost 28 GB for a 64^3 render at 2000 primitives).
        """
        if self.covariance_type != "full_quaternion":
            raise ValueError("forward_cuda supports full_quaternion covariance only.")
        from ..cuda import gaussian_eval3d_cuda

        amp_mode = 1 if self.amplitude_parameterization == "integrated_mass" else 0
        return gaussian_eval3d_cuda(
            coords,
            self.mu,
            self.log_scale,
            self.quaternion,
            self.w_real,
            self.w_imag,
            amp_mode,
            float(self.mass_reference_volume),
            self.min_scale,
            self.max_scale,
            float(cutoff_sigma),
        )

    def render_flat(
        self,
        coords: Tensor,
        chunk_size: int = 8192,
        use_cuda: bool = True,
        cutoff_sigma: float = 0.0,
    ) -> Tensor:
        """Evaluate rho at [Q, 3]. ``use_cuda`` streams; the fallback is chunked dense."""
        if use_cuda and coords.is_cuda and (self.covariance_type == "full_quaternion"):
            return self.forward_cuda(coords, cutoff_sigma=cutoff_sigma)
        chunks = [
            self(coords[s : s + chunk_size])
            for s in range(0, coords.shape[0], chunk_size)
        ]
        return torch.cat(chunks, dim=0)

    def render_volume(
        self,
        spatial_shape: Optional[Sequence[int]] = None,
        cutoff_sigma: float = 6.0,
        use_cuda: bool = True,
    ) -> Tensor:
        """Rasterize rho onto a grid -> complex volume [X, Y, Z]."""
        shape = (
            self.spatial_shape
            if spatial_shape is None
            else tuple((int(v) for v in spatial_shape))
        )
        coords = normalized_grid_coords(
            shape, device=self.mu.device, dtype=self.mu.dtype
        )
        return self.render_flat(
            coords, use_cuda=use_cuda, cutoff_sigma=cutoff_sigma
        ).reshape(shape)

    render_image = render_volume

    @torch.no_grad()
    def clamp_parameters_(self) -> None:
        self.mu.data.clamp_(-1.2, 1.2)
        self.log_scale.data.clamp_(math.log(self.min_scale), math.log(self.max_scale))
        if self.quaternion is not None:
            self.quaternion.data /= self.quaternion.data.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-08)
