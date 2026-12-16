"""B2B -- "Back to Basis: Spatially Continuous MRF with Adaptive Gaussians"."""

from __future__ import annotations
import math
import time
from typing import Any, Optional
import torch
from torch import Tensor, nn
from .coordinates import normalized_grid_coords
from .models.gaussian import StaticGaussian3D
from .losses import make_data_term

_TWO_PI_32 = (2.0 * math.pi) ** 1.5


class B2BGaussian3D(nn.Module):
    """Shared Gaussian geometry with per-coil complex weights."""

    def __init__(
        self,
        n_primitives: int,
        n_coils: int,
        spatial_shape,
        init_scale: float = 0.05,
        min_scale: float = 0.008,
        max_scale: float = 0.4,
        initial_mu: Optional[Tensor] = None,
        weight_std: float = 0.0001,
    ):
        super().__init__()
        self.n_primitives = int(n_primitives)
        self.n_coils = int(n_coils)
        self.spatial_shape = tuple((int(v) for v in spatial_shape))
        (self.min_scale, self.max_scale) = (float(min_scale), float(max_scale))
        n = self.n_primitives
        mu = (
            torch.rand(n, 3) * 2 - 1
            if initial_mu is None
            else initial_mu.detach().clone().to(torch.float32)
        )
        self.mu = nn.Parameter(mu)
        self.l_log_iso = nn.Parameter(torch.full((n, 1), -math.log(float(init_scale))))
        self.l_log_aniso = nn.Parameter(torch.zeros(n, 3))
        self.l_off = nn.Parameter(torch.zeros(n, 3))
        self.w_real = nn.Parameter(torch.randn(n, self.n_coils) * float(weight_std))
        self.w_imag = nn.Parameter(torch.randn(n, self.n_coils) * float(weight_std))

    def l_log_diag(self) -> Tensor:
        """``log diag(L)``, clamped so sigma stays in the same band as every other arm."""
        v = self.l_log_iso + self.l_log_aniso
        return v.clamp(-math.log(self.max_scale), -math.log(self.min_scale))

    def covariance6(self) -> Tensor:
        """``Sigma`` packed ``[xx, xy, xz, yy, yz, zz]`` from ``Sigma = L^-1 L^-T``."""
        d = self.l_log_diag().exp()
        (a, b, c) = (d[:, 0], d[:, 1], d[:, 2])
        (p, q, r) = (self.l_off[:, 0], self.l_off[:, 1], self.l_off[:, 2])
        (m11, m22, m33) = (1.0 / a, 1.0 / b, 1.0 / c)
        m21 = -p / (a * b)
        m32 = -r / (b * c)
        m31 = (p * r - b * q) / (a * b * c)
        return torch.stack(
            [
                m11 * m11,
                m21 * m11,
                m31 * m11,
                m21 * m21 + m22 * m22,
                m31 * m21 + m32 * m22,
                m31 * m31 + m32 * m32 + m33 * m33,
            ],
            dim=-1,
        )

    def amplitude(self) -> Tensor:
        """``(2 pi)^{3/2} / det(L)`` -- the integral of a unit-peak Gaussian."""
        return _TWO_PI_32 * torch.exp(-self.l_log_diag().sum(dim=-1))

    def sigma(self) -> Tensor:
        """Per-primitive principal standard deviations ``[N, 3]`` (eigen-decomposed)."""
        return self._eig()[0]

    def _eig(self) -> tuple[Tensor, Tensor]:
        c6 = self.covariance6().detach()
        cov = torch.zeros(self.n_primitives, 3, 3, device=c6.device, dtype=c6.dtype)
        for (i, j), k in zip(
            ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)), range(6)
        ):
            cov[:, i, j] = c6[:, k]
            cov[:, j, i] = c6[:, k]
        (evals, evecs) = torch.linalg.eigh(cov)
        return (evals.clamp_min(1e-20).sqrt(), evecs)

    def complex_weights(self) -> Tensor:
        return torch.complex(self.w_real, self.w_imag)

    def n_parameters(self) -> int:
        return sum((p.numel() for p in self.parameters()))

    def packed(self, omega_scale: float) -> Tensor:
        from .cuda.b2b_ft3d import pack_b2b_primitives

        return pack_b2b_primitives(
            self.mu, self.covariance6(), self.amplitude(), omega_scale
        )

    def kspace(
        self, traj: Tensor, omega_scale: float, use_cuda: bool = True, chunk: int = 2048
    ) -> Tensor:
        """Predicted multi-coil k-space ``[C, S]`` at ``traj`` [S, 3]."""
        if use_cuda and traj.is_cuda and self.mu.is_cuda:
            from .cuda.b2b_ft3d import b2b_ft_cuda

            return b2b_ft_cuda(self.packed(omega_scale), self.w_real, self.w_imag, traj)
        return self._kspace_reference(traj, omega_scale, chunk)

    def _kspace_reference(
        self, traj: Tensor, omega_scale: float, chunk: int = 2048
    ) -> Tensor:
        """Chunked PyTorch forward -- the definition the CUDA kernel is verified against."""
        (c6, amp) = (self.covariance6(), self.amplitude())
        w = self.complex_weights()
        out = []
        for s in range(0, traj.shape[0], int(chunk)):
            k = traj[s : s + int(chunk)] * omega_scale
            (kx, ky, kz) = (k[:, 0:1], k[:, 1:2], k[:, 2:3])
            decay = (
                0.5
                * (
                    c6[None, :, 0] * kx * kx
                    + c6[None, :, 3] * ky * ky
                    + c6[None, :, 5] * kz * kz
                )
                + c6[None, :, 1] * kx * ky
                + c6[None, :, 2] * kx * kz
                + c6[None, :, 4] * ky * kz
            )
            phase = k @ self.mu.T
            basis = (amp[None, :] * torch.exp(-decay)).to(torch.complex64) * torch.exp(
                -1j * phase
            )
            out.append(basis @ w)
        return torch.cat(out, dim=0).T.contiguous()

    def as_static_gaussian(self, coil: int) -> StaticGaussian3D:
        """One coil's image as a :class:`StaticGaussian3D`, for rendering and stats."""
        (sigma, evecs) = self._eig()
        det = torch.linalg.det(evecs)
        evecs = torch.where(
            det[:, None, None] < 0,
            evecs * torch.tensor([-1.0, 1.0, 1.0], device=evecs.device),
            evecs,
        )
        g = StaticGaussian3D(
            n_primitives=self.n_primitives,
            spatial_shape=self.spatial_shape,
            covariance_type="full_quaternion",
            amplitude_parameterization="peak",
            min_scale=self.min_scale,
            max_scale=self.max_scale,
            initial_mu=self.mu.detach(),
            initial_log_scale=sigma.clamp(self.min_scale, self.max_scale).log(),
            initial_quaternion=_quaternion_from_matrix(evecs),
            initial_weights=self.complex_weights()[:, int(coil)].detach(),
        ).to(self.mu.device)
        return g

    @torch.no_grad()
    def coil_volumes(self, shape=None, cutoff_sigma: float = 6.0) -> Tensor:
        """Render every coil image -> ``[C, X, Y, Z]``."""
        shape = self.spatial_shape if shape is None else tuple((int(v) for v in shape))
        return torch.stack(
            [
                self.as_static_gaussian(c).render_volume(shape, cutoff_sigma)
                for c in range(self.n_coils)
            ],
            dim=0,
        )

    @torch.no_grad()
    def object_volume(
        self,
        csm: Optional[Tensor] = None,
        shape=None,
        cutoff_sigma: float = 6.0,
        avg_factor: int = 1,
        combine: str = "sense",
    ) -> Tensor:
        """Coil-combine into an object estimate on an ``n^3`` grid."""
        shape = self.spatial_shape if shape is None else tuple((int(v) for v in shape))
        f = int(avg_factor)
        vols = self.coil_volumes(tuple((v * f for v in shape)), cutoff_sigma)
        if f > 1:
            c = vols.shape[0]
            vols = vols.reshape(c, shape[0], f, shape[1], f, shape[2], f).mean(
                dim=(2, 4, 6)
            )
        if combine == "rss" or (combine == "sense" and csm is None):
            return vols.abs().square().sum(0).sqrt().to(torch.complex64)
        if combine != "sense":
            raise ValueError(f"unknown combine {combine!r}")
        s = csm.to(vols.dtype)
        return (s.conj() * vols).sum(0) / s.abs().square().sum(0).clamp_min(1e-08)


def _quaternion_from_matrix(r: Tensor) -> Tensor:
    """Rotation matrices ``[N, 3, 3]`` -> unit quaternions ``[N, 4]`` as ``(w, x, y, z)``.

    Branchless Shepperd: form all four candidate quaternions and take the one whose
    generating diagonal term is largest, which is the numerically stable choice.
    """
    m = r
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    cands = torch.stack(
        [
            torch.stack(
                [
                    1 + t,
                    m[:, 2, 1] - m[:, 1, 2],
                    m[:, 0, 2] - m[:, 2, 0],
                    m[:, 1, 0] - m[:, 0, 1],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    m[:, 2, 1] - m[:, 1, 2],
                    1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                    m[:, 0, 1] + m[:, 1, 0],
                    m[:, 0, 2] + m[:, 2, 0],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    m[:, 0, 2] - m[:, 2, 0],
                    m[:, 0, 1] + m[:, 1, 0],
                    1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                    m[:, 1, 2] + m[:, 2, 1],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    m[:, 1, 0] - m[:, 0, 1],
                    m[:, 0, 2] + m[:, 2, 0],
                    m[:, 1, 2] + m[:, 2, 1],
                    1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2],
                ],
                dim=-1,
            ),
        ],
        dim=1,
    )
    key = torch.stack(
        [
            1 + t,
            1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
            1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
            1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2],
        ],
        dim=-1,
    )
    pick = key.argmax(dim=-1)
    q = cands[torch.arange(m.shape[0], device=m.device), pick]
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def ridge_ls_weight_init_b2b(
    model: B2BGaussian3D,
    case,
    omega_scale: float,
    lam: float = 0.01,
    chunk: int = 256,
    max_samples: int = 20000,
) -> None:
    """Ridge least squares for every coil's weights at fixed geometry."""
    (traj, y) = (case.traj, case.kspace)
    if y.ndim == 1:
        y = y[None, :]
    if traj.shape[0] > max_samples:
        sel = torch.linspace(
            0, traj.shape[0] - 1, int(max_samples), device=traj.device
        ).long()
        (traj, y) = (traj[sel], y[..., sel])
    (n, c) = (model.n_primitives, y.shape[0])
    dev = y.device
    bhb = torch.zeros(n, n, dtype=torch.complex64, device=dev)
    bhy = torch.zeros(n, c, dtype=torch.complex64, device=dev)
    (c6, amp) = (model.covariance6(), model.amplitude())
    for s in range(0, traj.shape[0], chunk):
        k = traj[s : s + chunk] * omega_scale
        (kx, ky, kz) = (k[:, 0:1], k[:, 1:2], k[:, 2:3])
        decay = (
            0.5
            * (
                c6[None, :, 0] * kx * kx
                + c6[None, :, 3] * ky * ky
                + c6[None, :, 5] * kz * kz
            )
            + c6[None, :, 1] * kx * ky
            + c6[None, :, 2] * kx * kz
            + c6[None, :, 4] * ky * kz
        )
        b = (amp[None, :] * torch.exp(-decay)).to(torch.complex64) * torch.exp(
            -1j * (k @ model.mu.T)
        )
        bhb.addmm_(b.conj().T, b)
        bhy.addmm_(b.conj().T, y[:, s : s + chunk].T.contiguous())
        del b
    reg = lam * torch.linalg.norm(torch.diagonal(bhb)).real / max(n, 1)
    bhb += reg * torch.eye(n, dtype=torch.complex64, device=dev)
    w = torch.linalg.solve(bhb, bhy)
    model.w_real.copy_(w.real)
    model.w_imag.copy_(w.imag)


def _suite_stages_b2b(steps: tuple[int, int, int]) -> list[dict]:
    """This suite's stage proportions, mapped onto B2B's three stages."""
    return [
        {
            "name": "w",
            "steps": int(steps[0]),
            "mu": False,
            "iso": False,
            "aniso": False,
        },
        {
            "name": "iso",
            "steps": int(steps[1]),
            "mu": True,
            "iso": True,
            "aniso": False,
        },
        {
            "name": "aniso",
            "steps": int(steps[2]),
            "mu": True,
            "iso": True,
            "aniso": True,
        },
    ]


def _default_stages_b2b(total: int) -> list[dict]:
    """The abstract's own schedule, scaled to ``total`` steps."""
    a = total // 3
    return [
        {"name": "w", "steps": a, "mu": False, "iso": False, "aniso": False},
        {"name": "iso", "steps": a, "mu": True, "iso": True, "aniso": False},
        {
            "name": "aniso",
            "steps": total - 2 * a,
            "mu": True,
            "iso": True,
            "aniso": True,
        },
    ]


def b2b_reconstruction_3d(
    config: dict[str, Any],
    case,
    prior: Optional[Tensor] = None,
    verbose: bool = True,
):
    """Fit B2B to the multi-coil k-space in ``case``. Returns ``(model, history)``."""
    from .models.fourier import resolve_frequency_scale_3d
    from .initialization import SCALE_INIT_VOXELS, init_centers_from_prior_3d

    dev = case.kspace.device
    (mcfg, icfg) = (config.get("model", {}), config.get("init", {}))
    (ocfg, lcfg) = (config.get("optimizer", {}), config.get("losses", {}))
    n_prim = int(mcfg.get("n_primitives", 8000))
    y = case.kspace if case.kspace.ndim > 1 else case.kspace[None, :]
    n_coils = int(y.shape[0])
    phases: list[dict] = []

    def _phase(name, t0):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        phases.append({"phase": name, "seconds": time.time() - t0})
        return time.time()

    t = time.time()
    seed = int(config.get("seed", 0))
    if prior is None:
        mu0 = torch.rand(n_prim, 3, device=dev) * 2 - 1
    else:
        mu0 = init_centers_from_prior_3d(prior, n_prim, seed=seed)
    init_scale = mcfg.get("init_scale") or SCALE_INIT_VOXELS * 2.0 / case.img_size
    model = B2BGaussian3D(
        n_prim,
        n_coils,
        (case.img_size,) * 3,
        init_scale=float(init_scale),
        min_scale=float(mcfg.get("min_scale", 0.008)),
        max_scale=float(mcfg.get("max_scale", 0.4)),
        initial_mu=mu0,
    ).to(dev)
    omega_scale = resolve_frequency_scale_3d(model)
    t = _phase("prior", t)
    if bool(icfg.get("ls_weight_init", True)):
        ridge_ls_weight_init_b2b(
            model,
            case,
            omega_scale,
            lam=float(icfg.get("ls_lambda", 0.01)),
            max_samples=int(icfg.get("ls_max_samples", 20000)),
        )
    t = _phase("init", t)
    data_term = make_data_term(
        y, str(lcfg.get("data", "l2")), float(lcfg.get("huber_delta", 1.0))
    )
    frac = float(config.get("kspace_sample_frac", 1.0))
    n_sub = int(round(frac * case.traj.shape[0])) if 0.0 < frac < 1.0 else 0
    gen = torch.Generator(device=dev).manual_seed(int(config.get("seed", 0)))
    lrs = dict(
        w=float(ocfg.get("lr_weight", 0.003)),
        mu=float(ocfg.get("lr_mu", 0.001)),
        l=float(ocfg.get("lr_scale", 0.003)),
    )
    total = int(config.get("steps", 30000))
    plan = config.get("stage_plan", "thirds")
    if config.get("stages"):
        stages = config["stages"]
    elif plan == "suite":
        stages = _suite_stages_b2b(tuple(config["suite_steps"]))
        total = sum((int(v) for v in config["suite_steps"]))
    else:
        stages = _default_stages_b2b(total)
    history: list[dict] = []
    loss_buf: list[Tensor] = []
    tags: list[tuple[str, int]] = []
    _init_peak = 0
    if torch.cuda.is_available():
        _init_peak = torch.cuda.max_memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    t_train0 = time.time()
    t = time.time()
    for stage in stages:
        model.w_real.requires_grad_(True)
        model.w_imag.requires_grad_(True)
        model.mu.requires_grad_(bool(stage["mu"]))
        model.l_log_iso.requires_grad_(bool(stage["iso"]))
        model.l_log_aniso.requires_grad_(bool(stage["aniso"]))
        model.l_off.requires_grad_(bool(stage["aniso"]))
        groups = [{"params": [model.w_real, model.w_imag], "lr": lrs["w"]}]
        if stage["mu"]:
            groups.append({"params": [model.mu], "lr": lrs["mu"]})
        if stage["iso"]:
            groups.append({"params": [model.l_log_iso], "lr": lrs["l"]})
        if stage["aniso"]:
            groups.append({"params": [model.l_log_aniso, model.l_off], "lr": lrs["l"]})
        opt = torch.optim.Adam(groups)
        n_steps = int(stage["steps"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_steps, 1))
        t0 = time.time()
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            idx = (
                torch.randperm(case.traj.shape[0], device=dev, generator=gen)[:n_sub]
                if n_sub
                else None
            )
            tj = case.traj if idx is None else case.traj[idx]
            data = data_term(model.kspace(tj, omega_scale), idx)
            loss = data
            loss.backward()
            opt.step()
            sched.step()
            loss_buf.append(data.detach())
            tags.append((stage["name"], step))
            if verbose and (step % 500 == 0 or step == n_steps - 1):
                print(
                    f"  [b2b {stage['name']:>5}] step {step:5d}  data={float(data):.4e}  ({time.time() - t0:.0f}s)",
                    flush=True,
                )
        t = _phase(f"stage:{stage['name']}", t)
        phases[-1]["steps"] = n_steps
    _peak = torch.cuda.max_memory_allocated(dev) if torch.cuda.is_available() else 0
    for i, (v, (name, step)) in enumerate(
        zip(torch.stack(loss_buf).cpu().tolist(), tags)
    ):
        history.append(
            {
                "stage": name,
                "step": step,
                "global_step": i,
                "data_loss": v,
            }
        )
    model._phase_times = phases
    model._train_seconds = time.time() - t_train0
    model._train_peak_gb = _peak / 2**30
    model._total_peak_gb = max(_init_peak, _peak) / 2**30
    model._omega_scale = omega_scale
    return (model, history)
