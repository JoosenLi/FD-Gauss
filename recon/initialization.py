import torch
from torch import Tensor
from .coordinates import normalized_grid_coords

SCALE_INIT_VOXELS = 1.3
_MULTINOMIAL_MAX = 2**24


def init_centers_from_prior_3d(
    prior: Tensor, n_primitives: int, jitter: float = 0.5, seed: int = 0
) -> Tensor:
    """Magnitude-weighted primitive centres on the normalized ``[-1, 1]`` grid."""
    shape = tuple(prior.shape)
    coords = normalized_grid_coords(shape, device=prior.device)
    mag = prior.abs().reshape(-1)
    probs = (mag + 1e-06 * mag.max()).clamp_min(1e-12)
    g = torch.Generator(device=prior.device).manual_seed(int(seed))
    if probs.numel() <= _MULTINOMIAL_MAX:
        idx = torch.multinomial(probs, int(n_primitives), replacement=True, generator=g)
    else:
        cdf = torch.cumsum(probs.double(), 0)
        u = (
            torch.rand(
                int(n_primitives), device=prior.device, generator=g, dtype=torch.float64
            )
            * cdf[-1]
        )
        idx = torch.searchsorted(cdf, u).clamp_max(probs.numel() - 1)
    vox = 2.0 / max(shape)
    return (
        coords[idx]
        + (torch.rand(int(n_primitives), 3, generator=g, device=prior.device) - 0.5)
        * jitter
        * vox
    )


from .models.gaussian import StaticGaussian3D
from .models.fourier import (
    resolve_frequency_scale_3d,
    analytical_gaussian_fourier_basis_3d,
)

_WEIGHT_INIT_CHUNK = 256
_WEIGHT_INIT_MAX_SAMPLES = 64000


@torch.no_grad()
def _design_passes_3d(model, case, traj, y, w=None):
    """Stream B^H y or B^H B w without storing the full design matrix."""
    n = model.n_primitives
    dev = y.device
    out = torch.zeros(n, dtype=torch.complex64, device=dev)
    freqs = getattr(case, "coil_freqs", None)
    coeffs = getattr(case, "coil_coeffs", None)
    multicoil = freqs is not None and coeffs is not None
    omega_scale = resolve_frequency_scale_3d(model)
    chunk = _WEIGHT_INIT_CHUNK
    for s in range(0, traj.shape[0], chunk):
        tj = traj[s : s + chunk]
        if multicoil:
            b = torch.zeros(
                coeffs.shape[0], tj.shape[0], n, dtype=torch.complex64, device=dev
            )
            for v in range(freqs.shape[0]):
                bv = analytical_gaussian_fourier_basis_3d(
                    model, tj - (freqs[v] / omega_scale)[None, :]
                )
                for c in range(coeffs.shape[0]):
                    b[c] += coeffs[c, v] * bv
                del bv
            for c in range(b.shape[0]):
                r = b[c] @ w if w is not None else y[c, s : s + chunk]
                out.addmv_(b[c].conj().T, r)
            del b
        else:
            b = analytical_gaussian_fourier_basis_3d(model, tj)
            r = b @ w if w is not None else y[s : s + chunk]
            out.addmv_(b.conj().T, r)
            del b
    return out


@torch.no_grad()
def ridge_ls_weight_init_3d(
    model: StaticGaussian3D,
    case,
    lam: float = 0.01,
    chunk: int = 256,
    max_samples: int = 20000,
    n_iter: int = 60,
    tol: float = 1e-06,
    solver: str = "auto",
    verbose: bool = True,
) -> None:
    """Fit complex amplitudes to acquired k-space with a fixed-geometry ridge solve."""
    global _WEIGHT_INIT_CHUNK
    _WEIGHT_INIT_CHUNK = int(chunk)
    (traj, y) = (case.traj, case.kspace)
    n_coils = y.shape[0] if y.ndim > 1 else 1
    want = max(int(max_samples), int(4 * model.n_primitives / max(n_coils, 1)))
    want = min(want, _WEIGHT_INIT_MAX_SAMPLES, traj.shape[0])
    if traj.shape[0] > want:
        sel = torch.linspace(0, traj.shape[0] - 1, want, device=traj.device).long()
        (traj, y) = (traj[sel], y[..., sel] if y.ndim > 1 else y[sel])
    n = model.n_primitives
    dev = y.device
    rhs = _design_passes_3d(model, case, traj, y, w=None)
    diag = torch.zeros(n, dtype=torch.float32, device=dev)
    freqs = getattr(case, "coil_freqs", None)
    coeffs = getattr(case, "coil_coeffs", None)
    multicoil = freqs is not None and coeffs is not None
    omega_scale = resolve_frequency_scale_3d(model)
    for s in range(0, traj.shape[0], _WEIGHT_INIT_CHUNK):
        tj = traj[s : s + _WEIGHT_INIT_CHUNK]
        if multicoil:
            b = torch.zeros(
                coeffs.shape[0], tj.shape[0], n, dtype=torch.complex64, device=dev
            )
            for v in range(freqs.shape[0]):
                bv = analytical_gaussian_fourier_basis_3d(
                    model, tj - (freqs[v] / omega_scale)[None, :]
                )
                for c in range(coeffs.shape[0]):
                    b[c] += coeffs[c, v] * bv
                del bv
            diag += b.abs().square().sum(dim=(0, 1))
            del b
        else:
            b = analytical_gaussian_fourier_basis_3d(model, tj)
            diag += b.abs().square().sum(dim=0)
            del b
    reg = float(lam) * float(torch.linalg.norm(diag)) / max(n, 1)
    dense_gb = n * n * 8 / 2**30
    free_gb = (
        torch.cuda.mem_get_info(dev)[0] / 2**30 if torch.cuda.is_available() else 0.0
    )
    fits = dense_gb < 0.25 * free_gb
    if solver not in ("auto", "dense", "pcg"):
        raise ValueError(f"solver must be auto|dense|pcg, got {solver!r}")
    if solver == "dense" and (not fits):
        raise RuntimeError(
            f"solver='dense' forced but [N,N] needs {dense_gb:.1f} GB with only {free_gb:.1f} GB free (N={n})"
        )
    use_dense = fits if solver == "auto" else solver == "dense"
    if verbose:
        print(
            f"  weight init: {('dense exact' if use_dense else 'matrix-free PCG')} (N={n}, [N,N] would be {dense_gb:.1f} GB, {free_gb:.1f} GB free{('' if solver == 'auto' else f', solver={solver} forced')})"
        )
    if use_dense:
        bhb = torch.zeros(n, n, dtype=torch.complex64, device=dev)
        omega_scale2 = resolve_frequency_scale_3d(model)
        for s in range(0, traj.shape[0], _WEIGHT_INIT_CHUNK):
            tj = traj[s : s + _WEIGHT_INIT_CHUNK]
            if multicoil:
                b = torch.zeros(
                    coeffs.shape[0], tj.shape[0], n, dtype=torch.complex64, device=dev
                )
                for v in range(freqs.shape[0]):
                    bv = analytical_gaussian_fourier_basis_3d(
                        model, tj - (freqs[v] / omega_scale2)[None, :]
                    )
                    for c in range(coeffs.shape[0]):
                        b[c] += coeffs[c, v] * bv
                    del bv
                for c in range(b.shape[0]):
                    bhb.addmm_(b[c].conj().T, b[c])
                del b
            else:
                b = analytical_gaussian_fourier_basis_3d(model, tj)
                bhb.addmm_(b.conj().T, b)
                del b
        bhb += reg * torch.eye(n, dtype=torch.complex64, device=dev)
        w = torch.linalg.solve(bhb, rhs)
        del bhb
        model.w_real.copy_(w.real)
        model.w_imag.copy_(w.imag)
        return

    def A(v):
        return _design_passes_3d(model, case, traj, y, w=v) + reg * v

    minv = 1.0 / (diag + reg).clamp_min(1e-30)
    w = torch.zeros(n, dtype=torch.complex64, device=dev)
    r = rhs.clone()
    zv = minv.to(r.dtype) * r
    p = zv.clone()
    rz = torch.vdot(r, zv)
    r0 = float(r.norm())
    for _ in range(int(n_iter)):
        if float(r.norm()) <= float(tol) * r0 or r0 == 0.0:
            break
        Ap = A(p)
        denom = torch.vdot(p, Ap).real.clamp_min(1e-30)
        alpha = (rz.real / denom).to(r.dtype)
        w = w + alpha * p
        r = r - alpha * Ap
        zv = minv.to(r.dtype) * r
        rz_new = torch.vdot(r, zv)
        p = zv + (rz_new.real / rz.real.clamp_min(1e-30)).to(r.dtype) * p
        rz = rz_new
    model.w_real.copy_(w.real)
    model.w_imag.copy_(w.imag)
