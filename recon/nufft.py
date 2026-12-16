"""Grid-based SENSE NUFFT, density-compensated adjoint, CG, and CS-TV."""

from __future__ import annotations
import math
from typing import Optional, Sequence
import numpy as np
import torch
from torch import Tensor

_QUANTILE_MAX = 2**24


def _make_operator(
    traj: Tensor,
    spatial_shape: Sequence[int],
    num_coils: int,
    csm,
    density,
    gpu_device_id: int,
    backend: str,
):
    from mrinufft import get_operator

    if backend != "cufinufft":
        raise ValueError("This demo requires the cuFINUFFT CUDA backend.")
    import cupy as cp

    cp.cuda.Device(int(gpu_device_id)).use()
    traj_np = np.asarray(traj.detach().cpu().numpy(), dtype=np.float32)
    operator_cls = get_operator(backend)
    kwargs = {"gpu_device_id": int(gpu_device_id)}
    density_cfg = (
        {"name": "pipe", "gpu_device_id": int(gpu_device_id)} if density else False
    )
    return operator_cls(
        samples=traj_np,
        shape=tuple((int(v) for v in spatial_shape)),
        density=density_cfg,
        n_coils=int(num_coils),
        smaps=csm,
        squeeze_dims=True,
        **kwargs,
    )


class _RasterNUFFTAutograd(torch.autograd.Function):

    @staticmethod
    def forward(ctx, image: Tensor, operator, scale: float):
        ctx.operator = operator
        ctx.scale = float(scale)
        ctx.shape = tuple(image.shape)
        with torch.no_grad():
            out = operator.op(image.contiguous())
        return out * float(scale)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        with torch.no_grad():
            img = ctx.operator.adj_op((grad_output * ctx.scale).contiguous())
        return (img.reshape(ctx.shape), None, None)


class RasterNUFFTForward(torch.nn.Module):
    """Rasterized complex image ``[X, Y, Z]`` -> continuous-scaled k-space ``[S]``."""

    def __init__(
        self,
        img_shape: tuple[int, ...],
        traj: Tensor,
        backend: str = "cufinufft",
        num_coils: int = 1,
        csm: Optional[np.ndarray] = None,
        density: bool = False,
        gpu_device_id: int = 0,
    ) -> None:
        super().__init__()
        self.img_shape = tuple((int(v) for v in img_shape))
        self.backend = backend.lower()
        self.device = f"cuda:{int(gpu_device_id)}"
        self.operator = _make_operator(
            traj, self.img_shape, num_coils, csm, density, gpu_device_id, self.backend
        )
        calib_op = (
            self.operator
            if csm is None
            else _make_operator(
                traj, self.img_shape, 1, None, density, gpu_device_id, self.backend
            )
        )
        self.scale = self._calibrate_scale(calib_op)

    def _calibrate_scale(self, calib_op) -> float:
        """Scale ``op.op`` to the continuous-FT convention."""
        centre = tuple((s // 2 for s in self.img_shape))
        delta = torch.zeros(self.img_shape, dtype=torch.complex64, device=self.device)
        delta[centre] = 1.0
        with torch.no_grad():
            c = float(calib_op.op(delta.contiguous()).abs().mean())
        voxel_measure = (2.0 / max(self.img_shape)) ** len(self.img_shape)
        return voxel_measure / max(c, 1e-20)

    def forward(self, image: Tensor) -> Tensor:
        return _RasterNUFFTAutograd.apply(image, self.operator, self.scale)


def _csm_np(csm):
    """Coerce a [C, X, Y, Z] complex CSM tensor/array to numpy for mri-nufft smaps."""
    if csm is None:
        return (None, 1)
    arr = csm.detach().cpu().numpy() if isinstance(csm, Tensor) else np.asarray(csm)
    return (arr.astype(np.complex64), int(arr.shape[0]))


def inufft(
    kspace: Tensor,
    traj: Tensor,
    img_shape: tuple[int, ...],
    backend: str = "cufinufft",
    gpu_device_id: int = 0,
    csm: Optional[Tensor] = None,
) -> Tensor:
    """Density-compensated adjoint (inverse NUFFT) prior image ``[X, Y, Z]``.

    With ``csm`` [C, X, Y, Z] the adjoint is the SENSE coil-combined image from
    multi-coil ``kspace`` [C, S]; single-coil (``csm=None``) is unchanged.
    """
    (smaps, nc) = _csm_np(csm)
    op = _make_operator(
        traj, img_shape, nc, smaps, True, gpu_device_id, backend.lower()
    )
    img = op.adj_op(kspace.contiguous())
    return img.reshape(tuple((int(v) for v in img_shape)))


def cg_reconstruction(
    kspace: Tensor,
    traj: Tensor,
    img_shape: tuple[int, ...],
    max_iter: int = 100,
    x_init: Optional[Tensor] = None,
    backend: str = "cufinufft",
    gpu_device_id: int = 0,
    csm: Optional[Tensor] = None,
    density: bool = False,
    memory_tracker=None,
) -> Tensor:
    """CG on native NUFFT normal equations; the CLI converts to physical units."""
    shape = tuple((int(v) for v in img_shape))
    (smaps, nc) = _csm_np(csm)
    op = _make_operator(traj, shape, nc, smaps, False, gpu_device_id, backend.lower())
    w = None
    if bool(density):
        _wop = _make_operator(
            traj, shape, nc, smaps, True, gpu_device_id, backend.lower()
        )
        _w = _wop.density
        _w = _w.get() if hasattr(_w, "get") else _w
        w = torch.as_tensor(
            np.asarray(_w).real, device=kspace.device, dtype=torch.float32
        ).reshape(1, -1)
        del _wop
    x = _cg_normal_equations(op, kspace, shape, w, int(max_iter), x_init, kspace.device, memory_tracker)
    return x.reshape(shape)


def _cg_normal_equations(op, kspace, shape, density_w, max_iter, x_init, dev, memory_tracker=None):
    """Textbook conjugate gradient on the (density-weighted) normal equations."""
    import torch

    def AH(y):
        return torch.as_tensor(op.adj_op(y.contiguous()), device=dev).reshape(shape)

    def A(x):
        return torch.as_tensor(op.op(x.contiguous()), device=dev)

    def AHA(x):
        z = A(x)
        if density_w is not None:
            z = z * density_w
        return AH(z)

    y = kspace if density_w is None else kspace * density_w
    b = AH(y)
    x = (
        torch.zeros(shape, dtype=b.dtype, device=dev)
        if x_init is None
        else x_init.to(b.dtype).reshape(shape).clone()
    )
    r = b - AHA(x)
    p_ = r.clone()
    rs = torch.vdot(r.reshape(-1), r.reshape(-1)).real
    for step in range(int(max_iter)):
        if memory_tracker is not None:
            memory_tracker.begin(step)
        if not torch.isfinite(rs) or float(rs) <= 0.0:
            break
        Ap = AHA(p_)
        denom = torch.vdot(p_.reshape(-1), Ap.reshape(-1)).real
        if not torch.isfinite(denom) or float(denom) <= 0.0:
            break
        alpha = rs / denom
        x = x + alpha * p_
        r = r - alpha * Ap
        rs_new = torch.vdot(r.reshape(-1), r.reshape(-1)).real
        p_ = r + rs_new / rs * p_
        rs = rs_new
        if memory_tracker is not None:
            memory_tracker.end(step)
    return x


def _tv_grad(x: Tensor) -> Tensor:
    """Forward differences with a zero-flux boundary -> ``[d, *shape]`` (complex)."""
    out = []
    for ax in range(x.ndim):
        d = torch.zeros_like(x)
        sl_lo = [slice(None)] * x.ndim
        sl_lo[ax] = slice(0, x.shape[ax] - 1)
        d[tuple(sl_lo)] = torch.diff(x, dim=ax)
        out.append(d)
    return torch.stack(out, dim=0)


def _tv_div(p: Tensor) -> Tensor:
    """Negative adjoint of :func:`_tv_grad`, so ``<grad u, p> = -<u, div p>``."""
    out = torch.zeros_like(p[0])
    for ax in range(p.shape[0]):
        q = p[ax].clone()
        sl_last = [slice(None)] * q.ndim
        sl_last[ax] = q.shape[ax] - 1
        q[tuple(sl_last)] = 0
        d = torch.zeros_like(q)
        sl_hi = [slice(None)] * q.ndim
        sl_hi[ax] = slice(1, None)
        sl_lo = [slice(None)] * q.ndim
        sl_lo[ax] = slice(0, q.shape[ax] - 1)
        d[tuple(sl_hi)] = q[tuple(sl_hi)] - q[tuple(sl_lo)]
        sl0 = [slice(None)] * q.ndim
        sl0[ax] = 0
        d[tuple(sl0)] = q[tuple(sl0)]
        out = out + d
    return out


def tv_prox(v: Tensor, weight: float, iters: int = 20) -> Tensor:
    """``argmin_u 0.5||u - v||^2 + weight * TV(u)`` by Chambolle's dual projection."""
    if weight <= 0:
        return v
    d = v.ndim
    tau = 1.0 / (4.0 * d)
    p = torch.zeros((d, *v.shape), dtype=v.dtype, device=v.device)
    for _ in range(int(iters)):
        g = _tv_grad(_tv_div(p) - v / float(weight))
        p = (p + tau * g) / (
            1.0 + tau * g.abs().square().sum(dim=0, keepdim=True).sqrt()
        )
    return v - float(weight) * _tv_div(p)


def cs_tv_fista_reconstruction(
    kspace: Tensor,
    traj: Tensor,
    img_shape: tuple[int, ...],
    tv_weight: float = 0.000046875,
    iters: int = 400,
    prox_iters: int = 20,
    step_safety: float = 1.0,
    x_init: Optional[Tensor] = None,
    gpu_device_id: int = 0,
    csm: Optional[Tensor] = None,
    memory_tracker=None,
) -> Tensor:
    """FISTA for normalized data fidelity plus isotropic complex TV.

    ``tv_weight`` is a fraction of the physical initial-image gradient p90.
    The fixed prox parameter is ``alpha = tv_weight * gradient_p90``;
    the coefficient of summed TV in the normalized objective is ``alpha / lr``.
    The 128-cubed demo converts the native-NUFFT convention 0.003 to
    ``0.003 / 64`` because its CG prior is stored in physical image units.
    """
    shape = tuple((int(v) for v in img_shape))
    dev = kspace.device
    (smaps, nc) = _csm_np(csm)
    op = RasterNUFFTForward(
        shape, traj, num_coils=nc, csm=smaps, gpu_device_id=gpu_device_id
    )
    y2 = kspace.abs().square().sum().clamp_min(1e-20)
    x = (
        torch.zeros(shape, dtype=torch.complex64, device=dev)
        if x_init is None
        else x_init.detach().clone().to(torch.complex64)
    )
    z = x.clone()
    t_prev = 1.0

    def data_grad(xc: Tensor) -> Tensor:
        xv = xc.detach().clone().requires_grad_(True)
        loss = (op(xv) - kspace).abs().square().sum() / y2
        (g,) = torch.autograd.grad(loss, xv)
        return g

    v = torch.randn(shape, dtype=torch.complex64, device=dev)
    for _ in range(20):
        vv = v.detach().clone().requires_grad_(True)
        (av,) = torch.autograd.grad(0.5 * op(vv).abs().square().sum(), vv)
        v = av / av.abs().norm().clamp_min(1e-20)
    lam_max = float(
        op(v).abs().square().sum() / v.abs().square().sum().clamp_min(1e-20)
    )
    lr = float(step_safety) / max(2.0 * lam_max / float(y2), 1e-20)
    with torch.no_grad():
        gm = _tv_grad(x).abs().square().sum(dim=0).sqrt().reshape(-1).float()
        if gm.numel() > _QUANTILE_MAX:
            idx = torch.randint(gm.numel(), (_QUANTILE_MAX,), device=gm.device)
            gm = gm[idx]
        scale_ref = float(torch.quantile(gm, 0.9))
    alpha = float(tv_weight) * max(scale_ref, 1e-12)
    for it in range(int(iters)):
        if memory_tracker is not None:
            memory_tracker.begin(it)
        g = data_grad(z)
        with torch.no_grad():
            x_new = tv_prox(z - float(lr) * g, alpha, iters=int(prox_iters))
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_prev * t_prev))
        z = x_new + (t_prev - 1.0) / t_new * (x_new - x)
        (x, t_prev) = (x_new, t_new)
        if memory_tracker is not None:
            memory_tracker.end(it)
    return x.detach()
