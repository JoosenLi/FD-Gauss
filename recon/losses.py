"""k-space data-fidelity terms, shared by every method that fits k-space directly."""

from __future__ import annotations
from typing import Callable
import torch
from torch import Tensor

KINDS = ("l2", "l2w", "l1", "huber")


def make_data_term(
    y: Tensor, kind: str = "l2", huber_delta: float = 1.0
) -> Callable[..., Tensor]:
    """Return ``f(pred, idx=None) -> scalar`` measuring the fit of ``pred`` to ``y``."""
    kind = str(kind).lower()
    if kind not in KINDS:
        raise ValueError(f"unknown data term {kind!r} (one of {', '.join(KINDS)})")
    ay = y.abs()
    y2 = ay.square().sum().clamp_min(1e-20)
    y1 = ay.sum().clamp_min(1e-20)
    if kind == "l2w":
        w = 1.0 / (ay + 0.001 * ay.mean())
        y2w = (w * ay.square()).sum().clamp_min(1e-20)

    def data_term(pred: Tensor, idx: Tensor | None = None) -> Tensor:
        (yy, n2, n1) = (y, y2, y1)
        if idx is not None:
            yy = y[..., idx]
            ai = yy.abs()
            n2 = ai.square().sum().clamp_min(1e-20)
            n1 = ai.sum().clamp_min(1e-20)
        resid = pred - yy
        if kind == "l2":
            return resid.abs().square().sum() / n2
        if kind == "l2w":
            ww = w if idx is None else w[..., idx]
            n2w = (
                y2w if idx is None else (ww * yy.abs().square()).sum().clamp_min(1e-20)
            )
            return (ww * resid.abs().square()).sum() / n2w
        a = resid.abs()
        if kind == "l1":
            return a.sum() / n1
        d = huber_delta * a.detach().median().clamp_min(1e-12)
        quad = torch.minimum(a, d)
        return (0.5 * quad.square() + d * (a - quad)).sum() / (d * n1)

    return data_term
