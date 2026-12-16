#!/usr/bin/env python3
"""Compare rendered grid CSM with the fixed Fourier model; no fitting or simulation."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recon.csm import grid_csm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/csm_comparison.png")
    parser.add_argument("--magnitude-scale", choices=("per-coil", "shared"),
                        default="per-coil", help="Display scaling only; input CSM is unchanged.")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    maps = grid_csm(args.data, f"cuda:{args.gpu}")
    grid = maps[:, :, :, maps.shape[-1] // 2].cpu().numpy()
    n = grid.shape[-1]
    axis = (np.arange(n, dtype=np.float64) - n // 2) / (n / 2)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    coords = np.stack((x.ravel(), y.ravel(), np.zeros(n * n)), axis=1)
    with np.load(args.data / "fourier_csm.npz", allow_pickle=False) as archive:
        frequencies = archive["frequencies"].astype(np.float64)
        coefficients = archive["coefficients"].astype(np.complex128)
    fourier = (coefficients @ np.exp(1j * (coords @ frequencies.T)).T).reshape(grid.shape)
    relative_error = float(np.linalg.norm(grid - fourier) / np.linalg.norm(fourier))
    np.testing.assert_allclose(grid, fourier, rtol=2e-5, atol=2e-6)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(4, grid.shape[0], figsize=(23, 6.8))
    fig.subplots_adjust(left=0.045, right=0.962, top=0.88, bottom=0.10,
                        wspace=0.025, hspace=0.08)
    extent = (-1 - 1 / n, 1 - 1 / n, -1 - 1 / n, 1 - 1 / n)
    peaks = np.maximum(np.abs(grid).max(axis=(1, 2)), np.abs(fourier).max(axis=(1, 2)))
    per_coil = args.magnitude_scale == "per-coil"
    scales = peaks if per_coil else np.ones_like(peaks)
    vmax = 1.0 if per_coil else float(peaks.max())
    labels = ("Grid magnitude", "Fourier magnitude", "Grid phase", "Fourier phase")
    images = []
    for row, values in enumerate((np.abs(grid) / scales[:, None, None], np.abs(fourier) / scales[:, None, None], np.angle(grid), np.angle(fourier))):
        for coil in range(grid.shape[0]):
            ax = axes[row, coil]
            artist = ax.imshow(np.rot90(values[coil]), extent=extent,
                               cmap="viridis" if row < 2 else "twilight",
                               vmin=0 if row < 2 else -np.pi,
                               vmax=vmax if row < 2 else np.pi,
                               interpolation="nearest")
            ax.add_patch(Circle((0, 0), 1, fill=False, color="white",
                                linestyle="--", linewidth=0.6, alpha=0.85))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Coil {coil + 1:02d}\npeak {peaks[coil]:.3f}", fontsize=8)
            if coil == 0:
                ax.set_ylabel(labels[row], fontsize=10)
        images.append(artist)
    for row, image in ((0, images[0]), (2, images[2])):
        top = axes[row, -1].get_position().y1
        bottom = axes[row + 1, -1].get_position().y0
        cax = fig.add_axes((0.969, bottom, 0.008, top - bottom))
        bar = fig.colorbar(image, cax=cax)
        if row == 2:
            bar.set_ticks([-np.pi, 0, np.pi], labels=[r"$-\pi$", "0", r"$\pi$"])
            bar.set_label("Phase (rad)")
        else:
            bar.set_label("Magnitude / coil slice peak" if per_coil else "Magnitude")
    fig.suptitle("15-coil sensitivity maps: rendered grid vs. 125-mode Fourier evaluation",
                 fontsize=15, y=0.975)
    scale_label = ("magnitude normalized per coil; each Grid/Fourier pair shares its scale"
                   if per_coil else "one absolute magnitude scale shared across all coils")
    fig.text(0.5, 0.925, f"Central axial plane (z = 0); {scale_label}",
             ha="center", fontsize=10)
    fig.text(0.5, 0.045,
             f"Dashed circle: unit-ball fitting support at z = 0 (not an anatomical mask). "
             f"Full square FOV; titles show unscaled slice peaks. Relative complex difference: {relative_error:.2e}.",
             ha="center", fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, metadata={"Software": "Reconstruction demo"})
    plt.close(fig)
    print(f"Saved {args.output.name}; central-plane relative complex difference: {relative_error:.3e}")


if __name__ == "__main__":
    main()
