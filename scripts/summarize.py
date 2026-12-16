#!/usr/bin/env python3
"""Create an axial comparison, fixed ROI zooms, and complex-error panels."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "inufft": "iNUFFT",
    "cg": "SENSE-CG",
    "cs": "CS-TV",
    "inr": "HashINR",
    "raster": "Raster Gaussian",
    "b2b": "B2B ($N=2400$)",
    "ipg": "IPG (ours)",
}
COLUMNS = ("cg", "cs", "inr", "raster", "b2b", "ipg", "reference")
ROI = (32, 62, 70, 100)
ERROR_MAX = 0.15


def magnitude_ssim(image, reference):
    """3D SSIM: uniform 7-cube window, sample covariance, valid interior mean."""
    x, y = np.abs(image).astype(np.float64), np.abs(reference).astype(np.float64)
    dynamic_range = float(y.max() - y.min()) or 1.0
    mx, my = uniform_filter(x, 7), uniform_filter(y, 7)
    correction = 343 / 342
    vx = correction * (uniform_filter(x * x, 7) - mx * mx)
    vy = correction * (uniform_filter(y * y, 7) - my * my)
    covariance = correction * (uniform_filter(x * y, 7) - mx * my)
    c1, c2 = (0.01 * dynamic_range) ** 2, (0.03 * dynamic_range) ** 2
    score = ((2 * mx * my + c1) * (2 * covariance + c2)) / (
        (mx * mx + my * my + c1) * (vx + vy + c2)
    )
    return float(score[3:-3, 3:-3, 3:-3].mean())


def align_and_measure(image, reference, mask):
    """Align once over the full complex volume, as in the manuscript figure."""
    alpha = np.vdot(image.ravel(), reference.ravel()) / max(
        float(np.vdot(image.ravel(), image.ravel()).real), 1e-20
    )
    aligned = (alpha * image).astype(np.complex64)
    residual = aligned - reference
    mse = max(float(np.mean(np.abs(residual) ** 2)), 1e-20)
    peak = max(float(np.abs(reference).max()), 1e-20)
    x, r = np.abs(image), np.abs(reference)
    magnitude_scale = float(
        np.sum(x[mask] * r[mask]) / max(float(np.sum(x[mask] ** 2)), 1e-20)
    )
    return aligned, {
        "psnr_db": float(10 * np.log10(peak**2 / mse)),
        "ssim": magnitude_ssim(aligned, reference),
        "complex_nrmse": float(np.linalg.norm(residual) / np.linalg.norm(reference)),
        "complex_alignment": {"real": float(alpha.real), "imag": float(alpha.imag)},
        "magnitude_nrmse": float(
            np.linalg.norm((magnitude_scale * x - r)[mask]) / np.linalg.norm(r[mask])
        ),
        "unaligned_magnitude_nrmse": float(
            np.linalg.norm((x - r)[mask]) / np.linalg.norm(r[mask])
        ),
    }


def axial(volume):
    return np.rot90(volume[:, :, volume.shape[2] // 2])


def brain_bounds(reference):
    rows, cols = np.nonzero(np.abs(reference) > 0.03 * np.abs(reference).max())
    side = min(
        max(int(rows.max() - rows.min() + 3), int(cols.max() - cols.min() + 3)),
        min(reference.shape),
    )
    row = min(
        max(int(round((rows.min() + rows.max() + 1 - side) / 2)), 0),
        reference.shape[0] - side,
    )
    col = min(
        max(int(round((cols.min() + cols.max() + 1 - side) / 2)), 0),
        reference.shape[1] - side,
    )
    return slice(row, row + side), slice(col, col + side)


def clean_axis(axis):
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_comparison(volumes, metrics, reference, destination, snr_db=50):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
        }
    )
    ref = axial(reference)
    bounds = brain_bounds(ref)
    magnitude = np.abs(ref)
    vmax = float(np.percentile(magnitude[magnitude > 0.05 * magnitude.max()], 99.5))
    r0, r1, c0, c1 = ROI
    fig = plt.figure(figsize=(13.7, 3.6))
    grid = fig.add_gridspec(
        2, len(COLUMNS), height_ratios=(1, 0.5), hspace=0.01, wspace=0.005
    )
    for col, name in enumerate(COLUMNS):
        whole = fig.add_subplot(grid[0, col])
        pair = grid[1, col].subgridspec(1, 2, wspace=0.005)
        detail, error = (fig.add_subplot(pair[0, i]) for i in range(2))
        for axis in (whole, detail, error):
            clean_axis(axis)
            axis.set_facecolor("black")
        whole.set_title(
            "Reference" if name == "reference" else NAMES[name], pad=5, fontsize=10
        )
        if name != "reference" and name not in volumes:
            for axis in (whole, detail, error):
                axis.imshow(np.zeros((30, 30)), cmap="gray", vmin=0, vmax=1)
            whole.text(
                0.5,
                0.5,
                "Training\nnot included",
                transform=whole.transAxes,
                color="white",
                ha="center",
                va="center",
                fontsize=10,
            )
            continue
        image = ref if name == "reference" else axial(volumes[name])
        whole.imshow(
            np.abs(image[bounds]),
            cmap="gray",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )
        whole.add_patch(
            Rectangle(
                (c0 - bounds[1].start - 0.5, r0 - bounds[0].start - 0.5),
                c1 - c0,
                r1 - r0,
                fill=False,
                edgecolor="#24d8d2",
                linewidth=0.85,
            )
        )
        if name != "reference":
            row = metrics[name]
            whole.text(
                0.02,
                0.02,
                f"{row['psnr_db']:.2f} / {row['ssim']:.4f}",
                transform=whole.transAxes,
                color="white",
                fontsize=9,
                fontweight="bold",
                va="bottom",
                bbox={
                    "facecolor": "black",
                    "alpha": 0.5,
                    "edgecolor": "none",
                    "pad": 0.5,
                },
            )
        detail.imshow(
            np.abs(image[r0:r1, c0:c1]),
            cmap="gray",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )
        error.imshow(
            np.abs(image - ref)[r0:r1, c0:c1],
            cmap="magma",
            vmin=0,
            vmax=ERROR_MAX,
            interpolation="nearest",
        )
    fig.subplots_adjust(left=0.04, right=0.955, top=0.87, bottom=0.12)
    fig.text(
        0.015,
        0.50,
        f"1024 spokes / SNR {snr_db:g} dB",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10,
    )
    fig.text(
        0.50,
        0.035,
        "PSNR (dB) / SSIM · full-volume complex alignment · axial ROI: zoom | absolute complex error",
        ha="center",
        fontsize=8,
    )
    bar = fig.add_axes((0.965, 0.12, 0.009, 0.75))
    fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, ERROR_MAX), cmap="magma"),
        cax=bar,
        ticks=(0, 0.05, 0.1, 0.15),
    )
    fig.savefig(
        destination / "comparison.png",
        dpi=180,
        metadata={"Software": "Reconstruction demo"},
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/quick")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--destination",
        type=Path,
        help="Figure/metrics directory; defaults to --output",
    )
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    destination = args.destination or args.output
    destination.mkdir(parents=True, exist_ok=True)
    selected = [
        n
        for n in NAMES
        if (args.output / f"{n}.json").exists() and (args.output / f"{n}.npy").exists()
    ]
    missing = [n for n in NAMES if n not in selected]
    if not selected or (missing and not args.allow_partial):
        raise SystemExit("Missing completed reconstructions: " + ", ".join(missing))
    with np.load(args.data / "reference.npz", allow_pickle=False) as data:
        reference, mask = data["object"], data["mask"]
    configs, manifests, metrics, volumes, prior_times = [], [], {}, {}, {}
    for name in selected:
        record = json.loads((args.output / f"{name}.json").read_text())
        if name in ("inr", "raster", "b2b", "ipg") and record.get("evaluation_projection") != "voxel_average_2":
            raise ValueError(f"{name}: expected voxel-averaged reconstruction output")
        image = np.load(args.output / f"{name}.npy", allow_pickle=False)
        if image.shape != reference.shape or not np.isfinite(image).all():
            raise ValueError(f"{name}: invalid reconstruction volume")
        if name == "inr":
            prior = record.get("prior", {})
            config = record["config"]
            if (prior.get("iterations") != config.get("prior_cg_iterations", 30)
                    or prior.get("density") != config.get("prior_cg_density", True)):
                raise ValueError("HashINR output does not use the configured shared CG prior")
        configs.append(record["config"])
        manifests.append(record["reconstruction_inputs_sha256"])
        volumes[name], metrics[name] = align_and_measure(image, reference, mask)
        metrics[name].update(
            {
                key: record[key]
                for key in ("seconds", "parameters", "peak_gpu_memory_gib")
            }
        )
        if record.get("steady_memory", {}).get("allocator", "").startswith("NVML"):
            metrics[name]["steady_memory"] = record["steady_memory"]
        prior_times[name] = record["shared_prior_seconds"]
    method_settings = {"cs": ("cs_tv_weight",), "cg": ("cg_density", "cg_iterations"),
                       "inr": ("inr_prior_cg_iterations",)}
    configuration = dict(configs[0])
    for name, keys in method_settings.items():
        if name in selected:
            recorded = configs[selected.index(name)]
            for key in keys:
                if key in recorded:
                    configuration[key] = recorded[key]
                else:
                    configuration.pop(key, None)
    source_differences = {}
    for name, recorded in zip(selected, configs):
        active, expected = dict(recorded), dict(configuration)
        for owner, keys in method_settings.items():
            if name != owner:
                for key in keys:
                    active.pop(key, None)
                    expected.pop(key, None)
        if active != expected:
            raise SystemExit(
                "Refusing to combine incompatible training configurations."
            )
        differences = {
            key: value
            for key, value in recorded.items()
            if value != configuration.get(key)
        }
        if differences:
            source_differences[name] = differences
    if any(m != manifests[0] for m in manifests):
        raise SystemExit("Refusing to combine different input manifests.")
    acquisition = json.loads((args.data / "metadata.json").read_text())
    plot_comparison(volumes, metrics, reference, destination, acquisition["snr_db"])
    scope = (
        "Full-budget single-acquisition run"
        if "stage_steps" in configs[0]
        else "Quick demonstration"
    )
    result = {
        "scope": scope + "; not identical paper-table reproduction",
        "acquisition": {key: acquisition[key] for key in ("phantom", "trajectory", "spokes", "samples_per_spoke", "snr_db")},
        "completed_methods": selected,
        "pending_methods": missing,
        "config": configuration,
        "inactive_source_config_differences": source_differences,
        "reconstruction_inputs_sha256": manifests[0],
        "shared_prior_seconds": prior_times,
        "figure": {
            "slice": "central axis 2, then rot90",
            "roi_rows_cols": ROI,
            "error_max": ERROR_MAX,
            "alignment": "one complex least-squares scalar over the complete volume",
            "error": "absolute complex difference",
            "psnr": "complex MSE over complete 3D volume; reference magnitude peak",
            "ssim": "3D magnitude SSIM, uniform 7-cube window, sample covariance, reference data range",
            "inufft": "reported in metrics; omitted from figure to match the manuscript layout",
        },
        "magnitude_nrmse_definition": "legacy metric: object mask and separate positive magnitude-LS scale",
        "coil_model": "shared 125-mode Fourier CSM; grid-center samples for grid methods",
        "memory_measure": "Steady memory: median sampled per-step NVML total process GPU memory after warmup in isolated workers; includes CUDA context, allocator caches and all CUDA libraries. Checkpoint training replay or solver iterations. Legacy peak_gpu_memory_gib includes initialization and is not used in the table.",
        "methods": metrics,
    }
    (destination / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    rows = [
        "# Reconstruction results",
        "",
        scope + ". Pending: " + (", ".join(NAMES[n] for n in missing) or "none") + ".",
        "",
        "| Method | PSNR (dB) | SSIM | Seconds | Steady GPU memory (GiB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, values in metrics.items():
        memory = values.get("steady_memory")
        memory_text = f"{memory['median_step_peak_gib']:.3f}" if memory else ("—" if name == "inufft" else "not measured")
        rows.append(
            f"| {NAMES[name]} | {values['psnr_db']:.2f} | {values['ssim']:.4f} | {values['seconds']:.1f} | {memory_text} |"
        )
    rows += [
        "",
        "Continuous reconstructions and the reference use matched voxel averaging (256 cubed to 128 cubed). Grid reconstructions retain their native grid. PSNR and SSIM use the complete 3D volume after one global complex-LS alignment. PSNR uses complex residuals; SSIM uses magnitudes. Figure error panels show absolute complex residuals with a shared 0–0.15 range. Reference data are used only for evaluation. Timing includes initialization; the shared CG prior is timed separately.",
        "",
    ]
    rows += ["Steady GPU memory is the median of 30 sampled per-step peaks after 10 warmup steps on an RTX 6000 Ada. NVML samples total process memory every 10 ms and at step boundaries, including cuFINUFFT, CuPy, CUDA context and allocator caches. Each method runs in a fresh process; free initialization buffers are released before warmup. Learned methods replay final checkpoints with all parameters active and Adam LR zero; CG/CS replay solver iterations. Initialization, prior fitting and final rendering are outside the measurement window. This is a separate steady-iteration replay, not a historical training trace; brief peaks between samples may be missed. iNUFFT has no training iterations.", "", "Reproduce: `python scripts/profile_memory.py --output outputs/full`, then `python scripts/summarize.py --output outputs/full --destination results`.", ""]
    (destination / "metrics.md").write_text("\n".join(rows))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
