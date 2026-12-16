#!/usr/bin/env python3
"""Run reconstructions from the bundled fixed data on one CUDA GPU."""
import argparse
import hashlib
import subprocess
import sys
import gc
import json
import time
import os
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
from recon.data import load_case, reconstruction_fingerprint
from recon.nufft import inufft, cg_reconstruction, cs_tv_fista_reconstruction
from recon.training import sense_operator, fit_inr, fit_gaussian
from recon.b2b import b2b_reconstruction_3d

METHODS = ("inufft", "cg", "cs", "inr", "raster", "b2b", "ipg")
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/quick.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/quick")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit(
            "A CUDA GPU is required. Check the NVIDIA driver and CUDA PyTorch installation."
        )
    torch.cuda.set_device(args.gpu)
    torch.set_num_threads(4)
    cfg = json.loads(args.config.read_text())
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    input_hash = hashlib.sha256((args.data / "checksums.json").read_bytes()).hexdigest()
    case = load_case(args.data, f"cuda:{args.gpu}")
    shape = (case.img_size,) * 3
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.methods:
        if (args.output / f"{name}.json").exists():
            raise SystemExit(
                f"{name} already exists in the output folder; choose a new --output folder."
            )
    print(
        f"Device: {torch.cuda.get_device_name(args.gpu)}; grid: {shape}; 1024 spokes",
        flush=True,
    )
    # CS-TV, INR, and Gaussian arms share one data-only CG prior.
    start = time.perf_counter()
    warm = inufft(case.kspace, case.traj, shape, csm=case.csm, gpu_device_id=args.gpu)
    op = sense_operator(case, args.gpu)

    def physical_scale(image):
        with torch.no_grad():
            pred = op(image).flatten()
            return image * (
                torch.vdot(pred, case.kspace.flatten())
                / torch.vdot(pred, pred).real.clamp_min(1e-20)
            )

    warm_scaled = physical_scale(warm)
    torch.cuda.synchronize()
    inufft_seconds = time.perf_counter() - start
    prior = None
    cg_seconds = 0.0
    if any(m in ("cs", "inr", "raster", "b2b", "ipg") for m in args.methods):
        start = time.perf_counter()
        cg = cg_reconstruction(
            case.kspace,
            case.traj,
            shape,
            max_iter=cfg.get("prior_cg_iterations", 30),
            x_init=warm,
            csm=case.csm,
            gpu_device_id=args.gpu,
            density=cfg.get("prior_cg_density", True),
        )
        prior = physical_scale(cg)
        torch.cuda.synchronize()
        cg_seconds = time.perf_counter() - start
    # Prior is saved for auditing but never taken from reference images.
    if prior is not None:
        prior_file = args.output / f".prior-{os.getpid()}.npy"
        np.save(prior_file, prior.cpu().numpy(), allow_pickle=False)
        prior_file.replace(args.output / "prior.npy")
    nufft_scale = op.scale
    del op
    for method in args.methods:
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        history = []
        model = None
        print(f"Running {method}", flush=True)
        if method == "inufft":
            image = warm_scaled
        elif method == "cg":
            image = cg_reconstruction(
                case.kspace,
                case.traj,
                shape,
                max_iter=cfg["cg_iterations"],
                x_init=warm,
                csm=case.csm,
                gpu_device_id=args.gpu,
                density=cfg.get("cg_density", False),
            )
            image = image / nufft_scale
        elif method == "cs":
            image = cs_tv_fista_reconstruction(
                case.kspace,
                case.traj,
                shape,
                tv_weight=cfg["cs_tv_weight"],
                iters=cfg["cs_iterations"],
                x_init=prior,
                csm=case.csm,
                gpu_device_id=args.gpu,
            )
        elif method == "inr":
            model, image, history = fit_inr(case, prior, cfg, args.gpu)
        elif method in ("raster", "ipg"):
            model, image, history = fit_gaussian(
                case, prior, cfg, args.gpu, analytical=method == "ipg"
            )
        elif method == "b2b":
            bcfg = {
                "seed": cfg["seed"],
                "steps": cfg["b2b_steps"],
                "model": {
                    "n_primitives": cfg["b2b_primitives"],
                    "min_scale": cfg.get("min_scale", 0.3 * 2 / case.img_size),
                },
                "init": {
                    "ls_weight_init": True,
                    "ls_max_samples": cfg.get("ridge_samples", 4096),
                },
                "optimizer": {
                    "lr_weight": cfg["weight_lr"],
                    "lr_mu": cfg["geometry_lr"],
                    "lr_scale": cfg.get("b2b_scale_lr", cfg["scale_lr"]),
                },
                "losses": {"data": cfg["data_loss"]},
                "kspace_sample_frac": cfg["batch_samples"] / case.traj.shape[0],
            }
            if "b2b_stage_steps" in cfg:
                bcfg.update(stage_plan="suite", suite_steps=cfg["b2b_stage_steps"])
            model, history = b2b_reconstruction_3d(bcfg, case, prior=prior)
            with torch.no_grad():
                image = model.object_volume(csm=case.csm, combine="sense", avg_factor=2)
        torch.cuda.synchronize()
        seconds = {"inufft": inufft_seconds}.get(method, time.perf_counter() - start)
        if not torch.isfinite(image).all():
            raise RuntimeError(f"{method}: non-finite reconstruction")
        record = {
            "method": method,
            "seconds": seconds,
            "shared_prior_seconds": inufft_seconds + cg_seconds,
            "prior": {
                "kind": "early-stopped CG",
                "iterations": cfg.get("prior_cg_iterations", 30),
                "density": cfg.get("prior_cg_density", True),
            },
            "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
            "parameters": sum(p.numel() for p in model.parameters()) if model else 0,
            "gauge": "physical object",
            "config": cfg,
            "input_manifest_sha256": input_hash,
            "reconstruction_inputs_sha256": reconstruction_fingerprint(args.data),
            "history": history,
            "device": torch.cuda.get_device_name(args.gpu),
            "dependencies": {
                name: importlib.metadata.version(name)
                for name in (
                    "torch",
                    "numpy",
                    "mri-nufft",
                    "cufinufft",
                    "cupy-cuda12x",
                    "tinycudann",
                )
            },
        }
        if method in ("cg", "inufft"):
            record["prior"] = {"kind": "iNUFFT warm start" if method == "cg" else "none"}
            record["shared_prior_seconds"] = inufft_seconds if method == "cg" else 0.0
        record["evaluation_projection"] = "voxel_average_2" if model is not None else "native_grid"
        if method == "inr":
            record["learning_rate_schedule"] = "cosine decay over k-space iterations"
        np.save(
            args.output / f"{method}.npy",
            image.detach().cpu().numpy(),
            allow_pickle=False,
        )
        (args.output / f"{method}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        if model:
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "method": method,
                    "config": cfg,
                    "shape": shape,
                    "forward_settings": {
                        name: getattr(model, name)
                        for name in (
                            "min_scale",
                            "max_scale",
                            "mass_reference_volume",
                            "amplitude_parameterization",
                        )
                        if hasattr(model, name)
                    },
                },
                args.output / f"{method}.pt",
            )
        print(f"{method}: completed in {seconds:.1f} s", flush=True)
        del model, image
        gc.collect()
        torch.cuda.empty_cache()
    if all((args.output / f"{name}.json").exists() for name in METHODS):
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/summarize.py"),
                "--output",
                str(args.output),
                "--data",
                str(args.data),
            ],
            check=True,
        )
        print("Comparison and summary saved in the output folder.", flush=True)
    else:
        print(
            "Selected reconstructions complete. Run the remaining methods to build the full comparison.",
            flush=True,
        )


if __name__ == "__main__":
    main()
