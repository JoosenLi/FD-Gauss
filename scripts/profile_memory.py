#!/usr/bin/env python3
"""Measure steady-step total process GPU memory with NVML in isolated workers."""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import threading

import pynvml
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recon.data import load_case, reconstruction_fingerprint
from recon.models.gaussian import StaticGaussian3D
from recon.models.inr import HashINR
from recon.models.fourier import coil_gaussian_fourier_3d, resolve_frequency_scale_3d
from recon.b2b import B2BGaussian3D
from recon.training import sense_operator
from recon.losses import make_data_term
from recon.regularization import complex_huber_tv
from recon.continuous_tv import sampled_tv
from recon.nufft import inufft, cg_reconstruction, cs_tv_fista_reconstruction


class StepMemory:
    """Sample total resident process memory, including CUDA-library allocations."""
    def __init__(self, device, warmup):
        self.device, self.warmup, self.samples = device, warmup, []
        self.sample_counts = []
        self.active = False
        self.current = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error = None
        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def _read(self):
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
        for process in processes:
            if process.pid == os.getpid():
                value = process.usedGpuMemory
                if value is None or value >= 2**60:
                    raise RuntimeError("NVML process memory is unavailable")
                return value / 2**30
        raise RuntimeError("Current CUDA process is absent from NVML")

    def _poll(self):
        try:
            while not self.stop.wait(0.01):
                with self.lock:
                    if self.active:
                        self.current.append(self._read())
        except Exception as error:
            self.error = error

    def begin(self, step):
        if step == 0:
            # Release initialization-only free blocks before the warmup period.
            torch.cuda.synchronize(self.device)
            gc.collect()
            torch.cuda.empty_cache()
            if "cupy" in sys.modules:
                sys.modules["cupy"].get_default_memory_pool().free_all_blocks()
        if step >= self.warmup:
            torch.cuda.synchronize(self.device)
            with self.lock:
                self.current = [self._read()]
                self.active = True

    def end(self, step):
        if step >= self.warmup:
            torch.cuda.synchronize(self.device)
            with self.lock:
                self.current.append(self._read())
                self.active = False
                self.samples.append(max(self.current))
                self.sample_counts.append(len(self.current))
            if self.error is not None:
                raise self.error

    def close(self):
        self.stop.set()
        self.thread.join()
        pynvml.nvmlShutdown()


def profile(name, record, args):
    cfg = record["config"]
    torch.manual_seed(cfg["seed"])
    device = f"cuda:{args.gpu}"
    case = load_case(args.data, device)
    prior = torch.as_tensor(np.load(args.output / "prior.npy"), device=device)
    meter = StepMemory(device, args.warmup)
    total = args.warmup + args.steps
    checkpoint_hash = None
    if name == "cg":
        warm = inufft(case.kspace, case.traj, prior.shape, csm=case.csm, gpu_device_id=args.gpu)
        cg_reconstruction(case.kspace, case.traj, prior.shape, max_iter=total,
                          x_init=warm, csm=case.csm, gpu_device_id=args.gpu,
                          density=cfg.get("cg_density", False), memory_tracker=meter)
    elif name == "cs":
        cs_tv_fista_reconstruction(case.kspace, case.traj, prior.shape,
                                  tv_weight=cfg["cs_tv_weight"], iters=total,
                                  x_init=prior, csm=case.csm, gpu_device_id=args.gpu,
                                  memory_tracker=meter)
    else:
        path = args.output / f"{name}.pt"
        checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        settings = {k: v for k, v in ck.get("forward_settings", {}).items()
                    if not k.startswith("mip_sigma")}
        if name == "inr":
            model = HashINR(config=cfg["inr"], ndim=3)
        elif name == "b2b":
            model = B2BGaussian3D(cfg["b2b_primitives"], 15, ck["shape"], **settings)
        else:
            model = StaticGaussian3D(cfg["primitives"], ck["shape"], **settings)
        model.load_state_dict(ck["state_dict"])
        model = model.to(device)
        model.requires_grad_(True)
        if name == "inr":
            groups = [{"params": list(model.parameters())}]
        elif name == "b2b":
            groups = [{"params": p} for p in ([model.w_real, model.w_imag],
                      [model.mu], [model.l_log_iso], [model.l_log_aniso, model.l_off])]
        else:
            groups = [{"params": p} for p in ([model.w_real, model.w_imag],
                      [model.mu], [model.log_scale], [model.quaternion])]
        # Zero LR preserves the trained geometry while allocating normal Adam state.
        optimizer = torch.optim.Adam(groups, lr=0.0)
        op = sense_operator(case, args.gpu) if name in ("inr", "raster") else None
        objective = make_data_term(case.kspace, cfg["data_loss"])
        generator = torch.Generator(device=device).manual_seed(cfg["seed"])
        tv_generator = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
        blind = case.csm.abs().square().sum(0) < 1e-8 if name == "inr" else None
        for step in range(total):
            meter.begin(step)
            if name == "b2b":
                optimizer.zero_grad(set_to_none=True)
            if name in ("ipg", "b2b"):
                idx = torch.randperm(case.traj.shape[0], device=device, generator=generator)[:cfg["batch_samples"]]
                if name == "ipg":
                    prediction = coil_gaussian_fourier_3d(model, case.traj[idx], case.coil_freqs,
                                 case.coil_coeffs, use_cuda=True, use_tiled=cfg.get("tiled_fourier", False))
                else:
                    prediction = model.kspace(case.traj[idx], resolve_frequency_scale_3d(model))
                loss = objective(prediction, idx)
            elif name == "raster":
                prediction = op(model.render_volume(use_cuda=True, cutoff_sigma=3.0))
                loss = objective(prediction)
            else:
                image = model.render_image(prior.shape)
                loss = objective(op(image)) + cfg.get("inr_tv_weight", 0.0) * complex_huber_tv(image)
                if blind.any():
                    loss = loss + cfg["blind_weight"] * image[blind].abs().square().mean()
            if name in ("raster", "ipg") and cfg.get("tv_weight", 0):
                loss = loss + cfg["tv_weight"] * sampled_tv(model, n_samples=cfg["tv_samples"],
                       delta=cfg["tv_delta"], generator=tv_generator, grid_spacing=2.0 / cfg["tv_spacing_grid"])
            if name != "b2b":
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            meter.end(step)
            if not torch.isfinite(loss):
                raise ValueError(f"{name}: non-finite replay loss")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checkpoint_hash
    meter.close()
    assert len(meter.samples) == args.steps
    return {
        "median_step_peak_gib": float(np.median(meter.samples)),
        "min_step_peak_gib": min(meter.samples),
        "max_step_peak_gib": max(meter.samples),
        "warmup_steps": args.warmup, "measured_steps": args.steps,
        "scope": "solver iteration replay" if name in ("cg", "cs") else "trained-checkpoint replay; all parameters active; Adam LR zero",
        "allocator": "NVML total process GPU memory; includes CUDA context, PyTorch reserve, cuFINUFFT, CuPy and other CUDA allocations",
        "sampling_interval_ms": 10,
        "samples_per_step": meter.sample_counts,
        "process_isolation": "fresh process per method",
        "excludes": "initialization, image-prior warmup, final rendering, and accumulated history storage",
        "checkpoint_sha256": checkpoint_hash,
        "device": torch.cuda.get_device_name(args.gpu),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/full")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--methods", nargs="+", choices=("cg", "cs", "inr", "raster", "b2b", "ipg"),
                   default=["cg", "cs", "inr", "raster", "b2b", "ipg"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.warmup < 2 or args.steps < 1:
        p.error("Use at least two warmup steps and one measured step")
    if not args.worker:
        for name in args.methods:
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--worker", "--methods", name, "--output", str(args.output),
                            "--data", str(args.data), "--gpu", str(args.gpu),
                            "--warmup", str(args.warmup), "--steps", str(args.steps)], check=True)
        return
    if len(args.methods) != 1:
        p.error("Each worker must measure exactly one method")
    torch.cuda.set_device(args.gpu)
    for name in args.methods:
        path = args.output / f"{name}.json"
        record = json.loads(path.read_text())
        assert record["reconstruction_inputs_sha256"] == reconstruction_fingerprint(args.data)
        record["steady_memory"] = profile(name, record, args)
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(name, json.dumps(record["steady_memory"]), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
