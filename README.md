# FD-Gauss: Fourier-Dual Gaussian Representations for 3D Non-Cartesian Parallel MRI Reconstruction

Qiaoxin Li\*, Pierre-Antoine Comby\*, Chaithya Giliyar Radhakrishna, Philippe Ciuciu
MIND, Inria, CEA, Université Paris-Saclay · NeuroSpin, CEA, Université Paris-Saclay
<sub>\* Equal contribution</sub>

This repository contains the source code to reproduce the results of our paper.

FD-Gauss represents the MRI image as continuous Gaussian primitives and fits them **directly to the acquired non-Cartesian multi-coil k-space**, with no rasterization and no NUFFT during optimization.

## Highlights

- **Integral-Parameterized Gaussians (IPG).** Each primitive is parameterized by its integral instead of its peak amplitude, which separates its energy from its covariance. This gives a provably better-conditioned fit in k-space.
- **Fourier coil sensitivities.** Coil sensitivities live in a compact Fourier basis and act as spectral shifts. One shared Gaussian representation therefore yields every coil's signal at any k-space location in closed form.
- **Continuous TV prior.** Total variation is estimated by Monte Carlo sampling of the Gaussians' analytical spatial gradients, so the voxel grid never comes back.
- **Fused CUDA kernels** for the analytical 3D Gaussian Fourier transform and its gradients.

## Architecture

![FD-Gauss architecture](assets/architecture.png)

**(A)** Voxel-based methods optimize a discrete image through the sampled multi-coil Fourier operator. **(B)** Continuous representations such as INRs and Gaussian splatting first rasterize onto a voxel grid before enforcing data consistency in the Fourier domain. **(C)** FD-Gauss evaluates the model analytically in the Fourier domain. Coil sensitivities act as spectral shifts, the signal is computed only at the acquired coordinates, and gradients flow straight to the primitive parameters.

## Results

The benchmark is a 3D brain phantom at 128³ with 15 coils, sampled by 3D radial acquisition (1024 spokes × 129 samples) at 50 dB SNR.

### Reconstruction

![Reconstruction comparison](results/comparison.png)

### Metrics

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (s) | GPU memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| iNUFFT | 18.16 | 0.1738 | 1.2 | — |
| SENSE-CG | 30.74 | 0.4885 | 26.7 | 1.311 |
| CS-TV | 32.24 | 0.9779 | 57.6 | 1.600 |
| HashINR | 33.66 | 0.9661 | 160.5 | 2.127 |
| Raster Gaussian | 36.02 | 0.9888 | 6207.7 | 1.334 |
| B2B (N=2400) | 33.89 | 0.9802 | 694.1 | 0.824 |
| **FD-Gauss (IPG)** | **37.01** | **0.9907** | 1708.9 | 0.914 |

Measured on one RTX 6000 Ada GPU. Full evaluation details are in [results/metrics.md](results/metrics.md).

## Installation

Requirements: Python 3.10, `python3-venv`, `git`, `g++`, and an NVIDIA GPU with a CUDA 12.4-compatible driver.

```bash
git clone https://github.com/JoosenLi/FD-Gauss.git
cd FD-Gauss
bash setup.sh
```

`setup.sh` creates an isolated virtual environment and a local CUDA toolkit, then builds the CUDA kernels.

## Reproducing the results

The k-space data, trajectory, Fourier coil sensitivities and evaluation reference are all in `data/`, so no download is needed.

**Reconstruction figure and metrics.** This command runs every method with the paper's settings, then writes `comparison.png`, `metrics.md` and `summary.json` to the output folder. It takes about 2.5 hours on one RTX 6000 Ada.

```bash
bash demo.sh --config configs/full.json --output outputs/reproduce
```

**GPU memory column.** To add measured GPU memory to the metrics table, profile the finished run and rebuild the summary:

```bash
.venv/bin/python scripts/profile_memory.py --output outputs/reproduce
.venv/bin/python scripts/summarize.py --output outputs/reproduce
```

**Quick check.** To confirm the setup works, run a shorter version in a few minutes:

```bash
bash demo.sh --output outputs/quick
```

**Options.** To run a subset of methods or choose a GPU, pass for example `--methods ipg cs inr --gpu 0`. The available methods are `inufft`, `cg`, `cs`, `inr`, `raster`, `b2b` and `ipg`.

## Repository structure

| Path | Contents |
| --- | --- |
| `recon/` | Gaussian models, analytical Fourier forward model, baselines, CUDA kernels |
| `configs/` | Training settings for the full and quick runs |
| `data/` | Acquisition, Fourier coil sensitivities, reference, checksums |
| `scripts/` | Summary, plotting and profiling tools |
| `results/` | Figures and metrics from the full run |
| `tests/` | Numerical checks of the operators |

## Acknowledgements

The phantom is derived from [BrainWeb](https://brainweb.bic.mni.mcgill.ca/). The HashINR baseline uses NVIDIA [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn), and B2B is a 3D adaptation of *Back to Basis*. NUFFT operators come from [mri-nufft](https://github.com/mind-inria/mri-nufft). Third-party dependencies keep their own licenses.
