# 3D MRI reconstruction demo

One fixed **s04 brain phantom, 128³, 15 coils, 3D radial 1024 spokes × 129 samples, SNR 50 dB**. Includes k-space, trajectory, fitted coil sensitivities, and an evaluation reference. No external data is required.

[Reconstruction figure](results/comparison.png) · [Metrics](results/metrics.md) · [Coil sensitivities](results/csm_comparison.png)

## Install and run

Requires Python 3.10, `python3-venv`, `git`, `g++`, and one NVIDIA GPU with a CUDA 12.4-compatible driver. Installation needs internet access and approximately 8 GB of disk space. Tested on RTX 6000 Ada.

```bash
bash setup.sh
bash demo.sh --config configs/full.json --output outputs/reproduce
```

Setup creates an isolated environment and local CUDA toolkit. The full run takes approximately **2.5 hours on one RTX 6000 Ada**, excluding installation. Reconstructions, `comparison.png`, and metrics are saved in `outputs/reproduce/`.

For a quick execution check (a few minutes, reduced training budget):

```bash
bash demo.sh --output outputs/check
```

Select methods or a GPU with `--methods cg ipg --gpu 0`. 

## What is reproduced

This repository provides a minimal, self-contained implementation for reproducing the baseline and proposed reconstruction methods. The original MATLAB simulation code is omitted to avoid requiring a mixed MATLAB/Python environment; simulated k-space and fitted Fourier coil sensitivity maps (CSMs) are provided instead. The full source code will be released publicly upon acceptance.

For NUFFT-based methods, the Fourier CSMs are evaluated at reconstruction-grid centers, so all methods use the same underlying sensitivity model for a controlled reconstruction comparison. Generating these 15-coil 3D grids locally also keeps the supplementary archive below the 100 MB limit. The results on real 3 T acquisitions in paper support the practical applicability of the Fourier CSM representation. 

- **Methods:** iNUFFT, SENSE-CG, CS-TV, HashINR, Raster Gaussian, B2B, and IPG. Exact budgets are in [configs/full.json](configs/full.json).
- **Initialization:** Gaussian/B2B, HashINR and CS-TV use the same 30-step density-weighted CG. 
- **Evaluation:** continuous models are rendered at 256³ and averaged to 128³. PSNR and 3D magnitude SSIM use global complex alignment. The reference is used only for evaluation.

## Files

| Folder | Contents |
| --- | --- |
| `data/` | Fixed inputs, reference, metadata, and checksums |
| `recon/` | Reconstruction models, solvers, and CUDA kernels |
| `configs/` | Full and quick training settings |
| `results/` | Completed full-budget results and CSM figure |
| `scripts/`, `tests/` | Plotting, packaging, and numerical checks |

The phantom is derived from BrainWeb. HashINR uses NVIDIA [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn); B2B is a single-contrast 3D adaptation of *Back to Basis*. Dependencies retain their upstream licenses.