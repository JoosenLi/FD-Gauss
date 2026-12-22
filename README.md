


<div align="center">

# FD-Gauss

### Fourier-Dual Gaussian Representations for 3D Non-Cartesian Parallel MRI Reconstruction

**Qiaoxin Li**<sup>1,2</sup> · **Pierre-Antoine Comby**<sup>1,2</sup> · **Wenqi Huang**<sup>3</sup> · **Chaithya Giliyar Radhakrishna**<sup>1,2</sup> · **Philippe Ciuciu**<sup>1,2</sup>

<sup>1</sup>MIND, Inria, CEA, Université Paris-Saclay · <sup>2</sup>NeuroSpin, CEA, Université Paris-Saclay · <sup>3</sup>Technical University of Munich (TUM)

**ICLR 2027**

[![Paper](https://img.shields.io/badge/Paper-HAL-B03532?logo=read.cv&logoColor=white)](https://hal.science/hal-05911815)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR%202027-8C1B13)](https://openreview.net/forum?id=tiQ6lcUGvB)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/Custom-CUDA%20kernels-76B900?logo=nvidia&logoColor=white)

<em>Fit Gaussians straight to k-space. No grid, no NUFFT, no rasterization.</em>

</div>

---

## ✨ Overview

Gaussian primitives have a **closed-form Fourier transform**, so an image made of Gaussians can be matched to MRI measurements exactly where they were acquired. FD-Gauss takes this idea all the way: optimization runs **entirely in the Fourier domain**, from the primitives to the multi-coil non-Cartesian k-space samples.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="FD-Gauss architecture">
</p>

<p align="center"><sub>
<b>(A)</b> Voxel methods optimize a discrete image through a NUFFT.
<b>(B)</b> INRs and Gaussian splatting rasterize onto a grid before data consistency.
<b>(C)</b> <b>FD-Gauss</b> evaluates the signal analytically at the acquired k-space locations, with coil sensitivities acting as spectral shifts.
</sub></p>


https://github.com/user-attachments/assets/a737f60b-f2c3-4e9b-87fc-041aedba84b1



## 🔑 Key ideas

| | | Code |
| --- | --- | --- |
| 🎯 **Integral-Parameterized Gaussians (IPG)** | Each primitive stores its *integral* rather than its peak amplitude, which separates energy from shape. We prove this gives a better-conditioned fit in k-space, especially for center-weighted trajectories. | [`StaticGaussian3D`](recon/models/gaussian.py#L46) · [`_amplitude`](recon/models/fourier.py#L24) |
| 📡 **Fourier coil sensitivities** | Coil maps live in a compact Fourier basis and become simple frequency shifts. One shared set of Gaussians yields every coil's signal in closed form, so the parameter count does not grow with the number of coils. | [`analytical_gaussian_fourier_3d`](recon/models/fourier.py#L33) · [`shifted_coil_trajectory_3d`](recon/models/fourier.py#L117) · [`coil_gaussian_fourier_3d`](recon/models/fourier.py#L129) |
| 🧭 **Continuous TV prior** | Total variation is estimated by Monte Carlo sampling of analytical gradients, so no voxel grid is reintroduced. | [`sampled_tv`](recon/continuous_tv.py#L92) |
| ⚡ **Fused CUDA kernels** | Custom kernels compute the 3D Gaussian Fourier transform and its gradients at scale. | [`gaussian_ktile3d_kernel.cu`](recon/cuda/gaussian_ktile3d_kernel.cu#L73) · [`gaussian_ft3d_kernel.cu`](recon/cuda/gaussian_ft3d_kernel.cu#L93) |

## 📊 Results

3D brain phantom at 128³, 15 coils, 3D radial sampling (1024 spokes × 129 samples), 50 dB SNR.

<p align="center">
  <img src="results/comparison.png" width="100%" alt="Reconstruction comparison">
</p>

| Method | Type | PSNR (dB) ↑ | SSIM ↑ | Time (s) | GPU mem (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| iNUFFT | Direct | 18.16 | 0.1738 | 1.2 | — |
| SENSE-CG | Voxel | 30.74 | 0.4885 | 26.7 | 1.311 |
| CS-TV | Voxel | 32.24 | 0.9779 | 57.6 | 1.600 |
| HashINR | Neural field | 33.66 | 0.9661 | 160.5 | 2.127 |
| Raster Gaussian | Gaussian | 36.02 | 0.9888 | 6207.7 | 1.334 |
| B2B (N=2400) | Gaussian | 33.89 | 0.9802 | 694.1 | 0.824 |
| **FD-Gauss (ours)** | **Gaussian** | **37.01** | **0.9907** | 1708.9 | 0.914 |

FD-Gauss gives the **best PSNR and SSIM**. It is **+1 dB** over the strongest Gaussian baseline while running **3.6× faster**, and it uses less GPU memory than every voxel and neural-field method. Timings are on one RTX 6000 Ada; full evaluation details are in [results/metrics.md](results/metrics.md).

## 🚀 Getting started

**Requirements:** Python 3.10, `python3-venv`, `git`, `g++`, and an NVIDIA GPU with a CUDA 12.4-compatible driver.

```bash
git clone https://github.com/JoosenLi/FD-Gauss.git
cd FD-Gauss
bash setup.sh          # isolated venv + local CUDA toolkit + kernel build
```

All data are included in `data/`: k-space, trajectory, Fourier coil sensitivities and the evaluation reference. There is nothing to download.

## 🔁 Reproduce the paper results

**Reconstruction figure and metrics table.** This runs every method with the paper's settings in about 2.5 hours on one RTX 6000 Ada:

```bash
bash demo.sh --config configs/full.json --output outputs/reproduce
```

The output folder `outputs/reproduce/` receives `comparison.png`, `metrics.md` and `summary.json`.

**GPU memory column (optional):**

```bash
.venv/bin/python scripts/profile_memory.py --output outputs/reproduce
.venv/bin/python scripts/summarize.py --output outputs/reproduce
```

**Quick check (a few minutes):**

```bash
bash demo.sh --output outputs/quick
```

**Pick methods or a GPU:** `--methods ipg cs inr --gpu 0`. The available methods are `inufft` · `cg` · `cs` · `inr` · `raster` · `b2b` · `ipg`.

## 🗂️ Repository structure

```
FD-Gauss/
├── recon/       Gaussian models, analytical Fourier forward model, baselines, CUDA kernels
├── configs/     full and quick training settings
├── data/        acquisition, Fourier coil sensitivities, reference
├── scripts/     summary, plotting and profiling tools
├── results/     figures and metrics from the full run
└── tests/       numerical checks of the operators
```

## 📄 Paper

**Fourier-Dual Gaussian Representations for 3D Non-Cartesian Parallel MRI Reconstruction**
Qiaoxin Li, Pierre-Antoine Comby, Wenqi Huang, Chaithya Giliyar Radhakrishna, Philippe Ciuciu. *ICLR 2027.*

📖 Read the paper on [HAL](https://hal.science/hal-05911815) · 💬 Reviews on [OpenReview](https://openreview.net/forum?id=tiQ6lcUGvB)

If you find this work useful, please cite:

```bibtex
@inproceedings{li2027fdgauss,
  title     = {Fourier-Dual Gaussian Representations for 3D Non-Cartesian Parallel MRI Reconstruction},
  author    = {Li, Qiaoxin and Comby, Pierre-Antoine and Huang, Wenqi and Giliyar Radhakrishna, Chaithya and Ciuciu, Philippe},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=tiQ6lcUGvB}
}
```

## 🙏 Acknowledgements

The phantom is derived from [BrainWeb](https://brainweb.bic.mni.mcgill.ca/). NUFFT operators come from [mri-nufft](https://github.com/mind-inria/mri-nufft), and the HashINR baseline uses [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn). B2B is a 3D adaptation of *Back to Basis*. Third-party dependencies keep their own licenses.
