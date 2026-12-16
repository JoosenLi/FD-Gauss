# Reconstruction results

Full-budget single-acquisition run. Pending: none.

| Method | PSNR (dB) | SSIM | Seconds | Steady GPU memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| iNUFFT | 18.16 | 0.1738 | 1.2 | — |
| SENSE-CG | 30.74 | 0.4885 | 26.7 | 1.311 |
| CS-TV | 32.24 | 0.9779 | 57.6 | 1.600 |
| HashINR | 33.66 | 0.9661 | 160.5 | 2.127 |
| Raster Gaussian | 36.02 | 0.9888 | 6207.7 | 1.334 |
| B2B ($N=2400$) | 33.89 | 0.9802 | 694.1 | 0.824 |
| IPG (ours) | 37.01 | 0.9907 | 1708.9 | 0.914 |

Continuous reconstructions and the reference use matched voxel averaging (256 cubed to 128 cubed). Grid reconstructions retain their native grid. PSNR and SSIM use the complete 3D volume after one global complex-LS alignment. PSNR uses complex residuals; SSIM uses magnitudes. Figure error panels show absolute complex residuals with a shared 0–0.15 range. Reference data are used only for evaluation. Timing includes initialization; the shared CG prior is timed separately.

Steady GPU memory is the median of 30 sampled per-step peaks after 10 warmup steps on an RTX 6000 Ada. NVML samples total process memory every 10 ms and at step boundaries, including cuFINUFFT, CuPy, CUDA context and allocator caches. Each method runs in a fresh process; free initialization buffers are released before warmup. Learned methods replay final checkpoints with all parameters active and Adam LR zero; CG/CS replay solver iterations. Initialization, prior fitting and final rendering are outside the measurement window. This is a separate steady-iteration replay, not a historical training trace; brief peaks between samples may be missed. iNUFFT has no training iterations.

Reproduce: `python scripts/profile_memory.py --output outputs/full`, then `python scripts/summarize.py --output outputs/full --destination results`.
