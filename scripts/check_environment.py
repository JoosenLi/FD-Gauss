#!/usr/bin/env python3
"""Validate CUDA dependencies and build reconstruction extensions before timing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import cupy
import tinycudann
from recon.cuda.gaussian_ft3d import _load_extension as fourier
from recon.cuda.gaussian3d_extra import _load_extension as raster
from recon.cuda.b2b_ft3d import _load_extension as b2b
from recon.cuda.gaussian_reg3d import _load_extension as regularizer

from recon.cuda.gaussian_ktile3d import _load_extension as tiled

assert torch.cuda.is_available(), "CUDA is required."
assert cupy.cuda.runtime.getDeviceCount() > 0
for build in (fourier, raster, b2b, regularizer, tiled):
    build()
print(
    f"Environment ready: PyTorch {torch.__version__}; {torch.cuda.get_device_name(0)}"
)
