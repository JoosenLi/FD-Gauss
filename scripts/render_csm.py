#!/usr/bin/env python3
"""Render and cache grid-center CSM from fixed Fourier coefficients on CUDA."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from recon.csm import grid_csm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    torch.cuda.set_device(args.gpu)
    maps = grid_csm(args.data, f"cuda:{args.gpu}", refresh=args.refresh)
    print(f"Grid CSM ready: {tuple(maps.shape)}, {maps.dtype}; cache in data/.cache (excluded from ZIP).")


if __name__ == "__main__":
    main()
