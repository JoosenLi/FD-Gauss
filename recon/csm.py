"""Render the bundled Fourier CSM at grid centers; no fitting or simulation."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def grid_csm(directory, device, *, refresh=False):
    """Cache complex64 grid samples; key by coefficients, shape and renderer version."""
    directory = Path(directory)
    source = directory / "fourier_csm.npz"
    shape = tuple(json.loads((directory / "metadata.json").read_text())["shape"])
    key = hashlib.sha256(source.read_bytes() + repr((shape, "fourier-grid-v1")).encode()).hexdigest()
    cache = directory / ".cache" / f"grid-csm-{key}.npy"
    with np.load(source, allow_pickle=False) as archive:
        frequencies = archive["frequencies"]
        coefficients = archive["coefficients"]
    expected = (coefficients.shape[0], *shape)
    if cache.exists() and not refresh:
        maps = np.load(cache, allow_pickle=False)
        if maps.shape != expected or maps.dtype != np.complex64 or not np.isfinite(maps).all():
            raise ValueError("Invalid grid CSM cache; regenerate with scripts/render_csm.py --refresh")
        return torch.as_tensor(maps, device=device)
    # Double precision evaluation avoids hardware-dependent float32 phase errors.
    frequencies = torch.as_tensor(frequencies, dtype=torch.float64, device=device)
    coefficients = torch.as_tensor(coefficients, dtype=torch.complex128, device=device)
    maps = torch.empty((expected[0], int(np.prod(shape))), dtype=torch.complex64, device=device)
    for start in range(0, maps.shape[1], 8192):
        index = torch.arange(start, min(start + 8192, maps.shape[1]), device=device)
        xyz = torch.stack((index // (shape[1] * shape[2]),
                           index // shape[2] % shape[1], index % shape[2]), dim=-1)
        size = torch.tensor(shape, dtype=torch.float64, device=device)
        coords = (xyz - size.floor_divide(2)) / (size / 2)
        maps[:, start:start + len(index)] = coefficients @ torch.exp(1j * (coords @ frequencies.T)).T
    maps = maps.reshape(expected)
    cache.parent.mkdir(exist_ok=True)
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, maps.cpu().numpy(), allow_pickle=False)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return maps
