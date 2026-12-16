"""Load the fixed acquisition and calibration; reference images are separate."""

from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import numpy as np
import torch
from .csm import grid_csm


def load_case(directory, device):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text())
    with np.load(directory / "acquisition.npz", allow_pickle=False) as z:
        trajectory = z["trajectory"]
        kspace = z["kspace"]
    if trajectory.shape != (1024, 129, 3) or kspace.shape != (15, 1024, 129):
        raise ValueError("Expected the bundled 1024-spoke, 15-coil acquisition.")
    maps = grid_csm(directory, device)
    with np.load(directory / "fourier_csm.npz", allow_pickle=False) as z:
        frequencies, coefficients = z["frequencies"], z["coefficients"]
    for array in (trajectory, kspace, frequencies, coefficients):
        if not np.isfinite(array).all():
            raise ValueError("Input contains non-finite values.")
    if frequencies.shape != (125, 3) or coefficients.shape != (15, 125):
        raise ValueError("Expected 125 Fourier basis functions per coil.")
    tensor = lambda x: torch.as_tensor(x, device=device)
    return SimpleNamespace(
        traj=tensor(trajectory.reshape(-1, 3)),
        kspace=tensor(kspace.reshape(15, -1)),
        csm=maps,
        coil_freqs=tensor(frequencies),
        coil_coeffs=tensor(coefficients),
        img_size=meta["shape"][0],
    )


def reconstruction_fingerprint(directory):
    """Hash acquisition and calibration checksums, excluding evaluation-only data."""
    checksums = json.loads((Path(directory) / "checksums.json").read_text())
    inputs = {k: v for k, v in checksums.items() if k not in ("reference.npz", "metadata.json")}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
