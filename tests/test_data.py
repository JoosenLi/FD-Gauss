"""Check fixed input integrity and the common coil representation."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from recon.data import load_case
from recon.coordinates import normalized_grid_coords

ROOT = Path(__file__).resolve().parents[1]


def test_fixed_data_checksums():
    root = ROOT / "data"
    for name, expected in json.loads((root / "checksums.json").read_text()).items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name


def test_grid_csm_is_same_fourier_fit():
    assert torch.cuda.is_available()
    case = load_case(ROOT / "data", "cuda:0")
    torch.manual_seed(123)
    idx = torch.randperm(128**3, device="cuda")[:257]
    coords = normalized_grid_coords((128,) * 3, device="cuda")[idx]
    expected = case.coil_coeffs @ torch.exp(1j * (coords @ case.coil_freqs.T)).T
    actual = case.csm.reshape(15, -1)[:, idx]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    levels = torch.arange(-2, 3, device="cuda") * (np.pi / 2)
    frequencies = torch.cartesian_prod(levels, levels, levels)
    torch.testing.assert_close(case.coil_freqs, frequencies, rtol=1e-6, atol=1e-6)
    assert case.traj.shape == (1024 * 129, 3)


def test_reconstruction_fingerprint_excludes_evaluation_only_data(tmp_path):
    from recon.data import reconstruction_fingerprint

    manifest = {"acquisition.npz": "acquisition-a", "fourier_csm.npz": "coils-a",
                "reference.npz": "reference-a", "metadata.json": "metadata-a"}
    path = tmp_path / "checksums.json"
    path.write_text(json.dumps(manifest))
    original = reconstruction_fingerprint(tmp_path)
    manifest.update({"reference.npz": "reference-b", "metadata.json": "metadata-b"})
    path.write_text(json.dumps(manifest))
    assert reconstruction_fingerprint(tmp_path) == original
    for key in ("acquisition.npz", "fourier_csm.npz"):
        changed = dict(manifest)
        changed[key] += "-changed"
        path.write_text(json.dumps(changed))
        assert reconstruction_fingerprint(tmp_path) != original
