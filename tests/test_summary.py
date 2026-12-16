"""Regression checks for the manuscript-compatible evaluation convention."""

import numpy as np
from scripts.summarize import align_and_measure, magnitude_ssim


def test_ssim_matches_independent_reference():
    # Expected value independently computed with scikit-image 0.25.2.
    generator = np.random.default_rng(21)
    image = generator.random((17, 18, 19)) + 0.2j * generator.random((17, 18, 19))
    reference = image + 0.1 * generator.normal(size=image.shape)
    assert abs(magnitude_ssim(image, reference) - 0.9471234877267511) < 1e-12


def test_complex_alignment_removes_global_phase_and_scale():
    generator = np.random.default_rng(9)
    reference = generator.random((12, 12, 12)).astype(np.complex64)
    image = reference * (2 + 3j)
    aligned, metrics = align_and_measure(
        image, reference, np.ones(reference.shape, dtype=bool)
    )
    np.testing.assert_allclose(aligned, reference, rtol=1e-6, atol=1e-6)
    assert metrics["ssim"] > 0.999999
    assert metrics["psnr_db"] > 110
