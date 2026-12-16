"""Numerical checks on CUDA; no CPU training or fallback."""

import numpy as np
import pytest
import torch
from recon.models.gaussian import StaticGaussian3D
from recon.models.fourier import (
    analytical_gaussian_fourier_3d,
    coil_gaussian_fourier_3d,
)
from recon.b2b import B2BGaussian3D
from recon.coordinates import normalized_grid_coords
from recon.nufft import RasterNUFFTForward


@pytest.fixture(autouse=True)
def cuda():
    assert torch.cuda.is_available(), "These tests require CUDA."
    torch.cuda.set_device(0)
    torch.manual_seed(4)


def test_gaussian_cuda_matches_reference_and_gradients():
    model = StaticGaussian3D(7, (16,) * 3, init_scale=0.12).cuda()
    with torch.no_grad():
        model.w_real.normal_()
        model.w_imag.normal_()
        model.quaternion.normal_()
    traj = torch.randn(31, 3, device="cuda") * 0.04
    probe = torch.randn(31, dtype=torch.complex64, device="cuda")
    a = analytical_gaussian_fourier_3d(model, traj, use_cuda=True)
    b = analytical_gaussian_fourier_3d(model, traj, use_cuda=False)
    torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-7)
    ga = torch.autograd.grad(
        (a.conj() * probe).real.sum(), tuple(model.parameters()), retain_graph=True
    )
    gb = torch.autograd.grad((b.conj() * probe).real.sum(), tuple(model.parameters()))
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=2e-3, atol=3e-6)


def test_b2b_cuda_matches_reference():
    model = B2BGaussian3D(5, 3, (16,) * 3, init_scale=0.15).cuda()
    traj = torch.rand(23, 3, device="cuda") * 0.2 - 0.1
    with torch.no_grad():
        model.w_real.normal_()
        model.w_imag.normal_()
    a = model.kspace(traj, np.pi * 16, use_cuda=True)
    b = model.kspace(traj, np.pi * 16, use_cuda=False)
    torch.testing.assert_close(a, b, rtol=4e-4, atol=2e-6)
    ga = torch.autograd.grad(a.real.sum(), tuple(model.parameters()), retain_graph=True)
    gb = torch.autograd.grad(b.real.sum(), tuple(model.parameters()))
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=3e-3, atol=2e-5)


def test_nufft_matches_direct_dft_and_adjoint():
    shape = (8,) * 3
    traj = torch.rand(43, 3, device="cuda") * 0.9 - 0.45
    op = RasterNUFFTForward(shape, traj)
    x = torch.randn(shape, dtype=torch.complex64, device="cuda", requires_grad=True)
    coords = normalized_grid_coords(shape, device="cuda")
    matrix = torch.exp(-1j * (np.pi * 8 * traj @ coords.T)) * (2 / 8) ** 3
    actual = op(x)
    expected = matrix @ x.flatten()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=4e-5)
    y = torch.randn_like(actual)
    grad = torch.autograd.grad((actual.conj() * y).real.sum(), x)[0]
    exact = (matrix.conj().T @ y).reshape(shape)
    torch.testing.assert_close(grad, exact, rtol=2e-3, atol=4e-5)


def test_zero_mode_coil_identity():
    model = StaticGaussian3D(4, (16,) * 3, init_scale=0.1).cuda()
    traj = torch.rand(17, 3, device="cuda") * 0.2 - 0.1
    coefficients = torch.tensor([[1 + 2j], [0.5 - 0.3j]], device="cuda")
    actual = coil_gaussian_fourier_3d(
        model, traj, torch.zeros(1, 3, device="cuda"), coefficients, use_cuda=True
    )
    expected = (
        coefficients * analytical_gaussian_fourier_3d(model, traj, use_cuda=True)[None]
    )
    torch.testing.assert_close(actual, expected)


def test_gaussian_renderer_matches_reference_and_gradients():
    model = StaticGaussian3D(5, (16,) * 3, init_scale=0.13).cuda()
    with torch.no_grad():
        model.w_real.normal_()
        model.w_imag.normal_()
        model.quaternion.normal_()
    points = torch.rand(37, 3, device="cuda") * 0.8 - 0.4
    a = model.forward_cuda(points, cutoff_sigma=0.0)
    b = model(points)
    torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-6)
    ga = torch.autograd.grad(a.real.sum(), tuple(model.parameters()), retain_graph=True)
    gb = torch.autograd.grad(b.real.sum(), tuple(model.parameters()))
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=2e-3, atol=2e-5)


def test_continuous_tv_cuda_value_and_gradients():
    from recon.continuous_tv import sampled_tv

    model = StaticGaussian3D(9, (16,) * 3, init_scale=0.2).cuda()
    with torch.no_grad():
        model.w_real.normal_()
        model.w_imag.normal_()
        model.quaternion.normal_()
    points = torch.rand(37, 3, device="cuda") - 0.5
    a = sampled_tv(model, points=points, grid_spacing=2 / 48, use_cuda=True)
    b = sampled_tv(model, points=points, grid_spacing=2 / 48, use_cuda=False)
    torch.testing.assert_close(a, b, rtol=3e-4, atol=1e-6)
    ga = torch.autograd.grad(a, tuple(model.parameters()), retain_graph=True)
    gb = torch.autograd.grad(b, tuple(model.parameters()))
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=3e-3, atol=3e-5)


def test_ridge_initialization_recovers_known_weights():
    from types import SimpleNamespace
    from recon.initialization import ridge_ls_weight_init_3d

    model = StaticGaussian3D(5, (16,) * 3, init_scale=0.1).cuda()
    with torch.no_grad():
        model.w_real.normal_()
        model.w_imag.normal_()
    trajectory = torch.randn(127, 3, device="cuda") * 0.07
    target = analytical_gaussian_fourier_3d(model, trajectory, use_cuda=False).detach()
    case = SimpleNamespace(traj=trajectory, kspace=target)
    ridge_ls_weight_init_3d(model, case, lam=0, solver="dense", verbose=False)
    prediction = analytical_gaussian_fourier_3d(model, trajectory, use_cuda=False)
    torch.testing.assert_close(prediction, target, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("amplitude", ["peak", "integrated_mass"])
def test_tiled_fourier_value_and_gradients(amplitude):
    model = StaticGaussian3D(
        13, (16,) * 3, init_scale=0.1, amplitude_parameterization=amplitude
    ).cuda()
    with torch.no_grad():
        model.w_real.normal_()
        model.w_imag.normal_()
        model.quaternion.normal_()
    traj = torch.randn(513, 3, device="cuda") * 0.1
    a = analytical_gaussian_fourier_3d(model, traj, use_cuda=True, use_tiled=True)
    b = analytical_gaussian_fourier_3d(model, traj, use_cuda=False)
    torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-6)
    probe = torch.randn_like(a)
    ga = torch.autograd.grad(
        (a.conj() * probe).real.sum(), tuple(model.parameters()), retain_graph=True
    )
    gb = torch.autograd.grad((b.conj() * probe).real.sum(), tuple(model.parameters()))
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=3e-3, atol=3e-5)


def test_cg_physical_units():
    from recon.nufft import cg_reconstruction

    size = 8
    coordinates = torch.arange(size, device="cuda", dtype=torch.float32) / size - 0.5
    trajectory = torch.cartesian_prod(coordinates, coordinates, coordinates)
    operator = RasterNUFFTForward((size,) * 3, trajectory)
    reference = torch.randn((size,) * 3, dtype=torch.complex64, device="cuda")
    kspace = operator(reference).detach()
    native = cg_reconstruction(kspace, trajectory, (size,) * 3, max_iter=4)
    torch.testing.assert_close(native / operator.scale, reference, rtol=5e-4, atol=5e-4)


def test_complex_tv_prox_matches_two_point_solution():
    from recon.nufft import tv_prox

    image = torch.tensor([0, 2 + 2j], dtype=torch.complex64, device="cuda")
    direction = image[1] / image[1].abs()
    expected = torch.stack((0.1 * direction, image[1] - 0.1 * direction))
    actual = tv_prox(image, 0.1, iters=100)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
