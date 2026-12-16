"""Staged fits using the original reconstruction models and CUDA operators."""

import torch
from .coordinates import normalized_grid_coords, voxel_average_3d
from .initialization import init_centers_from_prior_3d, ridge_ls_weight_init_3d
from .continuous_tv import sampled_tv
from .regularization import complex_huber_tv
from .models.gaussian import StaticGaussian3D
from .models.fourier import coil_gaussian_fourier_3d
from .models.inr import HashINR
from .nufft import RasterNUFFTForward
from .losses import make_data_term


def sense_operator(case, gpu):
    return RasterNUFFTForward(
        (case.img_size,) * 3,
        case.traj,
        num_coils=15,
        csm=case.csm.cpu().numpy(),
        gpu_device_id=gpu,
    )


def fit_inr(case, prior, cfg, gpu):
    model = HashINR(config=cfg["inr"], ndim=3).to(case.kspace.device)
    op = sense_operator(case, gpu)
    coords = normalized_grid_coords(prior.shape, device=prior.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["inr_lr"])
    history = []
    for step in range(cfg.get("inr_warmup_steps", cfg["warmup_steps"])):
        if cfg.get("inr_full_grid_warmup", False):
            loss = (
                model.render_image(prior.shape) - prior
            ).abs().square().mean() / prior.abs().square().mean().clamp_min(1e-20)
        else:
            idx = torch.randint(coords.shape[0], (32768,), device=coords.device)
            loss = (model(coords[idx]) - prior.flatten()[idx]).abs().square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    objective = make_data_term(case.kspace, cfg["data_loss"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["inr_lr"])
    inr_steps = cfg.get("inr_steps", cfg["steps"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(inr_steps, 1))
    blind = case.csm.abs().square().sum(0) < 1e-8
    for step in range(inr_steps):
        image = model.render_image(prior.shape)
        data = objective(op(image))
        loss = (
            data + cfg["blind_weight"] * image[blind].abs().square().mean()
            if blind.any()
            else data
        )
        loss = loss + cfg.get("inr_tv_weight", 0.0) * complex_huber_tv(image)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        history.append({"step": step, "data_loss": float(data.detach())})
        if step % 25 == 0:
            print(f"  INR {step}: {float(data):.5g}", flush=True)
    with torch.no_grad():
        image = voxel_average_3d(model.render_image(tuple(2 * n for n in prior.shape)))
    return model, image, history


def fit_gaussian(case, prior, cfg, gpu, analytical):
    device = prior.device
    coords = normalized_grid_coords(prior.shape, device=device)
    target = prior.detach().clone()
    mu = init_centers_from_prior_3d(target, cfg["primitives"], seed=cfg["seed"])
    model = StaticGaussian3D(
        cfg["primitives"],
        prior.shape,
        amplitude_parameterization="integrated_mass" if analytical else "peak",
        init_scale=1.3 * 2 / case.img_size,
        min_scale=cfg.get("min_scale", 0.3 * 2 / case.img_size),
        max_scale=0.4,
        initial_mu=mu,
    ).to(device)
    if cfg.get("ridge_init", False):
        ridge_ls_weight_init_3d(model, case, max_samples=cfg["ridge_samples"])
    else:
        # Fit amplitudes to a shared k-space-derived prior at fixed geometry.
        opt = torch.optim.Adam([model.w_real, model.w_imag], lr=cfg["warmup_lr"])
        for step in range(cfg["warmup_steps"]):
            idx = torch.randint(coords.shape[0], (16384,), device=device)
            prediction = model.forward_cuda(
                coords[idx], cutoff_sigma=6.0 if analytical else 3.0
            )
            loss = (prediction - target.flatten()[idx]).abs().square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    objective = make_data_term(case.kspace, cfg["data_loss"])
    op = None if analytical else sense_operator(case, gpu)
    history = []
    lengths = cfg.get(
        "stage_steps",
        [cfg["steps"] // 3] * 2 + [cfg["steps"] - 2 * (cfg["steps"] // 3)],
    )
    generator = torch.Generator(device=device).manual_seed(cfg["seed"])
    tv_generator = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    for stage, length in enumerate(lengths):
        train_scale = stage >= (2 if cfg.get("stage_plan") == "mu_first" else 1)
        model.mu.requires_grad_(stage >= 1)
        model.log_scale.requires_grad_(train_scale)
        model.quaternion.requires_grad_(stage >= 2)
        groups = [{"params": [model.w_real, model.w_imag], "lr": cfg["weight_lr"]}]
        if stage >= 1:
            groups.append({"params": [model.mu], "lr": cfg["geometry_lr"]})
        if train_scale:
            groups.append({"params": [model.log_scale], "lr": cfg["scale_lr"]})
        if stage >= 2:
            groups.append({"params": [model.quaternion], "lr": cfg["scale_lr"]})
        opt = torch.optim.Adam(groups)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(length, 1)
        )
        for step in range(length):
            if analytical:
                idx = torch.randperm(
                    case.traj.shape[0], device=device, generator=generator
                )[: cfg["batch_samples"]]
                pred = coil_gaussian_fourier_3d(
                    model,
                    case.traj[idx],
                    case.coil_freqs,
                    case.coil_coeffs,
                    use_cuda=True,
                    use_tiled=cfg.get("tiled_fourier", False),
                )
                loss = objective(pred, idx)
            else:
                pred = op(model.render_volume(use_cuda=True, cutoff_sigma=3.0))
                loss = objective(pred)
            data = loss
            if cfg.get("tv_weight", 0):
                loss = loss + cfg["tv_weight"] * sampled_tv(
                    model,
                    n_samples=cfg["tv_samples"],
                    delta=cfg["tv_delta"],
                    generator=tv_generator,
                    grid_spacing=2.0 / cfg["tv_spacing_grid"],
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if cfg.get("cosine_schedule", False):
                scheduler.step()
            model.clamp_parameters_()
            history.append(
                {
                    "stage": stage,
                    "step": len(history),
                    "data_loss": float(data.detach()),
                    "total_loss": float(loss.detach()),
                }
            )
            if step % 25 == 0:
                print(
                    f'  {"IPG" if analytical else "Raster"} stage {stage} step {step}: {float(loss):.5g}',
                    flush=True,
                )
    with torch.no_grad():
        image = voxel_average_3d(model.render_volume(
            tuple(2 * n for n in prior.shape),
            use_cuda=True, cutoff_sigma=6.0 if analytical else 3.0
        ))
    return model, image, history
