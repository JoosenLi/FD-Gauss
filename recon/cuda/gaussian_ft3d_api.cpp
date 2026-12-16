#include <torch/extension.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x) TORCH_CHECK(x.dtype() == torch::kFloat32, #x " must be float32")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_FLOAT(x)

void gaussian_ft_quat_forward_cuda(
    const torch::Tensor& traj,
    const torch::Tensor& mu,
    const torch::Tensor& log_scale,
    const torch::Tensor& quaternion,
    const torch::Tensor& w_real,
    const torch::Tensor& w_imag,
    float omega_scale,
    float norm_factor,
    float min_scale,
    float max_scale,
    torch::Tensor& out_real,
    torch::Tensor& out_imag);

void gaussian_ft_quat_backward_cuda(
    const torch::Tensor& grad_real,
    const torch::Tensor& grad_imag,
    const torch::Tensor& traj,
    const torch::Tensor& mu,
    const torch::Tensor& log_scale,
    const torch::Tensor& quaternion,
    const torch::Tensor& w_real,
    const torch::Tensor& w_imag,
    float omega_scale,
    float norm_factor,
    float min_scale,
    float max_scale,
    torch::Tensor& grad_mu,
    torch::Tensor& grad_log_scale,
    torch::Tensor& grad_quaternion,
    torch::Tensor& grad_w_real,
    torch::Tensor& grad_w_imag);

std::tuple<torch::Tensor, torch::Tensor> forward_quat(
    torch::Tensor traj,
    torch::Tensor mu,
    torch::Tensor log_scale,
    torch::Tensor quaternion,
    torch::Tensor w_real,
    torch::Tensor w_imag,
    float omega_scale,
    float norm_factor,
    float min_scale,
    float max_scale) {
    CHECK_INPUT(traj);
    CHECK_INPUT(mu);
    CHECK_INPUT(log_scale);
    CHECK_INPUT(quaternion);
    CHECK_INPUT(w_real);
    CHECK_INPUT(w_imag);
    TORCH_CHECK(traj.dim() == 2 && traj.size(1) == 3, "traj must have shape (M,3)");
    TORCH_CHECK(mu.dim() == 2 && mu.size(1) == 3, "mu must have shape (N,3)");
    TORCH_CHECK(log_scale.sizes() == mu.sizes(), "log_scale must have shape (N,3)");
    TORCH_CHECK(quaternion.dim() == 2 && quaternion.size(0) == mu.size(0) && quaternion.size(1) == 4,
                "quaternion must have shape (N,4)");
    TORCH_CHECK(w_real.dim() == 1 && w_real.size(0) == mu.size(0), "w_real must have shape (N,)");
    TORCH_CHECK(w_imag.sizes() == w_real.sizes(), "w_imag must match w_real");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(traj.device());
    auto out_real = torch::zeros({traj.size(0)}, opts);
    auto out_imag = torch::zeros({traj.size(0)}, opts);
    gaussian_ft_quat_forward_cuda(traj, mu, log_scale, quaternion, w_real, w_imag, omega_scale, norm_factor, min_scale, max_scale, out_real, out_imag);
    return std::make_tuple(out_real, out_imag);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> backward_quat(
    torch::Tensor grad_real,
    torch::Tensor grad_imag,
    torch::Tensor traj,
    torch::Tensor mu,
    torch::Tensor log_scale,
    torch::Tensor quaternion,
    torch::Tensor w_real,
    torch::Tensor w_imag,
    float omega_scale,
    float norm_factor,
    float min_scale,
    float max_scale) {
    CHECK_INPUT(grad_real);
    CHECK_INPUT(grad_imag);
    CHECK_INPUT(traj);
    CHECK_INPUT(mu);
    CHECK_INPUT(log_scale);
    CHECK_INPUT(quaternion);
    CHECK_INPUT(w_real);
    CHECK_INPUT(w_imag);
    auto grad_mu = torch::zeros_like(mu);
    auto grad_log_scale = torch::zeros_like(log_scale);
    auto grad_quaternion = torch::zeros_like(quaternion);
    auto grad_w_real = torch::zeros_like(w_real);
    auto grad_w_imag = torch::zeros_like(w_imag);
    gaussian_ft_quat_backward_cuda(grad_real, grad_imag, traj, mu, log_scale, quaternion, w_real, w_imag, omega_scale, norm_factor, min_scale, max_scale, grad_mu, grad_log_scale, grad_quaternion, grad_w_real, grad_w_imag);
    return std::make_tuple(grad_mu, grad_log_scale, grad_quaternion, grad_w_real, grad_w_imag);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_quat", &forward_quat, "Full-quaternion Gaussian analytical FT forward (CUDA)");
    m.def("backward_quat", &backward_quat, "Full-quaternion Gaussian analytical FT backward (CUDA)");
}
