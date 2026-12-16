#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr float TWO_PI_32 = 15.749609945722419f;

__device__ __forceinline__ float clamp_scale(float raw, float min_scale, float max_scale) {
    return fminf(fmaxf(raw, min_scale), max_scale);
}

struct RotationMatrix {
    float r[3][3];
};

__device__ __forceinline__ RotationMatrix quat_to_rotation_unit(float qw, float qx, float qy, float qz) {
    RotationMatrix R;
    const float x2 = qx * qx;
    const float y2 = qy * qy;
    const float z2 = qz * qz;
    const float xy = qx * qy;
    const float xz = qx * qz;
    const float yz = qy * qz;
    const float wx = qw * qx;
    const float wy = qw * qy;
    const float wz = qw * qz;
    R.r[0][0] = 1.0f - 2.0f * (y2 + z2);
    R.r[0][1] = 2.0f * (xy - wz);
    R.r[0][2] = 2.0f * (xz + wy);
    R.r[1][0] = 2.0f * (xy + wz);
    R.r[1][1] = 1.0f - 2.0f * (x2 + z2);
    R.r[1][2] = 2.0f * (yz - wx);
    R.r[2][0] = 2.0f * (xz - wy);
    R.r[2][1] = 2.0f * (yz + wx);
    R.r[2][2] = 1.0f - 2.0f * (x2 + y2);
    return R;
}

__device__ __forceinline__ void normalize_quat(
    const float* __restrict__ quaternion,
    int n,
    float& qw,
    float& qx,
    float& qy,
    float& qz,
    float& qnorm) {
    const float rw = quaternion[n * 4 + 0];
    const float rx = quaternion[n * 4 + 1];
    const float ry = quaternion[n * 4 + 2];
    const float rz = quaternion[n * 4 + 3];
    qnorm = sqrtf(rw * rw + rx * rx + ry * ry + rz * rz + 1e-12f);
    const float inv = 1.0f / qnorm;
    qw = rw * inv;
    qx = rx * inv;
    qy = ry * inv;
    qz = rz * inv;
}

__device__ __forceinline__ void dR_to_dunit_quat(
    const float dR[3][3],
    float qw,
    float qx,
    float qy,
    float qz,
    float& dqw,
    float& dqx,
    float& dqy,
    float& dqz) {
    dqw = 2.0f * (
        dR[0][1] * (-qz) + dR[0][2] * qy +
        dR[1][0] * qz + dR[1][2] * (-qx) +
        dR[2][0] * (-qy) + dR[2][1] * qx
    );
    dqx = 2.0f * (
        dR[0][1] * qy + dR[0][2] * qz +
        dR[1][0] * qy + dR[1][1] * (-2.0f * qx) + dR[1][2] * (-qw) +
        dR[2][0] * qz + dR[2][1] * qw + dR[2][2] * (-2.0f * qx)
    );
    dqy = 2.0f * (
        dR[0][0] * (-2.0f * qy) + dR[0][1] * qx + dR[0][2] * qw +
        dR[1][0] * qx + dR[1][2] * qz +
        dR[2][0] * (-qw) + dR[2][1] * qz + dR[2][2] * (-2.0f * qy)
    );
    dqz = 2.0f * (
        dR[0][0] * (-2.0f * qz) + dR[0][1] * (-qw) + dR[0][2] * qx +
        dR[1][0] * qw + dR[1][1] * (-2.0f * qz) + dR[1][2] * qy +
        dR[2][0] * qx + dR[2][1] * qy
    );
}

__global__ void ft_quat_forward_kernel(
    const float* __restrict__ traj,
    const float* __restrict__ mu,
    const float* __restrict__ log_scale,
    const float* __restrict__ quaternion,
    const float* __restrict__ w_real,
    const float* __restrict__ w_imag,
    int M,
    int N,
    float omega_scale,
    float norm_factor,
    float min_scale,
    float max_scale,
    float* __restrict__ out_real,
    float* __restrict__ out_imag) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float kx = traj[m * 3 + 0] * omega_scale;
    const float ky = traj[m * 3 + 1] * omega_scale;
    const float kz = traj[m * 3 + 2] * omega_scale;

    float acc_r = 0.0f;
    float acc_i = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        const float sx = clamp_scale(expf(log_scale[n * 3 + 0]), min_scale, max_scale);
        const float sy = clamp_scale(expf(log_scale[n * 3 + 1]), min_scale, max_scale);
        const float sz = clamp_scale(expf(log_scale[n * 3 + 2]), min_scale, max_scale);
        float qw, qx, qy, qz, qnorm;
        normalize_quat(quaternion, n, qw, qx, qy, qz, qnorm);
        RotationMatrix R = quat_to_rotation_unit(qw, qx, qy, qz);
        const float kl0 = kx * R.r[0][0] + ky * R.r[1][0] + kz * R.r[2][0];
        const float kl1 = kx * R.r[0][1] + ky * R.r[1][1] + kz * R.r[2][1];
        const float kl2 = kx * R.r[0][2] + ky * R.r[1][2] + kz * R.r[2][2];
        const float amp = TWO_PI_32 * sx * sy * sz * norm_factor;
        const float decay = 0.5f * (kl0 * kl0 * sx * sx + kl1 * kl1 * sy * sy + kl2 * kl2 * sz * sz);
        const float mag = amp * expf(-decay);
        const float phase = kx * mu[n * 3 + 0] + ky * mu[n * 3 + 1] + kz * mu[n * 3 + 2];
        float ss, cc;
        sincosf(-phase, &ss, &cc);
        const float br = mag * cc;
        const float bi = mag * ss;
        acc_r += br * w_real[n] - bi * w_imag[n];
        acc_i += br * w_imag[n] + bi * w_real[n];
    }

    __shared__ float sh_r[256];
    __shared__ float sh_i[256];
    sh_r[threadIdx.x] = acc_r;
    sh_i[threadIdx.x] = acc_i;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sh_r[threadIdx.x] += sh_r[threadIdx.x + stride];
            sh_i[threadIdx.x] += sh_i[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_real[m] = sh_r[0];
        out_imag[m] = sh_i[0];
    }
}

__global__ void ft_quat_backward_kernel(
    const float* __restrict__ grad_real,
    const float* __restrict__ grad_imag,
    const float* __restrict__ traj,
    const float* __restrict__ mu,
    const float* __restrict__ log_scale,
    const float* __restrict__ quaternion,
    const float* __restrict__ w_real,
    const float* __restrict__ w_imag,
    int M,
    int N,
    float omega_scale,
    float norm_factor,
    float min_scale,
    float max_scale,
    float* __restrict__ grad_mu,
    float* __restrict__ grad_log_scale,
    float* __restrict__ grad_quaternion,
    float* __restrict__ grad_w_real,
    float* __restrict__ grad_w_imag) {
    const int n = blockIdx.x;
    if (n >= N) return;

    const float mux = mu[n * 3 + 0];
    const float muy = mu[n * 3 + 1];
    const float muz = mu[n * 3 + 2];
    const float raw_sx = expf(log_scale[n * 3 + 0]);
    const float raw_sy = expf(log_scale[n * 3 + 1]);
    const float raw_sz = expf(log_scale[n * 3 + 2]);
    const float sx = clamp_scale(raw_sx, min_scale, max_scale);
    const float sy = clamp_scale(raw_sy, min_scale, max_scale);
    const float sz = clamp_scale(raw_sz, min_scale, max_scale);
    const bool active_x = raw_sx >= min_scale && raw_sx <= max_scale;
    const bool active_y = raw_sy >= min_scale && raw_sy <= max_scale;
    const bool active_z = raw_sz >= min_scale && raw_sz <= max_scale;
    float qw, qx, qy, qz, qnorm;
    normalize_quat(quaternion, n, qw, qx, qy, qz, qnorm);
    RotationMatrix R = quat_to_rotation_unit(qw, qx, qy, qz);
    const float amp = TWO_PI_32 * sx * sy * sz * norm_factor;
    const float wr = w_real[n];
    const float wi = w_imag[n];

    float gw_r = 0.0f, gw_i = 0.0f;
    float gmx = 0.0f, gmy = 0.0f, gmz = 0.0f;
    float glx = 0.0f, gly = 0.0f, glz = 0.0f;
    float dR00 = 0.0f, dR01 = 0.0f, dR02 = 0.0f;
    float dR10 = 0.0f, dR11 = 0.0f, dR12 = 0.0f;
    float dR20 = 0.0f, dR21 = 0.0f, dR22 = 0.0f;

    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        const float kx = traj[m * 3 + 0] * omega_scale;
        const float ky = traj[m * 3 + 1] * omega_scale;
        const float kz = traj[m * 3 + 2] * omega_scale;
        const float kl0 = kx * R.r[0][0] + ky * R.r[1][0] + kz * R.r[2][0];
        const float kl1 = kx * R.r[0][1] + ky * R.r[1][1] + kz * R.r[2][1];
        const float kl2 = kx * R.r[0][2] + ky * R.r[1][2] + kz * R.r[2][2];
        const float decay = 0.5f * (kl0 * kl0 * sx * sx + kl1 * kl1 * sy * sy + kl2 * kl2 * sz * sz);
        const float mag = amp * expf(-decay);
        const float phase = kx * mux + ky * muy + kz * muz;
        float ss, cc;
        sincosf(-phase, &ss, &cc);
        const float br = mag * cc;
        const float bi = mag * ss;
        const float gr = grad_real[m];
        const float gi = grad_imag[m];

        const float adj_basis_r = gr * br + gi * bi;
        const float adj_basis_i = gr * bi - gi * br;
        gw_r += adj_basis_r;
        gw_i += -adj_basis_i;

        const float weighted_r = br * wr - bi * wi;
        const float weighted_i = br * wi + bi * wr;
        const float common_r = gr * weighted_r + gi * weighted_i;
        const float common_i = gr * weighted_i - gi * weighted_r;

        gmx += common_i * kx;
        gmy += common_i * ky;
        gmz += common_i * kz;
        if (active_x) glx += common_r * (1.0f - sx * sx * kl0 * kl0);
        if (active_y) gly += common_r * (1.0f - sy * sy * kl1 * kl1);
        if (active_z) glz += common_r * (1.0f - sz * sz * kl2 * kl2);

        const float c0 = -common_r * sx * sx * kl0;
        const float c1 = -common_r * sy * sy * kl1;
        const float c2 = -common_r * sz * sz * kl2;
        dR00 += kx * c0; dR01 += kx * c1; dR02 += kx * c2;
        dR10 += ky * c0; dR11 += ky * c1; dR12 += ky * c2;
        dR20 += kz * c0; dR21 += kz * c1; dR22 += kz * c2;
    }

    __shared__ float sh[12][256];
    sh[0][threadIdx.x] = gw_r;
    sh[1][threadIdx.x] = gw_i;
    sh[2][threadIdx.x] = gmx;
    sh[3][threadIdx.x] = gmy;
    sh[4][threadIdx.x] = gmz;
    sh[5][threadIdx.x] = glx;
    sh[6][threadIdx.x] = gly;
    sh[7][threadIdx.x] = glz;
    sh[8][threadIdx.x] = dR00;
    sh[9][threadIdx.x] = dR01;
    sh[10][threadIdx.x] = dR02;
    sh[11][threadIdx.x] = dR10;
    __shared__ float sh_extra[5][256];
    sh_extra[0][threadIdx.x] = dR11;
    sh_extra[1][threadIdx.x] = dR12;
    sh_extra[2][threadIdx.x] = dR20;
    sh_extra[3][threadIdx.x] = dR21;
    sh_extra[4][threadIdx.x] = dR22;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            #pragma unroll
            for (int i = 0; i < 12; ++i) sh[i][threadIdx.x] += sh[i][threadIdx.x + stride];
            #pragma unroll
            for (int i = 0; i < 5; ++i) sh_extra[i][threadIdx.x] += sh_extra[i][threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float dR[3][3];
        dR[0][0] = sh[8][0];
        dR[0][1] = sh[9][0];
        dR[0][2] = sh[10][0];
        dR[1][0] = sh[11][0];
        dR[1][1] = sh_extra[0][0];
        dR[1][2] = sh_extra[1][0];
        dR[2][0] = sh_extra[2][0];
        dR[2][1] = sh_extra[3][0];
        dR[2][2] = sh_extra[4][0];
        float gqw_unit, gqx_unit, gqy_unit, gqz_unit;
        dR_to_dunit_quat(dR, qw, qx, qy, qz, gqw_unit, gqx_unit, gqy_unit, gqz_unit);
        const float dot = gqw_unit * qw + gqx_unit * qx + gqy_unit * qy + gqz_unit * qz;
        const float inv_norm = 1.0f / fmaxf(qnorm, 1e-8f);

        grad_w_real[n] = sh[0][0];
        grad_w_imag[n] = sh[1][0];
        grad_mu[n * 3 + 0] = sh[2][0];
        grad_mu[n * 3 + 1] = sh[3][0];
        grad_mu[n * 3 + 2] = sh[4][0];
        grad_log_scale[n * 3 + 0] = sh[5][0];
        grad_log_scale[n * 3 + 1] = sh[6][0];
        grad_log_scale[n * 3 + 2] = sh[7][0];
        grad_quaternion[n * 4 + 0] = (gqw_unit - qw * dot) * inv_norm;
        grad_quaternion[n * 4 + 1] = (gqx_unit - qx * dot) * inv_norm;
        grad_quaternion[n * 4 + 2] = (gqy_unit - qy * dot) * inv_norm;
        grad_quaternion[n * 4 + 3] = (gqz_unit - qz * dot) * inv_norm;
    }
}

} 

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
    torch::Tensor& out_imag) {
    const int M = traj.size(0);
    const int N = mu.size(0);
    const int threads = 256;
    const c10::cuda::CUDAGuard guard(traj.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    ft_quat_forward_kernel<<<M, threads, 0, stream>>>(
        traj.data_ptr<float>(), mu.data_ptr<float>(), log_scale.data_ptr<float>(), quaternion.data_ptr<float>(),
        w_real.data_ptr<float>(), w_imag.data_ptr<float>(), M, N, omega_scale, norm_factor, min_scale, max_scale,
        out_real.data_ptr<float>(), out_imag.data_ptr<float>());
}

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
    torch::Tensor& grad_w_imag) {
    const int M = traj.size(0);
    const int N = mu.size(0);
    const int threads = 256;
    const c10::cuda::CUDAGuard guard(traj.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    ft_quat_backward_kernel<<<N, threads, 0, stream>>>(
        grad_real.data_ptr<float>(), grad_imag.data_ptr<float>(), traj.data_ptr<float>(), mu.data_ptr<float>(),
        log_scale.data_ptr<float>(), quaternion.data_ptr<float>(), w_real.data_ptr<float>(), w_imag.data_ptr<float>(),
        M, N, omega_scale, norm_factor, min_scale, max_scale,
        grad_mu.data_ptr<float>(), grad_log_scale.data_ptr<float>(), grad_quaternion.data_ptr<float>(),
        grad_w_real.data_ptr<float>(), grad_w_imag.data_ptr<float>());
}

