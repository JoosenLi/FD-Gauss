

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>

namespace {

constexpr float TWO_PI_32 = 15.749609945722419f;   
constexpr int TILE = 64;
constexpr int BWD_THREADS = 256;

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
  return fminf(fmaxf(v, lo), hi);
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

__global__ void eval3d_forward_kernel(
    const float* __restrict__ coords, const float* __restrict__ mu,
    const float* __restrict__ logs, const float* __restrict__ quaternion,
    const float* __restrict__ wr, const float* __restrict__ wi,
    int P, int N, int amp_mode, float mass_ref, float min_scale, float max_scale,
    float cutoff2, float* __restrict__ out_re, float* __restrict__ out_im) {
  __shared__ float tile[TILE * 17];
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  float x = 0.f, y = 0.f, z = 0.f;
  if (p < P) { x = coords[3 * p]; y = coords[3 * p + 1]; z = coords[3 * p + 2]; }
  float acc_re = 0.f, acc_im = 0.f;

  for (int base = 0; base < N; base += TILE) {
    int count = min(TILE, N - base);
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
      int n = base + i;
      float* t = &tile[i * 17];
      t[0] = mu[3 * n]; t[1] = mu[3 * n + 1]; t[2] = mu[3 * n + 2];
      t[3] = clampf(__expf(logs[3 * n]), min_scale, max_scale);
      t[4] = clampf(__expf(logs[3 * n + 1]), min_scale, max_scale);
      t[5] = clampf(__expf(logs[3 * n + 2]), min_scale, max_scale);
      float qw, qx, qy, qz, qn;
      normalize_quat(quaternion, n, qw, qx, qy, qz, qn);
      RotationMatrix Rm = quat_to_rotation_unit(qw, qx, qy, qz);
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) t[6 + 3 * r + c] = Rm.r[r][c];
      t[15] = wr[n]; t[16] = wi[n];
    }
    __syncthreads();
    if (p < P) {
      for (int i = 0; i < count; ++i) {
        const float* t = &tile[i * 17];
        float dx = x - t[0], dy = y - t[1], dz = z - t[2];
        
        float l0 = t[6] * dx + t[9] * dy + t[12] * dz;
        float l1 = t[7] * dx + t[10] * dy + t[13] * dz;
        float l2 = t[8] * dx + t[11] * dy + t[14] * dz;
        float u = l0 / t[3], v = l1 / t[4], w = l2 / t[5];
        float q = u * u + v * v + w * w;
        if (cutoff2 > 0.f && q > cutoff2) continue;
        float A = (amp_mode == 1) ? (mass_ref / (TWO_PI_32 * t[3] * t[4] * t[5])) : 1.f;
        float b = A * __expf(-0.5f * q);
        acc_re += t[15] * b;
        acc_im += t[16] * b;
      }
    }
    __syncthreads();
  }
  if (p < P) { out_re[p] = acc_re; out_im[p] = acc_im; }
}

__global__ void eval3d_backward_kernel(
    const float* __restrict__ gr, const float* __restrict__ gi,
    const float* __restrict__ coords, const float* __restrict__ mu,
    const float* __restrict__ logs, const float* __restrict__ quaternion,
    const float* __restrict__ wr, const float* __restrict__ wi,
    int P, int N, int amp_mode, float mass_ref, float min_scale, float max_scale,
    float cutoff2, float* __restrict__ gmu, float* __restrict__ glogs,
    float* __restrict__ gquat, float* __restrict__ gwr, float* __restrict__ gwi) {
  int n = blockIdx.x;
  if (n >= N) return;
  float raw[3] = {__expf(logs[3 * n]), __expf(logs[3 * n + 1]), __expf(logs[3 * n + 2])};
  float s[3] = {clampf(raw[0], min_scale, max_scale), clampf(raw[1], min_scale, max_scale),
                clampf(raw[2], min_scale, max_scale)};
  float m[3] = {mu[3 * n], mu[3 * n + 1], mu[3 * n + 2]};
  float qw, qx, qy, qz, qnorm;
  normalize_quat(quaternion, n, qw, qx, qy, qz, qnorm);
  RotationMatrix Rm = quat_to_rotation_unit(qw, qx, qy, qz);
  float R[9];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R[3 * r + c] = Rm.r[r][c];
  float wrn = wr[n], win = wi[n];
  float A = (amp_mode == 1) ? (mass_ref / (TWO_PI_32 * s[0] * s[1] * s[2])) : 1.f;
  float mone = (amp_mode == 1) ? -1.f : 0.f;

  float a[17];
  for (int j = 0; j < 17; ++j) a[j] = 0.f;   

  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    float d[3] = {coords[3 * p] - m[0], coords[3 * p + 1] - m[1], coords[3 * p + 2] - m[2]};
    float l0 = R[0] * d[0] + R[3] * d[1] + R[6] * d[2];
    float l1 = R[1] * d[0] + R[4] * d[1] + R[7] * d[2];
    float l2 = R[2] * d[0] + R[5] * d[1] + R[8] * d[2];
    float u[3] = {l0 / s[0], l1 / s[1], l2 / s[2]};
    float q = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    if (cutoff2 > 0.f && q > cutoff2) continue;
    float b = A * __expf(-0.5f * q);
    float grp = gr[p], gip = gi[p];
    float common = (grp * wrn + gip * win) * b;
    a[15] += grp * b;
    a[16] += gip * b;
    
    for (int i = 0; i < 3; ++i) {
      float acc = 0.f;
      for (int j = 0; j < 3; ++j) acc += (u[j] / s[j]) * R[3 * i + j];
      a[i] += common * acc;
    }
    
    for (int j = 0; j < 3; ++j) a[3 + j] += common * (mone + u[j] * u[j]);
    
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        a[6 + 3 * i + j] += common * (-(u[j] / s[j]) * d[i]);
  }

  __shared__ float sh[BWD_THREADS * 17];
  for (int j = 0; j < 17; ++j) sh[threadIdx.x * 17 + j] = a[j];
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      for (int j = 0; j < 17; ++j)
        sh[threadIdx.x * 17 + j] += sh[(threadIdx.x + stride) * 17 + j];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < 3; ++i) {
      gmu[3 * n + i] = sh[i];
      float act = (raw[i] >= min_scale && raw[i] <= max_scale) ? 1.f : 0.f;
      glogs[3 * n + i] = sh[3 + i] * act;
    }
    
    float dR[3][3];
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dR[r][c] = sh[6 + 3 * r + c];
    float gw, gx, gy, gz;
    dR_to_dunit_quat(dR, qw, qx, qy, qz, gw, gx, gy, gz);
    const float dot = gw * qw + gx * qx + gy * qy + gz * qz;
    const float inv = 1.0f / fmaxf(qnorm, 1e-8f);
    gquat[4 * n + 0] = (gw - qw * dot) * inv;
    gquat[4 * n + 1] = (gx - qx * dot) * inv;
    gquat[4 * n + 2] = (gy - qy * dot) * inv;
    gquat[4 * n + 3] = (gz - qz * dot) * inv;
    gwr[n] = sh[15];
    gwi[n] = sh[16];
  }
}

}  

std::vector<torch::Tensor> eval3d_forward(
    torch::Tensor coords, torch::Tensor mu, torch::Tensor logs, torch::Tensor quaternion,
    torch::Tensor wr, torch::Tensor wi, int64_t amp_mode, double mass_ref,
    double min_scale, double max_scale, double cutoff_sigma) {
  const c10::cuda::CUDAGuard guard(coords.device());
  int P = coords.size(0), N = mu.size(0);
  auto out_re = torch::empty({P}, coords.options());
  auto out_im = torch::empty({P}, coords.options());
  int threads = 256, blocks = (P + threads - 1) / threads;
  float cutoff2 = (cutoff_sigma > 0.0) ? (float)(cutoff_sigma * cutoff_sigma) : 0.f;
  auto stream = c10::cuda::getCurrentCUDAStream();
  eval3d_forward_kernel<<<blocks, threads, 0, stream>>>(
      coords.data_ptr<float>(), mu.data_ptr<float>(), logs.data_ptr<float>(),
      quaternion.data_ptr<float>(), wr.data_ptr<float>(), wi.data_ptr<float>(), P, N,
      (int)amp_mode, (float)mass_ref, (float)min_scale, (float)max_scale, cutoff2,
      out_re.data_ptr<float>(), out_im.data_ptr<float>());
  return {out_re, out_im};
}

std::vector<torch::Tensor> eval3d_backward(
    torch::Tensor gr, torch::Tensor gi, torch::Tensor coords, torch::Tensor mu,
    torch::Tensor logs, torch::Tensor quaternion, torch::Tensor wr, torch::Tensor wi,
    int64_t amp_mode, double mass_ref, double min_scale, double max_scale,
    double cutoff_sigma) {
  const c10::cuda::CUDAGuard guard(coords.device());
  int P = coords.size(0), N = mu.size(0);
  auto opts = mu.options();
  auto gmu = torch::zeros({N, 3}, opts), glogs = torch::zeros({N, 3}, opts);
  auto gquat = torch::zeros({N, 4}, opts);
  auto gwr = torch::zeros({N}, opts), gwi = torch::zeros({N}, opts);
  float cutoff2 = (cutoff_sigma > 0.0) ? (float)(cutoff_sigma * cutoff_sigma) : 0.f;
  auto stream = c10::cuda::getCurrentCUDAStream();
  eval3d_backward_kernel<<<N, BWD_THREADS, 0, stream>>>(
      gr.data_ptr<float>(), gi.data_ptr<float>(), coords.data_ptr<float>(),
      mu.data_ptr<float>(), logs.data_ptr<float>(), quaternion.data_ptr<float>(),
      wr.data_ptr<float>(), wi.data_ptr<float>(), P, N, (int)amp_mode, (float)mass_ref,
      (float)min_scale, (float)max_scale, cutoff2, gmu.data_ptr<float>(),
      glogs.data_ptr<float>(), gquat.data_ptr<float>(), gwr.data_ptr<float>(),
      gwi.data_ptr<float>());
  return {gmu, glogs, gquat, gwr, gwi};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("eval3d_forward", &eval3d_forward, "3D Gaussian volume render forward (CUDA)");
  m.def("eval3d_backward", &eval3d_backward, "3D Gaussian volume render backward (CUDA)");
}
