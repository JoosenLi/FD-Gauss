// Fused CUDA kernel for the raster-free spatial regularizer (see
// recon/continuous_tv.py).
//
// grad_rho -- analytic grad of rho at continuous points, O(M N). Backs the
// unbiased continuous-domain TV estimator that replaces the rasterized TV on the
// analytical-Gaussian arms.
//
// It is ~1e3 x fewer operations than the data term's V*S*N Gaussian evaluations,
// yet the PyTorch version cost 17% of a full-batch training step (66% of the
// quarter-batch step actually used): at this arithmetic intensity the elementwise
// temporaries dominate completely. Fused, 197 ms -> 1.9 ms and 0.203 -> 0.002 GB.
//
// PARAMETERIZATION. Unlike gaussian3d_extra_kernel.cu this kernel never sees a
// quaternion, an amplitude convention or a scale clamp. It takes
//
//     mu, Kinv = Sigma^-1 (sym 3x3), c = complex peak coefficient
//
// and returns gradients with respect to exactly those. Rebuilding
// Sigma = R diag(s^2) R^T and c = w * A from (log_scale, quaternion, w) is an
// O(N) expression left to PyTorch autograd, which is free at this scale and
// keeps every convention (peak vs integrated_mass, min/max scale clamping,
// quaternion normalization) in one place instead of duplicating it in CUDA.
//
// Symmetric 3x3 matrices are packed as 6 floats: [xx, xy, xz, yy, yz, zz].

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>

namespace {

constexpr int PT_THREADS = 64;     // points per block in the grad_rho forward
constexpr int RED_THREADS = 256;   // reduction width for the per-primitive passes

__device__ __forceinline__ void sym_load(const float* __restrict__ a, int n, float m[6]) {
#pragma unroll
  for (int i = 0; i < 6; ++i) m[i] = a[6 * n + i];
}

// y = M x for a packed symmetric M
__device__ __forceinline__ void sym_mv(const float m[6], const float x[3], float y[3]) {
  y[0] = m[0] * x[0] + m[1] * x[1] + m[2] * x[2];
  y[1] = m[1] * x[0] + m[3] * x[1] + m[4] * x[2];
  y[2] = m[2] * x[0] + m[4] * x[1] + m[5] * x[2];
}

// block reduction of `cnt` per-thread accumulators held in shared memory
__device__ __forceinline__ void block_reduce(float* sh, int cnt) {
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      for (int j = 0; j < cnt; ++j)
        sh[threadIdx.x * cnt + j] += sh[(threadIdx.x + stride) * cnt + j];
    __syncthreads();
  }
}

// ---------------------------------------------------------------- grad_rho ----
// grad rho(x_p) = sum_n c_n * (-K_n (x_p - mu_n)) exp(-0.5 (x_p-mu_n)^T K_n (x_p-mu_n))
//
// 2D grid: x over point tiles, y over primitive chunks, accumulating into the
// output with atomics. M is only a few thousand, so a point-per-thread grid alone
// would leave most of the GPU idle.
__global__ void grad_rho_forward_kernel(
    const float* __restrict__ pts, const float* __restrict__ mu,
    const float* __restrict__ kinv, const float* __restrict__ cre,
    const float* __restrict__ cim, int M, int N, int chunk,
    float* __restrict__ gre, float* __restrict__ gim) {
  const int p = blockIdx.x * PT_THREADS + threadIdx.x;
  const int n0 = blockIdx.y * chunk;
  const int n1 = min(n0 + chunk, N);
  if (p >= M) return;
  const float x[3] = {pts[3 * p], pts[3 * p + 1], pts[3 * p + 2]};
  float ar[3] = {0.f, 0.f, 0.f}, ai[3] = {0.f, 0.f, 0.f};

  for (int n = n0; n < n1; ++n) {
    const float d[3] = {x[0] - mu[3 * n], x[1] - mu[3 * n + 1], x[2] - mu[3 * n + 2]};
    float k[6]; sym_load(kinv, n, k);
    float z[3]; sym_mv(k, d, z);
    const float b = __expf(-0.5f * (d[0] * z[0] + d[1] * z[1] + d[2] * z[2]));
    const float wr = cre[n] * b, wi = cim[n] * b;
#pragma unroll
    for (int i = 0; i < 3; ++i) { ar[i] -= wr * z[i]; ai[i] -= wi * z[i]; }
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    atomicAdd(&gre[3 * p + i], ar[i]);
    atomicAdd(&gim[3 * p + i], ai[i]);
  }
}

// One block per primitive, threads stream over points. Recomputes the forward
// quantities rather than saving them -- gradient checkpointing for free.
__global__ void grad_rho_backward_kernel(
    const float* __restrict__ gr, const float* __restrict__ gi,
    const float* __restrict__ pts, const float* __restrict__ mu,
    const float* __restrict__ kinv, const float* __restrict__ cre,
    const float* __restrict__ cim, int M, int N,
    float* __restrict__ gmu, float* __restrict__ gkinv,
    float* __restrict__ gcre, float* __restrict__ gcim) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const float m[3] = {mu[3 * n], mu[3 * n + 1], mu[3 * n + 2]};
  float k[6]; sym_load(kinv, n, k);
  const float crn = cre[n], cin = cim[n];

  float a[11];                       // 3 mu, 6 kinv, 2 c
#pragma unroll
  for (int j = 0; j < 11; ++j) a[j] = 0.f;

  for (int p = threadIdx.x; p < M; p += blockDim.x) {
    const float d[3] = {pts[3 * p] - m[0], pts[3 * p + 1] - m[1], pts[3 * p + 2] - m[2]};
    float z[3]; sym_mv(k, d, z);
    const float b = __expf(-0.5f * (d[0] * z[0] + d[1] * z[1] + d[2] * z[2]));
    // upstream, split into the parts that pair with the real / imaginary weight
    const float al[3] = {gr[3 * p], gr[3 * p + 1], gr[3 * p + 2]};
    const float be[3] = {gi[3 * p], gi[3 * p + 1], gi[3 * p + 2]};
    float az = 0.f, bz = 0.f, tz = 0.f, t[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      t[i] = al[i] * crn + be[i] * cin;
      az += al[i] * z[i]; bz += be[i] * z[i]; tz += t[i] * z[i];
    }
    a[9] -= b * az;                  // d/d c_re  = -b (alpha . z)
    a[10] -= b * bz;                 // d/d c_im  = -b (beta  . z)
    // d/d mu_k = -b z_k (t.z) + b (K t)_k
    float kt[3]; sym_mv(k, t, kt);
#pragma unroll
    for (int i = 0; i < 3; ++i) a[i] += b * (kt[i] - z[i] * tz);
    // d/d K_ab = 0.5 b d_a d_b (t.z) - b t_a d_b, symmetrized
    const float h = 0.5f * b * tz;
    a[3] += h * d[0] * d[0] - b * t[0] * d[0];
    a[4] += 2.f * h * d[0] * d[1] - b * (t[0] * d[1] + t[1] * d[0]);
    a[5] += 2.f * h * d[0] * d[2] - b * (t[0] * d[2] + t[2] * d[0]);
    a[6] += h * d[1] * d[1] - b * t[1] * d[1];
    a[7] += 2.f * h * d[1] * d[2] - b * (t[1] * d[2] + t[2] * d[1]);
    a[8] += h * d[2] * d[2] - b * t[2] * d[2];
  }

  __shared__ float sh[RED_THREADS * 11];
#pragma unroll
  for (int j = 0; j < 11; ++j) sh[threadIdx.x * 11 + j] = a[j];
  block_reduce(sh, 11);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < 3; ++i) gmu[3 * n + i] = sh[i];
#pragma unroll
    for (int i = 0; i < 6; ++i) gkinv[6 * n + i] = sh[3 + i];
    gcre[n] = sh[9];
    gcim[n] = sh[10];
  }
}

}  // namespace

// ------------------------------------------------------------------ bindings --
std::vector<torch::Tensor> grad_rho_forward(
    torch::Tensor pts, torch::Tensor mu, torch::Tensor kinv,
    torch::Tensor cre, torch::Tensor cim, int64_t chunk) {
  const at::cuda::CUDAGuard guard(pts.device());
  const int M = pts.size(0), N = mu.size(0);
  auto opts = pts.options();
  auto gre = torch::zeros({M, 3}, opts), gim = torch::zeros({M, 3}, opts);
  const int c = std::max<int>(1, static_cast<int>(chunk));
  dim3 grid((M + PT_THREADS - 1) / PT_THREADS, (N + c - 1) / c);
  grad_rho_forward_kernel<<<grid, PT_THREADS>>>(
      pts.data_ptr<float>(), mu.data_ptr<float>(), kinv.data_ptr<float>(),
      cre.data_ptr<float>(), cim.data_ptr<float>(), M, N, c,
      gre.data_ptr<float>(), gim.data_ptr<float>());
  return {gre, gim};
}

std::vector<torch::Tensor> grad_rho_backward(
    torch::Tensor gr, torch::Tensor gi, torch::Tensor pts, torch::Tensor mu,
    torch::Tensor kinv, torch::Tensor cre, torch::Tensor cim) {
  const at::cuda::CUDAGuard guard(pts.device());
  const int M = pts.size(0), N = mu.size(0);
  auto opts = pts.options();
  auto gmu = torch::empty({N, 3}, opts), gkinv = torch::empty({N, 6}, opts);
  auto gcre = torch::empty({N}, opts), gcim = torch::empty({N}, opts);
  grad_rho_backward_kernel<<<N, RED_THREADS>>>(
      gr.data_ptr<float>(), gi.data_ptr<float>(), pts.data_ptr<float>(),
      mu.data_ptr<float>(), kinv.data_ptr<float>(), cre.data_ptr<float>(),
      cim.data_ptr<float>(), M, N, gmu.data_ptr<float>(), gkinv.data_ptr<float>(),
      gcre.data_ptr<float>(), gcim.data_ptr<float>());
  return {gmu, gkinv, gcre, gcim};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("grad_rho_forward", &grad_rho_forward, "analytic grad rho forward (CUDA)");
  m.def("grad_rho_backward", &grad_rho_backward, "analytic grad rho backward (CUDA)");
}
