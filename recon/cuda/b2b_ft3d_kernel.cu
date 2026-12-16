












































#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>

namespace {

constexpr int FWD_BLOCK = 256;
constexpr int BWD_BLOCK = 256;
constexpr int BWD_TARGET_BLOCKS = 2048;

constexpr int GEOM_SLOTS = 10;
constexpr int PRIM_FLOATS = 12;



template <int CMAX> struct Tile { static constexpr int FWD = 128, BWD = 128; };
template <> struct Tile<4>  { static constexpr int FWD = 256, BWD = 256; };
template <> struct Tile<8>  { static constexpr int FWD = 256, BWD = 192; };
template <> struct Tile<16> { static constexpr int FWD = 128, BWD = 128; };
template <> struct Tile<32> { static constexpr int FWD = 64,  BWD = 64;  };



template <int CMAX>
__global__ void b2b_forward_kernel(
    const float4* __restrict__ prim,     
    const float* __restrict__ wr,        
    const float* __restrict__ wi,        
    const float* __restrict__ traj,      
    int N, int M, int C,
    float* __restrict__ out_r,           
    float* __restrict__ out_i) {
  constexpr int TILE = Tile<CMAX>::FWD;
  __shared__ float4 shg[TILE * 3];
  __shared__ float shwr[TILE * CMAX];
  __shared__ float shwi[TILE * CMAX];

  const int tid = threadIdx.x;
  const int m = blockIdx.x * FWD_BLOCK + tid;

  float kx = 0.0f, ky = 0.0f, kz = 0.0f;
  if (m < M) {
    kx = traj[m * 3 + 0];
    ky = traj[m * 3 + 1];
    kz = traj[m * 3 + 2];
  }
  const float kxx = kx * kx, kyy = ky * ky, kzz = kz * kz;
  const float kxy = kx * ky, kxz = kx * kz, kyz = ky * kz;

  float ar[CMAX], ai[CMAX];
#pragma unroll
  for (int c = 0; c < CMAX; ++c) { ar[c] = 0.0f; ai[c] = 0.0f; }

  for (int base = 0; base < N; base += TILE) {
    const int tl = min(TILE, N - base);
    __syncthreads();
    for (int i = tid; i < tl * 3; i += FWD_BLOCK) shg[i] = prim[base * 3 + i];
    for (int i = tid; i < tl * C; i += FWD_BLOCK) {
      const int j = i / C, c = i - j * C;
      shwr[j * CMAX + c] = wr[(base + j) * C + c];
      shwi[j * CMAX + c] = wi[(base + j) * C + c];
    }
    __syncthreads();
    for (int j = 0; j < tl; ++j) {
      const float4 a = shg[j * 3 + 0];
      const float4 b = shg[j * 3 + 1];
      const float decay = 0.5f * (a.x * kxx + a.y * kyy + a.z * kzz) +
                          a.w * kxy + b.x * kxz + b.y * kyz;
      const float4 e = shg[j * 3 + 2];
      const float mag = e.y * __expf(-decay);          
      float sn, cs;
      __sincosf(b.z * kx + b.w * ky + e.x * kz, &sn, &cs);
      
      const float br = mag * cs, bi = -mag * sn;
      const float* pr = shwr + j * CMAX;
      const float* pi = shwi + j * CMAX;
#pragma unroll
      for (int c = 0; c < CMAX; ++c) {
        if (c < C) {
          ar[c] += br * pr[c] - bi * pi[c];
          ai[c] += br * pi[c] + bi * pr[c];
        }
      }
    }
  }
  if (m < M) {
#pragma unroll
    for (int c = 0; c < CMAX; ++c) {
      if (c < C) {
        out_r[static_cast<size_t>(c) * M + m] = ar[c];
        out_i[static_cast<size_t>(c) * M + m] = ai[c];
      }
    }
  }
}
















template <int CMAX>
__global__ void b2b_backward_kernel(
    const float4* __restrict__ prim,     
    const float* __restrict__ wr,        
    const float* __restrict__ wi,        
    const float* __restrict__ traj,      
    const float* __restrict__ gout_r,    
    const float* __restrict__ gout_i,    
    int N, int M, int C, int part_len,
    float* __restrict__ partial) {       
  constexpr int TILE = Tile<CMAX>::BWD;
  __shared__ float4 s0[TILE], s1[TILE], s2[TILE];   
  __shared__ float sgr[TILE * CMAX];
  __shared__ float sgi[TILE * CMAX];

  const int n = blockIdx.x * BWD_BLOCK + threadIdx.x;
  const bool live = n < N;
  const int lo = blockIdx.y * part_len;
  const int hi = min(lo + part_len, M);
  const int slots = GEOM_SLOTS + 2 * CMAX;

  float4 a = make_float4(0, 0, 0, 0), b = a, e = a;
  float mwr[CMAX], mwi[CMAX];
#pragma unroll
  for (int c = 0; c < CMAX; ++c) { mwr[c] = 0.0f; mwi[c] = 0.0f; }
  if (live) {
    a = prim[n * 3 + 0];
    b = prim[n * 3 + 1];
    e = prim[n * 3 + 2];
#pragma unroll
    for (int c = 0; c < CMAX; ++c) {
      if (c < C) { mwr[c] = wr[n * C + c]; mwi[c] = wi[n * C + c]; }
    }
  }

  float acc[GEOM_SLOTS];
#pragma unroll
  for (int i = 0; i < GEOM_SLOTS; ++i) acc[i] = 0.0f;
  float gwr[CMAX], gwi[CMAX];
#pragma unroll
  for (int c = 0; c < CMAX; ++c) { gwr[c] = 0.0f; gwi[c] = 0.0f; }

  for (int base = lo; base < hi; base += TILE) {
    const int tl = min(TILE, hi - base);
    __syncthreads();
    for (int i = threadIdx.x; i < tl; i += BWD_BLOCK) {
      const float kx = traj[(base + i) * 3 + 0];
      const float ky = traj[(base + i) * 3 + 1];
      const float kz = traj[(base + i) * 3 + 2];
      s0[i] = make_float4(kx, ky, kz, 0.0f);
      s1[i] = make_float4(kx * kx, ky * ky, kz * kz, 0.0f);
      s2[i] = make_float4(kx * ky, kx * kz, ky * kz, 0.0f);
    }
    for (int i = threadIdx.x; i < tl * C; i += BWD_BLOCK) {
      const int j = i / C, c = i - j * C;
      sgr[j * CMAX + c] = gout_r[static_cast<size_t>(c) * M + base + j];
      sgi[j * CMAX + c] = gout_i[static_cast<size_t>(c) * M + base + j];
    }
    __syncthreads();
    if (!live) continue;
    for (int j = 0; j < tl; ++j) {
      const float4 q = s1[j], r = s2[j];
      const float decay = 0.5f * (a.x * q.x + a.y * q.y + a.z * q.z) +
                          a.w * r.x + b.x * r.y + b.y * r.z;
      const float4 t = s0[j];
      const float ex = __expf(-decay);
      const float mag = e.y * ex;
      float sn, cs;
      __sincosf(b.z * t.x + b.w * t.y + e.x * t.z, &sn, &cs);
      const float br = mag * cs, bi = -mag * sn;
      const float* pr = sgr + j * CMAX;
      const float* pi = sgi + j * CMAX;
      float P = 0.0f, Q = 0.0f;
#pragma unroll
      for (int c = 0; c < CMAX; ++c) {
        if (c < C) {
          const float gr = pr[c], gi = pi[c];
          P += gr * mwr[c] + gi * mwi[c];
          Q += gi * mwr[c] - gr * mwi[c];
          gwr[c] += gr * br + gi * bi;
          gwi[c] += -gr * bi + gi * br;
        }
      }
      const float u = P * cs - Q * sn;          
      const float ddecay = -u * mag;
      const float dph = -(P * sn + Q * cs) * mag;
      const float h = 0.5f * ddecay;
      acc[0] += h * q.x;
      acc[1] += h * q.y;
      acc[2] += h * q.z;
      acc[3] += ddecay * r.x;
      acc[4] += ddecay * r.y;
      acc[5] += ddecay * r.z;
      acc[6] += dph * t.x;
      acc[7] += dph * t.y;
      acc[8] += dph * t.z;
      acc[9] += u * ex;                          
    }
  }

  if (live) {
    float* out = partial + (static_cast<size_t>(blockIdx.y) * N + n) * slots;
#pragma unroll
    for (int i = 0; i < GEOM_SLOTS; ++i) out[i] = acc[i];
#pragma unroll
    for (int c = 0; c < CMAX; ++c) {
      out[GEOM_SLOTS + c] = gwr[c];
      out[GEOM_SLOTS + CMAX + c] = gwi[c];
    }
  }
}

template <int CMAX>
__global__ void b2b_reduce_kernel(const float* __restrict__ partial, int N, int C,
                                  int parts, float* __restrict__ g_prim,
                                  float* __restrict__ g_wr, float* __restrict__ g_wi) {
  const int slots = GEOM_SLOTS + 2 * CMAX;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * slots) return;
  const int n = idx / slots, s = idx - n * slots;
  float v = 0.0f;
  for (int p = 0; p < parts; ++p) v += partial[(static_cast<size_t>(p) * N + n) * slots + s];
  if (s < GEOM_SLOTS) {
    g_prim[n * PRIM_FLOATS + s] = v;
    if (s == 0) {
      g_prim[n * PRIM_FLOATS + GEOM_SLOTS] = 0.0f;
      g_prim[n * PRIM_FLOATS + GEOM_SLOTS + 1] = 0.0f;
    }
  } else if (s < GEOM_SLOTS + CMAX) {
    const int c = s - GEOM_SLOTS;
    if (c < C) g_wr[n * C + c] = v;
  } else {
    const int c = s - GEOM_SLOTS - CMAX;
    if (c < C) g_wi[n * C + c] = v;
  }
}

}  

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous(), #x " must be contiguous CUDA")

#define DISPATCH_CMAX(C, NAME, ...)                                            \
  do {                                                                         \
    if ((C) <= 4)       { constexpr int NAME = 4;  __VA_ARGS__; }               \
    else if ((C) <= 8)  { constexpr int NAME = 8;  __VA_ARGS__; }               \
    else if ((C) <= 16) { constexpr int NAME = 16; __VA_ARGS__; }               \
    else if ((C) <= 32) { constexpr int NAME = 32; __VA_ARGS__; }               \
    else TORCH_CHECK(false, "b2b kernel supports at most 32 coils, got ", (C)); \
  } while (0)

std::vector<torch::Tensor> b2b_forward(torch::Tensor prim, torch::Tensor wr,
                                       torch::Tensor wi, torch::Tensor traj) {
  CHECK_CUDA(prim); CHECK_CUDA(wr); CHECK_CUDA(wi); CHECK_CUDA(traj);
  TORCH_CHECK(prim.dim() == 2 && prim.size(1) == PRIM_FLOATS, "prim must be [N, 12]");
  TORCH_CHECK(traj.dim() == 2 && traj.size(1) == 3, "traj must be [M, 3]");
  TORCH_CHECK(wr.dim() == 2 && wr.sizes() == wi.sizes(), "wr/wi must be [N, C]");
  TORCH_CHECK(wr.size(0) == prim.size(0), "wr must have one row per primitive");
  const at::cuda::CUDAGuard guard(traj.device());
  const int N = static_cast<int>(prim.size(0));
  const int M = static_cast<int>(traj.size(0));
  const int C = static_cast<int>(wr.size(1));
  auto out_r = torch::empty({C, M}, traj.options());
  auto out_i = torch::empty({C, M}, traj.options());
  const int blocks = (M + FWD_BLOCK - 1) / FWD_BLOCK;
  DISPATCH_CMAX(C, CM, {
    b2b_forward_kernel<CM><<<blocks, FWD_BLOCK>>>(
        reinterpret_cast<const float4*>(prim.data_ptr<float>()),
        wr.data_ptr<float>(), wi.data_ptr<float>(), traj.data_ptr<float>(),
        N, M, C, out_r.data_ptr<float>(), out_i.data_ptr<float>());
  });
  return {out_r, out_i};
}

std::vector<torch::Tensor> b2b_backward(torch::Tensor prim, torch::Tensor wr,
                                        torch::Tensor wi, torch::Tensor traj,
                                        torch::Tensor gout_r, torch::Tensor gout_i) {
  CHECK_CUDA(prim); CHECK_CUDA(wr); CHECK_CUDA(wi);
  CHECK_CUDA(traj); CHECK_CUDA(gout_r); CHECK_CUDA(gout_i);
  const at::cuda::CUDAGuard guard(traj.device());
  const int N = static_cast<int>(prim.size(0));
  const int M = static_cast<int>(traj.size(0));
  const int C = static_cast<int>(wr.size(1));
  auto g_prim = torch::zeros({N, PRIM_FLOATS}, prim.options());
  auto g_wr = torch::zeros_like(wr);
  auto g_wi = torch::zeros_like(wi);
  const int nblk = (N + BWD_BLOCK - 1) / BWD_BLOCK;
  DISPATCH_CMAX(C, CM, {
    constexpr int TILE = Tile<CM>::BWD;
    int parts = max(1, BWD_TARGET_BLOCKS / max(nblk, 1));
    parts = min(parts, max(1, (M + TILE - 1) / TILE));
    const int part_len = (M + parts - 1) / parts;
    parts = (M + part_len - 1) / max(part_len, 1);
    const int slots = GEOM_SLOTS + 2 * CM;
    auto partial = torch::empty({parts, N, slots}, prim.options());
    b2b_backward_kernel<CM><<<dim3(nblk, parts), BWD_BLOCK>>>(
        reinterpret_cast<const float4*>(prim.data_ptr<float>()),
        wr.data_ptr<float>(), wi.data_ptr<float>(), traj.data_ptr<float>(),
        gout_r.data_ptr<float>(), gout_i.data_ptr<float>(),
        N, M, C, part_len, partial.data_ptr<float>());
    const int total = N * slots;
    b2b_reduce_kernel<CM><<<(total + 255) / 256, 256>>>(
        partial.data_ptr<float>(), N, C, parts, g_prim.data_ptr<float>(),
        g_wr.data_ptr<float>(), g_wi.data_ptr<float>());
  });
  return {g_prim, g_wr, g_wi};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("b2b_forward", &b2b_forward, "fused multi-coil Gaussian FT forward (CUDA)");
  m.def("b2b_backward", &b2b_backward, "fused multi-coil Gaussian FT backward (CUDA)");
}
