// Tiled + binned analytical Gaussian Fourier transform (Stage 3 acceleration).
//
// WHY A SECOND FT KERNEL. gaussian_ft3d_kernel.cu evaluates one k-sample per
// block and streams every primitive from L2 for every sample. It reaches ~82
// Gpair/s on an RTX 6000 Ada, which works out to ~138 SM-cycles per warp-primitive
// for ~15 FMA of actual math: the kernel is L2-bandwidth-starved, not compute
// bound. Its 48 bytes of per-(sample, primitive) traffic is re-read M times.
//
// Two structural changes, in the order that matters:
//
//   1. TILING (the large win). One thread per k-sample, and the block cooperatively
//      hoists a tile of primitives into shared memory, so each primitive's record
//      crosses L2 once per *block* instead of once per sample -- 256x less traffic.
//      The record is padded to 3 x float4 so the inner loop issues 3 LDS.128
//      instead of 11 LDS.32; at this arithmetic intensity the shared-memory
//      instruction count is otherwise comparable to the FMA count.
//      (Parameter hoisting + warp-coherent access, cf. Local-GS / FlashGS.)
//
//   2. BINNING (the small win). In k-space a Gaussian's envelope is
//      exp(-1/2 k^T Sigma k): an origin-centred ellipsoid with semi-axes tau/sigma.
//      Unlike image-space splatting *every* footprint contains the origin, so the
//      structure is radial, not translational -- and it collapses to two sorts:
//
//        sort samples by |k| ascending, primitives by sigma_min ascending
//
//      Then "keep iff |k| * sigma_min <= tau" makes each block's primitive set a
//      contiguous PREFIX [0, cnt_b), and each primitive's sample set a contiguous
//      PREFIX [0, cutoff_n). No CSR lists, no compaction, no atomics -- just two
//      counts, both computed with a searchsorted on the host side. The exact
//      per-sample ellipsoid test then runs inside the loop, where a radius-sorted
//      warp culls coherently.
//
// PARAMETERIZATION. Like gaussian_reg3d_kernel.cu, and unlike gaussian_ft3d, this
// kernel never sees a quaternion, an amplitude convention or a scale clamp. It
// takes mu (pre-multiplied by omega_scale), Sigma (pre-multiplied by
// omega_scale^2) and the complex coefficient c = w * amp, and returns gradients
// with respect to exactly those. Rebuilding them from (log_scale, quaternion, w)
// is an O(N) PyTorch expression -- free at this scale, and it keeps every
// convention in StaticGaussian3D instead of duplicated in CUDA.
//
// Packed primitive record, 12 floats = 3 float4 (v2 is loaded only if the
// primitive survives the cull, so the decay terms come first):
//
//     v0 = (Sxx, Syy, Szz, Sxy)
//     v1 = (Sxz, Syz, c_re, c_im)
//     v2 = (mu_x, mu_y, mu_z, --)
//
// with 1/2 k^T Sigma k = 1/2(Sxx kx^2 + Syy ky^2 + Szz kz^2) + Sxy kxky + Sxz kxkz
//                        + Syz kykz, i.e. the factor 2 on the off-diagonals is
// already folded in. The returned gradient is the plain partial with respect to
// each packed slot; pack_sym3 reads Sigma[0,1] (not [1,0]), so the chain through
// Sigma = R diag(s^2) R^T is consistent without a further factor.

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>

namespace {

constexpr int FWD_BLOCK = 256;   // k-samples per block (one per thread)
constexpr int FWD_TILE = 512;    // primitives per shared-memory tile (24 KB)
// Thread per primitive (see the backward header): BWD_BLOCK *is* the sample-tile
// reuse factor, and it is also how many primitives one block owns.
constexpr int BWD_BLOCK = 256;
constexpr int BWD_TILE = 512;    // k-samples per shared-memory tile (24 KB)
constexpr int BWD_TARGET_BLOCKS = 2048;  // enough to fill 142 SMs several waves deep
constexpr int GRAD_SLOTS = 11;   // Sxx Syy Szz Sxy Sxz Syz c_re c_im mux muy muz

// ---------------------------------------------------------------- forward ----

__global__ void ktile_forward_kernel(
    const float4* __restrict__ prim,     // [3N] packed, sorted by sigma_min
    const float* __restrict__ traj,      // [M, 3] sorted by |k| ascending
    const int* __restrict__ blk_cnt,     // [gridDim.x] primitive prefix length
    int M,
    float half_tau2,
    float* __restrict__ out_r,
    float* __restrict__ out_i) {
  __shared__ float4 sh[FWD_TILE * 3];
  const int tid = threadIdx.x;
  const int m = blockIdx.x * FWD_BLOCK + tid;
  const int cnt = blk_cnt[blockIdx.x];

  float kx = 0.0f, ky = 0.0f, kz = 0.0f;
  if (m < M) {
    kx = traj[m * 3 + 0];
    ky = traj[m * 3 + 1];
    kz = traj[m * 3 + 2];
  }
  // the six products are per-sample, so they leave the inner loop entirely
  const float kxx = kx * kx, kyy = ky * ky, kzz = kz * kz;
  const float kxy = kx * ky, kxz = kx * kz, kyz = ky * kz;
  float ar = 0.0f, ai = 0.0f;

  for (int base = 0; base < cnt; base += FWD_TILE) {
    const int tl = min(FWD_TILE, cnt - base);
    __syncthreads();
    for (int i = tid; i < tl * 3; i += FWD_BLOCK) sh[i] = prim[base * 3 + i];
    __syncthreads();
    for (int j = 0; j < tl; ++j) {
      const float4 a = sh[j * 3 + 0];
      const float4 b = sh[j * 3 + 1];
      const float decay = 0.5f * (a.x * kxx + a.y * kyy + a.z * kzz) +
                          a.w * kxy + b.x * kxz + b.y * kyz;
      if (decay > half_tau2) continue;          // warp-coherent: samples are |k|-sorted
      const float4 c = sh[j * 3 + 2];
      const float mag = __expf(-decay);
      float sn, cs;
      __sincosf(c.x * kx + c.y * ky + c.z * kz, &sn, &cs);
      // exp(-i phase) * (c_re + i c_im)
      ar += mag * (cs * b.z + sn * b.w);
      ai += mag * (cs * b.w - sn * b.z);
    }
  }
  if (m < M) {
    out_r[m] = ar;
    out_i[m] = ai;
  }
}

// --------------------------------------------------------------- backward ----
//
// THREAD PER PRIMITIVE, not warp per primitive. The first version gave each warp a
// primitive and strided its 32 lanes over the shared sample tile, which meant the
// lanes read 32 *different* shared addresses per step -- a full 512-byte LDS.128 --
// and the tile was reused by only BWD_WARPS primitives. The forward is fast for the
// mirror-image reason: its lanes all read the *same* primitive, so every shared read
// is a broadcast, and the tile serves 256 outputs.
//
// So give the backward the same shape. Thread t owns primitive t, keeps its 11
// gradient slots in registers, and the whole block walks the shared sample tile in
// lockstep -- every read broadcast, the tile reused by BWD_BLOCK primitives, and no
// warp reduction or atomic contention because each thread owns its output outright.
//
// That leaves only ceil(N / BWD_BLOCK) blocks (32 at N=8000), far too few for 142
// SMs, so the sample range is split into `parts` chunks along gridDim.y. Each block
// writes its partial gradients to its own slice of a [parts, N, 12] buffer, which a
// trivial second kernel sums -- deterministic, unlike atomics, and the buffer is
// only parts*N*48 bytes.
//
// With mag = exp(-decay), phase = k.mu, and upstream (gr, gi):
//     P = gr*c_re + gi*c_im,   Q = gr*c_im - gi*c_re
//     d/d c_re  = mag * (gr*cos - gi*sin)
//     d/d c_im  = mag * (gr*sin + gi*cos)
//     d/d mu_j  = mag * (Q*cos - P*sin) * k_j
//     d/d S_ab  = -mag * (P*cos + Q*sin) * (1/2 k_a^2 or k_a k_b)

__global__ void ktile_backward_kernel(
    const float4* __restrict__ prim,     // [3N] packed, sorted by sigma_min
    const float4* __restrict__ tg,       // [M] (kx, ky, kz, grad_r), |k| ascending
    const float* __restrict__ grad_i,    // [M]
    const int* __restrict__ cutoff,      // [N] exclusive sample prefix length
    int M,
    int N,
    int part_len,
    float half_tau2,
    float* __restrict__ partial) {       // [parts, N, 12]
  // The six products of k depend only on the SAMPLE, yet the inner loop needs them
  // for every primitive. Computing them in the cooperative load evaluates them once
  // per sample per block instead of once per (sample, primitive) -- 256x fewer -- and
  // costs shared memory, not global traffic, since k is read from global either way.
  //   s0 = (kx, ky, kz, grad_r)   s1 = (kxx, kyy, kzz, grad_i)   s2 = (kxy, kxz, kyz, -)
  __shared__ float4 s0[BWD_TILE], s1[BWD_TILE], s2[BWD_TILE];

  const int n = blockIdx.x * BWD_BLOCK + threadIdx.x;
  const bool live = n < N;
  const int lo = blockIdx.y * part_len;
  const int hi = min(lo + part_len, M);

  float4 a = make_float4(0, 0, 0, 0), b = a, c = a;
  int my_hi = 0;
  if (live) {
    a = prim[n * 3 + 0];
    b = prim[n * 3 + 1];
    c = prim[n * 3 + 2];
    my_hi = min(hi, cutoff[n]);          // this primitive's prefix, clipped to the part
  }

  float acc[GRAD_SLOTS];
#pragma unroll
  for (int i = 0; i < GRAD_SLOTS; ++i) acc[i] = 0.0f;

  for (int base = lo; base < hi; base += BWD_TILE) {
    const int tl = min(BWD_TILE, hi - base);
    __syncthreads();
    for (int i = threadIdx.x; i < tl; i += BWD_BLOCK) {
      const float4 t = tg[base + i];     // one coalesced LDG.128
      s0[i] = t;
      s1[i] = make_float4(t.x * t.x, t.y * t.y, t.z * t.z, grad_i[base + i]);
      s2[i] = make_float4(t.x * t.y, t.x * t.z, t.y * t.z, 0.0f);
    }
    __syncthreads();
    if (!live) continue;
    const int lim = min(tl, my_hi - base);
#pragma unroll 2
    for (int j = 0; j < lim; ++j) {      // block-uniform j: every shared read broadcasts
      const float4 q = s1[j], r = s2[j];
      const float decay = 0.5f * (a.x * q.x + a.y * q.y + a.z * q.z) +
                          a.w * r.x + b.x * r.y + b.y * r.z;
      if (decay > half_tau2) continue;   // s0 is not even read for a culled primitive
      const float4 t = s0[j];
      const float mag = __expf(-decay);
      float sn, cs;
      __sincosf(c.x * t.x + c.y * t.y + c.z * t.z, &sn, &cs);
      const float gr = t.w, gi = q.w;
      const float P = gr * b.z + gi * b.w;
      const float Q = gr * b.w - gi * b.z;
      const float dmag = -mag * (P * cs + Q * sn);   // dL/ddecay
      const float dph = mag * (Q * cs - P * sn);     // dL/dphase
      const float h = 0.5f * dmag;
      acc[0] += h * q.x;
      acc[1] += h * q.y;
      acc[2] += h * q.z;
      acc[3] += dmag * r.x;
      acc[4] += dmag * r.y;
      acc[5] += dmag * r.z;
      acc[6] += mag * (gr * cs - gi * sn);
      acc[7] += mag * (gr * sn + gi * cs);
      acc[8] += dph * t.x;
      acc[9] += dph * t.y;
      acc[10] += dph * t.z;
    }
  }

  if (live) {
    float* out = partial + (static_cast<size_t>(blockIdx.y) * N + n) * 12;
#pragma unroll
    for (int i = 0; i < GRAD_SLOTS; ++i) out[i] = acc[i];
    out[11] = 0.0f;
  }
}

// Sum the per-part partials. N*12 threads, `parts` terms each -- negligible, and
// deterministic in a way an atomicAdd across parts would not be.
__global__ void ktile_reduce_parts_kernel(const float* __restrict__ partial, int N,
                                          int parts, float* __restrict__ g_prim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * 12) return;
  float s = 0.0f;
  for (int p = 0; p < parts; ++p) s += partial[static_cast<size_t>(p) * N * 12 + idx];
  g_prim[idx] = s;
}

}  // namespace

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous(), #x " must be contiguous CUDA")

std::vector<torch::Tensor> ktile_forward(torch::Tensor prim, torch::Tensor traj,
                                         torch::Tensor blk_cnt, double half_tau2) {
  CHECK_CUDA(prim);
  CHECK_CUDA(traj);
  CHECK_CUDA(blk_cnt);
  TORCH_CHECK(prim.dim() == 2 && prim.size(1) == 12, "prim must be [N, 12]");
  TORCH_CHECK(traj.dim() == 2 && traj.size(1) == 3, "traj must be [M, 3]");
  const at::cuda::CUDAGuard guard(traj.device());
  const int M = static_cast<int>(traj.size(0));
  const int blocks = (M + FWD_BLOCK - 1) / FWD_BLOCK;
  TORCH_CHECK(blk_cnt.numel() == blocks, "blk_cnt must have one entry per block");
  auto out_r = torch::empty({M}, traj.options());
  auto out_i = torch::empty({M}, traj.options());
  ktile_forward_kernel<<<blocks, FWD_BLOCK>>>(
      reinterpret_cast<const float4*>(prim.data_ptr<float>()), traj.data_ptr<float>(),
      blk_cnt.data_ptr<int>(), M, static_cast<float>(half_tau2),
      out_r.data_ptr<float>(), out_i.data_ptr<float>());
  return {out_r, out_i};
}

torch::Tensor ktile_backward(torch::Tensor prim, torch::Tensor tg, torch::Tensor grad_i,
                             torch::Tensor cutoff, double half_tau2) {
  CHECK_CUDA(prim);
  CHECK_CUDA(tg);
  CHECK_CUDA(grad_i);
  CHECK_CUDA(cutoff);
  TORCH_CHECK(tg.dim() == 2 && tg.size(1) == 4, "tg must be [M, 4] = (k, grad_r)");
  const at::cuda::CUDAGuard guard(tg.device());
  const int N = static_cast<int>(prim.size(0));
  const int M = static_cast<int>(tg.size(0));
  TORCH_CHECK(cutoff.numel() == N, "cutoff must have one entry per primitive");

  const int nblk = (N + BWD_BLOCK - 1) / BWD_BLOCK;
  // Split the sample range so the grid actually fills the device: thread-per-
  // primitive alone gives only ceil(N/256) blocks (32 at N=8000). Each part must
  // still be worth a launch, hence the BWD_TILE floor.
  int parts = max(1, BWD_TARGET_BLOCKS / max(nblk, 1));
  parts = min(parts, max(1, (M + BWD_TILE - 1) / BWD_TILE));
  const int part_len = (M + parts - 1) / parts;
  parts = (M + part_len - 1) / max(part_len, 1);

  auto partial = torch::empty({parts, N, 12}, prim.options());
  ktile_backward_kernel<<<dim3(nblk, parts), BWD_BLOCK>>>(
      reinterpret_cast<const float4*>(prim.data_ptr<float>()),
      reinterpret_cast<const float4*>(tg.data_ptr<float>()),
      grad_i.data_ptr<float>(), cutoff.data_ptr<int>(), M, N, part_len,
      static_cast<float>(half_tau2), partial.data_ptr<float>());
  if (parts == 1) return partial.view({N, 12});

  auto g_prim = torch::empty({N, 12}, prim.options());
  const int total = N * 12;
  ktile_reduce_parts_kernel<<<(total + 255) / 256, 256>>>(
      partial.data_ptr<float>(), N, parts, g_prim.data_ptr<float>());
  return g_prim;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ktile_forward", &ktile_forward, "tiled/binned Gaussian FT forward (CUDA)");
  m.def("ktile_backward", &ktile_backward, "tiled/binned Gaussian FT backward (CUDA)");
}
