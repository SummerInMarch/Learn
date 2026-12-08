// Inference-only GQA decode: coalesced warp loads and stable split-KV merge.
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <tuple>

namespace {
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;

template<bool MAXIMUM>
__device__ float warp_reduce(float x) {
    for (int offset = 16; offset; offset /= 2) {
        float y = __shfl_down_sync(0xffffffff, x, offset);
        x = MAXIMUM ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool MAXIMUM>
__device__ float block_reduce(float x, float* scratch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_reduce<MAXIMUM>(x);
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    x = threadIdx.x < WARPS ? scratch[threadIdx.x] : (MAXIMUM ? -INFINITY : 0.f);
    if (warp == 0) x = warp_reduce<MAXIMUM>(x);
    if (threadIdx.x == 0) scratch[0] = x;
    __syncthreads();
    float result = scratch[0];
    __syncthreads();  // All consumers finish before the next reduction reuses scratch.
    return result;
}

template<typename scalar_t, int D>
__global__ void attention_partial(
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v, scalar_t* __restrict__ output,
    float* __restrict__ partial, int hq, int hkv, int length,
    int chunk, int splits, float scale, int64_t qb, int64_t qh,
    int64_t kb, int64_t kh, int64_t kt, int64_t vb, int64_t vh, int64_t vt) {
    int row = blockIdx.x, head = row % hq, batch = row / hq;
    int kvhead = head / (hq / hkv), lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int start = blockIdx.y * chunk, count = min(chunk, length - start);
    extern __shared__ float shared[];
    float* logits = shared;
    float* sums = logits + chunk;
    float* scratch = sums + WARPS * D;
    const scalar_t* qr = q + batch * qb + head * qh;
    const scalar_t* kr = k + batch * kb + kvhead * kh;
    const scalar_t* vr = v + batch * vb + kvhead * vh;
    float query[D / 32];
    #pragma unroll
    for (int j = 0; j < D / 32; ++j) query[j] = float(qr[lane + 32 * j]);

    // A warp owns a KV token; lanes read adjacent head dimensions.
    for (int t = warp; t < count; t += WARPS) {
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < D / 32; ++j)
            dot = fmaf(query[j], float(kr[int64_t(start + t) * kt + lane + 32 * j]), dot);
        dot = warp_reduce<false>(dot);
        if (lane == 0) logits[t] = dot * scale;
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int t = threadIdx.x; t < count; t += THREADS) maximum = fmaxf(maximum, logits[t]);
    maximum = block_reduce<true>(maximum, scratch);
    float denominator = 0.f;
    for (int t = threadIdx.x; t < count; t += THREADS) {
        float p = expf(logits[t] - maximum);
        logits[t] = p;
        denominator += p;
    }
    denominator = block_reduce<false>(denominator, scratch);
    float accum[D / 32] = {};
    for (int t = warp; t < count; t += WARPS) {
        float weight = logits[t];
        #pragma unroll
        for (int j = 0; j < D / 32; ++j)
            accum[j] = fmaf(weight, float(vr[int64_t(start + t) * vt + lane + 32 * j]), accum[j]);
    }
    #pragma unroll
    for (int j = 0; j < D / 32; ++j) sums[warp * D + lane + 32 * j] = accum[j];
    __syncthreads();
    int64_t index = (int64_t(row) * splits + blockIdx.y) * (D + 2);
    for (int d = threadIdx.x; d < D; d += THREADS) {
        float value = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) value += sums[w * D + d];
        if (splits == 1) output[int64_t(row) * D + d] = scalar_t(value / denominator);
        else partial[index + d] = value;
    }
    if (splits > 1 && threadIdx.x == 0) {
        partial[index + D] = maximum;
        partial[index + D + 1] = denominator;
    }
}

template<typename scalar_t, int D>
__global__ void attention_merge(const float* __restrict__ partial,
                                scalar_t* __restrict__ output, int splits) {
    int row = blockIdx.x, d = threadIdx.x;
    const float* pr = partial + int64_t(row) * splits * (D + 2);
    float maximum = -INFINITY;
    for (int s = 0; s < splits; ++s) maximum = fmaxf(maximum, pr[s * (D + 2) + D]);
    float denominator = 0.f, value = 0.f;
    for (int s = 0; s < splits; ++s) {
        float factor = expf(pr[s * (D + 2) + D] - maximum);
        denominator += factor * pr[s * (D + 2) + D + 1];
        value += factor * pr[s * (D + 2) + d];
    }
    output[int64_t(row) * D + d] = scalar_t(value / denominator);
}

// Independently implemented after studying FlashInfer's vec_size/bdx mapping.
// Eight lanes form a token group; each lane reads 16-byte aligned vectors.
template<typename scalar_t, int N>
__device__ __forceinline__ void load_vector(const scalar_t* ptr, float (&values)[N]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
        if constexpr (sizeof(scalar_t) == 2) {
            #pragma unroll
            for (int j = 0; j < N; j += 8) {
                union { uint4 raw; __half2 pairs[4]; } pack;
                pack.raw = *reinterpret_cast<const uint4*>(ptr + j);
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    float2 pair = __half22float2(pack.pairs[z]);
                    values[j + 2*z] = pair.x;
                    values[j + 2*z + 1] = pair.y;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < N; j += 4) {
                float4 pack = *reinterpret_cast<const float4*>(ptr + j);
                values[j] = pack.x; values[j+1] = pack.y;
                values[j+2] = pack.z; values[j+3] = pack.w;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < N; ++j) values[j] = float(ptr[j]);
    }
}

template<typename scalar_t, int D>
__global__ void vector_partial(
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v, scalar_t* __restrict__ output,
    float* __restrict__ partial, const int64_t* valid_length, int hq, int hkv, int length, int chunk, int splits,
    float scale, int64_t qb, int64_t qh, int64_t kb, int64_t kh, int64_t kt,
    int64_t vb, int64_t vh, int64_t vt) {
    constexpr int GROUP = 8, TOKENS = 256 / GROUP, N = D / GROUP;
    int row = blockIdx.x, head = row % hq, batch = row / hq;
    int kvhead = head / (hq / hkv), group = threadIdx.x / GROUP, lane = threadIdx.x % GROUP;
    if (valid_length) length = int(*valid_length);
    int begin = blockIdx.y * chunk, end = min(begin + chunk, length);
    const scalar_t* qr = q + batch * qb + head * qh + lane * N;
    const scalar_t* kr = k + batch * kb + kvhead * kh + lane * N;
    const scalar_t* vr = v + batch * vb + kvhead * vh + lane * N;
    float query[N], accum[N] = {};
    load_vector<scalar_t, N>(qr, query);
    float maximum = -INFINITY, denominator = 0.f;
    for (int t = begin + group; t < end; t += TOKENS) {
        float keys[N], values[N];
        load_vector<scalar_t, N>(kr + int64_t(t) * kt, keys);
        load_vector<scalar_t, N>(vr + int64_t(t) * vt, values);
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < N; ++j) dot = fmaf(query[j], keys[j], dot);
        #pragma unroll
        for (int offset = GROUP/2; offset; offset /= 2)
            dot += __shfl_xor_sync(0xffu << ((threadIdx.x % 32) / GROUP * GROUP), dot, offset, GROUP);
        float score = dot * scale, next = fmaxf(maximum, score);
        float alpha = expf(maximum - next), beta = expf(score - next);
        denominator = denominator * alpha + beta;
        #pragma unroll
        for (int j = 0; j < N; ++j) accum[j] = fmaf(beta, values[j], alpha * accum[j]);
        maximum = next;
    }
    __shared__ float states[TOKENS][D + 2];
    __shared__ float weights[TOKENS];
    __shared__ float total_max, total_denom;
    #pragma unroll
    for (int j = 0; j < N; ++j) states[group][lane * N + j] = accum[j];
    if (lane == 0) {
        states[group][D] = maximum;
        states[group][D + 1] = denominator;
    }
    __syncthreads();
    // First warp merges the token groups' online-softmax states.
    if (threadIdx.x < TOKENS) {
        int g = threadIdx.x;
        float m = warp_reduce<true>(states[g][D]);
        m = __shfl_sync(0xffffffff, m, 0);
        float factor = states[g][D + 1] > 0.f ? expf(states[g][D] - m) : 0.f;
        weights[g] = factor;
        float sum = warp_reduce<false>(factor * states[g][D + 1]);
        if (g == 0) { total_max = m; total_denom = sum; }
    }
    __syncthreads();
    int64_t base = (int64_t(row) * splits + blockIdx.y) * (D + 2);
    for (int d = threadIdx.x; d < D; d += 256) {
        float sum = 0.f;
        #pragma unroll
        for (int g = 0; g < TOKENS; ++g) sum = fmaf(weights[g], states[g][d], sum);
        if (splits == 1) output[int64_t(row) * D + d] = scalar_t(sum / total_denom);
        else partial[base + d] = sum;
    }
    if (splits > 1 && threadIdx.x == 0) {
        partial[base + D] = total_max;
        partial[base + D + 1] = total_denom;
    }
}

template<typename scalar_t, int D>
void launch_vector(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                   at::Tensor& out, at::Tensor& partial, int chunk, float scale, cudaStream_t stream,
                   const int64_t* valid_length = nullptr) {
    int rows = q.size(0) * q.size(1), splits = (k.size(2) + chunk - 1) / chunk;
    vector_partial<scalar_t, D><<<dim3(rows, splits), 256, 0, stream>>>(
        q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
        splits > 1 ? partial.data_ptr<float>() : nullptr, valid_length, q.size(1), k.size(1), k.size(2), chunk, splits,
        scale, q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        attention_merge<scalar_t, D><<<rows, D, 0, stream>>>(partial.data_ptr<float>(), out.data_ptr<scalar_t>(), splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template<typename scalar_t, int D>
void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
            at::Tensor& out, at::Tensor& partial, int chunk, float scale, cudaStream_t stream) {
    int rows = q.size(0) * q.size(1), splits = (k.size(2) + chunk - 1) / chunk;
    size_t bytes = (chunk + WARPS * D + WARPS) * sizeof(float);
    attention_partial<scalar_t, D><<<dim3(rows, splits), THREADS, bytes, stream>>>(
        q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
        splits > 1 ? partial.data_ptr<float>() : nullptr, q.size(1), k.size(1), k.size(2),
        chunk, splits, scale, q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        attention_merge<scalar_t, D><<<rows, D, 0, stream>>>(partial.data_ptr<float>(), out.data_ptr<scalar_t>(), splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

at::Tensor decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                  int64_t chunk, double scale, bool vectorized = false, const int64_t* valid_length = nullptr) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q/K/V must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "Q/K/V device mismatch");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "expected [B,H,S,D] tensors");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kFloat, "only FP16/FP32 supported");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(), "dtype mismatch");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "inference only: detach inputs");
    TORCH_CHECK(q.size(0) >= 1 && q.size(0) <= 16 && q.size(1) >= 1 && q.size(1) <= 128, "unsupported batch/heads");
    TORCH_CHECK(q.size(2) == 1 && q.size(0) == k.size(0) && k.sizes() == v.sizes(), "incompatible Q/K/V shape");
    TORCH_CHECK(k.size(1) > 0 && q.size(1) % k.size(1) == 0, "Q heads must be divisible by KV heads");
    TORCH_CHECK(k.size(2) >= 1 && k.size(2) <= 8192, "KV length must be in [1,8192]");
    int dim = q.size(3);
    TORCH_CHECK((dim == 64 || dim == 128 || dim == 256) && k.size(3) == dim, "head dim must be 64/128/256");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1, "last dimension must have stride 1");
    TORCH_CHECK(chunk == 0 || chunk == 128 || chunk == 256 || chunk == 512 || chunk == 1024,
                "chunk must be 0 (single block), 128/256/512/1024");
    TORCH_CHECK(std::isfinite(scale) && scale > 0., "scale must be finite and positive");
    c10::cuda::CUDAGuard guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    chunk = chunk == 0 ? k.size(2) : std::min(chunk, k.size(2));
    int64_t splits = (k.size(2) + chunk - 1) / chunk;
    auto output = at::empty(q.sizes(), q.options());
    at::Tensor partial;
    if (splits > 1) partial = at::empty({q.size(0) * q.size(1), splits, dim + 2}, q.options().dtype(at::kFloat));
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(q.scalar_type(), "gqa_decode", [&] {
        if (vectorized) {
            if (dim == 64) launch_vector<scalar_t, 64>(q, k, v, output, partial, chunk, scale, stream, valid_length);
            else if (dim == 128) launch_vector<scalar_t, 128>(q, k, v, output, partial, chunk, scale, stream, valid_length);
            else launch_vector<scalar_t, 256>(q, k, v, output, partial, chunk, scale, stream, valid_length);
        }
        else if (dim == 64) launch<scalar_t, 64>(q, k, v, output, partial, chunk, scale, stream);
        else if (dim == 128) launch<scalar_t, 128>(q, k, v, output, partial, chunk, scale, stream);
        else launch<scalar_t, 256>(q, k, v, output, partial, chunk, scale, stream);
    });
    return output;
}

at::Tensor original_decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t chunk, double scale) {
    return decode(q, k, v, chunk, scale, false);
}
at::Tensor vector_decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t chunk, double scale) {
    return decode(q, k, v, chunk, scale, true);
}
at::Tensor cached_decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         const at::Tensor& length, int64_t chunk, double scale) {
    TORCH_CHECK(length.is_cuda() && length.device() == q.device() && length.scalar_type() == at::kLong
                && length.numel() == 1 && length.is_contiguous(), "length must be one CUDA int64 on Q's device");
    // Logical length is graph-owned metadata, maintained in [1, capacity] by the runner.
    return decode(q, k, v, chunk, scale, true, length.data_ptr<int64_t>());
}

// Preparatory row reduction, stable softmax and RMSNorm exercises.
template<typename scalar_t>
__global__ void row_exercise(const scalar_t* x, scalar_t* out, int width, int kind, float eps) {
    __shared__ float scratch[WARPS];
    int row = blockIdx.x;
    float local = kind == 1 ? -INFINITY : 0.f;
    for (int d = threadIdx.x; d < width; d += THREADS) {
        float value = float(x[int64_t(row) * width + d]);
        local = kind == 1 ? fmaxf(local, value) : local + (kind == 2 ? value * value : value);
    }
    float reduction = kind == 1 ? block_reduce<true>(local, scratch) : block_reduce<false>(local, scratch);
    if (kind == 0) {
        if (threadIdx.x == 0) out[row] = scalar_t(reduction);
        return;
    }
    float norm = 0.f;
    if (kind == 1) {
        for (int d = threadIdx.x; d < width; d += THREADS)
            norm += expf(float(x[int64_t(row) * width + d]) - reduction);
        norm = block_reduce<false>(norm, scratch);
    } else norm = rsqrtf(reduction / width + eps);
    for (int d = threadIdx.x; d < width; d += THREADS) {
        float value = float(x[int64_t(row) * width + d]);
        out[int64_t(row) * width + d] = scalar_t(kind == 1 ? expf(value - reduction) / norm : value * norm);
    }
}

at::Tensor exercise(const at::Tensor& x, int64_t kind, double eps) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "expected contiguous CUDA matrix");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat, "only FP16/FP32 supported");
    TORCH_CHECK(x.size(0) > 0 && x.size(0) <= 65535 && x.size(1) > 0 && x.size(1) <= 8192, "invalid exercise shape");
    TORCH_CHECK(kind >= 0 && kind <= 2 && eps > 0 && std::isfinite(eps), "invalid kind/epsilon");
    TORCH_CHECK(!x.requires_grad(), "inference only");
    c10::cuda::CUDAGuard guard(x.device());
    auto output = kind == 0 ? at::empty({x.size(0)}, x.options()) : at::empty_like(x);
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "row_exercise", [&] {
        row_exercise<scalar_t><<<x.size(0), THREADS, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
            x.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), x.size(1), kind, eps);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
}  // namespace

TORCH_LIBRARY(gqa_decode_p3, m) {
    m.def("forward(Tensor q, Tensor k, Tensor v, int chunk, float scale) -> Tensor");
    m.def("exercise(Tensor x, int kind, float eps) -> Tensor");
    m.def("vector(Tensor q, Tensor k, Tensor v, int chunk, float scale) -> Tensor");
    m.def("cached(Tensor q, Tensor k, Tensor v, Tensor length, int chunk, float scale) -> Tensor");
}
TORCH_LIBRARY_IMPL(gqa_decode_p3, CUDA, m) {
    m.impl("forward", &original_decode);
    m.impl("vector", &vector_decode);
    m.impl("cached", &cached_decode);
    m.impl("exercise", &exercise);
}
