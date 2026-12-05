// SPDX-License-Identifier: GPL-3.0-only
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct alignas(8) Four {
    bf162 first, second;
};

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        value = __fadd_rn(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}

__device__ __forceinline__ float add_squares(float sum, Four values) {
    const float2 a = __bfloat1622float2(values.first);
    const float2 b = __bfloat1622float2(values.second);
    sum = __fmaf_rn(a.x, a.x, sum);
    sum = __fmaf_rn(a.y, a.y, sum);
    sum = __fmaf_rn(b.x, b.x, sum);
    return __fmaf_rn(b.y, b.y, sum);
}

__device__ __forceinline__ float value_norm(bf16 x, bf16 w, float inv) {
    return __fmul_rn(__fadd_rn(1.f, __bfloat162float(w)), __fmul_rn(inv, __bfloat162float(x)));
}

__device__ __forceinline__ bf16 affine_value(bf16 x, bf16 w, bf16 scale, bf16 shift, float inv) {
    bf16 norm = __float2bfloat16_rn(value_norm(x, w, inv));
    bf16 one_plus_scale = __float2bfloat16_rn(__fadd_rn(1.f, __bfloat162float(scale)));
    bf16 product = __float2bfloat16_rn(__fmul_rn(__bfloat162float(norm), __bfloat162float(one_plus_scale)));
    return __float2bfloat16_rn(__fadd_rn(__bfloat162float(product), __bfloat162float(shift)));
}

extern "C" __global__ void norm_affine_6144(const bf16* x, const bf16* w, const bf16* scale,
                                           const bf16* shift, bf16* out, int tokens, int stride_s,
                                           int stride_t, float eps) {
    constexpr int width = 6144;
    const int row = blockIdx.x;
    const int batch = row / tokens;
    const bf16* xrow = x + row * width;
    const bf16* srow = scale + batch * stride_s;
    const bf16* trow = shift + batch * stride_t;
    bf16* const yrow = out + row * width;
    Four chunks[12];
    float sum = 0.f;
    #pragma unroll
    for (int segment=0; segment<12; ++segment) {
        const int vector = threadIdx.x + 128 * segment;
        chunks[segment] = reinterpret_cast<const Four*>(xrow)[vector];
        sum = add_squares(sum, chunks[segment]);
    }
    sum = warp_sum(sum);
    __shared__ float sums[4];
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    const float squares = __fadd_rn(__fadd_rn(sums[0],sums[2]), __fadd_rn(sums[1],sums[3]));
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(squares, static_cast<float>(width)),eps));
    #pragma unroll
    for (int segment=0; segment<12; ++segment) {
        const int vector = threadIdx.x + 128 * segment;
        const Four c = chunks[segment];
        const Four weights = reinterpret_cast<const Four*>(w)[vector];
        const Four scales = reinterpret_cast<const Four*>(srow)[vector];
        const Four shifts = reinterpret_cast<const Four*>(trow)[vector];
        Four result;
        result.first = __halves2bfloat162(
            affine_value(c.first.x, weights.first.x, scales.first.x, shifts.first.x, inv),
            affine_value(c.first.y, weights.first.y, scales.first.y, shifts.first.y, inv));
        result.second = __halves2bfloat162(
            affine_value(c.second.x, weights.second.x, scales.second.x, shifts.second.x, inv),
            affine_value(c.second.y, weights.second.y, scales.second.y, shifts.second.y, inv));
        reinterpret_cast<Four*>(yrow)[vector] = result;
    }
}

__device__ __forceinline__ float rotate_value(float first, float second, float a, float b, int rounding) {
    if (rounding == 1) return __fmaf_rn(a, first, __fmul_rn(b, second));
    if (rounding == 2) return __fadd_rn(__fmul_rn(a, first), __fmul_rn(b, second));
    return __fmaf_rn(b, second, __fmul_rn(a, first));
}

__device__ __forceinline__ bf162 rotate_pair(bf162 rounded, float4 matrix, int rounding) {
    const float2 v = __bfloat1622float2(rounded);
    return __floats2bfloat162_rn(rotate_value(v.x, v.y, matrix.x, matrix.y, rounding),
                                 rotate_value(v.x, v.y, matrix.z, matrix.w, rounding));
}

extern "C" __global__ void norm_rope_128(const bf16* x, const bf16* w, const float4* freq,
                                         bf16* out, int rows, int heads, int tokens,
                                         int batch_stride, int head_stride, int token_stride,
                                         int freq_batch_stride, int rounding, float eps) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int batch = row / (heads * tokens);
    const int head = row / tokens % heads;
    const int token = row % tokens;
    const bf16* xrow = x + batch * batch_stride + head * head_stride + token * token_stride;
    const Four values = reinterpret_cast<const Four*>(xrow)[lane];
    const Four weights = reinterpret_cast<const Four*>(w)[lane];
    const float squares = __shfl_sync(0xffffffff, warp_sum(add_squares(0.f, values)), 0);
    const float inv = rsqrtf(__fadd_rn(__fmul_rn(squares,1.f/128),eps));
    const bf162 a = __floats2bfloat162_rn(value_norm(values.first.x, weights.first.x, inv),
                                       value_norm(values.first.y, weights.first.y, inv));
    const bf162 b = __floats2bfloat162_rn(value_norm(values.second.x, weights.second.x, inv),
                                       value_norm(values.second.y, weights.second.y, inv));
    const float4* frow = freq + batch * freq_batch_stride + token * 64 + lane * 2;
    const Four result = {rotate_pair(a, frow[0], rounding), rotate_pair(b, frow[1], rounding)};
    reinterpret_cast<Four*>(out)[row * 32 + lane] = result;
}
