// SPDX-License-Identifier: GPL-3.0-only
using bf16 = unsigned short;

struct __align__(8) Vector {
    bf16 value[4];
};

__device__ __forceinline__ float read(bf16 x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ __forceinline__ bf16 round_bf16(float value) {
    bf16 result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}

struct Moments {
    float mean, m2;
};

__device__ __forceinline__ Moments combine(Moments lower, Moments upper, float count) {
    const float delta = lower.mean - upper.mean;
    return {fmaf(0.5f, upper.mean, 0.5f * lower.mean),
            fmaf(delta * delta * count, 0.5f, upper.m2 + lower.m2)};
}

// Match the 128-thread LayerNorm reduction for a contiguous BF16 row.
// Round the residual, normalized value, scale, and product at their original boundaries.
template<bool Gate>
__device__ void normalize(const Vector* residual, const Vector* projected, const Vector* gate,
                          const Vector* shift, const Vector* scale, Vector* new_residual,
                          Vector* output, int spatial, float epsilon) {
    constexpr int vectors = 512;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int mod = (row / spatial) * vectors;
    const int start = row * vectors;
    Vector values[4];
    Moments stats{0.f, 0.f};
    #pragma unroll
    for (int stripe = 0; stripe < 4; ++stripe) {
        const int col = stripe * 128 + tid;
        Vector value = residual[start + col];
        if (Gate) {
            const Vector update = projected[start + col];
            const Vector weight = gate[mod + col];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                value.value[i] = round_bf16(fmaf(read(update.value[i]), read(weight.value[i]), read(value.value[i])));
            }
            new_residual[start + col] = value;
        }
        values[stripe] = value;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = read(value.value[i]);
            const float delta = x - stats.mean;
            stats.mean = fmaf(delta, 1.f / (stripe * 4 + i + 1), stats.mean);
            stats.m2 = fmaf(delta, x - stats.mean, stats.m2);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        Moments peer{__shfl_down_sync(0xffffffff, stats.mean, offset),
                     __shfl_down_sync(0xffffffff, stats.m2, offset)};
        stats = combine(stats, peer, 256.f / offset);
    }
    __shared__ Moments partial[4];
    __shared__ Moments result;
    if (lane == 0) partial[warp] = stats;
    __syncthreads();
    if (tid == 0) {
        const Moments left = combine(partial[0], partial[2], 512.f);
        const Moments right = combine(partial[1], partial[3], 512.f);
        const Moments full = combine(left, right, 1024.f);
        result = {full.mean, rsqrtf(full.m2 * (1.f / 2048) + epsilon)};
    }
    __syncthreads();
    #pragma unroll
    for (int stripe = 0; stripe < 4; ++stripe) {
        const int col = stripe * 128 + tid;
        const Vector row_scale = scale[mod + col];
        const Vector row_shift = shift[mod + col];
        Vector out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float factor = read(round_bf16(1.f + read(row_scale.value[i])));
            const float norm = read(round_bf16((read(values[stripe].value[i]) - result.mean) * result.m2));
            const float product = read(round_bf16(norm * factor));
            out.value[i] = round_bf16(product + read(row_shift.value[i]));
        }
        output[start + col] = out;
    }
}

extern "C" __global__ void with_gate(const Vector* resid, const Vector* projected, const Vector* gate,
                                     const Vector* shift, const Vector* scale, Vector* new_resid,
                                     Vector* output, int spatial, float epsilon) {
    normalize<true>(resid, projected, gate, shift, scale, new_resid, output, spatial, epsilon);
}

extern "C" __global__ void without_gate(const Vector* resid, const Vector* projected, const Vector* gate,
                                        const Vector* shift, const Vector* scale, Vector* new_resid,
                                        Vector* output, int spatial, float epsilon) {
    normalize<false>(resid, projected, gate, shift, scale, new_resid, output, spatial, epsilon);
}
