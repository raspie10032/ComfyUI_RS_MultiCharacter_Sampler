// SPDX-License-Identifier: GPL-3.0-only
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;

constexpr unsigned int threads = 128;
constexpr unsigned int values_per_thread = 8;
constexpr unsigned int tile = threads * values_per_thread;

struct alignas(16) Values {
    bf16 lanes[values_per_thread];
};

template<bool silu>
__device__ __forceinline__ bf16 activation_product(bf16 value, bf16 gate, const bf16* table) {
    const float x = __bfloat162float(value);
    const float activation = __bfloat162float(table[__bfloat16_as_ushort(gate)]);
    return __float2bfloat16_rn(silu ? __fmul_rn(activation, x) : __fmul_rn(x, activation));
}

template<bool silu>
__device__ __forceinline__ void activation_mul(const bf16* x, const bf16* gate,
                                              const bf16* table, bf16* out,
                                              unsigned int count, bool aligned) {
    const unsigned int index = blockIdx.x * tile + threadIdx.x * values_per_thread;
    if (!aligned || index + values_per_thread > count) {
        #pragma unroll
        for (unsigned int lane = 0; lane < values_per_thread; ++lane) {
            if (index + lane < count) {
                out[index + lane] = activation_product<silu>(x[index + lane], gate[index + lane], table);
            }
        }
        return;
    }

    const Values x_values = *reinterpret_cast<const Values*>(x + index);
    const Values gates = *reinterpret_cast<const Values*>(gate + index);
    Values result;
    #pragma unroll
    for (unsigned int lane = 0; lane < values_per_thread; ++lane) {
        result.lanes[lane] = activation_product<silu>(x_values.lanes[lane], gates.lanes[lane], table);
    }
    *reinterpret_cast<Values*>(out + index) = result;
}

extern "C" __global__ void swiglu(const bf16* up, const bf16* gate, const bf16* table,
                                  bf16* out, unsigned int count, int aligned) {
    activation_mul<true>(up, gate, table, out, count, aligned);
}

extern "C" __global__ void attention_gate(const bf16* x, const bf16* gate, const bf16* table,
                                          bf16* out, unsigned int count, int aligned) {
    activation_mul<false>(x, gate, table, out, count, aligned);
}

__device__ __forceinline__ bf16 add_gated(bf16 x, bf16 gate, bf16 raw) {
    // PyTorch materializes the product in BF16 before adding the residual.
    const bf16 product = __float2bfloat16_rn(__fmul_rn(__bfloat162float(gate), __bfloat162float(raw)));
    return __float2bfloat16_rn(__fadd_rn(__bfloat162float(x), __bfloat162float(product)));
}

template<unsigned int fixed_width>
__device__ __forceinline__ void residual(const bf16* x, const bf16* gate, const bf16* raw,
                                        bf16* out, unsigned int batch_elements, unsigned int runtime_width,
                                        unsigned int gate_batch_stride, bool aligned) {
    const unsigned int width = fixed_width ? fixed_width : runtime_width;
    const unsigned int index = blockIdx.x * tile + threadIdx.x * values_per_thread;
    const unsigned long long base = static_cast<unsigned long long>(blockIdx.y) * batch_elements;
    gate += static_cast<unsigned long long>(blockIdx.y) * gate_batch_stride;
    x += base;
    raw += base;
    out += base;
    if (!aligned || index + values_per_thread > batch_elements) {
        #pragma unroll
        for (unsigned int lane = 0; lane < values_per_thread; ++lane) {
            if (index + lane < batch_elements) {
                out[index + lane] = add_gated(x[index + lane], gate[(index + lane) % width], raw[index + lane]);
            }
        }
        return;
    }

    const Values x_values = *reinterpret_cast<const Values*>(x + index);
    const Values gates = *reinterpret_cast<const Values*>(gate + index % width);
    const Values updates = *reinterpret_cast<const Values*>(raw + index);
    Values result;
    #pragma unroll
    for (unsigned int lane = 0; lane < values_per_thread; ++lane) {
        result.lanes[lane] = add_gated(x_values.lanes[lane], gates.lanes[lane], updates.lanes[lane]);
    }
    *reinterpret_cast<Values*>(out + index) = result;
}

extern "C" __global__ void gated_residual(const bf16* x, const bf16* gate, const bf16* raw,
                                          bf16* out, unsigned int batch_elements, unsigned int width,
                                          unsigned int gate_batch_stride, int aligned) {
    if (width == 6144) {
        residual<6144>(x, gate, raw, out, batch_elements, width, gate_batch_stride, aligned);
    } else {
        residual<0>(x, gate, raw, out, batch_elements, width, gate_batch_stride, aligned);
    }
}
