#pragma once

// Templated trellis-quantization (Viterbi) kernel, instantiated per (K, cb) in
// comp_units/quantize_tiles_inst_k*.cu

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include "../util.h"
#include "../util.cuh"
#include "codebook.cuh"

#ifndef H_INF
#define H_INF __ushort_as_half(0x7c00)
#endif

template <int K>
constexpr int quantize_tiles_num_threads()
{
    return (K == 2) ? 1024 : 512;
}

template <int K>
constexpr int quantize_tiles_min_blocks()
{
    return (K == 2) ? 1 : 3;
}

template <int K>
constexpr int quantize_tiles_edges_bytes()
{
    constexpr int edges = 65536 >> K;
    if constexpr (K <= 2) return edges >> 2;
    else if constexpr (K <= 4) return edges >> 1;
    else return edges;
}

__device__ __forceinline__
void update_min_h2(half2 err2, uint32_t k_packed, half2& min_err2, uint32_t& min_k_packed)
{
    uint32_t m = __hlt2_mask(err2, min_err2);
    uint32_t e_u = *reinterpret_cast<const uint32_t*>(&err2);
    uint32_t min_u = *reinterpret_cast<const uint32_t*>(&min_err2);
    min_u = (e_u & m) | (min_u & ~m);
    min_err2 = *reinterpret_cast<const half2*>(&min_u);
    min_k_packed = (k_packed & m) | (min_k_packed & ~m);
}

template <int K, int cb>
__global__ __launch_bounds__(quantize_tiles_num_threads<K>(), quantize_tiles_min_blocks<K>())
void quantize_tiles_kernel
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint8_t* __restrict__ temp_edges_ptr
)
{
    extern __shared__ uint8_t shbuf[];
    uint8_t* sh = shbuf;

    constexpr int NUM_THREADS = quantize_tiles_num_threads<K>();
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    constexpr int edges_bytes = quantize_tiles_edges_bytes<K>();
    constexpr int in_edge_step = edges >> K;

    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (size_t)256 * tile_idx;
    float* output_tile = output_tiles_ptr + (size_t)256 * tile_idx;
    uint16_t* output_indices = output_indices_ptr + (size_t)256 * tile_idx;
    uint8_t* temp_edges = temp_edges_ptr + (size_t)256 * edges_bytes * tile_idx;

    half* sh_input_tile = (half*) sh;
    uint16_t* sh_encoded = (uint16_t*) sh; // aliases sh_input_tile; only used during final backward()
    sh += 256 * sizeof(half);
    half* sh_min = (half*) sh; sh += 32 * sizeof(half);
    int* sh_idx = (int*) sh; sh += 32 * sizeof(int);

    half* sh_temp_costs = (half*) sh;
    half* temp_costs = K >= 2 ? sh_temp_costs : temp_costs_ptr + (size_t)2 * edges * tile_idx;
    half* temp_costs_inc = temp_costs + edges;

    if (thread < 256) sh_input_tile[thread] = __float2half_rn(input_tile[thread]);
    __syncthreads();

    auto store_packed_edges8 = [&](int ri, int out_edge_idx, uint32_t mk0, uint32_t mk1, uint32_t mk2, uint32_t mk3)
    {
        uint8_t* row_ptr = temp_edges + (size_t)edges_bytes * ri;
        if constexpr (K <= 2)
        {
            uint8_t b0 = (uint8_t)((mk0 & 3u) | ((mk0 >> 14) & 0x0cu) | ((mk1 & 3u) << 4) | ((mk1 >> 10) & 0xc0u));
            uint8_t b1 = (uint8_t)((mk2 & 3u) | ((mk2 >> 14) & 0x0cu) | ((mk3 & 3u) << 4) | ((mk3 >> 10) & 0xc0u));
            reinterpret_cast<uint16_t*>(row_ptr)[out_edge_idx >> 3] = (uint16_t)(b0 | (b1 << 8));
        }
        else if constexpr (K <= 4)
        {
            uint32_t b0 = (mk0 & 15u) | ((mk0 >> 12) & 0xf0u);
            uint32_t b1 = (mk1 & 15u) | ((mk1 >> 12) & 0xf0u);
            uint32_t b2 = (mk2 & 15u) | ((mk2 >> 12) & 0xf0u);
            uint32_t b3 = (mk3 & 15u) | ((mk3 >> 12) & 0xf0u);
            reinterpret_cast<uint32_t*>(row_ptr)[out_edge_idx >> 3] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    };

    auto store_packed_edges = [&](int ri, int out_edge_idx, uint32_t min_k_a, uint32_t min_k_b)
    {
        uint32_t k0 = min_k_a & 0xFFFFu;
        uint32_t k1 = min_k_a >> 16;
        uint32_t k2 = min_k_b & 0xFFFFu;
        uint32_t k3 = min_k_b >> 16;
        uint8_t* row_ptr = temp_edges + (size_t)edges_bytes * ri;
        if constexpr (K <= 2)
        {
            row_ptr[out_edge_idx >> 2] = (uint8_t)(k0 | (k1 << 2) | (k2 << 4) | (k3 << 6));
        }
        else if constexpr (K <= 4)
        {
            uint16_t packed = (uint16_t)((k0 | (k1 << 4)) | ((k2 | (k3 << 4)) << 8));
            reinterpret_cast<uint16_t*>(row_ptr)[out_edge_idx >> 2] = packed;
        }
        else
        {
            uint32_t packed = k0 | (k1 << 8) | (k2 << 16) | (k3 << 24);
            reinterpret_cast<uint32_t*>(row_ptr)[out_edge_idx >> 2] = packed;
        }
    };

    auto decode_init_4 = [&](int out_edge_idx, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, half2& dec_a, half2& dec_b)
    {
        if constexpr (cb == 1)
        {
            p0 = mul_const_u32<0xCBAC1FEDu>(out_edge_idx);
            p1 = p0 + 0xCBAC1FEDu;
            p2 = p1 + 0xCBAC1FEDu;
            p3 = p2 + 0xCBAC1FEDu;
            dec_a = decode_mcg_product_2(p0, p1);
            dec_b = decode_mcg_product_2(p2, p3);
        }
        else if constexpr (cb == 2)
        {
            p0 = (uint32_t)out_edge_idx * 0x83DCD12Du;
            p1 = p0 + 0x83DCD12Du;
            p2 = p1 + 0x83DCD12Du;
            p3 = p2 + 0x83DCD12Du;
            dec_a = decode_mul1_product_2(p0, p1);
            dec_b = decode_mul1_product_2(p2, p3);
        }
        else if constexpr (cb == 3)
        {
            p0 = mul_const_u32<0xCBAC1FEDu>(out_edge_idx);
            p1 = p0 + 0xCBAC1FEDu;
            p2 = p1 + 0xCBAC1FEDu;
            p3 = p2 + 0xCBAC1FEDu;
            dec_a = decode_mcg_e4m3_product_2(p0, p1);
            dec_b = decode_mcg_e4m3_product_2(p2, p3);
        }
        else
        {
            dec_a = decode_3inst_2<cb>(out_edge_idx, out_edge_idx + 1);
            dec_b = decode_3inst_2<cb>(out_edge_idx + 2, out_edge_idx + 3);
        }
    };

    auto decode_step_4 = [&](int k, int out_edge_idx, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, half2& dec_a, half2& dec_b)
    {
        if constexpr (cb == 1)
        {
            constexpr uint32_t product_step = 0xCBAC1FEDu << Kr;
            p0 += product_step;
            p1 += product_step;
            p2 += product_step;
            p3 += product_step;
            dec_a = decode_mcg_product_2(p0, p1);
            dec_b = decode_mcg_product_2(p2, p3);
        }
        else if constexpr (cb == 2)
        {
            constexpr uint32_t product_step = 0x83DCD12Du << Kr;
            p0 += product_step;
            p1 += product_step;
            p2 += product_step;
            p3 += product_step;
            dec_a = decode_mul1_product_2(p0, p1);
            dec_b = decode_mul1_product_2(p2, p3);
        }
        else if constexpr (cb == 3)
        {
            constexpr uint32_t product_step = 0xCBAC1FEDu << Kr;
            p0 += product_step;
            p1 += product_step;
            p2 += product_step;
            p3 += product_step;
            dec_a = decode_mcg_e4m3_product_2(p0, p1);
            dec_b = decode_mcg_e4m3_product_2(p2, p3);
        }
        else
        {
            const int state0 = (k << Kr) | out_edge_idx;
            dec_a = decode_3inst_2<cb>(state0, state0 + 1);
            dec_b = decode_3inst_2<cb>(state0 + 2, state0 + 3);
        }
    };

    auto forward = [&](int roll, int pre_state, bool skip_first_half_edges)
    {
        int ri = roll & 255;
        half* t = temp_costs;
        temp_costs = temp_costs_inc;
        temp_costs_inc = t;

        {
            const half2 w2 = __half2half2(sh_input_tile[ri]);
            for (int out_edge_idx = 4 * thread; out_edge_idx < edges; out_edge_idx += 4 * NUM_THREADS)
            {
                int in_edge_a = out_edge_idx >> K;
                int in_edge_b = (K == 1) ? (in_edge_a + 1) : in_edge_a;
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                half2 dec_a, dec_b;
                decode_init_4(out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);

                half2 dh_a = __hsub2(dec_a, w2);
                half2 dh_b = __hsub2(dec_b, w2);
                half2 min_err_a = __hmul2(dh_a, dh_a);
                half2 min_err_b = __hmul2(dh_b, dh_b);
                if (pre_state >= 0)
                {
                    if (in_edge_a != pre_state) min_err_a = __half2half2(H_INF);
                    if (in_edge_b != pre_state) min_err_b = __half2half2(H_INF);
                }
                uint32_t min_k_a = 0;
                uint32_t min_k_b = 0;

                #pragma unroll
                for (int k = 1; k < max_q; ++k)
                {
                    in_edge_a += in_edge_step;
                    if constexpr (K == 1) in_edge_b += in_edge_step;
                    else in_edge_b = in_edge_a;

                    decode_step_4(k, out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);
                    dh_a = __hsub2(dec_a, w2);
                    dh_b = __hsub2(dec_b, w2);
                    half2 err_a = __hmul2(dh_a, dh_a);
                    half2 err_b = __hmul2(dh_b, dh_b);
                    if (pre_state >= 0)
                    {
                        if (in_edge_a != pre_state) err_a = __half2half2(H_INF);
                        if (in_edge_b != pre_state) err_b = __half2half2(H_INF);
                    }
                    const uint32_t k_packed = (uint32_t)k | ((uint32_t)k << 16);
                    update_min_h2(err_a, k_packed, min_err_a, min_k_a);
                    update_min_h2(err_b, k_packed, min_err_b, min_k_b);
                }

                reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err_a;
                reinterpret_cast<half2*>(temp_costs)[(out_edge_idx >> 1) + 1] = min_err_b;
                if (!skip_first_half_edges)
                {
                    store_packed_edges(ri, out_edge_idx, min_k_a, min_k_b);
                }
            }
        }
        __syncthreads();

        for (int i = 1; i < 256; ++i)
        {
            ri = (i + roll) & 255;
            t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            const half2 w2 = __half2half2(sh_input_tile[ri]);
            const bool write_edges = (!skip_first_half_edges) || (i >= 128);

            if constexpr ((K == 2 || K == 3) && (cb >= 1 && cb <= 3))
            {
                // 8-wide (4 x half2) per thread for K=2,3: zero register spills on sm_120/sm_121,
                // vectorized 128-bit temp_costs store, and half the temp_costs_inc smem loads for K=3.
                for (int out_edge_idx = 8 * thread; out_edge_idx < edges; out_edge_idx += 8 * NUM_THREADS)
                {
                    int in_edge0 = out_edge_idx >> K;
                    int in_edge1 = (K == 2) ? (in_edge0 + 1) : in_edge0;
                    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
                    half2 d0, d1, d2, d3;
                    decode_init_4(out_edge_idx, p0, p1, p2, p3, d0, d1);
                    decode_init_4(out_edge_idx + 4, p4, p5, p6, p7, d2, d3);

                    half2 inc0 = __half2half2(temp_costs_inc[in_edge0]);
                    half2 inc1 = (K == 2) ? __half2half2(temp_costs_inc[in_edge1]) : inc0;
                    d0 = __hsub2(d0, w2); d1 = __hsub2(d1, w2); d2 = __hsub2(d2, w2); d3 = __hsub2(d3, w2);
                    half2 me0 = __hfma2(d0, d0, inc0), me1 = __hfma2(d1, d1, inc0);
                    half2 me2 = __hfma2(d2, d2, inc1), me3 = __hfma2(d3, d3, inc1);
                    uint32_t mk0 = 0, mk1 = 0, mk2 = 0, mk3 = 0;

                    #pragma unroll
                    for (int k = 1; k < max_q; ++k)
                    {
                        in_edge0 += in_edge_step;
                        if constexpr (K == 2) in_edge1 += in_edge_step;
                        else in_edge1 = in_edge0;

                        decode_step_4(k, out_edge_idx, p0, p1, p2, p3, d0, d1);
                        decode_step_4(k, out_edge_idx + 4, p4, p5, p6, p7, d2, d3);
                        inc0 = __half2half2(temp_costs_inc[in_edge0]);
                        inc1 = (K == 2) ? __half2half2(temp_costs_inc[in_edge1]) : inc0;
                        d0 = __hsub2(d0, w2); d1 = __hsub2(d1, w2); d2 = __hsub2(d2, w2); d3 = __hsub2(d3, w2);
                        half2 e0 = __hfma2(d0, d0, inc0), e1 = __hfma2(d1, d1, inc0);
                        half2 e2 = __hfma2(d2, d2, inc1), e3 = __hfma2(d3, d3, inc1);
                        const uint32_t kp = (uint32_t)k | ((uint32_t)k << 16);
                        update_min_h2(e0, kp, me0, mk0); update_min_h2(e1, kp, me1, mk1);
                        update_min_h2(e2, kp, me2, mk2); update_min_h2(e3, kp, me3, mk3);
                    }

                    uint4 v;
                    v.x = *reinterpret_cast<const uint32_t*>(&me0);
                    v.y = *reinterpret_cast<const uint32_t*>(&me1);
                    v.z = *reinterpret_cast<const uint32_t*>(&me2);
                    v.w = *reinterpret_cast<const uint32_t*>(&me3);
                    reinterpret_cast<uint4*>(temp_costs)[out_edge_idx >> 3] = v;
                    if (write_edges)
                    {
                        store_packed_edges8(ri, out_edge_idx, mk0, mk1, mk2, mk3);
                    }
                }
            }
            else
            {
                for (int out_edge_idx = 4 * thread; out_edge_idx < edges; out_edge_idx += 4 * NUM_THREADS)
                {
                    int in_edge_a = out_edge_idx >> K;
                    int in_edge_b = (K == 1) ? (in_edge_a + 1) : in_edge_a;
                    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                    half2 dec_a, dec_b;
                    decode_init_4(out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);

                    half2 dh_a = __hsub2(dec_a, w2);
                    half2 dh_b = __hsub2(dec_b, w2);
                    half2 inc_a = __half2half2(temp_costs_inc[in_edge_a]);
                    half2 inc_b = (K == 1) ? __half2half2(temp_costs_inc[in_edge_b]) : inc_a;
                    half2 min_err_a = __hfma2(dh_a, dh_a, inc_a);
                    half2 min_err_b = __hfma2(dh_b, dh_b, inc_b);
                    uint32_t min_k_a = 0;
                    uint32_t min_k_b = 0;

                    #pragma unroll
                    for (int k = 1; k < max_q; ++k)
                    {
                        in_edge_a += in_edge_step;
                        if constexpr (K == 1) in_edge_b += in_edge_step;

                        decode_step_4(k, out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);
                        dh_a = __hsub2(dec_a, w2);
                        dh_b = __hsub2(dec_b, w2);
                        inc_a = __half2half2(temp_costs_inc[in_edge_a]);
                        inc_b = (K == 1) ? __half2half2(temp_costs_inc[in_edge_b]) : inc_a;
                        half2 err_a = __hfma2(dh_a, dh_a, inc_a);
                        half2 err_b = __hfma2(dh_b, dh_b, inc_b);
                        const uint32_t k_packed = (uint32_t)k | ((uint32_t)k << 16);
                        update_min_h2(err_a, k_packed, min_err_a, min_k_a);
                        update_min_h2(err_b, k_packed, min_err_b, min_k_b);
                    }

                    reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err_a;
                    reinterpret_cast<half2*>(temp_costs)[(out_edge_idx >> 1) + 1] = min_err_b;
                    if (write_edges)
                    {
                        store_packed_edges(ri, out_edge_idx, min_k_a, min_k_b);
                    }
                }
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]()
    {
        // Preserve the historical 1024-thread tie-breaking order.
        // Note: after forward() finishes step i=255, the final-step costs reside in temp_costs
        // (temp_costs_inc holds step i=254). Define EXL3_EXACT_UPSTREAM_ARGMIN_BUG to reproduce
        // upstream's off-by-1 read of temp_costs_inc for strict bit-exactness against unpatched exl3.
        #ifdef EXL3_EXACT_UPSTREAM_ARGMIN_BUG
        const half* final_costs = temp_costs_inc;
        #else
        const half* final_costs = temp_costs;
        #endif
        const int lane_id = thread & 31;
        const int warp_id = thread >> 5;

        if constexpr (NUM_THREADS == 1024)
        {
            half local_min = H_INF;
            int local_idx = -1;
            for (int e = thread; e < edges; e += 1024)
            {
                half v = final_costs[e];
                if (__hlt(v, local_min)) { local_min = v; local_idx = e; }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                half other_min = __shfl_down_sync(0xffffffff, local_min, offset);
                int other_idx = __shfl_down_sync(0xffffffff, local_idx, offset);
                if (__hlt(other_min, local_min)) { local_min = other_min; local_idx = other_idx; }
            }
            if (lane_id == 0)
            {
                sh_min[warp_id] = local_min;
                sh_idx[warp_id] = local_idx;
            }
        }
        else
        {
            half local_min0 = H_INF;
            half local_min1 = H_INF;
            int local_idx0 = -1;
            int local_idx1 = -1;
            for (int e = thread; e < edges; e += 2 * NUM_THREADS)
            {
                half v = final_costs[e];
                if (__hlt(v, local_min0)) { local_min0 = v; local_idx0 = e; }
            }
            for (int e = thread + NUM_THREADS; e < edges; e += 2 * NUM_THREADS)
            {
                half v = final_costs[e];
                if (__hlt(v, local_min1)) { local_min1 = v; local_idx1 = e; }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                half other_min0 = __shfl_down_sync(0xffffffff, local_min0, offset);
                int other_idx0 = __shfl_down_sync(0xffffffff, local_idx0, offset);
                if (__hlt(other_min0, local_min0)) { local_min0 = other_min0; local_idx0 = other_idx0; }
                half other_min1 = __shfl_down_sync(0xffffffff, local_min1, offset);
                int other_idx1 = __shfl_down_sync(0xffffffff, local_idx1, offset);
                if (__hlt(other_min1, local_min1)) { local_min1 = other_min1; local_idx1 = other_idx1; }
            }
            if (lane_id == 0)
            {
                sh_min[warp_id] = local_min0;
                sh_idx[warp_id] = local_idx0;
                sh_min[16 + warp_id] = local_min1;
                sh_idx[16 + warp_id] = local_idx1;
            }
        }
        __syncthreads();

        int local_idx = 0;
        if (warp_id == 0)
        {
            half local_min = sh_min[lane_id];
            local_idx = sh_idx[lane_id];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                half other_min = __shfl_down_sync(0xffffffff, local_min, offset);
                int other_idx = __shfl_down_sync(0xffffffff, local_idx, offset);
                if (__hlt(other_min, local_min)) { local_min = other_min; local_idx = other_idx; }
            }
            if (local_idx < 0) local_idx = 0;
        }
        return local_idx;
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = 255; i >= 0; --i)
            {
                const int ri = (i + roll) & 255;
                const uint8_t* row_ptr = temp_edges + (size_t)edges_bytes * ri;
                int k;
                if constexpr (K <= 2)
                {
                    k = (row_ptr[edge >> 2] >> ((edge & 3) * 2)) & 3;
                }
                else if constexpr (K <= 4)
                {
                    k = (row_ptr[edge >> 1] >> ((edge & 1) * 4)) & 15;
                }
                else
                {
                    k = (int) row_ptr[edge];
                }
                const int prev_edge = (k << (16 - 2 * K)) | (edge >> K);
                const int encoded = (k << Kr) | edge;
                edge = prev_edge;
                if (write)
                {
                    sh_encoded[ri] = (uint16_t) encoded;
                }
                else if (ri == 0) break;
            }
            sh_idx[0] = edge;
        }
        __syncthreads();
        if (write && thread < 256)
        {
            const uint16_t enc = sh_encoded[thread];
            output_indices[thread] = enc;
            output_tile[thread] = __half2float(decode_3inst<cb>(enc));
        }
        return sh_idx[0];
    };

    forward(128, -1, true);
    int end_state = backward(128, false, argmin_cost());
    forward(0, end_state, false);
    backward(0, true, end_state);
}
