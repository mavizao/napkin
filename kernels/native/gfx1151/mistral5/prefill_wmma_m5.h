/**
 * Kernels nativos `gfx1151` de prefill ladrilhado por WMMA `16×16×16` para o Mistral 5 Nano (`0 B/lane` spill):
 * - GEMM `MXFP4` e `INT8` ladrilhado `64×128×64` em LDS com desquantização inline para BF16 (cobrindo todas as
 *   projeções densas de GDP, DSA, Dense FFN, Shared Experts, MoE gate/down/up e MTP);
 * - Latent MoE agrupado por expert em GPU (`agrupar` + `w1_agrupado` + `w2_agrupado` + `reduzir_w2` determinístico),
 *   lendo cada expert MXFP4 + Delta-E8M0 uma única vez para todos os tokens roteados a ele no bloco (`δ = 0`);
 * - Lightning Indexer em lote (`16×` reuso de `idx_k` FP8) e atenção MQA `16:1` FP8 em WMMA `16×16×16` (`32×` reuso
 *   de K/V no causal denso `<= 2048` e `16×` no esparso top-2048).
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Elimina o gargalo de prefill GEMV token-a-token no `ExecutorMistral5HIP` usando blocos de até 512 tokens
 *   numa arena compartilhada única (~135 MiB, zero aumento de memória por vaga) e preservando `0 B/lane` de spill.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "../f3_qsahc/kv_fp8_e4m3fn.h"
#include "../modelos/mistral5_nano.h"
#include "../mxfp4_delta_e8m0.h"
#include "cabeca_triagem_m5.h"
#include "moe_latente_m16.h"
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/** Lê 16 BF16 de um ladrilho LDS (`linha`, `coluna`, `passo`) como operando WMMA `v16i16_m5`. */
__device__ __forceinline__ v16i16_m5 fragmento_lds_m5(const uint16_t* base, int linha, int coluna, int passo) {
    const uint4* p = reinterpret_cast<const uint4*>(base + linha * passo + coluna);
    const uint4 a = p[0];
    const uint4 b = p[1];
    uint32_t d[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(v16i16_m5, d);
}

/**
 * GEMM `Y[M, N] = X[M, K] @ W_mxfp4[N, K]^T` em WMMA `16×16×16` ladrilhado `64×128×64` com desquantização inline
 * `MXFP4 -> BF16` em LDS (`256` threads = 1 grupo de 32 pesos por thread; `27 KiB` LDS; `0 B/lane` spill).
 *
 * @param x [M, K] BF16 ativações de entrada (`K` múltiplo de 32)
 * @param w_pk [N, K/2] U8 pesos MXFP4 empacotados
 * @param w_esc [N, K/32] U8 escalas UE8M0
 * @param y [M, N] BF16 saída
 * @param m quantidade M de tokens do bloco
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 32)
 * @param somar 1 para acumular sobre `y`, 0 para sobrescrever
 * @param sqrelu 1 para aplicar `sqReLU` clamp `16.0` no epílogo, 0 para linear
 * @return void
 * @llmdoc Grid: `((N + 127) / 128, (M + 63) / 64)`, Block: `(256)` (`8` waves32 = `2×4` ondas; cada onda acumula
 *   `32×32` em `2×2` fragmentos WMMA FP32). Reuso `64×` em W e `128×` em X.
 */
__global__ __launch_bounds__(256, 2)
void mistral5_gemm_mxfp4_wmma_m5(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_esc,
    uint16_t* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    uint32_t sqrelu
) {
    constexpr int MT = 64;
    constexpr int NT = 128;
    constexpr int KT = 64;
    constexpr int PASSO = 72;  // 64 + 8 BF16 padding contra conflito de bancos LDS

    alignas(16) __shared__ uint16_t lds_a[MT * PASSO];   // 9 KiB
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];   // 18 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t onda_m = onda & 1u;  // 0..1 -> 32 linhas M por onda
    const uint32_t onda_n = onda >> 1;  // 0..3 -> 32 colunas N por onda
    const uint32_t m0 = blockIdx.y * uint32_t(MT);
    const uint32_t n0 = blockIdx.x * uint32_t(NT);
    const uint32_t grupos_k = k >> 5;

    v8f32_m5 acc[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) acc[f][t] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t row_w = tid >> 1;      // 0..127
    const uint32_t half_k = tid & 1u;     // 0..1 (grupo de 32 elementos)
    const uint32_t linha_w = n0 + row_w;
    const uint32_t row_a0 = tid >> 2;     // 0..63
    const uint32_t col_a0 = (tid & 3u) * 16u;  // 0, 16, 32, 48

    for (uint32_t k0 = 0u; k0 < k; k0 += uint32_t(KT)) {
        // 1) Carrega ladrilho A [64, 64] BF16 (256 threads × 16 BF16 = 4096 elementos)
        {
            const uint32_t la = m0 + row_a0;
            const uint32_t ka = k0 + col_a0;
            uint4* dst = reinterpret_cast<uint4*>(lds_a + row_a0 * PASSO + col_a0);
            if (la < m && ka < k) {
                const uint4* src = reinterpret_cast<const uint4*>(x + uint64_t(la) * k + ka);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 2) Carrega e desquantiza ladrilho W [128, 64] MXFP4 -> BF16 (256 threads = 1 grupo de 32 por thread)
        {
            const uint32_t g_abs = (k0 >> 5) + half_k;
            uint16_t* dst_w = lds_w + row_w * PASSO + half_k * 32u;
            if (linha_w < n && g_abs < grupos_k) {
                const float esc = decodificar_e8m0(w_esc[uint64_t(linha_w) * grupos_k + g_abs]);
                const uint4 pk4 = carregar_peso_nt(w_pk + uint64_t(linha_w) * (k >> 1) + uint64_t(g_abs) * 16u);
                const uint32_t ws[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
                uint32_t out_pares[16];
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const uint32_t wv = ws[d];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t nib0 = (wv >> (8 * q)) & 0xFu;
                        const uint32_t nib1 = (wv >> (8 * q + 4)) & 0xFu;
                        const uint16_t b0 = f32_para_bf16(decodificar_e2m1(nib0) * esc);
                        const uint16_t b1 = f32_para_bf16(decodificar_e2m1(nib1) * esc);
                        out_pares[d * 4 + q] = uint32_t(b0) | (uint32_t(b1) << 16);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(dst_w);
                dst4[0] = make_uint4(out_pares[0], out_pares[1], out_pares[2], out_pares[3]);
                dst4[1] = make_uint4(out_pares[4], out_pares[5], out_pares[6], out_pares[7]);
                dst4[2] = make_uint4(out_pares[8], out_pares[9], out_pares[10], out_pares[11]);
                dst4[3] = make_uint4(out_pares[12], out_pares[13], out_pares[14], out_pares[15]);
            } else {
                uint4* dst4 = reinterpret_cast<uint4*>(dst_w);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                dst4[2] = make_uint4(0u, 0u, 0u, 0u);
                dst4[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const v16i16_m5 a0 = fragmento_lds_m5(lds_a, int(onda_m * 32u + l16), sub * 16, PASSO);
            const v16i16_m5 a1 = fragmento_lds_m5(lds_a, int(onda_m * 32u + 16u + l16), sub * 16, PASSO);
            const v16i16_m5 b0 = fragmento_lds_m5(lds_w, int(onda_n * 32u + l16), sub * 16, PASSO);
            const v16i16_m5 b1 = fragmento_lds_m5(lds_w, int(onda_n * 32u + 16u + l16), sub * 16, PASSO);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t col_n = n0 + onda_n * 32u + uint32_t(t * 16) + l16;
        if (col_n >= n) continue;
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t lin_m = m0 + onda_m * 32u + uint32_t(f * 16 + 2 * v) + metade;
                if (lin_m >= m) continue;
                const uint64_t idx = uint64_t(lin_m) * n + col_n;
                float val = acc[f][t][v];
                if (sqrelu) {
                    y[idx] = f32_para_bf16(sqrelu_clamp_seguro_m5(val, dimensoes_mistral5::SQRELU_TANH_CLAMP));
                } else {
                    y[idx] = f32_para_bf16(somar ? (bf16_para_f32(y[idx]) + val) : val);
                }
            }
        }
    }
}

/**
 * GEMM `Y[M, N] = X[M, K] @ W_int8[N, K]^T` em WMMA `16×16×16` ladrilhado `64×128×64` com conversão exata
 * `INT8 -> BF16` em LDS e escala por canal aplicada no epílogo (`0 B/lane` spill).
 *
 * @param x [M, K] BF16 ativações de entrada (`K` múltiplo de 32)
 * @param w_i8 [N, K] int8 pesos quantizados por canal
 * @param esc [N] FP32 escalas por linha de saída
 * @param y_bf16 [M, N] BF16 saída (nullptr se `y_f32 != nullptr`)
 * @param y_f32 [M, N] FP32 saída (nullptr se `y_bf16 != nullptr`)
 * @param m quantidade M de tokens
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 32)
 * @param somar 1 para acumular sobre saída existente
 * @param sqrelu 1 para aplicar `sqReLU` clamp `16.0` em `y_bf16`
 * @return void
 * @llmdoc Grid: `((N + 127) / 128, (M + 63) / 64)`, Block: `(256)` (`8` waves32). Como `|int8| <= 127` cabe exato
 *   nos 7 bits de mantissa do BF16, a conversão para BF16 é sem perda de precisão.
 */
__global__ __launch_bounds__(256, 2)
void mistral5_gemm_int8_wmma_m5(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ esc,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    uint32_t sqrelu
) {
    constexpr int MT = 64;
    constexpr int NT = 128;
    constexpr int KT = 64;
    constexpr int PASSO = 72;

    alignas(16) __shared__ uint16_t lds_a[MT * PASSO];   // 9 KiB
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];   // 18 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t onda_m = onda & 1u;
    const uint32_t onda_n = onda >> 1;
    const uint32_t m0 = blockIdx.y * uint32_t(MT);
    const uint32_t n0 = blockIdx.x * uint32_t(NT);

    v8f32_m5 acc[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) acc[f][t] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t row_w = tid >> 1;
    const uint32_t half_k = tid & 1u;
    const uint32_t linha_w = n0 + row_w;
    const uint32_t row_a0 = tid >> 2;
    const uint32_t col_a0 = (tid & 3u) * 16u;

    for (uint32_t k0 = 0u; k0 < k; k0 += uint32_t(KT)) {
        {
            const uint32_t la = m0 + row_a0;
            const uint32_t ka = k0 + col_a0;
            uint4* dst = reinterpret_cast<uint4*>(lds_a + row_a0 * PASSO + col_a0);
            if (la < m && ka < k) {
                const uint4* src = reinterpret_cast<const uint4*>(x + uint64_t(la) * k + ka);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const uint32_t kw = k0 + half_k * 32u;
            uint4* dst4 = reinterpret_cast<uint4*>(lds_w + row_w * PASSO + half_k * 32u);
            if (linha_w < n && kw < k) {
                const int8_t* wp = w_i8 + uint64_t(linha_w) * k + kw;
                const uint4 w0 = carregar_peso_nt(wp);
                const uint4 w1 = carregar_peso_nt(wp + 16u);
                const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                uint32_t out_pares[16];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint32_t dw = ws[q];
                    const uint32_t f0 = __float_as_uint(float(int32_t(dw << 24) >> 24));
                    const uint32_t f1 = __float_as_uint(float(int32_t(dw << 16) >> 24));
                    const uint32_t f2 = __float_as_uint(float(int32_t(dw << 8) >> 24));
                    const uint32_t f3 = __float_as_uint(float(int32_t(dw) >> 24));
                    out_pares[2 * q + 0] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
                    out_pares[2 * q + 1] = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
                }
                dst4[0] = make_uint4(out_pares[0], out_pares[1], out_pares[2], out_pares[3]);
                dst4[1] = make_uint4(out_pares[4], out_pares[5], out_pares[6], out_pares[7]);
                dst4[2] = make_uint4(out_pares[8], out_pares[9], out_pares[10], out_pares[11]);
                dst4[3] = make_uint4(out_pares[12], out_pares[13], out_pares[14], out_pares[15]);
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                dst4[2] = make_uint4(0u, 0u, 0u, 0u);
                dst4[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const v16i16_m5 a0 = fragmento_lds_m5(lds_a, int(onda_m * 32u + l16), sub * 16, PASSO);
            const v16i16_m5 a1 = fragmento_lds_m5(lds_a, int(onda_m * 32u + 16u + l16), sub * 16, PASSO);
            const v16i16_m5 b0 = fragmento_lds_m5(lds_w, int(onda_n * 32u + l16), sub * 16, PASSO);
            const v16i16_m5 b1 = fragmento_lds_m5(lds_w, int(onda_n * 32u + 16u + l16), sub * 16, PASSO);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t col_n = n0 + onda_n * 32u + uint32_t(t * 16) + l16;
        if (col_n >= n) continue;
        const float es = esc[col_n];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t lin_m = m0 + onda_m * 32u + uint32_t(f * 16 + 2 * v) + metade;
                if (lin_m >= m) continue;
                const uint64_t idx = uint64_t(lin_m) * n + col_n;
                const float val = acc[f][t][v] * es;
                if (y_f32) {
                    y_f32[idx] = somar ? (y_f32[idx] + val) : val;
                } else if (sqrelu) {
                    y_bf16[idx] = f32_para_bf16(sqrelu_clamp_seguro_m5(val, dimensoes_mistral5::SQRELU_TANH_CLAMP));
                } else if (y_bf16) {
                    y_bf16[idx] = f32_para_bf16(somar ? (bf16_para_f32(y_bf16[idx]) + val) : val);
                }
            }
        }
    }
}

/**
 * Agrupa os `tokens * 10` pares de roteamento MoE por `expert_id` (`0..511`) em 1 CTA (`256` threads) na GPU.
 *
 * @param ids_experts [tokens, 10] int32 experts escolhidos pelo roteador
 * @param cnt_exp [512] uint32 saída contagem de tokens por expert
 * @param off_exp [512] uint32 saída deslocamento inicial de cada expert em `pares_tok`/`pares_slot`
 * @param pares_tok [tokens * 10] uint16 índice do token de cada par agrupado
 * @param pares_slot [tokens * 10] uint8 índice do slot (`0..9`) de cada par agrupado
 * @param tokens quantidade M de tokens (`<= 512`)
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_agrupar_m5(
    const int32_t* __restrict__ ids_experts,
    uint32_t* __restrict__ cnt_exp,
    uint32_t* __restrict__ off_exp,
    uint16_t* __restrict__ pares_tok,
    uint8_t* __restrict__ pares_slot,
    uint32_t tokens
) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t lds_cnt[512];
    __shared__ uint32_t lds_cur[512];

    lds_cnt[tid] = 0u;
    lds_cnt[tid + 256u] = 0u;
    __syncthreads();

    const uint32_t total = tokens * uint32_t(dimensoes_mistral5::TOPK);
    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t e = uint32_t(ids_experts[i]);
        if (e < 512u) atomicAdd(&lds_cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acum = 0u;
        for (uint32_t e = 0u; e < 512u; ++e) {
            const uint32_t c = lds_cnt[e];
            cnt_exp[e] = c;
            off_exp[e] = acum;
            lds_cur[e] = acum;
            acum += c;
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t e = uint32_t(ids_experts[i]);
        if (e < 512u) {
            const uint32_t pos = atomicAdd(&lds_cur[e], 1u);
            pares_tok[pos] = uint16_t(i / uint32_t(dimensoes_mistral5::TOPK));
            pares_slot[pos] = uint8_t(i % uint32_t(dimensoes_mistral5::TOPK));
        }
    }
}

/**
 * Projeção `w1` do Latent MoE agrupada por expert (`768 -> 4096`) lendo cada expert MXFP4 + Delta-E8M0 UMA vez
 * para grupos de até `T_BLK = 8` tokens simultâneos (`0 B/lane` spill, `δ = 0` bit-exato com `moe_latente_w1_delta_m16`).
 *
 * @param u_latente [M, 768] BF16 entrada pós-`down_proj`
 * @param w1_dados [512, 4096, 384] U8 pesos MXFP4
 * @param w1_delta_smem escalas Delta-E8M0
 * @param cnt_exp [512] uint32 quantidade de tokens por expert
 * @param off_exp [512] uint32 offset inicial por expert
 * @param pares_tok [M * 10] uint16 índices de token
 * @param pares_slot [M * 10] uint8 índices de slot (`0..9`)
 * @param h_out [M, 10, 4096] BF16 saída pós-`sqReLU` clamp
 * @param clamp_scale escala do clamp tanh (`16.0f`)
 * @return void
 * @llmdoc Grid: `(4096 / 32, 512)`, Block: `(256)` (`8` waves32 = `32` linhas/CTA). Experts com `cnt == 0` retornam
 *   em 1 instrução; com `cnt > 0`, cada chunk de até 8 tokens lê `w1_dados` e `Delta-E8M0` uma única vez (`8×` reuso!).
 */
__global__ __launch_bounds__(256, 2)
void moe_latente_w1_agrupado_m5(
    const uint16_t* __restrict__ u_latente,
    const uint8_t* __restrict__ w1_dados,
    const uint8_t* __restrict__ w1_delta_smem,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    const uint8_t* __restrict__ pares_slot,
    uint16_t* __restrict__ h_out,
    float clamp_scale
) {
    const uint32_t exp_id = blockIdx.y;
    const uint32_t cnt = cnt_exp[exp_id];
    if (cnt == 0u) return;
    const uint32_t base_off = off_exp[exp_id];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t linha_local = lane >> 3;  // 0..3
    const uint32_t g_lane = lane & 7u;       // 0..7
    const uint32_t linha_base_onda = (blockIdx.x * 8u + onda) * 4u;
    const uint32_t linha = linha_base_onda + linha_local;

    // Carrega e decodifica pesos MXFP4 + escalas Delta-E8M0 UMA única vez para todos os tokens deste expert!
    constexpr uint32_t SB_W1 = dimensoes_mistral5::MOE_W1_SB_POR_BANCO;
    const uint64_t idx_escala_base = (uint64_t(exp_id) * 4096ull + uint64_t(linha_base_onda)) * 24ull;
    const uint32_t w32_0 = uint32_t(idx_escala_base >> 5);
    const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W1, 3>(w1_delta_smem, w32_0);
    uint32_t esc_w[3];
    pf.decodificar_todos(w1_delta_smem, w32_0, lane, esc_w);

    const uint32_t g0 = g_lane;
    const uint32_t g1 = 8u + g_lane;
    const uint32_t g2 = 16u + g_lane;
    auto obter_esc = [&](uint32_t pos_rel) -> float {
        const uint32_t idx_w = pos_rel >> 5;
        const int src_lane = int(pos_rel & 31u);
        const uint32_t e0 = uint32_t(__shfl(int(esc_w[0]), src_lane, 32));
        const uint32_t e1 = uint32_t(__shfl(int(esc_w[1]), src_lane, 32));
        const uint32_t e2 = uint32_t(__shfl(int(esc_w[2]), src_lane, 32));
        return decodificar_e8m0_f16_escala(uint8_t((idx_w == 0u) ? e0 : ((idx_w == 1u) ? e1 : e2)));
    };
    const float esc0 = obter_esc(linha_local * 24u + g0);
    const float esc1 = obter_esc(linha_local * 24u + g1);
    const float esc2 = obter_esc(linha_local * 24u + g2);

    const uint8_t* w_lin = w1_dados + (uint64_t(exp_id) * 4096ull + uint64_t(linha)) * 384ull;
    const uint4 pk0 = carregar_peso_nt(w_lin + g0 * 16u);
    const uint4 pk1 = carregar_peso_nt(w_lin + g1 * 16u);
    const uint4 pk2 = carregar_peso_nt(w_lin + g2 * 16u);

    constexpr uint32_t T_BLK = 8u;
    alignas(16) __shared__ uint32_t lds_u_f16[T_BLK][384];  // 12 KiB

    for (uint32_t p0 = 0u; p0 < cnt; p0 += T_BLK) {
        const uint32_t nt = (cnt - p0 < T_BLK) ? (cnt - p0) : T_BLK;
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t tok = uint32_t(pares_tok[base_off + p0 + ti]);
            const uint32_t* u_pares = reinterpret_cast<const uint32_t*>(u_latente + uint64_t(tok) * 768ull);
            for (uint32_t i = tid; i < 384u; i += 256u) {
                lds_u_f16[ti][i] = par_bf16_para_par_f16(u_pares[i]);
            }
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < nt; ++ti) {
            float acc = dot32_mxfp4_f16_fast(pk0, reinterpret_cast<const uint4*>(lds_u_f16[ti] + g0 * 16u)) * esc0;
            acc = fmaf(dot32_mxfp4_f16_fast(pk1, reinterpret_cast<const uint4*>(lds_u_f16[ti] + g1 * 16u)), esc1, acc);
            acc = fmaf(dot32_mxfp4_f16_fast(pk2, reinterpret_cast<const uint4*>(lds_u_f16[ti] + g2 * 16u)), esc2, acc);
            acc += __shfl_xor(acc, 1, 32);
            acc += __shfl_xor(acc, 2, 32);
            acc += __shfl_xor(acc, 4, 32);
            if (g_lane == 0u) {
                const uint32_t tok = uint32_t(pares_tok[base_off + p0 + ti]);
                const uint32_t slot = uint32_t(pares_slot[base_off + p0 + ti]);
                h_out[(uint64_t(tok) * 10ull + slot) * 4096ull + linha] =
                    f32_para_bf16(sqrelu_clamp_seguro_m5(acc, clamp_scale));
            }
        }
        if (p0 + T_BLK < cnt) __syncthreads();
    }
}

/**
 * Projeção `w2` do Latent MoE agrupada por expert (`4096 -> 768`) lendo `w2_dados` + `Delta-E8M0` UMA única vez por
 * expert para TODOS os tokens atribuídos a ele e gravando saídas parciais `[M, 10, 768]` FP32 (sem `atomicAdd`,
 * preservando ordem determinística `δ = 0` na redução seguinte!).
 *
 * @param h_in [M, 10, 4096] BF16 saída de `w1`
 * @param w2_dados [512, 768, 2048] U8 pesos MXFP4
 * @param w2_delta_smem escalas Delta-E8M0
 * @param cnt_exp [512] uint32 contagem por expert
 * @param off_exp [512] uint32 offset inicial por expert
 * @param pares_tok [M * 10] uint16 tokens
 * @param pares_slot [M * 10] uint8 slots (`0..9`)
 * @param y_parcial_f32 [M, 10, 768] FP32 saída por slot pronta para `moe_latente_reduzir_w2_m5`
 * @return void
 * @llmdoc Grid: `(768 / 8, 512)`, Block: `(256)` (`8` linhas/CTA). Mantém `pk0..pk3` e `esc0..esc3` em registradores
 *   durante o loop sobre `0..cnt-1`: reuso `100%` dos pesos de `w2` em TODOS os tokens do expert (`0 B/lane` spill)!
 */
__global__ __launch_bounds__(256, 2)
void moe_latente_w2_agrupado_m5(
    const uint16_t* __restrict__ h_in,
    const uint8_t* __restrict__ w2_dados,
    const uint8_t* __restrict__ w2_delta_smem,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    const uint8_t* __restrict__ pares_slot,
    float* __restrict__ y_parcial_f32
) {
    const uint32_t exp_id = blockIdx.y;
    const uint32_t cnt = cnt_exp[exp_id];
    if (cnt == 0u) return;
    const uint32_t base_off = off_exp[exp_id];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t linha = blockIdx.x * 8u + onda;
    if (linha >= uint32_t(dimensoes_mistral5::MOE_LATENTE)) return;

    // Carrega e decodifica pesos MXFP4 + escalas Delta-E8M0 de w2 UMA única vez para todo o expert!
    constexpr uint32_t SB_W2 = dimensoes_mistral5::MOE_W2_SB_POR_BANCO;
    const uint64_t idx_esc = (uint64_t(exp_id) * 768ull + uint64_t(linha)) * 128ull;
    const uint32_t w32_0 = uint32_t(idx_esc >> 5);
    const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W2, 4>(w2_delta_smem, w32_0);
    uint32_t esc_w[4];
    pf.decodificar_todos(w2_delta_smem, w32_0, lane, esc_w);
    const float esc0 = decodificar_e8m0_f16_escala(uint8_t(esc_w[0]));
    const float esc1 = decodificar_e8m0_f16_escala(uint8_t(esc_w[1]));
    const float esc2 = decodificar_e8m0_f16_escala(uint8_t(esc_w[2]));
    const float esc3 = decodificar_e8m0_f16_escala(uint8_t(esc_w[3]));

    const uint8_t* w_lin = w2_dados + (uint64_t(exp_id) * 768ull + uint64_t(linha)) * 2048ull;
    const uint4 pk0 = carregar_peso_nt(w_lin + lane * 16u);
    const uint4 pk1 = carregar_peso_nt(w_lin + (32u + lane) * 16u);
    const uint4 pk2 = carregar_peso_nt(w_lin + (64u + lane) * 16u);
    const uint4 pk3 = carregar_peso_nt(w_lin + (96u + lane) * 16u);

    alignas(16) __shared__ uint32_t lds_h_f16[2048];  // 8 KiB

    for (uint32_t p = 0u; p < cnt; ++p) {
        const uint32_t tok = uint32_t(pares_tok[base_off + p]);
        const uint32_t slot = uint32_t(pares_slot[base_off + p]);
        const uint32_t* h_pares = reinterpret_cast<const uint32_t*>(
            h_in + (uint64_t(tok) * 10ull + slot) * 4096ull);
        #pragma unroll 4
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            lds_h_f16[i] = par_bf16_para_par_f16(h_pares[i]);
        }
        __syncthreads();

        float acc = dot32_mxfp4_f16_fast(pk0, reinterpret_cast<const uint4*>(lds_h_f16 + lane * 16u)) * esc0;
        acc = fmaf(dot32_mxfp4_f16_fast(pk1, reinterpret_cast<const uint4*>(lds_h_f16 + (32u + lane) * 16u)), esc1, acc);
        acc = fmaf(dot32_mxfp4_f16_fast(pk2, reinterpret_cast<const uint4*>(lds_h_f16 + (64u + lane) * 16u)), esc2, acc);
        acc = fmaf(dot32_mxfp4_f16_fast(pk3, reinterpret_cast<const uint4*>(lds_h_f16 + (96u + lane) * 16u)), esc3, acc);

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 0u) {
            y_parcial_f32[(uint64_t(tok) * 10ull + slot) * 768ull + linha] = acc;
        }
        if (p + 1u < cnt) __syncthreads();
    }
}

/**
 * Redução determinística `slot = 0..9` de `y_parcial_f32[M, 10, 768]` ponderada por `pesos_experts[M, 10]` em BF16.
 *
 * @param y_parcial_f32 [M, 10, 768] FP32 saídas de `moe_latente_w2_agrupado_m5`
 * @param pesos_experts [M, 10] FP32 pesos normalizados do roteador
 * @param y_latente [M, 768] BF16 saída final
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(3, tokens)`, Block: `(256)` (`3 * 256 = 768`), `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void moe_latente_reduzir_w2_m5(
    const float* __restrict__ y_parcial_f32,
    const float* __restrict__ pesos_experts,
    uint16_t* __restrict__ y_latente,
    uint32_t tokens
) {
    const uint32_t tok = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (tok >= tokens || d >= uint32_t(dimensoes_mistral5::MOE_LATENTE)) return;
    float soma = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < uint32_t(dimensoes_mistral5::TOPK); ++s) {
        soma = fmaf(pesos_experts[uint64_t(tok) * 10ull + s],
                    y_parcial_f32[(uint64_t(tok) * 10ull + s) * 768ull + d], soma);
    }
    y_latente[uint64_t(tok) * 768ull + d] = f32_para_bf16(soma);
}

/**
 * Atenção causal densa MQA `16:1` (`head_dim = 256`, FP8 nativo) em WMMA `16×16×16` para prefill (`pos_base + tokens <= 2048`).
 *
 * @param q_in [M, 16, 256] BF16 consultas do bloco
 * @param tabela_paginas mapa `pagina_logica -> pagina_fisica`
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param saida [M, 16, 256] BF16 saída da atenção
 * @param pos_base posição absoluta do primeiro token do bloco
 * @param tokens quantidade M de tokens do bloco
 * @return void
 * @llmdoc Grid: `((tokens + 1) / 2)`, Block: `(128)` (`4` waves32 = `2` tokens × `2` metades de `128` dims V).
 *   Cada bloco lê `BKV = 16` chaves/valores FP8 UMA vez do pool para `2 × 16 = 32` cabeças Q (`32×` reuso de K/V)
 *   e executa `Q@K^T` e `P@V` em WMMA `16×16×16` com softmax online FP32 e `0 B/lane` spill.
 */
__global__ __launch_bounds__(128, 2)
void dsa_atender_mqa16_fp8_wmma_prefill_m5(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ tabela_paginas,
    const uint8_t* __restrict__ k_fp8_pool,
    const float* __restrict__ k_esc_pool,
    const uint8_t* __restrict__ v_fp8_pool,
    const float* __restrict__ v_esc_pool,
    uint16_t* __restrict__ saida,
    uint32_t pos_base,
    uint32_t tokens
) {
    constexpr uint32_t BKV = 16u;
    constexpr uint32_t D = 256u;
    constexpr uint32_t PASSO_D = 264u;   // 256 + 8 padding
    constexpr uint32_t PASSO_P = 24u;    // 16 + 8 padding
    constexpr float ESCALA_LOG2 = 0.0625f * 1.4426950408889634f;  // (1/sqrt(256)) * log2(e)

    alignas(16) __shared__ uint16_t lds_q[2][16 * PASSO_D];   // 16.5 KiB
    alignas(16) __shared__ uint16_t lds_k[BKV * PASSO_D];     // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_vT[D * PASSO_P];      // 12.0 KiB
    alignas(16) __shared__ uint16_t lds_p[2][16 * PASSO_P];   // 1.5 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;       // 0..3
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t tok_l = onda >> 1;     // 0..1
    const uint32_t d_half = onda & 1u;    // 0 = dims 0..127, 1 = dims 128..255
    const uint32_t t0 = blockIdx.x * 2u;
    const uint32_t t_abs = t0 + tok_l;
    const uint32_t q_pos = pos_base + t_abs;
    const uint32_t comp_max = pos_base + ((t0 + 1u < tokens) ? (t0 + 2u) : (t0 + 1u));

    // Carrega Q[2 tokens, 16 heads, 256] para LDS uma única vez
    for (uint32_t tl = 0u; tl < 2u; ++tl) {
        const uint32_t tg = t0 + tl;
        for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
            const uint32_t h = idx >> 5;
            const uint32_t c8 = (idx & 31u) * 8u;
            uint4* dst = reinterpret_cast<uint4*>(lds_q[tl] + h * PASSO_D + c8);
            if (tg < tokens) {
                *dst = *reinterpret_cast<const uint4*>(q_in + (uint64_t(tg) * 16ull + h) * D + c8);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    float m_max[8];
    float l_sum[8];
    v8f32_m5 acc_o[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        m_max[v] = -1e30f;
        l_sum[v] = 0.0f;
        acc_o[v] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (uint32_t kv0 = 0u; kv0 < comp_max; kv0 += BKV) {
        // Carrega e desquantiza BKV=16 chaves K e valores V^T do pool FP8 para LDS
        for (uint32_t j = 0u; j < BKV; ++j) {
            const uint32_t pos = kv0 + j;
            if (pos < comp_max) {
                const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
                const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(pos & 15u);
                const float ke = k_esc_pool[tok_off];
                const float ve = v_esc_pool[tok_off];
                const uint8_t* kp = k_fp8_pool + tok_off * D;
                const uint8_t* vp = v_fp8_pool + tok_off * D;
                #pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t d = tid + s * 128u;
                    lds_k[j * PASSO_D + d] = f32_para_bf16(megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[d]) * ke);
                    lds_vT[d * PASSO_P + j] = f32_para_bf16(megakernel::f3_qsahc::fp8_e4m3fn_para_f32(vp[d]) * ve);
                }
            } else {
                #pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t d = tid + s * 128u;
                    lds_k[j * PASSO_D + d] = 0u;
                    lds_vT[d * PASSO_P + j] = 0u;
                }
            }
        }
        __syncthreads();

        // 1) Q @ K^T via 16 × WMMA 16×16×16 (l16 = chave j = 0..15, row = cabeça 2*v + metade)
        v8f32_m5 sc = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 4
        for (int sub = 0; sub < 16; ++sub) {
            const v16i16_m5 fq = fragmento_lds_m5(lds_q[tok_l], int(l16), sub * 16, int(PASSO_D));
            const v16i16_m5 fk = fragmento_lds_m5(lds_k, int(l16), sub * 16, int(PASSO_D));
            sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, fk, sc);
        }

        const uint32_t kv_pos = kv0 + l16;
        const bool valido = (t_abs < tokens) && (kv_pos <= q_pos);
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float s_val = valido ? (sc[v] * ESCALA_LOG2) : -1e30f;
            float b_max = s_val;
            b_max = fmaxf(b_max, __shfl_xor(b_max, 8, 32));
            b_max = fmaxf(b_max, __shfl_xor(b_max, 4, 32));
            b_max = fmaxf(b_max, __shfl_xor(b_max, 2, 32));
            b_max = fmaxf(b_max, __shfl_xor(b_max, 1, 32));

            const float novo_m = fmaxf(m_max[v], b_max);
            const float alpha = (m_max[v] > -1e29f) ? exp2f(m_max[v] - novo_m) : 0.0f;
            const float p_val = valido ? exp2f(s_val - novo_m) : 0.0f;
            float b_sum = p_val;
            b_sum += __shfl_xor(b_sum, 8, 32);
            b_sum += __shfl_xor(b_sum, 4, 32);
            b_sum += __shfl_xor(b_sum, 2, 32);
            b_sum += __shfl_xor(b_sum, 1, 32);

            #pragma unroll
            for (int c = 0; c < 8; ++c) acc_o[c][v] *= alpha;
            l_sum[v] = fmaf(l_sum[v], alpha, b_sum);
            m_max[v] = novo_m;

            if (d_half == 0u) {
                lds_p[tok_l][(2u * uint32_t(v) + metade) * PASSO_P + l16] = f32_para_bf16(p_val);
            }
        }
        __syncthreads();

        // 2) P @ V via 8 × WMMA 16×16×16 (d_half=0 faz dims 0..127, d_half=1 faz dims 128..255)
        const v16i16_m5 fp = fragmento_lds_m5(lds_p[tok_l], int(l16), 0, int(PASSO_P));
        const uint32_t d_base = d_half * 128u;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const v16i16_m5 fv = fragmento_lds_m5(lds_vT, int(d_base + uint32_t(c * 16) + l16), 0, int(PASSO_P));
            acc_o[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv, acc_o[c]);
        }
        __syncthreads();
    }

    if (t_abs >= tokens) return;
    const uint32_t d_base = d_half * 128u;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t h = 2u * uint32_t(v) + metade;
        const float inv_l = (l_sum[v] > 0.0f) ? (1.0f / l_sum[v]) : 0.0f;
        uint16_t* dst = saida + (uint64_t(t_abs) * 16ull + h) * D + d_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[uint32_t(c * 16) + l16] = f32_para_bf16(acc_o[c][v] * inv_l);
        }
    }
}

/** Converte float IEEE-754 em chave uint32 ordenável (NaN mapeia para 0u; idêntico a `float_para_ordenavel_u32`). */
__device__ __forceinline__ uint32_t float_para_ordenavel_u32_m5(float v) {
    if (isnan(v)) return 0u;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/**
 * Pontua em lote até `sub_m` tokens do Lightning Indexer DSA (`4` cabeças × `128` dims FP8) reutilizando cada chave
 * `idx_k` FP8 para até `8` tokens no mesmo CTA (`8×` menos tráfego DRAM, `δ = 0` bit-exato com `dsa_indexador_pontuar_m16`).
 *
 * @param idx_q [sub_m, 4, 128] BF16 consultas do indexador para os tokens do sub-lote
 * @param idx_pesos [sub_m, 4] BF16 pesos aprendidos por cabeça
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param idx_k_fp8_pool pool `idx_k` FP8
 * @param idx_k_esc_pool pool escalas `idx_k`
 * @param pontuacoes [sub_m, stride_scores] FP32 saída por token do sub-lote
 * @param pos_base posição absoluta do token `ti = 0` no sub-lote
 * @param sub_m quantidade de tokens no sub-lote (`1..64`)
 * @param stride_scores largura de cada linha de `pontuacoes` (`>= pos_base + sub_m`)
 * @return void
 * @llmdoc Grid: `((comp_max + 7) / 8, (sub_m + 7) / 8)`, Block: `(256)` (`8` waves32 = `8` posições `s` por CTA,
 *   cada onda carrega `k_s` uma vez e avalia até `8` tokens em série). `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void dsa_indexador_pontuar_lote_m5(
    const uint16_t* __restrict__ idx_q,
    const uint16_t* __restrict__ idx_pesos,
    const int32_t* __restrict__ tabela_paginas,
    const uint8_t* __restrict__ idx_k_fp8_pool,
    const float* __restrict__ idx_k_esc_pool,
    float* __restrict__ pontuacoes,
    uint32_t pos_base,
    uint32_t sub_m,
    uint32_t stride_scores
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t pos = blockIdx.x * 8u + onda;
    const uint32_t t0 = blockIdx.y * 8u;
    const uint32_t t_fim = (t0 + 8u < sub_m) ? (t0 + 8u) : sub_m;
    const uint32_t comp_max_bloco = pos_base + t_fim;
    if (pos >= comp_max_bloco) return;

    const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
    const uint32_t slot = pos & 15u;
    const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(slot);
    const uint8_t* kp = idx_k_fp8_pool + tok_off * 128ull + lane * 4u;
    const float k_esc = idx_k_esc_pool[tok_off];

    const float k0 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[0]) * k_esc;
    const float k1 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[1]) * k_esc;
    const float k2 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[2]) * k_esc;
    const float k3 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[3]) * k_esc;

    for (uint32_t ti = t0; ti < t_fim; ++ti) {
        const uint32_t comp = pos_base + ti + 1u;
        if (comp <= uint32_t(dimensoes_mistral5::DSA_TOPK) || pos >= comp) continue;
        const uint16_t* q_tok = idx_q + uint64_t(ti) * dimensoes_mistral5::DSA_IDX_DIM_Q;
        const uint16_t* w_tok = idx_pesos + uint64_t(ti) * dimensoes_mistral5::DSA_IDX_CABECAS;
        float total = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint16_t* qj = q_tok + j * 128u + lane * 4u;
            float dot = fmaf(bf16_para_f32(qj[0]), k0,
                        fmaf(bf16_para_f32(qj[1]), k1,
                        fmaf(bf16_para_f32(qj[2]), k2, bf16_para_f32(qj[3]) * k3)));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor(dot, off, 32);
            const float relu = (dot > 0.0f || isnan(dot)) ? dot : 0.0f;
            total = fmaf(bf16_para_f32(w_tok[j]), relu, total);
        }
        if (lane == 0u) pontuacoes[uint64_t(ti) * stride_scores + pos] = total;
    }
}

/**
 * Seleciona em paralelo (1 CTA por token do sub-lote) os `2048` maiores escores do Lightning Indexer DSA via Radix
 * Select determinístico `O(comprimento)` (`δ = 0` bit-exato com `mistral5_dsa_topk_selecionar_m16`).
 *
 * @param pontuacoes [sub_m, stride_scores] FP32 escores por token
 * @param indices_out [sub_m, 2048] int32 posições selecionadas por token
 * @param pos_base posição absoluta do token `ti = 0`
 * @param sub_m quantidade de tokens no sub-lote
 * @param stride_scores largura de linha em `pontuacoes`
 * @return void
 * @llmdoc Grid: `(sub_m)`, Block: `(256)`, `0 B/lane` spill. Tokens com `comp <= 2048` retornam imediatamente.
 */
__global__ __launch_bounds__(256, 4)
void mistral5_dsa_topk_selecionar_lote_m5(
    const float* __restrict__ pontuacoes,
    int32_t* __restrict__ indices_out,
    uint32_t pos_base,
    uint32_t sub_m,
    uint32_t stride_scores
) {
    const uint32_t ti = blockIdx.x;
    if (ti >= sub_m) return;
    constexpr uint32_t K_SEL = uint32_t(dimensoes_mistral5::DSA_TOPK);
    const uint32_t comprimento = pos_base + ti + 1u;
    if (comprimento <= K_SEL) return;

    const float* sc = pontuacoes + uint64_t(ti) * stride_scores;
    int32_t* out = indices_out + uint64_t(ti) * K_SEL;
    const uint32_t tid = threadIdx.x;

    __shared__ uint32_t lds_hist[256];
    __shared__ uint32_t lds_prefixo;
    __shared__ uint32_t lds_faltam;
    __shared__ uint32_t lds_gravados;
    __shared__ uint32_t lds_ondas[8];
    __shared__ uint32_t lds_nao_finito;

    if (tid == 0u) {
        lds_prefixo = 0u;
        lds_faltam = K_SEL;
        lds_gravados = 0u;
        lds_nao_finito = 0u;
    }
    __syncthreads();

    uint32_t mascara_acima = 0u;
    for (int passo = 0; passo < 4; ++passo) {
        const uint32_t shift = uint32_t(24 - passo * 8);
        const uint32_t pref = lds_prefixo;
        lds_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < comprimento; i += 256u) {
            const float v = sc[i];
            if (passo == 0 && !isfinite(v)) atomicOr(&lds_nao_finito, 1u);
            const uint32_t chave = float_para_ordenavel_u32_m5(v);
            if ((chave & mascara_acima) == pref) {
                const uint32_t balde = (chave >> shift) & 0xFFu;
                atomicAdd(&lds_hist[balde], 1u);
            }
        }
        __syncthreads();

        if (passo == 0 && lds_nao_finito != 0u) {
            if (tid == 0u) out[0] = -1;
            return;
        }

        if (tid == 0u) {
            uint32_t acum = 0u;
            uint32_t escolhido = 0u;
            const uint32_t alvo = lds_faltam;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = lds_hist[b];
                if (acum + cnt >= alvo) {
                    escolhido = uint32_t(b);
                    lds_faltam = alvo - acum;
                    break;
                }
                acum += cnt;
            }
            lds_prefixo = pref | (escolhido << shift);
        }
        mascara_acima |= (0xFFu << shift);
        __syncthreads();
    }

    const uint32_t chave_corte = lds_prefixo;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    for (uint32_t base = 0u; base < comprimento; base += 256u) {
        const uint32_t idx = base + tid;
        const bool maior = (idx < comprimento) && (float_para_ordenavel_u32_m5(sc[idx]) > chave_corte);
        const uint64_t masc = __ballot(maior);
        const uint32_t m32 = uint32_t(masc);
        const uint32_t masc_antes = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        const uint32_t rank_lane = uint32_t(__popc(m32 & masc_antes));
        const uint32_t cnt_onda = uint32_t(__popc(m32));
        if (lane == 0u) lds_ondas[onda] = cnt_onda;
        __syncthreads();
        const uint32_t base_grav = lds_gravados;
        uint32_t pref_onda = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < onda) pref_onda += lds_ondas[w];
        }
        if (maior) {
            const uint32_t pos = base_grav + pref_onda + rank_lane;
            if (pos < K_SEL) out[pos] = int32_t(idx);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot_bloco = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot_bloco += lds_ondas[w];
            lds_gravados = base_grav + tot_bloco;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t pos = lds_gravados;
        for (uint32_t i = 0u; i < comprimento && pos < K_SEL; ++i) {
            if (float_para_ordenavel_u32_m5(sc[i]) == chave_corte) {
                out[pos++] = int32_t(i);
            }
        }
    }
}

/**
 * Atenção esparsa MQA `16:1` (`head_dim = 256`, FP8) em WMMA `16×16×16` em lote para `sub_m` tokens simultâneos
 * (contexto > 2048): `1` CTA por token (`64` threads = `2` waves32) saturando todas as 40 CUs (`0 B/lane` spill).
 *
 * @param q_in [sub_m, 16, 256] BF16 consultas dos tokens do sub-lote
 * @param tabela_paginas mapa de páginas físicas
 * @param indices_lote [sub_m, 2048] int32 posições selecionadas por token (usado apenas quando `comp > 2048`)
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param saida [sub_m, 16, 256] BF16 saída
 * @param pos_base posição absoluta do token `ti = 0`
 * @param sub_m quantidade de tokens no sub-lote
 * @return void
 * @llmdoc Grid: `(sub_m)`, Block: `(64)`, `29 KiB` LDS, `0 B/lane` spill. Elimina lançamentos seriais `dim3(1)`.
 */
__global__ __launch_bounds__(64, 4)
void dsa_atender_mqa16_fp8_wmma_esparso_lote_m5(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ tabela_paginas,
    const int32_t* __restrict__ indices_lote,
    const uint8_t* __restrict__ k_fp8_pool,
    const float* __restrict__ k_esc_pool,
    const uint8_t* __restrict__ v_fp8_pool,
    const float* __restrict__ v_esc_pool,
    uint16_t* __restrict__ saida,
    uint32_t pos_base,
    uint32_t sub_m
) {
    const uint32_t ti = blockIdx.x;
    if (ti >= sub_m) return;

    constexpr uint32_t BKV = 16u;
    constexpr uint32_t D = 256u;
    constexpr uint32_t PASSO_D = 264u;
    constexpr uint32_t PASSO_P = 24u;
    constexpr uint32_t K_TOPK = uint32_t(dimensoes_mistral5::DSA_TOPK);
    constexpr float ESCALA_LOG2 = 0.0625f * 1.4426950408889634f;

    const uint32_t comp = pos_base + ti + 1u;
    const uint32_t n_sel = (comp < K_TOPK) ? comp : K_TOPK;
    const int32_t* indices_sel = (comp > K_TOPK) ? (indices_lote + uint64_t(ti) * K_TOPK) : nullptr;
    const uint16_t* q_tok = q_in + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q);
    uint16_t* out_tok = saida + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q);
    if (indices_sel != nullptr && indices_sel[0] < 0) {
        for (uint32_t idx = threadIdx.x; idx < 16u * D; idx += 64u) out_tok[idx] = 0x7FC0u;
        return;
    }

    alignas(16) __shared__ uint16_t lds_q[16 * PASSO_D];      // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_k[BKV * PASSO_D];     // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_vT[D * PASSO_P];      // 12.0 KiB
    alignas(16) __shared__ uint16_t lds_p[16 * PASSO_P];      // 0.75 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t d_half = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;

    for (uint32_t idx = tid; idx < 16u * 32u; idx += 64u) {
        const uint32_t h = idx >> 5;
        const uint32_t c8 = (idx & 31u) * 8u;
        *reinterpret_cast<uint4*>(lds_q + h * PASSO_D + c8) =
            *reinterpret_cast<const uint4*>(q_tok + uint64_t(h) * D + c8);
    }
    __syncthreads();

    float m_max[8];
    float l_sum[8];
    v8f32_m5 acc_o[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        m_max[v] = -1e30f;
        l_sum[v] = 0.0f;
        acc_o[v] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (uint32_t i0 = 0u; i0 < n_sel; i0 += BKV) {
        for (uint32_t j = 0u; j < BKV; ++j) {
            const uint32_t ii = i0 + j;
            if (ii < n_sel) {
                const uint32_t pos = indices_sel ? uint32_t(indices_sel[ii]) : ii;
                const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
                const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(pos & 15u);
                const float ke = k_esc_pool[tok_off];
                const float ve = v_esc_pool[tok_off];
                const uint8_t* kp = k_fp8_pool + tok_off * D;
                const uint8_t* vp = v_fp8_pool + tok_off * D;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t d = tid + s * 64u;
                    lds_k[j * PASSO_D + d] = f32_para_bf16(megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[d]) * ke);
                    lds_vT[d * PASSO_P + j] = f32_para_bf16(megakernel::f3_qsahc::fp8_e4m3fn_para_f32(vp[d]) * ve);
                }
            } else {
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t d = tid + s * 64u;
                    lds_k[j * PASSO_D + d] = 0u;
                    lds_vT[d * PASSO_P + j] = 0u;
                }
            }
        }
        __syncthreads();

        v8f32_m5 sc = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 4
        for (int sub = 0; sub < 16; ++sub) {
            const v16i16_m5 fq = fragmento_lds_m5(lds_q, int(l16), sub * 16, int(PASSO_D));
            const v16i16_m5 fk = fragmento_lds_m5(lds_k, int(l16), sub * 16, int(PASSO_D));
            sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, fk, sc);
        }

        const bool valido = (i0 + l16) < n_sel;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float s_val = valido ? (sc[v] * ESCALA_LOG2) : -1e30f;
            float b_max = s_val;
            b_max = fmaxf(b_max, __shfl_xor(b_max, 8, 32));
            b_max = fmaxf(b_max, __shfl_xor(b_max, 4, 32));
            b_max = fmaxf(b_max, __shfl_xor(b_max, 2, 32));
            b_max = fmaxf(b_max, __shfl_xor(b_max, 1, 32));

            const float novo_m = fmaxf(m_max[v], b_max);
            const float alpha = (m_max[v] > -1e29f) ? exp2f(m_max[v] - novo_m) : 0.0f;
            const float p_val = valido ? exp2f(s_val - novo_m) : 0.0f;
            float b_sum = p_val;
            b_sum += __shfl_xor(b_sum, 8, 32);
            b_sum += __shfl_xor(b_sum, 4, 32);
            b_sum += __shfl_xor(b_sum, 2, 32);
            b_sum += __shfl_xor(b_sum, 1, 32);

            #pragma unroll
            for (int c = 0; c < 8; ++c) acc_o[c][v] *= alpha;
            l_sum[v] = fmaf(l_sum[v], alpha, b_sum);
            m_max[v] = novo_m;

            if (d_half == 0u) {
                lds_p[(2u * uint32_t(v) + metade) * PASSO_P + l16] = f32_para_bf16(p_val);
            }
        }
        __syncthreads();

        const v16i16_m5 fp = fragmento_lds_m5(lds_p, int(l16), 0, int(PASSO_P));
        const uint32_t d_base = d_half * 128u;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const v16i16_m5 fv = fragmento_lds_m5(lds_vT, int(d_base + uint32_t(c * 16) + l16), 0, int(PASSO_P));
            acc_o[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv, acc_o[c]);
        }
        __syncthreads();
    }

    const uint32_t d_base = d_half * 128u;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t h = 2u * uint32_t(v) + metade;
        const float inv_l = (l_sum[v] > 0.0f) ? (1.0f / l_sum[v]) : 0.0f;
        uint16_t* dst = out_tok + uint64_t(h) * D + d_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[uint32_t(c * 16) + l16] = f32_para_bf16(acc_o[c][v] * inv_l);
        }
    }
}

}  // namespace megakernel::mistral5
