/**
 * Kernels nativos `gfx1151` para o mixer DSA Sparse-MQA do Mistral 5 Nano (`16:1`, `d=256`, `NoPE`, `topk=2048`, FP8).
 *
 * Responsabilidades:
 * - preparar e gravar `K` e `V` diretamente em OCP FP8 E4M3FN (+ escalas FP32) nas páginas físicas da vaga
 *   (`ROPE_DIM = 0`, zero cálculo trigonométrico) e `indexer_k` em FP8 pós-`k_norm` (LayerNorm).
 *
 * O indexador, a seleção e a atenção ficam em `prefill_wmma_m5.h`.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Reutiliza `f32_para_fp8_e4m3fn` de `f3_qsahc/kv_fp8_e4m3fn.h`. Cada página física armazena `16` tokens
 *   (`256 B` K FP8 + `256 B` V FP8 + `128 B` idx_k FP8 + 3 escalas FP32).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "../f3_qsahc/kv_fp8_e4m3fn.h"
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/**
 * Quantiza `K[256]`, `V[256]` (NoPE) e `idx_k[128]` (pós LayerNorm `k_norm`) em FP8 E4M3FN e grava na página física.
 *
 * @param k_bruto [M, 256] BF16 chave MQA
 * @param v_bruto [M, 256] BF16 valor MQA
 * @param idx_k_bruto [M, 128] BF16 chave bruta do indexador (`indexer.wk`)
 * @param idx_knorm_w [128] BF16 peso da LayerNorm `k_norm`
 * @param idx_knorm_b [128] BF16 viés da LayerNorm `k_norm`
 * @param tabela_paginas mapa `pagina_logica -> pagina_fisica` da vaga (16 tokens/página)
 * @param k_fp8_pool [num_paginas, 16, 256] U8 FP8 E4M3FN
 * @param k_esc_pool [num_paginas, 16] FP32 escala por token
 * @param v_fp8_pool [num_paginas, 16, 256] U8 FP8 E4M3FN
 * @param v_esc_pool [num_paginas, 16] FP32 escala por token
 * @param idx_k_fp8_pool [num_paginas, 16, 128] U8 FP8 E4M3FN
 * @param idx_k_esc_pool [num_paginas, 16] FP32 escala por token
 * @param pos_inicial posição absoluta do primeiro token deste passo/bloco
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (8 waves32). Detecção de NaN/Inf via `__any(!isfinite)` preserva fail-loud
 *   gravando escala NaN (mesmo contrato de `qsahc_device.h`).
 */
__global__ __launch_bounds__(256, 8)
void dsa_preparar_fp8_m16(
    const uint16_t* __restrict__ k_bruto,
    const uint16_t* __restrict__ v_bruto,
    const uint16_t* __restrict__ idx_k_bruto,
    const uint16_t* __restrict__ idx_knorm_w,
    const uint16_t* __restrict__ idx_knorm_b,
    const int32_t* __restrict__ tabela_paginas,
    uint8_t* __restrict__ k_fp8_pool,
    float* __restrict__ k_esc_pool,
    uint8_t* __restrict__ v_fp8_pool,
    float* __restrict__ v_esc_pool,
    uint8_t* __restrict__ idx_k_fp8_pool,
    float* __restrict__ idx_k_esc_pool,
    uint32_t pos_inicial,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint32_t pos = pos_inicial + t;
    const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
    const uint32_t slot = pos & 15u;
    const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(slot);

    __shared__ float lds_max[8];
    __shared__ float lds_aux[8];

    // 1) K [256] -> FP8 E4M3FN
    const float kv = bf16_para_f32(k_bruto[uint64_t(t) * 256u + tid]);
    float amax = fabsf(kv);
    const int k_nfin_onda = __any(!isfinite(kv));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    if (lane == 0u) { lds_max[onda] = amax; lds_aux[onda] = k_nfin_onda ? 1.0f : 0.0f; }
    __syncthreads();
    if (onda == 0u) {
        float m = (lane < 8u) ? lds_max[lane] : 0.0f;
        float nf = (lane < 8u) ? lds_aux[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) { m = fmaxf(m, __shfl_xor(m, off, 32)); nf = fmaxf(nf, __shfl_xor(nf, off, 32)); }
        if (lane == 0u) {
            const float esc = (nf > 0.0f) ? nanf("") : fmaxf(m / megakernel::f3_qsahc::FP8_E4M3FN_MAX_FINITO, 1e-12f);
            lds_max[0] = esc;
            k_esc_pool[tok_off] = esc;
        }
    }
    __syncthreads();
    const float esc_k = lds_max[0];
    k_fp8_pool[tok_off * 256ull + tid] = megakernel::f3_qsahc::f32_para_fp8_e4m3fn(kv / esc_k);
    __syncthreads();

    // 2) V [256] -> FP8 E4M3FN
    const float vv = bf16_para_f32(v_bruto[uint64_t(t) * 256u + tid]);
    amax = fabsf(vv);
    const int v_nfin_onda = __any(!isfinite(vv));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    if (lane == 0u) { lds_max[onda] = amax; lds_aux[onda] = v_nfin_onda ? 1.0f : 0.0f; }
    __syncthreads();
    if (onda == 0u) {
        float m = (lane < 8u) ? lds_max[lane] : 0.0f;
        float nf = (lane < 8u) ? lds_aux[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) { m = fmaxf(m, __shfl_xor(m, off, 32)); nf = fmaxf(nf, __shfl_xor(nf, off, 32)); }
        if (lane == 0u) {
            const float esc = (nf > 0.0f) ? nanf("") : fmaxf(m / megakernel::f3_qsahc::FP8_E4M3FN_MAX_FINITO, 1e-12f);
            lds_max[0] = esc;
            v_esc_pool[tok_off] = esc;
        }
    }
    __syncthreads();
    const float esc_v = lds_max[0];
    v_fp8_pool[tok_off * 256ull + tid] = megakernel::f3_qsahc::f32_para_fp8_e4m3fn(vv / esc_v);
    __syncthreads();

    // 3) indexer_k [128] -> LayerNorm (k_norm) -> FP8 E4M3FN (barreiras convergentes para todas as 256 threads)
    float ik = 0.0f;
    int ik_nfin_onda = 0;
    if (tid < 128u) {
        ik = bf16_para_f32(idx_k_bruto[uint64_t(t) * 128u + tid]);
        ik_nfin_onda = __any(!isfinite(ik));
        float s1 = ik;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) s1 += __shfl_xor(s1, off, 32);
        if (lane == 0u) lds_aux[onda] = s1;
    }
    __syncthreads();

    float dif = 0.0f;
    if (tid < 128u) {
        const float media = (lds_aux[0] + lds_aux[1] + lds_aux[2] + lds_aux[3]) * (1.0f / 128.0f);
        dif = ik - media;
        float s2 = dif * dif;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
        if (lane == 0u) lds_max[onda] = s2;
    }
    __syncthreads();

    float norm_k = 0.0f;
    if (tid < 128u) {
        const float var = (lds_max[0] + lds_max[1] + lds_max[2] + lds_max[3]) * (1.0f / 128.0f);
        norm_k = dif * rsqrtf(var + dimensoes_mistral5::DSA_IDX_NORM_EPS)
            * bf16_para_f32(idx_knorm_w[tid]) + bf16_para_f32(idx_knorm_b[tid]);
        const int nk_nfin_onda = __any(!isfinite(norm_k)) | ik_nfin_onda;
        float imax = fabsf(norm_k);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) imax = fmaxf(imax, __shfl_xor(imax, off, 32));
        if (lane == 0u) {
            lds_aux[onda] = imax;
            lds_aux[4u + onda] = nk_nfin_onda ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    if (tid < 128u) {
        const float nf_i = fmaxf(fmaxf(lds_aux[4], lds_aux[5]), fmaxf(lds_aux[6], lds_aux[7]));
        const float imax_tot = fmaxf(fmaxf(lds_aux[0], lds_aux[1]), fmaxf(lds_aux[2], lds_aux[3]));
        const float esc_i = (nf_i > 0.0f)
            ? nanf("")
            : fmaxf(imax_tot / megakernel::f3_qsahc::FP8_E4M3FN_MAX_FINITO, 1e-12f);
        if (tid == 0u) idx_k_esc_pool[tok_off] = esc_i;
        idx_k_fp8_pool[tok_off * 128ull + tid] = megakernel::f3_qsahc::f32_para_fp8_e4m3fn(norm_k / esc_i);
    }
}

}  // namespace megakernel::mistral5
