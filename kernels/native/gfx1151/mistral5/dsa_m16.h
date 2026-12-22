/**
 * Kernels nativos `gfx1151` para o mixer DSA Sparse-MQA do Mistral 5 Nano (`16:1`, `d=256`, `NoPE`, `topk=2048`, FP8).
 *
 * Responsabilidades:
 * - preparar e gravar `K` e `V` diretamente em OCP FP8 E4M3FN (+ escalas FP32) nas páginas físicas do pool
 *   compartilhado (`ROPE_DIM = 0`, zero cálculo trigonométrico) e `indexer_k` em FP8 pós-`k_norm` (LayerNorm);
 * - pontuar posições do contexto pelo Lightning Indexer (`4` cabeças × `128` dims FP8 + `weights_proj[4]` + `ReLU`);
 * - executar a atenção esparsa MQA `16:1` sobre os até `2048` índices selecionados, desquantizando `K`/`V` FP8
 *   inline via `kv_fp8_e4m3fn.h` com `0 B/lane` de spill e softmax online FP32.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Reutiliza integralmente `f32_para_fp8_e4m3fn` e `fp8_e4m3fn_para_f32` de `f3_qsahc/kv_fp8_e4m3fn.h`.
 *   Cada página física armazena `16` tokens (`256 B` K FP8 + `256 B` V FP8 + `128 B` idx_k FP8 + 3 escalas FP32),
 *   encaixando diretamente no `GerenciadorPoolPaginasQSA` e no `ArvorePrefixoRadixHIP` com compartilhamento zero-copy.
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

/**
 * Pontua as posições `[0 .. comprimento)` pelo Lightning Indexer DSA (`4` cabeças × `128` dims FP8 + `weights_proj`).
 *
 * @param idx_q [4, 128] BF16 consultas do indexador para o token atual
 * @param idx_pesos [4] BF16 pesos aprendidos por cabeça (`indexer.weights_proj`)
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param idx_k_fp8_pool [num_paginas, 16, 128] U8 chaves FP8
 * @param idx_k_esc_pool [num_paginas, 16] FP32 escalas
 * @param pontuacoes [comprimento] FP32 saída `sum_j w_j * ReLU(q_j . k_s)`
 * @param comprimento número de tokens válidos no contexto
 * @return void
 * @llmdoc Grid: `((comprimento + 7) / 8)`, Block: `(256)` (`8` waves32; 1 wave32 por posição `s`, cada lane lê
 *   4 elementos de `k_s` FP8 e acumula as 4 cabeças `q` em registradores — 0 B/lane spill).
 */
__global__ __launch_bounds__(256, 8)
void dsa_indexador_pontuar_m16(
    const uint16_t* __restrict__ idx_q,
    const uint16_t* __restrict__ idx_pesos,
    const int32_t* __restrict__ tabela_paginas,
    const uint8_t* __restrict__ idx_k_fp8_pool,
    const float* __restrict__ idx_k_esc_pool,
    float* __restrict__ pontuacoes,
    uint32_t comprimento
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t pos = blockIdx.x * 8u + onda;
    if (pos >= comprimento) return;

    const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
    const uint32_t slot = pos & 15u;
    const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(slot);
    const uint8_t* kp = idx_k_fp8_pool + tok_off * 128ull + lane * 4u;
    const float k_esc = idx_k_esc_pool[tok_off];

    float k0 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[0]) * k_esc;
    float k1 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[1]) * k_esc;
    float k2 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[2]) * k_esc;
    float k3 = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(kp[3]) * k_esc;

    float total = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint16_t* qj = idx_q + j * 128u + lane * 4u;
        float dot = fmaf(bf16_para_f32(qj[0]), k0,
                    fmaf(bf16_para_f32(qj[1]), k1,
                    fmaf(bf16_para_f32(qj[2]), k2, bf16_para_f32(qj[3]) * k3)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float relu = (dot > 0.0f || isnan(dot)) ? dot : 0.0f;
        total = fmaf(bf16_para_f32(idx_pesos[j]), relu, total);
    }
    if (lane == 0u) pontuacoes[pos] = total;
}

/**
 * Atenção esparsa MQA `16:1` (`head_dim = 256`, NoPE, FP8 nativo) sobre `n_sel` posições selecionadas (`<= 2048`).
 *
 * @param q_in [M, 16, 256] BF16 consultas das 16 cabeças Q de cada token
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param indices_sel [M, 2048] int32 posições absolutas selecionadas por token (ou nullptr para atenção densa
 *   `0..n_sel-1`, só com `M = 1`)
 * @param k_fp8_pool [num_paginas, 16, 256] U8 chaves FP8
 * @param k_esc_pool [num_paginas, 16] FP32 escalas K
 * @param v_fp8_pool [num_paginas, 16, 256] U8 valores FP8
 * @param v_esc_pool [num_paginas, 16] FP32 escalas V
 * @param saida [M, 16, 256] BF16 saída concatenada pronta para `wo`
 * @param n_sel quantidade de chaves atendidas por token (`min(comprimento, 2048)`, igual para os `M` tokens)
 * @return void
 * @llmdoc Grid: `(16, M)` (1 CTA = 1 cabeça Q de 1 token, todos em paralelo), Block: `(256)` (`8` waves32; cada thread
 *   retém 1 dimensão `d` de `0..255` em FP32 com softmax online!). Como cada thread segura apenas `q_reg` + `acc_o`
 *   + `m_max` + `l_sum`, o kernel usa ~`32 VGPRs`, `0 B/lane` spill e escala até `2048` posições em ~`40 µs`.
 */
__global__ __launch_bounds__(256, 8)
void dsa_atender_mqa16_fp8_m16(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ tabela_paginas,
    const int32_t* __restrict__ indices_sel,
    const uint8_t* __restrict__ k_fp8_pool,
    const float* __restrict__ k_esc_pool,
    const uint8_t* __restrict__ v_fp8_pool,
    const float* __restrict__ v_esc_pool,
    uint16_t* __restrict__ saida,
    uint32_t n_sel
) {
    const uint32_t h = blockIdx.x;
    if (h >= uint32_t(dimensoes_mistral5::DSA_CABECAS_Q)) return;
    const uint32_t token = blockIdx.y;
    q_in += uint64_t(token) * uint64_t(dimensoes_mistral5::DSA_DIM_Q);
    saida += uint64_t(token) * uint64_t(dimensoes_mistral5::DSA_DIM_Q);
    if (indices_sel) indices_sel += uint64_t(token) * uint64_t(dimensoes_mistral5::DSA_TOPK);
    const uint32_t tid = threadIdx.x;  // d = 0..255
    if (indices_sel != nullptr && indices_sel[0] < 0) {
        saida[h * 256u + tid] = 0x7FC0u;
        return;
    }
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    constexpr float ESCALA_ATT = 0.0625f;  // 1 / sqrt(256)
    const float q_val = bf16_para_f32(q_in[h * 256u + tid]) * ESCALA_ATT;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;
    __shared__ float lds_dot[8];

    for (uint32_t i = 0; i < n_sel; ++i) {
        const uint32_t pos = indices_sel ? uint32_t(indices_sel[i]) : i;
        const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
        const uint32_t slot = pos & 15u;
        const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(slot);

        const float k_val = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(k_fp8_pool[tok_off * 256ull + tid])
            * k_esc_pool[tok_off];
        float prod = q_val * k_val;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) prod += __shfl_xor(prod, off, 32);
        if (lane == 0u) lds_dot[onda] = prod;
        __syncthreads();
        if (onda == 0u) {
            float s = (lane < 8u) ? lds_dot[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) s += __shfl_xor(s, off, 32);
            if (lane == 0u) lds_dot[0] = s;
        }
        __syncthreads();
        const float score = lds_dot[0];
        __syncthreads();

        const float novo_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - novo_m);
        const float p = expf(score - novo_m);
        const float v_val = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(v_fp8_pool[tok_off * 256ull + tid])
            * v_esc_pool[tok_off];
        acc_o = fmaf(acc_o, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = novo_m;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    saida[h * 256u + tid] = f32_para_bf16(acc_o * inv_l);
}

/**
 * Variante capturável em `hipGraph_t` de `dsa_preparar_fp8_m16` lendo `pos_inicial` de um ponteiro device `pos_dev`.
 *
 * @param k_bruto [M, 256] BF16 chave MQA
 * @param v_bruto [M, 256] BF16 valor MQA
 * @param idx_k_bruto [M, 128] BF16 chave bruta do indexador
 * @param idx_knorm_w [128] BF16 peso LayerNorm `k_norm`
 * @param idx_knorm_b [128] BF16 viés LayerNorm `k_norm`
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param idx_k_fp8_pool pool idx_k FP8
 * @param idx_k_esc_pool pool escalas idx_k
 * @param pos_dev [1] uint32 ponteiro device com `pos_inicial` (atualizado via 4 B H2D antes de `hipGraphLaunch`)
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill. Permite capturar todo o tronco de 44 blocos em 1 grafo HIP.
 */
__global__ __launch_bounds__(256, 8)
void dsa_preparar_fp8_dev_m16(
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
    const uint32_t* __restrict__ pos_dev,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint32_t pos = pos_dev[0] + t;
    const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
    const uint32_t slot = pos & 15u;
    const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(slot);

    __shared__ float lds_max[8];
    __shared__ float lds_aux[8];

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
    k_fp8_pool[tok_off * 256ull + tid] = megakernel::f3_qsahc::f32_para_fp8_e4m3fn(kv / lds_max[0]);
    __syncthreads();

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
    v_fp8_pool[tok_off * 256ull + tid] = megakernel::f3_qsahc::f32_para_fp8_e4m3fn(vv / lds_max[0]);
    __syncthreads();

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

/**
 * Variante em lote e capturável em `hipGraph_t` de `dsa_atender_mqa16_fp8_m16` para `pos_base + tokens <= 2048`
 * (atenção causal densa lendo `pos_base` de `pos_dev[0]` e processando `tokens` em `blockIdx.y`).
 *
 * @param q_in [M, 16, 256] BF16 consultas
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param saida [M, 16, 256] BF16 saída concatenada
 * @param pos_dev [1] uint32 ponteiro device com `pos_base`
 * @param tokens quantidade M de tokens no passo (`1..4`)
 * @return void
 * @llmdoc Grid: `(16, tokens)`, Block: `(256)`, `0 B/lane` spill. Bit-idêntica (`δ = 0`) à chamada token a token.
 */
__global__ __launch_bounds__(256, 8)
void dsa_atender_mqa16_fp8_dev_m16(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ tabela_paginas,
    const uint8_t* __restrict__ k_fp8_pool,
    const float* __restrict__ k_esc_pool,
    const uint8_t* __restrict__ v_fp8_pool,
    const float* __restrict__ v_esc_pool,
    uint16_t* __restrict__ saida,
    const uint32_t* __restrict__ pos_dev,
    uint32_t tokens
) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= uint32_t(dimensoes_mistral5::DSA_CABECAS_Q) || t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t comp = pos_dev[0] + t + 1u;

    constexpr float ESCALA_ATT = 0.0625f;
    const uint64_t q_off = (uint64_t(t) * uint32_t(dimensoes_mistral5::DSA_CABECAS_Q) + h) * 256ull;
    const float q_val = bf16_para_f32(q_in[q_off + tid]) * ESCALA_ATT;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;
    __shared__ float lds_dot[8];

    for (uint32_t pos = 0; pos < comp; ++pos) {
        const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
        const uint32_t slot = pos & 15u;
        const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(slot);

        const float k_val = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(k_fp8_pool[tok_off * 256ull + tid])
            * k_esc_pool[tok_off];
        float prod = q_val * k_val;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) prod += __shfl_xor(prod, off, 32);
        if (lane == 0u) lds_dot[onda] = prod;
        __syncthreads();
        if (onda == 0u) {
            float s = (lane < 8u) ? lds_dot[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) s += __shfl_xor(s, off, 32);
            if (lane == 0u) lds_dot[0] = s;
        }
        __syncthreads();
        const float score = lds_dot[0];
        __syncthreads();

        const float novo_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - novo_m);
        const float p = expf(score - novo_m);
        const float v_val = megakernel::f3_qsahc::fp8_e4m3fn_para_f32(v_fp8_pool[tok_off * 256ull + tid])
            * v_esc_pool[tok_off];
        acc_o = fmaf(acc_o, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = novo_m;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    saida[q_off + tid] = f32_para_bf16(acc_o * inv_l);
}

}  // namespace megakernel::mistral5
