/**
 * Kernels nativos `gfx1151` de prefill ladrilhado por WMMA `16×16×16` para o Mistral 5 Nano (`0 B/lane` spill):
 * - GEMM `MXFP4` e `INT8` ladrilhado `64×128×64` em LDS com desquantização inline para BF16 (cobrindo todas as
 *   projeções densas de GDP, DSA, Dense FFN, Shared Experts, MoE gate/down/up e MTP);
 * - Latent MoE agrupado por expert em GPU (`agrupar` + `expert_wmma` para `w1` e `w2` + `reduzir_w2` determinístico),
 *   lendo cada expert MXFP4 + Delta-E8M0 uma vez a cada 64 tokens roteados a ele no bloco;
 * - Lightning Indexer em lote (`16×` reuso de `idx_k` FP8) e atenção MQA `16:1` FP8 em WMMA `16×16×16` (`32×` reuso
 *   de K/V no causal denso `<= 2048` e `16×` no esparso top-2048);
 * - atenção do decode/verify/draft dividida em 32 grupos por token (`parcial` + `reduzir`), igual em qualquer `M`.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Elimina o gargalo de prefill GEMV token-a-token no `ExecutorMistral5HIP` usando blocos de até 2.048
 *   tokens numa arena compartilhada única (~670 MiB, zero aumento de memória por vaga) e preservando `0 B/lane` de spill.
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
 * Desquantiza um grupo de 32 pesos MXFP4 (nibbles E2M1 em ordem linear) com escala UE8M0 para 32 BF16 exatos.
 *
 * @param pk4 16 bytes empacotados (nibble baixo = peso par)
 * @param e escala UE8M0 do grupo (`0..255`)
 * @param saida 4 × `uint4` = 32 BF16 em ordem linear
 * @return void
 * @llmdoc As 8 magnitudes E2M1 já multiplicadas por `2^(e-127)` cabem exatas em BF16; a tabela delas é montada uma vez
 *   por grupo e consultada 4 pesos por instrução com `v_perm_b32` (~2,5 operações por peso, contra ~12 na conversão por
 *   FP32). `e >= 253` (inclui o NaN `255`) devolve NaN em todo o grupo; com `e <= 1`, magnitudes abaixo de `2^-126` saem
 *   subnormais ou zero.
 */
__device__ __forceinline__ void decodificar_grupo_mxfp4_bf16_m5(const uint4& pk4, uint32_t e, uint4 (&saida)[4]) {
    uint32_t p0 = (e != 0u) ? ((e - 1u) << 23) : 0u;           // magnitudes 0 (zero) e 1 (0,5)
    uint32_t p1 = (e << 23) | (e << 7) | 0x00400000u;          // 1 e 1,5
    uint32_t p2 = p1 + 0x00800080u;                            // 2 e 3
    uint32_t p3 = p2 + 0x00800080u;                            // 4 e 6
    if (e >= 253u) p0 = p1 = p2 = p3 = 0x7FC07FC0u;
    const uint32_t tab_l0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
    const uint32_t tab_h0 = __builtin_amdgcn_perm(p1, p0, 0x07050301u);
    const uint32_t tab_l1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
    const uint32_t tab_h1 = __builtin_amdgcn_perm(p3, p2, 0x07050301u);
    const uint32_t ws[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t w = ws[d];
        const uint32_t sel_par = w & 0x07070707u;
        const uint32_t sel_impar = (w >> 4) & 0x07070707u;
        const uint32_t par_l = __builtin_amdgcn_perm(tab_l1, tab_l0, sel_par);
        const uint32_t par_h = __builtin_amdgcn_perm(tab_h1, tab_h0, sel_par) | ((w << 4) & 0x80808080u);
        const uint32_t impar_l = __builtin_amdgcn_perm(tab_l1, tab_l0, sel_impar);
        const uint32_t impar_h = __builtin_amdgcn_perm(tab_h1, tab_h0, sel_impar) | (w & 0x80808080u);
        const uint32_t par_01 = __builtin_amdgcn_perm(par_h, par_l, 0x05010400u);
        const uint32_t par_23 = __builtin_amdgcn_perm(par_h, par_l, 0x07030602u);
        const uint32_t impar_01 = __builtin_amdgcn_perm(impar_h, impar_l, 0x05010400u);
        const uint32_t impar_23 = __builtin_amdgcn_perm(impar_h, impar_l, 0x07030602u);
        saida[d] = make_uint4(__builtin_amdgcn_perm(impar_01, par_01, 0x05040100u),
                              __builtin_amdgcn_perm(impar_01, par_01, 0x07060302u),
                              __builtin_amdgcn_perm(impar_23, par_23, 0x05040100u),
                              __builtin_amdgcn_perm(impar_23, par_23, 0x07060302u));
    }
}

constexpr uint32_t DSA_LADRILHO_KV = 16u;     ///< posições por ladrilho WMMA da atenção
constexpr uint32_t DSA_PASSO_D = 264u;        ///< 256 dimensões + 8 de folga contra conflito de bancos LDS
constexpr uint32_t DSA_PASSO_P = 24u;         ///< 16 posições + 8 de folga

/**
 * Carrega 16 posições de K e V (FP8) para LDS em BF16 exato, sem escala, mais as duas escalas de cada posição.
 *
 * @tparam FIOS threads do grupo de trabalho (64 ou 128)
 * @param tid índice da thread no grupo
 * @param i0 primeira posição (ou índice em `indices_sel`) do ladrilho
 * @param limite total de posições válidas; as demais entram zeradas
 * @param indices_sel posições absolutas selecionadas, ou nullptr para `0..limite-1`
 * @param tabela_paginas mapa `pagina_logica -> pagina_fisica`
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param lds_k [16, 264] BF16 destino de K
 * @param lds_vT [256, 24] BF16 destino de V transposto
 * @param lds_ke [16] FP32 destino das escalas K
 * @param lds_ve [16] FP32 destino das escalas V
 * @return void
 * @llmdoc Cada thread cuida de uma única posição e pede todos os bytes dela em leituras de 16 B simultâneas; o ladrilho
 *   custa uma só cadeia índice -> página -> dados, em vez de 16 em série. Sem escala, a conversão FP8 -> BF16 não perde
 *   precisão; a escala K entra no score e a V no peso do softmax.
 */
template <uint32_t FIOS>
__device__ __forceinline__ void carregar_ladrilho_kv_m5(
    uint32_t tid, uint32_t i0, uint32_t limite, const int32_t* indices_sel, const int32_t* tabela_paginas,
    const uint8_t* k_fp8_pool, const float* k_esc_pool, const uint8_t* v_fp8_pool, const float* v_esc_pool,
    uint16_t* lds_k, uint16_t* lds_vT, float* lds_ke, float* lds_ve
) {
    constexpr uint32_t FIOS_POR_POS = FIOS / DSA_LADRILHO_KV;
    constexpr uint32_t PEDACOS = 16u / FIOS_POR_POS;  // leituras de 16 B por thread em K e em V
    const uint32_t j = tid / FIOS_POR_POS;
    const uint32_t c0 = (tid % FIOS_POR_POS) * PEDACOS;
    const uint32_t ii = i0 + j;
    uint4 k16[PEDACOS];
    uint4 v16[PEDACOS];
    float ke = 0.0f;
    float ve = 0.0f;
    if (ii < limite) {
        const uint32_t pos = indices_sel ? uint32_t(indices_sel[ii]) : ii;
        const uint32_t pag_fis = uint32_t(tabela_paginas[pos >> 4]);
        const uint64_t tok_off = uint64_t(pag_fis) * 16ull + uint64_t(pos & 15u);
        const uint4* kp = reinterpret_cast<const uint4*>(k_fp8_pool + tok_off * 256ull) + c0;
        const uint4* vp = reinterpret_cast<const uint4*>(v_fp8_pool + tok_off * 256ull) + c0;
        #pragma unroll
        for (uint32_t c = 0u; c < PEDACOS; ++c) {
            k16[c] = kp[c];
            v16[c] = vp[c];
        }
        ke = k_esc_pool[tok_off];
        ve = v_esc_pool[tok_off];
    } else {
        #pragma unroll
        for (uint32_t c = 0u; c < PEDACOS; ++c) {
            k16[c] = make_uint4(0u, 0u, 0u, 0u);
            v16[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (c0 == 0u) {
        lds_ke[j] = ke;
        lds_ve[j] = ve;
    }
    #pragma unroll
    for (uint32_t c = 0u; c < PEDACOS; ++c) {
        const uint32_t d = (c0 + c) * 16u;
        uint4* dst_k = reinterpret_cast<uint4*>(lds_k + j * DSA_PASSO_D + d);
        dst_k[0] = megakernel::f3_qsahc::fp8x8_para_bf16x8(make_uint2(k16[c].x, k16[c].y));
        dst_k[1] = megakernel::f3_qsahc::fp8x8_para_bf16x8(make_uint2(k16[c].z, k16[c].w));
        const uint4 v0 = megakernel::f3_qsahc::fp8x8_para_bf16x8(make_uint2(v16[c].x, v16[c].y));
        const uint4 v1 = megakernel::f3_qsahc::fp8x8_para_bf16x8(make_uint2(v16[c].z, v16[c].w));
        const uint32_t pares[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            lds_vT[(d + 2u * q) * DSA_PASSO_P + j] = uint16_t(pares[q] & 0xFFFFu);
            lds_vT[(d + 2u * q + 1u) * DSA_PASSO_P + j] = uint16_t(pares[q] >> 16);
        }
    }
}

/** Estado do softmax online de uma onda: 16 cabeças (`8` por metade da onda) × 128 dimensões de V. */
struct AcumuladorAtencaoM5 {
    float m_max[8];
    float l_sum[8];
    v8f32_m5 acc_o[8];

    /** Zera o acumulador. @return void */
    __device__ __forceinline__ void iniciar() {
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            m_max[v] = -1e30f;
            l_sum[v] = 0.0f;
            acc_o[v] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    /**
     * Incorpora os scores de um ladrilho de 16 posições: reescala o acumulado e grava os pesos do softmax em LDS.
     *
     * @param sc scores brutos `Q @ K^T` da onda (`v` = cabeça `2v + metade`, lane `l16` = posição)
     * @param valido posição `l16` atendida por este token
     * @param ke escala K da posição
     * @param ve escala V da posição (multiplicada no peso, para V ficar exato em BF16)
     * @param lds_p [16, 24] BF16 destino dos pesos
     * @param metade metade da onda (`0..1`)
     * @param l16 posição no ladrilho (`0..15`)
     * @param gravar verdadeiro na onda que grava `lds_p`
     * @return void
     */
    __device__ __forceinline__ void pesar(const v8f32_m5& sc, bool valido, float ke, float ve, uint16_t* lds_p,
                                          uint32_t metade, uint32_t l16, bool gravar) {
        constexpr float ESCALA_LOG2 = 0.0625f * 1.4426950408889634f;  // (1/sqrt(256)) * log2(e)
        const float esc = ke * ESCALA_LOG2;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float s_val = valido ? (sc[v] * esc) : -1e30f;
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

            if (gravar) lds_p[(2u * uint32_t(v) + metade) * DSA_PASSO_P + l16] = f32_para_bf16(p_val * ve);
        }
    }

    /**
     * Soma `P @ V` do ladrilho nas 128 dimensões da onda.
     *
     * @param lds_p [16, 24] BF16 pesos gravados por `pesar`
     * @param lds_vT [256, 24] BF16 V transposto
     * @param d_base primeira dimensão da onda (`0` ou `128`)
     * @param l16 lane no ladrilho
     * @return void
     */
    __device__ __forceinline__ void somar_valores(const uint16_t* lds_p, const uint16_t* lds_vT, uint32_t d_base,
                                                  uint32_t l16) {
        const v16i16_m5 fp = fragmento_lds_m5(lds_p, int(l16), 0, int(DSA_PASSO_P));
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const v16i16_m5 fv = fragmento_lds_m5(lds_vT, int(d_base + uint32_t(c * 16) + l16), 0, int(DSA_PASSO_P));
            acc_o[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fp, fv, acc_o[c]);
        }
    }

    /**
     * Normaliza e grava as 16 cabeças × 128 dimensões da onda.
     *
     * @param saida_tok [16, 256] BF16 saída do token
     * @param d_base primeira dimensão da onda
     * @param metade metade da onda
     * @param l16 lane no ladrilho
     * @return void
     */
    __device__ __forceinline__ void gravar_normalizado(uint16_t* saida_tok, uint32_t d_base, uint32_t metade,
                                                       uint32_t l16) const {
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float inv_l = (l_sum[v] > 0.0f) ? (1.0f / l_sum[v]) : 0.0f;
            uint16_t* dst = saida_tok + (2u * uint32_t(v) + metade) * 256u + d_base;
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[uint32_t(c * 16) + l16] = f32_para_bf16(acc_o[c][v] * inv_l);
        }
    }
};

/**
 * Scores `Q @ K^T` de 16 cabeças contra 16 posições (`16 ×` WMMA `16×16×16`), sem escala.
 *
 * @param lds_q [16, 264] BF16 consultas do token
 * @param lds_k [16, 264] BF16 chaves do ladrilho
 * @param l16 lane no ladrilho
 * @return v8f32_m5 scores da lane (`v` = cabeça `2v + metade`)
 */
__device__ __forceinline__ v8f32_m5 pontuar_ladrilho_m5(const uint16_t* lds_q, const uint16_t* lds_k, uint32_t l16) {
    v8f32_m5 sc = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 4
    for (int sub = 0; sub < 16; ++sub) {
        const v16i16_m5 fq = fragmento_lds_m5(lds_q, int(l16), sub * 16, int(DSA_PASSO_D));
        const v16i16_m5 fk = fragmento_lds_m5(lds_k, int(l16), sub * 16, int(DSA_PASSO_D));
        sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, fk, sc);
    }
    return sc;
}

/**
 * Copia as 16 consultas de um token para LDS com todas as leituras de cada thread em voo ao mesmo tempo.
 *
 * @tparam FIOS threads do grupo de trabalho
 * @param tid índice da thread
 * @param q_tok [16, 256] BF16 consultas do token
 * @param lds_q [16, 264] BF16 destino
 * @return void
 */
template <uint32_t FIOS>
__device__ __forceinline__ void carregar_consultas_m5(uint32_t tid, const uint16_t* q_tok, uint16_t* lds_q) {
    constexpr uint32_t PEDACOS = 512u / FIOS;
    uint4 v[PEDACOS];
    #pragma unroll
    for (uint32_t s = 0u; s < PEDACOS; ++s) v[s] = reinterpret_cast<const uint4*>(q_tok)[tid + s * FIOS];
    #pragma unroll
    for (uint32_t s = 0u; s < PEDACOS; ++s) {
        const uint32_t idx = tid + s * FIOS;
        *reinterpret_cast<uint4*>(lds_q + (idx >> 5) * DSA_PASSO_D + (idx & 31u) * 8u) = v[s];
    }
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
 * @llmdoc Grid: `((M + 63) / 64, (N + 127) / 128)`, Block: `(256)` (`8` waves32 = `2×4` ondas; cada onda acumula
 *   `32×32` em `2×2` fragmentos WMMA FP32). Reuso `64×` em W e `128×` em X dentro do grupo; grupos vizinhos na
 *   ordem de despacho dividem as mesmas linhas de W, que ficam no cache.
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
    const uint32_t m0 = blockIdx.x * uint32_t(MT);
    const uint32_t n0 = blockIdx.y * uint32_t(NT);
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

    const uint32_t la = m0 + row_a0;
    auto ler_a = [&](uint32_t k0, uint4& a, uint4& b) {
        const uint32_t ka = k0 + col_a0;
        if (la < m && ka < k) {
            const uint4* src = reinterpret_cast<const uint4*>(x + uint64_t(la) * k + ka);
            a = src[0];
            b = src[1];
        } else {
            a = make_uint4(0u, 0u, 0u, 0u);
            b = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto ler_w = [&](uint32_t k0, uint4& pk4, uint32_t& e) {
        const uint32_t g_abs = (k0 >> 5) + half_k;
        if (linha_w < n && g_abs < grupos_k) {
            pk4 = *reinterpret_cast<const uint4*>(w_pk + uint64_t(linha_w) * (k >> 1) + uint64_t(g_abs) * 16u);
            e = uint32_t(w_esc[uint64_t(linha_w) * grupos_k + g_abs]);
        } else {
            pk4 = make_uint4(0u, 0u, 0u, 0u);
            e = 127u;
        }
    };

    uint4 a0, a1, pk4;
    uint32_t e;
    ler_a(0u, a0, a1);
    ler_w(0u, pk4, e);
    for (uint32_t k0 = 0u; k0 < k; k0 += uint32_t(KT)) {
        // Grava em LDS o ladrilho já lido e pede o próximo antes do WMMA, para a leitura correr junto com a conta.
        uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a0 * PASSO + col_a0);
        dst_a[0] = a0;
        dst_a[1] = a1;
        uint4 w_bf16[4];
        decodificar_grupo_mxfp4_bf16_m5(pk4, e, w_bf16);
        uint4* dst4 = reinterpret_cast<uint4*>(lds_w + row_w * PASSO + half_k * 32u);
        #pragma unroll
        for (int d = 0; d < 4; ++d) dst4[d] = w_bf16[d];
        if (k0 + uint32_t(KT) < k) {
            ler_a(k0 + uint32_t(KT), a0, a1);
            ler_w(k0 + uint32_t(KT), pk4, e);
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
 * @llmdoc Grid: `((M + 63) / 64, (N + 127) / 128)`, Block: `(256)` (`8` waves32). Como `|int8| <= 127` cabe exato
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
    const uint32_t m0 = blockIdx.x * uint32_t(MT);
    const uint32_t n0 = blockIdx.y * uint32_t(NT);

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

    const uint32_t la = m0 + row_a0;
    auto ler_a = [&](uint32_t k0, uint4& a, uint4& b) {
        const uint32_t ka = k0 + col_a0;
        if (la < m && ka < k) {
            const uint4* src = reinterpret_cast<const uint4*>(x + uint64_t(la) * k + ka);
            a = src[0];
            b = src[1];
        } else {
            a = make_uint4(0u, 0u, 0u, 0u);
            b = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto ler_w = [&](uint32_t k0, uint4& w0, uint4& w1) {
        const uint32_t kw = k0 + half_k * 32u;
        if (linha_w < n && kw < k) {
            const uint4* src = reinterpret_cast<const uint4*>(w_i8 + uint64_t(linha_w) * k + kw);
            w0 = src[0];
            w1 = src[1];
        } else {
            w0 = make_uint4(0u, 0u, 0u, 0u);
            w1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint4 a0, a1, w0, w1;
    ler_a(0u, a0, a1);
    ler_w(0u, w0, w1);
    for (uint32_t k0 = 0u; k0 < k; k0 += uint32_t(KT)) {
        // Grava em LDS o ladrilho já lido e pede o próximo antes do WMMA, para a leitura correr junto com a conta.
        uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a0 * PASSO + col_a0);
        dst_a[0] = a0;
        dst_a[1] = a1;
        const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        uint4* dst4 = reinterpret_cast<uint4*>(lds_w + row_w * PASSO + half_k * 32u);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t pares[4];
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint32_t dw = ws[2 * q + s];
                const uint32_t f0 = __float_as_uint(float(int32_t(dw << 24) >> 24));
                const uint32_t f1 = __float_as_uint(float(int32_t(dw << 16) >> 24));
                const uint32_t f2 = __float_as_uint(float(int32_t(dw << 8) >> 24));
                const uint32_t f3 = __float_as_uint(float(int32_t(dw) >> 24));
                pares[2 * s + 0] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
                pares[2 * s + 1] = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
            }
            dst4[q] = make_uint4(pares[0], pares[1], pares[2], pares[3]);
        }
        if (k0 + uint32_t(KT) < k) {
            ler_a(k0 + uint32_t(KT), a0, a1);
            ler_w(k0 + uint32_t(KT), w0, w1);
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
 * @param tokens quantidade M de tokens (`<= 2048`)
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
 * Projeção de um expert do Latent MoE em WMMA `16×16×16` sobre todos os tokens roteados a ele no bloco de prefill:
 * `w1` (`768 -> 4096`, com `sqReLU` clamp) ou `w2` (`4096 -> 768`).
 *
 * @tparam W2 falso para `w1`, verdadeiro para `w2`
 * @param x entrada BF16: `w1` lê `[M, 768]` por token; `w2` lê `[M * 10, 4096]` por par agrupado (saída de `w1`)
 * @param dados `[512, N, K/2]` U8 pesos MXFP4
 * @param delta_smem escalas Delta-E8M0
 * @param cnt_exp [512] uint32 pares por expert
 * @param off_exp [512] uint32 primeiro par de cada expert
 * @param pares_tok [M * 10] uint16 token de cada par
 * @param pares_slot [M * 10] uint8 slot (`0..9`) de cada par
 * @param h_out [M * 10, 4096] BF16 saída de `w1`, indexada pelo par agrupado (nullptr em `w2`)
 * @param y_parcial_f32 [M, 10, 768] FP32 saída de `w2`, pronta para `moe_latente_reduzir_w2_m5` (nullptr em `w1`)
 * @param clamp_scale escala do clamp tanh de `w1` (`16.0f`)
 * @return void
 * @llmdoc Grid: `(N / 128, 512)`, Block: `(256)` (`8` waves32 × `16` linhas de saída). Cada passada lê os pesos do expert
 *   uma vez para até `64` tokens; a onda acumula `4` fragmentos (`16` tokens cada) e pula os vazios, então o custo segue
 *   `ceil(cnt / 16)`. Os pesos e ativações do próximo pedaço de `K` são pedidos antes do WMMA do pedaço atual. A linha de
 *   um token não depende de quem divide o ladrilho com ele, logo a ordem dos pares não altera o resultado.
 */
template <bool W2>
__global__ __launch_bounds__(256, 2)
void moe_latente_expert_wmma_m5(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ dados,
    const uint8_t* __restrict__ delta_smem,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    const uint8_t* __restrict__ pares_slot,
    uint16_t* __restrict__ h_out,
    float* __restrict__ y_parcial_f32,
    float clamp_scale
) {
    using namespace dimensoes_mistral5;
    constexpr uint32_t N = W2 ? uint32_t(MOE_LATENTE) : uint32_t(MOE_INTERMEDIARIO);
    constexpr uint32_t K = W2 ? uint32_t(MOE_INTERMEDIARIO) : uint32_t(MOE_LATENTE);
    constexpr uint32_t GRUPOS_K = K / 32u;
    constexpr uint32_t NUM_SB = W2 ? MOE_W2_SB_POR_BANCO : MOE_W1_SB_POR_BANCO;
    constexpr uint32_t MT = 64u;
    constexpr uint32_t NT = 128u;
    constexpr uint32_t KT = 64u;
    constexpr int PASSO = 72;                              // 64 + 8 BF16 de folga contra conflito de bancos LDS
    constexpr uint32_t K_ESC = W2 ? 1024u : 768u;          // colunas cobertas por cada leitura de escalas
    constexpr uint32_t G_ESC = K_ESC / 32u;                // 32 ou 24 escalas por linha
    static_assert(N % NT == 0u && K % KT == 0u && K % K_ESC == 0u, "expert tiles must divide N and K");

    const uint32_t exp_id = blockIdx.y;
    const uint32_t cnt = cnt_exp[exp_id];
    if (cnt == 0u) return;
    const uint32_t base_par = off_exp[exp_id];

    alignas(16) __shared__ uint16_t lds_a[MT * PASSO];     // 9 KiB
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];     // 18 KiB
    __shared__ uint8_t lds_e[NT * G_ESC];                  // 3 ou 4 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t linha0 = blockIdx.x * NT;
    const uint32_t row_w = tid >> 1;                       // 0..127
    const uint32_t half_k = tid & 1u;                      // grupo de 32 pesos dentro do pedaço de 64
    const uint32_t row_a = tid >> 2;                       // 0..63
    const uint32_t col_a = (tid & 3u) * 16u;
    const uint64_t linha_abs0 = uint64_t(exp_id) * N + linha0;
    const uint32_t w32_exp = uint32_t((linha_abs0 * GRUPOS_K) >> 5);
    const uint8_t* w_lin = dados + (linha_abs0 + row_w) * uint64_t(K / 2u) + half_k * 16u;

    for (uint32_t p0 = 0u; p0 < cnt; p0 += MT) {
        const uint32_t nt = (cnt - p0 < MT) ? (cnt - p0) : MT;
        const uint32_t nf = (nt + 15u) >> 4;
        const bool tem_a = row_a < nt;
        const uint16_t* x_lin = nullptr;
        if (tem_a) {
            const uint32_t par = base_par + p0 + row_a;
            x_lin = x + uint64_t(W2 ? par : uint32_t(pares_tok[par])) * K + col_a;
        }
        auto ler_a = [&](uint32_t k0, uint4& a, uint4& b) {
            if (tem_a) {
                const uint4* src = reinterpret_cast<const uint4*>(x_lin + k0);
                a = src[0];
                b = src[1];
            } else {
                a = make_uint4(0u, 0u, 0u, 0u);
                b = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        v8f32_m5 acc[4];
        #pragma unroll
        for (int f = 0; f < 4; ++f) acc[f] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};

        uint4 a0, a1;
        ler_a(0u, a0, a1);
        uint4 pk = carregar_peso_nt(w_lin);

        for (uint32_t k0 = 0u; k0 < K; k0 += KT) {
            if ((k0 % K_ESC) == 0u) {
                if constexpr (W2) {
                    // 1 bloco de 32 escalas por linha de saída, 16 linhas por onda, em 2 levas de 8 leituras SMEM.
                    #pragma unroll
                    for (uint32_t leva = 0u; leva < 2u; ++leva) {
                        const uint32_t r0 = onda * 16u + leva * 8u;
                        const uint32_t w32_0 = w32_exp + r0 * (GRUPOS_K / 32u) + k0 / K_ESC;
                        ::mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB, 1> pf[8];
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            pf[r] = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB, 1>(
                                delta_smem, w32_0 + r * (GRUPOS_K / 32u));
                        }
                        #pragma unroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            uint32_t e1[1];
                            pf[r].decodificar_todos(delta_smem, w32_0 + r * (GRUPOS_K / 32u), lane, e1);
                            lds_e[(r0 + r) * G_ESC + lane] = uint8_t(e1[0]);
                        }
                    }
                } else {
                    // 128 linhas × 24 escalas contíguas = 96 blocos de 32, 12 por onda.
                    #pragma unroll
                    for (uint32_t leva = 0u; leva < 2u; ++leva) {
                        const uint32_t rel = onda * 12u + leva * 6u;
                        uint32_t e6[6];
                        ::mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB, 6>(delta_smem, w32_exp + rel,
                                                                                         lane, e6);
                        #pragma unroll
                        for (uint32_t q = 0u; q < 6u; ++q) lds_e[(rel + q) * 32u + lane] = uint8_t(e6[q]);
                    }
                }
                __syncthreads();
            }

            {
                uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a * uint32_t(PASSO) + col_a);
                dst_a[0] = a0;
                dst_a[1] = a1;
                const uint32_t e = uint32_t(lds_e[row_w * G_ESC + ((k0 % K_ESC) >> 5) + half_k]);
                uint4 w_bf16[4];
                decodificar_grupo_mxfp4_bf16_m5(pk, e, w_bf16);
                uint4* dst_w = reinterpret_cast<uint4*>(lds_w + row_w * uint32_t(PASSO) + half_k * 32u);
                #pragma unroll
                for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
            }
            if (k0 + KT < K) {
                ler_a(k0 + KT, a0, a1);
                pk = carregar_peso_nt(w_lin + ((k0 + KT) >> 1));
            }
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const v16i16_m5 b = fragmento_lds_m5(lds_w, int(onda * 16u + l16), sub * 16, PASSO);
                #pragma unroll
                for (uint32_t f = 0u; f < 4u; ++f) {
                    if (f < nf) {
                        const v16i16_m5 a = fragmento_lds_m5(lds_a, int(f * 16u + l16), sub * 16, PASSO);
                        acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[f]);
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t linha = linha0 + onda * 16u + l16;
        #pragma unroll
        for (uint32_t f = 0u; f < 4u; ++f) {
            #pragma unroll
            for (uint32_t v = 0u; v < 8u; ++v) {
                const uint32_t lin = f * 16u + 2u * v + metade;
                if (lin >= nt) continue;
                const uint32_t par = base_par + p0 + lin;
                if constexpr (W2) {
                    const uint64_t slot_abs = uint64_t(pares_tok[par]) * uint64_t(TOPK) + uint64_t(pares_slot[par]);
                    y_parcial_f32[slot_abs * N + linha] = acc[f][v];
                } else {
                    h_out[uint64_t(par) * N + linha] = f32_para_bf16(sqrelu_clamp_seguro_m5(acc[f][v], clamp_scale));
                }
            }
        }
    }
}

/**
 * Redução determinística `slot = 0..9` de `y_parcial_f32[M, 10, 768]` ponderada por `pesos_experts[M, 10]` em BF16.
 *
 * @param y_parcial_f32 [M, 10, 768] FP32 saídas de `moe_latente_expert_wmma_m5<true>`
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
 *   Cada bloco lê `16` chaves/valores FP8 UMA vez do pool para `2 × 16 = 32` cabeças Q (`32×` reuso de K/V)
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
    alignas(16) __shared__ uint16_t lds_q[2][16 * DSA_PASSO_D];          // 16.5 KiB
    alignas(16) __shared__ uint16_t lds_k[DSA_LADRILHO_KV * DSA_PASSO_D]; // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_vT[256 * DSA_PASSO_P];           // 12.0 KiB
    alignas(16) __shared__ uint16_t lds_p[2][16 * DSA_PASSO_P];          // 1.5 KiB
    __shared__ float lds_ke[DSA_LADRILHO_KV];
    __shared__ float lds_ve[DSA_LADRILHO_KV];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;       // 0..3
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t tok_l = onda >> 1;     // 0..1
    const uint32_t d_half = onda & 1u;    // 0 = dims 0..127, 1 = dims 128..255
    const uint32_t d_base = d_half * 128u;
    const uint32_t t0 = blockIdx.x * 2u;
    const uint32_t t_abs = t0 + tok_l;
    const uint32_t q_pos = pos_base + t_abs;
    const uint32_t comp_max = pos_base + ((t0 + 1u < tokens) ? (t0 + 2u) : (t0 + 1u));

    // Com bloco ímpar, o segundo token do último grupo não existe: a consulta dele fica sem uso (`valido` falso).
    #pragma unroll
    for (uint32_t tl = 0u; tl < 2u; ++tl) {
        const uint32_t tg = (t0 + tl < tokens) ? (t0 + tl) : t0;
        carregar_consultas_m5<128>(tid, q_in + uint64_t(tg) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), lds_q[tl]);
    }
    __syncthreads();

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    for (uint32_t kv0 = 0u; kv0 < comp_max; kv0 += DSA_LADRILHO_KV) {
        carregar_ladrilho_kv_m5<128>(tid, kv0, comp_max, nullptr, tabela_paginas, k_fp8_pool, k_esc_pool,
                                     v_fp8_pool, v_esc_pool, lds_k, lds_vT, lds_ke, lds_ve);
        __syncthreads();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q[tok_l], lds_k, l16);
        const bool valido = (t_abs < tokens) && (kv0 + l16 <= q_pos);
        ac.pesar(sc, valido, lds_ke[l16], lds_ve[l16], lds_p[tok_l], metade, l16, d_half == 0u);
        __syncthreads();
        ac.somar_valores(lds_p[tok_l], lds_vT, d_base, l16);
        __syncthreads();
    }

    if (t_abs >= tokens) return;
    ac.gravar_normalizado(saida + uint64_t(t_abs) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), d_base, metade, l16);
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
 * Select determinístico `O(comprimento)`, gravando as posições em ordem crescente.
 *
 * @param pontuacoes [sub_m, stride_scores] FP32 escores por token
 * @param indices_out [sub_m, 2048] int32 posições selecionadas por token (`-1` na primeira se houver escore não finito)
 * @param pos_base posição absoluta do token `ti = 0`
 * @param sub_m quantidade de tokens no sub-lote
 * @param stride_scores largura de linha em `pontuacoes`
 * @return void
 * @llmdoc Grid: `(sub_m)`, Block: `(256)`, `0 B/lane` spill. Tokens com `comp <= 2048` retornam imediatamente. Cada volta
 *   lê `2048` escores com `8` leituras em voo por thread, e nenhuma etapa roda numa thread só: a escolha do balde soma o
 *   histograma por prefixo e os empates no valor de corte entram na mesma varredura que os maiores (menores posições
 *   primeiro). O conjunto e a ordem dependem só dos escores do token, o que sustenta `δ = 0` entre `M=1` e verify.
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
    constexpr uint32_t FAIXAS = 8u;                  // leituras simultâneas por thread
    constexpr uint32_t JANELA = FAIXAS * 256u;       // posições por volta
    const uint32_t comprimento = pos_base + ti + 1u;
    if (comprimento <= K_SEL) return;

    const float* sc = pontuacoes + uint64_t(ti) * stride_scores;
    int32_t* out = indices_out + uint64_t(ti) * K_SEL;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    __shared__ uint32_t lds_hist[256];
    __shared__ uint32_t lds_ondas[FAIXAS][8];
    __shared__ uint32_t lds_prefixo;
    __shared__ uint32_t lds_faltam;
    __shared__ uint32_t lds_nao_finito;

    if (tid == 0u) {
        lds_prefixo = 0u;
        lds_faltam = K_SEL;
        lds_nao_finito = 0u;
    }
    __syncthreads();

    // Posições além do fim releem a posição 0 e são descartadas por `idx < comprimento`.
    auto ler_janela = [&](uint32_t base, float (&v)[FAIXAS]) {
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const uint32_t idx = base + s * 256u + tid;
            v[s] = sc[(idx < comprimento) ? idx : 0u];
        }
    };

    uint32_t mascara_acima = 0u;
    for (int passo = 0; passo < 4; ++passo) {
        const uint32_t shift = uint32_t(24 - passo * 8);
        const uint32_t pref = lds_prefixo;
        const uint32_t alvo = lds_faltam;
        lds_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t base = 0u; base < comprimento; base += JANELA) {
            float v[FAIXAS];
            ler_janela(base, v);
            #pragma unroll
            for (uint32_t s = 0u; s < FAIXAS; ++s) {
                if (base + s * 256u + tid >= comprimento) continue;
                if (passo == 0 && !isfinite(v[s])) atomicOr(&lds_nao_finito, 1u);
                const uint32_t chave = float_para_ordenavel_u32_m5(v[s]);
                if ((chave & mascara_acima) == pref) atomicAdd(&lds_hist[(chave >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (passo == 0 && lds_nao_finito != 0u) {
            if (tid == 0u) out[0] = -1;
            return;
        }

        // Soma acumulada do maior balde para o menor; só a thread do balde de corte satisfaz a condição.
        const uint32_t balde = 255u - tid;
        const uint32_t cnt = lds_hist[balde];
        uint32_t incl = cnt;
        #pragma unroll
        for (uint32_t off = 1u; off <= 16u; off <<= 1) {
            const uint32_t viz = uint32_t(__shfl(int(incl), int((lane - off) & 31u), 32));
            if (lane >= off) incl += viz;
        }
        if (lane == 31u) lds_ondas[0][onda] = incl;
        __syncthreads();
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < onda) incl += lds_ondas[0][w];
        }
        const uint32_t antes = incl - cnt;
        if (cnt != 0u && antes < alvo && incl >= alvo) {
            lds_prefixo = pref | (balde << shift);
            lds_faltam = alvo - antes;
        }
        mascara_acima |= (0xFFu << shift);
        __syncthreads();
    }

    const uint32_t chave_corte = lds_prefixo;
    const uint32_t empates = lds_faltam;             // quantos escores iguais ao corte ainda entram
    const uint32_t bit = 1u << lane;
    uint32_t base_maior = 0u;
    uint32_t base_igual = 0u;
    for (uint32_t base = 0u; base < comprimento; base += JANELA) {
        float v[FAIXAS];
        ler_janela(base, v);
        uint32_t masc_maior[FAIXAS];
        uint32_t masc_igual[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const bool dentro = (base + s * 256u + tid) < comprimento;
            const uint32_t chave = float_para_ordenavel_u32_m5(v[s]);
            masc_maior[s] = uint32_t(__ballot(dentro && chave > chave_corte));
            masc_igual[s] = uint32_t(__ballot(dentro && chave == chave_corte));
            if (lane == 0u) {
                lds_ondas[s][onda] = uint32_t(__popc(masc_maior[s])) | (uint32_t(__popc(masc_igual[s])) << 16);
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            uint32_t antes = 0u;
            uint32_t total = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t c = lds_ondas[s][w];
                if (w < onda) antes += c;
                total += c;
            }
            const uint32_t r_maior = base_maior + (antes & 0xFFFFu) + uint32_t(__popc(masc_maior[s] & (bit - 1u)));
            const uint32_t r_igual = base_igual + (antes >> 16) + uint32_t(__popc(masc_igual[s] & (bit - 1u)));
            const bool entra = (masc_maior[s] & bit) != 0u || ((masc_igual[s] & bit) != 0u && r_igual < empates);
            if (entra) {
                const uint32_t pos = r_maior + ((r_igual < empates) ? r_igual : empates);
                if (pos < K_SEL) out[pos] = int32_t(base + s * 256u + tid);
            }
            base_maior += total & 0xFFFFu;
            base_igual += total >> 16;
        }
        __syncthreads();
    }
}

/**
 * Atenção esparsa MQA `16:1` (`head_dim = 256`, FP8) em WMMA `16×16×16` em lote para `sub_m` tokens simultâneos do
 * prefill (contexto > 2048): `1` CTA por token (`64` threads = `2` waves32), `0 B/lane` spill.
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
 * @llmdoc Grid: `(sub_m)`, Block: `(64)`, `29 KiB` LDS, `0 B/lane` spill. O decode usa `dsa_atender_parcial_m16`, que
 *   divide cada token em vários grupos; aqui os próprios tokens do bloco já ocupam a GPU.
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

    constexpr uint32_t K_TOPK = uint32_t(dimensoes_mistral5::DSA_TOPK);
    const uint32_t tid = threadIdx.x;
    const uint32_t comp = pos_base + ti + 1u;
    const uint32_t n_sel = (comp < K_TOPK) ? comp : K_TOPK;
    const int32_t* indices_sel = (comp > K_TOPK) ? (indices_lote + uint64_t(ti) * K_TOPK) : nullptr;
    uint16_t* out_tok = saida + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q);
    if (indices_sel != nullptr && indices_sel[0] < 0) {
        for (uint32_t idx = tid; idx < uint32_t(dimensoes_mistral5::DSA_DIM_Q); idx += 64u) out_tok[idx] = 0x7FC0u;
        return;
    }

    alignas(16) __shared__ uint16_t lds_q[16 * DSA_PASSO_D];              // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_k[DSA_LADRILHO_KV * DSA_PASSO_D]; // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_vT[256 * DSA_PASSO_P];            // 12.0 KiB
    alignas(16) __shared__ uint16_t lds_p[16 * DSA_PASSO_P];              // 0.75 KiB
    __shared__ float lds_ke[DSA_LADRILHO_KV];
    __shared__ float lds_ve[DSA_LADRILHO_KV];

    const uint32_t d_half = tid >> 5;
    const uint32_t d_base = d_half * 128u;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;

    carregar_consultas_m5<64>(tid, q_in + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), lds_q);
    __syncthreads();

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    for (uint32_t i0 = 0u; i0 < n_sel; i0 += DSA_LADRILHO_KV) {
        carregar_ladrilho_kv_m5<64>(tid, i0, n_sel, indices_sel, tabela_paginas, k_fp8_pool, k_esc_pool,
                                    v_fp8_pool, v_esc_pool, lds_k, lds_vT, lds_ke, lds_ve);
        __syncthreads();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q, lds_k, l16);
        ac.pesar(sc, (i0 + l16) < n_sel, lds_ke[l16], lds_ve[l16], lds_p, metade, l16, d_half == 0u);
        __syncthreads();
        ac.somar_valores(lds_p, lds_vT, d_base, l16);
        __syncthreads();
    }
    ac.gravar_normalizado(out_tok, d_base, metade, l16);
}

constexpr uint32_t DSA_PEDACOS_DECODE = 32u;        ///< grupos de trabalho por token na atenção do decode
constexpr uint32_t DSA_POSICOES_PEDACO = 64u;       ///< posições atendidas por grupo
constexpr uint32_t DSA_FLOATS_PARCIAL = 16u * 256u + 2u * 16u;  ///< soma `[16, 256]` + máximo `[16]` + total `[16]`
static_assert(DSA_PEDACOS_DECODE * DSA_POSICOES_PEDACO == uint32_t(dimensoes_mistral5::DSA_TOPK),
              "decode attention pieces must cover exactly DSA_TOPK positions");

/**
 * Atenção MQA `16:1` do decode, verify e draft: cada token é dividido em `32` grupos de `64` posições, e cada grupo
 * atende as `16` cabeças em WMMA `16×16×16`, gravando um softmax parcial que `dsa_atender_reduzir_m16` junta.
 *
 * @param q_in [M, 16, 256] BF16 consultas
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param indices_lote [M, 2048] int32 posições selecionadas, lidas só pelos tokens com comprimento acima de `2048`
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param parciais [M, 32, 4128] FP32 saída parcial por grupo
 * @param pos_dev [1] uint32 posição do primeiro token lida na GPU (captura em `hipGraph_t`), ou nullptr
 * @param pos_base posição do primeiro token quando `pos_dev == nullptr`
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(32, M)`, Block: `(64)`, `29 KiB` LDS, `0 B/lane` spill. A divisão depende só do índice da posição,
 *   nunca de `M` nem do caminho (denso, esparso ou grafo), o que sustenta `δ = 0`. Grupo além do fim grava parcial nula.
 */
__global__ __launch_bounds__(64, 4)
void dsa_atender_parcial_m16(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ tabela_paginas,
    const int32_t* __restrict__ indices_lote,
    const uint8_t* __restrict__ k_fp8_pool,
    const float* __restrict__ k_esc_pool,
    const uint8_t* __restrict__ v_fp8_pool,
    const float* __restrict__ v_esc_pool,
    float* __restrict__ parciais,
    const uint32_t* __restrict__ pos_dev,
    uint32_t pos_base,
    uint32_t tokens
) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (g >= DSA_PEDACOS_DECODE || t >= tokens) return;

    constexpr uint32_t K_TOPK = uint32_t(dimensoes_mistral5::DSA_TOPK);
    const uint32_t tid = threadIdx.x;
    const uint32_t comp = (pos_dev ? pos_dev[0] : pos_base) + t + 1u;
    const uint32_t n_sel = (comp < K_TOPK) ? comp : K_TOPK;
    const int32_t* indices_sel = (comp > K_TOPK) ? (indices_lote + uint64_t(t) * K_TOPK) : nullptr;
    const uint32_t i_ini = g * DSA_POSICOES_PEDACO;
    float* parc = parciais + (uint64_t(t) * DSA_PEDACOS_DECODE + g) * DSA_FLOATS_PARCIAL;
    float* parc_max = parc + 4096u;
    float* parc_sum = parc + 4112u;

    const bool nao_finito = (indices_sel != nullptr && indices_sel[0] < 0);
    if (nao_finito || i_ini >= n_sel) {
        const float v = nao_finito ? nanf("") : 0.0f;
        for (uint32_t i = tid; i < 4096u; i += 64u) parc[i] = v;
        if (tid < 16u) {
            parc_max[tid] = -1e30f;
            parc_sum[tid] = v;
        }
        return;
    }

    alignas(16) __shared__ uint16_t lds_q[16 * DSA_PASSO_D];              // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_k[DSA_LADRILHO_KV * DSA_PASSO_D]; // 8.25 KiB
    alignas(16) __shared__ uint16_t lds_vT[256 * DSA_PASSO_P];            // 12.0 KiB
    alignas(16) __shared__ uint16_t lds_p[16 * DSA_PASSO_P];              // 0.75 KiB
    __shared__ float lds_ke[DSA_LADRILHO_KV];
    __shared__ float lds_ve[DSA_LADRILHO_KV];

    const uint32_t d_half = tid >> 5;
    const uint32_t d_base = d_half * 128u;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t i_fim = (i_ini + DSA_POSICOES_PEDACO < n_sel) ? (i_ini + DSA_POSICOES_PEDACO) : n_sel;

    carregar_consultas_m5<64>(tid, q_in + uint64_t(t) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), lds_q);

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    for (uint32_t i0 = i_ini; i0 < i_fim; i0 += DSA_LADRILHO_KV) {
        carregar_ladrilho_kv_m5<64>(tid, i0, i_fim, indices_sel, tabela_paginas, k_fp8_pool, k_esc_pool,
                                    v_fp8_pool, v_esc_pool, lds_k, lds_vT, lds_ke, lds_ve);
        __syncthreads();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q, lds_k, l16);
        ac.pesar(sc, (i0 + l16) < i_fim, lds_ke[l16], lds_ve[l16], lds_p, metade, l16, d_half == 0u);
        __syncthreads();
        ac.somar_valores(lds_p, lds_vT, d_base, l16);
        __syncthreads();
    }

    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t h = 2u * uint32_t(v) + metade;
        float* dst = parc + h * 256u + d_base;
        #pragma unroll
        for (int c = 0; c < 8; ++c) dst[uint32_t(c * 16) + l16] = ac.acc_o[c][v];
        if (d_half == 0u && l16 == 0u) {
            parc_max[h] = ac.m_max[v];
            parc_sum[h] = ac.l_sum[v];
        }
    }
}

/**
 * Junta os `32` softmax parciais de cada cabeça e token em ordem fixa e grava a saída normalizada.
 *
 * @param parciais [M, 32, 4128] FP32 parciais de `dsa_atender_parcial_m16`
 * @param saida [M, 16, 256] BF16 saída da atenção pronta para `wo`
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(16, M)`, Block: `(256)` (1 dimensão por thread), `0 B/lane` spill. Os máximos estão em log2; a parcial
 *   nula entra com peso zero, sem desvio. NaN em qualquer grupo chega à saída.
 */
__global__ __launch_bounds__(256, 4)
void dsa_atender_reduzir_m16(const float* __restrict__ parciais, uint16_t* __restrict__ saida, uint32_t tokens) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= uint32_t(dimensoes_mistral5::DSA_CABECAS_Q) || t >= tokens) return;
    const uint32_t d = threadIdx.x;
    const float* parc = parciais + uint64_t(t) * DSA_PEDACOS_DECODE * DSA_FLOATS_PARCIAL;

    float m[DSA_PEDACOS_DECODE];
    float l[DSA_PEDACOS_DECODE];
    float a[DSA_PEDACOS_DECODE];
    #pragma unroll
    for (uint32_t g = 0u; g < DSA_PEDACOS_DECODE; ++g) {
        const float* pg = parc + g * DSA_FLOATS_PARCIAL;
        a[g] = pg[h * 256u + d];
        m[g] = pg[4096u + h];
        l[g] = pg[4112u + h];
    }
    float m_tot = -1e30f;
    #pragma unroll
    for (uint32_t g = 0u; g < DSA_PEDACOS_DECODE; ++g) m_tot = fmaxf(m_tot, m[g]);
    float acc = 0.0f;
    float soma = 0.0f;
    #pragma unroll
    for (uint32_t g = 0u; g < DSA_PEDACOS_DECODE; ++g) {
        const float w = exp2f(m[g] - m_tot);
        acc = fmaf(w, a[g], acc);
        soma = fmaf(w, l[g], soma);
    }
    const float inv = (soma > 0.0f) ? (1.0f / soma) : 0.0f;
    saida[(uint64_t(t) * uint64_t(dimensoes_mistral5::DSA_CABECAS_Q) + h) * 256ull + d] = f32_para_bf16(acc * inv);
}

}  // namespace megakernel::mistral5
