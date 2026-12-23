/**
 * Kernels nativos `gfx1151` de prefill ladrilhado por WMMA `16×16×16` para o Mistral 5 Nano (`0 B/lane` spill):
 * - GEMM `MXFP4` e `INT8` ladrilhado `128×256×64` em LDS (`64×128×64` no `INT8` de até 256 linhas) com desquantização
 *   inline para BF16 (cobrindo todas as projeções densas de GDP, DSA, Dense FFN, Shared Experts, MoE gate/down/up e MTP);
 * - Latent MoE agrupado por expert em GPU (`agrupar` + `expert_wmma` para `w1` e `w2` + `moe_latente_reduzir_norma_m5`
 *   determinístico), lendo cada expert MXFP4 + Delta-E8M0 uma vez a cada 64 tokens roteados a ele no bloco;
 * - Lightning Indexer em lote (`16×` reuso de `idx_k` FP8) e atenção MQA `16:1` FP8 em WMMA `16×16×16` (`32×` reuso
 *   de K/V no causal denso `<= 2048` e `16×` no esparso top-2048);
 * - atenção do decode/verify/draft dividida em 32 grupos por token (`parcial` + `reduzir`), igual em qualquer `M`.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Elimina o gargalo de prefill GEMV token-a-token no `ExecutorMistral5HIP` usando blocos de até 4.096
 *   tokens numa arena compartilhada única (~1.059 MiB, zero aumento de memória por vaga) e preservando `0 B/lane` de spill.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "../f3_qsahc/kv_fp8_e4m3fn.h"
#include "../modelos/mistral5_nano.h"
#include "../mxfp4_delta_e8m0.h"
#include "cabeca_triagem_m5.h"
#include "moe_latente_m16.h"
#include "gdp_m16.h"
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
constexpr uint32_t DSA_TAM_VT = 256u * DSA_PASSO_P + 64u;  ///< BF16 do ladrilho de V transposto

/**
 * Início, na LDS, da linha da dimensão `d` de V transposto.
 *
 * @param d dimensão (`0..255`)
 * @return uint32_t índice BF16
 * @llmdoc Cada bloco de 64 dimensões anda 32 B a mais: as threads que gravam a mesma dimensão relativa de blocos diferentes
 *   caem em bancos distintos.
 */
__device__ __forceinline__ uint32_t linha_vt_m5(uint32_t d) {
    return d * DSA_PASSO_P + (d >> 6) * 16u;
}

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
 * @param lds_vT `[DSA_TAM_VT]` BF16 destino de V transposto (`linha_vt_m5`)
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
        dst_k[0] = fp8x8_para_bf16x8_m5(make_uint2(k16[c].x, k16[c].y));
        dst_k[1] = fp8x8_para_bf16x8_m5(make_uint2(k16[c].z, k16[c].w));
        const uint4 v0 = fp8x8_para_bf16x8_m5(make_uint2(v16[c].x, v16[c].y));
        const uint4 v1 = fp8x8_para_bf16x8_m5(make_uint2(v16[c].z, v16[c].w));
        // As threads das posições `j` e `j ^ 1` trocam seus pares: a par grava a dimensão par das duas, a ímpar, a ímpar.
        const uint32_t pares[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const uint32_t impar = j & 1u;
        const uint32_t seletor = impar ? 0x03020706u : 0x05040100u;
        #pragma unroll
        for (uint32_t q = 0u; q < 8u; ++q) {
            const uint32_t vizinho = uint32_t(__shfl_xor(int(pares[q]), int(FIOS_POR_POS), 32));
            *reinterpret_cast<uint32_t*>(lds_vT + linha_vt_m5(d + 2u * q + impar) + (j & ~1u)) =
                __builtin_amdgcn_perm(vizinho, pares[q], seletor);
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
     * @param lds_vT `[DSA_TAM_VT]` BF16 V transposto (`linha_vt_m5`)
     * @param d_base primeira dimensão da onda (`0` ou `128`)
     * @param l16 lane no ladrilho
     * @return void
     */
    __device__ __forceinline__ void somar_valores(const uint16_t* lds_p, const uint16_t* lds_vT, uint32_t d_base,
                                                  uint32_t l16) {
        const v16i16_m5 fp = fragmento_lds_m5(lds_p, int(l16), 0, int(DSA_PASSO_P));
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const v16i16_m5 fv = fragmento_lds_m5(lds_vT + linha_vt_m5(d_base + uint32_t(c * 16)), int(l16), 0,
                                                  int(DSA_PASSO_P));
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

/** O que o GEMM faz com a saída: grava, soma à existente ou aplica `sqReLU` clamp `16.0`. */
enum class SaidaGemmM5 : uint32_t { GRAVAR, SOMAR, SQRELU };

/** Tokens (`M`) e linhas de saída (`N`) de um grupo do GEMM MXFP4. */
constexpr uint32_t GEMM_MXFP4_MT = 128u;
constexpr uint32_t GEMM_MXFP4_NT = 256u;

/**
 * GEMM `Y[M, N] = X[M, K] @ W_mxfp4[N, K]^T` em WMMA `16×16×16` ladrilhado `128×256×64`, com decodificação exata
 * `MXFP4 -> BF16` em LDS (`0 B/lane` spill).
 *
 * @tparam SAIDA grava, soma à saída existente ou aplica `sqReLU` clamp `16.0`
 * @param x [M, K] BF16 ativações de entrada (`K` múltiplo de 32)
 * @param w_pk [N, K/2] U8 pesos E2M1 empacotados (2 elementos por byte)
 * @param w_esc [N, K/32] U8 escalas UE8M0
 * @param y [M, N] BF16 saída
 * @param m quantidade M de tokens
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 32)
 * @return void
 * @llmdoc Grid: `((M + 127) / 128, (N + 255) / 256)`, Block: `(256)` (`8` waves32 = `2` faixas de 64 tokens × `4` faixas de 64
 *   linhas). Cada onda acumula `4 × 4` fragmentos: 8 leituras de fragmento da LDS para 16 WMMAs (com `2 × 2` eram 4 para 4, e
 *   a LDS custava quase tanto quanto a conta), e cada peso decodificado serve 128 tokens. O próximo pedaço de `K` é
 *   pedido antes da conta do atual. Linhas além de `m` ou `n` repetem a última válida e não são gravadas.
 */
template <SaidaGemmM5 SAIDA>
__global__ __launch_bounds__(256, 2)
void mistral5_gemm_mxfp4_wmma_m5(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_esc,
    uint16_t* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    constexpr uint32_t KT = 64u;
    constexpr int PASSO = 72;  // 64 + 8 BF16 de folga contra conflito de bancos LDS

    alignas(16) __shared__ uint16_t lds_a[GEMM_MXFP4_MT * PASSO];   // 18 KiB
    alignas(16) __shared__ uint16_t lds_w[GEMM_MXFP4_NT * PASSO];   // 36 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t m0 = blockIdx.x * GEMM_MXFP4_MT;
    const uint32_t n0 = blockIdx.y * GEMM_MXFP4_NT;
    if (m0 >= m || n0 >= n) return;
    const uint32_t linha_m = (onda & 1u) * 64u;   // 0 ou 64
    const uint32_t linha_n = (onda >> 1) * 64u;   // 0, 64, 128, 192
    const uint32_t grupos_k = k >> 5;
    const bool ativa = (m0 + linha_m < m) && (n0 + linha_n < n);

    v8f32_m5 acc[4][4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[f][t] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    }

    // Ativação: 32 BF16 de uma linha por thread; pesos: os dois grupos de 32 de uma linha por thread.
    const uint32_t row_a = tid >> 1;
    const uint32_t col_a = (tid & 1u) * 32u;
    const uint32_t la = (m0 + row_a < m) ? (m0 + row_a) : (m - 1u);
    const uint32_t lw = (n0 + tid < n) ? (n0 + tid) : (n - 1u);
    const uint16_t* xa = x + uint64_t(la) * k + col_a;
    const uint8_t* wa = w_pk + uint64_t(lw) * (k >> 1);
    const uint8_t* ea = w_esc + uint64_t(lw) * grupos_k;

    uint4 a[4], pk[2];
    uint32_t e[2];
    auto ler = [&](uint32_t k0) __attribute__((always_inline)) {
        const bool tem_a = k0 + col_a < k;           // `K` múltiplo de 32: o último pedaço pode ter só metade
        const bool tem_2 = k0 + 32u < k;
        const uint4* src = reinterpret_cast<const uint4*>(xa + (tem_a ? k0 : 0u));
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = src[i];
        const uint4* wp = reinterpret_cast<const uint4*>(wa + (k0 >> 1));
        const uint32_t g2 = tem_2 ? 1u : 0u;
        pk[0] = wp[0];
        pk[1] = wp[g2];
        e[0] = uint32_t(ea[k0 >> 5]);
        e[1] = uint32_t(ea[(k0 >> 5) + g2]);
    };

    ler(0u);
    for (uint32_t k0 = 0u; k0 < k; k0 += KT) {
        const bool tem_a = k0 + col_a < k;
        const bool tem_2 = k0 + 32u < k;
        uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a * uint32_t(PASSO) + col_a);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst_a[i] = tem_a ? a[i] : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint4 w_bf16[4];
            decodificar_grupo_mxfp4_bf16_m5(pk[h], e[h], w_bf16);
            uint4* dst_w = reinterpret_cast<uint4*>(lds_w + tid * uint32_t(PASSO) + h * 32u);
            #pragma unroll
            for (int d = 0; d < 4; ++d) dst_w[d] = (h == 0u || tem_2) ? w_bf16[d] : make_uint4(0u, 0u, 0u, 0u);
        }
        if (k0 + KT < k) ler(k0 + KT);
        barreira_lds_m5();

        if (ativa) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                v16i16_m5 fa[4];
                #pragma unroll
                for (int f = 0; f < 4; ++f) fa[f] = fragmento_lds_m5(lds_a, int(linha_m + uint32_t(f * 16) + l16), sub * 16, PASSO);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const v16i16_m5 fb = fragmento_lds_m5(lds_w, int(linha_n + uint32_t(t * 16) + l16), sub * 16, PASSO);
                    #pragma unroll
                    for (int f = 0; f < 4; ++f) acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[f], fb, acc[f][t]);
                }
            }
        }
        barreira_lds_m5();
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t col_n = n0 + linha_n + uint32_t(t * 16) + l16;
        if (col_n >= n) continue;
        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t lin_m = m0 + linha_m + uint32_t(f * 16 + 2 * v) + metade;
                if (lin_m >= m) continue;
                uint16_t* dst = y + uint64_t(lin_m) * n + col_n;
                const float val = acc[f][t][v];
                if constexpr (SAIDA == SaidaGemmM5::SQRELU) {
                    *dst = f32_para_bf16(sqrelu_clamp_seguro_m5(val, dimensoes_mistral5::SQRELU_TANH_CLAMP));
                } else if constexpr (SAIDA == SaidaGemmM5::SOMAR) {
                    *dst = f32_para_bf16(bf16_para_f32(*dst) + val);
                } else {
                    *dst = f32_para_bf16(val);
                }
            }
        }
    }
}

/**
 * GEMM `Y[M, N] = X[M, K] @ W_int8[N, K]^T` em WMMA `16×16×16` com conversão exata `INT8 -> BF16` em LDS e escala por canal
 * aplicada no epílogo (`0 B/lane` spill).
 *
 * @tparam F fragmentos WMMA por lado em cada onda: `4` = ladrilho `128×256×64`; `2` = `64×128×64`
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
 * @llmdoc Grid: `((M + 32F - 1) / 32F, (N + 64F - 1) / 64F)`, Block: `(256)` (`8` waves32 = `2` faixas de tokens × `4` de
 *   linhas). Com `F = 4` cada leitura de fragmento da LDS e cada peso convertido servem o dobro de WMMAs; `F = 2` rende mais em
 *   matrizes estreitas, onde os grupos grandes não ocupariam a GPU. Como `|int8| <= 127` cabe exato nos 7 bits de mantissa do
 *   BF16, a conversão é sem perda. Linhas além de `m` ou `n` repetem a última válida e não são gravadas.
 */
template <int F>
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
    static_assert(F == 2 || F == 4, "INT8 tiles hold 2 or 4 fragments per side");
    constexpr uint32_t MT = 32u * uint32_t(F);
    constexpr uint32_t NT = 64u * uint32_t(F);
    constexpr uint32_t KT = 64u;
    constexpr int PASSO = 72;
    constexpr uint32_t VIAS_A = 256u / MT;                 // vias que dividem uma linha de ativação
    constexpr uint32_t VIAS_W = 256u / NT;                 // vias que dividem uma linha de pesos
    constexpr uint32_t FAIXA = 16u * uint32_t(F);          // tokens e linhas de saída de uma onda

    alignas(16) __shared__ uint16_t lds_a[MT * PASSO];     // 9 ou 18 KiB
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];     // 18 ou 36 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t m0 = blockIdx.x * MT;
    const uint32_t n0 = blockIdx.y * NT;
    if (m0 >= m || n0 >= n) return;
    const uint32_t linha_m = (onda & 1u) * FAIXA;
    const uint32_t linha_n = (onda >> 1) * FAIXA;
    const bool ativa = (m0 + linha_m < m) && (n0 + linha_n < n);

    v8f32_m5 acc[F][F];
    #pragma unroll
    for (int f = 0; f < F; ++f) {
        #pragma unroll
        for (int s = 0; s < F; ++s) acc[f][s] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t row_a = tid / VIAS_A;
    const uint32_t col_a = (tid % VIAS_A) * (64u / VIAS_A);
    const uint32_t row_w = tid / VIAS_W;
    const uint32_t col_w = (tid % VIAS_W) * (64u / VIAS_W);
    const uint32_t la = (m0 + row_a < m) ? (m0 + row_a) : (m - 1u);
    const uint32_t lw = (n0 + row_w < n) ? (n0 + row_w) : (n - 1u);
    const uint16_t* xa = x + uint64_t(la) * k + col_a;
    const int8_t* wa = w_i8 + uint64_t(lw) * k + col_w;

    // `K` é múltiplo de 32: o último pedaço pode ter só metade, e os blocos de 16 B além dela viram zero.
    uint4 a[F], w[F];
    auto dentro_a = [&](uint32_t k0, int i) __attribute__((always_inline)) { return k0 + col_a + uint32_t(i) * 8u < k; };
    auto dentro_w = [&](uint32_t k0, int i) __attribute__((always_inline)) { return k0 + col_w + uint32_t(i) * 16u < k; };
    auto ler = [&](uint32_t k0) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < F; ++i) {
            a[i] = *reinterpret_cast<const uint4*>(xa + (dentro_a(k0, i) ? (k0 + uint32_t(i) * 8u) : 0u));
        }
        #pragma unroll
        for (int i = 0; i < F; ++i) {
            w[i] = *reinterpret_cast<const uint4*>(wa + (dentro_w(k0, i) ? (k0 + uint32_t(i) * 16u) : 0u));
        }
    };

    ler(0u);
    for (uint32_t k0 = 0u; k0 < k; k0 += KT) {
        // Grava em LDS o ladrilho já lido e pede o próximo antes do WMMA, para a leitura correr junto com a conta.
        uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a * uint32_t(PASSO) + col_a);
        uint4* dst_w = reinterpret_cast<uint4*>(lds_w + row_w * uint32_t(PASSO) + col_w);
        #pragma unroll
        for (int i = 0; i < F; ++i) {
            dst_a[i] = dentro_a(k0, i) ? a[i] : make_uint4(0u, 0u, 0u, 0u);
            const bool vale = dentro_w(k0, i);
            const uint32_t ws[4] = {vale ? w[i].x : 0u, vale ? w[i].y : 0u, vale ? w[i].z : 0u, vale ? w[i].w : 0u};
            uint32_t pares[8];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t dw = ws[s];
                const uint32_t f0 = __float_as_uint(float(int32_t(dw << 24) >> 24));
                const uint32_t f1 = __float_as_uint(float(int32_t(dw << 16) >> 24));
                const uint32_t f2 = __float_as_uint(float(int32_t(dw << 8) >> 24));
                const uint32_t f3 = __float_as_uint(float(int32_t(dw) >> 24));
                pares[2 * s + 0] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
                pares[2 * s + 1] = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
            }
            dst_w[2 * i] = make_uint4(pares[0], pares[1], pares[2], pares[3]);
            dst_w[2 * i + 1] = make_uint4(pares[4], pares[5], pares[6], pares[7]);
        }
        if (k0 + KT < k) ler(k0 + KT);
        barreira_lds_m5();

        if (ativa) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                v16i16_m5 fa[F];
                #pragma unroll
                for (int f = 0; f < F; ++f) fa[f] = fragmento_lds_m5(lds_a, int(linha_m + uint32_t(f * 16) + l16), sub * 16, PASSO);
                #pragma unroll
                for (int s = 0; s < F; ++s) {
                    const v16i16_m5 fb = fragmento_lds_m5(lds_w, int(linha_n + uint32_t(s * 16) + l16), sub * 16, PASSO);
                    #pragma unroll
                    for (int f = 0; f < F; ++f) acc[f][s] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[f], fb, acc[f][s]);
                }
            }
        }
        barreira_lds_m5();
    }

    #pragma unroll
    for (int s = 0; s < F; ++s) {
        const uint32_t col_n = n0 + linha_n + uint32_t(s * 16) + l16;
        if (col_n >= n) continue;
        const float es = esc[col_n];
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t lin_m = m0 + linha_m + uint32_t(f * 16 + 2 * v) + metade;
                if (lin_m >= m) continue;
                const uint64_t idx = uint64_t(lin_m) * n + col_n;
                const float val = acc[f][s][v] * es;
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
 * Agrupa os `tokens * 10` pares de roteamento MoE por `expert_id` (`0..511`) em 1 CTA (`256` threads) na GPU e monta a
 * lista compacta de passadas paralelas de até `64` tokens por expert, ordenada do expert mais ao menos carregado.
 *
 * @param ids_experts [tokens, 10] int32 experts escolhidos pelo roteador
 * @param cnt_exp [512] uint32 saída contagem de tokens por expert
 * @param off_exp [512] uint32 saída deslocamento inicial de cada expert em `pares_tok`/`pares_slot`
 * @param passa_exp [passas_max] uint16 saída `expert_id` de cada passada paralela (`0..511`), com passadas do mesmo
 *   expert contíguas para compartilhar os pesos na L2/MALL
 * @param passa_p0 [passas_max] uint16 saída deslocamento inicial (`0, 64, 128, ...`) dentro do expert
 * @param num_passas [1] uint32 saída quantidade efetiva de passadas ativas (`<= min(512, tokens*10) + (tokens*10-1)/64`)
 * @param pares_tok [tokens * 10] uint16 índice do token de cada par agrupado
 * @param pares_slot [tokens * 10] uint8 índice do slot (`0..9`) de cada par agrupado
 * @param tokens quantidade M de tokens (`<= 4096`)
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_agrupar_m5(
    const int32_t* __restrict__ ids_experts,
    uint32_t* __restrict__ cnt_exp,
    uint32_t* __restrict__ off_exp,
    uint16_t* __restrict__ passa_exp,
    uint16_t* __restrict__ passa_p0,
    uint32_t* __restrict__ num_passas,
    uint16_t* __restrict__ pares_tok,
    uint8_t* __restrict__ pares_slot,
    uint32_t tokens
) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t lds_cnt[512];
    __shared__ uint32_t lds_cur[512];
    __shared__ uint16_t lds_ordem[512];

    lds_cnt[tid] = 0u;
    lds_cnt[tid + 256u] = 0u;
    __syncthreads();

    const uint32_t total = tokens * uint32_t(dimensoes_mistral5::TOPK);
    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t e = uint32_t(ids_experts[i]);
        if (e < 512u) atomicAdd(&lds_cnt[e], 1u);
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t e = tid; e < 512u; e += 256u) {
        const uint32_t c = lds_cnt[e];
        uint32_t posto = 0u;
        for (uint32_t j = 0u; j < 512u; ++j) {
            const uint32_t cj = lds_cnt[j];
            posto += (cj > c || (cj == c && j < e)) ? 1u : 0u;
        }
        lds_ordem[posto] = uint16_t(e);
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
        uint32_t np = 0u;
        for (uint32_t r = 0u; r < 512u; ++r) {
            const uint32_t e = uint32_t(lds_ordem[r]);
            const uint32_t c = lds_cnt[e];
            if (c == 0u) break;
            for (uint32_t p0 = 0u; p0 < c; p0 += 64u) {
                passa_exp[np] = uint16_t(e);
                passa_p0[np] = uint16_t(p0);
                ++np;
            }
        }
        num_passas[0] = np;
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
 * Posição, no intermediário do MoE no prefill, da coluna `col` do token `lin` de uma passada de `nt` tokens.
 *
 * @param par0 primeiro par agrupado da passada
 * @param nt tokens da passada (`1..64`)
 * @param lin token dentro da passada
 * @param col coluna (`0..4095`)
 * @return uint64_t índice BF16
 * @llmdoc A passada ocupa `nt * 4096` elementos em ladrilhos contíguos de `nt × 64`, a unidade que `w2` lê por passo. Com
 *   linhas inteiras, cada passo tocaria 64 linhas a 8 KiB de distância, sempre nos mesmos canais de memória.
 */
__device__ __forceinline__ uint64_t pos_moe_h_m5(uint32_t par0, uint32_t nt, uint32_t lin, uint32_t col) {
    return uint64_t(par0) * uint64_t(dimensoes_mistral5::MOE_INTERMEDIARIO) + (col >> 6) * (nt * 64u) + lin * 64u + (col & 63u);
}

/** @param w2 verdadeiro para `w2` @return uint32_t bytes de LDS de `corpo_moe_expert_m5` */
constexpr uint32_t bytes_lds_expert_m5(bool w2) { return 27648u + (w2 ? 4096u : 3072u); }

/**
 * Núcleo de uma única passada (`<= 64` tokens) de 128 linhas de um expert MoE, com política de cache de pesos
 * selecionada em tempo de compilação (`CACHEAR_W = true` para experts multi-passada que compartilham pesos na L2/MALL;
 * `false` usa `carregar_peso_nt` para experts de 1 passada sem poluir a MALL).
 *
 * @tparam W2 falso para `w1`, verdadeiro para `w2`
 * @tparam CACHEAR_W verdadeiro para leituras cacheáveis L2/MALL; falso para non-temporal
 * @param bloco_n bloco de 128 linhas de saída
 * @param exp_id expert (`0..511`)
 * @param p0 primeiro par da passada dentro do expert (`0, 64, 128, ...`)
 * @param cnt total de pares do expert
 * @param base_par primeiro par global do expert (`off_exp[exp_id]`)
 * @param lds `bytes_lds_expert_m5(W2)` bytes de LDS, alinhados a 16
 * @return void
 * @llmdoc Mantém exatamente a ordem de redução `K` (`KT = 64`) e o layout `pos_moe_h_m5` da versão serial (`δ = 0`),
 *   com zero desvio no laço quente e `0 B/lane` de spill.
 */
template <bool W2, bool CACHEAR_W>
__device__ __forceinline__ void corpo_moe_expert_passa_m5(
    uint32_t bloco_n,
    uint32_t exp_id,
    uint32_t p0,
    uint32_t cnt,
    uint32_t base_par,
    void* lds,
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ dados,
    const uint8_t* __restrict__ delta_smem,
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
    constexpr uint32_t RAJADA = W2 ? 4u : 2u;              // pedaços de K por leitura de pesos: 128 ou 64 B por linha
    constexpr uint32_t KB = RAJADA * KT;
    static_assert(N % NT == 0u && K % (2u * KB) == 0u && K % K_ESC == 0u, "expert tiles must divide N and K");

    uint16_t* lds_a = static_cast<uint16_t*>(lds);         // 9 KiB
    uint16_t* lds_w = lds_a + MT * PASSO;                  // 18 KiB
    uint8_t* lds_e = reinterpret_cast<uint8_t*>(lds_w + NT * PASSO);  // 3 ou 4 KiB
    static_assert((MT + NT) * PASSO * 2u + NT * G_ESC == bytes_lds_expert_m5(W2), "expert LDS layout");

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t linha0 = bloco_n * NT;
    const uint32_t row_w = tid >> 1;                       // 0..127
    const uint32_t half_k = tid & 1u;                      // grupo de 32 pesos dentro do pedaço de 64
    const uint32_t row_a = tid >> 2;                       // 0..63
    const uint32_t col_a = (tid & 3u) * 16u;
    const uint64_t linha_abs0 = uint64_t(exp_id) * N + linha0;
    const uint32_t w32_exp = uint32_t((linha_abs0 * GRUPOS_K) >> 5);
    const uint8_t* w_lin = dados + (linha_abs0 + row_w) * uint64_t(K / 2u) + half_k * 16u;

    // Linhas de w2 têm 2 KiB: todas as passadas do mesmo `(bloco_n, exp_id)` compartilham o mesmo giro em lockstep.
    const uint32_t giro = W2 ? ((bloco_n + exp_id) & 3u) * K_ESC : 0u;
    static_assert(!W2 || K == 4u * K_ESC, "w2 walks its columns in four scale blocks");
    auto coluna = [&](uint32_t k0) __attribute__((always_inline)) { return W2 ? ((k0 + giro) & (K - 1u)) : k0; };

    const uint32_t nt = (cnt - p0 < MT) ? (cnt - p0) : MT;
    const uint32_t nf = (nt + 15u) >> 4;
    // Linha sem token repete a última válida: o resultado dela não é gravado, e a leitura sem desvio deixa o compilador
    // saber quantas leituras mais novas estão em voo (com desvio, ele espera todas a cada pedaço).
    const uint32_t lin_a = (row_a < nt) ? row_a : (nt - 1u);
    const uint16_t* x_lin = x + (W2 ? pos_moe_h_m5(base_par + p0, nt, lin_a, col_a)
                                    : uint64_t(pares_tok[base_par + p0 + lin_a]) * K + col_a);
    const uint32_t passo_x = W2 ? nt : 1u;                 // colunas seguintes: outro ladrilho em w2, a mesma linha em w1
    auto ler_a = [&](uint32_t k0, uint4& a, uint4& b) __attribute__((always_inline)) {
        const uint4* src = reinterpret_cast<const uint4*>(x_lin + coluna(k0) * passo_x);
        a = src[0];
        b = src[1];
    };

    v8f32_m5 acc[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) acc[f] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};

    // Uma rajada de pesos por linha: cacheável L2/MALL quando há múltiplas passadas do mesmo expert; NT em passada única.
    auto ler_w = [&](uint32_t k0, uint4& w0, uint4& w1, uint4& w2, uint4& w3) __attribute__((always_inline)) {
        const uint8_t* src = w_lin + (coluna(k0) >> 1);
        if constexpr (CACHEAR_W) {
            const uint4* p = reinterpret_cast<const uint4*>(src);
            w0 = p[0];
            w1 = p[2];
            if constexpr (RAJADA == 4u) {
                w2 = p[4];
                w3 = p[6];
            }
        } else {
            w0 = carregar_peso_nt(src);
            w1 = carregar_peso_nt(src + 32);
            if constexpr (RAJADA == 4u) {
                w2 = carregar_peso_nt(src + 64);
                w3 = carregar_peso_nt(src + 96);
            }
        }
    };

    // Dois pedaços de ativações e duas rajadas de pesos em voo. Os registradores alternam por nome: copiar uma leitura
    // pendente forçaria a espera.
    uint4 a0p, a1p, a0i, a1i;
    uint4 wp0, wp1, wp2, wp3, wi0, wi1, wi2, wi3;
    ler_w(0u, wp0, wp1, wp2, wp3);
    ler_a(0u, a0p, a1p);
    ler_a(KT, a0i, a1i);
    ler_w(KB, wi0, wi1, wi2, wi3);

    auto passo = [&](uint32_t k0, uint4& a0, uint4& a1, const uint4& pk, auto pedir) __attribute__((always_inline)) {
        if ((k0 % K_ESC) == 0u) {
            if constexpr (W2) {
                // 1 bloco de 32 escalas por linha de saída, 16 linhas por onda, em 2 levas de 8 leituras SMEM.
                #pragma unroll
                for (uint32_t leva = 0u; leva < 2u; ++leva) {
                    const uint32_t r0 = onda * 16u + leva * 8u;
                    const uint32_t w32_0 = w32_exp + r0 * (GRUPOS_K / 32u) + coluna(k0) / K_ESC;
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
            barreira_lds_m5();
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
        if constexpr (decltype(pedir)::value) ler_a(k0 + 2u * KT, a0, a1);
        barreira_lds_m5();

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
        barreira_lds_m5();
    };
    // `restam`: rajadas depois desta (2 = duas ou mais).
    auto bloco = [&](uint32_t k0, uint4& w0, uint4& w1, uint4& w2, uint4& w3, auto restam) __attribute__((always_inline)) {
        constexpr int R = decltype(restam)::value;
        using Meio = std::bool_constant<(R > 0 || RAJADA == 4u)>;
        using Fim = std::bool_constant<(R > 0)>;
        passo(k0, a0p, a1p, w0, Meio{});
        passo(k0 + KT, a0i, a1i, w1, Meio{});
        if constexpr (RAJADA == 4u) {
            passo(k0 + 2u * KT, a0p, a1p, w2, Fim{});
            passo(k0 + 3u * KT, a0i, a1i, w3, Fim{});
        }
        if constexpr (R == 2) ler_w(k0 + 2u * KB, w0, w1, w2, w3);
    };
    for (uint32_t k0 = 0u; k0 < K - 2u * KB; k0 += 2u * KB) {
        bloco(k0, wp0, wp1, wp2, wp3, std::integral_constant<int, 2>{});
        bloco(k0 + KB, wi0, wi1, wi2, wi3, std::integral_constant<int, 2>{});
    }
    bloco(K - 2u * KB, wp0, wp1, wp2, wp3, std::integral_constant<int, 1>{});
    bloco(K - KB, wi0, wi1, wi2, wi3, std::integral_constant<int, 0>{});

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
                h_out[pos_moe_h_m5(base_par + p0, nt, lin, linha)] = f32_para_bf16(sqrelu_clamp_seguro_m5(acc[f][v], clamp_scale));
            }
        }
    }
}

/**
 * Projeção de um expert do Latent MoE em WMMA `16×16×16` em passadas paralelas de até `64` tokens:
 * `w1` (`768 -> 4096`, com `sqReLU` clamp) ou `w2` (`4096 -> 768`).
 *
 * @tparam W2 falso para `w1`, verdadeiro para `w2`
 * @tparam CACHEAR_W verdadeiro para leituras cacheáveis L2/MALL (blocos grandes com múltiplas passadas por expert);
 *   falso para non-temporal (blocos pequenos `<= 512` tokens)
 * @param x entrada BF16: `w1` lê `[M, 768]` por token; `w2` lê `[M * 10, 4096]` em ladrilhos por passada (saída de `w1`)
 * @param dados `[512, N, K/2]` U8 pesos MXFP4
 * @param delta_smem escalas Delta-E8M0
 * @param cnt_exp [512] uint32 pares por expert
 * @param off_exp [512] uint32 primeiro par de cada expert
 * @param pares_tok [M * 10] uint16 token de cada par
 * @param pares_slot [M * 10] uint8 slot (`0..9`) de cada par
 * @param h_out [M * 10, 4096] BF16 saída de `w1`, em ladrilhos por passada (`pos_moe_h_m5`; nullptr em `w2`)
 * @param y_parcial_f32 [M, 10, 768] FP32 saída de `w2`, pronta para `moe_latente_reduzir_norma_m5` (nullptr em `w1`)
 * @param clamp_scale escala do clamp tanh de `w1` (`16.0f`)
 * @param passa_exp [passas_max] uint16 `expert_id` de cada passada paralela
 * @param passa_p0 [passas_max] uint16 deslocamento inicial (`0, 64, ...`) de cada passada
 * @param num_passas [1] uint32 quantidade efetiva de passadas ativas
 * @return void
 * @llmdoc Grid: `(N / 128, passas_max)`, Block: `(256)` (`8` waves32 × `16` linhas de saída). Especializar `CACHEAR_W`
 *   evita duplicar o corpo dentro do mesmo kernel, preservando `<= 192` VGPRs (`Occupancy = 8` waves/SIMD) e `0 B/lane`
 *   de spill. `blockIdx.x` percorre `bloco_n` (reuso `32×` de `x` em `w1` e `6×` de `buf_moe_h` em `w2` na L2), enquanto
 *   `blockIdx.y` agrupa passadas contíguas do mesmo expert lado a lado para compartilhar pesos na L2/MALL (`δ = 0`).
 */
template <bool W2, bool CACHEAR_W>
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
    float clamp_scale,
    const uint16_t* __restrict__ passa_exp,
    const uint16_t* __restrict__ passa_p0,
    const uint32_t* __restrict__ num_passas
) {
    const uint32_t passa_idx = blockIdx.y;
    if (passa_idx >= num_passas[0]) return;
    const uint32_t exp_id = uint32_t(passa_exp[passa_idx]);
    const uint32_t p0 = uint32_t(passa_p0[passa_idx]);
    const uint32_t cnt = cnt_exp[exp_id];
    if (p0 >= cnt) return;
    __shared__ uint4 lds[bytes_lds_expert_m5(W2) / 16u];
    corpo_moe_expert_passa_m5<W2, CACHEAR_W>(blockIdx.x, exp_id, p0, cnt, off_exp[exp_id], lds,
                                             x, dados, delta_smem, pares_tok, pares_slot, h_out, y_parcial_f32, clamp_scale);
}

/** Argumentos de `corpo_gdp_recorrencia_m5` sem snapshots, para os kernels que levam o GDP junto. */
struct ArgsGdpM5 {
    const uint16_t* entrada_in;
    const uint16_t* peso_conv;
    float* estado_conv;
    const uint16_t* beta_decay_bruto;
    const uint16_t* a_log;
    const uint16_t* dt_bias;
    const uint16_t* o_norm_peso;
    float* estado_s;
    uint16_t* saida_o;
    uint32_t tokens;
    float eps_norm;
};

/**
 * `w1` de todas as passadas paralelas dos experts do bloco junto com a recorrência GDP do mesmo bloco físico.
 *
 * @tparam CACHEAR_W verdadeiro para leituras cacheáveis L2/MALL (blocos `> 512` tokens); falso para non-temporal
 * @param g argumentos da recorrência GDP
 * @param x [M, 768] BF16 latente de entrada; demais parâmetros como em `moe_latente_expert_wmma_m5<false, CACHEAR_W>`
 * @return void
 * @llmdoc Grid: `(24 + (MOE_INTERMEDIARIO / 128) * passas_max)`, Block: `(256)`: os 24 primeiros grupos são as cabeças
 *   GDP; os demais percorrem `bloco_n` no eixo rápido (`32` blocos da mesma passada compartilhando `x` na L2) com
 *   passadas do mesmo expert adjacentes na grade para compartilhar pesos na L2/MALL. `0 B/lane` spill.
 */
template <bool CACHEAR_W>
__global__ __launch_bounds__(256, 2)
void gdp_com_moe_w1_m5(
    ArgsGdpM5 g,
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ dados,
    const uint8_t* __restrict__ delta_smem,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    const uint8_t* __restrict__ pares_slot,
    uint16_t* __restrict__ h_out,
    float clamp_scale,
    const uint16_t* __restrict__ passa_exp,
    const uint16_t* __restrict__ passa_p0,
    const uint32_t* __restrict__ num_passas
) {
    constexpr uint32_t CABECAS = uint32_t(dimensoes_mistral5::GDP_CABECAS_V);
    constexpr uint32_t BLOCOS_N = uint32_t(dimensoes_mistral5::MOE_INTERMEDIARIO) / 128u;
    static_assert(GDP_BYTES_LDS <= bytes_lds_expert_m5(false), "both bodies share the same LDS block");
    __shared__ uint4 lds[bytes_lds_expert_m5(false) / 16u];
    if (blockIdx.x < CABECAS) {
        corpo_gdp_recorrencia_m5(blockIdx.x, lds, g.entrada_in, g.peso_conv, g.estado_conv, g.beta_decay_bruto, g.a_log,
                                 g.dt_bias, g.o_norm_peso, g.estado_s, g.saida_o, g.tokens, 1.0f, g.eps_norm,
                                 nullptr, 0ull, nullptr, 0ull);
    } else {
        const uint32_t b = blockIdx.x - CABECAS;
        const uint32_t passa_idx = b / BLOCOS_N;
        if (passa_idx >= num_passas[0]) return;
        const uint32_t exp_id = uint32_t(passa_exp[passa_idx]);
        const uint32_t p0 = uint32_t(passa_p0[passa_idx]);
        const uint32_t cnt = cnt_exp[exp_id];
        if (p0 >= cnt) return;
        corpo_moe_expert_passa_m5<false, CACHEAR_W>(b % BLOCOS_N, exp_id, p0, cnt, off_exp[exp_id], lds,
                                                    x, dados, delta_smem, pares_tok, pares_slot, h_out, nullptr, clamp_scale);
    }
}

/**
 * Soma ponderada dos 10 slots de `y_parcial_f32[M, 10, 768]`, em ordem fixa, seguida da `RMSNorm` do latente.
 *
 * @param y_parcial_f32 [M, 10, 768] FP32 saídas de `w2` por slot
 * @param pesos_experts [M, 10] FP32 pesos normalizados do roteador
 * @param peso_norm [768] BF16 `routed_expert_norm`
 * @param saida [M, 768] BF16 latente normalizado, pronto para `up_proj`
 * @param tokens quantidade M de tokens
 * @param eps epsilon da RMSNorm (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(192)` (`6` ondas; cada thread cuida de 4 colunas), `0 B/lane` spill. A soma é
 *   arredondada para BF16 antes da norma. Serve o prefill e o decode.
 */
__global__ __launch_bounds__(192, 8)
void moe_latente_reduzir_norma_m5(
    const float* __restrict__ y_parcial_f32,
    const float* __restrict__ pesos_experts,
    const uint16_t* __restrict__ peso_norm,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    float eps
) {
    constexpr uint32_t D = uint32_t(dimensoes_mistral5::MOE_LATENTE);
    constexpr uint32_t SLOTS = uint32_t(dimensoes_mistral5::TOPK);
    static_assert(D == 768u, "each thread owns 4 of the 768 columns");
    const uint32_t tok = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;

    float4 y[SLOTS];
    float w[SLOTS];
    const float4* yp = reinterpret_cast<const float4*>(y_parcial_f32 + uint64_t(tok) * SLOTS * D) + tid;
    #pragma unroll
    for (uint32_t s = 0u; s < SLOTS; ++s) {
        y[s] = yp[s * (D / 4u)];
        w[s] = pesos_experts[uint64_t(tok) * SLOTS + s];
    }
    const uint2 norma = reinterpret_cast<const uint2*>(peso_norm)[tid];

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t s = 0u; s < SLOTS; ++s) {
        v[0] = fmaf(w[s], y[s].x, v[0]);
        v[1] = fmaf(w[s], y[s].y, v[1]);
        v[2] = fmaf(w[s], y[s].z, v[2]);
        v[3] = fmaf(w[s], y[s].w, v[3]);
    }
    float s2 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        v[c] = bf16_para_f32(f32_para_bf16(v[c]));
        s2 = fmaf(v[c], v[c], s2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[tid >> 5] = s2;
    if (tid < 2u) lds[6u + tid] = 0.0f;
    barreira_lds_m5();
    float total = lds[lane & 7u];
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) total += __shfl_xor(total, off, 32);
    const float inv = rsqrtf(total / float(D) + eps);

    const uint32_t o0 = f32_para_bf16(v[0] * inv * __uint_as_float(norma.x << 16));
    const uint32_t o1 = f32_para_bf16(v[1] * inv * __uint_as_float(norma.x & 0xFFFF0000u));
    const uint32_t o2 = f32_para_bf16(v[2] * inv * __uint_as_float(norma.y << 16));
    const uint32_t o3 = f32_para_bf16(v[3] * inv * __uint_as_float(norma.y & 0xFFFF0000u));
    reinterpret_cast<uint2*>(saida + uint64_t(tok) * D)[tid] = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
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
    alignas(16) __shared__ uint16_t lds_vT[DSA_TAM_VT];           // 12.0 KiB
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
    barreira_lds_m5();

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    for (uint32_t kv0 = 0u; kv0 < comp_max; kv0 += DSA_LADRILHO_KV) {
        carregar_ladrilho_kv_m5<128>(tid, kv0, comp_max, nullptr, tabela_paginas, k_fp8_pool, k_esc_pool,
                                     v_fp8_pool, v_esc_pool, lds_k, lds_vT, lds_ke, lds_ve);
        barreira_lds_m5();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q[tok_l], lds_k, l16);
        const bool valido = (t_abs < tokens) && (kv0 + l16 <= q_pos);
        ac.pesar(sc, valido, lds_ke[l16], lds_ve[l16], lds_p[tok_l], metade, l16, d_half == 0u);
        barreira_lds_m5();
        ac.somar_valores(lds_p[tok_l], lds_vT, d_base, l16);
        barreira_lds_m5();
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

constexpr uint32_t IDX_TOKENS_GRUPO = 32u;     ///< tokens por grupo de trabalho do indexador
constexpr uint32_t IDX_POSICOES_GRUPO = 256u;  ///< posições por grupo de trabalho do indexador
constexpr uint32_t IDX_PASSO_Q = 136u;         ///< 128 dimensões + 8 de folga, contra conflito de bancos da LDS

/**
 * Pontua até `sub_m` tokens pelo Lightning Indexer DSA: `sum_j w_j * ReLU(q_j . k_s)`, 4 cabeças × 128 dimensões, por WMMA.
 *
 * @param idx_q [sub_m, 4, 128] BF16 consultas do indexador para os tokens do sub-lote
 * @param idx_pesos [sub_m, 4] BF16 pesos aprendidos por cabeça
 * @param tabela_paginas mapa de páginas físicas da vaga
 * @param idx_k_fp8_pool pool `idx_k` FP8
 * @param idx_k_esc_pool pool escalas `idx_k`
 * @param pontuacoes [sub_m, stride_scores] FP32 saída por token do sub-lote
 * @param pos_base posição absoluta do token `ti = 0` no sub-lote
 * @param sub_m quantidade de tokens no sub-lote (`1..4096`)
 * @param stride_scores largura de cada linha de `pontuacoes` (`>= pos_base + sub_m`)
 * @return void
 * @llmdoc Grid: `(ceil(comp_max / 256), ceil(sub_m / 32))`, Block: `(256)`. As consultas de até 32 tokens ficam na LDS e
 *   cada onda cuida de dois ladrilhos de 16 posições, que cabem em uma página cada. A chave FP8 entra exata em BF16 e a
 *   escala multiplica o produto pronto. O score de um token não depende de `sub_m` nem dos vizinhos. `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 2)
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
    constexpr uint32_t CONSULTAS = IDX_TOKENS_GRUPO * 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t t0 = blockIdx.y * IDX_TOKENS_GRUPO;
    const uint32_t n_tok = (sub_m - t0 < IDX_TOKENS_GRUPO) ? (sub_m - t0) : IDX_TOKENS_GRUPO;
    const uint32_t comp_max = pos_base + t0 + n_tok;
    const uint32_t pos_grupo = blockIdx.x * IDX_POSICOES_GRUPO;
    if (pos_grupo >= comp_max) return;

    __shared__ uint4 lds_q_v[CONSULTAS * IDX_PASSO_Q / 8u];
    __shared__ uint2 lds_w[IDX_TOKENS_GRUPO];
    uint16_t* lds_q = reinterpret_cast<uint16_t*>(lds_q_v);

    // Chaves dos dois ladrilhos da onda: cada metade lê 64 B contíguos da posição; além do fim, relê a última página.
    const uint32_t pos_ult = (comp_max - 1u) & ~15u;
    const uint32_t onda = tid >> 5;
    uint4 cru[2][4];
    float ke[2];
    #pragma unroll
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint32_t p0 = pos_grupo + (onda + b * 8u) * 16u;
        const uint32_t p = (p0 < comp_max) ? p0 : pos_ult;
        const uint64_t tok_off = uint64_t(uint32_t(tabela_paginas[p >> 4])) * 16ull + uint64_t(l16);
        const uint4* kp = reinterpret_cast<const uint4*>(idx_k_fp8_pool + tok_off * 128ull) + metade * 4u;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) cru[b][c] = kp[c];
        ke[b] = idx_k_esc_pool[tok_off];
    }

    // Consultas do grupo: leituras além do último token repetem a primeira, e as linhas que sobram na LDS não são usadas.
    if (tid < n_tok) lds_w[tid] = reinterpret_cast<const uint2*>(idx_pesos)[t0 + tid];
    {
        uint4 q[8];
        const uint4* qp = reinterpret_cast<const uint4*>(idx_q + uint64_t(t0) * dimensoes_mistral5::DSA_IDX_DIM_Q);
        const uint32_t total = n_tok * 64u;  // pedaços de 16 B
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t i = tid + s * 256u;
            q[s] = qp[(i < total) ? i : 0u];
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t i = tid + s * 256u;
            lds_q_v[(i >> 4) * (IDX_PASSO_Q / 8u) + (i & 15u)] = q[s];
        }
    }
    barreira_lds_m5();

    const uint32_t blocos = (n_tok + 3u) >> 2;
    #pragma unroll 1
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint32_t p0 = pos_grupo + (onda + b * 8u) * 16u;
        if (p0 >= comp_max) break;
        const uint32_t pos = p0 + l16;
        const float k_esc = b ? ke[1] : ke[0];
        v16i16_m5 fk[8];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint4 r = b ? cru[1][c] : cru[0][c];
            const uint4 a0 = fp8x8_para_bf16x8_m5(make_uint2(r.x, r.y));
            const uint4 a1 = fp8x8_para_bf16x8_m5(make_uint2(r.z, r.w));
            const uint32_t meu[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
            u32x8 baixo, alto;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t viz = trocar_metades_m5(meu[i]);
                baixo[i] = metade ? viz : meu[i];
                alto[i] = metade ? meu[i] : viz;
            }
            fk[c] = __builtin_bit_cast(v16i16_m5, baixo);
            fk[c + 4u] = __builtin_bit_cast(v16i16_m5, alto);
        }
        #pragma unroll 1
        for (uint32_t g = 0u; g < blocos; ++g) {
            const uint16_t* q_bloco = lds_q + g * 16u * IDX_PASSO_Q;
            v8f32_m5 sc = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const v16i16_m5 fq = fragmento_lds_m5(q_bloco, int(l16), sub * 16, int(IDX_PASSO_Q));
                sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq, fk[sub], sc);
            }
            // A metade 0 tem as cabeças 0 e 2 de cada token; a metade 1, as cabeças 1 e 3.
            float parte[4];
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint2 w = lds_w[g * 4u + k];
                const float d0 = sc[2u * k] * k_esc;
                const float d1 = sc[2u * k + 1u] * k_esc;
                const float r0 = (d0 > 0.0f || isnan(d0)) ? d0 : 0.0f;
                const float r1 = (d1 > 0.0f || isnan(d1)) ? d1 : 0.0f;
                const float w0 = __uint_as_float(metade ? (w.x & 0xFFFF0000u) : (w.x << 16));
                const float w1 = __uint_as_float(metade ? (w.y & 0xFFFF0000u) : (w.y << 16));
                parte[k] = fmaf(w1, r1, w0 * r0);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                const float minha = metade ? parte[k + 2u] : parte[k];
                const float dada = metade ? parte[k] : parte[k + 2u];
                const float total = minha + __uint_as_float(trocar_metades_m5(__float_as_uint(dada)));
                const uint32_t ti = t0 + g * 4u + metade * 2u + k;
                const uint32_t comp = pos_base + ti + 1u;
                if (ti < sub_m && comp > uint32_t(dimensoes_mistral5::DSA_TOPK) && pos < comp) {
                    pontuacoes[uint64_t(ti) * stride_scores + pos] = total;
                }
            }
        }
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
    alignas(16) __shared__ uint16_t lds_vT[DSA_TAM_VT];            // 12.0 KiB
    alignas(16) __shared__ uint16_t lds_p[16 * DSA_PASSO_P];              // 0.75 KiB
    __shared__ float lds_ke[DSA_LADRILHO_KV];
    __shared__ float lds_ve[DSA_LADRILHO_KV];

    const uint32_t d_half = tid >> 5;
    const uint32_t d_base = d_half * 128u;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;

    carregar_consultas_m5<64>(tid, q_in + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), lds_q);
    barreira_lds_m5();

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    for (uint32_t i0 = 0u; i0 < n_sel; i0 += DSA_LADRILHO_KV) {
        carregar_ladrilho_kv_m5<64>(tid, i0, n_sel, indices_sel, tabela_paginas, k_fp8_pool, k_esc_pool,
                                    v_fp8_pool, v_esc_pool, lds_k, lds_vT, lds_ke, lds_ve);
        barreira_lds_m5();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q, lds_k, l16);
        ac.pesar(sc, (i0 + l16) < n_sel, lds_ke[l16], lds_ve[l16], lds_p, metade, l16, d_half == 0u);
        barreira_lds_m5();
        ac.somar_valores(lds_p, lds_vT, d_base, l16);
        barreira_lds_m5();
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
    alignas(16) __shared__ uint16_t lds_vT[DSA_TAM_VT];            // 12.0 KiB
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
        barreira_lds_m5();
        const v8f32_m5 sc = pontuar_ladrilho_m5(lds_q, lds_k, l16);
        ac.pesar(sc, (i0 + l16) < i_fim, lds_ke[l16], lds_ve[l16], lds_p, metade, l16, d_half == 0u);
        barreira_lds_m5();
        ac.somar_valores(lds_p, lds_vT, d_base, l16);
        barreira_lds_m5();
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
