/**
 * Kernels nativos `gfx1151` de prefill ladrilhado por WMMA `16×16×16` para o Mistral 5 Nano (`0 B/lane` spill):
 * - GEMM `MXFP4` e `INT8` ladrilhado `128×256×64` em LDS (`64×128×64` no `INT8` de até 256 linhas) com desquantização
 *   inline para BF16 (cobrindo todas as projeções densas de GDP, DSA, Dense FFN, Shared Experts, MoE gate/down/up e MTP);
 * - Latent MoE agrupado por expert em GPU (`agrupar` + `w1` em WMMA + `w2` esparso + `moe_latente_reduzir_norma_m5`
 *   determinístico), lendo cada expert MXFP4 uma vez a cada 64 tokens roteados a ele no bloco;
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

            // O máximo raramente muda depois dos primeiros ladrilhos, e multiplicar por 1 não altera o acumulado.
            if (__builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0u) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc_o[c][v] *= alpha;
            }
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

/** O que o GEMM faz com a saída: grava em BF16, soma à BF16 existente, aplica `sqReLU` clamp `16.0` ou grava em FP32. */
enum class SaidaGemmM5 : uint32_t { GRAVAR, SOMAR, SQRELU, GRAVAR_F32 };

/**
 * BF16 a mais em cada linha das ativações do prefill lidas pelos GEMMs.
 *
 * @llmdoc Linhas de um múltiplo de 256 bytes começam todas no mesmo canal de memória, e as ondas, que leem a mesma coluna de linhas
 *   diferentes, disputam poucos canais por vez. Com 128 bytes a mais, elas se espalham.
 */
constexpr uint32_t FOLGA_LINHA_M5 = 64u;

/** Tipo de um elemento da saída do GEMM. */
template <SaidaGemmM5 SAIDA>
using TipoSaidaGemmM5 = std::conditional_t<SAIDA == SaidaGemmM5::GRAVAR_F32, float, uint16_t>;

/**
 * Grava os `F × F` fragmentos `16×16` acumulados por uma onda.
 *
 * @tparam SAIDA operação sobre a saída
 * @tparam F fragmentos por lado
 * @param acc somas por fragmento de tokens e de linhas de saída
 * @param escala fator por fragmento de linhas
 * @param y [m, passo] saída, com `n` colunas usadas em cada linha
 * @param lin0 primeiro token da onda
 * @param col0 primeira linha de saída da onda
 * @param m tokens
 * @param n linhas de saída
 * @param passo elementos entre linhas de `y`
 * @param via via na onda
 * @return void
 * @llmdoc O endereço é calculado uma vez por token. Com o ladrilho inteiro dentro da matriz, nenhum elemento é testado.
 */
template <SaidaGemmM5 SAIDA, int F>
__device__ __forceinline__ void gravar_gemm_m5(const v8f32_m5 (&acc)[F][F], const float (&escala)[F], TipoSaidaGemmM5<SAIDA>* y,
                                               uint32_t lin0, uint32_t col0, uint32_t m, uint32_t n, uint32_t passo,
                                               uint32_t via) {
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    auto gravar = [&](auto inteiro) __attribute__((always_inline)) {
        TipoSaidaGemmM5<SAIDA>* linha = y + uint64_t(lin0 + metade) * passo + col0 + l16;
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                #pragma unroll
                for (int s = 0; s < F; ++s) {
                    if constexpr (!decltype(inteiro)::value) {
                        if (lin0 + uint32_t(f * 16 + 2 * v) + metade >= m || col0 + uint32_t(s * 16) + l16 >= n) continue;
                    }
                    TipoSaidaGemmM5<SAIDA>* dst = linha + s * 16;
                    const float val = acc[f][s][v] * escala[s];
                    if constexpr (SAIDA == SaidaGemmM5::SQRELU) {
                        *dst = f32_para_bf16(sqrelu_clamp_seguro_m5(val));
                    } else if constexpr (SAIDA == SaidaGemmM5::SOMAR) {
                        *dst = f32_para_bf16(bf16_para_f32(*dst) + val);
                    } else if constexpr (SAIDA == SaidaGemmM5::GRAVAR_F32) {
                        *dst = val;
                    } else {
                        *dst = f32_para_bf16(val);
                    }
                }
                linha += 2u * uint64_t(passo);
            }
        }
    };
    if (lin0 + 16u * uint32_t(F) <= m && col0 + 16u * uint32_t(F) <= n) gravar(std::true_type{});
    else gravar(std::false_type{});
}

/** Tokens de um grupo dos GEMMs com quatro fragmentos por lado. */
constexpr uint32_t GEMM_MT = 128u;

/**
 * GEMM `Y[M, N] = X[M, K] @ W_mxfp4[N, K]^T` em WMMA `16×16×16` ladrilhado `128×NT×64`, com decodificação exata
 * `MXFP4 -> BF16` em LDS (`0 B/lane` spill).
 *
 * @tparam NT linhas de saída e threads do grupo: `256` ou `128`
 * @tparam SAIDA grava, soma à saída existente ou aplica `sqReLU` clamp `16.0`
 * @param x [M, passo_x] BF16 ativações de entrada
 * @param w_pk [N, K/2] U8 pesos E2M1 empacotados (2 elementos por byte)
 * @param w_esc [N, K/32] U8 escalas UE8M0
 * @param y [M, passo_y] BF16 saída
 * @param m quantidade M de tokens
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 64)
 * @param passo_x BF16 entre linhas de `x`
 * @param passo_y BF16 entre linhas de `y`
 * @return void
 * @llmdoc Grid: `((M + 127) / 128, (N + NT - 1) / NT)`, Block: `(NT)` (`2` faixas de 64 tokens × `NT / 64` faixas de 64
 *   linhas, uma por onda). Com poucos grupos, os de `NT = 128` se dividem melhor entre os WGPs. Cada onda acumula `4 × 4` fragmentos: 8 leituras de fragmento da LDS para 16 WMMAs (com `2 × 2` eram 4 para 4, e
 *   a LDS custava quase tanto quanto a conta), e cada peso decodificado serve 128 tokens. O próximo pedaço de `K` é
 *   pedido antes da conta do atual. Linhas além de `m` ou `n` repetem a última válida e não são gravadas.
 */
template <uint32_t NT, SaidaGemmM5 SAIDA>
__global__ __launch_bounds__(NT, 2)
void mistral5_gemm_mxfp4_wmma_m5(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_esc,
    uint16_t* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t passo_x,
    uint32_t passo_y
) {
    constexpr uint32_t KT = 64u;
    constexpr int PASSO = 72;  // 64 + 8 BF16 de folga contra conflito de bancos LDS
    static_assert(NT == 128u || NT == 256u, "each lane decodes half of two weight rows");
    constexpr uint32_t VIAS_A = NT / GEMM_MT;              // vias que dividem uma linha de ativação
    constexpr int BLOCOS_A = 8 / int(VIAS_A);              // blocos de 8 BF16 de cada via
    typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));

    alignas(16) __shared__ uint16_t lds_a[GEMM_MT * PASSO];  // 18 KiB
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];       // 18 ou 36 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t m0 = blockIdx.x * GEMM_MT;
    const uint32_t n0 = blockIdx.y * NT;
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

    // Ativação: 32 ou 64 BF16 de uma linha por thread. Pesos: duas threads vizinhas dividem os 32 bytes de uma linha, e cada uma
    // cuida de duas linhas.
    const uint32_t row_a = tid / VIAS_A;
    const uint32_t col_a = (tid % VIAS_A) * 32u;
    const uint32_t la = (m0 + row_a < m) ? (m0 + row_a) : (m - 1u);
    const v4u32* xa = reinterpret_cast<const v4u32*>(x + uint64_t(la) * passo_x + col_a);
    v4u32* dst_a = reinterpret_cast<v4u32*>(lds_a + row_a * uint32_t(PASSO) + col_a);
    const uint32_t meia = tid & 1u;
    const uint32_t row_w[2] = {tid >> 1, (tid >> 1) + NT / 2u};
    const uint32_t lw[2] = {(n0 + row_w[0] < n) ? (n0 + row_w[0]) : (n - 1u), (n0 + row_w[1] < n) ? (n0 + row_w[1]) : (n - 1u)};

    v4u32 a[BLOCOS_A], pk[2];
    uint32_t e[2];
    auto ler = [&](uint32_t k0) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < BLOCOS_A; ++i) a[i] = xa[(k0 >> 3) + uint32_t(i)];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            pk[h] = *reinterpret_cast<const v4u32*>(w_pk + uint64_t(lw[h]) * (k >> 1) + (k0 >> 1) + meia * 16u);
            e[h] = uint32_t(w_esc[uint64_t(lw[h]) * grupos_k + (k0 >> 5) + meia]);
        }
    };

    ler(0u);
    for (uint32_t k0 = 0u; k0 < k; k0 += KT) {
        #pragma unroll
        for (int i = 0; i < BLOCOS_A; ++i) dst_a[i] = a[i];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 w_bf16[4];
            decodificar_grupo_mxfp4_bf16_m5(make_uint4(pk[h].x, pk[h].y, pk[h].z, pk[h].w), e[h], w_bf16);
            uint4* dst_w = reinterpret_cast<uint4*>(lds_w + row_w[h] * uint32_t(PASSO) + meia * 32u);
            #pragma unroll
            for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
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

    const float escala[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (ativa) gravar_gemm_m5<SAIDA, 4>(acc, escala, y, m0 + linha_m, n0 + linha_n, m, n, passo_y, via);
}

/** @return uint32_t threads de um grupo de `mistral5_gemm_int8_wmma_m5`: uma onda por `16F` tokens × `16F` linhas */
constexpr uint32_t threads_gemm_int8_m5(int f, uint32_t nt) { return 2u * (nt / (16u * uint32_t(f))) * 32u; }

/**
 * GEMM `Y[M, N] = X[M, K] @ W_int8[N, K]^T` em WMMA `16×16×16` com conversão exata `INT8 -> BF16` em LDS e escala por canal
 * aplicada no epílogo (`0 B/lane` spill).
 *
 * @tparam F fragmentos WMMA por lado em cada onda: `4` = 128 tokens por grupo; `2` = 64
 * @tparam NT linhas de saída do grupo: `256` ou `128` com `F = 4`, `128` com `F = 2`
 * @tparam SAIDA operação sobre a saída
 * @param x [M, passo_x] BF16 ativações de entrada
 * @param w_i8 [N, K] int8 pesos quantizados por canal
 * @param esc [N] FP32 escalas por linha de saída
 * @param y [M, passo_y] saída BF16, ou FP32 com `GRAVAR_F32`
 * @param m quantidade M de tokens
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 32)
 * @param passo_x BF16 entre linhas de `x`
 * @param passo_y elementos entre linhas de `y`
 * @return void
 * @llmdoc Grid: `((M + 32F - 1) / 32F, (N + NT - 1) / NT)`, Block: `(4 NT / F)` (`2` faixas de tokens × `NT / 16F` de linhas, uma por
 *   onda). Com `F = 4` cada leitura de fragmento da LDS e cada peso convertido servem o dobro de WMMAs; `F = 2` rende mais em
 *   matrizes estreitas, onde os grupos grandes não ocupariam a GPU. Como `|int8| <= 127` cabe exato nos 7 bits de mantissa do
 *   BF16, a conversão é sem perda. Linhas além de `m` ou `n` repetem a última válida e não são gravadas.
 */
template <int F, uint32_t NT, SaidaGemmM5 SAIDA>
__global__ __launch_bounds__(threads_gemm_int8_m5(F, NT), 2)
void mistral5_gemm_int8_wmma_m5(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ esc,
    TipoSaidaGemmM5<SAIDA>* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t passo_x,
    uint32_t passo_y
) {
    static_assert((F == 4 && (NT == 128u || NT == 256u)) || (F == 2 && NT == 128u), "unsupported INT8 tile");
    constexpr uint32_t MT = 32u * uint32_t(F);
    constexpr uint32_t KT = 64u;
    constexpr int PASSO = 72;
    constexpr uint32_t VIAS_A = threads_gemm_int8_m5(F, NT) / MT;  // vias que dividem uma linha de ativação
    constexpr uint32_t VIAS_W = threads_gemm_int8_m5(F, NT) / NT;  // vias que dividem uma linha de pesos
    constexpr int BLOCOS_A = 8 / int(VIAS_A);              // blocos de 8 BF16 de cada via
    constexpr int BLOCOS_W = 4 / int(VIAS_W);              // blocos de 16 INT8 de cada via
    constexpr uint32_t FAIXA = 16u * uint32_t(F);          // tokens e linhas de saída de uma onda

    alignas(16) __shared__ uint16_t lds_a[MT * PASSO];     // 9 ou 18 KiB
    alignas(16) __shared__ uint16_t lds_w[NT * PASSO];     // 18 ou 36 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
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
    const uint16_t* xa = x + uint64_t(la) * passo_x + col_a;
    const int8_t* wa = w_i8 + uint64_t(lw) * k + col_w;

    // `K` é múltiplo de 32: o último pedaço pode ter só metade, e os blocos de 16 B além dela viram zero.
    uint4 a[BLOCOS_A], w[BLOCOS_W];
    auto dentro_a = [&](uint32_t k0, int i) __attribute__((always_inline)) { return k0 + col_a + uint32_t(i) * 8u < k; };
    auto dentro_w = [&](uint32_t k0, int i) __attribute__((always_inline)) { return k0 + col_w + uint32_t(i) * 16u < k; };
    auto ler = [&](uint32_t k0) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < BLOCOS_A; ++i) {
            a[i] = *reinterpret_cast<const uint4*>(xa + (dentro_a(k0, i) ? (k0 + uint32_t(i) * 8u) : 0u));
        }
        #pragma unroll
        for (int i = 0; i < BLOCOS_W; ++i) {
            w[i] = *reinterpret_cast<const uint4*>(wa + (dentro_w(k0, i) ? (k0 + uint32_t(i) * 16u) : 0u));
        }
    };

    ler(0u);
    for (uint32_t k0 = 0u; k0 < k; k0 += KT) {
        // Grava em LDS o ladrilho já lido e pede o próximo antes do WMMA, para a leitura correr junto com a conta.
        uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a * uint32_t(PASSO) + col_a);
        uint4* dst_w = reinterpret_cast<uint4*>(lds_w + row_w * uint32_t(PASSO) + col_w);
        #pragma unroll
        for (int i = 0; i < BLOCOS_A; ++i) dst_a[i] = dentro_a(k0, i) ? a[i] : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < BLOCOS_W; ++i) {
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

    float escala[F];
    #pragma unroll
    for (int s = 0; s < F; ++s) {
        const uint32_t col_n = n0 + linha_n + uint32_t(s * 16) + l16;
        escala[s] = esc[(col_n < n) ? col_n : (n - 1u)];
    }
    if (ativa) gravar_gemm_m5<SAIDA, F>(acc, escala, y, m0 + linha_m, n0 + linha_n, m, n, passo_y, via);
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

constexpr uint32_t MOE_W1_BYTES_LDS = 30720u;  ///< bytes de LDS de `corpo_moe_w1_passa_m5`

/**
 * Núcleo de uma única passada (`<= 64` tokens) de 128 linhas de `w1` de um expert MoE, com política de cache de pesos
 * selecionada em tempo de compilação (`CACHEAR_W = true` para experts multi-passada que compartilham pesos na L2/MALL;
 * `false` usa `carregar_peso_nt` para experts de 1 passada sem poluir a MALL).
 *
 * @tparam CACHEAR_W verdadeiro para leituras cacheáveis L2/MALL; falso para non-temporal
 * @param bloco_n bloco de 128 linhas de saída
 * @param exp_id expert (`0..511`)
 * @param p0 primeiro par da passada dentro do expert (`0, 64, 128, ...`)
 * @param cnt total de pares do expert
 * @param base_par primeiro par global do expert (`off_exp[exp_id]`)
 * @param lds `MOE_W1_BYTES_LDS` bytes de LDS, alinhados a 16
 * @param usadas [4096 / 16] uint16 da passada: um bit por linha de saída com ativação diferente de zero em algum token
 * @return void
 * @llmdoc Mantém exatamente a ordem de redução `K` (`KT = 64`) e o layout `pos_moe_h_m5` da versão serial (`δ = 0`),
 *   com zero desvio no laço quente e `0 B/lane` de spill.
 */
template <bool CACHEAR_W>
__device__ __forceinline__ void corpo_moe_w1_passa_m5(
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
    uint16_t* __restrict__ h_out,
    uint16_t* __restrict__ usadas
) {
    using namespace dimensoes_mistral5;
    constexpr uint32_t N = uint32_t(MOE_INTERMEDIARIO);
    constexpr uint32_t K = uint32_t(MOE_LATENTE);
    constexpr uint32_t GRUPOS_K = K / 32u;
    constexpr uint32_t MT = 64u;
    constexpr uint32_t NT = 128u;
    constexpr uint32_t KT = 64u;
    constexpr int PASSO = 72;                              // 64 + 8 BF16 de folga contra conflito de bancos LDS
    constexpr uint32_t KB = 2u * KT;                       // colunas por leva de leituras de pesos
    static_assert(N % NT == 0u && K % (2u * KB) == 0u, "expert tiles must divide N and K");

    uint16_t* lds_a = static_cast<uint16_t*>(lds);         // 9 KiB
    uint16_t* lds_w = lds_a + MT * PASSO;                  // 18 KiB
    uint8_t* lds_e = reinterpret_cast<uint8_t*>(lds_w + NT * PASSO);  // 3 KiB
    static_assert((MT + NT) * PASSO * 2u + NT * GRUPOS_K == MOE_W1_BYTES_LDS, "expert LDS layout");

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t linha0 = bloco_n * NT;
    // Linha do ladrilho e grupo de 32 colunas do pedaço de 64 cujos pesos esta thread decodifica.
    const uint32_t row_w = tid >> 1;
    const uint32_t half_k = tid & 1u;
    const uint32_t row_a = tid >> 2;                       // 0..63
    const uint32_t col_a = (tid & 3u) * 16u;
    const uint64_t linha_abs0 = uint64_t(exp_id) * N + linha0;
    const uint32_t w32_exp = uint32_t((linha_abs0 * GRUPOS_K) >> 5);
    const uint8_t* w_lin = dados + (linha_abs0 + row_w) * uint64_t(K / 2u) + half_k * 16u;

    const uint32_t nt = (cnt - p0 < MT) ? (cnt - p0) : MT;
    const uint32_t nf = (nt + 15u) >> 4;
    // Linha sem token repete a última válida: o resultado dela não é gravado, e a leitura sem desvio deixa o compilador
    // saber quantas leituras mais novas estão em voo (com desvio, ele espera todas a cada pedaço).
    const uint32_t lin_a = (row_a < nt) ? row_a : (nt - 1u);
    const uint16_t* x_lin = x + uint64_t(pares_tok[base_par + p0 + lin_a]) * K + col_a;
    auto ler_a = [&](uint32_t k0, uint4& a, uint4& b) __attribute__((always_inline)) {
        const uint4* src = reinterpret_cast<const uint4*>(x_lin + k0);
        a = src[0];
        b = src[1];
    };

    v8f32_m5 acc[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) acc[f] = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};

    // Uma leva de pesos: cacheável L2/MALL quando há múltiplas passadas do mesmo expert; NT em passada única.
    auto ler_w = [&](uint32_t k0, uint4& w0, uint4& w1) __attribute__((always_inline)) {
        const uint8_t* src = w_lin + (k0 >> 1);
        auto um = [](const uint8_t* p) __attribute__((always_inline)) {
            return CACHEAR_W ? *reinterpret_cast<const uint4*>(p) : carregar_peso_nt(p);
        };
        w0 = um(src);
        w1 = um(src + 32u);
    };

    // 128 linhas × 24 escalas contíguas = 96 blocos de 32, 12 por onda.
    auto carregar_escalas = [&]() __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t leva = 0u; leva < 2u; ++leva) {
            const uint32_t rel = onda * 12u + leva * 6u;
            uint32_t e6[6];
            ::mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<MOE_W1_SB_POR_BANCO, 6>(delta_smem, w32_exp + rel, lane, e6);
            #pragma unroll
            for (uint32_t q = 0u; q < 6u; ++q) lds_e[(rel + q) * 32u + lane] = uint8_t(e6[q]);
        }
        barreira_lds_m5();
    };

    // Dois pedaços de ativações e duas rajadas de pesos em voo. Os registradores alternam por nome: copiar uma leitura
    // pendente forçaria a espera.
    uint4 a0p, a1p, a0i, a1i;
    uint4 wp0, wp1, wi0, wi1;
    ler_w(0u, wp0, wp1);
    ler_a(0u, a0p, a1p);
    ler_a(KT, a0i, a1i);
    ler_w(KB, wi0, wi1);
    carregar_escalas();

    // Coluna da próxima leitura: depois da última, relê a última, já em cache, em vez de repetir o laço numa cauda sem leituras.
    auto adiante = [](uint32_t k, uint32_t ultima) __attribute__((always_inline)) { return (k < ultima) ? k : ultima; };
    auto passo = [&](uint32_t k0, uint4& a0, uint4& a1, const uint4& pk) __attribute__((always_inline)) {
        {
            uint4* dst_a = reinterpret_cast<uint4*>(lds_a + row_a * uint32_t(PASSO) + col_a);
            dst_a[0] = a0;
            dst_a[1] = a1;
            const uint32_t e = uint32_t(lds_e[row_w * GRUPOS_K + (k0 >> 5) + half_k]);
            uint4 w_bf16[4];
            decodificar_grupo_mxfp4_bf16_m5(pk, e, w_bf16);
            uint4* dst_w = reinterpret_cast<uint4*>(lds_w + row_w * uint32_t(PASSO) + half_k * 32u);
            #pragma unroll
            for (int d = 0; d < 4; ++d) dst_w[d] = w_bf16[d];
        }
        ler_a(adiante(k0 + 2u * KT, K - KT), a0, a1);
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
    auto bloco = [&](uint32_t k0, uint4& w0, uint4& w1) __attribute__((always_inline)) {
        passo(k0, a0p, a1p, w0);
        passo(k0 + KT, a0i, a1i, w1);
        ler_w(adiante(k0 + 2u * KB, K - KB), w0, w1);
    };
    // O corpo aparece uma vez só no código. Repetido para as últimas rajadas, ele quase enche o cache de instruções (32 KiB), e o
    // tempo passa a depender do endereço em que o kernel cai no binário.
    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < K; k0 += 2u * KB) {
        bloco(k0, wp0, wp1);
        bloco(k0 + KB, wi0, wi1);
    }

    // Os tokens da via ficam a 128 BF16 um do outro no ladrilho: um endereço só serve a todos.
    uint16_t* h_via = h_out + pos_moe_h_m5(base_par + p0, nt, metade, linha0 + onda * 16u + l16);
    uint32_t algum = 0u;
    #pragma unroll
    for (uint32_t f = 0u; f < 4u; ++f) {
        #pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) {
            const uint32_t par = f * 8u + v;
            if (2u * par + metade >= nt) continue;
            const uint16_t valor = f32_para_bf16(sqrelu_clamp_seguro_m5(acc[f][v]));
            h_via[par * 128u] = valor;
            algum |= valor;
        }
    }
    const uint32_t linhas = __builtin_amdgcn_ballot_w32(algum != 0u);
    if (lane == 0u) usadas[linha0 / 16u + onda] = uint16_t(linhas | (linhas >> 16));
}

/**
 * Projeção `w1` (`768 -> 4096`, com `sqReLU` clamp) dos experts do Latent MoE em WMMA `16×16×16`, em passadas paralelas de até
 * `64` tokens.
 *
 * @tparam CACHEAR_W verdadeiro para leituras cacheáveis L2/MALL (blocos grandes com múltiplas passadas por expert);
 *   falso para non-temporal (blocos pequenos `<= 512` tokens)
 * @param x [M, 768] BF16 latente de entrada
 * @param dados `[512, 4096, 384]` U8 pesos MXFP4 por linha
 * @param delta_smem escalas em Delta-E8M0
 * @param cnt_exp [512] uint32 pares por expert
 * @param off_exp [512] uint32 primeiro par de cada expert
 * @param pares_tok [M * 10] uint16 token de cada par
 * @param h_out [M * 10, 4096] BF16 saída em ladrilhos por passada (`pos_moe_h_m5`)
 * @param passa_exp [passas_max] uint16 `expert_id` de cada passada paralela
 * @param passa_p0 [passas_max] uint16 deslocamento inicial (`0, 64, ...`) de cada passada
 * @param num_passas [1] uint32 quantidade efetiva de passadas ativas
 * @param usadas [passas_max, 4096 / 16] uint16 saída: linhas com alguma ativação diferente de zero, por passada
 * @return void
 * @llmdoc Grid: `(4096 / 128, passas_max)`, Block: `(256)` (`8` waves32 × `16` linhas de saída), `0 B/lane` spill. `blockIdx.x`
 *   percorre `bloco_n` (reuso `32×` de `x` na L2), enquanto `blockIdx.y` agrupa passadas contíguas do mesmo expert lado a lado
 *   para compartilhar pesos na L2/MALL (`δ = 0`).
 */
template <bool CACHEAR_W>
__global__ __launch_bounds__(256, 2)
void moe_latente_w1_wmma_m5(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ dados,
    const uint8_t* __restrict__ delta_smem,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    uint16_t* __restrict__ h_out,
    const uint16_t* __restrict__ passa_exp,
    const uint16_t* __restrict__ passa_p0,
    const uint32_t* __restrict__ num_passas,
    uint16_t* __restrict__ usadas
) {
    const uint32_t passa_idx = blockIdx.y;
    if (passa_idx >= num_passas[0]) return;
    const uint32_t exp_id = uint32_t(passa_exp[passa_idx]);
    const uint32_t p0 = uint32_t(passa_p0[passa_idx]);
    const uint32_t cnt = cnt_exp[exp_id];
    if (p0 >= cnt) return;
    __shared__ uint4 lds[MOE_W1_BYTES_LDS / 16u];
    corpo_moe_w1_passa_m5<CACHEAR_W>(blockIdx.x, exp_id, p0, cnt, off_exp[exp_id], lds, x, dados, delta_smem, pares_tok, h_out,
                                         usadas + passa_idx * (uint32_t(dimensoes_mistral5::MOE_INTERMEDIARIO) / 16u));
}

/**
 * Projeção `w2` (`4096 -> 768`) dos experts do Latent MoE no prefill, somando só as ativações que não são zero (~12% delas).
 *
 * @param h `[M * 10, 4096]` BF16 saída de `w1`, em ladrilhos por passada (`pos_moe_h_m5`)
 * @param dados `[512, 4096, 384]` U8 pesos MXFP4 por coluna
 * @param escalas `[512, 128, 384]` U8 expoentes de 4 bits por coluna, seguidos de `[512, 128]` U8 bases por bloco
 * @param cnt_exp [512] uint32 pares por expert
 * @param off_exp [512] uint32 primeiro par de cada expert
 * @param pares_tok [M * 10] uint16 token de cada par
 * @param pares_slot [M * 10] uint8 slot (`0..9`) de cada par
 * @param y_parcial_f32 [M, 10, 768] FP32 saída, pronta para `moe_latente_reduzir_norma_m5`
 * @param passa_exp [passas_max] uint16 `expert_id` de cada passada
 * @param passa_p0 [passas_max] uint16 deslocamento inicial (`0, 64, ...`) de cada passada
 * @param num_passas [1] uint32 quantidade efetiva de passadas ativas
 * @param usadas [passas_max, 4096 / 16] uint16 colunas com alguma ativação diferente de zero, por passada de `w1`
 * @return void
 * @llmdoc Grid: `(768 / 256, passas_max)`, Block: `(512)`, `0 B/lane` spill. O grupo atende duas passadas vizinhas do mesmo expert
 *   (até 128 tokens), para ler os pesos uma vez só; o da segunda passada não faz nada. Com poucos tokens, muitas colunas não têm
 *   ativação: a via delas relê os expoentes, já em cache, no lugar dos pesos, sem desvio no laço. Decodifica 64 colunas x 256 linhas por
 *   passo na LDS, uma adiante da conta. Cada onda atende os tokens `onda + 16 j` e, em cada um, soma as colunas que contam duas
 *   a duas com `v_dot2_f32_f16`, 8 linhas por via. O peso `E2M1 * 2^(nibble - 13)` cabe exato no byte alto do FP16. A
 *   ativação vai a FP16 com a maior base do expert em `2^7`: o que se perde ali fica abaixo do arredondamento da soma FP32.
 */
__global__ __launch_bounds__(512, 1)
void moe_latente_w2_prefill_m5(
    const uint16_t* __restrict__ h,
    const uint8_t* __restrict__ dados,
    const uint8_t* __restrict__ escalas,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    const uint8_t* __restrict__ pares_slot,
    float* __restrict__ y_parcial_f32,
    const uint16_t* __restrict__ passa_exp,
    const uint16_t* __restrict__ passa_p0,
    const uint32_t* __restrict__ num_passas,
    const uint16_t* __restrict__ usadas
) {
    using namespace dimensoes_mistral5;
    constexpr uint32_t K = uint32_t(MOE_INTERMEDIARIO);
    constexpr uint32_t LINHAS = 256u;                      // linhas de saída por grupo, 8 por via
    constexpr uint32_t KT = 64u;                           // colunas por passo
    constexpr uint32_t PASSOS = K / KT;
    constexpr uint32_t K_ESC = 1024u;                      // colunas cobertas por cada leitura de expoentes
    constexpr uint32_t PASSOS_ESC = K_ESC / KT;
    constexpr uint32_t PASSADA = 64u;                      // tokens por passada de `w1`
    constexpr uint32_t ONDAS = 16u;
    constexpr uint32_t TOKENS_ONDA = 2u * PASSADA / ONDAS;
    static_assert(uint32_t(MOE_LATENTE) % LINHAS == 0u, "row groups must divide the latent size");
    alignas(16) __shared__ uint4 lds_e[256];               // 32 blocos x 256 linhas de 4 bits
    alignas(16) __shared__ uint8_t lds_w[2][KT][LINHAS];   // byte alto dos pesos FP16

    const uint32_t passa_idx = blockIdx.y;
    if (passa_idx >= num_passas[0]) return;
    const uint32_t exp_id = __builtin_amdgcn_readfirstlane(uint32_t(passa_exp[passa_idx]));
    const uint32_t p0 = __builtin_amdgcn_readfirstlane(uint32_t(passa_p0[passa_idx]));
    const uint32_t cnt = __builtin_amdgcn_readfirstlane(cnt_exp[exp_id]);
    if (p0 >= cnt || p0 % (2u * PASSADA) != 0u) return;
    const uint32_t par0 = __builtin_amdgcn_readfirstlane(off_exp[exp_id]) + p0;
    const uint32_t nt = (cnt - p0 < 2u * PASSADA) ? (cnt - p0) : (2u * PASSADA);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t bloco_n = blockIdx.x;

    // Grupos vizinhos começam em colunas diferentes, para não disputar os mesmos canais de memória.
    const uint32_t giro = ((bloco_n + exp_id) & 3u) * K_ESC;
    auto coluna = [&](uint32_t passo) __attribute__((always_inline)) { return (passo * KT + giro) & (K - 1u); };

    // Bases dos 128 blocos de 32 colunas, 4 por via, e a maior delas.
    const uint32_t bases = reinterpret_cast<const uint32_t*>(escalas + uint64_t(EXPERTS) * MOE_W2_BYTES_ESC_EXPERT +
                                                             exp_id * uint32_t(MOE_W2_GRUPOS_K))[lane];

    // A via lê 32 linhas de uma coluna do passo e o par de colunas `2 lane` de cada token.
    const uint32_t trecho = tid & 7u;
    const uint8_t* w_col = dados + (uint64_t(exp_id) * K + (tid >> 3)) * MOE_W2_BYTES_COLUNA + bloco_n * (LINHAS / 2u) + trecho * 16u;
    // Colunas em uso das 4 desta onda: a via `v` guarda as dos ladrilhos `2 v` e `2 v + 1`, 4 bits cada.
    const uint16_t* usadas_a = usadas + passa_idx * (K / 16u) + lane * 8u + (onda >> 2);
    const uint16_t* usadas_b = usadas_a + ((nt > PASSADA) ? (K / 16u) : 0u);
    const uint32_t em_uso = (((uint32_t(usadas_a[0]) | usadas_b[0]) >> ((onda & 3u) * 4u)) & 15u) |
                            ((((uint32_t(usadas_a[4]) | usadas_b[4]) >> ((onda & 3u) * 4u)) & 15u) << 4);
    const uint8_t* e_col = escalas + uint64_t(exp_id) * MOE_W2_BYTES_ESC_EXPERT + ((tid >> 3) & 31u) * MOE_W2_BYTES_COLUNA +
                           bloco_n * (LINHAS / 2u) + trecho * 16u;
    auto ler_e = [&](uint32_t q) __attribute__((always_inline)) {
        return *reinterpret_cast<const uint4*>(e_col + (coluna(q * PASSOS_ESC) / 32u) * MOE_W2_BYTES_COLUNA);
    };
    auto ler_w = [&](uint32_t passo) __attribute__((always_inline)) {
        const uint32_t col0 = coluna((passo < PASSOS) ? passo : (PASSOS - 1u));
        const uint32_t bits = __builtin_amdgcn_readlane(em_uso, col0 / (2u * KT)) >> ((col0 / KT & 1u) * 4u);
        const bool usa = ((bits >> ((tid >> 3) & 3u)) & 1u) != 0u;
        return *reinterpret_cast<const uint4*>(usa ? (w_col + col0 * MOE_W2_BYTES_COLUNA) : e_col);
    };
    const uint32_t* h_par = reinterpret_cast<const uint32_t*>(h + uint64_t(par0) * K) + lane;
    auto ler_h = [&](uint32_t passo, uint32_t (&v)[TOKENS_ONDA]) __attribute__((always_inline)) {
        const uint32_t ladrilho = coluna((passo < PASSOS) ? passo : (PASSOS - 1u)) / KT;
        #pragma unroll
        for (uint32_t j = 0u; j < TOKENS_ONDA; ++j) {
            const uint32_t lin_j = onda + ONDAS * j;
            const uint32_t lin = (lin_j < nt) ? lin_j : (nt - 1u);
            const uint32_t ini = lin & ~(PASSADA - 1u);     // primeiro token da passada dele, cujos ladrilhos têm `n_pas` linhas
            const uint32_t n_pas = (nt - ini < PASSADA) ? (nt - ini) : PASSADA;
            v[j] = h_par[ini * (K / 2u) + (ladrilho * n_pas + (lin - ini)) * (KT / 2u)];
        }
    };

    uint4 wp, wi;                                          // pesos do próximo passo par e do próximo ímpar
    uint32_t hp[TOKENS_ONDA], hi[TOKENS_ONDA];             // ativações do próximo passo par e do próximo ímpar
    uint4 esc = ler_e(0u);
    wp = ler_w(0u);
    ler_h(0u, hp);
    wi = ler_w(1u);
    #pragma unroll
    for (uint32_t j = 0u; j < TOKENS_ONDA; ++j) hi[j] = 0u;

    uint32_t base_max = 0u;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t v = (bases >> (b * 8u)) & 0xFFu;
        base_max = (v > base_max) ? v : base_max;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const uint32_t v = __shfl_xor(base_max, off, 32);
        base_max = (v > base_max) ? v : base_max;
    }
    base_max = __builtin_amdgcn_readfirstlane(base_max);

    float acc[TOKENS_ONDA][8];
    #pragma unroll
    for (uint32_t j = 0u; j < TOKENS_ONDA; ++j) {
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) acc[j][r] = 0.0f;
    }

    // 32 pesos de uma coluna para a LDS: linhas pares numa palavra, ímpares na seguinte.
    auto decodificar = [&](const uint4& w, const uint4& e, uint8_t* destino) __attribute__((always_inline)) {
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        const uint32_t es[4] = {e.x, e.y, e.z, e.w};
        uint32_t r[8];
        #pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
            #pragma unroll
            for (uint32_t alto = 0u; alto < 2u; ++alto) {
                const uint32_t mag = (alto ? (ws[d] >> 4) : ws[d]) & 0x07070707u;
                const uint32_t sinal = (alto ? ws[d] : (ws[d] << 4)) & 0x80808080u;
                const uint32_t valor = __builtin_amdgcn_perm(0x12100E0Cu, 0x0A080400u, mag);
                const uint32_t vale = __builtin_amdgcn_perm(0x3C3C3C3Cu, 0x3C3C3C00u, mag);
                r[2u * d + alto] = valor + ((alto ? (es[d] >> 2) : (es[d] << 2)) & vale) + sinal;
            }
        }
        uint4* dst = reinterpret_cast<uint4*>(destino);
        dst[0] = make_uint4(r[0], r[1], r[2], r[3]);
        dst[1] = make_uint4(r[4], r[5], r[6], r[7]);
    };

    // Soma do passo `passo`, cujas ativações estão em `v` e cujos pesos estão em `lds_w[passo & 1]`.
    auto somar = [&](uint32_t passo, const uint32_t (&v)[TOKENS_ONDA]) __attribute__((always_inline)) {
        const uint32_t bloco = coluna(passo) / 32u;
        const uint32_t base2 = __builtin_amdgcn_readlane(bases, bloco >> 2) >> ((bloco & 2u) * 8u);
        const uint32_t b0 = base2 & 0xFFu, b1 = (base2 >> 8) & 0xFFu;
        const float fator = __uint_as_float((((lane < 16u) ? b0 : b1) + 134u - base_max) << 23);
        const uint8_t* w_via = &lds_w[passo & 1u][0][lane * 8u];
        #pragma unroll
        for (uint32_t j = 0u; j < TOKENS_ONDA; ++j) {
            const meio2_m5 hm = {static_cast<_Float16>(__uint_as_float(v[j] << 16) * fator),
                                 static_cast<_Float16>(__uint_as_float(v[j] & 0xFFFF0000u) * fator)};
            const uint32_t hb = __builtin_bit_cast(uint32_t, hm);
            // Colunas pares na metade baixa de `hb`, ímpares na alta; cada paridade é somada duas a duas.
            const bool ausente = onda + ONDAS * j >= nt;
            auto somar_metade = [&](uint32_t resta, uint32_t impar) __attribute__((always_inline)) {
                constexpr uint32_t SEL[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
                while (resta != 0u) {
                    const uint32_t i0 = uint32_t(__builtin_ctz(resta));
                    resta &= resta - 1u;
                    const uint32_t i1 = (resta != 0u) ? uint32_t(__builtin_ctz(resta)) : i0;
                    const uint32_t h0 = __builtin_amdgcn_readlane(hb, i0);
                    const uint32_t h1 = (resta != 0u) ? __builtin_amdgcn_readlane(hb, i1) : 0u;
                    resta &= resta - 1u;
                    const uint2 a = *reinterpret_cast<const uint2*>(w_via + impar * LINHAS + i0 * (2u * LINHAS));
                    const uint2 b = *reinterpret_cast<const uint2*>(w_via + impar * LINHAS + i1 * (2u * LINHAS));
                    const meio2_m5 hh = __builtin_bit_cast(meio2_m5, impar ? ((h0 >> 16) | (h1 & 0xFFFF0000u)) : ((h0 & 0xFFFFu) | (h1 << 16)));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const meio2_m5 pares = __builtin_bit_cast(meio2_m5, __builtin_amdgcn_perm(b.x, a.x, SEL[q]));
                        const meio2_m5 impares = __builtin_bit_cast(meio2_m5, __builtin_amdgcn_perm(b.y, a.y, SEL[q]));
                        acc[j][2u * q] = __builtin_amdgcn_fdot2(pares, hh, acc[j][2u * q], false);
                        acc[j][2u * q + 1u] = __builtin_amdgcn_fdot2(impares, hh, acc[j][2u * q + 1u], false);
                    }
                }
            };
            const uint32_t m0 = __builtin_amdgcn_ballot_w32((hb & 0x00007FFFu) != 0u);
            const uint32_t m1 = __builtin_amdgcn_ballot_w32((hb & 0x7FFF0000u) != 0u);
            somar_metade(ausente ? 0u : m0, 0u);
            somar_metade(ausente ? 0u : m1, 1u);
        }
    };

    // Passo `d`: decodifica as colunas dele, pede as de `d + 2` e soma o passo anterior, já na LDS desde a última barreira.
    auto passo = [&](uint32_t d, uint4& w, uint32_t (&v)[TOKENS_ONDA]) __attribute__((always_inline)) {
        const uint32_t s = d & (PASSOS_ESC - 1u);
        const uint32_t col = tid >> 3;
        decodificar(w, lds_e[(2u * s + (col >> 5)) * 8u + trecho], &lds_w[d & 1u][col][trecho * 32u]);
        w = ler_w(d + 2u);
        if (d > 0u) somar(d - 1u, v);
        ler_h(d + 1u, v);
        barreira_lds_m5();
    };
    #pragma nounroll
    for (uint32_t q = 0u; q < K / K_ESC; ++q) {
        if (tid < 256u) lds_e[tid] = esc;
        esc = ler_e((q + 1u) & (K / K_ESC - 1u));
        barreira_lds_m5();
        #pragma nounroll
        for (uint32_t s = 0u; s < PASSOS_ESC; s += 2u) {
            passo(q * PASSOS_ESC + s, wp, hi);
            passo(q * PASSOS_ESC + s + 1u, wi, hp);
        }
    }
    somar(PASSOS - 1u, hi);

    const float volta = __uint_as_float((base_max + 6u) << 23);
    #pragma unroll
    for (uint32_t j = 0u; j < TOKENS_ONDA; ++j) {
        const uint32_t lin = onda + ONDAS * j;
        if (lin >= nt) break;
        const uint64_t slot_abs = uint64_t(pares_tok[par0 + lin]) * uint64_t(TOPK) + uint64_t(pares_slot[par0 + lin]);
        float4* dst = reinterpret_cast<float4*>(y_parcial_f32 + slot_abs * uint32_t(MOE_LATENTE) + bloco_n * LINHAS + lane * 8u);
        dst[0] = make_float4(acc[j][0] * volta, acc[j][1] * volta, acc[j][2] * volta, acc[j][3] * volta);
        dst[1] = make_float4(acc[j][4] * volta, acc[j][5] * volta, acc[j][6] * volta, acc[j][7] * volta);
    }
}

/** Argumentos de `corpo_gdp_recorrencia_m5`, para os kernels que levam o GDP junto. */
struct ArgsGdpM5 {
    const uint16_t* entrada_in;
    const uint16_t* peso_conv;
    const float* estado_conv;
    float* estado_conv_saida;           ///< pode ser `estado_conv`
    const uint16_t* beta_decay_bruto;
    const uint16_t* a_log;
    const uint16_t* dt_bias;
    const uint16_t* o_norm_peso;
    const float* estado_s;
    float* estado_s_saida;              ///< pode ser `estado_s`
    uint16_t* saida_o;
    uint32_t tokens;
    float eps_norm;
    float* snap_s;                      ///< `[snap_qtd, stride_snap_s]` estado `S` após cada token guardado, ou nullptr
    uint64_t stride_snap_s = 0ull;
    float* snap_conv;                   ///< `[snap_qtd, stride_snap_conv]` estado da convolução, ou nullptr
    uint64_t stride_snap_conv = 0ull;
    uint32_t snap_ini = 0u;             ///< primeiro token guardado
    uint32_t snap_qtd = 1u;             ///< tokens guardados em sequência
    uint32_t snap_desl = 0u;            ///< posição do primeiro deles no anel de 4 versões
    uint32_t snap_outro = SNAP_NENHUM;  ///< mais um token guardado, no banco seguinte ao do primeiro
};

/**
 * Recorrência GDP de um bloco físico do decode junto com o roteador do MoE do mesmo bloco.
 *
 * @param g argumentos da recorrência GDP
 * @param logits [M, 512] FP32 logits do roteador; demais parâmetros como em `corpo_moe_roteador_m5`
 * @return void
 * @llmdoc Grid: `(24 + g.tokens)`, Block: `(256)`: os 24 primeiros grupos são as cabeças GDP; cada um dos demais atende um
 *   token do roteador com a primeira onda. `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
void gdp_com_roteador_m5(ArgsGdpM5 g, const float* __restrict__ logits, const float* __restrict__ biases,
                         int32_t* __restrict__ ids_out, float* __restrict__ pesos_out, float escala_roteado) {
    constexpr uint32_t CABECAS = uint32_t(dimensoes_mistral5::GDP_CABECAS_V);
    if (blockIdx.x < CABECAS) {
        __shared__ uint4 lds[GDP_BYTES_LDS / 16u];
        corpo_gdp_recorrencia_m5(blockIdx.x, lds, g.entrada_in, g.peso_conv, g.estado_conv, g.estado_conv_saida, g.beta_decay_bruto, g.a_log, g.dt_bias,
                                 g.o_norm_peso, g.estado_s, g.estado_s_saida, g.saida_o, g.tokens, 1.0f, g.eps_norm,
                                 g.snap_s, g.stride_snap_s, g.snap_conv, g.stride_snap_conv, g.snap_ini, g.snap_qtd, g.snap_desl, g.snap_outro);
    } else if (threadIdx.x < 32u) {
        corpo_moe_roteador_m5(blockIdx.x - CABECAS, logits, biases, ids_out, pesos_out, escala_roteado);
    }
}

/** Recorrência GDP do mesmo bloco físico para até 4 vagas, cada uma com o estado dela. */
struct GrupoGdpM5 {
    ArgsGdpM5 g[4];
    uint32_t vagas;
};

/**
 * Recorrência GDP de um bloco físico do decode para várias vagas, junto com o roteador do MoE do mesmo bloco quando ele existe.
 *
 * @param grupo argumentos da recorrência de cada vaga
 * @param logits [M, 512] FP32 logits do roteador; demais parâmetros como em `corpo_moe_roteador_m5`
 * @return void
 * @llmdoc Grid: `(24 * grupo.vagas + M)`, ou `(24 * grupo.vagas)` nos blocos sem MoE; Block: `(256)`. Mesmo corpo de
 *   `gdp_com_roteador_m5`, logo os mesmos bits. `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
void gdp_vagas_m5(GrupoGdpM5 grupo, const float* __restrict__ logits, const float* __restrict__ biases,
                  int32_t* __restrict__ ids_out, float* __restrict__ pesos_out, float escala_roteado) {
    constexpr uint32_t CABECAS = uint32_t(dimensoes_mistral5::GDP_CABECAS_V);
    const uint32_t gdp = CABECAS * grupo.vagas;
    if (blockIdx.x < gdp) {
        __shared__ uint4 lds[GDP_BYTES_LDS / 16u];
        const ArgsGdpM5& g = grupo.g[blockIdx.x / CABECAS];
        corpo_gdp_recorrencia_m5(blockIdx.x % CABECAS, lds, g.entrada_in, g.peso_conv, g.estado_conv, g.estado_conv_saida, g.beta_decay_bruto,
                                 g.a_log, g.dt_bias, g.o_norm_peso, g.estado_s, g.estado_s_saida, g.saida_o, g.tokens, 1.0f, g.eps_norm,
                                 g.snap_s, g.stride_snap_s, g.snap_conv, g.stride_snap_conv, g.snap_ini, g.snap_qtd, g.snap_desl, g.snap_outro);
    } else if (threadIdx.x < 32u) {
        corpo_moe_roteador_m5(blockIdx.x - gdp, logits, biases, ids_out, pesos_out, escala_roteado);
    }
}

/**
 * `w1` de todas as passadas paralelas dos experts do bloco junto com a recorrência GDP do mesmo bloco físico.
 *
 * @tparam CACHEAR_W verdadeiro para leituras cacheáveis L2/MALL (blocos `> 512` tokens); falso para non-temporal
 * @tparam GUARDA verdadeiro quando o bloco guarda o estado de um prefixo (`g.snap_*`); falso tira esse código do laço
 * @param g argumentos da recorrência GDP
 * @param x [M, 768] BF16 latente de entrada; demais parâmetros como em `moe_latente_w1_wmma_m5<CACHEAR_W>`
 * @return void
 * @llmdoc Grid: `(24 + (MOE_INTERMEDIARIO / 128) * passas_max)`, Block: `(256)`: os 24 primeiros grupos são as cabeças
 *   GDP; os demais percorrem `bloco_n` no eixo rápido (`32` blocos da mesma passada compartilhando `x` na L2) com
 *   passadas do mesmo expert adjacentes na grade para compartilhar pesos na L2/MALL. `0 B/lane` spill.
 */
template <bool CACHEAR_W, bool GUARDA>
__global__ __launch_bounds__(256, 2)
void gdp_com_moe_w1_m5(
    ArgsGdpM5 g,
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ dados,
    const uint8_t* __restrict__ delta_smem,
    const uint32_t* __restrict__ cnt_exp,
    const uint32_t* __restrict__ off_exp,
    const uint16_t* __restrict__ pares_tok,
    uint16_t* __restrict__ h_out,
    const uint16_t* __restrict__ passa_exp,
    const uint16_t* __restrict__ passa_p0,
    const uint32_t* __restrict__ num_passas,
    uint16_t* __restrict__ usadas
) {
    constexpr uint32_t CABECAS = uint32_t(dimensoes_mistral5::GDP_CABECAS_V);
    constexpr uint32_t BLOCOS_N = uint32_t(dimensoes_mistral5::MOE_INTERMEDIARIO) / 128u;
    static_assert(GDP_BYTES_LDS <= MOE_W1_BYTES_LDS, "both bodies share the same LDS block");
    __shared__ uint4 lds[MOE_W1_BYTES_LDS / 16u];
    if (blockIdx.x < CABECAS) {
        corpo_gdp_recorrencia_m5(blockIdx.x, lds, g.entrada_in, g.peso_conv, g.estado_conv, g.estado_conv_saida, g.beta_decay_bruto, g.a_log,
                                 g.dt_bias, g.o_norm_peso, g.estado_s, g.estado_s_saida, g.saida_o, g.tokens, 1.0f, g.eps_norm,
                                 GUARDA ? g.snap_s : nullptr, g.stride_snap_s, GUARDA ? g.snap_conv : nullptr,
                                 g.stride_snap_conv, g.snap_ini, g.snap_qtd, g.snap_desl, g.snap_outro);
    } else {
        const uint32_t b = blockIdx.x - CABECAS;
        const uint32_t passa_idx = b / BLOCOS_N;
        if (passa_idx >= num_passas[0]) return;
        const uint32_t exp_id = uint32_t(passa_exp[passa_idx]);
        const uint32_t p0 = uint32_t(passa_p0[passa_idx]);
        const uint32_t cnt = cnt_exp[exp_id];
        if (p0 >= cnt) return;
        corpo_moe_w1_passa_m5<CACHEAR_W>(b % BLOCOS_N, exp_id, p0, cnt, off_exp[exp_id], lds, x, dados, delta_smem, pares_tok, h_out,
                                         usadas + passa_idx * (uint32_t(dimensoes_mistral5::MOE_INTERMEDIARIO) / 16u));
    }
}

/**
 * Soma ponderada dos 10 slots de `y_parcial_f32[M, 10, PARTES, 768]`, em ordem fixa, seguida da `RMSNorm` do latente.
 *
 * @tparam PARTES parcelas por slot: `1` no prefill, `MOE_W2_PARTES` no decode
 * @param y_parcial_f32 [M, 10, PARTES, 768] FP32 saídas de `w2` por slot
 * @param pesos_experts [M, 10] FP32 pesos normalizados do roteador
 * @param peso_norm [768] BF16 `routed_expert_norm`
 * @param saida [M, 768] BF16 latente normalizado, pronto para `up_proj`
 * @param tokens quantidade M de tokens
 * @param eps epsilon da RMSNorm (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(192)` (`6` ondas; cada thread cuida de 4 colunas), `0 B/lane` spill. A soma é
 *   arredondada para BF16 antes da norma. Serve o prefill e o decode.
 */
template <uint32_t PARTES>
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

    float4 y[SLOTS][PARTES];
    float w[SLOTS];
    const float4* yp = reinterpret_cast<const float4*>(y_parcial_f32 + uint64_t(tok) * SLOTS * PARTES * D) + tid;
    #pragma unroll
    for (uint32_t s = 0u; s < SLOTS; ++s) {
        #pragma unroll
        for (uint32_t p = 0u; p < PARTES; ++p) y[s][p] = yp[(s * PARTES + p) * (D / 4u)];
        w[s] = pesos_experts[uint64_t(tok) * SLOTS + s];
    }
    const uint2 norma = reinterpret_cast<const uint2*>(peso_norm)[tid];

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t s = 0u; s < SLOTS; ++s) {
        float4 soma = y[s][0];
        #pragma unroll
        for (uint32_t p = 1u; p < PARTES; ++p) {
            soma = make_float4(soma.x + y[s][p].x, soma.y + y[s][p].y, soma.z + y[s][p].z, soma.w + y[s][p].w);
        }
        v[0] = fmaf(w[s], soma.x, v[0]);
        v[1] = fmaf(w[s], soma.y, v[1]);
        v[2] = fmaf(w[s], soma.z, v[2]);
        v[3] = fmaf(w[s], soma.w, v[3]);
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

/** Converte float IEEE-754 em chave uint32 ordenável (NaN mapeia para 0u). */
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
 * Soma prefixa inclusiva das 32 vias da onda, da via 0 para a 31.
 *
 * @param v parcela da via
 * @return uint32_t soma das vias 0 até a própria
 * @llmdoc DPP `row_shr` 1, 2, 4 e 8 dentro de cada fileira de 16 (via sem fonte recebe 0) e a via 15 somada à segunda
 *   fileira. Exige a onda inteira ativa. Não usa LDS.
 */
__device__ __forceinline__ uint32_t prefixo_onda_m5(uint32_t v) {
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x111, 0xf, 0xf, false));
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x112, 0xf, 0xf, false));
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x114, 0xf, 0xf, false));
    v += uint32_t(__builtin_amdgcn_update_dpp(0, int(v), 0x118, 0xf, 0xf, false));
    const uint32_t fileira0 = __builtin_amdgcn_readlane(v, 15);
    return (threadIdx.x & 16u) ? v + fileira0 : v;
}

/**
 * Seleciona em paralelo (1 CTA por token do sub-lote) os `2048` maiores escores do Lightning Indexer DSA via Radix
 * Select determinístico `O(comprimento)`, gravando as posições em ordem crescente.
 *
 * @tparam ONDAS ondas do grupo: `32` no decode, com no máximo 4 tokens e a GPU vazia, e `8` no prefill, com centenas de tokens
 * @param pontuacoes [sub_m, stride_scores] FP32 escores por token
 * @param indices_out [sub_m, 2048] int32 posições selecionadas por token (`-1` na primeira se houver escore não finito)
 * @param pos_base posição absoluta do token `ti = 0`
 * @param sub_m quantidade de tokens no sub-lote
 * @param stride_scores largura de linha em `pontuacoes`
 * @return void
 * @llmdoc Grid: `(sub_m)`, Block: `(ONDAS * 32)`, `0 B/lane` spill. Tokens com `comp <= 2048` retornam imediatamente. São
 *   quatro varreduras dos escores: três dígitos (11, 11 e 10 bits) e a gravação. O primeiro dígito pega sinal, expoente e
 *   dois bits de mantissa: com só o expoente, quase todas as vias somariam no mesmo balde, uma por ciclo. Cada volta pede a
 *   janela seguinte antes de tratar a atual, e nenhuma etapa roda numa thread só: a escolha do balde soma o histograma por
 *   prefixo e os empates no valor de corte entram na mesma varredura que os maiores (menores posições primeiro). O conjunto
 *   e a ordem dependem só dos escores do token, o que sustenta `δ = 0` entre `M=1` e verify e entre os dois tamanhos.
 */
template <uint32_t ONDAS>
__global__ __launch_bounds__(ONDAS * 32u, 4)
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
    constexpr uint32_t THREADS = ONDAS * 32u;
    constexpr uint32_t FAIXAS = 8u;                  // leituras simultâneas por thread
    constexpr uint32_t JANELA = FAIXAS * THREADS;    // posições por volta
    constexpr uint32_t BALDES = 2048u;
    constexpr uint32_t BALDES_THREAD = BALDES / THREADS;
    static_assert(ONDAS <= 32u && BALDES % THREADS == 0u, "one wave sums the waves; buckets split evenly");
    const uint32_t comprimento = pos_base + ti + 1u;
    if (comprimento <= K_SEL) return;

    const float* sc = pontuacoes + uint64_t(ti) * stride_scores;
    int32_t* out = indices_out + uint64_t(ti) * K_SEL;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    __shared__ uint32_t lds_hist[BALDES];
    __shared__ uint32_t lds_ondas[FAIXAS][32];       // só as ONDAS primeiras posições de cada faixa são gravadas
    __shared__ uint32_t lds_prefixo;
    __shared__ uint32_t lds_faltam;
    __shared__ uint32_t lds_nao_finito;

    if (tid == 0u) {
        lds_prefixo = 0u;
        lds_faltam = K_SEL;
        lds_nao_finito = 0u;
    }

    // Posições além do fim releem a posição 0 e são descartadas por `idx < comprimento`.
    auto ler_janela = [&](uint32_t base, float (&v)[FAIXAS]) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const uint32_t idx = base + s * THREADS + tid;
            v[s] = sc[(idx < comprimento) ? idx : 0u];
        }
    };

    uint32_t mascara_acima = 0u;
    #pragma unroll 1
    for (int passo = 0; passo < 3; ++passo) {
        const uint32_t shift = (passo == 0) ? 21u : (passo == 1) ? 10u : 0u;
        const uint32_t mascara_digito = (passo == 2) ? 0x3FFu : 0x7FFu;
        #pragma unroll
        for (uint32_t j = 0u; j < BALDES_THREAD; ++j) lds_hist[tid * BALDES_THREAD + j] = 0u;
        barreira_lds_m5();
        const uint32_t pref = lds_prefixo;
        const uint32_t alvo = lds_faltam;

        float prox[FAIXAS];
        ler_janela(0u, prox);
        #pragma unroll 1
        for (uint32_t base = 0u; base < comprimento; base += JANELA) {
            float v[FAIXAS];
            #pragma unroll
            for (uint32_t s = 0u; s < FAIXAS; ++s) v[s] = prox[s];
            ler_janela(base + JANELA, prox);
            #pragma unroll
            for (uint32_t s = 0u; s < FAIXAS; ++s) {
                if (base + s * THREADS + tid >= comprimento) continue;
                if (passo == 0 && !isfinite(v[s])) atomicOr(&lds_nao_finito, 1u);
                const uint32_t chave = float_para_ordenavel_u32_m5(v[s]);
                if ((chave & mascara_acima) == pref) atomicAdd(&lds_hist[(chave >> shift) & mascara_digito], 1u);
            }
        }
        barreira_lds_m5();

        if (passo == 0 && lds_nao_finito != 0u) {
            if (tid == 0u) out[0] = -1;
            return;
        }

        // Soma acumulada do maior balde para o menor; só a thread do balde de corte satisfaz a condição.
        uint32_t cnt[BALDES_THREAD];
        uint32_t meus = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < BALDES_THREAD; ++j) {
            cnt[j] = lds_hist[BALDES - 1u - (tid * BALDES_THREAD + j)];
            meus += cnt[j];
        }
        uint32_t incl = prefixo_onda_m5(meus);
        if (lane == 31u) lds_ondas[0][onda] = incl;
        barreira_lds_m5();
        const uint32_t anteriores = prefixo_onda_m5((lane < onda) ? lds_ondas[0][lane] : 0u);
        uint32_t antes = incl - meus + __builtin_amdgcn_readlane(anteriores, 31);
        #pragma unroll
        for (uint32_t j = 0u; j < BALDES_THREAD; ++j) {
            if (cnt[j] != 0u && antes < alvo && antes + cnt[j] >= alvo) {
                lds_prefixo = pref | ((BALDES - 1u - (tid * BALDES_THREAD + j)) << shift);
                lds_faltam = alvo - antes;
            }
            antes += cnt[j];
        }
        mascara_acima |= mascara_digito << shift;
        barreira_lds_m5();
    }

    const uint32_t chave_corte = lds_prefixo;
    const uint32_t empates = lds_faltam;             // quantos escores iguais ao corte ainda entram
    const uint32_t bit = 1u << lane;
    uint32_t base_maior = 0u;
    uint32_t base_igual = 0u;
    float prox[FAIXAS];
    ler_janela(0u, prox);
    #pragma unroll 1
    for (uint32_t base = 0u; base < comprimento; base += JANELA) {
        float v[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) v[s] = prox[s];
        ler_janela(base + JANELA, prox);
        uint32_t masc_maior[FAIXAS];
        uint32_t masc_igual[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const bool dentro = (base + s * THREADS + tid) < comprimento;
            const uint32_t chave = float_para_ordenavel_u32_m5(v[s]);
            masc_maior[s] = uint32_t(__ballot(dentro && chave > chave_corte));
            masc_igual[s] = uint32_t(__ballot(dentro && chave == chave_corte));
            if (lane == 0u) {
                lds_ondas[s][onda] = uint32_t(__popc(masc_maior[s])) | (uint32_t(__popc(masc_igual[s])) << 16);
            }
        }
        barreira_lds_m5();
        // Cada via lê a contagem de uma onda: a soma prefixa dá o que vem antes desta onda e o total da faixa.
        uint32_t contagem[FAIXAS];
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) contagem[s] = (lane < ONDAS) ? lds_ondas[s][lane] : 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < FAIXAS; ++s) {
            const uint32_t acumulado = prefixo_onda_m5(contagem[s]);
            const uint32_t total = __builtin_amdgcn_readlane(acumulado, 31);
            const uint32_t antes = __builtin_amdgcn_readlane(acumulado - contagem[s], onda);
            const uint32_t r_maior = base_maior + (antes & 0xFFFFu) + uint32_t(__popc(masc_maior[s] & (bit - 1u)));
            const uint32_t r_igual = base_igual + (antes >> 16) + uint32_t(__popc(masc_igual[s] & (bit - 1u)));
            const bool entra = (masc_maior[s] & bit) != 0u || ((masc_igual[s] & bit) != 0u && r_igual < empates);
            if (entra) {
                const uint32_t pos = r_maior + ((r_igual < empates) ? r_igual : empates);
                if (pos < K_SEL) out[pos] = int32_t(base + s * THREADS + tid);
            }
            base_maior += total & 0xFFFFu;
            base_igual += total >> 16;
        }
        barreira_lds_m5();
    }
}

/**
 * Atenção MQA `16:1` (`head_dim = 256`, FP8) em WMMA `16×16×16` em lote para `sub_m` tokens simultâneos do prefill:
 * `1` CTA por token (`64` threads = `2` waves32), `0 B/lane` spill.
 *
 * @tparam TODAS verdadeiro atende todas as posições até o token (`pos_base + sub_m <= 2048`); falso, as `2048` selecionadas
 * @param q_in [sub_m, 16, 256] BF16 consultas dos tokens do sub-lote
 * @param tabela_paginas mapa de páginas físicas
 * @param indices_lote [sub_m, 2048] int32 posições selecionadas por token (ignorado com `TODAS`)
 * @param k_fp8_pool pool K FP8
 * @param k_esc_pool pool escalas K
 * @param v_fp8_pool pool V FP8
 * @param v_esc_pool pool escalas V
 * @param saida [sub_m, 16, 256] BF16 saída
 * @param pos_base posição absoluta do token `ti = 0` (sem `TODAS`, `>= 2048`)
 * @param sub_m quantidade de tokens no sub-lote
 * @return void
 * @llmdoc Grid: `(sub_m)`, Block: `(64)`, `18 KiB` LDS. Cada onda cuida de 128 das 256 dimensões: guarda a sua metade das
 *   consultas em registradores, soma os seus scores aos da outra onda pela LDS e acumula a sua metade de V. K vai da memória ao
 *   WMMA sem passar pela LDS. Índice, página e dados de um ladrilho são pedidos um ladrilho antes do seguinte da cadeia, e há
 *   uma barreira por ladrilho. O decode usa `dsa_atender_parcial_m16`, que divide cada token em vários grupos; aqui os próprios
 *   tokens do bloco já ocupam a GPU.
 */
template <bool TODAS>
__global__ __launch_bounds__(64, 4)
void dsa_atender_mqa16_fp8_wmma_prefill_m5(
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
    if (ti >= sub_m || (!TODAS && pos_base < uint32_t(dimensoes_mistral5::DSA_TOPK))) return;

    const uint32_t ladrilhos = TODAS ? (pos_base + ti) / DSA_LADRILHO_KV + 1u : uint32_t(dimensoes_mistral5::DSA_TOPK) / DSA_LADRILHO_KV;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t via = tid & 31u;
    const uint32_t l16 = via & 15u;
    const uint32_t metade = via >> 4;
    const uint32_t d_base = onda * 128u;
    const int32_t* indices_sel = indices_lote + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_TOPK);
    uint16_t* out_tok = saida + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q);
    if (!TODAS && indices_sel[0] < 0) {
        for (uint32_t idx = tid; idx < uint32_t(dimensoes_mistral5::DSA_DIM_Q); idx += 64u) out_tok[idx] = 0x7FC0u;
        return;
    }

    alignas(16) __shared__ uint16_t lds_vT[2][DSA_TAM_VT / 2u];      // 12.1 KiB; cada onda só usa o seu
    alignas(16) __shared__ uint16_t lds_p[2][16 * DSA_PASSO_P];      // 1.5 KiB; idem
    alignas(16) __shared__ float lds_s[2][2][8][32];                 // 4 KiB: scores parciais, alternados por ladrilho

    v16i16_m5 fq[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        fq[c] = fragmento_lds_m5(q_in + uint64_t(ti) * uint64_t(dimensoes_mistral5::DSA_DIM_Q), int(l16), int(d_base + c * 16u), 256);
    }

    // Cadeia índice -> página -> dados, um elo por ladrilho. Cada via lê 64 B seguidos de K e de V da posição `l16`.
    uint4 k16[4], v16[4];
    float ke, ve;
    auto ler_indice = [&](uint32_t lad) __attribute__((always_inline)) {
        const uint32_t i = ((lad < ladrilhos) ? lad : ladrilhos - 1u) * DSA_LADRILHO_KV + l16;
        return TODAS ? i : uint32_t(indices_sel[i]);
    };
    auto ler_pagina = [&](uint32_t pos) __attribute__((always_inline)) { return uint32_t(tabela_paginas[pos >> 4]); };
    auto pedir = [&](uint32_t pagina, uint32_t pos) __attribute__((always_inline)) {
        const uint64_t tok_off = uint64_t(pagina) * 16ull + uint64_t(pos & 15u);
        const uint64_t desloc = tok_off * 256ull + d_base + metade * 64u;
        const uint4* kp = reinterpret_cast<const uint4*>(k_fp8_pool + desloc);
        const uint4* vp = reinterpret_cast<const uint4*>(v_fp8_pool + desloc);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) k16[c] = kp[c];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) v16[c] = vp[c];
        ke = k_esc_pool[tok_off];
        ve = v_esc_pool[tok_off];
    };
    uint32_t pos1 = ler_indice(0u);
    uint32_t pos2 = ler_indice(1u);
    uint32_t pos3 = ler_indice(2u);
    uint32_t pag1 = ler_pagina(pos1);
    uint32_t pag2 = ler_pagina(pos2);
    pedir(pag1, pos1);

    AcumuladorAtencaoM5 ac;
    ac.iniciar();
    #pragma nounroll
    for (uint32_t lad = 0u; lad < ladrilhos; ++lad) {
        // V transposto na LDS e scores parciais, sem esperar a outra onda.
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint4 v0 = fp8x8_para_bf16x8_m5(make_uint2(v16[c].x, v16[c].y));
            const uint4 v1 = fp8x8_para_bf16x8_m5(make_uint2(v16[c].z, v16[c].w));
            const uint32_t pares[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            const uint32_t impar = l16 & 1u;
            const uint32_t seletor = impar ? 0x03020706u : 0x05040100u;
            #pragma unroll
            for (uint32_t q = 0u; q < 8u; ++q) {
                const uint32_t vizinho = uint32_t(__shfl_xor(int(pares[q]), 1, 32));
                *reinterpret_cast<uint32_t*>(lds_vT[onda] + linha_vt_m5(metade * 64u + c * 16u + 2u * q + impar) + (l16 & ~1u)) =
                    __builtin_amdgcn_perm(vizinho, pares[q], seletor);
            }
        }
        const float ke_at = ke;
        const float ve_at = ve;
        const bool valido = TODAS ? (lad * DSA_LADRILHO_KV + l16 <= pos_base + ti) : true;
        pos1 = pos2;
        pag1 = pag2;
        pos2 = pos3;
        pag2 = ler_pagina(pos2);
        pos3 = ler_indice(lad + 3u);
        v8f32_m5 sc = v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint4 a0 = fp8x8_para_bf16x8_m5(make_uint2(k16[c].x, k16[c].y));
            const uint4 a1 = fp8x8_para_bf16x8_m5(make_uint2(k16[c].z, k16[c].w));
            const uint32_t meu[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
            u32x8 baixo, alto;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t viz = trocar_metades_m5(meu[i]);
                baixo[i] = metade ? viz : meu[i];
                alto[i] = metade ? meu[i] : viz;
            }
            sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq[c], __builtin_bit_cast(v16i16_m5, baixo), sc);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fq[c + 4u], __builtin_bit_cast(v16i16_m5, alto), sc);
        }
        pedir(pag1, pos1);
        float (*parcial)[8][32] = lds_s[lad & 1u];
        #pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) parcial[onda][v][via] = sc[v];
        barreira_lds_m5();
        #pragma unroll
        for (uint32_t v = 0u; v < 8u; ++v) sc[v] += parcial[onda ^ 1u][v][via];

        // Cada onda grava e lê os seus próprios pesos e o seu V: não precisa de outra barreira. Além do fim do bloco pode haver
        // uma escala não finita de um passo desfeito, e zero vezes ela não seria zero.
        ac.pesar(sc, valido, ke_at, valido ? ve_at : 0.0f, lds_p[onda], metade, l16, true);
        ac.somar_valores(lds_p[onda], lds_vT[onda], 0u, l16);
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
 * @param pos_base posição do primeiro token
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(32, M)`, Block: `(64)`, `29 KiB` LDS, `0 B/lane` spill. A divisão depende só do índice da posição,
 *   nunca de `M` nem do caminho (denso ou esparso), o que sustenta `δ = 0`. Grupo além do fim grava parcial nula.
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
    uint32_t pos_base,
    uint32_t tokens
) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (g >= DSA_PEDACOS_DECODE || t >= tokens) return;

    constexpr uint32_t K_TOPK = uint32_t(dimensoes_mistral5::DSA_TOPK);
    const uint32_t tid = threadIdx.x;
    const uint32_t comp = pos_base + t + 1u;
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
