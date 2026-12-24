/**
 * Projeções densas do decode do Mistral 5 Nano (`M = 1..4`): GEMV `MXFP4` e `INT8` com fusão opcional de prólogo
 * (`wide_pre + RMSNorm`) e epílogo (`wide_pos` ou `sqReLU`).
 *
 * Responsabilidades:
 * - manter pesos em voo o tempo todo: cada onda pede as linhas seguintes antes de calcular a atual, e as primeiras antes
 *   mesmo do prólogo;
 * - guardar as ativações FP16 na LDS num leiaute sem conflito de bancos;
 * - gravar todas as saídas da onda numa única ida à memória.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc A ordem das somas de cada linha não depende de `TM` nem de `PASSOS`: a via `l` soma os grupos `l, l + 32, ...` e a
 *   onda reduz em árvore, logo `M = 1` e `M = 2..4` dão os mesmos bits.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "../modelos/mistral5_nano.h"
#include "auxiliares_m5.h"
#include "moe_latente_m16.h"

namespace megakernel::mistral5 {

/**
 * Passos de 1.024 colunas por fatia de LDS para uma matriz de `k` colunas.
 *
 * @param k colunas da matriz
 * @return uint32_t `1`, `2`, `3` ou `4`; só afeta o tempo, nunca o resultado
 */
constexpr uint32_t passos_gemv_m5(uint32_t k) {
    return (k <= 1024u) ? 1u : (k <= 2048u) ? 2u : (k % 4096u == 0u) ? 4u : 3u;
}

/**
 * Formas de GEMV INT8 avulso que as matrizes do modelo pedem; só elas viram kernel.
 *
 * @param tm tokens por ladrilho
 * @param rep linhas por onda (`1` até 1.024 linhas, `4` acima)
 * @param passos resultado de `passos_gemv_m5`
 * @param entrada `1` com `wide_pre + RMSNorm` fundido
 * @param saida `1` com `wide_pos` fundido, `2` com `sqReLU`
 * @return bool verdadeiro se o kernel existe
 * @llmdoc Projeção estreita sai sempre em lançamento conjunto, menos a `w_beta_decay` do GDP sem MoE. O bloco do MTP roda um token por
 *   vez e não escreve no residual do tronco.
 */
constexpr bool forma_gemv_int8_m5(int tm, int rep, uint32_t passos, int entrada, int saida) {
    if (rep == 1) return passos == 3u && entrada == 1 && saida == 0;
    if (entrada == 1) return passos == 3u && saida != 1;                  // `w_in` do GDP sem MoE; `w1`
    if (passos == 1u) return saida == 0;                                  // `up_proj`
    if (passos == 2u) return saida == 1;                                  // `wo` do GDP
    if (passos == 3u) return saida == 0 || (saida == 2 && tm == 1);       // `wq`, `w_in`, `mtp_linear`; `w1` do MTP
    return saida == 1 || (saida == 0 && tm == 1);                         // `wo` da DSA e `w2`; os do MTP
}

/**
 * Formas de GEMV MXFP4 avulso que as matrizes do modelo pedem; só elas viram kernel.
 *
 * @param rep linhas por onda (`1` até 1.024 linhas, `4` acima)
 * @param passos resultado de `passos_gemv_m5`
 * @param entrada `1` com `wide_pre + RMSNorm` fundido
 * @param saida `1` com `wide_pos` fundido, `2` com `sqReLU`
 * @return bool verdadeiro se o kernel existe
 * @llmdoc As demais projeções MXFP4 saem em lançamento conjunto ou, as `w2`, pelo kernel esparso.
 */
constexpr bool forma_gemv_mxfp4_m5(int rep, uint32_t passos, int entrada, int saida) {
    if (rep == 1) return false;
    if (entrada == 1) return passos == 3u && saida == 2;                  // `w1` das densas
    return saida == 1 && (passos == 2u || passos == 4u);                  // `wo` do GDP e da DSA
}

/** @param tm tokens por ladrilho @param passos passos de 1.024 colunas @return uint32_t bytes de LDS de um corpo de GEMV */
constexpr uint32_t bytes_lds_gemv_m5(int tm, uint32_t passos) { return uint32_t(tm) * (passos * 2048u + 32u); }

/**
 * Preenche a LDS com uma fatia de `x` em FP16, direto de `x` ou por `wide_residual_ler + RMSNorm`.
 *
 * @tparam TM número máximo de tokens
 * @tparam PASSOS passos de 1.024 colunas por fatia
 * @tparam FUSAO_ENTRADA `1` = `x` é `wide_buf[M, 3, 3072]`
 * @param x entrada
 * @param lds_x `[TM][PASSOS * 512]` pares FP16
 * @param lds_rms `[TM * 8]` somas parciais de quadrados
 * @param t_base primeiro token do ladrilho
 * @param tm tokens válidos (`1..TM`)
 * @param k colunas da matriz
 * @param c0 primeira coluna da fatia
 * @param logit `[3]` BF16 logits de leitura (prólogo fundido)
 * @param norma `[3072]` BF16 peso da RMSNorm (prólogo fundido)
 * @return void
 * @llmdoc Todas as leituras de todos os tokens saem antes da primeira conversão; tokens ausentes repetem o último válido só
 *   na leitura, para o compilador saber quantas estão em voo.
 */
template <int TM, uint32_t PASSOS, int FUSAO_ENTRADA>
__device__ __forceinline__ void carregar_x_gemv_m5(const uint16_t* __restrict__ x, uint32_t (&lds_x)[TM][PASSOS * 512u],
                                                   float (&lds_rms)[TM * 8], uint32_t t_base, uint32_t tm, uint32_t k,
                                                   uint32_t c0, const uint16_t* __restrict__ logit,
                                                   const uint16_t* __restrict__ norma) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    if constexpr (FUSAO_ENTRADA == 1) {
        constexpr uint32_t OC = uint32_t(dimensoes_mistral5::OCULTO);
        static_assert(PASSOS * 1024u == OC, "the fused prologue covers the hidden size in one slice");
        const float a0 = 1.0f / (1.0f + expf(-bf16_para_f32(logit[0])));
        const float a1 = 1.0f / (1.0f + expf(-bf16_para_f32(logit[1])));
        const float a2 = 1.0f / (1.0f + expf(-bf16_para_f32(logit[2])));
        uint32_t nrm[6];
        uint32_t cru[TM][6][3];
        #pragma unroll
        for (int p = 0; p < 6; ++p) nrm[p] = reinterpret_cast<const uint32_t*>(norma)[tid + uint32_t(p) * 256u];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint32_t mm = (uint32_t(m) < tm) ? uint32_t(m) : (tm - 1u);
            const uint32_t* r = reinterpret_cast<const uint32_t*>(x + uint64_t(t_base + mm) * uint64_t(3u * OC)) + tid;
            #pragma unroll
            for (int p = 0; p < 6; ++p) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) cru[m][p][s] = r[uint32_t(s) * (OC / 2u) + uint32_t(p) * 256u];
            }
        }
        float va[TM][6], vb[TM][6];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float s2 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 6; ++p) {
                const uint32_t* c = cru[m][p];
                const float v0 = fmaf(a0, bf16_para_f32(uint16_t(c[0])),
                                      fmaf(a1, bf16_para_f32(uint16_t(c[1])), a2 * bf16_para_f32(uint16_t(c[2]))));
                const float v1 = fmaf(a0, bf16_para_f32(uint16_t(c[0] >> 16)),
                                      fmaf(a1, bf16_para_f32(uint16_t(c[1] >> 16)), a2 * bf16_para_f32(uint16_t(c[2] >> 16))));
                va[m][p] = v0;
                vb[m][p] = v1;
                s2 = fmaf(v0, v0, fmaf(v1, v1, s2));
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
            if (lane == 0u) lds_rms[uint32_t(m) * 8u + (tid >> 5)] = s2;
        }
        barreira_lds_m5();
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float tot = lds_rms[uint32_t(m) * 8u + (lane & 7u)];
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
            const float inv_rms = rsqrtf(tot / float(OC) + dimensoes_mistral5::NORM_EPS);
            #pragma unroll
            for (int p = 0; p < 6; ++p) {
                const uint16_t b0 = f32_para_bf16(va[m][p] * inv_rms * bf16_para_f32(uint16_t(nrm[p])));
                const uint16_t b1 = f32_para_bf16(vb[m][p] * inv_rms * bf16_para_f32(uint16_t(nrm[p] >> 16)));
                lds_x[m][par_lds_gemv_m5(tid + uint32_t(p) * 256u)] =
                    par_bf16_para_par_f16(uint32_t(b0) | (uint32_t(b1) << 16));
            }
        }
    } else {
        const uint32_t resta = (k - c0) >> 1;
        uint32_t cru[TM][PASSOS * 2u];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint32_t mm = (uint32_t(m) < tm) ? uint32_t(m) : (tm - 1u);
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(t_base + mm) * k + c0);
            #pragma unroll
            for (uint32_t p = 0; p < PASSOS * 2u; ++p) {
                const uint32_t ip = tid + p * 256u;
                cru[m][p] = xp[(ip < resta) ? ip : (resta - 1u)];
            }
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            #pragma unroll
            for (uint32_t p = 0; p < PASSOS * 2u; ++p) {
                lds_x[m][par_lds_gemv_m5(tid + p * 256u)] = par_bf16_para_par_f16(cru[m][p]);
            }
        }
    }
}

/**
 * Atualiza os três streams residuais de uma linha com `delta` (`wide_pos`).
 *
 * @param base endereço da linha no primeiro stream; os outros ficam a `n` e `2 n`
 * @param n linhas da projeção
 * @param delta saída da projeção
 * @param escrita `[3]` BF16 logits de escrita
 * @param retencao `[3]` BF16 logits de retenção
 * @return void
 */
__device__ __forceinline__ void somar_residual_m5(uint16_t* base, uint32_t n, float delta, const uint16_t* escrita, const uint16_t* retencao) {
    const uint16_t antes[3] = {base[0], base[n], base[uint64_t(2u) * n]};
    const float da = bf16_para_f32(f32_para_bf16(delta));
    #pragma unroll
    for (int st = 0; st < 3; ++st) {
        const float sig_neg = 1.0f / (1.0f + expf(bf16_para_f32(retencao[st])));
        const float rho = 1.0f - dimensoes_mistral5::WIDE_RESIDUAL_MAX_FORGET * sig_neg;
        const float ww = 2.0f / (1.0f + expf(-bf16_para_f32(escrita[st])));
        base[uint64_t(st) * n] = f32_para_bf16(fmaf(rho, bf16_para_f32(antes[st]), ww * da));
    }
}

/**
 * Reduz os acumuladores da onda e grava as saídas de todas as linhas e tokens de uma vez.
 *
 * @tparam TM número máximo de tokens
 * @tparam REP linhas por onda
 * @tparam FUSAO_SAIDA `0` = grava/soma `y`; `1` = `wide_pos` in-place; `2` = `sqReLU`
 * @param acc acumuladores parciais da via
 * @param esc `[N]` FP32 escala por linha, ou nullptr
 * @param linha_base primeira linha da onda (as demais seguem de 8 em 8)
 * @param t_base primeiro token do ladrilho
 * @param tm tokens válidos (`1..TM`)
 * @param n linhas da matriz
 * @param somar quando 1, soma à saída existente
 * @param y_bf16 `[M, N]` BF16, ou nullptr
 * @param y_f32 `[M, N]` FP32, ou nullptr
 * @param wide_out_buf `[M, 3, N]` BF16 (`FUSAO_SAIDA == 1`)
 * @param wide_out_write `[3]` BF16 logits de escrita (`FUSAO_SAIDA == 1`)
 * @param wide_out_ret `[3]` BF16 logits de retenção (`FUSAO_SAIDA == 1`)
 * @return void
 * @llmdoc A via `r * TM + m` grava a linha `r` do token `m`: uma via só faria até 48 idas à memória em série.
 */
template <int TM, int REP, int FUSAO_SAIDA>
__device__ __forceinline__ void gravar_saida_gemv_m5(float (&acc)[REP][TM], const float* __restrict__ esc,
                                                     uint32_t linha_base, uint32_t t_base, uint32_t tm, uint32_t n,
                                                     uint32_t somar, uint16_t* __restrict__ y_bf16,
                                                     float* __restrict__ y_f32, uint16_t* __restrict__ wide_out_buf,
                                                     const uint16_t* __restrict__ wide_out_write,
                                                     const uint16_t* __restrict__ wide_out_ret) {
    const uint32_t lane = threadIdx.x & 31u;
    float a = 0.0f;
    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            float s = acc[r][m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) s += __shfl_xor(s, off, 32);
            if (lane == uint32_t(r * TM + m)) a = s;
        }
    }
    const uint32_t m = lane % uint32_t(TM);
    const uint32_t linha = linha_base + (lane / uint32_t(TM)) * 8u;
    if (lane >= uint32_t(REP * TM) || m >= tm || linha >= n) return;

    const float val = esc ? a * esc[linha] : a;
    const uint64_t idx = uint64_t(t_base + m) * n + linha;
    if constexpr (FUSAO_SAIDA == 1) {
        somar_residual_m5(wide_out_buf + uint64_t(t_base + m) * uint64_t(3u * n) + linha, n,
                          somar ? (bf16_para_f32(y_bf16[idx]) + val) : val, wide_out_write, wide_out_ret);
    } else if constexpr (FUSAO_SAIDA == 2) {
        y_bf16[idx] = f32_para_bf16(sqrelu_clamp_seguro_m5(val));
    } else if (y_f32) {
        y_f32[idx] = somar ? (y_f32[idx] + val) : val;
    } else if (y_bf16) {
        y_bf16[idx] = f32_para_bf16(somar ? (bf16_para_f32(y_bf16[idx]) + val) : val);
    }
}

/**
 * Corpo do GEMV INT8: `v_perm_b32` (`0x6400`) + `v_dot2_f32_f16`. Parâmetros como em `mistral5_gemv_int8_m16`.
 *
 * @param bloco índice do ladrilho de linhas dentro da matriz
 * @param lds `bytes_lds_gemv_m5(TM, PASSOS)` bytes de LDS, alinhados a 16
 * @return void
 */
template <int TM, int REP, uint32_t PASSOS, int FUSAO_ENTRADA, int FUSAO_SAIDA>
__device__ __forceinline__ void corpo_gemv_int8_m5(
    uint32_t bloco,
    void* lds,
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ esc,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    const uint16_t* __restrict__ wide_in_read_logit,
    const uint16_t* __restrict__ wide_in_norm,
    uint16_t* __restrict__ wide_out_buf,
    const uint16_t* __restrict__ wide_out_write,
    const uint16_t* __restrict__ wide_out_ret
) {
    constexpr uint32_t FILAS = (REP > 1) ? 2u : 1u;
    constexpr uint32_t BLOCOS = PASSOS * 2u;               // blocos de 16 pesos por via e linha
    const uint32_t t_base = blockIdx.y * uint32_t(TM);
    if (t_base >= tokens) return;
    const uint32_t tm = (tokens - t_base < uint32_t(TM)) ? (tokens - t_base) : uint32_t(TM);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t linha_base = bloco * (8u * uint32_t(REP)) + (tid >> 5);
    const uint32_t blocos_tot = k >> 4;
    const uint32_t giro = (PASSOS == 4u) ? ((tid >> 5) & 7u) : (PASSOS == 3u) ? ((tid >> 7) & 1u) : 0u;
    const uint32_t fatias = (k + PASSOS * 1024u - 1u) / (PASSOS * 1024u);

    uint32_t (&lds_x)[TM][PASSOS * 512u] = *static_cast<uint32_t (*)[TM][PASSOS * 512u]>(lds);
    float (&lds_rms)[TM * 8] = *reinterpret_cast<float (*)[TM * 8]>(&lds_x[TM - 1][0] + PASSOS * 512u);

    uint4 pend[FILAS][BLOCOS];
    #pragma unroll
    for (uint32_t r = 0; r < FILAS; ++r) {
        const uint32_t linha = (linha_base + r * 8u < n) ? (linha_base + r * 8u) : (n - 1u);
        #pragma unroll
        for (uint32_t p = 0; p < BLOCOS; ++p) {
            const uint32_t b = girar_passo_m5<BLOCOS>(p, giro) * 32u + lane;
            pend[r][p] = carregar_peso_nt(w_i8 + uint64_t(linha) * k + ((b < blocos_tot) ? b : (blocos_tot - 1u)) * 16u);
        }
    }
    float acc[REP][TM];
    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }
    const uint32_t gira = ((lane >> 2) & 3u) * 4u;
    const uint32_t lds0 = (lane >> 1) * 16u + (((lane & 1u) * 8u + gira) & 12u);
    const uint32_t lds1 = (lane >> 1) * 16u + (((lane & 1u) * 8u + 4u + gira) & 12u);

    #pragma nounroll
    for (uint32_t f = 0; f < fatias; ++f) {
        if (f > 0u) barreira_lds_m5();
        carregar_x_gemv_m5<TM, PASSOS, FUSAO_ENTRADA>(x, lds_x, lds_rms, t_base, tm, k, f * PASSOS * 1024u,
                                                      wide_in_read_logit, wide_in_norm);
        barreira_lds_m5();
        uint4 xr[BLOCOS][2];                               // com 1 token, x fica em registrador para todas as linhas
        if constexpr (TM == 1) {
            #pragma unroll
            for (uint32_t p = 0; p < BLOCOS; ++p) {
                const uint32_t pr = girar_passo_m5<BLOCOS>(p, giro);
                xr[p][0] = *reinterpret_cast<const uint4*>(&lds_x[0][pr * 256u + lds0]);
                xr[p][1] = *reinterpret_cast<const uint4*>(&lds_x[0][pr * 256u + lds1]);
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < uint32_t(REP); ++r) {
            // Com 4 tokens, reler x da LDS a cada linha: em registrador ele não caberia.
            if constexpr (TM > 1) asm volatile("" ::: "memory");
            uint4 (&w)[BLOCOS] = pend[r % FILAS];
            #pragma unroll
            for (uint32_t p = 0; p < BLOCOS; ++p) {
                const uint32_t pr = girar_passo_m5<BLOCOS>(p, giro);
                const bool valido = (f * BLOCOS + pr) * 32u + lane < blocos_tot;
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (uint32_t(m) < tm) {
                        uint4 x2[2] = {xr[p][0], xr[p][1]};
                        if constexpr (TM > 1) {
                            x2[0] = *reinterpret_cast<const uint4*>(&lds_x[m][pr * 256u + lds0]);
                            x2[1] = *reinterpret_cast<const uint4*>(&lds_x[m][pr * 256u + lds1]);
                        }
                        const float novo = acc[r][m] + dot16_int8_f16_fast(w[p], x2);
                        acc[r][m] = fixar_vgpr_m5(valido ? novo : acc[r][m]);
                    }
                }
            }
            const uint32_t prox = r + FILAS;
            const uint32_t fp = f + ((prox >= uint32_t(REP)) ? 1u : 0u);
            if (fp < fatias) {
                const uint32_t lp = linha_base + (prox % uint32_t(REP)) * 8u;
                const uint32_t linha = (lp < n) ? lp : (n - 1u);
                #pragma unroll
                for (uint32_t p = 0; p < BLOCOS; ++p) {
                    const uint32_t b = (fp * BLOCOS + girar_passo_m5<BLOCOS>(p, giro)) * 32u + lane;
                    w[p] = carregar_peso_nt(w_i8 + uint64_t(linha) * k + ((b < blocos_tot) ? b : (blocos_tot - 1u)) * 16u);
                }
            }
        }
    }
    gravar_saida_gemv_m5<TM, REP, FUSAO_SAIDA>(acc, esc, linha_base, t_base, tm, n, somar, y_bf16, y_f32,
                                               wide_out_buf, wide_out_write, wide_out_ret);
}

/**
 * Projeção linear densa `INT8` por canal via `v_perm_b32` (`0x6400`) + `v_dot2_f32_f16`.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @tparam REP linhas por onda (`1` ou `4`; `8 * REP` linhas por CTA)
 * @tparam PASSOS passos de 1.024 colunas por fatia de LDS (`passos_gemv_m5`)
 * @tparam FUSAO_ENTRADA `0` = lê `x` BF16 direto; `1` = calcula `wide_residual_ler + RMSNorm` sobre `x` (`wide_buf`)
 * @tparam FUSAO_SAIDA `0` = grava/soma `y_bf16`/`y_f32`; `1` = atualiza `wide_out_buf` in-place; `2` = `sqReLU` clamp
 * @param x entrada `[M, K]` BF16 (ou `wide_buf[M, 3, 3072]` se `FUSAO_ENTRADA == 1`)
 * @param w_i8 `[N, K]` int8 pesos quantizados por canal
 * @param esc `[N]` FP32 escala por linha de saída
 * @param y_bf16 `[M, N]` BF16 saída (ou termo prévio a somar se `somar == 1` com `FUSAO_SAIDA == 1`)
 * @param y_f32 `[M, N]` FP32 saída (nullptr quando `y_bf16 != nullptr` ou `FUSAO_SAIDA != 0`)
 * @param tokens quantidade M
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 16; `3072` quando `FUSAO_ENTRADA == 1`)
 * @param somar quando 1, acumula com a saída existente
 * @param wide_in_read_logit `[3]` BF16 logits de leitura (só com `FUSAO_ENTRADA == 1`)
 * @param wide_in_norm `[3072]` BF16 peso RMSNorm (só com `FUSAO_ENTRADA == 1`)
 * @param wide_out_buf `[M, 3, N]` BF16 atualizado in-place (só com `FUSAO_SAIDA == 1`)
 * @param wide_out_write `[3]` BF16 logits de escrita (só com `FUSAO_SAIDA == 1`)
 * @param wide_out_ret `[3]` BF16 logits de retenção (só com `FUSAO_SAIDA == 1`)
 * @return void
 * @llmdoc Grid: `((N + 8*REP - 1) / (8*REP), (tokens + TM - 1) / TM)`, Block: `(256)` (`8` waves32), `0 B/lane` spill.
 *   Duas linhas de pesos em voo por onda; grupos além de `K` leem o último válido e não somam.
 */
template <int TM, int REP, uint32_t PASSOS, int FUSAO_ENTRADA = 0, int FUSAO_SAIDA = 0>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_int8_m16(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ esc,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    const uint16_t* __restrict__ wide_in_read_logit = nullptr,
    const uint16_t* __restrict__ wide_in_norm = nullptr,
    uint16_t* __restrict__ wide_out_buf = nullptr,
    const uint16_t* __restrict__ wide_out_write = nullptr,
    const uint16_t* __restrict__ wide_out_ret = nullptr
) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, PASSOS) / 16u];
    corpo_gemv_int8_m5<TM, REP, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>(blockIdx.x, lds, x, w_i8, esc, y_bf16, y_f32, tokens, n, k, somar,
                                                                    wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
}

/**
 * Projeção MXFP4 guardada por coluna cuja entrada sai de `sqReLU`: lê só as colunas em que algum token não é zero.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1`, `2` ou `4`)
 * @param x `[M, k]` BF16
 * @param w_col `[k, n / 2]` U8 pesos por coluna
 * @param esc_col `[k / 32, n / 2]` U8 expoentes de 4 bits, seguidos de `[k / 32]` U8 bases
 * @param y_bf16 `[M, n]` BF16 parcela já calculada, somada quando `somar == 1`
 * @param tokens quantidade M
 * @param n linhas de saída (múltiplo de 256)
 * @param k colunas (múltiplo de 4096)
 * @param somar quando 1, soma `y_bf16` antes de atualizar o residual
 * @param wide_buf `[M, 3, n]` BF16 atualizado in-place
 * @param escrita `[3]` BF16 logits de escrita
 * @param retencao `[3]` BF16 logits de retenção
 * @return void
 * @llmdoc Grid: `(n / 256, ceil(tokens / TM))`, Block: `(512)`, `0 B/lane` spill. A onda `o` cuida de 256 colunas de cada fatia
 *   de 4.096 e de todas as 256 linhas do grupo (8 por via): a cada 16 colunas, monta a máscara, pede as que contam e já deixa
 *   as 16 seguintes pedidas. Somar uma coluna em que o token vale zero não muda a soma dele, então `M = 1` e `M = 2..4` dão os
 *   mesmos bits. O código cabe no cache de instruções; token ausente entra como zero, sem desvio.
 */
template <int TM>
__global__ __launch_bounds__(512, 1)
void mistral5_gemv_w2_esparso_m5(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_col,
    const uint8_t* __restrict__ esc_col,
    const uint16_t* __restrict__ y_bf16,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    uint16_t* __restrict__ wide_buf,
    const uint16_t* __restrict__ escrita,
    const uint16_t* __restrict__ retencao
) {
    constexpr uint32_t FATIA = 4096u;                      // colunas na LDS por vez
    constexpr uint32_t ONDAS = 16u;
    constexpr uint32_t COLS_ONDA = FATIA / ONDAS;
    constexpr uint32_t COLS = 16u;                         // colunas por bloco
    constexpr uint32_t BLOCOS = COLS_ONDA / COLS;       // blocos por onda e fatia
    alignas(16) __shared__ uint32_t lds[(TM > 1) ? TM : 2][FATIA / 2u];  // entrada da fatia; no fim, parcelas das ondas
    const uint32_t t_base = blockIdx.y * uint32_t(TM);
    if (t_base >= tokens) return;
    const uint32_t tm = (tokens - t_base < uint32_t(TM)) ? (tokens - t_base) : uint32_t(TM);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t passo_col = n / 2u;
    const uint32_t desloca = blockIdx.x * 128u + lane * 4u;  // 8 linhas da via dentro da coluna
    const uint8_t* bases = esc_col + uint64_t(k / 32u) * passo_col;

    struct Bloco {
        uint32_t w[COLS];                                  // colunas pedidas, na ordem da máscara
        uint32_t x[TM];                                    // BF16 da coluna `lane % 16` de cada token
        uint32_t nib;
        uint32_t base;
        uint32_t mascara;                                  // igual em todas as vias
    };
    float acc[TM][8];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[m][r] = 0.0f;
    }

    auto pedir = [&](uint32_t col0, uint32_t b, Bloco& f) __attribute__((always_inline)) {
        f.mascara = 0u;
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
            f.x[m] = (m < tm) ? uint32_t(reinterpret_cast<const uint16_t*>(lds[m])[onda * COLS_ONDA + b * COLS + (lane & 15u)]) : 0u;
            f.mascara |= __builtin_amdgcn_ballot_w32((f.x[m] & 0x7FFFu) != 0u) & 0xFFFFu;
        }
        const uint32_t col = col0 + onda * COLS_ONDA + b * COLS;
        f.nib = *reinterpret_cast<const uint32_t*>(esc_col + uint64_t(col / 32u) * passo_col + desloca);
        f.base = uint32_t(bases[col / 32u]);
        const uint8_t* w0 = w_col + uint64_t(col) * passo_col + desloca;
        uint32_t resta = f.mascara;
        #pragma unroll
        for (uint32_t q = 0u; q < COLS; ++q) {
            if (resta != 0u) {
                f.w[q] = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(w0 + uint32_t(__builtin_ctz(resta)) * passo_col));
                resta &= resta - 1u;
            }
        }
    };
    auto somar_bloco = [&](const Bloco& f) __attribute__((always_inline)) {
        uint32_t resta = f.mascara;
        constexpr uint32_t SEL[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
        const uint32_t e_lo = (f.nib << 2) & 0x3C3C3C3Cu;
        const uint32_t e_hi = (f.nib >> 2) & 0x3C3C3C3Cu;
        meio2_m5 escala[4];
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) escala[p] = __builtin_bit_cast(meio2_m5, __builtin_amdgcn_perm(e_hi, e_lo, SEL[p]) + 0x3C003C00u);
        const float fator = __uint_as_float((__builtin_amdgcn_readfirstlane(f.base) + 14u) << 23);
        #pragma unroll
        for (uint32_t q = 0u; q < COLS; ++q) {
            if (resta != 0u) {
                const uint32_t via = uint32_t(__builtin_ctz(resta));
                resta &= resta - 1u;
                const uint32_t lo_b = ((f.w[q] << 4) & 0x80808080u) | ((f.w[q] << 1) & 0x0E0E0E0Eu);
                const uint32_t hi_b = (f.w[q] & 0x80808080u) | ((f.w[q] >> 3) & 0x0E0E0E0Eu);
                float h[TM];
                #pragma unroll
                for (int m = 0; m < TM; ++m) h[m] = __uint_as_float(__builtin_amdgcn_readlane(f.x[m], via) << 16) * fator;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const meio2_m5 pw = __builtin_bit_cast(meio2_m5, __builtin_amdgcn_perm(hi_b, lo_b, SEL[p])) * escala[p];
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        acc[m][2u * p] = fixar_vgpr_m5(fmaf(float(pw[0]), h[m], acc[m][2u * p]));
                        acc[m][2u * p + 1u] = fixar_vgpr_m5(fmaf(float(pw[1]), h[m], acc[m][2u * p + 1u]));
                    }
                }
            }
        }
    };

    #pragma nounroll
    for (uint32_t col0 = 0u; col0 < k; col0 += FATIA) {
        uint32_t cru[TM][4];
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
            const uint32_t mm = (m < tm) ? m : (tm - 1u);
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(t_base + mm) * k + col0) + tid;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) cru[m][i] = xp[i * 512u];
        }
        if (col0 > 0u) barreira_lds_m5();
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) lds[m][tid + i * 512u] = cru[m][i];
        }
        barreira_lds_m5();
        Bloco fa, fb;
        pedir(col0, 0u, fa);
        #pragma nounroll
        for (uint32_t b = 0u; b < BLOCOS; b += 2u) {
            pedir(col0, b + 1u, fb);
            somar_bloco(fa);
            if (b + 2u < BLOCOS) pedir(col0, b + 2u, fa);
            somar_bloco(fb);
        }
    }

    // Soma das 16 ondas em ordem fixa, um token por vez; cada uma das 256 primeiras threads fecha uma linha.
    float (&parcela)[ONDAS][256] = *reinterpret_cast<float (*)[ONDAS][256]>(&lds[0][0]);
    static_assert(sizeof(parcela) <= sizeof(lds), "the partial sums reuse the LDS of the input slice");
    const uint32_t linha = blockIdx.x * 256u + (tid & 255u);
    #pragma unroll
    for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
        barreira_lds_m5();
        float4* dst = reinterpret_cast<float4*>(&parcela[onda][lane * 8u]);
        dst[0] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        dst[1] = make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
        barreira_lds_m5();
        if (tid < 256u && m < tm) {
            float v[ONDAS];
            #pragma unroll
            for (uint32_t o = 0u; o < ONDAS; ++o) v[o] = parcela[o][tid];
            #pragma unroll
            for (uint32_t passo = ONDAS / 2u; passo >= 1u; passo >>= 1) {
                #pragma unroll
                for (uint32_t o = 0u; o < passo; ++o) v[o] += v[o + passo];
            }
            float delta = v[0];
            if (somar) delta = bf16_para_f32(y_bf16[uint64_t(t_base + m) * n + linha]) + delta;
            somar_residual_m5(wide_buf + uint64_t(t_base + m) * uint64_t(3u * n) + linha, n, delta, escrita, retencao);
        }
    }
}

/** Uma projeção INT8 de `3072` colunas dentro de um lançamento conjunto. */
struct AlvoGemvInt8M5 {
    const uint16_t* x;    ///< `[M, 3072]` BF16
    const int8_t* dados;  ///< `[n, 3072]` INT8
    const float* escalas; ///< `[n]` FP32
    uint16_t* y_bf16;     ///< `[M, n]` BF16, ou nullptr quando a saída é `y_f32`
    float* y_f32;         ///< `[M, n]` FP32, ou nullptr
    uint32_t n;           ///< linhas de saída
    uint32_t bloco0;      ///< primeiro ladrilho desta projeção na grade
};

constexpr uint32_t GEMV_INT8_CONJUNTAS = 7u;   ///< projeções INT8 pequenas por lançamento
constexpr uint32_t GEMV_MXFP4_CONJUNTAS = 3u;  ///< projeções MXFP4 por lançamento

/** Projeções INT8 independentes que dividem a grade de um lançamento. */
struct GrupoGemvInt8M5 {
    AlvoGemvInt8M5 alvo[GEMV_INT8_CONJUNTAS];
    uint32_t quantidade;  ///< alvos válidos
};

/**
 * Atende o ladrilho `b` de um grupo de projeções INT8 pequenas de `3072` colunas.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @param b ladrilho dentro da grade do grupo
 * @param lds `bytes_lds_gemv_m5(TM, 3)` bytes de LDS, alinhados a 16
 * @param grupo projeções, em ordem crescente de `bloco0`
 * @param tokens quantidade M
 * @return void
 */
template <int TM>
__device__ __forceinline__ void corpo_gemv_int8_grupo_m5(uint32_t b, void* lds, const GrupoGemvInt8M5& grupo, uint32_t tokens) {
    AlvoGemvInt8M5 a = grupo.alvo[0];
    #pragma unroll
    for (uint32_t i = 1u; i < GEMV_INT8_CONJUNTAS; ++i) {
        if (i < grupo.quantidade && b >= grupo.alvo[i].bloco0) a = grupo.alvo[i];
    }
    corpo_gemv_int8_m5<TM, 1, 3u, 0, 0>(b - a.bloco0, lds, a.x, a.dados, a.escalas, a.y_bf16, a.y_f32, tokens, a.n,
                                        uint32_t(dimensoes_mistral5::OCULTO), 0u, nullptr, nullptr, nullptr, nullptr, nullptr);
}

/**
 * Várias projeções INT8 pequenas de `3072` colunas num lançamento: cada grupo de trabalho atende um ladrilho de uma delas.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @param grupo projeções; nenhuma pode ler a saída de outra
 * @param tokens quantidade M
 * @return void
 * @llmdoc Grid: `(sum_i ceil(n_i / 8), ceil(tokens / TM))`, Block: `(256)`, `0 B/lane` spill. Mesmas contas de
 *   `mistral5_gemv_int8_m16<TM, 1, 3>`; poupa um lançamento por projeção, que custa tanto quanto a menor delas.
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_int8_grupo_m5(GrupoGemvInt8M5 grupo, uint32_t tokens) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, 3u) / 16u];
    corpo_gemv_int8_grupo_m5<TM>(blockIdx.x, lds, grupo, tokens);
}

/**
 * Corpo do GEMV MXFP4: `v_perm_b32` + `v_dot2_f32_f16`. Parâmetros como em `mistral5_gemv_mxfp4_m16`.
 *
 * @param bloco índice do ladrilho de linhas dentro da matriz
 * @param lds `bytes_lds_gemv_m5(TM, PASSOS)` bytes de LDS, alinhados a 16
 * @return void
 */
template <int TM, int REP, uint32_t PASSOS, int FUSAO_ENTRADA, int FUSAO_SAIDA>
__device__ __forceinline__ void corpo_gemv_mxfp4_m5(
    uint32_t bloco,
    void* lds,
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_esc,
    uint16_t* __restrict__ y_bf16,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    const uint16_t* __restrict__ wide_in_read_logit,
    const uint16_t* __restrict__ wide_in_norm,
    uint16_t* __restrict__ wide_out_buf,
    const uint16_t* __restrict__ wide_out_write,
    const uint16_t* __restrict__ wide_out_ret
) {
    constexpr uint32_t FILAS = (REP > 1) ? 2u : 1u;
    const uint32_t t_base = blockIdx.y * uint32_t(TM);
    if (t_base >= tokens) return;
    const uint32_t tm = (tokens - t_base < uint32_t(TM)) ? (tokens - t_base) : uint32_t(TM);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t linha_base = bloco * (8u * uint32_t(REP)) + (tid >> 5);
    const uint32_t grupos_tot = k >> 5;
    const uint32_t giro = (PASSOS == 4u) ? ((tid >> 6) & 3u) : 0u;
    const uint32_t fatias = (k + PASSOS * 1024u - 1u) / (PASSOS * 1024u);

    uint32_t (&lds_x)[TM][PASSOS * 512u] = *static_cast<uint32_t (*)[TM][PASSOS * 512u]>(lds);
    float (&lds_rms)[TM * 8] = *reinterpret_cast<float (*)[TM * 8]>(&lds_x[TM - 1][0] + PASSOS * 512u);

    uint4 pend_w[FILAS][PASSOS];
    uint32_t pend_e[FILAS][PASSOS];                        // palavra alinhada que contém a escala
    #pragma unroll
    for (uint32_t r = 0; r < FILAS; ++r) {
        const uint32_t linha = (linha_base + r * 8u < n) ? (linha_base + r * 8u) : (n - 1u);
        #pragma unroll
        for (uint32_t p = 0; p < PASSOS; ++p) {
            const uint32_t gl = girar_passo_m5<PASSOS>(p, giro) * 32u + lane;
            const uint32_t g = (gl < grupos_tot) ? gl : (grupos_tot - 1u);
            const uint64_t ie = uint64_t(linha) * grupos_tot + g;
            pend_w[r][p] = carregar_peso_nt(w_pk + uint64_t(linha) * (k >> 1) + g * 16u);
            pend_e[r][p] = reinterpret_cast<const uint32_t*>(w_esc)[ie >> 2];
        }
    }
    float acc[REP][TM];
    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }
    uint32_t lds_q[4];
    #pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) lds_q[q] = lane * 16u + ((q + (lane >> 1)) & 3u) * 4u;

    #pragma nounroll
    for (uint32_t f = 0; f < fatias; ++f) {
        if (f > 0u) barreira_lds_m5();
        carregar_x_gemv_m5<TM, PASSOS, FUSAO_ENTRADA>(x, lds_x, lds_rms, t_base, tm, k, f * PASSOS * 1024u,
                                                      wide_in_read_logit, wide_in_norm);
        barreira_lds_m5();
        uint4 xr[PASSOS][4];                               // com 1 token, x fica em registrador para todas as linhas
        if constexpr (TM == 1) {
            #pragma unroll
            for (uint32_t p = 0; p < PASSOS; ++p) {
                const uint32_t pr = girar_passo_m5<PASSOS>(p, giro);
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) xr[p][q] = *reinterpret_cast<const uint4*>(&lds_x[0][pr * 512u + lds_q[q]]);
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < uint32_t(REP); ++r) {
            // Com 4 tokens, reler x da LDS a cada linha: em registrador ele não caberia.
            if constexpr (TM > 1) asm volatile("" ::: "memory");
            const uint32_t la = linha_base + r * 8u;
            const uint32_t linha_a = (la < n) ? la : (n - 1u);
            #pragma unroll
            for (uint32_t p = 0; p < PASSOS; ++p) {
                const uint32_t pr = girar_passo_m5<PASSOS>(p, giro);
                const uint32_t g = (f * PASSOS + pr) * 32u + lane;
                const bool valido = g < grupos_tot;
                const uint32_t byte_e = (linha_a * grupos_tot + (valido ? g : (grupos_tot - 1u))) & 3u;
                const float esc = decodificar_e8m0_f16_escala(uint8_t(pend_e[r % FILAS][p] >> (byte_e * 8u)));
                const uint4 pk4 = pend_w[r % FILAS][p];
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (uint32_t(m) < tm) {
                        uint4 x4[4];
                        #pragma unroll
                        for (uint32_t q = 0; q < 4u; ++q) {
                            if constexpr (TM == 1) x4[q] = xr[p][q];
                            else x4[q] = *reinterpret_cast<const uint4*>(&lds_x[m][pr * 512u + lds_q[q]]);
                        }
                        const float novo = fmaf(dot32_mxfp4_f16_fast(pk4, x4), esc, acc[r][m]);
                        acc[r][m] = fixar_vgpr_m5(valido ? novo : acc[r][m]);
                    }
                }
            }
            const uint32_t prox = r + FILAS;
            const uint32_t fp = f + ((prox >= uint32_t(REP)) ? 1u : 0u);
            if (fp < fatias) {
                const uint32_t lp = linha_base + (prox % uint32_t(REP)) * 8u;
                const uint32_t linha = (lp < n) ? lp : (n - 1u);
                #pragma unroll
                for (uint32_t p = 0; p < PASSOS; ++p) {
                    const uint32_t gl = (fp * PASSOS + girar_passo_m5<PASSOS>(p, giro)) * 32u + lane;
                    const uint32_t g = (gl < grupos_tot) ? gl : (grupos_tot - 1u);
                    const uint64_t ie = uint64_t(linha) * grupos_tot + g;
                    pend_w[r % FILAS][p] = carregar_peso_nt(w_pk + uint64_t(linha) * (k >> 1) + g * 16u);
                    pend_e[r % FILAS][p] = reinterpret_cast<const uint32_t*>(w_esc)[ie >> 2];
                }
            }
        }
    }
    gravar_saida_gemv_m5<TM, REP, FUSAO_SAIDA>(acc, nullptr, linha_base, t_base, tm, n, somar, y_bf16,
                                               static_cast<float*>(nullptr), wide_out_buf, wide_out_write, wide_out_ret);
}

/**
 * Projeção linear densa `MXFP4 W4A16` via `v_perm_b32` + `v_dot2_f32_f16`.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @tparam REP linhas por onda (`1` ou `4`; `8 * REP` linhas por CTA)
 * @tparam PASSOS passos de 1.024 colunas por fatia de LDS (`passos_gemv_m5`)
 * @tparam FUSAO_ENTRADA `0` = lê `x` BF16 direto; `1` = calcula `wide_residual_ler + RMSNorm` sobre `x` (`wide_buf`)
 * @tparam FUSAO_SAIDA `0` = grava/soma `y_bf16`; `1` = atualiza `wide_out_buf` in-place; `2` = `sqReLU` clamp
 * @param x entrada `[M, K]` BF16 (ou `wide_buf[M, 3, 3072]` se `FUSAO_ENTRADA == 1`)
 * @param w_pk `[N, K/2]` U8 pesos E2M1 empacotados
 * @param w_esc `[N, K/32]` U8 escalas UE8M0
 * @param y_bf16 `[M, N]` BF16 saída (ou termo prévio a somar se `somar == 1` com `FUSAO_SAIDA == 1`)
 * @param tokens quantidade M
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 32; `3072` quando `FUSAO_ENTRADA == 1`)
 * @param somar quando 1, soma à saída existente
 * @param wide_in_read_logit `[3]` BF16 logits de leitura (só com `FUSAO_ENTRADA == 1`)
 * @param wide_in_norm `[3072]` BF16 peso RMSNorm (só com `FUSAO_ENTRADA == 1`)
 * @param wide_out_buf `[M, 3, N]` BF16 atualizado in-place (só com `FUSAO_SAIDA == 1`)
 * @param wide_out_write `[3]` BF16 logits de escrita (só com `FUSAO_SAIDA == 1`)
 * @param wide_out_ret `[3]` BF16 logits de retenção (só com `FUSAO_SAIDA == 1`)
 * @return void
 * @llmdoc Grid: `((N + 8*REP - 1) / (8*REP), (tokens + TM - 1) / TM)`, Block: `(256)` (`8` waves32), `0 B/lane` spill.
 *   Duas linhas de pesos e escalas em voo por onda; a escala é lida como palavra de 32 bits, porque a leitura de 8 bits é
 *   esperada logo após o pedido. Grupos além de `K` leem o último válido e não somam.
 */
template <int TM, int REP, uint32_t PASSOS, int FUSAO_ENTRADA = 0, int FUSAO_SAIDA = 0>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_mxfp4_m16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_esc,
    uint16_t* __restrict__ y_bf16,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    const uint16_t* __restrict__ wide_in_read_logit = nullptr,
    const uint16_t* __restrict__ wide_in_norm = nullptr,
    uint16_t* __restrict__ wide_out_buf = nullptr,
    const uint16_t* __restrict__ wide_out_write = nullptr,
    const uint16_t* __restrict__ wide_out_ret = nullptr
) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, PASSOS) / 16u];
    corpo_gemv_mxfp4_m5<TM, REP, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>(blockIdx.x, lds, x, w_pk, w_esc, y_bf16, tokens, n, k, somar,
                                                                     wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
}

/** Uma projeção densa com mais de 1.024 linhas dentro de um lançamento conjunto. */
struct ProjecaoGemvM5 {
    const uint16_t* x;       ///< `[M, k]` BF16 (ou `wide_buf` quando a projeção lê o residual)
    const uint8_t* dados;    ///< pesos MXFP4 ou INT8
    const void* escalas;     ///< UE8M0 por bloco (MXFP4) ou FP32 por linha (INT8)
    uint16_t* y;             ///< `[M, n]` BF16
    uint32_t n;              ///< linhas de saída
    uint32_t k;              ///< colunas
};

/** Projeções de `3072` colunas que dividem a grade de um lançamento: as MXFP4 primeiro, depois as INT8 pequenas. */
struct GrupoEntradaM5 {
    ProjecaoGemvM5 mxfp4[GEMV_MXFP4_CONJUNTAS];
    uint32_t bloco0[GEMV_MXFP4_CONJUNTAS];  ///< primeiro ladrilho de cada projeção MXFP4
    uint32_t quantidade;                    ///< projeções MXFP4 válidas (`1..3`)
    uint32_t blocos_mxfp4;                  ///< ladrilhos das projeções MXFP4
    GrupoGemvInt8M5 int8;
};

/**
 * Projeções MXFP4 e INT8 independentes de um bloco físico, todas de `3072` colunas, num lançamento só.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @param grupo projeções; nenhuma pode ler a saída de outra
 * @param tokens quantidade M
 * @return void
 * @llmdoc Grid: `(blocos_mxfp4 + ladrilhos INT8, ceil(tokens / TM))`, Block: `(256)`, `0 B/lane` spill. Mesmas contas dos
 *   lançamentos separados.
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_entrada_bloco_m5(GrupoEntradaM5 grupo, uint32_t tokens) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, 3u) / 16u];
    const uint32_t b = blockIdx.x;
    if (b < grupo.blocos_mxfp4) {
        ProjecaoGemvM5 p = grupo.mxfp4[0];
        uint32_t bloco0 = 0u;
        #pragma unroll
        for (uint32_t i = 1u; i < GEMV_MXFP4_CONJUNTAS; ++i) {
            if (i < grupo.quantidade && b >= grupo.bloco0[i]) {
                p = grupo.mxfp4[i];
                bloco0 = grupo.bloco0[i];
            }
        }
        corpo_gemv_mxfp4_m5<TM, 4, 3u, 0, 0>(b - bloco0, lds, p.x, p.dados, static_cast<const uint8_t*>(p.escalas), p.y, tokens,
                                             p.n, uint32_t(dimensoes_mistral5::OCULTO), 0u, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        corpo_gemv_int8_grupo_m5<TM>(b - grupo.blocos_mxfp4, lds, grupo.int8, tokens);
    }
}

/**
 * `w_in` (MXFP4) e `w_beta_decay` (INT8) de um bloco GDP sem MoE, ambas lendo o residual por `wide_residual_ler + RMSNorm`.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @param w_in projeção MXFP4 com `x = wide_buf`
 * @param beta_decay projeção INT8 pequena com `x = wide_buf`
 * @param read_logit `[3]` BF16 logits de leitura
 * @param norma `[3072]` BF16 RMSNorm
 * @param tokens quantidade M
 * @return void
 * @llmdoc Grid: `(ceil(w_in.n / 32) + ceil(beta_decay.n / 8), ceil(tokens / TM))`, Block: `(256)`, `0 B/lane` spill. Mesmas
 *   contas dos lançamentos separados.
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_entrada_gdp_m5(ProjecaoGemvM5 w_in, AlvoGemvInt8M5 beta_decay, const uint16_t* __restrict__ read_logit,
                                  const uint16_t* __restrict__ norma, uint32_t tokens) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, 3u) / 16u];
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    const uint32_t blocos_in = (w_in.n + 31u) / 32u;
    if (blockIdx.x < blocos_in) {
        corpo_gemv_mxfp4_m5<TM, 4, 3u, 1, 0>(blockIdx.x, lds, w_in.x, w_in.dados, static_cast<const uint8_t*>(w_in.escalas), w_in.y,
                                             tokens, w_in.n, K, 0u, read_logit, norma, nullptr, nullptr, nullptr);
    } else {
        corpo_gemv_int8_m5<TM, 1, 3u, 1, 0>(blockIdx.x - blocos_in, lds, beta_decay.x, beta_decay.dados, beta_decay.escalas,
                                            beta_decay.y_bf16, nullptr, tokens, beta_decay.n, K, 0u, read_logit, norma,
                                            nullptr, nullptr, nullptr);
    }
}

/**
 * `w1` do ramo compartilhado do MoE (lê o residual, aplica `sqReLU`) junto com `up_proj` do ramo roteado.
 *
 * @tparam TM número máximo de tokens por ladrilho (`1` ou `4`)
 * @param w1 projeção MXFP4 com `x = wide_buf`
 * @param read_logit `[3]` BF16 logits de leitura de `w1`
 * @param norma `[3072]` BF16 RMSNorm de `w1`
 * @param up projeção INT8 de até `1024` colunas, independente de `w1`
 * @param tokens quantidade M
 * @return void
 * @llmdoc Grid: `(ceil(w1.n / 32) + ceil(up.n / 32), ceil(tokens / TM))`, Block: `(256)`, `0 B/lane` spill. Mesmas contas
 *   dos lançamentos separados.
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_w1_e_up_m5(ProjecaoGemvM5 w1, const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norma,
                              ProjecaoGemvM5 up, uint32_t tokens) {
    __shared__ uint4 lds[bytes_lds_gemv_m5(TM, 3u) / 16u];
    const uint32_t blocos_w1 = (w1.n + 31u) / 32u;
    if (blockIdx.x < blocos_w1) {
        corpo_gemv_mxfp4_m5<TM, 4, 3u, 1, 2>(blockIdx.x, lds, w1.x, w1.dados, static_cast<const uint8_t*>(w1.escalas), w1.y,
                                             tokens, w1.n, w1.k, 0u, read_logit, norma, nullptr, nullptr, nullptr);
    } else {
        corpo_gemv_int8_m5<TM, 4, 1u, 0, 0>(blockIdx.x - blocos_w1, lds, up.x, reinterpret_cast<const int8_t*>(up.dados),
                                            static_cast<const float*>(up.escalas), up.y, nullptr, tokens, up.n, up.k, 0u,
                                            nullptr, nullptr, nullptr, nullptr, nullptr);
    }
}

}  // namespace megakernel::mistral5
