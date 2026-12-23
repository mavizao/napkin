/**
 * Kernels dedicados de embedding, normas HC, projeções densas W8A16/W4A16 e cabeça lm_head/argmax/MTP para lote M = 4·V.
 *
 * Responsabilidades:
 * - expandir embedding INT8 das V vagas em paralelo para o resíduo HC F32 [4·V][10240] (δ = 0);
 * - executar combinação HC + norma RMS/Gemma por ramo em lançamento único (δ = 0), incluindo gravação direta do
 *   resíduo final da camada 47 no buffer global.hyper_connection_mixer.hyper_input de cada vaga;
 * - executar projeções densas W8A16 de GDN, PLE, QSA e HC com leitura única de pesos para todos os M = 4·V tokens via
 *   streaming de ativação na LDS (δ = 0 em VALU, preservando a ordem exata de acumulação FP32 do persistente);
 * - executar projeções densas W4A16 (MXFP4 linear K32 + escala E8M0) da GDN em VALU FP32 com leitura única de pesos
 *   para M = 4·V tokens (e versão M = 1 para cauda fora do persistente.hsaco);
 * - executar lm_head INT8 por faixas P4 com leitura única de pesos para as V vagas e fusão de argmax + verificação MTP.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Todos os kernels compilam na DLL fora do persistente.hsaco (0 impacto na pilha de 548 B). No modo padrão
 *   (Frente B) todas as operações são bit a bit equivalentes ao persistente.hsaco (δ = 0).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "memoria_m16.h"
#include "../argmax_chave.h"
#include "../f3_gdn/gdn_w8a16.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../f3_saida/w8a16_device.h"
#include "../f3_saida/cabeca_w8a16.h"

namespace megakernel::lote_real_m16 {

/**
 * @llmdoc Candidata K7a da Onda 2 (ativação da cabeça VALU na LDS), medida sobre a K14: número máximo de vagas cujas
 *   instâncias de cabeca_faixa_lote_m16 copiam x_f16 para a LDS uma vez por grupo e leem a ativação dali, em vez de
 *   relê-la do L2. Esta variante usa 2 (V ≤ 2, mais 40 KiB de LDS com V = 2 no Flash-Next); a outra variante medida
 *   usa 1 (só V = 1, mais 20 KiB). Com 3 ou 4 vagas a ativação não cabe nos 64 KiB do grupo, e essas instâncias
 *   continuam lendo do L2.
 */
inline constexpr int VAGAS_ATIVACAO_CABECA_LDS = 2;

/**
 * Expande os tokens de entrada das V vagas (4 tokens por vaga) em resíduo HC F32 [4·V][4][2560].
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (token_entrada I32)
 * @param peso tabela global.embed_tokens.peso INT8 [248320][2560]
 * @param escala vetor global.embed_tokens.escala F32 [248320]
 * @param residuo saída F32 [4·V][10240]
 * @return void
 * @llmdoc Grid (4·V) × 128. Mesma conta de executar_embedding_int8: __fmul_rn(float(q), s) seguido de RNE BF16 em F32.
 */
template <int V>
__global__ void __launch_bounds__(128) embedding_lote_m16(BancoVagasVerifyM16<V> banco,
                                                          const int8_t* __restrict__ peso,
                                                          const float* __restrict__ escala,
                                                          float* __restrict__ residuo) {
    const uint32_t linha = blockIdx.x;
    const uint32_t v = linha / uint32_t(TOKENS_POR_VAGA);
    const uint32_t t = linha % uint32_t(TOKENS_POR_VAGA);
    const uint64_t id = uint64_t(banco.vagas[v].token_entrada[t]);
    const char4* w = reinterpret_cast<const char4*>(peso + id * dimensoes_modelo::OCULTO);
    const float s = escala[id];
    float4* y = reinterpret_cast<float4*>(residuo + uint64_t(linha) * dimensoes_modelo::HC_LARGURA);
    auto conv = [s](signed char q) {
        return f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q), s)));
    };
    for (uint32_t g = threadIdx.x; g < uint32_t(dimensoes_modelo::OCULTO / 4); g += blockDim.x) {
        const char4 q = w[g];
        const float4 val = make_float4(conv(q.x), conv(q.y), conv(q.z), conv(q.w));
#pragma unroll
        for (uint32_t r = 0; r < uint32_t(dimensoes_modelo::HC_RAMOS); ++r)
            y[r * uint32_t(dimensoes_modelo::OCULTO / 4) + g] = val;
    }
}

/**
 * Combinação HC opcional + norma RMS/Gemma por ramo (f3_qsahc::hc_normar_ramo<COMBINAR, 256, true>).
 *
 * @tparam COMBINAR true = funde HC_injetar + grava x_saida + norma; false = apenas norma
 * @param p parâmetros de f3_qsahc::ParamHCNorma
 * @return void
 * @llmdoc Grid (4, 4·V) × 256. Reutiliza integralmente hc_normar_ramo com PESOS_ANTECIPADOS = true (δ = 0); com
 *   COMBINAR, isso também lê x e y_bloco da thread antes da primeira gravação de x_saida (ver hc_normar_ramo).
 */
template <bool COMBINAR>
__global__ void __launch_bounds__(256) hc_normar_lote_m16(f3_qsahc::ParamHCNorma p) {
    __shared__ float parciais[8];
    f3_qsahc::hc_normar_ramo<COMBINAR, 256, true>(p, parciais, int(blockIdx.x), int(blockIdx.y));
}

/**
 * Soma ordenada das parcelas do MoE de um token (k = 0..n_lin-1) nas POR colunas d = t + 256·e da thread.
 *
 * @tparam POR colunas por thread (HIDDEN / 256)
 * @param y_slot parcelas F32 [n_compactos][2560] quentes no L2
 * @param lin_tok linhas compactas do token na LDS [LINHAS_TOKEN] (só as n_lin primeiras são válidas)
 * @param n_lin parcelas do token (1..LINHAS_TOKEN)
 * @param t índice da thread no bloco de 256
 * @param soma saída: soma das parcelas por coluna
 * @return void
 * @llmdoc As LINHAS_TOKEN cargas de cada coluna saem sem condição (a linha k >= n_lin vira a linha 0 de y_slot, sempre
 *   alocada) e a soma escolhe por seleção: acc = (k < n_lin) ? acc + parcela : acc. É o mesmo resultado do laço
 *   condicional anterior, parcela a parcela e na mesma ordem (bits iguais por construção); o que muda é que as cargas
 *   não ficam presas atrás de um desvio por parcela, que deixava cada uma em série com a soma da anterior. Usada pela
 *   fusão pós-MoE do verify (hc_combinar_normar_pos_moe_lote_m16) e do draft (draft_hc_combinar_normar_pos_moe_m16).
 */
template <int POR>
__device__ __forceinline__ void somar_parcelas_moe_m16(const float* __restrict__ y_slot,
                                                       const uint32_t* lin_tok,
                                                       uint32_t n_lin,
                                                       int t,
                                                       float (&soma)[POR]) {
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        float parcela[f3moe::LINHAS_TOKEN];
#pragma unroll
        for (uint32_t k = 0; k < f3moe::LINHAS_TOKEN; ++k) {
            const uint32_t linha = (k < n_lin) ? lin_tok[k] : 0u;
            parcela[k] = y_slot[size_t(linha) * f3_qsahc::HIDDEN + d];
        }
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < f3moe::LINHAS_TOKEN; ++k) acc = (k < n_lin) ? acc + parcela[k] : acc;
        soma[e] = acc;
    }
}

/**
 * Funde a redução ordenada do MoE (k = 0..10 em L2, sem moe_combinar nem bloco_saida) com HC_combine e RMSNorm (Frente D).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam MODO 0 = apenas HC_combine (L00 pré-PLE), 1 = HC_combine + RMSNorm (L01..L46), 2 = L47 final (+ hyper_input_saida)
 * @param banco ponteiros das vagas (usado somente em MODO == 2)
 * @param tab TabelaSlots unificada (ordem crescente de expert + compartilhado no fim, δ = 0)
 * @param y_slot parcelas F32 [n_compactos][2560] quentes no cache L2
 * @param x resíduo pré-combinação F32 [4·V][10240]
 * @param inject logits de injeção do MoE F32 [4·V][4]
 * @param x_saida destino do resíduo combinado F32 [4·V][10240] (usado em MODO 0 e 1)
 * @param w_norma peso norma_hc F32 [10240] (usado em MODO 1 e 2)
 * @param normado saída normada BF16 [4·V][10240] (usado em MODO 1 e 2)
 * @return void
 * @llmdoc Grid (4, 4·V) × 256 (1 bloco por par (ramo r, token m), Onda 8A D1). Reduz VGPRs de 169 para ~56 (Occ 8 -> 16)
 *   e multiplica o paralelismo de blocos por 4× (16 CTAs em B=1, 64 CTAs em B=4), lendo y_slot quente no GL2/MALL e
 *   preservando a soma exata somar_parcelas_moe_m16 (δ = 0 bit a bit).
 */
template <int V, int MODO>
__global__ void __launch_bounds__(256) hc_combinar_normar_pos_moe_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                           const f3moe::TabelaSlots* __restrict__ tab,
                                                                           const float* __restrict__ y_slot,
                                                                           const float* __restrict__ x,
                                                                           const float* __restrict__ inject,
                                                                           float* __restrict__ x_saida,
                                                                           const float* __restrict__ w_norma,
                                                                           uint16_t* __restrict__ normado) {
    __shared__ float parciais[8];
    __shared__ uint32_t lin_tok[f3moe::LINHAS_TOKEN];
    __shared__ uint32_t n_lin_tok;

    const int r = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int t = int(threadIdx.x);
    if (t == 0) n_lin_tok = tab->n_linhas[m];
    if (t < int(f3moe::LINHAS_TOKEN)) lin_tok[t] = tab->linha[m][t];
    __syncthreads();

    const uint32_t n_lin = n_lin_tok;
    constexpr int POR = f3_qsahc::HIDDEN / 256;  // 10

    float w_reg[POR];
    if constexpr (MODO != 0) {
#pragma unroll
        for (int e = 0; e < POR; ++e) w_reg[e] = w_norma[r * f3_qsahc::HIDDEN + t + 256 * e];
    }

    float soma_moe[POR];
    somar_parcelas_moe_m16<POR>(y_slot, lin_tok, n_lin, t, soma_moe);

    const float fator = 2.0f / (1.0f + expf(-inject[m * f3_qsahc::HC + r] * (1.0f / f3_qsahc::HC)));
    const size_t base_m = (size_t(m) * f3_qsahc::HC + r) * f3_qsahc::HIDDEN;

    if constexpr (MODO == 0) {
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = t + 256 * e;
            x_saida[base_m + d] = fmaf(soma_moe[e], fator, x[base_m + d]);
        }
    } else {
        float* destino_vaga = nullptr;
        size_t base_v = 0;
        if constexpr (MODO == 2) {
            const int v = m / TOKENS_POR_VAGA;
            const int t_vaga = m % TOKENS_POR_VAGA;
            destino_vaga = banco.vagas[v].hyper_input_saida;
            base_v = (size_t(t_vaga) * f3_qsahc::HC + r) * f3_qsahc::HIDDEN;
        }
        float val[POR];
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = t + 256 * e;
            const float vm = fmaf(soma_moe[e], fator, x[base_m + d]);
            val[e] = vm;
            if constexpr (MODO == 2) destino_vaga[base_v + d] = vm;
            else x_saida[base_m + d] = vm;
            s += vm * vm;
        }
        s = f3_qsahc::soma_wave32(s);
        if ((t & 31) == 0) parciais[t >> 5] = s;
        __syncthreads();

        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += parciais[w];
        const float rr = rsqrtf(total / float(f3_qsahc::HIDDEN) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = t + 256 * e;
            normado[base_m + d] = f3_qsahc::f32_para_bf16(val[e] * rr * (1.0f + w_reg[e]));
        }
    }
}

/**
 * Projeção densa W8A16 VALU com leitura única de peso para M = 4·V tokens via streaming de KT = 512 na LDS (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam K largura da entrada (múltiplo de 512: 2560, 6144 ou 10240)
 * @tparam MODO f3_qsahc::ModoGemv (GEMV_F32 ou GEMV_HC_BAIXO)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída
 * @param saida_f32 destino F32 ([4·V][N] no GEMV_F32 ou logits [4·V][4] no GEMV_HC_BAIXO)
 * @param saida_bf16 destino BF16 ([4·V][320] no GEMV_HC_BAIXO; nulo no GEMV_F32)
 * @return void
 * @llmdoc Grid (ceil(N / (4·R))) × 128. Carrega fatias KT = 512 BF16 das M linhas na LDS (até 16 KiB para M = 16);
 *   cada wave lê 16 B de peso por linha UMA única vez para todos os M tokens e acumula na exata ordem crescente de
 *   fatia e elemento (i = 0..K/512-1, j = 0..15) seguida de somar_onda (DPP 1,2,4,8 + permlanex16): bits idênticos ao
 *   gemv_w8a16_onda_escrita (GDN/PLE) e gemv_w8a16_onda (QSA/HC_baixo).
 */
template <int V, int K, int MODO, int ONDAS_BLK = 4>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w8a16_valu_lote_m16(const int8_t* __restrict__ W,
                                                                            const float* __restrict__ escala,
                                                                            const uint16_t* __restrict__ x,
                                                                            int N,
                                                                            float* __restrict__ saida_f32,
                                                                            uint16_t* __restrict__ saida_bf16) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    static_assert(MODO == f3_qsahc::GEMV_F32 || MODO == f3_qsahc::GEMV_HC_BAIXO, "mode supported by KT=512 streaming");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int R = (M <= 8) ? 2 : 1;
    constexpr int THREADS = ONDAS_BLK * 32;
    constexpr int FATIAS = K / 512;
    constexpr int U4_FATIA = 512 / 8;  // 64 uint4 por linha na fatia de 512 BF16

    __shared__ uint4 x_lds[M][U4_FATIA];
    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int linha0 = (int(blockIdx.x) * ONDAS_BLK + onda) * R;
    const bool ativa = linha0 < N;

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const f3_gdn::v4i32* ptr_w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = min(linha0 + r, N - 1);
        ptr_w[r] = reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * K);
    }

#pragma unroll 1
    for (int fi = 0; fi < FATIAS; ++fi) {
        const int col_u4 = fi * U4_FATIA;
        for (int idx = tid; idx < M * U4_FATIA; idx += THREADS) {
            const int m = idx / U4_FATIA;
            const int q = idx - m * U4_FATIA;
            x_lds[m][q] = reinterpret_cast<const uint4*>(x + size_t(m) * K)[col_u4 + q];
        }
        __syncthreads();

        if (ativa) {
            f3_gdn::v4i32 wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r)
                wv[r] = f3_gdn::carregar_peso<true>(ptr_w[r] + fi * 32 + lane);

            float wf[R][16];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[r][j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
            }

#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a = x_lds[m][2 * lane];
                const uint4 b = x_lds[m][2 * lane + 1];
                float xf[16];
                f3_qsahc::bf16x8_para_f32(a, xf);
                f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc[r][m] = __builtin_fmaf(wf[r][j], xf[j], acc[r][m]);
                }
            }
        }
        __syncthreads();
    }

    if (!ativa) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = linha0 + r;
        if (ln >= N) continue;
        const float esc = escala[ln];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = f3_qsahc::soma_wave32(acc[r][m]);
            if (lane == 0) {
                const float v = s * esc;
                if constexpr (MODO == f3_qsahc::GEMV_F32) {
                    saida_f32[size_t(m) * N + ln] = v;
                } else {
                    if (ln < f3_qsahc::LOWRANK) {
                        const float u = v * (1.0f / f3_qsahc::HC);
                        saida_bf16[m * f3_qsahc::LOWRANK + ln] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                    } else {
                        saida_f32[m * f3_qsahc::HC + (ln - f3_qsahc::LOWRANK)] = v;
                    }
                }
            }
        }
    }
}

/**
 * Projeção densa W8A16 VALU sem LDS e sem barreiras com pré-carga de pesos da fatia fi+1 (V = 1..2, δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4; `V = 2` equivale a `M = 8` no `verify_t8` de `B=1`)
 * @tparam K largura da entrada (múltiplo de 512: 2560, 6144 ou 10240)
 * @tparam MODO f3_qsahc::ModoGemv (GEMV_F32 ou GEMV_HC_BAIXO)
 * @tparam R linhas de peso por wave (`1` em `HC_down` `V = 1` -> `162` CTAs; `2` em `HC_down` `V = 2` / `verify_t8` -> `81` CTAs e em `qsa_o_proj`)
 * @tparam ONDAS_BLK waves por CTA (`2` em `HC_down` -> `162` CTAs com `R = 1` ou `81` CTAs com `R = 2`; `4` em `qsa_o_proj`)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][K] residente no L1/L2 (20–80 KiB em V = 1)
 * @param N linhas de saída
 * @param saida_f32 destino F32 ([4·V][N] ou [4·V][4])
 * @param saida_bf16 destino BF16 ([4·V][320] no GEMV_HC_BAIXO; nulo no GEMV_F32)
 * @return void
 * @llmdoc Elimina 100% da LDS e todas as 2·(K/512) barreiras __syncthreads() por lançamento, antecipando a carga de
 *   pesos fi+1 antes dos FMAs da fatia fi. Mantém exatamente a mesma ordem crescente fi = 0..FATIAS-1, j = 0..15 e
 *   soma_wave32 de densa_w8a16_valu_lote_m16 (100% δ = 0 bit a bit).
 */
template <int V, int K, int MODO, int R = 1, int ONDAS_BLK = 4>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w8a16_valu_sem_lds_lote_m16(const int8_t* __restrict__ W,
                                                                                    const float* __restrict__ escala,
                                                                                    const uint16_t* __restrict__ x,
                                                                                    int N,
                                                                                    float* __restrict__ saida_f32,
                                                                                    uint16_t* __restrict__ saida_bf16) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    static_assert(MODO == f3_qsahc::GEMV_F32 || MODO == f3_qsahc::GEMV_HC_BAIXO, "supported mode");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int FATIAS = K / 512;

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int linha0 = (int(blockIdx.x) * ONDAS_BLK + onda) * R;
    if (linha0 >= N) return;

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const f3_gdn::v4i32* ptr_w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = min(linha0 + r, N - 1);
        ptr_w[r] = reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * K) + lane;
    }
    const uint4* ptr_x[M];
#pragma unroll
    for (int m = 0; m < M; ++m)
        ptr_x[m] = reinterpret_cast<const uint4*>(x + size_t(m) * K) + 2 * lane;

    f3_gdn::v4i32 w_prox[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(ptr_w[r]);

#pragma unroll 1
    for (int fi = 0; fi < FATIAS; ++fi) {
        f3_gdn::v4i32 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = w_prox[r];
        if (fi + 1 < FATIAS) {
            const int desl_w = (fi + 1) * 32;
#pragma unroll
            for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(ptr_w[r] + desl_w);
        }
        float wf[R][16];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < 16; ++j)
                wf[r][j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
        }
        const int desl_x = fi * 64;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 a = ptr_x[m][desl_x];
            const uint4 b = ptr_x[m][desl_x + 1];
            float xf[16];
            f3_qsahc::bf16x8_para_f32(a, xf);
            f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[r][m] = __builtin_fmaf(wf[r][j], xf[j], acc[r][m]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = linha0 + r;
        if (ln >= N) continue;
        const float esc = escala[ln];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = f3_qsahc::soma_wave32(acc[r][m]);
            if (lane == 0) {
                const float v = s * esc;
                if constexpr (MODO == f3_qsahc::GEMV_F32) {
                    saida_f32[size_t(m) * N + ln] = v;
                } else {
                    if (ln < f3_qsahc::LOWRANK) {
                        const float u = v * (1.0f / f3_qsahc::HC);
                        saida_bf16[m * f3_qsahc::LOWRANK + ln] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                    } else {
                        saida_f32[m * f3_qsahc::HC + (ln - f3_qsahc::LOWRANK)] = v;
                    }
                }
            }
        }
    }
}

/**
 * Projeção HC_up + mistura dos 4 ramos (10240 × 320) com leitura única de peso para M = 4·V tokens (δ = 0),
 * com captura opcional de tap DFlash2 no epílogo quando CAPTURAR_TAP = true.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam CAPTURAR_TAP quando true, grava o tap DFlash2 (média FP32 dos 4 ramos de tap_res_hc ou cópia de misturado)
 * @param W peso INT8 [10240][320] permutado d*4 + r
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [4·V][320] (hc_silu)
 * @param normado entrada BF16 [4·V][10240] (hc_norm)
 * @param misturado saída BF16 [4·V][2560] (hc_mix)
 * @param tap_res_hc resíduo pós-MoE FP32 [M][4][2560] da camada anterior (Flash-Next; nullptr no Qwen4)
 * @param tap_dst destino BF16 da fatia do tap em taps_brutos + tap_idx * OCULTO (passo 5 * OCULTO por linha m)
 * @param tap_m_max número de linhas iniciais capturadas no tap (4 no verify M16 multi-vaga, 8 no verify_t8)
 * @return void
 * @llmdoc Em V = 1..2 (Flash-Next, K = 320), opera com 0 B de LDS e 0 barreiras, emitindo as 4 cargas NT de peso
 *   (r = 0..3) no topo antes das leituras L1 de escala/normado/x. Nos demais casos usa K inteiro na LDS (<= 10 KiB).
 *   Com CAPTURAR_TAP = false gera o mesmo código sem instruções extras; com CAPTURAR_TAP = true elimina os 5 kernels
 *   separados de tap DFlash2 por passo mantendo a exata ordem de FMA e arredondamento RNE BF16 (100% δ = 0).
 */
template <int V, bool CAPTURAR_TAP = false>
__global__ void __launch_bounds__(256, (V <= 2) ? 16 : 1) densa_hc_cima_valu_lote_m16(const int8_t* __restrict__ W,
                                                                                      const float* __restrict__ escala,
                                                                                      const uint16_t* __restrict__ x,
                                                                                      const uint16_t* __restrict__ normado,
                                                                                      uint16_t* __restrict__ misturado,
                                                                                      const float* __restrict__ tap_res_hc = nullptr,
                                                                                      uint16_t* __restrict__ tap_dst = nullptr,
                                                                                      int tap_m_max = 0) {
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int K = f3_qsahc::LOWRANK;  // 320
    constexpr int U4_K = K / 8;           // 40 uint4 por linha
    constexpr int PEDACOS = K / 16;       // 20 pedaços de 16 elementos
    static_assert(PEDACOS <= 32, "PEDACOS must fit in one wave32");

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int d = int(blockIdx.x) * 8 + onda;

    if constexpr (V <= 2 && PEDACOS != 16) {
        // Caminho rápido V=1..2 (K=320, Flash-Next): zero LDS e zero __syncthreads() (hc_silu = 2,56–5,12 KiB em L1).
        // Dispara primeiro as 4 cargas NT de peso (DRAM) para cobrir a latência atrás das leituras L1 de escala/normado/x,
        // mantendo <= 96 VGPRs (Occ = 16 waves/SIMD) e a mesma ordem exata de FMA j = 0..15 (δ = 0).
        if (d >= f3_qsahc::HIDDEN) return;
        f3_gdn::v4i32 wv[4];
        if (lane < PEDACOS) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                wv[r] = f3_gdn::carregar_peso<true>(
                    reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4 + r) * K) + lane);
            }
        }
        const float4 esc4 = *reinterpret_cast<const float4*>(escala + d * 4);
        float norm_meu = 0.0f;
        if (lane < 4 * M) {
            const int r_n = lane / M;
            const int m_n = lane - r_n * M;
            norm_meu = f3_qsahc::bf16_para_f32(
                normado[size_t(m_n) * f3_qsahc::LINHAS_HC_CIMA + r_n * f3_qsahc::HIDDEN + d]);
        }
        float soma[M];
#pragma unroll
        for (int m = 0; m < M; ++m) soma[m] = 0.0f;

        // V = 1..2 (M = 4 ou 8): lê px[0..1] por m direto do L1 (2,56–5,12 KiB) com r em #pragma unroll 1, mantendo <= 76 VGPRs, Occ = 16 e 0 spill.
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const f3_gdn::v4i32 wvr = (r == 0) ? wv[0] : (r == 1) ? wv[1] : (r == 2) ? wv[2] : wv[3];
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            if (lane < PEDACOS) {
                float wf[16];
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[j] = float(int32_t(uint32_t(wvr[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll 1
                for (int m = 0; m < M; ++m) {
                    const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * K) + 2 * lane;
                    const uint4 a = px[0];
                    const uint4 b = px[1];
                    float xf[16];
                    f3_qsahc::bf16x8_para_f32(a, xf);
                    f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc[m] = __builtin_fmaf(wf[j], xf[j], acc[m]);
                }
            }
            const float esc_r = (r == 0) ? esc4.x : (r == 1) ? esc4.y : (r == 2) ? esc4.z : esc4.w;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float sr = f3_qsahc::soma_wave32(acc[m]);
                const float nb = __shfl(norm_meu, r * M + m, 32);
                if (lane == 0) {
                    const float g = sr * esc_r;
                    soma[m] += nb * (1.0f / (1.0f + expf(-g)));
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(soma[m] * (1.0f / f3_qsahc::HC));
                misturado[size_t(m) * f3_qsahc::HIDDEN + d] = mix_bf16;
                if constexpr (CAPTURAR_TAP) {
                    if (tap_dst != nullptr && tap_res_hc == nullptr && m < tap_m_max) {
                        tap_dst[size_t(m) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] = mix_bf16;
                    }
                }
            }
        }
        if constexpr (CAPTURAR_TAP) {
            if (tap_dst != nullptr && tap_res_hc != nullptr && lane < tap_m_max) {
                const float* base = tap_res_hc + size_t(lane) * size_t(f3_qsahc::HC * f3_qsahc::HIDDEN);
                const float s_tap = base[d] + base[f3_qsahc::HIDDEN + d] +
                                    base[2 * f3_qsahc::HIDDEN + d] + base[3 * f3_qsahc::HIDDEN + d];
                tap_dst[size_t(lane) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] =
                    f3_qsahc::f32_para_bf16(s_tap * 0.25f);
            }
        }
    } else {
        __shared__ uint4 x_lds[M][U4_K];
        for (int idx = tid; idx < M * U4_K; idx += 256) {
            const int m = idx / U4_K;
            const int q = idx - m * U4_K;
            x_lds[m][q] = reinterpret_cast<const uint4*>(x + size_t(m) * K)[q];
        }
        __syncthreads();

        if (d >= f3_qsahc::HIDDEN) return;

    float soma[M];
#pragma unroll
    for (int m = 0; m < M; ++m) soma[m] = 0.0f;

    if constexpr (PEDACOS == 16) {
        // K = 256 (Qwen4-35B-A3B): empacota 2 ramos HC por wave32 (lanes 0..15 e 16..31),
        // usando exatamente f3_qsahc::soma_linha16 e ordem r = 0..3 (100% δ = 0, 0 spill).
        float norm_meu_q4 = 0.0f;
        if constexpr (M == 8) {
            const int r_l = lane >> 3;
            const int m_l = lane & 7;
            norm_meu_q4 = f3_qsahc::bf16_para_f32(
                normado[size_t(m_l) * f3_qsahc::LINHAS_HC_CIMA + r_l * f3_qsahc::HIDDEN + d]);
        }
        const int metade = lane >> 4;
        const int lane16 = lane & 15;
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int r = 2 * p + metade;
            const int ln = d * 4 + r;
            const float esc_r = escala[ln];
            const f3_gdn::v4i32 wv = f3_gdn::carregar_peso<true>(
                reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * K) + lane16);
            float wf[16];
#pragma unroll
            for (int j = 0; j < 16; ++j)
                wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
            const float esc_outro = f3_qsahc::outra_linha16(esc_r);
#pragma unroll 1
            for (int m = 0; m < M; ++m) {
                const uint4 a = x_lds[m][2 * lane16];
                const uint4 b = x_lds[m][2 * lane16 + 1];
                float xf[16];
                f3_qsahc::bf16x8_para_f32(a, xf);
                f3_qsahc::bf16x8_para_f32(b, xf + 8);
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) acc = __builtin_fmaf(wf[j], xf[j], acc);
                const float sr = f3_qsahc::soma_linha16(acc);
                const float sr_outro = f3_qsahc::outra_linha16(sr);
                const int r0 = 2 * p;
                const int r1 = r0 + 1;
                float norm0_shfl = 0.0f;
                float norm1_shfl = 0.0f;
                if constexpr (M == 8) {
                    norm0_shfl = __shfl(norm_meu_q4, r0 * 8 + m, 32);
                    norm1_shfl = __shfl(norm_meu_q4, r1 * 8 + m, 32);
                }
                if (lane == 0) {
                    const float g0 = sr * esc_r;
                    const float norm0 = (M == 8)
                        ? norm0_shfl
                        : f3_qsahc::bf16_para_f32(
                              normado[size_t(m) * f3_qsahc::LINHAS_HC_CIMA + r0 * f3_qsahc::HIDDEN + d]);
                    soma[m] += norm0 * (1.0f / (1.0f + expf(-g0)));
                    const float g1 = sr_outro * esc_outro;
                    const float norm1 = (M == 8)
                        ? norm1_shfl
                        : f3_qsahc::bf16_para_f32(
                              normado[size_t(m) * f3_qsahc::LINHAS_HC_CIMA + r1 * f3_qsahc::HIDDEN + d]);
                    soma[m] += norm1 * (1.0f / (1.0f + expf(-g1)));
                }
            }
        }
    } else {
        float norm_meu = 0.0f;
        if constexpr (M == 8) {
            const int r_l = lane >> 3;
            const int m_l = lane & 7;
            norm_meu = f3_qsahc::bf16_para_f32(
                normado[size_t(m_l) * f3_qsahc::LINHAS_HC_CIMA + r_l * f3_qsahc::HIDDEN + d]);
        }
        f3_gdn::v4i32 wv_prox = {0, 0, 0, 0};
        if (lane < PEDACOS) {
            wv_prox = f3_gdn::carregar_peso<true>(
                reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4) * K) + lane);
        }
        float esc_prox = escala[d * 4];
        auto passo_r = [&](int r, auto tem_prox) {
            const f3_gdn::v4i32 wv = wv_prox;
            const float esc_r = esc_prox;
            uint16_t norm_bits[(M == 8) ? 1 : M];
            if constexpr (M != 8) {
                if (lane == 0) {
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        norm_bits[m] = normado[size_t(m) * f3_qsahc::LINHAS_HC_CIMA + r * f3_qsahc::HIDDEN + d];
                }
            }
            if constexpr (decltype(tem_prox)::value) {
                __builtin_amdgcn_sched_barrier(0);
                const int ln_prox = d * 4 + (r + 1);
                if (lane < PEDACOS) {
                    wv_prox = f3_gdn::carregar_peso<true>(
                        reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln_prox) * K) + lane);
                }
                esc_prox = escala[ln_prox];
            }
            __builtin_amdgcn_sched_barrier(0);
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            if (lane < PEDACOS) {
                float wf[16];
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 a = x_lds[m][2 * lane];
                    const uint4 b = x_lds[m][2 * lane + 1];
                    float xf[16];
                    f3_qsahc::bf16x8_para_f32(a, xf);
                    f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc[m] = __builtin_fmaf(wf[j], xf[j], acc[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float sr = f3_qsahc::soma_wave32(acc[m]);
                if constexpr (M == 8) {
                    const float nb = __shfl(norm_meu, r * 8 + m, 32);
                    if (lane == 0) {
                        const float g = sr * esc_r;
                        soma[m] += nb * (1.0f / (1.0f + expf(-g)));
                    }
                } else {
                    if (lane == 0) {
                        const float g = sr * esc_r;
                        soma[m] += f3_qsahc::bf16_para_f32(norm_bits[m]) * (1.0f / (1.0f + expf(-g)));
                    }
                }
            }
        };
#pragma unroll 1
        for (int r = 0; r < 3; ++r) passo_r(r, std::true_type{});
        passo_r(3, std::false_type{});
    }

        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(soma[m] * (1.0f / f3_qsahc::HC));
                misturado[size_t(m) * f3_qsahc::HIDDEN + d] = mix_bf16;
                if constexpr (CAPTURAR_TAP) {
                    if (tap_dst != nullptr && tap_res_hc == nullptr && m < tap_m_max) {
                        tap_dst[size_t(m) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] = mix_bf16;
                    }
                }
            }
        }
        if constexpr (CAPTURAR_TAP) {
            if (tap_dst != nullptr && tap_res_hc != nullptr && lane < tap_m_max) {
                const float* base = tap_res_hc + size_t(lane) * size_t(f3_qsahc::HC * f3_qsahc::HIDDEN);
                const float s_tap = base[d] + base[f3_qsahc::HIDDEN + d] +
                                    base[2 * f3_qsahc::HIDDEN + d] + base[3 * f3_qsahc::HIDDEN + d];
                tap_dst[size_t(lane) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] =
                    f3_qsahc::f32_para_bf16(s_tap * 0.25f);
            }
        }
    }
}

/**
 * Converte a ativação BF16 [4·V][2560] para o leiaute F16 permutado exigido por f3s::calcular_unidade_int8.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param x ativação BF16 [4·V][2560] (hc_mix final)
 * @param x_f16 saída U32 [4·V][1280] (pares F16 no leiaute SUB = 16)
 * @return void
 * @llmdoc Grid (4·V) × 256. Reproduz exatamente a permutação de f3s::carregar_ativacao_linhas<M, 2560, 16> para que
 *   lm_head_faixa_lote_m16 leia os 80 KiB direto do L2 sem recomputar a conversão em 320 blocos.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_converter_x_f16_lote_m16(const uint16_t* __restrict__ x,
                                                                       uint32_t* __restrict__ x_f16) {
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int SUB = 16;
    const int m = int(blockIdx.x);
    const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + size_t(m) * K);
    uint32_t* ym = x_f16 + size_t(m) * (K / 2);
    for (int i = int(threadIdx.x); i < K / 2; i += 256) {
        const uint32_t par = xm[i];
        const float a = __uint_as_float(par << 16);
        const float b = __uint_as_float(par & 0xFFFF0000u);
        const f3s::meio2 h = {(_Float16)a, (_Float16)b};
        const int k = 2 * i;
        const int c = k / SUB;
        const int j = (k % SUB) / 8;
        ym[(j * (K / SUB) + c) * 4 + (k % 8) / 2] = __builtin_bit_cast(uint32_t, h);
    }
}

/**
 * Copia a ativação F16 permutada das V vagas para a LDS do grupo (candidata K7a) e devolve o endereço da cópia.
 *
 * @tparam V número de vagas do conjunto (1..VAGAS_ATIVACAO_CABECA_LDS)
 * @param x_f16 ativação F16 permutada [4·V][OCULTO/2] (cabeca_converter_x_f16_lote_m16)
 * @return endereço da cópia na LDS, com o mesmo leiaute [4·V][OCULTO/2]
 * @llmdoc Cópia palavra a palavra em cargas de 16 B, terminada por __syncthreads; os valores lidos depois são os
 *   mesmos bits de x_f16, que nenhum kernel grava enquanto a cabeça roda. É o contrato de calcular_unidade_int8
 *   (ativação na LDS), o mesmo que draft_cabeca_base_comum_lote_m16 já segue.
 */
template <int V>
__device__ __forceinline__ const uint32_t* copiar_ativacao_cabeca_lds(const uint32_t* __restrict__ x_f16) {
    constexpr int PALAVRAS = V * TOKENS_POR_VAGA * (dimensoes_modelo::OCULTO / 2);
    static_assert(PALAVRAS % 4 == 0, "the copy advances in 16 B words");
    __shared__ __attribute__((aligned(16))) uint32_t x_lds[PALAVRAS];
    const uint4* origem = reinterpret_cast<const uint4*>(x_f16);
    uint4* destino = reinterpret_cast<uint4*>(x_lds);
    for (int i = int(threadIdx.x); i < PALAVRAS / 4; i += int(blockDim.x)) destino[i] = origem[i];
    __syncthreads();
    return x_lds;
}

/**
 * Faixa P4 da cabeça lm_head INT8 para as V vagas com leitura única dos pesos (δ = 0, sem escrita de global.logits).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param x_f16 ativação F16 permutada [4·V][1280] (cabeca_converter_x_f16_lote_m16)
 * @param peso global.lm_head.peso INT8 [248320][2560]
 * @param escala global.lm_head.escala F32 [248320]
 * @param parcial_val saída de máximos F32 [4·V][320]
 * @param parcial_idx saída de índices I64 [4·V][320]
 * @return void
 * @llmdoc Grid (320) × 128. Cada faixa percorre suas 832 (faixa < 40) ou 768 (faixa >= 40) colunas em unidades de 2
 *   linhas; cada unidade de peso INT8 é pedida uma vez em anel (pedir_unidade_int8) e aplicada às V vagas por
 *   calcular_unidade_int8<2560, 2, 4> + reduzir_borboleta<8>, garantindo argmax bit a bit idêntico ao persistente.
 *   Candidata K14 (cabeça VALU do lote sem spill): dois valores ficam opacos ao compilador por um asm volátil vazio,
 *   que não muda bit nenhum. A ativação recebe um deslocamento zero opaco a cada unidade, e o compilador deixa de içar
 *   para fora do laço de unidades as 80 cargas de 16 B da ativação (invariantes com V = 1), que não cabem nos 256 VGPR
 *   e iam para o scratch. Com V > 1, os pesos da unidade (qv) ficam opacos a cada vaga, e o compilador deixa de içar
 *   para fora do laço de vagas as 80 conversões INT8 → F16 dos pesos; cada vaga converte de novo os mesmos pesos. Só
 *   muda onde os valores moram: as mesmas cargas, as mesmas conversões e as mesmas contas na mesma ordem.
 *   Candidata K7a: com V ≤ VAGAS_ATIVACAO_CABECA_LDS, a ativação é lida de uma cópia na LDS
 *   (copiar_ativacao_cabeca_lds).
 */
template <int V, bool GRAVAR_LOGITS = false>
__global__ void __launch_bounds__(128) cabeca_faixa_lote_m16(const uint32_t* __restrict__ x_f16,
                                                             const uint8_t* __restrict__ peso,
                                                             const float* __restrict__ escala,
                                                             float* __restrict__ parcial_val,
                                                             int64_t* __restrict__ parcial_idx,
                                                             float* __restrict__ logits_saida = nullptr) {
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int M_VAGA = TOKENS_POR_VAGA;
    constexpr int V_BORB = 2 * M_VAGA;  // 8
    constexpr int NL = f3s::cargas_unidade_int8<K, 2>();

    const uint32_t faixa = blockIdx.x;
    const uint32_t col_ini = (faixa < 40u) ? (faixa * 832u) : (40u * 832u + (faixa - 40u) * 768u);
    const uint32_t largura = (faixa < 40u) ? 832u : 768u;
    const uint32_t unidades = largura / 2u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t onda = threadIdx.x >> 5;

    const int idx_b = f3s::indice_borboleta<V_BORB>(int(lane));
    const uint32_t r_lane = uint32_t(idx_b / M_VAGA);
    const uint32_t t_lane = uint32_t(idx_b - int(r_lane) * M_VAGA);

    __shared__ int32_t s_chave[V][128];
    __shared__ uint32_t s_indice[V][128];
    __shared__ float s_valor[V][128];
#pragma unroll
    for (int v = 0; v < V; ++v) {
        s_chave[v][threadIdx.x] = INT32_MIN;
        s_indice[v][threadIdx.x] = UINT32_MAX;
        s_valor[v][threadIdx.x] = -INFINITY;
    }
    const uint32_t* x_origem = x_f16;
    if constexpr (V <= VAGAS_ATIVACAO_CABECA_LDS) x_origem = copiar_ativacao_cabeca_lds<V>(x_f16);

    uint4 qv[NL];
#pragma unroll 1
    for (uint32_t u = onda; u < unidades; u += 4u) {
        const uint32_t base = col_ini + 2u * u;
        f3s::pedir_unidade_int8<K, 2>(peso + uint64_t(base) * K, int(lane), qv);
        const uint32_t col = base + r_lane;
        const float esc_col = escala[col];
        uint32_t deslocamento_x = 0u;
        asm volatile("" : "+s"(deslocamento_x));  // zero que o compilador não enxerga: as cargas de x ficam na unidade
        const uint32_t* x_unidade = x_origem + deslocamento_x;
#pragma unroll 1
        for (int v = 0; v < V; ++v) {
            float acc[V_BORB];
            if constexpr (V > 1) {
#pragma unroll
                for (int i = 0; i < NL; ++i)  // mesmos bits; só impede içar a conversão dos pesos para fora das vagas
                    asm volatile("" : "+v"(qv[i].x), "+v"(qv[i].y), "+v"(qv[i].z), "+v"(qv[i].w));
            }
            f3s::calcular_unidade_int8<K, 2, M_VAGA>(qv, x_unidade + size_t(v * M_VAGA) * (K / 2), int(lane), acc);
            f3s::reduzir_borboleta<V_BORB>(acc, int(lane));
            const float val = acc[0] * esc_col;
            if constexpr (GRAVAR_LOGITS) {
                logits_saida[size_t(v * M_VAGA + int(t_lane)) * dimensoes_modelo::VOCABULARIO + col] = val;
            }
            const int32_t kv = u6_chave(val);
            if (u6_melhor(kv, col, s_chave[v][threadIdx.x], s_indice[v][threadIdx.x])) {
                s_chave[v][threadIdx.x] = kv;
                s_indice[v][threadIdx.x] = col;
                s_valor[v][threadIdx.x] = val;
            }
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int v = 0; v < V; ++v) {
        if (threadIdx.x < uint32_t(M_VAGA)) {
            int32_t bc = INT32_MIN;
            uint32_t bi = UINT32_MAX;
            float bv = -INFINITY;
            for (uint32_t i = 0; i < 128u; ++i) {
                const int ii = f3s::indice_borboleta<V_BORB>(int(i & 31u));
                if (uint32_t(ii - (ii / M_VAGA) * M_VAGA) != threadIdx.x) continue;
                if (u6_melhor(s_chave[v][i], s_indice[v][i], bc, bi)) {
                    bc = s_chave[v][i];
                    bi = s_indice[v][i];
                    bv = s_valor[v][i];
                }
            }
            const uint32_t m_global = uint32_t(v * M_VAGA) + threadIdx.x;
            parcial_val[size_t(m_global) * CABECA_FAIXAS_P4 + faixa] = bv;
            parcial_idx[size_t(m_global) * CABECA_FAIXAS_P4 + faixa] = int64_t(bi);
        }
    }
}

/**
 * Funde a redução final do argmax (320 faixas P4) com a verificação MTP greedy (CORPO 64) para as V vagas.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (token_entrada, argmax, mtp_tokens, mtp_num_bonus, mtp_proximo_token)
 * @param parcial_val máximos F32 [4·V][320]
 * @param parcial_idx índices I64 [4·V][320]
 * @param resumo_dev opcional [V][9] (argmax[4], num_bonus, mtp_tokens[4]) para leitura D2H única de 36 B por vaga
 * @return void
 * @llmdoc Grid (V) × 128. Wave t (0..3) reduz o argmax do token t da vaga v; após __syncthreads(), a thread 0 aplica
 *   exatamente executar_verificar_u6 (T = 4), gravando global.argmax, mtp.tokens, mtp.num_bonus e mtp.proximo_token.
 */
template <int V>
__global__ void __launch_bounds__(128) argmax_verificar_mtp_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                     const float* __restrict__ parcial_val,
                                                                     const int64_t* __restrict__ parcial_idx,
                                                                     int32_t* __restrict__ resumo_dev = nullptr) {
    const uint32_t v = blockIdx.x;
    const uint32_t t = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m = v * uint32_t(TOKENS_POR_VAGA) + t;
    __shared__ int32_t greedy_vaga[TOKENS_POR_VAGA];

    int32_t chave = INT32_MIN;
    uint32_t indice = UINT32_MAX;
    for (uint32_t j = lane; j < uint32_t(CABECA_FAIXAS_P4); j += 32u) {
        const float x = parcial_val[size_t(m) * CABECA_FAIXAS_P4 + j];
        const uint32_t id = uint32_t(parcial_idx[size_t(m) * CABECA_FAIXAS_P4 + j]);
        const int32_t kv = u6_chave(x);
        if (u6_melhor(kv, id, chave, indice)) {
            chave = kv;
            indice = id;
        }
    }
    for (uint32_t d = 16u; d > 0u; d >>= 1) {
        const int32_t ok = __shfl_down(chave, int(d), 32);
        const uint32_t oi = __shfl_down(indice, int(d), 32);
        if (lane + d < 32u && u6_melhor(ok, oi, chave, indice)) {
            chave = ok;
            indice = oi;
        }
    }
    if (lane == 0u) {
        const int32_t coluna = u6_coluna_finita(chave, indice);
        banco.vagas[v].argmax[t] = coluna;
        greedy_vaga[t] = coluna;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        const int32_t* entrada = banco.vagas[v].token_entrada;
        int32_t* out = banco.vagas[v].mtp_tokens;
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        int32_t saidas[TOKENS_POR_VAGA];
        for (uint32_t pos = 0u; pos + 1u < uint32_t(TOKENS_POR_VAGA); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = greedy_vaga[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
            saidas[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = greedy_vaga[TOKENS_POR_VAGA - 1u];
            ++bonus_idx;
        }
        out[TOKENS_POR_VAGA - 1u] = bonus;
        saidas[TOKENS_POR_VAGA - 1u] = bonus;
        banco.vagas[v].mtp_num_bonus[0] = bonus_idx;
        banco.vagas[v].mtp_proximo_token[0] = saidas[bonus_idx];
        if (resumo_dev) {
            int32_t* r = resumo_dev + size_t(v) * 9u;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[p] = greedy_vaga[p];
            r[4] = bonus_idx;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[5u + p] = saidas[p];
        }
    }
}

/**
 * Carrega uma fatia [M][KT] de ativações BF16 na LDS com passo (KT + 8) para evitar conflitos de banco (WMMA Frente C).
 *
 * @tparam M linhas de ativação (8, 12 ou 16)
 * @tparam KT largura da fatia em BF16 (múltiplo de 32)
 * @tparam THREADS threads do bloco (múltiplo de 32)
 * @param x ativação BF16 global [M][K]
 * @param K largura total de x
 * @param k_ini deslocamento inicial da fatia
 * @param dst buffer destino em LDS [M][KT + 8]
 * @return void
 */
template <int M, int KT, int THREADS>
__device__ __forceinline__ void carregar_fatia_x_wmma_m16(const uint16_t* __restrict__ x,
                                                          int K,
                                                          int k_ini,
                                                          uint16_t* dst) {
    constexpr int PASSO = KT + 8;
    constexpr int Q_LINHA = KT / 8;
    for (int idx = int(threadIdx.x); idx < M * Q_LINHA; idx += THREADS) {
        const int m = idx / Q_LINHA;
        const int q = idx - m * Q_LINHA;
        *reinterpret_cast<uint4*>(dst + m * PASSO + q * 8) =
            reinterpret_cast<const uint4*>(x + size_t(m) * K + k_ini)[q];
    }
}

/**
 * Corpo da projeção HC_down (324 × 10240 ou 320 × 10240) por WMMA 16×16×16 com Split-K S = 8 intra-bloco, comum ao
 * verify (densa_hc_baixo_wmma_s8_lote_m16) e ao draft (draft_hc_baixo_wmma_s8_m16).
 *
 * @tparam M linhas de ativação simultâneas (1..16)
 * @param W peso INT8 [N][10240]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [M][10240] (hc_norm)
 * @param N linhas de saída (324 com inject ou 320 no hc_final)
 * @param saida_inject destino FP32 [M][4] (nulo no hc_final)
 * @param saida_silu destino BF16 [M][320] (hc_silu)
 * @return void
 * @llmdoc Grid (ceil(N / 16)) × 256 (8 waves = S = 8 por bloco). A wave w cobre as colunas [64w, 64w + 64) de cada
 *   fatia KT = 512 (20 fatias): 64 B contíguos de peso por linha (metade 0 lê [0..31], metade 1 lê [32..63]) e os
 *   quatro fragmentos A de 16 BF16 da linha min(l16, M - 1), lidos direto da ativação no L2 (os 320 KiB de hc_norm são
 *   lidos por todos os blocos, como antes eram copiados para a LDS por todos eles). Sem LDS de ativação não há barreira
 *   por fatia: no gfx11 em modo WGP cada __syncthreads espera vmcnt(0), e a barreira por fatia deixava a latência de
 *   uma ida à memória exposta 20 vezes por wave. Aqui os pesos e fragmentos da fatia f + 1 saem antes dos quatro WMMA
 *   da fatia f (pré-carga de um passo em registradores). Os operandos e a ordem dos WMMA (k + 0, k + 32, k + 16, k + 48)
 *   são os mesmos do texto anterior com a LDS, assim como a redução acc0 + acc1 + ... + acc7 em ordem fixa pela LDS
 *   (bits iguais por construção; nunca S = 5 B6.3a). A única barreira é a da redução.
 */
template <int M>
__device__ __forceinline__ void corpo_hc_baixo_wmma_s8_m16(const int8_t* __restrict__ W,
                                                           const float* __restrict__ escala,
                                                           const uint16_t* __restrict__ x,
                                                           int N,
                                                           float* __restrict__ saida_inject,
                                                           uint16_t* __restrict__ saida_silu) {
    static_assert(M >= 1 && M <= 16, "corpo_hc_baixo_wmma_s8_m16: M in 1..16");
    constexpr int K = dimensoes_modelo::HC_LARGURA;  // 10240
    constexpr int KT = 512;                          // 8 waves × 64 colunas (1 linha de cache inteira por wave)
    constexpr int NFATIAS = K / KT;                  // 20
    static_assert(K % KT == 0, "HC_LARGURA multiple of 512");

    __shared__ float red[7 * 8 * 32];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = int(blockIdx.x) * 16;
    const int n_clamp = min(n0 + l16, N - 1);
    const int8_t* pl = W + size_t(n_clamp) * K + onda * 64 + 32 * metade;
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    f3_gdn::v4i32 m0 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 0);
    f3_gdn::v4i32 m1 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 1);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        const f3_gdn::v4i32 c0 = m0;
        const f3_gdn::v4i32 c1 = m1;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const int kf = (f + 1) * KT;
            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
            m0 = f3_gdn::carregar_peso<false>(p64 + 0);
            m1 = f3_gdn::carregar_peso<false>(p64 + 1);
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) red[((onda - 1) * 8 + i) * 32 + lane] = acc[i];
    }
    __syncthreads();

    if (onda == 0) {
        const int n = n0 + l16;
        if (n >= N) return;
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s = acc[i];
#pragma unroll
            for (int w = 0; w < 7; ++w) s += red[(w * 8 + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) {
                const float v = s * e;
                if (n < f3_qsahc::LOWRANK) {
                    const float u = v * (1.0f / f3_qsahc::HC);
                    saida_silu[m * f3_qsahc::LOWRANK + n] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                } else if (saida_inject) {
                    saida_inject[m * f3_qsahc::HC + (n - f3_qsahc::LOWRANK)] = v;
                }
            }
        }
    }
}

/**
 * Corpo da projeção HC_up + mistura dos 4 ramos (10240 × 320) por WMMA 16×16×16 com K = 320 inteiro na LDS, comum ao
 * verify (densa_hc_cima_wmma_lote_m16) e ao draft (draft_hc_cima_wmma_m16).
 *
 * @tparam M linhas de ativação simultâneas (1..16)
 * @tparam CAPTURAR_TAP quando true, grava também o tap DFlash2 no epílogo (média FP32 dos 4 ramos ou cópia de misturado)
 * @param W peso INT8 [10240][320] permutado d*4 + r
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [M][320] (hc_silu)
 * @param normado entrada BF16 [M][10240] (hc_norm)
 * @param misturado saída BF16 [M][2560] (hc_mix)
 * @param tap_res_hc resíduo pós-MoE FP32 [M][4][2560] da camada anterior (Flash-Next; nullptr no Qwen4)
 * @param tap_dst destino BF16 da fatia do tap em taps_brutos + tap_idx * OCULTO
 * @param tap_m_max número de linhas iniciais capturadas no tap
 * @return void
 * @llmdoc Grid (80) × 256 (8 waves × 16 linhas = 128 linhas/bloco = 32 dims d). Antes da cópia de hc_silu para a LDS e
 *   da barreira, cada lane já pede os 5 × 64 B de peso da sua linha, a escala e os oito normado do epílogo; antes, os
 *   pesos saíam um passo de 64 por vez depois da barreira (cinco idas à memória em série) e os normado só no epílogo.
 *   O laço dos cinco passos fica todo em registradores. Operandos, ordem dos WMMA, epílogo e redução trocar_xor 1, 2
 *   são os mesmos do texto anterior: bits iguais por construção.
 */
template <int M, bool CAPTURAR_TAP = false>
__device__ __forceinline__ void corpo_hc_cima_wmma_m16(const int8_t* __restrict__ W,
                                                       const float* __restrict__ escala,
                                                       const uint16_t* __restrict__ x,
                                                       const uint16_t* __restrict__ normado,
                                                       uint16_t* __restrict__ misturado,
                                                       const float* __restrict__ tap_res_hc = nullptr,
                                                       uint16_t* __restrict__ tap_dst = nullptr,
                                                       int tap_m_max = 0) {
    static_assert(M >= 1 && M <= 16, "corpo_hc_cima_wmma_m16: M in 1..16");
    constexpr int K = f3_qsahc::LOWRANK;  // 320
    constexpr int PASSO = K + 8;          // 328
    constexpr int BLOCOS64 = K / 64;      // 5
    static_assert(K % 64 == 0, "LOWRANK multiple of 64");

    __shared__ __attribute__((aligned(16))) uint16_t lds_x[M * PASSO];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = (int(blockIdx.x) * 8 + onda) * 16;
    const bool ativa = n0 < f3_qsahc::LINHAS_HC_CIMA;
    const int n = ativa ? n0 + l16 : 0;
    const int d = n >> 2;
    const int r = n & 3;
    const int8_t* pl = W + size_t(n) * K + 32 * metade;

    f3_gdn::v4i32 w0[BLOCOS64];
    f3_gdn::v4i32 w1[BLOCOS64];
    float esc = 0.0f;
    float nv[8];
    if (ativa) {
#pragma unroll
        for (int b = 0; b < BLOCOS64; ++b) {
            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + b * 64);
            w0[b] = f3_gdn::carregar_peso<false>(p64 + 0);
            w1[b] = f3_gdn::carregar_peso<false>(p64 + 1);
        }
        esc = escala[n];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = 2 * i + metade;
            nv[i] = (m < M) ? f3_qsahc::bf16_para_f32(
                                  normado[size_t(m) * f3_qsahc::LINHAS_HC_CIMA + r * f3_qsahc::HIDDEN + d])
                            : 0.0f;
        }
    }
    carregar_fatia_x_wmma_m16<M, K, 256>(x, K, 0, lds_x);
    __syncthreads();
    if (!ativa) return;

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int b = 0; b < BLOCOS64; ++b) {
        const int k0 = b * 64;
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(w0[b][i], w0[b][i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 0),
            f3_gdn::int8_para_bf16(metade ? o0 : w0[b]), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 32),
            f3_gdn::int8_para_bf16(metade ? w0[b] : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(w1[b][i], w1[b][i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 16),
            f3_gdn::int8_para_bf16(metade ? o1 : w1[b]), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            f3_gdn::ler_fragmento(lds_x + m_linha * PASSO + k0 + 48),
            f3_gdn::int8_para_bf16(metade ? w1[b] : o1), acc);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = 2 * i + metade;
        float termo = 0.0f;
        if (m < M) {
            const float val = acc[i] * esc;
            termo = nv[i] * (1.0f / (1.0f + expf(-val)));
        }
        termo += f3_qsahc::trocar_xor<1>(termo);
        termo += f3_qsahc::trocar_xor<2>(termo);
        if (r == 0 && m < M) {
            const uint16_t mix_bf16 = f3_qsahc::f32_para_bf16(termo * (1.0f / f3_qsahc::HC));
            misturado[size_t(m) * f3_qsahc::HIDDEN + d] = mix_bf16;
            if constexpr (CAPTURAR_TAP) {
                if (tap_dst != nullptr && m < tap_m_max) {
                    if (tap_res_hc != nullptr) {
                        const float* base = tap_res_hc + size_t(m) * size_t(f3_qsahc::HC * f3_qsahc::HIDDEN);
                        const float s_tap = base[d] + base[f3_qsahc::HIDDEN + d] +
                                            base[2 * f3_qsahc::HIDDEN + d] + base[3 * f3_qsahc::HIDDEN + d];
                        tap_dst[size_t(m) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] =
                            f3_qsahc::f32_para_bf16(s_tap * 0.25f);
                    } else {
                        tap_dst[size_t(m) * size_t(5 * f3_qsahc::HIDDEN) + size_t(d)] = mix_bf16;
                    }
                }
            }
        }
    }
}

/**
 * Projeção densa W8A16 por WMMA 16×16×16 BF16→FP32 sem LDS de ativação, com pré-carga de um passo K64 (V ∈ 1..4).
 *
 * @tparam V número de vagas do conjunto (1..4 -> M = 4, 8, 12 ou 16)
 * @tparam K largura da entrada (múltiplo de 64)
 * @tparam KT mantido na assinatura por compatibilidade dos chamadores (múltiplo de 64)
 * @tparam ONDAS_BLK waves por bloco (4 ou 8)
 * @tparam NTIL tiles de 16 linhas por wave (1 ou 2)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída
 * @param saida destino FP32 [4·V][N]
 * @return void
 * @llmdoc Grid (ceil(N / (16·ONDAS_BLK·NTIL))) × (32·ONDAS_BLK). Zero LDS e zero barreiras no laço K: lê x direto do
 *   L1/L2 (20–80 KiB) e antecipa pesos e fragmentos A do bloco K64 seguinte antes dos 4 WMMA do atual (δ = 0 contra a
 *   versão com LDS).
 */
template <int V, int K, int KT, int ONDAS_BLK, int NTIL>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w8a16_wmma_lote_m16(const int8_t* __restrict__ W,
                                                                            const float* __restrict__ escala,
                                                                            const uint16_t* __restrict__ x,
                                                                            int N,
                                                                            float* __restrict__ saida) {
    static_assert(K % KT == 0 && KT % 64 == 0, "KT must divide K and be a multiple of 64 (cache line)");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int NBLOCOS64 = K / 64;

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0_base = (int(blockIdx.x) * ONDAS_BLK + onda) * (16 * NTIL);

    if (n0_base >= N) return;

    f3_gdn::v8f32 acc[NTIL];
    const int8_t* pl[NTIL];
    bool ativa[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        acc[t] = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        const int n0 = n0_base + t * 16;
        ativa[t] = (n0 < N);
        // Metade 0 lê bytes [0..31], metade 1 lê [32..63]: 64 B contíguos (1 linha de cache L1/L2) por linha de peso.
        pl[t] = W + size_t(min(n0 + l16, N - 1)) * K + 32 * metade;
    }
    const uint16_t* pa = x + size_t(m_linha) * K;

    f3_gdn::v4i32 m0[NTIL], m1[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[t]);
        m0[t] = f3_gdn::carregar_peso<false>(p64 + 0);
        m1[t] = f3_gdn::carregar_peso<false>(p64 + 1);
    }
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

#pragma unroll 1
    for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
        f3_gdn::v4i32 c0[NTIL], c1[NTIL];
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            c0[t] = m0[t];
            c1[t] = m1[t];
        }
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (g64 + 1 < NBLOCOS64) {
            const int kf = (g64 + 1) * 64;
#pragma unroll
            for (int t = 0; t < NTIL; ++t) {
                const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[t] + kf);
                m0[t] = f3_gdn::carregar_peso<false>(p64 + 0);
                m1[t] = f3_gdn::carregar_peso<false>(p64 + 1);
            }
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            f3_gdn::v4i32 o0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                o0[i] = __builtin_amdgcn_permlanex16(c0[t][i], c0[t][i], 0x76543210u, 0xfedcba98u, false, false);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0[t]), acc[t]);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0[t] : o0), acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            f3_gdn::v4i32 o1;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                o1[i] = __builtin_amdgcn_permlanex16(c1[t][i], c1[t][i], 0x76543210u, 0xfedcba98u, false, false);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1[t]), acc[t]);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1[t] : o1), acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        if (!ativa[t]) continue;
        const int n = n0_base + t * 16 + l16;
        if (n >= N) continue;
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * N + n] = acc[t][i] * e;
        }
    }
}

/**
 * Projeção densa W8A16 WMMA 16×16×16 com Split-K S = 4 determinístico sem LDS de ativação e com pré-carga f + 1.
 *
 * @tparam V número de vagas do conjunto (1..4 -> M = 4, 8, 12 ou 16)
 * @tparam K largura da entrada (múltiplo de 256: 6144 em gdn_out, 4096 em qsa_out, 2560 em ple_val)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída (2560 -> 160 blocos = 4 blocos/CU exatos em 40 CUs)
 * @param saida destino FP32 [4·V][N]
 * @return void
 * @llmdoc Grid (ceil(N/16)) × 128 (4 waves = Split-K S = 4). Usa apenas 768–3.072 B de LDS para a redução final
 *   acc0+acc1+acc2+acc3 (uma única barreira no kernel), antecipando pesos e fragmentos A da fatia f + 1 (δ = 0).
 */
template <int V, int K>
__global__ void __launch_bounds__(128) densa_w8a16_wmma_splitk4_lote_m16(const int8_t* __restrict__ W,
                                                                         const float* __restrict__ escala,
                                                                         const uint16_t* __restrict__ x,
                                                                         int N,
                                                                         float* __restrict__ saida) {
    static_assert(K % 256 == 0, "K must be a multiple of 256 for Split-K S = 4 with 64 B/wave");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int KT = 256;
    constexpr int NFATIAS = K / KT;

    __shared__ float red[3 * M_PARES * 32];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = int(blockIdx.x) * 16;
    const int n_clamp = min(n0 + l16, N - 1);
    // Cada wave cobre 64 B contíguos da fatia KT = 256: metade 0 lê [0..31], metade 1 lê [32..63].
    const int8_t* pl = W + size_t(n_clamp) * K + onda * 64 + 32 * metade;
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    f3_gdn::v4i32 m0 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 0);
    f3_gdn::v4i32 m1 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 1);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        const f3_gdn::v4i32 c0 = m0;
        const f3_gdn::v4i32 c1 = m1;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const int kf = (f + 1) * KT;
            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
            m0 = f3_gdn::carregar_peso<false>(p64 + 0);
            m1 = f3_gdn::carregar_peso<false>(p64 + 1);
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) red[((onda - 1) * M_PARES + i) * 32 + lane] = acc[i];
    }
    __syncthreads();

    if (onda == 0) {
        const int n = n0 + l16;
        if (n >= N) return;
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            float s = acc[i];
            s += red[(0 * M_PARES + i) * 32 + lane];
            s += red[(1 * M_PARES + i) * 32 + lane];
            s += red[(2 * M_PARES + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * N + n] = s * e;
        }
    }
}

/**
 * Converte 2 palavras MXFP4 (16 nibbles E2M1 em ordem linear) em 1 fragmento WMMA BF16 escalado por 2^-14 (δ = 0).
 *
 * @param w0 primeiros 8 nibbles (elementos k = 0..7)
 * @param w1 segundos 8 nibbles (elementos k = 8..15)
 * @return f3_gdn::v16i16 fragmento de 16 BF16 pronto para __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
 * @llmdoc Usa tabela de 8 bytes em SGPR via v_perm_b32 (LUT_LO = 0xE3E2E000, LUT_HI = 0xE7E6E5E4, pois todo BF16
 *   E2M1·2^-14 tem 6 bits baixos nulos e cabe em 1 byte após >> 6) + v_lshl_or_b32 com sinais em bits 15/31 (zero
 *   v_cvt_f32_f16 e zero máscara opaca, bit a bit idêntico nas 2^32 palavras incluindo -0,0). O fator 2^14·2^(e8m0-127)
 *   é aplicado uma única vez por grupo K32 no acumulador FP32 do WMMA (f3moe::escala_grupo).
 */
__device__ __forceinline__ f3_gdn::v16i16 e2m1_16_para_bf16(uint32_t w0, uint32_t w1) {
    constexpr uint32_t LUT_LO = 0xE3E2E000u;
    constexpr uint32_t LUT_HI = 0xE7E6E5E4u;
    constexpr uint32_t SEL_M[4] = {0x0C040C00u, 0x0C050C01u, 0x0C060C02u, 0x0C070C03u};
    constexpr uint32_t SEL_S[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
    uint32_t d[8];
    auto conv = [&](uint32_t w, int base) {
        const uint32_t b_par = __builtin_amdgcn_perm(LUT_HI, LUT_LO, w & 0x07070707u);
        const uint32_t b_imp = __builtin_amdgcn_perm(LUT_HI, LUT_LO, (w >> 4) & 0x07070707u);
        const uint32_t s_par = (w << 4) & 0x80808080u;
        const uint32_t s_imp = w & 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t mag = __builtin_amdgcn_perm(b_imp, b_par, SEL_M[i]);
            const uint32_t sig = __builtin_amdgcn_perm(s_imp, s_par, SEL_S[i]);
            d[base + i] = (mag << 6) | sig;
        }
    };
    conv(w0, 0);
    conv(w1, 4);
    return __builtin_bit_cast(f3_gdn::v16i16, d);
}

/**
 * Projeção densa W4A16 (GDN/QSA MXFP4 ladrilhado N16×K32) por WMMA 16×16×16 sem LDS de ativação e com pré-carga K64,
 * com fusão opcional dos CTAs de cauda INT8 das portas b|a em V ∈ 1..4 (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4 -> M ∈ {4, 8, 12, 16})
 * @tparam K largura da entrada BF16 (múltiplo de KT)
 * @tparam KT mantido na assinatura por compatibilidade dos chamadores (múltiplo de 64)
 * @tparam ONDAS_BLK ondas por CTA (padrão 8 -> 256 threads; 4 em gdn_in -> 128 threads)
 * @tparam NTIL tiles de 16 linhas por wave (padrão 1; 2 em gdn_in)
 * @tparam TEM_CAUDA_AB quando true, os CTAs com blockIdx.x >= blocos_mxfp4 calculam as N_ab portas INT8 b|a
 * @param W peso U8_MXFP4_DENSA ladrilhado [N/16][K/32][16][16 B]
 * @param escala_e8m0 escala E8M0_DENSA ladrilhada [N/16][K/32][16 B]
 * @param x ativação BF16 [4·V][K]
 * @param N número de linhas de saída MXFP4 calculadas (múltiplo de 16)
 * @param saida destino FP32 [4·V][passo_saida > 0 ? passo_saida : N]
 * @param passo_saida passo entre linhas de saída em elementos FP32 (0 = usa N; acomoda portas a/b INT8 em [N, N+N_ab))
 * @param W_ab peso INT8 das portas GDN b|a [N_ab][K] (usado apenas quando TEM_CAUDA_AB = true)
 * @param escala_ab escala FP32 das portas GDN b|a [N_ab] (usado apenas quando TEM_CAUDA_AB = true)
 * @param N_ab quantidade de linhas INT8 da cauda b|a (0 quando ausente ou TEM_CAUDA_AB = false)
 * @return void
 * @llmdoc Zero LDS e zero barreiras. Com TEM_CAUDA_AB = true em V ∈ 1..4 funde os CTAs MXFP4 e os 16–24 CTAs INT8 b|a
 *   num único lançamento com 0 B/lane de spill, eliminando 47 lançamentos separados por passo de verify em Flash-Next
 *   (36 em Qwen4) e preservando 100% da ordem de FMA e soma_wave32 (δ = 0).
 */
template <int V, int K, int KT, int ONDAS_BLK = 8, int NTIL = 1, bool TEM_CAUDA_AB = false>
__global__ void __launch_bounds__(ONDAS_BLK * 32) densa_w4a16_wmma_lote_m16(const uint8_t* __restrict__ W,
                                                                            const uint8_t* __restrict__ escala_e8m0,
                                                                            const uint16_t* __restrict__ x,
                                                                            int N,
                                                                            float* __restrict__ saida,
                                                                            int passo_saida = 0,
                                                                            const int8_t* __restrict__ W_ab = nullptr,
                                                                            const float* __restrict__ escala_ab = nullptr,
                                                                            int N_ab = 0) {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "V must be in 1..4");
    static_assert(K % KT == 0 && KT % 64 == 0, "KT must divide K and be a multiple of 64");
    static_assert(!TEM_CAUDA_AB || (K % 512 == 0), "TEM_CAUDA_AB requires K multiple of 512");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int num_tiles = (N + 15) >> 4;
    const int ld_saida = (passo_saida > 0) ? passo_saida : N;

    if (N <= 0) return;
    if constexpr (TEM_CAUDA_AB) {
        const int blocos_mxfp4 = (num_tiles + (ONDAS_BLK * NTIL) - 1) / (ONDAS_BLK * NTIL);
        if (int(blockIdx.x) >= blocos_mxfp4) {
            if (N_ab <= 0 || W_ab == nullptr || escala_ab == nullptr) return;
            const int ln_ab = (int(blockIdx.x) - blocos_mxfp4) * ONDAS_BLK + onda;
            if (ln_ab >= N_ab) return;
            constexpr int FATIAS = K / 512;
            float acc_ab[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc_ab[m] = 0.0f;
            const f3_gdn::v4i32* ptr_w = reinterpret_cast<const f3_gdn::v4i32*>(W_ab + size_t(ln_ab) * K) + lane;
            f3_gdn::v4i32 w_prox = f3_gdn::carregar_peso<true>(ptr_w);
#pragma unroll 1
            for (int fi = 0; fi < FATIAS; ++fi) {
                const f3_gdn::v4i32 wv = w_prox;
                if (fi + 1 < FATIAS) w_prox = f3_gdn::carregar_peso<true>(ptr_w + (fi + 1) * 32);
                float wf[16];
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[j] = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                const int desl_x = fi * 64 + 2 * lane;
#pragma unroll 2
                for (int m = 0; m < M; ++m) {
                    const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * K) + desl_x;
                    const uint4 a = px[0];
                    const uint4 b = px[1];
                    float xf[16];
                    f3_qsahc::bf16x8_para_f32(a, xf);
                    f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc_ab[m] = __builtin_fmaf(wf[j], xf[j], acc_ab[m]);
                }
            }
            const float esc = escala_ab[ln_ab];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float s = f3_qsahc::soma_wave32(acc_ab[m]);
                if (lane == 0) saida[size_t(m) * size_t(ld_saida) + size_t(N + ln_ab)] = s * esc;
            }
            return;
        }
    }

    const int tile0_base = (int(blockIdx.x) * ONDAS_BLK + onda) * NTIL;
    if (tile0_base >= num_tiles) return;

    f3_gdn::v8f32 acc[NTIL];
    const uint8_t* pw[NTIL];
    const uint8_t* pe[NTIL];
    bool ativa[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        acc[t] = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        const int tile = tile0_base + t;
        ativa[t] = (tile < num_tiles);
        const size_t base_e = (size_t(min(tile, num_tiles - 1)) * GRUPOS_K + size_t(metade)) * 16u + size_t(l16);
        pw[t] = W + base_e * 16u;
        pe[t] = escala_e8m0 + base_e;
    }
    const uint16_t* pa = x + size_t(m_linha) * K;

    uint4 w_meu[NTIL];
    uint32_t e_meu[NTIL];
#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        w_meu[t] = f3moe::carregar_peso<true>(pw[t]);
        e_meu[t] = f3moe::carregar_escala<false>(pe[t]);
    }
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

#pragma unroll 1
    for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
        uint4 wc[NTIL];
        uint32_t ec[NTIL];
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            wc[t] = w_meu[t];
            ec[t] = e_meu[t];
        }
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (g64 + 1 < NBLOCOS64) {
            const size_t off_g = size_t(g64 + 1) * 32u;
#pragma unroll
            for (int t = 0; t < NTIL; ++t) {
                w_meu[t] = f3moe::carregar_peso<true>(pw[t] + off_g * 16u);
                e_meu[t] = f3moe::carregar_escala<false>(pe[t] + off_g);
            }
            const int kf = (g64 + 1) * 64;
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
#pragma unroll
        for (int t = 0; t < NTIL; ++t) {
            const uint4 w_outro = make_uint4(
                __builtin_amdgcn_permlanex16(wc[t].x, wc[t].x, 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(wc[t].y, wc[t].y, 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(wc[t].z, wc[t].z, 0x76543210u, 0xfedcba98u, false, false),
                __builtin_amdgcn_permlanex16(wc[t].w, wc[t].w, 0x76543210u, 0xfedcba98u, false, false));
            const uint32_t e_outro =
                __builtin_amdgcn_permlanex16(ec[t], ec[t], 0x76543210u, 0xfedcba98u, false, false);
            const uint4 w0 = metade ? w_outro : wc[t];
            const uint4 w1 = metade ? wc[t] : w_outro;
            const float esc0 = f3moe::escala_grupo(metade ? e_outro : ec[t]);
            const float esc1 = f3moe::escala_grupo(metade ? ec[t] : e_outro);

            f3_gdn::v8f32 ag0 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, e2m1_16_para_bf16(w0.x, w0.y), ag0);
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[t][i] = __builtin_fmaf(ag0[i], esc0, acc[t][i]);

            f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, e2m1_16_para_bf16(w1.x, w1.y), ag1);
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[t][i] = __builtin_fmaf(ag1[i], esc1, acc[t][i]);
        }
    }

#pragma unroll
    for (int t = 0; t < NTIL; ++t) {
        if (!ativa[t]) continue;
        const int n = (tile0_base + t) * 16 + l16;
        if (n >= N) continue;
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * ld_saida + n] = acc[t][i];
        }
    }
}

/**
 * Projeção densa W4A16 (GDN MXFP4 ladrilhado N16×K32) por WMMA Split-K S = 4 sem LDS de ativação e com pré-carga f + 1.
 *
 * @tparam V número de vagas do conjunto (1..4 -> M ∈ {4, 8, 12, 16})
 * @tparam K largura da entrada BF16 (múltiplo de 256: 4096 ou 6144 em gdn_out)
 * @param W peso U8_MXFP4_DENSA ladrilhado [N/16][K/32][16][16 B]
 * @param escala_e8m0 escala E8M0_DENSA ladrilhada [N/16][K/32][16 B]
 * @param x ativação BF16 [4·V][K]
 * @param N linhas de saída (múltiplo de 16: 2048 -> 128 blocos; 2560 -> 160 blocos = 4 blocos/CU)
 * @param saida destino FP32 [4·V][N]
 * @return void
 * @llmdoc Grid (N/16) × 128 (4 waves = Split-K S = 4). Usa apenas 768–3.072 B de LDS para a redução final
 *   onda 0+1+2+3 (uma única barreira no kernel), streaming não temporal nos pesos MXFP4 (carregar_peso<true>) e escalas
 *   cacheáveis (carregar_escala<false>, δ = 0).
 */
template <int V, int K>
__global__ void __launch_bounds__(128) densa_w4a16_wmma_splitk4_lote_m16(const uint8_t* __restrict__ W,
                                                                         const uint8_t* __restrict__ escala_e8m0,
                                                                         const uint16_t* __restrict__ x,
                                                                         int N,
                                                                         float* __restrict__ saida) {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "V must be in 1..4");
    static_assert(K % 256 == 0, "K must be a multiple of 256 for Split-K S = 4");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int KT = 256;
    constexpr int NFATIAS = K / KT;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    __shared__ float red[3 * M_PARES * 32];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int tile = int(blockIdx.x);
    const int num_tiles = N >> 4;
    const int tile_clamp = min(tile, num_tiles - 1);
    const size_t base_e = (size_t(tile_clamp) * GRUPOS_K + size_t(onda * 2 + metade)) * 16u + size_t(l16);
    const uint8_t* pw = W + base_e * 16u;
    const uint8_t* pe = escala_e8m0 + base_e;
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    uint4 w_meu = f3moe::carregar_peso<true>(pw);
    uint32_t e_meu = f3moe::carregar_escala<false>(pe);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        const uint4 wc = w_meu;
        const uint32_t ec = e_meu;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const size_t off_g = size_t((f + 1) * 8) * 16u;
            w_meu = f3moe::carregar_peso<true>(pw + off_g * 16u);
            e_meu = f3moe::carregar_escala<false>(pe + off_g);
            const int kf = (f + 1) * KT;
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }

        const uint4 w_outro = make_uint4(
            __builtin_amdgcn_permlanex16(wc.x, wc.x, 0x76543210u, 0xfedcba98u, false, false),
            __builtin_amdgcn_permlanex16(wc.y, wc.y, 0x76543210u, 0xfedcba98u, false, false),
            __builtin_amdgcn_permlanex16(wc.z, wc.z, 0x76543210u, 0xfedcba98u, false, false),
            __builtin_amdgcn_permlanex16(wc.w, wc.w, 0x76543210u, 0xfedcba98u, false, false));
        const uint32_t e_outro = __builtin_amdgcn_permlanex16(ec, ec, 0x76543210u, 0xfedcba98u, false, false);
        const uint4 w0 = metade ? w_outro : wc;
        const uint4 w1 = metade ? wc : w_outro;
        const float esc0 = f3moe::escala_grupo(metade ? e_outro : ec);
        const float esc1 = f3moe::escala_grupo(metade ? ec : e_outro);

        f3_gdn::v8f32 ag0 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, e2m1_16_para_bf16(w0.x, w0.y), ag0);
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

        f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, e2m1_16_para_bf16(w1.x, w1.y), ag1);
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) red[((onda - 1) * M_PARES + i) * 32 + lane] = acc[i];
    }
    __syncthreads();

    if (onda == 0) {
        const int n = tile * 16 + l16;
        if (n >= N) return;
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            float s = acc[i];
            s += red[(0 * M_PARES + i) * 32 + lane];
            s += red[(1 * M_PARES + i) * 32 + lane];
            s += red[(2 * M_PARES + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * N + n] = s;
        }
    }
}

/**
 * Projeção HC_down (324 × 10240 ou 320 × 10240) por WMMA 16×16×16 com Split-K S = 8 intra-bloco determinístico.
 *
 * @tparam V número de vagas do conjunto (2, 3 ou 4 -> M = 8, 12 ou 16)
 * @param W peso INT8 [N][10240]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [4·V][10240] (hc_norm)
 * @param N linhas de saída (324 com inject ou 320 no hc_final)
 * @param saida_inject destino FP32 [4·V][4] (nulo no hc_final)
 * @param saida_silu destino BF16 [4·V][320] (hc_silu)
 * @return void
 * @llmdoc Grid (ceil(N / 16)) × 256 (8 waves = S = 8 por bloco). Corpo em corpo_hc_baixo_wmma_s8_m16 (o mesmo do draft):
 *   sem LDS de ativação e sem barreira por fatia, com a fatia seguinte pedida antes dos WMMA da corrente.
 */
template <int V>
__global__ void __launch_bounds__(256) densa_hc_baixo_wmma_s8_lote_m16(const int8_t* __restrict__ W,
                                                                       const float* __restrict__ escala,
                                                                       const uint16_t* __restrict__ x,
                                                                       int N,
                                                                       float* __restrict__ saida_inject,
                                                                       uint16_t* __restrict__ saida_silu) {
    corpo_hc_baixo_wmma_s8_m16<TOKENS_POR_VAGA * V>(W, escala, x, N, saida_inject, saida_silu);
}

/**
 * Projeção HC_up + mistura dos 4 ramos (10240 × 320) por WMMA 16×16×16 com K = 320 inteiro na LDS (Frente C),
 * com captura opcional de tap DFlash2 no epílogo quando CAPTURAR_TAP = true.
 *
 * @tparam V número de vagas do conjunto (2, 3 ou 4 -> M = 8, 12 ou 16)
 * @tparam CAPTURAR_TAP quando true, grava também o tap DFlash2 no epílogo
 * @param W peso INT8 [10240][320] permutado d*4 + r
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [4·V][320] (hc_silu)
 * @param normado entrada BF16 [4·V][10240] (hc_norm)
 * @param misturado saída BF16 [4·V][2560] (hc_mix)
 * @param tap_res_hc resíduo pós-MoE FP32 [M][4][2560] da camada anterior (Flash-Next; nullptr no Qwen4)
 * @param tap_dst destino BF16 da fatia do tap em taps_brutos + tap_idx * OCULTO
 * @param tap_m_max número de linhas iniciais capturadas no tap
 * @return void
 * @llmdoc Grid (80) × 256 (8 waves × 16 linhas = 128 linhas/bloco = 32 dims d). Corpo em corpo_hc_cima_wmma_m16 (o mesmo
 *   do draft): pesos, escala e normado da thread pedidos antes da barreira da LDS.
 */
template <int V, bool CAPTURAR_TAP = false>
__global__ void __launch_bounds__(256) densa_hc_cima_wmma_lote_m16(const int8_t* __restrict__ W,
                                                                   const float* __restrict__ escala,
                                                                   const uint16_t* __restrict__ x,
                                                                   const uint16_t* __restrict__ normado,
                                                                   uint16_t* __restrict__ misturado,
                                                                   const float* __restrict__ tap_res_hc = nullptr,
                                                                   uint16_t* __restrict__ tap_dst = nullptr,
                                                                   int tap_m_max = 0) {
    corpo_hc_cima_wmma_m16<TOKENS_POR_VAGA * V, CAPTURAR_TAP>(W, escala, x, normado, misturado, tap_res_hc, tap_dst,
                                                              tap_m_max);
}

/**
 * Cabeça lm_head INT8 [248320][H] + argmax parcial por faixa usando WMMA 16×16×16 BF16→FP32 sem LDS de ativação,
 * sem barreiras no laço K e com pré-carga de pesos K64 (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4 -> M = 4, 8, 12 ou 16)
 * @tparam GRAVAR_LOGITS true grava logits F32 completos para diagnóstico A16
 * @param x ativação BF16 direta [4·V][H] (hc_mix final, sem conversão F16 prévia)
 * @param peso global.lm_head.peso INT8 [248320][H]
 * @param escala global.lm_head.escala FP32 [248320]
 * @param parcial_val saída de máximos FP32 [4·V][320]
 * @param parcial_idx saída de índices I64 [4·V][320]
 * @param logits_saida destino opcional de logits F32 quando GRAVAR_LOGITS == true
 * @return void
 * @llmdoc Grid (320) × 256 (8 waves × TV = 2 tiles = 256 linhas/rodada). Elimina as 30–40 recargas de x na LDS e as
 *   30–40 barreiras __syncthreads() por CTA lendo x (20–80 KiB) direto do L1/L2, antecipando os pesos do bloco K64
 *   seguinte e mantendo a exata ordem de acumulação sub = 0, 1, 2, 3 (k+0, k+16, k+32, k+48) e a partição K7c (δ = 0).
 */
template <int V, bool GRAVAR_LOGITS = false>
__global__ void __launch_bounds__(256) cabeca_faixa_wmma_lote_m16(const uint16_t* __restrict__ x,
                                                                  const uint8_t* __restrict__ peso,
                                                                  const float* __restrict__ escala,
                                                                  float* __restrict__ parcial_val,
                                                                  int64_t* __restrict__ parcial_idx,
                                                                  float* __restrict__ logits_saida = nullptr) {
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int K = dimensoes_modelo::OCULTO;  // 2560 ou 2048
    constexpr int NBLOCOS64 = K / 64;            // 40 ou 32
    constexpr int TV = 2;                        // 2 tiles de 16 linhas por wave (256 linhas/rodada no bloco)
    static_assert(K % 64 == 0, "OCULTO must be a multiple of 64");

    __shared__ int32_t lchv[8 * M];
    __shared__ uint32_t lids[8 * M];
    __shared__ float lval[8 * M];

    const uint32_t faixa = blockIdx.x;
    constexpr uint32_t FAIXAS_LARGAS = 10u;    // 64 ladrilhos = 4 rodadas de 16
    constexpr uint32_t LADRILHOS_LARGA = 64u;
    constexpr uint32_t LADRILHOS_ESTREITA = 48u;  // 3 rodadas de 16
    static_assert(FAIXAS_LARGAS * LADRILHOS_LARGA + (uint32_t(CABECA_FAIXAS_P4) - FAIXAS_LARGAS) * LADRILHOS_ESTREITA ==
                      uint32_t(dimensoes_modelo::VOCABULARIO) / 16u,
                  "the full ranges must cover the vocabulary tiles");
    static_assert(LADRILHOS_LARGA % (8u * TV) == 0 && LADRILHOS_ESTREITA % (8u * TV) == 0,
                  "every round of 8 waves x TV tiles is full");
    const int tile_ini = (faixa < FAIXAS_LARGAS)
                             ? int(faixa * LADRILHOS_LARGA)
                             : int(FAIXAS_LARGAS * LADRILHOS_LARGA + (faixa - FAIXAS_LARGAS) * LADRILHOS_ESTREITA);
    const int tile_fim = tile_ini + int((faixa < FAIXAS_LARGAS) ? LADRILHOS_LARGA : LADRILHOS_ESTREITA);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const uint16_t* pa = x + size_t(m_linha) * K;

    int32_t bc[M_PARES];
    uint32_t bi[M_PARES];
    float bv[M_PARES];
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        bc[i] = INT32_MIN;
        bi[i] = UINT32_MAX;
        bv[i] = -INFINITY;
    }

    const int8_t* W = reinterpret_cast<const int8_t*>(peso);

#pragma unroll 1
    for (int t_base = tile_ini; t_base < tile_fim; t_base += 8 * TV) {
        const int t0 = t_base + onda * TV;
        f3_gdn::v8f32 acc[TV];
        const int8_t* pl[TV];
        bool ativa[TV];
#pragma unroll
        for (int tv = 0; tv < TV; ++tv) {
            acc[tv] = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            const int tile = t0 + tv;
            ativa[tv] = (tile < tile_fim);
            const int n_clamp = min(tile * 16 + l16, int(dimensoes_modelo::VOCABULARIO) - 1);
            pl[tv] = W + size_t(n_clamp) * K + 32 * metade;
        }

        if (ativa[0]) {
            f3_gdn::v4i32 m0[TV], m1[TV];
#pragma unroll
            for (int tv = 0; tv < TV; ++tv) {
                const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[tv]);
                m0[tv] = f3_gdn::carregar_peso<false>(p64 + 0);
                m1[tv] = f3_gdn::carregar_peso<false>(p64 + 1);
            }

#pragma unroll 1
            for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
                f3_gdn::v4i32 c0[TV], c1[TV];
#pragma unroll
                for (int tv = 0; tv < TV; ++tv) {
                    c0[tv] = m0[tv];
                    c1[tv] = m1[tv];
                }
                if (g64 + 1 < NBLOCOS64) {
                    const int kf_prox = (g64 + 1) * 64;
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl[tv] + kf_prox);
                        m0[tv] = f3_gdn::carregar_peso<false>(p64 + 0);
                        m1[tv] = f3_gdn::carregar_peso<false>(p64 + 1);
                    }
                }
                const int kf = g64 * 64;
                auto perm_c = [](const f3_gdn::v4i32& v) {
                    f3_gdn::v4i32 o;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
                    return o;
                };
                {
                    const f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + kf + 0);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o0 = perm_c(c0[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a0, f3_gdn::int8_para_bf16(metade ? o0 : c0[tv]), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + kf + 16);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o1 = perm_c(c1[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a1, f3_gdn::int8_para_bf16(metade ? o1 : c1[tv]), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + kf + 32);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o0 = perm_c(c0[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a2, f3_gdn::int8_para_bf16(metade ? c0[tv] : o0), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + kf + 48);
#pragma unroll
                    for (int tv = 0; tv < TV; ++tv) {
                        const f3_gdn::v4i32 o1 = perm_c(c1[tv]);
                        acc[tv] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a3, f3_gdn::int8_para_bf16(metade ? c1[tv] : o1), acc[tv]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

#pragma unroll
        for (int tv = 0; tv < TV; ++tv) {
            if (!ativa[tv]) continue;
            const uint32_t col_vocab = uint32_t((t0 + tv) * 16 + l16);
            const float esc = escala[col_vocab];
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                const int m = 2 * i + metade;
                if (m < M) {
                    const float val = acc[tv][i] * esc;
                    if constexpr (GRAVAR_LOGITS) {
                        logits_saida[size_t(m) * dimensoes_modelo::VOCABULARIO + col_vocab] = val;
                    }
                    const int32_t kv = u6_chave(val);
                    if (u6_melhor(kv, col_vocab, bc[i], bi[i])) {
                        bc[i] = kv;
                        bi[i] = col_vocab;
                        bv[i] = val;
                    }
                }
            }
        }
    }

    // Reduz nos 16 lanes l16 mantendo metade fixa (cada metade cobre os tokens pares ou ímpares).
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        const int m = 2 * i + metade;
        if (m < M) {
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                const int32_t oc = __shfl_xor(bc[i], d, 32);
                const uint32_t oi = __shfl_xor(bi[i], d, 32);
                const float ov = __shfl_xor(bv[i], d, 32);
                if (u6_melhor(oc, oi, bc[i], bi[i])) {
                    bc[i] = oc;
                    bi[i] = oi;
                    bv[i] = ov;
                }
            }
            if (l16 == 0) {
                lchv[onda * M + m] = bc[i];
                lids[onda * M + m] = bi[i];
                lval[onda * M + m] = bv[i];
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < uint32_t(M)) {
        const uint32_t m = threadIdx.x;
        int32_t fc = INT32_MIN;
        uint32_t fi = UINT32_MAX;
        float fv = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            const int32_t k = lchv[w * M + int(m)];
            const uint32_t id = lids[w * M + int(m)];
            const float v = lval[w * M + int(m)];
            if (u6_melhor(k, id, fc, fi)) {
                fc = k;
                fi = id;
                fv = v;
            }
        }
        parcial_val[size_t(m) * CABECA_FAIXAS_P4 + faixa] = fv;
        parcial_idx[size_t(m) * CABECA_FAIXAS_P4 + faixa] = int64_t(fi);
    }
}

}  // namespace megakernel::lote_real_m16
