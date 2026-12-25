/**
 * Kernels dedicados de PLE/Engram (camada 1), recorrência GDN ReplaySSM e atenção QSA para o lote M = 4·V.
 *
 * Responsabilidades:
 * - executar o bloco PLE/Engram da camada 1 para as V vagas em δ = 0, gravando L01.ple.conv.entrada para o publicador
 *   e fundindo a convolução dilatada M = 4 com o resíduo BF16 RNE sem tocar em L01.ple.ple_conv_state;
 * - executar a recorrência GDN ReplaySSM (conv curta de q, k e v, regra delta do caminho curto T = 4 e porta) das V
 *   vagas em paralelo e num lançamento só, atualizando os anéis e registros de cada vaga in-place em δ = 0;
 * - executar a cadeia QSA multi-vaga (preparar, pontuar+selecionar fundido em LDS ou por janelas > 12288, atender com
 *   pré-carga em rajada de V e 4 tokens consecutivos da mesma vaga por CTA para reuso L2, e combinar em lote).
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Os cálculos seguem a mesma aritmética e a mesma ordem de acumulação da rota de prefill.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "aquecer_codigo.h"
#include "memoria_m16.h"
#include "../f3_gdn/gdn_w8a16.h"
#include "../f3_qsahc/qsahc_device.h"

namespace megakernel::lote_real_m16 {

/**
 * Prepara um item QSA de uma linha do decode em lote (verify, adaptativo B1 e draft).
 *
 * @param p parâmetros da preparação da vaga
 * @param item item entre 0 e 32
 * @param m linha de ativação da vaga
 * @return void
 * @llmdoc Chama preparar_item_QSA_representacao<false, true>, a preparação linear com os ângulos do RoPE
 *   calculados uma vez por onda (lane i faz cosf e sinf de float(posição)·frequencias[i], a mesma expressão do caminho
 *   por elemento, e ds_bpermute só move os bits), logo os mesmos bits. Exige as 32 lanes ativas com o mesmo (item, m): os três
 *   chamadores (qsa_preparar_lote_m16, qsa_preparar_adaptativo_b1 e draft_qsa_preparar_lote_m16) têm grade
 *   (33, M) × 32, uma onda por (item, m).
 */
__device__ __forceinline__ void preparar_item_QSA_lote(const f3_qsahc::ParamPreparar& p, int item, int m) {
    f3_qsahc::preparar_item_QSA_representacao<false, true>(p, item, m);
}

/** Constantes do regime A16 da PLE. */
inline constexpr float PLE_LOG2E = 0x1.715476p+0f;
inline constexpr uint32_t PLE_EPS_BITS = 0x358637bdu;  // 1e-6f

/**
 * Multiplicação FP32 isolada (sem contração FMA), idêntica a mul_f32_isolado do core.
 *
 * @param a primeiro operando
 * @param b segundo operando
 * @return float produto RN
 */
__device__ __forceinline__ float ple_mul(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}

/**
 * Soma FP32 isolada (sem contração FMA), idêntica a somar_f32_isolado do core.
 *
 * @param a primeiro operando
 * @param b segundo operando
 * @return float soma RN
 */
__device__ __forceinline__ float ple_soma(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}

/**
 * Divisão FP32 isolada (sem contração), idêntica a ple_a16_div do core.
 *
 * @param a dividendo
 * @param b divisor
 * @return float quociente RN
 */
__device__ __forceinline__ float ple_div(float a, float b) {
#pragma clang fp contract(off)
    return a / b;
}

/**
 * Arredondamento RNE FP32 → BF16 devolvido como float (mesmo contrato de ple_a16_rne).
 *
 * @param x valor FP32
 * @return float valor BF16 exato em FP32
 */
__device__ __forceinline__ float ple_rne_f32(float x) {
    return f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(x));
}

/**
 * Gather Engram das V vagas (TOKENS_POR_VAGA tokens × ENGRAM_CABECAS cabeças × ENGRAM_LARGURA elementos por vaga) →
 * BF16 [TOKENS_POR_VAGA·V][OCULTO].
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (engram_slots, nivel_quente, escala_engram)
 * @param emb destino BF16 [TOKENS_POR_VAGA·V][OCULTO]
 * @return void
 * @llmdoc Grid (TOKENS_POR_VAGA·V) × 256. Mesma desquantização de executar_ple_gather_engram (FP8 × escala → RNE BF16). O passo
 *   dos slots (16 por token), o passo do destino e o laço (OCULTO) só estão certos porque ENGRAM_CABECAS == 16 e
 *   PLE_DIM == OCULTO nos modelos suportados; os static_assert do começo prendem as duas igualdades na compilação.
 */
template <int V>
__global__ void __launch_bounds__(256) ple_reunir_lote_m16(BancoVagasVerifyM16<V> banco,
                                                           uint16_t* __restrict__ emb) {
    static_assert(dimensoes_modelo::ENGRAM_CABECAS == 16,
                  "ENGRAM_CABECAS != 16: the per-token slot step (t * 16u) of ple_reunir_lote_m16 must become "
                  "ENGRAM_CABECAS");
    static_assert(dimensoes_modelo::PLE_DIM == dimensoes_modelo::OCULTO,
                  "PLE_DIM != OCULTO: the destination step (row * OCULTO) and the loop (i < OCULTO) of "
                  "ple_reunir_lote_m16 must move to PLE_DIM, and so must the ple_emb reservation (M * H in memoria_m16.h)");
    const uint32_t linha = blockIdx.x;
    const uint32_t v = linha / uint32_t(TOKENS_POR_VAGA);
    const uint32_t t = linha % uint32_t(TOKENS_POR_VAGA);
    const int32_t* slots = banco.vagas[v].engram_slots + t * 16u;
    const uint8_t* quente = banco.nivel_quente;
    const float esc = banco.escala_engram;
    uint16_t* dst = emb + uint64_t(linha) * dimensoes_modelo::OCULTO;
    constexpr uint32_t ENGRAM_LARG = uint32_t(dimensoes_modelo::ENGRAM_LARGURA);
    for (uint32_t i = threadIdx.x; i < uint32_t(dimensoes_modelo::OCULTO); i += 256u) {
        const uint64_t slot = uint64_t(slots[i / ENGRAM_LARG]);
        const float val = ple_mul(f3_qsahc::fp8_e4m3fn_para_f32(quente[slot * ENGRAM_LARG + (i % ENGRAM_LARG)]), esc);
        dst[i] = f3_qsahc::f32_para_bf16(val);
    }
}

/**
 * Norma PLE a16 (norm_key ou norm_query) para todos os ramos HC das V vagas (δ = 0).
 *
 * @param x entrada F32 [M][4][2560]
 * @param peso peso BF16 [4][2560]
 * @param y saída F32 [M][4][2560]
 * @return void
 * @llmdoc Grid (4·4·V) × 128. Reproduz exatamente executar_norma_ple_a16: 5 float4 por thread em 4j + 512i + e,
 *   __shfl_down 16..1, total = (s0 + s1) + (s2 + s3), média/inversa sem FMA.
 */
static __global__ void __launch_bounds__(128) ple_normar_lote_m16(const float* __restrict__ x,
                                                           const uint16_t* __restrict__ peso,
                                                           float* __restrict__ y) {
    __shared__ float parciais[4];
    const uint32_t j = threadIdx.x;
    const uint32_t grupo = blockIdx.x;
    const uint32_t ramo = grupo & 3u;
    const float4* x4 = reinterpret_cast<const float4*>(x + uint64_t(grupo) * dimensoes_modelo::OCULTO);
    const uint2* w2 = reinterpret_cast<const uint2*>(peso + uint64_t(ramo) * dimensoes_modelo::OCULTO);
    float4* y4 = reinterpret_cast<float4*>(y + uint64_t(grupo) * dimensoes_modelo::OCULTO);
    constexpr uint32_t PLE_POR = uint32_t(dimensoes_modelo::OCULTO / 512);
    float4 xv[PLE_POR];
#pragma unroll
    for (uint32_t i = 0; i < PLE_POR; ++i) xv[i] = x4[j + 128u * i];
    float soma = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < PLE_POR; ++i) {
        soma = ple_soma(soma, ple_mul(xv[i].x, xv[i].x));
        soma = ple_soma(soma, ple_mul(xv[i].y, xv[i].y));
        soma = ple_soma(soma, ple_mul(xv[i].z, xv[i].z));
        soma = ple_soma(soma, ple_mul(xv[i].w, xv[i].w));
    }
    for (uint32_t d = 16u; d > 0u; d >>= 1) soma = ple_soma(soma, __shfl_down(soma, int(d), 32));
    if ((j & 31u) == 0u) parciais[j >> 5] = soma;
    __syncthreads();
    const float total = ple_soma(ple_soma(parciais[0], parciais[1]), ple_soma(parciais[2], parciais[3]));
    const float media = ple_div(total, float(dimensoes_modelo::OCULTO));
    const float inv = ple_div(1.0f, sqrtf(ple_soma(media, __uint_as_float(PLE_EPS_BITS))));
    auto y1 = [&](float xi, uint32_t wi) {
        return ple_mul(ple_mul(xi, inv), ple_soma(1.0f, f3_qsahc::bf16_para_f32(wi)));
    };
#pragma unroll
    for (uint32_t i = 0; i < PLE_POR; ++i) {
        const uint2 wv = w2[j + 128u * i];
        y4[j + 128u * i] = make_float4(y1(xv[i].x, wv.x & 0xffffu), y1(xv[i].y, wv.x >> 16),
                                       y1(xv[i].z, wv.y & 0xffffu), y1(xv[i].w, wv.y >> 16));
    }
}

/**
 * Norma norm_conv da PLE gravando diretamente no buffer L01.ple.conv.entrada de cada vaga (para o publicador).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (ple_conv_entrada F32 [4][10240])
 * @param x entrada ple_gated F32 [4·V][10240]
 * @param peso peso L01.ple.norm_conv BF16 [4][2560]
 * @return void
 * @llmdoc Grid (4·4·V) × 128. Mesma conta exata de ple_normar_lote_m16, roteando cada linha para a vaga dona.
 */
template <int V>
__global__ void __launch_bounds__(128) ple_normar_conv_vagas_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                      const float* __restrict__ x,
                                                                      const uint16_t* __restrict__ peso) {
    __shared__ float parciais[4];
    const uint32_t j = threadIdx.x;
    const uint32_t grupo = blockIdx.x;
    const uint32_t linha = grupo >> 2;
    const uint32_t ramo = grupo & 3u;
    const uint32_t v = linha / uint32_t(TOKENS_POR_VAGA);
    const uint32_t t = linha % uint32_t(TOKENS_POR_VAGA);
    const float4* x4 = reinterpret_cast<const float4*>(x + uint64_t(grupo) * dimensoes_modelo::OCULTO);
    const uint2* w2 = reinterpret_cast<const uint2*>(peso + uint64_t(ramo) * dimensoes_modelo::OCULTO);
    float4* y4 = reinterpret_cast<float4*>(banco.vagas[v].ple_conv_entrada +
                                           (uint64_t(t) * 4u + ramo) * dimensoes_modelo::OCULTO);
    constexpr uint32_t PLE_POR = uint32_t(dimensoes_modelo::OCULTO / 512);
    float4 xv[PLE_POR];
#pragma unroll
    for (uint32_t i = 0; i < PLE_POR; ++i) xv[i] = x4[j + 128u * i];
    float soma = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < PLE_POR; ++i) {
        soma = ple_soma(soma, ple_mul(xv[i].x, xv[i].x));
        soma = ple_soma(soma, ple_mul(xv[i].y, xv[i].y));
        soma = ple_soma(soma, ple_mul(xv[i].z, xv[i].z));
        soma = ple_soma(soma, ple_mul(xv[i].w, xv[i].w));
    }
    for (uint32_t d = 16u; d > 0u; d >>= 1) soma = ple_soma(soma, __shfl_down(soma, int(d), 32));
    if ((j & 31u) == 0u) parciais[j >> 5] = soma;
    __syncthreads();
    const float total = ple_soma(ple_soma(parciais[0], parciais[1]), ple_soma(parciais[2], parciais[3]));
    const float media = ple_div(total, float(dimensoes_modelo::OCULTO));
    const float inv = ple_div(1.0f, sqrtf(ple_soma(media, __uint_as_float(PLE_EPS_BITS))));
    auto y1 = [&](float xi, uint32_t wi) {
        return ple_mul(ple_mul(xi, inv), ple_soma(1.0f, f3_qsahc::bf16_para_f32(wi)));
    };
#pragma unroll
    for (uint32_t i = 0; i < PLE_POR; ++i) {
        const uint2 wv = w2[j + 128u * i];
        y4[j + 128u * i] = make_float4(y1(xv[i].x, wv.x & 0xffffu), y1(xv[i].y, wv.x >> 16),
                                       y1(xv[i].z, wv.y & 0xffffu), y1(xv[i].w, wv.y >> 16));
    }
}

/**
 * Gate PLE a16 para todos os grupos (token, ramo) das V vagas (δ = 0).
 *
 * @param chave ple_key_norm F32 [4·V][4][2560]
 * @param consulta ple_query_norm F32 [4·V][4][2560]
 * @param valor ple_val F32 [4·V][2560]
 * @param saida ple_gated F32 [4·V][4][2560]
 * @return void
 * @llmdoc Grid (4·V) × 128 (4 waves = 4 ramos do token blockIdx.x). Mesma ordem exata de executar_ple_gate_a16.
 */
static __global__ void __launch_bounds__(128) ple_porta_lote_m16(const float* __restrict__ chave,
                                                          const float* __restrict__ consulta,
                                                          const float* __restrict__ valor,
                                                          float* __restrict__ saida) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t ramo = threadIdx.x >> 5;
    const uint32_t linha = blockIdx.x;
    const uint64_t g = uint64_t(linha) * 4u + ramo;
    const float4* k4 = reinterpret_cast<const float4*>(chave + g * dimensoes_modelo::OCULTO) + lane;
    const float4* q4 = reinterpret_cast<const float4*>(consulta + g * dimensoes_modelo::OCULTO) + lane;
    constexpr uint32_t VETORES = uint32_t(dimensoes_modelo::OCULTO / 128);
    constexpr uint32_t LOTE = (VETORES % 5u == 0u) ? 5u : 4u;
    float soma = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = 0; i0 < VETORES; i0 += LOTE) {
        float4 xk[LOTE], xq[LOTE];
#pragma unroll
        for (uint32_t u = 0; u < LOTE; ++u) {
            xk[u] = k4[32u * (i0 + u)];
            xq[u] = q4[32u * (i0 + u)];
        }
#pragma unroll
        for (uint32_t u = 0; u < LOTE; ++u) {
            soma = ple_soma(soma, ple_mul(xk[u].x, xq[u].x));
            soma = ple_soma(soma, ple_mul(xk[u].y, xq[u].y));
            soma = ple_soma(soma, ple_mul(xk[u].z, xq[u].z));
            soma = ple_soma(soma, ple_mul(xk[u].w, xq[u].w));
        }
    }
    for (uint32_t d = 16u; d > 0u; d >>= 1) soma = ple_soma(soma, __shfl_down(soma, int(d), 32));
    const float score = ple_div(__shfl(soma, 0, 32), sqrtf(float(dimensoes_modelo::OCULTO)));
    const float sinal = (score > 0.0f) ? 1.0f : (score < 0.0f) ? -1.0f : 0.0f;
    const float arg = ple_mul(sinal, sqrtf(fmaxf(fabsf(score), 1e-6f)));
    const float gate = ple_div(1.0f, ple_soma(1.0f, exp2f(ple_mul(-arg, PLE_LOG2E))));
    const float4* v4 = reinterpret_cast<const float4*>(valor + uint64_t(linha) * dimensoes_modelo::OCULTO) + lane;
    float4* o4 = reinterpret_cast<float4*>(saida + g * dimensoes_modelo::OCULTO) + lane;
#pragma unroll 1
    for (uint32_t i0 = 0; i0 < VETORES; i0 += LOTE) {
        float4 xv[LOTE];
#pragma unroll
        for (uint32_t u = 0; u < LOTE; ++u) xv[u] = v4[32u * (i0 + u)];
#pragma unroll
        for (uint32_t u = 0; u < LOTE; ++u)
            o4[32u * (i0 + u)] = make_float4(ple_mul(gate, xv[u].x), ple_mul(gate, xv[u].y),
                                             ple_mul(gate, xv[u].z), ple_mul(gate, xv[u].w));
    }
}

/**
 * Funde a convolução dilatada M = 4 da PLE (somente leitura no histórico) com o PLE_RESIDUAL a16 (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (ple_conv_estado BF16 [10240][9] e ple_conv_entrada F32 [4][10240])
 * @param peso_conv L01.ple.conv1d BF16 [10240][4]
 * @param residuo_ent resíduo HC antes da PLE F32 [4·V][10240]
 * @param ple_gated saída do gate PLE F32 [4·V][10240]
 * @param residuo_sai resíduo HC após a PLE F32 [4·V][10240]
 * @return void
 * @llmdoc Grid (40, V) × 256 (10240 canais por vaga). Mesma aritmética de conv_ple_a16_canal<4> + executar_ple_residual_a16.
 *   O histórico BF16 da vaga não é alterado aqui (a publicação do prefixo aceito é feita pelo publicador).
 */
template <int V>
__global__ void __launch_bounds__(256) ple_conv_residual_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                  const uint16_t* __restrict__ peso_conv,
                                                                  const float* __restrict__ residuo_ent,
                                                                  const float* __restrict__ ple_gated,
                                                                  float* __restrict__ residuo_sai) {
    constexpr uint32_t CANAIS = uint32_t(dimensoes_modelo::HC_LARGURA);
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= CANAIS) return;
    const uint32_t v = blockIdx.y;
    const uint16_t* hi = banco.vagas[v].ple_conv_estado + uint64_t(ch) * PLE_JANELA_HIST;
    const float* x = banco.vagas[v].ple_conv_entrada + ch;
    const uint2 w = reinterpret_cast<const uint2*>(peso_conv)[ch];
    const float w0 = f3_qsahc::bf16_para_f32(w.x & 0xffffu);
    const float w1 = f3_qsahc::bf16_para_f32(w.x >> 16);
    const float w2 = f3_qsahc::bf16_para_f32(w.y & 0xffffu);
    const float w3 = f3_qsahc::bf16_para_f32(w.y >> 16);

    uint32_t e[PLE_JANELA_HIST + TOKENS_POR_VAGA];
    float xv[TOKENS_POR_VAGA];
#pragma unroll
    for (int k = 0; k < PLE_JANELA_HIST; ++k) e[k] = hi[k];
#pragma unroll
    for (int j = 0; j < TOKENS_POR_VAGA; ++j) {
        xv[j] = x[uint64_t(j) * CANAIS];
        e[PLE_JANELA_HIST + j] = uint32_t(f3_qsahc::f32_para_bf16(xv[j]));
    }
#pragma unroll
    for (int j = 0; j < TOKENS_POR_VAGA; ++j) {
        float soma = 0.0f;
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(e[j]), w0));
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(e[j + 3]), w1));
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(e[j + 6]), w2));
        soma = ple_soma(soma, ple_mul(xv[j], w3));
        const float cy = ple_div(soma, ple_soma(1.0f, exp2f(ple_mul(-soma, PLE_LOG2E))));
        const uint64_t pos = uint64_t(v * uint32_t(TOKENS_POR_VAGA) + uint32_t(j)) * CANAIS + ch;
        residuo_sai[pos] = ple_rne_f32(ple_soma(residuo_ent[pos], ple_soma(ple_gated[pos], cy)));
    }
}

// ===== Recorrência GDN ReplaySSM multi-vaga (T = 4, δ = 0) =====

/** Quadrado FP32 sem contração FMA (idêntico a gdn_rec_quadrado). */
__device__ __forceinline__ float gdn_quadrado_m16(float x) {
#pragma clang fp contract(off)
    return x * x;
}

/**
 * Conv curta de um canal GDN num token, com os dois fatores do resultado separados.
 *
 * @param hist três entradas anteriores; a função desloca a fila
 * @param wc pesos do canal
 * @param novo entrada do token
 * @param soma saída: soma ponderada
 * @param porta saída: sigmoide da soma
 * @return void
 * @llmdoc A conta do erro da regra delta usa soma · porta numa FMA, sem arredondar o produto antes. Quem guarda a conv de v
 *   para depois precisa dos dois fatores.
 */
__device__ __forceinline__ void gdn_conv_fatores_m16(float (&hist)[3], const float (&wc)[4], float novo, float& soma,
                                                     float& porta) {
    float s = hist[0] * wc[0];
    s = __builtin_fmaf(hist[1], wc[1], s);
    s = __builtin_fmaf(hist[2], wc[2], s);
    s = __builtin_fmaf(novo, wc[3], s);
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2] = novo;
    soma = s;
    porta = f3_gdn::sigmoide(s);
}

/**
 * Conv curta de um canal GDN num token, com a SiLU (idêntico a gdn_rec_conv).
 *
 * @param hist três entradas anteriores; a função desloca a fila
 * @param wc pesos do canal
 * @param novo entrada do token
 * @return float soma · sigmoide(soma)
 */
__device__ __forceinline__ float gdn_conv_m16(float (&hist)[3], const float (&wc)[4], float novo) {
    float soma, porta;
    gdn_conv_fatores_m16(hist, wc, novo, soma, porta);
    return soma * porta;
}

/** Posição (ini + r) mod cap sem divisão (ini, r < cap). */
__device__ __forceinline__ int gdn_pos_m16(int ini, int r, int cap) {
    const int s = ini + r;
    return (s >= cap) ? (s - cap) : s;
}

/** Grupos de 32 colunas V por cabeça V. */
inline constexpr int GDN_GRUPOS_POR_CABECA = 4;

/** Registros que o passo de quatro tokens pode achar no anel: w + TOKENS_POR_VAGA <= CAP = 16. */
inline constexpr int GDN_REGISTROS_T4 = 12;

/** Dezesseis FP32 lidos por carga escalar. */
typedef float dezesseis_f32_m16 __attribute__((ext_vector_type(16)));

/**
 * Endereço de uma lane a partir de uma base igual em toda a onda.
 *
 * @tparam E tipo do elemento
 * @param base endereço uniforme
 * @param desl deslocamento da lane, em elementos
 * @return E* endereço da lane
 * @llmdoc O deslocamento sem sinal de 32 bits deixa o compilador usar a base em registrador escalar, sem soma de 64 bits
 *   por lane: menos código antes dos pedidos à memória.
 */
template <class E>
__device__ __forceinline__ E* gdn_na_lane_m16(E* base, uint32_t desl) {
    return base + size_t(desl);
}

/**
 * Impede o compilador de passar pedidos à memória de um lado para o outro deste ponto.
 *
 * @return void
 * @llmdoc As cargas voltam na ordem em que saem: um pedido pequeno posto atrás do estado inteiro esperaria por ele.
 */
__device__ __forceinline__ void gdn_fixar_ordem_m16() {
    asm volatile("" ::: "memory");
}

/**
 * Valor FP32 de uma lane, em registrador escalar.
 *
 * @param x valor por lane
 * @param lane lane lida, igual em toda a onda
 * @return float o valor daquela lane
 */
__device__ __forceinline__ float gdn_da_lane_m16(float x, int lane) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), lane));
}

/**
 * Pede por carga escalar os 32 valores de k de um registro do anel que cabem a uma onda.
 *
 * @param base endereço dos valores, igual nas 32 lanes
 * @param k destino em registradores escalares
 * @return void
 * @llmdoc O endereço passa por um `asm` opaco para o compilador não içar todas as leituras para fora do laço de registros.
 */
__device__ __forceinline__ void gdn_pedir_registro_k_m16(const float* base, dezesseis_f32_m16 (&k)[2]) {
    asm volatile("" : "+s"(base));
    const auto* p = (const __attribute__((address_space(4))) dezesseis_f32_m16*)(uintptr_t)base;
    k[0] = p[0];
    k[1] = p[1];
}

/**
 * Refaz no estado da onda as atualizações dos registros do anel.
 *
 * @tparam REGISTROS tamanho da fila de erros
 * @param S estado da onda, uma linha de k por registrador
 * @param kreg registros de k da cabeça K F32 [CAP][128]
 * @param dreg decaimentos das 32 colunas F32 [CAP], endereço igual nas 32 lanes
 * @param erro erro de cada registro na coluna da lane; cada volta desloca a fila
 * @param ini início dos registros
 * @param w registros válidos (0..REGISTROS)
 * @param cap capacidade do anel
 * @param parte bloco de 32 linhas de k da onda
 * @return void
 * @llmdoc Os 32 valores de k são os mesmos nas 32 lanes: vêm em escalares, um registro adiantado, sem LDS nem barreira.
 */
template <int REGISTROS>
__device__ __forceinline__ void gdn_refazer_registros_m16(float (&S)[32], const float* kreg, const float* dreg,
                                                          float (&erro)[REGISTROS], int ini, int w, int cap, int parte) {
    if (w <= 0) return;
    const float* kb = kreg + __builtin_amdgcn_readfirstlane(parte) * 32;
    dezesseis_f32_m16 prox[2];
    gdn_pedir_registro_k_m16(kb + ini * 128, prox);
#pragma unroll 1
    for (int r = 0; r < w; ++r) {
        const dezesseis_f32_m16 k0 = prox[0], k1 = prox[1];
        const float decai = *(const __attribute__((address_space(4))) float*)(uintptr_t)(dreg + gdn_pos_m16(ini, r, cap));
        gdn_pedir_registro_k_m16(kb + gdn_pos_m16(ini, r + 1 < w ? r + 1 : 0, cap) * 128, prox);
        const float e = erro[0];
#pragma unroll
        for (int i = 0; i + 1 < REGISTROS; ++i) erro[i] = erro[i + 1];
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] = __builtin_fmaf(i < 16 ? k0[i & 15] : k1[i & 15], e, S[i] * decai);
    }
}

/**
 * Rascunho LDS de 32 colunas V na recorrência GDN de quatro tokens.
 *
 * @llmdoc parcial_kv alterna entre duas cópias: a do token u só é regravada em u + 2, depois da barreira de u + 1, a que
 *   toda onda chega já tendo lido a do token u.
 */
struct GdnColunasLDSM16 {
    float parcial_kv[2][4][32];
    float parcial_o[TOKENS_POR_VAGA][4][32];
    float v_soma[TOKENS_POR_VAGA][32];
    float v_porta[TOKENS_POR_VAGA][32];
};

/** Rascunho LDS da recorrência GDN de quatro tokens: q e k da cabeça e os quatro grupos de 32 colunas V. */
struct alignas(16) GdnCabecaLDSM16 {
    float q_tok[TOKENS_POR_VAGA][128];
    float k_tok[TOKENS_POR_VAGA][128];
    float red_tok[TOKENS_POR_VAGA][8];
    float soma_o[TOKENS_POR_VAGA][GDN_GRUPOS_POR_CABECA];
    GdnColunasLDSM16 col[GDN_GRUPOS_POR_CABECA];
};
static_assert(sizeof(GdnCabecaLDSM16) == 20672u, "GdnCabecaLDSM16 must occupy 20,672 B aligned to 16 B");

/**
 * Recorrência GDN multi-vaga (T = 4, caminho curto ReplaySSM) num lançamento: conv curta de q, k e v, regra delta e porta
 * de uma cabeça V por bloco (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas
 * @param camada_gdn índice compacto da camada GDN
 * @param proj saída in_proj F32 [4·V][GDN_LINHAS_ENTRADA]
 * @param peso_conv L<LL>.gdn.conv_w F32 [GDN_CANAIS_CONV][4]
 * @param a_log_peso L<LL>.gdn.a_log F32 [GDN_CABECAS_V]
 * @param dt_bias_peso L<LL>.gdn.dt_bias F32 [GDN_CABECAS_V]
 * @param normw_peso L<LL>.gdn.norma F32 [128]
 * @param saida destino BF16 [4·V][GDN_DIM_V]
 * @return void
 * @llmdoc Grid (GDN_CABECAS_V, V) × 512: um grupo de 16 ondas por cabeça V. A onda (g, parte) cuida das colunas
 *   32g..32g+31 e das linhas de k 32·parte..32·parte+31. As ondas de g = 0 calculam q e as de g = 1 calculam k, para as 16.
 *   A conv de v e a soma final da saída se dividem por parte, um token cada, e os escalares de cada token (normas,
 *   decaimento e beta) saem de uma conta só, um token por lane: a volta de cada token fica com o estado e uma barreira.
 *   Todos os pedidos à memória saem antes da primeira espera, os pequenos na frente do estado, e o preparo corre enquanto
 *   ele chega. O estado é lido e gravado sem ocupar a L2, e o código entra nela no início (CodigoAquecido). Só a primeira cabeça V de cada cabeça K grava o anel de q e k e
 *   os registros de k. Não há corrida com as outras: no anel elas leem p..p+2 e a escrita vai em p+3..p+6 (módulo 8), e nos
 *   registros usam as posições ini..ini+w−1 e a escrita vai em ini+w..ini+w+3 (módulo CAP, com w + 4 <= CAP).
 */
template <int V>
__global__ void __launch_bounds__(512) gdn_recorrencia_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                int camada_gdn,
                                                                const float* __restrict__ proj,
                                                                const float* __restrict__ peso_conv,
                                                                const float* __restrict__ a_log_peso,
                                                                const float* __restrict__ dt_bias_peso,
                                                                const float* __restrict__ normw_peso,
                                                                uint16_t* __restrict__ saida) {
    using namespace ::f3_gdn;
    constexpr int T = TOKENS_POR_VAGA;
    __shared__ GdnCabecaLDSM16 lds;
    const CodigoAquecido<3> codigo;
    const int h = int(blockIdx.x);
    const int v = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int l = tid & 31;
    const int parte = (tid >> 5) & 3;
    const int g = tid >> 7;
    const int canal_k = tid & 127;
    const int j = 32 * g + l;
    GdnColunasLDSM16& col = lds.col[g];
    const int cap = banco.cap_gdn;
    const auto& vaga = banco.vagas[v];
    const int32_t* cv = vaga.gdn_controle[camada_gdn];
    const int ini = cv[0], w = cv[1], modo = cv[2], p = cv[3];

    const int kh = h / dimensoes_modelo::GDN_V_POR_QK;
    const float* pv = proj + size_t(v * T) * GDN_LINHAS_ENTRADA;
    float* kreg = vaga.gdn_kreg[camada_gdn] + size_t(kh) * cap * 128;
    float* ckpt = vaga.gdn_ckpt[camada_gdn] + size_t(h) * GDN_GRUPOS_POR_CABECA * 128 * 32;
    const uint32_t ckpt_lane = uint32_t(tid >> 5) * 1024u + uint32_t(l);
    float* ereg = vaga.gdn_erro[camada_gdn] + size_t(h) * GDN_GRUPOS_POR_CABECA * cap * 32;
    const uint32_t ereg_lane = uint32_t(g * cap * 32 + l);
    float* dreg = vaga.gdn_decai[camada_gdn] +
                  (size_t(h) * GDN_GRUPOS_POR_CABECA + __builtin_amdgcn_readfirstlane(g)) * cap;

    // Pedidos pequenos: q ou k da cabeça K (g < 2), v das colunas, portas e erros dos registros.
    const int canal_qk = kh * DIM;
    float* anel = vaga.gdn_anel[camada_gdn];
    float hist_qk[3], ent_qk[T];
    float4 w4_qk;
    gdn_fixar_ordem_m16();
    if (g < 2) {
        const uint32_t x = uint32_t(g * DK + canal_k);
        w4_qk = *gdn_na_lane_m16(reinterpret_cast<const float4*>(peso_conv) + canal_qk, x);
#pragma unroll
        for (int u = 0; u < T; ++u) ent_qk[u] = *gdn_na_lane_m16(pv + size_t(u) * GDN_LINHAS_ENTRADA + canal_qk, x);
#pragma unroll
        for (int i = 0; i < 3; ++i) hist_qk[i] = *gdn_na_lane_m16(anel + indice_anel_conv(canal_qk, p + i), x);
    }
    const int canal_v = 2 * DK + h * DIM;
    const float4 w4_v = *gdn_na_lane_m16(reinterpret_cast<const float4*>(peso_conv) + canal_v, uint32_t(j));
    // Conv de v do token `parte`: entradas parte - 3..parte, com as negativas no anel.
    float v_ent[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u = parte - 3 + i;
        const float* de = u < 0 ? anel + indice_anel_conv(canal_v + j, p + 3 + u)
                                : pv + size_t(u) * GDN_LINHAS_ENTRADA + canal_v + j;
        v_ent[i] = *de;
    }
    // Lane u % 4: a e b do token u.
    const uint32_t token_lane = uint32_t(l & (T - 1)) * uint32_t(GDN_LINHAS_ENTRADA);
    const float a_ent = *gdn_na_lane_m16(pv + GDN_LINHA_A + h, token_lane);
    const float b_ent = *gdn_na_lane_m16(pv + GDN_LINHA_B + h, token_lane);
    const float z_ent = *gdn_na_lane_m16(pv + GDN_LINHA_Z + h * DIM,
                                         uint32_t(parte) * uint32_t(GDN_LINHAS_ENTRADA) + uint32_t(j));
    const float normw = normw_peso[j];
    const float a_log = a_log_peso[h];
    const float dtb = dt_bias_peso[h];
    // As posições depois de w vêm junto e não são usadas.
    float erro_reg[GDN_REGISTROS_T4];
#pragma unroll
    for (int r = 0; r < GDN_REGISTROS_T4; ++r)
        erro_reg[r] = *gdn_na_lane_m16(ereg + size_t(gdn_pos_m16(ini, r, cap)) * 32, ereg_lane);
    gdn_fixar_ordem_m16();
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = __builtin_nontemporal_load(gdn_na_lane_m16(ckpt + i * 32, ckpt_lane));
    gdn_fixar_ordem_m16();

    const int pos_base = gdn_pos_m16(ini, w, cap);
    // No modo 2 o anel guarda só os três últimos tokens, a partir de p + 3.
    const int salto = modo == 2 ? 1 : 0;
    if (g < 2) {
        const bool grava = h % dimensoes_modelo::GDN_V_POR_QK == 0;
        const float wc[4] = {w4_qk.x, w4_qk.y, w4_qk.z, w4_qk.w};
#pragma unroll
        for (int u = 0; u < T; ++u) {
            const float x = gdn_conv_m16(hist_qk, wc, ent_qk[u]);
            (g ? lds.k_tok : lds.q_tok)[u][canal_k] = x;
            const float s = somar_onda(gdn_quadrado_m16(x));
            if (!l) lds.red_tok[u][2 * parte + g] = s;
            if (grava && g && modo != 2) kreg[gdn_pos_m16(pos_base, u, cap) * 128 + canal_k] = x;
            if (grava && u >= salto)
                *gdn_na_lane_m16(anel + indice_anel_conv(canal_qk, p + 3 + u - salto), uint32_t(g * DK + canal_k)) = ent_qk[u];
        }
    }
    {
        const float wc[4] = {w4_v.x, w4_v.y, w4_v.z, w4_v.w};
        float hist[3] = {v_ent[0], v_ent[1], v_ent[2]};
        float soma, porta;
        gdn_conv_fatores_m16(hist, wc, v_ent[3], soma, porta);
        col.v_soma[parte][l] = soma;
        col.v_porta[parte][l] = porta;
        if (parte >= salto) anel[indice_anel_conv(canal_v + j, p + 3 + parte - salto)] = v_ent[3];
    }

    gdn_refazer_registros_m16(S, kreg, dreg, erro_reg, ini, w, cap, parte);
    const auto gravar_estado = [&]() {
#pragma unroll
        for (int i = 0; i < 32; ++i) __builtin_nontemporal_store(S[i], gdn_na_lane_m16(ckpt + i * 32, ckpt_lane));
    };
    if (modo == 1) gravar_estado();
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Lane u % 4: escalares do token u.
    float2 n2 = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        n2.x += lds.red_tok[l & (T - 1)][2 * i];
        n2.y += lds.red_tok[l & (T - 1)][2 * i + 1];
    }
    const float escala_q_lane = 0.08838834764831845f / sqrtf(n2.x + 1e-6f);
    const float escala_k_lane = 1.f / sqrtf(n2.y + 1e-6f);
    const float decaimento_base = -__expf(a_log);
    const float decai_lane = __expf(decaimento_base * softplus(a_ent + dtb));
    const float beta_lane = sigmoide(b_ent);
    if (modo != 2 && !parte && l < T) dreg[gdn_pos_m16(pos_base, l, cap)] = decai_lane;

#pragma unroll 1
    for (int u = 0; u < T; ++u) {
        const float decai = gdn_da_lane_m16(decai_lane, u), beta = gdn_da_lane_m16(beta_lane, u);
        const float escala_k = gdn_da_lane_m16(escala_k_lane, u);
        const float v_soma = col.v_soma[u][l], v_porta = col.v_porta[u][l];
        const float4* kf4 = reinterpret_cast<const float4*>(lds.k_tok[u] + parte * 32);
        const float4* qf4 = reinterpret_cast<const float4*>(lds.q_tok[u] + parte * 32);
        float4 k4[8], q4[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) k4[q] = kf4[q];
#pragma unroll
        for (int q = 0; q < 8; ++q) q4[q] = qf4[q];
        float kv = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            S[4 * q + 0] *= decai;
            kv = __builtin_fmaf(S[4 * q + 0], k4[q].x, kv);
            S[4 * q + 1] *= decai;
            kv = __builtin_fmaf(S[4 * q + 1], k4[q].y, kv);
            S[4 * q + 2] *= decai;
            kv = __builtin_fmaf(S[4 * q + 2], k4[q].z, kv);
            S[4 * q + 3] *= decai;
            kv = __builtin_fmaf(S[4 * q + 3], k4[q].w, kv);
        }
        col.parcial_kv[u & 1][parte][l] = kv;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        kv = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv += col.parcial_kv[u & 1][i][l];
        const float erro_k = __builtin_fmaf(v_soma, v_porta, -ple_mul(kv, escala_k)) * beta * escala_k;
        if (modo != 2 && !parte)
            *gdn_na_lane_m16(ereg + size_t(gdn_pos_m16(pos_base, u, cap)) * 32, ereg_lane) = erro_k;
        float o = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            S[4 * q + 0] = __builtin_fmaf(k4[q].x, erro_k, S[4 * q + 0]);
            o = __builtin_fmaf(S[4 * q + 0], q4[q].x, o);
            S[4 * q + 1] = __builtin_fmaf(k4[q].y, erro_k, S[4 * q + 1]);
            o = __builtin_fmaf(S[4 * q + 1], q4[q].y, o);
            S[4 * q + 2] = __builtin_fmaf(k4[q].z, erro_k, S[4 * q + 2]);
            o = __builtin_fmaf(S[4 * q + 2], q4[q].z, o);
            S[4 * q + 3] = __builtin_fmaf(k4[q].w, erro_k, S[4 * q + 3]);
            o = __builtin_fmaf(S[4 * q + 3], q4[q].w, o);
        }
        col.parcial_o[u][parte][l] = o;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (modo == 2) gravar_estado();

    // Porta do token `parte`: norma RMS da cabeça, com os grupos somados na ordem 0..3, vezes sigmoid(z).
    float o = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) o += col.parcial_o[parte][q][l];
    o *= gdn_da_lane_m16(escala_q_lane, __builtin_amdgcn_readfirstlane(parte));
    const float s = somar_onda(gdn_quadrado_m16(o));
    if (!l) lds.soma_o[parte][g] = s;
    codigo.soltar();
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    float media = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) media += lds.soma_o[parte][q];
    media *= 1.f / DIM;
    const float val = o * rsqrtf(media + 1e-6f) * normw * sigmoide(z_ent);
    saida[size_t(v * T + parte) * dimensoes_modelo::GDN_DIM_V + h * DIM + j] = f32_para_bf16(val);
}

// ===== Cadeia QSA multi-vaga (δ = 0) =====

/**
 * Preparação QSA multi-vaga: RMS/Gemma + RoPE parcial de Q, K, IQ, gravação nos caches KV/raw/comp de cada vaga.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param pesos_base ParamPreparar contendo os pesos imutáveis da camada (w_qnorm, w_knorm, w_iqnorm, w_iknorm, frequencias)
 * @param qsa_entrada entrada F32 [4·V][13952]
 * @param qsa_q destino Q BF16 [4·V][6144]
 * @param qsa_iq destino IQ F32 [4·V][512]
 * @return void
 * @llmdoc Grid (33, 4·V) × 32. Chama preparar_item_QSA_lote(p_vaga, item, t) com passo_tabela = 0.
 */
template <int V>
__global__ void __launch_bounds__(32) qsa_preparar_lote_m16(BancoVagasVerifyM16<V> banco,
                                                            int camada_qsa,
                                                            f3_qsahc::ParamPreparar pesos_base,
                                                            const float* __restrict__ qsa_entrada,
                                                            uint16_t* __restrict__ qsa_q,
                                                            float* __restrict__ qsa_iq) {
    const int item = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int v = m / TOKENS_POR_VAGA;
    const int t = m % TOKENS_POR_VAGA;
    const auto& vaga = banco.vagas[v];
    f3_qsahc::ParamPreparar p = pesos_base;
    p.entrada = qsa_entrada + size_t(v * TOKENS_POR_VAGA) * f3_qsahc::LINHAS_ENTRADA;
    p.comprimentos = vaga.qsa_comprimentos;
    p.tabela = vaga.qsa_tabela;
    p.passo_tabela = 0;
    p.cache_k = vaga.qsa_k_cache[camada_qsa];
    p.cache_v = vaga.qsa_v_cache[camada_qsa];
    p.escala_k = vaga.qsa_k_escala[camada_qsa];
    p.escala_v = vaga.qsa_v_escala[camada_qsa];
    p.mscale_yarn = banco.mscale_yarn;
    p.cache_raw = vaga.qsa_raw_cache[camada_qsa];
    p.cache_comp = vaga.qsa_comp_cache[camada_qsa];
    p.q = qsa_q + size_t(v * TOKENS_POR_VAGA) * f3_qsahc::DIM_ATENCAO;
    p.iq = qsa_iq + size_t(v * TOKENS_POR_VAGA) * (f3_qsahc::CAB_IDX * f3_qsahc::DIM_IDX);
    p.deslocamento_rope = 0;
    preparar_item_QSA_lote(p, item, t);
}

/**
 * Quantidade de blocos X por vaga na pontuação paralela QSA para saturar as 40 CUs em V ∈ {1..4}.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @return uint32_t blocos por vaga (40 em V=1, 20 em V=2, 14 em V=3, 10 em V=4 -> 40–42 CTAs totais)
 */
template <int V>
constexpr uint32_t qsa_blocos_pontuacao_m16() {
    return (40u + uint32_t(V) - 1u) / uint32_t(V);
}

/** Oito FP32 lidos por carga escalar. */
typedef float oito_f32_m16 __attribute__((ext_vector_type(8)));

/**
 * Pede por `s_load` as 8 posições seguidas de IQ de cada cabeça que casam com um pedaço da chave.
 *
 * @param iq IQ F32 [NT][4][128] em memória global, igual para o grupo todo
 * @param pedaco pedaço contado ao longo das linhas (linha · 16 + c)
 * @param q destino em registradores escalares
 * @return void
 * @llmdoc O endereço passa por um `asm` opaco a cada pedido: sem isso o compilador iça todas as leituras para fora do laço
 *   de grupos e derrama os escalares.
 */
__device__ __forceinline__ void qsa_pedir_iq_m16(const float* iq, int pedaco, oito_f32_m16 (&q)[f3_qsahc::CAB_IDX]) {
    constexpr int PEDACOS = f3_qsahc::DIM_IDX / 8;
    const float* base = iq + (pedaco / PEDACOS) * (f3_qsahc::CAB_IDX * f3_qsahc::DIM_IDX) + (pedaco % PEDACOS) * 8;
    asm volatile("" : "+s"(base));
    const auto* p = (const __attribute__((address_space(4))) oito_f32_m16*)(uintptr_t)base;
#pragma unroll
    for (int h = 0; h < f3_qsahc::CAB_IDX; ++h) q[h] = p[h * PEDACOS];
}

/**
 * Escores do indexador QSA de um grupo de tokens para NT linhas de IQ, com a chave comprimida inteira em voo.
 *
 * @tparam NT linhas de IQ
 * @tparam MARCADOR verdadeiro devolve -infinito quando a chave traz o par NaN que o rascunho grava em grupo incompleto
 * @param tabela tabela de páginas da vaga
 * @param cache_comp chaves comprimidas BF16 [páginas][4][128]
 * @param iq IQ F32 [NT][4][128] em memória global, igual para o grupo todo
 * @param g grupo da via
 * @param escore saída F32 por linha
 * @return void
 * @llmdoc Os 16 pedaços da chave são pedidos de uma vez: há no máximo um grupo por via até 40 mil tokens, e o tempo é o da
 *   corrente de idas à memória. O IQ é uniforme e vem por `s_load`, sem passar pela LDS. Mesmas FMAs, na mesma ordem
 *   (c = 0..15, e = 0..7 por cabeça), de f3_qsahc::calcular_escores_grupo_QSA.
 */
template <int NT, bool MARCADOR>
__device__ __forceinline__ void qsa_escores_grupo_m16(const int* tabela, const uint16_t* cache_comp, const float* iq, int g,
                                                      float (&escore)[NT]) {
    namespace q3 = ::megakernel::f3_qsahc;
    constexpr int PEDACOS = q3::DIM_IDX / 8;
    const int pagina = tabela[(g * q3::COMPRESSAO) / q3::PAGINA];
    const int desl = ((g * q3::COMPRESSAO) % q3::PAGINA) / q3::COMPRESSAO;
    const uint4* comprimida = reinterpret_cast<const uint4*>(
        cache_comp + (size_t(pagina) * (q3::PAGINA / q3::COMPRESSAO) + desl) * q3::DIM_IDX);
    uint4 chave[PEDACOS];
#pragma unroll
    for (int c = 0; c < PEDACOS; ++c) chave[c] = comprimida[c];
    oito_f32_m16 q_prox[q3::CAB_IDX];
    qsa_pedir_iq_m16(iq, 0, q_prox);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float prod[q3::CAB_IDX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < PEDACOS; ++c) {
            oito_f32_m16 q[q3::CAB_IDX];
#pragma unroll
            for (int h = 0; h < q3::CAB_IDX; ++h) q[h] = q_prox[h];
            const int seguinte = t * PEDACOS + c + 1;
            qsa_pedir_iq_m16(iq, seguinte < NT * PEDACOS ? seguinte : 0, q_prox);
            __builtin_amdgcn_sched_barrier(0);
            float k[8];
            q3::bf16x8_para_f32(chave[c], k);
#pragma unroll
            for (int h = 0; h < q3::CAB_IDX; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) prod[h] = fmaf(q[h][e], k[e], prod[h]);
        }
        float soma = 0.0f;
#pragma unroll
        for (int h = 0; h < q3::CAB_IDX; ++h) soma += fmaxf(prod[h], 0.0f);
        escore[t] = (MARCADOR && chave[0].x == 0x7fc07fc0u) ? -INFINITY : soma;
    }
}

/**
 * Pontuação paralela do indexador QSA multi-vaga saturando as 40 CUs, com leitura única de cache_comp para os 4 tokens
 * da vaga (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param qsa_iq entrada IQ F32 [4·V][512]
 * @param qsa_escores destino F32 [4·V][grupos_max_qsa]
 * @return void
 * @llmdoc Grid (qsa_blocos_pontuacao_m16<V>(), V) × 256 (40–42 CTAs totais, sem LDS). Quando nenhum token da vaga excede
 *   GRUPOS_ORCAMENTO (512 grupos = 2048 tokens), retorna imediatamente sem tocar cache_comp. Caso contrário, cada grupo g
 *   lê a chave (256 B) uma única vez para os 4 tokens da vaga.
 */
template <int V>
__global__ void __launch_bounds__(256) qsa_pontuar_lote_m16(BancoVagasVerifyM16<V> banco,
                                                            int camada_qsa,
                                                            const float* __restrict__ qsa_iq,
                                                            float* __restrict__ qsa_escores) {
    namespace q3 = ::megakernel::f3_qsahc;
    const int v = int(blockIdx.y);
    const auto& vaga = banco.vagas[v];

    int grupos[TOKENS_POR_VAGA];
    int grupos_max_v = 0;
#pragma unroll
    for (int t = 0; t < TOKENS_POR_VAGA; ++t) {
        grupos[t] = (vaga.qsa_comprimentos[t] + 1) / q3::COMPRESSAO;
        if (grupos[t] > grupos_max_v) grupos_max_v = grupos[t];
    }
    if (grupos_max_v <= q3::GRUPOS_ORCAMENTO) return;

    const float* iq_v = qsa_iq + size_t(v * TOKENS_POR_VAGA) * (q3::CAB_IDX * q3::DIM_IDX);
    const size_t passo_esc = size_t(banco.grupos_max_qsa);
    float* esc_v = qsa_escores + size_t(v * TOKENS_POR_VAGA) * passo_esc;
    const int stride = int(gridDim.x) * 256;

    for (int g = int(blockIdx.x) * 256 + int(threadIdx.x); g < grupos_max_v; g += stride) {
        float escore[TOKENS_POR_VAGA];
        qsa_escores_grupo_m16<TOKENS_POR_VAGA, false>(vaga.qsa_tabela, vaga.qsa_comp_cache[camada_qsa], iq_v, g, escore);
#pragma unroll
        for (int t = 0; t < TOKENS_POR_VAGA; ++t)
            if (grupos[t] > q3::GRUPOS_ORCAMENTO && g < grupos[t]) esc_v[size_t(t) * passo_esc + g] = escore[t];
    }
}

/** Ondas do grupo de trabalho que escolhe os grupos de uma linha no decode (1.024 vias). */
inline constexpr int ONDAS_SELECAO_M16 = 32;

/** Chaves da seleção na LDS: 15.360 grupos (60 KiB), o contexto de 61 mil tokens sem reler os escores. */
inline constexpr int GRUPOS_SELECAO_LDS_M16 = 15360;

/** Escores que cada via pede de uma vez, para a leitura não esperar uma ida à memória por escore. */
inline constexpr int ESCORES_EM_VOO_M16 = 8;

/**
 * Lê escores salteados com todas as cargas em voo e entrega as chaves do radix.
 * @param escores escores F32 da linha
 * @param i posição do primeiro escore da via
 * @param fim posições válidas
 * @param ch saída: chaves de i, i + PASSO, ...; 0 fora do intervalo
 * @return void
 * @throws Não lança.
 */
template <int PASSO>
__device__ __forceinline__ void ler_chaves_QSA(const float* escores, int i, int fim, uint32_t (&ch)[ESCORES_EM_VOO_M16]) {
    float lidos[ESCORES_EM_VOO_M16];
#pragma unroll
    for (int k = 0; k < ESCORES_EM_VOO_M16; ++k) lidos[k] = (i + k * PASSO < fim) ? escores[i + k * PASSO] : 0.0f;
#pragma unroll
    for (int k = 0; k < ESCORES_EM_VOO_M16; ++k) ch[k] = f3_qsahc::chave_escore(lidos[k]);
}

/**
 * Seleção top-512 do indexador QSA de uma linha no decode, a partir dos escores já pontuados.
 *
 * @param escores escores F32 da linha
 * @param tamanho tokens visíveis pela linha, com o atual
 * @param ids destino dos tokens escolhidos, em ordem crescente
 * @param contagem destino da contagem da linha
 * @param chaves GRUPOS_SELECAO_LDS_M16 chaves na LDS
 * @param area trabalho do radix na LDS
 * @return void
 * @throws Não lança; o chamador garante um grupo de trabalho de ONDAS_SELECAO_M16 ondas por linha.
 * @llmdoc Regra: os 512 primeiros grupos na ordem "chave decrescente, índice crescente", publicados em ordem crescente de
 *   grupo com 4 tokens cada, e depois a cauda do grupo incompleto; com até 512 grupos, todos os tokens. O radix faz
 *   quatro passadas de 8 bits. Até GRUPOS_SELECAO_LDS_M16 grupos as chaves ficam na LDS; acima, cada passada relê os
 *   escores e a publicação anda em janelas desse tamanho. É a mesma função no verify, no passo adaptativo e no rascunho.
 */
__device__ __forceinline__ void selecionar_grupos_QSA_m16(const float* escores, int tamanho, int32_t* ids, int32_t* contagem,
                                                          uint32_t* chaves, f3_qsahc::TrabalhoSelecaoQSA& area) {
    namespace q3 = ::megakernel::f3_qsahc;
    constexpr int VIAS = 32 * ONDAS_SELECAO_M16, LOTE = ESCORES_EM_VOO_M16;
    const int tid = int(threadIdx.x);
    const int grupos = tamanho / q3::COMPRESSAO, cauda = tamanho - grupos * q3::COMPRESSAO;
    if (grupos <= q3::GRUPOS_ORCAMENTO) {
        for (int i = tid; i < tamanho; i += VIAS) ids[i] = i;
        if (tid == 0) *contagem = tamanho;
        return;
    }
    auto carregar_janela = [&](int inicio, int n) __attribute__((always_inline)) {
        for (int i = tid; i < n; i += LOTE * VIAS) {
            uint32_t ch[LOTE];
            ler_chaves_QSA<VIAS>(escores + inicio, i, n, ch);
#pragma unroll
            for (int k = 0; k < LOTE; ++k)
                if (i + k * VIAS < n) chaves[i + k * VIAS] = ch[k];
        }
    };
    const bool cabe = grupos <= GRUPOS_SELECAO_LDS_M16;
    if (cabe) carregar_janela(0, grupos);
    if (tid == 0) q3::iniciar_radix_QSA(area);
    __syncthreads();
    for (int desloc = 24; desloc >= 0; desloc -= 8) {
        if (tid < 256) area.hist[tid] = 0;
        __syncthreads();
        const uint32_t prefixo = area.prefixo, mascara = area.mascara;
        auto contar = [&](uint32_t ch) __attribute__((always_inline)) {
            if ((ch & mascara) == prefixo) atomicAdd(&area.hist[(ch >> desloc) & 255u], 1);
        };
        if (cabe) {
            for (int i = tid; i < grupos; i += VIAS) contar(chaves[i]);
        } else {
            for (int i = tid; i < grupos; i += LOTE * VIAS) {
                uint32_t ch[LOTE];
                ler_chaves_QSA<VIAS>(escores, i, grupos, ch);
#pragma unroll
                for (int k = 0; k < LOTE; ++k)
                    if (i + k * VIAS < grupos) contar(ch[k]);
            }
        }
        __syncthreads();
        if (tid < 32) q3::fechar_passada_radix_QSA(desloc, area);
        __syncthreads();
    }
    const uint32_t limiar = area.prefixo;
    const int iguais_tomar = area.restante;
    int base_iguais = 0, base_escolhidos = 0;
    for (int j0 = 0; j0 < grupos; j0 += GRUPOS_SELECAO_LDS_M16) {
        const int nj = min(GRUPOS_SELECAO_LDS_M16, grupos - j0);
        if (!cabe) {
            carregar_janela(j0, nj);
            __syncthreads();
        }
        const int por = (nj + VIAS - 1) / VIAS;
        const int ini = min(nj, tid * por), fim = min(nj, ini + por);
        int iguais = 0, maiores = 0;
        for (int i = ini; i < fim; ++i) {
            iguais += chaves[i] == limiar;
            maiores += chaves[i] > limiar;
        }
        int total_iguais = 0, total_escolhidos = 0;
        int rank = base_iguais + q3::prefixo_bloco<ONDAS_SELECAO_M16>(iguais, area.trabalho, total_iguais);
        const int tomados = max(0, min(iguais, iguais_tomar - rank));
        int pos = base_escolhidos + q3::prefixo_bloco<ONDAS_SELECAO_M16>(maiores + tomados, area.trabalho, total_escolhidos);
        for (int i = ini; i < fim; ++i) {
            const uint32_t ch = chaves[i];
            if (ch > limiar || (ch == limiar && rank++ < iguais_tomar)) {
                const int g = (j0 + i) * q3::COMPRESSAO;
                reinterpret_cast<int4*>(ids)[pos] = make_int4(g, g + 1, g + 2, g + 3);
                ++pos;
            }
        }
        base_iguais += total_iguais;
        base_escolhidos += total_escolhidos;
        if (!cabe) __syncthreads();
    }
    for (int i = tid; i < cauda; i += VIAS) ids[base_escolhidos * q3::COMPRESSAO + i] = grupos * q3::COMPRESSAO + i;
    if (tid == 0) *contagem = base_escolhidos * q3::COMPRESSAO + cauda;
}

/**
 * Seleção top-512 do indexador QSA multi-vaga, a partir dos escores de qsa_pontuar_lote_m16.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas
 * @param qsa_escores entrada F32 [4·V][grupos_max_qsa]
 * @param qsa_ids destino ids I32 [4·V][2051]
 * @param qsa_contagem destino contagem I32 [4·V]
 * @return void
 * @llmdoc Grade (4, V) × 1024: um grupo de trabalho por token, blockIdx.x na vaga blockIdx.y.
 */
template <int V>
__global__ void __launch_bounds__(32 * ONDAS_SELECAO_M16) qsa_selecionar_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                               const float* __restrict__ qsa_escores,
                                                                               int32_t* __restrict__ qsa_ids,
                                                                               int32_t* __restrict__ qsa_contagem) {
    __shared__ uint32_t chaves[GRUPOS_SELECAO_LDS_M16];
    __shared__ f3_qsahc::TrabalhoSelecaoQSA area;
    const int t = int(blockIdx.x), v = int(blockIdx.y), m = v * TOKENS_POR_VAGA + t;
    selecionar_grupos_QSA_m16(qsa_escores + size_t(m) * size_t(banco.grupos_max_qsa),
                              banco.vagas[v].qsa_comprimentos[t] + 1, qsa_ids + size_t(m) * f3_qsahc::TOKENS_MAX,
                              qsa_contagem + m, chaves, area);
}

/** Passo em elementos BF16 entre linhas de Q na LDS da atenção QSA em lote (DIM + 8 elimina conflitos de 16 vias). */
inline constexpr int PASSO_Q_LDS_M16 = f3_qsahc::DIM + 8;

/**
 * Copia Q de (m, g) para a LDS [TILE][PASSO_Q_LDS_M16] BF16 sem conflito de banco (δ = 0).
 *
 * @param p parâmetros da atenção (p.q BF16 [M][CAB_Q * DIM])
 * @param q_lds destino em LDS alinhado a 16 B com passo PASSO_Q_LDS_M16
 * @param g cabeça KV (0 ou 1)
 * @param m índice do token local
 * @return void
 * @llmdoc Copia exatamente os mesmos 512 uint4 (384 de Q e 128 zerados) de f3_qsahc::qsa_atencao_copiar_q,
 *   adicionando 16 B de folga por linha para que as 16 linhas lidas em paralelo pelo WMMA caiam em bancos distintos.
 */
__device__ __forceinline__ void qsa_copiar_q_lote_m16(const f3_qsahc::ParamAtencao& p,
                                                      uint16_t (*q_lds)[PASSO_Q_LDS_M16],
                                                      int g,
                                                      int m) {
    namespace q3 = ::megakernel::f3_qsahc;
    constexpr int PED_LINHA = q3::DIM / 8;
    constexpr int PED_Q = q3::Q_POR_KV * PED_LINHA;
    constexpr int PED_TOT = q3::TILE * PED_LINHA;
    const uint4* src = reinterpret_cast<const uint4*>(p.q + (size_t(m) * q3::CAB_Q + g * q3::Q_POR_KV) * q3::DIM);
    for (int i = int(threadIdx.x); i < PED_TOT; i += int(blockDim.x)) {
        const uint4 val = (i < PED_Q) ? src[i] : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(&q_lds[i / PED_LINHA][0])[i % PED_LINHA] = val;
    }
}

/**
 * Atenção parcial de uma parte numa wave com saída antecipada em partes vazias, Q sem conflito de banco,
 * leitura de meia linha de K com ds_bpermute e transporte de P por readlane sem p_lds (δ = 0 em BF16).
 *
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN com escala FP32 por token/cabeça
 * @param p parâmetros da atenção (ParamAtencao da vaga)
 * @param q_lds Q [16][PASSO_Q_LDS_M16] BF16 já na LDS
 * @param parte índice da parte (0..64)
 * @param g cabeça KV (0 ou 1)
 * @param m índice do token dentro da vaga (0..3)
 * @return void
 * @llmdoc Partes vazias (tile_ini >= tile_fim) retornam imediatamente sem gravar zeros mortos em p.parc_o/p.parc_ml,
 *   pois qsa_combinar_lote_m16 lê estritamente partes 0..ativas-1 onde ativas = ceil(tiles / tiles_por_parte).
 *   Com `KV_FP8 == false`, as contas WMMA, softmax online e PV preservam exatamente os bits de f3_qsahc::qsa_atencao_onda (δ = 0).
 */
template <bool KV_FP8 = false>
__device__ __forceinline__ void qsa_atencao_onda_rajada(const f3_qsahc::ParamAtencao& p,
                                                        const uint16_t (*q_lds)[PASSO_Q_LDS_M16],
                                                        int parte,
                                                        int g,
                                                        int m) {
    namespace q3 = ::megakernel::f3_qsahc;
    const int T = p.contagem[m];
    const int tiles = (T + q3::TILE - 1) / q3::TILE;
    const int tile_ini = parte * p.tiles_por_parte;
    const int tile_fim = (parte < p.partes) ? min(tiles, tile_ini + p.tiles_por_parte) : tile_ini;
    if (tile_ini >= tile_fim) return;

    const int lane = int(threadIdx.x & 31u);
    const int* tabela = p.tabela + m * p.passo_tabela;
    const int* ids = p.ids + size_t(m) * q3::TOKENS_MAX;
    constexpr float escala = 1.4426950408889634f / 16.0f;
    float m_run = -INFINITY, l_run = 0.0f;
    float o[q3::Q_POR_KV][8];
#pragma unroll
    for (int h = 0; h < q3::Q_POR_KV; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[h][j] = 0.0f;

    const int linha = lane & 15, metade = lane >> 4;
    const int idx_prim = linha << 2, idx_seg = (linha + 16) << 2;
    const uint4* qrow = reinterpret_cast<const uint4*>(&q_lds[linha][0]);

    for (int tile = tile_ini; tile < tile_fim; ++tile) {
        const int i_tok = tile * q3::TILE + linha;
        const int tok = ids[i_tok < T ? i_tok : 0];
        const int sf = q3::slot_fisico(tabela, tok);
        const size_t idx_tok_cab = size_t(sf) * q3::CAB_KV + g;
        q3::v8f s = {};
        float k_esc_lane = 1.0f;
        float v_esc_lane = 1.0f;
        if constexpr (KV_FP8) {
            const uint8_t* const cache_k_u8 = reinterpret_cast<const uint8_t*>(p.cache_k);
            const uint2* krow_fp8 = reinterpret_cast<const uint2*>(cache_k_u8 + idx_tok_cab * q3::DIM);
            k_esc_lane = p.escala_k[idx_tok_cab];
            v_esc_lane = p.escala_v[idx_tok_cab];
#pragma unroll 2
            for (int dc = 0; dc < q3::DIM / 16; ++dc) {
                const uint2 km = krow_fp8[2 * dc + metade];
                const uint2 km0 = make_uint2(
                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_prim, int(km.x))),
                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_prim, int(km.y))));
                const uint2 km1 = make_uint2(
                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_seg, int(km.x))),
                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_seg, int(km.y))));
                union { uint4 u[2]; q3::v16s v; } a, b;
                a.u[0] = q3::fp8x8_para_bf16x8(km0);
                a.u[1] = q3::fp8x8_para_bf16x8(km1);
                b.u[0] = qrow[2 * dc];
                b.u[1] = qrow[2 * dc + 1];
                s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
            }
        } else {
            const uint4* krow = reinterpret_cast<const uint4*>(p.cache_k + idx_tok_cab * q3::DIM);
#pragma unroll 4
            for (int dc = 0; dc < q3::DIM / 16; ++dc) {
                const uint4 km = krow[2 * dc + metade];
                union { uint4 u[2]; q3::v16s v; } a, b;
                a.u[0] = make_uint4(uint32_t(__builtin_amdgcn_ds_bpermute(idx_prim, int(km.x))),
                                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_prim, int(km.y))),
                                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_prim, int(km.z))),
                                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_prim, int(km.w))));
                a.u[1] = make_uint4(uint32_t(__builtin_amdgcn_ds_bpermute(idx_seg, int(km.x))),
                                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_seg, int(km.y))),
                                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_seg, int(km.z))),
                                    uint32_t(__builtin_amdgcn_ds_bpermute(idx_seg, int(km.w))));
                b.u[0] = qrow[2 * dc];
                b.u[1] = qrow[2 * dc + 1];
                s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
            }
        }
        float pv[8];
        float mloc = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const bool valido = tile * q3::TILE + 2 * v + metade < T;
            if constexpr (KV_FP8) {
                const float k_esc_tok = __int_as_float(
                    __builtin_amdgcn_ds_bpermute((2 * v + metade) << 2, __float_as_int(k_esc_lane)));
                pv[v] = valido ? s[v] * (k_esc_tok * escala) : -INFINITY;
            } else {
                pv[v] = valido ? s[v] * escala : -INFINITY;
            }
            mloc = fmaxf(mloc, pv[v]);
        }
        mloc = fmaxf(mloc, q3::outra_linha16(mloc));
        const float m_novo = fmaxf(m_run, mloc);
        const float alfa = exp2f(m_run - m_novo);
        float soma = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            pv[v] = exp2f(pv[v] - m_novo);
            soma += pv[v];
        }
        union {
            uint4 bf16[q3::TILE];
            uint2 fp8[q3::TILE];
        } vv;
        if constexpr (KV_FP8) {
            const uint8_t* const cache_v_u8 = reinterpret_cast<const uint8_t*>(p.cache_v);
#pragma unroll
            for (int t = 0; t < q3::TILE; ++t) {
                const size_t idx_v = size_t(__builtin_amdgcn_readlane(sf, t)) * q3::CAB_KV + g;
                vv.fp8[t] = reinterpret_cast<const uint2*>(cache_v_u8 + idx_v * q3::DIM)[lane];
            }
        } else {
#pragma unroll
            for (int t = 0; t < q3::TILE; ++t)
                vv.bf16[t] = reinterpret_cast<const uint4*>(
                    p.cache_v + (size_t(__builtin_amdgcn_readlane(sf, t)) * q3::CAB_KV + g) * q3::DIM)[lane];
        }
        soma += q3::outra_linha16(soma);
        l_run = l_run * alfa + soma;
        m_run = m_novo;
#pragma unroll
        for (int h = 0; h < q3::Q_POR_KV; ++h) {
            const float a_h = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(alfa), h));
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] *= a_h;
        }
        if constexpr (KV_FP8) {
#pragma unroll
            for (int t = 0; t < q3::TILE; ++t) {
                const float v_esc = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v_esc_lane), t));
                float vf[8];
                q3::fp8x8_para_f32_escalado(vv.fp8[t], v_esc, vf);
                const float p_t = pv[t >> 1];
                const int base_via = 16 * (t & 1);
#pragma unroll
                for (int h = 0; h < q3::Q_POR_KV; ++h) {
                    const float ph = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(p_t), base_via + h));
#pragma unroll
                    for (int j = 0; j < 8; ++j) o[h][j] = fmaf(ph, vf[j], o[h][j]);
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < q3::TILE; ++t) {
                float vf[8];
                q3::bf16x8_para_f32(vv.bf16[t], vf);
                const int idx_p = t >> 1;
                const int base_via = 16 * (t & 1);
#pragma unroll
                for (int h = 0; h < q3::Q_POR_KV; ++h) {
                    const float ph = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pv[idx_p]), base_via + h));
#pragma unroll
                    for (int j = 0; j < 8; ++j) o[h][j] = fmaf(ph, vf[j], o[h][j]);
                }
            }
        }
    }
    const size_t base_parte = (size_t(m) * q3::CAB_KV + g) * p.partes + parte;
    float4* destino = reinterpret_cast<float4*>(p.parc_o + base_parte * q3::Q_POR_KV * q3::DIM);
#pragma unroll
    for (int h = 0; h < q3::Q_POR_KV; ++h) {
        destino[(h * q3::DIM + lane * 8) / 4] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        destino[(h * q3::DIM + lane * 8) / 4 + 1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
    }
    if (lane < q3::Q_POR_KV) {
        p.parc_ml[(base_parte * q3::Q_POR_KV + lane) * 2] = m_run;
        p.parc_ml[(base_parte * q3::Q_POR_KV + lane) * 2 + 1] = l_run;
    }
}

/** Com até 8 cabeças Q por cabeça KV sobram registradores para adiantar o K do segundo ladrilho e o V do primeiro. */
inline constexpr bool QSA_ADIANTA_M16 = f3_qsahc::Q_POR_KV <= 8;
/** Ondas por grupo de trabalho da atenção QSA do verify, uma parte por onda. */
inline constexpr int QSA_ONDAS_M16 = QSA_ADIANTA_M16 ? 1 : 2;
/** Grupos de trabalho que cobrem as partes no eixo z da atenção QSA do verify. */
inline constexpr int QSA_BLOCOS_M16 = (QSA_PARTES_VERIFY + QSA_ONDAS_M16 - 1) / QSA_ONDAS_M16;

/**
 * Atenção parcial de uma parte (dois ladrilhos de 16 posições) numa onda, com os pedidos do ladrilho seguinte adiantados.
 *
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN com escala FP32 por token e cabeça
 * @param p parâmetros da atenção da vaga
 * @param q_lds Q [Q_POR_KV][PASSO_Q_LDS_M16] BF16 já na LDS
 * @param parte índice da parte (0..64)
 * @param g cabeça KV
 * @param m token do passo (0..4·V-1)
 * @return void
 * @llmdoc Mesmas contas, na mesma ordem, de qsa_atencao_onda_rajada. Os endereços dos dois ladrilhos saem juntos. Com
 *   QSA_ADIANTA_M16 o K de um ladrilho vem inteiro numa ida só, e o do segundo é pedido antes da conta de V do primeiro;
 *   sem ele, K vem em quatro idas de quatro blocos. As colunas do WMMA além de Q_POR_KV repetem uma cabeça e não são usadas.
 */
template <bool KV_FP8>
__device__ __forceinline__ void qsa_atender_parte_m16(const f3_qsahc::ParamAtencao& p,
                                                      const uint16_t (*q_lds)[PASSO_Q_LDS_M16],
                                                      int parte,
                                                      int g,
                                                      int m){
    namespace q3 = ::megakernel::f3_qsahc;
    using Bloco = std::conditional_t<KV_FP8, uint2, uint4>;  // oito valores do cache
    constexpr int BLOCOS_K = q3::DIM / 16;
    constexpr int K_POR_IDA = QSA_ADIANTA_M16 ? BLOCOS_K : 4;
    constexpr float escala = 1.4426950408889634f / 16.0f;
    const int T = p.contagem[m];
    const int tiles = (T + q3::TILE - 1) / q3::TILE;
    const int tile_ini = parte * QSA_TILES_POR_PARTE_VERIFY;
    const int tile_fim = min(tiles, tile_ini + QSA_TILES_POR_PARTE_VERIFY);
    if (tile_ini >= tile_fim) return;

    const int lane = int(threadIdx.x & 31u);
    const int linha = lane & 15, metade = lane >> 4;
    const int idx_prim = linha << 2, idx_seg = (linha + 16) << 2;
    const uint4* qrow = reinterpret_cast<const uint4*>(&q_lds[linha < q3::Q_POR_KV ? linha : linha - q3::Q_POR_KV][0]);
    const int* ids = p.ids + size_t(m) * q3::TOKENS_MAX;
    float m_run = -INFINITY, l_run = 0.0f;
    float o[q3::Q_POR_KV][8];
#pragma unroll
    for (int h = 0; h < q3::Q_POR_KV; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[h][j] = 0.0f;

    int sfs[QSA_TILES_POR_PARTE_VERIFY];
#pragma unroll
    for (int i = 0; i < QSA_TILES_POR_PARTE_VERIFY; ++i) {
        const int i_tok = (tile_ini + i) * q3::TILE + linha;
        sfs[i] = ids[i_tok < T ? i_tok : 0];
    }
#pragma unroll
    for (int i = 0; i < QSA_TILES_POR_PARTE_VERIFY; ++i) sfs[i] = q3::slot_fisico(p.tabela, sfs[i]);

    const auto endereco = [&](const uint16_t* cache, int sf) __attribute__((always_inline)) {
        constexpr size_t BLOCOS_LINHA = size_t(q3::DIM / 8);
        return reinterpret_cast<const Bloco*>(cache) + (size_t(sf) * q3::CAB_KV + g) * BLOCOS_LINHA;
    };
    const auto pedir_k = [&](int sf, int ini, Bloco (&k)[K_POR_IDA]) __attribute__((always_inline)) {
        const Bloco* krow = endereco(p.cache_k, sf) + metade;
#pragma unroll
        for (int i = 0; i < K_POR_IDA; ++i) k[i] = krow[2 * (ini + i)];
    };
    const auto para_bf16 = [](const Bloco& b) __attribute__((always_inline)) {
        if constexpr (KV_FP8) return q3::fp8x8_para_bf16x8(b);
        else return b;
    };
    const auto trazer = [](const uint4& u, int idx) __attribute__((always_inline)) {
        return make_uint4(uint32_t(__builtin_amdgcn_ds_bpermute(idx, int(u.x))), uint32_t(__builtin_amdgcn_ds_bpermute(idx, int(u.y))),
                          uint32_t(__builtin_amdgcn_ds_bpermute(idx, int(u.z))), uint32_t(__builtin_amdgcn_ds_bpermute(idx, int(u.w))));
    };

    Bloco km[K_POR_IDA], vv[q3::TILE];
    if constexpr (QSA_ADIANTA_M16) pedir_k(sfs[0], 0, km);
#pragma unroll 1
    for (int tile = tile_ini; tile < tile_fim; ++tile) {
        const int sf = tile == tile_ini ? sfs[0] : sfs[1];
        const auto pedir_v = [&]() __attribute__((always_inline)) {
#pragma unroll
            for (int t = 0; t < q3::TILE; ++t) vv[t] = endereco(p.cache_v, __builtin_amdgcn_readlane(sf, t))[lane];
        };
        if constexpr (QSA_ADIANTA_M16) {
            pedir_v();
            __builtin_amdgcn_sched_barrier(0);
        }
        q3::v8f s = {};
#pragma unroll 1
        for (int ini = 0; ini < BLOCOS_K; ini += K_POR_IDA) {
            if constexpr (!QSA_ADIANTA_M16) pedir_k(sf, ini, km);
#pragma unroll
            for (int i = 0; i < K_POR_IDA; ++i) {
                const uint4 k = para_bf16(km[i]);
                union { uint4 u[2]; q3::v16s v; } a, b;
                a.u[0] = trazer(k, idx_prim);
                a.u[1] = trazer(k, idx_seg);
                b.u[0] = qrow[2 * (ini + i)];
                b.u[1] = qrow[2 * (ini + i) + 1];
                s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
            }
        }
        float pv[8];
        float mloc = -INFINITY;
        float k_esc_via = 1.0f, v_esc_via = 1.0f;
        if constexpr (KV_FP8) {
            k_esc_via = p.escala_k[size_t(sf) * q3::CAB_KV + g];
            v_esc_via = p.escala_v[size_t(sf) * q3::CAB_KV + g];
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float esc = escala;
            if constexpr (KV_FP8)
                esc = __int_as_float(__builtin_amdgcn_ds_bpermute((2 * v + metade) << 2, __float_as_int(k_esc_via))) * escala;
            pv[v] = (tile * q3::TILE + 2 * v + metade < T) ? s[v] * esc : -INFINITY;
            mloc = fmaxf(mloc, pv[v]);
        }
        mloc = fmaxf(mloc, q3::outra_linha16(mloc));
        const float m_novo = fmaxf(m_run, mloc);
        const float alfa = exp2f(m_run - m_novo);
        float soma = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            pv[v] = exp2f(pv[v] - m_novo);
            soma += pv[v];
        }
        if constexpr (QSA_ADIANTA_M16) {
            if (tile + 1 < tile_fim) {
                __builtin_amdgcn_sched_barrier(0);
                pedir_k(sfs[1], 0, km);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            pedir_v();
        }
        soma += q3::outra_linha16(soma);
        l_run = l_run * alfa + soma;
        m_run = m_novo;
#pragma unroll
        for (int h = 0; h < q3::Q_POR_KV; ++h) {
            const float a_h = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(alfa), h));
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] *= a_h;
        }
#pragma unroll
        for (int t = 0; t < q3::TILE; ++t) {
            float vf[8];
            if constexpr (KV_FP8)
                q3::fp8x8_para_f32_escalado(vv[t], __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v_esc_via), t)), vf);
            else
                q3::bf16x8_para_f32(vv[t], vf);
            const int idx_p = t >> 1, base_via = 16 * (t & 1);
#pragma unroll
            for (int h = 0; h < q3::Q_POR_KV; ++h) {
                const float ph = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pv[idx_p]), base_via + h));
#pragma unroll
                for (int j = 0; j < 8; ++j) o[h][j] = fmaf(ph, vf[j], o[h][j]);
            }
        }
    }
    const size_t base_parte = (size_t(m) * q3::CAB_KV + g) * QSA_PARTES_VERIFY + parte;
    float4* destino = reinterpret_cast<float4*>(p.parc_o + base_parte * q3::Q_POR_KV * q3::DIM) + 2 * lane;
#pragma unroll
    for (int h = 0; h < q3::Q_POR_KV; ++h) {
        destino[h * (q3::DIM / 4)] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        destino[h * (q3::DIM / 4) + 1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
    }
    if (lane < q3::Q_POR_KV) {
        p.parc_ml[(base_parte * q3::Q_POR_KV + lane) * 2] = m_run;
        p.parc_ml[(base_parte * q3::Q_POR_KV + lane) * 2 + 1] = l_run;
    }
}

/**
 * Atenção parcial QSA multi-vaga, com os tokens de cada vaga lado a lado (δ = 0 em BF16).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN
 * @param banco ponteiros das vagas; o passo de oito tokens repete a mesma vaga nas duas posições
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param qsa_q Q BF16 [4·V][DIM_ATENCAO]
 * @param qsa_ids ids I32 [4·V][2051]
 * @param qsa_contagem contagem I32 [4·V]
 * @param qsa_parc_o parciais O F32 [4·V][2][65][Q_POR_KV][256]
 * @param qsa_parc_ml parciais ML F32 [4·V][2][65][Q_POR_KV][2]
 * @return void
 * @llmdoc Grid (4·V, 2, QSA_BLOCOS_M16) × (32 · QSA_ONDAS_M16). O eixo x sai primeiro, então os tokens de uma mesma parte
 *   rodam juntos: as posições deles quase coincidem, e cada linha de K e V vem uma vez da memória para a L2. Partes vazias
 *   não gravam nada, pois qsa_combinar_lote_m16 só lê as ativas.
 */
template <int V, bool KV_FP8 = false>
__global__ void __launch_bounds__(32 * QSA_ONDAS_M16, 1) qsa_atender_lote_m16(BancoVagasVerifyM16<V> banco,
                                                                              int camada_qsa,
                                                                              const uint16_t* __restrict__ qsa_q,
                                                                              const int32_t* __restrict__ qsa_ids,
                                                                              const int32_t* __restrict__ qsa_contagem,
                                                                              float* __restrict__ qsa_parc_o,
                                                                              float* __restrict__ qsa_parc_ml) {
    namespace q3 = ::megakernel::f3_qsahc;
    __shared__ __attribute__((aligned(16))) uint16_t q_lds[q3::Q_POR_KV][PASSO_Q_LDS_M16];
    constexpr int BLOCOS_LINHA = q3::DIM / 8;
    constexpr int VIAS = 32 * QSA_ONDAS_M16;
    constexpr int BLOCOS_VIA = q3::Q_POR_KV * BLOCOS_LINHA / VIAS;
    const int m = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int parte = int(blockIdx.z) * QSA_ONDAS_M16 + (tid >> 5);
    if (int(blockIdx.z) * QSA_ONDAS_M16 * QSA_TILES_POR_PARTE_VERIFY * q3::TILE >= qsa_contagem[m]) return;

    const auto& vaga = banco.vagas[m / TOKENS_POR_VAGA];
    q3::ParamAtencao p{};
    p.cache_k = vaga.qsa_k_cache[camada_qsa];
    p.cache_v = vaga.qsa_v_cache[camada_qsa];
    p.escala_k = vaga.qsa_k_escala[camada_qsa];
    p.escala_v = vaga.qsa_v_escala[camada_qsa];
    p.tabela = vaga.qsa_tabela;
    p.ids = qsa_ids;
    p.contagem = qsa_contagem;
    p.parc_o = qsa_parc_o;
    p.parc_ml = qsa_parc_ml;

    const uint4* q = reinterpret_cast<const uint4*>(qsa_q + (size_t(m) * q3::CAB_Q + g * q3::Q_POR_KV) * q3::DIM);
    uint4 q_via[BLOCOS_VIA];
#pragma unroll
    for (int i = 0; i < BLOCOS_VIA; ++i) q_via[i] = q[tid + i * VIAS];
#pragma unroll
    for (int i = 0; i < BLOCOS_VIA; ++i) {
        const int u = tid + i * VIAS;
        reinterpret_cast<uint4*>(&q_lds[u / BLOCOS_LINHA][0])[u % BLOCOS_LINHA] = q_via[i];
    }
    __syncthreads();
    if (parte < QSA_PARTES_VERIFY) qsa_atender_parte_m16<KV_FP8>(p, q_lds, parte, g, m);
}

/**
 * Combinação das parciais QSA e gate sigmoid multi-vaga (δ = 0).
 *
 * @param qsa_parc_o parciais O F32 [4·V][2][65][12][256]
 * @param qsa_parc_ml parciais ML F32 [4·V][2][65][12][2]
 * @param qsa_contagem contagem I32 [4·V]
 * @param qsa_entrada entrada F32 [4·V][13952] (gate)
 * @param qsa_y saída BF16 [4·V][6144]
 * @return void
 * @llmdoc Grid (6, 4·V) × 128 (4 waves = 4 cabeças Q por bloco). Mesma conta de qsa_combinar_cabeca<32>, elemento a elemento,
 *   com as partes em ordem crescente. A via cuida de 8 elementos vizinhos, o que faz de cada parcial duas cargas de 16 B, e
 *   dois lotes de 8 partes ficam em voo. Os pedidos não dependem da contagem: parte inativa é lida e descartada.
 *   A primeira soma do denominador é uma FMA explícita e vale o resultado da lane 0: com a FMA, lanes pares e ímpares
 *   arredondam diferente.
 */
static __global__ void __launch_bounds__(128) qsa_combinar_lote_m16(const float* __restrict__ qsa_parc_o,
                                                             const float* __restrict__ qsa_parc_ml,
                                                             const int32_t* __restrict__ qsa_contagem,
                                                             const float* __restrict__ qsa_entrada,
                                                             uint16_t* __restrict__ qsa_y) {
    namespace q3 = ::megakernel::f3_qsahc;
    constexpr int FAIXAS_ML = (QSA_PARTES_VERIFY + 31) / 32;  // 3 (cobre 0..95 >= 65)
    constexpr int LOTE = 8;
    constexpr int PASSO_PARTE = q3::Q_POR_KV * q3::DIM / 4;
    __shared__ float peso_s[4][FAIXAS_ML * 32];

    const int onda = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int h = int(blockIdx.x) * 4 + onda;
    if (h >= q3::CAB_Q) return;
    const int m = int(blockIdx.y);
    const int hl = h % q3::Q_POR_KV;
    const size_t base = (size_t(m) * q3::CAB_KV + h / q3::Q_POR_KV) * QSA_PARTES_VERIFY;

    const float4* po = reinterpret_cast<const float4*>(qsa_parc_o + (base * q3::Q_POR_KV + hl) * q3::DIM) + 2 * lane;
    const auto pedir = [&](int q0, float4 (&lote)[LOTE][2]) {
#pragma unroll
        for (int u = 0; u < LOTE; ++u) {
            const size_t desl = size_t(min(q0 + u, QSA_PARTES_VERIFY - 1)) * PASSO_PARTE;
            lote[u][0] = po[desl];
            lote[u][1] = po[desl + 1];
        }
    };
    const float2* ml = reinterpret_cast<const float2*>(qsa_parc_ml) + base * q3::Q_POR_KV + hl;
    float2 par[FAIXAS_ML];
#pragma unroll
    for (int j = 0; j < FAIXAS_ML; ++j) par[j] = ml[size_t(min(lane + 32 * j, QSA_PARTES_VERIFY - 1)) * q3::Q_POR_KV];
    const float4* gate_ent = reinterpret_cast<const float4*>(
        qsa_entrada + size_t(m) * q3::LINHAS_ENTRADA + h * 2 * q3::DIM + q3::DIM) + 2 * lane;
    const float4 gate[2] = {gate_ent[0], gate_ent[1]};
    float4 prox[LOTE][2];
    pedir(0, prox);

    const int tiles = (qsa_contagem[m] + q3::TILE - 1) / q3::TILE;
    const int ativas = min(QSA_PARTES_VERIFY, (tiles + QSA_TILES_POR_PARTE_VERIFY - 1) / QSA_TILES_POR_PARTE_VERIFY);
    float mmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < FAIXAS_ML; ++j) mmax = fmaxf(mmax, (lane + 32 * j < ativas) ? par[j].x : -INFINITY);
    mmax = fmaxf(mmax, q3::trocar_xor<1>(mmax));
    mmax = fmaxf(mmax, q3::trocar_xor<2>(mmax));
    mmax = fmaxf(mmax, q3::trocar_xor<4>(mmax));
    mmax = fmaxf(mmax, q3::trocar_xor<8>(mmax));
    mmax = fmaxf(mmax, q3::outra_linha16(mmax));
    float den = 0.0f;
#pragma unroll
    for (int j = 0; j < FAIXAS_ML; ++j) {
        const bool ativa = lane + 32 * j < ativas;
        const float w = ativa ? exp2f(par[j].x - mmax) : 0.0f;
        peso_s[onda][lane + 32 * j] = w;
        const float l = ativa ? par[j].y : 0.0f;
        float soma = fmaf(w, l, q3::trocar_xor<1>(w * l));
        soma += q3::trocar_xor<2>(soma);
        soma += q3::trocar_xor<4>(soma);
        soma += q3::trocar_xor<8>(soma);
        soma += q3::outra_linha16(soma);
        den += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(soma), 0));
    }
    q3::sincronizar_onda_lds();

    float num[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) num[e] = 0.0f;
#pragma unroll 1
    for (int q0 = 0; q0 < ativas; q0 += LOTE) {
        float4 lote[LOTE][2];
        float peso[LOTE];
#pragma unroll
        for (int u = 0; u < LOTE; ++u) {
            lote[u][0] = prox[u][0];
            lote[u][1] = prox[u][1];
            peso[u] = peso_s[onda][q0 + u];
        }
        pedir(q0 + LOTE, prox);
#pragma unroll
        for (int u = 0; u < LOTE; ++u) {
            if (q0 + u >= ativas) break;
            const float x[8] = {lote[u][0].x, lote[u][0].y, lote[u][0].z, lote[u][0].w,
                                lote[u][1].x, lote[u][1].y, lote[u][1].z, lote[u][1].w};
#pragma unroll
            for (int e = 0; e < 8; ++e) num[e] = fmaf(peso[u], x[e], num[e]);
        }
    }
    const float gx[8] = {gate[0].x, gate[0].y, gate[0].z, gate[0].w, gate[1].x, gate[1].y, gate[1].z, gate[1].w};
    uint32_t y[4];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t bits = q3::f32_para_bf16((num[e] / den) * (1.0f / (1.0f + expf(-gx[e]))));
        y[e >> 1] = (e & 1) ? (y[e >> 1] | (bits << 16)) : bits;
    }
    reinterpret_cast<uint4*>(qsa_y + size_t(m) * q3::DIM_ATENCAO + h * q3::DIM)[lane] = make_uint4(y[0], y[1], y[2], y[3]);
}

}  // namespace megakernel::lote_real_m16
