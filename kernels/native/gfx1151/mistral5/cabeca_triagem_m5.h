/**
 * Triagem estatística da `lm_head` do Mistral 5 Nano por um plano de 1 bit + refino exato (`VOCABULARIO = 262.144`,
 * `OCULTO = 3.072`), com a matriz em INT8 (`--fast`) ou em BF16 (Normal).
 *
 * Responsabilidades:
 * - empacotar na GPU uma única vez (na construção do executor) a matriz residente num plano com o sinal de
 *   cada peso e os pesos INT8 de 64 colunas (`112 MiB`, 1/7 da banda do INT8 e 1/14 da do BF16), com o passo `h` ajustado por linha, e no vetor
 *   estatístico `ParLinhaM5[262144]` (`4 MiB`);
 * - `mistral5_cabeca_triagem_m16<TM>` (`TM = 1` ou `4`): estima todos os logits lendo só esse plano, grava a cota superior de
 *   cada linha e escolhe a linha de maior estimativa;
 * - `mistral5_cabeca_refino_m16<TM, BF16>`: calcula o logit exato dessa linha, que vira o corte, e refaz com a conta do caminho
 *   denso (`dot16_int8_f16_fast` ou `fmaf` BF16) só as linhas cuja cota alcança o corte, com redução inter-blocos por
 *   ticket atômico, reinício dos acumuladores para o passo seguinte e sentinela `-1` em qualquer entrada ou logit não-finito.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc A janela `z = 12` é uma poda estatística (não cota determinística de Cauchy-Schwarz). As 64 colunas de
 *   `CABECA_COLUNAS_EXATAS` concentram metade da energia do estado e entram exatas. Em 250 estados reais fora da calibração × 262.144
 *   linhas, um logit passou no máximo 5,4σ da estimativa, e o da linha vencedora, 2,6σ; com `z = 12` sobram 48 linhas na mediana e
 *   ~2.100 no percentil 99. Nenhuma cópia D2H intermediária, e `0 B/lane` de spill em `gfx1151`.
 *   Com temperatura e sem `top_p` nem `top_k`, o que se compara é a pontuação do Gumbel-Max, `logit / T + ruído(semente, posição,
 *   token)`: o ruído de cada token é exato já na triagem, e só o logit traz a janela. O token é o do sorteio sobre o vocabulário
 *   inteiro, com a mesma garantia da janela.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

#include "../amostragem_espalhada_m16.h"
#include "../modelos/mistral5_nano.h"
#include "auxiliares_m5.h"
#include "moe_latente_m16.h"
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/** Grade padrão de CTAs persistentes (80 = 2 CTAs/CU em 40 CUs) para triagem e refino da `lm_head`. */
inline constexpr uint32_t M5_CABECA_BLOCOS = 80u;
/** Colunas do estado oculto cujos pesos entram exatos (INT8) na triagem. */
inline constexpr uint32_t M5_CABECA_EXATAS = uint32_t(dimensoes_mistral5::CABECA_EXATAS);
/** Linhas do vocabulário por bloco do plano (`3,5 KiB` contíguos, atendidos por uma onda). */
inline constexpr uint32_t M5_CABECA_LINHAS_BLOCO = 8u;
/** Número total de blocos do plano (`262144 / 8 = 32768`). */
inline constexpr uint32_t M5_CABECA_BLOCOS_PLANO = uint32_t(dimensoes_mistral5::VOCABULARIO) / M5_CABECA_LINHAS_BLOCO;
/** Leituras de 16 B de sinais por via em cada bloco (8 linhas × 96 colunas); mais uma traz os pesos exatos. */
inline constexpr uint32_t M5_CABECA_LEITURAS = 6u;
/** Bytes do plano: sinais mais as colunas exatas. */
inline constexpr uint64_t M5_CABECA_BYTES_PLANO = uint64_t(M5_CABECA_BLOCOS_PLANO) * (M5_CABECA_LEITURAS + 1u) * 512u;
/** Largura estatística padrão z (em desvios padrão) da janela de triagem. */
inline constexpr float M5_CABECA_Z_PADRAO = 12.0f;

/**
 * Janela da triagem dos rascunhos do MTP. O estado do MTP é menos concentrado que o do tronco, e a janela padrão deixaria
 * milhares de linhas para o refino; perder a melhor linha aqui só custaria um rascunho, que a cabeça principal confere.
 */
inline constexpr float M5_CABECA_Z_RASCUNHO = 6.0f;

/** Fragmento WMMA de 16 BF16 (bits) por lane para operando A/B em wave32. */
using v16i16_m5 = short __attribute__((ext_vector_type(16)));
/** Acumulador FP32 de 8 elementos por lane do WMMA 16×16×16 wave32. */
using v8f32_m5 = float __attribute__((ext_vector_type(8)));

/** Parâmetros estatísticos por linha do vocabulário, fora das colunas exatas: `{s*h, s*mu, s*rho, kappa/(1-kappa)}`. */
struct ParLinhaM5 {
    float s_h;
    float s_mu;
    float s_rho;
    float kappa;
};

/** Colunas que a triagem soma com o peso INT8 exato. */
struct ColunasCabecaM5 {
    uint16_t lista[M5_CABECA_EXATAS];                                ///< índices, em ordem crescente
    uint32_t mapa[uint32_t(dimensoes_mistral5::OCULTO) / 32u];       ///< bit `c % 32` da palavra `c / 32` = coluna `c` é exata
};

/** Resultado parcial por bloco na redução do refino (valor FP32, índice do token e sinalizador não-finito). */
struct ParcialCabecaM5 {
    float valor;
    int32_t id;
    int32_t nfin;
};

/**
 * Converte um `float` IEEE-754 em chave `int32_t` estritamente crescente (`-0.0 == +0.0`).
 *
 * @param v valor FP32
 * @return int32_t chave ordenável (valores `NaN` mapeiam para `INT32_MAX`, nunca sendo podados)
 */
__device__ __forceinline__ int32_t chave_ord_f32_m5(float v) {
    if (isnan(v)) return INT32_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    const uint32_t k = (u & 0x80000000u) ? (0x80000000u - (u & 0x7FFFFFFFu)) : (u | 0x80000000u);
    return int32_t(k ^ 0x80000000u);
}

/**
 * Posição, na palavra de 32 bits, do sinal do elemento `e` (`0..31`).
 *
 * @param e elemento dentro do grupo de 32
 * @return uint32_t bit
 * @llmdoc O par FP16 `j` fica nos bits `j` e `j + 16`: um deslocamento põe os dois nos bits de sinal do par.
 */
__device__ __forceinline__ uint32_t bit_sinal_plano_m5(uint32_t e) { return (e >> 1) + 16u * (e & 1u); }

/**
 * Soma 32 ativações FP16 com os sinais de uma palavra do plano (`1` = negativo).
 *
 * @param w 32 sinais na ordem de `bit_sinal_plano_m5`
 * @param x pares FP16 dos 32 elementos
 * @param acc acumulador
 * @return float `acc + soma(sinal * x)`
 */
__device__ __forceinline__ float dot32_sinais_m5(uint32_t w, const uint4 (&x)[4], float acc) {
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t xs[4] = {x[q].x, x[q].y, x[q].z, x[q].w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t uns = ((w << (15u - (q * 4u + j))) & 0x80008000u) | 0x3C003C00u;
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2_m5, uns), __builtin_bit_cast(meio2_m5, xs[j]), acc, false);
        }
    }
    return acc;
}

/**
 * Soma um valor entre as 32 vias da onda.
 *
 * @param v parcela da via
 * @return float soma, igual em todas as vias
 */
__device__ __forceinline__ float somar_onda_m5(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

/**
 * Empacota a `lm_head` (`[262144, 3072]`, INT8 ou BF16) no plano `[32768 blocos][7 leituras][32 × uint4]` (6 de sinais, 1 com os
 * pesos INT8 das colunas exatas) e calcula `ParLinhaM5[262144]`.
 *
 * @tparam BF16 pesos em BF16; falso para INT8
 * @param pesos matriz `[262144, 3072]`
 * @param escala_f32 escalas por linha `float[262144]`: lidas com INT8; com BF16, gravadas aqui (`max |w| / 127`)
 * @param colunas colunas exatas
 * @param vocab número de linhas do vocabulário (`262144`)
 * @param plano destino (`M5_CABECA_BYTES_PLANO`)
 * @param par destino `ParLinhaM5[262144]` (`4 MiB`)
 * @return void
 * @llmdoc Grid: `(vocab / 4)`, Block: `(128)` (4 waves por CTA, 1 wave por linha do vocabulário), `0 B/lane` spill. O passo
 *   `h = média(|q|)` é o de mínimos quadrados, então o resíduo não tem correlação com o plano; `kappa` corrige a parte do resíduo
 *   que acompanha o próprio peso. As estatísticas ignoram as colunas exatas. Os pesos BF16 entram divididos pela escala da linha, e
 *   só os das colunas exatas são arredondados para INT8, um erro bem abaixo da janela.
 */
template <bool BF16>
__global__ __launch_bounds__(128, 4)
void mistral5_empacotar_planos_cabeca_m16(
    const void* __restrict__ pesos,
    float* __restrict__ escala_f32,
    const ColunasCabecaM5* __restrict__ colunas,
    uint32_t vocab,
    uint32_t* __restrict__ plano,
    ParLinhaM5* __restrict__ par
) {
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr float RESTO = float(K - M5_CABECA_EXATAS);
    static_assert(K == 3u * 1024u, "each lane packs three words of 32 signs per row");

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t linha = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (linha >= vocab) return;
    const int8_t* w_i8 = static_cast<const int8_t*>(pesos) + (BF16 ? 0ull : uint64_t(linha) * K);
    const uint16_t* w_bf16 = static_cast<const uint16_t*>(pesos) + (BF16 ? uint64_t(linha) * K : 0ull);

    // A via cuida das colunas `(32 p + lane) * 32 + 0..31`, p = 0..2.
    uint32_t exata[3];
    #pragma unroll
    for (uint32_t p = 0u; p < 3u; ++p) exata[p] = colunas->mapa[p * 32u + lane];
    float inv_escala = 1.0f;
    if constexpr (BF16) {
        float maior = 0.0f;
        for (uint32_t p = 0u; p < 3u; ++p) {
            for (uint32_t e = 0u; e < 32u; ++e) maior = fmaxf(maior, fabsf(bf16_para_f32(w_bf16[(p * 32u + lane) * 32u + e])));
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) maior = fmaxf(maior, __shfl_xor(maior, off, 32));
        const float s = (maior > 0.0f) ? (maior / 127.0f) : 1.0f;
        inv_escala = 1.0f / s;
        if (lane == 0u) escala_f32[linha] = s;
        __syncthreads();                                   // a via 0 relê a escala no fim
    }
    auto peso_coluna = [&](uint32_t c) {
        if constexpr (BF16) return bf16_para_f32(w_bf16[c]) * inv_escala;
        else return float(w_i8[c]);
    };
    auto peso = [&](uint32_t p, uint32_t e) { return peso_coluna((p * 32u + lane) * 32u + e); };

    uint32_t* bloco = plano + uint64_t(linha / M5_CABECA_LINHAS_BLOCO) * ((M5_CABECA_LEITURAS + 1u) * 128u);
    const uint32_t r = linha % M5_CABECA_LINHAS_BLOCO;
    float soma_q = 0.0f, soma_abs = 0.0f, soma_sinal = 0.0f, soma_q2 = 0.0f;
    for (uint32_t p = 0u; p < 3u; ++p) {
        uint32_t sinais = 0u;
        for (uint32_t e = 0u; e < 32u; ++e) {
            if ((exata[p] >> e) & 1u) continue;
            const float q = peso(p, e);
            sinais |= uint32_t(q < 0.0f) << bit_sinal_plano_m5(e);
            soma_q += q;
            soma_abs += fabsf(q);
            soma_sinal += (q < 0.0f) ? -1.0f : 1.0f;
            soma_q2 = fmaf(q, q, soma_q2);
        }
        const uint32_t i = r * 3u + p;                      // palavra da via dentro do bloco
        bloco[((i >> 2) * 32u + lane) * 4u + (i & 3u)] = sinais;
    }
    int8_t* exatos = reinterpret_cast<int8_t*>(bloco + M5_CABECA_LEITURAS * 128u) + r * M5_CABECA_EXATAS;
    #pragma unroll
    for (uint32_t c = lane; c < M5_CABECA_EXATAS; c += 32u) exatos[c] = int8_t(rintf(peso_coluna(colunas->lista[c])));

    soma_q = somar_onda_m5(soma_q);
    soma_abs = somar_onda_m5(soma_abs);
    soma_sinal = somar_onda_m5(soma_sinal);
    soma_q2 = somar_onda_m5(soma_q2);
    if (lane == 0u) {
        const float s = escala_f32[linha];
        const float h = soma_abs / RESTO;
        const float mu = (soma_q - h * soma_sinal) / RESTO;
        const float var = fmaxf(0.0f, soma_q2 / RESTO - h * h - mu * mu);
        const bool vazia = !(soma_q2 > 0.0f);
        const float kappa = vazia ? 0.0f : fminf(var * RESTO / soma_q2, 0.5f);
        par[linha] = vazia ? ParLinhaM5{0.0f, 0.0f, 0.0f, 0.0f} : ParLinhaM5{s * h, s * mu, s * sqrtf(var), kappa / (1.0f - kappa)};
    }
}

/**
 * Triagem da `lm_head` pelo plano de 1 bit e pelas colunas exatas para `TM = 1` ou `4` tokens.
 *
 * @tparam TM número máximo de tokens simultâneos (`1` ou `4`)
 * @param plano sinais e colunas exatas (`mistral5_empacotar_planos_cabeca_m16`)
 * @param par parâmetros estatísticos `ParLinhaM5[262144]`
 * @param escalas `[262144]` FP32 escala INT8 por linha
 * @param colunas colunas exatas
 * @param x ativação BF16 direta `[tokens, 3072]`
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @param z largura estatística em desvios padrão (`M5_CABECA_Z_PADRAO`)
 * @param linhas donos dos tokens; com temperatura, estimativa e cota viram pontuação do sorteio (`logit / T` mais o ruído do token)
 * @param sup saída `[TM, 262144]` cota superior da pontuação de cada linha
 * @param melhor saída `[TM]` linha de maior estimativa: chave ordenável nos 32 bits altos, `~linha` nos baixos (`0` antes do
 *   primeiro passo, reiniciada pelo refino)
 * @param nfin_flag saída `[TM]` `1` se qualquer elemento de `x[m]` for não-finito (reiniciado pelo refino)
 * @param x_f16_out saída `[TM, 1536]` pares FP16 de `x` gravados pelo bloco 0 para o refino INT8 exato
 * @return void
 * @llmdoc Grid: `(80)`, Block: `(256)` (`8` waves32 = `640` waves persistentes). Cada onda atende blocos de 8 linhas (`3,5 KiB`
 *   contíguos) com dois blocos em voo, em registradores alternados por nome. `0 B/lane` spill.
 */
template <int TM>
__global__ __launch_bounds__(256, 4)
void mistral5_cabeca_triagem_m16(
    const uint32_t* __restrict__ plano,
    const ParLinhaM5* __restrict__ par,
    const float* __restrict__ escalas,
    const ColunasCabecaM5* __restrict__ colunas,
    const uint16_t* __restrict__ x,
    uint32_t tokens,
    float z,
    amostragem::LinhasSorteio linhas,
    float* __restrict__ sup,
    unsigned long long* __restrict__ melhor,
    int32_t* __restrict__ nfin_flag,
    uint32_t* __restrict__ x_f16_out
) {
    static_assert(TM == 1 || TM == 4, "mistral5_cabeca_triagem_m16: TM must be 1 or 4");
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t LB = M5_CABECA_LINHAS_BLOCO;
    static_assert(LB * 4u == 32u && M5_CABECA_EXATAS == 64u, "four lanes own each row of a block and its exact columns");

    alignas(16) __shared__ uint32_t lds_x[TM][K / 2u];     // zero nas colunas exatas
    alignas(16) __shared__ uint16_t lds_exato[TM][M5_CABECA_EXATAS];
    __shared__ float lds_red[TM][2][8];
    __shared__ int32_t lds_chave[TM][8];
    __shared__ uint32_t lds_linha[TM][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda_local = tid >> 5;
    const uint32_t onda = blockIdx.x * 8u + onda_local;
    const uint32_t ondas = gridDim.x * 8u;

    // Dois blocos de pesos em voo; bloco além do fim relê o último e não é usado.
    struct BlocoPlano {
        uint4 w[M5_CABECA_LEITURAS + 1u];
        uint4 p;
        float s;
    };
    const uint32_t r_via = lane >> 2;                      // linha do bloco e token cuja saída esta via grava
    const uint32_t m_via = lane & 3u;
    auto pedir = [&](uint32_t b_pedido, BlocoPlano& f) __attribute__((always_inline)) {
        const uint32_t b = (b_pedido < M5_CABECA_BLOCOS_PLANO) ? b_pedido : (M5_CABECA_BLOCOS_PLANO - 1u);
        const uint4* src = reinterpret_cast<const uint4*>(plano) + uint64_t(b) * ((M5_CABECA_LEITURAS + 1u) * 32u) + lane;
        #pragma unroll
        for (uint32_t i = 0u; i <= M5_CABECA_LEITURAS; ++i) f.w[i] = carregar_peso_nt(src + i * 32u);
        f.p = reinterpret_cast<const uint4*>(par)[b * LB + r_via];
        f.s = escalas[b * LB + r_via];
    };
    BlocoPlano fa, fb;
    pedir(onda, fa);

    // Prólogo: detector de não-finitos, Σx e ‖x‖ sem as colunas exatas e x em FP16 na LDS; o bloco 0 publica x inteiro para o
    // refino exato.
    uint32_t cru[TM][6], cru_exato[TM], fora[6];
    const uint32_t coluna_exata = colunas->lista[tid % M5_CABECA_EXATAS];
    #pragma unroll
    for (uint32_t p = 0u; p < 6u; ++p) {
        const uint32_t par_x = tid + p * 256u;
        const uint32_t bits = colunas->mapa[par_x >> 4] >> ((par_x & 15u) * 2u);
        fora[p] = ((bits & 1u) ? 0u : 0x0000FFFFu) | ((bits & 2u) ? 0u : 0xFFFF0000u);
    }
    #pragma unroll
    for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
        const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + uint64_t((m < tokens) ? m : 0u) * K) + tid;
        #pragma unroll
        for (uint32_t p = 0u; p < 6u; ++p) cru[m][p] = xm[p * 256u];
        cru_exato[m] = palavra_bf16_m5(x + uint64_t((m < tokens) ? m : 0u) * K, coluna_exata);
    }
    pedir(onda + ondas, fb);
    #pragma unroll
    for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
        float sm = 0.0f, qm = 0.0f;
        bool finito = true;
        #pragma unroll
        for (uint32_t p = 0u; p < 6u; ++p) {
            const uint32_t w = cru[m][p];
            finito = finito && isfinite(__uint_as_float(w << 16)) && isfinite(__uint_as_float(w & 0xFFFF0000u));
            const float a = __uint_as_float((w & fora[p]) << 16);
            const float b = __uint_as_float(w & fora[p] & 0xFFFF0000u);
            sm += a + b;
            qm = fmaf(a, a, fmaf(b, b, qm));
            const uint32_t f16 = par_bf16_para_par_f16(w);
            lds_x[m][par_lds_gemv_m5(tid + p * 256u)] = f16 & fora[p];
            if (blockIdx.x == 0u && m < tokens) x_f16_out[uint64_t(m) * (K / 2u) + tid + p * 256u] = f16;
        }
        if (tid < M5_CABECA_EXATAS) {
            const uint32_t v = (cru_exato[m] >> ((coluna_exata & 1u) * 16u)) & 0xFFFFu;
            lds_exato[m][tid] = uint16_t(par_bf16_para_par_f16(v));
        }
        sm = somar_onda_m5(sm);
        qm = somar_onda_m5(qm);
        if (lane == 0u) {
            lds_red[m][0][onda_local] = sm;
            lds_red[m][1][onda_local] = qm;
        }
        if (!finito && m < tokens) atomicOr(&nfin_flag[m], 1);
    }
    barreira_lds_m5();
    float soma_x = 0.0f, norma_x = 0.0f;                    // do token `m_via`
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        soma_x += lds_red[m_via % uint32_t(TM)][0][w];
        norma_x += lds_red[m_via % uint32_t(TM)][1][w];
    }
    norma_x = sqrtf(norma_x);

    uint32_t lds_q[4];
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) lds_q[q] = lane * 16u + ((q + (lane >> 1)) & 3u) * 4u;
    auto ler_x = [&](uint32_t m, uint32_t p, uint4 (&v)[4]) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) v[q] = *reinterpret_cast<const uint4*>(&lds_x[m][p * 512u + lds_q[q]]);
    };
    uint4 xr[3][4];                                        // com 1 token, x fica em registrador para todos os blocos
    if constexpr (TM == 1) {
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) ler_x(0u, p, xr[p]);
    }
    auto ler_exatas = [&](uint32_t m, uint4 (&v)[2]) __attribute__((always_inline)) {
        const uint4* src = reinterpret_cast<const uint4*>(&lds_exato[m][(lane & 3u) * 16u]);
        v[0] = src[0];
        v[1] = src[1];
    };
    uint4 xe[2];                                           // ativações das 16 colunas exatas desta via
    if constexpr (TM == 1) ler_exatas(0u, xe);

    const amostragem::SorteioDaLinha sorteio = linhas.sorteio((m_via < tokens) ? m_via : 0u);
    float melhor_est = -INFINITY;
    uint32_t melhor_linha = 0u;
    auto processar = [&](uint32_t b, const BlocoPlano& f) __attribute__((always_inline)) {
        float acc[LB][TM];
        #pragma unroll
        for (uint32_t r = 0u; r < LB; ++r) {
            #pragma unroll
            for (uint32_t m = 0u; m < uint32_t(TM); ++m) acc[r][m] = 0.0f;
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 3u; ++p) {
            #pragma unroll
            for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
                if (m < tokens) {
                    uint4 xl[4];
                    if constexpr (TM > 1) ler_x(m, p, xl);
                    const uint4 (&v)[4] = (TM == 1) ? xr[p] : xl;
                    #pragma unroll
                    for (uint32_t r = 0u; r < LB; ++r) {
                        const uint4& w4 = f.w[(r * 3u + p) >> 2];
                        const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
                        uint32_t w = ws[(r * 3u + p) & 3u];
                        // Com 4 tokens, refazer as máscaras de sinal a cada um: guardadas, não caberiam em registrador.
                        if constexpr (TM > 1) asm volatile("" : "+v"(w));
                        acc[r][m] = fixar_vgpr_m5(dot32_sinais_m5(w, v, acc[r][m]));
                    }
                }
            }
        }
        float a = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < LB; ++r) {
            #pragma unroll
            for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
                if (m < tokens) {
                    const float s = somar_onda_m5(acc[r][m]);
                    if (lane == r * 4u + m) a = s;
                }
            }
        }
        float exato = 0.0f;
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(TM); ++m) {
            if constexpr (TM > 1) ler_exatas(m, xe);
            float s = dot16_int8_f16_fast(f.w[M5_CABECA_LEITURAS], xe);
            s += __shfl_xor(s, 1, 32);
            s += __shfl_xor(s, 2, 32);
            if (m_via == m) exato = s;
        }
        if (m_via < tokens) {
            const ParLinhaM5 pl = __builtin_bit_cast(ParLinhaM5, f.p);
            const uint32_t linha = b * LB + r_via;
            const float bruto = fmaf(pl.s_h, a, pl.s_mu * soma_x);
            const float logit = fmaf(f.s, exato, fmaf(pl.kappa, fmaxf(bruto, 0.0f), bruto));
            const float ruido = amostragem::ruido_sorteio(sorteio, linha);
            const float est = amostragem::pontos_sorteio(sorteio, logit, ruido);
            sup[uint64_t(m_via) * uint32_t(dimensoes_mistral5::VOCABULARIO) + linha] =
                amostragem::pontos_sorteio(sorteio, fmaf(z * pl.s_rho, norma_x, logit), ruido);
            const bool troca = est > melhor_est;
            melhor_est = troca ? est : melhor_est;
            melhor_linha = troca ? linha : melhor_linha;
        }
    };
    for (uint32_t b = onda; b < M5_CABECA_BLOCOS_PLANO; b += 2u * ondas) {
        processar(b, fa);
        pedir(b + 2u * ondas, fa);
        if (b + ondas >= M5_CABECA_BLOCOS_PLANO) break;
        processar(b + ondas, fb);
        pedir(b + 3u * ondas, fb);
    }

    // Maior estimativa da onda, do grupo e do lançamento; no empate, a menor linha.
    int32_t chave = (m_via < tokens) ? chave_ord_f32_m5(melhor_est) : INT32_MIN;
    #pragma unroll
    for (uint32_t off = 4u; off < 32u; off <<= 1) {
        const int32_t c2 = __shfl_xor(chave, int(off), 32);
        const uint32_t l2 = uint32_t(__shfl_xor(int(melhor_linha), int(off), 32));
        const bool troca = c2 > chave || (c2 == chave && l2 < melhor_linha);
        chave = troca ? c2 : chave;
        melhor_linha = troca ? l2 : melhor_linha;
    }
    if (lane < uint32_t(TM)) {
        lds_chave[lane][onda_local] = chave;
        lds_linha[lane][onda_local] = melhor_linha;
    }
    barreira_lds_m5();
    if (tid < tokens) {
        unsigned long long v = 0ull;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const unsigned long long c = ((unsigned long long)(uint32_t(lds_chave[tid][w]) ^ 0x80000000u) << 32) |
                                         (unsigned long long)(~lds_linha[tid][w]);
            v = (c > v) ? c : v;
        }
        atomicMax(&melhor[tid], v);
    }
}

/**
 * Refino exato das linhas sobreviventes da triagem + redução final de argmax.
 *
 * @tparam TM número máximo de tokens simultâneos (`1` ou `4`)
 * @tparam BF16 pesos em BF16; falso para INT8
 * @param lm matriz `[262144, 3072]` da `lm_head`
 * @param lm_esc escalas `float[262144]` (só com INT8)
 * @param x_dados ativação `[TM, 3072]`: em FP16, gravada por `mistral5_cabeca_triagem_m16`, com INT8; a original em BF16 com BF16
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @param linhas donos dos tokens, os mesmos da triagem
 * @param sup cotas superiores por linha `[TM, 262144]`
 * @param melhor linha de maior estimativa por token `[TM]` (reiniciada em `0` pelo último bloco)
 * @param nfin_flag detector de não-finito da entrada `[TM]` (reiniciado em `0` pelo último bloco)
 * @param parcial scratch `[M5_CABECA_BLOCOS * TM]`
 * @param ticket contador atômico `[1]` (reiniciado em `0` pelo último bloco)
 * @param token_out saída final `[TM]` int32 (`-1` em qualquer valor não-finito)
 * @return void
 * @llmdoc Grid: `(80)`, Block: `(256)` (`8` waves32). Todo grupo refaz a linha de maior estimativa de cada token: o logit exato
 *   dela é um limite inferior verdadeiro do máximo e serve de corte. As linhas são repartidas intercaladas entre as ondas,
 *   porque os tokens frequentes são vizinhos. Mesma conta e mesma redução de `mistral5_gemv_lm_head_int8_m16` ou
 *   `mistral5_gemv_bf16_m16` (`δ = 0` bit-exato nas linhas refinadas), `0 B/lane` spill.
 */
template <int TM, bool BF16>
__global__ __launch_bounds__(256, 4)
void mistral5_cabeca_refino_m16(
    const void* __restrict__ lm,
    const float* __restrict__ lm_esc,
    const void* __restrict__ x_dados,
    uint32_t tokens,
    amostragem::LinhasSorteio linhas,
    const float* __restrict__ sup,
    unsigned long long* __restrict__ melhor,
    int32_t* __restrict__ nfin_flag,
    ParcialCabecaM5* __restrict__ parcial,
    unsigned int* __restrict__ ticket,
    int32_t* __restrict__ token_out
) {
    static_assert(TM == 1 || TM == 4, "mistral5_cabeca_refino_m16: TM must be 1 or 4");
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t V = uint32_t(dimensoes_mistral5::VOCABULARIO);
    constexpr uint32_t PASSOS = (K >> 4) / 32u;            // 6 blocos de 16 colunas por via (12 de 8 com BF16)
    constexpr uint32_t PASSOS_BF16 = 2u * PASSOS;
    constexpr uint32_t LINHAS_VIA = V / 32u;               // cada via olha uma faixa contígua do vocabulário
    constexpr uint32_t VOLTAS = (LINHAS_VIA + M5_CABECA_BLOCOS * 8u - 1u) / (M5_CABECA_BLOCOS * 8u);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda_local = tid >> 5;
    const uint32_t onda = blockIdx.x * 8u + onda_local;

    __shared__ float lds_corte[TM];
    __shared__ float lds_val[8 * TM];
    __shared__ int32_t lds_id[8 * TM];
    __shared__ int32_t lds_nfin[8 * TM];
    __shared__ bool s_ultimo;

    int32_t nfin_m[TM];
    float best_val[TM];
    int32_t best_id[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        nfin_m[m] = (uint32_t(m) < tokens)
            ? __hip_atomic_load(&nfin_flag[m], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
            : 0;
        best_val[m] = -INFINITY;
        best_id[m] = 0;
    }

    // Com 1 token, x fica em registrador; com 4 não caberia e fica na LDS.
    alignas(16) __shared__ uint4 lds_x[(TM > 1) ? TM * int(K / 8u) : 1];
    uint4 xs[PASSOS][2];                                   // com BF16, `xs[p / 6][...]` guarda os blocos de 8 em sequência
    if constexpr (TM == 1) {
        const uint4* xm = static_cast<const uint4*>(x_dados) + (BF16 ? lane : lane * 2u);
        #pragma unroll
        for (uint32_t p = 0u; p < PASSOS; ++p) {
            xs[p][0] = xm[p * 64u];
            xs[p][1] = xm[p * 64u + (BF16 ? 32u : 1u)];
        }
    } else {
        const uint4* xm = static_cast<const uint4*>(x_dados);
        for (uint32_t i = tid; i < tokens * (K / 8u); i += 256u) lds_x[i] = xm[i];
        __syncthreads();
    }
    // Logits exatos de uma linha, um por token (0 além de `tokens`).
    auto logits_exatos = [&](uint32_t linha) __attribute__((always_inline)) {
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (BF16) {
            const uint4* wl = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(lm) + uint64_t(linha) * K) + lane;
            uint4 w[PASSOS_BF16];
            #pragma unroll
            for (uint32_t p = 0u; p < PASSOS_BF16; ++p) w[p] = carregar_peso_nt(wl + p * 32u);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (uint32_t(m) < tokens) {
                    #pragma unroll
                    for (uint32_t p = 0u; p < PASSOS_BF16; ++p) {
                        const uint4 xv = (TM == 1) ? xs[p >> 1][p & 1u] : lds_x[(TM > 1) ? uint32_t(m) * (K / 8u) + p * 32u + lane : 0u];
                        const uint32_t ww[4] = {w[p].x, w[p].y, w[p].z, w[p].w}, xw[4] = {xv.x, xv.y, xv.z, xv.w};
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            a[m] = fmaf(__uint_as_float(ww[q] << 16), __uint_as_float(xw[q] << 16), a[m]);
                            a[m] = fmaf(__uint_as_float(ww[q] & 0xFFFF0000u), __uint_as_float(xw[q] & 0xFFFF0000u), a[m]);
                        }
                    }
                    a[m] = somar_onda_m5(a[m]);
                }
            }
            return make_float4(a[0], a[1], a[2], a[3]);
        }
        const int8_t* wl = static_cast<const int8_t*>(lm) + uint64_t(linha) * K + lane * 16u;
        uint4 w[PASSOS];
        #pragma unroll
        for (uint32_t p = 0u; p < PASSOS; ++p) w[p] = carregar_peso_nt(wl + p * 512u);
        const float es = lm_esc[linha];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (uint32_t(m) < tokens) {
                #pragma unroll
                for (uint32_t p = 0u; p < PASSOS; ++p) {
                    if constexpr (TM == 1) a[m] += dot16_int8_f16_fast(w[p], xs[p]);
                    else a[m] += dot16_int8_f16_fast(w[p], lds_x + uint32_t(m) * (K / 8u) + p * 64u + lane * 2u);
                }
                a[m] = somar_onda_m5(a[m]) * es;
            }
        }
        return make_float4(a[0], a[1], a[2], a[3]);
    };
    // Pontuação do sorteio de uma linha, um valor por token: cada via faz a do seu token e a onda junta as quatro.
    const uint32_t m_via = lane & 3u;
    const amostragem::SorteioDaLinha sorteio = linhas.sorteio((m_via < tokens) ? m_via : 0u);
    auto refinar = [&](uint32_t linha) __attribute__((always_inline)) {
        const float4 e = logits_exatos(linha);
        if (linhas.pedidos == 0u) return e;
        const float exatos[4] = {e.x, e.y, e.z, e.w};
        const float p = amostragem::pontos_sorteio(sorteio, exatos[m_via], amostragem::ruido_sorteio(sorteio, linha));
        auto da_via = [&](uint32_t v) __attribute__((always_inline)) {
            return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(p), v));
        };
        return make_float4(da_via(0u), da_via(1u), da_via(2u), da_via(3u));
    };

    // Corte de cada token: pontuação exata da linha de maior estimativa, refeito por uma onda de cada grupo.
    if (onda_local < uint32_t(TM)) {
        const unsigned long long v = __hip_atomic_load(&melhor[(onda_local < tokens) ? onda_local : 0u], __ATOMIC_RELAXED,
                                                       __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t linha = ~uint32_t(v) & (V - 1u);
        const float4 e = refinar(linha);
        const float exatos[4] = {e.x, e.y, e.z, e.w};
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (uint32_t(m) == onda_local && uint32_t(m) < tokens) {
                const bool finito = isfinite(exatos[m]) && nfin_m[m] == 0;
                nfin_m[m] = finito ? 0 : 1;
                best_val[m] = finito ? exatos[m] : -INFINITY;
                best_id[m] = int32_t(linha);
                if (lane == 0u) lds_corte[m] = finito ? exatos[m] : INFINITY;
            }
        }
    }
    __syncthreads();
    int32_t limiar[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) limiar[m] = (uint32_t(m) < tokens) ? chave_ord_f32_m5(lds_corte[m]) : INT32_MAX;

    uint32_t mascaras[VOLTAS];
    {
        float cotas[VOLTAS][TM];
        #pragma unroll
        for (uint32_t i = 0u; i < VOLTAS; ++i) {
            const uint32_t desl = onda + i * (M5_CABECA_BLOCOS * 8u);
            const uint32_t linha = lane * LINHAS_VIA + ((desl < LINHAS_VIA) ? desl : 0u);
            #pragma unroll
            for (int m = 0; m < TM; ++m) cotas[i][m] = sup[uint64_t((uint32_t(m) < tokens) ? m : 0) * V + linha];
        }
        #pragma unroll
        for (uint32_t i = 0u; i < VOLTAS; ++i) {
            bool vivo = false;
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                vivo |= uint32_t(m) < tokens && nfin_m[m] == 0 && chave_ord_f32_m5(cotas[i][m]) >= limiar[m];
            }
            mascaras[i] = uint32_t(__ballot(vivo && onda + i * (M5_CABECA_BLOCOS * 8u) < LINHAS_VIA));
        }
    }
    #pragma unroll 1
    for (uint32_t i = 0u; i < VOLTAS; ++i) {
        uint32_t mascara = mascaras[i];
        while (mascara) {
            const uint32_t bit = uint32_t(__builtin_ctz(mascara));
            mascara &= (mascara - 1u);
            const uint32_t linha = bit * LINHAS_VIA + onda + i * (M5_CABECA_BLOCOS * 8u);
            const float4 e = refinar(linha);
            const float exatos[4] = {e.x, e.y, e.z, e.w};
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const bool maior = exatos[m] > best_val[m] || (exatos[m] == best_val[m] && int32_t(linha) < best_id[m]);
                const bool finito = isfinite(exatos[m]);
                nfin_m[m] = (finito || uint32_t(m) >= tokens) ? nfin_m[m] : 1;
                best_id[m] = (finito && maior) ? int32_t(linha) : best_id[m];
                best_val[m] = (finito && maior) ? exatos[m] : best_val[m];
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            lds_val[onda_local * TM + m] = best_val[m];
            lds_id[onda_local * TM + m] = best_id[m];
            lds_nfin[onda_local * TM + m] = nfin_m[m];
        }
    }
    __syncthreads();

    if (tid < tokens) {
        float fv = -INFINITY;
        int32_t fi = 0;
        int32_t fn = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            fn |= lds_nfin[w * TM + tid];
            const float vw = lds_val[w * TM + tid];
            const int32_t iw = lds_id[w * TM + tid];
            if (vw > fv || (vw == fv && iw < fi)) {
                fv = vw;
                fi = iw;
            }
        }
        parcial[blockIdx.x * TM + tid] = ParcialCabecaM5{fv, fi, fn};
    }

    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned int ant = atomicAdd(ticket, 1u);
        s_ultimo = (ant + 1u == gridDim.x);
    }
    __syncthreads();
    if (!s_ultimo) return;

    if (tid < tokens) {
        float fv = -INFINITY;
        int32_t fi = 0;
        int32_t fn = 0;
        for (uint32_t b = 0u; b < gridDim.x; ++b) {
            const ParcialCabecaM5* p = parcial + b * TM + tid;
            const int32_t nb = __hip_atomic_load(&p->nfin, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float vb = __uint_as_float(
                __hip_atomic_load(reinterpret_cast<const uint32_t*>(&p->valor), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            const int32_t ib = __hip_atomic_load(&p->id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            fn |= nb;
            if (vb > fv || (vb == fv && ib < fi)) {
                fv = vb;
                fi = ib;
            }
        }
        token_out[tid] = (fn != 0 || !isfinite(fv)) ? -1 : fi;
    }
    if (tid < uint32_t(TM)) {
        melhor[tid] = 0ull;
        nfin_flag[tid] = 0;
    }
    if (tid == 0u) *ticket = 0u;
}

}  // namespace megakernel::mistral5
