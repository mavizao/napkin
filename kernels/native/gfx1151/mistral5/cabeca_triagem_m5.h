/**
 * Triagem estatística 2-planos via WMMA 16×16×16 BF16→FP32 + refino INT8 exato (δ = 0) para a `lm_head` do
 * Mistral 5 Nano (`VOCABULARIO = 262.144`, `OCULTO = 3.072`, `--fast` INT8).
 *
 * Responsabilidades:
 * - empacotar na GPU uma única vez (na construção do executor) a matriz residente `output_lm_head_int8`
 *   (`[262144, 3072]`) no plano alto de nibbles `alto[262144, 1536]` (`384 MiB`, exatamente 50% da banda do INT8)
 *   e no vetor estatístico `ParLinhaM5[262144]` (`4 MiB`: `{s, s*mu, s*rho, kappa/(1-kappa)}`);
 * - executar `cabeca_triagem_wmma_m5<TM>` (`TM = 1` ou `4`) lendo apenas o plano alto via `v_wmma_f32_16x16x16_bf16_w32`
 *   com `0 B` de LDS de ativação e `0 B/lane` de spill, podando ~98–99% dos `16.384` tiles de 16 linhas;
 * - executar `cabeca_refino_int8_m5<TM>` exclusivamente nos tiles sobreviventes usando a mesma primitiva
 *   `dot16_int8_f16_fast` do caminho denso (`δ = 0` bit-exato nos tiles refinados), com redução inter-blocos por
 *   ticket atômico (zero lançamento adicional de argmax), reinício automático de `inf`/`nfin`/`ticket` para reuso
 *   em `hipGraph_t` e propagação fail-loud de sentinela `-1` em qualquer entrada ou logit não-finito.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Porta fiel da frente `cabeca_triagem_m16.h` do Flash-Next para as dimensões do Mistral 5 Nano (`K = 3072`,
 *   `V = 262144`). A janela `z = 6.0` (6σ) é uma poda estatística (não cota determinística de Cauchy-Schwarz),
 *   idêntica à usada em produção no Flash-Next (`δ = 0` bit-exato dentro dos tiles refinados; passe `triagem=nao` ou
 *   `NAPKIN_M5_TRIAGEM=0` para argmax denso INT8 sem poda). Compatível com captura integral em `hipGraphExec_t`
 *   (M=1, M=2..4 e MTP) sem nenhuma cópia D2H intermediária e com `0 B/lane` de spill em `gfx1151`.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

#include "../modelos/mistral5_nano.h"
#include "moe_latente_m16.h"
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/** Grade padrão de CTAs persistentes (80 = 2 CTAs/CU em 40 CUs) para triagem e refino da `lm_head`. */
inline constexpr uint32_t M5_CABECA_BLOCOS = 80u;
/** Quantidade de linhas do vocabulário por tile de triagem (compatível com WMMA 16×16×16). */
inline constexpr uint32_t M5_CABECA_TILE = 16u;
/** Número total de tiles do vocabulário Tekken v15 (`262144 / 16 = 16384`). */
inline constexpr uint32_t M5_CABECA_TILES = uint32_t(dimensoes_mistral5::VOCABULARIO) / M5_CABECA_TILE;
/** Largura estatística padrão z (em desvios padrão) da janela de triagem 2-planos. */
inline constexpr float M5_CABECA_Z_PADRAO = 6.0f;

/** Fragmento WMMA de 16 BF16 (bits) por lane para operando A/B em wave32. */
using v16i16_m5 = short __attribute__((ext_vector_type(16)));
/** Acumulador FP32 de 8 elementos por lane do WMMA 16×16×16 wave32. */
using v8f32_m5 = float __attribute__((ext_vector_type(8)));

/** Parâmetros estatísticos por linha do vocabulário: `{s, s*mu, s*rho, kappa/(1-kappa)}`. */
struct ParLinhaM5 {
    float s;
    float s_mu;
    float s_rho;
    float kappa;
};

/** Resultado parcial por bloco na redução do refino (valor FP32, índice do token e sinalizador não-finito). */
struct ParcialCabecaM5 {
    float valor;
    int32_t id;
    int32_t nfin;
};

/**
 * Converte um `float` IEEE-754 em chave `int32_t` estritamente crescente para `atomicMax` (`-0.0 == +0.0`).
 *
 * @param v valor FP32
 * @return int32_t chave ordenável (valores `NaN` mapeiam para `INT32_MAX`, nunca sendo podados)
 * @llmdoc `INT32_MIN` permanece estritamente menor que `-INFINITY`, servindo de sentinela de inicialização limpa.
 */
__device__ __forceinline__ int32_t chave_ord_f32_m5(float v) {
    if (isnan(v)) return INT32_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    const uint32_t k = (u & 0x80000000u) ? (0x80000000u - (u & 0x7FFFFFFFu)) : (u | 0x80000000u);
    return int32_t(k ^ 0x80000000u);
}

/**
 * Empacota 8 nibbles (`0..15`) na palavra de 32 bits esperada por `nibbles_alto_16_para_bf16_m5`.
 *
 * @param e0..e7 nibbles dos elementos `k+0 .. k+7`
 * @return uint32_t palavra empacotada (pares nos 16 bits baixos, ímpares nos 16 bits altos)
 */
__device__ __forceinline__ uint32_t empacotar_8_nibbles_m5(uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3,
                                                           uint32_t e4, uint32_t e5, uint32_t e6, uint32_t e7) {
    return (e0 & 0xFu) | ((e2 & 0xFu) << 4) | ((e4 & 0xFu) << 8) | ((e6 & 0xFu) << 12) |
           ((e1 & 0xFu) << 16) | ((e3 & 0xFu) << 20) | ((e5 & 0xFu) << 24) | ((e7 & 0xFu) << 28);
}

/**
 * Converte 16 nibbles do plano alto (`a in 0..15`) em 16 BF16 exatos representando `a - 8 in [-8, +7]`.
 *
 * @param w0 primeiros 8 nibbles (`k = 0..7`)
 * @param w1 próximos 8 nibbles (`k = 8..15`)
 * @return v16i16_m5 fragmento B pronto para `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`
 */
__device__ __forceinline__ v16i16_m5 nibbles_alto_16_para_bf16_m5(uint32_t w0, uint32_t w1) {
    uint32_t d[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t fa0 = __float_as_uint(__uint_as_float(0x4B000000u | ((w0 >> (4 * p)) & 0xFu)) - 8388616.0f);
        const uint32_t fa1 = __float_as_uint(__uint_as_float(0x4B000000u | ((w0 >> (16 + 4 * p)) & 0xFu)) - 8388616.0f);
        d[p] = __builtin_amdgcn_perm(fa1, fa0, 0x07060302u);
        const uint32_t fb0 = __float_as_uint(__uint_as_float(0x4B000000u | ((w1 >> (4 * p)) & 0xFu)) - 8388616.0f);
        const uint32_t fb1 = __float_as_uint(__uint_as_float(0x4B000000u | ((w1 >> (16 + 4 * p)) & 0xFu)) - 8388616.0f);
        d[4 + p] = __builtin_amdgcn_perm(fb1, fb0, 0x07060302u);
    }
    return __builtin_bit_cast(v16i16_m5, d);
}

/**
 * Lê 16 BF16 contíguos (`32 B`) como fragmento A do WMMA wave32.
 *
 * @param p ponteiro alinhado a 16 bytes
 * @return v16i16_m5 fragmento de 16 BF16
 */
__device__ __forceinline__ v16i16_m5 ler_fragmento_bf16_m5(const uint16_t* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 v0 = q[0];
    const uint4 v1 = q[1];
    uint32_t d[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    return __builtin_bit_cast(v16i16_m5, d);
}

/**
 * Empacota `output_lm_head_int8` (`[262144, 3072]`) no plano alto em leiaute contíguo por tile
 * `[16384 tiles][48 blocos K64][32 × uint4]` (`384 MiB`: leitura 100% coalescida de 512 B por wave32!) e calcula
 * `ParLinhaM5[262144]` (`4 MiB`).
 *
 * @param peso_int8 matriz `output_lm_head_int8.dados` (`int8_t[262144, 3072]`)
 * @param escala_f32 escalas por linha `float[262144]`
 * @param vocab número de linhas do vocabulário (`262144`)
 * @param alto destino plano alto tile-contíguo `uint8_t[16384 * 48 * 512]` (`384 MiB`)
 * @param par destino `ParLinhaM5[262144]` (`4 MiB`)
 * @return void
 * @llmdoc Grid: `(vocab / 4)`, Block: `(128)` (4 waves por CTA, 1 wave por linha do vocabulário), `0 B/lane` spill.
 */
__global__ __launch_bounds__(128, 4)
void mistral5_empacotar_planos_cabeca_m16(
    const int8_t* __restrict__ peso_int8,
    const float* __restrict__ escala_f32,
    uint32_t vocab,
    uint8_t* __restrict__ alto,
    ParLinhaM5* __restrict__ par
) {
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t GRUPOS = K / 32u;  // 96 grupos de 32 elementos
    constexpr uint32_t NBLOCOS64 = K / 64u;  // 48 blocos de 64 elementos
    static_assert(K % 64u == 0u, "OCULTO must be a multiple of 64 for tile-coalesced 2-plane triage");

    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t linha = blockIdx.x * 4u + wave;
    if (linha >= vocab) return;

    const uint32_t tile = linha >> 4;
    const uint32_t l16 = linha & 15u;
    const int8_t* src = peso_int8 + uint64_t(linha) * K;
    uint4* dst_tile_u4 = reinterpret_cast<uint4*>(alto) + uint64_t(tile) * uint64_t(NBLOCOS64) * 32ull;

    float soma_b = 0.0f;
    float soma_b2 = 0.0f;
    float soma_h = 0.0f;
    float soma_h2 = 0.0f;
    float soma_hb = 0.0f;

    for (uint32_t g = lane; g < GRUPOS; g += 32u) {
        const int8_t* sg = src + g * 32u;
        uint32_t wa[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ea[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int q = int(sg[j * 8 + u]);
                const uint32_t b = uint32_t(q & 15);
                const int a_cent = (q - int(b)) >> 4;  // [-8, +7]
                ea[u] = uint32_t(a_cent + 8);
                const float fb = float(b);
                const float fh = float(a_cent * 16);
                soma_b += fb;
                soma_b2 = fmaf(fb, fb, soma_b2);
                soma_h += fh;
                soma_h2 = fmaf(fh, fh, soma_h2);
                soma_hb = fmaf(fh, fb, soma_hb);
            }
            wa[j] = empacotar_8_nibbles_m5(ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7]);
        }
        const uint32_t g64 = g >> 1;
        const uint32_t metade_g = g & 1u;
        const uint32_t lane_dst = (metade_g << 4) | l16;
        dst_tile_u4[uint64_t(g64) * 32ull + lane_dst] = make_uint4(wa[0], wa[1], wa[2], wa[3]);
    }

    auto reduzir = [](float v) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
        return v;
    };
    soma_b = reduzir(soma_b);
    soma_b2 = reduzir(soma_b2);
    soma_h = reduzir(soma_h);
    soma_h2 = reduzir(soma_h2);
    soma_hb = reduzir(soma_hb);

    if (lane == 0u) {
        const float s = escala_f32[linha];
        const float inv_k = 1.0f / float(K);
        const float mu = soma_b * inv_k;
        const float var_b = fmaxf(0.0f, soma_b2 * inv_k - mu * mu);
        const float rho = sqrtf(var_b);
        const float cov_hb = soma_hb - mu * soma_h;
        const float kappa_bruto = (soma_h2 > 1e-6f) ? fmaxf(0.0f, cov_hb / soma_h2) : 0.0f;
        const float kappa_lim = fminf(kappa_bruto, 0.25f);
        const float kappa_ef = kappa_lim / (1.0f - kappa_lim);
        par[linha] = ParLinhaM5{s, s * mu, s * rho, kappa_ef};
    }
}

/**
 * Triagem 2-planos da `lm_head` via WMMA 16×16×16 BF16→FP32 para `TM = 1` ou `4` sem LDS de ativação.
 *
 * @tparam TM número máximo de tokens simultâneos (`1` ou `4`)
 * @param alto plano alto empacotado `[262144, 1536]` (`384 MiB`)
 * @param par parâmetros estatísticos `ParLinhaM5[262144]`
 * @param x ativação BF16 direta `[tokens, 3072]`
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @param z largura estatística em desvios padrão (`6.0f`)
 * @param sup saída `[TM, 16384]` maior cota superior por tile de 16 linhas
 * @param inf saída `[TM]` maior limite inferior (inicializado em `INT32_MIN` antes do 1º passo e reiniciado pelo refino)
 * @param nfin_flag saída `[TM]` `1` se qualquer elemento de `x[m]` for não-finito (reiniciado pelo refino)
 * @param x_f16_out saída `[TM, 1536]` pares FP16 de `x` gravados pelo bloco 0 para o refino INT8 exato
 * @return void
 * @llmdoc Grid: `(80)`, Block: `(256)` (`8` waves32 = `640` waves persistentes). Lê apenas o plano alto (metade da
 *   banda do INT8) com pré-carga K64, 0 B de LDS de ativação e `0 B/lane` spill.
 */
template <int TM>
__global__ __launch_bounds__(256, 4)
void mistral5_cabeca_triagem_wmma_m16(
    const uint8_t* __restrict__ alto,
    const ParLinhaM5* __restrict__ par,
    const uint16_t* __restrict__ x,
    uint32_t tokens,
    float z,
    float* __restrict__ sup,
    int32_t* __restrict__ inf,
    int32_t* __restrict__ nfin_flag,
    uint32_t* __restrict__ x_f16_out
) {
    static_assert(TM == 1 || TM == 4, "mistral5_cabeca_triagem_wmma_m16: TM must be 1 or 4");
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t NBLOCOS64 = K / 64u;  // 48 blocos de 64 elementos
    constexpr uint32_t M_PARES = (TM + 1) / 2;
    static_assert(K % 64u == 0u, "OCULTO must be a multiple of 64");

    __shared__ float s_soma[TM];
    __shared__ float s_norma[TM];
    __shared__ float s_red[2 * TM * 8];
    __shared__ int32_t inf_bloco[TM];
    __shared__ int32_t s_nfin[TM];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda_local = tid >> 5;
    if (tid < uint32_t(TM)) {
        inf_bloco[tid] = INT32_MIN;
        s_nfin[tid] = 0;
    }
    __syncthreads();

    // Prólogo: calcula Σx, ‖x‖ e detector de não-finitos; bloco 0 publica x em pares FP16 para o refino exato.
    for (uint32_t m = 0; m < tokens; ++m) {
        float sm = 0.0f;
        float qm = 0.0f;
        int nf = 0;
        const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + uint64_t(m) * K);
        uint32_t* ym = (blockIdx.x == 0u) ? (x_f16_out + uint64_t(m) * (K / 2u)) : nullptr;
        for (uint32_t i = tid; i < K / 2u; i += 256u) {
            const uint32_t par_bf = xm[i];
            const float a_bf = __uint_as_float(par_bf << 16);
            const float b_bf = __uint_as_float(par_bf & 0xFFFF0000u);
            if (!isfinite(a_bf) || !isfinite(b_bf)) nf = 1;
            if (ym != nullptr) ym[i] = par_bf16_para_par_f16(par_bf);
            sm += a_bf + b_bf;
            qm = fmaf(a_bf, a_bf, fmaf(b_bf, b_bf, qm));
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sm += __shfl_xor(sm, off, 32);
            qm += __shfl_xor(qm, off, 32);
        }
        if (lane == 0u) {
            s_red[(2u * m) * 8u + onda_local] = sm;
            s_red[(2u * m + 1u) * 8u + onda_local] = qm;
        }
        if (nf) atomicOr(&s_nfin[m], 1);
    }
    __syncthreads();
    if (tid < uint32_t(TM)) {
        if (tid < tokens) {
            float sa = 0.0f, qa = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sa += s_red[(2u * tid) * 8u + w];
                qa += s_red[(2u * tid + 1u) * 8u + w];
            }
            s_soma[tid] = sa;
            s_norma[tid] = sqrtf(qa);
            if (s_nfin[tid] != 0 && blockIdx.x == 0u) atomicOr(&nfin_flag[tid], 1);
        } else {
            s_soma[tid] = 0.0f;
            s_norma[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t l16 = lane & 15u;
    const uint32_t metade = lane >> 4;
    const uint32_t m_linha = (l16 < tokens) ? l16 : (tokens - 1u);
    const uint16_t* pa = x + uint64_t(m_linha) * K;

    float sm_reg[M_PARES];
    float nm_reg[M_PARES];
    float inf_reg[M_PARES];
    #pragma unroll
    for (uint32_t i = 0; i < M_PARES; ++i) {
        const uint32_t m = 2u * i + metade;
        const uint32_t m_safe = (m < uint32_t(TM)) ? m : 0u;
        sm_reg[i] = s_soma[m_safe];
        nm_reg[i] = s_norma[m_safe];
        inf_reg[i] = -INFINITY;
    }

    const uint32_t onda = blockIdx.x * 8u + onda_local;
    const uint32_t ondas = gridDim.x * 8u;
    // Cada onda começa num passo diferente: os ladrilhos distam 24 KiB, e sem o giro todas leriam os mesmos canais juntas.
    const uint32_t giro = onda & 7u;

    #pragma unroll 1
    for (uint32_t t0 = onda * 2u; t0 < M5_CABECA_TILES; t0 += ondas * 2u) {
        const uint32_t t_idx[2] = {t0, t0 + 1u};
        const bool ativa[2] = {true, (t0 + 1u) < M5_CABECA_TILES};
        const uint32_t t_safe1 = (t_idx[1] < M5_CABECA_TILES) ? t_idx[1] : (M5_CABECA_TILES - 1u);
        const uint32_t lin[2] = {
            t_idx[0] * M5_CABECA_TILE + l16,
            t_safe1 * M5_CABECA_TILE + l16
        };
        // Leiaute tile-contíguo: todas as 32 lanes leem 512 B contíguos por passo g64 (100% coalescido!)
        const uint4* ptr_a[2] = {
            reinterpret_cast<const uint4*>(alto) + uint64_t(t_idx[0]) * uint64_t(NBLOCOS64) * 32ull + lane,
            reinterpret_cast<const uint4*>(alto) + uint64_t(t_safe1) * uint64_t(NBLOCOS64) * 32ull + lane
        };
        uint4 w_prox[2] = {carregar_peso_nt(ptr_a[0] + giro * 32u), carregar_peso_nt(ptr_a[1] + giro * 32u)};

        v8f32_m5 acc[2] = {
            v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0},
            v8f32_m5{0, 0, 0, 0, 0, 0, 0, 0}
        };
        #pragma unroll 1
        for (uint32_t g64 = 0; g64 < NBLOCOS64; ++g64) {
            const uint4 wc[2] = {w_prox[0], w_prox[1]};
            if (g64 + 1u < NBLOCOS64) {
                const uint32_t off = girar_passo_m5<NBLOCOS64>(g64 + 1u, giro) * 32u;
                w_prox[0] = carregar_peso_nt(ptr_a[0] + off);
                w_prox[1] = carregar_peso_nt(ptr_a[1] + off);
            }
            uint4 w0[2], w1[2];
            #pragma unroll
            for (int tv = 0; tv < 2; ++tv) {
                const uint4 w_outro = make_uint4(
                    __builtin_amdgcn_permlanex16(wc[tv].x, wc[tv].x, 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(wc[tv].y, wc[tv].y, 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(wc[tv].z, wc[tv].z, 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(wc[tv].w, wc[tv].w, 0x76543210u, 0xfedcba98u, false, false));
                w0[tv] = metade ? w_outro : wc[tv];
                w1[tv] = metade ? wc[tv] : w_outro;
            }
            const uint32_t kf = girar_passo_m5<NBLOCOS64>(g64, giro) * 64u;
            {
                const v16i16_m5 a0 = ler_fragmento_bf16_m5(pa + kf + 0u);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, nibbles_alto_16_para_bf16_m5(w0[0].x, w0[0].y), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, nibbles_alto_16_para_bf16_m5(w0[1].x, w0[1].y), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const v16i16_m5 a1 = ler_fragmento_bf16_m5(pa + kf + 16u);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, nibbles_alto_16_para_bf16_m5(w0[0].z, w0[0].w), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, nibbles_alto_16_para_bf16_m5(w0[1].z, w0[1].w), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const v16i16_m5 a2 = ler_fragmento_bf16_m5(pa + kf + 32u);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, nibbles_alto_16_para_bf16_m5(w1[0].x, w1[0].y), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, nibbles_alto_16_para_bf16_m5(w1[1].x, w1[1].y), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const v16i16_m5 a3 = ler_fragmento_bf16_m5(pa + kf + 48u);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, nibbles_alto_16_para_bf16_m5(w1[0].z, w1[0].w), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, nibbles_alto_16_para_bf16_m5(w1[1].z, w1[1].w), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        #pragma unroll
        for (int tv = 0; tv < 2; ++tv) {
            if (!ativa[tv]) continue;
            const ParLinhaM5 p = par[lin[tv]];
            #pragma unroll
            for (uint32_t i = 0; i < M_PARES; ++i) {
                const uint32_t m = 2u * i + metade;
                if (m < tokens) {
                    const float a = fmaf(16.0f * p.s, acc[tv][i], p.s_mu * sm_reg[i]);
                    const float zs = z * p.s_rho * nm_reg[i];
                    float sup_v = a + zs + p.kappa * fmaxf(a, 0.0f);
                    inf_reg[i] = fmaxf(inf_reg[i], a - zs);
                    sup_v = fmaxf(sup_v, __shfl_xor(sup_v, 8, 32));
                    sup_v = fmaxf(sup_v, __shfl_xor(sup_v, 4, 32));
                    sup_v = fmaxf(sup_v, __shfl_xor(sup_v, 2, 32));
                    sup_v = fmaxf(sup_v, __shfl_xor(sup_v, 1, 32));
                    if (l16 == 0u) {
                        sup[uint64_t(m) * M5_CABECA_TILES + t_idx[tv]] = sup_v;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0; i < M_PARES; ++i) {
        const uint32_t m = 2u * i + metade;
        if (m < tokens) {
            float iv = inf_reg[i];
            iv = fmaxf(iv, __shfl_xor(iv, 8, 32));
            iv = fmaxf(iv, __shfl_xor(iv, 4, 32));
            iv = fmaxf(iv, __shfl_xor(iv, 2, 32));
            iv = fmaxf(iv, __shfl_xor(iv, 1, 32));
            if (l16 == 0u) atomicMax(&inf_bloco[m], chave_ord_f32_m5(iv));
        }
    }
    __syncthreads();
    if (tid < tokens) atomicMax(&inf[tid], inf_bloco[tid]);
}

/**
 * Refino INT8 exato (`dot16_int8_f16_fast`) sobre os tiles sobreviventes da triagem + redução final de argmax.
 *
 * @tparam TM número máximo de tokens simultâneos (`1` ou `4`)
 * @param lm_i8 matriz `output_lm_head_int8.dados` (`int8_t[262144, 3072]`)
 * @param lm_esc escalas `float[262144]`
 * @param x_f16 ativação em pares FP16 `[TM, 1536]` gravada por `mistral5_cabeca_triagem_wmma_m16`
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @param sup cotas superiores por tile `[TM, 16384]`
 * @param inf maior limite inferior `[TM]` (reiniciado em `INT32_MIN` pelo último bloco)
 * @param nfin_flag detector de não-finito da entrada `[TM]` (reiniciado em `0` pelo último bloco)
 * @param parcial scratch `[M5_CABECA_BLOCOS * TM]`
 * @param ticket contador atômico `[1]` (reiniciado em `0` pelo último bloco)
 * @param token_out saída final `[TM]` int32 (`-1` em qualquer valor não-finito)
 * @return void
 * @llmdoc Grid: `(80)`, Block: `(256)` (`8` waves32). Usa a mesma conta `dot16_int8_f16_fast` + redução `__shfl_xor`
 *   de `mistral5_gemv_lm_head_int8_m16` nos ~1–2% tiles sobreviventes (`δ = 0` bit-exato), `0 B` LDS de ativação e
 *   `0 B/lane` spill.
 */
template <int TM>
__global__ __launch_bounds__(256, 4)
void mistral5_cabeca_refino_int8_m16(
    const int8_t* __restrict__ lm_i8,
    const float* __restrict__ lm_esc,
    const uint32_t* __restrict__ x_f16,
    uint32_t tokens,
    const float* __restrict__ sup,
    int32_t* __restrict__ inf,
    int32_t* __restrict__ nfin_flag,
    ParcialCabecaM5* __restrict__ parcial,
    unsigned int* __restrict__ ticket,
    int32_t* __restrict__ token_out,
    unsigned int* __restrict__ vivos_out = nullptr
) {
    static_assert(TM == 1 || TM == 4, "mistral5_cabeca_refino_int8_m16: TM must be 1 or 4");
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t K_PARES = K >> 1;  // 1536
    constexpr uint32_t K16 = K >> 4;      // 192

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda_local = tid >> 5;
    const uint32_t onda = blockIdx.x * 8u + onda_local;
    const uint32_t ondas = gridDim.x * 8u;

    int32_t limiar[TM];
    int32_t nfin_m[TM];
    float best_val[TM];
    int32_t best_id[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        limiar[m] = (uint32_t(m) < tokens)
            ? __hip_atomic_load(&inf[m], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
            : INT32_MAX;
        nfin_m[m] = (uint32_t(m) < tokens)
            ? __hip_atomic_load(&nfin_flag[m], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
            : 0;
        best_val[m] = -INFINITY;
        best_id[m] = 0;
    }

    unsigned int meus_vivos = 0u;
    for (uint32_t g = onda * 32u; g < M5_CABECA_TILES; g += ondas * 32u) {
        const uint32_t t_cand = g + lane;
        bool vivo = false;
        if (t_cand < M5_CABECA_TILES) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (uint32_t(m) < tokens && nfin_m[m] == 0) {
                    const float sv = sup[uint64_t(m) * M5_CABECA_TILES + t_cand];
                    vivo |= (chave_ord_f32_m5(sv) >= limiar[m]);
                }
            }
        }
        uint32_t mascara = uint32_t(__ballot(vivo));
        while (mascara) {
            const uint32_t bit = uint32_t(__builtin_ctz(mascara));
            mascara &= (mascara - 1u);
            const uint32_t tile = g + bit;
            ++meus_vivos;

            for (uint32_t r = 0u; r < M5_CABECA_TILE; ++r) {
                const uint32_t linha = tile * M5_CABECA_TILE + r;
                const int8_t* wl = lm_i8 + uint64_t(linha) * K;
                float acc[TM];
                #pragma unroll
                for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

                for (uint32_t b = lane; b < K16; b += 32u) {
                    const uint4 w4 = carregar_peso_nt(wl + b * 16u);
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        if (uint32_t(m) < tokens) {
                            const uint4* x2 = reinterpret_cast<const uint4*>(x_f16 + uint64_t(m) * K_PARES + b * 8u);
                            acc[m] += dot16_int8_f16_fast(w4, x2);
                        }
                    }
                }
                const float es = lm_esc[linha];
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (uint32_t(m) < tokens) {
                        float a = acc[m];
                        #pragma unroll
                        for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
                        if (lane == 0u) {
                            const float val = a * es;
                            if (!isfinite(val)) {
                                nfin_m[m] = 1;
                            } else if (val > best_val[m] || (val == best_val[m] && int32_t(linha) < best_id[m])) {
                                best_val[m] = val;
                                best_id[m] = int32_t(linha);
                            }
                        }
                    }
                }
            }
        }
    }

    if (lane == 0u && meus_vivos > 0u && vivos_out != nullptr) atomicAdd(vivos_out, meus_vivos);

    __shared__ float lds_val[8 * TM];
    __shared__ int32_t lds_id[8 * TM];
    __shared__ int32_t lds_nfin[8 * TM];
    __shared__ bool s_ultimo;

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
        inf[tid] = INT32_MIN;
        nfin_flag[tid] = 0;
    }
    if (tid == 0u) *ticket = 0u;
}

}  // namespace megakernel::mistral5
