/**
 * Kernels MXFP4 (W4A16 ladrilhado N16×K32) dedicados ao draft MTP em lote real:
 * FC, QSA (entrada + o_proj) e base da cabeça podada (65.536 linhas) em MXFP4.
 *
 * Responsabilidades:
 * - executar projeções densas MXFP4 do MTP para M ∈ 1..16 (qsa_entrada sem LDS, fc/qsa_o_proj em Split-K4);
 * - quantizar na GPU uma única vez a base da cabeça podada (65.536 linhas) de INT8 para MXFP4 N16×K32;
 * - refinar em WMMA 16×16×16 os ladrilhos dessa base que passam da triagem de 2 bits, com argmax parcial por grupo, para V ∈ 1..4 vagas.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Usam exclusivamente instruções nativas wave32 do gfx1151 (WMMA BF16 16×16×16, v_permlanex16, DPP).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "memoria_m16.h"
#include "densas_hc_m16.h"
#include "moe_m16.h"
#include "cabeca_dois_bits_m16.h"
#include "draft_m16.h"
#include "../argmax_chave.h"
#include "../dimensoes_modelo.h"

namespace megakernel::lote_real_m16 {

/**
 * Projeção densa W4A16 (MXFP4 ladrilhado N16×K32) por WMMA 16×16×16 para M ∈ 1..16 linhas (ex.: mtp.qsa.entrada).
 *
 * @tparam M linhas de ativação simultâneas (1..16)
 * @tparam K largura da entrada BF16 (múltiplo de 64)
 * @tparam ONDAS_BLK waves por CTA (padrão 8 = 256 threads -> 128 linhas/CTA)
 * @param W peso U8_MXFP4_DENSA [N/16][K/32][16][16 B]
 * @param escala_e8m0 escala E8M0_DENSA [N/16][K/32][16 B]
 * @param x ativação BF16 [M][K]
 * @param N linhas de saída (múltiplo de 16)
 * @param saida destino FP32 [M][N]
 * @return void
 * @llmdoc Grid (ceil(N / (16 * ONDAS_BLK))) × (32 * ONDAS_BLK). Zero LDS e zero barreiras, pré-carga K64.
 */
template <int M, int K, int ONDAS_BLK = 8>
__global__ void __launch_bounds__(ONDAS_BLK * 32) draft_densa_w4a16_wmma_m16(const uint8_t* __restrict__ W,
                                                                             const uint8_t* __restrict__ escala_e8m0,
                                                                             const uint16_t* __restrict__ x,
                                                                             int N,
                                                                             float* __restrict__ saida) {
    static_assert(M >= 1 && M <= 16 && K % 64 == 0, "draft_densa_w4a16_wmma_m16: M in 1..16 and K multiple of 64");
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int tile = int(blockIdx.x) * ONDAS_BLK + onda;
    const int num_tiles = N >> 4;
    if (tile >= num_tiles) return;

    const size_t no_ladrilho = size_t(metade) * 16u + size_t(l16);
    const uint8_t* pw = W + size_t(tile) * leiaute_densas::passo_ladrilho_mxfp4(K) + no_ladrilho * 16u;
    const uint8_t* pe = escala_e8m0 + size_t(tile) * GRUPOS_K * 16u + no_ladrilho;
    const uint16_t* pa = x + size_t(m_linha) * K;

    uint4 w_meu = f3moe::carregar_peso<true>(pw);
    uint32_t e_meu = f3moe::carregar_escala<false>(pe);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
        const uint4 wc = w_meu;
        const uint32_t ec = e_meu;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (g64 + 1 < NBLOCOS64) {
            const size_t off_g = size_t(g64 + 1) * 32u;
            w_meu = f3moe::carregar_peso<true>(pw + off_g * 16u);
            e_meu = f3moe::carregar_escala<false>(pe + off_g);
            const int kf = (g64 + 1) * 64;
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

    const int n = tile * 16 + l16;
    if (n >= N) return;
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        const int m = 2 * i + metade;
        if (m < M) saida[size_t(m) * N + n] = acc[i];
    }
}

/**
 * Projeção densa W4A16 (MXFP4 N16×K32) com Split-K S = 4 intra-bloco para M ∈ 1..16 (fc_embedding, fc_hidden, qsa.o_proj).
 *
 * @tparam M linhas de ativação simultâneas (1..16)
 * @tparam K largura da entrada BF16 (múltiplo de 256)
 * @param W peso U8_MXFP4_DENSA [N/16][K/32][16][16 B]
 * @param escala_e8m0 escala E8M0_DENSA [N/16][K/32][16 B]
 * @param x ativação BF16 [M][K]
 * @param N linhas de saída (múltiplo de 16)
 * @param saida destino FP32 [M][N]
 * @return void
 * @llmdoc Grid (N/16) × 128 (4 waves = Split-K S = 4). Redução determinística onda 0..3 na LDS.
 */
template <int M, int K>
__global__ void __launch_bounds__(128) draft_densa_w4a16_wmma_splitk4_m16(const uint8_t* __restrict__ W,
                                                                          const uint8_t* __restrict__ escala_e8m0,
                                                                          const uint16_t* __restrict__ x,
                                                                          int N,
                                                                          float* __restrict__ saida) {
    static_assert(M >= 1 && M <= 16 && K % 256 == 0, "draft_densa_w4a16_wmma_splitk4_m16: M in 1..16 and K multiple of 256");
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
    const size_t ladrilho = size_t(min(tile, num_tiles - 1));
    const size_t no_ladrilho = size_t(onda * 2 + metade) * 16u + size_t(l16);
    const uint8_t* pw = W + ladrilho * leiaute_densas::passo_ladrilho_mxfp4(K) + no_ladrilho * 16u;
    const uint8_t* pe = escala_e8m0 + ladrilho * GRUPOS_K * 16u + no_ladrilho;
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
 * Quantiza na GPU a base da cabeça podada selecionada (INT8 + F32) para MXFP4 ladrilhado N16×K32.
 *
 * @param peso_int8 lm_head INT8 completa [VOCABULARIO][OCULTO]
 * @param escala_f32 escalas F32 [VOCABULARIO] da lm_head
 * @param indices_orig linhas da lm_head a quantizar, I32 [n_base] (n_base múltiplo de 256)
 * @param n_base número de linhas destino (ex.: 65536)
 * @param dst_peso destino em ladrilhos [OCULTO/32][16][16 B] a cada PASSO_LADRILHO_CABECA bytes
 * @param dst_escala destino E8M0_DENSA [n_base/16][OCULTO/32][16 B]
 * @return void
 * @llmdoc Grid (n_base / 16) × 256 (16 linhas × 16 grupos em paralelo por CTA). Roda uma única vez na subida (~0,4 ms).
 */
static __global__ void __launch_bounds__(256) quantizar_cabeca_draft_mxfp4_n16(const uint8_t* __restrict__ peso_int8,
                                                                        const float* __restrict__ escala_f32,
                                                                        const int32_t* __restrict__ indices_orig,
                                                                        int n_base,
                                                                        uint8_t* __restrict__ dst_peso,
                                                                        uint8_t* __restrict__ dst_escala) {
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int GRUPOS = K / 32;
    const int tile = int(blockIdx.x);
    const int r = int(threadIdx.x & 15u);
    const int g0 = int(threadIdx.x >> 4);
    const int lin_dst = tile * 16 + r;
    if (lin_dst >= n_base) return;

    const int lin_orig = indices_orig[lin_dst];
    const int8_t* src = reinterpret_cast<const int8_t*>(peso_int8 + size_t(lin_orig) * size_t(K));
    const float esc_canal = escala_f32[lin_orig];

    for (int g = g0; g < GRUPOS; g += 16) {
        float x[32];
        float max_abs = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = float(src[g * 32 + i]) * esc_canal;
            x[i] = v;
            max_abs = fmaxf(max_abs, fabsf(v));
        }
        const size_t base_e = (size_t(tile) * size_t(GRUPOS) + size_t(g)) * 16u + size_t(r);
        uint4* const destino =
            reinterpret_cast<uint4*>(dst_peso + size_t(tile) * PASSO_LADRILHO_CABECA + (size_t(g) * 16u + size_t(r)) * 16u);
        if (max_abs == 0.0f) {
            dst_escala[base_e] = 0u;
            *destino = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const uint32_t bits_max = __float_as_uint(max_abs);
        const int exp_max = int((bits_max >> 23) & 0xFFu) - 127;
        const int exp_s = (max_abs > 6.0f * ldexpf(1.0f, exp_max - 2)) ? (exp_max - 1) : (exp_max - 2);
        const int e_clamped = max(0, min(240, exp_s + 127));
        dst_escala[base_e] = uint8_t(e_clamped);
        const float inv_esc = ldexpf(1.0f, 127 - e_clamped);

        uint8_t c[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = x[i] * inv_esc;
            const uint8_t sinal = (v < 0.0f) ? 8u : 0u;
            const float av = fabsf(v);
            uint8_t mag = 7u;
            if (av <= 0.25f) mag = 0u;
            else if (av < 0.75f) mag = 1u;
            else if (av <= 1.25f) mag = 2u;
            else if (av < 1.75f) mag = 3u;
            else if (av <= 2.5f) mag = 4u;
            else if (av < 3.5f) mag = 5u;
            else if (av <= 5.0f) mag = 6u;
            c[i] = (mag == 0u) ? 0u : uint8_t(sinal | mag);
        }
        uint32_t words[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint8_t b0 = uint8_t((c[8 * w + 0] & 0xFu) | ((c[8 * w + 1] & 0xFu) << 4));
            const uint8_t b1 = uint8_t((c[8 * w + 2] & 0xFu) | ((c[8 * w + 3] & 0xFu) << 4));
            const uint8_t b2 = uint8_t((c[8 * w + 4] & 0xFu) | ((c[8 * w + 5] & 0xFu) << 4));
            const uint8_t b3 = uint8_t((c[8 * w + 6] & 0xFu) | ((c[8 * w + 7] & 0xFu) << 4));
            words[w] = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
        }
        *destino = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

/**
 * A triagem da base do rascunho tem dois estágios.
 *
 * @tparam V vagas do conjunto
 * @llmdoc Com 3 e 4 vagas no Qwen4, as linhas vivas de todas as vagas juntas já custam o que o primeiro estágio poupa.
 */
template <int V>
inline constexpr bool DRAFT_DOIS_ESTAGIOS = V <= 2 || dimensoes_modelo::OCULTO > 2048;

/**
 * Refino MXFP4 exato da base da cabeça podada: refaz só os ladrilhos que ainda podem ganhar e grava um argmax parcial por grupo.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param x ativação BF16 [V][OCULTO] (arena_.hc_mix final do draft)
 * @param peso_mx base MXFP4 em ladrilhos [OCULTO/32][16][16 B] a cada PASSO_LADRILHO_CABECA bytes
 * @param escala_mx escalas E8M0 N16×K32 [n_base/16][OCULTO/32][16 B]
 * @param mapa_mx mapa de IDs originais I32 [n_base]
 * @param n_base quantidade de linhas (múltiplo de 16)
 * @param partes_totais total de partes em argmax_val/argmax_idx (as deste kernel e as da cauda)
 * @param cotas saída da triagem [n_base / 2][V]
 * @param melhor linha de maior estimativa por vaga [V] (reiniciada pelo último bloco)
 * @param ticket contador do último bloco (auto-reiniciado em 0)
 * @param argmax_val saída parcial de máximos F32 [V][partes_totais], partes 0..gridDim.x - 1
 * @param argmax_idx saída parcial de IDs originais I64 [V][partes_totais]
 * @return void
 * @llmdoc Grid (DRAFT_REFINO_GRUPOS) × 256. A conta de um ladrilho é uma multiplicação WMMA por grupo de 16 colunas, com a escala
 *   do grupo de 32 aplicada depois, sempre na mesma ordem. Zero LDS de ativação, redução determinística u6_chave/u6_melhor. A primeira
 *   volta do laço dá o corte, e o ladrilho de cada volta vai para a L2 de uma vez, antes da conta, que o lê em série.
 */
template <int V>
__global__ void __launch_bounds__(256) draft_cabeca_refino_mxfp4_lote_m16(const uint16_t* __restrict__ x,
                                                                          const uint8_t* __restrict__ peso_mx,
                                                                          const uint8_t* __restrict__ escala_mx,
                                                                          const int32_t* __restrict__ mapa_mx,
                                                                          int n_base,
                                                                          int partes_totais,
                                                                          const float* __restrict__ cotas,
                                                                          long long* __restrict__ melhor,
                                                                          unsigned int* __restrict__ ticket,
                                                                          float* __restrict__ argmax_val,
                                                                          int64_t* __restrict__ argmax_idx) {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "draft_cabeca_refino_mxfp4_lote_m16: V in 1..4");
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);
    constexpr int M_PARES = (V + 1) / 2;
    constexpr int COTAS_LADRILHO = 16 / CABECA_LINHAS_COTA;

    __shared__ int32_t lchv[8 * V];
    __shared__ uint32_t lids[8 * V];
    __shared__ float lval[8 * V];
    __shared__ int32_t s_corte[V];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda_local = tid >> 5;
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int onda = int(blockIdx.x) * 8 + onda_local;
    const int ondas = int(gridDim.x) * 8;
    const int ladrilhos = n_base >> 4;
    const CodigoAquecido<2> codigo;
    const uint16_t* pa = x + size_t(min(l16, V - 1)) * K;

    int32_t chv[M_PARES];
    uint32_t ids[M_PARES];
    float val[M_PARES];
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        chv[i] = INT32_MIN;
        ids[i] = UINT32_MAX;
        val[i] = -INFINITY;
    }

    // Logits exatos das 16 linhas de um ladrilho: a via devolve as chaves das vagas `2 i + metade` e guarda as melhores.
    auto refinar = [&](int ladrilho, int32_t (&chaves)[M_PARES]) {
        const size_t no_ladrilho = size_t(metade) * 16u + size_t(l16);
        const uint8_t* pw = peso_mx + size_t(ladrilho) * PASSO_LADRILHO_CABECA + no_ladrilho * 16u;
        const uint8_t* pe = escala_mx + size_t(ladrilho) * GRUPOS_K * 16u + no_ladrilho;
        constexpr int TRAZIDAS = K / 512;                    // linhas de cache dos pesos por via; as escalas cabem em mais uma
        uint32_t trazida[TRAZIDAS + 1];
#pragma unroll
        for (int i = 0; i < TRAZIDAS; ++i)
            trazida[i] = *reinterpret_cast<const uint32_t*>(peso_mx + size_t(ladrilho) * PASSO_LADRILHO_CABECA + size_t(i * 32 + lane) * 128u);
        trazida[TRAZIDAS] = *reinterpret_cast<const uint32_t*>(escala_mx + size_t(ladrilho) * GRUPOS_K * 16u + size_t(min(lane, K / 256 - 1)) * 128u);
        f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        uint4 w_meu = f3moe::carregar_peso<true>(pw);
        uint32_t e_meu = f3moe::carregar_escala<false>(pe);
#pragma unroll 1
        for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
            const uint4 wc = w_meu;
            const uint32_t ec = e_meu;
            if (g64 + 1 < NBLOCOS64) {
                const size_t off_g = size_t(g64 + 1) * 32u;
                w_meu = f3moe::carregar_peso<true>(pw + off_g * 16u);
                e_meu = f3moe::carregar_escala<false>(pe + off_g);
            }
            const uint16_t* pk = pa + g64 * 64;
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
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pk + 0), e2m1_16_para_bf16(w0.x, w0.y), ag0);
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pk + 16), e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

            f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pk + 32), e2m1_16_para_bf16(w1.x, w1.y), ag1);
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pk + 48), e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
        }
#pragma unroll
        for (int i = 0; i <= TRAZIDAS; ++i) asm volatile("" : : "v"(trazida[i]));
        const uint32_t col = uint32_t(ladrilho * 16 + l16);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            chaves[i] = u6_chave(acc[i]);
            if (2 * i + metade < V && u6_melhor(chaves[i], col, chv[i], ids[i])) {
                chv[i] = chaves[i];
                ids[i] = col;
                val[i] = acc[i];
            }
        }
    };

    int32_t corte[V], chaves[M_PARES];
    int atual = 0, proximo = onda;
    uint32_t mascara = 0u;
#pragma unroll 1
    for (bool cortado = false, fim = false; !fim; cortado = true) {
        uint32_t linha = 0u;
        bool calcula = onda_local < V;
        if (!cortado) {                                      // cada onda refaz o ladrilho da melhor linha de uma vaga
            linha = __builtin_amdgcn_readfirstlane(linha_da_triagem(melhor, min(onda_local, V - 1)));
        } else {
            while (mascara == 0u && proximo < ladrilhos) {
                atual = proximo;
                proximo += 32 * ondas;
                const int ladrilho = atual + lane * ondas;
                bool vivo = false;
                if (ladrilho < ladrilhos) {
                    const float* c = cotas + size_t(ladrilho) * COTAS_LADRILHO * V;
#pragma unroll
                    for (int i = 0; i < COTAS_LADRILHO; ++i) {
#pragma unroll
                        for (int v = 0; v < V; ++v) vivo |= u6_chave(c[i * V + v]) >= corte[v];
                    }
                }
                mascara = uint32_t(__ballot(vivo));
            }
            calcula = mascara != 0u;
            fim = !calcula;
            if (calcula) linha = uint32_t(atual + __builtin_ctz(mascara) * ondas) * 16u;
            mascara &= mascara - 1u;
        }
        if (calcula) refinar(int(linha >> 4), chaves);
        if (!cortado) {
            codigo.soltar();
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                if (calcula && metade == (onda_local & 1) && l16 == int(linha & 15u) && i == (onda_local >> 1)) s_corte[onda_local] = chaves[i];
            }
            __syncthreads();
#pragma unroll
            for (int v = 0; v < V; ++v) corte[v] = s_corte[v];
        }
    }

    // Reduz dentro das 16 lanes de cada metade da wave (metade 0 = v par, metade 1 = v ímpar)
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        int32_t ck = chv[i];
        uint32_t ci = ids[i];
        float cv = val[i];
        for (int d = 8; d > 0; d >>= 1) {
            const int32_t ok = __shfl_down(ck, d, 16);
            const uint32_t oi = __shfl_down(ci, d, 16);
            const float ov = __shfl_down(cv, d, 16);
            if ((l16 + d) < 16 && u6_melhor(ok, oi, ck, ci)) {
                ck = ok;
                ci = oi;
                cv = ov;
            }
        }
        const int v = 2 * i + metade;
        if (l16 == 0 && v < V) {
            lchv[onda_local * V + v] = ck;
            lids[onda_local * V + v] = ci;
            lval[onda_local * V + v] = cv;
        }
    }
    __syncthreads();

    if (tid < V) {
        int32_t bc = INT32_MIN;
        uint32_t bi = UINT32_MAX;
        float bv = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (u6_melhor(lchv[w * V + tid], lids[w * V + tid], bc, bi)) {
                bc = lchv[w * V + tid];
                bi = lids[w * V + tid];
                bv = lval[w * V + tid];
            }
        }
        const size_t pos = size_t(tid) * size_t(partes_totais) + size_t(blockIdx.x);
        argmax_val[pos] = bv;
        argmax_idx[pos] = bi != UINT32_MAX ? int64_t(mapa_mx[bi]) : 0;
    }
    if (tid == 0 && atomicAdd(ticket, 1u) + 1u == gridDim.x) {   // todos os grupos já leram `melhor` antes de somar aqui
        *ticket = 0u;
        int32_t* inicio = reinterpret_cast<int32_t*>(melhor);
        for (int i = 0; i < 2 * V; ++i) inicio[i] = INT32_MIN;
    }
}

}  // namespace megakernel::lote_real_m16
