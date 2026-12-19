/**
 * Kernels HIP nativos RDNA3.5 (`gfx1151`, wave32) para o proponente paralelo **DFlash2**
 * (corpo MXFP4 W4A16 WMMA, convolução dinâmica agrupada, cache KV circular SWA-2048, atenção GQA,
 * cabeça podada INT8 Top-16 e caminhada do CandidateSelector), 100% capturáveis em HIP Graph e 0 B/lane.
 *
 * Responsabilidades:
 * - capturar os 5 taps HC do modelo alvo diretamente em `taps_brutos [M, 5*H]` (`hc_mean` no Flash-Next,
 *   `hc_mix` no Qwen4) sem cópia pela CPU;
 * - montar e normalizar em uma passada `[ancora, MASK × 7]` fazendo gather INT8→BF16 direto de `embed_tokens`;
 * - executar projeções densas MXFP4 `N16×K32` por WMMA `16×16×16` (incluindo `kv_ctx` em lote nas 5 camadas e
 *   `conv_proj` fundida com `conv_pre`) e MLP fundida `gate_up + SwiGLU`;
 * - aplicar RMSNorm, convolução dinâmica causal agrupada (`k=2, g=16`) e fusão pós-conv + residual + RMSNorm;
 * - atualizar o cache KV circular SWA-2048 (`ANEL_SWA_DF2 = 2112`) em lote nas 5 camadas com `k_norm` + RoPE NeoX
 *   lendo `ControlePassoDFlash2Dev` na GPU, e executar atenção GQA online-softmax fundida com `qkv_norm_rope`;
 * - calcular Top-16 exato nas `GAMMA = 7` linhas de máscara em paralelo com `seletor_h_proj` e reduzir os blocos
 *   parciais diretamente no prólogo da caminhada sequencial do CandidateSelector (rank 256, top-16) em 1 CTA.
 *
 * @package megakernel.native.gfx1151.dflash2
 * @llmdoc Todos os `__builtin_amdgcn_permlanex16` executam incondicionalmente em wave32 cheia (sem ramificação por
 *   `metade` nem retorno antecipado divergente). Zero macros `#if MK_*`, zero `ds_bpermute`, zero spill VGPR.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "contratos_dflash2.h"
#include "../lote_real_m16/densas_hc_m16.h"

namespace megakernel::dflash2 {

/**
 * Converte BF16 (`uint16_t`) para FP32 exato.
 *
 * @param b bits BF16
 * @return float valor FP32
 * @llmdoc Auxiliar inline de device sem custo de instrução além de deslocamento.
 */
__device__ __forceinline__ float df2_bf16_para_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

/**
 * Converte FP32 para BF16 com arredondamento IEEE RNE.
 *
 * @param x valor FP32
 * @return uint16_t bits BF16
 * @llmdoc Preserva NaN canônico `0x7fc0`.
 */
__device__ __forceinline__ uint16_t df2_f32_para_bf16_rne(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

/**
 * Empacota dois BF16 em `uint32_t`.
 *
 * @param b0 elemento par (bits baixos)
 * @param b1 elemento ímpar (bits altos)
 * @return uint32_t palavra empacotada
 * @llmdoc Auxiliar de escrita vetorizada `uint4`.
 */
__device__ __forceinline__ uint32_t df2_empacotar_bf16x2(uint16_t b0, uint16_t b1) {
    return uint32_t(b0) | (uint32_t(b1) << 16);
}

/**
 * Soma em borboleta intra-grupo de 16 lanes em wave32 (sem cruzar a fronteira 0..15 / 16..31).
 *
 * @param v valor da lane
 * @return float soma do grupo de 16 lanes
 * @llmdoc Usa `f3_qsahc::trocar_xor<1,2,4,8>` via DPP nativo RDNA3.5 (0 LDS).
 */
__device__ __forceinline__ float df2_soma_grupo16(float v) {
    v += f3_qsahc::trocar_xor<1>(v);
    v += f3_qsahc::trocar_xor<2>(v);
    v += f3_qsahc::trocar_xor<4>(v);
    v += f3_qsahc::trocar_xor<8>(v);
    return v;
}

/**
 * Aplica convolução causal de 2 taps sobre 8 elementos BF16 empacotados em `uint4`.
 *
 * @param vx0 ativação atual `x[t]` (8 BF16)
 * @param vb0 peso base `base[0]` (8 BF16)
 * @param d0 coeficiente dinâmico do grupo para `t`
 * @param tem_ant true quando `t_local >= 1`
 * @param vx1 ativação anterior `x[t-1]` (8 BF16)
 * @param vb1 peso base `base[1]` (8 BF16)
 * @param d1 coeficiente dinâmico do grupo para `t-1`
 * @return uint4 resultado em 8 BF16 RNE
 * @llmdoc Fórmula exata `y[t] = (base[0] + d0) * x[t] + (base[1] + d1) * x[t-1]` em FP32.
 */
__device__ __forceinline__ uint4 df2_conv2_u4_bf16(uint4 vx0, uint4 vb0, float d0, bool tem_ant,
                                                    uint4 vx1, uint4 vb1, float d1) {
    const uint32_t ax0[4] = {vx0.x, vx0.y, vx0.z, vx0.w};
    const uint32_t ab0[4] = {vb0.x, vb0.y, vb0.z, vb0.w};
    const uint32_t ax1[4] = {vx1.x, vx1.y, vx1.z, vx1.w};
    const uint32_t ab1[4] = {vb1.x, vb1.y, vb1.z, vb1.w};
    uint32_t ao[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float k0_lo = df2_bf16_para_f32(uint16_t(ab0[j])) + d0;
        const float k0_hi = df2_bf16_para_f32(uint16_t(ab0[j] >> 16)) + d0;
        float y_lo = k0_lo * df2_bf16_para_f32(uint16_t(ax0[j]));
        float y_hi = k0_hi * df2_bf16_para_f32(uint16_t(ax0[j] >> 16));
        if (tem_ant) {
            const float k1_lo = df2_bf16_para_f32(uint16_t(ab1[j])) + d1;
            const float k1_hi = df2_bf16_para_f32(uint16_t(ab1[j] >> 16)) + d1;
            y_lo = fmaf(k1_lo, df2_bf16_para_f32(uint16_t(ax1[j])), y_lo);
            y_hi = fmaf(k1_hi, df2_bf16_para_f32(uint16_t(ax1[j] >> 16)), y_hi);
        }
        ao[j] = df2_empacotar_bf16x2(df2_f32_para_bf16_rne(y_lo), df2_f32_para_bf16_rne(y_hi));
    }
    return make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

/**
 * Soma elemento a elemento dois `uint4` de BF16 em FP32 -> BF16 RNE.
 *
 * @param a operando A (8 BF16)
 * @param b operando B (8 BF16)
 * @return uint4 soma empacotada
 * @llmdoc Usado na fusão pós-conv + residual.
 */
__device__ __forceinline__ uint4 df2_somar_u4_bf16(uint4 a, uint4 b) {
    const uint32_t aa[4] = {a.x, a.y, a.z, a.w};
    const uint32_t ab[4] = {b.x, b.y, b.z, b.w};
    uint32_t ao[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float s0 = df2_bf16_para_f32(uint16_t(aa[j])) + df2_bf16_para_f32(uint16_t(ab[j]));
        const float s1 = df2_bf16_para_f32(uint16_t(aa[j] >> 16)) + df2_bf16_para_f32(uint16_t(ab[j] >> 16));
        ao[j] = df2_empacotar_bf16x2(df2_f32_para_bf16_rne(s0), df2_f32_para_bf16_rne(s1));
    }
    return make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

/**
 * Soma de quadrados de 8 valores BF16 empacotados em `uint4`.
 *
 * @param a 8 BF16
 * @return float soma de quadrados em FP32
 * @llmdoc Auxiliar de `dflash2_rmsnorm_bf16_w32` e `dflash2_conv_pos_add_rmsnorm_bf16_w32`.
 */
__device__ __forceinline__ float df2_soma_quad_u4_bf16(uint4 a) {
    const uint32_t aa[4] = {a.x, a.y, a.z, a.w};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = df2_bf16_para_f32(uint16_t(aa[j]));
        const float v1 = df2_bf16_para_f32(uint16_t(aa[j] >> 16));
        s = fmaf(v0, v0, s);
        s = fmaf(v1, v1, s);
    }
    return s;
}

/**
 * Aplica RMSNorm `x * inv_rms * w` em 8 BF16 empacotados em `uint4`.
 *
 * @param a ativação (8 BF16)
 * @param w peso RMSNorm (8 BF16)
 * @param inv_rms `rsqrt(mean(x^2) + eps)`
 * @return uint4 ativação normalizada (8 BF16 RNE)
 * @llmdoc Sem offset `+1` (DFlash2 usa Qwen3RMSNorm padrão `x * inv_rms * w`).
 */
__device__ __forceinline__ uint4 df2_aplicar_rmsnorm_u4_bf16(uint4 a, uint4 w, float inv_rms) {
    const uint32_t aa[4] = {a.x, a.y, a.z, a.w};
    const uint32_t aw[4] = {w.x, w.y, w.z, w.w};
    uint32_t ao[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float y0 = df2_bf16_para_f32(uint16_t(aa[j])) * inv_rms * df2_bf16_para_f32(uint16_t(aw[j]));
        const float y1 = df2_bf16_para_f32(uint16_t(aa[j] >> 16)) * inv_rms * df2_bf16_para_f32(uint16_t(aw[j] >> 16));
        ao[j] = df2_empacotar_bf16x2(df2_f32_para_bf16_rne(y0), df2_f32_para_bf16_rne(y1));
    }
    return make_uint4(ao[0], ao[1], ao[2], ao[3]);
}

/**
 * Aplica Q/K RMSNorm + RoPE NeoX em uma cabeça `HEAD_DIM = 128` usando 1 wave32 (4 elementos/lane).
 *
 * @param x_in vetor BF16 [128] de entrada
 * @param w_norm peso RMSNorm BF16 [128]
 * @param pos posição absoluta do token
 * @param lane índice da lane em 0..31
 * @param y_out vetor BF16 [128] de saída
 * @return void
 * @llmdoc Cada lane processa 2 pares NeoX `(lane, lane+64)` e `(lane+32, lane+96)`. Zero LDS.
 */
__device__ __forceinline__ void df2_norm_rope_cabeca128_w32(const uint16_t* __restrict__ x_in,
                                                            const uint16_t* __restrict__ w_norm,
                                                            int64_t pos,
                                                            uint32_t lane,
                                                            uint16_t* __restrict__ y_out) {
    const float a0 = df2_bf16_para_f32(x_in[lane]);
    const float a1 = df2_bf16_para_f32(x_in[lane + 32u]);
    const float b0 = df2_bf16_para_f32(x_in[lane + 64u]);
    const float b1 = df2_bf16_para_f32(x_in[lane + 96u]);

    float sq = fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1)));
    sq = f3_qsahc::soma_wave32(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + RMS_EPS_DF2);

    const float na0 = a0 * inv_rms * df2_bf16_para_f32(w_norm[lane]);
    const float nb0 = b0 * inv_rms * df2_bf16_para_f32(w_norm[lane + 64u]);
    const float na1 = a1 * inv_rms * df2_bf16_para_f32(w_norm[lane + 32u]);
    const float nb1 = b1 * inv_rms * df2_bf16_para_f32(w_norm[lane + 96u]);

    const float ang0 = float(pos) * exp2f(float(lane) * ROPE_PASSO_LOG2_DF2);
    const float ang1 = float(pos) * exp2f(float(lane + 32u) * ROPE_PASSO_LOG2_DF2);
    float s0, c0, s1, c1;
    sincosf(ang0, &s0, &c0);
    sincosf(ang1, &s1, &c1);

    y_out[lane] = df2_f32_para_bf16_rne(fmaf(na0, c0, -nb0 * s0));
    y_out[lane + 64u] = df2_f32_para_bf16_rne(fmaf(nb0, c0, na0 * s0));
    y_out[lane + 32u] = df2_f32_para_bf16_rne(fmaf(na1, c1, -nb1 * s1));
    y_out[lane + 96u] = df2_f32_para_bf16_rne(fmaf(nb1, c1, na1 * s1));
}

/**
 * Aplica Q/K RMSNorm + RoPE NeoX em registradores para uma cabeça `HEAD_DIM = 128` com roundtrip BF16 RNE (`δ = 0`).
 *
 * @param x_in vetor BF16 `[128]` de entrada
 * @param w_norm peso RMSNorm BF16 `[128]`
 * @param pos posição absoluta do token
 * @param lane índice da lane em `0..31`
 * @param r0 saída FP32 da componente `lane` (pós-BF16 RNE)
 * @param r1 saída FP32 da componente `lane + 32` (pós-BF16 RNE)
 * @param r2 saída FP32 da componente `lane + 64` (pós-BF16 RNE)
 * @param r3 saída FP32 da componente `lane + 96` (pós-BF16 RNE)
 * @return void
 * @llmdoc Preserva paridade bit a bit com `df2_norm_rope_cabeca128_w32` sem materializar `q_rot`/`k_ruido` em DRAM.
 */
__device__ __forceinline__ void df2_norm_rope_cabeca128_regs_w32(const uint16_t* __restrict__ x_in,
                                                                 const uint16_t* __restrict__ w_norm,
                                                                 int64_t pos,
                                                                 uint32_t lane,
                                                                 float& r0,
                                                                 float& r1,
                                                                 float& r2,
                                                                 float& r3) {
    const float a0 = df2_bf16_para_f32(x_in[lane]);
    const float a1 = df2_bf16_para_f32(x_in[lane + 32u]);
    const float b0 = df2_bf16_para_f32(x_in[lane + 64u]);
    const float b1 = df2_bf16_para_f32(x_in[lane + 96u]);

    float sq = fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1)));
    sq = f3_qsahc::soma_wave32(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + RMS_EPS_DF2);

    const float na0 = a0 * inv_rms * df2_bf16_para_f32(w_norm[lane]);
    const float nb0 = b0 * inv_rms * df2_bf16_para_f32(w_norm[lane + 64u]);
    const float na1 = a1 * inv_rms * df2_bf16_para_f32(w_norm[lane + 32u]);
    const float nb1 = b1 * inv_rms * df2_bf16_para_f32(w_norm[lane + 96u]);

    const float ang0 = float(pos) * exp2f(float(lane) * ROPE_PASSO_LOG2_DF2);
    const float ang1 = float(pos) * exp2f(float(lane + 32u) * ROPE_PASSO_LOG2_DF2);
    float s0, c0, s1, c1;
    sincosf(ang0, &s0, &c0);
    sincosf(ang1, &s1, &c1);

    r0 = df2_bf16_para_f32(df2_f32_para_bf16_rne(fmaf(na0, c0, -nb0 * s0)));
    r2 = df2_bf16_para_f32(df2_f32_para_bf16_rne(fmaf(nb0, c0, na0 * s0)));
    r1 = df2_bf16_para_f32(df2_f32_para_bf16_rne(fmaf(na1, c1, -nb1 * s1)));
    r3 = df2_bf16_para_f32(df2_f32_para_bf16_rne(fmaf(nb1, c1, na1 * s1)));
}

// =================================================================================================
// 1. Captura contínua dos 5 taps HC do modelo alvo (Flash-Next: hc_mean; Qwen4: hc_mix)
// =================================================================================================

/**
 * Captura um tap HC médio FP32 dos 4 ramos residuais `[M, 4, H]` para a fatia `tap_idx` de `taps_brutos [M, 5*H]`.
 *
 * @param res_hc resíduo pós-MoE FP32 `[M, 4, H]`
 * @param taps_brutos destino BF16 `[M, 5*H]`
 * @param tap_idx índice da fatia em `0..4`
 * @param M número de linhas (4 no verify T=4, 8 no verify T=8 ou sub-bloco de prefill)
 * @return void
 * @llmdoc Grid `(M)` × `256`. Usado na captura de cauda do prefill no Flash-Next nas camadas `{5, 15, 25, 35, 45}`
 *   (no decode verify, os 5 taps são fundidos no epílogo de `densa_hc_cima_*_lote_m16`).
 */
__global__ void __launch_bounds__(256) dflash2_capturar_tap_hc_mean_bf16(const float* __restrict__ res_hc,
                                                                         uint16_t* __restrict__ taps_brutos,
                                                                         int tap_idx,
                                                                         int M) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const float* base = res_hc + size_t(m) * size_t(f3_qsahc::HC) * size_t(OCULTO_DF2);
    uint16_t* dst = taps_brutos + size_t(m) * size_t(DIM_CONTEXTO_DF2) + size_t(tap_idx) * size_t(OCULTO_DF2);
    for (int d = int(threadIdx.x); d < OCULTO_DF2; d += 256) {
        const float soma = base[d] + base[OCULTO_DF2 + d] + base[2 * OCULTO_DF2 + d] + base[3 * OCULTO_DF2 + d];
        dst[d] = df2_f32_para_bf16_rne(soma * 0.25f);
    }
}

/**
 * Captura um tap direto `hc_mix` BF16 `[M, H]` para a fatia `tap_idx` de `taps_brutos [M, 5*H]`.
 *
 * @param hc_mix saída misturada de atenção BF16 `[M, H]`
 * @param taps_brutos destino BF16 `[M, 5*H]`
 * @param tap_idx índice da fatia em `0..4`
 * @param M número de linhas
 * @return void
 * @llmdoc Grid `(M)` × `256`. Usado na captura de cauda do prefill no Qwen4 nas camadas `{20, 24, 28, 32, 36}`
 *   (no decode verify, os 5 taps são fundidos no epílogo de `densa_hc_cima_*_lote_m16`). Cópia vetorizada `uint4`.
 */
__global__ void __launch_bounds__(256) dflash2_capturar_tap_mix_bf16(const uint16_t* __restrict__ hc_mix,
                                                                     uint16_t* __restrict__ taps_brutos,
                                                                     int tap_idx,
                                                                     int M) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    constexpr int N_U4 = OCULTO_DF2 / 8;
    const uint4* src = reinterpret_cast<const uint4*>(hc_mix + size_t(m) * size_t(OCULTO_DF2));
    uint4* dst = reinterpret_cast<uint4*>(taps_brutos + size_t(m) * size_t(DIM_CONTEXTO_DF2) +
                                          size_t(tap_idx) * size_t(OCULTO_DF2));
    for (int v = int(threadIdx.x); v < N_U4; v += 256) dst[v] = src[v];
}

// =================================================================================================
// 2. Preparo de entrada do bloco `[ancora_id, MASK × 7]` via gather INT8→BF16 em `embed_tokens`
// =================================================================================================

/**
 * Monta as `BLOCO_T_DF2 = 8` linhas `[ancora_id, MASK × 7]` em `residual_out` e já aplica `input_layernorm` da camada 0.
 *
 * @param ctrl controle device contendo `ancora_id`
 * @param embed_peso tabela INT8 `[VOCAB, H]` residente do alvo
 * @param embed_escala escalas FP32 `[VOCAB]` residentes do alvo
 * @param norm0_peso peso `layers.0.input_layernorm` BF16 `[H]`
 * @param residual_out destino residual inicial BF16 `[8, H]`
 * @param normado_out destino normalizado inicial BF16 `[8, H]`
 * @return void
 * @llmdoc Grid `(8)` × `256`. Funde gather INT8→BF16 e primeiro RMSNorm em 1 lançamento mantendo `residual_out` em
 *   registradores (`<= 2` `uint4`/thread) e `δ = 0` exato sobre a sequência de 2 kernels.
 */
__global__ void __launch_bounds__(256) dflash2_preparar_entrada_rmsnorm_bloco_w32(
    const ControlePassoDFlash2Dev* __restrict__ ctrl,
    const int8_t* __restrict__ embed_peso,
    const float* __restrict__ embed_escala,
    const uint16_t* __restrict__ norm0_peso,
    uint16_t* __restrict__ residual_out,
    uint16_t* __restrict__ normado_out) {
    static_assert(OCULTO_DF2 % 8 == 0 && (OCULTO_DF2 / 8) <= 512, "OCULTO_DF2 deve caber em <= 2 uint4 por thread");
    __shared__ float s_wave[8];

    const int t = int(blockIdx.x);
    if (t >= BLOCO_T_DF2) return;
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int32_t tok = (t == 0) ? ctrl->ancora_id : MASK_TOKEN_ID_DF2;
    const int32_t tok_clamp = (tok >= 0 && tok < int32_t(dimensoes_modelo::VOCABULARIO)) ? tok : 0;
    const float esc = embed_escala[tok_clamp];
    const int8_t* src = embed_peso + size_t(tok_clamp) * size_t(OCULTO_DF2);

    constexpr int N_U4 = OCULTO_DF2 / 8;
    uint4* res_ptr = reinterpret_cast<uint4*>(residual_out + size_t(t) * size_t(OCULTO_DF2));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(norm0_peso);
    uint4* norm_ptr = reinterpret_cast<uint4*>(normado_out + size_t(t) * size_t(OCULTO_DF2));

    auto carregar_u4_bf16 = [&](int v) -> uint4 {
        const int base = v * 8;
        uint32_t p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t b0 = df2_f32_para_bf16_rne(__fmul_rn(float(src[base + 2 * j]), esc));
            const uint16_t b1 = df2_f32_para_bf16_rne(__fmul_rn(float(src[base + 2 * j + 1]), esc));
            p[j] = df2_empacotar_bf16x2(b0, b1);
        }
        return make_uint4(p[0], p[1], p[2], p[3]);
    };

    uint4 reg0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg1 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < N_U4) {
        reg0 = carregar_u4_bf16(tid);
        res_ptr[tid] = reg0;
        sq += df2_soma_quad_u4_bf16(reg0);
    }
    if (tid + 256 < N_U4) {
        reg1 = carregar_u4_bf16(tid + 256);
        res_ptr[tid + 256] = reg1;
        sq += df2_soma_quad_u4_bf16(reg1);
    }

    sq = f3_qsahc::soma_wave32(sq);
    if (lane == 0) s_wave[wave] = sq;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_wave[w];
    const float inv_rms = rsqrtf(total * (1.0f / float(OCULTO_DF2)) + RMS_EPS_DF2);

    if (tid < N_U4) norm_ptr[tid] = df2_aplicar_rmsnorm_u4_bf16(reg0, w_ptr[tid], inv_rms);
    if (tid + 256 < N_U4) norm_ptr[tid + 256] = df2_aplicar_rmsnorm_u4_bf16(reg1, w_ptr[tid + 256], inv_rms);
}

// =================================================================================================
// 3. GEMMs densas MXFP4 W4A16 WMMA 16×16×16 (N16×K32, saída BF16, zero LDS, 0 B/lane)
// =================================================================================================

/**
 * Projeção densa MXFP4 W4A16 por WMMA `16×16×16` BF16→FP32→BF16 para `M_MAX = 8` linhas (zero LDS).
 *
 * @tparam K largura da entrada BF16 (múltiplo de 64)
 * @tparam ONDAS_BLK ondas de 32 threads por CTA (padrão 8 -> 256 threads = 128 linhas N por CTA)
 * @param W peso MXFP4 ladrilhado `[N/16][K/32][16][16 B]`
 * @param escala_e8m0 escalas E8M0 `[N/16][K/32][16 B]`
 * @param x ativação BF16 `[M_MAX, K]`
 * @param N linhas de saída (múltiplo de 16)
 * @param saida destino BF16 `[M_MAX, N]`
 * @param m_din_ptr ponteiro opcional device com `M` efetivo (`<= 8`); `nullptr` usa `M = 8` fixo
 * @return void
 * @llmdoc Grid `(ceil(N / (16 * ONDAS_BLK)))` × `(32 * ONDAS_BLK)`. Todos os `permlanex16` executam em wave32 cheia.
 */
template <int K, int ONDAS_BLK = 8>
__global__ void __launch_bounds__(ONDAS_BLK * 32) dflash2_gemm_mxfp4_bf16_w32(const uint8_t* __restrict__ W,
                                                                               const uint8_t* __restrict__ escala_e8m0,
                                                                               const uint16_t* __restrict__ x,
                                                                               int N,
                                                                               uint16_t* __restrict__ saida,
                                                                               const int32_t* __restrict__ m_din_ptr) {
    static_assert(K % 64 == 0, "K deve ser múltiplo de 64");
    constexpr int M_MAX = BLOCO_T_DF2;
    constexpr int M_PARES = M_MAX / 2;  // 4
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int m_efetivo = m_din_ptr ? min(max(*m_din_ptr, 0), M_MAX) : M_MAX;
    if (m_efetivo <= 0) return;

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int tile = int(blockIdx.x) * ONDAS_BLK + onda;
    const int num_tiles = N >> 4;
    if (tile >= num_tiles) return;

    const int m_linha = min(l16, m_efetivo - 1);
    const size_t base_e = (size_t(tile) * GRUPOS_K + size_t(metade)) * 16u + size_t(l16);
    const uint8_t* pw = W + base_e * 16u;
    const uint8_t* pe = escala_e8m0 + base_e;
    const uint16_t* pa = x + size_t(m_linha) * size_t(K);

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
        // Incondicional em wave32 cheia: evita s_and_saveexec_b32 ao redor de v_permlanex16_b32.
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
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, lote_real_m16::e2m1_16_para_bf16(w0.x, w0.y), ag0);
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, lote_real_m16::e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

        f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, lote_real_m16::e2m1_16_para_bf16(w1.x, w1.y), ag1);
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, lote_real_m16::e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
    }

    const int n = tile * 16 + l16;
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        const int m = 2 * i + metade;
        if (m < m_efetivo) saida[size_t(m) * size_t(N) + size_t(n)] = df2_f32_para_bf16_rne(acc[i]);
    }
}

/** Descritor compacto por valor (`320 B` em kernarg) para projeção e scatter KV de contexto das 5 camadas em lote. */
struct DescritorKvCtx5CamadasDF2 {
    const uint8_t* w_u4[CAMADAS_DF2];
    const uint8_t* esc_e8m0[CAMADAS_DF2];
    const uint16_t* k_norm[CAMADAS_DF2];
    uint16_t* k_cache[CAMADAS_DF2];
    uint16_t* v_cache[CAMADAS_DF2];
};

/**
 * Núcleo device Split-K `S = 4` intra-CTA (128 threads = 4 ondas, 1 tile `N = 16`) compartilhado pelas GEMMs MXFP4.
 *
 * @tparam K largura da entrada BF16 (múltiplo de 256)
 * @param W peso MXFP4 ladrilhado `[N/16][K/32][16][16 B]`
 * @param escala_e8m0 escalas E8M0 `[N/16][K/32][16 B]`
 * @param x ativação BF16 `[M_MAX, K]`
 * @param tile índice do ladrilho `N / 16`
 * @param m_efetivo linhas `M` ativas (`1..8`)
 * @param s_parcial LDS `[3][BLOCO_T_DF2][16]` para publicação das ondas `1..3`
 * @param acc_out acumulador FP32 da onda chamadora (onda 0 combina `acc_out + s_parcial[0..2]` após retorno)
 * @param onda_sk_override índice explícito de onda Split-K (`0..3`) quando um CTA de 8 ondas divide 2 tiles (`-1` = `threadIdx.x >> 5`)
 * @return void
 * @llmdoc Executa `__syncthreads()` ao final, entregando `s_parcial[0..2]` visível para a onda 0.
 */
template <int K>
__device__ __forceinline__ void df2_acumular_tile_splitk4(const uint8_t* __restrict__ W,
                                                          const uint8_t* __restrict__ escala_e8m0,
                                                          const uint16_t* __restrict__ x,
                                                          int tile,
                                                          int m_efetivo,
                                                          float (*s_parcial)[BLOCO_T_DF2][16],
                                                          f3_gdn::v8f32& acc_out,
                                                          int onda_sk_override = -1) {
    static_assert(K % 256 == 0, "K deve ser múltiplo de 256 para Split-K4");
    constexpr int M_MAX = BLOCO_T_DF2;
    constexpr int M_PARES = M_MAX / 2;
    constexpr int SPLIT_K = 4;
    constexpr int FATIAS64_POR_ONDA = (K / 64) / SPLIT_K;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int lane = int(threadIdx.x & 31u);
    const int onda = (onda_sk_override >= 0) ? onda_sk_override : int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;

    const int m_linha = min(l16, m_efetivo - 1);
    const int g64_ini = onda * FATIAS64_POR_ONDA;
    const size_t base_e = (size_t(tile) * GRUPOS_K + size_t(g64_ini * 2 + metade)) * 16u + size_t(l16);
    const uint8_t* pw = W + base_e * 16u;
    const uint8_t* pe = escala_e8m0 + base_e;
    const uint16_t* pa = x + size_t(m_linha) * size_t(K) + g64_ini * 64;

    uint4 w_meu = f3moe::carregar_peso<true>(pw);
    uint32_t e_meu = f3moe::carregar_escala<false>(pe);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int f = 0; f < FATIAS64_POR_ONDA; ++f) {
        const uint4 wc = w_meu;
        const uint32_t ec = e_meu;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < FATIAS64_POR_ONDA) {
            const size_t off_g = size_t(f + 1) * 32u;
            w_meu = f3moe::carregar_peso<true>(pw + off_g * 16u);
            e_meu = f3moe::carregar_escala<false>(pe + off_g);
            const int kf = (f + 1) * 64;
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
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, lote_real_m16::e2m1_16_para_bf16(w0.x, w0.y), ag0);
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, lote_real_m16::e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

        f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, lote_real_m16::e2m1_16_para_bf16(w1.x, w1.y), ag1);
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, lote_real_m16::e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) s_parcial[onda - 1][2 * i + metade][l16] = acc[i];
    }
    __syncthreads();
    acc_out = acc;
}

/**
 * Projeção densa MXFP4 W4A16 por WMMA `16×16×16` com Split-K `S = 4` intra-CTA (128 threads = 4 ondas, 1 tile N=16/CTA).
 *
 * @tparam K largura da entrada BF16 (múltiplo de 256)
 * @param W peso MXFP4 ladrilhado `[N/16][K/32][16][16 B]`
 * @param escala_e8m0 escalas E8M0 `[N/16][K/32][16 B]`
 * @param x ativação BF16 `[M_MAX, K]`
 * @param N linhas de saída (múltiplo de 16)
 * @param saida destino BF16 `[M_MAX, N]`
 * @param m_din_ptr ponteiro opcional device com `M` efetivo (`<= 8`); `nullptr` usa `M = 8` fixo
 * @return void
 * @llmdoc Grid `(N / 16)` × `128` (`1.536 B` de LDS para redução determinística `(s0+s1)+(s2+s3)`, `0 B/lane` spill).
 */
template <int K>
__global__ void __launch_bounds__(128) dflash2_gemm_mxfp4_splitk4_bf16_w32(const uint8_t* __restrict__ W,
                                                                           const uint8_t* __restrict__ escala_e8m0,
                                                                           const uint16_t* __restrict__ x,
                                                                           int N,
                                                                           uint16_t* __restrict__ saida,
                                                                           const int32_t* __restrict__ m_din_ptr) {
    constexpr int M_MAX = BLOCO_T_DF2;
    constexpr int M_PARES = M_MAX / 2;
    __shared__ float s_parcial[3][M_MAX][16];

    const int m_efetivo = m_din_ptr ? min(max(*m_din_ptr, 0), M_MAX) : M_MAX;
    if (m_efetivo <= 0) return;

    const int tile = int(blockIdx.x);
    if (tile >= (N >> 4)) return;

    f3_gdn::v8f32 acc;
    df2_acumular_tile_splitk4<K>(W, escala_e8m0, x, tile, m_efetivo, s_parcial, acc);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    if (onda == 0) {
        const int n = tile * 16 + l16;
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            if (m < m_efetivo) {
                const float soma = (acc[i] + s_parcial[0][m][l16]) + (s_parcial[1][m][l16] + s_parcial[2][m][l16]);
                saida[size_t(m) * size_t(N) + size_t(n)] = df2_f32_para_bf16_rne(soma);
            }
        }
    }
}

/**
 * Projeção MXFP4 Split-K4 `kv_ctx` em lote nas `CAMADAS_DF2 = 5` camadas em 1 lançamento (`160` CTAs saturando 40 CUs).
 *
 * @tparam K largura da entrada BF16 (`OCULTO_DF2`)
 * @param desc ponteiros de pesos `kv_ctx` das 5 camadas
 * @param x contexto normalizado BF16 `[M_MAX, OCULTO_DF2]`
 * @param saida_5cam destino BF16 `[CAMADAS_DF2, M_MAX, DIM_KV_CTX_DF2]`
 * @param m_din_ptr ponteiro device com `n_acc` (`1..8`)
 * @return void
 * @llmdoc Grid `(DIM_KV_CTX_DF2 / 16, CAMADAS_DF2)` × `128`. Reutiliza `x` na L2 para as 5 camadas e corta 4 kernels.
 */
template <int K>
__global__ void __launch_bounds__(128) dflash2_gemm_kv_ctx_5camadas_splitk4_bf16_w32(
    DescritorKvCtx5CamadasDF2 desc,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ saida_5cam,
    const int32_t* __restrict__ m_din_ptr) {
    constexpr int M_MAX = BLOCO_T_DF2;
    constexpr int M_PARES = M_MAX / 2;
    constexpr int N = DIM_KV_CTX_DF2;
    __shared__ float s_parcial[3][M_MAX][16];

    const int m_efetivo = m_din_ptr ? min(max(*m_din_ptr, 0), M_MAX) : M_MAX;
    if (m_efetivo <= 0) return;

    const int tile = int(blockIdx.x);
    const int cam = int(blockIdx.y);
    if (tile >= (N >> 4) || cam >= CAMADAS_DF2) return;

    f3_gdn::v8f32 acc;
    df2_acumular_tile_splitk4<K>(desc.w_u4[cam], desc.esc_e8m0[cam], x, tile, m_efetivo, s_parcial, acc);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    if (onda == 0) {
        uint16_t* saida = saida_5cam + size_t(cam) * size_t(M_MAX) * size_t(N);
        const int n = tile * 16 + l16;
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            if (m < m_efetivo) {
                const float soma = (acc[i] + s_parcial[0][m][l16]) + (s_parcial[1][m][l16] + s_parcial[2][m][l16]);
                saida[size_t(m) * size_t(N) + size_t(n)] = df2_f32_para_bf16_rne(soma);
            }
        }
    }
}

/**
 * Projeção MXFP4 Split-K4 `kernel_projection` fundida com `conv_pre` (`k=2, g=16`) nos ladrilhos `tile < G / 8`.
 *
 * @param W peso MXFP4 `[CONV_PROJ_N_DF2/16][H/32][16][16 B]` com `[0..2*G)` permutado em `[pre_k0[8], pre_k1[8]]`
 * @param escala_e8m0 escalas E8M0 correspondentes
 * @param normado ativação normalizada BF16 `[8, H]`
 * @param base_pre peso `base_kernel[0]` BF16 `[2, H]`
 * @param conv_din_out destino BF16 `[8, CONV_PROJ_N_DF2]` (recebe `[2*G..4*G)` para `conv_pos`)
 * @param conv_pre_out destino BF16 `[8, H]` pronto para `qkv_proj` ou `gate_up_swiglu`
 * @return void
 * @llmdoc Grid `(CONV_PROJ_N_DF2 / 16)` × `128`. Elimina 10 lançamentos `dflash2_conv_pre_bf16_w32` por passo DFlash2
 *   com `δ = 0` exato e `0` bytes extras de LDS.
 */
__global__ void __launch_bounds__(128) dflash2_conv_proj_pre_splitk4_bf16_w32(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ escala_e8m0,
    const uint16_t* __restrict__ normado,
    const uint16_t* __restrict__ base_pre,
    uint16_t* __restrict__ conv_din_out,
    uint16_t* __restrict__ conv_pre_out) {
    static_assert(CONV_GRUPOS_DF2 % 8 == 0, "CONV_GRUPOS_DF2 deve ser múltiplo de 8");
    constexpr int M_MAX = BLOCO_T_DF2;
    constexpr int M_PARES = M_MAX / 2;
    constexpr int TILES_PRE = CONV_GRUPOS_DF2 / 8;
    __shared__ float s_parcial[3][M_MAX][16];

    const int tile = int(blockIdx.x);
    if (tile >= (CONV_PROJ_N_DF2 >> 4)) return;

    f3_gdn::v8f32 acc;
    df2_acumular_tile_splitk4<OCULTO_DF2>(W, escala_e8m0, normado, tile, M_MAX, s_parcial, acc);

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda = tid >> 5;
    const int l16 = lane & 15;
    const int metade = lane >> 4;

    if (tile >= TILES_PRE) {
        if (onda == 0) {
            const int n = tile * 16 + l16;
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                const int m = 2 * i + metade;
                const float soma = (acc[i] + s_parcial[0][m][l16]) + (s_parcial[1][m][l16] + s_parcial[2][m][l16]);
                conv_din_out[size_t(m) * size_t(CONV_PROJ_N_DF2) + size_t(n)] = df2_f32_para_bf16_rne(soma);
            }
        }
        return;
    }

    if (onda == 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const int m = 2 * i + metade;
            const float soma = (acc[i] + s_parcial[0][m][l16]) + (s_parcial[1][m][l16] + s_parcial[2][m][l16]);
            s_parcial[0][m][l16] = df2_bf16_para_f32(df2_f32_para_bf16_rne(soma));
        }
    }
    __syncthreads();

    // 128 threads = 8 linhas × 16 uint4 (128 canais BF16 = 8 grupos × 16 canais pertencentes a este tile).
    const int linha = tid >> 4;
    const int v_loc = tid & 15;
    const int g_loc = v_loc >> 1;
    const int v = tile * 16 + v_loc;
    const bool tem_ant = (linha >= 1);

    const uint4* x_cur = reinterpret_cast<const uint4*>(normado + size_t(linha) * size_t(OCULTO_DF2));
    const uint4* x_ant = tem_ant
        ? reinterpret_cast<const uint4*>(normado + size_t(linha - 1) * size_t(OCULTO_DF2))
        : x_cur;
    const uint4* b0 = reinterpret_cast<const uint4*>(base_pre);
    const uint4* b1 = reinterpret_cast<const uint4*>(base_pre + size_t(OCULTO_DF2));
    uint4* dst = reinterpret_cast<uint4*>(conv_pre_out + size_t(linha) * size_t(OCULTO_DF2));

    const float d0 = s_parcial[0][linha][g_loc];
    const float d1 = tem_ant ? s_parcial[0][linha][8 + g_loc] : 0.0f;
    dst[v] = df2_conv2_u4_bf16(x_cur[v], b0[v], d0, tem_ant,
                               tem_ant ? x_ant[v] : make_uint4(0u, 0u, 0u, 0u),
                               tem_ant ? b1[v] : make_uint4(0u, 0u, 0u, 0u), d1);
}

/**
 * Projeção densa MXFP4 W4A16 por WMMA `16×16×16` em bloco completo (`M_BLOCO = 16`) para semente de cauda do prefill.
 *
 * @tparam K largura da entrada BF16 (múltiplo de 64)
 * @tparam ONDAS_BLK ondas de 32 threads por CTA (4 ou 8)
 * @param W peso MXFP4 ladrilhado `[N/16][K/32][16][16 B]`
 * @param escala_e8m0 escalas E8M0 `[N/16][K/32][16 B]`
 * @param x ativação BF16 `[M_total, K]`
 * @param N linhas de saída (múltiplo de 16)
 * @param M_total número de tokens da cauda (`1..JANELA_SWA_DF2`)
 * @param saida destino BF16 `[M_total, N]`
 * @return void
 * @llmdoc Grid `(ceil(N / (16 * ONDAS_BLK)), ceil(M_total / 16))` × `(32 * ONDAS_BLK)`. Usa os 16×16×16 inteiros
 *   (`M_PARES = 8` no mesmo `v8f32` sem VGPR extra, 0 B/lane) com `v_permlanex16` incondicional em wave32 cheia.
 */
template <int K, int ONDAS_BLK = 8>
__global__ void __launch_bounds__(ONDAS_BLK * 32) dflash2_gemm_mxfp4_prefill_w32(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ escala_e8m0,
    const uint16_t* __restrict__ x,
    int N,
    int M_total,
    uint16_t* __restrict__ saida) {
    static_assert(K % 64 == 0, "K deve ser múltiplo de 64");
    constexpr int M_PARES = 8;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int m_base = int(blockIdx.y) * 16;
    if (m_base >= M_total) return;

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int tile = int(blockIdx.x) * ONDAS_BLK + onda;
    const int num_tiles = N >> 4;
    if (tile >= num_tiles) return;

    const int m_linha = min(m_base + l16, M_total - 1);
    const size_t base_e = (size_t(tile) * GRUPOS_K + size_t(metade)) * 16u + size_t(l16);
    const uint8_t* pw = W + base_e * 16u;
    const uint8_t* pe = escala_e8m0 + base_e;
    const uint16_t* pa = x + size_t(m_linha) * size_t(K);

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
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, lote_real_m16::e2m1_16_para_bf16(w0.x, w0.y), ag0);
        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, lote_real_m16::e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

        f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, lote_real_m16::e2m1_16_para_bf16(w1.x, w1.y), ag1);
        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, lote_real_m16::e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
    }

    const int n = tile * 16 + l16;
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        const int m = m_base + 2 * i + metade;
        if (m < M_total) saida[size_t(m) * size_t(N) + size_t(n)] = df2_f32_para_bf16_rne(acc[i]);
    }
}

/**
 * MLP fundida MXFP4 `silu(x @ W_gate^T) * (x @ W_up^T)` em 1 único lançamento WMMA `16×16×16` (zero LDS).
 *
 * @tparam K largura da entrada (`OCULTO_DF2`)
 * @tparam ONDAS_BLK ondas de 32 threads por CTA (padrão 8)
 * @param W_gate peso MXFP4 `gate_proj` `[I/16][K/32][16][16 B]`
 * @param E_gate escalas E8M0 `gate_proj`
 * @param W_up peso MXFP4 `up_proj` `[I/16][K/32][16][16 B]`
 * @param E_up escalas E8M0 `up_proj`
 * @param x ativação BF16 `[8, K]`
 * @param I largura intermediária (`INTERMEDIARIA_DF2`)
 * @param saida destino BF16 `[8, I]` pronto para `down_proj`
 * @return void
 * @llmdoc Elimina a escrita/leitura de `[8, 2*I]` na LPDDR5X e compartilha a leitura de `x` entre `gate` e `up`.
 */
template <int K, int ONDAS_BLK = 8>
__global__ void __launch_bounds__(ONDAS_BLK * 32) dflash2_gemm_mxfp4_gate_up_swiglu_bf16_w32(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ E_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ E_up,
    const uint16_t* __restrict__ x,
    int I,
    uint16_t* __restrict__ saida) {
    static_assert(K % 64 == 0, "K deve ser múltiplo de 64");
    constexpr int M_MAX = BLOCO_T_DF2;
    constexpr int M_PARES = M_MAX / 2;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int tile = int(blockIdx.x) * ONDAS_BLK + onda;
    const int num_tiles = I >> 4;
    if (tile >= num_tiles) return;

    const int m_linha = min(l16, M_MAX - 1);
    const size_t base_e = (size_t(tile) * GRUPOS_K + size_t(metade)) * 16u + size_t(l16);
    const uint8_t* pwg = W_gate + base_e * 16u;
    const uint8_t* peg = E_gate + base_e;
    const uint8_t* pwu = W_up + base_e * 16u;
    const uint8_t* peu = E_up + base_e;
    const uint16_t* pa = x + size_t(m_linha) * size_t(K);

    uint4 wg_meu = f3moe::carregar_peso<true>(pwg);
    uint32_t eg_meu = f3moe::carregar_escala<false>(peg);
    uint4 wu_meu = f3moe::carregar_peso<true>(pwu);
    uint32_t eu_meu = f3moe::carregar_escala<false>(peu);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc_g = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
    f3_gdn::v8f32 acc_u = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
        const uint4 wgc = wg_meu;
        const uint32_t egc = eg_meu;
        const uint4 wuc = wu_meu;
        const uint32_t euc = eu_meu;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (g64 + 1 < NBLOCOS64) {
            const size_t off_g = size_t(g64 + 1) * 32u;
            wg_meu = f3moe::carregar_peso<true>(pwg + off_g * 16u);
            eg_meu = f3moe::carregar_escala<false>(peg + off_g);
            wu_meu = f3moe::carregar_peso<true>(pwu + off_g * 16u);
            eu_meu = f3moe::carregar_escala<false>(peu + off_g);
            const int kf = (g64 + 1) * 64;
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }

        auto acumular = [&](const uint4 wc, const uint32_t ec, f3_gdn::v8f32& acc) {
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
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, lote_real_m16::e2m1_16_para_bf16(w0.x, w0.y), ag0);
            ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, lote_real_m16::e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

            f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, lote_real_m16::e2m1_16_para_bf16(w1.x, w1.y), ag1);
            ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, lote_real_m16::e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
        };

        acumular(wgc, egc, acc_g);
        acumular(wuc, euc, acc_u);
    }

    const int n = tile * 16 + l16;
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        const int m = 2 * i + metade;
        const float g = acc_g[i];
        const float y = (g / (1.0f + expf(-g))) * acc_u[i];
        saida[size_t(m) * size_t(I) + size_t(n)] = df2_f32_para_bf16_rne(y);
    }
}

// =================================================================================================
// 4. RMSNorm, Convolução dinâmica causal agrupada e Fusão pós-conv + residual + RMSNorm (wave32)
// =================================================================================================

/**
 * RMSNorm BF16 vetorizado em `uint4` (acumulação FP32, wave32, suporta `m_din_ptr` para HIP Graph).
 *
 * @param x entrada BF16 `[M, OCULTO_DF2]`
 * @param peso peso RMSNorm BF16 `[OCULTO_DF2]`
 * @param saida saída BF16 `[M, OCULTO_DF2]`
 * @param m_din_ptr ponteiro opcional device com `M` efetivo (`nullptr` -> `M = BLOCO_T_DF2`)
 * @return void
 * @llmdoc Grid `(BLOCO_T_DF2)` × `256` (8 waves32). Sem offset `+1`.
 */
__global__ void __launch_bounds__(256) dflash2_rmsnorm_bf16_w32(const uint16_t* __restrict__ x,
                                                                const uint16_t* __restrict__ peso,
                                                                uint16_t* __restrict__ saida,
                                                                const int32_t* __restrict__ m_din_ptr) {
    __shared__ float s_wave[8];
    const int m = int(blockIdx.x);
    const int m_ef = m_din_ptr ? min(max(*m_din_ptr, 0), BLOCO_T_DF2) : BLOCO_T_DF2;
    if (m >= m_ef) return;

    constexpr int N_U4 = OCULTO_DF2 / 8;
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint4* x_ptr = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(OCULTO_DF2));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(peso);
    uint4* y_ptr = reinterpret_cast<uint4*>(saida + size_t(m) * size_t(OCULTO_DF2));

    float sq = 0.0f;
    for (int v = tid; v < N_U4; v += 256) sq += df2_soma_quad_u4_bf16(x_ptr[v]);
    sq = f3_qsahc::soma_wave32(sq);
    if (lane == 0) s_wave[wave] = sq;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_wave[w];
    const float inv_rms = rsqrtf(total * (1.0f / float(OCULTO_DF2)) + RMS_EPS_DF2);

    for (int v = tid; v < N_U4; v += 256) y_ptr[v] = df2_aplicar_rmsnorm_u4_bf16(x_ptr[v], w_ptr[v], inv_rms);
}

/**
 * RMSNorm BF16 em lote arbitrário (`1..JANELA_SWA_DF2`) suportando execução no lugar (`x == saida`) para o prefill.
 *
 * @param x entrada BF16 `[M_total, OCULTO_DF2]`
 * @param peso peso RMSNorm BF16 `[OCULTO_DF2]`
 * @param saida saída BF16 `[M_total, OCULTO_DF2]` (pode coincidir com `x`)
 * @param M_total número de linhas válidas
 * @return void
 * @llmdoc Grid `(M_total)` × `256`. Seguro in-place porque a barreira `__syncthreads()` separa leitura e escrita.
 */
__global__ void __launch_bounds__(256) dflash2_rmsnorm_prefill_bf16_w32(const uint16_t* x,
                                                                        const uint16_t* __restrict__ peso,
                                                                        uint16_t* saida,
                                                                        int M_total) {
    __shared__ float s_wave[8];
    const int m = int(blockIdx.x);
    if (m >= M_total) return;

    constexpr int N_U4 = OCULTO_DF2 / 8;
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint4* x_ptr = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(OCULTO_DF2));
    const uint4* w_ptr = reinterpret_cast<const uint4*>(peso);
    uint4* y_ptr = reinterpret_cast<uint4*>(saida + size_t(m) * size_t(OCULTO_DF2));

    float sq = 0.0f;
    for (int v = tid; v < N_U4; v += 256) sq += df2_soma_quad_u4_bf16(x_ptr[v]);
    sq = f3_qsahc::soma_wave32(sq);
    if (lane == 0) s_wave[wave] = sq;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_wave[w];
    const float inv_rms = rsqrtf(total * (1.0f / float(OCULTO_DF2)) + RMS_EPS_DF2);

    for (int v = tid; v < N_U4; v += 256) y_ptr[v] = df2_aplicar_rmsnorm_u4_bf16(x_ptr[v], w_ptr[v], inv_rms);
}

/**
 * Funde pós-conv (`lado 1` de `proj_din`, `base_kernel[1]`), soma in-place em `residual` e próximo `RMSNorm`.
 *
 * @param oculto_sub saída da subcamada BF16 `[8, H]`
 * @param proj_din coeficientes dinâmicos BF16 `[8, 4 * CONV_GRUPOS_DF2]`
 * @param base_pos peso base BF16 `[2, H]` (`base_kernel[1]`)
 * @param residual acumulador residual BF16 `[8, H]` atualizado in-place
 * @param norm_peso peso RMSNorm BF16 `[H]` (ou `nullptr` para atualizar apenas `residual`)
 * @param normed_out saída normalizada BF16 `[8, H]` (ignorada quando `norm_peso == nullptr`)
 * @return void
 * @llmdoc Grid `(8)` × `256`. Reduz 3 passadas de memória para 1 passada única na LPDDR5X.
 */
__global__ void __launch_bounds__(256) dflash2_conv_pos_add_rmsnorm_bf16_w32(const uint16_t* __restrict__ oculto_sub,
                                                                             const uint16_t* __restrict__ proj_din,
                                                                             const uint16_t* __restrict__ base_pos,
                                                                             uint16_t* __restrict__ residual,
                                                                             const uint16_t* __restrict__ norm_peso,
                                                                             uint16_t* __restrict__ normed_out) {
    __shared__ float s_wave[8];
    const int linha = int(blockIdx.x);
    if (linha >= BLOCO_T_DF2) return;
    const bool tem_ant = (linha >= 1);
    constexpr int N_U4 = OCULTO_DF2 / 8;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint4* x_cur = reinterpret_cast<const uint4*>(oculto_sub + size_t(linha) * size_t(OCULTO_DF2));
    const uint4* x_ant = tem_ant ? reinterpret_cast<const uint4*>(oculto_sub + size_t(linha - 1) * size_t(OCULTO_DF2)) : x_cur;
    const uint4* b0 = reinterpret_cast<const uint4*>(base_pos);
    const uint4* b1 = reinterpret_cast<const uint4*>(base_pos + size_t(OCULTO_DF2));
    const uint16_t* din = proj_din + size_t(linha) * size_t(CONV_PROJ_N_DF2);
    uint4* res = reinterpret_cast<uint4*>(residual + size_t(linha) * size_t(OCULTO_DF2));

    auto calc_res = [&](int v) -> uint4 {
        const int grp = v >> 1;
        const float d0 = df2_bf16_para_f32(din[2 * CONV_GRUPOS_DF2 + grp]);
        const float d1 = tem_ant ? df2_bf16_para_f32(din[3 * CONV_GRUPOS_DF2 + grp]) : 0.0f;
        const uint4 yc = df2_conv2_u4_bf16(x_cur[v], b0[v], d0, tem_ant,
                                           tem_ant ? x_ant[v] : make_uint4(0u, 0u, 0u, 0u),
                                           tem_ant ? b1[v] : make_uint4(0u, 0u, 0u, 0u), d1);
        return df2_somar_u4_bf16(res[v], yc);
    };

    if (norm_peso == nullptr) {
        for (int v = tid; v < N_U4; v += 256) res[v] = calc_res(v);
        return;
    }

    float sq = 0.0f;
    for (int v = tid; v < N_U4; v += 256) {
        const uint4 rv = calc_res(v);
        res[v] = rv;
        sq += df2_soma_quad_u4_bf16(rv);
    }
    sq = f3_qsahc::soma_wave32(sq);
    if (lane == 0) s_wave[wave] = sq;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_wave[w];
    const float inv_rms = rsqrtf(total * (1.0f / float(OCULTO_DF2)) + RMS_EPS_DF2);

    const uint4* w_ptr = reinterpret_cast<const uint4*>(norm_peso);
    uint4* n_ptr = reinterpret_cast<uint4*>(normed_out + size_t(linha) * size_t(OCULTO_DF2));
    for (int v = tid; v < N_U4; v += 256) n_ptr[v] = df2_aplicar_rmsnorm_u4_bf16(res[v], w_ptr[v], inv_rms);
}

// =================================================================================================
// 5. Cache KV circular SWA-2048 + RoPE NeoX + Atenção GQA online-softmax (wave32, 100% HIP Graph)
// =================================================================================================

/**
 * Aplica `k_norm` + RoPE NeoX e grava no anel circular SWA-2048 `(pos % ANEL_SWA_DF2)` nas 5 camadas em 1 lançamento.
 *
 * @param kv_proj_5cam saída de `dflash2_gemm_kv_ctx_5camadas_splitk4_bf16_w32` BF16 `[5, 8, 2 * DIM_KV_DF2]`
 * @param desc ponteiros de `k_norm`, `k_cache` e `v_cache` das 5 camadas
 * @param ctrl controle device contendo `pos_ctx` e `n_acc` (`0..8`)
 * @return void
 * @llmdoc Grid `(BLOCO_T_DF2, CABECAS_KV_DF2, CAMADAS_DF2)` × `32` (`80` waves32). Substitui 5 lançamentos separados.
 */
__global__ void __launch_bounds__(32) dflash2_kv_ctx_norm_rope_scatter_5camadas_w32(
    const uint16_t* __restrict__ kv_proj_5cam,
    DescritorKvCtx5CamadasDF2 desc,
    const ControlePassoDFlash2Dev* __restrict__ ctrl) {
    const int t = int(blockIdx.x);
    const int h_kv = int(blockIdx.y);
    const int cam = int(blockIdx.z);
    const uint32_t lane = threadIdx.x;
    const int n_acc = min(max(ctrl->n_acc, 0), BLOCO_T_DF2);
    if (t >= n_acc || h_kv >= CABECAS_KV_DF2 || cam >= CAMADAS_DF2) return;

    const int64_t pos = int64_t(ctrl->pos_ctx) + int64_t(t);
    if (pos < 0) return;
    const uint32_t slot_fis = uint32_t(pos % int64_t(ANEL_SWA_DF2));

    const uint16_t* kv_proj = kv_proj_5cam + size_t(cam) * size_t(BLOCO_T_DF2) * size_t(DIM_KV_CTX_DF2);
    const uint16_t* k_in = kv_proj + size_t(t) * size_t(DIM_KV_CTX_DF2) + size_t(h_kv) * 128u;
    const uint16_t* v_in = kv_proj + size_t(t) * size_t(DIM_KV_CTX_DF2) + size_t(CABECAS_KV_DF2 + h_kv) * 128u;
    const size_t dst_off = (size_t(slot_fis) * size_t(CABECAS_KV_DF2) + size_t(h_kv)) * 128u;

    uint16_t* k_cache = desc.k_cache[cam];
    uint16_t* v_cache = desc.v_cache[cam];
    df2_norm_rope_cabeca128_w32(k_in, desc.k_norm[cam], pos, lane, k_cache + dst_off);
    v_cache[dst_off + lane] = v_in[lane];
    v_cache[dst_off + lane + 32u] = v_in[lane + 32u];
    v_cache[dst_off + lane + 64u] = v_in[lane + 64u];
    v_cache[dst_off + lane + 96u] = v_in[lane + 96u];
}

/**
 * Semeia o anel circular SWA-2048 com até `JANELA_SWA_DF2` tokens da cauda do prefill aplicando `k_norm` + RoPE NeoX.
 *
 * @param kv_proj saída de `kv_ctx_mxfp4` BF16 `[n_tokens, 2 * DIM_KV_DF2]`
 * @param k_norm_peso peso `k_norm` BF16 `[128]`
 * @param k_cache cache K circular BF16 `[ANEL_SWA_DF2, CABECAS_KV_DF2, 128]`
 * @param v_cache cache V circular BF16 `[ANEL_SWA_DF2, CABECAS_KV_DF2, 128]`
 * @param pos_inicio posição absoluta do primeiro token em `kv_proj`
 * @param n_tokens quantidade de tokens (`1..JANELA_SWA_DF2`)
 * @return void
 * @llmdoc Grid `(n_tokens, CABECAS_KV_DF2)` × `32`.
 */
__global__ void __launch_bounds__(32) dflash2_kv_ctx_prefill_norm_rope_scatter_w32(
    const uint16_t* __restrict__ kv_proj,
    const uint16_t* __restrict__ k_norm_peso,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int32_t pos_inicio,
    int32_t n_tokens) {
    const int t = int(blockIdx.x);
    const int h_kv = int(blockIdx.y);
    const uint32_t lane = threadIdx.x;
    if (t >= n_tokens || h_kv >= CABECAS_KV_DF2) return;

    const int64_t pos = int64_t(pos_inicio) + int64_t(t);
    if (pos < 0) return;
    const uint32_t slot_fis = uint32_t(pos % int64_t(ANEL_SWA_DF2));

    const uint16_t* k_in = kv_proj + size_t(t) * size_t(DIM_KV_CTX_DF2) + size_t(h_kv) * 128u;
    const uint16_t* v_in = kv_proj + size_t(t) * size_t(DIM_KV_CTX_DF2) + size_t(CABECAS_KV_DF2 + h_kv) * 128u;
    const size_t dst_off = (size_t(slot_fis) * size_t(CABECAS_KV_DF2) + size_t(h_kv)) * 128u;

    df2_norm_rope_cabeca128_w32(k_in, k_norm_peso, pos, lane, k_cache + dst_off);
    v_cache[dst_off + lane] = v_in[lane];
    v_cache[dst_off + lane + 32u] = v_in[lane + 32u];
    v_cache[dst_off + lane + 64u] = v_in[lane + 64u];
    v_cache[dst_off + lane + 96u] = v_in[lane + 96u];
}

/**
 * Atenção GQA direta sobre o anel circular SWA-2048 + bloco de ruído `T=8` fundida com `q_norm`/`k_norm` + RoPE NeoX.
 *
 * @param qkv entrada projetada BF16 `[8, DIM_QKV_DF2]`
 * @param q_norm_peso peso `q_norm` BF16 `[128]`
 * @param k_norm_peso peso `k_norm` BF16 `[128]`
 * @param k_cache cache K circular BF16 `[ANEL_SWA_DF2, CABECAS_KV_DF2, 128]`
 * @param v_cache cache V circular BF16 `[ANEL_SWA_DF2, CABECAS_KV_DF2, 128]`
 * @param saida saída atenção BF16 `[8, DIM_Q_DF2]`
 * @param ctrl controle device (`pos_bloco`, `pos_ctx_validos` já respeitando rewind SWA-2048)
 * @return void
 * @llmdoc Grid `(CABECAS_Q_DF2, BLOCO_T_DF2)` × `128` (4 waves32 cooperativas por `(h_q, tq)`).
 *   Elimina 5 lançamentos `dflash2_qkv_norm_rope_w32` e os buffers `q_rot`/`k_ruido`/`v_ruido` mantendo `δ = 0`.
 */
__global__ void __launch_bounds__(128) dflash2_qkv_rope_attn_swa_w32(const uint16_t* __restrict__ qkv,
                                                                     const uint16_t* __restrict__ q_norm_peso,
                                                                     const uint16_t* __restrict__ k_norm_peso,
                                                                     const uint16_t* __restrict__ k_cache,
                                                                     const uint16_t* __restrict__ v_cache,
                                                                     uint16_t* __restrict__ saida,
                                                                     const ControlePassoDFlash2Dev* __restrict__ ctrl) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    const int h_q = int(blockIdx.x);
    const int tq = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = uint32_t(tid & 31);

    const size_t off_q_out = (size_t(tq) * size_t(CABECAS_Q_DF2) + size_t(h_q)) * 128u;
    const int h_kv = h_q / RAZAO_GQA_DF2;
    constexpr float ESCALA = 0.08838834764831845f;  // 1 / sqrt(128)

    const int64_t pos_bloco = int64_t(ctrl->pos_bloco);
    const int64_t pos_ctx_fim = min(int64_t(ctrl->pos_ctx_validos), pos_bloco);
    const int64_t pos_q = pos_bloco + int64_t(tq);
    const int64_t pos_ctx_base = max<int64_t>(0, int64_t(ctrl->pos_ctx_base));
    const int64_t pos_ctx_ini = max(pos_ctx_base, pos_ctx_fim - int64_t(JANELA_SWA_DF2));
    const int64_t pos_swa_min = max<int64_t>(0, pos_q - int64_t(JANELA_SWA_DF2) + 1);
    const int64_t pos_vis_ini = max(pos_ctx_ini, pos_swa_min);
    const int32_t n_ctx_vis = (pos_ctx_fim > pos_vis_ini) ? int32_t(pos_ctx_fim - pos_vis_ini) : 0;
    const int32_t n_ruido_vis = BLOCO_CAUSAL_DF2 ? int32_t(tq + 1) : int32_t(BLOCO_T_DF2);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    const uint16_t* q_src = qkv + size_t(tq) * size_t(DIM_QKV_DF2) + size_t(h_q) * 128u;
    df2_norm_rope_cabeca128_regs_w32(q_src, q_norm_peso, pos_q, lane, q0, q1, q2, q3);
    q0 *= ESCALA;
    q1 *= ESCALA;
    q2 *= ESCALA;
    q3 *= ESCALA;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto acumular_kv_regs = [&](float k0, float k1, float k2, float k3, const uint16_t* v_ptr) {
        const float dot_p = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        const float score = f3_qsahc::soma_wave32(dot_p);
        const float m_novo = fmaxf(m_val, score);
        const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - m_novo);
        const float beta = expf(score - m_novo);
        l_val = fmaf(l_val, alpha, beta);
        o0 = fmaf(beta, df2_bf16_para_f32(v_ptr[lane]), o0 * alpha);
        o1 = fmaf(beta, df2_bf16_para_f32(v_ptr[lane + 32u]), o1 * alpha);
        o2 = fmaf(beta, df2_bf16_para_f32(v_ptr[lane + 64u]), o2 * alpha);
        o3 = fmaf(beta, df2_bf16_para_f32(v_ptr[lane + 96u]), o3 * alpha);
        m_val = m_novo;
    };

    for (int32_t i = int32_t(wave); i < n_ctx_vis; i += 4) {
        const int64_t pos_k = pos_vis_ini + int64_t(i);
        const uint32_t slot_fis = uint32_t(pos_k % int64_t(ANEL_SWA_DF2));
        const size_t off_kv = (size_t(slot_fis) * size_t(CABECAS_KV_DF2) + size_t(h_kv)) * 128u;
        const uint16_t* k_ptr = k_cache + off_kv;
        acumular_kv_regs(df2_bf16_para_f32(k_ptr[lane]), df2_bf16_para_f32(k_ptr[lane + 32u]),
                         df2_bf16_para_f32(k_ptr[lane + 64u]), df2_bf16_para_f32(k_ptr[lane + 96u]),
                         v_cache + off_kv);
    }

    for (int32_t tk = int32_t(wave); tk < n_ruido_vis; tk += 4) {
        const uint16_t* linha_qkv = qkv + size_t(tk) * size_t(DIM_QKV_DF2);
        const uint16_t* k_src = linha_qkv + size_t(CABECAS_Q_DF2 + h_kv) * 128u;
        const uint16_t* v_src = linha_qkv + size_t(CABECAS_Q_DF2 + CABECAS_KV_DF2 + h_kv) * 128u;
        float kr0 = 0.0f, kr1 = 0.0f, kr2 = 0.0f, kr3 = 0.0f;
        df2_norm_rope_cabeca128_regs_w32(k_src, k_norm_peso, pos_bloco + int64_t(tk), lane, kr0, kr1, kr2, kr3);
        acumular_kv_regs(kr0, kr1, kr2, kr3, v_src);
    }

    if (lane == 0u) {
        s_m[wave] = m_val;
        s_l[wave] = l_val;
    }
    s_o[wave][lane] = o0;
    s_o[wave][lane + 32u] = o1;
    s_o[wave][lane + 64u] = o2;
    s_o[wave][lane + 96u] = o3;
    __syncthreads();

    if (wave == 0) {
        float m_tot = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w_f[4];
        float l_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_f[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_tot) : 0.0f;
            l_tot = fmaf(s_l[w], w_f[w], l_tot);
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        uint16_t* dst = saida + off_q_out;
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t idx = lane + k * 32u;
            const float v = (s_o[0][idx] * w_f[0] + s_o[1][idx] * w_f[1]) +
                            (s_o[2][idx] * w_f[2] + s_o[3][idx] * w_f[3]);
            dst[idx] = df2_f32_para_bf16_rne(v * inv_l);
        }
    }
}

// =================================================================================================
// 6. Cabeça podada INT8 Top-16 nas GAMMA = 7 linhas de máscara + CandidateSelector (wave32)
// =================================================================================================

/** Número de blocos INT8 de 128 threads na Fase 1 do fallback INT8 Top-16 (80 blocos = 2 por CU em 40 CUs). */
inline constexpr int DF2_CABECA_BLOCOS = 80;
/** Blocos extras reservados para a cauda privada INT8 (escala máxima de alocação `parc_ids_dev_`/`parc_vals_dev_`). */
inline constexpr int DF2_CABECA_BLOCOS_CAUDA = 6;
/** Total máximo de blocos parciais alocados para a Fase 2 (`80 + 6 = 86`). */
inline constexpr int DF2_CABECA_BLOCOS_MAX = DF2_CABECA_BLOCOS + DF2_CABECA_BLOCOS_CAUDA;

/** Blocos extras de `seletor_h_proj` (`256 / 16 = 16` tiles Split-K4 de 4 ondas) no fallback INT8 de 128 threads. */
inline constexpr int DF2_SELETOR_H_BLOCOS = SELETOR_RANK_DF2 / 16;

/** Blocos MXFP4 de 256 threads (8 ondas) na Fase 1 híbrida Top-16 (40 CTAs × 8 ondas = 320 ondas, Occ 3 -> 6). */
inline constexpr int DF2_CABECA_BLOCOS_MX = 40;
/** Blocos extras de 256 threads (8 ondas) da cauda privada INT8 (3 CTAs × 8 ondas × 11 tiles = 264 tiles = 4224 linhas). */
inline constexpr int DF2_CABECA_BLOCOS_CAUDA_MX = 3;
/** Total máximo de blocos parciais de 256 threads na Fase 1 híbrida (`40 + 3 = 43 <= DF2_CABECA_BLOCOS_MAX`). */
inline constexpr int DF2_CABECA_BLOCOS_MAX_MX = DF2_CABECA_BLOCOS_MX + DF2_CABECA_BLOCOS_CAUDA_MX;
/** Blocos de 256 threads de `seletor_h_proj` (`16` tiles Split-K4 / `2` tiles por CTA de 8 ondas = `8` blocos). */
inline constexpr int DF2_SELETOR_H_BLOCOS_MX = DF2_SELETOR_H_BLOCOS / 2;

/**
 * Insere candidato `(cand_v, cand_id)` em `val_arr[0..15]` / `id_arr[0..15]` na LDS em ordem decrescente estrita
 * (com desempate determinístico por menor `tok_id` em valores idênticos), sem array local indexado dinamicamente.
 *
 * @param val_arr arranjo Top-16 de valores em LDS
 * @param id_arr arranjo Top-16 de IDs em LDS
 * @param cand_v logit candidato
 * @param cand_id token ID candidato
 * @return void
 * @llmdoc Roda na lane 0 sobre LDS para evitar spill de registradores (`0 B/lane`).
 */
__device__ __forceinline__ void df2_inserir_topk16_lds(float* val_arr, int32_t* id_arr, float cand_v, int32_t cand_id) {
    if (cand_id < 0) return;
    if (!(cand_v > val_arr[15] || (cand_v == val_arr[15] && cand_id < id_arr[15]))) return;
    for (int j = 0; j < 16; ++j) {
        if (id_arr[j] == cand_id) {
            if (cand_v <= val_arr[j]) return;
            int pos = j;
            while (pos > 0 && (cand_v > val_arr[pos - 1] || (cand_v == val_arr[pos - 1] && cand_id < id_arr[pos - 1]))) {
                val_arr[pos] = val_arr[pos - 1];
                id_arr[pos] = id_arr[pos - 1];
                --pos;
            }
            val_arr[pos] = cand_v;
            id_arr[pos] = cand_id;
            return;
        }
    }
    int pos = 15;
    while (pos > 0 && (cand_v > val_arr[pos - 1] || (cand_v == val_arr[pos - 1] && cand_id < id_arr[pos - 1]))) {
        val_arr[pos] = val_arr[pos - 1];
        id_arr[pos] = id_arr[pos - 1];
        --pos;
    }
    val_arr[pos] = cand_v;
    id_arr[pos] = cand_id;
}

/**
 * Fase 1 híbrida MXFP4 + Cauda Privada INT8 Top-16 nas `GAMMA = 7` linhas de máscara `[1..7]` usando WMMA `16×16×16`.
 *
 * @param oculto_norm saída normalizada final BF16 `[8, H]` (consome linhas `1..7`)
 * @param base_peso_mx pesos MXFP4 `[N_mx/16][H/32][16][16 B]` de `BaseCabecaDraftMXFP4HIP` (65.536 linhas)
 * @param base_esc_e8m0 escalas E8M0 `[N_mx/16][H/32][16 B]`
 * @param base_mapa_mx mapa de IDs originais `I32 [N_mx]`
 * @param n_base_mx número de linhas da base MXFP4 (`65536`)
 * @param cauda_peso_i8 pesos INT8 `[N_cauda, H]` da cauda privada do prompt (`nullptr` se sem cauda)
 * @param cauda_esc_f32 escalas FP32 `[N_cauda]` da cauda privada
 * @param cauda_mapa_i32 mapa de IDs `I32 [N_cauda]` da cauda privada
 * @param ctrl controle device contendo `cauda_linhas` (`4224` quando ativa ou `0` quando desligada)
 * @param parc_ids saída parcial Top-16 IDs `[n_blocos_cab, GAMMA_DF2, 16]`
 * @param parc_vals saída parcial Top-16 logits FP32 `[n_blocos_cab, GAMMA_DF2, 16]`
 * @param n_blocos_cab blocos da cabeça (`40` ou `43`); blocos `>= n_blocos_cab` executam `seletor_h_proj` Split-K4 (2 tiles/CTA)
 * @param sel_w_u4 pesos MXFP4 de `seletor_h_proj` `[16][H/32][16][16 B]`
 * @param sel_esc_e8m0 escalas E8M0 de `seletor_h_proj`
 * @param sel_h_out saída BF16 `[8, 256]` de `seletor_h_proj`
 * @return void
 * @llmdoc Grid `(n_blocos_cab + DF2_SELETOR_H_BLOCOS_MX)` × `256` (`N_WAVES = 8`, `42,0 KiB` LDS -> `3 CTAs/WGP` = `Occ = 6`
 *   ondas/SIMD, dobrando a ocupação física de 3 para 6 e cortando em 50% as cópias `oculto_norm -> x_lds`, `0 B/lane` spill):
 *   - Blocos `0..39` varrem a base MXFP4 de 65.536 linhas (`89,1 MiB` vs `167,8 MiB` INT8, `-47%` de banda DRAM);
 *   - Blocos `40..42` (quando ativos) varrem as 4.224 linhas INT8 da cauda privada do prompt (`10,8 MiB`);
 *   - Os `8` blocos finais executam os `16` tiles Split-K4 de `seletor_h_proj` (2 tiles de 4 ondas por CTA).
 */
__global__ void __launch_bounds__(256) dflash2_cabeca_mxfp4_topk16_fase1_w32(
    const uint16_t* __restrict__ oculto_norm,
    const uint8_t* __restrict__ base_peso_mx,
    const uint8_t* __restrict__ base_esc_e8m0,
    const int32_t* __restrict__ base_mapa_mx,
    int32_t n_base_mx,
    const int8_t* __restrict__ cauda_peso_i8,
    const float* __restrict__ cauda_esc_f32,
    const int32_t* __restrict__ cauda_mapa_i32,
    const ControlePassoDFlash2Dev* __restrict__ ctrl,
    int32_t* __restrict__ parc_ids,
    float* __restrict__ parc_vals,
    int32_t n_blocos_cab,
    const uint8_t* __restrict__ sel_w_u4,
    const uint8_t* __restrict__ sel_esc_e8m0,
    uint16_t* __restrict__ sel_h_out) {
    constexpr int K = OCULTO_DF2;
    constexpr int NBLOCOS64 = K / 64;
    constexpr size_t GRUPOS_K = size_t(K / 32);
    constexpr int N_WAVES = 8;

    __shared__ uint16_t x_lds[GAMMA_DF2][K];
    __shared__ float s_val[N_WAVES][GAMMA_DF2][16];
    __shared__ int32_t s_id[N_WAVES][GAMMA_DF2][16];
    static_assert(sizeof(s_val) >= 2u * 3u * BLOCO_T_DF2 * 16u * sizeof(float),
                  "s_val deve comportar 2 tiles de s_parcial Split-K4 por CTA de 256 threads");

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int metade = lane >> 4;

    if (int(blockIdx.x) >= n_blocos_cab) {
        const int blk_sel = int(blockIdx.x) - n_blocos_cab;
        if (blk_sel >= DF2_SELETOR_H_BLOCOS_MX) return;
        const int sub_tile = onda >> 2;
        const int onda_sk = onda & 3;
        const int tile_sel = blk_sel * 2 + sub_tile;
        const int tile_clamp = min(tile_sel, DF2_SELETOR_H_BLOCOS - 1);
        auto* s_parcial = reinterpret_cast<float(*)[BLOCO_T_DF2][16]>(&s_val[0][0][0]) + sub_tile * 3;
        f3_gdn::v8f32 acc;
        df2_acumular_tile_splitk4<K>(sel_w_u4, sel_esc_e8m0, oculto_norm, tile_clamp, BLOCO_T_DF2, s_parcial, acc,
                                     onda_sk);
        if (onda_sk == 0 && tile_sel < DF2_SELETOR_H_BLOCOS) {
            const int n = tile_sel * 16 + l16;
#pragma unroll
            for (int i = 0; i < (BLOCO_T_DF2 / 2); ++i) {
                const int m = 2 * i + metade;
                const float soma = (acc[i] + s_parcial[0][m][l16]) +
                                   (s_parcial[1][m][l16] + s_parcial[2][m][l16]);
                sel_h_out[size_t(m) * size_t(SELETOR_RANK_DF2) + size_t(n)] = df2_f32_para_bf16_rne(soma);
            }
        }
        return;
    }

    constexpr int TOTAL_U4 = (GAMMA_DF2 * K) / 8;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(oculto_norm + size_t(K));
    uint4* dst_u4 = reinterpret_cast<uint4*>(&x_lds[0][0]);
    for (int i = tid; i < TOTAL_U4; i += 256) dst_u4[i] = src_u4[i];

    if (metade == 0) {
#pragma unroll
        for (int g = 0; g < GAMMA_DF2; ++g) {
            s_val[onda][g][l16] = -INFINITY;
            s_id[onda][g][l16] = -1;
        }
    }
    __syncthreads();

    const int m_linha = min(l16, GAMMA_DF2 - 1);
    const uint16_t* pa_lds = &x_lds[m_linha][0];

    if (int(blockIdx.x) < DF2_CABECA_BLOCOS_MX) {
        const int num_tiles = n_base_mx >> 4;
        for (int tile = int(blockIdx.x) * N_WAVES + onda; tile < num_tiles; tile += DF2_CABECA_BLOCOS_MX * N_WAVES) {
            const size_t base_e = (size_t(tile) * GRUPOS_K + size_t(metade)) * 16u + size_t(l16);
            const uint8_t* pw = base_peso_mx + base_e * 16u;
            const uint8_t* pe = base_esc_e8m0 + base_e;

            uint4 w_meu = f3moe::carregar_peso<true>(pw);
            uint32_t e_meu = f3moe::carregar_escala<false>(pe);
            f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
            for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
                const uint4 wc = w_meu;
                const uint32_t ec = e_meu;
                const int kf = g64 * 64;
                const f3_gdn::v16i16 b0 = f3_gdn::ler_fragmento(pa_lds + kf + 0);
                const f3_gdn::v16i16 b1 = f3_gdn::ler_fragmento(pa_lds + kf + 16);
                const f3_gdn::v16i16 b2 = f3_gdn::ler_fragmento(pa_lds + kf + 32);
                const f3_gdn::v16i16 b3 = f3_gdn::ler_fragmento(pa_lds + kf + 48);
                if (g64 + 1 < NBLOCOS64) {
                    const size_t off_g = size_t(g64 + 1) * 32u;
                    w_meu = f3moe::carregar_peso<true>(pw + off_g * 16u);
                    e_meu = f3moe::carregar_escala<false>(pe + off_g);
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
                ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, lote_real_m16::e2m1_16_para_bf16(w0.x, w0.y), ag0);
                ag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, lote_real_m16::e2m1_16_para_bf16(w0.z, w0.w), ag0);
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __builtin_fmaf(ag0[i], esc0, acc[i]);

                f3_gdn::v8f32 ag1 = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
                ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, lote_real_m16::e2m1_16_para_bf16(w1.x, w1.y), ag1);
                ag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, lote_real_m16::e2m1_16_para_bf16(w1.z, w1.w), ag1);
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __builtin_fmaf(ag1[i], esc1, acc[i]);
            }

            const int n_row = tile * 16 + l16;
            const int32_t tok_id = base_mapa_mx ? base_mapa_mx[n_row] : n_row;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int g = 2 * i + metade;
                const bool valido = (g < GAMMA_DF2) && (tok_id >= 0);
                const float val = valido ? acc[i] : -INFINITY;
                for (int mh = 0; mh < 2; ++mh) {
                    const int g_alvo = 2 * i + mh;
                    if (g_alvo >= GAMMA_DF2) continue;
                    const float piso = s_val[onda][g_alvo][15];
                    const int32_t id_piso = s_id[onda][g_alvo][15];
                    const bool passa = (metade == mh) && valido &&
                                       (val > piso || (val == piso && tok_id < id_piso));
                    uint32_t mask = uint32_t(__ballot(passa));
                    while (mask != 0u) {
                        const int src_lane = __ffs(mask) - 1;
                        mask &= (mask - 1u);
                        const float cand_v = __uint_as_float(
                            uint32_t(__builtin_amdgcn_readlane(__float_as_uint(val), src_lane)));
                        const int32_t cand_id = __builtin_amdgcn_readlane(tok_id, src_lane);
                        if (lane == 0) df2_inserir_topk16_lds(s_val[onda][g_alvo], s_id[onda][g_alvo], cand_v, cand_id);
                    }
                }
            }
        }
    } else {
        const int n_cauda = ctrl ? ctrl->cauda_linhas : 0;
        if (cauda_peso_i8 != nullptr && n_cauda > 0) {
            const int blk_cauda = int(blockIdx.x) - DF2_CABECA_BLOCOS_MX;
            const int num_tiles_cauda = (n_cauda + 15) >> 4;
            for (int tile = blk_cauda * N_WAVES + onda; tile < num_tiles_cauda; tile += DF2_CABECA_BLOCOS_CAUDA_MX * N_WAVES) {
                const int n_row = tile * 16 + l16;
                const int n_clamp = min(n_row, n_cauda - 1);
                const int32_t tok_id = (n_row < n_cauda && cauda_mapa_i32) ? cauda_mapa_i32[n_row] : -1;
                const int8_t* pl = cauda_peso_i8 + size_t(n_clamp) * size_t(K) + 32 * metade;

                f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
                for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
                    const int kf = g64 * 64;
                    const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
                    const f3_gdn::v4i32 c0 = f3_gdn::carregar_peso<true>(p64 + 0);
                    const f3_gdn::v4i32 c1 = f3_gdn::carregar_peso<true>(p64 + 1);
                    const f3_gdn::v16i16 b0 = f3_gdn::ler_fragmento(pa_lds + kf + 0);
                    const f3_gdn::v16i16 b1 = f3_gdn::ler_fragmento(pa_lds + kf + 16);
                    const f3_gdn::v16i16 b2 = f3_gdn::ler_fragmento(pa_lds + kf + 32);
                    const f3_gdn::v16i16 b3 = f3_gdn::ler_fragmento(pa_lds + kf + 48);

                    f3_gdn::v4i32 o0, o1;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);

                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
                }

                const float esc = cauda_esc_f32[n_clamp];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int g = 2 * i + metade;
                    const bool valido = (g < GAMMA_DF2) && (tok_id >= 0);
                    const float val = valido ? (acc[i] * esc) : -INFINITY;
                    for (int mh = 0; mh < 2; ++mh) {
                        const int g_alvo = 2 * i + mh;
                        if (g_alvo >= GAMMA_DF2) continue;
                        const float piso = s_val[onda][g_alvo][15];
                        const int32_t id_piso = s_id[onda][g_alvo][15];
                        const bool passa = (metade == mh) && valido &&
                                           (val > piso || (val == piso && tok_id < id_piso));
                        uint32_t mask = uint32_t(__ballot(passa));
                        while (mask != 0u) {
                            const int src_lane = __ffs(mask) - 1;
                            mask &= (mask - 1u);
                            const float cand_v = __uint_as_float(
                                uint32_t(__builtin_amdgcn_readlane(__float_as_uint(val), src_lane)));
                            const int32_t cand_id = __builtin_amdgcn_readlane(tok_id, src_lane);
                            if (lane == 0) df2_inserir_topk16_lds(s_val[onda][g_alvo], s_id[onda][g_alvo], cand_v, cand_id);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();

    // Reduz as N_WAVES ondas do bloco diretamente em s_val[0][g] / s_id[0][g] na LDS (0 B/lane spill) e publica em parc_*.
    if (tid < GAMMA_DF2) {
        const int g = tid;
        for (int w = 1; w < N_WAVES; ++w) {
            for (int k = 0; k < 16; ++k) {
                const float cv = s_val[w][g][k];
                const int32_t ci = s_id[w][g][k];
                if (cv < s_val[0][g][15] || ci < 0) break;
                df2_inserir_topk16_lds(s_val[0][g], s_id[0][g], cv, ci);
            }
        }
    }
    __syncthreads();
    if (onda == 0 && l16 < 16 && metade == 0) {
        for (int g = 0; g < GAMMA_DF2; ++g) {
            const size_t base_out = (size_t(blockIdx.x) * size_t(GAMMA_DF2) + size_t(g)) * 16u;
            parc_ids[base_out + size_t(l16)] = s_id[0][g][l16];
            parc_vals[base_out + size_t(l16)] = s_val[0][g][l16];
        }
    }
}

/**
 * Fase 1 da cabeça podada INT8 Top-16 nas `GAMMA = 7` linhas de máscara `[1..7]` usando WMMA `16×16×16`.
 *
 * @param oculto_norm saída normalizada final BF16 `[8, H]` (consome linhas `1..7`)
 * @param cabeca_peso pesos INT8 `[N_cab, H]` da cabeça podada residente (ou cheia)
 * @param cabeca_escala escalas FP32 `[N_cab]`
 * @param cabeca_mapa mapa de IDs originais `I32 [N_cab]` (`nullptr` se cabeça cheia)
 * @param ctrl controle device contendo `cabeca_linhas` (`N_cab`)
 * @param parc_ids saída parcial Top-16 IDs `[DF2_CABECA_BLOCOS, GAMMA_DF2, 16]`
 * @param parc_vals saída parcial Top-16 logits FP32 `[DF2_CABECA_BLOCOS, GAMMA_DF2, 16]`
 * @param sel_w_u4 pesos MXFP4 de `seletor_h_proj` `[16][H/32][16][16 B]`
 * @param sel_esc_e8m0 escalas E8M0 de `seletor_h_proj`
 * @param sel_h_out saída BF16 `[8, 256]` de `seletor_h_proj`
 * @return void
 * @llmdoc Grid `(DF2_CABECA_BLOCOS + DF2_SELETOR_H_BLOCOS)` × `128` (4 waves32). Blocos `0..79` varrem a cabeça INT8
 *   com WMMA `16×16×16` e os `16` blocos finais executam `seletor_h_proj` Split-K4 em paralelo.
 */
__global__ void __launch_bounds__(128) dflash2_cabeca_podada_topk16_fase1_w32(
    const uint16_t* __restrict__ oculto_norm,
    const int8_t* __restrict__ cabeca_peso,
    const float* __restrict__ cabeca_escala,
    const int32_t* __restrict__ cabeca_mapa,
    const ControlePassoDFlash2Dev* __restrict__ ctrl,
    int32_t* __restrict__ parc_ids,
    float* __restrict__ parc_vals,
    const uint8_t* __restrict__ sel_w_u4,
    const uint8_t* __restrict__ sel_esc_e8m0,
    uint16_t* __restrict__ sel_h_out) {
    constexpr int K = OCULTO_DF2;
    constexpr int NBLOCOS64 = K / 64;
    constexpr int N_WAVES = 4;

    __shared__ uint16_t x_lds[GAMMA_DF2][K];
    __shared__ float s_val[N_WAVES][GAMMA_DF2][16];
    __shared__ int32_t s_id[N_WAVES][GAMMA_DF2][16];
    static_assert(sizeof(s_val) >= 3u * BLOCO_T_DF2 * 16u * sizeof(float), "s_val deve comportar s_parcial Split-K4");

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int metade = lane >> 4;

    if (int(blockIdx.x) >= DF2_CABECA_BLOCOS) {
        const int tile_sel = int(blockIdx.x) - DF2_CABECA_BLOCOS;
        if (tile_sel >= DF2_SELETOR_H_BLOCOS) return;
        auto* s_parcial = reinterpret_cast<float(*)[BLOCO_T_DF2][16]>(&s_val[0][0][0]);
        f3_gdn::v8f32 acc;
        df2_acumular_tile_splitk4<K>(sel_w_u4, sel_esc_e8m0, oculto_norm, tile_sel, BLOCO_T_DF2, s_parcial, acc);
        if (onda == 0) {
            const int n = tile_sel * 16 + l16;
#pragma unroll
            for (int i = 0; i < (BLOCO_T_DF2 / 2); ++i) {
                const int m = 2 * i + metade;
                const float soma = (acc[i] + s_parcial[0][m][l16]) +
                                   (s_parcial[1][m][l16] + s_parcial[2][m][l16]);
                sel_h_out[size_t(m) * size_t(SELETOR_RANK_DF2) + size_t(n)] = df2_f32_para_bf16_rne(soma);
            }
        }
        return;
    }
    const int n_cab = ctrl->cabeca_linhas;
    if (n_cab <= 0) {
        if (onda == 0 && l16 < 16 && metade == 0) {
            for (int g = 0; g < GAMMA_DF2; ++g) {
                const size_t base_out = (size_t(blockIdx.x) * size_t(GAMMA_DF2) + size_t(g)) * 16u;
                parc_ids[base_out + size_t(l16)] = -1;
                parc_vals[base_out + size_t(l16)] = -INFINITY;
            }
        }
        return;
    }

    // 1) Carrega as 7 linhas de máscara [1..7] UMA única vez na LDS (7 * 2560 * 2 B = 35 KiB <= 64 KiB).
    constexpr int TOTAL_U4 = (GAMMA_DF2 * K) / 8;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(oculto_norm + size_t(K));  // pula linha 0 (âncora)
    uint4* dst_u4 = reinterpret_cast<uint4*>(&x_lds[0][0]);
    for (int i = tid; i < TOTAL_U4; i += 128) dst_u4[i] = src_u4[i];
    __syncthreads();

    // Top-16 local por onda: cada lane l16 (0..15) guarda 1 slot do Top-16 para cada posição g em 0..6!
    // Como l16 = 0..15 e metade = 0..1: lane 0..15 calcula m pares {0,2,4,6}, lane 16..31 calcula {1,3,5}.
    // Mantemos um heap/top-4 por lane por posição e fundimos no final do bloco: aqui usamos top-16 direto por onda
    // em LDS `s_val[onda][g][16]` (atualizado apenas quando o max do tile supera o 16º elemento atual!).
    if (metade == 0) {
#pragma unroll
        for (int g = 0; g < GAMMA_DF2; ++g) {
            s_val[onda][g][l16] = -INFINITY;
            s_id[onda][g][l16] = -1;
        }
    }
    __syncthreads();

    const int num_tiles = (n_cab + 15) >> 4;
    const int m_linha = min(l16, GAMMA_DF2 - 1);
    const uint16_t* pa_lds = &x_lds[m_linha][0];

    for (int tile = int(blockIdx.x) * N_WAVES + onda; tile < num_tiles; tile += DF2_CABECA_BLOCOS * N_WAVES) {
        const int n_row = tile * 16 + l16;
        const int n_clamp = min(n_row, n_cab - 1);
        const int8_t* pl = cabeca_peso + size_t(n_clamp) * size_t(K) + 32 * metade;

        f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
            const int kf = g64 * 64;
            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
            const f3_gdn::v4i32 c0 = f3_gdn::carregar_peso<true>(p64 + 0);
            const f3_gdn::v4i32 c1 = f3_gdn::carregar_peso<true>(p64 + 1);

            const f3_gdn::v16i16 b0 = f3_gdn::ler_fragmento(pa_lds + kf + 0);
            const f3_gdn::v16i16 b1 = f3_gdn::ler_fragmento(pa_lds + kf + 16);
            const f3_gdn::v16i16 b2 = f3_gdn::ler_fragmento(pa_lds + kf + 32);
            const f3_gdn::v16i16 b3 = f3_gdn::ler_fragmento(pa_lds + kf + 48);

            // Incondicional em wave32 cheia (nunca dentro de metade ? ... : ...).
            f3_gdn::v4i32 o0, o1;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);

            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
        }

        const float esc = cabeca_escala[n_clamp];
        const int32_t tok_id = (n_row < n_cab) ? (cabeca_mapa ? cabeca_mapa[n_row] : n_row) : -1;

        // Inserção rápida no Top-16 da onda: checagem por máscara de ballot evita trabalho em >98% dos tiles!
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int g = 2 * i + metade;
            const bool valido = (g < GAMMA_DF2) && (n_row < n_cab);
            const float val = valido ? (acc[i] * esc) : -INFINITY;

            for (int mh = 0; mh < 2; ++mh) {
                const int g_alvo = 2 * i + mh;
                if (g_alvo >= GAMMA_DF2) continue;
                const float piso = s_val[onda][g_alvo][15];
                const int32_t id_piso = s_id[onda][g_alvo][15];
                const bool passa = (metade == mh) && valido &&
                                   (val > piso || (val == piso && tok_id < id_piso));
                uint32_t mask = uint32_t(__ballot(passa));
                while (mask != 0u) {
                    const int src_lane = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const float cand_v = __uint_as_float(
                        uint32_t(__builtin_amdgcn_readlane(__float_as_uint(val), src_lane)));
                    const int32_t cand_id = __builtin_amdgcn_readlane(tok_id, src_lane);
                    if (lane == 0) df2_inserir_topk16_lds(s_val[onda][g_alvo], s_id[onda][g_alvo], cand_v, cand_id);
                }
            }
        }
    }

    __syncthreads();

    // Reduz as 4 ondas do bloco diretamente em s_val[0][g] / s_id[0][g] na LDS (0 B/lane spill) e publica em parc_*.
    if (tid < GAMMA_DF2) {
        const int g = tid;
        for (int w = 1; w < N_WAVES; ++w) {
            for (int k = 0; k < 16; ++k) {
                const float cv = s_val[w][g][k];
                const int32_t ci = s_id[w][g][k];
                if (cv < s_val[0][g][15] || ci < 0) break;
                df2_inserir_topk16_lds(s_val[0][g], s_id[0][g], cv, ci);
            }
        }
    }
    __syncthreads();
    if (onda == 0 && l16 < 16 && metade == 0) {
        for (int g = 0; g < GAMMA_DF2; ++g) {
            const size_t base_out = (size_t(blockIdx.x) * size_t(GAMMA_DF2) + size_t(g)) * 16u;
            parc_ids[base_out + size_t(l16)] = s_id[0][g][l16];
            parc_vals[base_out + size_t(l16)] = s_val[0][g][l16];
        }
    }
}

/**
 * Redução Top-16 global das `GAMMA = 7` posições fundida com a caminhada sequencial do `CandidateSelector` em 1 CTA.
 *
 * @param ctrl controle device contendo `ancora_id`
 * @param parc_ids IDs parciais `[n_blocos, GAMMA_DF2, 16]` produzidos pela Fase 1
 * @param parc_vals logits parciais `[n_blocos, GAMMA_DF2, 16]` produzidos pela Fase 1
 * @param n_blocos quantidade de blocos parciais da Fase 1 (`80` ou `86`)
 * @param h_proj projeção do seletor BF16 `[8, 256]` (usa linhas `1..7`)
 * @param pred_codebook dicionário predecessor BF16 `[VOCAB, 256]`
 * @param succ_codebook dicionário sucessor BF16 `[VOCAB, 256]`
 * @param ids_propostas_out saída de 7 IDs propostos `I32 [7]`
 * @return void
 * @llmdoc Grid `(1)` × `256` (8 waves32). No prólogo, as ondas `0..6` reduzem em paralelo as 7 posições Top-16 com 4
 *   sub-acumuladores em LDS por onda (`δ = 0`, sem `cand_ids`/`cand_vals` globais) e em seguida as 8 ondas pontuam
 *   `U_t(b) + <A(a) * H(h_t), B(b)>` nos 7 passos do seletor.
 */
__global__ void __launch_bounds__(256) dflash2_seletor_caminhada_w32(
    const ControlePassoDFlash2Dev* __restrict__ ctrl,
    const int32_t* __restrict__ parc_ids,
    const float* __restrict__ parc_vals,
    int32_t n_blocos,
    const uint16_t* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_codebook,
    const uint16_t* __restrict__ succ_codebook,
    int32_t* __restrict__ ids_propostas_out) {
    __shared__ float s_red_val[GAMMA_DF2][4][SELETOR_TOPK_DF2];
    __shared__ int32_t s_red_id[GAMMA_DF2][4][SELETOR_TOPK_DF2];
    __shared__ float s_porta[SELETOR_RANK_DF2];
    __shared__ float s_escore[SELETOR_TOPK_DF2];
    __shared__ int32_t s_pred;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t cand_c = tid >> 4;   // 0..15
    const uint32_t lane16 = tid & 15u;  // 0..15 (metade exata de uma wave32)
    constexpr uint32_t V = uint32_t(dimensoes_modelo::VOCABULARIO);

    if (onda < uint32_t(GAMMA_DF2)) {
        for (uint32_t idx = lane; idx < 64u; idx += 32u) {
            s_red_val[onda][idx >> 4][idx & 15u] = -INFINITY;
            s_red_id[onda][idx >> 4][idx & 15u] = -1;
        }
    }
    if (tid == 0u) s_pred = ctrl->ancora_id;
    __syncthreads();

    if (onda < uint32_t(GAMMA_DF2) && (lane & 7u) == 0u) {
        const int sub = int(lane >> 3);
        for (int b = sub; b < n_blocos; b += 4) {
            const size_t base = (size_t(b) * size_t(GAMMA_DF2) + size_t(onda)) * 16u;
            for (int k = 0; k < 16; ++k) {
                const float cv = parc_vals[base + size_t(k)];
                const int32_t ci = parc_ids[base + size_t(k)];
                if (cv < s_red_val[onda][sub][15] || ci < 0) break;
                df2_inserir_topk16_lds(s_red_val[onda][sub], s_red_id[onda][sub], cv, ci);
            }
        }
    }
    __syncthreads();

    if (onda < uint32_t(GAMMA_DF2) && lane == 0u) {
        for (int sub = 1; sub < 4; ++sub) {
            for (int k = 0; k < 16; ++k) {
                const float cv = s_red_val[onda][sub][k];
                const int32_t ci = s_red_id[onda][sub][k];
                if (cv < s_red_val[onda][0][15] || ci < 0) break;
                df2_inserir_topk16_lds(s_red_val[onda][0], s_red_id[onda][0], cv, ci);
            }
        }
    }
    __syncthreads();

    for (uint32_t pos = 0u; pos < uint32_t(GAMMA_DF2); ++pos) {
        const int32_t pred_atual = s_pred;
        const bool pred_valido = (pred_atual >= 0 && uint32_t(pred_atual) < V);

        const float ep = pred_valido
            ? df2_bf16_para_f32(pred_codebook[size_t(pred_atual) * SELETOR_RANK_DF2 + size_t(tid)])
            : 0.0f;
        const float hp = df2_bf16_para_f32(h_proj[size_t(pos + 1u) * SELETOR_RANK_DF2 + size_t(tid)]);
        s_porta[tid] = df2_bf16_para_f32(df2_f32_para_bf16_rne(ep * hp));
        __syncthreads();

        const int32_t tok_c = s_red_id[pos][0][cand_c];
        float dot_parc = 0.0f;
        if (tok_c >= 0 && uint32_t(tok_c) < V) {
            const uint4* suc_u4 = reinterpret_cast<const uint4*>(
                succ_codebook + size_t(tok_c) * SELETOR_RANK_DF2 + size_t(lane16) * 16u);
            const uint4 u0 = suc_u4[0];
            const uint4 u1 = suc_u4[1];
            const uint32_t w0[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t w1[4] = {u1.x, u1.y, u1.z, u1.w};
            const uint32_t r_base = lane16 * 16u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot_parc = fmaf(s_porta[r_base + uint32_t(2 * j)], df2_bf16_para_f32(uint16_t(w0[j])), dot_parc);
                dot_parc = fmaf(s_porta[r_base + uint32_t(2 * j + 1)], df2_bf16_para_f32(uint16_t(w0[j] >> 16)), dot_parc);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot_parc = fmaf(s_porta[r_base + 8u + uint32_t(2 * j)], df2_bf16_para_f32(uint16_t(w1[j])), dot_parc);
                dot_parc = fmaf(s_porta[r_base + 8u + uint32_t(2 * j + 1)], df2_bf16_para_f32(uint16_t(w1[j] >> 16)), dot_parc);
            }
        }

        const float dot_total = df2_soma_grupo16(dot_parc);
        if (lane16 == 0u) s_escore[cand_c] = s_red_val[pos][0][cand_c] + dot_total;
        __syncthreads();

        if (tid == 0u) {
            int escolhido = 0;
            float melhor = s_escore[0];
#pragma unroll
            for (int k = 1; k < SELETOR_TOPK_DF2; ++k) {
                if (s_escore[k] > melhor) {
                    melhor = s_escore[k];
                    escolhido = k;
                }
            }
            const int32_t tok_escolhido = s_red_id[pos][0][escolhido];
            s_pred = tok_escolhido;
            ids_propostas_out[pos] = tok_escolhido;
        }
        __syncthreads();
    }
}

}  // namespace megakernel::dflash2
