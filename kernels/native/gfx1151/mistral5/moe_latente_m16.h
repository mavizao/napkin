/**
 * Kernels nativos `gfx1151` para o Shortcut Latent-MoE do Mistral 5 Nano (`512E`, `top-10`, `768->4096->768`, MXFP4 +
 * Delta-E8M0 v2.2 em SMEM `address_space(4)`).
 *
 * Responsabilidades:
 * - roteamento `NORMALIZED_SIGMOID` + `router_biases` no espaço de score com `routed_scale = 3.16` selecionando os
 *   `10` melhores entre `512` experts por token;
 * - projeção `w1` (`768 -> 4096`, `K = 24` grupos MXFP4, `T = 3` passos por onda com `PrefetchOnda32DeltaE8M0<SB, 3>`
 *   em apenas 5 SGPRs!) com ativação `squared_relu` + clamp `tanh_clamp_scale = 16.0`;
 * - projeção `w2` (`4096 -> 768`) só das colunas em que a saída de `sqReLU` não é zero (~12% delas), com pesos e expoentes
 *   guardados por coluna.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Reutiliza 100% do leitor lossless `PrefetchOnda32DeltaE8M0` de `mxfp4_delta_e8m0.h` (SMEM `K$`, `0 B/lane`
 *   spill) nas escalas de `w1` e a desquantização E2M1 em registradores FP16/FP32. Por operar no espaço latente `768`, cada expert lê
 *   apenas `3,035 MiB` (4× menor que `dim=3072`) e não possui `w3` (apenas `w1` e `w2`).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include "../mxfp4_delta_e8m0.h"
#include "auxiliares_m5.h"
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/** Par FP16 nativo usado por `__builtin_amdgcn_fdot2` (`v_dot2_f32_f16`) no RDNA 3.5 (`gfx1151`). */
using meio2_m5 = _Float16 __attribute__((ext_vector_type(2)));

/**
 * Converte um par de BF16 empacotados em `uint32_t` para um par de FP16 (`uint32_t`), saturando finitos em
 * `[-65504, 65504]` e preservando `NaN`/`±Inf` intactos (fail-loud até `lm_head`).
 *
 * @param par_bf16 dois valores BF16 empacotados (`lo`, `hi`)
 * @return uint32_t dois valores FP16 empacotados (`lo`, `hi`) prontos para `v_dot2_f32_f16`
 * @llmdoc Satura apenas valores finitos fora do alcance FP16; nunca mascara `NaN` ou `±Inf` já presentes em BF16.
 */
__device__ __forceinline__ uint32_t par_bf16_para_par_f16(uint32_t par_bf16) {
    const float v0 = bf16_para_f32(uint16_t(par_bf16 & 0xFFFFu));
    const float v1 = bf16_para_f32(uint16_t(par_bf16 >> 16));
    const float f0 = isfinite(v0) ? fminf(fmaxf(v0, -65504.0f), 65504.0f) : v0;
    const float f1 = isfinite(v1) ? fminf(fmaxf(v1, -65504.0f), 65504.0f) : v1;
    meio2_m5 h;
    h[0] = static_cast<_Float16>(f0);
    h[1] = static_cast<_Float16>(f1);
    return __builtin_bit_cast(uint32_t, h);
}

/**
 * Ativação `squared_relu` com clamp `tanh_clamp_scale` preservando `NaN`/`±Inf` (fail-loud, sem `fmaxf(NaN, 0) = 0`).
 *
 * @param x pré-ativação FP32
 * @return float `ReLU(16 * tanh(x / 16))^2` para finitos, ou `NaN`/`+Inf` se `x` não-finito
 */
__device__ __forceinline__ float sqrelu_clamp_seguro_m5(float x) {
    constexpr float LIMITE = dimensoes_mistral5::SQRELU_TANH_CLAMP;  // potência de 2: a divisão vira produto exato
    if (!isfinite(x)) return isnan(x) ? x : ((x > 0.0f) ? x : 0.0f);
    const float clamped = LIMITE * tanhf(x / LIMITE);
    const float r = (clamped > 0.0f) ? clamped : 0.0f;
    return r * r;
}

/**
 * Carga não-temporal de 128 bits (`global_load_b128 slc dlc`) para pesos lidos uma vez por passo.
 *
 * @param p endereço alinhado a 16 bytes
 * @return uint4 16 bytes carregados sem poluir L2/MALL das ativações
 */
__device__ __forceinline__ uint4 carregar_peso_nt(const void* p) {
    typedef uint32_t palavra4 __attribute__((ext_vector_type(4)));
    const palavra4 v = __builtin_nontemporal_load(reinterpret_cast<const palavra4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

/**
 * Decodifica um nibble MXFP4 (OCP E2M1) para `float` sem ramificações.
 *
 * @param nib 4 bits [0..15] (bit 3 = sinal, bits 2..0 = magnitude E2M1)
 * @return float valor exato em `{-6,-4,-3,-2,-1.5,-1,-0.5,-0,+0,0.5,1,1.5,2,3,4,6}`
 * @llmdoc Aritmética pura de inteiros/bits convertida para IEEE-754 F32 (zero tabela em memória e zero salto).
 */
__device__ __forceinline__ float decodificar_e2m1(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t exp_b = mag >> 1;      // 0..3
    const uint32_t man_b = mag & 1u;      // 0..1
    const uint32_t f_bits = (mag == 0u) ? 0u
        : ((mag == 1u) ? 0x3F000000u : (((exp_b + 126u) << 23) | (man_b << 22)));
    const uint32_t sinal = (nib & 8u) << 28;
    return __uint_as_float(f_bits | sinal);
}

/**
 * Converte byte de escala OCP UE8M0 para `float` (`2^(e - 127)`).
 *
 * @param e byte UE8M0 (`0..254`, `255 = NaN`)
 * @return float fator de escala exato
 * @llmdoc Reinterpretação direta no expoente IEEE-754 F32 (sem lookup table nem divisão).
 */
__device__ __forceinline__ float decodificar_e8m0(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    if (e == 255u) return nanf("");
    return __uint_as_float(uint32_t(e) << 23);
}

/**
 * Escala UE8M0 corrigida pelo fator `2^14` do desquantizador FP16 `v_perm_b32`: `2^(e - 113)`.
 *
 * @param e byte UE8M0 (`0..255`)
 * @return float escala exata `decodificar_e8m0(e) * 2^14` (preserva `NaN` em `e == 255`)
 * @llmdoc Sem desvio: acima de `240` o produto passa do maior finito e vale `+Inf`.
 */
__device__ __forceinline__ float decodificar_e8m0_f16_escala(uint8_t e) {
    const uint32_t especial = (e == 255u) ? 0x7FC00000u : 0x7F800000u;
    return __uint_as_float((e <= 240u) ? ((uint32_t(e) + 14u) << 23) : especial);
}

/**
 * Produto escalar ultra-rápido de 32 pesos MXFP4 (`uint4`) contra 32 ativações FP16 (`4 × uint4` em LDS) via
 * `v_perm_b32` + 16 × `v_dot2_f32_f16` em 4 cadeias independentes (`v_dual_dot2acc`, ~7,5× menos VALU que escalar!).
 *
 * @param pk4 16 bytes empacotados (32 nibbles E2M1 em ordem linear: lo=par, hi=ímpar)
 * @param x4_f16 ponteiro alinhado a 16 bytes para 32 elementos FP16 (`16` pares `meio2_m5`) em ordem linear
 * @return float soma não escalada multiplicada por `2^-14` (compensar com `decodificar_e8m0_f16_escala(e)`)
 * @llmdoc Todo E2M1·2^-14 em FP16 tem byte baixo 0x00 e byte alto `(s<<7)|(mag<<1)`. Cada palavra de 32 bits (8 nibbles)
 *   vira 4 pares FP16 lineares `(0,1),(2,3),(4,5),(6,7)` com apenas 4 `v_perm_b32` + 4 `v_dot2_f32_f16`.
 */
__device__ __forceinline__ float dot32_mxfp4_f16_fast(const uint4& pk4, const uint4* __restrict__ x4_f16) {
    const uint32_t w[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t lo_b = ((w[d] << 4) & 0x80808080u) | ((w[d] << 1) & 0x0E0E0E0Eu);
        const uint32_t hi_b = (w[d] & 0x80808080u) | ((w[d] >> 3) & 0x0E0E0E0Eu);
        const uint32_t p0 = __builtin_amdgcn_perm(hi_b, lo_b, 0x040C000Cu);
        const uint32_t p1 = __builtin_amdgcn_perm(hi_b, lo_b, 0x050C010Cu);
        const uint32_t p2 = __builtin_amdgcn_perm(hi_b, lo_b, 0x060C020Cu);
        const uint32_t p3 = __builtin_amdgcn_perm(hi_b, lo_b, 0x070C030Cu);
        const uint4 xv = x4_f16[d];
        a0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2_m5, p0), __builtin_bit_cast(meio2_m5, xv.x), a0, false);
        a1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2_m5, p1), __builtin_bit_cast(meio2_m5, xv.y), a1, false);
        a2 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2_m5, p2), __builtin_bit_cast(meio2_m5, xv.z), a2, false);
        a3 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2_m5, p3), __builtin_bit_cast(meio2_m5, xv.w), a3, false);
    }
    return (a0 + a1) + (a2 + a3);
}

/**
 * Produto escalar de 16 pesos INT8 (`uint4`) contra 16 ativações FP16 (`2 × uint4` em LDS) via `v_perm_b32` (`0x6400`)
 * + `v_dot2_f32_f16` (`f3_saida/w8a16_device.h`: `u = q ^ 0x80; fp16(1024 + u) - 1152` exato!).
 *
 * @param w4 16 bytes `int8_t` empacotados
 * @param x2_f16 ponteiro alinhado a 16 bytes para 16 ativações FP16 (`8` pares `meio2_m5`)
 * @return float produto escalar exato em FP32
 */
__device__ __forceinline__ float dot16_int8_f16_fast(const uint4& w4, const uint4* __restrict__ x2_f16) {
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    const uint4 xv0 = x2_f16[0];
    const uint4 xv1 = x2_f16[1];
    const uint32_t xp[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
    const meio2_m5 bias = {-1152.0f16, -1152.0f16};
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t u = ws[q] ^ 0x80808080u;
        const uint32_t p0_u = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
        const uint32_t p1_u = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
        const meio2_m5 f0 = __builtin_bit_cast(meio2_m5, p0_u) + bias;
        const meio2_m5 f1 = __builtin_bit_cast(meio2_m5, p1_u) + bias;
        a0 = __builtin_amdgcn_fdot2(f0, __builtin_bit_cast(meio2_m5, xp[2 * q]), a0, false);
        a1 = __builtin_amdgcn_fdot2(f1, __builtin_bit_cast(meio2_m5, xp[2 * q + 1]), a1, false);
    }
    return a0 + a1;
}

/**
 * Roteador `NORMALIZED_SIGMOID` + `router_biases` no espaço de score (seleciona top-10 entre 512 experts)
 * 100% paralelo em registradores de 1 wave32 (`32` lanes × `16` experts, zero LDS, zero atômicos, `0 B/lane`).
 *
 * @param tok token atendido por esta onda
 * @param logits [M, 512] FP32 logits brutos `gate.weight @ x_moe`
 * @param biases [512] FP32 `router_biases` somados ao score sigmoid apenas para seleção
 * @param ids_out [M, 10] int32 índices dos 10 experts selecionados
 * @param pesos_out [M, 10] FP32 pesos normalizados * `routed_scale` (`3.16f`)
 * @param escala_roteado `3.16f` (`moe.routed_scale`)
 * @return void
 * @llmdoc 1 wave32 por token; 10 rodadas de redução warp em 5 `__shfl_xor`, empate quebrado estritamente pelo menor índice
 *   de expert, bit-idêntico à seleção serial.
 */
__device__ __forceinline__ void corpo_moe_roteador_m5(
    uint32_t tok,
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ ids_out,
    float* __restrict__ pesos_out,
    float escala_roteado
) {
    const uint32_t lane = threadIdx.x & 31u;

    const float* lg = logits + uint64_t(tok) * 512ull;
    float sel[16];
    int local_nfin = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t e = lane + uint32_t(j) * 32u;
        const float lv = lg[e];
        const float bv = biases[e];
        const float s = 1.0f / (1.0f + expf(-lv));
        if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) local_nfin = 1;
        sel[j] = s + bv;
    }

    if (__any(local_nfin != 0)) {
        if (lane < uint32_t(dimensoes_mistral5::TOPK)) {
            ids_out[uint64_t(tok) * 10ull + lane] = int32_t(lane);
            pesos_out[uint64_t(tok) * 10ull + lane] = nanf("");
        }
        return;
    }

    // Cada rodada acha o maior valor (redução em árvore) e depois o menor índice que o tem.
    int32_t meu_id = 0;
    #pragma nounroll
    for (int r = 0; r < dimensoes_mistral5::TOPK; ++r) {
        float m8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) m8[j] = fmaxf(sel[j], sel[j + 8]);
        float bv = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) bv = fmaxf(bv, __shfl_xor(bv, off, 32));
        int32_t bi = INT32_MAX;
        #pragma unroll
        for (int j = 15; j >= 0; --j) bi = (sel[j] == bv) ? int32_t(lane + uint32_t(j) * 32u) : bi;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const int32_t oi = __shfl_xor(bi, off, 32);
            bi = (oi < bi) ? oi : bi;
        }
        if (int(lane) == r) meu_id = bi;
        #pragma unroll
        for (int j = 0; j < 16; ++j) sel[j] = (int32_t(lane + uint32_t(j) * 32u) == bi) ? -INFINITY : sel[j];
    }
    // Score de cada escolhido, refeito do logit, e soma na ordem das rodadas.
    const float meu_sc = 1.0f / (1.0f + expf(-lg[meu_id]));
    float soma = 0.0f;
    #pragma unroll
    for (int r = 0; r < dimensoes_mistral5::TOPK; ++r) soma += __shfl(meu_sc, r, 32);

    const float inv = (soma > 0.0f) ? (escala_roteado / soma) : nanf("");
    if (lane < uint32_t(dimensoes_mistral5::TOPK)) {
        ids_out[uint64_t(tok) * 10ull + lane] = meu_id;
        pesos_out[uint64_t(tok) * 10ull + lane] = meu_sc * inv;
    }
}

/**
 * `corpo_moe_roteador_m5` num lançamento próprio, para os blocos sem GDP e o prefill.
 *
 * @param tokens quantidade M de tokens; demais parâmetros como em `corpo_moe_roteador_m5`
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(32)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(32, 8)
void moe_roteador_sigmoid_bias_m16(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ ids_out,
    float* __restrict__ pesos_out,
    uint32_t tokens,
    float escala_roteado
) {
    if (blockIdx.x < tokens) corpo_moe_roteador_m5(blockIdx.x, logits, biases, ids_out, pesos_out, escala_roteado);
}

/**
 * Núcleo de `w1` do Latent MoE no decode (`768 -> 4096`) para um expert e até `TM` tokens.
 *
 * @tparam TM número máximo de tokens (`1` ou `4`)
 * @param u_latente `[M, 768]` BF16 entrada pós-`down_proj`
 * @param w1_dados `[512, 4096, 384]` U8 MXFP4 empacotado (2 nibbles por byte)
 * @param w1_delta_smem buffer Delta-E8M0 v2.2 das escalas de `w1` (`196.608` super-blocos)
 * @param exp_id expert lido por este CTA
 * @param cnt tokens que usam o expert (`1..TM`)
 * @param pares até 4 bytes `(tok << 4) | slot`
 * @param h_out `[M, 10, 4096]` BF16 saída pós-`sqReLU` clamp
 * @return void
 * @llmdoc `32` linhas por CTA (`4` por onda, `8` vias por linha, `3` passos). Pesos e ativações são pedidos juntos antes de
 *   qualquer espera; a ordem `fmaf` não depende de `TM`.
 */
template <int TM>
__device__ __forceinline__ void projetar_w1_decode_m5(const uint16_t* __restrict__ u_latente,
                                                      const uint8_t* __restrict__ w1_dados,
                                                      const uint8_t* __restrict__ w1_delta_smem, uint32_t exp_id, uint32_t cnt,
                                                      uint32_t pares, uint16_t* __restrict__ h_out) {
    constexpr uint32_t SB_W1 = dimensoes_mistral5::MOE_W1_SB_POR_BANCO;
    alignas(16) __shared__ uint32_t lds_u[TM][512];        // 384 pares úteis
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t linha_local = lane >> 3;
    const uint32_t g_lane = lane & 7u;
    const uint32_t linha_base_onda = (blockIdx.x * 8u + (tid >> 5)) * 4u;
    const uint32_t linha = linha_base_onda + linha_local;

    const uint8_t* w_lin = w1_dados + (uint64_t(exp_id) * 4096ull + uint64_t(linha)) * 384ull;
    uint4 pk[3];
    #pragma unroll
    for (uint32_t k = 0u; k < 3u; ++k) pk[k] = carregar_peso_nt(w_lin + (k * 8u + g_lane) * 16u);
    uint32_t cru[TM][2];
    #pragma unroll
    for (uint32_t c = 0u; c < uint32_t(TM); ++c) {
        const uint32_t tok = (pares >> (((c < cnt) ? c : (cnt - 1u)) * 8u + 4u)) & 0xFu;
        const uint32_t* u_pares = reinterpret_cast<const uint32_t*>(u_latente + uint64_t(tok) * 768ull);
        cru[c][0] = u_pares[tid];
        cru[c][1] = u_pares[(tid < 128u) ? (tid + 256u) : 383u];
    }

    const uint32_t w32_0 = uint32_t(((uint64_t(exp_id) * 4096ull + uint64_t(linha_base_onda)) * 24ull) >> 5);
    const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W1, 3>(w1_delta_smem, w32_0);
    uint32_t esc_w[3];
    pf.decodificar_todos(w1_delta_smem, w32_0, lane, esc_w);

    #pragma unroll
    for (uint32_t c = 0u; c < uint32_t(TM); ++c) {
        lds_u[c][par_lds_gemv_m5(tid)] = par_bf16_para_par_f16(cru[c][0]);
        lds_u[c][par_lds_gemv_m5(tid + 256u)] = par_bf16_para_par_f16(cru[c][1]);
    }
    barreira_lds_m5();

    float acc[TM];
    #pragma unroll
    for (int c = 0; c < TM; ++c) acc[c] = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t pos_rel = linha_local * 24u + k * 8u + g_lane;
        const uint32_t idx_w = pos_rel >> 5;
        const int src_lane = int(pos_rel & 31u);
        const uint32_t e0 = uint32_t(__shfl(int(esc_w[0]), src_lane, 32));
        const uint32_t e1 = uint32_t(__shfl(int(esc_w[1]), src_lane, 32));
        const uint32_t e2 = uint32_t(__shfl(int(esc_w[2]), src_lane, 32));
        const float esc = decodificar_e8m0_f16_escala(uint8_t((idx_w == 0u) ? e0 : ((idx_w == 1u) ? e1 : e2)));
        #pragma unroll
        for (uint32_t c = 0u; c < uint32_t(TM); ++c) {
            if (c < cnt) {
                uint4 x4[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    x4[q] = *reinterpret_cast<const uint4*>(
                        &lds_u[c][(k * 8u + g_lane) * 16u + ((q + (g_lane >> 1)) & 3u) * 4u]);
                }
                acc[c] = fixar_vgpr_m5(fmaf(dot32_mxfp4_f16_fast(pk[k], x4), esc, acc[c]));
            }
        }
    }

    #pragma unroll
    for (uint32_t c = 0u; c < uint32_t(TM); ++c) {
        if (c < cnt) {
            float a = acc[c];
            a += __shfl_xor(a, 1, 32);
            a += __shfl_xor(a, 2, 32);
            a += __shfl_xor(a, 4, 32);
            if (g_lane == 0u) {
                const uint32_t par = (pares >> (c * 8u)) & 0xFFu;
                h_out[(uint64_t(par >> 4) * 10ull + (par & 0xFu)) * 4096ull + linha] =
                    f32_para_bf16(sqrelu_clamp_seguro_m5(a));
            }
        }
    }
}

/**
 * Carga não-temporal de 96 bits para uma fatia de 24 linhas de uma coluna de `w2`.
 *
 * @param p endereço alinhado a 4 bytes
 * @return uint3 12 bytes carregados sem poluir L2/MALL das ativações
 */
__device__ __forceinline__ uint3 carregar_coluna_nt_m5(const void* p) {
    typedef uint32_t palavra3 __attribute__((ext_vector_type(3), aligned(4)));
    const palavra3 v = __builtin_nontemporal_load(reinterpret_cast<const palavra3*>(p));
    return make_uint3(v[0], v[1], v[2]);
}

constexpr uint32_t MOE_W2_PARTES = 4u;         ///< grupos de trabalho por par (token, slot) no decode, cada um com uma faixa de colunas
constexpr uint32_t MOE_W2_COLUNAS_ONDA = uint32_t(dimensoes_mistral5::MOE_INTERMEDIARIO) / (MOE_W2_PARTES * 8u);  ///< colunas por onda

/**
 * Projeção `w2` do Latent MoE no decode, para qualquer `M`, lendo só as colunas cuja entrada não é zero.
 *
 * @param h_in `[M, 10, 4096]` BF16 saída de `w1`
 * @param w2_dados `[512, 4096, 384]` U8 pesos MXFP4 por coluna
 * @param w2_escalas `[512, 128, 384]` U8 expoentes de 4 bits por coluna, seguidos de `[512, 128]` U8 bases por bloco
 * @param ids_experts `[M, 10]` int32 experts selecionados
 * @param y_partes `[M, 10, MOE_W2_PARTES, 768]` FP32 saída por slot e faixa de colunas, para `moe_latente_reduzir_norma_m5`
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(MOE_W2_PARTES, 10, tokens)`, Block: `(256)`, `0 B/lane` spill. Cada onda cuida de uma faixa fixa de colunas:
 *   monta a máscara das que não são zero, pede as colunas de 384 B em levas de 8 com uma leva adiantada e soma 24 linhas por
 *   via, na ordem das colunas. Pular um zero não muda nenhum bit, e a conta de um par não depende dos outros tokens: `M = 1`
 *   e `M = 2..4` dão o mesmo resultado. O peso FP16 sai de `v_perm_b32` como `E2M1 * 2^-14` e a multiplicação pela escala
 *   `2^nibble` é exata; a base do bloco entra na ativação, também como potência de 2.
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_w2_esparso_m5(
    const uint16_t* __restrict__ h_in,
    const uint8_t* __restrict__ w2_dados,
    const uint8_t* __restrict__ w2_escalas,
    const int32_t* __restrict__ ids_experts,
    float* __restrict__ y_partes,
    uint32_t tokens
) {
    using namespace dimensoes_mistral5;
    constexpr uint32_t BLOCOS = MOE_W2_COLUNAS_ONDA / 32u;  // blocos de 32 colunas (uma escala por linha) por onda
    constexpr uint32_t LEVA = 8u;
    constexpr uint32_t LINHAS_VIA = uint32_t(MOE_LATENTE) / 32u;
    static_assert(LINHAS_VIA == 24u && MOE_W2_BYTES_COLUNA == 32u * 12u, "a wave covers one column with 12 bytes per lane");
    static_assert(BLOCOS % 2u == 0u, "activations are read in pairs of blocks");
    const uint32_t tok = blockIdx.z;
    const uint32_t slot = blockIdx.y;
    const uint32_t parte = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t par = tok * uint32_t(TOPK) + slot;
    const uint32_t exp_id = uint32_t(ids_experts[par]);
    const uint32_t col0 = (parte * 8u + onda) * MOE_W2_COLUNAS_ONDA;

    // Entrada da faixa: a via `l` lê os pares de colunas `64 i + 2 l`.
    uint32_t h[BLOCOS / 2u];
    const uint32_t* h_par = reinterpret_cast<const uint32_t*>(h_in + uint64_t(par) * uint32_t(MOE_INTERMEDIARIO) + col0) + lane;
    #pragma unroll
    for (uint32_t i = 0u; i < BLOCOS / 2u; ++i) h[i] = h_par[i * 32u];
    uint3 nib[BLOCOS];
    const uint8_t* esc_lin = w2_escalas + uint64_t(exp_id) * MOE_W2_BYTES_ESC_EXPERT + lane * 12u;
    #pragma unroll
    for (uint32_t g = 0u; g < BLOCOS; ++g) nib[g] = carregar_coluna_nt_m5(esc_lin + (col0 / 32u + g) * MOE_W2_BYTES_COLUNA);
    const uint32_t* bases = reinterpret_cast<const uint32_t*>(w2_escalas + uint64_t(EXPERTS) * MOE_W2_BYTES_ESC_EXPERT +
                                                              exp_id * uint32_t(MOE_W2_GRUPOS_K) + col0 / 32u);
    static_assert(BLOCOS % 4u == 0u, "block bases are read as whole words");
    uint32_t base4[BLOCOS / 4u];
    #pragma unroll
    for (uint32_t i = 0u; i < BLOCOS / 4u; ++i) base4[i] = __builtin_amdgcn_readfirstlane(bases[i]);

    // Máscara do bloco `g`: bits 0..15 = colunas pares, 16..31 = ímpares.
    uint32_t mascara[BLOCOS];
    uint32_t resta = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < BLOCOS / 2u; ++i) {
        const uint32_t pares = __builtin_amdgcn_ballot_w32((h[i] & 0x00007FFFu) != 0u);
        const uint32_t impares = __builtin_amdgcn_ballot_w32((h[i] & 0x7FFF0000u) != 0u);
        mascara[2u * i] = (pares & 0xFFFFu) | (impares << 16);
        mascara[2u * i + 1u] = (pares >> 16) | (impares & 0xFFFF0000u);
        resta += uint32_t(__builtin_popcount(pares) + __builtin_popcount(impares));
    }

    // Próxima coluna da faixa, em ordem; tudo aqui é igual em todas as vias.
    struct Coluna {
        uint32_t bloco;
        float h;                                           // ativação vezes `2^(base - 113)`
    };
    uint32_t bloco_pedido = 0u;
    const uint8_t* w_lin = w2_dados + (uint64_t(exp_id) * uint32_t(MOE_INTERMEDIARIO) + col0) * MOE_W2_BYTES_COLUNA + lane * 12u;
    auto pedir = [&](Coluna (&c)[LEVA], uint3 (&w)[LEVA]) __attribute__((always_inline)) -> uint32_t {
        const uint32_t n = (resta < LEVA) ? resta : LEVA;
        #pragma unroll
        for (uint32_t q = 0u; q < LEVA; ++q) {
            if (q >= n) break;
            while (mascara[0] == 0u) {
                #pragma unroll
                for (uint32_t g = 0u; g + 1u < BLOCOS; ++g) mascara[g] = mascara[g + 1u];
                ++bloco_pedido;
            }
            const uint32_t b = uint32_t(__builtin_ctz(mascara[0]));
            mascara[0] &= mascara[0] - 1u;
            const uint32_t via = (bloco_pedido & 1u) * 16u + (b & 15u);
            uint32_t hv = h[0];
            #pragma unroll
            for (uint32_t i = 1u; i < BLOCOS / 2u; ++i) hv = (bloco_pedido / 2u == i) ? h[i] : hv;
            hv = __builtin_amdgcn_readlane(hv, via);
            uint32_t base = base4[0];
            #pragma unroll
            for (uint32_t i = 1u; i < BLOCOS / 4u; ++i) base = (bloco_pedido / 4u == i) ? base4[i] : base;
            base = (base >> ((bloco_pedido & 3u) * 8u)) & 0xFFu;
            c[q] = {bloco_pedido, __uint_as_float((b >= 16u) ? (hv & 0xFFFF0000u) : (hv << 16)) * __uint_as_float((base + 14u) << 23)};
            w[q] = carregar_coluna_nt_m5(w_lin + (bloco_pedido * 32u + 2u * (b & 15u) + (b >> 4)) * MOE_W2_BYTES_COLUNA);
        }
        resta -= n;
        return n;
    };

    float acc[LINHAS_VIA];
    #pragma unroll
    for (uint32_t r = 0u; r < LINHAS_VIA; ++r) acc[r] = 0.0f;
    uint32_t bloco_escala = BLOCOS;
    meio2_m5 escala[LINHAS_VIA / 2u];
    #pragma unroll
    for (uint32_t p = 0u; p < LINHAS_VIA / 2u; ++p) escala[p] = meio2_m5{0.0f16, 0.0f16};
    auto somar = [&](uint32_t n, const Coluna (&c)[LEVA], const uint3 (&w)[LEVA]) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t q = 0u; q < LEVA; ++q) {
            if (q >= n) break;
            if (c[q].bloco != bloco_escala) {
                bloco_escala = c[q].bloco;
                uint32_t es[3] = {nib[0].x, nib[0].y, nib[0].z};
                #pragma unroll
                for (uint32_t g = 1u; g < BLOCOS; ++g) {
                    const uint3 e = nib[g];                // palavra a palavra: um índice dinâmico iria para o rascunho
                    es[0] = (bloco_escala == g) ? e.x : es[0];
                    es[1] = (bloco_escala == g) ? e.y : es[1];
                    es[2] = (bloco_escala == g) ? e.z : es[2];
                }
                #pragma unroll
                for (uint32_t d = 0u; d < 3u; ++d) {
                    const uint32_t lo = (es[d] << 2) & 0x3C3C3C3Cu;
                    const uint32_t hi = (es[d] >> 2) & 0x3C3C3C3Cu;
                    constexpr uint32_t SEL[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        escala[d * 4u + p] = __builtin_bit_cast(meio2_m5, __builtin_amdgcn_perm(hi, lo, SEL[p]) + 0x3C003C00u);
                    }
                }
            }
            const uint32_t ws[3] = {w[q].x, w[q].y, w[q].z};
            #pragma unroll
            for (uint32_t d = 0u; d < 3u; ++d) {
                const uint32_t lo_b = ((ws[d] << 4) & 0x80808080u) | ((ws[d] << 1) & 0x0E0E0E0Eu);
                const uint32_t hi_b = (ws[d] & 0x80808080u) | ((ws[d] >> 3) & 0x0E0E0E0Eu);
                constexpr uint32_t SEL[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const meio2_m5 pw = __builtin_bit_cast(meio2_m5, __builtin_amdgcn_perm(hi_b, lo_b, SEL[p])) * escala[d * 4u + p];
                    float& a0 = acc[d * 8u + p * 2u];
                    float& a1 = acc[d * 8u + p * 2u + 1u];
                    a0 = fixar_vgpr_m5(fmaf(float(pw[0]), c[q].h, a0));
                    a1 = fixar_vgpr_m5(fmaf(float(pw[1]), c[q].h, a1));
                }
            }
        }
    };

    Coluna ca[LEVA], cb[LEVA];
    uint3 wa[LEVA], wb[LEVA];
    uint32_t na = pedir(ca, wa);
    while (na > 0u) {
        const uint32_t nb = pedir(cb, wb);
        somar(na, ca, wa);
        if (nb == 0u) break;
        na = pedir(ca, wa);
        somar(nb, cb, wb);
    }

    // Soma das 8 ondas em ordem fixa.
    alignas(16) __shared__ float lds[8][uint32_t(MOE_LATENTE)];
    #pragma unroll
    for (uint32_t j = 0u; j < LINHAS_VIA / 4u; ++j) {
        *reinterpret_cast<float4*>(&lds[onda][lane * LINHAS_VIA + j * 4u]) =
            make_float4(acc[j * 4u], acc[j * 4u + 1u], acc[j * 4u + 2u], acc[j * 4u + 3u]);
    }
    barreira_lds_m5();
    float* y = y_partes + (uint64_t(par) * MOE_W2_PARTES + parte) * uint32_t(MOE_LATENTE) + tid;
    #pragma unroll
    for (uint32_t j = 0u; j < uint32_t(MOE_LATENTE) / 256u; ++j) {
        float v[8];
        #pragma unroll
        for (uint32_t o = 0u; o < 8u; ++o) v[o] = lds[o][tid + j * 256u];
        y[j * 256u] = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    }
}

/**
 * `w1` do Latent MoE no decode: um grupo por bloco de 32 linhas e par (token, slot). Com `TM = 4`, o primeiro par de cada expert atende todos os
 * tokens que o escolheram e os demais pares dele não fazem nada: cada expert é lido uma vez.
 *
 * @tparam TM `1` = um token por expert, para qualquer `M`; `4` = deduplicado, para `M = 2..4`
 * @param u_latente `[M, 768]` BF16 entrada pós-`down_proj`
 * @param w1_dados `[512, 4096, 384]` U8 MXFP4 empacotado
 * @param w1_delta_smem escalas Delta-E8M0
 * @param ids_experts `[M, 10]` int32 experts selecionados
 * @param h_out `[M, 10, 4096]` BF16 saída pós-`sqReLU` clamp
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(4096 / 32, tokens * 10)`, Block: `(256)`, `0 B/lane` spill. Os 10 experts de um token são distintos, logo um expert tem no máximo `M` pares, e eles cabem em 4 bytes. A conta de
 *   um par não depende de `TM`: `M = 1` e `M = 2..4` dão os mesmos bits.
 */
template <int TM>
__global__ __launch_bounds__(256, 4)
void moe_latente_w1_m5(
    const uint16_t* __restrict__ u_latente,
    const uint8_t* __restrict__ w1_dados,
    const uint8_t* __restrict__ w1_delta_smem,
    const int32_t* __restrict__ ids_experts,
    uint16_t* __restrict__ h_out,
    uint32_t tokens
) {
    const uint32_t par = blockIdx.y;
    constexpr uint32_t SLOTS = uint32_t(dimensoes_mistral5::TOPK);
    if constexpr (TM == 1) {
        projetar_w1_decode_m5<1>(u_latente, w1_dados, w1_delta_smem, uint32_t(ids_experts[par]), 1u,
                                 ((par / SLOTS) << 4) | (par % SLOTS), h_out);
    } else {
        static_assert(uint32_t(TM) * SLOTS <= 64u, "the pair mask has 64 bits");
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t total = tokens * SLOTS;
        const int32_t id0 = ids_experts[(lane < total) ? lane : (total - 1u)];
        const int32_t id1 = ids_experts[(lane + 32u < total) ? (lane + 32u) : (total - 1u)];
        const int32_t exp_id = int32_t(__builtin_amdgcn_readlane((par < 32u) ? uint32_t(id0) : uint32_t(id1), par & 31u));
        uint64_t iguais = uint64_t(__builtin_amdgcn_ballot_w32(id0 == exp_id)) | (uint64_t(__builtin_amdgcn_ballot_w32(id1 == exp_id)) << 32);
        iguais &= (1ull << total) - 1ull;
        if (uint32_t(__builtin_ctzll(iguais)) != par) return;
        const uint32_t cnt = uint32_t(__builtin_popcountll(iguais));
        uint32_t pares = 0u;
        #pragma unroll
        for (uint32_t c = 0u; c < uint32_t(TM); ++c) {
            if (iguais != 0ull) {
                const uint32_t p = uint32_t(__builtin_ctzll(iguais));
                iguais &= iguais - 1ull;
                pares |= (((p / SLOTS) << 4) | (p % SLOTS)) << (c * 8u);
            }
        }
        projetar_w1_decode_m5<TM>(u_latente, w1_dados, w1_delta_smem, uint32_t(exp_id), cnt, pares, h_out);
    }
}

}  // namespace megakernel::mistral5
