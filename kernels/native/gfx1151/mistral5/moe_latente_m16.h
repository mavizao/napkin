/**
 * Kernels nativos `gfx1151` para o Shortcut Latent-MoE do Mistral 5 Nano (`512E`, `top-10`, `768->4096->768`, MXFP4 +
 * Delta-E8M0 v2.2 em SMEM `address_space(4)`).
 *
 * Responsabilidades:
 * - roteamento `NORMALIZED_SIGMOID` + `router_biases` no espaço de score com `routed_scale = 3.16` selecionando os
 *   `10` melhores entre `512` experts por token;
 * - projeção `w1` (`768 -> 4096`, `K = 24` grupos MXFP4, `T = 3` passos por onda com `PrefetchOnda32DeltaE8M0<SB, 3>`
 *   em apenas 5 SGPRs!) com ativação `squared_relu` + clamp `tanh_clamp_scale = 16.0`;
 * - projeção `w2` (`4096 -> 768`, `K = 128` grupos MXFP4, 2 metades de `T = 8` com `PrefetchOnda32DeltaE8M0<SB, 8>`)
 *   ponderada pelos pesos do roteador e acumulada em FP32.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Reutiliza 100% do leitor lossless `PrefetchOnda32DeltaE8M0` de `mxfp4_delta_e8m0.h` (SMEM `K$`, `0 B/lane`
 *   spill) e a desquantização E2M1 em registradores FP16/FP32. Por operar no espaço latente `768`, cada expert lê
 *   apenas `3,035 MiB` (4× menor que `dim=3072`) e não possui `w3` (apenas `w1` e `w2`).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include "../mxfp4_delta_e8m0.h"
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
 * @param clamp_scale escala do clamp tanh (`16.0f`)
 * @return float `ReLU(clamp_scale * tanh(x / clamp_scale))^2` para finitos, ou `NaN`/`+Inf` se `x` não-finito
 */
__device__ __forceinline__ float sqrelu_clamp_seguro_m5(float x, float clamp_scale) {
    if (!isfinite(x)) return isnan(x) ? x : ((x > 0.0f) ? x : 0.0f);
    const float clamped = clamp_scale * tanhf(x / clamp_scale);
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
 */
__device__ __forceinline__ float decodificar_e8m0_f16_escala(uint8_t e) {
    if (e <= 240u) return __uint_as_float((uint32_t(e) + 14u) << 23);
    return decodificar_e8m0(e) * 16384.0f;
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
 * @param logits [M, 512] FP32 logits brutos `gate.weight @ x_moe`
 * @param biases [512] FP32 `router_biases` somados ao score sigmoid apenas para seleção
 * @param ids_out [M, 10] int32 índices dos 10 experts selecionados
 * @param pesos_out [M, 10] FP32 pesos normalizados * `routed_scale` (`3.16f`)
 * @param tokens quantidade M de tokens
 * @param escala_roteado `3.16f` (`moe.routed_scale`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(32)` (1 wave32 por token; 10 rodadas de redução warp em 5 `__shfl_xor`,
 *   empate quebrado estritamente pelo menor índice de expert — bit-idêntico à seleção serial).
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
    const uint32_t tok = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t lane = threadIdx.x;

    const float* lg = logits + uint64_t(tok) * 512ull;
    float sc[16];
    float sel[16];
    int local_nfin = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t e = lane + uint32_t(j) * 32u;
        const float lv = lg[e];
        const float bv = biases[e];
        const float s = 1.0f / (1.0f + expf(-lv));
        if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) local_nfin = 1;
        sc[j] = s;
        sel[j] = s + bv;
    }

    if (__any(local_nfin != 0)) {
        if (lane < uint32_t(dimensoes_mistral5::TOPK)) {
            ids_out[uint64_t(tok) * 10ull + lane] = int32_t(lane);
            pesos_out[uint64_t(tok) * 10ull + lane] = nanf("");
        }
        return;
    }

    int32_t meu_id = 0;
    float meu_sc = 0.0f;
    float soma = 0.0f;
    #pragma nounroll
    for (int r = 0; r < dimensoes_mistral5::TOPK; ++r) {
        float bv = sel[0];
        int32_t bi = int32_t(lane);
        float bs = sc[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j) {
            const float v = sel[j];
            const int32_t id = int32_t(lane + uint32_t(j) * 32u);
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
                bs = sc[j];
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            const float os = __shfl_xor(bs, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        soma += bs;
        if (int(lane) == r) {
            meu_id = bi;
            meu_sc = bs;
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (int32_t(lane + uint32_t(j) * 32u) == bi) {
                sel[j] = -INFINITY;
            }
        }
    }

    const float inv = (soma > 0.0f) ? (escala_roteado / soma) : nanf("");
    if (lane < uint32_t(dimensoes_mistral5::TOPK)) {
        ids_out[uint64_t(tok) * 10ull + lane] = meu_id;
        pesos_out[uint64_t(tok) * 10ull + lane] = meu_sc * inv;
    }
}

/**
 * Projeção `w1` do Latent MoE (`768 -> 4096`) com MXFP4 `v_perm_b32` + `v_dot2_f32_f16` + carga não-temporal +
 * Delta-E8M0 SMEM (`T = 3` passos) e ativação `sqReLU` clamp em alta ocupação (`<= 64 VGPRs`, `4 CTAs/CU`).
 *
 * @param u_latente [M, 768] BF16 entrada pós-`down_proj`
 * @param w1_dados [512, 4096, 384] U8 MXFP4 empacotado (2 nibbles por byte)
 * @param w1_delta_smem buffer Delta-E8M0 v2.2 das escalas de `w1` (`196.608` super-blocos)
 * @param ids_experts [M, 10] int32 experts selecionados
 * @param h_out [M, 10, 4096] BF16 saída pós-ativação `ReLU(clamp_scale * tanh(y / clamp_scale))^2`
 * @param tokens quantidade M de tokens
 * @param clamp_scale escala do clamp tanh (`16.0f`)
 * @return void
 * @llmdoc Grid: `(4096 / 32, 10, tokens)` (`8` waves32 por CTA = `32` linhas/CTA; `u_latente[768]` convertido uma vez
 *   para FP16 em `1,5 KiB` de LDS compartilhada), Block: `(256)`. Percorre as 3 fatias de 256 colunas (`k = 0..2`)
 *   em laço `#pragma nounroll` (1 `uint4` vivo por vez) mantendo ocupação máxima em `gfx1151` (`0 B/lane` spill) e
 *   ordem `fmaf` bit-idêntica à variante deduplicada `moe_latente_w1_dedup_m4_m16`.
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_w1_delta_m16(
    const uint16_t* __restrict__ u_latente,
    const uint8_t* __restrict__ w1_dados,
    const uint8_t* __restrict__ w1_delta_smem,
    const int32_t* __restrict__ ids_experts,
    uint16_t* __restrict__ h_out,
    uint32_t tokens,
    float clamp_scale
) {
    const uint32_t tok = blockIdx.z;
    const uint32_t slot = blockIdx.y;
    if (tok >= tokens || slot >= uint32_t(dimensoes_mistral5::TOPK)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;           // 0..7
    const uint32_t lane = tid & 31u;          // 0..31
    const uint32_t linha_local = lane >> 3;   // 0..3
    const uint32_t g_lane = lane & 7u;        // 0..7 -> 3 passos de 8 grupos = 24 grupos = 768 dims
    const uint32_t linha_base_onda = (blockIdx.x * 8u + onda) * 4u;
    const uint32_t linha = linha_base_onda + linha_local;
    const uint32_t exp_id = uint32_t(ids_experts[uint64_t(tok) * 10ull + slot]);

    alignas(16) __shared__ uint32_t lds_u_f16[384];  // 768 FP16 = 384 pares meio2
    const uint32_t* u_pares = reinterpret_cast<const uint32_t*>(u_latente + uint64_t(tok) * 768ull);
    for (uint32_t i = tid; i < 384u; i += 256u) {
        lds_u_f16[i] = par_bf16_para_par_f16(u_pares[i]);
    }
    __syncthreads();

    constexpr uint32_t SB_W1 = dimensoes_mistral5::MOE_W1_SB_POR_BANCO;
    const uint64_t idx_escala_base = (uint64_t(exp_id) * 4096ull + uint64_t(linha_base_onda)) * 24ull;
    const uint32_t w32_0 = uint32_t(idx_escala_base >> 5);
    const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W1, 3>(w1_delta_smem, w32_0);
    uint32_t esc_w[3];
    pf.decodificar_todos(w1_delta_smem, w32_0, lane, esc_w);

    const uint8_t* w_lin = w1_dados + (uint64_t(exp_id) * 4096ull + uint64_t(linha)) * 384ull;

    float acc = 0.0f;
    #pragma nounroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t g = k * 8u + g_lane;
        const uint32_t pos_rel = linha_local * 24u + g;
        const uint32_t idx_w = pos_rel >> 5;
        const int src_lane = int(pos_rel & 31u);
        const uint32_t e0 = uint32_t(__shfl(int(esc_w[0]), src_lane, 32));
        const uint32_t e1 = uint32_t(__shfl(int(esc_w[1]), src_lane, 32));
        const uint32_t e2 = uint32_t(__shfl(int(esc_w[2]), src_lane, 32));
        const float esc = decodificar_e8m0_f16_escala(uint8_t((idx_w == 0u) ? e0 : ((idx_w == 1u) ? e1 : e2)));
        const uint4 pk = carregar_peso_nt(w_lin + g * 16u);
        const float d = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_u_f16 + g * 16u));
        acc = (k == 0u) ? (d * esc) : fmaf(d, esc, acc);
    }

    // Redução dos 8 lanes da mesma linha de saída
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 4, 32);

    if (g_lane == 0u) {
        h_out[(uint64_t(tok) * 10ull + slot) * 4096ull + linha] = f32_para_bf16(sqrelu_clamp_seguro_m5(acc, clamp_scale));
    }
}

/**
 * Projeção `w2` paralela por expert do Latent MoE (`4096 -> 768`) com MXFP4 `v_perm_b32` + `v_dot2_f32_f16` +
 * Delta-E8M0 SMEM em alta ocupação (`Grid(48, 10, tokens)` = `480` CTAs em `M=1`, `12` CTAs/CU exatos, `16` linhas/CTA
 * amortizando `lds_h_f16` em `2×`, `<= 64 VGPRs`), gravando `[M, 10, 768]` FP32 para `moe_latente_reduzir_w2_m5` (`δ = 0`).
 *
 * @param h_in [M, 10, 4096] BF16 saída pós-ativação de `w1`
 * @param w2_dados [512, 768, 2048] U8 MXFP4 empacotado
 * @param w2_delta_smem buffer Delta-E8M0 v2.2 das escalas de `w2` (`196.608` super-blocos)
 * @param ids_experts [M, 10] int32 experts selecionados
 * @param y_parcial_f32 [M, 10, 768] FP32 saída por slot pronta para `moe_latente_reduzir_w2_m5`
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(768 / 16, 10, tokens)` (`480` CTAs em `M=1` = `12` CTAs/CU exatos nas 40 CUs de `gfx1151`),
 *   Block: `(256)`. Cada onda processa 2 linhas (`r = 0..1`) reutilizando `lds_h_f16[2048]` (`8 KiB`) e percorrendo
 *   `k = 0..3` com `#pragma nounroll` (`0 B/lane` spill, ordem `fmaf` bit-idêntica à variante deduplicada).
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_w2_delta_m16(
    const uint16_t* __restrict__ h_in,
    const uint8_t* __restrict__ w2_dados,
    const uint8_t* __restrict__ w2_delta_smem,
    const int32_t* __restrict__ ids_experts,
    float* __restrict__ y_parcial_f32,
    uint32_t tokens
) {
    const uint32_t tok = blockIdx.z;
    const uint32_t slot = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t linha_base = blockIdx.x * 16u + onda;
    if (tok >= tokens || slot >= uint32_t(dimensoes_mistral5::TOPK)) return;

    const uint32_t exp_id = uint32_t(ids_experts[uint64_t(tok) * 10ull + slot]);

    alignas(16) __shared__ uint32_t lds_h_f16[2048];  // 4096 FP16 = 8 KiB (4 CTAs/CU = 32 KiB <= 64 KiB)
    const uint32_t* h_pares = reinterpret_cast<const uint32_t*>(
        h_in + (uint64_t(tok) * 10ull + slot) * 4096ull);
    #pragma unroll 4
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        lds_h_f16[i] = par_bf16_para_par_f16(h_pares[i]);
    }
    __syncthreads();

    constexpr uint32_t SB_W2 = dimensoes_mistral5::MOE_W2_SB_POR_BANCO;
    #pragma nounroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        const uint32_t linha = linha_base + r * 8u;
        if (linha >= uint32_t(dimensoes_mistral5::MOE_LATENTE)) break;

        const uint64_t idx_esc = (uint64_t(exp_id) * 768ull + uint64_t(linha)) * 128ull;
        const uint32_t w32_0 = uint32_t(idx_esc >> 5);
        const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W2, 4>(w2_delta_smem, w32_0);
        uint32_t esc_w[4];
        pf.decodificar_todos(w2_delta_smem, w32_0, lane, esc_w);

        const uint8_t* w_lin = w2_dados + (uint64_t(exp_id) * 768ull + uint64_t(linha)) * 2048ull;

        float acc_e = 0.0f;
        #pragma nounroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t g = k * 32u + lane;
            const uint32_t e_byte = (k == 0u) ? esc_w[0] : ((k == 1u) ? esc_w[1] : ((k == 2u) ? esc_w[2] : esc_w[3]));
            const float esc = decodificar_e8m0_f16_escala(uint8_t(e_byte));
            const uint4 pk = carregar_peso_nt(w_lin + g * 16u);
            const float d = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_h_f16 + g * 16u));
            acc_e = (k == 0u) ? (d * esc) : fmaf(d, esc, acc_e);
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc_e += __shfl_xor(acc_e, off, 32);
        if (lane == 0u) {
            y_parcial_f32[(uint64_t(tok) * 10ull + slot) * 768ull + linha] = acc_e;
        }
    }
}

/**
 * Deduplica em GPU os até `40` pares `(tok, slot)` de `M = 2..4` tokens do Latent MoE para verify MTP capturável
 * em `hipGraph_t` (`0` sincronizações host, `0` atômicos no caminho crítico, `0 B/lane` spill).
 *
 * @param ids_experts [tokens, 10] int32 experts escolhidos pelo roteador
 * @param n_unicos_out [1] uint32 quantidade de experts distintos (`<= tokens * 10 <= 40`)
 * @param exp_u_out [40] int32 ID do expert de cada grupo único `u`
 * @param cnt_u_out [40] uint8 quantidade de tokens (`1..4`) que selecionaram o expert `u`
 * @param pares_u_out [40] uint32 até 4 bytes empacotados `(tok << 4) | slot` para o expert `u`
 * @param tokens quantidade M de tokens (`2..4`)
 * @param acum_unicos_diag opcional `[1]` uint32 acumulador diagnóstico de experts distintos (ou nullptr)
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(32)` (1 wave32, `< 1 µs`). Como cada token escolhe 10 experts distintos entre si,
 *   nenhum expert aparece mais de `tokens <= 4` vezes, cabendo exatamente nos 4 bytes de `pares_u_out[u]`.
 */
__global__ __launch_bounds__(32, 1)
void moe_latente_dedup_m4_m16(
    const int32_t* __restrict__ ids_experts,
    uint32_t* __restrict__ n_unicos_out,
    int32_t* __restrict__ exp_u_out,
    uint8_t* __restrict__ cnt_u_out,
    uint32_t* __restrict__ pares_u_out,
    uint32_t tokens,
    unsigned int* __restrict__ acum_unicos_diag = nullptr
) {
    if (threadIdx.x != 0u) return;
    if (tokens > 4u) {
        n_unicos_out[0] = 0xFFFFFFFFu;
        return;
    }
    __shared__ int32_t exps[40];
    __shared__ uint8_t cnts[40];
    __shared__ uint32_t pares[40];
    uint32_t n_u = 0u;
    bool estouro = false;

    for (uint32_t t = 0u; t < tokens && !estouro; ++t) {
        for (uint32_t s = 0u; s < uint32_t(dimensoes_mistral5::TOPK); ++s) {
            const int32_t e = ids_experts[uint64_t(t) * 10ull + s];
            const uint32_t par = (t << 4) | s;
            uint32_t achou = n_u;
            for (uint32_t u = 0u; u < n_u; ++u) {
                if (exps[u] == e) {
                    achou = u;
                    break;
                }
            }
            if (achou < n_u) {
                const uint32_t c = uint32_t(cnts[achou]);
                if (c < 4u) {
                    pares[achou] |= (par << (c * 8u));
                    cnts[achou] = uint8_t(c + 1u);
                } else {
                    estouro = true;
                    break;
                }
            } else if (n_u < 40u) {
                exps[n_u] = e;
                cnts[n_u] = 1u;
                pares[n_u] = par;
                ++n_u;
            } else {
                estouro = true;
                break;
            }
        }
    }

    if (estouro) {
        n_unicos_out[0] = 0xFFFFFFFFu;
        return;
    }
    n_unicos_out[0] = n_u;
    for (uint32_t u = 0u; u < n_u; ++u) {
        exp_u_out[u] = exps[u];
        cnt_u_out[u] = cnts[u];
        pares_u_out[u] = pares[u];
    }
    if (acum_unicos_diag != nullptr) {
        atomicAdd(acum_unicos_diag, n_u);
    }
}

/**
 * Projeção `w1` deduplicada do Latent MoE para verify MTP `M = 2..4` (`768 -> 4096`): lê cada expert distinto UMA
 * única vez da DRAM em alta ocupação (`__launch_bounds__(256, 4)`, 1 `uint4` vivo por vez) e o aplica a todos os
 * `1..4` tokens que o selecionaram (`δ = 0` bit-exato com `M=1`, `0 B/lane` spill).
 *
 * @param u_latente [M, 768] BF16 entrada pós-`down_proj`
 * @param w1_dados [512, 4096, 384] U8 pesos MXFP4
 * @param w1_delta_smem escalas Delta-E8M0
 * @param n_unicos_dev [1] uint32 quantidade de experts distintos
 * @param exp_u [40] int32 IDs dos experts distintos
 * @param cnt_u [40] uint8 contagem (`1..4`) por expert distinto
 * @param pares_u [40] uint32 pares `(tok << 4) | slot` empacotados
 * @param h_out [M, 10, 4096] BF16 saída pós-`sqReLU` clamp
 * @param clamp_scale escala do clamp tanh (`16.0f`)
 * @return void
 * @llmdoc Grid: `(4096 / 32, tokens * 10)`, Block: `(256)`. Percorre as 3 fatias `k = 0..2` com `#pragma nounroll`
 *   reusando o mesmo `uint4 pk` em todos os `1..4` tokens do expert (acumuladores escalares `acc0..acc3` = 0 spill).
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_w1_dedup_m4_m16(
    const uint16_t* __restrict__ u_latente,
    const uint8_t* __restrict__ w1_dados,
    const uint8_t* __restrict__ w1_delta_smem,
    const uint32_t* __restrict__ n_unicos_dev,
    const int32_t* __restrict__ exp_u,
    const uint8_t* __restrict__ cnt_u,
    const uint32_t* __restrict__ pares_u,
    uint16_t* __restrict__ h_out,
    float clamp_scale
) {
    const uint32_t u = blockIdx.y;
    const uint32_t n_unicos = n_unicos_dev[0];
    if (n_unicos == 0xFFFFFFFFu) {
        if (u == 0u && blockIdx.x == 0u && threadIdx.x == 0u) h_out[0] = uint16_t(0x7FC0u);
        return;
    }
    if (u >= n_unicos) return;

    const uint32_t exp_id = uint32_t(exp_u[u]);
    const uint32_t cnt = uint32_t(cnt_u[u]);
    const uint32_t pares = pares_u[u];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t linha_local = lane >> 3;
    const uint32_t g_lane = lane & 7u;
    const uint32_t linha_base_onda = (blockIdx.x * 8u + onda) * 4u;
    const uint32_t linha = linha_base_onda + linha_local;

    alignas(16) __shared__ uint32_t lds_u_f16[4][384];  // 6 KiB total para até 4 tokens
    for (uint32_t ci = 0u; ci < cnt; ++ci) {
        const uint32_t tok = (pares >> (ci * 8u + 4u)) & 0xFu;
        const uint32_t* u_pares = reinterpret_cast<const uint32_t*>(u_latente + uint64_t(tok) * 768ull);
        for (uint32_t i = tid; i < 384u; i += 256u) {
            lds_u_f16[ci][i] = par_bf16_para_par_f16(u_pares[i]);
        }
    }
    __syncthreads();

    constexpr uint32_t SB_W1 = dimensoes_mistral5::MOE_W1_SB_POR_BANCO;
    const uint64_t idx_escala_base = (uint64_t(exp_id) * 4096ull + uint64_t(linha_base_onda)) * 24ull;
    const uint32_t w32_0 = uint32_t(idx_escala_base >> 5);
    const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W1, 3>(w1_delta_smem, w32_0);
    uint32_t esc_w[3];
    pf.decodificar_todos(w1_delta_smem, w32_0, lane, esc_w);

    const uint8_t* w_lin = w1_dados + (uint64_t(exp_id) * 4096ull + uint64_t(linha)) * 384ull;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma nounroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t g = k * 8u + g_lane;
        const uint32_t pos_rel = linha_local * 24u + g;
        const uint32_t idx_w = pos_rel >> 5;
        const int src_lane = int(pos_rel & 31u);
        const uint32_t e0 = uint32_t(__shfl(int(esc_w[0]), src_lane, 32));
        const uint32_t e1 = uint32_t(__shfl(int(esc_w[1]), src_lane, 32));
        const uint32_t e2 = uint32_t(__shfl(int(esc_w[2]), src_lane, 32));
        const float esc = decodificar_e8m0_f16_escala(uint8_t((idx_w == 0u) ? e0 : ((idx_w == 1u) ? e1 : e2)));
        const uint4 pk = carregar_peso_nt(w_lin + g * 16u);

        const float d0 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_u_f16[0] + g * 16u));
        acc0 = (k == 0u) ? (d0 * esc) : fmaf(d0, esc, acc0);
        if (cnt > 1u) {
            const float d1 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_u_f16[1] + g * 16u));
            acc1 = (k == 0u) ? (d1 * esc) : fmaf(d1, esc, acc1);
        }
        if (cnt > 2u) {
            const float d2 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_u_f16[2] + g * 16u));
            acc2 = (k == 0u) ? (d2 * esc) : fmaf(d2, esc, acc2);
        }
        if (cnt > 3u) {
            const float d3 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_u_f16[3] + g * 16u));
            acc3 = (k == 0u) ? (d3 * esc) : fmaf(d3, esc, acc3);
        }
    }

    auto finalizar_w1 = [&](float acc, uint32_t ci) {
        acc += __shfl_xor(acc, 1, 32);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 4, 32);
        if (g_lane == 0u) {
            const uint32_t par = (pares >> (ci * 8u)) & 0xFFu;
            const uint32_t tok = par >> 4;
            const uint32_t slot = par & 0xFu;
            h_out[(uint64_t(tok) * 10ull + slot) * 4096ull + linha] =
                f32_para_bf16(sqrelu_clamp_seguro_m5(acc, clamp_scale));
        }
    };
    finalizar_w1(acc0, 0u);
    if (cnt > 1u) finalizar_w1(acc1, 1u);
    if (cnt > 2u) finalizar_w1(acc2, 2u);
    if (cnt > 3u) finalizar_w1(acc3, 3u);
}

/**
 * Projeção `w2` deduplicada do Latent MoE para verify MTP `M = 2..4` (`4096 -> 768`): lê `w2_dados` + `Delta-E8M0`
 * UMA única vez por expert distinto em 4 fatias de 1024 colunas (`8 KiB` LDS total para até 4 tokens, 1 `uint4` vivo
 * por vez, `__launch_bounds__(256, 4)`), gravando `[M, 10, 768]` FP32 para redução determinística `0..9` (`δ = 0`).
 *
 * @param h_in [M, 10, 4096] BF16 saída de `w1`
 * @param w2_dados [512, 768, 2048] U8 pesos MXFP4
 * @param w2_delta_smem escalas Delta-E8M0
 * @param n_unicos_dev [1] uint32 quantidade de experts distintos
 * @param exp_u [40] int32 IDs dos experts distintos
 * @param cnt_u [40] uint8 contagem (`1..4`) por expert distinto
 * @param pares_u [40] uint32 pares `(tok << 4) | slot` empacotados
 * @param y_parcial_f32 [M, 10, 768] FP32 saída por slot pronta para `moe_latente_reduzir_w2_m5`
 * @return void
 * @llmdoc Grid: `(768 / 8, tokens * 10)`, Block: `(256)` (`8` linhas/CTA). Ao fatiar `K = 4096` em 4 blocos de
 *   `1024` FP16 (`lds_h_f16[4][512]` = `8 KiB`), elimina os 20 VGPRs persistentes de `pk0..pk3`/`esc0..esc3`
 *   derrubando o uso de registradores para dobrar a ocupação em `gfx1151` com `0 B/lane` spill e `δ = 0`.
 */
__global__ __launch_bounds__(256, 4)
void moe_latente_w2_dedup_m4_m16(
    const uint16_t* __restrict__ h_in,
    const uint8_t* __restrict__ w2_dados,
    const uint8_t* __restrict__ w2_delta_smem,
    const uint32_t* __restrict__ n_unicos_dev,
    const int32_t* __restrict__ exp_u,
    const uint8_t* __restrict__ cnt_u,
    const uint32_t* __restrict__ pares_u,
    float* __restrict__ y_parcial_f32
) {
    const uint32_t u = blockIdx.y;
    const uint32_t n_unicos = n_unicos_dev[0];
    if (n_unicos == 0xFFFFFFFFu) {
        if (u == 0u && blockIdx.x == 0u && threadIdx.x == 0u) y_parcial_f32[0] = nanf("");
        return;
    }
    if (u >= n_unicos) return;

    const uint32_t exp_id = uint32_t(exp_u[u]);
    const uint32_t cnt = uint32_t(cnt_u[u]);
    const uint32_t pares = pares_u[u];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t linha = blockIdx.x * 8u + onda;
    if (linha >= uint32_t(dimensoes_mistral5::MOE_LATENTE)) return;

    constexpr uint32_t SB_W2 = dimensoes_mistral5::MOE_W2_SB_POR_BANCO;
    const uint64_t idx_esc = (uint64_t(exp_id) * 768ull + uint64_t(linha)) * 128ull;
    const uint32_t w32_0 = uint32_t(idx_esc >> 5);
    const auto pf = ::mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<SB_W2, 4>(w2_delta_smem, w32_0);
    uint32_t esc_w[4];
    pf.decodificar_todos(w2_delta_smem, w32_0, lane, esc_w);

    const uint8_t* w_lin = w2_dados + (uint64_t(exp_id) * 768ull + uint64_t(linha)) * 2048ull;
    alignas(16) __shared__ uint32_t lds_h_f16[4][512];  // 4 tokens × 1024 FP16 = 8 KiB

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma nounroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t off_pares = k * 512u;
        for (uint32_t ci = 0u; ci < cnt; ++ci) {
            const uint32_t par = (pares >> (ci * 8u)) & 0xFFu;
            const uint32_t tok = par >> 4;
            const uint32_t slot = par & 0xFu;
            const uint32_t* h_pares = reinterpret_cast<const uint32_t*>(
                h_in + (uint64_t(tok) * 10ull + slot) * 4096ull) + off_pares;
            lds_h_f16[ci][tid] = par_bf16_para_par_f16(h_pares[tid]);
            lds_h_f16[ci][tid + 256u] = par_bf16_para_par_f16(h_pares[tid + 256u]);
        }
        __syncthreads();

        const uint32_t g = k * 32u + lane;
        const uint32_t e_byte = (k == 0u) ? esc_w[0] : ((k == 1u) ? esc_w[1] : ((k == 2u) ? esc_w[2] : esc_w[3]));
        const float esc = decodificar_e8m0_f16_escala(uint8_t(e_byte));
        const uint4 pk = carregar_peso_nt(w_lin + g * 16u);

        const float d0 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_h_f16[0] + lane * 16u));
        acc0 = (k == 0u) ? (d0 * esc) : fmaf(d0, esc, acc0);
        if (cnt > 1u) {
            const float d1 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_h_f16[1] + lane * 16u));
            acc1 = (k == 0u) ? (d1 * esc) : fmaf(d1, esc, acc1);
        }
        if (cnt > 2u) {
            const float d2 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_h_f16[2] + lane * 16u));
            acc2 = (k == 0u) ? (d2 * esc) : fmaf(d2, esc, acc2);
        }
        if (cnt > 3u) {
            const float d3 = dot32_mxfp4_f16_fast(pk, reinterpret_cast<const uint4*>(lds_h_f16[3] + lane * 16u));
            acc3 = (k == 0u) ? (d3 * esc) : fmaf(d3, esc, acc3);
        }
        if (k + 1u < 4u) __syncthreads();
    }

    auto finalizar_w2 = [&](float acc_e, uint32_t ci) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc_e += __shfl_xor(acc_e, off, 32);
        if (lane == 0u) {
            const uint32_t par = (pares >> (ci * 8u)) & 0xFFu;
            const uint32_t tok = par >> 4;
            const uint32_t slot = par & 0xFu;
            y_parcial_f32[(uint64_t(tok) * 10ull + slot) * 768ull + linha] = acc_e;
        }
    };
    finalizar_w2(acc0, 0u);
    if (cnt > 1u) finalizar_w2(acc1, 1u);
    if (cnt > 2u) finalizar_w2(acc2, 2u);
    if (cnt > 3u) finalizar_w2(acc3, 3u);
}

}  // namespace megakernel::mistral5
