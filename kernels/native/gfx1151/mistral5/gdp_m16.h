/**
 * Kernels nativos `gfx1151` para o mixer Gated DeltaProduct (`gdp`, `H=3` reflexões Householder, `mamba2` gate).
 *
 * Responsabilidades:
 * - aplicar a convolução causal `conv1d` (`k=4`) + `SiLU` sobre `q[3072]`, `k[9216]` e `v[4608]` atualizando o
 *   histórico circular de 3 estados anteriores;
 * - executar a recorrência Gated DeltaProduct com `3` reflexões Householder (`num_householder=3`) 100% fundida em
 *   registradores VGPR (`32` floats de estado por thread em `24` CTAs × `256` threads = `0 B/lane` spill, 0 LDS por
 *   passo de reflexão), aplicando `softplus` decay (`exp(-exp(A_log) * softplus(a + dt_bias))`), L2-norm em `q` e
 *   `k_j`, e `RMSNorm(o_norm) * SiLU(wo_gate)` (output gate estilo Mamba2) na mesma passada!
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Estado por cabeça é `128 × 64` FP32 (`32 KiB`, metade do Qwen GDN `128 × 128`). Com `1` CTA por cabeça
 *   (`24` CTAs total para `24` cabeças), cada CTA processa todas as `64` colunas V com `256` threads (`4` threads
 *   por coluna V, `32` linhas K por thread), permitindo reduzir a `o_norm` exata sobre as 64 dimensões da cabeça em
 *   `lds_o[64]`. Cada produto `S^T k_j` e `S^T q` reduz os 4 lanes da mesma coluna via `__shfl_xor` intra-wave32 sem
 *   nenhuma barreira LDS dentro do loop Householder!
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/**
 * Convolução causal depthwise `k=4` + `SiLU` fundida para os 16.896 canais `[q(3072) | k(9216) | v(4608)]` do GDP,
 * lendo diretamente do buffer fundido `buf_gdp_in[M, 18432]` e gravando `buf_gdp_qkv_f32[M, 16896]` (1 único
 * lançamento por camada GDP em vez de 3, preservando `δ = 0` e snapshots MTP `t < 3`).
 *
 * @param entrada_in [M, stride_in] BF16 saída fundida de `w_in_proj` (`stride_in = 18432`)
 * @param peso_conv [16896, 4] BF16 pesos concatenados `[q_conv1d | k_conv1d | v_conv1d]`
 * @param estado_conv [16896, 3] FP32 histórico contíguo dos 3 tokens anteriores (atualizado in-place)
 * @param saida_qkv [M, 16896] FP32 pós-conv + SiLU contíguo `[q | k | v]` por token
 * @param canais total de canais (`16896`)
 * @param stride_in stride em elementos BF16 entre tokens em `entrada_in` (`18432`)
 * @param tokens quantidade M de tokens sequenciais da vaga (`1..2048`)
 * @param snap_conv_out opcional `[3, stride_snap_floats]` FP32 gravando `(s0,s1,s2)` após cada token `t < 3`
 * @param stride_snap_floats stride em floats entre snapshots consecutivos (`t` e `t+1`), ignorado se `snap_conv_out == nullptr`
 * @return void
 * @llmdoc Grid: `((16896 + 255) / 256) = 66`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void gdp_conv1d_silu_qkv_m16(
    const uint16_t* __restrict__ entrada_in,
    const uint16_t* __restrict__ peso_conv,
    float* __restrict__ estado_conv,
    float* __restrict__ saida_qkv,
    uint32_t canais,
    uint32_t stride_in,
    uint32_t tokens,
    float* __restrict__ snap_conv_out = nullptr,
    uint64_t stride_snap_floats = 0ull
) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= canais) return;

    const uint16_t* wc = peso_conv + uint64_t(c) * 4ull;
    const float w0 = bf16_para_f32(wc[0]);
    const float w1 = bf16_para_f32(wc[1]);
    const float w2 = bf16_para_f32(wc[2]);
    const float w3 = bf16_para_f32(wc[3]);

    float* st = estado_conv + uint64_t(c) * 3ull;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    for (uint32_t t = 0; t < tokens; ++t) {
        const float x = bf16_para_f32(entrada_in[uint64_t(t) * stride_in + c]);
        const float acc = fmaf(w3, x, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
        const float y = acc / (1.0f + expf(-acc));
        saida_qkv[uint64_t(t) * canais + c] = y;
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (snap_conv_out != nullptr && t < 3u) {
            float* dst_snap = snap_conv_out + uint64_t(t) * stride_snap_floats + uint64_t(c) * 3ull;
            dst_snap[0] = s0;
            dst_snap[1] = s1;
            dst_snap[2] = s2;
        }
    }

    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

/**
 * Recorrência Gated DeltaProduct com 3 reflexões Householder fundidas em VGPRs + `RMSNormGated(norm_before_gate=False)`,
 * com gravação opcional de snapshots do estado `S` após cada token `t < 3` para rollback MTP `M=4` (`δ = 0`).
 *
 * @param q_in [M, 24, 128] FP32 pós-conv+SiLU
 * @param k_in [M, 24, 3, 128] FP32 pós-conv+SiLU das 3 chaves Householder (layout `[tokens, cabecas, householder, dk]`)
 * @param v_in [M, 24, 3, 64] FP32 pós-conv+SiLU dos 3 valores Householder (layout `[tokens, cabecas, householder, dv]`)
 * @param beta_bruto [M, 24, 3] BF16 projeção `w_beta` antes de sigmoid (layout `[tokens, cabecas, householder]`)
 * @param decay_bruto [M, 24] BF16 projeção `w_decay` antes de softplus
 * @param z_gate [M, 24, 64] BF16 projeção `wo_gate` (Mamba2 output gate aplicado ANTES da RMSNorm)
 * @param a_log [24] BF16 parâmetro `decay.A_log`
 * @param dt_bias [24] BF16 parâmetro `decay.dt_bias`
 * @param o_norm_peso [1536] BF16 parâmetro `o_norm.weight` (aplicado sobre os 64 dims da cabeça)
 * @param estado_s [24, 64, 128] FP32 estado matricial `S` (layout `[cabeca, col_v, lin_k]` contíguo por thread)
 * @param saida_o [M, 24, 64] BF16 saída pós-`RMSNorm(o * SiLU(z)) * o_norm` pronta para `wo`
 * @param tokens quantidade M de tokens sequenciais (`1..2048`)
 * @param escala_beta multiplicador de `sigmoid(beta)` (`1.0f` padrão ML5)
 * @param eps_norm epsilon da `o_norm` (`1e-5f`)
 * @param snap_s_out opcional `[3, stride_snap_floats]` FP32 gravando `S` após cada token `t < 3`
 * @param stride_snap_floats stride em floats entre snapshots consecutivos (`t` e `t+1`), ignorado se `snap_s_out == nullptr`
 * @return void
 * @llmdoc Grid: `(24)` (`1` CTA por cabeça `0..23`), Block: `(256)` (`8` waves32; cada grupo de 4 threads consecutivas
 *   cobre 1 coluna V `0..63`, com cada thread retendo `32` linhas K do estado `S[24, 64, 128]` em `32 VGPRs`,
 *   L2-norm em `q` (escalado por `1/sqrt(128)`) e `k[0..2]`, e `RMSNormGated(norm_before_gate=False)` sobre todas
 *   as 64 dimensões da cabeça via `lds_o[64]`, com `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 4)
void gdp_recorrencia_h3_m16(
    const float* __restrict__ qkv_in,
    const uint16_t* __restrict__ beta_decay_bruto,
    const uint16_t* __restrict__ entrada_in,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ o_norm_peso,
    float* __restrict__ estado_s,
    uint16_t* __restrict__ saida_o,
    uint32_t tokens,
    float escala_beta,
    float eps_norm,
    float* __restrict__ snap_s_out = nullptr,
    uint64_t stride_snap_floats = 0ull
) {
    // 1 CTA = 1 cabeça (Grid = 24 CTAs; 256 threads = 64 colunas V × 4 partes de 32 linhas K = 128 linhas K)
    const uint32_t cabeca = blockIdx.x;
    if (cabeca >= uint32_t(dimensoes_mistral5::GDP_CABECAS_V)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t col_v = tid >> 2;      // 0..63
    const uint32_t parte_k = tid & 3u;    // 0..3 -> linhas [parte_k*32 .. parte_k*32 + 31]
    const uint32_t k_base = parte_k * 32u;

    constexpr uint32_t DK = uint32_t(dimensoes_mistral5::GDP_DIM_QK_CABECA);  // 128
    constexpr uint32_t DV = uint32_t(dimensoes_mistral5::GDP_DIM_V_CABECA);   // 64
    constexpr uint32_t NH = uint32_t(dimensoes_mistral5::GDP_CABECAS_V);      // 24
    constexpr uint32_t HH = uint32_t(dimensoes_mistral5::GDP_HOUSEHOLDER);    // 3
    constexpr uint32_t OFF_K = uint32_t(dimensoes_mistral5::GDP_DIM_Q);                      // 3072
    constexpr uint32_t OFF_V = OFF_K + uint32_t(dimensoes_mistral5::GDP_DIM_K);              // 12288
    constexpr uint32_t STRIDE_QKV = OFF_V + uint32_t(dimensoes_mistral5::GDP_DIM_V);         // 16896
    constexpr uint32_t STRIDE_IN = STRIDE_QKV + uint32_t(dimensoes_mistral5::GDP_DIM_SAIDA); // 18432
    constexpr uint32_t OFF_DECAY = uint32_t(dimensoes_mistral5::GDP_LINHAS_BETA);            // 72
    constexpr uint32_t STRIDE_BD = OFF_DECAY + uint32_t(dimensoes_mistral5::GDP_LINHAS_DECAY); // 96
    constexpr float ESCALA_Q = 0.08838834764831844f;                          // 1 / sqrt(128)
    constexpr float EPS_L2 = 1e-6f;

    // Carrega os 32 floats do estado S[cabeca, col_v, k_base..k_base+31] via 8 × float4 (128-bit alinhado)
    const uint64_t off_s = (uint64_t(cabeca) * DV + col_v) * DK + k_base;
    float* s_ptr = estado_s + off_s;
    float s_reg[32];
    const float4* s_ptr4 = reinterpret_cast<const float4*>(s_ptr);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const float4 v = s_ptr4[i];
        s_reg[i * 4u + 0u] = v.x;
        s_reg[i * 4u + 1u] = v.y;
        s_reg[i * 4u + 2u] = v.z;
        s_reg[i * 4u + 3u] = v.w;
    }

    const float exp_alog = expf(bf16_para_f32(a_log[cabeca]));
    const float bias_dt = bf16_para_f32(dt_bias[cabeca]);
    const float w_onorm = bf16_para_f32(o_norm_peso[cabeca * DV + col_v]);

    __shared__ float lds_q[DK];
    __shared__ float lds_k[HH][DK];
    __shared__ float lds_v[HH][DV];
    __shared__ float lds_o[DV];

    for (uint32_t t = 0; t < tokens; ++t) {
        // Carrega q[t, h, 128], k[t, h, 0..2, 128] e v[t, h, 0..2, 64] do buffer contíguo qkv_in[t, 16896]
        const float* qkv_t = qkv_in + uint64_t(t) * STRIDE_QKV;
        const float* qt = qkv_t + uint64_t(cabeca) * DK;
        if (tid < DK) lds_q[tid] = qt[tid];
        #pragma unroll
        for (uint32_t j = 0; j < HH; ++j) {
            const float* kt = qkv_t + OFF_K + (uint64_t(cabeca) * HH + j) * DK;
            if (tid < DK) lds_k[j][tid] = kt[tid];
            const float* vt = qkv_t + OFF_V + (uint64_t(cabeca) * HH + j) * DV;
            if (tid < DV) lds_v[j][tid] = vt[tid];
        }
        __syncthreads();

        // L2-norm em q (escalado por 1/sqrt(128)) e k[0..2] nas primeiras 4 waves
        if (tid < 128u) {
            const uint32_t vec = tid >> 5;   // 0=q, 1=k0, 2=k1, 3=k2
            const uint32_t lane = tid & 31u;
            float* alvo = (vec == 0u) ? lds_q : lds_k[vec - 1u];
            float n2 = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float x = alvo[lane + i * 32u];
                n2 = fmaf(x, x, n2);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) n2 += __shfl_xor(n2, off, 32);
            const float inv = rsqrtf(n2 + EPS_L2) * ((vec == 0u) ? ESCALA_Q : 1.0f);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) alvo[lane + i * 32u] *= inv;
        }
        __syncthreads();

        // Decaimento softplus: g = exp(-exp(A_log) * softplus(a + dt_bias))
        const uint16_t* bd_t = beta_decay_bruto + uint64_t(t) * STRIDE_BD;
        const float x_dt = bf16_para_f32(bd_t[OFF_DECAY + cabeca]) + bias_dt;
        const float sp_dt = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float g = expf(-exp_alog * sp_dt);
        #pragma unroll
        for (uint32_t i = 0; i < 32u; ++i) s_reg[i] *= g;

        // 3 reflexões Householder sequenciais 100% em registradores VGPR (zero __syncthreads no loop!)
        #pragma unroll
        for (uint32_t j = 0; j < HH; ++j) {
            const float bj = bf16_para_f32(bd_t[uint64_t(cabeca) * HH + j]);
            const float beta = escala_beta / (1.0f + expf(-bj));

            float dot_sk = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) dot_sk = fmaf(s_reg[i], lds_k[j][k_base + i], dot_sk);
            // Redução exata dos 4 lanes da mesma coluna V (parte_k = 0..3) intra-wave32
            dot_sk += __shfl_xor(dot_sk, 1, 32);
            dot_sk += __shfl_xor(dot_sk, 2, 32);

            const float erro_v = beta * (lds_v[j][col_v] - dot_sk);
            #pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) s_reg[i] = fmaf(lds_k[j][k_base + i], erro_v, s_reg[i]);
        }

        // Snapshot exato do estado S após o token t (8 × float4 para rollback MTP M=4 sem recomputação)
        if (snap_s_out != nullptr && t < 3u) {
            float4* dst_snap4 = reinterpret_cast<float4*>(snap_s_out + uint64_t(t) * stride_snap_floats + off_s);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                dst_snap4[i] = make_float4(s_reg[i * 4u + 0u], s_reg[i * 4u + 1u],
                                           s_reg[i * 4u + 2u], s_reg[i * 4u + 3u]);
            }
        }

        // Leitura da saída y = S^T q e multiplicação pelo gate SiLU(z) ANTES da RMSNorm (norm_before_gate=False)
        float dot_sq = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 32u; ++i) dot_sq = fmaf(s_reg[i], lds_q[k_base + i], dot_sq);
        dot_sq += __shfl_xor(dot_sq, 1, 32);
        dot_sq += __shfl_xor(dot_sq, 2, 32);
        if (parte_k == 0u) {
            const uint16_t* z_t = entrada_in + uint64_t(t) * STRIDE_IN + STRIDE_QKV;
            const float z = bf16_para_f32(z_t[uint64_t(cabeca) * DV + col_v]);
            const float silu_z = z / (1.0f + expf(-z));
            lds_o[col_v] = dot_sq * silu_z;
        }
        __syncthreads();

        // RMSNorm(o * SiLU(z)) * o_norm_peso nos 64 elementos da cabeça (Mamba2 RMSNormGated norm_before_gate=False)
        if (tid < 32u) {
            const float v0 = lds_o[tid];
            const float v1 = lds_o[tid + 32u];
            float e2 = fmaf(v0, v0, v1 * v1);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) e2 += __shfl_xor(e2, off, 32);
            const float inv_rms = rsqrtf(e2 / float(DV) + eps_norm);
            lds_q[0] = inv_rms;
        }
        __syncthreads();
        if (parte_k == 0u) {
            saida_o[(uint64_t(t) * NH + cabeca) * DV + col_v] = f32_para_bf16(lds_o[col_v] * lds_q[0] * w_onorm);
        }
        __syncthreads();
    }

    // Grava o estado S atualizado de volta na memória global via 8 × float4 (128-bit alinhado)
    float4* s_dst4 = reinterpret_cast<float4*>(s_ptr);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        s_dst4[i] = make_float4(s_reg[i * 4u + 0u], s_reg[i * 4u + 1u],
                                s_reg[i * 4u + 2u], s_reg[i * 4u + 3u]);
    }
}

}  // namespace megakernel::mistral5
