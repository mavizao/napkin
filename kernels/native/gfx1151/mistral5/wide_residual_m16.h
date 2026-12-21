/**
 * Kernels nativos `gfx1151` para o Wide Residual de 3 streams do Mistral 5 Nano (`wide_residual`).
 *
 * Responsabilidades:
 * - fundir a combinação linear dos 3 streams residuais (`read_logit[3]`) com a `RMSNorm` de entrada do sub-bloco
 *   (GDP, DSA, Shortcut MoE ou Dense FFN) em um único lançamento de banda pura (`0 B/lane` spill);
 * - atualizar os 3 streams residuais na saída de cada sub-bloco aplicando o fator de retenção
 *   (`rho_r = 1 - max_forget * sigmoid(-retention_logit_r)`) e o peso de escrita (`2 * sigmoid(write_logit_r)`);
 * - produzir o vetor final de leitura (`wide_residual_readout.read_logit` + `norm.weight`) antes de `output.weight`.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Substitui os ~160 GEMVs de Hyper-Connections do Qwen por operações de 3 escalares fundidas com RMSNorm.
 *   Todas as reduções de energia da RMSNorm correm em 256 threads (8 waves32) com 32 B de LDS, garantindo 0 B/lane
 *   de spill e alta ocupação em RDNA 3.5 (gfx1151).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <cstdint>
#include "../modelos/mistral5_nano.h"

namespace megakernel::mistral5 {

/**
 * Converte `__hip_bfloat16` para `float` sem dependência de sobrecargas ambíguas.
 *
 * @param x valor BF16
 * @return float valor em precisão simples
 * @llmdoc Reinterpretação direta de 16 bits no topo de IEEE-754 F32.
 */
__device__ __forceinline__ float bf16_para_f32(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}

/**
 * Converte `float` para `uint16_t` BF16 com arredondamento round-to-nearest-even.
 *
 * @param v valor F32
 * @return uint16_t valor BF16 empacotado
 * @llmdoc Preserva NaN canônico e evita truncamento tendencioso.
 */
__device__ __forceinline__ uint16_t f32_para_bf16(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

/**
 * Combina 3 streams residuais (`[M, 3, OCULTO]`) via `sigmoid(read_logit[3])` e aplica `RMSNorm` fundida em 1 passe.
 *
 * @param estado_res [M, 3, OCULTO] BF16 dos 3 streams residuais
 * @param read_logit [3] BF16 dos logits de leitura do sub-bloco
 * @param peso_norm [OCULTO] BF16 da RMSNorm (`attention_norm`, `shortcut_moe_pre_norm`, `ffn_norm` ou `norm`)
 * @param saida [M, OCULTO] BF16 normalizado pronto para a projeção linear seguinte
 * @param tokens quantidade M de tokens no lote/bloco
 * @param eps constante epsilon da RMSNorm (`1e-5`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (8 waves32). Cada thread processa `OCULTO / 256 = 12` elementos em
 *   registradores (`12 VGPRs` + 3 pesos escalares em SGPRs), 0 B/lane spill. Equação oficial Mistral Large 5:
 *   `mix = sum_s bf16(sigmoid(read_logit[s])) * stream[s]`.
 */
__global__ __launch_bounds__(256, 8)
void wide_residual_ler_rmsnorm_m16(
    const uint16_t* __restrict__ estado_res,
    const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ peso_norm,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    float eps
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    // Pesos de leitura oficiais ML5: sigmoid independente por trilha (não softmax)
    const float a0 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit[0])));
    const float a1 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit[1])));
    const float a2 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit[2])));

    constexpr int OC = dimensoes_mistral5::OCULTO;
    constexpr int PASSOS = OC / 256;
    const uint16_t* r0 = estado_res + uint64_t(tok) * uint64_t(3 * OC);
    const uint16_t* r1 = r0 + OC;
    const uint16_t* r2 = r1 + OC;

    float vals[PASSOS];
    float soma2 = 0.0f;
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float v = fmaf(a0, bf16_para_f32(r0[col]),
                        fmaf(a1, bf16_para_f32(r1[col]), a2 * bf16_para_f32(r2[col])));
        vals[p] = v;
        soma2 = fmaf(v, v, soma2);
    }

    // Redução intra-onda (wave32) + 8 ondas via 32 B de LDS
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) soma2 += __shfl_xor(soma2, off, 32);
    __shared__ float lds_soma[8];
    if (lane == 0u) lds_soma[onda] = soma2;
    __syncthreads();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds_soma[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds_soma[0] = rsqrtf(t / float(OC) + eps);
    }
    __syncthreads();
    const float inv_rms = lds_soma[0];

    uint16_t* dst = saida + uint64_t(tok) * uint64_t(OC);
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float w = bf16_para_f32(peso_norm[col]);
        dst[col] = f32_para_bf16(vals[p] * inv_rms * w);
    }
}

/**
 * Funde duas leituras `wide_residual_ler_rmsnorm_m16` simultâneas sobre o mesmo `estado_res` (`[M, 3, OCULTO]`),
 * lendo os 3 streams residuais uma única vez (usado nos 8 blocos `DSA_MOE` para `shortcut_moe` + `attention_norm`).
 *
 * @param estado_res [M, 3, OCULTO] BF16 dos 3 streams residuais
 * @param read_logit_a [3] BF16 logits de leitura A (ex.: `shortcut_moe_reader.read_logit`)
 * @param peso_norm_a [OCULTO] BF16 RMSNorm A (`shortcut_moe_pre_norm`)
 * @param saida_a [M, OCULTO] BF16 saída normalizada A
 * @param read_logit_b [3] BF16 logits de leitura B (ex.: `attention_connection.reader.read_logit`)
 * @param peso_norm_b [OCULTO] BF16 RMSNorm B (`attention_norm`)
 * @param saida_b [M, OCULTO] BF16 saída normalizada B
 * @param tokens quantidade M de tokens no lote/bloco
 * @param eps constante epsilon da RMSNorm (`1e-5`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill, bits 100% idênticos (`δ = 0`) a dois lançamentos.
 */
__global__ __launch_bounds__(256, 8)
void wide_residual_ler_duplo_rmsnorm_m16(
    const uint16_t* __restrict__ estado_res,
    const uint16_t* __restrict__ read_logit_a,
    const uint16_t* __restrict__ peso_norm_a,
    uint16_t* __restrict__ saida_a,
    const uint16_t* __restrict__ read_logit_b,
    const uint16_t* __restrict__ peso_norm_b,
    uint16_t* __restrict__ saida_b,
    uint32_t tokens,
    float eps
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const float a0 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_a[0])));
    const float a1 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_a[1])));
    const float a2 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_a[2])));
    const float b0 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_b[0])));
    const float b1 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_b[1])));
    const float b2 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_b[2])));

    constexpr int OC = dimensoes_mistral5::OCULTO;
    constexpr int PASSOS = OC / 256;
    const uint16_t* r0 = estado_res + uint64_t(tok) * uint64_t(3 * OC);
    const uint16_t* r1 = r0 + OC;
    const uint16_t* r2 = r1 + OC;

    float va[PASSOS];
    float vb[PASSOS];
    float s2a = 0.0f;
    float s2b = 0.0f;
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float x0 = bf16_para_f32(r0[col]);
        const float x1 = bf16_para_f32(r1[col]);
        const float x2 = bf16_para_f32(r2[col]);
        const float v1 = fmaf(a0, x0, fmaf(a1, x1, a2 * x2));
        const float v2 = fmaf(b0, x0, fmaf(b1, x1, b2 * x2));
        va[p] = v1;
        vb[p] = v2;
        s2a = fmaf(v1, v1, s2a);
        s2b = fmaf(v2, v2, s2b);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        s2a += __shfl_xor(s2a, off, 32);
        s2b += __shfl_xor(s2b, off, 32);
    }
    __shared__ float lds_a[8];
    __shared__ float lds_b[8];
    if (lane == 0u) {
        lds_a[onda] = s2a;
        lds_b[onda] = s2b;
    }
    __syncthreads();
    if (onda == 0u) {
        float ta = (lane < 8u) ? lds_a[lane] : 0.0f;
        float tb = (lane < 8u) ? lds_b[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            ta += __shfl_xor(ta, off, 32);
            tb += __shfl_xor(tb, off, 32);
        }
        if (lane == 0u) {
            lds_a[0] = rsqrtf(ta / float(OC) + eps);
            lds_b[0] = rsqrtf(tb / float(OC) + eps);
        }
    }
    __syncthreads();
    const float inv_a = lds_a[0];
    const float inv_b = lds_b[0];

    uint16_t* da = saida_a + uint64_t(tok) * uint64_t(OC);
    uint16_t* db = saida_b + uint64_t(tok) * uint64_t(OC);
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        da[col] = f32_para_bf16(va[p] * inv_a * bf16_para_f32(peso_norm_a[col]));
        db[col] = f32_para_bf16(vb[p] * inv_b * bf16_para_f32(peso_norm_b[col]));
    }
}

/**
 * Atualiza in-place os 3 streams residuais com a saída de um sub-bloco seguindo as equações oficiais ML5:
 * `write_s = 2 * sigmoid(write_logit[s])`, `retention_s = 1 - max_forget * sigmoid(-retention_logit[s])`,
 * `stream_s = retention_s * stream_s + write_s * delta`.
 *
 * @param estado_res [M, 3, OCULTO] BF16 atualizado in-place
 * @param delta_a [M, OCULTO] BF16 saída do sub-bloco A
 * @param write_a [3] BF16 logits de escrita de A
 * @param ret_a [3] BF16 logits de retenção de A
 * @param delta_b [M, OCULTO] BF16 saída opcional de um sub-bloco B sequencial (ou nullptr)
 * @param write_b [3] BF16 logits de escrita de B (ignorado se delta_b == nullptr)
 * @param ret_b [3] BF16 logits de retenção de B (ignorado se delta_b == nullptr)
 * @param tokens quantidade M de tokens
 * @param max_forget limite máximo de esquecimento (`0.1`)
 * @return void
 * @llmdoc Grid: `((OCULTO + 255) / 256, tokens)`, Block: `(256)`. Preserva paridade exata com
 *   `WideResidualConnection.write` do Mistral Large 5 (`0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 8)
void wide_residual_escrever_m16(
    uint16_t* __restrict__ estado_res,
    const uint16_t* __restrict__ delta_a,
    const uint16_t* __restrict__ write_a,
    const uint16_t* __restrict__ ret_a,
    const uint16_t* __restrict__ delta_b,
    const uint16_t* __restrict__ write_b,
    const uint16_t* __restrict__ ret_b,
    uint32_t tokens,
    float max_forget
) {
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    constexpr uint32_t OC = uint32_t(dimensoes_mistral5::OCULTO);
    if (col >= OC || tok >= tokens) return;

    const float da = bf16_para_f32(delta_a[uint64_t(tok) * OC + col]);
    const float db = delta_b ? bf16_para_f32(delta_b[uint64_t(tok) * OC + col]) : 0.0f;
    uint16_t* base = estado_res + uint64_t(tok) * uint64_t(3u * OC) + col;

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float v = bf16_para_f32(base[uint64_t(r) * OC]);
        const float sig_neg_ra = 1.0f / (1.0f + expf(bf16_para_f32(ret_a[r])));
        const float rho_a = 1.0f - max_forget * sig_neg_ra;
        const float wa = 2.0f / (1.0f + expf(-bf16_para_f32(write_a[r])));
        v = fmaf(rho_a, v, wa * da);
        if (delta_b) {
            const float sig_neg_rb = 1.0f / (1.0f + expf(bf16_para_f32(ret_b[r])));
            const float rho_b = 1.0f - max_forget * sig_neg_rb;
            const float wb = 2.0f / (1.0f + expf(-bf16_para_f32(write_b[r])));
            v = fmaf(rho_b, v, wb * db);
        }
        base[uint64_t(r) * OC] = f32_para_bf16(v);
    }
}

}  // namespace megakernel::mistral5
