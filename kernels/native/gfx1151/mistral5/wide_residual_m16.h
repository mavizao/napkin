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
#include "auxiliares_m5.h"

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
    // As duas formas são calculadas e uma é escolhida: um desvio por valor custaria mais que a conta.
    const uint32_t u = __float_as_uint(v);
    const uint32_t alto = u >> 16;
    const uint32_t perto = (u + 0x7FFFu + (alto & 1u)) >> 16;
    return uint16_t(__builtin_isnan(v) ? (alto | 0x0040u) : perto);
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

    // Tudo o que o kernel lê é pedido antes da primeira conta.
    uint32_t cru[PASSOS][4];
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        cru[p][0] = palavra_bf16_m5(r0, col);
        cru[p][1] = palavra_bf16_m5(r1, col);
        cru[p][2] = palavra_bf16_m5(r2, col);
        cru[p][3] = palavra_bf16_m5(peso_norm, col);
    }
    float vals[PASSOS];
    float soma2 = 0.0f;
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float v = fmaf(a0, metade_bf16_m5(cru[p][0], r0, col),
                        fmaf(a1, metade_bf16_m5(cru[p][1], r1, col), a2 * metade_bf16_m5(cru[p][2], r2, col)));
        vals[p] = v;
        soma2 = fmaf(v, v, soma2);
    }

    // Redução intra-onda (wave32) + 8 ondas via 32 B de LDS
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) soma2 += __shfl_xor(soma2, off, 32);
    __shared__ float lds_soma[8];
    if (lane == 0u) lds_soma[onda] = soma2;
    barreira_lds_m5();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds_soma[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds_soma[0] = rsqrtf(t / float(OC) + eps);
    }
    barreira_lds_m5();
    const float inv_rms = lds_soma[0];

    uint16_t* dst = saida + uint64_t(tok) * uint64_t(OC);
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float w = metade_bf16_m5(cru[p][3], peso_norm, col);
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

    uint32_t cru[PASSOS][5];
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        cru[p][0] = palavra_bf16_m5(r0, col);
        cru[p][1] = palavra_bf16_m5(r1, col);
        cru[p][2] = palavra_bf16_m5(r2, col);
        cru[p][3] = palavra_bf16_m5(peso_norm_a, col);
        cru[p][4] = palavra_bf16_m5(peso_norm_b, col);
    }
    float va[PASSOS];
    float vb[PASSOS];
    float s2a = 0.0f;
    float s2b = 0.0f;
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        const float x0 = metade_bf16_m5(cru[p][0], r0, col);
        const float x1 = metade_bf16_m5(cru[p][1], r1, col);
        const float x2 = metade_bf16_m5(cru[p][2], r2, col);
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
    barreira_lds_m5();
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
    barreira_lds_m5();
    const float inv_a = lds_a[0];
    const float inv_b = lds_b[0];

    uint16_t* da = saida_a + uint64_t(tok) * uint64_t(OC);
    uint16_t* db = saida_b + uint64_t(tok) * uint64_t(OC);
    #pragma unroll
    for (int p = 0; p < PASSOS; ++p) {
        const uint32_t col = tid + uint32_t(p * 256);
        da[col] = f32_para_bf16(va[p] * inv_a * metade_bf16_m5(cru[p][3], peso_norm_a, col));
        db[col] = f32_para_bf16(vb[p] * inv_b * metade_bf16_m5(cru[p][4], peso_norm_b, col));
    }
}

/**
 * Escreve a saída de um sub-bloco nos 3 streams residuais e já faz a leitura com `RMSNorm` do sub-bloco seguinte:
 * `write_s = 2 * sigmoid(write_logit[s])`, `retention_s = 1 - max_forget * sigmoid(-retention_logit[s])`,
 * `stream_s = retention_s * stream_s + write_s * delta`, `mix = sum_s sigmoid(read_logit[s]) * stream_s`.
 *
 * @tparam DUPLO true = duas leituras (`A` e `B`) com pesos próprios; false = só a leitura `A`
 * @param estado_res [M, 3, OCULTO] BF16 atualizado in-place
 * @param delta [M, OCULTO] BF16 saída do sub-bloco
 * @param write_logit [3] BF16 logits de escrita
 * @param retention_logit [3] BF16 logits de retenção
 * @param read_logit_a [3] BF16 logits de leitura A
 * @param peso_norm_a [OCULTO] BF16 RMSNorm A
 * @param saida_a [M, passo_saida] BF16 saída normalizada A
 * @param read_logit_b [3] BF16 logits de leitura B (ignorado sem `DUPLO`)
 * @param peso_norm_b [OCULTO] BF16 RMSNorm B (ignorado sem `DUPLO`)
 * @param saida_b [M, passo_saida] BF16 saída normalizada B (ignorado sem `DUPLO`)
 * @param passo_saida BF16 entre linhas de `saida_a` e `saida_b`
 * @param tokens quantidade M de tokens
 * @param max_forget limite máximo de esquecimento (`0.1`)
 * @param eps constante epsilon da RMSNorm (`1e-5`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill. A leitura usa o stream já arredondado para BF16, como se
 *   relesse a memória. Cada thread cuida de três grupos de 4 colunas vizinhas, em leituras e gravações de 8 B.
 */
template <bool DUPLO>
__global__ __launch_bounds__(256, 4)
void wide_residual_escrever_ler_m5(
    uint16_t* __restrict__ estado_res,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    const uint16_t* __restrict__ read_logit_a,
    const uint16_t* __restrict__ peso_norm_a,
    uint16_t* __restrict__ saida_a,
    const uint16_t* __restrict__ read_logit_b,
    const uint16_t* __restrict__ peso_norm_b,
    uint16_t* __restrict__ saida_b,
    uint32_t passo_saida,
    uint32_t tokens,
    float max_forget,
    float eps
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    constexpr uint32_t OC = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t GRUPOS = OC / 1024u;
    static_assert(GRUPOS * 1024u == OC, "each thread must own whole groups of 4 columns");

    uint2* const res = reinterpret_cast<uint2*>(estado_res + uint64_t(tok) * uint64_t(3u * OC)) + tid;
    const uint2* const dl = reinterpret_cast<const uint2*>(delta + uint64_t(tok) * uint64_t(OC)) + tid;
    uint2 x[GRUPOS][3], d[GRUPOS], na[GRUPOS], nb[GRUPOS];
    #pragma unroll
    for (uint32_t p = 0u; p < GRUPOS; ++p) {
        #pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) x[p][s] = res[s * (OC / 4u) + p * 256u];
        d[p] = dl[p * 256u];
        na[p] = reinterpret_cast<const uint2*>(peso_norm_a)[p * 256u + tid];
        if constexpr (DUPLO) nb[p] = reinterpret_cast<const uint2*>(peso_norm_b)[p * 256u + tid];
    }

    float rho[3], wr[3], la[3], lb[3];
    #pragma unroll
    for (uint32_t s = 0u; s < 3u; ++s) {
        rho[s] = 1.0f - max_forget * (1.0f / (1.0f + expf(bf16_para_f32(retention_logit[s]))));
        wr[s] = 2.0f / (1.0f + expf(-bf16_para_f32(write_logit[s])));
        la[s] = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_a[s])));
        if constexpr (DUPLO) lb[s] = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit_b[s])));
    }

    // Coluna `e` (0..3) de um grupo de 4 BF16.
    auto coluna = [](uint2 g, uint32_t e) __attribute__((always_inline)) {
        const uint32_t w = (e & 2u) ? g.y : g.x;
        return __uint_as_float((e & 1u) ? (w & 0xFFFF0000u) : (w << 16));
    };
    float va[GRUPOS][4], vb[GRUPOS][4];
    float s2a = 0.0f;
    float s2b = 0.0f;
    #pragma unroll
    for (uint32_t p = 0u; p < GRUPOS; ++p) {
        uint32_t novo[3][4];
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const float dd = coluna(d[p], e);
            float v[3];
            #pragma unroll
            for (uint32_t s = 0u; s < 3u; ++s) {
                novo[s][e] = f32_para_bf16(fmaf(rho[s], coluna(x[p][s], e), wr[s] * dd));
                v[s] = __uint_as_float(novo[s][e] << 16);
            }
            va[p][e] = fmaf(la[0], v[0], fmaf(la[1], v[1], la[2] * v[2]));
            s2a = fmaf(va[p][e], va[p][e], s2a);
            if constexpr (DUPLO) {
                vb[p][e] = fmaf(lb[0], v[0], fmaf(lb[1], v[1], lb[2] * v[2]));
                s2b = fmaf(vb[p][e], vb[p][e], s2b);
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) {
            res[s * (OC / 4u) + p * 256u] = make_uint2(novo[s][0] | (novo[s][1] << 16), novo[s][2] | (novo[s][3] << 16));
        }
    }

    __shared__ float lds_a[8];
    __shared__ float lds_b[8];
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        s2a += __shfl_xor(s2a, off, 32);
        if constexpr (DUPLO) s2b += __shfl_xor(s2b, off, 32);
    }
    if (lane == 0u) {
        lds_a[onda] = s2a;
        if constexpr (DUPLO) lds_b[onda] = s2b;
    }
    barreira_lds_m5();
    // Cada onda soma sozinha as 8 parcelas, na mesma ordem: não precisa de segunda barreira.
    float ta = lds_a[lane & 7u];
    float tb = DUPLO ? lds_b[lane & 7u] : 0.0f;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        ta += __shfl_xor(ta, off, 32);
        if constexpr (DUPLO) tb += __shfl_xor(tb, off, 32);
    }
    const float inv_a = rsqrtf(ta / float(OC) + eps);
    const float inv_b = DUPLO ? rsqrtf(tb / float(OC) + eps) : 0.0f;

    auto gravar = [&](uint16_t* saida, const float (&v)[4], uint2 norma, float inv, uint32_t p)
        __attribute__((always_inline)) {
        uint32_t o[4];
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) o[e] = f32_para_bf16(v[e] * inv * coluna(norma, e));
        reinterpret_cast<uint2*>(saida + uint64_t(tok) * uint64_t(passo_saida))[p * 256u + tid] =
            make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
    };
    #pragma unroll
    for (uint32_t p = 0u; p < GRUPOS; ++p) {
        gravar(saida_a, va[p], na[p], inv_a, p);
        if constexpr (DUPLO) gravar(saida_b, vb[p], nb[p], inv_b, p);
    }
}

}  // namespace megakernel::mistral5
