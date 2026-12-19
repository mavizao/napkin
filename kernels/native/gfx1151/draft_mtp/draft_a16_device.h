// Primitivas do prólogo do draft do MTP no regime a16 (PORTE-395 DRAFT-MTP): as contas do MTP.passo da F5
// (modelo/mtp.py sob a ReferenciaA16) que não são GEMV, para o kernel persistente e a prova isolada chamarem a mesma
// função de device.
//
// Responsabilidades:
// - norma Gemma de uma linha de N = 2560 (pre_fc_norm_embedding sobre a linha do embedding) ou N = 10240
//   (pre_fc_norm_hidden sobre o resíduo HC [4][2560] achatado do alvo ou do draft anterior) com entrada F32, conta em
//   FP32 e saída BF16 RNE: o valor FP32 de operacoes.norm(gemma=True) arredondado como o arredondar_bf16 que a
//   ReferenciaA16.linear aplica na entrada do fc_embedding e do fc_hidden;
// - soma do prólogo X0[r][k][d] = fc_hidden[r][k][d] + fc_embedding[r][d] em FP32, sem arredondamento: o
//   `hc + emb[:, None]` que entra na camada 48 (a ReferenciaA16 não arredonda essa soma).
//
// Contrato numérico: toda soma e todo produto em FP32 RN sem FMA. O `__fadd_rn`/`__fmul_rn` do SDK vira o `+`/`*`
// comum (sem OCML_BASIC_ROUNDED_OPERATIONS), que o clang contrai em v_fma/v_fmac; por isso as contas passam por
// `somar`/`multiplicar` com `#pragma clang fp contract(off)` (a instrução fica sem o flag `contract`, como o
// mul_f32_isolado/somar_f32_isolado do core) e os corpos levam o mesmo pragma. Divisão por `/` e raiz por `sqrtf`, as
// duas corretamente arredondadas pelo padrão do HIP (-fhip-fp32-correctly-rounded-divide-sqrt: v_div_scale/fmas/fixup
// e v_sqrt com a correção de ±1 ulp, a mesma raiz da norma PLE a16 do operacoes_ple.h); o `__fsqrt_rn` do SDK vira
// o __ocml_native_sqrt_f32 (v_sqrt sozinho, ~1 ulp) e não é usado. Ordem da norma: a thread j (blockDim 128) soma, em sequência a partir de 0,
// os quadrados dos elementos 4·(j + 128·i) + e (i = 0..N/512 − 1, e = 0..3); árvore s += shfl_down(s, d) com
// d = 16, 8, 4, 2, 1 em cada wave de 32; total = (s0 + s1) + (s2 + s3) das 4 waves; média = total / N; inversa =
// 1 / √(média + eps); y = RNE_BF16((x · inversa) · (1 + w)), com NaN canônico 0x7fc0 (o .to(torch.bfloat16)).
//
// @package megakernel.native.gfx1151.draft_mtp
// @llmdoc Device só, sem __shared__ e sem dependência do core (namespace ::draft_a16): a LDS dos 4 parciais vem por
//   argumento (a FOLHA no core, um __shared__ do kernel na prova). Incluído no topo do persistente.hip, fora de
//   namespace, como as primitivas da F3; os corpos do core estão em saida_composta.h (CORPOS 66 e 69) e o FC
//   (CORPO 68) em saida_w8a16.h. Contrato em docs/PORTE-GFX1151-STUBS.md §9.draft.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "../dimensoes_modelo.h"

namespace draft_a16 {

constexpr uint32_t OCULTO = dimensoes_modelo::OCULTO;            ///< hidden
constexpr uint32_t RAMOS = dimensoes_modelo::HC_RAMOS;                ///< ramos do HC
constexpr uint32_t LARGURA_HIDDEN = RAMOS * OCULTO;  ///< pre_fc_norm_hidden: o resíduo HC inteiro de uma linha
constexpr uint32_t EPS_BITS = 0x358637bdu;   ///< 1e-6f, o eps da F5 (Configuracao.eps)
constexpr uint32_t THREADS = 128;            ///< blockDim do core

/**
 * RNE para BF16 com NaN canônico (o .to(torch.bfloat16) da F5).
 *
 * @param x valor FP32
 * @return uint16_t bits BF16
 * @llmdoc Igual ao gdn_rne do core (0x7fc0 no NaN).
 */
__device__ __forceinline__ uint16_t rne_bf16(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/**
 * Soma FP32 RN sem contração.
 *
 * @param a parcela
 * @param b parcela
 * @return float a + b (IEEE RN)
 * @llmdoc O pragma tira o flag `contract` da instrução: um produto vizinho não vira FMA com esta soma.
 */
__device__ __forceinline__ float somar(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}

/**
 * Produto FP32 RN sem contração.
 *
 * @param a fator
 * @param b fator
 * @return float a · b (IEEE RN)
 * @llmdoc Idem somar: o produto fica materializado e arredondado.
 */
__device__ __forceinline__ float multiplicar(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}

/**
 * Peso Gemma de 4 elementos vizinhos (BF16 ou F32), devolvido em FP32.
 *
 * @param w base do peso [N]
 * @param w_f32 o peso é F32 (senão BF16)
 * @param g grupo de 4 elementos (elementos 4g .. 4g + 3)
 * @return float4 o peso em FP32 (BF16 → FP32 exato)
 * @llmdoc Uma carga de 16 B (F32) ou 8 B (BF16) por grupo.
 */
__device__ __forceinline__ float4 peso_grupo(const void* w, bool w_f32, uint32_t g) {
    if (w_f32) return reinterpret_cast<const float4*>(w)[g];
    const uint2 p = reinterpret_cast<const uint2*>(w)[g];
    return make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u), __uint_as_float(p.y << 16),
                       __uint_as_float(p.y & 0xffff0000u));
}

/**
 * Norma Gemma do prólogo do draft numa linha de N elementos F32, saída BF16 RNE (ver o contrato no topo).
 *
 * @tparam N 2560 (pre_fc_norm_embedding) ou 10240 (pre_fc_norm_hidden)
 * @param x linha de entrada F32 [N], alinhada a 16 B
 * @param w peso Gemma [N] (BF16 alinhado a 8 B ou F32 alinhado a 16 B), aplicado como 1 + w
 * @param w_f32 o peso é F32
 * @param y linha de saída BF16 [N], alinhada a 8 B
 * @param parciais LDS de 4 floats (um por wave)
 * @return void
 * @llmdoc blockDim 128 (4 waves de 32). A linha é lida duas vezes (soma dos quadrados e saída), sem guardar os N/128
 *   valores por thread em VGPR; a segunda leitura sai do L2. Barreira antes e depois dos parciais: a LDS fica livre
 *   para quem vier depois na CTA.
 */
template <uint32_t N>
__device__ __forceinline__ void norma_linha(const float* __restrict__ x, const void* __restrict__ w, bool w_f32,
                                            uint16_t* __restrict__ y, float* parciais) {
#pragma clang fp contract(off)
    static_assert(N == OCULTO || N == LARGURA_HIDDEN, "norma do draft: 2560 ou 10240");
    constexpr uint32_t POR = N / (4 * THREADS);
    const uint32_t j = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float soma = 0.0f;
#pragma unroll 5
    for (uint32_t i = 0; i < POR; ++i) {
        const float4 v = x4[j + THREADS * i];
        soma = somar(soma, multiplicar(v.x, v.x));
        soma = somar(soma, multiplicar(v.y, v.y));
        soma = somar(soma, multiplicar(v.z, v.z));
        soma = somar(soma, multiplicar(v.w, v.w));
    }
    for (uint32_t d = 16; d; d /= 2) soma = somar(soma, __shfl_down(soma, d, 32));
    if (j % 32 == 0) parciais[j / 32] = soma;
    __syncthreads();
    const float total = somar(somar(parciais[0], parciais[1]), somar(parciais[2], parciais[3]));
    __syncthreads();
    const float media = total / float(N);
    const float inversa = 1.0f / sqrtf(somar(media, __uint_as_float(EPS_BITS)));
    uint2* y4 = reinterpret_cast<uint2*>(y);
#pragma unroll 5
    for (uint32_t i = 0; i < POR; ++i) {
        const uint32_t g = j + THREADS * i;
        const float4 v = x4[g];
        const float4 p = peso_grupo(w, w_f32, g);
        const auto um = [inversa](float xi, float wi) {
            return uint32_t(rne_bf16(multiplicar(multiplicar(xi, inversa), somar(1.0f, wi))));
        };
        y4[g] = make_uint2(um(v.x, p.x) | (um(v.y, p.y) << 16), um(v.z, p.z) | (um(v.w, p.w) << 16));
    }
}

/**
 * Soma do prólogo do draft numa linha: X0[k][d] = fc_hidden[k][d] + fc_embedding[d] em FP32, k = 0..3.
 *
 * @param hc fc_hidden F32 [4][2560] da linha, alinhado a 16 B
 * @param emb fc_embedding F32 [2560] da linha, alinhado a 16 B
 * @param x0 saída F32 [4][2560], alinhada a 16 B
 * @return void
 * @llmdoc Uma soma FP32 RN por elemento, sem arredondamento para BF16 (o hc + emb[:, None] do MTP.passo); 20 grupos
 *   de 4 por thread com blockDim 128.
 */
__device__ __forceinline__ void somar_linha(const float* __restrict__ hc, const float* __restrict__ emb,
                                            float* __restrict__ x0) {
#pragma clang fp contract(off)
    const float4* h4 = reinterpret_cast<const float4*>(hc);
    const float4* e4 = reinterpret_cast<const float4*>(emb);
    float4* y4 = reinterpret_cast<float4*>(x0);
    for (uint32_t g = threadIdx.x; g < LARGURA_HIDDEN / 4; g += THREADS) {
        const float4 h = h4[g], e = e4[g % (OCULTO / 4)];
        y4[g] = make_float4(somar(h.x, e.x), somar(h.y, e.y), somar(h.z, e.z), somar(h.w, e.w));
    }
}

}  // namespace draft_a16
