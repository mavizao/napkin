/**
 * Kernels leves de captura dos 5 taps HC do DFlash2 durante o prefill grande (`hc_mean` no Flash-Next, `hc_mix` no Qwen4).
 *
 * Responsabilidades:
 * - fornecer `df2_f32_para_bf16_rne`, `dflash2_capturar_tap_hc_mean_bf16` e `dflash2_capturar_tap_mix_bf16` sem
 *   puxar os 19 kernels completos de `kernels_dflash2.h` para unidades de tradução de prefill ou verify.
 *
 * @package megakernel.native.gfx1151.dflash2
 * @llmdoc Todos os kernels aqui são `static __global__` para permitir inclusão segura em múltiplas TUs `.hip`
 *   sem colisão de símbolos na ligação final.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include "contratos_dflash2.h"
#include "../dimensoes_modelo.h"

namespace megakernel::dflash2 {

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
 * Captura um tap `hc_mean` (média dos 4 ramos HC FP32 → BF16 `[M, H]`) na fatia `tap_idx` de `taps_brutos [M, 5*H]`.
 *
 * @param res_hc resíduo pós-MoE FP32 `[M, 4, H]`
 * @param taps_brutos destino BF16 `[M, 5*H]`
 * @param tap_idx índice da fatia em `0..4`
 * @param M número de linhas (4 no verify T=4, 8 no verify T=8 ou sub-bloco de prefill)
 * @return void
 * @llmdoc Grid `(M)` × `256`. Usado na captura de cauda do prefill no Flash-Next nas camadas `{5, 15, 25, 35, 45}`.
 */
static __global__ void __launch_bounds__(256) dflash2_capturar_tap_hc_mean_bf16(const float* __restrict__ res_hc,
                                                                                uint16_t* __restrict__ taps_brutos,
                                                                                int tap_idx,
                                                                                int M) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const float* base = res_hc + size_t(m) * size_t(dimensoes_modelo::HC_RAMOS) * size_t(OCULTO_DF2);
    uint16_t* dst = taps_brutos + size_t(m) * size_t(DIM_CONTEXTO_DF2) + size_t(tap_idx) * size_t(OCULTO_DF2);
    for (int d = int(threadIdx.x); d < OCULTO_DF2; d += 256) {
        const float soma = base[d] + base[OCULTO_DF2 + d] + base[2 * OCULTO_DF2 + d] + base[3 * OCULTO_DF2 + d];
        dst[d] = df2_f32_para_bf16_rne(soma * 0.25f);
    }
}

/**
 * Captura um tap direto `hc_mix` BF16 `[M, passo]` para a fatia `tap_idx` de `taps_brutos [M, 5*H]`.
 *
 * @param hc_mix saída misturada de atenção BF16 `[M, passo]`
 * @param taps_brutos destino BF16 `[M, 5*H]`
 * @param tap_idx índice da fatia em `0..4`
 * @param M número de linhas
 * @param passo elementos entre linhas de `hc_mix`, múltiplo de 8
 * @return void
 * @llmdoc Grid `(M)` × `256`. Usado na captura de cauda do prefill no Qwen4 nas camadas `{20, 24, 28, 32, 36}`.
 */
static __global__ void __launch_bounds__(256) dflash2_capturar_tap_mix_bf16(const uint16_t* __restrict__ hc_mix,
                                                                            uint16_t* __restrict__ taps_brutos,
                                                                            int tap_idx,
                                                                            int M,
                                                                            int passo) {
    const int m = int(blockIdx.x);
    if (m >= M) return;
    constexpr int N_U4 = OCULTO_DF2 / 8;
    const uint4* src = reinterpret_cast<const uint4*>(hc_mix + size_t(m) * size_t(passo));
    uint4* dst = reinterpret_cast<uint4*>(taps_brutos + size_t(m) * size_t(DIM_CONTEXTO_DF2) +
                                          size_t(tap_idx) * size_t(OCULTO_DF2));
    for (int v = int(threadIdx.x); v < N_U4; v += 256) dst[v] = src[v];
}

}  // namespace megakernel::dflash2
