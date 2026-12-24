/**
 * Cópia das linhas da lm_head INT8 do alvo para a cauda da cabeça podada do draft.
 *
 * Responsabilidades:
 * - copiar pesos e escalas das linhas pedidas, sem requantizar.
 *
 * @package megakernel.native.gfx1151.draft_mtp
 * @llmdoc Só a DLL inclui este arquivo (pelo mk395_host.cpp). A base da cabeça podada não passa por aqui: ela é
 *   quantizada em MXFP4 direto da lm_head (quantizar_cabeca_draft_mxfp4_n16, lote_real_m16/draft_mxfp4_m16.h).
 */
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>
#include "../dimensoes_modelo.h"

namespace megakernel::draft_podado {
static_assert(dimensoes_modelo::OCULTO % 16 == 0, "OCULTO must be a multiple of 16 bytes for uint4 copy");
constexpr uint32_t GRUPOS16_POR_LINHA = dimensoes_modelo::OCULTO / 16;

/**
 * Compacta uma faixa de `num_linhas` linhas de pesos INT8 (vetorizado em uint4 = 16 B) e escalas F32.
 *
 * @param pesos_completos INT8[V, OCULTO] readonly (alinhado a 16 B)
 * @param escalas_completas F32[V] readonly
 * @param ids_faixa mapa I32[num_linhas] com os IDs originais da faixa
 * @param num_linhas quantidade de linhas a copiar (as 4.224 da cauda)
 * @param pesos_destino_faixa destino INT8[num_linhas, OCULTO] (alinhado a 16 B)
 * @param escalas_destino_faixa destino F32[num_linhas]
 * @return void
 * @llmdoc Cópia em transações uint4 de 16 B; os bits de peso e escala são os da lm_head do alvo.
 */
__global__ void preparar_pesos_faixa(const uint4* __restrict__ pesos_completos,
                                     const float* __restrict__ escalas_completas,
                                     const int32_t* __restrict__ ids_faixa,
                                     uint32_t num_linhas,
                                     uint4* __restrict__ pesos_destino_faixa,
                                     float* __restrict__ escalas_destino_faixa) {
    const uint64_t passo = uint64_t(blockDim.x) * gridDim.x;
    const uint64_t total_g = uint64_t(num_linhas) * GRUPOS16_POR_LINHA;
    for (uint64_t g = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < total_g; g += passo) {
        const uint32_t linha = uint32_t(g / GRUPOS16_POR_LINHA);
        const uint32_t col = uint32_t(g - uint64_t(linha) * GRUPOS16_POR_LINHA);
        const uint32_t id = uint32_t(ids_faixa[linha]);
        pesos_destino_faixa[g] = pesos_completos[uint64_t(id) * GRUPOS16_POR_LINHA + col];
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < num_linhas; i += passo) {
        escalas_destino_faixa[i] = escalas_completas[uint32_t(ids_faixa[i])];
    }
}

}  // namespace megakernel::draft_podado
