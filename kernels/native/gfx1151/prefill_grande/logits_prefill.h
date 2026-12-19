/**
 * Logits diagnósticos reais da última posição do prefill.
 *
 * Responsabilidades:
 * - reutilizar as primitivas INT8 e a redução da cabeça completa existente;
 * - materializar somente F32[248320] da última linha para o contrato A16;
 * - manter a coleta opcional, sem cálculo de modelo ou redução no HOST.
 *
 * @package megakernel.prefill_grande
 * @llmdoc A ordem da soma e o produto por escala são os de cabeca_int8_topk<1,1>.
 *   O kernel não participa do argmax e não altera ativação, pesos ou estado. Só
 *   é enfileirado quando o chamador fornece explicitamente o banco diagnóstico.
 */
#pragma once
#include "../f3_saida/cabeca_w8a16.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/**
 * Materializa os valores que a cabeça completa compara antes do top1.
 * @param peso INT8[248320,2560] canônico
 * @param escala escala F32 por linha do vocabulário
 * @param ultima ativação BF16[2560] da última posição válida
 * @param logits destino F32[248320], exclusivo do diagnóstico
 * @return void
 * @throws Não lança no device; lançamento e conclusão são conferidos pelo executor.
 * @llmdoc Usa unidade_int8 e reduzir_borboleta existentes, uma escrita por logit,
 *   sem triagem, poda, quantização adicional ou árvore de redução alternativa.
 */
__global__ void __launch_bounds__(f3s::CAB_BLOCO) materializar_logits_prefill(
    const uint8_t* __restrict__ peso, const float* __restrict__ escala,
    const uint16_t* __restrict__ ultima, float* __restrict__ logits) {
    __shared__ uint32_t ativacao[f3s::CAB_K / 2];
    f3s::carregar_ativacao<1, f3s::CAB_K, 16>(ultima, ativacao, nullptr, nullptr, nullptr);
    const int via = threadIdx.x & 31;
    const int onda = blockIdx.x * f3s::CAB_ONDAS_BLOCO + (threadIdx.x >> 5);
    const int ondas = gridDim.x * f3s::CAB_ONDAS_BLOCO;
    constexpr int VALORES = f3s::CAB_RU;
    const int linhaLocal = f3s::indice_borboleta<VALORES>(via);
    for (int ladrilho = onda; ladrilho < dimensoes_modelo::VOCABULARIO / f3s::CAB_TILE; ladrilho += ondas) {
#pragma unroll 1
        for (int unidade = 0; unidade < f3s::CAB_TILE / f3s::CAB_RU; ++unidade) {
            const int inicio = ladrilho * f3s::CAB_TILE + unidade * f3s::CAB_RU;
            float soma[VALORES];
            f3s::unidade_int8<f3s::CAB_K, f3s::CAB_RU, 1>(peso + uint64_t(inicio) * f3s::CAB_K,
                                                          ativacao, via, soma);
            f3s::reduzir_borboleta<VALORES>(soma, via);
            if ((via & ((32 / VALORES) - 1)) == 0) {
                const int linha = inicio + linhaLocal;
                logits[linha] = soma[0] * escala[linha];
            }
        }
    }
}

}  // namespace megakernel::prefill_grande
