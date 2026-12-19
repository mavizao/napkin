/**
 * Entrada multimodal do prefill do Ryzen 395: vetores de imagem e posições do M-RoPE, indexados pelo slot do prompt.
 *
 * Responsabilidades:
 * - descrever, em ponteiros de device, a origem do embedding de cada slot do prompt (uma linha de vetor de imagem ou
 *   o lookup da tabela pelo ID) e as posições T, H e W do RoPE multimodal de cada slot;
 * - dar o eixo do M-RoPE intercalado de cada frequência do RoPE, pelas seções do modelo (MROPE_SECAO_*);
 * - decidir no HOST se uma chamada do prefill (primeiro slot e linhas) usa o descritor, e conferir que ela cabe nele.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Sem HIP: os kernels recebem os ponteiros por valor (EntradaPrefill, ParamPreparar) e os laços HOST sem
 *   dispositivo montam o descritor. O slot é a posição do token no KV (o comprimento da linha no alvo; comprimento + 1
 *   no draft do MTP, cujo RoPE gira um slot à frente). As posições do RoPE vêm deslocadas por requisição de modo que o
 *   texto depois da última imagem fique com T = H = W = slot: o decode, que gira pela posição escalar do slot, continua
 *   sem mudança (host_win/multimodal_requisicao.h). Uma chamada inteira depois do prompt não usa o descritor (só
 *   texto, posição = slot); uma chamada que cruza o fim do prompt é recusada.
 */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/** @llmdoc Eixos do M-RoPE por slot, na ordem T, H e W do `get_rope_index` da referência. */
inline constexpr int EIXOS_MROPE = 3;

/**
 * Eixo do M-RoPE intercalado que gira a frequência i.
 * @param frequencia índice da frequência, de 0 a ROPE_DIM/2 − 1
 * @return int 0 (T), 1 (H) ou 2 (W)
 * @throws Não lança.
 * @llmdoc O `recomposition_frequencies` da referência (modeling_qwen4_exp.py:132-141): parte de T em todas e troca
 *   por H as frequências i ≡ 1 (mod 3) abaixo de 3·MROPE_SECAO_H e por W as i ≡ 2 (mod 3) abaixo de 3·MROPE_SECAO_W.
 *   As duas metades da dimensão girada usam a mesma frequência (dim & 31), como o `torch.cat((f, f))` dela.
 *   constexpr: o HIP-Clang a aceita no device.
 */
constexpr int eixo_mrope(int frequencia) {
    return (frequencia % 3 == 1 && frequencia < 3 * dimensoes_modelo::MROPE_SECAO_H) ? 1 :
           (frequencia % 3 == 2 && frequencia < 3 * dimensoes_modelo::MROPE_SECAO_W) ? 2 : 0;
}

/**
 * Descritor de device da entrada multimodal de uma requisição, indexado pelo slot do prompt.
 * @llmdoc Os três bancos são do dono HOST da vaga (host_win/multimodal_hip.h) e ficam imutáveis enquanto a requisição
 *   tem prefill ou draft-prefill a rodar. origemPorSlot[s] = linha de `vetores` do slot s, ou −1 para o lookup pelo
 *   ID; ropePorSlot[3s + e] = posição do eixo e (T, H, W) do slot s, já deslocada. As linhas de vetores e as posições
 *   foram conferidas no HOST ao publicar (todas as origens abaixo de linhasVetores).
 */
struct EntradaMultimodalPrefill {
    const int32_t* origemPorSlot = nullptr;  ///< I32 [slots]: linha do vetor de imagem, ou −1 = lookup pelo ID
    const int32_t* ropePorSlot = nullptr;    ///< I32 [slots][3]: posições T, H e W do M-RoPE de cada slot
    const uint16_t* vetores = nullptr;       ///< BF16 [linhasVetores][OCULTO], saída da torre (ou fonte de prova)
    uint32_t slots = 0;                      ///< tokens do prompt da requisição
    uint32_t linhasVetores = 0;              ///< linhas de vetores publicadas
};

/**
 * Decide se uma chamada do prefill usa o descritor multimodal e confere que ela cabe nele.
 * @param multimodal descritor da requisição aberta, ou nulo sem imagem
 * @param primeiroSlot slot do token da linha 0 da chamada
 * @param linhas linhas da chamada
 * @return bool verdadeiro quando a chamada fica toda dentro do prompt e usa o descritor; falso sem descritor ou com a
 *   chamada toda depois do prompt (texto gerado, posição = slot)
 * @throws std::runtime_error descritor incompleto ou desalinhado, chamada vazia, slot negativo ou chamada que cruza o
 *   fim do prompt
 * @llmdoc Só HOST, sem desreferenciar device. O decode e os passos depois do prompt nunca precisam do descritor: com o
 *   deslocamento por requisição, o texto depois da última imagem tem as três posições iguais ao slot.
 */
inline bool chamada_usa_multimodal(const EntradaMultimodalPrefill* multimodal, int64_t primeiroSlot, uint64_t linhas) {
    if (!multimodal) return false;
    const auto& m = *multimodal;
    if (!m.origemPorSlot || !m.ropePorSlot || !m.vetores || !m.slots || !m.linhasVetores ||
        (reinterpret_cast<uintptr_t>(m.origemPorSlot) & 3u) || (reinterpret_cast<uintptr_t>(m.ropePorSlot) & 3u) ||
        (reinterpret_cast<uintptr_t>(m.vetores) & 15u))
        throw std::runtime_error("descritor multimodal do prefill incompleto ou desalinhado");
    if (!linhas || primeiroSlot < 0)
        throw std::runtime_error("chamada multimodal do prefill vazia ou com slot negativo");
    if (uint64_t(primeiroSlot) >= m.slots) return false;
    if (uint64_t(primeiroSlot) + linhas > m.slots)
        throw std::runtime_error("chamada do prefill cruza o fim do prompt multimodal (slots " +
                                 std::to_string(primeiroSlot) + "+" + std::to_string(linhas) + " de " +
                                 std::to_string(m.slots) + ")");
    return true;
}

}  // namespace megakernel::prefill_grande
