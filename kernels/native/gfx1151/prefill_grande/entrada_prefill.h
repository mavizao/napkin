/**
 * Entrada vetorizada do prefill grande em blocos do Ryzen 395.
 *
 * Responsabilidades:
 * - conferir tokens e posições no host antes de qualquer mutação de estado;
 * - expandir embedding INT8 por canal aos quatro ramos HC em FP32;
 * - nas linhas marcadas como imagem (origem por slot da entrada multimodal), expandir o vetor BF16 da torre no lugar
 *   do lookup, replicado nos quatro ramos HC como o lookup;
 * - publicar os comprimentos absolutos usados pelas recorrências causais;
 * - manter numa função só o contrato HOST da entrada, comum à expansão isolada e à fundida com a norma HC.
 *
 * @package megakernel.prefill_grande
 * @llmdoc O produto INT8 por escala usa arredondamento RN e depois BF16 RNE,
 *   como executar_embedding_int8 do core. Não há redução nem mudança de ordem
 *   aritmética. O kernel não altera pesos ou estado persistente de sequência.
 *   A linha de imagem recebe bf16_para_f32 do vetor, a mesma conversão que o lookup aplica ao BF16 dele: um vetor
 *   igual ao BF16 RNE do produto INT8 × escala de um ID dá os mesmos bits que o lookup desse ID. Sem origem por slot
 *   (texto puro) o caminho é o de antes.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "contrato_prefill.h"
#include "multimodal_prefill.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/**
 * Entrada de um bloco do prefill (ou do draft-prefill de bloco do MTP).
 * @llmdoc Ponteiros estáveis durante a execução; tokens foram conferidos e publicados pelo host. Os três últimos campos
 *   são a entrada multimodal: sem origemPorSlot (o padrão) toda linha é lookup pelo ID; com ela, a linha l lê
 *   origemPorSlot[slotPrimeiraLinha + l] e, se não negativa, expande essa linha de `vetores` no lugar do lookup. O
 *   slot é o do token da linha: a posição no alvo, o comprimento + 1 no draft do MTP. Os IDs continuam no buffer de
 *   tokens (o Engram e o PLE os leem, inclusive os placeholders de imagem, como a referência).
 */
struct EntradaPrefill {
    const int64_t* tokens;
    const int8_t* peso;
    const float* escala;
    float* residuo;
    int32_t* comprimentos;
    uint32_t quantidade;
    int32_t posicao;
    const int32_t* origemPorSlot = nullptr;  ///< EntradaMultimodalPrefill::origemPorSlot; nulo = só lookup
    const uint16_t* vetores = nullptr;       ///< EntradaMultimodalPrefill::vetores, BF16 [linhasVetores][OCULTO]
    int32_t slotPrimeiraLinha = 0;           ///< slot do token da linha 0 (posição no alvo, comprimento + 1 no draft)
    uint32_t linhasVetores = 0;              ///< linhas de `vetores` (só para as conferências HOST de spans)
};

/**
 * Liga a entrada multimodal a uma entrada de bloco, se a chamada estiver dentro do prompt multimodal.
 * @param entrada entrada do bloco, já com tokens, tabela e posição
 * @param multimodal descritor da requisição, ou nulo
 * @param slotPrimeiraLinha slot do token da linha 0
 * @return EntradaPrefill a mesma entrada, com origem e vetores quando a chamada usa o descritor
 * @throws std::runtime_error os de chamada_usa_multimodal
 * @llmdoc Só HOST. Fora do prompt (ou sem descritor) devolve a entrada como veio: o lookup de sempre.
 */
inline EntradaPrefill com_multimodal(EntradaPrefill entrada, const EntradaMultimodalPrefill* multimodal,
                                     int32_t slotPrimeiraLinha) {
    if (!chamada_usa_multimodal(multimodal, slotPrimeiraLinha, entrada.quantidade)) return entrada;
    entrada.origemPorSlot = multimodal->origemPorSlot;
    entrada.vetores = multimodal->vetores;
    entrada.slotPrimeiraLinha = slotPrimeiraLinha;
    entrada.linhasVetores = multimodal->linhasVetores;
    return entrada;
}

/**
 * Confere uma entrada completa antes de reservar ou zerar estado de sequência.
 * @param tokens todos os tokens do bloco
 * @param posicao primeira posição absoluta
 * @param capacidadeTokens contexto físico já reservado
 * @return void
 * @throws std::runtime_error tamanho, vocabulário ou contexto inválido
 * @llmdoc Vocabulário do checkpoint do porte: 248320. Não converte nem trunca IDs.
 */
inline void conferir_tokens(const std::vector<int64_t>& tokens, int64_t posicao, uint64_t capacidadeTokens) {
    conferir_quantidade_prefill(tokens.size());
    if (posicao < 0 || uint64_t(posicao) > capacidadeTokens ||
        tokens.size() > capacidadeTokens - uint64_t(posicao) ||
        capacidadeTokens > uint64_t(INT32_MAX))
        throw std::runtime_error("entrada prefill além do contexto físico reservado");
    for (int64_t token : tokens)
        if (token < 0 || token >= dimensoes_modelo::VOCABULARIO)
            throw std::runtime_error("token prefill fora do vocabulário");
}

/**
 * Expande uma linha de embedding INT8 em quatro ramos HC.
 * @param entrada ponteiros e primeira posição
 * @return void
 * @throws Não lança no device; a fronteira HIP verifica a conclusão.
 * @llmdoc Grade M, 128 threads. Cada thread lê quatro INT8 e grava quatro FP32
 *   por ramo. O RNE BF16 vem da primitiva existente da F3; o valor expandido é
 *   idêntico em cada ramo. A thread zero publica uma posição por linha.
 *   Linha de imagem (origem por slot não negativa): cada thread lê quatro BF16 do vetor e grava a conversão exata
 *   para FP32 nos quatro ramos; o ID da linha não é lido. A escolha é uniforme no CTA (uma linha por CTA).
 */
__global__ void __launch_bounds__(128) expandir_embedding(EntradaPrefill entrada) {
    const uint32_t linha = blockIdx.x;
    const int32_t origem = entrada.origemPorSlot ?
        entrada.origemPorSlot[entrada.slotPrimeiraLinha + int32_t(linha)] : -1;
    float4* residuo = reinterpret_cast<float4*>(entrada.residuo + uint64_t(linha) * dimensoes_modelo::HC_LARGURA);
    if (origem >= 0) {
        const ushort4* vetor = reinterpret_cast<const ushort4*>(entrada.vetores + uint64_t(origem) * dimensoes_modelo::OCULTO);
        for (uint32_t grupo = threadIdx.x; grupo < (dimensoes_modelo::OCULTO / 4); grupo += blockDim.x) {
            const ushort4 b = vetor[grupo];
            const float4 valor = make_float4(f3_qsahc::bf16_para_f32(b.x), f3_qsahc::bf16_para_f32(b.y),
                                             f3_qsahc::bf16_para_f32(b.z), f3_qsahc::bf16_para_f32(b.w));
            for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo)
                residuo[ramo * (dimensoes_modelo::OCULTO / 4) + grupo] = valor;
        }
    } else {
        const uint64_t token = uint64_t(entrada.tokens[linha]);
        const char4* peso = reinterpret_cast<const char4*>(entrada.peso + token * dimensoes_modelo::OCULTO);
        const float escala = entrada.escala[token];
        for (uint32_t grupo = threadIdx.x; grupo < (dimensoes_modelo::OCULTO / 4); grupo += blockDim.x) {
            const char4 q = peso[grupo];
            const float4 valor = make_float4(
                f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q.x), escala))),
                f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q.y), escala))),
                f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q.z), escala))),
                f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q.w), escala))));
            for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo)
                residuo[ramo * (dimensoes_modelo::OCULTO / 4) + grupo] = valor;
        }
    }
    if (threadIdx.x == 0) entrada.comprimentos[linha] = entrada.posicao + int32_t(linha);
}

/**
 * Materializa em BF16 as linhas da tabela de embedding de uma lista de IDs, com a expressão exata do lookup.
 * @param ids IDs I64 [linhas], já conferidos contra o vocabulário
 * @param peso tabela INT8 [VOCABULARIO][OCULTO]
 * @param escala escalas F32 [VOCABULARIO]
 * @param saida BF16 [linhas][OCULTO]
 * @return void
 * @throws Não lança no device; o HOST confere forma e lançamento.
 * @llmdoc Grade (linhas), 128 threads. saida = f32_para_bf16(__fmul_rn(float(q), escala)), o mesmo BF16 que o lookup de
 *   expandir_embedding converte para FP32: a fonte de prova `ids` da entrada multimodal (equivalência entre o caminho
 *   por vetor e o caminho por ID) usa estes vetores.
 */
__global__ void __launch_bounds__(128) materializar_vetores_de_ids(const int64_t* ids, const int8_t* peso,
                                                                  const float* escala, uint16_t* saida) {
    const uint32_t linha = blockIdx.x;
    const uint64_t token = uint64_t(ids[linha]);
    const int8_t* origem = peso + token * dimensoes_modelo::OCULTO;
    const float s = escala[token];
    uint16_t* destino = saida + uint64_t(linha) * dimensoes_modelo::OCULTO;
    for (uint32_t d = threadIdx.x; d < uint32_t(dimensoes_modelo::OCULTO); d += blockDim.x)
        destino[d] = f3_qsahc::f32_para_bf16(__fmul_rn(float(origem[d]), s));
}

/**
 * Confere ponteiros, alinhamentos, posição e capacidades de uma entrada antes de enfileirar a expansão.
 * @param entrada ponteiros de device publicados e imutáveis durante o bloco
 * @param bytesTokens capacidade do vetor de IDs
 * @param bytesPeso capacidade da tabela de embedding
 * @param bytesEscala capacidade do vetor de escalas
 * @param bytesResiduo capacidade da saída HC
 * @param bytesComprimentos capacidade das posições absolutas
 * @return void
 * @throws std::runtime_error ponteiro, forma, capacidade ou posição inválidos, ou entrada multimodal incompleta
 * @llmdoc Fonte única do contrato da entrada: vale para expandir_embedding e para a expansão com a norma HC da
 *   camada 0 fundida (entrada_norma_fundida.h). Não desreferencia memória device. Origem por slot e vetores vão
 *   juntos (com_multimodal), alinhados a 4 e 16 bytes, com o slot da linha 0 não negativo; a faixa de slots já foi
 *   conferida contra o descritor por chamada_usa_multimodal.
 */
inline void conferir_entrada(const EntradaPrefill& entrada, uint64_t bytesTokens, uint64_t bytesPeso,
                             uint64_t bytesEscala, uint64_t bytesResiduo, uint64_t bytesComprimentos) {
    const uint32_t m = entrada.quantidade;
    conferir_quantidade_prefill(m);
    if ((entrada.origemPorSlot || entrada.vetores) &&
        (!entrada.origemPorSlot || !entrada.vetores || entrada.slotPrimeiraLinha < 0 || !entrada.linhasVetores ||
         (reinterpret_cast<uintptr_t>(entrada.origemPorSlot) & 3u) ||
         (reinterpret_cast<uintptr_t>(entrada.vetores) & 15u)))
        throw std::runtime_error("entrada multimodal do embedding prefill incompleta ou desalinhada");
    if (!entrada.tokens || !entrada.peso || !entrada.escala || !entrada.residuo || !entrada.comprimentos ||
        (reinterpret_cast<uintptr_t>(entrada.peso) & 15u) ||
        (reinterpret_cast<uintptr_t>(entrada.residuo) & 15u) ||
        (reinterpret_cast<uintptr_t>(entrada.tokens) & 7u) ||
        (reinterpret_cast<uintptr_t>(entrada.escala) & 3u) ||
        (reinterpret_cast<uintptr_t>(entrada.comprimentos) & 3u) ||
        entrada.posicao < 0 || int64_t(entrada.posicao) + m > INT32_MAX ||
        bytesTokens < uint64_t(m) * 8 ||
        bytesPeso < uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO ||
        bytesEscala < uint64_t(dimensoes_modelo::VOCABULARIO) * 4 ||
        bytesResiduo < uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4 ||
        bytesComprimentos < uint64_t(m) * 4)
        throw std::runtime_error("buffers ou posição inválidos no embedding prefill");
}

/**
 * Enfileira a expansão sobre uma entrada já admitida pelo host.
 * @param entrada ponteiros de device publicados e imutáveis durante o bloco
 * @param bytesTokens capacidade do vetor de IDs
 * @param bytesPeso capacidade da tabela de embedding
 * @param bytesEscala capacidade do vetor de escalas
 * @param bytesResiduo capacidade da saída HC
 * @param bytesComprimentos capacidade das posições absolutas
 * @param stream stream ordenado da cadeia
 * @return void
 * @throws std::runtime_error ponteiro, forma, capacidade, posição ou lançamento inválido
 * @llmdoc Não copia tokens, não sincroniza e não relê IDs na CPU. Conferir_tokens
 *   deve preceder sua publicação ao device; o executor mantém o buffer readonly.
 */
inline void enfileirar_entrada(const EntradaPrefill& entrada, uint64_t bytesTokens, uint64_t bytesPeso,
                               uint64_t bytesEscala, uint64_t bytesResiduo, uint64_t bytesComprimentos,
                               hipStream_t stream) {
    conferir_entrada(entrada, bytesTokens, bytesPeso, bytesEscala, bytesResiduo, bytesComprimentos);
    const uint32_t m = entrada.quantidade;
    hipLaunchKernelGGL(expandir_embedding, dim3(m), dim3(128), 0, stream, entrada);
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("embedding prefill: ") + hipGetErrorString(erro));
}

/**
 * Enfileira a materialização BF16 das linhas da tabela de embedding de uma lista de IDs (fonte de prova `ids`).
 * @param ids IDs I64 [linhas] no device, já conferidos contra o vocabulário pelo HOST
 * @param linhas linhas a materializar (pelo menos 1)
 * @param peso tabela INT8 [VOCABULARIO][OCULTO]
 * @param escala escalas F32 [VOCABULARIO]
 * @param saida BF16 [linhas][OCULTO], alinhada a 16 bytes
 * @param stream fluxo ordenado antes do prefill que lê os vetores
 * @return void
 * @throws std::runtime_error ponteiro nulo, desalinhado, zero linhas ou lançamento recusado
 * @llmdoc Não sincroniza. Os bits saem iguais aos do BF16 do lookup (materializar_vetores_de_ids).
 */
inline void enfileirar_vetores_de_ids(const int64_t* ids, uint32_t linhas, const int8_t* peso, const float* escala,
                                      uint16_t* saida, hipStream_t stream) {
    if (!ids || !peso || !escala || !saida || !linhas || (reinterpret_cast<uintptr_t>(ids) & 7u) ||
        (reinterpret_cast<uintptr_t>(saida) & 15u))
        throw std::runtime_error("vetores de prova por ID: ponteiro nulo, desalinhado ou sem linhas");
    hipLaunchKernelGGL(materializar_vetores_de_ids, dim3(linhas), dim3(128), 0, stream, ids, peso, escala, saida);
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("vetores de prova por ID: ") + hipGetErrorString(erro));
}

}  // namespace megakernel::prefill_grande
