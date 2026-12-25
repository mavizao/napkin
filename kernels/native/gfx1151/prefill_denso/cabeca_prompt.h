/**
 * Adaptador da cabeça final do prefill Windows 395 para a última posição válida.
 *
 * Responsabilidades:
 * - reutilizar o GEMV/argmax INT8 existente, sem uma cabeça nova ou poda no alvo;
 * - selecionar x[(tokens-1)*2560] sem materializar logits das posições anteriores;
 * - gravar os logits da última posição na mesma leitura da cabeça, quando pedidos;
 * - validar e zerar o contador no stream, sem alocação nem sincronização global.
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc O executor F2 fornece a saída BF16 [M][2560] do mixer final, sem norma extra. O
 *   resultado mantém a chave e o id de f3s::ResultadoCabeca, com o desempate de
 *   produção. Conferência A16 de logits usa a rota já existente de validação;
 *   esta chamada é o caminho de geração greedy de um único token após o prompt.
 */
#pragma once
#include "lancador_denso.h"
#include "../f3_saida/cabeca_w8a16.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_denso {

/**
 * Lança a cabeça real inteira somente sobre o último token do bloco.
 * @param tokens tokens válidos do bloco, de 1 a 32768.
 * @param blocos grade escolhida pelo executor, de 1 a 4096.
 * @param peso INT8 [248320][2560], completo e alinhado a 16 bytes.
 * @param escala F32 [248320].
 * @param ativacoes saída BF16 [tokens][2560] do mixer final, alinhada a 16 bytes.
 * @param parciais resultados intermediários, um por bloco.
 * @param capacidadeParciais bytes do banco parciais.
 * @param contador banco de um uint32_t, exclusivo da execução.
 * @param resultado banco de um f3s::ResultadoCabeca.
 * @param fluxo stream de execução ou captura.
 * @param sorteio como pontuar os tokens; `SEM_SORTEIO` dá o maior logit.
 * @param logits destino F32 [248320] dos logits da última posição; nulo quando ninguém os lê.
 * @return Nada; resultado fica pronto após a execução no stream.
 * @throws std::invalid_argument Bancos, alinhamento ou capacidades inválidos.
 * @throws std::runtime_error Falha na preparação ou no lançamento HIP.
 * @llmdoc Chama cabeca_int8_topk<1,1>, com a mesma aritmética do caminho completo M1.
 */
inline void lancar_cabeca_prompt(int tokens, uint32_t blocos, const int8_t* peso, const float* escala,
                                 const uint16_t* ativacoes, f3s::ResultadoCabeca* parciais,
                                 uint64_t capacidadeParciais, uint32_t* contador,
                                 f3s::ResultadoCabeca* resultado, hipStream_t fluxo,
                                 const megakernel::amostragem::SorteioDaLinha& sorteio, float* logits) {
    const PlanoCabecaPrompt plano = planejar_cabeca_prompt(tokens, blocos);
    static_assert(sizeof(f3s::ResultadoCabeca) == 8, "head result requires a 32-bit key and id");
    if (!peso || !escala || !ativacoes || !parciais || !contador || !resultado ||
        ((reinterpret_cast<uintptr_t>(peso) | reinterpret_cast<uintptr_t>(ativacoes)) & 15u) ||
        ((reinterpret_cast<uintptr_t>(escala) | reinterpret_cast<uintptr_t>(parciais) |
          reinterpret_cast<uintptr_t>(contador) | reinterpret_cast<uintptr_t>(resultado) |
          reinterpret_cast<uintptr_t>(logits)) & 3u) ||
        capacidadeParciais < plano.bytesParciais)
        throw std::invalid_argument("final head banks missing, misaligned or insufficient");
    exigir_densa_hip(hipMemsetAsync(contador, 0, size_t(plano.bytesContador), fluxo), "zero the final head counter");
    const uint16_t* ultima = ativacoes + uint64_t(tokens - 1) * dimensoes_modelo::OCULTO;
    if (logits)
        f3s::cabeca_int8_topk<1, 1, true><<<blocos, f3s::CAB_BLOCO, 0, fluxo>>>(
            reinterpret_cast<const uint8_t*>(peso), escala, ultima, dimensoes_modelo::VOCABULARIO, parciais, contador,
            resultado, sorteio, logits);
    else
        f3s::cabeca_int8_topk<1, 1><<<blocos, f3s::CAB_BLOCO, 0, fluxo>>>(
            reinterpret_cast<const uint8_t*>(peso), escala, ultima, dimensoes_modelo::VOCABULARIO, parciais, contador,
            resultado, sorteio, nullptr);
    exigir_densa_hip(hipGetLastError(), "launch prompt final head");
}

}  // namespace megakernel::prefill_denso
