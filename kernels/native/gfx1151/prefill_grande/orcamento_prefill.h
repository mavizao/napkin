/**
 * Orçamento composto dos operadores reais do prefill grande.
 *
 * Responsabilidades:
 * - consumir os planejadores HC, MoE e GDN/QSA sem duplicar suas fórmulas;
 * - somar bancos simultâneos e alinhar cada intervalo a256bytes;
 * - manter o controleFalha MoE fora da arena reutilizável entre classes.
 *
 * @package megakernel.prefill_grande
 * @llmdoc C++ puro. Dimensões são capacidades exigidas pelos algoritmos,
 *   não medições de memória residente, banda, latência ou desempenho.
 */
#pragma once
#include <initializer_list>
#include "contrato_prefill.h"
#include "../prefill_denso/contrato_denso.h"
#include "../f4_moe_grande/interface.h"
#include "../prefill_recorrencias/contrato_blocos.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/**
 * Soma capacidades simultâneas com o alinhamento usado no ligador de bancos.
 * @param tamanhos bytes de cada banco
 * @return uint64_t capacidade total alinhada
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc Um tamanho zero não ocupa área; todos os demais começam em múltiplos256.
 */
inline uint64_t somar_bancos(std::initializer_list<uint64_t> tamanhos) {
    uint64_t total = 0;
    for (uint64_t tamanho : tamanhos) total = somar_bytes(total, alinhar_bytes(tamanho));
    return total;
}

/**
 * Dimensiona os bancos MoE que vivem somente durante uma camada.
 * @param o orçamento canônico da F4
 * @return uint64_t bytes privados, sem entrada, saída ou controleFalha
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc Entrada/saída estão nos bancos comuns; erro tem banco próprio vivo até
 *   a conclusão. Agrupamento, roteador e parcelas coexistem dentro desta fase.
 */
inline uint64_t bytes_temporarios_MoE(const moe_grande::Orcamento& o) {
    return somar_bancos({o.indices, o.pesos, o.compartilhado, o.contagens, o.prefixos, o.totais,
        o.deslocamentos, o.tokens, o.coeficientes, o.linhas, o.faixas, o.numero_faixas,
        o.intermediario, o.parcelas, o.trabalho_roteador});
}

/**
 * Compõe as necessidades máximas por classe para um bloco externo.
 * @param contrato contrato causal GDN/QSA com partes e janela explícitas
 * @param blocosCabeca grade da cabeça escolhida pelo executor
 * @return TemporariosPrefill capacidades das cinco classes
 * @throws std::invalid_argument forma inválida nos planejadores dos operadores
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc Q/IQ globais continuam vivos junto dos temporários QSA por janela.
 *   GDN mantém estado plano e dois históricos; lê a projeção do banco comum.
 *   GDN e QSA não coexistem: usa o máximo entre as classes de camada.
 */
inline TemporariosPrefill planejar_temporarios(const prefill_recorrencias::ContratoBloco& contrato,
                                              uint32_t blocosCabeca) {
    const auto HC = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_BAIXO,
                                                 int(contrato.tokens), dimensoes_modelo::HC_LINHAS_BAIXO,
                                                 dimensoes_modelo::HC_LARGURA);
    const auto MoE = moe_grande::orcar(contrato.tokens);
    const auto cabeca = prefill_denso::planejar_cabeca_prompt(int(contrato.tokens), blocosCabeca);
    const uint64_t GDN = somar_bancos({multiplicar_bytes(contrato.estado_gdn, 4),
        multiplicar_bytes(contrato.historico_gdn, 4), multiplicar_bytes(contrato.historico_gdn, 4)});
    const uint64_t QSA = somar_bancos({multiplicar_bytes(contrato.q, 2), multiplicar_bytes(contrato.iq, 4),
        multiplicar_bytes(contrato.escores, 4), multiplicar_bytes(contrato.ids, 4),
        multiplicar_bytes(contrato.contagens, 4), multiplicar_bytes(contrato.parciais_o, 4),
        multiplicar_bytes(contrato.parciais_ml, 4)});
    return TemporariosPrefill(somar_bancos({HC.bytesParciais, HC.bytesContadores}),
        bytes_temporarios_MoE(MoE), GDN > QSA ? GDN : QSA, bytes_temporarios_PLE(contrato.tokens),
        somar_bancos({cabeca.bytesParciais, cabeca.bytesContador, cabeca.bytesSaida}));
}

}  // namespace megakernel::prefill_grande
