/**
 * Contrato de memória privada do prefill grande no Ryzen 395.
 *
 * Responsabilidades:
 * - dimensionar bancos de blocos externos reais de1..32768 tokens, inclusive caudas;
 * - reservar uma arena temporária reutilizada sequencialmente por HC, MoE e recorrências;
 * - conferir capacidades e endereços sem executar ou estimar trabalho de GPU;
 * - manter pesos, estados de sequência e a tabela residente Engram fora desta arena.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Dimensionamento de bytes, não prova de residência nem de desempenho. Os tamanhos
 *   temporários vêm dos planejadores dos operadores, nunca de fórmulas duplicadas aqui.
 *   A reutilização exige uma única cadeia ordenada; lançamentos concorrentes não podem
 *   compartilhar a arena. O módulo não aloca, não lança e não altera estado de sequência.
 */
#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/** @llmdoc Bancos privados presentes durante todo o bloco; nomes são o contrato do executor. */
enum class BancoPrefill : uint32_t {
    RESIDUO_A, RESIDUO_B, NORMADO, ENTRADA_DENSA, HC_BAIXO, HC_INJECAO,
    PROJECAO, ATENCAO, SAIDA_MOE, TOKENS, COMPRIMENTOS, ENGRAM_IDS, ENGRAM_SLOTS,
    ERRO_MOE, TEMPORARIOS, TOTAL
};

/** @llmdoc Necessidades exatas devolvidas pelos operadores para a forma admitida. */
struct TemporariosPrefill {
    uint64_t HC;
    uint64_t MoE;
    uint64_t recorrencias;
    uint64_t PLE;
    uint64_t saida;

    /**
     * Registra os cinco orçamentos, inclusive zero explícito quando dispensado.
     * @param bytesHC temporários da densa HC
     * @param bytesMoE temporários de roteamento e especialistas
     * @param bytesRecorrencias temporários da GDN ou QSA
     * @param bytesPLE temporários específicos da PLE
     * @param bytesSaida temporários da cabeça final
     * @return objeto com as capacidades declaradas pelo chamador
     * @throws Não lança.
     * @llmdoc Ausência de um planejador não vira zero silencioso.
     */
    TemporariosPrefill(uint64_t bytesHC, uint64_t bytesMoE, uint64_t bytesRecorrencias,
                       uint64_t bytesPLE, uint64_t bytesSaida)
        : HC(bytesHC), MoE(bytesMoE), recorrencias(bytesRecorrencias), PLE(bytesPLE), saida(bytesSaida) {}
};

/** @llmdoc Intervalo em bytes relativo ao começo de uma arena alinhada a 256 bytes. */
struct FaixaPrefill {
    uint64_t deslocamento = 0;
    uint64_t bytes = 0;
};

/** @llmdoc Plano privado; não inclui pesos, estados compartilhados ou reserva do sistema. */
struct PlanoMemoriaPrefill {
    uint32_t tokens = 0;
    std::array<FaixaPrefill, static_cast<uint32_t>(BancoPrefill::TOTAL)> bancos{};
    uint64_t bytes = 0;
};

/**
 * Multiplica dimensões de armazenamento sem truncamento.
 * @param a primeira dimensão
 * @param b segunda dimensão
 * @return uint64_t produto exato
 * @throws std::runtime_error produto fora de U64
 * @llmdoc Apenas aritmética inteira de capacidades; não calcula valores do modelo.
 */
inline uint64_t multiplicar_bytes(uint64_t a, uint64_t b) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
        throw std::runtime_error("prefill dimension exceeds U64");
    return a * b;
}

/**
 * Soma capacidades sem truncamento.
 * @param a primeira capacidade
 * @param b segunda capacidade
 * @return uint64_t soma exata
 * @throws std::runtime_error soma fora de U64
 * @llmdoc Usado também para limites de endereço, sem criar ponteiros fora da arena.
 */
inline uint64_t somar_bytes(uint64_t a, uint64_t b) {
    if (a > std::numeric_limits<uint64_t>::max() - b)
        throw std::runtime_error("prefill arena exceeds U64");
    return a + b;
}

/**
 * Arredonda uma capacidade para o alinhamento da arena.
 * @param bytes capacidade sem alinhamento
 * @return uint64_t próximo múltiplo de 256
 * @throws std::runtime_error arredondamento fora de U64
 * @llmdoc Zero permanece zero; não reserva memória para temporário inexistente.
 */
inline uint64_t alinhar_bytes(uint64_t bytes) {
    return somar_bytes(bytes, 255) & ~uint64_t(255);
}

/**
 * Confere a quantidade real de linhas de um bloco ou cauda.
 * @param tokens linhas válidas, sem padding causal
 * @return void
 * @throws std::runtime_error quantidade fora de1..32768
 * @llmdoc A mesma cadeia aceita formas pequenas para paridade e caudas finais;
 *   os operadores mantêm seus próprios limites de tiles e janelas internas.
 */
inline void conferir_quantidade_prefill(uint64_t tokens) {
    if (!tokens || tokens > 32768)
        throw std::runtime_error("prefill requires from1 to32768 real tokens");
}

/**
 * Monta o inventário comum aos operadores de um bloco externo.
 * @param tokens tamanho exato do bloco externo
 * @param temporarios capacidades exatas dos planejadores dos operadores
 * @return PlanoMemoriaPrefill intervalos não sobrepostos e capacidade total
 * @throws std::runtime_error forma externa inválida ou overflow
 * @llmdoc Resíduos F32[M,10240] ping-pong; normado BF16[M,PASSO_NORMADO]; entrada
 *   BF16[M,2560]; HC baixo BF16[M,320] e injeção F32[M,4]; projeção
 *   F32[M,16480] atende GDN e QSA; atenção BF16[M,6144]; MoE F32[M,2560].
 *   Tokens I64[M], comprimentos I32[M], IDs I64[16M] e slots I32[16M] vivem
 *   durante todo o bloco. O controleFalha MoE tem banco próprio: não pode ser
 *   sobrescrito pela reutilização PLE/GDN/HC entre camadas.
 *   Temporários são o máximo, não a soma, pois as classes executam em ordem.
 */
inline PlanoMemoriaPrefill planejar_memoria(uint32_t tokens, const TemporariosPrefill& temporarios) {
    conferir_quantidade_prefill(tokens);
    PlanoMemoriaPrefill plano;
    plano.tokens = tokens;
    uint64_t maior = temporarios.HC;
    for (uint64_t bytes : std::array<uint64_t, 4>{temporarios.MoE, temporarios.recorrencias,
                                                temporarios.PLE, temporarios.saida})
        if (bytes > maior) maior = bytes;
    const std::array<uint64_t, static_cast<uint32_t>(BancoPrefill::TOTAL)> tamanhos = {
        multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4),
        multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4),
        multiplicar_bytes(tokens, dimensoes_modelo::PASSO_NORMADO * 2),
        multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 2),
        multiplicar_bytes(tokens, dimensoes_modelo::HC_POSTO * 2), multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4),
        multiplicar_bytes((tokens + 15u) & ~15u, dimensoes_modelo::PROJECAO_ENTRADA_LINHAS * 4),
        multiplicar_bytes(tokens, dimensoes_modelo::SAIDA_MISTURADOR * 2),
        multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4), multiplicar_bytes(tokens, 8),
        multiplicar_bytes(tokens, 4), multiplicar_bytes(tokens, 16 * 8),
        multiplicar_bytes(tokens, 16 * 4), 4, maior
    };
    for (uint32_t i = 0; i < tamanhos.size(); ++i) {
        plano.bancos[i] = {plano.bytes, tamanhos[i]};
        plano.bytes = somar_bytes(plano.bytes, alinhar_bytes(tamanhos[i]));
    }
    return plano;
}

/**
 * Exige que a arena fornecida cubra o plano completo.
 * @param plano plano gerado para a forma
 * @param endereco endereço numérico da arena GPU, sem desreferenciá-lo
 * @param capacidade bytes realmente reservados pelo chamador
 * @return void
 * @throws std::runtime_error arena nula, desalinhada, curta ou limite inválido
 * @llmdoc Conferência HOST anterior à captura; não verifica residência física.
 */
inline void conferir_arena(const PlanoMemoriaPrefill& plano, uint64_t endereco, uint64_t capacidade) {
    if (!endereco || endereco % 256 || capacidade < plano.bytes)
        throw std::runtime_error("prefill private arena missing, misaligned or short");
    (void)somar_bytes(endereco, plano.bytes);
    uint64_t fim = 0;
    for (const auto& banco : plano.bancos) {
        if (banco.deslocamento < fim || banco.deslocamento % 256 ||
            banco.deslocamento > plano.bytes || banco.bytes > plano.bytes - banco.deslocamento)
            throw std::runtime_error("invalid interval in the prefill memory plan");
        fim = somar_bytes(banco.deslocamento, banco.bytes);
    }
}

/**
 * Resolve um banco privado depois da admissão da arena.
 * @param plano plano admitido
 * @param endereco endereço numérico da arena GPU
 * @param banco banco desejado
 * @return uint64_t endereço numérico, sem leitura de memória
 * @throws std::runtime_error índice inválido ou overflow de endereço
 * @llmdoc TEMPORARIOS pode ter zero bytes; usar a capacidade junto do endereço.
 */
inline uint64_t endereco_banco(const PlanoMemoriaPrefill& plano, uint64_t endereco, BancoPrefill banco) {
    const auto indice = static_cast<uint32_t>(banco);
    if (indice >= plano.bancos.size()) throw std::runtime_error("invalid prefill private bank");
    return somar_bytes(endereco, plano.bancos[indice].deslocamento);
}

/**
 * Dimensiona o scratch PLE sem incluir HIP ou executar cálculo de modelo.
 * @param tokens tamanho do bloco externo
 * @return uint64_t bytes exatos dos cinco bancos privados
 * @throws std::runtime_error forma externa inválida ou overflow
 * @llmdoc Três bancos F32[M,10240], value F32[M,2560], embedding BF16[M,2560].
 */
inline uint64_t bytes_temporarios_PLE(uint32_t tokens) {
    conferir_quantidade_prefill(tokens);
    return multiplicar_bytes(tokens,
        3 * dimensoes_modelo::HC_LARGURA * 4 + dimensoes_modelo::OCULTO * 4 + dimensoes_modelo::PLE_DIM * 2);
}

}  // namespace megakernel::prefill_grande
