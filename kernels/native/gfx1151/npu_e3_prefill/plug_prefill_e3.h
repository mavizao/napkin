/**
 * Ponto de plug NPU E3 do executor prefill grande, sem dependência de XRT.
 *
 * Responsabilidades:
 * - nomear os três operadores do prefill que podem ser cedidos ao owner E3;
 * - declarar a interface que o executor chama quando a receita escolhe NPU;
 * - manter o executor compilável sem XRT quando nenhum plug é fornecido;
 * - aceitar uma ação HOST opcional executada entre a submissão densa E3 e a espera;
 * - conferir de uma vez a sequência de sub-blocos de 2048 de uma chamada do executor de prefill M8B.
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Ponteiro nulo de plug = caminho GPU declarado (F3 lancar_densa e F4
 *   enfileirar inalterados). Plug presente que recusa ou falha lança exceção:
 *   não existe retorno silencioso ao caminho GPU durante a execução. A
 *   implementação concreta é CoordenadorPrefillE3 em adaptador_prefill_e3.hip.h.
 *   O caller vincula cada bloco à requisição e posição admitidas antes de preparar
 *   Engram; a cessão finita nunca autoriza uma segunda requisição ou cauda.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <hip/hip_runtime.h>
#include "../f4_moe_grande/interface.h"
#include "../prefill_denso/contrato_denso.h"

namespace megakernel::prefill_grande::npu {

/** @llmdoc Operadores do prefill elegíveis ao E3; a ordem indexa a política. */
enum class OperadorPrefillE3 : uint32_t {
    DENSA_ENTRADA = 0,  ///< projeção de entrada F32, K2560, N16480 (GDN) ou N13952 (QSA)
    DENSA_SAIDA = 1,    ///< projeção de saída F32, K6144, N2560
    MOE = 2,            ///< porta/expansão/redução dos especialistas (CSR F4)
    TOTAL = 3
};

/**
 * Interface do plug E3 consumida pelo executor prefill.
 * @llmdoc O executor só chama executar_* quando usa_NPU devolve verdadeiro para
 *   aquele operador/camada. Cada chamada é bloqueante no host: aguarda a operação
 *   do trabalhador e encadeia sua publicação no fluxo, sem fechar a sessão por
 *   operador. Prova final e fechamento pertencem ao fim da sessão. Em exceção a
 *   sessão prefill é inválida; o HOST conserva seus donos enquanto houver capacidade.
 */
class PlugPrefillE3 {
public:
    /** Destrói a interface sem liberar recursos do owner.
     * @return void
     * @llmdoc Implementações retêm capacidades não fechadas além da própria vida. */
    virtual ~PlugPrefillE3() = default;

    /**
     * Informa se a receita cedeu o operador da camada ao E3.
     * @param operador operador do prefill
     * @param camada índice 0..47
     * @return bool verdadeiro = caminho NPU E3 declarado
     * @llmdoc Decisão estática da receita; não depende de M, de ganho estimado nem
     *   de estado do hardware. O caller confere M com validar_forma antes de mutar
     *   a requisição; executar_* repete as guardas específicas do descritor.
     */
    virtual bool usa_NPU(OperadorPrefillE3 operador, uint32_t camada) const noexcept = 0;

    /**
     * Confere a forma de bloco antes de abrir, zerar ou avançar a requisição.
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::exception forma não admitida na receita estática
     * @llmdoc Somente metadados, sem alocação, SDK ou consulta de hardware. A ordem
     *   e o teto do contexto são conferidos pelo laço antes desta chamada.
     */
    virtual void validar_forma(uint32_t linhas, int64_t posicao) const = 0;

    /** Vincula o próximo bloco à requisição antes de antecipar Engram.
     * @param requisicao identidade real da requisição
     * @param linhas M real previamente validado
     * @param posicao posição absoluta do bloco
     * @return void
     * @throws std::exception requisição ou sequência não admitida
     * @llmdoc Só metadados de admissão. O vínculo não é prova de quiescência dos
     *   BOs nem licença para repetir o plano após fim. */
    virtual void iniciar_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) = 0;

    /**
     * Confere, antes de abrir ou avançar a requisição, que os sub-blocos de 2048 linhas de uma chamada M8B cabem no plano.
     * @param subblocosCheios sub-blocos de 2048 linhas da chamada (os que o executor M8B cede à NPU)
     * @param posicao primeira posição absoluta da chamada
     * @return void
     * @throws std::exception sequência fora do plano finito ou plug inválido
     * @llmdoc Só metadados. O executor M8B chama iniciar_bloco uma vez por sub-bloco de 2048, em ordem crescente de
     *   posição, cada um depois de a densa do anterior concluir; aqui o HOST confere de uma vez que essa sequência
     *   inteira é a próxima do plano, sem vincular nada.
     */
    virtual void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const = 0;

    /**
     * Vincula uma chamada M8B inteira (subblocosCheios de 2048 linhas × todas as camadas/operadores cedidos) antes do
     * laço externo de camadas do executor M8B (Onda 4C).
     * @param requisicao identidade real da requisição
     * @param subblocosCheios quantidade de sub-blocos cheios de 2048 linhas nesta chamada M8B
     * @param posicao primeira posição absoluta da chamada M8B
     * @return void
     * @throws std::exception requisição ou sequência não admitida
     * @llmdoc Substitui o iniciar_bloco dentro de `if (indice == 0)` no M8B, permitindo ceder qualquer subconjunto de
     *   camadas (inclusive sem a camada 0) e múltiplos operadores densos por chamada M8B.
     */
    virtual void iniciar_chamada_M8B(uint64_t requisicao, uint32_t subblocosCheios, int64_t posicao) = 0;

    /**
     * Quantidade de capacidades E3 retidas sem destruição.
     * @return size_t zero quando nenhuma operação ficou presa
     * @llmdoc Diferente de zero: sessão inválida e arena/pesos cedidos não podem
     *   ser liberados nem reutilizados pelo dono da sessão.
     */
    virtual size_t capacidades_retidas() const noexcept = 0;

    /**
     * Executa o MoE da camada: agrupamento F4, especialistas E3 e combinação F4.
     * @param camada índice da camada
     * @param entrada top-k e X já enfileirados no fluxo
     * @param agrupamento áreas CSR F4, com o latch persistente do executor
     * @param bancos bancos F3 da camada
     * @param saidas intermediario/parcelas/saida F4
     * @param fluxo stream único do executor
     * @param blocos grade explícita da combinação F4
     * @return void
     * @throws std::exception latch F4, guarda E3, falha ou retenção do owner
     * @llmdoc Ao retornar, combinar_parcelas já foi enfileirado em fluxo.
     */
    virtual void executar_MoE(uint32_t camada, const moe_grande::Entrada& entrada,
        const moe_grande::Agrupamento& agrupamento, const moe_grande::Bancos& bancos,
        const moe_grande::Saidas& saidas, hipStream_t fluxo, uint32_t blocos) = 0;

    /**
     * Executa uma projeção densa F32 dividida GPU/NPU sob o owner E3.
     * @param operador DENSA_ENTRADA ou DENSA_SAIDA
     * @param camada índice da camada
     * @param dados descritor F3 idêntico ao do caminho GPU (modo F32, sem split-K)
     * @param fluxo stream único do executor
     * @param aposSubmissao ação HOST opcional; quando presente e não vazia, é esvaziada e executada uma única vez
     *   depois da submissão E3 e antes da espera pela operação
     * @return void
     * @throws std::exception forma sem artefato E3, guarda E3, falha, retenção ou falha da ação HOST
     * @llmdoc Ao retornar, saidaF32 está completa e visível ao fluxo seguinte. A ação serve à
     *   zeragem adiada da abertura (prefill_zeragem=apos_entrada_camada0) e não pode tocar regiões
     *   cedidas ao E3; falha dela invalida a sessão depois do join, sem comando em voo.
     */
    virtual void executar_densa(OperadorPrefillE3 operador, uint32_t camada,
        const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao = nullptr) = 0;

    /**
     * Submete uma projeção densa ao trabalhador persistente sem bloquear o despachante (A4.4).
     * @param operador DENSA_ENTRADA ou DENSA_SAIDA
     * @param camada índice da camada
     * @param dados descritor F3 idêntico ao do caminho GPU
     * @param fluxo stream produtor do executor
     * @param aposSubmissao ação HOST opcional (ex.: disparo paralelo do Engram ou zeragem adiada)
     * @return void
     * @throws std::exception guarda, contrato ou falha de submissão
     * @llmdoc Permite sobrepor leitura Engram (A1.6) ou preparo de lote enquanto a NPU executa;
     *   o chamador deve concluir com concluir_densa_assincrona(fluxo) antes de consumir saidaF32.
     */
    virtual void iniciar_densa_assincrona(OperadorPrefillE3 operador, uint32_t camada,
        const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao = nullptr) {
        executar_densa(operador, camada, dados, fluxo, aposSubmissao);
    }

    /**
     * Aguarda a operação densa assíncrona em voo e encadeia publicação via hipStreamWaitEvent (A4.4).
     * @param fluxo stream consumidor do prefill
     * @return void
     * @throws std::exception falha NPU/XRT ou erro da ação aposSubmissao
     * @llmdoc No fallback padrão (implementações que já executaram sincronamente), não faz nada.
     */
    virtual void concluir_densa_assincrona(hipStream_t fluxo) { (void)fluxo; }

    /** Consulta não-bloqueante se a densa assíncrona pendente já terminou (A4.4). @return bool */
    virtual bool consultar_densa_concluida() const noexcept { return true; }

    /** Retorna o evento HIP de publicação da sessão E3 para espera assíncrona (A4.4). @return hipEvent_t */
    virtual hipEvent_t obter_evento_publicacao_E3() const noexcept { return nullptr; }

    /** Informa se o desacoplamento Engram × NPU (prefill_NPU_engram_paralelo) está ativo (A4.4). @return bool */
    virtual bool usa_engram_paralelo() const noexcept { return false; }

    /** Informa se a espera assíncrona de lote (prefill_NPU_espera_lote_assincrona) está ativa (A4.4). @return bool */
    virtual bool usa_espera_lote_assincrona() const noexcept { return false; }
};

}  // namespace megakernel::prefill_grande::npu
