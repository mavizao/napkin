/**
 * Ponto de plug NPU E3 do executor prefill grande, sem dependência de XRT.
 *
 * Responsabilidades:
 * - declarar a interface que o executor chama quando a receita cede a entrada GDN da camada 0 à NPU;
 * - manter o executor compilável sem XRT quando nenhum plug é fornecido;
 * - aceitar uma ação HOST opcional executada entre a submissão densa E3 e a espera;
 * - conferir de uma vez a sequência de sub-blocos de 2048 de uma chamada do executor de prefill M8B.
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Ponteiro nulo de plug = caminho GPU declarado (F3 lancar_densa inalterado). Plug presente que recusa
 *   ou falha lança exceção:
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
#include "../prefill_denso/contrato_denso.h"

namespace megakernel::prefill_grande::npu {

/**
 * Interface do plug E3 consumida pelo executor prefill.
 * @llmdoc O executor só chama executar_densa quando usa_NPU devolve verdadeiro para
 *   aquela camada. Cada chamada é bloqueante no host: aguarda a operação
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
     * Informa se a receita cedeu a entrada densa da camada ao E3.
     * @param camada índice 0..47
     * @return bool verdadeiro = caminho NPU E3 declarado
     * @llmdoc Decisão estática da receita; não depende de M, de ganho estimado nem
     *   de estado do hardware. O caller confere M com validar_forma antes de mutar
     *   a requisição; executar_densa repete as guardas específicas do descritor.
     */
    virtual bool usa_NPU(uint32_t camada) const noexcept = 0;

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
     * @llmdoc Só metadados: confere que a sequência inteira é a próxima do plano, sem vincular nada.
     */
    virtual void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const = 0;

    /**
     * Vincula uma chamada M8B inteira, antes do laço externo de camadas do executor M8B.
     * @param requisicao identidade real da requisição
     * @param subblocosCheios quantidade de sub-blocos cheios de 2048 linhas nesta chamada M8B
     * @param posicao primeira posição absoluta da chamada M8B
     * @return void
     * @throws std::exception requisição ou sequência não admitida
     * @llmdoc Cada sub-bloco cheio vale um executar_densa, em ordem crescente de posição.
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
     * Executa uma projeção densa F32 dividida GPU/NPU sob o owner E3.
     * @param camada índice da camada
     * @param dados descritor F3 idêntico ao do caminho GPU (modo F32, sem split-K)
     * @param fluxo stream único do executor
     * @param aposSubmissao ação HOST opcional; quando presente e não vazia, é esvaziada e executada uma única vez
     *   depois da submissão E3 e antes da espera pela operação
     * @return void
     * @throws std::exception forma sem artefato E3, guarda E3, falha, retenção ou falha da ação HOST
     * @llmdoc Ao retornar, saidaF32 está completa e visível ao fluxo seguinte. A ação serve à
     *   zeragem adiada da abertura e não pode tocar regiões
     *   cedidas ao E3; falha dela invalida a sessão depois do join, sem comando em voo.
     */
    virtual void executar_densa(uint32_t camada, const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao) = 0;
};

}  // namespace megakernel::prefill_grande::npu
