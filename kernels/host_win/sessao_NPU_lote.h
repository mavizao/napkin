/**
 * PORTE-395 NPU-LOTE-B4: sessão E3 única do lote justaposto e fachada do plug E3 por vaga, sem XRT.
 *
 * Responsabilidades:
 * - guardar a vaga dona da requisição NPU aberta na sessão E3 única do lote e abrir, cancelar e concluir essa
 *   requisição no coordenador com o ordinal global dele (SessaoNPULoteT);
 * - dar a cada executor de prefill de vaga uma fachada do plug E3 (PlugPrefillE3VagaT) que só deixa a vaga dona
 *   validar, iniciar e executar blocos NPU e repassa ao coordenador o ordinal global no lugar do contador da vaga;
 * - falhar com ErroIntegracao (modo_serve.h), que o validar_recusavel não converte em recusa, toda vez que uma vaga
 *   que não é a dona chama a NPU.
 *
 * @package megakernel.host_win
 * @llmdoc Os dois tipos são modelos sobre o coordenador para a prova de CPU (prova_prefixo_lote_cpu.cpp) exercitar o
 *   mesmo código da DLL com um coordenador de brinquedo: a DLL os instancia com prefill_grande::npu::CoordenadorPrefillE3
 *   (servir_lote_justaposto.h), e o coordenador precisa dos métodos públicos que ele tem (requisicao_atual,
 *   abrir_requisicao_sessao, cancelar_requisicao_sessao, concluir_requisicao_sessao e os do PlugPrefillE3). A interface
 *   PlugPrefillE3 (plug_prefill_e3.h) só traz hipStream_t do HIP, então este cabeçalho compila na CPU com os cabeçalhos
 *   do ROCm e -D__HIP_PLATFORM_AMD__, sem XRT nem dispositivo.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include "modo_serve.h"
#include "../native/gfx1151/npu_e3_prefill/plug_prefill_e3.h"

namespace megakernel::host_win {

/**
 * Sessão E3 única do lote com a NPU: o coordenador compartilhado pelas vagas e a vaga dona da requisição NPU aberta.
 * @tparam Coordenador CoordenadorPrefillE3 na DLL; um coordenador de brinquedo com os mesmos métodos na prova de CPU
 * @llmdoc O CoordenadorPrefillE3 em sessão aberta tem uma requisição aberta por vez; o ordinal que ele exige é o global
 *   (requisicao_atual), não o contador de requisições do laço de cada vaga. Os métodos são chamados pelos ganchos do
 *   plano textual (fio do protocolo) e pelas fachadas das vagas (fio da tarefa da vaga), nunca ao mesmo tempo: o
 *   protocolo atende uma linha por vez e a tarefa da vaga roda inteira entre duas linhas, com a passagem pelo
 *   CoordenadorLote ordenando os acessos. Chamada fora da dona é ErroIntegracao, sem caminho alternativo.
 */
template<class Coordenador>
class SessaoNPULoteT {
public:
    /**
     * @param coordenador coordenador E3 montado em sessão aberta (na DLL o dono é o Host, por criar_plug_prefill_E3)
     * @llmdoc Começa sem requisição aberta.
     */
    explicit SessaoNPULoteT(Coordenador& coordenador) : coordenador_(coordenador) {}

    /**
     * Abre a requisição NPU do prompt de uma vaga.
     * @param vaga vaga do prompt
     * @param total tokens do prompt
     * @param base prefixo reaproveitado da vaga (múltiplo de 2048) ou 0
     * @return void
     * @throws ErroIntegracao outra requisição aberta
     * @throws std::logic_error do coordenador (requisição já aberta, ordinal divergente, plano pendente)
     * @throws std::invalid_argument do coordenador (prefixo fora de 1 a 128 blocos M2048)
     * @llmdoc abrir_requisicao_sessao com o ordinal global: o prefixo NPU vai da base ao último múltiplo de 2048.
     */
    void abrir(uint32_t vaga,uint32_t total,uint32_t base) {
        if(dono_) throw ErroIntegracao("abertura NPU da vaga "+std::to_string(vaga)+" com a requisição da vaga "+
                                       std::to_string(*dono_)+" aberta");
        const uint64_t requisicao=coordenador_.requisicao_atual();
        coordenador_.abrir_requisicao_sessao(requisicao,total,base);
        dono_=vaga;
        std::fprintf(stderr,"lote_NPU requisicao=%llu vaga=%u total=%u base=%u estado=aberta\n",
                     (unsigned long long)requisicao,vaga,total,base);
        std::fflush(stderr);
    }

    /**
     * Desfaz a abertura da requisição NPU da vaga cuja primeira linha foi recusada.
     * @param vaga vaga dona
     * @return void
     * @throws ErroIntegracao vaga não é a dona
     * @throws std::logic_error do coordenador (comando já submetido)
     * @llmdoc cancelar_requisicao_sessao devolve à capacidade o prefixo do cabeçalho; o ordinal não avança.
     */
    void cancelar(uint32_t vaga) {
        exigir_dono(vaga,"cancelamento");
        const uint64_t requisicao=coordenador_.requisicao_atual();
        coordenador_.cancelar_requisicao_sessao(requisicao);
        dono_.reset();
        std::fprintf(stderr,"lote_NPU requisicao=%llu vaga=%u estado=cancelada\n",(unsigned long long)requisicao,vaga);
        std::fflush(stderr);
    }

    /**
     * Conclui a requisição NPU da vaga depois da linha que consumiu a guarda.
     * @param vaga vaga dona
     * @return void
     * @throws ErroIntegracao vaga não é a dona
     * @throws std::logic_error do coordenador (prefixo sem consumo comprovado)
     * @llmdoc concluir_requisicao_sessao confere o consumo e a quiescência e publica `RESULTADO NPU REQUISICAO`.
     */
    void concluir(uint32_t vaga) {
        exigir_dono(vaga,"conclusão");
        const uint64_t requisicao=coordenador_.requisicao_atual();
        coordenador_.concluir_requisicao_sessao(requisicao);
        dono_.reset();
        std::fprintf(stderr,"lote_NPU requisicao=%llu vaga=%u estado=concluida\n",(unsigned long long)requisicao,vaga);
        std::fflush(stderr);
    }

    /** @return std::optional<uint32_t> vaga dona da requisição NPU aberta, vazio sem nenhuma @llmdoc Só leitura. */
    std::optional<uint32_t> dono() const noexcept { return dono_; }

    /**
     * Exige que a vaga seja a dona da requisição NPU aberta.
     * @param vaga vaga que chama
     * @param operacao rótulo para a mensagem
     * @return void
     * @throws ErroIntegracao sem requisição aberta ou aberta por outra vaga
     * @llmdoc ErroIntegracao atravessa o validar_recusavel: a primeira linha do prompt de uma vaga fora da dona é fatal,
     *   nunca `recusado_seq`.
     */
    void exigir_dono(uint32_t vaga,const char* operacao) const {
        if(dono_!=std::optional<uint32_t>(vaga))
            throw ErroIntegracao(std::string(operacao)+" NPU da vaga "+std::to_string(vaga)+" sem a requisição NPU dela aberta");
    }

    /** @return Coordenador& coordenador compartilhado @llmdoc Sem cópia. */
    Coordenador& coordenador() const noexcept { return coordenador_; }

private:
    Coordenador& coordenador_;
    std::optional<uint32_t> dono_;  ///< vaga dona da requisição NPU aberta
};

/**
 * Fachada do plug E3 registrada no executor de prefill de uma vaga.
 * @tparam Coordenador o mesmo da SessaoNPULoteT
 * @llmdoc usa_NPU, executar_MoE e capacidades_retidas repassam ao coordenador; validar_forma, validar_sequencia_M8B,
 *   iniciar_bloco e executar_densa exigem que a vaga seja a dona da requisição NPU aberta e repassam (iniciar_bloco com
 *   o ordinal global no lugar do contador de requisições do laço da vaga). Fora da dona, ErroIntegracao: o bloco nunca
 *   cai na GPU em silêncio nem vira recusa. Nenhuma mudança de forma, aritmética ou ordem.
 */
template<class Coordenador>
class PlugPrefillE3VagaT final : public prefill_grande::npu::PlugPrefillE3 {
public:
    /**
     * @param sessao sessão E3 única do lote (vive mais que o executor da vaga)
     * @param vaga vaga do executor
     */
    PlugPrefillE3VagaT(SessaoNPULoteT<Coordenador>& sessao,uint32_t vaga) : sessao_(sessao),vaga_(vaga) {}

    /**
     * @copydoc PlugPrefillE3::usa_NPU
     * @param operador operador do prefill
     * @param camada índice da camada
     * @return bool decisão estática da receita
     * @llmdoc Repassa: não depende da vaga nem da carga.
     */
    bool usa_NPU(prefill_grande::npu::OperadorPrefillE3 operador,uint32_t camada) const noexcept override {
        return sessao_.coordenador().usa_NPU(operador,camada);
    }

    /**
     * @copydoc PlugPrefillE3::validar_forma
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void validar_forma(uint32_t linhas,int64_t posicao) const override {
        sessao_.exigir_dono(vaga_,"validar_forma");
        sessao_.coordenador().validar_forma(linhas,posicao);
    }

    /**
     * @copydoc PlugPrefillE3::iniciar_bloco
     * @param requisicaoVaga contador de requisições do laço da vaga (o coordenador recebe o ordinal global)
     * @param linhas M real previamente validado
     * @param posicao posição absoluta do bloco
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void iniciar_bloco([[maybe_unused]] uint64_t requisicaoVaga,uint32_t linhas,int64_t posicao) override {
        sessao_.exigir_dono(vaga_,"iniciar_bloco");
        auto& coordenador=sessao_.coordenador();
        coordenador.iniciar_bloco(coordenador.requisicao_atual(),linhas,posicao);
    }

    /**
     * @copydoc PlugPrefillE3::validar_sequencia_M8B
     * @param subblocosCheios sub-blocos de 2048 linhas da chamada M8B
     * @param posicao primeira posição absoluta da chamada
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void validar_sequencia_M8B(uint32_t subblocosCheios,int64_t posicao) const override {
        sessao_.exigir_dono(vaga_,"validar_sequencia_M8B");
        sessao_.coordenador().validar_sequencia_M8B(subblocosCheios,posicao);
    }

    /**
     * @copydoc PlugPrefillE3::iniciar_chamada_M8B
     * @param requisicaoVaga contador de requisições do laço da vaga (o coordenador recebe o ordinal global)
     * @param subblocosCheios sub-blocos cheios de 2048 linhas da chamada M8B
     * @param posicao primeira posição absoluta da chamada M8B
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::invalid_argument do coordenador
     */
    void iniciar_chamada_M8B([[maybe_unused]] uint64_t requisicaoVaga,uint32_t subblocosCheios,
                             int64_t posicao) override {
        sessao_.exigir_dono(vaga_,"iniciar_chamada_M8B");
        auto& coordenador=sessao_.coordenador();
        coordenador.iniciar_chamada_M8B(coordenador.requisicao_atual(),subblocosCheios,posicao);
    }

    /** @return size_t capacidades retidas do coordenador @llmdoc Repassa. */
    size_t capacidades_retidas() const noexcept override { return sessao_.coordenador().capacidades_retidas(); }

    /**
     * @copydoc PlugPrefillE3::executar_MoE
     * @param camada índice da camada
     * @param entrada top-k e X
     * @param agrupamento áreas CSR F4
     * @param bancos bancos F3 da camada
     * @param saidas saídas F4
     * @param fluxo stream do executor
     * @param blocos grade da combinação
     * @return void
     * @throws std::exception do coordenador (o lote não cede o MoE: recusado lá)
     * @llmdoc Repassa sem conferir a dona.
     */
    void executar_MoE(uint32_t camada,const moe_grande::Entrada& entrada,const moe_grande::Agrupamento& agrupamento,
                      const moe_grande::Bancos& bancos,const moe_grande::Saidas& saidas,hipStream_t fluxo,
                      uint32_t blocos) override {
        sessao_.coordenador().executar_MoE(camada,entrada,agrupamento,bancos,saidas,fluxo,blocos);
    }

    /**
     * @copydoc PlugPrefillE3::executar_densa
     * @param operador DENSA_ENTRADA ou DENSA_SAIDA
     * @param camada índice da camada
     * @param dados descritor F3
     * @param fluxo stream do executor
     * @param aposSubmissao ação HOST opcional entre a submissão e a espera
     * @return void
     * @throws ErroIntegracao vaga sem a requisição NPU aberta; std::exception do coordenador
     */
    void executar_densa(prefill_grande::npu::OperadorPrefillE3 operador,uint32_t camada,
                        const prefill_denso::ParametrosDensos& dados,hipStream_t fluxo,
                        std::function<void()>* aposSubmissao) override {
        sessao_.exigir_dono(vaga_,"executar_densa");
        sessao_.coordenador().executar_densa(operador,camada,dados,fluxo,aposSubmissao);
    }

private:
    SessaoNPULoteT<Coordenador>& sessao_;
    uint32_t vaga_;
};

}  // namespace megakernel::host_win
