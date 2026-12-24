/**
 * Plug concreto da NPU no prefill grande: a entrada GDN da camada 0 numa sessão E3 aberta.
 *
 * Responsabilidades:
 * - conferir, antes de alocar e do Engram, que o artefato da entrada GDN existe e tem a forma do modelo compilado;
 * - manter uma SessaoE3 persistente por serve, com o plano de comandos acrescentado no cabeçalho de cada requisição;
 * - vincular cada bloco ou chamada M8B à próxima posição do plano e recusar qualquer outra ordem;
 * - executar a projeção dividida GPU/NPU e comprovar o consumo antes de avançar;
 * - fechar a sessão ou retê-la com os donos vivos, sem liberar recurso de usuário não comprovado.
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Um comando E3 por bloco de 2048 linhas. A divisão de canais é a do modelo (N_FAIXA_GPU_E3 na GPU, o resto na
 *   NPU). Falha invalida o plug; não há retorno silencioso ao caminho GPU.
 */
#pragma once
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "../npu_e3/soma_densa_e3.hip.h"
#include "../dimensoes_modelo.h"
#include "plug_prefill_e3.h"

namespace megakernel::prefill_grande::npu {

namespace e3 = ::cadeia_NPU_E3;

/** @llmdoc Bytes que o host reserva na sessão HIP (mk_alocar) para a palavra de erro E3, alinhados a 256. */
inline constexpr size_t BYTES_RESERVA_E3 = 256;

/**
 * Confere o artefato da entrada GDN sem tocar dispositivos, para o host recusar antes de alocar e do Engram.
 * @param diretorio pasta dos artefatos .e3
 * @return size_t bytes dos BOs XRT que a montagem vai adquirir
 * @throws std::exception artefato ausente, ilegível ou de outra forma
 * @llmdoc Lê os metadados e os binários inteiros; montar() lê de novo e conserva os bytes então lidos. Nenhum SHA-256
 *   ou versão declarada é comparado.
 */
inline size_t conferir_artefato_entrada_E3(const std::filesystem::path& diretorio) {
    const auto caminho = diretorio / e3::nome_metadados_entrada_E3();
    std::error_code erro;
    if (!std::filesystem::is_regular_file(caminho, erro))
        throw std::runtime_error("missing E3 artifacts: " + e3::nome_metadados_entrada_E3());
    const auto artefato = e3::carregar_artefato_E3(caminho);
    e3::exigir_forma_entrada_E3(artefato.forma);
    return e3::bytes_BO_E3(artefato.forma);
}

/**
 * Converte o estado do owner em texto de diagnóstico.
 * @param estado estado lógico E3
 * @return const char* nome estável
 * @llmdoc Só para mensagens; não decide liberação.
 */
inline const char* nome_estado_E3(e3::EstadoOperacaoE3 estado) noexcept {
    using E = e3::EstadoOperacaoE3;
    switch (estado) {
        case E::VAZIO: return "VAZIO"; case E::MONTAGEM: return "MONTAGEM";
        case E::PREPARO_GPU: return "PREPARO_GPU"; case E::PUBLICACAO_XRT: return "PUBLICACAO_XRT";
        case E::SUBMETENDO: return "SUBMETENDO"; case E::NPU_EM_VOO: return "NPU_EM_VOO";
        case E::PUBLICACAO_C: return "PUBLICACAO_C"; case E::CONSUMO_GPU: return "CONSUMO_GPU";
        case E::QUIESCENTE: return "QUIESCENTE"; case E::QUIESCENTE_COM_FALHA: return "QUIESCENTE_COM_FALHA";
        case E::INDETERMINADO: return "INDETERMINADO"; case E::LIBERANDO: return "LIBERANDO";
        case E::FALHA_LIBERACAO: return "FALHA_LIBERACAO";
    }
    return "DESCONHECIDO";
}

/**
 * Lança runtime_error aninhando a causa original da sessão, quando houver.
 * @param mensagem contexto do adaptador
 * @param causa primeira falha capturada pela sessão
 * @return não retorna
 * @throws std::runtime_error sempre, com std::nested_exception quando há causa
 * @llmdoc Preserva a exceção original para o CicloPrefill::erroOriginal.
 */
[[noreturn]] inline void lancar_com_causa_E3(const std::string& mensagem, std::exception_ptr causa) {
    if (causa) {
        try { std::rethrow_exception(causa); }
        catch (...) { std::throw_with_nested(std::runtime_error(mensagem)); }
    }
    throw std::runtime_error(mensagem);
}

/**
 * Plug concreto: uma SessaoE3 persistente por sessão de prefill, com trabalhador dedicado.
 * @llmdoc Serial, chamado só pelo fio despachante do executor. Construir → montar() antes do Engram → operações →
 *   encerrar() (ou destrutor). Falha comum: drenar() se INDETERMINADO não fatal, depois encerrar_sessao_E3; o plug fica
 *   inválido. INDETERMINADO fatal, dreno sem prova ou fechamento não DESTRUIDA: sessão retida (nunca destruída aqui),
 *   leases seguram o dono das alocações.
 */
class CoordenadorPrefillE3 final : public PlugPrefillE3 {
    std::vector<e3::DonoAlocacaoE3> alocacoes_;
    unsigned* erroE3_ = nullptr;
    e3::SessaoE3* sessao_ = nullptr;
    bool montada_ = false;
    bool invalida_ = false;
    bool retida_ = false;
    uint32_t blocosConcluidos_ = 0;    ///< blocos concluídos na sessão (= identidade_comando da SessaoE3)
    uint32_t blocosVinculados_ = 0;    ///< blocos do vínculo atual ainda sem execução
    uint32_t requisicaoAtual_ = 0;     ///< ordinal da requisição, avançado só no fim
    uint32_t inicioRequisicao_ = 0;    ///< blocosConcluidos_ no começo da requisição atual
    std::optional<e3::TerminoSessaoE3> ultimoTermino_;  ///< diagnóstico copiado antes de esvaziar a capacidade
    std::shared_ptr<e3::AdmissaoNormalEntradaE3> admissaoSessao_;  ///< capacidade ampliável por requisição
    std::optional<uint32_t> prefixoSessao_;  ///< blocos M2048 da requisição aberta na sessão (0 = só GPU)
    uint32_t baseSessao_ = 0;  ///< posição do primeiro bloco NPU da requisição aberta (prefixo reaproveitado)

    /** Fecha o trabalhador e a sessão; marca retenção se não destruir.
     * @return void
     * @llmdoc noexcept: encerrar_sessao_E3 só lança com ponteiro nulo (excluído). */
    void fechar_sessao() noexcept {
        invalida_ = true;
        if (!sessao_) return;
        if (!sessao_->encerrar_trabalhador()) { reter(); return; }
        try {
            ultimoTermino_ = e3::encerrar_sessao_E3(sessao_);
            if (ultimoTermino_->desfecho != e3::DesfechoFechamentoE3::DESTRUIDA) reter();
        } catch (...) {
            reter();
        }
    }

    /** Transfere a sessão que não terminou ao dono persistente do HOST (RegistroRetencaoE3).
     * @return void
     * @llmdoc O registro (nunca destruído) passa a possuí-la. Se a transferência for recusada (trabalhador com operação
     *   não aguardada), sessao_ continua no plug, que nunca a destrói. Retenção não é sucesso. */
    void reter() noexcept {
        retida_ = true;
        if (!sessao_) return;
        try { e3::registro_retencao_E3().reter(sessao_); }
        catch (...) { /* sessao_ fica no plug; o destrutor tenta de novo e nunca a solta */ }
    }

    /** Trata um estado não QUIESCENTE de operação ou montagem e lança.
     * @param estado estado devolvido pela sessão
     * @param contexto rótulo da operação
     * @return não retorna
     * @throws std::runtime_error sempre, aninhando obter_resultado().falha
     * @llmdoc INDETERMINADO não fatal → um drenar() explícito; QUIESCENTE_COM_FALHA → fechar. INDETERMINADO fatal ou que
     *   segue INDETERMINADO → reter. A operação não é repetida. */
    [[noreturn]] void falhar(e3::EstadoOperacaoE3 estado, const std::string& contexto) {
        invalida_ = true;
        const bool fatal = sessao_->obter_falha_fatal();
        if (estado == e3::EstadoOperacaoE3::INDETERMINADO && !fatal) estado = sessao_->drenar();
        const e3::ResultadoOperacaoE3 resultado = sessao_->obter_resultado();
        if (estado == e3::EstadoOperacaoE3::QUIESCENTE_COM_FALHA) fechar_sessao();
        else reter();
        lancar_com_causa_E3(contexto + " state " + nome_estado_E3(estado) + (fatal ? " (fatal)" : "") +
                            (retida_ ? ": E3 session retained, arena and weights cannot be released" : ": E3 session closed"),
                            resultado.falha);
    }

    /** Confere que os próximos blocos são os seguintes do plano da requisição aberta.
     * @param blocos blocos de 2048 linhas a vincular
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument requisição fechada, vínculo pendente, posição ou total fora do plano
     * @llmdoc Só metadados. A posição conta a partir da base da requisição. */
    void exigir_proximos(uint32_t blocos, int64_t posicao) const {
        if (!prefixoSessao_) throw std::invalid_argument("E3 input without an open request in the session");
        const uint32_t feitos = blocosConcluidos_ - inicioRequisicao_;
        if (invalida_ || retida_ || blocosVinculados_ || !blocos || blocos > *prefixoSessao_ - feitos ||
            posicao != int64_t(baseSessao_) + int64_t(feitos) * e3::LINHAS_BLOCO_E3)
            throw std::invalid_argument("E3 input outside the next position of the finite M2048 plan");
    }

    /** Vincula os próximos blocos à requisição aberta.
     * @param requisicao ordinal da requisição
     * @param blocos blocos de 2048 linhas
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument identidade ou sequência não admitida
     * @llmdoc executar_densa consome um por chamada. */
    void vincular(uint64_t requisicao, uint32_t blocos, int64_t posicao) {
        exigir_proximos(blocos, posicao);
        if (requisicao != requisicaoAtual_)
            throw std::invalid_argument("E3 input outside the expected request identity");
        blocosVinculados_ = blocos;
    }

    /** Diz se a sessão aceita abrir, cancelar ou concluir a requisição dada.
     * @param requisicao ordinal da requisição
     * @return bool sessão montada e válida, sem vínculo pendente, no ordinal atual
     * @llmdoc Só leitura. */
    bool entre_blocos(uint64_t requisicao) const noexcept {
        return sessao_ && montada_ && !invalida_ && !retida_ && !blocosVinculados_ && requisicao == requisicaoAtual_;
    }

public:
    /**
     * Cria o plug e a capacidade da sessão E3, sem montar.
     * @param diretorio pasta dos artefatos .e3
     * @param peso banco INT8 da entrada GDN da camada 0, já na GPU
     * @param alocacoes donos fortes da arena, da reserva E3 e dos bancos de pesos
     * @param reserva início da reserva E3 do host (BYTES_RESERVA_E3), alinhado a 256
     * @throws std::exception artefato, alocações ou reserva inválidos
     * @llmdoc O plug não aloca memória HIP; os BOs XRT nascem em montar(). A capacidade nasce com zero comandos.
     */
    CoordenadorPrefillE3(const std::filesystem::path& diretorio, const int8_t* peso,
                         std::vector<e3::DonoAlocacaoE3> alocacoes, void* reserva)
        : alocacoes_(std::move(alocacoes)), erroE3_(static_cast<unsigned*>(reserva)) {
        (void)conferir_artefato_entrada_E3(diretorio);
        if (!peso || !reserva || reinterpret_cast<uintptr_t>(reserva) % 256)
            throw std::invalid_argument("host E3 reservation or B weights missing or misaligned");
        (void)e3::arrendar_regiao_E3(alocacoes_, reserva, BYTES_RESERVA_E3);  // exige dono declarado; lease descartado
        admissaoSessao_.reset(new e3::AdmissaoNormalEntradaE3(alocacoes_));
        sessao_ = e3::SessaoE3::criar(diretorio, peso, admissaoSessao_);
    }

    CoordenadorPrefillE3(const CoordenadorPrefillE3&) = delete;
    CoordenadorPrefillE3& operator=(const CoordenadorPrefillE3&) = delete;

    /**
     * Monta a sessão uma vez e inicia o trabalhador dedicado.
     * @return void
     * @throws std::runtime_error montagem falhou (sessão fechada ou retida)
     * @throws std::exception falha ao iniciar o trabalhador
     * @llmdoc Chamado pelo host antes do Engram: device, xclbin, contexto, instruções, BOs e o preparo de B.
     */
    void montar() {
        if (!sessao_ || montada_ || invalida_) throw std::logic_error("E3 assembly repeated or without session");
        const auto estado = sessao_->montar();
        if (estado != e3::EstadoOperacaoE3::QUIESCENTE) falhar(estado, "E3 assembly");
        sessao_->iniciar_trabalhador();
        montada_ = true;
    }

    /**
     * Fecha trabalhador e sessão no fim do serve.
     * @return bool true quando a sessão foi destruída (ou nunca existiu)
     * @llmdoc false = sessão retida (no RegistroRetencaoE3 do HOST ou, se a transferência foi recusada, no plug); os
     *   leases seguram h.dono.
     */
    bool encerrar() noexcept {
        if (sessao_ && !retida_) fechar_sessao();
        return !sessao_ && !retida_;
    }

    /** Fecha a sessão normal; a que não termina vai ao registro persistente do HOST.
     * @return void
     * @llmdoc Nunca descarta retenção: encerrar() → se sobrar sessão, reter(). */
    ~CoordenadorPrefillE3() override {
        if (!encerrar() && sessao_) reter();
    }

    /** @copydoc PlugPrefillE3::usa_NPU
     * @param camada índice da camada
     * @return bool verdadeiro só na camada 0
     * @llmdoc A projeção cedida é a entrada GDN da camada 0. */
    bool usa_NPU(uint32_t camada) const noexcept override { return camada == 0; }

    /** @copydoc PlugPrefillE3::validar_forma
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument bloco fora do plano finito ou M diferente de 2048
     * @llmdoc Chamado antes da abertura e da zeragem no HOST. */
    void validar_forma(uint32_t linhas, int64_t posicao) const override {
        if (linhas != uint32_t(e3::LINHAS_BLOCO_E3))
            throw std::invalid_argument("E3 GDN input requires a full M2048 block");
        exigir_proximos(1, posicao);
    }

    /** @copydoc PlugPrefillE3::validar_sequencia_M8B
     * @param subblocosCheios sub-blocos de 2048 linhas
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument sequência fora do plano
     * @llmdoc Só metadados. */
    void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const override {
        exigir_proximos(subblocosCheios, posicao);
    }

    /** @copydoc PlugPrefillE3::iniciar_bloco
     * @param requisicao ordinal da requisição
     * @param linhas M real do bloco
     * @param posicao posição absoluta
     * @return void
     * @throws std::invalid_argument identidade, forma ou sequência não admitida
     * @llmdoc Vincula um bloco. */
    void iniciar_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) override {
        validar_forma(linhas, posicao);
        vincular(requisicao, 1, posicao);
    }

    /** @copydoc PlugPrefillE3::iniciar_chamada_M8B
     * @param requisicao ordinal da requisição
     * @param subblocosCheios sub-blocos de 2048 linhas
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::invalid_argument identidade ou sequência não admitida
     * @llmdoc Vincula todos os sub-blocos cheios da chamada. */
    void iniciar_chamada_M8B(uint64_t requisicao, uint32_t subblocosCheios, int64_t posicao) override {
        vincular(requisicao, subblocosCheios, posicao);
    }

    /** Ordinal da requisição atual. @return uint64_t @llmdoc Avança em concluir_requisicao_sessao. */
    uint64_t requisicao_atual() const noexcept { return requisicaoAtual_; }

    /**
     * Abre uma requisição e acrescenta os blocos dela à capacidade.
     * @param requisicao ordinal esperado
     * @param tokensPrompt fim do prefixo que a NPU pode receber
     * @param base prefixo reaproveitado, múltiplo de 16 abaixo do fim
     * @return void
     * @throws std::logic_error fora de ordem ou com plano pendente
     * @throws std::invalid_argument prompt vazio ou base inválida
     * @llmdoc Os blocos de 2048 são contados da base. Prompt com menos de 2048 tokens novos abre com prefixo zero: tudo na GPU.
     */
    void abrir_requisicao_sessao(uint64_t requisicao, uint32_t tokensPrompt, uint32_t base) {
        if (!entre_blocos(requisicao) || prefixoSessao_ || blocosConcluidos_ != inicioRequisicao_ ||
            blocosConcluidos_ != admissaoSessao_->obter_comandos_previstos())
            throw std::logic_error("E3 request opening outside the open session or with a pending plan");
        constexpr uint32_t LINHAS = uint32_t(e3::LINHAS_BLOCO_E3);
        if (!tokensPrompt) throw std::invalid_argument("E3 session request without prompt");
        if (base % 16 || base >= tokensPrompt)
            throw std::invalid_argument("E3 session request base not a multiple of 16 below the prompt");
        const uint32_t prefixo = (tokensPrompt - base) / LINHAS;
        if (prefixo) admissaoSessao_->ampliar_sessao(prefixo);
        prefixoSessao_ = prefixo;
        baseSessao_ = base;
    }

    /**
     * Desfaz a abertura de uma requisição sem nenhum bloco executado.
     * @param requisicao ordinal da requisição aberta
     * @return void
     * @throws std::logic_error bloco vinculado ou comando já submetido
     * @llmdoc Devolve à capacidade os blocos do cabeçalho; o ordinal não avança.
     */
    void cancelar_requisicao_sessao(uint64_t requisicao) {
        if (!entre_blocos(requisicao) || !prefixoSessao_ || blocosConcluidos_ != inicioRequisicao_ ||
            sessao_->obter_resultado().identidade_comando != blocosConcluidos_)
            throw std::logic_error("E3 cancellation of a session request with a started block or submitted command");
        if (*prefixoSessao_) admissaoSessao_->recolher_sessao(*prefixoSessao_);
        prefixoSessao_.reset();
        baseSessao_ = 0;
    }

    /**
     * Conclui a requisição aberta depois de comprovar o consumo do prefixo inteiro.
     * @param requisicao ordinal da requisição aberta
     * @return void
     * @throws std::logic_error prefixo não consumido ou sem quiescência comprovada
     * @llmdoc Publica `RESULTADO NPU REQUISICAO` e avança o ordinal.
     */
    void concluir_requisicao_sessao(uint64_t requisicao) {
        if (!entre_blocos(requisicao) || !prefixoSessao_)
            throw std::logic_error("E3 end outside the session's open request");
        if (blocosConcluidos_ != inicioRequisicao_ + *prefixoSessao_ ||
            blocosConcluidos_ != admissaoSessao_->obter_comandos_previstos())
            throw std::logic_error("E3 end with the session request prefix not consumed");
        if (*prefixoSessao_) {
            const auto resultado = sessao_->obter_resultado();
            if (resultado.estado != e3::EstadoOperacaoE3::QUIESCENTE || resultado.estado_ERT != ERT_CMD_STATE_COMPLETED ||
                resultado.identidade_comando != blocosConcluidos_ || resultado.comandos_consumidos != blocosConcluidos_ ||
                resultado.falha || resultado.falha_diagnostico || !sessao_->trabalhador_ocioso())
                throw std::logic_error("session E3 end without consumed plan and proven quiescence");
        }
        std::fprintf(stderr, "RESULTADO NPU REQUISICAO requisicao=%llu comandos_requisicao=%u comandos_consumidos=%u base=%u sincronizacoes_B=%llu estado=QUIESCENTE contexto_vivo=sim BOs_reusados=sim fechamento=adiado_ao_fim_sessao\n",
            (unsigned long long)requisicao, *prefixoSessao_, blocosConcluidos_, baseSessao_,
            (unsigned long long)sessao_->obter_sincronizacoes_B());
        std::fflush(stderr);
        inicioRequisicao_ = blocosConcluidos_;
        ++requisicaoAtual_;
        prefixoSessao_.reset();
        baseSessao_ = 0;
    }

    /** Confere, no fim do serve, que nada ficou aberto.
     * @return void
     * @throws std::logic_error requisição ou comando pendente
     * @llmdoc Só leitura. */
    void conferir_sessao_consumida() const {
        if (prefixoSessao_ || blocosVinculados_ || invalida_ || retida_ ||
            blocosConcluidos_ != admissaoSessao_->obter_comandos_previstos())
            throw std::logic_error("open E3 session closed with pending request or command");
    }

    /** @copydoc PlugPrefillE3::capacidades_retidas
     * @return size_t 1 quando a sessão não pode ser destruída
     * @llmdoc Diferente de zero: arena e pesos cedidos não podem ser liberados. */
    size_t capacidades_retidas() const noexcept override { return retida_ ? 1 : 0; }

    /** Último fechamento, sem tocar uma capacidade já destruída.
     * @return std::optional<e3::TerminoSessaoE3> ausente antes de fechar
     * @llmdoc Uso serial pelo dono HOST. */
    std::optional<e3::TerminoSessaoE3> obter_ultimo_termino() const { return ultimoTermino_; }

    /** Informa capacidade ainda viva, mesmo quando a transferência foi recusada.
     * @return bool sessão local ou retida no registro
     * @llmdoc O HOST mantém o coordenador forte desde antes da montagem até DESTRUIDA. */
    bool possui_sessao() const noexcept { return sessao_ || retida_; }

    /** @copydoc PlugPrefillE3::executar_densa
     * @param camada índice da camada, sempre 0
     * @param dados descritor F3 do caminho GPU, modo F32 com peso INT8
     * @param fluxo stream do executor
     * @param aposSubmissao ação HOST opcional, executada uma vez entre a submissão e a espera
     * @return void
     * @throws std::invalid_argument projeção incompatível
     * @throws std::exception HIP, XRT, falha, retenção ou falha da ação HOST (relançada após a espera)
     * @llmdoc COMPLETED, FROM_DEVICE e consumo HIP são comprovados na sessão antes de avançar o ordinal. A ação não toca
     *   regiões cedidas; falha dela invalida a sessão sem comando em voo. */
    void executar_densa(uint32_t camada, const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao) override {
        if (!sessao_ || !montada_ || invalida_ || retida_)
            throw std::logic_error("E3 plug without a valid assembled session: invalid prefill session");
        if (!usa_NPU(camada)) throw std::logic_error("prefill operator not handed to E3 by the recipe");
        e3::exigir_dados_entrada_E3(dados);
        if (!blocosVinculados_)
            throw std::logic_error("E3 dense without block or M8B call bound to the finite plan");
        if (!sessao_->trabalhador_ocioso())
            throw std::logic_error("persistent E3 worker is not idle before submission");
        auto leases = e3::montar_leases_densa_E3(alocacoes_, dados, erroE3_);
        auto estado = e3::submeter_soma_densa_E3(*sessao_, fluxo, dados, erroE3_, std::move(leases));
        std::exception_ptr falhaAcao;
        if (aposSubmissao && *aposSubmissao) {
            try { std::exchange(*aposSubmissao, nullptr)(); }
            catch (...) { falhaAcao = std::current_exception(); }
        }
        if (estado == e3::EstadoOperacaoE3::SUBMETENDO) estado = sessao_->aguardar_operacao(fluxo);
        if (estado != e3::EstadoOperacaoE3::QUIESCENTE) falhar(estado, "E3 dense layer 0");
        if (falhaAcao) {
            invalida_ = true;
            std::rethrow_exception(falhaAcao);
        }
        const auto resultado = sessao_->obter_resultado();
        if (resultado.identidade_comando != uint64_t(blocosConcluidos_) + 1 ||
            resultado.comandos_consumidos != resultado.identidade_comando ||
            resultado.estado_ERT != ERT_CMD_STATE_COMPLETED) {
            invalida_ = true;
            throw std::logic_error("E3 block without proven ordinal and consumer");
        }
        const uint32_t posicao = baseSessao_ + (blocosConcluidos_ - inicioRequisicao_) * uint32_t(e3::LINHAS_BLOCO_E3);
        std::fprintf(stderr, "RESULTADO NPU BLOCO camada=0 operador=entrada_GDN M=%d p=%u commandID=%llu estado_ERT=COMPLETED FROM_DEVICE=concluido consumidor_HIP=concluido trabalhador=persistente sincronizacoes_B=%llu comandos_previstos=%llu intervencao_multibloco=1\n",
            e3::LINHAS_BLOCO_E3, posicao, (unsigned long long)resultado.identidade_comando,
            (unsigned long long)resultado.sincronizacoes_B, (unsigned long long)resultado.comandos_previstos);
        std::fprintf(stderr, "NPU sessao request=%u p=%u M=%d layer=0 operator=entrada_GDN commandID=%llu\n",
            requisicaoAtual_, posicao, e3::LINHAS_BLOCO_E3, (unsigned long long)resultado.identidade_comando);
        std::fflush(stderr);
        ++blocosConcluidos_;
        --blocosVinculados_;
    }
};

}  // namespace megakernel::prefill_grande::npu
