/**
 * Dono de integração HIP do prefill grande com a sessão real do serve.
 *
 * Responsabilidades:
 * - usar arena e eventos previamente reservados antes do Engram;
 * - ligar pesos e estados existentes sem criar estados substitutos, uma vez na carga, e só refazer os controles GDN em
 *   cada bloco;
 * - publicar controles/contexto após sucesso e reter HC para o consumidor draft;
 * - começar a leitura das linhas Engram do bloco antes da ligação;
 * - copiar os tokens de uma área HOST fixada, executar na camada 0 a zeragem da abertura que o laço adiou e copiar o
 *   resíduo do estacionamento sem cerca do HOST;
 * - omitir norma_final/HC_final/lm_head nos blocos intermediários (pularCabeca = true) devolvendo argmax = -1;
 * - com `logprobs` na requisição, ler os logits da última linha e montar o campo das log-probabilidades da resposta;
 * - aceitar uma linha com o prefixo inteiro do prefill grande (ou um pedaço dele na posição seguinte do mesmo KV), dizer
 *   ao laço onde ela se divide (parte M8B e resto), conferir a sequência NPU dos sub-blocos e chamar o executor M8B.
 *
 * @package megakernel.host_win
 * @llmdoc O objeto não possui a sessão; só aloca o banco de logits, no primeiro pedido com sorteio ou `logprobs`. O dono
 *   mantém Plano, manifestos, endereços, Engram e reservas vivos. Sem `logprobs` na requisição não há transporte de
 *   logits ao HOST.
 *   Com plug E3, cada bloco é vinculado à requisição e ao plano finito de posições
 *   antes de submeter a antecipação Engram; resíduo pendente impede novo bloco.
 *   O fim do lote confere ausência de resíduo sem fechar a sessão NPU intermediária.
 *   Bloco parcial (M≠2048, cauda do prompt) não pertence ao plano NPU: corre só
 *   na GPU pela mesma rota externa, sem vínculo, validação ou cessão do plug.
 */
#pragma once
#include <chrono>
#include <functional>
#include <memory>
#include <map>
#include <optional>
#include <utility>
#include "carimbo_parede_HOST.h"
#include "logprobs_host.h"
#include "marca_sequencia.h"
#include "modo_serve.h"
#include "ligacao_prefill_grande.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/prefill_grande/memoria_M8B.h"

namespace megakernel::host_win {

/**
 * Define a partição de atenção já usada pelo emissor estático395.
 * @param linhas quantidade real de tokens externos
 * @param contexto capacidade física do cache
 * @param blocosCabeca grade explicitamente escolhida na receita
 * @return ConfiguracaoPrefill sem fluxo, eventos ou preparo Engram
 * @throws std::runtime_error forma fora do contrato
 * @llmdoc tp=2/4/8/16 conforme emissor_w8a16_395::tiles_por_parte; partes=ceil(129/tp).
 *   Janela QSA de produção (JANELA_QSA_PRODUCAO); a arena é dimensionada por ela.
 */
inline prefill_grande::ConfiguracaoPrefill configurar_bloco_prefill_grande(
    uint32_t linhas, uint32_t contexto, uint32_t blocosCabeca) {
    prefill_grande::conferir_quantidade_prefill(linhas);
    const uint32_t tiles = linhas <= 4 ? 2 : linhas <= 16 ? 4 : linhas <= 32 ? 8 : 16;
    return {contexto, prefill_recorrencias::JANELA_QSA_PRODUCAO, (129 + tiles - 1) / tiles, tiles,
        blocosCabeca};
}

/**
 * Calcula o maior plano necessário às classes de forma admitidas pela reserva.
 * @param maximo maior bloco permitido pelo protocolo
 * @param contexto capacidade física do cache
 * @param blocosCabeca grade explícita da cabeça
 * @return uint64_t bytes alinhados da arena composta
 * @throws std::runtime_error capacidade inválida ou overflow
 * @llmdoc Até64 mantém os limites das quatro famílias antigos. Acima64 enumera
 *   todas as caudas e memoiza só essa conta inteira por receita na mesma thread,
 *   evitando assumir monotonicidade do novo empacotamento ou repetir na construção.
 *   Usa a última posição possível para cobrir QSA, não fator de overhead físico.
 */
inline uint64_t bytes_arena_prefill_grande(uint32_t maximo, uint32_t contexto, uint32_t blocosCabeca) {
    prefill_grande::conferir_quantidade_prefill(maximo);
    if (maximo > contexto) throw std::runtime_error("prefill larger than the reserved context");
    if(maximo>64) {
        // @llmdoc Maior capacidade exata de TODAS as caudas, não hipótese de monotonicidade do empacotador.
        struct ContaAnterior { uint32_t maximo,contexto,grade;uint64_t bytes;bool pronta; };
        static thread_local ContaAnterior anterior{};
        if(anterior.pronta && anterior.maximo==maximo && anterior.contexto==contexto && anterior.grade==blocosCabeca)
            return anterior.bytes;
        uint64_t maior=0;
        for(uint32_t M=1;M<=maximo;++M) {
            const auto c=configurar_bloco_prefill_grande(M,contexto,blocosCabeca);
            const auto contrato=prefill_recorrencias::montar_contrato_bloco(M,contexto-M,contexto,
                c.janela,c.partesAtencao,c.tilesPorParte);
            std::unique_ptr<prefill_grande::PlanoMemoriaPorFases> fases;
            const auto plano=prefill_grande::planejar_memoria_executor(contrato,contexto,blocosCabeca,fases);
            maior=std::max(maior,plano.bytes);
        }
        anterior={maximo,contexto,blocosCabeca,maior,true};
        return maior;
    }
    uint64_t bytes = 0;
    for (const uint32_t limite : {1u, 4u, 16u, 32u, 64u, maximo}) {
        const uint32_t m = std::min(limite, maximo);
        const auto c = configurar_bloco_prefill_grande(m, contexto, blocosCabeca);
        const auto contrato = prefill_recorrencias::montar_contrato_bloco(m, contexto - m, contexto,
            c.janela, c.partesAtencao, c.tilesPorParte);
        const auto plano = prefill_grande::planejar_memoria(m,
            prefill_grande::planejar_temporarios(contrato, blocosCabeca));
        bytes = std::max(bytes, plano.bytes);
    }
    return bytes;
}

/**
 * Calcula a arena que serve ao mesmo tempo os blocos legados e o executor M8B (prefill_M8B=sim).
 * @param maximoGrande maior bloco legado (prefill_grande, até 2048)
 * @param maximoM8B maior prefixo do prefill grande aceito numa linha
 * @param contexto capacidade física do cache
 * @param blocosCabeca grade explícita da cabeça
 * @return uint64_t bytes da maior das duas arenas
 * @throws std::runtime_error bloco legado acima de 2048, prefixo além do contexto ou as das contas nativas
 * @llmdoc Seção 5 do contrato M8B: max(bytes_arena_prefill_grande(legado), bytes_arena_prefill_M8B(prefixo)). As duas
 *   rotas nunca rodam ao mesmo tempo, então a mesma arena serve às duas.
 */
inline uint64_t bytes_arena_prefill_com_M8B(uint32_t maximoGrande, uint32_t maximoM8B, uint32_t contexto,
                                            uint32_t blocosCabeca) {
    if (maximoGrande > 2048 || maximoM8B > contexto)
        throw std::runtime_error("M8B arena requires a legacy block up to 2048 and a prefix within the context");
    return std::max(bytes_arena_prefill_grande(maximoGrande, contexto, blocosCabeca),
                    prefill_grande::bytes_arena_prefill_M8B(maximoM8B, contexto, blocosCabeca));
}

/** @llmdoc Dono HOST do ciclo; todas as alocações device continuam pertencendo à sessão. */
class ExecutorPrefillGrandeHIP final : public ExecutorPrefillGrandeServe {
    const Plano& plano_;
    const std::vector<Ligacao>& ligacoes_;
    const std::vector<uint64_t>& enderecos_;
    const engram::TabelaPLE& tabela_;
    engram::NivelQuente& quente_;
    uint64_t arena_, bytesArena_;
    uint32_t maximo_, contexto_, blocosCabeca_;
    prefill_grande::npu::PlugPrefillE3* plugE3_ = nullptr;  ///< não possuído; nulo mantém GPU declarado
    soma_cpu::AntecipacaoNgram auxiliar_;
    /// Ligação estática preparada na carga e reaproveitada entre blocos.
    bool ligacaoReaproveitada_ = false;
    CacheLigacaoPrefillGrande cacheLigacao_;  ///< ligação guardada; só usada com ligacaoReaproveitada_
    prefill_grande::CicloPrefill ciclo_{};
    prefill_grande::ResultadoPrefill resultado_{};
    uint32_t linhas_ = 0;
    /** @llmdoc Recursos da abertura do bloco 1 (área fixada de tokens, zeragem adiada e entrada multimodal). */
    int64_t* tokensFixados_ = nullptr;        ///< área HOST fixada da reserva, não possuída
    uint32_t capacidadeTokensFixados_ = 0;    ///< tokens que cabem em tokensFixados_
    uint32_t paginasPoolQSA_ = 0;             ///< total de páginas físicas do pool compartilhado QSA (0 = por vaga)
    bool kvCacheFp8_ = false;                 ///< verdadeiro quando `kv_cache=fp8` (OCP FP8 E4M3FN) está ativo no pool KV
    const float* yarnFreqDev_ = nullptr;      ///< 32 floats RoPE YaRN na GPU (nullptr = nativo δ = 0)
    float yarnMscale_ = 1.0f;                 ///< fator atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
    std::function<void()> zeragemAgendada_;   ///< zeragem da abertura adiada para depois da entrada da camada 0
    const prefill_grande::EntradaMultimodalPrefill* multimodal_ = nullptr;  ///< requisição aberta; nulo = texto puro
    GuardasNoBlocoServe* guardasNoBloco_ = nullptr;  ///< guardas do prefixo no meio do próximo executar; nulo = sem elas
    uint32_t maximoM8B_ = 0;                  ///< maior prefixo M8B aceito numa linha; 0 = só bloco base 2048
    uint16_t* tapsDFlash2Prefill_ = nullptr;  ///< buffer BF16 [<=2048, 5*H] para semear SWA-2048 do DFlash2 (nullptr = desligado)
    const OverlayDeltaE8M0Prefill* deltaE8M0_ = nullptr;  ///< overlay opcional de bancos comprimidos Delta-E8M0 da sessão
    megakernel::amostragem::ConfigAmostragemReq amostragem_{};  ///< amostragem ativa da vaga (`temperatura == 0` = greedy)
    float* logitsAmostragem_ = nullptr;  ///< scratch F32[VOCABULARIO] alocado sob demanda no primeiro pedido com `top_p`, `top_k` ou logprobs
    std::string campoLogprobs_;          ///< campo ` logprobs=...` da última chamada com cabeça (vazio sem o pedido)

    /**
     * FALHA-E3-DPU: publica no stderr a causa de um bloco que lançou, antes de qualquer retenção.
     * @param requisicao identidade da requisição do bloco (contador do laço da vaga no lote justaposto)
     * @param posicao posição inicial do bloco
     * @param tokens tokens da chamada (a linha M8B inteira na rota M8B)
     * @param falha exceção capturada no catch do executar
     * @return void
     * @throws Nenhuma: toda falha da própria publicação é engolida, para não substituir a causa que vai ser relançada
     * @llmdoc Uma linha `FALHA-PREFILL-HOST` com o carimbo de parede, a vaga (` seq=<s>` de marca_sequencia_stderr,
     *   só na thread de uma vaga do lote justaposto) e o what() da causa. Chamada como primeira coisa do
     *   catch: a FronteiraLotePrefill espera até o prazo dela e encerra o processo; sem isto a causa original não
     *   chega ao stderr do bloco. No lote a requisição é o contador de cada vaga e se repete entre vagas; a vaga desfaz a
     *   ambiguidade. Não chama HIP, não sincroniza, não libera nada e não muda a ordem do desenrolar.
     */
    void relatar_falha_bloco(uint64_t requisicao, int32_t posicao, size_t tokens, std::exception_ptr falha) const noexcept {
        try {
            std::string causa = "excecao_nao_padrao";
            try { if (falha) std::rethrow_exception(falha); }
            catch (const std::exception& erro) { causa = erro.what(); }
            catch (...) {}
            std::fprintf(stderr, "FALHA-PREFILL-HOST requisicao=%llu posicao=%d tokens=%zu %s erro=\"%s\"%s\n",
                (unsigned long long)requisicao, posicao, tokens, carimbo_parede_HOST().c_str(),
                causa.c_str(), marca_sequencia_stderr());
            std::fflush(stderr);
        } catch (...) {}
    }

public:
    /**
     * Liga somente recursos previamente reservados e o auxiliar CPU real.
     * @param plano pesos carregados e vivos
     * @param ligacoes manifesto alvo M1
     * @param enderecos endereços reais do mesmo manifesto
     * @param tabela tabela PLE aberta
     * @param quente cache Engram exclusivo
     * @param arena banco previamente reservado
     * @param bytesArena capacidade real
     * @param maximo maior bloco da receita
     * @param contexto capacidade física
     * @param blocosCabeca grade explícita
     * @param EOS token de contexto inicial da PLE
     * @return executor pronto sem executar a cadeia
     * @throws std::runtime_error reserva, configuração ou inicialização do worker recusada
     * @llmdoc Não aloca estados, pesos ou arena depois de dimensionar o Engram.
     */
    ExecutorPrefillGrandeHIP(const Plano& plano, const std::vector<Ligacao>& ligacoes,
        const std::vector<uint64_t>& enderecos, const engram::TabelaPLE& tabela, engram::NivelQuente& quente,
        uint64_t arena, uint64_t bytesArena, uint32_t maximo, uint32_t contexto,
        uint32_t blocosCabeca, int64_t EOS)
        : plano_(plano), ligacoes_(ligacoes), enderecos_(enderecos), tabela_(tabela), quente_(quente),
          arena_(arena), bytesArena_(bytesArena), maximo_(maximo), contexto_(contexto),
          blocosCabeca_(blocosCabeca),
          auxiliar_(tabela.constantes(), EOS) {
        if (!arena || arena % 256 || bytesArena < bytes_arena_prefill_grande(maximo, contexto, blocosCabeca))
            throw std::runtime_error("incomplete real reservation of the large prefill");
    }

    /** Libera o banco de logits alocado sob demanda. @llmdoc Os demais recursos pertencem à sessão. */
    ~ExecutorPrefillGrandeHIP() override {
        if (logitsAmostragem_) {
            (void)hipFree(logitsAmostragem_);
            logitsAmostragem_ = nullptr;
        }
    }

    /** @copydoc ExecutorPrefillGrandeServe::definir_amostragem */
    void definir_amostragem(const megakernel::amostragem::ConfigAmostragemReq& cfg) noexcept override {
        campoLogprobs_.clear();
        amostragem_ = cfg;
    }

    /** @copydoc ExecutorPrefillGrandeServe::campo_logprobs */
    const std::string& campo_logprobs() const noexcept override { return campoLogprobs_; }

    /**
     * Registra o plug E3 antes do primeiro bloco externo.
     * @param plug ponteiro não possuído cuja vida é maior que a deste executor
     * @return void
     * @throws std::runtime_error tentativa de substituir plug registrado
     * @llmdoc O dono HOST conserva coordenador/contexto; nulo declara o caminho GPU.
     */
    void registrar_plug_E3(prefill_grande::npu::PlugPrefillE3* plug) {
        if(plugE3_) throw std::runtime_error("prefill E3 plug already registered");
        plugE3_=plug;
    }

    /**
     * Liga a cópia dos tokens a partir de uma área HOST fixada.
     * @param area palavras I64 fixadas por hipHostMalloc antes do Engram, possuídas pelo dono da reserva
     * @param capacidade tokens que cabem na área, pelo menos a capacidade do executor
     * @return void
     * @throws std::runtime_error área ausente, pequena demais ou já ligada
     * @llmdoc Não aloca. O executar repassa a área a ConfiguracaoPrefill::tokensFixados; o nativo copia o pedido
     *   para ela e faz o H2D dela, sem a espera do fluxo que a origem paginável impõe.
     */
    void configurar_tokens_fixados(int64_t* area, uint32_t capacidade) {
        if (tokensFixados_ || !area || capacidade < this->capacidade())
            throw std::runtime_error("pinned token area missing, smaller than the reservation or already bound");
        tokensFixados_ = area; capacidadeTokensFixados_ = capacidade;
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::agendar_zeragem_abertura
     * @param zeragem função do laço que enfileira a zeragem dos estados da requisição no fluxo nulo
     * @return void
     * @throws std::runtime_error função vazia ou outra zeragem ainda agendada
     * @llmdoc Guarda a função para o próximo executar, que a passa ao nativo pela ConfiguracaoPrefill::zeragemAdiada.
     */
    void agendar_zeragem_abertura(std::function<void()> zeragem) override {
        if (!zeragem || zeragemAgendada_)
            throw std::runtime_error("opening zeroing empty or already scheduled in the large prefill");
        zeragemAgendada_ = std::move(zeragem);
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::definir_multimodal
     * @llmdoc Só guarda o ponteiro; o executar o confere contra a chamada (chamada_usa_multimodal) antes de qualquer
     *   trabalho e o passa ao nativo pela ConfiguracaoPrefill::multimodal.
     */
    void definir_multimodal(const prefill_grande::EntradaMultimodalPrefill* multimodal) override {
        multimodal_ = multimodal;
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::definir_guarda_no_bloco
     * @throws std::runtime_error pedido vazio, sem banco ou com outro ainda por consumir
     * @llmdoc Só guarda o ponteiro; o executar seguinte o consome e confere a posição contra a partição M8B.
     */
    void definir_guarda_no_bloco(GuardasNoBlocoServe* guardas) override {
        if (!guardas || !guardas->fim.linhas || !guardas->banco || guardasNoBloco_)
            throw std::runtime_error("prefix guard inside a line empty or already requested");
        guardasNoBloco_ = guardas;
    }

    /**
     * Registra o buffer device BF16 `[<= 2048, 5*H]` para capturar os 5 taps HC da cauda do prefill para o DFlash2.
     *
     * @param taps_prefill_dev ponteiro device alocado pelo `ExecutorDFlash2HIP` (`nullptr` desliga)
     * @return void
     * @llmdoc Zero custo quando `nullptr`; ativo apenas na vaga 0 quando `dflash2_pesos` é fornecido.
     */
    void configurar_taps_dflash2(uint16_t* taps_prefill_dev) noexcept {
        tapsDFlash2Prefill_ = taps_prefill_dev;
    }

    /**
     * Vincula o overlay opcional de escalas comprimidas Delta-E8M0 (e atualiza o cache de ligação se já preparado).
     *
     * @param overlay ponteiro estável da sessão (`nullptr` desativa)
     * @return void
     * @llmdoc Chamado na inicialização da sessão quando `mxfp4_delta_e8m0=sim`. Se `ligacaoReaproveitada_` já estiver
     *   ativa, aplica imediatamente o overlay ao modelo cacheado e atualiza a chave `cacheLigacao_.deltaE8M0`.
     */
    void configurar_delta_e8m0(const OverlayDeltaE8M0Prefill* overlay) {
        deltaE8M0_ = overlay;
        if (ligacaoReaproveitada_ && cacheLigacao_.valida && overlay) {
            aplicar_overlay_delta_e8m0_prefill(cacheLigacao_.ligacao.modelo, *overlay);
            cacheLigacao_.deltaE8M0 = overlay;
        } else if (ligacaoReaproveitada_) {
            cacheLigacao_.valida = false;
        }
    }

    /**
     * Configura o total de páginas físicas e o formato (BF16/FP8) do pool compartilhado QSA (Fases 3/4).
     * @param totalPaginas quantidade de páginas físicas no pool compartilhado (0 = legado por vaga)
     * @param kvFp8 verdadeiro quando o modo opt-in `kv_cache=fp8` (OCP FP8 E4M3FN) está ativo
     * @return void
     * @throws std::invalid_argument se `kvFp8` for verdadeiro com `totalPaginas == 0`
     * @throws std::runtime_error se chamado após `preparar_ligacao_reaproveitada` ou com a sessão ocupada/invalidada
     * @llmdoc Chamado na subida de `servir_lote_justaposto` antes de `preparar_ligacao_reaproveitada`.
     */
    void configurar_pool_paginas_qsa(uint32_t totalPaginas, bool kvFp8 = false) {
        if (kvFp8 && totalPaginas == 0u)
            throw std::invalid_argument("configurar_pool_paginas_qsa: kv_cache=fp8 requires totalPaginas > 0");
        if (ligacaoReaproveitada_ || ciclo_.invalidada || ciclo_.controlesPendentes || ciclo_.residuoPendente)
            throw std::runtime_error("configurar_pool_paginas_qsa must be called before preparar_ligacao_reaproveitada");
        paginasPoolQSA_ = totalPaginas;
        kvCacheFp8_ = kvFp8;
    }

    /**
     * Configura frequências e fator de atenção YaRN opt-in nas camadas QSA do prefill grande.
     * @param freqDev ponteiro GPU para 32 floats YaRN (`nullptr` mantém frequências nativas)
     * @param mscale fator `mscale` em cos/sin rotacionados (`1.0f` mantém caminho nativo `δ = 0`)
     * @return void
     */
    void configurar_yarn(const float* freqDev, float mscale) noexcept {
        yarnFreqDev_ = freqDev;
        yarnMscale_ = mscale;
        if (ligacaoReaproveitada_ && cacheLigacao_.valida) {
            aplicar_yarn_prefill(cacheLigacao_.ligacao.modelo, yarnFreqDev_, yarnMscale_);
        }
    }

    /**
     * Liga a ligação reaproveitada (prefill_ligacao=reaproveitada) e já faz a ligação estática, fora do TTFT.
     * @param controles controles com a forma dos da sessão (mesmos buffers `.gdn.controle` e o CAP do programa);
     *   seus valores não são guardados, porque cada bloco refaz os controles a partir dos controles vivos
     * @param paginas tabela de páginas que o laço passará aos blocos (identidade do contexto máximo)
     * @return void
     * @throws std::runtime_error opção já ligada, sessão do prefill ocupada ou os de ligar_com_cache_prefill_grande
     * @llmdoc Chamada na carga, antes do pronto e antes do primeiro bloco: a ligação completa (pesos, 277 estados,
     *   isolamento, inventário e conferência contra a arena), que media 4,2 a 11,5 ms por bloco na fase
     *   ligacao_admissao da tomada 1131, sai das fronteiras entre blocos. Nenhuma API HIP, leitura de dispositivo
     *   ou lançamento. Cada executar passa o cache a executar_prefill_ligado, que reaproveita a ligação se Plano,
     *   formas, capacidade, páginas e arena forem os mesmos, e religa por inteiro se não forem. Sem esta chamada o
     *   executor liga cada bloco por inteiro, como antes. A linha `prefill_grande ligacao=reaproveitada` registra
     *   a parede da preparação.
     */
    void preparar_ligacao_reaproveitada(ControlesGDN& controles, const std::vector<int32_t>& paginas) {
        if (ligacaoReaproveitada_ || ciclo_.invalidada || ciclo_.controlesPendentes || ciclo_.residuoPendente)
            throw std::runtime_error("reused binding already bound or prefill session busy");
        const std::vector<ProgramaPrefillCompartilhado> programas{{ligacoes_, enderecos_, controles}};
        const auto inicio = std::chrono::steady_clock::now();
        LigacaoPrefillGrande ligacao;
        if (ligar_com_cache_prefill_grande(ligacao, cacheLigacao_, plano_, programas, contexto_, paginas,
                                           arena_, bytesArena_, deltaE8M0_, paginasPoolQSA_, kvCacheFp8_))
            throw std::runtime_error("reused binding prepared over an already filled cache");
        ligacaoReaproveitada_ = true;
        std::fprintf(stderr, "prefill_grande binding=reused prepared=yes states=%zu pages=%zu wall_ms=%.6f\n",
            ligacao.estados.size(), paginas.size(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inicio).count());
    }

    /**
     * Liga a rota M8B: linhas maiores que o bloco legado vão ao executar_prefill_M8B.
     * @param maximoM8B maior prefixo do prefill grande aceito numa linha, acima do bloco legado
     * @return void
     * @throws std::runtime_error rota já ligada, bloco legado diferente de 2048, prefixo fora do contexto, arena
     *   menor que a do contrato M8B
     * @llmdoc Chamada na carga, antes do primeiro bloco e antes de configurar_tokens_fixados (a área fixada passa a
     *   precisar de capacidade() tokens).
     */
    void configurar_M8B(uint32_t maximoM8B) {
        if (maximoM8B_ || maximo_ != 2048 || maximoM8B <= maximo_ || maximoM8B > contexto_ || tokensFixados_ ||
            bytesArena_ < bytes_arena_prefill_com_M8B(maximo_, maximoM8B, contexto_, blocosCabeca_))
            throw std::runtime_error("M8B route repeated, without a legacy 2048 block, outside the context or with a smaller arena");
        maximoM8B_ = maximoM8B;
        std::fprintf(stderr, "prefill_grande M8B on max=%u block_legacy=%u arena_bytes=%llu\n",
                     maximoM8B_, maximo_, (unsigned long long)bytesArena_);
    }

    /**
     * Confere uma linha acima do bloco legado: a parte M8B e o resto que vai ao bloco legado.
     * @param linhas tokens da linha (prefixo do prefill grande) ou da chamada M8B
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::runtime_error linha acima do prefixo reservado, fora do contexto ou com partição inválida
     * @throws std::exception sequência de sub-blocos fora do plano NPU declarado
     * @llmdoc particionar_prefill_M8B decide a partição (seção 2 do contrato). Com parte M8B acima de 2048, o plug
     *   confere de uma vez os sub-blocos de 2048 que o executor nativo vai ceder; com parte de 2048 (prefixo de 2049
     *   a 2112), ela é um bloco legado e passa pela validação de hoje. O resto, até 64 tokens, nunca usa a NPU.
     */
    void validar_linha_M8B(uint32_t linhas, int64_t posicao) const {
        if (linhas > maximoM8B_ || posicao < 0 || posicao >= contexto_ || int64_t(linhas) > int64_t(contexto_) - posicao)
            throw std::runtime_error("prefill M8B: line above the reserved prefix or the context");
        const auto particao = prefill_grande::particionar_prefill_M8B(linhas);
        if (particao.tokens + particao.resto != linhas || particao.tokens < 2048 || particao.resto > maximo_ ||
            particao.subblocos != (particao.tokens + 2047) / 2048)
            throw std::runtime_error("prefill M8B: prefix partition outside the contract");
        if (particao.tokens == 2048) validar_forma(2048, posicao);
        else if (plugE3_) plugE3_->validar_sequencia_M8B(particao.tokens / 2048, posicao);
    }

    /**
     * Confere uma linha com a guarda do prefixo no meio.
     * @param particao partição da linha na guarda (particionar_na_guarda_M8B)
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::runtime_error linha acima do prefixo reservado ou fora do contexto
     * @throws std::exception sequência de sub-blocos fora do plano NPU declarado
     * @llmdoc Só os sub-blocos de 2048 linhas vão à NPU, e eles vêm antes dos menores; uma linha curta pode não ter
     *   nenhum, e então não há requisição NPU aberta a conferir.
     */
    void validar_linha_com_guarda(const prefill_grande::ParticaoPrefillM8B& particao, int64_t posicao) const {
        if (particao.tokens > maximoM8B_ || posicao < 0 || int64_t(particao.tokens) > int64_t(contexto_) - posicao)
            throw std::runtime_error("prefill M8B: guarded line above the reserved prefix or the context");
        uint32_t cheios = 0;
        while (cheios < particao.subblocos && prefill_grande::linhas_subbloco_M8B(particao, cheios) == 2048) ++cheios;
        if (plugE3_ && cheios) plugE3_->validar_sequencia_M8B(cheios, posicao);
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::capacidade
     * @return uint32_t bloco legado ou, com a rota M8B, o maior prefixo aceito numa linha
     * @llmdoc Capacidade já reservada.
     */
    uint32_t capacidade() const noexcept override {
        if (maximoM8B_) return maximoM8B_;
        return maximo_;
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::linhas_primeira_chamada
     * @param linhas tokens da linha já validada
     * @return uint32_t tokens da primeira chamada de executar; o resto da linha vai na chamada seguinte
     * @llmdoc Sem a rota M8B, a linha inteira é uma chamada. Com ela, uma linha acima do bloco legado começa pela
     *   parte M8B de particionar_prefill_M8B.
     */
    uint32_t linhas_primeira_chamada(uint32_t linhas) const override {
        if (maximoM8B_ && linhas > maximo_) return prefill_grande::particionar_prefill_M8B(linhas).tokens;
        return linhas;
    }

    /**
     * Confere o bloco real antes da abertura ou avanço da requisição no laço.
     * @param linhas M real do protocolo
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::runtime_error forma ou contexto fora da reserva
     * @throws std::exception forma não admitida pelo plug NPU declarado
     * @llmdoc Só metadados; sem plug conserva as formas GPU existentes. Não
     *   prepara Engram, não aloca BOs e não altera controles ou estado do ciclo.
     *   Com a rota M8B, linhas acima do bloco legado vão a validar_linha_M8B.
     */
    void validar_forma(uint32_t linhas, int64_t posicao) const override {
        if (maximoM8B_ && linhas > maximo_) {
            validar_linha_M8B(linhas, posicao);
            return;
        }
        if (!linhas || linhas > maximo_ || posicao < 0 || posicao >= contexto_ ||
            int64_t(linhas) > int64_t(contexto_) - posicao)
            throw std::runtime_error("large prefill: shape outside the reservation or the context");
        if (usa_NPU(linhas)) plugE3_->validar_forma(linhas, posicao);
    }

    /**
     * Diz se o bloco pertence ao plano NPU declarado.
     * @param linhas M real do bloco
     * @return bool verdadeiro só com plug registrado e bloco M2048
     * @llmdoc O plano E3 cobre apenas blocos M2048 do prefixo; a cauda parcial
     *   segue a rota externa só na GPU.
     */
    bool usa_NPU(uint32_t linhas) const noexcept { return plugE3_ && linhas == 2048; }

    /**
     * Executa um bloco admitido, sem repetição automática.
     * @copydoc ExecutorPrefillGrandeServe::executar
     * @param requisicao identidade externa real do bloco
     * @param tokens sequência completa de tokens do pedido
     * @param posicao primeira posição absoluta
     * @param controles controles compartilhados com o decode
     * @param paginas tabela física de páginas QSA
     * @param contexto contexto causal atualizado somente após sucesso
     * @param proxima posição posterior publicada somente após sucesso
     * @return ResultadoBlocoPrefillGrandeServe argmax, resíduo retido e linhas reais
     * @throws std::exception admissão, antecipação, HIP, latch ou publicação recusados
     * @llmdoc O hash do Engram é submetido e consumido aqui e a leitura das linhas das faltas começa antes da ligação;
     *   o executor nativo recebe o preparo e o confere contra este pedido. A linha `prefill_grande route` decompõe a
     *   parede do bloco. Os tokens saem da área fixada; com zeragem agendada pelo laço, a função
     *   vai ao nativo e precisa ter sido consumida na camada 0, senão o retorno normal vira logic_error.
     *   Rota M8B (chamada acima do bloco base): a chamada tem de ser a parte M8B
     *   inteira da partição; o HOST não chama iniciar_bloco, passa o plug ao nativo (que vincula cada sub-bloco de
     *   2048) e escreve a linha `prefill_grande M8B` com os sub-blocos. As linhas de tempo saem uma vez por chamada.
     *   Guarda no meio da linha (definir_guarda_no_bloco, sempre pela rota M8B): o nativo copia os estados de cada camada
     *   para o banco quando eles estão na guarda, dentro do último sub-bloco, e também no começo dele se a linha passa pela
     *   última fronteira de 2048 do prompt; aqui saem o contexto n-gram e os controles GDN de cada ponto. No catch,
     *   relatar_falha_bloco publica a causa com o carimbo de parede.
     */
    ResultadoBlocoPrefillGrandeServe executar(uint64_t requisicao, const std::vector<int64_t>& tokens,
        int32_t posicao, ControlesGDN& controles, const std::vector<int32_t>& paginas,
        std::array<int64_t, 2>& contexto, int32_t& proxima, bool pularCabeca = false) override {
        GuardasNoBlocoServe* const guarda = std::exchange(guardasNoBloco_, nullptr);
        if (tokens.empty() || tokens.size() > capacidade() || posicao != proxima)
            throw std::runtime_error("block outside the reservation or the large prefill order");
        const auto particaoGuarda = guarda
            ? prefill_grande::particionar_na_guarda_M8B(uint32_t(tokens.size()), guarda->fim.linhas)
            : prefill_grande::ParticaoPrefillM8B{};
        if (guarda && guarda->fronteira.linhas &&
            guarda->fronteira.linhas != prefill_grande::inicio_subbloco_M8B(particaoGuarda, particaoGuarda.subblocos - 1))
            throw std::runtime_error("prefix boundary guard outside the start of the last sub-block");
        if (guarda) validar_linha_com_guarda(particaoGuarda, posicao);
        else validar_forma(uint32_t(tokens.size()), posicao);
        (void)prefill_grande::chamada_usa_multimodal(multimodal_, posicao, tokens.size());
        // Rota M8B: chamada acima do bloco legado, exatamente a parte M8B da partição (o resto vem noutra chamada).
        // Com a guarda no meio, a chamada é M8B em qualquer tamanho.
        const bool M8B = guarda || tokens.size() > maximo_;
        if (M8B && !guarda && linhas_primeira_chamada(uint32_t(tokens.size())) != tokens.size())
            throw std::runtime_error("M8B call with a remainder: the loop must split the line before executing");
        const bool comNPU = !M8B && usa_NPU(uint32_t(tokens.size()));
        if (comNPU || (M8B && plugE3_)) {
            if (ciclo_.invalidada || ciclo_.residuoPendente)
                throw std::runtime_error("E3 block with an invalid cycle or a previous residual still handed over");
            // No M8B o executor nativo vincula cada sub-bloco de 2048 ao plug antes da camada 0 dele.
            if (comNPU) plugE3_->iniciar_bloco(requisicao, uint32_t(tokens.size()), posicao);
        }
        soma_cpu::PedidoAntecipacaoNgram pedido{requisicao, posicao, uint32_t(tokens.size()), tokens, contexto};
        auto configuracao = configurar_bloco_prefill_grande(pedido.quantidade, contexto_, blocosCabeca_);
        const int64_t posicaoFinal=int64_t(posicao)+int64_t(tokens.size())-1;
        configuracao.pularCabeca = pularCabeca;
        campoLogprobs_.clear();
        const bool pedirLogprobs = !configuracao.pularCabeca && amostragem_.logprobs > 0u;
        if (!configuracao.pularCabeca) {
            configuracao.amostragem = megakernel::amostragem::montar_param_amostragem(amostragem_, uint64_t(posicaoFinal));
        }
        if (pedirLogprobs || megakernel::amostragem::tem_cortes_sorteio(configuracao.amostragem, uint32_t(dimensoes_modelo::VOCABULARIO))) {
            if (!logitsAmostragem_) {
                const size_t bytesLogits = size_t(dimensoes_modelo::VOCABULARIO) * sizeof(float);
                if (hipMalloc(reinterpret_cast<void**>(&logitsAmostragem_), bytesLogits) != hipSuccess || !logitsAmostragem_) {
                    logitsAmostragem_ = nullptr;
                    throw std::runtime_error("ExecutorPrefillGrandeHIP: hipMalloc failed for sampling logits buffer");
                }
            }
            // Com logprobs, os logits da última linha são gravados mesmo no greedy e lidos depois da cerca.
            configuracao.logitsUltimaLinha = logitsAmostragem_;
        }
        configuracao.npu = (comNPU || M8B) ? plugE3_ : nullptr;
        configuracao.multimodal = multimodal_;
        configuracao.paginasPoolQSA = paginasPoolQSA_;
        configuracao.kvCacheFp8 = kvCacheFp8_;
        std::function<void(uint32_t, prefill_grande::EstadosGuarda, prefill_grande::PontoGuarda)> guardarCamada;
        if (guarda) {
            const bool comFronteira = guarda->fronteira.linhas != 0;
            guardarCamada = [guarda, comFronteira](uint32_t camada, prefill_grande::EstadosGuarda estados,
                                                   prefill_grande::PontoGuarda ponto) {
                guarda->banco->guardar_camada(camada, estados == prefill_grande::EstadosGuarda::PLE,
                                              comFronteira && ponto == prefill_grande::PontoGuarda::FIM);
            };
            configuracao.guardarCamada = &guardarCamada;
            configuracao.linhasAteGuarda = guarda->fim.linhas;
            configuracao.guardarInicioUltimo = comFronteira;
            const auto preencher = [&](GuardaNoBlocoServe& ponto, uint32_t publicacoes) {
                ponto.contexto = {tokens[ponto.linhas - 2], tokens[ponto.linhas - 1]};
                ponto.controles.clear();
                for (const auto& camada : controles.camadas) {
                    ponto.controles.push_back(camada.estado);
                    for (auto& estado : ponto.controles.back()) {
                        prefill_recorrencias::ControleGDN emG{estado[0], estado[1], 0, estado[2]};
                        for (uint32_t k = 0; k < publicacoes; ++k)
                            emG = prefill_recorrencias::controle_gdn_final(emG, uint32_t(controles.cap));
                        estado = {emG.inicio, emG.registros, emG.historico};
                    }
                }
            };
            if (comFronteira) preencher(guarda->fronteira, particaoGuarda.subblocos - 1);
            preencher(guarda->fim, prefill_grande::publicacoes_GDN_M8B(particaoGuarda) - 1);
        }
        try {
        const std::vector<ProgramaPrefillCompartilhado> programas{{ligacoes_, enderecos_, controles}};
        const auto inicioHOST = std::chrono::steady_clock::now();
        LigacaoPrefillGrande ligacao;
        // Pedido do Engram preparado aqui: o bloco inteiro ou, no M8B, só o sub-bloco 0 (seção 6 do contrato: o nativo
        // prepara os sub-blocos seguintes na ordem da produção, com os mesmos slots e o mesmo LRU do nível quente).
        std::optional<soma_cpu::PedidoAntecipacaoNgram> subbloco0;
        if (M8B) {
            const uint32_t linhas0 = guarda ? prefill_grande::linhas_subbloco_M8B(particaoGuarda, 0) : 2048u;
            subbloco0 = soma_cpu::PedidoAntecipacaoNgram{requisicao, posicao, linhas0,
                std::vector<int64_t>(tokens.begin(), tokens.begin() + linhas0), contexto};
        }
        const soma_cpu::PedidoAntecipacaoNgram& pedidoEngram = subbloco0 ? *subbloco0 : pedido;
        antecipar_engram_prefill(auxiliar_,pedidoEngram,contexto_);
        // As linhas Engram começam já antes da ligação e o nativo recebe o preparo pronto.
        std::unique_ptr<PreparoEngramPrefillGrande> preparo;
        try {
            preparo = std::make_unique<PreparoEngramPrefillGrande>(
                iniciar_linhas_engram_prefill(auxiliar_, pedidoEngram, contexto_, tabela_, quente_));
        } catch (...) {
            ciclo_.erroOriginal = std::current_exception();
            drenar_antecipacao_na_falha(auxiliar_, ciclo_);
            ciclo_.invalidada = true;
            std::rethrow_exception(ciclo_.erroOriginal);
        }
        configuracao.engramAntecipado=preparo.get();
        configuracao.tokensFixados=tokensFixados_;
        configuracao.capacidadeTokensFixados=capacidadeTokensFixados_;
        configuracao.tapsDFlash2Prefill=tapsDFlash2Prefill_;
        // O nativo executa esta função uma vez na camada 0: enfileira a zeragem adiada e envia o lote sem espera.
        std::function<void()> zeragemBloco;
        if (zeragemAgendada_) {
            zeragemBloco = [zeragem = std::exchange(zeragemAgendada_, nullptr)] {
                zeragem();
                prefill_denso::enviar_fluxo_sem_espera(nullptr);
            };
            configuracao.zeragemAdiada = &zeragemBloco;
        }
        if (!ligacaoReaproveitada_) throw std::runtime_error("large prefill block before preparar_ligacao_reaproveitada");
        resultado_ = executar_prefill_ligado(plano_, programas, paginas, pedido, configuracao, auxiliar_,
            tabela_, quente_, arena_, bytesArena_, ciclo_, ligacao, cacheLigacao_, M8B, deltaE8M0_,
            yarnFreqDev_, yarnMscale_);
        if (zeragemBloco)
            throw std::logic_error("deferred opening zeroing was not consumed by the native executor");
        // Falha antes de publicar os controles, para nada deste bloco entrar no prefixo guardado.
        if (!resultado_.cabecaPulada && (resultado_.cabeca.chave >= 0x7f800000 ||
                                         resultado_.cabeca.chave <= int32_t(0x807fffffu)))
            throw std::runtime_error("large prefill: non-finite logits at position " +
                                     std::to_string(posicao + int32_t(pedido.quantidade) - 1));
        uint64_t posterior = uint64_t(proxima);
        publicar_controles_prefill(ligacao, programas, pedido, resultado_, ciclo_, contexto, posterior);
        if (pedirLogprobs) {
            std::vector<float> logitsHOST(static_cast<size_t>(dimensoes_modelo::VOCABULARIO));
            moe_grande::exigir_HIP(hipMemcpy(logitsHOST.data(), configuracao.logitsUltimaLinha,
                                             logitsHOST.size() * sizeof(float), hipMemcpyDeviceToHost));
            campoLogprobs_ = montar_campo_logprobs(logitsHOST.data(), logitsHOST.size(),
                                                   int32_t(resultado_.cabeca.id), amostragem_.logprobs);
        }
        proxima = int32_t(posterior); linhas_ = pedido.quantidade;
        const auto fimHOST = std::chrono::steady_clock::now();
        const double parede = std::chrono::duration<double, std::milli>(fimHOST - inicioHOST).count();
        const int32_t argmaxRetorno = resultado_.cabecaPulada ? -1 : int32_t(resultado_.cabeca.id);
        const int32_t chaveArgmaxLog = resultado_.cabecaPulada ? 0 : resultado_.cabeca.chave;
        std::fprintf(stderr, "prefill_grande route=static_external request=%llu position=%d tokens=%u argmax=%d wall_ms=%.6f key_argmax=%d head_skipped=%s multimodal=%s\n",
            (unsigned long long)requisicao, posicao, linhas_, argmaxRetorno, parede,
            chaveArgmaxLog,
            resultado_.cabecaPulada ? "yes" : "no",
            prefill_grande::chamada_usa_multimodal(multimodal_, posicao, linhas_) ? "yes" : "no");
        if (M8B) std::fprintf(stderr, "prefill_grande M8B position=%d tokens=%u subblocks=%u\n",
                              posicao, linhas_, resultado_.subblocos);
        return {argmaxRetorno, reinterpret_cast<uint64_t>(resultado_.residuoHC), linhas_};
        } catch (...) {
            relatar_falha_bloco(requisicao, posicao, tokens.size(), std::current_exception());
            throw;
        }
    }

    /** @copydoc ExecutorPrefillGrandeServe::ler_ultimo_hidden @llmdoc Somente transporte da última linha verdadeira. */
    void ler_ultimo_hidden(float* destino, uint64_t elementos) override {
        if (!linhas_) throw std::runtime_error("last prefill hidden unavailable");
        ler_linha_hidden(linhas_ - 1, destino, elementos);
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::ler_linha_hidden
     * @param linha linha do resíduo cedido, base zero dentro da chamada
     * @param destino banco HOST com 10240 floats
     * @param elementos capacidade em floats
     * @return void
     * @throws std::runtime_error resíduo ausente, linha fora da chamada, capacidade ou leitura recusada
     * @llmdoc hipMemcpy D2H síncrono de uma linha de resultado_.residuoHC; o executar já voltou cercado.
     */
    void ler_linha_hidden(uint32_t linha, float* destino, uint64_t elementos) override {
        if (!destino || elementos != dimensoes_modelo::HC_LARGURA || linha >= linhas_ || !ciclo_.residuoPendente)
            throw std::runtime_error("prefill hidden line unavailable");
        moe_grande::exigir_HIP(hipMemcpy(destino, resultado_.residuoHC + uint64_t(linha) * dimensoes_modelo::HC_LARGURA,
                                      size_t(elementos * 4), hipMemcpyDeviceToHost));
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::copiar_residuo
     * @param destino banco GPU próprio do chamador, fora da arena
     * @param bytes linhas·10240·4 do resíduo cedido
     * @return void
     * @throws std::runtime_error resíduo ausente, tamanho divergente, destino na arena ou HIP recusado
     * @llmdoc Uma cópia D2D no stream nulo e a espera dele: o alvo já concluiu (executar só volta com o device
     *   concluído) e o bloco seguinte só reusa a arena depois desta volta. Recusa destino que encoste na arena.
     */
    void copiar_residuo(uint64_t destino, uint64_t bytes) override {
        if (!destino || !linhas_ || !ciclo_.residuoPendente ||
            bytes != uint64_t(linhas_) * dimensoes_modelo::HC_LARGURA * sizeof(float))
            throw std::runtime_error("prefill residual copy without a handed-over residual or with a mismatched size");
        if (destino < arena_ + bytesArena_ && arena_ < destino + bytes)
            throw std::runtime_error("copied residual bank overlaps the prefill arena");
        moe_grande::exigir_HIP(hipMemcpyAsync(reinterpret_cast<void*>(destino), resultado_.residuoHC, size_t(bytes),
                                              hipMemcpyDeviceToDevice, nullptr));
        moe_grande::exigir_HIP(hipStreamSynchronize(nullptr));
    }

    /** Confere a fronteira fim existente antes de permitir outro prompt no lote.
     * @return void
     * @throws std::runtime_error ciclo inválido ou HC ainda cedido
     * @llmdoc Não limpa um usuário por contador nem zera memória. A execução
     *   síncrona e liberar_residuo anteriores devem já ter encerrado os consumidores. */
    void conferir_fim_lote() const {
        if(ciclo_.invalidada || ciclo_.residuoPendente || ciclo_.controlesPendentes || linhas_)
            throw std::runtime_error("batch end with an invalid cycle or a residual still handed over");
    }

    /** @copydoc ExecutorPrefillGrandeServe::liberar_residuo @llmdoc Reuso somente depois do consumidor concluído. */
    void liberar_residuo() override {
        prefill_grande::liberar_residuo_prefill(ciclo_, resultado_.residuoHC);
        linhas_ = 0;
    }
};

}  // namespace megakernel::host_win
