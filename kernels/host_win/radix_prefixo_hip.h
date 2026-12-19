/**
 * Radix Prefix Cache compartilhado em RAM unificada para o lote justaposto (Frente F, δ = 0 bit-exato).
 *
 * Responsabilidades:
 * - manter uma árvore de prefixos indexada por blocos de 2048 tokens compartilhada entre todas as vagas do lote;
 * - guardar, sob demanda e dentro de um orçamento fixo com despejo LRU de folhas, o delta incremental dos caches
 *   QSA (alvo + draft) e o snapshot dos estados recorrentes (GDN S_h, conv, PLE) + metadados HOST (LacoServeMTP);
 * - completar de forma atrasada o snapshot QSA do draft quando o draft-prefill da vaga sozinha concluir;
 * - restaurar qualquer nó da árvore em qualquer vaga livre via cópias D2D assíncronas preservando 100% δ = 0;
 * - distinguir prefixos com os mesmos ids e imagens diferentes pela assinatura multimodal (VISAO-PREFILL), na chave,
 *   na deduplicação e na escolha do ancestral;
 * - reaproveitar, na guarda, o bloco fora do pool de um nó despejado por ela quando ele tem exatamente o tamanho do
 *   nó novo, em vez de hipFree seguido de hipMalloc.
 *
 * @package megakernel.host_win
 * @llmdoc Instanciado após o nível quente Engram e após todos os executores e capturas obrigatórios da troca,
 *   limitando o pool pré-alocado e o orçamento LRU à folga real de memória da GPU (com reserva mínima de segurança).
 *   Todas as alocações GPU são liberadas no destrutor com hipFree. As cópias D2D usam o stream padrão com
 *   sincronização nas fronteiras de guarda e restauração, sempre fora do laço quente de decode. Com
 *   GPU_RESOURCE_CACHE_SIZE=0 (ambiente do residente) cada hipMalloc de 1.106 MiB custa 123 a 144 ms e cada hipFree
 *   ~52 ms, por isso a guarda de um nó acima do slot que despeja outro do mesmo tamanho (o padrão de pedidos longos
 *   seguidos) herda o bloco dele.
 */
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <hip/hip_runtime.h>
#include "modo_serve.h"

namespace megakernel::host_win {

/**
 * Árvore Radix compartilhada de snapshots de prefixo (KV QSA alvo+draft + estados recorrentes + metadados HOST).
 * @llmdoc Instanciada em servir_lote_justaposto quando lote_prefixo_reaproveitado=vaga está ativo.
 */
class ArvorePrefixoRadixHIP {
    /** Acesso de leitura da prova de CPU da guarda (host_win/prova_radix_guarda_cpu.cpp); só ela a define. */
    friend struct ProvaRadixGuardaCPU;

public:
    /** Descritor de um banco recorrente (estado fora dos caches QSA) de uma vaga. */
    struct BancoRecorrente {
        uint64_t vivo = 0;
        uint64_t bytes = 0;
        std::string nome;
    };

    /** Descritor de um cache QSA (k, v, raw ou compressed) de uma vaga, contíguo por páginas de 16 tokens. */
    struct BancoQSA {
        uint64_t vivo = 0;
        uint64_t bytesTotais = 0;
        uint64_t bytesPorToken = 0;
        std::string nome;
    };

    /** Ponteiros vivos de uma vaga (alvo + draft). */
    struct VagaBancos {
        std::vector<BancoRecorrente> recorrentes;
        std::vector<BancoQSA> qsaAlvo;
        std::vector<BancoQSA> qsaDraft;
    };

    /** Chave única de um nó na árvore (posição G em tokens + fnv1a64_prefixo dos ids com a assinatura multimodal). */
    struct ChaveNo {
        int32_t posicao = 0;
        uint64_t fnv = 0;
        bool operator==(const ChaveNo& o) const noexcept { return posicao == o.posicao && fnv == o.fnv; }
    };

    /** Hash da chave composta (posicao, fnv). */
    struct HashChaveNo {
        size_t operator()(const ChaveNo& c) const noexcept {
            return std::hash<uint64_t>{}(c.fnv ^ (uint64_t(uint32_t(c.posicao)) * 0x9e3779b97f4a7c15ull));
        }
    };

    /**
     * Inicializa a árvore Radix com pool pré-alocado configurável, limitado à folga real de VRAM da troca.
     * @param contexto contexto máximo por vaga (usado para derivar bytesPorToken exato dos caches QSA).
     * @param orcamentoBytes limite máximo em bytes de RAM unificada retida pela árvore (padrão 2 GiB).
     * @param slotsPool quantidade de slots fixos de 340 MiB pedidos na abertura (padrão 6 = ~1,99 GiB; 0 desativa pré-alocação).
     * @throws std::invalid_argument se contexto for zero/não múltiplo de 2048 ou slotsPool > 32.
     * @llmdoc Confere a memória livre da GPU deixando reserva mínima de 512 MiB após o pool, recua gradualmente se o
     *   driver WDDM recusar o tamanho pedido (reservando 1 slot extra de margem física após recusa) e só eleva
     *   orcamentoBytes_ depois do hipMalloc bem-sucedido; quando a folga limita o pool, restringe orcamentoBytes_ aos
     *   bytes efetivamente pré-alocados para impedir hipMalloc sob demanda acima da capacidade física. Cada vaga é
     *   registrada em seguida via registrar_vaga().
     */
    explicit ArvorePrefixoRadixHIP(uint32_t contexto, uint64_t orcamentoBytes = (2ull << 30), size_t slotsPool = 6)
        : contexto_(contexto), orcamentoBytes_(orcamentoBytes) {
        if (!contexto_ || (contexto_ % 2048u))
            throw std::invalid_argument("ArvorePrefixoRadixHIP exige contexto positivo múltiplo de 2048");
        if (slotsPool > 32u)
            throw std::invalid_argument("ArvorePrefixoRadixHIP aceita no máximo 32 slots pré-alocados");
        // Pré-aloca até slotsPool slots fixos de 340 MiB na abertura da troca (fora do caminho quente),
        // respeitando uma reserva mínima de 512 MiB de folga na GPU e elevando o orçamento só após hipMalloc.
        constexpr uint64_t BYTES_SLOT = 340ull << 20;
        constexpr uint64_t RESERVA_POS_RADIX_BYTES = 512ull << 20;
        size_t livre = 0, total = 0;
        const bool infoOk = (hipMemGetInfo(&livre, &total) == hipSuccess && livre > 0 && livre <= total);
        if (!infoOk) (void)hipGetLastError();
        const uint64_t folgaBytes = infoOk
            ? (uint64_t(livre) > RESERVA_POS_RADIX_BYTES ? uint64_t(livre) - RESERVA_POS_RADIX_BYTES : 0ull)
            : UINT64_MAX;
        if (infoOk && orcamentoBytes_ > folgaBytes)
            orcamentoBytes_ = folgaBytes;
        if (slotsPool > 0u) {
            size_t slotsAlvo = slotsPool;
            if (infoOk)
                slotsAlvo = std::min<size_t>(slotsAlvo, size_t(folgaBytes / BYTES_SLOT));
            bool falhouTentativa = false;
            for (size_t n = slotsAlvo; n > 0u; ) {
                void* ptr = nullptr;
                if (hipMalloc(&ptr, size_t(uint64_t(n) * BYTES_SLOT)) == hipSuccess) {
                    if (falhouTentativa) {
                        (void)hipFree(ptr);
                        const size_t nComReserva = (n > 1u) ? (n - 1u) : 0u;
                        if (nComReserva > 0u &&
                            hipMalloc(&poolBase_, size_t(uint64_t(nComReserva) * BYTES_SLOT)) == hipSuccess) {
                            n = nComReserva;
                        } else {
                            if (nComReserva > 0u) (void)hipGetLastError();
                            n = 0u;
                        }
                    } else {
                        poolBase_ = ptr;
                    }
                    if (n > 0u && poolBase_) {
                        bytesSlotPool_ = BYTES_SLOT;
                        slotsLivres_.reserve(n);
                        for (size_t i = 0; i < n; ++i)
                            slotsLivres_.push_back(static_cast<uint8_t*>(poolBase_) + i * BYTES_SLOT);
                    }
                    break;
                }
                (void)hipGetLastError();
                falhouTentativa = true;
                --n;
            }
            const uint64_t bytesPool = uint64_t(slotsLivres_.size()) * BYTES_SLOT;
            if (falhouTentativa || slotsAlvo < slotsPool) {
                orcamentoBytes_ = bytesPool;
            } else if (bytesPool > orcamentoBytes_) {
                orcamentoBytes_ = bytesPool;
            }
        }
        std::printf("serve radix_prefixo pool_slots=%zu pool_alocado_slots=%zu orcamento_mb=%.1f\n",
                    slotsPool, slotsLivres_.size(), double(orcamentoBytes_) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    /**
     * Libera todos os blocos GPU retidos na árvore e registra o resumo de telemetria.
     * @llmdoc Chamado no fechamento da troca em lote; garante zero vazamento de hipMalloc.
     */
    ~ArvorePrefixoRadixHIP() {
        if (totalGuardas_ || totalRestauracoes_) {
            std::fprintf(stderr,
                         "prefixo_KV_radix resumo nos=%zu guardas=%llu restauracoes_cross=%llu bytes_MB=%.1f "
                         "blocos_reaproveitados=%llu\n",
                         nos_.size(), (unsigned long long)totalGuardas_, (unsigned long long)totalRestauracoes_,
                         double(bytesUsados_) / (1024.0 * 1024.0), (unsigned long long)totalBlocosReaproveitados_);
            std::fflush(stderr);
        }
        for (auto& [chave, no] : nos_) liberar_buffers(*no);
        nos_.clear();
        bytesUsados_ = 0;
        if (poolBase_) (void)hipFree(poolBase_);
        poolBase_ = nullptr;
    }

    ArvorePrefixoRadixHIP(const ArvorePrefixoRadixHIP&) = delete;
    ArvorePrefixoRadixHIP& operator=(const ArvorePrefixoRadixHIP&) = delete;

    /**
     * Registra os bancos vivos (estados recorrentes + caches QSA alvo + caches QSA draft) de uma vaga.
     * @param vaga índice da vaga (0..N-1).
     * @param lsAlvo ligações do programa alvo M1 da vaga.
     * @param endAlvo endereços vinculados do alvo M1.
     * @param lsDraft ligações do programa draft M1 da vaga.
     * @param endDraft endereços vinculados do draft M1.
     * @return void
     * @throws std::runtime_error se algum banco estiver sem endereço ou com bytes indivisíveis pelo contexto.
     * @llmdoc Deve ser chamado uma vez por vaga antes do início do protocolo.
     */
    template <class LigacaoT>
    void registrar_vaga(uint32_t vaga, const std::vector<LigacaoT>& lsAlvo, const std::vector<uint64_t>& endAlvo,
                        const std::vector<LigacaoT>& lsDraft, const std::vector<uint64_t>& endDraft) {
        if (vaga >= vagas_.size()) vagas_.resize(vaga + 1);
        auto& vb = vagas_[vaga];
        vb.recorrentes.clear();
        vb.qsaAlvo.clear();
        vb.qsaDraft.clear();
        auto eh_cache_qsa = [](const std::string& nome) {
            auto termina = [&](const char* suf) {
                const size_t n = std::char_traits<char>::length(suf);
                return nome.size() >= n && nome.compare(nome.size() - n, n, suf) == 0;
            };
            return termina(".k_cache") || termina(".v_cache") || termina(".raw_key_cache") ||
                   termina(".compressed_key_cache");
        };
        for (const auto& l : lsAlvo) {
            if (l.categoria != "estado") continue;
            const uint64_t vivo = endAlvo.at(l.buffer);
            if (!vivo || !l.bytes) throw std::runtime_error("radix: estado alvo sem endereço: " + l.nome);
            if (eh_cache_qsa(l.nome)) {
                if (l.bytes % contexto_)
                    throw std::runtime_error("radix: cache QSA alvo indivisível pelo contexto: " + l.nome);
                vb.qsaAlvo.push_back({vivo, l.bytes, l.bytes / contexto_, l.nome});
            } else {
                vb.recorrentes.push_back({vivo, l.bytes, l.nome});
            }
        }
        for (const auto& l : lsDraft) {
            if (l.categoria != "estado") continue;
            if (!eh_cache_qsa(l.nome)) continue;
            const uint64_t vivo = endDraft.at(l.buffer);
            if (!vivo || !l.bytes) throw std::runtime_error("radix: cache QSA draft sem endereço: " + l.nome);
            if (l.bytes % contexto_)
                throw std::runtime_error("radix: cache QSA draft indivisível pelo contexto: " + l.nome);
            vb.qsaDraft.push_back({vivo, l.bytes, l.bytes / contexto_, l.nome});
        }
        if (vb.recorrentes.empty() || vb.qsaAlvo.empty() || vb.qsaDraft.empty())
            throw std::runtime_error("radix: vaga sem recorrentes ou caches QSA alvo/draft");
    }

    /**
     * Fixa o nó (posicao, fnv), se existir, para que nenhuma guarda o despeje até ser solto.
     * @param posicao G em tokens (múltiplo de 2048).
     * @param fnv hash FNV-1a de 64 bits dos ids [0, G).
     * @return bool verdadeiro se o nó existe (e ficou fixado); falso sem tocar nada.
     * @throws Não lança.
     * @llmdoc Usado pelo atender_entrar quando a própria vaga não possui esse prefixo: o `entrar` aceito pela árvore
     *   segura o nó até a primeira linha da vaga restaurá-lo (ou até a recusa que zera a vaga), porque entre as duas
     *   linhas a guarda de outra vaga pode precisar de um slot. Cada fixação soma um no contador do nó; o despejo pula
     *   nó com contador positivo, e os ancestrais dele já ficam protegidos por terem filho. Não mexe no relógio LRU:
     *   o restaurar atualiza a cadeia inteira logo depois. Nó com a chave colidida (guardar viu outros ids sob o
     *   mesmo (posicao, fnv)) devolve falso: o `entrar` é recusado e o servidor esquece a chave, porque a chave sozinha
     *   já não diz qual dos dois prefixos o pedido quer.
     */
    bool fixar(int32_t posicao, uint64_t fnv) noexcept {
        const auto it = nos_.find({posicao, fnv});
        if (it == nos_.end() || it->second->chaveColidida) return false;
        ++it->second->fixacoes;
        return true;
    }

    /**
     * Assinatura multimodal do nó (posicao, fnv), para a conferência da primeira linha antes da restauração.
     * @param posicao G em tokens.
     * @param fnv hash do prefixo (fnv1a64_prefixo).
     * @return const AssinaturaMultimodal* assinatura do nó; nulo se o nó não existe ou tem a chave colidida
     * @throws Não lança.
     * @llmdoc Só leitura do estado HOST da árvore. O protocolo do lote compara a assinatura das imagens declaradas
     *   pela requisição nova em [0, G) com esta antes de restaurar, e recusa limpo se divergirem.
     */
    const AssinaturaMultimodal* assinatura(int32_t posicao, uint64_t fnv) const noexcept {
        const auto it = nos_.find({posicao, fnv});
        if (it == nos_.end() || it->second->chaveColidida) return nullptr;
        return &it->second->meta.assinatura;
    }

    /**
     * Solta uma fixação feita por fixar no nó (posicao, fnv).
     * @param posicao G em tokens.
     * @param fnv hash FNV-1a dos G ids.
     * @return void
     * @throws std::logic_error se o nó não existe ou não está fixado (fixar e soltar fora de par).
     * @llmdoc Chamado depois do restaurar da vaga que entrou pela árvore, ou na recusa que zera a vaga antes dele.
     */
    void soltar(int32_t posicao, uint64_t fnv) {
        const auto it = nos_.find({posicao, fnv});
        if (it == nos_.end() || it->second->fixacoes == 0)
            throw std::logic_error("radix: soltar sem fixação para pos=" + std::to_string(posicao));
        --it->second->fixacoes;
    }

    /**
     * Guarda um nó na árvore Radix a partir dos estados vivos da vaga produtora.
     * @param vaga índice da vaga produtora.
     * @param meta metadados HOST do prefixo recém-guardado pelo LacoServeMTP.
     * @param draftJaPronto verdadeiro se o draft-prefill de [0, meta.posicao) já rodou nesta vaga.
     * @return void
     * @throws std::runtime_error em falha HIP ou vaga inválida.
     * @llmdoc Deduplica contra o ancestral mais profundo já existente na árvore: apenas o delta QSA [pai.pos, G)
     *   é alocado e copiado. Se ultrapassar o orçamento LRU, despeja folhas mais antigas antes de alocar. Nó fixado
     *   (fixar) nunca é despejado: sem folha despejável a guarda é pulada e, se havia nó fixado, a linha
     *   `prefixo_KV_radix guarda_pulada` vai ao stderr. Colisão do FNV-1a (a chave já existe com outros ids ou outra
     *   assinatura multimodal): a guarda é pulada com a linha `prefixo_KV_radix guarda_pulada ... motivo=colisao_fnv`,
     *   o nó antigo continua inteiro (bloco, filhos e contadores) e fica marcado como colidido, e fixar passa a recusar essa chave. Sobrescrever o
     *   nó perderia o bloco dele sem devolvê-lo ao pool e deixaria os filhos apontando para memória liberada.
     *   Origem do bloco do nó novo, nesta ordem: slot livre do pool (nó de até 340 MiB); bloco fora do pool de um nó
     *   que esta mesma guarda despejou, se tiver exatamente bytesNecessarios (a contabilidade do orçamento e o que a
     *   árvore retém ficam iguais aos do hipFree seguido de hipMalloc); hipMalloc. Os blocos despejados que não são
     *   herdados vão ao hipFree antes do cronômetro, como antes. O campo `bloco=` da linha `prefixo_KV_radix guardado`
     *   diz a origem (`slot`, `reaproveitado` ou `alocado`). O bloco herdado não tem leitor nem escritor pendente:
     *   toda cópia da árvore termina com hipDeviceSynchronize e o dispositivo chega parado à guarda.
     *   Exceção depois do despejo (bad_alloc do mapa, do nó ou dos vetores, ou falha HIP): o nó novo não entra no
     *   mapa, o bloco tomado volta (slot ao pool; reaproveitado ou alocado ao hipFree), bytesUsados_ e o contador de
     *   filhos do pai ficam como estavam, e os nós já despejados continuam fora, com os blocos devolvidos.
     *   Pré-condição: chamado logo depois do LacoServeMTP::guardar_prefixo da mesma vaga, cujo
     *   GuardaPrefixoServe::guardar devolve o dispositivo parado e nada é enfileirado entre os dois; por isso as
     *   cópias entram no fluxo nulo sem sincronização antes e só esperam depois da última.
     */
    void guardar(uint32_t vaga, const LacoServeMTP::PrefixoGuardado& meta, bool draftJaPronto) {
        if (vaga >= vagas_.size() || !meta.posicao || (meta.posicao % 2048) != 0) return;
        const ChaveNo chave{meta.posicao, meta.fnv};
        const auto itExistente = nos_.find(chave);
        if (itExistente != nos_.end()) {
            auto& no = *itExistente->second;
            if (no.meta.ids == meta.ids && no.meta.assinatura == meta.assinatura) {
                no.ultimoUso = ++relogioLRU_;
                if (!no.draftPronto && draftJaPronto) copiar_draft_no(vaga, no);
                return;
            }
            no.chaveColidida = true;
            std::fprintf(stderr, "prefixo_KV_radix guarda_pulada vaga=%u pos=%d motivo=colisao_fnv fnv=%016llx nos=%zu\n",
                         vaga, meta.posicao, (unsigned long long)meta.fnv, nos_.size());
            std::fflush(stderr);
            return;
        }

        // Acha o ancestral mais profundo que seja prefixo exato de meta.ids, com a mesma assinatura multimodal nas
        // linhas dele (mesmo deslocamento do RoPE e mesmas imagens antes da posição dele).
        No* pai = nullptr;
        for (auto& [ch, ptr] : nos_) {
            if (ptr->meta.posicao < meta.posicao &&
                (!pai || ptr->meta.posicao > pai->meta.posicao) &&
                std::equal(ptr->meta.ids.begin(), ptr->meta.ids.end(), meta.ids.begin()) &&
                assinatura_prefixa(ptr->meta.assinatura, uint32_t(ptr->meta.posicao), meta.assinatura)) {
                pai = ptr.get();
            }
        }
        const int32_t inicioQSA = pai ? pai->meta.posicao : 0;
        const int32_t tokensDelta = meta.posicao - inicioQSA;
        const auto& vb = vagas_[vaga];

        auto alinhar256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
        uint64_t bytesNecessarios = 0;
        for (const auto& r : vb.recorrentes) bytesNecessarios += alinhar256(r.bytes);
        for (const auto& q : vb.qsaAlvo) bytesNecessarios += alinhar256(q.bytesPorToken * uint64_t(tokensDelta));
        for (const auto& q : vb.qsaDraft) bytesNecessarios += alinhar256(q.bytesPorToken * uint64_t(tokensDelta));
        if (bytesNecessarios > orcamentoBytes_) return;

        // Despeja folhas LRU (exceto ancestrais do novo nó) até caber no orçamento e haver slot no pool. Os blocos
        // fora do pool despejados ficam em `despejados` até a escolha do bloco do nó novo; o destrutor dele devolve
        // ao hipFree o que sobrar em qualquer saída (retorno antecipado ou exceção).
        BlocosDespejados despejados;
        while (bytesUsados_ + bytesNecessarios > orcamentoBytes_ ||
               (poolBase_ && bytesNecessarios <= bytesSlotPool_ && slotsLivres_.empty())) {
            if (!despejar_folha_lru(pai, despejados)) {
                const auto fixados = std::count_if(nos_.begin(), nos_.end(),
                                                   [](const auto& par) { return par.second->fixacoes != 0; });
                if (fixados) {
                    std::fprintf(stderr, "prefixo_KV_radix guarda_pulada vaga=%u pos=%d motivo=fixados fixados=%zu nos=%zu\n",
                                 vaga, meta.posicao, size_t(fixados), nos_.size());
                    std::fflush(stderr);
                }
                return;
            }
        }
        const bool usaSlot = poolBase_ && bytesNecessarios <= bytesSlotPool_ && !slotsLivres_.empty();
        if (usaSlot) despejados.liberar_todos();
        else despejados.liberar_exceto_um_de(bytesNecessarios);

        // Lugar do nó novo no mapa antes de tomar bloco, slot ou contador: o bad_alloc do nó do mapa ou do rehash sai
        // daqui sem nada tomado. O lugar fica vazio só até o fim desta guarda (nada percorre o mapa nesse intervalo) e
        // qualquer saída por exceção daqui em diante o apaga e devolve o bloco ou o slot tomado.
        const auto lugar = nos_.try_emplace(chave).first;
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<No> novo;
        const char* origemBloco = "alocado";
        bool blocoReaproveitado = false;
        try {
            novo = std::make_unique<No>();
            novo->meta = meta;
            novo->pai = pai;
            novo->inicioQSA = inicioQSA;
            novo->ultimoUso = ++relogioLRU_;
            novo->bytesProprios = bytesNecessarios;
            novo->vagaDraftPendente = draftJaPronto ? -1 : int(vaga);
            if (usaSlot) {
                novo->blocoUnico = slotsLivres_.back();
                slotsLivres_.pop_back();
                novo->doPool = true;
                origemBloco = "slot";
            } else if ((novo->blocoUnico = despejados.retirar_de(bytesNecessarios)) != nullptr) {
                novo->doPool = false;
                origemBloco = "reaproveitado";
                blocoReaproveitado = true;
            } else {
                HIPW_RADIX(hipMalloc(&novo->blocoUnico, size_t(bytesNecessarios)));
                novo->doPool = false;
            }
            uint8_t* cursor = static_cast<uint8_t*>(novo->blocoUnico);
            novo->bufRecorrentes.reserve(vb.recorrentes.size());
            for (const auto& r : vb.recorrentes) {
                void* p = cursor;
                cursor += alinhar256(r.bytes);
                novo->bufRecorrentes.push_back(p);
                HIPW_RADIX(hipMemcpyAsync(p, reinterpret_cast<const void*>(r.vivo), size_t(r.bytes),
                                          hipMemcpyDeviceToDevice, nullptr));
            }
            novo->bufQSAAlvo.reserve(vb.qsaAlvo.size());
            for (const auto& q : vb.qsaAlvo) {
                const size_t bytesDelta = size_t(q.bytesPorToken * uint64_t(tokensDelta));
                const size_t off = size_t(q.bytesPorToken * uint64_t(inicioQSA));
                void* p = cursor;
                cursor += alinhar256(bytesDelta);
                novo->bufQSAAlvo.push_back(p);
                HIPW_RADIX(hipMemcpyAsync(p, reinterpret_cast<const uint8_t*>(q.vivo) + off, bytesDelta,
                                          hipMemcpyDeviceToDevice, nullptr));
            }
            novo->bufQSADraft.reserve(vb.qsaDraft.size());
            for (const auto& q : vb.qsaDraft) {
                const size_t bytesDelta = size_t(q.bytesPorToken * uint64_t(tokensDelta));
                const size_t off = size_t(q.bytesPorToken * uint64_t(inicioQSA));
                void* p = cursor;
                cursor += alinhar256(bytesDelta);
                novo->bufQSADraft.push_back(p);
                if (draftJaPronto) {
                    HIPW_RADIX(hipMemcpyAsync(p, reinterpret_cast<const uint8_t*>(q.vivo) + off, bytesDelta,
                                              hipMemcpyDeviceToDevice, nullptr));
                }
            }
            HIPW_RADIX(hipDeviceSynchronize());
            novo->draftPronto = draftJaPronto;
        } catch (...) {
            if (novo) liberar_buffers(*novo);
            nos_.erase(lugar);
            throw;
        }

        lugar->second = std::move(novo);
        if (pai) ++pai->filhos;
        bytesUsados_ += bytesNecessarios;
        ++totalGuardas_;
        if (blocoReaproveitado) ++totalBlocosReaproveitados_;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "prefixo_KV_radix guardado vaga=%u pos=%d pai=%d fnv=%016llx draft=%s ms=%.2f nos=%zu bytes_MB=%.1f "
                     "bloco=%s\n",
                     vaga, meta.posicao, inicioQSA, (unsigned long long)meta.fnv, draftJaPronto ? "pronto" : "adiado",
                     ms, nos_.size(), double(bytesUsados_) / (1024.0 * 1024.0), origemBloco);
        std::fflush(stderr);
    }

    /**
     * Completa o snapshot dos caches QSA do draft para qualquer nó pendente produzido pela vaga.
     * @param vaga índice da vaga cujo draft-prefill acabou de concluir.
     * @return void
     * @throws std::runtime_error em falha HIP.
     * @llmdoc Chamado logo após depois_da_resposta() e assentar_adiado() em lote_justaposto.h.
     */
    void finalizar_draft_vaga(uint32_t vaga) {
        if (vaga >= vagas_.size()) return;
        bool algum = false;
        for (auto& [ch, ptr] : nos_) {
            if (!ptr->draftPronto && ptr->vagaDraftPendente == int(vaga)) {
                if (!algum) {
                    HIPW_RADIX(hipDeviceSynchronize());
                    algum = true;
                }
                copiar_draft_no_sem_sync(vaga, *ptr);
            }
        }
        if (algum) HIPW_RADIX(hipDeviceSynchronize());
    }

    /**
     * Restaura o estado completo (caches QSA alvo+draft [0, G) + estados recorrentes + metadados HOST) em uma vaga.
     * @param vaga índice da vaga destino.
     * @param posicao G em tokens.
     * @param fnv hash FNV-1a dos G ids.
     * @param outMeta recebe os metadados HOST para LacoServeMTP::retomar_prefixo_externo.
     * @return void
     * @throws std::runtime_error se o nó não existir, se o draft ainda estiver pendente ou em falha HIP.
     * @llmdoc Percorre a cadeia ancestral da raiz até o nó para restaurar cada segmento QSA [inicio, fim) em ordem.
     */
    void restaurar(uint32_t vaga, int32_t posicao, uint64_t fnv, LacoServeMTP::PrefixoGuardado& outMeta) {
        if (vaga >= vagas_.size()) throw std::runtime_error("radix: vaga destino inválida");
        const auto it = nos_.find({posicao, fnv});
        if (it == nos_.end())
            throw std::runtime_error("radix: prefixo ausente para pos=" + std::to_string(posicao));
        No* alvo = it->second.get();

        // Monta cadeia da raiz até o nó alvo.
        std::vector<No*> cadeia;
        for (No* cur = alvo; cur != nullptr; cur = cur->pai) {
            if (!cur->draftPronto) {
                if (cur->vagaDraftPendente >= 0) {
                    finalizar_draft_vaga(uint32_t(cur->vagaDraftPendente));
                }
                if (!cur->draftPronto)
                    throw std::runtime_error("radix: snapshot QSA do draft incompleto para pos=" +
                                             std::to_string(cur->meta.posicao));
            }
            cadeia.push_back(cur);
        }
        std::reverse(cadeia.begin(), cadeia.end());

        const auto t0 = std::chrono::steady_clock::now();
        const auto& vb = vagas_[vaga];
        HIPW_RADIX(hipDeviceSynchronize());
        for (No* seg : cadeia) {
            const int32_t tokensDelta = seg->meta.posicao - seg->inicioQSA;
            for (size_t i = 0; i < vb.qsaAlvo.size(); ++i) {
                const auto& q = vb.qsaAlvo[i];
                const size_t bytesDelta = size_t(q.bytesPorToken * uint64_t(tokensDelta));
                const size_t off = size_t(q.bytesPorToken * uint64_t(seg->inicioQSA));
                HIPW_RADIX(hipMemcpyAsync(reinterpret_cast<uint8_t*>(q.vivo) + off, seg->bufQSAAlvo[i], bytesDelta,
                                          hipMemcpyDeviceToDevice, nullptr));
            }
            for (size_t i = 0; i < vb.qsaDraft.size(); ++i) {
                const auto& q = vb.qsaDraft[i];
                const size_t bytesDelta = size_t(q.bytesPorToken * uint64_t(tokensDelta));
                const size_t off = size_t(q.bytesPorToken * uint64_t(seg->inicioQSA));
                HIPW_RADIX(hipMemcpyAsync(reinterpret_cast<uint8_t*>(q.vivo) + off, seg->bufQSADraft[i], bytesDelta,
                                          hipMemcpyDeviceToDevice, nullptr));
            }
            seg->ultimoUso = ++relogioLRU_;
        }
        for (size_t i = 0; i < vb.recorrentes.size(); ++i) {
            const auto& r = vb.recorrentes[i];
            HIPW_RADIX(hipMemcpyAsync(reinterpret_cast<void*>(r.vivo), alvo->bufRecorrentes[i], size_t(r.bytes),
                                      hipMemcpyDeviceToDevice, nullptr));
        }
        HIPW_RADIX(hipDeviceSynchronize());

        outMeta = alvo->meta;
        ++totalRestauracoes_;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "prefixo_KV_radix restaurado vaga=%u pos=%d fnv=%016llx segmentos=%zu ms=%.2f nos=%zu bytes_MB=%.1f\n",
                     vaga, posicao, (unsigned long long)fnv, cadeia.size(), ms, nos_.size(),
                     double(bytesUsados_) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

private:
    struct No {
        LacoServeMTP::PrefixoGuardado meta;
        No* pai = nullptr;
        int32_t inicioQSA = 0;
        uint32_t filhos = 0;
        uint32_t fixacoes = 0;  ///< `entrar` aceitos pela árvore ainda sem restaurar; positivo = não despejável
        bool chaveColidida = false;  ///< outra guarda trouxe ids diferentes com a mesma chave; fixar recusa o nó
        uint64_t ultimoUso = 0;
        uint64_t bytesProprios = 0;
        bool draftPronto = false;
        int vagaDraftPendente = -1;
        void* blocoUnico = nullptr;
        bool doPool = false;
        std::vector<void*> bufRecorrentes;
        std::vector<void*> bufQSAAlvo;
        std::vector<void*> bufQSADraft;
    };

    /**
     * Blocos fora do pool dos nós despejados por uma guarda, mantidos até ela escolher o bloco do nó novo.
     * @llmdoc Vive só dentro de guardar. O destrutor devolve ao hipFree todo bloco que não foi retirado, então
     *   nenhuma saída da guarda (retorno antecipado ou exceção) vaza memória nem retém bloco além dela.
     */
    class BlocosDespejados {
    public:
        BlocosDespejados() = default;
        BlocosDespejados(const BlocosDespejados&) = delete;
        BlocosDespejados& operator=(const BlocosDespejados&) = delete;

        /**
         * Devolve ao hipFree os blocos que sobraram.
         * @throws Não lança.
         */
        ~BlocosDespejados() { liberar_todos(); }

        /**
         * Recebe o bloco de um nó despejado.
         * @param bloco endereço devolvido pelo hipMalloc do nó
         * @param bytes tamanho exato pedido ao hipMalloc
         * @return void
         * @throws std::bad_alloc se a lista não puder crescer (o bloco continua com quem chamou)
         */
        void acrescentar(void* bloco, uint64_t bytes) { lista_.push_back({bloco, bytes}); }

        /**
         * Devolve ao hipFree todos os blocos guardados.
         * @return void
         * @throws Não lança.
         */
        void liberar_todos() noexcept {
            for (const auto& b : lista_) (void)hipFree(b.bloco);
            lista_.clear();
        }

        /**
         * Mantém um único bloco com exatamente `bytes` (o primeiro encontrado) e devolve os demais ao hipFree.
         * @param bytes tamanho do nó novo
         * @return void
         * @throws Não lança.
         */
        void liberar_exceto_um_de(uint64_t bytes) noexcept {
            bool mantido = false;
            size_t destino = 0;
            for (size_t i = 0; i < lista_.size(); ++i) {
                if (!mantido && lista_[i].bytes == bytes) {
                    lista_[destino++] = lista_[i];
                    mantido = true;
                } else {
                    (void)hipFree(lista_[i].bloco);
                }
            }
            lista_.resize(destino);
        }

        /**
         * Retira da lista o bloco com exatamente `bytes`, passando a posse a quem chama.
         * @param bytes tamanho do nó novo
         * @return void* o bloco retirado, ou nulo se não há bloco desse tamanho
         * @throws Não lança.
         */
        void* retirar_de(uint64_t bytes) noexcept {
            for (size_t i = 0; i < lista_.size(); ++i) {
                if (lista_[i].bytes != bytes) continue;
                void* bloco = lista_[i].bloco;
                lista_.erase(lista_.begin() + std::ptrdiff_t(i));
                return bloco;
            }
            return nullptr;
        }

    private:
        struct Bloco {
            void* bloco = nullptr;
            uint64_t bytes = 0;
        };
        std::vector<Bloco> lista_;
    };

    /**
     * Converte um código HIP de erro em exceção.
     * @param e código devolvido pela chamada HIP
     * @return void
     * @throws std::runtime_error se e for diferente de hipSuccess
     */
    static void HIPW_RADIX(hipError_t e) {
        if (e != hipSuccess)
            throw std::runtime_error(std::string("ArvorePrefixoRadixHIP erro HIP: ") + hipGetErrorString(e));
    }

    /**
     * Devolve o bloco do nó ao pool (ou ao hipFree) e esquece os ponteiros dos bancos.
     * @param no nó cujos bancos são liberados
     * @return void
     * @throws Não lança.
     */
    void liberar_buffers(No& no) noexcept {
        if (no.blocoUnico) {
            if (no.doPool) slotsLivres_.push_back(no.blocoUnico);
            else (void)hipFree(no.blocoUnico);
        }
        no.blocoUnico = nullptr;
        no.doPool = false;
        no.bufRecorrentes.clear();
        no.bufQSAAlvo.clear();
        no.bufQSADraft.clear();
    }

    /**
     * Enfileira no fluxo nulo as cópias do delta QSA do draft da vaga para o nó, sem esperar.
     * @param vaga vaga cujo draft-prefill já cobriu [0, no.meta.posicao)
     * @param no nó que recebe o delta [no.inicioQSA, no.meta.posicao)
     * @return void
     * @throws std::runtime_error falha HIP no enfileiramento
     * @llmdoc Quem chama garante o dispositivo parado antes e espera depois.
     */
    void copiar_draft_no_sem_sync(uint32_t vaga, No& no) {
        const auto& vb = vagas_[vaga];
        const int32_t tokensDelta = no.meta.posicao - no.inicioQSA;
        for (size_t i = 0; i < vb.qsaDraft.size(); ++i) {
            const auto& q = vb.qsaDraft[i];
            const size_t bytesDelta = size_t(q.bytesPorToken * uint64_t(tokensDelta));
            const size_t off = size_t(q.bytesPorToken * uint64_t(no.inicioQSA));
            HIPW_RADIX(hipMemcpyAsync(no.bufQSADraft[i], reinterpret_cast<const uint8_t*>(q.vivo) + off, bytesDelta,
                                      hipMemcpyDeviceToDevice, nullptr));
        }
        no.draftPronto = true;
        no.vagaDraftPendente = -1;
    }

    /**
     * Completa o delta QSA do draft de um nó já existente e espera as cópias.
     * @param vaga vaga cujo draft-prefill já cobriu [0, no.meta.posicao)
     * @param no nó com o draft pendente
     * @return void
     * @throws std::runtime_error falha HIP no enfileiramento ou na espera
     * @llmdoc Só o guardar chama, com o dispositivo já parado pelo GuardaPrefixoServe::guardar (pré-condição do
     *   guardar), então não sincroniza antes das cópias.
     */
    void copiar_draft_no(uint32_t vaga, No& no) {
        copiar_draft_no_sem_sync(vaga, no);
        HIPW_RADIX(hipDeviceSynchronize());
    }

    /**
     * Diz se um nó está na cadeia ancestral de outro (inclusive o próprio).
     * @param candidato nó procurado
     * @param alvo nó de partida da subida pelos pais
     * @return bool verdadeiro se candidato é alvo ou um ancestral dele
     * @throws Não lança.
     */
    bool eh_ancestral(const No* candidato, const No* alvo) const noexcept {
        for (const No* cur = alvo; cur != nullptr; cur = cur->pai) {
            if (cur == candidato) return true;
        }
        return false;
    }

    /**
     * Despeja a folha usada há mais tempo, fora da cadeia ancestral protegida.
     * @param protegerAncestrais nó cujos ancestrais (e ele mesmo) não podem sair; nulo = nenhum protegido
     * @param despejados recebe o bloco da folha quando ele não é do pool (o slot do pool volta à lista livre)
     * @return bool falso se não há folha despejável
     * @throws std::bad_alloc se `despejados` não puder crescer; nesse caso a folha continua na árvore intacta
     * @llmdoc Pula também os nós fixados (fixar), que uma vaga aceita no `entrar` ainda vai restaurar. O bloco fora do
     *   pool não vai ao hipFree aqui: a guarda que despeja decide se o herda (mesmo tamanho) ou o libera.
     */
    bool despejar_folha_lru(const No* protegerAncestrais, BlocosDespejados& despejados) {
        auto vitima = nos_.end();
        for (auto it = nos_.begin(); it != nos_.end(); ++it) {
            if (it->second->filhos != 0 || it->second->fixacoes != 0) continue;
            if (protegerAncestrais && eh_ancestral(it->second.get(), protegerAncestrais)) continue;
            if (vitima == nos_.end() || it->second->ultimoUso < vitima->second->ultimoUso) vitima = it;
        }
        if (vitima == nos_.end()) return false;
        No& no = *vitima->second;
        if (no.blocoUnico && !no.doPool) {
            despejados.acrescentar(no.blocoUnico, no.bytesProprios);
            no.blocoUnico = nullptr;
        }
        if (no.pai && no.pai->filhos > 0) --no.pai->filhos;
        bytesUsados_ -= no.bytesProprios;
        liberar_buffers(no);
        nos_.erase(vitima);
        return true;
    }

    uint32_t contexto_ = 0;
    uint64_t orcamentoBytes_ = 0;
    uint64_t bytesUsados_ = 0;
    uint64_t relogioLRU_ = 0;
    uint64_t totalGuardas_ = 0;
    uint64_t totalRestauracoes_ = 0;
    uint64_t totalBlocosReaproveitados_ = 0;
    void* poolBase_ = nullptr;
    uint64_t bytesSlotPool_ = 0;
    std::vector<void*> slotsLivres_;
    std::vector<VagaBancos> vagas_;
    std::unordered_map<ChaveNo, std::unique_ptr<No>, HashChaveNo> nos_;
};

}  // namespace megakernel::host_win
