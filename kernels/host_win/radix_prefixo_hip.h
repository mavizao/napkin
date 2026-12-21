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
#include <unordered_set>
#include <vector>
#include <hip/hip_runtime.h>
#include "../native/gfx1151/engram/engram_sincrono.h"
#include "modo_serve.h"
#include "pool_paginas_qsa_hip.h"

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
    explicit ArvorePrefixoRadixHIP(uint32_t contexto, uint64_t orcamentoBytes = (2ull << 30), size_t slotsPool = 6,
                                   GerenciadorPoolPaginasQSA* poolPaginas = nullptr)
        : contexto_(contexto), orcamentoBytes_(orcamentoBytes), poolPaginas_(poolPaginas) {
        if (!contexto_ || (contexto_ % 2048u))
            throw std::invalid_argument("ArvorePrefixoRadixHIP requires a positive context that is a multiple of 2048");
        if (slotsPool > 32u)
            throw std::invalid_argument("ArvorePrefixoRadixHIP accepts at most 32 preallocated slots");
        // No modo zero-copy (poolPaginas_ != nullptr), os nós armazenam apenas os estados recorrentes fixos
        // (GDN S_h, conv, PLE ~155 MiB -> slot de 176 MiB); os caches KV QSA ficam no pool compartilhado por page_id.
        const uint64_t BYTES_SLOT = poolPaginas_ ? (176ull << 20) : (340ull << 20);
        constexpr uint64_t RESERVA_POS_RADIX_BYTES = 512ull << 20;
        uint64_t livre = 0, total = 0;
        bool viaDXCore = false;
        const bool infoOk = engram::consultar_folga_gpu_real(livre, total, viaDXCore);
        const uint64_t folgaBytes = infoOk
            ? (livre > RESERVA_POS_RADIX_BYTES ? livre - RESERVA_POS_RADIX_BYTES : 0ull)
            : 0ull;
        if (orcamentoBytes_ > folgaBytes)
            orcamentoBytes_ = folgaBytes;
        if (slotsPool > 0u) {
            const size_t slotsAlvo = std::min<size_t>(slotsPool, size_t(folgaBytes / BYTES_SLOT));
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
        std::printf("serve radix_prefixo modo=%s pool_slots=%zu pool_alocado_slots=%zu orcamento_mb=%.1f folga_gib=%.2f origem=%s\n",
                    poolPaginas_ ? "zero_copy_pool" : "copia_d2d",
                    slotsPool, slotsLivres_.size(), double(orcamentoBytes_) / (1024.0 * 1024.0),
                    double(livre) / 1073741824.0, viaDXCore ? "dxcore" : (infoOk ? "hipMemGetInfo" : "indisponivel"));
        std::fflush(stdout);
    }

    /**
     * Libera todos os blocos GPU retidos na árvore e registra o resumo de telemetria.
     * @llmdoc Chamado no fechamento da troca em lote; garante zero vazamento de hipMalloc.
     */
    ~ArvorePrefixoRadixHIP() {
        if (totalGuardas_ || totalRestauracoes_) {
            std::fprintf(stderr,
                         "prefix_KV_radix summary nodes=%zu guards=%llu restores_cross=%llu bytes_MB=%.1f "
                         "blocks_reused=%llu\n",
                         nos_.size(), (unsigned long long)totalGuardas_, (unsigned long long)totalRestauracoes_,
                         double(bytesUsados_) / (1024.0 * 1024.0), (unsigned long long)totalBlocosReaproveitados_);
            std::fflush(stderr);
        }
        for (auto& [chave, no] : nos_) liberar_buffers_destrutor(*no);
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
        auto eh_raw_qsa = [](const std::string& nome) {
            constexpr char suf[] = ".raw_key_cache";
            constexpr size_t n = sizeof(suf) - 1;
            return nome.size() >= n && nome.compare(nome.size() - n, n, suf) == 0;
        };
        auto eh_cache_qsa = [](const std::string& nome) {
            auto termina = [&](const char* suf) {
                const size_t n = std::char_traits<char>::length(suf);
                return nome.size() >= n && nome.compare(nome.size() - n, n, suf) == 0;
            };
            return termina(".k_cache") || termina(".v_cache") || termina(".compressed_key_cache");
        };
        for (const auto& l : lsAlvo) {
            if (l.categoria != "estado") continue;
            // Pontos de guarda Radix são sempre múltiplos de 2048 (G % 4 == 0): nenhum token incompleto fica no anel raw.
            if (eh_raw_qsa(l.nome)) continue;
            const uint64_t vivo = endAlvo.at(l.buffer);
            if (!vivo || !l.bytes) throw std::runtime_error("radix: target state without an address: " + l.nome);
            if (eh_cache_qsa(l.nome)) {
                if (l.bytes % contexto_)
                    throw std::runtime_error("radix: target QSA cache not divisible by the context: " + l.nome);
                vb.qsaAlvo.push_back({vivo, l.bytes, l.bytes / contexto_, l.nome});
            } else {
                vb.recorrentes.push_back({vivo, l.bytes, l.nome});
            }
        }
        for (const auto& l : lsDraft) {
            if (l.categoria != "estado") continue;
            if (eh_raw_qsa(l.nome) || !eh_cache_qsa(l.nome)) continue;
            const uint64_t vivo = endDraft.at(l.buffer);
            if (!vivo || !l.bytes) throw std::runtime_error("radix: draft QSA cache without an address: " + l.nome);
            if (l.bytes % contexto_)
                throw std::runtime_error("radix: draft QSA cache not divisible by the context: " + l.nome);
            vb.qsaDraft.push_back({vivo, l.bytes, l.bytes / contexto_, l.nome});
        }
        if (vb.recorrentes.empty() || vb.qsaAlvo.empty() || vb.qsaDraft.empty())
            throw std::runtime_error("radix: slot without recurrent states or target/draft QSA caches");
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
            throw std::logic_error("radix: release without a pin for pos=" + std::to_string(posicao));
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
            std::fprintf(stderr, "prefix_KV_radix guard_skipped slot=%u pos=%d reason=collision_fnv fnv=%016llx nodes=%zu\n",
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
        if (!poolPaginas_) {
            for (const auto& q : vb.qsaAlvo) bytesNecessarios += alinhar256(q.bytesPorToken * uint64_t(tokensDelta));
            for (const auto& q : vb.qsaDraft) bytesNecessarios += alinhar256(q.bytesPorToken * uint64_t(tokensDelta));
        }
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
                    std::fprintf(stderr, "prefix_KV_radix guard_skipped slot=%u pos=%d reason=pinned pinned=%zu nodes=%zu\n",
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
            if (poolPaginas_) {
                // Zero-copy CoW: retém os page_ids [inicioQSA/16, meta.posicao/16) e, em nó filho (inicioQSA >= 16),
                // também a página de fronteira privada (inicioQSA/16 - 1) onde o draft gravou o slot inicioQSA - 1.
                auto paginasDelta = poolPaginas_->extrair_intervalo_vaga(
                    vaga, uint32_t(inicioQSA / 16), uint32_t(meta.posicao / 16));
                int32_t fronteiraPai = -1;
                if (pai != nullptr && inicioQSA >= 16) {
                    const auto vf = poolPaginas_->extrair_intervalo_vaga(
                        vaga, uint32_t(inicioQSA / 16 - 1), uint32_t(inicioQSA / 16));
                    fronteiraPai = vf.at(0);
                    std::vector<int32_t> todas = paginasDelta;
                    todas.push_back(fronteiraPai);
                    poolPaginas_->reter_paginas(todas);
                } else {
                    poolPaginas_->reter_paginas(paginasDelta);
                }
                novo->paginasFisicas = std::move(paginasDelta);
                novo->paginaFronteiraPai = fronteiraPai;
            } else {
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
            }
            HIPW_RADIX(hipDeviceSynchronize());
            novo->draftPronto = draftJaPronto;
        } catch (...) {
            if (novo) liberar_buffers_destrutor(*novo);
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
                     "prefix_KV_radix saved slot=%u pos=%d parent=%d fnv=%016llx draft=%s ms=%.2f nodes=%zu bytes_MB=%.1f "
                     "block=%s%s\n",
                     vaga, meta.posicao, inicioQSA, (unsigned long long)meta.fnv, draftJaPronto ? "ready" : "deferred",
                     ms, nos_.size(), double(bytesUsados_) / (1024.0 * 1024.0), origemBloco,
                     poolPaginas_ ? " kv=zero_copy" : "");
        std::fflush(stderr);
    }

    /**
     * Simula sem efeitos colaterais quantas páginas físicas seriam devolvidas ao pool ao descascar todos os nós não
     * fixados da árvore Radix, levando em conta reduções externas de refcount (ex.: prefixos locais de vagas ociosas
     * que também podem ser despejados).
     *
     * @param refDescExternos mapa `page_id -> decremento` de páginas que já perderiam referências fora da árvore Radix
     * @return size_t páginas adicionais (além das já zeradas por `refDescExternos`) liberáveis pela árvore Radix
     * @throws std::bad_alloc em falha de lista temporária
     * @llmdoc Usado por `GerenciadorPoolPaginasQSA::garantir_capacidade_admissao` no `entrar` para prever exatamente a
     *   capacidade recuperável sem despejar nenhum nó antes de admitir a requisição.
     */
    size_t contar_despejaveis(const std::unordered_map<int32_t, uint32_t>& refDescExternos) const {
        if (!poolPaginas_ || nos_.empty()) return 0u;
        std::unordered_map<const No*, uint32_t> filhosSim;
        filhosSim.reserve(nos_.size());
        std::vector<const No*> fila;
        fila.reserve(nos_.size());
        for (const auto& [ch, ptr] : nos_) {
            const No* n = ptr.get();
            filhosSim[n] = n->filhos;
            if (n->filhos == 0u && n->fixacoes == 0u) fila.push_back(n);
        }
        std::unordered_map<int32_t, uint32_t> refDelta;
        size_t totalLiberaveis = 0u;
        size_t cursor = 0u;
        while (cursor < fila.size()) {
            const No* n = fila[cursor++];
            auto contabilizar = [&](int32_t p) {
                const uint32_t rc = poolPaginas_->refcount_pagina(p);
                if (rc == 0u) return;
                const auto itExt = refDescExternos.find(p);
                const uint32_t descExt = (itExt != refDescExternos.end()) ? itExt->second : 0u;
                if (descExt >= rc) return;  // já contabilizada como liberável pelo despejo externo
                const uint32_t d = ++refDelta[p];
                if (descExt + d == rc) ++totalLiberaveis;
            };
            for (const int32_t p : n->paginasFisicas) contabilizar(p);
            if (n->paginaFronteiraPai >= 0) contabilizar(n->paginaFronteiraPai);
            if (n->pai) {
                auto itP = filhosSim.find(n->pai);
                if (itP != filhosSim.end() && itP->second > 0u) {
                    if (--itP->second == 0u && n->pai->fixacoes == 0u) fila.push_back(n->pai);
                }
            }
        }
        return totalLiberaveis;
    }

    /**
     * Despeja folhas LRU da árvore Radix até devolver pelo menos `paginasNecessarias` páginas físicas ao pool.
     * @param paginasNecessarias quantidade mínima de páginas livres exigidas pelo pool
     * @return bool verdadeiro se o pool atingiu ou superou o acréscimo pedido
     * @throws std::bad_alloc em falha de lista temporária
     * @throws std::runtime_error em inconsistência de refcount no pool ao soltar páginas
     * @llmdoc Antes de despejar qualquer nó, simula sem efeitos colaterais o descascamento topológico de todos os nós
     *   não fixados e conta quantas páginas físicas realmente cairão a `refcount == 0` (ignorando páginas retidas por
     *   vagas ativas ou prefixos locais). Se o total recuperável for menor que `paginasNecessarias`, devolve `false`
     *   imediatamente preservando 100% da árvore intacta; caso contrário, despeja apenas folhas pertencentes a subárvores
     *   que efetivamente devolvem páginas ao pool.
     */
    bool despejar_para_paginas(size_t paginasNecessarias) {
        if (!poolPaginas_ || !paginasNecessarias) return true;

        std::unordered_map<const No*, uint32_t> filhosSim;
        filhosSim.reserve(nos_.size());
        std::vector<const No*> fila;
        fila.reserve(nos_.size());
        for (const auto& [ch, ptr] : nos_) {
            const No* n = ptr.get();
            filhosSim[n] = n->filhos;
            if (n->filhos == 0u && n->fixacoes == 0u) fila.push_back(n);
        }

        std::unordered_map<int32_t, uint32_t> refDelta;
        std::unordered_set<const No*> liberouDireto;
        std::vector<const No*> ordemSim;
        ordemSim.reserve(nos_.size());
        size_t totalLiberaveis = 0u;
        size_t cursor = 0u;
        while (cursor < fila.size()) {
            const No* n = fila[cursor++];
            ordemSim.push_back(n);
            bool liberouAqui = false;
            auto contabilizar = [&](int32_t p) {
                const uint32_t rc = poolPaginas_->refcount_pagina(p);
                if (rc == 0u) return;
                const uint32_t d = ++refDelta[p];
                if (d == rc) {
                    ++totalLiberaveis;
                    liberouAqui = true;
                }
            };
            for (const int32_t p : n->paginasFisicas) contabilizar(p);
            if (n->paginaFronteiraPai >= 0) contabilizar(n->paginaFronteiraPai);
            if (liberouAqui) liberouDireto.insert(n);
            if (n->pai) {
                auto itP = filhosSim.find(n->pai);
                if (itP != filhosSim.end() && itP->second > 0u) {
                    if (--itP->second == 0u && n->pai->fixacoes == 0u) fila.push_back(n->pai);
                }
            }
        }
        if (totalLiberaveis < paginasNecessarias) return false;

        // Marca apenas nós cuja remoção libera páginas diretamente ou desbloqueia um ancestral que libera páginas.
        std::unordered_set<const No*> nosUteis;
        for (const No* n : ordemSim) {
            bool util = liberouDireto.count(n) != 0u;
            for (const No* anc = n->pai; !util && anc != nullptr; anc = anc->pai) {
                if (liberouDireto.count(anc) != 0u) util = true;
            }
            if (util) nosUteis.insert(n);
        }

        const size_t alvo = poolPaginas_->paginas_livres() + paginasNecessarias;
        BlocosDespejados despejados;
        while (poolPaginas_->paginas_livres() < alvo) {
            if (!despejar_folha_lru(nullptr, despejados, &nosUteis)) return false;
        }
        return true;
    }

    /**
     * Completa o snapshot dos caches QSA do draft para qualquer nó pendente produzido pela vaga.
     * @param vaga índice da vaga cujo draft-prefill acabou de concluir.
     * @return void
     * @throws std::runtime_error em falha HIP.
     * @llmdoc No modo zero-copy, alvo e draft compartilham o mesmo `page_id`, então basta marcar `draftPronto = true`
     *   sem copiar nenhum byte de GPU; no modo legado, copia o delta QSA do draft.
     */
    void finalizar_draft_vaga(uint32_t vaga) {
        if (vaga >= vagas_.size()) return;
        if (poolPaginas_) {
            for (auto& [ch, ptr] : nos_) {
                if (!ptr->draftPronto && ptr->vagaDraftPendente == int(vaga)) {
                    ptr->draftPronto = true;
                    ptr->vagaDraftPendente = -1;
                }
            }
            return;
        }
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
     * @param paginasAlcance páginas lógicas totais necessárias para a nova requisição (usado no modo zero-copy; 0 = contexto inteiro).
     * @return void
     * @throws RecusaProtocolo se o pool compartilhado não tiver páginas livres para a cauda após despejo LRU.
     * @throws std::runtime_error se o nó não existir, se o draft ainda estiver pendente ou em falha HIP.
     * @llmdoc No modo zero-copy, concatena os `page_id`s da cadeia ancestral e chama `poolPaginas_->preparar_vaga`
     *   (0 B copiados de KV QSA); copia apenas `bufRecorrentes` (~155 MiB).
     */
    void restaurar(uint32_t vaga, int32_t posicao, uint64_t fnv, LacoServeMTP::PrefixoGuardado& outMeta,
                   uint32_t paginasAlcance = 0) {
        if (vaga >= vagas_.size()) throw std::runtime_error("radix: invalid destination slot");
        const auto it = nos_.find({posicao, fnv});
        if (it == nos_.end())
            throw std::runtime_error("radix: prefix missing for pos=" + std::to_string(posicao));
        No* alvo = it->second.get();

        // Monta cadeia da raiz até o nó alvo.
        std::vector<No*> cadeia;
        for (No* cur = alvo; cur != nullptr; cur = cur->pai) {
            if (!cur->draftPronto) {
                if (!poolPaginas_ && cur->vagaDraftPendente >= 0) {
                    finalizar_draft_vaga(uint32_t(cur->vagaDraftPendente));
                }
                if (!cur->draftPronto)
                    throw std::runtime_error("radix: incomplete draft QSA snapshot for pos=" +
                                             std::to_string(cur->meta.posicao));
            }
            cadeia.push_back(cur);
        }
        std::reverse(cadeia.begin(), cadeia.end());

        const auto t0 = std::chrono::steady_clock::now();
        const auto& vb = vagas_[vaga];
        if (poolPaginas_) {
            std::vector<int32_t> paginasPrefixo;
            paginasPrefixo.reserve(size_t(posicao / 16));
            for (No* seg : cadeia) {
                if (seg->paginaFronteiraPai >= 0) {
                    const size_t idxFronteira = size_t(seg->inicioQSA / 16 - 1);
                    if (seg->inicioQSA < 16 || idxFronteira >= paginasPrefixo.size())
                        throw std::runtime_error("radix: invalid CoW boundary index in the restore");
                    paginasPrefixo[idxFronteira] = seg->paginaFronteiraPai;
                }
                paginasPrefixo.insert(paginasPrefixo.end(), seg->paginasFisicas.begin(), seg->paginasFisicas.end());
                seg->ultimoUso = ++relogioLRU_;
            }
            poolPaginas_->preparar_vaga(vaga, paginasAlcance, paginasPrefixo);
            HIPW_RADIX(hipDeviceSynchronize());
            for (size_t i = 0; i < vb.recorrentes.size(); ++i) {
                const auto& r = vb.recorrentes[i];
                HIPW_RADIX(hipMemcpyAsync(reinterpret_cast<void*>(r.vivo), alvo->bufRecorrentes[i], size_t(r.bytes),
                                          hipMemcpyDeviceToDevice, nullptr));
            }
            HIPW_RADIX(hipDeviceSynchronize());
        } else {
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
        }

        outMeta = alvo->meta;
        ++totalRestauracoes_;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "prefix_KV_radix restored slot=%u pos=%d fnv=%016llx segments=%zu ms=%.2f nodes=%zu bytes_MB=%.1f%s\n",
                     vaga, posicao, (unsigned long long)fnv, cadeia.size(), ms, nos_.size(),
                     double(bytesUsados_) / (1024.0 * 1024.0), poolPaginas_ ? " kv=zero_copy" : "");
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
        std::vector<int32_t> paginasFisicas;  ///< Fase 3: page_ids retidos no pool compartilhado [inicioQSA/16, pos/16)
        int32_t paginaFronteiraPai = -1;      ///< Fase 3 CoW: page_id privado da fronteira (inicioQSA/16 - 1) em nó filho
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
            throw std::runtime_error(std::string("ArvorePrefixoRadixHIP HIP error: ") + hipGetErrorString(e));
    }

    /**
     * Devolve o bloco do nó ao pool (ou ao hipFree), solta as páginas do pool compartilhado e limpa os ponteiros.
     * @param no nó cujos bancos são liberados
     * @return void
     * @throws std::runtime_error em inconsistência de `refcount` ao soltar páginas do pool (fail-loud)
     * @llmdoc Em caminhos operacionais (`despejar_folha_lru`), qualquer inconsistência de `refcount` propaga exceção
     *   imediatamente sem mascarar corrupção do pool.
     */
    void liberar_buffers(No& no) {
        if (poolPaginas_) {
            std::vector<int32_t> soltar = no.paginasFisicas;
            if (no.paginaFronteiraPai >= 0) soltar.push_back(no.paginaFronteiraPai);
            if (!soltar.empty()) {
                (void)poolPaginas_->soltar_paginas(soltar);
                no.paginasFisicas.clear();
                no.paginaFronteiraPai = -1;
            }
        }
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
     * Variante `noexcept` de `liberar_buffers` exclusiva para destrutor e rollback de exceção, registrando qualquer
     * inconsistência de `refcount` no `stderr` (nunca silenciosa).
     * @param no nó cujos bancos são liberados
     * @return void
     * @throws Não lança.
     */
    void liberar_buffers_destrutor(No& no) noexcept {
        try {
            liberar_buffers(no);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL ERROR radix: failed to release pool pages on close: %s\n", e.what());
            std::fflush(stderr);
            no.paginasFisicas.clear();
            no.paginaFronteiraPai = -1;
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
        if (poolPaginas_) {
            no.draftPronto = true;
            no.vagaDraftPendente = -1;
            return;
        }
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
     * Despeja a folha usada há mais tempo, fora da cadeia ancestral protegida e opcionalmente restrita a `permitidos`.
     * @param protegerAncestrais nó cujos ancestrais (e ele mesmo) não podem sair; nulo = nenhum protegido
     * @param despejados recebe o bloco da folha quando ele não é do pool (o slot do pool volta à lista livre)
     * @param permitidos conjunto opcional de nós elegíveis (quando não nulo, só despeja folhas presentes nele)
     * @return bool falso se não há folha despejável
     * @throws std::bad_alloc se `despejados` não puder crescer; nesse caso a folha continua na árvore intacta
     * @throws std::runtime_error em inconsistência de `refcount` no pool ao soltar páginas
     * @llmdoc Pula também os nós fixados (fixar), que uma vaga aceita no `entrar` ainda vai restaurar. O bloco fora do
     *   pool não vai ao hipFree aqui: a guarda que despeja decide se o herda (mesmo tamanho) ou o libera.
     */
    bool despejar_folha_lru(const No* protegerAncestrais, BlocosDespejados& despejados,
                            const std::unordered_set<const No*>* permitidos = nullptr) {
        auto vitima = nos_.end();
        for (auto it = nos_.begin(); it != nos_.end(); ++it) {
            if (it->second->filhos != 0 || it->second->fixacoes != 0) continue;
            if (permitidos && permitidos->count(it->second.get()) == 0u) continue;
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
    GerenciadorPoolPaginasQSA* poolPaginas_ = nullptr;
    std::vector<void*> slotsLivres_;
    std::vector<VagaBancos> vagas_;
    std::unordered_map<ChaveNo, std::unique_ptr<No>, HashChaveNo> nos_;
};

}  // namespace megakernel::host_win
