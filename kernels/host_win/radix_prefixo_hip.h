/**
 * Radix Prefix Cache compartilhado em RAM unificada para o lote justaposto (δ = 0 bit-exato).
 *
 * Responsabilidades:
 * - manter uma árvore de prefixos, cada um terminado no fim de uma página da QSA, compartilhada entre as vagas do lote;
 * - guardar em cada nó, num slot de um pool pré-alocado com despejo LRU de folhas, os estados recorrentes (GDN S_h,
 *   conv, PLE) e os metadados HOST (LacoServeMTP), e reter no pool de páginas as páginas da QSA (alvo e draft) que o nó
 *   acrescenta ao pai;
 * - restaurar qualquer nó em qualquer vaga livre: as páginas da QSA vão por referência, sem cópia, e os estados
 *   recorrentes por cópia D2D;
 * - distinguir prefixos com os mesmos ids e imagens diferentes pela assinatura multimodal (VISAO-PREFILL), na chave,
 *   na deduplicação e na escolha do ancestral.
 *
 * @package megakernel.host_win
 * @llmdoc Instanciado após o nível quente Engram e após todos os executores e capturas obrigatórios da troca,
 *   limitando o pool pré-alocado à folga real de memória da GPU (com reserva mínima de segurança). O destrutor devolve
 *   o pool com hipFree. As cópias D2D usam o stream padrão com sincronização nas fronteiras de guarda e restauração,
 *   sempre fora do laço quente de decode.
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
 * Árvore Radix compartilhada de snapshots de prefixo (páginas da QSA, estados recorrentes e metadados HOST).
 */
class ArvorePrefixoRadixHIP {
public:
    /** Descritor de um banco recorrente (estado fora dos caches QSA) de uma vaga. */
    struct BancoRecorrente {
        uint64_t vivo = 0;
        uint64_t guardado = 0;  ///< cópia no banco do prefixo da vaga, o estado na posição guardada
        uint64_t bytes = 0;
        std::string nome;
    };

    /** Estados recorrentes vivos de uma vaga. */
    struct VagaBancos {
        std::vector<BancoRecorrente> recorrentes;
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
     * Inicializa a árvore Radix com o pool de slots pré-alocado, limitado à folga real de VRAM da troca.
     * @param slotsPool quantidade de slots pedidos na abertura (1..32)
     * @param poolPaginas pool compartilhado de páginas da QSA, vivo enquanto a árvore existir
     * @throws std::invalid_argument slotsPool fora de 1..32
     * @throws std::runtime_error memória livre da GPU ilegível
     * @llmdoc Deixa reserva mínima de 512 MiB depois do pool e recua um slot por vez se o driver recusar o tamanho
     *   pedido (reservando 1 slot extra de margem física após a recusa). Com zero slots a árvore não guarda nada. Cada
     *   vaga é registrada em seguida via registrar_vaga().
     */
    ArvorePrefixoRadixHIP(size_t slotsPool, GerenciadorPoolPaginasQSA& poolPaginas) : poolPaginas_(poolPaginas) {
        if (!slotsPool || slotsPool > 32u)
            throw std::invalid_argument("ArvorePrefixoRadixHIP requires 1 to 32 preallocated slots");
        constexpr uint64_t RESERVA_POS_RADIX_BYTES = 512ull << 20;
        uint64_t livre = 0, total = 0;
        bool viaDXCore = false;
        if (!engram::consultar_folga_gpu_real(livre, total, viaDXCore))
            throw std::runtime_error("radix: free GPU memory is not readable");
        const uint64_t folgaBytes = livre > RESERVA_POS_RADIX_BYTES ? livre - RESERVA_POS_RADIX_BYTES : 0ull;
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
                slotsLivres_.reserve(n);
                for (size_t i = 0; i < n; ++i)
                    slotsLivres_.push_back(static_cast<uint8_t*>(poolBase_) + i * BYTES_SLOT);
                break;
            }
            (void)hipGetLastError();
            falhouTentativa = true;
            --n;
        }
        std::printf("serve radix_prefixo pool_slots=%zu pool_alocado_slots=%zu folga_gib=%.2f origem=%s\n",
                    slotsPool, slotsLivres_.size(), double(livre) / 1073741824.0, viaDXCore ? "dxcore" : "hipMemGetInfo");
        std::fflush(stdout);
    }

    /**
     * Solta as páginas de todos os nós, devolve o pool de slots e registra o resumo de telemetria.
     * @llmdoc Chamado no fechamento da troca em lote; garante zero vazamento de hipMalloc.
     */
    ~ArvorePrefixoRadixHIP() {
        if (totalGuardas_ || totalRestauracoes_) {
            std::fprintf(stderr, "prefix_KV_radix summary nodes=%zu guards=%llu restores_cross=%llu\n", nos_.size(),
                         (unsigned long long)totalGuardas_, (unsigned long long)totalRestauracoes_);
            std::fflush(stderr);
        }
        for (auto& [chave, no] : nos_) liberar_buffers_destrutor(*no);
        nos_.clear();
        if (poolBase_) (void)hipFree(poolBase_);
    }

    /**
     * Quantos nós a árvore consegue guardar ao mesmo tempo.
     * @return size_t lugares alocados, que podem ser menos que os pedidos (0 sem memória)
     * @throws Não lança.
     * @llmdoc Vai na linha de prontidão (`radix_lugares`): o espelho do servidor tem o mesmo tamanho e repete a regra de
     *   despejo de `guardar`, `restaurar` e `despejar_folha_lru`. Mudar a regra aqui exige mudar `ArvorePrefixoRadix`.
     */
    size_t lugares() const noexcept { return slotsLivres_.size() + nos_.size(); }

    ArvorePrefixoRadixHIP(const ArvorePrefixoRadixHIP&) = delete;
    ArvorePrefixoRadixHIP& operator=(const ArvorePrefixoRadixHIP&) = delete;

    /**
     * Registra os estados recorrentes vivos de uma vaga.
     * @param vaga índice da vaga (0..N-1).
     * @param lsAlvo ligações do programa alvo M1 da vaga.
     * @param endAlvo endereços vinculados do alvo M1.
     * @param enderecoGuardado endereço, no banco do prefixo da vaga, da cópia de um estado recorrente pelo nome.
     * @return void
     * @throws std::runtime_error estado sem endereço, vaga sem estado recorrente ou estados que não cabem num slot
     * @llmdoc Deve ser chamado uma vez por vaga antes do início do protocolo. Os caches da QSA ficam no pool de páginas.
     */
    template <class LigacaoT>
    void registrar_vaga(uint32_t vaga, const std::vector<LigacaoT>& lsAlvo, const std::vector<uint64_t>& endAlvo,
                        const std::function<uint64_t(const std::string&)>& enderecoGuardado) {
        if (vaga >= vagas_.size()) vagas_.resize(vaga + 1);
        auto& vb = vagas_[vaga];
        vb.recorrentes.clear();
        uint64_t bytesNo = 0;
        for (const auto& l : lsAlvo) {
            // Pontos de guarda Radix são sempre múltiplos de 16 (G % 4 == 0): nenhum token incompleto fica no anel raw.
            if (l.categoria != "estado" || l.nome.ends_with(".raw_key_cache") || l.nome.ends_with(".k_cache") ||
                l.nome.ends_with(".v_cache") || l.nome.ends_with(".compressed_key_cache"))
                continue;
            const uint64_t vivo = endAlvo.at(l.buffer);
            if (!vivo || !l.bytes) throw std::runtime_error("radix: target state without an address: " + l.nome);
            vb.recorrentes.push_back({vivo, enderecoGuardado(l.nome), l.bytes, l.nome});
            bytesNo += alinhar256(l.bytes);
        }
        if (vb.recorrentes.empty() || bytesNo > BYTES_SLOT)
            throw std::runtime_error("radix: recurrent states of the slot do not fit a tree slot (" +
                                     std::to_string(bytesNo) + " bytes)");
    }

    /**
     * Fixa o nó (posicao, fnv), se existir, para que nenhuma guarda o despeje até ser solto.
     * @param posicao G em tokens (múltiplo de 16).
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
     * Guarda um nó na árvore Radix a partir do banco do prefixo e dos caches da QSA da vaga produtora.
     * @param vaga índice da vaga produtora.
     * @param meta metadados HOST do prefixo recém-guardado pelo LacoServeMTP.
     * @param draftJaPronto verdadeiro se o draft-prefill de [0, meta.posicao) já rodou nesta vaga.
     * @return void
     * @throws std::runtime_error em falha HIP ou vaga inválida.
     * @llmdoc Deduplica contra o ancestral mais profundo já existente na árvore: o nó retém só as páginas da QSA de
     *   [pai.pos, G). Sem slot livre, despeja a folha usada há mais tempo. Nó fixado (fixar) nunca é despejado: sem folha
     *   despejável a guarda é pulada e, se havia nó fixado, a linha `prefix_KV_radix guard_skipped` vai ao stderr.
     *   Colisão do FNV-1a (a chave já existe com outros ids ou outra assinatura multimodal): a guarda é pulada com a
     *   linha `prefix_KV_radix guard_skipped ... reason=collision_fnv`, o nó antigo continua inteiro (slot, filhos e
     *   contadores) e fica marcado como colidido, e fixar passa a recusar essa chave. Sobrescrever o nó perderia o slot
     *   dele e deixaria os filhos apontando para memória liberada. O slot tomado não tem leitor nem escritor pendente:
     *   toda cópia da árvore termina com hipDeviceSynchronize e o dispositivo chega parado à guarda.
     *   Exceção depois do despejo (bad_alloc do mapa, do nó ou dos vetores, ou falha HIP): o nó novo não entra no
     *   mapa, o slot tomado volta ao pool, o contador de filhos do pai fica como estava, e os nós já despejados
     *   continuam fora.
     *   Pré-condição: chamado logo depois do LacoServeMTP::guardar_prefixo da mesma vaga, cujo
     *   GuardaPrefixoServe::guardar devolve o dispositivo parado e nada é enfileirado entre os dois; por isso as
     *   cópias entram no fluxo nulo sem sincronização antes e só esperam depois da última.
     */
    void guardar(uint32_t vaga, const LacoServeMTP::PrefixoGuardado& meta, bool draftJaPronto) {
        if (vaga >= vagas_.size() || !meta.posicao || (meta.posicao % SUBBLOCO_PREFIXO_GUARDADO) != 0) return;
        const ChaveNo chave{meta.posicao, meta.fnv};
        const auto itExistente = nos_.find(chave);
        if (itExistente != nos_.end()) {
            auto& no = *itExistente->second;
            if (no.meta.ids == meta.ids && no.meta.assinatura == meta.assinatura) {
                no.ultimoUso = ++relogioLRU_;
                if (draftJaPronto) {
                    no.draftPronto = true;
                    no.vagaDraftPendente = -1;
                }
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
        const auto& vb = vagas_[vaga];
        if (!poolBase_) return;

        // Despeja folhas LRU (exceto ancestrais do novo nó) até haver slot no pool.
        while (slotsLivres_.empty()) {
            if (!despejar_folha_lru(pai)) {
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

        // Lugar do nó novo no mapa antes de tomar slot ou contador: o bad_alloc do nó do mapa ou do rehash sai daqui sem
        // nada tomado. O lugar fica vazio só até o fim desta guarda (nada percorre o mapa nesse intervalo) e qualquer
        // saída por exceção daqui em diante o apaga e devolve o slot tomado.
        const auto lugar = nos_.try_emplace(chave).first;
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<No> novo;
        try {
            novo = std::make_unique<No>();
            novo->meta = meta;
            novo->pai = pai;
            novo->inicioQSA = inicioQSA;
            novo->ultimoUso = ++relogioLRU_;
            novo->vagaDraftPendente = draftJaPronto ? -1 : int(vaga);
            novo->slot = slotsLivres_.back();
            slotsLivres_.pop_back();
            uint8_t* cursor = static_cast<uint8_t*>(novo->slot);
            novo->bufRecorrentes.reserve(vb.recorrentes.size());
            for (const auto& r : vb.recorrentes) {
                void* p = cursor;
                cursor += alinhar256(r.bytes);
                novo->bufRecorrentes.push_back(p);
                HIPW_RADIX(hipMemcpyAsync(p, reinterpret_cast<const void*>(r.guardado), size_t(r.bytes),
                                          hipMemcpyDeviceToDevice, nullptr));
            }
            // Retém os page_ids [inicioQSA/16, meta.posicao/16) e, em nó filho, também a página de fronteira privada
            // (inicioQSA/16 - 1) onde o draft gravou o slot inicioQSA - 1.
            auto paginasDelta = poolPaginas_.extrair_intervalo_vaga(
                vaga, uint32_t(inicioQSA / 16), uint32_t(meta.posicao / 16));
            int32_t fronteiraPai = -1;
            if (pai != nullptr) {
                fronteiraPai = poolPaginas_.extrair_intervalo_vaga(
                    vaga, uint32_t(inicioQSA / 16 - 1), uint32_t(inicioQSA / 16)).at(0);
                std::vector<int32_t> todas = paginasDelta;
                todas.push_back(fronteiraPai);
                poolPaginas_.reter_paginas(todas);
            } else {
                poolPaginas_.reter_paginas(paginasDelta);
            }
            novo->paginasFisicas = std::move(paginasDelta);
            novo->paginaFronteiraPai = fronteiraPai;
            HIPW_RADIX(hipDeviceSynchronize());
            novo->draftPronto = draftJaPronto;
        } catch (...) {
            if (novo) liberar_buffers_destrutor(*novo);
            nos_.erase(lugar);
            throw;
        }

        lugar->second = std::move(novo);
        if (pai) ++pai->filhos;
        ++totalGuardas_;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "prefix_KV_radix saved slot=%u pos=%d parent=%d fnv=%016llx draft=%s ms=%.2f nodes=%zu\n",
                     vaga, meta.posicao, inicioQSA, (unsigned long long)meta.fnv, draftJaPronto ? "ready" : "deferred",
                     ms, nos_.size());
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
        if (nos_.empty()) return 0u;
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
                const uint32_t rc = poolPaginas_.refcount_pagina(p);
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
        if (!paginasNecessarias) return true;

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
                const uint32_t rc = poolPaginas_.refcount_pagina(p);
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

        const size_t alvo = poolPaginas_.paginas_livres() + paginasNecessarias;
        while (poolPaginas_.paginas_livres() < alvo) {
            if (!despejar_folha_lru(nullptr, &nosUteis)) return false;
        }
        return true;
    }

    /**
     * Marca como pronto o draft de todo nó pendente produzido pela vaga.
     * @param vaga índice da vaga cujo draft-prefill acabou de concluir.
     * @return void
     * @throws Não lança.
     * @llmdoc Alvo e draft compartilham o mesmo `page_id`, então nenhum byte de GPU é copiado.
     */
    void finalizar_draft_vaga(uint32_t vaga) noexcept {
        for (auto& [ch, ptr] : nos_) {
            if (!ptr->draftPronto && ptr->vagaDraftPendente == int(vaga)) {
                ptr->draftPronto = true;
                ptr->vagaDraftPendente = -1;
            }
        }
    }

    /**
     * Restaura o estado completo (caches QSA alvo+draft [0, G) + estados recorrentes + metadados HOST) em uma vaga.
     * @param vaga índice da vaga destino.
     * @param posicao G em tokens.
     * @param fnv hash FNV-1a dos G ids.
     * @param outMeta recebe os metadados HOST para LacoServeMTP::retomar_prefixo_externo.
     * @param paginasAlcance páginas lógicas totais necessárias para a nova requisição.
     * @return void
     * @throws RecusaProtocolo se o pool compartilhado não tiver páginas livres para a cauda após despejo LRU.
     * @throws std::runtime_error se o nó não existir, se o draft ainda estiver pendente ou em falha HIP.
     * @llmdoc Concatena os `page_id`s da cadeia ancestral e chama `poolPaginas_.preparar_vaga` (0 B copiados da QSA);
     *   copia apenas `bufRecorrentes`.
     */
    void restaurar(uint32_t vaga, int32_t posicao, uint64_t fnv, LacoServeMTP::PrefixoGuardado& outMeta,
                   uint32_t paginasAlcance) {
        if (vaga >= vagas_.size()) throw std::runtime_error("radix: invalid destination slot");
        const auto it = nos_.find({posicao, fnv});
        if (it == nos_.end())
            throw std::runtime_error("radix: prefix missing for pos=" + std::to_string(posicao));
        No* alvo = it->second.get();

        // Monta cadeia da raiz até o nó alvo.
        std::vector<No*> cadeia;
        for (No* cur = alvo; cur != nullptr; cur = cur->pai) {
            if (!cur->draftPronto)
                throw std::runtime_error("radix: incomplete draft QSA snapshot for pos=" +
                                         std::to_string(cur->meta.posicao));
            cadeia.push_back(cur);
        }
        std::reverse(cadeia.begin(), cadeia.end());

        const auto t0 = std::chrono::steady_clock::now();
        const auto& vb = vagas_[vaga];
        std::vector<int32_t> paginasPrefixo;
        paginasPrefixo.reserve(size_t(posicao / 16));
        for (No* seg : cadeia) {
            if (seg->paginaFronteiraPai >= 0) {
                const size_t idxFronteira = size_t(seg->inicioQSA / 16 - 1);
                if (idxFronteira >= paginasPrefixo.size())
                    throw std::runtime_error("radix: invalid CoW boundary index in the restore");
                paginasPrefixo[idxFronteira] = seg->paginaFronteiraPai;
            }
            paginasPrefixo.insert(paginasPrefixo.end(), seg->paginasFisicas.begin(), seg->paginasFisicas.end());
            seg->ultimoUso = ++relogioLRU_;
        }
        poolPaginas_.preparar_vaga(vaga, paginasAlcance, paginasPrefixo);
        HIPW_RADIX(hipDeviceSynchronize());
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
                     "prefix_KV_radix restored slot=%u pos=%d fnv=%016llx segments=%zu ms=%.2f nodes=%zu\n",
                     vaga, posicao, (unsigned long long)fnv, cadeia.size(), ms, nos_.size());
        std::fflush(stderr);
    }

private:
    /** Tamanho de um slot do pool; os estados recorrentes de um nó cabem nele (conferido em registrar_vaga). */
    static constexpr uint64_t BYTES_SLOT = 176ull << 20;

    /** Um nó da árvore: metadados HOST, slot com os estados recorrentes e páginas da QSA que ele acrescenta ao pai. */
    struct No {
        LacoServeMTP::PrefixoGuardado meta;
        No* pai = nullptr;
        int32_t inicioQSA = 0;
        uint32_t filhos = 0;
        uint32_t fixacoes = 0;  ///< `entrar` aceitos pela árvore ainda sem restaurar; positivo = não despejável
        bool chaveColidida = false;  ///< outra guarda trouxe ids diferentes com a mesma chave; fixar recusa o nó
        uint64_t ultimoUso = 0;
        bool draftPronto = false;
        int vagaDraftPendente = -1;
        void* slot = nullptr;
        std::vector<void*> bufRecorrentes;
        std::vector<int32_t> paginasFisicas;  ///< page_ids retidos no pool compartilhado [inicioQSA/16, pos/16)
        int32_t paginaFronteiraPai = -1;      ///< page_id privado da fronteira (inicioQSA/16 - 1) em nó filho
    };

    /**
     * Arredonda para o múltiplo de 256 seguinte.
     * @param x bytes
     * @return uint64_t
     */
    static constexpr uint64_t alinhar256(uint64_t x) { return (x + 255ull) & ~255ull; }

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
     * Devolve o slot do nó, solta as páginas do pool compartilhado e limpa os ponteiros.
     * @param no nó cujos bancos são liberados
     * @return void
     * @throws std::runtime_error em inconsistência de `refcount` ao soltar páginas do pool (fail-loud)
     * @llmdoc Em caminhos operacionais (`despejar_folha_lru`), qualquer inconsistência de `refcount` propaga exceção
     *   imediatamente sem mascarar corrupção do pool.
     */
    void liberar_buffers(No& no) {
        std::vector<int32_t> soltar = no.paginasFisicas;
        if (no.paginaFronteiraPai >= 0) soltar.push_back(no.paginaFronteiraPai);
        if (!soltar.empty()) {
            (void)poolPaginas_.soltar_paginas(soltar);
            no.paginasFisicas.clear();
            no.paginaFronteiraPai = -1;
        }
        devolver_slot(no);
    }

    /**
     * Devolve o slot do nó à lista livre.
     * @param no nó cujo slot volta; sem slot, nada muda
     * @return void
     */
    void devolver_slot(No& no) {
        if (no.slot) slotsLivres_.push_back(no.slot);
        no.slot = nullptr;
        no.bufRecorrentes.clear();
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
            devolver_slot(no);
        }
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
     * @param permitidos conjunto opcional de nós elegíveis (quando não nulo, só despeja folhas presentes nele)
     * @return bool falso se não há folha despejável
     * @throws std::runtime_error em inconsistência de `refcount` no pool ao soltar páginas
     * @llmdoc Pula também os nós fixados (fixar), que uma vaga aceita no `entrar` ainda vai restaurar.
     */
    bool despejar_folha_lru(const No* protegerAncestrais, const std::unordered_set<const No*>* permitidos = nullptr) {
        auto vitima = nos_.end();
        for (auto it = nos_.begin(); it != nos_.end(); ++it) {
            if (it->second->filhos != 0 || it->second->fixacoes != 0) continue;
            if (permitidos && permitidos->count(it->second.get()) == 0u) continue;
            if (protegerAncestrais && eh_ancestral(it->second.get(), protegerAncestrais)) continue;
            if (vitima == nos_.end() || it->second->ultimoUso < vitima->second->ultimoUso) vitima = it;
        }
        if (vitima == nos_.end()) return false;
        No& no = *vitima->second;
        if (no.pai) --no.pai->filhos;
        liberar_buffers(no);
        nos_.erase(vitima);
        return true;
    }

    uint64_t relogioLRU_ = 0;
    uint64_t totalGuardas_ = 0;
    uint64_t totalRestauracoes_ = 0;
    void* poolBase_ = nullptr;
    GerenciadorPoolPaginasQSA& poolPaginas_;
    std::vector<void*> slotsLivres_;
    std::vector<VagaBancos> vagas_;
    std::unordered_map<ChaveNo, std::unique_ptr<No>, HashChaveNo> nos_;
};

}  // namespace megakernel::host_win
