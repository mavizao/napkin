/**
 * Pool paginado compartilhado de páginas KV da QSA entre todas as vagas do lote e árvore Radix (Fase 3, δ = 0).
 *
 * Responsabilidades:
 * - alocar uma única piscina física de `totalPaginas` páginas (16 tokens/página) para as camadas QSA do modelo alvo
 *   (`k_cache`, `v_cache`, `compressed_key_cache`) e para a camada QSA do draft MTP, mantendo mapeamento 1:1 de
 *   `page_id` entre alvo e draft;
 * - gerenciar lista livre de páginas físicas e contagem de referências (`refcount`) por página física;
 * - atribuir e liberar páginas por vaga (`alocar_vaga`, `liberar_vaga`), suportando compartilhamento zero-copy
 *   (CoW sem divisão de página, pois toda fronteira Radix é fim de página) tanto para o prefixo
 *   local da própria vaga quanto para nós da árvore Radix compartilhada entre vagas;
 * - atualizar dinamicamente os buffers device `global.qsa.tabela` da vaga via `hipMemcpyAsync` sem recaptura de
 *   HIP Graph;
 * - dimensionar automaticamente a quantidade de páginas físicas pela folga real de GPU (DXCore + RAM física)
 *   quando `lote_kv_paginas` não é fixado, permitindo superassinatura controlada de contexto em lotes B=2/B=4.
 *
 * @package megakernel.host_win
 * @llmdoc Todos os kernels QSA (prefill_grande, draft_prefill_bloco, ExecutorVerifyLoteHIP, ExecutorDraftLoteHIP,
 *   ExecutorRedraftAvulsoHIP, ExecutorAdaptativoB1HIP e persistente CORPO 37) já resolvem `tabela[pos / 16]`
 *   dinamicamente em tempo de execução, portanto compartilhar os ponteiros base dos bancos KV entre todas as vagas
 *   preserva 100% δ = 0 bit-exato e exige zero recapturas de HIP Graph. Páginas compartilhadas (refcount >= 2)
 *   estão estritamente abaixo da fronteira de retomada G (fim de página) e nunca são gravadas; páginas acima
 *   de G recebem páginas físicas privadas exclusivas (refcount == 1).
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <hip/hip_runtime.h>
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/engram/engram_sincrono.h"
#include "modo_serve.h"

namespace megakernel::host_win {

/**
 * Descritor de um banco físico compartilhado de páginas KV da QSA para cópia CoW da página de fronteira.
 * @llmdoc `endereco` é alocado via `mk_alocar` na sessão dona (liberado no fechamento da sessão).
 *   Em BF16 ou `compressed_key_cache`, `bytesEscalaPorPagina == 0`; em FP8 (`k_cache`/`v_cache`), a página física `p`
 *   ocupa `bytesPorPagina` a partir de `endereco + p * bytesPorPagina` e `bytesEscalaPorPagina` a partir de
 *   `endereco + offsetEscala + p * bytesEscalaPorPagina`.
 */
struct BancoPoolQSA {
    uint64_t endereco = 0;            ///< endereço GPU base (alinhado a 256 B)
    uint64_t bytesPorPagina = 0;      ///< bytes da região de dados de uma página física (16 tokens)
    uint64_t offsetEscala = 0;        ///< deslocamento em bytes da cauda de escalas FP32 (0 em BF16/compressed)
    uint64_t bytesEscalaPorPagina = 0;///< bytes de escalas FP32 por página (0 em BF16/compressed)
};

/**
 * Gerenciador central de páginas físicas compartilhadas de KV QSA (alvo + draft) e refcounts zero-copy.
 * @llmdoc Vive em `servir_lote_justaposto` durante toda a troca; não possui os buffers GPU (alocados por `mk_alocar`
 *   na sessão HIP) e coordena alocação, compartilhamento Radix, prefixo local e despejo sob demanda.
 */
class GerenciadorPoolPaginasQSA final : public PoolPaginasQSAServe {
public:
    /** @llmdoc Assinatura do callback que despeja folhas LRU da árvore Radix para liberar páginas físicas. */
    using FuncaoDespejarRadix = std::function<bool(size_t paginasNecessarias)>;
    /** @llmdoc Simula sem efeitos colaterais quantas páginas adicionais a árvore Radix libera dados decrementos externos. */
    using FuncaoContarDespejaveisRadix =
        std::function<size_t(const std::unordered_map<int32_t, uint32_t>& refDescExternos)>;
    /** @llmdoc Invalida `prefixoLocalPaginas_` de vagas ociosas sob pressão do pool. */
    /** @llmdoc KV preguiçoso: dá memória física zerada a `[endereco, endereco + bytes)` de um banco reservado; lança se faltar. */
    using FuncaoComprometer = std::function<void(uint64_t endereco, uint64_t bytes)>;
    /** @llmdoc Páginas por passo do KV preguiçoso (4.096 tokens): cada passo mapeia no máximo um grânulo por banco. */
    static constexpr uint32_t PAGINAS_POR_COMPROMISSO = 256u;
    using FuncaoDespejarPrefixoLocal =
        std::function<size_t(uint32_t vagaSolicitante, bool preservarPropria, size_t paginasNecessarias)>;

    /**
     * Calcula os bytes totais de UMA página física (16 tokens) somando todas as camadas QSA do alvo e a do draft.
     * @param kvFp8 verdadeiro quando `k_cache` e `v_cache` usam FP8 E4M3FN + escalas (Fase 4); falso = BF16 (δ = 0)
     * @return uint64_t bytes físicos consumidos por uma página em todo o modelo (alvo + draft)
     * @throws Não lança.
     * @llmdoc Em BF16 (Flash-Next: 12 alvo + 1 draft = 13 camadas): cada camada usa 16 KiB (K) + 16 KiB (V) +
     *   1 KiB (compressed) = 33 KiB -> 429 KiB/página (53,625 MiB por 2048 tokens). Em FP8 E4M3FN: cada camada usa
     *   8 KiB (K) + 8 KiB (V) + 128 B (escalas K/V FP32 ou 64 B BF16) + 1 KiB (compressed) -> ~17,125 KiB/camada.
     */
    static constexpr uint64_t bytes_por_pagina_modelo(bool kvFp8 = false) noexcept {
        constexpr uint64_t camadasTotal = uint64_t(dimensoes_modelo::CAMADAS_ATENCAO) + 1ull;  // alvo + 1 draft MTP
        constexpr uint64_t bytesComp = 4ull * uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA) * 2ull;  // 1024 B
        const uint64_t bytesK = kvFp8
            ? (16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV) * 1ull +
               16ull * uint64_t(dimensoes_modelo::ATENCAO_CABECAS_KV) * 4ull)
            : (16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV) * 2ull);
        const uint64_t bytesV = bytesK;
        return camadasTotal * (bytesK + bytesV + bytesComp);
    }

    /**
     * Inicializa o gerenciador para `numVagas` vagas com `contexto` lógico por vaga e `totalPaginas` físicas.
     * @param numVagas quantidade de vagas concorrentes do lote (1..4)
     * @param contexto capacidade lógica em tokens de cada vaga (múltiplo de 16)
     * @param totalPaginas quantidade total de páginas físicas alocadas no pool compartilhado
     * @throws std::invalid_argument se parâmetros forem nulos ou desalinhados
     * @llmdoc Inicializa a lista livre em ordem reversa (`totalPaginas-1 .. 0`) para que o primeiro consumo entregue
     *   páginas `0, 1, 2, ...` sequenciais (máxima localidade de cache L2/DRAM).
     */
    GerenciadorPoolPaginasQSA(uint32_t numVagas, uint32_t contexto, uint32_t totalPaginas)
        : numVagas_(numVagas),
          contexto_(contexto),
          paginasPorVaga_(contexto / 16u),
          totalPaginas_(totalPaginas),
          refcount_(totalPaginas, 0u),
          tabelasVagas_(numVagas),
          paginasAlocadas_(numVagas, 0u),
          paginasReservadas_(numVagas, 0u),
          prefixoLocalFixado_(numVagas, false),
          prefixoLocalPaginas_(numVagas),
          tabelasDevVagas_(numVagas),
          comprometidas_(totalPaginas) {
        if (!numVagas_ || !contexto_ || (contexto_ % 16u) != 0u || totalPaginas_ < 256u)
            throw std::invalid_argument("GerenciadorPoolPaginasQSA: invalid parameters (minimum 256 physical pages)");
        livres_.reserve(totalPaginas_);
        for (uint32_t i = totalPaginas_; i > 0u; --i) livres_.push_back(int32_t(i - 1u));
        for (uint32_t k = 0u; k < numVagas_; ++k) {
            tabelasVagas_[k].assign(paginasPorVaga_, 0);
        }
    }

    /**
     * Registra um endereço device `global.qsa.tabela` pertencente à vaga `vaga` (deduplicado).
     * @param vaga índice da vaga (0..numVagas-1)
     * @param endereco endereço GPU do buffer `I32[paginasPorVaga]`
     * @return void
     * @throws std::out_of_range se `vaga >= numVagas_`
     * @llmdoc Chamado durante a montagem das formas em `servir_lote_justaposto`; toda atualização de tabela da vaga
     *   é publicada em todos os endereços registrados dela.
     */
    void registrar_tabela_device(uint32_t vaga, uint64_t endereco) {
        if (!endereco) return;
        auto& lista = tabelasDevVagas_.at(vaga);
        if (std::find(lista.begin(), lista.end(), endereco) == lista.end()) lista.push_back(endereco);
    }

    /**
     * Registra um banco físico KV do pool compartilhado para cópia CoW da página de fronteira `G/16 - 1`.
     * @param banco descritor do banco (dados + cauda de escalas FP8 opcional)
     * @return void
     * @throws std::invalid_argument se endereço ou tamanho por página forem nulos
     * @llmdoc Chamado em `servir_lote_justaposto` para cada `.k_cache`, `.v_cache` e `.compressed_key_cache` do alvo e
     *   do draft. Permite que `preparar_vaga` faça CoW de 1 única página na fronteira `G/16 - 1` para que o draft-prefill
     *   (que escreve o slot `G - 1` e o grupo comprimido `[G - 4, G - 1]`) nunca grave em página compartilhada.
     */
    void registrar_banco_kv(const BancoPoolQSA& banco) {
        if (!banco.endereco || !banco.bytesPorPagina)
            throw std::invalid_argument("pool_paginas_qsa: invalid KV bank for CoW");
        bancosKV_.push_back(banco);
    }

    /**
     * Passa o pool ao KV preguiçoso: os bancos registrados estão só reservados e cada página ganha memória ao ser entregue.
     * @param f função que dá memória a um trecho de banco (`mk_comprometer`)
     * @return void
     * @throws std::runtime_error se o primeiro passo não couber
     * @llmdoc Chamado uma vez, depois de registrar todos os bancos e antes de qualquer tabela. A lista livre entrega
     *   `0, 1, 2, ...` e reusa primeiro as páginas soltas, então as entregues ficam no prefixo `[0, comprometidas_)`.
     */
    void usar_preguicoso(FuncaoComprometer f) {
        comprometer_ = std::move(f);
        comprometidas_ = 0u;
        comprometer_ate(PAGINAS_POR_COMPROMISSO);
    }

    /** @return uint32_t páginas com memória (todas, sem KV preguiçoso) */
    uint32_t paginas_comprometidas() const noexcept { return comprometidas_; }

    /**
     * Consulta o `refcount` atual de uma página física do pool.
     * @param p índice físico da página em `[0, totalPaginas_)`
     * @return uint32_t contagem atual de referências (`0` se livre ou fora do intervalo)
     * @throws Não lança.
     * @llmdoc Usado por `ArvorePrefixoRadixHIP::despejar_para_paginas` para simular sem efeitos colaterais quantas
     *   páginas físicas podem ser efetivamente recuperadas antes de despejar qualquer nó da árvore.
     */
    uint32_t refcount_pagina(int32_t p) const noexcept {
        if (p < 0 || uint32_t(p) >= totalPaginas_) return 0u;
        return refcount_[size_t(p)];
    }

    /**
     * Registra o callback de despejo LRU da árvore Radix (chamado quando faltam páginas livres no pool).
     * @param fn função que tenta despejar folhas LRU da árvore Radix até liberar ao menos `paginasNecessarias`
     * @return void
     * @throws Não lança.
     */
    void registrar_despejo_radix(FuncaoDespejarRadix fn) noexcept { despejarRadix_ = std::move(fn); }

    /**
     * Registra o callback de simulação de despejáveis da árvore Radix (usado no `entrar`).
     * @param fn função somente-leitura que estima páginas recuperáveis da árvore Radix
     * @return void
     */
    void registrar_contar_despejaveis_radix(FuncaoContarDespejaveisRadix fn) noexcept {
        contarDespejaveisRadix_ = std::move(fn);
    }

    /**
     * Registra o callback para invalidar `prefixoLocalPaginas_` de vagas ociosas quando o pool estiver sob pressão.
     * @param fn função que invalida prefixos locais ociosos e devolve páginas liberadas
     * @return void
     */
    void registrar_despejo_prefixo_local(FuncaoDespejarPrefixoLocal fn) noexcept {
        despejarPrefixoLocal_ = std::move(fn);
    }

    /**
     * Indica se o prefixo local da vaga está fixado por uma admissão (`entrar ... reaproveitar=G`) ainda
     * aguardando a primeira linha do prompt, impedindo despejo por outra vaga.
     * @param vaga índice da vaga
     * @return bool verdadeiro se o prefixo local da vaga está protegido
     */
    bool prefixo_local_fixado(uint32_t vaga) const noexcept {
        return vaga < numVagas_ && prefixoLocalFixado_[vaga];
    }

    /**
     * Cancela a reserva de admissão e a fixação de prefixo local de uma vaga (chamado em recusa antes da 1ª linha
     * ou fechamento da vaga).
     * @param vaga índice da vaga
     * @return void
     */
    void cancelar_reserva_admissao(uint32_t vaga) noexcept {
        if (vaga >= numVagas_) return;
        paginasReservadas_[vaga] = 0u;
        prefixoLocalFixado_[vaga] = false;
    }

    /**
     * Verifica e reserva atomicamente (no `entrar`) a capacidade física (livres + prefixos locais ociosos não
     * fixados + nós Radix não fixados) para admitir a vaga, descontando reservas já concedidas a outras vagas
     * aguardando a primeira linha. Lança `RecusaProtocolo` padronizado `pool_kv_cheio` se não couber.
     *
     * @param vaga índice da vaga solicitante
     * @param paginasTotal páginas lógicas pedidas (`0` = `paginasPorVaga_`)
     * @param paginasReaproveitadas páginas de prefixo compartilhado (`base / 16`; `0` = entrada fria)
     * @param preservarLocalVaga verdadeiro quando a própria vaga vai retomar seu `prefixoLocalPaginas_`
     * @return void
     * @throws RecusaProtocolo com prefixo `"pool_kv_cheio livres=... despejaveis=... necessarias=... total=..."`
     * @llmdoc Não despeja nenhum prefixo ou nó em caso de recusa e não altera o estado se falhar; em caso de
     *   sucesso, contabiliza `paginasReservadas_[vaga]` (eliminando TOCTOU entre dois `entrar` consecutivos) e
     *   fixa `prefixoLocalFixado_[vaga]` quando `preservarLocalVaga` é verdadeiro (impedindo outra vaga de
     *   despejar o prefixo local desta vaga antes do seu primeiro `bloco`).
     */
    void garantir_capacidade_admissao(uint32_t vaga,
                                      uint32_t paginasTotal,
                                      uint32_t paginasReaproveitadas,
                                      bool preservarLocalVaga) {
        if (vaga >= numVagas_) throw std::runtime_error("pool_paginas_qsa: slot outside the batch");
        const uint32_t alvoPaginas =
            (paginasTotal == 0u || paginasTotal > paginasPorVaga_) ? paginasPorVaga_ : paginasTotal;
        const size_t compartilhadasEstaveis = (paginasReaproveitadas > 0u) ? size_t(paginasReaproveitadas - 1u) : 0u;
        const size_t novasNecessarias =
            (size_t(alvoPaginas) > compartilhadasEstaveis) ? (size_t(alvoPaginas) - compartilhadasEstaveis) : 0u;
        size_t reservadasOutros = 0u;
        for (uint32_t k = 0u; k < numVagas_; ++k) {
            if (k != vaga) reservadasOutros += size_t(paginasReservadas_[k]);
        }
        const size_t necessariasTotais = reservadasOutros + novasNecessarias;
        if (livres_.size() < necessariasTotais) {
            std::unordered_map<int32_t, uint32_t> refDescLocal;
            size_t liberaveisLocal = 0u;
            if (despejarPrefixoLocal_) {
                for (uint32_t k = 0u; k < numVagas_; ++k) {
                    if (paginasAlocadas_[k] != 0u) continue;
                    if (k == vaga && preservarLocalVaga) continue;
                    if (k != vaga && prefixoLocalFixado_[k]) continue;
                    for (const int32_t p : prefixoLocalPaginas_[k]) {
                        const uint32_t rc = refcount_pagina(p);
                        if (rc == 0u) continue;
                        const uint32_t d = ++refDescLocal[p];
                        if (d == rc) ++liberaveisLocal;
                    }
                }
            }
            const size_t liberaveisRadix = contarDespejaveisRadix_ ? contarDespejaveisRadix_(refDescLocal) : 0u;
            const size_t despejaveis = liberaveisLocal + liberaveisRadix;
            if (livres_.size() + despejaveis < necessariasTotais) {
                throw RecusaProtocolo("pool_kv_cheio livres=" + std::to_string(livres_.size()) +
                                      " despejaveis=" + std::to_string(despejaveis) +
                                      " necessarias=" + std::to_string(necessariasTotais) +
                                      " total=" + std::to_string(totalPaginas_));
            }
        }
        paginasReservadas_[vaga] = uint32_t(novasNecessarias);
        prefixoLocalFixado_[vaga] = preservarLocalVaga;
    }

    /**
     * Quantidade atual de páginas físicas livres (prontas para atribuição imediata sem despejo).
     * @return size_t páginas livres
     */
    size_t paginas_livres() const noexcept { return livres_.size(); }

    /**
     * Tabela lógica→física atual da vaga no HOST (`I32[paginasPorVaga]`).
     * @param vaga índice da vaga
     * @return const std::vector<int32_t>& vetor de `paginasPorVaga_` entradas válidas em `[0, totalPaginas_)`
     * @throws std::out_of_range se `vaga >= numVagas_`
     */
    const std::vector<int32_t>& tabela_vaga(uint32_t vaga) const override { return tabelasVagas_.at(vaga); }

    /**
     * Adapta `preparar_vaga` para a interface sem HIP do laço (requisição fria, sem prefixo compartilhado).
     * @param vaga índice da vaga
     * @param paginasAlcance páginas do alcance da requisição (0 = contexto inteiro)
     * @return void
     * @throws RecusaProtocolo se o pool estiver sem páginas livres suficientes
     */
    void preparar_vaga_fria(uint32_t vaga, uint32_t paginasAlcance) override {
        preparar_vaga(vaga, paginasAlcance, {});
    }

    /**
     * Adapta `preparar_vaga` para retomada do prefixo local retido pela própria vaga.
     * @param vaga índice da vaga
     * @param paginasAlcance páginas do alcance da requisição (0 = contexto inteiro)
     * @return void
     * @throws RecusaProtocolo se o pool estiver sem páginas livres suficientes
     */
    void preparar_vaga_prefixo_local(uint32_t vaga, uint32_t paginasAlcance) override {
        const auto local = prefixoLocalPaginas_.at(vaga);
        preparar_vaga(vaga, paginasAlcance, local);
    }

    /**
     * Quantidade de páginas ativas atualmente atribuídas à vaga `vaga`.
     * @param vaga índice da vaga
     * @return uint32_t páginas ativas `[0, paginasPorVaga_]`
     * @throws std::out_of_range se `vaga >= numVagas_`
     */
    uint32_t paginas_ativas_vaga(uint32_t vaga) const { return paginasAlocadas_.at(vaga); }

    /**
     * Inicializa uma tabela identidade inicial (páginas 0..min(paginasPorVaga, totalPaginas)-1) para a fase de
     * captura antecipada dos executores, antes de qualquer requisição abrir (não consome `refcount_`).
     * @param vaga índice da vaga
     * @return void
     * @throws std::runtime_error em falha de `hipMemcpyAsync`
     * @llmdoc Durante a subida da troca nenhuma requisição está ativa; gravar índices válidos `[0, totalPaginas_)`
     *   nas tabelas permite que `mk_capturar` e `capturar()` validem ponteiros sem reservar páginas do pool.
     */
    void publicar_tabela_inicial_captura(uint32_t vaga) {
        auto& tab = tabelasVagas_.at(vaga);
        for (uint32_t i = 0u; i < paginasPorVaga_; ++i) tab[i] = int32_t(i % std::max(comprometidas_, 1u));
        publicar_tabela_device(vaga);
    }

    /**
     * Incrementa `refcount` de um conjunto de páginas físicas (ex.: novo nó guardado na árvore Radix).
     * @param paginas lista de `page_id` válidos em `[0, totalPaginas_)`
     * @return void
     * @throws std::runtime_error se algum `page_id` estiver fora do intervalo ou com `refcount == 0`
     * @llmdoc Páginas retidas pela árvore Radix devem estar vivas (`refcount >= 1`) no momento da retenção.
     */
    void reter_paginas(const std::vector<int32_t>& paginas) {
        for (const int32_t p : paginas) {
            if (p < 0 || uint32_t(p) >= totalPaginas_ || refcount_[size_t(p)] == 0u)
                throw std::runtime_error("pool_paginas_qsa: retain of an invalid or free page: " + std::to_string(p));
        }
        for (const int32_t p : paginas) ++refcount_[size_t(p)];
    }

    /**
     * Decrementa `refcount` de um conjunto de páginas físicas, devolvendo à lista livre as que chegarem a zero.
     * @param paginas lista de `page_id` previamente retidos
     * @return size_t quantidade de páginas que voltaram efetivamente à lista livre (`refcount` 1→0)
     * @throws std::runtime_error se algum `page_id` for inválido ou sofrer underflow de `refcount`
     * @llmdoc Chamado no despejo LRU de folha da árvore Radix, na soltura de prefixo local e no fechamento de vaga.
     */
    size_t soltar_paginas(const std::vector<int32_t>& paginas) {
        for (const int32_t p : paginas) {
            if (p < 0 || uint32_t(p) >= totalPaginas_ || refcount_[size_t(p)] == 0u)
                throw std::runtime_error("pool_paginas_qsa: release of an invalid or already free page: " + std::to_string(p));
        }
        size_t devolvidas = 0u;
        for (const int32_t p : paginas) {
            if (--refcount_[size_t(p)] == 0u) {
                livres_.push_back(p);
                ++devolvidas;
            }
        }
        return devolvidas;
    }

    /**
     * Extrai os `page_id`s físicos do intervalo `[inicioPaginas, fimPaginas)` atualmente mapeados na vaga `vaga`.
     * @param vaga índice da vaga produtora
     * @param inicioPaginas primeira página lógica inclusiva
     * @param fimPaginas última página lógica exclusiva
     * @return std::vector<int32_t> cópia dos `page_id`s do intervalo
     * @throws std::runtime_error se o intervalo exceder as páginas ativas da vaga
     * @llmdoc Usado por `ArvorePrefixoRadixHIP::guardar` para capturar apenas o delta de páginas `[pai/16, G/16)` em
     *   zero-copy (sem `hipMemcpy`).
     */
    std::vector<int32_t> extrair_intervalo_vaga(uint32_t vaga, uint32_t inicioPaginas, uint32_t fimPaginas) const {
        const uint32_t ativas = paginasAlocadas_.at(vaga);
        if (inicioPaginas > fimPaginas || fimPaginas > ativas)
            throw std::runtime_error("pool_paginas_qsa: extraction range outside the slot's active pages");
        const auto& tab = tabelasVagas_.at(vaga);
        return std::vector<int32_t>(tab.begin() + std::ptrdiff_t(inicioPaginas),
                                    tab.begin() + std::ptrdiff_t(fimPaginas));
    }

    /**
     * Retém como prefixo local da vaga `vaga` as `numPaginas` primeiras páginas físicas dela (substituindo o anterior).
     * @param vaga índice da vaga
     * @param numPaginas quantidade de páginas do prefixo (`G / 16`)
     * @return void
     * @throws std::runtime_error se `numPaginas` exceder as páginas ativas da vaga
     * @llmdoc Mantém `refcount >= 1` nas páginas `[0, G/16)` mesmo após `atender_fim` liberar a vaga, garantindo que
     *   uma retomada local posterior (`retomar_prefixo`) encontre todas as páginas intactas.
     */
    void fixar_prefixo_local(uint32_t vaga, uint32_t numPaginas) override {
        auto novas = extrair_intervalo_vaga(vaga, 0u, numPaginas);
        reter_paginas(novas);
        auto& antigo = prefixoLocalPaginas_.at(vaga);
        if (!antigo.empty()) (void)soltar_paginas(antigo);
        antigo = std::move(novas);
    }

    /**
     * Solta as referências do prefixo local da vaga `vaga` (chamado em `invalidar_prefixo`).
     * @param vaga índice da vaga
     * @return void
     * @throws std::runtime_error em inconsistência interna de refcount
     */
    void soltar_prefixo_local(uint32_t vaga) override {
        auto& local = prefixoLocalPaginas_.at(vaga);
        if (local.empty()) return;
        (void)soltar_paginas(local);
        local.clear();
    }

    /**
     * Retorna as páginas físicas do prefixo local retido pela vaga `vaga`.
     * @param vaga índice da vaga
     * @return const std::vector<int32_t>& vetor de `G / 16` páginas (vazio sem prefixo local)
     */
    const std::vector<int32_t>& paginas_prefixo_local(uint32_t vaga) const { return prefixoLocalPaginas_.at(vaga); }

    /**
     * Libera todas as páginas ativas da vaga `vaga` (chamado no `fim` ou em recusa que fecha a vaga).
     * @param vaga índice da vaga
     * @return void
     * @throws std::runtime_error em inconsistência interna de refcount
     * @llmdoc Páginas retidas pelo prefixo local ou por nós da árvore Radix continuam vivas (`refcount >= 1`);
     *   páginas privadas da cauda/decode caem para `refcount == 0` e retornam imediatamente ao pool livre.
     */
    void liberar_vaga(uint32_t vaga) override {
        cancelar_reserva_admissao(vaga);
        const uint32_t ativas = paginasAlocadas_.at(vaga);
        if (!ativas) return;
        const auto& tab = tabelasVagas_.at(vaga);
        std::vector<int32_t> liberar(tab.begin(), tab.begin() + std::ptrdiff_t(ativas));
        paginasAlocadas_[vaga] = 0u;
        (void)soltar_paginas(liberar);
    }

    /**
     * Verifica se há capacidade física (livres + despejáveis na árvore Radix) e aloca/mapeia as páginas da requisição
     * que entra na vaga `vaga`: `[0, prefixo.size()-1)` compartilhadas zero-copy, página de fronteira `prefixo.size()-1`
     * duplicada em CoW (1 página, ~429 KiB BF16 / ~224 KiB FP8) para proteger o slot `G-1` escrito pelo draft-prefill,
     * e `[prefixo.size(), paginasNecessarias)` privadas novas, publicando a tabela atualizada na GPU.
     * @param vaga índice da vaga
     * @param paginasTotal total de páginas lógicas necessárias para `total + maximo` (arredondado a múltiplo de 16;
     *   0 usa `paginasPorVaga_`)
     * @param prefixoCompartilhado páginas físicas `[0, G/16)` a compartilhar zero-copy (vazio para requisição fria)
     * @return void
     * @throws RecusaProtocolo se o pool compartilhado não tiver páginas livres suficientes mesmo após despejo LRU
     * @throws std::runtime_error em erro HIP ou inconsistência interna
     * @llmdoc Operação atômica quanto a `RecusaProtocolo` e falhas HIP: nenhuma página compartilhada (`refcount >= 2`)
     *   é jamais gravada nem pelo alvo nem pelo draft.
     */
    void preparar_vaga(uint32_t vaga, uint32_t paginasTotal, const std::vector<int32_t>& prefixoCompartilhado) {
        if (vaga >= numVagas_) throw std::runtime_error("pool_paginas_qsa: slot outside the batch");
        cancelar_reserva_admissao(vaga);
        if (paginasAlocadas_[vaga] != 0u) liberar_vaga(vaga);
        const uint32_t alvoPaginas = (paginasTotal == 0u || paginasTotal > paginasPorVaga_) ? paginasPorVaga_ : paginasTotal;
        if (prefixoCompartilhado.size() > alvoPaginas)
            throw std::runtime_error("pool_paginas_qsa: shared prefix larger than the slot range");
        const bool precisaCowFronteira = !prefixoCompartilhado.empty();
        if (precisaCowFronteira && bancosKV_.empty())
            throw std::runtime_error("pool_paginas_qsa: KV banks not registered for the boundary page CoW");
        const size_t compartilhadasEstaveis = precisaCowFronteira ? (prefixoCompartilhado.size() - 1u) : 0u;
        const size_t novasNecessarias = size_t(alvoPaginas) - compartilhadasEstaveis;
        if (livres_.size() < novasNecessarias && despejarRadix_) {
            (void)despejarRadix_(novasNecessarias - livres_.size());
        }
        if (livres_.size() < novasNecessarias && despejarPrefixoLocal_) {
            (void)despejarPrefixoLocal_(vaga, precisaCowFronteira, novasNecessarias - livres_.size());
        }
        if (livres_.size() < novasNecessarias && despejarRadix_) {
            // Segunda passada: após soltar prefixos locais ociosos, páginas compartilhadas com Radix caem para rc==1.
            (void)despejarRadix_(novasNecessarias - livres_.size());
        }
        if (livres_.size() < novasNecessarias) {
            throw RecusaProtocolo("pool_kv_cheio livres=" + std::to_string(livres_.size()) +
                                  " despejaveis=0 necessarias=" + std::to_string(novasNecessarias) +
                                  " total=" + std::to_string(totalPaginas_));
        }
        if (comprometer_ && novasNecessarias > 0u) {
            // as próximas páginas saem do topo da pilha: a maior delas diz até onde os bancos precisam de memória
            const int32_t maior = *std::max_element(livres_.end() - std::ptrdiff_t(novasNecessarias), livres_.end());
            try { comprometer_ate(uint32_t(maior) + 1u); }
            catch (const std::exception& e) {
                throw RecusaProtocolo(std::string("pool_kv_sem_memoria comprometidas=") + std::to_string(comprometidas_) +
                                      " necessarias=" + std::to_string(maior + 1) + ": " + e.what());
            }
        }
        if (compartilhadasEstaveis > 0u) {
            std::vector<int32_t> estaveis(prefixoCompartilhado.begin(),
                                          prefixoCompartilhado.begin() + std::ptrdiff_t(compartilhadasEstaveis));
            reter_paginas(estaveis);
        }
        auto& tab = tabelasVagas_[vaga];
        for (size_t i = 0u; i < compartilhadasEstaveis; ++i) tab[i] = prefixoCompartilhado[i];
        int32_t paginaCowOrigem = -1;
        int32_t paginaCowDestino = -1;
        if (precisaCowFronteira) {
            paginaCowOrigem = prefixoCompartilhado.back();
            if (paginaCowOrigem < 0 || uint32_t(paginaCowOrigem) >= totalPaginas_ ||
                refcount_[size_t(paginaCowOrigem)] == 0u) {
                if (compartilhadasEstaveis > 0u) {
                    std::vector<int32_t> estaveis(prefixoCompartilhado.begin(),
                                                  prefixoCompartilhado.begin() + std::ptrdiff_t(compartilhadasEstaveis));
                    (void)soltar_paginas(estaveis);
                }
                throw std::runtime_error("pool_paginas_qsa: invalid boundary page for CoW");
            }
            paginaCowDestino = livres_.back();
            livres_.pop_back();
            refcount_[size_t(paginaCowDestino)] = 1u;
            tab[compartilhadasEstaveis] = paginaCowDestino;
        }
        for (size_t i = prefixoCompartilhado.size(); i < size_t(alvoPaginas); ++i) {
            const int32_t p = livres_.back();
            livres_.pop_back();
            refcount_[size_t(p)] = 1u;
            tab[i] = p;
        }
        const int32_t pad = (alvoPaginas > 0u) ? tab[0] : 0;
        for (uint32_t i = alvoPaginas; i < paginasPorVaga_; ++i) tab[i] = pad;
        paginasAlocadas_[vaga] = alvoPaginas;
        try {
            if (precisaCowFronteira) {
                copiar_pagina_cow_(paginaCowOrigem, paginaCowDestino);
            }
            publicar_tabela_device(vaga);
        } catch (...) {
            liberar_vaga(vaga);
            throw;
        }
    }

    /**
     * Publica `tabelasVagas_[vaga]` em todos os buffers device `global.qsa.tabela` registrados da vaga.
     * @param vaga índice da vaga
     * @return void
     * @throws std::runtime_error em falha de `hipMemcpyAsync`
     * @llmdoc Enfileirado no stream nulo (`hipMemcpyHostToDevice`), ordenado antes de qualquer kernel subsequente
     *   da vaga e seguido de `hipStreamSynchronize(nullptr)` para garantir que o vetor HOST possa ser reaproveitado
     *   com segurança (64 KiB -> < 15 µs).
     */
    void publicar_tabela_device(uint32_t vaga) {
        const auto& tab = tabelasVagas_.at(vaga);
        const size_t bytes = tab.size() * sizeof(int32_t);
        for (const uint64_t end : tabelasDevVagas_.at(vaga)) {
            const hipError_t e = hipMemcpyAsync(reinterpret_cast<void*>(end), tab.data(), bytes,
                                                hipMemcpyHostToDevice, nullptr);
            if (e != hipSuccess)
                throw std::runtime_error(std::string("pool_paginas_qsa: table hipMemcpyAsync failed: ") +
                                         hipGetErrorString(e));
        }
        if (!tabelasDevVagas_.at(vaga).empty()) {
            const hipError_t s = hipStreamSynchronize(nullptr);
            if (s != hipSuccess)
                throw std::runtime_error(std::string("pool_paginas_qsa: table hipStreamSynchronize failed: ") +
                                         hipGetErrorString(s));
        }
    }

private:
    /**
     * Duplica uma única página física (`origem` → `destino`) em todos os bancos KV registrados (dados + escalas FP8).
     * @param origem índice físico da página de fronteira compartilhada
     * @param destino índice físico da nova página privada (`refcount == 1`)
     * @return void
     * @throws std::runtime_error em falha de `hipMemcpyAsync` ou `hipStreamSynchronize`
     * @llmdoc Copia estritamente 1 página (~429 KiB BF16 / ~224 KiB FP8) no stream nulo para garantir que a escrita do
     *   slot `G-1` pelo draft-prefill da vaga nunca mutile uma página compartilhada com a árvore Radix ou outra vaga.
     */
    void copiar_pagina_cow_(int32_t origem, int32_t destino) {
        const uint64_t pOrig = uint64_t(origem);
        const uint64_t pDest = uint64_t(destino);
        for (const auto& b : bancosKV_) {
            const auto* srcDados = reinterpret_cast<const uint8_t*>(b.endereco) + pOrig * b.bytesPorPagina;
            auto* dstDados = reinterpret_cast<uint8_t*>(b.endereco) + pDest * b.bytesPorPagina;
            const hipError_t e1 = hipMemcpyAsync(dstDados, srcDados, size_t(b.bytesPorPagina),
                                                 hipMemcpyDeviceToDevice, nullptr);
            if (e1 != hipSuccess)
                throw std::runtime_error(std::string("pool_paginas_qsa: CoW data hipMemcpyAsync failed: ") +
                                         hipGetErrorString(e1));
            if (b.bytesEscalaPorPagina > 0u) {
                const auto* srcEsc = reinterpret_cast<const uint8_t*>(b.endereco) + b.offsetEscala +
                                     pOrig * b.bytesEscalaPorPagina;
                auto* dstEsc = reinterpret_cast<uint8_t*>(b.endereco) + b.offsetEscala +
                               pDest * b.bytesEscalaPorPagina;
                const hipError_t e2 = hipMemcpyAsync(dstEsc, srcEsc, size_t(b.bytesEscalaPorPagina),
                                                     hipMemcpyDeviceToDevice, nullptr);
                if (e2 != hipSuccess)
                    throw std::runtime_error(std::string("pool_paginas_qsa: CoW scales hipMemcpyAsync failed: ") +
                                             hipGetErrorString(e2));
            }
        }
        const hipError_t s = hipStreamSynchronize(nullptr);
        if (s != hipSuccess)
            throw std::runtime_error(std::string("pool_paginas_qsa: CoW hipStreamSynchronize failed: ") +
                                     hipGetErrorString(s));
    }

    /**
     * Dá memória a `[comprometidas_, paginas)` arredondado ao passo, em todos os bancos (dados e cauda de escalas FP8).
     * @param paginas páginas que precisam de memória
     * @return void
     * @throws std::runtime_error do `comprometer_` (as páginas já com memória ficam)
     */
    void comprometer_ate(uint32_t paginas) {
        if (!comprometer_ || paginas <= comprometidas_) return;
        const uint32_t novo = std::min(totalPaginas_, (paginas + PAGINAS_POR_COMPROMISSO - 1u) / PAGINAS_POR_COMPROMISSO * PAGINAS_POR_COMPROMISSO);
        const uint64_t de = comprometidas_, n = uint64_t(novo) - de;
        for (const auto& b : bancosKV_) {
            comprometer_(b.endereco + de * b.bytesPorPagina, n * b.bytesPorPagina);
            if (b.bytesEscalaPorPagina) comprometer_(b.endereco + b.offsetEscala + de * b.bytesEscalaPorPagina, n * b.bytesEscalaPorPagina);
        }
        comprometidas_ = novo;
    }

    uint32_t numVagas_ = 0;
    uint32_t contexto_ = 0;
    uint32_t paginasPorVaga_ = 0;
    uint32_t totalPaginas_ = 0;
    std::vector<uint32_t> refcount_;
    std::vector<int32_t> livres_;
    std::vector<std::vector<int32_t>> tabelasVagas_;
    std::vector<uint32_t> paginasAlocadas_;
    std::vector<uint32_t> paginasReservadas_;
    std::vector<bool> prefixoLocalFixado_;
    std::vector<std::vector<int32_t>> prefixoLocalPaginas_;
    std::vector<std::vector<uint64_t>> tabelasDevVagas_;
    std::vector<BancoPoolQSA> bancosKV_;
    FuncaoDespejarRadix despejarRadix_;
    FuncaoContarDespejaveisRadix contarDespejaveisRadix_;
    FuncaoDespejarPrefixoLocal despejarPrefixoLocal_;
    FuncaoComprometer comprometer_;      ///< KV preguiçoso: dá memória a um trecho de banco (vazio = pool alocado inteiro)
    uint32_t comprometidas_ = 0;         ///< páginas `[0, comprometidas_)` com memória em todos os bancos
};

}  // namespace megakernel::host_win
