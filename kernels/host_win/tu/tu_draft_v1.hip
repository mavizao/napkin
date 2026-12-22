/**
 * Unidade de tradução HIP dedicada ao draft/redraft/publicar `V = 1` (`R = 0..3`, `RedraftAvulso<1..3>`, `Publicar<1>`)
 * e à resolução de `PesosModeloDraftM16`.
 *
 * Responsabilidades:
 * - compilar em paralelo os kernels `ExecutorDraftLoteHIP<1, 0..3>`, `ExecutorRedraftAvulsoHIP<1..3>` e
 *   `ExecutorPublicarLoteHIP<1>`;
 * - implementar `criar_pesos_draft_m16_hip`, `criar_draft_lote_v1_hip`, `criar_redraft_avulso_hip` e
 *   `criar_publicar_lote_v1_hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen.
 */
#define MK395_MOTOR_DLL 1
#include "../fabricas_executores_hip.h"
#include "../executor_draft_m16_hip.h"

namespace megakernel::host_win {

namespace {

/**
 * Monta e instancia `ExecutorDraftLoteHIP<1, R>`.
 *
 * @tparam R número de linhas de re-draft (`0..3`)
 * @param p parâmetros de ligação, pesos e arena
 * @return ResultadoFabricaExecutor executor e callbacks de captura/resumo
 * @throws std::runtime_error parâmetros inválidos ou cabeça podada fora da tabela
 */
template <int R>
ResultadoFabricaExecutor fabricar_draft_v1(const ParamDraftLoteFabrica& p) {
    if (!p.ls_forma || !p.ls_conj || !p.end_conj || !p.pesos || p.ends_vagas.size() != 1u ||
        p.dedupar_vagas.size() != 1u) {
        throw std::runtime_error("draft M16 v1 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasDraftM16<1> banco{};
    uint64_t nPod = 0;
    banco.vagas[0] = resolver_vaga_draft_m16<R>(*p.ls_forma, *p.ends_vagas[0], nPod,
                                                p.dedupar_vagas[0], p.paginas_pool_fp8);
    banco.base_comum_peso = p.base_comum_peso;
    banco.base_comum_escala = p.base_comum_escala;
    banco.base_comum_mapa = p.base_comum_mapa;
    banco.grupos_max_qsa = p.grupos_max_qsa;
    banco.mscale_yarn = p.mscale_yarn;
    banco.vocab_podado = int32_t(nPod);
    if (!parametros_cabeca_podada_draft(nPod, banco.partes_podadas, banco.partes_comuns,
                                        banco.largas_podadas, banco.corte_comum)) {
        throw std::runtime_error("draft M16 B1: pruned head N outside the closed table");
    }
    auto ptr = std::make_unique<ExecutorDraftLoteHIP<1, R>>(
        p.sessao, *p.ls_conj, *p.end_conj, *p.pesos, banco, p.arena_base, p.arena_bytes);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.bytes_arena = raw->bytes_arena_usados();
    r.capturar = [raw] { raw->capturar(); };
    r.resumo = [raw] { return std::pair<uint64_t, double>{raw->lancamentos, raw->captura_ms}; };
    r.executor = std::move(ptr);
    return r;
}

/**
 * Monta e instancia `ExecutorRedraftAvulsoHIP<R>`.
 *
 * @tparam R número de linhas (`1..3`)
 * @param p parâmetros de ligação, pesos e arena
 * @return ResultadoFabricaExecutor executor e callback de captura
 * @throws std::runtime_error parâmetros inválidos
 */
template <int R>
ResultadoFabricaExecutor fabricar_redraft_r(const ParamRedraftAvulsoFabrica& p) {
    if (!p.ls_forma || !p.end_forma || !p.pesos) {
        throw std::runtime_error("redraft M16 factory: invalid parameters");
    }
    const auto vagaR = resolver_vaga_redraft_m16<R>(*p.ls_forma, *p.end_forma, p.paginas_pool_fp8);
    auto ptr = std::make_unique<ExecutorRedraftAvulsoHIP<R>>(
        p.sessao, *p.ls_forma, *p.end_forma, *p.pesos, vagaR, p.grupos_max_qsa,
        p.arena_base, p.arena_bytes, p.mscale_yarn);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.capturar = [raw] { raw->capturar(); };
    r.executor = std::move(ptr);
    return r;
}

}  // namespace

std::shared_ptr<PesosModeloDraftM16> criar_pesos_draft_m16_hip(
    const std::vector<Ligacao>& ls,
    const std::vector<uint64_t>& end,
    const Plano* plano,
    const uint8_t* base_peso,
    const float* base_escala,
    const int32_t* base_mapa,
    uint64_t elementos_mapa_podada,
    const float* yarn_freq_dev) {
    int32_t pPod0 = 0, pCom0 = 0, pLar0 = 0, corteComum0 = 0;
    (void)parametros_cabeca_podada_draft(elementos_mapa_podada, pPod0, pCom0, pLar0, corteComum0);
    auto p = std::make_shared<PesosModeloDraftM16>(
        resolver_pesos_draft_m16(ls, end, plano, base_peso, base_escala, base_mapa, corteComum0));
    if (yarn_freq_dev) p->qsa_pesos.frequencias = yarn_freq_dev;
    return p;
}

ResultadoFabricaExecutor criar_draft_lote_v1_hip(const ParamDraftLoteFabrica& p) {
    switch (p.R) {
        case 0: return fabricar_draft_v1<0>(p);
        case 1: return fabricar_draft_v1<1>(p);
        case 2: return fabricar_draft_v1<2>(p);
        case 3: return fabricar_draft_v1<3>(p);
        default: throw std::runtime_error("draft M16 v1 factory: R outside 0..3");
    }
}

ResultadoFabricaExecutor criar_redraft_avulso_hip(const ParamRedraftAvulsoFabrica& p) {
    switch (p.R) {
        case 1: return fabricar_redraft_r<1>(p);
        case 2: return fabricar_redraft_r<2>(p);
        case 3: return fabricar_redraft_r<3>(p);
        default: throw std::runtime_error("redraft M16 factory: R outside 1..3");
    }
}

ResultadoFabricaExecutor criar_publicar_lote_v1_hip(const ParamPublicarLoteFabrica& p) {
    if (!p.ls_fp || !p.ls_conj || !p.end_conj || p.ends_vagas.size() != 1u) {
        throw std::runtime_error("publicar M16 v1 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasPublicarM16<1> bp{};
    resolver_vaga_publicar_m16(*p.ls_fp, *p.ends_vagas[0], bp.conv_entrada[0], bp.ple_conv_state[0], bp.num_bonus[0]);
    auto ptr = std::make_unique<ExecutorPublicarLoteHIP<1>>(p.sessao, *p.ls_conj, *p.end_conj, bp);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.capturar = [raw] { raw->capturar(); };
    r.resumo = [raw] { return std::pair<uint64_t, double>{raw->lancamentos, raw->captura_ms}; };
    r.executor = std::move(ptr);
    return r;
}

bool cabeca_draft_mxfp4_ativa_hip() {
    return cabeca_draft_mxfp4_ativa();
}

int32_t cabeca_draft_mxfp4_linhas_alvo_hip(int32_t total_base) {
    return cabeca_draft_mxfp4_linhas_alvo(total_base);
}

std::vector<int32_t> selecionar_indices_base_cabeca_mxfp4_hip(const std::vector<int32_t>& ids_base, int32_t n_base) {
    return selecionar_indices_base_cabeca_mxfp4(ids_base, n_base);
}

}  // namespace megakernel::host_win
