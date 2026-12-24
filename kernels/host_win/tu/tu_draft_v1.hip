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
#include "fabricas_draft_lote.h"

namespace megakernel::host_win {

namespace {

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
        *p.ls_forma, *p.end_forma, *p.pesos, vagaR, p.grupos_max_qsa,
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
    const Plano& plano,
    const uint8_t* cabeca_peso,
    const float* cabeca_escala,
    const std::vector<int32_t>& selecao,
    const float* yarn_freq_dev) {
    auto p = std::make_shared<PesosModeloDraftM16>(
        resolver_pesos_draft_m16(ls, end, plano, cabeca_peso, cabeca_escala, selecao));
    if (yarn_freq_dev) p->qsa_pesos.frequencias = yarn_freq_dev;
    return p;
}

ResultadoFabricaExecutor criar_draft_lote_v1_hip(const ParamDraftLoteFabrica& p) {
    switch (p.R) {
        case 0: return fabricar_draft_lote<1, 0>(p);
        case 1: return fabricar_draft_lote<1, 1>(p);
        case 2: return fabricar_draft_lote<1, 2>(p);
        case 3: return fabricar_draft_lote<1, 3>(p);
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
    return fabricar_publicar_lote<1>(p);
}

}  // namespace megakernel::host_win
