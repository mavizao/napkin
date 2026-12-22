/**
 * Unidade de tradução HIP dedicada ao draft/publicar em lote `V = 3` (`R = 0..3`, `Publicar<3>`).
 *
 * Responsabilidades:
 * - compilar em paralelo os kernels `ExecutorDraftLoteHIP<3, 0..3>` e `ExecutorPublicarLoteHIP<3>`;
 * - implementar `criar_draft_lote_v3_hip` e `criar_publicar_lote_v3_hip`.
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
 * Monta e instancia `ExecutorDraftLoteHIP<3, R>`.
 *
 * @tparam R número de linhas de re-draft (`0..3`)
 * @param p parâmetros de ligação, pesos e arena
 * @return ResultadoFabricaExecutor executor e callbacks de captura/resumo
 * @throws std::runtime_error parâmetros inválidos ou divergência de cabeça podada entre vagas
 */
template <int R>
ResultadoFabricaExecutor fabricar_draft_v3(const ParamDraftLoteFabrica& p) {
    if (!p.ls_forma || !p.ls_conj || !p.end_conj || !p.pesos || p.ends_vagas.size() != 3u ||
        p.dedupar_vagas.size() != 3u) {
        throw std::runtime_error("draft M16 v3 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasDraftM16<3> banco{};
    uint64_t nPod = 0;
    for (int k = 0; k < 3; ++k) {
        uint64_t nk = 0;
        banco.vagas[k] = resolver_vaga_draft_m16<R>(*p.ls_forma, *p.ends_vagas[size_t(k)], nk,
                                                    p.dedupar_vagas[size_t(k)], p.paginas_pool_fp8);
        if (k == 0) nPod = nk;
        else if (nk != nPod) throw std::runtime_error("draft M16: pruned head differs across slots");
    }
    banco.base_comum_peso = p.base_comum_peso;
    banco.base_comum_escala = p.base_comum_escala;
    banco.base_comum_mapa = p.base_comum_mapa;
    banco.grupos_max_qsa = p.grupos_max_qsa;
    banco.mscale_yarn = p.mscale_yarn;
    banco.vocab_podado = int32_t(nPod);
    if (!parametros_cabeca_podada_draft(nPod, banco.partes_podadas, banco.partes_comuns,
                                        banco.largas_podadas, banco.corte_comum)) {
        throw std::runtime_error("draft M16: pruned head N outside the closed table");
    }
    auto ptr = std::make_unique<ExecutorDraftLoteHIP<3, R>>(
        p.sessao, *p.ls_conj, *p.end_conj, *p.pesos, banco, p.arena_base, p.arena_bytes);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.bytes_arena = raw->bytes_arena_usados();
    r.capturar = [raw] { raw->capturar(); };
    r.resumo = [raw] { return std::pair<uint64_t, double>{raw->lancamentos, raw->captura_ms}; };
    r.executor = std::move(ptr);
    return r;
}

}  // namespace

ResultadoFabricaExecutor criar_draft_lote_v3_hip(const ParamDraftLoteFabrica& p) {
    switch (p.R) {
        case 0: return fabricar_draft_v3<0>(p);
        case 1: return fabricar_draft_v3<1>(p);
        case 2: return fabricar_draft_v3<2>(p);
        case 3: return fabricar_draft_v3<3>(p);
        default: throw std::runtime_error("draft M16 v3 factory: R outside 0..3");
    }
}

ResultadoFabricaExecutor criar_publicar_lote_v3_hip(const ParamPublicarLoteFabrica& p) {
    if (!p.ls_fp || !p.ls_conj || !p.end_conj || p.ends_vagas.size() != 3u) {
        throw std::runtime_error("publicar M16 v3 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasPublicarM16<3> bp{};
    for (int k = 0; k < 3; ++k) {
        resolver_vaga_publicar_m16(*p.ls_fp, *p.ends_vagas[size_t(k)],
                                   bp.conv_entrada[k], bp.ple_conv_state[k], bp.num_bonus[k]);
    }
    auto ptr = std::make_unique<ExecutorPublicarLoteHIP<3>>(p.sessao, *p.ls_conj, *p.end_conj, bp);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.capturar = [raw] { raw->capturar(); };
    r.resumo = [raw] { return std::pair<uint64_t, double>{raw->lancamentos, raw->captura_ms}; };
    r.executor = std::move(ptr);
    return r;
}

}  // namespace megakernel::host_win
