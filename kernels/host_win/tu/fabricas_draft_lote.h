/**
 * Montagem dos executores de draft e de publicação em lote, comum às TUs `tu_draft_v{1,2,3,4}.hip`.
 *
 * Responsabilidades:
 * - resolver os ponteiros de cada vaga e instanciar `ExecutorDraftLoteHIP<V, R>`;
 * - resolver os ponteiros de cada vaga e instanciar `ExecutorPublicarLoteHIP<V>`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Cada TU instancia só o seu V, para as quatro compilarem em paralelo.
 */
#pragma once
#include "../fabricas_executores_hip.h"
#include "../executor_draft_m16_hip.h"

namespace megakernel::host_win {

/**
 * Monta e instancia `ExecutorDraftLoteHIP<V, R>`.
 *
 * @tparam V número de vagas (`1..4`)
 * @tparam R linhas de re-draft fundido (`0..3`; maior que zero só com `V = 1`)
 * @param p parâmetros de ligação, pesos e arena
 * @return ResultadoFabricaExecutor executor e callback de captura
 * @throws std::runtime_error parâmetros inválidos ou ligação fora do contrato
 */
template <int V, int R = 0>
ResultadoFabricaExecutor fabricar_draft_lote(const ParamDraftLoteFabrica& p) {
    if (!p.ls_forma || !p.ls_conj || !p.end_conj || !p.pesos || p.ends_vagas.size() != size_t(V))
        throw std::runtime_error("draft M16 factory: invalid parameters");
    megakernel::lote_real_m16::BancoVagasDraftM16<V> banco{};
    for (int k = 0; k < V; ++k)
        banco.vagas[k] = resolver_vaga_draft_m16<R>(*p.ls_forma, *p.ends_vagas[size_t(k)], p.paginas_pool_fp8);
    banco.grupos_max_qsa = p.grupos_max_qsa;
    banco.mscale_yarn = p.mscale_yarn;
    auto ptr = std::make_unique<ExecutorDraftLoteHIP<V, R>>(
        *p.ls_conj, *p.end_conj, *p.pesos, banco, p.arena_base, p.arena_bytes);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.bytes_arena = raw->bytes_arena_usados();
    r.capturar = [raw] { raw->capturar(); };
    r.executor = std::move(ptr);
    return r;
}

/**
 * Monta e instancia `ExecutorPublicarLoteHIP<V>`.
 *
 * @tparam V número de vagas (`1..4`)
 * @param p parâmetros de ligação
 * @return ResultadoFabricaExecutor executor, sem captura
 * @throws std::runtime_error parâmetros inválidos ou ligação fora do contrato
 */
template <int V>
ResultadoFabricaExecutor fabricar_publicar_lote(const ParamPublicarLoteFabrica& p) {
    if (!p.ls_fp || !p.ls_conj || !p.end_conj || p.ends_vagas.size() != size_t(V))
        throw std::runtime_error("publicar M16 factory: invalid parameters");
    megakernel::lote_real_m16::BancoVagasPublicarM16<V> bp{};
    for (int k = 0; k < V; ++k)
        resolver_vaga_publicar_m16(*p.ls_fp, *p.ends_vagas[size_t(k)],
                                   bp.conv_entrada[k], bp.ple_conv_state[k], bp.num_bonus[k]);
    auto ptr = std::make_unique<ExecutorPublicarLoteHIP<V>>(*p.ls_conj, *p.end_conj, bp);
    ResultadoFabricaExecutor r{};
    r.executor = std::move(ptr);
    return r;
}

}  // namespace megakernel::host_win
