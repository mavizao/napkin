/**
 * Unidade de tradução HIP dedicada ao verify em lote `V = 2`.
 *
 * Responsabilidades:
 * - compilar em paralelo com as demais TUs os kernels `ExecutorVerifyLoteHIP<2>`;
 * - implementar `criar_verify_lote_v2_hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen.
 */
#define MK395_MOTOR_DLL 1
#include "../fabricas_executores_hip.h"
#include "../executor_verify_m16_hip.h"

namespace megakernel::host_win {

ResultadoFabricaExecutor criar_verify_lote_v2_hip(const ParamVerifyLoteFabrica& p) {
    if (!p.ls_f4 || !p.ls_conj || !p.end_conj || !p.pesos || p.ends_vagas.size() != 2u) {
        throw std::runtime_error("verify M16 v2 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasVerifyM16<2> banco{};
    for (int k = 0; k < 2; ++k) {
        banco.vagas[k] = resolver_vaga_verify_m16(*p.ls_f4, *p.ends_vagas[size_t(k)], p.paginas_pool_fp8);
    }
    banco.nivel_quente = p.nivel_quente;
    banco.escala_engram = p.escala_engram;
    banco.cap_gdn = p.cap_gdn;
    banco.grupos_max_qsa = p.grupos_max_qsa;
    banco.mscale_yarn = p.mscale_yarn;
    auto ptr = std::make_unique<ExecutorVerifyLoteHIP<2>>(
        p.sessao, *p.ls_conj, *p.end_conj, *p.pesos, banco, p.arena_base, p.arena_bytes,
        p.usar_wmma, p.fallback_engram);
    auto* raw = ptr.get();
    ResultadoFabricaExecutor r{};
    r.bytes_arena = raw->bytes_arena_usados();
    r.capturar = [raw] { raw->capturar(); };
    r.resumo = [raw] { return std::pair<uint64_t, double>{raw->lancamentos, raw->captura_ms}; };
    r.configurar_taps_dflash2 = [raw](uint16_t* taps) { raw->configurar_taps_dflash2(taps); };
    r.executor = std::move(ptr);
    return r;
}

}  // namespace megakernel::host_win
