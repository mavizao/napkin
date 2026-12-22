/**
 * Unidade de tradução HIP dedicada ao verify em lote `V = 1` e resolução de `PesosModeloVerifyM16`.
 *
 * Responsabilidades:
 * - compilar em paralelo com as demais TUs os kernels `ExecutorVerifyLoteHIP<1>` (4 grafos: greedy, greedy+pub,
 *   stoch, stoch+pub);
 * - implementar `criar_pesos_verify_m16_hip` e `criar_verify_lote_v1_hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen.
 */
#define MK395_MOTOR_DLL 1
#include "../fabricas_executores_hip.h"
#include "../executor_verify_m16_hip.h"

namespace megakernel::host_win {

std::shared_ptr<PesosModeloVerifyM16> criar_pesos_verify_m16_hip(
    const std::vector<Ligacao>& ls,
    const std::vector<uint64_t>& end,
    const Plano* plano,
    const float* yarn_freq_dev,
    const std::function<const uint8_t*(const uint8_t*, const char*)>& mapear_delta_e8m0) {
    auto p = std::make_shared<PesosModeloVerifyM16>(resolver_pesos_verify_m16(ls, end, plano));
    if (yarn_freq_dev) {
        for (int c = 0; c < int(dimensoes_modelo::CAMADAS); ++c) {
            if (p->camadas[size_t(c)].qsa) {
                p->camadas[size_t(c)].qsa_pesos.frequencias = yarn_freq_dev;
            }
        }
    }
    if (mapear_delta_e8m0) {
        for (int c = 0; c < int(dimensoes_modelo::CAMADAS); ++c) {
            auto& cam = p->camadas[size_t(c)];
            cam.moe_banco.gate_s = mapear_delta_e8m0(cam.moe_banco.gate_s, "verify moe.gs");
            cam.moe_banco.up_s = mapear_delta_e8m0(cam.moe_banco.up_s, "verify moe.us");
            cam.moe_banco.down_s = mapear_delta_e8m0(cam.moe_banco.down_s, "verify moe.ds");
        }
        p->usar_delta_e8m0 = true;
    }
    return p;
}

ResultadoFabricaExecutor criar_verify_lote_v1_hip(const ParamVerifyLoteFabrica& p) {
    if (!p.ls_f4 || !p.ls_conj || !p.end_conj || !p.pesos || p.ends_vagas.size() != 1u) {
        throw std::runtime_error("verify M16 v1 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasVerifyM16<1> banco{};
    banco.vagas[0] = resolver_vaga_verify_m16(*p.ls_f4, *p.ends_vagas[0], p.paginas_pool_fp8);
    banco.nivel_quente = p.nivel_quente;
    banco.escala_engram = p.escala_engram;
    banco.cap_gdn = p.cap_gdn;
    banco.grupos_max_qsa = p.grupos_max_qsa;
    banco.mscale_yarn = p.mscale_yarn;
    auto ptr = std::make_unique<ExecutorVerifyLoteHIP<1>>(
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
