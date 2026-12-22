/**
 * Unidade de tradução HIP dedicada ao caminho adaptativo `B=1 T=8` (`ExecutorAdaptativoB1HIP`) e ao proponente
 * paralelo `DFlash2` (`ExecutorDFlash2HIP`).
 *
 * Responsabilidades:
 * - compilar em paralelo os kernels de `adaptativo_b1.h`, `draft_m16.h` (`R=1..7`) e `kernels_dflash2.h`;
 * - implementar `criar_adaptativo_b1_hip` e `criar_dflash2_hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen.
 */
#define MK395_MOTOR_DLL 1
#include "../../native/gfx1151/engram/engram_sincrono.h"
#include "../fabricas_executores_hip.h"
#include "../executor_verify_adaptativo_hip.h"
#include "../executor_dflash2_hip.h"

namespace megakernel::host_win {

ResultadoFabricaAdaptativoB1 criar_adaptativo_b1_hip(const ParamAdaptativoB1Fabrica& p) {
    if (!p.pesos_v || !p.pesos_d || !p.ls_f4 || !p.end_f4 || !p.ls_fd3 || !p.end_fd3 ||
        !p.tabela_engram || !p.quente_engram) {
        throw std::runtime_error("adaptive B1 factory: invalid parameters");
    }
    const auto vagaV = resolver_vaga_verify_m16(*p.ls_f4, *p.end_f4, p.paginas_pool_fp8);
    megakernel::lote_real_m16::BancoVagasDraftM16<1> banco1{};
    uint64_t nPod = 0;
    banco1.vagas[0] = resolver_vaga_draft_m16<0>(*p.ls_fd3, *p.end_fd3, nPod, p.dedupar_base, p.paginas_pool_fp8);
    banco1.base_comum_peso = p.base_comum_peso;
    banco1.base_comum_escala = p.base_comum_escala;
    banco1.base_comum_mapa = p.base_comum_mapa;
    banco1.grupos_max_qsa = p.grupos_max_qsa;
    banco1.mscale_yarn = p.mscale_yarn;
    banco1.vocab_podado = int32_t(nPod);
    if (!parametros_cabeca_podada_draft(nPod, banco1.partes_podadas, banco1.partes_comuns,
                                        banco1.largas_podadas, banco1.corte_comum)) {
        throw std::runtime_error("adaptive B1 factory: pruned head N outside the closed table");
    }
    auto ptr = std::make_unique<ExecutorAdaptativoB1HIP>(
        *p.pesos_v, *p.pesos_d, vagaV, banco1, *p.tabela_engram, *p.quente_engram,
        p.nivel_quente_dev, p.escala_engram, p.eos, p.cap_gdn, p.grupos_max_qsa,
        p.arena_base, p.arena_bytes);
    auto* raw = ptr.get();
    ResultadoFabricaAdaptativoB1 r{};
    r.capturar = [raw] { raw->capturar(); };
    r.configurar_taps_dflash2 = [raw](uint16_t* taps) { raw->configurar_taps_dflash2(taps); };
    r.executor = std::move(ptr);
    return r;
}

ResultadoFabricaDFlash2 criar_dflash2_hip(const ParamDFlash2Fabrica& p) {
    if (!p.pesos_v || !p.pesos_d || !p.ls_fd3 || !p.end_fd3) {
        throw std::runtime_error("DFlash2 factory: invalid parameters");
    }
    megakernel::lote_real_m16::BancoVagasDraftM16<1> banco1{};
    uint64_t nPod = 0;
    banco1.vagas[0] = resolver_vaga_draft_m16<0>(*p.ls_fd3, *p.end_fd3, nPod, p.dedupar_base, p.paginas_pool_fp8);
    banco1.base_comum_peso = p.base_comum_peso;
    banco1.base_comum_escala = p.base_comum_escala;
    banco1.base_comum_mapa = p.base_comum_mapa;
    banco1.vocab_podado = int32_t(nPod);
    if (!parametros_cabeca_podada_draft(nPod, banco1.partes_podadas, banco1.partes_comuns,
                                        banco1.largas_podadas, banco1.corte_comum)) {
        throw std::runtime_error("DFlash2 factory: pruned head N outside the closed table");
    }
    megakernel::dflash2::ConfigHistereseDFlash2 cfgDf2{};
    cfgDf2.al_min = p.al_min;
    const int8_t* cabPeso = reinterpret_cast<const int8_t*>(banco1.base_comum_peso);
    const float* cabEsc = banco1.base_comum_escala;
    const int32_t* cabMapa = banco1.base_comum_mapa;
    const int32_t cabLinhas = banco1.corte_comum > 0 ? banco1.corte_comum : banco1.vocab_podado;
    VinculosCabecaMXFP4DFlash2 cabMx{};
    if (p.pesos_d->cabeca_base_mxfp4) {
        const auto& bm = *p.pesos_d->cabeca_base_mxfp4;
        cabMx.peso_mx = bm.peso_mx;
        cabMx.escala_e8m0 = bm.escala_mx;
        cabMx.mapa_mx = bm.mapa_mx;
        cabMx.linhas_mx = bm.n_base;
        if (!bm.sem_cauda && banco1.corte_comum > 0 && banco1.vocab_podado > banco1.corte_comum) {
            cabMx.cauda_peso = reinterpret_cast<const int8_t*>(banco1.vagas[0].cabeca_cauda_peso);
            cabMx.cauda_escala = banco1.vagas[0].cabeca_cauda_escala;
            cabMx.cauda_mapa = banco1.vagas[0].cabeca_cauda_mapa;
            cabMx.cauda_linhas = banco1.vocab_podado - banco1.corte_comum;
        }
    }
    auto ptr = std::make_unique<ExecutorDFlash2HIP>(
        p.dir_checkpoint, p.pesos_v->embed_peso, p.pesos_v->embed_escala,
        cabPeso, cabEsc, cabMapa, cabLinhas, cfgDf2, cabMx);
    ResultadoFabricaDFlash2 r{};
    r.taps_brutos = ptr->buffer_taps_brutos();
    r.taps_prefill = ptr->buffer_taps_prefill();
    r.bytes_pesos_gpu = ptr->bytes_pesos_gpu();
    r.cab_linhas = cabLinhas;
    r.mx_linhas = cabMx.linhas_mx;
    r.cauda_linhas = cabMx.cauda_linhas;
    r.executor = std::move(ptr);
    return r;
}

}  // namespace megakernel::host_win
