/**
 * Pool de sessão GPU para compressão sem perda (lossless, δ = 0) `Delta-E8M0` v2 exclusiva dos bancos MoE do modelo alvo.
 *
 * Responsabilidades:
 * - adotar com `0 B` extras de VRAM (`modo_vram=nativo_liberado`) os `3 * CAMADAS` bancos MoE `E8M0` quando já vierem
 *   comprimidos em `Delta-E8M0` pelo `residente_pesos.exe` (`mxfp4_delta_e8m0=1`) ou pela carga própria do `mk395_host`,
 *   onde os `3,782 GB` brutos foram liberados por `hipFree` logo após a carga (`+2,879 GiB` reais de VRAM livre);
 * - quando a troca roda em A-B-B-A sobre um `residente_pesos.exe` carregado em `E8M0` bruto (`modo_vram=overlay_residente_bruto`),
 *   comprimir em paralelo na GPU (2 passadas) os `3 * CAMADAS` bancos MoE em um pool de sessão alinhado a 256 B e
 *   reportar separadamente `reducao_formato_gib` e `vram_liquida_sessao_gib`, sem alegar economia líquida sobre o bruto retido;
 * - verificar exaustivamente na GPU o roundtrip bit a bit (`verificar_roundtrip_delta_e8m0_kernel` e
 *   `verificar_roundtrip_fixo_delta_e8m0_kernel<NUM_SB_ESPERADO_MOE>`) sobre 100% dos ~3,78 bilhões de blocos de escala
 *   MoE pelos 6 leitores device (genéricos e `NUM_SB` fixo, arbitrários e `wave32`/`PrefetchOnda32DeltaE8M0<..., 10>`),
 *   falhando ruidosamente (`throw`) se houver qualquer divergência;
 * - aplicar os ponteiros MoE comprimidos a `PesosModeloVerifyM16` e a `OverlayDeltaE8M0Prefill`.
 *
 * @package megakernel.host_win
 * @llmdoc Quando `mxfp4_delta_e8m0=nao` (padrão), esta classe não é instanciada (0 B de VRAM e 0 impacto na produção).
 *   Alocada antes de `dimensionar_nivel_quente` para preservar integralmente a margem de 2 GiB de VRAM livre da sessão.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ligacao_prefill_grande.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"

namespace megakernel::host_win {

/**
 * Converte erro HIP do pool `Delta-E8M0` em exceção explícita.
 *
 * @param err código retornado pela API HIP
 * @param etapa contexto da operação
 * @return void
 * @throws std::runtime_error quando `err != hipSuccess`
 * @llmdoc Nunca ignora falha de alocação, cópia ou lançamento.
 */
inline void exigir_hip_banco_delta_e8m0(hipError_t err, const char* etapa) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("BancoDeltaE8M0 (") + etapa + "): " + hipGetErrorString(err));
    }
}

/**
 * Lê e valida `MK395_DELTA_E8M0` (`sim|nao|1|0`) do ambiente com falha ruidosa em valores inválidos.
 *
 * @param definido_out recebe `true` quando a variável está presente e não vazia no ambiente
 * @return bool valor interpretado (`false` quando ausente/vazia)
 * @throws std::invalid_argument quando `MK395_DELTA_E8M0` contém valor fora de `sim|nao|1|0`
 * @llmdoc Delega para `mxfp4_delta_e8m0::ler_delta_e8m0_ambiente_opcional`, impedindo desligamento silencioso.
 */
inline bool delta_e8m0_ambiente_opcional(bool& definido_out) {
    return mxfp4_delta_e8m0::ler_delta_e8m0_ambiente_opcional(definido_out);
}

/**
 * Gerenciador de sessão dos bancos comprimidos `Delta-E8M0` v2 restrito aos bancos MoE do modelo alvo.
 *
 * @llmdoc Construído uma única vez na abertura da sessão sobre os `3 * CAMADAS` bancos `E8M0` do MoE alvo no `Plano`.
 */
class BancoDeltaE8M0SessaoHIP {
public:
    /** Bytes brutos canônicos de cada banco `E8M0` de escala MoE (`MOE_LINHAS_ROTEADOR * MOE_INTERMEDIARIO * OCULTO / 32`). */
    static constexpr uint64_t BYTES_BRUTOS_MOE_ESPERADOS =
        uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
        (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);

    /** Super-blocos de 256 escalas por banco MoE (`NUM_SB` constante compilado nos kernels de decode e prefill). */
    static constexpr uint32_t NUM_SB_MOE_ESPERADO =
        mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE_ESPERADOS));

    /**
     * Adota bancos MoE já comprimidos na carga/residente (`0 B` extras) ou comprime sobre residente bruto e valida `δ = 0`.
     *
     * @param plano plano carregado da sessão
     * @throws std::runtime_error ausência/mistura de bancos MoE E8M0, cabeçalho/tamanho inválido, falha HIP ou erro de roundtrip
     * @llmdoc Em `nativo_liberado`, os `3,782 GB` brutos já foram liberados por `hipFree` na carga e `pool_dev_` permanece
     *   nulo. Em `overlay_residente_bruto`, executa 2 passadas GPU + dupla verificação de roundtrip (`VisaoDeltaE8M0` e `NUM_SB`).
     */
    explicit BancoDeltaE8M0SessaoHIP(const Plano& plano) {
        const auto t0 = std::chrono::steady_clock::now();

        struct ItemBanco {
            std::string nome;
            const uint8_t* bruto_ptr = nullptr;
            uint32_t bytes_brutos = 0;
            uint32_t bytes_ja_comp = 0;
            uint32_t num_sb = 0;
            uint32_t bytes_fluxo_exc = 0;
            uint32_t bytes_comp = 0;
            size_t offset_pool = 0;
            uint32_t* hi_dev = nullptr;
            std::vector<uint32_t> off_host;
        };

        std::vector<ItemBanco> itens;
        itens.reserve(size_t(dimensoes_modelo::CAMADAS) * 3u);
        size_t qtd_ja_comp = 0u;
        for (const auto& b : plano.bancos) {
            if (b.classe != "peso" || b.dtype != "E8M0" ||
                b.camada < 0 || b.camada >= int(dimensoes_modelo::CAMADAS)) {
                continue;
            }
            if (!b.endereco || b.bytes != BYTES_BRUTOS_MOE_ESPERADOS || b.bytes > UINT32_MAX) {
                throw std::runtime_error("BancoDeltaE8M0: MoE scale bank outside the expected geometry in the Plan: " +
                                         b.nome);
            }
            ItemBanco it{};
            it.nome = b.nome;
            it.bruto_ptr = reinterpret_cast<const uint8_t*>(b.endereco);
            it.bytes_brutos = uint32_t(b.bytes);
            it.num_sb = mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(it.bytes_brutos);
            if (it.num_sb != NUM_SB_MOE_ESPERADO) {
                throw std::runtime_error("BancoDeltaE8M0: num_sb differs from NUM_SB_MOE_ESPERADO at " + b.nome);
            }
            if (b.bytes_delta_e8m0 > 0u) {
                if (b.bytes_delta_e8m0 > UINT32_MAX) {
                    throw std::runtime_error("BancoDeltaE8M0: bytes_delta_e8m0 exceeded 4 GiB at " + b.nome);
                }
                it.bytes_ja_comp = uint32_t(b.bytes_delta_e8m0);
                ++qtd_ja_comp;
            }
            itens.push_back(std::move(it));
        }
        if (itens.size() != size_t(dimensoes_modelo::CAMADAS) * 3u) {
            throw std::runtime_error("BancoDeltaE8M0: unexpected number of MoE E8M0 banks in the Plan: " +
                                     std::to_string(itens.size()));
        }
        if (qtd_ja_comp != 0u && qtd_ja_comp != itens.size()) {
            throw std::runtime_error("BancoDeltaE8M0: invalid mixed state between raw and compressed MoE banks");
        }

        if (qtd_ja_comp == itens.size()) {
            uint64_t alocado_residente = 0u;
            for (auto& it : itens) {
                mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0 hdr{};
                exigir_hip_banco_delta_e8m0(
                    hipMemcpy(&hdr, it.bruto_ptr, sizeof(hdr), hipMemcpyDeviceToHost),
                    "D2H native header");
                const size_t esperado_comp =
                    mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(hdr.num_superblocos, hdr.bytes_fluxo_exc);
                if (hdr.magica != mxfp4_delta_e8m0::MAGICA_DELTA_E8M0 ||
                    hdr.bytes_brutos != it.bytes_brutos ||
                    hdr.num_superblocos != NUM_SB_MOE_ESPERADO ||
                    esperado_comp != size_t(it.bytes_ja_comp)) {
                    throw std::runtime_error("BancoDeltaE8M0: invalid native Delta-E8M0 header at " + it.nome);
                }
                it.bytes_comp = it.bytes_ja_comp;
                bytes_brutos_plano_ += it.bytes_brutos;
                bytes_comp_plano_ += it.bytes_comp;
                alocado_residente += ((uint64_t(it.bytes_comp) + 255ull) / 256ull) * 256ull;
                const FatiaDeltaE8M0Prefill fatia{it.bruto_ptr, it.bytes_comp};
                por_nome_.emplace(it.nome, fatia);
                por_endereco_bruto_.emplace(it.bruto_ptr, fatia);
            }
            montar_overlay_prefill_();
            bancos_comprimidos_ = itens.size();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double vram_econ_gib =
                double(bytes_brutos_plano_ - alocado_residente) / (1024.0 * 1024.0 * 1024.0);
            const double bits_esc = (8.0 * double(bytes_comp_plano_)) / double(bytes_brutos_plano_);
            std::printf(
                "serve mxfp4_delta_e8m0=sim mode_vram=native_released scope=moe_target bancos=%zu raw_bytes=%llu "
                "comp_bytes=%llu pool_session_bytes=0 vram_saved_gib=%.3f bits_per_scale=%.3f "
                "scratch_l2_kb=0 time_ms=%.1f\n",
                bancos_comprimidos_,
                (unsigned long long)bytes_brutos_plano_,
                (unsigned long long)bytes_comp_plano_,
                vram_econ_gib,
                bits_esc,
                ms);
            std::fflush(stdout);
            return;
        }

        uint32_t* bexc_temp_dev = nullptr;
        uint32_t* off_temp_dev = nullptr;
        uint32_t* err_dev = nullptr;
        auto limpar_construcao = [&]() noexcept {
            for (auto& it : itens) {
                if (it.hi_dev) {
                    (void)hipFree(it.hi_dev);
                    it.hi_dev = nullptr;
                }
            }
            if (err_dev) {
                (void)hipFree(err_dev);
                err_dev = nullptr;
            }
            if (off_temp_dev) {
                (void)hipFree(off_temp_dev);
                off_temp_dev = nullptr;
            }
            if (bexc_temp_dev) {
                (void)hipFree(bexc_temp_dev);
                bexc_temp_dev = nullptr;
            }
        };

        try {
            exigir_hip_banco_delta_e8m0(
                hipMalloc(reinterpret_cast<void**>(&bexc_temp_dev), size_t(NUM_SB_MOE_ESPERADO) * sizeof(uint32_t)),
                "alloc bexc_temp");
            exigir_hip_banco_delta_e8m0(
                hipMalloc(reinterpret_cast<void**>(&off_temp_dev), size_t(NUM_SB_MOE_ESPERADO) * sizeof(uint32_t)),
                "alloc off_temp");
            exigir_hip_banco_delta_e8m0(hipMalloc(reinterpret_cast<void**>(&err_dev), sizeof(uint32_t)),
                                        "alloc err_dev");
            exigir_hip_banco_delta_e8m0(hipMemsetAsync(err_dev, 0, sizeof(uint32_t), nullptr), "zero err_dev");

            std::vector<uint32_t> bexc_host(NUM_SB_MOE_ESPERADO);
            size_t cursor_pool = 0u;

            for (auto& it : itens) {
                exigir_hip_banco_delta_e8m0(
                    hipMalloc(reinterpret_cast<void**>(&it.hi_dev), size_t(it.num_sb) * sizeof(uint32_t)),
                    "alloc hi_dev item");
                const uint32_t blocos = (it.num_sb + 7u) / 8u;
                hipLaunchKernelGGL(mxfp4_delta_e8m0::analisar_superblocos_delta_e8m0_kernel,
                                   dim3(blocos), dim3(256u), 0, nullptr,
                                   it.bruto_ptr, it.bytes_brutos, it.num_sb, it.hi_dev, bexc_temp_dev);
                exigir_hip_banco_delta_e8m0(hipGetLastError(), "parse item");
                exigir_hip_banco_delta_e8m0(
                    hipMemcpy(bexc_host.data(), bexc_temp_dev, size_t(it.num_sb) * sizeof(uint32_t),
                              hipMemcpyDeviceToHost),
                    "D2H bexc item");

                it.off_host.resize(it.num_sb);
                uint64_t acum = 0u;
                for (uint32_t s = 0; s < it.num_sb; ++s) {
                    it.off_host[s] = uint32_t(acum);
                    acum += bexc_host[s];
                }
                if (acum > UINT32_MAX) {
                    throw std::runtime_error("BancoDeltaE8M0: exception stream exceeded 4 GiB at " + it.nome);
                }
                it.bytes_fluxo_exc = uint32_t(acum);
                const size_t bytes_c = mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(it.num_sb, it.bytes_fluxo_exc);
                if (bytes_c > UINT32_MAX) {
                    throw std::runtime_error("BancoDeltaE8M0: compressed bank exceeded 4 GiB at " + it.nome);
                }
                it.bytes_comp = uint32_t(bytes_c);
                it.offset_pool = cursor_pool;
                cursor_pool += ((bytes_c + 255u) / 256u) * 256u;

                bytes_brutos_plano_ += it.bytes_brutos;
                bytes_comp_plano_ += it.bytes_comp;
            }

            bytes_pool_alinhados_ = cursor_pool;
            exigir_hip_banco_delta_e8m0(hipMalloc(reinterpret_cast<void**>(&pool_dev_), bytes_pool_alinhados_),
                                        "alloc pool_dev");
            exigir_hip_banco_delta_e8m0(hipMemsetAsync(pool_dev_, 0, bytes_pool_alinhados_, nullptr),
                                        "zero pool_dev");

            for (auto& it : itens) {
                uint8_t* dst = pool_dev_ + it.offset_pool;
                exigir_hip_banco_delta_e8m0(
                    hipMemcpyAsync(off_temp_dev, it.off_host.data(), size_t(it.num_sb) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, nullptr),
                    "H2D off item");
                const uint32_t blocos = (it.num_sb + 7u) / 8u;
                hipLaunchKernelGGL(mxfp4_delta_e8m0::empacotar_superblocos_delta_e8m0_kernel,
                                   dim3(blocos), dim3(256u), 0, nullptr,
                                   it.bruto_ptr, it.bytes_brutos, it.num_sb, it.bytes_fluxo_exc,
                                   it.hi_dev, off_temp_dev, dst);
                exigir_hip_banco_delta_e8m0(hipGetLastError(), "pack item");

                hipLaunchKernelGGL(mxfp4_delta_e8m0::verificar_roundtrip_delta_e8m0_kernel,
                                   dim3(it.num_sb), dim3(256u), 0, nullptr,
                                   it.bruto_ptr, dst, it.bytes_brutos, err_dev);
                exigir_hip_banco_delta_e8m0(hipGetLastError(), "verify vision roundtrip item");

                hipLaunchKernelGGL(
                    (mxfp4_delta_e8m0::verificar_roundtrip_fixo_delta_e8m0_kernel<NUM_SB_MOE_ESPERADO>),
                    dim3(it.num_sb), dim3(256u), 0, nullptr,
                    it.bruto_ptr, dst, it.bytes_brutos, err_dev);
                exigir_hip_banco_delta_e8m0(hipGetLastError(), "verify fixed roundtrip item");

                (void)hipFree(it.hi_dev);
                it.hi_dev = nullptr;

                const FatiaDeltaE8M0Prefill fatia{dst, it.bytes_comp};
                por_nome_.emplace(it.nome, fatia);
                por_endereco_bruto_.emplace(it.bruto_ptr, fatia);
            }

            uint32_t erros_total = 0u;
            exigir_hip_banco_delta_e8m0(hipMemcpy(&erros_total, err_dev, sizeof(uint32_t), hipMemcpyDeviceToHost),
                                        "D2H err_dev total");
            if (erros_total != 0u) {
                throw std::runtime_error("BancoDeltaE8M0: GPU roundtrip parity failure (" +
                                         std::to_string(erros_total) + " escalas divergentes)");
            }

            limpar_construcao();
            montar_overlay_prefill_();
            bancos_comprimidos_ = itens.size();

            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double reducao_fmt_gib =
                double(bytes_brutos_plano_ - bytes_comp_plano_) / (1024.0 * 1024.0 * 1024.0);
            const double vram_liq_sessao_gib =
                -double(bytes_pool_alinhados_) / (1024.0 * 1024.0 * 1024.0);
            const double bits_esc = (8.0 * double(bytes_comp_plano_)) / double(bytes_brutos_plano_);
            std::printf(
                "serve mxfp4_delta_e8m0=sim mode_vram=overlay_resident_raw scope=moe_target bancos=%zu "
                "raw_bytes=%llu comp_bytes=%llu pool_session_bytes=%llu reduction_format_gib=%.3f "
                "vram_net_session_gib=%.3f bits_per_scale=%.3f scratch_l2_kb=0 errors_roundtrip=0 time_ms=%.1f\n",
                bancos_comprimidos_,
                (unsigned long long)bytes_brutos_plano_,
                (unsigned long long)bytes_comp_plano_,
                (unsigned long long)bytes_pool_alinhados_,
                reducao_fmt_gib,
                vram_liq_sessao_gib,
                bits_esc,
                ms);
            std::fflush(stdout);
        } catch (...) {
            limpar_construcao();
            liberar_pool_();
            throw;
        }
    }

    BancoDeltaE8M0SessaoHIP(const BancoDeltaE8M0SessaoHIP&) = delete;
    BancoDeltaE8M0SessaoHIP& operator=(const BancoDeltaE8M0SessaoHIP&) = delete;

    /**
     * Libera o pool comprimido da sessão.
     *
     * @llmdoc Destrutor sem lançamento de exceções; delega para `liberar_pool_()`.
     */
    ~BancoDeltaE8M0SessaoHIP() { liberar_pool_(); }

    /**
     * Retorna o overlay MoE pré-montado para `ExecutorPrefillGrandeHIP::configurar_delta_e8m0`.
     *
     * @return const OverlayDeltaE8M0Prefill& referência estável durante toda a vida da sessão
     * @llmdoc Os ponteiros internos permanecem válidos até a destruição de `BancoDeltaE8M0SessaoHIP`.
     */
    const OverlayDeltaE8M0Prefill& overlay_prefill() const noexcept { return overlay_prefill_; }

    /**
     * Resolve o ponteiro device comprimido `Delta-E8M0` correspondente a um banco `E8M0` bruto do residente.
     *
     * @param ptr_bruto ponteiro device original no residente
     * @param contexto rótulo diagnóstico para mensagem de erro
     * @return const uint8_t* ponteiro comprimido no pool da sessão
     * @throws std::runtime_error quando `ptr_bruto` não pertence aos bancos MoE comprimidos
     */
    const uint8_t* mapear_escala_moe(const uint8_t* ptr_bruto, const char* contexto) const {
        return exigir_por_endereco_(ptr_bruto, contexto).ptr;
    }

    /**
     * Vincula apenas os ponteiros de escala MoE (`moe_banco.{gate_s,up_s,down_s}`) de `PesosModeloVerifyM16` às fatias
     * `Delta-E8M0` e liga `usar_delta_e8m0` (mantendo `ent_escala_e8m0` e `sai_escala_e8m0` densas em `E8M0` bruto).
     *
     * @param p descritor de pesos do verify M16 (antes de instanciar `ExecutorVerifyLoteHIP` e `ExecutorAdaptativoB1HIP`)
     * @return void
     * @throws std::runtime_error ponteiro MoE `E8M0` não encontrado no pool comprimido
     * @llmdoc Substitui in-place `gate_s`, `up_s` e `down_s` nas `CAMADAS` camadas do modelo alvo e habilita `usar_delta_e8m0`.
     */
    template <class PesosVerify>
    void aplicar_verify(PesosVerify& p) const {
        for (int c = 0; c < int(dimensoes_modelo::CAMADAS); ++c) {
            auto& cam = p.camadas[size_t(c)];
            cam.moe_banco.gate_s = exigir_por_endereco_(cam.moe_banco.gate_s, "verify moe.gs").ptr;
            cam.moe_banco.up_s = exigir_por_endereco_(cam.moe_banco.up_s, "verify moe.us").ptr;
            cam.moe_banco.down_s = exigir_por_endereco_(cam.moe_banco.down_s, "verify moe.ds").ptr;
        }
        p.usar_delta_e8m0 = true;
    }

private:
    /**
     * Libera a memória device do pool unificado se alocada.
     *
     * @return void
     * @llmdoc Idempotente e `noexcept`, seguro tanto no destrutor quanto no rollback do construtor.
     */
    void liberar_pool_() noexcept {
        if (pool_dev_) {
            (void)hipFree(pool_dev_);
            pool_dev_ = nullptr;
        }
    }

    /**
     * Resolve uma fatia comprimida a partir do endereço device do banco `E8M0` bruto original.
     *
     * @param ptr_bruto ponteiro device original no residente
     * @param contexto rótulo diagnóstico para mensagem de erro
     * @return FatiaDeltaE8M0Prefill fatia comprimida correspondente no pool
     * @throws std::runtime_error quando `ptr_bruto` não pertence aos bancos MoE comprimidos
     * @llmdoc Garante correspondência 1:1 entre os bancos MoE do residente e as fatias `Delta-E8M0`.
     */
    FatiaDeltaE8M0Prefill exigir_por_endereco_(const uint8_t* ptr_bruto, const char* contexto) const {
        const auto it = por_endereco_bruto_.find(ptr_bruto);
        if (it == por_endereco_bruto_.end()) {
            throw std::runtime_error(std::string("BancoDeltaE8M0: raw address not mapped at ") + contexto);
        }
        return it->second;
    }

    /**
     * Busca uma fatia comprimida pelo nome lógico do banco no `Plano`.
     *
     * @param nome identificador do banco no manifesto (ex.: `L00.moe.gs`)
     * @return FatiaDeltaE8M0Prefill fatia encontrada ou vazia (`ptr == nullptr`) se ausente
     * @llmdoc Usado por `montar_overlay_prefill_()` antes da checagem obrigatória por camada.
     */
    FatiaDeltaE8M0Prefill buscar_por_nome_opcional_(const std::string& nome) const {
        const auto it = por_nome_.find(nome);
        return (it != por_nome_.end()) ? it->second : FatiaDeltaE8M0Prefill{};
    }

    /**
     * Preenche `overlay_prefill_` para todas as `CAMADAS` do modelo alvo validando presença de `gs`, `us` e `ds`.
     *
     * @return void
     * @throws std::runtime_error caso algum banco MoE de escala não tenha fatia comprimida correspondente
     * @llmdoc Executado uma única vez no fim do construtor após o empacotamento e a verificação de roundtrip.
     */
    void montar_overlay_prefill_() {
        for (uint32_t i = 0; i < dimensoes_modelo::CAMADAS; ++i) {
            const std::string pre = prefixo_prefill_grande(i);
            overlay_prefill_.moe_gs[i] = buscar_por_nome_opcional_(banco_do_binding(pre + ".moe.gs"));
            overlay_prefill_.moe_us[i] = buscar_por_nome_opcional_(banco_do_binding(pre + ".moe.us"));
            overlay_prefill_.moe_ds[i] = buscar_por_nome_opcional_(banco_do_binding(pre + ".moe.ds"));
            if (!overlay_prefill_.moe_gs[i].ptr || !overlay_prefill_.moe_us[i].ptr || !overlay_prefill_.moe_ds[i].ptr) {
                throw std::runtime_error("BancoDeltaE8M0: compressed MoE bank missing for prefill at layer " + pre);
            }
        }
    }

    uint8_t* pool_dev_ = nullptr;
    size_t bancos_comprimidos_ = 0u;
    uint64_t bytes_brutos_plano_ = 0u;
    uint64_t bytes_comp_plano_ = 0u;
    uint64_t bytes_pool_alinhados_ = 0u;
    std::unordered_map<std::string, FatiaDeltaE8M0Prefill> por_nome_;
    std::unordered_map<const uint8_t*, FatiaDeltaE8M0Prefill> por_endereco_bruto_;
    OverlayDeltaE8M0Prefill overlay_prefill_{};
};

}  // namespace megakernel::host_win
