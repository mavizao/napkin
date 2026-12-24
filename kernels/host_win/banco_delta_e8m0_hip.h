/**
 * Bancos de escala MoE do modelo alvo em `Delta-E8M0` (sem perda, δ = 0), adotados do residente.
 *
 * Responsabilidades:
 * - conferir que os `3 * CAMADAS` bancos MoE `E8M0` do plano vieram comprimidos em `Delta-E8M0` pelo residente
 *   (`mxfp4_delta_e8m0=1`), sem cópia nem memória extra na sessão;
 * - entregar os ponteiros comprimidos aos pesos do verify (`mapear_escala_moe`) e ao prefill grande
 *   (`OverlayDeltaE8M0Prefill`).
 *
 * @package megakernel.host_win
 * @llmdoc A compressão e a conferência de ida e volta são do residente (`mxfp4_delta_e8m0.h`,
 *   `comprimir_um_banco_moe_delta_e8m0_hip`). Banco que não veio comprimido é erro.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ligacao_prefill_grande.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"

namespace megakernel::host_win {

/**
 * Converte erro HIP dos bancos `Delta-E8M0` em exceção explícita.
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
     * Confere e indexa os bancos MoE comprimidos do plano.
     *
     * @param plano plano da sessão, com os bancos do residente já adotados
     * @throws std::runtime_error quantidade ou geometria inesperada, banco que não veio comprimido, cabeçalho inválido
     *   ou falha HIP
     * @llmdoc Lê só o cabeçalho de cada banco. Não aloca memória do dispositivo.
     */
    explicit BancoDeltaE8M0SessaoHIP(const Plano& plano) {
        size_t bancos = 0u;
        uint64_t bytes_brutos = 0u, bytes_comp = 0u;
        for (const auto& b : plano.bancos) {
            if (b.classe != "peso" || b.dtype != "E8M0" ||
                b.camada < 0 || b.camada >= int(dimensoes_modelo::CAMADAS)) {
                continue;
            }
            if (!b.endereco || b.bytes != BYTES_BRUTOS_MOE_ESPERADOS) {
                throw std::runtime_error("BancoDeltaE8M0: MoE scale bank outside the expected geometry in the Plan: " +
                                         b.nome);
            }
            if (!b.bytes_delta_e8m0 || b.bytes_delta_e8m0 > UINT32_MAX) {
                throw std::runtime_error("BancoDeltaE8M0: bank not delivered in Delta-E8M0 by the resident: " + b.nome);
            }
            const auto* ptr = reinterpret_cast<const uint8_t*>(b.endereco);
            mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0 hdr{};
            exigir_hip_banco_delta_e8m0(hipMemcpy(&hdr, ptr, sizeof(hdr), hipMemcpyDeviceToHost), "D2H header");
            if (hdr.magica != mxfp4_delta_e8m0::MAGICA_DELTA_E8M0 ||
                hdr.bytes_brutos != b.bytes ||
                hdr.num_superblocos != NUM_SB_MOE_ESPERADO ||
                mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(hdr.num_superblocos, hdr.bytes_fluxo_exc) !=
                    size_t(b.bytes_delta_e8m0)) {
                throw std::runtime_error("BancoDeltaE8M0: invalid Delta-E8M0 header at " + b.nome);
            }
            const FatiaDeltaE8M0Prefill fatia{ptr, uint32_t(b.bytes_delta_e8m0)};
            por_nome_.emplace(b.nome, fatia);
            por_endereco_.emplace(ptr, fatia);
            ++bancos;
            bytes_brutos += b.bytes;
            bytes_comp += b.bytes_delta_e8m0;
        }
        if (bancos != size_t(dimensoes_modelo::CAMADAS) * 3u) {
            throw std::runtime_error("BancoDeltaE8M0: unexpected number of MoE E8M0 banks in the Plan: " +
                                     std::to_string(bancos));
        }
        montar_overlay_prefill_();
        std::printf("serve mxfp4_delta_e8m0=sim scope=moe_target bancos=%zu raw_bytes=%llu comp_bytes=%llu\n", bancos,
                    (unsigned long long)bytes_brutos, (unsigned long long)bytes_comp);
        std::fflush(stdout);
    }

    BancoDeltaE8M0SessaoHIP(const BancoDeltaE8M0SessaoHIP&) = delete;
    BancoDeltaE8M0SessaoHIP& operator=(const BancoDeltaE8M0SessaoHIP&) = delete;

    /**
     * Retorna o overlay MoE pré-montado para `ExecutorPrefillGrandeHIP::configurar_delta_e8m0`.
     *
     * @return const OverlayDeltaE8M0Prefill& referência estável durante toda a vida da sessão
     * @llmdoc Os ponteiros internos permanecem válidos até a destruição de `BancoDeltaE8M0SessaoHIP`.
     */
    const OverlayDeltaE8M0Prefill& overlay_prefill() const noexcept { return overlay_prefill_; }

    /**
     * Resolve o banco `Delta-E8M0` de uma escala MoE pelo endereço dela no residente.
     *
     * @param ptr endereço device do banco no residente
     * @param contexto rótulo diagnóstico para mensagem de erro
     * @return const uint8_t* o mesmo endereço, conferido
     * @throws std::runtime_error quando `ptr` não é um dos bancos MoE comprimidos
     */
    const uint8_t* mapear_escala_moe(const uint8_t* ptr, const char* contexto) const {
        const auto it = por_endereco_.find(ptr);
        if (it == por_endereco_.end()) {
            throw std::runtime_error(std::string("BancoDeltaE8M0: address not mapped at ") + contexto);
        }
        return it->second.ptr;
    }
private:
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
     * @llmdoc Executado uma única vez no fim do construtor.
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

    std::unordered_map<std::string, FatiaDeltaE8M0Prefill> por_nome_;
    std::unordered_map<const uint8_t*, FatiaDeltaE8M0Prefill> por_endereco_;
    OverlayDeltaE8M0Prefill overlay_prefill_{};
};

}  // namespace megakernel::host_win
