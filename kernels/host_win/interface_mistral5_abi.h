/**
 * Contrato ABI C-POD para transferência dos ponteiros device dos pesos do Mistral 5 Nano entre o processo residente
 * (`residente_pesos.exe` / `napkin-resident`) e a biblioteca do motor (`mk395_motor.dll` / `libnapkin-engine.so`).
 *
 * Responsabilidades:
 * - definir `TabelaPesosMistral5ABI` estritamente `std::is_trivially_copyable`, sem `std::vector`, `std::string` nem
 *   alocadores de CRT, permitindo travessia segura da fronteira DLL no Windows (CRTs estáticas separadas) e `.so` no Linux;
 * - converter `PesosMistral5GPU` (dono RAII no residente) para `TabelaPesosMistral5ABI` (`exportar_abi_mistral5`) e
 *   reconstruir uma visão somente-leitura sem posse (`importar_abi_mistral5`) dentro da DLL do motor, conferindo
 *   `magic`, `versao`, `tamanho_bytes` e `validar_completude()` em modo fail-loud.
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Incluído por `residente_pesos.hip` e `mk395_host.cpp` exclusivamente sob `-DMK395_MODELO_MISTRAL5_NANO`.
 *   O residente entrega `&tabela_abi` dentro de `InterfaceMotor.bancos[0]` (`{endereco, sizeof(TabelaPesosMistral5ABI)}`)
 *   sem alterar o layout binário de `InterfaceMotor` nem `BancoResidente`.
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "carregador_pesos_mistral5.h"

namespace megakernel::host_win::mistral5 {

/** Assinatura mágica ("M5NAPKIN") para conferência da ABI entre residente e DLL. */
inline constexpr uint64_t MAGICA_ABI_MISTRAL5 = 0x4D354E41504B494EULL;
/** Versão vigente da estrutura `TabelaPesosMistral5ABI`. */
inline constexpr uint32_t VERSAO_ABI_MISTRAL5 = 4u;

/**
 * Estrutura C-POD com todos os ponteiros device dos pesos residentes do Mistral 5 Nano.
 *
 * @llmdoc Nenhum campo possui destrutor nem depende de CRT: a DLL lê apenas os ponteiros GPU e nunca chama `hipFree`.
 */
struct TabelaPesosMistral5ABI {
    uint64_t magica = MAGICA_ABI_MISTRAL5;
    uint32_t versao = VERSAO_ABI_MISTRAL5;
    uint32_t tamanho_bytes = 0u;
    uint32_t modo = 0u;
    uint32_t delta_e8m0 = 1u;
    uint64_t bytes_alocados_total = 0ull;
    uint64_t bytes_economizados_delta = 0ull;

    uint16_t* tok_embeddings = nullptr;
    uint16_t* output_lm_head = nullptr;
    MatrizDensaGPU output_lm_head_int8{};
    uint16_t* norm_final = nullptr;
    uint16_t* wide_readout_logit = nullptr;

    PesosCamadaGDPGPU gdp[dimensoes_mistral5::CAMADAS_GDP]{};
    PesosCamadaDSAGPU dsa[dimensoes_mistral5::CAMADAS_DSA]{};
    PesosCamadaDensaFFNGPU densa[dimensoes_mistral5::CAMADAS_DENSA]{};
    PesosBlocoMoEGPU moe[dimensoes_mistral5::CAMADAS_MOE]{};
    PesosMTPMistral5GPU mtp{};
};

static_assert(std::is_trivially_copyable_v<TabelaPesosMistral5ABI>,
              "TabelaPesosMistral5ABI must be trivially copyable to cross the DLL/CRT boundary");

/**
 * Exporta os ponteiros device de um `PesosMistral5GPU` já validado para `TabelaPesosMistral5ABI`.
 *
 * @param pesos contêiner RAII dono dos pesos no processo residente
 * @return TabelaPesosMistral5ABI tabela POD pronta para entrega via `InterfaceMotor`
 * @throws std::runtime_error se `pesos` não passar em `validar_completude()`
 */
inline TabelaPesosMistral5ABI exportar_abi_mistral5(const PesosMistral5GPU& pesos) {
    pesos.validar_completude();
    TabelaPesosMistral5ABI abi{};
    abi.magica = MAGICA_ABI_MISTRAL5;
    abi.versao = VERSAO_ABI_MISTRAL5;
    abi.tamanho_bytes = uint32_t(sizeof(TabelaPesosMistral5ABI));
    abi.modo = uint32_t(pesos.modo);
    abi.delta_e8m0 = pesos.delta_e8m0 ? 1u : 0u;
    abi.bytes_alocados_total = pesos.bytes_alocados_total;
    abi.bytes_economizados_delta = pesos.bytes_economizados_delta;
    abi.tok_embeddings = pesos.tok_embeddings;
    abi.output_lm_head = pesos.output_lm_head;
    abi.output_lm_head_int8 = pesos.output_lm_head_int8;
    abi.norm_final = pesos.norm_final;
    abi.wide_readout_logit = pesos.wide_readout_logit;
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_GDP; ++i) abi.gdp[i] = pesos.gdp[i];
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_DSA; ++i) abi.dsa[i] = pesos.dsa[i];
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_DENSA; ++i) abi.densa[i] = pesos.densa[i];
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_MOE; ++i) abi.moe[i] = pesos.moe[i];
    abi.mtp = pesos.mtp;
    return abi;
}

/**
 * Importa `TabelaPesosMistral5ABI` em um `PesosMistral5GPU` somente-leitura (sem posse das alocações HIP).
 *
 * @param abi tabela entregue pelo residente em `InterfaceMotor.bancos[0]`
 * @return PesosMistral5GPU visão validada com `alocacoes_` vazio (o destrutor não libera a VRAM do residente)
 * @throws std::runtime_error se `magica`, `versao`, `tamanho_bytes` ou `validar_completude()` falharem
 */
inline PesosMistral5GPU importar_abi_mistral5(const TabelaPesosMistral5ABI& abi) {
    if (abi.magica != MAGICA_ABI_MISTRAL5) {
        throw std::runtime_error("TabelaPesosMistral5ABI: invalid magic signature");
    }
    if (abi.versao != VERSAO_ABI_MISTRAL5 || abi.tamanho_bytes != uint32_t(sizeof(TabelaPesosMistral5ABI))) {
        throw std::runtime_error("TabelaPesosMistral5ABI: version or size mismatch between resident and engine");
    }
    if (abi.modo != uint32_t(ModoCargaMistral5::NormalINT8) &&
        abi.modo != uint32_t(ModoCargaMistral5::FastMXFP4)) {
        throw std::runtime_error("TabelaPesosMistral5ABI: invalid load mode (" +
                                 std::to_string(abi.modo) + ")");
    }
    if (abi.delta_e8m0 != 1u) {
        throw std::runtime_error("TabelaPesosMistral5ABI: Mistral 5 Nano requires delta_e8m0=1 (got " +
                                 std::to_string(abi.delta_e8m0) + ")");
    }
    PesosMistral5GPU pesos;
    pesos.modo = (abi.modo == uint32_t(ModoCargaMistral5::FastMXFP4))
        ? ModoCargaMistral5::FastMXFP4
        : ModoCargaMistral5::NormalINT8;
    pesos.delta_e8m0 = (abi.delta_e8m0 == 1u);
    pesos.bytes_alocados_total = abi.bytes_alocados_total;
    pesos.bytes_economizados_delta = abi.bytes_economizados_delta;
    pesos.tok_embeddings = abi.tok_embeddings;
    pesos.output_lm_head = abi.output_lm_head;
    pesos.output_lm_head_int8 = abi.output_lm_head_int8;
    pesos.norm_final = abi.norm_final;
    pesos.wide_readout_logit = abi.wide_readout_logit;
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_GDP; ++i) pesos.gdp[i] = abi.gdp[i];
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_DSA; ++i) pesos.dsa[i] = abi.dsa[i];
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_DENSA; ++i) pesos.densa[i] = abi.densa[i];
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_MOE; ++i) pesos.moe[i] = abi.moe[i];
    pesos.mtp = abi.mtp;
    pesos.validar_completude();
    return pesos;
}

}  // namespace megakernel::host_win::mistral5
