/**
 * Stub fail-loud do dono/coordenador NPU E3 para compilações sem XRT (Fase 1 Linux GPU pura).
 *
 * Responsabilidades:
 * - fornecer os tipos `ResultadoHOSTPrefillE3`, `DonoHOSTPrefillE3` e `CoordenadorPrefillE3` exigidos por
 *   `mk395_host.cpp`, `fronteira_prefill_E3.h` e `sessao_NPU_lote.h` sem incluir `<xrt/...>` nem `<windows.h>`;
 * - garantir falha explícita caso alguma rota tente usar `CoordenadorPrefillE3` em binário compilado sem XRT.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído apenas quando `!defined(_WIN32) && !defined(MK395_COM_NPU_E3)`. Na rota `GPU_declarada`
 *   (`prefill_NPU` vazio), `criar_plug_prefill_E3` devolve `nullptr` e nenhum método de `CoordenadorPrefillE3`
 *   chega a ser invocado.
 */
#pragma once
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include "../native/gfx1151/npu_e3_prefill/plug_prefill_e3.h"

namespace megakernel::prefill_grande::npu {

/** Resultado mínimo compatível com `fronteira_prefill_E3.h` (sempre sem impedimento sem NPU). */
struct ResultadoHOSTPrefillE3 {
    bool impedimento = false;
    bool houve_impedimento = false;
    bool diagnostico_incompleto = false;
    size_t capacidades_retidas = 0;
    size_t fatais = 0;
    std::exception_ptr falha;
};

/** Stub do coordenador NPU E3 (nunca instanciado em builds sem XRT; métodos falham alto). */
class CoordenadorPrefillE3 final : public PlugPrefillE3 {
public:
    /** @return bool @llmdoc Sem sessão NPU neste build. */
    bool possui_sessao() const noexcept { return false; }
    /** @return uint64_t @throws std::logic_error sempre @llmdoc Fail-loud sem XRT. */
    uint64_t requisicao_atual() const { throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU"); }
    /** @param r ordinal @param t total @param b base @throws std::logic_error sempre @llmdoc Fail-loud. */
    void abrir_requisicao_sessao(uint64_t r, uint32_t t, uint32_t b) {
        (void)r; (void)t; (void)b;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param r ordinal @throws std::logic_error sempre @llmdoc Fail-loud. */
    void cancelar_requisicao_sessao(uint64_t r) {
        (void)r;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param r ordinal @throws std::logic_error sempre @llmdoc Fail-loud. */
    void concluir_requisicao_sessao(uint64_t r) {
        (void)r;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param r ordinal @throws std::logic_error sempre @llmdoc Fail-loud. */
    void concluir_requisicao_lote(uint64_t r) {
        (void)r;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @throws std::logic_error sempre @llmdoc Fail-loud. */
    void conferir_lote_consumido() const {
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @throws std::logic_error sempre @llmdoc Fail-loud. */
    void conferir_sessao_consumida() const {
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @throws std::logic_error sempre @llmdoc Fail-loud. */
    void conferir_prefixo_consumido() const {
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param r ordinal @param t tokens @param p posicao @throws std::logic_error sempre @llmdoc Fail-loud. */
    void validar_identidade_bloco(uint64_t r, uint32_t t, uint32_t p) {
        (void)r; (void)t; (void)p;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param operador operador do prefill @param camada índice 0..47 @return bool @llmdoc Nunca cede sem XRT. */
    bool usa_NPU(OperadorPrefillE3 operador, uint32_t camada) const noexcept override {
        (void)operador; (void)camada;
        return false;
    }
    /** @param linhas M @param posicao pos @throws std::logic_error sempre @llmdoc Fail-loud. */
    void validar_forma(uint32_t linhas, int64_t posicao) const override {
        (void)linhas; (void)posicao;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param requisicao req @param linhas M @param posicao pos @throws std::logic_error sempre @llmdoc Fail-loud. */
    void iniciar_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) override {
        (void)requisicao; (void)linhas; (void)posicao;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param subblocosCheios subblocos @param posicao pos @throws std::logic_error sempre @llmdoc Fail-loud. */
    void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const override {
        (void)subblocosCheios; (void)posicao;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @param requisicao req @param subblocosCheios subblocos @param posicao pos @throws std::logic_error sempre @llmdoc Fail-loud. */
    void iniciar_chamada_M8B(uint64_t requisicao, uint32_t subblocosCheios, int64_t posicao) override {
        (void)requisicao; (void)subblocosCheios; (void)posicao;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @return size_t sempre 0 sem XRT @llmdoc Sem capacidades retidas. */
    size_t capacidades_retidas() const noexcept override { return 0; }
    /** @throws std::logic_error sempre @llmdoc Fail-loud sem XRT. */
    void executar_MoE(uint32_t camada, const moe_grande::Entrada& entrada,
        const moe_grande::Agrupamento& agrupamento, const moe_grande::Bancos& bancos,
        const moe_grande::Saidas& saidas, hipStream_t fluxo, uint32_t blocos) override {
        (void)camada; (void)entrada; (void)agrupamento; (void)bancos; (void)saidas; (void)fluxo; (void)blocos;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
    /** @throws std::logic_error sempre @llmdoc Fail-loud sem XRT. */
    void executar_densa(OperadorPrefillE3 operador, uint32_t camada,
        const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao = nullptr) override {
        (void)operador; (void)camada; (void)dados; (void)fluxo; (void)aposSubmissao;
        throw std::logic_error("prefill_NPU unavailable: built without XRT/NPU");
    }
};

/** Stub do dono HOST NPU E3 (sempre ocioso em compilações sem XRT). */
class DonoHOSTPrefillE3 final {
public:
    DonoHOSTPrefillE3() = default;
    DonoHOSTPrefillE3(const DonoHOSTPrefillE3&) = delete;
    DonoHOSTPrefillE3& operator=(const DonoHOSTPrefillE3&) = delete;
    /** @param c contexto @return void @llmdoc No-op sem NPU. */
    void reter_prefill_pendente(const std::shared_ptr<void>& c) noexcept { (void)c; }
    /** @return void @llmdoc No-op sem NPU. */
    void coletar_sonda_GPU_normal() {}
    /** @return ResultadoHOSTPrefillE3 sempre sem impedimento @llmdoc No-op sem NPU. */
    ResultadoHOSTPrefillE3 encerrar_e_aguardar() noexcept { return {}; }
    /**
     * @param prazo duração (ignorada)
     * @return std::optional<ResultadoHOSTPrefillE3> sempre fechado imediatamente
     * @llmdoc Compatível com `encerrar_E3_com_prazo` de `fronteira_prefill_E3.h`.
     */
    template<class Rep, class Period>
    std::optional<ResultadoHOSTPrefillE3> encerrar_e_aguardar_com_prazo(std::chrono::duration<Rep, Period> prazo) noexcept {
        (void)prazo;
        return ResultadoHOSTPrefillE3{};
    }
    /** @return ResultadoHOSTPrefillE3 estado vazio @llmdoc Compatível com `fronteira_prefill_E3.h`. */
    ResultadoHOSTPrefillE3 consultar_estado() const noexcept { return {}; }
};

}  // namespace megakernel::prefill_grande::npu
