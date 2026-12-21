/**
 * Executor HIP + `hipGraph_t` nativo do proponente paralelo **DFlash2** no Strix Halo (`gfx1151`),
 * com corpo MXFP4 Split-K4, cabeça híbrida MXFP4 65.536 linhas + cauda privada INT8 Top-16 (ou fallback INT8),
 * captura contínua dos 5 taps HC, cache KV circular SWA-2048 com rewind e histerese adaptativa `DFlash2 ↔ MTP3`.
 *
 * Responsabilidades:
 * - gerenciar os pesos residentes via `BancoPesosDFlash2GPU`, o cache KV circular SWA-2048 (`ANEL_SWA_DF2 = 2112`
 *   nas 5 camadas) e os buffers de trabalho fixos para 100% de captura em `hipGraph_t`;
 * - expor `buffer_taps_brutos()` (`BF16 [8, 5*H]`) para que tanto `verify(T=4)` (MTP3) quanto `verify(T=8)`
 *   (DFlash2) gravem continuamente os 5 taps HC direto na GPU sem cópia pela CPU;
 * - capturar e executar dois grafos HIP fundidos sem alocação nem sync no caminho quente:
 *   1. `grafo_ctx_exec_` (`4` kernels): `fc_mxfp4(5H→H) + hidden_norm + kv_ctx_5camadas + scatter_5camadas`;
 *   2. `grafo_propor_exec_` (`48` kernels): `preparar_entrada_rmsnorm + 5 camadas MXFP4 (conv_proj_pre, qkv,
 *      qkv_rope_attn_swa, o, conv_pos, mlp_conv_proj_pre, gate_up, down, conv_pos) + (cabeca_fase1 || seletor_h_proj)
 *      + (topk16_fase2 + seletor_caminhada)` gerando os 7 IDs propostos em 1 `hipGraphLaunch`;
 * - orquestrar a histerese `ControladorHistereseDFlash2` (ativação na sonda de abertura após `1` passo MTP3 `3/3` com
 *   corte em `1` passo `<= 2`, reentradas seguintes em `streak >= 2`, `AL_MIN = 4,30`, `janela_min = 4`, saída em `2`
 *   passos seguidos `<= 2`, backoff exponencial `16 → 32 → 64 → 96`) e rewind O(1) do anel SWA-2048 em mudanças de
 *   turno/rejeições.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por `mk395_host.cpp` (unidade HIP da DLL). Quando `dflash2_pesos` está vazio, este executor
 *   não é instanciado (0 bytes de VRAM e 0 overhead na produção vigente).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include "modo_serve.h"
#include "carregador_dflash2.h"
#include "../native/gfx1151/dflash2/contratos_dflash2.h"
#include "../native/gfx1151/dflash2/kernels_dflash2.h"

namespace megakernel::host_win {

/**
 * Converte erro HIP em exceção explícita com contexto do DFlash2.
 *
 * @param err código HIP
 * @param etapa descrição da operação
 * @return void
 * @throws std::runtime_error quando `err != hipSuccess`
 */
inline void exigir_hip_dflash2(hipError_t err, const char* etapa) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("DFlash2 (") + etapa + "): " + hipGetErrorString(err));
    }
}

/** Vínculos residentes opcionais da cabeça MXFP4 + cauda privada INT8 do prompt para o `ExecutorDFlash2HIP`. */
struct VinculosCabecaMXFP4DFlash2 {
    const uint8_t* peso_mx = nullptr;
    const uint8_t* escala_e8m0 = nullptr;
    const int32_t* mapa_mx = nullptr;
    int32_t linhas_mx = 0;
    const int8_t* cauda_peso = nullptr;
    const float* cauda_escala = nullptr;
    const int32_t* cauda_mapa = nullptr;
    int32_t cauda_linhas = 0;
};

/**
 * Executor HIP completo do proponente DFlash2 com grafos capturados e histerese `DFlash2 ↔ MTP3`.
 *
 * @llmdoc Todos os buffers de estado e scratch têm endereços fixos na subida; cada passo envia apenas
 *   `sizeof(ControlePassoDFlash2Dev)` = 32 bytes H2D e lê `7 * sizeof(int32_t)` = 28 bytes D2H.
 */
class ExecutorDFlash2HIP final : public ExecutorDFlash2Serve {
public:
    /**
     * Carrega o checkpoint DFlash2 em MXFP4, aloca anel SWA-2048 e buffers fixos, e captura os dois grafos HIP.
     *
     * @param dir_checkpoint pasta com `config.json` e `model.safetensors`
     * @param embed_peso `embed_tokens` INT8 residente do alvo
     * @param embed_escala `embed_tokens` F32 residente do alvo
     * @param cabeca_peso pesos INT8 da cabeça podada (ou cheia) residente
     * @param cabeca_escala escalas F32 da cabeça
     * @param cabeca_mapa mapa de IDs I32 da cabeça podada (`nullptr` se cheia)
     * @param cabeca_linhas número de linhas ativas da cabeça
     * @param cfg_hist parâmetros da histerese `DFlash2 ↔ MTP3`
     * @param cab_mx vínculos opcionais da base comum MXFP4 (65.536 linhas) + cauda privada INT8 do prompt
     * @throws std::runtime_error falha de checkpoint, alocação ou captura de grafo HIP
     */
    ExecutorDFlash2HIP(const std::filesystem::path& dir_checkpoint,
                       const int8_t* embed_peso,
                       const float* embed_escala,
                       const int8_t* cabeca_peso,
                       const float* cabeca_escala,
                       const int32_t* cabeca_mapa,
                       int32_t cabeca_linhas,
                       dflash2::ConfigHistereseDFlash2 cfg_hist = {},
                       VinculosCabecaMXFP4DFlash2 cab_mx = {})
        : histerese_(cfg_hist) {
        using namespace dflash2;
        banco_pesos_.carregar(dir_checkpoint, embed_peso, embed_escala, cabeca_peso, cabeca_escala, cabeca_mapa,
                              cabeca_linhas);
        banco_pesos_.configurar_cabeca_mxfp4(cab_mx.peso_mx, cab_mx.escala_e8m0, cab_mx.mapa_mx, cab_mx.linhas_mx,
                                             cab_mx.cauda_peso, cab_mx.cauda_escala, cab_mx.cauda_mapa,
                                             cab_mx.cauda_linhas);

        auto alloc = [](void** p, size_t bytes, const char* nome) {
            exigir_hip_dflash2(hipMalloc(p, bytes), nome);
        };

        try {
            // Buffer de captura contínua dos 5 taps HC [8, 5*H] BF16 (200 KiB Flash / 160 KiB Qwen4).
            alloc(reinterpret_cast<void**>(&taps_brutos_dev_), size_t(BLOCO_T_DF2) * size_t(DIM_CONTEXTO_DF2) * 2u,
                  "taps");
            alloc(reinterpret_cast<void**>(&ctx_fc_dev_), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "ctx_fc");
            alloc(reinterpret_cast<void**>(&ctx_norm_dev_), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "ctx_norm");
            alloc(reinterpret_cast<void**>(&kv_ctx_proj_dev_),
                  size_t(CAMADAS_DF2) * size_t(BLOCO_T_DF2) * size_t(DIM_KV_CTX_DF2) * 2u, "kv_ctx");

            // Buffers de semente da cauda do prefill (<= 2048 tokens): 68 MiB Flash-Next / 50 MiB Qwen4.
            alloc(reinterpret_cast<void**>(&taps_prefill_dev_),
                  size_t(JANELA_SWA_DF2) * size_t(DIM_CONTEXTO_DF2) * 2u, "taps_prefill");
            alloc(reinterpret_cast<void**>(&ctx_fc_prefill_dev_),
                  size_t(JANELA_SWA_DF2) * size_t(OCULTO_DF2) * 2u, "ctx_fc_prefill");
            alloc(reinterpret_cast<void**>(&kv_ctx_prefill_dev_),
                  size_t(JANELA_SWA_DF2) * size_t(DIM_KV_CTX_DF2) * 2u, "kv_ctx_prefill");

            // Cache KV circular SWA-2048 nas 5 camadas: [CAMADAS, ANEL_SWA_DF2, CABECAS_KV, 128] BF16.
            const size_t bytes_kv_cam = size_t(ANEL_SWA_DF2) * size_t(CABECAS_KV_DF2) * size_t(HEAD_DIM_DF2) * 2u;
            for (int c = 0; c < CAMADAS_DF2; ++c) {
                alloc(reinterpret_cast<void**>(&k_cache_dev_[c]), bytes_kv_cam, "k_cache");
                alloc(reinterpret_cast<void**>(&v_cache_dev_[c]), bytes_kv_cam, "v_cache");
            }

            // Buffers de trabalho das 5 camadas do bloco T = 8.
            alloc(reinterpret_cast<void**>(&residual_dev_), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "residual");
            alloc(reinterpret_cast<void**>(&normado_dev_), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "normado");
            alloc(reinterpret_cast<void**>(&conv_din_dev_), size_t(BLOCO_T_DF2) * size_t(CONV_PROJ_N_DF2) * 2u,
                  "conv_din");
            alloc(reinterpret_cast<void**>(&conv_pre_dev_), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "conv_pre");
            alloc(reinterpret_cast<void**>(&qkv_dev_), size_t(BLOCO_T_DF2) * size_t(DIM_QKV_DF2) * 2u, "qkv");
            alloc(reinterpret_cast<void**>(&attn_out_dev_), size_t(BLOCO_T_DF2) * size_t(DIM_Q_DF2) * 2u, "attn_out");
            alloc(reinterpret_cast<void**>(&sub_out_dev_), size_t(BLOCO_T_DF2) * size_t(OCULTO_DF2) * 2u, "sub_out");
            alloc(reinterpret_cast<void**>(&mlp_h_dev_), size_t(BLOCO_T_DF2) * size_t(INTERMEDIARIA_DF2) * 2u, "mlp_h");

            // Cabeça podada Top-16 (base MXFP4 80 blocos + cauda privada INT8 6 blocos) + CandidateSelector.
            alloc(reinterpret_cast<void**>(&seletor_h_dev_), size_t(BLOCO_T_DF2) * size_t(SELETOR_RANK_DF2) * 2u,
                  "sel_h");
            alloc(reinterpret_cast<void**>(&parc_ids_dev_),
                  size_t(DF2_CABECA_BLOCOS_MAX) * size_t(GAMMA_DF2) * size_t(SELETOR_TOPK_DF2) * sizeof(int32_t),
                  "parc_ids");
            alloc(reinterpret_cast<void**>(&parc_vals_dev_),
                  size_t(DF2_CABECA_BLOCOS_MAX) * size_t(GAMMA_DF2) * size_t(SELETOR_TOPK_DF2) * sizeof(float),
                  "parc_vals");
            alloc(reinterpret_cast<void**>(&propostas_dev_), size_t(GAMMA_DF2) * sizeof(int32_t), "propostas_dev");
            alloc(reinterpret_cast<void**>(&ctrl_ctx_dev_), sizeof(ControlePassoDFlash2Dev), "ctrl_ctx_dev");
            alloc(reinterpret_cast<void**>(&ctrl_propor_dev_), sizeof(ControlePassoDFlash2Dev), "ctrl_propor_dev");

            exigir_hip_dflash2(hipHostMalloc(reinterpret_cast<void**>(&ctrl_ctx_host_), sizeof(ControlePassoDFlash2Dev)),
                               "ctrl_ctx_host");
            exigir_hip_dflash2(
                hipHostMalloc(reinterpret_cast<void**>(&ctrl_propor_host_), sizeof(ControlePassoDFlash2Dev)),
                "ctrl_propor_host");
            exigir_hip_dflash2(
                hipHostMalloc(reinterpret_cast<void**>(&propostas_host_), size_t(GAMMA_DF2) * sizeof(int32_t)),
                "propostas_host");
            exigir_hip_dflash2(hipEventCreate(&ev_ini_), "ev_ini");
            exigir_hip_dflash2(hipEventCreate(&ev_fim_), "ev_fim");

            std::memset(ctrl_ctx_host_, 0, sizeof(ControlePassoDFlash2Dev));
            std::memset(ctrl_propor_host_, 0, sizeof(ControlePassoDFlash2Dev));
            cauda_linhas_ativas_ = banco_pesos_.pesos().cauda_linhas;
            ctrl_propor_host_->cabeca_linhas = cabeca_linhas;
            ctrl_propor_host_->cauda_linhas = cauda_linhas_ativas_;
            exigir_hip_dflash2(hipMemcpy(ctrl_ctx_dev_, ctrl_ctx_host_, sizeof(ControlePassoDFlash2Dev),
                                         hipMemcpyHostToDevice),
                               "ctrl_ctx_init");
            exigir_hip_dflash2(hipMemcpy(ctrl_propor_dev_, ctrl_propor_host_, sizeof(ControlePassoDFlash2Dev),
                                         hipMemcpyHostToDevice),
                               "ctrl_propor_init");

            capturar_grafos();
        } catch (...) {
            liberar_recursos();
            throw;
        }
    }

    ExecutorDFlash2HIP(const ExecutorDFlash2HIP&) = delete;
    ExecutorDFlash2HIP& operator=(const ExecutorDFlash2HIP&) = delete;

    /** Libera grafos, eventos, memória fixada e VRAM dedicada do proponente. */
    ~ExecutorDFlash2HIP() override { liberar_recursos(); }

    /** Ponteiro device `[8, 5*H]` BF16 onde verify T=4 (MTP3) e verify T=8 (DFlash2) gravam os 5 taps HC. */
    uint16_t* buffer_taps_brutos() const noexcept { return taps_brutos_dev_; }

    /** Ponteiro device `[2048, 5*H]` BF16 onde o prefill grande grava a cauda `<= 2048` dos 5 taps HC. */
    uint16_t* buffer_taps_prefill() const noexcept { return taps_prefill_dev_; }

    /** Acesso ao controlador de histerese `DFlash2 ↔ MTP3` e cursor SWA-2048. */
    dflash2::ControladorHistereseDFlash2& histerese() noexcept { return histerese_; }
    const dflash2::ControladorHistereseDFlash2& histerese() const noexcept { return histerese_; }

    /** Reinicia estado lógico e zera o anel SWA-2048 para uma abertura a partir da posição 0. */
    void resetar_requisicao() override {
        histerese_.resetar_requisicao();
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
    }

    /**
     * Encerra a requisição corrente descarregando eventuais taps MTP3 pendentes e voltando a `MTP3_AGUARDANDO`
     * sem descartar o prefixo SWA-2048 válido (para `retomar_prefixo(G)` reaproveitar em O(1)).
     */
    void encerrar_requisicao() override {
        if (pendentes_mtp3_ > 0) descarregar_taps_pendentes();
        histerese_.encerrar_requisicao();
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
    }

    /**
     * Aplica rewind O(1) no cursor lógico do anel SWA-2048 e ajusta o buffer lazy de taps pendentes.
     *
     * @param nova_pos nova posição absoluta válida
     * @return bool true se o histórico anterior segue intacto no anel SWA-2048
     */
    bool recuar_swa(int32_t nova_pos) override {
        if (pendentes_mtp3_ > 0) {
            if (nova_pos >= pos_pendente_ini_ && nova_pos <= pos_pendente_ini_ + pendentes_mtp3_) {
                pendentes_mtp3_ = nova_pos - pos_pendente_ini_;
                return true;
            }
            pendentes_mtp3_ = 0;
            pos_pendente_ini_ = 0;
        }
        return histerese_.recuar_swa(nova_pos);
    }

    /** @copydoc ExecutorDFlash2Serve::usar_dflash2 */
    bool usar_dflash2() const override { return histerese_.usar_dflash2(); }

    /** @copydoc ExecutorDFlash2Serve::pode_ativar_por_streak */
    bool pode_ativar_por_streak() const override { return histerese_.pode_ativar_por_streak(); }

    /** @copydoc ExecutorDFlash2Serve::pode_ativar_passo */
    bool pode_ativar_passo(int32_t streak_alta) const override { return histerese_.pode_ativar_passo(streak_alta); }

    /** @copydoc ExecutorDFlash2Serve::ativar_por_streak */
    void ativar_por_streak() override {
        if (!histerese_.pode_ativar_por_streak()) return;
        descarregar_taps_pendentes();
        histerese_.ativar_por_streak();
    }

    /** @copydoc ExecutorDFlash2Serve::tem_contexto */
    bool tem_contexto() const override {
        return histerese_.pos_ctx_valido() > 0 || pendentes_mtp3_ > 0;
    }

    /** @copydoc ExecutorDFlash2Serve::contexto_alinhado */
    bool contexto_alinhado(int32_t pos_esperada) const override {
        if (pos_esperada <= 0) return false;
        if (pendentes_mtp3_ > 0) {
            if (histerese_.pos_ctx_valido() > 0 && pos_pendente_ini_ > histerese_.pos_ctx_valido()) return false;
            return (pos_pendente_ini_ + pendentes_mtp3_) == pos_esperada;
        }
        return histerese_.pos_ctx_valido() == pos_esperada && histerese_.pos_ctx_valido() > histerese_.pos_ctx_base();
    }

    /** @copydoc ExecutorDFlash2Serve::sair_ativo_sem_penalidade */
    void sair_ativo_sem_penalidade() override { histerese_.sair_ativo_sem_penalidade(); }

    /** @copydoc ExecutorDFlash2Serve::notificar_lacuna_contexto */
    void notificar_lacuna_contexto(int32_t nova_pos) override {
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
        histerese_.notificar_lacuna_contexto(nova_pos);
    }

    /**
     * Descarrega em um único lote GEMM MXFP4 os taps brutos acumulados durante `MTP3_AGUARDANDO`.
     *
     * @return void
     * @throws std::runtime_error erro HIP
     * @llmdoc Elimina leituras de 29,5 MB de pesos por passo MTP3: durante prosa/espera só acumula ~100 KB D2D e
     *   projeta tudo de uma vez somente quando o DFlash2 realmente ativa.
     */
    void descarregar_taps_pendentes() override {
        if (pendentes_mtp3_ <= 0) return;
        const int32_t pos = pos_pendente_ini_;
        const int32_t n = pendentes_mtp3_;
        pos_pendente_ini_ = 0;
        pendentes_mtp3_ = 0;
        injetar_contexto_prefill(pos, n);
    }

    /** @copydoc ExecutorDFlash2Serve::pos_ctx_valido */
    int32_t pos_ctx_valido() const override { return histerese_.pos_ctx_valido(); }

    /**
     * Registra os `n_acc` tokens comprometidos após verify: injeta via HIP Graph quando `DFLASH2_ATIVO` ou
     * acumula de forma preguiçosa (cópia D2D ~100 KB, zero leitura de pesos) durante `MTP3_AGUARDANDO`.
     *
     * @param pos_ctx posição absoluta do primeiro token comprometido
     * @param n_acc quantidade de tokens comprometidos (`1..8`)
     * @return void
     */
    void injetar_contexto_pos_verify(int32_t pos_ctx, int32_t n_acc) override {
        using namespace dflash2;
        if (n_acc <= 0) return;
        const int32_t n_ef = std::min(n_acc, int32_t(BLOCO_T_DF2));
        if (histerese_.usar_dflash2()) {
            if (pendentes_mtp3_ > 0) descarregar_taps_pendentes();
            enfileirar_injecao_contexto(pos_ctx, n_ef, nullptr);
            return;
        }
        // Modo MTP3_AGUARDANDO: acumula taps brutos em taps_prefill_dev_ (~100 KB D2D, 0 MB de pesos lidos).
        if (pendentes_mtp3_ > 0 &&
            (pos_ctx != pos_pendente_ini_ + pendentes_mtp3_ || pendentes_mtp3_ + n_ef > JANELA_SWA_DF2)) {
            descarregar_taps_pendentes();
        }
        if (pendentes_mtp3_ == 0) pos_pendente_ini_ = pos_ctx;
        uint16_t* dst = taps_prefill_dev_ + size_t(pendentes_mtp3_) * size_t(DIM_CONTEXTO_DF2);
        const size_t bytes = size_t(n_ef) * size_t(DIM_CONTEXTO_DF2) * sizeof(uint16_t);
        exigir_hip_dflash2(hipMemcpyAsync(dst, taps_brutos_dev_, bytes, hipMemcpyDeviceToDevice, nullptr),
                           "acumular_taps_mtp3 D2D");
        pendentes_mtp3_ += n_ef;
    }

    /**
     * Semeia o anel SWA-2048 com até `JANELA_SWA_DF2` (2048) tokens da cauda do prefill já capturados em
     * `taps_prefill_dev_` usando GEMMs MXFP4 WMMA `16×16×16` cheios em fila assíncrona.
     *
     * @param pos_inicio posição absoluta do primeiro token presente em `taps_prefill_dev_`
     * @param n_tokens número de tokens da cauda (`1..2048`)
     * @return void
     * @throws std::runtime_error erro HIP no lançamento
     * @llmdoc Enfileirado no stream padrão sem `hipStreamSynchronize` (0 ms de bloqueio no TTFT); a ordem FIFO garante
     *   conclusão antes do próximo bloco de prefill ou do 1º passo de decode.
     */
    void injetar_contexto_prefill(int32_t pos_inicio, int32_t n_tokens) override {
        using namespace dflash2;
        if (n_tokens <= 0) return;
        const int32_t n_ef = std::min(n_tokens, int32_t(JANELA_SWA_DF2));
        const uint32_t blocos_m = uint32_t((n_ef + 15) / 16);
        const auto& p = banco_pesos_.pesos();
        auto blocos_n = [](int N, int ondas) -> uint32_t {
            return uint32_t((N + 16 * ondas - 1) / (16 * ondas));
        };

        hipLaunchKernelGGL((dflash2_gemm_mxfp4_prefill_w32<DIM_CONTEXTO_DF2, 8>),
                           dim3(blocos_n(OCULTO_DF2, 8), blocos_m), dim3(256), 0, nullptr,
                           p.fc_mxfp4.dados_u4, p.fc_mxfp4.escalas_e8m0, taps_prefill_dev_, OCULTO_DF2, n_ef,
                           ctx_fc_prefill_dev_);
        hipLaunchKernelGGL(dflash2_rmsnorm_prefill_bf16_w32, dim3(uint32_t(n_ef)), dim3(256), 0, nullptr,
                           ctx_fc_prefill_dev_, p.hidden_norm, ctx_fc_prefill_dev_, n_ef);
        for (int c = 0; c < CAMADAS_DF2; ++c) {
            const auto& cam = p.camadas[c];
            hipLaunchKernelGGL((dflash2_gemm_mxfp4_prefill_w32<OCULTO_DF2, 4>),
                               dim3(blocos_n(DIM_KV_CTX_DF2, 4), blocos_m), dim3(128), 0, nullptr,
                               cam.kv_ctx_mxfp4.dados_u4, cam.kv_ctx_mxfp4.escalas_e8m0, ctx_fc_prefill_dev_,
                               DIM_KV_CTX_DF2, n_ef, kv_ctx_prefill_dev_);
            hipLaunchKernelGGL(dflash2_kv_ctx_prefill_norm_rope_scatter_w32,
                               dim3(uint32_t(n_ef), uint32_t(CABECAS_KV_DF2)), dim3(32), 0, nullptr,
                               kv_ctx_prefill_dev_, cam.k_norm, k_cache_dev_[c], v_cache_dev_[c], pos_inicio, n_ef);
        }
        exigir_hip_dflash2(hipGetLastError(), "injetar_contexto_prefill");
        histerese_.registrar_injecao_ctx(pos_inicio, n_ef);
    }

    /** @copydoc ExecutorDFlash2Serve::registrar_passo_dflash2 */
    void registrar_passo_dflash2(int32_t tokens_comprometidos) override {
        (void)histerese_.registrar_passo_dflash2(tokens_comprometidos);
    }

    /** @copydoc ExecutorDFlash2Serve::registrar_passo_mtp3 */
    void registrar_passo_mtp3() override { (void)histerese_.registrar_passo_mtp3(); }

    /** @copydoc ExecutorDFlash2Serve::propor_bloco_t8 */
    double propor_bloco_t8(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                           const std::function<void()>& durante_gpu = {}) override {
        return propor_bloco_t8_fluxo(ancora_id, pos_bloco, propostas_out, nullptr, durante_gpu);
    }

    /**
     * Injeta no anel KV SWA-2048 os `n_acc` (`1..8`) tokens comprometidos cujos 5 taps já foram gravados em
     * `buffer_taps_brutos()` durante o verify anterior (tanto em MTP3 quanto em DFlash2).
     *
     * @param pos_ctx posição absoluta do primeiro token comprometido no verify anterior
     * @param n_acc quantidade de tokens comprometidos (`1..8`)
     * @param fluxo stream HIP (nullptr = fluxo padrão)
     * @return void
     * @throws std::runtime_error erro HIP no H2D de controle ou no lançamento do grafo
     * @llmdoc Assíncrono na GPU quando `fluxo` é compartilhado com o verify/draft seguinte; atualiza o cursor SWA.
     */
    void enfileirar_injecao_contexto(int32_t pos_ctx, int32_t n_acc, hipStream_t fluxo = nullptr) {
        if (n_acc <= 0) return;
        const int32_t n_ef = std::min(n_acc, int32_t(dflash2::BLOCO_T_DF2));
        ctrl_ctx_host_->pos_ctx = pos_ctx;
        ctrl_ctx_host_->n_acc = n_ef;
        histerese_.registrar_injecao_ctx(pos_ctx, n_ef);
        ctrl_ctx_host_->pos_ctx_validos = histerese_.pos_ctx_valido();
        ctrl_ctx_host_->pos_ctx_base = histerese_.pos_ctx_base();
        exigir_hip_dflash2(hipMemcpyAsync(ctrl_ctx_dev_, ctrl_ctx_host_, sizeof(dflash2::ControlePassoDFlash2Dev),
                                          hipMemcpyHostToDevice, fluxo),
                           "injetar_ctx ctrl H2D");
        exigir_hip_dflash2(hipGraphLaunch(grafo_ctx_exec_, fluxo), "injetar_ctx graph launch");
    }

    /**
     * Executa 1 passo completo do proponente DFlash2 (`T=8`, corpo MXFP4 + cabeça podada INT8 Top-16 +
     * CandidateSelector) em 1 único `hipGraphLaunch` e devolve os 7 IDs propostos.
     *
     * @param ancora_id token âncora na posição `pos_bloco`
     * @param pos_bloco posição absoluta da âncora
     * @param propostas_out saída de 7 IDs propostos `int32_t[7]`
     * @param fluxo stream HIP (nullptr = fluxo padrão)
     * @return double duração medida na GPU em milissegundos via `hipEventElapsedTime`
     * @throws std::runtime_error erro HIP
     * @llmdoc Usa `ctrl_host_->pos_ctx_validos` já sincronizado pelo controlador SWA-2048 (respeitando rewind).
     */
    double propor_bloco_t8_fluxo(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                                 hipStream_t fluxo = nullptr, const std::function<void()>& durante_gpu = {}) {
        if (!propostas_out) throw std::runtime_error("DFlash2: null propostas_out buffer");
        if (pendentes_mtp3_ > 0) descarregar_taps_pendentes();
        if (histerese_.pos_ctx_valido() != pos_bloco || histerese_.pos_ctx_valido() <= histerese_.pos_ctx_base()) {
            throw std::runtime_error("DFlash2: propor_bloco_t8 called with the SWA ring misaligned with pos_bloco");
        }
        ctrl_propor_host_->ancora_id = ancora_id;
        ctrl_propor_host_->pos_bloco = pos_bloco;
        ctrl_propor_host_->pos_ctx_validos = histerese_.pos_ctx_valido();
        ctrl_propor_host_->pos_ctx_base = histerese_.pos_ctx_base();
        ctrl_propor_host_->cabeca_linhas = banco_pesos_.pesos().cabeca_linhas;
        ctrl_propor_host_->cauda_linhas = cauda_linhas_ativas_;

        exigir_hip_dflash2(hipMemcpyAsync(ctrl_propor_dev_, ctrl_propor_host_, sizeof(dflash2::ControlePassoDFlash2Dev),
                                          hipMemcpyHostToDevice, fluxo),
                           "propor ctrl H2D");
        exigir_hip_dflash2(hipEventRecord(ev_ini_, fluxo), "propor ev_ini");
        exigir_hip_dflash2(hipGraphLaunch(grafo_propor_exec_, fluxo), "propor graph launch");
        exigir_hip_dflash2(hipEventRecord(ev_fim_, fluxo), "propor ev_fim");
        exigir_hip_dflash2(hipMemcpyAsync(propostas_host_, propostas_dev_,
                                          size_t(dflash2::GAMMA_DF2) * sizeof(int32_t), hipMemcpyDeviceToHost, fluxo),
                           "propor saidas D2H");
        if (durante_gpu) {
            try {
                durante_gpu();
            } catch (...) {
                (void)hipStreamSynchronize(fluxo);
                throw;
            }
        }
        exigir_hip_dflash2(hipStreamSynchronize(fluxo), "propor sync");
        float ms = 0.0f;
        exigir_hip_dflash2(hipEventElapsedTime(&ms, ev_ini_, ev_fim_), "propor elapsed");
        std::memcpy(propostas_out, propostas_host_, size_t(dflash2::GAMMA_DF2) * sizeof(int32_t));
        return double(ms);
    }

    size_t bytes_pesos_gpu() const noexcept { return banco_pesos_.bytes_gpu(); }

private:
    /**
     * Libera de forma idempotente todos os grafos, eventos, buffers fixados e alocações HIP do executor.
     *
     * @return void
     * @llmdoc Chamado tanto pelo destrutor quanto pelo rollback de exceção no construtor.
     */
    void liberar_recursos() noexcept {
        auto destruir = [](hipGraph_t& g, hipGraphExec_t& ge) {
            if (ge) (void)hipGraphExecDestroy(ge);
            if (g) (void)hipGraphDestroy(g);
            ge = nullptr;
            g = nullptr;
        };
        destruir(grafo_ctx_, grafo_ctx_exec_);
        destruir(grafo_propor_, grafo_propor_exec_);
        if (ev_ini_) {
            (void)hipEventDestroy(ev_ini_);
            ev_ini_ = nullptr;
        }
        if (ev_fim_) {
            (void)hipEventDestroy(ev_fim_);
            ev_fim_ = nullptr;
        }
        if (ctrl_ctx_host_) {
            (void)hipHostFree(ctrl_ctx_host_);
            ctrl_ctx_host_ = nullptr;
        }
        if (ctrl_propor_host_) {
            (void)hipHostFree(ctrl_propor_host_);
            ctrl_propor_host_ = nullptr;
        }
        if (propostas_host_) {
            (void)hipHostFree(propostas_host_);
            propostas_host_ = nullptr;
        }
        for (int c = 0; c < dflash2::CAMADAS_DF2; ++c) {
            if (k_cache_dev_[c]) {
                (void)hipFree(k_cache_dev_[c]);
                k_cache_dev_[c] = nullptr;
            }
            if (v_cache_dev_[c]) {
                (void)hipFree(v_cache_dev_[c]);
                v_cache_dev_[c] = nullptr;
            }
        }
        auto free_dev = [](auto*& p) {
            if (p) {
                (void)hipFree(p);
                p = nullptr;
            }
        };
        free_dev(taps_brutos_dev_);
        free_dev(ctx_fc_dev_);
        free_dev(ctx_norm_dev_);
        free_dev(kv_ctx_proj_dev_);
        free_dev(taps_prefill_dev_);
        free_dev(ctx_fc_prefill_dev_);
        free_dev(kv_ctx_prefill_dev_);
        free_dev(residual_dev_);
        free_dev(normado_dev_);
        free_dev(conv_din_dev_);
        free_dev(conv_pre_dev_);
        free_dev(qkv_dev_);
        free_dev(attn_out_dev_);
        free_dev(sub_out_dev_);
        free_dev(mlp_h_dev_);
        free_dev(seletor_h_dev_);
        free_dev(parc_ids_dev_);
        free_dev(parc_vals_dev_);
        free_dev(propostas_dev_);
        free_dev(ctrl_ctx_dev_);
        free_dev(ctrl_propor_dev_);
    }

    /**
     * Captura ambos os grafos HIP (`grafo_ctx_exec_` e `grafo_propor_exec_`) num stream privado de captura.
     *
     * @return void
     * @throws std::runtime_error erro HIP durante captura ou instanciação
     */
    void capturar_grafos() {
        using namespace dflash2;
        const auto& p = banco_pesos_.pesos();

        hipStream_t cap = nullptr;
        exigir_hip_dflash2(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "create capture stream");
        bool em_captura = false;
        auto destruir_stream = [&]() {
            if (em_captura && cap) {
                hipGraph_t parcial = nullptr;
                (void)hipStreamEndCapture(cap, &parcial);
                if (parcial) (void)hipGraphDestroy(parcial);
                em_captura = false;
            }
            if (cap) (void)hipStreamDestroy(cap);
            cap = nullptr;
        };

        auto blocos_mxfp4 = [](int N, int ondas = 8) -> uint32_t {
            return uint32_t((N + 16 * ondas - 1) / (16 * ondas));
        };

        try {
            DescritorKvCtx5CamadasDF2 desc_ctx{};
            for (int c = 0; c < CAMADAS_DF2; ++c) {
                desc_ctx.w_u4[c] = p.camadas[c].kv_ctx_mxfp4.dados_u4;
                desc_ctx.esc_e8m0[c] = p.camadas[c].kv_ctx_mxfp4.escalas_e8m0;
                desc_ctx.k_norm[c] = p.camadas[c].k_norm;
                desc_ctx.k_cache[c] = k_cache_dev_[c];
                desc_ctx.v_cache[c] = v_cache_dev_[c];
            }

            // --- Grafo 1: Injeção de contexto dos 5 taps HC no anel SWA-2048 (4 lançamentos em lote nas 5 camadas) ---
            exigir_hip_dflash2(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "begin cap ctx");
            em_captura = true;
            hipLaunchKernelGGL((dflash2_gemm_mxfp4_splitk4_bf16_w32<DIM_CONTEXTO_DF2>),
                               dim3(uint32_t(OCULTO_DF2 / 16)), dim3(128), 0, cap,
                               p.fc_mxfp4.dados_u4, p.fc_mxfp4.escalas_e8m0, taps_brutos_dev_, OCULTO_DF2,
                               ctx_fc_dev_, &ctrl_ctx_dev_->n_acc);
            hipLaunchKernelGGL(dflash2_rmsnorm_bf16_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0, cap,
                               ctx_fc_dev_, p.hidden_norm, ctx_norm_dev_, &ctrl_ctx_dev_->n_acc);
            hipLaunchKernelGGL((dflash2_gemm_kv_ctx_5camadas_splitk4_bf16_w32<OCULTO_DF2>),
                               dim3(uint32_t(DIM_KV_CTX_DF2 / 16), uint32_t(CAMADAS_DF2)), dim3(128), 0, cap,
                               desc_ctx, ctx_norm_dev_, kv_ctx_proj_dev_, &ctrl_ctx_dev_->n_acc);
            hipLaunchKernelGGL(dflash2_kv_ctx_norm_rope_scatter_5camadas_w32,
                               dim3(uint32_t(BLOCO_T_DF2), uint32_t(CABECAS_KV_DF2), uint32_t(CAMADAS_DF2)), dim3(32),
                               0, cap, kv_ctx_proj_dev_, desc_ctx, ctrl_ctx_dev_);
            exigir_hip_dflash2(hipStreamEndCapture(cap, &grafo_ctx_), "end cap ctx");
            em_captura = false;
            exigir_hip_dflash2(hipGraphInstantiate(&grafo_ctx_exec_, grafo_ctx_, nullptr, nullptr, 0),
                               "inst cap ctx");

            // --- Grafo 2: Proposta completa DFlash2 T = 8 fundida (48 lançamentos, δ = 0, 0 B/lane spill) ---
            exigir_hip_dflash2(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "begin cap propor");
            em_captura = true;
            hipLaunchKernelGGL(dflash2_preparar_entrada_rmsnorm_bloco_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0,
                               cap, ctrl_propor_dev_, p.embed_peso_int8, p.embed_escala_f32,
                               p.camadas[0].input_layernorm, residual_dev_, normado_dev_);

            for (int c = 0; c < CAMADAS_DF2; ++c) {
                const auto& cam = p.camadas[c];
                // Subcamada de Atenção (conv_proj+conv_pre -> QKV MXFP4 -> RoPE+GQA SWA-2048 -> O MXFP4 -> conv_pos+res+norm)
                hipLaunchKernelGGL(dflash2_conv_proj_pre_splitk4_bf16_w32,
                                   dim3(uint32_t(CONV_PROJ_N_DF2 / 16)), dim3(128), 0, cap,
                                   cam.attn_conv_proj.dados_u4, cam.attn_conv_proj.escalas_e8m0, normado_dev_,
                                   cam.attn_conv_base, conv_din_dev_, conv_pre_dev_);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_bf16_w32<OCULTO_DF2, 4>),
                                   dim3(blocos_mxfp4(DIM_QKV_DF2, 4)), dim3(128), 0, cap,
                                   cam.qkv_mxfp4.dados_u4, cam.qkv_mxfp4.escalas_e8m0, conv_pre_dev_, DIM_QKV_DF2,
                                   qkv_dev_, nullptr);
                hipLaunchKernelGGL(dflash2_qkv_rope_attn_swa_w32,
                                   dim3(uint32_t(CABECAS_Q_DF2), uint32_t(BLOCO_T_DF2)), dim3(128), 0, cap,
                                   qkv_dev_, cam.q_norm, cam.k_norm, k_cache_dev_[c], v_cache_dev_[c],
                                   attn_out_dev_, ctrl_propor_dev_);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_splitk4_bf16_w32<DIM_Q_DF2>),
                                   dim3(uint32_t(OCULTO_DF2 / 16)), dim3(128), 0, cap,
                                   cam.o_mxfp4.dados_u4, cam.o_mxfp4.escalas_e8m0, attn_out_dev_, OCULTO_DF2,
                                   sub_out_dev_, nullptr);
                hipLaunchKernelGGL(dflash2_conv_pos_add_rmsnorm_bf16_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0,
                                   cap, sub_out_dev_, conv_din_dev_, cam.attn_conv_base + size_t(2 * OCULTO_DF2),
                                   residual_dev_, cam.post_attn_layernorm, normado_dev_);

                // Subcamada MLP SwiGLU (conv_proj+conv_pre -> gate_up+SwiGLU MXFP4 -> down MXFP4 -> conv_pos+res+próx norm)
                hipLaunchKernelGGL(dflash2_conv_proj_pre_splitk4_bf16_w32,
                                   dim3(uint32_t(CONV_PROJ_N_DF2 / 16)), dim3(128), 0, cap,
                                   cam.mlp_conv_proj.dados_u4, cam.mlp_conv_proj.escalas_e8m0, normado_dev_,
                                   cam.mlp_conv_base, conv_din_dev_, conv_pre_dev_);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_gate_up_swiglu_bf16_w32<OCULTO_DF2, 6>),
                                   dim3(blocos_mxfp4(INTERMEDIARIA_DF2, 6)), dim3(192), 0, cap,
                                   cam.gate_mxfp4.dados_u4, cam.gate_mxfp4.escalas_e8m0, cam.up_mxfp4.dados_u4,
                                   cam.up_mxfp4.escalas_e8m0, conv_pre_dev_, INTERMEDIARIA_DF2, mlp_h_dev_);
                hipLaunchKernelGGL((dflash2_gemm_mxfp4_splitk4_bf16_w32<INTERMEDIARIA_DF2>),
                                   dim3(uint32_t(OCULTO_DF2 / 16)), dim3(128), 0, cap,
                                   cam.down_mxfp4.dados_u4, cam.down_mxfp4.escalas_e8m0, mlp_h_dev_, OCULTO_DF2,
                                   sub_out_dev_, nullptr);

                const uint16_t* prox_norm = (c + 1 < CAMADAS_DF2) ? p.camadas[c + 1].input_layernorm : p.norm_final;
                hipLaunchKernelGGL(dflash2_conv_pos_add_rmsnorm_bf16_w32, dim3(uint32_t(BLOCO_T_DF2)), dim3(256), 0,
                                   cap, sub_out_dev_, conv_din_dev_, cam.mlp_conv_base + size_t(2 * OCULTO_DF2),
                                   residual_dev_, prox_norm, normado_dev_);
            }

            // Cabeça podada (MXFP4 + cauda privada INT8 ou fallback INT8) fundida com seletor_h_proj + Fase2+Caminhada.
            // Nota de ciclo de vida: em servir_lote_justaposto, draft_selecao_texto é imutável na sessão e
            // montar_cauda_texto_podada preenche/compacta todas as 4.224 linhas a cada prompt (completando sobras com
            // ID válido desduplicado por df2_inserir_topk16_lds); ainda assim ctrl_propor_dev_->cauda_linhas governa
            // dinamicamente as linhas varridas dentro do hipGraph sem congelar n_cauda por valor.
            int32_t n_blocos_cab = DF2_CABECA_BLOCOS;
            if (p.cabeca_peso_mxfp4 != nullptr && p.cabeca_linhas_mxfp4 >= 256) {
                n_blocos_cab = (p.cauda_peso_int8 != nullptr && p.cauda_linhas > 0)
                    ? DF2_CABECA_BLOCOS_MAX_MX
                    : DF2_CABECA_BLOCOS_MX;
                hipLaunchKernelGGL(dflash2_cabeca_mxfp4_topk16_fase1_w32,
                                   dim3(uint32_t(n_blocos_cab + DF2_SELETOR_H_BLOCOS_MX)), dim3(256), 0, cap,
                                   normado_dev_, p.cabeca_peso_mxfp4, p.cabeca_escala_e8m0, p.cabeca_mapa_mxfp4,
                                   p.cabeca_linhas_mxfp4, p.cauda_peso_int8, p.cauda_escala_f32, p.cauda_mapa_ids,
                                   ctrl_propor_dev_, parc_ids_dev_, parc_vals_dev_, n_blocos_cab,
                                   p.seletor_h_proj_mxfp4.dados_u4, p.seletor_h_proj_mxfp4.escalas_e8m0,
                                   seletor_h_dev_);
            } else {
                hipLaunchKernelGGL(dflash2_cabeca_podada_topk16_fase1_w32,
                                   dim3(uint32_t(DF2_CABECA_BLOCOS + DF2_SELETOR_H_BLOCOS)), dim3(128), 0, cap,
                                   normado_dev_, p.cabeca_peso_int8, p.cabeca_escala_f32, p.cabeca_mapa_ids,
                                   ctrl_propor_dev_, parc_ids_dev_, parc_vals_dev_,
                                   p.seletor_h_proj_mxfp4.dados_u4, p.seletor_h_proj_mxfp4.escalas_e8m0,
                                   seletor_h_dev_);
            }
            hipLaunchKernelGGL(dflash2_seletor_caminhada_w32, dim3(1u), dim3(256), 0, cap,
                               ctrl_propor_dev_, parc_ids_dev_, parc_vals_dev_, n_blocos_cab, seletor_h_dev_,
                               p.seletor_pred_codebook, p.seletor_succ_codebook, propostas_dev_);

            exigir_hip_dflash2(hipStreamEndCapture(cap, &grafo_propor_), "end cap propor");
            em_captura = false;
            exigir_hip_dflash2(hipGraphInstantiate(&grafo_propor_exec_, grafo_propor_, nullptr, nullptr, 0),
                               "inst cap propor");
        } catch (...) {
            destruir_stream();
            throw;
        }
        destruir_stream();
    }

    BancoPesosDFlash2GPU banco_pesos_{};
    dflash2::ControladorHistereseDFlash2 histerese_{};
    int32_t pos_pendente_ini_ = 0;
    int32_t pendentes_mtp3_ = 0;
    int32_t cauda_linhas_ativas_ = 0;

    uint16_t* taps_brutos_dev_ = nullptr;
    uint16_t* ctx_fc_dev_ = nullptr;
    uint16_t* ctx_norm_dev_ = nullptr;
    uint16_t* kv_ctx_proj_dev_ = nullptr;
    uint16_t* taps_prefill_dev_ = nullptr;
    uint16_t* ctx_fc_prefill_dev_ = nullptr;
    uint16_t* kv_ctx_prefill_dev_ = nullptr;
    std::array<uint16_t*, dflash2::CAMADAS_DF2> k_cache_dev_{};
    std::array<uint16_t*, dflash2::CAMADAS_DF2> v_cache_dev_{};

    uint16_t* residual_dev_ = nullptr;
    uint16_t* normado_dev_ = nullptr;
    uint16_t* conv_din_dev_ = nullptr;
    uint16_t* conv_pre_dev_ = nullptr;
    uint16_t* qkv_dev_ = nullptr;
    uint16_t* attn_out_dev_ = nullptr;
    uint16_t* sub_out_dev_ = nullptr;
    uint16_t* mlp_h_dev_ = nullptr;

    uint16_t* seletor_h_dev_ = nullptr;
    int32_t* parc_ids_dev_ = nullptr;
    float* parc_vals_dev_ = nullptr;
    int32_t* propostas_dev_ = nullptr;
    dflash2::ControlePassoDFlash2Dev* ctrl_ctx_dev_ = nullptr;
    dflash2::ControlePassoDFlash2Dev* ctrl_propor_dev_ = nullptr;

    dflash2::ControlePassoDFlash2Dev* ctrl_ctx_host_ = nullptr;
    dflash2::ControlePassoDFlash2Dev* ctrl_propor_host_ = nullptr;
    int32_t* propostas_host_ = nullptr;
    hipEvent_t ev_ini_ = nullptr;
    hipEvent_t ev_fim_ = nullptr;

    hipGraph_t grafo_ctx_ = nullptr;
    hipGraphExec_t grafo_ctx_exec_ = nullptr;
    hipGraph_t grafo_propor_ = nullptr;
    hipGraphExec_t grafo_propor_exec_ = nullptr;
};

}  // namespace megakernel::host_win
