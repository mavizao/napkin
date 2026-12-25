/**
 * Executor dedicado HIP + hipGraph_t para especulação adaptativa B1 (V = 1, T = 8 verify + drafts K ∈ {1, 7} +
 * re-draft R ∈ {1..7}), 100% δ = 0.
 *
 * Responsabilidades:
 * - gerenciar os pequenos buffers dedicados da vaga (~5 MiB total, sem colidir com ArenaM8B) para entradas/saídas T = 8,
 *   ple_conv_entrada_t8, hyper_input_t8 e gdn_cauda_anel;
 * - capturar num hipGraphExec_t o verify T = 8 do PLE em diante (camadas VALU δ = 0 reutilizando os kernels M = 8
 *   sem LDS/NT de densas_hc_m16.h, moe_m16.h, recorrencias_m16.h e cabeca_triagem_m16.h + recorrências T = 8 de
 *   adaptativo_b1.h + publicação variável PLE 1..8 e cauda GDN);
 * - capturar hipGraphExec_t dedicados para drafts neurais encadeados K = 1 e K = 7 (contrato em QUANTIDADES_DRAFT) e
 *   executar re-draft de 1..7 linhas para manter o KV causal do draft 100% consistente tanto após Prompt Lookup quanto
 *   após verify T = 8.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por mk395_host.cpp (unidade HIP do motor).
 *   Todas as operações usam VALU FP32 exato (δ = 0 contra B1 verify-m4 em PROSA e PHP).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "modo_serve.h"
#include "executor_verify_m16_hip.h"
#include "executor_draft_m16_hip.h"
#include "../native/gfx1151/lote_real_m16/adaptativo_b1.h"
#include "../native/gfx1151/prefill_denso/envio_fluxo.h"

namespace megakernel::host_win {

/** Entradas device para o caminho adaptativo de drafts/re-drafts B1 (K ∈ 1..7, R ∈ 1..7). */
struct EntradasDraftAdaptativoB1 {
    int32_t ancora;
    int32_t comp_draft[7];
    int32_t saidas_draft[7];
};

/** Entradas de um re-draft de até 7 linhas, na GPU e no espelho fixado do HOST. */
struct EntradasRedraftAdaptativoB1 {
    int32_t tokens[7];
    int32_t comprimentos[7];
};

/**
 * Executor HIP do caminho adaptativo B1 (verify T = 8 + drafts K ∈ {1, 7} + re-draft R ∈ {1..7}, δ = 0).
 *
 * @llmdoc Compartilha PesosModeloVerifyM16, PesosModeloDraftM16 e ArenaM8B já residentes; aloca apenas ~5,2 MiB de
 *   buffers dedicados fora da ArenaM8B (hyper_input_t8, ple_conv_entrada_t8, gdn_cauda_anel, entradas/saídas) para
 *   sobreviver entre o verify T = 8 e o re-draft imediato.
 */
class ExecutorAdaptativoB1HIP final : public ExecutorAdaptativoB1Serve {
public:
    /**
     * Constrói o executor adaptativo B1 para uma vaga, alocando os buffers dedicados e preparando os descritores.
     *
     * @param pesos_v pesos imutáveis do modelo alvo (48 camadas)
     * @param pesos_d pesos imutáveis da camada única MTP
     * @param vaga_v ponteiros de estado/cache do alvo da vaga
     * @param banco_d descritor da vaga no draft (caches QSA do draft e cabeça podada)
     * @param tabela_engram tabela Engram em RAM
     * @param quente_engram nível quente Engram compartilhado
     * @param nivel_quente_dev ponteiro device do nível quente FP8
     * @param escala_engram escala FP32 do Engram
     * @param eos token EOS
     * @param cap_gdn CAP do anel GDN (16)
     * @param grupos_max_qsa contexto / 4
     * @param arena_base base da ArenaM8B residente
     * @param arena_bytes capacidade da ArenaM8B
     * @throws std::runtime_error erro HIP de alocação ou arena insuficiente
     */
    ExecutorAdaptativoB1HIP(const PesosModeloVerifyM16& pesos_v,
                            const PesosModeloDraftM16& pesos_d,
                            const lote_real_m16::PonteirosVagaVerifyM16& vaga_v,
                            const lote_real_m16::BancoVagasDraftM16<1>& banco_d,
                            const engram::TabelaPLE& tabela_engram,
                            engram::NivelQuente& quente_engram,
                            const uint8_t* nivel_quente_dev,
                            float escala_engram,
                            int64_t eos,
                            int32_t cap_gdn,
                            int32_t grupos_max_qsa,
                            uint64_t arena_base,
                            uint64_t arena_bytes)
        : pesos_v_(pesos_v),
          pesos_d_(pesos_d),
          banco_d_base_(banco_d),
          tabela_engram_(tabela_engram),
          quente_engram_(quente_engram),
          eos_(eos),
          arena_base_(arena_base),
          arena_bytes_(arena_bytes),
          arena_v_(lote_real_m16::fatiar_arena_verify_m16(arena_base, arena_bytes)),
          arena_d_(lote_real_m16::fatiar_arena_draft_m16(arena_base, arena_bytes, 1, 7, grupos_max_qsa)) {
        using namespace megakernel::lote_real_m16;
        {
            const bool fp8_ref = (vaga_v.qsa_k_escala[0] != nullptr);
            for (size_t iq = 0; iq < CAMADAS_QSA; ++iq) {
                if ((vaga_v.qsa_k_escala[iq] != nullptr) != fp8_ref ||
                    (vaga_v.qsa_v_escala[iq] != nullptr) != fp8_ref) {
                    throw std::invalid_argument(
                        "adaptive B1: inconsistent FP8/BF16 kv_cache mode in the verify QSA layers");
                }
            }
            if ((banco_d_base_.vagas[0].qsa_k_escala != nullptr) != fp8_ref ||
                (banco_d_base_.vagas[0].qsa_v_escala != nullptr) != fp8_ref) {
                throw std::invalid_argument(
                    "adaptive B1: FP8/BF16 kv_cache mode differs between verify and draft");
            }
        }
        auto alloc = [](void** ptr, size_t bytes, const char* nome) {
            exigir_hip_verify_m16(hipMalloc(ptr, bytes), nome);
        };
        try {
            alloc(reinterpret_cast<void**>(&ent_v_dev_), sizeof(EntradasVerifyAdaptativoB1), "adapt ent_v");
            alloc(reinterpret_cast<void**>(&sai_v_dev_), sizeof(SaidasVerifyAdaptativoB1), "adapt sai_v");
            alloc(reinterpret_cast<void**>(&ids_engram_dev_), size_t(ADAPT_T8 * 16) * sizeof(int64_t), "adapt engram_ids");
            alloc(reinterpret_cast<void**>(&ple_ent_t8_dev_), size_t(ADAPT_T8) * dimensoes_modelo::HC_LARGURA * sizeof(float),
                  "adapt ple_ent_t8");
            alloc(reinterpret_cast<void**>(&hyper_t8_dev_), size_t(ADAPT_T8) * dimensoes_modelo::HC_LARGURA * sizeof(float),
                  "adapt hyper_t8");
            alloc(reinterpret_cast<void**>(&gdn_cauda_dev_),
                  size_t(CAMADAS_GDN) * ADAPT_GDN_CAUDA_U * dimensoes_modelo::GDN_CANAIS_CONV * sizeof(float),
                  "adapt gdn_cauda");
            alloc(reinterpret_cast<void**>(&ent_d_dev_), sizeof(EntradasDraftAdaptativoB1), "adapt ent_d");
            alloc(reinterpret_cast<void**>(&ent_r_dev_), sizeof(EntradasRedraftAdaptativoB1), "adapt ent_r");
            alloc(reinterpret_cast<void**>(&hyper_ancora_d_dev_), dimensoes_modelo::HC_LARGURA * sizeof(float),
                  "adapt hyper_ancora_d");
            alloc(reinterpret_cast<void**>(&moe_ticket_dev_), sizeof(unsigned int), "adapt moe_ticket");
            exigir_hip_verify_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "adapt init moe_ticket");
            alloc(reinterpret_cast<void**>(&param_amostragem_dev_), sizeof(param_na_gpu_), "adapt param_amostragem");
            exigir_hip_verify_m16(hipMemcpy(param_amostragem_dev_, &param_na_gpu_, sizeof(param_na_gpu_), hipMemcpyHostToDevice),
                                  "adapt init param_amostragem");

            exigir_hip_verify_m16(hipHostMalloc(reinterpret_cast<void**>(&ent_v_host_), sizeof(EntradasVerifyAdaptativoB1)),
                                  "adapt ent_v_host");
            exigir_hip_verify_m16(hipHostMalloc(reinterpret_cast<void**>(&sai_v_host_), sizeof(SaidasVerifyAdaptativoB1)),
                                  "adapt sai_v_host");
            exigir_hip_verify_m16(hipHostMalloc(reinterpret_cast<void**>(&ent_d_host_), sizeof(EntradasDraftAdaptativoB1)),
                                  "adapt ent_d_host");
            exigir_hip_verify_m16(hipHostMalloc(reinterpret_cast<void**>(&ent_r_host_),
                                                2 * sizeof(EntradasRedraftAdaptativoB1)),
                                  "adapt ent_r_host");

            {
                alloc(reinterpret_cast<void**>(&tri_cotas_dev_), size_t(ADAPT_T8) * size_t(CABECA_UNIDADES) * sizeof(float), "adapt tri_cotas");
                alloc(reinterpret_cast<void**>(&tri_melhor_dev_), size_t(ADAPT_T8) * sizeof(long long), "adapt tri_melhor");
                alloc(reinterpret_cast<void**>(&tri_parcial_dev_),
                      size_t(CABECA_GRUPOS) * size_t(ADAPT_T8) * sizeof(f3s::ResultadoCabeca), "adapt tri_parcial");
                alloc(reinterpret_cast<void**>(&tri_ticket_dev_), sizeof(unsigned int), "adapt tri_ticket");
                alloc(reinterpret_cast<void**>(&tri_saida_dev_), size_t(ADAPT_T8) * sizeof(f3s::ResultadoCabeca),
                      "adapt tri_saida");
                std::array<int32_t, 2 * ADAPT_T8> vazio;
                vazio.fill(INT32_MIN);
                exigir_hip_verify_m16(hipMemcpy(tri_melhor_dev_, vazio.data(), sizeof(vazio), hipMemcpyHostToDevice),
                                      "adapt tri init best rows");
                exigir_hip_verify_m16(hipMemset(tri_ticket_dev_, 0, sizeof(unsigned int)), "adapt tri init ticket");
            }

            triagem_d_.alocar(1);
            banco_d_base_.partes_comuns = lote_real_m16::DRAFT_REFINO_GRUPOS;
            banco_d_base_.partes_podadas = banco_d_base_.partes_comuns + lote_real_m16::DRAFT_CAUDA_PARTES;
        } catch (...) {
            liberar_recursos_();
            throw;
        }
        banco_v_.vaga = vaga_v;
        banco_v_.nivel_quente = nivel_quente_dev;
        banco_v_.escala_engram = escala_engram;
        banco_v_.cap_gdn = cap_gdn;
        banco_v_.grupos_max_qsa = grupos_max_qsa;
        banco_v_.ent = ent_v_dev_;
        banco_v_.sai = sai_v_dev_;
        banco_v_.ple_conv_entrada_t8 = ple_ent_t8_dev_;
        banco_v_.hyper_input_t8 = hyper_t8_dev_;
        banco_v_.gdn_cauda_anel = gdn_cauda_dev_;
        banco_v_.mscale_yarn = banco_d_base_.mscale_yarn;

        // Espelho BancoVagasVerifyM16<2> para reutilizar integralmente os kernels M = 8 de densas, QSA, MoE e lm_head.
        banco2_.nivel_quente = nivel_quente_dev;
        banco2_.escala_engram = escala_engram;
        banco2_.cap_gdn = cap_gdn;
        banco2_.grupos_max_qsa = grupos_max_qsa;
        banco2_.mscale_yarn = banco_d_base_.mscale_yarn;
        for (int s = 0; s < 2; ++s) {
            banco2_.vagas[s] = vaga_v;
            banco2_.vagas[s].token_entrada = &ent_v_dev_->tokens[s * 4];
            banco2_.vagas[s].qsa_comprimentos = &ent_v_dev_->comprimentos[s * 4];
            banco2_.vagas[s].engram_slots = &ent_v_dev_->engram_slots[s * 64];
            banco2_.vagas[s].ple_conv_entrada = ple_ent_t8_dev_ + size_t(s * 4) * dimensoes_modelo::HC_LARGURA;
            banco2_.vagas[s].hyper_input_saida = hyper_t8_dev_ + size_t(s * 4) * dimensoes_modelo::HC_LARGURA;
        }
    }

    ExecutorAdaptativoB1HIP(const ExecutorAdaptativoB1HIP&) = delete;
    ExecutorAdaptativoB1HIP& operator=(const ExecutorAdaptativoB1HIP&) = delete;

    /**
     * Libera grafos HIP e buffers dedicados.
     *
     * @llmdoc Destrói o grafo do verify T = 8 e um grafo de draft por quantidade de QUANTIDADES_DRAFT; ponteiros
     *   nulos (captura não feita) são pulados.
     */
    ~ExecutorAdaptativoB1HIP() override {
        liberar_recursos_();
    }

    /** Configura o buffer device `[8, 5*H]` BF16 para captura contínua dos 5 taps HC do DFlash2 em verify T=8. */
    void configurar_taps_dflash2(uint16_t* dst_taps) noexcept { taps_dflash2_dev_ = dst_taps; }

    /**
     * Captura antecipadamente o grafo do verify T = 8 e um grafo de draft por quantidade de QUANTIDADES_DRAFT.
     *
     * @return void
     * @throws std::runtime_error erro HIP na captura ou na instanciação
     * @llmdoc Chamada uma vez por vaga na subida do lote (servir_lote_justaposto.h); grafo já capturado não é refeito.
     */
    void capturar() {
        if (!grafo_v8_exec_) capturar_verify_t8();
        for (size_t i = 0; i < QUANTIDADES_DRAFT.size(); ++i) {
            if (!grafos_dk_exec_[i]) capturar_draft_k(QUANTIDADES_DRAFT[i], grafos_dk_[i], grafos_dk_exec_[i]);
        }
    }

    /**
     * @copydoc ExecutorAdaptativoB1Serve::executar_redraft
     * @throws std::runtime_error parâmetros fora do contrato ou erro HIP
     * @llmdoc Só enfileira. Usa o espelho ent_r_host_[0]; o re-draft interno do verify usa o outro. A chamada seguinte
     *   só vem depois da espera do verify deste passo, então a cópia H2D já leu o espelho quando ele é reescrito.
     */
    void executar_redraft(const int32_t* tokens, const int32_t* comprimentos, int32_t n_redraft,
                          uint64_t hidden_gpu) override {
        if (n_redraft <= 0) return;
        enfileirar_redraft(ent_r_host_[0], tokens, comprimentos, n_redraft, hidden_gpu);
    }

    /**
     * @copydoc ExecutorAdaptativoB1Serve::executar_drafts_k
     * @throws std::runtime_error k fora de QUANTIDADES_DRAFT, saída nula, hidden da âncora nulo ou erro HIP
     * @llmdoc Espera o fluxo nulo antes de voltar, porque o HOST lê as k propostas da cópia D2H. Antes do trabalho
     *   durante_gpu o que está na fila sai para a GPU (enviar_fluxo_sem_espera), para os dois correrem juntos.
     */
    void executar_drafts_k(int32_t ancora, uint64_t hidden_ancora_gpu, const float* hidden_ancora_host,
                           int32_t comp_inicial, int32_t k, int32_t* saidas,
                           const std::function<void()>& durante_gpu = {}) override {
        int idx = -1;
        for (size_t i = 0; i < QUANTIDADES_DRAFT.size(); ++i) {
            if (QUANTIDADES_DRAFT[i] == k) idx = int(i);
        }
        if (idx < 0 || !saidas)
            throw std::runtime_error("adaptive B1: number of drafts outside {1, 7}");
        if (!grafos_dk_exec_[idx]) capturar_draft_k(k, grafos_dk_[idx], grafos_dk_exec_[idx]);

        ent_d_host_->ancora = ancora;
        for (int j = 0; j < k; ++j) ent_d_host_->comp_draft[j] = comp_inicial + j;
        exigir_hip_draft_m16(hipMemcpyAsync(ent_d_dev_, ent_d_host_, size_t(1 + k) * sizeof(int32_t),
                                            hipMemcpyHostToDevice, nullptr),
                             "adapt draft ancora+comp H2D");
        const size_t bytes_hid = size_t(dimensoes_modelo::HC_LARGURA) * sizeof(float);
        if (hidden_ancora_gpu) {
            exigir_hip_draft_m16(hipMemcpyAsync(hyper_ancora_d_dev_, reinterpret_cast<const void*>(hidden_ancora_gpu),
                                                bytes_hid, hipMemcpyDeviceToDevice, nullptr),
                                 "adapt draft hid D2D");
        } else if (hidden_ancora_host) {
            exigir_hip_draft_m16(hipMemcpyAsync(hyper_ancora_d_dev_, hidden_ancora_host, bytes_hid,
                                                hipMemcpyHostToDevice, nullptr),
                                 "adapt draft hid H2D");
        } else {
            throw std::runtime_error("adaptive B1: null anchor hidden in draft K");
        }

        if (tri_sujo_) garantir_triagem_limpa_();
        try {
            exigir_hip_draft_m16(hipGraphLaunch(grafos_dk_exec_[idx], nullptr), "adapt draft launch");
            exigir_hip_draft_m16(hipMemcpyAsync(ent_d_host_->saidas_draft, ent_d_dev_->saidas_draft,
                                                size_t(k) * sizeof(int32_t), hipMemcpyDeviceToHost, nullptr),
                                 "adapt draft saidas D2H");
            if (durante_gpu) {
                try {
                    prefill_denso::enviar_fluxo_sem_espera(nullptr);
                    durante_gpu();
                } catch (...) {
                    (void)hipStreamSynchronize(nullptr);
                    throw;
                }
            }
            exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "adapt draft sync");
        } catch (...) {
            tri_sujo_ = true;
            throw;
        }
        std::memcpy(saidas, ent_d_host_->saidas_draft, size_t(k) * sizeof(int32_t));
    }

    /** @copydoc ExecutorAdaptativoB1Serve::aquecer_engram_ancora */
    void aquecer_engram_ancora(int32_t ancora, const std::array<int64_t, 2>& contexto_engram) override {
        const int64_t tok = int64_t(ancora);
        const int32_t inicios[2] = {0, 1};
        int64_t ids[engram::CABECAS]{};
        engram::ids_ngram(tabela_engram_.constantes(), &tok, 1u, inicios, 1u, contexto_engram.data(), eos_, ids);
        int64_t faltas[engram::CABECAS]{};
        size_t nf = 0;
        for (size_t i = 0; i < engram::CABECAS; ++i) {
            if (!quente_engram_.contem(ids[i])) faltas[nf++] = ids[i];
        }
        if (nf > 0) tabela_engram_.pre_carregar(faltas, nf);
    }

    /**
     * @copydoc ExecutorAdaptativoB1Serve::executar_verify_t8
     * @throws std::runtime_error argumentos fora do contrato ou erro HIP
     * @llmdoc O embedding e as camadas antes do PLE vão para a GPU antes do preparo do Engram, que só o PLE lê.
     *   Uma espera do fluxo nulo, a do verify, porque o HOST lê sai_v_host_ logo depois. O re-draft interno e a
     *   cópia da âncora são enfileirados e enviados sem espera: a resposta sai enquanto a GPU os faz, e o passo
     *   seguinte entra atrás deles no mesmo fluxo. O espelho deles, ent_r_host_[1], só é reescrito depois da espera do
     *   verify seguinte. O que não é passo MTP chama concluir_pendente antes.
     */
    ResultadoVerifyAdaptativoB1 executar_verify_t8(
        const std::array<int64_t, 8>& tokens,
        const std::array<int64_t, 2>& contexto_engram,
        int32_t posicao,
        const std::vector<ControleGDN>& controles_gdn,
        int32_t limite_n,
        uint64_t destino_hidden_ancora,
        const megakernel::amostragem::ConfigAmostragemReq* amostragem = nullptr) override {
        using namespace megakernel::lote_real_m16;
        if (controles_gdn.size() != size_t(CAMADAS_GDN) || posicao < 0 || limite_n < 1 || limite_n > ADAPT_T8 ||
            !destino_hidden_ancora)
            throw std::runtime_error("adaptive B1: invalid arguments in executar_verify_t8");
        const auto p_am = (amostragem != nullptr && amostragem->ativa())
            ? megakernel::amostragem::montar_param_amostragem(*amostragem, uint64_t(posicao))
            : megakernel::amostragem::ParamAmostragemDev{};
        // Só `top_p` e `top_k` precisam de todos os logits: a triagem sorteia sozinha com `temperature`.
        const bool logits_inteiros = megakernel::amostragem::tem_cortes_sorteio(p_am, uint32_t(dimensoes_modelo::VOCABULARIO));
        if (!grafo_v8_exec_) capturar_verify_t8();
        if (logits_inteiros && !grafo_v8_stoch_exec_) capturar_verify_t8_estocastico_();

        // 1) Prepara entradas no buffer fixado (tokens, comprimentos, controles GDN, limite_n).
        for (int j = 0; j < ADAPT_T8; ++j) {
            ent_v_host_->tokens[j] = int32_t(tokens[size_t(j)]);
            ent_v_host_->comprimentos[j] = posicao + j;
        }
        for (int c = 0; c < CAMADAS_GDN; ++c) {
            for (int k = 0; k < 4; ++k) ent_v_host_->gdn_controle[c][k] = controles_gdn[size_t(c)][size_t(k)];
        }
        ent_v_host_->limite_n = limite_n;

        // Copia campos de entrada (exceto engram_slots que o engram::preparar_passo_no_fluxo grava no device).
        exigir_hip_verify_m16(hipMemcpyAsync(ent_v_dev_, ent_v_host_, offsetof(EntradasVerifyAdaptativoB1, engram_slots),
                                             hipMemcpyHostToDevice, nullptr),
                              "adapt v8 entradas H2D");
        if (std::memcmp(&param_na_gpu_, &p_am, sizeof(p_am)) != 0) {
            param_na_gpu_ = p_am;
            exigir_hip_verify_m16(hipMemcpyAsync(param_amostragem_dev_, &param_na_gpu_, sizeof(param_na_gpu_),
                                                 hipMemcpyHostToDevice, nullptr),
                                  "adapt v8 param_amostragem H2D");
        }

        if (tri_sujo_) garantir_triagem_limpa_();
        try {
            // 2) Abertura (embedding e camadas antes do PLE) já na GPU enquanto o HOST prepara o Engram dos 8 tokens, que
            // grava direto em ent_v_dev_->engram_slots.
            enfileirar_cadeia_verify_t8(nullptr, ParteVerifyT8::ABERTURA);
#if defined(_WIN32)
            prefill_denso::enviar_fluxo_sem_espera(nullptr);  // no Linux o lançamento já toca a fila da placa
#endif
            const int32_t inicios[2] = {0, ADAPT_T8};
            engram::preparar_passo_no_fluxo(tabela_engram_, quente_engram_, tokens.data(), uint32_t(ADAPT_T8),
                                                  inicios, 1u, contexto_engram.data(), eos_, ids_engram_dev_,
                                                  ent_v_dev_->engram_slots, nullptr);

            // 3) Resto do verify T = 8 + publicar PLE (1..8) + publicar cauda GDN (>=6).
            exigir_hip_verify_m16(hipGraphLaunch(logits_inteiros ? grafo_v8_stoch_exec_ : grafo_v8_exec_, nullptr),
                                  logits_inteiros ? "adapt v8 stoch launch" : "adapt v8 launch");
            exigir_hip_verify_m16(hipMemcpyAsync(sai_v_host_, sai_v_dev_, sizeof(SaidasVerifyAdaptativoB1),
                                                 hipMemcpyDeviceToHost, nullptr),
                                  "adapt v8 sai D2H");
            exigir_hip_verify_m16(hipStreamSynchronize(nullptr), "adapt v8 sync");
        } catch (...) {
            tri_sujo_ = true;
            throw;
        }

        ResultadoVerifyAdaptativoB1 res{};
        for (int j = 0; j < ADAPT_T8; ++j) {
            res.greedy[size_t(j)] = sai_v_host_->argmax[j];
            res.saidas[size_t(j)] = sai_v_host_->mtp_tokens[j];
        }
        res.bonus = sai_v_host_->num_bonus;
        res.comprometidos = sai_v_host_->comprometidos;

        // Falha antes do re-draft e da cópia da âncora se a GPU marcou um logit não finito (-1).
        for (int j = 0; j < ADAPT_T8; ++j) {
            if (res.greedy[size_t(j)] < 0) {
                throw std::runtime_error("adaptive verify B1: non-finite logits at position " +
                                         std::to_string(posicao + j));
            }
        }

        // 4) Atualiza o KV causal do draft com as (comprometidos - 1) linhas aceitas e copia linha (n-1) para a4_.hidden[0].
        const int32_t n = res.comprometidos;
        if (n < 1 || n > limite_n) {
            throw std::runtime_error("adaptive verify B1 returned committed count outside 1.." +
                                     std::to_string(limite_n) + ": " + std::to_string(n));
        }
        if (n > 1) {
            int32_t rtoks[7] = {};
            int32_t rcomps[7] = {};
            for (int32_t j = 0; j < n - 1; ++j) {
                rtoks[j] = int32_t(tokens[size_t(j + 1)]);
                rcomps[j] = posicao + j;
            }
            enfileirar_redraft(ent_r_host_[1], rtoks, rcomps, n - 1, reinterpret_cast<uint64_t>(hyper_t8_dev_));
        }
        const size_t bytes_linha = size_t(dimensoes_modelo::HC_LARGURA) * sizeof(float);
        exigir_hip_verify_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(destino_hidden_ancora),
                           hyper_t8_dev_ + size_t(n - 1) * dimensoes_modelo::HC_LARGURA, bytes_linha,
                           hipMemcpyDeviceToDevice, nullptr),
            "adapt v8 anchor copy D2D");
        pendente_ = true;
        prefill_denso::enviar_fluxo_sem_espera(nullptr);
        return res;
    }

    /** @copydoc ExecutorAdaptativoB1Serve::concluir_pendente */
    void concluir_pendente() override {
        if (!pendente_) return;
        exigir_hip_verify_m16(hipStreamSynchronize(nullptr), "adapt v8 pending sync");
        pendente_ = false;
    }

private:
    /**
     * Quantidades de drafts neurais encadeados com grafo próprio, na ordem de grafos_dk_.
     *
     * @llmdoc Contrato de executar_drafts_k: k ∈ {1, 7}, todos capturados na subida; qualquer outro k é exceção.
     *   Acrescentar uma quantidade é acrescentar o valor aqui. Usos conhecidos: K = 7 no verify T = 8 neural, K = 1 na
     *   parada baixa e no slot da âncora do Prompt Lookup com hidden no HOST. Antes de tirar um valor ou condicionar a
     *   captura dele, confira todos os chamadores de executar_drafts_k.
     */
    static constexpr std::array<int32_t, 2> QUANTIDADES_DRAFT = {1, 7};

    /**
     * Enfileira no fluxo nulo o re-draft de n_redraft linhas: cópia das entradas para o device e lançamentos.
     *
     * @param espelho memória HOST fixada das entradas, livre de cópia pendente
     * @param tokens ids dos n_redraft tokens
     * @param comprimentos posições KV de cada token
     * @param n_redraft quantidade de linhas (1..7)
     * @param hidden_gpu endereço GPU F32 [>=n_redraft][10240]
     * @return void
     * @throws std::runtime_error parâmetros fora do contrato ou erro HIP
     * @llmdoc Não espera a GPU. Quem chama garante uma espera do fluxo nulo entre dois usos do mesmo espelho.
     */
    void enfileirar_redraft(EntradasRedraftAdaptativoB1& espelho, const int32_t* tokens, const int32_t* comprimentos,
                            int32_t n_redraft, uint64_t hidden_gpu) {
        if (n_redraft < 1 || n_redraft > 7 || !tokens || !comprimentos || !hidden_gpu)
            throw std::runtime_error("adaptive B1: invalid parameters in the re-draft");
        std::memcpy(espelho.tokens, tokens, size_t(n_redraft) * sizeof(int32_t));
        std::memcpy(espelho.comprimentos, comprimentos, size_t(n_redraft) * sizeof(int32_t));
        exigir_hip_draft_m16(hipMemcpyAsync(ent_r_dev_, &espelho, sizeof(espelho), hipMemcpyHostToDevice, nullptr),
                             "adapt redraft H2D");

        switch (n_redraft) {
            case 1: lancar_redraft<1>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
            case 2: lancar_redraft<2>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
            case 3: lancar_redraft<3>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
            case 4: lancar_redraft<4>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
            case 5: lancar_redraft<5>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
            case 6: lancar_redraft<6>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
            default: lancar_redraft<7>(nullptr, reinterpret_cast<const float*>(hidden_gpu)); break;
        }
    }

    /**
     * Captura o verify T = 8 (VALU δ = 0) do PLE em diante, com a publicação PLE e a cauda GDN.
     *
     * @return void
     * @throws std::runtime_error erro HIP na captura ou na instanciação
     * @llmdoc A abertura (embedding e camadas antes do PLE) fica fora do grafo: executar_verify_t8 a manda em lançamentos
     *   diretos, para ela correr enquanto o HOST prepara o Engram.
     */
    void capturar_verify_t8() {
        using namespace megakernel::lote_real_m16;
        hipStream_t cap = nullptr;
        bool em_captura = false;
        exigir_hip_verify_m16(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "adapt cap stream v8");
        try {
            exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "adapt begin cap v8");
            em_captura = true;
            enfileirar_cadeia_verify_t8(cap, ParteVerifyT8::RESTO, false);
            em_captura = false;
            exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_v8_), "adapt end cap v8");
            exigir_hip_verify_m16(hipGraphInstantiate(&grafo_v8_exec_, grafo_v8_, nullptr, nullptr, 0),
                                  "adapt inst cap v8");
        } catch (...) {
            if (em_captura) {
                hipGraph_t parcial = nullptr;
                if (hipStreamEndCapture(cap, &parcial) == hipSuccess && parcial) {
                    (void)hipGraphDestroy(parcial);
                }
            }
            if (grafo_v8_) {
                (void)hipGraphDestroy(grafo_v8_);
                grafo_v8_ = nullptr;
            }
            (void)hipStreamDestroy(cap);
            throw;
        }
        exigir_hip_verify_m16(hipStreamDestroy(cap), "adapt destroy stream v8");
    }

    /**
     * Captura sob demanda o hipGraphExec_t estocástico do verify T = 8 (`cabeca_faixa_wmma_lote_m16<2>` +
     * `lancar_sorteio` + `consolidar_verificar_estocastico_adaptativo_b1` + publicação PLE/GDN),
     * reutilizando o rabo da `ArenaM8B` quando cabe ou alocando `logits_stoch_own_dev_`.
     *
     * @return void
     * @throws std::runtime_error erro HIP na alocação ou na captura do grafo
     * @llmdoc Nunca executa nem aloca em sessões puras `T = 0`, preservando `grafo_v8_exec_` 100% intacto (`δ = 0`).
     */
    void capturar_verify_t8_estocastico_() {
        if (grafo_v8_stoch_exec_) return;
        using namespace megakernel::lote_real_m16;
        if (!stoch_tokens_dev_) {
            exigir_hip_verify_m16(
                hipMalloc(reinterpret_cast<void**>(&stoch_tokens_dev_), size_t(ADAPT_T8) * sizeof(int32_t)),
                "adapt alloc stoch_tokens_dev");
        }
        if (!estado_sorteio_dev_) {
            const size_t bytes = size_t(ADAPT_T8) * sizeof(megakernel::amostragem::EstadoSorteio);
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&estado_sorteio_dev_), bytes), "adapt alloc estado_sorteio_dev");
            exigir_hip_verify_m16(hipMemset(estado_sorteio_dev_, 0, bytes), "adapt zero estado_sorteio_dev");
        }
        const uint64_t off = (arena_v_.bytes_usados + 255u) & ~uint64_t(255u);
        const uint64_t need = uint64_t(ADAPT_T8) * uint64_t(dimensoes_modelo::VOCABULARIO) * (sizeof(float) + sizeof(uint32_t));
        if (off + need > arena_bytes_ && !logits_stoch_own_dev_) {
            exigir_hip_verify_m16(
                hipMalloc(reinterpret_cast<void**>(&logits_stoch_own_dev_), size_t(need)),
                "adapt alloc logits_stoch_own_dev");
        }
        hipStream_t cap = nullptr;
        bool em_captura = false;
        exigir_hip_verify_m16(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "adapt cap stream v8 stoch");
        try {
            exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal),
                                  "adapt begin cap v8 stoch");
            em_captura = true;
            enfileirar_cadeia_verify_t8(cap, ParteVerifyT8::RESTO, true);
            em_captura = false;
            exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_v8_stoch_), "adapt end cap v8 stoch");
            exigir_hip_verify_m16(hipGraphInstantiate(&grafo_v8_stoch_exec_, grafo_v8_stoch_, nullptr, nullptr, 0),
                                  "adapt inst cap v8 stoch");
        } catch (...) {
            if (em_captura) {
                hipGraph_t parcial = nullptr;
                if (hipStreamEndCapture(cap, &parcial) == hipSuccess && parcial) {
                    (void)hipGraphDestroy(parcial);
                }
            }
            if (grafo_v8_stoch_exec_) {
                (void)hipGraphExecDestroy(grafo_v8_stoch_exec_);
                grafo_v8_stoch_exec_ = nullptr;
            }
            if (grafo_v8_stoch_) {
                (void)hipGraphDestroy(grafo_v8_stoch_);
                grafo_v8_stoch_ = nullptr;
            }
            (void)hipStreamDestroy(cap);
            throw;
        }
        exigir_hip_verify_m16(hipStreamDestroy(cap), "adapt destroy stream v8 stoch");
    }

    /** @return megakernel::amostragem::LinhasSorteio dono das 8 linhas do verify, com os parâmetros da GPU */
    megakernel::amostragem::LinhasSorteio linhas_sorteio_() const {
        megakernel::amostragem::LinhasSorteio linhas{};
        linhas.acrescentar(param_amostragem_dev_, uint32_t(megakernel::lote_real_m16::ADAPT_T8));
        return linhas;
    }

    /** Parte da cadeia do verify T = 8: a abertura vai direto no fluxo e o resto num grafo. */
    enum class ParteVerifyT8 {
        ABERTURA,  ///< embedding e camadas antes do PLE: não leem o Engram
        RESTO      ///< do PLE à publicação
    };

    /**
     * Enfileira uma parte da cadeia do verify com V = 1 e T = 8: camadas, PLE, lm_head, argmax ou sorteio e publicação.
     *
     * @param fluxo stream HIP em modo captura, ou o nulo na abertura
     * @param parte parte da cadeia a enfileirar
     * @param estocastico quando true, calcula todos os logits e sorteia sobre eles (`top_p` e `top_k`)
     * @return void
     * @throws std::runtime_error qualquer erro retornado por hipGetLastError
     * @llmdoc Cada camada sem PLE troca os dois resíduos duas vezes, então o resto começa com o mesmo resíduo em que a
     *   abertura começou. As duas partes vão na mesma chamada de executar_verify_t8, sem outro uso da arena entre elas.
     */
    void enfileirar_cadeia_verify_t8(hipStream_t fluxo, ParteVerifyT8 parte, bool estocastico = false) {
        using namespace megakernel::lote_real_m16;
        constexpr int V_EQ = 2;  // M = 4 * 2 = 8 (reutiliza densas VALU sem LDS, HC, QSA, MoE e triagem lm_head δ = 0)
        constexpr int M = ADAPT_T8;
        constexpr int R_DENSA = 2;
        auto blocos_densa = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 8 * R_DENSA;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto blocos_wmma = [](int N, int ondas_blk, int ntil) -> uint32_t {
            const int por_bloco = 16 * ondas_blk * ntil;
            return uint32_t((N + por_bloco - 1) / por_bloco);
        };
        auto checar = [](const char* etapa) { exigir_hip_verify_m16(hipGetLastError(), etapa); };

        float* res_atual = arena_v_.residuo_a;
        float* res_prox = arena_v_.residuo_b;
        const int camada_ini = parte == ParteVerifyT8::RESTO ? CAMADA_PLE : 0;
        const int camada_fim = parte == ParteVerifyT8::ABERTURA ? CAMADA_PLE : int(dimensoes_modelo::CAMADAS);

        // 1) Embedding dos 8 tokens -> res_atual (reutiliza embedding_lote_m16<2> via banco2_)
        if (parte == ParteVerifyT8::ABERTURA) {
            hipLaunchKernelGGL((embedding_lote_m16<V_EQ>), dim3(uint32_t(M)), dim3(128), 0, fluxo,
                               banco2_, pesos_v_.embed_peso, pesos_v_.embed_escala, res_atual);
            checar("adapt_embedding");

            // 2) Norma HC inicial da camada 0
            f3_qsahc::ParamHCNorma p{};
            p.x = res_atual;
            p.w_norma = pesos_v_.camadas[0].hc_attn.norma;
            p.normado = arena_v_.hc_norm;
            hipLaunchKernelGGL((hc_normar_lote_m16<false>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
            checar("adapt_hc_norm_L00");
        }

        // 3) 48 camadas (camada 1 inclui PLE/Engram T = 8)
        for (int c = camada_ini; c < camada_fim; ++c) {
            const auto& cam = pesos_v_.camadas[size_t(c)];

            if (c == CAMADA_PLE) {
                hipLaunchKernelGGL((ple_reunir_lote_m16<V_EQ>), dim3(uint32_t(M)), dim3(256), 0, fluxo,
                                   banco2_, arena_v_.ple_emb);
                checar("adapt_ple_reunir");

                hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 2, 8>),
                                   dim3(blocos_densa(int(dimensoes_modelo::HC_LARGURA))), dim3(256), 0, fluxo,
                                   pesos_v_.ple.key_peso, pesos_v_.ple.key_escala, arena_v_.ple_emb,
                                   int(dimensoes_modelo::HC_LARGURA), arena_v_.ple_key);
                checar("adapt_ple_key");

                // value junto de key, e norm_query junto de norm_key: cada par só lê o que o outro não grava.
                exigir_hip_verify_m16(
                    lancar_kernel_m16(OrdemM16::JUNTO,
                                      densa_w8a16_valu_sem_lds_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 2, 8>,
                                      dim3(blocos_densa(int(dimensoes_modelo::OCULTO))), dim3(256), fluxo,
                                      pesos_v_.ple.value_peso, pesos_v_.ple.value_escala, arena_v_.ple_emb,
                                      int(dimensoes_modelo::OCULTO), arena_v_.ple_val),
                    "adapt_ple_val");

                hipLaunchKernelGGL(ple_normar_lote_m16, dim3(uint32_t(4 * M)), dim3(128), 0, fluxo,
                                   arena_v_.ple_key, pesos_v_.ple.norm_key, arena_v_.ple_key_norm);
                checar("adapt_ple_norm_k");

                exigir_hip_verify_m16(lancar_kernel_m16(OrdemM16::JUNTO, ple_normar_lote_m16, dim3(uint32_t(4 * M)),
                                                        dim3(128), fluxo, res_atual, pesos_v_.ple.norm_query,
                                                        arena_v_.ple_query_norm),
                                      "adapt_ple_norm_q");

                hipLaunchKernelGGL(ple_porta_lote_m16, dim3(uint32_t(M)), dim3(128), 0, fluxo,
                                   arena_v_.ple_key_norm, arena_v_.ple_query_norm, arena_v_.ple_val, arena_v_.ple_gated);
                checar("adapt_ple_porta");

                hipLaunchKernelGGL((ple_normar_conv_vagas_lote_m16<V_EQ>), dim3(uint32_t(4 * M)), dim3(128), 0, fluxo,
                                   banco2_, arena_v_.ple_gated, pesos_v_.ple.norm_conv);
                checar("adapt_ple_norm_conv");

                hipLaunchKernelGGL(ple_conv_residual_adaptativo_b1, dim3(uint32_t(dimensoes_modelo::HC_LARGURA / 256)), dim3(256), 0, fluxo,
                                   banco_v_, pesos_v_.ple.conv1d, res_atual, arena_v_.ple_gated, res_prox);
                checar("adapt_ple_conv_res");
                std::swap(res_atual, res_prox);

                f3_qsahc::ParamHCNorma p{};
                p.x = res_atual;
                p.w_norma = cam.hc_attn.norma;
                p.normado = arena_v_.hc_norm;
                hipLaunchKernelGGL((hc_normar_lote_m16<false>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
                checar("adapt_hc_norm_L01");
            }

            // HC Atenção: down em VALU sem LDS, uma onda por linha e por grupo de quatro tokens (δ = 0 contra verify-m4), e up em VALU sem LDS
            hipLaunchKernelGGL((densa_hc_baixo_valu_lote_m16<V_EQ>), dim3(uint32_t(f3_qsahc::LINHAS_HC_BAIXO / LINHAS_GRUPO_HC_BAIXO)),
                               dim3(LINHAS_GRUPO_HC_BAIXO * V_EQ * 32), 0, fluxo,
                               cam.hc_attn.down_peso, cam.hc_attn.down_escala, arena_v_.hc_norm,
                               f3_qsahc::LINHAS_HC_BAIXO, arena_v_.hc_inject, arena_v_.hc_silu);
            checar("adapt_hc_attn_down");

            const int tap_idx_hc = dflash2::TAP_MODO_HC_MEAN_DF2
                ? ((c > 0) ? dflash2::indice_tap_camada(c - 1) : -1)
                : dflash2::indice_tap_camada(c);
            if (taps_dflash2_dev_ && tap_idx_hc >= 0) {
                const float* tap_res = dflash2::TAP_MODO_HC_MEAN_DF2 ? res_atual : nullptr;
                uint16_t* tap_dst = taps_dflash2_dev_ + size_t(tap_idx_hc) * size_t(dflash2::OCULTO_DF2);
                hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V_EQ, true>), dim3(blocos_hc_cima_valu_m16<V_EQ>()),
                                   dim3(256), 0, fluxo, cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_v_.hc_silu,
                                   arena_v_.hc_norm, arena_v_.hc_mix, tap_res, tap_dst, M);
                checar("adapt_hc_attn_up_tap");
            } else {
                hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V_EQ>), dim3(blocos_hc_cima_valu_m16<V_EQ>()),
                                   dim3(256), 0, fluxo, cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_v_.hc_silu,
                                   arena_v_.hc_norm, arena_v_.hc_mix);
                checar("adapt_hc_attn_up");
            }

            if (!cam.qsa) {
                const int ig = indice_GDN_camada(c);
                if (cam.ent_mxfp4) {
                    static_assert((GDN_LINHAS_ENTRADA % 16) == 0, "GDN_LINHAS_ENTRADA must be a multiple of 16 for W4A16");
                    static_assert((dimensoes_modelo::GDN_LINHA_PORTAS % 16) == 0,
                                  "GDN_LINHA_PORTAS must be a multiple of 16 for W4A16");
                    const int n_gdn_w4 = cam.ent_ab_peso ? int(dimensoes_modelo::GDN_LINHA_PORTAS) : GDN_LINHAS_ENTRADA;
                    const int n_ab = cam.ent_ab_peso ? (2 * int(dimensoes_modelo::GDN_CABECAS_V)) : 0;
                    const uint32_t grid_mxfp4 = blocos_wmma(n_gdn_w4, 4, 2);
                    if (n_ab > 0) {
                        const uint32_t grid_ab = uint32_t((n_ab + 3) / 4);
                        hipLaunchKernelGGL((densa_w4a16_wmma_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 256, 4, 2, true>),
                                           dim3(grid_mxfp4 + grid_ab), dim3(128), 0, fluxo,
                                           reinterpret_cast<const uint8_t*>(cam.ent_peso), cam.ent_escala_e8m0,
                                           arena_v_.hc_mix, n_gdn_w4, arena_v_.gdn_qkvzba, GDN_LINHAS_ENTRADA,
                                           cam.ent_ab_peso, cam.ent_ab_escala, n_ab);
                        checar("adapt_gdn_in_w4a16_ab_fundida");
                    } else {
                        hipLaunchKernelGGL((densa_w4a16_wmma_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 256, 4, 2, false>),
                                           dim3(grid_mxfp4), dim3(128), 0, fluxo,
                                           reinterpret_cast<const uint8_t*>(cam.ent_peso), cam.ent_escala_e8m0,
                                           arena_v_.hc_mix, n_gdn_w4, arena_v_.gdn_qkvzba, GDN_LINHAS_ENTRADA);
                        checar("adapt_gdn_in_w4a16_wmma");
                    }
                } else {
                    hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 2, 8>),
                                       dim3(blocos_densa(GDN_LINHAS_ENTRADA)), dim3(256), 0, fluxo,
                                       cam.ent_peso, cam.ent_escala, arena_v_.hc_mix, GDN_LINHAS_ENTRADA,
                                       arena_v_.gdn_qkvzba);
                    checar("adapt_gdn_in");
                }

                hipLaunchKernelGGL(gdn_recorrencia_adaptativo_b1, dim3(uint32_t(dimensoes_modelo::GDN_CABECAS_V)),
                                   dim3(512), 0, fluxo, banco_v_, ig, arena_v_.gdn_qkvzba, cam.gdn_conv_w,
                                   cam.gdn_a_log, cam.gdn_dt_bias, cam.gdn_norma, arena_v_.gdn_norm_saida);
                checar("adapt_gdn_recorrencia");

                if (cam.sai_mxfp4) {
                    hipLaunchKernelGGL((densa_w4a16_wmma_splitk4_lote_m16<V_EQ, dimensoes_modelo::GDN_DIM_V>),
                                       dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                       reinterpret_cast<const uint8_t*>(cam.sai_peso), cam.sai_escala_e8m0,
                                       arena_v_.gdn_norm_saida, int(dimensoes_modelo::OCULTO), arena_v_.bloco_saida);
                    checar("adapt_gdn_out_w4a16_wmma");
                } else {
                    hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V_EQ, dimensoes_modelo::GDN_DIM_V, 2, 8>),
                                       dim3(blocos_densa(int(dimensoes_modelo::OCULTO))), dim3(256), 0, fluxo,
                                       cam.sai_peso, cam.sai_escala, arena_v_.gdn_norm_saida, int(dimensoes_modelo::OCULTO),
                                       arena_v_.bloco_saida);
                    checar("adapt_gdn_out");
                }
            } else {
                const int iq = indice_QSA_camada(c);
                if (cam.ent_mxfp4) {
                    static_assert((f3_qsahc::LINHAS_ENTRADA % 16) == 0, "QSA LINHAS_ENTRADA must be a multiple of 16 for W4A16");
                    hipLaunchKernelGGL((densa_w4a16_wmma_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 256, 8, 1>),
                                       dim3(blocos_wmma(f3_qsahc::LINHAS_ENTRADA, 8, 1)), dim3(256), 0, fluxo,
                                       reinterpret_cast<const uint8_t*>(cam.ent_peso), cam.ent_escala_e8m0,
                                       arena_v_.hc_mix, f3_qsahc::LINHAS_ENTRADA, arena_v_.qsa_entrada);
                    checar("adapt_qsa_in_w4a16_wmma");
                } else {
                    hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V_EQ, dimensoes_modelo::OCULTO, 2, 8>),
                                       dim3(blocos_densa(f3_qsahc::LINHAS_ENTRADA)), dim3(256), 0, fluxo,
                                       cam.ent_peso, cam.ent_escala, arena_v_.hc_mix, f3_qsahc::LINHAS_ENTRADA,
                                       arena_v_.qsa_entrada);
                    checar("adapt_qsa_in");
                }

                constexpr uint32_t ITENS_PREP = uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
                hipLaunchKernelGGL(qsa_preparar_adaptativo_b1, dim3(ITENS_PREP, uint32_t(M)), dim3(32), 0, fluxo,
                                   banco_v_, iq, cam.qsa_pesos, arena_v_.qsa_entrada, arena_v_.qsa_q, arena_v_.qsa_iq);
                checar("adapt_qsa_prep");

                hipLaunchKernelGGL((qsa_pontuar_lote_m16<V_EQ>),
                                   dim3(qsa_blocos_pontuacao_m16<V_EQ>(), uint32_t(V_EQ)), dim3(256), 0, fluxo,
                                   banco2_, iq, arena_v_.qsa_iq, arena_v_.qsa_escores);
                checar("adapt_qsa_pontuar");

                hipLaunchKernelGGL((qsa_selecionar_lote_m16<V_EQ>),
                                   dim3(uint32_t(TOKENS_POR_VAGA), uint32_t(V_EQ)), dim3(32 * ONDAS_SELECAO_M16), 0, fluxo,
                                   banco2_, arena_v_.qsa_escores, arena_v_.qsa_ids, arena_v_.qsa_contagem);
                checar("adapt_qsa_sel");

                const dim3 grade_partes{uint32_t(M), uint32_t(f3_qsahc::CAB_KV), uint32_t(QSA_BLOCOS_M16)};
                if (banco_v_.vaga.qsa_k_escala[iq] != nullptr) {
                    hipLaunchKernelGGL((qsa_atender_lote_m16<V_EQ, true>), grade_partes, dim3(32 * QSA_ONDAS_M16), 0, fluxo,
                                       banco2_, iq, arena_v_.qsa_q, arena_v_.qsa_ids,
                                       arena_v_.qsa_contagem, arena_v_.qsa_parc_o, arena_v_.qsa_parc_ml);
                } else {
                    hipLaunchKernelGGL((qsa_atender_lote_m16<V_EQ, false>), grade_partes, dim3(32 * QSA_ONDAS_M16), 0, fluxo,
                                       banco2_, iq, arena_v_.qsa_q, arena_v_.qsa_ids,
                                       arena_v_.qsa_contagem, arena_v_.qsa_parc_o, arena_v_.qsa_parc_ml);
                }
                checar("adapt_qsa_atender");

                hipLaunchKernelGGL(qsa_combinar_lote_m16, dim3(uint32_t(f3_qsahc::CAB_Q / 4), uint32_t(M)),
                                   dim3(128), 0, fluxo, arena_v_.qsa_parc_o, arena_v_.qsa_parc_ml,
                                   arena_v_.qsa_contagem, arena_v_.qsa_entrada, arena_v_.qsa_y);
                checar("adapt_qsa_combinar");

                if (cam.sai_mxfp4) {
                    hipLaunchKernelGGL((densa_w4a16_wmma_splitk4_lote_m16<V_EQ, f3_qsahc::DIM_ATENCAO>),
                                       dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                       reinterpret_cast<const uint8_t*>(cam.sai_peso), cam.sai_escala_e8m0,
                                       arena_v_.qsa_y, int(dimensoes_modelo::OCULTO), arena_v_.bloco_saida);
                    checar("adapt_qsa_out_w4a16_wmma");
                } else {
                    hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V_EQ, f3_qsahc::DIM_ATENCAO, 2, 8>),
                                       dim3(blocos_densa(int(dimensoes_modelo::OCULTO))), dim3(256), 0, fluxo,
                                       cam.sai_peso, cam.sai_escala, arena_v_.qsa_y, int(dimensoes_modelo::OCULTO),
                                       arena_v_.bloco_saida);
                    checar("adapt_qsa_out");
                }
            }

            // HC combine(Atenção) + RMSNorm(HC_MoE)
            {
                f3_qsahc::ParamHCNorma p{};
                p.x = res_atual;
                p.y_bloco = arena_v_.bloco_saida;
                p.inject = arena_v_.hc_inject;
                p.x_saida = res_prox;
                p.w_norma = cam.hc_mlp.norma;
                p.normado = arena_v_.hc_norm;
                hipLaunchKernelGGL((hc_normar_lote_m16<true>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
                checar("adapt_hc_comb_mlp");
                std::swap(res_atual, res_prox);
            }

            // HC MoE: down em VALU sem LDS, uma onda por linha e por grupo de quatro tokens (δ = 0 contra verify-m4), e up em VALU sem LDS
            hipLaunchKernelGGL((densa_hc_baixo_valu_lote_m16<V_EQ>), dim3(uint32_t(f3_qsahc::LINHAS_HC_BAIXO / LINHAS_GRUPO_HC_BAIXO)),
                               dim3(LINHAS_GRUPO_HC_BAIXO * V_EQ * 32), 0, fluxo,
                               cam.hc_mlp.down_peso, cam.hc_mlp.down_escala, arena_v_.hc_norm,
                               f3_qsahc::LINHAS_HC_BAIXO, arena_v_.hc_inject, arena_v_.hc_silu);
            checar("adapt_hc_mlp_down");

            hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V_EQ>), dim3(blocos_hc_cima_valu_m16<V_EQ>()),
                               dim3(256), 0, fluxo, cam.hc_mlp.up_peso, cam.hc_mlp.up_escala, arena_v_.hc_silu,
                               arena_v_.hc_norm, arena_v_.hc_mix);
            checar("adapt_hc_mlp_up");

            // MoE W4A16 (roteador+topk fundido via ticket, VALU δ = 0 puro contra verify-m4)
            hipLaunchKernelGGL((moe_roteador_topk_fundido_lote_m16<V_EQ>),
                               dim3(uint32_t(f3moe::N_EXPERTS / 8 + 1)), dim3(256), 0, fluxo,
                               arena_v_.hc_mix, cam.moe_router, cam.moe_shared_gate, arena_v_.moe_logits,
                               moe_ticket_dev_, arena_v_.moe_tabela, arena_v_.moe_custos,
                               arena_v_.moe_x_fp16);
            checar("adapt_moe_rot_topk_fundido");

            lancar_experts_moe_m16<V_EQ>(fluxo, cam.moe_banco, arena_v_, checar);

            // Fusão pos-MoE + HC_combine + RMSNorm em (4, M) × 256 (layer 47 grava em hyper_t8_dev_ via banco2_)
            if (c == 0) {
                hipLaunchKernelGGL((hc_combinar_normar_pos_moe_lote_m16<V_EQ, 0>),
                                   dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0, fluxo,
                                   banco2_, arena_v_.moe_tabela, arena_v_.moe_y_slot, res_atual, arena_v_.hc_inject,
                                   res_prox, nullptr, nullptr);
                checar("adapt_pos_moe_L00");
                std::swap(res_atual, res_prox);
            } else if (c + 1 < int(dimensoes_modelo::CAMADAS)) {
                hipLaunchKernelGGL((hc_combinar_normar_pos_moe_lote_m16<V_EQ, 1>),
                                   dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0, fluxo,
                                   banco2_, arena_v_.moe_tabela, arena_v_.moe_y_slot, res_atual, arena_v_.hc_inject,
                                   res_prox, pesos_v_.camadas[size_t(c + 1)].hc_attn.norma, arena_v_.hc_norm);
                checar("adapt_pos_moe");
                std::swap(res_atual, res_prox);
            } else {
                hipLaunchKernelGGL((hc_combinar_normar_pos_moe_lote_m16<V_EQ, 2>),
                                   dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0, fluxo,
                                   banco2_, arena_v_.moe_tabela, arena_v_.moe_y_slot, res_atual, arena_v_.hc_inject,
                                   nullptr, pesos_v_.hc_final.norma, arena_v_.hc_norm);
                checar("adapt_pos_moe_final");
            }
        }

        if (parte == ParteVerifyT8::ABERTURA) return;

        // 4) Mixer HC final: down em VALU sem LDS, uma onda por linha e por grupo de quatro tokens (δ = 0 contra verify-m4), e up em VALU sem LDS
        hipLaunchKernelGGL((densa_hc_baixo_valu_lote_m16<V_EQ>), dim3(uint32_t(f3_qsahc::LOWRANK / LINHAS_GRUPO_HC_BAIXO)),
                           dim3(LINHAS_GRUPO_HC_BAIXO * V_EQ * 32), 0, fluxo,
                           pesos_v_.hc_final.down_peso, pesos_v_.hc_final.down_escala, arena_v_.hc_norm,
                           f3_qsahc::LOWRANK, nullptr, arena_v_.hc_silu);
        checar("adapt_hc_final_down");

        hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V_EQ>), dim3(blocos_hc_cima_valu_m16<V_EQ>()),
                           dim3(256), 0, fluxo, pesos_v_.hc_final.up_peso, pesos_v_.hc_final.up_escala,
                           arena_v_.hc_silu, arena_v_.hc_norm, arena_v_.hc_mix);
        checar("adapt_hc_final_up");

        // 5) Cabeça lm_head + argmax/amostragem + verificação MTP T = 8
        if (estocastico) {
            const uint64_t off = (arena_v_.bytes_usados + 255u) & ~uint64_t(255u);
            const uint64_t n_logits = uint64_t(ADAPT_T8) * uint64_t(dimensoes_modelo::VOCABULARIO);
            const uint64_t need = n_logits * (sizeof(float) + sizeof(uint32_t));
            float* logits_dev = (off + need <= arena_bytes_)
                ? reinterpret_cast<float*>(arena_base_ + off)
                : logits_stoch_own_dev_;
            hipLaunchKernelGGL((cabeca_faixa_wmma_lote_m16<V_EQ>), dim3(uint32_t(CABECA_FAIXAS_P4)), dim3(256),
                               0, fluxo, arena_v_.hc_mix, pesos_v_.lm_head_peso, pesos_v_.lm_head_escala,
                               logits_dev);
            checar("adapt_cabeca_faixa_wmma_stoch");

            megakernel::amostragem::lancar_sorteio<uint32_t(dimensoes_modelo::VOCABULARIO)>(
                logits_dev, linhas_sorteio_(), estado_sorteio_dev_, reinterpret_cast<uint32_t*>(logits_dev + n_logits), stoch_tokens_dev_,
                fluxo, checar);

            hipLaunchKernelGGL(consolidar_verificar_estocastico_adaptativo_b1, dim3(1u), dim3(32), 0, fluxo,
                               banco_v_, stoch_tokens_dev_);
            checar("adapt_consolidar_stoch_t8");
        } else {
            hipLaunchKernelGGL((cabeca_triagem_wmma_lote_m16<V_EQ>), dim3(CABECA_GRUPOS_WMMA), dim3(256), 0, fluxo,
                               pesos_v_.lm_head_plano->plano, pesos_v_.lm_head_plano->par, pesos_v_.lm_head_plano->colunas,
                               arena_v_.hc_mix, CABECA_Z_ALVO, linhas_sorteio_(), tri_cotas_dev_, tri_melhor_dev_,
                               arena_v_.cabeca_x_f16);
            checar("adapt_cabeca_triagem_wmma");

            hipLaunchKernelGGL((cabeca_refino_valu_lote_m16<V_EQ>), dim3(CABECA_GRUPOS), dim3(256), 0, fluxo,
                               pesos_v_.lm_head_peso, pesos_v_.lm_head_escala, arena_v_.cabeca_x_f16, linhas_sorteio_(),
                               tri_cotas_dev_, tri_melhor_dev_, tri_parcial_dev_, tri_ticket_dev_, tri_saida_dev_);
            checar("adapt_cabeca_refino_valu");

            hipLaunchKernelGGL(argmax_verificar_mtp_triagem_adaptativo_b1, dim3(1u), dim3(32), 0, fluxo,
                               banco_v_, tri_saida_dev_);
            checar("adapt_argmax_mtp_triagem");
        }

        // 6) Publicação imediata PLE (1..8) e cauda do anel GDN (se comprometidos >= 6) no mesmo grafo!
        hipLaunchKernelGGL(publicar_ple_adaptativo_b1, dim3(uint32_t(dimensoes_modelo::HC_LARGURA / 256)), dim3(256), 0, fluxo, banco_v_);
        checar("adapt_publicar_ple");

        // Junto da publicação PLE: as duas só leem `sai` e `ent`; uma grava ple_conv_estado e a outra, gdn_anel.
        exigir_hip_verify_m16(lancar_kernel_m16(OrdemM16::JUNTO, publicar_gdn_anel_adaptativo_b1,
                                                dim3(uint32_t(dimensoes_modelo::GDN_CANAIS_CONV / 256),
                                                     uint32_t(CAMADAS_GDN)),
                                                dim3(256), fluxo, banco_v_),
                              "adapt_publicar_gdn_anel");
    }

    /** Enfileira re-draft de R ∈ {1..7} linhas para a vaga usando os kernels de draft_m16.h (δ = 0). */
    template <int R>
    void lancar_redraft(hipStream_t fluxo, const float* hidden_gpu) {
        using namespace megakernel::lote_real_m16;
        auto b = banco_d_base_;
        b.vagas[0].redraft_argmax = ent_r_dev_->tokens;
        b.vagas[0].redraft_qsa_comp = ent_r_dev_->comprimentos;
        b.vagas[0].redraft_hyper = hidden_gpu;

        constexpr int MR = R;
        constexpr int R_DENSA = 2;
        auto blocos_densa = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 4 * R_DENSA;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        hipLaunchKernelGGL((draft_embedding_normar_lote_m16<1, R, -1>), dim3(uint32_t(MR)), dim3(128), 0, fluxo,
                           b, pesos_d_.embed_peso, pesos_d_.embed_escala, pesos_d_.pre_fc_norm_emb,
                           pesos_d_.pre_fc_norm_emb_f32, arena_d_.norm_emb);
        checar("adapt_rd_emb_norm");

        exigir_hip_draft_m16(lancar_kernel_m16(OrdemM16::JUNTO, draft_normar_hid_lote_m16<1, R, -1>, dim3(uint32_t(MR)),
                                               dim3(128), fluxo, b, pesos_d_.pre_fc_norm_hid,
                                               pesos_d_.pre_fc_norm_hid_f32, arena_d_.norm_hid),
                             "adapt_rd_norm_hid");

        enfileirar_fc_draft_m16<MR>(OrdemM16::DEPOIS, fluxo, arena_d_.norm_emb, pesos_d_.fc_emb_peso,
                                    pesos_d_.fc_emb_escala, pesos_d_.fc_emb_escala_e8m0, arena_d_.fc_emb);

        enfileirar_fc_draft_m16<MR * dimensoes_modelo::HC_RAMOS>(OrdemM16::JUNTO, fluxo, arena_d_.norm_hid,
                                                                 pesos_d_.fc_hid_peso, pesos_d_.fc_hid_escala,
                                                                 pesos_d_.fc_hid_escala_e8m0, arena_d_.fc_hid);

        hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, uint32_t(MR)), dim3(256), 0, fluxo,
                           arena_d_.fc_hid, arena_d_.fc_emb, arena_d_.residuo_a, pesos_d_.hc_attn.norma,
                           arena_d_.hc_norm);
        checar("adapt_rd_somar_norm");

        hipLaunchKernelGGL((draft_hc_baixo_wmma_s8_m16<MR>),
                           dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                           pesos_d_.hc_attn.down_peso, pesos_d_.hc_attn.down_escala, arena_d_.hc_norm,
                           dimensoes_modelo::HC_LINHAS_BAIXO, arena_d_.hc_inject, arena_d_.hc_silu);
        checar("adapt_rd_hc_down");

        hipLaunchKernelGGL((draft_hc_cima_wmma_m16<MR>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                           pesos_d_.hc_attn.up_peso, pesos_d_.hc_attn.up_escala, arena_d_.hc_silu, arena_d_.hc_norm,
                           arena_d_.hc_mix);
        checar("adapt_rd_hc_up");

        if (pesos_d_.mxfp4_densas) {
            if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                hipLaunchKernelGGL((draft_densa_w4a16_wmma_m16<MR, dimensoes_modelo::OCULTO, 8>),
                                   dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0,
                                   fluxo, reinterpret_cast<const uint8_t*>(pesos_d_.qsa_ent_peso),
                                   pesos_d_.qsa_ent_escala_e8m0, arena_d_.hc_mix,
                                   dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_d_.qsa_entrada);
                checar("adapt_rd_qsa_ent_w4a16");
            }
        } else {
            hipLaunchKernelGGL((draft_densa_w8a16_valu_m16<MR, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32>),
                               dim3(blocos_densa(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)), dim3(128), 0, fluxo,
                               pesos_d_.qsa_ent_peso, pesos_d_.qsa_ent_escala, arena_d_.hc_mix,
                               dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_d_.qsa_entrada,
                               static_cast<uint16_t*>(nullptr));
            checar("adapt_rd_qsa_ent");
        }

        constexpr uint32_t ITENS_QSA_PREP_AD_RD =
            uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
        hipLaunchKernelGGL((draft_qsa_preparar_lote_m16<1, R, -1>), dim3(ITENS_QSA_PREP_AD_RD, uint32_t(MR)), dim3(32), 0, fluxo,
                           b, pesos_d_.qsa_pesos, arena_d_.qsa_entrada, arena_d_.qsa_q, arena_d_.qsa_iq);
        checar("adapt_rd_qsa_prep");
    }

    /** Enfileira 1 passo especulativo do draft (M = 1) usando BancoVagasDraftM16<1> local (PASSO_LOCAL = 0). */
    template <bool GRAVAR_RES>
    void enfileirar_um_passo_draft(hipStream_t fluxo, const lote_real_m16::BancoVagasDraftM16<1>& b,
                                   float* res_prox_out) {
        using namespace megakernel::lote_real_m16;
        constexpr int M = 1;
        constexpr int R_DENSA = 2;
        auto blocos_densa = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 4 * R_DENSA;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        hipLaunchKernelGGL((draft_embedding_normar_lote_m16<1, 0, 0>), dim3(1u), dim3(128), 0, fluxo,
                           b, pesos_d_.embed_peso, pesos_d_.embed_escala, pesos_d_.pre_fc_norm_emb,
                           pesos_d_.pre_fc_norm_emb_f32, arena_d_.norm_emb);
        checar("adapt_d_emb_norm");

        // hyper_ent é arena_d_.fc_hid a partir do segundo passo: a norma o lê antes de a projeção gravar nele.
        exigir_hip_draft_m16(lancar_kernel_m16(OrdemM16::JUNTO, draft_normar_hid_lote_m16<1, 0, 0>, dim3(1u), dim3(128),
                                               fluxo, b, pesos_d_.pre_fc_norm_hid,
                                               pesos_d_.pre_fc_norm_hid_f32, arena_d_.norm_hid),
                             "adapt_d_norm_hid");

        enfileirar_fc_draft_m16<1>(OrdemM16::DEPOIS, fluxo, arena_d_.norm_emb, pesos_d_.fc_emb_peso,
                                   pesos_d_.fc_emb_escala, pesos_d_.fc_emb_escala_e8m0, arena_d_.fc_emb);

        enfileirar_fc_draft_m16<4>(OrdemM16::JUNTO, fluxo, arena_d_.norm_hid, pesos_d_.fc_hid_peso,
                                   pesos_d_.fc_hid_escala, pesos_d_.fc_hid_escala_e8m0, arena_d_.fc_hid);

        hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, 1u), dim3(256), 0, fluxo,
                           arena_d_.fc_hid, arena_d_.fc_emb, arena_d_.residuo_a, pesos_d_.hc_attn.norma,
                           arena_d_.hc_norm);
        checar("adapt_d_somar_norm");

        hipLaunchKernelGGL((draft_hc_baixo_wmma_s8_m16<M>),
                           dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                           pesos_d_.hc_attn.down_peso, pesos_d_.hc_attn.down_escala, arena_d_.hc_norm,
                           dimensoes_modelo::HC_LINHAS_BAIXO, arena_d_.hc_inject, arena_d_.hc_silu);
        checar("adapt_d_hc_down");

        hipLaunchKernelGGL((draft_hc_cima_wmma_m16<M>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                           pesos_d_.hc_attn.up_peso, pesos_d_.hc_attn.up_escala, arena_d_.hc_silu, arena_d_.hc_norm,
                           arena_d_.hc_mix);
        checar("adapt_d_hc_up");

        if (pesos_d_.mxfp4_densas) {
            if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                hipLaunchKernelGGL((draft_densa_w4a16_wmma_m16<M, dimensoes_modelo::OCULTO, 8>),
                                   dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0,
                                   fluxo, reinterpret_cast<const uint8_t*>(pesos_d_.qsa_ent_peso),
                                   pesos_d_.qsa_ent_escala_e8m0, arena_d_.hc_mix,
                                   dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_d_.qsa_entrada);
                checar("adapt_d_qsa_ent_w4a16");
            }
        } else {
            hipLaunchKernelGGL((draft_densa_w8a16_valu_m16<M, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32>),
                               dim3(blocos_densa(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)), dim3(128), 0, fluxo,
                               pesos_d_.qsa_ent_peso, pesos_d_.qsa_ent_escala, arena_d_.hc_mix,
                               dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_d_.qsa_entrada,
                               static_cast<uint16_t*>(nullptr));
            checar("adapt_d_qsa_ent");
        }

        constexpr uint32_t ITENS_QSA_PREP_AD =
            uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
        hipLaunchKernelGGL((draft_qsa_preparar_lote_m16<1, 0, 0>), dim3(ITENS_QSA_PREP_AD, 1u), dim3(32), 0, fluxo,
                           b, pesos_d_.qsa_pesos, arena_d_.qsa_entrada, arena_d_.qsa_q, arena_d_.qsa_iq);
        checar("adapt_d_qsa_prep");

        hipLaunchKernelGGL((draft_qsa_pontuar_lote_m16<1, 0>), dim3(40u, 1u), dim3(256), 0, fluxo,
                           b, arena_d_.qsa_iq, arena_d_.qsa_escores);
        checar("adapt_d_qsa_pontuar");

        hipLaunchKernelGGL((draft_qsa_selecionar_lote_m16<1, 0>), dim3(1u), dim3(32 * ONDAS_SELECAO_M16), 0, fluxo,
                           b, arena_d_.qsa_escores, arena_d_.qsa_ids, arena_d_.qsa_contagem);
        checar("adapt_d_qsa_sel");

        constexpr uint32_t BLOCOS_P = uint32_t((QSA_PARTES_DRAFT + f3_qsahc::ONDAS_ATENCAO - 1) / f3_qsahc::ONDAS_ATENCAO);
        if (b.vagas[0].qsa_k_escala != nullptr) {
            hipLaunchKernelGGL((draft_qsa_atender_lote_m16<1, true>), dim3(BLOCOS_P, uint32_t(f3_qsahc::CAB_KV), 1u),
                               dim3(128), 0, fluxo, b, arena_d_.qsa_q, arena_d_.qsa_ids, arena_d_.qsa_contagem,
                               arena_d_.qsa_parc_o, arena_d_.qsa_parc_ml);
        } else {
            hipLaunchKernelGGL((draft_qsa_atender_lote_m16<1, false>), dim3(BLOCOS_P, uint32_t(f3_qsahc::CAB_KV), 1u),
                               dim3(128), 0, fluxo, b, arena_d_.qsa_q, arena_d_.qsa_ids, arena_d_.qsa_contagem,
                               arena_d_.qsa_parc_o, arena_d_.qsa_parc_ml);
        }
        checar("adapt_d_qsa_atender");

        hipLaunchKernelGGL(qsa_combinar_lote_m16, dim3(uint32_t(f3_qsahc::CAB_Q / 4), 1u), dim3(128), 0, fluxo,
                           arena_d_.qsa_parc_o, arena_d_.qsa_parc_ml, arena_d_.qsa_contagem, arena_d_.qsa_entrada,
                           arena_d_.qsa_y);
        checar("adapt_d_qsa_comb");

        if (pesos_d_.mxfp4_densas) {
            if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                hipLaunchKernelGGL((draft_densa_w4a16_wmma_splitk4_m16<M, dimensoes_modelo::ATENCAO_DIM>),
                                   dim3(uint32_t((dimensoes_modelo::OCULTO + 15) / 16)), dim3(128), 0, fluxo,
                                   reinterpret_cast<const uint8_t*>(pesos_d_.qsa_sai_peso), pesos_d_.qsa_sai_escala_e8m0,
                                   arena_d_.qsa_y, dimensoes_modelo::OCULTO, arena_d_.qsa_o);
                checar("adapt_d_qsa_out_w4a16");
            }
        } else {
            hipLaunchKernelGGL((draft_densa_w8a16_valu_m16<M, dimensoes_modelo::ATENCAO_DIM, f3_qsahc::GEMV_F32>),
                               dim3(blocos_densa(dimensoes_modelo::OCULTO)), dim3(128), 0, fluxo,
                               pesos_d_.qsa_sai_peso, pesos_d_.qsa_sai_escala, arena_d_.qsa_y, dimensoes_modelo::OCULTO,
                               arena_d_.qsa_o, static_cast<uint16_t*>(nullptr));
            checar("adapt_d_qsa_out");
        }

        f3_qsahc::ParamHCNorma p_comb{};
        p_comb.x = arena_d_.residuo_a;
        p_comb.y_bloco = arena_d_.qsa_o;
        p_comb.inject = arena_d_.hc_inject;
        p_comb.x_saida = arena_d_.residuo_b;
        p_comb.w_norma = pesos_d_.hc_mlp.norma;
        p_comb.normado = arena_d_.hc_norm;
        hipLaunchKernelGGL((hc_normar_lote_m16<true>), dim3(4u, 1u), dim3(256), 0, fluxo, p_comb);
        checar("adapt_d_hc_mlp_comb");

        hipLaunchKernelGGL((draft_hc_baixo_wmma_s8_m16<M>),
                           dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                           pesos_d_.hc_mlp.down_peso, pesos_d_.hc_mlp.down_escala, arena_d_.hc_norm,
                           dimensoes_modelo::HC_LINHAS_BAIXO, arena_d_.hc_inject, arena_d_.hc_silu);
        checar("adapt_d_hc_mlp_down");

        hipLaunchKernelGGL((draft_hc_cima_wmma_m16<M>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                           pesos_d_.hc_mlp.up_peso, pesos_d_.hc_mlp.up_escala, arena_d_.hc_silu, arena_d_.hc_norm,
                           arena_d_.hc_mix);
        checar("adapt_d_hc_mlp_up");

        hipLaunchKernelGGL((draft_moe_rotear_topk_fundido_lote_m16<1>),
                           dim3(uint32_t(f3moe::N_EXPERTS / 8 + 1)), dim3(256), 0, fluxo,
                           arena_d_.hc_mix, pesos_d_.moe_router, pesos_d_.moe_shared_gate, arena_d_.moe_logits,
                           moe_ticket_dev_, arena_d_.moe_tabela);
        checar("adapt_d_moe_rot_topk_fundido");

        hipLaunchKernelGGL((draft_moe_gate_up_w8_lote_m16<1>), dim3(grupos_gate_up_draft_m16<1>()), dim3(128), 0, fluxo,
                           arena_d_.hc_mix, arena_d_.moe_tabela, pesos_d_.moe_gate_peso, pesos_d_.moe_gate_escala,
                           pesos_d_.moe_up_peso, pesos_d_.moe_up_escala, arena_d_.moe_h);
        checar("adapt_d_moe_gu");

        hipLaunchKernelGGL((draft_moe_down_w8_lote_m16<1>), dim3(grupos_down_draft_m16<1>()), dim3(128), 0, fluxo,
                           arena_d_.moe_tabela, arena_d_.moe_h, pesos_d_.moe_down_peso, pesos_d_.moe_down_escala,
                           arena_d_.moe_y_slot);
        checar("adapt_d_moe_down");

        hipLaunchKernelGGL((draft_hc_combinar_normar_pos_moe_m16<GRAVAR_RES>), dim3(uint32_t(f3_qsahc::HC), 1u),
                           dim3(256), 0, fluxo, arena_d_.moe_tabela, arena_d_.moe_y_slot, arena_d_.residuo_b,
                           arena_d_.hc_inject, res_prox_out, pesos_d_.hc_final.norma, arena_d_.hc_norm);
        checar("adapt_d_pos_moe");

        hipLaunchKernelGGL((draft_hc_baixo_wmma_s8_m16<M>),
                           dim3(uint32_t((f3_qsahc::LOWRANK + 15) / 16)), dim3(256), 0, fluxo,
                           pesos_d_.hc_final.down_peso, pesos_d_.hc_final.down_escala, arena_d_.hc_norm,
                           f3_qsahc::LOWRANK, nullptr, arena_d_.hc_silu);
        checar("adapt_d_hc_fin_down");

        hipLaunchKernelGGL((draft_hc_cima_wmma_m16<M>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                           pesos_d_.hc_final.up_peso, pesos_d_.hc_final.up_escala, arena_d_.hc_silu,
                           arena_d_.hc_norm, arena_d_.hc_mix);
        checar("adapt_d_hc_fin_up");

        enfileirar_base_cabeca_draft_m16<1>(
            OrdemM16::DEPOIS, fluxo, *pesos_d_.cabeca_base_mxfp4, triagem_d_, arena_d_.hc_mix, b.partes_podadas, arena_d_.argmax_val,
            arena_d_.argmax_idx, [&] {
                hipLaunchKernelGGL(draft_cabeca_converter_x_f16, dim3(1u), dim3(256), 0, fluxo,
                                   arena_d_.hc_mix, arena_d_.cabeca_x_f16);
                checar("adapt_d_cab_f16_cauda");
                hipLaunchKernelGGL((draft_cabeca_cauda_privada_lote_m16<1>), dim3(uint32_t(DRAFT_CAUDA_PARTES), 1u),
                                   dim3(128), 0, fluxo, b, arena_d_.cabeca_x_f16, arena_d_.argmax_val,
                                   arena_d_.argmax_idx);
                checar("adapt_d_cab_cauda");
            });

        hipLaunchKernelGGL((draft_argmax_final_lote_m16<1, 0>), dim3(1u), dim3(128), 0, fluxo,
                           b, arena_d_.argmax_val, arena_d_.argmax_idx);
        checar("adapt_d_argmax");
    }

    /**
     * Captura um hipGraphExec_t encadeando exatamente k passos especulativos.
     *
     * @param k quantidade de passos (um valor de QUANTIDADES_DRAFT)
     * @param g grafo capturado (saída)
     * @param ge executável instanciado (saída)
     * @return void
     * @throws std::runtime_error erro HIP na captura ou na instanciação
     * @llmdoc Captura num stream próprio não bloqueante, em modo ThreadLocal; em falha destrói o grafo parcial.
     */
    void capturar_draft_k(int k, hipGraph_t& g, hipGraphExec_t& ge) {
        hipStream_t cap = nullptr;
        bool em_captura = false;
        exigir_hip_draft_m16(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "adapt cap stream dk");
        try {
            exigir_hip_draft_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "adapt begin cap dk");
            em_captura = true;
            for (int p = 0; p < k; ++p) {
                auto b = banco_d_base_;
                b.vagas[0].argmax_ent = (p == 0) ? &ent_d_dev_->ancora : &ent_d_dev_->saidas_draft[p - 1];
                b.vagas[0].hyper_ent = (p == 0) ? hyper_ancora_d_dev_ : arena_d_.fc_hid;
                b.vagas[0].qsa_comp[0] = &ent_d_dev_->comp_draft[p];
                b.vagas[0].draft_saida[0] = &ent_d_dev_->saidas_draft[p];
                if (p + 1 < k) {
                    enfileirar_um_passo_draft<true>(cap, b, arena_d_.fc_hid);
                } else {
                    enfileirar_um_passo_draft<false>(cap, b, nullptr);
                }
            }
            em_captura = false;
            exigir_hip_draft_m16(hipStreamEndCapture(cap, &g), "adapt end cap dk");
            exigir_hip_draft_m16(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "adapt inst cap dk");
        } catch (...) {
            if (em_captura) {
                hipGraph_t parcial = nullptr;
                if (hipStreamEndCapture(cap, &parcial) == hipSuccess && parcial) {
                    (void)hipGraphDestroy(parcial);
                }
            }
            if (g) {
                (void)hipGraphDestroy(g);
                g = nullptr;
            }
            (void)hipStreamDestroy(cap);
            throw;
        }
        exigir_hip_draft_m16(hipStreamDestroy(cap), "adapt destroy stream dk");
    }

    /** Restaura tickets/limiares device após execução interrompida por exceção. */
    void garantir_triagem_limpa_() {
        if (moe_ticket_dev_) {
            exigir_hip_verify_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "adapt reset moe_ticket");
        }
        triagem_d_.limpar();
        if (tri_melhor_dev_) {
            std::array<int32_t, 2 * lote_real_m16::ADAPT_T8> vazio;
            vazio.fill(INT32_MIN);
            exigir_hip_verify_m16(hipMemcpy(tri_melhor_dev_, vazio.data(), sizeof(vazio), hipMemcpyHostToDevice),
                                  "adapt reset tri_melhor");
            if (tri_ticket_dev_) {
                exigir_hip_verify_m16(hipMemset(tri_ticket_dev_, 0, sizeof(unsigned int)), "adapt reset tri_ticket");
            }
        }
        tri_sujo_ = false;
    }

    /** Espera o fluxo nulo e libera grafos e todos os buffers próprios alocados pelo executor adaptativo. */
    void liberar_recursos_() noexcept {
        (void)hipStreamSynchronize(nullptr);
        auto destruir_grafo = [](hipGraph_t& g, hipGraphExec_t& ge) noexcept {
            if (ge) (void)hipGraphExecDestroy(ge);
            if (g) (void)hipGraphDestroy(g);
            ge = nullptr;
            g = nullptr;
        };
        destruir_grafo(grafo_v8_, grafo_v8_exec_);
        destruir_grafo(grafo_v8_stoch_, grafo_v8_stoch_exec_);
        for (size_t i = 0; i < QUANTIDADES_DRAFT.size(); ++i) destruir_grafo(grafos_dk_[i], grafos_dk_exec_[i]);
        if (ent_v_host_) { (void)hipHostFree(ent_v_host_); ent_v_host_ = nullptr; }
        if (sai_v_host_) { (void)hipHostFree(sai_v_host_); sai_v_host_ = nullptr; }
        if (ent_d_host_) { (void)hipHostFree(ent_d_host_); ent_d_host_ = nullptr; }
        if (ent_r_host_) { (void)hipHostFree(ent_r_host_); ent_r_host_ = nullptr; }
        if (ent_v_dev_) { (void)hipFree(ent_v_dev_); ent_v_dev_ = nullptr; }
        if (sai_v_dev_) { (void)hipFree(sai_v_dev_); sai_v_dev_ = nullptr; }
        if (ids_engram_dev_) { (void)hipFree(ids_engram_dev_); ids_engram_dev_ = nullptr; }
        if (ple_ent_t8_dev_) { (void)hipFree(ple_ent_t8_dev_); ple_ent_t8_dev_ = nullptr; }
        if (hyper_t8_dev_) { (void)hipFree(hyper_t8_dev_); hyper_t8_dev_ = nullptr; }
        if (gdn_cauda_dev_) { (void)hipFree(gdn_cauda_dev_); gdn_cauda_dev_ = nullptr; }
        if (ent_d_dev_) { (void)hipFree(ent_d_dev_); ent_d_dev_ = nullptr; }
        if (ent_r_dev_) { (void)hipFree(ent_r_dev_); ent_r_dev_ = nullptr; }
        if (hyper_ancora_d_dev_) { (void)hipFree(hyper_ancora_d_dev_); hyper_ancora_d_dev_ = nullptr; }
        if (moe_ticket_dev_) { (void)hipFree(moe_ticket_dev_); moe_ticket_dev_ = nullptr; }
        if (tri_cotas_dev_) { (void)hipFree(tri_cotas_dev_); tri_cotas_dev_ = nullptr; }
        if (tri_melhor_dev_) { (void)hipFree(tri_melhor_dev_); tri_melhor_dev_ = nullptr; }
        if (tri_parcial_dev_) { (void)hipFree(tri_parcial_dev_); tri_parcial_dev_ = nullptr; }
        if (tri_ticket_dev_) { (void)hipFree(tri_ticket_dev_); tri_ticket_dev_ = nullptr; }
        if (tri_saida_dev_) { (void)hipFree(tri_saida_dev_); tri_saida_dev_ = nullptr; }
        if (param_amostragem_dev_) { (void)hipFree(param_amostragem_dev_); param_amostragem_dev_ = nullptr; }
        if (stoch_tokens_dev_) { (void)hipFree(stoch_tokens_dev_); stoch_tokens_dev_ = nullptr; }
        if (estado_sorteio_dev_) { (void)hipFree(estado_sorteio_dev_); estado_sorteio_dev_ = nullptr; }
        if (logits_stoch_own_dev_) { (void)hipFree(logits_stoch_own_dev_); logits_stoch_own_dev_ = nullptr; }
    }

    PesosModeloVerifyM16 pesos_v_;
    PesosModeloDraftM16 pesos_d_;
    lote_real_m16::BancoVagasDraftM16<1> banco_d_base_;
    const engram::TabelaPLE& tabela_engram_;
    engram::NivelQuente& quente_engram_;
    int64_t eos_ = 0;
    uint64_t arena_base_ = 0;
    uint64_t arena_bytes_ = 0;
    lote_real_m16::ArenaVerifyM16 arena_v_;
    lote_real_m16::ArenaDraftM16 arena_d_;
    lote_real_m16::BancoAdaptativoB1 banco_v_{};
    lote_real_m16::BancoVagasVerifyM16<2> banco2_{};

    lote_real_m16::EntradasVerifyAdaptativoB1* ent_v_dev_ = nullptr;
    lote_real_m16::SaidasVerifyAdaptativoB1* sai_v_dev_ = nullptr;
    int64_t* ids_engram_dev_ = nullptr;
    float* ple_ent_t8_dev_ = nullptr;
    float* hyper_t8_dev_ = nullptr;
    float* gdn_cauda_dev_ = nullptr;
    EntradasDraftAdaptativoB1* ent_d_dev_ = nullptr;
    EntradasRedraftAdaptativoB1* ent_r_dev_ = nullptr;
    float* hyper_ancora_d_dev_ = nullptr;
    unsigned int* moe_ticket_dev_ = nullptr;

    TriagemDraftHIP triagem_d_;            ///< base da cabeça podada nos passos especulativos
    float* tri_cotas_dev_ = nullptr;       ///< [CABECA_UNIDADES][8] maior cota de cada par de linhas
    long long* tri_melhor_dev_ = nullptr;  ///< [8] linha de maior estimativa; vazia = `INT32_MIN` nas duas metades
    f3s::ResultadoCabeca* tri_parcial_dev_ = nullptr;
    unsigned int* tri_ticket_dev_ = nullptr;
    f3s::ResultadoCabeca* tri_saida_dev_ = nullptr;
    bool tri_sujo_ = false;

    lote_real_m16::EntradasVerifyAdaptativoB1* ent_v_host_ = nullptr;
    lote_real_m16::SaidasVerifyAdaptativoB1* sai_v_host_ = nullptr;
    EntradasDraftAdaptativoB1* ent_d_host_ = nullptr;
    EntradasRedraftAdaptativoB1* ent_r_host_ = nullptr;  ///< [0] re-draft avulso, [1] re-draft interno do verify
    bool pendente_ = false;  ///< o re-draft interno e a cópia da âncora do último verify ainda não foram esperados

    hipGraph_t grafo_v8_ = nullptr;
    hipGraphExec_t grafo_v8_exec_ = nullptr;
    hipGraph_t grafo_v8_stoch_ = nullptr;
    hipGraphExec_t grafo_v8_stoch_exec_ = nullptr;
    megakernel::amostragem::ParamAmostragemDev* param_amostragem_dev_ = nullptr;
    megakernel::amostragem::ParamAmostragemDev param_na_gpu_{};  ///< cópia do que está em `param_amostragem_dev_`
    int32_t* stoch_tokens_dev_ = nullptr;
    megakernel::amostragem::EstadoSorteio* estado_sorteio_dev_ = nullptr;  ///< [8] redução do sorteio, zerada entre passos
    float* logits_stoch_own_dev_ = nullptr;
    hipGraph_t grafos_dk_[QUANTIDADES_DRAFT.size()] = {};
    hipGraphExec_t grafos_dk_exec_[QUANTIDADES_DRAFT.size()] = {};
    uint16_t* taps_dflash2_dev_ = nullptr;
};

}  // namespace megakernel::host_win
