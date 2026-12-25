/**
 * Executor dedicado HIP + hipGraph_t para o draft MTP unido (com ou sem re-draft R ∈ {0, 1, 2, 3}) em lote real
 * V ∈ {1, 2, 3, 4}. Não é δ = 0 entre composições: o
 * fc_hidden troca de kernel com o número de linhas (enfileirar_fc_draft_m16); no ExecutorDraftLoteHIP as projeções HC rodam
 * em VALU sem LDS em d1..d3 e no re-draft fundido (HC_up em WMMA no Qwen4, LOWRANK = 256), enquanto no ExecutorRedraftAvulsoHIP (V = 1) o HC usa VALU sem LDS em R == 1 (HC_up WMMA no Qwen4) e WMMA em
 * R >= 2 (e no ExecutorAdaptativoB1HIP usa WMMA em todo R). Muda só a proposta do draft e a taxa de aceite; a saída é
 * o argmax do alvo, conferido no verify.
 *
 * Responsabilidades:
 * - resolver todos os pesos compartilhados da camada única MTP (embedding, pre_fc_norm, fc_embedding/hidden, HC
 *   attn/mlp/final, QSA, MoE W8A16) a partir do manifesto B1 `draft-passo-m1x3-podada`;
 * - resolver os ponteiros de entrada, caches QSA, cabeça podada e saída de cada vaga ativa (BancoVagasDraftM16<V>);
 * - fatiar a ArenaDraftM16 dentro da ArenaM8B já residente (0 B de VRAM extra);
 * - capturar a cadeia completa (re-draft opcional R·V + 3 passos especulativos d1..d3 em V vagas com leitura única de
 *   pesos e cabeça podada) em um único hipGraphExec_t na subida;
 * - implementar ExecutorServe (incluindo enfileirar_execucao_com_entradas_n) para plugagem direta nos conjuntos J4 e
 *   subconjuntos J2/J3 do CoordenadorLote.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por mk395_host.cpp (unidade HIP do motor). Cada peso e cada linha da cabeça podada é lido uma
 *   vez para todas as vagas do lote.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "modo_serve.h"
#include "estado_vaga_qwen_hip.h"
#include "executor_verify_m16_hip.h"
#include "../native/gfx1151/lote_real_m16/draft_m16.h"
#include "../native/gfx1151/lote_real_m16/draft_mxfp4_m16.h"
#include "../native/gfx1151/lote_real_m16/lancamento_m16.h"

namespace megakernel::host_win {

/**
 * Base da cabeça podada do draft, quantizada na GPU uma única vez em MXFP4 ladrilhado N16×K32.
 *
 * @llmdoc Compartilhada por std::shared_ptr entre todos os executores de draft/redraft da sessão (~89 MB em 65.536
 *   linhas). As linhas vêm direto da lm_head INT8 completa do alvo, pela seleção fixa do pacote.
 */
struct BaseCabecaDraftMXFP4HIP {
    uint8_t* peso_mx = nullptr;     ///< ladrilhos [OCULTO/32][16][16 B] a cada PASSO_LADRILHO_CABECA bytes
    uint8_t* escala_mx = nullptr;   ///< E8M0_DENSA [n_base/16][OCULTO/32][16 B]
    int32_t* mapa_mx = nullptr;     ///< IDs originais I32 [n_base]
    int32_t n_base = 0;             ///< linhas da seleção (DRAFT_PODADA_BASE)
    std::shared_ptr<PlanosDaCabecaHIP> plano;  ///< planos da triagem das mesmas linhas

    BaseCabecaDraftMXFP4HIP() = default;
    BaseCabecaDraftMXFP4HIP(const BaseCabecaDraftMXFP4HIP&) = delete;
    BaseCabecaDraftMXFP4HIP& operator=(const BaseCabecaDraftMXFP4HIP&) = delete;

    /** Libera os três buffers da base MXFP4 da cabeça podada. */
    ~BaseCabecaDraftMXFP4HIP() {
        if (mapa_mx) (void)hipFree(mapa_mx);
        if (escala_mx) (void)hipFree(escala_mx);
        if (peso_mx) (void)hipFree(peso_mx);
    }
};

/**
 * Estado da triagem da base da cabeça podada de um executor: cotas, linha de maior estimativa por vaga e contador do refino.
 *
 * @llmdoc Os passos do mesmo grafo usam o estado em sequência, e o refino de cada um o devolve vazio.
 */
struct TriagemDraftHIP {
    float* cotas = nullptr;        ///< [DRAFT_PODADA_BASE / CABECA_LINHAS_COTA][V]
    long long* melhor = nullptr;   ///< [2][VAGAS_MAXIMAS], a final e a do sinal; vazio = INT32_MIN nas duas metades
    unsigned int* ticket = nullptr;

    TriagemDraftHIP() = default;
    TriagemDraftHIP(const TriagemDraftHIP&) = delete;
    TriagemDraftHIP& operator=(const TriagemDraftHIP&) = delete;

    /** Libera os três buffers. */
    ~TriagemDraftHIP() {
        if (ticket) (void)hipFree(ticket);
        if (melhor) (void)hipFree(melhor);
        if (cotas) (void)hipFree(cotas);
    }

    /**
     * Aloca o estado e o deixa vazio.
     *
     * @param vagas tokens de cada lançamento (1..VAGAS_MAXIMAS)
     * @return void
     * @throws std::runtime_error erro HIP de alocação ou cópia
     */
    void alocar(int vagas) {
        auto pegar = [](void** p, size_t bytes, const char* nome) {
            const hipError_t err = hipMalloc(p, bytes);
            if (err != hipSuccess) throw std::runtime_error(std::string("draft M16 (") + nome + "): " + hipGetErrorString(err));
        };
        pegar(reinterpret_cast<void**>(&cotas),
              size_t(lote_real_m16::DRAFT_PODADA_BASE / lote_real_m16::CABECA_LINHAS_COTA) * size_t(vagas) * sizeof(float),
              "alloc head triage bounds");
        pegar(reinterpret_cast<void**>(&melhor), size_t(2 * lote_real_m16::VAGAS_MAXIMAS) * sizeof(long long), "alloc head triage best rows");
        pegar(reinterpret_cast<void**>(&ticket), sizeof(unsigned int), "alloc head triage ticket");
        limpar();
    }

    /**
     * Volta ao estado vazio, na alocação e depois de uma execução interrompida.
     *
     * @return void
     * @throws std::runtime_error erro HIP de cópia
     */
    void limpar() {
        std::array<int32_t, 4 * lote_real_m16::VAGAS_MAXIMAS> vazio;
        vazio.fill(INT32_MIN);
        hipError_t err = hipMemcpy(melhor, vazio.data(), sizeof(vazio), hipMemcpyHostToDevice);
        if (err == hipSuccess) err = hipMemset(ticket, 0, sizeof(unsigned int));
        if (err != hipSuccess) throw std::runtime_error(std::string("draft M16 (reset head triage): ") + hipGetErrorString(err));
    }
};

/** Pesos imutáveis compartilhados da camada única do draft MTP. */
struct PesosModeloDraftM16 {
    bool mxfp4_densas = false;                ///< FC e QSA (entrada+o_proj) do MTP em MXFP4 (Flash-Next no --fast)
    const int8_t* embed_peso;
    const float* embed_escala;
    const void* pre_fc_norm_emb;
    bool pre_fc_norm_emb_f32;
    const void* pre_fc_norm_hid;
    bool pre_fc_norm_hid_f32;
    const uint8_t* fc_emb_peso;
    const float* fc_emb_escala;
    const uint8_t* fc_emb_escala_e8m0 = nullptr;
    const uint8_t* fc_hid_peso;
    const float* fc_hid_escala;
    const uint8_t* fc_hid_escala_e8m0 = nullptr;
    PesosHCVerifyM16 hc_attn;
    PesosHCVerifyM16 hc_mlp;
    PesosHCVerifyM16 hc_final;
    const int8_t* qsa_ent_peso;
    const float* qsa_ent_escala;
    const uint8_t* qsa_ent_escala_e8m0 = nullptr;
    const int8_t* qsa_sai_peso;
    const float* qsa_sai_escala;
    const uint8_t* qsa_sai_escala_e8m0 = nullptr;
    f3_qsahc::ParamPreparar qsa_pesos;
    const uint16_t* moe_router;
    const uint16_t* moe_shared_gate;
    const int8_t* moe_gate_peso;
    const float* moe_gate_escala;
    const int8_t* moe_up_peso;
    const float* moe_up_escala;
    const int8_t* moe_down_peso;
    const float* moe_down_escala;
    std::shared_ptr<BaseCabecaDraftMXFP4HIP> cabeca_base_mxfp4;  ///< base MXFP4 da cabeça podada
};

/**
 * Converte erro HIP em exceção explícita com contexto do draft M16.
 *
 * @param err código retornado pela API HIP
 * @param contexto descrição curta da chamada
 * @return void
 * @throws std::runtime_error quando err != hipSuccess
 */
inline void exigir_hip_draft_m16(hipError_t err, const char* contexto) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string("draft M16 (") + contexto + "): " + hipGetErrorString(err));
}

/**
 * Constrói na GPU a base MXFP4 N16×K32 da cabeça podada do draft a partir da lm_head INT8 completa do alvo.
 *
 * @param cabeca_peso peso INT8 [VOCABULARIO][OCULTO] residente
 * @param cabeca_escala escala F32 [VOCABULARIO] residente
 * @param selecao IDs da base em ordem crescente (DRAFT_PODADA_BASE linhas)
 * @return std::shared_ptr<BaseCabecaDraftMXFP4HIP> base quantizada pronta na GPU
 * @throws std::runtime_error parâmetros inválidos ou erro HIP
 * @llmdoc Roda uma única vez na subida, com os planos da triagem das mesmas linhas. O mapa de IDs é também o índice das linhas na lm_head.
 */
inline std::shared_ptr<BaseCabecaDraftMXFP4HIP> construir_base_cabeca_draft_mxfp4(
    const uint8_t* cabeca_peso, const float* cabeca_escala, const std::vector<int32_t>& selecao) {
    if (!cabeca_peso || !cabeca_escala || selecao.size() != size_t(lote_real_m16::DRAFT_PODADA_BASE))
        throw std::runtime_error("draft M16: invalid head or selection for the MXFP4 quantization");
    auto res = std::make_shared<BaseCabecaDraftMXFP4HIP>();
    const int32_t n_base = lote_real_m16::DRAFT_PODADA_BASE;
    res->n_base = n_base;

    const size_t bytes_w = size_t(n_base / 16) * lote_real_m16::PASSO_LADRILHO_CABECA;
    const size_t bytes_e = size_t(n_base) * size_t(dimensoes_modelo::OCULTO / 32);
    const size_t bytes_m = size_t(n_base) * sizeof(int32_t);
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&res->peso_mx), bytes_w), "allocate cabeca_draft peso_mx");
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&res->escala_mx), bytes_e), "allocate cabeca_draft escala_mx");
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&res->mapa_mx), bytes_m), "allocate cabeca_draft mapa_mx");
    exigir_hip_draft_m16(hipMemcpy(res->mapa_mx, selecao.data(), bytes_m, hipMemcpyHostToDevice),
                         "subir cabeca_draft mapa_mx H2D");
    hipLaunchKernelGGL(lote_real_m16::quantizar_cabeca_draft_mxfp4_n16, dim3(uint32_t(n_base / 16)), dim3(256), 0,
                       nullptr, cabeca_peso, cabeca_escala, res->mapa_mx, n_base, res->peso_mx, res->escala_mx);
    exigir_hip_draft_m16(hipGetLastError(), "quantizar_cabeca_draft_mxfp4_n16");
    exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "sincronizar quantizar_cabeca_draft_mxfp4");
    res->plano = PlanosDaCabecaHIP::construir(lote_real_m16::LinhasMXFP4M16{res->peso_mx, res->escala_mx}, size_t(n_base),
                                             propriedades_modelo::ColunasExatasCabeca<dimensoes_modelo::MODELO_ID>::LISTA);
    const size_t bytes_p = lote_real_m16::bytes_plano_cabeca<1>(size_t(n_base)) + lote_real_m16::bytes_plano_cabeca<2>(size_t(n_base)) +
                           2u * lote_real_m16::bytes_par_dois_bits(size_t(n_base));
    std::printf("serve draft_cabeca_mxfp4=yes rows=%d weight_mb=%.2f triage_mb=%.2f\n",
                n_base, double(bytes_w + bytes_e) / (1024.0 * 1024.0), double(bytes_p) / (1024.0 * 1024.0));
    std::fflush(stdout);
    return res;
}

/**
 * Resolve todos os pesos imutáveis da camada MTP a partir do manifesto B1 `draft-passo-m1x3-podada`.
 *
 * @param ls ligações do manifesto B1 `draft-passo-m1x3-podada`
 * @param end endereços de dispositivo vinculados (mesma ordem de ls)
 * @param plano Plano da sessão: diz se FC e QSA do MTP estão em MXFP4
 * @param cabeca_peso lm_head INT8 completa do alvo
 * @param cabeca_escala escalas F32 da lm_head
 * @param selecao IDs crescentes da base da cabeça podada
 * @return PesosModeloDraftM16 ponteiros validados
 * @throws std::runtime_error buffer ausente, tipo incompatível ou endereço nulo
 * @llmdoc Quantiza a base da cabeça podada uma única vez, na subida.
 */
inline PesosModeloDraftM16 resolver_pesos_draft_m16(const std::vector<Ligacao>& ls,
                                                    const std::vector<uint64_t>& end,
                                                    const Plano& plano,
                                                    const uint8_t* cabeca_peso,
                                                    const float* cabeca_escala,
                                                    const std::vector<int32_t>& selecao) {
    if (ls.size() != end.size()) throw std::runtime_error("draft M16: B1 manifest and addresses differ");
    std::map<std::string, uint32_t> idx;
    for (size_t i = 0; i < ls.size(); ++i) idx.emplace(ls[i].nome, uint32_t(i));

    auto ptr = [&](const std::string& nome, uint32_t tipo_esp, uint64_t elem_esp = 0) -> uint64_t {
        const auto it = idx.find(nome);
        if (it == idx.end()) throw std::runtime_error("draft M16: weight missing in the B1 manifest: " + nome);
        const auto& l = ls[it->second];
        const uint64_t e = end[it->second];
        if (!e || l.tipo != tipo_esp || (elem_esp && l.elementos != elem_esp))
            throw std::runtime_error("draft M16: weight outside the contract: " + nome);
        return e;
    };
    auto ptr_norma_flex = [&](const std::string& nome, uint64_t elem_esp, bool& eh_f32) -> uint64_t {
        const auto it = idx.find(nome);
        if (it == idx.end()) throw std::runtime_error("draft M16: norm missing in the B1 manifest: " + nome);
        const auto& l = ls[it->second];
        const uint64_t e = end[it->second];
        if (!e || (l.tipo != 2u && l.tipo != 1u) || l.elementos != elem_esp)
            throw std::runtime_error("draft M16: norm outside the contract: " + nome);
        eh_f32 = (l.tipo == 1u);
        return e;
    };
    auto hc = [&](const std::string& base, uint64_t linhas_baixo) -> PesosHCVerifyM16 {
        PesosHCVerifyM16 h{};
        h.norma = reinterpret_cast<const float*>(ptr(base + ".norma_hc", 1u, dimensoes_modelo::HC_LARGURA));
        h.down_peso = reinterpret_cast<const int8_t*>(
            ptr(base + ".hc_down.peso", 3u, linhas_baixo * dimensoes_modelo::HC_LARGURA));
        h.down_escala = reinterpret_cast<const float*>(ptr(base + ".hc_down.escala", 1u, linhas_baixo));
        h.up_peso = reinterpret_cast<const int8_t*>(
            ptr(base + ".hc_up.peso", 3u, dimensoes_modelo::HC_LARGURA * f3_qsahc::LOWRANK));
        h.up_escala = reinterpret_cast<const float*>(ptr(base + ".hc_up.escala", 1u, dimensoes_modelo::HC_LARGURA));
        return h;
    };

    PesosModeloDraftM16 p{};
    p.mxfp4_densas = propriedades_modelo::ENTRADAS_MXFP4 && plano.gdn_mxfp4_modo != 0;
    p.embed_peso = reinterpret_cast<const int8_t*>(
        ptr("global.embed_tokens.peso", 3u, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO));
    p.embed_escala = reinterpret_cast<const float*>(
        ptr("global.embed_tokens.escala", 1u, dimensoes_modelo::VOCABULARIO));
    p.pre_fc_norm_emb = reinterpret_cast<const void*>(
        ptr_norma_flex("mtp.pre_fc_norm_embedding", dimensoes_modelo::OCULTO, p.pre_fc_norm_emb_f32));
    p.pre_fc_norm_hid = reinterpret_cast<const void*>(
        ptr_norma_flex("mtp.pre_fc_norm_hidden", dimensoes_modelo::HC_LARGURA, p.pre_fc_norm_hid_f32));
    if (p.mxfp4_densas) {
        p.fc_emb_peso = reinterpret_cast<const uint8_t*>(
            ptr("mtp.fc_embedding.peso", 3u, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::OCULTO / 2u)));
        p.fc_emb_escala_e8m0 = reinterpret_cast<const uint8_t*>(
            ptr("mtp.fc_embedding.escala", 3u, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::OCULTO / 32u)));
        p.fc_hid_peso = reinterpret_cast<const uint8_t*>(
            ptr("mtp.fc_hidden.peso", 3u, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::OCULTO / 2u)));
        p.fc_hid_escala_e8m0 = reinterpret_cast<const uint8_t*>(
            ptr("mtp.fc_hidden.escala", 3u, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::OCULTO / 32u)));
    } else {
        p.fc_emb_peso = reinterpret_cast<const uint8_t*>(
            ptr("mtp.fc_embedding.peso", 3u, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::OCULTO));
        p.fc_emb_escala = reinterpret_cast<const float*>(ptr("mtp.fc_embedding.escala", 1u, dimensoes_modelo::OCULTO));
        p.fc_hid_peso = reinterpret_cast<const uint8_t*>(
            ptr("mtp.fc_hidden.peso", 3u, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::OCULTO));
        p.fc_hid_escala = reinterpret_cast<const float*>(ptr("mtp.fc_hidden.escala", 1u, dimensoes_modelo::OCULTO));
    }
    p.hc_attn = hc("mtp.hc_attn", dimensoes_modelo::HC_LINHAS_BAIXO);
    p.hc_mlp = hc("mtp.hc_mlp", dimensoes_modelo::HC_LINHAS_BAIXO);
    p.hc_final = hc("mtp.hc_final", f3_qsahc::LOWRANK);

    if (p.mxfp4_densas) {
        p.qsa_ent_peso = reinterpret_cast<const int8_t*>(
            ptr("mtp.qsa.entrada.peso", 3u,
                uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) * (dimensoes_modelo::OCULTO / 2u)));
        p.qsa_ent_escala_e8m0 = reinterpret_cast<const uint8_t*>(
            ptr("mtp.qsa.entrada.escala", 3u,
                uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) * (dimensoes_modelo::OCULTO / 32u)));
        p.qsa_sai_peso = reinterpret_cast<const int8_t*>(
            ptr("mtp.qsa.o_proj.peso", 3u,
                uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::ATENCAO_DIM / 2u)));
        p.qsa_sai_escala_e8m0 = reinterpret_cast<const uint8_t*>(
            ptr("mtp.qsa.o_proj.escala", 3u,
                uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::ATENCAO_DIM / 32u)));
    } else {
        p.qsa_ent_peso = reinterpret_cast<const int8_t*>(
            ptr("mtp.qsa.entrada.peso", 3u, uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) * dimensoes_modelo::OCULTO));
        p.qsa_ent_escala = reinterpret_cast<const float*>(
            ptr("mtp.qsa.entrada.escala", 1u, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA));
        p.qsa_sai_peso = reinterpret_cast<const int8_t*>(
            ptr("mtp.qsa.o_proj.peso", 3u, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::ATENCAO_DIM));
        p.qsa_sai_escala = reinterpret_cast<const float*>(ptr("mtp.qsa.o_proj.escala", 1u, dimensoes_modelo::OCULTO));
    }
    p.qsa_pesos = {};
    p.qsa_pesos.w_qnorm = reinterpret_cast<const float*>(ptr("mtp.qsa.q_norm", 1u, f3_qsahc::DIM));
    p.qsa_pesos.w_knorm = reinterpret_cast<const float*>(ptr("mtp.qsa.k_norm", 1u, f3_qsahc::DIM));
    p.qsa_pesos.w_iqnorm = reinterpret_cast<const float*>(ptr("mtp.qsa.iq_norm", 1u, f3_qsahc::DIM_IDX));
    p.qsa_pesos.w_iknorm = reinterpret_cast<const float*>(ptr("mtp.qsa.ik_norm", 1u, f3_qsahc::DIM_IDX));
    p.qsa_pesos.frequencias = reinterpret_cast<const float*>(ptr("mtp.qsa.freq", 1u, 32u));

    const uint64_t n_exp = uint64_t(f3moe::N_EXPERTS + 1);
    const uint64_t banco_w = n_exp * f3moe::INTER * f3moe::OCULTO;
    p.moe_router = reinterpret_cast<const uint16_t*>(
        ptr("mtp.moe.router", 2u, uint64_t(f3moe::N_EXPERTS) * f3moe::OCULTO));
    p.moe_shared_gate = reinterpret_cast<const uint16_t*>(ptr("mtp.moe.shared_gate", 2u, f3moe::OCULTO));
    p.moe_gate_peso = reinterpret_cast<const int8_t*>(ptr("mtp.moe.gate.peso", 3u, banco_w));
    p.moe_gate_escala = reinterpret_cast<const float*>(ptr("mtp.moe.gate.escala", 1u, n_exp * f3moe::INTER));
    p.moe_up_peso = reinterpret_cast<const int8_t*>(ptr("mtp.moe.up.peso", 3u, banco_w));
    p.moe_up_escala = reinterpret_cast<const float*>(ptr("mtp.moe.up.escala", 1u, n_exp * f3moe::INTER));
    p.moe_down_peso = reinterpret_cast<const int8_t*>(ptr("mtp.moe.down.peso", 3u, banco_w));
    p.moe_down_escala = reinterpret_cast<const float*>(ptr("mtp.moe.down.escala", 1u, n_exp * f3moe::OCULTO));

    p.cabeca_base_mxfp4 = construir_base_cabeca_draft_mxfp4(cabeca_peso, cabeca_escala, selecao);
    return p;
}

/**
 * Resolve os ponteiros privados de uma vaga para `draft-passo-m1x3-podada` (R = 0) ou `-r{1,2,3}` (R = 1..3).
 *
 * @tparam R linhas de re-draft (0..3)
 * @param ls ligações do manifesto B1 da forma desta vaga
 * @param end endereços de dispositivo vinculados da vaga (mesma ordem de ls)
 * @param paginas_pool_fp8 páginas do pool FP8 (0 = BF16)
 * @return lote_real_m16::PonteirosVagaDraftM16 ponteiros validados
 * @throws std::runtime_error ligação ausente, tipo/tamanho divergente ou cabeça podada ausente
 */
template <int R>
inline lote_real_m16::PonteirosVagaDraftM16 resolver_vaga_draft_m16(const std::vector<Ligacao>& ls,
                                                                    const std::vector<uint64_t>& end,
                                                                    uint32_t paginas_pool_fp8) {
    if (ls.size() != end.size()) throw std::runtime_error("draft M16: slot manifest and addresses differ");
    std::map<std::string, uint32_t> idx;
    for (size_t i = 0; i < ls.size(); ++i) idx.emplace(ls[i].nome, uint32_t(i));

    auto ptr = [&](const std::string& nome, uint32_t tipo_esp, uint64_t elem_esp = 0) -> uint64_t {
        const auto it = idx.find(nome);
        if (it == idx.end()) throw std::runtime_error("draft M16: missing slot binding: " + nome);
        const auto& l = ls[it->second];
        const uint64_t e = end[it->second];
        if (!e || l.tipo != tipo_esp || (elem_esp && l.elementos != elem_esp))
            throw std::runtime_error("draft M16: slot binding outside the contract: " + nome);
        return e;
    };

    const uint64_t off_esc_fp8 =
        paginas_pool_fp8 ? f3_qsahc::kv_fp8_offset_escala_banco(paginas_pool_fp8) : 0ull;

    lote_real_m16::PonteirosVagaDraftM16 v{};
    v.argmax_ent = reinterpret_cast<const int32_t*>(ptr("global.argmax", 4u, 1u));
    v.hyper_ent = reinterpret_cast<const float*>(
        ptr("global.hyper_connection_mixer.hyper_input", 1u, dimensoes_modelo::HC_LARGURA));
    v.qsa_tabela = reinterpret_cast<const int32_t*>(ptr("global.qsa.tabela", 4u));
    for (int d = 0; d < lote_real_m16::DRAFT_PASSOS_MTP; ++d) {
        const std::string pref = "global.draft.d" + std::to_string(d + 1);
        v.qsa_comp[d] = reinterpret_cast<const int32_t*>(ptr(pref + ".qsa.comprimentos", 4u, 1u));
        v.draft_saida[d] = reinterpret_cast<int32_t*>(ptr(pref, 4u, 1u));
    }
    const uint64_t end_k = ptr("mtp.self_attn.w8a16.k_cache", 2u);
    const uint64_t end_v = ptr("mtp.self_attn.w8a16.v_cache", 2u);
    v.qsa_k_cache = reinterpret_cast<uint16_t*>(end_k);
    v.qsa_v_cache = reinterpret_cast<uint16_t*>(end_v);
    v.qsa_k_escala = paginas_pool_fp8 ? reinterpret_cast<float*>(end_k + off_esc_fp8) : nullptr;
    v.qsa_v_escala = paginas_pool_fp8 ? reinterpret_cast<float*>(end_v + off_esc_fp8) : nullptr;
    v.qsa_raw_cache = reinterpret_cast<uint16_t*>(ptr("mtp.self_attn.w8a16.raw_key_cache", 2u));
    v.qsa_comp_cache = reinterpret_cast<uint16_t*>(ptr("mtp.self_attn.w8a16.compressed_key_cache", 2u));
    constexpr uint64_t N_CAUDA = uint64_t(lote_real_m16::DRAFT_PODADA_CAUDA);
    v.cabeca_cauda_peso = reinterpret_cast<const uint8_t*>(
        ptr("global.draft.cabeca_podada.peso", 3u, N_CAUDA * dimensoes_modelo::OCULTO));
    v.cabeca_cauda_escala = reinterpret_cast<const float*>(ptr("global.draft.cabeca_podada.escala", 1u, N_CAUDA));
    v.cabeca_cauda_mapa = reinterpret_cast<const int32_t*>(ptr("global.draft.cabeca_podada.mapa", 4u, N_CAUDA));

    if constexpr (R > 0) {
        v.redraft_argmax = reinterpret_cast<const int32_t*>(ptr("global.redraft.argmax", 4u, uint64_t(R)));
        v.redraft_hyper = reinterpret_cast<const float*>(
            ptr("global.redraft.hyper_input", 1u, uint64_t(R) * dimensoes_modelo::HC_LARGURA));
        v.redraft_qsa_comp = reinterpret_cast<const int32_t*>(
            ptr("global.redraft.qsa.comprimentos", 4u, uint64_t(R)));
    }
    return v;
}

/**
 * Despacha `fc_embedding` ou `fc_hidden` (OCULTO × OCULTO, F32) para M_TOT linhas em blocos de até 16 linhas.
 *
 * @tparam M_TOT quantidade total de linhas
 * @param ordem relação do primeiro bloco com o lançamento anterior do fluxo
 * @param fluxo stream HIP
 * @param x entrada BF16 [M_TOT][OCULTO]
 * @param w peso INT8 ou MXFP4 [OCULTO][OCULTO]
 * @param esc escala F32 [OCULTO] do peso INT8
 * @param esc_e8m0 escala E8M0 do peso MXFP4 (nula com peso INT8)
 * @param y saída F32 [M_TOT][OCULTO]
 * @return void
 * @throws std::runtime_error em erro HIP
 * @llmdoc Em INT8, até 4 linhas vai por draft_fc_lds_lote_m16 (dot2 e borboleta); de 5 a 16, por WMMA com Split-K fixo,
 *   que soma em outra ordem; acima de 16, blocos de 16 por WMMA e o resto pelo mesmo critério. Por isso a mesma vaga
 *   recebe outro fc_hidden quando divide o passo com outras (V = 1 tem M_TOT = 4). Os blocos leem e gravam linhas
 *   disjuntas, então do segundo em diante vão JUNTO do anterior.
 */
template <int M_TOT>
inline void enfileirar_fc_draft_m16(lote_real_m16::OrdemM16 ordem, hipStream_t fluxo, const uint16_t* x,
                                    const uint8_t* w, const float* esc, const uint8_t* esc_e8m0, float* y) {
    using namespace megakernel::lote_real_m16;
    constexpr int K = dimensoes_modelo::OCULTO;
    if constexpr (M_TOT > 16) {
        constexpr size_t BLOCO = size_t(16) * K;
        enfileirar_fc_draft_m16<16>(ordem, fluxo, x, w, esc, esc_e8m0, y);
        enfileirar_fc_draft_m16<M_TOT - 16>(OrdemM16::JUNTO, fluxo, x + BLOCO, w, esc, esc_e8m0, y + BLOCO);
    } else {
        if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
            if (esc_e8m0) {
                exigir_hip_draft_m16(lancar_kernel_m16(ordem, draft_densa_w4a16_wmma_splitk4_m16<M_TOT, K>,
                                                       dim3(uint32_t((K + 15) / 16)), dim3(128), fluxo, w, esc_e8m0, x, K,
                                                       y),
                                     "draft_fc_w4a16_wmma");
                return;
            }
        }
        if constexpr (M_TOT <= 4) {
            exigir_hip_draft_m16(lancar_kernel_m16(ordem, draft_fc_lds_lote_m16<M_TOT>, dim3(uint32_t(K / 32)),
                                                   dim3(128), fluxo, x, w, esc, y),
                                 "draft_fc_lds");
        } else {
            exigir_hip_draft_m16(lancar_kernel_m16(ordem, draft_densa_w8a16_wmma_splitk4_m16<M_TOT, K>,
                                                   dim3(uint32_t((K + 15) / 16)), dim3(128), fluxo,
                                                   reinterpret_cast<const int8_t*>(w), esc, x, K, y),
                                 "draft_fc_wmma");
        }
    }
}

/**
 * Enfileira a base da cabeça podada: triagem, com o que mais só lê a ativação, e por último o refino exato.
 *
 * @tparam V vagas do conjunto (1..4)
 * @tparam Cauda chamável sem argumentos
 * @param ordem JUNTO se a triagem pode correr ao lado do kernel anterior
 * @param fluxo stream HIP
 * @param base pesos MXFP4, mapa de IDs e plano da base
 * @param triagem estado próprio do executor
 * @param x ativação BF16 [V][OCULTO]
 * @param partes partes por vaga no argmax parcial
 * @param argmax_val saída parcial de valores [V][partes]; a base grava as partes [0, DRAFT_REFINO_GRUPOS)
 * @param argmax_idx saída parcial de IDs [V][partes]
 * @param cauda enfileira a cauda privada, que roda junto do primeiro kernel da triagem
 * @return void
 * @throws std::runtime_error erro HIP de lançamento
 */
template <int V, class Cauda>
inline void enfileirar_base_cabeca_draft_m16(megakernel::lote_real_m16::OrdemM16 ordem, hipStream_t fluxo,
                                             const BaseCabecaDraftMXFP4HIP& base, const TriagemDraftHIP& triagem, const uint16_t* x,
                                             int32_t partes, float* argmax_val, int64_t* argmax_idx, Cauda&& cauda) {
    using namespace megakernel::lote_real_m16;
    constexpr int BITS = DRAFT_DOIS_ESTAGIOS<V> ? 1 : 2;
    long long* const melhor_primeira = DRAFT_DOIS_ESTAGIOS<V> ? triagem.melhor + VAGAS_MAXIMAS : triagem.melhor;
    exigir_hip_draft_m16(lancar_kernel_m16(ordem, cabeca_triagem_valu_m16<V, BITS>, dim3(GRUPOS_TRIAGEM_VALU<V, BITS>), dim3(256), fluxo,
                                           BITS == 1 ? base.plano->sinais : base.plano->plano,
                                           BITS == 1 ? base.plano->par_sinais : base.plano->par, base.plano->colunas, x, int(base.n_base),
                                           CABECA_Z_RASCUNHO, megakernel::amostragem::LinhasSorteio{}, triagem.cotas, melhor_primeira,
                                           static_cast<uint32_t*>(nullptr)),
                         "draft_cabeca_triagem_valu");
    cauda();
    if constexpr (DRAFT_DOIS_ESTAGIOS<V>) {
        hipLaunchKernelGGL((cabeca_triagem_vivas_m16<V, LinhasMXFP4M16>), dim3(CABECA_GRUPOS), dim3(256), 0, fluxo,
                           LinhasMXFP4M16{base.peso_mx, base.escala_mx}, base.plano->plano, base.plano->par, base.plano->colunas, x,
                           int(base.n_base), CABECA_Z_RASCUNHO, megakernel::amostragem::LinhasSorteio{}, triagem.cotas, melhor_primeira,
                           triagem.melhor, triagem.ticket);
        exigir_hip_draft_m16(hipGetLastError(), "draft_cabeca_triagem_vivas");
    }
    hipLaunchKernelGGL((draft_cabeca_refino_mxfp4_lote_m16<V>), dim3(uint32_t(DRAFT_REFINO_GRUPOS)), dim3(256), 0, fluxo, x,
                       base.peso_mx, base.escala_mx, base.mapa_mx, int(base.n_base), int(partes), triagem.cotas, triagem.melhor,
                       triagem.ticket, argmax_val, argmax_idx);
    exigir_hip_draft_m16(hipGetLastError(), "draft_cabeca_refino_mxfp4");
}

/**
 * Executor dedicado HIP + hipGraph_t para o draft MTP em lote real (V ∈ {1..4}, R ∈ {0..3} com V = 1); a aritmética do draft
 * depende de V (cabeçalho deste arquivo).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam R linhas de re-draft fundido (0 = podada, 1..3 = r1..r3, só com V = 1)
 * @llmdoc Não aloca VRAM fora da ArenaM8B já residente. A captura do hipGraphExec_t ocorre uma única vez na subida
 *   (capturar()); cada execução apenas aplica entradas imediatas/cópias D2D no stream nulo e dispara hipGraphLaunch.
 */
template <int V, int R>
class ExecutorDraftLoteHIP final : public ExecutorServe {
    static_assert(V >= 1 && V <= lote_real_m16::VAGAS_MAXIMAS, "ExecutorDraftLoteHIP: V in 1..4");
    static_assert(R >= 0 && R <= 3 && (R == 0 || V == 1), "ExecutorDraftLoteHIP: R in 0..3, R > 0 only with V = 1");

public:
    /**
     * Constrói o executor dedicado do draft fatiando a ArenaDraftM16 dentro da ArenaM8B existente.
     *
     * @param ls_conjunto ligações do programa de lote (para mapear buffer IDs de escritas/cópias do CoordenadorLote)
     * @param end_conjunto endereços de dispositivo das ligações do programa de lote
     * @param pesos pesos compartilhados da camada única MTP
     * @param banco ponteiros das V vagas ativas e metadados da cabeça podada
     * @param arena_base endereço base da ArenaM8B (alinhado a 256 B)
     * @param arena_bytes capacidade total da ArenaM8B em bytes
     * @throws std::runtime_error arena insuficiente
     */
    ExecutorDraftLoteHIP(const std::vector<Ligacao>& ls_conjunto,
                         const std::vector<uint64_t>& end_conjunto,
                         const PesosModeloDraftM16& pesos,
                         const lote_real_m16::BancoVagasDraftM16<V>& banco,
                         uint64_t arena_base,
                         uint64_t arena_bytes)
        : ls_(ls_conjunto),
          end_(end_conjunto),
          pesos_(pesos),
          banco_(banco),
          arena_(lote_real_m16::fatiar_arena_draft_m16(arena_base, arena_bytes, V, R, banco.grupos_max_qsa)) {
        {
            const bool fp8_ref = (banco_.vagas[0].qsa_k_escala != nullptr);
            for (int k = 0; k < V; ++k) {
                const bool ek = (banco_.vagas[k].qsa_k_escala != nullptr);
                const bool ev = (banco_.vagas[k].qsa_v_escala != nullptr);
                if (ek != fp8_ref || ev != fp8_ref) {
                    throw std::invalid_argument(
                        "draft M16: inconsistent FP8/BF16 kv_cache mode across slots or K/V pointers");
                }
            }
        }
        banco_.partes_comuns = lote_real_m16::DRAFT_REFINO_GRUPOS;
        banco_.partes_podadas = banco_.partes_comuns + lote_real_m16::DRAFT_CAUDA_PARTES_VALU;
        try {
            exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&moe_ticket_dev_), sizeof(unsigned int)),
                                 "draft alloc moe_ticket");
            exigir_hip_draft_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "draft init moe_ticket");
            triagem_.alocar(V);
        } catch (...) {
            if (moe_ticket_dev_) { (void)hipFree(moe_ticket_dev_); moe_ticket_dev_ = nullptr; }
            throw;
        }
    }

    ExecutorDraftLoteHIP(const ExecutorDraftLoteHIP&) = delete;
    ExecutorDraftLoteHIP& operator=(const ExecutorDraftLoteHIP&) = delete;

    /** Libera o grafo HIP e os estados próprios; nunca libera VRAM da sessão. */
    ~ExecutorDraftLoteHIP() override {
        if (grafo_exec_) (void)hipGraphExecDestroy(grafo_exec_);
        if (grafo_) (void)hipGraphDestroy(grafo_);
        if (moe_ticket_dev_) (void)hipFree(moe_ticket_dev_);
    }

    /** Bytes da ArenaM8B fatiados por este executor (0 B de VRAM extra). */
    uint64_t bytes_arena_usados() const { return arena_.bytes_usados; }

    /**
     * Captura a cadeia completa do draft (re-draft R opcional + d1..d3) em um único hipGraphExec_t.
     *
     * @return void
     * @throws std::runtime_error em qualquer erro HIP de captura ou instanciação
     */
    void capturar() {
        if (grafo_exec_) return;
        hipStream_t fluxo_cap = nullptr;
        bool em_captura = false;
        exigir_hip_draft_m16(hipStreamCreateWithFlags(&fluxo_cap, hipStreamNonBlocking), "create capture stream");
        try {
            exigir_hip_draft_m16(hipStreamBeginCapture(fluxo_cap, hipStreamCaptureModeThreadLocal), "begin capture");
            em_captura = true;
            enfileirar_cadeia(fluxo_cap);
            em_captura = false;
            exigir_hip_draft_m16(hipStreamEndCapture(fluxo_cap, &grafo_), "end capture");
            exigir_hip_draft_m16(hipGraphInstantiate(&grafo_exec_, grafo_, nullptr, nullptr, 0), "instantiate graph");
        } catch (...) {
            if (em_captura) {
                hipGraph_t parcial = nullptr;
                if (hipStreamEndCapture(fluxo_cap, &parcial) == hipSuccess && parcial) (void)hipGraphDestroy(parcial);
            }
            if (grafo_) { (void)hipGraphDestroy(grafo_); grafo_ = nullptr; }
            (void)hipStreamDestroy(fluxo_cap);
            throw;
        }
        (void)hipStreamDestroy(fluxo_cap);
    }

    /**
     * @copydoc ExecutorServe::enfileirar_escrita
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_escrita_enfileirada, modo_serve.h).
     */
    void enfileirar_escrita(uint32_t buffer, const void* dados, uint64_t bytes) override {
        exigir_escrita_enfileirada(ls_.at(buffer), dados, bytes, "draft M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)), dados, size_t(bytes), hipMemcpyHostToDevice,
                           nullptr),
            "enfileirar_escrita H2D");
    }

    /**
     * @copydoc ExecutorServe::enfileirar_leitura
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_leitura_enfileirada, modo_serve.h).
     */
    void enfileirar_leitura(uint32_t buffer, void* destino, uint64_t bytes) override {
        exigir_leitura_enfileirada(ls_.at(buffer), destino, bytes, "draft M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes),
                           hipMemcpyDeviceToHost, nullptr),
            "enfileirar_leitura D2H");
    }

    /**
     * @copydoc ExecutorServe::endereco_dispositivo
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_endereco_dispositivo, modo_serve.h). O laço pede o das três propostas,
     *   que a abertura antecipada do verify copia na GPU.
     */
    uint64_t endereco_dispositivo(uint32_t buffer) const override {
        return exigir_endereco_dispositivo(ls_.at(buffer), end_.at(buffer), "draft M16: ");
    }

    /** @copydoc ExecutorServe::enfileirar_execucao */
    void enfileirar_execucao() override {
        if (!grafo_exec_) capturar();
        if (sujo_) limpar_estados_();
        try {
            exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "queued hipGraphLaunch");
        } catch (...) {
            sujo_ = true;
            throw;
        }
    }

    /** @copydoc ExecutorServe::enfileirar_execucao_com_entradas */
    void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],
                                          const CopiaDispositivoMTP& copia) override {
        const size_t nc = (copia.origem || copia.bytes) ? 1u : 0u;
        enfileirar_execucao_com_entradas_n(escritas, 2u, nc ? &copia : nullptr, nc);
    }

    /** @copydoc ExecutorServe::enfileirar_execucao_com_entradas_n */
    void enfileirar_execucao_com_entradas_n(const EscritaImediataMTP* escritas, size_t n_escritas,
                                            const CopiaDispositivoMTP* copias, size_t n_copias) override {
        if (n_escritas > megakernel::lote::MAX_ESCRITAS_LOTE || n_copias > megakernel::lote::MAX_COPIAS_LOTE)
            throw std::runtime_error("draft M16: batch inputs exceed the EntradasLoteGPU capacity");
        if (!grafo_exec_) capturar();

        megakernel::lote::EntradasLoteGPU pacote{};
        size_t iw = 0;
        for (size_t i = 0; i < n_escritas; ++i) {
            const auto& w = escritas[i];
            if (!w.dados && !w.bytes) continue;
            exigir_escrita_imediata(ls_.at(w.buffer), w.dados, w.bytes, sizeof(pacote.escritas[0].dados),
                                    "draft M16: ");
            auto& dst = pacote.escritas[iw++];
            dst.destino = end_.at(w.buffer);
            dst.palavras = uint32_t(w.bytes / 4u);
            std::memcpy(dst.dados, w.dados, size_t(w.bytes));
        }
        size_t ic = 0;
        for (size_t i = 0; i < n_copias; ++i) {
            const auto& cp = copias[i];
            if (!cp.origem && !cp.bytes) continue;
            exigir_copia_entrada(ls_.at(cp.buffer), cp.origem, cp.bytes, "draft M16: ");
            const uint64_t destino = end_.at(cp.buffer);
            pacote.copias[ic++] = {destino, cp.origem, uint64_t(cp.bytes / 4u),
                                   uint32_t((destino % 16u == 0u) && (cp.origem % 16u == 0u) && (cp.bytes % 16u == 0u)),
                                   0u};
        }
        if (sujo_) limpar_estados_();
        if (iw > 0u || ic > 0u) {
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote,
                               nullptr, 0, moe_ticket_dev_);
            exigir_hip_draft_m16(hipGetLastError(), "aplicar_entradas_draft_m16_hip");
        }
        try {
            exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "hipGraphLaunch draft");
        } catch (...) {
            sujo_ = true;
            throw;
        }
    }

private:
    /**
     * Banco de vagas visto por um passo do rascunho: token, hidden, comprimento e saída do passo na posição 0.
     *
     * @param passo índice do passo (0 = d1, 1 = d2, 2 = d3)
     * @return BancoVagasDraftM16<V> cópia do banco com os ponteiros do passo
     * @llmdoc Em d2 e d3 o token é a proposta anterior, e o hidden é o resíduo pós-MoE em arena_.fc_hid.
     */
    lote_real_m16::BancoVagasDraftM16<V> banco_do_passo(int passo) const {
        auto b = banco_;
        for (int k = 0; k < V; ++k) {
            auto& vaga = b.vagas[k];
            vaga.qsa_comp[0] = banco_.vagas[k].qsa_comp[passo];
            vaga.draft_saida[0] = banco_.vagas[k].draft_saida[passo];
            if (passo > 0) {
                vaga.argmax_ent = banco_.vagas[k].draft_saida[passo - 1];
                vaga.hyper_ent = arena_.fc_hid + size_t(k) * dimensoes_modelo::HC_LARGURA;
            }
        }
        return b;
    }

    /**
     * Enfileira a norma do hidden de um passo junto do lançamento anterior.
     *
     * @param fluxo stream HIP
     * @param banco banco do passo dono do hidden (banco_do_passo)
     * @return void
     * @throws std::runtime_error em erro HIP
     * @llmdoc Lê o hidden do passo (hyper_ent) e grava norm_hid. Em d1 vai junto do embedding; em d2 e d3, junto da projeção
     *   baixa do HC_final do passo anterior, que não toca em nenhum dos dois.
     */
    void enfileirar_norma_hidden(hipStream_t fluxo, const lote_real_m16::BancoVagasDraftM16<V>& banco) {
        using namespace megakernel::lote_real_m16;
        exigir_hip_draft_m16(lancar_kernel_m16(OrdemM16::JUNTO, draft_normar_hid_lote_m16<V, 0, 0>, dim3(uint32_t(V)),
                                               dim3(128), fluxo, banco, pesos_.pre_fc_norm_hid,
                                               pesos_.pre_fc_norm_hid_f32, arena_.norm_hid),
                             "draft_normar_hid");
    }

    /**
     * Enfileira o fc_hidden (HC_RAMOS linhas por vaga) de norm_hid para fc_hid.
     *
     * @param ordem relação com o lançamento anterior
     * @param fluxo stream HIP
     * @return void
     * @throws std::runtime_error em erro HIP
     * @llmdoc Sobrescreve em fc_hid o resíduo que a norma leu, então precisa de uma barreira entre os dois: a do fc_embedding em
     *   d1, e a da projeção alta do HC_final em d2 e d3, onde vai na frente da cabeça do passo anterior.
     */
    void enfileirar_fc_hidden(lote_real_m16::OrdemM16 ordem, hipStream_t fluxo) {
        enfileirar_fc_draft_m16<V * dimensoes_modelo::HC_RAMOS>(ordem, fluxo, arena_.norm_hid, pesos_.fc_hid_peso,
                                                                pesos_.fc_hid_escala, pesos_.fc_hid_escala_e8m0,
                                                                arena_.fc_hid);
    }

    /**
     * Enfileira um passo especulativo completo d ∈ {0, 1, 2} (M = V linhas) no stream indicado.
     *
     * @tparam PASSO índice do passo (0 = d1, 1 = d2, 2 = d3)
     * @param fluxo stream HIP
     * @return void
     * @llmdoc Os três passos lançam os mesmos kernels, com o banco de banco_do_passo: o código de d2 e d3 já está no cache de
     *   instruções. Todos gravam o resíduo pós-MoE em arena_.fc_hid; o de d3 ninguém lê.
     */
    template <int PASSO>
    void enfileirar_passo_draft(hipStream_t fluxo) {
        using namespace megakernel::lote_real_m16;
        const auto banco = banco_do_passo(PASSO);
        constexpr int M = V;
        constexpr int R_SEMLDS = (M <= 2) ? 2 : 1;
        auto blocos_densa_sem_lds = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 4 * R_SEMLDS;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        // A) Prólogo MTP: embedding + norma -> fc_emb, e norm_hid -> fc_hid; os dois ramos se encontram na soma. Em d2 e d3
        //    o ramo do hidden já rodou ao lado da cabeça do token anterior (etapas F e G).
        {
            hipLaunchKernelGGL((draft_embedding_normar_lote_m16<V, 0, 0>), dim3(uint32_t(M)), dim3(128), 0, fluxo,
                               banco, pesos_.embed_peso, pesos_.embed_escala, pesos_.pre_fc_norm_emb,
                               pesos_.pre_fc_norm_emb_f32, arena_.norm_emb);
            checar("draft_embedding_normar");

            if constexpr (PASSO == 0) enfileirar_norma_hidden(fluxo, banco);

            enfileirar_fc_draft_m16<M>(OrdemM16::DEPOIS, fluxo, arena_.norm_emb, pesos_.fc_emb_peso,
                                       pesos_.fc_emb_escala, pesos_.fc_emb_escala_e8m0, arena_.fc_emb);

            if constexpr (PASSO == 0) enfileirar_fc_hidden(OrdemM16::JUNTO, fluxo);

            hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, uint32_t(M)), dim3(256), 0, fluxo,
                               arena_.fc_hid, arena_.fc_emb, arena_.residuo_a, pesos_.hc_attn.norma, arena_.hc_norm);
            checar("draft_somar_prologo_normar_hc");
        }

        // B) HC_attn (down -> up+misturar; norma inicial já fundida no prólogo)
        {

            hipLaunchKernelGGL(
                (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, 1, 2>),
                dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 1) / 2)), dim3(64), 0, fluxo,
                pesos_.hc_attn.down_peso, pesos_.hc_attn.down_escala, arena_.hc_norm,
                dimensoes_modelo::HC_LINHAS_BAIXO, arena_.hc_inject, arena_.hc_silu);
            checar("draft_hc_attn_down_sem_lds");

            // Despacho em tempo de compilação por modelo: Flash-Next (HC_POSTO = 320 -> VALU sem LDS) vs Qwen4 (HC_POSTO = 256 -> WMMA).
            if constexpr (f3_qsahc::LOWRANK / 16 != 16) {
                hipLaunchKernelGGL((draft_hc_cima_valu_sem_lds_m16<M>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                   dim3(256), 0, fluxo, pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("draft_hc_attn_up_sem_lds");
            } else {
                hipLaunchKernelGGL((draft_hc_cima_wmma_m16<M>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)),
                                   dim3(256), 0, fluxo, pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("draft_hc_attn_up_wmma");
            }
        }

        // C) QSA da camada única MTP (entrada -> preparar rope+1 -> pontuar+selecionar -> atender -> combinar -> o_proj)
        {
            if (pesos_.mxfp4_densas) {
                if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                    hipLaunchKernelGGL(
                        (draft_densa_w4a16_wmma_m16<M, dimensoes_modelo::OCULTO, 8>),
                        dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0, fluxo,
                        reinterpret_cast<const uint8_t*>(pesos_.qsa_ent_peso), pesos_.qsa_ent_escala_e8m0, arena_.hc_mix,
                        dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada);
                    checar("draft_qsa_entrada_w4a16");
                }
            } else {
                hipLaunchKernelGGL(
                    (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, R_SEMLDS>),
                    dim3(blocos_densa_sem_lds(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)), dim3(128), 0, fluxo,
                    pesos_.qsa_ent_peso, pesos_.qsa_ent_escala, arena_.hc_mix, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA,
                    arena_.qsa_entrada, static_cast<uint16_t*>(nullptr));
                checar("draft_qsa_entrada");
            }
        }

        {
            constexpr uint32_t ITENS_QSA_PREP =
                uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
            hipLaunchKernelGGL((draft_qsa_preparar_lote_m16<V, 0, 0>), dim3(ITENS_QSA_PREP, uint32_t(M)), dim3(32), 0, fluxo,
                               banco, pesos_.qsa_pesos, arena_.qsa_entrada, arena_.qsa_q, arena_.qsa_iq);
            checar("draft_qsa_preparar");

            hipLaunchKernelGGL((draft_qsa_pontuar_lote_m16<V, 0>), dim3(40u, uint32_t(M)), dim3(256), 0,
                               fluxo, banco, arena_.qsa_iq, arena_.qsa_escores);
            checar("draft_qsa_pontuar");

            hipLaunchKernelGGL((draft_qsa_selecionar_lote_m16<V, 0>), dim3(uint32_t(M)), dim3(32 * ONDAS_SELECAO_M16), 0,
                               fluxo, banco, arena_.qsa_escores, arena_.qsa_ids, arena_.qsa_contagem);
            checar("draft_qsa_selecionar");

            if (banco_.vagas[0].qsa_k_escala != nullptr) {
                hipLaunchKernelGGL((draft_qsa_atender_lote_m16<V, true>),
                                   dim3(uint32_t((QSA_PARTES_DRAFT + f3_qsahc::ONDAS_ATENCAO - 1) / f3_qsahc::ONDAS_ATENCAO),
                                        uint32_t(f3_qsahc::CAB_KV), uint32_t(V)),
                                   dim3(128), 0, fluxo,
                                   banco_, arena_.qsa_q, arena_.qsa_ids, arena_.qsa_contagem, arena_.qsa_parc_o,
                                   arena_.qsa_parc_ml);
            } else {
                hipLaunchKernelGGL((draft_qsa_atender_lote_m16<V, false>),
                                   dim3(uint32_t((QSA_PARTES_DRAFT + f3_qsahc::ONDAS_ATENCAO - 1) / f3_qsahc::ONDAS_ATENCAO),
                                        uint32_t(f3_qsahc::CAB_KV), uint32_t(V)),
                                   dim3(128), 0, fluxo,
                                   banco_, arena_.qsa_q, arena_.qsa_ids, arena_.qsa_contagem, arena_.qsa_parc_o,
                                   arena_.qsa_parc_ml);
            }
            checar("draft_qsa_atender");

            hipLaunchKernelGGL(qsa_combinar_lote_m16, dim3(uint32_t((f3_qsahc::CAB_Q + 3) / 4), uint32_t(M)), dim3(128), 0, fluxo,
                               arena_.qsa_parc_o, arena_.qsa_parc_ml, arena_.qsa_contagem, arena_.qsa_entrada,
                               arena_.qsa_y);
            checar("draft_qsa_combinar");
        }

        {
            if (pesos_.mxfp4_densas) {
                if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                    hipLaunchKernelGGL(
                        (draft_densa_w4a16_wmma_splitk4_m16<M, dimensoes_modelo::ATENCAO_DIM>),
                        dim3(uint32_t((dimensoes_modelo::OCULTO + 15) / 16)), dim3(128), 0, fluxo,
                        reinterpret_cast<const uint8_t*>(pesos_.qsa_sai_peso), pesos_.qsa_sai_escala_e8m0, arena_.qsa_y,
                        dimensoes_modelo::OCULTO, arena_.qsa_o);
                    checar("draft_qsa_o_proj_w4a16");
                }
            } else {
                hipLaunchKernelGGL(
                    (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::ATENCAO_DIM, f3_qsahc::GEMV_F32, R_SEMLDS>),
                    dim3(blocos_densa_sem_lds(dimensoes_modelo::OCULTO)), dim3(128), 0, fluxo,
                    pesos_.qsa_sai_peso, pesos_.qsa_sai_escala, arena_.qsa_y, dimensoes_modelo::OCULTO,
                    arena_.qsa_o, static_cast<uint16_t*>(nullptr));
                checar("draft_qsa_o_proj");
            }
        }

        // D) HC_mlp (combinar QSA + normar -> down 324 WMMA S=8 -> up+misturar WMMA K=320 LDS)
        {
            f3_qsahc::ParamHCNorma p_comb{};
            p_comb.x = arena_.residuo_a;
            p_comb.y_bloco = arena_.qsa_o;
            p_comb.inject = arena_.hc_inject;
            p_comb.x_saida = arena_.residuo_b;
            p_comb.w_norma = pesos_.hc_mlp.norma;
            p_comb.normado = arena_.hc_norm;
            hipLaunchKernelGGL((hc_normar_lote_m16<true>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p_comb);
            checar("draft_hc_mlp_comb_norm");

            hipLaunchKernelGGL(
                (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, 1, 2>),
                dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 1) / 2)), dim3(64), 0, fluxo,
                pesos_.hc_mlp.down_peso, pesos_.hc_mlp.down_escala, arena_.hc_norm,
                dimensoes_modelo::HC_LINHAS_BAIXO, arena_.hc_inject, arena_.hc_silu);
            checar("draft_hc_mlp_down_sem_lds");

            // Despacho em tempo de compilação por modelo: Flash-Next (HC_POSTO = 320 -> VALU sem LDS) vs Qwen4 (HC_POSTO = 256 -> WMMA).
            if constexpr (f3_qsahc::LOWRANK / 16 != 16) {
                hipLaunchKernelGGL((draft_hc_cima_valu_sem_lds_m16<M>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                   dim3(256), 0, fluxo, pesos_.hc_mlp.up_peso, pesos_.hc_mlp.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("draft_hc_mlp_up_sem_lds");
            } else {
                hipLaunchKernelGGL((draft_hc_cima_wmma_m16<M>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)),
                                   dim3(256), 0, fluxo, pesos_.hc_mlp.up_peso, pesos_.hc_mlp.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("draft_hc_mlp_up_wmma");
            }
        }

        // E) MoE do draft (roteador+topk fundido via ticket com cargas NT; experts W8A16)
        {
            hipLaunchKernelGGL((draft_moe_rotear_topk_fundido_lote_m16<V>),
                               dim3(uint32_t(f3moe::N_EXPERTS / 8 + 1)), dim3(256), 0, fluxo,
                               arena_.hc_mix, pesos_.moe_router, pesos_.moe_shared_gate, arena_.moe_logits,
                               moe_ticket_dev_, arena_.moe_tabela);
            checar("draft_moe_rotear_topk_fundido");
        }

        hipLaunchKernelGGL((draft_moe_gate_up_w8_lote_m16<V>), dim3(grupos_gate_up_draft_m16<V>()), dim3(128), 0, fluxo,
                           arena_.hc_mix, arena_.moe_tabela, pesos_.moe_gate_peso, pesos_.moe_gate_escala,
                           pesos_.moe_up_peso, pesos_.moe_up_escala, arena_.moe_h);
        checar("draft_moe_gate_up_w8");

        hipLaunchKernelGGL((draft_moe_down_w8_lote_m16<V>), dim3(grupos_down_draft_m16<V>()), dim3(128), 0, fluxo,
                           arena_.moe_tabela, arena_.moe_h, pesos_.moe_down_peso, pesos_.moe_down_escala,
                           arena_.moe_y_slot);
        checar("draft_moe_down_w8");

        // F) Fusão L2 pos-MoE (4, M) × 256 + HC_final, com a norma do hidden do token seguinte ao lado
        constexpr bool TEM_SEGUINTE = PASSO + 1 < DRAFT_PASSOS_MTP;
        {
            hipLaunchKernelGGL((draft_hc_combinar_normar_pos_moe_m16<true>),
                               dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0,
                               fluxo, arena_.moe_tabela, arena_.moe_y_slot, arena_.residuo_b, arena_.hc_inject,
                               arena_.fc_hid, pesos_.hc_final.norma, arena_.hc_norm);
            checar("draft_hc_pos_moe_norm_final");

            hipLaunchKernelGGL(
                (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, 1, 2>),
                dim3(uint32_t((f3_qsahc::LOWRANK + 1) / 2)), dim3(64), 0, fluxo,
                pesos_.hc_final.down_peso, pesos_.hc_final.down_escala, arena_.hc_norm,
                f3_qsahc::LOWRANK, static_cast<float*>(nullptr), arena_.hc_silu);
            checar("draft_hc_final_down_sem_lds");

            // Junto da projeção baixa, que só lê hc_norm e grava hc_silu: a norma lê fc_hid, que o pós-MoE acabou de gravar,
            // e grava norm_hid.
            if constexpr (TEM_SEGUINTE) enfileirar_norma_hidden(fluxo, banco_do_passo(PASSO + 1));

            // Despacho em tempo de compilação por modelo: Flash-Next (HC_POSTO = 320 -> VALU sem LDS) vs Qwen4 (HC_POSTO = 256 -> WMMA).
            if constexpr (f3_qsahc::LOWRANK / 16 != 16) {
                hipLaunchKernelGGL((draft_hc_cima_valu_sem_lds_m16<M>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                   dim3(256), 0, fluxo, pesos_.hc_final.up_peso, pesos_.hc_final.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("draft_hc_final_up_sem_lds");
            } else {
                hipLaunchKernelGGL((draft_hc_cima_wmma_m16<M>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)),
                                   dim3(256), 0, fluxo, pesos_.hc_final.up_peso, pesos_.hc_final.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("draft_hc_final_up_wmma");
            }
        }

        // G) Cabeça podada: base MXFP4 comum às vagas, cauda privada de cada vaga e argmax.
        {
            // O fc_hidden do token seguinte vai na frente da triagem da base: tem poucas ondas, só lê norm_hid e grava fc_hid, que a
            // cabeça não toca.
            if constexpr (TEM_SEGUINTE) enfileirar_fc_hidden(OrdemM16::DEPOIS, fluxo);
            // A cauda roda junto da triagem: as duas só leem hc_mix, e a cauda grava as partes [partes_comuns, partes_podadas).
            enfileirar_base_cabeca_draft_m16<V>(
                TEM_SEGUINTE ? OrdemM16::JUNTO : OrdemM16::DEPOIS, fluxo, *pesos_.cabeca_base_mxfp4, triagem_, arena_.hc_mix,
                banco_.partes_podadas, arena_.argmax_val, arena_.argmax_idx, [&] {
                    exigir_hip_draft_m16(lancar_kernel_m16(OrdemM16::JUNTO, draft_cabeca_cauda_valu_sem_lds_lote_m16<V>,
                                                           dim3(uint32_t(DRAFT_CAUDA_PARTES_VALU), uint32_t(V)), dim3(128),
                                                           fluxo, banco_, arena_.hc_mix, DRAFT_PODADA_CAUDA,
                                                           arena_.argmax_val, arena_.argmax_idx),
                                         "draft_cabeca_cauda_valu_sem_lds");
                });

            hipLaunchKernelGGL((draft_argmax_final_lote_m16<V, 0>), dim3(uint32_t(V)), dim3(128), 0, fluxo,
                               banco, arena_.argmax_val, arena_.argmax_idx);
            checar("draft_argmax_final");
        }
    }

    /**
     * Enfileira o re-draft opcional (R > 0: prólogo + HC_attn + QSA entrada + QSA preparar rope+1) seguido de d1..d3.
     *
     * @param fluxo stream HIP
     * @return void
     */
    void enfileirar_cadeia(hipStream_t fluxo) {
        using namespace megakernel::lote_real_m16;
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        // 0) Re-draft fundido opcional (V = 1, R ∈ {1, 2, 3}): preenche K, V, raw e comp nos caches QSA do draft.
        if constexpr (R > 0) {
            constexpr int MR = R;
            {
                hipLaunchKernelGGL((draft_embedding_normar_lote_m16<V, R, -1>), dim3(uint32_t(MR)), dim3(128), 0, fluxo,
                                   banco_, pesos_.embed_peso, pesos_.embed_escala, pesos_.pre_fc_norm_emb,
                                   pesos_.pre_fc_norm_emb_f32, arena_.norm_emb);
                checar("redraft_embedding_normar");

                exigir_hip_draft_m16(lancar_kernel_m16(OrdemM16::JUNTO, draft_normar_hid_lote_m16<V, R, -1>,
                                                       dim3(uint32_t(MR)), dim3(128), fluxo, banco_,
                                                       pesos_.pre_fc_norm_hid, pesos_.pre_fc_norm_hid_f32,
                                                       arena_.norm_hid),
                                     "redraft_normar_hid");

                enfileirar_fc_draft_m16<MR>(OrdemM16::DEPOIS, fluxo, arena_.norm_emb, pesos_.fc_emb_peso,
                                            pesos_.fc_emb_escala, pesos_.fc_emb_escala_e8m0, arena_.fc_emb);

                enfileirar_fc_draft_m16<MR * dimensoes_modelo::HC_RAMOS>(OrdemM16::JUNTO, fluxo, arena_.norm_hid,
                                                                         pesos_.fc_hid_peso, pesos_.fc_hid_escala,
                                                                         pesos_.fc_hid_escala_e8m0, arena_.fc_hid);

                hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, uint32_t(MR)), dim3(256), 0, fluxo,
                                   arena_.fc_hid, arena_.fc_emb, arena_.residuo_a, pesos_.hc_attn.norma,
                                   arena_.hc_norm);
                checar("redraft_somar_prologo_normar_hc");

                hipLaunchKernelGGL(
                    (draft_densa_w8a16_valu_sem_lds_m16<MR, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, 1, 2>),
                    dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 1) / 2)), dim3(64), 0, fluxo,
                    pesos_.hc_attn.down_peso, pesos_.hc_attn.down_escala, arena_.hc_norm,
                    dimensoes_modelo::HC_LINHAS_BAIXO, arena_.hc_inject, arena_.hc_silu);
                checar("redraft_hc_attn_down_sem_lds");

                // Despacho em tempo de compilação por modelo: Flash-Next (HC_POSTO = 320 -> VALU sem LDS) vs Qwen4 (HC_POSTO = 256 -> WMMA).
                if constexpr (f3_qsahc::LOWRANK / 16 != 16) {
                    hipLaunchKernelGGL((draft_hc_cima_valu_sem_lds_m16<MR>),
                                       dim3(uint32_t(dimensoes_modelo::OCULTO / 8)), dim3(256), 0, fluxo,
                                       pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala,
                                       arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                    checar("redraft_hc_attn_up_sem_lds");
                } else {
                    hipLaunchKernelGGL((draft_hc_cima_wmma_m16<MR>),
                                       dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                                       pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala,
                                       arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                    checar("redraft_hc_attn_up_wmma");
                }

                if (pesos_.mxfp4_densas) {
                    if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                        hipLaunchKernelGGL(
                            (draft_densa_w4a16_wmma_m16<MR, dimensoes_modelo::OCULTO, 8>),
                            dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0, fluxo,
                            reinterpret_cast<const uint8_t*>(pesos_.qsa_ent_peso), pesos_.qsa_ent_escala_e8m0,
                            arena_.hc_mix, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada);
                        checar("redraft_qsa_entrada_w4a16");
                    }
                } else {
                    constexpr int R_RD_SL = (MR <= 2) ? 2 : 1;
                    const uint32_t blks_rd = uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 4 * R_RD_SL - 1) / (4 * R_RD_SL));
                    hipLaunchKernelGGL(
                        (draft_densa_w8a16_valu_sem_lds_m16<MR, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, R_RD_SL>),
                        dim3(blks_rd), dim3(128), 0, fluxo,
                        pesos_.qsa_ent_peso, pesos_.qsa_ent_escala, arena_.hc_mix,
                        dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada, static_cast<uint16_t*>(nullptr));
                    checar("redraft_qsa_entrada");
                }

                constexpr uint32_t ITENS_QSA_PREP_RD =
                    uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
                hipLaunchKernelGGL((draft_qsa_preparar_lote_m16<V, R, -1>), dim3(ITENS_QSA_PREP_RD, uint32_t(MR)), dim3(32), 0, fluxo,
                                   banco_, pesos_.qsa_pesos, arena_.qsa_entrada, arena_.qsa_q, arena_.qsa_iq);
                checar("redraft_qsa_preparar");
            }
        }

        // 1..3) Passos especulativos d1, d2, d3 encadeados na GPU (sem volta ao HOST).
        // O resíduo pós-MoE de cada passo fica em arena_.fc_hid, livre depois do prólogo. A norma do hidden do passo seguinte o
        // lê, e o fc_hidden só o sobrescreve depois da barreira que espera essa norma.
        enfileirar_passo_draft<0>(fluxo);
        enfileirar_passo_draft<1>(fluxo);
        enfileirar_passo_draft<2>(fluxo);
    }

    /** Restaura moe_ticket_dev_ e a triagem após execução interrompida por exceção. */
    void limpar_estados_() {
        exigir_hip_draft_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "draft reset moe_ticket");
        triagem_.limpar();
        sujo_ = false;
    }

    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    PesosModeloDraftM16 pesos_;
    lote_real_m16::BancoVagasDraftM16<V> banco_;
    lote_real_m16::ArenaDraftM16 arena_;
    hipGraph_t grafo_ = nullptr;
    hipGraphExec_t grafo_exec_ = nullptr;
    unsigned int* moe_ticket_dev_ = nullptr;
    TriagemDraftHIP triagem_;
    bool sujo_ = false;
};

/**
 * Resolve os ponteiros privados de uma vaga para a forma `redraft-m<R>` avulsa (R ∈ {1, 2, 3}).
 *
 * @tparam R linhas de re-draft (1, 2 ou 3)
 * @param ls ligações do manifesto B1 `redraft-m<R>`
 * @param end endereços de dispositivo vinculados da vaga (mesma ordem de ls)
 * @return lote_real_m16::PonteirosVagaDraftM16 ponteiros de entrada e caches QSA validados
 * @throws std::runtime_error ligação ausente, tipo ou tamanho fora do contrato
 */
template <int R>
inline lote_real_m16::PonteirosVagaDraftM16 resolver_vaga_redraft_m16(const std::vector<Ligacao>& ls,
                                                                      const std::vector<uint64_t>& end,
                                                                      uint32_t paginas_pool_fp8 = 0u) {
    static_assert(R >= 1 && R <= 3, "resolver_vaga_redraft_m16: R must be in 1..3");
    if (ls.size() != end.size()) throw std::runtime_error("redraft M16: slot manifest and addresses differ");
    std::map<std::string, uint32_t> idx;
    for (size_t i = 0; i < ls.size(); ++i) idx.emplace(ls[i].nome, uint32_t(i));

    auto ptr = [&](const std::string& nome, uint32_t tipo_esp, uint64_t elem_esp = 0) -> uint64_t {
        const auto it = idx.find(nome);
        if (it == idx.end()) throw std::runtime_error("redraft M16: missing slot binding: " + nome);
        const auto& l = ls[it->second];
        const uint64_t e = end[it->second];
        if (!e || l.tipo != tipo_esp || (elem_esp && l.elementos != elem_esp))
            throw std::runtime_error("redraft M16: slot binding outside the contract: " + nome);
        return e;
    };

    const uint64_t off_esc_fp8 =
        paginas_pool_fp8 ? f3_qsahc::kv_fp8_offset_escala_banco(paginas_pool_fp8) : 0ull;

    lote_real_m16::PonteirosVagaDraftM16 v{};
    v.redraft_argmax = reinterpret_cast<const int32_t*>(ptr("global.argmax", 4u, uint64_t(R)));
    v.redraft_hyper = reinterpret_cast<const float*>(
        ptr("global.hyper_connection_mixer.hyper_input", 1u, uint64_t(R) * dimensoes_modelo::HC_LARGURA));
    v.redraft_qsa_comp = reinterpret_cast<const int32_t*>(ptr("global.draft.d1.qsa.comprimentos", 4u, uint64_t(R)));
    v.qsa_tabela = reinterpret_cast<const int32_t*>(ptr("global.qsa.tabela", 4u));
    const uint64_t end_k = ptr("mtp.self_attn.w8a16.k_cache", 2u);
    const uint64_t end_v = ptr("mtp.self_attn.w8a16.v_cache", 2u);
    v.qsa_k_cache = reinterpret_cast<uint16_t*>(end_k);
    v.qsa_v_cache = reinterpret_cast<uint16_t*>(end_v);
    v.qsa_k_escala = paginas_pool_fp8 ? reinterpret_cast<float*>(end_k + off_esc_fp8) : nullptr;
    v.qsa_v_escala = paginas_pool_fp8 ? reinterpret_cast<float*>(end_v + off_esc_fp8) : nullptr;
    v.qsa_raw_cache = reinterpret_cast<uint16_t*>(ptr("mtp.self_attn.w8a16.raw_key_cache", 2u));
    v.qsa_comp_cache = reinterpret_cast<uint16_t*>(ptr("mtp.self_attn.w8a16.compressed_key_cache", 2u));
    return v;
}

/**
 * Executor dedicado HIP + hipGraph_t para `redraft-m<R>` avulso (1 vaga, R ∈ {1, 2, 3}),
 * fatiado na ArenaM8B (0 B de VRAM extra). Em R == 1 o HC roda em VALU sem LDS (HC_up em WMMA no Qwen4, LOWRANK = 256),
 * e com R ≥ 2 tanto o fc_hidden (4·R linhas) quanto o HC usam WMMA, então o re-draft não é δ = 0 contra o
 * re-draft fundido de ExecutorDraftLoteHIP em R = 2..3.
 *
 * @tparam R linhas de re-draft (1, 2 ou 3)
 * @llmdoc Roda em ~0,3–0,4 ms no stream nulo, permitindo que todas as vagas
 *   converjam em `draft-passo-m1x3-podada-j{2,3,4}` logo em seguida.
 */
template <int R>
class ExecutorRedraftAvulsoHIP final : public ExecutorServe {
    static_assert(R >= 1 && R <= 3, "ExecutorRedraftAvulsoHIP: R in 1..3");

public:
    /**
     * Constrói o executor dedicado de re-draft fatiando a ArenaDraftM16 (V = 1, R) dentro da ArenaM8B existente.
     *
     * @param ls ligações do manifesto B1 `redraft-m<R>`
     * @param end endereços de dispositivo vinculados da vaga
     * @param pesos pesos compartilhados da camada única MTP
     * @param vaga ponteiros privados resolvidos da vaga
     * @param grupos_max_qsa contexto / 4
     * @param arena_base endereço base da ArenaM8B (alinhado a 256 B)
     * @param arena_bytes capacidade total da ArenaM8B em bytes
     * @throws std::runtime_error arena insuficiente
     */
    ExecutorRedraftAvulsoHIP(const std::vector<Ligacao>& ls,
                             const std::vector<uint64_t>& end,
                             const PesosModeloDraftM16& pesos,
                             const lote_real_m16::PonteirosVagaDraftM16& vaga,
                             int32_t grupos_max_qsa,
                             uint64_t arena_base,
                             uint64_t arena_bytes,
                             float mscale_yarn = 1.0f)
        : ls_(ls),
          end_(end),
          pesos_(pesos),
          arena_(lote_real_m16::fatiar_arena_draft_m16(arena_base, arena_bytes, 1, R, grupos_max_qsa)) {
        banco_.vagas[0] = vaga;
        banco_.grupos_max_qsa = grupos_max_qsa;
        banco_.mscale_yarn = mscale_yarn;
        if ((vaga.qsa_k_escala != nullptr) != (vaga.qsa_v_escala != nullptr)) {
            throw std::invalid_argument("redraft M16: qsa_k_escala and qsa_v_escala pointers differ");
        }
    }

    ExecutorRedraftAvulsoHIP(const ExecutorRedraftAvulsoHIP&) = delete;
    ExecutorRedraftAvulsoHIP& operator=(const ExecutorRedraftAvulsoHIP&) = delete;

    /** Libera apenas o grafo HIP; nunca libera VRAM da sessão. */
    ~ExecutorRedraftAvulsoHIP() override {
        if (grafo_exec_) (void)hipGraphExecDestroy(grafo_exec_);
        if (grafo_) (void)hipGraphDestroy(grafo_);
    }

    /** Captura os 10 kernels do re-draft em um único hipGraphExec_t. */
    void capturar() {
        if (grafo_exec_) return;
        hipStream_t fluxo_cap = nullptr;
        exigir_hip_draft_m16(hipStreamCreateWithFlags(&fluxo_cap, hipStreamNonBlocking), "redraft create stream");
        bool em_captura = false;
        try {
            exigir_hip_draft_m16(hipStreamBeginCapture(fluxo_cap, hipStreamCaptureModeThreadLocal), "redraft begin cap");
            em_captura = true;
            enfileirar_cadeia(fluxo_cap);
            exigir_hip_draft_m16(hipStreamEndCapture(fluxo_cap, &grafo_), "redraft end cap");
            em_captura = false;
            exigir_hip_draft_m16(hipGraphInstantiate(&grafo_exec_, grafo_, nullptr, nullptr, 0), "redraft inst graph");
        } catch (...) {
            if (em_captura) {
                hipGraph_t lixo = nullptr;
                (void)hipStreamEndCapture(fluxo_cap, &lixo);
                if (lixo) (void)hipGraphDestroy(lixo);
            }
            if (grafo_) { (void)hipGraphDestroy(grafo_); grafo_ = nullptr; }
            (void)hipStreamDestroy(fluxo_cap);
            throw;
        }
        (void)hipStreamDestroy(fluxo_cap);
    }

    /** @copydoc ExecutorServe::enfileirar_execucao_com_entradas */
    void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],
                                          const CopiaDispositivoMTP& copia) override {
        const size_t nc = (copia.origem || copia.bytes) ? 1u : 0u;
        enfileirar_execucao_com_entradas_n(escritas, 2u, nc ? &copia : nullptr, nc);
    }

    /** @copydoc ExecutorServe::enfileirar_execucao_com_entradas_n */
    void enfileirar_execucao_com_entradas_n(const EscritaImediataMTP* escritas, size_t n_escritas,
                                            const CopiaDispositivoMTP* copias, size_t n_copias) override {
        if (n_escritas > megakernel::lote::MAX_ESCRITAS_LOTE || n_copias > megakernel::lote::MAX_COPIAS_LOTE)
            throw std::runtime_error("redraft M16: inputs exceed the EntradasLoteGPU capacity");
        if (!grafo_exec_) capturar();

        megakernel::lote::EntradasLoteGPU pacote{};
        size_t iw = 0;
        for (size_t i = 0; i < n_escritas; ++i) {
            const auto& w = escritas[i];
            if (!w.dados && !w.bytes) continue;
            exigir_escrita_imediata(ls_.at(w.buffer), w.dados, w.bytes, sizeof(pacote.escritas[0].dados),
                                    "redraft M16: ");
            auto& dst = pacote.escritas[iw++];
            dst.destino = end_.at(w.buffer);
            dst.palavras = uint32_t(w.bytes / 4u);
            std::memcpy(dst.dados, w.dados, size_t(w.bytes));
        }
        size_t ic = 0;
        for (size_t i = 0; i < n_copias; ++i) {
            const auto& cp = copias[i];
            if (!cp.origem && !cp.bytes) continue;
            exigir_copia_entrada(ls_.at(cp.buffer), cp.origem, cp.bytes, "redraft M16: ");
            const uint64_t destino = end_.at(cp.buffer);
            pacote.copias[ic++] = {destino, cp.origem, uint64_t(cp.bytes / 4u),
                                   uint32_t((destino % 16u == 0u) && (cp.origem % 16u == 0u) && (cp.bytes % 16u == 0u)),
                                   0u};
        }
        if (iw > 0u || ic > 0u) {
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote);
            exigir_hip_draft_m16(hipGetLastError(), "aplicar_entradas_redraft_m16");
        }
        exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "redraft launch entradas");
    }

private:
    /**
     * Enfileira os 10 kernels do re-draft R ∈ {1, 2, 3} no stream de captura (fc_hidden por LDS só com R = 1).
     *
     * @param fluxo stream de captura do grafo
     * @return void
     * @throws std::runtime_error falha de lançamento HIP (exigir_hip_draft_m16)
     * @llmdoc O executor é de uma vaga só; o kernel do fc_hidden depende de R, o número de linhas do re-draft (LDS com
     *   R = 1, WMMA com R ≥ 2). Então as propostas da mesma vaga não são δ = 0 entre valores de R, e a saída do verify
     *   não muda.
     */
    void enfileirar_cadeia(hipStream_t fluxo) {
        using namespace megakernel::lote_real_m16;
        constexpr int MR = R;
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        hipLaunchKernelGGL((draft_embedding_normar_lote_m16<1, R, -1>), dim3(uint32_t(MR)), dim3(128), 0, fluxo,
                           banco_, pesos_.embed_peso, pesos_.embed_escala, pesos_.pre_fc_norm_emb,
                           pesos_.pre_fc_norm_emb_f32, arena_.norm_emb);
        checar("redraft_av_emb_norm");

        exigir_hip_draft_m16(lancar_kernel_m16(OrdemM16::JUNTO, draft_normar_hid_lote_m16<1, R, -1>, dim3(uint32_t(MR)),
                                               dim3(128), fluxo, banco_, pesos_.pre_fc_norm_hid,
                                               pesos_.pre_fc_norm_hid_f32, arena_.norm_hid),
                             "redraft_av_norm_hid");

        enfileirar_fc_draft_m16<MR>(OrdemM16::DEPOIS, fluxo, arena_.norm_emb, pesos_.fc_emb_peso, pesos_.fc_emb_escala,
                                    pesos_.fc_emb_escala_e8m0, arena_.fc_emb);

        enfileirar_fc_draft_m16<MR * dimensoes_modelo::HC_RAMOS>(OrdemM16::JUNTO, fluxo, arena_.norm_hid,
                                                                 pesos_.fc_hid_peso, pesos_.fc_hid_escala,
                                                                 pesos_.fc_hid_escala_e8m0, arena_.fc_hid);

        hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, uint32_t(MR)), dim3(256), 0, fluxo,
                           arena_.fc_hid, arena_.fc_emb, arena_.residuo_a, pesos_.hc_attn.norma, arena_.hc_norm);
        checar("redraft_av_somar_norm");

        if constexpr (MR == 1) {
            hipLaunchKernelGGL(
                (draft_densa_w8a16_valu_sem_lds_m16<MR, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, 1, 2>),
                dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 1) / 2)), dim3(64), 0, fluxo,
                pesos_.hc_attn.down_peso, pesos_.hc_attn.down_escala, arena_.hc_norm,
                dimensoes_modelo::HC_LINHAS_BAIXO, arena_.hc_inject, arena_.hc_silu);
            checar("redraft_av_hc_down_sem_lds");

            // Despacho em tempo de compilação por modelo: Flash-Next (HC_POSTO = 320 -> VALU sem LDS) vs Qwen4 (HC_POSTO = 256 -> WMMA).
            if constexpr (f3_qsahc::LOWRANK / 16 != 16) {
                hipLaunchKernelGGL((draft_hc_cima_valu_sem_lds_m16<MR>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                   dim3(256), 0, fluxo, pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala,
                                   arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                checar("redraft_av_hc_up_sem_lds");
            } else {
                hipLaunchKernelGGL((draft_hc_cima_wmma_m16<MR>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256),
                                   0, fluxo, pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala, arena_.hc_silu,
                                   arena_.hc_norm, arena_.hc_mix);
                checar("redraft_av_hc_up_wmma");
            }
        } else {
            hipLaunchKernelGGL((draft_hc_baixo_wmma_s8_m16<MR>),
                               dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                               pesos_.hc_attn.down_peso, pesos_.hc_attn.down_escala, arena_.hc_norm,
                               dimensoes_modelo::HC_LINHAS_BAIXO, arena_.hc_inject, arena_.hc_silu);
            checar("redraft_av_hc_down_wmma");

            hipLaunchKernelGGL((draft_hc_cima_wmma_m16<MR>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0,
                               fluxo, pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala, arena_.hc_silu, arena_.hc_norm,
                               arena_.hc_mix);
            checar("redraft_av_hc_up_wmma");
        }

        if (pesos_.mxfp4_densas) {
            if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                hipLaunchKernelGGL(
                    (draft_densa_w4a16_wmma_m16<MR, dimensoes_modelo::OCULTO, 8>),
                    dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0, fluxo,
                    reinterpret_cast<const uint8_t*>(pesos_.qsa_ent_peso), pesos_.qsa_ent_escala_e8m0, arena_.hc_mix,
                    dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada);
                checar("redraft_av_qsa_ent_w4a16");
            }
        } else {
            constexpr int R_AV_SL = (MR <= 2) ? 2 : 1;
            const uint32_t blks_av = uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 4 * R_AV_SL - 1) / (4 * R_AV_SL));
            hipLaunchKernelGGL(
                (draft_densa_w8a16_valu_sem_lds_m16<MR, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, R_AV_SL>),
                dim3(blks_av), dim3(128), 0, fluxo,
                pesos_.qsa_ent_peso, pesos_.qsa_ent_escala, arena_.hc_mix, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA,
                arena_.qsa_entrada, static_cast<uint16_t*>(nullptr));
            checar("redraft_av_qsa_ent");
        }

        constexpr uint32_t ITENS_QSA_PREP_AV =
            uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
        hipLaunchKernelGGL((draft_qsa_preparar_lote_m16<1, R, -1>), dim3(ITENS_QSA_PREP_AV, uint32_t(MR)), dim3(32), 0, fluxo,
                           banco_, pesos_.qsa_pesos, arena_.qsa_entrada, arena_.qsa_q, arena_.qsa_iq);
        checar("redraft_av_qsa_prep");
    }

    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    PesosModeloDraftM16 pesos_;
    lote_real_m16::BancoVagasDraftM16<1> banco_{};
    lote_real_m16::ArenaDraftM16 arena_;
    hipGraph_t grafo_ = nullptr;
    hipGraphExec_t grafo_exec_ = nullptr;
};

/**
 * Resolve os 3 ponteiros da publicação PLE (`publicar-m4`) de uma vaga.
 *
 * @param ls ligações do manifesto B1 `publicar-m4`
 * @param end endereços de dispositivo vinculados da vaga
 * @param conv_ent saída: L01.ple.conv.entrada F32 [40960]
 * @param state saída: L01.ple.ple_conv_state BF16 [92160]
 * @param num_bonus saída: mtp.num_bonus I32 [1]
 * @return void
 * @throws std::runtime_error ligação ausente ou fora do contrato
 */
inline void resolver_vaga_publicar_m16(const std::vector<Ligacao>& ls,
                                       const std::vector<uint64_t>& end,
                                       const float*& conv_ent,
                                       uint16_t*& state,
                                       const int32_t*& num_bonus) {
    if (ls.size() != end.size()) throw std::runtime_error("publicar M16: manifest and addresses differ");
    conv_ent = nullptr;
    state = nullptr;
    num_bonus = nullptr;
    for (size_t i = 0; i < ls.size(); ++i) {
        const auto& l = ls[i];
        const uint64_t e = end[i];
        if (!e) throw std::runtime_error("publicar M16: null address at " + l.nome);
        if (l.nome == "L01.ple.conv.entrada" && l.tipo == 1u &&
            l.elementos == 4ull * dimensoes_modelo::HC_LARGURA)
            conv_ent = reinterpret_cast<const float*>(e);
        else if (l.nome == "L01.ple.ple_conv_state" && l.tipo == 2u &&
                 l.elementos == uint64_t(lote_real_m16::PLE_JANELA_HIST) * dimensoes_modelo::HC_LARGURA)
            state = reinterpret_cast<uint16_t*>(e);
        else if (l.nome == "mtp.num_bonus" && l.tipo == 4u && l.elementos == 1u)
            num_bonus = reinterpret_cast<const int32_t*>(e);
    }
    if (!conv_ent || !state || !num_bonus)
        throw std::runtime_error("publicar M16: B1 manifest without conv.entrada, ple_conv_state or num_bonus");
}

/**
 * Executor dedicado HIP para `publicar-m4` em V ∈ {1..4} vagas (1 kernel, ~15 µs, δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @llmdoc Não precisa de ArenaM8B.
 */
template <int V>
class ExecutorPublicarLoteHIP final : public ExecutorServe {
    static_assert(V >= 1 && V <= lote_real_m16::VAGAS_MAXIMAS, "ExecutorPublicarLoteHIP: V in 1..4");

public:
    /**
     * Constrói o executor com os ponteiros já resolvidos das V vagas.
     *
     * @param ls ligações do programa (B1 `publicar-m4` ou conjunto)
     * @param end endereços de dispositivo das ligações (mesma ordem de ls)
     * @param banco conv_entrada, ple_conv_state e num_bonus de cada vaga
     */
    ExecutorPublicarLoteHIP(const std::vector<Ligacao>& ls,
                            const std::vector<uint64_t>& end,
                            const lote_real_m16::BancoVagasPublicarM16<V>& banco)
        : ls_(ls), end_(end), banco_(banco) {}

    ExecutorPublicarLoteHIP(const ExecutorPublicarLoteHIP&) = delete;
    ExecutorPublicarLoteHIP& operator=(const ExecutorPublicarLoteHIP&) = delete;

    /**
     * @copydoc ExecutorServe::enfileirar_escrita
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_escrita_enfileirada, modo_serve.h).
     */
    void enfileirar_escrita(uint32_t buffer, const void* dados, uint64_t bytes) override {
        exigir_escrita_enfileirada(ls_.at(buffer), dados, bytes, "publicar M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)), dados, size_t(bytes), hipMemcpyHostToDevice,
                           nullptr),
            "publicar H2D async");
    }

    /** @copydoc ExecutorServe::enfileirar_execucao */
    void enfileirar_execucao() override {
        lancar_kernel();
    }

private:
    void lancar_kernel() {
        constexpr uint32_t BLOCOS = uint32_t((dimensoes_modelo::HC_LARGURA + 255) / 256);
        hipLaunchKernelGGL((lote_real_m16::publicar_ple_lote_m16<V>), dim3(BLOCOS, uint32_t(V)), dim3(256), 0, nullptr,
                           banco_);
        exigir_hip_draft_m16(hipGetLastError(), "publicar_ple_lote_m16");
    }

    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    lote_real_m16::BancoVagasPublicarM16<V> banco_;
};

}  // namespace megakernel::host_win
