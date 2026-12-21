/**
 * Executor dedicado HIP + hipGraph_t para o draft MTP unido (com ou sem re-draft R ∈ {0, 1, 2, 3}) em lote real
 * V ∈ {1, 2, 3, 4}, fora do persistente.hsaco. Não é δ = 0 contra o draft do persistente nem entre composições: o
 * fc_hidden troca de kernel com o número de linhas (enfileirar_fc_m16); no ExecutorDraftLoteHIP as projeções HC rodam
 * em VALU sem LDS em d1..d3 e no re-draft fundido com MR <= 4 (HC_up em WMMA no Qwen4, LOWRANK = 256) e em WMMA quando
 * MR > 4, enquanto no ExecutorRedraftAvulsoHIP (V = 1) o HC usa VALU sem LDS em R == 1 (HC_up WMMA no Qwen4) e WMMA em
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
 *   subconjuntos J2/J3 do CoordenadorLote sem alterar lote_justaposto.h nem persistente.hsaco.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por mk395_host.cpp (unidade HIP da DLL). Elimina releituras 2×/3×/4× de pesos e cabeça podada e
 *   remove o risco de TIMEOUT_RESIDENCIA do persistente nos drafts em lote. Suporta perfil opt-in por família de
 *   operador pela variável de ambiente `MK395_PERFIL_DRAFT_M16`.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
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

namespace megakernel::host_win {

/**
 * Base da cabeça podada do draft quantizada na GPU uma única vez em MXFP4 ladrilhado N16×K32 (Frente Q1).
 *
 * @llmdoc Compartilhada por std::shared_ptr entre todos os executores de draft/redraft da sessão (~70 MB VRAM no
 *   Qwen4-35B-A3B e ~88 MB no Flash-Next para o padrão de 65.536 linhas). Seleciona todos os tokens especiais
 *   (ID >= 248044) presentes na base comum e completa com os menores IDs BPE em ordem crescente.
 */
struct BaseCabecaDraftMXFP4HIP {
    uint8_t* peso_mx = nullptr;     ///< U8_MXFP4_DENSA [n_base/16][OCULTO/32][16][16 B]
    uint8_t* escala_mx = nullptr;   ///< E8M0_DENSA [n_base/16][OCULTO/32][16 B]
    int32_t* mapa_mx = nullptr;     ///< IDs originais I32 [n_base]
    int32_t n_base = 0;             ///< linhas selecionadas (múltiplo de 256, padrão 65536)
    int32_t partes_mx = 0;          ///< n_base / 256 (ex.: 256)
    bool sem_cauda = false;         ///< true se MK395_DRAFT_CABECA_SEM_CAUDA=1 (omite cauda privada do prompt)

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

/** Pesos imutáveis compartilhados da camada única do draft MTP. */
struct PesosModeloDraftM16 {
    bool mxfp4_densas = false;                ///< true no modo=5: FC e QSA (entrada+o_proj) do MTP em MXFP4
    bool mxfp4_moe = false;                   ///< true no modo=5 ou opt-in MK395_MTP_MOE_MXFP4=1: MoE do MTP em MXFP4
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
    f3moe::BancoExperts moe_banco_w4{};       ///< banco MXFP4 ladrilhado dos 257/513 experts do MTP (modo=5)
    std::shared_ptr<BaseCabecaDraftMXFP4HIP> cabeca_base_mxfp4;  ///< base MXFP4 da cabeça podada (padrão 65.536 linhas, Frente Q1)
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
 * Calcula os parâmetros de partição da cabeça podada (partes, comuns, largas, corte) para um N suportado.
 *
 * @param n colunas da cabeça podada (32768, 36992, 49152, 65536 ou 69760)
 * @param partes saída: total de faixas (80, 91, 120, 160 ou 171)
 * @param comuns saída: faixas da base comum imutável (múltiplo de 40)
 * @param largas saída: faixas largas de 448 colunas
 * @param corte saída: primeira coluna da cauda privada
 * @return bool true se n pertence à tabela fechada da cabeça podada
 * @llmdoc Espelho HOST exato de u6_podada_partes / u6_podada_largas / u6w_podada_faixas_comuns.
 */
inline bool parametros_cabeca_podada_draft(uint64_t n, int32_t& partes, int32_t& comuns, int32_t& largas,
                                           int32_t& corte) {
    const uint64_t p = (n == 32768u) ? 80u
                     : (n == 36992u) ? 91u
                     : (n == 49152u) ? 120u
                     : (n == 65536u) ? 160u
                     : (n == 69760u) ? 171u
                                     : 0u;
    if (!p) return false;
    const uint64_t c = (p / 40u) * 40u;
    const uint64_t r = n / 64u - 6u * p;
    const uint64_t cut = r * uint64_t(lote_real_m16::DRAFT_PODADA_LARGA) +
                         (c - r) * uint64_t(lote_real_m16::DRAFT_PODADA_ESTREITA);
    partes = int32_t(p);
    comuns = int32_t(c);
    largas = int32_t(r);
    corte = int32_t(cut);
    return true;
}

/**
 * Informa se a base MXFP4 da cabeça podada do draft (Frente Q1b) está ativa (padrão sim; escape =0|nao).
 *
 * @return bool true quando a base MXFP4 está habilitada
 * @llmdoc Compartilhada por resolver_pesos_draft_m16 e preparar_cabeca_podada_lote para manter na_base sincronizada.
 */
inline bool cabeca_draft_mxfp4_ativa() noexcept {
    const char* env_cab = std::getenv("MK395_DRAFT_CABECA_MXFP4");
    return (env_cab != nullptr && env_cab[0] != '\0')
        ? (std::strcmp(env_cab, "0") != 0 && std::strcmp(env_cab, "nao") != 0)
        : true;
}

/**
 * Calcula a quantidade efetiva de linhas (múltiplo de 256) da base MXFP4 da cabeça draft.
 *
 * @param corte_comum quantidade de linhas na seleção comum original
 * @return int32_t linhas efetivas da base MXFP4 (<= corte_comum, múltiplo de 256)
 * @throws std::runtime_error se n_base resultante for menor que 256
 * @llmdoc Lê MK395_DRAFT_CABECA_LINHAS opcionalmente; padrão DRAFT_CABECA_MXFP4_BASE_PADRAO (65.536).
 */
inline int32_t cabeca_draft_mxfp4_linhas_alvo(int32_t corte_comum) {
    int32_t n_alvo = lote_real_m16::DRAFT_CABECA_MXFP4_BASE_PADRAO;
    if (const char* env_n = std::getenv("MK395_DRAFT_CABECA_LINHAS"); env_n && env_n[0] != '\0') {
        const int v = std::atoi(env_n);
        if (v >= 256 && v <= corte_comum) n_alvo = v;
    }
    const int32_t n_base = (std::min(corte_comum, n_alvo) / 256) * 256;
    if (n_base < 256) throw std::runtime_error("draft M16: head MXFP4 n_base smaller than 256");
    return n_base;
}

/**
 * Seleciona os índices da base comum que entram na base MXFP4: 100% dos especiais (>= 248044) + menores IDs BPE.
 *
 * @param mapa_host vetor de IDs da base comum original
 * @param n_base quantidade alvo de linhas (<= mapa_host.size())
 * @return std::vector<int32_t> índices em mapa_host ordenados crescentemente por ID de token
 * @llmdoc Função única compartilhada entre a quantização GPU e a montagem de na_base da cauda de texto (A6).
 */
inline std::vector<int32_t> selecionar_indices_base_cabeca_mxfp4(const std::vector<int32_t>& mapa_host,
                                                                 int32_t n_base) {
    const int32_t corte_comum = int32_t(mapa_host.size());
    std::vector<int32_t> especiais, comuns;
    especiais.reserve(128);
    comuns.reserve(size_t(corte_comum));
    for (int32_t i = 0; i < corte_comum; ++i) {
        if (mapa_host[size_t(i)] >= 248044) especiais.push_back(i);
        else comuns.push_back(i);
    }
    const int32_t n_esp = std::min(n_base, int32_t(especiais.size()));
    const int32_t n_com = std::min(int32_t(comuns.size()), n_base - n_esp);
    std::vector<int32_t> indices_orig;
    indices_orig.reserve(size_t(n_com + n_esp));
    for (int32_t i = 0; i < n_com; ++i) indices_orig.push_back(comuns[size_t(i)]);
    for (int32_t i = 0; i < n_esp; ++i) indices_orig.push_back(especiais[size_t(i)]);
    std::sort(indices_orig.begin(), indices_orig.end(),
              [&](int32_t a, int32_t b) { return mapa_host[size_t(a)] < mapa_host[size_t(b)]; });
    return indices_orig;
}

/**
 * Constrói na GPU a base MXFP4 N16×K32 da cabeça podada do draft a partir da base comum INT8 residente.
 *
 * @param base_comum_peso peso INT8 [corte_comum][OCULTO] residente
 * @param base_comum_escala escala F32 [corte_comum] residente
 * @param base_comum_mapa mapa de IDs originais I32 [corte_comum] residente
 * @param corte_comum quantidade de linhas disponíveis na base comum
 * @param n_alvo linhas desejadas (múltiplo de 256, padrão 65536)
 * @param sem_cauda true para omitir a cauda privada do prompt nos lançamentos
 * @return std::shared_ptr<BaseCabecaDraftMXFP4HIP> base quantizada pronta na GPU
 * @throws std::runtime_error parâmetros inválidos ou erro HIP
 * @llmdoc Roda uma única vez na subida (~0,5 ms). Preserva 100% dos tokens especiais (>= 248044) presentes na base
 *   comum e completa com os menores IDs BPE até completar n_base, ordenados crescentemente.
 */
inline std::shared_ptr<BaseCabecaDraftMXFP4HIP> construir_base_cabeca_draft_mxfp4(
    const uint8_t* base_comum_peso,
    const float* base_comum_escala,
    const int32_t* base_comum_mapa,
    int32_t corte_comum,
    int32_t n_alvo,
    bool sem_cauda) {
    if (!base_comum_peso || !base_comum_escala || !base_comum_mapa || corte_comum < 256)
        throw std::runtime_error("draft M16: invalid shared base for head MXFP4 quantization");
    int32_t n_base = std::min(corte_comum, n_alvo);
    n_base = (n_base / 256) * 256;
    if (n_base < 256) throw std::runtime_error("draft M16: head MXFP4 n_base smaller than 256");

    std::vector<int32_t> mapa_host(static_cast<size_t>(corte_comum));
    exigir_hip_draft_m16(
        hipMemcpy(mapa_host.data(), base_comum_mapa, size_t(corte_comum) * sizeof(int32_t), hipMemcpyDeviceToHost),
        "read base_comum map D2H");

    const std::vector<int32_t> indices_orig = selecionar_indices_base_cabeca_mxfp4(mapa_host, n_base);

    std::vector<int32_t> mapa_mx_host(static_cast<size_t>(n_base));
    for (int32_t i = 0; i < n_base; ++i) mapa_mx_host[size_t(i)] = mapa_host[size_t(indices_orig[size_t(i)])];

    auto res = std::make_shared<BaseCabecaDraftMXFP4HIP>();
    res->n_base = n_base;
    res->partes_mx = n_base / 256;
    res->sem_cauda = sem_cauda;

    const size_t bytes_w = size_t(n_base) * size_t(dimensoes_modelo::OCULTO / 2);
    const size_t bytes_e = size_t(n_base) * size_t(dimensoes_modelo::OCULTO / 32);
    const size_t bytes_m = size_t(n_base) * sizeof(int32_t);
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&res->peso_mx), bytes_w), "allocate cabeca_draft peso_mx");
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&res->escala_mx), bytes_e), "allocate cabeca_draft escala_mx");
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&res->mapa_mx), bytes_m), "allocate cabeca_draft mapa_mx");
    exigir_hip_draft_m16(hipMemcpy(res->mapa_mx, mapa_mx_host.data(), bytes_m, hipMemcpyHostToDevice),
                         "subir cabeca_draft mapa_mx H2D");

    int32_t* idx_dev = nullptr;
    exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&idx_dev), bytes_m), "allocate cabeca_draft idx_dev");
    try {
        exigir_hip_draft_m16(hipMemcpy(idx_dev, indices_orig.data(), bytes_m, hipMemcpyHostToDevice),
                             "subir cabeca_draft idx_dev H2D");
        hipLaunchKernelGGL(lote_real_m16::quantizar_cabeca_draft_mxfp4_n16, dim3(uint32_t(n_base / 16)), dim3(256), 0,
                           nullptr, base_comum_peso, base_comum_escala, idx_dev, n_base, res->peso_mx, res->escala_mx);
        exigir_hip_draft_m16(hipGetLastError(), "quantizar_cabeca_draft_mxfp4_n16");
        exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "sincronizar quantizar_cabeca_draft_mxfp4");
    } catch (...) {
        (void)hipFree(idx_dev);
        throw;
    }
    (void)hipFree(idx_dev);
    std::printf("serve draft_cabeca_mxfp4=yes rows=%d parts_mx=%d without_tail=%s weight_mb=%.2f\n",
                n_base, res->partes_mx, sem_cauda ? "yes" : "no",
                double(bytes_w + bytes_e) / (1024.0 * 1024.0));
    std::fflush(stdout);
    return res;
}

/**
 * Resolve todos os pesos imutáveis da camada MTP a partir do manifesto B1 `draft-passo-m1x3-podada`.
 *
 * @param ls ligações do manifesto B1 `draft-passo-m1x3-podada`
 * @param end endereços de dispositivo vinculados (mesma ordem de ls)
 * @param plano_mxfp4 ponteiro opcional para o Plano; nos modos 5 e 6 resolve FC e QSA do MTP em MXFP4, e com
 *   plano_mxfp4->mtp_moe_mxfp4 ativo (modo 5 ou opt-in explícito nos modos 0..4) resolve também MoE do MTP em MXFP4
 * @param base_comum_peso opcional: base comum INT8 da cabeça podada (para quantizar base MXFP4 65.536 na GPU)
 * @param base_comum_escala opcional: escalas F32 da base comum da cabeça podada
 * @param base_comum_mapa opcional: mapa de IDs I32 da base comum da cabeça podada
 * @param corte_comum opcional: quantidade de linhas na base comum
 * @return PesosModeloDraftM16 ponteiros validados
 * @throws std::runtime_error buffer ausente, tipo incompatível ou endereço nulo
 * @llmdoc Não lê VRAM fora do modo MXFP4 da cabeça (que roda uma única vez na subida).
 */
inline PesosModeloDraftM16 resolver_pesos_draft_m16(const std::vector<Ligacao>& ls,
                                                    const std::vector<uint64_t>& end,
                                                    const Plano* plano_mxfp4 = nullptr,
                                                    const uint8_t* base_comum_peso = nullptr,
                                                    const float* base_comum_escala = nullptr,
                                                    const int32_t* base_comum_mapa = nullptr,
                                                    int32_t corte_comum = 0) {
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

    const int modo_mxfp4 = (plano_mxfp4 != nullptr) ? plano_mxfp4->gdn_mxfp4_modo : 0;
    PesosModeloDraftM16 p{};
    p.mxfp4_densas = (modo_mxfp4 == 5 || modo_mxfp4 == 6);
    p.mxfp4_moe = (plano_mxfp4 != nullptr) && plano_mxfp4->mtp_moe_mxfp4;
    if (p.mxfp4_moe && !p.mxfp4_densas) {
        std::fprintf(stderr, "serve draft M16 mtp_moe_mxfp4=yes (fc=INT8 qsa=INT8)\n");
        std::fflush(stderr);
    }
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
    if (p.mxfp4_moe) {
        p.moe_banco_w4.gate_w = reinterpret_cast<const uint8_t*>(ptr("mtp.moe.gate.peso", 3u, banco_w / 2u));
        p.moe_banco_w4.gate_s = reinterpret_cast<const uint8_t*>(
            ptr("mtp.moe.gate.escala", 3u, n_exp * f3moe::INTER * (f3moe::OCULTO / 32u)));
        p.moe_banco_w4.up_w = reinterpret_cast<const uint8_t*>(ptr("mtp.moe.up.peso", 3u, banco_w / 2u));
        p.moe_banco_w4.up_s = reinterpret_cast<const uint8_t*>(
            ptr("mtp.moe.up.escala", 3u, n_exp * f3moe::INTER * (f3moe::OCULTO / 32u)));
        p.moe_banco_w4.down_w = reinterpret_cast<const uint8_t*>(ptr("mtp.moe.down.peso", 3u, banco_w / 2u));
        p.moe_banco_w4.down_s = reinterpret_cast<const uint8_t*>(
            ptr("mtp.moe.down.escala", 3u, n_exp * f3moe::OCULTO * (f3moe::INTER / 32u)));
    } else {
        p.moe_gate_peso = reinterpret_cast<const int8_t*>(ptr("mtp.moe.gate.peso", 3u, banco_w));
        p.moe_gate_escala = reinterpret_cast<const float*>(ptr("mtp.moe.gate.escala", 1u, n_exp * f3moe::INTER));
        p.moe_up_peso = reinterpret_cast<const int8_t*>(ptr("mtp.moe.up.peso", 3u, banco_w));
        p.moe_up_escala = reinterpret_cast<const float*>(ptr("mtp.moe.up.escala", 1u, n_exp * f3moe::INTER));
        p.moe_down_peso = reinterpret_cast<const int8_t*>(ptr("mtp.moe.down.peso", 3u, banco_w));
        p.moe_down_escala = reinterpret_cast<const float*>(ptr("mtp.moe.down.escala", 1u, n_exp * f3moe::OCULTO));
    }

    const bool ativar_cab_mx = cabeca_draft_mxfp4_ativa();
    if (ativar_cab_mx && base_comum_peso && base_comum_escala && base_comum_mapa && corte_comum >= 256) {
        const int32_t n_alvo = cabeca_draft_mxfp4_linhas_alvo(corte_comum);
        const char* env_sc = std::getenv("MK395_DRAFT_CABECA_SEM_CAUDA");
        const bool sem_cauda = (env_sc != nullptr && env_sc[0] != '\0' &&
                                std::strcmp(env_sc, "0") != 0 && std::strcmp(env_sc, "nao") != 0);
        p.cabeca_base_mxfp4 = construir_base_cabeca_draft_mxfp4(
            base_comum_peso, base_comum_escala, base_comum_mapa, corte_comum, n_alvo, sem_cauda);
    }
    return p;
}

/**
 * Resolve os ponteiros privados de uma vaga para `draft-passo-m1x3-podada` (R = 0) ou `-r{1,2,3}` (R = 1..3).
 *
 * @tparam R linhas de re-draft (0..3)
 * @param ls ligações do manifesto B1 da forma desta vaga
 * @param end endereços de dispositivo vinculados da vaga (mesma ordem de ls)
 * @param vocab_podado_out recebe a quantidade de colunas N da cabeça podada
 * @return lote_real_m16::PonteirosVagaDraftM16 ponteiros validados
 * @throws std::runtime_error ligação ausente, tipo/tamanho divergente ou cabeça podada ausente
 */
template <int R>
inline lote_real_m16::PonteirosVagaDraftM16 resolver_vaga_draft_m16(const std::vector<Ligacao>& ls,
                                                                    const std::vector<uint64_t>& end,
                                                                    uint64_t& vocab_podado_out,
                                                                    bool cabeca_somente_cauda = false,
                                                                    uint32_t paginas_pool_fp8 = 0u) {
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

    const auto it_mapa = idx.find("global.draft.cabeca_podada.mapa");
    if (it_mapa == idx.end())
        throw std::runtime_error("draft M16: pruned head missing in the slot manifest");
    const uint64_t n_pod = ls[it_mapa->second].elementos;
    vocab_podado_out = n_pod;
    int32_t p_pod = 0, p_com = 0, p_lar = 0, p_corte = 0;
    if (!parametros_cabeca_podada_draft(n_pod, p_pod, p_com, p_lar, p_corte))
        throw std::runtime_error("draft M16: pruned head N outside the closed table");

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
    const uint64_t off_cauda = cabeca_somente_cauda ? 0u : uint64_t(p_corte);
    v.cabeca_cauda_peso = reinterpret_cast<const uint8_t*>(
        ptr("global.draft.cabeca_podada.peso", 3u, n_pod * dimensoes_modelo::OCULTO)) +
        off_cauda * dimensoes_modelo::OCULTO;
    v.cabeca_cauda_escala = reinterpret_cast<const float*>(ptr("global.draft.cabeca_podada.escala", 1u, n_pod)) +
                            off_cauda;
    v.cabeca_cauda_mapa = reinterpret_cast<const int32_t*>(ptr("global.draft.cabeca_podada.mapa", 4u, n_pod)) +
                          off_cauda;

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
 * Executor dedicado HIP + hipGraph_t para o draft MTP em lote real (V ∈ {1..4}, R ∈ {0..3}); a aritmética do draft
 * depende de V (cabeçalho deste arquivo).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam R linhas de re-draft fundido (0 = podada, 1..3 = r1..r3)
 * @llmdoc Não aloca VRAM fora da ArenaM8B já residente. A captura do hipGraphExec_t ocorre uma única vez na subida
 *   (capturar()); cada execução apenas aplica entradas imediatas/cópias D2D no stream nulo e dispara hipGraphLaunch.
 */
template <int V, int R>
class ExecutorDraftLoteHIP final : public ExecutorServe {
    static_assert(V >= 1 && V <= lote_real_m16::VAGAS_MAXIMAS, "ExecutorDraftLoteHIP: V in 1..4");
    static_assert(R >= 0 && R <= 3, "ExecutorDraftLoteHIP: R in 0..3");

public:
    uint64_t lancamentos = 0;   ///< quantidade de execuções realizadas
    double captura_ms = 0.0;    ///< tempo gasto na captura do hipGraphExec_t (ms)

    /**
     * Constrói o executor dedicado do draft fatiando a ArenaDraftM16 dentro da ArenaM8B existente.
     *
     * @param sessao handle da sessão dona dos bancos (o escrever passa pelo mk_escrever dela)
     * @param ls_conjunto ligações do programa de lote (para mapear buffer IDs de escritas/cópias do CoordenadorLote)
     * @param end_conjunto endereços de dispositivo das ligações do programa de lote
     * @param pesos pesos compartilhados da camada única MTP
     * @param banco ponteiros das V vagas ativas e metadados da cabeça podada
     * @param arena_base endereço base da ArenaM8B (alinhado a 256 B)
     * @param arena_bytes capacidade total da ArenaM8B em bytes
     * @throws std::runtime_error sessão nula, arena insuficiente ou falha dos eventos HIP
     */
    ExecutorDraftLoteHIP(void* sessao,
                         const std::vector<Ligacao>& ls_conjunto,
                         const std::vector<uint64_t>& end_conjunto,
                         const PesosModeloDraftM16& pesos,
                         const lote_real_m16::BancoVagasDraftM16<V>& banco,
                         uint64_t arena_base,
                         uint64_t arena_bytes)
        : sessao_(exigir_sessao_m16(sessao, "draft M16: ")),
          ls_(ls_conjunto),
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
        if (pesos_.cabeca_base_mxfp4) {
            const auto& cm = *pesos_.cabeca_base_mxfp4;
            const int32_t partes_cauda_orig = banco_.partes_podadas - banco_.partes_comuns;
            n_cauda_linhas_ = cm.sem_cauda ? 0 : (partes_cauda_orig * lote_real_m16::DRAFT_PODADA_ESTREITA);
            const int32_t partes_cauda = (n_cauda_linhas_ > 0) ? lote_real_m16::DRAFT_CAUDA_PARTES_VALU : 0;
            banco_.partes_comuns = cm.partes_mx;
            banco_.partes_podadas = banco_.partes_comuns + partes_cauda;
            if (banco_.partes_podadas > lote_real_m16::DRAFT_PODADA_PARTES_MAX) {
                throw std::runtime_error("draft M16: partes MXFP4 + cauda excedem DRAFT_PODADA_PARTES_MAX");
            }
        }
        perfil_ativo_ = (std::getenv("MK395_PERFIL_DRAFT_M16") != nullptr);
        exigir_hip_draft_m16(hipEventCreate(&ev_ini_), "create ev_ini");
        const hipError_t st_fim = hipEventCreate(&ev_fim_);
        if (st_fim != hipSuccess) {
            (void)hipEventDestroy(ev_ini_);
            ev_ini_ = nullptr;
            exigir_hip_draft_m16(st_fim, "create ev_fim");
        }
        try {
            exigir_hip_draft_m16(hipMalloc(reinterpret_cast<void**>(&moe_ticket_dev_), sizeof(unsigned int)),
                                 "draft alloc moe_ticket");
            exigir_hip_draft_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "draft init moe_ticket");
        } catch (...) {
            if (moe_ticket_dev_) { (void)hipFree(moe_ticket_dev_); moe_ticket_dev_ = nullptr; }
            if (ev_fim_) { (void)hipEventDestroy(ev_fim_); ev_fim_ = nullptr; }
            if (ev_ini_) { (void)hipEventDestroy(ev_ini_); ev_ini_ = nullptr; }
            throw;
        }
    }

    ExecutorDraftLoteHIP(const ExecutorDraftLoteHIP&) = delete;
    ExecutorDraftLoteHIP& operator=(const ExecutorDraftLoteHIP&) = delete;

    /** Libera apenas o grafo HIP, ticket próprio e eventos próprios; nunca libera VRAM da sessão. */
    ~ExecutorDraftLoteHIP() override {
        if (grafo_exec_) (void)hipGraphExecDestroy(grafo_exec_);
        if (grafo_) (void)hipGraphDestroy(grafo_);
        if (moe_ticket_dev_) (void)hipFree(moe_ticket_dev_);
        if (ev_fim_) (void)hipEventDestroy(ev_fim_);
        if (ev_ini_) (void)hipEventDestroy(ev_ini_);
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
        const auto t0 = std::chrono::steady_clock::now();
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
        captura_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    /** @copydoc ExecutorServe::capacidade_entradas_lote */
    std::pair<size_t, size_t> capacidade_entradas_lote() const noexcept override {
        return {megakernel::lote::MAX_ESCRITAS_LOTE, megakernel::lote::MAX_COPIAS_LOTE};
    }

    /** @copydoc ExecutorServe::usa_lote_dispositivo */
    bool usa_lote_dispositivo() const noexcept override { return false; }

    /**
     * @copydoc ExecutorServe::escrever
     * @llmdoc Pelo mk_escrever da sessão, como o ExecutorHIP (escrever_pela_sessao_m16, executor_verify_m16_hip.h).
     */
    void escrever(uint32_t buffer, const void* dados, uint64_t bytes) override {
        escrever_pela_sessao_m16(sessao_, ls_.at(buffer), end_.at(buffer), dados, bytes, "draft M16: ");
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
     * @copydoc ExecutorServe::enfileirar_copia
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_copia_enfileirada, modo_serve.h).
     */
    void enfileirar_copia(uint32_t destino, uint32_t origem, uint64_t bytes) override {
        exigir_copia_enfileirada(ls_.at(destino), destino, ls_.at(origem), origem, bytes, "draft M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(end_.at(destino)), reinterpret_cast<const void*>(end_.at(origem)),
                           size_t(bytes), hipMemcpyDeviceToDevice, nullptr),
            "enfileirar_copia D2D");
    }

    /** @copydoc ExecutorServe::ler */
    void ler(uint32_t buffer, void* destino, uint64_t bytes) override {
        const auto& l = ls_.at(buffer);
        if (!destino || bytes > l.bytes) throw std::runtime_error("draft M16: invalid synchronous read: " + l.nome);
        exigir_hip_draft_m16(
            hipMemcpy(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes), hipMemcpyDeviceToHost),
            "read D2H");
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

    /** @copydoc ExecutorServe::zerar */
    void zerar(uint32_t buffer) override {
        const auto& l = ls_.at(buffer);
        exigir_hip_draft_m16(hipMemsetAsync(reinterpret_cast<void*>(end_.at(buffer)), 0, size_t(l.bytes), nullptr),
                             "zero");
    }

    /** @copydoc ExecutorServe::preparar_engram */
    void preparar_engram(int64_t, const std::array<int64_t, 2>&) override {
        throw std::runtime_error("draft M16: the draft does not use Engram");
    }

    /** @copydoc ExecutorServe::executar */
    void executar() override {
        if (!grafo_exec_) capturar();
        if (moe_sujo_) limpar_ticket_moe_();
        try {
            exigir_hip_draft_m16(hipEventRecord(ev_ini_, nullptr), "event start");
            exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "synchronous hipGraphLaunch");
            exigir_hip_draft_m16(hipEventRecord(ev_fim_, nullptr), "event end");
            exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "synchronize stream");
        } catch (...) {
            moe_sujo_ = true;
            throw;
        }
        float ms = 0.0f;
        exigir_hip_draft_m16(hipEventElapsedTime(&ms, ev_ini_, ev_fim_), "hipEvent time");
        ultimo_ms_ = double(ms);
        ++lancamentos;
    }

    /** @copydoc ExecutorServe::enfileirar_execucao */
    void enfileirar_execucao() override {
        if (!grafo_exec_) capturar();
        if (moe_sujo_) limpar_ticket_moe_();
        try {
            exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "queued hipGraphLaunch");
        } catch (...) {
            moe_sujo_ = true;
            throw;
        }
        ++lancamentos;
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
        if (iw > 0u || ic > 0u || moe_sujo_) {
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote,
                               nullptr, 0, moe_ticket_dev_);
            exigir_hip_draft_m16(hipGetLastError(), "aplicar_entradas_draft_m16_hip");
            moe_sujo_ = false;
        }
        if (perfil_ativo_ && lancamentos == 3u) {
            executar_perfil_uma_vez();
            ++lancamentos;
            return;
        }
        if (perfil_ativo_ && lancamentos == 4u) {
            try {
                exigir_hip_draft_m16(hipEventRecord(ev_ini_, nullptr), "profile draft graph start");
                exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "hipGraphLaunch draft perfil");
                exigir_hip_draft_m16(hipEventRecord(ev_fim_, nullptr), "profile draft graph end");
                exigir_hip_draft_m16(hipEventSynchronize(ev_fim_), "profile draft graph sync");
            } catch (...) {
                moe_sujo_ = true;
                throw;
            }
            float ms_grafo = 0.0f;
            exigir_hip_draft_m16(hipEventElapsedTime(&ms_grafo, ev_ini_, ev_fim_), "profile draft graph time");
            std::fprintf(stderr, "PERFIL_DRAFT_M16 J%d_R%d grafo_total_ms=%.3f\n", V, R, double(ms_grafo));
            std::fflush(stderr);
            ++lancamentos;
            return;
        }
        try {
            exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "hipGraphLaunch draft");
        } catch (...) {
            moe_sujo_ = true;
            throw;
        }
        ++lancamentos;
    }

    /** @copydoc ExecutorServe::ultimo_kernel_ms */
    double ultimo_kernel_ms() const override { return ultimo_ms_; }

private:
    /** Famílias de operadores medidas no profiling opt-in do draft. */
    enum FamiliaDraftPerfil : int {
        PFD_REDRAFT = 0, PFD_PROLOGO, PFD_HC, PFD_QSA_DENSAS, PFD_QSA_REC,
        PFD_MOE_ROT_TOPK, PFD_MOE_GU, PFD_MOE_DOWN, PFD_CABECA_COMUM, PFD_CABECA_CAUDA,
        PFD_TOTAL
    };

    /**
     * Despacha `fc_embedding` ou `fc_hidden` (2560 × 2560, F32) para M_TOT linhas em blocos de até 16 linhas.
     *
     * @tparam M_TOT quantidade total de linhas (1..48)
     * @param fluxo stream HIP
     * @param x entrada BF16 [M_TOT][2560]
     * @param w peso INT8 [2560][2560]
     * @param esc escala F32 [2560]
     * @param y saída F32 [M_TOT][2560]
     * @return void
     * @throws std::runtime_error em erro HIP
     * @llmdoc Até 4 linhas, draft_fc_lds_lote_m16 (dot2 e borboleta, a conta do CORPO 68); de 5 a 16, WMMA com
     *   Split-K fixo, que soma em outra ordem; acima de 16, blocos de 16 por WMMA e o resto pelo mesmo critério. Por
     *   isso a mesma vaga recebe outro fc_hidden quando divide o passo com outras (V = 1 tem M_TOT = 4).
     */
    template <int M_TOT>
    static void enfileirar_fc_m16(hipStream_t fluxo, const uint16_t* x, const uint8_t* w, const float* esc,
                                  const uint8_t* esc_e8m0, float* y) {
        using namespace megakernel::lote_real_m16;
        constexpr int K = dimensoes_modelo::OCULTO;
        if (esc_e8m0) {
            if constexpr (M_TOT <= 16) {
                hipLaunchKernelGGL((draft_densa_w4a16_wmma_splitk4_m16<M_TOT, K>),
                                   dim3(uint32_t((K + 15) / 16)), dim3(128), 0, fluxo, w, esc_e8m0, x, K, y);
                exigir_hip_draft_m16(hipGetLastError(), "draft_fc_w4a16_wmma");
            } else {
                constexpr int BLOCOS16 = M_TOT / 16;
                constexpr int RESTO = M_TOT % 16;
                for (int b = 0; b < BLOCOS16; ++b) {
                    const size_t desl = size_t(b) * 16u * K;
                    hipLaunchKernelGGL((draft_densa_w4a16_wmma_splitk4_m16<16, K>),
                                       dim3(uint32_t((K + 15) / 16)), dim3(128), 0, fluxo, w, esc_e8m0, x + desl, K,
                                       y + desl);
                    exigir_hip_draft_m16(hipGetLastError(), "draft_fc_w4a16_wmma_16_bloco");
                }
                if constexpr (RESTO > 0) {
                    const size_t desl = size_t(BLOCOS16) * 16u * K;
                    enfileirar_fc_m16<RESTO>(fluxo, x + desl, w, esc, esc_e8m0, y + desl);
                }
            }
            return;
        }
        if constexpr (M_TOT <= 4) {
            hipLaunchKernelGGL((draft_fc_lds_lote_m16<M_TOT>), dim3(uint32_t(K / 32)), dim3(128), 0, fluxo, x, w, esc,
                               y);
            exigir_hip_draft_m16(hipGetLastError(), "draft_fc_lds");
        } else if constexpr (M_TOT <= 16) {
            hipLaunchKernelGGL((draft_densa_w8a16_wmma_splitk4_m16<M_TOT, K>),
                               dim3(uint32_t((K + 15) / 16)), dim3(128), 0, fluxo,
                               reinterpret_cast<const int8_t*>(w), esc, x, K, y);
            exigir_hip_draft_m16(hipGetLastError(), "draft_fc_wmma");
        } else {
            // Re-draft fc_hidden com M_TOT > 16 (ex.: 24, 32, 36, 48): fatiado em blocos de 16 linhas.
            constexpr int BLOCOS16 = M_TOT / 16;
            constexpr int RESTO = M_TOT % 16;
            for (int b = 0; b < BLOCOS16; ++b) {
                const size_t desl = size_t(b) * 16u * K;
                hipLaunchKernelGGL((draft_densa_w8a16_wmma_splitk4_m16<16, K>),
                                   dim3(uint32_t((K + 15) / 16)), dim3(128), 0, fluxo,
                                   reinterpret_cast<const int8_t*>(w), esc, x + desl, K, y + desl);
                exigir_hip_draft_m16(hipGetLastError(), "draft_fc_wmma_16_bloco");
            }
            if constexpr (RESTO > 0) {
                const size_t desl = size_t(BLOCOS16) * 16u * K;
                enfileirar_fc_m16<RESTO>(fluxo, x + desl, w, esc, nullptr, y + desl);
            }
        }
    }

    /**
     * Executa uma passada direta fora do grafo com hipEvents por família e imprime o resumo em stderr.
     *
     * @return void
     * @throws std::runtime_error erro HIP nos eventos ou lançamentos
     */
    void executar_perfil_uma_vez() {
        if (moe_sujo_) limpar_ticket_moe_();
        struct Tramo { FamiliaDraftPerfil fam; hipEvent_t ini; hipEvent_t fim; };
        std::vector<Tramo> tramos;
        tramos.reserve(128);
        auto destruir_tramos = [&]() noexcept {
            for (auto& t : tramos) {
                if (t.ini) { (void)hipEventDestroy(t.ini); t.ini = nullptr; }
                if (t.fim) { (void)hipEventDestroy(t.fim); t.fim = nullptr; }
            }
        };
        auto marcar = [&](FamiliaDraftPerfil fam, auto&& fn) {
            hipEvent_t e0 = nullptr, e1 = nullptr;
            try {
                exigir_hip_draft_m16(hipEventCreate(&e0), "profile draft ev0");
                exigir_hip_draft_m16(hipEventCreate(&e1), "profile draft ev1");
                exigir_hip_draft_m16(hipEventRecord(e0, nullptr), "profile draft rec0");
                fn();
                exigir_hip_draft_m16(hipEventRecord(e1, nullptr), "profile draft rec1");
                tramos.push_back({fam, e0, e1});
            } catch (...) {
                if (e1) (void)hipEventDestroy(e1);
                if (e0) (void)hipEventDestroy(e0);
                throw;
            }
        };
        double soma[PFD_TOTAL] = {};
        int cont[PFD_TOTAL] = {};
        float tot_ms = 0.0f;
        try {
            exigir_hip_draft_m16(hipEventRecord(ev_ini_, nullptr), "profile draft total start");
            enfileirar_cadeia_impl(nullptr, marcar);
            exigir_hip_draft_m16(hipEventRecord(ev_fim_, nullptr), "profile draft total end");
            exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "profile draft sync");
            for (auto& t : tramos) {
                float ms = 0.0f;
                exigir_hip_draft_m16(hipEventElapsedTime(&ms, t.ini, t.fim), "profile draft elapsed");
                soma[t.fam] += double(ms);
                cont[t.fam] += 1;
                (void)hipEventDestroy(t.ini);
                t.ini = nullptr;
                (void)hipEventDestroy(t.fim);
                t.fim = nullptr;
            }
            exigir_hip_draft_m16(hipEventElapsedTime(&tot_ms, ev_ini_, ev_fim_), "profile draft total elapsed");
        } catch (...) {
            destruir_tramos();
            moe_sujo_ = true;
            throw;
        }
        static const char* NOMES[PFD_TOTAL] = {
            "redraft", "prologo", "hc", "qsa_densas", "qsa_rec",
            "moe_rot_topk", "moe_gu", "moe_down", "cab_comum", "cab_cauda"
        };
        std::fprintf(stderr, "PERFIL_DRAFT_M16 J%d_R%d direto_total_ms=%.3f", V, R, double(tot_ms));
        for (int i = 0; i < PFD_TOTAL; ++i) std::fprintf(stderr, " %s=%.3f(%d)", NOMES[i], soma[i], cont[i]);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }

    /** Enfileira toda a cadeia no stream de captura sem instrumentação. */
    void enfileirar_cadeia(hipStream_t fluxo) {
        auto sem_perfil = [](FamiliaDraftPerfil, auto&& fn) { fn(); };
        enfileirar_cadeia_impl(fluxo, sem_perfil);
    }

    /**
     * Enfileira um passo especulativo completo d ∈ {0, 1, 2} (M = V linhas) no stream indicado.
     *
     * @tparam PASSO índice do passo (0 = d1, 1 = d2, 2 = d3)
     * @tparam Envolver functor de instrumentação opcional
     * @param fluxo stream HIP
     * @param res_ant resíduo pós-MoE do passo anterior (ignorado quando PASSO == 0)
     * @param res_novo destino do resíduo pós-MoE deste passo (gravado quando PASSO < 2)
     * @param envolver functor de profiling
     * @return void
     */
    template <int PASSO, class Envolver>
    void enfileirar_passo_draft(hipStream_t fluxo, const float* res_ant, float* res_novo, Envolver&& envolver) {
        using namespace megakernel::lote_real_m16;
        constexpr int M = V;
        constexpr int R_SEMLDS = (M <= 2) ? 2 : 1;
        auto blocos_densa_sem_lds = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 4 * R_SEMLDS;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        // A) Prólogo MTP fundido: (embedding + pre_fc_norm_emb) -> fc_emb / norm_hid -> fc_hid -> (soma + hc_attn_norm)
        envolver(PFD_PROLOGO, [&] {
            hipLaunchKernelGGL((draft_embedding_normar_lote_m16<V, R, PASSO>), dim3(uint32_t(M)), dim3(128), 0, fluxo,
                               banco_, pesos_.embed_peso, pesos_.embed_escala, pesos_.pre_fc_norm_emb,
                               pesos_.pre_fc_norm_emb_f32, arena_.norm_emb);
            checar("draft_embedding_normar");

            enfileirar_fc_m16<M>(fluxo, arena_.norm_emb, pesos_.fc_emb_peso, pesos_.fc_emb_escala,
                                 pesos_.fc_emb_escala_e8m0, arena_.fc_emb);

            hipLaunchKernelGGL((draft_normar_hid_lote_m16<V, R, PASSO>), dim3(uint32_t(M)), dim3(128), 0, fluxo,
                               banco_, res_ant, pesos_.pre_fc_norm_hid, pesos_.pre_fc_norm_hid_f32, arena_.norm_hid);
            checar("draft_normar_hid");

            enfileirar_fc_m16<M * dimensoes_modelo::HC_RAMOS>(fluxo, arena_.norm_hid, pesos_.fc_hid_peso,
                                                              pesos_.fc_hid_escala, pesos_.fc_hid_escala_e8m0,
                                                              arena_.fc_hid);

            hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, uint32_t(M)), dim3(256), 0, fluxo,
                               arena_.fc_hid, arena_.fc_emb, arena_.residuo_a, pesos_.hc_attn.norma, arena_.hc_norm);
            checar("draft_somar_prologo_normar_hc");
        });

        // B) HC_attn (down -> up+misturar; norma inicial já fundida no prólogo)
        envolver(PFD_HC, [&] {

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
        });

        // C) QSA da camada única MTP (entrada -> preparar rope+1 -> pontuar+selecionar -> atender -> combinar -> o_proj)
        envolver(PFD_QSA_DENSAS, [&] {
            if (pesos_.mxfp4_densas) {
                hipLaunchKernelGGL(
                    (draft_densa_w4a16_wmma_m16<M, dimensoes_modelo::OCULTO, 8>),
                    dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0, fluxo,
                    reinterpret_cast<const uint8_t*>(pesos_.qsa_ent_peso), pesos_.qsa_ent_escala_e8m0, arena_.hc_mix,
                    dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada);
                checar("draft_qsa_entrada_w4a16");
            } else {
                hipLaunchKernelGGL(
                    (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, R_SEMLDS>),
                    dim3(blocos_densa_sem_lds(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)), dim3(128), 0, fluxo,
                    pesos_.qsa_ent_peso, pesos_.qsa_ent_escala, arena_.hc_mix, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA,
                    arena_.qsa_entrada, static_cast<uint16_t*>(nullptr));
                checar("draft_qsa_entrada");
            }
        });

        envolver(PFD_QSA_REC, [&] {
            constexpr uint32_t ITENS_QSA_PREP =
                uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
            hipLaunchKernelGGL((draft_qsa_preparar_lote_m16<V, R, PASSO>), dim3(ITENS_QSA_PREP, uint32_t(M)), dim3(32), 0, fluxo,
                               banco_, pesos_.qsa_pesos, arena_.qsa_entrada, arena_.qsa_q, arena_.qsa_iq);
            checar("draft_qsa_preparar");

            hipLaunchKernelGGL((draft_qsa_pontuar_lote_m16<V, PASSO>), dim3(40u, uint32_t(M)), dim3(256), 0,
                               fluxo, banco_, arena_.qsa_iq, arena_.qsa_escores);
            checar("draft_qsa_pontuar");

            hipLaunchKernelGGL((draft_qsa_selecionar_lote_m16<V, PASSO>), dim3(uint32_t(M)), dim3(256), 0,
                               fluxo, banco_, arena_.qsa_escores, arena_.qsa_ids, arena_.qsa_contagem);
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
        });

        envolver(PFD_QSA_DENSAS, [&] {
            if (pesos_.mxfp4_densas) {
                hipLaunchKernelGGL(
                    (draft_densa_w4a16_wmma_splitk4_m16<M, dimensoes_modelo::ATENCAO_DIM>),
                    dim3(uint32_t((dimensoes_modelo::OCULTO + 15) / 16)), dim3(128), 0, fluxo,
                    reinterpret_cast<const uint8_t*>(pesos_.qsa_sai_peso), pesos_.qsa_sai_escala_e8m0, arena_.qsa_y,
                    dimensoes_modelo::OCULTO, arena_.qsa_o);
                checar("draft_qsa_o_proj_w4a16");
            } else {
                hipLaunchKernelGGL(
                    (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::ATENCAO_DIM, f3_qsahc::GEMV_F32, R_SEMLDS>),
                    dim3(blocos_densa_sem_lds(dimensoes_modelo::OCULTO)), dim3(128), 0, fluxo,
                    pesos_.qsa_sai_peso, pesos_.qsa_sai_escala, arena_.qsa_y, dimensoes_modelo::OCULTO,
                    arena_.qsa_o, static_cast<uint16_t*>(nullptr));
                checar("draft_qsa_o_proj");
            }
        });

        // D) HC_mlp (combinar QSA + normar -> down 324 WMMA S=8 -> up+misturar WMMA K=320 LDS)
        envolver(PFD_HC, [&] {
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
        });

        // E) MoE do draft (roteador+topk fundido via ticket com cargas NT; W4A16 no modo=5, W8A16 nos demais)
        envolver(PFD_MOE_ROT_TOPK, [&] {
            hipLaunchKernelGGL((draft_moe_rotear_topk_fundido_lote_m16<V>),
                               dim3(uint32_t(f3moe::N_EXPERTS / 8 + 1)), dim3(256), 0, fluxo,
                               arena_.hc_mix, pesos_.moe_router, pesos_.moe_shared_gate, arena_.moe_logits,
                               moe_ticket_dev_, arena_.moe_tabela, arena_.moe_ids, arena_.moe_pesos,
                               pesos_.mxfp4_moe ? arena_.moe_lista : nullptr,
                               pesos_.mxfp4_moe ? arena_.moe_x_fp16 : nullptr);
            checar("draft_moe_rotear_topk_fundido");
        });

        constexpr uint32_t MAX_ITENS_MOE_DRAFT_W4 = uint32_t((1 + V * int(dimensoes_modelo::TOPK)) * 4);
        constexpr uint32_t GRID_MOE_DRAFT_W4 = (MAX_ITENS_MOE_DRAFT_W4 < 200u) ? MAX_ITENS_MOE_DRAFT_W4 : 200u;

        envolver(PFD_MOE_GU, [&] {
            if (pesos_.mxfp4_moe) {
                hipLaunchKernelGGL((moe_gate_up_hibrido_lote_m16<1>), dim3(GRID_MOE_DRAFT_W4), dim3(128), 0, fluxo,
                                   pesos_.moe_banco_w4, arena_.moe_tabela, arena_.moe_lista, arena_.moe_x_fp16,
                                   reinterpret_cast<_Float16*>(arena_.moe_h));
                checar("draft_moe_gate_up_w4");
            } else {
                hipLaunchKernelGGL((draft_moe_gate_up_w8_lote_m16<V>), dim3(120u), dim3(128), 0, fluxo,
                                   arena_.hc_mix, arena_.moe_tabela, pesos_.moe_gate_peso, pesos_.moe_gate_escala,
                                   pesos_.moe_up_peso, pesos_.moe_up_escala, arena_.moe_h);
                checar("draft_moe_gate_up_w8");
            }
        });

        envolver(PFD_MOE_DOWN, [&] {
            if (pesos_.mxfp4_moe) {
                hipLaunchKernelGGL((moe_down_hibrido_lote_m16<1>), dim3(GRID_MOE_DRAFT_W4), dim3(128), 0, fluxo,
                                   pesos_.moe_banco_w4, arena_.moe_tabela, arena_.moe_lista,
                                   reinterpret_cast<const _Float16*>(arena_.moe_h), arena_.moe_y_slot);
                checar("draft_moe_down_w4");
            } else {
                hipLaunchKernelGGL((draft_moe_down_w8_lote_m16<V>), dim3(120u), dim3(128), 0, fluxo,
                                   arena_.moe_tabela, arena_.moe_h, pesos_.moe_down_peso, pesos_.moe_down_escala,
                                   arena_.moe_y_slot);
                checar("draft_moe_down_w8");
            }
        });

        // F) Fusão L2 pos-MoE (4, M) × 256 + HC_final
        envolver(PFD_HC, [&] {
            constexpr bool GRAVAR_RES = (PASSO + 1 < DRAFT_PASSOS_MTP);
            hipLaunchKernelGGL((draft_hc_combinar_normar_pos_moe_m16<GRAVAR_RES>),
                               dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0,
                               fluxo, arena_.moe_tabela, arena_.moe_y_slot, arena_.residuo_b, arena_.hc_inject,
                               res_novo, pesos_.hc_final.norma, arena_.hc_norm);
            checar("draft_hc_pos_moe_norm_final");

            hipLaunchKernelGGL(
                (draft_densa_w8a16_valu_sem_lds_m16<M, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, 1, 2>),
                dim3(uint32_t((f3_qsahc::LOWRANK + 1) / 2)), dim3(64), 0, fluxo,
                pesos_.hc_final.down_peso, pesos_.hc_final.down_escala, arena_.hc_norm,
                f3_qsahc::LOWRANK, static_cast<float*>(nullptr), arena_.hc_silu);
            checar("draft_hc_final_down_sem_lds");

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
        });

        // G) Cabeça Podada (base MXFP4 padrão 65.536 na Frente Q1 ou F16 dot2 INT8 nos demais + cauda privada + argmax)
        const int32_t partes_cauda = banco_.partes_podadas - banco_.partes_comuns;
        envolver(PFD_CABECA_COMUM, [&] {
            if (pesos_.cabeca_base_mxfp4) {
                const auto& cm = *pesos_.cabeca_base_mxfp4;
                hipLaunchKernelGGL((draft_cabeca_base_mxfp4_lote_m16<V>), dim3(uint32_t(cm.partes_mx)), dim3(256), 0,
                                   fluxo, arena_.hc_mix, cm.peso_mx, cm.escala_mx, cm.mapa_mx, cm.n_base,
                                   banco_.partes_podadas, arena_.argmax_val, arena_.argmax_idx);
                checar("draft_cabeca_base_mxfp4");
            } else {
                hipLaunchKernelGGL(draft_cabeca_converter_x_f16, dim3(uint32_t(V)), dim3(256), 0, fluxo,
                                   arena_.hc_mix, arena_.cabeca_x_f16);
                checar("draft_cabeca_converter_x_f16");

                hipLaunchKernelGGL((draft_cabeca_base_comum_lote_m16<V>), dim3(uint32_t(banco_.partes_comuns)), dim3(128),
                                   0, fluxo, banco_, arena_.cabeca_x_f16, arena_.argmax_val, arena_.argmax_idx);
                checar("draft_cabeca_base_comum");
            }
        });

        envolver(PFD_CABECA_CAUDA, [&] {
            if (partes_cauda > 0) {
                if (pesos_.cabeca_base_mxfp4) {
                    hipLaunchKernelGGL((draft_cabeca_cauda_valu_sem_lds_lote_m16<V>),
                                       dim3(uint32_t(partes_cauda), uint32_t(V)), dim3(128), 0, fluxo,
                                       banco_, arena_.hc_mix, n_cauda_linhas_, arena_.argmax_val, arena_.argmax_idx);
                    checar("draft_cabeca_cauda_valu_sem_lds");
                } else {
                    hipLaunchKernelGGL((draft_cabeca_cauda_privada_lote_m16<V>),
                                       dim3(uint32_t(partes_cauda), uint32_t(V)), dim3(128), 0, fluxo,
                                       banco_, arena_.cabeca_x_f16, arena_.argmax_val, arena_.argmax_idx);
                    checar("draft_cabeca_cauda_privada");
                }
            }
            hipLaunchKernelGGL((draft_argmax_final_lote_m16<V, PASSO>), dim3(uint32_t(V)), dim3(128), 0, fluxo,
                               banco_, arena_.argmax_val, arena_.argmax_idx);
            checar("draft_argmax_final");
        });
    }

    /**
     * Enfileira o re-draft opcional (R > 0: prólogo + HC_attn + QSA entrada + QSA preparar rope+1) seguido de d1..d3.
     *
     * @tparam Envolver functor de instrumentação opcional
     * @param fluxo stream HIP
     * @param envolver functor de profiling
     * @return void
     */
    template <class Envolver>
    void enfileirar_cadeia_impl(hipStream_t fluxo, Envolver&& envolver) {
        using namespace megakernel::lote_real_m16;
        auto checar = [](const char* etapa) { exigir_hip_draft_m16(hipGetLastError(), etapa); };

        // 0) Re-draft fundido opcional (R ∈ {1, 2, 3}): preenche K, V, raw e comp nos caches QSA do draft.
        if constexpr (R > 0) {
            constexpr int MR = R * V;
            envolver(PFD_REDRAFT, [&] {
                hipLaunchKernelGGL((draft_embedding_normar_lote_m16<V, R, -1>), dim3(uint32_t(MR)), dim3(128), 0, fluxo,
                                   banco_, pesos_.embed_peso, pesos_.embed_escala, pesos_.pre_fc_norm_emb,
                                   pesos_.pre_fc_norm_emb_f32, arena_.norm_emb);
                checar("redraft_embedding_normar");

                enfileirar_fc_m16<MR>(fluxo, arena_.norm_emb, pesos_.fc_emb_peso, pesos_.fc_emb_escala,
                                      pesos_.fc_emb_escala_e8m0, arena_.fc_emb);

                hipLaunchKernelGGL((draft_normar_hid_lote_m16<V, R, -1>), dim3(uint32_t(MR)), dim3(128), 0, fluxo,
                                   banco_, static_cast<const float*>(nullptr), pesos_.pre_fc_norm_hid,
                                   pesos_.pre_fc_norm_hid_f32, arena_.norm_hid);
                checar("redraft_normar_hid");

                enfileirar_fc_m16<MR * dimensoes_modelo::HC_RAMOS>(fluxo, arena_.norm_hid, pesos_.fc_hid_peso,
                                                                   pesos_.fc_hid_escala, pesos_.fc_hid_escala_e8m0,
                                                                   arena_.fc_hid);

                hipLaunchKernelGGL(draft_somar_prologo_normar_hc_lote_m16, dim3(4u, uint32_t(MR)), dim3(256), 0, fluxo,
                                   arena_.fc_hid, arena_.fc_emb, arena_.residuo_a, pesos_.hc_attn.norma,
                                   arena_.hc_norm);
                checar("redraft_somar_prologo_normar_hc");

                if constexpr (MR <= 4) {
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
                } else {
                    hipLaunchKernelGGL((draft_hc_baixo_wmma_s8_m16<MR>),
                                       dim3(uint32_t((dimensoes_modelo::HC_LINHAS_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                                       pesos_.hc_attn.down_peso, pesos_.hc_attn.down_escala, arena_.hc_norm,
                                       dimensoes_modelo::HC_LINHAS_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("redraft_hc_attn_down_wmma");

                    hipLaunchKernelGGL((draft_hc_cima_wmma_m16<MR>), dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)),
                                       dim3(256), 0, fluxo, pesos_.hc_attn.up_peso, pesos_.hc_attn.up_escala,
                                       arena_.hc_silu, arena_.hc_norm, arena_.hc_mix);
                    checar("redraft_hc_attn_up_wmma");
                }

                if (pesos_.mxfp4_densas) {
                    hipLaunchKernelGGL(
                        (draft_densa_w4a16_wmma_m16<MR, dimensoes_modelo::OCULTO, 8>),
                        dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0, fluxo,
                        reinterpret_cast<const uint8_t*>(pesos_.qsa_ent_peso), pesos_.qsa_ent_escala_e8m0,
                        arena_.hc_mix, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada);
                    checar("redraft_qsa_entrada_w4a16");
                } else if constexpr (MR <= 4) {
                    constexpr int R_RD_SL = (MR <= 2) ? 2 : 1;
                    const uint32_t blks_rd = uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 4 * R_RD_SL - 1) / (4 * R_RD_SL));
                    hipLaunchKernelGGL(
                        (draft_densa_w8a16_valu_sem_lds_m16<MR, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, R_RD_SL>),
                        dim3(blks_rd), dim3(128), 0, fluxo,
                        pesos_.qsa_ent_peso, pesos_.qsa_ent_escala, arena_.hc_mix,
                        dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada, static_cast<uint16_t*>(nullptr));
                    checar("redraft_qsa_entrada");
                } else {
                    constexpr int R_DENSA = (MR <= 8) ? 2 : 1;
                    constexpr uint32_t blks_rd =
                        uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 4 * R_DENSA - 1) / (4 * R_DENSA));
                    hipLaunchKernelGGL(
                        (draft_densa_w8a16_valu_m16<MR, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32>),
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
            });
        }

        // 1..3) Passos especulativos d1, d2, d3 encadeados na GPU (sem volta ao HOST).
        // Nota: d1 grava o resíduo pós-MoE em arena_.fc_hid (já livre após o prólogo de d1, nunca tocado no resto do
        // passo!) para que d2 leia arena_.fc_hid em draft_normar_hid sem colidir com residuo_a/residuo_b!
        // Como draft_normar_hid de d2 lê arena_.fc_hid ANTES de enfileirar_fc_m16(fc_hid) sobrescrever arena_.fc_hid,
        // isso é 100% seguro, sem alocação extra! Mesmo esquema para d2 -> d3!
        enfileirar_passo_draft<0>(fluxo, nullptr, arena_.fc_hid, envolver);
        enfileirar_passo_draft<1>(fluxo, arena_.fc_hid, arena_.fc_hid, envolver);
        enfileirar_passo_draft<2>(fluxo, arena_.fc_hid, nullptr, envolver);
    }

    /** Restaura moe_ticket_dev_ após execução interrompida por exceção. */
    void limpar_ticket_moe_() {
        if (moe_ticket_dev_) {
            exigir_hip_draft_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "draft reset moe_ticket");
        }
        moe_sujo_ = false;
    }

    void* sessao_;
    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    PesosModeloDraftM16 pesos_;
    lote_real_m16::BancoVagasDraftM16<V> banco_;
    lote_real_m16::ArenaDraftM16 arena_;
    hipGraph_t grafo_ = nullptr;
    hipGraphExec_t grafo_exec_ = nullptr;
    unsigned int* moe_ticket_dev_ = nullptr;
    bool moe_sujo_ = false;
    hipEvent_t ev_ini_ = nullptr;
    hipEvent_t ev_fim_ = nullptr;
    double ultimo_ms_ = 0.0;
    int32_t n_cauda_linhas_ = 0;
    bool perfil_ativo_ = false;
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
 * Executor dedicado HIP + hipGraph_t para `redraft-m<R>` avulso (1 vaga, R ∈ {1, 2, 3}), fora do persistente.hsaco,
 * fatiado na ArenaM8B (0 B de VRAM extra). Em R == 1 o HC roda em VALU sem LDS (HC_up em WMMA no Qwen4, LOWRANK = 256),
 * e com R ≥ 2 tanto o fc_hidden (4·R linhas) quanto o HC usam WMMA, então o re-draft não é δ = 0 contra o persistente
 * nem contra o re-draft fundido de ExecutorDraftLoteHIP em R = 2..3.
 *
 * @tparam R linhas de re-draft (1, 2 ou 3)
 * @llmdoc Roda em ~0,3–0,4 ms no stream nulo sem overhead do agendador persistente, permitindo que todas as vagas
 *   converjam em `draft-passo-m1x3-podada-j{2,3,4}` logo em seguida.
 */
template <int R>
class ExecutorRedraftAvulsoHIP final : public ExecutorServe {
    static_assert(R >= 1 && R <= 3, "ExecutorRedraftAvulsoHIP: R in 1..3");

public:
    uint64_t lancamentos = 0;   ///< quantidade de execuções realizadas
    double captura_ms = 0.0;    ///< tempo gasto na captura do hipGraphExec_t (ms)

    /**
     * Constrói o executor dedicado de re-draft fatiando a ArenaDraftM16 (V = 1, R) dentro da ArenaM8B existente.
     *
     * @param sessao handle da sessão dona dos bancos (o escrever passa pelo mk_escrever dela)
     * @param ls ligações do manifesto B1 `redraft-m<R>`
     * @param end endereços de dispositivo vinculados da vaga
     * @param pesos pesos compartilhados da camada única MTP
     * @param vaga ponteiros privados resolvidos da vaga
     * @param grupos_max_qsa contexto / 4
     * @param arena_base endereço base da ArenaM8B (alinhado a 256 B)
     * @param arena_bytes capacidade total da ArenaM8B em bytes
     * @throws std::runtime_error sessão nula, arena insuficiente ou falha dos eventos HIP
     */
    ExecutorRedraftAvulsoHIP(void* sessao,
                             const std::vector<Ligacao>& ls,
                             const std::vector<uint64_t>& end,
                             const PesosModeloDraftM16& pesos,
                             const lote_real_m16::PonteirosVagaDraftM16& vaga,
                             int32_t grupos_max_qsa,
                             uint64_t arena_base,
                             uint64_t arena_bytes,
                             float mscale_yarn = 1.0f)
        : sessao_(exigir_sessao_m16(sessao, "redraft M16: ")),
          ls_(ls),
          end_(end),
          pesos_(pesos),
          arena_(lote_real_m16::fatiar_arena_draft_m16(arena_base, arena_bytes, 1, R, grupos_max_qsa)) {
        banco_.vagas[0] = vaga;
        banco_.grupos_max_qsa = grupos_max_qsa;
        banco_.mscale_yarn = mscale_yarn;
        if ((vaga.qsa_k_escala != nullptr) != (vaga.qsa_v_escala != nullptr)) {
            throw std::invalid_argument("redraft M16: qsa_k_escala and qsa_v_escala pointers differ");
        }
        exigir_hip_draft_m16(hipEventCreate(&ev_ini_), "redraft create ev_ini");
        const hipError_t st_fim = hipEventCreate(&ev_fim_);
        if (st_fim != hipSuccess) {
            (void)hipEventDestroy(ev_ini_);
            ev_ini_ = nullptr;
            exigir_hip_draft_m16(st_fim, "redraft create ev_fim");
        }
    }

    ExecutorRedraftAvulsoHIP(const ExecutorRedraftAvulsoHIP&) = delete;
    ExecutorRedraftAvulsoHIP& operator=(const ExecutorRedraftAvulsoHIP&) = delete;

    /** Libera apenas o grafo HIP e eventos próprios; nunca libera VRAM da sessão. */
    ~ExecutorRedraftAvulsoHIP() override {
        if (grafo_exec_) (void)hipGraphExecDestroy(grafo_exec_);
        if (grafo_) (void)hipGraphDestroy(grafo_);
        if (ev_fim_) (void)hipEventDestroy(ev_fim_);
        if (ev_ini_) (void)hipEventDestroy(ev_ini_);
    }

    /** Captura os 10 kernels do re-draft em um único hipGraphExec_t. */
    void capturar() {
        if (grafo_exec_) return;
        const auto t0 = std::chrono::steady_clock::now();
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
        captura_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    /** @copydoc ExecutorServe::capacidade_entradas_lote */
    std::pair<size_t, size_t> capacidade_entradas_lote() const noexcept override {
        return {megakernel::lote::MAX_ESCRITAS_LOTE, megakernel::lote::MAX_COPIAS_LOTE};
    }

    /** @copydoc ExecutorServe::usa_lote_dispositivo */
    bool usa_lote_dispositivo() const noexcept override { return false; }

    /**
     * @copydoc ExecutorServe::escrever
     * @llmdoc Pelo mk_escrever da sessão, como o ExecutorHIP (escrever_pela_sessao_m16, executor_verify_m16_hip.h).
     */
    void escrever(uint32_t buffer, const void* dados, uint64_t bytes) override {
        escrever_pela_sessao_m16(sessao_, ls_.at(buffer), end_.at(buffer), dados, bytes, "redraft M16: ");
    }

    /**
     * @copydoc ExecutorServe::enfileirar_escrita
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_escrita_enfileirada, modo_serve.h).
     */
    void enfileirar_escrita(uint32_t buffer, const void* dados, uint64_t bytes) override {
        exigir_escrita_enfileirada(ls_.at(buffer), dados, bytes, "redraft M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)), dados, size_t(bytes), hipMemcpyHostToDevice,
                           nullptr),
            "redraft enfileirar_escrita H2D");
    }

    /**
     * @copydoc ExecutorServe::enfileirar_copia
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_copia_enfileirada, modo_serve.h).
     */
    void enfileirar_copia(uint32_t destino, uint32_t origem, uint64_t bytes) override {
        exigir_copia_enfileirada(ls_.at(destino), destino, ls_.at(origem), origem, bytes, "redraft M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(end_.at(destino)), reinterpret_cast<const void*>(end_.at(origem)),
                           size_t(bytes), hipMemcpyDeviceToDevice, nullptr),
            "redraft enfileirar_copia D2D");
    }

    /** @copydoc ExecutorServe::ler */
    void ler(uint32_t buffer, void* destino, uint64_t bytes) override {
        const auto& l = ls_.at(buffer);
        if (!destino || bytes > l.bytes) throw std::runtime_error("redraft M16: invalid synchronous read: " + l.nome);
        exigir_hip_draft_m16(
            hipMemcpy(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes), hipMemcpyDeviceToHost),
            "redraft read D2H");
    }

    /**
     * @copydoc ExecutorServe::enfileirar_leitura
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_leitura_enfileirada, modo_serve.h).
     */
    void enfileirar_leitura(uint32_t buffer, void* destino, uint64_t bytes) override {
        exigir_leitura_enfileirada(ls_.at(buffer), destino, bytes, "redraft M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes),
                           hipMemcpyDeviceToHost, nullptr),
            "redraft enfileirar_leitura D2H");
    }

    /** @copydoc ExecutorServe::zerar */
    void zerar(uint32_t buffer) override {
        const auto& l = ls_.at(buffer);
        exigir_hip_draft_m16(hipMemsetAsync(reinterpret_cast<void*>(end_.at(buffer)), 0, size_t(l.bytes), nullptr),
                             "redraft zero");
    }

    /** @copydoc ExecutorServe::preparar_engram */
    void preparar_engram(int64_t, const std::array<int64_t, 2>&) override {
        throw std::runtime_error("redraft M16: the re-draft does not use Engram");
    }

    /** @copydoc ExecutorServe::executar */
    void executar() override {
        if (!grafo_exec_) capturar();
        exigir_hip_draft_m16(hipEventRecord(ev_ini_, nullptr), "redraft ev_ini");
        exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "redraft launch sync");
        exigir_hip_draft_m16(hipEventRecord(ev_fim_, nullptr), "redraft ev_fim");
        exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "redraft sync");
        float ms = 0.0f;
        exigir_hip_draft_m16(hipEventElapsedTime(&ms, ev_ini_, ev_fim_), "redraft elapsed");
        ultimo_ms_ = double(ms);
        ++lancamentos;
    }

    /** @copydoc ExecutorServe::enfileirar_execucao */
    void enfileirar_execucao() override {
        if (!grafo_exec_) capturar();
        exigir_hip_draft_m16(hipGraphLaunch(grafo_exec_, nullptr), "redraft launch");
        ++lancamentos;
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
        ++lancamentos;
    }

    /** @copydoc ExecutorServe::ultimo_kernel_ms */
    double ultimo_kernel_ms() const override { return ultimo_ms_; }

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

        if (pesos_.fc_emb_escala_e8m0) {
            hipLaunchKernelGGL((draft_densa_w4a16_wmma_splitk4_m16<MR, dimensoes_modelo::OCULTO>),
                               dim3(uint32_t((dimensoes_modelo::OCULTO + 15) / 16)), dim3(128), 0, fluxo,
                               pesos_.fc_emb_peso, pesos_.fc_emb_escala_e8m0, arena_.norm_emb,
                               dimensoes_modelo::OCULTO, arena_.fc_emb);
            checar("redraft_av_fc_emb_w4a16");
        } else {
            hipLaunchKernelGGL((draft_fc_lds_lote_m16<MR>), dim3(uint32_t(dimensoes_modelo::OCULTO / 32)), dim3(128), 0,
                               fluxo, arena_.norm_emb, pesos_.fc_emb_peso, pesos_.fc_emb_escala, arena_.fc_emb);
            checar("redraft_av_fc_emb");
        }

        hipLaunchKernelGGL((draft_normar_hid_lote_m16<1, R, -1>), dim3(uint32_t(MR)), dim3(128), 0, fluxo,
                           banco_, static_cast<const float*>(nullptr), pesos_.pre_fc_norm_hid,
                           pesos_.pre_fc_norm_hid_f32, arena_.norm_hid);
        checar("redraft_av_norm_hid");

        constexpr int MH = MR * dimensoes_modelo::HC_RAMOS;  // 4, 8 ou 12
        if (pesos_.fc_hid_escala_e8m0) {
            hipLaunchKernelGGL((draft_densa_w4a16_wmma_splitk4_m16<MH, dimensoes_modelo::OCULTO>),
                               dim3(uint32_t((dimensoes_modelo::OCULTO + 15) / 16)), dim3(128), 0, fluxo,
                               pesos_.fc_hid_peso, pesos_.fc_hid_escala_e8m0, arena_.norm_hid,
                               dimensoes_modelo::OCULTO, arena_.fc_hid);
            checar("redraft_av_fc_hid_w4a16");
        } else if constexpr (MH <= 4) {
            hipLaunchKernelGGL((draft_fc_lds_lote_m16<MH>), dim3(uint32_t(dimensoes_modelo::OCULTO / 32)), dim3(128), 0,
                               fluxo, arena_.norm_hid, pesos_.fc_hid_peso, pesos_.fc_hid_escala, arena_.fc_hid);
            checar("redraft_av_fc_hid_lds");
        } else {
            hipLaunchKernelGGL((draft_densa_w8a16_wmma_splitk4_m16<MH, dimensoes_modelo::OCULTO>),
                               dim3(uint32_t((dimensoes_modelo::OCULTO + 15) / 16)), dim3(128), 0, fluxo,
                               reinterpret_cast<const int8_t*>(pesos_.fc_hid_peso), pesos_.fc_hid_escala,
                               arena_.norm_hid, dimensoes_modelo::OCULTO, arena_.fc_hid);
            checar("redraft_av_fc_hid_wmma");
        }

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
            hipLaunchKernelGGL(
                (draft_densa_w4a16_wmma_m16<MR, dimensoes_modelo::OCULTO, 8>),
                dim3(uint32_t((dimensoes_modelo::ATENCAO_LINHAS_ENTRADA + 127) / 128)), dim3(256), 0, fluxo,
                reinterpret_cast<const uint8_t*>(pesos_.qsa_ent_peso), pesos_.qsa_ent_escala_e8m0, arena_.hc_mix,
                dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, arena_.qsa_entrada);
            checar("redraft_av_qsa_ent_w4a16");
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

    void* sessao_;
    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    PesosModeloDraftM16 pesos_;
    lote_real_m16::BancoVagasDraftM16<1> banco_{};
    lote_real_m16::ArenaDraftM16 arena_;
    hipGraph_t grafo_ = nullptr;
    hipGraphExec_t grafo_exec_ = nullptr;
    hipEvent_t ev_ini_ = nullptr;
    hipEvent_t ev_fim_ = nullptr;
    double ultimo_ms_ = 0.0;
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
 * Executor dedicado HIP para `publicar-m4` em V ∈ {1..4} vagas fora do persistente.hsaco (1 kernel, ~15 µs, δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @llmdoc Não precisa de ArenaM8B nem de persistente.hsaco: elimina 100% o risco de TIMEOUT_RESIDENCIA em publicar-m4.
 */
template <int V>
class ExecutorPublicarLoteHIP final : public ExecutorServe {
    static_assert(V >= 1 && V <= lote_real_m16::VAGAS_MAXIMAS, "ExecutorPublicarLoteHIP: V in 1..4");

public:
    uint64_t lancamentos = 0;
    double captura_ms = 0.0;

    /**
     * Constrói o executor com os ponteiros já resolvidos das V vagas.
     *
     * @param sessao handle da sessão dona dos bancos (o escrever passa pelo mk_escrever dela)
     * @param ls ligações do programa (B1 `publicar-m4` ou conjunto)
     * @param end endereços de dispositivo das ligações (mesma ordem de ls)
     * @param banco conv_entrada, ple_conv_state e num_bonus de cada vaga
     * @throws std::runtime_error sessão nula ou falha dos eventos HIP
     */
    ExecutorPublicarLoteHIP(void* sessao,
                            const std::vector<Ligacao>& ls,
                            const std::vector<uint64_t>& end,
                            const lote_real_m16::BancoVagasPublicarM16<V>& banco)
        : sessao_(exigir_sessao_m16(sessao, "publicar M16: ")), ls_(ls), end_(end), banco_(banco) {
        exigir_hip_draft_m16(hipEventCreate(&ev_ini_), "publicar ev_ini");
        const hipError_t st_fim = hipEventCreate(&ev_fim_);
        if (st_fim != hipSuccess) {
            (void)hipEventDestroy(ev_ini_);
            ev_ini_ = nullptr;
            exigir_hip_draft_m16(st_fim, "publicar ev_fim");
        }
    }

    ExecutorPublicarLoteHIP(const ExecutorPublicarLoteHIP&) = delete;
    ExecutorPublicarLoteHIP& operator=(const ExecutorPublicarLoteHIP&) = delete;

    ~ExecutorPublicarLoteHIP() override {
        if (ev_fim_) (void)hipEventDestroy(ev_fim_);
        if (ev_ini_) (void)hipEventDestroy(ev_ini_);
    }

    /** Sem captura necessária (1 único kernel leve). */
    void capturar() { captura_ms = 0.0; }

    /** @copydoc ExecutorServe::capacidade_entradas_lote */
    std::pair<size_t, size_t> capacidade_entradas_lote() const noexcept override {
        return {megakernel::lote::MAX_ESCRITAS_LOTE, megakernel::lote::MAX_COPIAS_LOTE};
    }

    /** @copydoc ExecutorServe::usa_lote_dispositivo */
    bool usa_lote_dispositivo() const noexcept override { return false; }

    /**
     * @copydoc ExecutorServe::escrever
     * @llmdoc Pelo mk_escrever da sessão, como o ExecutorHIP (escrever_pela_sessao_m16, executor_verify_m16_hip.h).
     */
    void escrever(uint32_t buffer, const void* dados, uint64_t bytes) override {
        escrever_pela_sessao_m16(sessao_, ls_.at(buffer), end_.at(buffer), dados, bytes, "publicar M16: ");
    }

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

    /**
     * @copydoc ExecutorServe::enfileirar_copia
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_copia_enfileirada, modo_serve.h).
     */
    void enfileirar_copia(uint32_t destino, uint32_t origem, uint64_t bytes) override {
        exigir_copia_enfileirada(ls_.at(destino), destino, ls_.at(origem), origem, bytes, "publicar M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(reinterpret_cast<void*>(end_.at(destino)), reinterpret_cast<const void*>(end_.at(origem)),
                           size_t(bytes), hipMemcpyDeviceToDevice, nullptr),
            "publicar D2D");
    }

    /** @copydoc ExecutorServe::ler */
    void ler(uint32_t buffer, void* destino, uint64_t bytes) override {
        const auto& l = ls_.at(buffer);
        if (!destino || bytes > l.bytes) throw std::runtime_error("publicar M16: invalid read: " + l.nome);
        exigir_hip_draft_m16(
            hipMemcpy(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes), hipMemcpyDeviceToHost),
            "publicar D2H");
    }

    /**
     * @copydoc ExecutorServe::enfileirar_leitura
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_leitura_enfileirada, modo_serve.h).
     */
    void enfileirar_leitura(uint32_t buffer, void* destino, uint64_t bytes) override {
        exigir_leitura_enfileirada(ls_.at(buffer), destino, bytes, "publicar M16: ");
        exigir_hip_draft_m16(
            hipMemcpyAsync(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes),
                           hipMemcpyDeviceToHost, nullptr),
            "publicar D2H async");
    }

    /** @copydoc ExecutorServe::zerar */
    void zerar(uint32_t buffer) override {
        const auto& l = ls_.at(buffer);
        exigir_hip_draft_m16(hipMemsetAsync(reinterpret_cast<void*>(end_.at(buffer)), 0, size_t(l.bytes), nullptr),
                             "publicar zero");
    }

    /** @copydoc ExecutorServe::preparar_engram */
    void preparar_engram(int64_t, const std::array<int64_t, 2>&) override {
        throw std::runtime_error("publicar M16: does not use Engram");
    }

    /** @copydoc ExecutorServe::executar */
    void executar() override {
        exigir_hip_draft_m16(hipEventRecord(ev_ini_, nullptr), "publicar ev_ini");
        lancar_kernel();
        exigir_hip_draft_m16(hipEventRecord(ev_fim_, nullptr), "publicar ev_fim");
        exigir_hip_draft_m16(hipStreamSynchronize(nullptr), "publicar sync");
        float ms = 0.0f;
        exigir_hip_draft_m16(hipEventElapsedTime(&ms, ev_ini_, ev_fim_), "publicar elapsed");
        ultimo_ms_ = double(ms);
        ++lancamentos;
    }

    /** @copydoc ExecutorServe::enfileirar_execucao */
    void enfileirar_execucao() override {
        lancar_kernel();
        ++lancamentos;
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
            throw std::runtime_error("publicar M16: entradas excedem EntradasLoteGPU");
        megakernel::lote::EntradasLoteGPU pacote{};
        size_t iw = 0;
        for (size_t i = 0; i < n_escritas; ++i) {
            const auto& w = escritas[i];
            if (!w.dados && !w.bytes) continue;
            exigir_escrita_imediata(ls_.at(w.buffer), w.dados, w.bytes, sizeof(pacote.escritas[0].dados),
                                    "publicar M16: ");
            auto& dst = pacote.escritas[iw++];
            dst.destino = end_.at(w.buffer);
            dst.palavras = uint32_t(w.bytes / 4u);
            std::memcpy(dst.dados, w.dados, size_t(w.bytes));
        }
        size_t ic = 0;
        for (size_t i = 0; i < n_copias; ++i) {
            const auto& cp = copias[i];
            if (!cp.origem && !cp.bytes) continue;
            exigir_copia_entrada(ls_.at(cp.buffer), cp.origem, cp.bytes, "publicar M16: ");
            const uint64_t destino = end_.at(cp.buffer);
            pacote.copias[ic++] = {destino, cp.origem, uint64_t(cp.bytes / 4u),
                                   uint32_t((destino % 16u == 0u) && (cp.origem % 16u == 0u) && (cp.bytes % 16u == 0u)),
                                   0u};
        }
        if (iw > 0u || ic > 0u) {
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote);
            exigir_hip_draft_m16(hipGetLastError(), "aplicar_entradas_publicar_m16");
        }
        lancar_kernel();
        ++lancamentos;
    }

    /** @copydoc ExecutorServe::ultimo_kernel_ms */
    double ultimo_kernel_ms() const override { return ultimo_ms_; }

private:
    void lancar_kernel() {
        constexpr uint32_t BLOCOS = uint32_t((dimensoes_modelo::HC_LARGURA + 255) / 256);
        hipLaunchKernelGGL((lote_real_m16::publicar_ple_lote_m16<V>), dim3(BLOCOS, uint32_t(V)), dim3(256), 0, nullptr,
                           banco_);
        exigir_hip_draft_m16(hipGetLastError(), "publicar_ple_lote_m16");
    }

    void* sessao_;
    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    lote_real_m16::BancoVagasPublicarM16<V> banco_;
    hipEvent_t ev_ini_ = nullptr;
    hipEvent_t ev_fim_ = nullptr;
    double ultimo_ms_ = 0.0;
};

}  // namespace megakernel::host_win
