/**
 * Executor dedicado HIP + hipGraph_t para verify-m4 em lote real M = 4·V (V ∈ {1, 2, 3, 4}).
 *
 * Responsabilidades:
 * - resolver todos os pesos compartilhados das 48 camadas (HC, PLE, GDN, QSA, MoE, hc_final, lm_head, embedding) a
 *   partir das ligações do manifesto B1 verify-m4 e dos bancos já carregados;
 * - resolver os ponteiros de entrada, estado persistente e saída de cada vaga ativa do conjunto (BancoVagasVerifyM16<V>);
 * - fatiar a ArenaVerifyM16 dentro da ArenaM8B já residente;
 *   os planos da triagem do lm_head e os bancos dela são próprios;
 * - capturar a cadeia completa de 48 camadas + cabeça + verificação MTP em um único hipGraphExec_t na subida;
 * - implementar ExecutorServe (incluindo enfileirar_execucao_com_entradas_n até 8 escritas + 4 cópias D2D) para
 *   plugagem direta nos conjuntos J4 e subconjuntos J2/J3 do CoordenadorLote sem alterar lote_justaposto.h.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por mk395_host.cpp (unidade HIP do motor).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "modo_serve.h"
#include "estado_vaga_qwen_hip.h"
#include "../native/gfx1151/modelos/propriedades_modelo.h"
#include "../native/gfx1151/sessao_runtime.h"
#include "../native/gfx1151/lote_real_m16/memoria_m16.h"
#include "../native/gfx1151/lote_real_m16/densas_hc_m16.h"
#include "../native/gfx1151/lote_real_m16/lancamento_m16.h"
#include "../native/gfx1151/lote_real_m16/recorrencias_m16.h"
#include "../native/gfx1151/lote_real_m16/moe_m16.h"
#include "../native/gfx1151/lote_real_m16/draft_m16.h"
#include "../native/gfx1151/amostragem_espalhada_m16.h"
#include "../native/gfx1151/lote_real_m16/cabeca_triagem_m16.h"
#include "../native/gfx1151/dflash2/contratos_dflash2.h"

namespace megakernel::host_win {

/**
 * Aplica até 8 escritas imediatas e 4 cópias D2D no stream nulo antes do hipGraphLaunch do verify/draft M = 4·V, e
 * opcionalmente restaura tri_inf/tri_ticket para o estado inicial (INT32_MIN / 0) sem lançamento adicional.
 *
 * @param entradas pacote EntradasLoteGPU copiado por valor no kernarg (mesmo contrato de mk_copias_lancamento_v2)
 * @param tri_inf ponteiro opcional de tri_inf_dev_ a restaurar para INT32_MIN antes do grafo
 * @param tri_inf_n quantidade de elementos em tri_inf (M no verify ou V no draft)
 * @param tri_ticket ponteiro opcional de tri_ticket_dev_ a zerar antes do grafo
 * @return void
 * @llmdoc Grid (1) × 256. Permite enfileirar entradas variáveis (tokens, controles GDN, comprimentos QSA) sem
 *   reconstruir ou atualizar o hipGraphExec_t capturado, e mantém tri_inf_dev_ autocura a cada passo com 0 overhead.
 */
static __global__ void __launch_bounds__(256) aplicar_entradas_verify_m16_hip(
    megakernel::lote::EntradasLoteGPU entradas,
    int32_t* tri_inf = nullptr,
    int tri_inf_n = 0,
    unsigned int* tri_ticket = nullptr) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = 0; i < megakernel::lote::MAX_ESCRITAS_LOTE; ++i) {
        const auto& e = entradas.escritas[i];
        if (!e.destino || !e.palavras) continue;
        if (tid < e.palavras) reinterpret_cast<uint32_t*>(e.destino)[tid] = e.dados[tid];
    }
    for (uint32_t i = 0; i < megakernel::lote::MAX_COPIAS_LOTE; ++i) {
        const auto& c = entradas.copias[i];
        if (!c.destino || !c.origem || !c.palavras) continue;
        if (c.vetores) {
            const uint64_t n4 = c.palavras / 4u;
            const uint4* src = reinterpret_cast<const uint4*>(c.origem);
            uint4* dst = reinterpret_cast<uint4*>(c.destino);
            for (uint64_t p = tid; p < n4; p += 256u) dst[p] = src[p];
        } else {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(c.origem);
            uint32_t* dst = reinterpret_cast<uint32_t*>(c.destino);
            for (uint64_t p = tid; p < c.palavras; p += 256u) dst[p] = src[p];
        }
    }
    if (tri_inf && int(tid) < tri_inf_n) tri_inf[tid] = INT32_MIN;
    if (tri_ticket && tid == 0u) *tri_ticket = 0u;
}

/** Pesos imutáveis de um bloco HC (norma + down + up). */
struct PesosHCVerifyM16 {
    const float* norma;
    const int8_t* down_peso;
    const float* down_escala;
    const int8_t* up_peso;
    const float* up_escala;
};

/** Pesos imutáveis da PLE na camada 1. */
struct PesosPLEVerifyM16 {
    const int8_t* key_peso;
    const float* key_escala;
    const int8_t* value_peso;
    const float* value_escala;
    const uint16_t* norm_key;
    const uint16_t* norm_query;
    const uint16_t* norm_conv;
    const uint16_t* conv1d;
};

/** Pesos imutáveis de uma camada (GDN ou QSA + HC + MoE). */
struct PesosCamadaVerifyM16 {
    bool qsa;
    PesosHCVerifyM16 hc_attn;
    PesosHCVerifyM16 hc_mlp;
    const int8_t* ent_peso;
    const float* ent_escala;
    const int8_t* sai_peso;
    const float* sai_escala;
    bool ent_mxfp4 = false;
    const uint8_t* ent_escala_e8m0 = nullptr;
    const int8_t* ent_ab_peso = nullptr;
    const float* ent_ab_escala = nullptr;
    bool sai_mxfp4 = false;
    const uint8_t* sai_escala_e8m0 = nullptr;
    const float* gdn_conv_w;
    const float* gdn_a_log;
    const float* gdn_dt_bias;
    const float* gdn_norma;
    f3_qsahc::ParamPreparar qsa_pesos;
    const uint16_t* moe_router;
    const uint16_t* moe_shared_gate;
    f3moe::BancoExperts moe_banco;
};

/**
 * Planos de nibbles (alto + baixo) e estatísticas ParLinha do lm_head para triagem + refino exato INT8.
 *
 * @llmdoc Compartilhado via std::shared_ptr entre instâncias ExecutorVerifyLoteHIP<V> para evitar duplicação na VRAM.
 */
struct PlanosCabecaTriagemHIP {
    uint8_t* alto = nullptr;
    uint8_t* baixo = nullptr;
    f3s::ParLinha* par = nullptr;

    ~PlanosCabecaTriagemHIP() {
        if (par) (void)hipFree(par);
        if (baixo) (void)hipFree(baixo);
        if (alto) (void)hipFree(alto);
    }

    PlanosCabecaTriagemHIP() = default;
    PlanosCabecaTriagemHIP(const PlanosCabecaTriagemHIP&) = delete;
    PlanosCabecaTriagemHIP& operator=(const PlanosCabecaTriagemHIP&) = delete;

    /**
     * Aloca e empacota na GPU os dois planos de nibbles do lm_head INT8 uma única vez na subida.
     *
     * @param lm_head_peso ponteiro device INT8 [VOCABULARIO][OCULTO]
     * @param lm_head_escala ponteiro device FP32 [VOCABULARIO]
     * @return std::shared_ptr<PlanosCabecaTriagemHIP> planos prontos para cabeca_triagem / cabeca_refino
     * @throws std::runtime_error erro HIP de alocação, lançamento ou sincronização
     */
    static std::shared_ptr<PlanosCabecaTriagemHIP> construir(const uint8_t* lm_head_peso,
                                                             const float* lm_head_escala) {
        auto p = std::make_shared<PlanosCabecaTriagemHIP>();
        constexpr size_t V = size_t(dimensoes_modelo::VOCABULARIO);
        constexpr size_t K = size_t(dimensoes_modelo::OCULTO);
        auto checar = [](hipError_t err, const char* ctx) {
            if (err != hipSuccess)
                throw std::runtime_error(std::string("verify M16 triagem (") + ctx + "): " + hipGetErrorString(err));
        };
        checar(hipMalloc(reinterpret_cast<void**>(&p->alto), lote_real_m16::bytes_plano_alto(V)), "alloc alto");
        checar(hipMalloc(reinterpret_cast<void**>(&p->baixo), V * (K / 2u)), "alloc baixo");
        checar(hipMalloc(reinterpret_cast<void**>(&p->par), V * sizeof(f3s::ParLinha)), "alloc par");
        const uint32_t blocos = uint32_t((V + 3u) / 4u);
        hipLaunchKernelGGL(lote_real_m16::empacotar_planos_cabeca_int8, dim3(blocos), dim3(128), 0, nullptr,
                           lm_head_peso, lm_head_escala, int(V), p->alto, p->baixo, p->par);
        checar(hipGetLastError(), "empacotar_planos_cabeca_int8");
        checar(hipStreamSynchronize(nullptr), "sync empacotar_planos_cabeca_int8");
        return p;
    }
};

/** Conjunto completo de pesos imutáveis do modelo alvo para verify M = 4·V. */
struct PesosModeloVerifyM16 {
    const int8_t* embed_peso;
    const float* embed_escala;
    PesosPLEVerifyM16 ple;
    std::array<PesosCamadaVerifyM16, dimensoes_modelo::CAMADAS> camadas;
    PesosHCVerifyM16 hc_final;
    const uint8_t* lm_head_peso;
    const float* lm_head_escala;
    std::shared_ptr<PlanosCabecaTriagemHIP> lm_head_planos;
};

/**
 * Verifica erro HIP e lança std::runtime_error com contexto explícito.
 *
 * @param err código retornado pela API HIP
 * @param contexto descrição curta da chamada
 * @return void
 * @throws std::runtime_error quando err != hipSuccess
 */
inline void exigir_hip_verify_m16(hipError_t err, const char* contexto) {
    if (err != hipSuccess)
        throw std::runtime_error(std::string("verify M16 (") + contexto + "): " + hipGetErrorString(err));
}

/**
 * Formata o prefixo de camada "L00" .. "L47".
 *
 * @param camada índice 0..47
 * @return std::string prefixo canônico
 */
inline std::string prefixo_camada_verify_m16(int camada) {
    return std::string("L") + (camada < 10 ? "0" : "") + std::to_string(camada);
}

/**
 * Resolve todos os pesos imutáveis do modelo a partir do manifesto B1 verify-m4 e dos endereços vinculados.
 *
 * @param ls ligações do manifesto B1 verify-m4
 * @param end endereços de dispositivo das ligações (mesma ordem de ls)
 * @param plano_mxfp4 ponteiro opcional para o Plano; quando não nulo e plano_mxfp4->gdn_mxfp4 == true, resolve
 *   Lii.gdn.in_proj (cam >= 1) e Lii.gdn.out_proj (cam >= 0) diretamente dos bancos U8_MXFP4_DENSA / E8M0_DENSA
 * @return PesosModeloVerifyM16 ponteiros validados (todos não nulos no caminho ativo)
 * @throws std::runtime_error buffer ausente, tipo incompatível, endereço nulo ou falha HIP ao construir planos_triagem
 * @llmdoc Indexa os endereços já residentes do Plano sem copiá-los; a única alocação e leitura de VRAM ocorre uma vez na
 *   subida quando `MK395_CABECA_TRIAGEM` está ativo (padrão), via `PlanosCabecaTriagemHIP::construir` (~513–640 MB para
 *   os dois planos de 4 bits do `lm_head` + `ParLinha`, sincronizando o stream nulo). Com `gdn_mxfp4` ativo,
 *   `L00.gdn.in_proj`, HC, PLE, `embed_tokens`, `lm_head` e MTP permanecem em INT8 (e QSA nos modos <= 3).
 */
inline PesosModeloVerifyM16 resolver_pesos_verify_m16(const std::vector<Ligacao>& ls,
                                                      const std::vector<uint64_t>& end,
                                                      const Plano* plano_mxfp4 = nullptr) {
    if (ls.size() != end.size()) throw std::runtime_error("verify M16: B1 manifest and addresses differ");
    std::map<std::string, uint32_t> idx;
    for (size_t i = 0; i < ls.size(); ++i) idx.emplace(ls[i].nome, uint32_t(i));

    auto ptr = [&](const std::string& nome, uint32_t tipo_esp, uint64_t elem_esp = 0) -> uint64_t {
        const auto it = idx.find(nome);
        if (it == idx.end()) throw std::runtime_error("verify M16: weight missing in the B1 manifest: " + nome);
        const auto& l = ls[it->second];
        const uint64_t e = end[it->second];
        if (!e || l.tipo != tipo_esp || (elem_esp && l.elementos != elem_esp))
            throw std::runtime_error("verify M16: weight outside the contract: " + nome);
        return e;
    };

    const int modo_mxfp4 = (plano_mxfp4 != nullptr) ? plano_mxfp4->gdn_mxfp4_modo : 0;
    if (modo_mxfp4 != 0 && modo_mxfp4 != propriedades_modelo::MODO_MXFP4_RAPIDO)
        throw std::runtime_error("verify M16: gdn_mxfp4=" + std::to_string(modo_mxfp4) + " is not a mode of this model");
    const bool entradas_mx = propriedades_modelo::ENTRADAS_MXFP4 && modo_mxfp4 != 0;
    auto ptr_plano_banco = [&](const std::string& nome, const char* dtype_esp, uint64_t bytes_logicos) -> uint64_t {
        const uint32_t ib = plano_mxfp4->exigir(nome);
        const auto& b = plano_mxfp4->bancos[ib];
        const uint64_t bytes_esp = (bytes_logicos + 255u) / 256u * 256u;
        if (!b.endereco || b.dtype != dtype_esp || b.bytes_uteis != bytes_esp) {
            throw std::runtime_error("verify M16: bank outside the contract: " + nome +
                                     " (dtype=" + b.dtype + ", bytes=" + std::to_string(b.bytes_uteis) + ")");
        }
        return b.endereco;
    };

    PesosModeloVerifyM16 p{};
    p.embed_peso = reinterpret_cast<const int8_t*>(
        ptr("global.embed_tokens.peso", 3, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO));
    p.embed_escala = reinterpret_cast<const float*>(
        ptr("global.embed_tokens.escala", 1, uint64_t(dimensoes_modelo::VOCABULARIO)));

    p.ple.key_peso = reinterpret_cast<const int8_t*>(
        ptr("L01.ple.key_proj.peso", 3, uint64_t(dimensoes_modelo::HC_LARGURA) * dimensoes_modelo::OCULTO));
    p.ple.key_escala = reinterpret_cast<const float*>(
        ptr("L01.ple.key_proj.escala", 1, uint64_t(dimensoes_modelo::HC_LARGURA)));
    p.ple.value_peso = reinterpret_cast<const int8_t*>(
        ptr("L01.ple.value_proj.peso", 3, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::OCULTO));
    p.ple.value_escala = reinterpret_cast<const float*>(
        ptr("L01.ple.value_proj.escala", 1, uint64_t(dimensoes_modelo::OCULTO)));
    p.ple.norm_key = reinterpret_cast<const uint16_t*>(ptr("L01.ple.norm_key", 2, uint64_t(dimensoes_modelo::HC_LARGURA)));
    p.ple.norm_query = reinterpret_cast<const uint16_t*>(ptr("L01.ple.norm_query", 2, uint64_t(dimensoes_modelo::HC_LARGURA)));
    p.ple.norm_conv = reinterpret_cast<const uint16_t*>(ptr("L01.ple.norm_conv", 2, uint64_t(dimensoes_modelo::HC_LARGURA)));
    p.ple.conv1d = reinterpret_cast<const uint16_t*>(ptr("L01.ple.conv1d", 2, uint64_t(dimensoes_modelo::HC_LARGURA) * 4u));

    auto ler_hc = [&](const std::string& pref, bool final_hc) -> PesosHCVerifyM16 {
        const uint64_t n_down = final_hc ? uint64_t(f3_qsahc::LOWRANK) : uint64_t(f3_qsahc::LINHAS_HC_BAIXO);
        PesosHCVerifyM16 hc{};
        hc.norma = reinterpret_cast<const float*>(ptr(pref + ".norma_hc", 1, uint64_t(dimensoes_modelo::HC_LARGURA)));
        hc.down_peso = reinterpret_cast<const int8_t*>(ptr(pref + ".hc_down.peso", 3, n_down * dimensoes_modelo::HC_LARGURA));
        hc.down_escala = reinterpret_cast<const float*>(ptr(pref + ".hc_down.escala", 1, n_down));
        hc.up_peso = reinterpret_cast<const int8_t*>(
            ptr(pref + ".hc_up.peso", 3, uint64_t(dimensoes_modelo::HC_LARGURA) * f3_qsahc::LOWRANK));
        hc.up_escala = reinterpret_cast<const float*>(ptr(pref + ".hc_up.escala", 1, uint64_t(dimensoes_modelo::HC_LARGURA)));
        return hc;
    };

    for (int c = 0; c < int(dimensoes_modelo::CAMADAS); ++c) {
        const std::string L = prefixo_camada_verify_m16(c);
        auto& cam = p.camadas[size_t(c)];
        cam.qsa = lote_real_m16::camada_e_QSA(c);
        cam.hc_attn = ler_hc(L + ".hc_attn", false);
        cam.hc_mlp = ler_hc(L + ".hc_mlp", false);
        if (cam.qsa) {
            const bool ent_qsa_mx = entradas_mx &&
                plano_mxfp4->bancos[plano_mxfp4->exigir(L + ".qsa.entrada.peso")].dtype == "U8_MXFP4_DENSA";
            if (ent_qsa_mx) {
                constexpr uint64_t N_ENT = uint64_t(f3_qsahc::LINHAS_ENTRADA);
                constexpr uint64_t K_ENT = uint64_t(dimensoes_modelo::OCULTO);
                cam.ent_peso = reinterpret_cast<const int8_t*>(
                    ptr_plano_banco(L + ".qsa.entrada.peso", "U8_MXFP4_DENSA", N_ENT * (K_ENT / 2u)));
                cam.ent_escala = nullptr;
                cam.ent_escala_e8m0 = reinterpret_cast<const uint8_t*>(
                    ptr_plano_banco(L + ".qsa.entrada.escala", "E8M0_DENSA", N_ENT * (K_ENT / 32u)));
                cam.ent_mxfp4 = true;
            } else {
                cam.ent_peso = reinterpret_cast<const int8_t*>(
                    ptr(L + ".qsa.entrada.peso", 3, uint64_t(f3_qsahc::LINHAS_ENTRADA) * dimensoes_modelo::OCULTO));
                cam.ent_escala = reinterpret_cast<const float*>(
                    ptr(L + ".qsa.entrada.escala", 1, uint64_t(f3_qsahc::LINHAS_ENTRADA)));
                cam.ent_escala_e8m0 = nullptr;
                cam.ent_mxfp4 = false;
            }
            const bool sai_qsa_mx = entradas_mx &&
                plano_mxfp4->bancos[plano_mxfp4->exigir(L + ".qsa.o_proj.peso")].dtype == "U8_MXFP4_DENSA";
            if (sai_qsa_mx) {
                constexpr uint64_t N_SAI = uint64_t(dimensoes_modelo::OCULTO);
                constexpr uint64_t K_SAI = uint64_t(f3_qsahc::DIM_ATENCAO);
                cam.sai_peso = reinterpret_cast<const int8_t*>(
                    ptr_plano_banco(L + ".qsa.o_proj.peso", "U8_MXFP4_DENSA", N_SAI * (K_SAI / 2u)));
                cam.sai_escala = nullptr;
                cam.sai_escala_e8m0 = reinterpret_cast<const uint8_t*>(
                    ptr_plano_banco(L + ".qsa.o_proj.escala", "E8M0_DENSA", N_SAI * (K_SAI / 32u)));
                cam.sai_mxfp4 = true;
            } else {
                cam.sai_peso = reinterpret_cast<const int8_t*>(
                    ptr(L + ".qsa.o_proj.peso", 3, uint64_t(dimensoes_modelo::OCULTO) * f3_qsahc::DIM_ATENCAO));
                cam.sai_escala = reinterpret_cast<const float*>(
                    ptr(L + ".qsa.o_proj.escala", 1, uint64_t(dimensoes_modelo::OCULTO)));
                cam.sai_escala_e8m0 = nullptr;
                cam.sai_mxfp4 = false;
            }
            cam.qsa_pesos.w_qnorm = reinterpret_cast<const float*>(ptr(L + ".qsa.q_norm", 1, uint64_t(f3_qsahc::DIM)));
            cam.qsa_pesos.w_knorm = reinterpret_cast<const float*>(ptr(L + ".qsa.k_norm", 1, uint64_t(f3_qsahc::DIM)));
            cam.qsa_pesos.w_iqnorm = reinterpret_cast<const float*>(ptr(L + ".qsa.iq_norm", 1, uint64_t(f3_qsahc::DIM_IDX)));
            cam.qsa_pesos.w_iknorm = reinterpret_cast<const float*>(ptr(L + ".qsa.ik_norm", 1, uint64_t(f3_qsahc::DIM_IDX)));
            cam.qsa_pesos.frequencias = reinterpret_cast<const float*>(ptr(L + ".qsa.freq", 1, uint64_t(f3_qsahc::ROTARY / 2)));
        } else {
            if (entradas_mx && c >= 1) {
                constexpr uint64_t N_ENT = uint64_t(lote_real_m16::GDN_LINHAS_ENTRADA);
                constexpr uint64_t K_ENT = uint64_t(dimensoes_modelo::OCULTO);
                cam.ent_peso = reinterpret_cast<const int8_t*>(
                    ptr_plano_banco(L + ".gdn.in_proj.peso", "U8_MXFP4_DENSA", N_ENT * (K_ENT / 2u)));
                cam.ent_escala = nullptr;
                cam.ent_escala_e8m0 = reinterpret_cast<const uint8_t*>(
                    ptr_plano_banco(L + ".gdn.in_proj.escala", "E8M0_DENSA", N_ENT * (K_ENT / 32u)));
                cam.ent_mxfp4 = true;
                constexpr uint64_t N_AB = 2u * uint64_t(dimensoes_modelo::GDN_CABECAS_V);
                cam.ent_ab_peso = reinterpret_cast<const int8_t*>(
                    ptr_plano_banco(L + ".gdn.in_proj_ab.peso", "I8", N_AB * K_ENT));
                cam.ent_ab_escala = reinterpret_cast<const float*>(
                    ptr_plano_banco(L + ".gdn.in_proj_ab.escala", "F32_ESCALA", N_AB * 4u));
            } else {
                cam.ent_peso = reinterpret_cast<const int8_t*>(
                    ptr(L + ".gdn.in_proj.peso", 3, uint64_t(lote_real_m16::GDN_LINHAS_ENTRADA) * dimensoes_modelo::OCULTO));
                cam.ent_escala = reinterpret_cast<const float*>(
                    ptr(L + ".gdn.in_proj.escala", 1, uint64_t(lote_real_m16::GDN_LINHAS_ENTRADA)));
                cam.ent_escala_e8m0 = nullptr;
                cam.ent_ab_peso = nullptr;
                cam.ent_ab_escala = nullptr;
                cam.ent_mxfp4 = false;
            }
            const bool sai_eh_mxfp4 = (modo_mxfp4 >= 1) &&
                plano_mxfp4->bancos[plano_mxfp4->exigir(L + ".gdn.out_proj.peso")].dtype == "U8_MXFP4_DENSA";
            if (sai_eh_mxfp4) {
                constexpr uint64_t N_SAI = uint64_t(dimensoes_modelo::OCULTO);
                constexpr uint64_t K_SAI = uint64_t(dimensoes_modelo::GDN_DIM_V);
                cam.sai_peso = reinterpret_cast<const int8_t*>(
                    ptr_plano_banco(L + ".gdn.out_proj.peso", "U8_MXFP4_DENSA", N_SAI * (K_SAI / 2u)));
                cam.sai_escala = nullptr;
                cam.sai_escala_e8m0 = reinterpret_cast<const uint8_t*>(
                    ptr_plano_banco(L + ".gdn.out_proj.escala", "E8M0_DENSA", N_SAI * (K_SAI / 32u)));
                cam.sai_mxfp4 = true;
            } else {
                cam.sai_peso = reinterpret_cast<const int8_t*>(
                    ptr(L + ".gdn.out_proj.peso", 3, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::GDN_DIM_V));
                cam.sai_escala = reinterpret_cast<const float*>(
                    ptr(L + ".gdn.out_proj.escala", 1, uint64_t(dimensoes_modelo::OCULTO)));
                cam.sai_escala_e8m0 = nullptr;
                cam.sai_mxfp4 = false;
            }
            cam.gdn_conv_w = reinterpret_cast<const float*>(
                ptr(L + ".gdn.conv_w", 1, uint64_t(dimensoes_modelo::GDN_CANAIS_CONV) * 4u));
            cam.gdn_a_log = reinterpret_cast<const float*>(ptr(L + ".gdn.a_log", 1, uint64_t(dimensoes_modelo::GDN_CABECAS_V)));
            cam.gdn_dt_bias = reinterpret_cast<const float*>(ptr(L + ".gdn.dt_bias", 1, uint64_t(dimensoes_modelo::GDN_CABECAS_V)));
            cam.gdn_norma = reinterpret_cast<const float*>(ptr(L + ".gdn.norma", 1, uint64_t(dimensoes_modelo::GDN_DIM_CABECA)));
        }
        cam.moe_router = reinterpret_cast<const uint16_t*>(
            ptr(L + ".moe.router", 2, uint64_t(f3moe::N_EXPERTS) * dimensoes_modelo::OCULTO));
        cam.moe_shared_gate = reinterpret_cast<const uint16_t*>(
            ptr(L + ".moe.shared_gate", 2, uint64_t(dimensoes_modelo::OCULTO)));
        constexpr uint64_t BANCO_W = uint64_t(f3moe::N_EXPERTS + 1) * f3moe::BYTES_PESO;
        constexpr uint64_t BANCO_S = uint64_t(f3moe::N_EXPERTS + 1) * f3moe::BYTES_ESCALA;
        cam.moe_banco.gate_w = reinterpret_cast<const uint8_t*>(ptr(L + ".moe.gw", 3, BANCO_W));
        cam.moe_banco.gate_s = reinterpret_cast<const uint8_t*>(ptr(L + ".moe.gs", 3, BANCO_S));
        cam.moe_banco.up_w = reinterpret_cast<const uint8_t*>(ptr(L + ".moe.uw", 3, BANCO_W));
        cam.moe_banco.up_s = reinterpret_cast<const uint8_t*>(ptr(L + ".moe.us", 3, BANCO_S));
        cam.moe_banco.down_w = reinterpret_cast<const uint8_t*>(ptr(L + ".moe.dw", 3, BANCO_W));
        cam.moe_banco.down_s = reinterpret_cast<const uint8_t*>(ptr(L + ".moe.ds", 3, BANCO_S));
    }

    p.hc_final = ler_hc("global.hc_final", true);
    p.lm_head_peso = reinterpret_cast<const uint8_t*>(
        ptr("global.lm_head.peso", 3, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO));
    p.lm_head_escala = reinterpret_cast<const float*>(
        ptr("global.lm_head.escala", 1, uint64_t(dimensoes_modelo::VOCABULARIO)));
    p.lm_head_planos = PlanosCabecaTriagemHIP::construir(p.lm_head_peso, p.lm_head_escala);
    return p;
}

/**
 * Resolve todos os ponteiros específicos de uma vaga a partir do manifesto B1 verify-m4 e dos endereços da vaga.
 *
 * @param ls ligações do manifesto B1 verify-m4
 * @param end endereços de dispositivo da vaga
 * @param paginas_pool_fp8 páginas físicas do pool KV quando `kv_cache=fp8` está ativo (0 = BF16 padrão)
 * @return lote_real_m16::PonteirosVagaVerifyM16 ponteiros validados
 * @throws std::runtime_error buffer ausente, tipo incompatível ou endereço nulo
 */
inline lote_real_m16::PonteirosVagaVerifyM16 resolver_vaga_verify_m16(const std::vector<Ligacao>& ls,
                                                                      const std::vector<uint64_t>& end,
                                                                      uint32_t paginas_pool_fp8 = 0u) {
    if (ls.size() != end.size()) throw std::runtime_error("verify M16: slot manifest and addresses differ");
    std::map<std::string, uint32_t> idx;
    for (size_t i = 0; i < ls.size(); ++i) idx.emplace(ls[i].nome, uint32_t(i));

    auto ptr = [&](const std::string& nome, uint32_t tipo_esp) -> uint64_t {
        const auto it = idx.find(nome);
        if (it == idx.end()) throw std::runtime_error("verify M16: missing slot buffer: " + nome);
        const auto& l = ls[it->second];
        const uint64_t e = end[it->second];
        if (!e || l.tipo != tipo_esp)
            throw std::runtime_error("verify M16: slot buffer outside the contract: " + nome);
        return e;
    };

    const uint64_t off_esc_fp8 =
        paginas_pool_fp8 ? f3_qsahc::kv_fp8_offset_escala_banco(paginas_pool_fp8) : 0ull;

    lote_real_m16::PonteirosVagaVerifyM16 v{};
    v.token_entrada = reinterpret_cast<const int32_t*>(ptr("global.token_entrada", 4));
    v.engram_slots = reinterpret_cast<const int32_t*>(ptr("global.engram.slots", 4));
    v.ple_conv_estado = reinterpret_cast<const uint16_t*>(ptr("L01.ple.ple_conv_state", 2));
    v.ple_conv_entrada = reinterpret_cast<float*>(ptr("L01.ple.conv.entrada", 1));
    v.qsa_comprimentos = reinterpret_cast<const int32_t*>(ptr("global.qsa.comprimentos", 4));
    v.qsa_tabela = reinterpret_cast<const int32_t*>(ptr("global.qsa.tabela", 4));

    for (int c = 0; c < int(dimensoes_modelo::CAMADAS); ++c) {
        const std::string L = prefixo_camada_verify_m16(c);
        if (lote_real_m16::camada_e_QSA(c)) {
            const int iq = lote_real_m16::indice_QSA_camada(c);
            const uint64_t end_k = ptr(L + ".self_attn.w8a16.k_cache", 2);
            const uint64_t end_v = ptr(L + ".self_attn.w8a16.v_cache", 2);
            v.qsa_k_cache[iq] = reinterpret_cast<uint16_t*>(end_k);
            v.qsa_v_cache[iq] = reinterpret_cast<uint16_t*>(end_v);
            v.qsa_k_escala[iq] = paginas_pool_fp8 ? reinterpret_cast<float*>(end_k + off_esc_fp8) : nullptr;
            v.qsa_v_escala[iq] = paginas_pool_fp8 ? reinterpret_cast<float*>(end_v + off_esc_fp8) : nullptr;
            v.qsa_raw_cache[iq] = reinterpret_cast<uint16_t*>(ptr(L + ".self_attn.w8a16.raw_key_cache", 2));
            v.qsa_comp_cache[iq] = reinterpret_cast<uint16_t*>(ptr(L + ".self_attn.w8a16.compressed_key_cache", 2));
        } else {
            const int ig = lote_real_m16::indice_GDN_camada(c);
            v.gdn_controle[ig] = reinterpret_cast<const int32_t*>(ptr(L + ".gdn.controle", 4));
            v.gdn_anel[ig] = reinterpret_cast<float*>(ptr(L + ".linear_attn.rec.anel", 1));
            v.gdn_kreg[ig] = reinterpret_cast<float*>(ptr(L + ".linear_attn.rec.registros_k", 1));
            v.gdn_ckpt[ig] = reinterpret_cast<float*>(ptr(L + ".linear_attn.rec.checkpoint", 1));
            v.gdn_erro[ig] = reinterpret_cast<float*>(ptr(L + ".linear_attn.rec.erro", 1));
            v.gdn_decai[ig] = reinterpret_cast<float*>(ptr(L + ".linear_attn.rec.decaimento", 1));
        }
    }

    v.hyper_input_saida = reinterpret_cast<float*>(ptr("global.hyper_connection_mixer.hyper_input", 1));
    v.argmax = reinterpret_cast<int32_t*>(ptr("global.argmax", 4));
    v.mtp_tokens = reinterpret_cast<int32_t*>(ptr("mtp.tokens", 4));
    v.mtp_num_bonus = reinterpret_cast<int32_t*>(ptr("mtp.num_bonus", 4));
    v.mtp_proximo_token = reinterpret_cast<int32_t*>(ptr("mtp.proximo_token", 4));
    return v;
}

/**
 * Executor dedicado HIP + hipGraph_t para o passo verify-m4 em lote real M = 4·V (V ∈ {1, 2, 3, 4}).
 *
 * @tparam V número de vagas do conjunto (1, 2, 3 ou 4)
 * @llmdoc Atende verify-m4-j<V> no CoordenadorLote pela interface ExecutorServe. Captura toda a cadeia em hipGraphExec_t na
 *   subida (capturar()) e executa com um único hipGraphLaunch por passo após aplicar as entradas imediatas.
 */
template <int V>
class ExecutorVerifyLoteHIP final : public ExecutorServe {
    static_assert(V >= 1 && V <= lote_real_m16::VAGAS_MAXIMAS, "V outside 1..4");
    /// Densas INT8 e HC por WMMA cooperativo, com 3 ou 4 vagas, no modelo em que essa rota vale.
    static constexpr bool DENSAS_WMMA = V >= 3 && propriedades_modelo::VERIFY_DENSAS_WMMA;

public:
    /**
     * Constrói o executor dedicado sem lançar kernels (a captura ocorre em capturar()).
     *
     * @param ls_conjunto ligações do manifesto conjunto verify-m4-j<V> (usado para traduzir buffer ids do coordenador)
     * @param end_conjunto endereços de dispositivo do conjunto (mesma ordem de ls_conjunto)
     * @param pesos pesos imutáveis resolvidos das 48 camadas
     * @param banco ponteiros das V vagas, nível quente, escala Engram, cap_gdn e grupos_max_qsa
     * @param arena_base endereço base da ArenaM8B residente
     * @param arena_bytes capacidade disponível na ArenaM8B
     * @throws std::runtime_error arena insuficiente ou endereços inconsistentes
     */
    ExecutorVerifyLoteHIP(const std::vector<Ligacao>& ls_conjunto,
                          const std::vector<uint64_t>& end_conjunto,
                          const PesosModeloVerifyM16& pesos,
                          const lote_real_m16::BancoVagasVerifyM16<V>& banco,
                          uint64_t arena_base,
                          uint64_t arena_bytes,
                          ExecutorServe* alias_b1 = nullptr)
        : ls_(ls_conjunto),
          end_(end_conjunto),
          pesos_(pesos),
          banco_(banco),
          arena_(lote_real_m16::fatiar_arena_verify_m16(arena_base, arena_bytes)),
          arena_base_(arena_base),
          arena_bytes_(arena_bytes),
          alias_b1_(alias_b1) {
        if (ls_.size() != end_.size())
            throw std::runtime_error("verify M16: set manifest and addresses differ");
        {
            const bool fp8_ref = (banco_.vagas[0].qsa_k_escala[0] != nullptr);
            for (int k = 0; k < V; ++k) {
                for (size_t iq = 0; iq < lote_real_m16::CAMADAS_QSA; ++iq) {
                    const bool ek = (banco_.vagas[k].qsa_k_escala[iq] != nullptr);
                    const bool ev = (banco_.vagas[k].qsa_v_escala[iq] != nullptr);
                    if (ek != fp8_ref || ev != fp8_ref) {
                        throw std::invalid_argument(
                            "verify M16: inconsistent FP8/BF16 kv_cache mode across slots or QSA layers");
                    }
                }
            }
        }
        if constexpr (V == 1) {
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&resumo_dev_), 9u * sizeof(int32_t)),
                                  "verify M16 alloc resumo");
        }
        try {
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&moe_ticket_dev_), sizeof(unsigned int)),
                                  "verify M16 alloc moe ticket");
            exigir_hip_verify_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "verify M16 init moe ticket");
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&gdn_bilhetes_dev_), GDN_BILHETES_BYTES),
                                  "verify M16 alloc gdn bilhetes");
            exigir_hip_verify_m16(hipMemset(gdn_bilhetes_dev_, 0, GDN_BILHETES_BYTES), "verify M16 init gdn bilhetes");
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&params_amostragem_dev_), sizeof(params_amostragem_prox_)),
                                  "verify M16 alloc params_amostragem");
            exigir_hip_verify_m16(hipMemcpy(params_amostragem_dev_, params_na_gpu_.data(), sizeof(params_na_gpu_), hipMemcpyHostToDevice),
                                  "verify M16 init params_amostragem");
        } catch (...) {
            if (params_amostragem_dev_) { (void)hipFree(params_amostragem_dev_); params_amostragem_dev_ = nullptr; }
            if (gdn_bilhetes_dev_) { (void)hipFree(gdn_bilhetes_dev_); gdn_bilhetes_dev_ = nullptr; }
            if (moe_ticket_dev_) { (void)hipFree(moe_ticket_dev_); moe_ticket_dev_ = nullptr; }
            if (resumo_dev_) { (void)hipFree(resumo_dev_); resumo_dev_ = nullptr; }
            throw;
        }
        {
            constexpr int M = lote_real_m16::TOKENS_POR_VAGA * V;
            constexpr size_t TILES = size_t(dimensoes_modelo::VOCABULARIO) / size_t(f3s::CAB_TILE);
            try {
                exigir_hip_verify_m16(
                    hipMalloc(reinterpret_cast<void**>(&tri_sup_dev_), size_t(M) * TILES * sizeof(float)),
                    "triagem alloc sup");
                exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&tri_inf_dev_), size_t(M) * sizeof(int32_t)),
                                      "triagem alloc inf");
                exigir_hip_verify_m16(
                    hipMalloc(reinterpret_cast<void**>(&tri_parcial_dev_),
                              size_t(lote_real_m16::CABECA_TRIAGEM_BLOCOS) * size_t(M) *
                                  sizeof(f3s::ResultadoCabeca)),
                    "triagem alloc parcial");
                exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&tri_ticket_dev_), sizeof(unsigned int)),
                                      "triagem alloc ticket");
                exigir_hip_verify_m16(
                    hipMalloc(reinterpret_cast<void**>(&tri_saida_dev_), size_t(M) * sizeof(f3s::ResultadoCabeca)),
                    "triage alloc output");
                std::array<int32_t, M> inf_ini;
                inf_ini.fill(INT32_MIN);
                exigir_hip_verify_m16(hipMemcpy(tri_inf_dev_, inf_ini.data(), sizeof(inf_ini), hipMemcpyHostToDevice),
                                      "triagem init inf");
                exigir_hip_verify_m16(hipMemset(tri_ticket_dev_, 0, sizeof(unsigned int)), "triage init ticket");
            } catch (...) {
                liberar_triagem_();
                if (params_amostragem_dev_) { (void)hipFree(params_amostragem_dev_); params_amostragem_dev_ = nullptr; }
                if (gdn_bilhetes_dev_) { (void)hipFree(gdn_bilhetes_dev_); gdn_bilhetes_dev_ = nullptr; }
                if (moe_ticket_dev_) { (void)hipFree(moe_ticket_dev_); moe_ticket_dev_ = nullptr; }
                if (resumo_dev_) {
                    (void)hipFree(resumo_dev_);
                    resumo_dev_ = nullptr;
                }
                throw;
            }
        }
    }

    ExecutorVerifyLoteHIP(const ExecutorVerifyLoteHIP&) = delete;
    ExecutorVerifyLoteHIP& operator=(const ExecutorVerifyLoteHIP&) = delete;

    /** Libera os grafos HIP capturados, buffer de resumo, scratch da triagem e buffers estocásticos. */
    ~ExecutorVerifyLoteHIP() override {
        if (grafo_stoch_exec_pub_) (void)hipGraphExecDestroy(grafo_stoch_exec_pub_);
        if (grafo_stoch_pub_) (void)hipGraphDestroy(grafo_stoch_pub_);
        if (grafo_stoch_exec_) (void)hipGraphExecDestroy(grafo_stoch_exec_);
        if (grafo_stoch_) (void)hipGraphDestroy(grafo_stoch_);
        if (grafo_exec_pub_) (void)hipGraphExecDestroy(grafo_exec_pub_);
        if (grafo_pub_) (void)hipGraphDestroy(grafo_pub_);
        if (grafo_exec_) (void)hipGraphExecDestroy(grafo_exec_);
        if (grafo_) (void)hipGraphDestroy(grafo_);
        if (logits_stoch_own_dev_) (void)hipFree(logits_stoch_own_dev_);
        if (stoch_tokens_dev_) (void)hipFree(stoch_tokens_dev_);
        if (estado_sorteio_dev_) (void)hipFree(estado_sorteio_dev_);
        if (params_amostragem_dev_) (void)hipFree(params_amostragem_dev_);
        if (gdn_bilhetes_dev_) (void)hipFree(gdn_bilhetes_dev_);
        if (moe_ticket_dev_) (void)hipFree(moe_ticket_dev_);
        if (resumo_dev_) (void)hipFree(resumo_dev_);
        liberar_triagem_();
    }

    /** @copydoc ExecutorServe::definir_amostragem_proximo */
    void definir_amostragem_proximo(const megakernel::amostragem::ParamAmostragemDev* params, size_t n) noexcept override {
        proximo_logits_inteiros_ = false;
        params_amostragem_prox_.fill(megakernel::amostragem::ParamAmostragemDev{});
        if (!params || n == 0u) return;
        const size_t lim = (n < size_t(V)) ? n : size_t(V);
        for (size_t i = 0u; i < lim; ++i) {
            if (!(params[i].inv_temp > 0.0f)) continue;
            params_amostragem_prox_[i] = params[i];
            proximo_logits_inteiros_ |= megakernel::amostragem::tem_cortes_sorteio(params[i], uint32_t(dimensoes_modelo::VOCABULARIO));
        }
    }

    /**
     * Leva à GPU os parâmetros do sorteio do próximo passo, se mudaram; sem temperatura em nenhuma vaga, eles são todos zero.
     *
     * @return void
     * @throws std::runtime_error falha HIP na cópia
     */
    void enviar_params_amostragem_() {
        if (std::memcmp(params_na_gpu_.data(), params_amostragem_prox_.data(), sizeof(params_na_gpu_)) != 0) {
            params_na_gpu_ = params_amostragem_prox_;
            exigir_hip_verify_m16(hipMemcpyAsync(params_amostragem_dev_, params_na_gpu_.data(), sizeof(params_na_gpu_),
                                                 hipMemcpyHostToDevice, nullptr),
                                  "H2D params_amostragem");
        }
        params_amostragem_prox_.fill(megakernel::amostragem::ParamAmostragemDev{});
    }

    /** @return megakernel::amostragem::LinhasSorteio donos das `4 * V` linhas do passo, com os parâmetros da GPU */
    megakernel::amostragem::LinhasSorteio linhas_sorteio_() const {
        megakernel::amostragem::LinhasSorteio linhas{};
        for (int v = 0; v < V; ++v) linhas.acrescentar(params_amostragem_dev_ + v, uint32_t(megakernel::lote_real_m16::TOKENS_POR_VAGA));
        return linhas;
    }

    /** Configura o buffer device `[8, 5*H]` BF16 para captura contínua dos 5 taps HC do DFlash2 em `V = 1` (chamar antes de `capturar`). */
    void configurar_taps_dflash2(uint16_t* dst_taps) noexcept { taps_dflash2_dev_ = dst_taps; }

    /**
     * Captura a cadeia completa de 48 camadas + cabeça + verificação MTP em um único hipGraphExec_t.
     *
     * @return void
     * @throws std::runtime_error falha HIP na criação de stream, captura ou instanciação do grafo
     * @llmdoc Usa um stream não bloqueante dedicado exclusivamente à captura, preservando o stream nulo limpo.
     */
    void capturar() {
        if (grafo_exec_) return;
        hipStream_t cap = nullptr;
        bool em_captura = false;
        exigir_hip_verify_m16(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "create capture stream");
        try {
            exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "begin capture");
            em_captura = true;
            enfileirar_cadeia(cap, false);
            em_captura = false;
            exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_), "end capture");
            exigir_hip_verify_m16(hipGraphInstantiate(&grafo_exec_, grafo_, nullptr, nullptr, 0), "instantiate graph");
            if constexpr (V == 1) {
                exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal),
                                      "iniciar captura pub");
                em_captura = true;
                enfileirar_cadeia(cap, true);
                em_captura = false;
                exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_pub_), "end capture pub");
                exigir_hip_verify_m16(hipGraphInstantiate(&grafo_exec_pub_, grafo_pub_, nullptr, nullptr, 0),
                                      "instanciar grafo pub");
            }
        } catch (...) {
            if (em_captura) {
                hipGraph_t parcial = nullptr;
                if (hipStreamEndCapture(cap, &parcial) == hipSuccess && parcial) (void)hipGraphDestroy(parcial);
            }
            if (grafo_exec_pub_) {
                (void)hipGraphExecDestroy(grafo_exec_pub_);
                grafo_exec_pub_ = nullptr;
            }
            if (grafo_pub_) {
                (void)hipGraphDestroy(grafo_pub_);
                grafo_pub_ = nullptr;
            }
            if (grafo_exec_) {
                (void)hipGraphExecDestroy(grafo_exec_);
                grafo_exec_ = nullptr;
            }
            if (grafo_) {
                (void)hipGraphDestroy(grafo_);
                grafo_ = nullptr;
            }
            (void)hipStreamDestroy(cap);
            throw;
        }
        exigir_hip_verify_m16(hipStreamDestroy(cap), "destroy capture stream");
    }

    /** @return uint64_t bytes reservados dentro da ArenaM8B. */
    uint64_t bytes_arena_usados() const noexcept { return arena_.bytes_usados; }

    /**
     * @copydoc ExecutorServe::endereco_dispositivo
     * @llmdoc Mesmo contrato do ExecutorHIP (exigir_endereco_dispositivo, modo_serve.h): peso e endereço nulo recusados.
     */
    uint64_t endereco_dispositivo(uint32_t buffer) const override {
        return exigir_endereco_dispositivo(ls_.at(buffer), end_.at(buffer), "verify M16: ");
    }

    /** @copydoc ExecutorServe::ler */
    void ler(uint32_t buffer, void* destino, uint64_t bytes) override {
        const auto& l = ls_.at(buffer);
        if (!destino || bytes > l.bytes) throw std::runtime_error("verify M16: invalid synchronous read: " + l.nome);
        exigir_hip_verify_m16(
            hipMemcpy(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes), hipMemcpyDeviceToHost),
            "read D2H");
    }

    /** @copydoc ExecutorServe::enfileirar_leitura */
    void enfileirar_leitura(uint32_t buffer, void* destino, uint64_t bytes) override {
        exigir_leitura_enfileirada(ls_.at(buffer), destino, bytes, "verify M16: ");
        exigir_hip_verify_m16(
            hipMemcpyAsync(destino, reinterpret_cast<const void*>(end_.at(buffer)), size_t(bytes),
                           hipMemcpyDeviceToHost, nullptr),
            "enfileirar_leitura D2H");
    }

    /** @copydoc ExecutorServe::suporta_publicacao_verify_fundida */
    bool suporta_publicacao_verify_fundida() const noexcept override { return V == 1; }

    /** @copydoc ExecutorServe::definir_publicar_no_verify_proximo */
    void definir_publicar_no_verify_proximo(bool ativo) noexcept override {
        publicar_proximo_ = (V == 1) && ativo;
    }

    /** @copydoc ExecutorServe::enfileirar_leitura_resumo_verify */
    bool enfileirar_leitura_resumo_verify(void* destino_36b) override {
        if constexpr (V == 1) {
            if (!resumo_dev_ || !destino_36b) return false;
            exigir_hip_verify_m16(
                hipMemcpyAsync(destino_36b, resumo_dev_, 9u * sizeof(int32_t), hipMemcpyDeviceToHost, nullptr),
                "enfileirar_leitura_resumo_verify D2H");
            return true;
        } else {
            (void)destino_36b;
            return false;
        }
    }

    /** @copydoc ExecutorServe::zerar */
    void zerar(uint32_t buffer) override { executor_b1_().zerar(buffer); }

    /** @copydoc ExecutorServe::preparar_engram_bloco_no_fluxo */
    void preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,
                                        const std::array<int64_t, 2>& contexto) override {
        executor_b1_().preparar_engram_bloco_no_fluxo(tokens, contexto);
    }

    /** @copydoc ExecutorServe::antecipar_engram_bloco */
    void antecipar_engram_bloco(const std::vector<int64_t>& tokens, const std::array<int64_t, 2>& contexto) override {
        executor_b1_().antecipar_engram_bloco(tokens, contexto);
    }

    /** @copydoc ExecutorServe::enfileirar_dispersao_entradas */
    bool enfileirar_dispersao_entradas(const std::vector<uint32_t>& buffers,
                                       const std::vector<const void*>& origens,
                                       const std::vector<uint64_t>& tamanhos) override {
        return executor_b1_().enfileirar_dispersao_entradas(buffers, origens, tamanhos);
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
            throw std::runtime_error("verify M16: batch inputs exceed the EntradasLoteGPU capacity");
        const bool stoch = proximo_logits_inteiros_;
        proximo_logits_inteiros_ = false;
        if (stoch) {
            if (!grafo_stoch_exec_) capturar_estocastico_();
        } else if (!grafo_exec_) {
            capturar();
        }

        megakernel::lote::EntradasLoteGPU pacote{};
        size_t iw = 0;
        for (size_t i = 0; i < n_escritas; ++i) {
            const auto& w = escritas[i];
            if (!w.dados && !w.bytes) continue;
            exigir_escrita_imediata(ls_.at(w.buffer), w.dados, w.bytes, sizeof(pacote.escritas[0].dados),
                                    "verify M16: ");
            auto& dst = pacote.escritas[iw++];
            dst.destino = end_.at(w.buffer);
            dst.palavras = uint32_t(w.bytes / 4u);
            std::memcpy(dst.dados, w.dados, size_t(w.bytes));
        }
        size_t ic = 0;
        for (size_t i = 0; i < n_copias; ++i) {
            const auto& cp = copias[i];
            if (!cp.origem && !cp.bytes) continue;
            exigir_copia_entrada(ls_.at(cp.buffer), cp.origem, cp.bytes, "verify M16: ");
            const uint64_t destino = end_.at(cp.buffer);
            pacote.copias[ic++] = {destino, cp.origem, uint64_t(cp.bytes / 4u),
                                   uint32_t((destino % 16u == 0u) && (cp.origem % 16u == 0u) && (cp.bytes % 16u == 0u)),
                                   0u};
        }
        if (tri_sujo_) garantir_triagem_limpa_();
        enviar_params_amostragem_();
        if (iw > 0u || ic > 0u) {
            constexpr int M_TRI = megakernel::lote_real_m16::TOKENS_POR_VAGA * V;
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote,
                               tri_inf_dev_, tri_inf_dev_ ? M_TRI : 0, tri_ticket_dev_);
            exigir_hip_verify_m16(hipGetLastError(), "aplicar_entradas_verify_m16_hip");
        }
        hipGraphExec_t alvo_g = stoch ? grafo_stoch_exec_ : grafo_exec_;
        hipGraphExec_t alvo_pub = stoch ? grafo_stoch_exec_pub_ : grafo_exec_pub_;
        const bool pub = (V == 1) && publicar_proximo_ && (alvo_pub != nullptr);
        publicar_proximo_ = false;
        try {
            exigir_hip_verify_m16(hipGraphLaunch(pub ? alvo_pub : alvo_g, nullptr),
                                  "hipGraphLaunch with inputs");
        } catch (...) {
            tri_sujo_ = true;
            throw;
        }
    }

private:
    /**
     * Executor dos bancos da vaga (abertura, Engram e entradas), que só o verify de uma vaga tem.
     * @return ExecutorServe& executor da vaga
     * @throws std::runtime_error chamada num programa conjunto
     */
    ExecutorServe& executor_b1_() const {
        if (!alias_b1_) throw std::runtime_error("verify M16: opening, Engram and inputs belong to the slot executor");
        return *alias_b1_;
    }

    /**
     * Captura sob demanda o grafo HIP de `top_p` e `top_k` (logits do vocabulário inteiro + `lancar_sorteio` +
     * `consolidar_verificar_estocastico_lote_m16<V>`), reutilizando o rabo da `ArenaM8B` quando cabe ou alocando
     * buffer dedicado de logits e lista de candidatos.
     *
     * @return void
     * @throws std::runtime_error falha HIP na alocação ou captura do grafo
     */
    void capturar_estocastico_() {
        if (grafo_stoch_exec_) return;
        constexpr int M = megakernel::lote_real_m16::TOKENS_POR_VAGA * V;
        if (!stoch_tokens_dev_) {
            exigir_hip_verify_m16(
                hipMalloc(reinterpret_cast<void**>(&stoch_tokens_dev_), size_t(M) * sizeof(int32_t)),
                "alloc stoch_tokens_dev");
        }
        if (!estado_sorteio_dev_) {
            const size_t bytes = size_t(M) * sizeof(megakernel::amostragem::EstadoSorteio);
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&estado_sorteio_dev_), bytes), "alloc estado_sorteio_dev");
            exigir_hip_verify_m16(hipMemset(estado_sorteio_dev_, 0, bytes), "zero estado_sorteio_dev");
        }
        const uint64_t off = (arena_.bytes_usados + 255u) & ~uint64_t(255u);
        const uint64_t need = uint64_t(M) * uint64_t(dimensoes_modelo::VOCABULARIO) * (sizeof(float) + sizeof(uint32_t));
        if (off + need > arena_bytes_ && !logits_stoch_own_dev_) {
            exigir_hip_verify_m16(
                hipMalloc(reinterpret_cast<void**>(&logits_stoch_own_dev_), size_t(need)),
                "alloc logits_stoch_own_dev");
        }
        hipStream_t cap = nullptr;
        bool em_captura = false;
        exigir_hip_verify_m16(hipStreamCreateWithFlags(&cap, hipStreamNonBlocking), "create stoch capture stream");
        try {
            exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal), "begin stoch capture");
            em_captura = true;
            enfileirar_cadeia(cap, false, true);
            em_captura = false;
            exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_stoch_), "end stoch capture");
            exigir_hip_verify_m16(hipGraphInstantiate(&grafo_stoch_exec_, grafo_stoch_, nullptr, nullptr, 0),
                                  "instantiate stoch graph");
            if constexpr (V == 1) {
                exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal),
                                      "begin stoch pub capture");
                em_captura = true;
                enfileirar_cadeia(cap, true, true);
                em_captura = false;
                exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_stoch_pub_), "end stoch pub capture");
                exigir_hip_verify_m16(hipGraphInstantiate(&grafo_stoch_exec_pub_, grafo_stoch_pub_, nullptr, nullptr, 0),
                                      "instantiate stoch pub graph");
            }
        } catch (...) {
            if (em_captura) {
                hipGraph_t parcial = nullptr;
                if (hipStreamEndCapture(cap, &parcial) == hipSuccess && parcial) (void)hipGraphDestroy(parcial);
            }
            if (grafo_stoch_exec_pub_) { (void)hipGraphExecDestroy(grafo_stoch_exec_pub_); grafo_stoch_exec_pub_ = nullptr; }
            if (grafo_stoch_pub_) { (void)hipGraphDestroy(grafo_stoch_pub_); grafo_stoch_pub_ = nullptr; }
            if (grafo_stoch_exec_) { (void)hipGraphExecDestroy(grafo_stoch_exec_); grafo_stoch_exec_ = nullptr; }
            if (grafo_stoch_) { (void)hipGraphDestroy(grafo_stoch_); grafo_stoch_ = nullptr; }
            (void)hipStreamDestroy(cap);
            throw;
        }
        exigir_hip_verify_m16(hipStreamDestroy(cap), "destroy stoch capture stream");
    }

    /**
     * Enfileira todos os kernels das 48 camadas + PLE + HC final + cabeça + verificação MTP no stream de captura.
     *
     * @param fluxo stream HIP em modo captura
     * @param incluir_publicacao quando true em V == 1, funde publicar_ple_lote_m16<1> no fim da cadeia (δ = 0)
     * @param estocastico quando true, calcula todos os logits e sorteia sobre eles (`top_p` e `top_k`) no lugar da triagem
     * @return void
     * @throws std::runtime_error qualquer erro retornado por hipGetLastError
     */
    void enfileirar_cadeia(hipStream_t fluxo, bool incluir_publicacao = false, bool estocastico = false) {
        using namespace megakernel::lote_real_m16;
        constexpr int M = TOKENS_POR_VAGA * V;
        constexpr int R_DENSA = (M <= 8) ? 2 : 1;
        auto blocos_densa = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 4 * R_DENSA;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto blocos_densa_8w = [](int N) -> uint32_t {
            constexpr int POR_BLOCO = 8 * R_DENSA;
            return uint32_t((N + POR_BLOCO - 1) / POR_BLOCO);
        };
        auto blocos_wmma = [](int N, int ondas_blk, int ntil) -> uint32_t {
            const int por_bloco = 16 * ondas_blk * ntil;
            return uint32_t((N + por_bloco - 1) / por_bloco);
        };
        constexpr bool wmma = DENSAS_WMMA;
        auto checar = [](const char* etapa) { exigir_hip_verify_m16(hipGetLastError(), etapa); };

        float* res_atual = arena_.residuo_a;
        float* res_prox = arena_.residuo_b;

        // 1) Embedding das V vagas -> res_atual
        {
            hipLaunchKernelGGL((embedding_lote_m16<V>), dim3(uint32_t(M)), dim3(128), 0, fluxo,
                               banco_, pesos_.embed_peso, pesos_.embed_escala, res_atual);
            checar("embedding_lote_m16");
        }

        // 2) Norma HC inicial da camada 0 (sem combine)
        {
            f3_qsahc::ParamHCNorma p{};
            p.x = res_atual;
            p.w_norma = pesos_.camadas[0].hc_attn.norma;
            p.normado = arena_.hc_norm;
            hipLaunchKernelGGL((hc_normar_lote_m16<false>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
            checar("hc_normar_L00");
        }

        // 3) 48 camadas (camada 1 inclui PLE/Engram antes da atenção)
        for (int c = 0; c < int(dimensoes_modelo::CAMADAS); ++c) {
            const auto& cam = pesos_.camadas[size_t(c)];

            if (c == CAMADA_PLE) {
                {
                    hipLaunchKernelGGL((ple_reunir_lote_m16<V>), dim3(uint32_t(M)), dim3(256), 0, fluxo,
                                       banco_, arena_.ple_emb);
                    checar("ple_reunir");

                    if constexpr (wmma) {
                        hipLaunchKernelGGL((densa_w8a16_wmma_lote_m16<V, dimensoes_modelo::OCULTO, 256, 4, 1>),
                                           dim3(blocos_wmma(int(dimensoes_modelo::HC_LARGURA), 4, 1)), dim3(128), 0, fluxo,
                                           pesos_.ple.key_peso, pesos_.ple.key_escala, arena_.ple_emb,
                                           int(dimensoes_modelo::HC_LARGURA), arena_.ple_key);
                        checar("ple_key_proj_wmma");

                        hipLaunchKernelGGL((densa_w8a16_wmma_splitk4_lote_m16<V, dimensoes_modelo::OCULTO>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                           pesos_.ple.value_peso, pesos_.ple.value_escala, arena_.ple_emb,
                                           int(dimensoes_modelo::OCULTO), arena_.ple_val);
                        checar("ple_value_proj_wmma");
                    } else if constexpr (V <= 2) {
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 2, 4>),
                                           dim3(uint32_t((int(dimensoes_modelo::HC_LARGURA) + 7) / 8)), dim3(128), 0, fluxo,
                                           pesos_.ple.key_peso, pesos_.ple.key_escala, arena_.ple_emb,
                                           int(dimensoes_modelo::HC_LARGURA), arena_.ple_key, nullptr);
                        checar("ple_key_proj_sem_lds");

                        // value junto de key: as duas leem ple_emb, e cada uma grava a sua saída.
                        exigir_hip_verify_m16(
                            lancar_kernel_m16(OrdemM16::JUNTO,
                                              densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 2, 4>,
                                              dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 7) / 8)), dim3(128), fluxo,
                                              pesos_.ple.value_peso, pesos_.ple.value_escala, arena_.ple_emb,
                                              int(dimensoes_modelo::OCULTO), arena_.ple_val, nullptr),
                            "ple_value_proj_sem_lds");
                    } else {
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 8>),
                                           dim3(blocos_densa_8w(dimensoes_modelo::HC_LARGURA)), dim3(256), 0, fluxo,
                                           pesos_.ple.key_peso, pesos_.ple.key_escala, arena_.ple_emb,
                                           int(dimensoes_modelo::HC_LARGURA), arena_.ple_key, nullptr);
                        checar("ple_key_proj");

                        exigir_hip_verify_m16(
                            lancar_kernel_m16(OrdemM16::JUNTO,
                                              densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 8>,
                                              dim3(blocos_densa_8w(dimensoes_modelo::OCULTO)), dim3(256), fluxo,
                                              pesos_.ple.value_peso, pesos_.ple.value_escala, arena_.ple_emb,
                                              int(dimensoes_modelo::OCULTO), arena_.ple_val, nullptr),
                            "ple_value_proj");
                    }

                    hipLaunchKernelGGL(ple_normar_lote_m16, dim3(uint32_t(4 * M)), dim3(128), 0, fluxo,
                                       arena_.ple_key, pesos_.ple.norm_key, arena_.ple_key_norm);
                    checar("ple_norm_key");

                    // norm_query junto de norm_key: lê o resíduo e grava ple_query_norm, que a outra não toca.
                    exigir_hip_verify_m16(lancar_kernel_m16(OrdemM16::JUNTO, ple_normar_lote_m16, dim3(uint32_t(4 * M)),
                                                            dim3(128), fluxo, res_atual, pesos_.ple.norm_query,
                                                            arena_.ple_query_norm),
                                          "ple_norm_query");

                    hipLaunchKernelGGL(ple_porta_lote_m16, dim3(uint32_t(M)), dim3(128), 0, fluxo,
                                       arena_.ple_key_norm, arena_.ple_query_norm, arena_.ple_val, arena_.ple_gated);
                    checar("ple_porta");

                    hipLaunchKernelGGL((ple_normar_conv_vagas_lote_m16<V>), dim3(uint32_t(4 * M)), dim3(128), 0, fluxo,
                                       banco_, arena_.ple_gated, pesos_.ple.norm_conv);
                    checar("ple_norm_conv");

                    hipLaunchKernelGGL((ple_conv_residual_lote_m16<V>), dim3(uint32_t(dimensoes_modelo::HC_LARGURA / 256), uint32_t(V)), dim3(256), 0, fluxo,
                                       banco_, pesos_.ple.conv1d, res_atual, arena_.ple_gated, res_prox);
                    checar("ple_conv_residual");
                    std::swap(res_atual, res_prox);

                    f3_qsahc::ParamHCNorma p{};
                    p.x = res_atual;
                    p.w_norma = cam.hc_attn.norma;
                    p.normado = arena_.hc_norm;
                    hipLaunchKernelGGL((hc_normar_lote_m16<false>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
                    checar("hc_normar_L01_pos_ple");
                }
            }

            // HC Atenção: down+inject (324 x 10240) e up+mistura (10240 x 320)
            {
                if constexpr (wmma) {
                    hipLaunchKernelGGL((densa_hc_baixo_wmma_s8_lote_m16<V>),
                                       dim3(uint32_t((f3_qsahc::LINHAS_HC_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                                       cam.hc_attn.down_peso, cam.hc_attn.down_escala, arena_.hc_norm,
                                       f3_qsahc::LINHAS_HC_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("hc_attn_down_wmma");
                } else if constexpr (V <= 2) {
                    constexpr int R_HCD = (V == 2) ? 2 : 1;
                    constexpr int POR_BLK_HCD = 2 * R_HCD;
                    hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, R_HCD, 2>),
                                       dim3(uint32_t((f3_qsahc::LINHAS_HC_BAIXO + POR_BLK_HCD - 1) / POR_BLK_HCD)), dim3(64), 0, fluxo,
                                       cam.hc_attn.down_peso, cam.hc_attn.down_escala, arena_.hc_norm,
                                       f3_qsahc::LINHAS_HC_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("hc_attn_down_sem_lds");
                } else {
                    hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO>),
                                       dim3(blocos_densa(f3_qsahc::LINHAS_HC_BAIXO)), dim3(128), 0, fluxo,
                                       cam.hc_attn.down_peso, cam.hc_attn.down_escala, arena_.hc_norm,
                                       f3_qsahc::LINHAS_HC_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("hc_attn_down");
                }
            }

            {
                const int tap_idx_hc = dflash2::TAP_MODO_HC_MEAN_DF2
                    ? ((c > 0) ? dflash2::indice_tap_camada(c - 1) : -1)
                    : dflash2::indice_tap_camada(c);
                const bool com_tap = (taps_dflash2_dev_ != nullptr && tap_idx_hc >= 0);
                const float* tap_res = (com_tap && dflash2::TAP_MODO_HC_MEAN_DF2) ? res_atual : nullptr;
                uint16_t* tap_dst = com_tap ? (taps_dflash2_dev_ + size_t(tap_idx_hc) * size_t(dflash2::OCULTO_DF2))
                                            : nullptr;
                if constexpr (wmma) {
                    if (com_tap) {
                        hipLaunchKernelGGL((densa_hc_cima_wmma_lote_m16<V, true>),
                                           dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                                           cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_.hc_silu, arena_.hc_norm,
                                           arena_.hc_mix, tap_res, tap_dst, TOKENS_POR_VAGA);
                        checar("hc_attn_up_wmma_tap");
                    } else {
                        hipLaunchKernelGGL((densa_hc_cima_wmma_lote_m16<V>),
                                           dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                                           cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_.hc_silu, arena_.hc_norm,
                                           arena_.hc_mix);
                        checar("hc_attn_up_wmma");
                    }
                } else {
                    if (com_tap) {
                        hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V, true>),
                                           dim3(uint32_t(dimensoes_modelo::OCULTO / 8)), dim3(256), 0, fluxo,
                                           cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_.hc_silu, arena_.hc_norm,
                                           arena_.hc_mix, tap_res, tap_dst, TOKENS_POR_VAGA);
                        checar("hc_attn_up_tap");
                    } else {
                        hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                           dim3(256), 0, fluxo,
                                           cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_.hc_silu, arena_.hc_norm,
                                           arena_.hc_mix);
                        checar("hc_attn_up");
                    }
                }
            }

            // Bloco de atenção: GDN ou QSA
            if (!cam.qsa) {
                const int ig = indice_GDN_camada(c);
                {
                    if (cam.ent_mxfp4) {
                        if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                            static_assert((GDN_LINHAS_ENTRADA % 16) == 0, "GDN_LINHAS_ENTRADA must be a multiple of 16 for W4A16");
                            static_assert((dimensoes_modelo::GDN_LINHA_PORTAS % 16) == 0,
                                          "GDN_LINHA_PORTAS must be a multiple of 16 for W4A16");
                            constexpr int n_gdn_w4 = int(dimensoes_modelo::GDN_LINHA_PORTAS);
                            constexpr int n_ab = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
                            const uint32_t grid_mxfp4 = blocos_wmma(n_gdn_w4, 4, 2);
                            const uint32_t grid_ab = uint32_t((n_ab + 3) / 4);
                            hipLaunchKernelGGL((densa_w4a16_wmma_lote_m16<V, dimensoes_modelo::OCULTO, 256, 4, 2, true>),
                                               dim3(grid_mxfp4 + grid_ab), dim3(128), 0, fluxo,
                                               reinterpret_cast<const uint8_t*>(cam.ent_peso), cam.ent_escala_e8m0,
                                               arena_.hc_mix, n_gdn_w4, arena_.gdn_qkvzba, GDN_LINHAS_ENTRADA,
                                               cam.ent_ab_peso, cam.ent_ab_escala, n_ab);
                            checar("gdn_in_proj_w4a16_ab_fundida");
                        }
                    } else if constexpr (wmma) {
                        hipLaunchKernelGGL((densa_w8a16_wmma_lote_m16<V, dimensoes_modelo::OCULTO, 256, 4, 1>),
                                           dim3(blocos_wmma(GDN_LINHAS_ENTRADA, 4, 1)), dim3(128), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, GDN_LINHAS_ENTRADA,
                                           arena_.gdn_qkvzba);
                        checar("gdn_in_proj_wmma");
                    } else if constexpr (V <= 2) {
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 2, 4>),
                                           dim3(uint32_t((GDN_LINHAS_ENTRADA + 7) / 8)), dim3(128), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, GDN_LINHAS_ENTRADA,
                                           arena_.gdn_qkvzba, nullptr);
                        checar("gdn_in_proj_sem_lds");
                    } else {
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 8>),
                                           dim3(blocos_densa_8w(GDN_LINHAS_ENTRADA)), dim3(256), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, GDN_LINHAS_ENTRADA,
                                           arena_.gdn_qkvzba, nullptr);
                        checar("gdn_in_proj");
                    }
                }

                {
                    hipLaunchKernelGGL((gdn_recorrencia_lote_m16<V>),
                                       dim3(uint32_t(dimensoes_modelo::GDN_CABECAS_V * 4), uint32_t(V)), dim3(128), 0, fluxo,
                                       banco_, ig, arena_.gdn_qkvzba, cam.gdn_conv_w, cam.gdn_a_log, cam.gdn_dt_bias,
                                       cam.gdn_norma, arena_.gdn_parcial, gdn_bilhetes_dev_, arena_.gdn_norm_saida);
                    checar("gdn_recorrencia");
                }

                {
                    if (cam.sai_mxfp4) {
                        static_assert((int(dimensoes_modelo::OCULTO) % 16) == 0, "OCULTO must be a multiple of 16 for W4A16 WMMA");
                        hipLaunchKernelGGL((densa_w4a16_wmma_splitk4_lote_m16<V, dimensoes_modelo::GDN_DIM_V>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                           reinterpret_cast<const uint8_t*>(cam.sai_peso), cam.sai_escala_e8m0,
                                           arena_.gdn_norm_saida, int(dimensoes_modelo::OCULTO), arena_.bloco_saida);
                        checar("gdn_out_proj_w4a16_wmma");
                    } else if constexpr (wmma) {
                        hipLaunchKernelGGL((densa_w8a16_wmma_splitk4_lote_m16<V, dimensoes_modelo::GDN_DIM_V>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.gdn_norm_saida, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida);
                        checar("gdn_out_proj_wmma");
                    } else if constexpr (V <= 2) {
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::GDN_DIM_V, f3_qsahc::GEMV_F32, 2, 4>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 7) / 8)), dim3(128), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.gdn_norm_saida, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida, nullptr);
                        checar("gdn_out_proj_sem_lds");
                    } else {
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::GDN_DIM_V, f3_qsahc::GEMV_F32, 8>),
                                           dim3(blocos_densa_8w(dimensoes_modelo::OCULTO)), dim3(256), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.gdn_norm_saida, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida, nullptr);
                        checar("gdn_out_proj");
                    }
                }
            } else {
                const int iq = indice_QSA_camada(c);
                {
                    if (cam.ent_mxfp4) {
                        if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                            static_assert((f3_qsahc::LINHAS_ENTRADA % 16) == 0, "QSA LINHAS_ENTRADA must be a multiple of 16 for W4A16");
                            hipLaunchKernelGGL((densa_w4a16_wmma_lote_m16<V, dimensoes_modelo::OCULTO, 256, 8, 1>),
                                               dim3(blocos_wmma(f3_qsahc::LINHAS_ENTRADA, 8, 1)), dim3(256), 0, fluxo,
                                               reinterpret_cast<const uint8_t*>(cam.ent_peso), cam.ent_escala_e8m0,
                                               arena_.hc_mix, f3_qsahc::LINHAS_ENTRADA, arena_.qsa_entrada);
                            checar("qsa_entrada_w4a16_wmma");
                        }
                    } else if constexpr (wmma) {
                        hipLaunchKernelGGL((densa_w8a16_wmma_lote_m16<V, dimensoes_modelo::OCULTO, 256, 4, 1>),
                                           dim3(blocos_wmma(f3_qsahc::LINHAS_ENTRADA, 4, 1)), dim3(128), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, f3_qsahc::LINHAS_ENTRADA,
                                           arena_.qsa_entrada);
                        checar("qsa_entrada_wmma");
                    } else if constexpr (V <= 2) {
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 2, 4>),
                                           dim3(uint32_t((int(f3_qsahc::LINHAS_ENTRADA) + 7) / 8)), dim3(128), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, f3_qsahc::LINHAS_ENTRADA,
                                           arena_.qsa_entrada, nullptr);
                        checar("qsa_entrada_sem_lds");
                    } else {
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, f3_qsahc::GEMV_F32, 8>),
                                           dim3(blocos_densa_8w(f3_qsahc::LINHAS_ENTRADA)), dim3(256), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, f3_qsahc::LINHAS_ENTRADA,
                                           arena_.qsa_entrada, nullptr);
                        checar("qsa_entrada");
                    }
                }

                {
                    constexpr uint32_t ITENS_PREP = uint32_t(f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1);
                    hipLaunchKernelGGL((qsa_preparar_lote_m16<V>), dim3(ITENS_PREP, uint32_t(M)), dim3(32), 0, fluxo,
                                       banco_, iq, cam.qsa_pesos, arena_.qsa_entrada, arena_.qsa_q, arena_.qsa_iq);
                    checar("qsa_preparar");

                    hipLaunchKernelGGL((qsa_pontuar_lote_m16<V>),
                                       dim3(qsa_blocos_pontuacao_m16<V>(), uint32_t(V)), dim3(256), 0, fluxo,
                                       banco_, iq, arena_.qsa_iq, arena_.qsa_escores);
                    checar("qsa_pontuar");

                    hipLaunchKernelGGL((qsa_selecionar_lote_m16<V>),
                                       dim3(uint32_t(TOKENS_POR_VAGA), uint32_t(V)), dim3(32 * ONDAS_SELECAO_M16), 0, fluxo,
                                       banco_, arena_.qsa_escores, arena_.qsa_ids, arena_.qsa_contagem);
                    checar("qsa_selecionar");

                    constexpr uint32_t BLOCOS_PARTE = uint32_t((QSA_PARTES_VERIFY + f3_qsahc::ONDAS_ATENCAO - 1) /
                                                               f3_qsahc::ONDAS_ATENCAO);
                    if (banco_.vagas[0].qsa_k_escala[iq] != nullptr) {
                        hipLaunchKernelGGL((qsa_atender_lote_m16<V, true>),
                                           dim3(BLOCOS_PARTE, uint32_t(f3_qsahc::CAB_KV), uint32_t(V)), dim3(128), 0, fluxo,
                                           banco_, iq, arena_.qsa_q, arena_.qsa_ids, arena_.qsa_contagem,
                                           arena_.qsa_parc_o, arena_.qsa_parc_ml);
                    } else {
                        hipLaunchKernelGGL((qsa_atender_lote_m16<V, false>),
                                           dim3(BLOCOS_PARTE, uint32_t(f3_qsahc::CAB_KV), uint32_t(V)), dim3(128), 0, fluxo,
                                           banco_, iq, arena_.qsa_q, arena_.qsa_ids, arena_.qsa_contagem,
                                           arena_.qsa_parc_o, arena_.qsa_parc_ml);
                    }
                    checar("qsa_atender");

                    hipLaunchKernelGGL(qsa_combinar_lote_m16,
                                       dim3(uint32_t(f3_qsahc::CAB_Q / 4), uint32_t(M)), dim3(128), 0, fluxo,
                                       arena_.qsa_parc_o, arena_.qsa_parc_ml, arena_.qsa_contagem,
                                       arena_.qsa_entrada, arena_.qsa_y);
                    checar("qsa_combinar");
                }

                {
                    if (cam.sai_mxfp4) {
                        if constexpr (propriedades_modelo::ENTRADAS_MXFP4) {
                            static_assert((int(dimensoes_modelo::OCULTO) % 16) == 0, "OCULTO must be a multiple of 16 for W4A16 WMMA");
                            hipLaunchKernelGGL((densa_w4a16_wmma_splitk4_lote_m16<V, f3_qsahc::DIM_ATENCAO>),
                                               dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                               reinterpret_cast<const uint8_t*>(cam.sai_peso), cam.sai_escala_e8m0,
                                               arena_.qsa_y, int(dimensoes_modelo::OCULTO), arena_.bloco_saida);
                            checar("qsa_o_proj_w4a16_wmma");
                        }
                    } else if constexpr (wmma) {
                        hipLaunchKernelGGL((densa_w8a16_wmma_splitk4_lote_m16<V, f3_qsahc::DIM_ATENCAO>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(128), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.qsa_y, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida);
                        checar("qsa_o_proj_wmma");
                    } else if constexpr (V <= 2) {
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, f3_qsahc::DIM_ATENCAO, f3_qsahc::GEMV_F32, 2, 4>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 7) / 8)), dim3(128), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.qsa_y, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida, nullptr);
                        checar("qsa_o_proj_sem_lds");
                    } else {
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, f3_qsahc::DIM_ATENCAO, f3_qsahc::GEMV_F32, 8>),
                                           dim3(blocos_densa_8w(dimensoes_modelo::OCULTO)), dim3(256), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.qsa_y, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida, nullptr);
                        checar("qsa_o_proj");
                    }
                }
            }

            // Fusão HC_combine(Atenção) + RMSNorm(HC_MoE)
            {
                f3_qsahc::ParamHCNorma p{};
                p.x = res_atual;
                p.y_bloco = arena_.bloco_saida;
                p.inject = arena_.hc_inject;
                p.x_saida = res_prox;
                p.w_norma = cam.hc_mlp.norma;
                p.normado = arena_.hc_norm;
                hipLaunchKernelGGL((hc_normar_lote_m16<true>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
                checar("hc_combine_norm_mlp");
                std::swap(res_atual, res_prox);
            }

            // HC MoE: down+inject e up+mistura
            {
                if constexpr (wmma) {
                    hipLaunchKernelGGL((densa_hc_baixo_wmma_s8_lote_m16<V>),
                                       dim3(uint32_t((f3_qsahc::LINHAS_HC_BAIXO + 15) / 16)), dim3(256), 0, fluxo,
                                       cam.hc_mlp.down_peso, cam.hc_mlp.down_escala, arena_.hc_norm,
                                       f3_qsahc::LINHAS_HC_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("hc_mlp_down_wmma");
                } else if constexpr (V <= 2) {
                    constexpr int R_HCD = (V == 2) ? 2 : 1;
                    constexpr int POR_BLK_HCD = 2 * R_HCD;
                    hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, R_HCD, 2>),
                                       dim3(uint32_t((f3_qsahc::LINHAS_HC_BAIXO + POR_BLK_HCD - 1) / POR_BLK_HCD)), dim3(64), 0, fluxo,
                                       cam.hc_mlp.down_peso, cam.hc_mlp.down_escala, arena_.hc_norm,
                                       f3_qsahc::LINHAS_HC_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("hc_mlp_down_sem_lds");
                } else {
                    hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO>),
                                       dim3(blocos_densa(f3_qsahc::LINHAS_HC_BAIXO)), dim3(128), 0, fluxo,
                                       cam.hc_mlp.down_peso, cam.hc_mlp.down_escala, arena_.hc_norm,
                                       f3_qsahc::LINHAS_HC_BAIXO, arena_.hc_inject, arena_.hc_silu);
                    checar("hc_mlp_down");
                }
            }

            {
                if constexpr (wmma) {
                    hipLaunchKernelGGL((densa_hc_cima_wmma_lote_m16<V>),
                                       dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                                       cam.hc_mlp.up_peso, cam.hc_mlp.up_escala, arena_.hc_silu, arena_.hc_norm,
                                       arena_.hc_mix);
                    checar("hc_mlp_up_wmma");
                } else {
                    hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                       dim3(256), 0, fluxo,
                                       cam.hc_mlp.up_peso, cam.hc_mlp.up_escala, arena_.hc_silu, arena_.hc_norm,
                                       arena_.hc_mix);
                    checar("hc_mlp_up");
                }
            }

            // Bloco MoE W4A16 híbrido: roteador+topk fundidos em (N_EXPERTS/8 + 1) × 256 via ticket,
            // gate+up e down em fatias de mesmo custo, uma por grupo de trabalho, e redução pós-MoE.
            {
                hipLaunchKernelGGL((moe_roteador_topk_fundido_lote_m16<V>),
                                   dim3(uint32_t(f3moe::N_EXPERTS / 8 + 1)), dim3(256), 0, fluxo,
                                   arena_.hc_mix, cam.moe_router, cam.moe_shared_gate, arena_.moe_logits,
                                   moe_ticket_dev_, arena_.moe_tabela, arena_.moe_custos,
                                   arena_.moe_x_fp16);
                checar("moe_roteador_topk_fundido");
            }

            {
                hipLaunchKernelGGL((moe_gate_up_hibrido_lote_m16<V>),
                                   dim3(GRADE_MOE), dim3(128), 0, fluxo,
                                   cam.moe_banco, arena_.moe_tabela, arena_.moe_custos, arena_.moe_x_fp16, arena_.moe_h);
                checar("moe_gate_up_hibrido");
            }

            {
                hipLaunchKernelGGL((moe_down_hibrido_lote_m16<V>),
                                   dim3(GRADE_MOE), dim3(128), 0, fluxo,
                                   cam.moe_banco, arena_.moe_tabela, arena_.moe_custos, arena_.moe_h, arena_.moe_y_slot);
                checar("moe_down_hibrido");
            }

            // Fusão moe_combinar (k = 0..10 ordenado em L2) + HC_combine(MoE) + RMSNorm em (4, M) × 256
            {
                if (c == 0) {
                    hipLaunchKernelGGL((hc_combinar_normar_pos_moe_lote_m16<V, 0>),
                                       dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0, fluxo,
                                       banco_, arena_.moe_tabela, arena_.moe_y_slot, res_atual, arena_.hc_inject,
                                       res_prox, nullptr, nullptr);
                    checar("hc_combine_pos_moe_L00");
                    std::swap(res_atual, res_prox);
                } else if (c + 1 < int(dimensoes_modelo::CAMADAS)) {
                    hipLaunchKernelGGL((hc_combinar_normar_pos_moe_lote_m16<V, 1>),
                                       dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0, fluxo,
                                       banco_, arena_.moe_tabela, arena_.moe_y_slot, res_atual, arena_.hc_inject,
                                       res_prox, pesos_.camadas[size_t(c + 1)].hc_attn.norma, arena_.hc_norm);
                    checar("hc_combine_norm_pos_moe");
                    std::swap(res_atual, res_prox);
                } else {
                    hipLaunchKernelGGL((hc_combinar_normar_pos_moe_lote_m16<V, 2>),
                                       dim3(uint32_t(f3_qsahc::HC), uint32_t(M)), dim3(256), 0, fluxo,
                                       banco_, arena_.moe_tabela, arena_.moe_y_slot, res_atual, arena_.hc_inject,
                                       nullptr, pesos_.hc_final.norma, arena_.hc_norm);
                    checar("hc_combine_norm_pos_moe_final");
                }
            }
        }

        // 4) Mixer HC final (down N=320 sem inject + up+mistura)
        {
            if constexpr (wmma) {
                hipLaunchKernelGGL((densa_hc_baixo_wmma_s8_lote_m16<V>),
                                   dim3(uint32_t((f3_qsahc::LOWRANK + 15) / 16)), dim3(256), 0, fluxo,
                                   pesos_.hc_final.down_peso, pesos_.hc_final.down_escala, arena_.hc_norm,
                                   f3_qsahc::LOWRANK, nullptr, arena_.hc_silu);
                checar("hc_final_down_wmma");
            } else if constexpr (V <= 2) {
                constexpr int R_HCD = (V == 2) ? 2 : 1;
                constexpr int POR_BLK_HCD = 2 * R_HCD;
                hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO, R_HCD, 2>),
                                   dim3(uint32_t((f3_qsahc::LOWRANK + POR_BLK_HCD - 1) / POR_BLK_HCD)), dim3(64), 0, fluxo,
                                   pesos_.hc_final.down_peso, pesos_.hc_final.down_escala, arena_.hc_norm,
                                   f3_qsahc::LOWRANK, nullptr, arena_.hc_silu);
                checar("hc_final_down_sem_lds");
            } else {
                hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::HC_LARGURA, f3_qsahc::GEMV_HC_BAIXO>),
                                   dim3(blocos_densa(f3_qsahc::LOWRANK)), dim3(128), 0, fluxo,
                                   pesos_.hc_final.down_peso, pesos_.hc_final.down_escala, arena_.hc_norm,
                                   f3_qsahc::LOWRANK, nullptr, arena_.hc_silu);
                checar("hc_final_down");
            }
        }

        {
            if constexpr (wmma) {
                hipLaunchKernelGGL((densa_hc_cima_wmma_lote_m16<V>),
                                   dim3(uint32_t(f3_qsahc::LINHAS_HC_CIMA / 128)), dim3(256), 0, fluxo,
                                   pesos_.hc_final.up_peso, pesos_.hc_final.up_escala, arena_.hc_silu, arena_.hc_norm,
                                   arena_.hc_mix);
                checar("hc_final_up_wmma");
            } else {
                hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V>), dim3(uint32_t(dimensoes_modelo::OCULTO / 8)),
                                   dim3(256), 0, fluxo,
                                   pesos_.hc_final.up_peso, pesos_.hc_final.up_escala, arena_.hc_silu, arena_.hc_norm,
                                   arena_.hc_mix);
                checar("hc_final_up");
            }
        }

        // 5) Cabeça lm_head + argmax/amostragem + verificação MTP
        {
            if (estocastico) {
                const uint64_t off = (arena_.bytes_usados + 255u) & ~uint64_t(255u);
                const uint64_t n_logits = uint64_t(M) * uint64_t(dimensoes_modelo::VOCABULARIO);
                const uint64_t need = n_logits * (sizeof(float) + sizeof(uint32_t));
                float* logits_dev = (off + need <= arena_bytes_)
                    ? reinterpret_cast<float*>(arena_base_ + off)
                    : logits_stoch_own_dev_;
                uint32_t* lista_dev = reinterpret_cast<uint32_t*>(logits_dev + n_logits);
                // Mesma rota do refino guloso (WMMA com 3 e 4 vagas): vagas com T = 0 num lote misto somam na mesma ordem.
                if constexpr (V >= 3) {
                    hipLaunchKernelGGL((cabeca_faixa_wmma_lote_m16<V>), dim3(uint32_t(CABECA_FAIXAS_P4)), dim3(256), 0, fluxo,
                                       arena_.hc_mix, pesos_.lm_head_peso, pesos_.lm_head_escala,
                                       logits_dev);
                    checar("cabeca_faixa_wmma_lote_m16(stoch)");
                } else {
                    hipLaunchKernelGGL((cabeca_converter_x_f16_lote_m16<V>), dim3(uint32_t(M)), dim3(256), 0, fluxo,
                                       arena_.hc_mix, arena_.cabeca_x_f16);
                    checar("cabeca_converter_x_f16(stoch)");
                    hipLaunchKernelGGL((cabeca_faixa_lote_m16<V>), dim3(uint32_t(CABECA_FAIXAS_P4)), dim3(128), 0, fluxo,
                                       arena_.cabeca_x_f16, pesos_.lm_head_peso, pesos_.lm_head_escala,
                                       logits_dev);
                    checar("cabeca_faixa_lote_m16(stoch)");
                }
                megakernel::amostragem::lancar_sorteio<uint32_t(dimensoes_modelo::VOCABULARIO)>(
                    logits_dev, linhas_sorteio_(), estado_sorteio_dev_, lista_dev, stoch_tokens_dev_, fluxo, checar);
                hipLaunchKernelGGL((consolidar_verificar_estocastico_lote_m16<V>), dim3(uint32_t(V)), dim3(32), 0, fluxo,
                                   banco_, stoch_tokens_dev_, resumo_dev_);
                checar("consolidar_verificar_estocastico_lote_m16");
            } else {
                if constexpr (V <= 2) {
                    hipLaunchKernelGGL((cabeca_triagem_wmma_lote_m16<V>), dim3(CABECA_TRIAGEM_BLOCOS), dim3(256),
                                       0, fluxo, pesos_.lm_head_planos->alto, pesos_.lm_head_planos->par,
                                       arena_.hc_mix, int(dimensoes_modelo::VOCABULARIO), tri_z_, linhas_sorteio_(),
                                       tri_sup_dev_, tri_inf_dev_, arena_.cabeca_x_f16);
                    checar("cabeca_triagem_2planos_wmma");

                    hipLaunchKernelGGL((cabeca_refino_planos_sem_lds_lote_m16<V>), dim3(CABECA_TRIAGEM_BLOCOS),
                                       dim3(256), 0, fluxo, pesos_.lm_head_planos->alto,
                                       pesos_.lm_head_planos->baixo, pesos_.lm_head_escala, arena_.cabeca_x_f16,
                                       int(dimensoes_modelo::VOCABULARIO), linhas_sorteio_(), tri_sup_dev_, tri_inf_dev_,
                                       tri_parcial_dev_, tri_ticket_dev_, tri_saida_dev_);
                    checar("cabeca_refino_2planos_sem_lds");
                } else {
                    hipLaunchKernelGGL((cabeca_triagem_wmma_lote_m16<V>), dim3(CABECA_TRIAGEM_BLOCOS), dim3(256), 0, fluxo,
                                       pesos_.lm_head_planos->alto, pesos_.lm_head_planos->par,
                                       arena_.hc_mix, int(dimensoes_modelo::VOCABULARIO), tri_z_, linhas_sorteio_(),
                                       tri_sup_dev_, tri_inf_dev_);
                    checar("cabeca_triagem_2planos_wmma");

                    hipLaunchKernelGGL((cabeca_refino_wmma_lote_m16<V>), dim3(CABECA_TRIAGEM_BLOCOS), dim3(256), 0, fluxo,
                                       pesos_.lm_head_peso, pesos_.lm_head_escala, arena_.hc_mix,
                                       int(dimensoes_modelo::VOCABULARIO), linhas_sorteio_(), tri_sup_dev_, tri_inf_dev_,
                                       tri_parcial_dev_, tri_ticket_dev_, tri_saida_dev_);
                    checar("cabeca_refino_2planos_wmma");
                }

                hipLaunchKernelGGL((argmax_verificar_mtp_triagem_lote_m16<V>), dim3(uint32_t(V)), dim3(32), 0, fluxo,
                                   banco_, tri_saida_dev_, resumo_dev_);
                checar("argmax_verificar_mtp_triagem");
            }
            if constexpr (V == 1) {
                if (incluir_publicacao) {
                    BancoVagasPublicarM16<1> bp{};
                    bp.conv_entrada[0] = banco_.vagas[0].ple_conv_entrada;
                    bp.ple_conv_state[0] = const_cast<uint16_t*>(banco_.vagas[0].ple_conv_estado);
                    bp.num_bonus[0] = banco_.vagas[0].mtp_num_bonus;
                    constexpr uint32_t BLOCOS_PUB = uint32_t((dimensoes_modelo::HC_LARGURA + 255) / 256);
                    hipLaunchKernelGGL((publicar_ple_lote_m16<1>), dim3(BLOCOS_PUB, 1u), dim3(256), 0, fluxo, bp);
                    checar("publicar_ple_fundido_verify");
                }
            }
        }
    }

    /** Restaura tri_inf_dev_/tri_ticket_dev_ e moe_ticket_dev_ após execução interrompida. */
    void garantir_triagem_limpa_() {
        if (!tri_sujo_) return;
        if (tri_inf_dev_) {
            constexpr int M = megakernel::lote_real_m16::TOKENS_POR_VAGA * V;
            std::array<int32_t, M> inf_ini;
            inf_ini.fill(INT32_MIN);
            exigir_hip_verify_m16(hipMemcpy(tri_inf_dev_, inf_ini.data(), sizeof(inf_ini), hipMemcpyHostToDevice),
                                  "triagem reset inf");
            if (tri_ticket_dev_)
                exigir_hip_verify_m16(hipMemset(tri_ticket_dev_, 0, sizeof(unsigned int)), "triage reset ticket");
        }
        if (moe_ticket_dev_)
            exigir_hip_verify_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "moe reset ticket");
        if (gdn_bilhetes_dev_)
            exigir_hip_verify_m16(hipMemset(gdn_bilhetes_dev_, 0, GDN_BILHETES_BYTES), "gdn reset bilhetes");
        tri_sujo_ = false;
    }

    /** Libera os buffers scratch da triagem 2-planos (idempotente; usada no destrutor e no rollback do construtor). */
    void liberar_triagem_() noexcept {
        if (tri_saida_dev_) { (void)hipFree(tri_saida_dev_); tri_saida_dev_ = nullptr; }
        if (tri_ticket_dev_) { (void)hipFree(tri_ticket_dev_); tri_ticket_dev_ = nullptr; }
        if (tri_parcial_dev_) { (void)hipFree(tri_parcial_dev_); tri_parcial_dev_ = nullptr; }
        if (tri_inf_dev_) { (void)hipFree(tri_inf_dev_); tri_inf_dev_ = nullptr; }
        if (tri_sup_dev_) { (void)hipFree(tri_sup_dev_); tri_sup_dev_ = nullptr; }
    }

    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    PesosModeloVerifyM16 pesos_;
    lote_real_m16::BancoVagasVerifyM16<V> banco_;
    lote_real_m16::ArenaVerifyM16 arena_;
    uint64_t arena_base_ = 0;
    uint64_t arena_bytes_ = 0;
    ExecutorServe* alias_b1_ = nullptr;
    hipGraph_t grafo_ = nullptr;
    hipGraphExec_t grafo_exec_ = nullptr;
    hipGraph_t grafo_pub_ = nullptr;
    hipGraphExec_t grafo_exec_pub_ = nullptr;
    hipGraph_t grafo_stoch_ = nullptr;
    hipGraphExec_t grafo_stoch_exec_ = nullptr;
    hipGraph_t grafo_stoch_pub_ = nullptr;
    hipGraphExec_t grafo_stoch_exec_pub_ = nullptr;
    megakernel::amostragem::ParamAmostragemDev* params_amostragem_dev_ = nullptr;
    int32_t* stoch_tokens_dev_ = nullptr;
    megakernel::amostragem::EstadoSorteio* estado_sorteio_dev_ = nullptr;  ///< [4 * V] redução do sorteio, zerada entre passos
    float* logits_stoch_own_dev_ = nullptr;
    std::array<megakernel::amostragem::ParamAmostragemDev, V> params_amostragem_prox_{};
    std::array<megakernel::amostragem::ParamAmostragemDev, V> params_na_gpu_{};  ///< cópia do que está em `params_amostragem_dev_`
    bool proximo_logits_inteiros_ = false;  ///< próximo passo com `top_p` ou `top_k`: usa o grafo que calcula todos os logits
    int32_t* resumo_dev_ = nullptr;
    unsigned int* moe_ticket_dev_ = nullptr;
    /** Bytes dos bilhetes da recorrência GDN: um contador por vaga e cabeça V. */
    static constexpr size_t GDN_BILHETES_BYTES = size_t(V) * size_t(dimensoes_modelo::GDN_CABECAS_V) * sizeof(uint32_t);
    uint32_t* gdn_bilhetes_dev_ = nullptr;
    bool publicar_proximo_ = false;
    uint16_t* taps_dflash2_dev_ = nullptr;
    float tri_z_ = lote_real_m16::CABECA_TRIAGEM_Z_PADRAO;
    float* tri_sup_dev_ = nullptr;
    int32_t* tri_inf_dev_ = nullptr;
    f3s::ResultadoCabeca* tri_parcial_dev_ = nullptr;
    unsigned int* tri_ticket_dev_ = nullptr;
    f3s::ResultadoCabeca* tri_saida_dev_ = nullptr;
    bool tri_sujo_ = false;
};

}  // namespace megakernel::host_win
