/**
 * Executor dedicado HIP + hipGraph_t para verify-m4 em lote real M = 4·V (V ∈ {1, 2, 3, 4}).
 *
 * Responsabilidades:
 * - resolver todos os pesos compartilhados das 48 camadas (HC, PLE, GDN, QSA, MoE, hc_final, lm_head, embedding) a
 *   partir das ligações do manifesto B1 verify-m4 e dos bancos já carregados;
 * - resolver os ponteiros de entrada, estado persistente e saída de cada vaga ativa do conjunto (BancoVagasVerifyM16<V>);
 * - fatiar a ArenaVerifyM16 dentro da ArenaM8B já residente;
 *   o plano da triagem do lm_head e os bancos dela são próprios;
 * - capturar na subida, num hipGraphExec_t, a cadeia de camadas + cabeça + verificação MTP; com uma vaga, o embedding e as
 *   camadas antes do PLE ficam fora do grafo e podem ir para a fila antes de o HOST ler os drafts;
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
 * opcionalmente restaura tri_melhor/tri_ticket para o estado inicial (INT32_MIN / 0) sem lançamento adicional.
 *
 * @param entradas pacote EntradasLoteGPU copiado por valor no kernarg (mesmo contrato de mk_copias_lancamento_v2)
 * @param tri_melhor palavras opcionais de tri_melhor_dev_ a restaurar para INT32_MIN antes do grafo
 * @param tri_melhor_n quantidade de palavras em tri_melhor
 * @param tri_ticket ponteiro opcional de tri_ticket_dev_ a zerar antes do grafo
 * @return void
 * @llmdoc Grid (1) × 256. Permite enfileirar entradas variáveis (tokens, controles GDN, comprimentos QSA) sem
 *   reconstruir ou atualizar o hipGraphExec_t capturado, e recupera a triagem de um passo interrompido.
 */
static __global__ void __launch_bounds__(256) aplicar_entradas_verify_m16_hip(
    megakernel::lote::EntradasLoteGPU entradas,
    int32_t* tri_melhor = nullptr,
    int tri_melhor_n = 0,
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
    if (tri_melhor && int(tid) < tri_melhor_n) tri_melhor[tid] = INT32_MIN;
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
 * Planos da triagem de uma cabeça na GPU, um de 2 bits e um só com os sinais: níveis, colunas exatas e estatística das linhas.
 *
 * @llmdoc Compartilhado via std::shared_ptr entre os executores da sessão. Uma instância para a lm_head do alvo e outra para a base
 *   da cabeça podada do rascunho.
 */
struct PlanosDaCabecaHIP {
    uint8_t* plano = nullptr;                            ///< bytes_plano_cabeca<2>(linhas)
    lote_real_m16::ParDoisBitsM16* par = nullptr;        ///< bytes_par_dois_bits(linhas)
    uint8_t* sinais = nullptr;                           ///< bytes_plano_cabeca<1>(linhas)
    lote_real_m16::ParDoisBitsM16* par_sinais = nullptr; ///< bytes_par_dois_bits(linhas)
    lote_real_m16::ColunasCabecaM16* colunas = nullptr;  ///< colunas exatas

    ~PlanosDaCabecaHIP() {
        if (colunas) (void)hipFree(colunas);
        if (par_sinais) (void)hipFree(par_sinais);
        if (sinais) (void)hipFree(sinais);
        if (par) (void)hipFree(par);
        if (plano) (void)hipFree(plano);
    }

    PlanosDaCabecaHIP() = default;
    PlanosDaCabecaHIP(const PlanosDaCabecaHIP&) = delete;
    PlanosDaCabecaHIP& operator=(const PlanosDaCabecaHIP&) = delete;

    /**
     * Aloca e empacota os dois planos na GPU, uma vez, na subida.
     *
     * @tparam Fonte LinhasInt8M16 ou LinhasMXFP4M16
     * @param fonte pesos residentes
     * @param linhas linhas da matriz, múltiplo de CABECA_LINHAS_BLOCO
     * @param exatas índices das colunas exatas, em ordem crescente
     * @return std::shared_ptr<PlanosDaCabecaHIP> planos prontos para a triagem
     * @throws std::runtime_error erro HIP de alocação, cópia, lançamento ou sincronização
     */
    template <class Fonte>
    static std::shared_ptr<PlanosDaCabecaHIP> construir(const Fonte& fonte, size_t linhas,
                                                    const uint16_t (&exatas)[lote_real_m16::CABECA_EXATAS]) {
        auto p = std::make_shared<PlanosDaCabecaHIP>();
        auto checar = [](hipError_t err, const char* ctx) {
            if (err != hipSuccess)
                throw std::runtime_error(std::string("two-bit head plane (") + ctx + "): " + hipGetErrorString(err));
        };
        lote_real_m16::ColunasCabecaM16 colunas{};
        for (int i = 0; i < lote_real_m16::CABECA_EXATAS; ++i) {
            colunas.lista[i] = exatas[i];
            colunas.mapa[exatas[i] / 32u] |= 1u << (exatas[i] % 32u);
        }
        checar(hipMalloc(reinterpret_cast<void**>(&p->plano), lote_real_m16::bytes_plano_cabeca<2>(linhas)), "alloc plane");
        checar(hipMalloc(reinterpret_cast<void**>(&p->par), lote_real_m16::bytes_par_dois_bits(linhas)), "alloc row statistics");
        checar(hipMalloc(reinterpret_cast<void**>(&p->sinais), lote_real_m16::bytes_plano_cabeca<1>(linhas)), "alloc sign plane");
        checar(hipMalloc(reinterpret_cast<void**>(&p->par_sinais), lote_real_m16::bytes_par_dois_bits(linhas)), "alloc sign row statistics");
        checar(hipMalloc(reinterpret_cast<void**>(&p->colunas), sizeof(colunas)), "alloc exact columns");
        checar(hipMemcpy(p->colunas, &colunas, sizeof(colunas), hipMemcpyHostToDevice), "copy exact columns");
        const dim3 grade(uint32_t(linhas / size_t(lote_real_m16::CABECA_LINHAS_BLOCO)));
        hipLaunchKernelGGL((lote_real_m16::empacotar_cabeca_m16<2, Fonte>), grade, dim3(32), 0, nullptr, fonte, p->colunas, int(linhas),
                           reinterpret_cast<uint32_t*>(p->plano), p->par);
        checar(hipGetLastError(), "empacotar_cabeca_m16<2>");
        hipLaunchKernelGGL((lote_real_m16::empacotar_cabeca_m16<1, Fonte>), grade, dim3(32), 0, nullptr, fonte, p->colunas, int(linhas),
                           reinterpret_cast<uint32_t*>(p->sinais), p->par_sinais);
        checar(hipGetLastError(), "empacotar_cabeca_m16<1>");
        checar(hipStreamSynchronize(nullptr), "sync empacotar_cabeca_m16");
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
    std::shared_ptr<PlanosDaCabecaHIP> lm_head_plano;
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
 * @throws std::runtime_error buffer ausente, tipo incompatível, endereço nulo ou falha HIP ao construir o plano da lm_head
 * @llmdoc Indexa os endereços já residentes do Plano sem copiá-los; a única alocação e leitura de VRAM ocorre uma vez na
 *   subida, via `PlanosDaCabecaHIP::construir` (menos da metade dos bytes da `lm_head` INT8, sincronizando o stream nulo). Com
 *   `gdn_mxfp4` ativo,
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
    p.lm_head_plano = PlanosDaCabecaHIP::construir(
        lote_real_m16::LinhasInt8M16{reinterpret_cast<const int8_t*>(p.lm_head_peso), p.lm_head_escala},
        size_t(dimensoes_modelo::VOCABULARIO), propriedades_modelo::ColunasExatasCabeca<dimensoes_modelo::MODELO_ID>::LISTA);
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
 *   subida (capturar()) e a executa com um hipGraphLaunch por passo após aplicar as entradas imediatas; com uma vaga, a
 *   abertura vai antes do grafo, no mesmo lançamento ou adiantada (antecipar_abertura_verify).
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
            constexpr size_t BYTES_RESUMO = 256u;  // os 9 int32 do resumo, com o resíduo alinhado logo depois
            constexpr size_t BYTES_RESIDUO =
                size_t(lote_real_m16::TOKENS_POR_VAGA) * size_t(dimensoes_modelo::HC_LARGURA) * sizeof(float);
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&resumo_dev_), BYTES_RESUMO + BYTES_RESIDUO),
                                  "verify M16 alloc resumo");
            residuo_abertura_dev_ = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(resumo_dev_) + BYTES_RESUMO);
        }
        try {
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&moe_ticket_dev_), sizeof(unsigned int)),
                                  "verify M16 alloc moe ticket");
            exigir_hip_verify_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "verify M16 init moe ticket");
            exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&params_amostragem_dev_), sizeof(params_amostragem_prox_)),
                                  "verify M16 alloc params_amostragem");
            exigir_hip_verify_m16(hipMemcpy(params_amostragem_dev_, params_na_gpu_.data(), sizeof(params_na_gpu_), hipMemcpyHostToDevice),
                                  "verify M16 init params_amostragem");
        } catch (...) {
            if (params_amostragem_dev_) { (void)hipFree(params_amostragem_dev_); params_amostragem_dev_ = nullptr; }
            if (moe_ticket_dev_) { (void)hipFree(moe_ticket_dev_); moe_ticket_dev_ = nullptr; }
            if (resumo_dev_) { (void)hipFree(resumo_dev_); resumo_dev_ = nullptr; }
            throw;
        }
        {
            constexpr int M = lote_real_m16::TOKENS_POR_VAGA * V;
            try {
                exigir_hip_verify_m16(
                    hipMalloc(reinterpret_cast<void**>(&tri_cotas_dev_),
                              size_t(M) * size_t(lote_real_m16::CABECA_UNIDADES) * sizeof(float)),
                    "triage alloc bounds");
                exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&tri_melhor_dev_), size_t(2 * M) * sizeof(long long)),
                                      "triage alloc best rows");
                exigir_hip_verify_m16(
                    hipMalloc(reinterpret_cast<void**>(&tri_parcial_dev_),
                              size_t(lote_real_m16::CABECA_GRUPOS) * size_t(M) *
                                  sizeof(f3s::ResultadoCabeca)),
                    "triagem alloc parcial");
                exigir_hip_verify_m16(hipMalloc(reinterpret_cast<void**>(&tri_ticket_dev_), sizeof(unsigned int)),
                                      "triagem alloc ticket");
                exigir_hip_verify_m16(
                    hipMalloc(reinterpret_cast<void**>(&tri_saida_dev_), size_t(M) * sizeof(f3s::ResultadoCabeca)),
                    "triage alloc output");
                std::array<int32_t, 4 * M> vazio;
                vazio.fill(INT32_MIN);
                exigir_hip_verify_m16(hipMemcpy(tri_melhor_dev_, vazio.data(), sizeof(vazio), hipMemcpyHostToDevice),
                                      "triage init best rows");
                exigir_hip_verify_m16(hipMemset(tri_ticket_dev_, 0, sizeof(unsigned int)), "triage init ticket");
            } catch (...) {
                liberar_triagem_();
                if (params_amostragem_dev_) { (void)hipFree(params_amostragem_dev_); params_amostragem_dev_ = nullptr; }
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
            proximo_logits_inteiros_ |= params[i].logits_inteiros != 0u;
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
     * Captura num hipGraphExec_t a cadeia de camadas + cabeça + verificação MTP: inteira com 2 a 4 vagas e, com uma vaga,
     * do PLE em diante (PARTE_VERIFY), porque a abertura vai em lançamentos diretos.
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
            enfileirar_cadeia(cap, PARTE_VERIFY, false);
            em_captura = false;
            exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_), "end capture");
            exigir_hip_verify_m16(hipGraphInstantiate(&grafo_exec_, grafo_, nullptr, nullptr, 0), "instantiate graph");
            if constexpr (V == 1) {
                exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal),
                                      "iniciar captura pub");
                em_captura = true;
                enfileirar_cadeia(cap, PARTE_VERIFY, true);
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

    /**
     * @copydoc ExecutorServe::ler_logits_verify
     * @llmdoc A linha 0 do banco que cabeca_faixa_lote_m16 grava no grafo de logits inteiros.
     */
    void ler_logits_verify(float* destino, uint64_t elementos) override {
        if (!grafo_stoch_exec_ || !destino || elementos != uint64_t(dimensoes_modelo::VOCABULARIO))
            throw std::runtime_error("verify M16: logits read outside the contract");
        exigir_hip_verify_m16(hipMemcpy(destino, logits_inteiros_(), size_t(elementos) * sizeof(float), hipMemcpyDeviceToHost),
                              "read logits D2H");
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
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote,
                               reinterpret_cast<int32_t*>(tri_melhor_dev_), tri_melhor_dev_ ? PALAVRAS_TRI_MELHOR : 0, tri_ticket_dev_);
            exigir_hip_verify_m16(hipGetLastError(), "aplicar_entradas_verify_m16_hip");
        }
        hipGraphExec_t alvo_g = stoch ? grafo_stoch_exec_ : grafo_exec_;
        hipGraphExec_t alvo_pub = stoch ? grafo_stoch_exec_pub_ : grafo_exec_pub_;
        const bool pub = (V == 1) && publicar_proximo_ && (alvo_pub != nullptr);
        publicar_proximo_ = false;
        const bool abertura_na_fila = std::exchange(abertura_na_fila_, false);
        try {
            if constexpr (V == 1) {
                if (!abertura_na_fila) enfileirar_cadeia(nullptr, ParteCadeia::ABERTURA);
            }
            exigir_hip_verify_m16(hipGraphLaunch(pub ? alvo_pub : alvo_g, nullptr),
                                  "hipGraphLaunch with inputs");
        } catch (...) {
            tri_sujo_ = true;
            throw;
        }
    }

    /**
     * @copydoc ExecutorServe::antecipar_abertura_verify
     * @llmdoc A âncora vai no pacote de entradas e as propostas são copiadas na GPU, atrás dos drafts que as gravam. O
     *   lançamento seguinte do verify regrava os mesmos tokens e lança só o resto. A abertura não tem envio próprio: no
     *   Windows a GPU para de 250 a 300 µs entre um envio e o seguinte, então ela sai junto do verify adiantado
     *   (adiantar_verify) ou do que vier depois dela na fila.
     */
    bool antecipar_abertura_verify(int32_t ancora, const std::array<uint64_t, 3>& propostas) override {
        if constexpr (V != 1) {
            (void)ancora;
            (void)propostas;
            return false;
        } else {
            if (abertura_na_fila_) throw std::runtime_error("verify M16: opening already queued");
            if (!grafo_exec_) capturar();
            if (tri_sujo_) garantir_triagem_limpa_();
            const uint64_t tokens = reinterpret_cast<uint64_t>(banco_.vagas[0].token_entrada);
            megakernel::lote::EntradasLoteGPU pacote{};
            pacote.escritas[0].destino = tokens;
            pacote.escritas[0].palavras = 1u;
            pacote.escritas[0].dados[0] = uint32_t(ancora);
            for (size_t j = 0; j < propostas.size(); ++j) {
                if (!propostas[j]) throw std::runtime_error("verify M16: null draft proposal address");
                pacote.copias[j] = {tokens + (j + 1u) * sizeof(int32_t), propostas[j], 1u, 0u, 0u};
            }
            hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote, nullptr, 0, nullptr);
            exigir_hip_verify_m16(hipGetLastError(), "early opening inputs");
            try {
                enfileirar_cadeia(nullptr, ParteCadeia::ABERTURA);
            } catch (...) {
                tri_sujo_ = true;
                throw;
            }
            abertura_na_fila_ = true;
            return true;
        }
    }

    /**
     * @copydoc ExecutorServe::adiantar_verify
     * @llmdoc O espelho I64 dos tokens é montado na GPU a partir das propostas, como a abertura faz com os tokens I32. O
     *   chamador envia a fila: um envio só leva a abertura, a gravação adiada do Engram, o grafo, a leitura do resumo e a marca
     *   do fim. Os parâmetros do sorteio vão no pacote de entradas: a cópia assíncrona de memória comum pode esperar a fila,
     *   que está parada até a entrega do Engram.
     */
    bool adiantar_verify(int32_t ancora, const std::array<uint64_t, 3>& propostas, uint64_t espelho_i64,
                         const megakernel::amostragem::ParamAmostragemDev& amostragem, void* resumo_36b) override {
        if constexpr (V != 1) {
            (void)ancora; (void)propostas; (void)espelho_i64; (void)amostragem; (void)resumo_36b;
            return false;
        } else {
            if (!abertura_na_fila_ || !grafo_exec_pub_ || !resumo_dev_ || !resumo_36b || !espelho_i64) return false;
            definir_amostragem_proximo(&amostragem, 1u);
            const bool stoch = std::exchange(proximo_logits_inteiros_, false);
            if (stoch && !grafo_stoch_exec_pub_) capturar_estocastico_();
            megakernel::lote::EntradasLoteGPU pacote{};
            pacote.escritas[0] = {espelho_i64, 2u, 0u, {uint32_t(ancora), 0u}};
            for (size_t j = 0; j < propostas.size(); ++j) {
                const uint64_t destino = espelho_i64 + (j + 1u) * sizeof(int64_t);
                pacote.copias[j] = {destino, propostas[j], 1u, 0u, 0u};
                pacote.escritas[j + 1u] = {destino + sizeof(int32_t), 1u, 0u, {0u}};
            }
            auto& sorteio = pacote.escritas[propostas.size() + 1u];
            static_assert(sizeof(sorteio.dados) == sizeof(params_na_gpu_[0]), "the sampling parameters fill one immediate write");
            params_na_gpu_ = std::exchange(params_amostragem_prox_, {});
            sorteio.destino = reinterpret_cast<uint64_t>(params_amostragem_dev_);
            sorteio.palavras = uint32_t(sizeof(sorteio.dados) / sizeof(uint32_t));
            std::memcpy(sorteio.dados, params_na_gpu_.data(), sizeof(sorteio.dados));
            executor_b1_().abrir_engram_adiado(uint32_t(megakernel::lote_real_m16::TOKENS_POR_VAGA));
            try {
                hipLaunchKernelGGL(aplicar_entradas_verify_m16_hip, dim3(1), dim3(256), 0, nullptr, pacote,
                                   reinterpret_cast<int32_t*>(tri_melhor_dev_),
                                   tri_melhor_dev_ ? PALAVRAS_TRI_MELHOR : 0, tri_ticket_dev_);
                exigir_hip_verify_m16(hipGetLastError(), "early verify inputs");
                abertura_na_fila_ = false;
                exigir_hip_verify_m16(hipGraphLaunch(stoch ? grafo_stoch_exec_pub_ : grafo_exec_pub_, nullptr),
                                      "early verify launch");
                (void)enfileirar_leitura_resumo_verify(resumo_36b);
            } catch (...) {
                tri_sujo_ = true;
                executor_b1_().desistir_engram_adiado();
                throw;
            }
            return true;
        }
    }

    /** @copydoc ExecutorServe::entregar_engram_adiado */
    void entregar_engram_adiado(const std::vector<int64_t>& tokens, const std::array<int64_t, 2>& contexto) override {
        executor_b1_().entregar_engram_adiado(tokens, contexto);
    }

    /** @copydoc ExecutorServe::desistir_engram_adiado @llmdoc Só o programa de uma vaga adianta o verify. */
    void desistir_engram_adiado() noexcept override {
        if constexpr (V == 1) executor_b1_().desistir_engram_adiado();
    }

    /** @copydoc ExecutorServe::engram_adiado_vencido @llmdoc Só o programa de uma vaga adianta o verify. */
    bool engram_adiado_vencido() const noexcept override {
        if constexpr (V == 1) return executor_b1_().engram_adiado_vencido();
        return false;
    }

    /** @copydoc ExecutorServe::regravar_engram_adiado */
    void regravar_engram_adiado() override { executor_b1_().regravar_engram_adiado(); }

    /** @copydoc ExecutorServe::descartar_abertura_verify */
    int32_t descartar_abertura_verify() noexcept override {
        abertura_na_fila_ = false;
        return int32_t(lote_real_m16::CAMADA_PLE);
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
     * Banco dos logits `[4 * V, VOCABULARIO]` FP32 do grafo de logits inteiros, seguido da lista de candidatos do sorteio.
     *
     * @return float* rabo da arena quando ele cabe nela, ou o banco dedicado de capturar_estocastico_
     * @throws Não lança.
     * @llmdoc Fonte única do endereço: a captura do grafo grava os logits aqui e ler_logits_verify lê a linha 0. A conta é a
     *   de capturar_estocastico_, que aloca o banco dedicado antes da captura quando o rabo da arena não basta.
     */
    float* logits_inteiros_() const noexcept {
        const uint64_t off = (arena_.bytes_usados + 255u) & ~uint64_t(255u);
        const uint64_t need = uint64_t(megakernel::lote_real_m16::TOKENS_POR_VAGA * V) *
                              uint64_t(dimensoes_modelo::VOCABULARIO) * (sizeof(float) + sizeof(uint32_t));
        return off + need <= arena_bytes_ ? reinterpret_cast<float*>(arena_base_ + off) : logits_stoch_own_dev_;
    }

    /**
     * Captura sob demanda o grafo HIP de `top_p`, `top_k` e log-probabilidades (logits do vocabulário inteiro + `lancar_sorteio` +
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
            enfileirar_cadeia(cap, PARTE_VERIFY, false, true);
            em_captura = false;
            exigir_hip_verify_m16(hipStreamEndCapture(cap, &grafo_stoch_), "end stoch capture");
            exigir_hip_verify_m16(hipGraphInstantiate(&grafo_stoch_exec_, grafo_stoch_, nullptr, nullptr, 0),
                                  "instantiate stoch graph");
            if constexpr (V == 1) {
                exigir_hip_verify_m16(hipStreamBeginCapture(cap, hipStreamCaptureModeThreadLocal),
                                      "begin stoch pub capture");
                em_captura = true;
                enfileirar_cadeia(cap, PARTE_VERIFY, true, true);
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

    /** Parte da cadeia do verify que vai num grafo ou direto no fluxo. */
    enum class ParteCadeia {
        INTEIRA,   ///< do embedding à verificação MTP
        ABERTURA,  ///< embedding e camadas antes do PLE: não leem o Engram
        RESTO      ///< do PLE à verificação MTP, a partir do resíduo que a abertura deixou
    };
    /**
     * Parte da cadeia nos grafos do verify.
     * @llmdoc Com uma vaga, a abertura vai em lançamentos diretos, para poder entrar na fila antes do Engram: um grafo a
     *   mais custa um marcador de fim no fluxo, mais caro que os poucos lançamentos dela.
     */
    static constexpr ParteCadeia PARTE_VERIFY = V == 1 ? ParteCadeia::RESTO : ParteCadeia::INTEIRA;

    /**
     * Enfileira os kernels de uma parte da cadeia (camadas, PLE, HC final, cabeça e verificação MTP).
     *
     * @param fluxo stream HIP em modo captura, ou o nulo na abertura
     * @param parte parte da cadeia a enfileirar
     * @param incluir_publicacao quando true em V == 1, funde publicar_ple_lote_m16<1> no fim da cadeia (δ = 0)
     * @param estocastico quando true, calcula todos os logits e escolhe sobre eles (`top_p`, `top_k` e log-probabilidades) no lugar da triagem
     * @return void
     * @throws std::runtime_error qualquer erro retornado por hipGetLastError
     * @llmdoc A abertura termina no resíduo da última camada antes do PLE, o único valor que passa para o resto. Com uma
     *   vaga ele fica em residuo_abertura_dev_, fora da arena, que outra vaga pode usar entre as duas partes. Cada camada
     *   sem PLE troca os dois resíduos duas vezes, então o resto começa com o mesmo resíduo em que a abertura começou.
     */
    void enfileirar_cadeia(hipStream_t fluxo, ParteCadeia parte, bool incluir_publicacao = false, bool estocastico = false) {
        using namespace megakernel::lote_real_m16;
        constexpr int M = TOKENS_POR_VAGA * V;
        auto blocos_wmma = [](int N, int ondas_blk, int ntil) -> uint32_t {
            const int por_bloco = 16 * ondas_blk * ntil;
            return uint32_t((N + por_bloco - 1) / por_bloco);
        };
        constexpr bool wmma = DENSAS_WMMA;
        auto checar = [](const char* etapa) { exigir_hip_verify_m16(hipGetLastError(), etapa); };

        float* res_atual = V == 1 ? residuo_abertura_dev_ : arena_.residuo_a;
        float* res_prox = arena_.residuo_b;
        const int camada_ini = parte == ParteCadeia::RESTO ? CAMADA_PLE : 0;
        const int camada_fim = parte == ParteCadeia::ABERTURA ? CAMADA_PLE : int(dimensoes_modelo::CAMADAS);

        // 1) Embedding das V vagas -> res_atual
        if (parte != ParteCadeia::RESTO) {
            hipLaunchKernelGGL((embedding_lote_m16<V>), dim3(uint32_t(M)), dim3(128), 0, fluxo,
                               banco_, pesos_.embed_peso, pesos_.embed_escala, res_atual);
            checar("embedding_lote_m16");
        }

        // 2) Norma HC inicial da camada 0 (sem combine)
        if (parte != ParteCadeia::RESTO) {
            f3_qsahc::ParamHCNorma p{};
            p.x = res_atual;
            p.w_norma = pesos_.camadas[0].hc_attn.norma;
            p.normado = arena_.hc_norm;
            hipLaunchKernelGGL((hc_normar_lote_m16<false>), dim3(4u, uint32_t(M)), dim3(256), 0, fluxo, p);
            checar("hc_normar_L00");
        }

        // 3) 48 camadas (camada 1 inclui PLE/Engram antes da atenção)
        for (int c = camada_ini; c < camada_fim; ++c) {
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
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, 2, 8>),
                                           dim3(uint32_t((int(dimensoes_modelo::HC_LARGURA) + 15) / 16)), dim3(256), 0, fluxo,
                                           pesos_.ple.key_peso, pesos_.ple.key_escala, arena_.ple_emb,
                                           int(dimensoes_modelo::HC_LARGURA), arena_.ple_key);
                        checar("ple_key_proj_sem_lds");

                        // value junto de key: as duas leem ple_emb, e cada uma grava a sua saída.
                        exigir_hip_verify_m16(
                            lancar_kernel_m16(OrdemM16::JUNTO,
                                              densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, 2, 8>,
                                              dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(256), fluxo,
                                              pesos_.ple.value_peso, pesos_.ple.value_escala, arena_.ple_emb,
                                              int(dimensoes_modelo::OCULTO), arena_.ple_val),
                            "ple_value_proj_sem_lds");
                    } else {
                        constexpr int ONDAS_KEY = ondas_densa_lote(dimensoes_modelo::HC_LARGURA);
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, ONDAS_KEY>),
                                           dim3(GRUPOS_DENSA_LOTE), dim3(32 * ONDAS_KEY), 0, fluxo,
                                           pesos_.ple.key_peso, pesos_.ple.key_escala, arena_.ple_emb,
                                           int(dimensoes_modelo::HC_LARGURA), arena_.ple_key);
                        checar("ple_key_proj");

                        constexpr int ONDAS_VALUE = ondas_densa_lote(dimensoes_modelo::OCULTO);
                        exigir_hip_verify_m16(
                            lancar_kernel_m16(OrdemM16::JUNTO,
                                              densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, ONDAS_VALUE>,
                                              dim3(GRUPOS_DENSA_LOTE), dim3(32 * ONDAS_VALUE), fluxo,
                                              pesos_.ple.value_peso, pesos_.ple.value_escala, arena_.ple_emb,
                                              int(dimensoes_modelo::OCULTO), arena_.ple_val),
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
                } else {
                    hipLaunchKernelGGL((densa_hc_baixo_valu_lote_m16<V>), dim3(uint32_t(f3_qsahc::LINHAS_HC_BAIXO / LINHAS_GRUPO_HC_BAIXO)),
                                       dim3(LINHAS_GRUPO_HC_BAIXO * V * 32), 0, fluxo,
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
                                           dim3(blocos_hc_cima_valu_m16<V>()), dim3(256), 0, fluxo,
                                           cam.hc_attn.up_peso, cam.hc_attn.up_escala, arena_.hc_silu, arena_.hc_norm,
                                           arena_.hc_mix, tap_res, tap_dst, TOKENS_POR_VAGA);
                        checar("hc_attn_up_tap");
                    } else {
                        hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V>), dim3(blocos_hc_cima_valu_m16<V>()),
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
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, 2, 8>),
                                           dim3(uint32_t((GDN_LINHAS_ENTRADA + 15) / 16)), dim3(256), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, GDN_LINHAS_ENTRADA,
                                           arena_.gdn_qkvzba);
                        checar("gdn_in_proj_sem_lds");
                    } else {
                        constexpr int ONDAS = ondas_densa_lote(GDN_LINHAS_ENTRADA);
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, ONDAS>),
                                           dim3(GRUPOS_DENSA_LOTE), dim3(32 * ONDAS), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, GDN_LINHAS_ENTRADA,
                                           arena_.gdn_qkvzba);
                        checar("gdn_in_proj");
                    }
                }

                {
                    hipLaunchKernelGGL((gdn_recorrencia_lote_m16<V>),
                                       dim3(uint32_t(dimensoes_modelo::GDN_CABECAS_V), uint32_t(V)), dim3(512), 0, fluxo,
                                       banco_, ig, arena_.gdn_qkvzba, cam.gdn_conv_w, cam.gdn_a_log, cam.gdn_dt_bias,
                                       cam.gdn_norma, arena_.gdn_norm_saida);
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
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::GDN_DIM_V, 2, 8>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(256), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.gdn_norm_saida, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida);
                        checar("gdn_out_proj_sem_lds");
                    } else {
                        constexpr int ONDAS = ondas_densa_lote(dimensoes_modelo::OCULTO);
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::GDN_DIM_V, ONDAS>),
                                           dim3(GRUPOS_DENSA_LOTE), dim3(32 * ONDAS), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.gdn_norm_saida, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida);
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
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, dimensoes_modelo::OCULTO, 2, 8>),
                                           dim3(uint32_t((int(f3_qsahc::LINHAS_ENTRADA) + 15) / 16)), dim3(256), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, f3_qsahc::LINHAS_ENTRADA,
                                           arena_.qsa_entrada);
                        checar("qsa_entrada_sem_lds");
                    } else {
                        constexpr int ONDAS = ondas_densa_lote(f3_qsahc::LINHAS_ENTRADA);
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, dimensoes_modelo::OCULTO, ONDAS>),
                                           dim3(GRUPOS_DENSA_LOTE), dim3(32 * ONDAS), 0, fluxo,
                                           cam.ent_peso, cam.ent_escala, arena_.hc_mix, f3_qsahc::LINHAS_ENTRADA,
                                           arena_.qsa_entrada);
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

                    const dim3 grade_partes{uint32_t(M), uint32_t(f3_qsahc::CAB_KV), uint32_t(QSA_BLOCOS_M16)};
                    if (banco_.vagas[0].qsa_k_escala[iq] != nullptr) {
                        hipLaunchKernelGGL((qsa_atender_lote_m16<V, true>), grade_partes, dim3(32 * QSA_ONDAS_M16), 0, fluxo,
                                           banco_, iq, arena_.qsa_q, arena_.qsa_ids, arena_.qsa_contagem,
                                           arena_.qsa_parc_o, arena_.qsa_parc_ml);
                    } else {
                        hipLaunchKernelGGL((qsa_atender_lote_m16<V, false>), grade_partes, dim3(32 * QSA_ONDAS_M16), 0, fluxo,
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
                        hipLaunchKernelGGL((densa_w8a16_valu_sem_lds_lote_m16<V, f3_qsahc::DIM_ATENCAO, 2, 8>),
                                           dim3(uint32_t((int(dimensoes_modelo::OCULTO) + 15) / 16)), dim3(256), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.qsa_y, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida);
                        checar("qsa_o_proj_sem_lds");
                    } else {
                        constexpr int ONDAS = ondas_densa_lote(dimensoes_modelo::OCULTO);
                        hipLaunchKernelGGL((densa_w8a16_valu_lote_m16<V, f3_qsahc::DIM_ATENCAO, ONDAS>),
                                           dim3(GRUPOS_DENSA_LOTE), dim3(32 * ONDAS), 0, fluxo,
                                           cam.sai_peso, cam.sai_escala, arena_.qsa_y, int(dimensoes_modelo::OCULTO),
                                           arena_.bloco_saida);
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
                } else {
                    hipLaunchKernelGGL((densa_hc_baixo_valu_lote_m16<V>), dim3(uint32_t(f3_qsahc::LINHAS_HC_BAIXO / LINHAS_GRUPO_HC_BAIXO)),
                                       dim3(LINHAS_GRUPO_HC_BAIXO * V * 32), 0, fluxo,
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
                    hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V>), dim3(blocos_hc_cima_valu_m16<V>()),
                                       dim3(256), 0, fluxo,
                                       cam.hc_mlp.up_peso, cam.hc_mlp.up_escala, arena_.hc_silu, arena_.hc_norm,
                                       arena_.hc_mix);
                    checar("hc_mlp_up");
                }
            }

            // Bloco MoE W4A16 híbrido: roteador+topk fundidos em (N_EXPERTS/8 + 1) × 256 via ticket,
            // experts (gate+up e down, num lançamento ou em dois conforme o modelo) e redução pós-MoE.
            {
                hipLaunchKernelGGL((moe_roteador_topk_fundido_lote_m16<V>),
                                   dim3(uint32_t(f3moe::N_EXPERTS / 8 + 1)), dim3(256), 0, fluxo,
                                   arena_.hc_mix, cam.moe_router, cam.moe_shared_gate, arena_.moe_logits,
                                   moe_ticket_dev_, arena_.moe_tabela, arena_.moe_custos,
                                   arena_.moe_x_fp16);
                checar("moe_roteador_topk_fundido");
            }

            lancar_experts_moe_m16<V>(fluxo, cam.moe_banco, arena_, checar);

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

        if (parte == ParteCadeia::ABERTURA) return;

        // 4) Mixer HC final (down N=320 sem inject + up+mistura)
        {
            if constexpr (wmma) {
                hipLaunchKernelGGL((densa_hc_baixo_wmma_s8_lote_m16<V>),
                                   dim3(uint32_t((f3_qsahc::LOWRANK + 15) / 16)), dim3(256), 0, fluxo,
                                   pesos_.hc_final.down_peso, pesos_.hc_final.down_escala, arena_.hc_norm,
                                   f3_qsahc::LOWRANK, nullptr, arena_.hc_silu);
                checar("hc_final_down_wmma");
            } else {
                hipLaunchKernelGGL((densa_hc_baixo_valu_lote_m16<V>), dim3(uint32_t(f3_qsahc::LOWRANK / LINHAS_GRUPO_HC_BAIXO)),
                                   dim3(LINHAS_GRUPO_HC_BAIXO * V * 32), 0, fluxo,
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
                hipLaunchKernelGGL((densa_hc_cima_valu_lote_m16<V>), dim3(blocos_hc_cima_valu_m16<V>()),
                                   dim3(256), 0, fluxo,
                                   pesos_.hc_final.up_peso, pesos_.hc_final.up_escala, arena_.hc_silu, arena_.hc_norm,
                                   arena_.hc_mix);
                checar("hc_final_up");
            }
        }

        // 5) Cabeça lm_head + argmax/amostragem + verificação MTP
        {
            if (estocastico) {
                const uint64_t n_logits = uint64_t(M) * uint64_t(dimensoes_modelo::VOCABULARIO);
                float* logits_dev = logits_inteiros_();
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
                const auto& plano = *pesos_.lm_head_plano;
                if constexpr (V == 1) {
                    hipLaunchKernelGGL((cabeca_triagem_valu_m16<M, 1>), dim3(GRUPOS_TRIAGEM_VALU<M, 1>), dim3(256), 0, fluxo,
                                       plano.sinais, plano.par_sinais, plano.colunas, arena_.hc_mix, int(dimensoes_modelo::VOCABULARIO),
                                       CABECA_Z_ALVO, linhas_sorteio_(), tri_cotas_dev_, tri_melhor_dev_ + M, arena_.cabeca_x_f16);
                    checar("cabeca_triagem_valu");
                    hipLaunchKernelGGL((cabeca_triagem_vivas_m16<M, LinhasInt8M16>), dim3(CABECA_GRUPOS), dim3(256), 0, fluxo,
                                       LinhasInt8M16{reinterpret_cast<const int8_t*>(pesos_.lm_head_peso), pesos_.lm_head_escala},
                                       plano.plano, plano.par, plano.colunas, arena_.hc_mix, int(dimensoes_modelo::VOCABULARIO),
                                       CABECA_Z_ALVO, linhas_sorteio_(), tri_cotas_dev_, tri_melhor_dev_ + M, tri_melhor_dev_,
                                       tri_ticket_dev_);
                    checar("cabeca_triagem_vivas");
                } else {
                    hipLaunchKernelGGL((cabeca_triagem_wmma_lote_m16<V>), dim3(CABECA_GRUPOS_WMMA), dim3(256), 0, fluxo, plano.plano,
                                       plano.par, plano.colunas, arena_.hc_mix, CABECA_Z_ALVO, linhas_sorteio_(), tri_cotas_dev_,
                                       tri_melhor_dev_, V == 2 ? arena_.cabeca_x_f16 : nullptr);
                    checar("cabeca_triagem_wmma");
                }
                if constexpr (V <= 2) {
                    hipLaunchKernelGGL((cabeca_refino_valu_lote_m16<V>), dim3(CABECA_GRUPOS), dim3(256), 0, fluxo,
                                       pesos_.lm_head_peso, pesos_.lm_head_escala, arena_.cabeca_x_f16, linhas_sorteio_(),
                                       tri_cotas_dev_, tri_melhor_dev_, tri_parcial_dev_, tri_ticket_dev_, tri_saida_dev_);
                    checar("cabeca_refino_valu");
                } else {
                    hipLaunchKernelGGL((cabeca_refino_wmma_lote_m16<V>), dim3(CABECA_GRUPOS), dim3(256), 0, fluxo,
                                       pesos_.lm_head_peso, pesos_.lm_head_escala, arena_.hc_mix, linhas_sorteio_(),
                                       tri_cotas_dev_, tri_melhor_dev_, tri_parcial_dev_, tri_ticket_dev_, tri_saida_dev_);
                    checar("cabeca_refino_wmma");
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
                    bp.anulado = executor_b1_().engram_anulado_gpu();
                    constexpr uint32_t BLOCOS_PUB = uint32_t((dimensoes_modelo::HC_LARGURA + 255) / 256);
                    hipLaunchKernelGGL((publicar_ple_lote_m16<1>), dim3(BLOCOS_PUB, 1u), dim3(256), 0, fluxo, bp);
                    checar("publicar_ple_fundido_verify");
                }
            }
        }
    }

    /** Restaura tri_melhor_dev_/tri_ticket_dev_ e moe_ticket_dev_ após execução interrompida. */
    void garantir_triagem_limpa_() {
        if (!tri_sujo_) return;
        if (tri_melhor_dev_) {
            constexpr int M = megakernel::lote_real_m16::TOKENS_POR_VAGA * V;
            std::array<int32_t, 4 * M> vazio;
            vazio.fill(INT32_MIN);
            exigir_hip_verify_m16(hipMemcpy(tri_melhor_dev_, vazio.data(), sizeof(vazio), hipMemcpyHostToDevice),
                                  "triage reset best rows");
            if (tri_ticket_dev_)
                exigir_hip_verify_m16(hipMemset(tri_ticket_dev_, 0, sizeof(unsigned int)), "triage reset ticket");
        }
        if (moe_ticket_dev_)
            exigir_hip_verify_m16(hipMemset(moe_ticket_dev_, 0, sizeof(unsigned int)), "moe reset ticket");
        tri_sujo_ = false;
    }

    /** Libera os buffers scratch da triagem (idempotente; usada no destrutor e no rollback do construtor). */
    void liberar_triagem_() noexcept {
        if (tri_saida_dev_) { (void)hipFree(tri_saida_dev_); tri_saida_dev_ = nullptr; }
        if (tri_ticket_dev_) { (void)hipFree(tri_ticket_dev_); tri_ticket_dev_ = nullptr; }
        if (tri_parcial_dev_) { (void)hipFree(tri_parcial_dev_); tri_parcial_dev_ = nullptr; }
        if (tri_melhor_dev_) { (void)hipFree(tri_melhor_dev_); tri_melhor_dev_ = nullptr; }
        if (tri_cotas_dev_) { (void)hipFree(tri_cotas_dev_); tri_cotas_dev_ = nullptr; }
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
    float* residuo_abertura_dev_ = nullptr;         ///< com uma vaga: F32 [4][HC_LARGURA] na alocação de resumo_dev_, resíduo entre a abertura e o resto
    bool abertura_na_fila_ = false;                 ///< a abertura do próximo verify já foi lançada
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
    bool proximo_logits_inteiros_ = false;  ///< próximo passo com `top_p`, `top_k` ou log-probabilidades: usa o grafo que calcula todos os logits
    int32_t* resumo_dev_ = nullptr;
    unsigned int* moe_ticket_dev_ = nullptr;
    bool publicar_proximo_ = false;
    uint16_t* taps_dflash2_dev_ = nullptr;
    float* tri_cotas_dev_ = nullptr;       ///< [CABECA_UNIDADES][4 * V] maior cota de cada par de linhas
    /** Palavras de 4 B de tri_melhor_dev_, que todo lançamento do verify restaura. */
    static constexpr int PALAVRAS_TRI_MELHOR = 2 * 2 * megakernel::lote_real_m16::TOKENS_POR_VAGA * V;
    long long* tri_melhor_dev_ = nullptr;  ///< [2][4 * V] linha de maior estimativa, a final e a do sinal; vazia = `INT32_MIN` nas duas metades
    f3s::ResultadoCabeca* tri_parcial_dev_ = nullptr;
    unsigned int* tri_ticket_dev_ = nullptr;
    f3s::ResultadoCabeca* tri_saida_dev_ = nullptr;
    bool tri_sujo_ = false;
};

}  // namespace megakernel::host_win
