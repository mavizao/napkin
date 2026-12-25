/**
 * Kernels dedicados HIP para o draft MTP em lote real (M = V nos passos d1..d3 e M = R no re-draft de uma vaga,
 * V ∈ {1..4}), com leitura única de pesos entre as V vagas.
 *
 * Responsabilidades:
 * - definir BancoVagasDraftM16<V> e ArenaDraftM16 fatiada integralmente dentro da ArenaM8B já residente (0 B VRAM extra);
 * - executar o prólogo MTP (embedding INT8, normas Gemma pre_fc_norm_embedding/hidden, fc_embedding e fc_hidden com
 *   leitura única de peso, soma do prólogo) para d1..d3 e re-draft R ∈ {1, 2, 3}: até 4 linhas por v_dot2_f32_f16
 *   (draft_fc_lds_lote_m16, a conta do CORPO 68) e, de 5 a 16 linhas, por WMMA com Split-K
 *   (draft_densa_w8a16_wmma_splitk4_m16), que soma em outra ordem;
 * - executar projeções densas W8A16 (HC_attn/mlp/final, QSA entrada/o_proj) com leitura única de peso para M ∈ 1..12;
 * - executar a cadeia QSA da camada única do MTP com deslocamento_rope = 1 (preparar, pontuar+selecionar, atender e
 *   combinar para V vagas);
 * - executar o MoE W8A16 do MTP (roteador VALU FP32 1×, topk+TabelaSlots unificada, gate+up e down W8A16 via primitivas
 *   f3moe com leitura única de shared_expert e experts compartilhados, e fusão L2 pos-MoE com HC_final normar);
 * - executar a cabeça podada (base comum 1× para as V vagas + cauda privada por vaga + argmax final, sem escrita morta
 *   de logits_podada) em δ = 0 exato.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Os kernels com vários KiB de código o leem no início (CodigoAquecido): a verificação e as densas do rascunho tiram o
 *   código da L2 entre um lançamento e outro. As cargas cobrem o maior código entre uma e quatro vagas e os dois modelos.
 *   Não é δ = 0 entre composições de lote: o `fc_hidden` troca de kernel conforme o número de linhas do
 *   lançamento (LDS com `dot2` até 4 linhas, WMMA Split-K4 de 5 a 16 linhas), e o HC varia por executor: no
 *   `ExecutorDraftLoteHIP` roda em VALU sem LDS nos passos `d1..d3` e no re-draft fundido, ambos com até 4 linhas
 *   (`HC_up` VALU sem LDS em Flash-Next `LOWRANK = 320` e WMMA em Qwen4 `LOWRANK = 256`); no `ExecutorRedraftAvulsoHIP`
 *   (`V = 1`) usa VALU sem LDS em `R == 1` (`HC_up` WMMA no Qwen4) e WMMA em `R >= 2`; e no `ExecutorAdaptativoB1HIP`
 *   usa WMMA em todos os passos e em todo `R` de `lancar_redraft`. Isso muda só as propostas do draft e a taxa de
 *   aceite: a saída continua sendo o argmax do alvo, conferido no verify.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "aquecer_codigo.h"
#include "memoria_m16.h"
#include "densas_hc_m16.h"
#include "recorrencias_m16.h"
#include "moe_m16.h"
#include "../argmax_chave.h"
#include "../draft_mtp/draft_a16_device.h"
#include "../f3_gdn/gdn_w8a16.h"
#include "../f3_moe/moe_w8a16_device.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../f3_saida/w8a16_device.h"

namespace megakernel::lote_real_m16 {

/** Quantidade de passos especulativos do draft unido (d1, d2, d3). */
inline constexpr int DRAFT_PASSOS_MTP = 3;
/** Largura de faixa estreita da cabeça podada. */
inline constexpr int DRAFT_PODADA_ESTREITA = 384;
/** Grupos de 256 threads do refino da base da cabeça podada, cada um com uma parte do argmax. */
inline constexpr int DRAFT_REFINO_GRUPOS = 40;
/** Quantidade de CTAs por vaga usados pela cauda privada VALU sem LDS (40 em B=1 = 40 CUs; 160 em B=4 = 4×40). */
inline constexpr int DRAFT_CAUDA_PARTES_VALU = 40;
/** Máximo de partes do argmax da cabeça podada: as do refino da base e as da cauda. */
inline constexpr int DRAFT_PODADA_PARTES_MAX = DRAFT_REFINO_GRUPOS + DRAFT_CAUDA_PARTES_VALU;
using dimensoes_modelo::DRAFT_PODADA_BASE;
using dimensoes_modelo::DRAFT_PODADA_CAUDA;
/** Partes de DRAFT_PODADA_ESTREITA linhas da cauda no draft adaptativo. */
inline constexpr int DRAFT_CAUDA_PARTES = DRAFT_PODADA_CAUDA / DRAFT_PODADA_ESTREITA;
static_assert(DRAFT_CAUDA_PARTES * DRAFT_PODADA_ESTREITA == DRAFT_PODADA_CAUDA &&
                  DRAFT_PODADA_BASE % 256 == 0 &&
                  DRAFT_CAUDA_PARTES <= DRAFT_CAUDA_PARTES_VALU,
              "pruned head partition does not close");
/** Partes da atenção QSA do draft (idêntico a draft-passo-m1x3-podada.tsv: 65 × 2 × 16 = 2080 >= 2051). */
inline constexpr int QSA_PARTES_DRAFT = 65;
/** Tiles de 16 tokens por parte na atenção QSA do draft. */
inline constexpr int QSA_TILES_POR_PARTE_DRAFT = 2;
static_assert(QSA_PARTES_DRAFT == QSA_PARTES_VERIFY && QSA_TILES_POR_PARTE_DRAFT == QSA_TILES_POR_PARTE_VERIFY,
              "qsa_combinar_lote_m16 combines draft parts with the verify constants; they must match");

/**
 * Ponteiros de entrada, estado persistente e saída de uma vaga no draft unido (com ou sem re-draft R ∈ {0..3}).
 *
 * @llmdoc Todos os endereços apontam diretamente aos bancos já alocados da vaga na sessão HIP; nenhum buffer novo é
 *   alocado. Os campos `redraft_*` são nulos quando R == 0 (forma `draft-passo-m1x3-podada`).
 */
struct PonteirosVagaDraftM16 {
    const int32_t* argmax_ent;          ///< global.argmax I32 [1] (token âncora de entrada da d1)
    const float* hyper_ent;             ///< global.hyper_connection_mixer.hyper_input F32 [10240] (resíduo da d1)
    const int32_t* qsa_tabela;          ///< global.qsa.tabela I32 [paginas]
    const int32_t* qsa_comp[DRAFT_PASSOS_MTP];  ///< global.draft.d{1,2,3}.qsa.comprimentos I32 [1]
    int32_t* draft_saida[DRAFT_PASSOS_MTP];     ///< global.draft.d{1,2,3} I32 [1]
    uint16_t* qsa_k_cache;              ///< mtp.self_attn.w8a16.k_cache (BF16 ou FP8 E4M3FN)
    uint16_t* qsa_v_cache;              ///< mtp.self_attn.w8a16.v_cache (BF16 ou FP8 E4M3FN)
    float* qsa_k_escala = nullptr;      ///< escalas FP32 de k_cache em kv_cache=fp8 (nulo em BF16)
    float* qsa_v_escala = nullptr;      ///< escalas FP32 de v_cache em kv_cache=fp8 (nulo em BF16)
    uint16_t* qsa_raw_cache;            ///< mtp.self_attn.w8a16.raw_key_cache BF16
    uint16_t* qsa_comp_cache;           ///< mtp.self_attn.w8a16.compressed_key_cache BF16
    const uint8_t* cabeca_cauda_peso;   ///< cauda privada da cabeça podada U8 [cauda * 2560]
    const float* cabeca_cauda_escala;   ///< cauda privada da cabeça podada F32 [cauda]
    const int32_t* cabeca_cauda_mapa;   ///< cauda privada da cabeça podada I32 [cauda]
    const int32_t* redraft_argmax;      ///< global.redraft.argmax I32 [R] (nulo se R == 0)
    const float* redraft_hyper;         ///< global.redraft.hyper_input F32 [R * 10240] (nulo se R == 0)
    const int32_t* redraft_qsa_comp;    ///< global.redraft.qsa.comprimentos I32 [R] (nulo se R == 0)
};

/**
 * Conjunto fixo de V vagas e parâmetros da cabeça podada do passo draft em lote.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @llmdoc Passado por valor aos kernels capturados no hipGraph_t; os ponteiros das vagas são imutáveis após a subida.
 */
template <int V>
struct BancoVagasDraftM16 {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "V must be in 1..4");
    PonteirosVagaDraftM16 vagas[V];
    int32_t grupos_max_qsa;             ///< contexto / 4 (ex.: 16384 para 65536, 65536 para 262144)
    int32_t partes_podadas;             ///< partes do argmax: as da base mais as da cauda
    int32_t partes_comuns;              ///< partes da base comum MXFP4
    float mscale_yarn = 1.0f;           ///< fator atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
};

/**
 * Sub-regiões temporárias do draft em lote (R ∈ {0..3}, V ∈ {1..4}) fatiadas dentro da ArenaM8B já residente.
 *
 * @llmdoc Todos os ponteiros são alinhados a 256 bytes e nunca exigem alocação adicional na VRAM (~10 MiB total).
 */
struct ArenaDraftM16 {
    uint16_t* norm_emb;                 ///< BF16 [M_MAX][2560]
    float* fc_emb;                      ///< F32 [M_MAX][2560]
    uint16_t* norm_hid;                 ///< BF16 [M_MAX][10240]
    float* fc_hid;                      ///< F32 [M_MAX][10240]
    float* residuo_a;                   ///< F32 [M_MAX][10240]
    float* residuo_b;                   ///< F32 [M_MAX][10240]
    uint16_t* hc_norm;                  ///< BF16 [M_MAX][10240]
    uint16_t* hc_silu;                  ///< BF16 [M_MAX][320]
    float* hc_inject;                   ///< F32 [M_MAX][4]
    uint16_t* hc_mix;                   ///< BF16 [M_MAX][2560]
    float* qsa_entrada;                 ///< F32 [M_MAX][13952]
    uint16_t* qsa_q;                    ///< BF16 [M_MAX][6144]
    float* qsa_iq;                      ///< F32 [M_MAX][512]
    float* qsa_escores;                 ///< F32 [V][grupos_max_qsa]
    int32_t* qsa_ids;                   ///< I32 [V][2051]
    int32_t* qsa_contagem;              ///< I32 [V]
    float* qsa_parc_o;                  ///< F32 [V][2][65][12][256]
    float* qsa_parc_ml;                 ///< F32 [V][2][65][12][2]
    uint16_t* qsa_y;                    ///< BF16 [V][6144]
    float* qsa_o;                       ///< F32 [V][2560]
    float* moe_logits;                  ///< F32 [V][513]
    f3moe::TabelaSlots* moe_tabela;     ///< TabelaSlots unificada do passo
    uint16_t* moe_h;                    ///< BF16 [V * 11][640]
    float* moe_y_slot;                  ///< F32 [V * 11][2560]
    uint32_t* cabeca_x_f16;             ///< U32 [V][1280]
    float* argmax_val;                  ///< F32 [V][DRAFT_PODADA_PARTES_MAX]
    int64_t* argmax_idx;                ///< I64 [V][DRAFT_PODADA_PARTES_MAX]
    uint64_t bytes_usados;              ///< total fatiado na ArenaM8B
};

/**
 * Fatia a ArenaDraftM16 dentro da ArenaM8B existente, validando alinhamento e capacidade.
 *
 * @param base endereço base da ArenaM8B (alinhado a 256 B)
 * @param capacidade_bytes tamanho total da ArenaM8B em bytes
 * @param v número de vagas (1..4)
 * @param r linhas de re-draft (0..3)
 * @param grupos_max_qsa máximo de grupos de 4 tokens no contexto (ex.: 16384 para 65536)
 * @return ArenaDraftM16 descritor com todos os ponteiros validados
 * @throws std::runtime_error se a ArenaM8B for nula, desalinhada ou menor que o necessário
 * @llmdoc Usa ~10 MiB para J4 R=3 em contexto 65536 (~11 MiB em 262144), cabendo com enorme folga na ArenaM8B.
 */
inline ArenaDraftM16 fatiar_arena_draft_m16(uint64_t base, uint64_t capacidade_bytes, int v, int r,
                                            int grupos_max_qsa) {
    if (!base || (base % ALINHAMENTO_ARENA) != 0u)
        throw std::runtime_error("draft M16: ArenaM8B null or not aligned to 256 B");
    if (v < 1 || v > VAGAS_MAXIMAS || r < 0 || r > 7 || r * v > 12 || grupos_max_qsa <= 0)
        throw std::runtime_error("draft M16: invalid parameters for arena slicing");

    const uint64_t m_max = uint64_t((r > 0 ? r : 1) * v);
    const uint64_t vu = uint64_t(v);
    uint64_t off = 0u;
    auto pegar = [&](uint64_t bytes) -> uint64_t {
        off = (off + ALINHAMENTO_ARENA - 1u) & ~(ALINHAMENTO_ARENA - 1u);
        const uint64_t inicio = off;
        off += bytes;
        if (off > capacidade_bytes)
            throw std::runtime_error("draft M16: insufficient ArenaM8B (" + std::to_string(off) + " > " +
                                     std::to_string(capacidade_bytes) + " B)");
        return base + inicio;
    };

    ArenaDraftM16 a{};
    a.norm_emb = reinterpret_cast<uint16_t*>(pegar(m_max * dimensoes_modelo::OCULTO * sizeof(uint16_t)));
    a.fc_emb = reinterpret_cast<float*>(pegar(m_max * dimensoes_modelo::OCULTO * sizeof(float)));
    a.norm_hid = reinterpret_cast<uint16_t*>(pegar(m_max * dimensoes_modelo::HC_LARGURA * sizeof(uint16_t)));
    a.fc_hid = reinterpret_cast<float*>(pegar(m_max * dimensoes_modelo::HC_LARGURA * sizeof(float)));
    a.residuo_a = reinterpret_cast<float*>(pegar(m_max * dimensoes_modelo::HC_LARGURA * sizeof(float)));
    a.residuo_b = reinterpret_cast<float*>(pegar(m_max * dimensoes_modelo::HC_LARGURA * sizeof(float)));
    a.hc_norm = reinterpret_cast<uint16_t*>(pegar(m_max * dimensoes_modelo::HC_LARGURA * sizeof(uint16_t)));
    a.hc_silu = reinterpret_cast<uint16_t*>(pegar(m_max * f3_qsahc::LOWRANK * sizeof(uint16_t)));
    a.hc_inject = reinterpret_cast<float*>(pegar(m_max * dimensoes_modelo::HC_RAMOS * sizeof(float)));
    a.hc_mix = reinterpret_cast<uint16_t*>(pegar(m_max * dimensoes_modelo::OCULTO * sizeof(uint16_t)));
    a.qsa_entrada = reinterpret_cast<float*>(pegar(m_max * dimensoes_modelo::ATENCAO_LINHAS_ENTRADA * sizeof(float)));
    a.qsa_q = reinterpret_cast<uint16_t*>(pegar(m_max * dimensoes_modelo::ATENCAO_DIM * sizeof(uint16_t)));
    a.qsa_iq = reinterpret_cast<float*>(pegar(m_max * f3_qsahc::CAB_IDX * f3_qsahc::DIM_IDX * sizeof(float)));
    a.qsa_escores = reinterpret_cast<float*>(pegar(vu * uint64_t(grupos_max_qsa) * sizeof(float)));
    a.qsa_ids = reinterpret_cast<int32_t*>(pegar(vu * f3_qsahc::TOKENS_MAX * sizeof(int32_t)));
    a.qsa_contagem = reinterpret_cast<int32_t*>(pegar(vu * sizeof(int32_t)));
    a.qsa_parc_o = reinterpret_cast<float*>(pegar(vu * f3_qsahc::CAB_KV * QSA_PARTES_DRAFT * f3_qsahc::Q_POR_KV *
                                                  f3_qsahc::DIM * sizeof(float)));
    a.qsa_parc_ml = reinterpret_cast<float*>(pegar(vu * f3_qsahc::CAB_KV * QSA_PARTES_DRAFT * f3_qsahc::Q_POR_KV *
                                                   2u * sizeof(float)));
    a.qsa_y = reinterpret_cast<uint16_t*>(pegar(vu * dimensoes_modelo::ATENCAO_DIM * sizeof(uint16_t)));
    a.qsa_o = reinterpret_cast<float*>(pegar(vu * dimensoes_modelo::OCULTO * sizeof(float)));
    a.moe_logits = reinterpret_cast<float*>(pegar(vu * f3moe::LINHAS_ROUTER * sizeof(float)));
    a.moe_tabela = reinterpret_cast<f3moe::TabelaSlots*>(pegar(sizeof(f3moe::TabelaSlots)));
    a.moe_h = reinterpret_cast<uint16_t*>(pegar(vu * f3moe::LINHAS_TOKEN * f3moe::INTER * sizeof(uint16_t)));
    a.moe_y_slot = reinterpret_cast<float*>(pegar(vu * f3moe::LINHAS_TOKEN * f3moe::OCULTO * sizeof(float)));
    a.cabeca_x_f16 = reinterpret_cast<uint32_t*>(pegar(vu * (dimensoes_modelo::OCULTO / 2u) * sizeof(uint32_t)));
    a.argmax_val = reinterpret_cast<float*>(pegar(vu * DRAFT_PODADA_PARTES_MAX * sizeof(float)));
    a.argmax_idx = reinterpret_cast<int64_t*>(pegar(vu * DRAFT_PODADA_PARTES_MAX * sizeof(int64_t)));
    a.bytes_usados = (off + ALINHAMENTO_ARENA - 1u) & ~(ALINHAMENTO_ARENA - 1u);
    return a;
}

// ===== 1) Prólogo do Draft (Embedding, Normas Gemma, FC Embedding/Hidden, Soma) =====

/**
 * Funde desquantização do embedding INT8 do draft com a norma Gemma pre_fc_norm_embedding em registradores (δ = 0).
 *
 * @tparam V número de vagas (1..4)
 * @tparam R linhas de re-draft (0..7)
 * @tparam PASSO -1 = re-draft (M = R·V, redraft_argmax), 0 = passo do rascunho (argmax_ent)
 * @param banco ponteiros das vagas
 * @param peso global.embed_tokens.peso INT8 [VOCAB][OCULTO]
 * @param escala global.embed_tokens.escala F32 [VOCAB]
 * @param peso_norm peso Gemma BF16 ou F32 [OCULTO] (mtp.pre_fc_norm_embedding)
 * @param peso_f32 true se peso_norm é F32, false se BF16
 * @param saida_norm destino BF16 [M][OCULTO] (arena_.norm_emb)
 * @return void
 * @llmdoc Grid (M) × 128. Mantém os POR = OCULTO / 512 float4 desquantizados em VGPRs (20 floats em Flash-Next, 16 em
 *   Qwen4) e usa apenas parciais[4] (16 B de LDS, Occ 12 -> 16), reproduzindo bit a bit draft_a16::norma_linha<OCULTO>.
 */
template <int V, int R, int PASSO>
__global__ void __launch_bounds__(128) draft_embedding_normar_lote_m16(BancoVagasDraftM16<V> banco,
                                                                       const int8_t* __restrict__ peso,
                                                                       const float* __restrict__ escala,
                                                                       const void* __restrict__ peso_norm,
                                                                       bool peso_f32,
                                                                       uint16_t* __restrict__ saida_norm) {
#pragma clang fp contract(off)
    const CodigoAquecido<1> codigo;
    __shared__ float parciais[4];

    const uint32_t linha = blockIdx.x;
    uint64_t id = 0u;
    if constexpr (PASSO == -1) {
        const uint32_t v = linha / uint32_t(R);
        const uint32_t r = linha % uint32_t(R);
        id = uint64_t(banco.vagas[v].redraft_argmax[r]);
    } else {
        id = uint64_t(banco.vagas[linha].argmax_ent[0]);
    }
    constexpr uint32_t N = ::draft_a16::OCULTO;
    constexpr uint32_t POR = N / (4u * ::draft_a16::THREADS);
    const uint32_t j = threadIdx.x;
    const char4* w = reinterpret_cast<const char4*>(peso + id * N);
    const float s = escala[id];
    auto conv = [s](signed char q) {
        return f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q), s)));
    };

    float4 v_reg[POR];
    float soma = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < POR; ++i) {
        const char4 q = w[j + ::draft_a16::THREADS * i];
        const float4 vf = make_float4(conv(q.x), conv(q.y), conv(q.z), conv(q.w));
        v_reg[i] = vf;
        soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.x, vf.x));
        soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.y, vf.y));
        soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.z, vf.z));
        soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.w, vf.w));
    }
    for (uint32_t d = 16; d; d /= 2) soma = ::draft_a16::somar(soma, __shfl_down(soma, d, 32));
    if (j % 32 == 0) parciais[j / 32] = soma;
    __syncthreads();
    const float total = ::draft_a16::somar(::draft_a16::somar(parciais[0], parciais[1]),
                                           ::draft_a16::somar(parciais[2], parciais[3]));
    const float media = total / float(N);
    const float inversa = 1.0f / sqrtf(::draft_a16::somar(media, __uint_as_float(::draft_a16::EPS_BITS)));
    uint2* y4 = reinterpret_cast<uint2*>(saida_norm + uint64_t(linha) * N);
#pragma unroll
    for (uint32_t i = 0; i < POR; ++i) {
        const uint32_t g = j + ::draft_a16::THREADS * i;
        const float4 vf = v_reg[i];
        const float4 p = ::draft_a16::peso_grupo(peso_norm, peso_f32, g);
        const auto um = [inversa](float xi, float wi) {
            return uint32_t(::draft_a16::rne_bf16(
                ::draft_a16::multiplicar(::draft_a16::multiplicar(xi, inversa), ::draft_a16::somar(1.0f, wi))));
        };
        y4[g] = make_uint2(um(vf.x, p.x) | (um(vf.y, p.y) << 16), um(vf.z, p.z) | (um(vf.w, p.w) << 16));
    }
    codigo.soltar();
}

/**
 * Norma Gemma do hidden do draft (pre_fc_norm_hidden, N = 10240) para M linhas em δ = 0.
 *
 * @tparam V número de vagas (1..4)
 * @tparam R linhas de re-draft (0..3)
 * @tparam PASSO -1 = re-draft (lê redraft_hyper), 0 = passo do rascunho (lê hyper_ent)
 * @param banco ponteiros das vagas
 * @param peso peso Gemma BF16 ou F32 [10240]
 * @param peso_f32 true se peso é F32, false se BF16
 * @param saida BF16 [M][10240]
 * @return void
 * @llmdoc Grid (M) × 128. Delega diretamente a draft_a16::norma_linha<10240> (mesmos bits do CORPO 69 a16).
 */
template <int V, int R, int PASSO>
__global__ void __launch_bounds__(128) draft_normar_hid_lote_m16(BancoVagasDraftM16<V> banco,
                                                                 const void* __restrict__ peso,
                                                                 bool peso_f32,
                                                                 uint16_t* __restrict__ saida) {
    const CodigoAquecido<1> codigo;
    __shared__ float parciais[4];
    const uint32_t linha = blockIdx.x;
    const float* x = nullptr;
    if constexpr (PASSO == -1) {
        const uint32_t v = linha / uint32_t(R);
        const uint32_t r = linha % uint32_t(R);
        x = banco.vagas[v].redraft_hyper + uint64_t(r) * ::draft_a16::LARGURA_HIDDEN;
    } else {
        x = banco.vagas[linha].hyper_ent;
    }
    ::draft_a16::norma_linha<::draft_a16::LARGURA_HIDDEN>(x, peso, peso_f32,
                                                          saida + uint64_t(linha) * ::draft_a16::LARGURA_HIDDEN,
                                                          parciais);
    codigo.soltar();
}

/**
 * FC do MTP (2560 × 2560, saída F32) para M <= 4 linhas com leitura única de peso via LDS e unidade_int8_linhas (δ = 0).
 *
 * @tparam M quantidade exata de linhas (1..4)
 * @param x ativação BF16 [M][2560]
 * @param w peso INT8 [2560][2560]
 * @param esc escala F32 [2560]
 * @param y saída F32 [M][2560]
 * @return void
 * @llmdoc Grid (80) × 128 (32 linhas/bloco = 16 unidades de 2 linhas = 4 por wave). Reproduz exatamente o CORPO 68
 *   (f3s::unidade_int8_linhas + reduzir_borboleta + escala FP32).
 */
template <int M>
__global__ void __launch_bounds__(128) draft_fc_lds_lote_m16(const uint16_t* __restrict__ x,
                                                             const uint8_t* __restrict__ w,
                                                             const float* __restrict__ esc,
                                                             float* __restrict__ y) {
    static_assert(M >= 1 && M <= 4, "draft_fc_lds_lote_m16: M in 1..4");
    const CodigoAquecido<(M == 1) ? 2 : 3> codigo;
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int PASSO = int(leiaute_densas::passo_linha_int8(K));
    constexpr int M_PAD = (M == 1) ? 1 : (M == 2) ? 2 : 4;
    constexpr int V_RED = 2 * M_PAD;
    __shared__ __attribute__((aligned(16))) uint32_t x_lds[M][K / 2];

    uint32_t* xs[M];
#pragma unroll
    for (int m = 0; m < M; ++m) xs[m] = x_lds[m];
    ::f3s::carregar_ativacao_linhas<M, K, 16>(x, xs);

    const uint32_t* xs_pad[M_PAD];
#pragma unroll
    for (int m = 0; m < M_PAD; ++m) xs_pad[m] = xs[m < M ? m : 0];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t onda = threadIdx.x >> 5;
    const int idx = ::f3s::indice_borboleta<V_RED>(int(lane));
    const uint32_t r = uint32_t(idx / M_PAD);
    const uint32_t mm = uint32_t(idx - int(r) * M_PAD);
    const bool escreve = (lane & uint32_t(::f3s::ONDA / V_RED - 1)) == 0u && mm < uint32_t(M);

    const uint32_t col_ini = blockIdx.x * 32u;
#pragma unroll 1
    for (uint32_t u = onda; u < 16u; u += 4u) {
        const uint32_t base = col_ini + 2u * u;
        float acc[V_RED];
        ::f3s::unidade_int8_linhas<K, 2, M_PAD, PASSO>(w + uint64_t(base) * PASSO, xs_pad, int(lane), acc);
        ::f3s::reduzir_borboleta<V_RED>(acc, int(lane));
        const uint32_t col = base + r;
        if (escreve) y[uint64_t(mm) * K + col] = acc[0] * esc[col];
    }
    codigo.soltar();
}

/**
 * Funde a soma do prólogo do draft X0[m][r][d] = fc_hid[m][r][d] + fc_emb[m][d] com a norma Gemma inicial de HC_attn
 * (mtp.hc_attn.norma_hc) num único lançamento (4, M) × 256 (δ = 0).
 *
 * @param fc_hid F32 [M][4][OCULTO]
 * @param fc_emb F32 [M][OCULTO]
 * @param residuo saída F32 [M][4][OCULTO] (arena_.residuo_a)
 * @param w_norma peso mtp.hc_attn.norma_hc F32 [4][OCULTO]
 * @param normado saída normada BF16 [M][4][OCULTO] (arena_.hc_norm)
 * @return void
 * @llmdoc Grid (4, M) × 256 (blockIdx.x = ramo r, blockIdx.y = linha m). Elimina a releitura global de residuo_a entre
 *   draft_somar_prologo e hc_normar_lote_m16<false>, preservando bit a bit a adição FP32 RN e a redução hc_normar_ramo.
 */
static __global__ void __launch_bounds__(256) draft_somar_prologo_normar_hc_lote_m16(const float* __restrict__ fc_hid,
                                                                              const float* __restrict__ fc_emb,
                                                                              float* __restrict__ residuo,
                                                                              const float* __restrict__ w_norma,
                                                                              uint16_t* __restrict__ normado) {
    __shared__ float parciais[8];
    const int r = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int t = int(threadIdx.x);
    constexpr int POR = f3_qsahc::HIDDEN / 256;
    const size_t base_mr = (size_t(m) * f3_qsahc::HC + r) * f3_qsahc::HIDDEN;
    const size_t base_m = size_t(m) * f3_qsahc::HIDDEN;
    const size_t base_r = size_t(r) * f3_qsahc::HIDDEN;

    float w_reg[POR];
#pragma unroll
    for (int e = 0; e < POR; ++e) w_reg[e] = w_norma[base_r + t + 256 * e];

    float val[POR];
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        const float v = __fadd_rn(fc_hid[base_mr + d], fc_emb[base_m + d]);
        val[e] = v;
        residuo[base_mr + d] = v;
        s += v * v;
    }
    s = f3_qsahc::soma_wave32(s);
    if ((t & 31) == 0) parciais[t >> 5] = s;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += parciais[w];
    const float rr = rsqrtf(total / float(f3_qsahc::HIDDEN) + f3_qsahc::EPS);
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        normado[base_mr + d] = f3_qsahc::f32_para_bf16(val[e] * rr * (1.0f + w_reg[e]));
    }
}

// ===== 2) Densas W8A16 e HC parametrizadas por M arbitrário (M = 1..12, δ = 0) =====

/**
 * Projeção densa W8A16 genérica para M linhas (1..12) via streaming KT = 512 na LDS com leitura única de peso (δ = 0).
 *
 * @tparam M quantidade de linhas simultâneas (1..12)
 * @tparam K dimensão reduzida (múltiplo de 512: 2560, 6144 ou 10240)
 * @tparam MODO f3_qsahc::GEMV_F32 ou f3_qsahc::GEMV_HC_BAIXO
 * @tparam ONDAS_BLK waves por bloco (padrão 4 = 128 threads)
 * @param W peso INT8 [N][K]
 * @param escala escala F32 [N]
 * @param x ativação BF16 [M][K]
 * @param N linhas de saída
 * @param saida_f32 destino F32 (ou hc_inject F32 [M][4] quando MODO == GEMV_HC_BAIXO)
 * @param saida_bf16 destino BF16 (hc_silu BF16 [M][320] quando MODO == GEMV_HC_BAIXO)
 * @return void
 * @llmdoc Grid (ceil(N / (ONDAS_BLK * R))) × (ONDAS_BLK * 32). Reproduz exatamente densa_w8a16_valu_lote_m16 (δ = 0)
 *   para qualquer M (inclusive M = 1..4 nos passos de draft e M = R·V no re-draft).
 */
template <int M, int K, int MODO, int ONDAS_BLK = 4>
__global__ void __launch_bounds__(ONDAS_BLK * 32) draft_densa_w8a16_valu_m16(const int8_t* __restrict__ W,
                                                                             const float* __restrict__ escala,
                                                                             const uint16_t* __restrict__ x,
                                                                             int N,
                                                                             float* __restrict__ saida_f32,
                                                                             uint16_t* __restrict__ saida_bf16) {
    static_assert(M >= 1 && M <= 12 && K % 512 == 0, "draft_densa_w8a16_valu_m16: M in 1..12 and K multiple of 512");
    static_assert(MODO == f3_qsahc::GEMV_F32 || MODO == f3_qsahc::GEMV_HC_BAIXO, "supported mode");
    constexpr int R = (M <= 8) ? 2 : 1;
    constexpr int THREADS = ONDAS_BLK * 32;
    constexpr int FATIAS = K / 512;
    constexpr int U4_FATIA = 512 / 8;

    __shared__ uint4 x_lds[M][U4_FATIA];
    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int linha0 = (int(blockIdx.x) * ONDAS_BLK + onda) * R;
    const bool ativa = linha0 < N;

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const f3_gdn::v4i32* ptr_w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = min(linha0 + r, N - 1);
        ptr_w[r] = reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * leiaute_densas::passo_linha_int8(K));
    }

#pragma unroll 1
    for (int fi = 0; fi < FATIAS; ++fi) {
        const int col_u4 = fi * U4_FATIA;
        for (int idx = tid; idx < M * U4_FATIA; idx += THREADS) {
            const int m = idx / U4_FATIA;
            const int q = idx - m * U4_FATIA;
            x_lds[m][q] = reinterpret_cast<const uint4*>(x + size_t(m) * K)[col_u4 + q];
        }
        __syncthreads();

        if (ativa) {
            f3_gdn::v4i32 wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = f3_gdn::carregar_peso<true>(ptr_w[r] + fi * 32 + lane);

            float wf[R][16];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    wf[r][j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);

#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a = x_lds[m][2 * lane];
                const uint4 b = x_lds[m][2 * lane + 1];
                float xf[16];
                f3_qsahc::bf16x8_para_f32(a, xf);
                f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc[r][m] = __builtin_fmaf(wf[r][j], xf[j], acc[r][m]);
            }
        }
        __syncthreads();
    }

    if (!ativa) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = linha0 + r;
        if (ln >= N) continue;
        const float esc = escala[ln];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = f3_qsahc::soma_wave32(acc[r][m]);
            if (lane == 0) {
                const float v = s * esc;
                if constexpr (MODO == f3_qsahc::GEMV_F32) {
                    saida_f32[size_t(m) * N + ln] = v;
                } else {
                    if (ln < f3_qsahc::LOWRANK) {
                        const float u = v * (1.0f / f3_qsahc::HC);
                        saida_bf16[m * f3_qsahc::LOWRANK + ln] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                    } else if (saida_f32) {
                        saida_f32[m * f3_qsahc::HC + (ln - f3_qsahc::LOWRANK)] = v;
                    }
                }
            }
        }
    }
}

/**
 * Projeção densa W8A16 VALU sem LDS do draft MTP (M ∈ 1..4) lendo x direto do L1/L2 com pré-carga fi+1 (δ = 0).
 *
 * @tparam M quantidade de linhas simultâneas (1..4)
 * @tparam K dimensão reduzida (múltiplo de 512: 2560 ou 6144)
 * @tparam MODO f3_qsahc::GEMV_F32 ou f3_qsahc::GEMV_HC_BAIXO
 * @tparam R linhas de saída por wave (padrão 2; usar 1 quando M ∈ 3..4 para preservar ocupação)
 * @tparam ONDAS_BLK waves por bloco (padrão 4 = 128 threads)
 * @param W peso INT8 [N][K]
 * @param escala escala F32 [N]
 * @param x ativação BF16 [M][K]
 * @param N linhas de saída
 * @param saida_f32 destino F32
 * @param saida_bf16 destino BF16 (nulo no GEMV_F32)
 * @return void
 * @llmdoc Zero LDS e zero __syncthreads(): antecipa a carga de pesos da fatia fi+1 antes dos FMAs da fatia fi e lê x
 *   direto do L1/L2. Reproduz bit a bit draft_densa_w8a16_valu_m16 (δ = 0).
 */
template <int M, int K, int MODO, int R = 2, int ONDAS_BLK = 4>
__global__ void __launch_bounds__(ONDAS_BLK * 32) draft_densa_w8a16_valu_sem_lds_m16(const int8_t* __restrict__ W,
                                                                                     const float* __restrict__ escala,
                                                                                     const uint16_t* __restrict__ x,
                                                                                     int N,
                                                                                     float* __restrict__ saida_f32,
                                                                                     uint16_t* __restrict__ saida_bf16) {
    static_assert(M >= 1 && M <= 4 && K % 512 == 0, "draft_densa_w8a16_valu_sem_lds_m16: M in 1..4 and K multiple of 512");
    static_assert(MODO == f3_qsahc::GEMV_F32 || MODO == f3_qsahc::GEMV_HC_BAIXO, "supported mode");
    constexpr int FATIAS = K / 512;

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int linha0 = (int(blockIdx.x) * ONDAS_BLK + onda) * R;
    if (linha0 >= N) return;

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    const f3_gdn::v4i32* ptr_w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = min(linha0 + r, N - 1);
        ptr_w[r] = reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(ln) * leiaute_densas::passo_linha_int8(K)) + lane;
    }
    const uint4* ptr_x[M];
#pragma unroll
    for (int m = 0; m < M; ++m)
        ptr_x[m] = reinterpret_cast<const uint4*>(x + size_t(m) * K) + 2 * lane;

    f3_gdn::v4i32 w_prox[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(ptr_w[r]);

#pragma unroll 1
    for (int fi = 0; fi < FATIAS; ++fi) {
        f3_gdn::v4i32 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = w_prox[r];
        if (fi + 1 < FATIAS) {
            const int desl_w = (fi + 1) * 32;
#pragma unroll
            for (int r = 0; r < R; ++r) w_prox[r] = f3_gdn::carregar_peso<true>(ptr_w[r] + desl_w);
        }
        float wf[R][16];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < 16; ++j)
                wf[r][j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
        }
        const int desl_x = fi * 64;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 a = ptr_x[m][desl_x];
            const uint4 b = ptr_x[m][desl_x + 1];
            float xf[16];
            f3_qsahc::bf16x8_para_f32(a, xf);
            f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[r][m] = __builtin_fmaf(wf[r][j], xf[j], acc[r][m]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int ln = linha0 + r;
        if (ln >= N) continue;
        const float esc = escala[ln];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = f3_qsahc::soma_wave32(acc[r][m]);
            if (lane == 0) {
                const float v = s * esc;
                if constexpr (MODO == f3_qsahc::GEMV_F32) {
                    saida_f32[size_t(m) * N + ln] = v;
                } else {
                    if (ln < f3_qsahc::LOWRANK) {
                        const float u = v * (1.0f / f3_qsahc::HC);
                        saida_bf16[m * f3_qsahc::LOWRANK + ln] = f3_qsahc::f32_para_bf16(u / (1.0f + expf(-u)));
                    } else if (saida_f32) {
                        saida_f32[m * f3_qsahc::HC + (ln - f3_qsahc::LOWRANK)] = v;
                    }
                }
            }
        }
    }
}

/**
 * Projeção HC_up + mistura dos 4 ramos do draft (10240 × 320) em VALU FP32 sem LDS e sem barreiras (M ∈ 1..4).
 *
 * @tparam M quantidade de linhas simultâneas (1..4)
 * @param W peso INT8 [10240][320] permutado d*4 + r
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [M][320] (hc_silu residente no L1)
 * @param normado entrada BF16 [M][10240] (hc_norm)
 * @param misturado saída BF16 [M][2560] (hc_mix)
 * @return void
 * @llmdoc Grid (OCULTO / 8 = 320) × 256 (8 waves × 1 dimensão d/wave). Mesmo algoritmo de V = 1: zero LDS,
 *   zero barreiras, rajada única dos 4 ramos de peso, 1 float4 de escala e norm_bits[4][M] antes dos FMAs FP32.
 */
template <int M>
__global__ void __launch_bounds__(256) draft_hc_cima_valu_sem_lds_m16(const int8_t* __restrict__ W,
                                                                      const float* __restrict__ escala,
                                                                      const uint16_t* __restrict__ x,
                                                                      const uint16_t* __restrict__ normado,
                                                                      uint16_t* __restrict__ misturado) {
    static_assert(M >= 1 && M <= 4, "draft_hc_cima_valu_sem_lds_m16: M in 1..4");
    constexpr int K = f3_qsahc::LOWRANK;
    constexpr int PEDACOS = K / 16;
    static_assert(PEDACOS <= 32, "PEDACOS must fit in one wave32");

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int d = int(blockIdx.x) * 8 + onda;
    if (d >= f3_qsahc::HIDDEN) return;

    uint4 xa[M], xb[M];
    f3_gdn::v4i32 wv[4];
    if (lane < PEDACOS) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* px = reinterpret_cast<const uint4*>(x + size_t(m) * K) + 2 * lane;
            xa[m] = px[0];
            xb[m] = px[1];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            wv[r] = f3_gdn::carregar_peso<true>(
                reinterpret_cast<const f3_gdn::v4i32*>(W + size_t(d * 4 + r) * leiaute_densas::passo_linha_int8(K)) + lane);
        }
    }
    const float4 esc4 = *reinterpret_cast<const float4*>(escala + d * 4);
    const float esc_arr[4] = {esc4.x, esc4.y, esc4.z, esc4.w};
    uint16_t norm_bits[4][M];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                norm_bits[r][m] = normado[size_t(m) * f3_qsahc::LINHAS_HC_CIMA + r * f3_qsahc::HIDDEN + d];
            }
        }
    }
    float soma[M];
#pragma unroll
    for (int m = 0; m < M; ++m) soma[m] = 0.0f;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        if (lane < PEDACOS) {
            float wf[16];
#pragma unroll
            for (int j = 0; j < 16; ++j)
                wf[j] = float(int32_t(uint32_t(wv[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[16];
                f3_qsahc::bf16x8_para_f32(xa[m], xf);
                f3_qsahc::bf16x8_para_f32(xb[m], xf + 8);
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[m] = __builtin_fmaf(wf[j], xf[j], acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sr = f3_qsahc::soma_wave32(acc[m]);
            if (lane == 0) {
                const float g = sr * esc_arr[r];
                soma[m] += f3_qsahc::bf16_para_f32(norm_bits[r][m]) * (1.0f / (1.0f + expf(-g)));
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m)
            misturado[size_t(m) * f3_qsahc::HIDDEN + d] = f3_qsahc::f32_para_bf16(soma[m] * (1.0f / f3_qsahc::HC));
    }
}

// ===== 3) Cadeia QSA da camada única do MTP (deslocamento_rope = 1, δ = 0) =====

/**
 * Preparação QSA multi-vaga do draft MTP com deslocamento_rope = 1 (re-draft R·V linhas ou passo d1..d3 V linhas).
 *
 * @tparam V número de vagas (1..4)
 * @tparam R linhas de re-draft (0..3)
 * @tparam PASSO -1 = re-draft (M = R·V), 0..2 = passo d1..d3 (M = V)
 * @param banco ponteiros das vagas
 * @param pesos_base ParamPreparar com pesos imutáveis da camada MTP QSA
 * @param qsa_entrada entrada F32 [M][13952]
 * @param qsa_q destino Q BF16 [M][6144]
 * @param qsa_iq destino IQ F32 [M][512]
 * @return void
 * @llmdoc Grid (33, M) × 32. Chama preparar_item_QSA_lote com deslocamento_rope = 1 (contrato MTP.passo).
 */
template <int V, int R, int PASSO>
__global__ void __launch_bounds__(32) draft_qsa_preparar_lote_m16(BancoVagasDraftM16<V> banco,
                                                                  f3_qsahc::ParamPreparar pesos_base,
                                                                  const float* __restrict__ qsa_entrada,
                                                                  uint16_t* __restrict__ qsa_q,
                                                                  float* __restrict__ qsa_iq) {
    const CodigoAquecido<4> codigo;
    const int item = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int v = (PASSO == -1) ? (m / R) : m;
    const int t = (PASSO == -1) ? (m % R) : 0;
    const int base_m = (PASSO == -1) ? (v * R) : v;
    const auto& vaga = banco.vagas[v];

    f3_qsahc::ParamPreparar p = pesos_base;
    p.entrada = qsa_entrada + size_t(base_m) * f3_qsahc::LINHAS_ENTRADA;
    p.comprimentos = (PASSO == -1) ? vaga.redraft_qsa_comp : vaga.qsa_comp[PASSO];
    p.tabela = vaga.qsa_tabela;
    p.passo_tabela = 0;
    p.cache_k = vaga.qsa_k_cache;
    p.cache_v = vaga.qsa_v_cache;
    p.escala_k = vaga.qsa_k_escala;
    p.escala_v = vaga.qsa_v_escala;
    p.mscale_yarn = banco.mscale_yarn;
    p.cache_raw = vaga.qsa_raw_cache;
    p.cache_comp = vaga.qsa_comp_cache;
    p.q = qsa_q + size_t(base_m) * f3_qsahc::DIM_ATENCAO;
    p.iq = qsa_iq + size_t(base_m) * (f3_qsahc::CAB_IDX * f3_qsahc::DIM_IDX);
    p.deslocamento_rope = 1;
    preparar_item_QSA_lote(p, item, t);
    codigo.soltar();
}

/**
 * Pontuação paralela do indexador QSA do draft MTP em todos os 40 CUs (δ = 0).
 *
 * @tparam V número de vagas (1..4)
 * @tparam PASSO passo especulativo (0..2)
 * @param banco ponteiros das vagas
 * @param qsa_iq entrada IQ F32 [V][512]
 * @param qsa_escores destino F32 [V][grupos_max_qsa] (preenchido quando grupos > GRUPOS_ORCAMENTO)
 * @return void
 * @llmdoc Grid (40, V) × 256. Retorna imediatamente quando grupos <= 512 (<= 2048 tokens); acima de 2048 tokens
 *   distribui os grupos entre 40 CTAs por vaga em vez de serializar em 1 único CTA, mantendo δ = 0.
 */
template <int V, int PASSO>
__global__ void __launch_bounds__(256) draft_qsa_pontuar_lote_m16(BancoVagasDraftM16<V> banco,
                                                                  const float* __restrict__ qsa_iq,
                                                                  float* __restrict__ qsa_escores) {
    namespace q3 = ::megakernel::f3_qsahc;
    const int v = int(blockIdx.y);
    const auto& vaga = banco.vagas[v];
    const int tamanho = vaga.qsa_comp[PASSO][0] + 1;
    const int grupos = tamanho / q3::COMPRESSAO;
    if (grupos <= q3::GRUPOS_ORCAMENTO) return;
    const CodigoAquecido<2> codigo;

    const float* iq_v = qsa_iq + size_t(v) * (q3::CAB_IDX * q3::DIM_IDX);
    float* esc = qsa_escores + size_t(v) * size_t(banco.grupos_max_qsa);
    const int stride = int(gridDim.x) * 256;
    for (int g = int(blockIdx.x) * 256 + int(threadIdx.x); g < grupos; g += stride) {
        float escore[1];
        qsa_escores_grupo_m16<1, true>(vaga.qsa_tabela, vaga.qsa_comp_cache, iq_v, g, escore);
        esc[g] = escore[0];
    }
    codigo.soltar();
}

/**
 * Seleção top-512 do indexador QSA do draft MTP, a partir dos escores de draft_qsa_pontuar_lote_m16.
 *
 * @tparam V número de vagas (1..4)
 * @tparam PASSO passo especulativo (0..2)
 * @param banco ponteiros das vagas
 * @param qsa_escores entrada F32 [V][grupos_max_qsa]
 * @param qsa_ids destino ids I32 [V][2051]
 * @param qsa_contagem destino contagem I32 [V]
 * @return void
 * @llmdoc Grade (V) × 1024, um grupo de trabalho por vaga; a regra é a de selecionar_grupos_QSA_m16.
 */
template <int V, int PASSO>
__global__ void __launch_bounds__(32 * ONDAS_SELECAO_M16) draft_qsa_selecionar_lote_m16(BancoVagasDraftM16<V> banco,
                                                                                     const float* __restrict__ qsa_escores,
                                                                                     int32_t* __restrict__ qsa_ids,
                                                                                     int32_t* __restrict__ qsa_contagem) {
    const CodigoAquecido<3> codigo;
    __shared__ uint32_t chaves[GRUPOS_SELECAO_LDS_M16];
    __shared__ f3_qsahc::TrabalhoSelecaoQSA area;
    const int v = int(blockIdx.x);
    selecionar_grupos_QSA_m16(qsa_escores + size_t(v) * size_t(banco.grupos_max_qsa), banco.vagas[v].qsa_comp[PASSO][0] + 1,
                              qsa_ids + size_t(v) * f3_qsahc::TOKENS_MAX, qsa_contagem + v, chaves, area);
    codigo.soltar();
}

/**
 * Atenção parcial QSA multi-vaga do draft MTP (1 token por vaga, M = V, δ = 0 em BF16).
 *
 * @tparam V número de vagas (1..4)
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN
 * @param banco ponteiros das vagas
 * @param qsa_q Q BF16 [V][6144]
 * @param qsa_ids ids I32 [V][2051]
 * @param qsa_contagem contagem I32 [V]
 * @param qsa_parc_o parciais O F32 [V][2][65][12][256]
 * @param qsa_parc_ml parciais ML F32 [V][2][65][12][2]
 * @return void
 * @llmdoc Grid (ceil(65/4) = 17, 2, V) × 128. Reutiliza qsa_atencao_onda_rajada<KV_FP8>.
 */
template <int V, bool KV_FP8 = false>
__global__ void __launch_bounds__(128, 1) draft_qsa_atender_lote_m16(BancoVagasDraftM16<V> banco,
                                                                     const uint16_t* __restrict__ qsa_q,
                                                                     const int32_t* __restrict__ qsa_ids,
                                                                     const int32_t* __restrict__ qsa_contagem,
                                                                     float* __restrict__ qsa_parc_o,
                                                                     float* __restrict__ qsa_parc_ml) {
    namespace q3 = ::megakernel::f3_qsahc;
    __shared__ __attribute__((aligned(16))) uint16_t q_lds[q3::TILE][PASSO_Q_LDS_M16];

    const int pb = int(blockIdx.x) * q3::ONDAS_ATENCAO;
    const int g = int(blockIdx.y);
    const int v = int(blockIdx.z);
    const int onda = int(threadIdx.x >> 5);
    const auto& vaga = banco.vagas[v];

    const int tiles = (qsa_contagem[v] + q3::TILE - 1) / q3::TILE;
    if (pb * QSA_TILES_POR_PARTE_DRAFT >= tiles) return;
    const CodigoAquecido<KV_FP8 ? 7 : 4> codigo;

    q3::ParamAtencao p{};
    p.q = qsa_q + size_t(v) * q3::DIM_ATENCAO;
    p.cache_k = vaga.qsa_k_cache;
    p.cache_v = vaga.qsa_v_cache;
    p.escala_k = vaga.qsa_k_escala;
    p.escala_v = vaga.qsa_v_escala;
    p.tabela = vaga.qsa_tabela;
    p.passo_tabela = 0;
    p.ids = qsa_ids + size_t(v) * q3::TOKENS_MAX;
    p.contagem = qsa_contagem + size_t(v);
    p.tiles_por_parte = QSA_TILES_POR_PARTE_DRAFT;
    p.partes = QSA_PARTES_DRAFT;
    p.parc_o = qsa_parc_o + size_t(v) * q3::CAB_KV * QSA_PARTES_DRAFT * q3::Q_POR_KV * q3::DIM;
    p.parc_ml = qsa_parc_ml + size_t(v) * q3::CAB_KV * QSA_PARTES_DRAFT * q3::Q_POR_KV * 2;

    qsa_copiar_q_lote_m16(p, q_lds, g, 0);
    __syncthreads();
    if (pb + onda < QSA_PARTES_DRAFT) qsa_atencao_onda_rajada<KV_FP8>(p, q_lds, pb + onda, g, 0);
    codigo.soltar();
}

// ===== 4) MoE W8A16 do Draft MTP (M = V <= 4, δ = 0) =====

/**
 * Funde roteador MoE BF16 + top-10 softmax + TabelaSlots do draft MTP num único lançamento via ticket do último bloco, com leitura NT de pesos e 0 LDS de logits (δ = 0).
 *
 * @tparam V número de vagas (1..4)
 * @param x ativação BF16 [V][OCULTO] (arena_.hc_mix)
 * @param router peso BF16 [N_EXPERTS][OCULTO]
 * @param shared_gate peso BF16 [OCULTO]
 * @param logits buffer intermediário F32 [V][LINHAS_ROUTER]
 * @param ticket contador global zerado (resetado a 0 pelo último bloco)
 * @param tab destino TabelaSlots
 * @return void
 * @llmdoc Grid (N_EXPERTS / 8 + 1) × 256 (65 blocos em Flash-Next, 33 em Qwen4). Usa cargas NT no roteador BF16 para
 *   preservar o GL2 de 4 MiB nos 3 passos do draft, e moe_topk_tabela_custos direto do GL2 no último bloco.
 */
template <int V>
__global__ void __launch_bounds__(256) draft_moe_rotear_topk_fundido_lote_m16(const uint16_t* __restrict__ x,
                                                                              const uint16_t* __restrict__ router,
                                                                              const uint16_t* __restrict__ shared_gate,
                                                                              float* __restrict__ logits,
                                                                              unsigned int* __restrict__ ticket,
                                                                              f3moe::TabelaSlots* __restrict__ tab) {
    const CodigoAquecido<3> codigo;
    constexpr int H = f3moe::OCULTO;
    constexpr int KT = 256;
    constexpr int FATIAS = H / KT;
    constexpr int U4_KT = KT / 8;

    __shared__ bool ultimo;

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int blk = int(blockIdx.x);
    const bool e_shared = (blk == f3moe::N_EXPERTS / 8);
    const int r0 = e_shared ? f3moe::N_EXPERTS : (blk * 8 + onda);
    const bool ativa = !e_shared || (onda == 0);

    if (ativa) {
        float acc[V];
#pragma unroll
        for (int v = 0; v < V; ++v) acc[v] = 0.0f;

        const uint4* w_ptr = e_shared ? reinterpret_cast<const uint4*>(shared_gate)
                                      : reinterpret_cast<const uint4*>(router + size_t(r0) * H);
        const uint4* x_ptr[V];
#pragma unroll
        for (int v = 0; v < V; ++v) x_ptr[v] = reinterpret_cast<const uint4*>(x + size_t(v) * H) + lane;

        moe_pontuar_linha_roteador_m16<V, FATIAS, U4_KT>(w_ptr + lane, x_ptr, acc);

#pragma unroll
        for (int v = 0; v < V; ++v) {
            const float s0 = f3moe::somar_grupo<32>(acc[v]);
            if (lane == 0) {
                __hip_atomic_store(&logits[size_t(v) * f3moe::LINHAS_ROUTER + r0], s0,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    codigo.soltar();
    if (!f3s::ultimo_bloco(ticket, &ultimo)) return;

    moe_topk_tabela_custos<V, 0>(logits, tab, nullptr);
}

/** Linhas de cada onda por item (slot, pedaço) do gate+up do draft. */
inline constexpr uint32_t LINHAS_ONDA_GATE_UP_DRAFT = 8;

/**
 * Grupos de trabalho do gate+up do draft: quatro itens por grupo e por vaga, até 120.
 *
 * @tparam V número de vagas (1..4)
 * @return uint32_t grupos (36 por vaga em Qwen4, 55 em Flash-Next)
 * @llmdoc A leitura dos experts é o limite, e poucas ondas já a enchem: cada uma tem 3 KiB pedidos. Com uma vaga, 144 ondas
 *   leem mais rápido que 480, e os itens se dividem por igual entre os grupos.
 */
template <int V>
constexpr uint32_t grupos_gate_up_draft_m16() {
    constexpr uint32_t ITENS_SLOT = (uint32_t(f3moe::INTER) + 4u * LINHAS_ONDA_GATE_UP_DRAFT - 1u) / (4u * LINHAS_ONDA_GATE_UP_DRAFT);
    constexpr uint32_t GRUPOS = uint32_t(V) * uint32_t(f3moe::LINHAS_TOKEN) * ITENS_SLOT / 4u;
    return GRUPOS < 120u ? GRUPOS : 120u;
}

/**
 * Gate+up W8A16 do MoE do draft MTP para M = MC <= 4 linhas com LDS dimensionada por MC (δ = 0).
 *
 * @tparam MC maior n_tok possível (V <= 4)
 * @param x ativação BF16 [MC][OCULTO]
 * @param tab TabelaSlots unificada
 * @param gw0 banco INT8 do gate [N_EXPERTS+1][INTER][OCULTO]
 * @param gs0 escala F32 do gate [N_EXPERTS+1][INTER]
 * @param uw0 banco INT8 do up [N_EXPERTS+1][INTER][OCULTO]
 * @param us0 escala F32 do up [N_EXPERTS+1][INTER]
 * @param h destino BF16 [MC * (TOPK+1)][INTER]
 * @return void
 * @llmdoc Grid (grupos_gate_up_draft_m16) × 128, tpw = LINHAS_ONDA_GATE_UP_DRAFT (bps = 20 itens/slot em Flash-Next, 16
 *   em Qwen4). Aloca apenas MC * OCULTO uint16_t em LDS quando MC <= 3
 *   (5 KiB / 4 KiB em B=1 -> Occ = 10..16 em vez de 6) e 3 * OCULTO + OCULTO (20 KiB / 16 KiB) quando MC == 4, passando
 *   cap_xl = MC a corpo_gate_up_w8 para que passadas nunca ultrapassem a LDS alocada mesmo se sl->n_tok > MC (δ = 0).
 */
template <int MC = 4>
__global__ void __launch_bounds__(128) draft_moe_gate_up_w8_lote_m16(const uint16_t* __restrict__ x,
                                                                     const f3moe::TabelaSlots* __restrict__ tab,
                                                                     const int8_t* __restrict__ gw0,
                                                                     const float* __restrict__ gs0,
                                                                     const int8_t* __restrict__ uw0,
                                                                     const float* __restrict__ us0,
                                                                     uint16_t* __restrict__ h) {
    static_assert(MC >= 1 && MC <= 4, "draft_moe_gate_up_w8_lote_m16: MC in 1..4");
    if constexpr (MC <= 3) {
        __shared__ __attribute__((aligned(16))) uint16_t xl[MC * f3moe::OCULTO];
        ::f3moe::corpo_gate_up_w8(x, tab, gw0, gs0, uw0, us0, h, blockIdx.x, gridDim.x, LINHAS_ONDA_GATE_UP_DRAFT, xl, nullptr, MC);
    } else {
        __shared__ __attribute__((aligned(16))) uint16_t xl[3 * f3moe::OCULTO];
        __shared__ __attribute__((aligned(16))) uint16_t xl_folha[f3moe::OCULTO];
        ::f3moe::corpo_gate_up_w8(x, tab, gw0, gs0, uw0, us0, h, blockIdx.x, gridDim.x, LINHAS_ONDA_GATE_UP_DRAFT, xl, xl_folha, 4);
    }
}

/**
 * Grupos de trabalho do down do draft.
 *
 * @tparam V número de vagas (1..4)
 * @return uint32_t grupos: 55 em Flash-Next com uma vaga, 120 nos outros casos
 * @llmdoc Com uma vaga, Flash-Next tem 440 itens (onda, slot). Em 120 grupos eles não se dividem por igual, e parte das ondas
 *   fica sem trabalho no fim; 55 grupos de oito itens leem 12% mais rápido. Em Qwen4, de 36 a 144 grupos dão o mesmo tempo.
 */
template <int V>
constexpr uint32_t grupos_down_draft_m16() {
    return V == 1 && f3moe::OCULTO == 2560 ? 55u : 120u;
}

/**
 * Down W8A16 do MoE do draft MTP para M = V <= 4 linhas com leitura única de shared_expert e experts comuns (δ = 0).
 *
 * @tparam MC maior n_tok possível (V <= 4)
 * @param tab TabelaSlots unificada
 * @param h entrada BF16 [V * 11][640]
 * @param dw0 banco INT8 do down [513][2560][640]
 * @param ds0 escala F32 do down [513][2560]
 * @param ys destino F32 [V * 11][2560]
 * @return void
 * @llmdoc Grid (grupos_down_draft_m16) × 128, tpw = 16 (bps = 40 itens/slot em Flash-Next, 32 em Qwen4). Delega diretamente a f3moe::corpo_down_w8<MC> (δ = 0).
 */
template <int MC>
__global__ void __launch_bounds__(128) draft_moe_down_w8_lote_m16(const f3moe::TabelaSlots* __restrict__ tab,
                                                                  const uint16_t* __restrict__ h,
                                                                  const int8_t* __restrict__ dw0,
                                                                  const float* __restrict__ ds0,
                                                                  float* __restrict__ ys) {
    __shared__ __attribute__((aligned(16))) uint16_t hl[MC * f3moe::INTER];
    ::f3moe::corpo_down_w8<MC>(tab, h, dw0, ds0, ys, blockIdx.x, gridDim.x, 16u, hl);
}

/**
 * Funde redução ordenada do MoE (k = 0..10 em L2, 1 leitura/vaga) + HC_mlp_injetar + HC_final_normar do draft (δ = 0).
 *
 * @tparam GRAVAR_RESIDUO true nos passos d1/d2 (grava x_saida para alimentar pre_fc_norm_hidden do passo seguinte),
 *   false no passo d3 (resíduo pós-d3 não é mais lido)
 * @param tab TabelaSlots unificada
 * @param y_slot parcelas F32 [n_compactos][2560] quentes no L2
 * @param x resíduo pré-combinação F32 [V][10240]
 * @param inject logits de injeção F32 [V][4]
 * @param x_saida destino F32 [V][10240] (gravado quando GRAVAR_RESIDUO == true)
 * @param w_norma peso mtp.hc_final.norma_hc F32 [10240]
 * @param normado saída BF16 [V][10240] para o mixer final do draft
 * @return void
 * @llmdoc Grid (4, V) × 256 (blockIdx.x = ramo r, blockIdx.y = vaga m). Escala 4× os CTAs (4 em B=1,
 *   16 em B=4), remove 3 barreiras seriais por lançamento e mantém <= 56 VGPRs (Occ = 16) com δ = 0 bit a bit.
 */
template <bool GRAVAR_RESIDUO>
__global__ void __launch_bounds__(256) draft_hc_combinar_normar_pos_moe_m16(
    const f3moe::TabelaSlots* __restrict__ tab,
    const float* __restrict__ y_slot,
    const float* __restrict__ x,
    const float* __restrict__ inject,
    float* __restrict__ x_saida,
    const float* __restrict__ w_norma,
    uint16_t* __restrict__ normado) {
    const CodigoAquecido<4> codigo;
    __shared__ float parciais[8];
    __shared__ uint32_t lin_tok[f3moe::LINHAS_TOKEN];
    __shared__ uint32_t n_lin_tok;

    const int r = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int t = int(threadIdx.x);
    if (t == 0) n_lin_tok = tab->n_linhas[m];
    if (t < int(f3moe::LINHAS_TOKEN)) lin_tok[t] = tab->linha[m][t];
    __syncthreads();

    const uint32_t n_lin = n_lin_tok;
    constexpr int POR = f3_qsahc::HIDDEN / 256;

    float w_reg[POR];
#pragma unroll
    for (int e = 0; e < POR; ++e) w_reg[e] = w_norma[r * f3_qsahc::HIDDEN + t + 256 * e];

    float soma_moe[POR];
    somar_parcelas_moe_m16<POR>(y_slot, lin_tok, n_lin, t, soma_moe);

    const size_t base_m = (size_t(m) * f3_qsahc::HC + r) * f3_qsahc::HIDDEN;
    const float fator = 2.0f / (1.0f + expf(-inject[m * f3_qsahc::HC + r] * (1.0f / f3_qsahc::HC)));
    float val[POR];
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        val[e] = fmaf(soma_moe[e], fator, x[base_m + d]);
        if constexpr (GRAVAR_RESIDUO) x_saida[base_m + d] = val[e];
        s += val[e] * val[e];
    }
    s = f3_qsahc::soma_wave32(s);
    if ((t & 31) == 0) parciais[t >> 5] = s;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += parciais[w];
    const float rr = rsqrtf(total / float(f3_qsahc::HIDDEN) + f3_qsahc::EPS);
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        normado[base_m + d] = f3_qsahc::f32_para_bf16(val[e] * rr * (1.0f + w_reg[e]));
    }
    codigo.soltar();
}

// ===== 5) Cabeça Podada (Base Comum 1× + Cauda Privada) + Argmax Final (δ = 0) =====

/**
 * Converte a ativação final do draft BF16 [V][2560] para o leiaute F16 permutado de f3s::unidade_int8_linhas.
 *
 * @param x entrada BF16 [V][2560]
 * @param x_f16 saída U32 [V][1280]
 * @return void
 * @llmdoc Grid (V) × 256. Mesma permutação SUB = 16 de f3s::carregar_ativacao_linhas (δ = 0).
 */
static __global__ void __launch_bounds__(256) draft_cabeca_converter_x_f16(const uint16_t* __restrict__ x,
                                                                    uint32_t* __restrict__ x_f16) {
    constexpr int K = dimensoes_modelo::OCULTO;
    const uint32_t m = blockIdx.x;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x + uint64_t(m) * K);
    uint32_t* dst = x_f16 + uint64_t(m) * (K / 2);
    for (uint32_t i = threadIdx.x; i < uint32_t(K / 2); i += 256u) {
        const uint32_t par = src[i];
        const float a = __uint_as_float(par << 16);
        const float b = __uint_as_float(par & 0xFFFF0000u);
        const ::f3s::meio2 h = {(_Float16)a, (_Float16)b};
        const uint32_t k = 2u * i;
        const uint32_t c = k / 16u;
        const uint32_t j = (k % 16u) / 8u;
        dst[(j * (K / 16u) + c) * 4u + (k % 8u) / 2u] = __builtin_bit_cast(uint32_t, h);
    }
}

/**
 * Diz se uma linha da cauda privada, e com ela todas as seguintes, só repete a anterior.
 *
 * @param mapa IDs da cauda: crescentes e distintos, completados com cópias do último
 * @param linha linha da cauda
 * @return bool true do começo das cópias em diante
 */
__device__ __forceinline__ bool cauda_repetida(const int32_t* mapa, uint32_t linha) { return linha > 0u && mapa[linha] == mapa[linha - 1u]; }

/**
 * Cauda privada guiada pelo texto, em DRAFT_CAUDA_PARTES partes por vaga (δ = 0).
 *
 * @tparam V número de vagas (1..4)
 * @param banco ponteiros das vagas (cada vaga lê sua própria cabeca_{peso,escala,mapa} na cauda)
 * @param x_f16 ativação F16 permutada U32 [V][1280]
 * @param argmax_val saída parcial de valores F32 [V][partes_podadas]
 * @param argmax_idx saída parcial de IDs originais I64 [V][partes_podadas]
 * @return void
 * @llmdoc Grid (DRAFT_CAUDA_PARTES, V) × 128. Reproduz exatamente executar_head_faixa_w8a16_m<1> na cauda privada (δ = 0). Os pares de
 *   linhas vão intercalados entre as ondas, que param nas cópias do fim da cauda.
 */
template <int V>
__global__ void __launch_bounds__(128) draft_cabeca_cauda_privada_lote_m16(BancoVagasDraftM16<V> banco,
                                                                           const uint32_t* __restrict__ x_f16,
                                                                           float* __restrict__ argmax_val,
                                                                           int64_t* __restrict__ argmax_idx) {
    constexpr int K = dimensoes_modelo::OCULTO;
    __shared__ __attribute__((aligned(16))) uint32_t x_lds[K / 2];
    __shared__ int32_t lds_chave[4];
    __shared__ uint32_t lds_indice[4];
    __shared__ float lds_valor[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t faixa_cauda = blockIdx.x;
    const uint32_t v = blockIdx.y;
    const uint32_t faixa = uint32_t(banco.partes_comuns) + faixa_cauda;

    for (uint32_t i = tid; i < uint32_t(K / 2); i += 128u) x_lds[i] = x_f16[uint64_t(v) * (K / 2) + i];
    __syncthreads();

    const uint32_t* xs1[1] = {x_lds};
    const uint8_t* w = banco.vagas[v].cabeca_cauda_peso;
    const float* esc = banco.vagas[v].cabeca_cauda_escala;
    const int32_t* mapa = banco.vagas[v].cabeca_cauda_mapa;

    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t r = uint32_t(::f3s::indice_borboleta<2>(int(lane)));

    int32_t chave = INT32_MIN;
    uint32_t indice = UINT32_MAX;
    float valor = -INFINITY;

#pragma unroll 1
    for (uint32_t base = 2u * (faixa_cauda + onda * gridDim.x); base < uint32_t(DRAFT_PODADA_CAUDA); base += 8u * gridDim.x) {
        if (cauda_repetida(mapa, base)) break;
        float acc[2];
        ::f3s::unidade_int8_linhas<K, 2, 1>(w + uint64_t(base) * K, xs1, int(lane), acc);
        ::f3s::reduzir_borboleta<2>(acc, int(lane));
        const uint32_t col = base + r;
        const float val = acc[0] * esc[col];
        const int32_t kv = u6_chave(val);
        if (u6_melhor(kv, col, chave, indice)) {
            chave = kv;
            indice = col;
            valor = val;
        }
    }

    for (int d = 16; d > 0; d >>= 1) {
        const int32_t ok = __shfl_down(chave, d, 32);
        const uint32_t oi = __shfl_down(indice, d, 32);
        const float ov = __shfl_down(valor, d, 32);
        if (u6_melhor(ok, oi, chave, indice)) {
            chave = ok;
            indice = oi;
            valor = ov;
        }
    }
    if (lane == 0u) {
        lds_chave[onda] = chave;
        lds_indice[onda] = indice;
        lds_valor[onda] = valor;
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t bc = lds_chave[0];
        uint32_t bi = lds_indice[0];
        float bv = lds_valor[0];
#pragma unroll
        for (uint32_t i = 1u; i < 4u; ++i) {
            if (u6_melhor(lds_chave[i], lds_indice[i], bc, bi)) {
                bc = lds_chave[i];
                bi = lds_indice[i];
                bv = lds_valor[i];
            }
        }
        const uint32_t pos_out = v * uint32_t(banco.partes_podadas) + faixa;
        argmax_val[pos_out] = bv;
        argmax_idx[pos_out] = (bi != UINT32_MAX) ? int64_t(mapa[bi]) : 0;   // grupo sem linha
    }
}

/**
 * Cauda privada guiada pelo texto em VALU FP32 sem LDS, lendo hc_mix BF16 direto com 40 CTAs/vaga (40 CUs exatas).
 *
 * @tparam V número de vagas (1..4)
 * @param banco ponteiros das vagas (cada vaga lê sua própria cabeca_cauda_{peso,escala,mapa})
 * @param x ativação BF16 direta [V][OCULTO] (arena_.hc_mix, sem draft_cabeca_converter_x_f16)
 * @param n_cauda número total de linhas da cauda privada da vaga (ex.: 4224)
 * @param argmax_val saída parcial de valores F32 [V][partes_podadas]
 * @param argmax_idx saída parcial de IDs originais I64 [V][partes_podadas]
 * @return void
 * @llmdoc Grid (DRAFT_CAUDA_PARTES_VALU = 40, V) × 128 (4 waves/CTA). Elimina draft_cabeca_converter_x_f16, x_lds e
 *   sub-ocupação 11/40 em B=1 (e tail 44/40 em B=4): 40 CTAs em B=1 e 160 CTAs em B=4 (= 4×40), 1 barreira no fim. As linhas vão
 *   intercaladas entre as ondas, que param nas cópias do fim da cauda.
 */
template <int V>
__global__ void __launch_bounds__(128) draft_cabeca_cauda_valu_sem_lds_lote_m16(BancoVagasDraftM16<V> banco,
                                                                                const uint16_t* __restrict__ x,
                                                                                int32_t n_cauda,
                                                                                float* __restrict__ argmax_val,
                                                                                int64_t* __restrict__ argmax_idx) {
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int FATIAS = K / 512;
    static_assert(K % 512 == 0, "OCULTO must be a multiple of 512");

    __shared__ int32_t lds_chave[4];
    __shared__ uint32_t lds_indice[4];
    __shared__ float lds_valor[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t faixa_cauda = blockIdx.x;
    const uint32_t v = blockIdx.y;
    const uint32_t faixa = uint32_t(banco.partes_comuns) + faixa_cauda;
    const uint32_t pos_out = v * uint32_t(banco.partes_podadas) + faixa;

    const int8_t* w = reinterpret_cast<const int8_t*>(banco.vagas[v].cabeca_cauda_peso);
    const float* esc = banco.vagas[v].cabeca_cauda_escala;
    const int32_t* mapa = banco.vagas[v].cabeca_cauda_mapa;
    const uint4* px = reinterpret_cast<const uint4*>(x + size_t(v) * K) + 2u * lane;

    int32_t chave = INT32_MIN;
    uint32_t indice = UINT32_MAX;
    float valor = -INFINITY;

#pragma unroll 1
    for (uint32_t col = faixa_cauda + onda * gridDim.x; col < uint32_t(n_cauda); col += 4u * gridDim.x) {
        if (cauda_repetida(mapa, col)) break;
        const f3_gdn::v4i32* ptr_w = reinterpret_cast<const f3_gdn::v4i32*>(w + size_t(col) * K) + lane;
        f3_gdn::v4i32 w_prox = f3_gdn::carregar_peso<true>(ptr_w);
        float acc = 0.0f;
#pragma unroll 1
        for (int fi = 0; fi < FATIAS; ++fi) {
            const f3_gdn::v4i32 wv = w_prox;
            if (fi + 1 < FATIAS) w_prox = f3_gdn::carregar_peso<true>(ptr_w + (fi + 1) * 32);
            const uint4 a = px[fi * 64];
            const uint4 b = px[fi * 64 + 1];
            float xf[16];
            f3_qsahc::bf16x8_para_f32(a, xf);
            f3_qsahc::bf16x8_para_f32(b, xf + 8);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float wf = float(int32_t(uint32_t(wv[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                acc = __builtin_fmaf(wf, xf[j], acc);
            }
        }
        const float s = f3_qsahc::soma_wave32(acc);
        if (lane == 0u) {
            const float val = s * esc[col];
            const int32_t kv = u6_chave(val);
            if (u6_melhor(kv, col, chave, indice)) {
                chave = kv;
                indice = col;
                valor = val;
            }
        }
    }

    if (lane == 0u) {
        lds_chave[onda] = chave;
        lds_indice[onda] = indice;
        lds_valor[onda] = valor;
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t bc = lds_chave[0];
        uint32_t bi = lds_indice[0];
        float bv = lds_valor[0];
#pragma unroll
        for (uint32_t i = 1u; i < 4u; ++i) {
            if (u6_melhor(lds_chave[i], lds_indice[i], bc, bi)) {
                bc = lds_chave[i];
                bi = lds_indice[i];
                bv = lds_valor[i];
            }
        }
        argmax_val[pos_out] = bv;
        argmax_idx[pos_out] = (bi != UINT32_MAX) ? int64_t(mapa[bi]) : 0;
    }
}

// ===== Kernels WMMA 16×16×16 BF16→FP32 seletivos do Draft MTP (vencedores medidos: fc_hid M>=8 e HC) =====

/**
 * Projeção densa W8A16 do draft com Split-K S = 4 intra-bloco (`fc_hidden` K = 2560 com M ∈ 8..16).
 *
 * @tparam M quantidade de linhas simultâneas (1..16)
 * @tparam K largura da entrada (múltiplo de 256)
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [M][K]
 * @param N linhas de saída (2560 -> 160 blocos = 4 blocos/CU exatos)
 * @param saida destino FP32 [M][N]
 * @return void
 * @llmdoc Grid (ceil(N/16)) × 128 (4 waves = Split-K S = 4). Zero LDS de ativação e zero barreiras no laço K: antecipa
 *   pesos e fragmentos A da fatia f+1 diretamente do L1/L2 e usa apenas 3·M_PARES·32 floats na LDS para a redução final.
 */
template <int M, int K>
__global__ void __launch_bounds__(128) draft_densa_w8a16_wmma_splitk4_m16(const int8_t* __restrict__ W,
                                                                          const float* __restrict__ escala,
                                                                          const uint16_t* __restrict__ x,
                                                                          int N,
                                                                          float* __restrict__ saida) {
    static_assert(M >= 1 && M <= 16 && K % 256 == 0, "draft_densa_w8a16_wmma_splitk4_m16: M in 1..16 and K multiple of 256");
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int KT = 256;
    constexpr int NFATIAS = K / KT;

    __shared__ float red[3 * M_PARES * 32];

    const int lane = int(threadIdx.x & 31u);
    const int onda = int(threadIdx.x >> 5);
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const int n0 = int(blockIdx.x) * 16;
    const int n_clamp = min(n0 + l16, N - 1);
    const int8_t* pl = W + size_t(n_clamp) * leiaute_densas::passo_linha_int8(K) + onda * 64 + 32 * metade;
    const uint16_t* pa = x + size_t(m_linha) * K + onda * 64;

    f3_gdn::v4i32 m0 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 0);
    f3_gdn::v4i32 m1 = f3_gdn::carregar_peso<false>(reinterpret_cast<const f3_gdn::v4i32*>(pl) + 1);
    f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + 0);
    f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + 16);
    f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + 32);
    f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + 48);

    f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int f = 0; f < NFATIAS; ++f) {
        const f3_gdn::v4i32 c0 = m0;
        const f3_gdn::v4i32 c1 = m1;
        const f3_gdn::v16i16 b0 = a0;
        const f3_gdn::v16i16 b1 = a1;
        const f3_gdn::v16i16 b2 = a2;
        const f3_gdn::v16i16 b3 = a3;
        if (f + 1 < NFATIAS) {
            const int kf = (f + 1) * KT;
            const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + kf);
            m0 = f3_gdn::carregar_peso<false>(p64 + 0);
            m1 = f3_gdn::carregar_peso<false>(p64 + 1);
            a0 = f3_gdn::ler_fragmento(pa + kf + 0);
            a1 = f3_gdn::ler_fragmento(pa + kf + 16);
            a2 = f3_gdn::ler_fragmento(pa + kf + 32);
            a3 = f3_gdn::ler_fragmento(pa + kf + 48);
        }
        f3_gdn::v4i32 o0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o0[i] = __builtin_amdgcn_permlanex16(c0[i], c0[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
        f3_gdn::v4i32 o1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o1[i] = __builtin_amdgcn_permlanex16(c1[i], c1[i], 0x76543210u, 0xfedcba98u, false, false);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
    }

    if (onda > 0) {
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) red[((onda - 1) * M_PARES + i) * 32 + lane] = acc[i];
    }
    __syncthreads();

    if (onda == 0) {
        const int n = n0 + l16;
        if (n >= N) return;
        const float e = escala[n];
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            float s = acc[i];
            s += red[(0 * M_PARES + i) * 32 + lane];
            s += red[(1 * M_PARES + i) * 32 + lane];
            s += red[(2 * M_PARES + i) * 32 + lane];
            const int m = 2 * i + metade;
            if (m < M) saida[size_t(m) * N + n] = s * e;
        }
    }
}

/**
 * Projeção HC_down do draft (324 × 10240 ou 320 × 10240) por WMMA 16×16×16 com Split-K S = 8 intra-bloco (M ∈ 1..12).
 *
 * @tparam M quantidade de linhas simultâneas (1..12)
 * @param W peso INT8 [N][10240]
 * @param escala escala FP32 [N]
 * @param x ativação BF16 [M][10240] (hc_norm)
 * @param N linhas de saída (324 ou 320)
 * @param saida_inject destino FP32 [M][4] (nulo no hc_final)
 * @param saida_silu destino BF16 [M][320] (hc_silu)
 * @return void
 * @llmdoc Grid (ceil(N/16)) × 256 (8 waves = S = 8). Corpo em corpo_hc_baixo_wmma_s8_m16 de densas_hc_m16.h (o mesmo do
 *   verify): sem LDS de ativação nem barreira por fatia, fatia seguinte pedida antes dos WMMA, redução fixa 0..7.
 */
template <int M>
__global__ void __launch_bounds__(256) draft_hc_baixo_wmma_s8_m16(const int8_t* __restrict__ W,
                                                                  const float* __restrict__ escala,
                                                                  const uint16_t* __restrict__ x,
                                                                  int N,
                                                                  float* __restrict__ saida_inject,
                                                                  uint16_t* __restrict__ saida_silu) {
    static_assert(M >= 1 && M <= 12, "draft_hc_baixo_wmma_s8_m16: M in 1..12");
    corpo_hc_baixo_wmma_s8_m16<M>(W, escala, x, N, saida_inject, saida_silu);
}

/**
 * Projeção HC_up + mistura dos 4 ramos do draft (10240 × 320) por WMMA 16×16×16 com K = 320 inteiro na LDS (M ∈ 1..12).
 *
 * @tparam M quantidade de linhas simultâneas (1..12)
 * @param W peso INT8 [10240][320]
 * @param escala escala FP32 [10240]
 * @param x ativação BF16 [M][320] (hc_silu)
 * @param normado entrada BF16 [M][10240] (hc_norm)
 * @param misturado saída BF16 [M][2560] (hc_mix)
 * @return void
 * @llmdoc Grid (80) × 256 (8 waves × 16 linhas = 32 dims/bloco). Corpo em corpo_hc_cima_wmma_m16 de densas_hc_m16.h (o
 *   mesmo do verify): pesos, escala e normado pedidos antes da única barreira da LDS.
 */
template <int M>
__global__ void __launch_bounds__(256) draft_hc_cima_wmma_m16(const int8_t* __restrict__ W,
                                                              const float* __restrict__ escala,
                                                              const uint16_t* __restrict__ x,
                                                              const uint16_t* __restrict__ normado,
                                                              uint16_t* __restrict__ misturado) {
    static_assert(M >= 1 && M <= 12, "draft_hc_cima_wmma_m16: M in 1..12");
    const CodigoAquecido<2> codigo;
    corpo_hc_cima_wmma_m16<M>(W, escala, x, normado, misturado);
    codigo.soltar();
}

/**
 * Redução final de argmax sobre todas as faixas da cabeça podada gravando global.draft.d{1,2,3} de cada vaga (δ = 0).
 *
 * @tparam V número de vagas (1..4)
 * @tparam PASSO índice do passo de draft (0, 1 ou 2)
 * @param banco ponteiros das vagas
 * @param argmax_val valores parciais F32 [V][partes_podadas]
 * @param argmax_idx IDs originais parciais I64 [V][partes_podadas]
 * @return void
 * @llmdoc Grid (V) × 128. Usa a ordem total estrita u6_chave/u6_melhor (δ = 0 idêntico ao CORPO 63).
 */
template <int V, int PASSO>
__global__ void __launch_bounds__(128) draft_argmax_final_lote_m16(BancoVagasDraftM16<V> banco,
                                                                   const float* __restrict__ argmax_val,
                                                                   const int64_t* __restrict__ argmax_idx) {
    __shared__ int32_t lds_chave[4];
    __shared__ uint32_t lds_indice[4];
    __shared__ float lds_valor[4];

    const uint32_t v = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint32_t partes = uint32_t(banco.partes_podadas);
    const float* vals = argmax_val + uint64_t(v) * partes;
    const int64_t* idxs = argmax_idx + uint64_t(v) * partes;

    int32_t chave = INT32_MIN;
    uint32_t indice = UINT32_MAX;
    float valor = -INFINITY;
    for (uint32_t i = tid; i < partes; i += 128u) {
        const float x = vals[i];
        const uint32_t id = uint32_t(idxs[i]);
        const int32_t k = u6_chave(x);
        if (u6_melhor(k, id, chave, indice)) {
            chave = k;
            indice = id;
            valor = x;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        const int32_t ok = __shfl_down(chave, d, 32);
        const uint32_t oi = __shfl_down(indice, d, 32);
        const float ov = __shfl_down(valor, d, 32);
        if (lane + uint32_t(d) < 32u && u6_melhor(ok, oi, chave, indice)) {
            chave = ok;
            indice = oi;
            valor = ov;
        }
    }
    if (lane == 0u) {
        lds_chave[onda] = chave;
        lds_indice[onda] = indice;
        lds_valor[onda] = valor;
    }
    __syncthreads();
    if (tid == 0u) {
        int32_t bc = lds_chave[0];
        uint32_t bi = lds_indice[0];
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (u6_melhor(lds_chave[w], lds_indice[w], bc, bi)) {
                bc = lds_chave[w];
                bi = lds_indice[w];
            }
        }
        banco.vagas[v].draft_saida[PASSO][0] = int32_t(bi);
    }
}

// ===== 6) Publicação do histórico da convolução PLE (publicar-m4, δ = 0) =====

/**
 * Ponteiros das V vagas para publicação do histórico BF16 [10240][9] da convolução PLE.
 *
 * @tparam V número de vagas do conjunto (1..4)
 */
template <int V>
struct BancoVagasPublicarM16 {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "BancoVagasPublicarM16: V in 1..4");
    const float* conv_entrada[V];   ///< L01.ple.conv.entrada F32 [4][10240]
    uint16_t* ple_conv_state[V];    ///< L01.ple.ple_conv_state BF16 [10240][9]
    const int32_t* num_bonus[V];    ///< mtp.num_bonus I32 [1]
    const uint32_t* anulado = nullptr;  ///< diferente de zero: o passo não vale e não publica; nulo = sempre vale
};

/**
 * Desloca a janela histórica de 9 elementos BF16 de um canal PLE e anexa P ∈ {1..4} novos valores RNE (δ = 0).
 *
 * @tparam P quantidade de tokens aceitos (1 + mtp.num_bonus)
 * @param hist destino/origem BF16 [9] do canal
 * @param x origem F32 do canal (passo HC_LARGURA = 10240 entre tokens)
 * @return void
 * @llmdoc Mesma conta exata da publicação da PLE do alvo.
 */
template <uint32_t P>
__device__ __forceinline__ void publicar_ple_canal_m16(uint16_t* hist, const float* x) {
    constexpr uint64_t CANAIS = dimensoes_modelo::HC_LARGURA;
    uint16_t novo[PLE_JANELA_HIST];
#pragma unroll
    for (uint32_t k = 0u; k < uint32_t(PLE_JANELA_HIST) - P; ++k) novo[k] = hist[k + P];
#pragma unroll
    for (uint32_t j = 0u; j < P; ++j) novo[uint32_t(PLE_JANELA_HIST) - P + j] = f3_qsahc::f32_para_bf16(x[j * CANAIS]);
#pragma unroll
    for (uint32_t k = 0u; k < uint32_t(PLE_JANELA_HIST); ++k) hist[k] = novo[k];
}

/**
 * Publica o histórico da convolução PLE para as V vagas ativas em lançamento único (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros de conv_entrada, ple_conv_state e num_bonus de cada vaga, e a marca de passo anulado
 * @return void
 * @throws Não lança; __builtin_trap() sem publicar nada se o num_bonus da vaga estiver fora de 0..3.
 * @llmdoc Grid (40, V) × 256 (10240 canais por vaga). O contrato do num_bonus é 0 <= bonus < M, M = 4: hoje os dois escritores (a publicação
 *   com bônus do HOST e o verify) garantem 0..3, e um valor fora disso para a wave em vez de publicar 4 em silêncio.
 */
template <int V>
__global__ void __launch_bounds__(256) publicar_ple_lote_m16(BancoVagasPublicarM16<V> banco) {
    const uint32_t canal = blockIdx.x * 256u + threadIdx.x;
    if (canal >= uint32_t(dimensoes_modelo::HC_LARGURA)) return;
    if (banco.anulado && *banco.anulado) return;
    const uint32_t v = blockIdx.y;
    const uint32_t p = uint32_t(banco.num_bonus[v][0]) + 1u;
    uint16_t* h = banco.ple_conv_state[v] + uint64_t(canal) * uint32_t(PLE_JANELA_HIST);
    const float* x = banco.conv_entrada[v] + canal;
    if (p == 1u) publicar_ple_canal_m16<1u>(h, x);
    else if (p == 2u) publicar_ple_canal_m16<2u>(h, x);
    else if (p == 3u) publicar_ple_canal_m16<3u>(h, x);
    else if (p == 4u) publicar_ple_canal_m16<4u>(h, x);
    else __builtin_trap();
}

}  // namespace megakernel::lote_real_m16
