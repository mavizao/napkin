/**
 * Kernels dedicados HIP para verificação MTP adaptativa B1 (V = 1, T = 8 -> âncora + 7 propostas, δ = 0 puro).
 *
 * Responsabilidades:
 * - executar PLE conv+residual T = 8, recorrência GDN ReplaySSM T = 8 (anel 16 com preservação segura da cauda
 *   u = 5..7 para publicação pós-verify), cadeia QSA T = 8 na mesma vaga (máximo reuso L2), argmax + verificação MTP
 *   até 7 bônus e publicação variável de PLE (1..8) + cauda do anel GDN (quando comprometidos >= 6);
 * - reutilizar integralmente os kernels M = 8 (V = 2, VALU sem LDS/NT, triagem 2-planos e roteador fundido δ = 0) já
 *   compilados de densas_hc_m16.h, recorrencias_m16.h, moe_m16.h e cabeca_triagem_m16.h para projeções densas, HC,
 *   indexador QSA, MoE e cabeça lm_head.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Compila exclusivamente na DLL, fora do persistente.hsaco (0 impacto na pilha de 548 B).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "memoria_m16.h"
#include "densas_hc_m16.h"
#include "recorrencias_m16.h"
#include "moe_m16.h"
#include "cabeca_triagem_m16.h"
#include "draft_m16.h"
#include "../amostragem_estocastica_m16.h"

namespace megakernel::lote_real_m16 {

/** Quantidade de tokens verificados no modo adaptativo B1 (âncora + 7 propostas). */
inline constexpr int ADAPT_T8 = 8;
/** Quantidade de tokens na cauda do anel GDN salvos fora do anel de 8 até a publicação (u = 5, 6, 7). */
inline constexpr int ADAPT_GDN_CAUDA_U = 3;

/** Entradas por passo do verify adaptativo B1 (T = 8), gravadas no device antes do hipGraphLaunch. */
struct EntradasVerifyAdaptativoB1 {
    int32_t tokens[ADAPT_T8];                   ///< âncora + 7 propostas
    int32_t comprimentos[ADAPT_T8];             ///< posicao + 0..7
    int32_t engram_slots[ADAPT_T8 * 16];        ///< 8 × 16 slots Engram resolvidos
    int32_t gdn_controle[CAMADAS_GDN][4];       ///< {ini, w, modo, p} para cada uma das 36 camadas GDN
    int32_t limite_n;                           ///< máximo de tokens a comprometer neste passo (1..8)
};

/** Saídas do verify adaptativo B1 (T = 8), lidas de volta ao HOST após a conclusão do grafo. */
struct SaidasVerifyAdaptativoB1 {
    int32_t argmax[ADAPT_T8];                   ///< argmax guloso das 8 posições
    int32_t mtp_tokens[ADAPT_T8];               ///< tokens aceitos (ou -1 após a primeira rejeição)
    int32_t num_bonus;                          ///< 0..7 drafts aceitos
    int32_t comprometidos;                      ///< min(num_bonus + 1, limite_n) em 1..8
};

/** Descritor imutável do verify adaptativo B1 (V = 1, T = 8) passado por valor aos kernels capturados no grafo. */
struct BancoAdaptativoB1 {
    PonteirosVagaVerifyM16 vaga;                ///< caches KV/GDN/PLE da vaga
    const uint8_t* nivel_quente;                ///< global.engram.nivel_quente FP8
    float escala_engram;                        ///< global.engram.escala F32
    int32_t cap_gdn;                            ///< CAP ReplaySSM (16)
    int32_t grupos_max_qsa;                     ///< contexto / 4
    const EntradasVerifyAdaptativoB1* ent;      ///< buffer device de entradas do passo
    SaidasVerifyAdaptativoB1* sai;              ///< buffer device de saídas do passo
    float* ple_conv_entrada_t8;                 ///< buffer device dedicado F32 [8][10240]
    float* hyper_input_t8;                      ///< buffer device dedicado F32 [8][10240]
    float* gdn_cauda_anel;                      ///< buffer device dedicado F32 [36][3][10240] (u = 5, 6, 7)
    float mscale_yarn = 1.0f;                   ///< fator atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
};

/**
 * Convolução dilatada M = 8 da PLE (somente leitura no histórico) fundida com PLE_RESIDUAL a16 (δ = 0).
 *
 * @param banco descritor da vaga e buffers dedicados T = 8
 * @param peso_conv L01.ple.conv1d BF16 [10240][4]
 * @param residuo_ent resíduo HC antes da PLE F32 [8][10240]
 * @param ple_gated saída do gate PLE F32 [8][10240]
 * @param residuo_sai resíduo HC após a PLE F32 [8][10240]
 * @return void
 * @llmdoc Grid (40) × 256. Mesma aritmética de ple_conv_residual_lote_m16 estendida para T = 8 tokens consecutivos.
 */
__global__ void __launch_bounds__(256) ple_conv_residual_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                       const uint16_t* __restrict__ peso_conv,
                                                                       const float* __restrict__ residuo_ent,
                                                                       const float* __restrict__ ple_gated,
                                                                       float* __restrict__ residuo_sai) {
    constexpr uint32_t CANAIS = uint32_t(dimensoes_modelo::HC_LARGURA);
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= CANAIS) return;
    const uint16_t* hi = banco.vaga.ple_conv_estado + uint64_t(ch) * PLE_JANELA_HIST;
    const float* x = banco.ple_conv_entrada_t8 + ch;
    const uint2 w = reinterpret_cast<const uint2*>(peso_conv)[ch];
    const float w0 = f3_qsahc::bf16_para_f32(w.x & 0xffffu);
    const float w1 = f3_qsahc::bf16_para_f32(w.x >> 16);
    const float w2 = f3_qsahc::bf16_para_f32(w.y & 0xffffu);
    const float w3 = f3_qsahc::bf16_para_f32(w.y >> 16);

    uint32_t e[PLE_JANELA_HIST + ADAPT_T8];
    float xv[ADAPT_T8];
#pragma unroll
    for (int k = 0; k < PLE_JANELA_HIST; ++k) e[k] = hi[k];
#pragma unroll
    for (int j = 0; j < ADAPT_T8; ++j) {
        xv[j] = x[uint64_t(j) * CANAIS];
        e[PLE_JANELA_HIST + j] = uint32_t(f3_qsahc::f32_para_bf16(xv[j]));
    }
#pragma unroll
    for (int j = 0; j < ADAPT_T8; ++j) {
        float soma = 0.0f;
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(e[j]), w0));
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(e[j + 3]), w1));
        soma = ple_soma(soma, ple_mul(f3_qsahc::bf16_para_f32(e[j + 6]), w2));
        soma = ple_soma(soma, ple_mul(xv[j], w3));
        const float cy = ple_div(soma, ple_soma(1.0f, exp2f(ple_mul(-soma, PLE_LOG2E))));
        const uint64_t pos = uint64_t(j) * CANAIS + ch;
        residuo_sai[pos] = ple_rne_f32(ple_soma(residuo_ent[pos], ple_soma(ple_gated[pos], cy)));
    }
}

/**
 * CONV-QK da GDN para T = 8 (V = 1, δ = 0): atualiza kreg para u = 0..7, grava u = 0..4 no anel de 8 sem sobrescrever
 * hist[0..2] e guarda u = 5..7 em gdn_cauda_anel para publicação pós-verify quando comprometidos >= 6.
 *
 * @param banco descritor da vaga e buffers dedicados T = 8
 * @param camada_gdn índice compacto da camada GDN (0..35)
 * @param proj saída in_proj F32 [8][16480]
 * @param peso_conv L<LL>.gdn.conv_w F32 [10240][4]
 * @param qk_saida scratch F32 [16][8][256] (cabe em arena_.gdn_qk)
 * @return void
 * @llmdoc Grid (16) × 128. Preserva exatamente hist[0..2] no anel de 8 para qualquer comprometidos ∈ 1..5.
 */
__global__ void __launch_bounds__(128) gdn_conv_qk_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                 int camada_gdn,
                                                                 const float* __restrict__ proj,
                                                                 const float* __restrict__ peso_conv,
                                                                 float* __restrict__ qk_saida) {
    const int kh = int(blockIdx.x);
    const int j = int(threadIdx.x);
    const int cap = banco.cap_gdn;
    const int32_t* cv = banco.ent->gdn_controle[camada_gdn];
    const int ini = cv[0], w = cv[1], p = cv[3];

    const int canal[2] = {kh * 128 + j, dimensoes_modelo::GDN_DIM_QK + kh * 128 + j};
    float* anel[2] = {banco.vaga.gdn_anel[camada_gdn] + size_t(canal[0]) * GDN_ANEL,
                      banco.vaga.gdn_anel[camada_gdn] + size_t(canal[1]) * GDN_ANEL};
    float* kreg = banco.vaga.gdn_kreg[camada_gdn] + size_t(kh) * cap * 128;
    float* qk = qk_saida + size_t(kh) * ADAPT_T8 * 256;
    float* cauda = banco.gdn_cauda_anel + size_t(camada_gdn) * ADAPT_GDN_CAUDA_U * dimensoes_modelo::GDN_CANAIS_CONV;

    float hist[2][3], wc[2][4];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int i = 0; i < 3; ++i) hist[q][i] = anel[q][(p + i) & (GDN_ANEL - 1)];
        const float4 w4 = *reinterpret_cast<const float4*>(peso_conv + size_t(canal[q]) * 4);
        wc[q][0] = w4.x;
        wc[q][1] = w4.y;
        wc[q][2] = w4.z;
        wc[q][3] = w4.w;
    }
#pragma unroll 1
    for (int u = 0; u < ADAPT_T8; ++u) {
        float val[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float x_novo = proj[size_t(u) * GDN_LINHAS_ENTRADA + canal[q]];
            val[q] = gdn_conv_m16(hist[q], wc[q], x_novo);
            if (u < 5) {
                anel[q][(p + 3 + u) & (GDN_ANEL - 1)] = x_novo;
            } else {
                cauda[size_t(u - 5) * dimensoes_modelo::GDN_CANAIS_CONV + canal[q]] = x_novo;
            }
        }
        qk[u * 256 + j] = val[0];
        qk[u * 256 + 128 + j] = val[1];
        kreg[((ini + w + u) % cap) * 128 + j] = val[1];
    }
}

/** Rascunho LDS da tarefa COLUNAS da GDN para T = 8 (22,8 KiB LDS -> >= 2 blocos/CU). */
struct GdnColunasLDSAdaptT8 {
    float parcial_kv[4][32];
    float parcial_o[4][32];
    float k_reg[16][128];
    float erro_reg[16][32];
    float decai_reg[16];
    float q_tok[ADAPT_T8][128];
    float k_tok[ADAPT_T8][128];
    float red_tok[ADAPT_T8][8];
    float v_tok[ADAPT_T8][32];
    float a_tok[ADAPT_T8][32];
    float b_tok[ADAPT_T8][32];
};

/**
 * COLUNAS da GDN para T = 8 (V = 1, δ = 0): regra delta ReplaySSM sobre 8 tokens consecutivos com anel 16.
 *
 * @param banco descritor da vaga e buffers dedicados T = 8
 * @param camada_gdn índice compacto da camada GDN (0..35)
 * @param proj saída in_proj F32 [8][16480]
 * @param peso_conv L<LL>.gdn.conv_w F32 [10240][4]
 * @param a_log_peso L<LL>.gdn.a_log F32 [48]
 * @param dt_bias_peso L<LL>.gdn.dt_bias F32 [48]
 * @param qk_ent entrada F32 [16][8][256]
 * @param parcial_sai saída F32 [48][4][8][33] (cabe em arena_.gdn_parcial)
 * @return void
 * @llmdoc Grid (192) × 128. Mesma ordem exata FP32 de gdn_colunas_lote_m16; grava u = 0..4 no anel de 8 e u = 5..7
 *   em gdn_cauda_anel para publicação pós-verify (preserva hist[0..2] intacto para comprometidos ∈ 1..5).
 */
__global__ void __launch_bounds__(128) gdn_colunas_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                 int camada_gdn,
                                                                 const float* __restrict__ proj,
                                                                 const float* __restrict__ peso_conv,
                                                                 const float* __restrict__ a_log_peso,
                                                                 const float* __restrict__ dt_bias_peso,
                                                                 const float* __restrict__ qk_ent,
                                                                 float* __restrict__ parcial_sai) {
    using namespace ::f3_gdn;
    __shared__ GdnColunasLDSAdaptT8 lds;
    const int hg = int(blockIdx.x);
    const int h = hg >> 2;
    const int g = hg & 3;
    const int tid = int(threadIdx.x);
    const int l = tid & 31;
    const int parte = tid >> 5;
    const int j = 32 * g + l;
    const int cap = banco.cap_gdn;
    const int32_t* cv = banco.ent->gdn_controle[camada_gdn];
    const int ini = cv[0], w = cv[1], modo = cv[2], p = cv[3];

    const int kh = h / dimensoes_modelo::GDN_V_POR_QK;
    const float* qk = qk_ent + size_t(kh) * ADAPT_T8 * 256;
    const float* kreg = banco.vaga.gdn_kreg[camada_gdn] + size_t(kh) * cap * 128;
    const size_t rg = size_t(h) * 4 + g;
    float* ckpt = banco.vaga.gdn_ckpt[camada_gdn] + rg * 128 * 32 + size_t(parte * 32) * 32 + l;
    float* ereg = banco.vaga.gdn_erro[camada_gdn] + rg * cap * 32;
    float* dreg = banco.vaga.gdn_decai[camada_gdn] + rg * cap;
    float* parcial = parcial_sai + rg * ADAPT_T8 * GDN_PARCIAL_GRUPO;

    const int canal_v = 2 * DK + h * DIM + j;
    float* anel = banco.vaga.gdn_anel[camada_gdn] + size_t(canal_v) * GDN_ANEL;
    float* cauda = banco.gdn_cauda_anel + size_t(camada_gdn) * ADAPT_GDN_CAUDA_U * dimensoes_modelo::GDN_CANAIS_CONV;

    float hist[3], wc[4];
#pragma unroll
    for (int i = 0; i < 3; ++i) hist[i] = anel[(p + i) & (GDN_ANEL - 1)];
    {
        const float4 w4 = *reinterpret_cast<const float4*>(peso_conv + size_t(canal_v) * 4);
        wc[0] = w4.x;
        wc[1] = w4.y;
        wc[2] = w4.z;
        wc[3] = w4.w;
    }

    float k_reg_l[16], erro_reg_l[4];
#pragma unroll
    for (int r = 0; r < 16; ++r) k_reg_l[r] = kreg[gdn_pos_m16(ini, r < w ? r : 0, cap) * 128 + tid];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int idx = tid + 128 * m;
        const int r = idx >> 5;
        erro_reg_l[m] = ereg[gdn_pos_m16(ini, r < w ? r : 0, cap) * 32 + (idx & 31)];
    }
    const float decai_reg_l = dreg[gdn_pos_m16(ini, tid < w ? tid : 0, cap)];

    // Cada wave (parte = 0..3) carrega 2 tokens: u0 = parte e u1 = parte + 4.
    const int u0 = parte;
    const int u1 = parte + 4;
    const float* pw0 = proj + size_t(u0) * GDN_LINHAS_ENTRADA;
    const float* pw1 = proj + size_t(u1) * GDN_LINHAS_ENTRADA;
    const float v_ent0 = pw0[canal_v], a_ent0 = pw0[GDN_LINHA_A + h], b_ent0 = pw0[GDN_LINHA_B + h];
    const float v_ent1 = pw1[canal_v], a_ent1 = pw1[GDN_LINHA_A + h], b_ent1 = pw1[GDN_LINHA_B + h];

    float q_tok_l[ADAPT_T8], k_tok_l[ADAPT_T8];
#pragma unroll
    for (int u = 0; u < ADAPT_T8; ++u) {
        q_tok_l[u] = qk[u * 256 + tid];
        k_tok_l[u] = qk[u * 256 + 128 + tid];
    }
    const float a_log = a_log_peso[h];
    const float dtb = dt_bias_peso[h];

    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = ckpt[i * 32];

#pragma unroll
    for (int r = 0; r < 16; ++r) lds.k_reg[r][tid] = k_reg_l[r];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int idx = tid + 128 * m;
        lds.erro_reg[idx >> 5][idx & 31] = erro_reg_l[m];
    }
    if (tid < 16) lds.decai_reg[tid] = decai_reg_l;
    lds.v_tok[u0][l] = v_ent0;
    lds.a_tok[u0][l] = a_ent0;
    lds.b_tok[u0][l] = b_ent0;
    lds.v_tok[u1][l] = v_ent1;
    lds.a_tok[u1][l] = a_ent1;
    lds.b_tok[u1][l] = b_ent1;

#pragma unroll
    for (int u = 0; u < ADAPT_T8; ++u) {
        lds.q_tok[u][tid] = q_tok_l[u];
        lds.k_tok[u][tid] = k_tok_l[u];
        const float sq = somar_onda(gdn_quadrado_m16(q_tok_l[u]));
        const float sk = somar_onda(gdn_quadrado_m16(k_tok_l[u]));
        if (!l) {
            lds.red_tok[u][2 * parte] = sq;
            lds.red_tok[u][2 * parte + 1] = sk;
        }
    }
    // u0 = 0..3 -> anel; u1 = 4 -> anel, u1 = 5..7 -> gdn_cauda_anel.
    anel[(p + 3 + u0) & (GDN_ANEL - 1)] = v_ent0;
    if (u1 == 4) {
        anel[(p + 3 + 4) & (GDN_ANEL - 1)] = v_ent1;
    } else {
        cauda[size_t(u1 - 5) * dimensoes_modelo::GDN_CANAIS_CONV + canal_v] = v_ent1;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

#pragma unroll 1
    for (int r = 0; r < w; ++r) {
        const float decai = lds.decai_reg[r];
        const float erro = lds.erro_reg[r][l];
        const float* k = lds.k_reg[r] + parte * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            S[i] *= decai;
            S[i] = __builtin_fmaf(k[i], erro, S[i]);
        }
    }
    if (modo == 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) ckpt[i * 32] = S[i];
    }

    const float decaimento_base = -__expf(a_log);
#pragma unroll 1
    for (int u = 0; u < ADAPT_T8; ++u) {
        const float vv = gdn_conv_m16(hist, wc, lds.v_tok[u][l]);
        float2 n2 = {0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            n2.x += lds.red_tok[u][2 * i];
            n2.y += lds.red_tok[u][2 * i + 1];
        }
        const float escala_q = 0.08838834764831845f / sqrtf(n2.x + 1e-6f);
        const float escala_k = 1.f / sqrtf(n2.y + 1e-6f);
        const float gg = decaimento_base * softplus(lds.a_tok[u][l] + dtb);
        const float beta = sigmoide(lds.b_tok[u][l]);
        const float decai = __expf(gg);
        const float* kf = lds.k_tok[u] + parte * 32;
        const float* qf = lds.q_tok[u] + parte * 32;
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            S[i] *= decai;
            kv = __builtin_fmaf(S[i], kf[i], kv);
        }
        lds.parcial_kv[parte][l] = kv;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        kv = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv += lds.parcial_kv[i][l];
        const float erro_k = (vv - kv * escala_k) * beta * escala_k;
        if (!parte) {
            const int pos = (ini + w + u) % cap;
            ereg[pos * 32 + l] = erro_k;
            if (!l) dreg[pos] = decai;
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            S[i] = __builtin_fmaf(kf[i], erro_k, S[i]);
            o = __builtin_fmaf(S[i], qf[i], o);
        }
        lds.parcial_o[parte][l] = o;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += lds.parcial_o[i][l];
        o *= escala_q;
        if (!parte) {
            const float s = somar_onda(gdn_quadrado_m16(o));
            parcial[u * GDN_PARCIAL_GRUPO + l] = o;
            if (!l) parcial[u * GDN_PARCIAL_GRUPO + 32] = s;
        }
    }
}

/**
 * PORTA da GDN para T = 8 (V = 1, δ = 0): norma RMS por cabeça + sigmoid(z) -> BF16 [8][6144].
 *
 * @param parcial_ent parcial F32 [48][4][8][33]
 * @param proj saída in_proj F32 [8][16480]
 * @param normw_peso L<LL>.gdn.norma F32 [128]
 * @param saida destino BF16 [8][6144]
 * @return void
 * @llmdoc Grid (48) × 128. Os 32 lanes da wave mapeiam exatamente 4 grupos × 8 tokens (l & 3 = grupo, l >> 2 = token).
 */
__global__ void __launch_bounds__(128) gdn_porta_adaptativo_b1(const float* __restrict__ parcial_ent,
                                                               const float* __restrict__ proj,
                                                               const float* __restrict__ normw_peso,
                                                               uint16_t* __restrict__ saida) {
    using namespace ::f3_gdn;
    const int h = int(blockIdx.x);
    const int j = int(threadIdx.x);
    const int g = j >> 5;
    const int l = j & 31;
    const float eps = 1e-6f;
    const float* parcial = parcial_ent + size_t(h) * 4 * ADAPT_T8 * GDN_PARCIAL_GRUPO;
    const float normw = normw_peso[j];
    uint16_t* y = saida + h * DIM + j;

    // 32 lanes = 4 grupos × 8 tokens: lane (4*u + q) lê a soma do grupo q no token u.
    const float soma = parcial[((l & 3) * ADAPT_T8 + (l >> 2)) * GDN_PARCIAL_GRUPO + 32];
    float o_tok[ADAPT_T8], z_tok[ADAPT_T8];
#pragma unroll
    for (int u = 0; u < ADAPT_T8; ++u) {
        o_tok[u] = parcial[(g * ADAPT_T8 + u) * GDN_PARCIAL_GRUPO + l];
        z_tok[u] = proj[size_t(u) * GDN_LINHAS_ENTRADA + GDN_LINHA_Z + h * DIM + j];
    }
#pragma unroll 1
    for (int u = 0; u < ADAPT_T8; ++u) {
        float media = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) media += __shfl(soma, 4 * u + q, 32);
        media *= 1.f / DIM;
        const float val = o_tok[0] * rsqrtf(media + eps) * normw * sigmoide(z_tok[0]);
        y[size_t(u) * dimensoes_modelo::GDN_DIM_V] = f32_para_bf16(val);
#pragma unroll
        for (int z = 0; z + 1 < ADAPT_T8; ++z) {
            o_tok[z] = o_tok[z + 1];
            z_tok[z] = z_tok[z + 1];
        }
    }
}

/**
 * Preparação QSA para T = 8 tokens consecutivos da mesma vaga (δ = 0, compressão intra-bloco sem corrida).
 *
 * @param banco descritor da vaga e entradas T = 8
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param pesos_base pesos imutáveis da preparação QSA
 * @param qsa_entrada entrada F32 [8][13952]
 * @param qsa_q destino Q BF16 [8][6144]
 * @param qsa_iq destino IQ F32 [8][512]
 * @return void
 * @llmdoc Grid (33, 8) × 32. Com passo_tabela = 0, preparar_item_QSA_lote lê o raw intra-bloco de p.entrada (0..m-1).
 */
__global__ void __launch_bounds__(32) qsa_preparar_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                 int camada_qsa,
                                                                 f3_qsahc::ParamPreparar pesos_base,
                                                                 const float* __restrict__ qsa_entrada,
                                                                 uint16_t* __restrict__ qsa_q,
                                                                 float* __restrict__ qsa_iq) {
    const int item = int(blockIdx.x);
    const int m = int(blockIdx.y);
    f3_qsahc::ParamPreparar p = pesos_base;
    p.entrada = qsa_entrada;
    p.comprimentos = banco.ent->comprimentos;
    p.tabela = banco.vaga.qsa_tabela;
    p.passo_tabela = 0;
    p.cache_k = banco.vaga.qsa_k_cache[camada_qsa];
    p.cache_v = banco.vaga.qsa_v_cache[camada_qsa];
    p.escala_k = banco.vaga.qsa_k_escala[camada_qsa];
    p.escala_v = banco.vaga.qsa_v_escala[camada_qsa];
    p.mscale_yarn = banco.mscale_yarn;
    p.cache_raw = banco.vaga.qsa_raw_cache[camada_qsa];
    p.cache_comp = banco.vaga.qsa_comp_cache[camada_qsa];
    p.q = qsa_q;
    p.iq = qsa_iq;
    p.deslocamento_rope = 0;
    preparar_item_QSA_lote(p, item, m);
}

/**
 * Atenção parcial QSA para T = 8 tokens consecutivos da mesma vaga (δ = 0 em BF16, reuso máximo do KV cache em L2).
 *
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN
 * @param banco descritor da vaga
 * @param camada_qsa índice compacto da camada QSA (0..11)
 * @param qsa_q Q BF16 [8][6144]
 * @param qsa_ids ids I32 [8][2051]
 * @param qsa_contagem contagem I32 [8]
 * @param qsa_parc_o parciais O F32 [8][2][65][12][256]
 * @param qsa_parc_ml parciais ML F32 [8][2][65][12][2]
 * @return void
 * @llmdoc Grid (17, 2) × 128. Os 8 tokens consecutivos da vaga compartilham quase 100% das páginas KV no L2.
 */
template <bool KV_FP8 = false>
__global__ void __launch_bounds__(128, 1) qsa_atender_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                    int camada_qsa,
                                                                    const uint16_t* __restrict__ qsa_q,
                                                                    const int32_t* __restrict__ qsa_ids,
                                                                    const int32_t* __restrict__ qsa_contagem,
                                                                    float* __restrict__ qsa_parc_o,
                                                                    float* __restrict__ qsa_parc_ml) {
    namespace q3 = ::megakernel::f3_qsahc;
    __shared__ __attribute__((aligned(16))) uint16_t q_lds[q3::TILE][PASSO_Q_LDS_M16];

    const int pb = int(blockIdx.x) * q3::ONDAS_ATENCAO;
    const int g = int(blockIdx.y);
    const int onda = int(threadIdx.x >> 5);

    int max_tiles = 0;
#pragma unroll
    for (int t = 0; t < ADAPT_T8; ++t) {
        const int tt = (qsa_contagem[t] + q3::TILE - 1) / q3::TILE;
        if (tt > max_tiles) max_tiles = tt;
    }
    if (pb * QSA_TILES_POR_PARTE_VERIFY >= max_tiles) return;

    q3::ParamAtencao p{};
    p.q = qsa_q;
    p.cache_k = banco.vaga.qsa_k_cache[camada_qsa];
    p.cache_v = banco.vaga.qsa_v_cache[camada_qsa];
    p.escala_k = banco.vaga.qsa_k_escala[camada_qsa];
    p.escala_v = banco.vaga.qsa_v_escala[camada_qsa];
    p.tabela = banco.vaga.qsa_tabela;
    p.passo_tabela = 0;
    p.ids = qsa_ids;
    p.contagem = qsa_contagem;
    p.tiles_por_parte = QSA_TILES_POR_PARTE_VERIFY;
    p.partes = QSA_PARTES_VERIFY;
    p.parc_o = qsa_parc_o;
    p.parc_ml = qsa_parc_ml;

#pragma unroll 1
    for (int t = 0; t < ADAPT_T8; ++t) {
        const int tiles_t = (qsa_contagem[t] + q3::TILE - 1) / q3::TILE;
        if (pb * QSA_TILES_POR_PARTE_VERIFY >= tiles_t) continue;
        qsa_copiar_q_lote_m16(p, q_lds, g, t);
        __syncthreads();
        if (pb + onda < QSA_PARTES_VERIFY)
            qsa_atencao_onda_rajada<KV_FP8>(p, q_lds, pb + onda, g, t);
        __syncthreads();
    }
}

/**
 * Argmax + verificação MTP de T = 8 tokens (âncora + 7 propostas, δ = 0).
 *
 * @param banco descritor com ent->tokens, ent->limite_n e sai
 * @param parcial_val parciais FP32 [8][320]
 * @param parcial_idx parciais I64 [8][320]
 * @return void
 * @llmdoc Grid (1) × 256 (8 waves = 8 tokens). Grava argmax[8], mtp_tokens[8], num_bonus (0..7) e comprometidos (1..8).
 */
__global__ void __launch_bounds__(256) argmax_verificar_mtp_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                          const float* __restrict__ parcial_val,
                                                                          const int64_t* __restrict__ parcial_idx) {
    const uint32_t t = threadIdx.x >> 5;  // 0..7
    const uint32_t lane = threadIdx.x & 31u;
    __shared__ int32_t greedy_vaga[ADAPT_T8];

    int32_t chave = INT32_MIN;
    uint32_t indice = UINT32_MAX;
    for (uint32_t j = lane; j < uint32_t(CABECA_FAIXAS_P4); j += 32u) {
        const float x = parcial_val[size_t(t) * CABECA_FAIXAS_P4 + j];
        const uint32_t id = uint32_t(parcial_idx[size_t(t) * CABECA_FAIXAS_P4 + j]);
        const int32_t kv = u6_chave(x);
        if (u6_melhor(kv, id, chave, indice)) {
            chave = kv;
            indice = id;
        }
    }
    for (uint32_t d = 16u; d > 0u; d >>= 1) {
        const int32_t ok = __shfl_down(chave, int(d), 32);
        const uint32_t oi = __shfl_down(indice, int(d), 32);
        if (lane + d < 32u && u6_melhor(ok, oi, chave, indice)) {
            chave = ok;
            indice = oi;
        }
    }
    if (lane == 0u) {
        const int32_t coluna = u6_coluna_finita(chave, indice);
        banco.sai->argmax[t] = coluna;
        greedy_vaga[t] = coluna;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        const int32_t* entrada = banco.ent->tokens;
        int32_t* out = banco.sai->mtp_tokens;
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        for (uint32_t pos = 0u; pos + 1u < uint32_t(ADAPT_T8); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = greedy_vaga[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = greedy_vaga[ADAPT_T8 - 1u];
            ++bonus_idx;
        }
        out[ADAPT_T8 - 1u] = bonus;
        banco.sai->num_bonus = bonus_idx;
        int32_t comp = bonus_idx + 1;
        if (comp > banco.ent->limite_n) comp = banco.ent->limite_n;
        if (comp < 1) comp = 1;
        banco.sai->comprometidos = comp;
    }
}

/**
 * Grava argmax e verificação MTP de T = 8 tokens (âncora + 7 propostas) a partir da saída direta de cabeca_refino.
 *
 * @param banco descritor com ent->tokens, ent->limite_n e sai
 * @param saida resultados [8] produzidos por f3s::cabeca_refino<8, false>
 * @return void
 * @llmdoc Grid (1) × 32 (1 wave32). Mesma regra exata de argmax_verificar_mtp_adaptativo_b1 sem varrer 320 parciais.
 */
__global__ void __launch_bounds__(32) argmax_verificar_mtp_triagem_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const f3s::ResultadoCabeca* __restrict__ saida) {
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(ADAPT_T8)) {
        banco.sai->argmax[lane] = u6_coluna_finita(saida[lane].chave, saida[lane].id);
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.ent->tokens;
        int32_t* out = banco.sai->mtp_tokens;
        int32_t argm[ADAPT_T8];
        for (uint32_t p = 0u; p < uint32_t(ADAPT_T8); ++p) {
            argm[p] = u6_coluna_finita(saida[p].chave, saida[p].id);
        }
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        for (uint32_t pos = 0u; pos + 1u < uint32_t(ADAPT_T8); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = argm[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = argm[ADAPT_T8 - 1u];
            ++bonus_idx;
        }
        out[ADAPT_T8 - 1u] = bonus;
        banco.sai->num_bonus = bonus_idx;
        int32_t comp = bonus_idx + 1;
        if (comp > banco.ent->limite_n) comp = banco.ent->limite_n;
        if (comp < 1) comp = 1;
        banco.sai->comprometidos = comp;
    }
}

/**
 * Amostra e verifica por rejection sampling exato (`q_k = delta`) cada uma das `T = 8` posições do verify adaptativo
 * B1 (`Grid(8) × 256`).
 *
 * @param logits_t8 ponteiro FP32 `[8, VOCAB]` materializado por `cabeca_faixa_wmma_lote_m16<2, true>`
 * @param banco descritor da vaga (para ler `ent->tokens[t + 1]` como rascunho em `t = 0..6`)
 * @param param_dev parâmetros de amostragem `[1]` atualizados por H2D antes de `hipGraphLaunch`
 * @param saida_tokens saída `[8]` int32 (`draft` se aceito, corretivo se rejeitado, ou `-1` em não-finito)
 * @return void
 * @llmdoc Executa rejection sampling exato no núcleo `top_k`/`top_p` com Philox-4x32-10 determinístico por
 *   `(seed, pos_base + t)`. Mantém `0 B/lane` de spill reutilizando `amostrar_linha_nucleo_m16`.
 */
__global__ void __launch_bounds__(256) amostrar_verificar_mtp_adaptativo_b1(
    const float* __restrict__ logits_t8,
    BancoAdaptativoB1 banco,
    const megakernel::amostragem::ParamAmostragemDev* __restrict__ param_dev,
    int32_t* __restrict__ saida_tokens) {
    const uint32_t t = blockIdx.x;
    if (t >= uint32_t(ADAPT_T8)) return;
    const megakernel::amostragem::ParamAmostragemDev p = *param_dev;
    const int32_t draft_t = (t + 1u < uint32_t(ADAPT_T8)) ? banco.ent->tokens[t + 1u] : -1;
    const int32_t tok = megakernel::amostragem::amostrar_linha_nucleo_m16(
        logits_t8 + size_t(t) * size_t(dimensoes_modelo::VOCABULARIO),
        uint32_t(dimensoes_modelo::VOCABULARIO), p, p.pos_base + uint64_t(t), draft_t);
    if (threadIdx.x == 0u) saida_tokens[t] = tok;
}

/**
 * Consolida os 8 tokens verificados por rejection sampling nas saídas padrão do verify adaptativo B1 (`sai->argmax`,
 * `sai->mtp_tokens`, `sai->num_bonus` e `sai->comprometidos`), mantendo `publicar_ple_adaptativo_b1`,
 * `publicar_gdn_anel_adaptativo_b1`, re-draft e `CORPO64` 100% compatíveis.
 *
 * @param banco descritor com `ent->tokens`, `ent->limite_n` e `sai`
 * @param saida_tokens tokens `[8]` produzidos por `amostrar_verificar_mtp_adaptativo_b1`
 * @return void
 * @llmdoc Grid `(1) × 32` (1 wave32). Qualquer sentinela `-1` (logit não-finito) é preservada em `sai->argmax` para
 *   fail-loud imediato no host, mantendo `comprometidos` em `1..limite_n` para que os kernels de publicação do grafo
 *   nunca acessem fora dos limites antes da leitura D2H.
 */
__global__ void __launch_bounds__(32) consolidar_verificar_estocastico_adaptativo_b1(
    BancoAdaptativoB1 banco,
    const int32_t* __restrict__ saida_tokens) {
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(ADAPT_T8)) {
        banco.sai->argmax[lane] = saida_tokens[lane];
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.ent->tokens;
        int32_t* out = banco.sai->mtp_tokens;
        int32_t argm[ADAPT_T8];
        for (uint32_t p = 0u; p < uint32_t(ADAPT_T8); ++p) {
            argm[p] = saida_tokens[p];
        }
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        for (uint32_t pos = 0u; pos + 1u < uint32_t(ADAPT_T8); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = argm[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = argm[ADAPT_T8 - 1u];
            ++bonus_idx;
        }
        out[ADAPT_T8 - 1u] = bonus;
        banco.sai->num_bonus = bonus_idx;
        int32_t comp = bonus_idx + 1;
        if (comp > banco.ent->limite_n) comp = banco.ent->limite_n;
        if (comp < 1) comp = 1;
        banco.sai->comprometidos = comp;
    }
}

/**
 * Publicação variável do histórico BF16 [10240][9] da convolução PLE para comprometidos ∈ 1..8 (δ = 0).
 *
 * @param banco descritor com ple_conv_entrada_t8, vaga.ple_conv_estado e sai->comprometidos
 * @return void
 * @llmdoc Grid (40) × 256. Reutiliza publicar_ple_canal_m16<P> para P = 1..8 (sempre 9 - P >= 1 frames antigos).
 */
__global__ void __launch_bounds__(256) publicar_ple_adaptativo_b1(BancoAdaptativoB1 banco) {
    const uint32_t canal = blockIdx.x * 256u + threadIdx.x;
    if (canal >= uint32_t(dimensoes_modelo::HC_LARGURA)) return;
    const uint32_t p = uint32_t(banco.sai->comprometidos);
    uint16_t* h = const_cast<uint16_t*>(banco.vaga.ple_conv_estado) + uint64_t(canal) * uint32_t(PLE_JANELA_HIST);
    const float* x = banco.ple_conv_entrada_t8 + canal;
    switch (p) {
        case 1u: publicar_ple_canal_m16<1u>(h, x); break;
        case 2u: publicar_ple_canal_m16<2u>(h, x); break;
        case 3u: publicar_ple_canal_m16<3u>(h, x); break;
        case 4u: publicar_ple_canal_m16<4u>(h, x); break;
        case 5u: publicar_ple_canal_m16<5u>(h, x); break;
        case 6u: publicar_ple_canal_m16<6u>(h, x); break;
        case 7u: publicar_ple_canal_m16<7u>(h, x); break;
        default: publicar_ple_canal_m16<8u>(h, x); break;
    }
}

/**
 * Publica a cauda do anel da conv GDN (u = 5..comprometidos-1) quando comprometidos >= 6 (δ = 0).
 *
 * @param banco descritor com gdn_cauda_anel, vaga.gdn_anel e sai->comprometidos
 * @return void
 * @llmdoc Grid (40, 36) × 256. Para comprometidos <= 5 retorna imediatamente (0 escritas). Quando comprometidos ∈ 6..8,
 *   o próximo passo começa em p' = (p + comprometidos) % 8 e não lê mais as posições sobrescritas (p..p+comprometidos-6).
 */
__global__ void __launch_bounds__(256) publicar_gdn_anel_adaptativo_b1(BancoAdaptativoB1 banco) {
    const int n = banco.sai->comprometidos;
    if (n <= 5) return;
    const uint32_t canal = blockIdx.x * 256u + threadIdx.x;
    if (canal >= uint32_t(dimensoes_modelo::GDN_CANAIS_CONV)) return;
    const int ig = int(blockIdx.y);
    const int p = banco.ent->gdn_controle[ig][3];
    float* anel = banco.vaga.gdn_anel[ig] + size_t(canal) * GDN_ANEL;
    const float* cauda = banco.gdn_cauda_anel + size_t(ig) * ADAPT_GDN_CAUDA_U * dimensoes_modelo::GDN_CANAIS_CONV;
    for (int u = 5; u < n; ++u) {
        anel[(p + 3 + u) & (GDN_ANEL - 1)] = cauda[size_t(u - 5) * dimensoes_modelo::GDN_CANAIS_CONV + canal];
    }
}

}  // namespace megakernel::lote_real_m16
