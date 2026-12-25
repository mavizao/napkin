/**
 * Kernels dedicados HIP para verificação MTP adaptativa B1 (V = 1, T = 8 -> âncora + 7 propostas, δ = 0 puro).
 *
 * Responsabilidades:
 * - executar PLE conv+residual T = 8, recorrência GDN ReplaySSM T = 8 (anel 16 com preservação segura da cauda
 *   u = 5..7 para publicação pós-verify), cadeia QSA T = 8 na mesma vaga (máximo reuso L2), argmax + verificação MTP
 *   até 7 bônus e publicação variável de PLE (1..8) + cauda do anel GDN (quando comprometidos >= 6);
 * - reutilizar integralmente os kernels M = 8 (V = 2, VALU sem LDS/NT, triagem de 2 bits e roteador fundido δ = 0) já
 *   compilados de densas_hc_m16.h, recorrencias_m16.h, moe_m16.h e cabeca_triagem_m16.h para projeções densas, HC,
 *   indexador QSA, MoE e cabeça lm_head.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Só a unidade tu/tu_adaptativo_dflash2.hip lança estes kernels.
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

namespace megakernel::lote_real_m16 {

/** Quantidade de tokens verificados no modo adaptativo B1 (âncora + 7 propostas). */
inline constexpr int ADAPT_T8 = 8;
/** Quantidade de tokens na cauda do anel GDN salvos fora do anel de 8 até a publicação (u = 5, 6, 7). */
inline constexpr int ADAPT_GDN_CAUDA_U = 3;

/**
 * Entradas por passo do verify adaptativo B1 (T = 8), gravadas no device antes do hipGraphLaunch.
 *
 * @llmdoc O que vem do HOST fica contíguo, de tokens a limite_n, e vai numa cópia só; engram_slots, que um kernel grava
 *   direto no device, fica no fim e fora dela.
 */
struct EntradasVerifyAdaptativoB1 {
    int32_t tokens[ADAPT_T8];                   ///< âncora + 7 propostas
    int32_t comprimentos[ADAPT_T8];             ///< posicao + 0..7
    int32_t gdn_controle[CAMADAS_GDN][4];       ///< {ini, w, modo, p} para cada uma das 36 camadas GDN
    int32_t limite_n;                           ///< máximo de tokens a comprometer neste passo (1..8)
    int32_t engram_slots[ADAPT_T8 * 16];        ///< 8 × 16 slots Engram resolvidos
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

/** Registros que o passo de oito tokens pode achar no anel: w + ADAPT_T8 <= CAP. */
inline constexpr int ADAPT_GDN_REGISTROS = 8;

/**
 * Rascunho LDS de 32 colunas V na recorrência GDN de oito tokens.
 *
 * @llmdoc parcial_kv alterna entre duas cópias: a do token u só é regravada em u + 2, depois da barreira de u + 1, a que
 *   toda onda chega já tendo lido a do token u.
 */
struct GdnColunasAdaptT8 {
    float parcial_kv[2][4][32];
    float parcial_o[ADAPT_T8][4][32];
    float v_soma[ADAPT_T8][32];
    float v_porta[ADAPT_T8][32];
};

/** Rascunho LDS da recorrência GDN de oito tokens: q e k da cabeça e os quatro grupos de 32 colunas V (37.248 B). */
struct alignas(16) GdnCabecaLDSAdaptT8 {
    float q_tok[ADAPT_T8][128];
    float k_tok[ADAPT_T8][128];
    float red_tok[ADAPT_T8][8];
    float soma_o[ADAPT_T8][GDN_GRUPOS_POR_CABECA];
    GdnColunasAdaptT8 col[GDN_GRUPOS_POR_CABECA];
};

/**
 * Recorrência GDN para T = 8 (V = 1, δ = 0) num lançamento: conv curta de q, k e v, regra delta ReplaySSM sobre 8 tokens
 * consecutivos com anel 16 e porta da cabeça V.
 *
 * @param banco descritor da vaga e buffers dedicados T = 8
 * @param camada_gdn índice compacto da camada GDN (0..35)
 * @param proj saída in_proj F32 [8][16480]
 * @param peso_conv L<LL>.gdn.conv_w F32 [10240][4]
 * @param a_log_peso L<LL>.gdn.a_log F32 [48]
 * @param dt_bias_peso L<LL>.gdn.dt_bias F32 [48]
 * @param normw_peso L<LL>.gdn.norma F32 [128]
 * @param saida destino BF16 [8][GDN_DIM_V]
 * @return void
 * @llmdoc Grid (GDN_CABECAS_V) × 512: um grupo de 16 ondas por cabeça V. A onda (g, parte) cuida das colunas 32g..32g+31 e
 *   das linhas de k 32·parte..32·parte+31. As ondas de g = 0 calculam q e as de g = 1 calculam k, para as 16. A conv de v e
 *   a soma final da saída se dividem por parte, dois tokens cada, e os escalares de cada token (normas, decaimento e beta)
 *   saem de uma conta só, um token por via: a volta de cada token fica com o estado e uma barreira. O estado é lido e
 *   gravado sem ocupar a L2, e todos os pedidos saem antes da primeira espera.
 *   Mesma ordem exata FP32 de gdn_recorrencia_lote_m16. Grava u = 0..4 no anel de 8 e u = 5..7 em gdn_cauda_anel para
 *   publicação pós-verify quando comprometidos >= 6 (preserva hist[0..2] intacto para comprometidos ∈ 1..5). Só a primeira
 *   cabeça V de cada cabeça K grava anel, cauda e registros de k (posições disjuntas das lidas, com w + 8 <= CAP).
 */
__global__ void __launch_bounds__(512) gdn_recorrencia_adaptativo_b1(BancoAdaptativoB1 banco,
                                                                     int camada_gdn,
                                                                     const float* __restrict__ proj,
                                                                     const float* __restrict__ peso_conv,
                                                                     const float* __restrict__ a_log_peso,
                                                                     const float* __restrict__ dt_bias_peso,
                                                                     const float* __restrict__ normw_peso,
                                                                     uint16_t* __restrict__ saida) {
    using namespace ::f3_gdn;
    constexpr int CANAIS = dimensoes_modelo::GDN_CANAIS_CONV;
    __shared__ GdnCabecaLDSAdaptT8 lds;
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int l = tid & 31;
    const int parte = (tid >> 5) & 3;
    const int g = tid >> 7;
    const int canal_k = tid & 127;
    const int j = 32 * g + l;
    GdnColunasAdaptT8& col = lds.col[g];
    const int cap = banco.cap_gdn;
    const int32_t* cv = banco.ent->gdn_controle[camada_gdn];
    const int ini = cv[0], w = cv[1], modo = cv[2], p = cv[3];

    const int kh = h / dimensoes_modelo::GDN_V_POR_QK;
    float* kreg = banco.vaga.gdn_kreg[camada_gdn] + size_t(kh) * cap * 128;
    const size_t rg = size_t(h) * GDN_GRUPOS_POR_CABECA + g;
    float* ckpt = banco.vaga.gdn_ckpt[camada_gdn] + rg * 128 * 32 + size_t(parte * 32) * 32 + l;
    float* ereg = banco.vaga.gdn_erro[camada_gdn] + rg * cap * 32;
    float* dreg = banco.vaga.gdn_decai[camada_gdn] + size_t(__builtin_amdgcn_readfirstlane(int(rg))) * cap;
    const int canal_v = 2 * DK + h * DIM + j;
    float* anel = banco.vaga.gdn_anel[camada_gdn];
    float* cauda = banco.gdn_cauda_anel + size_t(camada_gdn) * ADAPT_GDN_CAUDA_U * CANAIS;

    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = __builtin_nontemporal_load(ckpt + i * 32);
    float erro_reg[ADAPT_GDN_REGISTROS];
#pragma unroll
    for (int r = 0; r < ADAPT_GDN_REGISTROS; ++r) erro_reg[r] = ereg[gdn_pos_m16(ini, r < w ? r : 0, cap) * 32 + l];

    // Conv de v dos tokens u0 e u0 + 1: entradas u0 - 3..u0 + 1, com as negativas no anel.
    const int u0 = 2 * parte;
    float v_ent[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int u = u0 - 3 + i;
        const float* de = u < 0 ? anel + indice_anel_conv(canal_v, p + 3 + u) : proj + size_t(u) * GDN_LINHAS_ENTRADA + canal_v;
        v_ent[i] = *de;
    }
    const float4 w4_v = *reinterpret_cast<const float4*>(peso_conv + size_t(canal_v) * 4);
    // Via u (0..7): a e b do token u.
    const float a_ent = proj[size_t(l & 7) * GDN_LINHAS_ENTRADA + GDN_LINHA_A + h];
    const float b_ent = proj[size_t(l & 7) * GDN_LINHAS_ENTRADA + GDN_LINHA_B + h];
    const float a_log = a_log_peso[h];
    const float dtb = dt_bias_peso[h];
    const float normw = normw_peso[j];
    float z_ent[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) z_ent[i] = proj[size_t(u0 + i) * GDN_LINHAS_ENTRADA + GDN_LINHA_Z + h * DIM + j];

    const int pos_base = gdn_pos_m16(ini, w, cap);
    if (g < 2) {
        const bool grava = h % dimensoes_modelo::GDN_V_POR_QK == 0;
        const int canal = g * DK + kh * DIM + canal_k;
        const float4 w4 = *reinterpret_cast<const float4*>(peso_conv + size_t(canal) * 4);
        const float wc_qk[4] = {w4.x, w4.y, w4.z, w4.w};
        float hist_qk[3], ent_qk[ADAPT_T8];
#pragma unroll
        for (int i = 0; i < 3; ++i) hist_qk[i] = anel[indice_anel_conv(canal, p + i)];
#pragma unroll
        for (int u = 0; u < ADAPT_T8; ++u) ent_qk[u] = proj[size_t(u) * GDN_LINHAS_ENTRADA + canal];
#pragma unroll
        for (int u = 0; u < ADAPT_T8; ++u) {
            const float x = gdn_conv_m16(hist_qk, wc_qk, ent_qk[u]);
            (g ? lds.k_tok : lds.q_tok)[u][canal_k] = x;
            const float s = somar_onda(gdn_quadrado_m16(x));
            if (!l) lds.red_tok[u][2 * parte + g] = s;
            if (grava && g) kreg[gdn_pos_m16(pos_base, u, cap) * 128 + canal_k] = x;
        }
        if (grava) {
#pragma unroll
            for (int u = 0; u < 5; ++u) anel[indice_anel_conv(canal, p + 3 + u)] = ent_qk[u];
#pragma unroll
            for (int u = 5; u < ADAPT_T8; ++u) cauda[size_t(u - 5) * CANAIS + canal] = ent_qk[u];
        }
    }
    {
        const float wc[4] = {w4_v.x, w4_v.y, w4_v.z, w4_v.w};
        float hist[3] = {v_ent[0], v_ent[1], v_ent[2]};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = u0 + i;
            float soma, porta;
            gdn_conv_fatores_m16(hist, wc, v_ent[3 + i], soma, porta);
            col.v_soma[u][l] = soma;
            col.v_porta[u][l] = porta;
            float* para = u < 5 ? anel + indice_anel_conv(canal_v, p + 3 + u) : cauda + size_t(u - 5) * CANAIS + canal_v;
            *para = v_ent[3 + i];
        }
    }

    gdn_refazer_registros_m16(S, kreg, dreg, erro_reg, ini, w, cap, parte);
    if (modo == 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) __builtin_nontemporal_store(S[i], ckpt + i * 32);
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    // Via u (0..7): escalares do token u.
    float2 n2 = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        n2.x += lds.red_tok[l & 7][2 * i];
        n2.y += lds.red_tok[l & 7][2 * i + 1];
    }
    const float escala_q = 0.08838834764831845f / sqrtf(n2.x + 1e-6f);
    const float escala_k_via = 1.f / sqrtf(n2.y + 1e-6f);
    const float decaimento_base = -__expf(a_log);
    const float gg = decaimento_base * softplus(a_ent + dtb);
    const float decai_via = __expf(gg);
    const float beta_via = sigmoide(b_ent);
    if (!parte && l < ADAPT_T8) dreg[gdn_pos_m16(pos_base, l, cap)] = decai_via;
    const auto da_via = [](float x, int i) {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), i));
    };

#pragma unroll 1
    for (int u = 0; u < ADAPT_T8; ++u) {
        const float decai = da_via(decai_via, u), beta = da_via(beta_via, u), escala_k = da_via(escala_k_via, u);
        const float v_soma = col.v_soma[u][l], v_porta = col.v_porta[u][l];
        const float4* kf4 = reinterpret_cast<const float4*>(lds.k_tok[u] + parte * 32);
        const float4* qf4 = reinterpret_cast<const float4*>(lds.q_tok[u] + parte * 32);
        float4 k4[8], q4[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) k4[q] = kf4[q];
#pragma unroll
        for (int q = 0; q < 8; ++q) q4[q] = qf4[q];
        float kv = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            S[4 * q + 0] *= decai;
            kv = __builtin_fmaf(S[4 * q + 0], k4[q].x, kv);
            S[4 * q + 1] *= decai;
            kv = __builtin_fmaf(S[4 * q + 1], k4[q].y, kv);
            S[4 * q + 2] *= decai;
            kv = __builtin_fmaf(S[4 * q + 2], k4[q].z, kv);
            S[4 * q + 3] *= decai;
            kv = __builtin_fmaf(S[4 * q + 3], k4[q].w, kv);
        }
        col.parcial_kv[u & 1][parte][l] = kv;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        kv = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv += col.parcial_kv[u & 1][i][l];
        const float erro_k = __builtin_fmaf(v_soma, v_porta, -ple_mul(kv, escala_k)) * beta * escala_k;
        if (!parte) ereg[gdn_pos_m16(pos_base, u, cap) * 32 + l] = erro_k;
        float o = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            S[4 * q + 0] = __builtin_fmaf(k4[q].x, erro_k, S[4 * q + 0]);
            o = __builtin_fmaf(S[4 * q + 0], q4[q].x, o);
            S[4 * q + 1] = __builtin_fmaf(k4[q].y, erro_k, S[4 * q + 1]);
            o = __builtin_fmaf(S[4 * q + 1], q4[q].y, o);
            S[4 * q + 2] = __builtin_fmaf(k4[q].z, erro_k, S[4 * q + 2]);
            o = __builtin_fmaf(S[4 * q + 2], q4[q].z, o);
            S[4 * q + 3] = __builtin_fmaf(k4[q].w, erro_k, S[4 * q + 3]);
            o = __builtin_fmaf(S[4 * q + 3], q4[q].w, o);
        }
        col.parcial_o[u][parte][l] = o;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    float o_tok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = u0 + i;
        float o = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) o += col.parcial_o[u][q][l];
        o *= da_via(escala_q, __builtin_amdgcn_readfirstlane(u));
        o_tok[i] = o;
        const float s = somar_onda(gdn_quadrado_m16(o));
        if (!l) lds.soma_o[u][g] = s;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = u0 + i;
        float media = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) media += lds.soma_o[u][q];
        media *= 1.f / DIM;
        const float val = o_tok[i] * rsqrtf(media + 1e-6f) * normw * sigmoide(z_ent[i]);
        saida[size_t(u) * dimensoes_modelo::GDN_DIM_V + h * DIM + j] = f32_para_bf16(val);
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
 * Grava argmax e verificação MTP de T = 8 tokens (âncora + 7 propostas) a partir dos resultados do refino da cabeça.
 *
 * @param banco descritor com ent->tokens, ent->limite_n e sai
 * @param saida resultados [8] gravados por cabeca_refino_valu_lote_m16<2>
 * @return void
 * @llmdoc Grid (1) × 32 (1 wave32). A proposta da posição p + 1 vale se for igual ao argmax da posição p. mtp_tokens recebe
 *   os argmax até a primeira diferença, inclusive, e -1 depois dela; a última posição só recebe o seu argmax se todas as
 *   propostas valerem. num_bonus é o índice do último token gravado, e comprometidos é num_bonus + 1, entre 1 e limite_n.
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
 * Consolida os 8 tokens sorteados com `top_p` ou `top_k` nas saídas padrão do verify adaptativo B1 (`sai->argmax`,
 * `sai->mtp_tokens`, `sai->num_bonus` e `sai->comprometidos`), mantendo `publicar_ple_adaptativo_b1`,
 * `publicar_gdn_anel_adaptativo_b1`, re-draft e `CORPO64` 100% compatíveis.
 *
 * @param banco descritor com `ent->tokens`, `ent->limite_n` e `sai`
 * @param saida_tokens tokens `[8]` produzidos por `sorteio_escolher_m16`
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
    float* anel = banco.vaga.gdn_anel[ig];
    const float* cauda = banco.gdn_cauda_anel + size_t(ig) * ADAPT_GDN_CAUDA_U * dimensoes_modelo::GDN_CANAIS_CONV;
    for (int u = 5; u < n; ++u) {
        anel[f3_gdn::indice_anel_conv(int(canal), p + 3 + u)] = cauda[size_t(u - 5) * dimensoes_modelo::GDN_CANAIS_CONV + canal];
    }
}

}  // namespace megakernel::lote_real_m16
