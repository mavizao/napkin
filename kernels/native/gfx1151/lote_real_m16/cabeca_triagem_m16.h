/**
 * Empacotamento GPU em dois planos de nibbles (alto + baixo) e integração de triagem estatística 2-planos (z = 6,0)
 * com refino INT8 exato nos tiles sobreviventes do lm_head no verify M = 4·V para V ∈ 1..4.
 *
 * Responsabilidades:
 * - empacotar na GPU uma única vez (na subida do executor) os pesos lm_head INT8 [VOCAB][OCULTO] nos dois planos de
 *   nibbles esperados por f3s::unidade_planos (a = (q - b) / 16 + 8, b = q & 15, q = 16*(a - 8) + b), produzindo
 *   também o vetor ParLinha {s, s_mu, s_rho, kappa/(1-kappa)} para f3s::cabeca_triagem e cabeca_triagem_wmma_lote_m16;
 * - fornecer a triagem e o refino 2-planos via WMMA 16×16×16 para V = 1..4 (M = 4, 8, 12, 16) sem LDS de ativação,
 *   lendo apenas o plano alto (~50% de banda) na triagem e, nos tiles sobreviventes do refino, aplicando o refino
 *   VALU 2-planos sem LDS de ativação (δ = 0 contra f3s::cabeca_refino em V = 1..2 e verify_t8) ou WMMA INT8 exato
 *   (em V = 2..4 com usar_wmma ativo);
 * - fornecer o kernel argmax_verificar_mtp_triagem_lote_m16<V> que consome a saída direta ResultadoCabeca[4*V] de
 *   cabeca_refino_planos_sem_lds_lote_m16, f3s::cabeca_refino ou cabeca_refino_wmma_lote_m16 e grava global.argmax,
 *   mtp.tokens, mtp.num_bonus e mtp.proximo_token com a mesma lógica de executar_verificar_u6 (T = 4).
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc É a cabeça da rota gulosa do verify em todos os V ∈ 1..4. A poda da 1ª passagem é estatística (modelo A ± z·σ com
 *   z = 6,0) via cabeca_triagem_wmma_lote_m16<V> (WMMA 16×16×16 BF16 com 0 B de LDS de ativação em todo
 *   V ∈ 1..4) e apenas os tiles sobreviventes recebem produto INT8 completo: cabeca_refino_planos_sem_lds_lote_m16<V>
 *   em V = 1..2 sem WMMA e no verify_t8 (0 B de LDS de ativação, Occ >= 12 e δ = 0 bit a bit contra dot2 F16) ou
 *   cabeca_refino_wmma_lote_m16<V> em V = 2..4 com WMMA ativo (0 B de LDS de ativação e 0 B/lane de spill).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "memoria_m16.h"
#include "densas_hc_m16.h"
#include "../amostragem_espalhada_m16.h"
#include "../dimensoes_modelo.h"
#include "../f3_saida/cabeca_w8a16.h"

namespace megakernel::lote_real_m16 {

/** Grade padrão de CTAs (80 = 2 CTAs/CU em 40 CUs) para cabeca_triagem e cabeca_refino. */
inline constexpr uint32_t CABECA_TRIAGEM_BLOCOS = 80u;
/** Largura estatística padrão z (em desvios padrão) da janela de triagem 2-planos. */
inline constexpr float CABECA_TRIAGEM_Z_PADRAO = 6.0f;

static_assert(f3s::CAB_TILE == 16, "the high plane uses the 16-row tile of the head matrices");

/**
 * Bytes do plano alto.
 * @param vocab linhas do vocabulário
 * @return ladrilhos de 16 linhas vezes PASSO_LADRILHO_CABECA
 * @throws Não lança.
 * @llmdoc Leiaute [vocab/16][K/32][16 linhas][16 B]: uma onda da triagem lê 512 bytes seguidos por passo de 64 colunas.
 */
__host__ __device__ constexpr size_t bytes_plano_alto(size_t vocab) {
    return (vocab + size_t(f3s::CAB_TILE) - 1u) / size_t(f3s::CAB_TILE) * PASSO_LADRILHO_CABECA;
}

/**
 * Deslocamento, em bytes, dos 16 B de um grupo de 32 colunas de uma linha no plano alto.
 * @param linha linha do vocabulário
 * @param grupo grupo de 32 colunas
 * @return deslocamento a partir do início do plano
 * @throws Não lança.
 * @llmdoc Único ponto que conhece o leiaute, junto com bytes_plano_alto.
 */
__host__ __device__ __forceinline__ constexpr size_t deslocamento_plano_alto(int linha, int grupo) {
    return size_t(linha / f3s::CAB_TILE) * PASSO_LADRILHO_CABECA +
           (size_t(grupo) * size_t(f3s::CAB_TILE) + size_t(linha % f3s::CAB_TILE)) * 16u;
}

/**
 * Empacota 8 nibbles (e0..e7, cada um em 0..15) na palavra de 32 bits esperada por f3s::nibbles_par<0..3>.
 *
 * @param e0 nibble do elemento k + 0
 * @param e1 nibble do elemento k + 1
 * @param e2 nibble do elemento k + 2
 * @param e3 nibble do elemento k + 3
 * @param e4 nibble do elemento k + 4
 * @param e5 nibble do elemento k + 5
 * @param e6 nibble do elemento k + 6
 * @param e7 nibble do elemento k + 7
 * @return uint32_t palavra empacotada onde nibbles_par<P>(w) devolve o par (e[2P], e[2P+1])
 * @llmdoc nibbles_par<P>(w) extrai ((w >> 4P) & 0x000F000F) | 0x64006400: nibble baixo = bits [4P..4P+3] (k=2P),
 *   nibble alto = bits [16+4P..16+4P+3] (k=2P+1).
 */
__device__ __host__ __forceinline__ uint32_t empacotar_8_nibbles_planos(uint32_t e0, uint32_t e1, uint32_t e2,
                                                                        uint32_t e3, uint32_t e4, uint32_t e5,
                                                                        uint32_t e6, uint32_t e7) {
    return (e0 & 0xFu) | ((e2 & 0xFu) << 4) | ((e4 & 0xFu) << 8) | ((e6 & 0xFu) << 12) | ((e1 & 0xFu) << 16) |
           ((e3 & 0xFu) << 20) | ((e5 & 0xFu) << 24) | ((e7 & 0xFu) << 28);
}

/**
 * Empacota lm_head INT8 [VOCAB][OCULTO] no plano alto ladrilhado e no plano baixo [VOCAB][OCULTO/2], e calcula
 * ParLinha [VOCAB].
 *
 * @param peso_int8 peso original INT8 [VOCAB][OCULTO] (signed int8 armazenado como uint8_t)
 * @param escala_f32 escala por canal FP32 [VOCAB]
 * @param vocab número de linhas do vocabulário (dimensoes_modelo::VOCABULARIO)
 * @param alto destino plano alto, com bytes_plano_alto(vocab) bytes e o leiaute de deslocamento_plano_alto
 * @param baixo destino plano baixo U8 [VOCAB][OCULTO/2]
 * @param par destino ParLinha [VOCAB] ({s, s*mu, s*rho, kappa/(1-kappa)})
 * @return void
 * @llmdoc Grid (ceil(vocab / 4)) × 128 (4 waves por CTA, 1 wave por linha do vocabulário). Cada grupo de 32 elementos
 *   gera 16 B (uint4) em alto e 16 B (uint4) em baixo; as estatísticas por linha são reduzidas em wave32 via DPP.
 */
static __global__ void __launch_bounds__(128) empacotar_planos_cabeca_int8(const uint8_t* __restrict__ peso_int8,
                                                                    const float* __restrict__ escala_f32,
                                                                    int vocab,
                                                                    uint8_t* __restrict__ alto,
                                                                    uint8_t* __restrict__ baixo,
                                                                    f3s::ParLinha* __restrict__ par) {
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int GRUPOS = K / 32;
    static_assert(K % 32 == 0, "OCULTO must be a multiple of 32 for nibble planes");

    const int wave = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int linha = int(blockIdx.x) * 4 + wave;
    if (linha >= vocab) return;

    const int8_t* src = reinterpret_cast<const int8_t*>(peso_int8 + size_t(linha) * size_t(K));
    uint4* dst_b = reinterpret_cast<uint4*>(baixo + size_t(linha) * size_t(K / 2));

    float soma_b = 0.0f;
    float soma_b2 = 0.0f;
    float soma_h = 0.0f;
    float soma_h2 = 0.0f;
    float soma_hb = 0.0f;

    for (int g = lane; g < GRUPOS; g += 32) {
        const int8_t* sg = src + g * 32;
        uint32_t wa[4];
        uint32_t wb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ea[8];
            uint32_t eb[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int q = int(sg[j * 8 + u]);
                const uint32_t b = uint32_t(q & 15);
                const int a_cent = (q - int(b)) >> 4;  // em [-8, +7]
                const uint32_t a = uint32_t(a_cent + 8);
                ea[u] = a;
                eb[u] = b;
                const float fb = float(b);
                const float fh = float(a_cent * 16);
                soma_b += fb;
                soma_b2 += fb * fb;
                soma_h += fh;
                soma_h2 += fh * fh;
                soma_hb += fh * fb;
            }
            wa[j] = empacotar_8_nibbles_planos(ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7]);
            wb[j] = empacotar_8_nibbles_planos(eb[0], eb[1], eb[2], eb[3], eb[4], eb[5], eb[6], eb[7]);
        }
        *reinterpret_cast<uint4*>(alto + deslocamento_plano_alto(linha, g)) = make_uint4(wa[0], wa[1], wa[2], wa[3]);
        dst_b[g] = make_uint4(wb[0], wb[1], wb[2], wb[3]);
    }

    auto reduzir = [](float v) {
        v += f3s::trocar_xor<16>(v);
        v += f3s::trocar_xor<8>(v);
        v += f3s::trocar_xor<4>(v);
        v += f3s::trocar_xor<2>(v);
        v += f3s::trocar_xor<1>(v);
        return v;
    };
    soma_b = reduzir(soma_b);
    soma_b2 = reduzir(soma_b2);
    soma_h = reduzir(soma_h);
    soma_h2 = reduzir(soma_h2);
    soma_hb = reduzir(soma_hb);

    if (lane == 0) {
        const float s = escala_f32[linha];
        const float inv_k = 1.0f / float(K);
        const float mu = soma_b * inv_k;
        const float var_b = fmaxf(0.0f, soma_b2 * inv_k - mu * mu);
        const float rho = sqrtf(var_b);
        const float cov_hb = soma_hb - mu * soma_h;
        const float kappa_bruto = (soma_h2 > 1e-6f) ? fmaxf(0.0f, cov_hb / soma_h2) : 0.0f;
        const float kappa_lim = fminf(kappa_bruto, 0.25f);
        const float kappa_ef = kappa_lim / (1.0f - kappa_lim);
        par[linha] = f3s::ParLinha{s, s * mu, s * rho, kappa_ef};
    }
}

/**
 * Converte 16 nibbles do plano alto (2 palavras empacotadas por empacotar_8_nibbles_planos) em 16 BF16 exatos (a - 8).
 *
 * @param w0 primeiros 8 nibbles (k = 0..7)
 * @param w1 próximos 8 nibbles (k = 8..15)
 * @return f3_gdn::v16i16 vetor de 16 BF16 exatos representando inteiros em [-8, +7]
 * @llmdoc Todos os inteiros em [-8, +7] são 100% exatos em BF16; usa truque de expoente 2^23 (0x4B000000 | nib - 8388616.0f)
 *   e empacotamento direto por v_perm_b32 (0x07060302) sem conversão int->float nem shifts de empacotamento.
 */
__device__ __forceinline__ f3_gdn::v16i16 nibbles_alto_16_para_bf16(uint32_t w0, uint32_t w1) {
    uint32_t d[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t fa0 = __float_as_uint(__uint_as_float(0x4B000000u | ((w0 >> (4 * p)) & 0xFu)) - 8388616.0f);
        const uint32_t fa1 = __float_as_uint(__uint_as_float(0x4B000000u | ((w0 >> (16 + 4 * p)) & 0xFu)) - 8388616.0f);
        d[p] = __builtin_amdgcn_perm(fa1, fa0, 0x07060302u);
        const uint32_t fb0 = __float_as_uint(__uint_as_float(0x4B000000u | ((w1 >> (4 * p)) & 0xFu)) - 8388616.0f);
        const uint32_t fb1 = __float_as_uint(__uint_as_float(0x4B000000u | ((w1 >> (16 + 4 * p)) & 0xFu)) - 8388616.0f);
        d[4 + p] = __builtin_amdgcn_perm(fb1, fb0, 0x07060302u);
    }
    return __builtin_bit_cast(f3_gdn::v16i16, d);
}

/**
 * Sorteio das linhas `2 i` e `2 i + 1`, que são sempre do mesmo pedido: a via da metade alta da onda cuida da segunda.
 */
struct SorteioDoParM16 {
    megakernel::amostragem::SorteioDaLinha base;  ///< sorteio da linha `2 i`, igual em toda a onda

    /** @param metade `0` = linha `2 i`, `1` = linha `2 i + 1` @param token token @return float ruído do token */
    __device__ __forceinline__ float ruido(int metade, uint32_t token) const {
        megakernel::amostragem::SorteioDaLinha s = base;
        s.posicao += uint64_t(metade);
        return megakernel::amostragem::ruido_sorteio(s, token);
    }
    /** @param z logit ou cota dele @param r saída de `ruido` @return float pontuação */
    __device__ __forceinline__ float pontos(float z, float r) const { return megakernel::amostragem::pontos_sorteio(base, z, r); }
};

/**
 * Triagem 2-planos do lm_head por WMMA 16×16×16 BF16→FP32 para V = 1..4 (M = 4, 8, 12, 16) sem LDS de ativação.
 *
 * @tparam V número de vagas do conjunto (1, 2, 3 ou 4)
 * @param alto plano alto ladrilhado (deslocamento_plano_alto)
 * @param par parâmetros estatísticos ParLinha [VOCAB]
 * @param x ativação BF16 direta [4·V][OCULTO] (arena_.hc_mix)
 * @param v_linhas quantidade de linhas do vocabulário (múltiplo de 16)
 * @param z largura estatística em desvios padrão (>= 3,0)
 * @param linhas donos das linhas; com temperatura, as cotas são da pontuação do sorteio (`logit / T` mais o ruído exato do token)
 * @param sup saída [4·V][VOCAB/16] (maior cota superior por tile de 16 linhas)
 * @param inf chave ordenada do maior limite inferior [4·V] (atomicMax; reiniciado pelo refino)
 * @param x_planos_f16_out destino opcional U32 [4·V][OCULTO/2] no leiaute SUB = 32 para refino VALU 0-LDS (nullptr omite)
 * @return void
 * @llmdoc Grid (80) × 256 (8 waves = 640 waves persistentes). Lê apenas o plano alto (metade da banda do INT8),
 *   com 0 B de LDS de ativação, quatro blocos K64 em voo por ladrilho, redução intra-tile em 16 lanes via DPP e 0 B/lane de spill. Quando
 *   x_planos_f16_out é fornecido, os blocos 0..M-1 já materializam x em pares F16 permutados (SUB = 32) no GL2 sem
 *   lançamento nem barreira adicional.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_triagem_wmma_lote_m16(const uint8_t* __restrict__ alto,
                                                                    const f3s::ParLinha* __restrict__ par,
                                                                    const uint16_t* __restrict__ x,
                                                                    int v_linhas,
                                                                    float z,
                                                                    megakernel::amostragem::LinhasSorteio linhas,
                                                                    float* __restrict__ sup,
                                                                    int32_t* __restrict__ inf,
                                                                    uint32_t* __restrict__ x_planos_f16_out = nullptr) {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "cabeca_triagem_wmma_lote_m16: V in 1..4");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int NBLOCOS64 = K / 64;
    static_assert(M % 2 == 0 && K % 64 == 0, "incompatible geometry for WMMA triage");

    __shared__ float s_soma[M];
    __shared__ float s_norma[M];
    __shared__ float s_red[2 * M * 8];
    __shared__ int32_t inf_bloco[M];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda_local = tid >> 5;
    if (tid < M) inf_bloco[tid] = INT32_MIN;

    // Prólogo: calcula Σx e ‖x‖ por linha m (e opcionalmente publica x em pares F16 SUB=32 nos blocos 0..M-1).
    for (int m = 0; m < M; ++m) {
        float sm = 0.0f;
        float qm = 0.0f;
        const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + size_t(m) * K);
        uint32_t* ym = (x_planos_f16_out && int(blockIdx.x) == m) ? (x_planos_f16_out + size_t(m) * size_t(K / 2)) : nullptr;
        for (int i = tid; i < K / 2; i += 256) {
            const uint32_t par_bf = xm[i];
            const float a_bf = __uint_as_float(par_bf << 16);
            const float b_bf = __uint_as_float(par_bf & 0xFFFF0000u);
            if (x_planos_f16_out != nullptr) {
                const f3s::meio2 h = {(_Float16)a_bf, (_Float16)b_bf};
                if (ym != nullptr) {
                    const int k = 2 * i;
                    const int c = k / 32;
                    const int j = (k % 32) / 8;
                    ym[(j * (K / 32) + c) * 4 + (k % 8) / 2] = __builtin_bit_cast(uint32_t, h);
                }
                const float fa = float(h.x);
                const float fb = float(h.y);
                sm += fa + fb;
                qm += fa * fa + fb * fb;
            } else {
                sm += a_bf + b_bf;
                qm += a_bf * a_bf + b_bf * b_bf;
            }
        }
        sm += f3s::trocar_xor<16>(sm);
        sm += f3s::trocar_xor<8>(sm);
        sm += f3s::trocar_xor<4>(sm);
        sm += f3s::trocar_xor<2>(sm);
        sm += f3s::trocar_xor<1>(sm);
        qm += f3s::trocar_xor<16>(qm);
        qm += f3s::trocar_xor<8>(qm);
        qm += f3s::trocar_xor<4>(qm);
        qm += f3s::trocar_xor<2>(qm);
        qm += f3s::trocar_xor<1>(qm);
        if (lane == 0) {
            s_red[(2 * m) * 8 + onda_local] = sm;
            s_red[(2 * m + 1) * 8 + onda_local] = qm;
        }
    }
    __syncthreads();
    if (tid < M) {
        float sa = 0.0f, qa = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sa += s_red[(2 * tid) * 8 + w];
            qa += s_red[(2 * tid + 1) * 8 + w];
        }
        s_soma[tid] = sa;
        s_norma[tid] = sqrtf(qa);
    }
    __syncthreads();

    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const uint16_t* pa = x + size_t(m_linha) * K;

    float sm_reg[M_PARES];
    float nm_reg[M_PARES];
    float inf_reg[M_PARES];
    SorteioDoParM16 sorteio[M_PARES];
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        const int m = 2 * i + metade;
        sorteio[i] = {megakernel::amostragem::sorteio_da_onda(linhas, uint32_t(2 * i))};
        sm_reg[i] = s_soma[m];
        nm_reg[i] = s_norma[m];
        inf_reg[i] = -INFINITY;
    }

    const int onda = int(blockIdx.x) * 8 + onda_local;
    const int ondas = int(gridDim.x) * 8;
    const int tiles = v_linhas / f3s::CAB_TILE;

#pragma unroll 1
    for (int t0 = onda * 2; t0 < tiles; t0 += ondas * 2) {
        const int t_idx[2] = {t0, t0 + 1};
        const bool ativa[2] = {true, t0 + 1 < tiles};
        const int lin[2] = {t_idx[0] * f3s::CAB_TILE + l16,
                            min(t_idx[1], tiles - 1) * f3s::CAB_TILE + l16};
        const uint8_t* const ptr_a[2] = {alto + deslocamento_plano_alto(lin[0], metade),
                                         alto + deslocamento_plano_alto(lin[1], metade)};
        constexpr int EM_VOO = 4;
        static_assert(NBLOCOS64 % EM_VOO == 0, "the K64 blocks in flight must divide the vocabulary row");
        uint4 w_fila[EM_VOO][2];
#pragma unroll
        for (int d = 0; d < EM_VOO; ++d) {
            w_fila[d][0] = f3moe::carregar_peso<true>(ptr_a[0] + size_t(d) * 512u);
            w_fila[d][1] = f3moe::carregar_peso<true>(ptr_a[1] + size_t(d) * 512u);
        }

        f3_gdn::v8f32 acc[2] = {
            f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0},
            f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0}
        };
#pragma unroll 1
        for (int g_lote = 0; g_lote < NBLOCOS64; g_lote += EM_VOO)
#pragma unroll
        for (int d = 0; d < EM_VOO; ++d) {
            const int g64 = g_lote + d;
            const uint4 wc[2] = {w_fila[d][0], w_fila[d][1]};
            if (g_lote + EM_VOO < NBLOCOS64) {
                const size_t off = size_t(g64 + EM_VOO) * 512u;
                w_fila[d][0] = f3moe::carregar_peso<true>(ptr_a[0] + off);
                w_fila[d][1] = f3moe::carregar_peso<true>(ptr_a[1] + off);
            }
            uint4 w0[2], w1[2];
#pragma unroll
            for (int tv = 0; tv < 2; ++tv) {
                const uint4 w_outro = make_uint4(
                    __builtin_amdgcn_permlanex16(wc[tv].x, wc[tv].x, 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(wc[tv].y, wc[tv].y, 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(wc[tv].z, wc[tv].z, 0x76543210u, 0xfedcba98u, false, false),
                    __builtin_amdgcn_permlanex16(wc[tv].w, wc[tv].w, 0x76543210u, 0xfedcba98u, false, false));
                w0[tv] = metade ? w_outro : wc[tv];
                w1[tv] = metade ? wc[tv] : w_outro;
            }
            const int kf = g64 * 64;
            {
                const f3_gdn::v16i16 a0 = f3_gdn::ler_fragmento(pa + kf + 0);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, nibbles_alto_16_para_bf16(w0[0].x, w0[0].y), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, nibbles_alto_16_para_bf16(w0[1].x, w0[1].y), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const f3_gdn::v16i16 a1 = f3_gdn::ler_fragmento(pa + kf + 16);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, nibbles_alto_16_para_bf16(w0[0].z, w0[0].w), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, nibbles_alto_16_para_bf16(w0[1].z, w0[1].w), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const f3_gdn::v16i16 a2 = f3_gdn::ler_fragmento(pa + kf + 32);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, nibbles_alto_16_para_bf16(w1[0].x, w1[0].y), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a2, nibbles_alto_16_para_bf16(w1[1].x, w1[1].y), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const f3_gdn::v16i16 a3 = f3_gdn::ler_fragmento(pa + kf + 48);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, nibbles_alto_16_para_bf16(w1[0].z, w1[0].w), acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a3, nibbles_alto_16_para_bf16(w1[1].z, w1[1].w), acc[1]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

#pragma unroll
        for (int tv = 0; tv < 2; ++tv) {
            if (!ativa[tv]) continue;
            const f3s::ParLinha p = par[lin[tv]];
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                const float a = fmaf(16.0f * p.s, acc[tv][i], p.s_mu * sm_reg[i]);
                const float zs = z * p.s_rho * nm_reg[i];
                const float ruido = sorteio[i].ruido(metade, uint32_t(lin[tv]));
                float sup_v = sorteio[i].pontos(a + zs + p.kappa * fmaxf(a, 0.0f), ruido);
                inf_reg[i] = fmaxf(inf_reg[i], sorteio[i].pontos(a - zs, ruido));
                sup_v = fmaxf(sup_v, f3s::trocar_xor<8>(sup_v));
                sup_v = fmaxf(sup_v, f3s::trocar_xor<4>(sup_v));
                sup_v = fmaxf(sup_v, f3s::trocar_xor<2>(sup_v));
                sup_v = fmaxf(sup_v, f3s::trocar_xor<1>(sup_v));
                if (l16 == 0) {
                    const int m = 2 * i + metade;
                    sup[size_t(m) * size_t(tiles) + size_t(t_idx[tv])] = sup_v;
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        float iv = inf_reg[i];
        iv = fmaxf(iv, f3s::trocar_xor<8>(iv));
        iv = fmaxf(iv, f3s::trocar_xor<4>(iv));
        iv = fmaxf(iv, f3s::trocar_xor<2>(iv));
        iv = fmaxf(iv, f3s::trocar_xor<1>(iv));
        if (l16 == 0) {
            const int m = 2 * i + metade;
            atomicMax(&inf_bloco[m], u6_chave(iv));
        }
    }
    __syncthreads();
    if (tid < M) atomicMax(&inf[tid], inf_bloco[tid]);
}

/**
 * Refino INT8 exato por WMMA 16×16×16 BF16→FP32 para tiles sobreviventes da triagem em V = 2..4.
 *
 * @tparam V número de vagas do conjunto (2, 3 ou 4)
 * @param peso_int8 global.lm_head.peso INT8 [VOCAB][OCULTO]
 * @param escala global.lm_head.escala FP32 [VOCAB]
 * @param x ativação BF16 direta [4·V][OCULTO]
 * @param v_linhas linhas do vocabulário (múltiplo de 16)
 * @param linhas donos das linhas, os mesmos da triagem
 * @param sup cotas superiores por tile [4·V][VOCAB/16] gravadas por cabeca_triagem_wmma_lote_m16
 * @param inf maior limite inferior [4·V] (reiniciado em INT32_MIN pelo último bloco)
 * @param parcial scratch [gridDim.x * 4·V] para redução inter-blocos
 * @param ticket contador atômico de último bloco (auto-reiniciado em 0)
 * @param saida destino final ResultadoCabeca [4·V]
 * @return void
 * @llmdoc Grid (80) × 256. Varre tiles em grupos de 32 com __ballot(vivo) e executa o exato produto WMMA INT8->BF16
 *   de cabeca_faixa_wmma_lote_m16 apenas nos tiles vivos (~1–3% do vocabulário), reproduzindo os mesmos bits do WMMA
 *   completo com 0 B de LDS de ativação e 0 B/lane de spill.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_refino_wmma_lote_m16(const uint8_t* __restrict__ peso_int8,
                                                                   const float* __restrict__ escala,
                                                                   const uint16_t* __restrict__ x,
                                                                   int v_linhas,
                                                                   megakernel::amostragem::LinhasSorteio linhas,
                                                                   const float* __restrict__ sup,
                                                                   int32_t* __restrict__ inf,
                                                                   f3s::ResultadoCabeca* __restrict__ parcial,
                                                                   unsigned int* __restrict__ ticket,
                                                                   f3s::ResultadoCabeca* __restrict__ saida) {
    static_assert(V >= 2 && V <= VAGAS_MAXIMAS, "cabeca_refino_wmma_lote_m16: V in 2..4");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = (M + 1) / 2;
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int NBLOCOS64 = K / 64;

    __shared__ int32_t lchv[256];
    __shared__ uint32_t lids[256];
    __shared__ bool ultimo;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda_local = tid >> 5;
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const int m_linha = min(l16, M - 1);
    const uint16_t* pa = x + size_t(m_linha) * K;

    const int onda = int(blockIdx.x) * 8 + onda_local;
    const int ondas = int(gridDim.x) * 8;
    const int tiles = v_linhas / f3s::CAB_TILE;

    int32_t limiar[M];
#pragma unroll
    for (int mm = 0; mm < M; ++mm) limiar[mm] = f3s::ler_coerente(&inf[mm]);

    int32_t bc[M_PARES];
    uint32_t bi[M_PARES];
    SorteioDoParM16 sorteio[M_PARES];
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        bc[i] = INT32_MIN;
        bi[i] = UINT32_MAX;
        sorteio[i] = {megakernel::amostragem::sorteio_da_onda(linhas, uint32_t(2 * i))};
    }

    const int8_t* W = reinterpret_cast<const int8_t*>(peso_int8);
    auto perm_c = [](const f3_gdn::v4i32& v) {
        f3_gdn::v4i32 o;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
        return o;
    };

    for (int g = onda * 32; g < tiles; g += ondas * 32) {
        const int t_cand = g + lane;
        bool vivo = false;
        if (t_cand < tiles) {
#pragma unroll
            for (int mm = 0; mm < M; ++mm) vivo |= (u6_chave(sup[size_t(mm) * size_t(tiles) + size_t(t_cand)]) >= limiar[mm]);
        }
        uint32_t mascara = uint32_t(__ballot(vivo));
        while (mascara) {
            const int b = __builtin_ctz(mascara);
            mascara &= mascara - 1u;
            const int tile = g + b;

            const uint32_t col_vocab = uint32_t(tile * f3s::CAB_TILE + l16);
            const int8_t* pl = W + size_t(col_vocab) * K + 32 * metade;
            const auto* p64_ini = reinterpret_cast<const f3_gdn::v4i32*>(pl);
            f3_gdn::v4i32 m0 = f3_gdn::carregar_peso<false>(p64_ini + 0);
            f3_gdn::v4i32 m1 = f3_gdn::carregar_peso<false>(p64_ini + 1);

            f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
            for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
                const f3_gdn::v4i32 c0 = m0;
                const f3_gdn::v4i32 c1 = m1;
                if (g64 + 1 < NBLOCOS64) {
                    const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + (g64 + 1) * 64);
                    m0 = f3_gdn::carregar_peso<false>(p64 + 0);
                    m1 = f3_gdn::carregar_peso<false>(p64 + 1);
                }
                const int kf = g64 * 64;
                {
                    const f3_gdn::v4i32 o0 = perm_c(c0);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        f3_gdn::ler_fragmento(pa + kf + 0), f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v4i32 o1 = perm_c(c1);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        f3_gdn::ler_fragmento(pa + kf + 16), f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v4i32 o0 = perm_c(c0);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        f3_gdn::ler_fragmento(pa + kf + 32), f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const f3_gdn::v4i32 o1 = perm_c(c1);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        f3_gdn::ler_fragmento(pa + kf + 48), f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            const float esc = escala[col_vocab];
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                const int32_t kv = u6_chave(sorteio[i].pontos(acc[i] * esc, sorteio[i].ruido(metade, col_vocab)));
                if (u6_melhor(kv, col_vocab, bc[i], bi[i])) {
                    bc[i] = kv;
                    bi[i] = col_vocab;
                }
            }
        }
    }

    // Redução intra-wave nas 16 lanes l16 e depois nas 8 waves do bloco.
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) {
            const int32_t oc = __shfl_xor(bc[i], d, 32);
            const uint32_t oi = __shfl_xor(bi[i], d, 32);
            if (u6_melhor(oc, oi, bc[i], bi[i])) {
                bc[i] = oc;
                bi[i] = oi;
            }
        }
        if (l16 == 0) {
            const int m = 2 * i + metade;
            lchv[onda_local * M + m] = bc[i];
            lids[onda_local * M + m] = bi[i];
        }
    }
    __syncthreads();

    if (tid < M) {
        int32_t fc = INT32_MIN;
        uint32_t fi = UINT32_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int32_t k = lchv[w * M + tid];
            const uint32_t id = lids[w * M + tid];
            if (u6_melhor(k, id, fc, fi)) {
                fc = k;
                fi = id;
            }
        }
        parcial[int(blockIdx.x) * M + tid] = {fc, fi};
    }

    if (!f3s::ultimo_bloco(ticket, &ultimo)) return;

    // Último bloco: 16 threads por linha m (16 × M <= 256) reduzem todos os blocos da grade com leitura coerente.
    constexpr int POR_M = 16;
    const int mm = tid >> 4;
    const int fat = tid & 15;
    int32_t rc = INT32_MIN;
    uint32_t ri = UINT32_MAX;
    if (mm < M) {
        for (int b = fat; b < int(gridDim.x); b += POR_M) {
            const f3s::ResultadoCabeca* p = parcial + b * M + mm;
            const int32_t kc = f3s::ler_coerente(&p->chave);
            const uint32_t ki = f3s::ler_coerente(&p->id);
            if (u6_melhor(kc, ki, rc, ri)) {
                rc = kc;
                ri = ki;
            }
        }
    }
    lchv[tid] = rc;
    lids[tid] = ri;
    __syncthreads();
    if (tid < M) {
        int32_t fc = INT32_MIN;
        uint32_t fi = UINT32_MAX;
#pragma unroll
        for (int s = 0; s < POR_M; ++s) {
            const int32_t k = lchv[tid * POR_M + s];
            const uint32_t id = lids[tid * POR_M + s];
            if (u6_melhor(k, id, fc, fi)) {
                fc = k;
                fi = id;
            }
        }
        saida[tid] = {fc, fi};
        inf[tid] = INT32_MIN;
    }
}

/**
 * Refino INT8 2-planos VALU (dot2 F16->FP32) sem LDS de ativação para V = 1..2 (M = 4 ou 8, δ = 0).
 *
 * @tparam V número de vagas do conjunto (1 ou 2 -> M = 4 ou 8)
 * @param alto plano alto ladrilhado (deslocamento_plano_alto)
 * @param baixo plano baixo empacotado U8 [VOCAB][OCULTO/2]
 * @param escala global.lm_head.escala FP32 [VOCAB]
 * @param x_planos_f16 ativação F16 permutada SUB = 32 [4·V][OCULTO/2] gravada por cabeca_triagem_wmma_lote_m16
 * @param v_linhas quantidade de linhas do vocabulário (múltiplo de 16)
 * @param linhas donos das linhas, os mesmos da triagem
 * @param sup cotas superiores por tile [4·V][VOCAB/16]
 * @param inf maior limite inferior [4·V] (reiniciado em INT32_MIN pelo último bloco)
 * @param parcial scratch [gridDim.x * 4·V] para redução inter-blocos
 * @param ticket contador atômico de último bloco (auto-reiniciado em 0)
 * @param saida destino final ResultadoCabeca [4·V]
 * @return void
 * @llmdoc Grid (80) × 256. Elimina os 20–40 KiB de LDS de ativação e a retenção simultânea de av[NL]+bv[NL] que
 *   prendiam f3s::cabeca_refino<8, false> em 228 VGPRs / Occ = 4: blocos sem tiles sobreviventes nem leem x_planos_f16,
 *   e os tiles vivos (~1% do vocabulário) consomem x_planos_f16 quente do L1/GL2 em streaming de 1 fatia por vez com
 *   a exata sequência de nibbles_par, dot2 e reduzir_borboleta de f3s::unidade_planos (bits idênticos, δ = 0).
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_refino_planos_sem_lds_lote_m16(const uint8_t* __restrict__ alto,
                                                                             const uint8_t* __restrict__ baixo,
                                                                             const float* __restrict__ escala,
                                                                             const uint32_t* __restrict__ x_planos_f16,
                                                                             int v_linhas,
                                                                             megakernel::amostragem::LinhasSorteio linhas,
                                                                             const float* __restrict__ sup,
                                                                             int32_t* __restrict__ inf,
                                                                             f3s::ResultadoCabeca* __restrict__ parcial,
                                                                             unsigned int* __restrict__ ticket,
                                                                             f3s::ResultadoCabeca* __restrict__ saida) {
    static_assert(V >= 1 && V <= 2, "cabeca_refino_planos_sem_lds_lote_m16: V in 1..2");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int V_BORB = f3s::CAB_RU * M;
    constexpr int FPL = K / 32;
    constexpr int NC = f3s::CAB_RU * FPL;
    constexpr int NL = NC / f3s::ONDA;
    static_assert(K % 32 == 0 && NC % f3s::ONDA == 0, "2-plane unit must cover whole wave32 loads");

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda = int(blockIdx.x) * f3s::CAB_ONDAS_BLOCO + (tid >> 5);
    const int ondas = int(gridDim.x) * f3s::CAB_ONDAS_BLOCO;
    const int idx = f3s::indice_borboleta<V_BORB>(lane);
    const int r = idx / M;
    const int m = idx - r * M;
    const megakernel::amostragem::SorteioDaLinha sorteio = linhas.sorteio(uint32_t(m));

    int32_t chv[1] = {INT32_MIN};
    uint32_t ids[1] = {0xFFFFFFFFu};
    const int tiles = v_linhas / f3s::CAB_TILE;

    int32_t limiar[M];
#pragma unroll
    for (int mm = 0; mm < M; ++mm) limiar[mm] = f3s::ler_coerente(&inf[mm]);

    const f3s::meio2 menos_a = {(_Float16)-1032.0f, (_Float16)-1032.0f};
    const f3s::meio2 menos_b = {(_Float16)-1024.0f, (_Float16)-1024.0f};
    const f3s::meio2 dezesseis = {(_Float16)16.0f, (_Float16)16.0f};

    for (int g = onda * f3s::ONDA; g < tiles; g += ondas * f3s::ONDA) {
        const int t = g + lane;
        bool vivo = false;
        if (t < tiles) {
#pragma unroll
            for (int mm = 0; mm < M; ++mm) vivo |= (u6_chave(sup[size_t(mm) * size_t(tiles) + size_t(t)]) >= limiar[mm]);
        }
        uint32_t mascara = uint32_t(__ballot(vivo));
        while (mascara) {
            const int b = __builtin_ctz(mascara);
            mascara &= mascara - 1u;
            const int tile = g + b;

#pragma unroll 1
            for (int u = 0; u < f3s::CAB_TILE / f3s::CAB_RU; ++u) {
                const int base = tile * f3s::CAB_TILE + u * f3s::CAB_RU;
                // O índice c = linha relativa * FPL + grupo percorre as CAB_RU linhas da unidade.
                const auto ler_alto = [&](int c) {
                    return *reinterpret_cast<const uint4*>(alto + deslocamento_plano_alto(base + c / FPL, c % FPL));
                };
                const uint4* ptr_b = reinterpret_cast<const uint4*>(baixo + uint64_t(base) * uint64_t(K / 2));
                float acc[V_BORB];
#pragma unroll
                for (int j = 0; j < V_BORB; ++j) acc[j] = 0.0f;

                uint4 av_prox = ler_alto(lane);
                uint4 bv_prox = ptr_b[lane];
#pragma unroll 1
                for (int i = 0; i < NL; ++i) {
                    const uint4 av_i = av_prox;
                    const uint4 bv_i = bv_prox;
                    if (i + 1 < NL) {
                        av_prox = ler_alto(lane + f3s::ONDA * (i + 1));
                        bv_prox = ptr_b[lane + f3s::ONDA * (i + 1)];
                    }
                    const int c = lane + f3s::ONDA * i;
                    const int ra = (f3s::ONDA * i) / FPL;
                    const int rb = (f3s::ONDA * i + f3s::ONDA - 1) / FPL;
                    const int rr = c / FPL;
                    const int kc = c - rr * FPL;
                    const uint32_t pa[4] = {av_i.x, av_i.y, av_i.z, av_i.w};
                    const uint32_t pb[4] = {bv_i.x, bv_i.y, bv_i.z, bv_i.w};
                    f3s::meio2 wq[16];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        f3s::meio2 a0 = f3s::nibbles_par<0>(pa[j]) + menos_a;
                        f3s::meio2 a1 = f3s::nibbles_par<1>(pa[j]) + menos_a;
                        f3s::meio2 a2 = f3s::nibbles_par<2>(pa[j]) + menos_a;
                        f3s::meio2 a3 = f3s::nibbles_par<3>(pa[j]) + menos_a;
                        a0 = a0 * dezesseis + (f3s::nibbles_par<0>(pb[j]) + menos_b);
                        a1 = a1 * dezesseis + (f3s::nibbles_par<1>(pb[j]) + menos_b);
                        a2 = a2 * dezesseis + (f3s::nibbles_par<2>(pb[j]) + menos_b);
                        a3 = a3 * dezesseis + (f3s::nibbles_par<3>(pb[j]) + menos_b);
                        wq[4 * j + 0] = a0;
                        wq[4 * j + 1] = a1;
                        wq[4 * j + 2] = a2;
                        wq[4 * j + 3] = a3;
                    }
#pragma unroll
                    for (int mm = 0; mm < M; ++mm) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x_planos_f16 + size_t(mm) * size_t(K / 2)) + kc;
                        float p = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 xv = xp[j * (K / 32)];
                            p = f3s::dot2(wq[4 * j + 0], f3s::como_meio2(xv.x), p);
                            p = f3s::dot2(wq[4 * j + 1], f3s::como_meio2(xv.y), p);
                            p = f3s::dot2(wq[4 * j + 2], f3s::como_meio2(xv.z), p);
                            p = f3s::dot2(wq[4 * j + 3], f3s::como_meio2(xv.w), p);
                        }
                        if (ra == rb) {
                            acc[ra * M + mm] += p;
                        } else {
                            const bool eh_rb = (rr == rb);
                            acc[ra * M + mm] += eh_rb ? 0.0f : p;
                            acc[rb * M + mm] += eh_rb ? p : 0.0f;
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                f3s::reduzir_borboleta<V_BORB>(acc, lane);
                const int n = base + r;
                const float pontos = megakernel::amostragem::pontos_sorteio(sorteio, acc[0] * escala[n],
                                                                            megakernel::amostragem::ruido_sorteio(sorteio, uint32_t(n)));
                f3s::inserir_topk<1>(chv, ids, u6_chave(pontos), uint32_t(n));
            }
        }
    }

    const bool unica = (lane & ((f3s::ONDA / V_BORB) - 1)) == 0;
    const bool fim = f3s::juntar_topk<M, 1>(chv, ids, m, unica, parcial, ticket, saida);
    if (fim && tid < M) inf[tid] = INT32_MIN;
}

/**
 * Grava argmax e verificação MTP (T = 4) a partir da saída direta f3s::ResultadoCabeca[4·V] de cabeca_refino.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (token_entrada, argmax, mtp_tokens, mtp_num_bonus, mtp_proximo_token)
 * @param saida resultados [4·V] produzidos por f3s::cabeca_refino<4·V, false> ou cabeca_refino_wmma_lote_m16<V>
 * @param resumo_dev opcional [V][9] (argmax[4], num_bonus, mtp_tokens[4]) para leitura D2H única de 36 B por vaga
 * @return void
 * @llmdoc Grid (V) × 32 (1 wave por vaga). Mesma regra exata de argmax_verificar_mtp_lote_m16 (executar_verificar_u6).
 */
template <int V>
__global__ void __launch_bounds__(32) argmax_verificar_mtp_triagem_lote_m16(
    BancoVagasVerifyM16<V> banco,
    const f3s::ResultadoCabeca* __restrict__ saida,
    int32_t* __restrict__ resumo_dev = nullptr) {
    const uint32_t v = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(TOKENS_POR_VAGA)) {
        const f3s::ResultadoCabeca r = saida[v * uint32_t(TOKENS_POR_VAGA) + lane];
        banco.vagas[v].argmax[lane] = u6_coluna_finita(r.chave, r.id);
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.vagas[v].token_entrada;
        int32_t* out = banco.vagas[v].mtp_tokens;
        int32_t argm[TOKENS_POR_VAGA];
        for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) {
            const f3s::ResultadoCabeca r = saida[v * uint32_t(TOKENS_POR_VAGA) + p];
            argm[p] = u6_coluna_finita(r.chave, r.id);
        }
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        int32_t saidas[TOKENS_POR_VAGA];
        for (uint32_t pos = 0u; pos + 1u < uint32_t(TOKENS_POR_VAGA); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = argm[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
            saidas[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = argm[TOKENS_POR_VAGA - 1u];
            ++bonus_idx;
        }
        out[TOKENS_POR_VAGA - 1u] = bonus;
        saidas[TOKENS_POR_VAGA - 1u] = bonus;
        banco.vagas[v].mtp_num_bonus[0] = bonus_idx;
        banco.vagas[v].mtp_proximo_token[0] = saidas[bonus_idx];
        if (resumo_dev) {
            int32_t* r = resumo_dev + size_t(v) * 9u;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[p] = argm[p];
            r[4] = bonus_idx;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[5u + p] = saidas[p];
        }
    }
}

/**
 * Consolida os tokens amostrados/verificados `[4*V]` nas saídas padrão do verify (`argmax`, `mtp_tokens`,
 * `mtp_num_bonus`, `mtp_proximo_token` e `resumo_dev`), mantendo `CORPO64`, `publicar-m4` e rollback 100% compatíveis.
 *
 * @tparam V número de vagas do conjunto (`1..4`)
 * @param banco ponteiros das vagas
 * @param saida_tokens tokens `[4*V]` produzidos por `sorteio_escolher_m16`
 * @param resumo_dev opcional `[V][9]` para leitura D2H única de 36 B por vaga
 * @return void
 * @llmdoc Grid `(V) × 32`. Preserva integralmente o contrato downstream de `argmax_verificar_mtp_triagem_lote_m16<V>`.
 */
template <int V>
__global__ void __launch_bounds__(32) consolidar_verificar_estocastico_lote_m16(
    BancoVagasVerifyM16<V> banco,
    const int32_t* __restrict__ saida_tokens,
    int32_t* __restrict__ resumo_dev = nullptr) {
    const uint32_t v = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(TOKENS_POR_VAGA)) {
        banco.vagas[v].argmax[lane] = saida_tokens[v * uint32_t(TOKENS_POR_VAGA) + lane];
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.vagas[v].token_entrada;
        int32_t* out = banco.vagas[v].mtp_tokens;
        int32_t argm[TOKENS_POR_VAGA];
        for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) {
            argm[p] = saida_tokens[v * uint32_t(TOKENS_POR_VAGA) + p];
        }
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        int32_t saidas[TOKENS_POR_VAGA];
        for (uint32_t pos = 0u; pos + 1u < uint32_t(TOKENS_POR_VAGA); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = argm[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
            saidas[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = argm[TOKENS_POR_VAGA - 1u];
            ++bonus_idx;
        }
        out[TOKENS_POR_VAGA - 1u] = bonus;
        saidas[TOKENS_POR_VAGA - 1u] = bonus;
        banco.vagas[v].mtp_num_bonus[0] = bonus_idx;
        banco.vagas[v].mtp_proximo_token[0] = saidas[bonus_idx];
        if (resumo_dev) {
            int32_t* r = resumo_dev + size_t(v) * 9u;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[p] = argm[p];
            r[4] = bonus_idx;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[5u + p] = saidas[p];
        }
    }
}

}  // namespace megakernel::lote_real_m16
