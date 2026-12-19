// Primitivas de device da GDN (Gated DeltaNet) do gfx1151 (PORTE-395 F3-GDN): wave32, sem MFMA, sem FP8, sem DPP
// row_bcast e sem nenhuma suposição de wave64.
//
// Responsabilidades:
// - GEMV W8A16 das projeções densas (in_proj qkv+z+a+b fundido em 16480 × 2560 e out_proj 2560 × 6144): peso INT8
//   simétrico por canal de saída com escala FP32 por linha (o `quantizar_int8_por_canal` da F5), ativação BF16 na
//   LDS, desquant do INT8 em VALU para FP32 e acumulação FP32, para M ≤ 4 (decode); a escala entra depois do
//   produto escalar;
// - GEMM W8A16 por WMMA BF16 16×16×16 para M = 16, 32 e 64 (prefill em blocos de M tokens): o INT8 vira BF16 em
//   VALU (exato), a ativação BF16 passa pela LDS em fatias de K e cada wave lê seu bloco de 16 linhas do peso uma
//   vez para os M tokens;
// - corpo da recorrência de uma cabeça V: conv1d curta (kernel 4, SiLU) dos canais q/k/v da cabeça, normalização
//   L2 de q e k, g = −exp(A_log)·softplus(a + dt_bias), β = sigmoid(b), regra delta com o estado 128 × 128 em FP32
//   nos registradores (uma coluna V e 128/P linhas k por thread), norma RMS por cabeça e porta sigmoid(z), saída
//   BF16 (entrada A16 do out_proj); os T tokens de uma requisição (1 a 64) passam em sequência;
// - reduções em wave32 por DPP row_xmask + v_permlanex16 (sem ds_bpermute) e entre waves pela LDS.
//
// Leiautes (iguais aos da referência modelo/referencia.py da F5):
// - in_proj: linhas [0, 2048) q, [2048, 4096) k, [4096, 10240) v, [10240, 16384) z, [16384, 16432) a, [16432, 16480) b;
// - estado [B][48][128 k][128 v] FP32; histórico da conv [B][10240][3] FP32 (do mais antigo para o mais novo);
// - a cabeça V h usa a cabeça K h / 3 (repeat_interleave do q/k por 48 / 16).
//
// @package megakernel.native.gfx1151.f3_gdn
// @llmdoc Device só: nenhuma instrumentação nem alocação aqui; o microbench (bench_gdn.hip) envolve estas funções
//     em kernels com sentinela e carimbo do REALTIME. As funções recebem a ativação já na LDS e a faixa de linhas
//     ou a cabeça, para a F6 chamá-las como tarefas do kernel persistente.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "../dimensoes_modelo.h"

namespace f3_gdn {

constexpr int HIDDEN = dimensoes_modelo::OCULTO;             // entrada do in_proj e saída do out_proj
constexpr int CABECAS_K = dimensoes_modelo::GDN_CABECAS_QK;  // cabeças q/k
constexpr int CABECAS_V = dimensoes_modelo::GDN_CABECAS_V;   // cabeças v (e de estado)
constexpr int DIM = dimensoes_modelo::GDN_DIM_CABECA;        // dim de cabeça (k e v)
constexpr int DK = CABECAS_K * DIM;   // 2048
constexpr int DV = CABECAS_V * DIM;   // 6144
constexpr int CANAIS_CONV = 2 * DK + DV;           // 10240
constexpr int LINHA_Z = CANAIS_CONV;               // 10240
constexpr int LINHA_A = LINHA_Z + DV;              // 16384
constexpr int LINHA_B = LINHA_A + CABECAS_V;       // 16432
constexpr int LINHAS_IN = LINHA_B + CABECAS_V;     // 16480
constexpr int HIST = 3;                            // kernel da conv − 1
constexpr int ONDA = 32;                           // wave32 do gfx1151

/**
 * Converte BF16 (bits) em FP32, exato.
 *
 * @param b bits do BF16
 * @return float
 * @llmdoc Só deslocamento: o BF16 é a metade alta do FP32.
 */
__device__ __forceinline__ float bf16_para_f32(uint32_t b) { return __uint_as_float(b << 16); }

/**
 * Converte FP32 em BF16 por arredondamento ao par mais próximo (o mesmo do `.to(torch.bfloat16)`).
 *
 * @param f valor FP32 finito
 * @return bits do BF16
 * @llmdoc O gfx1151 não tem v_cvt_pk_bf16_f32; a soma de 0x7FFF + bit de paridade faz o RNE. Valores não finitos
 *     não são tratados (a GDN não os produz com entrada finita).
 */
__device__ __forceinline__ uint16_t f32_para_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/**
 * Soma de um valor por todas as 32 lanes da wave.
 *
 * @param v parcela da lane
 * @return a soma, igual em todas as lanes
 * @llmdoc Borboleta de 5 passos: DPP row_xmask 1, 2, 4, 8 (VALU pura, dentro da linha de 16 lanes) e
 *     v_permlanex16_b32 entre as duas linhas; nada de ds_bpermute (o __shfl_xor do gfx11), row_bcast nem permlane64.
 *     Mesma ordem de soma da borboleta por __shfl_xor (bits iguais).
 */
__device__ __forceinline__ float somar_onda(float v) {
    auto xmask = [](float x, auto d) {
        constexpr int D = decltype(d)::value;
        const int i = __float_as_int(x);
        if constexpr (D < 16)
            return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x160 + D, 0xf, 0xf, false));
        else
            return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
    };
    v += xmask(v, std::integral_constant<int, 1>{});
    v += xmask(v, std::integral_constant<int, 2>{});
    v += xmask(v, std::integral_constant<int, 4>{});
    v += xmask(v, std::integral_constant<int, 8>{});
    v += xmask(v, std::integral_constant<int, 16>{});
    return v;
}

/**
 * Copia M linhas de ativação BF16 [M][K] da memória global para a LDS do bloco.
 *
 * @tparam M linhas de ativação (tokens do passo)
 * @tparam NT threads do bloco
 * @param x ativação global [M][K] BF16, alinhada a 16 B
 * @param K largura (múltiplo de 8)
 * @param lds destino [M][K] BF16
 * @return void
 * @llmdoc Cópia de 16 B por thread; termina com barreira.
 */
template <int M, int NT>
__device__ __forceinline__ void carregar_ativacao(const uint16_t* __restrict__ x, int K, uint16_t* lds) {
    const uint4* o = reinterpret_cast<const uint4*>(x);
    uint4* d = reinterpret_cast<uint4*>(lds);
    for (int i = threadIdx.x; i < M * K / 8; i += NT) d[i] = o[i];
    __syncthreads();
}

/** Vetor nativo de 4 int32 (16 B), aceito pelo __builtin_nontemporal_load. */
typedef int32_t v4i32 __attribute__((ext_vector_type(4)));

/**
 * Carga de 16 B do peso, com ou sem flag não-temporal (slc dlc).
 *
 * @tparam NT true = __builtin_nontemporal_load (caminhos B1 sem reuso intra-CTA); false = carga cacheável L0/GL1
 *   (caminhos _partes com até 4 waves compartilhando o mesmo peso no WGP)
 * @param p endereço alinhado a 16 B
 * @return os 16 bytes
 * @llmdoc No gfx11 o não temporal vira global_load_b128 com slc dlc (streaming no L2). Nos caminhos _partes (A2.1),
 *     NT = false evita miss forçado de L0/GL1 entre waves da mesma CTA; bits iguais (δ = 0).
 */
template <bool NT = true>
__device__ __forceinline__ v4i32 carregar_peso(const v4i32* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

/**
 * GEMV W8A16 de R linhas por wave: y[m][n] = escala[n] · Σ_k W[n][k] · x[m][k], para M ativações.
 *
 * @tparam M ativações (1 a 4)
 * @tparam R linhas por wave
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam G pedaços de 512 B por linha carregados de uma vez (divide K / 512)
 * @param W peso INT8 [N][K], linhas alinhadas a 16 B
 * @param escala escala FP32 por linha [N]
 * @param x_lds ativação BF16 [M][K] já na LDS (ou na memória global, quando não cabe na LDS do core)
 * @param linha0 primeira das R linhas desta wave
 * @param N linhas do peso (linhas ≥ N são ignoradas)
 * @param escrever escritor (m, n, valor FP32 já com a escala), chamado pela lane 0
 * @return void
 * @llmdoc A lane l lê os 16 bytes do pedaço i·32 + l de cada linha (512 B contíguos por wave), G·R cargas de 16 B
 *     em voo por lane. O INT8 vira FP32 por extensão de sinal (v_bfe_i32) + v_cvt_f32_i32 (exato) e o BF16 da LDS por deslocamento
 *     (exato); FMA FP32. A soma entre lanes é a borboleta de somar_onda.
 */
template <int M, int R, int K, int G, class Escrever, bool NT = true>
__device__ __forceinline__ void gemv_w8a16_onda_escrita(const int8_t* __restrict__ W, const float* __restrict__ escala,
                                                        const uint16_t* x_lds, int linha0, int N, Escrever escrever) {
    static_assert(K % 512 == 0 && (K / 512) % G == 0, "K deve ser múltiplo de 512 e de G pedaços");
    const int lane = threadIdx.x & (ONDA - 1);
    float acc[M][R];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[m][r] = 0.f;
    const v4i32* linhas[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = min(linha0 + r, N - 1);
        linhas[r] = reinterpret_cast<const v4i32*>(W + size_t(n) * K);
    }
#pragma unroll 1
    for (int i = 0; i < K / 512; i += G) {
        v4i32 w[G][R];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int r = 0; r < R; ++r) w[g][r] = carregar_peso<NT>(linhas[r] + (i + g) * ONDA + lane);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int k0 = ((i + g) * ONDA + lane) * 16;
            float xf[M][16];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4* px = reinterpret_cast<const uint4*>(x_lds + m * K + k0);
                const uint4 a = px[0], b = px[1];
                const uint32_t p[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    xf[m][2 * j] = __uint_as_float(p[j] << 16);
                    xf[m][2 * j + 1] = __uint_as_float(p[j] & 0xFFFF0000u);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float wf = float(int32_t(uint32_t(w[g][r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[m][r] = __builtin_fmaf(wf, xf[m][j], acc[m][r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n = linha0 + r;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = somar_onda(acc[m][r]);
            if (lane == 0 && n < N) escrever(m, n, s * escala[n]);
        }
    }
}

/**
 * GEMV W8A16 de R linhas por wave com a saída FP32 em y[m][n] (ver gemv_w8a16_onda_escrita).
 *
 * @tparam M ativações (1 a 4)
 * @tparam R linhas por wave
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam G pedaços de 512 B por linha carregados de uma vez
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 por linha [N]
 * @param x_lds ativação BF16 [M][K]
 * @param y saída FP32 [M][ld_y]
 * @param ld_y passo entre linhas de y
 * @param linha0 primeira das R linhas desta wave
 * @param N linhas do peso
 * @return void
 * @llmdoc Forma do microbench; o core usa a versão com escritor (publicação BF16 RNE).
 */
template <int M, int R, int K, int G>
__device__ __forceinline__ void gemv_w8a16_onda(const int8_t* __restrict__ W, const float* __restrict__ escala,
                                                const uint16_t* x_lds, float* __restrict__ y, int ld_y, int linha0,
                                                int N) {
    gemv_w8a16_onda_escrita<M, R, K, G>(W, escala, x_lds, linha0, N,
                                        [&](int m, int n, float v) { y[size_t(m) * ld_y + n] = v; });
}

/** Fragmento de 16 BF16 (bits) por lane, operando A ou B do WMMA wave32. */
typedef short v16i16 __attribute__((ext_vector_type(16)));
/** Acumulador FP32 do WMMA 16×16 em wave32 (8 por lane). */
typedef float v8f32 __attribute__((ext_vector_type(8)));

/**
 * Converte 16 INT8 (4 dwords) em 16 BF16 empacotados, exato.
 *
 * @param w 16 bytes do peso (elemento e no byte e)
 * @return fragmento com o elemento e na posição e
 * @llmdoc INT8 → FP32 (v_bfe_i32 + v_cvt_f32_i32) e metade alta do FP32 (|w| ≤ 127 tem ≤ 7 bits significativos,
 *     cabe exato no BF16); v_perm_b32 junta dois BF16 por dword.
 */
__device__ __forceinline__ v16i16 int8_para_bf16(v4i32 w) {
    v16i16 r;
    uint32_t* d = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
    for (int e = 0; e < 16; e += 2) {
        const uint32_t dw = uint32_t(w[e >> 2]);
        const uint32_t f0 = __float_as_uint(float(int32_t(dw << (24 - 8 * (e & 3))) >> 24));
        const uint32_t f1 = __float_as_uint(float(int32_t(dw << (24 - 8 * ((e + 1) & 3))) >> 24));
        d[e >> 1] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
    }
    return r;
}

/**
 * Rascunho de LDS do GEMM WMMA: fatia de KC colunas das M ativações BF16.
 *
 * @tparam M ativações (16, 32 ou 64)
 * @tparam KC colunas de K por fatia
 * @llmdoc Dois buffers (fatia atual e seguinte) de M · (KC + 8) · 2 bytes (~34 KB com M = 64 e KC = 128). As 8
 *     colunas de folga deslocam cada linha 4 bancos da LDS: sem elas as 16 linhas lidas juntas pelo operando A
 *     cairiam no mesmo banco.
 */
template <int M, int KC>
struct LDSGemmWMMA {
    static constexpr int PASSO = KC + 8;
    __attribute__((aligned(16))) uint16_t x[2][M][PASSO];
};

/**
 * Lê 16 BF16 (32 B) da LDS em duas cargas de 16 B.
 *
 * @param p endereço alinhado a 16 B
 * @return fragmento
 * @llmdoc Duas ds_load_b128; a linha da LDS tem passo de 16 B, não de 32 B.
 */
__device__ __forceinline__ v16i16 ler_fragmento(const uint16_t* p) {
    union {
        uint4 u[2];
        v16i16 v;
    } r;
    r.u[0] = reinterpret_cast<const uint4*>(p)[0];
    r.u[1] = reinterpret_cast<const uint4*>(p)[1];
    return r.v;
}

/**
 * GEMM W8A16 por WMMA BF16 de um bloco de NT threads: cada wave faz NTIL × 16 linhas do peso para as M ativações
 * numa faixa de K, y[m][n] = escala[n] · Σ_{k na faixa} W[n][k] · x[m][k].
 *
 * @tparam M ativações (múltiplo de 16, até 64)
 * @tparam K largura total da entrada (passo das linhas de W e de x)
 * @tparam KC colunas de K por fatia na LDS (múltiplo de 16)
 * @tparam NT threads do bloco (múltiplo de 32)
 * @tparam NTIL blocos de 16 linhas por wave (1 ou 2; com 2 o operando A lido da LDS serve aos dois)
 * @param W peso INT8 [N][K], linhas alinhadas a 16 B
 * @param escala escala FP32 por linha [N]
 * @param x ativação BF16 global [M][K], alinhada a 16 B
 * @param n0 primeira das NTIL × 16 linhas desta wave (n0 ≥ N: a wave só acompanha as barreiras)
 * @param N limite de linhas do peso (múltiplo de 16; o core passa o fim da faixa da tarefa)
 * @param k_ini início da faixa de K (múltiplo de KC)
 * @param k_n tamanho da faixa de K (múltiplo de KC)
 * @param lds rascunho de LDS do bloco
 * @param escrever escritor (m, n, valor FP32 já com a escala; a parcial da faixa de K quando o K é dividido)
 * @return void
 * @llmdoc Leiaute wave32 do WMMA 16×16×16: A (ativação) com a linha m = lane % 16 e B (peso) com a coluna
 *     n = lane % 16, 16 valores de k por lane, lanes 16–31 repetindo 0–15 (as cargas repetidas caem na mesma linha
 *     de cache); o acumulador da lane guarda a coluna lane % 16 nas linhas 2i + lane / 16. Esteira de uma fatia:
 *     o peso e a ativação da fatia c + 1 são pedidos (para registradores) antes da conta da fatia c, e a ativação
 *     alterna entre dois buffers de LDS, com uma barreira por fatia (a escrita no buffer da fatia c só acontece
 *     depois da barreira c − 1, que todas as waves só passam ao terminar a conta da fatia c − 2). Acumulação FP32 do
 *     próprio WMMA; a escala por linha entra no fim. A divisão de K (faixas em blocos diferentes, parciais somadas
 *     depois em ordem fixa) existe para o out_proj (2560 linhas = 160 waves) ocupar os 40 CUs.
 */
template <int M, int K, int KC, int NT, int NTIL, class Escrever>
__device__ __forceinline__ void gemm_w8a16_wmma_escrita(const int8_t* __restrict__ W, const float* __restrict__ escala,
                                                        const uint16_t* __restrict__ x, int n0, int N, int k_ini,
                                                        int k_n, LDSGemmWMMA<M, KC>& lds, Escrever escrever) {
    static_assert(M % 16 == 0 && M <= 64 && K % KC == 0 && KC % 16 == 0, "forma do GEMM WMMA");
    constexpr int MT = M / 16, PASSOS = KC / 16;
    const int lane = threadIdx.x & (ONDA - 1);
    const int l16 = lane & 15;
    const bool ativa = n0 < N;
    const v4i32* linha[NTIL];
#pragma unroll
    for (int u = 0; u < NTIL; ++u)
        linha[u] = reinterpret_cast<const v4i32*>(W + size_t(min(n0 + u * 16 + l16, N - 1)) * K + k_ini);
    v8f32 acc[NTIL][MT];
#pragma unroll
    for (int u = 0; u < NTIL; ++u)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[u][t] = v8f32{0, 0, 0, 0, 0, 0, 0, 0};
    constexpr int XQ = M * KC / 8;                 // uint4 da fatia de ativação
    constexpr int XPT = (XQ + NT - 1) / NT;        // uint4 por thread (a última rodada pode ficar parcial)
    const int nfatias = k_n / KC;
    v4i32 w[NTIL][PASSOS];
    uint4 xr[XPT];
    auto carregar_fatia = [&](int c, v4i32 (&wd)[NTIL][PASSOS], uint4 (&xd)[XPT]) {
        if (ativa) {
#pragma unroll
            for (int u = 0; u < NTIL; ++u)
#pragma unroll
                for (int s = 0; s < PASSOS; ++s) wd[u][s] = carregar_peso(linha[u] + (c * KC) / 16 + s);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int i = threadIdx.x + j * NT, m = i / (KC / 8), q = i % (KC / 8);
            if (XQ % NT == 0 || i < XQ) xd[j] = reinterpret_cast<const uint4*>(x + size_t(m) * K + k_ini + c * KC)[q];
        }
    };
    carregar_fatia(0, w, xr);
#pragma unroll 1
    for (int c = 0; c < nfatias; ++c) {
        auto& buf = lds.x[c & 1];
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int i = threadIdx.x + j * NT, m = i / (KC / 8), q = i % (KC / 8);
            if (XQ % NT == 0 || i < XQ) reinterpret_cast<uint4*>(&buf[m][0])[q] = xr[j];
        }
        v4i32 wp[NTIL][PASSOS];
        if (c + 1 < nfatias) carregar_fatia(c + 1, wp, xr);
        __syncthreads();
        if (ativa) {
#pragma unroll
            for (int s = 0; s < PASSOS; ++s) {
                v16i16 b[NTIL];
#pragma unroll
                for (int u = 0; u < NTIL; ++u) b[u] = int8_para_bf16(w[u][s]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const v16i16 a = ler_fragmento(&buf[t * 16 + l16][s * 16]);
#pragma unroll
                    for (int u = 0; u < NTIL; ++u)
                        acc[u][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[u], acc[u][t]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < NTIL; ++u)
#pragma unroll
            for (int s = 0; s < PASSOS; ++s) w[u][s] = wp[u][s];
    }
    if (!ativa) return;
#pragma unroll
    for (int u = 0; u < NTIL; ++u) {
        const int n = n0 + u * 16 + l16;
        const float e = escala[n];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) escrever(t * 16 + 2 * i + lane / 16, n, acc[u][t][i] * e);
    }
}

/**
 * GEMM W8A16 por WMMA de uma wave, sem LDS nem barreira: o operando A (ativação BF16) vem direto da memória global,
 * y[m][n] = escala[n] · Σ_k W[n][k] · x[m][k] para as NTIL × 16 linhas da wave.
 *
 * @tparam M ativações (múltiplo de 16, até 64)
 * @tparam K largura total da entrada (passo das linhas de W e de x)
 * @tparam KC colunas de K por volta da esteira (múltiplo de 16)
 * @tparam NTIL blocos de 16 linhas por wave
 * @param W peso INT8 [N][K], linhas alinhadas a 16 B
 * @param escala escala FP32 por linha [N]
 * @param x ativação BF16 global [M][K], alinhada a 16 B
 * @param n0 primeira das NTIL × 16 linhas desta wave (n0 ≥ N: a wave não faz nada)
 * @param N limite de linhas do peso (múltiplo de 16)
 * @param escrever escritor (m, n, valor FP32 já com a escala)
 * @return void
 * @llmdoc Mesma conta de gemm_w8a16_wmma_escrita (mesmo leiaute WMMA wave32, mesmas WMMA na mesma ordem sobre k:
 *     bits iguais); muda só o caminho do operando A: cada lane lê os seus 32 B da linha m = 16t + lane % 16 da
 *     memória global (em geral do L0/L2: x é pequeno e as 4 waves o leem) em vez da LDS. Esteira de uma volta: peso e
 *     ativação da volta c + 1 pedidos antes da conta da volta c. Para o kernel persistente, onde o CTA de 128 tem
 *     só 4 waves e a barreira por fatia do caminho por LDS domina com M ≥ 32.
 */
template <int M, int K, int KC, int NTIL, class Escrever>
__device__ __forceinline__ void gemm_w8a16_wmma_direta_escrita(const int8_t* __restrict__ W,
                                                               const float* __restrict__ escala,
                                                               const uint16_t* __restrict__ x, int n0, int N,
                                                               Escrever escrever) {
    static_assert(M % 16 == 0 && M <= 64 && K % KC == 0 && KC % 16 == 0, "forma do GEMM WMMA direto");
    constexpr int MT = M / 16, PASSOS = KC / 16, VOLTAS = K / KC;
    if (n0 >= N) return;
    const int lane = threadIdx.x & (ONDA - 1);
    const int l16 = lane & 15;
    const v4i32* linha[NTIL];
#pragma unroll
    for (int u = 0; u < NTIL; ++u)
        linha[u] = reinterpret_cast<const v4i32*>(W + size_t(min(n0 + u * 16 + l16, N - 1)) * K);
    const v4i32* xl[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xl[t] = reinterpret_cast<const v4i32*>(x + size_t(t * 16 + l16) * K);
    v8f32 acc[NTIL][MT];
#pragma unroll
    for (int u = 0; u < NTIL; ++u)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[u][t] = v8f32{0, 0, 0, 0, 0, 0, 0, 0};
    // Esteira sem desvio: a volta seguinte é pedida sempre (na última, a própria volta de novo, descartada), para os
    // registradores das duas voltas ficarem em VGPR (sem cópia condicional).
    v4i32 w[NTIL][PASSOS], xa[MT][2 * PASSOS];
#pragma unroll
    for (int u = 0; u < NTIL; ++u)
#pragma unroll
        for (int s = 0; s < PASSOS; ++s) w[u][s] = carregar_peso(linha[u] + s);
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 2 * PASSOS; ++j) xa[t][j] = xl[t][j];
#pragma unroll 1
    for (int c = 0; c < VOLTAS; ++c) {
        const int cn = c + 1 < VOLTAS ? c + 1 : c;
        v4i32 wp[NTIL][PASSOS], xp[MT][2 * PASSOS];
#pragma unroll
        for (int u = 0; u < NTIL; ++u)
#pragma unroll
            for (int s = 0; s < PASSOS; ++s) wp[u][s] = carregar_peso(linha[u] + (cn * KC) / 16 + s);
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < 2 * PASSOS; ++j) xp[t][j] = xl[t][(cn * KC) / 8 + j];
#pragma unroll
        for (int s = 0; s < PASSOS; ++s) {
            v16i16 b[NTIL];
#pragma unroll
            for (int u = 0; u < NTIL; ++u) b[u] = int8_para_bf16(w[u][s]);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const v16i16 a = __builtin_bit_cast(
                    v16i16, __builtin_shufflevector(xa[t][2 * s], xa[t][2 * s + 1], 0, 1, 2, 3, 4, 5, 6, 7));
#pragma unroll
                for (int u = 0; u < NTIL; ++u)
                    acc[u][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[u], acc[u][t]);
            }
        }
#pragma unroll
        for (int u = 0; u < NTIL; ++u)
#pragma unroll
            for (int s = 0; s < PASSOS; ++s) w[u][s] = wp[u][s];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < 2 * PASSOS; ++j) xa[t][j] = xp[t][j];
    }
#pragma unroll
    for (int u = 0; u < NTIL; ++u) {
        const int n = n0 + u * 16 + l16;
        const float e = escala[n];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) escrever(t * 16 + 2 * i + lane / 16, n, acc[u][t][i] * e);
    }
}

/**
 * GEMM W8A16 por WMMA com a saída FP32 em y[m][n] de passo N (ver gemm_w8a16_wmma_escrita).
 *
 * @tparam M ativações (múltiplo de 16, até 64)
 * @tparam K largura total da entrada
 * @tparam KC colunas de K por fatia na LDS
 * @tparam NT threads do bloco
 * @tparam NTIL blocos de 16 linhas por wave
 * @param W peso INT8 [N][K]
 * @param escala escala FP32 por linha [N]
 * @param x ativação BF16 global [M][K]
 * @param y saída FP32 [M][N]
 * @param n0 primeira linha desta wave
 * @param N linhas do peso
 * @param k_ini início da faixa de K
 * @param k_n tamanho da faixa de K
 * @param lds rascunho de LDS do bloco
 * @return void
 * @llmdoc Forma do microbench; o core usa a versão com escritor (publicação BF16 RNE).
 */
template <int M, int K, int KC, int NT, int NTIL>
__device__ __forceinline__ void gemm_w8a16_wmma(const int8_t* __restrict__ W, const float* __restrict__ escala,
                                                const uint16_t* __restrict__ x, float* __restrict__ y, int n0, int N,
                                                int k_ini, int k_n, LDSGemmWMMA<M, KC>& lds) {
    gemm_w8a16_wmma_escrita<M, K, KC, NT, NTIL>(W, escala, x, n0, N, k_ini, k_n, lds,
                                                [&](int m, int n, float v) { y[size_t(m) * N + n] = v; });
}



/**
 * Soma em ordem fixa as S parciais do GEMM com K dividido: y[i] = Σ_s parcial[s][i].
 *
 * @param parcial parciais FP32 [S][n]
 * @param S número de faixas de K
 * @param n elementos de cada parcial (M · N)
 * @param y saída FP32 [n]
 * @param i0 primeiro elemento desta thread
 * @param passo passo entre elementos da mesma thread
 * @return void
 * @llmdoc Ordem s = 0, 1, … sempre: o resultado não depende de quem terminou primeiro (sem atômicos).
 */
__device__ __forceinline__ void somar_parciais(const float* __restrict__ parcial, int S, size_t n,
                                               float* __restrict__ y, size_t i0, size_t passo) {
    for (size_t i = i0; i < n; i += passo) {
        float s = parcial[i];
        for (int p = 1; p < S; ++p) s += parcial[size_t(p) * n + i];
        y[i] = s;
    }
}

/**
 * Função logística em FP32.
 *
 * @param x valor
 * @return 1 / (1 + e^−x)
 * @llmdoc __expf (v_exp_f32 com fator log2 e); diferença de arredondamento dentro do contrato de tolerância.
 */
__device__ __forceinline__ float sigmoide(float x) { return 1.f / (1.f + __expf(-x)); }

/**
 * Softplus com o limiar 20 do torch.nn.functional.softplus.
 *
 * @param x valor
 * @return log(1 + e^x), ou x acima de 20
 * @llmdoc Igual ao padrão do PyTorch (beta 1, threshold 20).
 */
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

/**
 * Parâmetros fixos de uma camada GDN para a recorrência.
 *
 * @llmdoc Ponteiros de device; conv em FP32 [10240][4] (BF16 do checkpoint convertido sem perda).
 */
struct ParametrosGDN {
    const float* conv;    // [CANAIS_CONV][4]
    const float* alog;    // [CABECAS_V]
    const float* dtb;     // [CABECAS_V]
    const float* normw;   // [DIM]
};

/**
 * Soma de dois valores por todas as threads de um bloco de NT threads (NT múltiplo de 32).
 *
 * @tparam NT threads do bloco
 * @param v par de parcelas da thread
 * @param lds 2 · NT / 32 floats de LDS de rascunho, exclusivos desta redução
 * @return as duas somas, iguais em todas as threads
 * @llmdoc Duas barreiras: a primeira publica as somas das waves, a segunda protege a LDS para a próxima chamada.
 *     As duas somas vão na mesma passada (para uma soma só, passe 0 no segundo valor).
 */
template <int NT>
__device__ __forceinline__ float2 somar_bloco2(float2 v, float* lds) {
    constexpr int W = NT / ONDA;
    v.x = somar_onda(v.x);
    v.y = somar_onda(v.y);
    if constexpr (W == 1) return v;
    const int onda = threadIdx.x / ONDA;
    if ((threadIdx.x & (ONDA - 1)) == 0) lds[2 * onda] = v.x, lds[2 * onda + 1] = v.y;
    __syncthreads();
    float2 s = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < W; ++i) s.x += lds[2 * i], s.y += lds[2 * i + 1];
    __syncthreads();
    return s;
}

/**
 * Rascunho de LDS da recorrência de uma cabeça com P partes de k.
 *
 * @tparam P partes em que as 128 linhas k do estado se dividem (threads = 128 · P)
 * @llmdoc q e k crus (antes da normalização L2, que entra como escalar), parciais de Sᵀk e Sᵀq por parte e o
 *     rascunho das reduções de bloco.
 */
template <int P>
struct LDSRecorrencia {
    float q[DIM];
    float k[DIM];
    float parcial_kv[P][DIM];
    float parcial_o[P][DIM];
    float red[2 * P * DIM / ONDA];
};

/**
 * Recorrência delta de uma cabeça V de uma requisição, para T tokens em sequência, num bloco de 128 · P threads.
 *
 * @tparam T tokens da requisição neste passo (1, ou 4 no MTP)
 * @tparam P partes de k por coluna (2 ou 4; com 1 o estado de 128 VGPRs derrama para a scratch)
 * @param proj saída do in_proj FP32 [M][LINHAS_IN], linha do token t da requisição b em b·T + t
 * @param b requisição
 * @param h cabeça V (0 a 47)
 * @param p parâmetros fixos da camada
 * @param conv_ent histórico da conv de entrada [B][CANAIS_CONV][3]
 * @param conv_sai histórico da conv de saída [B][CANAIS_CONV][3] (buffer diferente do de entrada)
 * @param estado estado FP32 [B][48][128][128], lido e regravado no lugar
 * @param y saída BF16 [M][DV] (entrada do out_proj)
 * @param eps eps da norma RMS (1e-6 no checkpoint)
 * @param lds rascunho de LDS do bloco
 * @return void
 * @llmdoc A thread (j, parte) é a coluna V j nas linhas k [parte·128/P, (parte+1)·128/P): guarda essa fatia do
 *     estado em 128/P VGPRs do primeiro ao último token e grava uma vez no fim; Sᵀk e Sᵀq somam as P partes pela
 *     LDS. Toda thread faz a conv dos canais q, k e v de índice j (histórico em registradores entre os T tokens;
 *     redundante entre partes, é barato) e só a parte 0 publica q/k e grava o histórico. A normalização L2 de q e k
 *     entra como escalar no fim de cada produto (mesma conta da referência, outro arredondamento). Só a cabeça
 *     h ≡ 0 (mod 3) grava o histórico q/k da cabeça K; por isso conv_ent e conv_sai são buffers distintos
 *     (ping-pong por passo), senão uma cabeça irmã leria o histórico já avançado. Ordem igual à da referência:
 *     S ← S·e^g; erro = (v − Sᵀk)·β; S ← S + k·erroᵀ; o = Sᵀq; y = RMS(o)·w·sigmoid(z).
 */
template <int T, int P>
__device__ __forceinline__ void recorrencia_cabeca(const float* __restrict__ proj, int b, int h, ParametrosGDN p,
                                                   const float* __restrict__ conv_ent, float* __restrict__ conv_sai,
                                                   float* __restrict__ estado, uint16_t* __restrict__ y, float eps,
                                                   LDSRecorrencia<P>& lds) {
    constexpr int NT = DIM * P;
    constexpr int FATIA = DIM / P;
    const int j = threadIdx.x % DIM;
    const int parte = threadIdx.x / DIM;
    const int kh = h / (CABECAS_V / CABECAS_K);
    const int canal[3] = {kh * DIM + j, DK + kh * DIM + j, 2 * DK + h * DIM + j};
    float hist[3][HIST], wc[3][4];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float* hc = conv_ent + (size_t(b) * CANAIS_CONV + canal[c]) * HIST;
#pragma unroll
        for (int i = 0; i < HIST; ++i) hist[c][i] = hc[i];
        const float4 w4 = *reinterpret_cast<const float4*>(p.conv + size_t(canal[c]) * 4);
        wc[c][0] = w4.x; wc[c][1] = w4.y; wc[c][2] = w4.z; wc[c][3] = w4.w;
    }
    float* S_global = estado + ((size_t(b) * CABECAS_V + h) * DIM + parte * FATIA) * DIM + j;
    float S[FATIA];
#pragma unroll
    for (int i = 0; i < FATIA; ++i) S[i] = S_global[i * DIM];
    const float decaimento_base = -__expf(p.alog[h]);
    const float dtb = p.dtb[h], normw = p.normw[j];

#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float* pr = proj + size_t(b * T + t) * LINHAS_IN;
        float conv[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float novo = pr[canal[c]];
            float s = hist[c][0] * wc[c][0];
            s = __builtin_fmaf(hist[c][1], wc[c][1], s);
            s = __builtin_fmaf(hist[c][2], wc[c][2], s);
            s = __builtin_fmaf(novo, wc[c][3], s);
            conv[c] = s * sigmoide(s);
            hist[c][0] = hist[c][1];
            hist[c][1] = hist[c][2];
            hist[c][2] = novo;
        }
        if (parte == 0) lds.q[j] = conv[0], lds.k[j] = conv[1];
        const float2 n2 = somar_bloco2<NT>(parte == 0 ? float2{conv[0] * conv[0], conv[1] * conv[1]}
                                                      : float2{0.f, 0.f}, lds.red);
        const float escala_q = 0.08838834764831845f / sqrtf(n2.x + 1e-6f);   // 1/sqrt(128) da referência
        const float escala_k = 1.f / sqrtf(n2.y + 1e-6f);
        const float g = decaimento_base * softplus(pr[LINHA_A + h] + dtb);
        const float beta = sigmoide(pr[LINHA_B + h]);
        const float decai = __expf(g);
        const float* kf = lds.k + parte * FATIA;
        const float* qf = lds.q + parte * FATIA;
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < FATIA; ++i) {
            S[i] *= decai;
            kv = __builtin_fmaf(S[i], kf[i], kv);
        }
        if constexpr (P > 1) {
            lds.parcial_kv[parte][j] = kv;
            __syncthreads();
            kv = 0.f;
#pragma unroll
            for (int i = 0; i < P; ++i) kv += lds.parcial_kv[i][j];
        }
        const float erro_k = (conv[2] - kv * escala_k) * beta * escala_k;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < FATIA; ++i) {
            S[i] = __builtin_fmaf(kf[i], erro_k, S[i]);
            o = __builtin_fmaf(S[i], qf[i], o);
        }
        if constexpr (P > 1) {
            lds.parcial_o[parte][j] = o;
            __syncthreads();
            o = 0.f;
#pragma unroll
            for (int i = 0; i < P; ++i) o += lds.parcial_o[i][j];
        }
        o *= escala_q;
        const float media = somar_bloco2<NT>(float2{parte == 0 ? o * o : 0.f, 0.f}, lds.red).x * (1.f / DIM);
        if (parte == 0) {
            const float z = pr[LINHA_Z + h * DIM + j];
            const float saida = o * rsqrtf(media + eps) * normw * sigmoide(z);
            y[size_t(b * T + t) * DV + h * DIM + j] = f32_para_bf16(saida);
        }
    }
#pragma unroll
    for (int i = 0; i < FATIA; ++i) S_global[i * DIM] = S[i];
    if (parte) return;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (c < 2 && h % (CABECAS_V / CABECAS_K)) continue;
        float* hc = conv_sai + (size_t(b) * CANAIS_CONV + canal[c]) * HIST;
#pragma unroll
        for (int i = 0; i < HIST; ++i) hc[i] = hist[c][i];
    }
}

}  // namespace f3_gdn
