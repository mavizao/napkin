// lm_head W8A16 com argmax/top-k fundido no gfx1151.
//
// Responsabilidades:
// - cabeca_int8_topk: lm_head INT8 por canal [V][K] linha a linha (o leiaute da referência da F5), top-K por linha de
//   ativação fundido no mesmo kernel (ticket do último bloco);
// - cabeca_int8_topk pede os pesos da unidade seguinte e a escala da unidade corrente antes de calcular a corrente
//   (dois jogos de registradores alternados), sem mudar nenhuma conta.
//
// Chave do argmax: u6_chave/u6_melhor de ../argmax_chave.h (NaN vence, −0 == +0, empate pela menor coluna).
//
// @package megakernel.native.gfx1151.f3_saida
// @llmdoc Grid persistente; tiles de 16 linhas = 8 unidades de 2 linhas por wave. Saídas: ids/valores [M][TOPK].
#pragma once
#include "w8a16_device.h"
#include "../amostragem_espalhada_m16.h"
#include "../argmax_chave.h"
#include "../dimensoes_modelo.h"

namespace f3s {

constexpr int CAB_K = dimensoes_modelo::OCULTO;
constexpr int CAB_TILE = 16;
constexpr int CAB_RU = 2;
constexpr int CAB_BLOCO = 256;
constexpr int CAB_ONDAS_BLOCO = CAB_BLOCO / ONDA;

/** Saída do argmax/top-k: chave ordenada e coluna, [M][TOPK]. */
struct ResultadoCabeca {
    int32_t chave;
    uint32_t id;
};

/**
 * Insere (chave, id) na lista top-K ordenada da lane.
 * @param chv chaves (decrescentes)
 * @param ids colunas
 * @param k chave nova
 * @param id coluna nova
 * @return void
 * @llmdoc Comparações todas contra a lista antiga; seleção sem desvio.
 */
template <int TOPK>
__device__ __forceinline__ void inserir_topk(int32_t (&chv)[TOPK], uint32_t (&ids)[TOPK], int32_t k, uint32_t id) {
    bool melhor[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) melhor[j] = u6_melhor(k, id, chv[j], ids[j]);
#pragma unroll
    for (int j = TOPK - 1; j >= 0; --j) {
        if (melhor[j]) {
            const bool desce = j > 0 && melhor[j - 1];
            chv[j] = desce ? chv[j - 1] : k;
            ids[j] = desce ? ids[j - 1] : id;
        }
    }
}

/**
 * Junta as listas top-K das lanes do bloco por linha de ativação e, no último bloco, as dos blocos; grava a saída.
 * @param chv lista da lane
 * @param ids lista da lane
 * @param m linha de ativação da lane
 * @param unica lane é a réplica 0 do seu valor (só ela entra)
 * @param parcial global [gridDim][M][TOPK]
 * @param ticket contador global zerado
 * @param saida global [M][TOPK]
 * @return true no último bloco (depois de gravar a saída)
 * @llmdoc LDS: listas de 256 lanes; thread t < M junta a linha t. No último bloco, 256 threads juntam por fatias.
 */
template <int M, int TOPK>
__device__ bool juntar_topk(int32_t (&chv)[TOPK], uint32_t (&ids)[TOPK], int m, bool unica,
                            ResultadoCabeca* __restrict__ parcial, unsigned int* ticket,
                            ResultadoCabeca* __restrict__ saida) {
    __shared__ int32_t lchv[CAB_BLOCO * TOPK];
    __shared__ uint32_t lids[CAB_BLOCO * TOPK];
    __shared__ int lm[CAB_BLOCO];
    __shared__ bool ultimo;
    const int t = threadIdx.x;
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        lchv[t * TOPK + j] = chv[j];
        lids[t * TOPK + j] = ids[j];
    }
    lm[t] = unica ? m : -1;
    __syncthreads();
    if (t < M) {
        int32_t c[TOPK];
        uint32_t d[TOPK];
#pragma unroll
        for (int j = 0; j < TOPK; ++j) { c[j] = INT32_MIN; d[j] = 0xFFFFFFFFu; }
        for (int i = 0; i < CAB_BLOCO; ++i) {
            if (lm[i] != t) continue;
            for (int j = 0; j < TOPK; ++j) inserir_topk<TOPK>(c, d, lchv[i * TOPK + j], lids[i * TOPK + j]);
        }
        for (int j = 0; j < TOPK; ++j) parcial[(blockIdx.x * M + t) * TOPK + j] = {c[j], d[j]};
    }
    if (!ultimo_bloco(ticket, &ultimo)) return false;
    // Último bloco: thread t junta a linha m = t / (256/M), blocos b ≡ t mod (256/M).
    constexpr int POR_M = CAB_BLOCO / M;
    const int mm = t / POR_M, fat = t - mm * POR_M;
    int32_t c[TOPK];
    uint32_t d[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) { c[j] = INT32_MIN; d[j] = 0xFFFFFFFFu; }
    if (mm < M) {
        for (int b = fat; b < int(gridDim.x); b += POR_M) {
            for (int j = 0; j < TOPK; ++j) {
                const ResultadoCabeca* p = parcial + (b * M + mm) * TOPK + j;
                inserir_topk<TOPK>(c, d, ler_coerente(&p->chave), ler_coerente(&p->id));
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        lchv[t * TOPK + j] = c[j];
        lids[t * TOPK + j] = d[j];
    }
    __syncthreads();
    if (t < M) {
        int32_t e[TOPK];
        uint32_t f[TOPK];
#pragma unroll
        for (int j = 0; j < TOPK; ++j) { e[j] = INT32_MIN; f[j] = 0xFFFFFFFFu; }
        for (int i = t * POR_M; i < (t + 1) * POR_M; ++i)
            for (int j = 0; j < TOPK; ++j) inserir_topk<TOPK>(e, f, lchv[i * TOPK + j], lids[i * TOPK + j]);
        for (int j = 0; j < TOPK; ++j) saida[t * TOPK + j] = {e[j], f[j]};
    }
    return true;
}

/**
 * Cargas de 16 B por lane numa unidade de RU linhas INT8 de K colunas.
 * @return RU·(K/16)/ONDA, o NL de unidade_int8_linhas
 * @llmdoc Constante de compilação; 10 na cabeça (K 2560, RU 2).
 */
template <int K, int RU>
constexpr int cargas_unidade_int8() {
    return RU * (K / 16) / ONDA;
}

/**
 * Pede os pesos INT8 de uma unidade de RU linhas, nas mesmas cargas e na mesma ordem de unidade_int8_linhas.
 * @param w início da unidade (RU·K bytes contíguos)
 * @param lane lane da onda
 * @param qv saída: as cargas de 16 B da lane
 * @return void
 * @llmdoc Só pede: os valores ficam em voo até o primeiro uso em calcular_unidade_int8, e o chamador intercala o
 *     cálculo da unidade anterior entre o pedido e o uso.
 */
template <int K, int RU>
__device__ __forceinline__ void pedir_unidade_int8(const uint8_t* __restrict__ w, int lane,
                                                   uint4 (&qv)[cargas_unidade_int8<K, RU>()]) {
#pragma unroll
    for (int i = 0; i < cargas_unidade_int8<K, RU>(); ++i) qv[i] = reinterpret_cast<const uint4*>(w)[lane + ONDA * i];
}

/**
 * Calcula uma unidade de RU linhas a partir dos pesos já pedidos por pedir_unidade_int8.
 * @param qv cargas de 16 B da lane (pedir_unidade_int8)
 * @param xs ativação F16 na LDS [M][K/2], leiaute de carregar_ativacao<M, K, 16>
 * @param lane lane da onda
 * @param acc saída [RU·M], índice r·M + m (zerado aqui)
 * @return void
 * @llmdoc É o texto de unidade_int8_linhas depois das cargas, com a linha m em xs + m·K/2 (como unidade_int8): as
 *     mesmas conversões exatas, os mesmos 8 dot2 por fatia na mesma ordem e a mesma soma no acumulador, logo os
 *     mesmos bits. O sched_barrier por fatia é o mesmo; aqui ele também segura, antes do cálculo, os pedidos da
 *     unidade seguinte que o chamador fez.
 */
template <int K, int RU, int M>
__device__ __forceinline__ void calcular_unidade_int8(const uint4 (&qv)[cargas_unidade_int8<K, RU>()],
                                                      const uint32_t* xs, int lane, float (&acc)[RU * M]) {
    constexpr int FPL = K / 16;
    constexpr int NC = RU * FPL;
    static_assert(K % 16 == 0 && NC % ONDA == 0, "unit must cover whole wave loads");
    constexpr int NL = NC / ONDA;
    const uint32_t* linhas[M];
#pragma unroll
    for (int m = 0; m < M; ++m) linhas[m] = xs + m * (K / 2);
#pragma unroll
    for (int j = 0; j < RU * M; ++j) acc[j] = 0.f;
#pragma unroll
    for (int i = 0; i < NL; ++i) {
        const int c = lane + ONDA * i;
        const int ra = (ONDA * i) / FPL, rb = (ONDA * i + ONDA - 1) / FPL;
        const int r = c / FPL, kc = c - r * FPL;
        meio2 wq[8];
        int8x4_para_meio2(qv[i].x, wq[0], wq[1]);
        int8x4_para_meio2(qv[i].y, wq[2], wq[3]);
        int8x4_para_meio2(qv[i].z, wq[4], wq[5]);
        int8x4_para_meio2(qv[i].w, wq[6], wq[7]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(linhas[m]) + kc;
            const uint4 x0 = xp[0], x1 = xp[K / 16];
            float p = 0.f;
            p = dot2(wq[0], como_meio2(x0.x), p);
            p = dot2(wq[1], como_meio2(x0.y), p);
            p = dot2(wq[2], como_meio2(x0.z), p);
            p = dot2(wq[3], como_meio2(x0.w), p);
            p = dot2(wq[4], como_meio2(x1.x), p);
            p = dot2(wq[5], como_meio2(x1.y), p);
            p = dot2(wq[6], como_meio2(x1.z), p);
            p = dot2(wq[7], como_meio2(x1.w), p);
            if (ra == rb) {
                acc[ra * M + m] += p;
            } else {
                const bool b = r == rb;
                acc[ra * M + m] += b ? 0.f : p;
                acc[rb * M + m] += b ? p : 0.f;
            }
        }
        __builtin_amdgcn_sched_barrier(0);  // impede o compilador de antecipar as leituras da LDS de todas as fatias
    }
}

/**
 * lm_head INT8 linha a linha [V][K] com top-K fundido por linha de ativação.
 * @param q pesos INT8 [V][K]
 * @param escala FP32 [V]
 * @param x ativação BF16 [M][K]
 * @param v_linhas V (múltiplo de 16)
 * @param parcial trabalho [gridDim][M][TOPK]
 * @param ticket contador zerado
 * @param saida [M][TOPK] (chave ordenada, coluna)
 * @param sorteio como pontuar a linha; `SEM_SORTEIO` compara os próprios logits
 * @param logits com LOGITS, destino FP32 [V] dos logits, na mesma leitura dos pesos; sem LOGITS, não é lido
 * @return void
 * @llmdoc Cada wave anda tiles de 16 linhas (8 unidades de 2) com passo do total de waves; logit = s·Σ q·x em FP32.
 *     As unidades andam aos pares em dois jogos de registradores: a escala da
 *     unidade corrente e os pesos da seguinte (a do mesmo ladrilho ou a primeira do próximo ladrilho da wave) são
 *     pedidos antes de calcular a corrente, e o laço não espera mais a memória a cada unidade. As unidades, as contas,
 *     a escala de cada logit e a ordem das inserções no top-K são as mesmas: bits iguais.
 */
template <int M, int TOPK, bool LOGITS = false>
__global__ void __launch_bounds__(CAB_BLOCO) cabeca_int8_topk(const uint8_t* __restrict__ q,
                                                              const float* __restrict__ escala,
                                                              const uint16_t* __restrict__ x, int v_linhas,
                                                              ResultadoCabeca* __restrict__ parcial,
                                                              unsigned int* ticket, ResultadoCabeca* __restrict__ saida,
                                                              megakernel::amostragem::SorteioDaLinha sorteio,
                                                              float* __restrict__ logits) {
    static_assert(M == 1, "the sampling position belongs to a single activation row");
    __shared__ uint32_t xs[M * CAB_K / 2];
    carregar_ativacao<M, CAB_K, 16>(x, xs);
    auto pontuar = [&](float logit, uint32_t linha) __attribute__((always_inline)) {
        using namespace megakernel::amostragem;
        return u6_chave(pontos_sorteio(sorteio, logit, ruido_sorteio(sorteio, linha)));
    };
    const int lane = threadIdx.x & 31;
    const int onda = blockIdx.x * CAB_ONDAS_BLOCO + (threadIdx.x >> 5);
    const int ondas = gridDim.x * CAB_ONDAS_BLOCO;
    constexpr int V = CAB_RU * M;
    const int idx = indice_borboleta<V>(lane);
    const int r = idx / M, m = idx - r * M;
    const bool unica = (lane & ((ONDA / V) - 1)) == 0;
    int32_t chv[TOPK];
    uint32_t ids[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) { chv[j] = INT32_MIN; ids[j] = 0xFFFFFFFFu; }
    auto registrar = [&](float logit, uint32_t linha) __attribute__((always_inline)) {
        if constexpr (LOGITS) {
            if (unica) logits[linha] = logit;
        }
        inserir_topk<TOPK>(chv, ids, pontuar(logit, linha), linha);
    };
    const int tiles = v_linhas / CAB_TILE;
    constexpr int NL = cargas_unidade_int8<CAB_K, CAB_RU>();
    constexpr int UNIDADES = CAB_TILE / CAB_RU;
    static_assert(UNIDADES % 2 == 0, "the tile units advance in pairs");
    if (onda < tiles) {
        uint4 jogoA[NL], jogoB[NL];
        pedir_unidade_int8<CAB_K, CAB_RU>(q + uint64_t(onda) * CAB_TILE * CAB_K, lane, jogoA);
        for (int t = onda; t < tiles; t += ondas) {
#pragma unroll 1
            for (int u = 0; u < UNIDADES; u += 2) {
                const int base = t * CAB_TILE + u * CAB_RU;
                const float escalaA = escala[base + r];
                pedir_unidade_int8<CAB_K, CAB_RU>(q + uint64_t(base + CAB_RU) * CAB_K, lane, jogoB);
                float accA[V];
                calcular_unidade_int8<CAB_K, CAB_RU, M>(jogoA, xs, lane, accA);
                reduzir_borboleta<V>(accA, lane);
                registrar(accA[0] * escalaA, uint32_t(base + r));
                const float escalaB = escala[base + CAB_RU + r];
                const bool mesmoLadrilho = u + 2 < UNIDADES;
                if (mesmoLadrilho || t + ondas < tiles) {
                    const int seguinte = mesmoLadrilho ? base + 2 * CAB_RU : (t + ondas) * CAB_TILE;
                    pedir_unidade_int8<CAB_K, CAB_RU>(q + uint64_t(seguinte) * CAB_K, lane, jogoA);
                }
                float accB[V];
                calcular_unidade_int8<CAB_K, CAB_RU, M>(jogoB, xs, lane, accB);
                reduzir_borboleta<V>(accB, lane);
                registrar(accB[0] * escalaB, uint32_t(base + CAB_RU + r));
            }
        }
    }
    juntar_topk<M, TOPK>(chv, ids, m, unica, parcial, ticket, saida);
}

}  // namespace f3s
