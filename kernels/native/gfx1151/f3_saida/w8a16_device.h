// F3-saída (porte 395, gfx1151 RDNA 3.5, wave32): primitivas de device do GEMV W8A16 sem MFMA.
//
// Responsabilidades:
// - desquant INT8 -> F16 exato em VALU (v_perm_b32 com o número mágico 0x64xx e v_pk_add_f16), e nibble -> F16
//   pelos planos alto/baixo da poda (v_and_or_b32 + v_pk_add_f16);
// - produto em v_dot2_f32_f16 (F16 x F16 com acumulador FP32), a ativação BF16 convertida uma vez para F16 na LDS;
// - redução de V valores por lane em wave32 por borboleta (V - 1 trocas no lugar de 5·V), com o índice do valor
//   que cada lane guarda no fim;
// - carimbo REALTIME de 100 MHz (__builtin_readsteadycounter; não há s_memrealtime no gfx1151) por bloco;
// - ticket do último bloco (redução final dentro do mesmo kernel) com leitura coerente no L2;
// - primitivas WMMA do lote real (lm_head B7.2 e cabeça podada do draft B7.4), usadas pelo persistente só quando a
//   propriedade do modelo liga o lote real (Qwen3.8-Flash-Next); no Qwen4 e na DLL ficam sem chamada e sem código.
//
// Contrato numérico: o peso INT8 vira F16 exato (|q| <= 127); a ativação BF16 vira F16 exata na faixa normal do F16
// (|x| em [2^-14, 65504]); abaixo disso o erro absoluto é < 2^-25 por elemento. O acumulador é FP32 e a escala por
// canal entra depois do produto escalar (permitido pelo @llmdoc de desquantizar_int8_por_canal da F5).
//
// @package megakernel.native.gfx1151.f3_saida
// @llmdoc Sem dependência dos headers do core; o includer traz hip_runtime. Arquivo novo da frente F3-saída.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace f3s {

typedef _Float16 meio2 __attribute__((ext_vector_type(2)));
constexpr int ONDA = 32;

/**
 * Reinterpreta 32 bits como par F16.
 * @param u palavra com dois F16
 * @return meio2
 * @llmdoc bit_cast, sem conversão.
 */
__device__ __forceinline__ meio2 como_meio2(uint32_t u) { return __builtin_bit_cast(meio2, u); }

/**
 * Quatro INT8 (uma palavra) -> dois pares F16 exatos.
 * @param w palavra com q0..q3 (byte 0 = menor k)
 * @param a saída (q0, q1)
 * @param b saída (q2, q3)
 * @return void
 * @llmdoc u = q + 128 (xor 0x80); v_perm_b32 monta 0x64uu = 1024 + u em F16; subtrai 1152 (exato).
 */
__device__ __forceinline__ void int8x4_para_meio2(uint32_t w, meio2& a, meio2& b) {
    const uint32_t u = w ^ 0x80808080u;
    const meio2 desloc = {(_Float16)-1152.0f, (_Float16)-1152.0f};
    a = como_meio2(__builtin_amdgcn_perm(0x64646464u, u, 0x04010400u)) + desloc;
    b = como_meio2(__builtin_amdgcn_perm(0x64646464u, u, 0x04030402u)) + desloc;
}

/**
 * Par de nibbles p (k = 2p, 2p+1) de uma palavra do plano -> (1024 + n0, 1024 + n1) em F16.
 * @param w palavra do plano (8 nibbles, leiaute de f3_saida_prova.py)
 * @return meio2 com o deslocamento 1024 ainda somado
 * @llmdoc (w >> 4p) & 0x000F000F | 0x64006400.
 */
template <int P>
__device__ __forceinline__ meio2 nibbles_par(uint32_t w) {
    return como_meio2(((w >> (4 * P)) & 0x000F000Fu) | 0x64006400u);
}

/**
 * Produto escalar de dois pares F16 acumulado em FP32 (v_dot2_f32_f16).
 * @param a par de pesos
 * @param x par de ativações
 * @param c acumulador
 * @return c + a0·x0 + a1·x1
 * @llmdoc Produto F16 x F16 exato em FP32; um arredondamento por instrução.
 */
__device__ __forceinline__ float dot2(meio2 a, meio2 x, float c) { return __builtin_amdgcn_fdot2(a, x, c, false); }

/**
 * Valor da lane l ^ D na wave32, sem passar pela LDS.
 * @param v valor da lane
 * @return valor da lane l ^ D
 * @llmdoc D < 16: DPP row_xmask:D (VALU pura, dentro da linha de 16 lanes); D = 16: v_permlanex16_b32 (troca as
 *     duas linhas de 16). Substitui o __shfl_xor, que no gfx11 vira ds_bpermute_b32 (guia de-para §1.3).
 */
template <int D>
__device__ __forceinline__ float trocar_xor(float v) {
    static_assert(D == 1 || D == 2 || D == 4 || D == 8 || D == 16, "xor de wave32");
    const int i = __float_as_int(v);
    if constexpr (D < 16)
        return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x160 + D, 0xf, 0xf, false));
    else
        return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
}

/**
 * trocar_xor com a distância em tempo de execução (constante depois do desenrolar dos laços em potência de 2).
 * @param v valor da lane
 * @param d distância (1, 2, 4, 8 ou 16)
 * @return valor da lane l ^ d
 * @llmdoc Só para laços desenrolados (`#pragma unroll`), onde d vira constante e os desvios somem.
 */
__device__ __forceinline__ float trocar_xor_d(float v, int d) {
    if (d == 16) return trocar_xor<16>(v);
    if (d == 8) return trocar_xor<8>(v);
    if (d == 4) return trocar_xor<4>(v);
    if (d == 2) return trocar_xor<2>(v);
    return trocar_xor<1>(v);
}

/**
 * Redução em borboleta de V valores por lane na wave32: no fim, v[0] da lane l é a soma da wave do valor
 * indice_borboleta<V>(l).
 * @param v valores por lane (destruídos)
 * @param lane índice da lane (0..31)
 * @return void
 * @llmdoc V potência de 2 até 32: V - 1 + (5 - log2 V) trocas por trocar_xor (DPP row_xmask e v_permlanex16, sem
 *     ds_bpermute no laço quente). A lane com o bit de deslocamento o ligado fica com a metade alta em cada passo.
 *     As trocas só movem dados: as somas são as mesmas da versão __shfl_xor (bits iguais).
 */
template <int V>
__device__ __forceinline__ void reduzir_borboleta(float (&v)[V], int lane) {
    static_assert(V >= 1 && V <= 32 && (V & (V - 1)) == 0, "V potência de 2 até 32");
    int n = V;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (n > 1) {
            const int metade = n / 2;
            const bool alto = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < V / 2; ++i) {
                if (i < metade) {
                    const float envia = alto ? v[i] : v[i + metade];
                    const float fica = alto ? v[i + metade] : v[i];
                    v[i] = fica + trocar_xor_d(envia, o);
                }
            }
            n = metade;
        } else {
            v[0] += trocar_xor_d(v[0], o);
        }
    }
}

/**
 * Índice do valor que a lane guarda depois de reduzir_borboleta<V>.
 * @param lane índice da lane
 * @return índice em [0, V)
 * @llmdoc Bits 16, 8, 4, ... da lane, do mais alto ao mais baixo, até log2 V bits.
 */
template <int V>
__device__ __forceinline__ int indice_borboleta(int lane) {
    int idx = 0, n = V;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (n > 1) {
            n >>= 1;
            if (lane & o) idx += n;
        }
    }
    return idx;
}

/**
 * Máximo em wave32 entre as lanes que diferem no bit 16 (as duas metades de linha da borboleta).
 * @param x valor
 * @return máximo das duas metades
 * @llmdoc Uma troca.
 */
__device__ __forceinline__ float max_meias(float x) { return fmaxf(x, trocar_xor<16>(x)); }

/**
 * Relógio REALTIME de 100 MHz do gfx1151.
 * @return contagem de 10 ns
 * @llmdoc s_sendmsg_rtn_b64 MSG_RTN_GET_REALTIME (F0: único relógio confiável no WSL).
 */
__device__ __forceinline__ uint64_t agora() { return __builtin_readsteadycounter(); }

/** Carimbos do microbench: [0] menor início entre blocos, [1] maior fim, [2] execuções (sentinela). */
struct Carimbos {
    unsigned long long inicio, fim, execucoes, livre;
};

/**
 * Marca o início do bloco (menor início do kernel).
 * @param c carimbos globais (ou nullptr)
 * @return void
 * @llmdoc Só a thread 0.
 */
__device__ __forceinline__ void carimbar_inicio(Carimbos* c) {
    if (c && threadIdx.x == 0) atomicMin(&c->inicio, (unsigned long long)agora());
}

/**
 * Marca o fim do bloco (maior fim do kernel).
 * @param c carimbos globais (ou nullptr)
 * @return void
 * @llmdoc Chamar depois do último __syncthreads do bloco.
 */
__device__ __forceinline__ void carimbar_fim(Carimbos* c) {
    if (c && threadIdx.x == 0) atomicMax(&c->fim, (unsigned long long)agora());
}

/**
 * Ticket do último bloco: devolve true no bloco que terminou por último (todas as escritas anteriores visíveis).
 * @param ticket contador global zerado (o último bloco o rezera)
 * @param flag_lds bool na LDS
 * @return true só no último bloco
 * @llmdoc __threadfence antes do atomicAdd; o último bloco lê os parciais com ler_coerente.
 */
__device__ __forceinline__ bool ultimo_bloco(unsigned int* ticket, bool* flag_lds) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int antes = atomicAdd(ticket, 1u);
        *flag_lds = antes == gridDim.x - 1;
        if (*flag_lds) *ticket = 0u;
    }
    __syncthreads();
    if (*flag_lds) __threadfence();
    return *flag_lds;
}

/**
 * Leitura coerente (escopo agente, passa do L0/GL1 ao L2) de um inteiro de 32 bits.
 * @param p endereço global
 * @return valor
 * @llmdoc Para parciais escritos por outros blocos.
 */
template <typename T>
__device__ __forceinline__ T ler_coerente(const T* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/**
 * Copia M linhas de ativação BF16 [M][K] para a LDS em F16 (pares) e calcula Σx e ‖x‖ por linha.
 * @param x ativação global BF16 (bits uint16) [M][K]
 * @param xs ponteiro de LDS de cada linha m ([K/2] palavras, par F16), no leiaute intercalado de SUB
 * @param soma LDS [M] (Σx, em FP32 sobre o valor F16) ou nullptr
 * @param norma LDS [M] (‖x‖) ou nullptr
 * @param red LDS de trabalho [2·M·(blockDim/32)] floats
 * @return void
 * @llmdoc Linhas em ponteiros separados para o core repartir as M linhas entre regiões da LDS (arena e FOLHA); a
 *     conta é a mesma da versão contígua. Termina com __syncthreads. BF16 -> F32 por deslocamento e F32 -> F16 RNE. Leiaute: a fatia de SUB k da lane
 *     c (c = k / SUB) tem SUB/8 blocos de 8 k (16 B); o bloco j da fatia c fica no uint4 j·(K/SUB) + c da linha, para
 *     lanes vizinhas lerem 16 B vizinhos (sem conflito de banco na LDS).
 */
template <int M, int K, int SUB>
__device__ __forceinline__ void carregar_ativacao_linhas(const uint16_t* __restrict__ x, uint32_t* const (&xs)[M],
                                                         float* soma, float* norma, float* red) {
    static_assert(SUB == 16 || SUB == 32, "fatia de 16 (INT8) ou 32 (planos) k");
    const int t = threadIdx.x, nt = blockDim.x;
    float s[M], q[M];
#pragma unroll
    for (int m = 0; m < M; ++m) s[m] = q[m] = 0.f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int i = t; i < K / 2; i += nt) {
            const uint32_t par = reinterpret_cast<const uint32_t*>(x + m * K)[i];
            const float a = __uint_as_float(par << 16), b = __uint_as_float(par & 0xFFFF0000u);
            const meio2 h = {(_Float16)a, (_Float16)b};
            const int k = 2 * i, c = k / SUB, j = (k % SUB) / 8;
            xs[m][(j * (K / SUB) + c) * 4 + (k % 8) / 2] = __builtin_bit_cast(uint32_t, h);
            const float fa = float(h.x), fb = float(h.y);
            s[m] += fa + fb;
            q[m] += fa * fa + fb * fb;
        }
    }
    if (soma || norma) {
        const int lane = t & 31, w = t >> 5, nw = nt >> 5;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            for (int o = 16; o >= 1; o >>= 1) {
                s[m] += __shfl_xor(s[m], o);
                q[m] += __shfl_xor(q[m], o);
            }
            if (lane == 0) {
                red[(2 * m) * nw + w] = s[m];
                red[(2 * m + 1) * nw + w] = q[m];
            }
        }
        __syncthreads();
        if (t < M) {
            float a = 0.f, b = 0.f;
            for (int i = 0; i < nw; ++i) {
                a += red[(2 * t) * nw + i];
                b += red[(2 * t + 1) * nw + i];
            }
            if (soma) soma[t] = a;
            if (norma) norma[t] = sqrtf(b);
        }
    }
    __syncthreads();
}

/**
 * Copia V linhas individuais de ativação BF16 (uma por vaga do lote) para a LDS em F16 no leiaute de
 * carregar_ativacao_linhas<V, K, SUB>, com uma única barreira.
 *
 * @tparam V número de vagas (2, 3 ou 4)
 * @tparam K largura da entrada (múltiplo de SUB)
 * @tparam SUB sub-bloco de permutação da LDS (16 para unidade_int8_linhas)
 * @param x ponteiros de ativação BF16 de cada vaga [V] (1 linha de K elementos por vaga)
 * @param xs ponteiros de LDS de cada vaga [V] ([K/2] palavras F16)
 * @return void
 * @llmdoc B7.4: preserva exatamente o leiaute e a conversão BF16 -> FP32 -> F16 de carregar_ativacao_linhas, sem
 *   copiar ativações para buffer contíguo na VRAM (δ = 0).
 */
template <int V, int K, int SUB>
__device__ __forceinline__ void carregar_ativacao_linhas_vagas(const uint16_t* const (&x)[V],
                                                               uint32_t* const (&xs)[V]) {
    const int t = int(threadIdx.x), nt = int(blockDim.x);
#pragma unroll
    for (int v = 0; v < V; ++v) {
        for (int i = t; i < K / 2; i += nt) {
            const uint32_t par = reinterpret_cast<const uint32_t*>(x[v])[i];
            const float a = __uint_as_float(par << 16), b = __uint_as_float(par & 0xFFFF0000u);
            const meio2 h = {(_Float16)a, (_Float16)b};
            const int k = 2 * i, c = k / SUB, j = (k % SUB) / 8;
            xs[v][(j * (K / SUB) + c) * 4 + (k % 8) / 2] = __builtin_bit_cast(uint32_t, h);
        }
    }
    __syncthreads();
}

/**
 * Copia M linhas de ativação BF16 [M][K] para a LDS contígua [M][K/2] (ver carregar_ativacao_linhas).
 * @param x ativação global BF16 (bits uint16) [M][K]
 * @param xs LDS [M][K/2] palavras (par F16)
 * @param soma LDS [M] ou nullptr
 * @param norma LDS [M] ou nullptr
 * @param red LDS de trabalho [2·M·(blockDim/32)] floats
 * @return void
 * @llmdoc Linha m em xs + m·K/2.
 */
template <int M, int K, int SUB>
__device__ __forceinline__ void carregar_ativacao(const uint16_t* __restrict__ x, uint32_t* xs, float* soma,
                                                  float* norma, float* red) {
    uint32_t* linhas[M];
#pragma unroll
    for (int m = 0; m < M; ++m) linhas[m] = xs + m * (K / 2);
    carregar_ativacao_linhas<M, K, SUB>(x, linhas, soma, norma, red);
}

/**
 * Uma unidade de RU linhas INT8 linha a linha [RU][K] contíguas: acumula Σ q·x por (linha, m) na lane.
 * @param w início da unidade (RU·K bytes contíguos)
 * @param xs ponteiro de LDS de cada linha m da ativação F16 ([K/2]), leiaute de carregar_ativacao_linhas<M, K, 16>
 * @param lane lane da wave
 * @param acc saída [RU·M], índice r·M + m (zerado aqui)
 * @return void
 * @llmdoc Fatia de 16 B (16 k) por lane e por carga; RU·K/16 fatias por unidade, múltiplo de 32. Quando uma carga
 *     cruza duas linhas (K/16 não múltiplo de 32), a lane escolhe a linha por seleção.
 */
template <int K, int RU, int M>
__device__ __forceinline__ void unidade_int8_linhas(const uint8_t* __restrict__ w, const uint32_t* const (&xs)[M],
                                                    int lane, float (&acc)[RU * M]) {
    constexpr int FPL = K / 16;          // fatias por linha
    constexpr int NC = RU * FPL;         // fatias por unidade
    static_assert(K % 16 == 0 && NC % ONDA == 0, "unidade precisa cobrir cargas inteiras da wave");
    constexpr int NL = NC / ONDA;
    uint4 qv[NL];
#pragma unroll
    for (int i = 0; i < NL; ++i) qv[i] = reinterpret_cast<const uint4*>(w)[lane + ONDA * i];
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
            const uint4* xp = reinterpret_cast<const uint4*>(xs[m]) + kc;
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
 * Uma unidade de RU linhas INT8 linha a linha [RU][K] contíguas com ativação BF16 lida da memória global (L0/GL1/L2),
 * convertida na hora para F16 RNE sem passar pela LDS.
 *
 * @tparam K largura da entrada (múltiplo de 512 quando RU = 1, ou múltiplo de 256 quando RU = 2)
 * @tparam RU linhas de peso por unidade
 * @tparam M linhas de ativação (ex.: 8 ou 16)
 * @param w início da unidade (RU·K bytes contíguos)
 * @param x ativação global BF16 [M][K]
 * @param lane lane da wave
 * @param acc saída [RU·M], índice r·M + m (zerado aqui)
 * @return void
 * @llmdoc A2.4: carrega cada linha de peso INT8 uma única vez para todos os M tokens sem depender de LDS (0 B LDS,
 *     0 barreiras). Usa exatamente a mesma conversão BF16 -> FP32 -> F16 RNE de carregar_ativacao_linhas e a mesma
 *     sequência de 8 v_dot2_f32_f16 + soma por fatia c crescente de unidade_int8_linhas (δ = 0 exato).
 */
template <int K, int RU, int M>
__device__ __forceinline__ void unidade_int8_global_bf16(const uint8_t* __restrict__ w, const uint16_t* __restrict__ x,
                                                         int lane, float (&acc)[RU * M]) {
    constexpr int FPL = K / 16;          // fatias de 16 elementos por linha
    constexpr int NC = RU * FPL;         // fatias por unidade
    static_assert(K % 16 == 0 && NC % ONDA == 0, "unidade precisa cobrir cargas inteiras da wave");
    constexpr int NL = NC / ONDA;
    const uint4* wv = reinterpret_cast<const uint4*>(w);
#pragma unroll
    for (int j = 0; j < RU * M; ++j) acc[j] = 0.f;
    // Pré-carrega 1 fatia à frente em vez de manter NL * uint4 vivos simultaneamente, mantendo VGPRs abaixo do teto
    // de spill da ABI mesmo para M = 16 (mesma ordem crescente i = 0..NL-1, δ = 0).
    uint4 q_prox = wv[lane];
#pragma unroll 1
    for (int i = 0; i < NL; ++i) {
        const uint4 q_atual = q_prox;
        if (i + 1 < NL) q_prox = wv[lane + ONDA * (i + 1)];
        const int c = lane + ONDA * i;
        const int r = (RU == 1) ? 0 : (c / FPL);
        const int kc = (RU == 1) ? c : (c - r * FPL);
        meio2 wq[8];
        int8x4_para_meio2(q_atual.x, wq[0], wq[1]);
        int8x4_para_meio2(q_atual.y, wq[2], wq[3]);
        int8x4_para_meio2(q_atual.z, wq[4], wq[5]);
        int8x4_para_meio2(q_atual.w, wq[6], wq[7]);
        // Processa M em fatias de 4 tokens com sched_barrier entre fatias para evitar acúmulo de cargas x em VGPR
#pragma unroll
        for (int m0 = 0; m0 < M; m0 += 4) {
#pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const int m = m0 + dm;
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(m) * K + size_t(kc) * 16);
                    const uint4 x0 = xp[0], x1 = xp[1];
                    const uint32_t pars[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    float p = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float a = __uint_as_float(pars[j] << 16);
                        const float b = __uint_as_float(pars[j] & 0xFFFF0000u);
                        const meio2 h = {(_Float16)a, (_Float16)b};
                        p = dot2(wq[j], h, p);
                    }
                    acc[r * M + m] += p;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

/**
 * Uma unidade de 1 linha INT8 com ativação BF16 distribuída em V vagas disjuntas de M_VAGA linhas cada, lida direto
 * da memória global (L0/GL1/L2) sem passar pela LDS.
 *
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @tparam M_VAGA linhas por vaga (4 para fc_hidden)
 * @param w início da linha de peso INT8 (K bytes contíguos)
 * @param x_vagas ponteiros de ativação BF16 de cada vaga [V] (M_VAGA linhas de K elementos por vaga)
 * @param lane lane da wave
 * @param acc saída [M_PAD] onde M_PAD = (V == 2 ? 8 : 16), índice v * M_VAGA + dm (zerado aqui)
 * @return void
 * @llmdoc B7.4b: lê cada linha de peso INT8 de fc_hidden 1x para todas as V vagas sem cópia de ativação e com 0 B
 *     de LDS / 0 barreiras, preservando exatamente a ordem BF16 -> F16 RNE + dot2 de unidade_int8_linhas (δ = 0).
 */
template <int K, int V, int M_VAGA, int M_PAD>
__device__ __forceinline__ void unidade_int8_global_bf16_vagas(const uint8_t* __restrict__ w,
                                                               const uint16_t* const (&x_vagas)[V], int lane,
                                                               float (&acc)[M_PAD]) {
    constexpr int FPL = K / 16;
    static_assert(K % 512 == 0 && FPL % ONDA == 0 && V * M_VAGA <= M_PAD,
                  "unidade_int8_global_bf16_vagas: K múltiplo de 512 e V*M_VAGA <= M_PAD");
    constexpr int NL = FPL / ONDA;
    const uint4* wv = reinterpret_cast<const uint4*>(w);
#pragma unroll
    for (int j = 0; j < M_PAD; ++j) acc[j] = 0.f;
    uint4 q_prox = wv[lane];
#pragma unroll 1
    for (int i = 0; i < NL; ++i) {
        const uint4 q_atual = q_prox;
        if (i + 1 < NL) q_prox = wv[lane + ONDA * (i + 1)];
        const int kc = lane + ONDA * i;
        meio2 wq[8];
        int8x4_para_meio2(q_atual.x, wq[0], wq[1]);
        int8x4_para_meio2(q_atual.y, wq[2], wq[3]);
        int8x4_para_meio2(q_atual.z, wq[4], wq[5]);
        int8x4_para_meio2(q_atual.w, wq[6], wq[7]);
#pragma unroll
        for (int v = 0; v < V; ++v) {
#pragma unroll
            for (int dm = 0; dm < M_VAGA; ++dm) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_vagas[v] + size_t(dm) * K + size_t(kc) * 16);
                const uint4 x0 = xp[0], x1 = xp[1];
                const uint32_t pars[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float p = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = __uint_as_float(pars[j] << 16);
                    const float b = __uint_as_float(pars[j] & 0xFFFF0000u);
                    const meio2 h = {(_Float16)a, (_Float16)b};
                    p = dot2(wq[j], h, p);
                }
                acc[v * M_VAGA + dm] += p;
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

/**
 * Uma unidade de RU linhas INT8 com a ativação contígua na LDS [M][K/2] (ver unidade_int8_linhas).
 * @param w início da unidade (RU·K bytes contíguos)
 * @param xs ativação F16 na LDS [M][K/2]
 * @param lane lane da wave
 * @param acc saída [RU·M] (zerado aqui)
 * @return void
 * @llmdoc Linha m em xs + m·K/2.
 */
template <int K, int RU, int M>
__device__ __forceinline__ void unidade_int8(const uint8_t* __restrict__ w, const uint32_t* xs, int lane,
                                             float (&acc)[RU * M]) {
    const uint32_t* linhas[M];
#pragma unroll
    for (int m = 0; m < M; ++m) linhas[m] = xs + m * (K / 2);
    unidade_int8_linhas<K, RU, M>(w, linhas, lane, acc);
}

/**
 * Uma unidade de RU linhas nos planos de nibbles: com EXATO, Σ q·x (q = 16·(a − 8) + b); sem EXATO, só Σ (a − 8)·x
 * (triagem pelo plano alto).
 * @param alto início da unidade no plano alto (RU·K/2 bytes)
 * @param baixo início da unidade no plano baixo (ignorado sem EXATO)
 * @param xs ativação F16 na LDS [M][K/2], leiaute de carregar_ativacao<M, K, 32>
 * @param lane lane da wave
 * @param acc saída [RU·M], índice r·M + m (zerado aqui)
 * @return void
 * @llmdoc Fatia de 16 B = 32 k por lane e plano. Com EXATO, q sai exato em F16 por v_pk_fma_f16(a', 16, b').
 */
template <int K, int RU, int M, bool EXATO>
__device__ __forceinline__ void unidade_planos(const uint8_t* __restrict__ alto, const uint8_t* __restrict__ baixo,
                                               const uint32_t* xs, int lane, float (&acc)[RU * M]) {
    constexpr int FPL = K / 32;
    constexpr int NC = RU * FPL;
    static_assert(K % 32 == 0 && NC % ONDA == 0, "unidade precisa cobrir cargas inteiras da wave");
    constexpr int NL = NC / ONDA;
    uint4 av[NL], bv[EXATO ? NL : 1];
#pragma unroll
    for (int i = 0; i < NL; ++i) av[i] = reinterpret_cast<const uint4*>(alto)[lane + ONDA * i];
    if constexpr (EXATO) {
#pragma unroll
        for (int i = 0; i < NL; ++i) bv[i] = reinterpret_cast<const uint4*>(baixo)[lane + ONDA * i];
    }
#pragma unroll
    for (int j = 0; j < RU * M; ++j) acc[j] = 0.f;
    const meio2 menos_a = {(_Float16)-1032.0f, (_Float16)-1032.0f};
    const meio2 menos_b = {(_Float16)-1024.0f, (_Float16)-1024.0f};
    const meio2 dezesseis = {(_Float16)16.0f, (_Float16)16.0f};
#pragma unroll
    for (int i = 0; i < NL; ++i) {
        const int c = lane + ONDA * i;
        const int ra = (ONDA * i) / FPL, rb = (ONDA * i + ONDA - 1) / FPL;
        const int r = c / FPL, kc = c - r * FPL;
        const uint32_t pa[4] = {av[i].x, av[i].y, av[i].z, av[i].w};
        meio2 wq[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            meio2 a0 = nibbles_par<0>(pa[j]) + menos_a, a1 = nibbles_par<1>(pa[j]) + menos_a;
            meio2 a2 = nibbles_par<2>(pa[j]) + menos_a, a3 = nibbles_par<3>(pa[j]) + menos_a;
            if constexpr (EXATO) {
                const uint32_t pb[4] = {bv[i].x, bv[i].y, bv[i].z, bv[i].w};
                a0 = a0 * dezesseis + (nibbles_par<0>(pb[j]) + menos_b);
                a1 = a1 * dezesseis + (nibbles_par<1>(pb[j]) + menos_b);
                a2 = a2 * dezesseis + (nibbles_par<2>(pb[j]) + menos_b);
                a3 = a3 * dezesseis + (nibbles_par<3>(pb[j]) + menos_b);
            }
            wq[4 * j] = a0; wq[4 * j + 1] = a1; wq[4 * j + 2] = a2; wq[4 * j + 3] = a3;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(xs + m * (K / 2)) + kc;
            float p = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 xv = xp[j * (K / 32)];
                p = dot2(wq[4 * j], como_meio2(xv.x), p);
                p = dot2(wq[4 * j + 1], como_meio2(xv.y), p);
                p = dot2(wq[4 * j + 2], como_meio2(xv.z), p);
                p = dot2(wq[4 * j + 3], como_meio2(xv.w), p);
            }
            if (ra == rb) {
                acc[ra * M + m] += p;
            } else {
                const bool b = r == rb;
                acc[ra * M + m] += b ? 0.f : p;
                acc[rb * M + m] += b ? p : 0.f;
            }
        }
        __builtin_amdgcn_sched_barrier(0);  // idem: uma fatia por vez
    }
}

/**
 * GEMV W8A16 linha a linha com saída escrita: y[m][n] = escala[n] · Σ_k q[n][k] · x[m][k] (FP32).
 * @param q pesos INT8 [N][K]
 * @param escala FP32 [N]
 * @param x ativação BF16 [M][K]
 * @param y saída FP32 [M][N]
 * @param n_linhas N (múltiplo de RU)
 * @param c carimbos (ou nullptr)
 * @return void
 * @llmdoc Serve o MTP (fc, QSA, experts INT8 por canal da decisão 2) e o modo "logits" do lm_head. Grid
 *     persistente: cada wave anda unidades de RU linhas com passo do total de waves.
 */
template <int K, int RU, int M>
__global__ void __launch_bounds__(256) gemv_w8a16(const uint8_t* __restrict__ q, const float* __restrict__ escala,
                                                  const uint16_t* __restrict__ x, float* __restrict__ y,
                                                  int n_linhas, Carimbos* c) {
    __shared__ uint32_t xs[M * K / 2];
    carimbar_inicio(c);
    carregar_ativacao<M, K, 16>(x, xs, nullptr, nullptr, nullptr);
    const int lane = threadIdx.x & 31;
    const int onda = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int ondas = gridDim.x * (blockDim.x >> 5);
    constexpr int V = RU * M;
    const int idx = indice_borboleta<V>(lane);
    const int r = idx / M, m = idx - r * M;
    const bool escreve = (lane & ((ONDA / V) - 1)) == 0 || V == ONDA;
    for (int u = onda; u < n_linhas / RU; u += ondas) {
        float acc[V];
        unidade_int8<K, RU, M>(q + uint64_t(u) * RU * K, xs, lane, acc);
        reduzir_borboleta<V>(acc, lane);
        const int n = u * RU + r;
        if (escreve) y[uint64_t(m) * n_linhas + n] = acc[0] * escala[n];
    }
    __syncthreads();
    carimbar_fim(c);
    if (c && blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&c->execucoes, 1ull);
}

// Primitivas WMMA do lote real (B7.2 lm_head e B7.4 cabeça podada do draft): tipos, funções __forceinline__ e
// templates sem condicional, que só geram código onde são chamados. Quem as chama são os corpos de lote real de
// saida_w8a16.h, no persistente, quando propriedades_modelo::LOTE_REAL_LMHEAD ou LOTE_REAL_DRAFT vale
// (Qwen3.8-Flash-Next); a DLL também inclui este arquivo, mas não tem lote real e não as chama.
/** Fragmento de 16 F16 (operando A ou B do WMMA wave32) e acumulador FP32 de 8 elementos por lane. */
typedef _Float16 meio16 __attribute__((ext_vector_type(16)));
typedef float real8 __attribute__((ext_vector_type(8)));

/**
 * Converte 16 INT8 (uint4) em 16 F16 exatos empacotados como operando WMMA.
 *
 * @param qv 16 pesos INT8 consecutivos em K
 * @return meio16 fragmento F16 exato
 * @llmdoc B7.2/B7.4: reutiliza int8x4_para_meio2 (|q| <= 127 é exato em F16).
 */
__device__ __forceinline__ meio16 int8x16_para_meio16(const uint4 qv) {
    union {
        meio2 p[8];
        meio16 v;
    } r;
    int8x4_para_meio2(qv.x, r.p[0], r.p[1]);
    int8x4_para_meio2(qv.y, r.p[2], r.p[3]);
    int8x4_para_meio2(qv.z, r.p[4], r.p[5]);
    int8x4_para_meio2(qv.w, r.p[6], r.p[7]);
    return r.v;
}

/**
 * Lê 16 F16 consecutivos (32 B) da LDS como operando WMMA.
 *
 * @param p endereço alinhado a 16 B na LDS
 * @return meio16 fragmento F16
 * @llmdoc B7.2/B7.4: duas ds_load_b128; passo de linha acolchoado evita conflito de banco.
 */
__device__ __forceinline__ meio16 ler_meio16_lds(const uint4* p) {
    union {
        uint4 u[2];
        meio16 v;
    } r;
    r.u[0] = p[0];
    r.u[1] = p[1];
    return r.v;
}

/**
 * Carrega uma fatia de KT elementos de M linhas BF16 [M][K_TOTAL] para a LDS em F16 RNE [16][PASSO_U4] (linhas
 * M..15 zeradas), para consumo cooperativo em WMMA 16x16x16.
 *
 * @tparam KT elementos de K por fatia (múltiplo de 16; tipicamente 256 ou 128)
 * @tparam PASSO_U4 passo entre linhas na LDS em unidades de uint4 (>= KT/8; +1 para evitar conflito de banco)
 * @param x ativação global BF16 [M][K_TOTAL]
 * @param m_real número de linhas válidas (1..16)
 * @param k_total largura total K da ativação
 * @param k0 coluna inicial da fatia (múltiplo de 8)
 * @param dst destino LDS [16][PASSO_U4]
 * @return void
 * @llmdoc B7.2/B7.4: mesma conversão BF16 -> FP32 -> F16 RNE de carregar_ativacao_linhas; sem barreira interna para
 *   permitir buffer duplo com uma única barreira por fatia.
 */
template <int KT, int PASSO_U4>
__device__ __forceinline__ void carregar_fatia_bf16_para_f16_lds(const uint16_t* __restrict__ x, int m_real,
                                                                 int k_total, int k0, uint4 (*dst)[PASSO_U4]) {
    constexpr int U4_FATIA = KT / 8;
    static_assert(KT % 16 == 0 && PASSO_U4 >= U4_FATIA, "fatia KT múltipla de 16 e PASSO_U4 suficiente");
    for (int idx = int(threadIdx.x); idx < 16 * U4_FATIA; idx += int(blockDim.x)) {
        const int m = idx / U4_FATIA;
        const int q = idx - m * U4_FATIA;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (m < m_real) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x + size_t(m) * size_t(k_total) + size_t(k0 + q * 8));
            const uint32_t pars[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t conv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = __uint_as_float(pars[j] << 16);
                const float b = __uint_as_float(pars[j] & 0xFFFF0000u);
                const meio2 h = {(_Float16)a, (_Float16)b};
                conv[j] = __builtin_bit_cast(uint32_t, h);
            }
            out = make_uint4(conv[0], conv[1], conv[2], conv[3]);
        }
        dst[m][q] = out;
    }
}

/**
 * Carrega uma fatia de KT elementos de V vagas (4 linhas BF16 por vaga = 4V linhas) para a LDS em F16 RNE
 * [16][PASSO_U4] (linhas 4V..15 zeradas), para consumo cooperativo em WMMA 16x16x16 na forma por vagas (B7.2).
 *
 * @tparam KT elementos de K por fatia (múltiplo de 16; tipicamente 256 ou 128)
 * @tparam PASSO_U4 passo entre linhas na LDS em uint4 (>= KT/8; +1 para evitar conflito de banco)
 * @tparam V número de vagas do lote (2, 3 ou 4; total de linhas = 4*V)
 * @param x ponteiros de ativação BF16 [4][k_total] de cada vaga
 * @param k_total largura total K da ativação
 * @param k0 coluna inicial da fatia (múltiplo de 8)
 * @param dst destino LDS [16][PASSO_U4]
 * @return void
 * @llmdoc B7.2 forma por vagas: lê diretamente os bancos privados de cada vaga (zero COPIAR, zero buffer extra na
 *   VRAM), preservando exatamente a conversão BF16 -> FP32 -> F16 RNE de carregar_fatia_bf16_para_f16_lds.
 */
template <int KT, int PASSO_U4, int V>
__device__ __forceinline__ void carregar_fatia_bf16_vagas_para_f16_lds(const uint16_t* const (&x)[V], int k_total,
                                                                       int k0, uint4 (*dst)[PASSO_U4]) {
    constexpr int U4_FATIA = KT / 8;
    constexpr int M_REAL = 4 * V;
    static_assert(V >= 2 && V <= 4 && KT % 16 == 0 && PASSO_U4 >= U4_FATIA,
                  "fatia por vagas exige V em 2..4, KT múltiplo de 16 e PASSO_U4 suficiente");
    for (int idx = int(threadIdx.x); idx < 16 * U4_FATIA; idx += int(blockDim.x)) {
        const int m = idx / U4_FATIA;
        const int q = idx - m * U4_FATIA;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (m < M_REAL) {
            const int vaga = m >> 2;
            const int linha = m & 3;
            const uint4 raw =
                *reinterpret_cast<const uint4*>(x[vaga] + size_t(linha) * size_t(k_total) + size_t(k0 + q * 8));
            const uint32_t pars[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t conv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = __uint_as_float(pars[j] << 16);
                const float b = __uint_as_float(pars[j] & 0xFFFF0000u);
                const meio2 h = {(_Float16)a, (_Float16)b};
                conv[j] = __builtin_bit_cast(uint32_t, h);
            }
            out = make_uint4(conv[0], conv[1], conv[2], conv[3]);
        }
        dst[m][q] = out;
    }
}

/**
 * Acumula em FP32 uma fatia KT de 16 linhas de peso INT8 contra até 16 tokens F16 residentes na LDS via
 * v_wmma_f32_16x16x16_f16_w32, lendo cada byte de peso 1 única vez por wave (sem duplicação entre meias-waves).
 *
 * @tparam KT elementos de K na fatia (múltiplo de 32)
 * @tparam PASSO_U4 passo entre linhas da LDS em uint4
 * @param w_linha ponteiro do início da linha r_base + (lane & 15) do peso INT8 [N][k_total]
 * @param k0 coluna inicial da fatia
 * @param x_lds fatia da ativação F16 na LDS [16][PASSO_U4]
 * @param lane índice da lane na wave32 (0..31)
 * @param acc acumulador FP32 16x16 (atualizado; lane l guarda token m = l & 15, linhas r = 2i + (l >> 4))
 * @return void
 * @llmdoc B7.2/B7.4: metade 0 lê k = k0 + 32p + 0..15 e metade 1 lê k0 + 32p + 16..31; v_permlanex16 troca entre as
 *   duas metades (1 leitura global por byte de W). Acumulador estritamente FP32 (8 VGPRs por thread).
 */
template <int KT, int PASSO_U4>
__device__ __forceinline__ void wmma_f16_fatia_w8a16(const uint8_t* w_linha, int k0, const uint4 (*x_lds)[PASSO_U4],
                                                     int lane, real8& acc) {
    static_assert(KT % 32 == 0, "fatia WMMA exige KT múltiplo de 32");
    const int metade = lane >> 4;
    const int tok = lane & 15;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_linha + size_t(k0) + size_t(metade) * 16u);
    const uint4* x_tok = x_lds[tok];
    constexpr int PARES = KT / 32;
#pragma unroll 1
    for (int p = 0; p < PARES; ++p) {
        const uint4 proprio = w_ptr[2 * p];
        uint4 outro;
        outro.x = __builtin_amdgcn_permlanex16(proprio.x, proprio.x, 0x76543210u, 0xfedcba98u, false, false);
        outro.y = __builtin_amdgcn_permlanex16(proprio.y, proprio.y, 0x76543210u, 0xfedcba98u, false, false);
        outro.z = __builtin_amdgcn_permlanex16(proprio.z, proprio.z, 0x76543210u, 0xfedcba98u, false, false);
        outro.w = __builtin_amdgcn_permlanex16(proprio.w, proprio.w, 0x76543210u, 0xfedcba98u, false, false);
        const uint4 w0 = (metade == 0) ? proprio : outro;
        const uint4 w1 = (metade == 0) ? outro : proprio;
        const meio16 a0 = int8x16_para_meio16(w0);
        const meio16 b0 = ler_meio16_lds(x_tok + 4 * p);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc);
        const meio16 a1 = int8x16_para_meio16(w1);
        const meio16 b1 = ler_meio16_lds(x_tok + 4 * p + 2);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc);
    }
}

/**
 * Extrai por DPP row_share as 8 escalas das linhas 2i + (lane >> 4) do acumulador WMMA (A = W, B = X).
 *
 * @param esc_lane escala lida pela lane na linha r_base + (((lane & 15) + (lane >> 4)) & 15)
 * @param e8 saída com as 8 escalas FP32 correspondentes às 8 linhas do acumulador da lane
 * @return void
 * @llmdoc B7.2/B7.4: meia 0 recebe escalas das linhas pares (0, 2, ..., 14); meia 1 recebe ímpares (1, 3, ..., 15).
 */
__device__ __forceinline__ void escalas_wmma_linhas(float esc_lane, float (&e8)[8]) {
    const int bits = __float_as_int(esc_lane);
    e8[0] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 0, 0xf, 0xf, false));
    e8[1] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 2, 0xf, 0xf, false));
    e8[2] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 4, 0xf, 0xf, false));
    e8[3] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 6, 0xf, 0xf, false));
    e8[4] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 8, 0xf, 0xf, false));
    e8[5] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 10, 0xf, 0xf, false));
    e8[6] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 12, 0xf, 0xf, false));
    e8[7] = __int_as_float(__builtin_amdgcn_mov_dpp(bits, 0x150 + 14, 0xf, 0xf, false));
}

/**
 * Troca um inteiro de 32 bits entre as duas meias-waves (lane ^ 16) via v_permlanex16_b32.
 *
 * @param v valor uint32_t da lane
 * @return valor uint32_t da lane l ^ 16
 * @llmdoc B7.2: reduz argmax (chave, indice, valor) entre metade par e ímpar da wave sem LDS.
 */
__device__ __forceinline__ uint32_t trocar_meia_u32(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

}  // namespace f3s
