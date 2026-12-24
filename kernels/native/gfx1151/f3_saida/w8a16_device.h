// Primitivas de device das cabeças W8A16 em VALU no gfx1151 (wave32).
//
// Responsabilidades:
// - desquant INT8 -> F16 exato em VALU (v_perm_b32 com o número mágico 0x64xx e v_pk_add_f16), e nibble -> F16
//   pelos planos alto/baixo da poda (v_and_or_b32 + v_pk_add_f16);
// - produto em v_dot2_f32_f16 (F16 x F16 com acumulador FP32), a ativação BF16 convertida uma vez para F16 na LDS;
// - redução de V valores por lane em wave32 por borboleta (V - 1 trocas no lugar de 5·V), com o índice do valor
//   que cada lane guarda no fim;
// - ticket do último bloco (redução final dentro do mesmo kernel) com leitura coerente no L2.
//
// Contrato numérico: o peso INT8 vira F16 exato (|q| <= 127); a ativação BF16 vira F16 exata na faixa normal do F16
// (|x| em [2^-14, 65504]); abaixo disso o erro absoluto é < 2^-25 por elemento. O acumulador é FP32 e a escala por
// canal entra depois do produto escalar.
//
// @package megakernel.native.gfx1151.f3_saida
// @llmdoc Só funções de device: os kernels ficam em cabeca_w8a16.h, lote_real_m16/ e prefill_grande/.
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
 * @param w palavra do plano (8 nibbles: k = 2p no bit 4p e k = 2p + 1 no bit 16 + 4p)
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
    static_assert(D == 1 || D == 2 || D == 4 || D == 8 || D == 16, "wave32 xor");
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
    static_assert(V >= 1 && V <= 32 && (V & (V - 1)) == 0, "V power of 2 up to 32");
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
 * Copia M linhas de ativação BF16 [M][K] para a LDS em F16 (pares).
 * @param x ativação global BF16 (bits uint16) [M][K]
 * @param xs ponteiro de LDS de cada linha m ([K/2] palavras, par F16), no leiaute intercalado de SUB
 * @return void
 * @llmdoc Termina com __syncthreads. BF16 -> F32 por deslocamento e F32 -> F16 RNE. Leiaute: a fatia de SUB k da lane
 *     c (c = k / SUB) tem SUB/8 blocos de 8 k (16 B); o bloco j da fatia c fica no uint4 j·(K/SUB) + c da linha, para
 *     lanes vizinhas lerem 16 B vizinhos (sem conflito de banco na LDS).
 */
template <int M, int K, int SUB>
__device__ __forceinline__ void carregar_ativacao_linhas(const uint16_t* __restrict__ x, uint32_t* const (&xs)[M]) {
    static_assert(SUB == 16 || SUB == 32, "slice of 16 (INT8) or 32 (planes) k");
    const int t = threadIdx.x, nt = blockDim.x;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int i = t; i < K / 2; i += nt) {
            const uint32_t par = reinterpret_cast<const uint32_t*>(x + m * K)[i];
            const float a = __uint_as_float(par << 16), b = __uint_as_float(par & 0xFFFF0000u);
            const meio2 h = {(_Float16)a, (_Float16)b};
            const int k = 2 * i, c = k / SUB, j = (k % SUB) / 8;
            xs[m][(j * (K / SUB) + c) * 4 + (k % 8) / 2] = __builtin_bit_cast(uint32_t, h);
        }
    }
    __syncthreads();
}

/**
 * Copia M linhas de ativação BF16 [M][K] para a LDS contígua [M][K/2] (ver carregar_ativacao_linhas).
 * @param x ativação global BF16 (bits uint16) [M][K]
 * @param xs LDS [M][K/2] palavras (par F16)
 * @return void
 * @llmdoc Linha m em xs + m·K/2.
 */
template <int M, int K, int SUB>
__device__ __forceinline__ void carregar_ativacao(const uint16_t* __restrict__ x, uint32_t* xs) {
    uint32_t* linhas[M];
#pragma unroll
    for (int m = 0; m < M; ++m) linhas[m] = xs + m * (K / 2);
    carregar_ativacao_linhas<M, K, SUB>(x, linhas);
}

/**
 * Uma unidade de RU linhas INT8 linha a linha [RU][K]: acumula Σ q·x por (linha, m) na lane.
 * @tparam PASSO bytes entre linhas; diferente de K só quando cada carga da wave cabe numa linha
 * @param w início da unidade (RU linhas, uma a cada PASSO bytes)
 * @param xs ponteiro de LDS de cada linha m da ativação F16 ([K/2]), leiaute de carregar_ativacao_linhas<M, K, 16>
 * @param lane lane da wave
 * @param acc saída [RU·M], índice r·M + m (zerado aqui)
 * @return void
 * @llmdoc Fatia de 16 B (16 k) por lane e por carga; RU·K/16 fatias por unidade, múltiplo de 32. Quando uma carga
 *     cruza duas linhas (K/16 não múltiplo de 32), a lane escolhe a linha por seleção.
 */
template <int K, int RU, int M, int PASSO = K>
__device__ __forceinline__ void unidade_int8_linhas(const uint8_t* __restrict__ w, const uint32_t* const (&xs)[M],
                                                    int lane, float (&acc)[RU * M]) {
    constexpr int FPL = K / 16;          // fatias por linha
    constexpr int NC = RU * FPL;         // fatias por unidade
    static_assert(K % 16 == 0 && NC % ONDA == 0, "unit must cover whole wave loads");
    static_assert(PASSO == K || (PASSO > K && PASSO % 16 == 0 && FPL % ONDA == 0),
                  "rows with a gap need whole wave loads inside each row");
    constexpr int NL = NC / ONDA;
    uint4 qv[NL];
#pragma unroll
    for (int i = 0; i < NL; ++i)
        qv[i] = reinterpret_cast<const uint4*>(w)[lane + ONDA * i + ((ONDA * i) / FPL) * ((PASSO - K) / 16)];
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

}  // namespace f3s
