// MoE W4A16 MXFP4 do gfx1151 (PORTE-395 F3-MoE): router BF16 + top-10 de 512, gate+up com SiLU·mul, down e
// combinação dos experts roteados e do compartilhado, em wave32 e sem MFMA/FP8.
//
// Responsabilidades:
// - router: logits[m][0..511] = x[m]·router e logits[m][512] = x[m]·shared_expert_gate (BF16, conta FP32, x FP32);
// - top-k: softmax FP32 de 512, 10 maiores por torneio na wave (DPP row_xmask + v_permlanex16, sem row_bcast),
//   desempate pelo menor índice (o argsort estável da referência), renormalização, sigmoid do gate do compartilhado,
//   e a tabela de slots (união dos experts dos M ≤ 64 tokens em ordem crescente de id, cada slot com a lista
//   compacta dos seus tokens; compartilhado no fim);
// - gate+up: h = silu(gate·x)·(up·x), W4A16: desquant E2M1 → FP16 em VALU (bits, sem LUT de memória) e
//   v_dot2_f32_f16 com acumulação FP32 por grupo de 32, escala E8M0 aplicada por grupo como 2^(e−113) montada pelos
//   bits do FP32; slots com até MC tokens (decode) no VALU, slots maiores (prefill em blocos de 16 a 64 tokens,
//   compartilhado, experts populares) por v_wmma_f32_16x16x16_f16 com o mesmo desquant em registrador alimentando o
//   operando A;
// - down: y_slot[j] = coef[j] · (down·h), por slot, num rascunho FP32 compacto (VALU ou WMMA, mesma regra);
// - combinação: y[m] = Σ das 11 linhas compactas do token (roteados por id crescente, compartilhado no fim), sem
//   atomic numérico (determinística).
//
// Desquant: o código E2M1 (s e1 e0 m) posto nos bits 15 e 11..9 de um FP16 vale exatamente E2M1 × 2^−14 (normais e
// o subnormal 0,5 → 2^−15), então o FP16 sai com 4 operações por par e a escala do grupo vira 2^(e−127+14). Os
// pares FP16 juntam os nibbles j e j+4 de cada palavra de 32 bits (elementos 8d+j e 8d+j+4); a ativação fica na LDS
// na mesma ordem permutada ([x0,x4,x1,x5,x2,x6,x3,x7] por bloco de 8), e um ds_read_b128 entrega os 4 pares (os 4
// blocos do grupo contíguos aqui; no persistente, os corpos em anel do core os põem a passo L, produto_grupo<PASSO>).
//
// Fonte única (F-01, FONTE-UNICA-B4-20261202): este arquivo entra no persistente.hsaco e na DLL de lote. Os trechos
// de código que diferem entre os dois binários de produção ficam em #if defined(MK395_MOTOR_DLL) (definida só pelo
// host_win/mk395_motor_hip.hip, antes de qualquer inclusão): o ramo da DLL é o texto da DLL ff9781e7 e o #else é o
// texto do hsaco 91e2ab20, de modo que cada binário compila exatamente o que compilava.
//
// Leiautes do banco de experts (U8, dois E2M1 por byte, par no nibble baixo; escala E8M0 U8 por grupo de 32):
// - natural (o do Quark): peso [linha][K/2] e escala [linha][K/32];
// - ladrilho (proposto, LEIAUTE_LADRILHO): para L lanes por linha, T = (K/32)/L passos e W = 32/L linhas por
//   ladrilho, o ladrilho q guarda os pesos das linhas qW..qW+W−1 como [t][lane][16 B], lane = (linha%W)·L + g%L,
//   t = g/L (g = grupo de 32 da linha), e as escalas como [t][lane][1 B]. Cada load b128 da wave lê 512 B contíguos
//   e cada load de escala lê 32 B contíguos. A conversão é uma permutação de blocos de 16 B (host, F1).
// Bancos: cada matriz é um vetor de 513 blocos (expert 512 = compartilhado) de BYTES_PESO e BYTES_ESCALA.
//
// @package megakernel.native.gfx1151.f3_moe
// @llmdoc Arquivo novo, fora dos headers do core (a F4 mexe neles): os corpos são __device__ e entram depois nas
//     tarefas do persistente. Ativação FP16: x e h acima de 65504 viram inf e aparecem na saída (sem saturar). A
//     escala E8M0 > 240 é recusada no host (estoura o expoente FP32 do 2^(e−113)). Sem s_memrealtime no gfx11: os
//     carimbos usam __builtin_readsteadycounter (100 MHz).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "../dimensoes_modelo.h"

namespace f3moe {

constexpr int OCULTO = dimensoes_modelo::OCULTO;                          // hidden
constexpr int INTER = dimensoes_modelo::MOE_INTERMEDIARIO;                 // intermediate (roteado e compartilhado)
constexpr int N_EXPERTS = dimensoes_modelo::EXPERTS;                       // experts roteados
constexpr int TOPK = dimensoes_modelo::TOPK;                               // roteados por token
constexpr int COMPARTILHADO = dimensoes_modelo::MOE_INDICE_COMPARTILHADO;  // índice do compartilhado nos bancos
constexpr int LINHAS_ROUTER = dimensoes_modelo::MOE_LINHAS_ROTEADOR;       // router + shared_expert_gate
constexpr int M_MAX = 64;                 // tokens por passo admitidos (decode M = 1/4, prefill em blocos de até 64)
constexpr int SLOTS_MAX = N_EXPERTS + 1;  // união dos experts de 64 tokens + compartilhado
constexpr int LINHAS_TOKEN = TOPK + 1;    // parcelas por token na combinação (10 roteados + compartilhado)
constexpr int BYTES_PESO = INTER * OCULTO / 2;      // 819.200 B por matriz de expert (gate, up ou down)
constexpr int BYTES_ESCALA = INTER * OCULTO / 32;   // 51.200 B por matriz de expert
constexpr int ONDAS = 4;                  // waves por bloco nos corpos de GEMV

typedef _Float16 meio2 __attribute__((ext_vector_type(2)));

/** Banco de experts de uma camada: 513 blocos por matriz, no leiaute natural ou ladrilho. */
struct BancoExperts {
    const uint8_t* gate_w;
    const uint8_t* up_w;
    const uint8_t* down_w;
    const uint8_t* gate_s;
    const uint8_t* up_s;
    const uint8_t* down_s;
};

/** Um expert ativo no passo: id no banco e a lista compacta (crescente) dos tokens que o usam. */
struct Slot {
    int32_t expert;          // 0..511 roteado, 512 compartilhado
    uint32_t n_tok;          // tokens do slot
    uint32_t base;           // primeira linha compacta do slot em h/y_slot (Σ n_tok dos slots anteriores)
    uint32_t reservado;
    uint8_t tok[M_MAX];      // token da posição j (j < n_tok)
    float coef[M_MAX];       // peso renormalizado (roteado) ou sigmoid do gate (compartilhado) da posição j
};

/** Tabela de slots de um passo (escrita pelo top-k ou pelo host no microbench). */
struct TabelaSlots {
    uint32_t n_slots;
    uint32_t n_compactos;    // Σ n_tok
    uint32_t reservado[2];
    Slot slot[SLOTS_MAX];
    uint32_t n_linhas[M_MAX];               // parcelas do token m na combinação
    uint32_t linha[M_MAX][LINHAS_TOKEN];    // linhas compactas de y_slot somadas para o token m, em ordem fixa
};

/** Carimbo de um kernel: menor início e maior fim entre os blocos, e blocos que terminaram (sentinela). */
struct Tempo {
    unsigned long long ini;
    unsigned long long fim;
    unsigned int blocos;
    unsigned int reservado;
};

/**
 * Registra o fim do bloco no carimbo do kernel.
 *
 * @param tp carimbo do kernel (ini iniciado com ~0, fim e blocos com 0)
 * @param t0 relógio de tempo real lido no início do bloco
 * @return void
 * @llmdoc Chamado depois de um __syncthreads, só pela thread 0. O contador de blocos é a prova de execução (a falha
 *     de residência do WSL é silenciosa).
 */
__device__ __forceinline__ void registrar_bloco(Tempo* tp, unsigned long long t0) {
    const unsigned long long t1 = __builtin_readsteadycounter();
    atomicMin(&tp->ini, t0);
    atomicMax(&tp->fim, t1);
    atomicAdd(&tp->blocos, 1u);
}

/**
 * Valor da lane l ^ D da wave32.
 *
 * @param v valor da lane
 * @return valor da lane parceira
 * @llmdoc D < 16: DPP row_xmask (dentro da linha de 16 lanes); D = 16: v_permlanex16_b32 com a seleção identidade
 *     (lane l lê a lane l da outra linha). Exige todas as lanes ativas.
 */
template <int D> __device__ __forceinline__ float trocar_xor(float v) {
    static_assert(D == 1 || D == 2 || D == 4 || D == 8 || D == 16, "xor de wave32");
    const int i = __float_as_int(v);
    if constexpr (D < 16)
        return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x160 + D, 0xf, 0xf, false));
    else
        return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
}

/** Versão inteira de trocar_xor. @param v valor @return valor da lane l ^ D @llmdoc Mesmo caminho DPP/permlanex16. */
template <int D> __device__ __forceinline__ int trocar_xor_int(int v) {
    return __float_as_int(trocar_xor<D>(__int_as_float(v)));
}

/**
 * Soma em borboleta sobre grupos de L lanes alinhados.
 *
 * @param v parcela da lane
 * @return soma do grupo (em todas as lanes dele)
 * @llmdoc L = 1, 2, 4, 8, 16 ou 32.
 */
template <int L> __device__ __forceinline__ float somar_grupo(float v) {
    if constexpr (L >= 2) v += trocar_xor<1>(v);
    if constexpr (L >= 4) v += trocar_xor<2>(v);
    if constexpr (L >= 8) v += trocar_xor<4>(v);
    if constexpr (L >= 16) v += trocar_xor<8>(v);
    if constexpr (L >= 32) v += trocar_xor<16>(v);
    return v;
}

/**
 * Par FP16 (E2M1 × 2^−14) dos nibbles I e I+4 de uma palavra.
 *
 * @param w palavra de 32 bits com 8 códigos E2M1 (elemento 8d+j no nibble j)
 * @return bits de um meio2 (baixo = elemento 8d+I, alto = elemento 8d+I+4)
 * @llmdoc Bits 2..0 do nibble vão para 11..9 (expoente baixo + mantissa) e o bit 3 para o sinal 15.
 */
template <int I> __device__ __forceinline__ uint32_t par_fp16(uint32_t w) {
    const uint32_t em = (4 * I <= 9) ? (w << (9 - 4 * I)) : (w >> (4 * I - 9));
    const uint32_t s = w << (12 - 4 * I);
    return (em & 0x0E000E00u) | (s & 0x80008000u);
}

/**
 * Escala do grupo já corrigida pelo 2^−14 do desquant: 2^(e−113).
 *
 * @param e código E8M0 (0..240)
 * @return float exato
 * @llmdoc e = 0 dá 2^−113 normal (o 2^−127 do E8M0 × 2^14); e ≤ 240 garantido no host.
 */
__device__ __forceinline__ float escala_grupo(uint32_t e) { return __uint_as_float((e + 14u) << 23); }

/**
 * Produto de um grupo de 32 (16 B de peso) pela ativação FP16 permutada da LDS.
 *
 * @tparam PASSO só no persistente (sem MK395_MOTOR_DLL): distância, em uint4, entre os 4 blocos de 8 do grupo na LDS
 *     (1 = contíguos, o leiaute natural; L nos corpos em anel do gfx1151, com a linha transposta por fileira de L
 *     grupos). Na DLL a função não é modelo e lê os blocos contíguos.
 * @param p pares FP16 do grupo (16 meio2, já desquantizados)
 * @param xg ponteiro LDS para o 1º dos 4 blocos de 8 da ativação do grupo
 * @param acc acumulador FP32 de entrada
 * @return acc + Σ do grupo (sem escala)
 * @llmdoc 16 v_dot2_f32_f16 em 4 cadeias independentes e 4 ds_read_b128; xv é o uint4 do HIP (struct), então o
 *     bit_cast de .y/.z/.w lê o componente certo. O PASSO só muda o endereço do bloco d (xg[PASSO·d]); os operandos
 *     e a ordem das somas são os mesmos.
 */
#if !defined(MK395_MOTOR_DLL)
template <int PASSO = 1>
#endif  // !MK395_MOTOR_DLL
__device__ __forceinline__ float produto_grupo(const uint32_t (&p)[16], const uint4* xg, float acc) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;  // 4 cadeias independentes (VOPD v_dual_dot2acc)
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#if defined(MK395_MOTOR_DLL)
        const uint4 xv = xg[d];
#else   // persistente (hsaco)
        const uint4 xv = xg[PASSO * d];
#endif  // MK395_MOTOR_DLL
        a0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2, p[4 * d + 0]), __builtin_bit_cast(meio2, xv.x), a0, false);
        a1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2, p[4 * d + 1]), __builtin_bit_cast(meio2, xv.y), a1, false);
        a2 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2, p[4 * d + 2]), __builtin_bit_cast(meio2, xv.z), a2, false);
        a3 = __builtin_amdgcn_fdot2(__builtin_bit_cast(meio2, p[4 * d + 3]), __builtin_bit_cast(meio2, xv.w), a3, false);
    }
    return acc + ((a0 + a1) + (a2 + a3));
}

/**
 * Desquant de 16 B (um grupo de 32) em 16 pares FP16 via lo_b/hi_b + v_perm_b32 (44 VALU/grupo, δ = 0).
 *
 * @param v 16 B do peso
 * @param p saída
 * @return void
 * @llmdoc Palavra d = elementos 8d..8d+7; p[4d+I] = par (8d+I, 8d+I+4). Como todo FP16 de E2M1·2^-14 tem byte baixo
 *   0x00 e byte alto (s<<7)|(mag<<1), lo_b/hi_b montam os 4 bytes altos pares/ímpares em 7 ops e 4 v_perm_b32 produzem
 *   os mesmos bits de par_fp16<0..3> em todas as 2^32 palavras (incluindo -0,0).
 */
__device__ __forceinline__ void desquantizar_grupo(const uint4 v, uint32_t (&p)[16]) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint32_t lo_b = ((w[d] << 4) & 0x80808080u) | ((w[d] << 1) & 0x0E0E0E0Eu);
        const uint32_t hi_b = (w[d] & 0x80808080u) | ((w[d] >> 3) & 0x0E0E0E0Eu);
        p[4 * d + 0] = __builtin_amdgcn_perm(0u, lo_b, 0x020C000Cu);
        p[4 * d + 1] = __builtin_amdgcn_perm(0u, hi_b, 0x020C000Cu);
        p[4 * d + 2] = __builtin_amdgcn_perm(0u, lo_b, 0x030C010Cu);
        p[4 * d + 3] = __builtin_amdgcn_perm(0u, hi_b, 0x030C010Cu);
    }
}

/**
 * Carga de 16 B de peso.
 *
 * @param p endereço alinhado a 16
 * @return uint4
 * @llmdoc NT: __builtin_nontemporal_load (global_load_b128 … slc dlc), para o peso lido uma vez por passo não tirar
 *     do L2/MALL a ativação, h e as parcelas; só nos corpos VALU (cada 16 B lidos por uma lane só). Os corpos WMMA
 *     usam a carga normal: as duas meias-waves leem os mesmos endereços e cada linha de 128 B é consumida em 8
 *     grupos seguidos, e com slc dlc o gate+up M = 16 dobrou de tempo (516 contra 251 µs, Windows). Componentes
 *     lidos por índice (nada de bit_cast sobre .y de ext_vector_type).
 */
template <bool NT = true> __device__ __forceinline__ uint4 carregar_peso(const uint8_t* p) {
    if constexpr (NT) {
        typedef uint32_t palavra4 __attribute__((ext_vector_type(4)));
        const palavra4 v = __builtin_nontemporal_load(reinterpret_cast<const palavra4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *reinterpret_cast<const uint4*>(p);
    }
}

/**
 * Carga de um código E8M0 em streaming.
 *
 * @param p endereço do byte
 * @return código (0..255)
 * @llmdoc Mesma política de cache de carregar_peso.
 */
template <bool NT = true> __device__ __forceinline__ uint32_t carregar_escala(const uint8_t* p) {
    if constexpr (NT)
        return __builtin_nontemporal_load(p);
    else
        return *p;
}

/**
 * Geometria de uma matriz de expert lida por L lanes por linha.
 *
 * @llmdoc K = entrada (elementos), LINHAS = saída. T passos por lane, W linhas por ladrilho de wave.
 */
template <int K_, int LINHAS_, int L_> struct Geometria {
    static constexpr int K = K_;
    static constexpr int LINHAS = LINHAS_;
    static constexpr int G = K / 32;
    static constexpr int L = L_;
    static constexpr int T = G / L;
    static constexpr int W = 32 / L;
    static constexpr int N_LAD = LINHAS / W;
    static_assert(G % L == 0 && 32 % L == 0 && LINHAS % W == 0, "geometria");
    static_assert(LINHAS * K / 2 == BYTES_PESO, "bytes da matriz");

    /** Deslocamento do peso (linha, g). @param linha linha @param g grupo @return bytes @llmdoc natural ou ladrilho. */
    template <bool LADRILHO> __device__ __forceinline__ static uint32_t desl_peso(int linha, int g) {
        if constexpr (LADRILHO)
            return uint32_t(linha / W) * (T * 512) + uint32_t(g / L) * 512 + uint32_t((linha % W) * L + g % L) * 16;
        else
            return uint32_t(linha) * (K / 2) + uint32_t(g) * 16;
    }
    /** Deslocamento da escala (linha, g). @param linha linha @param g grupo @return bytes @llmdoc idem. */
    template <bool LADRILHO> __device__ __forceinline__ static uint32_t desl_escala(int linha, int g) {
        if constexpr (LADRILHO)
            return uint32_t(linha / W) * (T * 32) + uint32_t(g / L) * 32 + uint32_t((linha % W) * L + g % L);
        else
            return uint32_t(linha) * G + uint32_t(g);
    }
};

/**
 * Posição permutada do elemento k na ativação FP16 ([x0,x4,x1,x5,x2,x6,x3,x7] por bloco de 8).
 *
 * @param k índice natural
 * @return índice no vetor permutado
 * @llmdoc Usada para gravar h (entrada do down) já na ordem da LDS.
 */
__device__ __forceinline__ int posicao_permutada(int k) { return (k & ~7) + 2 * (k & 3) + ((k >> 2) & 1); }

/**
 * Corpo do router: logits [M][513] = x · [router; shared_expert_gate]^T, BF16 × FP32 com conta FP32.
 *
 * @param pesos 513 linhas BF16 de 2560 (bits U16)
 * @param x ativação FP32 [M][2560]
 * @param M tokens
 * @param logits saída FP32 [M][513]
 * @return void
 * @llmdoc Grid (ceil(513/(ONDAS·RL)), ceil(M/MG)), bloco 32·ONDAS. A wave faz RL linhas inteiras com os 10 loads
 *     b128 de cada linha em voo; x dos MG tokens do bloco na LDS em FP32 (MG·10 KB). Redução das 32 lanes por
 *     DPP + permlanex16.
 */
template <int MG, int RL>
__device__ void corpo_router(const uint16_t* __restrict__ pesos, const float* __restrict__ x, int M,
                             float* __restrict__ logits) {
    __shared__ float4 xs[MG][OCULTO / 4];
    const int m0 = blockIdx.y * MG;
    const int mg = min(MG, M - m0);
    for (int i = threadIdx.x; i < mg * (OCULTO / 4); i += blockDim.x)
        xs[i / (OCULTO / 4)][i % (OCULTO / 4)] = reinterpret_cast<const float4*>(x + size_t(m0) * OCULTO)[i];
    __syncthreads();
    const int onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r0 = (blockIdx.x * ONDAS + onda) * RL;
    uint4 w[RL][OCULTO / 256];
#pragma unroll
    for (int j = 0; j < RL; ++j) {
        const int r = min(r0 + j, LINHAS_ROUTER - 1);
#pragma unroll
        for (int c = 0; c < OCULTO / 256; ++c)
            w[j][c] = reinterpret_cast<const uint4*>(pesos + size_t(r) * OCULTO)[c * 32 + lane];
    }
    float acc[RL][MG];
#pragma unroll
    for (int j = 0; j < RL; ++j)
#pragma unroll
        for (int m = 0; m < MG; ++m) acc[j][m] = 0.f;
#pragma unroll
    for (int c = 0; c < OCULTO / 256; ++c) {
#pragma unroll
        for (int m = 0; m < MG; ++m) {
            if (m < mg) {
                const float4 a = xs[m][(c * 256 + lane * 8) / 4];
                const float4 b = xs[m][(c * 256 + lane * 8) / 4 + 1];
#pragma unroll
                for (int j = 0; j < RL; ++j) {
                    const uint4 v = w[j][c];
                    float s = acc[j][m];
                    s = fmaf(__uint_as_float(v.x << 16), a.x, s);
                    s = fmaf(__uint_as_float(v.x & 0xffff0000u), a.y, s);
                    s = fmaf(__uint_as_float(v.y << 16), a.z, s);
                    s = fmaf(__uint_as_float(v.y & 0xffff0000u), a.w, s);
                    s = fmaf(__uint_as_float(v.z << 16), b.x, s);
                    s = fmaf(__uint_as_float(v.z & 0xffff0000u), b.y, s);
                    s = fmaf(__uint_as_float(v.w << 16), b.z, s);
                    s = fmaf(__uint_as_float(v.w & 0xffff0000u), b.w, s);
                    acc[j][m] = s;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < RL; ++j)
#pragma unroll
        for (int m = 0; m < MG; ++m) {
            if (m < mg) {
                const float s = somar_grupo<32>(acc[j][m]);
                if (lane == 0 && r0 + j < LINHAS_ROUTER) logits[size_t(m0 + m) * LINHAS_ROUTER + r0 + j] = s;
            }
        }
}

/**
 * Corpo do top-k e da tabela de slots: um bloco de 32 waves, wave w trata os tokens w e w + 32.
 *
 * @param logits FP32 [M][513] do corpo_router
 * @param M tokens (1..M_MAX)
 * @param tab tabela de slots de saída
 * @param ids_saida escolha [M][10] na ordem de seleção (conferência)
 * @param pesos_saida pesos renormalizados [M][10] (conferência)
 * @return void
 * @llmdoc Bloco de 1024 threads. A lane l guarda os experts l + 32j (j < 16). Softmax FP32 (expf), 10 rodadas de
 *     máximo por (prob, menor índice) com borboleta de 5 passos (DPP row_xmask 1/2/4/8 + permlanex16), o vencedor
 *     vira −1. União: máscara de 64 bits por expert (ds_or_b64), compactação pela wave 0 com ballot de 32 em 16
 *     blocos (ordem crescente de id) e soma prefixa dos n_tok por DPP; o compartilhado é o último slot com os M
 *     tokens. Por fim cada (token, escolha) grava sua posição no slot (popcount da máscara abaixo do token) e a
 *     linha compacta da combinação, tudo em paralelo. Quando LEITURA_COERENTE == true, lê logits diretamente do GL2
 *     com __hip_atomic_load (escopo agent), eliminando a cópia intermediária de 32,8 KiB em LDS.
 */
template <bool LEITURA_COERENTE = false>
__device__ void corpo_topk(const float* __restrict__ logits, int M, TabelaSlots* __restrict__ tab,
                           int* __restrict__ ids_saida, float* __restrict__ pesos_saida) {
    auto ler_lg = [](const float* p) -> float {
        if constexpr (LEITURA_COERENTE) {
            return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            return *p;
        }
    };
    __shared__ unsigned long long mascara[N_EXPERTS];
    __shared__ int16_t slot_de[N_EXPERTS];
    __shared__ uint32_t base_de[SLOTS_MAX];
    __shared__ int ids_l[M_MAX][TOPK];
    __shared__ float pesos_l[M_MAX][TOPK];
    __shared__ float gate_l[M_MAX];
    __shared__ uint32_t n_l;
    const int onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < N_EXPERTS; i += blockDim.x) mascara[i] = 0;
    __syncthreads();
    for (int m = onda; m < M; m += blockDim.x / 32) {
        const float* lg = logits + size_t(m) * LINHAS_ROUTER;
        float v[N_EXPERTS / 32];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < N_EXPERTS / 32; ++j) {
            v[j] = ler_lg(&lg[lane + 32 * j]);
            mx = fmaxf(mx, v[j]);
        }
        mx = fmaxf(mx, trocar_xor<1>(mx));
        mx = fmaxf(mx, trocar_xor<2>(mx));
        mx = fmaxf(mx, trocar_xor<4>(mx));
        mx = fmaxf(mx, trocar_xor<8>(mx));
        mx = fmaxf(mx, trocar_xor<16>(mx));
        float soma = 0.f;
#pragma unroll
        for (int j = 0; j < N_EXPERTS / 32; ++j) {
            v[j] = expf(v[j] - mx);
            soma += v[j];
        }
        soma = somar_grupo<32>(soma);
#pragma unroll
        for (int j = 0; j < N_EXPERTS / 32; ++j) v[j] = v[j] / soma;
        float escolhido_v[TOPK];
        int escolhido_i[TOPK];
        float soma_top = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float bv = v[0];
            int bi = lane;
#pragma unroll
            for (int j = 1; j < N_EXPERTS / 32; ++j)
                if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; }
#define F3MOE_PASSO(D)                                                     \
            {                                                              \
                const float ov = trocar_xor<D>(bv);                        \
                const int oi = trocar_xor_int<D>(bi);                      \
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } \
            }
            F3MOE_PASSO(1) F3MOE_PASSO(2) F3MOE_PASSO(4) F3MOE_PASSO(8) F3MOE_PASSO(16)
#undef F3MOE_PASSO
            escolhido_v[k] = bv;
            escolhido_i[k] = bi;
            soma_top += bv;
#pragma unroll
            for (int j = 0; j < N_EXPERTS / 32; ++j)
                if (bi == lane + 32 * j) v[j] = -1.f;
        }
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            if (lane == k) {
                const float p = escolhido_v[k] / soma_top;
                ids_l[m][k] = escolhido_i[k];
                pesos_l[m][k] = p;
                ids_saida[m * TOPK + k] = escolhido_i[k];
                pesos_saida[m * TOPK + k] = p;
                atomicOr(&mascara[escolhido_i[k]], 1ull << m);
            }
        }
        if (lane == 0) gate_l[m] = 1.f / (1.f + expf(-ler_lg(&lg[N_EXPERTS])));
    }
    __syncthreads();
    if (onda == 0) {
        uint32_t n = 0, base = 0;
        for (int q = 0; q < N_EXPERTS / 32; ++q) {
            const int e = q * 32 + lane;
            const unsigned long long mk = mascara[e];
            const uint32_t c = __popcll(mk);
            const uint32_t bal = __builtin_amdgcn_ballot_w32(mk != 0);
            const uint32_t pos = n + __builtin_amdgcn_mbcnt_lo(bal, 0);
            // soma prefixa inclusiva dos n_tok na wave: DPP row_shr 1/2/4/8 (lanes sem fonte recebem 0) dentro de cada
            // linha de 16 e a soma da linha 0 (lane 15) somada à linha 1; sem ds_bpermute
            uint32_t inc = c;
            inc += uint32_t(__builtin_amdgcn_update_dpp(0, int(inc), 0x111, 0xf, 0xf, false));
            inc += uint32_t(__builtin_amdgcn_update_dpp(0, int(inc), 0x112, 0xf, 0xf, false));
            inc += uint32_t(__builtin_amdgcn_update_dpp(0, int(inc), 0x114, 0xf, 0xf, false));
            inc += uint32_t(__builtin_amdgcn_update_dpp(0, int(inc), 0x118, 0xf, 0xf, false));
            const uint32_t linha0 = __builtin_amdgcn_readlane(inc, 15);
            if (lane >= 16) inc += linha0;
            if (mk != 0) {
                Slot& s = tab->slot[pos];
                s.expert = e;
                s.n_tok = c;
                s.base = base + inc - c;
                slot_de[e] = int16_t(pos);
                base_de[pos] = base + inc - c;
            }
            n += __popc(bal);
            base += __builtin_amdgcn_readlane(inc, 31);
        }
        if (lane == 0) {
            Slot& s = tab->slot[n];
            s.expert = COMPARTILHADO;
            s.n_tok = M;
            s.base = base;
            base_de[n] = base;
            tab->n_slots = n + 1;
            tab->n_compactos = base + M;
            n_l = n;
        }
    }
    __syncthreads();
    const uint32_t n = n_l;
    for (int i = threadIdx.x; i < M * TOPK; i += blockDim.x) {
        const int m = i / TOPK, k = i % TOPK;
        const int e = ids_l[m][k];
        const int s = slot_de[e];
        const uint32_t pos = __popcll(mascara[e] & ((1ull << m) - 1ull));
        tab->slot[s].tok[pos] = uint8_t(m);
        tab->slot[s].coef[pos] = pesos_l[m][k];
        int ordem = 0;  // posição do expert entre as 10 escolhas do token em ordem crescente de id (a da referência)
        for (int k2 = 0; k2 < TOPK; ++k2) ordem += ids_l[m][k2] < e;
        tab->linha[m][ordem] = base_de[s] + pos;
    }
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        tab->slot[n].tok[m] = uint8_t(m);
        tab->slot[n].coef[m] = gate_l[m];
        tab->linha[m][TOPK] = base_de[n] + m;
        tab->n_linhas[m] = LINHAS_TOKEN;
    }
}

/**
 * Carrega na LDS, em FP16 permutado, a ativação FP32 dos tokens de um slot (blocos de 8 de [k0, k0 + 8·nb)).
 *
 * @param xs destino LDS [linhas][nb] (uint4 = 8 FP16)
 * @param x ativação FP32 [M][2560]
 * @param tok tokens do slot (posição j → token)
 * @param n tokens válidos; as linhas n..linhas−1 recebem zero
 * @param linhas linhas a preencher (n arredondado para cima no ladrilho de tokens)
 * @param nb blocos de 8 por linha
 * @param k0 primeiro elemento
 * @return void
 * @llmdoc Conversão RNE FP32 → FP16; ordem [x0,x4,x1,x5,x2,x6,x3,x7] por bloco.
 */
__device__ __forceinline__ void carregar_x_fp16(uint4* xs, const float* __restrict__ x, const uint8_t* tok, int n,
                                                int linhas, int nb, int k0) {
    for (int i = threadIdx.x; i < linhas * nb; i += blockDim.x) {
        const int j = i / nb, q = i % nb;
        uint4 r = make_uint4(0, 0, 0, 0);
        if (j < n) {
            const float4* xm = reinterpret_cast<const float4*>(x + size_t(tok[j]) * OCULTO + k0 + q * 8);
            const float4 a = xm[0], c = xm[1];
            const meio2 p0 = {(_Float16)a.x, (_Float16)c.x}, p1 = {(_Float16)a.y, (_Float16)c.y};
            const meio2 p2 = {(_Float16)a.z, (_Float16)c.z}, p3 = {(_Float16)a.w, (_Float16)c.w};
            r = make_uint4(__builtin_bit_cast(uint32_t, p0), __builtin_bit_cast(uint32_t, p1),
                           __builtin_bit_cast(uint32_t, p2), __builtin_bit_cast(uint32_t, p3));
        }
        xs[i] = r;
    }
}

/**
 * Corpo do gate+up em VALU de um slot com até MC tokens: h[base + j][perm(linha)] = silu(gate·x)·(up·x) em FP16.
 *
 * @param b banco de experts
 * @param tab tabela de slots
 * @param x ativação FP32 [M][2560]
 * @param h saída FP16 [n_compactos][640], na ordem permutada da entrada do down
 * @param blocos_por_slot blocos do grid por slot
 * @param ladrilhos_por_onda ladrilhos que cada wave percorre
 * @return void
 * @llmdoc Grid SLOTS·blocos_por_slot; blocos de slot inexistente ou com mais de MC tokens (vão para o WMMA) saem
 *     juntos. Cada wave lê, por ladrilho, os T loads b128 do gate e os T do up (W linhas, L lanes por linha) antes
 *     de desquantizar; o desquant é feito uma vez e serve aos n_tok tokens (laço uniforme até MC).
 */
template <int MC, int L, bool LADRILHO>
__device__ void corpo_gate_up(const BancoExperts b, const TabelaSlots* __restrict__ tab, const float* __restrict__ x,
                              _Float16* __restrict__ h, int blocos_por_slot, int ladrilhos_por_onda) {
    using Geo = Geometria<OCULTO, INTER, L>;
    __shared__ uint4 xs[MC][OCULTO / 8];
    const int s = blockIdx.x / blocos_por_slot, c = blockIdx.x % blocos_por_slot;
    if (uint32_t(s) >= tab->n_slots) return;
    const Slot* sl = &tab->slot[s];
    const int n = int(sl->n_tok);
    if (n > MC) return;
    const int expert = sl->expert;
    const uint32_t base = sl->base;
    carregar_x_fp16(&xs[0][0], x, sl->tok, n, n, OCULTO / 8, 0);
    __syncthreads();
    const int onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int lado = lane % L, sub = lane / L;
    const uint8_t* gw = b.gate_w + size_t(expert) * BYTES_PESO;
    const uint8_t* uw = b.up_w + size_t(expert) * BYTES_PESO;
    const uint8_t* gs = b.gate_s + size_t(expert) * BYTES_ESCALA;
    const uint8_t* us = b.up_s + size_t(expert) * BYTES_ESCALA;
    for (int it = 0; it < ladrilhos_por_onda; ++it) {
        const int lad = (c * ladrilhos_por_onda + it) * ONDAS + onda;
        if (lad >= Geo::N_LAD) break;
        const int linha = lad * Geo::W + sub;
        uint4 vg[Geo::T], vu[Geo::T];
        uint32_t eg[Geo::T], eu[Geo::T];
#pragma unroll
        for (int t = 0; t < Geo::T; ++t) {
            const int g = lado + L * t;
            vg[t] = carregar_peso(gw + Geo::template desl_peso<LADRILHO>(linha, g));
            vu[t] = carregar_peso(uw + Geo::template desl_peso<LADRILHO>(linha, g));
            eg[t] = carregar_escala(gs + Geo::template desl_escala<LADRILHO>(linha, g));
            eu[t] = carregar_escala(us + Geo::template desl_escala<LADRILHO>(linha, g));
        }
        float ag[MC], au[MC];
#pragma unroll
        for (int j = 0; j < MC; ++j) ag[j] = au[j] = 0.f;
#pragma unroll
        for (int t = 0; t < Geo::T; ++t) {
            const int g = lado + L * t;
            uint32_t pg[16], pu[16];
            desquantizar_grupo(vg[t], pg);
            desquantizar_grupo(vu[t], pu);
            const float fg = escala_grupo(eg[t]), fu = escala_grupo(eu[t]);
#pragma unroll
            for (int j = 0; j < MC; ++j) {
                if (j < n) {
                    const uint4* xg = &xs[j][g * 4];
                    ag[j] = fmaf(produto_grupo(pg, xg, 0.f), fg, ag[j]);
                    au[j] = fmaf(produto_grupo(pu, xg, 0.f), fu, au[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MC; ++j) {
            if (j < n) {
                const float vgt = somar_grupo<L>(ag[j]);
                const float vut = somar_grupo<L>(au[j]);
                if (lado == 0) {
                    const float silu = vgt / (1.f + expf(-vgt));
                    h[size_t(base + j) * INTER + posicao_permutada(linha)] = (_Float16)(silu * vut);
                }
            }
        }
    }
}

/**
 * Corpo do down em VALU de um slot com até MC tokens: y_slot[base + j][linha] = coef[j] · (down·h[base + j]).
 *
 * @param b banco de experts
 * @param tab tabela de slots
 * @param h entrada FP16 [n_compactos][640] permutada (do gate+up)
 * @param y_slot saída FP32 [n_compactos][2560]
 * @param blocos_por_slot blocos do grid por slot
 * @param ladrilhos_por_onda ladrilhos que cada wave percorre
 * @return void
 * @llmdoc Mesmo esquema do gate+up com uma matriz (K = 640); h dos tokens do slot vai inteiro para a LDS
 *     (1,25 KB por token).
 */
template <int MC, int L, bool LADRILHO>
__device__ void corpo_down(const BancoExperts b, const TabelaSlots* __restrict__ tab, const _Float16* __restrict__ h,
                           float* __restrict__ y_slot, int blocos_por_slot, int ladrilhos_por_onda) {
    using Geo = Geometria<INTER, OCULTO, L>;
    __shared__ uint4 xs[MC][INTER / 8];
    const int s = blockIdx.x / blocos_por_slot, c = blockIdx.x % blocos_por_slot;
    if (uint32_t(s) >= tab->n_slots) return;
    const Slot* sl = &tab->slot[s];
    const int n = int(sl->n_tok);
    if (n > MC) return;
    const int expert = sl->expert;
    const uint32_t base = sl->base;
    float coef[MC];
#pragma unroll
    for (int j = 0; j < MC; ++j) coef[j] = j < n ? sl->coef[j] : 0.f;
    {
        const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base) * INTER);
        for (int i = threadIdx.x; i < n * (INTER / 8); i += blockDim.x) xs[i / (INTER / 8)][i % (INTER / 8)] = hm[i];
    }
    __syncthreads();
    const int onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int lado = lane % L, sub = lane / L;
    const uint8_t* dw = b.down_w + size_t(expert) * BYTES_PESO;
    const uint8_t* ds = b.down_s + size_t(expert) * BYTES_ESCALA;
    for (int it = 0; it < ladrilhos_por_onda; ++it) {
        const int lad = (c * ladrilhos_por_onda + it) * ONDAS + onda;
        if (lad >= Geo::N_LAD) break;
        const int linha = lad * Geo::W + sub;
        uint4 vd[Geo::T];
        uint32_t ed[Geo::T];
#pragma unroll
        for (int t = 0; t < Geo::T; ++t) {
            const int g = lado + L * t;
            vd[t] = carregar_peso(dw + Geo::template desl_peso<LADRILHO>(linha, g));
            ed[t] = carregar_escala(ds + Geo::template desl_escala<LADRILHO>(linha, g));
        }
        float ad[MC];
#pragma unroll
        for (int j = 0; j < MC; ++j) ad[j] = 0.f;
#pragma unroll
        for (int t = 0; t < Geo::T; ++t) {
            const int g = lado + L * t;
            uint32_t pd[16];
            desquantizar_grupo(vd[t], pd);
            const float fd = escala_grupo(ed[t]);
#pragma unroll
            for (int j = 0; j < MC; ++j)
                if (j < n) ad[j] = fmaf(produto_grupo(pd, &xs[j][g * 4], 0.f), fd, ad[j]);
        }
#pragma unroll
        for (int j = 0; j < MC; ++j) {
            if (j < n) {
                const float v = somar_grupo<L>(ad[j]);
                if (lado == 0) y_slot[size_t(base + j) * OCULTO + linha] = coef[j] * v;
            }
        }
    }
}

typedef _Float16 meio16 __attribute__((ext_vector_type(16)));
typedef float real8 __attribute__((ext_vector_type(8)));
typedef uint32_t palavra8 __attribute__((ext_vector_type(8)));

/**
 * Operando WMMA (16 FP16) a partir de 8 palavras de pares.
 *
 * @param p pares FP16 (bits)
 * @param o primeira palavra (0 ou 8)
 * @return meio16
 * @llmdoc O elemento 2i/2i+1 do operando é o par p[o+i]; o K do WMMA fica permutado igual nos dois operandos.
 */
__device__ __forceinline__ meio16 operando(const uint32_t (&p)[16], int o) {
    const palavra8 w = {p[o], p[o + 1], p[o + 2], p[o + 3], p[o + 4], p[o + 5], p[o + 6], p[o + 7]};
    return __builtin_bit_cast(meio16, w);
}

/**
 * Operando WMMA da ativação: 16 FP16 (dois blocos de 8 permutados) de um token na LDS.
 *
 * @param q ponteiro LDS para os dois blocos
 * @return meio16
 * @llmdoc Dois ds_read_b128.
 */
__device__ __forceinline__ meio16 operando_lds(const uint4* q) {
    const uint4 a = q[0], c = q[1];
    const palavra8 w = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    return __builtin_bit_cast(meio16, w);
}

/**
 * Valor da lane K da própria linha de 16 lanes (DPP row_share).
 *
 * @param v valor da lane
 * @return valor da lane K (meia 0) ou 16 + K (meia 1)
 * @llmdoc Sem ds_bpermute.
 */
template <int K> __device__ __forceinline__ float da_lane_da_linha(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x150 + K, 0xf, 0xf, false));
}

/**
 * Escalas das 8 linhas do acumulador WMMA da lane (linhas 2i + lane/16).
 *
 * @param f escala da linha (lane & 15) + (lane >> 4) (mod 16) do bloco de 16, lida pela própria lane
 * @param e8 saída
 * @return void
 * @llmdoc A meia 1 carrega a escala da linha seguinte; row_share(2i) entrega à meia 0 a linha 2i e à meia 1 a 2i + 1.
 */
__device__ __forceinline__ void escalas_acumulador(float f, float (&e8)[8]) {
    e8[0] = da_lane_da_linha<0>(f);
    e8[1] = da_lane_da_linha<2>(f);
    e8[2] = da_lane_da_linha<4>(f);
    e8[3] = da_lane_da_linha<6>(f);
    e8[4] = da_lane_da_linha<8>(f);
    e8[5] = da_lane_da_linha<10>(f);
    e8[6] = da_lane_da_linha<12>(f);
    e8[7] = da_lane_da_linha<14>(f);
}

/**
 * Um grupo de 32 de 16 linhas × 16 tokens por WMMA: acc += escala_linha · (A·B), com A desquantizado em
 * registrador.
 *
 * @param p pares FP16 da linha da lane (lane % 16), grupo inteiro
 * @param xg LDS do token da lane (lane % 16), 4 blocos de 8 do grupo
 * @param esc escala de cada linha de saída da lane (linhas 2i + lane/16)
 * @param acc acumulador 16×16 no leiaute C do WMMA wave32
 * @return void
 * @llmdoc Dois v_wmma_f32_16x16x16_f16 (K = 0..15 e 16..31 do grupo) num acumulador zerado, depois 8 FMAs com a
 *     escala por linha: a escala E8M0 é por (linha, grupo), então não pode ficar fora da soma sobre K.
 */
__device__ __forceinline__ void grupo_wmma(const uint32_t (&p)[16], const uint4* xg, const float (&esc)[8],
                                           real8& acc) {
    real8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(operando(p, 0), operando_lds(xg), z);
    z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(operando(p, 8), operando_lds(xg + 2), z);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(z[i], esc[i], acc[i]);
}

/**
 * Corpo do gate+up por WMMA de um slot com mais de MC_VALU tokens (prefill, compartilhado, experts populares).
 *
 * @param b banco de experts
 * @param tab tabela de slots
 * @param x ativação FP32 [M][2560]
 * @param h saída FP16 [n_compactos][640] permutada
 * @param mc_valu slots com n_tok ≤ mc_valu ficam com o corpo VALU
 * @return void
 * @param s slot do item
 * @param rb bloco de 64 linhas do item
 * @param xs LDS da fatia da ativação (64 tokens × KC FP16)
 * @llmdoc Item (slot, rb): o bloco (4 waves) faz 64 linhas de gate e de up, a wave 16 linhas × até 64 tokens
 *     (4 ladrilhos de 16 tokens, laço uniforme). K em fatias de KC elementos: a ativação da fatia vai para a LDS
 *     (64 tokens × KC FP16) e os GC = KC/32 loads b128 de gate e de up da lane (linha lane % 16; as duas metades da
 *     wave repetem os operandos, como o WMMA wave32 exige) da fatia seguinte saem no topo da iteração, antes da
 *     conta da atual. A escala da linha 2i + lane/16 do acumulador chega por DPP row_share (escalas_acumulador).
 */
template <int L, bool LADRILHO, int KC>
__device__ __forceinline__ void item_gate_up_wmma(const BancoExperts b, const TabelaSlots* __restrict__ tab,
                                                  const float* __restrict__ x, _Float16* __restrict__ h, int mc_valu,
                                                  int s, int rb, uint4 (*xs)[KC / 8]) {
    using Geo = Geometria<OCULTO, INTER, L>;
    constexpr int GC = KC / 32;
    const Slot* sl = &tab->slot[s];
    const int n = int(sl->n_tok);
    if (n <= mc_valu) return;
    const int tt = (n + 15) / 16;
    const int expert = sl->expert;
    const uint32_t base = sl->base;
    const int onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r0 = rb * 64 + onda * 16;
    const int linha = r0 + (lane & 15);
    const int linha_esc = r0 + (((lane & 15) + (lane >> 4)) & 15);  // ver escalas_acumulador
    const uint8_t* gw = b.gate_w + size_t(expert) * BYTES_PESO;
    const uint8_t* uw = b.up_w + size_t(expert) * BYTES_PESO;
    const uint8_t* gs = b.gate_s + size_t(expert) * BYTES_ESCALA;
    const uint8_t* us = b.up_s + size_t(expert) * BYTES_ESCALA;
    real8 cg[4], cu[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) cg[t][i] = cu[t][i] = 0.f;
    uint4 pg[GC], pu[GC];  // fatia seguinte, carregada no topo da iteração anterior
    uint32_t sg[GC], su[GC];
#pragma unroll
    for (int q = 0; q < GC; ++q) {
        pg[q] = carregar_peso<false>(gw + Geo::template desl_peso<LADRILHO>(linha, q));
        pu[q] = carregar_peso<false>(uw + Geo::template desl_peso<LADRILHO>(linha, q));
        sg[q] = carregar_escala<false>(gs + Geo::template desl_escala<LADRILHO>(linha_esc, q));
        su[q] = carregar_escala<false>(us + Geo::template desl_escala<LADRILHO>(linha_esc, q));
    }
    for (int k0 = 0; k0 < OCULTO; k0 += KC) {
        uint4 vg[GC], vu[GC];
        uint32_t eg[GC], eu[GC];
#pragma unroll
        for (int q = 0; q < GC; ++q) {
            vg[q] = pg[q];
            vu[q] = pu[q];
            eg[q] = sg[q];
            eu[q] = su[q];
        }
        if (k0 + KC < OCULTO) {
#pragma unroll
            for (int q = 0; q < GC; ++q) {
                const int g = (k0 + KC) / 32 + q;
                pg[q] = carregar_peso<false>(gw + Geo::template desl_peso<LADRILHO>(linha, g));
                pu[q] = carregar_peso<false>(uw + Geo::template desl_peso<LADRILHO>(linha, g));
                sg[q] = carregar_escala<false>(gs + Geo::template desl_escala<LADRILHO>(linha_esc, g));
                su[q] = carregar_escala<false>(us + Geo::template desl_escala<LADRILHO>(linha_esc, g));
            }
        }
        __syncthreads();
        carregar_x_fp16(&xs[0][0], x, sl->tok, n, tt * 16, KC / 8, k0);
        __syncthreads();
#pragma unroll
        for (int q = 0; q < GC; ++q) {
            // gate e up em sequência: os pares de uma matriz morrem antes do desquant da outra (sem derramar).
#pragma unroll
            for (int mtx = 0; mtx < 2; ++mtx) {
                uint32_t p[16];
                desquantizar_grupo(mtx ? vu[q] : vg[q], p);
                const float f = escala_grupo(mtx ? eu[q] : eg[q]);
                float e8[8];
                escalas_acumulador(f, e8);
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (t < tt) grupo_wmma(p, &xs[t * 16 + (lane & 15)][q * 4], e8, mtx ? cu[t] : cg[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int j = t * 16 + (lane & 15);
        if (t < tt && j < n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r0 + 2 * i + (lane >> 4);
                const float g = cg[t][i], u = cu[t][i];
                h[size_t(base + j) * INTER + posicao_permutada(r)] = (_Float16)(g / (1.f + expf(-g)) * u);
            }
        }
    }
}

/**
 * Corpo do down por WMMA de um slot com mais de MC_VALU tokens.
 *
 * @param b banco de experts
 * @param tab tabela de slots
 * @param h entrada FP16 [n_compactos][640] permutada
 * @param y_slot saída FP32 [n_compactos][2560]
 * @param mc_valu slots com n_tok ≤ mc_valu ficam com o corpo VALU
 * @return void
 * @param s slot do item
 * @param rb bloco de 64 linhas do item
 * @param xs LDS da fatia (64 tokens × 320 FP16 = 40 KB)
 * @llmdoc Item (slot, rb): bloco de 64 linhas, wave de 16 linhas × até 64 tokens; K = 640 em duas fatias de 320.
 */
template <int L, bool LADRILHO>
__device__ __forceinline__ void item_down_wmma(const BancoExperts b, const TabelaSlots* __restrict__ tab,
                                               const _Float16* __restrict__ h, float* __restrict__ y_slot,
                                               int mc_valu, int s, int rb,
                                               uint4 (*xs)[((INTER % 320 == 0) ? 320 : 256) / 8]) {
    using Geo = Geometria<INTER, OCULTO, L>;
    constexpr int KC = (INTER % 320 == 0) ? 320 : 256, GC = KC / 32;
    static_assert(INTER % KC == 0, "INTER deve ser múltiplo de KC na fatia WMMA");
    const Slot* sl = &tab->slot[s];
    const int n = int(sl->n_tok);
    if (n <= mc_valu) return;
    const int tt = (n + 15) / 16;
    const int expert = sl->expert;
    const uint32_t base = sl->base;
    const int onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r0 = rb * 64 + onda * 16;
    const int linha = r0 + (lane & 15);
    const int linha_esc = r0 + (((lane & 15) + (lane >> 4)) & 15);  // ver escalas_acumulador
    const uint8_t* dw = b.down_w + size_t(expert) * BYTES_PESO;
    const uint8_t* ds = b.down_s + size_t(expert) * BYTES_ESCALA;
    real8 cd[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) cd[t][i] = 0.f;
    for (int k0 = 0; k0 < INTER; k0 += KC) {
        uint4 vd[GC];
        uint32_t ed[GC];
#pragma unroll
        for (int q = 0; q < GC; ++q) {
            const int g = k0 / 32 + q;
            vd[q] = carregar_peso<false>(dw + Geo::template desl_peso<LADRILHO>(linha, g));
            ed[q] = carregar_escala<false>(ds + Geo::template desl_escala<LADRILHO>(linha_esc, g));
        }
        __syncthreads();
        for (int i = threadIdx.x; i < tt * 16 * (KC / 8); i += blockDim.x) {
            const int j = i / (KC / 8), q = i % (KC / 8);
            xs[j][q] = j < n ? reinterpret_cast<const uint4*>(h + size_t(base + j) * INTER + k0)[q]
                             : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < GC; ++q) {
            uint32_t pd[16];
            desquantizar_grupo(vd[q], pd);
            const float fd = escala_grupo(ed[q]);
            float e8[8];
            escalas_acumulador(fd, e8);
#pragma unroll
            for (int t = 0; t < 4; ++t)
                if (t < tt) grupo_wmma(pd, &xs[t * 16 + (lane & 15)][q * 4], e8, cd[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int j = t * 16 + (lane & 15);
        if (t < tt && j < n) {
            const float c = sl->coef[j];
#pragma unroll
            for (int i = 0; i < 8; ++i) y_slot[size_t(base + j) * OCULTO + r0 + 2 * i + (lane >> 4)] = c * cd[t][i];
        }
    }
}

/**
 * Corpo do gate+up por WMMA: laço persistente sobre os itens (slot, bloco de 64 linhas) dos slots grandes.
 *
 * @param b banco de experts
 * @param tab tabela de slots
 * @param x ativação FP32 [M][2560]
 * @param h saída FP16 [n_compactos][640] permutada
 * @param mc_valu slots com n_tok ≤ mc_valu ficam com o corpo VALU (pulados aqui sem custo de lançamento)
 * @return void
 * @llmdoc Grid fixo (ex.: 160 blocos); o bloco percorre os itens blockIdx.x, blockIdx.x + gridDim.x, … Um grid
 *     de um bloco por item lançava milhares de blocos vazios (os slots pequenos) e custava ~1 ms com M = 32.
 */
template <int L, bool LADRILHO, int KC>
__device__ void corpo_gate_up_wmma(const BancoExperts b, const TabelaSlots* __restrict__ tab,
                                   const float* __restrict__ x, _Float16* __restrict__ h, int mc_valu) {
    constexpr int BLOCOS = INTER / 64;
    __shared__ uint4 xs[M_MAX][KC / 8];
    const int itens = int(tab->n_slots) * BLOCOS;
    for (int i = blockIdx.x; i < itens; i += gridDim.x)
        if (int(tab->slot[i / BLOCOS].n_tok) > mc_valu)
            item_gate_up_wmma<L, LADRILHO, KC>(b, tab, x, h, mc_valu, i / BLOCOS, i % BLOCOS, xs);
}

/**
 * Corpo do down por WMMA: laço persistente sobre os itens (slot, bloco de 64 linhas) dos slots grandes.
 *
 * @param b banco de experts
 * @param tab tabela de slots
 * @param h entrada FP16 [n_compactos][640] permutada
 * @param y_slot saída FP32 [n_compactos][2560]
 * @param mc_valu slots com n_tok ≤ mc_valu ficam com o corpo VALU
 * @return void
 * @llmdoc Mesmo laço do corpo_gate_up_wmma, 40 itens por slot.
 */
template <int L, bool LADRILHO>
__device__ void corpo_down_wmma(const BancoExperts b, const TabelaSlots* __restrict__ tab,
                                const _Float16* __restrict__ h, float* __restrict__ y_slot, int mc_valu) {
    constexpr int BLOCOS = OCULTO / 64;
    constexpr int KC = (INTER % 320 == 0) ? 320 : 256;
    __shared__ uint4 xs[M_MAX][KC / 8];
    const int itens = int(tab->n_slots) * BLOCOS;
    for (int i = blockIdx.x; i < itens; i += gridDim.x)
        if (int(tab->slot[i / BLOCOS].n_tok) > mc_valu)
            item_down_wmma<L, LADRILHO>(b, tab, h, y_slot, mc_valu, i / BLOCOS, i % BLOCOS, xs);
}

/**
 * Corpo da combinação: y[m][r] = Σ das linhas compactas do token m em y_slot, na ordem da tabela.
 *
 * @param tab tabela de slots
 * @param y_slot parcelas FP32 [n_compactos][2560]
 * @param M tokens
 * @param y saída FP32 [M][2560]
 * @return void
 * @llmdoc Uma thread por (m, r), grid (10, M). Ordem fixa: as 10 escolhas por id crescente e o compartilhado por
 *     último; sem atomic numérico.
 */
__device__ void corpo_combinar(const TabelaSlots* __restrict__ tab, const float* __restrict__ y_slot, int M,
                               float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= OCULTO || m >= M) return;
    const uint32_t nl = tab->n_linhas[m];
    float acc = 0.f;
    for (uint32_t k = 0; k < nl; ++k) acc += y_slot[size_t(tab->linha[m][k]) * OCULTO + i];
    y[size_t(m) * OCULTO + i] = acc;
}

}  // namespace f3moe
