// MoE W4A16 MXFP4 do gfx1151 (wave32): tabela de slots do top-10 de 512 experts e as primitivas do GEMV e do WMMA.
//
// Responsabilidades:
// - top-k: softmax FP32 de 512, 10 maiores por torneio na wave (DPP row_xmask + v_permlanex16), desempate pelo menor
//   índice (o argsort estável da referência), renormalização, sigmoid do gate do compartilhado, e a tabela de slots
//   (união dos experts dos M ≤ 64 tokens em ordem crescente de id, cada slot com a lista compacta dos seus tokens;
//   compartilhado no fim);
// - desquant E2M1 → FP16 em VALU (bits, sem LUT de memória), produto por v_dot2_f32_f16 com acumulação FP32 por grupo
//   de 32 e escala E8M0 aplicada por grupo como 2^(e−113) montada pelos bits do FP32;
// - grupo de 16 linhas × 16 tokens por v_wmma_f32_16x16x16_f16 com o mesmo desquant alimentando o operando A.
//
// Desquant: o código E2M1 (s e1 e0 m) posto nos bits 15 e 11..9 de um FP16 vale exatamente E2M1 × 2^−14 (normais e
// o subnormal 0,5 → 2^−15), então o FP16 sai com 4 operações por par e a escala do grupo vira 2^(e−127+14). Os
// pares FP16 juntam os nibbles j e j+4 de cada palavra de 32 bits (elementos 8d+j e 8d+j+4); a ativação fica na LDS
// na mesma ordem permutada ([x0,x4,x1,x5,x2,x6,x3,x7] por bloco de 8), e um ds_read_b128 entrega os 4 pares.
//
// Leiaute do banco de experts (U8, dois E2M1 por byte, par no nibble baixo; escala E8M0 U8 por grupo de 32): em
// ladrilho. Para L lanes por linha, T = (K/32)/L passos e W = 32/L linhas por ladrilho, o ladrilho q guarda os pesos
// das linhas qW..qW+W−1 como [t][lane][16 B], lane = (linha%W)·L + g%L, t = g/L (g = grupo de 32 da linha), e as
// escalas como [t][lane][1 B]. Cada load b128 da wave lê 512 B contíguos e cada load de escala lê 32 B contíguos. A
// conversão é uma permutação de blocos de 16 B (host, leiaute_pesos.h).
// Bancos: cada matriz é um vetor de EXPERTS + 1 blocos (o último é o compartilhado) de BYTES_PESO e BYTES_ESCALA.
//
// @package megakernel.native.gfx1151.f3_moe
// @llmdoc Só funções de device. Ativação FP16: x e h acima de 65504 viram inf e aparecem na saída (sem saturar). A
//     escala E8M0 > 240 é recusada no host (estoura o expoente FP32 do 2^(e−113)).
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

/**
 * Valor da lane l ^ D da wave32.
 *
 * @param v valor da lane
 * @return valor da lane parceira
 * @llmdoc D < 16: DPP row_xmask (dentro da linha de 16 lanes); D = 16: v_permlanex16_b32 com a seleção identidade
 *     (lane l lê a lane l da outra linha). Exige todas as lanes ativas.
 */
template <int D> __device__ __forceinline__ float trocar_xor(float v) {
    static_assert(D == 1 || D == 2 || D == 4 || D == 8 || D == 16, "wave32 xor");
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
 * @param p pares FP16 do grupo (16 meio2, já desquantizados)
 * @param xg ponteiro LDS para o 1º dos 4 blocos de 8 da ativação do grupo
 * @param acc acumulador FP32 de entrada
 * @return acc + Σ do grupo (sem escala)
 * @llmdoc 16 v_dot2_f32_f16 em 4 cadeias independentes e 4 ds_read_b128; xv é o uint4 do HIP (struct), então o
 *     bit_cast de .y/.z/.w lê o componente certo.
 */
__device__ __forceinline__ float produto_grupo(const uint32_t (&p)[16], const uint4* xg, float acc) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;  // 4 cadeias independentes (VOPD v_dual_dot2acc)
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint4 xv = xg[d];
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
    static_assert(LINHAS * K / 2 == BYTES_PESO, "matrix bytes");

    /** Deslocamento do peso (linha, g). @param linha linha @param g grupo @return bytes @llmdoc Ladrilho. */
    __device__ __forceinline__ static uint32_t desl_peso(int linha, int g) {
        return uint32_t(linha / W) * (T * 512) + uint32_t(g / L) * 512 + uint32_t((linha % W) * L + g % L) * 16;
    }
    /** Deslocamento da escala (linha, g). @param linha linha @param g grupo @return bytes @llmdoc idem. */
    __device__ __forceinline__ static uint32_t desl_escala(int linha, int g) {
        return uint32_t(linha / W) * (T * 32) + uint32_t(g / L) * 32 + uint32_t((linha % W) * L + g % L);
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
 * Soma prefixa inclusiva de um inteiro por via dentro da wave32.
 *
 * @param valor parcela da via
 * @param lane via, de 0 a 31
 * @return soma das parcelas das vias 0..lane
 * @llmdoc DPP row_shr 1/2/4/8 (vias sem fonte recebem 0) dentro de cada linha de 16, e a soma da linha 0 (via 15)
 *     somada à linha 1; sem ds_bpermute.
 */
__device__ __forceinline__ uint32_t soma_prefixa_onda(uint32_t valor, int lane) {
    valor += uint32_t(__builtin_amdgcn_update_dpp(0, int(valor), 0x111, 0xf, 0xf, false));
    valor += uint32_t(__builtin_amdgcn_update_dpp(0, int(valor), 0x112, 0xf, 0xf, false));
    valor += uint32_t(__builtin_amdgcn_update_dpp(0, int(valor), 0x114, 0xf, 0xf, false));
    valor += uint32_t(__builtin_amdgcn_update_dpp(0, int(valor), 0x118, 0xf, 0xf, false));
    const uint32_t linha0 = __builtin_amdgcn_readlane(valor, 15);
    return lane >= 16 ? valor + linha0 : valor;
}

/**
 * Corpo do top-k e da tabela de slots: um bloco de 32 waves, wave w trata os tokens w e w + 32.
 *
 * @param logits FP32 [M][LINHAS_ROUTER] (roteados e gate do compartilhado)
 * @param M tokens (1..M_MAX)
 * @param tab tabela de slots de saída
 * @return void
 * @llmdoc Bloco de 1024 threads. A lane l guarda os experts l + 32j (j < 16). Softmax FP32 (expf), 10 rodadas de
 *     máximo por (prob, menor índice) com borboleta de 5 passos (DPP row_xmask 1/2/4/8 + permlanex16), o vencedor
 *     vira −1. União: máscara de 64 bits por expert (ds_or_b64), compactação pela wave 0 com ballot de 32 em 16
 *     blocos (ordem crescente de id) e soma prefixa dos n_tok por DPP; o compartilhado é o último slot com os M
 *     tokens. Por fim cada (token, escolha) grava sua posição no slot (popcount da máscara abaixo do token) e a
 *     linha compacta da combinação, tudo em paralelo. Os logits vêm direto do GL2 por
 *     __hip_atomic_load (escopo agent), sem a cópia intermediária de 32,8 KiB em LDS. O logit do compartilhado é pedido
 *     junto com os dos roteados, e as máscaras da wave 0 saem todas antes da primeira espera.
 */
__device__ void corpo_topk(const float* __restrict__ logits, int M, TabelaSlots* __restrict__ tab) {
    auto ler_lg = [](const float* p) -> float {
        return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
        const float lg_compartilhado = ler_lg(&lg[N_EXPERTS]);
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
                atomicOr(&mascara[escolhido_i[k]], 1ull << m);
            }
        }
        if (lane == 0) gate_l[m] = 1.f / (1.f + expf(-lg_compartilhado));
    }
    __syncthreads();
    if (onda == 0) {
        uint32_t n = 0, base = 0;
        unsigned long long mascara_via[N_EXPERTS / 32];
#pragma unroll
        for (int q = 0; q < N_EXPERTS / 32; ++q) mascara_via[q] = mascara[q * 32 + lane];
#pragma unroll
        for (int q = 0; q < N_EXPERTS / 32; ++q) {
            const int e = q * 32 + lane;
            const unsigned long long mk = mascara_via[q];
            const uint32_t c = __popcll(mk);
            const uint32_t bal = __builtin_amdgcn_ballot_w32(mk != 0);
            const uint32_t pos = n + __builtin_amdgcn_mbcnt_lo(bal, 0);
            const uint32_t inc = soma_prefixa_onda(c, lane);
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

}  // namespace f3moe
