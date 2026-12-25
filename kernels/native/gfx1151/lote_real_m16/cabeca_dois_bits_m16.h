/**
 * Triagem de poucos bits comum à cabeça do alvo e à base da cabeça podada do rascunho.
 *
 * Responsabilidades:
 * - empacotar na GPU, uma vez, cada peso em um de quatro níveis (-3, -1, 1 e 3 vezes o passo da linha), com os pesos INT8 de poucas
 *   colunas exatas e a estatística de cada linha;
 * - estimar todos os logits lendo só esse plano, gravar a cota superior de cada unidade de duas linhas e escolher a linha de maior
 *   estimativa de cada token.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Quem escolhe o token é o refino, com a conta exata: o corte é o valor exato da linha de maior estimativa, e só as unidades
 *   cuja cota alcança o corte são refeitas. A janela é estatística, em desvios-padrão da estimativa. O estado aponta para as linhas
 *   que ganham, e então o erro da estimativa acompanha o próprio peso: a parcela `kappa` soma essa parte. A soma dos níveis é
 *   inteira (ativação em INT8 por token, `v_dot4_i32_iu8`), então não depende da ordem.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include "aquecer_codigo.h"
#include "densas_hc_m16.h"
#include "../amostragem_espalhada_m16.h"
#include "../argmax_chave.h"
#include "../dimensoes_modelo.h"
#include "../f3_saida/w8a16_device.h"

namespace megakernel::lote_real_m16 {

/** Grupos de 256 threads da triagem e dos refinos (dois por CU). */
inline constexpr uint32_t CABECA_GRUPOS = 80u;
/**
 * Grupos da triagem em VALU: 20 WGPs vezes os que cabem em cada um, pelos registradores.
 *
 * @tparam M tokens do lançamento (1..4)
 * @tparam BITS bits por peso
 */
template <int M, int BITS>
inline constexpr uint32_t GRUPOS_TRIAGEM_VALU = dimensoes_modelo::OCULTO > 2048 && M > 2 && BITS == 2 ? 60u : CABECA_GRUPOS;
/** Colunas cujos pesos entram exatos, em INT8, na triagem. */
inline constexpr int CABECA_EXATAS = 16;
/**
 * Janela da triagem do alvo, em desvios-padrão da estimativa.
 *
 * @llmdoc Conferida em 43.884 escolhas reais dos dois modelos, contra a matriz inteira, com temperatura 0, 0,7 e 1: com janela 4 seis
 *   escolhas ainda mudam com os dois estágios, e de 5 em diante nenhuma. O resto é folga, e custa pouco: só aumenta as linhas do refino.
 *   A poda é estatística, sem garantia matemática.
 */
inline constexpr float CABECA_Z_ALVO = 8.0f;
/** Janela da base do rascunho, sem folga: perder a melhor linha aqui só custaria um rascunho, que a cabeça do alvo confere. */
inline constexpr float CABECA_Z_RASCUNHO = 4.0f;
/** Linhas por bloco do plano, atendido por uma onda. */
inline constexpr int CABECA_LINHAS_BLOCO = 8;
/** Linhas por cota gravada. */
inline constexpr int CABECA_LINHAS_COTA = 2;
/** Colunas do plano por via. */
inline constexpr int CABECA_COLUNAS_VIA = dimensoes_modelo::OCULTO / 32;
/** Grupos de quatro colunas por via. */
inline constexpr int CABECA_QUARTETOS = CABECA_COLUNAS_VIA / 4;
/** Leituras de 16 B de níveis por via em cada bloco; mais uma, de 4 B, traz as colunas exatas. @tparam BITS bits por peso */
template <int BITS>
inline constexpr int LEITURAS_CABECA = CABECA_LINHAS_BLOCO * CABECA_COLUNAS_VIA * BITS / 128;
static_assert(LEITURAS_CABECA<1> * 128 == CABECA_LINHAS_BLOCO * CABECA_COLUNAS_VIA, "each lane must read whole 16-byte words of levels");
static_assert(CABECA_QUARTETOS == 16 || CABECA_QUARTETOS == 20, "a lane keeps four or five words of levels per row");

/**
 * Lugar de uma palavra de níveis entre as de uma via.
 *
 * @param r linha do bloco
 * @param w palavra da linha, com 16 colunas
 * @return int posição: as quatro primeiras palavras da linha `r` ficam na leitura `r`; a quinta, na leitura `8 + r / 4`
 */
__device__ constexpr int palavra_do_plano(int r, int w) { return w < 4 ? r * 4 + w : CABECA_LINHAS_BLOCO * 4 + r; }

/** Palavra e deslocamento dos códigos de quatro colunas entre as palavras de uma via. */
struct LugarDoQuarteto {
    int palavra, desloca;
};
/**
 * Lugar dos códigos de um quarteto.
 *
 * @tparam BITS bits por peso (1 ou 2)
 * @param r linha do bloco
 * @param q quarteto da via
 * @return LugarDoQuarteto o código da coluna `b` do quarteto fica nos bits `desloca + 8 b`; com 1 bit e 20 quartetos, os quatro últimos de
 *   duas linhas dividem uma palavra
 */
template <int BITS>
__device__ constexpr LugarDoQuarteto lugar_do_quarteto(int r, int q) {
    if constexpr (BITS == 2) return {palavra_do_plano(r, q >> 2), 2 * (q & 3)};
    return q < 16 ? LugarDoQuarteto{r * 2 + (q >> 3), q & 7} : LugarDoQuarteto{CABECA_LINHAS_BLOCO * 2 + (r >> 1), (q & 3) + 4 * (r & 1)};
}
/** Bytes de um bloco: níveis e colunas exatas. @tparam BITS bits por peso */
template <int BITS>
inline constexpr size_t BYTES_BLOCO_CABECA = size_t(LEITURAS_CABECA<BITS>) * 512u + size_t(CABECA_LINHAS_BLOCO * CABECA_EXATAS);
/** Mantém um código por byte. @tparam BITS bits por peso */
template <int BITS>
inline constexpr uint32_t MASCARA_CABECA = BITS == 2 ? 0x03030303u : 0x01010101u;

/** @tparam BITS bits por peso @param linhas linhas da matriz, múltiplo de 8 @return size_t bytes do plano */
template <int BITS>
__host__ __device__ constexpr size_t bytes_plano_cabeca(size_t linhas) { return linhas / size_t(CABECA_LINHAS_BLOCO) * BYTES_BLOCO_CABECA<BITS>; }

/** Estatística de uma linha fora das colunas exatas. */
struct ParDoisBitsM16 {
    float s_h;       ///< escala vezes o passo de mínimos quadrados dos níveis
    float s_mu;      ///< escala vezes a média do resíduo
    float s_rho;     ///< escala vezes o desvio-padrão do resíduo
    float kappa;     ///< energia do resíduo sobre a dos níveis: a fração que ele soma ao logit quando `x` aponta para a linha
};

/** @param linhas linhas da matriz @return size_t bytes da estatística: `ParDoisBitsM16` de cada linha e, depois, a escala INT8 das colunas exatas */
__host__ __device__ constexpr size_t bytes_par_dois_bits(size_t linhas) { return linhas * (sizeof(ParDoisBitsM16) + sizeof(float)); }

/** Colunas que a triagem soma com o peso exato. */
struct ColunasCabecaM16 {
    uint16_t lista[CABECA_EXATAS];                       ///< índices em ordem crescente
    uint32_t mapa[dimensoes_modelo::OCULTO / 32];        ///< bit `c % 32` da palavra `c / 32` ligado = coluna `c` é exata
};

/** Fonte INT8 por linha do empacotamento: a `lm_head` do alvo. */
struct LinhasInt8M16 {
    const int8_t* peso;    ///< [linhas][OCULTO]
    const float* escala;   ///< [linhas]
    /** @param linha linha @param c coluna @return float peso em unidades de `passo` */
    __device__ __forceinline__ float valor(int linha, int c) const { return float(peso[size_t(linha) * dimensoes_modelo::OCULTO + c]); }
    /** @param linha linha @param maior maior módulo da linha, sem uso @return float escala da linha */
    __device__ __forceinline__ float passo(int linha, float /*maior*/) const { return escala[linha]; }
    /** @param linha linha @return float quanto vale uma unidade de `valor` */
    __device__ __forceinline__ float unidade(int linha) const { return escala[linha]; }
};

/** Fonte MXFP4 em ladrilhos do empacotamento: a base da cabeça podada do rascunho. */
struct LinhasMXFP4M16 {
    const uint8_t* peso;    ///< ladrilhos [OCULTO/32][16][16 B] a cada PASSO_LADRILHO_CABECA bytes
    const uint8_t* escala;  ///< E8M0 [linhas/16][OCULTO/32][16]
    /** @param linha linha @param c coluna @return float peso */
    __device__ __forceinline__ float valor(int linha, int c) const {
        constexpr float MODULO[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const size_t ladrilho = size_t(linha >> 4), no = size_t(c >> 5) * 16u + size_t(linha & 15);
        const uint32_t byte = peso[ladrilho * PASSO_LADRILHO_CABECA + no * 16u + size_t((c & 31) >> 1)];
        const uint32_t codigo = (c & 1) ? (byte >> 4) : (byte & 15u);
        const float e = ldexpf(1.0f, int(escala[ladrilho * size_t(dimensoes_modelo::OCULTO / 32) * 16u + no]) - 127);
        return ((codigo & 8u) ? -MODULO[codigo & 7u] : MODULO[codigo & 7u]) * e;
    }
    /** @param linha linha, sem uso @param maior maior módulo da linha @return float escala INT8 da linha */
    __device__ __forceinline__ float passo(int /*linha*/, float maior) const { return maior > 0.0f ? maior / 127.0f : 1.0f; }
    /** @param linha linha, sem uso @return float quanto vale uma unidade de `valor` */
    __device__ __forceinline__ float unidade(int /*linha*/) const { return 1.0f; }
};

/**
 * Estimativa de um logit pela soma dos códigos.
 *
 * @tparam BITS bits por peso
 * @param p estatística da linha
 * @param escala escala INT8 da linha
 * @param codigos soma dos códigos vezes a ativação INT8
 * @param total soma da ativação INT8
 * @param passo_x passo do INT8 da ativação
 * @param norma_x norma da ativação
 * @param exato soma das colunas exatas, em unidades da escala da linha
 * @return float logit estimado; NaN se a ativação não é finita
 * @llmdoc `kappa` só entra com a parcela dos níveis positiva: ali o resíduo da linha também aponta para a ativação.
 */
template <int BITS>
__device__ __forceinline__ float estimativa_cabeca(const ParDoisBitsM16& p, float escala, int32_t codigos, int32_t total, float passo_x,
                                                   float norma_x, float exato) {
    const float dos_niveis = p.s_h * (float(2 * codigos - (2 * BITS - 1) * total) * passo_x);
    const float logit = fmaf(escala, exato, fmaf(p.kappa, fmaxf(dos_niveis, 0.0f), fmaf(p.s_mu, float(total) * passo_x, dos_niveis)));
    return logit + 0.0f * norma_x;
}

/**
 * Linha de maior estimativa de um token, gravada pela triagem.
 *
 * @param melhor saída da triagem [M]
 * @param m token
 * @return uint32_t linha
 */
__device__ __forceinline__ uint32_t linha_da_triagem(const long long* melhor, int m) { return ~uint32_t(uint64_t(f3s::ler_coerente(&melhor[m]))); }

/** @param v parcela da via @return float soma da onda, igual em todas as vias */
__device__ __forceinline__ float somar_onda_cabeca(float v) {
    v += f3s::trocar_xor<16>(v);
    v += f3s::trocar_xor<8>(v);
    v += f3s::trocar_xor<4>(v);
    v += f3s::trocar_xor<2>(v);
    return v + f3s::trocar_xor<1>(v);
}

/** @param v valor da via @param d distância em potência de 2 @return int32_t valor da via `l ^ d` */
__device__ __forceinline__ int32_t trocar_int_cabeca(int32_t v, int d) {
    return __float_as_int(f3s::trocar_xor_d(__int_as_float(v), d));
}

/**
 * Empacota uma matriz no plano de níveis e colunas exatas e calcula a estatística de cada linha.
 *
 * @tparam BITS bits por peso: com 1, só o sinal
 * @tparam Fonte LinhasInt8M16 ou LinhasMXFP4M16
 * @param fonte pesos de origem
 * @param colunas colunas exatas
 * @param linhas linhas da matriz
 * @param plano destino, bytes_plano_cabeca<BITS>(linhas)
 * @param par destino, bytes_par_dois_bits(linhas)
 * @return void
 * @llmdoc Grade (linhas / 8) × 32, uma onda por bloco, uma vez na subida. A via `l` cuida das colunas `l * COLUNAS_VIA + 0..`: o
 *   quarteto `q` da linha `r` fica em `lugar_do_quarteto<BITS>(r, q)`. Com 2 bits, o código `c` vale `2 c - 3`, e passa de um passo quem está
 *   além do desvio-padrão da linha; com 1 bit, vale `2 c - 1`.
 */
template <int BITS, class Fonte>
__global__ void __launch_bounds__(32) empacotar_cabeca_m16(Fonte fonte, const ColunasCabecaM16* __restrict__ colunas, int linhas,
                                                           uint32_t* __restrict__ plano, ParDoisBitsM16* __restrict__ par) {
    constexpr int CV = CABECA_COLUNAS_VIA;
    constexpr float RESTO = float(dimensoes_modelo::OCULTO - CABECA_EXATAS);
    const int via = int(threadIdx.x), bloco = int(blockIdx.x);
    constexpr int LEITURAS = LEITURAS_CABECA<BITS>;
    uint32_t* const base = plano + size_t(bloco) * (BYTES_BLOCO_CABECA<BITS> / 4u);
    __shared__ uint32_t s_palavras[32][LEITURAS * 4];
    uint32_t* const palavras = s_palavras[via];
    for (int i = 0; i < LEITURAS * 4; ++i) palavras[i] = 0u;
    for (int r = 0; r < CABECA_LINHAS_BLOCO; ++r) {
        const int linha = bloco * CABECA_LINHAS_BLOCO + r;
        float maior = 0.0f;
        for (int c = via * CV; c < (via + 1) * CV; ++c) maior = fmaxf(maior, fabsf(fonte.valor(linha, c)));
        for (int d = 16; d > 0; d >>= 1) maior = fmaxf(maior, __shfl_xor(maior, d, 32));
        const float s = fonte.passo(linha, maior);
        const bool inteiro = __is_same(Fonte, LinhasInt8M16);
        const float inv = inteiro ? 1.0f : 1.0f / s;
        auto exata = [&](int c) { return ((colunas->mapa[c >> 5] >> (c & 31)) & 1u) != 0u; };
        float quadrado = 0.0f;
        for (int c = via * CV; c < (via + 1) * CV; ++c) {
            const float q = exata(c) ? 0.0f : fonte.valor(linha, c) * inv;
            quadrado += q * q;
        }
        quadrado = somar_onda_cabeca(quadrado);
        const float desvio = sqrtf(quadrado / RESTO);
        float soma = 0.0f, comum = 0.0f, nivel = 0.0f, nivel2 = 0.0f;
        for (int i = 0; i < CV; ++i) {
            const int c = via * CV + i;
            if (exata(c)) continue;
            const float q = fonte.valor(linha, c) * inv;
            const uint32_t codigo = BITS == 1 ? (q < 0.0f ? 0u : 1u) : (q < 0.0f) ? (q < -desvio ? 0u : 1u) : (q > desvio ? 3u : 2u);
            const LugarDoQuarteto lugar = lugar_do_quarteto<BITS>(r, i >> 2);
            palavras[lugar.palavra] |= codigo << (lugar.desloca + 8 * (i & 3));
            const float n = 2.0f * float(codigo) - float(2 * BITS - 1);
            soma += q;
            comum += q * n;
            nivel += n;
            nivel2 += n * n;
        }
        int8_t* const exatos = reinterpret_cast<int8_t*>(base + LEITURAS * 128) + r * CABECA_EXATAS;
        for (int i = via; i < CABECA_EXATAS; i += 32) exatos[i] = int8_t(rintf(fonte.valor(linha, colunas->lista[i]) * inv));
        soma = somar_onda_cabeca(soma);
        comum = somar_onda_cabeca(comum);
        nivel = somar_onda_cabeca(nivel);
        nivel2 = somar_onda_cabeca(nivel2);
        if (via == 0) {
            const float h = comum / nivel2, mu = (soma - h * nivel) / RESTO;
            const float energia = fmaxf(0.0f, quadrado - h * comum), dos_niveis = h * comum;   // o resíduo é ortogonal aos níveis
            par[linha] = ParDoisBitsM16{s * h, s * mu, s * sqrtf(fmaxf(0.0f, energia / RESTO - mu * mu)), dos_niveis > 0.0f ? energia / dos_niveis : 0.0f};
            reinterpret_cast<float*>(par + linhas)[linha] = s;
        }
    }
    for (int i = 0; i < LEITURAS * 4; ++i) base[((i >> 2) * 32 + via) * 4 + (i & 3)] = palavras[i];
}

/** Bloco do plano pedido por uma via, com a estatística da linha que ela publica. @tparam BITS bits por peso */
template <int BITS>
struct BlocoDaCabecaM16 {
    uint4 niveis[LEITURAS_CABECA<BITS>];
    uint32_t exatos;
    uint4 par;
    float escala;

    /**
     * Pede o bloco.
     *
     * @param plano níveis e colunas exatas
     * @param estatistica estatística das linhas
     * @param v_linhas linhas da matriz
     * @param b bloco
     * @param pares bit `u` ligado = as linhas `2 u` e `2 u + 1` são usadas; o resto vira zero
     * @return void
     */
    __device__ __forceinline__ void pedir(const uint8_t* __restrict__ plano, const ParDoisBitsM16* __restrict__ estatistica, int v_linhas, int b,
                                          uint32_t pares) {
        const int via = int(threadIdx.x) & 31;
        const uint8_t* p = plano + size_t(b) * BYTES_BLOCO_CABECA<BITS> + size_t(via) * 16u;
#pragma unroll
        for (int i = 0; i < LEITURAS_CABECA<BITS>; ++i) {
            const bool de_todas = BITS == 1 || i >= CABECA_LINHAS_BLOCO;     // só com 2 bits a leitura `i` é de uma linha só
            niveis[i] = make_uint4(0u, 0u, 0u, 0u);
            if (de_todas || ((pares >> (i >> 1)) & 1u)) niveis[i] = f3moe::carregar_peso<true>(p + size_t(i) * 512u);
        }
        exatos = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p - size_t(via) * 12u + size_t(LEITURAS_CABECA<BITS>) * 512u));
        const size_t linha = size_t(b) * CABECA_LINHAS_BLOCO + size_t(via >> 2);
        par = f3moe::carregar_peso<true>(reinterpret_cast<const uint8_t*>(estatistica + linha));
        escala = reinterpret_cast<const float*>(estatistica + v_linhas)[linha];
    }
};

/**
 * Prepara a ativação da triagem: INT8 por token, escala, soma e norma, tudo sem as colunas exatas, e as colunas exatas à parte.
 *
 * @tparam M tokens
 * @tparam Posicao chamável: token e coluna par -> meia palavra de `s_x` com as colunas `c` e `c + 1`
 * @param x ativação BF16 [M][OCULTO]
 * @param colunas colunas exatas
 * @param x_f16 destino opcional [M][OCULTO/2] de `x` em pares F16, no leiaute SUB = 32 lido pelo refino em VALU
 * @param s_x LDS [M * OCULTO/2]: INT8, dois por meia palavra
 * @param s_exato LDS [M][CABECA_EXATAS]: colunas exatas, em BF16
 * @param s_a LDS de rascunho [M][8]
 * @param s_b LDS de rascunho [M][8]
 * @param s_escala LDS [M]: passo do INT8
 * @param s_norma LDS [M]: norma da ativação, não finita se `x` não é finito
 * @param s_total LDS [M]: soma do INT8
 * @param posicao leiaute de `s_x`
 * @return void
 * @llmdoc Roda em todo grupo de 256 threads e termina numa barreira, com o rascunho livre.
 */
template <int M, class Posicao>
__device__ __forceinline__ void preparar_ativacao_cabeca_m16(const uint16_t* __restrict__ x, const ColunasCabecaM16* __restrict__ colunas,
                                                             uint32_t* __restrict__ x_f16, uint16_t* s_x, uint16_t* s_exato,
                                                             uint32_t* s_a, uint32_t* s_b, float* s_escala, float* s_norma,
                                                             int32_t* s_total, Posicao posicao) {
    constexpr int K = dimensoes_modelo::OCULTO;
    const int tid = int(threadIdx.x), via = tid & 31, onda_local = tid >> 5;
    auto fora = [&](int c) __attribute__((always_inline)) { return ((colunas->mapa[c >> 5] >> (c & 31)) & 1u) == 0u; };
#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + size_t(m) * K);
        float maior = 0.0f, quadrado = 0.0f;
        for (int i = tid; i < K / 2; i += 256) {
            const uint32_t w = xm[i];
            const float a = __uint_as_float(w << 16), b = __uint_as_float(w & 0xFFFF0000u);
            if (x_f16 != nullptr && int(blockIdx.x) == m) {
                const f3s::meio2 h = {(_Float16)a, (_Float16)b};
                const int k = 2 * i, c = k / 32, j = (k % 32) / 8;
                x_f16[size_t(m) * size_t(K / 2) + size_t((j * (K / 32) + c) * 4 + (k % 8) / 2)] = __builtin_bit_cast(uint32_t, h);
            }
            const float af = fora(2 * i) ? a : 0.0f, bf = fora(2 * i + 1) ? b : 0.0f;
            maior = fmaxf(maior, fmaxf(fabsf(af), fabsf(bf)));
            quadrado += af * af + bf * bf;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) maior = fmaxf(maior, f3s::trocar_xor_d(maior, d));
        quadrado = somar_onda_cabeca(quadrado);
        if (via == 0) {
            s_a[m * 8 + onda_local] = __float_as_uint(maior);
            s_b[m * 8 + onda_local] = __float_as_uint(quadrado);
        }
        if (tid < CABECA_EXATAS) s_exato[m * CABECA_EXATAS + tid] = x[size_t(m) * K + colunas->lista[tid]];
    }
    __syncthreads();
    if (tid < M) {
        float maior = 0.0f, quadrado = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            maior = fmaxf(maior, __uint_as_float(s_a[tid * 8 + w]));
            quadrado += __uint_as_float(s_b[tid * 8 + w]);
        }
        s_norma[tid] = sqrtf(quadrado);                      // NaN ou infinito se x não é finito
        s_escala[tid] = maior > 0.0f ? maior / 127.0f : 1.0f;
    }
    __syncthreads();
#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        const uint32_t* xm = reinterpret_cast<const uint32_t*>(x + size_t(m) * K);
        const float inv = 1.0f / s_escala[m];
        int32_t soma = 0;
        for (int i = tid; i < K / 2; i += 256) {
            const uint32_t w = xm[i];
            const int a = fora(2 * i) ? int(rintf(__uint_as_float(w << 16) * inv)) : 0;
            const int b = fora(2 * i + 1) ? int(rintf(__uint_as_float(w & 0xFFFF0000u) * inv)) : 0;
            soma += a + b;
            s_x[posicao(m, 2 * i)] = uint16_t((a & 0xFF) | ((b & 0xFF) << 8));
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) soma += trocar_int_cabeca(soma, d);
        if (via == 0) s_a[m * 8 + onda_local] = uint32_t(soma);
    }
    __syncthreads();
    if (tid < M) {
        int32_t soma = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) soma += int32_t(s_a[tid * 8 + w]);
        s_total[tid] = soma;
    }
    __syncthreads();
}

/**
 * Junta a melhor linha das ondas do grupo e a publica para todos os grupos.
 *
 * @tparam M tokens
 * @param s_a LDS [M][8]: chave da melhor linha de cada onda
 * @param s_b LDS [M][8]: a linha
 * @param melhor saída [M]: `chave << 32 | ~linha` da maior estimativa
 * @return void
 * @llmdoc Chamar depois de uma barreira, em toda thread do grupo.
 */
template <int M>
__device__ __forceinline__ void publicar_melhor_cabeca_m16(const uint32_t* s_a, const uint32_t* s_b, long long* __restrict__ melhor) {
    const int tid = int(threadIdx.x);
    if (tid >= M) return;
    int32_t c = INT32_MIN;
    uint32_t l = UINT32_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (u6_melhor(int32_t(s_a[tid * 8 + w]), s_b[tid * 8 + w], c, l)) {
            c = int32_t(s_a[tid * 8 + w]);
            l = s_b[tid * 8 + w];
        }
    }
    if (c != INT32_MIN) atomicMax(&melhor[tid], (long long)((uint64_t(uint32_t(c)) << 32) | uint64_t(~l)));
}

/**
 * Conta da triagem em VALU para um bloco de 8 linhas: a via `4 r + k` acaba com a linha `r` e o token `k`.
 *
 * @tparam M tokens (1..4), do mesmo pedido
 */
template <int M>
struct ContaDaTriagemM16 {
    static constexpr int NV = CABECA_QUARTETOS / 4;          ///< uint4 de ativação por via e token
    uint4 xr[M][NV];                                         ///< ativação INT8 das colunas da via
    f3s::meio2 xe[M][2];                                     ///< colunas exatas da via, em F16
    float escala_x, norma_x;
    int32_t total;
    megakernel::amostragem::SorteioDaLinha sorteio;

    /**
     * Guarda a ativação em registradores.
     *
     * @param s_x LDS [M][OCULTO/2] no leiaute de `posicao`
     * @param s_exato LDS [M][CABECA_EXATAS]
     * @param s_escala LDS [M]
     * @param s_norma LDS [M]
     * @param s_total LDS [M]
     * @param linhas donos dos tokens
     * @return void
     */
    __device__ __forceinline__ void carregar(const uint16_t* s_x, const uint16_t* s_exato, const float* s_escala, const float* s_norma,
                                             const int32_t* s_total, const megakernel::amostragem::LinhasSorteio& linhas) {
        const int via = int(threadIdx.x) & 31, m_via = via & 3, dono = min(m_via, M - 1);
        escala_x = s_escala[dono];
        norma_x = s_norma[dono];
        total = s_total[dono];
        sorteio = megakernel::amostragem::sorteio_da_onda(linhas, 0u);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* p = reinterpret_cast<const uint4*>(s_x + m * (dimensoes_modelo::OCULTO / 2)) + via;
#pragma unroll
            for (int j = 0; j < NV; ++j) xr[m][j] = p[j * 32];
            auto em_f16 = [&](int i) __attribute__((always_inline)) {
                return (_Float16)__uint_as_float(uint32_t(s_exato[m * CABECA_EXATAS + m_via * 4 + i]) << 16);
            };
            xe[m][0] = {em_f16(0), em_f16(1)};
            xe[m][1] = {em_f16(2), em_f16(3)};
        }
    }
    /** @param m token @param c coluna par @return int meia palavra de `s_x` com as colunas `c` e `c + 1` */
    __device__ __forceinline__ static int posicao(int m, int c) {
        const int v = c / CABECA_COLUNAS_VIA, q = (c % CABECA_COLUNAS_VIA) / 4;
        return m * (dimensoes_modelo::OCULTO / 2) + ((q >> 2) * 32 + v) * 8 + (q & 3) * 2 + ((c & 3) >> 1);
    }

    /**
     * Estimativa e cota da linha e do token da via.
     *
     * @tparam BITS bits por peso do bloco
     * @param f bloco
     * @param linha linha da via
     * @param z janela em desvios-padrão
     * @param chave recebe a chave da pontuação estimada
     * @return float cota superior da pontuação
     */
    template <int BITS>
    __device__ __forceinline__ float avaliar(const BlocoDaCabecaM16<BITS>& f, uint32_t linha, float z, int32_t& chave) const {
        const int via = int(threadIdx.x) & 31, m_via = via & 3;
        const ParDoisBitsM16 p = __builtin_bit_cast(ParDoisBitsM16, f.par);
        f3s::meio2 we[2];
        f3s::int8x4_para_meio2(f.exatos, we[0], we[1]);
        int32_t cx[32];                                      // soma dos códigos vezes x, por linha e token
#pragma unroll
        for (int i = 0; i < 32; ++i) cx[i] = 0;
#pragma unroll
        for (int r = 0; r < CABECA_LINHAS_BLOCO; ++r) {
#pragma unroll
            for (int q = 0; q < CABECA_QUARTETOS; ++q) {
                const LugarDoQuarteto lugar = lugar_do_quarteto<BITS>(r, q);
                const uint4& s4 = f.niveis[lugar.palavra >> 2];
                const uint32_t s[4] = {s4.x, s4.y, s4.z, s4.w};
                const uint32_t codigos = (s[lugar.palavra & 3] >> lugar.desloca) & MASCARA_CABECA<BITS>;
#pragma unroll
                for (int k = 0; k < M; ++k) {
                    const uint4& x4 = xr[k][q >> 2];
                    const uint32_t xs[4] = {x4.x, x4.y, x4.z, x4.w};
                    cx[r * 4 + k] = __builtin_amdgcn_sudot4(false, codigos, true, xs[q & 3], cx[r * 4 + k], false);
                }
                if ((q & 7) == 7) __builtin_amdgcn_sched_barrier(0);   // sem ela, os códigos de todas as linhas nascem juntos
            }
        }
        // Borboleta: no fim, a via `r * 4 + k` tem a soma da linha `r` com o token `k`.
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const bool alto = (via & d) != 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < d) {
                    const int32_t baixa = cx[i], alta = cx[i + d];   // lidas antes: a escolha entre posições viraria índice dinâmico
                    cx[i] = (alto ? alta : baixa) + trocar_int_cabeca(alto ? baixa : alta, d);
                }
            }
        }
        float ex[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < M; ++k) ex[k] = f3s::dot2(we[1], xe[k][1], f3s::dot2(we[0], xe[k][0], 0.0f));
        __builtin_amdgcn_sched_barrier(0);
        const bool a2 = (via & 2) != 0, a1 = (via & 1) != 0;
        const float e0 = (a2 ? ex[2] : ex[0]) + f3s::trocar_xor<2>(a2 ? ex[0] : ex[2]);
        const float e1 = (a2 ? ex[3] : ex[1]) + f3s::trocar_xor<2>(a2 ? ex[1] : ex[3]);
        const float exato = (a1 ? e1 : e0) + f3s::trocar_xor<1>(a1 ? e0 : e1);

        const float logit = estimativa_cabeca<BITS>(p, f.escala, cx[0], total, escala_x, norma_x, exato);
        // A semente opaca segura no bloco as chaves do gerador, que não caberiam em registradores se saíssem do laço.
        megakernel::amostragem::SorteioDaLinha da_via = sorteio;
        asm volatile("" : "+s"(da_via.semente));
        da_via.posicao += uint64_t(m_via);
        const float ruido = megakernel::amostragem::ruido_sorteio(da_via, linha);
        chave = u6_chave(megakernel::amostragem::pontos_sorteio(da_via, logit, ruido));
        return megakernel::amostragem::pontos_sorteio(da_via, fmaf(z * p.s_rho, norma_x, logit), ruido);
    }
};

/** Melhor linha da via, que as ondas e os grupos juntam no fim. */
struct MelhorDaViaM16 {
    int32_t chave = INT32_MIN;
    uint32_t linha = UINT32_MAX;

    /** @param c chave @param l linha @return void */
    __device__ __forceinline__ void ver(int32_t c, uint32_t l) {
        if (u6_melhor(c, l, chave, linha)) {
            chave = c;
            linha = l;
        }
    }
    /**
     * Junta as linhas da onda e publica a melhor do grupo.
     *
     * @tparam M tokens
     * @param s_a LDS de rascunho [M][8]
     * @param s_b LDS de rascunho [M][8]
     * @param melhor saída [M]
     * @return void
     * @llmdoc Tem uma barreira do grupo.
     */
    template <int M>
    __device__ __forceinline__ void publicar(uint32_t* s_a, uint32_t* s_b, long long* __restrict__ melhor) {
        const int via = int(threadIdx.x) & 31, onda_local = int(threadIdx.x) >> 5;
#pragma unroll
        for (int d = 4; d < 32; d <<= 1) ver(trocar_int_cabeca(chave, d), uint32_t(trocar_int_cabeca(int32_t(linha), d)));
        if (via < M) {
            s_a[via * 8 + onda_local] = uint32_t(chave);
            s_b[via * 8 + onda_local] = linha;
        }
        __syncthreads();
        publicar_melhor_cabeca_m16<M>(s_a, s_b, melhor);
    }
};

/**
 * Estima todos os logits de até 4 tokens e grava as cotas e a linha de maior estimativa.
 *
 * @tparam M tokens (1..4)
 * @tparam BITS bits por peso: 2, ou 1 (só o sinal) quando cabeca_triagem_vivas_m16 vem em seguida
 * @param plano níveis e colunas exatas, bytes_plano_cabeca<BITS>(v_linhas)
 * @param par estatística, bytes_par_dois_bits(v_linhas)
 * @param colunas colunas exatas
 * @param x ativação BF16 [M][OCULTO]
 * @param v_linhas linhas da matriz, múltiplo de 8
 * @param z janela em desvios-padrão
 * @param linhas donos dos tokens, todos do mesmo pedido; com temperatura, cota e estimativa são da pontuação do sorteio, com o ruído exato de cada linha
 * @param cotas saída [v_linhas / 2][M]: maior cota superior de cada par de linhas
 * @param melhor saída [M]: `chave << 32 | ~linha` da maior estimativa (começa em `INT32_MIN` nas duas metades; quem lê reinicia)
 * @param x_f16 destino opcional [M][OCULTO/2] de `x` em pares F16, no leiaute SUB = 32 lido pelo refino em VALU
 * @return void
 * @llmdoc Grade (GRUPOS_TRIAGEM_VALU<M, BITS>) × 256. Cada onda atende um bloco de 8 linhas por vez, com o seguinte já pedido. Ativação não
 *   finita dá cota e estimativa NaN, que têm a maior chave e nunca são podadas.
 */
template <int M, int BITS>
__global__ void __launch_bounds__(256) cabeca_triagem_valu_m16(const uint8_t* __restrict__ plano, const ParDoisBitsM16* __restrict__ par,
                                                              const ColunasCabecaM16* __restrict__ colunas,
                                                              const uint16_t* __restrict__ x, int v_linhas, float z,
                                                              megakernel::amostragem::LinhasSorteio linhas,
                                                              float* __restrict__ cotas, long long* __restrict__ melhor,
                                                              uint32_t* __restrict__ x_f16) {
    static_assert(M >= 1 && M <= 4 && (BITS == 1 || BITS == 2), "cabeca_triagem_valu_m16: M in 1..4, BITS in 1..2");
    static_assert(CABECA_LINHAS_BLOCO * 4 == 32 && CABECA_EXATAS == 16, "four lanes own each row of a block");
    alignas(16) __shared__ uint16_t s_x[M][dimensoes_modelo::OCULTO / 2];
    alignas(16) __shared__ uint16_t s_exato[M][CABECA_EXATAS];
    __shared__ uint32_t s_a[M][8], s_b[M][8];
    __shared__ float s_escala[M], s_norma[M];
    __shared__ int32_t s_total[M];

    const int via = int(threadIdx.x) & 31;
    const int onda = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), ondas = int(gridDim.x) * 8;
    const int blocos = v_linhas / CABECA_LINHAS_BLOCO;
    const int r_via = via >> 2, m_via = via & 3;

    const CodigoAquecido<(M < 3) ? M + 3 : 6> codigo;
    // Além do fim relê o último bloco, que não é usado.
    auto pedir = [&](int b, BlocoDaCabecaM16<BITS>& f) __attribute__((always_inline)) { f.pedir(plano, par, v_linhas, min(b, blocos - 1), 0xFu); };
    BlocoDaCabecaM16<BITS> fa, fb;
    pedir(onda, fa);
    pedir(onda + ondas, fb);
    preparar_ativacao_cabeca_m16<M>(x, colunas, x_f16, &s_x[0][0], &s_exato[0][0], &s_a[0][0], &s_b[0][0], s_escala, s_norma, s_total,
                                    [](int m, int c) __attribute__((always_inline)) { return ContaDaTriagemM16<M>::posicao(m, c); });
    codigo.soltar();
    ContaDaTriagemM16<M> conta;
    conta.carregar(&s_x[0][0], &s_exato[0][0], s_escala, s_norma, s_total, linhas);
    MelhorDaViaM16 minha;

    auto processar = [&](int b, const BlocoDaCabecaM16<BITS>& f) __attribute__((always_inline)) {
        const uint32_t linha = uint32_t(b * CABECA_LINHAS_BLOCO + r_via);
        int32_t chave;
        float cota = conta.avaliar(f, linha, z, chave);
        cota = fmaxf(cota, f3s::trocar_xor<4>(cota));
        if (m_via < M) {
            if ((r_via & 1) == 0) cotas[size_t(linha >> 1) * M + size_t(m_via)] = cota;
            minha.ver(chave, linha);
        }
    };
#pragma unroll 1
    for (int b = onda; b < blocos; b += 2 * ondas) {
        processar(b, fa);
        pedir(b + 2 * ondas, fa);
        if (b + ondas >= blocos) break;
        processar(b + ondas, fb);
        pedir(b + 3 * ondas, fb);
    }
    minha.publicar<M>(&s_a[0][0], &s_b[0][0], melhor);
}

/**
 * Segundo estágio, depois de cabeca_triagem_valu_m16<M, 1>: refaz com 2 bits só os pares de linhas cuja cota alcança o corte.
 *
 * @tparam M tokens (1..4)
 * @tparam Fonte LinhasInt8M16 ou LinhasMXFP4M16
 * @param fonte pesos residentes, que dão o corte
 * @param plano níveis e colunas exatas, bytes_plano_cabeca<2>(v_linhas)
 * @param par estatística, bytes_par_dois_bits(v_linhas)
 * @param colunas colunas exatas
 * @param x ativação BF16 [M][OCULTO]
 * @param v_linhas linhas da matriz, múltiplo de 8
 * @param z janela em desvios-padrão
 * @param linhas donos dos tokens, os mesmos do primeiro estágio
 * @param cotas entrada e saída [v_linhas / 2][M]
 * @param melhor_sinal melhor linha do primeiro estágio [M] (reiniciada pelo último bloco)
 * @param melhor saída [M]: `chave << 32 | ~linha` da maior estimativa (começa em `INT32_MIN` nas duas metades; o refino reinicia)
 * @param ticket contador do último bloco (auto-reiniciado em 0)
 * @return void
 * @llmdoc Grade (CABECA_GRUPOS) × 256. O corte é a pontuação da melhor linha do sinal com os pesos inteiros. Ele só decide quem
 *   segue: a ordem das somas não precisa ser a do refino. O par que fica de fora guarda a cota do sinal, que já está abaixo do corte. O par
 *   da linha do corte segue sempre: sem ele, uma linha muito acima da própria cota deixaria `melhor` vazio, e o refino leria fora da matriz.
 */
template <int M, class Fonte>
__global__ void __launch_bounds__(256) cabeca_triagem_vivas_m16(Fonte fonte, const uint8_t* __restrict__ plano,
                                                               const ParDoisBitsM16* __restrict__ par,
                                                               const ColunasCabecaM16* __restrict__ colunas,
                                                               const uint16_t* __restrict__ x, int v_linhas, float z,
                                                               megakernel::amostragem::LinhasSorteio linhas, float* __restrict__ cotas,
                                                               long long* __restrict__ melhor_sinal, long long* __restrict__ melhor,
                                                               unsigned int* __restrict__ ticket) {
    static_assert(M >= 1 && M <= 4, "cabeca_triagem_vivas_m16: M in 1..4");
    constexpr int K = dimensoes_modelo::OCULTO, PARES = CABECA_LINHAS_BLOCO / CABECA_LINHAS_COTA;
    alignas(16) __shared__ uint16_t s_x[M][K / 2];
    alignas(16) __shared__ uint16_t s_exato[M][CABECA_EXATAS];
    __shared__ uint32_t s_a[M][8], s_b[M][8];
    __shared__ float s_escala[M], s_norma[M], s_corte[M][8];
    __shared__ int32_t s_total[M];

    const int tid = int(threadIdx.x), via = tid & 31, onda_local = tid >> 5;
    const int onda = int(blockIdx.x) * 8 + onda_local, ondas = int(gridDim.x) * 8;
    const int blocos = v_linhas / CABECA_LINHAS_BLOCO;
    const int r_via = via >> 2, m_via = via & 3;

    const CodigoAquecido<(M < 3) ? M + 3 : 6> codigo;
    uint32_t linha_corte[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        linha_corte[m] = __builtin_amdgcn_readfirstlane(linha_da_triagem(melhor_sinal, m));
        float soma = 0.0f;
        for (int c = tid; c < K; c += 256) soma += fonte.valor(int(linha_corte[m]), c) * __uint_as_float(uint32_t(x[size_t(m) * K + c]) << 16);
        soma = somar_onda_cabeca(soma);
        if (via == 0) s_corte[m][onda_local] = soma;
    }
    preparar_ativacao_cabeca_m16<M>(x, colunas, nullptr, &s_x[0][0], &s_exato[0][0], &s_a[0][0], &s_b[0][0], s_escala, s_norma, s_total,
                                    [](int m, int c) __attribute__((always_inline)) { return ContaDaTriagemM16<M>::posicao(m, c); });
    codigo.soltar();
    ContaDaTriagemM16<M> conta;
    conta.carregar(&s_x[0][0], &s_exato[0][0], s_escala, s_norma, s_total, linhas);
    int32_t corte[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float soma = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) soma += s_corte[m][w];
        megakernel::amostragem::SorteioDaLinha dono = conta.sorteio;
        dono.posicao += uint64_t(m);
        corte[m] = u6_chave(megakernel::amostragem::pontos_sorteio(dono, soma * fonte.unidade(int(linha_corte[m])),
                                                                   megakernel::amostragem::ruido_sorteio(dono, linha_corte[m])));
    }

    MelhorDaViaM16 minha;
#pragma unroll 1
    for (int primeiro = onda; primeiro < blocos; primeiro += 32 * ondas) {   // cada via olha as cotas de um bloco
        const int meu = primeiro + via * ondas;
        uint32_t vivos[PARES];
#pragma unroll
        for (int u = 0; u < PARES; ++u) {
            bool vivo = false;
            if (meu < blocos) {
                const float* c = cotas + size_t(meu * PARES + u) * M;
#pragma unroll
                for (int m = 0; m < M; ++m) vivo |= u6_chave(c[m]) >= corte[m] || uint32_t(meu * PARES + u) == (linha_corte[m] >> 1);
            }
            vivos[u] = uint32_t(__ballot(vivo));
        }
        uint32_t blocos_vivos = vivos[0] | vivos[1] | vivos[2] | vivos[3];
        while (blocos_vivos) {
            const int i = __builtin_ctz(blocos_vivos);
            blocos_vivos &= blocos_vivos - 1u;
            uint32_t pares = 0u;
#pragma unroll
            for (int u = 0; u < PARES; ++u) pares |= ((vivos[u] >> i) & 1u) << u;
            const int b = primeiro + i * ondas;
            BlocoDaCabecaM16<2> f;
            f.pedir(plano, par, v_linhas, b, pares);
            const uint32_t linha = uint32_t(b * CABECA_LINHAS_BLOCO + r_via);
            int32_t chave;
            float cota = conta.avaliar(f, linha, z, chave);
            cota = fmaxf(cota, f3s::trocar_xor<4>(cota));
            if (m_via < M && ((pares >> (r_via >> 1)) & 1u)) {
                if ((r_via & 1) == 0) cotas[size_t(linha >> 1) * M + size_t(m_via)] = cota;
                minha.ver(chave, linha);
            }
        }
    }
    minha.publicar<M>(&s_a[0][0], &s_b[0][0], melhor);
    if (tid == 0 && atomicAdd(ticket, 1u) + 1u == gridDim.x) {   // todos os grupos já leram `melhor_sinal` antes de somar aqui
        *ticket = 0u;
        int32_t* inicio = reinterpret_cast<int32_t*>(melhor_sinal);
        for (int i = 0; i < 2 * M; ++i) inicio[i] = INT32_MIN;
    }
}

}  // namespace megakernel::lote_real_m16
