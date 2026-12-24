// Primitivas de device da QSA (atenção completa) e do HC (Gated Residual de 4 ramos) para o gfx1151 (RDNA 3.5, wave32).
//
// Responsabilidades:
// - QSA: preparação de um item (RMS/Gemma + RoPE parcial de Q, K e IQ, gravação de K/V/raw no cache paginado e compressão
//   do grupo completo), pontuação do indexer, seleção top-512 grupos por radix (desempate pelo menor id) e combinação
//   das parciais com o sigmoid do gate;
// - M linhas como requisições separadas (passo_tabela = páginas por requisição) ou como tokens consecutivos da
//   mesma sequência (passo_tabela = 0: MTP e blocos de prefill, causal dentro do bloco);
// - HC: RMS/Gemma por ramo (com o combine do bloco anterior fundido, opcional) que publica a ativação BF16 do
//   GEMV do down+inject.
//
// Leiautes de peso:
// - entrada da QSA: uma matriz só [q_gate(12288) | k(512) | v(512) | index(640)] x 2560, linhas na ordem do
//   checkpoint (Q e gate intercalados por cabeça: cabeça h = linhas h*512 .. h*512+255 de Q, +256 .. +511 de gate);
// - HC down+inject: [input_mix_weight_down(320) | block_inject_weight(4)] x 10240;
// - HC up: input_mix_weight_up [10240 x 320] com as linhas permutadas de r*2560+d para d*4+r (os 4 ramos de uma
//   dimensão vizinhos, para o epílogo fechar a mistura sem outro lançamento).
// Cache QSA paginado (página de 16 tokens): K e V [página][16][2 cabeças][256] BF16, raw em anel, comprimidas
// [página][4][128] BF16; a tabela de páginas é [M][páginas por requisição] I32.
//
// Reduções em wave32: DPP row_xmask (1, 2, 4, 8) dentro de cada linha de 16 lanes e v_permlanex16 entre as duas linhas.
// @package megakernel.native.gfx1151.f3_qsahc
// @llmdoc A preparação reconstrói Q/K de uma projeção privada do prefill pela transposição local 8x8, antes da mesma
//     norma e RoPE da entrada linear. No prefill, a pontuação e o radix podem trocar chaves em LDS dentro do mesmo CTA.
//     O radix da seleção (fechar_passada_radix_QSA) é comum ao prefill
//     (prefill_recorrencias/selecao_QSA_ladrilhos.h) e ao decode (lote_real_m16).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "../dimensoes_modelo.h"
#include "kv_fp8_e4m3fn.h"
#include "../prefill_denso/gemm_denso.h"
#include "../prefill_grande/multimodal_prefill.h"

namespace megakernel::f3_qsahc {

constexpr int HIDDEN = dimensoes_modelo::OCULTO;
constexpr int HC = dimensoes_modelo::HC_RAMOS;
constexpr int LOWRANK = dimensoes_modelo::HC_POSTO;
constexpr int CAB_Q = dimensoes_modelo::ATENCAO_CABECAS_Q;
constexpr int CAB_KV = dimensoes_modelo::ATENCAO_CABECAS_KV;
constexpr int DIM = dimensoes_modelo::ATENCAO_DIM_CABECA;
constexpr int Q_POR_KV = CAB_Q / CAB_KV;
constexpr int CAB_IDX = dimensoes_modelo::INDEXADOR_CABECAS;
constexpr int DIM_IDX = dimensoes_modelo::INDEXADOR_DIM_CABECA;
constexpr int COMPRESSAO = 4;
constexpr int ORCAMENTO = 2048;
constexpr int GRUPOS_ORCAMENTO = ORCAMENTO / COMPRESSAO;
constexpr int ROTARY = 64;
constexpr int PAGINA = 16;
constexpr float EPS = 1e-6f;

constexpr int LINHAS_QGATE = 2 * CAB_Q * DIM;
constexpr int DESL_K = LINHAS_QGATE;
constexpr int DESL_V = DESL_K + CAB_KV * DIM;
constexpr int DESL_IDX = DESL_V + CAB_KV * DIM;
constexpr int LINHAS_ENTRADA = DESL_IDX + (CAB_IDX + 1) * DIM_IDX;
constexpr int DIM_ATENCAO = CAB_Q * DIM;
constexpr int TOKENS_MAX = ORCAMENTO + COMPRESSAO - 1;
/** @llmdoc Teto de grupos completos das seleções com chaves fora de uma LDS só: 1.048.576 tokens de contexto / 4. */
constexpr int GRUPOS_CONTEXTO_MAX = 262144;
constexpr int LINHAS_HC_BAIXO = LOWRANK + HC;
constexpr int LINHAS_HC_CIMA = HC * HIDDEN;
constexpr int TILE = 16;
/** @llmdoc Capacidade do anel de raw_key_cache (espelho de dimensoes_modelo::QSA_ANEL_RAW_*). */
constexpr int ANEL_RAW_TOKENS = dimensoes_modelo::QSA_ANEL_RAW_TOKENS;
constexpr int ANEL_RAW_MASCARA = dimensoes_modelo::QSA_ANEL_RAW_MASCARA;

static_assert(Q_POR_KV <= TILE, "the Q heads of one KV head fit in the 16 WMMA columns");
static_assert(PAGINA % COMPRESSAO == 0, "compression multiple page");

/** Epílogos do GEMV W8A16. */
enum ModoGemv : int {
    GEMV_F32 = 0,      ///< Y[m][linha] = acc·escala em FP32
    GEMV_HC_BAIXO = 1, ///< linhas < 320: silu(acc·escala/4) em BF16; linhas 320..323: logits do inject em FP32
};

/**
 * Converte um BF16 (bits) em FP32.
 *
 * @param bits BF16 nos 16 bits baixos
 * @return valor FP32 exato
 * @llmdoc BF16 é o FP32 truncado: desloca 16 bits.
 */
__device__ __forceinline__ float bf16_para_f32(uint32_t bits) { return __uint_as_float(bits << 16); }

/**
 * Converte FP32 em BF16 com arredondamento ao par mais próximo.
 *
 * @param v valor FP32
 * @return bits do BF16
 * @llmdoc NaN vira NaN quieto (0x7FC0); igual ao .to(torch.bfloat16) para valores finitos.
 */
__device__ __forceinline__ uint16_t f32_para_bf16(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/**
 * Soma dentro de cada linha de 16 lanes da wave32, por DPP row_xmask.
 *
 * @param v parcela da lane
 * @return a soma das 16 lanes da linha, em todas elas
 * @llmdoc row_xmask:1,2,4,8 (dpp_ctrl 0x161..0x168) é borboleta dentro da linha; existe do gfx10 em diante.
 */
__device__ __forceinline__ float soma_linha16(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
}

/**
 * Valor da lane de mesmo índice na outra linha de 16 lanes (v_permlanex16_b32 com seleção identidade).
 *
 * @param v valor da lane
 * @return o valor da lane (l + 16) % 32
 * @llmdoc Substitui o row_bcast15/31 do CDNA para cruzar as duas metades da wave32.
 */
__device__ __forceinline__ float outra_linha16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u,
                                                       0xfedcba98u, false, false));
}

/**
 * Valor da lane l ^ D: DPP row_xmask para D < 16 (VALU pura), v_permlanex16 para D = 16.
 *
 * @param v valor da lane
 * @return o valor da lane l ^ D
 * @llmdoc Idioma do guia de-para v2 §1.3: substitui o __shfl_xor (ds_bpermute, passa pela LDS).
 */
template <int D>
__device__ __forceinline__ float trocar_xor(float v) {
    static_assert(D == 1 || D == 2 || D == 4 || D == 8 || D == 16, "wave32 xor");
    if constexpr (D < 16)
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x160 + D, 0xf, 0xf, false));
    else
        return outra_linha16(v);
}

/**
 * Soma das 32 lanes da wave.
 *
 * @param v parcela da lane
 * @return a soma da wave, em todas as lanes
 * @llmdoc 4 passos DPP + 1 permlanex16.
 */
__device__ __forceinline__ float soma_wave32(float v) {
    v = soma_linha16(v);
    return v + outra_linha16(v);
}

/**
 * Soma de prefixo inclusiva de inteiros na wave32.
 *
 * @param v parcela da lane
 * @return Σ das lanes 0..lane
 * @llmdoc __shfl_up de largura 32 (ds_bpermute); usada só na seleção, fora do caminho de banda.
 */
__device__ __forceinline__ int prefixo_wave32(int v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up(v, d, 32);
        if (lane >= d) v += t;
    }
    return v;
}

/**
 * Desempacota 8 BF16 (uint4) em 8 FP32.
 *
 * @param p bits de 8 BF16
 * @param x destino
 * @return void
 * @llmdoc Ordem natural: elemento par na metade baixa de cada dword.
 */
__device__ __forceinline__ void bf16x8_para_f32(const uint4 p, float* x) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

/** Vetor nativo de 4 dwords (o __builtin_nontemporal_load não aceita o uint4 do HIP). */
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
/** Operando A/B do WMMA BF16 wave32 (16 BF16 por lane) e acumulador FP32 (8 por lane). */
typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

/** Parâmetros da preparação da QSA. */
struct ParamPreparar {
    const float* entrada;       ///< saída do GEMV de entrada [M][LINHAS_ENTRADA] FP32
    const float* w_qnorm;       ///< [256] FP32 (peso Gemma, aplicado como 1+w)
    const float* w_knorm;       ///< [256]
    const float* w_iqnorm;      ///< [128]
    const float* w_iknorm;      ///< [128]
    const float* frequencias;   ///< [ROTARY/2] FP32, theta^(−2i/rotary) como em operacoes.frequencias_rope
    const int* comprimentos;    ///< [M] posição do token novo (comprimento antes do passo)
    const int* tabela;          ///< tabela de páginas da linha m em tabela + m·passo_tabela
    int passo_tabela;           ///< 0 = as M linhas são tokens consecutivos da mesma sequência (MTP, prefill)
    uint16_t* cache_k;          ///< [páginas][16][2][256] BF16
    uint16_t* cache_v;
    uint16_t* cache_raw;        ///< anel [ANEL_RAW_TOKENS][128] BF16 (indexado por pos & ANEL_RAW_MASCARA)
    uint16_t* cache_comp;       ///< [páginas][4][128] BF16
    uint16_t* q;                ///< [M][24][256] BF16 normado + RoPE
    float* iq;                  ///< [M][4][128] FP32 normado + RoPE
    int deslocamento_rope;      ///< 0 = alvo; 1 = draft do MTP (RoPE um slot à frente do cache, MTP.passo da F5)
    /// I32 [slot][3] posições T, H e W do M-RoPE de cada slot do prompt multimodal
    /// (prefill_grande::EntradaMultimodalPrefill::ropePorSlot), lidas no índice posição + deslocamento_rope; nulo = o
    /// RoPE 1D pela posição escalar (texto puro e todo o decode).
    const int* rope_por_slot = nullptr;
    /// Quantidade de linhas M deste lançamento (0 = decode/persistente M<=64, grava todos no anel; >124 = bloco de
    /// prefill com pos0 múltiplo de 4, grava no anel apenas a cauda final m >= tokens_bloco - 3).
    int tokens_bloco = 0;
    /// Escalas FP32 [páginas][16][CAB_KV] de k_cache e v_cache quando `kv_cache=fp8` está ativo;
    /// nulos no modo padrão BF16 (δ = 0).
    float* escala_k = nullptr;
    float* escala_v = nullptr;
    /// Fator de atenção YaRN (`attention_factor = 0.1 * ln(factor) + 1.0`) aplicado exclusivamente a
    /// `cos`/`sin` das dimensões rotacionadas `[0, ROTARY)` em Q/K/IQ/IK (padrão Qwen/HF com partial_rotary_factor);
    /// `1.0f` mantém o caminho nativo bit a bit (`δ = 0`).
    float mscale_yarn = 1.0f;
};

/**
 * RMS/Gemma + RoPE parcial de um vetor de D elementos distribuído em 32 lanes, com a posição dada por frequência.
 *
 * @tparam E elementos por lane (D/32)
 * @tparam ANGULOS_POR_ONDA verdadeiro para calcular os 32 pares (cos, sin) uma vez por onda (só a preparação agrupada
 *     do prefill passa verdadeiro; exige as 32 lanes ativas)
 * @tparam PosicaoFrequencia chamável int(int frequencia) com a posição que gira a frequência
 * @param v elementos da lane (dims lane*E .. lane*E+E−1), alterados no lugar
 * @param peso peso Gemma [D] (aplicado como 1+w)
 * @param frequencias [ROTARY/2]
 * @param posicao posição de cada frequência
 * @param mscale fator de atenção YaRN (`1.0f` = nativo `δ = 0`) multiplicado sobre `cos`/`sin` das dims rotacionadas
 * @return void
 * @throws Nenhuma.
 * @llmdoc Corpo comum ao
 *     RoPE 1D (a mesma posição em toda frequência) e ao M-RoPE por eixos (normar_rope_eixos). Igual a
 *     operacoes.norm(gemma=True) seguido de operacoes.rope: metades [0,32) e [32,64), a parceira da dim i está 32/E
 *     lanes adiante (trocar_xor, DPP row_xmask). cos/sin em FP32 sobre posição·frequência arredondada em FP32,
 *     escalados por `mscale` apenas nas `ROTARY` (64) dimensões rotacionadas (preservando as dimensões sem RoPE
 *     intactas, como em `Qwen3NextRotaryEmbedding` do HuggingFace; quando `mscale == 1.0f`, `x * 1.0f == x` bit a bit).
 *     Com ANGULOS_POR_ONDA a lane i (0..31) faz cosf e sinf de float(posicao(i))·frequencias[i], a mesma expressão do
 *     caminho por elemento, e cada lane rotativa busca o par do seu índice i = dim & 31 por ds_bpermute (só move
 *     bits). No caminho por elemento cada índice é calculado 2 vezes por chamada, e a onda executa E avaliações de
 *     cosf e sinf em série (uma por elemento, com só as lanes rotativas ativas); aqui executa 1. Mesmo v por
 *     construção: c e sn são os mesmos bits, e a expressão de v não muda.
 */
template <int E, bool ANGULOS_POR_ONDA, class PosicaoFrequencia>
__device__ __forceinline__ void normar_rope_frequencias(float* v, const float* peso, const float* frequencias,
                                                        PosicaoFrequencia posicao, float mscale = 1.0f) {
    const int lane = threadIdx.x & 31;
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) s += v[e] * v[e];
    s = soma_wave32(s);
    const float r = rsqrtf(s / float(32 * E) + EPS);
#pragma unroll
    for (int e = 0; e < E; ++e) v[e] = v[e] * r * (1.0f + peso[lane * E + e]);
    constexpr int PARCEIRA = 32 / E;
    constexpr int LANES_ROT = ROTARY / E;
    if constexpr (ANGULOS_POR_ONDA) {
        static_assert(ROTARY / 2 == 32, "one angle per wave32 lane");
        const float ang_lane = float(posicao(lane)) * frequencias[lane];
        const float c_lane = cosf(ang_lane) * mscale, sn_lane = sinf(ang_lane) * mscale;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const float outro = trocar_xor<PARCEIRA>(v[e]);
            const int dim = lane * E + e;
            const int i = dim & (ROTARY / 2 - 1);
            const float c = __int_as_float(__builtin_amdgcn_ds_bpermute(i << 2, __float_as_int(c_lane)));
            const float sn = __int_as_float(__builtin_amdgcn_ds_bpermute(i << 2, __float_as_int(sn_lane)));
            if (lane < LANES_ROT) {
                v[e] = dim < ROTARY / 2 ? v[e] * c - outro * sn : v[e] * c + outro * sn;
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const float outro = trocar_xor<PARCEIRA>(v[e]);
            if (lane < LANES_ROT) {
                const int dim = lane * E + e;
                const int i = dim & (ROTARY / 2 - 1);
                const float ang = float(posicao(i)) * frequencias[i];
                const float c = cosf(ang) * mscale, sn = sinf(ang) * mscale;
                v[e] = dim < ROTARY / 2 ? v[e] * c - outro * sn : v[e] * c + outro * sn;
            }
        }
    }
}

/**
 * RMS/Gemma + RoPE parcial 1D: a mesma posição em toda frequência.
 * @tparam E elementos por lane
 * @tparam ANGULOS_POR_ONDA ver normar_rope_frequencias
 * @param v elementos da lane, alterados no lugar
 * @param peso peso Gemma [D]
 * @param frequencias [ROTARY/2]
 * @param posicao posição do RoPE
 * @param mscale fator de atenção YaRN (`1.0f` = nativo)
 * @return void
 * @throws Nenhuma.
 * @llmdoc normar_rope_frequencias com a mesma posição em toda frequência.
 */
template <int E, bool ANGULOS_POR_ONDA = false>
__device__ __forceinline__ void normar_rope(float* v, const float* peso, const float* frequencias, int posicao,
                                            float mscale = 1.0f) {
    normar_rope_frequencias<E, ANGULOS_POR_ONDA>(v, peso, frequencias, [posicao](int) { return posicao; }, mscale);
}

/**
 * RMS/Gemma + M-RoPE intercalado: cada frequência gira pela posição do seu eixo (T, H ou W).
 * @tparam E elementos por lane
 * @tparam ANGULOS_POR_ONDA ver normar_rope_frequencias
 * @param v elementos da lane, alterados no lugar
 * @param peso peso Gemma [D]
 * @param frequencias [ROTARY/2]
 * @param eixos posições T, H e W do slot (três I32 consecutivos de rope_por_slot)
 * @param mscale fator de atenção YaRN (`1.0f` = nativo)
 * @return void
 * @throws Nenhuma.
 * @llmdoc O eixo de cada frequência vem de prefill_grande::eixo_mrope. Com T = H = W = p o ângulo de toda frequência
 *     é float(p)·frequencias[i], a mesma expressão do RoPE 1D: bits iguais aos de normar_rope(..., p).
 */
template <int E, bool ANGULOS_POR_ONDA = false>
__device__ __forceinline__ void normar_rope_eixos(float* v, const float* peso, const float* frequencias,
                                                  const int* eixos, float mscale = 1.0f) {
    normar_rope_frequencias<E, ANGULOS_POR_ONDA>(v, peso, frequencias,
        [eixos](int i) { return eixos[prefill_grande::eixo_mrope(i)]; }, mscale);
}

/**
 * RoPE da preparação QSA na posição de RoPE de um slot: M-RoPE por eixos com rope_por_slot, 1D sem ele.
 * @tparam E elementos por lane
 * @tparam ANGULOS_POR_ONDA ver normar_rope_frequencias
 * @param v elementos da lane, alterados no lugar
 * @param peso peso Gemma [D]
 * @param p parâmetros da preparação (frequências, rope_por_slot e mscale_yarn)
 * @param posicaoRope posição + deslocamento_rope (o índice do slot cujo eixo gira)
 * @return void
 * @throws Nenhuma.
 * @llmdoc A escolha é uniforme na chamada (o ponteiro é do lançamento).
 */
template <int E, bool ANGULOS_POR_ONDA>
__device__ __forceinline__ void normar_rope_slot(float* v, const float* peso, const ParamPreparar& p, int posicaoRope) {
    if (p.rope_por_slot)
        normar_rope_eixos<E, ANGULOS_POR_ONDA>(v, peso, p.frequencias, p.rope_por_slot + 3 * posicaoRope, p.mscale_yarn);
    else
        normar_rope<E, ANGULOS_POR_ONDA>(v, peso, p.frequencias, posicaoRope, p.mscale_yarn);
}

/**
 * Endereço físico (em elementos de token) de uma posição lógica no cache paginado.
 *
 * @param tabela tabela de páginas da requisição
 * @param posicao posição lógica do token
 * @return página·16 + offset
 * @llmdoc Nunca presume páginas contíguas (a referência usa uma permutação invertida).
 */
__device__ __forceinline__ int slot_fisico(const int* tabela, int posicao) {
    return tabela[posicao / PAGINA] * PAGINA + (posicao % PAGINA);
}

/**
 * Preparação da QSA de um item numa wave: 33 itens por linha M (24 Q, 2 K, 2 V, 4 IQ, 1 raw + compressão). A
 * representação de Q/K é escolhida na compilação.
 *
 * @tparam PROJECAO_QSA_BLOCADA verdadeiro somente para a preparação privada do prefill.
 * @tparam ANGULOS_POR_ONDA repassado a normar_rope; exige a onda inteira ativa no mesmo (item, m).
 * @param p parâmetros (ver ParamPreparar)
 * @param item item de preparação, entre 0 e 32.
 * @param m linha de ativação (token lógico local do bloco completo).
 * @return void
 * @throws Não lança; o executor admite bancos e representação antes do lançamento.
 * @llmdoc Uma wave por (item, m). A especialização blocada somente recompõe os
 *     mesmos oito operandos Q/K antes da chamada original normar_rope<8>; V, IQ,
 *     raw e leituras raw de tokens anteriores permanecem literais e lineares.
 *     K e IQ seguem RMS/Gemma + RoPE na posição do token; V e raw vão crus ao
 *     cache em BF16. Quando posição+1 é múltiplo de 4, a wave 32 faz a média do raw do grupo (3 do cache + o atual
 *     arredondado a BF16, como gravado), em FP32, RMS/Gemma com ik_norm e RoPE na posição do primeiro token do grupo, e grava a comprimida.
 *     Com passo_tabela = 0 as M linhas são tokens consecutivos da mesma sequência (MTP ou bloco de prefill): o
 *     raw dos tokens anteriores do mesmo bloco sai da entrada (não do cache, que outra wave ainda grava). A
 *     causalidade dentro do bloco vem do comprimento de cada linha: a seleção e a atenção da linha m só enxergam
 *     posições ≤ comprimentos[m]. O RoPE de Q, K, IQ e da comprimida usa a posição + deslocamento_rope (o draft do
 *     MTP gira um slot à frente: `posicoes = comprimentos + 1` em MTP.passo); o slot do cache, o tamanho e a
 *     compressão seguem o comprimento. Com rope_por_slot (prompt multimodal), as três posições T, H e W vêm
 *     do slot posição + deslocamento_rope (e as da comprimida, do slot do primeiro token do grupo, + deslocamento),
 *     pelo M-RoPE intercalado (normar_rope_slot); sem ele, o RoPE 1D de sempre.
 */
template <bool PROJECAO_QSA_BLOCADA, bool ANGULOS_POR_ONDA = false>
__device__ __forceinline__ void preparar_item_QSA_representacao(const ParamPreparar& p, int item, int m) {
    if (item < 0 || item >= CAB_Q + 2 * CAB_KV + CAB_IDX + 1) return;
    const int lane = threadIdx.x & 31;
    const int pos = p.comprimentos[m];
    const int pos_rope = pos + p.deslocamento_rope;
    const int* tabela = p.tabela + m * p.passo_tabela;
    const float* ent = p.entrada + size_t(m) * LINHAS_ENTRADA;
    if (item < CAB_Q + 2 * CAB_KV) {
        float v[8];
        const float* origem = item < CAB_Q ? ent + item * 2 * DIM
                            : item < CAB_Q + CAB_KV ? ent + DESL_K + (item - CAB_Q) * DIM
                                                    : ent + DESL_V + (item - CAB_Q - CAB_KV) * DIM;
        if constexpr (PROJECAO_QSA_BLOCADA) {
            if (item < CAB_Q + CAB_KV) {
                const uint32_t canal = item < CAB_Q ? uint32_t(item * 2 * DIM) :
                    uint32_t(DESL_K + (item - CAB_Q) * DIM);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    v[e] = p.entrada[prefill_denso::posicao_projecao_QSA_blocada(
                        uint32_t(m), canal + uint32_t(lane * 8 + e))];
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = origem[lane * 8 + e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = origem[lane * 8 + e];
        }
        if (item < CAB_Q + CAB_KV)
            normar_rope_slot<8, ANGULOS_POR_ONDA>(v, item < CAB_Q ? p.w_qnorm : p.w_knorm, p, pos_rope);
        if (item < CAB_Q) {
            uint16_t* const destino = p.q + (size_t(m) * CAB_Q + item) * DIM;
            uint4 pk;
            pk.x = f32_para_bf16(v[0]) | (uint32_t(f32_para_bf16(v[1])) << 16);
            pk.y = f32_para_bf16(v[2]) | (uint32_t(f32_para_bf16(v[3])) << 16);
            pk.z = f32_para_bf16(v[4]) | (uint32_t(f32_para_bf16(v[5])) << 16);
            pk.w = f32_para_bf16(v[6]) | (uint32_t(f32_para_bf16(v[7])) << 16);
            reinterpret_cast<uint4*>(destino)[lane] = pk;
        } else {
            const bool e_k = item < CAB_Q + CAB_KV;
            const int cab = e_k ? (item - CAB_Q) : (item - CAB_Q - CAB_KV);
            const size_t idx_tok_cab = size_t(slot_fisico(tabela, pos)) * CAB_KV + size_t(cab);
            float* const dst_esc = e_k ? p.escala_k : p.escala_v;
            if (dst_esc != nullptr) {
                float amax = 0.0f;
                bool tem_nao_finito = false;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    tem_nao_finito |= !isfinite(v[e]);
                    amax = fmaxf(amax, fabsf(v[e]));
                }
                const bool onda_nao_finita = __any(tem_nao_finito);
                amax = max_wave32_fp8(amax);
                const float esc = onda_nao_finita ? NAN : ((amax > 1e-30f) ? (amax / FP8_E4M3FN_MAX_FINITO) : 1.0f);
                const float inv = (!onda_nao_finita && amax > 1e-30f) ? (FP8_E4M3FN_MAX_FINITO / amax) : 0.0f;
                const uint32_t b0 = f32_para_fp8_e4m3fn(v[0] * inv);
                const uint32_t b1 = f32_para_fp8_e4m3fn(v[1] * inv);
                const uint32_t b2 = f32_para_fp8_e4m3fn(v[2] * inv);
                const uint32_t b3 = f32_para_fp8_e4m3fn(v[3] * inv);
                const uint32_t b4 = f32_para_fp8_e4m3fn(v[4] * inv);
                const uint32_t b5 = f32_para_fp8_e4m3fn(v[5] * inv);
                const uint32_t b6 = f32_para_fp8_e4m3fn(v[6] * inv);
                const uint32_t b7 = f32_para_fp8_e4m3fn(v[7] * inv);
                uint8_t* const dst_u8 = reinterpret_cast<uint8_t*>(e_k ? p.cache_k : p.cache_v) + idx_tok_cab * DIM;
                reinterpret_cast<uint2*>(dst_u8)[lane] = make_uint2(
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                    b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
                if (lane == 0) dst_esc[idx_tok_cab] = esc;
            } else
            {
                uint16_t* const destino = (e_k ? p.cache_k : p.cache_v) + idx_tok_cab * DIM;
                uint4 pk;
                pk.x = f32_para_bf16(v[0]) | (uint32_t(f32_para_bf16(v[1])) << 16);
                pk.y = f32_para_bf16(v[2]) | (uint32_t(f32_para_bf16(v[3])) << 16);
                pk.z = f32_para_bf16(v[4]) | (uint32_t(f32_para_bf16(v[5])) << 16);
                pk.w = f32_para_bf16(v[6]) | (uint32_t(f32_para_bf16(v[7])) << 16);
                reinterpret_cast<uint4*>(destino)[lane] = pk;
            }
        }
    } else if (item < CAB_Q + 2 * CAB_KV + CAB_IDX) {
        const int h = item - CAB_Q - 2 * CAB_KV;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = ent[DESL_IDX + h * DIM_IDX + lane * 4 + e];
        normar_rope_slot<4, ANGULOS_POR_ONDA>(v, p.w_iqnorm, p, pos_rope);
#pragma unroll
        for (int e = 0; e < 4; ++e) p.iq[(size_t(m) * CAB_IDX + h) * DIM_IDX + lane * 4 + e] = v[e];
    } else {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = ent[DESL_IDX + CAB_IDX * DIM_IDX + lane * 4 + e];
        // Anel circular de ANEL_RAW_TOKENS (128): em blocos grandes (prefill >124 linhas com pos0 múltiplo de 4)
        // só a cauda final (até 3 tokens) sobrevive ao bloco e é gravada; em decode/persistente (<=124) todos gravam
        // com folga livre de corrida e segura para rollback especulativo (M<=8).
        const bool gravar_raw = (p.tokens_bloco <= ANEL_RAW_TOKENS - COMPRESSAO) ||
                                (m >= p.tokens_bloco - (COMPRESSAO - 1));
        if (gravar_raw) {
            uint16_t* raw = p.cache_raw + size_t(pos & ANEL_RAW_MASCARA) * DIM_IDX + lane * 4;
#pragma unroll
            for (int e = 0; e < 4; ++e) raw[e] = f32_para_bf16(v[e]);
        }
        const int tamanho = pos + 1;
        if (tamanho % COMPRESSAO == 0) {
            // o grupo inteiro sai do cache BF16 (o atual já arredondado como foi gravado), soma na ordem das posições
            float soma[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = COMPRESSAO - 1; j >= 1; --j) {
                if (p.passo_tabela == 0 && j <= m) {
                    // token do mesmo bloco: o raw dele está sendo gravado por outra wave deste lançamento; lê da
                    // saída do GEMV (linha m−j = posição pos−j) com o mesmo arredondamento do cache
                    const float* ant = p.entrada + size_t(m - j) * LINHAS_ENTRADA + DESL_IDX + CAB_IDX * DIM_IDX + lane * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) soma[e] += bf16_para_f32(f32_para_bf16(ant[e]));
                } else {
                    const uint16_t* ant = p.cache_raw + size_t((pos - j) & ANEL_RAW_MASCARA) * DIM_IDX + lane * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) soma[e] += bf16_para_f32(ant[e]);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) soma[e] = (soma[e] + bf16_para_f32(f32_para_bf16(v[e]))) * (1.0f / COMPRESSAO);
            normar_rope_slot<4, ANGULOS_POR_ONDA>(soma, p.w_iknorm, p, pos_rope - COMPRESSAO + 1);
            const int grupo = tamanho / COMPRESSAO - 1;
            const int pag = tabela[(grupo * COMPRESSAO) / PAGINA];
            const int off = ((grupo * COMPRESSAO) % PAGINA) / COMPRESSAO;
            uint16_t* comp = p.cache_comp + (size_t(pag) * (PAGINA / COMPRESSAO) + off) * DIM_IDX + lane * 4;
#pragma unroll
            for (int e = 0; e < 4; ++e) comp[e] = f32_para_bf16(soma[e]);
        }
    }
}

/** Parâmetros da pontuação e da seleção do indexer. */
struct ParamIndexador {
    const float* iq;            ///< [M][4][128] FP32
    const uint16_t* cache_comp; ///< [páginas][4][128] BF16
    const int* comprimentos;    ///< [M]
    const int* tabela;          ///< tabela de páginas da linha m em tabela + m·passo_tabela
    int passo_tabela;           ///< 0 = as M linhas são tokens consecutivos da mesma sequência (MTP, prefill)
    float* escores;             ///< [M][grupos_max]
    int grupos_max;
    int* ids;                   ///< [M][TOKENS_MAX] tokens escolhidos, em ordem crescente
    int* contagem;              ///< [M] tokens escolhidos
};

/** Quatro FP32 do espaço constante: a leitura de um endereço uniforme sai por SMEM, direto para SGPR. */
typedef float QuadruplaFP32 __attribute__((ext_vector_type(4)));
/** IQ de uma linha no espaço constante, [CAB_IDX][DIM_IDX] FP32 alinhado a 16 B. */
typedef const __attribute__((address_space(4))) float* LinhaIQ;

/**
 * Endereça o IQ de uma linha no espaço constante.
 * @param iq IQ global [M][CAB_IDX][DIM_IDX] FP32, que nenhum kernel em voo grava
 * @param linha linha de ativação, uniforme no grupo de trabalho
 * @return LinhaIQ início do IQ da linha
 * @throws Não lança.
 * @llmdoc Só vale para endereço uniforme: com um que varie entre as vias, a leitura deixa de sair por SMEM.
 */
__device__ __forceinline__ LinhaIQ enderecar_IQ_linha(const float* iq, int linha) {
    return (LinhaIQ)(iq) + size_t(linha) * CAB_IDX * DIM_IDX;
}

/**
 * Endereça a chave comprimida de um grupo de tokens pela tabela de páginas da sequência.
 * @param tabela tabela de páginas, a mesma para todas as linhas
 * @param cache_comp chaves comprimidas [páginas][PAGINA / COMPRESSAO][DIM_IDX] BF16
 * @param grupo índice do grupo completo
 * @return const uint4* os 256 B da chave
 * @throws Não lança; o chamador delimita o grupo.
 */
__device__ __forceinline__ const uint4* enderecar_chave_comprimida(const int* tabela, const uint16_t* cache_comp, int grupo) {
    const int pagina = tabela[(grupo * COMPRESSAO) / PAGINA];
    const int deslocamento = ((grupo * COMPRESSAO) % PAGINA) / COMPRESSAO;
    return reinterpret_cast<const uint4*>(cache_comp + (size_t(pagina) * (PAGINA / COMPRESSAO) + deslocamento) * DIM_IDX);
}

/**
 * Calcula numa via os escores de um grupo de tokens para LINHAS linhas seguidas, com uma leitura da chave comprimida.
 * @tparam LINHAS linhas de ativação pontuadas juntas
 * @param comprimida os 256 B da chave do grupo
 * @param iq IQ da primeira das linhas (enderecar_IQ_linha)
 * @param escores saída: Σ_h ReLU(IQ_h · comprimida) de cada linha, em FP32
 * @return void
 * @throws Não lança.
 * @llmdoc Por linha e cabeça h, 128 FMA em cadeia na ordem dos elementos da chave, a partir de 0, e depois a soma das
 *     quatro ReLU a partir de 0. O IQ é igual para o grupo de trabalho inteiro: vem por SMEM em SGPR e é o primeiro
 *     operando da FMA, sem passar pela LDS. As oito FMA de cada (linha, cabeça) ficam juntas para o IQ em voo caber nos SGPR.
 */
template <int LINHAS>
__device__ __forceinline__ void calcular_escores_grupo_QSA(const uint4* comprimida, LinhaIQ iq, float (&escores)[LINHAS]) {
    float produtos[LINHAS][CAB_IDX];
#pragma unroll
    for (int r = 0; r < LINHAS; ++r)
#pragma unroll
        for (int h = 0; h < CAB_IDX; ++h) produtos[r][h] = 0.0f;
#pragma unroll 1
    for (int c = 0; c < DIM_IDX / 8; ++c) {
        float k[8];
        bf16x8_para_f32(comprimida[c], k);
#pragma unroll
        for (int r = 0; r < LINHAS; ++r)
#pragma unroll
            for (int h = 0; h < CAB_IDX; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    produtos[r][h] = fmaf(iq[(r * CAB_IDX + h) * DIM_IDX + c * 8 + e], k[e], produtos[r][h]);
    }
#pragma unroll
    for (int r = 0; r < LINHAS; ++r) {
        float soma = 0.0f;
#pragma unroll
        for (int h = 0; h < CAB_IDX; ++h) soma += fmaxf(produtos[r][h], 0.0f);
        escores[r] = soma;
    }
}

/**
 * Chave inteira com a mesma ordem do FP32 (zeros de sinais opostos iguais).
 *
 * @param valor escore FP32
 * @return chave uint32 crescente com o valor
 * @llmdoc Dá ao radix a ordem total dos escores com operações inteiras.
 */
__device__ __forceinline__ uint32_t chave_escore(float valor) {
    uint32_t bits = __float_as_uint(valor);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

/**
 * Soma de prefixo exclusiva no grupo de trabalho de ONDAS ondas.
 *
 * @tparam ONDAS ondas do grupo de trabalho, de 1 a 32 (blockDim.x = 32·ONDAS)
 * @param v parcela da via
 * @param lds 33 inteiros de LDS de trabalho
 * @param total saída: soma do grupo
 * @return Σ das vias anteriores
 * @llmdoc Prefixo por onda e prefixo das somas de onda na onda 0. As vias l ≥ ONDAS da onda 0 entram com 0, então
 *   lds[32] é a soma do grupo e lds[w] o prefixo exclusivo da onda w.
 */
template <int ONDAS>
__device__ __forceinline__ int prefixo_bloco(int v, int* lds, int& total) {
    static_assert(ONDAS >= 1 && ONDAS <= 32, "prefixo_bloco covers 1 to 32 waves");
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int inc = prefixo_wave32(v);
    if (lane == 31) lds[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        int s;
        if constexpr (ONDAS == 32) s = lds[lane];
        else s = lane < ONDAS ? lds[lane] : 0;
        const int si = prefixo_wave32(s);
        lds[lane] = si - s;
        if (lane == 31) lds[32] = si;
    }
    __syncthreads();
    const int r = lds[wave] + inc - v;
    total = lds[32];
    __syncthreads();
    return r;
}

/** @llmdoc Scratch LDS da seleção radix, além da matriz de chaves da linha. */
struct TrabalhoSelecaoQSA {
    int hist[256];
    int trabalho[33];
    uint32_t prefixo, mascara;
    int restante;
};

/**
 * Prepara o radix da seleção para escolher GRUPOS_ORCAMENTO chaves; a barreira é do chamador.
 * @param area trabalho do radix na LDS
 * @return void
 * @throws Não lança.
 */
__device__ __forceinline__ void iniciar_radix_QSA(TrabalhoSelecaoQSA& area) {
    area.prefixo = 0;
    area.mascara = 0;
    area.restante = GRUPOS_ORCAMENTO;
}

/**
 * Fecha uma passada do radix: acha o balde da chave do último escolhido e estreita o prefixo.
 * @param desloc deslocamento dos 8 bits da passada
 * @param area trabalho do radix na LDS, com o histograma da passada pronto
 * @return void
 * @throws Não lança; roda numa onda só, entre duas barreiras do grupo de trabalho.
 * @llmdoc A via l cobre os baldes 255 − 8l a 248 − 8l, do maior para o menor; só a via que contém o último escolhido grava.
 */
__device__ __forceinline__ void fechar_passada_radix_QSA(int desloc, TrabalhoSelecaoQSA& area) {
    const int lane = int(threadIdx.x & 31u), primeiro = 255 - 8 * lane;
    const uint32_t prefixo = area.prefixo, mascara = area.mascara;
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += area.hist[primeiro - j];
    const int inc = prefixo_wave32(s), exc = inc - s, k = area.restante;
    if (exc < k && k <= inc) {
        int acum = exc;
        for (int j = 0; j < 8; ++j) {
            const int b = primeiro - j;
            if (acum + area.hist[b] >= k) {
                area.prefixo = prefixo | (uint32_t(b) << desloc);
                area.mascara = mascara | (255u << desloc);
                area.restante = k - acum;
                break;
            }
            acum += area.hist[b];
        }
    }
}

/** Waves por bloco da atenção parcial: compartilham a cópia do Q em LDS (8 KB), cada uma com a sua parte. */
constexpr int ONDAS_ATENCAO = 4;

/**
 * Ordena as escritas e leituras de LDS de uma wave entre lanes dela.
 *
 * @return void
 * @llmdoc O LDS atende as operações de uma wave em ordem; basta impedir o compilador de reordenar (cerca de
 *     escopo wavefront, sem instrução, e wave_barrier). Não serve entre waves: lá é __syncthreads.
 */
__device__ __forceinline__ void sincronizar_onda_lds() {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    __builtin_amdgcn_wave_barrier();
}

/** Parâmetros da atenção parcial e da combinação. */
struct ParamAtencao {
    const uint16_t* q;          ///< [M][24][256] BF16
    const uint16_t* cache_k;    ///< [páginas][16][2][256] BF16
    const uint16_t* cache_v;
    const int* tabela;          ///< tabela de páginas da linha m em tabela + m·passo_tabela
    int passo_tabela;           ///< 0 = as M linhas são tokens consecutivos da mesma sequência (MTP, prefill)
    const int* ids;             ///< [M][TOKENS_MAX]
    const int* contagem;        ///< [M]
    int tiles_por_parte;        ///< tiles de 16 tokens por wave
    int partes;                 ///< partes por (requisição, cabeça KV)
    float* parc_o;              ///< [M][2][partes][12][256] FP32
    float* parc_ml;             ///< [M][2][partes][12][2] FP32 (máximo em log2, denominador)
    const float* entrada;       ///< GEMV de entrada [M][LINHAS_ENTRADA] (gate)
    uint16_t* y;                ///< [M][6144] BF16, entrada do o_proj
    /// Escalas FP32 [páginas][16][CAB_KV] de k_cache e v_cache quando `kv_cache=fp8` está ativo;
    /// nulos no modo padrão BF16 (δ = 0).
    const float* escala_k = nullptr;
    const float* escala_v = nullptr;
};

/**
 * Combinação das parciais da atenção e sigmoid do gate de uma cabeça: y[m][h·256+d] em BF16, entrada do o_proj.
 *
 * @tparam NT threads reais que fazem a cabeça (múltiplo de 32 que divide 256):
 *     cada uma faz as dims t + NT·j
 * @param p parâmetros (ver ParamAtencao)
 * @param peso_s LDS [256] FP32
 * @param den_waves LDS [8] FP32
 * @param h cabeça Q
 * @param m linha de ativação
 * @param t índice da thread entre as NT (0..NT−1; threadIdx.x com NT = 256)
 * @return void
 * @llmdoc Uma thread virtual por dim (256); as 8 somas de wave do denominador são as das waves virtuais de 32 dims,
 *     somadas na ordem 0..7 (o mesmo resultado com 256, 128 ou 32 threads reais: a lane de cada dim é d & 31 e a
 *     soma de wave d >> 5 cobre as mesmas 32 dims). Barreiras internas (__syncthreads: com NT = 32 as 4 waves do
 *     CTA fazem cada uma o seu par, com a sua LDS, e passam juntas pelas mesmas 3 barreiras); o chamador
 *     sincroniza antes de reusar a LDS. Só as partes com tile entram (⌈⌈T/16⌉/tiles_por_parte⌉ ≤ 256):
 *     a thread q carrega o máximo e o denominador da parte q, os pesos ficam em LDS e o laço das dims tem só
 *     cargas independentes. Máximo global em log2, pesos
 *     exp2(m_p − M);
 *     y = (Σ w_p O_p)/(Σ w_p l_p) · sigmoid(gate), gate lido do GEMV de entrada (linhas h*512+256+d).
 */
template <int NT>
__device__ __forceinline__ void qsa_combinar_cabeca(const ParamAtencao& p, float* peso_s, float* den_waves, int h, int m,
                                                    int t) {
    static_assert(DIM % NT == 0 && NT % 32 == 0, "whole virtual threads and whole waves");
    constexpr int V = DIM / NT;
    const int g = h / Q_POR_KV, hl = h % Q_POR_KV;
    const size_t base = (size_t(m) * CAB_KV + g) * p.partes;
    // só as partes com tile (as demais têm máximo −inf e peso 0); um máximo/denominador por thread, em paralelo
    const int tiles = (p.contagem[m] + TILE - 1) / TILE;
    const int ativas = min(p.partes, (tiles + p.tiles_por_parte - 1) / p.tiles_por_parte);
    float mp[V], lp[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int d = t + NT * j;
        mp[j] = d < ativas ? p.parc_ml[((base + d) * Q_POR_KV + hl) * 2] : -INFINITY;
        lp[j] = d < ativas ? p.parc_ml[((base + d) * Q_POR_KV + hl) * 2 + 1] : 0.0f;
        peso_s[d] = mp[j];
    }
    __syncthreads();
    float mmax = -INFINITY;
    for (int q = 0; q < ativas; ++q) mmax = fmaxf(mmax, peso_s[q]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int d = t + NT * j;
        const float w = d < ativas ? exp2f(mp[j] - mmax) : 0.0f;
        peso_s[d] = w;
        const float dw = soma_wave32(w * lp[j]);
        if ((d & 31) == 0) den_waves[d >> 5] = dw;
    }
    __syncthreads();
    float den = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) den += den_waves[i];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int d = t + NT * j;
        float num = 0.0f;
        const float* po = p.parc_o + (base * Q_POR_KV + hl) * DIM + d;
#pragma unroll 8
        for (int q = 0; q < ativas; ++q) num = fmaf(peso_s[q], po[size_t(q) * Q_POR_KV * DIM], num);
        const float gate = p.entrada[size_t(m) * LINHAS_ENTRADA + h * 2 * DIM + DIM + d];
        p.y[size_t(m) * DIM_ATENCAO + h * DIM + d] = f32_para_bf16((num / den) * (1.0f / (1.0f + expf(-gate))));
    }
}

/**
 * Combinação das parciais, kernel isolado da F3: o bloco (h, m) de 256 threads chama qsa_combinar_cabeca<256>.
 *
 * @param p parâmetros (ver ParamAtencao)
 * @return void
 * @llmdoc Grid (24, M) × 256.
 */
static __global__ void __launch_bounds__(256, 1) qsa_combinar(const ParamAtencao p) {
    __shared__ float peso_s[256];
    __shared__ float den_waves[8];
    qsa_combinar_cabeca<256>(p, peso_s, den_waves, blockIdx.x, blockIdx.y, int(threadIdx.x));
}

/** Parâmetros da norma do HC (com o combine anterior opcional). */
struct ParamHCNorma {
    const float* x;             ///< resíduo HC [M][4][2560] FP32
    const float* y_bloco;       ///< COMBINAR: saída do bloco [M][2560] FP32
    const float* inject;        ///< COMBINAR: logits do inject [M][4] FP32
    float* x_saida;             ///< COMBINAR: resíduo novo [M][4][2560] FP32
    const float* w_norma;       ///< [4][2560] FP32 (Gemma, 1+w)
    uint16_t* normado;          ///< [M][4*2560] BF16 (entrada do down+inject e aux da mistura)
};

/**
 * HC de um ramo: (combine do bloco anterior) + RMS/Gemma.
 *
 * @tparam COMBINAR aplica o hc_combine antes da norma
 * @tparam NT threads reais do bloco (múltiplo de 32 que divide 256): cada uma faz as threads virtuais
 *     t + NT·j das 256
 * @tparam PESOS_ANTECIPADOS lê os w_norma da thread para registradores antes de qualquer gravação (padrão
 *     falso); junto com COMBINAR, lê também x e y_bloco da thread antes da primeira gravação de x_saida
 * @tparam PASSO_TOKEN_NORMADO elementos entre tokens de normado: os quatro ramos seguidos (padrão, decode) ou
 *     dimensoes_modelo::PASSO_NORMADO (prefill)
 * @param p parâmetros (ver ParamHCNorma)
 * @param parciais LDS [8] FP32
 * @param r ramo
 * @param m linha de ativação
 * @return void
 * @llmdoc 10 elementos por thread virtual (d = tv + 256e). COMBINAR aplica hc_combine (x + y·2·sigmoid(g/4)), grava
 *     o resíduo novo e normaliza o resultado; sem COMBINAR é a primeira metade do hc_mix. A soma dos quadrados de cada
 *     thread virtual segue a ordem de e; as 8 somas de wave virtual entram na ordem 0..7 (o mesmo resultado com 128 ou
 *     256 threads reais). Uma barreira interna; o chamador sincroniza antes de reusar a LDS.
 *     Com PESOS_ANTECIPADOS, os V·POR pesos w_norma da thread são lidos no começo, antes da primeira gravação: sem
 *     ele, w_norma e normado são ponteiros sem garantia de disjunção no device e cada carga de peso fica presa atrás da
 *     gravação BF16 anterior do normado, depois da barreira. O chamador garante w_norma disjunto de normado e de
 *     x_saida (o HOST confere); o mesmo F32 de w entra na mesma expressão v · rr · (1 + w): bits iguais por construção.
 *     PESOS_ANTECIPADOS com COMBINAR (só hc_normar_lote_m16<true> do verify, do draft e do adaptativo; o prefill
 *     usa PESOS_ANTECIPADOS apenas sem COMBINAR) também lê os V·POR valores de x e de y_bloco da thread antes da
 *     primeira gravação de x_saida. Sem isso, como os ponteiros da ParamHCNorma não são __restrict__, cada elemento
 *     vira carga de x e y → espera → fmaf → gravação de x_saida, dez idas e voltas em série por thread. Cada thread só
 *     lê os endereços de x que ela mesma grava em x_saida (mesmo base + d), então a leitura antecipada vale também com
 *     x_saida == x; y_bloco, inject e w_norma não podem se sobrepor a x_saida nem a normado (contrato do verify-m4).
 *     As contas, a ordem delas e as gravações são as mesmas expressões: bits iguais por construção.
 */
template <bool COMBINAR, int NT, bool PESOS_ANTECIPADOS = false, int PASSO_TOKEN_NORMADO = HC * HIDDEN>
__device__ __forceinline__ void hc_normar_ramo(const ParamHCNorma& p, float* parciais, int r, int m) {
    static_assert(256 % NT == 0 && NT % 32 == 0, "whole virtual threads and whole waves");
    constexpr int V = 256 / NT;
    const int t = threadIdx.x;
    constexpr int POR = HIDDEN / 256;
    const size_t base = (size_t(m) * HC + r) * HIDDEN;
    float v[V][POR];
    constexpr bool CARGAS_ANTECIPADAS = PESOS_ANTECIPADOS && COMBINAR;
    [[maybe_unused]] float pesos[PESOS_ANTECIPADOS ? V : 1][PESOS_ANTECIPADOS ? POR : 1];
    [[maybe_unused]] float y_ant[CARGAS_ANTECIPADAS ? V : 1][CARGAS_ANTECIPADAS ? POR : 1];
    if constexpr (PESOS_ANTECIPADOS) {
#pragma unroll
        for (int j = 0; j < V; ++j)
#pragma unroll
            for (int e = 0; e < POR; ++e) {
                const int d = t + NT * j + 256 * e;
                pesos[j][e] = p.w_norma[r * HIDDEN + d];
                if constexpr (CARGAS_ANTECIPADAS) {
                    v[j][e] = p.x[base + d];
                    y_ant[j][e] = p.y_bloco[size_t(m) * HIDDEN + d];
                }
            }
    }
    float fator = 0.0f;
    if constexpr (COMBINAR) fator = 2.0f / (1.0f + expf(-p.inject[m * HC + r] * (1.0f / HC)));
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int tv = t + NT * j;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = tv + 256 * e;
            if constexpr (!CARGAS_ANTECIPADAS) v[j][e] = p.x[base + d];
            if constexpr (COMBINAR) {
                if constexpr (CARGAS_ANTECIPADAS) v[j][e] = fmaf(y_ant[j][e], fator, v[j][e]);
                else v[j][e] = fmaf(p.y_bloco[size_t(m) * HIDDEN + d], fator, v[j][e]);
                p.x_saida[base + d] = v[j][e];
            }
            s += v[j][e] * v[j][e];
        }
        s = soma_wave32(s);
        if ((tv & 31) == 0) parciais[tv >> 5] = s;
    }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += parciais[w];
    const float rr = rsqrtf(s / float(HIDDEN) + EPS);
    const size_t base_normado = size_t(m) * PASSO_TOKEN_NORMADO + size_t(r) * HIDDEN;
#pragma unroll
    for (int j = 0; j < V; ++j)
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = t + NT * j + 256 * e;
            if constexpr (PESOS_ANTECIPADOS)
                p.normado[base_normado + d] = f32_para_bf16(v[j][e] * rr * (1.0f + pesos[j][e]));
            else
                p.normado[base_normado + d] = f32_para_bf16(v[j][e] * rr * (1.0f + p.w_norma[r * HIDDEN + d]));
        }
}

}  // namespace megakernel::f3_qsahc
