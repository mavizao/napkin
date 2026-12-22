// Primitivas de device da QSA (atenção completa de 12 das 48 camadas) e do HC (Gated Residual de 4 ramos) para o
// gfx1151 (RDNA 3.5, wave32), frente F3-QSA/HC do PORTE-395.
//
// Responsabilidades:
// - GEMV W8A16 (peso INT8 simétrico por canal de saída, escala FP32 por linha, ativação BF16, conta em FP32) com
//   epílogos de QSA e HC (FP32 puro; silu(·/hc) + logits do inject; mistura do HC): VALU para M = 1..4 e WMMA
//   BF16 16x16x16 para M = 5..64 (INT8 → BF16 é exato; o peso é lido uma vez por bloco de M tokens);
// - M linhas como requisições separadas (passo_tabela = páginas por requisição) ou como tokens consecutivos da
//   mesma sequência (passo_tabela = 0: MTP e blocos de prefill de 16 a 64 tokens, causal dentro do bloco);
// - QSA: preparação (RMS/Gemma + RoPE parcial de Q, K e IQ, gravação de K/V/raw no cache paginado BF16 e compressão
//   do grupo completo), pontuação do indexer, seleção top-512 grupos por radix (desempate pelo menor id), atenção
//   parcial sobre os tokens escolhidos (QK^T em WMMA BF16 16x16x16, softmax online e PV em VALU) e combinação das
//   parciais com o sigmoid do gate;
// - HC: RMS/Gemma por ramo (com o combine do bloco anterior fundido, opcional) que publica a ativação BF16 do
//   GEMV do down+inject, e os epílogos que fecham a mistura dos 4 ramos.
//
// Equações: as de modelo/referencia.py e modelo/operacoes.py do worktree da F5 (Referencia.qsa, hc_mix,
// hc_combine, operacoes.norm/rope/escolher_tokens/atencao). Leiautes de peso que a F1 tem de gravar:
// - entrada da QSA: uma matriz só [q_gate(12288) | k(512) | v(512) | index(640)] x 2560, linhas na ordem do
//   checkpoint (Q e gate intercalados por cabeça: cabeça h = linhas h*512 .. h*512+255 de Q, +256 .. +511 de gate);
// - HC down+inject: [input_mix_weight_down(320) | block_inject_weight(4)] x 10240;
// - HC up: input_mix_weight_up [10240 x 320] com as linhas permutadas de r*2560+d para d*4+r (os 4 ramos de uma
//   dimensão vizinhos, para o epílogo fechar a mistura sem outro lançamento).
// Cache QSA paginado (página de 16 tokens, como a referência): K e V [página][16][2 cabeças][256] BF16, raw
// [página][16][128] BF16, comprimidas [página][4][128] BF16; a tabela de páginas é [M][páginas por requisição] I32.
//
// Reduções em wave32: DPP row_xmask (1, 2, 4, 8) dentro de cada linha de 16 lanes e v_permlanex16 entre as duas
// linhas; nenhum row_bcast, nenhuma suposição de 64 lanes. Relógio: __builtin_readsteadycounter (REALTIME a
// 100 MHz), carimbado pela thread 0 de cada bloco no início e no fim quando o chamador passa o vetor de carimbos.
//
// Na DLL (MK395_MOTOR_DLL): reconstruir somente Q/K de uma projeção privada do prefill pela transposição local 8x8,
// antes da mesma norma/RoPE; a entrada original e os demais leitores continuam lineares.
//
// Fonte única (F-01, FONTE-UNICA-B4-20261202): este arquivo entra no persistente.hsaco e na DLL de lote. Os trechos
// de código que diferem entre os dois binários de produção ficam em #if defined(MK395_MOTOR_DLL) (definida só pelo
// host_win/mk395_motor_hip.hip, antes de qualquer inclusão): o ramo da DLL é o texto da DLL ff9781e7 e o #else é o
// texto do hsaco 91e2ab20, de modo que cada binário compila exatamente o que compilava. Nos comentários de
// documentação, "na DLL" e "no persistente" marcam o que vale só para um dos dois.
// @package megakernel.native.gfx1151.f3_qsahc
// @llmdoc Arquivo novo da F3, sem incluir nem editar os headers compartilhados do core (só lê as dimensões do modelo
//     de ../dimensoes_modelo.h, que é só constantes). Cada kernel é um lançamento
//     separado (a F6 os encadeia no persistente); o tempo de cada um sai dos carimbos por bloco
//     (máximo do fim − mínimo do início). Nada aqui depende de MFMA, AGPR, FP8, sc0/sc1/nt ou XCC_ID.
//     Na DLL: a obtenção privada Q/K é especialização exclusiva do prefill; ParamPreparar, a entrada original
//     qsa_preparar_item e o kernel qsa_preparar mantêm seus contratos e comportamento lineares.
//     No prefill curto em grupos QSA, a pontuação e o radix podem trocar chaves em LDS dentro do mesmo CTA.
//     A seleção por linha (selecionar_QSA_linha) e a soma de prefixo do bloco (prefixo_bloco) aceitam CTAs de
//     menos de 32 ondas pelo parâmetro ONDAS (padrão 32, texto de sempre); os ids e a contagem não dependem do
//     tamanho do CTA. Com IQ_ALINHADO (só na pontuação fundida), o IQ em LDS alinhado a 16 B é lido em float4
//     (calcular_escore_grupo_IQ_alinhado), com as mesmas FMA na mesma ordem de calcular_escore_grupo.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "../dimensoes_modelo.h"
#if defined(MK395_MOTOR_DLL)
#include "kv_fp8_e4m3fn.h"
#include "../prefill_denso/gemm_denso.h"
#include "../prefill_grande/multimodal_prefill.h"
#endif  // MK395_MOTOR_DLL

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
constexpr int GRUPOS_SELECAO_MAX = 12288;
/** @llmdoc Teto de grupos completos das seleções com chaves fora de uma LDS só: 1.048.576 tokens de contexto / 4. */
constexpr int GRUPOS_CONTEXTO_MAX = 262144;
constexpr int LINHAS_HC_BAIXO = LOWRANK + HC;
constexpr int LINHAS_HC_CIMA = HC * HIDDEN;
constexpr int TILE = 16;
/** @llmdoc Capacidade do anel de raw_key_cache (espelho de dimensoes_modelo::QSA_ANEL_RAW_*). */
constexpr int ANEL_RAW_TOKENS = dimensoes_modelo::QSA_ANEL_RAW_TOKENS;
constexpr int ANEL_RAW_MASCARA = dimensoes_modelo::QSA_ANEL_RAW_MASCARA;
constexpr size_t ELEMENTOS_ANEL_RAW = size_t(dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS);
constexpr size_t BYTES_ANEL_RAW = size_t(dimensoes_modelo::QSA_ANEL_RAW_BYTES);

static_assert(Q_POR_KV <= TILE, "the Q heads of one KV head fit in the 16 WMMA columns");
static_assert(PAGINA % COMPRESSAO == 0, "compression multiple page");

/** Epílogos do GEMV W8A16. */
enum ModoGemv : int {
    GEMV_F32 = 0,      ///< Y[m][linha] = acc·escala em FP32
    GEMV_HC_BAIXO = 1, ///< linhas < 320: silu(acc·escala/4) em BF16; linhas 320..323: logits do inject em FP32
    GEMV_HC_CIMA = 2,  ///< linhas permutadas d*4+r: misturado[m][d] = Σ_r normado·sigmoid(gate_r)/4 em BF16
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
 * Máximo dentro de cada linha de 16 lanes.
 *
 * @param v valor da lane
 * @return o máximo da linha, em todas as lanes dela
 * @llmdoc Mesma borboleta do soma_linha16.
 */
__device__ __forceinline__ float max_linha16(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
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
 * Carimbo de tempo real do início do bloco.
 *
 * @param carimbos vetor [blocos][2] uint64 ou nullptr
 * @return void
 * @llmdoc REALTIME a 100 MHz; só a thread 0 grava.
 */
__device__ __forceinline__ void carimbar_inicio(uint64_t* carimbos) {
    if (carimbos && threadIdx.x == 0) {
        const uint32_t b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
        carimbos[2 * b] = __builtin_readsteadycounter();
    }
}

/**
 * Carimbo de tempo real do fim do bloco (depois de todas as waves).
 *
 * @param carimbos vetor [blocos][2] uint64 ou nullptr
 * @return void
 * @llmdoc Precisa ser chamado por todas as threads do bloco (tem __syncthreads).
 */
__device__ __forceinline__ void carimbar_fim(uint64_t* carimbos) {
    if (carimbos) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint32_t b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
            carimbos[2 * b + 1] = __builtin_readsteadycounter();
        }
    }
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

/** Parâmetros do GEMV W8A16. */
struct ParamGemv {
    const int8_t* peso;     ///< [N][K] INT8
    const float* escala;    ///< [N] FP32
    const uint16_t* x;      ///< [M][K] BF16
    int m;                  ///< linhas de ativação (o caminho WMMA; o VALU usa o M do template)
    int n;                  ///< linhas de saída
    int k;                  ///< entrada (múltiplo de 16)
    float* saida_f32;       ///< GEMV_F32: [M][N]; GEMV_HC_BAIXO: logits do inject [M][4]
    uint16_t* saida_bf16;   ///< GEMV_HC_BAIXO: [M][320]; GEMV_HC_CIMA: misturado [M][2560]
    const uint16_t* aux;    ///< GEMV_HC_CIMA: normado [M][4*2560] BF16
    uint64_t* carimbos;     ///< [blocos][2] ou nullptr
};

/**
 * Epílogo do GEMV W8A16 VALU de uma wave (lane 0): as somas da wave das R linhas linha0 .. linha0+R−1 (abaixo de lim)
 * vezes a escala do canal, no destino do modo.
 *
 * @tparam M linhas de ativação
 * @tparam R linhas por wave
 * @tparam MODO ModoGemv
 * @tparam Escala chamável (r, linha) → escala FP32 da linha linha0 + r
 * @param p parâmetros (ver ParamGemv; p.n é o passo das saídas)
 * @param linha0 primeira linha de peso da wave
 * @param lim fim (exclusivo) das linhas que a wave pode gravar
 * @param acc somas da wave (soma_wave32) por (linha, m)
 * @param escala de onde vem a escala de cada linha (lida da memória na gemv_w8a16_onda; já em registrador no anel
 *     do persistente, qh_gemv_valu_anel)
 * @return void
 * @llmdoc As contas da gemv_w8a16_onda, só tiradas dela para o anel do persistente gravar com as mesmas expressões:
 *     F32 = acc·escala; HC_BAIXO = silu(acc·escala/HC) em BF16 nas linhas < 320 e os logits do inject em FP32 nas
 *     320..323; HC_CIMA = mistura dos 4 ramos de cada dimensão. A escala chamada para cada linha é a mesma escala[linha].
 */
template <int M, int R, int MODO, class Escala>
__device__ __forceinline__ void gemv_w8a16_epilogo(const ParamGemv& p, int linha0, int lim, const float (&acc)[R][M],
                                                   Escala escala) {
    if constexpr (MODO == GEMV_F32) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int linha = linha0 + r;
            if (linha < lim) {
                const float s = escala(r, linha);
#pragma unroll
                for (int m = 0; m < M; ++m) p.saida_f32[size_t(m) * p.n + linha] = acc[r][m] * s;
            }
        }
    } else if constexpr (MODO == GEMV_HC_BAIXO) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int linha = linha0 + r;
            if (linha < lim) {
                const float s = escala(r, linha);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float v = acc[r][m] * s;
                    if (linha < LOWRANK) {
                        const float u = v * (1.0f / HC);
                        p.saida_bf16[m * LOWRANK + linha] = f32_para_bf16(u / (1.0f + expf(-u)));
                    } else {
                        p.saida_f32[m * HC + (linha - LOWRANK)] = v;
                    }
                }
            }
        }
    } else {
        static_assert(MODO != GEMV_HC_CIMA || R % HC == 0, "the mix epilogue closes 4 branches per wave");
#pragma unroll
        for (int q = 0; q < R / HC; ++q) {
            const int d = (linha0 >> 2) + q;
            if (d < HIDDEN && linha0 + q * HC < lim) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float soma = 0.0f;
#pragma unroll
                    for (int r = 0; r < HC; ++r) {
                        const int linha = linha0 + q * HC + r;
                        const float g = acc[q * HC + r][m] * escala(q * HC + r, linha);
                        const float normado = bf16_para_f32(p.aux[size_t(m) * LINHAS_HC_CIMA + r * HIDDEN + d]);
                        soma += normado * (1.0f / (1.0f + expf(-g)));
                    }
                    p.saida_bf16[m * HIDDEN + d] = f32_para_bf16(soma * (1.0f / HC));
                }
            }
        }
    }
}

/**
 * GEMV W8A16 de uma wave: as R linhas de peso linha0 .. linha0+R−1 (abaixo de lim), M ≤ 4 linhas de ativação.
 *
 * @param p parâmetros (ver ParamGemv; p.n é o passo das saídas)
 * @param linha0 primeira linha de peso da wave
 * @param lim fim (exclusivo) das linhas que a wave pode ler e gravar (p.n no kernel isolado; o fim da tarefa no
 *     kernel persistente)
 * @return void
 * @llmdoc Cada lane fixa um pedaço de 16 elementos de K (pedaço = lane + 32j), carrega a ativação desse pedaço
 *     uma vez (16·M FP32) e a reaproveita nas R linhas; o peso entra em uint4 coalescido (512 B por wave e
 *     linha), não temporal (slc dlc), com o pedaço seguinte pedido logo depois da ativação do atual (a espera do x
 *     não espera a pré-carga; bits iguais, só muda a ordem das cargas); com R·M < 4,
 *     4/(R·M) acumuladores independentes por (linha, m). INT8 → FP32 por extensão de sinal (v_bfe_i32 + v_cvt_f32_i32); a escala do canal entra depois da
 *     soma (desquant equivalente a q·escala dentro do contrato). Redução final por soma_wave32 e epílogo por
 *     gemv_w8a16_epilogo. A conta de cada linha só depende da wave: o kernel isolado (8 waves por bloco) e o
 *     persistente (4 waves por CTA, INTEG) com M = 1..3 chamam esta mesma função; com M = 4 o persistente faz a mesma
 *     conta em anel de cargas (qh_gemv_valu_anel, qsahc_w8a16.h).
 */
/**
 * Carrega 16 bytes de peso INT8 (v4u), com ou sem flag não-temporal (slc dlc).
 *
 * @tparam NT true = __builtin_nontemporal_load (B1 sem reuso intra-CTA); false = carga cacheável L0/GL1 (_partes)
 * @param p endereço alinhado a 16 B do peso INT8
 * @return v4u 16 pesos INT8
 * @llmdoc A2.1: permite reuso de peso entre waves da mesma CTA em L0/GL1 sem alterar bits.
 */
template <bool NT = true>
__device__ __forceinline__ v4u carregar_peso(const v4u* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

template <int M, int R, int MODO, bool NT = true, int NA_EXPLICITO = (R * M >= 4 ? 1 : 4 / (R * M))>
__device__ __forceinline__ void gemv_w8a16_onda(const ParamGemv& p, int linha0, int lim) {
    const int lane = threadIdx.x & 31;
    const int pedacos = p.k >> 4;
    // NA cadeias independentes por (linha, m) até haver 4 no total: com R·M < 4 a cadeia única de FMAs prende a
    // wave; com R·M ≥ 4 as cadeias extras pioraram o M = 4 no Windows (o_proj +12,6%, HC baixo +37%).
    // Em B7.3/B7.4, NA_EXPLICITO permite fixar o número de cadeias por template sem alterar o padrão da F2.
    static_assert(NA_EXPLICITO >= 1, "number of accumulation chains must be positive");
    constexpr int NA = NA_EXPLICITO;
    float acc4[R][M][NA];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int q = 0; q < NA; ++q) acc4[r][m][q] = 0.0f;
    if (linha0 < lim) {
        const int8_t* linhas[R];
#pragma unroll
        for (int r = 0; r < R; ++r) linhas[r] = p.peso + size_t(min(linha0 + r, lim - 1)) * p.k;
        // o peso do pedaço seguinte é pedido logo depois da ativação do atual, antes da conta
        v4u w_prox[R];
        if (lane < pedacos) {
#pragma unroll
            for (int r = 0; r < R; ++r) w_prox[r] = carregar_peso<NT>(reinterpret_cast<const v4u*>(linhas[r]) + lane);
        }
        // Um pedaço c da lane. A ativação de c é pedida ANTES do peso de c + 32: as cargas voltam em ordem (vmcnt),
        // então a espera do x é vmcnt(R) e o peso seguinte segue em voo durante a conta (antes, a pré-carga ia na
        // frente e a espera do x a esperava também: uma ida à DRAM em série por pedaço). O sched_barrier impede o
        // escalonador de inverter a ordem. O último pedaço da lane sai do laço (COM_PROX = false) em vez de um if em
        // volta da pré-carga: na junção dos dois caminhos o contador do x voltaria a vmcnt(0). Bits iguais: mesmas
        // cargas, mesmas contas na mesma ordem.
        auto pedaco = [&](int c, auto com_prox) {
            uint4 w[R];
#pragma unroll
            for (int r = 0; r < R; ++r) w[r] = make_uint4(w_prox[r].x, w_prox[r].y, w_prox[r].z, w_prox[r].w);
            uint4 xb[M][2];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4* px = reinterpret_cast<const uint4*>(p.x + size_t(m) * p.k) + 2 * c;
                xb[m][0] = px[0];
                xb[m][1] = px[1];
            }
            if constexpr (decltype(com_prox)::value) {
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    w_prox[r] = carregar_peso<NT>(reinterpret_cast<const v4u*>(linhas[r]) + c + 32);
                __builtin_amdgcn_sched_barrier(0);
            }
            float x[M][16];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                bf16x8_para_f32(xb[m][0], x[m]);
                bf16x8_para_f32(xb[m][1], x[m] + 8);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t ws[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float f = float(int32_t(ws[q] << (24 - 8 * e)) >> 24);
#pragma unroll
                        for (int m = 0; m < M; ++m)
                            acc4[r][m][q % NA] = fmaf(f, x[m][4 * q + e], acc4[r][m][q % NA]);
                    }
                }
            }
        };
        int c = lane;
        for (; c + 32 < pedacos; c += 32) pedaco(c, std::true_type{});
        if (c < pedacos) pedaco(c, std::false_type{});
    }
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = acc4[r][m][0];
#pragma unroll
            for (int q = 1; q < NA; ++q) s += acc4[r][m][q];
            acc[r][m] = soma_wave32(s);
        }
    if (lane == 0 && linha0 < lim)
        gemv_w8a16_epilogo<M, R, MODO>(p, linha0, lim, acc, [&](int, int linha) { return p.escala[linha]; });
}

/**
 * GEMV W8A16: R linhas de peso por wave, 8 waves por bloco, M ≤ 4 linhas de ativação.
 *
 * @param p parâmetros (ver ParamGemv)
 * @return void
 * @throws nada no device; formas são conferidas pelo host
 * @llmdoc Kernel isolado da F3: a wave w do bloco b faz as linhas (8b + w)·R .. +R−1 por gemv_w8a16_onda.
 */
template <int M, int R, int MODO>
__global__ void __launch_bounds__(256, 1) gemv_w8a16(const ParamGemv p) {
    carimbar_inicio(p.carimbos);
    gemv_w8a16_onda<M, R, MODO>(p, (blockIdx.x * 8 + (threadIdx.x >> 5)) * R, p.n);
    carimbar_fim(p.carimbos);
}

/**
 * Converte 4 INT8 (um dword) em 4 BF16 empacotados em 2 dwords, exatamente.
 *
 * @param w quatro INT8, o de índice 0 no byte baixo
 * @param d0 saída: elementos 0 e 1
 * @param d1 saída: elementos 2 e 3
 * @return void
 * @llmdoc |q| ≤ 127 cabe nos 8 bits de mantissa do BF16: o FP32 do inteiro truncado em 16 bits é exato.
 */
__device__ __forceinline__ void int8x4_para_bf16(uint32_t w, uint32_t& d0, uint32_t& d1) {
    const uint32_t b0 = __float_as_uint(float(int32_t(w << 24) >> 24)) >> 16;
    const uint32_t b1 = __float_as_uint(float(int32_t(w << 16) >> 24)) & 0xffff0000u;
    const uint32_t b2 = __float_as_uint(float(int32_t(w << 8) >> 24)) >> 16;
    const uint32_t b3 = __float_as_uint(float(int32_t(w) >> 24)) & 0xffff0000u;
    d0 = b0 | b1;
    d1 = b2 | b3;
}

/**
 * Um trecho de K do GEMV W8A16 de bloco por WMMA BF16 16x16x16 (M = 5..64), numa wave: NT tiles de 16 linhas de
 * peso, MT = ⌈M/16⌉ tiles de ativação, U uint4 de peso por lane e iteração.
 *
 * @param p parâmetros (ver ParamGemv; usa p.m; K múltiplo de 32·U)
 * @param n_base primeira linha de peso do bloco de NT tiles
 * @param lim fim (exclusivo) das linhas de peso lidas (as além dele leem a última, e o epílogo não as grava)
 * @param it_ini primeira iteração (de 32·U elementos de K) do trecho
 * @param it_fim fim (exclusivo) das iterações do trecho
 * @param acc saída: acumuladores do trecho, partindo de zero
 * @return void
 * @llmdoc Y = X·W^T: A = X (lane l: linha m = l%16 do tile, 16 elementos de K; as lanes 16–31 replicam), B = W^T
 *     (coluna n = linha de peso). Cada iteração cobre 32·U de K: a lane l < 16 lê os bytes k0..k0+16U−1 da linha
 *     n e a lane l+16 os 16U seguintes (sem leitura duplicada, 32·U bytes contíguos por linha); v_permlanex16 dá
 *     a cada metade os bytes da outra e cada lane converte em BF16 (exato) os 16 INT8 de cada um dos 2·U
 *     subpassos. O peso é lido uma vez por bloco
 *     de M tokens; a ativação vem do L2/L0. As S waves somam os acumuladores em LDS e a wave 0 aplica a escala do
 *     canal e o epílogo no leiaute do acumulador (lane l: coluna n = l%16, linhas 2v + l/16).
 */
template <int MT, int NT, int U>
__device__ __forceinline__ void gemv_wmma_trecho(const ParamGemv& p, int n_base, int lim, int it_ini, int it_fim,
                                                 v8f (&acc)[NT][MT]) {
    const int lane = threadIdx.x & 31;
    const int col = lane & 15, metade = lane >> 4;
#pragma unroll
    for (int a = 0; a < NT; ++a)
#pragma unroll
        for (int b = 0; b < MT; ++b) acc[a][b] = v8f{};
    const int8_t* linhas[NT];
#pragma unroll
    for (int a = 0; a < NT; ++a) linhas[a] = p.peso + size_t(min(n_base + a * TILE + col, lim - 1)) * p.k + 16 * U * metade;
    const uint16_t* xs[MT];
#pragma unroll
    for (int b = 0; b < MT; ++b) xs[b] = p.x + size_t(min(b * TILE + col, p.m - 1)) * p.k;
    // um trecho contíguo de K: cada iteração lê 32·U bytes seguidos de cada linha de peso
    // (a metade h das lanes guarda os bytes 16·U·h .. 16·U·h + 16·U − 1), 2·U WMMAs por tile
    union Op { uint32_t d[8]; v16s v; };
    for (int it = it_ini; it < it_fim; ++it) {
        const int k0 = it * 32 * U;
        uint32_t proprio[NT][U][4], outro[NT][U][4];
#pragma unroll
        for (int a = 0; a < NT; ++a)
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const v4u t = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(linhas[a] + k0) + u);
                proprio[a][u][0] = t.x; proprio[a][u][1] = t.y; proprio[a][u][2] = t.z; proprio[a][u][3] = t.w;
            }
#pragma unroll
        for (int a = 0; a < NT; ++a)
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    outro[a][u][i] = __builtin_amdgcn_permlanex16(proprio[a][u][i], proprio[a][u][i], 0x76543210u,
                                                                  0xfedcba98u, false, false);
#pragma unroll
        for (int q = 0; q < 2 * U; ++q) {
            // subpasso q (16 elementos de K): bytes guardados pela metade q/U, uint4 q%U
            const bool meu = (q / U) == metade;
            Op bq[NT];
#pragma unroll
            for (int a = 0; a < NT; ++a)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    int8x4_para_bf16(meu ? proprio[a][q % U][i] : outro[a][q % U][i], bq[a].d[2 * i], bq[a].d[2 * i + 1]);
#pragma unroll
            for (int b = 0; b < MT; ++b) {
                Op ax;
                const uint4* px = reinterpret_cast<const uint4*>(xs[b] + k0 + 16 * q);
                const uint4 u0 = px[0], u1 = px[1];
                ax.d[0] = u0.x; ax.d[1] = u0.y; ax.d[2] = u0.z; ax.d[3] = u0.w;
                ax.d[4] = u1.x; ax.d[5] = u1.y; ax.d[6] = u1.z; ax.d[7] = u1.w;
#pragma unroll
                for (int a = 0; a < NT; ++a)
                    acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ax.v, bq[a].v, acc[a][b]);
            }
        }
    }
}

/**
 * Epílogo do GEMV WMMA: escala do canal e o modo, no leiaute do acumulador (lane l: coluna n = l%16, linhas
 * 2v + l/16), sobre o acumulador já somado de todos os trechos de K.
 *
 * @param p parâmetros (ver ParamGemv; p.n é o passo das saídas)
 * @param n_base primeira linha de peso do bloco de NT tiles
 * @param lim fim (exclusivo) das linhas de peso gravadas (p.n no isolado; o fim da tarefa no persistente)
 * @param acc acumuladores [NT][MT]
 * @return void
 * @llmdoc Uma wave inteira (o modo HC cima troca entre as 4 lanes vizinhas por DPP).
 */
template <int MT, int NT, int MODO>
__device__ __forceinline__ void gemv_wmma_epilogo(const ParamGemv& p, int n_base, int lim, const v8f (&acc)[NT][MT]) {
    const int lane = threadIdx.x & 31;
    const int col = lane & 15, metade = lane >> 4;
    {
#pragma unroll
        for (int a = 0; a < NT; ++a) {
            const int n = n_base + a * TILE + col;
            const float s = p.escala[min(n, lim - 1)];
#pragma unroll
            for (int b = 0; b < MT; ++b) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int m = b * TILE + 2 * v + metade;
                    const float val = acc[a][b][v] * s;
                    if constexpr (MODO == GEMV_F32) {
                        if (n < lim && m < p.m) p.saida_f32[size_t(m) * p.n + n] = val;
                    } else if constexpr (MODO == GEMV_HC_BAIXO) {
                        if (n < lim && m < p.m) {
                            if (n < LOWRANK) {
                                const float u = val * (1.0f / HC);
                                p.saida_bf16[m * LOWRANK + n] = f32_para_bf16(u / (1.0f + expf(-u)));
                            } else {
                                p.saida_f32[m * HC + (n - LOWRANK)] = val;
                            }
                        }
                    } else {
                        // linhas permutadas n = d*4 + r: os 4 ramos de d estão em 4 lanes vizinhas
                        const int d = n >> 2, r = n & 3;
                        float termo = 0.0f;
                        if (n < lim && m < p.m) {
                            const float normado = bf16_para_f32(p.aux[size_t(m) * LINHAS_HC_CIMA + r * HIDDEN + d]);
                            termo = normado * (1.0f / (1.0f + expf(-val)));
                        }
                        termo += trocar_xor<1>(termo);
                        termo += trocar_xor<2>(termo);
                        if (r == 0 && n < lim && m < p.m) p.saida_bf16[m * HIDDEN + d] = f32_para_bf16(termo * (1.0f / HC));
                    }
                }
            }
        }
    }
}

/**
 * GEMV W8A16 de bloco por WMMA BF16 16x16x16 (M = 5..64), kernel isolado da F3: NT tiles de 16 linhas de peso por
 * bloco, S waves dividindo o K em trechos contíguos.
 *
 * @param p parâmetros (ver ParamGemv; usa p.m)
 * @return void
 * @llmdoc A wave w faz o trecho w (iterações w·passos/S .. (w+1)·passos/S) por gemv_wmma_trecho; as waves 1..S−1
 *     deixam o acumulador em LDS e a wave 0 soma acc0 + acc1 + … + acc(S−1) nessa ordem e chama gemv_wmma_epilogo.
 *     O kernel persistente (4 waves) refaz a mesma soma em rodadas de 4 trechos (qsahc_w8a16.h).
 */
template <int MT, int NT, int S, int U, int MODO>
__global__ void __launch_bounds__(32 * S, 1) gemv_w8a16_wmma(const ParamGemv p) {
    carimbar_inicio(p.carimbos);
    constexpr int ACC = NT * MT * 8;
    __shared__ float reducao[(S > 1 ? S - 1 : 1) * ACC * 32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int n_base = blockIdx.x * NT * TILE;
    const int passos = p.k / (32 * U);
    v8f acc[NT][MT];
    gemv_wmma_trecho<MT, NT, U>(p, n_base, p.n, (wave * passos) / S, ((wave + 1) * passos) / S, acc);
    if constexpr (S > 1) {
        if (wave > 0) {
#pragma unroll
            for (int a = 0; a < NT; ++a)
#pragma unroll
                for (int b = 0; b < MT; ++b)
#pragma unroll
                    for (int v = 0; v < 8; ++v) reducao[((wave - 1) * ACC + (a * MT + b) * 8 + v) * 32 + lane] = acc[a][b][v];
        }
        __syncthreads();
        if (wave == 0) {
            for (int w = 0; w < S - 1; ++w)
#pragma unroll
                for (int a = 0; a < NT; ++a)
#pragma unroll
                    for (int b = 0; b < MT; ++b)
#pragma unroll
                        for (int v = 0; v < 8; ++v) acc[a][b][v] += reducao[(w * ACC + (a * MT + b) * 8 + v) * 32 + lane];
        }
    }
    if (wave == 0) gemv_wmma_epilogo<MT, NT, MODO>(p, n_base, p.n, acc);
    carimbar_fim(p.carimbos);
}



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
    uint64_t* carimbos;
    int deslocamento_rope;      ///< 0 = alvo; 1 = draft do MTP (RoPE um slot à frente do cache, MTP.passo da F5)
    /// Só na DLL: I32 [slot][3] posições T, H e W do M-RoPE de cada slot do prompt multimodal
    /// (prefill_grande::EntradaMultimodalPrefill::ropePorSlot), lidas no índice posição + deslocamento_rope; nulo = o
    /// RoPE 1D pela posição escalar (texto puro e todo o decode). O persistente não lê o campo.
    const int* rope_por_slot = nullptr;
    /// Quantidade de linhas M deste lançamento (0 = decode/persistente M<=64, grava todos no anel; >124 = bloco de
    /// prefill com pos0 múltiplo de 4, grava no anel apenas a cauda final m >= tokens_bloco - 3).
    int tokens_bloco = 0;
#if defined(MK395_MOTOR_DLL)
    /// Só na DLL: escalas FP32 [páginas][16][CAB_KV] de k_cache e v_cache quando `kv_cache=fp8` está ativo;
    /// nulos no modo padrão BF16 (δ = 0).
    float* escala_k = nullptr;
    float* escala_v = nullptr;
    /// Só na DLL: fator de atenção YaRN (`attention_factor = 0.1 * ln(factor) + 1.0`) aplicado exclusivamente a
    /// `cos`/`sin` das dimensões rotacionadas `[0, ROTARY)` em Q/K/IQ/IK (padrão Qwen/HF com partial_rotary_factor);
    /// `1.0f` mantém o caminho nativo bit a bit (`δ = 0`).
    float mscale_yarn = 1.0f;
#endif  // MK395_MOTOR_DLL
};

#if defined(MK395_MOTOR_DLL)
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
 * @llmdoc Corpo da DLL de normar_rope (o texto de antes, com float(posicao) trocado por float(posicao(i))), comum ao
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
 * @llmdoc Na DLL, o normar_rope de sempre sobre normar_rope_frequencias (float(posicao) em toda frequência).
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
 * @llmdoc A escolha é uniforme na chamada (o ponteiro é do lançamento). Só na DLL.
 */
template <int E, bool ANGULOS_POR_ONDA>
__device__ __forceinline__ void normar_rope_slot(float* v, const float* peso, const ParamPreparar& p, int posicaoRope) {
    if (p.rope_por_slot)
        normar_rope_eixos<E, ANGULOS_POR_ONDA>(v, peso, p.frequencias, p.rope_por_slot + 3 * posicaoRope, p.mscale_yarn);
    else
        normar_rope<E, ANGULOS_POR_ONDA>(v, peso, p.frequencias, posicaoRope, p.mscale_yarn);
}
#else   // persistente (hsaco)
/**
 * RMS/Gemma + RoPE parcial de um vetor de D elementos distribuído em 32 lanes (D/32 por lane).
 *
 * @param v elementos da lane (dims lane*E .. lane*E+E−1), alterados no lugar
 * @param peso peso Gemma [D] (aplicado como 1+w)
 * @param frequencias [ROTARY/2]
 * @param posicao posição do RoPE
 * @return void
 * @throws Nenhuma.
 * @llmdoc Igual a operacoes.norm(gemma=True) seguido de operacoes.rope: metades [0,32) e [32,64), a parceira da
 *     dim i está 32/E lanes adiante (trocar_xor, DPP row_xmask). cos/sin em FP32 sobre posição·frequência arredondada em FP32.
 *     O texto de sempre do persistente (sem M-RoPE: o decode gira pela posição escalar do slot).
 */
template <int E>
__device__ __forceinline__ void normar_rope(float* v, const float* peso, const float* frequencias, int posicao) {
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
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const float outro = trocar_xor<PARCEIRA>(v[e]);
        if (lane < LANES_ROT) {
            const int dim = lane * E + e;
            const int i = dim & (ROTARY / 2 - 1);
            const float ang = float(posicao) * frequencias[i];
            const float c = cosf(ang), sn = sinf(ang);
            v[e] = dim < ROTARY / 2 ? v[e] * c - outro * sn : v[e] * c + outro * sn;
        }
    }
}
#endif  // MK395_MOTOR_DLL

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
 * Preparação da QSA de um item numa wave: 33 itens por linha M (24 Q, 2 K, 2 V, 4 IQ, 1 raw + compressão). Na DLL
 * é a preparação numérica com representação Q/K selecionada na compilação (preparar_item_QSA_representacao); no
 * persistente é a própria qsa_preparar_item.
 *
 * @tparam PROJECAO_QSA_BLOCADA só na DLL: verdadeiro somente para a preparação privada do prefill.
 * @tparam ANGULOS_POR_ONDA só na DLL: repassado a normar_rope (verdadeiro só na preparação agrupada do prefill, onda
 *     inteira ativa).
 * @param p parâmetros (ver ParamPreparar)
 * @param item item de preparação, entre 0 e 32.
 * @param m linha de ativação (na DLL, token lógico local do bloco completo).
 * @return void
 * @throws Não lança; o executor admite bancos e representação antes do lançamento.
 * @llmdoc Uma wave por (item, m). Na DLL, a especialização privada somente recompõe os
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
 *     compressão seguem o comprimento. Na DLL, com rope_por_slot (prompt multimodal), as três posições T, H e W vêm
 *     do slot posição + deslocamento_rope (e as da comprimida, do slot do primeiro token do grupo, + deslocamento),
 *     pelo M-RoPE intercalado (normar_rope_slot); sem ele, o RoPE 1D de sempre.
 */
#if defined(MK395_MOTOR_DLL)
template <bool PROJECAO_QSA_BLOCADA, bool ANGULOS_POR_ONDA = false>
__device__ __forceinline__ void preparar_item_QSA_representacao(const ParamPreparar& p, int item, int m) {
    if (item < 0 || item >= CAB_Q + 2 * CAB_KV + CAB_IDX + 1) return;
#else   // persistente (hsaco)
__device__ __forceinline__ void qsa_preparar_item(const ParamPreparar& p, int item, int m) {
#endif  // MK395_MOTOR_DLL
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
#if defined(MK395_MOTOR_DLL)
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
#endif  // MK395_MOTOR_DLL
#pragma unroll
#if defined(MK395_MOTOR_DLL)
            for (int e = 0; e < 8; ++e) v[e] = origem[lane * 8 + e];
        }
#else   // persistente (hsaco)
        for (int e = 0; e < 8; ++e) v[e] = origem[lane * 8 + e];
#endif  // MK395_MOTOR_DLL
        if (item < CAB_Q + CAB_KV)
#if defined(MK395_MOTOR_DLL)
            normar_rope_slot<8, ANGULOS_POR_ONDA>(v, item < CAB_Q ? p.w_qnorm : p.w_knorm, p, pos_rope);
#else   // persistente (hsaco)
            normar_rope<8>(v, item < CAB_Q ? p.w_qnorm : p.w_knorm, p.frequencias, pos_rope);
#endif  // MK395_MOTOR_DLL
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
#if defined(MK395_MOTOR_DLL)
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
#endif  // MK395_MOTOR_DLL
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
#if defined(MK395_MOTOR_DLL)
        normar_rope_slot<4, ANGULOS_POR_ONDA>(v, p.w_iqnorm, p, pos_rope);
#else   // persistente (hsaco)
        normar_rope<4>(v, p.w_iqnorm, p.frequencias, pos_rope);
#endif  // MK395_MOTOR_DLL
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
#if defined(MK395_MOTOR_DLL)
            normar_rope_slot<4, ANGULOS_POR_ONDA>(soma, p.w_iknorm, p, pos_rope - COMPRESSAO + 1);
#else   // persistente (hsaco)
            normar_rope<4>(soma, p.w_iknorm, p.frequencias, pos_rope - COMPRESSAO + 1);
#endif  // MK395_MOTOR_DLL
            const int grupo = tamanho / COMPRESSAO - 1;
            const int pag = tabela[(grupo * COMPRESSAO) / PAGINA];
            const int off = ((grupo * COMPRESSAO) % PAGINA) / COMPRESSAO;
            uint16_t* comp = p.cache_comp + (size_t(pag) * (PAGINA / COMPRESSAO) + off) * DIM_IDX + lane * 4;
#pragma unroll
            for (int e = 0; e < 4; ++e) comp[e] = f32_para_bf16(soma[e]);
        }
    }
}

#if defined(MK395_MOTOR_DLL)
/**
 * Prepara um item QSA da entrada linear original (só na DLL; no persistente, qsa_preparar_item é a função acima).
 * @param p parâmetros compartilhados originais, sem campo de representação.
 * @param item item entre 0 e 32.
 * @param m token lógico da chamada original.
 * @return void
 * @throws Não lança; os chamadores preservam as pré-condições originais.
 * @llmdoc Entrada compatível com os chamadores existentes, inclusive persistentes:
 *   seleciona na compilação o laço linear literal, sem consulta de representação.
 */
__device__ __forceinline__ void qsa_preparar_item(const ParamPreparar& p, int item, int m) {
    preparar_item_QSA_representacao<false>(p, item, m);
}

#endif  // MK395_MOTOR_DLL
/**
 * Preparação da QSA, kernel isolado da F3: o bloco (item, m) de 32 threads chama qsa_preparar_item.
 *
 * @param p parâmetros (ver ParamPreparar)
 * @return void
 * @llmdoc Grid (33, M) × 32. O kernel persistente (INTEG) distribui os mesmos (item, m) pelas 4 waves do CTA.
 */
static __global__ void __launch_bounds__(32, 1) qsa_preparar(const ParamPreparar p) {
    carimbar_inicio(p.carimbos);
    qsa_preparar_item(p, blockIdx.x, blockIdx.y);
    carimbar_fim(p.carimbos);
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
    uint64_t* carimbos;
};

/**
 * Pontuação do indexer: escore[g] = Σ_h ReLU(IQ_h · comprimida_g), uma thread por grupo.
 *
 * @param p parâmetros (ver ParamIndexador)
 * @return void
 * @llmdoc Grid (⌈grupos_max/256⌉, M) × 256. Só roda quando grupos > 512 (abaixo disso a seleção pega tudo); IQ em
 *     LDS lido por broadcast; cada thread lê os 256 B da sua comprimida em uint4.
 */
static __global__ void __launch_bounds__(256, 1) qsa_indexador_escores(const ParamIndexador p);

#if defined(MK395_MOTOR_DLL)
/**
 * Calcula o escore do indexador de um grupo válido numa thread (só na DLL).
 * @param p tabela de páginas e cache comprimido do indexador
 * @param iq IQ da linha em LDS [4][128] FP32
 * @param linha linha de ativação na janela
 * @param grupo índice de grupo completo nessa linha
 * @return float Σ_h ReLU(IQ_h · comprimida_grupo) em FP32
 * @throws Não lança; o chamador delimita os grupos completos.
 * @llmdoc A ordem das 128 FMA de cada cabeça e a soma final das quatro cabeças são comuns à
 *     publicação dos escores em memória global e à produção de chaves em LDS.
 */
__device__ __forceinline__ float calcular_escore_grupo(const ParamIndexador& p, const float* iq, int linha, int grupo) {
    const int* tabela = p.tabela + linha * p.passo_tabela;
    const int pagina = tabela[(grupo * COMPRESSAO) / PAGINA];
    const int deslocamento = ((grupo * COMPRESSAO) % PAGINA) / COMPRESSAO;
    const uint4* comprimida = reinterpret_cast<const uint4*>(p.cache_comp +
        (size_t(pagina) * (PAGINA / COMPRESSAO) + deslocamento) * DIM_IDX);
    float produtos[CAB_IDX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int c = 0; c < DIM_IDX / 8; ++c) {
        float k[8];
        bf16x8_para_f32(comprimida[c], k);
#pragma unroll
        for (int h = 0; h < CAB_IDX; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e) produtos[h] = fmaf(iq[h * DIM_IDX + c * 8 + e], k[e], produtos[h]);
    }
    float soma = 0.0f;
#pragma unroll
    for (int h = 0; h < CAB_IDX; ++h) soma += fmaxf(produtos[h], 0.0f);
    return soma;
}

/**
 * Calcula o escore do indexador de um grupo lendo IQ da LDS em quádruplas alinhadas a 16 B (só na DLL).
 * @param p tabela de páginas e cache comprimido do indexador
 * @param iq IQ da linha em LDS [4][128] FP32, alinhado a 16 B
 * @param linha linha de ativação na janela
 * @param grupo índice de grupo completo nessa linha
 * @return float Σ_h ReLU(IQ_h · comprimida_grupo) em FP32, os mesmos bits de calcular_escore_grupo
 * @throws Não lança; o chamador delimita os grupos completos e garante o alinhamento de iq.
 * @llmdoc Mesmas FMA, na mesma ordem, de calcular_escore_grupo: por c e h, fmaf(iq[h·128 + 8c + e], k[e],
 *     produtos[h]) para e = 0..7, e depois a soma das quatro ReLU. Só a leitura de IQ muda: duas float4 por
 *     (h, c), que viram ds_load_b128 com deslocamento imediato de 16 bits a partir de uma base só. Na leitura
 *     escalar, o compilador junta pares em ds_load_2addr_b32, cujo deslocamento de 8 bits (em palavras) não
 *     alcança o IQ depois das chaves (8 KiB), e monta um VGPR de endereço por par (s_add + v_mov): 64 por volta do
 *     laço de escores. Texto da pontuar r3 (VARREDURA-VIVOS-TODOS-KERNELS-20261122), cujo focal deu 0 palavras
 *     diferentes. Só a seleção com IQ_ALINHADO = true a usa.
 */
__device__ __forceinline__ float calcular_escore_grupo_IQ_alinhado(const ParamIndexador& p, const float* iq,
                                                                   int linha, int grupo) {
    const int* tabela = p.tabela + linha * p.passo_tabela;
    const int pagina = tabela[(grupo * COMPRESSAO) / PAGINA];
    const int deslocamento = ((grupo * COMPRESSAO) % PAGINA) / COMPRESSAO;
    const uint4* comprimida = reinterpret_cast<const uint4*>(p.cache_comp +
        (size_t(pagina) * (PAGINA / COMPRESSAO) + deslocamento) * DIM_IDX);
    const float4* iqQuadruplas = reinterpret_cast<const float4*>(iq);
    float produtos[CAB_IDX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int c = 0; c < DIM_IDX / 8; ++c) {
        float k[8];
        bf16x8_para_f32(comprimida[c], k);
#pragma unroll
        for (int h = 0; h < CAB_IDX; ++h) {
            const float4 baixo = iqQuadruplas[(h * DIM_IDX + c * 8) / 4];
            const float4 alto = iqQuadruplas[(h * DIM_IDX + c * 8) / 4 + 1];
            const float q[8] = {baixo.x, baixo.y, baixo.z, baixo.w, alto.x, alto.y, alto.z, alto.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) produtos[h] = fmaf(q[e], k[e], produtos[h]);
        }
    }
    float soma = 0.0f;
#pragma unroll
    for (int h = 0; h < CAB_IDX; ++h) soma += fmaxf(produtos[h], 0.0f);
    return soma;
}

#endif  // MK395_MOTOR_DLL
/**
 * Escore do indexer de um grupo, numa thread: Σ_h ReLU(IQ_h · comprimida_g), publicado em memória global.
 *
 * @param p parâmetros (ver ParamIndexador)
 * @param iq IQ da linha m em LDS [4][128] FP32
 * @param m linha de ativação
 * @param grupos grupos completos da linha ((comprimento + 1) / 4)
 * @param g grupo
 * @return void
 * @throws Não lança; o chamador admite os intervalos da linha.
 * @llmdoc Só grava com grupos > 512 e g < grupos (abaixo disso a seleção pega tudo). O kernel isolado (256 threads)
 *     e o persistente (128 threads, INTEG) chamam esta mesma função por grupo. Na DLL a conta vem de
 *     calcular_escore_grupo; no persistente ela fica no corpo, com as mesmas FMA na mesma ordem.
 */
__device__ __forceinline__ void qsa_escore_grupo(const ParamIndexador& p, const float* iq, int m, int grupos, int g) {
#if defined(MK395_MOTOR_DLL)
    if (grupos > GRUPOS_ORCAMENTO && g < grupos)
        p.escores[size_t(m) * p.grupos_max + g] = calcular_escore_grupo(p, iq, m, g);
#else   // persistente (hsaco)
    if (grupos > GRUPOS_ORCAMENTO && g < grupos) {
        const int* tabela = p.tabela + m * p.passo_tabela;
        const int pag = tabela[(g * COMPRESSAO) / PAGINA];
        const int off = ((g * COMPRESSAO) % PAGINA) / COMPRESSAO;
        const uint4* comp = reinterpret_cast<const uint4*>(p.cache_comp + (size_t(pag) * (PAGINA / COMPRESSAO) + off) * DIM_IDX);
        float dot[CAB_IDX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int c = 0; c < DIM_IDX / 8; ++c) {
            float k[8];
            bf16x8_para_f32(comp[c], k);
#pragma unroll
            for (int h = 0; h < CAB_IDX; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) dot[h] = fmaf(iq[h * DIM_IDX + c * 8 + e], k[e], dot[h]);
        }
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < CAB_IDX; ++h) s += fmaxf(dot[h], 0.0f);
        p.escores[size_t(m) * p.grupos_max + g] = s;
    }
#endif  // MK395_MOTOR_DLL
}

static __global__ void __launch_bounds__(256, 1) qsa_indexador_escores(const ParamIndexador p) {
    carimbar_inicio(p.carimbos);
    __shared__ float iq[CAB_IDX * DIM_IDX];
    const int m = blockIdx.y;
    const int grupos = (p.comprimentos[m] + 1) / COMPRESSAO;
    for (int i = threadIdx.x; i < CAB_IDX * DIM_IDX; i += blockDim.x) iq[i] = p.iq[size_t(m) * CAB_IDX * DIM_IDX + i];
    __syncthreads();
    qsa_escore_grupo(p, iq, m, grupos, blockIdx.x * blockDim.x + threadIdx.x);
    carimbar_fim(p.carimbos);
}

/**
 * Chave inteira com a mesma ordem do FP32 (zeros de sinais opostos iguais).
 *
 * @param valor escore FP32
 * @return chave uint32 crescente com o valor
 * @llmdoc Mesma chave do qsa_chave_escore do core gfx942.
 */
__device__ __forceinline__ uint32_t chave_escore(float valor) {
    uint32_t bits = __float_as_uint(valor);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

/**
 * Soma de prefixo exclusiva no bloco de ONDAS waves (1024 threads no padrão; no persistente, sempre 32 waves).
 *
 * @tparam ONDAS só na DLL: waves do CTA, de 1 a 32 (blockDim.x = 32·ONDAS)
 * @param v parcela da thread
 * @param lds 33 inteiros de LDS de trabalho
 * @param total saída: soma do bloco
 * @return Σ das threads anteriores
 * @llmdoc Prefixo por wave e prefixo das somas de wave na wave 0. Com ONDAS = 32 o texto é o de sempre; com menos
 *   ondas as lanes l ≥ ONDAS da wave 0 entram com 0, então lds[32] continua sendo a soma do bloco e lds[w] o prefixo
 *   exclusivo da wave w. Só inteiros: o resultado não depende de ONDAS.
 */
#if defined(MK395_MOTOR_DLL)
template <int ONDAS = 32>
#endif  // MK395_MOTOR_DLL
__device__ __forceinline__ int prefixo_bloco(int v, int* lds, int& total) {
#if defined(MK395_MOTOR_DLL)
    static_assert(ONDAS >= 1 && ONDAS <= 32, "prefixo_bloco covers 1 to 32 waves");
#endif  // MK395_MOTOR_DLL
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int inc = prefixo_wave32(v);
    if (lane == 31) lds[wave] = inc;
    __syncthreads();
    if (wave == 0) {
#if defined(MK395_MOTOR_DLL)
        int s;
        if constexpr (ONDAS == 32) s = lds[lane];
        else s = lane < ONDAS ? lds[lane] : 0;
#else   // persistente (hsaco)
        const int s = lds[lane];
#endif  // MK395_MOTOR_DLL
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

#if defined(MK395_MOTOR_DLL)
/** @llmdoc Scratch LDS da seleção radix, além da matriz de chaves da linha. */
struct TrabalhoSelecaoQSA {
    int hist[256];
    int trabalho[33];
    uint32_t prefixo, mascara;
    int restante;
};

/**
 * Prepara as chaves do indexador e seleciona os grupos de uma linha (só na DLL; no persistente, o mesmo corpo é o
 * do kernel qsa_selecionar, sem PONTUAR nem ONDAS).
 * @tparam PONTUAR calcula os escores do grupo no mesmo CTA, sem publicá-los em memória global
 * @tparam ONDAS waves do CTA (blockDim.x = 32·ONDAS, de 8 a 32); só chega às somas de prefixo do bloco
 * @tparam IQ_ALINHADO só com PONTUAR: lê IQ em float4 (calcular_escore_grupo_IQ_alinhado); iq alinhado a 16 B
 * @param p parâmetros do indexador e destino dos IDs e da contagem
 * @param chaves chaves em LDS, com pelo menos um elemento por grupo completo da linha
 * @param area trabalho do radix em LDS
 * @param iq cópia de IQ em LDS (apenas com PONTUAR; nulo na rota separada)
 * @return void
 * @throws Não lança; o chamador admite a grade e os limites de LDS.
 * @llmdoc CTA de 1024 threads, blockIdx.x é a linha. Com até 512 grupos, emite todos os tokens e não toca IQ
 *     nem chaves. Caso contrário, cada chave é obtida dos bits do mesmo escore F32; o escore fundido já é
 *     F32 antes de reinterpretar seus bits, tal como após a gravação F32 da rota separada. A barreira após
 *     produzir as chaves publica apenas LDS do CTA dono da linha. O radix faz quatro passadas de 8 bits,
 *     desempata pelo menor grupo, publica em ordem de posição e acrescenta a mesma cauda causal.
 *     Com ONDAS < 32 (CTA menor, mais linhas residentes por WGP) cada thread cobre mais grupos nos laços de passo
 *     blockDim.x e um trecho contíguo maior na publicação; os escores são os mesmos por grupo, a chave de cada grupo
 *     é a mesma, e o limiar, o número de iguais tomados e a ordem de publicação só dependem das chaves e dos
 *     índices, então ids e contagem saem iguais aos do CTA de 1024 threads.
 */
template <bool PONTUAR, int ONDAS = 32, bool IQ_ALINHADO = false>
__device__ __forceinline__ void selecionar_QSA_linha(const ParamIndexador& p, uint32_t* chaves,
                                                     TrabalhoSelecaoQSA& area, float* iq) {
    static_assert(ONDAS >= 8 && ONDAS <= 32, "the 256-bucket histogram is zeroed by 256 CTA threads");
    static_assert(PONTUAR || !IQ_ALINHADO, "Aligned IQ only exists in fused scoring");
    auto& [hist, trabalho, prefixo_s, mascara_s, restante_s] = area;
#else   // persistente (hsaco)
/**
 * Seleção do indexer: top-512 grupos por radix de 8 bits (desempate pelo menor id), em ordem de posição, mais a
 * cauda incompleta; com grupos ≤ 512 pega todos.
 *
 * @param p parâmetros (ver ParamIndexador)
 * @return void
 * @llmdoc Grid (M) × 1024. Igual a operacoes.escolher_tokens: argsort estável decrescente (empate pelo menor
 *     índice), os escolhidos reordenados por posição e expandidos em 4 tokens, depois a cauda. Quatro passadas de
 *     histograma de 256 baldes em LDS fixam a chave do 512º; o empate é resolvido pelo prefixo dos iguais na
 *     ordem dos índices, e a compactação dos marcados sai em ordem crescente. Até GRUPOS_SELECAO_MAX grupos.
 */
static __global__ void __launch_bounds__(1024, 1) qsa_selecionar(const ParamIndexador p) {
    carimbar_inicio(p.carimbos);
    __shared__ uint32_t chaves[GRUPOS_SELECAO_MAX];
    __shared__ int hist[256];
    __shared__ int trabalho[33];
    __shared__ uint32_t prefixo_s, mascara_s;
    __shared__ int restante_s;
#endif  // MK395_MOTOR_DLL
    const int m = blockIdx.x;
    const int tamanho = p.comprimentos[m] + 1;
    const int grupos = tamanho / COMPRESSAO;
    int* ids = p.ids + size_t(m) * TOKENS_MAX;
    const int t = threadIdx.x;
    const int cauda = tamanho - grupos * COMPRESSAO;
    if (grupos <= GRUPOS_ORCAMENTO) {
        for (int i = t; i < grupos * COMPRESSAO + cauda; i += blockDim.x) ids[i] = i;
        if (t == 0) p.contagem[m] = tamanho;
    } else {
#if defined(MK395_MOTOR_DLL)
        if constexpr (PONTUAR) {
            for (int i = t; i < CAB_IDX * DIM_IDX; i += blockDim.x)
                iq[i] = p.iq[size_t(m) * CAB_IDX * DIM_IDX + i];
            __syncthreads();
            for (int i = t; i < grupos; i += blockDim.x) {
                if constexpr (IQ_ALINHADO) chaves[i] = chave_escore(calcular_escore_grupo_IQ_alinhado(p, iq, m, i));
                else chaves[i] = chave_escore(calcular_escore_grupo(p, iq, m, i));
            }
        } else {
            const float* escores = p.escores + size_t(m) * p.grupos_max;
            for (int i = t; i < grupos; i += blockDim.x) chaves[i] = chave_escore(escores[i]);
        }
#else   // persistente (hsaco)
        const float* escores = p.escores + size_t(m) * p.grupos_max;
        for (int i = t; i < grupos; i += blockDim.x) chaves[i] = chave_escore(escores[i]);
#endif  // MK395_MOTOR_DLL
        if (t == 0) { prefixo_s = 0; mascara_s = 0; restante_s = GRUPOS_ORCAMENTO; }
        __syncthreads();
        for (int desloc = 24; desloc >= 0; desloc -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
            const uint32_t prefixo = prefixo_s, mascara = mascara_s;
            for (int i = t; i < grupos; i += blockDim.x) {
                const uint32_t c = chaves[i];
                if ((c & mascara) == prefixo) atomicAdd(&hist[(c >> desloc) & 255], 1);
            }
            __syncthreads();
            if (t < 32) {
                // lane l cobre os baldes 255−8l .. 248−8l (do maior para o menor)
                int s = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += hist[255 - 8 * t - j];
                const int inc = prefixo_wave32(s);
                const int exc = inc - s;
                const int k = restante_s;
                if (exc < k && k <= inc) {
                    int acum = exc;
                    for (int j = 0; j < 8; ++j) {
                        const int b = 255 - 8 * t - j;
                        if (acum + hist[b] >= k) {
                            prefixo_s = prefixo | (uint32_t(b) << desloc);
                            mascara_s = mascara | (255u << desloc);
                            restante_s = k - acum;
                            break;
                        }
                        acum += hist[b];
                    }
                }
            }
            __syncthreads();
        }
        const uint32_t limiar = prefixo_s;
        const int iguais_tomar = restante_s;
        // cada thread cuida de um trecho contíguo de grupos, para o prefixo seguir a ordem dos índices
        const int por_thread = (grupos + blockDim.x - 1) / blockDim.x;
        const int ini = min(grupos, t * por_thread), fim = min(grupos, ini + por_thread);
        int iguais = 0;
        for (int i = ini; i < fim; ++i) iguais += chaves[i] == limiar;
        int total;
#if defined(MK395_MOTOR_DLL)
        int rank_igual = prefixo_bloco<ONDAS>(iguais, trabalho, total);
#else   // persistente (hsaco)
        int rank_igual = prefixo_bloco(iguais, trabalho, total);
#endif  // MK395_MOTOR_DLL
        int marcados = 0;
        for (int i = ini; i < fim; ++i) {
            const uint32_t c = chaves[i];
            marcados += c > limiar || (c == limiar && rank_igual++ < iguais_tomar);
        }
        int escolhidos;
#if defined(MK395_MOTOR_DLL)
        int pos = prefixo_bloco<ONDAS>(marcados, trabalho, escolhidos);
        rank_igual = prefixo_bloco<ONDAS>(iguais, trabalho, total);
#else   // persistente (hsaco)
        int pos = prefixo_bloco(marcados, trabalho, escolhidos);
        rank_igual = prefixo_bloco(iguais, trabalho, total);
#endif  // MK395_MOTOR_DLL
        for (int i = ini; i < fim; ++i) {
            const uint32_t c = chaves[i];
            if (c > limiar || (c == limiar && rank_igual++ < iguais_tomar)) {
#pragma unroll
                for (int j = 0; j < COMPRESSAO; ++j) ids[pos * COMPRESSAO + j] = i * COMPRESSAO + j;
                ++pos;
            }
        }
        for (int i = t; i < cauda; i += blockDim.x) ids[escolhidos * COMPRESSAO + i] = grupos * COMPRESSAO + i;
        if (t == 0) p.contagem[m] = escolhidos * COMPRESSAO + cauda;
    }
#if defined(MK395_MOTOR_DLL)
}

/**
 * Lê escores globais e seleciona o top-512 grupos por linha.
 * @param p parâmetros do indexador
 * @return void
 * @throws Não lança; o chamador admite a forma e as capacidades da seleção.
 * @llmdoc Grade (M) × 1024; contrato original da seleção separada, com até GRUPOS_SELECAO_MAX grupos.
 */
static __global__ void __launch_bounds__(1024, 1) qsa_selecionar(const ParamIndexador p) {
    carimbar_inicio(p.carimbos);
    __shared__ uint32_t chaves[GRUPOS_SELECAO_MAX];
    __shared__ TrabalhoSelecaoQSA area;
    selecionar_QSA_linha<false>(p, chaves, area, nullptr);
#endif  // MK395_MOTOR_DLL
    carimbar_fim(p.carimbos);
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
    uint64_t* carimbos;
#if defined(MK395_MOTOR_DLL)
    /// Só na DLL: escalas FP32 [páginas][16][CAB_KV] de k_cache e v_cache quando `kv_cache=fp8` está ativo;
    /// nulos no modo padrão BF16 (δ = 0).
    const float* escala_k = nullptr;
    const float* escala_v = nullptr;
#endif  // MK395_MOTOR_DLL
};

/**
 * Atenção parcial: uma wave por (parte, cabeça KV, linha M), softmax online sobre os tiles de 16 tokens da parte;
 * ONDAS_ATENCAO partes por bloco dividem a cópia do Q em LDS. Grid (⌈partes/4⌉, 2, M) × 128.
 *
 * @param p parâmetros (ver ParamAtencao)
 * @return void
 * @llmdoc S^T = K·Q^T por WMMA BF16 16x16x16 (A = 16 tokens × 16 dims do K, lanes 16–31 replicam as 0–15; B = as
 *     12 cabeças Q da cabeça KV, 4 colunas zeradas), 16 WMMAs por tile. O acumulador deixa na lane l a cabeça
 *     l%16 e os tokens 2v + l/16: máximo e soma do softmax saem de 8 valores locais e um permlanex16. O PV é VALU:
 *     a lane l acumula as dims 8l..8l+7 das 12 cabeças (96 FP32) e lê cada probabilidade por broadcast de LDS
 *     (o tile de P passa por 1 KB de LDS; no persistente, o endereço da linha de V do token t vem da lane t por
 *     readlane; na DLL, os endereços dos 16 tokens também passam pela LDS). Logits em base 2 (escala log2(e)/16). Parte sem tile grava máximo −inf e denominador 0.
 */
static __global__ void __launch_bounds__(32 * ONDAS_ATENCAO, 1) qsa_atencao_parcial(const ParamAtencao p);

/**
 * Cópia das 12 cabeças Q de (m, g) para a LDS [16][256] BF16 (4 linhas zeradas), por todas as threads do bloco.
 *
 * @param p parâmetros (ver ParamAtencao)
 * @param q_lds destino em LDS, alinhado a 16 B
 * @param g cabeça KV
 * @param m linha de ativação
 * @return void
 * @llmdoc Sem barreira: o chamador sincroniza antes e depois. No persistente, em lotes de 4 pedaços de 16 B por
 *     thread (com 128 threads, o Q inteiro num lote): as cargas do lote saem juntas e só depois vêm as gravações na
 *     LDS, uma ida à memória por lote em vez de uma por pedaço; os mesmos valores nos mesmos endereços. Na DLL, um
 *     pedaço por volta.
 */
__device__ __forceinline__ void qsa_atencao_copiar_q(const ParamAtencao& p, uint16_t (*q_lds)[DIM], int g, int m) {
#if !defined(MK395_MOTOR_DLL)
    constexpr int PEDACOS = TILE * DIM / 8, LOTE = 4;
#endif  // !MK395_MOTOR_DLL
    const uint4* origem = reinterpret_cast<const uint4*>(p.q + (size_t(m) * CAB_Q + g * Q_POR_KV) * DIM);
    uint4* destino = reinterpret_cast<uint4*>(&q_lds[0][0]);
#if defined(MK395_MOTOR_DLL)
    for (int i = threadIdx.x; i < TILE * DIM / 8; i += blockDim.x)
        destino[i] = i < Q_POR_KV * DIM / 8 ? origem[i] : make_uint4(0, 0, 0, 0);
#else   // persistente (hsaco)
    const int passo = int(blockDim.x);
    for (int i0 = int(threadIdx.x); i0 < PEDACOS; i0 += LOTE * passo) {
        uint4 pedaco[LOTE];
#pragma unroll
        for (int k = 0; k < LOTE; ++k) {
            const int i = i0 + k * passo;
            pedaco[k] = i < Q_POR_KV * DIM / 8 ? origem[i] : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int k = 0; k < LOTE; ++k)
            if (i0 + k * passo < PEDACOS) destino[i0 + k * passo] = pedaco[k];
    }
#endif  // MK395_MOTOR_DLL
}

/**
 * Atenção parcial de uma parte numa wave: softmax online sobre os tiles de 16 tokens da parte e gravação das
 * parciais (O, máximo em log2, denominador).
 *
 * @param p parâmetros (ver ParamAtencao)
 * @param q_lds Q de (m, g) já copiado (qsa_atencao_copiar_q)
 * @param p_lds [16][16] FP32 de LDS própria da wave
 * @param base_lds só na DLL: [16] int de LDS própria da wave
 * @param parte parte (≥ p.partes: só a cópia, sem gravação)
 * @param g cabeça KV
 * @param m linha de ativação
 * @return void
 * @llmdoc O kernel isolado (4 waves, uma parte por wave) e o persistente (INTEG, as partes de uma faixa para um bloco
 *     de linhas) chamam esta mesma função. No persistente, idas à memória por tile: ids, tabela, K (4 lotes de 4
 *     passos) e as 16 linhas de V juntas, pedidas durante o softmax (antes eram 8 idas, uma por par de tokens do PV);
 *     a conta (WMMA na ordem dc, softmax, fmaf do PV token a token e cabeça a cabeça) é a mesma de antes, só os
 *     pedidos de carga mudaram de lugar. Na DLL, a linha de V de cada token é lida no laço do PV.
 */
__device__ __forceinline__ void qsa_atencao_onda(const ParamAtencao& p, uint16_t (*q_lds)[DIM], float (*p_lds)[TILE],
#if defined(MK395_MOTOR_DLL)
                                                 int* base_lds, int parte, int g, int m) {
#else   // persistente (hsaco)
                                                 int parte, int g, int m) {
#endif  // MK395_MOTOR_DLL
    const int lane = threadIdx.x & 31;
    const int T = p.contagem[m];
    const int tiles = (T + TILE - 1) / TILE;
    const int tile_ini = parte * p.tiles_por_parte;
    const int tile_fim = parte < p.partes ? min(tiles, tile_ini + p.tiles_por_parte) : tile_ini;
    const int* tabela = p.tabela + m * p.passo_tabela;
    const int* ids = p.ids + size_t(m) * TOKENS_MAX;
    constexpr float escala = 1.4426950408889634f / 16.0f;
    float m_run = -INFINITY, l_run = 0.0f;
    float o[Q_POR_KV][8];
#pragma unroll
    for (int h = 0; h < Q_POR_KV; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[h][j] = 0.0f;
    const int linha = lane & 15, metade = lane >> 4;
    for (int tile = tile_ini; tile < tile_fim; ++tile) {
        const int i_tok = tile * TILE + linha;
        const int tok = ids[i_tok < T ? i_tok : 0];
        const int sf = slot_fisico(tabela, tok);
        const uint4* krow = reinterpret_cast<const uint4*>(p.cache_k + (size_t(sf) * CAB_KV + g) * DIM);
        const uint4* qrow = reinterpret_cast<const uint4*>(&q_lds[linha][0]);
        v8f s = {};
#pragma unroll 4
        for (int dc = 0; dc < DIM / 16; ++dc) {
            union { uint4 u[2]; v16s v; } a, b;
            a.u[0] = krow[2 * dc];
            a.u[1] = krow[2 * dc + 1];
            b.u[0] = qrow[2 * dc];
            b.u[1] = qrow[2 * dc + 1];
            s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
        }
        float pv[8];
        float mloc = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const bool valido = tile * TILE + 2 * v + metade < T;
            pv[v] = valido ? s[v] * escala : -INFINITY;
            mloc = fmaxf(mloc, pv[v]);
        }
        mloc = fmaxf(mloc, outra_linha16(mloc));
        const float m_novo = fmaxf(m_run, mloc);
        const float alfa = exp2f(m_run - m_novo);
        float soma = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            pv[v] = exp2f(pv[v] - m_novo);
            soma += pv[v];
        }
#if !defined(MK395_MOTOR_DLL)
        // as 16 linhas de V do tile saem juntas, antes do resto do softmax (uma ida à memória por tile em vez de uma
        // por par de tokens): a lane l lê os 16 B l da linha do token t, cujo slot físico é o sf da lane t (o mesmo nas
        // duas metades); antes do QK não cabem (o persistente passava a gastar scratch)
        uint4 vv[TILE];
#pragma unroll
        for (int t = 0; t < TILE; ++t)
            vv[t] = reinterpret_cast<const uint4*>(
                p.cache_v + (size_t(__builtin_amdgcn_readlane(sf, t)) * CAB_KV + g) * DIM)[lane];
#endif  // !MK395_MOTOR_DLL
        soma += outra_linha16(soma);
        l_run = l_run * alfa + soma;
        m_run = m_novo;
#pragma unroll
        for (int h = 0; h < Q_POR_KV; ++h) {
            const float a_h = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(alfa), h));
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] *= a_h;
        }
        // probabilidades do tile em LDS: o laço de tokens lê cada uma por broadcast (com v_readlane o PV estourava os
        // VGPRs). No persistente as linhas de V já estão em registrador, então o laço é desenrolado inteiro; na DLL
        // os endereços também vão à LDS e o laço não precisa ser desenrolado inteiro
#pragma unroll
        for (int v = 0; v < 8; ++v) p_lds[2 * v + metade][linha] = pv[v];
#if defined(MK395_MOTOR_DLL)
        if (metade == 0) base_lds[linha] = sf;
#endif  // MK395_MOTOR_DLL
        sincronizar_onda_lds();
#if defined(MK395_MOTOR_DLL)
#pragma unroll 2
#else   // persistente (hsaco)
#pragma unroll
#endif  // MK395_MOTOR_DLL
        for (int t = 0; t < TILE; ++t) {
#if defined(MK395_MOTOR_DLL)
            const uint4 vv = reinterpret_cast<const uint4*>(
                p.cache_v + (size_t(base_lds[t]) * CAB_KV + g) * DIM)[lane];
#endif  // MK395_MOTOR_DLL
            float vf[8];
#if defined(MK395_MOTOR_DLL)
            bf16x8_para_f32(vv, vf);
#else   // persistente (hsaco)
            bf16x8_para_f32(vv[t], vf);
#endif  // MK395_MOTOR_DLL
#pragma unroll
            for (int h = 0; h < Q_POR_KV; ++h) {
                const float ph = p_lds[t][h];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[h][j] = fmaf(ph, vf[j], o[h][j]);
            }
        }
        sincronizar_onda_lds();
    }
    if (parte < p.partes) {
    const size_t base_parte = (size_t(m) * CAB_KV + g) * p.partes + parte;
    float4* destino = reinterpret_cast<float4*>(p.parc_o + base_parte * Q_POR_KV * DIM);
#pragma unroll
    for (int h = 0; h < Q_POR_KV; ++h) {
        destino[(h * DIM + lane * 8) / 4] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        destino[(h * DIM + lane * 8) / 4 + 1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
    }
    if (lane < Q_POR_KV) {
        p.parc_ml[(base_parte * Q_POR_KV + lane) * 2] = m_run;
        p.parc_ml[(base_parte * Q_POR_KV + lane) * 2 + 1] = l_run;
    }
    }
}

static __global__ void __launch_bounds__(32 * ONDAS_ATENCAO, 1) qsa_atencao_parcial(const ParamAtencao p) {
    carimbar_inicio(p.carimbos);
    __shared__ __attribute__((aligned(16))) uint16_t q_lds[TILE][DIM];
    __shared__ __attribute__((aligned(16))) float p_lds_bloco[ONDAS_ATENCAO][TILE][TILE];
#if defined(MK395_MOTOR_DLL)
    __shared__ int base_lds_bloco[ONDAS_ATENCAO][TILE];
#endif  // MK395_MOTOR_DLL
    const int onda = threadIdx.x >> 5;
    qsa_atencao_copiar_q(p, q_lds, blockIdx.y, blockIdx.z);
    __syncthreads();
#if defined(MK395_MOTOR_DLL)
    qsa_atencao_onda(p, q_lds, p_lds_bloco[onda], base_lds_bloco[onda], blockIdx.x * ONDAS_ATENCAO + onda, blockIdx.y,
                     blockIdx.z);
#else   // persistente (hsaco)
    qsa_atencao_onda(p, q_lds, p_lds_bloco[onda], blockIdx.x * ONDAS_ATENCAO + onda, blockIdx.y, blockIdx.z);
#endif  // MK395_MOTOR_DLL
    carimbar_fim(p.carimbos);
}

/**
 * Combinação das parciais da atenção e sigmoid do gate de uma cabeça: y[m][h·256+d] em BF16, entrada do o_proj.
 *
 * @tparam NT threads reais que fazem a cabeça (256 no isolado; 128 ou 32, uma wave por par, no persistente, INTEG):
 *     cada uma faz as dims t + NT·j
 * @param p parâmetros (ver ParamAtencao)
 * @param peso_s LDS [256] FP32
 * @param den_waves LDS [8] FP32
 * @param h cabeça Q
 * @param m linha de ativação
 * @param t índice da thread entre as NT (0..NT−1; threadIdx.x no isolado, a lane com NT = 32)
 * @return void
 * @llmdoc Uma thread virtual por dim (256); as 8 somas de wave do denominador são as das waves virtuais de 32 dims,
 *     somadas na ordem 0..7 (o mesmo resultado com 256, 128 ou 32 threads reais: a lane de cada dim é d & 31 e a
 *     soma de wave d >> 5 cobre as mesmas 32 dims). Barreiras internas (__syncthreads: com NT = 32 as 4 waves do
 *     CTA fazem cada uma o seu par, com a sua LDS, e passam juntas pelas mesmas 3 barreiras); o chamador
 *     sincroniza antes de reusar a LDS. Só as partes com tile entram (⌈⌈T/16⌉/tiles_por_parte⌉ ≤ 256):
 *     a thread q carrega o máximo e o denominador da parte q, os pesos ficam em LDS e o laço das dims tem só
 *     cargas independentes; no persistente o numerador lê as partes em lotes de 64/V cargas por dimensão, as V
 *     dimensões da thread no mesmo lote (a ordem das fmaf de cada dimensão não muda). Máximo global em log2, pesos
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
#if !defined(MK395_MOTOR_DLL)
    // numerador: as partes em lotes de LOTE, as V dimensões da thread juntas (as cargas do lote saem antes das contas
    // dele, uma ida à memória por lote); cada dimensão segue a cadeia num = fmaf(peso_s[q], O_q, num) em q crescente
    constexpr int LOTE = 64 / V;
    const float* po = p.parc_o + (base * Q_POR_KV + hl) * DIM + t;
    float num[V];
#pragma unroll
    for (int j = 0; j < V; ++j) num[j] = 0.0f;
    for (int q0 = 0; q0 < ativas; q0 += LOTE) {
        float parcela[V][LOTE];
#pragma unroll
        for (int u = 0; u < LOTE; ++u)
#pragma unroll
            for (int j = 0; j < V; ++j)
                parcela[j][u] = q0 + u < ativas ? po[size_t(q0 + u) * Q_POR_KV * DIM + NT * j] : 0.0f;
#pragma unroll
        for (int u = 0; u < LOTE; ++u)
            if (q0 + u < ativas) {
                const float w = peso_s[q0 + u];
#pragma unroll
                for (int j = 0; j < V; ++j) num[j] = fmaf(w, parcela[j][u], num[j]);
            }
    }
#endif  // !MK395_MOTOR_DLL
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int d = t + NT * j;
#if defined(MK395_MOTOR_DLL)
        float num = 0.0f;
        const float* po = p.parc_o + (base * Q_POR_KV + hl) * DIM + d;
#pragma unroll 8
        for (int q = 0; q < ativas; ++q) num = fmaf(peso_s[q], po[size_t(q) * Q_POR_KV * DIM], num);
#endif  // MK395_MOTOR_DLL
        const float gate = p.entrada[size_t(m) * LINHAS_ENTRADA + h * 2 * DIM + DIM + d];
#if defined(MK395_MOTOR_DLL)
        p.y[size_t(m) * DIM_ATENCAO + h * DIM + d] = f32_para_bf16((num / den) * (1.0f / (1.0f + expf(-gate))));
#else   // persistente (hsaco)
        p.y[size_t(m) * DIM_ATENCAO + h * DIM + d] = f32_para_bf16((num[j] / den) * (1.0f / (1.0f + expf(-gate))));
#endif  // MK395_MOTOR_DLL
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
    carimbar_inicio(p.carimbos);
    __shared__ float peso_s[256];
    __shared__ float den_waves[8];
    qsa_combinar_cabeca<256>(p, peso_s, den_waves, blockIdx.x, blockIdx.y, int(threadIdx.x));
    carimbar_fim(p.carimbos);
}

/** Parâmetros da norma do HC (com o combine anterior opcional). */
struct ParamHCNorma {
    const float* x;             ///< resíduo HC [M][4][2560] FP32
    const float* y_bloco;       ///< COMBINAR: saída do bloco [M][2560] FP32
    const float* inject;        ///< COMBINAR: logits do inject [M][4] FP32
    float* x_saida;             ///< COMBINAR: resíduo novo [M][4][2560] FP32
    const float* w_norma;       ///< [4][2560] FP32 (Gemma, 1+w)
    uint16_t* normado;          ///< [M][4*2560] BF16 (entrada do down+inject e aux da mistura)
    uint64_t* carimbos;
};

/**
 * HC de um ramo: (combine do bloco anterior) + RMS/Gemma.
 *
 * @tparam COMBINAR aplica o hc_combine antes da norma
 * @tparam NT threads reais do bloco (256 no isolado; 128 no persistente, INTEG): cada uma faz as threads virtuais
 *     t + NT·j das 256
 * @tparam PESOS_ANTECIPADOS só na DLL: lê os w_norma da thread para registradores antes de qualquer gravação (padrão
 *     falso); junto com COMBINAR, lê também x e y_bloco da thread antes da primeira gravação de x_saida
 * @tparam ANTECIPAR só no persistente: lê x, y_bloco e w_norma da linha inteiros para registradores antes da
 *     primeira gravação (persistente do decode); falso mantém a leitura intercalada com as gravações
 * @param p parâmetros (ver ParamHCNorma)
 * @param parciais LDS [8] FP32
 * @param r ramo
 * @param m linha de ativação
 * @return void
 * @llmdoc 10 elementos por thread virtual (d = tv + 256e). COMBINAR aplica hc_combine (x + y·2·sigmoid(g/4)), grava
 *     o resíduo novo e normaliza o resultado; sem COMBINAR é a primeira metade do hc_mix. A soma dos quadrados de cada
 *     thread virtual segue a ordem de e; as 8 somas de wave virtual entram na ordem 0..7 (o mesmo resultado com 128 ou
 *     256 threads reais). Uma barreira interna; o chamador sincroniza antes de reusar a LDS.
 *     Na DLL, com PESOS_ANTECIPADOS, os V·POR pesos w_norma da thread são lidos no começo, antes da primeira gravação: sem
 *     ele, w_norma e normado são ponteiros sem garantia de disjunção no device e cada carga de peso fica presa atrás da
 *     gravação BF16 anterior do normado, depois da barreira. O chamador garante w_norma disjunto de normado e de
 *     x_saida (o HOST confere); o mesmo F32 de w entra na mesma expressão v · rr · (1 + w): bits iguais por construção.
 *     Com o padrão falso, o texto do corpo é o de sempre para todas as instâncias existentes.
 *     Na DLL, PESOS_ANTECIPADOS com COMBINAR (só hc_normar_lote_m16<true> do verify, do draft e do adaptativo; o prefill
 *     usa PESOS_ANTECIPADOS apenas sem COMBINAR) também lê os V·POR valores de x e de y_bloco da thread antes da
 *     primeira gravação de x_saida. Sem isso, como os ponteiros da ParamHCNorma não são __restrict__, cada elemento
 *     vira carga de x e y → espera → fmaf → gravação de x_saida, dez idas e voltas em série por thread. Cada thread só
 *     lê os endereços de x que ela mesma grava em x_saida (mesmo base + d), então a leitura antecipada vale também com
 *     x_saida == x; y_bloco, inject e w_norma não podem se sobrepor a x_saida nem a normado (contrato do verify-m4).
 *     As contas, a ordem delas e as gravações são as mesmas expressões: bits iguais por construção.
 *     No persistente, ANTECIPAR existe porque os ponteiros não são __restrict__: sem ele o compilador não sobe a carga do elemento
 *     seguinte por cima da gravação de x_saida do anterior, e no COMBINAR cada elemento vira uma ida e volta em série
 *     (carga de x e y → s_waitcnt vmcnt(0) → fmac → gravação), 20 por onda com NT = 128 (ISA do hsaco da captura 625).
 *     Com ele as cargas saem juntas antes da primeira gravação; contas, ordem delas e gravações são as mesmas
 *     expressões do caminho intercalado (bits iguais). Válido quando x, y_bloco, inject e w_norma não se sobrepõem a
 *     x_saida nem a normado (contrato de buffers do verify-m4).
 */
#if defined(MK395_MOTOR_DLL)
template <bool COMBINAR, int NT, bool PESOS_ANTECIPADOS = false>
#else   // persistente (hsaco)
template <bool COMBINAR, int NT, bool ANTECIPAR = false>
#endif  // MK395_MOTOR_DLL
__device__ __forceinline__ void hc_normar_ramo(const ParamHCNorma& p, float* parciais, int r, int m) {
    static_assert(256 % NT == 0 && NT % 32 == 0, "whole virtual threads and whole waves");
    constexpr int V = 256 / NT;
    const int t = threadIdx.x;
    constexpr int POR = HIDDEN / 256;
    const size_t base = (size_t(m) * HC + r) * HIDDEN;
    float v[V][POR];
#if defined(MK395_MOTOR_DLL)
    constexpr bool CARGAS_ANTECIPADAS = PESOS_ANTECIPADOS && COMBINAR;
    [[maybe_unused]] float pesos[PESOS_ANTECIPADOS ? V : 1][PESOS_ANTECIPADOS ? POR : 1];
    [[maybe_unused]] float y_ant[CARGAS_ANTECIPADAS ? V : 1][CARGAS_ANTECIPADAS ? POR : 1];
    if constexpr (PESOS_ANTECIPADOS) {
#else   // persistente (hsaco)
    float y[V][POR];
    float peso[V][POR];
    float fator = 0.0f;
    if constexpr (COMBINAR) fator = 2.0f / (1.0f + expf(-p.inject[m * HC + r] * (1.0f / HC)));
    if constexpr (ANTECIPAR) {
#endif  // MK395_MOTOR_DLL
#pragma unroll
        for (int j = 0; j < V; ++j)
#pragma unroll
#if defined(MK395_MOTOR_DLL)
            for (int e = 0; e < POR; ++e) {
                const int d = t + NT * j + 256 * e;
                pesos[j][e] = p.w_norma[r * HIDDEN + d];
                if constexpr (CARGAS_ANTECIPADAS) {
                    v[j][e] = p.x[base + d];
                    y_ant[j][e] = p.y_bloco[size_t(m) * HIDDEN + d];
                }
            }
#else   // persistente (hsaco)
            for (int e = 0; e < POR; ++e) {
                const int d = t + NT * j + 256 * e;
                v[j][e] = p.x[base + d];
                if constexpr (COMBINAR) y[j][e] = p.y_bloco[size_t(m) * HIDDEN + d];
                peso[j][e] = p.w_norma[r * HIDDEN + d];
            }
#endif  // MK395_MOTOR_DLL
    }
#if defined(MK395_MOTOR_DLL)
    float fator = 0.0f;
    if constexpr (COMBINAR) fator = 2.0f / (1.0f + expf(-p.inject[m * HC + r] * (1.0f / HC)));
#endif  // MK395_MOTOR_DLL
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const int tv = t + NT * j;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = tv + 256 * e;
#if defined(MK395_MOTOR_DLL)
            if constexpr (!CARGAS_ANTECIPADAS) v[j][e] = p.x[base + d];
#else   // persistente (hsaco)
            if constexpr (!ANTECIPAR) {
                v[j][e] = p.x[base + d];
                if constexpr (COMBINAR) y[j][e] = p.y_bloco[size_t(m) * HIDDEN + d];
            }
#endif  // MK395_MOTOR_DLL
            if constexpr (COMBINAR) {
#if defined(MK395_MOTOR_DLL)
                if constexpr (CARGAS_ANTECIPADAS) v[j][e] = fmaf(y_ant[j][e], fator, v[j][e]);
                else v[j][e] = fmaf(p.y_bloco[size_t(m) * HIDDEN + d], fator, v[j][e]);
#else   // persistente (hsaco)
                v[j][e] = fmaf(y[j][e], fator, v[j][e]);
#endif  // MK395_MOTOR_DLL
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
#pragma unroll
    for (int j = 0; j < V; ++j)
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = t + NT * j + 256 * e;
#if defined(MK395_MOTOR_DLL)
            if constexpr (PESOS_ANTECIPADOS)
                p.normado[base + d] = f32_para_bf16(v[j][e] * rr * (1.0f + pesos[j][e]));
            else
                p.normado[base + d] = f32_para_bf16(v[j][e] * rr * (1.0f + p.w_norma[r * HIDDEN + d]));
#else   // persistente (hsaco)
            if constexpr (!ANTECIPAR) peso[j][e] = p.w_norma[r * HIDDEN + d];
            p.normado[base + d] = f32_para_bf16(v[j][e] * rr * (1.0f + peso[j][e]));
#endif  // MK395_MOTOR_DLL
        }
}

/**
 * HC: (combine do bloco anterior) + RMS/Gemma por ramo, kernel isolado da F3.
 *
 * @param p parâmetros (ver ParamHCNorma)
 * @return void
 * @llmdoc Grid (4 ramos, M) × 256: o bloco (r, m) chama hc_normar_ramo<COMBINAR, 256>.
 */
template <bool COMBINAR>
__global__ void __launch_bounds__(256, 1) hc_normar(const ParamHCNorma p) {
    carimbar_inicio(p.carimbos);
    __shared__ float parciais[8];
    hc_normar_ramo<COMBINAR, 256>(p, parciais, blockIdx.x, blockIdx.y);
    carimbar_fim(p.carimbos);
}

}  // namespace megakernel::f3_qsahc
