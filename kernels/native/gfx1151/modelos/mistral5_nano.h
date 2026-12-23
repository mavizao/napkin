/**
 * Dimensões e topologia física do modelo Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) para o MK395.
 *
 * Responsabilidades:
 * - declarar todas as constantes exatas auditadas diretamente em `params.json`, `tekken.json` (v15) e nos cabeçalhos
 *   safetensors dos 4 shards oficiais (`60.861` tensores, `63.283.851.710 B`);
 * - descrever em tempo de compilação os 44 blocos físicos executáveis (colapso de `shortcut_moe_pos1 = true` sobre
 *   os 72 slots lógicos de `hybrid_layer_pattern`), distinguindo `GDP_PURO`, `DENSA_PURA`, `GDP_MOE` e `DSA_MOE`;
 * - validar divisibilidades e alinhamentos WMMA/MXFP4/Delta-E8M0 por `static_assert`.
 *
 * @package megakernel.native.gfx1151.modelos
 * @llmdoc Namespace dedicado `dimensoes_mistral5` para não alterar nenhum símbolo nem `static_assert` dos modelos
 *   Qwen3.8-Flash-Next e Qwen4-35B-A3B (`dimensoes_modelo`). Pode ser incluído tanto na passada de host quanto na
 *   passada de device (`gfx1151`).
 */
#pragma once
#include <cstdint>

namespace dimensoes_mistral5 {

// ---------------------------------------------------------------------------------------------------------------
// Bases verificadas em params.json e nos cabeçalhos dos 4 shards oficiais
// ---------------------------------------------------------------------------------------------------------------

inline constexpr int OCULTO = 3072;                 ///< dim
inline constexpr int CAMADAS_LOGICAS = 72;          ///< n_layers (28 índices E vazios por shortcut_moe_pos1)
inline constexpr int CAMADAS_FISICAS = 44;          ///< blocos não-vazios no checkpoint (12 M + 4 '-' + 20 M+E + 8 *+E)
inline constexpr int CAMADAS_GDP = 32;              ///< blocos com mixer Gated DeltaProduct (12 M + 20 M+E)
inline constexpr int CAMADAS_DSA = 8;               ///< blocos com mixer DSA Sparse-MQA (8 *+E)
inline constexpr int CAMADAS_MOE = 28;              ///< blocos com Shortcut Latent-MoE (20 M+E + 8 *+E)
inline constexpr int CAMADAS_DENSA = 4;             ///< blocos Dense FFN puros (índices 1, 3, 69, 71)
inline constexpr int CAMADA_MTP = 72;               ///< índice lógico do bloco mtp_layers.0
inline constexpr int MTP_PROFUNDIDADE = 3;          ///< mtp.depth

inline constexpr int TOKEN_FIM = 2;                 ///< `</s>`, que encerra a resposta
inline constexpr int VOCABULARIO = 262144;          ///< vocab_size (Tekken v15: 1000 especiais + 261144 BPE)
inline constexpr int CONTEXTO_MAX_NATIVO = 1048576; ///< max_position_embeddings (1M tokens)

// Wide Residual (3 streams residuais com desconto/retenção)
inline constexpr int WIDE_RESIDUAL_RAMOS = 3;       ///< residual.wide_residual.num_residuals
inline constexpr int WIDE_RESIDUAL_LARGURA = WIDE_RESIDUAL_RAMOS * OCULTO;  ///< 9216
inline constexpr float WIDE_RESIDUAL_MAX_FORGET = 0.1f;
inline constexpr float NORM_EPS = 1e-5f;            ///< norm_eps global

// Gated DeltaProduct (GDP, num_householder = 3, output_gate = mamba2)
inline constexpr int GDP_CABECAS_QK = 24;           ///< gdp.n_qk_heads
inline constexpr int GDP_CABECAS_V = 24;            ///< gdp.n_v_heads
inline constexpr int GDP_DIM_QK_CABECA = 128;       ///< gdp.qk_head_dim
inline constexpr int GDP_DIM_V_CABECA = 64;         ///< gdp.v_head_dim
inline constexpr int GDP_HOUSEHOLDER = 3;           ///< gdp.num_householder
inline constexpr int GDP_CONV = 4;                  ///< gdp.conv_kernel_size
inline constexpr int GDP_DIM_Q = GDP_CABECAS_QK * GDP_DIM_QK_CABECA;                     ///< 3072
inline constexpr int GDP_DIM_K = GDP_HOUSEHOLDER * GDP_CABECAS_QK * GDP_DIM_QK_CABECA;   ///< 9216
inline constexpr int GDP_DIM_V = GDP_HOUSEHOLDER * GDP_CABECAS_V * GDP_DIM_V_CABECA;     ///< 4608
inline constexpr int GDP_DIM_SAIDA = GDP_CABECAS_V * GDP_DIM_V_CABECA;                   ///< 1536 (o_norm / wo_gate / K de wo)
inline constexpr int GDP_LINHAS_BETA = GDP_HOUSEHOLDER * GDP_CABECAS_V;                  ///< 72
inline constexpr int GDP_LINHAS_DECAY = GDP_CABECAS_V;                                   ///< 24
inline constexpr int GDP_LINHAS_ENTRADA_FUNDIDA =
    GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA + GDP_LINHAS_BETA + GDP_LINHAS_DECAY; ///< 18528

// DSA Sparse-MQA (16:1, head_dim = 256, NoPE, topk = 2048, Lightning Indexer 4x128 FP8)
inline constexpr int DSA_CABECAS_Q = 16;            ///< n_heads
inline constexpr int DSA_CABECAS_KV = 1;            ///< n_kv_heads (MQA puro)
inline constexpr int DSA_DIM_CABECA = 256;          ///< head_dim
inline constexpr int DSA_DIM_Q = DSA_CABECAS_Q * DSA_DIM_CABECA;     ///< 4096
inline constexpr int DSA_DIM_KV = DSA_CABECAS_KV * DSA_DIM_CABECA;   ///< 256
inline constexpr int DSA_Q_POR_KV = DSA_CABECAS_Q / DSA_CABECAS_KV;  ///< 16 (preenche 100% do WMMA 16x16x16!)
inline constexpr int DSA_TOPK = 2048;               ///< dsa.topk
inline constexpr int DSA_IDX_CABECAS = 4;           ///< dsa.n_heads
inline constexpr int DSA_IDX_DIM = 128;             ///< dsa.head_dim
inline constexpr int DSA_IDX_DIM_Q = DSA_IDX_CABECAS * DSA_IDX_DIM;  ///< 512
inline constexpr float DSA_IDX_NORM_EPS = 1e-6f;    ///< dsa.norm_eps
inline constexpr int DSA_LINHAS_ENTRADA_FUNDIDA =
    DSA_DIM_Q + 2 * DSA_DIM_KV + DSA_IDX_DIM_Q + DSA_IDX_DIM + DSA_IDX_CABECAS; ///< 5252

// Shortcut Latent-MoE (512 experts MXFP4, top-10, 768 -> 4096 -> 768, squared_relu clamp 16) + Shared + Dense FFN
inline constexpr int EXPERTS = 512;                 ///< moe.num_experts
inline constexpr int TOPK = 10;                     ///< moe.num_experts_per_tok
inline constexpr int MOE_LATENTE = 768;             ///< moe.expert_latent_dim
inline constexpr int MOE_INTERMEDIARIO = 4096;      ///< moe.expert_hidden_dim
inline constexpr int SHARED_INTERMEDIARIO = 4096;   ///< verificado em layers.{5,7}.shared_experts.w1 [4096, 3072]
inline constexpr int DENSA_INTERMEDIARIO = 12288;   ///< hidden_dim em layers.{1,3,69,71}.ffn.ffn.w1 [12288, 3072]
inline constexpr float MOE_ESCALA_ROTEADO = 3.16f;  ///< moe.routed_scale
inline constexpr float SQRELU_TANH_CLAMP = 16.0f;   ///< squared_relu_tanh_clamp_scale

// MXFP4 & Delta-E8M0 nos experts roteados (bloco de 32 elementos = 16 bytes E2M1 + 1 byte UE8M0)
inline constexpr int MXFP4_GRUPO = 32;
inline constexpr int MOE_W1_GRUPOS_K = MOE_LATENTE / MXFP4_GRUPO;          ///< 24 grupos (384 B dados, 24 B escalas)
inline constexpr int MOE_W2_GRUPOS_K = MOE_INTERMEDIARIO / MXFP4_GRUPO;    ///< 128 grupos (2048 B dados, 128 B escalas)
inline constexpr uint32_t MOE_W1_SB_POR_BANCO = uint32_t((uint64_t(EXPERTS) * MOE_INTERMEDIARIO * MOE_W1_GRUPOS_K) / 256ull);  ///< 196608
inline constexpr uint32_t MOE_W2_BYTES_COLUNA = uint32_t(MOE_LATENTE) / 2u;      ///< 384 B: uma coluna de `w2`, 4 bits por linha
inline constexpr uint32_t MOE_W2_BYTES_ESC_EXPERT = uint32_t(MOE_W2_GRUPOS_K) * MOE_W2_BYTES_COLUNA;  ///< 49.152 B de expoentes por expert

// Torre de Visão Pixtral (30 camadas, patch=14, merge=2x2, SwiGLU)
inline constexpr int VISAO_CAMADAS = 30;
inline constexpr int VISAO_OCULTO = 2048;
inline constexpr int VISAO_INTERMEDIARIO = 6144;
inline constexpr int VISAO_CABECAS = 16;
inline constexpr int VISAO_DIM_CABECA = VISAO_OCULTO / VISAO_CABECAS;      ///< 128 (múltiplo exato WMMA, 0 padding!)
inline constexpr int VISAO_CANAIS = 3;
inline constexpr int VISAO_PATCH = 14;
inline constexpr int VISAO_MERGE = 2;
inline constexpr int VISAO_IMAGEM_MAX = 1540;
inline constexpr float VISAO_ROPE_THETA = 10000.0f;
inline constexpr int TOKEN_IMG = 10;
inline constexpr int TOKEN_IMG_BREAK = 12;
inline constexpr int TOKEN_IMG_END = 13;

/** Tipo estrutural de cada um dos 44 blocos físicos não-vazios do tronco do Mistral 5 Nano. */
enum class TipoBlocoMistral5 : uint8_t {
    GDP_PURO = 0,    ///< 'M' puro (12 blocos)
    DENSA_PURA = 1,  ///< '-' puro (4 blocos: 1, 3, 69, 71)
    GDP_MOE = 2,     ///< 'M+E' paralelo (20 blocos)
    DSA_MOE = 3,     ///< '*+E' paralelo (8 blocos: 5, 12, 21, 30, 39, 48, 57, 64)
};

/** Metadado estático de um bloco físico do tronco. */
struct DescricaoBlocoMistral5 {
    uint8_t indice_checkpoint;  ///< índice `layers.<N>` nos shards safetensors (0..71)
    TipoBlocoMistral5 tipo;     ///< tipo de mixer e FFN
    int8_t indice_gdp;          ///< 0..31 se tem GDP, -1 caso contrário
    int8_t indice_dsa;          ///< 0..7 se tem DSA, -1 caso contrário
    int8_t indice_moe;          ///< 0..27 se tem Shortcut MoE, -1 caso contrário
    int8_t indice_densa;        ///< 0..3 se tem Dense FFN, -1 caso contrário
};

/** Tabela exata dos 44 blocos físicos executáveis na ordem topológica do modelo. */
inline constexpr DescricaoBlocoMistral5 BLOCOS_FISICOS[CAMADAS_FISICAS] = {
    { 0, TipoBlocoMistral5::GDP_PURO,    0, -1, -1, -1},
    { 1, TipoBlocoMistral5::DENSA_PURA, -1, -1, -1,  0},
    { 2, TipoBlocoMistral5::GDP_PURO,    1, -1, -1, -1},
    { 3, TipoBlocoMistral5::DENSA_PURA, -1, -1, -1,  1},
    { 4, TipoBlocoMistral5::GDP_PURO,    2, -1, -1, -1},
    { 5, TipoBlocoMistral5::DSA_MOE,    -1,  0,  0, -1},
    { 7, TipoBlocoMistral5::GDP_MOE,     3, -1,  1, -1},
    { 9, TipoBlocoMistral5::GDP_MOE,     4, -1,  2, -1},
    {11, TipoBlocoMistral5::GDP_PURO,    5, -1, -1, -1},
    {12, TipoBlocoMistral5::DSA_MOE,    -1,  1,  3, -1},
    {14, TipoBlocoMistral5::GDP_MOE,     6, -1,  4, -1},
    {16, TipoBlocoMistral5::GDP_MOE,     7, -1,  5, -1},
    {18, TipoBlocoMistral5::GDP_MOE,     8, -1,  6, -1},
    {20, TipoBlocoMistral5::GDP_PURO,    9, -1, -1, -1},
    {21, TipoBlocoMistral5::DSA_MOE,    -1,  2,  7, -1},
    {23, TipoBlocoMistral5::GDP_MOE,    10, -1,  8, -1},
    {25, TipoBlocoMistral5::GDP_MOE,    11, -1,  9, -1},
    {27, TipoBlocoMistral5::GDP_MOE,    12, -1, 10, -1},
    {29, TipoBlocoMistral5::GDP_PURO,   13, -1, -1, -1},
    {30, TipoBlocoMistral5::DSA_MOE,    -1,  3, 11, -1},
    {32, TipoBlocoMistral5::GDP_MOE,    14, -1, 12, -1},
    {34, TipoBlocoMistral5::GDP_MOE,    15, -1, 13, -1},
    {36, TipoBlocoMistral5::GDP_MOE,    16, -1, 14, -1},
    {38, TipoBlocoMistral5::GDP_PURO,   17, -1, -1, -1},
    {39, TipoBlocoMistral5::DSA_MOE,    -1,  4, 15, -1},
    {41, TipoBlocoMistral5::GDP_MOE,    18, -1, 16, -1},
    {43, TipoBlocoMistral5::GDP_MOE,    19, -1, 17, -1},
    {45, TipoBlocoMistral5::GDP_MOE,    20, -1, 18, -1},
    {47, TipoBlocoMistral5::GDP_PURO,   21, -1, -1, -1},
    {48, TipoBlocoMistral5::DSA_MOE,    -1,  5, 19, -1},
    {50, TipoBlocoMistral5::GDP_MOE,    22, -1, 20, -1},
    {52, TipoBlocoMistral5::GDP_MOE,    23, -1, 21, -1},
    {54, TipoBlocoMistral5::GDP_MOE,    24, -1, 22, -1},
    {56, TipoBlocoMistral5::GDP_PURO,   25, -1, -1, -1},
    {57, TipoBlocoMistral5::DSA_MOE,    -1,  6, 23, -1},
    {59, TipoBlocoMistral5::GDP_MOE,    26, -1, 24, -1},
    {61, TipoBlocoMistral5::GDP_MOE,    27, -1, 25, -1},
    {63, TipoBlocoMistral5::GDP_PURO,   28, -1, -1, -1},
    {64, TipoBlocoMistral5::DSA_MOE,    -1,  7, 26, -1},
    {66, TipoBlocoMistral5::GDP_MOE,    29, -1, 27, -1},
    {68, TipoBlocoMistral5::GDP_PURO,   30, -1, -1, -1},
    {69, TipoBlocoMistral5::DENSA_PURA, -1, -1, -1,  2},
    {70, TipoBlocoMistral5::GDP_PURO,   31, -1, -1, -1},
    {71, TipoBlocoMistral5::DENSA_PURA, -1, -1, -1,  3},
};

// ---------------------------------------------------------------------------------------------------------------
// Invariantes de coerência (compilação)
// ---------------------------------------------------------------------------------------------------------------
static_assert(OCULTO % 64 == 0, "OCULTO must be a multiple of 64 for WMMA and MXFP4");
static_assert(MOE_LATENTE % MXFP4_GRUPO == 0 && MOE_INTERMEDIARIO % MXFP4_GRUPO == 0,
              "MoE dimensions must close in MXFP4 groups of 32");
static_assert(MOE_W1_GRUPOS_K % 8 == 0 && MOE_W2_GRUPOS_K % 8 == 0,
              "MoE K groups must close at L=8 lanes per row");
static_assert(DSA_Q_POR_KV == 16, "MQA 16:1 fills exactly 16 WMMA columns");
static_assert(VOCABULARIO % 256 == 0, "Tekken vocab 262144 aligned for the lm_head triage");

/** Colunas do estado oculto que a triagem da `lm_head` soma com o peso exato. */
inline constexpr int CABECA_EXATAS = 64;
/**
 * As de maior energia média em 1.005 estados finais reais (~50% de ||x||^2), em ordem crescente. Outra lista não muda a janela de
 * poda, só quantas linhas sobram para o refino.
 */
inline constexpr uint16_t CABECA_COLUNAS_EXATAS[CABECA_EXATAS] = {
    79, 155, 162, 166, 264, 281, 326, 456, 460, 462, 466, 515, 568, 609, 662, 729,
    809, 952, 953, 1337, 1417, 1445, 1477, 1491, 1513, 1560, 1573, 1604, 1622, 1647, 1683, 1721,
    1750, 1866, 1883, 2046, 2131, 2186, 2189, 2194, 2224, 2245, 2285, 2287, 2308, 2323, 2349, 2389,
    2504, 2550, 2611, 2643, 2671, 2697, 2703, 2721, 2726, 2733, 2817, 2835, 2953, 2967, 2983, 3011
};
static_assert(VISAO_DIM_CABECA == 128, "Pixtral head_dim=128 without WMMA padding");

}  // namespace dimensoes_mistral5
