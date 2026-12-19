// Dimensões da torre de visão (codificador de imagem) do Qwen3.8-Flash-Next e do Qwen4-35B-A3B, num lugar só, sem
// HIP: entram nos kernels da torre, no carregador do shard da torre e nas provas de CPU.
//
// Responsabilidades:
//   - dar as larguras do `vision_config` dos dois checkpoints (iguais, exceto a largura de saída do merger, que é o
//     `hidden_size` do LLM e por isso vem de dimensoes_modelo::OCULTO);
//   - derivar as larguras que os kernels usam (QKV fundido, cabeça preenchida para o WMMA, entrada juntada do merger);
//   - dar o alinhamento de tokens por imagem nos buffers da atenção.
//
// @package megakernel.native.gfx1151.visao
// @llmdoc Valores do `vision_config` de /mnt/c/mk395/pesos/config.json e da referência
//   transformers/models/qwen4_exp/modeling_qwen4_exp.py:1684-2008: LayerNorm com eps 1e-6, 16 cabeças de 72,
//   RoPE 2D axial com theta 10.000 (padrão do transformers, o config não traz rope_theta), MLP 1152 → 4304 → 1152 com
//   GELU tanh, merger 2×2 com GELU exata. Só constantes.
#pragma once
#include "../dimensoes_modelo.h"

namespace megakernel::torre_visao {

/** @llmdoc Largura do estado oculto da torre (`hidden_size` do vision_config). */
inline constexpr int OCULTO_TORRE = 1152;
/** @llmdoc Cabeças da atenção da torre (`num_heads`). */
inline constexpr int CABECAS = 16;
/** @llmdoc Dimensão de cabeça: 1152 / 16. */
inline constexpr int DIM_CABECA = OCULTO_TORRE / CABECAS;
/** @llmdoc Dimensão de cabeça preenchida com zeros até o próximo múltiplo de 16 (cinco fragmentos WMMA de 16). */
inline constexpr int DIM_CABECA_WMMA = 80;
/** @llmdoc Metade da cabeça girada pelo rotate_half (o RoPE gira a cabeça inteira). */
inline constexpr int METADE_ROTACAO = DIM_CABECA / 2;
/** @llmdoc Frequências por eixo do RoPE 2D: arange(0, 36, 2) dá 18 frequências para a linha e 18 para a coluna. */
inline constexpr int FREQUENCIAS_EIXO = METADE_ROTACAO / 2;
/** @llmdoc Theta do RoPE 2D da torre (padrão do transformers para o tipo axial). */
inline constexpr double THETA_ROPE = 10000.0;
/** @llmdoc Linhas do QKV fundido: Q, K e V de 1152 cada, nesta ordem. */
inline constexpr int LINHAS_QKV = 3 * OCULTO_TORRE;
/** @llmdoc Largura intermediária do MLP dos blocos (`intermediate_size`). */
inline constexpr int INTERMEDIARIO = 4304;
/** @llmdoc Blocos da torre (`depth`). */
inline constexpr int PROFUNDIDADE = 27;
/** @llmdoc Canais de cor da entrada (`in_channels`). */
inline constexpr int CANAIS = 3;
/** @llmdoc Quadros por patch (`temporal_patch_size`): a imagem é repetida nos dois. */
inline constexpr int QUADROS_PATCH = 2;
/** @llmdoc Lado do patch em pixels (`patch_size`). */
inline constexpr int LADO_PATCH = 16;
/** @llmdoc Valores por patch no pixel_values: 3 · 2 · 16 · 16, na ordem (canal, quadro, linha, coluna) do Conv3d. */
inline constexpr int ENTRADA_PATCH = CANAIS * QUADROS_PATCH * LADO_PATCH * LADO_PATCH;
/** @llmdoc Lado do bloco de junção do merger (`spatial_merge_size`). */
inline constexpr int JUNCAO = 2;
/** @llmdoc Patches por token de saída: o bloco 2×2. */
inline constexpr int PATCHES_POR_TOKEN = JUNCAO * JUNCAO;
/** @llmdoc Largura juntada do merger: os quatro patches do bloco lado a lado. */
inline constexpr int LARGURA_JUNTADA = OCULTO_TORRE * PATCHES_POR_TOKEN;
/** @llmdoc Largura de saída do merger (`out_hidden_size`), igual ao `hidden_size` do LLM do modelo escolhido. */
inline constexpr int SAIDA = dimensoes_modelo::OCULTO;
/** @llmdoc Lado da grade aprendida do embedding de posição (raiz de `num_position_embeddings`). */
inline constexpr int LADO_POSICAO = 48;
/** @llmdoc Entradas da tabela de posição (`num_position_embeddings`). */
inline constexpr int POSICOES = LADO_POSICAO * LADO_POSICAO;
/** @llmdoc Taps da interpolação bilinear do embedding de posição por patch (2 por eixo). */
inline constexpr int TAPS_POSICAO = 4;
/** @llmdoc Épsilon das LayerNorm da torre e do merger. */
inline constexpr float EPS_NORMA = 1e-6f;
/** @llmdoc Tensores da torre no checkpoint: 2 do patch embed, 1 de posição, 12 por bloco e 6 do merger. */
inline constexpr int TENSORES = 3 + 12 * PROFUNDIDADE + 6;
/** @llmdoc Tokens por linha de consultas da atenção (bloco de 8 ondas de 16); cada imagem é preenchida até ele. */
inline constexpr int TOKENS_ALINHAMENTO = 128;
/** @llmdoc Teto de pixels por imagem do processador oficial: `size.longest_edge` (max_pixels) do
 *  preprocessor_config.json do Qwen4, que a torre também usa no Flash-Next (16.777.216 = 4096²). */
inline constexpr long long PIXELS_MAXIMOS_IMAGEM = 16777216;
/** @llmdoc Teto de patches por imagem: o max_pixels do processador dividido pela área do patch (65.536). */
inline constexpr long long PATCHES_MAXIMOS_IMAGEM = PIXELS_MAXIMOS_IMAGEM / (LADO_PATCH * LADO_PATCH);

static_assert(DIM_CABECA * CABECAS == OCULTO_TORRE, "cabeças da torre não cobrem o oculto");
static_assert(DIM_CABECA_WMMA % 16 == 0 && DIM_CABECA_WMMA >= DIM_CABECA, "cabeça preenchida fora do WMMA");
static_assert(TENSORES == 333, "a torre tem 333 tensores");

}  // namespace megakernel::torre_visao
