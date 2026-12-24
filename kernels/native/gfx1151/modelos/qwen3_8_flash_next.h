// Bases do Qwen3.8-Flash-Next (`model_type` qwen4_exp), o modelo padrão do MK395.
//
// Responsabilidades:
//   - guardar só as bases do `text_config` do checkpoint (valores literais, sem expressão), na mesma ordem e com os
//     mesmos nomes do arquivo de bases de todo outro modelo suportado;
//   - ser incluído (por `modelo_escolhido.h`, dentro de `dimensoes_modelo.h`) quando nenhuma macro de modelo está
//     definida.
//
// Fonte dos valores: o `config.json` do checkpoint Quark MXFP4-PLEFP8 da pasta de pesos da produção (o mesmo
// arquivo, byte a byte, de SUPORTE-DOIS-MODELOS-20261205/fontes/config-Qwen3.8-Flash-Next-Quark-MXFP4-PLEFP8.json).
// A chave de cada base está no @llmdoc dela; a detecção do lado Python (`modelo/modelos_suportados.py`) compara cada
// base com essa chave e recusa a pasta de pesos que divergir.
//
// Forma das linhas: a mesma de `dimensoes_modelo.h` (`inline constexpr int NOME = inteiro;`, uma por linha); o leitor
// Python recusa expressão aqui, porque as derivadas ficam todas no cabeçalho comum.
//
// @package megakernel.native.gfx1151.modelos
// @llmdoc Só constantes, sem código: entra no motor, no residente e nas provas de CPU pelo
//     `dimensoes_modelo.h`; o leitor Python lê este arquivo direto quando o modelo pedido é o qwen3.8-flash-next ou
//     nenhum (o padrão).
#pragma once

namespace dimensoes_modelo {

/** @llmdoc Identificador numérico do modelo (1 = qwen3.8-flash-next), para a conferência futura do C++ contra o
 *  `config.json`; não vem do checkpoint. */
inline constexpr int MODELO_ID = 1;

/** @llmdoc hidden_size: largura do fluxo residual de cada ramo e da entrada de toda projeção. */
inline constexpr int OCULTO = 2560;
/** @llmdoc num_hidden_layers: camadas do tronco (GDN e atenção completa), sem o MTP. */
inline constexpr int CAMADAS = 48;
/** @llmdoc full_attention_interval: uma camada de atenção completa a cada tantas (as de índice 3, 7, …). */
inline constexpr int INTERVALO_ATENCAO = 4;

/** @llmdoc linear_num_key_heads: cabeças Q e K da GDN. */
inline constexpr int GDN_CABECAS_QK = 16;
/** @llmdoc linear_num_value_heads: cabeças V da GDN (e de estado). */
inline constexpr int GDN_CABECAS_V = 48;
/** @llmdoc linear_key_head_dim e linear_value_head_dim (iguais): dimensão de cabeça da GDN. */
inline constexpr int GDN_DIM_CABECA = 128;
/** @llmdoc linear_conv_kernel_dim: largura do kernel da conv causal da GDN. */
inline constexpr int GDN_CONV = 4;

/** @llmdoc num_attention_heads: cabeças Q da atenção completa. */
inline constexpr int ATENCAO_CABECAS_Q = 24;
/** @llmdoc num_key_value_heads: cabeças K e V da atenção completa. */
inline constexpr int ATENCAO_CABECAS_KV = 2;
/** @llmdoc head_dim: dimensão de cabeça da atenção completa. */
inline constexpr int ATENCAO_DIM_CABECA = 256;
/** @llmdoc head_dim × rope_parameters.partial_rotary_factor: dimensões da cabeça que recebem RoPE. */
inline constexpr int ROPE_DIM = 64;
/** @llmdoc rope_parameters.mrope_section[0]: frequências do RoPE multimodal intercalado que giram pelo eixo T. */
inline constexpr int MROPE_SECAO_T = 11;
/** @llmdoc rope_parameters.mrope_section[1]: frequências que giram pelo eixo H (linha da grade da imagem). */
inline constexpr int MROPE_SECAO_H = 11;
/** @llmdoc rope_parameters.mrope_section[2]: frequências que giram pelo eixo W (coluna da grade da imagem). */
inline constexpr int MROPE_SECAO_W = 10;
/** @llmdoc indexer_n_heads: cabeças de consulta do indexador da QSA. */
inline constexpr int INDEXADOR_CABECAS = 4;
/** @llmdoc indexer_kv_heads: cabeças de chave do indexador da QSA. */
inline constexpr int INDEXADOR_CABECAS_KV = 1;
/** @llmdoc indexer_head_dim: dimensão de cabeça do indexador da QSA. */
inline constexpr int INDEXADOR_DIM_CABECA = 128;
/** @llmdoc indexer_compress_ratio: tokens por grupo comprimido do indexador. */
inline constexpr int INDEXADOR_COMPRESSAO = 4;
/** @llmdoc indexer_budget: grupos escolhidos pelo indexador por consulta. */
inline constexpr int INDEXADOR_ORCAMENTO = 2048;

/** @llmdoc num_experts: experts roteados por camada. */
inline constexpr int EXPERTS = 512;
/** @llmdoc num_experts_per_tok: experts roteados escolhidos por token. */
inline constexpr int TOPK = 10;
/** @llmdoc moe_intermediate_size e shared_expert_intermediate_size (iguais): intermediário de cada expert. */
inline constexpr int MOE_INTERMEDIARIO = 640;

/** @llmdoc hc_count: ramos das hyper-connections. */
inline constexpr int HC_RAMOS = 4;
/** @llmdoc hc_lowrank: posto da mistura em posto baixo das hyper-connections. */
inline constexpr int HC_POSTO = 320;

/** @llmdoc ple_embed_dim: largura do embedding Engram que entra no PLE (K do key_proj e do value_proj). */
inline constexpr int PLE_DIM = 2560;
/** @llmdoc ngram_size: maior ordem dos n-gramas da tabela Engram (as ordens vão de 2 até esta). */
inline constexpr int ENGRAM_ORDEM = 3;
/** @llmdoc heads_per_ngram: cabeças da tabela Engram por ordem de n-grama. */
inline constexpr int ENGRAM_CABECAS_POR_ORDEM = 8;

/** @llmdoc vocab_size: linhas do embedding e do lm_head. */
inline constexpr int VOCABULARIO = 248320;
/** @llmdoc max_position_embeddings: contexto nativo do modelo (o motor parte com o contexto da receita, até este). */
inline constexpr int CONTEXTO_NATIVO = 262144;

}  // namespace dimensoes_modelo
