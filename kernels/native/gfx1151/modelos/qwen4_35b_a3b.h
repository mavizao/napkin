// Bases do Qwen4-35B-A3B (`model_type` qwen4_moe), o segundo modelo suportado pelo MK395.
//
// Responsabilidades:
//   - guardar só as bases do `text_config` do checkpoint (valores literais, sem expressão), na mesma ordem e com os
//     mesmos nomes do arquivo de bases do Qwen3.8-Flash-Next;
//   - ser incluído (por `modelo_escolhido.h`, dentro de `dimensoes_modelo.h`) quando a macro
//     MK395_MODELO_QWEN4_35B_A3B está definida; o leitor Python o lê direto com o modelo qwen4-35b-a3b.
//
// Fonte dos valores: o `config.json` do `amd/Qwen4-35B-A3B-Quark-MXFP4` (cópia em
// SUPORTE-DOIS-MODELOS-20261205/fontes/config-Qwen4-35B-A3B-Quark-MXFP4.json; o `text_config` é igual ao do
// checkpoint BF16 oficial, fontes/config-Qwen4-35B-A3B-bf16.json). A chave de cada base está no @llmdoc da base de
// mesmo nome em `qwen3_8_flash_next.h`.
//
// @package megakernel.native.gfx1151.modelos
// @llmdoc Só constantes, sem código. Nesta fase o motor ainda não compila este modelo inteiro: as guardas e os corpos
//     de forma presa da seção 6 do LEIA-ME da DIMENSOES-MODELO-20261204 recusam ou falham nas formas novas; o arquivo
//     serve à detecção dos pesos, aos geradores Python e à primeira compilação do Qwen4 (fase F1 do plano de suporte).
#pragma once

namespace dimensoes_modelo {

/** @llmdoc Identificador numérico do modelo (2 = qwen4-35b-a3b). */
inline constexpr int MODELO_ID = 2;

/** @llmdoc hidden_size. */
inline constexpr int OCULTO = 2048;
/** @llmdoc num_hidden_layers. */
inline constexpr int CAMADAS = 40;
/** @llmdoc full_attention_interval. */
inline constexpr int INTERVALO_ATENCAO = 4;

/** @llmdoc linear_num_key_heads. */
inline constexpr int GDN_CABECAS_QK = 16;
/** @llmdoc linear_num_value_heads. */
inline constexpr int GDN_CABECAS_V = 32;
/** @llmdoc linear_key_head_dim e linear_value_head_dim. */
inline constexpr int GDN_DIM_CABECA = 128;
/** @llmdoc linear_conv_kernel_dim. */
inline constexpr int GDN_CONV = 4;

/** @llmdoc num_attention_heads. */
inline constexpr int ATENCAO_CABECAS_Q = 16;
/** @llmdoc num_key_value_heads. */
inline constexpr int ATENCAO_CABECAS_KV = 2;
/** @llmdoc head_dim. */
inline constexpr int ATENCAO_DIM_CABECA = 256;
/** @llmdoc head_dim × rope_parameters.partial_rotary_factor (256 × 0,25). */
inline constexpr int ROPE_DIM = 64;
/** @llmdoc rope_parameters.mrope_section[0]: frequências do RoPE multimodal intercalado que giram pelo eixo T. */
inline constexpr int MROPE_SECAO_T = 11;
/** @llmdoc rope_parameters.mrope_section[1]: frequências que giram pelo eixo H (linha da grade da imagem). */
inline constexpr int MROPE_SECAO_H = 11;
/** @llmdoc rope_parameters.mrope_section[2]: frequências que giram pelo eixo W (coluna da grade da imagem). */
inline constexpr int MROPE_SECAO_W = 10;
/** @llmdoc indexer_n_heads. */
inline constexpr int INDEXADOR_CABECAS = 4;
/** @llmdoc indexer_kv_heads. */
inline constexpr int INDEXADOR_CABECAS_KV = 1;
/** @llmdoc indexer_head_dim. */
inline constexpr int INDEXADOR_DIM_CABECA = 128;
/** @llmdoc indexer_compress_ratio. */
inline constexpr int INDEXADOR_COMPRESSAO = 4;
/** @llmdoc indexer_budget. */
inline constexpr int INDEXADOR_ORCAMENTO = 2048;

/** @llmdoc num_experts. */
inline constexpr int EXPERTS = 256;
/** @llmdoc num_experts_per_tok. */
inline constexpr int TOPK = 8;
/** @llmdoc moe_intermediate_size e shared_expert_intermediate_size. */
inline constexpr int MOE_INTERMEDIARIO = 512;

/** @llmdoc hc_count. */
inline constexpr int HC_RAMOS = 4;
/** @llmdoc hc_lowrank. */
inline constexpr int HC_POSTO = 256;

/** @llmdoc ple_embed_dim. */
inline constexpr int PLE_DIM = 2048;
/** @llmdoc ple_conv_kernel_size. */
inline constexpr int PLE_CONV = 4;
/** @llmdoc ngram_size. */
inline constexpr int ENGRAM_ORDEM = 3;
/** @llmdoc heads_per_ngram. */
inline constexpr int ENGRAM_CABECAS_POR_ORDEM = 8;
/** @llmdoc ngram_vocab_size_base. */
inline constexpr int ENGRAM_BASE = 10000000;
/** @llmdoc make_ngram_vocab_size_divisible_by. */
inline constexpr int ENGRAM_DIVISOR_VOCABULARIO = 512;
/** @llmdoc split_ngram_parts. */
inline constexpr int ENGRAM_PARTES = 128;

/** @llmdoc vocab_size. */
inline constexpr int VOCABULARIO = 248320;
/** @llmdoc max_position_embeddings (o motor parte com os mesmos contextos do Qwen3.8, até 262144). */
inline constexpr int CONTEXTO_NATIVO = 1048576;
/** @llmdoc mtp_num_hidden_layers. */
inline constexpr int MTP_CAMADAS = 1;

}  // namespace dimensoes_modelo
