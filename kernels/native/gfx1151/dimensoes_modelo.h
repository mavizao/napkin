// Dimensões do modelo servido pelo MK395 num lugar só, para os dois modelos suportados: o Qwen3.8-Flash-Next
// (`qwen4_exp`, padrão) e o Qwen4-35B-A3B (`qwen4_moe`).
//
// Responsabilidades:
//   - incluir o arquivo de bases do modelo (`modelos/<modelo>.h`, com os valores do `text_config` do checkpoint) pela
//     escolha de `modelos/modelo_escolhido.h`: sem macro nenhuma, o Qwen3.8-Flash-Next; com
//     MK395_MODELO_QWEN4_35B_A3B, o Qwen4-35B-A3B;
//   - derivar das bases as larguras e os deslocamentos que o código usa (largura das hyper-connections, linhas do
//     in_proj da GDN, linhas da entrada da atenção, linhas do roteador e parcelas do MoE, cabeças e largura do Engram),
//     sempre por expressão das bases;
//   - ser a fonte única também dos geradores Python, que leem este arquivo por `modelo/dimensoes_modelo.py`.
//
// Forma das linhas (o leitor Python depende dela): cada constante é uma linha
// `inline constexpr int NOME = expressão;`, com a expressão feita só de inteiros, de nomes definidos antes (aqui ou
// no arquivo de bases), de parênteses e de `+`, `-`, `*` e `/` (divisão inteira; as que precisam ser exatas têm
// static_assert no fim). Nada de tipo diferente de int aqui: quem precisa de uint32_t ou uint64_t converte no próprio
// namespace, com o tipo que o código dele já usava. Os static_assert da seção de coerência são uma linha cada, na
// forma `static_assert(A % B == 0, "…");`, `static_assert(A == B, "…");` ou `static_assert(A >= B, "…");`, com A e B
// nomes ou expressões da mesma gramática: o leitor Python confere os mesmos. Diretivas aceitas aqui: só `#pragma once`
// e a linha `#include "modelos/modelo_escolhido.h"`, que o leitor Python troca pelo arquivo de bases do modelo pedido,
// sem avaliar diretiva condicional; a macro de cada modelo é MK395_MODELO_ seguido do nome do arquivo em maiúsculas.
//
// Acrescentar um modelo da mesma arquitetura é escrever o arquivo de bases dele (os mesmos nomes, na mesma ordem),
// pôr um ramo em `modelos/modelo_escolhido.h` e a entrada em `modelo/modelos_suportados.py`, e gerar de novo as formas
// (programas da grade, da NPU e as tabelas de ladrilhos); as derivadas acompanham.
//
// @package megakernel.native.gfx1151
// @llmdoc Só constantes, sem código: entra no motor, no residente e nas provas de CPU. A única inclusão
//     é a da escolha do arquivo de bases do modelo. As derivadas repetem a conta que cada operador fazia com literais (por
//     exemplo 16480 = 10240 + 6144 + 2 × 48 no in_proj da GDN); os static_assert do fim só conferem as divisões que
//     precisam ser exatas e as coincidências que o motor usa (a saída comum do misturador e o banco de projeção
//     comum); nenhum prende o valor de uma base.
#pragma once

// ---------------------------------------------------------------------------------------------------------------
// Bases (text_config do checkpoint), por modelo
// ---------------------------------------------------------------------------------------------------------------

#include "modelos/modelo_escolhido.h"

namespace dimensoes_modelo {

// ---------------------------------------------------------------------------------------------------------------
// Derivadas
// ---------------------------------------------------------------------------------------------------------------

/** @llmdoc Camadas de atenção completa do tronco (CAMADAS / INTERVALO_ATENCAO). */
inline constexpr int CAMADAS_ATENCAO = CAMADAS / INTERVALO_ATENCAO;
/** @llmdoc Camadas GDN do tronco. */
inline constexpr int CAMADAS_GDN = CAMADAS - CAMADAS_ATENCAO;
/** @llmdoc Índice da camada do MTP nos bancos e nas tabelas por camada (a seguinte à última do tronco). */
inline constexpr int CAMADA_MTP = CAMADAS;

/** @llmdoc Largura do estado das hyper-connections: HC_RAMOS ramos de OCULTO. */
inline constexpr int HC_LARGURA = HC_RAMOS * OCULTO;
/** @llmdoc Elementos BF16 entre tokens do banco normado do prefill: os quatro ramos e 256 bytes de folga. HC_LARGURA dá
 *  linhas múltiplas de 4 KiB, que começam todas no mesmo canal de memória; a folga espalha as linhas pelos canais. */
inline constexpr int PASSO_NORMADO = HC_LARGURA + 128;
/** @llmdoc Elementos BF16 entre tokens da ativação de entrada da GDN e da QSA no prefill: OCULTO e 256 bytes de folga, pelo
 *  mesmo motivo. A entrada do MoE, a do mixer final e a cedida à NPU continuam com linhas seguidas. */
inline constexpr int PASSO_ENTRADA_DENSA = OCULTO + 128;
/** @llmdoc Linhas da projeção baixa das hyper-connections: o posto mais uma porta por ramo. */
inline constexpr int HC_LINHAS_BAIXO = HC_POSTO + HC_RAMOS;

/** @llmdoc Largura de Q e de K da GDN (cabeças QK × dimensão). */
inline constexpr int GDN_DIM_QK = GDN_CABECAS_QK * GDN_DIM_CABECA;
/** @llmdoc Largura de V da GDN (cabeças V × dimensão); é o K do out_proj. */
inline constexpr int GDN_DIM_V = GDN_CABECAS_V * GDN_DIM_CABECA;
/** @llmdoc Canais da conv da GDN, q, k e v juntos; é também o deslocamento de z no in_proj. */
inline constexpr int GDN_CANAIS_CONV = 2 * GDN_DIM_QK + GDN_DIM_V;
/** @llmdoc Primeira linha das portas (dois blocos de GDN_CABECAS_V linhas) no in_proj, depois de z. */
inline constexpr int GDN_LINHA_PORTAS = GDN_CANAIS_CONV + GDN_DIM_V;
/** @llmdoc Linhas do in_proj da GDN: q, k, v, z e as duas portas por cabeça V. */
inline constexpr int GDN_LINHAS_ENTRADA = GDN_LINHA_PORTAS + 2 * GDN_CABECAS_V;
/** @llmdoc Cabeças V da GDN por cabeça QK (repeat_interleave do q e do k). */
inline constexpr int GDN_V_POR_QK = GDN_CABECAS_V / GDN_CABECAS_QK;

/** @llmdoc Largura da saída da atenção completa (cabeças Q × dimensão); é o K do o_proj. */
inline constexpr int ATENCAO_DIM = ATENCAO_CABECAS_Q * ATENCAO_DIM_CABECA;
/** @llmdoc Largura de K (e de V) da atenção completa. */
inline constexpr int ATENCAO_DIM_KV = ATENCAO_CABECAS_KV * ATENCAO_DIM_CABECA;
/** @llmdoc Linhas de q com a porta de saída no começo da entrada da atenção; é o deslocamento de k. */
inline constexpr int ATENCAO_LINHAS_Q_PORTA = 2 * ATENCAO_DIM;
/** @llmdoc Deslocamento de v na entrada da atenção. */
inline constexpr int ATENCAO_DESLOCAMENTO_V = ATENCAO_LINHAS_Q_PORTA + ATENCAO_DIM_KV;
/** @llmdoc Deslocamento do index_qk_proj (cabeças do indexador mais a chave) na entrada da atenção. */
inline constexpr int ATENCAO_DESLOCAMENTO_INDEXADOR = ATENCAO_DESLOCAMENTO_V + ATENCAO_DIM_KV;
/** @llmdoc Linhas do index_qk_proj: as cabeças de consulta e as de chave do indexador. */
inline constexpr int INDEXADOR_LINHAS = (INDEXADOR_CABECAS + INDEXADOR_CABECAS_KV) * INDEXADOR_DIM_CABECA;
/** @llmdoc Linhas da entrada da atenção completa: q com porta, k, v e o indexador. */
inline constexpr int ATENCAO_LINHAS_ENTRADA = ATENCAO_DESLOCAMENTO_INDEXADOR + INDEXADOR_LINHAS;
/** @llmdoc Cabeças Q por cabeça KV (GQA). */
inline constexpr int ATENCAO_Q_POR_KV = ATENCAO_CABECAS_Q / ATENCAO_CABECAS_KV;
/** @llmdoc Capacidade do anel de `raw_key_cache` em tokens (32 KiB/camada BF16): cobre qualquer janela de decode
 *  especulativo com rollback (M<=8) e a cauda incompleta de 1..3 tokens entre blocos de prefill sem corrida. */
inline constexpr int QSA_ANEL_RAW_TOKENS = 128;
/** @llmdoc Máscara de índice circular do anel de `raw_key_cache` (`pos & QSA_ANEL_RAW_MASCARA`). */
inline constexpr int QSA_ANEL_RAW_MASCARA = QSA_ANEL_RAW_TOKENS - 1;
/** @llmdoc Elementos BF16 do anel de `raw_key_cache` por camada QSA (128 × INDEXADOR_DIM_CABECA = 16.384). */
inline constexpr uint64_t QSA_ANEL_RAW_ELEMENTOS = uint64_t(QSA_ANEL_RAW_TOKENS) * uint64_t(INDEXADOR_DIM_CABECA);
/** @llmdoc Bytes físicos do anel de `raw_key_cache` por camada QSA (32.768 B, múltiplo de 256 B). */
inline constexpr uint64_t QSA_ANEL_RAW_BYTES = QSA_ANEL_RAW_ELEMENTOS * 2ull;
static_assert((QSA_ANEL_RAW_TOKENS & QSA_ANEL_RAW_MASCARA) == 0 && QSA_ANEL_RAW_TOKENS >= 128,
              "raw_key_cache ring must be a power of two >= 128 tokens");
static_assert(QSA_ANEL_RAW_BYTES % 256ull == 0, "raw_key_cache ring aligned to 256 B");

/** @llmdoc Índice do expert compartilhado nos bancos (o seguinte ao último roteado). */
inline constexpr int MOE_INDICE_COMPARTILHADO = EXPERTS;
/** @llmdoc Linhas do roteador com a do shared_expert_gate; também os blocos de expert por camada nos bancos. */
inline constexpr int MOE_LINHAS_ROTEADOR = EXPERTS + 1;
/** @llmdoc Parcelas por token na combinação do MoE: os roteados e o compartilhado. */
inline constexpr int MOE_PARCELAS = TOPK + 1;

/** @llmdoc Largura comum da saída do misturador de tokens (GDN antes do out_proj e atenção antes do o_proj): o
 *  prefill grande guarda as duas num banco só e as passa por uma densa de K único, e a NPU tem uma projeção "saida"
 *  só. Vale ATENCAO_DIM, com a coerência GDN_DIM_V == ATENCAO_DIM conferida no fim. */
inline constexpr int SAIDA_MISTURADOR = ATENCAO_DIM;
/** @llmdoc Linhas do banco de projeção de entrada comum à GDN e à atenção no prefill grande: o maior dos dois, que
 *  hoje é o da GDN (conferido no fim). */
inline constexpr int PROJECAO_ENTRADA_LINHAS = GDN_LINHAS_ENTRADA;

/** @llmdoc Cabeças da tabela Engram: as de cada ordem de n-grama, da ordem 2 até ENGRAM_ORDEM. */
inline constexpr int ENGRAM_CABECAS = (ENGRAM_ORDEM - 1) * ENGRAM_CABECAS_POR_ORDEM;
/** @llmdoc Largura de uma linha da tabela Engram (elementos por cabeça; 160 no Qwen3.8 e 128 no Qwen4): as cabeças
 *  juntas formam o embedding de PLE_DIM que entra no PLE. */
inline constexpr int ENGRAM_LARGURA = PLE_DIM / ENGRAM_CABECAS;

/** @llmdoc Linhas da base da cabeça podada do draft: a seleção fixa do pacote, comum às vagas e quantizada em MXFP4. */
inline constexpr int DRAFT_PODADA_BASE = 65536;
/** @llmdoc Linhas da cauda INT8 da cabeça podada, privada da vaga e refeita a cada prompt. */
inline constexpr int DRAFT_PODADA_CAUDA = 4224;

// ---------------------------------------------------------------------------------------------------------------
// Coerência
// ---------------------------------------------------------------------------------------------------------------

static_assert(CAMADAS % INTERVALO_ATENCAO == 0, "the layers close in groups of the full attention interval");
static_assert(GDN_CABECAS_V % GDN_CABECAS_QK == 0, "the GDN V heads repeat the QK evenly");
static_assert(ATENCAO_CABECAS_Q % ATENCAO_CABECAS_KV == 0, "the attention Q heads split the KV evenly");
static_assert(GDN_DIM_V == ATENCAO_DIM, "the GDN output and the attention output share the bank and the dense of SAIDA_MISTURADOR");
static_assert(GDN_LINHAS_ENTRADA >= ATENCAO_LINHAS_ENTRADA, "the PROJECAO_ENTRADA_LINHAS bank covers both inputs");
static_assert(PLE_DIM % ENGRAM_CABECAS == 0, "the PLE embedding is split entirely across the Engram heads");
static_assert(MROPE_SECAO_T + MROPE_SECAO_H + MROPE_SECAO_W == ROPE_DIM / 2, "the M-RoPE sections cover the RoPE frequencies");

}  // namespace dimensoes_modelo
