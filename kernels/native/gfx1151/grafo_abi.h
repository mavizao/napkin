// Gerado por grafo/abi.py. Nao editar manualmente.
#pragma once
#include <cstdint>
namespace megakernel {
constexpr uint32_t VERSAO_GRAFO = 1;
enum class Opcode : uint32_t {
    EMBEDDING = 1,
    NORMA = 2,
    GEMM = 3,
    HC_ATIVAR = 4,
    HC_MISTURAR = 5,
    HC_INJETAR = 6,
    PLE_HASH = 7,
    PLE_GATHER = 8,
    PLE_GATE = 9,
    CONVOLUCAO = 10,
    PLE_RESIDUAL = 11,
    GDN_PREPARAR = 12,
    GDN_ATUALIZAR = 13,
    GDN_GATE = 14,
    QSA_PREPARAR = 15,
    QSA_CACHE = 16,
    QSA_COMPRIMIR = 17,
    QSA_PONTUAR = 18,
    QSA_SELECIONAR = 19,
    QSA_ATENDER = 20,
    MOE_ROTEAR = 21,
    MLP_ATIVAR = 22,
    MOE_REDUZIR = 23,
    GEMM_PARCIAL = 24,
    SOMAR_PARCIAIS = 25,
    ARGMAX_PARCIAL = 26,
    ARGMAX = 27,
    PUBLICAR_ESTADO = 28,
    FIM = 29,
    SOMAR = 30,
    COPIAR = 31,
    PUBLICAR_COMPRIMENTO = 32,
    GDN_RECONSTRUIR = 33,
};
enum class Parametro : uint32_t {
    M = 1,
    N = 2,
    K = 3,
    SLOT = 4,
    FP8 = 5,
    ENTRADA_ISOLADA = 6,
    GEMMA = 7,
    HC = 8,
    HIDDEN = 9,
    NGRAM = 10,
    HEADS_NGRAM = 11,
    KERNEL = 12,
    DILATACAO = 13,
    CANAIS = 14,
    K_INICIO = 15,
    K_QUANTIDADE = 16,
    PARTES = 17,
    HEADS_K = 18,
    HEADS_V = 19,
    DIM_K = 20,
    DIM_V = 21,
    ROTARY = 22,
    CONTEXTO = 23,
    PAGINA = 24,
    COMPRESSAO = 25,
    TAMANHO = 26,
    GRUPOS = 27,
    BUDGET = 28,
    SELECIONADOS = 29,
    HEAD_KV = 30,
    DIM = 31,
    EXPERTS = 32,
    TOPK = 33,
    ORDEM_EXPERT_CRESCENTE = 34,
    EPS_BITS = 35,
    EOS = 36,
    VOCAB = 37,
    BASE_PLE = 38,
    PLE_EMBED = 39,
    HEADS_Q = 40,
    HEADS_KV = 41,
    HEADS_INDICE = 42,
    DIM_INDICE = 43,
    THETA_BITS = 44,
    ROPE_DESLOCAMENTO = 45,
    CONTEXTO_BUFFER = 46,
    LOTE_BUFFER = 47,
    ACEITES_BUFFER = 48,
    QSA_KV_SPLITS = 49,
    QSA_BLOCK_N = 50,
    CORPO = 51,
};
enum class TipoDado : uint32_t {
    F32 = 1,
    BF16 = 2,
    FP8 = 3,
    I32 = 4,
    I64 = 5,
};
struct TarefaGPU {
    uint32_t id, opcode;
    int32_t camada, requisicao, cabeca;
    uint32_t inicio, quantidade, deps_inicio, deps_quantidade;
    uint32_t acessos_inicio, acessos_quantidade, parametros_inicio, parametros_quantidade, flags;
    uint32_t flops_lo, flops_hi, lidos_lo, lidos_hi, gravados_lo, gravados_hi;
    uint32_t reservados[12];
};
static_assert(sizeof(TarefaGPU) == 128);
struct AcessoGPU {
    uint32_t buffer, modo;
    uint32_t inicio_lo, inicio_hi, quantidade_lo, quantidade_hi, volume_lo, volume_hi;
};
static_assert(sizeof(AcessoGPU) == 32);
struct ParametroGPU { uint32_t id, valor_lo, valor_hi; };
static_assert(sizeof(ParametroGPU) == 12);
} // namespace megakernel
