// Diagnóstico do TIMEOUT_FILA no programa estático do gfx1151.
// Responsabilidades: contrato HOST/device das marcas por CTA e por lane que abandona o poll;
// símbolos separados do estado do modelo, sem LDS adicional e sem modificar o prazo ou o latch.
// @package megakernel.native.gfx1151
// @llmdoc O prólogo do mesmo grafo zera as marcas antes do persistente. O HOST confere a primeira
//   execução e lê as marcas dos erros antes de qualquer relançamento. Tempos são ticks REALTIME da GPU.
//   MK_DIAGNOSTICO_MOE opt-in acrescenta por wave as fronteiras do gate+up M1/L25/TAMANHO1:
//   0 antes de carregar x, 1 cargas/stores LDS emitidos, 2 após barreira, 3 antes do gate,
//   4 resultado gate disponível (dependência de ag[0]), 5 antes do up, 6 resultado up disponível (au[0]),
//   7 antes do store da saída, 8 stores emitidos, 9 após a barreira já existente.
//   Não há nova fence/espera; emissão não significa conclusão de memória. Registra o último item da última
//   tarefa elegível de cada wave. Ticks entre waves não medem ocupação nem tempo ativo do hardware.
#pragma once
#include <cstdint>
#ifndef MK_DIAGNOSTICO_ESPERA
#define MK_DIAGNOSTICO_ESPERA 0
#endif
#ifndef MK_DIAGNOSTICO_MOE
#define MK_DIAGNOSTICO_MOE 0
#endif
#if MK_DIAGNOSTICO_MOE && !MK_DIAGNOSTICO_ESPERA
#error "Diagnostico MOE exige diagnostico de espera no HOST e no core"
#endif
namespace megakernel::diagnostico_espera {
inline constexpr uint32_t CTAS_MAXIMAS=1024, LANES_POLL=64, ONDAS_MOE=4, ETAPAS_MOE=10;
// Vínculo do manifesto decode M1 integrado; o HOST confere nome, id, tipo e forma antes do replay.
inline constexpr uint32_t VINCULO_ATIVACAO_MOE_L25=1446;
inline constexpr const char* NOME_ATIVACAO_MOE_L25="L25.mlp_hyper_connection.mix.saida";
inline constexpr const char* SIMBOLO_CTAS="mk_marcas_CTA";
inline constexpr const char* SIMBOLO_POLL="mk_marcas_poll";
/** Fronteiras REALTIME da última tarefa/item gate+up M1/L25 de uma wave, sem estimar tempo ativo. */
struct MarcaCorpoMOE {
    uint64_t etapas[ETAPAS_MOE];
    uint32_t tarefa, item, identidade, reservado;
};
struct MarcaCTA {
    uint64_t entrada, saida, controle, identidade;
#if MK_DIAGNOSTICO_MOE
    MarcaCorpoMOE corpos_MOE[ONDAS_MOE];
#endif
};
struct MarcaPoll {
    uint64_t inicio, abandono;
    uint32_t tarefa, pai, valor, erro_observado;
};
static_assert(sizeof(MarcaCorpoMOE)==96 && sizeof(MarcaCTA)==(MK_DIAGNOSTICO_MOE ? 416 : 32) &&
              sizeof(MarcaPoll)==32,"ABI do diagnostico de espera");
#if MK_DIAGNOSTICO_MOE
/**
 * Registra uma fronteira do corpo sem nova espera ou barreira.
 * @param etapa índice da fronteira no contrato ETAPAS_MOE
 * @param tarefa tarefa do programa estático
 * @param item item slot/ladrilho dessa tarefa
 * @return void
 * @llmdoc Somente a primeira lane de cada wave grava; a etapa zero inicia novo registro e limpa as seguintes.
 */
__device__ void registrar_etapa_MOE(uint32_t etapa,uint32_t tarefa,uint32_t item);
#endif
}
