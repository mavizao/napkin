// ABI C da sessão HIP nativa (NAPKIN / gfx1151): gestão de arenas/faixas, cópias e janelas de lote.
// Responsabilidades: declarar os exports mk_* da sessão usados pelos executores nativos da biblioteca compartilhada
// (criação/destruição, alocação na arena e em memória mapeada, leitura/escrita H2D/D2H/D2D, abertura/fechamento/
// conclusão de lotes no stream HIP e diagnóstico de erro).
// @package megakernel.native.gfx1151
// @llmdoc Implementação em sessao_runtime.cpp. Toda a execução de kernels reside diretamente nos executores nativos
//   compilados na biblioteca compartilhada (`napkin-engine.dll` / `libnapkin-engine.so`).
#pragma once
#include "runtime_hip.h"
#include "leitura_lote.h"
#include <cstddef>

namespace megakernel {
struct ResultadoSessao {
    uint32_t erro_runtime, grid, blocos_por_mp, multiprocessadores;
    uint32_t registros, shared_bytes, concluidas;
    float tempo_ms;
};
struct EstatisticasArena {
    uint64_t bytes_logicos, bytes_reservados, tentativas_malloc, reservas_logicas, bloco_bytes, limite_bytes;
};
static_assert(sizeof(EstatisticasArena) == 48);
static_assert(sizeof(ResultadoSessao) == 32);
static_assert(offsetof(ResultadoSessao, tempo_ms) == 28);
struct FalhaLoteTF {
    uint32_t recuperavel;
    uint32_t lancamento;
    uint32_t erro;
    uint32_t lancamentos;
};
static_assert(sizeof(FalhaLoteTF) == 16);
}

#define MK_API __attribute__((visibility("default")))
extern "C" {
MK_API uint32_t mk_limite_tarefas();
MK_API void* mk_criar();
MK_API void mk_destruir(void* sessao);
MK_API int mk_destruir_verificado(void* sessao);
MK_API uint64_t mk_alocar(void* sessao, uint64_t nbytes);
MK_API int mk_configurar_mapeadas(void* sessao, uint64_t limite_bytes);
MK_API uint64_t mk_alocar_mapeado(void* sessao, uint64_t nbytes);
MK_API int mk_estatisticas_mapeadas(void* sessao, uint64_t* quatro_campos);
MK_API int mk_configurar_arena(void* sessao, uint64_t bloco_bytes, uint64_t limite_bytes);
MK_API int mk_estatisticas_arena(void* sessao, megakernel::EstatisticasArena* resultado);
MK_API int mk_escrever(void* sessao, uint64_t endereco, const void* dados, uint64_t nbytes);
MK_API int mk_ler(void* sessao, uint64_t endereco, void* dados, uint64_t nbytes);
MK_API int mk_copiar_cuda(void* sessao, uint64_t destino, uint64_t origem,
                          uint64_t nbytes, uint64_t stream_produtor);
MK_API int mk_ler_cuda(void* sessao, uint64_t destino, uint64_t origem,
                       uint64_t nbytes, uint64_t stream_destino);
MK_API int mk_ler_cuda_lote(void* sessao, uint64_t destino,
                            const megakernel::leitura::LeituraGPU* leituras, uint32_t quantidade,
                            uint64_t destino_bytes, uint64_t stream_destino);
MK_API int mk_ler_varios(void* sessao, const megakernel::leitura::LeituraGPU* leituras,
                         uint32_t quantidade, void* destino, uint64_t destino_bytes);
MK_API int mk_lote_iniciar(void* sessao, uint64_t stream);
MK_API int mk_lote_fechar(void* sessao, uint64_t stream);
MK_API int mk_lote_concluir(void* sessao, uint64_t stream, megakernel::ResultadoSessao* resultado);
MK_API int mk_lote_concluir_recuperavel(void* sessao, uint64_t stream, megakernel::ResultadoSessao* resultado,
                                        megakernel::FalhaLoteTF* falha);
MK_API const char* mk_erro(void* sessao);
}
