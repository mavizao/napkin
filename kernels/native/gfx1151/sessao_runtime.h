// ABI C da sessão HIP; buffers e estados são recursos residentes do chamador.
// Responsabilidades: declarar os exports mk_* da sessão (alocação, captura, replay síncrono e em lote, latch) e as
// estruturas de resultado trocadas com o HOST; o lote pode ser fechado (fim e auditoria enfileirados) antes da cerca.
// @package megakernel.native.gfx1151
// @llmdoc Implementação em sessao_runtime.cpp; os argumentos dos kernels de lote (megakernel::lote) vêm de
//   runtime_hip.h, compartilhados com persistente.hip.
#pragma once
#include "runtime_hip.h"
#include "leitura_lote.h"
#include "captura_host.h"
#include <cstddef>

namespace megakernel {
struct ResultadoSessao {
    uint32_t erro_runtime, grid, blocos_por_mp, multiprocessadores;
    uint32_t registros, shared_bytes, concluidas;
    float tempo_ms;
};
struct EstatisticasArena {
    uint64_t bytes_logicos,bytes_reservados,tentativas_malloc,reservas_logicas,bloco_bytes,limite_bytes;
};
static_assert(sizeof(EstatisticasArena)==48);
static_assert(sizeof(ResultadoSessao)==32);
static_assert(offsetof(ResultadoSessao,tempo_ms)==28);
// LOTE-TF: lote parado num TIMEOUT_FILA/TIMEOUT_RESIDENCIA relançável (mk_lote_concluir_recuperavel).
struct FalhaLoteTF {
    uint32_t recuperavel;  // 1 = o chamador refaz a partir de `lancamento`; 0 = lote concluído sem erro
    uint32_t lancamento;   // ordinal (0..) do lançamento que armou o latch, na ordem de mk_replay_enfileirar
    uint32_t erro;         // ErroRuntime desse lançamento
    uint32_t lancamentos;  // lançamentos enfileirados no lote
};
static_assert(sizeof(FalhaLoteTF)==16);
}

#define MK_API __attribute__((visibility("default")))
extern "C" {
// Consulta pura antes de criar HIP; opt-in requer parser proprietario compativel.
MK_API uint32_t mk_limite_tarefas();
MK_API int mk_configurar_limite_tarefas(void* sessao,uint32_t limite);
// R35 opt-in: 0 = margem D-022 (sondados/2, padrao); 1 = todos os sondados.
MK_API int mk_configurar_grid_operacional(void* sessao,uint32_t politica);
MK_API void* mk_criar(const char* modulo_path);
MK_API void mk_destruir(void* sessao);
// Recusa teardown após transporte emitido sem fence confirmado; owner retido.
MK_API int mk_destruir_verificado(void* sessao);
MK_API uint64_t mk_alocar(void* sessao,uint64_t nbytes);
// Opt-in UMA: somente bancos readonly do caller; estados continuam em hipMalloc.
MK_API int mk_configurar_mapeadas(void* sessao,uint64_t limite_bytes);
MK_API uint64_t mk_alocar_mapeado(void* sessao,uint64_t nbytes);
// ABI32: HOST solicitado/orcado4KiB, device hipMalloc, tentativas hipHostMalloc.
MK_API int mk_estatisticas_mapeadas(void* sessao,uint64_t* quatro_campos);
// Opt-in somente antes das primeiras allocations/leases/capturas. Bloco0 conserva
// hipMalloc por tensor; limite físico inclui slack/padding dos pais agrupados.
// Não modifica arenas privadas de metadata, Estado ou parâmetros do modelo.
MK_API int mk_configurar_arena(void* sessao,uint64_t bloco_bytes,uint64_t limite_bytes);
MK_API int mk_estatisticas_arena(void* sessao,megakernel::EstatisticasArena* resultado);
MK_API int mk_escrever(void* sessao,uint64_t endereco,const void* dados,uint64_t nbytes);
MK_API int mk_ler(void* sessao,uint64_t endereco,void* dados,uint64_t nbytes);
// Transporte GPU para allocation da sessão; source/stream emprestados até fence.
// Não materializa F32 em HOST nem aloca pesos fora do owner. Prazo15s.
MK_API int mk_copiar_cuda(void* sessao,uint64_t destino,uint64_t origem,
    uint64_t nbytes,uint64_t stream_produtor);
// Leitura D2D para allocation externa; caller retém destino até o mesmo fence15s.
// Origem pertence à sessão e replay síncrono deve estar concluído, sem lease ATOM.
MK_API int mk_ler_cuda(void* sessao,uint64_t destino,uint64_t origem,
    uint64_t nbytes,uint64_t stream_destino);
// Opt-in D2D: ABI24 do reader existente; todas faixas antes emissão/fence15s.
MK_API int mk_ler_cuda_lote(void* sessao,uint64_t destino,
    const megakernel::leitura::LeituraGPU* leituras,uint32_t quantidade,
    uint64_t destino_bytes,uint64_t stream_destino);

// Tabela HOST; destino só é publicado após todas as cópias concluírem.
MK_API int mk_ler_varios(void* sessao,const megakernel::leitura::LeituraGPU* leituras,
    uint32_t quantidade,void* destino,uint64_t destino_bytes);
// catálogo é HOST [nbuffers,512] contendo endereços GPU residentes; vazio=nullptr/0.
// Um lançamento do programa estático armado por mk_calibracao_cadeia (consumido aqui); sem ele, recusa.
// Uploads em executar são somente descritores/controles/metadados de catálogo; seed sem efeito (ABI).
// Spin finito LIMITE_ESPERA_PADRAO (captura_host.h; gfx1151: 0,4 s por espera), 128 threads por CTA; nenhuma entrada/oracle é enviado aqui.
MK_API int mk_executar(void* sessao,const char* grafo_bin,uint64_t nbytes,
    const megakernel::VinculoGPU* bindings,uint32_t nbuffers,
    const uint64_t* catalogo_flat,uint64_t ncat,uint32_t seed,
    megakernel::ResultadoSessao* resultado);
// Aloca/copia metadata somente uma vez. A captura não executa o modelo; o grafo replayável
// nasce em mk_captura_cadeia (programa estático). PedidoCaptura: flags 0, seed sem efeito (ABI).
// O handle pertence à sessão; replay mantém args/endereço/grid fixos.
MK_API void* mk_capturar(void* sessao,const char* grafo_bin,uint64_t nbytes,
    const megakernel::VinculoGPU* bindings,uint32_t nbuffers,
    const uint64_t* catalogo_flat,uint64_t ncat,uint32_t seed,
    const megakernel::PedidoCaptura* pedido);
MK_API int mk_replay(void* sessao,void* grafo,megakernel::ResultadoSessao* resultado);
// Instancia o executável HIP (e cria o stream) de uma captura com programa estático, sem lançar; o primeiro
// mk_replay/mk_replay_enfileirar deixa de pagar o hipGraphInstantiate. Idempotente.
MK_API int mk_instanciar(void* sessao,void* grafo);
// Lote de replays (D-MI350-12): abre o lote no stream do chamador (latch conferido limpo uma vez).
MK_API int mk_lote_iniciar(void* sessao,uint64_t stream);
// Enfileira um lançamento de captura simples no stream do lote, sem cerca, leitura D2H nem relançamento.
MK_API int mk_replay_enfileirar(void* sessao,void* grafo,uint64_t stream);
// LOTE-PREPARO: como mk_replay_enfileirar, com as entradas do lançamento (até 2 escritas + 1 cópia no HSACO legado
// mk_copias_lancamento de 128 B, ou até MAX_ESCRITAS_LOTE + MAX_COPIAS_LOTE quando o HSACO exporta mk_copias_lancamento_v2).
MK_API int mk_replay_enfileirar_entradas(void* sessao,void* grafo,uint64_t stream,
    const megakernel::lote::EntradasLoteGPU* entradas);
// A1.3a: devolve 1 se o módulo HSACO carregado exporta mk_copias_lancamento_v2 (ABI ampliada 8 escritas + 4 cópias),
// 0 quando apenas a ABI legada mk_copias_lancamento (128 B, 2 escritas + 1 cópia) está presente.
MK_API int mk_sessao_entradas_lote_v2(void* sessao);
// LOTE-FECHADO: enfileira no stream do lote a marca `fim` e as leituras da auditoria, sem esperar; depois dele o
// lote recusa lançamentos e só aceita mk_lote_concluir/mk_lote_concluir_recuperavel, que então só esperam e auditam.
MK_API int mk_lote_fechar(void* sessao,uint64_t stream);
// Uma cerca no stream do lote e a auditoria do último lançamento de cada captura usada, mais o latch.
// Falha invalida todas as capturas do lote; TIMEOUT dentro do lote não é relançado aqui.
MK_API int mk_lote_concluir(void* sessao,uint64_t stream,megakernel::ResultadoSessao* resultado);
// Como mk_lote_concluir; num TIMEOUT_FILA/RESIDENCIA cujo lançamento é identificável (instantâneo LOTE-TF da sessão
// ou último da captura) e relançável (relancamento_seguro), rearma o latch, mantém as capturas válidas e devolve o
// ordinal em `falha`.
MK_API int mk_lote_concluir_recuperavel(void* sessao,uint64_t stream,megakernel::ResultadoSessao* resultado,
    megakernel::FalhaLoteTF* falha);
MK_API int mk_destruir_graph(void* sessao,void* grafo);
MK_API uint64_t mk_controle_graph(void* sessao,void* grafo);
// Plano HOST estático: childgraphs e auxiliares MTP, unidos por dependências.
// ConfigMTP64B está em allocation GPU da sessão e é lida uma vez na composição.
MK_API void* mk_compor_mtp(void* sessao,const megakernel::PassoGraph* passos,
    uint32_t quantidade,uint64_t config_mtp);
// Mensagem válida até a próxima chamada que modificar o erro da mesma sessão.
// nullptr recupera erro de mk_criar, registrado em thread_local.
MK_API const char* mk_erro(void* sessao);
}
