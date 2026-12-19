// Contrato host/device de processo. Ponteiros nao entram no arquivo MKG1.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "grafo_abi.h"
#include <cstddef>

namespace megakernel {
struct VinculoGPU {
    uint64_t endereco, elementos;
    uint32_t dtype, imutavel;
};
static_assert(sizeof(VinculoGPU) == 24);
// Controle do child, zerado no início de cada lançamento. Linha 0 (128 B): os contadores que o host confere
// (cabeca/cauda/concluidas/publicadas == ntarefas, residentes == grid, offsetof(erro)==12). Linhas 1..4: um
// contador de chegada da residência por grupo de CTAs (blockIdx%4, P5-ENTRADA), cada um na sua linha de 128 B.
struct ControleGPU {
    uint32_t cabeca, cauda, concluidas, erro, residentes, publicadas, esperas, reservado;
    uint32_t preenchimento0[24];
    uint32_t chegadas_grupo[4][32];
};
static_assert(sizeof(ControleGPU) == 640 && offsetof(ControleGPU, chegadas_grupo) == 128,
              "ControleGPU: linha 0 e quatro linhas de chegada de 128 B");
static_assert(offsetof(ControleGPU, erro) == 12, "ControleGPU: erro no deslocamento 12");
enum class ErroRuntime : uint32_t {
    NENHUM = 0, TIMEOUT_RESIDENCIA = 1, TIMEOUT_FILA = 2,
    FILA_EXCEDIDA = 3, TAREFA_REPETIDA = 4, DESCRITOR_INVALIDO = 5,
    OPCODE_NAO_IMPLEMENTADO = 6, CONTADOR_INVALIDO = 7
};
// ABI112 (kernarg do persistente e LDS EXTERNA dos corpos QSA, que guardam o ConfigRuntime inteiro): reservado_abi*
// ocupam as posições 3, 4, 6, 7 e 8, ficam nulos e mantêm o tamanho e os deslocamentos dos demais campos.
struct ConfigRuntime {
    const TarefaGPU* tarefas;
    const AcessoGPU* acessos;
    const ParametroGPU* parametros;
    const void* reservado_abi0;
    const void* reservado_abi1;
    const VinculoGPU* vinculos;
    const void *reservado_abi2, *reservado_abi3, *reservado_abi4;
    uint32_t* visitas;
    ControleGPU* controle;
    // Tabela plana [buffer_id, expert_id 0..511]. Zero recusa expert ausente.
    // Perfis sem catálogo passam nullptr. Ponteiros pertencem somente ao processo.
    const uint64_t* enderecos_experts;
    uint32_t ntarefas, nbuffers, limite_espera, somente_residencia;
};
static_assert(sizeof(ConfigRuntime) == 112);
} // namespace megakernel

// DEF-A3 (R34): latch de erro entre children persistentes da mesma Sessao.
//
// Contrato host/device mantido neste header (closure Linux27). Um único LatchErroGPU vive como variável global do módulo persistente
// (`mk_latch_erro_global`, uma instância por hipModuleLoad, isto é, por Sessao).
// Todos os children capturados pela Sessao (alvo, draft, grupos do encaixe,
// passos do composto MTP) leem o mesmo latch, sem ponteiro novo no ConfigRuntime
// (ABI112 preservada) e sem sincronização de host no meio do replay.
//
// Protocolo (aplicado por persistente.hip; simulado em CPU pelos testes):
// 1. entrada: o líder de cada CTA lê o latch antes da residência (no
//    PROLOGO-ENXUTO, junto com a chegada: pe_residencia em despacho_r57.h).
//    Latch armado => o child não executa nem publica nada; o
//    ControleGPU local recebe ERRO_LATCH_ANTERIOR (o primeiro CTA conta o child
//    e suas tarefas).
// 2. antes de cada entrada do programa: o líder para se o erro local estiver
//    armado (despacho_r57.h, calib_obter_cadeia).
// 3. disparo: o primeiro erro de contrato/execução do child (falhar, timeout de
//    residência ou de espera, descritor) arma o latch com código, tarefa e o
//    endereço do ControleGPU do child (identidade do child para o host).
//
// D-R32-1: NaN/inf são valores numéricos e seguem o Original; nunca chamam
// falhar() e portanto nunca armam o latch. Só ErroRuntime de contrato/execução.
// A sonda de residência (somente_residencia) não lê nem arma o latch.
// O latch é pegajoso: só o host o rearma (mk_latch_rearmar), depois de ler o
// diagnóstico (mk_latch_ler). Replays síncronos (mk_replay/mk_executar) recusam
// latch armado antes do lançamento e o rearmam depois de entregar o erro.
#if defined(__HIPCC__) || defined(__HIP__)
#define MK_LATCH_HD __host__ __device__
#else
#define MK_LATCH_HD
#endif

namespace megakernel::latch {
struct LatchErroGPU {
    uint32_t erro;            // primeiro ErroRuntime de contrato/execução; 0 = limpo
    uint32_t tarefa;          // tarefa do primeiro erro ou SEM_TAREFA
    uint64_t controle;        // endereço do ControleGPU (frame) do child que disparou
    uint64_t tarefas_puladas; // soma de ntarefas dos children pulados na entrada
    uint32_t children_pulados;// children que encontraram o latch armado na entrada
    uint32_t interrompidos;   // children parados no meio pelo latch de outro child
};
static_assert(sizeof(LatchErroGPU)==32,"LatchErroGPU ABI32");
inline constexpr uint32_t SEM_TAREFA=0xffffffffu;
// Código local (ControleGPU.erro) do child pulado/interrompido. Fora do enum
// ErroRuntime (0..7) e nunca promovido ao latch: o primeiro erro é preservado.
inline constexpr uint32_t ERRO_LATCH_ANTERIOR=8;
inline constexpr const char* SIMBOLO="mk_latch_erro_global";
// ABI HOST de mk_latch_ler: latch lido mais a identidade resolvida pela Sessao.
struct DiagnosticoLatch {
    uint32_t erro, tarefa;
    uint64_t controle;        // ControleGPU do child que disparou (0 se limpo)
    uint64_t grafo;           // handle mk_capturar do child (0 se não resolvido)
    uint64_t tarefas_puladas;
    uint32_t children_pulados, interrompidos;
    uint32_t ordinal;         // posição do child em Sessao::capturas ou SEM_TAREFA
    uint32_t opcode;          // opcode da tarefa (origem readonly) ou SEM_TAREFA
};
static_assert(sizeof(DiagnosticoLatch)==48,"DiagnosticoLatch ABI48");

// A = política de atômicos: device usa __hip_atomic escopo agente; a simulação
// CPU usa operações sequenciais. As funções são o protocolo inteiro.
template<class A> MK_LATCH_HD inline bool armado(const LatchErroGPU* l) {
    return l && A::carregar(&l->erro)!=0;
}
// Arma o latch com o primeiro erro. Erro 0 ou ERRO_LATCH_ANTERIOR não arma.
template<class A> MK_LATCH_HD inline bool disparar(LatchErroGPU* l,uint32_t erro,uint32_t tarefa,uint64_t controle) {
    if(!l || !erro || erro==ERRO_LATCH_ANTERIOR) return false;
    if(!A::trocar(&l->erro,0,erro)) return false;
    A::guardar(&l->tarefa,tarefa);
    A::guardar64(&l->controle,controle);
    return true;
}
// Entrada do child (líder de cada CTA). true => pular o child inteiro.
template<class A> MK_LATCH_HD inline bool entrar(LatchErroGPU* l,uint32_t* erro_local,uint32_t ntarefas) {
    if(!armado<A>(l)) return false;
    if(A::trocar(erro_local,0,ERRO_LATCH_ANTERIOR)) {
        A::somar(&l->children_pulados,1);
        A::somar64(&l->tarefas_puladas,ntarefas);
    }
    return true;
}
} // namespace megakernel::latch

// R39 (workspace QSA): parciais F32 da atenção split (configuração Original)
// num workspace global por CTA, em vez de um array privado por lane (264 B de
// scratch por lane em todo child persistente). Mesmo padrão do latch: uma
// variável do módulo (`mk_qsa_parciais_global`)
// que o host localiza por hipModuleGetGlobal; a ABI112
// do ConfigRuntime não muda.
//
// Ownership: a Sessao aloca o buffer (Arena própria, nunca em `faixas`, logo
// nunca vinculável por uma lista de tarefas) e publica {base, ctas} antes de qualquer
// lançamento persistente, dimensionado pelo maior grid operacional da sessão.
// Crescer publica um buffer novo; os anteriores ficam retidos até a Sessao
// fechar (um child em voo nunca perde a memória que leu).
// Layout por CTA: [particao 0..PARTES_MAX)[dimensao 0..DIM) F32; a CTA b usa
// base + b*FLOATS_POR_CTA. Uma tarefa por vez por CTA (o scheduler separa
// tarefas com __threadfence+__syncthreads): a área não é compartilhada entre
// tarefas concorrentes. Bounds: o validador da tarefa (thread 0 da CTA que vai
// executar) recusa a atenção split se base==0 ou blockIdx.x>=ctas.
// Os corpos QSA só rodam dentro do persistente e usam sempre este global.
namespace megakernel::qsa_parciais {
struct WorkspaceGPU {
    uint64_t base;            // endereço device do buffer; 0 = não publicado
    uint32_t ctas;            // CTAs cobertas (blockIdx.x < ctas)
    uint32_t floats_por_cta;  // FLOATS_POR_CTA (conferido pelo device)
};
static_assert(sizeof(WorkspaceGPU)==16,"WorkspaceGPU ABI16");
inline constexpr uint32_t PARTES_MAX=33;   // n==2051, família validada: ativos<=33
inline constexpr uint32_t DIM=256;
inline constexpr uint32_t FLOATS_POR_CTA=PARTES_MAX*DIM;
inline constexpr const char* SIMBOLO="mk_qsa_parciais_global";
} // namespace megakernel::qsa_parciais

// LOTE-PREPARO: argumentos (por valor) do kernel mk_copias_lancamento (persistente.hip), que o HOST lança no stream do
// lote antes de um grafo enfileirado (sessao_runtime.cpp, enfileirar_lancamento) e no fim do grafo de cada captura no
// lugar dos nós de cópia. Tudo em palavras de 4 bytes; endereços device como uint64_t (0 = parte ausente).
//  - GuardaLoteGPU (LOTE-TF): instantâneo condicional do lançamento anterior da mesma captura. Só grava se o latch
//    está armado por essa captura (latch.controle == controle) e o controle do frame ainda traz o mesmo erro, isto é,
//    se o lançamento anterior dela foi o que falhou; senão não escreve nada. O destino recebe CabecalhoInstantaneoLote,
//    o ControleGPU e os registros RegistroCalib[n] do frame.
//  - EntradasLoteGPU: até MAX_ESCRITAS_LOTE escritas imediatas (bytes vindos nos próprios argumentos) e até
//    MAX_COPIAS_LOTE cópias device→device; EntradasLoteGPULegado guarda o leiaute antigo de duas escritas e uma cópia.
namespace megakernel::lote {
struct GuardaLoteGPU {
    uint64_t latch;          // LatchErroGPU da sessão (o do módulo base)
    uint64_t controle;       // ControleGPU do frame da captura; 0 = sem instantâneo
    uint64_t registros;      // RegistroCalib[n] do frame (cadeia_saida), alinhado a 16
    uint64_t registros_q;    // registros em vetores de 16 bytes
    uint64_t destino;        // CabecalhoInstantaneoLote + ControleGPU + registros, alinhado a 16
    uint32_t ordinal;        // ordinal no lote do lançamento anterior da captura
    uint32_t serie;          // série do lote aberto (nunca 0)
};
static_assert(sizeof(GuardaLoteGPU)==48,"GuardaLoteGPU ABI48");
struct EscritaLoteGPU {
    uint64_t destino;        // endereço device alinhado a 4; 0 = escrita ausente
    uint32_t palavras;       // 1..8
    uint32_t reservado;
    uint32_t dados[8];
};
static_assert(sizeof(EscritaLoteGPU)==48,"EscritaLoteGPU ABI48");
struct CopiaLoteGPU {
    uint64_t destino, origem;  // endereços device alinhados a 4 (a 16 com vetores); destino 0 = cópia ausente
    uint64_t palavras;         // palavras de 4 bytes
    uint32_t vetores;          // 1 = destino, origem e palavras alinhados a 16 bytes: cópia em vetores de 16 bytes
    uint32_t reservado;
};
static_assert(sizeof(CopiaLoteGPU)==32,"CopiaLoteGPU ABI32");
inline constexpr uint32_t MAX_ESCRITAS_LOTE = 8u;
inline constexpr uint32_t MAX_COPIAS_LOTE = 4u;

struct EntradasLoteGPULegado {
    EscritaLoteGPU escritas[2];
    CopiaLoteGPU copia;
};
static_assert(sizeof(EntradasLoteGPULegado) == 128u, "EntradasLoteGPULegado ABI128");

struct EntradasLoteGPU {
    EscritaLoteGPU escritas[MAX_ESCRITAS_LOTE];
    CopiaLoteGPU copias[MAX_COPIAS_LOTE];
};
static_assert(sizeof(EntradasLoteGPU) == MAX_ESCRITAS_LOTE * 48u + MAX_COPIAS_LOTE * 32u, "EntradasLoteGPU ABI");
static_assert(sizeof(EntradasLoteGPU) <= 1024u, "EntradasLoteGPU cabe no limite de kernarg sem spill");

/**
 * Entrada de dispersão para consolidar escritas pequenas do verify num único kernel (A1.3b).
 * @llmdoc Cada entrada grava `palavras` u32 lidos de `pacote + offset_palavras` em `destino`.
 */
struct EntradaDispersaoVerifyGPU {
    uint64_t destino;         ///< endereço device alinhado a 4 B
    uint32_t offset_palavras; ///< deslocamento em u32 no pacote contíguo
    uint32_t palavras;        ///< quantidade de u32 a copiar
};
static_assert(sizeof(EntradaDispersaoVerifyGPU) == 16u, "EntradaDispersaoVerifyGPU ABI16");
struct CabecalhoInstantaneoLote {
    uint32_t serie, ordinal, erro, reservado;
};
static_assert(sizeof(CabecalhoInstantaneoLote)==16,"CabecalhoInstantaneoLote ABI16");
inline constexpr uint32_t PALAVRAS_ESCRITA_MAXIMAS=8;
inline constexpr const char* SIMBOLO_KERNEL="mk_copias_lancamento";
inline constexpr const char* SIMBOLO_KERNEL_V2="mk_copias_lancamento_v2";
} // namespace megakernel::lote
