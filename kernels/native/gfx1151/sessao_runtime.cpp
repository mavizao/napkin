// Sessão Windows/HIP com tensors persistentes; cada lista de tarefas (MKG1) roda pelo programa estático de produção.
// Responsabilidades: exports mk_* da sessão (criação, alocação, admissão HOST da lista, captura com o programa
// estático anexado e replay, mk_executar do programa armado por mk_calibracao_cadeia, latch DEF-A3).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: compilado inteiro no mk395_host do Windows (host_win) e na receita do core (sessao_runtime.so).
#include "constantes_producao.h"  // valores de produção do alvo (D-MI300-29)
#include "dimensoes_modelo.h"  // dimensões do modelo servido (escopo global, antes dos cabeçalhos incluídos em namespace)
#define NOMINMAX
#define MEGAKERNEL_SESSAO_EXPORTAR
#include "sessao_runtime.h"
#include "hip_plataforma.h"
#include "grafo_host.h"
#include "mtp_capturado.h"
#include "vinculo_gguf.h"
#include "ple_linhas_residentes.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <utility>
#include <type_traits>
#include <chrono>
#include <thread>
#include <cstdio>
#include <ctime>
#include <map>
#include "alvo_gpu.h"  // MK_ALVO_WALLCLOCK_KHZ (diagnostico_espera_cadeia)
#include "calibracao.h"
#include "diagnostico_espera.h"
#include "prof_tarefa.h"
namespace {
// PROF-TAREFA: cópia GPU das tarefas com os slots do descritor resolvido (bit 1); g.tarefas e o MKG1 ficam intactos.
std::vector<megakernel::TarefaGPU> tarefas_gpu(const std::vector<megakernel::TarefaGPU>& tarefas,
                                               const std::vector<megakernel::AcessoGPU>& acessos,
                                               const std::vector<megakernel::VinculoGPU>& v) {
    auto r=tarefas;
    for(auto& t:r) megakernel::prof_tarefa::resolver(t,acessos.data(),acessos.size(),v.data(),uint32_t(v.size()));
    return r;
}
}  // namespace
#define MK_TAREFAS_GPU0(g,v) tarefas_gpu((g).tarefas,(g).acessos,(v))
#define MK_TAREFAS_GPU(g,v) MK_TAREFAS_GPU0(g,v)

using namespace megakernel;
using namespace megakernel::host;
struct LeiturasAuditoriaLote;  // LOTE-FECHADO: guardada no lote fechado (Sessao::LoteReplays::fechamento)
namespace {
thread_local std::string erro_criacao;
#if defined(MK_HC_RESIDUAL_BF16)
void admitir_residuais_hc(const GrafoHost&,const std::vector<VinculoGPU>&);
#endif
void admitir_norma_hc(const GrafoHost&,const std::vector<VinculoGPU>&);
void admitir_normas_hc_compostas(const GrafoHost&,const std::vector<VinculoGPU>&);
void admitir_hc_composto(const GrafoHost&,const std::vector<VinculoGPU>&);
// R33: admissao unica da lista composta (admissao_composta.h): despacho por faixa
// de CORPO para HC U2, GDN U3, PLE U3b, QSA U4, MoE U5 e saida/MTP U6.
bool lista_composta(const GrafoHost&);
void admitir_composto(const GrafoHost&,const std::vector<VinculoGPU>&);
// Recibo HOST de uma sonda real; não compartilha controles/graphs ou sessões.
struct ChaveResidencia {
    hipCtx_t contexto=nullptr;
    int device=-1;
    hipModule_t modulo=nullptr;
    hipFunction_t funcao=nullptr;
    uint32_t mps=0,informados=0,registros=0,shared=0;
    uint32_t bloco=128,shared_dinamico=0,limite_espera=0;
    uint64_t grid_maximo=0;
    bool operator==(const ChaveResidencia& b) const {
        return contexto==b.contexto && device==b.device && modulo==b.modulo && funcao==b.funcao &&
            mps==b.mps && informados==b.informados && registros==b.registros && shared==b.shared &&
            bloco==b.bloco && shared_dinamico==b.shared_dinamico && limite_espera==b.limite_espera &&
            grid_maximo==b.grid_maximo;
    }
};
struct ResidenciaComprovada { ChaveResidencia chave; uint32_t sondados=0; };
struct CacheResidenciaSessao {
    std::vector<ResidenciaComprovada> recibos;
    void invalidar() { recibos.clear(); }
    uint32_t consultar(const ChaveResidencia& chave) {
        for (const auto& r:recibos) if (r.chave.contexto!=chave.contexto ||
                r.chave.device!=chave.device || r.chave.modulo!=chave.modulo) {
            invalidar(); return 0;
        }
        for (auto it=recibos.begin();it!=recibos.end();++it) if(it->chave.funcao==chave.funcao) {
            if(it->chave==chave && it->sondados>0 && it->sondados<=chave.informados) return it->sondados;
            recibos.erase(it); return 0;
        }
        return 0;
    }
    void registrar(const ChaveResidencia& chave,uint32_t sondados) {
        if(!sondados || sondados>chave.informados) {
            invalidar();exigir(false,"Recibo de residencia sem sucesso verificado");
        }
        consultar(chave);
        for(auto& r:recibos) if(r.chave.funcao==chave.funcao) { r={chave,sondados}; return; }
        recibos.push_back({chave,sondados});
    }
};
struct Captura {
    Arena recursos;
    ConfigRuntime origem{}, frame{};
    hipStream_t stream=nullptr;
    hipGraph_t grafo=nullptr;  // criado por mk_captura_cadeia (programa estático) ou mk_compor_mtp
    hipGraphExec_t executavel=nullptr;
    hipFunction_t funcao=nullptr;
    uint32_t informados=0,sondados=0,operacionais=0,registros=0,shared=0,grid=0;
    bool invalido=false, composto=false;
    // B2W2: captura servida pelo módulo alternativo da Sessao (mk_captura_usar_alt; exige o programa estático).
    // SERVING-AVULSOS2: 0 = módulo base; k (1..ALT_MAXIMO) = alts[k-1] (um módulo por classe de forma).
    uint32_t alt=0;
    // DEF-A3: latch da Sessao (variável do módulo) só para diagnóstico HOST.
    latch::LatchErroGPU* latch=nullptr;
    std::vector<Captura*> filhos;
    uint32_t* erro_mtp=nullptr;
    std::vector<uint32_t> visitas;
    // E-SERVING: programa estático anexado (mk_captura_cadeia). Descritor ativo/inativo da própria captura (128 B
    // cada); o grafo copia o ativo para mk_calibracao_global antes do lançamento e o inativo depois.
    void* cadeia_desc=nullptr;
    uint64_t cadeia_nacessos=0,cadeia_nparametros=0;
    uint64_t cadeia_band=0,cadeia_band_bytes=0,cadeia_saida=0,cadeia_saida_bytes=0;
    // TIMEOUT-FILA (diagnóstico HOST, só no caminho de falha): cópia HOST do descritor da cadeia anexada, para ler o
    // programa, os pais, as bandeiras e os registros do lançamento que falhou (diagnostico_espera_cadeia).
    calibracao::DestinoCalib cadeia_d{};
    // TIMEOUT-FILA (relançamento do passo): por tarefa, 1 = executá-la de novo no mesmo passo pode mudar o resultado
    // (grava faixa lida antes dela na ordem do grafo, ou que ela mesma lê); calculado em mk_capturar
    // (calcular_repeticao_insegura).
    std::vector<uint8_t> repeticao_insegura;
    // Símbolos opcionais do core de diagnóstico; não pertencem ao estado mutável do modelo.
    void* marcas_CTA=nullptr;
    void* marcas_poll=nullptr;
    bool marcas_conferidas=false;
    uint64_t tentativas_diagnostico=0;
    // PROLOGO-ENXUTO (D-MI350-12): o módulo da cadeia exporta mk_prologo_enxuto; o persistente não publica residentes nem
    // cabeca/cauda/publicadas no forward de produção, e auditar_forward confere erro, concluidas e visitas.
    bool enxuto=false;
    ~Captura() {
        if(stream) hipStreamSynchronize(stream);
        if(cadeia_desc) hipFree(cadeia_desc);
        if(executavel) hipGraphExecDestroy(executavel);
        if(grafo) hipGraphDestroy(grafo);
        if(stream) hipStreamDestroy(stream);
    }
};
struct Sessao {
    Arena tensores;
    leitura::LeitorLote leitor;
    std::vector<std::pair<uint64_t,uint64_t>> faixas;
    std::vector<std::pair<uint64_t,uint64_t>> faixas_ple_host;
    // Tabelas de páginas são verificadas uma vez e ficam congeladas na sessão.
    std::vector<std::pair<uint64_t,uint64_t>> tabelas;
    hipModule_t modulo=nullptr;
    hipFunction_t funcao=nullptr;
    // DEF-A3: `mk_latch_erro_global` do módulo; compartilhado por todos os children.
    latch::LatchErroGPU* latch=nullptr;
    // B2W2 (opt-in, mk_modulo_alt_carregar): segundo módulo (mesmas fontes, outra ocupação) para capturas escolhidas
    // pelo caller (ex.: target B2 com 2 waves/SIMD). Compilado com MK_LATCH_EXTERNO: o latch efetivo é o deste
    // módulo base (ponteiro publicado na carga). Workspace QSA, residência e descritor de cadeia próprios.
    // SERVING-AVULSOS2: até ALT_MAXIMO módulos alternativos (índice 1..ALT_MAXIMO; o 1 é o do mk_modulo_alt_carregar),
    // cada um com o mesmo latch externo, workspace QSA, residência e descritor de cadeia próprios.
    struct ModuloAlt {
        hipModule_t modulo=nullptr;
        hipFunction_t funcao=nullptr;
        uint32_t blocos=0;
        qsa_parciais::WorkspaceGPU* qsa_parciais=nullptr;
        uint32_t qsa_parciais_ctas=0;
    };
    static constexpr uint32_t ALT_MAXIMO=2;
    ModuloAlt alts[ALT_MAXIMO];
    // R39: `mk_qsa_parciais_global` do módulo (nullptr: binário sem atenção split)
    // e o buffer publicado nele, dimensionado pelo maior grid operacional da
    // sessão. Owner único: esta Arena (fora de `faixas`, nunca vinculável).
    qsa_parciais::WorkspaceGPU* qsa_parciais_global=nullptr;
    uint32_t qsa_parciais_ctas=0;
    Arena qsa_parciais_buffers;
    // Programa estático publicado por mk_calibracao_cadeia em mk_calibracao_global e ainda não consumido pelo
    // mk_executar seguinte (o único executor fora de captura).
    bool cadeia_armada=false;
    hipEvent_t comeco=nullptr,fim=nullptr;
    hipStream_t transporte=nullptr;
    std::string falha_transporte;
    uint32_t mps=0,informados=0,sondados=0,operacionais=0,registros=0,shared=0;
    // D-022: pool operacional = metade dos blocos/MP sondados (margem contra a
    // admissao intermitente observada apos >250 rodadas). R35: o opt-in
    // explicito mk_configurar_grid_operacional(1) usa todos os sondados, para
    // contexto declarado exclusivo (child composto unico trabalho da GPU).
    uint32_t divisor_operacional=2;
    // R57 (A/B de grid): politica 2/3 fixam 1/2 CTAs por MP (limitado aos sondados).
    uint32_t blocos_fixos=0;
    CacheResidenciaSessao residencia;
    CacheResidenciaSessao residencia_alt[ALT_MAXIMO];  // B2W2: recibos de cada módulo alternativo (o cache invalida por módulo)
    uint32_t limite_tarefas=100000;
    std::string erro;
    std::mutex mutex;
    // R38 (proposta a, opt-in mk_configurar_arena_capturas): descritores de todas as
    // capturas sub-alocados em blocos da sessão em vez de 1 hipMalloc por child. As
    // faixas de children destruídos (ou de capturas que falharam) só voltam ao fechar
    // a sessão; as estatísticas as informam como bytes mortos.
    Arena recursos_capturas;
    bool arena_capturas=false;
    std::vector<std::unique_ptr<Captura>> capturas;
    // P3-GAP (opt-in): cópia assíncrona do latch DEF-A3 para memória pinned, coletada depois
    // (mk_latch_emitir/mk_latch_coletar). Uma emissão pendente por vez.
    latch::LatchErroGPU* latch_host=nullptr;
    hipEvent_t latch_evento=nullptr;
    bool latch_emitido=false;
    // LOTE-REPLAYS (D-MI350-12): lançamentos enfileirados num único stream entre mk_lote_iniciar e mk_lote_concluir,
    // sem cerca nem auditoria por lançamento. Enquanto aberto, os eventos comeco/fim e o latch pertencem ao lote.
    struct LoteReplays {
        bool ativo=false;
        uint64_t stream=0;
        uint32_t serie=0;  ///< série deste lote (nunca 0), gravada no instantâneo LOTE-TF
        std::vector<Captura*> capturas;  ///< capturas distintas, na ordem do primeiro lançamento no lote
        std::vector<Captura*> sequencia;  ///< captura de cada lançamento, na ordem de mk_replay_enfileirar
        uint64_t lancamentos=0;
        /// LOTE-FECHADO (mk_lote_fechar): posições das leituras da auditoria já enfileiradas atrás da marca `fim`;
        /// nulo = lote ainda aceita lançamentos e a conclusão enfileira `fim` e auditoria ela mesma.
        std::shared_ptr<const ::LeiturasAuditoriaLote> fechamento;
    } lote;
    uint32_t series_lote=0;  ///< última série atribuída por mk_lote_iniciar
    // RESIDENCIA-ENXUTA: lotes seguidos devolvidos como relançáveis por TIMEOUT_RESIDENCIA (o chamador refaz num lote
    // novo); volta a 0 em toda conclusão que não devolve um relançamento por residência.
    uint32_t relancamentos_residencia=0;
    // LOTE-TF: instantâneo device (CabecalhoInstantaneoLote + ControleGPU + maiores registros de uma captura) que o
    // kernel mk_copias_lancamento grava só para o lançamento que armou o latch, quando a mesma captura volta a lançar
    // no lote (o prólogo dela zeraria controle e registros). Dimensionado em anexar_cadeia; zerado ao crescer.
    void* instantaneo=nullptr;
    uint64_t instantaneo_bytes=0;
    // LOTE-PREPARO: kernel mk_copias_lancamento (ABI legada 128 B) e mk_copias_lancamento_v2 (ABI ampliada 512 B, opcional).
    hipFunction_t copias_lancamento=nullptr;
    hipFunction_t copias_lancamento_v2=nullptr;
    // AUDITORIA-ANTECIPADA: a conclusão do lote e cada lançamento do mk_replay (captura simples) enfileiram, atrás da
    // marca `fim`, as leituras D2H do latch e do controle e das visitas do último lançamento de cada captura para esta
    // memória HOST fixada, e esperam um evento só; a auditoria lê daqui em vez de uma hipMemcpy síncrona por campo
    // (cada uma, uma ida e volta da GPU parada).
    void* auditoria_host=nullptr;
    uint64_t auditoria_bytes=0;
    hipEvent_t auditoria_evento=nullptr;
    // LATCH-CONFERIDO: `chamadas` conta as chamadas mk_* da sessão (em `chamada`); `latch_limpo_na_chamada` é o
    // número da chamada cuja conclusão de lote leu o latch limpo depois da cerca (0 = nenhuma). O mk_lote_iniciar da
    // chamada imediatamente seguinte dispensa a releitura síncrona do latch.
    uint64_t chamadas=0;
    uint64_t latch_limpo_na_chamada=0;
    ~Sessao() {
        // Lote aberto: os grafos enfileirados ainda podem ler descritores das capturas destruídas abaixo.
        if (lote.ativo) hipStreamSynchronize(reinterpret_cast<hipStream_t>(lote.stream));
        if (instantaneo) hipFree(instantaneo);
        while(!capturas.empty())capturas.pop_back();
        if (latch_evento) { hipEventSynchronize(latch_evento); hipEventDestroy(latch_evento); }
        if (latch_host) hipHostFree(latch_host);
        // As leituras da auditoria terminam antes do evento dela; esperá-lo antes de liberar a memória fixada.
        if (auditoria_evento) { hipEventSynchronize(auditoria_evento); hipEventDestroy(auditoria_evento); }
        if (auditoria_host) hipHostFree(auditoria_host);
        if (transporte) hipStreamDestroy(transporte);
        if (comeco) hipEventDestroy(comeco);
        if (fim) hipEventDestroy(fim);
        for (auto& a:alts) if (a.modulo) hipModuleUnload(a.modulo);
        if (modulo) hipModuleUnload(modulo);
    }
    bool possui(uint64_t endereco,uint64_t bytes) const {
        if (!endereco || bytes>std::numeric_limits<size_t>::max()) return false;
        for (auto faixa:faixas) if (endereco>=faixa.first && endereco-faixa.first<=faixa.second &&
            bytes<=faixa.second-(endereco-faixa.first)) return true;
        return controle_interno(endereco,bytes);
    }
    bool controle_interno(uint64_t endereco,uint64_t bytes) const {
        if(!endereco || bytes>sizeof(ControleGPU))return false;
        for(const auto& c:capturas) if(!c->composto && c->frame.controle) {
            uint64_t base=reinterpret_cast<uint64_t>(c->frame.controle);
            if(endereco>=base && endereco-base<=sizeof(ControleGPU) && bytes<=sizeof(ControleGPU)-(endereco-base))return true;
        }
        return false;
    }
    void resumo(ResultadoSessao& out) const {
        out.grid=operacionais*mps; out.blocos_por_mp=operacionais; out.multiprocessadores=mps;
        out.registros=registros; out.shared_bytes=shared;
    }
};
// GraphExec standalone pertence ao child; wrappers usam somente seu hipGraph.
// Nunca destruir graph/IR/controles enquanto adapter/parent ainda os referenciam.
void instanciar_standalone(Captura& c) {
    exigir(c.grafo && !c.invalido,"Grafo standalone ausente/invalido");
    if(!c.composto && !c.stream)hip(hipStreamCreateWithFlags(&c.stream,hipStreamNonBlocking));
    if(!c.executavel)hip(hipGraphInstantiate(&c.executavel,c.grafo,nullptr,nullptr,0));
}
void aposentar_standalone(Sessao&,Captura& c) {
    if(c.composto || (!c.executavel && !c.stream))return;
    // Fence e handles do standalone; falha mantém o handle ainda não destruído.
    if(c.stream)hip(hipStreamSynchronize(c.stream));
    if(c.executavel){hip(hipGraphExecDestroy(c.executavel));c.executavel=nullptr;}
    if(c.stream){hip(hipStreamDestroy(c.stream));c.stream=nullptr;}
}
// Negocia apenas a capacidade realmente compilada do parser proprietário.
constexpr uint32_t limite_parser() {
    return std::is_invocable_v<decltype(&carregar_grafo_bytes),const std::vector<char>&,uint32_t>?LIMITE_TAREFAS_MAXIMO:100000;
}
template<class Parser> GrafoHost carregar_admitido(Parser parser,const std::vector<char>& raw,uint32_t limite) {
    if constexpr(std::is_invocable_v<Parser,const std::vector<char>&,uint32_t>)return parser(raw,limite);
    else {exigir(limite==100000,"Parser legado nao admite full48");return parser(raw);}
}
Sessao& obter(void* ptr) { exigir(ptr!=nullptr,"Sessao nula"); return *static_cast<Sessao*>(ptr); }
/**
 * Corpo comum dos exports mk_*: trava a sessão, conta a chamada e converte exceção em código de erro.
 *
 * @tparam F função que recebe a sessão
 * @param ptr sessão
 * @param f trabalho da chamada
 * @return int 0 em sucesso; −1 com o erro registrado na sessão (ou em erro_criacao para sessão nula)
 * @throws nada: toda exceção vira código de erro
 * @llmdoc A contagem (`chamadas`) é a de LATCH-CONFERIDO: o mk_lote_iniciar só dispensa a releitura do latch quando
 *   é a chamada imediatamente seguinte à conclusão de lote que o leu limpo.
 */
template<class F> int chamada(void* ptr,F&& f) {
    if (!ptr) { erro_criacao="Sessao nula"; return -1; }
    auto& s=*static_cast<Sessao*>(ptr); std::lock_guard<std::mutex> guard(s.mutex);
    ++s.chamadas;  // LATCH-CONFERIDO: toda chamada conta, também a que falha
    try {
        s.erro.clear();
        hip(hipSetDevice(0)); f(s); return 0;
    }
    catch (const std::exception& e) { s.residencia.invalidar(); s.erro=e.what(); return -1; }
    catch (...) { s.residencia.invalidar(); s.erro="Falha nativa desconhecida"; return -1; }
}
uint64_t bytes_binding(const VinculoGPU& b) {
    if (ple_linhas::tipo(b.dtype)) {
        exigir(ple_linhas::valido(b),"Binding PLE residente exige span fisico readonly alinhado");
        return ple_linhas::bytes(b);
    }
    if (gguf_vinculos::tipo(b.dtype)) {
        exigir(gguf_vinculos::valido(b),"Binding GGUF deve ser readonly, alinhado e conter blocos integrais");
        return gguf_vinculos::bytes(b.dtype,b.elementos);
    }
    const uint64_t elem=bytes_elemento(b.dtype);
    exigir(elem && b.elementos<=UINT64_MAX/elem,"Binding legacy excede tipo/span");
    return b.elementos*elem;
}
// <admissao-bindings-host> R39: classificacao e admissao HOST dos bindings por tipo de lista,
// sem estado de sessao (o harness CPU do encaixe extrai este trecho literalmente).
struct ClassesBindings {bool u3=false,ple_publicacao_conv=false,recon_native=false,norma_gdn=false;};
ClassesBindings admitir_bindings_host(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    // R33: lista com algum CORPO fora da faixa HC (0..2) e admitida somente pela
    // admissao unica do composto (faixas 3..69; >=70 recusado alto); as
    // admissoes especializadas abaixo nao se aplicam. Sem CORPO>=3 implicito.
    const bool u3=lista_composta(g);
    if(u3)admitir_composto(g,v);
    // Exceção exclusiva do destino BF16 do publisher conv. Os controles
    // vivos (slots/aceites/forks/PAD) continuam validados no dispatch Native.
    const bool ple_publicacao_conv=v.size()==8 && !v[2].imutavel && v[2].dtype==2 &&
        g.tarefas.size()==2 && g.tarefas[0].opcode==uint32_t(Opcode::PUBLICAR_ESTADO);
    if(ple_publicacao_conv) {
        const auto& t=g.tarefas[0];const auto& fim=g.tarefas[1];
        exigir(g.nbuffers==8 && t.id==0 && t.acessos_inicio==0 && t.acessos_quantidade==8 &&
            g.acessos.size()==8 && !t.deps_quantidade &&
            t.parametros_inicio<=g.parametros.size() &&
            t.parametros_quantidade<=g.parametros.size()-t.parametros_inicio,
            "Publisher conv BF16 exige lista/bindings fechados");
        const uint64_t m=parametro_host(g,t,Parametro::M),req=parametro_host(g,t,Parametro::PARTES),
            cap=parametro_host(g,t,Parametro::CONTEXTO),write=parametro_host(g,t,Parametro::K_QUANTIDADE);
        exigir(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==2 && req>=1 && req<=8 &&
            (req==1 ? (m==1 || m==4) : (m==req || m==4*req)) &&
            (cap==9 || cap==12) && (write==9 || write==cap),
            "Publisher conv BF16 exige subtipo2/B1-8/T1,T4/history9,MTP3");
        const uint64_t n[]={m*dimensoes_modelo::GDN_CANAIS_CONV,req*dimensoes_modelo::GDN_CANAIS_CONV*cap,v[2].elementos,
            req+1,req,req,req,req};
        exigir(v[2].elementos && v[2].elementos%(dimensoes_modelo::GDN_CANAIS_CONV*cap)==0,
            "Pool conv BF16 exige slots completos de10240 canais");
        for(uint32_t i=0;i<8;++i) {
            const auto& a=g.acessos[i];
            const uint64_t start=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32),
                count=uint64_t(a.quantidade_lo)|(uint64_t(a.quantidade_hi)<<32);
            exigir(v[i].dtype==(i<3?2u:4u) && v[i].imutavel==(i==2?0u:1u) &&
                v[i].elementos==n[i] && a.buffer==i && a.modo==(i==2?3u:1u) &&
                start==0 && count==n[i],"Dtype/readonly/span compacto do publisher conv divergente");
        }
        exigir(fim.id==1 && fim.opcode==uint32_t(Opcode::FIM) && !fim.acessos_quantidade &&
            fim.deps_inicio==0 && fim.deps_quantidade==1 && g.deps.size()==1 && g.deps[0]==0,
            "FIM do publisher conv deve aguardar publicação única");
    }
    const bool recon_native=!u3 && std::any_of(g.tarefas.begin(),g.tarefas.end(),[](const auto& t){return t.opcode==uint32_t(Opcode::GDN_RECONSTRUIR);});
    if(recon_native) {
        exigir(g.nbuffers==11 && v.size()==11,("Lista Native committed exige11 bindings; grafo="+
            std::to_string(g.nbuffers)+" recebidos="+std::to_string(v.size())).c_str());
        // slot_idx tem uma entrada por request; o builder concatena480
        // tarefas por request e publica um único FIM para todos os heads.
        const uint64_t requests=v[5].elementos;
        exigir(requests>=1 && requests<=8 && g.tarefas.size()==480*requests+1,
            ("Lista Native committed exige B1-8 e tarefas=480*B+1; Bslot="+
             std::to_string(requests)+" tarefas_recebidas="+std::to_string(g.tarefas.size())).c_str());
        exigir(v[10].elementos==requests*48*128*128,
            ("Scratch Native committed elementos esperados="+std::to_string(requests*48*128*128)+
             " recebidos="+std::to_string(v[10].elementos)).c_str());
        for(unsigned i=0;i<11;++i) {
            exigir((i>=5 || v[i].imutavel) && (i<6 || !v[i].imutavel),"Readonly/packs Native committed divergentes");
            exigir(i==0 ? (v[i].dtype==1 || v[i].dtype==2) : v[i].dtype==uint32_t(i==1 || i==2 || (i>=6 && i<=8) ? 2 : i==4 || i==5 ? 4 : 1),"Dtype Native committed divergente");
        }
        for(size_t i=0;i+1<g.tarefas.size();++i) {
            const auto t=g.tarefas[i];const uint64_t phase=parametro_host(g,t,Parametro::ENTRADA_ISOLADA,UINT64_MAX);
            exigir(t.opcode==uint32_t(Opcode::GDN_RECONSTRUIR) && phase<=2 && t.cabeca>=0 && t.cabeca<48 &&
                t.requisicao==i/480,"BF16 mutavel exige tarefas33 do request correspondente");
        }
        exigir(g.tarefas.back().opcode==uint32_t(Opcode::FIM),"FIM Native committed exigido");
    }
    // R39: a norma GDN avulsa e reconhecida pelo opcode (GDN_GATE), nao so pela contagem
    // de bindings: o grupo HC so-injetar do encaixe nivel 2+ (combine da camada 0 antes do
    // PLE: X, raw, bloco, X') tambem tem 4 bindings BF16 com o ultimo gravavel.
    const bool norma_gdn=!u3 && v.size()==4 && v[3].dtype==2 && !v[3].imutavel &&
        !g.tarefas.empty() && g.tarefas[0].opcode==uint32_t(Opcode::GDN_GATE);
    if(norma_gdn) {
        exigir(g.nbuffers==4 && v[0].dtype==2 && v[1].dtype==2 && v[2].dtype==2 &&
            v[0].imutavel && v[1].imutavel && v[2].imutavel && v[2].elementos==128 &&
            v[0].elementos==v[1].elementos && v[0].elementos==v[3].elementos &&
            v[0].elementos%6144==0 && v[0].elementos>=6144 && v[0].elementos<=32*6144,
            ("Norma GDN exige BF16 M1-32/48x128 readonly; x_elementos="+
             std::to_string(v[0].elementos)+" z_elementos="+std::to_string(v[1].elementos)+
             " w_elementos="+std::to_string(v[2].elementos)+" y_elementos="+std::to_string(v[3].elementos)+
             " esperado_x_z_y=6144*M,1<=M<=32; esperado_w=128").c_str());
        for(unsigned i=0;i<4;++i) {
            exigir(v[i].endereco && v[i].endereco<=UINT64_MAX-v[i].elementos*2,"Span GDN invalido");
            for(unsigned j=0;j<i;++j)exigir(!(v[i].endereco<v[j].endereco+v[j].elementos*2 &&
                v[j].endereco<v[i].endereco+v[i].elementos*2),"Alias norma GDN recusado");
        }
        const uint32_t rows=uint32_t(v[0].elementos/128);
        exigir(g.tarefas.size()==rows+1 && g.acessos.size()==rows*4,"Lista norma GDN incompleta");
        for(uint32_t row=0;row<rows;++row) {
            const auto t=g.tarefas[row];
            exigir(t.id==row && t.opcode==uint32_t(Opcode::GDN_GATE) && t.quantidade==128 &&
                t.acessos_inicio==row*4 && t.acessos_quantidade==4 && !t.deps_quantidade &&
                parametro_host(g,t,Parametro::GEMMA)==0 &&
                parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu,"Contrato norma GDN divergente");
            for(uint32_t i=0;i<4;++i) {
                const auto a=g.acessos[row*4+i];
                const uint64_t start=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32);
                const uint64_t count=uint64_t(a.quantidade_lo)|(uint64_t(a.quantidade_hi)<<32);
                exigir(a.buffer==i && a.modo==(i==3?2u:1u) && count==128 &&
                    start==uint64_t(i==2?0:row)*128,"Span norma GDN divergente");
            }
        }
        exigir(g.tarefas.back().opcode==uint32_t(Opcode::FIM) &&
            !g.tarefas.back().acessos_quantidade && g.tarefas.back().deps_quantidade==rows,
            "FIM GDN exige todas as normas");
    }
    if(!ple_publicacao_conv)
    if(!recon_native)
    if (!u3 && std::any_of(v.begin(),v.end(),[](const auto& b){return !b.imutavel && b.dtype==2;}))
        if(!norma_gdn)
        {
            // U2: bloco HC inteiro; NORMA-only continua admitido (subconjunto).
            if(g.nbuffers!=3)admitir_hc_composto(g,v);
            else
            admitir_norma_hc(g,v);
        }
#if defined(MK_HC_RESIDUAL_BF16)
    admitir_residuais_hc(g,v);
#endif
    ClassesBindings r;r.u3=u3;
    r.ple_publicacao_conv=ple_publicacao_conv;
    r.recon_native=recon_native;
    r.norma_gdn=norma_gdn;
    return r;
}
// </admissao-bindings-host>
void conferir_bindings(Sessao& s,const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    const ClassesBindings classes=admitir_bindings_host(g,v);
    const bool u3=classes.u3;
    const bool ple_publicacao_conv=classes.ple_publicacao_conv;
    const bool recon_native=classes.recon_native;
    const bool norma_gdn=classes.norma_gdn;
    (void)u3;
    exigir(v.size()==g.nbuffers,"Quantidade de bindings diferente do MKG1");
    for (size_t binding=0;binding<v.size();++binding) {
        const auto b=v[binding];
        const uint64_t bytes=bytes_binding(b);
        const uint64_t elem=ple_linhas::tipo(b.dtype)?8:
            gguf_vinculos::tipo(b.dtype)?gguf_vinculos::alinhamento(b.dtype):bytes_elemento(b.dtype);
        exigir(elem && b.imutavel<=1 && b.endereco%elem==0 &&
            s.possui(b.endereco,bytes) && !s.controle_interno(b.endereco,bytes),"Binding fora da sessao/alinhamento/tipo");
        exigir(b.imutavel || b.dtype==1 || b.dtype==4 || b.dtype==5
            || (ple_publicacao_conv && binding==2 && b.dtype==2)
            || (recon_native && b.dtype==2)
            || (u3 && (b.dtype==2 || b.dtype==3))
            || b.dtype==2
            || (norma_gdn && b.dtype==2)
#if defined(MK_HC_RESIDUAL_BF16)
            || b.dtype==2
#endif
            ,"Tipo mutavel nao suportado");
        exigir(!s.tensores.host_mapeado(b.endereco,bytes) || b.imutavel,
               "Binding em RAM mapeada deve ser readonly; estado permanece device");
        for(auto f:s.faixas_ple_host)
            exigir(b.imutavel || !(b.endereco<f.first+f.second && f.first<b.endereco+bytes),
                "Tabela PLE HOST emprestada exige readonly em qualquer binding");
        if (ple_linhas::tipo(b.dtype)) {
            ple_linhas::Header h{};
            hip(hipMemcpy(&h,reinterpret_cast<const void*>(b.endereco),sizeof(h),hipMemcpyDeviceToHost));
            exigir(ple_linhas::conferir_header(h,b),"Header PLE residente invalido");
        }
        if (!b.imutavel) for (auto tabela:s.tabelas) {
            uint64_t bytes=bytes_binding(b);
            exigir(!bytes || (b.endereco<=tabela.first ? bytes<=tabela.first-b.endereco :
                tabela.second<=b.endereco-tabela.first),"Binding mutavel toca tabela de paginas congelada");
        }
    }
    for (size_t i=0;i<v.size();++i) if (!v[i].imutavel) {
        uint64_t bytes=bytes_binding(v[i]);
        for (size_t j=0;j<v.size();++j) if (i!=j) {
            uint64_t outro=bytes_binding(v[j]);
            exigir(!bytes || !outro || (v[i].endereco<=v[j].endereco ? bytes<=v[j].endereco-v[i].endereco :
                outro<=v[i].endereco-v[j].endereco),"Binding mutavel sobrepoe outro buffer");
        }
    }
}
std::vector<std::pair<uint64_t,uint64_t>> conferir_tabelas(Sessao& s,const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    std::vector<std::pair<uint64_t,uint64_t>> novas;
    for (auto t:g.tarefas) {
        // U4 (CORPO 20..39): nesses indices ficam controles vivos do caller de producao
        // (token_to_req, slot_mapping I64, block_tables real, nao bijetiva). O contrato e
        // admitir_u4_composto (HOST) + qsa_composto::validar (device); a tabela legada de
        // paginas sinteticas nao se aplica (prova GPU R32: recusa indevida do child U4).
        {const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);if(corpo>=20 && corpo<=39)continue;}
        uint32_t indice=0;
        switch (static_cast<Opcode>(t.opcode)) {
            case Opcode::QSA_CACHE: indice=3; break;
            case Opcode::QSA_COMPRIMIR: case Opcode::QSA_PONTUAR: indice=2; break;
            case Opcode::QSA_ATENDER: indice=5; break;
            default: continue;
        }
        exigir(t.acessos_quantidade>indice,"Tabela de paginas ausente");
        uint32_t id=g.acessos[t.acessos_inicio+indice].buffer;
        exigir(id<v.size(),"Tabela de paginas fora do binding");
        auto b=v[id]; exigir(b.dtype==4 && b.imutavel && b.elementos,"Tabela deve ser I32 imutavel nao vazia");
        std::pair<uint64_t,uint64_t> chave{b.endereco,b.elementos*4};
        if (std::find(s.tabelas.begin(),s.tabelas.end(),chave)!=s.tabelas.end() ||
            std::find(novas.begin(),novas.end(),chave)!=novas.end()) continue;
        std::vector<int32_t> paginas(size_t(b.elementos));
        hip(hipMemcpy(paginas.data(),reinterpret_cast<const void*>(b.endereco),chave.second,hipMemcpyDeviceToHost));
        std::vector<bool> usados(size_t(b.elementos),false);
        for (int32_t p:paginas) {
            exigir(p>=0 && uint64_t(p)<b.elementos && !usados[size_t(p)],"Tabela de paginas nao e bijetiva");
            usados[size_t(p)]=true;
        }
        novas.push_back(chave);
    }
    return novas;
}
void publicar_protecoes(Sessao& s,const std::vector<VinculoGPU>& v,
    const std::vector<std::pair<uint64_t,uint64_t>>& tabelas) {
    // Validadores não alteram o estado. Preparar toda metadata antes do primeiro selo.
    std::vector<std::pair<uint64_t,uint64_t>> selos;
    selos.reserve(v.size());
    for(auto b:v)if(b.imutavel)selos.push_back({b.endereco,bytes_binding(b)});
    exigir(tabelas.size()<=s.tabelas.max_size()-s.tabelas.size(),"Quantidade de tabelas congeladas excessiva");
    s.tabelas.reserve(s.tabelas.size()+tabelas.size());
    // A partir daqui só flags e pares triviais em capacidade já reservada; sem HIP/alloc.
    for(auto f:selos)s.tensores.selar_mapeada(f.first,f.second);
    s.tabelas.insert(s.tabelas.end(),tabelas.begin(),tabelas.end());
}
void conferir_catalogo(Sessao& s,const GrafoHost& g,const std::vector<VinculoGPU>& v,const std::vector<uint64_t>& cat) {
    if (cat.empty()) return; // O caminho de erro por expert ausente continua no device.
    exigir(cat.size()==uint64_t(g.nbuffers)*dimensoes_modelo::EXPERTS,"Catalogo deve ter nbuffers*512 enderecos");
    std::vector<uint64_t> stride(g.nbuffers,0);
    for (auto t:g.tarefas) if (t.opcode==uint32_t(Opcode::GEMM) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)!=UINT64_MAX) {
        exigir(t.acessos_quantidade==5,"GEMM expert exige ids/escalas");
        uint64_t k=parametro_host(g,t,Parametro::K),n=parametro_host(g,t,Parametro::N);
        exigir(k && k<=65536 && n && n<=65536,"Forma expert invalida");
        uint32_t ids[]={g.acessos[t.acessos_inicio+1].buffer,g.acessos[t.acessos_inicio+3].buffer};
        exigir(ids[0]<v.size() && ids[1]<v.size(),"Id expert fora do binding");
        const bool raw=gguf_vinculos::tipo(v[ids[0]].dtype);
        const uint64_t peso_bytes=raw?gguf_vinculos::bytes(v[ids[0]].dtype,k*n):k*n;
        exigir(peso_bytes && (!raw || k%gguf_vinculos::valores_bloco(v[ids[0]].dtype)==0),"Linha expert GGUF incompleta");
        uint64_t bytes[]={peso_bytes,((k+127)/128)*((n+127)/128)*4};
        for (uint32_t i=0;i<2;++i) {
            exigir(ids[i]<g.nbuffers && (!stride[ids[i]] || stride[ids[i]]==bytes[i]),"Stride expert inconsistente");
            stride[ids[i]]=bytes[i];
        }
    }
    for (uint32_t id=0;id<g.nbuffers;++id) for (uint32_t e=0;e<dimensoes_modelo::EXPERTS;++e) {
        uint64_t p=cat[uint64_t(id)*dimensoes_modelo::EXPERTS+e]; if (!p) continue;
        auto b=v[id]; uint64_t bytes=bytes_binding(b),tam=stride[id];
        exigir(b.imutavel && (b.dtype==1 || b.dtype==3 || gguf_vinculos::tipo(b.dtype)) && tam && p>=b.endereco && p-b.endereco<=bytes &&
            tam<=bytes-(p-b.endereco) && (p-b.endereco)%tam==0 && s.possui(p,tam),"Endereco expert fora de binding/stride");
    }
}
uint32_t sondar_kernel(hipFunction_t funcao,uint32_t mps,uint32_t informados,ConfigRuntime& c,void* argumento) {
    c.somente_residencia=1;
    uint32_t baixo=1,alto=informados,melhor=0;
    while (baixo<=alto) {
        uint32_t tentativa=(baixo+alto)/2,grid=tentativa*mps;
        validar_grid(grid,informados*mps);
        ControleGPU ctrl{}; hip(hipMemcpy(c.controle,&ctrl,sizeof(ctrl),hipMemcpyHostToDevice));
        void* args[]={argumento};
        hip(hipModuleLaunchKernel(funcao,grid,1,1,128,1,1,0,nullptr,args,nullptr));
        hip(hipDeviceSynchronize()); hip(hipMemcpy(&ctrl,c.controle,sizeof(ctrl),hipMemcpyDeviceToHost));
        std::printf("Sessao residencia: blocos/MP=%u grid=%u erro=%u chegados_ao_timeout=%u finais=%u\n",
            tentativa,grid,ctrl.erro,ctrl.reservado,ctrl.residentes); std::fflush(stdout);
        if (!ctrl.erro && ctrl.residentes==grid) { melhor=tentativa; baixo=tentativa+1; }
        else { exigir(ctrl.erro==uint32_t(ErroRuntime::TIMEOUT_RESIDENCIA),"Sondagem retornou erro inesperado"); alto=tentativa-1; }
    }
    c.somente_residencia=0;
    exigir(melhor,"Nem um bloco/MP demonstrou residencia"); return melhor;
}
// Bits nao dependem do grid: cada tarefa e executada inteira por um CTA, com
// indices vindos do descritor, sem atomics de ponto flutuante; o programa
// estatico respeita as dependencias da lista. O grid so muda qual CTA executa
// cada tarefa (o grid do programa tem de ser o grid operacional da captura).
uint32_t operacionais_politica(const Sessao& s,uint32_t sondados) {
    if(s.blocos_fixos) return std::max(1u,std::min(sondados,s.blocos_fixos));
    return std::max(1u,sondados/s.divisor_operacional);
}
// R39: publica o workspace das parciais da atenção QSA split para `grid` CTAs
// antes de qualquer lançamento persistente desse grid (fora de captura: chamado
// junto da sonda, que já sincroniza). Crescer publica um buffer novo; os
// anteriores ficam na Arena até a Sessao fechar (child em voo nunca perde a
// memória lida). Bounds no device: validador recusa blockIdx.x>=ctas.
void garantir_parciais_qsa(Sessao& s,uint32_t grid,uint32_t alt=0) {
    auto* global=alt?s.alts[alt-1].qsa_parciais:s.qsa_parciais_global;
    uint32_t& ctas=alt?s.alts[alt-1].qsa_parciais_ctas:s.qsa_parciais_ctas;
    if(!global || grid<=ctas) return;
    exigir(uint64_t(grid)*qsa_parciais::FLOATS_POR_CTA<=std::numeric_limits<size_t>::max()/sizeof(float),
        "Workspace QSA excede size_t");
    float* base=s.qsa_parciais_buffers.reservar<float>(size_t(grid)*qsa_parciais::FLOATS_POR_CTA);
    exigir(base && reinterpret_cast<uintptr_t>(base)%256==0,"Workspace QSA nulo/desalinhado");
    const qsa_parciais::WorkspaceGPU w{reinterpret_cast<uint64_t>(base),grid,qsa_parciais::FLOATS_POR_CTA};
    hip(hipMemcpy(global,&w,sizeof(w),hipMemcpyHostToDevice));
    ctas=grid;
}
void sondar(Sessao& s,ConfigRuntime& c) {
    if (s.operacionais) return;
    s.sondados=sondar_kernel(s.funcao,s.mps,s.informados,c,&c);
    s.operacionais=operacionais_politica(s,s.sondados);
    garantir_parciais_qsa(s,s.operacionais*s.mps);
}
ChaveResidencia consultar_recursos_residencia(Sessao& s,hipFunction_t funcao,const ConfigRuntime& c,uint32_t alt=0) {
    ChaveResidencia chave;chave.modulo=alt?s.alts[alt-1].modulo:s.modulo;chave.funcao=funcao;chave.limite_espera=c.limite_espera;
    hip(hipGetDevice(&chave.device));hip(hipCtxGetCurrent(&chave.contexto));
    int mps=0,ocupacao=0,regs=0,shared=0;
    hip(hipDeviceGetAttribute(&mps,hipDeviceAttributeMultiprocessorCount,chave.device));
    hip(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&ocupacao,funcao,128,0));
    hip(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS,funcao));
    hip(hipFuncGetAttribute(&shared,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,funcao));
    exigir(chave.contexto && chave.device==0 && s.modulo && funcao &&
        chave.modulo && mps>0 && uint32_t(mps)==s.mps && ocupacao>0 && regs>=0 && shared>=0,
        "Contexto/recursos capturados indisponiveis ou substituidos");
    chave.mps=uint32_t(mps);chave.informados=uint32_t(ocupacao);
    chave.registros=uint32_t(regs);chave.shared=uint32_t(shared);
    chave.grid_maximo=uint64_t(chave.mps)*chave.informados;
    return chave;
}
uint32_t sondar_captura(Sessao& s,const ChaveResidencia& chave,ConfigRuntime& c,void* argumento,uint32_t alt=0) {
    auto& cache=alt?s.residencia_alt[alt-1]:s.residencia;
    if(auto sondados=cache.consultar(chave)) return sondados;
    const auto sondados=sondar_kernel(chave.funcao,chave.mps,chave.informados,c,argumento);
    // Publicar sucesso só com o mesmo contexto e recursos depois da sonda.
    exigir(consultar_recursos_residencia(s,chave.funcao,c,alt)==chave,
        "Contexto/recursos mudaram durante sonda de residencia");
    cache.registrar(chave,sondados);
    return sondados;
}
Captura& obter_captura(Sessao& s,void* ptr) {
    for(auto& g:s.capturas) if(g.get()==ptr) return *g;
    throw std::runtime_error("Grafo nao pertence a sessao ou foi destruido");
}
// DEF-A3 (R34): leitura/rearme HOST do latch. Exigem caller concluído: nunca
// rodam dentro de captura nem no meio de um replay (sem sync no meio do passo).
latch::LatchErroGPU ler_latch(const latch::LatchErroGPU* l) {
    latch::LatchErroGPU x{};
    if(l) hip(hipMemcpy(&x,l,sizeof(x),hipMemcpyDeviceToHost));
    return x;
}
void rearmar_latch(latch::LatchErroGPU* l) {
    if(!l) return;
    const latch::LatchErroGPU zero{};
    hip(hipMemcpy(l,&zero,sizeof(zero),hipMemcpyHostToDevice));
}
// Lançamentos síncronos não começam sobre um erro ainda não entregue.
void exigir_latch_limpo(const Sessao& s) {
    const auto l=ler_latch(s.latch);
    if(l.erro) throw std::runtime_error(descrever_latch(l)+
        "; erro anterior nao entregue: leia mk_latch_ler e rearme com mk_latch_rearmar");
}
// Depois de entregar o erro no retorno síncrono; não troca o erro primário.
void rearmar_apos_entrega(Sessao& s) noexcept {
    try { rearmar_latch(s.latch); } catch(...) {}
}
std::string diagnostico_latch_child(const Captura& c) {
    const auto l=ler_latch(c.latch);
    if(!l.erro) return {};
    std::string d="; "+descrever_latch(l);
    if(l.controle==reinterpret_cast<uint64_t>(c.frame.controle)) d+=" (disparado por este child)";
    return d;
}
/**
 * TIMEOUT-FILA (diagnóstico HOST, só depois de um lançamento do programa estático que falhou): lê do device o programa
 * (EntradaCadeia), as listas por CTA (prog_off), os pais, as bandeiras e os registros t0..t3 que o persistente grava
 * em toda entrada concluída (RegistroCalib, zerados pelo prólogo a cada lançamento) e localiza onde o grid parou.
 *
 * Por CTA: entradas concluídas, t0 da 1ª e t3 da última (ms desde o menor t0 do lançamento) e a 1ª entrada não
 * concluída da lista, com o 1º pai sem bandeira e a CTA dona dele. Segue a cadeia de donos até a CTA "raiz" (a que
 * parou numa entrada com todos os pais publicados ou sem nenhuma entrada concluída) e lista as entradas mais longas
 * (t3 − t0), para separar CTA que não ficou residente (nenhuma entrada, ou 1º t0 atrasado) de parada do grid inteiro
 * no meio de um corpo (entrada com t3 − t0 da ordem do prazo). Imprime linhas "DIAG-TF" no stderr.
 *
 * @param c captura com o programa estático anexado (cadeia_desc e cadeia_d preenchidos)
 * @param tempo_ms tempo do lançamento pelo hipEvent
 * @return std::string resumo de uma linha para a mensagem da exceção (vazio se não houver programa anexado)
 * @throws std::runtime_error se uma cópia D2H falhar (hip())
 * @llmdoc Só leitura e só no caminho de falha: nenhum valor do forward, nenhum nó do grafo nem o tempo dos lançamentos
 *   bem-sucedidos mudam. O relógio dos registros é o REALTIME de 100 MHz do gfx1151 (100000 ticks = 1 ms). A hora
 *   local do HOST vai junto, para cruzar com registros externos (Windows, outros processos na iGPU).
 */
std::string diagnostico_espera_cadeia(const Captura& c,float tempo_ms) {
    if(!c.cadeia_desc || !c.cadeia_d.n) return {};
    const auto& d=c.cadeia_d;
    const uint32_t n=d.n,grid=d.grid_programa;
    std::vector<calibracao::EntradaCadeia> prog(n);
    std::vector<uint32_t> off(size_t(grid)+1);
    std::vector<calibracao::RegistroCalib> reg(n);
    std::vector<uint32_t> band((uint64_t(n)+d.contadores)*calibracao::BANDEIRA_PASSO);
    hip(hipMemcpy(prog.data(),reinterpret_cast<const void*>(d.programa),prog.size()*sizeof(prog[0]),hipMemcpyDeviceToHost));
    hip(hipMemcpy(off.data(),reinterpret_cast<const void*>(d.prog_off),off.size()*4,hipMemcpyDeviceToHost));
    hip(hipMemcpy(reg.data(),reinterpret_cast<const void*>(d.saida),reg.size()*sizeof(reg[0]),hipMemcpyDeviceToHost));
    hip(hipMemcpy(band.data(),reinterpret_cast<const void*>(d.bandeiras),band.size()*4,hipMemcpyDeviceToHost));
    uint64_t npais=0;
    for(const auto& e:prog) npais=std::max<uint64_t>(npais,uint64_t(e.pais_inicio)+e.pais_n);
    std::vector<uint32_t> pais(npais);
    if(npais) hip(hipMemcpy(pais.data(),reinterpret_cast<const void*>(d.pais),npais*4,hipMemcpyDeviceToHost));
    constexpr double TICKS_MS=double(MK_ALVO_WALLCLOCK_KHZ);
    constexpr uint32_t SEM=0xffffffffu;
    // dono[idx] = CTA da entrada com esse índice de cadeia; pos[idx] = posição no programa.
    std::vector<uint32_t> dono(n,SEM),pos(n,SEM);
    for(uint32_t b=0;b<grid;++b) for(uint32_t i=off[b];i<off[b+1] && i<n;++i)
        if(prog[i].idx<n) { dono[prog[i].idx]=b; pos[prog[i].idx]=i; }
    for(uint32_t i=0;i<n;++i) if(prog[i].idx<n && pos[prog[i].idx]==SEM) pos[prog[i].idx]=i;  // fundidas
    auto feita=[&](uint32_t idx){ return idx<n && reg[idx].t3!=0; };
    uint64_t tmin=~0ull,tmax=0; uint32_t feitas=0;
    for(const auto& r:reg) if(r.t3) { ++feitas; tmin=std::min(tmin,r.t0); tmax=std::max(tmax,r.t3); }
    auto ms=[&](uint64_t t){ return tmin==~0ull || !t ? -1.0 : double(int64_t(t-tmin))/TICKS_MS; };
    // 1º pai não publicado de uma entrada (posição no programa): índice de cadeia (ou SEM se todos publicados);
    // grupo = sub do contador de grupo não alcançado (SEM se não for de grupo).
    auto pai_pendente=[&](uint32_t i,uint32_t& grupo)->uint32_t {
        grupo=SEM;
        const auto& e=prog[i];
        for(uint32_t j=0;j<e.pais_n;++j) {
            const uint32_t pr=pais[e.pais_inicio+j];
            if(pr&calibracao::PAI_GRUPO) {
                const uint32_t sub=pr&calibracao::GRUPO_SUB_MASCARA;
                const uint32_t k=(pr>>calibracao::GRUPO_SUB_BITS)&calibracao::GRUPO_K_MAXIMO;
                const uint64_t lin=(uint64_t(n)+sub)*calibracao::BANDEIRA_PASSO;
                if(lin<band.size() && band[lin]<k) { grupo=sub; return SEM-1; }
                continue;
            }
            const uint32_t p=pr&~calibracao::PAI_INTRA;
            if(p<n && (band[uint64_t(p)*calibracao::BANDEIRA_PASSO]>>4)<1u) return p;
        }
        return SEM;
    };
    // Por CTA: concluídas, 1ª não concluída e o pai pendente dela.
    struct EstadoCTA { uint32_t feitas=0,total=0,parada=SEM,pai=SEM,grupo=SEM; uint64_t t0=0,t3=0; };
    std::vector<EstadoCTA> cta(grid);
    for(uint32_t b=0;b<grid;++b) {
        auto& s=cta[b]; s.total=off[b+1]-off[b];
        for(uint32_t i=off[b];i<off[b+1] && i<n;++i) {
            const uint32_t idx=prog[i].idx;
            if(feita(idx)) { ++s.feitas; if(!s.t0 || reg[idx].t0<s.t0) s.t0=reg[idx].t0; s.t3=std::max(s.t3,reg[idx].t3); }
            else if(s.parada==SEM) { s.parada=i; s.pai=pai_pendente(i,s.grupo); }
        }
    }
    const auto agora=std::chrono::system_clock::now();
    const std::time_t tt=std::chrono::system_clock::to_time_t(agora);
    char hora[32]; std::strftime(hora,sizeof(hora),"%d/%m/%Y %H:%M:%S",std::localtime(&tt));
    const int milis=int(std::chrono::duration_cast<std::chrono::milliseconds>(agora.time_since_epoch()).count()%1000);
    uint32_t sem_entrada=0,completas=0;
    for(const auto& s:cta) { if(!s.feitas && s.total) ++sem_entrada; if(s.feitas==s.total) ++completas; }
    std::fprintf(stderr,"DIAG-TF hora=%s.%03d tempo_ms=%.3f n=%u grid=%u concluidas_registro=%u ctas_sem_entrada=%u "
        "ctas_completas=%u janela_ms=%.3f\n",hora,milis,double(tempo_ms),n,grid,feitas,sem_entrada,completas,
        tmin==~0ull ? -1.0 : double(tmax-tmin)/TICKS_MS);
    for(uint32_t b=0;b<grid;++b) {
        const auto& s=cta[b];
        const uint32_t pd=s.pai<n ? dono[s.pai] : SEM;
        std::fprintf(stderr,"DIAG-TF-CTA b=%u feitas=%u/%u t0_ms=%.3f t3_ms=%.3f parada=%d tarefa=%d pai=%d dono_pai=%d grupo=%d\n",
            b,s.feitas,s.total,ms(s.t0),ms(s.t3),s.parada==SEM?-1:int(s.parada),
            s.parada==SEM?-1:int(prog[s.parada].tarefa),s.pai>=n?-1:int(s.pai),pd==SEM?-1:int(pd),
            s.grupo==SEM?-1:int(s.grupo));
    }
    // Cadeia de donos a partir da CTA parada com o menor t3 (a 1ª que deixou de concluir), até a raiz.
    std::string resumo=" DIAG-TF";
    uint32_t b=SEM; uint64_t menor=~0ull;
    for(uint32_t x=0;x<grid;++x) if(cta[x].parada!=SEM && cta[x].pai<n && cta[x].t3<menor) { menor=cta[x].t3; b=x; }
    std::string cadeia;
    std::vector<char> visto(grid,0);
    while(b!=SEM && !visto[b]) {
        visto[b]=1; cadeia+=" "+std::to_string(b);
        const auto& s=cta[b];
        if(s.parada==SEM || s.pai>=n) break;
        b=dono[s.pai];
    }
    std::fprintf(stderr,"DIAG-TF cadeia_de_donos=%s\n",cadeia.c_str());
    if(b!=SEM) {
        const auto& s=cta[b];
        std::fprintf(stderr,"DIAG-TF raiz b=%u feitas=%u/%u t0_ms=%.3f t3_ms=%.3f parada=%d tarefa=%d pai=%d grupo=%d\n",
            b,s.feitas,s.total,ms(s.t0),ms(s.t3),s.parada==SEM?-1:int(s.parada),
            s.parada==SEM?-1:int(prog[s.parada].tarefa),s.pai>=n?-1:int(s.pai),s.grupo==SEM?-1:int(s.grupo));
        resumo+=" raiz="+std::to_string(b)+" feitas="+std::to_string(s.feitas)+"/"+std::to_string(s.total);
    }
    // As 8 entradas de corpo mais longo (t2 − t1): a produtora presa aparece aqui.
    {
        std::vector<uint32_t> ordem;
        for(uint32_t i=0;i<n;++i) if(reg[i].t3) ordem.push_back(i);
        const size_t k=std::min<size_t>(8,ordem.size());
        std::partial_sort(ordem.begin(),ordem.begin()+k,ordem.end(),[&](uint32_t a,uint32_t z){
            return reg[a].t2-reg[a].t1>reg[z].t2-reg[z].t1; });
        for(size_t i=0;i<k;++i) {
            const auto& r=reg[ordem[i]];
            std::fprintf(stderr,"DIAG-TF corpo idx=%u cta=%u tarefa=%u t0_ms=%.3f espera_ms=%.3f corpo_ms=%.3f t3_ms=%.3f\n",
                ordem[i],r.cta,r.tarefa,ms(r.t0),double(r.t1-r.t0)/TICKS_MS,double(r.t2-r.t1)/TICKS_MS,ms(r.t3));
        }
    }
    // As 8 entradas mais longas (t3 − t0), com a espera (t1 − t0) e o corpo (t2 − t1).
    std::vector<uint32_t> ordem;
    for(uint32_t i=0;i<n;++i) if(reg[i].t3) ordem.push_back(i);
    const size_t k=std::min<size_t>(8,ordem.size());
    std::partial_sort(ordem.begin(),ordem.begin()+k,ordem.end(),[&](uint32_t a,uint32_t z){
        return reg[a].t3-reg[a].t0>reg[z].t3-reg[z].t0; });
    for(size_t i=0;i<k;++i) {
        const auto& r=reg[ordem[i]];
        std::fprintf(stderr,"DIAG-TF longa idx=%u cta=%u tarefa=%u t0_ms=%.3f espera_ms=%.3f corpo_ms=%.3f total_ms=%.3f\n",
            ordem[i],r.cta,r.tarefa,ms(r.t0),double(r.t1-r.t0)/TICKS_MS,double(r.t2-r.t1)/TICKS_MS,double(r.t3-r.t0)/TICKS_MS);
    }
    std::fflush(stderr);
    resumo+=" sem_entrada="+std::to_string(sem_entrada)+" concluidas_registro="+std::to_string(feitas)+
        " hora="+hora;
    return resumo;
}
/**
 * Confere marcas emitidas pelo core opt-in e preserva o diagnóstico antes do retry.
 * @param c captura simples sincronizada
 * @param erro código do controle deste lançamento
 * @param tempo_ms intervalo medido pelos eventos HIP
 * @return void
 * @throws std::runtime_error se a instrumentação está ausente, truncada ou incoerente no lançamento
 * @llmdoc A primeira execução confirma todas as CTAs. Erros e lançamentos acima de 100 ms imprimem
 *   ticks brutos de entrada/saída e das lanes que abandonaram o poll. Não altera estado nem decide retry.
 */
void conferir_marcas_espera(Captura& c,uint32_t erro,float tempo_ms) {
    if(!c.marcas_CTA) return;
    using namespace diagnostico_espera;
    ++c.tentativas_diagnostico;
    const bool detalhar=erro || tempo_ms>=100.0f;
    if(c.marcas_conferidas && !detalhar) return;
    std::vector<MarcaCTA> marcas(c.grid);
    hip(hipMemcpy(marcas.data(),c.marcas_CTA,marcas.size()*sizeof(MarcaCTA),hipMemcpyDeviceToHost));
    const uint64_t controle=reinterpret_cast<uint64_t>(c.frame.controle);
    uint32_t validas=0;
    for(const auto& marca:marcas)
        if(marca.entrada && marca.saida>=marca.entrada && marca.controle==controle) ++validas;
    const auto instante=std::chrono::system_clock::now();
    const auto milissegundos=std::chrono::duration_cast<std::chrono::milliseconds>(instante.time_since_epoch()).count();
    std::fprintf(stderr,"DIAG-ESPERA controle=%llx tentativa=%llu host_epoch_ms=%lld erro=%u hip_ms=%.3f CTAs_validas=%u/%u primeira=%u\n",
        (unsigned long long)controle,(unsigned long long)c.tentativas_diagnostico,(long long)milissegundos,
        erro,double(tempo_ms),validas,c.grid,c.marcas_conferidas?0u:1u);
    if(detalhar || validas!=c.grid) {
        for(uint32_t b=0;b<c.grid;++b) {
            const auto& marca=marcas[b];
            std::fprintf(stderr,"DIAG-ESPERA-CTA b=%u entrada=%llu saida=%llu controle=%llx identidade=%llx\n",b,
                (unsigned long long)marca.entrada,(unsigned long long)marca.saida,
                (unsigned long long)marca.controle,(unsigned long long)marca.identidade);
        }
        std::vector<MarcaPoll> esperas(size_t(c.grid)*LANES_POLL);
        hip(hipMemcpy(esperas.data(),c.marcas_poll,esperas.size()*sizeof(MarcaPoll),hipMemcpyDeviceToHost));
        for(size_t i=0;i<esperas.size();++i) {
            const auto& marca=esperas[i];
            if(!marca.abandono) continue;
            std::fprintf(stderr,"DIAG-ESPERA-POLL b=%u lane=%u inicio=%llu abandono=%llu tarefa=%u pai=%u valor=%u erro_observado=%u\n",
                uint32_t(i/LANES_POLL),uint32_t(i%LANES_POLL),(unsigned long long)marca.inicio,
                (unsigned long long)marca.abandono,marca.tarefa,marca.pai,marca.valor,marca.erro_observado);
        }
    }
    std::fflush(stderr);
    exigir(validas==c.grid,"Instrumentacao de espera invalida: faltam marcas de entrada/saida ou controle diverge");
    c.marcas_conferidas=true;
    if(erro) (void)diagnostico_espera_cadeia(c,tempo_ms);
}

/**
 * Marca tarefas cuja repetição pode alterar o estado lido no mesmo forward.
 * @param g grafo admitido com dependências RAW/WAR/WAW e faixas em elementos
 * @return std::vector<uint8_t> 1 para tarefa insegura; vazio se falta uma ordem topológica completa
 * @llmdoc Em uma ordem topológica, marca escritas sobrepostas a leituras anteriores ou da própria
 *   tarefa. Não prova repetibilidade entre forwards diferentes, nem autoriza repetir um ciclo MTP inteiro.
 */
std::vector<uint8_t> calcular_repeticao_insegura(const GrafoHost& g) {
    const size_t nt=g.tarefas.size();
    std::vector<uint32_t> pendentes(nt),ordem;ordem.reserve(nt);
    std::vector<uint32_t> prontos;
    for(size_t i=0;i<nt;++i) { pendentes[i]=g.tarefas[i].deps_quantidade; if(!pendentes[i]) prontos.push_back(uint32_t(i)); }
    std::reverse(prontos.begin(),prontos.end());
    while(!prontos.empty()) {
        const uint32_t id=prontos.back();prontos.pop_back();ordem.push_back(id);
        for(uint32_t k=g.offsets[id];k<g.offsets[id+1];++k) if(!--pendentes[g.filhos[k]]) prontos.push_back(g.filhos[k]);
    }
    if(ordem.size()!=nt) return {};
    // Por buffer: faixas lidas até aqui, fundidas (início -> fim).
    std::vector<std::map<uint64_t,uint64_t>> lidas(g.nbuffers);
    auto faixa=[](const AcessoGPU& a,uint64_t& i,uint64_t& f){
        i=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32);
        f=i+(uint64_t(a.quantidade_lo)|(uint64_t(a.quantidade_hi)<<32)); };
    auto acrescentar=[](std::map<uint64_t,uint64_t>& m,uint64_t i,uint64_t f){
        if(i>=f) return;
        auto it=m.upper_bound(i);
        if(it!=m.begin()) { auto p=std::prev(it); if(p->second>=i) { i=p->first; f=std::max(f,p->second); it=m.erase(p); } }
        while(it!=m.end() && it->first<=f) { f=std::max(f,it->second); it=m.erase(it); }
        m.emplace(i,f); };
    auto sobrepoe=[](const std::map<uint64_t,uint64_t>& m,uint64_t i,uint64_t f){
        if(i>=f) return false;
        auto it=m.upper_bound(i);
        if(it!=m.begin() && std::prev(it)->second>i) return true;
        return it!=m.end() && it->first<f; };
    std::vector<uint8_t> insegura(nt,0);
    for(const uint32_t id:ordem) {
        const auto& t=g.tarefas[id];
        for(uint32_t k=t.acessos_inicio;k<t.acessos_inicio+t.acessos_quantidade;++k) {
            const auto& a=g.acessos[k]; uint64_t i,f; faixa(a,i,f);
            if((a.modo&1u) && a.buffer<g.nbuffers) acrescentar(lidas[a.buffer],i,f);
        }
        for(uint32_t k=t.acessos_inicio;k<t.acessos_inicio+t.acessos_quantidade;++k) {
            const auto& a=g.acessos[k]; uint64_t i,f; faixa(a,i,f);
            if((a.modo&2u) && (a.buffer>=g.nbuffers || sobrepoe(lidas[a.buffer],i,f))) insegura[id]=1;
        }
    }
    return insegura;
}
/**
 * TIMEOUT-FILA: decide se o lançamento que falhou por espera (TIMEOUT_FILA/TIMEOUT_RESIDENCIA) pode ser relançado no
 * mesmo passo. Exige a assinatura da CTA que não ficou residente (alguma CTA com lista e nenhuma entrada concluída:
 * outro processo ocupava a vaga dela na iGPU) e que toda tarefa concluída no lançamento (registro com t3 != 0; corpo
 * começado termina e registra) seja repetível (repeticao_insegura == 0). Sem tarefa concluída (TIMEOUT_RESIDENCIA do
 * PROLOGO-ENXUTO, pe_residencia: nenhuma CTA entrou na lista) o relançamento é seguro mesmo sem a análise.
 *
 * @param c captura com o programa estático anexado
 * @param registros endereço device dos registros RegistroCalib[n] do lançamento julgado: os do frame (d.saida) no
 *   mk_replay e no último lançamento de uma captura no lote; os do instantâneo LOTE-TF da sessão nos anteriores
 * @param motivo descrição do que foi visto (sempre preenchida)
 * @return bool true = relançar é seguro
 * @throws std::runtime_error se uma cópia D2H falhar (hip())
 * @llmdoc Só leitura dos registros, das listas e do programa do lançamento; nada muda no device.
 */
bool relancamento_seguro(const Captura& c,uint64_t registros,std::string& motivo) {
    const auto& d=c.cadeia_d;
    if(!c.cadeia_desc || !d.n || !registros) { motivo="sem programa"; return false; }
    const bool analise=c.repeticao_insegura.size()==c.frame.ntarefas;
    std::vector<calibracao::EntradaCadeia> prog(d.n);
    std::vector<uint32_t> off(size_t(d.grid_programa)+1);
    std::vector<calibracao::RegistroCalib> reg(d.n);
    hip(hipMemcpy(prog.data(),reinterpret_cast<const void*>(d.programa),prog.size()*sizeof(prog[0]),hipMemcpyDeviceToHost));
    hip(hipMemcpy(off.data(),reinterpret_cast<const void*>(d.prog_off),off.size()*4,hipMemcpyDeviceToHost));
    hip(hipMemcpy(reg.data(),reinterpret_cast<const void*>(registros),reg.size()*sizeof(reg[0]),hipMemcpyDeviceToHost));
    uint32_t sem_entrada=0,feitas=0,inseguras=0;
    for(uint32_t b=0;b<d.grid_programa;++b) {
        if(off[b+1]<=off[b]) continue;
        bool alguma=false;
        for(uint32_t i=off[b];i<off[b+1] && i<d.n;++i) if(prog[i].idx<d.n && reg[prog[i].idx].t3) { alguma=true; break; }
        if(!alguma) ++sem_entrada;
    }
    for(const auto& r:reg) if(r.t3) {
        ++feitas;
        if(!analise || r.tarefa>=c.repeticao_insegura.size() || c.repeticao_insegura[r.tarefa]) ++inseguras;
    }
    motivo="ctas_sem_entrada="+std::to_string(sem_entrada)+" concluidas="+std::to_string(feitas)+
        " inseguras="+std::to_string(inseguras)+(analise ? "" : " sem_analise");
    return sem_entrada>0 && inseguras==0;
}
/**
 * RESIDENCIA-ENXUTA: registra no stderr um relançamento aceito de um TIMEOUT_RESIDENCIA.
 *
 * @param c captura do lançamento falho
 * @param ctrl controle do lançamento falho (do frame ou do instantâneo LOTE-TF)
 * @param lancamento ordinal do lançamento falho no lote (0 no mk_replay síncrono)
 * @param tentativa relançamentos por residência seguidos, este incluído
 * @return void
 * @llmdoc Só stderr. No PROLOGO-ENXUTO a CTA que venceu o prazo publica em reservado as chegadas que viu (pe_residencia,
 *   despacho_r57.h), então ctas_sem_entrada = grid − chegadas são as CTAs que o hardware ainda não tinha despachado.
 *   Fora de TIMEOUT_RESIDENCIA nada é escrito.
 */
void relatar_relancamento_residencia(const Captura& c,const ControleGPU& ctrl,size_t lancamento,uint32_t tentativa) {
    if(ctrl.erro!=uint32_t(ErroRuntime::TIMEOUT_RESIDENCIA)) return;
    const uint32_t chegadas=ctrl.reservado;
    std::fprintf(stderr,"RELANCAMENTO-RESIDENCIA lancamento=%zu ctas_sem_entrada=%u tentativa=%u chegadas=%u grid=%u "
        "controle=0x%llx\n",lancamento,chegadas<=c.grid ? c.grid-chegadas : 0u,tentativa,chegadas,c.grid,
        static_cast<unsigned long long>(reinterpret_cast<uint64_t>(c.frame.controle)));
    std::fflush(stderr);
}
} // namespace

extern "C" MK_API void* mk_criar(const char* caminho) {
    try {
        erro_criacao.clear(); exigir(caminho && *caminho,"Caminho de modulo vazio");
        exigir(carregar_hip_plataforma(),"Carga do SDK HIP correto falhou"); hip(hipSetDevice(0));
        auto s=std::make_unique<Sessao>(); auto code=ler(caminho);
        hip(hipModuleLoadDataEx(&s->modulo,code.data(),0,nullptr,nullptr));
        hip(hipModuleGetFunction(&s->funcao,s->modulo,"persistente"));
        hip(hipModuleGetFunction(&s->copias_lancamento,s->modulo,lote::SIMBOLO_KERNEL));  // LOTE-PREPARO (128 B legado)
        {
            // A1.3a: sonda opcional de mk_copias_lancamento_v2 (ABI ampliada 512 B); ausente em HSACOs legados (P2P3/838-r1).
            hipFunction_t f_v2=nullptr;
            const hipError_t r_v2=hipModuleGetFunction(&f_v2,s->modulo,lote::SIMBOLO_KERNEL_V2);
            if(r_v2==hipSuccess) {
                s->copias_lancamento_v2=f_v2;
            } else {
                exigir(r_v2==hipErrorNotFound,hipGetErrorString(r_v2));
                (void)hipGetLastError();
            }
        }
        {
            // DEF-A3: o latch nasce zerado com o módulo; mesmo build que o .so.
            hipDeviceptr_t latch=nullptr;size_t bytes=0;
            hip(hipModuleGetGlobal(&latch,&bytes,s->modulo,latch::SIMBOLO));
            exigir(latch && bytes==sizeof(latch::LatchErroGPU),"Modulo sem latch DEF-A3 compativel");
            s->latch=static_cast<latch::LatchErroGPU*>(latch);
        }
        {
            // R39: workspace das parciais QSA; ausente nos binários sem atenção split.
            hipDeviceptr_t global=nullptr;size_t bytes=0;
            const hipError_t r=hipModuleGetGlobal(&global,&bytes,s->modulo,qsa_parciais::SIMBOLO);
            if(r==hipSuccess) {
                exigir(global && bytes==sizeof(qsa_parciais::WorkspaceGPU),"Modulo sem workspace QSA R39 compativel");
                s->qsa_parciais_global=static_cast<qsa_parciais::WorkspaceGPU*>(global);
            } else {
                exigir(r==hipErrorNotFound,hipGetErrorString(r));
                (void)hipGetLastError();
            }
        }
        int mps=0,ocupacao=0,regs=0,shared=0;
        hip(hipDeviceGetAttribute(&mps,hipDeviceAttributeMultiprocessorCount,0));
        hip(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&ocupacao,s->funcao,128,0));
        hip(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS,s->funcao));
        hip(hipFuncGetAttribute(&shared,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,s->funcao));
        exigir(mps>0 && ocupacao>0 && regs>=0 && shared>=0,"Recursos/ocupacao indisponiveis");
        s->mps=mps; s->informados=ocupacao; s->registros=regs; s->shared=shared;
        std::printf("Sessao recursos: registros=%d shared=%d ocupacao_informada=%d/MP multiprocessadores=%d\n",
            regs,shared,ocupacao,mps); std::fflush(stdout);
        hip(hipEventCreate(&s->comeco)); hip(hipEventCreate(&s->fim)); return s.release();
    } catch (const std::exception& e) { erro_criacao=e.what(); return nullptr; }
    catch (...) { erro_criacao="Falha nativa desconhecida"; return nullptr; }
}
extern "C" MK_API int mk_destruir_verificado(void* ptr) {
    if(!ptr)return 0;auto& s=*static_cast<Sessao*>(ptr);
    {std::lock_guard<std::mutex> guard(s.mutex);
     if(!s.falha_transporte.empty()){s.erro=s.falha_transporte;return -1;}
     if(!s.tensores.mapeadas.empty())for(const auto& c:s.capturas)if(c->invalido){
         if(s.erro.empty())s.erro="Captura invalida; manter owners mapeados sem fence comprovado";
         return -1;
     }}
    delete &s;
    return 0;
}
extern "C" MK_API void mk_destruir(void* ptr) {
    mk_destruir_verificado(ptr);
}
extern "C" MK_API uint64_t mk_alocar(void* ptr,uint64_t bytes) {
    uint64_t endereco=0;
    if (chamada(ptr,[&](Sessao& s) {
        exigir(bytes && bytes<=std::numeric_limits<size_t>::max(),"Allocation vazia/excessiva");
        endereco=reinterpret_cast<uint64_t>(s.tensores.reservar<char>(size_t(bytes))); s.faixas.push_back({endereco,bytes});
    })) return 0;
    return endereco;
}
extern "C" MK_API int mk_configurar_mapeadas(void* ptr,uint64_t limite) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.faixas.empty() && s.capturas.empty(),
               "Configurar mapeadas antes de bindings/capturas");
        exigir(limite<=std::numeric_limits<size_t>::max(),"Limite mapeado excede size_t");
        s.tensores.configurar_mapeadas(size_t(limite));
    });
}
extern "C" MK_API uint64_t mk_alocar_mapeado(void* ptr,uint64_t bytes) {
    uint64_t endereco=0;
    if(chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir(bytes && bytes<=std::numeric_limits<size_t>::max(),"Reserva mapeada vazia/excessiva");
        auto* p=s.tensores.reservar_mapeada(size_t(bytes));
        endereco=reinterpret_cast<uint64_t>(p);s.faixas.push_back({endereco,bytes});
    }))return 0;
    return endereco;
}
extern "C" MK_API int mk_estatisticas_mapeadas(void* ptr,uint64_t* out) {
    if(!ptr || !out)return -1;
    auto& s=*static_cast<Sessao*>(ptr);std::lock_guard<std::mutex> guard(s.mutex);
    const auto& a=s.tensores;
    out[0]=a.bytes_host_logicos;out[1]=a.bytes_host_orcados;
    out[2]=a.bytes_reservados-a.bytes_host_orcados;out[3]=a.tentativas_host;
    return 0;
}
extern "C" MK_API int mk_configurar_arena(void* ptr,uint64_t bloco,uint64_t limite) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.faixas.empty() && s.capturas.empty(),
            "Configurar arena antes de bindings ou capturas");
        exigir(bloco<=std::numeric_limits<size_t>::max() && limite<=std::numeric_limits<size_t>::max(),
            "Configuracao arena excede size_t");
        s.tensores.configurar(size_t(bloco),size_t(limite));
    });
}
// R38 (proposta a): opt-in antes da primeira captura; default legado (1 hipMalloc por child).
extern "C" MK_API int mk_configurar_arena_capturas(void* ptr,uint64_t bloco,uint64_t limite) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.capturas.empty() && !s.arena_capturas,"Configurar arena de capturas antes da primeira captura, uma vez");
        exigir(bloco>=256 && bloco<=64ull*1024*1024 && bloco%256==0 && limite>0 &&
            limite<=std::numeric_limits<size_t>::max(),"Arena de capturas exige bloco multiplo256 ate64MiB e limite positivo");
        s.recursos_capturas.configurar(size_t(bloco),size_t(limite));
        s.arena_capturas=true;
    });
}
extern "C" MK_API int mk_estatisticas_arena_capturas(void* ptr,EstatisticasArena* out,uint64_t* mortos) {
    if(out)*out={};
    if(mortos)*mortos=0;
    if(!ptr) { if(erro_criacao.empty())erro_criacao="Sessao nula"; return -1; }
    auto& s=*static_cast<Sessao*>(ptr);std::lock_guard<std::mutex> guard(s.mutex);
    if(!out || !mortos) { if(s.erro.empty())s.erro="Destino de estatisticas arena capturas nulo"; return -1; }
    const auto& a=s.recursos_capturas;
    *out={a.bytes_logicos,a.bytes_reservados,a.tentativas_malloc,a.reservas_logicas,a.bloco_bytes,a.limite_bytes};
    // Mortos = faixas reservadas na arena da sessão sem Captura viva que as adote.
    size_t vivos=0;
    for(const auto& c:s.capturas) if(c->recursos.alocacoes.empty())vivos+=c->recursos.bytes_reservados;
    *mortos=a.bytes_logicos>=vivos ? a.bytes_logicos-vivos : 0;
    return 0;
}
extern "C" MK_API int mk_estatisticas_arena(void* ptr,EstatisticasArena* out) {
    if(out)*out={};
    // Metadados HOST continuam consultaveis depois de falha do contexto GPU.
    // Preservar o diagnostico anterior: esta consulta nao inicializa HIP.
    if(!ptr) { if(erro_criacao.empty())erro_criacao="Sessao nula"; return -1; }
    auto& s=*static_cast<Sessao*>(ptr);std::lock_guard<std::mutex> guard(s.mutex);
    if(!out) {
        if(s.erro.empty())s.erro="Destino de estatisticas arena nulo";
        return -1;
    }
    const auto& a=s.tensores;
    *out={a.bytes_logicos,a.bytes_reservados,a.tentativas_malloc,a.reservas_logicas,a.bloco_bytes,a.limite_bytes};
    return 0;
}
extern "C" MK_API int mk_escrever(void* ptr,uint64_t endereco,const void* dados,uint64_t bytes) {
    return chamada(ptr,[&](Sessao& s) {
        exigir((dados || !bytes) && s.possui(endereco,bytes) && !s.controle_interno(endereco,bytes),"Escrita fora da sessao/dados nulos ou controle interno");
        exigir(!s.tensores.mapeada_selada(endereco,bytes),"Banco mapeado readonly selado apos binding");
        for (auto tabela:s.tabelas) exigir(!bytes || (endereco<=tabela.first ? bytes<=tabela.first-endereco :
            tabela.second<=endereco-tabela.first),"Tabela de paginas congelada nao pode receber patch");
        if(bytes) {
            exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
            if(auto* host=s.tensores.host_mapeado(endereco,bytes)){
                std::memcpy(host,dados,size_t(bytes));
            }
            else hip(hipMemcpy(reinterpret_cast<void*>(endereco),dados,size_t(bytes),hipMemcpyHostToDevice));
        }
    });
}
static void conferir_hip_transporte(hipError_t rc,const char* api) {
            if(rc!=hipSuccess)throw std::runtime_error(std::string("Transporte HIP ")+api+
                " rc="+std::to_string(static_cast<int>(rc))+": "+hipGetErrorString(rc));
}

/**
 * Recusa operações que usam os eventos comeco/fim ou o latch da sessão enquanto um lote de replays está aberto.
 * @param s sessão
 * @return void
 * @throws std::runtime_error: lote aberto (mk_lote_iniciar sem mk_lote_concluir)
 * @llmdoc Os eventos e o latch são únicos por sessão; dentro do lote eles medem e protegem só os lançamentos
 *   enfileirados, e uma leitura síncrona do latch no meio veria estado de lançamentos ainda em voo.
 */
static void exigir_sem_lote(const Sessao& s) {
    exigir(!s.lote.ativo,"Operacao sincrona recusada com lote de replays aberto; conclua com mk_lote_concluir");
}
template<class Emitir> static void transmitir_cuda(Sessao& s,uint64_t stream_produtor,Emitir emitir) {
        exigir_sem_lote(s);
        bool emitido=false;
        try {
            if(!s.transporte)conferir_hip_transporte(hipStreamCreateWithFlags(&s.transporte,hipStreamNonBlocking),"hipStreamCreateWithFlags(transporte)");
            conferir_hip_transporte(hipEventRecord(s.comeco,reinterpret_cast<hipStream_t>(stream_produtor)),"hipEventRecord(produtor)");
            conferir_hip_transporte(hipStreamWaitEvent(s.transporte,s.comeco,0),"hipStreamWaitEvent(transporte)");emitido=true;
            emitir();
            conferir_hip_transporte(hipEventRecord(s.fim,s.transporte),"hipEventRecord(fim)");
            const auto prazo=std::chrono::steady_clock::now()+std::chrono::seconds(15);
            for(;;) {
                auto rc=hipEventQuery(s.fim);
                if(rc==hipSuccess)break;
                if(rc!=hipErrorNotReady)conferir_hip_transporte(rc,"hipEventQuery(fim)");
                exigir(std::chrono::steady_clock::now()<prazo,"D2D timeout15s; source/destino retidos pelo caller");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }catch(const std::exception& erro){if(emitido)s.falha_transporte=erro.what();throw;}
}
static void transportar_cuda(Sessao& s,uint64_t destino,uint64_t origem,uint64_t bytes,
    uint64_t stream_produtor,bool leitura) {
        const auto proprio=leitura ? origem:destino;
        const auto externo=leitura ? destino:origem;
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir(bytes && bytes<=UINT64_MAX-origem && bytes<=UINT64_MAX-destino &&
            s.possui(proprio,bytes) && (leitura || !s.controle_interno(proprio,bytes)),"D2D allocation/span fora da sessao");
        if(!leitura)exigir(!s.tensores.mapeada_selada(destino,bytes),"Banco mapeado readonly selado apos binding");
        if(!leitura)for(auto tabela:s.tabelas)exigir(destino<=tabela.first ? bytes<=tabela.first-destino :
            tabela.second<=destino-tabela.first,"D2D toca tabela de paginas congelada");
        hipPointerAttribute_t attr{};conferir_hip_transporte(hipPointerGetAttributes(&attr,reinterpret_cast<const void*>(externo)),"hipPointerGetAttributes(externo)");
        exigir(attr.type==hipMemoryTypeDevice && attr.device==0,"D2D allocation externa deve ser GPU device0");
        hipDeviceptr_t base=nullptr;size_t total=0;
        conferir_hip_transporte(hipMemGetAddressRange(&base,&total,reinterpret_cast<hipDeviceptr_t>(externo)),"hipMemGetAddressRange(externo)");
        const auto inicio=reinterpret_cast<uint64_t>(base);
        exigir(externo>=inicio && externo-inicio<=total && bytes<=total-(externo-inicio),"D2D span externo excede allocation");
        exigir(destino<=origem ? bytes<=origem-destino : bytes<=destino-origem,"D2D intervalos sobrepostos");
        transmitir_cuda(s,stream_produtor,[&] {
            auto* host=s.tensores.host_mapeado(destino,bytes);
            conferir_hip_transporte(hipMemcpyAsync(host?host:reinterpret_cast<void*>(destino),reinterpret_cast<const void*>(origem),
                size_t(bytes),host?hipMemcpyDeviceToHost:hipMemcpyDeviceToDevice,s.transporte),
                host?"hipMemcpyAsync(D2H_mapeado)":"hipMemcpyAsync(D2D)");
        });
}
extern "C" MK_API int mk_copiar_cuda(void* ptr,uint64_t destino,uint64_t origem,uint64_t bytes,uint64_t stream_produtor) {
    return chamada(ptr,[&](Sessao& s){transportar_cuda(s,destino,origem,bytes,stream_produtor,false);});
}
extern "C" MK_API int mk_ler_cuda(void* ptr,uint64_t destino,uint64_t origem,uint64_t bytes,uint64_t stream_destino) {
    // Replay síncrono concluído; lease ATOM assíncrono é recusado pelo owner.
    // O evento emprestado espera usos anteriores do destino Torch antes da cópia.
    return chamada(ptr,[&](Sessao& s){transportar_cuda(s,destino,origem,bytes,stream_destino,true);});
}
extern "C" MK_API int mk_ler_cuda_lote(void* ptr,uint64_t destino,
    const leitura::LeituraGPU* entradas,uint32_t n,uint64_t bytes,uint64_t stream_destino) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir(n && n<=leitura::MAX_LEITURAS && entradas &&
            reinterpret_cast<uintptr_t>(entradas)%alignof(leitura::LeituraGPU)==0,
            "Tabela D2D lote ausente/desalinhada/excessiva");
        exigir(destino && bytes && bytes<=UINT64_MAX-destino,"Destino D2D lote invalido");
        // Copiar somente metadata HOST; nada numérico e nenhuma API de emissão.
        const std::vector<leitura::LeituraGPU> plano(entradas,entradas+n);
        leitura::validar_leituras(plano.data(),n,bytes,s.faixas);
        hipPointerAttribute_t attr{};
        conferir_hip_transporte(hipPointerGetAttributes(&attr,reinterpret_cast<const void*>(destino)),"hipPointerGetAttributes(lote_destino)");
        exigir(attr.type==hipMemoryTypeDevice && attr.device==0,"D2D lote externo deve ser GPU device0");
        hipDeviceptr_t base=nullptr;size_t total=0;
        conferir_hip_transporte(hipMemGetAddressRange(&base,&total,reinterpret_cast<hipDeviceptr_t>(destino)),"hipMemGetAddressRange(lote_destino)");
        const auto inicio=reinterpret_cast<uint64_t>(base);
        exigir(destino>=inicio && destino-inicio<=total && bytes<=total-(destino-inicio),"D2D lote destino excede allocation");
        for(const auto& l:plano)exigir(destino<=l.endereco ? bytes<=l.endereco-destino :
            l.nbytes<=destino-l.endereco,"D2D lote origem/destino sobrepostos");
        // Mesmo stream/eventos/latch/fence finito do transporte escalar.
        transmitir_cuda(s,stream_destino,[&] {
            for(size_t ordinal=0;ordinal<plano.size();++ordinal) {
                const auto& l=plano[ordinal];
                const auto fase=std::string("hipMemcpyAsync(D2D_lote faixa=")+std::to_string(ordinal)+
                    " origem="+std::to_string(l.endereco)+" offset="+std::to_string(l.offset_destino)+
                    " bytes="+std::to_string(l.nbytes)+")";
                conferir_hip_transporte(hipMemcpyAsync(
                    reinterpret_cast<void*>(destino+l.offset_destino),reinterpret_cast<const void*>(l.endereco),
                    size_t(l.nbytes),hipMemcpyDeviceToDevice,s.transporte),fase.c_str());
            }
        });
    });
}
extern "C" MK_API int mk_ler(void* ptr,uint64_t endereco,void* dados,uint64_t bytes) {
    return chamada(ptr,[&](Sessao& s) {
        exigir((dados || !bytes) && s.possui(endereco,bytes),"Leitura fora da sessao/dados nulos");
        if (bytes) {
            if (auto* host=s.tensores.host_mapeado(endereco,bytes)) {
                // A arena mapeada admite somente bindings readonly; seus uploads
                // HOST/CUDA terminam antes de retornar. Ler o proprietário HOST
                // evita uma transferência HIP para conferir cada banco residente.
                exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
                for (const auto& captura:s.capturas)
                    exigir(!captura->invalido,"Leitura mapeada recusada apos captura invalidada");
                std::memcpy(dados,host,size_t(bytes));
            } else hip(hipMemcpy(dados,reinterpret_cast<const void*>(endereco),size_t(bytes),hipMemcpyDeviceToHost));
        }
    });
}
extern "C" MK_API int mk_ler_varios(void* ptr,const leitura::LeituraGPU* leituras,
    uint32_t quantidade,void* destino,uint64_t bytes) {
    return chamada(ptr,[&](Sessao& s) {
        s.leitor.ler(leituras,quantidade,destino,bytes,s.faixas);
    });
}
extern "C" MK_API int mk_executar(void* ptr,const char* raw,uint64_t bytes,const VinculoGPU* bindings,
    uint32_t nb,const uint64_t* catalogo,uint64_t ncat,uint32_t seed,ResultadoSessao* out) {
    if (out) *out={};
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir_sem_lote(s);
        exigir(s.tensores.mapeadas.empty(),"Bancos mapeados locais exigem captura/replay privado");
        exigir(out && raw && bytes>=256 && bytes<=std::numeric_limits<size_t>::max() && bindings && nb,"Argumentos MKG1/bindings invalidos");
        exigir((!ncat && !catalogo) || (catalogo && ncat==uint64_t(nb)*dimensoes_modelo::EXPERTS),
            "Catalogo HOST tem tamanho invalido");
        auto g=carregar_admitido(&carregar_grafo_bytes,std::vector<char>(raw,raw+size_t(bytes)),s.limite_tarefas);
        std::vector<VinculoGPU> v(bindings,bindings+nb); conferir_bindings(s,g,v);
        std::vector<uint64_t> cat; if (ncat) cat.assign(catalogo,catalogo+size_t(ncat));
        const auto tabelas=conferir_tabelas(s,g,v); conferir_catalogo(s,g,v,cat);
        // O único executor de tarefas é o programa estático publicado por mk_calibracao_cadeia (consumido aqui).
        exigir(s.cadeia_armada,"mk_executar exige o programa estatico de producao armado por mk_calibracao_cadeia; "
            "nao existe outro executor de tarefas");
        s.cadeia_armada=false;
        (void)seed;  // ABI: o programa estático não depende de semente (dependências da lista respeitadas)
        // Recursos por chamada: destruídos após sync, não acumulados entre chamadas.
        Arena recursos;
        std::vector<uint32_t> visitas(g.tarefas.size(),0);
        ConfigRuntime c{recursos.copiar(MK_TAREFAS_GPU(g,v)),recursos.copiar(g.acessos),recursos.copiar(g.parametros),
            nullptr,nullptr,recursos.copiar(v),nullptr,nullptr,nullptr,recursos.copiar(visitas),
            recursos.reservar<ControleGPU>(1),cat.empty() ? nullptr : recursos.copiar(cat),uint32_t(g.tarefas.size()),
            g.nbuffers,LIMITE_ESPERA_PADRAO,0};
        sondar(s,c); s.resumo(*out);
        validar_grid(out->grid,s.sondados*s.mps);
        ControleGPU ctrl{};
        hip(hipMemcpy(c.controle,&ctrl,sizeof(ctrl),hipMemcpyHostToDevice));
        exigir_latch_limpo(s);
        hipDeviceptr_t global=nullptr;size_t bytes_global=0;
        hip(hipModuleGetGlobal(&global,&bytes_global,s.modulo,calibracao::SIMBOLO));
        exigir(global && bytes_global==sizeof(calibracao::DestinoCalib),"Modulo sem programa estatico compativel");
        const calibracao::DestinoCalib inativo{};
        try {
            hip(hipEventRecord(s.comeco)); void* args[]={&c};
            hip(hipModuleLaunchKernel(s.funcao,out->grid,1,1,128,1,1,0,nullptr,args,nullptr));
            hip(hipEventRecord(s.fim)); hip(hipEventSynchronize(s.fim));
        } catch(...) { hipMemcpy(global,&inativo,sizeof(inativo),hipMemcpyHostToDevice); throw; }
        // O programa vale para um lançamento: o descritor volta inativo antes de qualquer conferência.
        hip(hipMemcpy(global,&inativo,sizeof(inativo),hipMemcpyHostToDevice));
        hip(hipEventElapsedTime(&out->tempo_ms,s.comeco,s.fim));
        hip(hipMemcpy(&ctrl,c.controle,sizeof(ctrl),hipMemcpyDeviceToHost));
        out->erro_runtime=ctrl.erro; out->concluidas=ctrl.concluidas;
        if (ctrl.erro || ctrl.concluidas!=c.ntarefas || ctrl.publicadas!=c.ntarefas || ctrl.residentes!=out->grid ||
            ctrl.cabeca!=c.ntarefas || ctrl.cauda!=c.ntarefas) {
            std::ostringstream msg; msg<<"Runtime erro="<<ctrl.erro<<", completas="<<ctrl.concluidas<<"/"<<c.ntarefas
                <<", residentes="<<ctrl.residentes<<"/"<<out->grid;
            // Entrega síncrona do diagnóstico DEF-A3; o latch volta limpo.
            const auto l=ler_latch(s.latch); if(l.erro) msg<<"; "<<descrever_latch(l);
            rearmar_apos_entrega(s); throw std::runtime_error(msg.str());
        }
        hip(hipMemcpy(visitas.data(),c.visitas,visitas.size()*4,hipMemcpyDeviceToHost));
        exigir(std::all_of(visitas.begin(),visitas.end(),[](auto x){return x==2;}),"Visita nao unica");
        publicar_protecoes(s,v,tabelas);
    });
}

// Reservas da captura na ordem de mk_capturar: origem (tarefas, acessos, parâmetros, vínculos, visitas, controle,
// catálogo) e frame (tarefas, acessos, parâmetros, vínculos, visitas, controle).
void configurar_recursos_captura(Arena& arena,const GrafoHost& g,size_t nb,size_t ncat,Arena* compartilhada=nullptr) {
    const auto tarefas=Arena::bytes_pedido<TarefaGPU>(g.tarefas.size());
    const auto acessos=Arena::bytes_pedido<AcessoGPU>(g.acessos.size());
    const auto parametros=Arena::bytes_pedido<ParametroGPU>(g.parametros.size());
    const auto vinculos=Arena::bytes_pedido<VinculoGPU>(nb);
    const auto visitas=Arena::bytes_pedido<uint32_t>(g.tarefas.size());
    const auto controle=Arena::bytes_pedido<ControleGPU>(1);
    std::vector<size_t> pedidos={tarefas,acessos,parametros,vinculos,visitas,controle};
    if(ncat)pedidos.push_back(Arena::bytes_pedido<uint64_t>(ncat));
    pedidos.insert(pedidos.end(),{tarefas,acessos,parametros,vinculos,visitas,controle});
    if(compartilhada) {
        // Mesma sequência/alinhamento: a faixa tem exatamente a soma alinhada dos pedidos.
        const size_t soma=Arena::soma_pedidos(pedidos);
        arena.adotar(reinterpret_cast<char*>(compartilhada->reservar<char>(soma)),soma);
    } else arena.configurar_pedidos(pedidos);
}

// Admissão e recursos da captura (descritores de origem e do frame, sonda de residência). O grafo executável é
// montado por mk_captura_cadeia com o programa estático de produção; sem ele a captura não é replayável.
extern "C" MK_API void* mk_capturar(void* ptr,const char* raw,uint64_t bytes,const VinculoGPU* bindings,
    uint32_t nb,const uint64_t* catalogo,uint64_t ncat,uint32_t seed,const PedidoCaptura* pedido) {
    void* handle=nullptr;
    if(chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir_sem_lote(s);
        exigir(raw && bytes>=256 && bytes<=std::numeric_limits<size_t>::max() && bindings && nb,"Argumentos MKG1/bindings invalidos");
        exigir((!ncat && !catalogo) || (catalogo && ncat==uint64_t(nb)*dimensoes_modelo::EXPERTS),
            "Catalogo HOST tem tamanho invalido");
        auto g=carregar_admitido(&carregar_grafo_bytes,std::vector<char>(raw,raw+size_t(bytes)),s.limite_tarefas);
        std::vector<VinculoGPU> v(bindings,bindings+nb); conferir_bindings(s,g,v);
        std::vector<uint64_t> cat; if(ncat) cat.assign(catalogo,catalogo+size_t(ncat));
        const auto tabelas=conferir_tabelas(s,g,v); conferir_catalogo(s,g,v,cat);
        PedidoCaptura p{}; if(pedido) p=*pedido;
        exigir(pedido_captura_valido(p,v.data(),nb),"Contrato HOST de captura invalido (flags 0)");
        (void)seed;  // ABI: o programa estático não depende de semente
        auto capt=std::make_unique<Captura>(); auto& a=capt->recursos;
        capt->funcao=s.funcao;
        auto nt=uint32_t(g.tarefas.size());
        std::vector<uint32_t> visitas(nt,0);
        configurar_recursos_captura(a,g,v.size(),cat.size(),s.arena_capturas?&s.recursos_capturas:nullptr);
        capt->origem={a.copiar(MK_TAREFAS_GPU(g,v)),a.copiar(g.acessos),a.copiar(g.parametros),nullptr,nullptr,
            a.copiar(v),nullptr,nullptr,nullptr,a.copiar(visitas),a.copiar(std::vector<ControleGPU>{ControleGPU{}}),
            cat.empty()?nullptr:a.copiar(cat),nt,nb,limite_espera_captura(p),0};
        capt->frame={a.copiar(MK_TAREFAS_GPU(g,v)),a.copiar(g.acessos),a.copiar(g.parametros),nullptr,nullptr,
            a.copiar(v),nullptr,nullptr,nullptr,a.reservar<uint32_t>(nt),a.reservar<ControleGPU>(1),
            capt->origem.enderecos_experts,nt,nb,limite_espera_captura(p),0};
        const auto chave=consultar_recursos_residencia(s,capt->funcao,capt->frame);
        capt->informados=chave.informados;capt->registros=chave.registros;capt->shared=chave.shared;
        std::printf("Captura recursos: registros=%u shared=%u ocupacao=%u/MP\n",
            chave.registros,chave.shared,chave.informados);std::fflush(stdout);
        capt->sondados=sondar_captura(s,chave,capt->frame,static_cast<void*>(&capt->frame));
        capt->operacionais=operacionais_politica(s,capt->sondados);capt->grid=capt->operacionais*s.mps;
        validar_grid(capt->grid,capt->sondados*s.mps);
        garantir_parciais_qsa(s,capt->grid);
        capt->visitas.resize(nt);capt->latch=s.latch;
        capt->repeticao_insegura=calcular_repeticao_insegura(g);
        std::printf("Captura repeticao: tarefas=%u inseguras=%zu\n",nt,
            capt->repeticao_insegura.empty() ? size_t(nt) :
            size_t(std::count(capt->repeticao_insegura.begin(),capt->repeticao_insegura.end(),uint8_t(1))));
        std::fflush(stdout);
        capt->cadeia_nacessos=g.acessos.size();capt->cadeia_nparametros=g.parametros.size();
        s.capturas.reserve(s.capturas.size()+1);
        publicar_protecoes(s,v,tabelas);
        handle=capt.get();s.capturas.push_back(std::move(capt));
    }))return nullptr;
    return handle;
}
/**
 * Audita o forward concluído de uma captura sobre o controle já lido do device.
 *
 * @param filho captura cujo replay terminou (evento sincronizado)
 * @param ctrl controle do frame lido depois do último lançamento desse replay
 * @param out resultado do replay (erro_runtime e concluidas)
 * @param visitas_host visitas já copiadas para o HOST depois do último lançamento (AUDITORIA-ANTECIPADA do lote ou do
 *   mk_replay), ou nulo para lê-las aqui do device
 * @return void
 * @throws std::runtime_error: controle com erro ou incompleto (diagnóstico do latch/DIAG-TF) ou visita não única
 * @llmdoc Recebe o controle para o mk_replay e a conclusão do lote não o relerem: a cópia enfileirada depois do último
 *   lançamento já o trouxe, com o device parado, e nada o escreve entre essa leitura e a auditoria. As visitas são
 *   lidas aqui (hipMemcpy síncrona) ou vêm da mesma cópia enfileirada, feita depois da mesma cerca; a conferência é a
 *   mesma.
 */
void auditar_forward(Captura& filho,const ControleGPU& ctrl,ResultadoSessao* out,const uint32_t* visitas_host=nullptr) {
                out->erro_runtime=ctrl.erro;
                // PROLOGO-ENXUTO: programa estático de produção sem residentes/cabeca/cauda/publicadas no kernel; ficam
                // erro, concluidas == ntarefas e visitas == 2 em todas as tarefas (abaixo): cada tarefa executada uma vez.
                const bool pe_enxuto=filho.enxuto && filho.cadeia_desc;
                if(ctrl.erro || ctrl.concluidas!=filho.frame.ntarefas || (!pe_enxuto && (ctrl.publicadas!=filho.frame.ntarefas ||
                    ctrl.residentes!=filho.grid || ctrl.cabeca!=filho.frame.ntarefas || ctrl.cauda!=filho.frame.ntarefas))) {
                    // DEF-A3: child pulado/interrompido ou primeiro erro; diagnóstico do latch.
                    std::string msg="Controle do replay incompleto ou com erro: erro="+std::to_string(ctrl.erro)+
                        "("+nome_erro_runtime(ctrl.erro)+") concluidas="+std::to_string(ctrl.concluidas)+"/"+
                        std::to_string(filho.frame.ntarefas);
                    if(ctrl.erro==latch::ERRO_LATCH_ANTERIOR) msg+=" child pulado/interrompido por erro anterior no replay";
                    std::string diag_tf;
                    if(filho.cadeia_desc) try { diag_tf=diagnostico_espera_cadeia(filho,out->tempo_ms); }
                        catch(const std::exception& e) { diag_tf=std::string(" DIAG-TF falhou: ")+e.what(); }
                    throw std::runtime_error(msg+diagnostico_latch_child(filho)+diag_tf);
                }
                if(visitas_host) std::memcpy(filho.visitas.data(),visitas_host,filho.visitas.size()*4);
                else hip(hipMemcpy(filho.visitas.data(),filho.frame.visitas,filho.visitas.size()*4,hipMemcpyDeviceToHost));
                exigir(std::all_of(filho.visitas.begin(),filho.visitas.end(),[](auto x){return x==2;}),"Replay executou visita nao unica");
                out->concluidas+=ctrl.concluidas;

}
/**
 * Audita o forward concluído de uma captura, lendo o controle do frame.
 *
 * @param filho captura cujo replay terminou (evento sincronizado)
 * @param out resultado do replay (erro_runtime e concluidas)
 * @return void
 * @throws std::runtime_error: os de auditar_forward(filho, ctrl, out) ou falha HIP na leitura
 * @llmdoc Para quem ainda não leu o controle: filhos do grafo composto e adaptadores ATOM.
 */
void auditar_forward(Captura& filho,ResultadoSessao* out) {
    ControleGPU ctrl{};hip(hipMemcpy(&ctrl,filho.frame.controle,sizeof(ctrl),hipMemcpyDeviceToHost));
    auditar_forward(filho,ctrl,out);
}
/**
 * AUDITORIA-ANTECIPADA: posições, na memória fixada da sessão, das leituras enfileiradas de uma conclusão de lote ou
 * de um lançamento do mk_replay.
 */
struct LeiturasAuditoriaLote {
    std::vector<uint64_t> controles;  ///< ControleGPU do frame de cada captura, na ordem de `capturas`
    std::vector<uint64_t> visitas;    ///< visitas (uint32 por tarefa) do frame de cada captura, na mesma ordem
    uint64_t latch=0;                 ///< LatchErroGPU da sessão (zerado no HOST quando o módulo não tem latch)
};
/**
 * AUDITORIA-ANTECIPADA: enfileira no stream dos lançamentos, atrás de todos eles e da marca `fim`, as leituras D2H
 * que a auditoria confere (latch, controle e visitas de cada captura) e marca o evento da auditoria.
 *
 * @param s sessão
 * @param capturas capturas distintas auditadas: as do lote, ou a única captura simples do mk_replay
 * @param fila stream do lote, ou o stream da captura no mk_replay
 * @return LeiturasAuditoriaLote posições das leituras em `s.auditoria_host`, válidas depois do evento
 * @throws std::runtime_error falha HIP (reserva da memória fixada, cópia ou evento)
 * @llmdoc Os mesmos bytes que as hipMemcpy síncronas liam depois da cerca: na fila, as cópias começam depois do último
 *   lançamento e nada mais escreve controle, visitas ou latch até o evento. Primeiro as leituras pequenas (latch e
 *   controles), depois as visitas, para o runtime juntá-las em poucas submissões. A memória fixada só cresce (máx. do
 *   pedido, 2× a atual, 256 KiB), e só depois do evento da auditoria anterior. A conclusão de lote e o mk_replay
 *   dividem a memória fixada e o evento sem disputa: o mk_replay recusa lote aberto (exigir_sem_lote) e cada um
 *   espera o evento antes de ler.
 */
static LeiturasAuditoriaLote enfileirar_leituras_auditoria(Sessao& s,const std::vector<Captura*>& capturas,
                                                           hipStream_t fila) {
    const auto alinhar=[](uint64_t x) { return (x+63)&~uint64_t(63); };
    LeiturasAuditoriaLote r;
    uint64_t total=alinhar(sizeof(latch::LatchErroGPU));
    for(size_t i=0;i<capturas.size();++i) { r.controles.push_back(total);total=alinhar(total+sizeof(ControleGPU)); }
    for(const auto* c:capturas) { r.visitas.push_back(total);total=alinhar(total+c->visitas.size()*4); }
    if(total>s.auditoria_bytes) {
        if(s.auditoria_evento) hip(hipEventSynchronize(s.auditoria_evento));
        if(s.auditoria_host) { hip(hipHostFree(s.auditoria_host));s.auditoria_host=nullptr;s.auditoria_bytes=0; }
        const uint64_t bytes=std::max<uint64_t>({total,2*s.auditoria_bytes,uint64_t(256)<<10});
        hip(hipHostMalloc(&s.auditoria_host,size_t(bytes),hipHostMallocDefault));
        s.auditoria_bytes=bytes;
    }
    if(!s.auditoria_evento) hip(hipEventCreateWithFlags(&s.auditoria_evento,hipEventDisableTiming));
    auto* base=static_cast<char*>(s.auditoria_host);
    if(s.latch) hip(hipMemcpyAsync(base+r.latch,s.latch,sizeof(latch::LatchErroGPU),hipMemcpyDeviceToHost,fila));
    else std::memset(base+r.latch,0,sizeof(latch::LatchErroGPU));
    for(size_t i=0;i<capturas.size();++i)
        hip(hipMemcpyAsync(base+r.controles[i],capturas[i]->frame.controle,sizeof(ControleGPU),hipMemcpyDeviceToHost,fila));
    for(size_t i=0;i<capturas.size();++i) if(!capturas[i]->visitas.empty())
        hip(hipMemcpyAsync(base+r.visitas[i],capturas[i]->frame.visitas,capturas[i]->visitas.size()*4,
                           hipMemcpyDeviceToHost,fila));
    hip(hipEventRecord(s.auditoria_evento,fila));
    return r;
}
/**
 * Replay síncrono de uma captura com programa estático (ou de um grafo composto MTP), com auditoria do forward.
 *
 * @param ptr sessão
 * @param graph captura da sessão
 * @param out resultado (tempo hipEvent, grid, erro_runtime, concluidas)
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc Relança até RELANCAMENTOS_MAXIMOS vezes só por TIMEOUT-FILA/RESIDENCIA com relançamento seguro. Fora do
 *   composto, cada lançamento enfileira atrás da marca `fim` as leituras de latch, controle e visitas
 *   (AUDITORIA-ANTECIPADA, as mesmas do lote) e a cerca é o evento delas: uma espera por lançamento no lugar das três
 *   hipMemcpy síncronas. As leituras do último lançamento são as que a auditoria e a conferência final do latch usam;
 *   o latch continua conferido limpo antes do lançamento (leitura síncrona) e depois dele. O grafo composto MTP segue
 *   com as leituras síncronas de sempre. Falha invalida a captura.
 */
extern "C" MK_API int mk_replay(void* ptr,void* graph,ResultadoSessao* out) {
    if(out)*out={};
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir_sem_lote(s);
        exigir(out!=nullptr,"Resultado de replay nulo");auto& c=obter_captura(s,graph);
        exigir(!c.invalido,"Grafo invalidado por falha anterior; destrua e recrie");
        exigir(c.composto || c.cadeia_desc,"Captura sem programa estatico (mk_captura_cadeia): nao existe outro executor");
        for(const auto* filho:c.filhos)exigir(!filho->invalido,"Child do grafo composto invalidado por falha anterior");
        out->grid=c.grid;out->blocos_por_mp=c.operacionais;out->multiprocessadores=s.mps;
        out->registros=c.registros;out->shared_bytes=c.shared;
        exigir_latch_limpo(s);
        try {
            instanciar_standalone(c);
            // TIMEOUT-FILA: uma CTA do grid que não fica residente (vaga da iGPU ocupada por outro processo) faz as
            // outras esperarem o prazo e arma o latch com poucas tarefas concluídas (no PROLOGO-ENXUTO, nenhuma:
            // TIMEOUT_RESIDENCIA de pe_residencia, linha RELANCAMENTO-RESIDENCIA). Se toda tarefa concluída é
            // repetível (relancamento_seguro), o passo é relançado inteiro (o grafo zera controle, visitas,
            // bandeiras e registros); até RELANCAMENTOS_MAXIMOS vezes por passo, depois a falha segue como antes.
            constexpr uint32_t RELANCAMENTOS_MAXIMOS=3;
            // Sem composto há cadeia_desc (exigido acima): latch, controle e visitas de cada lançamento vão para a
            // memória fixada atrás da marca `fim` e a cerca é o evento dessas leituras (AUDITORIA-ANTECIPADA). Ao sair
            // do laço, as leituras são as do último lançamento e a auditoria as usa em vez de relê-las.
            ControleGPU ctrl{};
            latch::LatchErroGPU latch_lido{};
            const uint32_t* visitas_lidas=nullptr;
            for(uint32_t tentativa=0;;++tentativa) {
                hip(hipEventRecord(s.comeco,c.stream));hip(hipGraphLaunch(c.executavel,c.stream));
                hip(hipEventRecord(s.fim,c.stream));
                if(c.composto) {
                    hip(hipEventSynchronize(s.fim));hip(hipEventElapsedTime(&out->tempo_ms,s.comeco,s.fim));
                    break;
                }
                const auto leituras=enfileirar_leituras_auditoria(s,{&c},c.stream);
                hip(hipEventSynchronize(s.auditoria_evento));
                hip(hipEventElapsedTime(&out->tempo_ms,s.comeco,s.fim));
                const auto* lidas=static_cast<const char*>(s.auditoria_host);
                std::memcpy(&ctrl,lidas+leituras.controles[0],sizeof(ctrl));
                std::memcpy(&latch_lido,lidas+leituras.latch,sizeof(latch_lido));
                visitas_lidas=reinterpret_cast<const uint32_t*>(lidas+leituras.visitas[0]);
                conferir_marcas_espera(c,ctrl.erro,out->tempo_ms);
                if(tentativa>=RELANCAMENTOS_MAXIMOS) break;
                if(ctrl.erro!=uint32_t(ErroRuntime::TIMEOUT_FILA) && ctrl.erro!=uint32_t(ErroRuntime::TIMEOUT_RESIDENCIA)) break;
                std::string motivo;
                const bool seguro=relancamento_seguro(c,c.cadeia_d.saida,motivo);
                std::fprintf(stderr,"RELANCAMENTO-TF tentativa=%u erro=%u(%s) tempo_ms=%.3f %s %s\n",tentativa+1,ctrl.erro,
                    nome_erro_runtime(ctrl.erro),double(out->tempo_ms),motivo.c_str(),seguro?"relancar":"recusado");
                std::fflush(stderr);
                if(!seguro) break;
                relatar_relancamento_residencia(c,ctrl,0,tentativa+1);
                rearmar_latch(s.latch);
                exigir_latch_limpo(s);
            }

            latch::LatchErroGPU latch_final{};
            if(c.composto) {
                uint32_t erro=0;hip(hipMemcpy(&erro,c.erro_mtp,4,hipMemcpyDeviceToHost));
                out->erro_runtime=erro;
                if(erro) {
                    const auto l=ler_latch(s.latch);
                    throw std::runtime_error(std::string("Controle MTP sinalizou falha e rollback")+
                        (l.erro ? "; "+descrever_latch(l) : std::string()));
                }
                // Cada child possui um contador reutilizado. Auditar o último
                // forward de cada child; o latch MTP verifica os anteriores.
                for(auto* filho:c.filhos)auditar_forward(*filho,out);
                latch_final=ler_latch(s.latch);
            } else {
                auditar_forward(c,ctrl,out,visitas_lidas);
                latch_final=latch_lido;
            }
            // Nenhum child deste replay registrou erro: um latch armado é externo.
            exigir(!latch_final.erro,(descrever_latch(latch_final)+" durante replay sincrono").c_str());
        } catch(...) {c.invalido=true;rearmar_apos_entrega(s);throw;}
    });
}
/**
 * Instancia o executável HIP de uma captura com programa estático, sem lançar nada.
 *
 * @param ptr sessão
 * @param graph captura de mk_capturar com mk_captura_cadeia já aplicada (ou composta)
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc Antecipa o instanciar_standalone que o primeiro mk_replay/mk_replay_enfileirar faria (hipGraphInstantiate
 *   e o stream non-blocking da captura simples): mesmo grafo, mesmo executável, nenhum lançamento nem leitura, então
 *   os bits não mudam. Idempotente; uma composição MTP posterior que aposente o child volta a instanciá-lo no replay.
 */
extern "C" MK_API int mk_instanciar(void* ptr,void* graph) {
    return chamada(ptr,[&](Sessao& s) {
        auto& c=obter_captura(s,graph);
        exigir(!c.invalido,"Grafo invalidado por falha anterior; destrua e recrie");
        exigir(c.composto || c.cadeia_desc,"Captura sem programa estatico (mk_captura_cadeia): nada a instanciar");
        instanciar_standalone(c);
    });
}
/**
 * Abre um lote de replays enfileirados no stream do chamador.
 *
 * @param ptr sessão
 * @param stream stream HIP do lote (0 = stream nulo), o mesmo das cópias de entrada do chamador
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc D-MI350-12: a conferência do latch sai de cada lançamento e fica uma vez aqui (limpo antes do primeiro)
 *   e uma vez em mk_lote_concluir. O evento comeco marca o início do lote no stream; a medida devolvida na conclusão
 *   é o intervalo GPU do lote inteiro, cópias incluídas. A série nova (nunca 0) separa o instantâneo LOTE-TF deste
 *   lote do de lotes anteriores sem limpar nada no device. LATCH-CONFERIDO: quando a chamada anterior da sessão foi
 *   a conclusão de lote que leu o latch limpo depois da cerca, a releitura síncrona (uma ida e volta da GPU) é
 *   dispensada: nada lançou trabalho desde então (todo lançamento da sessão passa por uma chamada mk_*).
 */
extern "C" MK_API int mk_lote_iniciar(void* ptr,uint64_t stream) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir_sem_lote(s);
        const bool latchConferido=s.latch_limpo_na_chamada && s.chamadas==s.latch_limpo_na_chamada+1;
        s.latch_limpo_na_chamada=0;
        if(!latchConferido) exigir_latch_limpo(s);
        hip(hipEventRecord(s.comeco,reinterpret_cast<hipStream_t>(stream)));
        s.lote=Sessao::LoteReplays{};
        s.lote.ativo=true;s.lote.stream=stream;
        if(!++s.series_lote) ++s.series_lote;  // série 0 é a do instantâneo recém-zerado
        s.lote.serie=s.series_lote;
    });
}
/**
 * LOTE-PREPARO (ABI legada 128 B): lança mk_copias_lancamento com EntradasLoteGPULegado (2 escritas + 1 cópia).
 *
 * @param funcao kernel mk_copias_lancamento do módulo
 * @param guarda instantâneo LOTE-TF (controle 0 = ausente)
 * @param entradas ABI legada fixa de 128 B
 * @param fila stream da fila (do lote ou da captura do grafo)
 * @return void
 * @throws std::runtime_error falha de lançamento (hip())
 * @llmdoc Compatível com todos os módulos persistente.hsaco (P2P3, 838-r1 e novos).
 */
static void lancar_copias_lancamento_legado(hipFunction_t funcao,lote::GuardaLoteGPU guarda,
                                            lote::EntradasLoteGPULegado entradas,hipStream_t fila) {
    const auto& k=entradas.copia;
    const uint64_t unidades=k.destino ? (k.vetores ? k.palavras/4 : k.palavras) : 0;
    const uint32_t blocos=uint32_t(std::min<uint64_t>(std::max<uint64_t>((unidades+255)/256,1),1024));
    void* argumentos[]={&guarda,&entradas};
    hip(hipModuleLaunchKernel(funcao,blocos,1,1,256,1,1,0,fila,argumentos,nullptr));
}
/**
 * LOTE-PREPARO (A1.3a, ABI v2 512 B): lança mk_copias_lancamento_v2 com EntradasLoteGPU (8 escritas + 4 cópias).
 *
 * @param funcao kernel mk_copias_lancamento_v2 do módulo
 * @param guarda instantâneo LOTE-TF (controle 0 = ausente)
 * @param entradas tabela ampliada EntradasLoteGPU
 * @param fila stream da fila
 * @return void
 * @throws std::runtime_error falha de lançamento (hip())
 * @llmdoc Só chamado quando o módulo HSACO carregado exporta mk_copias_lancamento_v2.
 */
static void lancar_copias_lancamento_v2(hipFunction_t funcao,lote::GuardaLoteGPU guarda,lote::EntradasLoteGPU entradas,
                                        hipStream_t fila) {
    uint64_t unidades=0;
    for(const auto& k:entradas.copias) {
        if(!k.destino) continue;
        const uint64_t u=k.vetores ? k.palavras/4 : k.palavras;
        if(u>unidades) unidades=u;
    }
    const uint32_t blocos=uint32_t(std::min<uint64_t>(std::max<uint64_t>((unidades+255)/256,1),1024));
    void* argumentos[]={&guarda,&entradas};
    hip(hipModuleLaunchKernel(funcao,blocos,1,1,256,1,1,0,fila,argumentos,nullptr));
}
/**
 * Empacota EntradasLoteGPU na ABI legada de 128 B quando o HSACO não exporta mk_copias_lancamento_v2.
 *
 * @param e entradas validadas do lançamento
 * @return lote::EntradasLoteGPULegado estrutura de 128 B
 * @throws std::runtime_error se houver mais de 2 escritas ou mais de 1 cópia num HSACO legado
 * @llmdoc Guarda estrutural: impede que um struct de 512 B chegue a um kernel legado de 128 B.
 */
static lote::EntradasLoteGPULegado empacotar_entradas_legado(const lote::EntradasLoteGPU& e) {
    for(size_t i=2;i<lote::MAX_ESCRITAS_LOTE;++i)
        exigir(!e.escritas[i].destino && !e.escritas[i].palavras,
               "HSACO legado (sem mk_copias_lancamento_v2) suporta no maximo 2 escritas imediatas");
    for(size_t i=1;i<lote::MAX_COPIAS_LOTE;++i)
        exigir(!e.copias[i].destino && !e.copias[i].origem && !e.copias[i].palavras,
               "HSACO legado (sem mk_copias_lancamento_v2) suporta no maximo 1 copia D2D");
    lote::EntradasLoteGPULegado leg{};
    leg.escritas[0]=e.escritas[0];
    leg.escritas[1]=e.escritas[1];
    leg.copia=e.copias[0];
    return leg;
}
/**
 * LOTE-PREPARO: confere as entradas de um lançamento contra a sessão e a captura antes de qualquer lançamento.
 *
 * @param s sessão
 * @param c captura que vai lançar depois das entradas
 * @param e escritas imediatas e cópia pedidas
 * @return void
 * @throws std::runtime_error escrita fora de 1..8 palavras, destino fora de tensor da sessão, endereço desalinhado,
 *   faixa com overflow, cópia vazia ou regiões de escrita sobrepostas entre si, à origem da cópia, ao controle, aos
 *   registros da captura ou ao instantâneo LOTE-TF
 * @llmdoc Os destinos têm de ser tensores da sessão (s.faixas, nunca controle interno). Com regiões de escrita
 *   disjuntas entre si e de toda região lida no mesmo kernel, a ordem das partes dentro dele não é observável.
 */
static void conferir_entradas_lote(const Sessao& s,const Captura& c,const lote::EntradasLoteGPU& e) {
    using Faixa=std::pair<uint64_t,uint64_t>;
    std::vector<Faixa> escritas;
    const auto tensor=[&](uint64_t endereco,uint64_t bytes) {
        for(const auto& f:s.faixas)
            if(endereco>=f.first && endereco-f.first<=f.second && bytes<=f.second-(endereco-f.first)) return true;
        return false;
    };
    for(const auto& w:e.escritas) {
        if(!w.destino) { exigir(!w.palavras,"Escrita de lote sem destino com palavras"); continue; }
        exigir(w.palavras && w.palavras<=lote::PALAVRAS_ESCRITA_MAXIMAS && w.destino%4==0 &&
               tensor(w.destino,uint64_t(w.palavras)*4),"Escrita de lote fora de 1..8 palavras, desalinhada ou fora de tensor");
        escritas.push_back({w.destino,uint64_t(w.palavras)*4});
    }
    std::vector<Faixa> protegidas;
    protegidas.reserve(lote::MAX_COPIAS_LOTE+3);
    for(const auto& k:e.copias) {
        if(k.destino) {
            exigir(k.palavras && k.palavras<=std::numeric_limits<uint64_t>::max()/4 && k.destino%4==0 && k.origem &&
                   k.origem%4==0 && k.origem<=std::numeric_limits<uint64_t>::max()-k.palavras*4 &&
                   tensor(k.destino,k.palavras*4),"Copia de lote vazia, desalinhada, com overflow ou fora de tensor");
            exigir(!k.vetores || (k.destino%16==0 && k.origem%16==0 && k.palavras%4==0),"Copia vetorial de lote desalinhada");
            escritas.push_back({k.destino,k.palavras*4});
            protegidas.push_back({k.origem,k.palavras*4});
        } else exigir(!k.palavras && !k.origem,"Copia de lote sem destino com origem");
    }
    const auto sobrepoe=[](Faixa a,Faixa b) {
        return a.second && b.second && a.first<b.first+b.second && b.first<a.first+a.second;
    };
    protegidas.push_back({reinterpret_cast<uint64_t>(c.frame.controle),sizeof(ControleGPU)});
    protegidas.push_back({c.cadeia_saida,c.cadeia_saida_bytes});
    protegidas.push_back({reinterpret_cast<uint64_t>(s.instantaneo),s.instantaneo_bytes});
    for(size_t i=0;i<escritas.size();++i) {
        for(size_t j=i+1;j<escritas.size();++j) exigir(!sobrepoe(escritas[i],escritas[j]),"Escritas de lote sobrepostas");
        for(const auto& p:protegidas)
            exigir(!sobrepoe(escritas[i],p),"Escrita de lote sobre origem, controle, registros ou instantaneo");
    }
}
/**
 * Corpo comum de mk_replay_enfileirar e mk_replay_enfileirar_entradas.
 *
 * @param s sessão
 * @param graph captura simples com programa estático (mk_captura_cadeia)
 * @param stream stream do lote (o mesmo de mk_lote_iniciar)
 * @param entradas escritas e cópia antes do grafo, ou nulo
 * @return void
 * @throws std::runtime_error fora do lote, lote já fechado (mk_lote_fechar), captura inválida/composta/sem
 *   programa/child ATOM, entradas recusadas (conferir_entradas_lote), instantâneo menor que a captura ou falha de
 *   lançamento (invalida a captura)
 * @llmdoc O grafo zera controle, visitas, bandeiras e registros no próprio prólogo, então lançamentos seguidos da
 *   mesma captura no mesmo stream são independentes e ordenados. Um erro de um lançamento arma o latch (pegajoso) e
 *   os lançamentos seguintes saem pulados (ERRO_LATCH_ANTERIOR) sem publicar nada, também os de PROLOGO-ENXUTO
 *   (memo válido), que conferem o latch em pe_residencia; a conclusão entrega a falha. Antes do
 *   grafo vai no máximo um kernel mk_copias_lancamento: com entradas, ele as grava (os mesmos bytes que as cópias HIP
 *   do chamador gravariam); se a captura já lançou neste lote, ele guarda no instantâneo o controle e os registros do
 *   lançamento anterior dela só se foi esse que armou o latch (LOTE-TF, antes de o prólogo deste zerá-los). Sem
 *   nenhum dos dois, só o grafo. Não há relançamento aqui: quem refaz é o chamador (mk_lote_concluir_recuperavel).
 */
static void enfileirar_lancamento(Sessao& s,void* graph,uint64_t stream,const lote::EntradasLoteGPU* entradas) {
    exigir(s.lote.ativo && s.lote.stream==stream,"Replay enfileirado fora do lote aberto ou em outro stream");
    exigir(!s.lote.fechamento,"Replay enfileirado num lote já fechado (mk_lote_fechar)");
    auto& c=obter_captura(s,graph);
    exigir(!c.invalido,"Grafo invalidado por falha anterior; destrua e recrie");
    exigir(!c.composto && c.cadeia_desc,"Lote admite somente captura simples com programa estatico");
    lote::EntradasLoteGPULegado legado{};
    if(entradas) {
        conferir_entradas_lote(s,c,*entradas);
        if(!s.copias_lancamento_v2) legado=empacotar_entradas_legado(*entradas);
    }
    size_t anterior=s.lote.sequencia.size();
    for(size_t i=0;i<s.lote.sequencia.size();++i) if(s.lote.sequencia[i]==&c) anterior=i;
    lote::GuardaLoteGPU guarda{};
    if(anterior<s.lote.sequencia.size()) {
        exigir(s.instantaneo && s.instantaneo_bytes>=sizeof(lote::CabecalhoInstantaneoLote)+sizeof(ControleGPU)+
               c.cadeia_saida_bytes,"Instantaneo LOTE-TF menor que os registros da captura");
        guarda={reinterpret_cast<uint64_t>(s.latch),reinterpret_cast<uint64_t>(c.frame.controle),c.cadeia_saida,
                c.cadeia_saida_bytes/16,reinterpret_cast<uint64_t>(s.instantaneo),uint32_t(anterior),s.lote.serie};
    }
    if(std::find(s.lote.capturas.begin(),s.lote.capturas.end(),&c)==s.lote.capturas.end())
        s.lote.capturas.push_back(&c);
    try {
        instanciar_standalone(c);
        const auto fila=reinterpret_cast<hipStream_t>(stream);
        if(guarda.controle || entradas) {
            if(s.copias_lancamento_v2)
                lancar_copias_lancamento_v2(s.copias_lancamento_v2,guarda,
                                            entradas ? *entradas : lote::EntradasLoteGPU{},fila);
            else
                lancar_copias_lancamento_legado(s.copias_lancamento,guarda,legado,fila);
        }
        hip(hipGraphLaunch(c.executavel,fila));
    } catch(...) {c.invalido=true;throw;}
    s.lote.sequencia.push_back(&c);
    ++s.lote.lancamentos;
}
/**
 * Enfileira um lançamento do grafo no stream do lote aberto, sem esperar o device.
 *
 * @param ptr sessão
 * @param graph captura simples com programa estático (mk_captura_cadeia)
 * @param stream stream do lote (o mesmo de mk_lote_iniciar)
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc enfileirar_lancamento sem entradas: as escritas do chamador já estão na fila.
 */
extern "C" MK_API int mk_replay_enfileirar(void* ptr,void* graph,uint64_t stream) {
    return chamada(ptr,[&](Sessao& s) { enfileirar_lancamento(s,graph,stream,nullptr); });
}
/**
 * Enfileira as entradas de um lançamento (um kernel) e o grafo no stream do lote aberto, sem esperar o device.
 *
 * @param ptr sessão
 * @param graph captura simples com programa estático (mk_captura_cadeia)
 * @param stream stream do lote (o mesmo de mk_lote_iniciar)
 * @param entradas até duas escritas imediatas (até 8 palavras cada, bytes copiados na chamada) e uma cópia D2D
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc LOTE-PREPARO: um kernel no lugar de até três hipMemcpyAsync por lançamento; os bytes das escritas vão nos
 *   argumentos do kernel, então a memória HOST deles não precisa sobreviver à chamada.
 */
extern "C" MK_API int mk_replay_enfileirar_entradas(void* ptr,void* graph,uint64_t stream,
                                                    const lote::EntradasLoteGPU* entradas) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(entradas!=nullptr,"Entradas de lote nulas");
        enfileirar_lancamento(s,graph,stream,entradas);
    });
}
/**
 * Consulta se a sessão carregou um módulo HSACO com suporte à ABI v2 de entradas do lote (A1.3a).
 *
 * @param ptr sessão
 * @return int 1 se mk_copias_lancamento_v2 está presente; 0 se somente a ABI legada 128 B está disponível; -1 se ptr nulo
 * @throws Não lança.
 * @llmdoc Permite ao HOST ajustar dinamicamente `capacidade_entradas_lote()` para (8,4) ou (2,1).
 */
extern "C" MK_API int mk_sessao_entradas_lote_v2(void* ptr) {
    if(!ptr) return -1;
    const auto* s=static_cast<const Sessao*>(ptr);
    return s->copias_lancamento_v2 ? 1 : 0;
}
/**
 * LOTE-TF: com o lote já cercado, decide se o latch armado é um TIMEOUT de um lançamento identificável e relançável.
 *
 * @param s sessão (lote já fechado no HOST)
 * @param sequencia captura de cada lançamento do lote, na ordem de enfileiramento
 * @param serie série do lote (a que o instantâneo LOTE-TF deste lote traz)
 * @param l latch lido depois da cerca do lote (AUDITORIA-ANTECIPADA: cópia da conclusão, sem releitura)
 * @param out resultado do lote (recebe grid e erro_runtime do lançamento falho)
 * @param falha destino do ordinal quando relançável
 * @return bool true = relançável: latch rearmado, auditoria dos lançamentos concluídos feita e `falha` preenchida;
 *   false = segue a conclusão normal, que entrega a falha como hoje
 * @throws std::runtime_error falha HIP nas leituras, auditoria de um lançamento concluído reprovada ou latch que não
 *   volta limpo
 * @llmdoc O lançamento falho é o que armou o latch. Se ele não é o último da captura no lote, o kernel
 *   mk_copias_lancamento antes do lançamento seguinte dela gravou no instantâneo, com a série deste lote, o ordinal,
 *   o controle e os registros dele (o seguinte só regrava se também terminar com o mesmo erro: pulado traz
 *   ERRO_LATCH_ANTERIOR, também no PROLOGO-ENXUTO, que confere o latch em pe_residencia). Sem
 *   instantâneo desta série, o falho só pode ser o último lançamento da captura apontada pelo latch, lido do frame.
 *   Nos dois casos o controle tem de trazer o erro do latch, e o último lançamento de cada captura depois do falho
 *   tem de ter sido pulado (ERRO_LATCH_ANTERIOR): pulado não executa nem publica nada; um que executou recusa o
 *   relançamento. Um TIMEOUT_RESIDENCIA aceito (PROLOGO-ENXUTO: nenhuma entrada executada) deixa a linha
 *   `RELANCAMENTO-RESIDENCIA` com a contagem de lotes seguidos da sessão (relancamentos_residencia); outro TIMEOUT
 *   aceito zera a contagem. Capturas cujo último lançamento é anterior ao falho passam pela auditoria normal
 *   (controle e visitas). A repetibilidade é a do mk_replay: CTA sem entrada e nenhuma tarefa concluída insegura
 *   (relancamento_seguro), com os registros do instantâneo quando o falho não é o último da captura (as linhas
 *   DIAG-TF só saem com os do frame, pois as bandeiras não entram no instantâneo). Toda recusa depois do TIMEOUT
 *   deixa uma linha `LOTE-TF` (com o estado do lançamento falho quando ele foi identificado), porque a conclusão
 *   estrita seguinte relata o primeiro controle com erro na ordem das capturas, não o do lançamento falho.
 */
static bool recuperar_timeout_lote(Sessao& s,const std::vector<Captura*>& sequencia,uint32_t serie,
                                   const latch::LatchErroGPU& l,ResultadoSessao* out,FalhaLoteTF& falha) {
    if(l.erro!=uint32_t(ErroRuntime::TIMEOUT_FILA) && l.erro!=uint32_t(ErroRuntime::TIMEOUT_RESIDENCIA)) return false;
    const auto ultimo_da_captura=[&](size_t i) {
        for(size_t j=i+1;j<sequencia.size();++j) if(sequencia[j]==sequencia[i]) return false;
        return true;
    };
    const auto do_latch=[&](size_t i) { return reinterpret_cast<uint64_t>(sequencia[i]->frame.controle)==l.controle; };
    /**
     * Registra uma recusa antes de o lançamento falho ser identificado.
     * @param motivo o que impediu a identificação
     * @return bool sempre false
     * @llmdoc Só stderr: a conclusão estrita que segue relata o primeiro controle com erro na ordem das capturas, que
     *   num lote com o falho fora do último lançamento é o de outro lançamento (pulado ou não).
     */
    const auto recusar=[&](const std::string& motivo) {
        std::fprintf(stderr,"LOTE-TF recusado lancamentos=%zu erro=%u(%s) controle_latch=0x%llx %s\n",sequencia.size(),
            l.erro,nome_erro_runtime(l.erro),static_cast<unsigned long long>(l.controle),motivo.c_str());
        std::fflush(stderr);
        return false;
    };
    size_t falho=sequencia.size();
    bool doInstantaneo=false;
    ControleGPU ctrl{};
    if(s.instantaneo) {
        lote::CabecalhoInstantaneoLote cabecalho{};
        hip(hipMemcpy(&cabecalho,s.instantaneo,sizeof(cabecalho),hipMemcpyDeviceToHost));
        if(cabecalho.serie==serie) {
            if(cabecalho.ordinal>=sequencia.size() || ultimo_da_captura(cabecalho.ordinal) || !do_latch(cabecalho.ordinal) ||
               cabecalho.erro!=l.erro)
                return recusar("instantaneo_incoerente ordinal="+std::to_string(cabecalho.ordinal)+" erro="+
                               std::to_string(cabecalho.erro));
            hip(hipMemcpy(&ctrl,static_cast<const char*>(s.instantaneo)+sizeof(cabecalho),sizeof(ctrl),hipMemcpyDeviceToHost));
            falho=cabecalho.ordinal;doInstantaneo=true;
        }
    }
    if(!doInstantaneo) {
        for(size_t i=0;i<sequencia.size();++i) if(do_latch(i) && ultimo_da_captura(i)) falho=i;
        if(falho==sequencia.size()) return recusar("latch_fora_do_lote (sem instantaneo desta serie)");
        hip(hipMemcpy(&ctrl,sequencia[falho]->frame.controle,sizeof(ctrl),hipMemcpyDeviceToHost));
    }
    if(ctrl.erro!=l.erro)
        return recusar("lancamento="+std::to_string(falho)+" registros="+(doInstantaneo ? "instantaneo" : "frame")+
                       " erro_controle="+std::to_string(ctrl.erro));
    auto& c=*sequencia[falho];
    const uint64_t registros=doInstantaneo ?
        reinterpret_cast<uint64_t>(s.instantaneo)+sizeof(lote::CabecalhoInstantaneoLote)+sizeof(ControleGPU) : c.cadeia_saida;
    if(!doInstantaneo) {
        conferir_marcas_espera(c,l.erro,out->tempo_ms);
        if(!c.marcas_CTA) (void)diagnostico_espera_cadeia(c,out->tempo_ms);
    }
    std::string motivo;
    bool seguro=relancamento_seguro(c,registros,motivo);
    // Um lançamento posterior que executou (core anterior à RESIDENCIA-ENXUTA, cujo PROLOGO-ENXUTO não conferia o latch
    // na entrada) já concluiu as próprias tarefas, inseguras incluídas: relançar desde o falho as repetiria.
    for(size_t i=falho+1;i<sequencia.size();++i) if(ultimo_da_captura(i)) {
        ControleGPU pulado{};
        hip(hipMemcpy(&pulado,sequencia[i]->frame.controle,sizeof(pulado),hipMemcpyDeviceToHost));
        if(pulado.erro!=latch::ERRO_LATCH_ANTERIOR) {
            motivo+=" posterior_nao_pulado="+std::to_string(i)+" tarefas="+std::to_string(sequencia[i]->frame.ntarefas)+
                    " erro="+std::to_string(pulado.erro)+" concluidas="+std::to_string(pulado.concluidas);
            seguro=false;
            break;
        }
    }
    std::fprintf(stderr,"LOTE-TF lancamento=%zu/%zu tarefas=%u erro=%u(%s) registros=%s %s %s\n",falho,sequencia.size(),
        c.frame.ntarefas,l.erro,nome_erro_runtime(l.erro),doInstantaneo ? "instantaneo" : "frame",motivo.c_str(),
        seguro ? "relancavel" : "recusado");
    std::fflush(stderr);
    if(!seguro) return false;
    for(size_t i=0;i<falho;++i) if(ultimo_da_captura(i)) {
        auto* concluida=sequencia[i];
        ControleGPU auditado{};hip(hipMemcpy(&auditado,concluida->frame.controle,sizeof(auditado),hipMemcpyDeviceToHost));
        auditar_forward(*concluida,auditado,out);
    }
    rearmar_latch(s.latch);
    exigir_latch_limpo(s);
    if(l.erro==uint32_t(ErroRuntime::TIMEOUT_RESIDENCIA))
        relatar_relancamento_residencia(c,ctrl,falho,++s.relancamentos_residencia);
    else s.relancamentos_residencia=0;
    out->erro_runtime=l.erro;out->grid=c.grid;out->blocos_por_mp=c.operacionais;out->multiprocessadores=s.mps;
    out->registros=c.registros;out->shared_bytes=c.shared;
    falha={1u,uint32_t(falho),l.erro,uint32_t(sequencia.size())};
    return true;
}
/**
 * Corpo comum de mk_lote_concluir e mk_lote_concluir_recuperavel.
 *
 * @param s sessão
 * @param stream stream do lote
 * @param out tempo GPU do lote, grid da última captura, erro_runtime e tarefas concluídas
 * @param falha nulo = conclusão estrita; não nulo = TIMEOUT relançável devolvido em vez de lançado
 * @return void
 * @throws std::runtime_error lote fechado ou de outro stream, cerca, auditoria ou latch armado (não relançável)
 * @llmdoc Sem `falha`, exatamente a conclusão de sempre. A cerca vem antes de qualquer conferência; fora do caso
 *   relançável, qualquer falha invalida todas as capturas do lote e rearma o latch depois de entregar o diagnóstico.
 *   Toda conclusão que não devolve relançamento zera a contagem de relançamentos por residência da sessão.
 *   AUDITORIA-ANTECIPADA: a cerca é o evento das leituras enfileiradas atrás da marca `fim` (latch, controle e
 *   visitas de cada captura, enfileirar_leituras_auditoria); o intervalo GPU devolvido continua comeco..fim, sem as
 *   leituras. A conclusão sem erro registra a chamada (LATCH-CONFERIDO) para o mk_lote_iniciar seguinte.
 *   LOTE-FECHADO: com o lote já fechado por mk_lote_fechar, a marca `fim` e as leituras já estão na fila e a
 *   conclusão só espera o evento e audita as mesmas posições; os bytes conferidos são os mesmos.
 */
static void concluir_lote(Sessao& s,uint64_t stream,ResultadoSessao* out,FalhaLoteTF* falha) {
    exigir(s.lote.ativo && s.lote.stream==stream,"Conclusao sem lote aberto neste stream");
    const auto capturas=s.lote.capturas;
    const auto sequencia=s.lote.sequencia;
    const auto lancamentos=s.lote.lancamentos;
    const auto serie=s.lote.serie;
    const auto fechamento=s.lote.fechamento;
    s.lote=Sessao::LoteReplays{};
    s.latch_limpo_na_chamada=0;
    try {
        const auto fila=reinterpret_cast<hipStream_t>(stream);
        if(capturas.empty()) {
            if(!fechamento) hip(hipEventRecord(s.fim,fila));
            hip(hipEventSynchronize(s.fim));
            exigir(out!=nullptr,"Resultado de lote nulo");
            hip(hipEventElapsedTime(&out->tempo_ms,s.comeco,s.fim));
            exigir(lancamentos==0 && sequencia.empty(),"Lote sem capturas com contagem de lancamentos incoerente");
            s.relancamentos_residencia=0;
            s.latch_limpo_na_chamada=s.chamadas;
            return;
        }
        if(!fechamento) hip(hipEventRecord(s.fim,fila));
        const auto leituras=fechamento ? *fechamento : enfileirar_leituras_auditoria(s,capturas,fila);
        hip(hipEventSynchronize(s.auditoria_evento));
        exigir(out!=nullptr,"Resultado de lote nulo");
        hip(hipEventElapsedTime(&out->tempo_ms,s.comeco,s.fim));
        for(const auto* c:capturas) exigir(!c->invalido,"Lote com captura invalidada no enfileiramento");
        exigir(lancamentos>=capturas.size() && lancamentos==sequencia.size(),"Lote com contagem de lancamentos incoerente");
        const auto* lidas=static_cast<const char*>(s.auditoria_host);
        latch::LatchErroGPU l{};std::memcpy(&l,lidas+leituras.latch,sizeof(l));
        if(falha && recuperar_timeout_lote(s,sequencia,serie,l,out,*falha)) return;
        s.relancamentos_residencia=0;  // RESIDENCIA-ENXUTA: a sequência de relançamentos por residência acabou
        for(size_t i=0;i<capturas.size();++i) {
            auto* c=capturas[i];
            ControleGPU ctrl{};std::memcpy(&ctrl,lidas+leituras.controles[i],sizeof(ctrl));
            conferir_marcas_espera(*c,ctrl.erro,out->tempo_ms);
            auditar_forward(*c,ctrl,out,reinterpret_cast<const uint32_t*>(lidas+leituras.visitas[i]));
            out->grid=c->grid;out->blocos_por_mp=c->operacionais;out->multiprocessadores=s.mps;
            out->registros=c->registros;out->shared_bytes=c->shared;
        }
        exigir(!l.erro,(descrever_latch(l)+" durante lote de replays").c_str());
        s.latch_limpo_na_chamada=s.chamadas;
    } catch(...) {
        for(auto* c:capturas) c->invalido=true;
        rearmar_apos_entrega(s);
        throw;
    }
}
/**
 * LOTE-FECHADO: enfileira a marca `fim` e as leituras da auditoria atrás do último lançamento, sem esperar o device.
 *
 * @param ptr sessão
 * @param stream stream do lote
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc O mesmo enfileiramento que a conclusão faria no começo (hipEventRecord de `fim` e
 *   enfileirar_leituras_auditoria), antecipado para o chamador poder enviar o lote à GPU e seguir no HOST; a conclusão
 *   seguinte só espera o evento da auditoria e confere as mesmas posições. Depois daqui o lote recusa lançamentos.
 *   Falha HIP no meio deixa o lote aberto e não fechado: a conclusão enfileira de novo a marca e as leituras.
 */
extern "C" MK_API int mk_lote_fechar(void* ptr,uint64_t stream) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.lote.ativo && s.lote.stream==stream,"Fechamento sem lote aberto neste stream");
        exigir(!s.lote.fechamento,"Lote já fechado");
        const auto fila=reinterpret_cast<hipStream_t>(stream);
        hip(hipEventRecord(s.fim,fila));
        if(s.lote.capturas.empty()) {
            s.lote.fechamento=std::make_shared<const LeiturasAuditoriaLote>();
        } else {
            s.lote.fechamento=std::make_shared<const LeiturasAuditoriaLote>(enfileirar_leituras_auditoria(s,s.lote.capturas,fila));
        }
    });
}
/**
 * Fecha o lote: uma cerca no stream, auditoria do último lançamento de cada captura usada e conferência do latch.
 *
 * @param ptr sessão
 * @param stream stream do lote
 * @param out tempo GPU do lote (hipEvent comeco..fim), grid da última captura, erro_runtime e tarefas concluídas
 * @return int 0 em sucesso; erro registrado na sessão (mk_erro) caso contrário
 * @llmdoc O lote sempre termina aqui, também em erro: a cerca vem antes de qualquer conferência, para o chamador
 *   poder liberar entradas HOST e resíduos depois do retorno. Lançamentos anteriores ao último de cada captura são
 *   cobertos pelo latch (todo erro de contrato/execução o arma); visitas/concluidas só do último (D-MI350-12:
 *   consistência fora do caminho quente). Qualquer falha invalida todas as capturas do lote e rearma o latch
 *   depois de entregar o diagnóstico.
 */
extern "C" MK_API int mk_lote_concluir(void* ptr,uint64_t stream,ResultadoSessao* out) {
    if(out)*out={};
    return chamada(ptr,[&](Sessao& s) { concluir_lote(s,stream,out,nullptr); });
}
/**
 * Conclusão recuperável do lote: igual a mk_lote_concluir, salvo num TIMEOUT relançável.
 *
 * @param ptr sessão
 * @param stream stream do lote
 * @param out tempo GPU do lote, grid e erro_runtime
 * @param falha recuperavel = 1 e o ordinal do lançamento a refazer quando o lote parou num TIMEOUT relançável
 * @return int 0 em sucesso ou TIMEOUT relançável; erro registrado na sessão (mk_erro) nos demais casos
 * @llmdoc LOTE-TF: a regra é a do mk_replay (relancamento_seguro). Com recuperavel = 1 o latch foi rearmado e as
 *   capturas seguem válidas; os lançamentos anteriores ao ordinal concluíram, ele e os seguintes não publicaram
 *   nada além das tarefas repetíveis do falho, e o chamador refaz a partir dele com as mesmas entradas.
 */
extern "C" MK_API int mk_lote_concluir_recuperavel(void* ptr,uint64_t stream,ResultadoSessao* out,FalhaLoteTF* falha) {
    if(out)*out={};
    if(falha)*falha={};
    return chamada(ptr,[&](Sessao& s) {
        exigir(falha!=nullptr,"Falha de lote nula");
        concluir_lote(s,stream,out,falha);
    });
}
/**
 * Destrói uma captura sem referências pendentes do lote ou de outros recursos da sessão.
 * @param ptr sessão proprietária da captura
 * @param graph identificador da captura a destruir
 * @return int 0 em sucesso; erro registrado na sessão caso contrário
 * @throws Nenhuma; chamada converte as exceções em código de erro e mensagem da sessão.
 * @llmdoc Sob o mutex da sessão, recusa capturas nas listas de capturas ou de lançamentos de um lote não concluído.
 *   A recusa conserva o objeto e as referências; não conclui o lote, não sincroniza a GPU e não cria cerca.
 */
extern "C" MK_API int mk_destruir_graph(void* ptr,void* graph) {
    return chamada(ptr,[&](Sessao& s) {
        auto& c=obter_captura(s,graph);
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        exigir(std::find(s.lote.capturas.begin(),s.lote.capturas.end(),&c)==s.lote.capturas.end() &&
               std::find(s.lote.sequencia.begin(),s.lote.sequencia.end(),&c)==s.lote.sequencia.end(),
               "Captura referenciada por lote não concluído");
        exigir(s.tensores.mapeadas.empty() || !c.invalido,
               "Captura invalida; manter graph e memoria mapeada sem fence comprovado");
        for(const auto& pai:s.capturas) exigir(std::find(pai->filhos.begin(),pai->filhos.end(),graph)==pai->filhos.end(),
            "Destrua o grafo composto antes dos seus filhos");
        auto it=std::find_if(s.capturas.begin(),s.capturas.end(),[&](const auto& c){return c.get()==graph;});
        s.capturas.erase(it);
    });
}
extern "C" MK_API uint64_t mk_controle_graph(void* ptr,void* graph) {
    uint64_t endereco=0;
    if(chamada(ptr,[&](Sessao& s){auto& c=obter_captura(s,graph);exigir(!c.composto,"Grafo composto nao possui controle de forward");endereco=reinterpret_cast<uint64_t>(c.frame.controle);}))return 0;
    return endereco;
}

extern "C" MK_API void* mk_compor_mtp(void* ptr,const PassoGraph* passos,uint32_t quantidade,uint64_t endereco) {
    void* handle=nullptr;
    if(chamada(ptr,[&](Sessao& s) {
        exigir(s.falha_transporte.empty(),s.falha_transporte.c_str());
        using namespace mtp_capturado;
        exigir(passos && quantidade && quantidade<=256 && endereco%8==0 && s.possui(endereco,sizeof(Config)),"Plano MTP invalido");
        Config conf{};hip(hipMemcpy(&conf,reinterpret_cast<void*>(endereco),sizeof(conf),hipMemcpyDeviceToHost));
        exigir(configuracao_valida(conf),"Config MTP invalida");
        auto owned=[&](const void* p,uint64_t bytes,uint32_t alinhamento,bool escrita=true) {
            uint64_t n=reinterpret_cast<uint64_t>(p);
            // Controles internos sao expostos apenas para leitura de erro/visitas.
            // Nenhum campo Req/Faixa mutavel pode usa-los como destino.
            exigir(n%alinhamento==0 && s.possui(n,bytes) && !s.controle_interno(n,bytes),
                "Ponteiro MTP fora da sessao/alinhamento ou controle interno somente leitura");
            if(escrita) {
                exigir(!s.tensores.mapeada_selada(n,bytes),"Destino MTP toca banco mapeado readonly selado");
                for(auto tabela:s.tabelas)exigir(n<=tabela.first ? bytes<=tabela.first-n :
                    tabela.second<=n-tabela.first,"Destino MTP toca tabela de paginas congelada");
            }
        };
        // Metadata externa é lida e clonada; lote/greedy/hidden são fontes do controle.
        owned(conf.requisicoes,uint64_t(conf.max_requisicoes)*sizeof(Requisicao),8,false);
        owned(conf.faixas,uint64_t(conf.nfaixas)*sizeof(FaixaEstado),8,false);
        owned(conf.lote,8,8,false);owned(conf.erro,4,4);
        exigir(conf.nfaixas<=10000,"Quantidade de faixas MTP excessiva");
        std::vector<Requisicao> reqs(conf.max_requisicoes);std::vector<FaixaEstado> faixas(conf.nfaixas);
        hip(hipMemcpy(reqs.data(),conf.requisicoes,reqs.size()*sizeof(Requisicao),hipMemcpyDeviceToHost));
        hip(hipMemcpy(faixas.data(),conf.faixas,faixas.size()*sizeof(FaixaEstado),hipMemcpyDeviceToHost));
        uint64_t h=uint64_t(conf.hidden_elementos)*4;
        for(const auto& r:reqs) {
            exigir(requisicao_valida(r),"Requisicao MTP tem ponteiro nulo");
            for(auto* p:{r.token_alvo,r.token_draft,r.mascara_alvo,r.mascara_draft,
                r.comprimento_alvo,r.comprimento_draft,r.proximo_token,r.token_pre})owned(p,8,8);
            for(auto* p:{r.greedy_alvo,r.greedy_draft})owned(p,8,8,false);
            for(auto* p:{r.entrada_hidden_draft,r.proximo_hidden,r.hidden_pre})owned(p,h,4);
            for(auto* p:{r.hidden_alvo,r.hidden_draft})owned(p,h,4,false);
            owned(r.candidatos,3*8,8);owned(r.verificados,4*8,8);
            owned(r.hidden_candidatos,3*h,4);owned(r.hidden_verificados,4*h,4);owned(r.controle,sizeof(ControleRequisicao),8);
        }
        for(const auto& f:faixas) {
            exigir(f.requisicao<conf.max_requisicoes && f.participante<=3 && f.bytes && f.bytes<=UINT64_MAX/5,"Faixa MTP invalida");
            owned(f.atual,f.bytes,1,f.participante<=1);owned(f.checkpoints,f.bytes*5,1);
            uint64_t atual=reinterpret_cast<uint64_t>(f.atual),backup=reinterpret_cast<uint64_t>(f.checkpoints);
            exigir(atual<=backup ? f.bytes<=backup-atual : f.bytes*5<=atual-backup,"Checkpoint MTP sobrepoe estado");
        }

        std::vector<IntervaloCaptura> protegidos{{endereco,sizeof(Config)},
            {reinterpret_cast<uint64_t>(conf.requisicoes),reqs.size()*sizeof(Requisicao)},
            {reinterpret_cast<uint64_t>(conf.faixas),faixas.size()*sizeof(FaixaEstado)},
            {reinterpret_cast<uint64_t>(conf.lote),8},{reinterpret_cast<uint64_t>(conf.erro),4}};
        for(const auto& r:reqs) {
            for(auto* p:{r.token_alvo,r.token_draft,r.greedy_alvo,r.greedy_draft,r.mascara_alvo,r.mascara_draft,
                r.comprimento_alvo,r.comprimento_draft,r.proximo_token,r.token_pre})protegidos.push_back({reinterpret_cast<uint64_t>(p),8});
            for(auto* p:{r.hidden_alvo,r.hidden_draft,r.entrada_hidden_draft,r.proximo_hidden,r.hidden_pre})protegidos.push_back({reinterpret_cast<uint64_t>(p),h});
            protegidos.push_back({reinterpret_cast<uint64_t>(r.candidatos),24});protegidos.push_back({reinterpret_cast<uint64_t>(r.verificados),32});
            protegidos.push_back({reinterpret_cast<uint64_t>(r.hidden_candidatos),3*h});protegidos.push_back({reinterpret_cast<uint64_t>(r.hidden_verificados),4*h});
            protegidos.push_back({reinterpret_cast<uint64_t>(r.controle),sizeof(ControleRequisicao)});
        }
        for(const auto& f:faixas)protegidos.push_back({reinterpret_cast<uint64_t>(f.atual),f.bytes});
        const char* alias=validar_alias_mtp(faixas.data(),uint32_t(faixas.size()),protegidos.data(),uint32_t(protegidos.size()));
        exigir(alias==nullptr,alias?alias:"Intervalos MTP validos");
        auto capt=std::make_unique<Captura>();capt->composto=true;capt->erro_mtp=conf.erro;
        // Clones internos congelam os ponteiros; controles/dados continuam residentes mutáveis.
        conf.requisicoes=capt->recursos.copiar(reqs);conf.faixas=capt->recursos.copiar(faixas);
        hip(hipStreamCreateWithFlags(&capt->stream,hipStreamNonBlocking));hip(hipGraphCreate(&capt->grafo,0));
        hipGraphNode_t anterior=nullptr;
        bool controla_alvo=false,controla_draft=false;
        const char* nomes[]={nullptr,"mtp_controlar_capturado","mtp_snapshot_capturado","mtp_restaurar_capturado"};
        for(uint32_t i=0;i<quantidade;++i) {
            const auto& p=passos[i];exigir(!p.reservado && p.tipo<=3,"Node MTP invalido");
            hipGraph_t child=nullptr;
            if(!p.tipo) {
                auto& c=obter_captura(s,reinterpret_cast<void*>(p.grafo));
                exigir(!c.composto && !c.invalido && c.cadeia_desc && !p.grid && !p.etapa && !p.indice,
                    "Child forward MTP invalido ou sem programa estatico (mk_captura_cadeia)");
                child=c.grafo;
                if(std::find(capt->filhos.begin(),capt->filhos.end(),&c)==capt->filhos.end())capt->filhos.push_back(&c);
                auto* erro=reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(c.frame.controle)+offsetof(ControleGPU,erro));
                controla_alvo=controla_alvo || conf.erro_alvo==erro;controla_draft=controla_draft || conf.erro_draft==erro;
                capt->grid=std::max(capt->grid,c.grid);capt->operacionais=std::max(capt->operacionais,c.operacionais);
                capt->registros=std::max(capt->registros,c.registros);capt->shared=std::max(capt->shared,c.shared);
            } else {
                exigir(!p.grafo && p.grid && (p.tipo==1 ? p.grid==1 && p.etapa<=12 && p.indice<=3 :
                    p.grid==conf.nfaixas && p.etapa<=(p.tipo==2?3u:1u) && p.indice<=(p.tipo==2?5u:0u)),"Auxiliar MTP invalido");
                hipFunction_t funcao=nullptr;hip(hipModuleGetFunction(&funcao,s.modulo,nomes[p.tipo]));
                bool em_captura=false;
                try {
                    hip(hipStreamBeginCapture(capt->stream,hipStreamCaptureModeThreadLocal));em_captura=true;
                    uint32_t etapa=p.etapa,indice=p.indice;void* args[]={&conf,&etapa,&indice};
                    hip(hipModuleLaunchKernel(funcao,p.grid,1,1,128,1,1,0,capt->stream,args,nullptr));
                    hipError_t fim=hipStreamEndCapture(capt->stream,&child);em_captura=false;hip(fim);
                } catch(...) {
                    if(em_captura) {hipGraph_t parcial=nullptr;hipStreamEndCapture(capt->stream,&parcial);if(parcial)hipGraphDestroy(parcial);}
                    if(child)hipGraphDestroy(child);throw;
                }
            }
            hipGraphNode_t node=nullptr;
            hipError_t adicionado=hipGraphAddChildGraphNode(&node,capt->grafo,anterior?&anterior:nullptr,anterior?1:0,child);
            if(p.tipo && child)hipGraphDestroy(child);hip(adicionado);anterior=node;
        }
        exigir(controla_alvo && controla_draft,"Controles MTP nao correspondem aos childgraphs");
        for(auto* filho:capt->filhos)aposentar_standalone(s,*filho);
        hip(hipGraphInstantiate(&capt->executavel,capt->grafo,nullptr,nullptr,0));
        handle=capt.get();s.capturas.push_back(std::move(capt));
    }))return nullptr;
    return handle;
}
// DEF-A3 (R34): diagnóstico do primeiro erro entre children e rearme.
// Somente depois que o caller concluiu o passo (fora de captura/replay).
extern "C" MK_API int mk_latch_ler(void* ptr,latch::DiagnosticoLatch* out) {
    if(out)*out={};
    return chamada(ptr,[&](Sessao& s) {
        exigir(out && s.latch,"Diagnostico latch nulo ou modulo sem latch");
        const auto l=ler_latch(s.latch);
        out->erro=l.erro;out->tarefa=l.tarefa;out->controle=l.controle;out->tarefas_puladas=l.tarefas_puladas;
        out->children_pulados=l.children_pulados;out->interrompidos=l.interrompidos;
        out->ordinal=latch::SEM_TAREFA;out->opcode=latch::SEM_TAREFA;
        if(!l.erro) return;
        for(uint32_t i=0;i<s.capturas.size();++i) {
            const auto& c=*s.capturas[i];
            if(c.composto || reinterpret_cast<uint64_t>(c.frame.controle)!=l.controle) continue;
            out->grafo=reinterpret_cast<uint64_t>(&c);out->ordinal=i;
            if(l.tarefa<c.origem.ntarefas && c.origem.tarefas) {
                TarefaGPU t{};hip(hipMemcpy(&t,c.origem.tarefas+l.tarefa,sizeof(t),hipMemcpyDeviceToHost));
                out->opcode=t.opcode;
            }
            break;
        }
    });
}
// P3-GAP (opt-in, só HOST): o latch DEF-A3 é lido sem sincronizar o device. `mk_latch_emitir` enfileira, no
// stream do caller e depois do último child do passo, a cópia D2H dos 32 B do latch para memória pinned e
// registra um evento; `mk_latch_coletar` espera esse evento (nunca o device inteiro) e decodifica como
// mk_latch_ler. O caller coleta antes de publicar o que o passo emitido produziu (ATOM: saída diferida).
extern "C" MK_API int mk_latch_emitir(void* ptr,void* stream) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.latch,"Modulo sem latch DEF-A3");
        exigir(!s.latch_emitido,"Latch diferido: emissao anterior nao coletada");
        if(!s.latch_host) {
            void* h=nullptr;hip(hipHostMalloc(&h,sizeof(latch::LatchErroGPU),0));
            s.latch_host=static_cast<latch::LatchErroGPU*>(h);
        }
        if(!s.latch_evento) hip(hipEventCreateWithFlags(&s.latch_evento,hipEventDisableTiming));
        hip(hipMemcpyAsync(s.latch_host,s.latch,sizeof(latch::LatchErroGPU),hipMemcpyDeviceToHost,
                           static_cast<hipStream_t>(stream)));
        hip(hipEventRecord(s.latch_evento,static_cast<hipStream_t>(stream)));
        s.latch_emitido=true;
    });
}
// pendente: 1 se havia emissão (diagnóstico preenchido), 0 se não havia (out zerado, nada esperado).
extern "C" MK_API int mk_latch_coletar(void* ptr,latch::DiagnosticoLatch* out,uint32_t* pendente) {
    if(out)*out={};
    if(pendente)*pendente=0;
    return chamada(ptr,[&](Sessao& s) {
        exigir(out && pendente && s.latch,"Diagnostico latch nulo ou modulo sem latch");
        if(!s.latch_emitido) return;
        hip(hipEventSynchronize(s.latch_evento));
        s.latch_emitido=false;*pendente=1;
        const latch::LatchErroGPU l=*s.latch_host;
        out->erro=l.erro;out->tarefa=l.tarefa;out->controle=l.controle;out->tarefas_puladas=l.tarefas_puladas;
        out->children_pulados=l.children_pulados;out->interrompidos=l.interrompidos;
        out->ordinal=latch::SEM_TAREFA;out->opcode=latch::SEM_TAREFA;
        if(!l.erro) return;
        for(uint32_t i=0;i<s.capturas.size();++i) {
            const auto& c=*s.capturas[i];
            if(c.composto || reinterpret_cast<uint64_t>(c.frame.controle)!=l.controle) continue;
            out->grafo=reinterpret_cast<uint64_t>(&c);out->ordinal=i;
            if(l.tarefa<c.origem.ntarefas && c.origem.tarefas) {
                TarefaGPU t{};hip(hipMemcpy(&t,c.origem.tarefas+l.tarefa,sizeof(t),hipMemcpyDeviceToHost));
                out->opcode=t.opcode;
            }
            break;
        }
    });
}
extern "C" MK_API int mk_latch_rearmar(void* ptr) {
    return chamada(ptr,[&](Sessao& s) {
        exigir(s.latch,"Modulo sem latch DEF-A3");
        rearmar_latch(s.latch);
    });
}
extern "C" MK_API const char* mk_erro(void* ptr) {
    return ptr ? static_cast<Sessao*>(ptr)->erro.c_str() : erro_criacao.c_str();
}

#include "admissao_host.h"

extern "C" MK_API uint32_t mk_limite_tarefas(){return limite_parser();}
// R35 (opt-in): 0 = margem D-022 (sondados/2, padrao); 1 = cheio exclusivo
// (todos os sondados). Somente antes de qualquer sonda/captura/forward ATOM da
// sessao: o pool nao muda no meio de uma sessao. O chamador declara que o child
// e o unico trabalho da GPU no passo (sem streams/processos concorrentes); se
// nao for, a sonda/rendezvous finita falha com TIMEOUT_RESIDENCIA (sem hang).
// B2W2 (opt-in): carrega o módulo alternativo (compilado com --latch-externo) e publica nele o endereço do latch
// DEF-A3 deste módulo base. Não muda capturas existentes; só mk_captura_cadeia_alt o usa. Uma vez por Sessao.
namespace {
int carregar_modulo_alt(void* ptr,const char* caminho,uint32_t blocos_por_mp,uint32_t indice) {
    return chamada(ptr,[&](Sessao& s){
        exigir(caminho && *caminho && blocos_por_mp>=1 && blocos_por_mp<=16,"Modulo alternativo: caminho/blocos invalidos");
        exigir(indice>=1 && indice<=Sessao::ALT_MAXIMO,"Modulo alternativo: indice fora de 1..ALT_MAXIMO");
        auto& a=s.alts[indice-1];
        exigir(!a.modulo && s.latch,"Modulo alternativo ja carregado ou base sem latch");
        auto code=ler(caminho);
        hipModule_t m=nullptr;hip(hipModuleLoadDataEx(&m,code.data(),0,nullptr,nullptr));
        try {
            hipFunction_t f=nullptr;hip(hipModuleGetFunction(&f,m,"persistente"));
            hipDeviceptr_t ext=nullptr;size_t bytes=0;
            const hipError_t r=hipModuleGetGlobal(&ext,&bytes,m,"mk_latch_externo_global");
            exigir(r==hipSuccess && ext && bytes==sizeof(void*),"Modulo alternativo sem MK_LATCH_EXTERNO (latch compartilhado)");
            latch::LatchErroGPU* alvo=s.latch;
            hip(hipMemcpy(ext,&alvo,sizeof(alvo),hipMemcpyHostToDevice));
            hipDeviceptr_t global=nullptr;bytes=0;
            const hipError_t q=hipModuleGetGlobal(&global,&bytes,m,qsa_parciais::SIMBOLO);
            if(q==hipSuccess) {
                exigir(global && bytes==sizeof(qsa_parciais::WorkspaceGPU),"Modulo alternativo sem workspace QSA R39 compativel");
                a.qsa_parciais=static_cast<qsa_parciais::WorkspaceGPU*>(global);
            } else {
                exigir(q==hipErrorNotFound,hipGetErrorString(q));(void)hipGetLastError();
                exigir(!s.qsa_parciais_global,"Modulo alternativo sem workspace QSA e base com");
            }
            hip(hipDeviceSynchronize());
            a.modulo=m;a.funcao=f;a.blocos=blocos_por_mp;
        } catch(...) { hipModuleUnload(m); throw; }
    });
}
} // namespace
extern "C" MK_API int mk_modulo_alt_carregar(void* ptr,const char* caminho,uint32_t blocos_por_mp) {
    return carregar_modulo_alt(ptr,caminho,blocos_por_mp,1);
}
// SERVING-AVULSOS2: o mesmo para o módulo alternativo `indice` (1..ALT_MAXIMO; um por classe de forma), uma vez cada.
extern "C" MK_API int mk_modulo_alt_carregar_n(void* ptr,const char* caminho,uint32_t blocos_por_mp,uint32_t indice) {
    return carregar_modulo_alt(ptr,caminho,blocos_por_mp,indice);
}
extern "C" MK_API int mk_configurar_grid_operacional(void* ptr,uint32_t politica) {
    return chamada(ptr,[&](Sessao& s){exigir(politica<=3,"Politica de grid operacional desconhecida");
        exigir(!s.operacionais && s.capturas.empty(),
            "Configurar grid operacional somente antes de sondar/capturar");
        s.divisor_operacional=politica==1 ? 1u:2u;
        s.blocos_fixos=politica==2 ? 1u:politica==3 ? 2u:0u;
    });
}
// B-EXP (docs/entregas/B-EXP-2026-10-11.md): programa estático de produção (modo CADEIA) para o PRÓXIMO mk_executar.
// O HOST (programa_estatico_host.h, montar_descritor) monta o descritor inteiro (programa por CTA, pais, bandeiras
// zeradas, memo); aqui só os limites que não dependem do conteúdo. O device recusa (DESCRITOR_INVALIDO) grid diferente,
// entrada fora da lista e pais demais.
extern "C" MK_API int mk_calibracao_cadeia(void* ptr,const void* descritor,uint64_t bytes_descritor) {
    return chamada(ptr,[&](Sessao& s){
        exigir(descritor && bytes_descritor==sizeof(calibracao::DestinoCalib),"Descritor de cadeia de tamanho invalido");
        calibracao::DestinoCalib d{};std::memcpy(&d,descritor,sizeof(d));
        exigir((d.modo&calibracao::MODO_CADEIA) && calibracao::pedido_valido(d.n,d.reps,d.modo) && d.n,"Pedido de cadeia fora do limite");
        // Programa estático de produção: uma repetição, sem segmentos (o único executor de tarefas).
        exigir((d.modo&calibracao::MODO_CADEIA_PRODUCAO) && d.reps==1 && !d.nsegmentos,
            "Cadeia exige o modo de producao (bit 8192), uma repeticao e nenhum segmento");
        exigir(d.saida && d.saida%16==0 && d.programa && d.programa%16==0 && d.prog_off && d.prog_off%4==0 && d.pais%4==0
            && d.bandeiras && d.bandeiras%128==0 && d.grid_programa && d.ctas_cadeia<=d.grid_programa,
            "Descritor de cadeia nulo ou desalinhado");
        exigir(!(d.modo&calibracao::MODO_CADEIA_CARGA) || (d.carga && d.carga%16==0 && d.carga_bytes>=16384),"Carga da cadeia invalida");
        // VALIDA-LOTE: memo uint32_t[1+n] do HOST (carga) e época != 0 (carga_bytes) com o bit 16384.
        exigir(!(d.modo&calibracao::MODO_VALIDA_MEMO) || (d.carga && d.carga%4==0 && d.carga_bytes && d.carga_bytes<=0xffffffffull),
            "Memo de validacao da cadeia invalido");
        // LEQUE-LARGO: as linhas dos contadores (n..n+contadores-1) vêm logo depois das bandeiras, zeradas pelo HOST.
        exigir((d.modo&calibracao::MODO_CADEIA_GRUPO) ? (d.contadores && d.contadores<=calibracao::CONTADORES_MAXIMOS)
               : !d.contadores,"Contadores de grupo da cadeia invalidos");
        d.ativo=1;d.barreira=0;
        hipDeviceptr_t global=nullptr;size_t bytes=0;
        hip(hipModuleGetGlobal(&global,&bytes,s.modulo,calibracao::SIMBOLO));
        exigir(global && bytes==sizeof(calibracao::DestinoCalib),"Modulo sem programa estatico compativel");
        hip(hipDeviceSynchronize());
        hip(hipMemcpy(global,&d,sizeof(d),hipMemcpyHostToDevice));
        hip(hipDeviceSynchronize());
        s.cadeia_armada=true;
    });
}
// E-SERVING: anexa o programa estático de produção a uma captura já criada por mk_capturar, ANTES de
// qualquer wrapper/composto clonar o grafo (o executável ainda não existe). O grafo da captura é montado aqui:
// prólogo (memset das visitas, cópia do controle da origem, memset das bandeiras/contadores e dos registros, cópia do
// descritor desta captura para mk_calibracao_global) + lançamento + cópia do descritor inativo (ativo=0). Cada replay
// ativa só o próprio descritor. Replays de capturas diferentes são serializados no
// stream do chamador (o mesmo contrato do latch DEF-A3, que também é global do módulo). Mesmas guardas do
// mk_calibracao_cadeia; o grid do programa tem de ser o grid operacional da captura.
namespace {
// B2W2: troca a captura estática para o módulo alternativo (função `persistente` do alt, sonda própria, grid =
// blocos_alt × MPs, que a sonda tem de admitir inteira) antes de anexar o programa estático. Só via
// mk_captura_cadeia_alt: a captura alt nunca fica sem o programa.
void trocar_para_alt(Sessao& s,Captura* capt,uint32_t alt) {
    exigir(alt>=1 && alt<=Sessao::ALT_MAXIMO,"Modulo alternativo: indice fora de 1..ALT_MAXIMO");
    const auto& a=s.alts[alt-1];
    exigir(a.modulo && a.funcao && a.blocos,"Modulo alternativo nao carregado (mk_modulo_alt_carregar)");
    exigir(!capt->alt,"Captura ja usa o modulo alternativo");
    const auto chave=consultar_recursos_residencia(s,a.funcao,capt->frame,alt);
    const uint32_t sondados=sondar_captura(s,chave,capt->frame,static_cast<void*>(&capt->frame),alt);
    std::printf("Captura alt %u recursos: registros=%u shared=%u ocupacao=%u/MP sondados=%u pedidos=%u\n",
        alt,chave.registros,chave.shared,chave.informados,sondados,a.blocos);std::fflush(stdout);
    exigir(sondados>=a.blocos,"Modulo alternativo sem residencia comprovada para os blocos/MP pedidos");
    const uint32_t grid=a.blocos*s.mps;
    validar_grid(grid,sondados*s.mps);
    garantir_parciais_qsa(s,grid,alt);
    capt->funcao=a.funcao;capt->informados=chave.informados;capt->registros=chave.registros;capt->shared=chave.shared;
    capt->sondados=sondados;capt->operacionais=a.blocos;capt->grid=grid;capt->alt=alt;
}
int anexar_cadeia(void* ptr,void* handle,const void* descritor,uint64_t bytes_descritor,uint32_t alt) {
    return chamada(ptr,[&](Sessao& s){
        exigir(handle && descritor && bytes_descritor==sizeof(calibracao::DestinoCalib),"Captura/descritor de cadeia invalidos");
        Captura* capt=nullptr;
        for(auto& c:s.capturas) if(c.get()==handle) capt=c.get();
        exigir(capt,"Captura desconhecida");
        exigir(!capt->composto && !capt->executavel && capt->filhos.empty() && !capt->cadeia_desc,
            "Programa estatico so em captura simples, antes de wrapper/composto, uma vez");
        if(alt) {
            // falha depois da troca deixa a captura inutilizável (sonda e grid já são os do módulo alternativo)
            trocar_para_alt(s,capt,alt);capt->invalido=true;
        }
        calibracao::DestinoCalib d{};std::memcpy(&d,descritor,sizeof(d));
        exigir((d.modo&calibracao::MODO_CADEIA) && (d.modo&calibracao::MODO_CADEIA_PRODUCAO)
            && calibracao::pedido_valido(d.n,d.reps,d.modo) && d.n && d.reps==1 && !d.nsegmentos,"Pedido de cadeia de producao fora do limite");
        exigir(d.saida && d.saida%16==0 && d.programa && d.programa%16==0 && d.prog_off && d.prog_off%4==0 && d.pais%4==0
            && d.bandeiras && d.bandeiras%128==0 && d.grid_programa==capt->grid && d.ctas_cadeia<=d.grid_programa
            && !(d.modo&calibracao::MODO_CADEIA_CARGA),"Descritor de cadeia nulo, desalinhado ou de outro grid");
        exigir(!(d.modo&calibracao::MODO_VALIDA_MEMO) || (d.carga && d.carga%4==0 && d.carga_bytes && d.carga_bytes<=0xffffffffull),
            "Memo de validacao da cadeia invalido");
        uint32_t contadores=0;
        exigir((d.modo&calibracao::MODO_CADEIA_GRUPO) ? (d.contadores && d.contadores<=calibracao::CONTADORES_MAXIMOS)
               : !d.contadores,"Contadores de grupo da cadeia invalidos");
        contadores=d.contadores;
        d.ativo=1;d.barreira=0;
        calibracao::DestinoCalib inativo{};
        hipDeviceptr_t global=nullptr;size_t bytes=0;
        hip(hipModuleGetGlobal(&global,&bytes,capt->alt?s.alts[capt->alt-1].modulo:s.modulo,calibracao::SIMBOLO));
        exigir(global && bytes==sizeof(calibracao::DestinoCalib),"Modulo sem programa estatico compativel");
        {   // PROLOGO-ENXUTO: símbolo de marca do módulo (ausente nos cores de antes) e, uma vez aqui, a lista de cada CTA
            // (prog_off monotônico e <= n), que o persistente enxuto não confere por lançamento além do mínimo.
            hipDeviceptr_t pe=nullptr;size_t pe_b=0;
            capt->enxuto=hipModuleGetGlobal(&pe,&pe_b,capt->alt?s.alts[capt->alt-1].modulo:s.modulo,"mk_prologo_enxuto")==hipSuccess
                         && pe && pe_b==4;
            (void)hipGetLastError();
            if(capt->enxuto) {
                std::vector<uint32_t> off(size_t(d.grid_programa)+1);
                hip(hipMemcpy(off.data(),reinterpret_cast<const void*>(d.prog_off),off.size()*4,hipMemcpyDeviceToHost));
                bool ok=off[0]==0;
                for(size_t i=1;i<off.size();++i) ok=ok && off[i]>=off[i-1] && off[i]<=d.n;
                exigir(ok,"PROLOGO-ENXUTO: listas do programa (prog_off) fora de ordem ou fora de n");
            }
        }
        {   // LOTE-TF: o instantâneo da sessão cobre o controle e os registros da maior captura com programa estático
            const uint64_t necessarios=sizeof(lote::CabecalhoInstantaneoLote)+sizeof(ControleGPU)+
                                       uint64_t(d.n)*sizeof(calibracao::RegistroCalib);
            if(necessarios>s.instantaneo_bytes) {
                exigir_sem_lote(s);
                void* novo=nullptr;
                hip(hipMalloc(&novo,size_t(necessarios)));
                const hipError_t zerado=hipMemset(novo,0,size_t(necessarios));
                if(zerado!=hipSuccess) { (void)hipFree(novo);hip(zerado); }
                void* antigo=s.instantaneo;
                s.instantaneo=novo;s.instantaneo_bytes=necessarios;
                if(antigo) hip(hipFree(antigo));
            }
        }
        hip(hipMalloc(&capt->cadeia_desc,2*sizeof(calibracao::DestinoCalib)));
        auto* desc=static_cast<char*>(capt->cadeia_desc);
        hip(hipMemcpy(desc,&d,sizeof(d),hipMemcpyHostToDevice));
        hip(hipMemcpy(desc+sizeof(d),&inativo,sizeof(inativo),hipMemcpyHostToDevice));
        capt->cadeia_band=d.bandeiras;capt->cadeia_band_bytes=(uint64_t(d.n)+contadores)*128;
        capt->cadeia_saida=d.saida;capt->cadeia_saida_bytes=uint64_t(d.n)*sizeof(calibracao::RegistroCalib);
        capt->cadeia_d=d;
        {
            // Descoberta por símbolo permite usar o mesmo HOST com core de produção ou de diagnóstico.
            // O core opt-in zera estes símbolos no próprio prólogo; o HOST nunca faz memset concorrente.
            hipDeviceptr_t marcas=nullptr;size_t tamanho=0;
            const auto modulo=capt->alt?s.alts[capt->alt-1].modulo:s.modulo;
            const auto resultado=hipModuleGetGlobal(&marcas,&tamanho,modulo,diagnostico_espera::SIMBOLO_CTAS);
            if(resultado==hipSuccess) {
                exigir(marcas && tamanho==sizeof(diagnostico_espera::MarcaCTA)*diagnostico_espera::CTAS_MAXIMAS &&
                    capt->grid<=diagnostico_espera::CTAS_MAXIMAS,"Marcas CTA incompativeis com a captura");
                capt->marcas_CTA=marcas;
                hip(hipModuleGetGlobal(&marcas,&tamanho,modulo,diagnostico_espera::SIMBOLO_POLL));
                exigir(marcas && tamanho==sizeof(diagnostico_espera::MarcaPoll)*diagnostico_espera::CTAS_MAXIMAS*
                    diagnostico_espera::LANES_POLL,"Marcas do poll incompativeis com a captura");
                capt->marcas_poll=marcas;
            } else {
                exigir(resultado==hipErrorNotFound,"Consulta dos simbolos de diagnostico falhou");
                (void)hipGetLastError();
#if MK_DIAGNOSTICO_ESPERA
                throw std::runtime_error("HOST diagnostico exige core com MK_DIAGNOSTICO_ESPERA=1");
#endif
            }
        }
        // monta o grafo da captura (prólogo + programa estático) num stream próprio
        auto& o=capt->origem;auto& f=capt->frame;const uint32_t nt=f.ntarefas,nb=f.nbuffers;
        // FORA-2 (docs/P2-CANDIDATOS.md, seção FORA-2): reset do frame só do que o programa estático toca. Auditoria
        // (native/despacho_r57.h; este grafo sempre ativa o descritor de produção):
        //  - bit 2: tarefas/acessos/parametros/vinculos do frame nascem iguais à origem (mesmo a.copiar em
        //    mk_capturar); ConfigRuntime os declara const e nenhum mk_* os altera depois da captura. Contrato do memo
        //    da VALIDA-LOTE: o conteúdo continua fixo por memo (nunca escrito).
        //  - continuam no grafo: visitas (= 2 por tarefa, marcas da prevalidação, conferidas pelo HOST), controle
        //    (erro/latch, residentes, concluidas, cabeca/cauda/publicadas), bandeiras, registros.
        constexpr uint32_t reset_estatico=uint32_t(MK_RESET_ESTATICO);
        static_assert((reset_estatico&~2u)==0,"MK_RESET_ESTATICO: bit 2");
        hipFunction_t prologo=nullptr,copias_fim=nullptr;
        hip(hipModuleGetFunction(&prologo,capt->alt?s.alts[capt->alt-1].modulo:s.modulo,"mk_prologo_cadeia"));
        hip(hipModuleGetFunction(&copias_fim,capt->alt?s.alts[capt->alt-1].modulo:s.modulo,lote::SIMBOLO_KERNEL));
        {   // AVULSOS-ITEM2: alinhamentos e regiões disjuntas do prólogo (visitas, controle, bandeiras, registros, global)
            auto u=[](const void* p){return uint64_t(reinterpret_cast<uintptr_t>(p));};
            const uint64_t r[5][2]={{u(f.visitas),uint64_t(nt)*4},{u(f.controle),sizeof(ControleGPU)},
                {capt->cadeia_band,capt->cadeia_band_bytes},{capt->cadeia_saida,capt->cadeia_saida_bytes},{u(global),sizeof(d)}};
            bool ok=prologo && u(f.visitas)%4==0 && u(f.controle)%4==0 && u(o.controle)%4==0 && sizeof(ControleGPU)%4==0
                && capt->cadeia_band%16==0 && capt->cadeia_band_bytes%16==0 && capt->cadeia_saida%16==0
                && capt->cadeia_saida_bytes%16==0 && u(global)%4==0 && sizeof(d)%4==0 && u(desc)%4==0;
            for(int i=0;i<5;++i) for(int j=i+1;j<5;++j) ok=ok && (r[i][0]+r[i][1]<=r[j][0] || r[j][0]+r[j][1]<=r[i][0]);
            exigir(ok,"Prologo da cadeia desalinhado, sobreposto ou ausente");
        }
        hipGraph_t novo=nullptr;bool em_captura=false;hipStream_t st=nullptr;
        hip(hipStreamCreateWithFlags(&st,hipStreamNonBlocking));
        try {
            hip(hipStreamBeginCapture(st,hipStreamCaptureModeThreadLocal));em_captura=true;
            if(!(reset_estatico&2u)) {
                hip(hipMemcpyAsync(const_cast<TarefaGPU*>(f.tarefas),o.tarefas,nt*sizeof(TarefaGPU),hipMemcpyDeviceToDevice,st));
                if(capt->cadeia_nacessos) hip(hipMemcpyAsync(const_cast<AcessoGPU*>(f.acessos),o.acessos,capt->cadeia_nacessos*sizeof(AcessoGPU),hipMemcpyDeviceToDevice,st));
                if(capt->cadeia_nparametros) hip(hipMemcpyAsync(const_cast<ParametroGPU*>(f.parametros),o.parametros,capt->cadeia_nparametros*sizeof(ParametroGPU),hipMemcpyDeviceToDevice,st));
                hip(hipMemcpyAsync(const_cast<VinculoGPU*>(f.vinculos),o.vinculos,nb*sizeof(VinculoGPU),hipMemcpyDeviceToDevice,st));
            }
            {
                // AVULSOS-ITEM2: um nó (mk_prologo_cadeia, persistente.hip) no lugar dos nós de antes: memset das
                // visitas, cópia do controle da origem, memset das bandeiras e dos registros, descritor ativo no global.
                // Mesmas escritas e valores; regiões disjuntas (a ordem entre elas não é observável pelo child).
                void* pv=f.visitas;void* pc=f.controle;const void* po=o.controle;
                void* pb=reinterpret_cast<void*>(capt->cadeia_band);void* ps=reinterpret_cast<void*>(capt->cadeia_saida);
                void* pg=global;const void* pd=desc;
                uint64_t nv=uint64_t(nt),nb4=capt->cadeia_band_bytes/16,ns4=capt->cadeia_saida_bytes/16;
                uint32_t nc=uint32_t(sizeof(ControleGPU)/4),nd=uint32_t(sizeof(d)/4);
                void* args_pro[]={&pv,&nv,&pc,&po,&nc,&pb,&nb4,&ps,&ns4,&pg,&pd,&nd};
                const uint64_t maior=std::max<uint64_t>({nv,nb4,ns4,nc,nd});
                const uint32_t blocos=uint32_t(std::min<uint64_t>(std::max<uint64_t>((maior+255)/256,1),1024));
                hip(hipModuleLaunchKernel(prologo,blocos,1,1,256,1,1,0,st,args_pro,nullptr));
            }
            void* argumento=static_cast<void*>(&capt->frame);void* args[]={argumento};
            hip(hipModuleLaunchKernel(capt->funcao,capt->grid,1,1,128,1,1,0,st,args,nullptr));
            {
                // LOTE-PREPARO: descritor inativo de volta em mk_calibracao_global por um nó de kernel
                // (mk_copias_lancamento legado 128 B só com a cópia) no lugar do nó de cópia D2D: os mesmos sizeof(d)
                // bytes, no mesmo ponto do grafo (depois do persistente), compatível com qualquer módulo HSACO.
                lote::EntradasLoteGPULegado fim{};
                const uint64_t origem=reinterpret_cast<uint64_t>(desc+sizeof(d)),destino=reinterpret_cast<uint64_t>(global);
                fim.copia={destino,origem,sizeof(d)/4,uint32_t(destino%16==0 && origem%16==0 && sizeof(d)%16==0),0u};
                lancar_copias_lancamento_legado(copias_fim,lote::GuardaLoteGPU{},fim,st);
            }
            hipError_t fim=hipStreamEndCapture(st,&novo);em_captura=false;hip(fim);
            exigir(novo!=nullptr,"Recaptura retornou grafo nulo");
        } catch(...) {
            if(em_captura){hipGraph_t inc=nullptr;hipStreamEndCapture(st,&inc);if(inc)hipGraphDestroy(inc);}
            hipFree(capt->cadeia_desc);capt->cadeia_desc=nullptr;hipStreamDestroy(st);
            throw;
        }
        hip(hipStreamDestroy(st));
        capt->grafo=novo;
        capt->invalido=false;
    });
}
} // namespace
extern "C" MK_API int mk_captura_cadeia(void* ptr,void* handle,const void* descritor,uint64_t bytes_descritor) {
    return anexar_cadeia(ptr,handle,descritor,bytes_descritor,0);
}
// B2W2: igual a mk_captura_cadeia, mas a captura passa a lançar o módulo alternativo (grid blocos_alt × MPs).
extern "C" MK_API int mk_captura_cadeia_alt(void* ptr,void* handle,const void* descritor,uint64_t bytes_descritor) {
    return anexar_cadeia(ptr,handle,descritor,bytes_descritor,1);
}
// SERVING-AVULSOS2: igual, no módulo alternativo `indice` (1..ALT_MAXIMO).
extern "C" MK_API int mk_captura_cadeia_alt_n(void* ptr,void* handle,const void* descritor,uint64_t bytes_descritor,uint32_t indice) {
    if(indice<1 || indice>Sessao::ALT_MAXIMO) return chamada(ptr,[&](Sessao&){exigir(false,"Modulo alternativo: indice fora de 1..ALT_MAXIMO");});
    return anexar_cadeia(ptr,handle,descritor,bytes_descritor,indice);
}
extern "C" MK_API int mk_configurar_limite_tarefas(void* ptr,uint32_t limite) {
    return chamada(ptr,[&](Sessao& s){exigir(limite>=100000 && limite<=limite_parser(),"Limite de tarefas nao admitido pelo parser");
        exigir(s.capturas.empty(),"Configurar limite somente antes de capturar");s.limite_tarefas=limite;
    });
}
