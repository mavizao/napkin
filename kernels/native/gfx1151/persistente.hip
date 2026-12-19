// Kernel persistente do gfx1151 (PORTE-395): entry persistente, prólogo da cadeia e o laço do programa estático de
// produção (despacho_r57.h, incluído no fim).
// Responsabilidades: residência, lista de cada CTA do programa estático, handoff entre CTAs por bandeiras em memória
// global e os corpos por opcode. No gfx1151 os sítios de hardware do CDNA usam coerencia_rdna.h e os corpos de conta
// ainda não portados usam os stubs de stubs_f3.h (docs/PORTE-GFX1151-STUBS.md).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395 F4: só os sítios de hardware (XCC/HW_ID, esperas, cercas) foram traduzidos para o RDNA; a ordem
//   do protocolo e dos corpos é a do gfx942. dimensoes_modelo.h entra primeiro, no escopo global, para que nenhum
//   cabeçalho incluído depois dentro de um namespace declare outra cópia dele. A projeção QSA rastreada (qsa_r82_*)
//   continua com as formas literais (13312, 640 e 2560 por 6144, GSU2 de 1280 e GSU3 de 2048): é corpo de forma fixa.
// Frente 7 (Trilha B — Lote Real de Pesos Compartilhados B2/B4): o lote real do MoE, do lm_head e da cabeça podada do
// draft é propriedade do modelo (modelos/propriedades_modelo.h): ligado no Qwen3.8-Flash-Next e desligado no
// Qwen4-35B-A3B, testado por `if constexpr` nos pontos de chamada.
#include "dimensoes_modelo.h"  // dimensões do modelo servido (antes de qualquer cabeçalho incluído em namespace)
#include "modelos/propriedades_modelo.h"  // caminhos por modelo (idem: no escopo global, antes dos cabeçalhos em namespace)
#include "stubs_f3.h"  // PORTE-395 F4: stubs de conta da F3 (antes de qualquer corpo)
#include "coerencia_rdna.h"  // PORTE-395 F4: HW_ID1, esperas e cercas do gfx11
#include "f3_saida/w8a16_device.h"  // PORTE-395 INTEG: primitivas W8A16 da F3-saída (::f3s), fora de namespace
#include "f3_gdn/gdn_w8a16.h"  // PORTE-395 INTEG: primitivas W8A16 da F3-GDN (::f3_gdn), fora de namespace
#include "f3_moe/moe_w4a16_device.h"  // PORTE-395 INTEG: primitivas MoE W4A16 da F3-MoE (::f3moe), fora de namespace
#include "f3_moe/moe_w8a16_device.h"  // PORTE-395 MOE-W8: primitivas MoE W8A16 INT8 por canal (::f3moe), fora de namespace
#include "draft_mtp/draft_a16_device.h"  // PORTE-395 DRAFT-MTP: norma e soma do prólogo do draft a16 (::draft_a16)
// PORTE-395 INTEG: corpo do roteador da tarefa ROTEADOR (moe_w4a16.h) atrás da interface congelada da bancada
// (f3_moe/interface_roteador.h, namespace candidato); o vencedor da bancada entra trocando o arquivo por esta macro.
#ifndef MK_ROTEADOR_ARQUIVO
#define MK_ROTEADOR_ARQUIVO "f3_moe/roteador_f3.h"
#endif
#include MK_ROTEADOR_ARQUIVO
#include "f3_qsahc/qsahc_device.h"  // PORTE-395 INTEG: primitivas QSA/HC da F3 (::megakernel::f3_qsahc)
#include "constantes_producao.h"  // valores de produção do alvo (D-MI300-29)
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
// Kernel persistente do programa estático: cada tarefa executa uma vez, depois das bandeiras dos pais.
#include <hip/hip_runtime.h>
#include <cmath>
#include "ocup_tid.h"  // OCUPACAO: threadIdx opaco ao laço persistente (antes de todos os corpos)
#include "flat_global.h"  // FLAT-GLOBAL: inteiro -> ponteiro global (antes de todos os corpos)
#include "runtime_hip.h"
#include "b_l1.h"  // B-L1: b_l1_local e acessores (antes dos corpos e do despacho)
#include "lds_compartilhada.h"  // LDS-UNICA: arena comum cabeça layout + B-ATIV (antes de operacoes.h)
#include "diagnostico_espera.h"
#include "operacoes.h"
#include "mtp_capturado.h"
#include "atom_bridge.h"
#if MK_DIAGNOSTICO_ESPERA
extern "C" {
__device__ volatile megakernel::diagnostico_espera::MarcaCTA mk_marcas_CTA[megakernel::diagnostico_espera::CTAS_MAXIMAS];
__device__ volatile megakernel::diagnostico_espera::MarcaPoll mk_marcas_poll[
    megakernel::diagnostico_espera::CTAS_MAXIMAS*megakernel::diagnostico_espera::LANES_POLL];
}
#if MK_DIAGNOSTICO_MOE
/**
 * Grava a fronteira REALTIME da própria wave no diagnóstico estreito do gate+up.
 * @param etapa índice da fronteira, de zero a ETAPAS_MOE menos um
 * @param tarefa identificador da tarefa gate+up M1/L25
 * @param item item slot/ladrilho da tarefa
 * @return void
 * @llmdoc Não insere espera, fence ou barreira; metadados têm um único escritor por wave e são lidos após replay.
 */
__device__ __noinline__ void megakernel::diagnostico_espera::registrar_etapa_MOE(
        uint32_t etapa,uint32_t tarefa,uint32_t item) {
    const uint32_t lane=__builtin_amdgcn_workitem_id_x(),onda=lane/32;
    if(lane%32 || onda>=ONDAS_MOE || blockIdx.x>=CTAS_MAXIMAS || etapa>=ETAPAS_MOE) return;
    auto& marca=mk_marcas_CTA[blockIdx.x].corpos_MOE[onda];
    if(!etapa) {
        for(uint32_t i=0;i<ETAPAS_MOE;++i) marca.etapas[i]=0;
        marca.tarefa=tarefa;marca.item=item;marca.identidade=megakernel::rdna::hw_id1();marca.reservado=0;
    }
    marca.etapas[etapa]=uint64_t(wall_clock64());
}
#endif
/**
 * Registra a lane que abandona uma espera, sem alterar a decisão de timeout.
 * @param inicio instante inicial da espera, no REALTIME da GPU
 * @param tarefa identificador da tarefa consumidora
 * @param pai identificador codificado do pai
 * @param valor valor da bandeira observado antes de abandonar
 * @param erro_observado controle observado depois da decisão; não identifica sozinho o primeiro erro
 * @return void
 * @llmdoc Cada lane do poll tem registro exclusivo; nenhuma LDS, atômico ou espera adicional.
 */
__device__ __noinline__ void registrar_abandono_espera(uint64_t inicio,uint32_t tarefa,uint32_t pai,
        uint32_t valor,uint32_t erro_observado) {
    const uint32_t lane=__builtin_amdgcn_workitem_id_x();
    if(blockIdx.x>=megakernel::diagnostico_espera::CTAS_MAXIMAS || lane>=megakernel::diagnostico_espera::LANES_POLL) return;
    auto& marca=mk_marcas_poll[blockIdx.x*megakernel::diagnostico_espera::LANES_POLL+lane];
    marca.inicio=inicio;marca.abandono=uint64_t(wall_clock64());
    marca.tarefa=tarefa;marca.pai=pai;marca.valor=valor;marca.erro_observado=erro_observado;
}
#endif

// DEF-A3 (R34): latch de erro da Sessao (uma instância por módulo carregado).
// O host o localiza por hipModuleGetGlobal(SIMBOLO); contrato em runtime_hip.h.
__device__ megakernel::latch::LatchErroGPU mk_latch_erro_global;
#define MK_LATCH_GPU mk_latch_erro_global
// PROLOGO-ENXUTO (D-MI350-12; despacho_r57.h, pe_iniciar): marca do módulo para o HOST (anexar_cadeia/auditar_forward).
__device__ uint32_t mk_prologo_enxuto;

using namespace megakernel;
using namespace megakernel::operadores;
// Programa estático (calibracao.h): descritor ativo copiado pelo grafo antes de cada lançamento.
#include "calibracao.h"
__device__ megakernel::calibracao::DestinoCalib mk_calibracao_global;
/**
 * XCC do CTA no registro de calibração.
 *
 * @return uint32_t sempre 0 no gfx1151
 * @llmdoc PORTE-395 F4: o gfx1151 não tem XCD nem HW_REG_XCC_ID (um L2 só); o campo do registro fica 0 e a
 *   conferência "pai intra no mesmo XCC" do B-L1 passa sempre (o B-L1 está desligado neste alvo).
 */
__device__ inline uint32_t xcc_calib() { return megakernel::rdna::XCC_UNICO; }
/**
 * Identidade física do CTA no registro de calibração (dois CTAs no mesmo WGP disputam SIMD/L0).
 *
 * @return uint64_t HW_REG_HW_ID1 do gfx11 (WAVE, SIMD, WGP, SA, SE), não o HW_ID do gfx9
 * @llmdoc PORTE-395 F4: o gfx11 não tem HW_REG_HW_ID; quem decodifica o registro usa os campos do HW_ID1
 *   (coerencia_rdna.h).
 */
__device__ inline uint64_t hwid_calib() { return megakernel::rdna::hw_id1(); }
namespace {
__device__ uint32_t adquirir(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ void publicar(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ uint32_t adicionar(uint32_t* p, uint32_t v) {
    return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ bool trocar(uint32_t* p, uint32_t esperado, uint32_t novo) {
    return __hip_atomic_compare_exchange_strong(p, &esperado, novo,
        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
struct AtomicosAgente {
    static __device__ uint32_t carregar(const uint32_t* p) { return adquirir(p); }
    static __device__ bool trocar(uint32_t* p,uint32_t e,uint32_t n) {
        return __hip_atomic_compare_exchange_strong(p,&e,n,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT);
    }
    static __device__ void guardar(uint32_t* p,uint32_t v) { publicar(p,v); }
    static __device__ void guardar64(uint64_t* p,uint64_t v) {
        __hip_atomic_store(p,v,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
    }
    static __device__ void somar(uint32_t* p,uint32_t v) { adicionar(p,v); }
    static __device__ void somar64(uint64_t* p,uint64_t v) {
        __hip_atomic_fetch_add(p,v,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    }
};
__device__ uint64_t identidade(const ConfigRuntime& c) { return reinterpret_cast<uint64_t>(c.controle); }
// noinline: o protocolo fica fora do laço quente do scheduler (no core composto
// R34 o inline elevava os spills VGPR de 27 para 63; noinline os deixa em 15).
__device__ __noinline__ bool latch_entrar(uint32_t* e,uint32_t n){return latch::entrar<AtomicosAgente>(&MK_LATCH_GPU,e,n);}
__device__ __noinline__ bool latch_disparar(uint32_t e,uint32_t t,uint64_t id){return latch::disparar<AtomicosAgente>(&MK_LATCH_GPU,e,t,id);}
/**
 * Primeiro erro do child: ControleGPU local e, fora da sonda, o latch da Sessao.
 *
 * @param c configuração do runtime
 * @param erro código do erro
 * @param tarefa tarefa recusada ou SEM_TAREFA
 * @return void
 * @llmdoc PORTE-395 JUNÇÃO 4: com o latch, ele é armado ANTES do erro local, para o latch guardar a tarefa recusada
 *   (engram_contraprova M_zero/M_33 da prova_integ_ple). Erro local já gravado (corpo, outra tarefa ou
 *   ERRO_LATCH_ANTERIOR) preserva o primeiro e não arma nada; quem arma o latch grava o próprio código no erro local
 *   por troca incondicional (sobrepõe o ERRO_LATCH_ANTERIOR de um CTA que viu o latch antes), então o erro local e o
 *   latch do child têm o mesmo código. Sem latch (somente_residencia), só o erro local, como antes.
 */
__device__ __noinline__ void falhar(const ConfigRuntime& c, ErroRuntime erro, uint32_t tarefa=latch::SEM_TAREFA) {
    uint32_t* const local=&c.controle->erro;
    const uint32_t e=static_cast<uint32_t>(erro);
    if (c.somente_residencia) { trocar(local,0,e); return; }
    if (adquirir(local)) return;
    if (latch_disparar(e,tarefa,identidade(c)))
        __hip_atomic_exchange(local,e,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    else trocar(local,0,e);
}
__device__ void pausa() { __builtin_amdgcn_s_sleep(1); }
} // namespace
// CFG-SCRATCH (AUD-A, §132 item 1; só o módulo GPU): o ConfigRuntime do executar_forward
// passa por referência const ao próprio kernarg (__builtin_amdgcn_kernarg_segment_ptr) em vez de por valor. Por valor,
// o endereço tomado pelos corpos (const&) obriga uma cópia no scratch e cada c.vinculos/acessos/parametros/... do laço
// do escalonador vira scratch_load (e flat sobre scratch nos corpos noinline). No kernarg (address_space 4, imutável
// durante o child) o laço lê por s_load e os corpos por flat sobre a memória global do kernarg. Mesmos campos, mesmos
// valores; nada é escrito em c.
// O executar_forward R57 fica em linha no kernel (despacho_r57.h, always_inline desde o down M1 em linha no
// laço, MI300-R17; fora de linha o laço fazia spill): ele recebe &kernarg como ponteiro genérico e o refaz uniforme (readfirstlane) em address_space(4) (cfg_kernarg() em despacho_r57.h),
// para que as leituras dele saiam por s_load; os corpos recebem o mesmo endereço, genérico.
#define MK_CFG_ARG const ConfigRuntime&
// O entrypoint resolve para esta declaração; o corpo do laço fica em despacho_r57.h, incluído no fim deste arquivo.
namespace {
__device__ void executar_forward(MK_CFG_ARG c);
} // namespace
/**
 * Executa o programa estático admitido para este lançamento.
 * @param c configuração residente do forward
 * @return void
 * @llmdoc A instrumentação opt-in grava entrada e saída da CTA fora do laço, inclusive saídas por erro;
 *   usa o id físico da thread antes de inicializar o zero opaco da LDS.
 */
extern "C" __global__ void persistente(ConfigRuntime c) {
    // CFG-SCRATCH: c é o 1º (e único) argumento explícito, no deslocamento 0 do segmento de kernarg.
    (void)c;
#if MK_DIAGNOSTICO_ESPERA
    if(__builtin_amdgcn_workitem_id_x()==0 && blockIdx.x<megakernel::diagnostico_espera::CTAS_MAXIMAS) {
        auto& marca=mk_marcas_CTA[blockIdx.x];
        marca.entrada=uint64_t(wall_clock64());
        marca.controle=reinterpret_cast<uint64_t>(c.controle);
        marca.identidade=hwid_calib();
    }
#endif
    executar_forward(*(const ConfigRuntime*)__builtin_amdgcn_kernarg_segment_ptr());
#if MK_DIAGNOSTICO_ESPERA
    if(__builtin_amdgcn_workitem_id_x()==0 && blockIdx.x<megakernel::diagnostico_espera::CTAS_MAXIMAS)
        mk_marcas_CTA[blockIdx.x].saida=uint64_t(wall_clock64());
#endif
}

// U4 (R32): sentinela de índice de bloco dos corpos QSA __device__ abaixo: com BLOCO_GRID o corpo lê blockIdx; o
// CORPO U4 da lista composta (qsa_composto_device.h) passa sempre o índice da tarefa.
constexpr uint32_t BLOCO_GRID=0xffffffffu;
// Publicação indexer BF16 nos bancos ATOM. O store continua em QSA_CACHE;
// somente dtype/layout/slot físico diferem do contrato F32 legado.
// PTPC emprestado literalmente de OWN47; BF16 pelo dispatcher GEMM existente.
// Um tile16 por CTA, sem alocador/quantização/pesos alternativos.
// U4 (R32): o corpo de cada operação QSA é um __device__ always_inline com o
// índice de bloco explícito; o CORPO U4 da lista composta (qsa_composto_device.h) passa o índice da tarefa. Texto
// numérico único: nenhuma cópia da árvore/epílogo.
// R39: deslocamentos EXTERNA do caller de projecao usados tambem pelo wrapper U4
// (qsa_composto_device.h). A ConfigRuntime do fallback generico fica no fim da
// regiao FOLHA: o despacho de uma tarefa GEMM nunca alcanca os corpos folha QSA
// (radix/pooling/atencao) e a area U3b (lds_corpo_f32) termina em 3072 B.
inline constexpr uint32_t QSA_PROJECAO_LDS_TAREFA=1728;
inline constexpr uint32_t QSA_PROJECAO_LDS_CONFIG_FOLHA=7200;
static_assert(QSA_PROJECAO_LDS_CONFIG_FOLHA>=768*sizeof(float) &&
    QSA_PROJECAO_LDS_CONFIG_FOLHA+sizeof(ConfigRuntime)<=7312,"ConfigRuntime da projecao fora das areas GEMM/den_classe");
// Epilogo do tile (todas as lanes): barreira e store BF16 das linhas do CTA
// (col/start ja resolvidos pelo chamador: tile 16x16 na coluna col, linha start).
__device__ __attribute__((always_inline)) inline void qsa_projecao_finalizar(const megakernel::atom::EntradaQSAProjecao& e,
        const float* tile,uint32_t col,uint32_t start) {
    const uint32_t rows=e.rows-start<16 ? uint32_t(e.rows-start):16;
    __syncthreads();
    for(uint32_t i=threadIdx.x;i<rows*16;i+=blockDim.x)
        reinterpret_cast<uint16_t*>(e.out)[uint64_t(start+i/16)*e.n+col+i%16]=
            uint16_t(__float_as_uint(arredondar_bf16(tile[i]))>>16);
}
// Projeção QSA: no gfx1151 os caminhos FP8/MFMA legados de CDNA não existem; delega ao fallback genérico ou trap.
template<bool SO_PREPARAR=false>
__device__ __attribute__((always_inline)) inline bool qsa_projecao_corpo(const megakernel::atom::EntradaQSAProjecao& e,
        uint32_t bloco_x=BLOCO_GRID,uint32_t bloco_y=BLOCO_GRID,uint32_t tiles=1) {
    (void)tiles;
    const uint32_t col=(bloco_x==BLOCO_GRID ? blockIdx.x:bloco_x)*16,start=(bloco_y==BLOCO_GRID ? blockIdx.y:bloco_y)*16;
    const uint32_t rows=e.rows-start<16 ? uint32_t(e.rows-start):16;
    if(e.policy==2) { __builtin_trap(); return false; }
    MK_LDS_EXTERNA(float,tile,0,16*16);
    MK_LDS_EXTERNA(VinculoGPU,v,1024,3);
    MK_LDS_EXTERNA(AcessoGPU,a,1104,18);
    MK_LDS_EXTERNA(ParametroGPU,p,1680,3);
    MK_LDS_EXTERNA_VAR(TarefaGPU,t,QSA_PROJECAO_LDS_TAREFA);
    MK_LDS_FOLHA_VAR(ConfigRuntime,c,QSA_PROJECAO_LDS_CONFIG_FOLHA);
    if(!threadIdx.x) {
        v[0]={e.x+uint64_t(start)*e.k*2,uint64_t(rows)*e.k,uint32_t(TipoDado::BF16),1};
        v[1]={e.w,e.n*e.k,uint32_t(TipoDado::BF16),1};
        v[2]={reinterpret_cast<uint64_t>(tile),16*rows,uint32_t(TipoDado::F32),0};
        a[0]={0,1,0,0,uint32_t(rows*e.k),0,0,0};
        a[1]={1,1,uint32_t(uint64_t(col)*e.k),0,uint32_t(16*e.k),0,0,0};
        for(uint32_t row=0;row<rows;++row)a[2+row]={2,2,row*16,0,16,0,0,0};
        p[0]={uint32_t(Parametro::M),rows,0};p[1]={uint32_t(Parametro::N),uint32_t(e.n),0};
        p[2]={uint32_t(Parametro::K),uint32_t(e.k),0};
        t={};t.opcode=uint32_t(Opcode::GEMM);t.inicio=col;t.quantidade=16;
        t.acessos_quantidade=rows+2;t.parametros_quantidade=3;
        c=ConfigRuntime{};c.vinculos=v;c.acessos=a;c.parametros=p;
    }
    __syncthreads();
    if constexpr(SO_PREPARAR) return true;
    executar(c,t);
    qsa_projecao_finalizar(e,tile,col,start);
    return false;
}

// Corpo da operação QSA r5, sem estado alternativo; cada CTA executa o owner existente.
// R39: no CORPO U4 da lista composta (operacao_tarefa) a atencao split usa o workspace global da CTA.
// SO_PREPARAR=true (wrapper U4 com LDS em uniao): para antes de executar() e
// devolve true; o wrapper chama executar() com a ConfigRuntime/TarefaGPU que o
// corpo publicou em LDS. Os demais retornos (false) encerram o corpo.
inline constexpr uint32_t QSA_OPERACAO_LDS_TAREFA=560;
inline constexpr uint32_t QSA_OPERACAO_LDS_CONFIG=720;
inline constexpr uint32_t QSA_OPERACAO_LDS_FIM=QSA_OPERACAO_LDS_CONFIG+sizeof(ConfigRuntime);
template<bool SO_PREPARAR=false>
__device__ __attribute__((always_inline)) inline bool qsa_operacao_corpo(const megakernel::atom::EntradaQSAOperacao& e,uint32_t bloco=BLOCO_GRID) {
    uint64_t heads=(e.operacao==2 || e.operacao==3) ? e.heads:1;
    uint64_t row=(bloco==BLOCO_GRID ? blockIdx.x:bloco)/heads,head=(bloco==BLOCO_GRID ? blockIdx.x:bloco)%heads;
    if(row>=e.rows)return false;
    auto* status=reinterpret_cast<int32_t*>(e.status);
    if(e.operacao==4) {
        const auto* x=reinterpret_cast<const uint16_t*>(e.x)+row*e.x_stride;
        const auto* g=reinterpret_cast<const uint16_t*>(e.y)+row*e.y_stride;
        auto* out=reinterpret_cast<uint16_t*>(e.out)+row*e.dim;
        for(uint32_t j=threadIdx.x;j<e.dim;j+=blockDim.x) {
            float a=__uint_as_float(uint32_t(x[j])<<16),b=__uint_as_float(uint32_t(g[e.gate_width==1 ? 0:j])<<16);
            out[j]=uint16_t(__float_as_uint(qsa_gate_bf16(a,b))>>16);
        }
        if(!threadIdx.x)status[row]=0;
        return false;
    }
    // R35: regiao EXTERNA (viva durante executar()).
    MK_LDS_EXTERNA(VinculoGPU,v,0,8);
    MK_LDS_EXTERNA(AcessoGPU,a,192,8);
    MK_LDS_EXTERNA(ParametroGPU,p,448,9);
    MK_LDS_EXTERNA_VAR(TarefaGPU,t,QSA_OPERACAO_LDS_TAREFA);
    MK_LDS_EXTERNA_VAR(int32_t,page,688);
    MK_LDS_EXTERNA_VAR(uint32_t,ativo,692);
    MK_LDS_EXTERNA(int64_t,axes,696,3);
    // R39: config local do caller na mesma regiao (antes 112 B de pilha por lane).
    MK_LDS_EXTERNA_VAR(ConfigRuntime,c,QSA_OPERACAO_LDS_CONFIG);
    if(!threadIdx.x) {
        // R39: mesma ConfigRuntime{} local (vinculos/acessos/parametros do caller),
        // publicada pela barreira que ja separa a montagem da execucao.
        c=ConfigRuntime{};c.vinculos=v;c.acessos=a;c.parametros=p;
        ativo=1;t={};for(auto& item:a)item={};
        for(uint32_t i=0;i<8;++i) { v[i]={};p[i]={};a[i].buffer=i; }
        p[0]={uint32_t(Parametro::DIM),uint32_t(e.dim),0};
        p[1]={uint32_t(Parametro::HEADS_KV),uint32_t(e.kv_heads),0};
        p[2]={uint32_t(Parametro::PAGINA),uint32_t(e.page),0};
        p[3]={uint32_t(Parametro::DIM_INDICE),uint32_t(e.dim),0};
        p[4]={uint32_t(Parametro::COMPRESSAO),4,0};
        p[5]={uint32_t(Parametro::EPS_BITS),uint32_t(e.epsilon_bits),0};
        p[6]={uint32_t(Parametro::SELECIONADOS),uint32_t(e.width),0};
        p[7]={uint32_t(Parametro::GEMMA),uint32_t(e.gemma),0};
        // Atenção consome HEADS_Q; GEMMA pertence aos operadores de norma.
        if(e.operacao==3) p[7]={uint32_t(Parametro::HEADS_Q),uint32_t(e.heads),0};
        t.parametros_quantidade=8;
        p[8]={};
        if(e.operacao==3) {
            p[4]={uint32_t(Parametro::QSA_KV_SPLITS),uint32_t(e.qsa_kv_splits),0};
            p[8]={uint32_t(Parametro::QSA_BLOCK_N),uint32_t(e.qsa_block_n),0};
            t.parametros_quantidade=9;
        }
        if(e.operacao==2 || e.operacao==7) {
            v[0]={e.x+2*(row*e.x_stride+head*e.x_head_stride),e.dim,uint32_t(TipoDado::BF16),1};
            v[1]={e.w,e.dim,uint32_t(e.weight_dtype==0 ? TipoDado::BF16:TipoDado::F32),1};
            v[2]={e.out+2*(row*e.heads+head)*e.dim,e.dim,uint32_t(TipoDado::BF16),0};
            t.opcode=uint32_t(Opcode::NORMA);t.flags=e.operacao==7 ? 0x51434e17u:0x51434e16u;t.quantidade=uint32_t(e.dim);
        } else if(e.operacao==5 || e.operacao==6) {
            int64_t slot=reinterpret_cast<const int64_t*>(e.slots)[row];
            ativo=slot>=0 && uint64_t(slot)<e.pages*e.page;
            if(ativo) {
                page=int32_t(uint64_t(slot)/e.page);
                p[1].valor_lo=uint32_t(e.operacao==6 ? 1:e.heads);
                p[4]={uint32_t(Parametro::CONTEXTO),uint32_t(uint64_t(slot)%e.page),0};
                if(e.operacao==6) {
                    for(uint32_t j=0;j<3;++j)
                        axes[j]=reinterpret_cast<const int64_t*>(e.x)[row*e.x_stride+j*e.x_head_stride];
                    v[0]={reinterpret_cast<uint64_t>(axes),3,uint32_t(TipoDado::I64),1};
                    v[5]={e.out,e.pages*e.page*3,uint32_t(TipoDado::I64),0};
                } else {
                    v[0]={e.x+2*row*e.x_stride,e.heads*e.dim,uint32_t(TipoDado::BF16),1};
                    v[1]={e.y+2*row*e.y_stride,e.heads*e.dim,uint32_t(TipoDado::BF16),1};
                    v[5]={e.out,e.pages*e.page*e.heads*e.dim,uint32_t(TipoDado::BF16),0};
                    v[6]={e.w,e.pages*e.page*e.heads*e.dim,uint32_t(TipoDado::BF16),0};
                }
                v[3]={reinterpret_cast<uint64_t>(&page),1,uint32_t(TipoDado::I32),1};
                t.opcode=uint32_t(Opcode::QSA_CACHE);t.flags=e.operacao==6 ? 0x51435064u:0x51434b16u;
            }
        } else {
            int64_t req=e.request_dtype ? reinterpret_cast<const int64_t*>(e.requests)[row]
                                       : reinterpret_cast<const int32_t*>(e.requests)[row];
            ativo=req>=0 && uint64_t(req)<e.table_rows;
            if(ativo) {
                v[e.operacao==1 ? 2:5]={e.table+4*uint64_t(req)*e.table_stride,e.table_cols,uint32_t(TipoDado::I32),1};
                a[e.operacao==1 ? 2:5].quantidade_lo=uint32_t(e.table_cols);
            }
            if(e.operacao==1) {
                int64_t pos=reinterpret_cast<const int64_t*>(e.positions)[row];
                int64_t slot=reinterpret_cast<const int64_t*>(e.slots)[row];
                ativo=ativo && pos>=3 && slot>=0;
                p[7]={uint32_t(Parametro::CONTEXTO),uint32_t(pos),uint32_t(uint64_t(pos)>>32)};
                v[0]={e.x,e.pages*e.page*e.dim,uint32_t(TipoDado::BF16),1};
                v[3]={e.out+2*row*e.dim,e.dim,uint32_t(TipoDado::BF16),0};
                t.opcode=uint32_t(Opcode::QSA_COMPRIMIR);t.flags=0x51435016u;
                // Posições do primeiro token: exatamente os eixos do cache original.
                int64_t first=pos-3,physical=-1;
                if(ativo && uint64_t(first)/e.page<e.table_cols)
                    physical=reinterpret_cast<const int32_t*>(e.table)[uint64_t(req)*e.table_stride+uint64_t(first)/e.page];
                for(uint32_t j=0;j<3;++j) {
                    int64_t value=0;
                    if(e.y) {
                        if(ativo && physical>=0 && uint64_t(physical)<e.pages)
                            value=reinterpret_cast<const int64_t*>(e.y)[uint64_t(physical)*e.pos_page_stride+
                                uint64_t(first)%e.page*e.pos_token_stride+j*e.pos_axis_stride];
                    } else if(ativo)value=first+int64_t(e.pos_offset);
                    reinterpret_cast<int64_t*>(e.aux)[row*3+j]=value;
                }
            } else {
                v[0]={e.x+2*(row*e.x_stride+head*e.x_head_stride),e.dim,uint32_t(TipoDado::BF16),1};
                v[2]={e.aux+4*row*e.indices_stride,e.width,uint32_t(TipoDado::I32),1};
                v[3]={e.y,e.pages*e.page*e.kv_heads*e.dim,uint32_t(TipoDado::BF16),1};
                v[4]={e.w,e.pages*e.page*e.kv_heads*e.dim,uint32_t(TipoDado::BF16),1};
                v[6]={e.out+2*(row*e.heads+head)*e.dim,e.dim,uint32_t(TipoDado::BF16),0};
                p[3]={uint32_t(Parametro::HEAD_KV),uint32_t(head/(e.heads/e.kv_heads)),0};
                p[5].valor_lo=uint32_t(e.scale_bits);
                t.opcode=uint32_t(Opcode::QSA_ATENDER);t.flags=0x51434116u;
            }
        }
        if(head==0)status[row]=ativo ? 0:1;
    }
    __syncthreads();
    if(!ativo) {
        // Cache inválido: nenhum store no pool. Saídas locais mascaradas são zero.
        if(e.operacao==1 || e.operacao==3)
            for(uint32_t j=threadIdx.x;j<e.dim;j+=blockDim.x)
                reinterpret_cast<uint16_t*>(e.out)[(row*e.heads+head)*e.dim+j]=0;
        return false;
    }
    if constexpr(SO_PREPARAR) return true;
    executar(c,t);
    return false;
}

__device__ __attribute__((always_inline)) inline void qsa_cache_bf16_corpo(const megakernel::atom::EntradaQSACache& e,uint32_t bloco=BLOCO_GRID) {
    const uint64_t row=bloco==BLOCO_GRID ? blockIdx.x:bloco;
    if(row>=e.linhas)return;
    const int64_t slot=reinterpret_cast<const int64_t*>(e.slots)[row];
    const bool valido=slot>=0 && uint64_t(slot)<e.paginas*e.pagina;
    if(!threadIdx.x)reinterpret_cast<int32_t*>(e.status)[row]=valido ? 0:1;
    // Máscara original derivada do slot: qualquer índice inválido não faz store.
    // Não carregar values nem tocar páginas do pool para linhas mascaradas.
    if(!valido)return;
    // R35: regiao EXTERNA (viva durante executar_qsa()).
    MK_LDS_EXTERNA(VinculoGPU,vinculos,0,3);
    MK_LDS_EXTERNA(AcessoGPU,acessos,80,8);
    MK_LDS_EXTERNA(ParametroGPU,parametros,336,5);
    MK_LDS_EXTERNA_VAR(int32_t,pagina_fisica,396);
    MK_LDS_EXTERNA_VAR(TarefaGPU,tarefa,400);
    if(!threadIdx.x) {
        pagina_fisica=int32_t(uint64_t(slot)/e.pagina);
        vinculos[0]={e.values+row*e.stride_row*2,128,uint32_t(TipoDado::BF16),1};
        vinculos[1]={e.cache,e.paginas*e.pagina*128,uint32_t(TipoDado::BF16),0};
        vinculos[2]={reinterpret_cast<uint64_t>(&pagina_fisica),1,uint32_t(TipoDado::I32),1};
        for(auto& a:acessos)a={};
        acessos[0].buffer=0;acessos[3].buffer=2;acessos[5].buffer=1;
        parametros[0]={uint32_t(Parametro::DIM),128,0};
        parametros[1]={uint32_t(Parametro::HEADS_KV),1,0};
        parametros[2]={uint32_t(Parametro::PAGINA),uint32_t(e.pagina),0};
        parametros[3]={uint32_t(Parametro::CONTEXTO),uint32_t(uint64_t(slot)%e.pagina),0};
        parametros[4]={uint32_t(Parametro::DIM_INDICE),0,0};
        tarefa={};tarefa.opcode=uint32_t(Opcode::QSA_CACHE);
        tarefa.flags=0x51434216u;tarefa.parametros_quantidade=5;
    }
    __syncthreads();
    ConfigRuntime c{};c.vinculos=vinculos;c.acessos=acessos;c.parametros=parametros;
    executar_qsa(c,tarefa);
}

// Corpo do operador RoPE (CORPO 23), com as tabelas e posições reais da tarefa.
__device__ __attribute__((always_inline)) inline void qsa_rope_corpo(megakernel::atom::EntradaQSARoPE e,uint32_t bloco=BLOCO_GRID) {
    uint64_t total_heads=e.q_heads+e.k_heads;
    uint64_t token=(bloco==BLOCO_GRID ? blockIdx.x:bloco)/total_heads,head=(bloco==BLOCO_GRID ? blockIdx.x:bloco)%total_heads;
    const bool query=head<e.q_heads;
    uint64_t h=query ? head:head-e.q_heads;
    uint64_t origem=(query ? e.q:e.k)+2*(token*(query ? e.q_stride:e.k_stride)+
                                                    h*(query ? e.q_head_stride:e.k_head_stride));
    auto* out=reinterpret_cast<uint16_t*>(query ? e.out_q:e.out_k)+
        (token*(query ? e.q_heads:e.k_heads)+h)*e.dim;
    auto* src=reinterpret_cast<const uint16_t*>(origem);
    const auto* positions=reinterpret_cast<const int64_t*>(e.pos);
    int64_t pos[3];bool valido=true;
    for(uint32_t axis=0;axis<3;++axis) {
        pos[axis]=positions[axis*e.pos_axis_stride+token*e.pos_stride];
        if(pos[axis]<0 || uint64_t(pos[axis])>=e.posicoes_capacidade)valido=false;
    }
    if(!threadIdx.x && !head)reinterpret_cast<int32_t*>(e.status)[token]=valido ? 0:1;
    VinculoGPU valores{origem,e.dim,uint32_t(TipoDado::BF16),1};
    VinculoGPU cos{e.cos,e.posicoes_capacidade*32,uint32_t(e.tabela_dtype),1};
    VinculoGPU sin{e.sin,e.posicoes_capacidade*32,uint32_t(e.tabela_dtype),1};
    for(uint32_t j=threadIdx.x;j<e.dim;j+=blockDim.x) {
        if(!valido || j>=e.rotary) {
            // Canais pass-through/padding são copiados bit a bit, sem cast.
            __builtin_memcpy(out+j,src+j,sizeof(uint16_t));continue;
        }
        uint32_t freq=j%32,axis=0;
        if(e.interleaved) {
            if(freq%3==1 && freq<3*e.section_h)axis=1;
            if(freq%3==2 && freq<3*e.section_w)axis=2;
        } else axis=freq<e.section_t ? 0:freq<e.section_t+e.section_h ? 1:2;
        uint64_t index=uint64_t(pos[axis])*32+freq;
        float valor=qsa_rotacionar(carregar(valores,freq),carregar(valores,freq+32),
            j,uint32_t(e.rotary),carregar(cos,index),carregar(sin,index),true
            );
        out[j]=uint16_t(__float_as_uint(valor)>>16);
    }
}

// Corpo do seletor (CORPO 27): reutiliza exatamente os corpos QSA_PONTUAR/QSA_SELECIONAR.
// R69c: score_pronto=true (CORPO 27 com ENTRADA_ISOLADA=1) le os scores ja
// publicados pelas tarefas CORPO 34 e pula so o QSA_PONTUAR; o resto do corpo e o mesmo.
// ALARGA-SEL: fatia_p1 != 0 = parte da linha (tarefa CORPO 27 irmã; plano seletor_partes): faz o
// mesmo prólogo e a mesma seleção e grava só as posições [fatia_p0, fatia_p1) de ids/out; o erro da linha só na
// parte com fatia_p0 == 0 (as demais não têm o acesso de erros). fatia_p1 == 0: o texto de antes.
__device__ __attribute__((always_inline)) inline void qsa_score_select_corpo(megakernel::atom::EntradaQSA e,uint32_t bloco=BLOCO_GRID,
        bool score_pronto=false,uint32_t fatia_p0=0,uint32_t fatia_p1=0) {
    const bool fatiado=fatia_p1!=0,grava_erro=!fatiado || !fatia_p0;
    // R35: regiao EXTERNA (viva durante executar_qsa(score/select)).
    MK_LDS_EXTERNA(VinculoGPU,v,0,5);
    MK_LDS_EXTERNA(AcessoGPU,a,128,4);
    MK_LDS_EXTERNA(ParametroGPU,p,256,8);
    MK_LDS_EXTERNA_VAR(TarefaGPU,score,352);MK_LDS_EXTERNA_VAR(TarefaGPU,select,480);
    MK_LDS_EXTERNA_VAR(uint32_t,total,608);MK_LDS_EXTERNA_VAR(uint32_t,grupos,612);
    MK_LDS_EXTERNA_VAR(uint32_t,selecionados,616);MK_LDS_EXTERNA_VAR(uint32_t,erro,620);
    // R39: config local do caller na mesma regiao (antes 112 B de pilha por lane).
    MK_LDS_EXTERNA_VAR(ConfigRuntime,c,624);
    MK_LDS_EXTERNA_VAR(uint32_t,verificar,736);MK_LDS_EXTERNA_VAR(uint32_t,pagina_ruim,740);
    const uint32_t row=bloco==BLOCO_GRID ? blockIdx.x:bloco;
    auto out=reinterpret_cast<int32_t*>(e.saida)+row*e.saida_stride;
    if(!fatiado)for(uint32_t i=threadIdx.x;i<e.largura;i+=blockDim.x)out[i]=-1;
    if(!threadIdx.x) {
        // R39: mesma ConfigRuntime{} local, publicada pela barreira seguinte.
        c=ConfigRuntime{};c.vinculos=v;c.acessos=a;c.parametros=p;
        erro=0;total=0;grupos=0;selecionados=0;
        verificar=0;pagina_ruim=0;
        int32_t req=reinterpret_cast<const int32_t*>(e.requests)[row];
        int64_t pos=reinterpret_cast<const int64_t*>(e.posicoes)[row];
        // Padding original é uma linha inativa, não um erro.
        if(req>=0 && uint64_t(req)<e.requisicoes && pos>=0) {
            int32_t len=reinterpret_cast<const int32_t*>(e.comprimentos)[req];
            uint64_t n=len>0 ? (uint64_t(pos)+1<uint64_t(len) ? uint64_t(pos)+1:uint64_t(len)) : 0;
            if(n>131072 || (n+e.ratio-1)/e.ratio>e.colunas*e.pagina)erro=1;
            else {
                total=uint32_t(n);grupos=total/e.ratio;
                selecionados=(grupos<e.budget/e.ratio ? grupos:e.budget/e.ratio)*e.ratio+total%e.ratio;
                if(grupos>e.grupos_capacidade || selecionados>e.largura)erro=2;
                // R69c: a varredura das paginas da tabela (erro 3) roda abaixo pelas 128 lanes; o laco serial
                // da thread 0 (uma carga dependente de !erro por pagina, ~1250 em 20k) era o custo dominante.
                verificar=!erro;
                v[0]={e.query+row*e.query_stride*2,e.heads*e.dim,uint32_t(TipoDado::BF16),1};
                v[1]={e.cache,e.paginas*e.pagina*e.dim,uint32_t(TipoDado::BF16),1};
                v[2]={e.tabela+req*e.tabela_stride*4,e.colunas,uint32_t(TipoDado::I32),1};
                v[3]={e.scores+row*e.grupos_capacidade*4,e.grupos_capacidade,uint32_t(TipoDado::F32),0};
                v[4]={e.ids+row*e.largura*8,e.largura,uint32_t(TipoDado::I64),0};
                p[0]={uint32_t(Parametro::HEADS_INDICE),uint32_t(e.heads),0};
                p[1]={uint32_t(Parametro::DIM_INDICE),uint32_t(e.dim),0};
                p[2]={uint32_t(Parametro::COMPRESSAO),uint32_t(e.ratio),0};
                p[3]={uint32_t(Parametro::PAGINA),uint32_t(e.pagina*e.ratio),0};
                p[4]={uint32_t(Parametro::TAMANHO),total,0};
                p[5]={uint32_t(Parametro::GRUPOS),grupos,0};
                p[6]={uint32_t(Parametro::BUDGET),uint32_t(e.budget),0};
                p[7]={uint32_t(Parametro::SELECIONADOS),selecionados,0};
                a[0]={0,1,0,0,uint32_t(e.heads*e.dim),0,0,0};
                a[1]={1,1,0,0,uint32_t(grupos*e.dim),0,0,0};
                a[2]={2,1,0,0,uint32_t(e.colunas),0,0,0};
                a[3]={3,2,0,0,grupos,0,0,0};
                score={};score.opcode=uint32_t(Opcode::QSA_PONTUAR);
                score.quantidade=grupos;score.acessos_quantidade=4;score.parametros_quantidade=8;
                select={};select.opcode=uint32_t(Opcode::QSA_SELECIONAR);
                select.acessos_quantidade=grupos>e.budget/e.ratio ? 2:1;select.parametros_quantidade=8;
            }
        }
    }
    __syncthreads();
    // Mesmo predicado do laco serial (alguma pagina usada fora do pool -> erro 3); so roda quando o laco
    // serial rodaria (linha valida, sem erro 1/2). As paginas lidas estao dentro da linha da tabela
    // (grupos <= colunas*pagina pelo teste do erro 1).
    // P3-QSA: mesma varredura com as cargas da lane juntas (native/qsa_latencia_p3.h); mesmo predicado.
    if(verificar) {
        const int32_t req=reinterpret_cast<const int32_t*>(e.requests)[row];
        const auto table=reinterpret_cast<const int32_t*>(e.tabela)+req*e.tabela_stride;
        const bool ruim=__syncthreads_or(::megakernel::operadores::p3_paginas_ruins(table,
            (grupos+e.pagina-1)/e.pagina,e.paginas));
        if(!threadIdx.x && ruim)erro=3;
    }
    if(!threadIdx.x && grava_erro)reinterpret_cast<int32_t*>(e.erros)[row]=erro;
    __syncthreads();
    MK_MARCA_SELETOR(1);
    if(erro || !total) {
        // ALARGA-SEL: out da linha inteiro em -1 (como o preenchimento de antes), cada parte na sua faixa.
        if(fatiado)for(uint32_t i=fatia_p0+threadIdx.x;i<fatia_p1;i+=blockDim.x)out[i]=-1;
        return;
    }
    if(!score_pronto && grupos>e.budget/e.ratio)executar_qsa(c,score);
    __syncthreads();
    if(!threadIdx.x) {
        a[0]={4,2,0,0,selecionados,0,0,0};
        a[1]={3,1,0,0,grupos,0,0,0};
    }
    __syncthreads();
    if(fatiado) {  // a parte termina aqui: seleção inteira, gravação só da faixa (ids, out e o -1 de out)
        ::megakernel::operadores::qsa_selecionar_fatia(c,a,select.acessos_quantidade,grupos,uint32_t(e.budget),
            uint32_t(e.ratio),total,selecionados,reinterpret_cast<int64_t*>(v[4].endereco),out,fatia_p0,fatia_p1);
        return;
    }
    // P3-QSA: mesmo ramo QSA_SELECIONAR sem o prólogo de parâmetros (native/operacoes_qsa.h); recusa -> executar_qsa.
    if(!::megakernel::operadores::qsa_selecionar_p3(c,a,select.acessos_quantidade,grupos,uint32_t(e.budget),
                                                     uint32_t(e.ratio),total))
        executar_qsa(c,select);
    __syncthreads();
    const auto ids=reinterpret_cast<const int64_t*>(v[4].endereco);
    for(uint32_t i=threadIdx.x;i<selecionados;i+=blockDim.x)out[i]=int32_t(ids[i]);
}
// U4 (R32): contratos e corpos 20..39 da lista composta (camada QSA inteira).
#include "qsa_composto_device.h"
// Laço do programa estático de produção (só sincronização).
#include "despacho_r57.h"
// AVULSOS-ITEM2 (porte do AVULSOS-MK item 2): prólogo do programa estático na captura (sessao_runtime.cpp,
// anexar_cadeia). Um nó no lugar dos nós do runtime antes do child (memset das visitas, cópia do controle da origem,
// memset das bandeiras e dos registros, cópia do descritor ativo para mk_calibracao_global): as mesmas escritas, nos
// mesmos bytes, com os mesmos valores. Regiões disjuntas (conferido pelo HOST): a ordem entre elas não é observável;
// o child (nó seguinte do grafo) vê todas concluídas. Palavras de 4 bytes nas regiões pequenas e de 16 nas grandes.
// Índice da thread pelo hardware (workitem_id), nunca por threadIdx: o threadIdx soma o zero da LDS
// (ocup_tid.h) que só o persistente inicializa; aqui a LDS fica com lixo e o índice saía deslocado (AVULSOS-MK item 2:
// cópias do controle e do descritor puladas, visitas/bandeiras cobertas em parte => TAREFA_REPETIDA na tarefa 0).
/**
 * Reinicia os metadados do lançamento antes do persistente, no mesmo grafo.
 * @param visitas destino das visitas
 * @param visitas_p quantidade de visitas
 * @param controle controle de destino
 * @param controle_origem controle inicial
 * @param controle_p palavras do controle
 * @param bandeiras destino das bandeiras
 * @param bandeiras_q quantidade de vetores de bandeiras
 * @param saida registros por entrada
 * @param saida_q quantidade de vetores dos registros
 * @param global descritor ativo do módulo
 * @param descritor descritor admitido
 * @param descritor_p palavras do descritor
 * @return void
 * @llmdoc A dependência entre nós publica os resets antes do consumidor, inclusive as marcas opt-in.
 */
extern "C" __global__ __launch_bounds__(256) void mk_prologo_cadeia(uint32_t* visitas, uint64_t visitas_p,
        uint32_t* controle, const uint32_t* controle_origem, uint32_t controle_p, uint4* bandeiras, uint64_t bandeiras_q,
        uint4* saida, uint64_t saida_q, uint32_t* global, const uint32_t* descritor, uint32_t descritor_p) {
    const uint64_t id=uint64_t(blockIdx.x)*blockDim.x+__builtin_amdgcn_workitem_id_x(), passo=uint64_t(gridDim.x)*blockDim.x;
    const uint4 z{0u,0u,0u,0u};
    for (uint64_t i=id;i<visitas_p;i+=passo) visitas[i]=0u;
    for (uint64_t i=id;i<controle_p;i+=passo) controle[i]=controle_origem[i];
    for (uint64_t i=id;i<bandeiras_q;i+=passo) bandeiras[i]=z;
    for (uint64_t i=id;i<saida_q;i+=passo) saida[i]=z;
    for (uint64_t i=id;i<descritor_p;i+=passo) global[i]=descritor[i];
#if MK_DIAGNOSTICO_ESPERA
    // Mesmo nó e ordem de grafo: nenhum memset em stream independente pode apagar marcas do persistente.
    using namespace megakernel::diagnostico_espera;
    for(uint64_t i=id;i<CTAS_MAXIMAS;i+=passo) {
        mk_marcas_CTA[i].entrada=0;mk_marcas_CTA[i].saida=0;
        mk_marcas_CTA[i].controle=0;mk_marcas_CTA[i].identidade=0;
#if MK_DIAGNOSTICO_MOE
        for(uint32_t onda=0;onda<ONDAS_MOE;++onda) {
            auto& marca=mk_marcas_CTA[i].corpos_MOE[onda];
            marca.tarefa=0;marca.item=0;marca.identidade=0;marca.reservado=0;
            for(uint32_t etapa=0;etapa<ETAPAS_MOE;++etapa) marca.etapas[etapa]=0;
        }
#endif
    }
    for(uint64_t i=id;i<uint64_t(CTAS_MAXIMAS)*LANES_POLL;i+=passo) {
        mk_marcas_poll[i].inicio=0;mk_marcas_poll[i].abandono=0;
        mk_marcas_poll[i].tarefa=0;mk_marcas_poll[i].pai=0;
        mk_marcas_poll[i].valor=0;mk_marcas_poll[i].erro_observado=0;
    }
#endif
}
// LOTE-PREPARO (sessao_runtime.cpp, enfileirar_lancamento e anexar_cadeia): um nó de kernel no lugar das cópias HIP de
// um lançamento (hipMemcpyAsync de entradas, cópias LOTE-TF do controle/registros e a cópia do descritor inativo no
// fim do grafo). Mesmos bytes, nos mesmos destinos; destinos disjuntos entre si e das origens (conferido pelo HOST),
// então a ordem entre as partes não é observável e o nó seguinte da fila as vê concluídas. Índice pelo hardware
// (workitem_id), como no prólogo.
/**
 * Executa o instantâneo condicional do latch LOTE-TF, comum a mk_copias_lancamento e mk_copias_lancamento_v2.
 * @param guarda instantâneo LOTE-TF (controle 0 = ausente)
 * @param id índice linear da thread no grid
 * @param passo tamanho total do grid
 * @return void
 * @llmdoc Sem latch armado nada é escrito no destino.
 */
__device__ __forceinline__ void executar_guarda_lote_tf(const megakernel::lote::GuardaLoteGPU& guarda,
                                                        uint64_t id, uint64_t passo) {
    if (!guarda.controle) return;
    const auto* armado=reinterpret_cast<const volatile megakernel::latch::LatchErroGPU*>(guarda.latch);
    const auto* controle=reinterpret_cast<const volatile uint32_t*>(guarda.controle);
    const uint32_t erro=armado->erro;
    if(erro && armado->controle==guarda.controle && controle[offsetof(ControleGPU,erro)/4]==erro) {
        auto* destino=reinterpret_cast<uint32_t*>(guarda.destino);
        constexpr uint32_t cabecalho=sizeof(megakernel::lote::CabecalhoInstantaneoLote)/4;
        constexpr uint32_t palavras_controle=sizeof(ControleGPU)/4;
        if(id==0) { destino[0]=guarda.serie;destino[1]=guarda.ordinal;destino[2]=erro;destino[3]=0u; }
        for(uint64_t i=id;i<palavras_controle;i+=passo) destino[cabecalho+i]=controle[i];
        auto* registros=reinterpret_cast<uint4*>(destino+cabecalho+palavras_controle);
        const auto* origem=reinterpret_cast<const uint4*>(guarda.registros);
        for(uint64_t i=id;i<guarda.registros_q;i+=passo) registros[i]=origem[i];
    }
}

/**
 * Aplica uma cópia device→device descrita por CopiaLoteGPU.
 * @param copia descritor de cópia (destino 0 = ausente)
 * @param id índice linear da thread no grid
 * @param passo tamanho total do grid
 * @return void
 * @llmdoc Usa vetores uint4 quando alinhado a 16 B (`vetores == 1`).
 */
__device__ __forceinline__ void executar_copia_lote(const megakernel::lote::CopiaLoteGPU& copia,
                                                    uint64_t id, uint64_t passo) {
    if (!copia.destino) return;
    if(copia.vetores) {
        auto* destino=reinterpret_cast<uint4*>(copia.destino);
        const auto* origem=reinterpret_cast<const uint4*>(copia.origem);
        for(uint64_t i=id;i<copia.palavras/4;i+=passo) destino[i]=origem[i];
    } else {
        auto* destino=reinterpret_cast<uint32_t*>(copia.destino);
        const auto* origem=reinterpret_cast<const uint32_t*>(copia.origem);
        for(uint64_t i=id;i<copia.palavras;i+=passo) destino[i]=origem[i];
    }
}

/**
 * Instantâneo condicional do lançamento anterior da captura, até 2 escritas imediatas e 1 cópia D2D (ABI legada 128 B).
 * @param guarda instantâneo LOTE-TF (controle 0 = ausente)
 * @param entradas ABI legada fixa de 128 B (escritas[2] + copia), compatível com todos os residentes/berços legados
 * @return void
 * @llmdoc Preserva integralmente a ABI de 128 B do símbolo mk_copias_lancamento (berços P2P3 e 838-r1).
 */
extern "C" __global__ __launch_bounds__(256) void mk_copias_lancamento(megakernel::lote::GuardaLoteGPU guarda,
        megakernel::lote::EntradasLoteGPULegado entradas) {
    const uint64_t id=uint64_t(blockIdx.x)*blockDim.x+__builtin_amdgcn_workitem_id_x(), passo=uint64_t(gridDim.x)*blockDim.x;
    executar_guarda_lote_tf(guarda, id, passo);
    for(uint32_t e=0;e<2;++e) {
        const auto& escrita=entradas.escritas[e];
        if(!escrita.destino) continue;
        auto* destino=reinterpret_cast<uint32_t*>(escrita.destino);
        for(uint64_t i=id;i<escrita.palavras;i+=passo) destino[i]=escrita.dados[i];
    }
    executar_copia_lote(entradas.copia, id, passo);
}

/**
 * Versão ampliada (A1.3a, ABI 512 B): até 8 escritas imediatas e 4 cópias D2D num único lançamento compute.
 * @param guarda instantâneo LOTE-TF (controle 0 = ausente)
 * @param entradas tabela ampliada EntradasLoteGPU (MAX_ESCRITAS_LOTE=8, MAX_COPIAS_LOTE=4)
 * @return void
 * @llmdoc Símbolo distinto (mk_copias_lancamento_v2) sondado por sessao_runtime.cpp; elimina risco de mismatch de ABI
 *   com módulos persistente.hsaco legados (P2P3/838-r1).
 */
extern "C" __global__ __launch_bounds__(256) void mk_copias_lancamento_v2(megakernel::lote::GuardaLoteGPU guarda,
        megakernel::lote::EntradasLoteGPU entradas) {
    const uint64_t id=uint64_t(blockIdx.x)*blockDim.x+__builtin_amdgcn_workitem_id_x(), passo=uint64_t(gridDim.x)*blockDim.x;
    executar_guarda_lote_tf(guarda, id, passo);
    for(uint32_t e=0;e<megakernel::lote::MAX_ESCRITAS_LOTE;++e) {
        const auto& escrita=entradas.escritas[e];
        if(!escrita.destino) continue;
        auto* destino=reinterpret_cast<uint32_t*>(escrita.destino);
        for(uint64_t i=id;i<escrita.palavras;i+=passo) destino[i]=escrita.dados[i];
    }
    for(uint32_t c=0;c<megakernel::lote::MAX_COPIAS_LOTE;++c) {
        executar_copia_lote(entradas.copias[c], id, passo);
    }
}
