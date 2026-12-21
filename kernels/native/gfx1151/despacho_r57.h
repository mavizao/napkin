// Laço do kernel persistente: o programa estático de produção (calibracao.h, modos MODO_CADEIA |
// MODO_CADEIA_PRODUCAO | MODO_VALIDA_MEMO), lista por CTA montada pelo HOST, espera das bandeiras dos pais e
// publicação da bandeira de época da produtora. Incluído no fim de persistente.hip; os entrypoints chamam as
// sobrecargas não-template declaradas lá. Sem programa de produção ativo o lançamento é recusado
// (DESCRITOR_INVALIDO): não existe outro executor de tarefas.
// - contadores clássicos (cabeca/cauda/concluidas/publicadas): o bloco 0 publica ntarefas no fim do lançamento
//   (ou, no PROLOGO-ENXUTO, cada CTA soma concluidas) e o host confere ntarefas em cada um.
// - DEF-A3 (latch_entrar/falhar): latch da entrada e disparo no primeiro erro.
// - barreiras do prólogo completo (1º lançamento de cada captura): a inicial com recusa linearizável por CAS
//   (pl_barreira_inicial) e a final em que a última CTA a chegar publica os contadores.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395 F4 (gfx1151): XCC = 0, esperas com vscnt e cerca pós-corpo sem buffer_wbl2 (coerencia_rdna.h);
//   a ordem das operações é a do gfx942. Os papéis "wave 0/wave 1" (threadIdx < 64 / >= 64) viram metades do bloco
//   de 128 em wave32 (revisão de wave64 da F3).
#pragma once
#include "constantes_producao.h"  // valores de produção do alvo (D-MI300-29)
#include "alvo_gpu.h"
// Validação em duas partes (descritor, prevalidado em lote, e valor vivo, antes do corpo), fora do namespace
// anônimo do laço.
#include "validacao_r77b.h"

namespace {
namespace r57 {
__device__ inline uint32_t ler_relaxado(const uint32_t* p) {
    return __hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline void guardar_relaxado(uint32_t* p,uint32_t v) {
    __hip_atomic_store(p,v,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline uint32_t somar_relaxado(uint32_t* p,uint32_t v) {
    return __hip_atomic_fetch_add(p,v,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}
// Backoff: 8 voltas de s_sleep 1, 24 de s_sleep 4, depois s_sleep 16
// (~64 ciclos por unidade). O limite continua contado em voltas.
__device__ inline void pausa_volta(uint32_t volta) {
    if(volta<8)__builtin_amdgcn_s_sleep(1);
    else if(volta<32)__builtin_amdgcn_s_sleep(4);
    else __builtin_amdgcn_s_sleep(16);
}
// Prazo das esperas finitas (barreira de grid, bandeiras dos pais) por tempo (wall_clock64 = s_sendmsg_rtn_b64
// MSG_RTN_GET_REALTIME no gfx1151, 100 MHz): limite_espera × 4 µs (500000 => 2 s).
constexpr uint64_t TICKS_POR_VOLTA_CLASSICA=(4ull*MK_ALVO_WALLCLOCK_KHZ+999ull)/1000ull;  // 4 µs

// Estado do CTA em LDS: nada do laço fica vivo em registradores através de executar().
__shared__ uint32_t tarefa, parar, concluidas;

// P5-ENTRADA: auxiliares da entrada (descrição dos bits junto do executar_forward).
#define MK_EN_CARGA(p) ler_relaxado(p)
__device__ inline uint32_t* en_grupo(ControleGPU* k,uint32_t g) {
    return &k->chegadas_grupo[g][0];
}

// Ponteiro global (addrspace 1): cargas global_* contam só em vmcnt, em ordem, e a espera pelo primeiro valor não
// espera as cargas seguintes; com ponteiro genérico o compilador emite flat_*, que contam também em lgkmcnt (fora
// de ordem) e cada uso vira s_waitcnt lgkmcnt(0), serializando o lote. Endereços de c.* são de memória global.
template<class T> __device__ __forceinline__ __attribute__((address_space(1))) T* global_de(T* p) {
    return (__attribute__((address_space(1))) T*)p;
}
// E-TARGET sem MODO_VALIDA_MEMO: implementado(op) e validar_tarefa de todas as tarefas, por todas as lanes do grid,
// depois da residência (falhar() com o índice).
__device__ __noinline__ void prevalidar(const ConfigRuntime& c) {
    const uint32_t passo=gridDim.x*blockDim.x;
    for (uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<c.ntarefas;i+=passo) {
        auto op=static_cast<Opcode>(c.tarefas[i].opcode);
        if (!implementado(op)) falhar(c,ErroRuntime::OPCODE_NAO_IMPLEMENTADO,i);
        else if (!validar_tarefa(c,c.tarefas[i])) falhar(c,ErroRuntime::DESCRITOR_INVALIDO,i);
    }
}
// VALIDA-LOTE (calibracao.h, MODO_VALIDA_MEMO): todas as lanes do grid, no lugar do prevalidar() do forward de
// produção. Memo válido (memo[0] == época): nada a fazer (a barreira inicial também sai, calib_obter_cadeia). Senão,
// a parte DESCRITOR de cada entrada do programa (mesmas recusas do prevalidar: entrada fora de ntarefas, opcode não
// implementado, descritor inválido; falhar() com a tarefa) e a marca em memo[1+i] (0 = classe VIVA: validador
// inteiro na entrada). A barreira de grid de calib_obter_cadeia vem depois (nada executa antes de tudo validado).
__device__ inline uint32_t* valida_lote_memo() {
    return reinterpret_cast<uint32_t*>(mk_calibracao_global.carga);
}
__device__ inline bool valida_lote_memo_valido() {
    const auto& d=mk_calibracao_global;
    const uint32_t* m=valida_lote_memo();
    return m && uint32_t(d.carga_bytes) && __hip_atomic_load(m,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)==uint32_t(d.carga_bytes);
}
__device__ __noinline__ void valida_lote_entrada(const ConfigRuntime& c) {
    const auto& d=mk_calibracao_global;
    uint32_t* const memo=valida_lote_memo();
    if (!memo || !uint32_t(d.carga_bytes) || !d.programa) {
        if (blockIdx.x==0 && threadIdx.x==0) falhar(c,ErroRuntime::DESCRITOR_INVALIDO);
        return;
    }
    if (valida_lote_memo_valido()) return;
    const auto* prog=reinterpret_cast<const calibracao::EntradaCadeia*>(d.programa);
    const uint32_t passo=gridDim.x*blockDim.x;
    for (uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<d.n;i+=passo) {
        const uint32_t t=prog[i].tarefa;
        uint32_t m=operadores::PRE_INVALIDA;
        if (t>=c.ntarefas) falhar(c,ErroRuntime::DESCRITOR_INVALIDO,t);
        else {
            m=operadores::prevalidar_tarefa(c,c.tarefas[t]);
            if (m==operadores::PRE_NAO_IMPLEMENTADA) falhar(c,ErroRuntime::OPCODE_NAO_IMPLEMENTADO,t);
            else if (m==operadores::PRE_INVALIDA) falhar(c,ErroRuntime::DESCRITOR_INVALIDO,t);
        }
        memo[1+i]=m;
    }
    __threadfence();  // marcas visíveis antes da chegada à barreira inicial (acquire de agente depois dela)
}
// Thread 0, depois da espera dos pais e antes do corpo: parte VIVA da entrada cal_entrada (tarefa em LDS). false =
// recusada (falhar() já chamado).
// VALIDA-VIVA: o mesmo texto com a marca m já lida (bit 1: pela wave 1 durante a espera dos pais).
__device__ inline bool valida_lote_viva_m(const ConfigRuntime& c,uint32_t m,uint32_t t) {
    if (m==operadores::PRE_VALIDA) return true;
    const auto& tt=c.tarefas[t];
    if (m==operadores::PRE_PARCIAL) {
        if (operadores::viva_parcial(c,tt)) return true;
        falhar(c,ErroRuntime::DESCRITOR_INVALIDO,t); return false;
    }
    if (m==0) {
        if (!implementado(static_cast<Opcode>(tt.opcode))) { falhar(c,ErroRuntime::OPCODE_NAO_IMPLEMENTADO,t); return false; }
        if (validar_tarefa(c,tt)) return true;
    }
    falhar(c,ErroRuntime::DESCRITOR_INVALIDO,t); return false;
}
#define MK_EN(i)
// P5-ENTRADA (P2-CANDIDATOS, seção P5-ENTRADA), na entrada fora do PROLOGO-ENXUTO:
//  - a espera de residência (só a sonda, somente_residencia) lê residentes/erro relaxed e faz UMA cerca acquire de
//    agente ao sair do laço (sincroniza com os fetch_add acq_rel como o acquire por volta). O latch do DEF-A3
//    continua acquire. Mesmo limite_espera, mesmo TIMEOUT_RESIDENCIA e latch.
//  - chegada da residência em 4 linhas (blockIdx%4, ControleGPU::chegadas_grupo, zeradas pelo reset): o último a
//    chegar de cada grupo (contagem exata pelo gridDim) soma o tamanho do grupo em residentes (cadeia acq_rel
//    transitiva); residentes termina = grid. O timeout publica em reservado a soma das chegadas.
//  - fora da sonda e do PROLOGO-ENXUTO cada CTA só chega (fetch_add release, sem esperar) e segue: a co-residência do
//    grid é exigida pelas barreiras do programa (a inicial recusa por CAS com TIMEOUT_RESIDENCIA e a final não
//    espera), e o HOST confere residentes == grid depois do lançamento. No PROLOGO-ENXUTO a chegada espera o grid (pe_residencia).
// Programa estático (calibracao.h): estado da lista do CTA em LDS (só a thread 0 escreve; a barreira publica cal_iter).
// cal_iter: 0 = fim do programa; 1 = entrada (corpo no ponto de chamada da produção); 3 = parte viva das entradas sem
// produtor (VALIDA-VIVA2).
__shared__ uint32_t cal_iter, cal_i, cal_idx, cal_feito;
// VALIDA-LOTE: 0 = sem memo; 1 = memo construído neste lançamento (barreira inicial; o bloco 0 grava a época no fim);
// 2 = memo válido (sem validação de descritor nem barreira inicial; só a parte viva por entrada).
__shared__ uint32_t cal_memo;
// VALIDA-VIVA2 (bit 8): cal_cedo = a entrada corrente tem ENTRADA_VIVA_CEDO e a parte viva dela já passou no início
// do lançamento (calib_valida_cedo); cal_vv_recusa = alguma entrada desta CTA foi recusada nessa passada.
__shared__ uint32_t cal_cedo, cal_vv_recusa;
__shared__ uint64_t cal_t0, cal_t1, cal_t2;
// HANDOFF-PISO bit 1 (docs/P2-CANDIDATOS.md, seção HANDOFF-PISO): cópia do DestinoCalib (imutável no lançamento, salvo
// `barreira`, que continua só no global com RMW/atômico) na LDS, feita uma vez pela thread 0 em calib_iniciar. A
// publicação, o registro, a obtenção e a espera dos pais leem os ponteiros/modo daqui: o ponteiro das bandeiras não é
// mais uma carga global (sc1, ~0,3 µs) entre a barreira pós-corpo e a store da bandeira, e as cargas do descritor depois
// da bandeira não esperam (vmcnt em ordem) a ida da bandeira e do leque. Mesmos valores, mesmas cercas e stores.
__shared__ calibracao::DestinoCalib cal_dl;
#define MK_CAL_D cal_dl
__device__ inline uint32_t* cal_memo_ptr() { return reinterpret_cast<uint32_t*>(MK_CAL_D.carga); }
__shared__ uint32_t cal_fim, cal_estado, cal_bar, cal_entrada;
// PARTIDA-RAPIDA (docs/P2-CANDIDATOS.md §140): a thread 0 lê a entrada do programa, o latch DEF-A3 (controle->erro) e a
// marca do memo da VALIDA-LOTE com as cargas em voo juntas (uma ida em vez de três em série) e guarda a entrada e a
// marca aqui. A espera dos pais e a publicação leem a entrada da LDS (sem reler o programa) e a validação viva usa a
// marca guardada (mesmo valor: as marcas só são gravadas antes da barreira inicial ou num lançamento anterior, como no
// bit 1 da VALIDA-VIVA).
__shared__ calibracao::EntradaCadeia cal_e;
__shared__ uint32_t cal_pr_marca;
#include "pesos_pre.h"
__shared__ volatile uint32_t cal_pronto;
// PAR-ANTECIPADO (opt-in; docs/entregas/porte-gfx950-relatorios/PAR-ANTECIPADO.md): a wave 1, na janela de poll da entrada
// corrente N (depois dos PONTEIROS, dos resolvedores e da pré-carga de N), monta para a PRÓXIMA entrada da lista desta CTA
// (cal_i, imutável no lançamento) a tabela de parâmetros (regra de parametros_lds::preencher) e a tabela dos PONTEIROS
// (regra de ponteiros_lds::preencher) numa cópia da LDS, com cargas vetoriais (uma por lane). Só descritores imutáveis no
// lançamento (programa do HOST, TarefaGPU, lista de parâmetros, acessos e vínculos: escritos antes da barreira de
// residência); nenhum dado de pai, nenhum peso. Interrompível: antes de cada nível dependente confere cal_pronto (fim do
// poll de N) e desiste sem marcar a cópia (a cauda fica limitada a uma ida). Na obtenção de N+1 a thread 0 confere a
// marca (índice da entrada e tarefa); se casa, não chama mk_par_carregar, e a wave 1 da espera de N+1 copia LDS -> LDS
// as duas tabelas no lugar de montá-las (mesmos valores por construção). Sem a marca: o caminho de antes.
inline constexpr uint32_t PA_INVALIDO=0xffffffffu;
__shared__ uint32_t pa_tag, pa_tarefa, pa_ok, pa_aq, pa_ptr_n, cal_antec;
// L25 (Lote 2 gfx942): o gfx942 não tem classes de forma; o PAR-JUNTO entra com o PAR-ANTECIPADO nos dois módulos, em
// todas as formas, e o A/B 7 formas decide (no gfx950 fora da classe 16 o d1m piorou +1%: restringir se repetir).
// QSA-TROCA-B4 (gfx950, só no kernel da classe de forma 16, o B4 — escolha por classe, D-MI350-9; INTEG16: no kernel de
// todas as formas o d1m piorou +1% e o passo B1/B2 não melhorou; docs/entregas/porte-gfx950-relatorios/QSA-TROCA-B4.md
// e INTEG16.md). No kernel de todas as formas o texto é o de antes (ISA idêntica à da INTEG15): sem a cópia antecipada
// (cal_antec 0: a espera da entrada anterior acabou antes da preparação, p.ex. CTA ocupada com os pais já prontos), a
// tabela de parâmetros da entrada corrente deixa de ser montada pela thread 0 antes do poll (mk_par_carregar: TarefaGPU ->
// lotes de 8 parâmetros, ~4 idas em série no caminho crítico) e passa à wave 1, na espera, junto com os PONTEIROS: as
// cargas dos parâmetros vão na mesma ida dos acessos (TarefaGPU -> parâmetros+acessos -> vínculos, a profundidade dos
// PONTEIROS de antes). cal_antec 2 marca esse caso. Mesma regra de parametros_lds::preencher (primeiro id vence; id >= IDS
// desliga a tabela) e de ponteiros_lds::preencher; lista com mais de 64 parâmetros: a lane 64 chama mk_par_carregar. A
// barreira do fim da espera publica as duas tabelas para a wave 0 (antes: a do laço); nada lê a tabela antes dela além
// dos resolvedores da lane 64, na mesma wave e depois das gravações. Gatilho do segmento GDN: o caminho de antes.
__shared__ uint64_t pa_pres;
__shared__ uint64_t pa_valor[::megakernel::parametros_lds::IDS];
__shared__ uint64_t pa_ptr_e[::megakernel::ponteiros_lds::PTR_N];
__shared__ uint64_t pa_ptr_i[::megakernel::ponteiros_lds::PTR_N];
// L25 (Lote 2 gfx942, pré-requisito do PAR-JUNTO): com 64 KiB de LDS por CU o core base (30 984 B) só cabe a 2 CTAs/CU
// com a cópia se ela couber em 1 784 B (tinha 1 832); com o buffer do acesso em 16 bits ela perde 128 B e cabe.
// A preparação desiste (pa_tag inválido: o caminho de antes) se algum acesso da próxima tarefa tiver buffer > 0xffff;
// a cópia LDS -> LDS estende para u32 o mesmo valor (mk_ptr_b): mesmos valores, bits iguais.
inline constexpr uint32_t PA_BUFFER_MAXIMO=0xffffu;
__shared__ uint16_t pa_ptr_b[::megakernel::ponteiros_lds::PTR_N];
// PAR-LACO (FRENTE-F, gfx942; frente-f-laco/RELATORIO.md): o PAR-ANTECIPADO também sem janela de poll. Entre duas entradas
// seguidas da mesma CTA com a 2ª já pronta (no t4c0, 262 das 968 arestas do caminho crítico medido, p50 7,0 µs de t3 a
// t1), a preparação da espera desiste no 1º teste e a wave 1 da entrada seguinte monta as tabelas (pj_preencher, 3 idas)
// com a wave 0 parada na barreira. Aqui, no programa de produção (pe_ativo), a wave 1 prepara a próxima entrada da lista
// no topo do laço, enquanto a thread 0 faz a obtenção e a wave 1 só esperaria na barreira: lane 64 guarda cal_i (índice
// da próxima) em pa_prox_w1 antes da barreira do fim da volta (a thread 0 só muda cal_i na obtenção seguinte) e, depois
// dela, a wave 1 chama pa_preparar_em<false> com esse índice (pula se a espera anterior já preparou o mesmo índice). Na
// espera, a wave 1 usa a cópia (pa_copiar) se a marca for desta entrada e tarefa. Mesmas tabelas, mesmos valores (a regra
// de pa_preparar); só a hora muda. A thread 0 lê pa_tag/pa_tarefa na obtenção enquanto a wave 1 pode estar gravando:
// pa_tag só recebe o índice depois das tabelas e de pa_tarefa (cerca de wavefront; a LDS serve cada wave em ordem), e um
// valor velho de qualquer um dos dois nunca casa com a entrada nova (índices e tarefas da lista são distintos); sem a
// marca na obtenção (cal_antec 2), a wave 1 confere a própria marca na espera.
__shared__ uint32_t pa_prox_w1;
__shared__ uint64_t cal_tp, cal_tpre, cal_tpf, cal_tinv;  // tpf/tinv: B-MOE FASES (fim do poll e do acquire)
// B-GDN: entrada fundida pendente (índice no programa + 1) que esta CTA executa logo depois da que acabou de publicar.
__shared__ uint32_t cal_fundida;
// LEQUE-LARGO: linha do contador de grupo da entrada corrente (n + contador + 1; 0 = nenhum), calculada na obtenção. A
// publicação não relê o programa nem o descritor global: um load ali obrigaria um s_waitcnt vmcnt(0) que esperaria
// também a store da bandeira antes do atômico.
__shared__ uint32_t cal_contador;
// LACO-DIRETO bit 1 (docs/entregas/porte-gfx950-relatorios/LACO-DIRETO.md): corpos do MoE (CORPOS 40..59) chamados do
// laço do programa estático, sem executar(). A lane 64 resolve no poll (tabela de parâmetros da LDS da tarefa) o CORPO
// e zera o latch; no ponto de chamada, mk_ld_moe faz a seleção de executar_moe_composto_direto pelo MESMO texto
// (moe_despacho_corpos.inc: W8A16 ou W4A16 pela forma). Mesma escolha: em executar() nenhum teste anterior ao do MoE
// aceita CORPO 40..59 (X15 3/5/6/11, HC 1/2, densa 4, conv 6; o laço só manda a faixa QSA 20..39 a
// qsa_composto::executar). Latch: p3r_e (uma tarefa por vez na CTA).
struct LdMoe { uint64_t corpo; uint32_t cls; };
__shared__ LdMoe ld_moe;
// Bits 4/16/32 (exigem o 1): outras classes que executar() despacha por CORPO e opcode, com a mesma escolha. cls >= 2 diz
// o corpo; nenhum estado além da tarefa (o corpo é o de sempre, chamado do laço).
//   4 HC (PROF-TAREFA bit 2 em executar: fatia/soma GSU CORPO 2, up+mix CORPO 2, combine+norma CORPO 1; os que a
//     B-CORPO não pega, p.ex. o Stream-K do B4);
//   (o bit 8, GDN X15, saiu: no programa estático a GDN do target roda no segmento e os drafts não têm GDN; sem
//   efeito medido, D-MI350-9);
//   16 PLE (switch por CORPO de executar: 13/16/17/19; 14/15/18 por implementado_ple -> executar_ple).
inline constexpr uint32_t LD_MOE=1, LD_HC_GSU=2, LD_HC_UPMIX=3, LD_HC_COMB=4, LD_PLE_SNAP=9, LD_PLE_BF16=10, LD_PLE_GEMM=11, LD_PLE_CONV=12, LD_PLE=13,
    LD_SAIDA=14, LD_HC_MIX=15, LD_PLE_NORMA=16;  // bit 32: saída (cabeça, argmax, poda, FC/norma/ids do draft; CORPOS 60..69, executar_saida_composta)
// FRENTE-B bit 64 (só gfx942: lá a GDN do target não roda em segmento): os corpos GDN que executar() escolhe por CORPO,
// opcode, contagem de acessos e ENTRADA_ISOLADA, na MESMA ordem de executar(): CORPO 4 e 6 pelo despacho geral do
// PROF-TAREFA bit 32 (antes de tudo); depois, para 9/10/11/12, os testes FATIAS-P3, G2, T4, rápido e o switch por
// CORPO. Antes deles executar() só desvia FIM (DRAFT-ATT) e GDN_RECONSTRUIR, que o resolvedor não aceita. Tudo o que
// esses testes leem é descritor (imutável no lançamento), por isso a decisão sai na janela do poll. 0 = executar().
inline constexpr uint32_t LD_GDN_DENSA=17, LD_GDN_CONV_PREP=20,
    LD_GDN_CONV_R73=21, LD_GDN_CONV_POOL=22, LD_GDN_FATIA=23, LD_GDN_GATE_P3=24, LD_GDN_G2=25, LD_GDN_T4=26,
    LD_GDN_RAPIDO=27, LD_GDN_PUB_G2=28, LD_GDN_PUB_R73=29, LD_GDN_PUB=30, LD_GDN_COPIAR=31, LD_GDN_T1=32,
    LD_GDN_REC_CONV=33, LD_GDN_REC_COLUNAS=34, LD_GDN_REC_PORTA=35;  // PORTE-395 INTEG: gdn_recorrencia_w8a16.h
static_assert(LD_GDN_REC_COLUNAS==LD_GDN_REC_CONV-GDN_REC_CONV+GDN_REC_COLUNAS &&
              LD_GDN_REC_PORTA==LD_GDN_REC_CONV-GDN_REC_CONV+GDN_REC_PORTA,"classes in gdn_rec_forma order");
// Classe GDN da tarefa (CORPO 3..12, opcode fora de FIM/GDN_RECONSTRUIR), espelho da cadeia de executar().
// @param c configuração; @param t tarefa; @param corpo CORPO já lido; @param o opcode
// @return LD_GDN_* ou 0 (a tarefa segue por executar())
__device__ inline uint32_t ld_gdn_classe(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo,uint32_t o) {
    // PORTE-395 INTEG: a recorrência da F3-GDN antes das formas dos CORPOS 6/9/11 (mesma ordem de executar()).
    if (corpo==6 || corpo==9 || corpo==11)
        if (const uint32_t rec=gdn_rec_forma(c,t)) return LD_GDN_REC_CONV-GDN_REC_CONV+rec;
    if (corpo==4) return LD_GDN_DENSA;
    if (corpo==6) {
        const uint64_t iso=parametro(c,t,Parametro::ENTRADA_ISOLADA);
        if (iso>=2) return LD_GDN_CONV_PREP;
        return iso==1 ? LD_GDN_CONV_R73 : LD_GDN_CONV_POOL;
    }
    const uint32_t na=t.acessos_quantidade;
    if (o==uint32_t(Opcode::GDN_ATUALIZAR) && na==FATIA_ACESSOS && corpo==9 &&
        parametro(c,t,Parametro::ENTRADA_ISOLADA)==FATIA_ENTRADA) return LD_GDN_FATIA;
    if (o==uint32_t(Opcode::GDN_GATE) && na==GATE_P3_ACESSOS && corpo==11) return LD_GDN_GATE_P3;
    if (o==uint32_t(Opcode::GDN_ATUALIZAR) && na==G2_ACESSOS && corpo==9) return LD_GDN_G2;
    if (o==uint32_t(Opcode::GDN_ATUALIZAR) && na==11 && corpo==9) return LD_GDN_T4;
    if (o==uint32_t(Opcode::GDN_ATUALIZAR) && corpo==9 && gdn_atualizar_rapido_forma(c,t)) return LD_GDN_RAPIDO;
    if (corpo==10) {
        const uint64_t iso=parametro(c,t,Parametro::ENTRADA_ISOLADA);
        return iso==2 ? LD_GDN_PUB_G2 : iso==1 ? LD_GDN_PUB_R73 : LD_GDN_PUB;
    }
    if (corpo==12) return LD_GDN_COPIAR;
    if (corpo==9 && na==15) return LD_GDN_T1;
    return 0;
}
__device__ inline void ld_moe_resolver(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t corpo=MK_PT_CORPO(c,t);
    uint32_t cls=0;
    if (corpo>=40 && corpo<=59) {
        // FRENTE-B: executar_moe_composto_direto não tem a 2ª defesa por M/CORPO do gfx950 (cada forma confere o
        // próprio contrato em validar_moe_composto); em executar() todo CORPO 40..59 chega a ele. Mesma escolha.
        ld_moe.corpo=corpo; cls=1;
        for (uint32_t i=0;i<16;++i) p3r_e.erro[i]=0;
        p3r_e.status=0;
    }
    else {
        const uint32_t o=t.opcode;
        if (!cls) {
            if (corpo==2 && (o==uint32_t(Opcode::GEMM_PARCIAL) || o==uint32_t(Opcode::SOMAR_PARCIAIS))) cls=LD_HC_GSU;
            if (corpo==2 && o==uint32_t(Opcode::HC_MISTURAR)) cls=LD_HC_UPMIX;
            if (corpo==1 && o==uint32_t(Opcode::HC_INJETAR)) cls=LD_HC_COMB;
        }
        // Antes do switch por CORPO, executar() só desvia estes CORPOS por FIM (DRAFT-ATT) e GDN_RECONSTRUIR.
        if (!cls && corpo>=13 && corpo<=19 && o!=uint32_t(Opcode::FIM) && o!=uint32_t(Opcode::GDN_RECONSTRUIR)) {
            if (corpo==13) cls=LD_PLE_SNAP;
            else if (corpo==16) cls=LD_PLE_BF16;
            else if (corpo==17) cls=LD_PLE_GEMM;
            else if (corpo==19) cls=LD_PLE_CONV;
            else if ((corpo==14 || corpo==15 || corpo==18) && implementado_ple(static_cast<Opcode>(o))) cls=LD_PLE;
        }
        // CORPOS 60..69: em executar(), antes do case SAIDA do switch por faixa só o FIM (DRAFT-ATT) desvia; todos os
        // CORPOS 60..69 têm case em executar_saida_composta (devolve true).
        if (!cls && corpo>=60 && corpo<=69 && o!=uint32_t(Opcode::FIM)) { cls=LD_SAIDA; ld_moe.corpo=corpo; }
        // FRENTE-B bit 64: GDN do gfx942 (ld_gdn_classe).
        if (!cls && corpo>=3 && corpo<=12 && o!=uint32_t(Opcode::FIM) && o!=uint32_t(Opcode::GDN_RECONSTRUIR))
            cls=ld_gdn_classe(c,t,corpo,o);
    }
    ld_moe.cls=cls;
}
// WAVE1-TABELAS (MI300-R17, planos/PLANO-WAVE1-ARESTA.md, desenho D-A; padrão de produção desde a INTEG final da R17):
// os resolvedores da lane 64 (hcb_resolver e ld_moe_resolver com ld_gdn_classe) sobre as tabelas que a
// wave 1 acabou de montar na mesma espera. Os resolvedores de antes recomeçam a cadeia (c.tarefas -> TarefaGPU ->
// acessos -> vínculos, flat, recarregada depois de cada gravação na LDS: 4 a 7 idas em série). Aqui: a linha da
// TarefaGPU (128 B, por ponteiro global) e os campos de c numa ida, endereço/início/buffer de cada acesso k < mk_ptr_n da tabela dos PONTEIROS (as mesmas expressões:
// vinculos[acessos[ai+k].buffer].endereco, inicio(acessos[ai+k]), acessos[ai+k].buffer), parâmetros da tabela da LDS
// (a consulta de parametro() com &t == mk_par_tarefa) e todas as gravações na LDS no fim. Acesso k >= mk_ptr_n (os
// índices que o texto de antes lê mesmo fora da forma): a mesma cadeia global de antes. Mesmos valores campo a campo,
// então hcb/ld_moe/p3r_e iguais: só muda de onde vem o endereço, não o dado. Chamado só com as tabelas da
// tarefa corrente (w1t::valida); senão os resolvedores de antes.
namespace w1t {
namespace pl=::megakernel::parametros_lds;
namespace pt=::megakernel::ponteiros_lds;
typedef const __attribute__((address_space(1))) AcessoGPU* GA;
typedef const __attribute__((address_space(1))) VinculoGPU* GV;
// Fonte dos resolvedores: linha da TarefaGPU em registradores, tabelas da LDS e os campos de c.
struct Fonte {
    TarefaGPU t;
    uint64_t presente;
    uint32_t n;              // mk_ptr_n (> 0)
    GA acessos;              // c.acessos + t.acessos_inicio
    GV vinculos;             // c.vinculos
    const uint64_t* experts; // c.enderecos_experts
    // parametro(c,t,id) com &t == mk_par_tarefa (padrão 0)
    __device__ uint64_t par(Parametro id) const {
        return pl::consultar(::megakernel::operadores::mk_par_valor,presente,uint32_t(id),0);
    }
    // c.vinculos[a[k].buffer].endereco
    __device__ uint64_t vb(uint32_t k) const { return k<n ? pt::mk_ptr_e[k] : vinculos[acessos[k].buffer].endereco; }
    // inicio(a[k])
    __device__ uint64_t ini(uint32_t k) const {
        return k<n ? pt::mk_ptr_i[k] : uint64_t(acessos[k].inicio_lo)|(uint64_t(acessos[k].inicio_hi)<<32);
    }
    // a[k].buffer
    __device__ uint32_t buf(uint32_t k) const { return k<n ? pt::mk_ptr_b[k] : acessos[k].buffer; }
    // pt::base(t,k) / pt::inicio(t,k): slots da linha do descritor
    __device__ uint64_t base(uint32_t k) const { return uint64_t(t.reservados[4*k])|(uint64_t(t.reservados[4*k+1])<<32); }
    __device__ uint64_t inicio_slot(uint32_t k) const {
        return uint64_t(t.reservados[4*k+2])|(uint64_t(t.reservados[4*k+3])<<32);
    }
};
// As tabelas da LDS são as da tarefa corrente? mk_ptr_t é &c.tarefas[tarefa] (gravado nesta espera por pa_copiar,
// pj_preencher ou ponteiros_lds::preencher) e mk_par_tarefa é o mesmo endereço quando a tabela de parâmetros vale.
__device__ __forceinline__ bool valida() {
    return pt::mk_ptr_n!=0 && pt::mk_ptr_t && ::megakernel::operadores::mk_par_tarefa==pt::mk_ptr_t;
}
// ld_gdn_classe sobre a Fonte (gdn_rec_forma em linha, mesmas expressões).
__device__ __forceinline__ uint32_t gdn_classe(const Fonte& f,uint64_t corpo,uint32_t o) {
    const TarefaGPU& t=f.t;
    // PORTE-395 INTEG: recorrência da F3-GDN (gdn_rec_forma em linha, mesmas expressões), antes das formas dos CORPOS
    // 6/9/11.
    if ((corpo==6 || corpo==9 || corpo==11) && f.par(Parametro::ENTRADA_ISOLADA)==GDN_REC_ENTRADA) {
        const uint32_t na=t.acessos_quantidade;
        if (corpo==6 && o==uint32_t(Opcode::CONVOLUCAO) && na==GDN_REC_CONV_ACESSOS) return LD_GDN_REC_CONV;
        if (corpo==9 && o==uint32_t(Opcode::GDN_ATUALIZAR) && na==GDN_REC_COLUNAS_ACESSOS) return LD_GDN_REC_COLUNAS;
        if (corpo==11 && o==uint32_t(Opcode::GDN_GATE) && na==3u+uint32_t(f.par(Parametro::TAMANHO)))
            return LD_GDN_REC_PORTA;
    }
    // PORTE-395 INTEG: todo CORPO 4 é LD_GDN_DENSA; o corpo escolhe a densa W8A16 (3+M acessos ou a forma por vagas,
    // LOTE-PESOS-P2) ou a BF16 pela forma.
    if (corpo==4) {
        return LD_GDN_DENSA;
    }
    if (corpo==12) return LD_GDN_COPIAR;
    return 0;
}
// Lane 64: os resolvedores (HC e LACO-DIRETO, e o B-ATIV) com a Fonte; as gravações na LDS no fim, na ordem de antes.
__device__ __forceinline__ void resolver(const ConfigRuntime& c,uint32_t modo) {
    Fonte f;
    {
        // ida única: linha da TarefaGPU (8 cargas globais de 16 B) e campos de c, em voo juntos e esperados de uma vez
        // (o asm prende todos antes do primeiro desvio; sem ele o compilador afunda cada campo para o ramo que o usa,
        // uma espera por ramo)
        typedef const __attribute__((address_space(1))) uint4* G4;
        const G4 g=(G4)pt::mk_ptr_t;
        uint4 w[8];
        #pragma unroll
        for (uint32_t k=0;k<8;++k) w[k]=g[k];
        const AcessoGPU* const ac=c.acessos; const VinculoGPU* const vi=c.vinculos; const uint64_t* const ex=c.enderecos_experts;
        #pragma unroll
        for (uint32_t k=0;k<8;++k) asm volatile("" :: "v"(w[k].x),"v"(w[k].y),"v"(w[k].z),"v"(w[k].w));
        asm volatile("" :: "v"(ac),"v"(vi),"v"(ex));
        static_assert(sizeof(TarefaGPU)==sizeof(w),"TarefaGPU = 8 x 16 B");
        __builtin_memcpy(&f.t,w,sizeof(w));
        f.experts=ex;
        f.acessos=(GA)(ac+f.t.acessos_inicio); f.vinculos=(GV)vi;
        f.presente=::megakernel::operadores::mk_par_presente; f.n=pt::mk_ptr_n;
    }
    const uint64_t corpo=f.par(Parametro::CORPO);
    uint32_t cls=0; bool moe=false;
    if (corpo>=40 && corpo<=59) {
        cls=1; moe=true;
    }
    else {
        const uint32_t o=f.t.opcode;
        if (corpo==2 && (o==uint32_t(Opcode::GEMM_PARCIAL) || o==uint32_t(Opcode::SOMAR_PARCIAIS))) cls=LD_HC_GSU;
        if (corpo==2 && o==uint32_t(Opcode::HC_MISTURAR)) cls=LD_HC_UPMIX;
        if (corpo==1 && o==uint32_t(Opcode::HC_INJETAR)) cls=LD_HC_COMB;
        if (!cls && corpo>=13 && corpo<=19 && o!=uint32_t(Opcode::FIM) && o!=uint32_t(Opcode::GDN_RECONSTRUIR)) {
            if (corpo==13) cls=LD_PLE_SNAP;
            else if (corpo==16) cls=LD_PLE_BF16;
            else if (corpo==17) cls=LD_PLE_GEMM;
            else if (corpo==19) cls=LD_PLE_CONV;
            else if ((corpo==14 || corpo==15 || corpo==18) && implementado_ple(static_cast<Opcode>(o))) cls=LD_PLE;
        }
        if (!cls && corpo>=60 && corpo<=69 && o!=uint32_t(Opcode::FIM)) cls=LD_SAIDA;
        if (!cls && corpo>=3 && corpo<=12 && o!=uint32_t(Opcode::FIM) && o!=uint32_t(Opcode::GDN_RECONSTRUIR))
            cls=gdn_classe(f,corpo,o);
    }
    (void)modo;
    if (moe) {
        ld_moe.corpo=corpo;
        for (uint32_t i=0;i<16;++i) p3r_e.erro[i]=0;
        p3r_e.status=0;
    } else if (cls==LD_SAIDA) ld_moe.corpo=corpo;
    ld_moe.cls=cls;
}
}  // namespace w1t
// Thread 0, uma vez por lançamento (fora do PROLOGO-ENXUTO; o descritor de produção já foi conferido na entrada).
__device__ inline void calib_iniciar(const ConfigRuntime& c) {
    cal_dl=mk_calibracao_global;  // thread 0, antes do laço (a barreira do topo do laço publica a cópia)
    pa_tag=PA_INVALIDO; cal_antec=0;  // LDS não sobrevive ao lançamento: nenhuma cópia vale antes da 1ª preparação
    const auto& d=mk_calibracao_global;
    cal_feito=!(d.ativo && d.n && d.reps);
    cal_i=blockIdx.x; cal_iter=0; cal_estado=1; cal_bar=0; cal_fim=0;
    // Produção: uma repetição, sem segmentos, modo CADEIA.
    if (!cal_feito && (d.reps!=1 || d.nsegmentos || !(d.modo&calibracao::MODO_CADEIA))) {
        falhar(c,ErroRuntime::DESCRITOR_INVALIDO); cal_feito=1; }
    // O memo só muda no fim do lançamento (bloco 0, depois da barreira final): todas as CTAs leem o mesmo valor aqui.
    cal_memo=(!cal_feito && (d.modo&calibracao::MODO_VALIDA_MEMO)) ? (valida_lote_memo_valido() ? 2u : 1u) : 0u;
    cal_fundida=0;
    cal_contador=0;
    ld_moe.cls=0;  // LACO-DIRETO: só o poll do modo cadeia arma o caminho direto
    b_l1_local=0;  // B-L1: só uma entrada local da cadeia com o bit 128 liga (calib_obter_cadeia)
    if (!cal_feito) {
        // B-EXP: programa do HOST para exatamente este grid (a residência já foi provada; ordem topológica comum).
        if (d.grid_programa!=gridDim.x || !d.programa || !d.prog_off || !d.bandeiras) {
            falhar(c,ErroRuntime::DESCRITOR_INVALIDO); cal_feito=1; return; }
        const uint32_t* off=reinterpret_cast<const uint32_t*>(d.prog_off);
        cal_i=off[blockIdx.x]; cal_fim=off[blockIdx.x+1];
        if (cal_fim<cal_i || cal_fim>d.n) { falhar(c,ErroRuntime::DESCRITOR_INVALIDO); cal_feito=1; }
    }
}
// PROLOGO-ENXUTO (gfx950, D-MI350-12; docs/entregas/porte-gfx950-relatorios/PROLOGO-ENXUTO.md). No forward de produção
// com o memo da VALIDA-LOTE já válido (todo lançamento depois do 1º da captura), o prólogo do persistente é só isto:
// a thread 0 copia o descritor (1 ida) e lê, juntas, os limites da própria lista e a época do memo (1 ida); depois lê o
// latch e chega em residentes (1 ida, juntas) e espera o grid inteiro (pe_residencia, RESIDENCIA-ENXUTA); daí entra na
// lista. Ficam no caminho de cada lançamento, em forma reduzida:
//  - latch DEF-A3 na entrada: lido relaxed junto com a chegada (pe_residencia); armado => latch_entrar e o lançamento
//    inteiro sai pulado (ERRO_LATCH_ANTERIOR), como fora do PROLOGO-ENXUTO;
//  - residência do grid antes da 1ª entrada (pe_residencia): uma chegada relaxed em residentes e espera com o prazo
//    da barreira; prazo vencido => TIMEOUT_RESIDENCIA sem nenhuma entrada executada (relançável). O HOST confere erro,
//    concluidas == ntarefas e visitas == 2 em todas as tarefas (cada tarefa executada uma vez).
// Saem do caminho de cada lançamento, com a garantia passada para fora do kernel:
//  - valida_lote_entrada (memo válido: só a ida do memo) e a barreira de grid que ela pede: o memo é construído e
//    conferido pelo caminho de antes no 1º lançamento (captura) e não muda depois (FORA-2: descritores fixos);
//  - VALIDA-VIVA2 (calib_valida_cedo, parte viva de GDN_RECONSTRUIR: slot e cursor do histórico do serving): as
//    entradas ENTRADA_VIVA_CEDO seguem sem a parte viva (cal_cedo); os valores vêm do HOST do serving, e a consistência
//    fica no A/B por bits (2 regras) e no serving real com tokens conferidos (D-MI350-12);
//  - cauda: barreira final e as 3 publicações release do bloco 0 (cabeca/cauda/publicadas) saem; cada CTA soma
//    concluidas (relaxed) e retorna; o fim do kernel publica tudo ao HOST.
// O descritor não está no estado esperado (outro modo, memo por construir, lista incoerente): 0 = entrada completa
// (latch, validação em lote, calib_iniciar), com todas as recusas dela. Uniforme no grid (o memo só muda no fim de um lançamento, pelo bloco 0).
__shared__ uint32_t pe_ativo;
/**
 * PROLOGO-ENXUTO: decide o prólogo enxuto e monta o estado da lista desta CTA (thread 0).
 *
 * @param c configuração do runtime
 * @return uint32_t 1 = prólogo enxuto (estado da 1ª entrada pronto; falta pe_residencia); 0 = entrada completa
 * @llmdoc Só leituras (descritor, limites da lista, época do memo) e LDS; nada é publicado aqui.
 */
__device__ inline uint32_t pe_iniciar(const ConfigRuntime& c) {
    const calibracao::DestinoCalib d=mk_calibracao_global;  // ida 1 (escrito pelo grafo antes do lançamento)
    constexpr uint32_t MODOS=calibracao::MODO_CADEIA|calibracao::MODO_CADEIA_PRODUCAO|calibracao::MODO_VALIDA_MEMO;
    if (!d.ativo || !d.n || d.reps!=1 || d.nsegmentos || (d.modo&MODOS)!=MODOS || d.grid_programa!=gridDim.x
        || !d.programa || !d.prog_off || !d.bandeiras || !d.carga || !uint32_t(d.carga_bytes)) return 0u;
    const uint32_t* off=reinterpret_cast<const uint32_t*>(d.prog_off);
    const uint32_t a=off[blockIdx.x], z=off[blockIdx.x+1];  // ida 2: as três cargas juntas
    const uint32_t m0=__hip_atomic_load(reinterpret_cast<const uint32_t*>(d.carga),__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
    if (m0!=uint32_t(d.carga_bytes) || z<a || z>d.n) return 0u;
    cal_dl=d;
    pa_tag=PA_INVALIDO; cal_antec=0;
    pa_prox_w1=PA_INVALIDO;  // 1ª volta: a wave 1 não prepara no topo (a 1ª entrada é da obtenção)
    // O estado de calib_iniciar + calib_obter_cadeia (produção, memo válido) na entrada da 1ª entrada da lista.
    cal_feito=0; cal_iter=0; cal_bar=0;
    cal_i=a; cal_fim=z; cal_estado=2; cal_memo=2u;
    cal_vv_recusa=0;
    cal_fundida=0;
    cal_contador=0;
    ld_moe.cls=0;
    b_l1_local=0;
    concluidas=0;
    return 1u;
}
/**
 * PRAZO-RESIDENCIA-CURTO (timeout-r3): declara ao compilador, no caminho da recusa de pe_residencia, os registradores
 * que a versão de produção de pe_residencia destruía e a versão com o prazo curto deixou de usar.
 *
 * @return void
 * @llmdoc O persistente chama pe_residencia fora de linha e, pelo IPRA, aloca os próprios registradores em volta da
 *   chamada conforme o conjunto que ela destrói. Com o conjunto menor, o persistente trocava s20 por s17 e o ISA dele
 *   mudava. Declarar s16–s18 e v9 (todos caller-saved, sem custo de salvamento) devolve o mesmo conjunto da produção
 *   (s0–s19, v0–v3, v5–v9, v11, com a cópia do FP em s19), e o persistente sai idêntico. Não gera instrução: é um asm
 *   vazio, e fica no ramo frio da recusa.
 */
__device__ inline void reservar_registradores_producao() {
    asm volatile("" ::: "s16","s17","s18","v9");
}
// RESIDENCIA-ENXUTA (correção 24b): bit de recusa no contador de chegadas (ControleGPU::residentes). Cada CTA soma 1
// uma vez (gridDim.x muito abaixo de 2^31), então o contador nunca chega a este bit somando. O mesmo bit marca a
// recusa no contador da barreira do programa (DestinoCalib::barreira, pl_barreira_inicial), que soma no máximo
// 2·gridDim.x por lançamento.
constexpr uint32_t RESIDENCIA_RECUSADA=0x80000000u;
// PRAZO-RESIDENCIA-CURTO (frente timeout-r2, refeita na timeout-r3): prazo da 1ª tentativa de residência, em voltas
// de 4 µs (12500 = 50 ms). Nos stderr das capturas >= 595 a espera de residência no decode é bimodal: nenhum passo sem
// relançamento passa de ~36 ms de excesso de GPU, e os TIMEOUT_RESIDENCIA vencem os 400 ms inteiros e o relançamento
// entra em seguida. Esperar além de 50 ms não trouxe as CTAs que faltavam em nenhum caso medido.
constexpr uint32_t VOLTAS_RESIDENCIA_CURTA=12500u;
// 1 = o último lançamento deste módulo que esperou residência venceu o prazo: o seguinte (o relançamento) espera o
// prazo inteiro (limite_espera), como antes; volta a 0 quando um lançamento fecha a residência. Só regula o prazo:
// nenhum dado de tarefa depende dele.
__device__ uint32_t mk_residencia_prazo_pleno;
/**
 * Valor de uma lane como uniforme (readfirstlane), para pe_residencia decidir por desvios escalares.
 *
 * @param v valor lido pela thread 0
 * @return uint32_t o mesmo valor, em registrador escalar
 * @llmdoc pe_residencia só roda na thread 0 de cada CTA (uma lane ativa), então o readfirstlane devolve exatamente o
 *   valor lido. Sem ele o compilador trata os valores carregados como divergentes e gera máscaras de exec em cada
 *   desvio; com ele o corpo fica menor, e a marca de prazo cabe no espaço que pe_residencia já ocupava (nenhum
 *   símbolo depois dela muda de endereço nem de preenchimento).
 */
__device__ inline uint32_t uniforme(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
/**
 * RESIDENCIA-ENXUTA (correção 24b), thread 0 de cada CTA, só no PROLOGO-ENXUTO e antes da 1ª entrada da lista: latch
 * DEF-A3 da entrada e chegada com prazo no contador de residentes do lançamento.
 *
 * @param c configuração do runtime (controle do frame zerado pelo grafo antes do lançamento)
 * @return bool true = o grid inteiro está residente e o latch estava limpo: a CTA segue para a lista; false = a CTA
 *   não executa entrada nenhuma (latch armado por lançamento anterior: ERRO_LATCH_ANTERIOR; prazo vencido:
 *   TIMEOUT_RESIDENCIA; lançamento já recusado por outra CTA)
 * @llmdoc Sem isto, no PROLOGO-ENXUTO cada CTA entrava na lista assim que o hardware a despachava: com parte do grid
 *   fora da GPU (WDDM segurando CTAs do dispatch), as residentes concluíam tarefas não repetíveis e depois paravam
 *   nos pais das ausentes até o prazo (TIMEOUT_FILA), e o relançamento era recusado. Agora nenhuma CTA executa
 *   entrada antes de o contador chegar exatamente a gridDim.x, então TIMEOUT_RESIDENCIA sai sempre com zero tarefas
 *   concluídas (relancamento_seguro aceita). A recusa é linearizável no próprio contador: quem vence o prazo troca
 *   (CAS) o último valor visto v < grid por v | RESIDENCIA_RECUSADA; depois disso o contador nunca vale gridDim.x, e
 *   uma CTA que chega tarde vê o bit no retorno do fetch_add e sai sem agir pelo latch. Quem recusa publica em
 *   reservado as chegadas vistas (v), que o HOST relata como grid − v CTAs sem entrada. A leitura do latch vai junto
 *   com a chegada (relaxed, uma espera só): antes de o contador fechar nenhuma entrada deste lançamento executou,
 *   então o latch lido é o dos lançamentos anteriores, igual em todas as CTAs; com ele armado o lançamento inteiro
 *   sai pulado (como fora do PROLOGO-ENXUTO) e o LOTE-TF pode relançar desde o falho. Fora de linha para não mudar a
 *   alocação de registradores do laço. Mesmo backoff da barreira do programa. Prazo (PRAZO-RESIDENCIA-CURTO):
 *   min(limite_espera, VOLTAS_RESIDENCIA_CURTA) na 1ª tentativa e limite_espera inteiro depois de um TIMEOUT_RESIDENCIA
 *   deste módulo (mk_residencia_prazo_pleno), até um lançamento fechar a residência. A marca só é lida pelas CTAs que
 *   vão esperar (a última a chegar não lê nada novo) e só é escrita uma vez, depois da espera, quando o resultado
 *   (recusa = 1, fechamento = 0) difere dela; ela não muda o que roda depois da residência, então os bits são os do
 *   relançamento de hoje. Os valores lidos passam por uniforme() (só a thread 0 chama) e a recusa declara os
 *   registradores da produção (reservar_registradores_producao): o corpo cabe no espaço de antes e o conjunto destruído
 *   é o mesmo, então nenhum outro símbolo da hsaco muda (operadores::executar_decode e persistente idênticos).
 */
__device__ __noinline__ bool pe_residencia(const ConfigRuntime& c) {
    uint32_t* const chegadas=&c.controle->residentes;
    const uint32_t latch_erro=uniforme(__hip_atomic_load(&MK_LATCH_GPU.erro,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT));
    const uint32_t antes=uniforme(__hip_atomic_fetch_add(chegadas,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT));
    if (antes&RESIDENCIA_RECUSADA) return false;
    if (latch_erro) { (void)latch_entrar(&c.controle->erro,c.ntarefas); return false; }
    if (antes+1u!=gridDim.x) {
        const uint32_t pleno=uniforme(ler_relaxado(&mk_residencia_prazo_pleno)), limite=uniforme(c.limite_espera);
        const uint32_t voltas=(pleno || limite<VOLTAS_RESIDENCIA_CURTA) ? limite : VOLTAS_RESIDENCIA_CURTA;
        const uint64_t prazo=uint64_t(voltas)*TICKS_POR_VOLTA_CLASSICA, inicio=wall_clock64();
        uint32_t vistas, recusou=0u;
        for (uint32_t volta=0;;++volta) {
            vistas=uniforme(ler_relaxado(chegadas));
            if (vistas==gridDim.x) break;
            if (vistas&RESIDENCIA_RECUSADA) return false;
            if (uint64_t(wall_clock64())-inicio>=prazo) {
                if (__hip_atomic_compare_exchange_strong(chegadas,&vistas,vistas|RESIDENCIA_RECUSADA,__ATOMIC_RELAXED,
                                                         __ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)) {
                    recusou=1u;
                    break;
                }
                continue;  // o contador mudou (chegada ou recusa de outra CTA): reavalia sem pausa
            }
            pausa_volta(volta);
        }
        // Uma escrita só, depois da espera: recusa arma a marca, fechamento depois de uma recusa a desarma.
        if (recusou!=pleno) guardar_relaxado(&mk_residencia_prazo_pleno,recusou);
        if (recusou) {
            reservar_registradores_producao();
            publicar(&c.controle->reservado,vistas);
            falhar(c,ErroRuntime::TIMEOUT_RESIDENCIA);
            return false;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    return true;
}
/**
 * Barreira inicial do prólogo completo com recusa linearizável (thread 0 de cada CTA, antes da 1ª entrada da lista).
 *
 * @param c configuração do runtime (controle do frame zerado e descritor com barreira 0, copiados pelo grafo antes do
 *   lançamento)
 * @return bool true = as gridDim.x CTAs chegaram sem recusa: a CTA segue para a lista; false = a CTA não executa
 *   entrada nenhuma (cal_feito = 1): prazo vencido e recusa publicada por esta CTA (TIMEOUT_RESIDENCIA), recusa de
 *   outra CTA vista no contador ou erro do lançamento visto na espera
 * @llmdoc Guarda de residência do 1º lançamento de cada captura (memo da VALIDA-LOTE por construir), fora do
 *   PROLOGO-ENXUTO. Uma barreira com prazo que só falhasse por TIMEOUT_FILA deixaria o contador fechar na mesma janela
 *   do prazo vencido, e a CTA que saísse por contador cheio não conferiria prazo nem veria o erro antes da 1ª entrada.
 *   Por isso a recusa é feita no próprio contador (DestinoCalib::barreira), como pe_residencia faz em residentes: quem
 *   vence o prazo troca (CAS) o último valor visto v < gridDim.x por v | RESIDENCIA_RECUSADA; depois disso o contador
 *   nunca vale gridDim.x sem o bit, e quem chega tarde vê o bit no retorno do fetch_add. Ou a recusa vence e nenhuma
 *   CTA executa entrada, ou o contador fecha antes e nenhuma CTA recusa. Quem recusa publica em reservado as chegadas
 *   vistas (o contrato de pe_residencia: o HOST relata grid − v CTAs sem entrada) e falha com TIMEOUT_RESIDENCIA,
 *   que relancamento_seguro e recuperar_timeout_lote aceitam com zero tarefas concluídas. Erro do lançamento visto na
 *   espera (validação em lote, latch de uma CTA tardia) faz a CTA sair sem executar. Prazo de limite_espera × 4 µs,
 *   backoff de pausa_volta e acquire de agente ao passar; a chegada é relaxed (as marcas da validação em lote vêm
 *   antes, com __threadfence e __syncthreads).
 */
__device__ inline bool pl_barreira_inicial(const ConfigRuntime& c) {
    uint32_t* const chegadas=&mk_calibracao_global.barreira;
    ++cal_bar;
    const uint32_t antes=__hip_atomic_fetch_add(chegadas,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
    if (antes&RESIDENCIA_RECUSADA) { cal_feito=1; return false; }
    if (antes+1u!=gridDim.x) {
        const uint64_t prazo=uint64_t(c.limite_espera)*TICKS_POR_VOLTA_CLASSICA, inicio=wall_clock64();
        for (uint32_t volta=0;;++volta) {
            uint32_t vistas=ler_relaxado(chegadas);
            if (vistas&RESIDENCIA_RECUSADA) { cal_feito=1; return false; }
            if (vistas>=gridDim.x) break;
            if (ler_relaxado(&c.controle->erro)) { cal_feito=1; return false; }
            if (uint64_t(wall_clock64())-inicio>=prazo) {
                if (__hip_atomic_compare_exchange_strong(chegadas,&vistas,vistas|RESIDENCIA_RECUSADA,__ATOMIC_RELAXED,
                                                         __ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)) {
                    publicar(&c.controle->reservado,vistas);
                    falhar(c,ErroRuntime::TIMEOUT_RESIDENCIA);
                    cal_feito=1; return false;
                }
                continue;  // o contador mudou (chegada ou recusa de outra CTA): reavalia sem pausa
            }
            pausa_volta(volta);
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    return true;
}
/**
 * Thread 0, modo CADEIA (B-EXP): próxima entrada do programa desta CTA. Sequência: barreira inicial → entradas da
 * lista → barreira final.
 *
 * @param c configuração do runtime
 * @return uint32_t 1 = entrada (estado em LDS); 3 = passada da parte viva (VALIDA-VIVA2); 0 = fim do programa ou erro
 * @llmdoc Fora do PROLOGO-ENXUTO a barreira inicial é
 *   pl_barreira_inicial e a final é "o último a chegar publica": cada CTA soma as próprias tarefas e chega por
 *   fetch_add acq_rel; a que recebe alvo − 1 (alvo = gridDim.x × barreiras do lançamento) vê tudo o que as outras
 *   publicaram antes de chegar, confere o erro e publica cabeca, cauda, publicadas e o memo; as demais saem sem
 *   esperar. Sem espera não há prazo nem TIMEOUT_FILA nessa barreira: uma CTA atrasada depois da barreira inicial
 *   apenas atrasa o fim do kernel. O PROLOGO-ENXUTO (pe_ativo) não passa por nenhuma das duas barreiras.
 */
__device__ inline uint32_t calib_obter_cadeia(const ConfigRuntime& c) {
    auto& d=MK_CAL_D;  // sem RMW em d aqui (as barreiras de grid usam o global mk_calibracao_global.barreira)
    const uint32_t* off=reinterpret_cast<const uint32_t*>(d.prog_off);
    for (;;) {
        if (cal_feito) { b_l1_local=0; return 0; }
        if (cal_estado==1) {  // início do lançamento: barreira inicial e começa a lista
            // VALIDA-LOTE: memo válido => nada a esperar antes da 1ª entrada (descritores já validados; bandeiras
            // zeradas pelo grafo antes do lançamento). Uniforme no grid: a barreira final conta só ela.
            if (cal_memo!=2)
                if (!pl_barreira_inicial(c)) return 0;
            // A barreira acima vem depois do prevalidar() de todas as CTAs (validação em lote).
            if (ler_relaxado(&c.controle->erro)) { cal_feito=1; return 0; }
            cal_i=off[blockIdx.x]; cal_estado=2;
            // VALIDA-VIVA2: antes da 1ª entrada desta CTA (marcas do memo visíveis: barreira acima no 1º lançamento,
            // lançamento anterior com memo válido), a passada de todas as threads sobre a própria lista (3).
            if (cal_memo) { cal_vv_recusa=0; return 3; }
            continue;
        }
        if (cal_estado==2) {
            // B-GDN: a consumidora fundida (esta CTA foi a última produtora do grupo) vem antes da próxima da lista.
            if (cal_fundida) {
                cal_entrada=cal_fundida-1; cal_fundida=0;
                cal_contador=0;  // fusão e contador não combinam (pedido_valido)
                const auto& e=reinterpret_cast<const calibracao::EntradaCadeia*>(d.programa)[cal_entrada];
                tarefa=e.tarefa; cal_idx=e.idx;
                if (cal_entrada>=d.n || !(e.reservado&calibracao::ENTRADA_FUNDIDA) || tarefa>=c.ntarefas
                    || cal_idx>=d.n || e.pais_n>calibracao::PAIS_MAXIMOS) {
                    falhar(c,ErroRuntime::DESCRITOR_INVALIDO); cal_feito=1; return 0; }
                cal_pronto=0; b_l1_local=0;
                cal_cedo=0;  // fundidas ficam fora das listas: nunca validadas cedo (produção recusa a fusão)
                cal_e=e;
                cal_pr_marca=cal_memo
                    ? __hip_atomic_load(cal_memo_ptr()+1+cal_entrada,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT) : 0u;
                return 1;
            }
            if (cal_i<cal_fim) {
                // Cargas da entrada (imutável no lançamento; cal_i < cal_fim <= n conferido em calib_iniciar) e da marca
                // antes da do latch: o compilador emite as três e uma só espera. Nada é usado antes de o latch ser
                // conferido (mesma recusa e mesmo ponto: com erro, a CTA sai sem tocar em nada).
                const calibracao::EntradaCadeia e=reinterpret_cast<const calibracao::EntradaCadeia*>(d.programa)[cal_i];
                const uint32_t pr_m=cal_memo
                    ? __hip_atomic_load(cal_memo_ptr()+1+cal_i,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT) : 0u;
                if (ler_relaxado(&c.controle->erro)) { cal_feito=1; return 0; }  // DEF-A3: nada depois do erro
                cal_entrada=cal_i++;
                cal_e=e; cal_pr_marca=pr_m;
                tarefa=e.tarefa; cal_idx=e.idx;
                if (tarefa>=c.ntarefas || cal_idx>=d.n || e.pais_n>calibracao::PAIS_MAXIMOS) {
                    falhar(c,ErroRuntime::DESCRITOR_INVALIDO); cal_feito=1; return 0; }
                // LEQUE-LARGO: contador da produtora dentro do limite (n + contadores linhas zeradas pelo HOST).
                if ((d.modo&calibracao::MODO_CADEIA_GRUPO) && (e.reservado&calibracao::ENTRADA_GRUPO)
                    && (e.reservado>>16)>=d.contadores) {
                    falhar(c,ErroRuntime::DESCRITOR_INVALIDO); cal_feito=1; return 0; }
                cal_contador=((d.modo&calibracao::MODO_CADEIA_GRUPO) && (e.reservado&calibracao::ENTRADA_GRUPO))
                             ? d.n+(e.reservado>>16)+1u : 0u;
                cal_pronto=0;
                b_l1_local=((d.modo&calibracao::MODO_CADEIA_LOCAL) && (e.reservado&calibracao::ENTRADA_LOCAL)) ? 1u : 0u;
                // Mesma condição da passada inicial (cal_memo; a lista é a mesma faixa off[b]..off[b+1]).
                cal_cedo=(cal_memo && (e.reservado&calibracao::ENTRADA_VIVA_CEDO)) ? 1u : 0u;
                return 1;
            }
            // B-L1 (bit 128): as stores locais (sc0) deixaram linhas sujas no L2 deste XCD; escrita de volta antes da
            // barreira, para os children seguintes de qualquer XCD lerem o valor final.
            // PORTE-395 F4: no gfx1151 o L2 é único e é o ponto de coerência do agente; não há buffer_wbl2 nem linha
            // de outro XCD a escrever de volta. Fica a espera das gravações (vscnt) da wave, a metade release do gfx11.
            b_l1_local=0;
            if (d.modo&calibracao::MODO_CADEIA_LOCAL)
                megakernel::rdna::esperar_tudo();
            // Soma as tarefas desta CTA e chega à barreira final; a última a chegar fecha os contadores clássicos
            // (cada tarefa executada uma vez: o HOST confere concluidas/cabeca/cauda/publicadas e visitas).
            if (concluidas) somar_relaxado(&c.controle->concluidas,concluidas);
            concluidas=0;
            // PROLOGO-ENXUTO: sem barreira final nem publicação do bloco 0; o HOST confere erro, concluidas e visitas.
            if (pe_ativo) { cal_feito=1; return 0; }
            {
                // O último a chegar publica (ver o @llmdoc da função); nenhuma CTA espera aqui.
                const uint32_t alvo=gridDim.x*(++cal_bar);
                const uint32_t antes=__hip_atomic_fetch_add(&mk_calibracao_global.barreira,1u,__ATOMIC_ACQ_REL,
                                                            __HIP_MEMORY_SCOPE_AGENT);
                if (antes+1u==alvo && !ler_relaxado(&c.controle->erro)) {
                    publicar(&c.controle->cabeca,c.ntarefas); publicar(&c.controle->cauda,c.ntarefas);
                    publicar(&c.controle->publicadas,c.ntarefas);
                    // VALIDA-LOTE: lançamento inteiro sem erro => memo válido para os próximos (época do HOST).
                    if (cal_memo==1) publicar(valida_lote_memo(),uint32_t(d.carga_bytes));
                }
            }
            cal_feito=1; return 0;
        }
        cal_feito=1; return 0;
    }
}
// VALIDA-VIVA2 (todas as threads da CTA, uma vez por lançamento, antes da 1ª entrada da CTA): parte viva das entradas
// da PRÓPRIA lista (off[b]..off[b+1], limites já conferidos em calib_iniciar) marcadas ENTRADA_VIVA_CEDO. O HOST só
// marca entradas cujos buffers lidos pela parte viva não têm nenhum acesso de escrita no lançamento (prova por entrada
// no plano), e o HOST recusa vínculo mutável sobreposto a outro: o valor lido aqui é o mesmo que a admissão antes do
// corpo leria. Mesmo validador (viva_parcial → validar_reconstrucao_gdn_vivo, CORPO 8) e mesma recusa (falhar com a
// tarefa, DESCRITOR_INVALIDO); marca do memo diferente de PRE_PARCIAL ou tarefa fora de GDN_RECONSTRUIR/CORPO 8 com
// a marca: recusa (programa incoerente com o plano). Entrada com tarefa fora de ntarefas: a obtenção recusa como antes.
// D-P3-1: muda só o momento (mais cedo, contra os mesmos valores); nenhuma tarefa da CTA executa antes desta passada.
__device__ __noinline__ void calib_valida_cedo(const ConfigRuntime& c) {
    const auto& d=mk_calibracao_global;
    const auto* prog=reinterpret_cast<const calibracao::EntradaCadeia*>(d.programa);
    const uint32_t* off=reinterpret_cast<const uint32_t*>(d.prog_off);
    const uint32_t a=off[blockIdx.x], z=off[blockIdx.x+1];
    bool ok=true;
    for (uint32_t i=a+threadIdx.x;i<z;i+=blockDim.x) {
        const auto& e=prog[i];
        if (!(e.reservado&calibracao::ENTRADA_VIVA_CEDO)) continue;
        const uint32_t t=e.tarefa;
        if (t>=c.ntarefas) continue;
        const auto& tt=c.tarefas[t];
        const uint32_t m=__hip_atomic_load(valida_lote_memo()+1+i,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        if (m!=operadores::PRE_PARCIAL || tt.opcode!=uint32_t(Opcode::GDN_RECONSTRUIR)
            || parametro(c,tt,Parametro::CORPO)!=8 || !operadores::viva_parcial(c,tt)) {
            falhar(c,ErroRuntime::DESCRITOR_INVALIDO,t); ok=false;
        }
    }
    if (!ok) cal_vv_recusa=1;
}
// Wave 1 (l = 0..63), na espera da entrada N: prepara a próxima entrada da lista (ver a declaração de pa_tag).
__device__ __forceinline__ uint32_t pa_pronto() {  // cal_pronto pela LDS (ds_read), uniforme na wave
    return __builtin_amdgcn_readfirstlane(*(volatile __attribute__((address_space(3))) uint32_t*)
                                          (__attribute__((address_space(3))) uint32_t*)&cal_pronto);
}
// INTERROMPIVEL: na espera, desiste quando o poll termina (cal_pronto). PAR-LACO (FRENTE-F): no topo do
// laço, sem interrupção (cal_pronto ali é o da entrada anterior ou o zero da obtenção, não o fim de um poll), com a
// entrada `prox` lida pela própria wave 1 antes da barreira do fim da volta anterior.
template <bool INTERROMPIVEL>
__device__ __forceinline__ void pa_preparar_em(const ConfigRuntime& c,uint32_t l,uint32_t prox) {
    namespace pl=::megakernel::parametros_lds;
    namespace pt=::megakernel::ponteiros_lds;
    namespace rd=::megakernel::rdna;
    // PORTE-395 F4 (wave32): o papel é de UMA wave (l < 32, a wave 2 do bloco), com os itens k = l e l + 32; as
    // decisões de wave (ballot, readlane, cerca de wavefront, gravação final da lane 0) continuam numa wave só.
    if (l>=rd::ONDA) return;
    const uint32_t fim=cal_fim;
    if (prox>=fim || (INTERROMPIVEL && pa_pronto())) return;
    if (l==0) pa_tag=PA_INVALIDO;
    // ida 1: campos da configuração e a tarefa da próxima entrada (programa do HOST), em voo juntos
    const auto* const gprog=global_de(reinterpret_cast<const calibracao::EntradaCadeia*>(MK_CAL_D.programa));
    const TarefaGPU* const tarefas=c.tarefas; const ParametroGPU* const parametros=c.parametros;
    const AcessoGPU* const acessos=c.acessos; const auto* const vinculos=c.vinculos;
    const uint32_t ntarefas=c.ntarefas, nbuffers=c.nbuffers;
    const uint32_t t=__builtin_amdgcn_readfirstlane(gprog[prox].tarefa);
    // uma espera só para as cargas da ida 1 (sem isto o compilador afunda as da configuração para as idas seguintes)
    asm volatile("" :: "s"(tarefas),"s"(parametros),"s"(acessos),"s"(vinculos),"s"(ntarefas),"s"(nbuffers),"s"(t));
    if (t>=ntarefas) return;
    // ida 2: faixas da TarefaGPU
    const auto* const gt=global_de(tarefas+t);
    const uint32_t ai=__builtin_amdgcn_readfirstlane(gt->acessos_inicio), aq=__builtin_amdgcn_readfirstlane(gt->acessos_quantidade);
    const uint32_t pi=__builtin_amdgcn_readfirstlane(gt->parametros_inicio), pq=__builtin_amdgcn_readfirstlane(gt->parametros_quantidade);
    if (pq>64u || (INTERROMPIVEL && pa_pronto())) return;  // lista longa: o caminho de antes (thread 0, em lotes)
    // ida 3: um parâmetro e um acesso por item (2 itens por lane, k = l + 32 s), em voo juntos
    bool dp[rd::ITENS_POR_LANE], dentro[rd::ITENS_POR_LANE], ruim[rd::ITENS_POR_LANE];
    uint32_t id[rd::ITENS_POR_LANE], vlo[rd::ITENS_POR_LANE], vhi[rd::ITENS_POR_LANE], b[rd::ITENS_POR_LANE];
    uint64_t ini[rd::ITENS_POR_LANE], e[rd::ITENS_POR_LANE];
    bool largo=false;
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) {
        const uint32_t k=l+rd::ONDA*s;
        dp[s]=k<pq; dentro[s]=k<aq && k<pt::PTR_N;
        id[s]=0xffffffffu; vlo[s]=0; vhi[s]=0; b[s]=0; ini[s]=0; e[s]=0;
        // cargas incondicionais (índice limitado ao último item da lista; desvios uniformes por lista vazia)
        // lista vazia: lê a própria TarefaGPU (128 B válidos) no lugar, sem desvio; o valor não é usado
        const uint32_t kp=k<pq ? k : (pq ? pq-1u : 0u), ka=k<aq ? (k<pt::PTR_N ? k : pt::PTR_N-1u) : (aq ? aq-1u : 0u);
        const auto* const gp=global_de(pq ? parametros+(uint64_t(pi)+kp) : reinterpret_cast<const ParametroGPU*>(tarefas+t));
        const auto* const ga=global_de(aq ? acessos+(uint64_t(ai)+ka) : reinterpret_cast<const AcessoGPU*>(tarefas+t));
        const uint32_t pid=gp->id, plo=gp->valor_lo, phi=gp->valor_hi, ab=ga->buffer, alo=ga->inicio_lo, ahi=ga->inicio_hi;
        if (dp[s]) { id[s]=pid; vlo[s]=plo; vhi[s]=phi; }
        if (dentro[s]) { b[s]=ab; ini[s]=uint64_t(alo)|(uint64_t(ahi)<<32); }
        ruim[s]=dentro[s] && b[s]>=nbuffers;
        largo|=dentro[s] && b[s]>PA_BUFFER_MAXIMO;
    }
    if (__builtin_amdgcn_ballot_w32(largo)!=0) return;  // L25: pa_ptr_b em 16 bits (ver a declaração)
    if (INTERROMPIVEL && __builtin_amdgcn_readfirstlane(pa_pronto())) return;
    // ida 4: endereço do vínculo de cada acesso
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) if (dentro[s] && !ruim[s]) e[s]=global_de(vinculos+b[s])->endereco;
    // tabela de parâmetros: primeiro id vence (item j < k com o mesmo id), id >= IDS desliga a tabela
    bool fora_lane=false, ruim_lane=false;
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) { fora_lane|=dp[s] && id[s]>=pl::IDS; ruim_lane|=ruim[s]; }
    const bool ok=__builtin_amdgcn_ballot_w32(fora_lane)==0;
    uint64_t pres=0; bool dup[rd::ITENS_POR_LANE]={false,false};
    for (uint32_t j=0;j<pq;++j) {
        // item j: lane j % 32, slot j / 32 (j uniforme na wave)
        const uint32_t idj=j<rd::ONDA ? __builtin_amdgcn_readlane(id[0],j) : __builtin_amdgcn_readlane(id[1],j-rd::ONDA);
        if (idj<pl::IDS) pres|=uint64_t(1)<<idj;
        #pragma unroll
        for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) dup[s]|=(j<l+rd::ONDA*s && idj==id[s]);
    }
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) {
        const uint32_t k=l+rd::ONDA*s;
        if (dp[s] && id[s]<pl::IDS && !dup[s]) pa_valor[id[s]]=uint64_t(vlo[s])|(uint64_t(vhi[s])<<32);
        if (dentro[s]) { pa_ptr_e[k]=e[s]; pa_ptr_i[k]=ini[s]; pa_ptr_b[k]=b[s]; }
    }
    const bool algum_ruim=__builtin_amdgcn_ballot_w32(ruim_lane)!=0;
    if (l==0) {
        pa_pres=pres; pa_ok=ok ? 1u : 0u; pa_aq=aq; pa_ptr_n=(algum_ruim || aq>pt::PTR_N) ? 0u : aq; pa_tarefa=t;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront");
        pa_tag=prox;  // a cópia vale só depois de todas as gravações da wave
    }
}
// Wave 1, na espera da entrada N: a próxima entrada da lista (cal_i), interrompível (o caminho de antes).
__device__ __forceinline__ void pa_preparar(const ConfigRuntime& c,uint32_t l) { pa_preparar_em<true>(c,l,cal_i); }
// Wave 1 (l = 0..63), na espera da entrada N+1 com cal_antec: copia as duas tabelas para as que os corpos consultam.
__device__ __forceinline__ void pa_copiar(const ConfigRuntime& c,uint32_t l) {
    namespace pt=::megakernel::ponteiros_lds;
    namespace rd=::megakernel::rdna;
    if (l>=rd::ONDA) return;  // PORTE-395 F4 (wave32): uma wave, itens k = l e l + 32
    const uint64_t pres=pa_pres;
    const uint32_t aq=pa_aq;
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) {
        const uint32_t k=l+rd::ONDA*s;
        if ((pres>>k)&1u) operadores::mk_par_valor[k]=pa_valor[k];
        if (k<aq && k<pt::PTR_N) { pt::mk_ptr_e[k]=pa_ptr_e[k]; pt::mk_ptr_i[k]=pa_ptr_i[k]; pt::mk_ptr_b[k]=pa_ptr_b[k]; }
    }
    if (l==0) {
        const TarefaGPU* const tt=&c.tarefas[tarefa];
        operadores::mk_par_presente=pres; operadores::mk_par_tarefa=pa_ok ? tt : nullptr;
        pt::mk_ptr_n=pa_ptr_n; pt::mk_ptr_t=tt;
        pa_tag=PA_INVALIDO;
    }
    // os resolvedores da lane 64 (mesma wave) leem a tabela em seguida: a LDS da wave é servida em ordem
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront");
}
// Wave 1 (l = 0..63), na espera da entrada corrente com cal_antec 2: tabela de parâmetros (regra de
// parametros_lds::preencher, como pa_preparar) e PONTEIROS (regra de ponteiros_lds::preencher) da tarefa corrente, direto
// nas tabelas que os corpos consultam. t = c.tarefas[tarefa] (mesmo endereço que mk_par_carregar/preencher gravam).
__device__ __forceinline__ void pj_preencher(const ConfigRuntime& c,uint32_t tarefa_,uint32_t l) {
    namespace pl=::megakernel::parametros_lds;
    namespace pt=::megakernel::ponteiros_lds;
    namespace rd=::megakernel::rdna;
    if (l>=rd::ONDA) return;  // PORTE-395 F4 (wave32): uma wave, itens k = l e l + 32 (como pa_preparar_em)
    // ida 0: campos da configuração em voo juntos e uma espera só (sem isto o compilador afunda c.acessos para depois
    // das cargas dos parâmetros: uma ida a mais; mesma técnica de pa_preparar)
    const TarefaGPU* const tarefas=c.tarefas; const ParametroGPU* const parametros=c.parametros;
    const AcessoGPU* const acessos=c.acessos; const auto* const vinculos=c.vinculos;
    const uint32_t nbuffers=c.nbuffers;
    asm volatile("" :: "s"(tarefas),"s"(parametros),"s"(acessos),"s"(vinculos),"s"(nbuffers));
    const TarefaGPU& t=tarefas[tarefa_];
    // ida 1: faixas da TarefaGPU
    const auto* const gt=global_de(&t);
    const uint32_t ai=__builtin_amdgcn_readfirstlane(gt->acessos_inicio), aq=__builtin_amdgcn_readfirstlane(gt->acessos_quantidade);
    const uint32_t pi=__builtin_amdgcn_readfirstlane(gt->parametros_inicio), pq=__builtin_amdgcn_readfirstlane(gt->parametros_quantidade);
    if (pq>64u) {  // lista longa: PONTEIROS de sempre e a tabela pela lane 64 (mk_par_carregar, a função da thread 0)
        pt::preencher(c,t,l);
        // D-A: em linha (mesmo texto); sem chamada, a espera da wave 1 é folha e não salva s[30:31] em v40/scratch.
        if (l==0) [[clang::always_inline]] operadores::mk_par_carregar(c,t);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront");
        return;
    }
    // ida 2: um parâmetro e um acesso por item (2 itens por lane, k = l + 32 s), em voo juntos (índices limitados ao
    // último item; lista vazia lê a própria TarefaGPU, valor descartado), como pa_preparar
    bool dp[rd::ITENS_POR_LANE], dentro[rd::ITENS_POR_LANE], ruim[rd::ITENS_POR_LANE];
    uint32_t id[rd::ITENS_POR_LANE], vlo[rd::ITENS_POR_LANE], vhi[rd::ITENS_POR_LANE], b[rd::ITENS_POR_LANE];
    uint64_t ini[rd::ITENS_POR_LANE], e[rd::ITENS_POR_LANE];
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) {
        const uint32_t k=l+rd::ONDA*s;
        dp[s]=k<pq; dentro[s]=k<aq && k<pt::PTR_N;
        const uint32_t kp=k<pq ? k : (pq ? pq-1u : 0u), ka=k<aq ? (k<pt::PTR_N ? k : pt::PTR_N-1u) : (aq ? aq-1u : 0u);
        const auto* const gp=global_de(pq ? parametros+(uint64_t(pi)+kp) : reinterpret_cast<const ParametroGPU*>(&t));
        const auto* const ga=global_de(aq ? acessos+(uint64_t(ai)+ka) : reinterpret_cast<const AcessoGPU*>(&t));
        const uint32_t pid=gp->id, plo=gp->valor_lo, phi=gp->valor_hi, ab=ga->buffer, alo=ga->inicio_lo, ahi=ga->inicio_hi;
        id[s]=0xffffffffu; vlo[s]=0; vhi[s]=0; b[s]=0; ini[s]=0; e[s]=0;
        if (dp[s]) { id[s]=pid; vlo[s]=plo; vhi[s]=phi; }
        if (dentro[s]) { b[s]=ab; ini[s]=uint64_t(alo)|(uint64_t(ahi)<<32); }
        ruim[s]=dentro[s] && b[s]>=nbuffers;
    }
    // ida 3: endereço do vínculo de cada acesso
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) if (dentro[s] && !ruim[s]) e[s]=global_de(vinculos+b[s])->endereco;
    // tabela de parâmetros: primeiro id vence (item j < k com o mesmo id), id >= IDS desliga a tabela
    bool fora_lane=false, ruim_lane=false;
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) { fora_lane|=dp[s] && id[s]>=pl::IDS; ruim_lane|=ruim[s]; }
    const bool ok=__builtin_amdgcn_ballot_w32(fora_lane)==0;
    uint64_t pres=0; bool dup[rd::ITENS_POR_LANE]={false,false};
    for (uint32_t j=0;j<pq;++j) {
        // item j: lane j % 32, slot j / 32 (j uniforme na wave)
        const uint32_t idj=j<rd::ONDA ? __builtin_amdgcn_readlane(id[0],j) : __builtin_amdgcn_readlane(id[1],j-rd::ONDA);
        if (idj<pl::IDS) pres|=uint64_t(1)<<idj;
        #pragma unroll
        for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) dup[s]|=(j<l+rd::ONDA*s && idj==id[s]);
    }
    #pragma unroll
    for (uint32_t s=0;s<rd::ITENS_POR_LANE;++s) {
        const uint32_t k=l+rd::ONDA*s;
        if (dp[s] && id[s]<pl::IDS && !dup[s]) operadores::mk_par_valor[id[s]]=uint64_t(vlo[s])|(uint64_t(vhi[s])<<32);
        if (dentro[s]) { pt::mk_ptr_e[k]=e[s]; pt::mk_ptr_i[k]=ini[s]; pt::mk_ptr_b[k]=b[s]; }
    }
    const bool algum_ruim=__builtin_amdgcn_ballot_w32(ruim_lane)!=0;
    if (l==0) {
        operadores::mk_par_presente=pres; operadores::mk_par_tarefa=ok ? &t : nullptr;
        pt::mk_ptr_n=(algum_ruim || aq>pt::PTR_N) ? 0u : aq; pt::mk_ptr_t=&t;
    }
    // os resolvedores da lane 64 (mesma wave) leem as tabelas em seguida: a LDS da wave é servida em ordem
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"wavefront");
}
// B-EXP, todas as threads, antes do corpo: wave 0 espera as bandeiras dos pais (load sc1 relaxado, uma lane por pai);
// wave 1 faz a pré-carga do peso da entrada (bit 16). Depois, bit 8: buffer_inv sc1 (acquire de agente).
// PUB-ESPERA-B1: incondicional no gfx950 (D-MI350-9) com o programa estático de produção (B-CORPO, PARTIDA-RAPIDA).
// L7 (Lote 1 gfx942): também no gfx942 (CDNA3), nas mesmas condições.
// FRENTE-F (gfx942, D-MI350-12/D-MI300-10; frente-f-laco/RELATORIO.md): o erro do controle (DEF-A3) é lido da memória
// uma vez por entrada, na obtenção (calib_obter_cadeia, junto com a entrada e a marca), e não mais também depois da
// espera, que fica no caminho crítico (bandeira do pai -> corpo do filho: s_load do ponteiro + carga sc1 + vmcnt(0)).
// Depois da espera, a thread 0 confere o resultado da própria espera (cal_erro_espera, gravado pela lane 0, que é a
// mesma thread): prazo estourado, erro de outra CTA visto no poll (a cada 64 voltas) ou pai intra em outro XCD. Com
// falha, nenhum corpo e nenhuma bandeira, como antes. Entre a obtenção e o corpo nada grava memória global além de
// falhar() (PONTEIROS, resolvedores, pré-carga e PAR-ANTECIPADO só leem descritores e escrevem LDS): o erro de uma CTA
// sem relação com esta, armado nessa janela, é visto na entrada seguinte, e o HOST descarta o passo pelo latch.
// Também: cal_tpf (fim do poll, só usado pelos registros do modo FASES) só é lido com MODO_CADEIA_FASES.
// PORTE-395 F4 (gfx1151, wave32): as lanes 0..63 do poll são duas waves. Cada wave agrega o próprio ballot e o líder
// dela (lane 0 da wave) faz OR em cal_erro_espera (bit 0 = prazo/erro visto no poll, bit 1 = pai inválido); a thread 0
// decide (falhar) depois da 1ª barreira da cauda, com a mesma precedência de antes. cal_poll_fim conta as waves que
// terminaram o poll (a última põe cal_pronto). Os dois são zerados pela thread 0 na obtenção da entrada.
__shared__ uint32_t cal_erro_espera;  // != 0: a espera desta entrada falhou (OR das waves do poll, thread 0 lê)
__shared__ uint32_t cal_poll_fim;     // waves do poll que terminaram (PORTE-395 F4)
// FRENTE-F (gfx942): visitas[tarefa] = 2 pela lane 64 (wave 1) em vez da thread 0. O HOST lê visitas depois de cada
// lançamento (sessao_runtime.cpp: "Visita nao unica" / "Replay executou visita nao unica"; com o PROLOGO-ENXUTO é a prova
// de que cada tarefa rodou uma vez), então a gravação fica, no mesmo ponto (depois da barreira da publicação, corpo
// concluído) e com o mesmo valor; só muda a wave. Na thread 0 ela vinha depois da store da bandeira (sc1) e o vmcnt(0)
// que o compilador põe antes dela esperava a ida da bandeira (ATT 23/10: 0,33 µs por tarefa no t2c0p, entre t2 e t3);
// a wave 1 não tem gravação pendente ali (cada wave esperou as suas antes da barreira da publicação).
// PUB-ESPERA-B1 (gfx950; docs/entregas/porte-gfx950-relatorios/PUB-ESPERA-B1.md): o poll da wave 0 e a cauda da espera
// (barreiras, inv, marcas) em linha no laço (PARTE 2), sem a ABI da chamada fora de linha no caminho crítico depois da
// bandeira: a volta da função restaurava v40 do scratch (s_waitcnt vmcnt(0) antes do s_setpc) e cada variável __shared__
// vinha da tabela de deslocamentos LDS (s_getpc + s_load) entre o fim do poll e o t1. O trabalho da wave 1 (PONTEIROS,
// resolvedores, pré-carga, PAR-ANTECIPADO) continua fora de linha (PARTE 1, calib_cadeia_esperar_w1), chamado pela wave
// 1 antes. Mesmas cargas, mesmas bandeiras, mesmas barreiras na mesma ordem; o protocolo não muda.
// ESPERA-LEQUE (decode-r3; docs/P2-CANDIDATOS.md, "O que sobra no piso", item 1): o poll de antes andava em voltas
// `pais[j]` -> bandeira em série, uma volta por 64 pais. No verify M4 193 dos 757 níveis têm 65–84 pais por entrada
// (moe_roteador/down/combinar, gdn_rec_porta, qsa_preparar) e no draft-passo-m1x3 15 dos 78 níveis têm 65–288 (até
// 5 voltas no argmax): depois da última bandeira pousar a lane ainda fazia 2 idas por volta. Aqui cada lane pede de
// uma vez até ESPERA_LEQUE_POR_LANE índices `pais[j]` (j = lane + 64·k) e depois todas as bandeiras/contadores
// desses pais juntos a cada volta do poll: 2 idas por lote de 64·K pais. Mesmos pais, mesmos limiares (bandeira de
// época: v >= alvo << 4, o mesmo que (v >> 4) >= alvo; contador de grupo: v >= k·alvo), mesma recusa de pai de grupo
// inválido e de xcc, mesmo prazo e latch conferidos a cada 64 voltas; nenhum dado de tarefa muda (bits iguais).
inline constexpr uint32_t ESPERA_LEQUE_POR_LANE=2;
/**
 * Espera as bandeiras/contadores dos pais desta lane em lotes de 64·K pais, com as cargas de cada lote em voo juntas.
 * @tparam K pais por lane e lote (ESPERA_LEQUE_POR_LANE)
 * @param c configuração do lançamento (latch DEF-A3 em c.controle->erro)
 * @param lane índice da lane no poll (0..63, as duas waves do poll)
 * @param np pais da entrada (EntradaCadeia::pais_n)
 * @param pi início dos pais da entrada em d.pais (EntradaCadeia::pais_inicio)
 * @param inicio wall_clock64 do início da espera
 * @param prazo ticks de wall_clock64 até TIMEOUT_FILA
 * @param meu_xcc xcc desta CTA (pai PAI_INTRA tem de ter sido publicado no mesmo)
 * @param erro saída: prazo estourado ou latch armado visto no poll
 * @param xcc_errado saída: pai de grupo inválido ou pai intra publicado em outro xcc
 * @return void
 * @llmdoc As cargas ficam sob a máscara de exec da lane (sem desvio uniforme em volta de cada uma), pelo ponteiro
 *   global (global_de: vmcnt em ordem, sem lgkmcnt de flat); lotes vazios de uma wave inteira são pulados. A ordem de
 *   decisão é a do laço antigo: a lane sai com erro na 1ª verificação de prazo/latch que falhar; pai de grupo inválido
 *   não é esperado (como o `continue` antigo); xcc só é conferido depois de a bandeira do pai intra ter pousado.
 */
template <uint32_t K>
__device__ __forceinline__ void esperar_pais_lote(const ConfigRuntime& c,uint32_t lane,uint32_t np,uint32_t pi,
                                                  uint64_t inicio,uint64_t prazo,uint32_t meu_xcc,
                                                  bool& erro,bool& xcc_errado) {
    static_assert(K>=1u && K<=8u,"ESPERA-LEQUE: 1..8 parents per lane and batch");
    const auto& d=MK_CAL_D;
    const auto* const pais=global_de(reinterpret_cast<const uint32_t*>(d.pais));
    const auto* const band=global_de(reinterpret_cast<const uint32_t*>(d.bandeiras));
    const uint32_t alvo=1u;  // época 1: uma repetição por lançamento
    for (uint32_t base=0;base<np && !erro;base+=64u*K) {
        // ida 1: os índices dos pais do lote, todos em voo
        uint32_t pr[K];
        #pragma unroll
        for (uint32_t k=0;k<K;++k) {
            const uint32_t j=base+lane+64u*k;
            pr[k]=0u;
            if (j<np) pr[k]=pais[pi+j];
        }
        // bandeira ou contador de cada pai e o limiar de pronto
        uint32_t indice[K], limiar[K], pendentes=0u, intra=0u;
        #pragma unroll
        for (uint32_t k=0;k<K;++k) {
            indice[k]=0u; limiar[k]=0u;
            const uint32_t j=base+lane+64u*k, r=pr[k];
            if (j>=np) continue;
            if (r&calibracao::PAI_GRUPO) {
                // LEQUE-LARGO: contador n + sub, esperado k·época; fora do bit 4096 ou do limite: DESCRITOR_INVALIDO
                const uint32_t sub=r&calibracao::GRUPO_SUB_MASCARA;
                const uint32_t kg=(r>>calibracao::GRUPO_SUB_BITS)&calibracao::GRUPO_K_MAXIMO;
                if (!(d.modo&calibracao::MODO_CADEIA_GRUPO) || (r&calibracao::PAI_INTRA) || sub>=d.contadores || !kg) {
                    xcc_errado=true; continue; }
                indice[k]=d.n+sub; limiar[k]=kg*alvo;
            } else {
                indice[k]=r&~calibracao::PAI_INTRA; limiar[k]=alvo<<4;
                if (r&calibracao::PAI_INTRA) intra|=1u<<k;
            }
            pendentes|=1u<<k;
        }
        // ida 2 por volta: as bandeiras/contadores ainda pendentes do lote, todos em voo
        for (uint32_t volta=0;pendentes;++volta) {
            uint32_t v[K];
            #pragma unroll
            for (uint32_t k=0;k<K;++k) {
                v[k]=0u;
                if ((pendentes>>k)&1u)
                    v[k]=__hip_atomic_load(band+uint64_t(indice[k])*calibracao::BANDEIRA_PASSO,__ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
            }
            #pragma unroll
            for (uint32_t k=0;k<K;++k) {
                if (((pendentes>>k)&1u) && v[k]>=limiar[k]) {
                    pendentes&=~(1u<<k);
                    if (((intra>>k)&1u) && (v[k]&15u)!=meu_xcc) xcc_errado=true;
                }
            }
            if (!pendentes) break;
            if ((volta&63)==63 && (uint64_t(wall_clock64())-inicio>=prazo || ler_relaxado(&c.controle->erro))) {
#if MK_DIAGNOSTICO_ESPERA
                uint32_t pr_pend=0u, v_pend=0u;
                bool achou=false;
                #pragma unroll
                for (uint32_t k=0;k<K;++k)
                    if (!achou && ((pendentes>>k)&1u)) { pr_pend=pr[k]; v_pend=v[k]; achou=true; }
                registrar_abandono_espera(inicio,tarefa,pr_pend,v_pend,ler_relaxado(&c.controle->erro));
#endif
                erro=true; break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
}
/**
 * Aguarda pais e prepara descritores da entrada corrente pelas waves do bloco.
 * @param c configuração do lançamento
 * @return void
 * @llmdoc Mantém prazo e decisão de erro originais; MK_DIAGNOSTICO_ESPERA registra somente
 *   as lanes que abandonam o poll, depois da decisão e antes da redução das falhas na LDS. Fora do diagnóstico
 *   causal o poll é o ESPERA-LEQUE (esperar_pais_lote: índices e bandeiras de até 64·K pais em voo juntos); com
 *   MK_DIAGNOSTICO_CAUSAL_395 fica o laço de uma volta por 64 pais, que observa cada pai pendente.
 */
template <uint32_t PARTE>
__device__ __forceinline__ void calib_cadeia_esperar_p(const ConfigRuntime& c) {
#define MK_EP_W0 (PARTE!=1u) &&
    const auto& d=MK_CAL_D;
    const calibracao::EntradaCadeia& e=cal_e;  // cópia da obtenção (thread 0, antes da barreira do laço)
    const uint32_t lane=threadIdx.x;
    if (MK_EP_W0 lane<64) {
        if (lane==0) cal_tp=uint64_t(wall_clock64());
        const uint32_t np=e.pais_n, pi=e.pais_inicio;
        const uint64_t prazo=uint64_t(c.limite_espera)*TICKS_POR_VOLTA_CLASSICA, inicio=wall_clock64();
        bool erro=false;
        // B-L1: bandeira = (época<<4)|xcc da produtora (poll sc1: no L2 local para pai intra, na memória para inter).
        // Pai intra (bit PAI_INTRA, dado gravado com store local no L2 da produtora): o xcc tem de ser o deste CTA;
        // senão o dado pode estar só no L2 de outro XCD e a entrada falha com DESCRITOR_INVALIDO (nunca bits).
        bool xcc_errado=false;
        const uint32_t meu_xcc=xcc_calib();
        // ESPERA-LEQUE: lotes de 64·K pais com as cargas em voo juntas (ver esperar_pais_lote)
        esperar_pais_lote<ESPERA_LEQUE_POR_LANE>(c,lane,np,pi,inicio,prazo,meu_xcc,erro,xcc_errado);
        // PORTE-395 F4 (wave32): ballot da própria wave e OR das waves na LDS (ver cal_erro_espera); o falhar() sai
        // na cauda, pela thread 0, depois de as duas waves do poll terem gravado.
        const uint32_t falhas_onda=(__builtin_amdgcn_ballot_w32(erro) ? 1u : 0u)|
                                   (__builtin_amdgcn_ballot_w32(xcc_errado) ? 2u : 0u);
        if (lane%megakernel::rdna::ONDA==0) {
            if (falhas_onda) atomicOr(&cal_erro_espera,falhas_onda);
            if (atomicAdd(&cal_poll_fim,1u)+1u==64u/megakernel::rdna::ONDA) {  // a última wave do poll
                cal_pronto=1;
                if (d.modo&calibracao::MODO_CADEIA_FASES) cal_tpf=uint64_t(wall_clock64());
            }
        }
    } else {
    if constexpr (PARTE!=2u) {  // PUB-ESPERA-B1: o trabalho da wave 1 fica na função fora de linha (PARTE 1)
    // PONTEIROS (§202): a wave 1 resolve endereço do vínculo e início dos acessos da tarefa (descritores imutáveis no
    // lançamento; nenhum dado de pai) para a tabela da LDS que os corpos consultam (ponteiros_lds.h). A barreira do fim
    // desta função publica a tabela para a wave 0.
    // PAR-LACO: também a cópia que esta wave preparou no topo do laço (a marca e a tarefa são gravações desta wave).
    if (cal_antec==1u || (cal_antec==2u && pe_ativo && __builtin_amdgcn_readfirstlane(pa_tag)==cal_entrada
                          && __builtin_amdgcn_readfirstlane(pa_tarefa)==tarefa))
        pa_copiar(c,lane-64);
    else
    if (cal_antec==2u) pj_preencher(c,tarefa,lane-64);  // QSA-TROCA-B4: parâmetros + PONTEIROS da corrente
    else
    ::megakernel::ponteiros_lds::preencher(c,c.tarefas[tarefa],lane-64);
    // B-CORPO (HC) e LACO-DIRETO: a lane 64 resolve a classe do corpo direto (LDS) enquanto a wave 0 espera; depois, a
    // pré-carga (bit 16). Cada resolvedor zera o próprio cls quando a tarefa não é dele.
    if (lane==64) {
        if (w1t::valida()) w1t::resolver(c,d.modo);
        else ld_moe_resolver(c,c.tarefas[tarefa]);
    }
    if (d.modo&calibracao::MODO_CADEIA_PRE) {
        // PESOS-PRE: pré-carga funda e interrompível, até 256 KiB por entrada (native/pesos_pre.h).
        const uint32_t l=lane-64;
        if (e.pre_seg_bytes>=16u && e.pre_nseg && e.pre_buffer<c.nbuffers
            && e.pre_nseg*uint64_t(e.pre_seg_bytes)<=pesos_pre::MAXIMO_BYTES)
            pesos_pre::carregar(c.vinculos[e.pre_buffer].endereco+e.pre_inicio_bytes,e.pre_passo_bytes,e.pre_nseg,
                                e.pre_seg_bytes,l,&cal_pronto);
        if (l==0) cal_tpre=uint64_t(wall_clock64());
    }
    pa_preparar(c,lane-64);  // PAR-ANTECIPADO: próxima entrada da lista, só se o poll ainda não terminou
    }
    }
    if constexpr (PARTE!=1u) {  // PUB-ESPERA-B1: a cauda (barreiras) fica no laço, para as duas waves
    __syncthreads();
    // PORTE-395 F4 (wave32): o erro visto por qualquer lane do poll (as duas waves) chega aqui pela LDS; mesma
    // precedência do gfx942 (prazo/erro antes de pai inválido) e o mesmo falhar() da lane 0.
    if (lane==0) {
        const uint32_t f=cal_erro_espera;
        if (f&1u) falhar(c,ErroRuntime::TIMEOUT_FILA);
        else if (f&2u) falhar(c,ErroRuntime::DESCRITOR_INVALIDO);
    }
    // PORTE-395 F4: no gfx1151 o acquire de agente (buffer_gl1_inv + buffer_gl0_inv) vai em TODAS as waves: em WGP mode
    // as waves do bloco podem estar nos dois CUs do WGP, cada um com o seu L0. Sem o B-L1 (desligado neste alvo) as
    // cargas dos corpos não levam glc. Por isso, no gfx1151, o acquire é INCONDICIONAL (com ou sem o bit 8,
    // MODO_CADEIA_INV): sem ele o consumidor leria o dado do pai sem acquire nenhum (guia de-para v2, regra 9).
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    if ((d.modo&calibracao::MODO_CADEIA_FASES) && lane==0) {  // B-MOE (diagnóstico): o inv termina antes da marca
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        cal_tinv=uint64_t(wall_clock64());
    }
    __syncthreads();
    }
}
#undef MK_EP_W0
__device__ __noinline__ void calib_cadeia_esperar_w1(const ConfigRuntime& c) { calib_cadeia_esperar_p<1u>(c); }
// PORTE-395 F4 (gfx1151, wave32): papéis do bloco de 128 no modo CADEIA (rdna::ONDA em coerencia_rdna.h):
//  - "wave 0" = threads 0..63 = waves 0 e 1: poll das bandeiras, erro agregado na LDS (cal_erro_espera);
//  - "wave 1" = threads 64..127 = waves 2 e 3: as tabelas (PONTEIROS, PAR-ANTECIPADO, PAR-JUNTO) são só da wave 2
//    (l < 32, 2 itens por lane), a pré-carga usa as duas, e a thread 64 (lane 0 da wave 2, a mesma wave que grava as
//    tabelas) faz os resolvedores, visitas e pa_prox_w1 como antes; a wave 3 também passa pelas barreiras.
__device__ __forceinline__ void calib_cadeia_esperar(const ConfigRuntime& c) {
    if (threadIdx.x>=64u) calib_cadeia_esperar_w1(c);  // wave 1: PONTEIROS, resolvedores, pré-carga (fora de linha)
    calib_cadeia_esperar_p<2u>(c);                      // wave 0: poll em linha; as duas waves: a cauda
}
// B-EXP, todas as threads, depois do corpo: produtora do P5-HANDOFF modo 1 (cada wave espera todas as suas operações
// de memória, barreira, thread 0 grava a bandeira com store sc1 de época). Sem buffer_wbl2, sem RMW.
// L7 (Lote 1 gfx942): a publicação em linha também no gfx942 (CDNA3), nas mesmas condições.
// HC-PUBLICACAO (gfx950; docs/entregas/porte-gfx950-relatorios/HC-PUBLICACAO.md): a publicação em linha no laço.
// Fora de linha (noinline), cada variável __shared__ era achada pela tabela de deslocamentos LDS por kernel
// (s_getpc + s_load da tabela + ds_read, duas voltas em série entre a barreira e a store da bandeira: ~0,25 µs no CP),
// e a volta da chamada deixava o chamador sem saber o que estava em voo: s_waitcnt vmcnt(0) antes da store de
// `visitas`, que esperava a ida da bandeira e do leque (cauda). Aqui a thread 0 lê endereço e valor da bandeira e a
// linha do leque da LDS ANTES da espera das stores do corpo, e depois da barreira só emite as stores. Mesmo protocolo
// (vmcnt(0)+expcnt+lgkmcnt de todas as waves -> barreira -> bandeira de época -> leque), mesmos valores e endereços.
// Única diferença: a produtora local do B-L1 (bit 512, fora da produção) publica a bandeira com escopo agent (sc1)
// em vez de workgroup (sc0): escopo mais forte, e a consumidora intra-XCD faz o mesmo poll sc1.
__device__ __forceinline__ void calib_cadeia_publicar() {
    uint32_t* bp=nullptr;
    uint32_t bv=0;
    uint32_t* bc=nullptr;
    if (threadIdx.x==0) {
        uint32_t* band=reinterpret_cast<uint32_t*>(MK_CAL_D.bandeiras);
        bp=band+uint64_t(cal_idx)*calibracao::BANDEIRA_PASSO;
        bv=(1u<<4)|xcc_calib();  // época 1 (uma repetição por lançamento) | XCC
        // O contador foi validado e guardado em calib_obter_cadeia (fora do limite = DESCRITOR_INVALIDO antes do corpo).
        if (cal_contador) bc=band+uint64_t(cal_contador-1u)*calibracao::BANDEIRA_PASSO;
    }
    // PORTE-395 F4: no gfx11 as stores do corpo contam no vscnt; esperar_tudo espera também elas (a metade release
    // de agente da wave: o L2 único é o ponto de coerência, sem buffer_wbl2).
    megakernel::rdna::esperar_tudo();
    // A mesma espera como instrução que o compilador enxerga (o asm é opaco para o SIInsertWaitcnts): sem ela ele
    // supõe cargas do corpo ainda em voo e põe vmcnt(0) depois da bandeira, esperando a ida dela (cauda).
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if (threadIdx.x==0) {
        // PORTE-395 F4 (guia de-para v2, regra 9): bandeira e contador de grupo por release de agente. No gfx11 a
        // release é só o s_waitcnt_vscnt, já satisfeito pelo esperar_tudo acima: o custo é o mesmo e a ordem passa
        // a valer também pelo modelo de memória, não só pelo hardware.
        __hip_atomic_store(bp,bv,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
        if (bc) __hip_atomic_fetch_add(bc,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
        // B-GDN (bit 2048, fora da produção): o mesmo trecho da publicação fora de linha.
        uint32_t* band=reinterpret_cast<uint32_t*>(MK_CAL_D.bandeiras);
        const auto& d=MK_CAL_D;
        const auto* prog=reinterpret_cast<const calibracao::EntradaCadeia*>(d.programa);
        const uint32_t res=cal_e.reservado;
        if ((d.modo&calibracao::MODO_CADEIA_FUSAO) && (res&calibracao::ENTRADA_TEM_CONSUMIDOR)) {
            const uint32_t ce=res>>16;
            if (ce>=d.n) { cal_fundida=ce+1; }  // inválida: calib_obter_cadeia falha com DESCRITOR_INVALIDO
            else {
                const calibracao::EntradaCadeia& ec=prog[ce];
                const uint32_t k=(ec.reservado>>8)&255u;
                const uint32_t antes=__hip_atomic_fetch_add(band+uint64_t(ec.idx)*calibracao::BANDEIRA_PASSO+1,1u,
                                                            __ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
                if (antes+1u==k) cal_fundida=ce+1;
            }
            // Cargas deste ramo confirmadas aqui (s_waitcnt real, visível ao compilador): na junção o caminho de
            // produção fica só com as stores da bandeira/leque em voo, sem vmcnt(0) na store seguinte de `visitas`.
            __builtin_amdgcn_s_waitcnt(MK_RDNA_WAITCNT_VMCNT0);  // vmcnt(0) na codificação do gfx11
        }
    }
}

// Corpo direto do modo CADEIA (LACO-DIRETO, classe ld_moe.cls resolvida pela lane 64 no poll); mk_cadeia_corpo_direto
// devolve false quando a classe é 0 (o laço usa o corpo de produção).
// LACO-DIRETO bit 1: todas as threads, no ponto de chamada do corpo (ld_moe.cls != 0). O texto da seleção é o de
// executar_moe_composto_direto; o CORPO vem da LDS (uniforme: readfirstlane). Fim: barreira e latch p3r_e -> erro do
// child.
template <typename ConfigT>
__device__ __forceinline__ void mk_ld_moe(const ConfigT& c) {
    const TarefaGPU& t=c.tarefas[tarefa];
    EstadoU5& e=p3r_e;
    // 32 bits bastam (CORPO 40..59): metade dos SGPR vivos no ponto de chamada.
    const uint32_t ld_corpo=__builtin_amdgcn_readfirstlane(uint32_t(ld_moe.corpo));
    MK_DD_F(1,2); MK_DD_F(5,2);  // LACO-DIRETO / DESCRITOR-COMPACTO (só medição): antes da chamada do corpo
#define MK_MOE_CORPO_DADO ld_corpo
#include "moe_despacho_corpos.inc"
#undef MK_MOE_CORPO_DADO
    __syncthreads();
    if (!threadIdx.x) {
        uint32_t falha=0;
        for (uint32_t i=0;i<16;++i) falha|=__atomic_load_n(e.erro+i,__ATOMIC_RELAXED);
        if (falha) atomicCAS(&c.controle->erro,0u,uint32_t(ErroRuntime::DESCRITOR_INVALIDO));
        ld_moe.cls=0;
    }
}
// Bit 32: o texto de executar_saida_composta (saida_despacho_corpos.inc) com os corpos como chamada real.
__device__ __forceinline__ bool mk_ld_saida(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo) {
#define MK_SAI_NI [[clang::noinline]]
#include "saida_despacho_corpos.inc"
#undef MK_SAI_NI
}
// Bits 4/16/32: o corpo que executar() escolheria para a classe resolvida no poll, chamado do laço (chamada real).
template <typename ConfigT>
__device__ __forceinline__ void mk_ld_outros(const ConfigT& c) {
    const TarefaGPU& t=c.tarefas[tarefa];
    const uint32_t k=__builtin_amdgcn_readfirstlane(ld_moe.cls);
    MK_DD_F(1,2); MK_DD_F(5,2);  // LACO-DIRETO / DESCRITOR-COMPACTO (só medição): antes da chamada do corpo
    switch (k) {
    case LD_HC_GSU: [[clang::noinline]] executar_gemm_hc_gsu(c,t); break;
    case LD_HC_UPMIX: [[clang::noinline]] executar_hc_up_misturar(c,t); break;
    case LD_HC_COMB: [[clang::noinline]] executar_combine_norma(c,t); break;
    case LD_PLE_SNAP: [[clang::noinline]] executar_snapshot_ple(c,t); break;
    case LD_PLE_BF16: [[clang::noinline]] executar_bf16_ple(c,t); break;
    case LD_PLE_GEMM: [[clang::noinline]] executar_gemm_ple(c,t); break;
    case LD_PLE_CONV: [[clang::noinline]] executar_conv_ple_pool(c,t); break;
    case LD_PLE: [[clang::noinline]] executar_ple(c,t); break;
    case LD_SAIDA: (void)mk_ld_saida(c,t,__builtin_amdgcn_readfirstlane(uint32_t(ld_moe.corpo))); break;
    // FRENTE-B bit 64 (GDN gfx942): os mesmos corpos de executar(); densa direta, conv G1 e fatia são os despachantes
    // em linha dos PONTEIROS (a função do corpo, _pv, já é fora de linha).
    case LD_GDN_DENSA:  // PORTE-395 INTEG: a densa W8A16 (F3-GDN) na mesma classe, pela forma
        if(gdn_densa_w8a16_forma(c,t)) executar_gdn_densa_w8a16(c,t); else executar_gdn_densa_direta(c,t);
        break;
    case LD_GDN_CONV_PREP: executar_conv_prep_g1(c,t); break;
    case LD_GDN_CONV_R73: [[clang::noinline]] executar_conv_gdn_r73(c,t); break;
    case LD_GDN_CONV_POOL: [[clang::noinline]] executar_conv_gdn_pool(c,t); break;
    case LD_GDN_FATIA: executar_gdn_fatia(c,t); break;
    case LD_GDN_GATE_P3: [[clang::noinline]] executar_gdn_gate_p3(c,t); break;
    case LD_GDN_G2: [[clang::noinline]] executar_gdn_g2(c,t); break;
    case LD_GDN_T4: [[clang::noinline]] executar_gdn_atualizar_t4_fundido(c,t); break;
    case LD_GDN_RAPIDO: [[clang::noinline]] executar_gdn_atualizar_rapido(c,t); break;
    case LD_GDN_PUB_G2: [[clang::noinline]] executar_publicar_gdn_g2(c,t); break;
    case LD_GDN_PUB_R73: [[clang::noinline]] executar_publicar_gdn_r73(c,t); break;
    case LD_GDN_PUB: [[clang::noinline]] executar_publicar_gdn(c,t); break;
    case LD_GDN_COPIAR: [[clang::noinline]] executar_copiar_estado_r73(c,t); break;
    case LD_GDN_T1: [[clang::noinline]] executar_gdn_t1_records(c,t); break;
    // PORTE-395 INTEG: recorrência da F3-GDN (os três corpos já são fora de linha)
    case LD_GDN_REC_CONV: executar_gdn_rec_conv(c,t); break;
    case LD_GDN_REC_COLUNAS: executar_gdn_rec_colunas(c,t); break;
    case LD_GDN_REC_PORTA: executar_gdn_rec_porta(c,t); break;
    default: break;
    }
}
template <typename ConfigT>
__device__ __forceinline__  // CFG-SCRATCH: com c no kernarg o heurístico deixava esta função fora de linha (call + saves)
bool mk_cadeia_corpo_direto(const ConfigT& c) {
    if (ld_moe.cls>LD_MOE) { mk_ld_outros(c); return true; }
    if (ld_moe.cls) { mk_ld_moe(c); return true; }
    (void)c; return false;
}
// CFG-SCRATCH (AUD-A): &kernarg (uniforme por construção: o mesmo segmento para todas as lanes) refeito em
// address_space(4) com readfirstlane. A referência genérica que sai daqui é um addrspacecast desse ponteiro: as leituras
// do próprio executar_forward viram s_load; as chamadas aos corpos recebem o mesmo endereço.
__device__ __forceinline__ const ConfigRuntime& cfg_kernarg(const ConfigRuntime& c) {
    const uint64_t a=reinterpret_cast<uint64_t>(&c);
    // readfirstlane devolve int: sem o uint32_t a metade baixa seria estendida com sinal (bit 31 -> alto 0xffffffff).
    const uint64_t u=uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(a))))|
                     (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(a>>32))))<<32);
    return *(const ConfigRuntime*)(const __attribute__((address_space(4))) ConfigRuntime*)(u);  // cast C: o reinterpret_cast do FLAT-GLOBAL iria para addrspace(1)
}
#define MK_QSA_EXECUTAR_LACO(c,t) [[clang::always_inline]] qsa_composto::executar(c,t)
#define MK_FAIXA_CORPO_LACO faixa_corpo
// O laço em linha no kernel (esta função e o wrapper de MK_R57_EM_LINHA): fora de linha ele fazia spill, e o
// [[clang::always_inline]] no ponto de chamada não bastou (MI300-R17 ESPERA-MEMORIA).
/**
 * Prólogo (enxuto ou completo) e laço do programa estático de produção de uma CTA do `persistente`.
 *
 * @param c_kernarg configuração do runtime no kernarg
 * @return void
 * @llmdoc Prólogo enxuto: pe_iniciar e pe_residencia (grid inteiro residente e latch limpo antes da 1ª entrada).
 *   Completo: latch_entrar, chegada, validação em lote e calib_iniciar. Depois, as entradas da lista da CTA na ordem
 *   do HOST; todo erro sai por falhar e a CTA retorna sem entrada seguinte.
 */
__attribute__((always_inline)) __device__ void executar_forward(const ConfigRuntime& c_kernarg) {
    const ConfigRuntime& c=cfg_kernarg(c_kernarg);
    MK_EN(0)
    MK_OCUP_TID_INICIAR();  // OCUPACAO: zero opaco do threadIdx antes de qualquer uso
    if (threadIdx.x == 0) ::megakernel::ponteiros_lds::zerar();  // PONTEIROS (§202): tabela vazia (barreira abaixo)
    // F2: LDS não inicializada; nenhuma tarefa é a corrente antes da primeira entrada (validação em lote linear).
    if (threadIdx.x == 0) ::megakernel::operadores::mk_par_tarefa=nullptr;
    // PROLOGO-ENXUTO: decisão e estado da lista antes desta barreira (a mesma do F2); 1 = direto ao laço do programa.
    // RESIDENCIA-ENXUTA: no PROLOGO-ENXUTO nenhuma entrada antes do grid inteiro residente e do latch conferido
    // (pe_residencia); recusa => cal_feito e a CTA sai na 1ª obtenção sem executar nada.
    if (threadIdx.x == 0) {
        pe_ativo=c.somente_residencia ? 0u : pe_iniciar(c);
        if (pe_ativo && !pe_residencia(c)) cal_feito=1;
    }
    __syncthreads();
    if (!pe_ativo) {  // 1º lançamento (memo por construir), sonda e qualquer outro descritor
    if(!c.somente_residencia) {
        // DEF-A3: latch armado por child anterior => nenhuma tarefa nem publicação.
        if (threadIdx.x == 0) parar=latch_entrar(&c.controle->erro,c.ntarefas);
        __syncthreads();
        if (parar) return;
        MK_EN(1)
        MK_EN(2)
    }
    if (threadIdx.x == 0) {
        concluidas=0;
        // Fora da sonda: chegada sem retorno (release, o CTA não espera o atômico) e segue (P5-ENTRADA).
        if (!c.somente_residencia) {
            MK_EN(5)
            __hip_atomic_fetch_add(&c.controle->residentes,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
        } else {
        MK_EN(5)
        // Sonda (P5-ENTRADA): chegada por grupo; o último do grupo leva o grupo inteiro a residentes. A sonda não
        // lê nem arma o latch DEF-A3.
        const uint32_t en_g=blockIdx.x&3u, en_n=gridDim.x/4u+(en_g<(gridDim.x&3u) ? 1u:0u);
        const uint32_t en_ordem=adicionar(en_grupo(c.controle,en_g),1);
        if (en_ordem+1u==en_n) adicionar(&c.controle->residentes,en_n);
        uint32_t tentativas=0;
        while (MK_EN_CARGA(&c.controle->residentes)<gridDim.x && !MK_EN_CARGA(&c.controle->erro)) {
            if (++tentativas>=c.limite_espera) {
                if (trocar(&c.controle->erro,0,uint32_t(ErroRuntime::TIMEOUT_RESIDENCIA)))
                    publicar(&c.controle->reservado,adquirir(en_grupo(c.controle,0))+adquirir(en_grupo(c.controle,1))+
                        adquirir(en_grupo(c.controle,2))+adquirir(en_grupo(c.controle,3)));
                break;
            }
            ::pausa();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");  // uma vez, depois de ver o grid inteiro (ou o erro)
        }  // else da sonda
    }
    __syncthreads();
    if (c.somente_residencia) return;
    MK_EN(3)
    // Sem o programa estático de produção armado não existe executor de tarefas: o lançamento é recusado.
    if (!mk_calibracao_global.ativo || !(mk_calibracao_global.modo&calibracao::MODO_CADEIA_PRODUCAO)) {
        if (blockIdx.x==0 && threadIdx.x==0) falhar(c,ErroRuntime::DESCRITOR_INVALIDO);
        return;
    }
    // E-TARGET: forward de produção pelo executor de cadeia => validação em lote de TODAS as tarefas (opcode e
    // validar_tarefa; falhar com o índice); a barreira inicial do programa vem depois, em todas as CTAs.
    if (mk_calibracao_global.modo&calibracao::MODO_VALIDA_MEMO) {
        valida_lote_entrada(c);
        // VALIDA-VIVA2: todas as lanes desta CTA gravaram as marcas (e o __threadfence) antes de a thread 0 chegar
        // à barreira inicial; sem isto, a passada inicial de outra CTA podia ler a marca ainda zerada (o caminho
        // antes do corpo tolera: marca 0 = validador inteiro; a passada inicial exige PRE_PARCIAL e recusava).
        __syncthreads();
    }
    else
    prevalidar(c);
#undef MK_EN
    if (threadIdx.x == 0) calib_iniciar(c);
    }
    for (;;) {
        // Próxima entrada da lista do HOST, no mesmo ponto de chamada do corpo (mesmo código gerado).
        if (threadIdx.x == 0) {
            cal_iter=calib_obter_cadeia(c);
            if (cal_iter==1) {
                cal_t0=uint64_t(wall_clock64());
                cal_erro_espera=0; cal_poll_fim=0;  // PORTE-395 F4: OR e contagem das waves do poll (antes da barreira)
                if (MK_CAL_D.modo&calibracao::MODO_ACQUIRE) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
                // PAR-ANTECIPADO: a cópia preparada na espera da entrada anterior é desta entrada (índice e tarefa)?
                // QSA-TROCA-B4: sem a cópia, a wave 1 monta as duas tabelas na espera (cal_antec 2).
                // O bit MODO_CADEIA está sempre ligado aqui (calib_iniciar e pe_iniciar recusam outro descritor), então
                // cal_antec sai 1 ou 2 e a chamada a mk_par_carregar não executa. O teste do bit e a chamada ficam
                // porque fazem parte da forma do laço que o alocador recebe: sem eles e sem o `cal_iter==1` do corpo
                // direto, o `persistente` sobe de 250 para 252 VGPR e de 237 para 510 spills de SGPR (medido em
                // 06/11/2026, ROCm 10.1).
                cal_antec=((mk_calibracao_global.modo&calibracao::MODO_CADEIA) && pa_tag==cal_entrada
                           && pa_tarefa==tarefa) ? 1u : 0u;
                if (!cal_antec && (mk_calibracao_global.modo&calibracao::MODO_CADEIA)
                    ) cal_antec=2u;
                if (!cal_antec)
                operadores::mk_par_carregar(c,c.tarefas[tarefa]);  // a mesma tabela que a admissão monta
                cal_t1=uint64_t(wall_clock64());
            }
        }
        // PAR-LACO: a wave 1 prepara a próxima entrada da lista enquanto a thread 0 obtém (ver a declaração).
        if (threadIdx.x>=64u && pe_ativo) {
            const uint32_t prox=__builtin_amdgcn_readfirstlane(pa_prox_w1);
            if (prox!=PA_INVALIDO && __builtin_amdgcn_readfirstlane(pa_tag)!=prox)
                pa_preparar_em<false>(c,threadIdx.x-64u,prox);
        }
        __syncthreads();
        if (cal_iter==3) {  // VALIDA-VIVA2: parte viva das entradas sem produtor, antes de qualquer entrada da CTA
            calib_valida_cedo(c);
            __syncthreads();
            if (threadIdx.x == 0 && cal_vv_recusa) cal_feito=1;  // recusa: nenhuma entrada desta CTA executa
            continue;
        }
        if (cal_iter==1) {
            calib_cadeia_esperar(c);  // bandeiras dos pais (+ pré-carga, + inv), termina com barreira
            if (threadIdx.x == 0) cal_t1=uint64_t(wall_clock64());
            // Espera com erro (prazo ou erro de outra CTA) => sem corpo e sem bandeira; a CTA sai.
            // FRENTE-F: o resultado da própria espera; o erro global foi lido na obtenção.
            if (threadIdx.x == 0 && cal_erro_espera) { cal_iter=0; cal_feito=1; }
            // VALIDA-LOTE: parte viva da entrada (valores dos pais já publicados), antes do corpo; recusa => sem
            // corpo e sem bandeira.
            if (threadIdx.x == 0 && cal_iter && cal_memo
                && !cal_cedo  // VALIDA-VIVA2: parte viva já validada no início (sem produtor no lançamento)
                && !valida_lote_viva_m(c,cal_pr_marca,tarefa)  // marca lida na obtenção, junto com a entrada
                ) { cal_iter=0; cal_feito=1; }
            __syncthreads();
        }
        // O programa cobriu todas as tarefas desta CTA (ou parou em erro).
        if (!cal_iter) return;
        // LACO-DIRETO: corpo direto do modo CADEIA (classe resolvida no poll); senão o de produção. cal_iter vale 1 aqui; o teste fica pela alocação (ver o cal_antec acima).
        if (cal_iter==1 && mk_cadeia_corpo_direto(c)) {} else {
        // P3-ESCRITA: despacho dos corpos inlinado no laço do scheduler (o kernel não tem registradores
        // callee-saved). Chamada real: o prólogo de executar() salva ~50 VGPRs callee-saved em scratch por wave a
        // cada tarefa (≈25 KB/CTA) e a cerca release (buffer_wbl2) devolve esse scratch sujo à HBM: ~metade do
        // WRITE do child. Mesmas funções e mesma ordem; muda só a alocação de registradores.
        // PROF-TAREFA bit 16: CORPO e faixa em linha (ver corpo_tarefa em operacoes.h).
        FaixaCorpo faixa_pt;
        [[clang::always_inline]] faixa_pt=MK_FAIXA_CORPO_LACO(MK_PT_CORPO(c,c.tarefas[tarefa]));
        // PORTE-395 QSAHC-PERF: a cadeia W8A16 (CORPO 37) fora do switch QSA em linha. Com o case 37 dentro dele, cada
        // braço (norma_rope_tarefa, pooling_preparado_tarefa, seletor_tarefa, operacao_tarefa, projecao_tarefa) guardava ~45 SGPR vivos
        // do laço em lanes de VGPR (ISA: writelanes por ponto de chamada), e o entry foi de 226 a 451 spills de SGPR.
        if (faixa_pt==FaixaCorpo::QSA) {
            if (MK_PT_CORPO(c,c.tarefas[tarefa])==operadores::QSAHC_CORPO_QSA) operadores::qsahc_qsa_executar(c,c.tarefas[tarefa]);
            else MK_QSA_EXECUTAR_LACO(c,c.tarefas[tarefa]);
        // PORTE-395 ICACHE: as classes do decode M1 pelo despacho curto fora de linha (executar_decode, operacoes.h);
        // as demais pelo executar em linha, como antes.
        } else if (!operadores::executar_decode(c,c.tarefas[tarefa]))
        [[clang::always_inline]] executar(c,c.tarefas[tarefa]);
        }
        // Fim do corpo: publicação da bandeira; com MODO_RELEASE, a mesma cerca pós-corpo da produção.
        __syncthreads();
        if (threadIdx.x == 0) cal_t2=uint64_t(wall_clock64());
        calib_cadeia_publicar();
        // FRENTE-F: visitas pela lane 64; a thread 0 só soma concluidas (LDS).
        if (threadIdx.x == 64) guardar_relaxado(&c.visitas[tarefa],2);
        if (threadIdx.x == 0) ++concluidas;
        if (threadIdx.x == 64) pa_prox_w1=cal_i;  // PAR-LACO: índice da próxima (a thread 0 só o muda na obtenção)
        if (MK_CAL_D.modo&calibracao::MODO_RELEASE) {
            // PORTE-395 F4: a cerca pós-corpo do gfx11. Não há buffer_wbl2 nem L2 por XCD (o L2 único é o ponto de
            // coerência do agente): cada wave espera as próprias gravações (esperar_tudo, que inclui o vscnt), a barreira
            // junta as waves e TODAS as lanes fazem a cerca release (no gfx11 ela é só a mesma espera, já satisfeita;
            // com 4 waves de 32 lanes, a cerca só nas lanes < 64 deixaria as waves 2 e 3 sem release própria no
            // modelo HIP).
            megakernel::rdna::esperar_tudo();
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const uint64_t t3=uint64_t(wall_clock64());
            uint64_t det=0;
            const auto& d=MK_CAL_D;
            uint64_t hw=hwid_calib();
            {  // B-EXP: início do poll e fim da pré-carga (ticks desde t0)
                auto d16=[](uint64_t a,uint64_t b){ return b>a ? (b-a>0xffffu ? 0xffffull : b-a) : 0ull; };
                hw=(hw&0xffffffffull)|(d16(cal_t0,cal_tp)<<32)|((d.modo&calibracao::MODO_CADEIA_PRE) ? d16(cal_t0,cal_tpre)<<48 : 0ull);
                if (d.modo&calibracao::MODO_CADEIA_FASES)  // B-MOE: fim do poll | fim do acquire no lugar do HW_ID
                    hw=(hw&0xffffffff00000000ull)|d16(cal_t0,cal_tpf)|(d16(cal_t0,cal_tinv)<<16);
            }
            reinterpret_cast<calibracao::RegistroCalib*>(d.saida)[cal_idx]=
                calibracao::RegistroCalib{tarefa,blockIdx.x,0u,xcc_calib(),cal_t0,cal_t1,cal_t2,t3,det,hw};
        }
        __syncthreads();
    }
}
} // namespace r57

#define MK_R57_EM_LINHA __attribute__((always_inline))  // laço em linha no kernel (ver r57::executar_forward)
MK_R57_EM_LINHA __device__ void executar_forward(MK_CFG_ARG c) {
    r57::executar_forward(c);
}
#undef MK_R57_EM_LINHA
} // namespace
