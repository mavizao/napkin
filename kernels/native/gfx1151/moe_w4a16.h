// PORTE-395 INTEG (gfx1151): MoE W4A16 MXFP4 da F3-MoE (f3_moe/moe_w4a16_device.h, d0784be4) no kernel persistente,
// como tarefas FIXAS do programa estático, sem mudar a conta da primitiva:
//   ROTEADOR (CORPO 40, 64 tarefas) → GATE_UP (CORPO 43, P tarefas) → DOWN (CORPO 45, P tarefas)
//   → COMBINAR (CORPO 46, uma tarefa por token e faixa de colunas).
//
// Responsabilidades:
// - forma W4A16 de cada CORPO (contagem de acessos, opcode e dtype de um binding característico), distinta das formas
//   FP8 do gfx942 que usam os mesmos números (u5/r78/r92/p3r: a interceptação vem antes delas no despacho e na
//   validação) — os números fazem no gfx1151 a mesma função que no gfx942 (40 projeções/router, 43 gate+up, 45 down,
//   46 combinação);
// - contrato de cada forma (só descritor: spans, dtypes, imutabilidade, partição), chamado por validar_moe_composto;
// - ROTEADOR: o corpo do roteador atrás da interface congelada da bancada (candidato::rotear, arquivo escolhido por
//   MK_ROTEADOR_ARQUIVO no persistente.hip; padrão f3_moe/roteador_f3.h) e, no último dos 64 blocos a terminar, a cauda
//   do core: logit do shared_expert_gate (a linha 512 do corpo_router da F3), sigmoid e a tabela de slots (o texto
//   do corpo_topk da F3 a partir de ids e pesos);
// - GATE_UP / DOWN: os itens VALU (slot, pedaço de ladrilhos) e WMMA (slot, bloco de 64 linhas) da F3 percorridos por
//   P tarefas fixas com passo P; o item sai cedo quando o slot não existe (s ≥ n_slots) ou é do outro caminho
//   (n_tok ≤ 8 VALU, > 8 WMMA, como o MC_VALU da F3);
// - COMBINAR: y[m][c0..c0+q) = soma das 11 linhas compactas do token, na ordem da tabela.
//
// Caminho de dados (muda de onde vem o operando, não a conta):
// - a ativação x é BF16 (o hidden do core); a F3 recebe FP32. Cada valor BF16 estendido a FP32 é o x da F3, e a
//   conversão FP32 → FP16 RNE para a LDS é a mesma (carregar_x_fp16);
// - LDS dentro da arena LDS-UNICA (mk_lds_compart, 18.432 B) e da FOLHA (7.320 B), sem __shared__ novo:
//   gate+up VALU com até 4 tokens por passada (3 linhas FP16 de 5.120 B na arena e a 4ª na FOLHA; com M de 2 a 4 (MC 4)
//   as linhas são as dos M tokens do passo, carregadas uma vez por tarefa; slots de 5 a 8 tokens em duas passadas, relendo o
//   peso: a conta de cada token é a mesma), down VALU até 8 tokens (10.240 B; com M de 2 a 4, dois buffers de 4
//   linhas em anel, 10.240 B),
//   gate+up WMMA na fatia KC = 64 da F3 (8.192 B), down WMMA na fatia KC = 128 (16.384 B; a F3 usa 320 = 40 KB, e a
//   soma por grupo de 32 segue na mesma ordem crescente de K), tabela de slots 12.564 B;
// - nos corpos em anel (M 2..4) as linhas de x e de h na LDS ficam transpostas por fileira de L grupos
//   (mw_posicao_lds<L>), para as L lanes de uma ds_load_b128 lerem uint4 vizinhos sem conflito de banco; os outros
//   corpos mantêm o leiaute natural;
// - o router da F3 lia x FP32 da LDS (MG·10 KB); aqui lê o BF16 da global (L2), mesma ordem de soma.
//
// Registradores: cada corpo é uma função fora de linha que só usa os VGPR que a ABI não manda salvar (v0–v39 e os
// blocos de 8 entre os salvos pelo chamado; ~144), por isso 0 scratch: endereços dos vínculos e campos da tabela em
// SGPR (readfirstlane), gate e up em cadeias separadas no VALU, WMMA com 1 ladrilho de 16 tokens por passada no
// gate+up e 2 no down, e sched_barrier por grupo para o compilador não antecipar as leituras de LDS de todos.
//
// Leiautes: banco MXFP4 no leiaute ladrilho da F3 (L = 8 lanes por linha no gate/up, L = 4 no down; conversão de host,
// F1), peso U8 [513][N][K/2] e escala E8M0 U8 [513][N][K/32] em bindings TipoDado::FP8 (largura 1 byte); h FP16
// [M·11][640] permutado num binding BF16 (largura 2 bytes); tabela de slots (f3moe::TabelaSlots) num binding I32.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por moe_composto_device.h dentro de megakernel::operadores, antes de validar_moe_composto; as
//   primitivas (::f3moe) e o roteador (::candidato) entram no topo do persistente.hip, fora de namespace. O despacho
//   (moe_despacho_corpos.inc: executar() e o laço do programa estático) chama executar_moe_w4a16 quando
//   moe_w4a16_forma(c,t) aceita a tarefa.
//   O MoE em lote real (formas por vagas B7.1a/b) é propriedade do modelo: propriedades_modelo::LOTE_REAL_MOE e
//   LOTE_REAL_MOE_UNIFICADO, ligadas no Qwen3.8-Flash-Next e desligadas no Qwen4-35B-A3B. Os corpos por vagas ficam
//   declarados sem condicional (templates e funções fora de linha que, sem chamada, não geram código) e o
//   reconhecimento das formas e o despacho testam a propriedade com `if constexpr`. Só o persistente inclui este
//   arquivo; a DLL não tem lote real.
#pragma once

// Já incluído no escopo global pelo persistente.hip antes deste arquivo (que entra dentro de megakernel::operadores):
// aqui o #pragma once o torna nulo, e os usos vão qualificados por ::propriedades_modelo.
#include "modelos/propriedades_modelo.h"
static_assert(!::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO || ::propriedades_modelo::LOTE_REAL_MOE,
              "propriedades_modelo::LOTE_REAL_MOE_UNIFICADO requires LOTE_REAL_MOE (the unified table and mw_sel_vaga only "
              "exist in the slot-based shape of B7.1)");

static_assert(candidato::BLOCO==128,"router: the core runs the task in a 128-thread CTA");
static_assert(candidato::LDS_BYTES<=MK_LDS_COMPART_BYTES-16,"router: LDS inside the arena (final 16 B of the core)");
static_assert(::f3moe::OCULTO*2<=LDS_FOLHA_BYTES,"router M_LDS=4: 4th BF16 row in FOLHA");

constexpr uint32_t MW_M_MAX=uint32_t(::f3moe::M_MAX);                  // tokens por passo (prefill em blocos de 64)
constexpr uint32_t MW_MC_VALU=8;                                        // MC_VALU da F3: n_tok ≤ 8 VALU, > 8 WMMA
constexpr int MW_L_GATE_UP=8,MW_L_DOWN=4;                               // lanes por linha (L_GATE_UP/L_DOWN da F3)
constexpr int MW_KC_GATE_UP=64,MW_KC_DOWN=128;                          // fatias de K dos corpos WMMA
constexpr uint64_t MW_TAB_I32=sizeof(::f3moe::TabelaSlots)/4;           // elementos I32 do binding da tabela
constexpr uint64_t MW_TRAB_BYTES_ROTEADOR=(candidato::BYTES_TRABALHO+127)/128*128;  // área do roteador (alinhada)
constexpr uint64_t MW_TRAB_F32=(MW_TRAB_BYTES_ROTEADOR+128)/4;          // + linha do contador do core
constexpr uint64_t MW_BANCO_W=uint64_t(::f3moe::N_EXPERTS+1)*::f3moe::BYTES_PESO;
constexpr uint64_t MW_BANCO_S=uint64_t(::f3moe::N_EXPERTS+1)*::f3moe::BYTES_ESCALA;
constexpr uint32_t MW_TPW_MAX=40;                                       // ladrilhos por wave num item VALU
static_assert(sizeof(::f3moe::TabelaSlots)%4==0,"table in 4 B words");
using MwGeoGateUp=::f3moe::Geometria<::f3moe::OCULTO,::f3moe::INTER,MW_L_GATE_UP>;
using MwGeoDown=::f3moe::Geometria<::f3moe::INTER,::f3moe::OCULTO,MW_L_DOWN>;
static_assert(3*::f3moe::OCULTO*2<=MK_LDS_COMPART_BYTES && ::f3moe::OCULTO*2<=LDS_FOLHA_BYTES,
              "gate+up VALU: 3 FP16 rows in the arena and the 4th in FOLHA");
static_assert(MW_MC_VALU*::f3moe::INTER*2<=MK_LDS_COMPART_BYTES,"VALU down: 8 rows of h in the arena");
static_assert(::f3moe::M_MAX*MW_KC_GATE_UP*2<=MK_LDS_COMPART_BYTES && ::f3moe::M_MAX*MW_KC_DOWN*2<=MK_LDS_COMPART_BYTES,
              "WMMA slices in the arena");

/**
 * Tipo de dado do binding do acesso k da tarefa (0 se o buffer não existe).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param k acesso
 * @return uint32_t TipoDado
 * @llmdoc Só descritor (imutável no lançamento).
 */
__device__ inline uint32_t mw_dtype(const ConfigRuntime& c,const TarefaGPU& t,uint32_t k) {
    const auto& a=c.acessos[t.acessos_inicio+k];
    return a.buffer<c.nbuffers ? c.vinculos[a.buffer].dtype : 0u;
}

/**
 * Partes da forma por vagas do ROTEADOR MoE W4A16 (CORPO 40, B7.1a): M = 4 com 7 * V acessos (V = 2, 3 ou 4).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 na forma B1
 * @llmdoc B7.1a: lê W_gate BF16 uma única vez para todas as V vagas (8/12/16 tokens) via streaming KT=256 em LDS (δ = 0).
 *   Só reconhece a forma quando propriedades_modelo::LOTE_REAL_MOE vale (Qwen3.8-Flash-Next); no Qwen4 devolve 0.
 */
__device__ inline uint32_t moe_roteador_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    if constexpr(::propriedades_modelo::LOTE_REAL_MOE) {
        if(t.opcode==uint32_t(Opcode::MOE_ROTEAR) && parametro(c,t,Parametro::M)==4u &&
           (t.acessos_quantidade==14u || t.acessos_quantidade==21u || t.acessos_quantidade==28u))
            return t.acessos_quantidade/7u;
    } else {
        (void)c;(void)t;
    }
    return 0u;
}

/**
 * Partes da forma por vagas do GATE_UP MoE W4A16 (CORPO 43, B7.1b): M = 4 com 7 * V acessos (V = 2, 3 ou 4).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 na forma B1
 * @llmdoc B7.1b: funde shared_expert e experts roteados compartilhados entre V vagas usando TabelaSlots unificada em tabela[0].
 *   Só reconhece a forma quando propriedades_modelo::LOTE_REAL_MOE_UNIFICADO vale (Qwen3.8-Flash-Next); no Qwen4
 *   devolve 0.
 */
__device__ inline uint32_t moe_gate_up_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
        if(t.opcode==uint32_t(Opcode::GEMM) && parametro(c,t,Parametro::M)==4u &&
           (t.acessos_quantidade==14u || t.acessos_quantidade==21u || t.acessos_quantidade==28u))
            return t.acessos_quantidade/7u;
    } else {
        (void)c;(void)t;
    }
    return 0u;
}

/**
 * Partes da forma por vagas do DOWN MoE W4A16 (CORPO 45, B7.1b): M = 4 com 5 * V acessos (V = 2, 3 ou 4).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 na forma B1
 * @llmdoc B7.1b: executa o down MXFP4 sobre a TabelaSlots unificada em tabela[0], lendo h[0..V-1] e gravando y_slot[0..V-1].
 *   Só reconhece a forma quando propriedades_modelo::LOTE_REAL_MOE_UNIFICADO vale (Qwen3.8-Flash-Next); no Qwen4
 *   devolve 0.
 */
__device__ inline uint32_t moe_down_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
        if(t.opcode==uint32_t(Opcode::GEMM) && parametro(c,t,Parametro::M)==4u &&
           (t.acessos_quantidade==10u || t.acessos_quantidade==15u || t.acessos_quantidade==20u))
            return t.acessos_quantidade/5u;
    } else {
        (void)c;(void)t;
    }
    return 0u;
}

/**
 * Partes da forma por vagas do COMBINAR MoE W4A16 (CORPO 46, B7.1b): M = 4 com 3 * V acessos (V = 2, 3 ou 4).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 na forma B1
 * @llmdoc B7.1b: soma as 11 linhas compactas da TabelaSlots unificada (tabela[0]) a partir de y_slot[0..V-1] para y[0..V-1].
 *   Só reconhece a forma quando propriedades_modelo::LOTE_REAL_MOE_UNIFICADO vale (Qwen3.8-Flash-Next); no Qwen4
 *   devolve 0.
 */
__device__ inline uint32_t moe_combinar_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
        if(t.opcode==uint32_t(Opcode::MOE_REDUZIR) && parametro(c,t,Parametro::M)==4u &&
           (t.acessos_quantidade==6u || t.acessos_quantidade==9u || t.acessos_quantidade==12u))
            return t.acessos_quantidade/3u;
    } else {
        (void)c;(void)t;
    }
    return 0u;
}

/**
 * Forma W4A16 da tarefa MoE.
 *
 * @param c configuração do runtime
 * @param t tarefa (CORPO 40..59)
 * @return bool a tarefa é do MoE W4A16 do gfx1151
 * @llmdoc 40 MOE_ROTEAR com 7 acessos (ou 7*V na forma por vagas B7.1a) e tabela I32 no a6; 43 GEMM com 7 acessos
 *   (ou 7*V na forma por vagas B7.1b), tabela I32 no a1 e escala FP8 no a3; 45 GEMM com 5 acessos (ou 5*V), tabela
 *   I32 no a0 e escala FP8 no a3; 46 MOE_REDUZIR com 3 acessos (ou 3*V) e tabela I32 no a0.
 */
__device__ inline bool moe_w4a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t o=t.opcode,n=t.acessos_quantidade,i32=uint32_t(TipoDado::I32),fp8=uint32_t(TipoDado::FP8);
    switch(parametro(c,t,Parametro::CORPO)) {
    case 40: return o==uint32_t(Opcode::MOE_ROTEAR) && (n==7 || moe_roteador_partes(c,t)!=0u) && mw_dtype(c,t,6)==i32;
    case 43: return o==uint32_t(Opcode::GEMM) && (n==7 || moe_gate_up_partes(c,t)!=0u) && mw_dtype(c,t,1)==i32 && mw_dtype(c,t,3)==fp8;
    case 45: return o==uint32_t(Opcode::GEMM) && (n==5 || moe_down_partes(c,t)!=0u) && mw_dtype(c,t,0)==i32 && mw_dtype(c,t,3)==fp8;
    case 46: return o==uint32_t(Opcode::MOE_REDUZIR) && (n==3 || moe_combinar_partes(c,t)!=0u) && mw_dtype(c,t,0)==i32;
    default: return false;
    }
}

/**
 * Base do binding alinhada a 16 B (as cargas b128 dos corpos).
 *
 * @param c configuração do runtime
 * @param a acesso
 * @return bool endereço múltiplo de 16
 * @llmdoc Os spans são conferidos por u5_span.
 */
__device__ inline bool mw_alinhado(const ConfigRuntime& c,const AcessoGPU& a) {
    return !(c.vinculos[a.buffer].endereco&15u);
}

/**
 * Banco MXFP4 (peso e escala de uma matriz) com os spans inteiros e readonly.
 *
 * @param c configuração do runtime
 * @param w acesso do peso (FP8 = U8, 513 blocos de 819.200 B)
 * @param s acesso da escala (FP8 = U8, 513 blocos de 51.200 B)
 * @return bool bindings conferem
 * @llmdoc O leiaute ladrilho é responsabilidade do host (F1).
 */
__device__ inline bool mw_banco(const ConfigRuntime& c,const AcessoGPU& w,const AcessoGPU& s) {
    return u5_span(c,w,1,TipoDado::FP8,0,MW_BANCO_W,MW_BANCO_W,1) && mw_alinhado(c,w) &&
           u5_span(c,s,1,TipoDado::FP8,0,MW_BANCO_S,MW_BANCO_S,1);
}

/**
 * Contrato das tarefas MoE W4A16 (só descritor).
 *
 * @param c configuração do runtime
 * @param t tarefa aceita por moe_w4a16_forma
 * @return bool forma, partição e bindings conferem
 * @llmdoc Parâmetro M = 1..64 em todas; blockDim 128.
 *   40 ROTEADOR (inicio = bloco < blocos(M), quantidade = blocos(M)): a0 x BF16 [M·2560] (início 0), a1 router BF16
 *     readonly [512·2560], a2 shared_expert_gate BF16 readonly [2560], a3 trabalho F32 leitura+escrita (modo 3)
 *     [MW_TRAB_F32], a4 ids I32 [M·10], a5 pesos F32 [M·10], a6 tabela I32 [MW_TAB_I32] (gravações);
 *   43 GATE_UP (inicio = p < quantidade = P, TAMANHO = ladrilhos por wave 1..40): a0 x BF16 [M·2560], a1 tabela I32,
 *     a2/a3 gate peso/escala FP8, a4/a5 up peso/escala FP8, a6 h BF16 [M·11·640] (gravação);
 *   45 DOWN (idem): a0 tabela I32, a1 h BF16 [M·11·640], a2/a3 down peso/escala FP8, a4 y_slot F32 [M·11·2560];
 *   46 COMBINAR (cabeca = token < M, inicio + quantidade ≤ 2560): a0 tabela I32, a1 y_slot F32 [M·11·2560],
 *     a2 y F32 com o span (cabeca·2560 + inicio, quantidade) num binding [M·2560].
 */
__device__ inline bool contrato_moe_w4a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),H=::f3moe::OCULTO,I=::f3moe::INTER,K=::f3moe::TOPK;
    const uint64_t linhas=m*::f3moe::LINHAS_TOKEN;
    if(m<1 || m>MW_M_MAX || blockDim.x!=128u)return false;
    switch(parametro(c,t,Parametro::CORPO)) {
    case 40: {
        const uint32_t partes=moe_roteador_partes(c,t);
        const uint32_t nv=partes ? partes : 1u;
        if(t.inicio>=candidato::blocos(uint32_t(m)) || t.quantidade!=candidato::blocos(uint32_t(m)) ||
           t.acessos_quantidade!=nv*7u)return false;
        for(uint32_t v0=0;v0<nv;++v0) {
            const auto* av=a+v0*7u;
            if(!(u5_span(c,av[0],1,TipoDado::BF16,0,m*H,0,0) && mw_alinhado(c,av[0]) &&
                 u5_span(c,av[1],1,TipoDado::BF16,0,::f3moe::N_EXPERTS*H,::f3moe::N_EXPERTS*H,1) && mw_alinhado(c,av[1]) &&
                 u5_span(c,av[2],1,TipoDado::BF16,0,H,H,1) && mw_alinhado(c,av[2]) &&
                 u5_span(c,av[3],3,TipoDado::F32,0,MW_TRAB_F32,MW_TRAB_F32,0) && mw_alinhado(c,av[3]) &&
                 u5_span(c,av[4],2,TipoDado::I32,0,m*K,0,0) && u5_span(c,av[5],2,TipoDado::F32,0,m*K,0,0) &&
                 u5_span(c,av[6],2,TipoDado::I32,0,MW_TAB_I32,MW_TAB_I32,0) && mw_alinhado(c,av[6])))
                return false;
            if(v0>0) {
                if(av[1].buffer!=a[1].buffer || av[2].buffer!=a[2].buffer)return false;
                for(uint32_t j=0;j<v0;++j) {
                    const auto* aj=a+j*7u;
                    if(av[3].buffer==aj[3].buffer || av[4].buffer==aj[4].buffer ||
                       av[5].buffer==aj[5].buffer || av[6].buffer==aj[6].buffer)return false;
                }
            }
        }
        return true;
    }
    case 43: {
        const uint32_t partes=moe_gate_up_partes(c,t);
        const uint32_t nv=partes ? partes : 1u;
        if(t.quantidade<1 || t.inicio>=t.quantidade || parametro(c,t,Parametro::TAMANHO)<1 ||
           parametro(c,t,Parametro::TAMANHO)>MW_TPW_MAX || t.acessos_quantidade!=nv*7u)return false;
        for(uint32_t v0=0;v0<nv;++v0) {
            const auto* av=a+v0*7u;
            if(!(u5_span(c,av[0],1,TipoDado::BF16,0,m*H,0,0) && mw_alinhado(c,av[0]) &&
                 u5_span(c,av[1],1,TipoDado::I32,0,MW_TAB_I32,MW_TAB_I32,0) && mw_alinhado(c,av[1]) &&
                 mw_banco(c,av[2],av[3]) && mw_banco(c,av[4],av[5]) &&
                 u5_span(c,av[6],2,TipoDado::BF16,0,linhas*I,0,0) && mw_alinhado(c,av[6])))
                return false;
            if(v0>0) {
                if(av[2].buffer!=a[2].buffer || av[3].buffer!=a[3].buffer ||
                   av[4].buffer!=a[4].buffer || av[5].buffer!=a[5].buffer)return false;
                for(uint32_t j=0;j<v0;++j) {
                    const auto* aj=a+j*7u;
                    if(av[1].buffer==aj[1].buffer || av[6].buffer==aj[6].buffer)return false;
                }
            }
        }
        return true;
    }
    case 45: {
        const uint32_t partes=moe_down_partes(c,t);
        const uint32_t nv=partes ? partes : 1u;
        if(t.quantidade<1 || t.inicio>=t.quantidade || parametro(c,t,Parametro::TAMANHO)<1 ||
           parametro(c,t,Parametro::TAMANHO)>MW_TPW_MAX || t.acessos_quantidade!=nv*5u)return false;
        for(uint32_t v0=0;v0<nv;++v0) {
            const auto* av=a+v0*5u;
            if(!(u5_span(c,av[0],1,TipoDado::I32,0,MW_TAB_I32,MW_TAB_I32,0) && mw_alinhado(c,av[0]) &&
                 u5_span(c,av[1],1,TipoDado::BF16,0,linhas*I,0,0) && mw_alinhado(c,av[1]) && mw_banco(c,av[2],av[3]) &&
                 u5_span(c,av[4],2,TipoDado::F32,0,linhas*H,0,0)))
                return false;
            if(v0>0) {
                if(av[2].buffer!=a[2].buffer || av[3].buffer!=a[3].buffer)return false;
                for(uint32_t j=0;j<v0;++j) {
                    const auto* aj=a+j*5u;
                    if(av[0].buffer==aj[0].buffer || av[1].buffer==aj[1].buffer || av[4].buffer==aj[4].buffer)
                        return false;
                }
            }
        }
        return true;
    }
    case 46: {
        const uint32_t partes=moe_combinar_partes(c,t);
        const uint32_t nv=partes ? partes : 1u;
        if(t.cabeca<0 || uint64_t(t.cabeca)>=m || t.quantidade<1 || uint64_t(t.inicio)+t.quantidade>H ||
           t.acessos_quantidade!=nv*3u)return false;
        for(uint32_t v0=0;v0<nv;++v0) {
            const auto* av=a+v0*3u;
            if(!(u5_span(c,av[0],1,TipoDado::I32,0,MW_TAB_I32,MW_TAB_I32,0) && mw_alinhado(c,av[0]) &&
                 u5_span(c,av[1],1,TipoDado::F32,0,linhas*H,0,0) &&
                 u5_span(c,av[2],2,TipoDado::F32,uint64_t(t.cabeca)*H+t.inicio,t.quantidade,m*H,0)))
                return false;
            if(v0>0) {
                for(uint32_t j=0;j<v0;++j) {
                    const auto* aj=a+j*3u;
                    if(av[1].buffer==aj[1].buffer || av[2].buffer==aj[2].buffer)return false;
                }
            }
        }
        return true;
    }
    default: return false;
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
/**
 * Endereço de device do binding do acesso k.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param k acesso
 * @return ponteiro tipado (base do binding; os contratos fixam início 0, salvo o y do COMBINAR)
 * @llmdoc Ponteiro comum (nunca const __restrict__): tabela, h e y_slot são gravados por outras CTAs no passo. O
 *   endereço é o mesmo em todas as lanes e vai para SGPR (readfirstlane das duas metades): sem isso o compilador o
 *   mantém em VGPR (vem de uma carga flat do descritor) e cada carga do corpo pede um endereço de 64 bits em VGPR.
 */
template<class T> __device__ __forceinline__ T* mw_ptr(const ConfigRuntime& c,const TarefaGPU& t,uint32_t k) {
    const uint64_t e=c.vinculos[c.acessos[t.acessos_inicio+k].buffer].endereco;
    const uint64_t u=uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(e))))|
                     (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(e>>32))))<<32);
    return reinterpret_cast<T*>(u);
}

/**
 * BF16 (bits) → FP32 exato.
 *
 * @param b bits nos 16 bits baixos
 * @return float
 * @llmdoc O valor que a primitiva isolada recebe em FP32.
 */
__device__ __forceinline__ float mw_bf16(uint32_t b) { return __uint_as_float(b<<16); }

/**
 * Valor uniforme da CTA (campo da tabela de slots) em SGPR.
 *
 * @param v valor lido por todas as lanes do mesmo endereço
 * @return o valor da primeira lane ativa
 * @llmdoc Sem ele o expert e a base do slot ficam em VGPR e cada carga do peso pede um endereço de 64 bits em VGPR
 *   (20 pares por ladrilho); com ele a carga usa saddr + deslocamento de 32 bits.
 */
__device__ __forceinline__ uint32_t mw_uniforme(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }

/**
 * Converte 8 BF16 consecutivos (elementos 8q..8q+7) para o bloco FP16 permutado da LDS da F3.
 *
 * @param u os 8 BF16 (uint4)
 * @return bloco [x0,x4,x1,x5,x2,x6,x3,x7] em FP16 RNE
 * @llmdoc O mesmo par (a.k, c.k) de f3moe::carregar_x_fp16, com a = elementos 0..3 e c = 4..7.
 */
__device__ __forceinline__ uint4 mw_bloco_fp16(const uint4 u) {
    using ::f3moe::meio2;
    const meio2 p0={(_Float16)mw_bf16(u.x&0xffffu),(_Float16)mw_bf16(u.z&0xffffu)};
    const meio2 p1={(_Float16)mw_bf16(u.x>>16),(_Float16)mw_bf16(u.z>>16)};
    const meio2 p2={(_Float16)mw_bf16(u.y&0xffffu),(_Float16)mw_bf16(u.w&0xffffu)};
    const meio2 p3={(_Float16)mw_bf16(u.y>>16),(_Float16)mw_bf16(u.w>>16)};
    return make_uint4(__builtin_bit_cast(uint32_t,p0),__builtin_bit_cast(uint32_t,p1),
                      __builtin_bit_cast(uint32_t,p2),__builtin_bit_cast(uint32_t,p3));
}

/**
 * Posição, na linha da LDS dos corpos em anel (x do gate+up, h do down), do bloco de 8 elementos u = 4·g + d.
 *
 * @tparam L lanes por linha do corpo (MW_L_GATE_UP = 8, MW_L_DOWN = 4): a lane lado lê os grupos g ≡ lado (mod L)
 * @param u bloco natural na linha (uint4; grupo g = u / 4, bloco d = u % 4 do grupo)
 * @return índice do uint4 na linha da LDS: (g / L)·4L + d·L + g % L
 * @llmdoc Leiaute transposto por fileira de L grupos: numa ds_load_b128 do corpo (fileira q, bloco d e token fixos)
 *   as L lanes lado leem L uint4 vizinhos (128 B no gate+up, 64 B no down), sem conflito de banco. No leiaute
 *   natural (4g + d) as mesmas L lanes ficavam a 64 B uma da outra: no gate+up só 2 posições distintas por linha de
 *   128 B dos 32 bancos (conflito de 4 vias), no down 2 de 4 (2 vias). É uma bijeção dentro da linha (os grupos da
 *   linha, 80 no gate+up e 20 no down, são múltiplo de L): cada (g, d) guarda o mesmo valor, só em outro lugar.
 */
template<int L> __device__ __forceinline__ uint32_t mw_posicao_lds(uint32_t u) {
    const uint32_t g=u>>2,d=u&3u;
    return (g/uint32_t(L))*(4u*L)+d*uint32_t(L)+g%uint32_t(L);
}

/**
 * Início, na linha da LDS dos corpos em anel, do grupo g = lado + L·q (o bloco d fica em + d·L).
 *
 * @tparam L lanes por linha do corpo
 * @param q fileira (passo do anel, g / L)
 * @param lado lane na linha (g % L, 0..L−1)
 * @return índice do uint4 do bloco 0 do grupo; produto_grupo<L> lê os blocos a passo L
 * @llmdoc mw_posicao_lds<L>(4g) com g = lado + L·q, escrito por (q, lado) para o deslocamento q·4L·16 B sair
 *   imediato da ds_load_b128 e a base da lane ficar só com o lado.
 */
template<int L> __device__ __forceinline__ int mw_grupo_lds(int q,int lado) { return q*4*L+lado; }

/**
 * Carrega na LDS, em FP16 permutado, x dos tokens de um slot (blocos de 8 de [k0, k0 + 8·nb)).
 *
 * @param linha destino da linha j (LDS)
 * @param x ativação BF16 [M][2560]
 * @param tok tokens (posição j → token)
 * @param n tokens válidos; as linhas n..linhas−1 recebem zero
 * @param linhas linhas a preencher
 * @param nb blocos de 8 por linha
 * @param k0 primeiro elemento
 * @return void
 * @llmdoc f3moe::carregar_x_fp16 com x BF16; o destino da linha vem do chamador (arena ou FOLHA).
 */
template<class Linha>
__device__ __forceinline__ void mw_carregar_x(Linha linha,const uint16_t* x,const uint8_t* tok,int n,int linhas,
                                              int nb,int k0) {
    for(int i=threadIdx.x;i<linhas*nb;i+=blockDim.x) {
        const int j=i/nb,q=i%nb;
        uint4 r=make_uint4(0,0,0,0);
        if(j<n) r=mw_bloco_fp16(*reinterpret_cast<const uint4*>(x+size_t(tok[j])*::f3moe::OCULTO+k0+q*8));
        linha(j)[q]=r;
    }
}

/**
 * Último de `total` blocos do core a passar pelo contador da linha do core na área de trabalho.
 *
 * @param trab área de trabalho (binding a3 do ROTEADOR)
 * @param total blocos
 * @return bool este bloco é o último (as gravações dos outros visíveis)
 * @llmdoc O mesmo protocolo de candidato::ultimo_bloco (fence, barreira, acq_rel de agente, zera, acquire), com a
 *   marca nos 16 B finais da arena (o roteador já devolveu a LDS).
 */
__device__ __forceinline__ bool mw_ultimo(float* trab,uint32_t total) {
    uint32_t* contador=reinterpret_cast<uint32_t*>(reinterpret_cast<unsigned char*>(trab)+MW_TRAB_BYTES_ROTEADOR);
    return candidato::ultimo_bloco(contador,total,reinterpret_cast<uint32_t*>(mk_lds_compart+MK_LDS_COMPART_BYTES-16));
}

/**
 * Tabela de slots a partir de ids e pesos, com o gate do compartilhado (cauda do core no último ROTEADOR).
 *
 * @param c configuração do runtime
 * @param t tarefa ROTEADOR (a0 x BF16, a2 shared_expert_gate BF16, a4 ids, a5 pesos, a6 tabela)
 * @return void
 * @llmdoc O texto da tabela do corpo_topk da F3 com 4 waves (mesmos inteiros, mesma ordem): máscara de 64 bits por
 *   expert (atomicOr na LDS), compactação pela wave 0 com ballot de 32 e soma prefixa por DPP row_shr, posições e
 *   linhas compactas em paralelo. O logit do gate é o da linha 512 do corpo_router (cadeia de 80 fmaf por lane na
 *   ordem das 10 cargas, somar_grupo<32>) e o gate 1/(1 + expf(−logit)); as 20 cargas b128 do token e as de ids/pesos
 *   saem juntas antes da cadeia (esta tabela é a cauda serial de toda camada MoE). LDS: 12.564 B da arena. Os ponteiros
 *   nascem aqui dos vínculos (FLAT-GLOBAL: global_load, não flat_load; por argumento a função fora de linha perderia
 *   o espaço de endereço).
 */
/**
 * Alinha um deslocamento em bytes ao múltiplo de 16 seguinte.
 *
 * @param b deslocamento em bytes
 * @return constexpr uint32_t deslocamento alinhado a 16 B
 * @llmdoc A2.3: evita literais de deslocamento na LDS de mw_montar_tabela (compatível com Qwen3.8 e Qwen4).
 */
constexpr uint32_t mw_alinhar16(uint32_t b) { return (b + 15u) & ~15u; }

/**
 * Tabela de slots (e, quando COM_CAUDA = true, a própria cauda top-k fundida) com o gate do compartilhado e
 * compactação opcional em 4 waves.
 *
 * @tparam COM_CAUDA true = executa softmax + top-TOPK a partir dos logits da área de trabalho sem reler ids/pesos da
 *   VRAM (A2.3 fundido atrás de 1 barreira); false = lê ids/pesos já publicados na VRAM (caminho legado)
 * @param c configuração do runtime
 * @param t tarefa ROTEADOR (a0 x BF16, a2 shared_expert_gate BF16, a4 ids, a5 pesos, a6 tabela)
 * @param er entradas do roteador (usadas quando COM_CAUDA = true)
 * @return void
 * @llmdoc A2.3: elimina a 2ª barreira atômica global (mw_ultimo) e a releitura global de ids/pesos; com
 *   N_EXPERTS % 128 == 0, paraleliza a compactação em 4 waves produzindo exatamente os mesmos bytes de TabelaSlots
 *   (δ = 0). Deslocamentos em mk_lds_compart derivados de dimensoes_modelo::*.
 */
template<bool COM_CAUDA>
__device__ __forceinline__ void mw_montar_tabela_impl(const ConfigRuntime& c,const TarefaGPU& t,
                                                      const roteador::EntradaRoteador& er,uint32_t base_acesso=0u) {
    using namespace ::f3moe;
    const uint32_t M=uint32_t(parametro(c,t,Parametro::M));
    const uint16_t* x=mw_ptr<const uint16_t>(c,t,base_acesso+0u);
    const uint16_t* ws=mw_ptr<const uint16_t>(c,t,base_acesso+2u);
    int32_t* ids=mw_ptr<int32_t>(c,t,base_acesso+4u);
    float* pesos=mw_ptr<float>(c,t,base_acesso+5u);
    TabelaSlots* tab=mw_ptr<TabelaSlots>(c,t,base_acesso+6u);
    constexpr uint32_t OFF_MASCARA=0u;
    constexpr uint32_t OFF_SLOT_DE=mw_alinhar16(OFF_MASCARA+uint32_t(N_EXPERTS)*8u);
    constexpr uint32_t OFF_BASE_DE=mw_alinhar16(OFF_SLOT_DE+uint32_t(N_EXPERTS)*2u);
    constexpr uint32_t OFF_IDS_L=mw_alinhar16(OFF_BASE_DE+uint32_t(N_EXPERTS+1)*4u);
    constexpr uint32_t OFF_PESOS_L=mw_alinhar16(OFF_IDS_L+uint32_t(M_MAX)*uint32_t(TOPK)*4u);
    constexpr uint32_t OFF_GATE_L=mw_alinhar16(OFF_PESOS_L+uint32_t(M_MAX)*uint32_t(TOPK)*4u);
    constexpr uint32_t OFF_META=mw_alinhar16(OFF_GATE_L+uint32_t(M_MAX)*4u);
    constexpr uint32_t OFF_FIM=OFF_META+48u;
    static_assert(OFF_FIM<=MK_LDS_COMPART_BYTES-16,"slot table + metadata of the 4 waves fits in the arena");
    unsigned char* l=mk_lds_compart;
    unsigned long long* mascara=reinterpret_cast<unsigned long long*>(l+OFF_MASCARA);
    int16_t* slot_de=reinterpret_cast<int16_t*>(l+OFF_SLOT_DE);
    uint32_t* base_de=reinterpret_cast<uint32_t*>(l+OFF_BASE_DE);
    int (*ids_l)[TOPK]=reinterpret_cast<int (*)[TOPK]>(l+OFF_IDS_L);
    float (*pesos_l)[TOPK]=reinterpret_cast<float (*)[TOPK]>(l+OFF_PESOS_L);
    float* gate_l=reinterpret_cast<float*>(l+OFF_GATE_L);
    uint32_t* n_onda=reinterpret_cast<uint32_t*>(l+OFF_META);
    uint32_t* base_onda=reinterpret_cast<uint32_t*>(l+OFF_META+16u);
    uint32_t* n_l=reinterpret_cast<uint32_t*>(l+OFF_META+32u);
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    for(int i=threadIdx.x;i<N_EXPERTS;i+=blockDim.x)mascara[i]=0;
    __syncthreads();
    const float* lgb=COM_CAUDA ? candidato::logits(er) : nullptr;
    for(uint32_t m=onda;m<M;m+=blockDim.x/32) {
        if constexpr(COM_CAUDA) {
            // Executa cauda_token antes de carregar vs/us do shared_expert_gate para manter lifetimes disjuntos (0 spill)
            int escolhido_i[TOPK];
            float escolhido_v[TOPK];
            float soma_top=0.f;
            candidato::cauda_token(lgb+size_t(m)*N_EXPERTS,uint32_t(lane),escolhido_i,escolhido_v,soma_top);
            #pragma unroll
            for(int k=0;k<TOPK;++k) {
                if(lane==k) {
                    const int ei=escolhido_i[k];
                    const float pi=escolhido_v[k]/soma_top;
                    ids[m*TOPK+k]=ei;
                    pesos[m*TOPK+k]=pi;
                    ids_l[m][k]=ei;
                    pesos_l[m][k]=pi;
                    atomicOr(&mascara[ei],1ull<<m);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        const uint4* xm=reinterpret_cast<const uint4*>(x+size_t(m)*OCULTO);
        const uint4* wv=reinterpret_cast<const uint4*>(ws);
        uint4 vs[::f3moe::OCULTO/256],us[::f3moe::OCULTO/256];
        #pragma unroll
        for(int ci=0;ci<::f3moe::OCULTO/256;++ci) {
            vs[ci]=wv[ci*32+lane];
            us[ci]=xm[ci*32+lane];
        }
        if constexpr(!COM_CAUDA) {
            const int kl=lane<TOPK ? lane : TOPK-1;
            const int e_lane=ids[m*TOPK+kl];
            const float peso_lane=pesos[m*TOPK+kl];
            if(lane<TOPK) {
                ids_l[m][lane]=e_lane;
                pesos_l[m][lane]=peso_lane;
                atomicOr(&mascara[e_lane],1ull<<m);
            }
        }
        float s=0.f;
        #pragma unroll
        for(int ci=0;ci<::f3moe::OCULTO/256;++ci) {
            const uint4 v=vs[ci],u=us[ci];
            s=fmaf(__uint_as_float(v.x<<16),mw_bf16(u.x&0xffffu),s);
            s=fmaf(__uint_as_float(v.x&0xffff0000u),mw_bf16(u.x>>16),s);
            s=fmaf(__uint_as_float(v.y<<16),mw_bf16(u.y&0xffffu),s);
            s=fmaf(__uint_as_float(v.y&0xffff0000u),mw_bf16(u.y>>16),s);
            s=fmaf(__uint_as_float(v.z<<16),mw_bf16(u.z&0xffffu),s);
            s=fmaf(__uint_as_float(v.z&0xffff0000u),mw_bf16(u.z>>16),s);
            s=fmaf(__uint_as_float(v.w<<16),mw_bf16(u.w&0xffffu),s);
            s=fmaf(__uint_as_float(v.w&0xffff0000u),mw_bf16(u.w>>16),s);
        }
        s=somar_grupo<32>(s);
        if(lane==0)gate_l[m]=1.f/(1.f+expf(-s));
    }
    __syncthreads();
    if constexpr(N_EXPERTS%128==0) {
        constexpr int Q_POR_ONDA=N_EXPERTS/128;
        unsigned long long mk_r[Q_POR_ONDA];
        uint32_t cnt_r[Q_POR_ONDA],pos_loc[Q_POR_ONDA],base_loc[Q_POR_ONDA];
        uint32_t n_w=0,base_w=0;
        #pragma unroll
        for(int q=0;q<Q_POR_ONDA;++q) {
            const int e=(onda*Q_POR_ONDA+q)*32+lane;
            const unsigned long long mk=mascara[e];
            const uint32_t cnt=__popcll(mk);
            const uint32_t bal=__builtin_amdgcn_ballot_w32(mk!=0);
            const uint32_t pos=n_w+__builtin_amdgcn_mbcnt_lo(bal,0);
            uint32_t inc=cnt;
            inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x111,0xf,0xf,false));
            inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x112,0xf,0xf,false));
            inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x114,0xf,0xf,false));
            inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x118,0xf,0xf,false));
            const uint32_t linha0=__builtin_amdgcn_readlane(inc,15);
            if(lane>=16)inc+=linha0;
            mk_r[q]=mk;
            cnt_r[q]=cnt;
            pos_loc[q]=pos;
            base_loc[q]=base_w+inc-cnt;
            n_w+=__popc(bal);
            base_w+=__builtin_amdgcn_readlane(inc,31);
        }
        if(lane==0) {
            n_onda[onda]=n_w;
            base_onda[onda]=base_w;
        }
        __syncthreads();
        uint32_t off_n=0,off_base=0,n_total=0,base_total=0;
        #pragma unroll
        for(int u=0;u<4;++u) {
            const uint32_t nu=n_onda[u],bu=base_onda[u];
            if(u<onda) { off_n+=nu; off_base+=bu; }
            n_total+=nu;
            base_total+=bu;
        }
        #pragma unroll
        for(int q=0;q<Q_POR_ONDA;++q) {
            if(mk_r[q]!=0) {
                const int e=(onda*Q_POR_ONDA+q)*32+lane;
                const uint32_t pos=off_n+pos_loc[q];
                const uint32_t bs=off_base+base_loc[q];
                Slot& s=tab->slot[pos];
                s.expert=e;
                s.n_tok=cnt_r[q];
                s.base=bs;
                slot_de[e]=int16_t(pos);
                base_de[pos]=bs;
            }
        }
        if(threadIdx.x==0) {
            Slot& s=tab->slot[n_total];
            s.expert=COMPARTILHADO;
            s.n_tok=M;
            s.base=base_total;
            base_de[n_total]=base_total;
            tab->n_slots=n_total+1;
            tab->n_compactos=base_total+M;
            *n_l=n_total;
        }
    } else
    {
        if(onda==0) {
            uint32_t n=0,base=0;
            for(int q=0;q<N_EXPERTS/32;++q) {
                const int e=q*32+lane;
                const unsigned long long mk=mascara[e];
                const uint32_t cnt=__popcll(mk);
                const uint32_t bal=__builtin_amdgcn_ballot_w32(mk!=0);
                const uint32_t pos=n+__builtin_amdgcn_mbcnt_lo(bal,0);
                uint32_t inc=cnt;
                inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x111,0xf,0xf,false));
                inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x112,0xf,0xf,false));
                inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x114,0xf,0xf,false));
                inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x118,0xf,0xf,false));
                const uint32_t linha0=__builtin_amdgcn_readlane(inc,15);
                if(lane>=16)inc+=linha0;
                if(mk!=0) {
                    Slot& s=tab->slot[pos];
                    s.expert=e;
                    s.n_tok=cnt;
                    s.base=base+inc-cnt;
                    slot_de[e]=int16_t(pos);
                    base_de[pos]=base+inc-cnt;
                }
                n+=__popc(bal);
                base+=__builtin_amdgcn_readlane(inc,31);
            }
            if(lane==0) {
                Slot& s=tab->slot[n];
                s.expert=COMPARTILHADO;
                s.n_tok=M;
                s.base=base;
                base_de[n]=base;
                tab->n_slots=n+1;
                tab->n_compactos=base+M;
                *n_l=n;
            }
        }
    }
    __syncthreads();
    const uint32_t n=*n_l;
    for(uint32_t i=threadIdx.x;i<M*TOPK;i+=blockDim.x) {
        const uint32_t m=i/TOPK,k=i%TOPK;
        const int e=ids_l[m][k];
        const int s=slot_de[e];
        const uint32_t pos=__popcll(mascara[e]&((1ull<<m)-1ull));
        tab->slot[s].tok[pos]=uint8_t(m);
        tab->slot[s].coef[pos]=pesos_l[m][k];
        int ordem=0;
        for(int k2=0;k2<TOPK;++k2)ordem+=ids_l[m][k2]<e;
        tab->linha[m][ordem]=base_de[s]+pos;
    }
    for(uint32_t m=threadIdx.x;m<M;m+=blockDim.x) {
        tab->slot[n].tok[m]=uint8_t(m);
        tab->slot[n].coef[m]=gate_l[m];
        tab->linha[m][TOPK]=base_de[n]+m;
        tab->n_linhas[m]=LINHAS_TOKEN;
    }
    __syncthreads();  // a arena e a FOLHA ficam livres para a próxima tarefa da CTA
}

/**
 * Seleciona um ponteiro de vaga v (0..V-1) sem indexar array em stack (mantém ponteiros em SGPRs, 0 spill).
 *
 * @tparam T tipo apontado
 * @tparam V número de vagas (2, 3 ou 4)
 * @param arr array de V ponteiros
 * @param v índice da vaga
 * @return T* ponteiro da vaga v
 * @llmdoc B7.1b: evita alocação em memória privada ao indexar ponteiros de vaga por valor dinâmico.
 */
template<class T,uint32_t V>
__device__ __forceinline__ T* mw_sel_vaga(T* const (&arr)[V],uint32_t v) {
    if constexpr(V==2u) return v==0u ? arr[0] : arr[1];
    else if constexpr(V==3u) return v==0u ? arr[0] : (v==1u ? arr[1] : arr[2]);
    else return v<2u ? (v==0u ? arr[0] : arr[1]) : (v==2u ? arr[2] : arr[3]);
}

/**
 * Mapeia uma linha compacta global r (0..44*V-1) para o ponteiro da linha local na vaga r/44 sem VRAM extra.
 *
 * @tparam T tipo do elemento (ex.: _Float16, uint4, float)
 * @tparam V número de vagas (2, 3 ou 4)
 * @param arr ponteiros de h ou y_slot de cada vaga [V] (44 linhas por vaga)
 * @param r índice da linha compacta global
 * @param passo_elem elementos por linha (ex.: INTER, INTER/8, OCULTO)
 * @return T* ponteiro da linha r no binding da respectiva vaga
 * @llmdoc B7.1b: reutiliza exatamente os V bindings de 44 linhas já existentes no TSV sem alterar alocação.
 */
template<class T,uint32_t V>
__device__ __forceinline__ T* mw_linha_vagas(T* const (&arr)[V],uint32_t r,uint32_t passo_elem) {
    constexpr uint32_t LV=4u*uint32_t(::f3moe::LINHAS_TOKEN);  // 44 linhas por vaga (M=4 * 11)
    const uint32_t v=r/LV;
    const uint32_t loc=r-v*LV;
    return mw_sel_vaga<T,V>(arr,v)+size_t(loc)*passo_elem;
}

/**
 * Monta UMA única TabelaSlots unificada para todos os M_TOT = 4 * V tokens no binding tabela[0], gravando ids[v] e
 * pesos[v] de cada vaga (B7.1b, δ = 0 exato).
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa ROTEADOR por vagas (7*V acessos, M = 4)
 * @return void
 * @llmdoc B7.1b: unifica shared_expert e experts roteados compartilhados entre V vagas em tabela[0] (capacidade
 *   M_MAX = 64 >= 16), executando uma única compactação de 4 waves e preservando a ordem crescente de experts (δ = 0).
 */
template<uint32_t V>
__device__ __noinline__ void mw_montar_tabela_unificada_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    constexpr uint32_t M_TOT=4u*V;
    const uint16_t* ws=mw_ptr<const uint16_t>(c,t,2u);
    TabelaSlots* tab=mw_ptr<TabelaSlots>(c,t,6u);  // tabela[0] recebe a tabela unificada dos 4*V tokens
    const uint16_t* x_vagas[V];
    const float* lg_vagas[V];
    int32_t* ids_vagas[V];
    float* pesos_vagas[V];
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        x_vagas[v]=mw_ptr<const uint16_t>(c,t,v*7u+0u);
        float* tv=mw_ptr<float>(c,t,v*7u+3u);
        lg_vagas[v]=reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(tv)+candidato::BYTES_CONTADOR);
        ids_vagas[v]=mw_ptr<int32_t>(c,t,v*7u+4u);
        pesos_vagas[v]=mw_ptr<float>(c,t,v*7u+5u);
    }
    constexpr uint32_t OFF_MASCARA=0u;
    constexpr uint32_t OFF_SLOT_DE=mw_alinhar16(OFF_MASCARA+uint32_t(N_EXPERTS)*8u);
    constexpr uint32_t OFF_BASE_DE=mw_alinhar16(OFF_SLOT_DE+uint32_t(N_EXPERTS)*2u);
    constexpr uint32_t OFF_IDS_L=mw_alinhar16(OFF_BASE_DE+uint32_t(N_EXPERTS+1)*4u);
    constexpr uint32_t OFF_PESOS_L=mw_alinhar16(OFF_IDS_L+uint32_t(M_MAX)*uint32_t(TOPK)*4u);
    constexpr uint32_t OFF_GATE_L=mw_alinhar16(OFF_PESOS_L+uint32_t(M_MAX)*uint32_t(TOPK)*4u);
    constexpr uint32_t OFF_META=mw_alinhar16(OFF_GATE_L+uint32_t(M_MAX)*4u);
    unsigned char* l=mk_lds_compart;
    unsigned long long* mascara=reinterpret_cast<unsigned long long*>(l+OFF_MASCARA);
    int16_t* slot_de=reinterpret_cast<int16_t*>(l+OFF_SLOT_DE);
    uint32_t* base_de=reinterpret_cast<uint32_t*>(l+OFF_BASE_DE);
    int (*ids_l)[TOPK]=reinterpret_cast<int (*)[TOPK]>(l+OFF_IDS_L);
    float (*pesos_l)[TOPK]=reinterpret_cast<float (*)[TOPK]>(l+OFF_PESOS_L);
    float* gate_l=reinterpret_cast<float*>(l+OFF_GATE_L);
    uint32_t* n_onda=reinterpret_cast<uint32_t*>(l+OFF_META);
    uint32_t* base_onda=reinterpret_cast<uint32_t*>(l+OFF_META+16u);
    uint32_t* n_l=reinterpret_cast<uint32_t*>(l+OFF_META+32u);
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    for(int i=threadIdx.x;i<N_EXPERTS;i+=blockDim.x)mascara[i]=0;
    __syncthreads();
    for(uint32_t m=uint32_t(onda);m<M_TOT;m+=blockDim.x/32u) {
        const uint32_t v=m>>2,dm=m&3u;
        const float* lg_m=mw_sel_vaga<const float,V>(lg_vagas,v)+size_t(dm)*N_EXPERTS;
        int32_t* ids_v=mw_sel_vaga<int32_t,V>(ids_vagas,v);
        float* pesos_v=mw_sel_vaga<float,V>(pesos_vagas,v);
        int escolhido_i[TOPK];
        float escolhido_v[TOPK];
        float soma_top=0.f;
        candidato::cauda_token(lg_m,uint32_t(lane),escolhido_i,escolhido_v,soma_top);
        #pragma unroll
        for(int k=0;k<TOPK;++k) {
            if(lane==k) {
                const int ei=escolhido_i[k];
                const float pi=escolhido_v[k]/soma_top;
                ids_v[dm*TOPK+k]=ei;
                pesos_v[dm*TOPK+k]=pi;
                ids_l[m][k]=ei;
                pesos_l[m][k]=pi;
                atomicOr(&mascara[ei],1ull<<m);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        const uint4* xm=reinterpret_cast<const uint4*>(mw_sel_vaga<const uint16_t,V>(x_vagas,v)+size_t(dm)*OCULTO);
        const uint4* wv=reinterpret_cast<const uint4*>(ws);
        uint4 vs[::f3moe::OCULTO/256],us[::f3moe::OCULTO/256];
        #pragma unroll
        for(int ci=0;ci<::f3moe::OCULTO/256;++ci) {
            vs[ci]=wv[ci*32+lane];
            us[ci]=xm[ci*32+lane];
        }
        float s=0.f;
        #pragma unroll
        for(int ci=0;ci<::f3moe::OCULTO/256;++ci) {
            const uint4 vv=vs[ci],uu=us[ci];
            s=fmaf(__uint_as_float(vv.x<<16),mw_bf16(uu.x&0xffffu),s);
            s=fmaf(__uint_as_float(vv.x&0xffff0000u),mw_bf16(uu.x>>16),s);
            s=fmaf(__uint_as_float(vv.y<<16),mw_bf16(uu.y&0xffffu),s);
            s=fmaf(__uint_as_float(vv.y&0xffff0000u),mw_bf16(uu.y>>16),s);
            s=fmaf(__uint_as_float(vv.z<<16),mw_bf16(uu.z&0xffffu),s);
            s=fmaf(__uint_as_float(vv.z&0xffff0000u),mw_bf16(uu.z>>16),s);
            s=fmaf(__uint_as_float(vv.w<<16),mw_bf16(uu.w&0xffffu),s);
            s=fmaf(__uint_as_float(vv.w&0xffff0000u),mw_bf16(uu.w>>16),s);
        }
        s=somar_grupo<32>(s);
        if(lane==0)gate_l[m]=1.f/(1.f+expf(-s));
    }
    __syncthreads();
    constexpr int Q_POR_ONDA=N_EXPERTS/128;
    unsigned long long mk_r[Q_POR_ONDA];
    uint32_t cnt_r[Q_POR_ONDA],pos_loc[Q_POR_ONDA],base_loc[Q_POR_ONDA];
    uint32_t n_w=0,base_w=0;
    #pragma unroll
    for(int q=0;q<Q_POR_ONDA;++q) {
        const int e=(onda*Q_POR_ONDA+q)*32+lane;
        const unsigned long long mk=mascara[e];
        const uint32_t cnt=__popcll(mk);
        const uint32_t bal=__builtin_amdgcn_ballot_w32(mk!=0);
        const uint32_t pos=n_w+__builtin_amdgcn_mbcnt_lo(bal,0);
        uint32_t inc=cnt;
        inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x111,0xf,0xf,false));
        inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x112,0xf,0xf,false));
        inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x114,0xf,0xf,false));
        inc+=uint32_t(__builtin_amdgcn_update_dpp(0,int(inc),0x118,0xf,0xf,false));
        const uint32_t linha0=__builtin_amdgcn_readlane(inc,15);
        if(lane>=16)inc+=linha0;
        mk_r[q]=mk;
        cnt_r[q]=cnt;
        pos_loc[q]=pos;
        base_loc[q]=base_w+inc-cnt;
        n_w+=__popc(bal);
        base_w+=__builtin_amdgcn_readlane(inc,31);
    }
    if(lane==0) { n_onda[onda]=n_w; base_onda[onda]=base_w; }
    __syncthreads();
    uint32_t off_n=0,off_base=0,n_total=0,base_total=0;
    #pragma unroll
    for(int u=0;u<4;++u) {
        const uint32_t nu=n_onda[u],bu=base_onda[u];
        if(u<onda) { off_n+=nu; off_base+=bu; }
        n_total+=nu;
        base_total+=bu;
    }
    #pragma unroll
    for(int q=0;q<Q_POR_ONDA;++q) {
        if(mk_r[q]!=0) {
            const int e=(onda*Q_POR_ONDA+q)*32+lane;
            const uint32_t pos=off_n+pos_loc[q];
            const uint32_t bs=off_base+base_loc[q];
            Slot& s=tab->slot[pos];
            s.expert=e;
            s.n_tok=cnt_r[q];
            s.base=bs;
            slot_de[e]=int16_t(pos);
            base_de[pos]=bs;
        }
    }
    if(threadIdx.x==0) {
        Slot& s=tab->slot[n_total];
        s.expert=COMPARTILHADO;
        s.n_tok=M_TOT;
        s.base=base_total;
        base_de[n_total]=base_total;
        tab->n_slots=n_total+1;
        tab->n_compactos=base_total+M_TOT;
        *n_l=n_total;
    }
    __syncthreads();
    const uint32_t n=*n_l;
    for(uint32_t i=threadIdx.x;i<M_TOT*TOPK;i+=blockDim.x) {
        const uint32_t m=i/TOPK,k=i%TOPK;
        const int e=ids_l[m][k];
        const int s=slot_de[e];
        const uint32_t pos=__popcll(mascara[e]&((1ull<<m)-1ull));
        tab->slot[s].tok[pos]=uint8_t(m);
        tab->slot[s].coef[pos]=pesos_l[m][k];
        int ordem=0;
        for(int k2=0;k2<TOPK;++k2)ordem+=ids_l[m][k2]<e;
        tab->linha[m][ordem]=base_de[s]+pos;
    }
    for(uint32_t m=threadIdx.x;m<M_TOT;m+=blockDim.x) {
        tab->slot[n].tok[m]=uint8_t(m);
        tab->slot[n].coef[m]=gate_l[m];
        tab->linha[m][TOPK]=base_de[n]+m;
        tab->n_linhas[m]=LINHAS_TOKEN;
    }
    __syncthreads();
}

/**
 * Cauda top-k + tabela de slots para um único bloco de 7 acessos (uma vaga) do roteador por vagas.
 *
 * @param c configuração do runtime
 * @param t tarefa ROTEADOR por vagas (7*V acessos)
 * @param base_acesso índice do primeiro acesso do bloco da vaga (v * 7)
 * @return void
 * @llmdoc B7.1a: mantido __noinline__ para isolar totalmente o orçamento de VGPRs da cauda do streaming de escores
 *   (garante 0 spill e reuso limpo da arena LDS entre vagas).
 */
__device__ __noinline__ void mw_montar_tabela_cauda_bloco(const ConfigRuntime& c,const TarefaGPU& t,
                                                          uint32_t base_acesso) {
    float* trab=mw_ptr<float>(c,t,base_acesso+3u);
    const roteador::EntradaRoteador er{mw_ptr<const uint16_t>(c,t,base_acesso+0u),
                                       mw_ptr<const uint16_t>(c,t,base_acesso+1u),
                                       mw_ptr<int32_t>(c,t,base_acesso+4u),
                                       mw_ptr<float>(c,t,base_acesso+5u),trab};
    mw_montar_tabela_impl<true>(c,t,er,base_acesso);
}

/**
 * ROTEADOR (CORPO 40) na forma por vagas (V = 2, 3 ou 4 vagas de 4 tokens): lê W_gate uma única vez via streaming
 * KT = 256 na arena LDS, sincroniza os 64 blocos com 1 barreira atômica em trabalho[0] e monta a(s) tabela(s) no último.
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa ROTEADOR por vagas (7*V acessos, M = 4)
 * @return void
 * @llmdoc B7.1a/b: quando propriedades_modelo::LOTE_REAL_MOE_UNIFICADO vale, monta uma única TabelaSlots unificada em
 *   tabela[0]; quando não vale, monta as V tabelas independentes. Ambos com δ = 0 exato. Só é instanciado pelo
 *   despacho por vagas, que existe apenas com propriedades_modelo::LOTE_REAL_MOE (Qwen3.8-Flash-Next).
 */
template<uint32_t V>
__device__ __noinline__ void executar_moe_w4a16_roteador_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint16_t* w_gate=mw_ptr<const uint16_t>(c,t,1u);
    const uint16_t* h_vagas[V];
    float* trab0=mw_ptr<float>(c,t,3u);
    float* lg_vagas[V];
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        h_vagas[v]=mw_ptr<const uint16_t>(c,t,v*7u+0u);
        float* tv=mw_ptr<float>(c,t,v*7u+3u);
        lg_vagas[v]=reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(tv)+candidato::BYTES_CONTADOR);
    }
    candidato::escores_lote_vagas_streaming_lds<V>(h_vagas,w_gate,lg_vagas,t.inicio,mk_lds_compart);
    if(!candidato::ultimo_bloco(reinterpret_cast<uint32_t*>(trab0),candidato::blocos(4u),
                                reinterpret_cast<uint32_t*>(mk_lds_compart)))return;
    if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
        mw_montar_tabela_unificada_vagas<V>(c,t);
    } else {
        #pragma unroll 1
        for(uint32_t v=0;v<V;++v) mw_montar_tabela_cauda_bloco(c,t,v*7u);
    }
}

/**
 * ROTEADOR (CORPO 40): escores da tarefa (com M_LDS = 4 em arena+FOLHA ou forma por vagas B7.1a) e, no último bloco,
 * cauda + tabela fundidas.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_moe_w4a16)
 * @return void
 * @llmdoc A2.3: usa apenas 1 barreira atômica global (candidato::ultimo_bloco)
 *   e não relê ids/pesos da VRAM; B7.1a: na forma por vagas (7*V acessos, M = 4), despacha para
 *   executar_moe_w4a16_roteador_vagas<V>.
 */
__device__ __noinline__ void executar_moe_w4a16_roteador(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    float* trab=mw_ptr<float>(c,t,3);
    const roteador::EntradaRoteador e{mw_ptr<const uint16_t>(c,t,0),mw_ptr<const uint16_t>(c,t,1),
                                      mw_ptr<int32_t>(c,t,4),mw_ptr<float>(c,t,5),trab};
    candidato::escores(e,m,t.inicio,mk_lds_compart,lds_folha());
    if(!candidato::ultimo_bloco(static_cast<uint32_t*>(e.trabalho),candidato::blocos(m),
                                reinterpret_cast<uint32_t*>(mk_lds_compart)))return;
    mw_montar_tabela_impl<true>(c,t,e);
}

/**
 * Banco de experts da tarefa (quatro ou dois bindings FP8 a partir do acesso 2).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param gate_up gate/up (a2..a5) ou down (a2/a3)
 * @return f3moe::BancoExperts
 * @llmdoc Campos não usados ficam nulos.
 */
__device__ __forceinline__ ::f3moe::BancoExperts mw_banco_tarefa(const ConfigRuntime& c,const TarefaGPU& t,bool gate_up) {
    ::f3moe::BancoExperts b{};
    if(gate_up) {
        b.gate_w=mw_ptr<const uint8_t>(c,t,2);b.gate_s=mw_ptr<const uint8_t>(c,t,3);
        b.up_w=mw_ptr<const uint8_t>(c,t,4);b.up_s=mw_ptr<const uint8_t>(c,t,5);
    } else {
        b.down_w=mw_ptr<const uint8_t>(c,t,2);b.down_s=mw_ptr<const uint8_t>(c,t,3);
    }
    return b;
}

/**
 * Carrega na LDS, em FP16 permutado, x dos M ≤ 4 tokens do passo inteiros (linha m = token m).
 *
 * @tparam Linha função linha → ponteiro LDS da linha
 * @tparam Meio função sem argumentos chamada entre a emissão das cargas e a conversão
 * @param linha destino da linha m (LDS: 0..2 na arena, 3 na FOLHA)
 * @param x ativação BF16 [M][2560]
 * @param m tokens do passo (2..4 no caminho MC 4 do gate+up)
 * @param meio trabalho que não depende de x (no gate+up em anel: a espera do cabeçalho do 1º ladrilho e o pedido do
 *   seu gate), feito com as cargas de x em voo
 * @return void
 * @llmdoc As M linhas de x são contíguas, então o uint4 i de x é o bloco i % 320 da linha i / 320. Cada thread
 *   emite as suas até 10 cargas b128 juntas (laço desenrolado com guarda) antes de converter e gravar: uma latência
 *   de L2 por tarefa, não uma por item. Bloco convertido por mw_bloco_fp16, o mesmo de mw_carregar_x, e gravado na
 *   posição mw_posicao_lds<MW_L_GATE_UP> da linha (leiaute transposto do gate+up em anel, sem conflito de banco).
 */
template<class Linha,class Meio>
__device__ __forceinline__ void mw_carregar_x_passo(Linha linha,const uint16_t* x,uint32_t m,Meio meio) {
    constexpr int NB=::f3moe::OCULTO/8,THREADS=::f3moe::ONDAS*32,POR_THREAD=4*NB/THREADS;
    static_assert(4*NB%THREADS==0,"resident x: whole blocks per thread");
    const int total=int(m)*NB;
    const uint4* xv=reinterpret_cast<const uint4*>(x);
    uint4 v[POR_THREAD];
    #pragma unroll
    for(int r=0;r<POR_THREAD;++r) {
        const int i=int(threadIdx.x)+r*THREADS;
        if(i<total)v[r]=xv[i];
    }
    meio();
    #pragma unroll
    for(int r=0;r<POR_THREAD;++r) {
        const int i=int(threadIdx.x)+r*THREADS;
        if(i<total)linha(i/NB)[mw_posicao_lds<MW_L_GATE_UP>(uint32_t(i%NB))]=mw_bloco_fp16(v[r]);
    }
}

/**
 * Gate+up VALU (slots com n_tok ≤ MC): itens (slot, pedaço) com passo P a partir de p.
 *
 * @tparam MC maior n_tok do caminho (1 ou 8, o MM do bench da F3; M 2..4 vai por mw_gate_up_valu_anel)
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (p = inicio, P = quantidade, ladrilhos por wave = TAMANHO; blocos_por_slot =
 *   ⌈160 / (4·tpw)⌉)
 * @return void
 * @llmdoc O corpo_gate_up da F3 com o item explícito: até 4 tokens por passada na LDS por item (linhas 0..2 na arena,
 *   3 na FOLHA); slot de 5 a 8 tokens em duas passadas (o peso do ladrilho é relido). Cada token tem a mesma cadeia de
 *   fmaf sobre os grupos e a mesma redução somar_grupo<8>. Ponteiros dos vínculos nascidos aqui (FLAT-GLOBAL).
 *   MK_DIAGNOSTICO_MOE marca só M1/L25/TAMANHO1 por wave: carga da ativação, barreira, gate, up, saída e barreira.
 *   As marcas não cercam cargas pendentes nem medem residência ou tempo ativo; não mudam a aritmética ou o protocolo.
 */
#if MK_DIAGNOSTICO_MOE
#define MK_ETAPA_MOE(etapa) do { if constexpr(MC==1) if(c.acessos[t.acessos_inicio].buffer==::megakernel::diagnostico_espera::VINCULO_ATIVACAO_MOE_L25 && tpw==1) \
    ::megakernel::diagnostico_espera::registrar_etapa_MOE(etapa,t.id,i); } while(0)
#define MK_ETAPA_MOE_DEP(etapa,valor) do { if constexpr(MC==1) if(c.acessos[t.acessos_inicio].buffer==::megakernel::diagnostico_espera::VINCULO_ATIVACAO_MOE_L25 && tpw==1) { \
    asm volatile("" :: "v"(valor)); MK_ETAPA_MOE(etapa); } } while(0)
#else
#define MK_ETAPA_MOE(etapa) do {} while(0)
#define MK_ETAPA_MOE_DEP(etapa,valor) do {} while(0)
#endif
template<int MC>
__device__ __noinline__ void mw_gate_up_valu(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1);
    const uint16_t* x=mw_ptr<const uint16_t>(c,t,0);
    _Float16* h=mw_ptr<_Float16>(c,t,6);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    constexpr int JA=MC<4 ? MC : 4;
    constexpr int L=MW_L_GATE_UP;
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    auto linha=[](int j){ return j<3 ? reinterpret_cast<uint4*>(mk_lds_compart)+j*(OCULTO/8)
                                     : reinterpret_cast<uint4*>(lds_folha()); };
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    const int lado=lane%L,sub=lane/L;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n>MC)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        // ladrilhos da wave nesta passada: nj tokens a partir da posição j0 do slot, x do token da posição j0 + j em
        // lin(j)
        auto passada=[&](auto lin,const int nj,const int j0) {
            #pragma unroll 1
            for(uint32_t it=0;it<tpw;++it) {
                const int lad=int((cc*tpw+it)*ONDAS)+onda;
                if(lad>=Geo::N_LAD)break;
                const int ln=lad*Geo::W+sub;
                // gate e depois up, cada matriz com os seus 10 b128 por lane em voo: as duas cadeias são
                // independentes (mesma conta da F3, que as intercala com as 20 cargas juntas) e assim o corpo cabe
                // nos VGPR que a função usa sem salvamento da ABI; 20 KB em voo por CTA seguem acima do que a banda
                // pede (DE-PARA §4.3).
                auto cadeia=[&](const uint8_t* w,const uint8_t* sc,float (&a)[JA]) {
                    uint4 v[Geo::T];
                    uint32_t e[Geo::T];
                    #pragma unroll
                    for(int q=0;q<Geo::T;++q) {
                        const int g=lado+L*q;
                        v[q]=carregar_peso(w+Geo::template desl_peso<true>(ln,g));
                        e[q]=carregar_escala(sc+Geo::template desl_escala<true>(ln,g));
                    }
                    #pragma unroll
                    for(int j=0;j<JA;++j)a[j]=0.f;
                    #pragma unroll
                    for(int q=0;q<Geo::T;++q) {
                        const int g=lado+L*q;
                        uint32_t pp[16];
                        desquantizar_grupo(v[q],pp);
                        const float f=escala_grupo(e[q]);
                        #pragma unroll
                        for(int j=0;j<JA;++j)
                            if(j<nj)a[j]=fmaf(produto_grupo(pp,lin(j)+g*4,0.f),f,a[j]);
                        // sem antecipar as leituras de LDS e os desquant dos grupos seguintes (F3S, DE-PARA §7)
                        if(JA>1 || q%2==1)__builtin_amdgcn_sched_barrier(0);
                    }
                };
                float ag[JA],au[JA];
                MK_ETAPA_MOE(3);
                cadeia(gw,gs,ag);
                MK_ETAPA_MOE_DEP(4,ag[0]);
                __builtin_amdgcn_sched_barrier(0);
                MK_ETAPA_MOE(5);
                cadeia(uw,us,au);
                MK_ETAPA_MOE_DEP(6,au[0]);
                #pragma unroll
                for(int j=0;j<JA;++j) {
                    if(j<nj) {
                        const float vgt=somar_grupo<L>(ag[j]);
                        const float vut=somar_grupo<L>(au[j]);
                        if(lado==0) {
                            const float silu=vgt/(1.f+expf(-vgt));
                            MK_ETAPA_MOE(7);
                            h[size_t(base+j0+j)*INTER+posicao_permutada(ln)]=(_Float16)(silu*vut);
                        }
                    }
                }
            }
        };
        #pragma unroll 1
        for(int j0=0;j0<n;j0+=JA) {
            const int nj=min(JA,n-j0);
            MK_ETAPA_MOE(0);
            mw_carregar_x(linha,x,sl->tok+j0,nj,nj,OCULTO/8,0);
            MK_ETAPA_MOE(1);
            __syncthreads();
            MK_ETAPA_MOE(2);
            passada(linha,nj,j0);
            MK_ETAPA_MOE(8);
            __syncthreads();
            MK_ETAPA_MOE(9);
        }
    }
}
#undef MK_ETAPA_MOE
#undef MK_ETAPA_MOE_DEP

/**
 * Gate+up VALU em anel (M 2..4, o verify do MTP): os ladrilhos (item, it) da wave em sequência, com a matriz seguinte
 * pedida grupo a grupo enquanto a atual é consumida.
 *
 * @tparam MC maior n_tok do caminho (4)
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (p = inicio, P = quantidade, ladrilhos por wave = TAMANHO; blocos_por_slot =
 *   ⌈160 / (4·tpw)⌉)
 * @return void
 * @llmdoc A conta de mw_gate_up_valu com x residente: x dos M tokens do passo vai para a LDS uma vez por tarefa
 *   (linha = token; 0..2 na arena, 3 na FOLHA), cada ladrilho lê as linhas pelos tokens do slot (tok[0..3] numa
 *   palavra uniforme) e não há barreira por item. Cada token tem a mesma cadeia de fmaf sobre os grupos do gate e do
 *   up (acumulador em +0, grupo crescente, o mesmo produto_grupo sobre o mesmo FP16 de x, a mesma escala), a mesma
 *   somar_grupo<8> e o mesmo silu·up gravado em h; só muda QUANDO cada peso chega. A linha de x fica no leiaute
 *   transposto mw_posicao_lds<8> (gravada por mw_carregar_x_passo, lida por produto_grupo<8> a partir de
 *   mw_grupo_lds<8>(q, lado)): cada ds_load_b128 das 8 lanes lado cobre 128 B vizinhos, sem o conflito de banco de 4
 *   vias do leiaute natural (lanes a 64 B).
 *   Causa (ISA do mw_gate_up_valu<4>, hsaco HSACO-COMBINADO-r1): por item, n_tok (s_waitcnt vmcnt(0)), depois
 *   expert/base/tok (vmcnt(0)), depois os 20 pedidos do gate e só depois da conta do gate os 20 do up: quatro idas à
 *   memória em série por item, duas delas à DRAM sem nada em voo durante a conta. Aqui há um único buffer de T = 10
 *   grupos (peso b128 e escala por lane): ao consumir o grupo q do gate, o grupo q do up é pedido no mesmo registrador;
 *   ao consumir o grupo q do up, o grupo q do gate do ladrilho seguinte. O cabeçalho do slot do ladrilho seguinte
 *   (expert, n_tok, base numa carga de 16 B e tok[0..3]) é pedido no começo do ladrilho atual, antes dos pedidos do up,
 *   e só é lido no meio dele: como o vmcnt do gfx11 conta em ordem, nenhuma espera prende cargas mais novas. Todas as
 *   cargas sem desvio (índice do slot limitado ao último item); o último ladrilho consome o up sem pedir nada (as duas
 *   instâncias da conta por std::true_type/std::false_type, sem `if` em volta das cargas). Os ladrilhos com posição cc·tpw + it ≥ 40
 *   (lad ≥ N_LAD, o `break` de mw_gate_up_valu) nem entram na sequência. Slot com n_tok > MC fica sem conta (o
 *   `continue` de mw_gate_up_valu). Na entrada, o cabeçalho do 1º ladrilho e o seu gate são pedidos com as cargas de x
 *   em voo (mw_carregar_x_passo). A barreira do fim devolve a arena e a FOLHA. Ponteiros dos vínculos nascidos aqui
 *   (FLAT-GLOBAL).
 */
template<int MC>
__device__ __noinline__ void mw_gate_up_valu_anel(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    constexpr int L=MW_L_GATE_UP,POSICOES=Geo::N_LAD/ONDAS;  // posições cc·tpw + it de um slot (lad = posição·4 + onda)
    static_assert(MC<=4 && Geo::N_LAD%ONDAS==0,"gate+up ring: up to 4 rows of x (arena + FOLHA), N_LAD multiple of 4");
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1);
    _Float16* h=mw_ptr<_Float16>(c,t,6);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    if(p>=itens)return;  // p e itens uniformes: a CTA inteira sai sem tocar a LDS
    const uint32_t ultimo=itens-1u;
    auto linha=[](int j){ return j<3 ? reinterpret_cast<uint4*>(mk_lds_compart)+j*(OCULTO/8)
                                     : reinterpret_cast<uint4*>(lds_folha()); };
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    const int lado=lane%L,sub=lane/L;
    // ladrilho da wave (item i, passo it < tpw): campos do slot uniformes e ln = linha da lane no ladrilho
    struct Ladrilho { uint32_t expert,n,base,toks; int ln; };
    // ladrilho seguinte da wave: it + 1 no mesmo item enquanto a posição cc·tpw + it existe, senão o item i + P
    auto avancar=[&](uint32_t& i,uint32_t& it) {
        if(++it>=tpw || (i%bps)*tpw+it>=uint32_t(POSICOES)) { i+=P; it=0u; }
    };
    // cabeçalho do slot (expert, n_tok, base, reservado) e tok[0..3] (Slot::tok fica a 16 B do início do slot)
    auto cabecalho=[&](uint32_t i){ return *reinterpret_cast<const uint4*>(&tab->slot[min(i,ultimo)/bps]); };
    auto tokens=[&](uint32_t i){ return *reinterpret_cast<const uint32_t*>(tab->slot[min(i,ultimo)/bps].tok); };
    auto montar=[&](Ladrilho& l,uint32_t i,uint32_t it,const uint4 cab,uint32_t toks) {
        l.expert=mw_uniforme(cab.x);
        const uint32_t n=mw_uniforme(cab.y);
        l.n=n<=uint32_t(MC) ? n : 0u;
        l.base=mw_uniforme(cab.z);
        l.toks=mw_uniforme(toks);
        l.ln=(int(((i%bps)*tpw+it)*ONDAS)+onda)*Geo::W+sub;
    };
    // o buffer único do anel: grupo q (peso b128 e escala) da matriz em consumo ou, já consumido, da seguinte
    uint4 v[Geo::T];
    uint32_t e[Geo::T];
    auto pedir=[&](int q,const uint8_t* w,const uint8_t* sc,int ln) {
        const int g=lado+L*q;
        v[q]=carregar_peso(w+Geo::template desl_peso<true>(ln,g));
        e[q]=carregar_escala(sc+Geo::template desl_escala<true>(ln,g));
    };
    // cadeia de uma matriz do ladrilho l (a de mw_gate_up_valu); com pedir_seguinte = std::true_type, o grupo q da
    // matriz seguinte (w, sc, ln) sai logo depois do desquant do grupo q, no mesmo registrador
    auto conta=[&](const Ladrilho& l,float (&a)[MC],auto pedir_seguinte,const uint8_t* w,const uint8_t* sc,int ln) {
        #pragma unroll
        for(int j=0;j<MC;++j)a[j]=0.f;
        #pragma unroll
        for(int q=0;q<Geo::T;++q) {
            uint32_t pp[16];
            desquantizar_grupo(v[q],pp);
            const float f=escala_grupo(e[q]);
            if constexpr(decltype(pedir_seguinte)::value) pedir(q,w,sc,ln);
            if constexpr(MC==1) {
                if(l.n!=0)a[0]=fmaf(produto_grupo<L>(pp,linha(0)+mw_grupo_lds<L>(q,lado),0.f),f,a[0]);
            } else {
                #pragma unroll
                for(int j=0;j<MC;++j)
                    if(j<int(l.n))a[j]=fmaf(produto_grupo<L>(pp,linha(int((l.toks>>(8*j))&0xffu))+mw_grupo_lds<L>(q,lado),0.f),
                                           f,a[j]);
            }
            // sem antecipar as leituras de LDS, os desquant e os pedidos dos grupos seguintes (F3S, DE-PARA §7)
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    Ladrilho at,px;
    {
        const uint4 cab=cabecalho(p);
        const uint32_t toks=tokens(p);
        mw_carregar_x_passo(linha,mw_ptr<const uint16_t>(c,t,0),uint32_t(parametro(c,t,Parametro::M)),[&]() {
            montar(at,p,0u,cab,toks);
            #pragma unroll
            for(int q=0;q<Geo::T;++q)
                pedir(q,b.gate_w+size_t(at.expert)*BYTES_PESO,b.gate_s+size_t(at.expert)*BYTES_ESCALA,at.ln);
        });
    }
    __syncthreads();
    uint32_t ip=p,itp=0u;
    avancar(ip,itp);
    #pragma unroll 1
    for(;;) {
        const bool ha_prox=ip<itens;  // uniforme
        const uint4 cab=cabecalho(ip);  // no último ladrilho, releitura do último item (sem uso)
        const uint32_t toks=tokens(ip);
        float ag[MC],au[MC];
        conta(at,ag,std::true_type{},b.up_w+size_t(at.expert)*BYTES_PESO,b.up_s+size_t(at.expert)*BYTES_ESCALA,at.ln);
        __builtin_amdgcn_sched_barrier(0);
        if(ha_prox) {
            montar(px,ip,itp,cab,toks);
            conta(at,au,std::true_type{},b.gate_w+size_t(px.expert)*BYTES_PESO,b.gate_s+size_t(px.expert)*BYTES_ESCALA,
                  px.ln);
        } else {
            conta(at,au,std::false_type{},nullptr,nullptr,0);
        }
        #pragma unroll
        for(int j=0;j<MC;++j) {
            if(j<int(at.n)) {
                const float vgt=somar_grupo<L>(ag[j]);
                const float vut=somar_grupo<L>(au[j]);
                if(lado==0) {
                    const float silu=vgt/(1.f+expf(-vgt));
                    h[size_t(at.base+j)*INTER+posicao_permutada(at.ln)]=(_Float16)(silu*vut);
                }
            }
        }
        if(!ha_prox)break;
        at=px;
        avancar(ip,itp);
    }
    __syncthreads();  // a arena e a FOLHA ficam livres para a próxima tarefa da CTA
}

/**
 * Down VALU em anel (M 2..4, o verify do MTP): itens (slot, pedaço) com passo P a partir de p, o seguinte em voo.
 *
 * @tparam MC maior n_tok do caminho (4)
 * @param c configuração do runtime
 * @param t tarefa DOWN (p = inicio, P = quantidade, ladrilhos por wave = TAMANHO; blocos_por_slot = ⌈320 / (4·tpw)⌉)
 * @return void
 * @llmdoc A conta de mw_down_valu (mesma cadeia de fmaf por (linha, token) sobre os grupos, mesmo h FP16, mesma
 *   redução somar_grupo<4> e o mesmo coef·v gravado em y_slot), com o item seguinte carregado durante a conta do
 *   atual: no começo do item k saem juntos o h do item k + 1 (até 3 b128 por thread, em VGPR), o peso e a escala do
 *   1º ladrilho da wave no item k + 1 e o cabeçalho do slot do item k + 2 (expert, n_tok e base numa carga de 16 B);
 *   o h vai para a LDS no fim do item k, no outro de dois buffers de MC linhas (10.240 B da arena), e uma barreira por
 *   item (antes eram duas, com a carga de h, a barreira e a carga do peso em série a cada item) publica o buffer e
 *   libera o anterior. Ladrilhos 2..tpw do item seguem carregados na hora. Slot com n_tok > MC fica sem conta (o
 *   continue de mw_down_valu). A barreira do último item devolve a arena. Ponteiros dos vínculos nascidos aqui
 *   (FLAT-GLOBAL). Cada linha de h na LDS fica no leiaute transposto mw_posicao_lds<4> (lida por produto_grupo<4> a
 *   partir de mw_grupo_lds<4>(q, lado)): as 4 lanes lado de uma ds_load_b128 leem 64 B vizinhos, sem o conflito de 2
 *   vias do leiaute natural.
 */
template<int MC>
__device__ __noinline__ void mw_down_valu_anel(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoDown;
    constexpr int L=MW_L_DOWN,NB=INTER/8,THREADS=ONDAS*32,HR=(MC*NB+THREADS-1)/THREADS;
    static_assert(MC<=4 && 2*MC*NB*16<=MK_LDS_COMPART_BYTES,"ring down: two buffers of MC rows of h in the arena");
    const BancoExperts b=mw_banco_tarefa(c,t,false);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,0);
    const uint4* hv=mw_ptr<const uint4>(c,t,1);
    float* ys=mw_ptr<float>(c,t,4);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    if(p>=itens)return;  // p e itens uniformes: a CTA inteira sai sem tocar a LDS
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    const int lado=lane%L,sub=lane/L;
    auto buffer=[](uint32_t k){ return reinterpret_cast<uint4*>(mk_lds_compart)+(k&1u)*(MC*NB); };
    // cabeçalho do slot do item (expert, n_tok, base, reservado): os 16 B iniciais de Slot, readfirstlane no uso
    auto cabecalho=[&](uint32_t i){ return *reinterpret_cast<const uint4*>(&tab->slot[i/bps]); };
    // estado de um item: campos uniformes, coeficientes, h em VGPR e peso/escala do 1º ladrilho da wave
    struct Item { uint32_t i,expert,n,base; float coef[MC]; uint4 h[HR]; uint4 v[Geo::T]; uint32_t e[Geo::T]; };
    // Todas as cargas sem desvio (índices limitados dentro do slot, que sempre existe: i < n_slots·bps): um `if` em
    // volta delas deixaria o s_waitcnt da junção pessimista e a conta do item atual esperaria as cargas do seguinte.
    // O 1º ladrilho tem lad < N_LAD: cc·4·tpw < 320 é múltiplo de 4, logo ≤ 316, e onda ≤ 3.
    auto carregar=[&](Item& it,uint32_t i,const uint4 cab) {
        it.i=i;
        it.expert=mw_uniforme(cab.x);
        const uint32_t n=mw_uniforme(cab.y);
        it.n=n<=uint32_t(MC) ? n : 0u;
        it.base=mw_uniforme(cab.z);
        const Slot* sl=&tab->slot[i/bps];
        #pragma unroll
        for(int j=0;j<MC;++j)it.coef[j]=sl->coef[j];
        const uint4* hm=hv+size_t(it.base)*NB;
        #pragma unroll
        for(int r=0;r<HR;++r) {
            const uint32_t k=threadIdx.x+uint32_t(r*THREADS);
            it.h[r]=hm[k<it.n*NB ? k : 0u];
        }
        const uint8_t* dw=b.down_w+size_t(it.expert)*BYTES_PESO;
        const uint8_t* dsc=b.down_s+size_t(it.expert)*BYTES_ESCALA;
        const int ln=(int(((i%bps)*tpw)*ONDAS)+onda)*Geo::W+sub;
        #pragma unroll
        for(int q=0;q<Geo::T;++q) {
            const int g=lado+L*q;
            it.v[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln,g));
            it.e[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln,g));
        }
    };
    // bloco k (linha k / NB, uint4 k % NB) do h do item na posição transposta mw_posicao_lds<4> da linha
    auto gravar_h=[&](const Item& it,uint4* xs) {
        #pragma unroll
        for(int r=0;r<HR;++r) {
            const uint32_t k=threadIdx.x+uint32_t(r*THREADS);
            if(k<it.n*NB)xs[(k/NB)*NB+mw_posicao_lds<L>(k%NB)]=it.h[r];
        }
    };
    // um ladrilho (linhas ln da wave) do item: com pedir_prox = std::true_type (A2.2), sobrescreve vd[q]/ed[q]
    // com as cargas do ladrilho it + 1 logo após desquantizar o grupo q (0 VGPRs extras; respeita vmcnt em ordem).
    auto ladrilho_anel=[&](const Item& it,uint4 (&vd)[Geo::T],uint32_t (&ed)[Geo::T],int ln,const uint4* xs,
                           auto pedir_prox,const uint8_t* dw,const uint8_t* dsc,int ln_prox) {
        float ad[MC];
        #pragma unroll
        for(int j=0;j<MC;++j)ad[j]=0.f;
        #pragma unroll
        for(int q=0;q<Geo::T;++q) {
            uint32_t pd[16];
            desquantizar_grupo(vd[q],pd);
            const float fd=escala_grupo(ed[q]);
            if constexpr(decltype(pedir_prox)::value) {
                const int g=lado+L*q;
                vd[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln_prox,g));
                ed[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln_prox,g));
            }
            #pragma unroll
            for(int j=0;j<MC;++j)
                if(j<int(it.n))ad[j]=fmaf(produto_grupo<L>(pd,xs+j*NB+mw_grupo_lds<L>(q,lado),0.f),fd,ad[j]);
            if constexpr(decltype(pedir_prox)::value) __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for(int j=0;j<MC;++j) {
            if(j<int(it.n)) {
                const float v=somar_grupo<L>(ad[j]);
                if(lado==0)ys[size_t(it.base+j)*OCULTO+ln]=it.coef[j]*v;
            }
        }
    };
    const uint32_t ultimo=itens-1u;
    Item at,prox;
    carregar(at,p,cabecalho(p));
    uint4 cab_prox=cabecalho(min(p+P,ultimo));
    gravar_h(at,buffer(0));
    __syncthreads();
    #pragma unroll 1
    for(uint32_t k=0;;++k) {
        const bool ha_prox=at.i+P<itens;  // uniforme
        const uint4* xs=buffer(k);
        if(at.n!=0) {
            const uint32_t lad0=(at.i%bps)*tpw*ONDAS;
            const uint32_t it_disp=(uint32_t(Geo::N_LAD)-lad0+ONDAS-1u)/ONDAS;
            const uint32_t it_max=tpw<it_disp ? tpw : it_disp;
            const uint8_t* dw=b.down_w+size_t(at.expert)*BYTES_PESO;
            const uint8_t* dsc=b.down_s+size_t(at.expert)*BYTES_ESCALA;
            #pragma unroll 1
            for(uint32_t it=0;it+1<it_max;++it) {
                const int ln_it=int(lad0+it*ONDAS+onda)*Geo::W+sub;
                const int ln_prox=int(lad0+(it+1u)*ONDAS+onda)*Geo::W+sub;
                ladrilho_anel(at,at.v,at.e,ln_it,xs,std::true_type{},dw,dsc,ln_prox);
            }
            // Emite o item k + 1 somente antes do último ladrilho válido (preserva vmcnt em ordem para it = 1..it_max-1)
            carregar(prox,ha_prox ? at.i+P : at.i,cab_prox);
            cab_prox=cabecalho(min(at.i+2u*P,ultimo));
            const int ln_ultimo=int(lad0+(it_max-1u)*ONDAS+onda)*Geo::W+sub;
            ladrilho_anel(at,at.v,at.e,ln_ultimo,xs,std::false_type{},nullptr,nullptr,0);
        } else {
            carregar(prox,ha_prox ? at.i+P : at.i,cab_prox);
            cab_prox=cabecalho(min(at.i+2u*P,ultimo));
        }
        if(ha_prox)gravar_h(prox,buffer(k+1));
        __syncthreads();  // publica o h do item seguinte e libera o buffer deste; no último, devolve a arena
        if(!ha_prox)break;
        at=prox;
    }
}

/**
 * Down VALU (slots com n_tok ≤ MC): itens (slot, pedaço) com passo P a partir de p.
 *
 * @tparam MC maior n_tok do caminho (1 ou 8; M 2..4 vai por mw_down_valu_anel)
 * @param c configuração do runtime
 * @param t tarefa DOWN (p = inicio, P = quantidade, ladrilhos por wave = TAMANHO; blocos_por_slot = ⌈320 / (4·tpw)⌉)
 * @return void
 * @llmdoc O corpo_down da F3 com o item explícito; h dos tokens do slot na arena (1.280 B por token). Ponteiros dos
 *   vínculos nascidos aqui (FLAT-GLOBAL).
 */
template<int MC>
__device__ __noinline__ void mw_down_valu(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoDown;
    const BancoExperts b=mw_banco_tarefa(c,t,false);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,0);
    const _Float16* h=mw_ptr<const _Float16>(c,t,1);
    float* ys=mw_ptr<float>(c,t,4);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    constexpr int L=MW_L_DOWN;
    uint4 (*xs)[INTER/8]=reinterpret_cast<uint4 (*)[INTER/8]>(mk_lds_compart);
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    const int lado=lane%L,sub=lane/L;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n>MC)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        float coef[MC];
        #pragma unroll
        for(int j=0;j<MC;++j)coef[j]=j<n ? sl->coef[j] : 0.f;
        {
            const uint4* hm=reinterpret_cast<const uint4*>(h+size_t(base)*INTER);
            for(int k=threadIdx.x;k<n*(INTER/8);k+=blockDim.x)xs[k/(INTER/8)][k%(INTER/8)]=hm[k];
        }
        __syncthreads();
        const uint8_t* dw=b.down_w+size_t(expert)*BYTES_PESO;
        const uint8_t* dsc=b.down_s+size_t(expert)*BYTES_ESCALA;
        #pragma unroll 1
        for(uint32_t it=0;it<tpw;++it) {
            const int lad=int((cc*tpw+it)*ONDAS)+onda;
            if(lad>=Geo::N_LAD)break;
            const int ln=lad*Geo::W+sub;
            uint4 vd[Geo::T];
            uint32_t ed[Geo::T];
            #pragma unroll
            for(int q=0;q<Geo::T;++q) {
                const int g=lado+L*q;
                vd[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln,g));
                ed[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln,g));
            }
            float ad[MC];
            #pragma unroll
            for(int j=0;j<MC;++j)ad[j]=0.f;
            #pragma unroll
            for(int q=0;q<Geo::T;++q) {
                const int g=lado+L*q;
                uint32_t pd[16];
                desquantizar_grupo(vd[q],pd);
                const float fd=escala_grupo(ed[q]);
                #pragma unroll
                for(int j=0;j<MC;++j)
                    if(j<n)ad[j]=fmaf(produto_grupo(pd,&xs[j][g*4],0.f),fd,ad[j]);
            }
            #pragma unroll
            for(int j=0;j<MC;++j) {
                if(j<n) {
                    const float v=somar_grupo<L>(ad[j]);
                    if(lado==0)ys[size_t(base+j)*OCULTO+ln]=coef[j]*v;
                }
            }
        }
        __syncthreads();
    }
}

/**
 * Gate+up WMMA (slots com n_tok > 8): itens (slot, bloco de 64 linhas) com passo P a partir de p.
 *
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (p = inicio, P = quantidade)
 * @return void
 * @llmdoc O item_gate_up_wmma da F3 (KC = 64, L = 8, ladrilho) com x BF16, um ladrilho de 16 tokens por passada e
 *   o peso da fatia carregado no começo dela (a F3 faz os 4 ladrilhos juntos e adianta a fatia seguinte: aqui isso
 *   passaria dos VGPR sem salvamento da ABI); ativação da fatia na arena, dois WMMA por grupo de 32 num acumulador
 *   zerado e a escala por linha por DPP row_share. Ponteiros dos vínculos nascidos aqui (FLAT-GLOBAL).
 */
__device__ __noinline__ void mw_gate_up_wmma(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1);
    const uint16_t* x=mw_ptr<const uint16_t>(c,t,0);
    _Float16* h=mw_ptr<_Float16>(c,t,6);
    const uint32_t p=t.inicio,P=t.quantidade;
    constexpr int KC=MW_KC_GATE_UP,GC=KC/32,BLOCOS=INTER/64;
    uint4 (*xs)[KC/8]=reinterpret_cast<uint4 (*)[KC/8]>(mk_lds_compart);
    const uint32_t itens=mw_uniforme(tab->n_slots)*BLOCOS;
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const Slot* sl=&tab->slot[i/BLOCOS];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=int(MW_MC_VALU))continue;
        const int rb=int(i%BLOCOS);
        const int tt=(n+15)/16;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const int r0=rb*64+onda*16;
        const int ln=r0+(lane&15);
        const int linha_esc=r0+(((lane&15)+(lane>>4))&15);
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        // passadas de TP ladrilhos de 16 tokens (a F3 faz os 4 juntos, 64 VGPR de acumulador): cada coluna do WMMA é
        // um token, então a conta por (linha, token) é a mesma; o peso do item é relido do L2 a cada passada.
        constexpr int TP=1;
        #pragma unroll 1
        for(int th=0;th<tt;th+=TP) {
            const int nt=min(TP,tt-th),j0=th*16;
            real8 cg[TP],cu[TP];
            #pragma unroll
            for(int q=0;q<TP;++q)
                #pragma unroll
                for(int k=0;k<8;++k)cg[q][k]=cu[q][k]=0.f;
            #pragma unroll 1
            for(int k0=0;k0<OCULTO;k0+=KC) {
                // peso da fatia carregado antes das barreiras e da carga da ativação (a F3 adianta a fatia seguinte
                // uma iteração; com 2 ladrilhos por passada isso passaria dos VGPR sem salvamento da ABI)
                uint4 vg[GC],vu[GC];
                uint32_t eg[GC],eu[GC];
                #pragma unroll
                for(int q=0;q<GC;++q) {
                    const int g=k0/32+q;
                    vg[q]=carregar_peso<false>(gw+Geo::template desl_peso<true>(ln,g));
                    vu[q]=carregar_peso<false>(uw+Geo::template desl_peso<true>(ln,g));
                    eg[q]=carregar_escala<false>(gs+Geo::template desl_escala<true>(linha_esc,g));
                    eu[q]=carregar_escala<false>(us+Geo::template desl_escala<true>(linha_esc,g));
                }
                __syncthreads();
                mw_carregar_x([&](int j){ return xs[j]; },x,sl->tok+j0,n-j0,nt*16,KC/8,k0);
                __syncthreads();
                // um grupo de uma matriz por vez; o sched_barrier impede o compilador de antecipar as leituras de
                // LDS e os desquant de todos os grupos (estouraria os VGPR que a função usa sem salvamento da ABI)
                auto grupo=[&](const uint4& v,uint32_t e,const int q,real8 (&acc)[TP]) {
                    uint32_t pp[16];
                    desquantizar_grupo(v,pp);
                    float e8[8];
                    escalas_acumulador(escala_grupo(e),e8);
                    #pragma unroll
                    for(int q2=0;q2<TP;++q2)
                        if(q2<nt)grupo_wmma(pp,&xs[q2*16+(lane&15)][q*4],e8,acc[q2]);
                    __builtin_amdgcn_sched_barrier(0);
                };
                #pragma unroll
                for(int q=0;q<GC;++q) {
                    grupo(vg[q],eg[q],q,cg);
                    grupo(vu[q],eu[q],q,cu);
                }
            }
            #pragma unroll
            for(int q2=0;q2<TP;++q2) {
                const int j=j0+q2*16+(lane&15);
                if(q2<nt && j<n) {
                    #pragma unroll
                    for(int k=0;k<8;++k) {
                        const int r=r0+2*k+(lane>>4);
                        const float g=cg[q2][k],u=cu[q2][k];
                        h[size_t(base+j)*INTER+posicao_permutada(r)]=(_Float16)(g/(1.f+expf(-g))*u);
                    }
                }
            }
        }
    }
    __syncthreads();  // a arena fica livre para a próxima tarefa da CTA (entre itens, a barreira do topo da fatia)
}

/**
 * Down WMMA (slots com n_tok > 8): itens (slot, bloco de 64 linhas) com passo P a partir de p.
 *
 * @param c configuração do runtime
 * @param t tarefa DOWN (p = inicio, P = quantidade)
 * @return void
 * @llmdoc O item_down_wmma da F3 com fatia KC = 128 (a F3 usa 320, 40 KB de LDS): os grupos de 32 entram no
 *   acumulador na mesma ordem crescente de K, então a conta por elemento é a mesma. Ponteiros dos vínculos nascidos
 *   aqui (FLAT-GLOBAL).
 */
__device__ __noinline__ void mw_down_wmma(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoDown;
    const BancoExperts b=mw_banco_tarefa(c,t,false);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,0);
    const _Float16* h=mw_ptr<const _Float16>(c,t,1);
    float* ys=mw_ptr<float>(c,t,4);
    const uint32_t p=t.inicio,P=t.quantidade;
    constexpr int KC=MW_KC_DOWN,GC=KC/32,BLOCOS=OCULTO/64;
    uint4 (*xs)[KC/8]=reinterpret_cast<uint4 (*)[KC/8]>(mk_lds_compart);
    const uint32_t itens=mw_uniforme(tab->n_slots)*BLOCOS;
    const int onda=threadIdx.x/32,lane=threadIdx.x%32;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const Slot* sl=&tab->slot[i/BLOCOS];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=int(MW_MC_VALU))continue;
        const int rb=int(i%BLOCOS);
        const int tt=(n+15)/16;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const int r0=rb*64+onda*16;
        const int ln=r0+(lane&15);
        const int linha_esc=r0+(((lane&15)+(lane>>4))&15);
        const uint8_t* dw=b.down_w+size_t(expert)*BYTES_PESO;
        const uint8_t* dsc=b.down_s+size_t(expert)*BYTES_ESCALA;
        // passadas de até 2 ladrilhos de 16 tokens, como no mw_gate_up_wmma
        #pragma unroll 1
        for(int th=0;th<tt;th+=2) {
            const int nt=min(2,tt-th),j0=th*16;
            real8 cd[2];
            #pragma unroll
            for(int q=0;q<2;++q)
                #pragma unroll
                for(int k=0;k<8;++k)cd[q][k]=0.f;
            #pragma unroll 1
            for(int k0=0;k0<INTER;k0+=KC) {
                uint4 vd[GC];
                uint32_t ed[GC];
                #pragma unroll
                for(int q=0;q<GC;++q) {
                    const int g=k0/32+q;
                    vd[q]=carregar_peso<false>(dw+Geo::template desl_peso<true>(ln,g));
                    ed[q]=carregar_escala<false>(dsc+Geo::template desl_escala<true>(linha_esc,g));
                }
                __syncthreads();
                for(int k=threadIdx.x;k<nt*16*(KC/8);k+=blockDim.x) {
                    const int j=k/(KC/8),q=k%(KC/8);
                    xs[j][q]=j0+j<n ? reinterpret_cast<const uint4*>(h+size_t(base+j0+j)*INTER+k0)[q]
                                    : make_uint4(0,0,0,0);
                }
                __syncthreads();
                #pragma unroll
                for(int q=0;q<GC;++q) {
                    uint32_t pd[16];
                    desquantizar_grupo(vd[q],pd);
                    float e8[8];
                    escalas_acumulador(escala_grupo(ed[q]),e8);
                    #pragma unroll
                    for(int q2=0;q2<2;++q2)
                        if(q2<nt)grupo_wmma(pd,&xs[q2*16+(lane&15)][q*4],e8,cd[q2]);
                    __builtin_amdgcn_sched_barrier(0);  // um grupo por vez (ver mw_gate_up_wmma)
                }
            }
            #pragma unroll
            for(int q2=0;q2<2;++q2) {
                const int j=j0+q2*16+(lane&15);
                if(q2<nt && j<n) {
                    const float cf=sl->coef[j];
                    #pragma unroll
                    for(int k=0;k<8;++k)ys[size_t(base+j)*OCULTO+r0+2*k+(lane>>4)]=cf*cd[q2][k];
                }
            }
        }
    }
    __syncthreads();  // a arena fica livre para a próxima tarefa da CTA (entre itens, a barreira do topo da fatia)
}

/**
 * Gate+up VALU em anel para slots com 1 <= n_tok <= 4 quando M > 4 (lote real J2/J3/J4).
 *
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (p = inicio, P = quantidade, TAMANHO = tpw)
 * @return void
 * @llmdoc B7.1: em M > 4 os tokens de um slot pequeno (1..4) podem ter índices arbitrários em [0, M), não cabendo
 *   todos os M tokens na LDS fixa; carrega na LDS transposta (arena + FOLHA) apenas os n_tok <= 4 tokens do slot e
 *   percorre os ladrilhos do item em anel (gate -> up -> próximo it), lendo cada peso W4A16 1x com 0 scratch.
 */
__device__ __noinline__ void mw_gate_up_valu_anel_faixa4(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    constexpr int L=MW_L_GATE_UP,JA=4,NB=OCULTO/8;
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1);
    const uint16_t* x=mw_ptr<const uint16_t>(c,t,0);
    _Float16* h=mw_ptr<_Float16>(c,t,6);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    auto linha=[](int j){ return j<3 ? reinterpret_cast<uint4*>(mk_lds_compart)+j*NB
                                     : reinterpret_cast<uint4*>(lds_folha()); };
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    const int lado=lane%L,sub=lane/L;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<1 || n>JA)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const uint32_t toks=mw_uniforme(*reinterpret_cast<const uint32_t*>(sl->tok));
        for(int k=int(threadIdx.x);k<n*NB;k+=blockDim.x) {
            const int j=k/NB,q=k-j*NB;
            const uint32_t tk=(toks>>(8*j))&0xffu;
            const uint4 v=*reinterpret_cast<const uint4*>(x+size_t(tk)*OCULTO+q*8);
            linha(j)[mw_posicao_lds<L>(uint32_t(q))]=mw_bloco_fp16(v);
        }
        __syncthreads();
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        const uint32_t lad0=cc*tpw*ONDAS;
        const uint32_t it_disp=(uint32_t(Geo::N_LAD)-lad0+ONDAS-1u)/ONDAS;
        const uint32_t it_max=tpw<it_disp ? tpw : it_disp;
        if(it_max>0) {
            uint4 v[Geo::T];
            uint32_t e[Geo::T];
            auto pedir=[&](int q,const uint8_t* w,const uint8_t* sc,int ln) {
                const int g=lado+L*q;
                v[q]=carregar_peso(w+Geo::template desl_peso<true>(ln,g));
                e[q]=carregar_escala(sc+Geo::template desl_escala<true>(ln,g));
            };
            auto conta=[&](float (&a)[JA],auto pedir_seg,const uint8_t* w,const uint8_t* sc,int ln_seg) {
                #pragma unroll
                for(int j=0;j<JA;++j)a[j]=0.f;
                #pragma unroll
                for(int q=0;q<Geo::T;++q) {
                    uint32_t pp[16];
                    desquantizar_grupo(v[q],pp);
                    const float f=escala_grupo(e[q]);
                    if constexpr(decltype(pedir_seg)::value) pedir(q,w,sc,ln_seg);
                    #pragma unroll
                    for(int j=0;j<JA;++j)
                        if(j<n)a[j]=fmaf(produto_grupo<L>(pp,linha(j)+mw_grupo_lds<L>(q,lado),0.f),f,a[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            };
            int ln=int(lad0+uint32_t(onda))*Geo::W+sub;
            #pragma unroll
            for(int q=0;q<Geo::T;++q)pedir(q,gw,gs,ln);
            #pragma unroll 1
            for(uint32_t it=0;it<it_max;++it) {
                float ag[JA],au[JA];
                conta(ag,std::true_type{},uw,us,ln);
                __builtin_amdgcn_sched_barrier(0);
                if(it+1u<it_max) {
                    const int ln_prox=int(lad0+(it+1u)*ONDAS+uint32_t(onda))*Geo::W+sub;
                    conta(au,std::true_type{},gw,gs,ln_prox);
                    #pragma unroll
                    for(int j=0;j<JA;++j) {
                        if(j<n) {
                            const float vgt=somar_grupo<L>(ag[j]);
                            const float vut=somar_grupo<L>(au[j]);
                            if(lado==0) h[size_t(base+j)*INTER+posicao_permutada(ln)]=(_Float16)(vgt/(1.f+expf(-vgt))*vut);
                        }
                    }
                    ln=ln_prox;
                } else {
                    conta(au,std::false_type{},nullptr,nullptr,0);
                    #pragma unroll
                    for(int j=0;j<JA;++j) {
                        if(j<n) {
                            const float vgt=somar_grupo<L>(ag[j]);
                            const float vut=somar_grupo<L>(au[j]);
                            if(lado==0) h[size_t(base+j)*INTER+posicao_permutada(ln)]=(_Float16)(vgt/(1.f+expf(-vgt))*vut);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

/**
 * Gate+up VALU em anel com JA = 8 e D = 2 (streaming KT = 256 em buffer duplo na arena LDS) para slots com
 * 5 <= n_tok <= 8, eliminando a releitura 2x dos pesos W4A16.
 *
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (p = inicio, P = quantidade, TAMANHO = tpw)
 * @return void
 * @llmdoc B7.1: cada passo q (0..OCULTO/256 - 1) cobre L = 8 grupos (256 elementos). O buffer duplo na arena
 *   ocupa 2 x 8 x 256 x 2 B = 8.192 B <= 18.432 B em leiaute transposto livre de conflito de banco; cada peso
 *   gate/up e escala E8M0 é lido 1 única vez por linha para todos os n_tok <= 8 tokens com acumulação FP32 e 0 scratch.
 */
__device__ __noinline__ void mw_gate_up_valu_anel_lote8(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    constexpr int L=MW_L_GATE_UP,JA=8,KT=L*32,NB_KT=KT/8;  // KT = 256, NB_KT = 32 uint4 por token
    static_assert(2*JA*NB_KT*16<=int(MK_LDS_COMPART_BYTES),"gate+up ring<8>: double buffer KT=256 fits in the arena");
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1);
    const uint16_t* x=mw_ptr<const uint16_t>(c,t,0);
    _Float16* h=mw_ptr<_Float16>(c,t,6);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    uint4 (*buf)[JA][NB_KT]=reinterpret_cast<uint4 (*)[JA][NB_KT]>(mk_lds_compart);
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    const int lado=lane%L,sub=lane/L;

    auto carregar_x_fatia=[&](int q_idx,uint4 (*dst)[NB_KT],uint32_t tok_lo,uint32_t tok_hi,int n) {
        const int k0=q_idx*KT;
        const int total=n*NB_KT;
        #pragma unroll 1
        for(int idx=int(threadIdx.x);idx<total;idx+=blockDim.x) {
            const int j=idx/NB_KT,u=idx-j*NB_KT;
            const int g_loc=u>>2,d=u&3;
            const uint32_t tk=(((j<4 ? tok_lo : tok_hi)>>(8*(j&3)))&0xffu);
            const uint4 raw=*reinterpret_cast<const uint4*>(x+size_t(tk)*OCULTO+k0+u*8);
            dst[j][d*L+g_loc]=mw_bloco_fp16(raw);
        }
    };

    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=4 || n>JA)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const uint32_t tok_lo=mw_uniforme(*reinterpret_cast<const uint32_t*>(sl->tok));
        const uint32_t tok_hi=mw_uniforme(*reinterpret_cast<const uint32_t*>(sl->tok+4));
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        #pragma unroll 1
        for(uint32_t it=0;it<tpw;++it) {
            const int lad=int((cc*tpw+it)*ONDAS)+onda;
            const bool valido=lad<Geo::N_LAD;
            const int ln=valido ? (lad*Geo::W+sub) : 0;
            float ag[JA],au[JA];
            #pragma unroll
            for(int j=0;j<JA;++j)ag[j]=au[j]=0.f;
            // Prólogo D = 2: carrega q = 0 (ativação em buf[0] e peso gate em voo)
            uint4 vg_prox=carregar_peso(gw+Geo::template desl_peso<true>(ln,lado));
            uint32_t eg_prox=carregar_escala(gs+Geo::template desl_escala<true>(ln,lado));
            carregar_x_fatia(0,buf[0],tok_lo,tok_hi,n);
            __syncthreads();
            #pragma unroll 1
            for(int q=0;q<Geo::T;++q) {
                const uint4 vg=vg_prox;
                const uint32_t eg=eg_prox;
                const int g_at=lado+L*q;
                const uint4 vu=carregar_peso(uw+Geo::template desl_peso<true>(ln,g_at));
                const uint32_t eu=carregar_escala(us+Geo::template desl_escala<true>(ln,g_at));
                if(q+1<Geo::T) carregar_x_fatia(q+1,buf[(q+1)&1],tok_lo,tok_hi,n);
                __builtin_amdgcn_sched_barrier(0);
                if(valido) {
                    const uint4 (*bx)[NB_KT]=buf[q&1];
                    uint32_t pp[16];
                    desquantizar_grupo(vg,pp);
                    const float fg=escala_grupo(eg);
                    if(q+1<Geo::T) {
                        const int g_prox=lado+L*(q+1);
                        vg_prox=carregar_peso(gw+Geo::template desl_peso<true>(ln,g_prox));
                        eg_prox=carregar_escala(gs+Geo::template desl_escala<true>(ln,g_prox));
                    }
                    #pragma unroll
                    for(int j=0;j<JA;++j)
                        if(j<n)ag[j]=fmaf(produto_grupo<L>(pp,&bx[j][lado],0.f),fg,ag[j]);
                    __builtin_amdgcn_sched_barrier(0);
                    desquantizar_grupo(vu,pp);
                    const float fu=escala_grupo(eu);
                    #pragma unroll
                    for(int j=0;j<JA;++j)
                        if(j<n)au[j]=fmaf(produto_grupo<L>(pp,&bx[j][lado],0.f),fu,au[j]);
                }
                __syncthreads();
            }
            if(valido) {
                #pragma unroll
                for(int j=0;j<JA;++j) {
                    if(j<n) {
                        const float vgt=somar_grupo<L>(ag[j]);
                        const float vut=somar_grupo<L>(au[j]);
                        if(lado==0) h[size_t(base+j)*INTER+posicao_permutada(ln)]=(_Float16)(vgt/(1.f+expf(-vgt))*vut);
                    }
                }
            }
        }
    }
}

/**
 * Down VALU em anel com JA = 8 e pré-carga de it + 1 (D = 2) para slots com 5 <= n_tok <= 8, lendo pesos W4A16 1x.
 *
 * @param c configuração do runtime
 * @param t tarefa DOWN (p = inicio, P = quantidade, TAMANHO = tpw)
 * @return void
 * @llmdoc B7.1: h dos até 8 tokens do slot cabe inteiro na arena LDS (8 x MOE_INTERMEDIARIO x 2 B <= 18.432 B em
 *   Qwen3.8 e Qwen4), em leiaute transposto mw_posicao_lds<4>. Cada ladrilho it sobrepõe as cargas de it + 1 no mesmo
 *   array vd/ed (0 VGPRs extras, 0 scratch) com acumulação FP32.
 */
__device__ __noinline__ void mw_down_valu_anel_lote8(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoDown;
    constexpr int L=MW_L_DOWN,JA=8,NB=INTER/8;
    static_assert(JA*NB*16<=int(MK_LDS_COMPART_BYTES),"ring<8> down: 8 rows of h fit in the arena");
    const BancoExperts b=mw_banco_tarefa(c,t,false);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,0);
    const uint4* hv=mw_ptr<const uint4>(c,t,1);
    float* ys=mw_ptr<float>(c,t,4);
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    uint4* xs=reinterpret_cast<uint4*>(mk_lds_compart);
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    const int lado=lane%L,sub=lane/L;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=4 || n>JA)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        float coef[JA];
        #pragma unroll
        for(int j=0;j<JA;++j)coef[j]=j<n ? sl->coef[j] : 0.f;
        const uint4* hm=hv+size_t(base)*NB;
        for(int k=int(threadIdx.x);k<n*NB;k+=blockDim.x)
            xs[(k/NB)*NB+mw_posicao_lds<L>(uint32_t(k%NB))]=hm[k];
        __syncthreads();
        const uint8_t* dw=b.down_w+size_t(expert)*BYTES_PESO;
        const uint8_t* dsc=b.down_s+size_t(expert)*BYTES_ESCALA;
        const uint32_t lad0=cc*tpw*ONDAS;
        const uint32_t it_disp=(uint32_t(Geo::N_LAD)-lad0+ONDAS-1u)/ONDAS;
        const uint32_t it_max=tpw<it_disp ? tpw : it_disp;
        if(it_max>0) {
            uint4 vd[Geo::T];
            uint32_t ed[Geo::T];
            int ln=int(lad0+uint32_t(onda))*Geo::W+sub;
            #pragma unroll
            for(int q=0;q<Geo::T;++q) {
                const int g=lado+L*q;
                vd[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln,g));
                ed[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln,g));
            }
            #pragma unroll 1
            for(uint32_t it=0;it<it_max;++it) {
                const bool ha_prox=it+1u<it_max;
                const int ln_prox=ha_prox ? (int(lad0+(it+1u)*ONDAS+uint32_t(onda))*Geo::W+sub) : ln;
                float ad[JA];
                #pragma unroll
                for(int j=0;j<JA;++j)ad[j]=0.f;
                #pragma unroll
                for(int q=0;q<Geo::T;++q) {
                    uint32_t pd[16];
                    desquantizar_grupo(vd[q],pd);
                    const float fd=escala_grupo(ed[q]);
                    if(ha_prox) {
                        const int g=lado+L*q;
                        vd[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln_prox,g));
                        ed[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln_prox,g));
                    }
                    #pragma unroll
                    for(int j=0;j<JA;++j)
                        if(j<n)ad[j]=fmaf(produto_grupo<L>(pd,xs+j*NB+mw_grupo_lds<L>(q,lado),0.f),fd,ad[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for(int j=0;j<JA;++j) {
                    if(j<n) {
                        const float v=somar_grupo<L>(ad[j]);
                        if(lado==0)ys[size_t(base+j)*OCULTO+ln]=coef[j]*v;
                    }
                }
                ln=ln_prox;
            }
        }
        __syncthreads();
    }
}

/**
 * Gate+up WMMA em lote real (slots com n_tok > 8): elimina o TP = 1 rígido e usa streaming KT em buffer duplo na
 * arena LDS com acumulador estritamente FP32 (v_wmma_f32_16x16x16_f16_w32) e pré-carga de grupo.
 *
 * @tparam TP_MAX ladrilhos de 16 tokens por passada (1 para 9..16 tokens com KT=256; 2 para >16 tokens com KT=128)
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (p = inicio, P = quantidade)
 * @return void
 * @llmdoc B7.1: lê pesos W4A16 1x por bloco de 64 linhas para até 16*TP_MAX tokens; buffer duplo de x em FP16
 *   ocupa 16.384 B <= 18.432 B em ambos os casos (Qwen3.8 e Qwen4), reduzindo barreiras em até 8x vs KC=64, 0 scratch.
 */
template<int TP_MAX>
__device__ __noinline__ void mw_gate_up_wmma_lote_tp(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    constexpr int KT=TP_MAX==1 ? 256 : 128;
    constexpr int GC=KT/32,NB_KT=KT/8,BLOCOS=INTER/64;
    static_assert(OCULTO%KT==0 && 2*TP_MAX*16*NB_KT*16<=int(MK_LDS_COMPART_BYTES),
                  "gate+up WMMA real batch: double buffer fits in the LDS arena");
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1);
    const uint16_t* x=mw_ptr<const uint16_t>(c,t,0);
    _Float16* h=mw_ptr<_Float16>(c,t,6);
    const uint32_t p=t.inicio,P=t.quantidade;
    uint4 (*buf)[TP_MAX*16][NB_KT]=reinterpret_cast<uint4 (*)[TP_MAX*16][NB_KT]>(mk_lds_compart);
    const uint32_t itens=mw_uniforme(tab->n_slots)*BLOCOS;
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const Slot* sl=&tab->slot[i/BLOCOS];
        const int n=int(mw_uniforme(sl->n_tok));
        if constexpr(TP_MAX==1) { if(n<=int(MW_MC_VALU) || n>16)continue; }
        else { if(n<=16)continue; }
        const int rb=int(i%BLOCOS);
        const int tt=(n+15)/16;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const int r0=rb*64+onda*16;
        const int ln=r0+(lane&15);
        const int linha_esc=r0+(((lane&15)+(lane>>4))&15);
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        constexpr int PASSOS_K=OCULTO/KT;
        #pragma unroll 1
        for(int th=0;th<tt;th+=TP_MAX) {
            const int nt=min(TP_MAX,tt-th),j0=th*16;
            real8 cg[TP_MAX],cu[TP_MAX];
            #pragma unroll
            for(int q=0;q<TP_MAX;++q)
                #pragma unroll
                for(int k=0;k<8;++k)cg[q][k]=cu[q][k]=0.f;
            mw_carregar_x([&](int j){ return buf[0][j]; },x,sl->tok+j0,n-j0,nt*16,NB_KT,0);
            __syncthreads();
            #pragma unroll 1
            for(int step=0;step<PASSOS_K;++step) {
                const int g0=step*GC;
                if(step+1<PASSOS_K)
                    mw_carregar_x([&](int j){ return buf[(step+1)&1][j]; },x,sl->tok+j0,n-j0,nt*16,NB_KT,(step+1)*KT);
                uint4 (*xs)[NB_KT]=buf[step&1];
                uint4 vg_p=carregar_peso<false>(gw+Geo::template desl_peso<true>(ln,g0));
                uint32_t eg_p=carregar_escala<false>(gs+Geo::template desl_escala<true>(linha_esc,g0));
                uint4 vu_p=carregar_peso<false>(uw+Geo::template desl_peso<true>(ln,g0));
                uint32_t eu_p=carregar_escala<false>(us+Geo::template desl_escala<true>(linha_esc,g0));
                #pragma unroll 1
                for(int q=0;q<GC;++q) {
                    const uint4 vg=vg_p,vu=vu_p;
                    const uint32_t eg=eg_p,eu=eu_p;
                    if(q+1<GC) {
                        const int gp=g0+q+1;
                        vg_p=carregar_peso<false>(gw+Geo::template desl_peso<true>(ln,gp));
                        eg_p=carregar_escala<false>(gs+Geo::template desl_escala<true>(linha_esc,gp));
                        vu_p=carregar_peso<false>(uw+Geo::template desl_peso<true>(ln,gp));
                        eu_p=carregar_escala<false>(us+Geo::template desl_escala<true>(linha_esc,gp));
                    }
                    {
                        uint32_t pp[16];
                        desquantizar_grupo(vg,pp);
                        float e8[8];
                        escalas_acumulador(escala_grupo(eg),e8);
                        #pragma unroll
                        for(int q2=0;q2<TP_MAX;++q2)
                            if(q2<nt)grupo_wmma(pp,&xs[q2*16+(lane&15)][q*4],e8,cg[q2]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    {
                        uint32_t pp[16];
                        desquantizar_grupo(vu,pp);
                        float e8[8];
                        escalas_acumulador(escala_grupo(eu),e8);
                        #pragma unroll
                        for(int q2=0;q2<TP_MAX;++q2)
                            if(q2<nt)grupo_wmma(pp,&xs[q2*16+(lane&15)][q*4],e8,cu[q2]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for(int q2=0;q2<TP_MAX;++q2) {
                const int j=j0+q2*16+(lane&15);
                if(q2<nt && j<n) {
                    #pragma unroll
                    for(int k=0;k<8;++k) {
                        const int r=r0+2*k+(lane>>4);
                        const float g=cg[q2][k],u=cu[q2][k];
                        h[size_t(base+j)*INTER+posicao_permutada(r)]=(_Float16)(g/(1.f+expf(-g))*u);
                    }
                }
            }
        }
    }
}

/**
 * Down WMMA em lote real para 9 <= n_tok <= 16: seleciona por `if constexpr` sobre 16 x MOE_INTERMEDIARIO x 2 B
 * se h inteiro cabe na arena (+ FOLHA) — 1 barreira por item em Qwen3.8 e Qwen4 — ou usa streaming KT = 128 em
 * buffer duplo; acumulador estritamente FP32 (grupo_wmma), 0 scratch.
 *
 * @param c configuração do runtime
 * @param t tarefa DOWN (p = inicio, P = quantidade)
 * @return void
 * @llmdoc B7.1: em Qwen4 (MOE_INTERMEDIARIO = 512), 16 linhas ocupam 16.384 B <= 18.432 B (100% na arena); em
 *   Qwen3.8 (MOE_INTERMEDIARIO = 640), 14 linhas na arena (17.920 B) + 2 na FOLHA (2.560 B <= 7.320 B). Para modelos
 *   maiores, o ramo else faz streaming KT = 128 em buffer duplo (8.192 B <= 18.432 B).
 */
__device__ __noinline__ void mw_down_wmma_lote16(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoDown;
    constexpr int NB=INTER/8,BLOCOS=OCULTO/64;
    constexpr int LINHAS_ARENA=int(MK_LDS_COMPART_BYTES)/(INTER*2);
    constexpr bool CABE_ARENA=(16*INTER*2<=int(MK_LDS_COMPART_BYTES));
    constexpr bool CABE_ARENA_FOLHA=!CABE_ARENA && (LINHAS_ARENA<16) &&
                                    ((16-LINHAS_ARENA)*INTER*2<=int(LDS_FOLHA_BYTES));
    const BancoExperts b=mw_banco_tarefa(c,t,false);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,0);
    const _Float16* h=mw_ptr<const _Float16>(c,t,1);
    float* ys=mw_ptr<float>(c,t,4);
    const uint32_t p=t.inicio,P=t.quantidade;
    const uint32_t itens=mw_uniforme(tab->n_slots)*BLOCOS;
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const Slot* sl=&tab->slot[i/BLOCOS];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=int(MW_MC_VALU) || n>16)continue;
        const int rb=int(i%BLOCOS);
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const int r0=rb*64+onda*16;
        const int ln=r0+(lane&15);
        const int linha_esc=r0+(((lane&15)+(lane>>4))&15);
        const uint8_t* dw=b.down_w+size_t(expert)*BYTES_PESO;
        const uint8_t* dsc=b.down_s+size_t(expert)*BYTES_ESCALA;
        real8 cd={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        if constexpr(CABE_ARENA || CABE_ARENA_FOLHA) {
            auto linha_h=[](int j) -> uint4* {
                if constexpr(CABE_ARENA) {
                    return reinterpret_cast<uint4*>(mk_lds_compart)+j*NB;
                } else {
                    return j<LINHAS_ARENA ? (reinterpret_cast<uint4*>(mk_lds_compart)+j*NB)
                                          : (reinterpret_cast<uint4*>(lds_folha())+(j-LINHAS_ARENA)*NB);
                }
            };
            for(int k=int(threadIdx.x);k<16*NB;k+=blockDim.x) {
                const int j=k/NB,q=k-j*NB;
                linha_h(j)[q]=j<n ? reinterpret_cast<const uint4*>(h+size_t(base+j)*INTER)[q]
                                  : make_uint4(0,0,0,0);
            }
            __syncthreads();
            uint4 vd_p=carregar_peso<false>(dw+Geo::template desl_peso<true>(ln,0));
            uint32_t ed_p=carregar_escala<false>(dsc+Geo::template desl_escala<true>(linha_esc,0));
            const uint4* x_tok=linha_h(lane&15);
            #pragma unroll 1
            for(int g=0;g<Geo::G;++g) {
                const uint4 vd=vd_p;
                const uint32_t ed=ed_p;
                if(g+1<Geo::G) {
                    vd_p=carregar_peso<false>(dw+Geo::template desl_peso<true>(ln,g+1));
                    ed_p=carregar_escala<false>(dsc+Geo::template desl_escala<true>(linha_esc,g+1));
                }
                uint32_t pd[16];
                desquantizar_grupo(vd,pd);
                float e8[8];
                escalas_acumulador(escala_grupo(ed),e8);
                grupo_wmma(pd,x_tok+g*4,e8,cd);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        } else {
            constexpr int KT=128,GC=KT/32,NB_KT=KT/8;
            static_assert(INTER%KT==0 && 2*16*NB_KT*16<=int(MK_LDS_COMPART_BYTES),"streaming WMMA down fits in the arena");
            uint4 (*buf)[16][NB_KT]=reinterpret_cast<uint4 (*)[16][NB_KT]>(mk_lds_compart);
            auto carregar_h_fatia=[&](int step,uint4 (*dst)[NB_KT]) {
                const int k0=step*KT;
                for(int k=int(threadIdx.x);k<16*NB_KT;k+=blockDim.x) {
                    const int j=k/NB_KT,q=k-j*NB_KT;
                    dst[j][q]=j<n ? reinterpret_cast<const uint4*>(h+size_t(base+j)*INTER+k0)[q]
                                  : make_uint4(0,0,0,0);
                }
            };
            carregar_h_fatia(0,buf[0]);
            __syncthreads();
            constexpr int PASSOS_K=INTER/KT;
            #pragma unroll 1
            for(int step=0;step<PASSOS_K;++step) {
                if(step+1<PASSOS_K) carregar_h_fatia(step+1,buf[(step+1)&1]);
                uint4 (*xs)[NB_KT]=buf[step&1];
                const int g0=step*GC;
                #pragma unroll
                for(int q=0;q<GC;++q) {
                    const uint4 vd=carregar_peso<false>(dw+Geo::template desl_peso<true>(ln,g0+q));
                    const uint32_t ed=carregar_escala<false>(dsc+Geo::template desl_escala<true>(linha_esc,g0+q));
                    uint32_t pd[16];
                    desquantizar_grupo(vd,pd);
                    float e8[8];
                    escalas_acumulador(escala_grupo(ed),e8);
                    grupo_wmma(pd,&xs[lane&15][q*4],e8,cd);
                    __builtin_amdgcn_sched_barrier(0);
                }
                __syncthreads();
            }
        }
        const int j=lane&15;
        if(j<n) {
            const float cf=sl->coef[j];
            #pragma unroll
            for(int k=0;k<8;++k)ys[size_t(base+j)*OCULTO+r0+2*k+(lane>>4)]=cf*cd[k];
        }
    }
}

/**
 * GATE_UP (CORPO 43): VALU pelo MC do M e, com M > 8, WMMA nos slots grandes.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_moe_w4a16)
 * @return void
 * @llmdoc MC = 1 (M = 1), 4 (M ≤ 4) ou 8: o mesmo MM do enfileirar do bench da F3; MC = 1 e MC = 4 pelo corpo em
 *   anel (mw_gate_up_valu_anel), salvo M = 1 no build de diagnóstico MK_DIAGNOSTICO_MOE, que usa mw_gate_up_valu<1>
 *   com as marcas por wave. B7.1: quando propriedades_modelo::LOTE_REAL_MOE vale (Qwen3.8-Flash-Next) e M > 4,
 *   despacha as 3 faixas adaptativas (1..4 anel faixa4, 5..8 anel lote8 JA=8 D=2, >8 WMMA FP32-acc com TP
 *   adaptativo) lendo pesos W4A16 1x; no Qwen4, M > 4 vai por mw_gate_up_valu<8> e mw_gate_up_wmma.
 */
__device__ __forceinline__ void executar_moe_w4a16_gate_up(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    if(m==1) {
#if !MK_DIAGNOSTICO_MOE
        mw_gate_up_valu_anel<1>(c,t);
#else
        mw_gate_up_valu<1>(c,t);
#endif
    }
    else if(m<=4) mw_gate_up_valu_anel<4>(c,t);
    else {
        if constexpr(::propriedades_modelo::LOTE_REAL_MOE) {
            mw_gate_up_valu_anel_faixa4(c,t);
            mw_gate_up_valu_anel_lote8(c,t);
            if(m>MW_MC_VALU) {
                mw_gate_up_wmma_lote_tp<1>(c,t);
                if(m>16) mw_gate_up_wmma_lote_tp<2>(c,t);
            }
        } else {
            mw_gate_up_valu<8>(c,t);
            if(m>MW_MC_VALU) mw_gate_up_wmma(c,t);
        }
    }
}

/**
 * DOWN (CORPO 45): VALU pelo MC do M e, com M > 8, WMMA nos slots grandes.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_moe_w4a16)
 * @return void
 * @llmdoc Mesmo MC do GATE_UP; M = 1 (A2.2) e M = 2..4 pelo corpo em anel (mw_down_valu_anel). B7.1: quando
 *   propriedades_modelo::LOTE_REAL_MOE vale (Qwen3.8-Flash-Next) e M > 4, despacha 1..4 (mw_down_valu_anel<4>),
 *   5..8 (mw_down_valu_anel_lote8), 9..16 (mw_down_wmma_lote16) e >16 (mw_down_wmma); no Qwen4, M > 4 vai por
 *   mw_down_valu<8> e mw_down_wmma.
 */
__device__ __forceinline__ void executar_moe_w4a16_down(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    if(m==1) {
        mw_down_valu_anel<1>(c,t);
    }
    else if(m<=4) mw_down_valu_anel<4>(c,t);
    else {
        if constexpr(::propriedades_modelo::LOTE_REAL_MOE) {
            mw_down_valu_anel<4>(c,t);
            mw_down_valu_anel_lote8(c,t);
            if(m>MW_MC_VALU) {
                mw_down_wmma_lote16(c,t);
                if(m>16) mw_down_wmma(c,t);
            }
        } else {
            mw_down_valu<8>(c,t);
            if(m>MW_MC_VALU) mw_down_wmma(c,t);
        }
    }
}

/**
 * COMBINAR (CORPO 46): y[m][c0..c0+q) = Σ das linhas compactas do token m, na ordem da tabela.
 *
 * @param c configuração do runtime
 * @param t tarefa (cabeca = token, inicio = c0, quantidade = q)
 * @return void
 * @llmdoc O corpo_combinar da F3 (soma FP32 em ordem fixa, sem atomic numérico) por faixa de colunas.
 */
__device__ __noinline__ void executar_moe_w4a16_combinar(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* tab=mw_ptr<const ::f3moe::TabelaSlots>(c,t,0);
    const float* ys=mw_ptr<const float>(c,t,1);
    float* y=mw_ptr<float>(c,t,2);
    constexpr uint32_t NL=::f3moe::LINHAS_TOKEN;
    const uint32_t m=uint32_t(t.cabeca),nl=mw_uniforme(tab->n_linhas[m]);
    uint32_t ln[NL];
    #pragma unroll
    for(uint32_t k=0;k<NL;++k)ln[k]=k<nl ? mw_uniforme(tab->linha[m][k]) : 0u;
    for(uint32_t i=t.inicio+threadIdx.x;i<t.inicio+t.quantidade;i+=blockDim.x) {
        // as até 11 parcelas em voo juntas e somadas na ordem da tabela (a soma do corpo_combinar)
        float v[NL];
        #pragma unroll
        for(uint32_t k=0;k<NL;++k)v[k]=k<nl ? ys[size_t(ln[k])*::f3moe::OCULTO+i] : 0.f;
        float acc=0.f;
        #pragma unroll
        for(uint32_t k=0;k<NL;++k)if(k<nl)acc+=v[k];
        y[size_t(m)*::f3moe::OCULTO+i]=acc;
    }
}

/**
 * GATE_UP (CORPO 43) forma por vagas para slots com 1 <= n_tok <= 4: carrega as até 4 linhas de x do slot uma única
 * vez na Arena + FOLHA LDS em leiaute transposto e executa os tpw ladrilhos em anel gate+up sem barreiras internas.
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa GATE_UP por vagas (7*V acessos, M = 4)
 * @return void
 * @llmdoc B7.1b: cobre ~85-95% dos slots roteados com 2 barreiras por item, 0 scratch e δ = 0 exato.
 */
template<uint32_t V>
__device__ __noinline__ void mw_gate_up_vagas_pequeno(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    constexpr int L=MW_L_GATE_UP,NB=OCULTO/8;
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1u);
    const uint16_t* x_vagas[V];
    _Float16* h_vagas[V];
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        x_vagas[v]=mw_ptr<const uint16_t>(c,t,v*7u+0u);
        h_vagas[v]=mw_ptr<_Float16>(c,t,v*7u+6u);
    }
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1u)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    const int lado=lane%L,sub=lane/L;
    auto linha=[](int j) -> uint4* {
        return j<3 ? (reinterpret_cast<uint4*>(mk_lds_compart)+j*NB) : reinterpret_cast<uint4*>(lds_folha());
    };
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=0 || n>4)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const uint32_t toks=mw_uniforme(*reinterpret_cast<const uint32_t*>(sl->tok));
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        const uint32_t lad0=cc*tpw*ONDAS;
        const uint32_t it_disp=(uint32_t(Geo::N_LAD)-lad0+ONDAS-1u)/ONDAS;
        const uint32_t it_max=tpw<it_disp ? tpw : it_disp;
        if(it_max==0u)continue;
        const int total=n*NB;
        for(int idx=int(threadIdx.x);idx<total;idx+=blockDim.x) {
            const int j=idx/NB,u=idx-j*NB;
            const uint32_t tk=(toks>>(8*j))&0xffu;
            const uint16_t* xp=mw_sel_vaga<const uint16_t,V>(x_vagas,tk>>2)+size_t(tk&3u)*OCULTO;
            linha(j)[mw_posicao_lds<L>(uint32_t(u))]=mw_bloco_fp16(*reinterpret_cast<const uint4*>(xp+u*8));
        }
        uint4 v[Geo::T];
        uint32_t e[Geo::T];
        int ln=int(lad0+uint32_t(onda))*Geo::W+sub;
        #pragma unroll
        for(int q=0;q<Geo::T;++q) {
            const int g=lado+L*q;
            v[q]=carregar_peso(gw+Geo::template desl_peso<true>(ln,g));
            e[q]=carregar_escala(gs+Geo::template desl_escala<true>(ln,g));
        }
        __syncthreads();
        #pragma unroll 1
        for(uint32_t it=0;it<it_max;++it) {
            const bool ha_prox=it+1u<it_max;
            const int ln_prox=ha_prox ? (int(lad0+(it+1u)*ONDAS+uint32_t(onda))*Geo::W+sub) : ln;
            float ag[4]={0.f,0.f,0.f,0.f},au[4]={0.f,0.f,0.f,0.f};
            #pragma unroll
            for(int q=0;q<Geo::T;++q) {
                uint32_t pp[16];
                desquantizar_grupo(v[q],pp);
                const float f=escala_grupo(e[q]);
                const int g=lado+L*q;
                v[q]=carregar_peso(uw+Geo::template desl_peso<true>(ln,g));
                e[q]=carregar_escala(us+Geo::template desl_escala<true>(ln,g));
                #pragma unroll
                for(int j=0;j<4;++j)
                    if(j<n)ag[j]=fmaf(produto_grupo<L>(pp,linha(j)+mw_grupo_lds<L>(q,lado),0.f),f,ag[j]);
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for(int q=0;q<Geo::T;++q) {
                uint32_t pp[16];
                desquantizar_grupo(v[q],pp);
                const float f=escala_grupo(e[q]);
                if(ha_prox) {
                    const int g=lado+L*q;
                    v[q]=carregar_peso(gw+Geo::template desl_peso<true>(ln_prox,g));
                    e[q]=carregar_escala(gs+Geo::template desl_escala<true>(ln_prox,g));
                }
                #pragma unroll
                for(int j=0;j<4;++j)
                    if(j<n)au[j]=fmaf(produto_grupo<L>(pp,linha(j)+mw_grupo_lds<L>(q,lado),0.f),f,au[j]);
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                if(j<n) {
                    const float vgt=somar_grupo<L>(ag[j]);
                    const float vut=somar_grupo<L>(au[j]);
                    if(lado==0)
                        mw_linha_vagas<_Float16,V>(h_vagas,base+uint32_t(j),INTER)[posicao_permutada(ln)]=
                            (_Float16)(vgt/(1.f+expf(-vgt))*vut);
                }
            }
            ln=ln_prox;
        }
        __syncthreads();
    }
}

/**
 * GATE_UP (CORPO 43) forma por vagas para slots com n_tok > 4 (experts quentes e shared_expert até 16 tokens):
 * processa em passadas de até 8 tokens com streaming KT = 256 em buffer duplo na arena LDS (δ = 0 exato).
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa GATE_UP por vagas (7*V acessos, M = 4)
 * @return void
 * @llmdoc B7.1b: lê pesos gate/up 1x para até 8 tokens (2x para shared_expert em J4 vs 4x no B1), δ = 0 exato.
 */
template<uint32_t V>
__device__ __noinline__ void mw_gate_up_vagas_lote8(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoGateUp;
    constexpr int L=MW_L_GATE_UP,JA=8,KT=L*32,NB_KT=KT/8;
    const BancoExperts b=mw_banco_tarefa(c,t,true);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,1u);
    const uint16_t* x_vagas[V];
    _Float16* h_vagas[V];
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        x_vagas[v]=mw_ptr<const uint16_t>(c,t,v*7u+0u);
        h_vagas[v]=mw_ptr<_Float16>(c,t,v*7u+6u);
    }
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1u)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    uint4 (*buf)[JA][NB_KT]=reinterpret_cast<uint4 (*)[JA][NB_KT]>(mk_lds_compart);
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    const int lado=lane%L,sub=lane/L;

    auto carregar_x_fatia=[&](int q_idx,uint4 (*dst)[NB_KT],uint32_t tok_lo,uint32_t tok_hi,int mp) {
        const int k0=q_idx*KT;
        const int total=mp*NB_KT;
        #pragma unroll 1
        for(int idx=int(threadIdx.x);idx<total;idx+=blockDim.x) {
            const int j=idx/NB_KT,u=idx-j*NB_KT;
            const int g_loc=u>>2,d=u&3;
            const uint32_t tk=(((j<4 ? tok_lo : tok_hi)>>(8*(j&3)))&0xffu);
            const uint16_t* xp=mw_sel_vaga<const uint16_t,V>(x_vagas,tk>>2)+size_t(tk&3u)*OCULTO;
            const uint4 raw=*reinterpret_cast<const uint4*>(xp+k0+u*8);
            dst[j][d*L+g_loc]=mw_bloco_fp16(raw);
        }
    };

    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=4)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const uint8_t* gw=b.gate_w+size_t(expert)*BYTES_PESO;
        const uint8_t* uw=b.up_w+size_t(expert)*BYTES_PESO;
        const uint8_t* gs=b.gate_s+size_t(expert)*BYTES_ESCALA;
        const uint8_t* us=b.up_s+size_t(expert)*BYTES_ESCALA;
        #pragma unroll 1
        for(int j0=0;j0<n;j0+=JA) {
            const int mp=(n-j0)<JA ? (n-j0) : JA;
            const uint32_t tok_lo=mw_uniforme(*reinterpret_cast<const uint32_t*>(sl->tok+j0));
            const uint32_t tok_hi=mw_uniforme(*reinterpret_cast<const uint32_t*>(sl->tok+j0+4));
            #pragma unroll 1
            for(uint32_t it=0;it<tpw;++it) {
                const int lad=int((cc*tpw+it)*ONDAS)+onda;
                const bool valido=lad<Geo::N_LAD;
                const int ln=valido ? (lad*Geo::W+sub) : 0;
                float ag[JA],au[JA];
                #pragma unroll
                for(int j=0;j<JA;++j)ag[j]=au[j]=0.f;
                uint4 vg_prox=carregar_peso(gw+Geo::template desl_peso<true>(ln,lado));
                uint32_t eg_prox=carregar_escala(gs+Geo::template desl_escala<true>(ln,lado));
                carregar_x_fatia(0,buf[0],tok_lo,tok_hi,mp);
                __syncthreads();
                #pragma unroll 1
                for(int q=0;q<Geo::T;++q) {
                    const uint4 vg=vg_prox;
                    const uint32_t eg=eg_prox;
                    const int g_at=lado+L*q;
                    const uint4 vu=carregar_peso(uw+Geo::template desl_peso<true>(ln,g_at));
                    const uint32_t eu=carregar_escala(us+Geo::template desl_escala<true>(ln,g_at));
                    if(q+1<Geo::T) carregar_x_fatia(q+1,buf[(q+1)&1],tok_lo,tok_hi,mp);
                    __builtin_amdgcn_sched_barrier(0);
                    if(valido) {
                        const uint4 (*bx)[NB_KT]=buf[q&1];
                        uint32_t pp[16];
                        desquantizar_grupo(vg,pp);
                        const float fg=escala_grupo(eg);
                        if(q+1<Geo::T) {
                            const int g_prox=lado+L*(q+1);
                            vg_prox=carregar_peso(gw+Geo::template desl_peso<true>(ln,g_prox));
                            eg_prox=carregar_escala(gs+Geo::template desl_escala<true>(ln,g_prox));
                        }
                        #pragma unroll
                        for(int j=0;j<JA;++j)
                            if(j<mp)ag[j]=fmaf(produto_grupo<L>(pp,&bx[j][lado],0.f),fg,ag[j]);
                        __builtin_amdgcn_sched_barrier(0);
                        desquantizar_grupo(vu,pp);
                        const float fu=escala_grupo(eu);
                        #pragma unroll
                        for(int j=0;j<JA;++j)
                            if(j<mp)au[j]=fmaf(produto_grupo<L>(pp,&bx[j][lado],0.f),fu,au[j]);
                    }
                    __syncthreads();
                }
                if(valido) {
                    #pragma unroll
                    for(int j=0;j<JA;++j) {
                        if(j<mp) {
                            const float vgt=somar_grupo<L>(ag[j]);
                            const float vut=somar_grupo<L>(au[j]);
                            if(lado==0)
                                mw_linha_vagas<_Float16,V>(h_vagas,base+uint32_t(j0+j),INTER)[posicao_permutada(ln)]=
                                    (_Float16)(vgt/(1.f+expf(-vgt))*vut);
                        }
                    }
                }
            }
        }
    }
}

/**
 * DOWN (CORPO 45) forma por vagas para todos os slots (1 <= n_tok <= 16) em passadas de até 8 tokens na arena LDS
 * (10.240 B <= 18.432 B) com pré-carga de it + 1 e δ = 0 exato.
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa DOWN por vagas (5*V acessos, M = 4)
 * @return void
 * @llmdoc B7.1b: 1 passada para ~99% dos slots roteados (n_tok <= 8) e 2 passadas para shared_expert em J3/J4
 *   (vs 4x no B1), lendo h[0..V-1] e gravando y_slot[0..V-1] via mw_linha_vagas, 0 scratch e δ = 0 exato.
 */
template<uint32_t V>
__device__ __noinline__ void mw_down_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3moe;
    using Geo=MwGeoDown;
    constexpr int L=MW_L_DOWN,JA=8,NB=INTER/8;
    const BancoExperts b=mw_banco_tarefa(c,t,false);
    const TabelaSlots* tab=mw_ptr<const TabelaSlots>(c,t,0u);
    const uint4* h_vagas[V];
    float* ys_vagas[V];
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        h_vagas[v]=mw_ptr<const uint4>(c,t,v*5u+1u);
        ys_vagas[v]=mw_ptr<float>(c,t,v*5u+4u);
    }
    const uint32_t p=t.inicio,P=t.quantidade,tpw=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t bps=(uint32_t(Geo::N_LAD)+ONDAS*tpw-1u)/(ONDAS*tpw);
    const uint32_t itens=mw_uniforme(tab->n_slots)*bps;
    uint4* xs=reinterpret_cast<uint4*>(mk_lds_compart);
    const int onda=int(mw_uniforme(threadIdx.x>>5)),lane=int(threadIdx.x&31u);
    const int lado=lane%L,sub=lane/L;
    #pragma unroll 1
    for(uint32_t i=p;i<itens;i+=P) {
        const uint32_t s=i/bps,cc=i%bps;
        const Slot* sl=&tab->slot[s];
        const int n=int(mw_uniforme(sl->n_tok));
        if(n<=0)continue;
        const int expert=int(mw_uniforme(uint32_t(sl->expert)));
        const uint32_t base=mw_uniforme(sl->base);
        const uint8_t* dw=b.down_w+size_t(expert)*BYTES_PESO;
        const uint8_t* dsc=b.down_s+size_t(expert)*BYTES_ESCALA;
        const uint32_t lad0=cc*tpw*ONDAS;
        const uint32_t it_disp=(uint32_t(Geo::N_LAD)-lad0+ONDAS-1u)/ONDAS;
        const uint32_t it_max=tpw<it_disp ? tpw : it_disp;
        if(it_max==0u)continue;
        #pragma unroll 1
        for(int j0=0;j0<n;j0+=JA) {
            const int mp=(n-j0)<JA ? (n-j0) : JA;
            float coef[JA];
            #pragma unroll
            for(int j=0;j<JA;++j)coef[j]=j<mp ? sl->coef[j0+j] : 0.f;
            for(int k=int(threadIdx.x);k<mp*NB;k+=blockDim.x) {
                const int j=k/NB,u=k-j*NB;
                const uint4* hm=mw_linha_vagas<const uint4,V>(h_vagas,base+uint32_t(j0+j),NB);
                xs[j*NB+mw_posicao_lds<L>(uint32_t(u))]=hm[u];
            }
            uint4 vd[Geo::T];
            uint32_t ed[Geo::T];
            int ln=int(lad0+uint32_t(onda))*Geo::W+sub;
            #pragma unroll
            for(int q=0;q<Geo::T;++q) {
                const int g=lado+L*q;
                vd[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln,g));
                ed[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln,g));
            }
            __syncthreads();
            #pragma unroll 1
            for(uint32_t it=0;it<it_max;++it) {
                const bool ha_prox=it+1u<it_max;
                const int ln_prox=ha_prox ? (int(lad0+(it+1u)*ONDAS+uint32_t(onda))*Geo::W+sub) : ln;
                float ad[JA];
                #pragma unroll
                for(int j=0;j<JA;++j)ad[j]=0.f;
                #pragma unroll
                for(int q=0;q<Geo::T;++q) {
                    uint32_t pd[16];
                    desquantizar_grupo(vd[q],pd);
                    const float fd=escala_grupo(ed[q]);
                    if(ha_prox) {
                        const int g=lado+L*q;
                        vd[q]=carregar_peso(dw+Geo::template desl_peso<true>(ln_prox,g));
                        ed[q]=carregar_escala(dsc+Geo::template desl_escala<true>(ln_prox,g));
                    }
                    #pragma unroll
                    for(int j=0;j<JA;++j)
                        if(j<mp)ad[j]=fmaf(produto_grupo<L>(pd,xs+j*NB+mw_grupo_lds<L>(q,lado),0.f),fd,ad[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                #pragma unroll
                for(int j=0;j<JA;++j) {
                    if(j<mp) {
                        const float v=somar_grupo<L>(ad[j]);
                        if(lado==0)mw_linha_vagas<float,V>(ys_vagas,base+uint32_t(j0+j),OCULTO)[ln]=coef[j]*v;
                    }
                }
                ln=ln_prox;
            }
            __syncthreads();
        }
    }
}

/**
 * COMBINAR (CORPO 46) forma por vagas: soma as 11 linhas compactas da TabelaSlots unificada (tabela[0]) para cada
 * vaga v = 0..V-1 no token local t.cabeca e grava em y[v], na ordem exata de experts (δ = 0).
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa COMBINAR por vagas (3*V acessos, cabeca = token local 0..3)
 * @return void
 * @llmdoc B7.1b: corta 5.760 tarefas em J4 com 0 LDS, 0 barreiras e soma FP32 bit-exata.
 */
template<uint32_t V>
__device__ __noinline__ void executar_moe_w4a16_combinar_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* tab=mw_ptr<const ::f3moe::TabelaSlots>(c,t,0u);
    const float* ys_vagas[V];
    float* y_vagas[V];
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        ys_vagas[v]=mw_ptr<const float>(c,t,v*3u+1u);
        y_vagas[v]=mw_ptr<float>(c,t,v*3u+2u);
    }
    constexpr uint32_t NL=::f3moe::LINHAS_TOKEN;
    const uint32_t dm=uint32_t(t.cabeca);
    #pragma unroll
    for(uint32_t v=0;v<V;++v) {
        const uint32_t mg=v*4u+dm;
        const uint32_t nl=mw_uniforme(tab->n_linhas[mg]);
        uint32_t ln[NL];
        #pragma unroll
        for(uint32_t k=0;k<NL;++k)ln[k]=k<nl ? mw_uniforme(tab->linha[mg][k]) : 0u;
        for(uint32_t i=t.inicio+threadIdx.x;i<t.inicio+t.quantidade;i+=blockDim.x) {
            float vals[NL];
            #pragma unroll
            for(uint32_t k=0;k<NL;++k)
                vals[k]=k<nl ? mw_linha_vagas<const float,V>(ys_vagas,ln[k],::f3moe::OCULTO)[i] : 0.f;
            float acc=0.f;
            #pragma unroll
            for(uint32_t k=0;k<NL;++k)if(k<nl)acc+=vals[k];
            y_vagas[v][size_t(dm)*::f3moe::OCULTO+i]=acc;
        }
    }
}

/**
 * Despacho das tarefas MoE W4A16 pelo CORPO.
 *
 * @param c configuração do runtime
 * @param t tarefa aceita por moe_w4a16_forma (contrato já conferido por validar_tarefa)
 * @return void
 * @llmdoc Chamado por moe_despacho_corpos.inc antes das formas FP8 (executar() e o laço do programa estático). As
 *   formas por vagas (B7.1a/b) só são despachadas quando propriedades_modelo::LOTE_REAL_MOE e LOTE_REAL_MOE_UNIFICADO
 *   valem (Qwen3.8-Flash-Next); no Qwen4 o `if constexpr` descarta esses ramos e os templates por vagas não são
 *   instanciados.
 */
__device__ __forceinline__ void executar_moe_w4a16(const ConfigRuntime& c,const TarefaGPU& t) {
    switch(parametro(c,t,Parametro::CORPO)) {
    case 40:
        if constexpr(::propriedades_modelo::LOTE_REAL_MOE) {
            if(const uint32_t partes=moe_roteador_partes(c,t)) {
                switch(partes) {
                case 2u: executar_moe_w4a16_roteador_vagas<2u>(c,t);return;
                case 3u: executar_moe_w4a16_roteador_vagas<3u>(c,t);return;
                default: executar_moe_w4a16_roteador_vagas<4u>(c,t);return;
                }
            }
        }
        executar_moe_w4a16_roteador(c,t);return;
    case 43:
        if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
            if(const uint32_t partes=moe_gate_up_partes(c,t)) {
                switch(partes) {
                case 2u: mw_gate_up_vagas_pequeno<2u>(c,t);mw_gate_up_vagas_lote8<2u>(c,t);return;
                case 3u: mw_gate_up_vagas_pequeno<3u>(c,t);mw_gate_up_vagas_lote8<3u>(c,t);return;
                default: mw_gate_up_vagas_pequeno<4u>(c,t);mw_gate_up_vagas_lote8<4u>(c,t);return;
                }
            }
        }
        executar_moe_w4a16_gate_up(c,t);return;
    case 45:
        if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
            if(const uint32_t partes=moe_down_partes(c,t)) {
                switch(partes) {
                case 2u: mw_down_vagas<2u>(c,t);return;
                case 3u: mw_down_vagas<3u>(c,t);return;
                default: mw_down_vagas<4u>(c,t);return;
                }
            }
        }
        executar_moe_w4a16_down(c,t);return;
    default:
        if constexpr(::propriedades_modelo::LOTE_REAL_MOE_UNIFICADO) {
            if(const uint32_t partes=moe_combinar_partes(c,t)) {
                switch(partes) {
                case 2u: executar_moe_w4a16_combinar_vagas<2u>(c,t);return;
                case 3u: executar_moe_w4a16_combinar_vagas<3u>(c,t);return;
                default: executar_moe_w4a16_combinar_vagas<4u>(c,t);return;
                }
            }
        }
        executar_moe_w4a16_combinar(c,t);return;
    }
}
#endif
