// U4 (R32): camada QSA de decode inteira na lista composta do persistente (U2 HC +
// U3 GDN). Incluido no fim de persistente.hip; os testes
// CPU compilam somente os contratos (MK_QSA_COMPOSTO_CONTRATOS_CPU).
//
// Reorganizacao de lancamento, nao de matematica: cada CORPO 20..29 monta a
// MESMA Entrada ABI das operacoes r5/r7 (atom_bridge.h) a partir dos bindings e
// faixas explicitas da tarefa e chama o corpo __device__ da operacao
// (qsa_*_corpo em persistente.hip), com o indice de bloco vindo da
// tarefa. Valores vivos (slots, paginas, request->linha da tabela, posicoes,
// comprimentos, PAD) continuam lidos na GPU pelo proprio corpo, como hoje.
//
// Corpos (Parametro::CORPO):
//  20 GEMM            projecao BF16 policy0 (qkv 13312x2560, index_qk 640x2560,
//                     o 2560x6144): um tile 16x16 = um bloco de qsa_projecao_corpo
//                     (arvores Original M1/M4/M8 e generico nas demais M)
//  21 NORMA           op2 (DualRMS q/k Gemma BF16 na árvore Triton)
//  22 NORMA           op7 (indexer Gemma BF16 com cast truncado OPUS rm2)
//  23 QSA_PREPARAR    MRoPE BF16 de um token (todas as heads q/k em sequencia)
//  24 QSA_CACHE       store K/V (reshape_and_cache_flash) das M linhas, pools K/V
//  25 QSA_CACHE       store indexer BF16 (raw_key ou compressed_key) das M linhas
//  26 QSA_COMPRIMIR   pooling ratio4 de uma linha (op1)
//  27 QSA_SELECIONAR  score (/sqrt(di), DEF-Q1) + selecao radix de uma linha
//  28 QSA_ATENDER     GQA esparsa paginada (row,head), split-KV + reducer no CTA
//  29 QSA_ATENDER     gate sigmoid_mul BF16 de uma linha (op4)
//  30 COPIAR          U4b: posicoes RoPE da passada 0 do draft (target + 1) de um request
//  31 COPIAR          U4b: metadados QSA do draft de um request na passada k>=1
//                     (porta literal de _draft_decode_metadata + avancos do EagleProposer)
// 30/31 leem num_bonus do CORPO 64 (saida U6 no mesmo binario).
// 32..39 reservados (PTPC policy2 etc.).
//
// Status I32 dos callers continua publicado (layout por tarefa); nao e lido
// pela lista. Projecao policy2 (PTPC) nao e admitida neste U4.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"
// U4b (R34): metadados QSA do draft MTP calculados na lista a partir do aceite
// publicado pela verificacao (CORPO 64), sem fronteira de lancamento.
namespace megakernel::qsa_composto {
enum CorpoU4 : uint32_t { PROJ=20,NORMA_QSA=21,NORMA_INDEXER=22,ROPE=23,KV=24,CACHE_INDICE=25,
    POOLING=26,SELETOR=27,ATENCAO=28,GATE=29,DRAFT_POSICOES=30,DRAFT_METADADOS=31 };
__device__ bool corpo_u4(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t k=parametro(c,t,Parametro::CORPO);
    return k>=20 && k<=39;
}
__device__ inline bool span(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,TipoDado dt,uint64_t n) {
    if(a.buffer>=c.nbuffers || a.modo!=modo || !n)return false;
    const auto b=c.vinculos[a.buffer];
    return b.endereco && b.dtype==uint32_t(dt) && inicio(a)<=b.elementos && tamanho(a)==n &&
        n<=b.elementos-inicio(a) && b.imutavel<=1 && (!(modo&2) || !b.imutavel);
}
__device__ inline bool inteiro(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,TipoDado dt,uint64_t n) {
    return span(c,a,modo,dt,n) && !inicio(a) && c.vinculos[a.buffer].elementos==n;
}
// Pool/estado inteiro (acesso indireto por slot/pagina declara o binding todo).
__device__ inline bool pool(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,uint64_t unidade,uint64_t igual=0) {
    if(a.buffer>=c.nbuffers)return false;
    const uint64_t n=c.vinculos[a.buffer].elementos;
    return n && !(n%unidade) && (!igual || n==igual) && inteiro(c,a,modo,TipoDado::BF16,n);
}
__device__ inline uint32_t dtype(const ConfigRuntime& c,const AcessoGPU& a) {
    return a.buffer<c.nbuffers ? c.vinculos[a.buffer].dtype:0;
}
__device__ inline bool ro(const ConfigRuntime& c,const AcessoGPU& a) { return c.vinculos[a.buffer].imutavel==1; }
// Controles vivos (slots, token_to_req, posicoes logicas, slots comprimidos, seq_lens).
// Sem U4b: entrada readonly do ModelRunner. Com U4b (R34, exige a saida U6 na mesma
// lista): tambem um intermediario produzido pelos CORPOS 30/31 (metadados do draft
// entre as passadas); a admissao HOST exige writer unico e RAW por dependencia
// direta desse writer (admitir_composto), entao um controle mutavel sem produtor
// na lista continua recusado. A tabela de paginas segue sempre readonly.
__device__ inline bool ctl(const ConfigRuntime& c,const AcessoGPU& a) {
    return c.vinculos[a.buffer].imutavel<=1;
}
__device__ inline uint64_t base(const ConfigRuntime& c,const AcessoGPU& a) { return c.vinculos[a.buffer].endereco; }
__device__ inline uint64_t elems(const ConfigRuntime& c,const AcessoGPU& a) { return c.vinculos[a.buffer].elementos; }
__device__ inline uint64_t ender(const ConfigRuntime& c,const AcessoGPU& a,uint64_t bytes) {
    return base(c,a)+inicio(a)*bytes;
}
__device__ inline bool distintos(const AcessoGPU* a,uint32_t n) {
    for(uint32_t i=0;i<n;++i)for(uint32_t j=0;j<i;++j)if(a[i].buffer==a[j].buffer)return false;
    return true;
}
__device__ inline uint64_t p(const ConfigRuntime& c,const TarefaGPU& t,Parametro id,uint64_t padrao=0) {
    return parametro(c,t,id,padrao);
}
// Linhas com passo constante (spans de uma linha por request/token).
__device__ inline bool linhas(const ConfigRuntime& c,const AcessoGPU* a,uint32_t m,uint64_t n,uint64_t minimo,uint64_t& passo) {
    passo=minimo;
    for(uint32_t r=0;r<m;++r)if(a[r].buffer!=a[0].buffer || !span(c,a[r],1,TipoDado::BF16,n))return false;
    if(m>1)passo=inicio(a[1])-inicio(a[0]);
    if(passo<minimo || passo>0xffffffffu)return false;
    for(uint32_t r=0;r<m;++r)if(inicio(a[r])!=inicio(a[0])+uint64_t(r)*passo)return false;
    return true;
}

// CORPO 20: tile de qsa_projecao_corpo policy0 (BF16). status recebe o endereco
// de saida apenas para o validador ABI: o ramo policy0 nunca escreve status.
__device__ inline bool montar_proj(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAProjecao& e,
        uint32_t& bx,uint32_t& by) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=p(c,t,Parametro::M),n=p(c,t,Parametro::N),k=p(c,t,Parametro::K);
    if(t.opcode!=uint32_t(Opcode::GEMM) || p(c,t,Parametro::FP8) || p(c,t,Parametro::ENTRADA_ISOLADA) ||
       !((n==13312 && k==2560) || (n==640 && k==2560) || (n==2560 && k==6144)) || !m || m>32 ||
       t.cabeca<0 || uint64_t(t.cabeca)>=(m+15)/16 || t.inicio%16 || t.inicio>=n ||
       t.quantidade!=16)return false;
    const uint32_t rows=uint32_t(m-uint64_t(t.cabeca)*16<16 ? m-uint64_t(t.cabeca)*16:16);
    if(t.acessos_quantidade!=2+rows || !inteiro(c,a[0],1,TipoDado::BF16,m*k) ||
       !inteiro(c,a[1],1,TipoDado::BF16,n*k) || !ro(c,a[1]) || !distintos(a,3))return false;
    for(uint32_t r=0;r<rows;++r)
        if(a[2+r].buffer!=a[2].buffer || !span(c,a[2+r],2,TipoDado::BF16,16) ||
           inicio(a[2+r])!=(uint64_t(t.cabeca)*16+r)*n+t.inicio)return false;
    if(elems(c,a[2])!=m*n)return false;
    e={};e.x=base(c,a[0]);e.w=base(c,a[1]);e.out=base(c,a[2]);e.status=e.out;
    e.rows=m;e.n=n;e.k=k;e.x_stride=k;e.shuffled=0;e.policy=0;
    bx=t.inicio/16;by=uint32_t(t.cabeca);
    return atom::qsa_projecao_configuracao_valida(e);
}
// CORPOS 21/22: uma (linha,head) de qsa_operacao_corpo op2/op7, ponteiros ja
// deslocados pela faixa explicita (bloco 0, rows=heads=1).
__device__ inline bool montar_norma(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e,uint32_t op) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t d=t.quantidade;
    if(t.opcode!=uint32_t(Opcode::NORMA) || t.acessos_quantidade!=4)return false;
    const uint32_t wdt=dtype(c,a[1]);
    if((d!=128 && d!=256) || (op==7 && d!=128) || !span(c,a[0],1,TipoDado::BF16,d) ||
       !inteiro(c,a[1],1,wdt==uint32_t(TipoDado::F32)?TipoDado::F32:TipoDado::BF16,d) || !ro(c,a[1]) ||
       !span(c,a[2],2,TipoDado::BF16,d) || !span(c,a[3],2,TipoDado::I32,1) || !distintos(a,4))return false;
    e={};e.operacao=op;e.x=ender(c,a[0],2);e.w=base(c,a[1]);e.out=ender(c,a[2],2);e.status=ender(c,a[3],4);
    e.rows=1;e.heads=1;e.dim=d;e.x_stride=d;e.x_head_stride=d;
    e.weight_dtype=wdt==uint32_t(TipoDado::F32);e.epsilon_bits=p(c,t,Parametro::EPS_BITS,0x358637bdu);
    e.gemma=p(c,t,Parametro::GEMMA);
    return atom::qsa_operacao_configuracao_valida(e);
}
// CORPO 23: MRoPE de um token (tokens=1); o laco percorre as heads q e k.
// Acessos: q, out_q, cos, sin, pos, status [, k, out_k]. TAMANHO = passo do
// eixo das posicoes (0: posicao 1D; M: [3,M]; 1: [M,3] transposta).
__device__ inline bool montar_rope(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSARoPE& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t d=p(c,t,Parametro::DIM),hq=p(c,t,Parametro::HEADS_Q),hk=p(c,t,Parametro::HEADS_KV),
        cap=p(c,t,Parametro::CONTEXTO),sec=p(c,t,Parametro::GRUPOS),eixo=p(c,t,Parametro::TAMANHO),
        inter=p(c,t,Parametro::ENTRADA_ISOLADA);
    if(t.opcode!=uint32_t(Opcode::QSA_PREPARAR) || hk>dimensoes_modelo::ATENCAO_CABECAS_KV ||
       t.acessos_quantidade!=(hk?8u:6u))return false;
    const TipoDado tab=dtype(c,a[2])==uint32_t(TipoDado::F32)?TipoDado::F32:TipoDado::BF16;
    if((d!=dimensoes_modelo::INDEXADOR_DIM_CABECA && d!=dimensoes_modelo::ATENCAO_DIM_CABECA) || !hq || hq>128 ||
       p(c,t,Parametro::ROTARY)!=64 || !cap || cap>1048576 || inter>1 || eixo>0xffffffffu || sec>>24 || !span(c,a[0],1,TipoDado::BF16,hq*d) ||
       !span(c,a[1],2,TipoDado::BF16,hq*d) || !inteiro(c,a[2],1,tab,cap*32) || !ro(c,a[2]) ||
       !inteiro(c,a[3],1,tab,cap*32) || !ro(c,a[3]) || !span(c,a[4],1,TipoDado::I64,eixo?2*eixo+1:1) ||
       !span(c,a[5],2,TipoDado::I32,1) ||
       (hk && (!span(c,a[6],1,TipoDado::BF16,hk*d) || !span(c,a[7],2,TipoDado::BF16,hk*d))) ||
       !distintos(a,hk?8u:6u))return false;
    e={};e.q=ender(c,a[0],2);e.k=hk?ender(c,a[6],2):e.q;e.out_q=ender(c,a[1],2);e.out_k=hk?ender(c,a[7],2):e.out_q;
    e.cos=base(c,a[2]);e.sin=base(c,a[3]);e.pos=ender(c,a[4],8);e.status=ender(c,a[5],4);
    e.tokens=1;e.q_heads=hq;e.k_heads=hk;e.dim=d;e.rotary=64;e.posicoes_capacidade=cap;
    e.q_stride=hq*d;e.q_head_stride=d;e.k_stride=hk*d;e.k_head_stride=d;e.pos_axis_stride=eixo;e.pos_stride=1;
    e.section_t=sec&255;e.section_h=(sec>>8)&255;e.section_w=(sec>>16)&255;e.interleaved=inter;
    e.tabela_dtype=tab==TipoDado::F32?1:2;
    return atom::qsa_rope_configuracao_valida(e);
}
// CORPO 24: store K/V (op5) das M linhas. Acessos: k, k_cache, v_cache, slots,
// status, v[0..M) (linhas do qkv com passo constante).
__device__ inline bool montar_kv(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),pagina=p(c,t,Parametro::PAGINA);
    const uint64_t linha=pagina*dimensoes_modelo::ATENCAO_DIM_KV;uint64_t passo=0;
    if(t.opcode!=uint32_t(Opcode::QSA_CACHE) || !m || m>32 || t.acessos_quantidade!=5+m || pagina!=16 ||
       p(c,t,Parametro::HEADS_KV)!=dimensoes_modelo::ATENCAO_CABECAS_KV ||
       p(c,t,Parametro::DIM)!=dimensoes_modelo::ATENCAO_DIM_CABECA ||
       !inteiro(c,a[0],1,TipoDado::BF16,m*dimensoes_modelo::ATENCAO_DIM_KV) ||
       !pool(c,a[1],3,linha) || !pool(c,a[2],3,linha,elems(c,a[1])) ||
       !inteiro(c,a[3],1,TipoDado::I64,m) || !ctl(c,a[3]) || !inteiro(c,a[4],2,TipoDado::I32,m) ||
       !distintos(a,6) ||
       !linhas(c,a+5,uint32_t(m),dimensoes_modelo::ATENCAO_DIM_KV,dimensoes_modelo::ATENCAO_DIM_KV,passo))return false;
    e={};e.operacao=5;e.x=base(c,a[0]);e.y=ender(c,a[5],2);e.out=base(c,a[1]);e.w=base(c,a[2]);
    e.slots=base(c,a[3]);e.status=base(c,a[4]);e.rows=m;e.pages=elems(c,a[1])/linha;e.page=pagina;
    e.heads=dimensoes_modelo::ATENCAO_CABECAS_KV;e.dim=dimensoes_modelo::ATENCAO_DIM_CABECA;
    e.x_stride=dimensoes_modelo::ATENCAO_DIM_KV;e.x_head_stride=dimensoes_modelo::ATENCAO_DIM_CABECA;e.y_stride=passo;
    e.y_head_stride=dimensoes_modelo::ATENCAO_DIM_CABECA;
    return atom::qsa_operacao_configuracao_valida(e);
}
// CORPO 25: store indexer BF16 (qsa_cache_bf16_corpo) das M linhas. Acessos:
// cache, slots, status, valores[0..M).
__device__ inline bool montar_cache(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSACache& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),pagina=p(c,t,Parametro::PAGINA);
    uint64_t passo=0;
    if(t.opcode!=uint32_t(Opcode::QSA_CACHE) || !m || m>32 || t.acessos_quantidade!=3+m || !pagina || pagina>4096 ||
       !pool(c,a[0],3,pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA) ||
       !inteiro(c,a[1],1,TipoDado::I64,m) || !ctl(c,a[1]) || !inteiro(c,a[2],2,TipoDado::I32,m) ||
       !distintos(a,4) ||
       !linhas(c,a+3,uint32_t(m),dimensoes_modelo::INDEXADOR_DIM_CABECA,dimensoes_modelo::INDEXADOR_DIM_CABECA,passo))
        return false;
    e={};e.values=ender(c,a[3],2);e.cache=base(c,a[0]);e.slots=base(c,a[1]);e.status=base(c,a[2]);
    e.linhas=m;e.paginas=elems(c,a[0])/(pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.pagina=pagina;e.heads=1;
    e.dim=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e.stride_row=passo;e.stride_head=dimensoes_modelo::INDEXADOR_DIM_CABECA;e.stride_dim=1;
    return atom::qsa_cache_configuracao_valida(e);
}
// Tabela/requests/lens readonly comuns (PARTES=linhas da tabela, TAMANHO=colunas).
__device__ inline bool controles(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& tabela,const AcessoGPU& req,
        uint64_t m,uint64_t& rr,uint64_t& cols) {
    rr=p(c,t,Parametro::PARTES);cols=p(c,t,Parametro::TAMANHO);
    return rr>=1 && rr<=8 && cols>=1 && cols<=131072 && inteiro(c,tabela,1,TipoDado::I32,rr*cols) && ro(c,tabela) &&
        inteiro(c,req,1,TipoDado::I32,m) && ctl(c,req);
}
// CORPO 26: pooling op1 de uma linha (t.inicio). Acessos: raw, tabela, requests,
// posicoes logicas, slots comprimidos, pooled, primeiras posicoes, status.
__device__ inline bool montar_pooling(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),row=t.inicio;
    uint64_t rr=0,cols=0;
    if(t.opcode!=uint32_t(Opcode::QSA_COMPRIMIR) || !m || m>32 || row>=m || t.acessos_quantidade!=8 ||
       p(c,t,Parametro::PAGINA)!=16 || p(c,t,Parametro::ROPE_DESLOCAMENTO)>1 ||
       !pool(c,a[0],1,16*dimensoes_modelo::INDEXADOR_DIM_CABECA) || !controles(c,t,a[1],a[2],m,rr,cols) ||
       !inteiro(c,a[3],1,TipoDado::I64,m) || !ctl(c,a[3]) ||
       !inteiro(c,a[4],1,TipoDado::I64,m) || !ctl(c,a[4]) ||
       !span(c,a[5],2,TipoDado::BF16,dimensoes_modelo::INDEXADOR_DIM_CABECA) ||
       inicio(a[5])!=row*dimensoes_modelo::INDEXADOR_DIM_CABECA || elems(c,a[5])!=m*dimensoes_modelo::INDEXADOR_DIM_CABECA ||
       !span(c,a[6],2,TipoDado::I64,3) || inicio(a[6])!=row*3 || elems(c,a[6])!=m*3 ||
       !span(c,a[7],2,TipoDado::I32,1) || inicio(a[7])!=row || elems(c,a[7])!=m || !distintos(a,8))return false;
    e={};e.operacao=1;e.x=base(c,a[0]);e.table=base(c,a[1]);e.requests=base(c,a[2]);e.positions=base(c,a[3]);
    e.slots=base(c,a[4]);e.out=base(c,a[5]);e.aux=base(c,a[6]);e.status=base(c,a[7]);
    e.rows=m;e.pages=elems(c,a[0])/(16*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.page=16;e.heads=1;
    e.dim=dimensoes_modelo::INDEXADOR_DIM_CABECA;e.x_stride=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e.x_head_stride=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e.table_rows=rr;e.table_cols=cols;e.table_stride=cols;e.request_dtype=0;
    e.pos_offset=p(c,t,Parametro::ROPE_DESLOCAMENTO);
    return atom::qsa_operacao_configuracao_valida(e);
}
// R69c: CORPO 27 com os scores publicados pelas tarefas CORPO 34.
__device__ inline bool seletor_score_pronto(const ConfigRuntime& c,const TarefaGPU& t) {
    return p(c,t,Parametro::ENTRADA_ISOLADA)==1;
}
// ALARGA-SEL: faixa [K_INICIO, K_INICIO+K_QUANTIDADE) das posicoes de ids/out da linha (parte do seletor);
// K_QUANTIDADE == 0 = linha inteira (contrato de antes). Faixa em multiplos de ratio (4; o fim pode ser a largura),
// so com largura 2051, scores prontos (ENTRADA_ISOLADA=1) e faixa >= 512 posicoes (scratch dos n <= 512 grupos dos
// caminhos legados dentro da propria faixa). So a parte com inicio 0 tem o acesso de erros (10 acessos; as demais 9).
// Fora de linha (o contrato é inlinado no despacho: as buscas extras de parâmetro subiam a pressão de registradores
// do executar_forward). Devolve f0 | fq<<32, ou ~0 se a faixa está fora do contrato.
__device__ __attribute__((noinline)) uint64_t seletor_fatia(const ConfigRuntime& c,const TarefaGPU& t,uint64_t largura) {
    const uint64_t f0=p(c,t,Parametro::K_INICIO),fq=p(c,t,Parametro::K_QUANTIDADE);
    if(f0>0xffffffffu || fq>0xffffffffu)return ~uint64_t(0);
    const bool ok=!fq ? !f0 : largura==2051 && seletor_score_pronto(c,t) && f0%4==0 && fq>=512 && f0+fq<=largura &&
        (f0+fq==largura || (f0+fq)%4==0);
    return ok ? f0|(fq<<32) : ~uint64_t(0);
}
// CORPO 27: score+selecao de uma linha (qsa_score_select_corpo). Acessos: query,
// cache comprimido, tabela, requests, posicoes, lens, scores, ids I64, saida I32, erros.
__device__ inline bool montar_seletor(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSA& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),row=t.inicio,
        pagina=p(c,t,Parametro::PAGINA),largura=p(c,t,Parametro::SELECIONADOS),gcap=p(c,t,Parametro::GRUPOS);
    uint64_t rr=0,cols=0;
    const uint64_t fx=seletor_fatia(c,t,largura);
    if(fx==~uint64_t(0))return false;
    const uint64_t f0=fx&0xffffffffu,fq=fx>>32;
    const bool fatia=fq!=0,erros=!fatia || !f0;const uint64_t q=fatia ? fq:largura;
    if(t.opcode!=uint32_t(Opcode::QSA_SELECIONAR) || !m || m>32 || row>=m || t.acessos_quantidade!=(erros ? 10u:9u) ||
       !pagina || pagina>1024 || !largura || largura>2051 || !gcap || gcap>32768 ||
       !span(c,a[0],1,TipoDado::BF16,dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA) ||
       inicio(a[0])!=row*(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA) ||
       elems(c,a[0])!=m*(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA) ||
       !pool(c,a[1],1,pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA) || !controles(c,t,a[2],a[3],m,rr,cols) ||
       !inteiro(c,a[4],1,TipoDado::I64,m) || !ctl(c,a[4]) ||
       !inteiro(c,a[5],1,TipoDado::I32,rr) || !ctl(c,a[5]) ||
       !span(c,a[6],seletor_score_pronto(c,t) ? 1:2,TipoDado::F32,gcap) || inicio(a[6])!=row*gcap || elems(c,a[6])!=m*gcap ||
       !span(c,a[7],2,TipoDado::I64,q) || inicio(a[7])!=row*largura+f0 || elems(c,a[7])!=m*largura ||
       !span(c,a[8],2,TipoDado::I32,q) || inicio(a[8])!=row*largura+f0 || elems(c,a[8])!=m*largura ||
       (erros && (!span(c,a[9],2,TipoDado::I32,1) || inicio(a[9])!=row || elems(c,a[9])!=m)) ||
       !distintos(a,erros ? 10u:9u))return false;
    e={};e.query=base(c,a[0]);e.cache=base(c,a[1]);e.tabela=base(c,a[2]);e.requests=base(c,a[3]);
    e.posicoes=base(c,a[4]);e.comprimentos=base(c,a[5]);e.scores=base(c,a[6]);e.ids=base(c,a[7]);
    // ALARGA-SEL: parte sem o acesso de erros: o campo recebe a saida so para o validador (o corpo nao grava erros).
    e.saida=base(c,a[8]);e.erros=erros ? base(c,a[9]):e.saida;e.linhas=m;
    e.paginas=elems(c,a[1])/(pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.pagina=pagina;
    e.heads=dimensoes_modelo::INDEXADOR_CABECAS;e.dim=dimensoes_modelo::INDEXADOR_DIM_CABECA;e.requisicoes=rr;e.colunas=cols;
    e.largura=largura;e.grupos_capacidade=gcap;
    e.query_stride=dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA;e.tabela_stride=cols;
    e.saida_stride=largura;
    e.budget=p(c,t,Parametro::BUDGET);e.ratio=p(c,t,Parametro::COMPRESSAO);
    return atom::qsa_configuracao_valida(e);
}
// CORPO 28: GQA de (linha=t.inicio, head=t.cabeca). Acessos: q, k_cache,
// v_cache, ids I32, tabela, requests, saida [, status somente na head 0].
// Nas heads!=0 o corpo nao escreve status; o campo recebe a saida so para o validador.
__device__ inline bool montar_atencao(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e,uint64_t& bloco) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),row=t.inicio,
        largura=p(c,t,Parametro::SELECIONADOS),pagina=p(c,t,Parametro::PAGINA);
    const int32_t h=t.cabeca;uint64_t rr=0,cols=0;
    if(t.opcode!=uint32_t(Opcode::QSA_ATENDER) || !m || m>32 || row>=m || h<0 || h>=24 ||
       t.acessos_quantidade!=(h?7u:8u) || p(c,t,Parametro::HEADS_Q)!=24 || p(c,t,Parametro::HEADS_KV)!=2 ||
       p(c,t,Parametro::DIM)!=256 || pagina!=16 || !largura || largura>2051 ||
       !span(c,a[0],1,TipoDado::BF16,256) || inicio(a[0])!=(row*24+uint64_t(h))*256 || elems(c,a[0])!=m*6144 ||
       !pool(c,a[1],1,16*512) || !pool(c,a[2],1,16*512,elems(c,a[1])) ||
       !span(c,a[3],1,TipoDado::I32,largura) || inicio(a[3])!=row*largura || elems(c,a[3])!=m*largura ||
       !controles(c,t,a[4],a[5],m,rr,cols) ||
       !span(c,a[6],2,TipoDado::BF16,256) || inicio(a[6])!=(row*24+uint64_t(h))*256 || elems(c,a[6])!=m*6144 ||
       (!h && (!span(c,a[7],2,TipoDado::I32,1) || inicio(a[7])!=row || elems(c,a[7])!=m)) ||
       !distintos(a,h?7u:8u))return false;
    e={};e.operacao=3;e.x=base(c,a[0]);e.y=base(c,a[1]);e.w=base(c,a[2]);e.aux=base(c,a[3]);
    e.table=base(c,a[4]);e.requests=base(c,a[5]);e.out=base(c,a[6]);e.status=h?e.out:base(c,a[7]);
    e.rows=m;e.pages=elems(c,a[1])/(16*512);e.page=16;e.heads=24;e.kv_heads=2;e.dim=256;e.width=largura;
    e.table_rows=rr;e.table_cols=cols;e.x_stride=6144;e.x_head_stride=256;e.indices_stride=largura;
    e.table_stride=cols;e.request_dtype=0;e.scale_bits=p(c,t,Parametro::EPS_BITS);
    e.qsa_kv_splits=p(c,t,Parametro::QSA_KV_SPLITS);e.qsa_block_n=p(c,t,Parametro::QSA_BLOCK_N);
    bloco=row*24+uint64_t(h);
    return atom::qsa_operacao_configuracao_valida(e);
}
// CORPO 29: sigmoid_mul de uma linha (op4). Acessos: x, gate, saida, status.
__device__ inline bool montar_gate(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    if(t.opcode!=uint32_t(Opcode::QSA_ATENDER) || t.acessos_quantidade!=4 || t.quantidade!=dimensoes_modelo::ATENCAO_DIM ||
       !span(c,a[0],1,TipoDado::BF16,dimensoes_modelo::ATENCAO_DIM) ||
       !span(c,a[1],1,TipoDado::BF16,dimensoes_modelo::ATENCAO_DIM) ||
       !span(c,a[2],2,TipoDado::BF16,dimensoes_modelo::ATENCAO_DIM) || !span(c,a[3],2,TipoDado::I32,1) ||
       !distintos(a,4))return false;
    e={};e.operacao=4;e.x=ender(c,a[0],2);e.y=ender(c,a[1],2);e.out=ender(c,a[2],2);e.status=ender(c,a[3],4);
    e.rows=1;e.heads=1;e.dim=dimensoes_modelo::ATENCAO_DIM;e.x_stride=dimensoes_modelo::ATENCAO_DIM;
    e.x_head_stride=dimensoes_modelo::ATENCAO_DIM;e.gate_width=dimensoes_modelo::ATENCAO_DIM;
    e.y_stride=dimensoes_modelo::ATENCAO_DIM;
    return atom::qsa_operacao_configuracao_valida(e);
}
// ---------------------------------------------------------------------------
// U4b (R34): controles QSA do draft MTP entre as 3 passadas, no mesma lista.
// No ATOM 922b3519 o host/eager calcula (EagleProposer.propose,
// eagle_proposer.py:621-886; Qwen4ExpMetadataBuilder.prepare_mtp_decode,
// qwen4_exp_attn.py:635-683; _draft_decode_metadata, qwen4_exp/ops/qsa.py:89-121):
//   passada 0: attn_metadata do target inalterado (mesmos slot_mapping, tabela,
//              token_to_req, posicoes logicas, slots comprimidos, seq_lens) e
//              positions = target_positions + 1 (eagle_proposer.py:651)      -> CORPO 30
//   passada 1: positions = index_select(pos0, -1, cu_seqlens_q[b]+num_bonus) + 1;
//              context_lens[:N] += 1; kernel com reject = mtp_k - num_bonus   -> CORPO 31 (K=T)
//   passada 2: positions += 1; context_lens[:N] += 1; kernel sem reject       -> CORPO 31 (K=0)
// Inteiros com a aritmetica do Triton (int32 com wrap, divsi/remsi truncados);
// PAD (b >= requests reais): comprimento 0, posicao -1, request -1, slot -1.
// Valores vivos (num_bonus, requests reais, coluna da pagina) sao conferidos na
// validacao antes do corpo (validar roda depois dos produtores): fora do contrato e
// DESCRITOR_INVALIDO, nunca leitura fora da linha da tabela.
__device__ inline int32_t u4b_i32(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i=0) {
    return reinterpret_cast<const int32_t*>(c.vinculos[a.buffer].endereco)[inicio(a)+i];
}
__device__ inline int64_t u4b_i64(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i=0) {
    return reinterpret_cast<const int64_t*>(c.vinculos[a.buffer].endereco)[inicio(a)+i];
}
__device__ inline bool u4b_distintos(const uint32_t* ids,uint32_t n) {
    for(uint32_t i=0;i<n;++i)for(uint32_t j=0;j<i;++j)if(ids[i]==ids[j])return false;
    return true;
}
// CORPO 30 (COPIAR, request b = t.requisicao): passada 0, positions = target + 1.
// Parametros: M = B*T, TAMANHO = T, PARTES = E eixos (1: [M]; 3: [3,passo]).
// Acessos: origem I64 [e*passo+b*T, T) (e<E; passo = stride(0) do target,
// >= M; 1D: passo = M) e destino I64 [e*M+b*T, T) (contiguo [E,M]).
__device__ inline bool contrato_draft_posicoes(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=p(c,t,Parametro::M),T=p(c,t,Parametro::TAMANHO),E=p(c,t,Parametro::PARTES);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || !m || m>32 || !T || T>4 || m%T || (E!=1 && E!=3) ||
       t.requisicao<0 || uint64_t(t.requisicao)>=m/T || t.acessos_quantidade!=2*E)return false;
    const uint64_t b=uint64_t(t.requisicao);
    if(a[0].buffer>=c.nbuffers || a[E].buffer>=c.nbuffers || a[0].buffer==a[E].buffer ||
       (E>1 && inicio(a[1])<inicio(a[0])))return false;
    const uint64_t passo=E>1 ? inicio(a[1])-inicio(a[0]) : m;
    if(passo<m || passo>0xffffffffu || elems(c,a[0])!=E*passo || elems(c,a[E])!=E*m)return false;
    for(uint64_t e=0;e<E;++e)
        if(a[e].buffer!=a[0].buffer || !span(c,a[e],1,TipoDado::I64,T) || inicio(a[e])!=e*passo+b*T ||
           a[E+e].buffer!=a[E].buffer || !span(c,a[E+e],2,TipoDado::I64,T) || inicio(a[E+e])!=e*m+b*T)return false;
    return true;
}
__device__ inline void executar_draft_posicoes(const ConfigRuntime& c,const TarefaGPU& t) {
    if(threadIdx.x)return;  // poucos inteiros por request
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=p(c,t,Parametro::TAMANHO),E=p(c,t,Parametro::PARTES);
    for(uint64_t e=0;e<E;++e) {
        int64_t* y=reinterpret_cast<int64_t*>(c.vinculos[a[E+e].buffer].endereco)+inicio(a[E+e]);
        for(uint64_t i=0;i<T;++i)y[i]=int64_t(uint64_t(u4b_i64(c,a[e],i))+1u);  // int64 + 1 (wrap do Torch)
    }
}
// CORPO 31 (COPIAR, request b): metadados da passada k>=1. Parametros: M = B
// (linhas da passada = requests), K = T na passada 1 (reject = T-1-num_bonus e
// ancora b*T+num_bonus) ou 0 nas seguintes, PARTES = E, TAMANHO = colunas da
// tabela (stride(0) do block_tables), PAGINA = 16, COMPRESSAO = 4.
// Acessos (ordem fixa):
//   0 comprimento anterior I32 [b] (seq_lens do target ou da passada k-1)
//   1 requests reais I32 [0,1) readonly (scheduled_bs: REAL do kernel)
//   2 tabela I32 [b*colunas, colunas) readonly
//   3..3+E posicoes RoPE anteriores I64: K ? [e*B*K+b*K, K) : [e*B+b, 1)
//   [num_bonus I32 [b] do CORPO 64]  (so com K)
//   +0 seq_lens I32 [b], +1 posicoes logicas I64 [b], +2 token_to_req I32 [b],
//   +3 slot_mapping I64 [b], +4 slots comprimidos I64 [b], +5.. posicoes I64 [e*B+b]
struct DraftMetadadosU4b { int32_t comprimento,requisicao;int64_t posicao,slot,comprimido;uint64_t ancora; };
__device__ inline bool contrato_draft_metadados(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t B=p(c,t,Parametro::M),K=p(c,t,Parametro::K),E=p(c,t,Parametro::PARTES),
        cols=p(c,t,Parametro::TAMANHO);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || !B || B>8 || (K && (K<2 || K>4)) || (E!=1 && E!=3) ||
       !cols || cols>131072 || p(c,t,Parametro::PAGINA)!=16 || p(c,t,Parametro::COMPRESSAO)!=4 ||
       t.requisicao<0 || uint64_t(t.requisicao)>=B || t.acessos_quantidade!=8+2*E+(K?1:0))return false;
    const uint64_t b=uint64_t(t.requisicao),w=K?K:1,o=3+E+(K?1:0);
    if(!span(c,a[0],1,TipoDado::I32,1) || inicio(a[0])!=b || elems(c,a[0])!=B ||
       !inteiro(c,a[1],1,TipoDado::I32,1) || !ro(c,a[1]) ||
       !span(c,a[2],1,TipoDado::I32,cols) || inicio(a[2])!=b*cols || elems(c,a[2])!=B*cols || !ro(c,a[2]))return false;
    for(uint64_t e=0;e<E;++e)
        if(a[3+e].buffer!=a[3].buffer || !span(c,a[3+e],1,TipoDado::I64,w) || inicio(a[3+e])!=e*B*w+b*w ||
           elems(c,a[3])!=E*B*w)return false;
    if(K && (!span(c,a[3+E],1,TipoDado::I32,1) || inicio(a[3+E])!=b || elems(c,a[3+E])!=B))return false;
    const TipoDado tipos[5]={TipoDado::I32,TipoDado::I64,TipoDado::I32,TipoDado::I64,TipoDado::I64};
    for(uint64_t i=0;i<5;++i)
        if(!span(c,a[o+i],2,tipos[i],1) || inicio(a[o+i])!=b || elems(c,a[o+i])!=B)return false;
    for(uint64_t e=0;e<E;++e)
        if(a[o+5+e].buffer!=a[o+5].buffer || !span(c,a[o+5+e],2,TipoDado::I64,1) || inicio(a[o+5+e])!=e*B+b ||
           elems(c,a[o+5])!=E*B)return false;
    uint32_t ids[11];uint32_t n=0;
    for(uint64_t i=0;i<4;++i)ids[n++]=a[i].buffer;
    if(K)ids[n++]=a[3+E].buffer;
    for(uint64_t i=0;i<6;++i)ids[n++]=a[o+i].buffer;
    return u4b_distintos(ids,n);
}
// Porta literal de _draft_decode_metadata para o request b, precedida do
// context_lens[:N] += 1 de _advance_decode_metadata. false: valor vivo fora do
// contrato (num_bonus fora de [0,K), requests reais fora de [0,B], coluna da
// pagina fora da tabela, onde o Triton leria fora da linha).
__device__ inline bool calcular_draft_metadados(const ConfigRuntime& c,const TarefaGPU& t,DraftMetadadosU4b& r) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t B=p(c,t,Parametro::M),K=p(c,t,Parametro::K),E=p(c,t,Parametro::PARTES),
        cols=p(c,t,Parametro::TAMANHO),pagina=p(c,t,Parametro::PAGINA),ratio=p(c,t,Parametro::COMPRESSAO);
    const uint64_t b=uint64_t(t.requisicao);
    const int32_t reais=u4b_i32(c,a[1]);
    if(reais<0 || uint64_t(reais)>B)return false;
    const bool live=int64_t(b)<int64_t(reais);
    int32_t comprimento=int32_t(uint32_t(u4b_i32(c,a[0]))+1u);  // context_lens[:running_bs] += 1
    r.ancora=0;
    if(K) {
        const int32_t nb=u4b_i32(c,a[3+E]);
        if(nb<0 || uint64_t(nb)>=K)return false;
        r.ancora=uint64_t(nb);
        // length -= tl.load(Reject + req, live, 0); Reject = mtp_k - num_bonus
        if(live)comprimento=int32_t(uint32_t(comprimento)-uint32_t(int32_t(K-1)-nb));
    }
    if(!live)comprimento=0;
    const int32_t pos=int32_t(uint32_t(comprimento)-1u);
    const bool valido=live && pos>=0;
    int64_t slot=-1;
    if(valido) {
        const uint64_t coluna=uint64_t(pos)/pagina;
        if(coluna>=cols)return false;
        const int32_t pg=u4b_i32(c,a[2],coluna);
        slot=int64_t(pg)*int64_t(pagina)+int64_t(pos%int32_t(pagina));
    }
    r.comprimento=comprimento;r.posicao=int64_t(pos);r.requisicao=live?int32_t(b):-1;r.slot=slot;
    r.comprimido=valido && comprimento%int32_t(ratio)==0 ? slot/int64_t(ratio) : -1;  // divsi truncado
    return true;
}
__device__ inline void executar_draft_metadados(const ConfigRuntime& c,const TarefaGPU& t) {
    if(threadIdx.x)return;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t K=p(c,t,Parametro::K),E=p(c,t,Parametro::PARTES),o=3+E+(K?1:0);
    DraftMetadadosU4b r;
    if(!calcular_draft_metadados(c,t,r))return;  // validar() ja recusou este caso
    auto i32=[&](uint64_t i){return reinterpret_cast<int32_t*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    auto i64=[&](uint64_t i){return reinterpret_cast<int64_t*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    *i32(o)=r.comprimento;*i64(o+1)=r.posicao;*i32(o+2)=r.requisicao;*i64(o+3)=r.slot;*i64(o+4)=r.comprimido;
    // positions: passada 1 index_select na ancora + 1; seguintes += 1 (int64, wrap).
    for(uint64_t e=0;e<E;++e)*i64(o+5+e)=int64_t(uint64_t(u4b_i64(c,a[3+e],r.ancora))+1u);
}
// R69b: atencao em tarefas split (CORPOS 32/33) com o reducer do CORPO 28.
#include "qsa_atencao_split.h"
// R69c: score do seletor em tarefas por faixa de grupos (CORPO 34).
#include "qsa_seletor_tarefas.h"
// R82 (opt-in --qsa-fusoes): fusoes de corpos QSA consecutivos de uma linha/cabeca numa tarefa,
// executando em sequencia os MESMOS corpos (texto numerico unico) com barreira de CTA e fences de
// agente entre eles; os intermediarios continuam publicados nos mesmos buffers (vistas de auditoria).
//  CORPO 35 (POOLING_PREPARADO): pooling (26) -> norma indexer K op7 (22) -> RoPE pooled (23) de uma linha.
//    Acessos: [0..7] os do pooling; [8] peso k_layernorm, [9] pooled_norm (linha), [10] status norma;
//    [11] cos, [12] sin, [13] pooled_rope (linha), [14] status RoPE. O pooled e as primeiras posicoes
//    (gravados em [5]/[6]) e o pooled_norm ([9]) sao relidos pela propria tarefa (nao declarados de novo:
//    writer unico, sem RAW externo). Parametros: os do pooling + EPS_BITS/GEMMA da norma + os do RoPE,
//    com o passo do eixo das posicoes do RoPE em K_QUANTIDADE (TAMANHO e o da tabela do pooling).
//  CORPO 36 (NORMA_ROPE): norma (op2/op7 em K) de uma cabeca -> RoPE dessa cabeca (qsa_rope_corpo com
//    bloco = cabeca). Acessos: [0] entrada da norma, [1] peso, [2] saida da norma, [3] status norma,
//    [4] cos, [5] sin, [6] posicoes, [7] saida RoPE da cabeca, [8] status RoPE da linha (so cabeca 0).
//    HEADS_Q/HEADS_KV/DIM = geometria do RoPE da linha; t.cabeca = cabeca no RoPE (K apos as Q).
enum CorpoU4Fusao : uint32_t { POOLING_PREPARADO=35,NORMA_ROPE=36 };
// Norma op7 do pooled (mesmos campos de montar_norma sobre a faixa da linha).
__device__ inline bool montar_norma_fusao(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& x,
        const AcessoGPU& w,const AcessoGPU& out,const AcessoGPU& st,uint32_t op,uint64_t d,atom::EntradaQSAOperacao& e) {
    const uint32_t wdt=dtype(c,w);
    if((d!=128 && d!=256) || (op!=2 && op!=7) || (op==7 && d!=128) || !span(c,x,x.modo,TipoDado::BF16,d) ||
       !inteiro(c,w,1,wdt==uint32_t(TipoDado::F32)?TipoDado::F32:TipoDado::BF16,d) || !ro(c,w) ||
       !span(c,out,2,TipoDado::BF16,d) || !span(c,st,2,TipoDado::I32,1))return false;
    e={};e.operacao=op;e.x=ender(c,x,2);e.w=base(c,w);e.out=ender(c,out,2);e.status=ender(c,st,4);
    e.rows=1;e.heads=1;e.dim=d;e.x_stride=d;e.x_head_stride=d;
    e.weight_dtype=wdt==uint32_t(TipoDado::F32);e.epsilon_bits=p(c,t,Parametro::EPS_BITS,0x358637bdu);
    e.gemma=p(c,t,Parametro::GEMMA);
    return atom::qsa_operacao_configuracao_valida(e);
}
// RoPE de uma cabeca h (0..hq+hk-1) com entrada/saida dadas pelas faixas da propria cabeca: as bases
// sao deslocadas de -h_lado*d para que qsa_rope_corpo(e,h) (token 0) leia/grave exatamente essas faixas.
__device__ inline bool montar_rope_fusao(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& x,
        const AcessoGPU& out,const AcessoGPU& cs,const AcessoGPU& sn,const AcessoGPU& pos,const AcessoGPU* st,
        uint64_t eixo,uint64_t pos_n,uint32_t h,atom::EntradaQSARoPE& e) {
    const uint64_t d=p(c,t,Parametro::DIM),hq=p(c,t,Parametro::HEADS_Q),hk=p(c,t,Parametro::HEADS_KV),
        cap=p(c,t,Parametro::CONTEXTO),sec=p(c,t,Parametro::GRUPOS),inter=p(c,t,Parametro::ENTRADA_ISOLADA);
    if(hk>dimensoes_modelo::ATENCAO_CABECAS_KV ||
       (d!=dimensoes_modelo::INDEXADOR_DIM_CABECA && d!=dimensoes_modelo::ATENCAO_DIM_CABECA) || !hq || hq>128 ||
       h>=hq+hk || p(c,t,Parametro::ROTARY)!=64 || !cap ||
       cap>1048576 || inter>1 || eixo>0xffffffffu || sec>>24 || (sec&255)+((sec>>8)&255)+((sec>>16)&255)!=32)return false;
    const TipoDado tab=dtype(c,cs)==uint32_t(TipoDado::F32)?TipoDado::F32:TipoDado::BF16;
    const uint64_t hl=h<hq ? h:h-hq;
    if(!span(c,x,x.modo,TipoDado::BF16,d) || !span(c,out,2,TipoDado::BF16,d) || inicio(x)<hl*d || inicio(out)<hl*d ||
       !inteiro(c,cs,1,tab,cap*32) || !ro(c,cs) || !inteiro(c,sn,1,tab,cap*32) || !ro(c,sn) ||
       !span(c,pos,pos.modo,TipoDado::I64,pos_n) || (eixo?2*eixo+1:1)>pos_n ||
       (h==0) != (st!=nullptr) || (st && !span(c,*st,2,TipoDado::I32,1)))return false;
    const uint64_t xb=ender(c,x,2)-2*hl*d,ob=ender(c,out,2)-2*hl*d;
    e={};e.q=xb;e.k=xb;e.out_q=ob;e.out_k=ob;
    e.cos=base(c,cs);e.sin=base(c,sn);e.pos=ender(c,pos,8);e.status=st ? ender(c,*st,4):ob;
    e.tokens=1;e.q_heads=hq;e.k_heads=hk;e.dim=d;e.rotary=64;e.posicoes_capacidade=cap;
    e.q_stride=hq*d;e.q_head_stride=d;e.k_stride=hk*d;e.k_head_stride=d;e.pos_axis_stride=eixo;e.pos_stride=1;
    e.section_t=sec&255;e.section_h=(sec>>8)&255;e.section_w=(sec>>16)&255;e.interleaved=inter;
    e.tabela_dtype=tab==TipoDado::F32?1:2;
    return atom::qsa_rope_configuracao_valida(e);
}
// Partes do CORPO 35 (cada uma monta so a propria Entrada: validar/execucao nao somam frames).
__device__ inline bool pooling_preparado_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    return t.opcode==uint32_t(Opcode::QSA_COMPRIMIR) && t.acessos_quantidade==15 &&
       p(c,t,Parametro::DIM)==128 && p(c,t,Parametro::HEADS_Q)==1 && !p(c,t,Parametro::HEADS_KV) &&
       p(c,t,Parametro::EPS_BITS,0x358637bdu)==0x358637bdu && p(c,t,Parametro::GEMMA)==1 &&
       a[9].buffer<c.nbuffers && a[13].buffer<c.nbuffers && a[10].buffer<c.nbuffers && a[14].buffer<c.nbuffers &&
       a[5].buffer<c.nbuffers && a[7].buffer<c.nbuffers &&
       inicio(a[9])==uint64_t(t.inicio)*128 && elems(c,a[9])==elems(c,a[5]) &&
       inicio(a[13])==uint64_t(t.inicio)*128 && elems(c,a[13])==elems(c,a[5]) &&
       inicio(a[10])==t.inicio && elems(c,a[10])==elems(c,a[7]) && inicio(a[14])==t.inicio &&
       elems(c,a[14])==elems(c,a[7]) && distintos(a,15);
}
__device__ __attribute__((noinline)) bool pooling_preparado_pooling(const ConfigRuntime& c,const TarefaGPU& t,
        atom::EntradaQSAOperacao& e) {
    TarefaGPU tp=t;tp.opcode=uint32_t(Opcode::QSA_COMPRIMIR);tp.acessos_quantidade=8;
    return montar_pooling(c,tp,e);
}
__device__ inline bool pooling_preparado_norma(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    return montar_norma_fusao(c,t,a[5],a[8],a[9],a[10],7,128,e);
}
__device__ inline bool pooling_preparado_rope(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSARoPE& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    return montar_rope_fusao(c,t,a[9],a[13],a[11],a[12],a[6],a+14,p(c,t,Parametro::K_QUANTIDADE),3,0,e);
}
__device__ __attribute__((noinline)) bool contrato_pooling_unico(const ConfigRuntime& c,const TarefaGPU& t);
__device__ __attribute__((noinline)) bool contrato_pooling_preparado(const ConfigRuntime& c,const TarefaGPU& t) {
    // ALARGA-POOL: o CORPO 35 com 19+M acessos (>= 20; o da linha tem 15) é a cadeia do índice da camada inteira.
    if(t.acessos_quantidade!=15)return contrato_pooling_unico(c,t);
    if(!pooling_preparado_forma(c,t))return false;
    {
        atom::EntradaQSAOperacao e;
        if(!pooling_preparado_pooling(c,t,e) || !pooling_preparado_norma(c,t,e))return false;
    }
    atom::EntradaQSARoPE er;return pooling_preparado_rope(c,t,er);
}
// Partes do CORPO 36.
__device__ inline bool norma_rope_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    return t.opcode==uint32_t(Opcode::NORMA) && t.cabeca>=0 && t.quantidade==p(c,t,Parametro::DIM) &&
       t.acessos_quantidade==(t.cabeca ? 8u:9u) && distintos(a,t.cabeca ? 8u:9u) && a[0].modo==1 &&
       a[6].modo==1 && a[6].buffer<c.nbuffers && ctl(c,a[6]);
}
__device__ inline bool norma_rope_norma(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    return montar_norma_fusao(c,t,a[0],a[1],a[2],a[3],uint32_t(p(c,t,Parametro::K)),p(c,t,Parametro::DIM),e);
}
__device__ inline bool norma_rope_rope(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSARoPE& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    return montar_rope_fusao(c,t,a[2],a[7],a[4],a[5],a[6],t.cabeca ? nullptr:a+8,p(c,t,Parametro::TAMANHO),
                             tamanho(a[6]),uint32_t(t.cabeca),e);
}
__device__ __attribute__((noinline)) bool contrato_norma_rope(const ConfigRuntime& c,const TarefaGPU& t) {
    if(!norma_rope_forma(c,t))return false;
    {
        atom::EntradaQSAOperacao e;
        if(!norma_rope_norma(c,t,e))return false;
    }
    atom::EntradaQSARoPE er;return norma_rope_rope(c,t,er);
}
// ALARGA-POOL (opt-in --qsa-pooling-unico): CORPO 35 com 19+M acessos = store.raw + pooling/norma/RoPE das M linhas +
// store.comprimido (sem caso novo em validar/executar: o despacho inlinado no laço persistente fica igual).
}  // namespace megakernel::qsa_composto
#include "qsa_pooling_unico.h"
namespace megakernel::qsa_composto {
}  // namespace megakernel::qsa_composto
#include "qsa_montar_direto_p2.h"
namespace megakernel::qsa_composto {
// P2-DRAFT: nos executores abaixo, Entrada sem refazer o contrato (já aceito na admissão).
// Validacao (thread 0 do scheduler): contrato de forma/bindings + validador ABI
// do caller r5/r7. Corpo pedido sem contrato e DESCRITOR_INVALIDO.
__device__ __attribute__((noinline)) bool validar(const ConfigRuntime& c,const TarefaGPU& t) {
    if(blockDim.x!=128)return false;  // CTA dos callers de producao (radix/split64 exigem 128)
    uint32_t bx=0,by=0;uint64_t bloco=0;
    switch(parametro(c,t,Parametro::CORPO)) {
    case PROJ: { atom::EntradaQSAProjecao e;return montar_proj(c,t,e,bx,by); }
    case NORMA_QSA: { atom::EntradaQSAOperacao e;return montar_norma(c,t,e,2); }
    case NORMA_INDEXER: { atom::EntradaQSAOperacao e;return montar_norma(c,t,e,7); }
    case ROPE: { atom::EntradaQSARoPE e;return montar_rope(c,t,e); }
    case KV: { atom::EntradaQSAOperacao e;return montar_kv(c,t,e); }
    case CACHE_INDICE: { atom::EntradaQSACache e;return montar_cache(c,t,e); }
    case POOLING: { atom::EntradaQSAOperacao e;return montar_pooling(c,t,e); }
    case SELETOR: { atom::EntradaQSA e;return montar_seletor(c,t,e); }
    case ATENCAO: { atom::EntradaQSAOperacao e;
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
        // R39: a atencao split grava as parciais no workspace global desta CTA.
        if(!operadores::qsa_parciais_cta_admitida())return false;
#endif
        return montar_atencao(c,t,e,bloco); }
    case GATE: { atom::EntradaQSAOperacao e;return montar_gate(c,t,e); }
    case ATENCAO_SPLIT: { uint32_t S=0;return contrato_split(c,t,S); }
    case ATENCAO_REDUZIR: { uint32_t S=0;return contrato_reduzir(c,t,S); }
    case SELETOR_SCORE: return contrato_score_tile(c,t);
    case POOLING_PREPARADO: return contrato_pooling_preparado(c,t);
    case NORMA_ROPE: return contrato_norma_rope(c,t);
    case DRAFT_POSICOES: return contrato_draft_posicoes(c,t);
    case DRAFT_METADADOS: { DraftMetadadosU4b r;return contrato_draft_metadados(c,t) && calcular_draft_metadados(c,t,r); }
    case operadores::QSAHC_CORPO_QSA: return operadores::qsahc_qsa_validar(c,t);  // PORTE-395 INTEG: cadeia W8A16 da F3
    default: return false;
    }
}
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
// Chamadas reais (noinline) a partir do scheduler persistente: o texto do corpo
// e o mesmo always_inline do __global__ de producao, inlinado dentro de cada
// wrapper; o scheduler nao herda a pressao de registradores dos corpos QSA.
// R39: cada wrapper recebe (c,t) e monta a Entrada ABI dentro de si (montar_*
// so le descritores; validar() ja a aceitou). Antes a Entrada (ate 288 B) era
// montada no frame de executar() e passada por referencia ao wrapper noinline,
// o que a prendia na pilha privada de cada lane. Os corpos 21/22/24/26/28/29
// (operacao) e 25 (cache) montam a Entrada na regiao LDS EXTERNA, depois do
// layout do proprio caller (thread 0 monta; a barreira publica): mesmos campos,
// lidos pelo corpo por referencia. Os lacos de linhas dos corpos 24/25 ficam
// dentro do wrapper, com as mesmas barreiras entre linhas.
#define MK_U4_ENTRADA(tipo,nome,desl) MK_LDS_EXTERNA_VAR(tipo,nome,desl)
// R39: com LDS em uniao a chamada a executar() sai do corpo (SO_PREPARAR) e
// fica num wrapper sem codigo de montagem: o corpo inlinado (montagem da
// Entrada/ConfigRuntime/TarefaGPU em LDS) vira uma funcao folha cujo frame nao
// se soma ao de executar(). Mesma sequencia: montagem, barreira, executar(),
// epilogo; a ConfigRuntime/TarefaGPU lidas por executar() sao as que o corpo
// publicou em LDS.
__device__ __attribute__((noinline)) bool projecao_tarefa_preparar(const ConfigRuntime& c,const TarefaGPU& t) {
    atom::EntradaQSAProjecao e;uint32_t bx=0,by=0;preencher_proj(c,t,e,bx,by);
    MK_DD_F_ESPERA(4,3);  // DESPACHO-DIRETO (só medição): entrada montada (cargas concluídas), antes do corpo
    return qsa_projecao_corpo<true>(e,bx,by);
}
__device__ __attribute__((noinline)) void projecao_tarefa_finalizar(const ConfigRuntime& c,const TarefaGPU& t) {
    atom::EntradaQSAProjecao e;uint32_t bx=0,by=0;preencher_proj(c,t,e,bx,by);
    MK_LDS_EXTERNA(float,tile,0,16*16);
    qsa_projecao_finalizar(e,tile,bx*16,by*16);  // col/start do corpo com bloco explicito
}
__device__ __attribute__((noinline)) void projecao_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    MK_MARCA_CORPO(0);  // PROF-GEMM (só perfil-salto 3): entrada do corpo
    if(projecao_tarefa_preparar(c,t)) {
        MK_LDS_FOLHA_VAR(ConfigRuntime,cfg,QSA_PROJECAO_LDS_CONFIG_FOLHA);
        MK_LDS_EXTERNA_VAR(TarefaGPU,tarefa,QSA_PROJECAO_LDS_TAREFA);
        operadores::executar(cfg,tarefa);  // R39: o despacho de operadores, nao o U4 deste namespace
        projecao_tarefa_finalizar(c,t);
    }
}
__device__ __attribute__((noinline)) bool operacao_tarefa_preparar(const atom::EntradaQSAOperacao& e,uint32_t bloco) {
    return qsa_operacao_corpo<true>(e,bloco);
}
// R82 (opt-in --qsa-corpos-vetorizados): stores KV (CORPO 24) e indexer (CORPO 25) e gate (CORPO 29)
// sem o laco serial por linha nem a montagem de ConfigRuntime por linha. Mesmo resultado observavel:
//  - status[linha] = slot valido ? 0:1 (mesmo predicado slot>=0 && slot<paginas*pagina);
//  - copia de bits (cargas/stores de 16 B; 2 B se algum endereco nao for alinhado) da linha para o slot;
//  - linha mascarada nao toca o pool;
//  - slots repetidos: o legado grava as linhas em ordem e a ultima prevalece; aqui so a ultima linha
//    valida de cada slot grava (estado final identico, sem corrida entre linhas).
// Gate: a mesma qsa_gate_bf16 por elemento com cargas de 16 B.
typedef uint32_t StoreU32x4 __attribute__((ext_vector_type(4)));
// nt tensores (1 ou 2) de largura elementos BF16 por linha: src[k]+row*src_passo[k] -> dst[k]+slot*largura.
// Linhas <= 32 (contrato dos corpos 24/25): a decisao "esta linha grava" (slot valido e nenhuma linha
// posterior valida com o mesmo slot) sai uma vez por linha para LDS FOLHA (morta nestes corpos).
__device__ inline void store_linhas_r82(uint64_t linhas,const int64_t* slots,int32_t* status,uint64_t limite,
        uint32_t nt,const uint16_t* const* src,const uint64_t* src_passo,uint16_t* const* dst,uint32_t largura) {
    MK_LDS_FOLHA(int64_t,slot_l,0,32);MK_LDS_FOLHA(uint32_t,grava,256,32);
    if(threadIdx.x<linhas) {
        const int64_t slot=slots[threadIdx.x];slot_l[threadIdx.x]=slot;
        status[threadIdx.x]=slot>=0 && uint64_t(slot)<limite ? 0:1;
    }
    __syncthreads();
    if(threadIdx.x<linhas) {
        const uint32_t r=threadIdx.x;const int64_t slot=slot_l[r];
        bool g=slot>=0 && uint64_t(slot)<limite;
        for(uint32_t q=r+1;q<linhas;++q)if(slot_l[q]==slot)g=false;
        grava[r]=g;
    }
    __syncthreads();
    bool alinhado=largura%8==0;
    for(uint32_t k=0;k<nt;++k)
        alinhado=alinhado && !((reinterpret_cast<uintptr_t>(src[k])|reinterpret_cast<uintptr_t>(dst[k])|(src_passo[k]*2))&15u);
    const uint32_t passo=alinhado ? 8:1,pedacos=largura/passo;
    const uint64_t total=linhas*nt*pedacos;
    for(uint64_t i=threadIdx.x;i<total;i+=blockDim.x) {
        const uint64_t row=i/(nt*pedacos);const uint32_t k=uint32_t(i/pedacos%nt),q=uint32_t(i%pedacos);
        if(!grava[row])continue;
        const uint16_t* o=src[k]+row*src_passo[k]+q*passo;uint16_t* d=dst[k]+uint64_t(slot_l[row])*largura+q*passo;
        if(alinhado)*reinterpret_cast<StoreU32x4*>(d)=*reinterpret_cast<const StoreU32x4*>(o);
        else __builtin_memcpy(d,o,sizeof(uint16_t));
    }
    MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): cópia das linhas emitida
}
__device__ inline void gate_linha_r82(const atom::EntradaQSAOperacao& e) {
    const auto* x=reinterpret_cast<const uint16_t*>(e.x);const auto* g=reinterpret_cast<const uint16_t*>(e.y);
    auto* out=reinterpret_cast<uint16_t*>(e.out);
    const bool alinhado=!((e.x|e.y|e.out)&15u) && e.dim%8==0 && e.gate_width!=1;
    if(alinhado) {
        for(uint32_t j=threadIdx.x*8;j<e.dim;j+=blockDim.x*8) {
            const StoreU32x4 vx=*reinterpret_cast<const StoreU32x4*>(x+j),vg=*reinterpret_cast<const StoreU32x4*>(g+j);
            StoreU32x4 r;
#pragma unroll
            for(uint32_t q=0;q<4;++q) {
                const float a0=__uint_as_float(vx[q]<<16),b0=__uint_as_float(vg[q]<<16);
                const float a1=__uint_as_float(vx[q]&0xffff0000u),b1=__uint_as_float(vg[q]&0xffff0000u);
                r[q]=(__float_as_uint(qsa_gate_bf16(a0,b0))>>16)|(__float_as_uint(qsa_gate_bf16(a1,b1))&0xffff0000u);
            }
            *reinterpret_cast<StoreU32x4*>(out+j)=r;
        }
    } else {
        for(uint32_t j=threadIdx.x;j<e.dim;j+=blockDim.x) {
            float a=__uint_as_float(uint32_t(x[j])<<16),b=__uint_as_float(uint32_t(g[e.gate_width==1 ? 0:j])<<16);
            out[j]=uint16_t(__float_as_uint(qsa_gate_bf16(a,b))>>16);
        }
    }
    if(!threadIdx.x)reinterpret_cast<int32_t*>(e.status)[0]=0;
}
__device__ __attribute__((noinline)) void operacao_tarefa(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    // Layout EXTERNA de qsa_operacao_corpo ocupa [0,QSA_OPERACAO_LDS_FIM).
    static_assert(QSA_OPERACAO_LDS_FIM<=832,"Entrada U4 sobreposta ao caller");
    MK_U4_ENTRADA(atom::EntradaQSAOperacao,e,832);
    MK_U4_ENTRADA(uint32_t,bloco,1120);
    if(!threadIdx.x) {
        uint64_t b=0;
        switch(corpo) {
        case NORMA_QSA: montar_norma(c,t,e,2);break;
        case NORMA_INDEXER: montar_norma(c,t,e,7);break;
        case KV: preencher_kv(c,t,e);break;
        case POOLING: preencher_pooling(c,t,e);b=t.inicio;break;
        case ATENCAO: montar_atencao(c,t,e,b);break;
        default: preencher_gate(c,t,e);break;  // GATE (unico corpo restante desta faixa)
        }
        bloco=uint32_t(b);
    }
    __syncthreads();
    if(corpo==KV) {
        const uint16_t* src[2]={reinterpret_cast<const uint16_t*>(e.x),reinterpret_cast<const uint16_t*>(e.y)};
        const uint64_t passo[2]={e.x_stride,e.y_stride};
        uint16_t* dst[2]={reinterpret_cast<uint16_t*>(e.out),reinterpret_cast<uint16_t*>(e.w)};
        store_linhas_r82(e.rows,reinterpret_cast<const int64_t*>(e.slots),reinterpret_cast<int32_t*>(e.status),
                         e.pages*e.page,2,src,passo,dst,uint32_t(e.heads*e.dim));
        return;
    }
    if(corpo==GATE) { gate_linha_r82(e);return; }
    // Corpo 24 (KV): as M linhas em sequencia, com barreira entre linhas.
    const uint64_t linhas=corpo==KV ? e.rows:1;
    for(uint64_t r=0;r<linhas;++r) {
        const uint32_t b=corpo==KV ? uint32_t(r):bloco;
        if(operacao_tarefa_preparar(e,b)) {
            MK_LDS_EXTERNA_VAR(ConfigRuntime,cfg,QSA_OPERACAO_LDS_CONFIG);
            MK_LDS_EXTERNA_VAR(TarefaGPU,tarefa,QSA_OPERACAO_LDS_TAREFA);
            operadores::executar(cfg,tarefa);  // R39: o despacho de operadores, nao o U4 deste namespace
        }
        if(corpo==KV)__syncthreads();
    }
}
// Publica as gravacoes globais de todas as lanes do corpo anterior para o corpo seguinte da mesma CTA.
__device__ __attribute__((always_inline)) inline void fusao_barreira() {
    // P3-QSA: o leitor é o corpo seguinte da MESMA CTA (mesmo CU): basta o escopo de workgroup do __syncthreads
    // (s_waitcnt + s_barrier). O escopo agent gerava buffer_wbl2 sc1 + buffer_inv sc1 (write-back e invalidação do
    // L2 do XCD) duas vezes por tarefa de pooling. A publicação para outras CTAs segue pela cerca do despacho.
    __syncthreads();
}
// Um bloco de qsa_operacao_corpo a partir da Entrada em LDS (o mesmo laco de operacao_tarefa, uma iteracao).
__device__ __attribute__((always_inline)) inline void fusao_operacao(const atom::EntradaQSAOperacao& e,uint32_t b) {
    if(operacao_tarefa_preparar(e,b)) {
        MK_LDS_EXTERNA_VAR(ConfigRuntime,cfg,QSA_OPERACAO_LDS_CONFIG);
        MK_LDS_EXTERNA_VAR(TarefaGPU,tarefa,QSA_OPERACAO_LDS_TAREFA);
        operadores::executar(cfg,tarefa);
    }
}
// P3-QSA: fusao_operacao(e,0) com e.operacao==7 (norma do indexer, dim 128, peso BF16, Gemma, eps 1e-6 -- contrato
// qsa_operacao_configuracao_valida) sem montar a ConfigRuntime nem passar pelo despacho genérico de executar():
// status da linha 0 (thread 0, como `if(head==0)status[row]=ativo?0:1` com ativo=1); lanes < 32 somam x[4l..4l+3] a
// partir de 0 (`soma+=x*x`), borboleta xor 1..16 em 32 lanes; variância ((s+0)+(0+0))/128+eps e rsqrtf na thread 0;
// valor=(x*r)*(1+w), publicado truncado no gfx942 e por RNE no gfx950. O gfx950 também usa FTZ F32
// no MODE de cada wave, como o descriptor do AITER; restaura antes de voltar ao corpo composto.
__device__ __attribute__((noinline)) void norma_op7_p3(const atom::EntradaQSAOperacao& e) {
    MK_LDS_FOLHA(float,reducoes,0,4);
    const auto* x=reinterpret_cast<const uint16_t*>(e.x);const auto* w=reinterpret_cast<const uint16_t*>(e.w);
    auto* out=reinterpret_cast<uint16_t*>(e.out);
    const uint32_t quantidade=uint32_t(e.dim);
    if(!threadIdx.x)reinterpret_cast<int32_t*>(e.status)[0]=0;
    float soma=0;
    if (threadIdx.x<32)
        for (uint32_t k=0;k<4;++k) {
            const float v=__uint_as_float(uint32_t(x[4*threadIdx.x+k])<<16);
            soma+=v*v;
        }
    for (uint32_t d=1;d<=16;d*=2) soma+=__shfl_xor(soma,d,32);
    if (!threadIdx.x) {reducoes[0]=soma; reducoes[1]=0.0f; reducoes[2]=0.0f; reducoes[3]=0.0f;}
    __syncthreads();
    if (!threadIdx.x) {
        const float eps=__uint_as_float(uint32_t(e.epsilon_bits));
        reducoes[0]=rsqrtf(((reducoes[0]+reducoes[1])+(reducoes[2]+reducoes[3]))/quantidade+eps);
    }
    __syncthreads();
    for (uint32_t i=threadIdx.x;i<quantidade;i+=blockDim.x) {
        const float wv=__uint_as_float(uint32_t(w[i])<<16);
        const float valor=(__uint_as_float(uint32_t(x[i])<<16)*reducoes[0])*(1.0f+wv);
        out[i]=uint16_t(__float_as_uint(valor)>>16);
    }
}
// Uniforme: a forma do contrato op7 (o chamador segue fusao_operacao fora dela).
__device__ inline bool norma_op7_p3_forma(const atom::EntradaQSAOperacao& e) {
    return e.operacao==7 && e.heads==1 && e.dim==128 && e.weight_dtype==0 && e.gemma==1 && e.rows>=1 &&
        blockDim.x==128;
}
}  // namespace megakernel::qsa_composto
#include "qsa_pooling_direto_p5.h"
namespace megakernel::qsa_composto {
__device__ __attribute__((noinline)) void pooling_preparado_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    if(t.acessos_quantidade!=15) { pooling_unico_tarefa(c,t);return; }  // ALARGA-POOL (forma aceita por validar)
    MK_U4_ENTRADA(atom::EntradaQSAOperacao,e,832);
    if(!threadIdx.x)preencher_pooling(c,t,e);
    __syncthreads();
    MK_MARCA_CORPO(0);
    pooling_direto_p5(e,t.inicio);  // TAREFAS-LARGAS: mesmo CORPO 26 sem ConfigRuntime/executar (qsa_pooling_direto_p5.h)
    fusao_barreira();
    MK_MARCA_CORPO(1);
    if(!threadIdx.x)preencher_pp_norma(c,t,e);
    __syncthreads();
    if(norma_op7_p3_forma(e))norma_op7_p3(e);
    else fusao_operacao(e,0);
    fusao_barreira();
    MK_MARCA_CORPO(2);
    atom::EntradaQSARoPE er;preencher_pp_rope(c,t,er);
    MK_MARCA_CORPO(3);
    qsa_rope_corpo(er,0);  // CORPO 23 (uma cabeca)
}
// ESP-QSA (opt-in --qsa-nr-direto, gfx950 e gfx942): CORPO 36 com a norma op2 (DualRMSNorm Q/K, D256, peso BF16,
// Gemma, eps 0x358637bd) sem montar a ConfigRuntime nem passar pelo despacho genérico de operadores::executar (o atalho
// que norma_op7_p3 já faz para a op7), e o RoPE da cabeça lendo a saída da norma da LDS em vez de relê-la do L2.
// Mesmas expressões por elemento, na mesma ordem, da norma op2 de operacoes.h (soma serial, __shfl_up/__shfl,
// __fadd_rn/__fmul_rn e arredondar_bf16) e de qsa_rope_corpo(er,cabeça); os mesmos buffers e status são gravados (saída da norma, status da norma = 0 como o
// qsa_operacao_corpo com ativo=1, saída do RoPE, status RoPE da linha só na cabeça 0). Só muda a ordem de emissão:
// as duas Entradas saem juntas (thread 0 e thread 64), x/w/posições carregados antes da redução e cos/sin logo
// depois das posições (só com posição válida, como antes). Forma fora deste contrato (op7 do indexer etc.): o
// caminho de antes, com a mesma Entrada.
__device__ inline bool norma_rope_direto_forma(const atom::EntradaQSAOperacao& e) {
    return e.operacao==2 && e.rows==1 && e.heads==1 && e.dim==256 && e.weight_dtype==0 && e.gemma==1 &&
        e.epsilon_bits==0x358637bdu && blockDim.x==128;
}
__device__ __attribute__((noinline)) void norma_rope_direto(const ConfigRuntime& c,const TarefaGPU& t,
        const atom::EntradaQSAOperacao& e,const atom::EntradaQSARoPE& er) {
    MK_LDS_FOLHA(uint16_t,nrm,0,256);MK_LDS_FOLHA(float,inversa,512,1);
    const uint32_t tid=threadIdx.x;
    const auto* x=reinterpret_cast<const uint16_t*>(e.x);const auto* w=reinterpret_cast<const uint16_t*>(e.w);
    auto* out=reinterpret_cast<uint16_t*>(e.out);
    // Cargas em voo antes da redução: x da redução (lanes < 64: 4 contíguos) e x/w dos dois elementos da lane.
    uint16_t xq[4]={0,0,0,0};
    if(tid<64)
#pragma unroll
        for(uint32_t j=0;j<4;++j)xq[j]=x[4*tid+j];
    const uint16_t xa=x[tid],xb=x[tid+128],wa=w[tid],wb=w[tid+128];
    // RoPE (token 0): posições e cos/sin do canal tid (< rotary) já aqui.
    const uint32_t cabeca=uint32_t(t.cabeca);
    const auto* positions=reinterpret_cast<const int64_t*>(er.pos);
    int64_t pos[3];bool valido=true;
    for(uint32_t axis=0;axis<3;++axis) {
        pos[axis]=positions[axis*er.pos_axis_stride];
        if(pos[axis]<0 || uint64_t(pos[axis])>=er.posicoes_capacidade)valido=false;
    }
    const uint32_t freq=tid%32;
    float co=0.0f,si=0.0f;
    if(valido && tid<er.rotary) {
        uint32_t axis=0;
        if(er.interleaved) {
            if(freq%3==1 && freq<3*er.section_h)axis=1;
            if(freq%3==2 && freq<3*er.section_w)axis=2;
        } else axis=freq<er.section_t ? 0:freq<er.section_t+er.section_h ? 1:2;
        const uint64_t index=uint64_t(pos[axis])*32+freq;
        const VinculoGPU vc{er.cos,er.posicoes_capacidade*32,uint32_t(er.tabela_dtype),1};
        const VinculoGPU vs{er.sin,er.posicoes_capacidade*32,uint32_t(er.tabela_dtype),1};
        co=operadores::carregar(vc,index);si=operadores::carregar(vs,index);
    }
    if(!tid)reinterpret_cast<int32_t*>(e.status)[0]=0;
    // ---- norma op2 ----
    float parcial=0.0f;
    // L8: a norma op2 de operacoes.h, sobre o x já carregado em xq: x+0,
    // quadrado, soma serial dos 4 da lane; varredura __shfl_up 8/4/2/1 na linha de 16, linha anterior (lane 15 do
    // grupo de 32) e metade anterior (lane 31), estas fora do if por lane, como lá (todas as lanes da CTA executam).
    if(tid<64) {
#pragma unroll
        for(uint32_t j=0;j<4;++j) {
            const float v=__fadd_rn(__uint_as_float(uint32_t(xq[j])<<16),0.0f);
            const float quadrado=__fmul_rn(v,v);
            parcial=j==0 ? quadrado : __fadd_rn(parcial,quadrado);
        }
    }
    for(uint32_t d=8;d;d/=2) {
        const float anterior=__shfl_up(parcial,d,16);
        if((tid%16)>=d)parcial=__fadd_rn(anterior,parcial);
    }
    const float linha_anterior=__shfl(parcial,15,32);
    if((tid%32)>=16)parcial=__fadd_rn(linha_anterior,parcial);
    const float metade_anterior=__shfl(parcial,31,64);
    if(tid==63) {
        const float soma=__fadd_rn(metade_anterior,parcial);
        const float media=__fdiv_rn(soma,256.0f);
        inversa[0]=__builtin_amdgcn_rsqf(__fadd_rn(__uint_as_float(0x358637bdu),media));
    }
    __syncthreads();
    {
        const float inv=inversa[0];
#pragma unroll
        for(uint32_t k=0;k<2;++k) {
            const uint32_t i=tid+128*k;
            const float affine=__fadd_rn(__uint_as_float(uint32_t(k ? wb:wa)<<16),1.0f);
            const float normalizado=__fmul_rn(__fadd_rn(__uint_as_float(uint32_t(k ? xb:xa)<<16),0.0f),inv);
            const float valor=__fmul_rn(affine,normalizado);
            const uint16_t b=uint16_t(__float_as_uint(operadores::arredondar_bf16(valor))>>16);
            out[i]=b;nrm[i]=b;
        }
    }
    __syncthreads();
    MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): norma
    // ---- RoPE da cabeça (qsa_rope_corpo(er,cabeça), src = saída da norma, aqui da LDS) ----
    if(!tid && !cabeca)reinterpret_cast<int32_t*>(er.status)[0]=valido ? 0:1;
    const uint64_t hl=cabeca<er.q_heads ? cabeca:cabeca-er.q_heads;
    auto* ro=reinterpret_cast<uint16_t*>(cabeca<er.q_heads ? er.out_q:er.out_k)+hl*er.dim;
#pragma unroll
    for(uint32_t k=0;k<2;++k) {
        const uint32_t j=tid+128*k;
        if(!valido || j>=er.rotary) { ro[j]=nrm[j];continue; }  // pass-through: cópia de bits
        const float valor=operadores::qsa_rotacionar(__uint_as_float(uint32_t(nrm[freq])<<16),
            __uint_as_float(uint32_t(nrm[freq+32])<<16),j,uint32_t(er.rotary),co,si,true
            );
        ro[j]=uint16_t(__float_as_uint(valor)>>16);
    }
    MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): rope emitido
}
__device__ __attribute__((noinline)) void norma_rope_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    MK_U4_ENTRADA(atom::EntradaQSAOperacao,e,832);
    {
        MK_U4_ENTRADA(atom::EntradaQSARoPE,erl,1128);
        if(!threadIdx.x)preencher_nr_norma(c,t,e);
        if(threadIdx.x==64)preencher_nr_rope(c,t,erl);
        __syncthreads();
        MK_MARCA_CORPO(0);  // CONTA-PASSO (só perfil-salto 3): montagem das entradas
        if(norma_rope_direto_forma(e)) { norma_rope_direto(c,t,e,erl);return; }  // uniforme
        if(norma_op7_p3_forma(e))norma_op7_p3(e);  // o caminho de antes (P3-QSA), com as mesmas Entradas
        else fusao_operacao(e,0);
        fusao_barreira();
        MK_MARCA_CORPO(1);
        qsa_rope_corpo(erl,uint32_t(t.cabeca));
        MK_MARCA_CORPO(2);
        return;
    }
    if(!threadIdx.x)preencher_nr_norma(c,t,e);
    __syncthreads();
    MK_MARCA_CORPO(0);  // CONTA-PASSO (só perfil-salto 3): montagem da entrada (thread 0)
    if(norma_op7_p3_forma(e))norma_op7_p3(e);  // query do indexer (op7); Q/K op2 seguem o despacho
    else fusao_operacao(e,0);
    fusao_barreira();
    MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): norma
    atom::EntradaQSARoPE er;preencher_nr_rope(c,t,er);
    qsa_rope_corpo(er,uint32_t(t.cabeca));  // CORPO 23 da cabeca
    MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): rope emitido
}
__device__ __attribute__((noinline)) void cache_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    // Layout EXTERNA de qsa_cache_bf16_corpo ocupa [0,528).
    MK_U4_ENTRADA(atom::EntradaQSACache,e,528);
    if(!threadIdx.x)preencher_cache(c,t,e);
    __syncthreads();
    MK_MARCA_CORPO(0);  // CONTA-PASSO (só perfil-salto 3): montagem da entrada (thread 0)
    {
        const uint16_t* src[1]={reinterpret_cast<const uint16_t*>(e.values)};const uint64_t passo[1]={e.stride_row};
        uint16_t* dst[1]={reinterpret_cast<uint16_t*>(e.cache)};
        store_linhas_r82(e.linhas,reinterpret_cast<const int64_t*>(e.slots),reinterpret_cast<int32_t*>(e.status),
                         e.paginas*e.pagina,1,src,passo,dst,dimensoes_modelo::INDEXADOR_DIM_CABECA);
        return;
    }
    for(uint64_t r=0;r<e.linhas;++r) { qsa_cache_bf16_corpo(e,uint32_t(r));__syncthreads(); }
}
__device__ __attribute__((noinline)) void rope_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    atom::EntradaQSARoPE e;montar_rope(c,t,e);
    for(uint64_t h=0;h<e.q_heads+e.k_heads;++h)qsa_rope_corpo(e,uint32_t(h));
}
// ALARGA-SEL: parte da linha (K_QUANTIDADE != 0), faixa [K_INICIO, K_INICIO+K_QUANTIDADE) aceita no contrato. Corpo
// próprio fora de linha: o seletor_tarefa da linha inteira fica com o texto (e os registradores) de antes.
__device__ __attribute__((noinline)) void seletor_tarefa_fatia(const ConfigRuntime& c,const TarefaGPU& t) {
    atom::EntradaQSA e;preencher_seletor(c,t,e);MK_MARCA_SELETOR(0);
    const uint32_t f0=uint32_t(p(c,t,Parametro::K_INICIO)),fq=uint32_t(p(c,t,Parametro::K_QUANTIDADE));
    qsa_score_select_corpo(e,t.inicio,seletor_score_pronto(c,t),f0,f0+fq);
}
__device__ __attribute__((noinline)) void seletor_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    if(p(c,t,Parametro::K_QUANTIDADE)) { seletor_tarefa_fatia(c,t);return; }
    atom::EntradaQSA e;preencher_seletor(c,t,e);MK_MARCA_SELETOR(0);
    qsa_score_select_corpo(e,t.inicio,seletor_score_pronto(c,t));
}
// R90: R73 e R82 (--qsa-corpos-vetorizados) paralelizam os mesmos stores KV/indexer (corpos 24/25), com a
// mesma cópia de bits. No core com os dois, vale o R82 (linhas em paralelo também com slot repetido: só a
// última linha válida de cada slot grava); o R73 dos stores QSA só entra sem --qsa-corpos-vetorizados.
// Execucao (todas as lanes do CTA). O contrato ja foi aceito por validar().
// Corpos de varias linhas (24/25) repetem o bloco do caller em sequencia com
// barreira entre blocos: o shared do caller e reutilizado.
__device__ __attribute__((noinline)) void executar(const ConfigRuntime& c,const TarefaGPU& t) {
    switch(const uint64_t corpo=parametro(c,t,Parametro::CORPO)) {
    case PROJ: projecao_tarefa(c,t);return;
    case NORMA_QSA: case NORMA_INDEXER: case KV: case POOLING: case ATENCAO: case GATE:
        operacao_tarefa(c,t,corpo);return;
    case ROPE: rope_tarefa(c,t);return;
    case CACHE_INDICE: cache_tarefa(c,t);return;
    case SELETOR: seletor_tarefa(c,t);return;
    case ATENCAO_SPLIT: executar_atencao_split_rapida(c,t);return;
    case ATENCAO_REDUZIR: executar_atencao_reduzir_rapido(c,t);return;
    case SELETOR_SCORE: executar_score_tile(c,t);return;
    case POOLING_PREPARADO: pooling_preparado_tarefa(c,t);return;
    case NORMA_ROPE: norma_rope_tarefa(c,t);return;
    case DRAFT_POSICOES: executar_draft_posicoes(c,t);return;
    case DRAFT_METADADOS: executar_draft_metadados(c,t);return;
    // PORTE-395: a cadeia W8A16 da F3 (CORPO 37) não entra aqui; os dois chamadores a despacham antes deste switch
    // (operadores::qsahc_qsa_executar), que é posto em linha no laço do despacho_r57.h.
    default: return;
    }
}
#endif
}  // namespace megakernel::qsa_composto
