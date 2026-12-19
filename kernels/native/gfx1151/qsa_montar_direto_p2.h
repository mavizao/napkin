// P2-DRAFT: montagem da Entrada ABI nos EXECUTORES QSA sem refazer o contrato.
//
// Medição (perfil-salto 3, marcas no corpo; frames R35, d1f e t1): no QSA_POOLING_PREPARADO a thread 0 gasta ~25 µs
// em pooling_preparado_pooling (montar_pooling) e ~15 µs em montar_norma_fusao, de ~58 µs do corpo; no QSA_SELETOR,
// ~10 µs em montar_seletor. Os montar_* são contrato (cadeia de checagens com retorno antecipado, cada uma com cargas
// dependentes acesso -> vínculo) + preenchimento; no executor o contrato já foi aceito na admissão (validar() na
// prevalidação/validação antes do corpo, mesma tarefa, descritores imutáveis no child) e só o preenchimento importa.
// preencher_X(c,t,...) grava EXATAMENTE os campos que montar_X grava quando montar_X devolve true (mesmas expressões,
// mesma ordem; os auxiliares que montar calcula por efeito colateral, passo de linhas() e rr/cols de controles(),
// têm aqui a forma fechada: passo = m>1 ? inicio(a[1])-inicio(a[0]) : mínimo; rr/cols = PARTES/TAMANHO). Sem
// checagens: só cargas independentes. Os contratos (validar) continuam usando montar_X. Igualdade byte a byte das
// Entradas nas listas reais: tests/test_p2_draft.py.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "dimensoes_modelo.h"
namespace megakernel::qsa_composto {
__device__ inline void preencher_proj(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAProjecao& e,
        uint32_t& bx,uint32_t& by) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=p(c,t,Parametro::M),n=p(c,t,Parametro::N),k=p(c,t,Parametro::K);
    e={};e.x=base(c,a[0]);e.w=base(c,a[1]);e.out=base(c,a[2]);e.status=e.out;
    e.rows=m;e.n=n;e.k=k;e.x_stride=k;e.shuffled=0;e.policy=0;
    bx=t.inicio/16;by=uint32_t(t.cabeca);
}
__device__ inline void preencher_kv(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),pagina=p(c,t,Parametro::PAGINA);
    const uint64_t linha=pagina*dimensoes_modelo::ATENCAO_DIM_KV;
    const uint64_t passo=m>1 ? inicio(a[6])-inicio(a[5]) : dimensoes_modelo::ATENCAO_DIM_KV;
    e={};e.operacao=5;e.x=base(c,a[0]);e.y=ender(c,a[5],2);e.out=base(c,a[1]);e.w=base(c,a[2]);
    e.slots=base(c,a[3]);e.status=base(c,a[4]);e.rows=m;e.pages=elems(c,a[1])/linha;e.page=pagina;
    e.heads=dimensoes_modelo::ATENCAO_CABECAS_KV;e.dim=dimensoes_modelo::ATENCAO_DIM_CABECA;
    e.x_stride=dimensoes_modelo::ATENCAO_DIM_KV;e.x_head_stride=dimensoes_modelo::ATENCAO_DIM_CABECA;e.y_stride=passo;
    e.y_head_stride=dimensoes_modelo::ATENCAO_DIM_CABECA;
}
__device__ inline void preencher_cache(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSACache& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),pagina=p(c,t,Parametro::PAGINA);
    const uint64_t passo=m>1 ? inicio(a[4])-inicio(a[3]) : dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e={};e.values=ender(c,a[3],2);e.cache=base(c,a[0]);e.slots=base(c,a[1]);e.status=base(c,a[2]);
    e.linhas=m;e.paginas=elems(c,a[0])/(pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.pagina=pagina;e.heads=1;
    e.dim=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e.stride_row=passo;e.stride_head=dimensoes_modelo::INDEXADOR_DIM_CABECA;e.stride_dim=1;
}
__device__ inline void preencher_pooling(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M);
    const uint64_t rr=p(c,t,Parametro::PARTES),cols=p(c,t,Parametro::TAMANHO);
    e={};e.operacao=1;e.x=base(c,a[0]);e.table=base(c,a[1]);e.requests=base(c,a[2]);e.positions=base(c,a[3]);
    e.slots=base(c,a[4]);e.out=base(c,a[5]);e.aux=base(c,a[6]);e.status=base(c,a[7]);
    e.rows=m;e.pages=elems(c,a[0])/(16*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.page=16;e.heads=1;
    e.dim=dimensoes_modelo::INDEXADOR_DIM_CABECA;e.x_stride=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e.x_head_stride=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    e.table_rows=rr;e.table_cols=cols;e.table_stride=cols;e.request_dtype=0;
    e.pos_offset=p(c,t,Parametro::ROPE_DESLOCAMENTO);
}
__device__ inline void preencher_seletor(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSA& e) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M),
        pagina=p(c,t,Parametro::PAGINA),largura=p(c,t,Parametro::SELECIONADOS),gcap=p(c,t,Parametro::GRUPOS);
    const uint64_t rr=p(c,t,Parametro::PARTES),cols=p(c,t,Parametro::TAMANHO);
    e={};e.query=base(c,a[0]);e.cache=base(c,a[1]);e.tabela=base(c,a[2]);e.requests=base(c,a[3]);
    e.posicoes=base(c,a[4]);e.comprimentos=base(c,a[5]);e.scores=base(c,a[6]);e.ids=base(c,a[7]);
    // ALARGA-SEL: parte sem o acesso de erros (9 acessos): como em montar_seletor (o corpo não grava erros).
    e.saida=base(c,a[8]);e.erros=t.acessos_quantidade==10 ? base(c,a[9]):e.saida;
    e.linhas=m;e.paginas=elems(c,a[1])/(pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.pagina=pagina;
    e.heads=dimensoes_modelo::INDEXADOR_CABECAS;e.dim=dimensoes_modelo::INDEXADOR_DIM_CABECA;e.requisicoes=rr;
    e.colunas=cols;e.largura=largura;e.grupos_capacidade=gcap;
    e.query_stride=(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA);e.tabela_stride=cols;
    e.saida_stride=largura;
    e.budget=p(c,t,Parametro::BUDGET);e.ratio=p(c,t,Parametro::COMPRESSAO);
}
__device__ inline void preencher_gate(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    e={};e.operacao=4;e.x=ender(c,a[0],2);e.y=ender(c,a[1],2);e.out=ender(c,a[2],2);e.status=ender(c,a[3],4);
    e.rows=1;e.heads=1;e.dim=dimensoes_modelo::ATENCAO_DIM;e.x_stride=dimensoes_modelo::ATENCAO_DIM;
    e.x_head_stride=dimensoes_modelo::ATENCAO_DIM;e.gate_width=dimensoes_modelo::ATENCAO_DIM;
    e.y_stride=dimensoes_modelo::ATENCAO_DIM;
}
__device__ inline void preencher_norma_fusao(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& x,
        const AcessoGPU& w,const AcessoGPU& out,const AcessoGPU& st,uint32_t op,uint64_t d,atom::EntradaQSAOperacao& e) {
    const uint32_t wdt=dtype(c,w);
    e={};e.operacao=op;e.x=ender(c,x,2);e.w=base(c,w);e.out=ender(c,out,2);e.status=ender(c,st,4);
    e.rows=1;e.heads=1;e.dim=d;e.x_stride=d;e.x_head_stride=d;
    e.weight_dtype=wdt==uint32_t(TipoDado::F32);e.epsilon_bits=p(c,t,Parametro::EPS_BITS,0x358637bdu);
    e.gemma=p(c,t,Parametro::GEMMA);
}
__device__ inline void preencher_rope_fusao(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& x,
        const AcessoGPU& out,const AcessoGPU& cs,const AcessoGPU& sn,const AcessoGPU& pos,const AcessoGPU* st,
        uint64_t eixo,uint32_t h,atom::EntradaQSARoPE& e) {
    const uint64_t d=p(c,t,Parametro::DIM),hq=p(c,t,Parametro::HEADS_Q),hk=p(c,t,Parametro::HEADS_KV),
        cap=p(c,t,Parametro::CONTEXTO),sec=p(c,t,Parametro::GRUPOS),inter=p(c,t,Parametro::ENTRADA_ISOLADA);
    const TipoDado tab=dtype(c,cs)==uint32_t(TipoDado::F32)?TipoDado::F32:TipoDado::BF16;
    const uint64_t hl=h<hq ? h:h-hq;
    const uint64_t xb=ender(c,x,2)-2*hl*d,ob=ender(c,out,2)-2*hl*d;
    e={};e.q=xb;e.k=xb;e.out_q=ob;e.out_k=ob;
    e.cos=base(c,cs);e.sin=base(c,sn);e.pos=ender(c,pos,8);e.status=st ? ender(c,*st,4):ob;
    e.tokens=1;e.q_heads=hq;e.k_heads=hk;e.dim=d;e.rotary=64;e.posicoes_capacidade=cap;
    e.q_stride=hq*d;e.q_head_stride=d;e.k_stride=hk*d;e.k_head_stride=d;e.pos_axis_stride=eixo;e.pos_stride=1;
    e.section_t=sec&255;e.section_h=(sec>>8)&255;e.section_w=(sec>>16)&255;e.interleaved=inter;
    e.tabela_dtype=tab==TipoDado::F32?1:2;
}
// Mesmos argumentos de pooling_preparado_{pooling,norma,rope} e norma_rope_{norma,rope}.
__device__ inline void preencher_pp_norma(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    preencher_norma_fusao(c,t,a[5],a[8],a[9],a[10],7,128,e);
}
__device__ inline void preencher_pp_rope(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSARoPE& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    preencher_rope_fusao(c,t,a[9],a[13],a[11],a[12],a[6],a+14,p(c,t,Parametro::K_QUANTIDADE),0,e);
}
__device__ inline void preencher_nr_norma(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSAOperacao& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    preencher_norma_fusao(c,t,a[0],a[1],a[2],a[3],uint32_t(p(c,t,Parametro::K)),p(c,t,Parametro::DIM),e);
}
__device__ inline void preencher_nr_rope(const ConfigRuntime& c,const TarefaGPU& t,atom::EntradaQSARoPE& e) {
    const auto* a=c.acessos+t.acessos_inicio;
    preencher_rope_fusao(c,t,a[2],a[7],a[4],a[5],a[6],t.cabeca ? nullptr:a+8,p(c,t,Parametro::TAMANHO),
                         uint32_t(t.cabeca),e);
}
}  // namespace megakernel::qsa_composto
