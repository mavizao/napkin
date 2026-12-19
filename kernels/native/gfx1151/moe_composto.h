// U5-MoE: admissão HOST da camada MoE FP8 na lista composta (CORPO 40..59).
// Incluído por norma_hc_atom.h (R33, antes de admissao_composta.h) dentro do
// namespace anônimo, depois de gdn_composto.h (reutiliza exigir, parametro_host,
// hc_composto::*, gdn_composto::* e os spans HC); o bloco do fim de
// sessao_runtime.cpp só expõe o catálogo (#pragma once).
//
// admitir_u5_composto = superconjunto de admitir_u3_composto: mesmos contratos
// por tarefa HC/GDN, mais um contrato explícito por CORPO MoE (espelho dos
// predicados device FP8 de native/gfx942/moe_composto_device.h; no gfx1151 o
// device só aceita as formas W8A16 e W4A16, que o host confere antes, em
// contratos_w8a16_host.h) e as mesmas regras de dependência:
// ativações com writer único por faixa e RAW por dependência direta; estados
// (só GDN; o MoE não tem estado entre passos) com versões ordenadas.
// Pesos readonly; bancos de experts são lidos inteiros (o expert é dinâmico) e
// resolvidos pelo catálogo global ConfigRuntime.enderecos_experts.
// PONTO DE MERGE (U3b/U4/U6): quando gdn_composto.h trocar `CORPO>=3` por
// faixas, a classificação em sessao_runtime.cpp (u5 antes de u3) e esta cópia
// do laço de admissão devem virar um único despacho por faixa de CORPO.
//
// Responsabilidades:
//   - contrato HOST por CORPO 40..59 (spans, parâmetros e acessos), espelho de native/gfx942/moe_composto_device.h;
//   - strides por expert dos bancos lidos pelo catálogo e conferência do catálogo de experts;
//   - geometria (H, I, E, TOPK, NPROJ, escalas por expert) derivada de dimensoes_modelo.h.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído dentro de namespace anônimo (norma_hc_atom.h e sessao_runtime.cpp); as constantes do namespace
//   moe_composto saem de dimensoes_modelo.h com o tipo uint64_t de antes.
#pragma once
#include "dimensoes_modelo.h"
namespace moe_composto {
constexpr uint64_t H=dimensoes_modelo::OCULTO,I=dimensoes_modelo::MOE_INTERMEDIARIO,E=dimensoes_modelo::EXPERTS,
    TOPK=dimensoes_modelo::TOPK,NPROJ=dimensoes_modelo::MOE_LINHAS_ROTEADOR,
    SW13=2*dimensoes_modelo::MOE_INTERMEDIARIO/128*(dimensoes_modelo::OCULTO/128),
    SW2=dimensoes_modelo::OCULTO/128*(dimensoes_modelo::MOE_INTERMEDIARIO/128),
    NG_H=dimensoes_modelo::OCULTO/128,NG_I=dimensoes_modelo::MOE_INTERMEDIARIO/128;
inline uint64_t ini(const AcessoGPU& a) { return inicio_acesso_hc(a); }
inline uint64_t qtd(const AcessoGPU& a) { return quantidade_acesso_hc(a); }
// Espelho HOST de u5_span: dtype/modo/início/quantidade/elementos exatos.
inline void span(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,
    uint64_t inicio,uint64_t n,uint64_t elementos,bool peso,const char* erro) {
    exigir(a.buffer<v.size(),erro);
    const auto b=v[a.buffer];
    exigir(a.modo==modo && b.dtype==dtype && b.endereco && ini(a)==inicio && qtd(a)==n && n &&
        inicio<=b.elementos && n<=b.elementos-inicio && b.imutavel<=1 &&
        (!elementos || b.elementos==elementos) && (!peso || b.imutavel==1) && (!(modo&2) || !b.imutavel),erro);
}
inline uint64_t m_tarefa(const GrafoHost& g,const TarefaGPU& t) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(m>=1 && m<=32,"MoE U5 exige M1-32");
    return m;
}
inline uint64_t linha(const TarefaGPU& t,uint64_t m) {
    exigir(t.requisicao>=0 && uint64_t(t.requisicao)<m,"Linha MoE U5 fora de M");
    return uint64_t(t.requisicao);
}
inline bool grupo_valido(uint64_t g) { return g==2 || g==4 || g==8 || g==10 || g==20 || g==40; }
inline void projecoes(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t);
    exigir(parametro_host(g,t,Parametro::N)==NPROJ && parametro_host(g,t,Parametro::K)==H &&
        !parametro_host(g,t,Parametro::FP8) && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX &&
        t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio%32==0 && t.inicio<NPROJ &&
        t.quantidade==std::min<uint64_t>(32,NPROJ-t.inicio),"Projecoes MoE U5 forma/tile divergente");
    const uint64_t r0=uint64_t(t.cabeca)*16,rows=std::min<uint64_t>(16,m-r0);
    exigir(t.acessos_quantidade==2+rows,"Projecoes MoE U5 acessos divergentes");
    span(v,a[0],1,2,r0*H,rows*H,m*H,false,"Entrada projecoes MoE U5 divergente");
    span(v,a[1],1,2,0,NPROJ*H,NPROJ*H,true,"Peso merged router+shared MoE U5 deve ser readonly 513x2560");
    for(uint64_t r=0;r<rows;++r) {
        exigir(a[2+r].buffer==a[2].buffer,"Scratch projecoes MoE U5 em buffers distintos");
        span(v,a[2+r],2,1,(r0+r)*NPROJ+t.inicio,t.quantidade,m*NPROJ,false,"Scratch projecoes MoE U5 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
inline void rotear(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(parametro_host(g,t,Parametro::EXPERTS)==E && parametro_host(g,t,Parametro::TOPK)==TOPK &&
        t.acessos_quantidade==5,"Router MoE U5 forma divergente");
    span(v,a[0],1,1,r*NPROJ,NPROJ,m*NPROJ,false,"Scratch router MoE U5 divergente");
    span(v,a[1],2,1,r*E,E,m*E,false,"Logits router MoE U5 divergentes");
    span(v,a[2],2,2,r,1,m,false,"Logit shared MoE U5 divergente");
    span(v,a[3],2,5,r*TOPK,TOPK,m*TOPK,false,"Ids MoE U5 divergentes");
    span(v,a[4],2,1,r*TOPK,TOPK,m*TOPK,false,"Pesos top-k MoE U5 divergentes");
    hc_composto::conferir_spans_distintos(v,a,5);
}
inline void quant_a(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(t.quantidade==H && t.acessos_quantidade==7,"Quant A MoE U5 forma divergente");
    span(v,a[0],1,2,r*H,H,m*H,false,"Entrada quant A MoE U5 divergente");
    span(v,a[1],2,3,r*H,H,m*H,false,"A FP8 MoE U5 divergente");
    span(v,a[2],2,1,r*NG_H,NG_H,m*NG_H,false,"Escala A MoE U5 divergente");
    span(v,a[3],1,5,r*TOPK,TOPK,m*TOPK,false,"Ids quant A MoE U5 divergentes");
    span(v,a[4],1,1,r*TOPK,TOPK,m*TOPK,false,"Pesos quant A MoE U5 divergentes");
    span(v,a[5],1,1,0,E*SW13,E*SW13,true,"Banco escala W13 MoE U5 deve ser readonly");
    span(v,a[6],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 MoE U5 deve ser readonly");
    hc_composto::conferir_spans_distintos(v,a,7);
}
// PROF-MOE: espelho HOST de p3_contrato_gate_up_12 do gfx942 (gate/up de 12 tiles alinhado no W13 inteiro; j0=36 atravessa
// gate|up com a saída do gate em a[5] e a do up em a[6]).
inline void p3_gate_up_12(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m),j0=t.inicio/16,meio=I/16;
    constexpr uint64_t gq=12;
    exigir(t.cabeca>=0 && uint64_t(t.cabeca)<TOPK && parametro_host(g,t,Parametro::N)==I &&
        parametro_host(g,t,Parametro::K)==H && parametro_host(g,t,Parametro::TOPK)==TOPK &&
        parametro_host(g,t,Parametro::FP8)==1 && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX &&
        t.inicio%(16*gq)==0 && j0+gq<=2*meio && t.quantidade==16*gq,"Gate/up 12 MoE PROF-MOE forma divergente");
    const bool atravessa=j0<meio && j0+gq>meio;
    exigir(t.acessos_quantidade==(atravessa?7u:6u),"Gate/up 12 MoE PROF-MOE acessos divergentes");
    const uint64_t rota=r*TOPK+uint64_t(t.cabeca),lim=m*TOPK*I;
    span(v,a[0],1,3,r*H,H,m*H,false,"A FP8 gate/up MoE U5 divergente");
    span(v,a[1],1,1,r*NG_H,NG_H,m*NG_H,false,"Escala A gate/up MoE U5 divergente");
    span(v,a[2],1,5,rota,1,m*TOPK,false,"Id do slot MoE U5 divergente");
    span(v,a[3],1,3,0,E*2*I*H,E*2*I*H,true,"Banco W FP8 MoE U5 deve ser readonly inteiro");
    span(v,a[4],1,1,0,E*SW13,E*SW13,true,"Banco escala W MoE U5 deve ser readonly inteiro");
    if(!atravessa) {
        span(v,a[5],2,1,rota*I+(j0%meio)*16,16*gq,lim,false,"Saida GEMM FP8 MoE U5 divergente");
        hc_composto::conferir_spans_distintos(v,a,6);
        return;
    }
    span(v,a[5],2,1,rota*I+j0*16,(meio-j0)*16,lim,false,"Saida gate da tarefa que atravessa divergente");
    span(v,a[6],2,1,rota*I,(j0+gq-meio)*16,lim,false,"Saida up da tarefa que atravessa divergente");
    exigir(a[5].buffer!=a[6].buffer,"Gate e up da tarefa que atravessa no mesmo buffer");
    hc_composto::conferir_spans_distintos(v,a,7);
}
inline void fp8(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,bool gate_up) {
    if(gate_up && parametro_host(g,t,Parametro::TAMANHO)==12) {p3_gate_up_12(g,v,t,a);return;}
    const uint64_t m=m_tarefa(g,t),r=linha(t,m),gr=parametro_host(g,t,Parametro::TAMANHO),
        n=gate_up?I:H,k=gate_up?H:I,tiles=gate_up?2*I/16:H/16;
    exigir(t.cabeca>=0 && uint64_t(t.cabeca)<TOPK && parametro_host(g,t,Parametro::N)==n &&
        parametro_host(g,t,Parametro::K)==k && parametro_host(g,t,Parametro::TOPK)==TOPK &&
        parametro_host(g,t,Parametro::FP8)==1 && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX &&
        grupo_valido(gr) && t.inicio%(16*gr)==0 && t.inicio/16<tiles && t.quantidade==16*gr &&
        t.acessos_quantidade==6,"GEMM FP8 MoE U5 forma/grupo divergente");
    const uint64_t rota=r*TOPK+uint64_t(t.cabeca),j0=t.inicio/16;
    if(gate_up) {
        span(v,a[0],1,3,r*H,H,m*H,false,"A FP8 gate/up MoE U5 divergente");
        span(v,a[1],1,1,r*NG_H,NG_H,m*NG_H,false,"Escala A gate/up MoE U5 divergente");
    } else {
        span(v,a[0],1,3,rota*I,I,m*TOPK*I,false,"Inter FP8 down MoE U5 divergente");
        span(v,a[1],1,1,rota*NG_I,NG_I,m*TOPK*NG_I,false,"Escala inter down MoE U5 divergente");
    }
    span(v,a[2],1,5,rota,1,m*TOPK,false,"Id do slot MoE U5 divergente");
    const uint64_t ws=gate_up?E*2*I*H:E*H*I,ss=gate_up?E*SW13:E*SW2;
    span(v,a[3],1,3,0,ws,ws,true,"Banco W FP8 MoE U5 deve ser readonly inteiro");
    span(v,a[4],1,1,0,ss,ss,true,"Banco escala W MoE U5 deve ser readonly inteiro");
    const uint64_t col=gate_up?(j0%(I/16))*16:j0*16;
    span(v,a[5],2,1,rota*n+col,16*gr,m*TOPK*n,false,"Saida GEMM FP8 MoE U5 divergente");
    hc_composto::conferir_spans_distintos(v,a,6);
}
inline void ativar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(t.cabeca>=0 && uint64_t(t.cabeca)<TOPK && t.quantidade==I && t.acessos_quantidade==5,
        "Ativacao MoE U5 forma divergente");
    const uint64_t rota=r*TOPK+uint64_t(t.cabeca),mi=m*TOPK*I;
    span(v,a[0],1,1,rota*I,I,mi,false,"Gate F32 MoE U5 divergente");
    span(v,a[1],1,1,rota*I,I,mi,false,"Up F32 MoE U5 divergente");
    span(v,a[2],2,2,rota*I,I,mi,false,"Ativacao BF16 MoE U5 divergente");
    span(v,a[3],2,3,rota*I,I,mi,false,"Inter FP8 MoE U5 divergente");
    span(v,a[4],2,1,rota*NG_I,NG_I,m*TOPK*NG_I,false,"Escala inter MoE U5 divergente");
    hc_composto::conferir_spans_distintos(v,a,5);
}
inline void combinar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(t.quantidade==H && parametro_host(g,t,Parametro::TOPK)==TOPK &&
        parametro_host(g,t,Parametro::ORDEM_EXPERT_CRESCENTE)==1 && t.acessos_quantidade==5,
        "Combinacao MoE U5 forma divergente");
    span(v,a[0],1,5,r*TOPK,TOPK,m*TOPK,false,"Ids combinacao MoE U5 divergentes");
    span(v,a[1],1,1,r*TOPK,TOPK,m*TOPK,false,"Pesos combinacao MoE U5 divergentes");
    span(v,a[2],1,1,r*TOPK*H,TOPK*H,m*TOPK*H,false,"Down combinacao MoE U5 divergente");
    span(v,a[3],2,1,r*H,H,m*H,false,"Y F32 MoE U5 divergente");
    span(v,a[4],2,2,r*H,H,m*H,false,"Y BF16 MoE U5 divergente");
    hc_composto::conferir_spans_distintos(v,a,5);
}
inline void shared_gemm(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,bool gate_up) {
    const uint64_t m=m_tarefa(g,t),n=gate_up?I:H,k=gate_up?H:I;
    exigir(parametro_host(g,t,Parametro::N)==n && parametro_host(g,t,Parametro::K)==k &&
        !parametro_host(g,t,Parametro::FP8) && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX &&
        t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio%32==0 && t.inicio<n && t.quantidade==32,
        "GEMM shared MoE U5 forma/tile divergente");
    const uint64_t r0=uint64_t(t.cabeca)*16,rows=std::min<uint64_t>(16,m-r0),saidas=gate_up?2:1;
    exigir(t.acessos_quantidade==2+saidas*rows,"GEMM shared MoE U5 acessos divergentes");
    span(v,a[0],1,2,r0*k,rows*k,m*k,false,"Entrada GEMM shared MoE U5 divergente");
    span(v,a[1],1,2,0,saidas*n*k,saidas*n*k,true,"Peso shared MoE U5 deve ser readonly");
    for(uint64_t r=0;r<rows;++r)
        for(uint64_t o=0;o<saidas;++o) {
            const auto& x=a[2+saidas*r+o];
            exigir(x.buffer==a[2+o].buffer,"Saida GEMM shared MoE U5 em buffers distintos");
            span(v,x,2,1,(r0+r)*n+t.inicio,32,m*n,false,"Saida GEMM shared MoE U5 divergente");
        }
    hc_composto::conferir_spans_distintos(v,a,2+saidas);
}
inline void shared_ativar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(t.quantidade==I && t.acessos_quantidade==3,"Ativacao shared MoE U5 forma divergente");
    span(v,a[0],1,1,r*I,I,m*I,false,"Gate shared MoE U5 divergente");
    span(v,a[1],1,1,r*I,I,m*I,false,"Up shared MoE U5 divergente");
    span(v,a[2],2,2,r*I,I,m*I,false,"Ativacao shared MoE U5 divergente");
    hc_composto::conferir_spans_distintos(v,a,3);
}
inline void shared_combinar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(t.quantidade==H && t.acessos_quantidade==4,"Combinacao shared MoE U5 forma divergente");
    span(v,a[0],1,1,r*H,H,m*H,false,"Down shared MoE U5 divergente");
    span(v,a[1],1,2,r,1,m,false,"Logit shared MoE U5 divergente");
    span(v,a[2],1,2,r*H,H,m*H,false,"Routed BF16 MoE U5 divergente");
    span(v,a[3],2,2,r*H,H,m*H,false,"Saida do bloco MoE U5 divergente");
    hc_composto::conferir_spans_distintos(v,a,4);
}
// R78: espelho HOST dos contratos r78_* de native/gfx942/moe_composto_device.h (PARTES=2 e caminho agrupado 51..55).
inline bool r78_partes(const GrafoHost& g,const TarefaGPU& t) { return parametro_host(g,t,Parametro::PARTES)==2; }
inline uint64_t r78_tabela(uint64_t m,uint64_t rb) { const uint64_t r=m*TOPK;return 1+r*(2+rb)+r; }
inline void r78_projecoes(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t);
    exigir(parametro_host(g,t,Parametro::N)==NPROJ && parametro_host(g,t,Parametro::K)==H &&
        !parametro_host(g,t,Parametro::FP8) && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX &&
        t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio%16==0 && t.inicio<NPROJ &&
        t.quantidade==std::min<uint64_t>(16,NPROJ-t.inicio),"Projecoes MoE R78 forma/tile divergente");
    const uint64_t r0=uint64_t(t.cabeca)*16,rows=std::min<uint64_t>(16,m-r0);
    exigir(t.acessos_quantidade==2+rows,"Projecoes MoE R78 acessos divergentes");
    span(v,a[0],1,2,r0*H,rows*H,m*H,false,"Entrada projecoes MoE R78 divergente");
    span(v,a[1],1,2,0,NPROJ*H,NPROJ*H,true,"Peso merged router+shared MoE R78 deve ser readonly 513x2560");
    for(uint64_t r=0;r<rows;++r) {
        exigir(a[2+r].buffer==a[2].buffer,"Scratch projecoes MoE R78 em buffers distintos");
        span(v,a[2+r],2,1,(r0+r)*NPROJ+t.inicio,t.quantidade,m*NPROJ,false,"Scratch projecoes MoE R78 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
inline void r78_shared_gemm(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,bool gate_up) {
    const uint64_t m=m_tarefa(g,t),n=gate_up?I:H,k=gate_up?H:I;
    exigir(parametro_host(g,t,Parametro::N)==n && parametro_host(g,t,Parametro::K)==k &&
        !parametro_host(g,t,Parametro::FP8) && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX &&
        t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio%16==0 && t.inicio<n && t.quantidade==16,
        "GEMM shared MoE R78 forma/tile divergente");
    const uint64_t r0=uint64_t(t.cabeca)*16,rows=std::min<uint64_t>(16,m-r0),meia=ini(a[1]);
    exigir(t.acessos_quantidade==2+rows && (meia==0 || (gate_up && meia==n*k)),"GEMM shared MoE R78 acessos divergentes");
    span(v,a[0],1,2,r0*k,rows*k,m*k,false,"Entrada GEMM shared MoE R78 divergente");
    span(v,a[1],1,2,meia,n*k,(gate_up?2:1)*n*k,true,"Peso shared MoE R78 deve ser readonly");
    for(uint64_t r=0;r<rows;++r) {
        exigir(a[2+r].buffer==a[2].buffer,"Saida GEMM shared MoE R78 em buffers distintos");
        span(v,a[2+r],2,1,(r0+r)*n+t.inicio,16,m*n,false,"Saida GEMM shared MoE R78 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
inline void r78_faixa(const TarefaGPU& t,const char* erro) {
    exigir(t.quantidade && t.quantidade%128==0 && t.inicio%128==0 && t.inicio+uint64_t(t.quantidade)<=H,erro);
}
inline void r78_rotear_quant(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    // ROTEAR-PARTES (P2 §161): parte 0 (8 acessos, inicio 0) e partes 1..P-1 (3 acessos: mixed, A FP8 e escala A) da
    // faixa [inicio, inicio+quantidade) da linha, múltipla de 128 e menor que H; o mesmo contrato do validador GPU.
    if(t.acessos_quantidade==3 || (t.acessos_quantidade==8 && t.quantidade!=H)) {
        r78_faixa(t,"Faixa do router+quant A MoE em partes divergente");
        const uint64_t i0=t.inicio,q=t.quantidade;
        exigir(parametro_host(g,t,Parametro::EXPERTS)==E && parametro_host(g,t,Parametro::TOPK)==TOPK && q<H &&
            ((t.acessos_quantidade==3 && i0>0) || (t.acessos_quantidade==8 && i0==0)),
            "Router+quant A MoE em partes forma divergente");
        if(t.acessos_quantidade==3) {
            span(v,a[0],1,2,r*H+i0,q,m*H,false,"Entrada quant A MoE parte divergente");
            span(v,a[1],2,3,r*H+i0,q,m*H,false,"A FP8 MoE parte divergente");
            span(v,a[2],2,1,r*NG_H+i0/128,q/128,m*NG_H,false,"Escala A MoE parte divergente");
            hc_composto::conferir_spans_distintos(v,a,3);
            return;
        }
        span(v,a[0],1,1,r*NPROJ,NPROJ,m*NPROJ,false,"Scratch router MoE R78 divergente");
        span(v,a[1],2,1,r*E,E,m*E,false,"Logits router MoE R78 divergentes");
        span(v,a[2],2,2,r,1,m,false,"Logit shared MoE R78 divergente");
        span(v,a[3],2,5,r*TOPK,TOPK,m*TOPK,false,"Ids MoE R78 divergentes");
        span(v,a[4],2,1,r*TOPK,TOPK,m*TOPK,false,"Pesos top-k MoE R78 divergentes");
        span(v,a[5],1,2,r*H,q,m*H,false,"Entrada quant A MoE parte 0 divergente");
        span(v,a[6],2,3,r*H,q,m*H,false,"A FP8 MoE parte 0 divergente");
        span(v,a[7],2,1,r*NG_H,q/128,m*NG_H,false,"Escala A MoE parte 0 divergente");
        hc_composto::conferir_spans_distintos(v,a,8);
        return;
    }
    // PROF-MOE-2 (D-P3-1): 8 acessos = sem os bancos de escala (conferência na tarefa irmã CORPO 59).
    const bool conferir=t.acessos_quantidade==10;
    exigir(parametro_host(g,t,Parametro::EXPERTS)==E && parametro_host(g,t,Parametro::TOPK)==TOPK && t.quantidade==H &&
        (t.acessos_quantidade==10 || t.acessos_quantidade==8),"Router+quant A MoE R78 forma divergente");
    span(v,a[0],1,1,r*NPROJ,NPROJ,m*NPROJ,false,"Scratch router MoE R78 divergente");
    span(v,a[1],2,1,r*E,E,m*E,false,"Logits router MoE R78 divergentes");
    span(v,a[2],2,2,r,1,m,false,"Logit shared MoE R78 divergente");
    span(v,a[3],2,5,r*TOPK,TOPK,m*TOPK,false,"Ids MoE R78 divergentes");
    span(v,a[4],2,1,r*TOPK,TOPK,m*TOPK,false,"Pesos top-k MoE R78 divergentes");
    span(v,a[5],1,2,r*H,H,m*H,false,"Entrada quant A MoE R78 divergente");
    span(v,a[6],2,3,r*H,H,m*H,false,"A FP8 MoE R78 divergente");
    span(v,a[7],2,1,r*NG_H,NG_H,m*NG_H,false,"Escala A MoE R78 divergente");
    if(!conferir) {hc_composto::conferir_spans_distintos(v,a,8);return;}
    span(v,a[8],1,1,0,E*SW13,E*SW13,true,"Banco escala W13 MoE R78 deve ser readonly");
    span(v,a[9],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 MoE R78 deve ser readonly");
    hc_composto::conferir_spans_distintos(v,a,10);
}
inline void r78_combinar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    r78_faixa(t,"Faixa da combinacao MoE R78 divergente");
    exigir(parametro_host(g,t,Parametro::TOPK)==TOPK && parametro_host(g,t,Parametro::ORDEM_EXPERT_CRESCENTE)==1 &&
        (t.acessos_quantidade==4+TOPK || t.acessos_quantidade==7+TOPK),"Combinacao MoE R78 forma divergente");
    if(t.acessos_quantidade==7+TOPK) {  // fusão M2
        span(v,a[14],1,1,r*H+t.inicio,t.quantidade,m*H,false,"Down shared M2 MoE R78 divergente");
        span(v,a[15],1,2,r,1,m,false,"Logit shared M2 MoE R78 divergente");
        span(v,a[16],2,2,r*H+t.inicio,t.quantidade,m*H,false,"Saida do bloco M2 MoE R78 divergente");
        const AcessoGPU d[3]={a[14],a[15],a[16]};
        hc_composto::conferir_spans_distintos(v,d,3);
    }
    span(v,a[0],1,5,r*TOPK,TOPK,m*TOPK,false,"Ids combinacao MoE R78 divergentes");
    span(v,a[1],1,1,r*TOPK,TOPK,m*TOPK,false,"Pesos combinacao MoE R78 divergentes");
    for(uint64_t s=0;s<TOPK;++s) {
        exigir(a[2+s].buffer==a[2].buffer,"Down combinacao MoE R78 em buffers distintos");
        span(v,a[2+s],1,1,(r*TOPK+s)*H+t.inicio,t.quantidade,m*TOPK*H,false,"Down combinacao MoE R78 divergente");
    }
    span(v,a[12],2,1,r*H+t.inicio,t.quantidade,m*H,false,"Y F32 MoE R78 divergente");
    span(v,a[13],2,2,r*H+t.inicio,t.quantidade,m*H,false,"Y BF16 MoE R78 divergente");
    const AcessoGPU d[5]={a[0],a[1],a[2],a[12],a[13]};
    hc_composto::conferir_spans_distintos(v,d,5);
}
inline void r78_shared_combinar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    r78_faixa(t,"Faixa da combinacao shared MoE R78 divergente");
    exigir(t.acessos_quantidade==4,"Combinacao shared MoE R78 forma divergente");
    span(v,a[0],1,1,r*H+t.inicio,t.quantidade,m*H,false,"Down shared MoE R78 divergente");
    span(v,a[1],1,2,r,1,m,false,"Logit shared MoE R78 divergente");
    span(v,a[2],1,2,r*H+t.inicio,t.quantidade,m*H,false,"Routed BF16 MoE R78 divergente");
    span(v,a[3],2,2,r*H+t.inicio,t.quantidade,m*H,false,"Saida do bloco MoE R78 divergente");
    hc_composto::conferir_spans_distintos(v,a,4);
}
inline void r78_param_agrupado(const GrafoHost& g,const TarefaGPU& t,uint64_t& m,uint64_t& rb,uint64_t& q,uint64_t& gr) {
    m=m_tarefa(g,t);rb=parametro_host(g,t,Parametro::GRUPOS);q=parametro_host(g,t,Parametro::PARTES);
    gr=parametro_host(g,t,Parametro::TAMANHO);
    exigir(m>=4 && (rb==4 || rb==8 || rb==16) && q>=1 && q<=m*TOPK && (gr==4 || gr==8 || gr==16) &&
        parametro_host(g,t,Parametro::TOPK)==TOPK,"Parametros MoE R78 agrupado divergentes");
}
inline void r78_agrupar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    uint64_t m,rb,q,gr;r78_param_agrupado(g,t,m,rb,q,gr);
    exigir(t.acessos_quantidade==2,"Agrupar MoE R78 acessos divergentes");
    const uint64_t nt=r78_tabela(m,rb);
    span(v,a[0],1,5,0,m*TOPK,m*TOPK,false,"Ids agrupar MoE R78 divergentes");
    span(v,a[1],2,4,0,nt,nt,false,"Tabela de blocos MoE R78 divergente");
    hc_composto::conferir_spans_distintos(v,a,2);
}
// MOE-SLOTS (espelho de r78_transbordo de native/gfx942/moe_composto_device.h): HEAD_KV = GO (id 30, de outra forma só da QSA; SLOT marca GEMM de expert no catálogo), UO = tiles/GO, T = Q*tiles/gr, tarefa
// tt = q*(tiles/gr) + j0/gr, unidades k = tt + i*T < (R-Q)*UO.
inline void r78_transbordo_host(const GrafoHost& g,const TarefaGPU& t,uint64_t Q,uint64_t R,uint64_t tiles,uint64_t gr,
                                uint64_t j0,uint64_t& go,uint64_t& uo,uint64_t& TT,uint64_t& tt,uint64_t& nu) {
    go=parametro_host(g,t,Parametro::HEAD_KV);
    exigir(go && !(go%4) && !(tiles%go) && !(tiles%gr),"MoE agrupado: unidade de transbordo (HEAD_KV) divergente");
    uo=tiles/go;TT=Q*(tiles/gr);tt=uint64_t(t.cabeca)*(tiles/gr)+j0/gr;
    exigir(uo<=TT,"MoE agrupado: unidades de transbordo por bloco acima das tarefas");
    const uint64_t tot=R>Q ? (R-Q)*uo : 0;
    nu=tt<tot ? (tot-tt+TT-1)/TT : 0;
}
inline void r78_fp8_agrupado(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,bool gate_up) {
    uint64_t m,rb,Q,gr;r78_param_agrupado(g,t,m,rb,Q,gr);
    const uint64_t R=m*TOPK,tiles=gate_up?2*I/16:H/16,nt=r78_tabela(m,rb);
    exigir(parametro_host(g,t,Parametro::FP8)==1 && parametro_host(g,t,Parametro::N)==(gate_up?I:H) &&
        parametro_host(g,t,Parametro::K)==(gate_up?H:I) && t.cabeca>=0 && uint64_t(t.cabeca)<Q &&
        uint64_t(t.cabeca)<R && t.inicio%(16*gr)==0 && t.inicio/16<tiles && t.quantidade==16*gr && !(gate_up && 40%gr),
        "GEMM FP8 MoE R78 agrupado forma divergente");
    const uint64_t q=uint64_t(t.cabeca),nb=(R-q+Q-1)/Q,j0=t.inicio/16;
    if(gate_up) {
        const uint64_t yb=tiles*rb*16;
        // MOE-FUSAO F1 (espelho de r78_contrato_fp8_agrupado de native/gfx942/moe_composto_device.h): ENTRADA_ISOLADA 1 = ids I64 [0,R) em a[2] e, na tarefa
        // slot 0/tile 0, a tabela inteira gravada no último acesso; R <= 160 e ceil(R/Q) <= 16 (LDS de mf_agrupar_lds).
        const uint64_t ei=parametro_host(g,t,Parametro::ENTRADA_ISOLADA);
        exigir(ei<=1,"GEMM gate/up MoE agrupado: ENTRADA_ISOLADA divergente");
        if(ei==1) {
            // MOE-SLOTS: a[5] = Yg do bloco q, a[6+i] = Yg da unidade i de transbordo; tabela por último.
            const bool pub=!q && !j0;
            uint64_t go,uo,TT,tt,nu;r78_transbordo_host(g,t,Q,R,tiles,gr,j0,go,uo,TT,tt,nu);
            exigir(R<=160 && !(40%go) && go<=8 && 2+(R>Q ? (R-Q)*uo : 0)/TT<=16 && t.acessos_quantidade==6+nu+(pub?1:0),
                "GEMM gate/up MoE agrupado com transbordo: forma/acessos divergentes");
            span(v,a[0],1,3,0,m*H,m*H,false,"A FP8 MoE R78 agrupado divergente");
            span(v,a[1],1,1,0,m*NG_H,m*NG_H,false,"Escala A MoE R78 agrupado divergente");
            span(v,a[2],1,5,0,R,R,false,"Ids gate/up MoE agrupado fundido divergentes");
            span(v,a[3],1,3,0,E*2*I*H,E*2*I*H,true,"Banco W13 MoE R78 deve ser readonly inteiro");
            span(v,a[4],1,1,0,E*SW13,E*SW13,true,"Banco escala W13 MoE R78 deve ser readonly inteiro");
            span(v,a[5],2,1,q*yb+j0*rb*16,gr*rb*16,R*yb,false,"Yg MoE R78 divergente");
            for(uint64_t i=0;i<nu;++i) {
                const uint64_t k=tt+i*TT,b=Q+k/uo,ju=(k%uo)*go;
                exigir(a[6+i].buffer==a[5].buffer,"Yg MoE R78 em buffers distintos");
                span(v,a[6+i],2,1,b*yb+ju*rb*16,go*rb*16,R*yb,false,"Yg do transbordo MoE agrupado divergente");
            }
            if(pub) {
                span(v,a[6+nu],2,4,0,nt,nt,false,"Tabela de blocos MoE agrupado fundido divergente");
                const AcessoGPU d[7]={a[0],a[1],a[2],a[3],a[4],a[5],a[6+nu]};
                hc_composto::conferir_spans_distintos(v,d,7);
            } else hc_composto::conferir_spans_distintos(v,a,6);
            return;
        }
        exigir(t.acessos_quantidade==5+nb,"GEMM gate/up MoE R78 agrupado acessos divergentes");
        span(v,a[0],1,3,0,m*H,m*H,false,"A FP8 MoE R78 agrupado divergente");
        span(v,a[1],1,1,0,m*NG_H,m*NG_H,false,"Escala A MoE R78 agrupado divergente");
        span(v,a[2],1,4,0,nt,nt,false,"Tabela MoE R78 agrupado divergente");
        span(v,a[3],1,3,0,E*2*I*H,E*2*I*H,true,"Banco W13 MoE R78 deve ser readonly inteiro");
        span(v,a[4],1,1,0,E*SW13,E*SW13,true,"Banco escala W13 MoE R78 deve ser readonly inteiro");
        for(uint64_t i=0;i<nb;++i) {
            exigir(a[5+i].buffer==a[5].buffer,"Yg MoE R78 em buffers distintos");
            span(v,a[5+i],2,1,(q+i*Q)*yb+j0*rb*16,gr*rb*16,R*yb,false,"Yg MoE R78 divergente");
        }
        hc_composto::conferir_spans_distintos(v,a,6);
        return;
    }
    const uint64_t jg=j0/gr,ng=tiles/gr;
    // MOE-FUSAO F2 (espelho de r78_contrato_fp8_agrupado de native/gfx942/moe_composto_device.h): ativação do bloco no prólogo do down.
    {
        const uint64_t ei=parametro_host(g,t,Parametro::ENTRADA_ISOLADA);
        exigir(ei<=1,"GEMM down MoE agrupado: ENTRADA_ISOLADA divergente");
        if(ei==1) {
            // MOE-SLOTS: 5 acessos do bloco q (faixa jg) e 5 por unidade de transbordo (faixa pu = k%UO).
            const uint64_t yb=2*I/16*rb*16,CA=rb*I/ng,CS=rb*NG_I/ng;
            uint64_t go,uo,TT,tt,nu;r78_transbordo_host(g,t,Q,R,tiles,gr,j0,go,uo,TT,tt,nu);
            exigir(!(gr%go) && rb<=8 && !((rb*I)%ng) && !((rb*NG_I)%ng) && !((rb*I)%uo) && !((rb*NG_I)%uo) &&
                t.acessos_quantidade==8+5*nu,"GEMM down MoE agrupado com transbordo: forma/acessos divergentes");
            span(v,a[0],1,4,0,nt,nt,false,"Tabela MoE R78 agrupado divergente");
            span(v,a[1],1,3,0,E*H*I,E*H*I,true,"Banco W2 MoE R78 deve ser readonly inteiro");
            span(v,a[2],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 MoE R78 deve ser readonly inteiro");
            span(v,a[3],1,1,q*yb,yb,R*yb,false,"Yg down MoE agrupado fundido divergente");
            span(v,a[4],2,2,q*rb*I+jg*CA,CA,R*rb*I,false,"Ativacao down MoE agrupado fundido divergente");
            span(v,a[5],2,3,q*rb*I+jg*CA,CA,R*rb*I,false,"Inter down MoE agrupado fundido divergente");
            span(v,a[6],2,1,q*rb*NG_I+jg*CS,CS,R*rb*NG_I,false,"Escala inter down MoE agrupado fundido divergente");
            span(v,a[7],2,1,(jg*R+q)*gr*rb*16,gr*rb*16,ng*R*gr*rb*16,false,"Yd MoE R78 divergente");
            const uint64_t CU=rb*I/uo,SU=rb*NG_I/uo;
            for(uint64_t i=0;i<nu;++i) {
                const uint64_t k=tt+i*TT,b=Q+k/uo,pu=k%uo,ju=pu*go;const AcessoGPU* x=a+8+5*i;
                exigir(x[0].buffer==a[3].buffer && x[1].buffer==a[4].buffer && x[2].buffer==a[5].buffer &&
                    x[3].buffer==a[6].buffer && x[4].buffer==a[7].buffer,"Down MoE agrupado com transbordo em buffers distintos");
                span(v,x[0],1,1,b*yb,yb,R*yb,false,"Yg down do transbordo MoE agrupado divergente");
                span(v,x[1],2,2,b*rb*I+pu*CU,CU,R*rb*I,false,"Ativacao do transbordo MoE agrupado divergente");
                span(v,x[2],2,3,b*rb*I+pu*CU,CU,R*rb*I,false,"Inter do transbordo MoE agrupado divergente");
                span(v,x[3],2,1,b*rb*NG_I+pu*SU,SU,R*rb*NG_I,false,"Escala inter do transbordo MoE agrupado divergente");
                span(v,x[4],2,1,((ju/gr*R+b)*gr+ju%gr)*rb*16,go*rb*16,ng*R*gr*rb*16,false,"Yd do transbordo MoE agrupado divergente");
            }
            hc_composto::conferir_spans_distintos(v,a,8);
            return;
        }
    }
    exigir(t.acessos_quantidade==3+3*nb,"GEMM down MoE R78 agrupado acessos divergentes");
    span(v,a[0],1,4,0,nt,nt,false,"Tabela MoE R78 agrupado divergente");
    span(v,a[1],1,3,0,E*H*I,E*H*I,true,"Banco W2 MoE R78 deve ser readonly inteiro");
    span(v,a[2],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 MoE R78 deve ser readonly inteiro");
    for(uint64_t i=0;i<nb;++i) {
        const uint64_t b=q+i*Q;
        exigir(a[3+3*i].buffer==a[3].buffer && a[4+3*i].buffer==a[4].buffer && a[5+3*i].buffer==a[5].buffer,
            "Down MoE R78 agrupado em buffers distintos");
        span(v,a[3+3*i],1,3,b*rb*I,rb*I,R*rb*I,false,"Ig MoE R78 divergente");
        span(v,a[4+3*i],1,1,b*rb*NG_I,rb*NG_I,R*rb*NG_I,false,"Sig MoE R78 divergente");
        span(v,a[5+3*i],2,1,(jg*R+b)*gr*rb*16,gr*rb*16,ng*R*gr*rb*16,false,"Yd MoE R78 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,6);
}
inline void r78_ativar_agrupado(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    uint64_t m,rb,Q,gr;r78_param_agrupado(g,t,m,rb,Q,gr);
    const uint64_t R=m*TOPK,nt=r78_tabela(m,rb),yb=2*I/16*rb*16;
    exigir(t.cabeca>=0 && uint64_t(t.cabeca)<Q && uint64_t(t.cabeca)<R,"Ativar MoE R78 agrupado forma divergente");
    const uint64_t q=uint64_t(t.cabeca),nb=(R-q+Q-1)/Q;
    exigir(t.acessos_quantidade==1+4*nb,"Ativar MoE R78 agrupado acessos divergentes");
    span(v,a[0],1,4,0,nt,nt,false,"Tabela ativar MoE R78 divergente");
    for(uint64_t i=0;i<nb;++i) {
        const uint64_t b=q+i*Q;const AcessoGPU* x=a+1+4*i;
        exigir(x[0].buffer==a[1].buffer && x[1].buffer==a[2].buffer && x[2].buffer==a[3].buffer && x[3].buffer==a[4].buffer,
            "Ativar MoE R78 agrupado em buffers distintos");
        span(v,x[0],1,1,b*yb,yb,R*yb,false,"Yg ativar MoE R78 divergente");
        span(v,x[1],2,2,b*rb*I,rb*I,R*rb*I,false,"Ag MoE R78 divergente");
        span(v,x[2],2,3,b*rb*I,rb*I,R*rb*I,false,"Ig MoE R78 divergente");
        span(v,x[3],2,1,b*rb*NG_I,rb*NG_I,R*rb*NG_I,false,"Sig MoE R78 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,5);
}
inline void r78_down_combinar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m),T=parametro_host(g,t,Parametro::TAMANHO),q=16*T;
    exigir(r78_partes(g,t) && (T==1 || T==2 || T==4) && parametro_host(g,t,Parametro::N)==H && parametro_host(g,t,Parametro::K)==I &&
        parametro_host(g,t,Parametro::FP8)==1 && parametro_host(g,t,Parametro::TOPK)==TOPK &&
        parametro_host(g,t,Parametro::ORDEM_EXPERT_CRESCENTE)==1 && t.inicio%q==0 && t.inicio<H && t.quantidade==q &&
        (t.acessos_quantidade==18 || t.acessos_quantidade==21),"Down+combinar MoE R78 (M4) forma divergente");
    span(v,a[0],1,5,r*TOPK,TOPK,m*TOPK,false,"Ids M4 MoE R78 divergentes");
    span(v,a[1],1,1,r*TOPK,TOPK,m*TOPK,false,"Pesos M4 MoE R78 divergentes");
    span(v,a[2],1,3,r*TOPK*I,TOPK*I,m*TOPK*I,false,"Inter M4 MoE R78 divergente");
    span(v,a[3],1,1,r*TOPK*NG_I,TOPK*NG_I,m*TOPK*NG_I,false,"Escala inter M4 MoE R78 divergente");
    span(v,a[4],1,3,0,E*H*I,E*H*I,true,"Banco W2 M4 MoE R78 deve ser readonly inteiro");
    span(v,a[5],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 M4 MoE R78 deve ser readonly inteiro");
    for(uint64_t s=0;s<TOPK;++s) {
        exigir(a[6+s].buffer==a[6].buffer,"Down M4 MoE R78 em buffers distintos");
        span(v,a[6+s],2,1,(r*TOPK+s)*H+t.inicio,q,m*TOPK*H,false,"Down M4 MoE R78 divergente");
    }
    span(v,a[16],2,1,r*H+t.inicio,q,m*H,false,"Y F32 M4 MoE R78 divergente");
    span(v,a[17],2,2,r*H+t.inicio,q,m*H,false,"Y BF16 M4 MoE R78 divergente");
    if(t.acessos_quantidade==21) {
        span(v,a[18],1,1,r*H+t.inicio,q,m*H,false,"Down shared M4 MoE R78 divergente");
        span(v,a[19],1,2,r,1,m,false,"Logit shared M4 MoE R78 divergente");
        span(v,a[20],2,2,r*H+t.inicio,q,m*H,false,"Saida M4 MoE R78 divergente");
    }
    const AcessoGPU d[9]={a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[16],a[17]};
    hc_composto::conferir_spans_distintos(v,d,9);
}
inline void r78_combinar_agrupado(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    uint64_t m,rb,q,gr;r78_param_agrupado(g,t,m,rb,q,gr);
    exigir(parametro_host(g,t,Parametro::ORDEM_EXPERT_CRESCENTE)==1 && t.quantidade && t.quantidade%16==0 &&
        (16*gr)%t.quantidade==0 && t.inicio%t.quantidade==0 && t.inicio<H &&
        (t.acessos_quantidade==4+2*m || t.acessos_quantidade==5+4*m),
        "Combinacao MoE R78 agrupada forma divergente");
    if(t.acessos_quantidade==5+4*m) {  // fusão M2
        const uint64_t fb=4+2*m;
        span(v,a[fb+m],1,2,0,m,m,false,"Logit shared M2 MoE R78 agrupado divergente");
        for(uint64_t r=0;r<m;++r) {
            exigir(a[fb+r].buffer==a[fb].buffer && a[fb+m+1+r].buffer==a[fb+m+1].buffer,"M2 MoE R78 em buffers distintos");
            span(v,a[fb+r],1,1,r*H+t.inicio,t.quantidade,m*H,false,"Down shared M2 MoE R78 agrupado divergente");
            span(v,a[fb+m+1+r],2,2,r*H+t.inicio,t.quantidade,m*H,false,"Saida M2 MoE R78 agrupado divergente");
        }
        const AcessoGPU d[3]={a[fb],a[fb+m],a[fb+m+1]};
        hc_composto::conferir_spans_distintos(v,d,3);
    }
    const uint64_t R=m*TOPK,jg=t.inicio/(16*gr),ng=H/16/gr,nt=r78_tabela(m,rb),fx=R*gr*rb*16;
    span(v,a[0],1,5,0,R,R,false,"Ids combinacao MoE R78 agrupada divergentes");
    span(v,a[1],1,1,0,R,R,false,"Pesos combinacao MoE R78 agrupada divergentes");
    span(v,a[2],1,4,0,nt,nt,false,"Tabela combinacao MoE R78 divergente");
    span(v,a[3],1,1,jg*fx,fx,ng*fx,false,"Yd combinacao MoE R78 divergente");
    for(uint64_t r=0;r<m;++r) {
        exigir(a[4+2*r].buffer==a[4].buffer && a[5+2*r].buffer==a[5].buffer,"Y MoE R78 agrupado em buffers distintos");
        span(v,a[4+2*r],2,1,r*H+t.inicio,t.quantidade,m*H,false,"Y F32 MoE R78 agrupado divergente");
        span(v,a[5+2*r],2,2,r*H+t.inicio,t.quantidade,m*H,false,"Y BF16 MoE R78 agrupado divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,6);
}
// PROF-MOE-2: espelho HOST de p3r_contrato_* (native/gfx942/moe_composto_device.h): CORPOS 57/58 com um bloco por slot
// (PARTES = R = 10M, M4/M8) e CORPO 59 (conferência das escalas da linha).
inline void p3r_param(const GrafoHost& g,const TarefaGPU& t,uint64_t& m,uint64_t& rb,uint64_t& Q,uint64_t& gr) {
    m=m_tarefa(g,t);rb=parametro_host(g,t,Parametro::GRUPOS);Q=parametro_host(g,t,Parametro::PARTES);
    gr=parametro_host(g,t,Parametro::TAMANHO);
    exigir((m==4 || m==8) && (rb==4 || rb==8) && Q>=1 && Q<=m*TOPK &&
        parametro_host(g,t,Parametro::TOPK)==TOPK && parametro_host(g,t,Parametro::FP8)==1 && t.cabeca>=0 &&
        uint64_t(t.cabeca)<Q,"Parametros MoE PROF-MOE-2 divergentes");
}
inline void p3r_gate_up(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    uint64_t m,rb,Q,gr;p3r_param(g,t,m,rb,Q,gr);
    exigir((gr==4 || gr==8) && parametro_host(g,t,Parametro::N)==I && parametro_host(g,t,Parametro::K)==H &&
        t.inicio%(16*gr)==0 && t.inicio/16<2*I/16 && t.quantidade==16*gr,"Gate/up MoE PROF-MOE-2 forma divergente");
    const uint64_t R=m*TOPK,q=uint64_t(t.cabeca),j0=t.inicio/16,yb=2*I/16*rb*16,nt=r78_tabela(m,rb),nb=(R-q+Q-1)/Q;
    const bool tabela=!q && !j0;
    exigir(t.acessos_quantidade==5+nb+(tabela?1:0),"Gate/up MoE PROF-MOE-2 acessos divergentes");
    span(v,a[0],1,3,0,m*H,m*H,false,"A FP8 MoE PROF-MOE-2 divergente");
    span(v,a[1],1,1,0,m*NG_H,m*NG_H,false,"Escala A MoE PROF-MOE-2 divergente");
    span(v,a[2],1,5,0,R,R,false,"Ids gate/up MoE PROF-MOE-2 divergentes");
    span(v,a[3],1,3,0,E*2*I*H,E*2*I*H,true,"Banco W13 MoE PROF-MOE-2 deve ser readonly inteiro");
    span(v,a[4],1,1,0,E*SW13,E*SW13,true,"Banco escala W13 MoE PROF-MOE-2 deve ser readonly inteiro");
    for(uint64_t i=0;i<nb;++i) {
        exigir(a[5+i].buffer==a[5].buffer,"Yg MoE PROF-MOE-2 em buffers distintos");
        span(v,a[5+i],2,1,(q+i*Q)*yb+j0*rb*16,gr*rb*16,R*yb,false,"Yg MoE PROF-MOE-2 divergente");
    }
    if(tabela)span(v,a[5+nb],2,4,0,nt,nt,false,"Tabela MoE PROF-MOE-2 divergente");
    hc_composto::conferir_spans_distintos(v,a,6);
    if(tabela){const AcessoGPU d[2]={a[5],a[5+nb]};hc_composto::conferir_spans_distintos(v,d,2);}
}
inline void p3r_down(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    uint64_t m,rb,Q,gr;p3r_param(g,t,m,rb,Q,gr);
    exigir((gr==4 || gr==8 || gr==16) && parametro_host(g,t,Parametro::N)==H && parametro_host(g,t,Parametro::K)==I &&
        t.inicio%(16*gr)==0 && t.inicio<H && t.quantidade==16*gr,"Down MoE PROF-MOE-2 forma divergente");
    const uint64_t R=m*TOPK,q=uint64_t(t.cabeca),nj=H/16/gr,jg=t.inicio/(16*gr),yb=2*I/16*rb*16,nb=(R-q+Q-1)/Q;
    exigir((rb*NG_I)%nj==0 && t.acessos_quantidade==3+5*nb,"Down MoE PROF-MOE-2 acessos/fatias divergentes");
    const uint64_t ca=rb*I/nj,cs=rb*NG_I/nj;
    span(v,a[0],1,5,0,R,R,false,"Ids down MoE PROF-MOE-2 divergentes");
    span(v,a[1],1,3,0,E*H*I,E*H*I,true,"Banco W2 MoE PROF-MOE-2 deve ser readonly inteiro");
    span(v,a[2],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 MoE PROF-MOE-2 deve ser readonly inteiro");
    for(uint64_t i=0;i<nb;++i) {
        const uint64_t b=q+i*Q;const AcessoGPU* x=a+3+5*i;
        exigir(x[0].buffer==a[3].buffer && x[1].buffer==a[4].buffer && x[2].buffer==a[5].buffer &&
            x[3].buffer==a[6].buffer && x[4].buffer==a[7].buffer,"Down MoE PROF-MOE-2 em buffers distintos");
        span(v,x[0],1,1,b*yb,yb,R*yb,false,"Yg down MoE PROF-MOE-2 divergente");
        span(v,x[1],2,2,b*rb*I+jg*ca,ca,R*rb*I,false,"Ag MoE PROF-MOE-2 divergente");
        span(v,x[2],2,3,b*rb*I+jg*ca,ca,R*rb*I,false,"Ig MoE PROF-MOE-2 divergente");
        span(v,x[3],2,1,b*rb*NG_I+jg*cs,cs,R*rb*NG_I,false,"Sig MoE PROF-MOE-2 divergente");
        span(v,x[4],2,1,(jg*R+b)*gr*rb*16,gr*rb*16,nj*R*gr*rb*16,false,"Yd MoE PROF-MOE-2 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,8);
}
inline void p3r_conferir(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=m_tarefa(g,t),r=linha(t,m);
    exigir(parametro_host(g,t,Parametro::TOPK)==TOPK && t.quantidade==TOPK && t.acessos_quantidade==3,
        "Conferencia de escalas MoE PROF-MOE-2 forma divergente");
    span(v,a[0],1,5,r*TOPK,TOPK,m*TOPK,false,"Ids conferencia MoE PROF-MOE-2 divergentes");
    span(v,a[1],1,1,0,E*SW13,E*SW13,true,"Banco escala W13 conferencia MoE PROF-MOE-2 deve ser readonly");
    span(v,a[2],1,1,0,E*SW2,E*SW2,true,"Banco escala W2 conferencia MoE PROF-MOE-2 deve ser readonly");
    hc_composto::conferir_spans_distintos(v,a,3);
}
inline bool faixa(uint64_t corpo) { return corpo>=40 && corpo<60; }
/**
 * Predicado das tarefas da faixa 40..59 que não são do U5 (as formas W4A16 e W8A16 do gfx1151, que leem os bancos de
 * 513 blocos inteiros pelos bindings, sem catálogo de experts).
 *
 * @llmdoc Passado por sessao_runtime.cpp (contratos_w8a16::moe_forma e moe_w8_forma), que só são declarados depois
 *   deste arquivo (norma_hc_atom.h inclui este antes do admissao_composta.h); nullptr = toda a faixa é U5.
 */
using FormaSemCatalogo=bool(*)(const GrafoHost&,const std::vector<VinculoGPU>&,const TarefaGPU&,const AcessoGPU*,uint64_t);
/**
 * Tarefa do U5 (FP8 do MI300, lida pelo catálogo): da faixa e fora das formas sem catálogo.
 *
 * @param g grafo @param v bindings @param t tarefa @param sem_catalogo predicado das formas sem catálogo (ou nullptr)
 * @return bool tarefa U5
 */
inline bool tarefa_u5(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,FormaSemCatalogo sem_catalogo) {
    const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
    return faixa(corpo) && !(sem_catalogo && sem_catalogo(g,v,t,g.acessos.data()+t.acessos_inicio,corpo));
}
/**
 * Lista com alguma tarefa U5.
 *
 * @param g grafo @param v bindings @param sem_catalogo predicado das formas sem catálogo (ou nullptr)
 * @return bool
 */
inline bool lista_u5(const GrafoHost& g,const std::vector<VinculoGPU>& v,FormaSemCatalogo sem_catalogo) {
    for(const auto& t:g.tarefas)if(tarefa_u5(g,v,t,sem_catalogo))return true;
    return false;
}
// Contrato por (opcode, CORPO); tarefa da faixa sem contrato é recusada.
inline void contrato(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo) {
    const auto op=t.opcode;
    if(r78_partes(g,t) && (corpo==40 || corpo==41 || (corpo>=46 && corpo<=50))) {
        if(op==uint32_t(Opcode::GEMM) && corpo==40) r78_projecoes(g,v,t,a);
        else if(op==uint32_t(Opcode::MOE_ROTEAR) && corpo==41) r78_rotear_quant(g,v,t,a);
        else if(op==uint32_t(Opcode::MOE_REDUZIR) && corpo==46) r78_combinar(g,v,t,a);
        else if(op==uint32_t(Opcode::GEMM) && corpo==47) r78_shared_gemm(g,v,t,a,true);
        else if(op==uint32_t(Opcode::MLP_ATIVAR) && corpo==48) shared_ativar(g,v,t,a);
        else if(op==uint32_t(Opcode::GEMM) && corpo==49) r78_shared_gemm(g,v,t,a,false);
        else if(op==uint32_t(Opcode::MOE_REDUZIR) && corpo==50) r78_shared_combinar(g,v,t,a);
        else exigir(false,"Tarefa MoE R78 sem contrato explicito (opcode/CORPO)");
        return;
    }
    if(op==uint32_t(Opcode::COPIAR) && corpo==51) {r78_agrupar(g,v,t,a);return;}
    if(op==uint32_t(Opcode::GEMM) && corpo==52) {r78_fp8_agrupado(g,v,t,a,true);return;}
    if(op==uint32_t(Opcode::MLP_ATIVAR) && corpo==53) {r78_ativar_agrupado(g,v,t,a);return;}
    if(op==uint32_t(Opcode::GEMM) && corpo==54) {r78_fp8_agrupado(g,v,t,a,false);return;}
    if(op==uint32_t(Opcode::MOE_REDUZIR) && corpo==55) {r78_combinar_agrupado(g,v,t,a);return;}
    if(op==uint32_t(Opcode::GEMM) && corpo==56) {r78_down_combinar(g,v,t,a);return;}
    if(op==uint32_t(Opcode::GEMM) && corpo==57) {p3r_gate_up(g,v,t,a);return;}
    if(op==uint32_t(Opcode::GEMM) && corpo==58) {p3r_down(g,v,t,a);return;}
    if(op==uint32_t(Opcode::COPIAR) && corpo==59) {p3r_conferir(g,v,t,a);return;}
    if(op==uint32_t(Opcode::GEMM) && corpo==40) projecoes(g,v,t,a);
    else if(op==uint32_t(Opcode::MOE_ROTEAR) && corpo==41) rotear(g,v,t,a);
    else if(op==uint32_t(Opcode::COPIAR) && corpo==42) quant_a(g,v,t,a);
    else if(op==uint32_t(Opcode::GEMM) && corpo==43) fp8(g,v,t,a,true);
    else if(op==uint32_t(Opcode::MLP_ATIVAR) && corpo==44) ativar(g,v,t,a);
    else if(op==uint32_t(Opcode::GEMM) && corpo==45) fp8(g,v,t,a,false);
    else if(op==uint32_t(Opcode::MOE_REDUZIR) && corpo==46) combinar(g,v,t,a);
    else if(op==uint32_t(Opcode::GEMM) && corpo==47) shared_gemm(g,v,t,a,true);
    else if(op==uint32_t(Opcode::MLP_ATIVAR) && corpo==48) shared_ativar(g,v,t,a);
    else if(op==uint32_t(Opcode::GEMM) && corpo==49) shared_gemm(g,v,t,a,false);
    else if(op==uint32_t(Opcode::MOE_REDUZIR) && corpo==50) shared_combinar(g,v,t,a);
    else exigir(false,"Tarefa MoE U5 sem contrato explicito (opcode/CORPO)");
}
// Stride por expert (bytes) dos bancos lidos pelas tarefas U5 via catálogo; as formas sem catálogo (W4A16 e W8A16 do
// gfx1151, com os mesmos CORPOS 40/43/45/46) não marcam banco.
inline void strides_catalogo(const GrafoHost& g,const std::vector<VinculoGPU>& v,std::vector<uint64_t>& stride,
    FormaSemCatalogo sem_catalogo) {
    auto marcar=[&](uint32_t id,uint64_t bytes){
        exigir(id<stride.size() && (!stride[id] || stride[id]==bytes),"Stride expert MoE U5 inconsistente");
        stride[id]=bytes;};
    for(const auto& t:g.tarefas) {
        if(!tarefa_u5(g,v,t,sem_catalogo))continue;
        const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
        const auto* a=g.acessos.data()+t.acessos_inicio;
        if(corpo==42){marcar(a[5].buffer,SW13*4);marcar(a[6].buffer,SW2*4);}
        else if(corpo==43){marcar(a[3].buffer,2*I*H);marcar(a[4].buffer,SW13*4);}
        else if(corpo==45){marcar(a[3].buffer,H*I);marcar(a[4].buffer,SW2*4);}
        else if(corpo==52){marcar(a[3].buffer,2*I*H);marcar(a[4].buffer,SW13*4);}
        else if(corpo==41 && t.acessos_quantidade==10){marcar(a[8].buffer,SW13*4);marcar(a[9].buffer,SW2*4);}
        else if(corpo==54){marcar(a[1].buffer,H*I);marcar(a[2].buffer,SW2*4);}
        else if(corpo==56){marcar(a[4].buffer,H*I);marcar(a[5].buffer,SW2*4);}
        else if(corpo==57){marcar(a[3].buffer,2*I*H);marcar(a[4].buffer,SW13*4);}
        else if(corpo==58){marcar(a[1].buffer,H*I);marcar(a[2].buffer,SW2*4);}
        else if(corpo==59){marcar(a[1].buffer,SW13*4);marcar(a[2].buffer,SW2*4);}
    }
}
// Catálogo U5: os 512 experts presentes, contíguos no banco (mesma aritmética de
// emprestar_pesos_atom: base + expert*stride), sem fallback para expert ausente.
// sem_catalogo nullptr (padrão) = toda a faixa 40..59 é U5, como no harness de admissão compartilhado com o gfx942
// (harness_admissao_host_mi300.py), que chama esta função com 3 argumentos.
inline void conferir_catalogo(const GrafoHost& g,const std::vector<VinculoGPU>& v,const std::vector<uint64_t>& cat,
    FormaSemCatalogo sem_catalogo=nullptr) {
    std::vector<uint64_t> stride(g.nbuffers,0);
    strides_catalogo(g,v,stride,sem_catalogo);
    bool algum=false;
    for(uint32_t id=0;id<g.nbuffers;++id) {
        if(!stride[id])continue;
        algum=true;
        exigir(cat.size()==uint64_t(g.nbuffers)*dimensoes_modelo::EXPERTS,
            "Catalogo MoE U5 exige nbuffers*512 enderecos");
        exigir(v[id].imutavel==1 &&
            v[id].elementos*bytes_elemento(v[id].dtype)==dimensoes_modelo::EXPERTS*stride[id],
            "Banco MoE U5 deve ser readonly com 512 experts");
        for(uint32_t e=0;e<dimensoes_modelo::EXPERTS;++e)
            exigir(cat[uint64_t(id)*dimensoes_modelo::EXPERTS+e]==v[id].endereco+uint64_t(e)*stride[id],
                "Catalogo MoE U5 exige os 512 experts contiguos no banco");
    }
    exigir(algum || !lista_u5(g,v,sem_catalogo),"Lista MoE U5 sem banco de experts");
}
}  // namespace moe_composto
// R33: o laco admitir_u5_composto virou o despacho unico admitir_composto
// (admissao_composta.h); moe_composto::contrato e o contrato da faixa 40..59.
