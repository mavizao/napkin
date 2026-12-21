// U4 (R32): admissao HOST da lista composta com a camada QSA de decode inteira
// (CORPO 20..29) junto do bloco HC U2 e das camadas GDN U3. Incluido por
// norma_hc_atom.h no namespace anonimo, depois de gdn_composto.h.
//
// Espelha os contratos device de qsa_composto_device.h (forma, dtype, modo,
// readonly, faixas explicitas) e marca como ESTADO os pools paginados
// (k_cache, v_cache, raw_key_cache, compressed_key_cache): acesso indireto por
// slot/pagina declara o pool inteiro; leitores e writers ficam ordenados por
// dependencia direta (mesma regra de versoes do pool conv U3).
//
// Ponto de merge com U3 (frente-r31-u3-bloqueios): admitir_u4_composto repete
// o despacho por tarefa de admitir_u3_composto (mesmas funcoes gdn_composto::*
// e hc_composto::*) e a regra de dependencias. Quando U3 expuser
// conferir_tarefa/conferir_dependencias do composto e trocar CORPO>=3 por
// faixa (3..19), este arquivo passa a chamar essas funcoes; nao ha mudanca de
// contrato. O despacho device dos corpos 20..39 ja independe de CORPO>=3.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "dimensoes_modelo.h"
namespace qsa_composto_host {
inline uint64_t ini(const AcessoGPU& a) { return inicio_acesso_hc(a); }
inline uint64_t qtd(const AcessoGPU& a) { return quantidade_acesso_hc(a); }
// dtype: 1 F32, 2 BF16, 3 FP8, 4 I32, 5 I64.
inline void span(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,uint64_t n,
    const char* erro) {
    exigir(a.buffer<v.size() && n,erro);
    const auto b=v[a.buffer];
    exigir(a.modo==modo && b.dtype==dtype && b.endereco && qtd(a)==n && ini(a)<=b.elementos &&
        n<=b.elementos-ini(a) && b.imutavel<=1 && (!(modo&2) || !b.imutavel),erro);
}
inline void inteiro(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,uint64_t n,
    const char* erro) {
    span(v,a,modo,dtype,n,erro);
    exigir(!ini(a) && v[a.buffer].elementos==n,erro);
}
inline void ro(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* erro) { exigir(v[a.buffer].imutavel==1,erro); }
// Controle vivo: readonly do ModelRunner ou, com U4b (saida U6 no mesma lista),
// intermediario produzido pelos CORPOS 30/31; nesse caso o RAW por dependencia
// direta do writer unico e exigido pelo laco de admitir_composto (sem produtor:
// "le ativacao sem produtor predecessor"). Mesma regra do ctl() device.
inline void ctl(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* erro) {
    exigir(v[a.buffer].imutavel<=1,erro);
}
inline uint64_t elems(const std::vector<VinculoGPU>& v,const AcessoGPU& a) { return v[a.buffer].elementos; }
inline void pool(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint64_t unidade,uint64_t igual,
    const char* erro) {
    exigir(a.buffer<v.size(),erro);
    const uint64_t n=v[a.buffer].elementos;
    exigir(n && !(n%unidade) && (!igual || n==igual),erro);
    inteiro(v,a,modo,2,n,erro);
}
inline void distintos(const AcessoGPU* a,uint32_t n,const char* erro) {
    for(uint32_t i=0;i<n;++i)for(uint32_t j=0;j<i;++j)exigir(a[i].buffer!=a[j].buffer,erro);
}
inline void linhas(const std::vector<VinculoGPU>& v,const AcessoGPU* a,uint32_t m,uint64_t n,uint64_t minimo,
    const char* erro) {
    for(uint32_t r=0;r<m;++r) {
        exigir(a[r].buffer==a[0].buffer,erro);
        span(v,a[r],1,2,n,erro);
    }
    const uint64_t passo=m>1 ? ini(a[1])-ini(a[0]) : minimo;
    exigir(m<2 || ini(a[1])>ini(a[0]),erro);
    exigir(passo>=minimo && passo<=0xffffffffu,erro);
    for(uint32_t r=0;r<m;++r)exigir(ini(a[r])==ini(a[0])+uint64_t(r)*passo,erro);
}
// Estados: (indice do acesso) por tarefa, usados na regra de versoes.
struct Papel { std::vector<uint32_t> estados; };
inline uint64_t par(const GrafoHost& g,const TarefaGPU& t,Parametro id,uint64_t padrao=0) {
    return parametro_host(g,t,id,padrao);
}
inline void controles(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,
    const AcessoGPU& tabela,const AcessoGPU& req,uint64_t m) {
    const uint64_t rr=par(g,t,Parametro::PARTES),cols=par(g,t,Parametro::TAMANHO);
    exigir(rr>=1 && rr<=8 && cols>=1 && cols<=131072,"QSA U4 table requires B1-8 and columns<=131072");
    inteiro(v,tabela,1,4,rr*cols,"QSA U4 page table mismatch");ro(v,tabela,"QSA U4 table readonly");
    inteiro(v,req,1,4,m,"token_to_req QSA U4 mismatch");ctl(v,req,"token_to_req QSA U4 readonly");
}
void proj(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=par(g,t,Parametro::M),n=par(g,t,Parametro::N),k=par(g,t,Parametro::K);
    exigir(t.opcode==uint32_t(Opcode::GEMM) && !par(g,t,Parametro::FP8) && !par(g,t,Parametro::ENTRADA_ISOLADA) &&
        ((n==13312 && k==2560) || (n==640 && k==2560) || (n==2560 && k==6144)) && m>=1 && m<=32 &&
        t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio%16==0 && t.inicio<n
        && t.quantidade==16
        ,"QSA U4 BF16 policy0 projection shape/tile mismatch (PTPC policy2 outside U4)");
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    exigir(t.acessos_quantidade==2+rows,"QSA U4 projection accesses mismatch");
    inteiro(v,a[0],1,2,m*k,"QSA U4 projection activation mismatch");
    inteiro(v,a[1],1,2,n*k,"QSA U4 projection weight mismatch");ro(v,a[1],"QSA U4 projection weight readonly");
    distintos(a,3,"QSA U4 projection requires distinct buffers");
    exigir(elems(v,a[2])==m*n,"QSA U4 projection output mismatch");
    for(uint32_t r=0;r<rows;++r) {
        span(v,a[2+r],2,2,16,"QSA U4 projection row mismatch");
        exigir(a[2+r].buffer==a[2].buffer && ini(a[2+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,
            "QSA U4 projection row mismatch");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
void norma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,bool indexer) {
    const uint64_t d=t.quantidade,eps=par(g,t,Parametro::EPS_BITS,0x358637bdu),gemma=par(g,t,Parametro::GEMMA);
    exigir(t.opcode==uint32_t(Opcode::NORMA) && t.acessos_quantidade==4 && (d==128 || d==256) && gemma<=1 &&
        (!indexer || (d==128 && gemma==1 && eps==0x358637bdu)),"QSA U4 norm shape mismatch");
    span(v,a[0],1,2,d,"QSA U4 norm input mismatch");
    exigir(a[1].buffer<v.size() && (v[a[1].buffer].dtype==2 || (!indexer && v[a[1].buffer].dtype==1)),
        "QSA U4 norm weight BF16/F32");
    inteiro(v,a[1],1,v[a[1].buffer].dtype,d,"QSA U4 norm weight mismatch");ro(v,a[1],"QSA U4 norm weight readonly");
    span(v,a[2],2,2,d,"QSA U4 norm output mismatch");span(v,a[3],2,4,1,"QSA U4 norm status mismatch");
    distintos(a,4,"QSA U4 norm requires distinct buffers");
}
void rope(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t d=par(g,t,Parametro::DIM),hq=par(g,t,Parametro::HEADS_Q),hk=par(g,t,Parametro::HEADS_KV),
        cap=par(g,t,Parametro::CONTEXTO),sec=par(g,t,Parametro::GRUPOS),eixo=par(g,t,Parametro::TAMANHO),
        inter=par(g,t,Parametro::ENTRADA_ISOLADA);
    exigir(t.opcode==uint32_t(Opcode::QSA_PREPARAR) &&
        (d==dimensoes_modelo::INDEXADOR_DIM_CABECA || d==dimensoes_modelo::ATENCAO_DIM_CABECA) && hq>=1 && hq<=128 &&
        hk<=dimensoes_modelo::ATENCAO_CABECAS_KV &&
        par(g,t,Parametro::ROTARY)==64 && cap>=1 && cap<=1048576 && inter<=1 && eixo<=0xffffffffu &&
        (sec&255)+((sec>>8)&255)+((sec>>16)&255)==32 && !(sec>>24) && t.acessos_quantidade==(hk?8u:6u),
        "QSA U4 RoPE shape mismatch");
    exigir(a[2].buffer<v.size() && (v[a[2].buffer].dtype==1 || v[a[2].buffer].dtype==2),"QSA U4 RoPE table F32/BF16");
    const uint32_t tab=v[a[2].buffer].dtype;
    span(v,a[0],1,2,hq*d,"QSA U4 RoPE Q mismatch");span(v,a[1],2,2,hq*d,"QSA U4 RoPE Q output mismatch");
    inteiro(v,a[2],1,tab,cap*32,"QSA U4 RoPE cos mismatch");ro(v,a[2],"QSA U4 RoPE cos readonly");
    inteiro(v,a[3],1,tab,cap*32,"QSA U4 RoPE sin mismatch");ro(v,a[3],"QSA U4 RoPE sin readonly");
    span(v,a[4],1,5,eixo?2*eixo+1:1,"QSA U4 RoPE positions mismatch");
    span(v,a[5],2,4,1,"QSA U4 RoPE status mismatch");
    if(hk) {span(v,a[6],1,2,hk*d,"QSA U4 K RoPE mismatch");span(v,a[7],2,2,hk*d,"QSA U4 RoPE K output mismatch");}
    distintos(a,hk?8u:6u,"QSA U4 RoPE requires distinct buffers");
}
void kv(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::QSA_CACHE) && m>=1 && m<=32 && t.acessos_quantidade==5+m &&
        par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::HEADS_KV)==dimensoes_modelo::ATENCAO_CABECAS_KV &&
        par(g,t,Parametro::DIM)==dimensoes_modelo::ATENCAO_DIM_CABECA,
        "QSA U4 K/V store shape mismatch");
    inteiro(v,a[0],1,2,m*dimensoes_modelo::ATENCAO_DIM_KV,"QSA U4 K store mismatch");
    pool(v,a[1],3,16*dimensoes_modelo::ATENCAO_DIM_KV,0,"QSA U4 K pool mismatch");
    pool(v,a[2],3,16*dimensoes_modelo::ATENCAO_DIM_KV,elems(v,a[1]),"QSA U4 V pool mismatch");
    inteiro(v,a[3],1,5,m,"QSA U4 K/V slots mismatch");ctl(v,a[3],"QSA U4 K/V slots readonly");
    inteiro(v,a[4],2,4,m,"QSA U4 K/V status mismatch");
    distintos(a,6,"QSA U4 K/V store requires distinct buffers");
    linhas(v,a+5,uint32_t(m),dimensoes_modelo::ATENCAO_DIM_KV,dimensoes_modelo::ATENCAO_DIM_KV,
        "QSA U4 V rows mismatch");
    p.estados={1,2};
}
void cache(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),pagina=par(g,t,Parametro::PAGINA);
    exigir(t.opcode==uint32_t(Opcode::QSA_CACHE) && m>=1 && m<=32 && t.acessos_quantidade==3+m &&
        pagina>=1 && pagina<=4096,"QSA U4 indexer store shape mismatch");
    pool(v,a[0],3,pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA,0,"QSA U4 indexer pool mismatch");
    inteiro(v,a[1],1,5,m,"QSA U4 indexer slots mismatch");ctl(v,a[1],"QSA U4 indexer slots readonly");
    inteiro(v,a[2],2,4,m,"QSA U4 indexer status mismatch");
    distintos(a,4,"QSA U4 indexer store requires distinct buffers");
    linhas(v,a+3,uint32_t(m),dimensoes_modelo::INDEXADOR_DIM_CABECA,dimensoes_modelo::INDEXADOR_DIM_CABECA,
        "QSA U4 indexer rows mismatch");
    p.estados={0};
}
void pooling(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio;
    exigir(t.opcode==uint32_t(Opcode::QSA_COMPRIMIR) && m>=1 && m<=32 && row<m && t.acessos_quantidade==8 &&
        par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::ROPE_DESLOCAMENTO)<=1,"QSA U4 pooling shape mismatch");
    pool(v,a[0],1,16*dimensoes_modelo::INDEXADOR_DIM_CABECA,0,"QSA U4 raw pool mismatch");
    controles(g,v,t,a[1],a[2],m);
    inteiro(v,a[3],1,5,m,"QSA U4 pooling positions mismatch");ctl(v,a[3],"QSA U4 pooling positions readonly");
    inteiro(v,a[4],1,5,m,"QSA U4 pooling slots mismatch");ctl(v,a[4],"QSA U4 pooling slots readonly");
    span(v,a[5],2,2,dimensoes_modelo::INDEXADOR_DIM_CABECA,"QSA U4 pooled mismatch");
    span(v,a[6],2,5,3,"QSA U4 first positions mismatch");
    span(v,a[7],2,4,1,"QSA U4 pooling status mismatch");
    exigir(ini(a[5])==row*dimensoes_modelo::INDEXADOR_DIM_CABECA && elems(v,a[5])==m*dimensoes_modelo::INDEXADOR_DIM_CABECA &&
        ini(a[6])==row*3 && elems(v,a[6])==m*3 &&
        ini(a[7])==row && elems(v,a[7])==m,"QSA U4 pooling row mismatch");
    distintos(a,8,"QSA U4 pooling requires distinct buffers");
    p.estados={0};
}
void seletor(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio,pagina=par(g,t,Parametro::PAGINA),
        largura=par(g,t,Parametro::SELECIONADOS),gcap=par(g,t,Parametro::GRUPOS);
    // ALARGA-SEL: parte da linha = faixa [K_INICIO, K_INICIO+K_QUANTIDADE) de ids/out (mesmo contrato do device,
    // seletor_fatia); K_QUANTIDADE == 0 = linha inteira. Só a parte com início 0 tem o acesso de erros.
    const uint64_t f0=par(g,t,Parametro::K_INICIO),fq=par(g,t,Parametro::K_QUANTIDADE);
    const bool fatia=fq!=0,erros=!fatia || !f0;const uint64_t q=fatia ? fq:largura;
    exigir(fatia ? largura==2051 && par(g,t,Parametro::ENTRADA_ISOLADA)==1 && f0%4==0 && fq>=512 && f0+fq<=largura &&
                   (f0+fq==largura || (f0+fq)%4==0) : !f0,"QSA selector range (ALARGA-SEL) mismatch");
    exigir(t.opcode==uint32_t(Opcode::QSA_SELECIONAR) && m>=1 && m<=32 && row<m && t.acessos_quantidade==(erros ? 10u:9u) &&
        pagina>=1 && pagina<=1024 && largura>=7 && largura<=2051 && (largura-3)%4==0 && gcap>=1 && gcap<=32768 &&
        par(g,t,Parametro::BUDGET)==2048 && par(g,t,Parametro::COMPRESSAO)==4,"QSA U4 selector shape mismatch");
    span(v,a[0],1,2,dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA,
        "QSA U4 selector query mismatch");
    exigir(ini(a[0])==row*(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA) &&
        elems(v,a[0])==m*(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA),
        "QSA U4 selector query row mismatch");
    pool(v,a[1],1,pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA,0,"QSA U4 compressed pool mismatch");
    controles(g,v,t,a[2],a[3],m);
    inteiro(v,a[4],1,5,m,"QSA U4 selector positions mismatch");ctl(v,a[4],"QSA U4 selector positions readonly");
    inteiro(v,a[5],1,4,par(g,t,Parametro::PARTES),"QSA U4 selector lens mismatch");ctl(v,a[5],"QSA U4 lens readonly");
    // R69c: com ENTRADA_ISOLADA=1 os scores vem das tarefas CORPO 34 (leitura com RAW direto).
    const uint32_t modo_scores=par(g,t,Parametro::ENTRADA_ISOLADA)==1 ? 1:2;
    span(v,a[6],modo_scores,1,gcap,"QSA U4 selector scores mismatch");span(v,a[7],2,5,q,"QSA U4 selector I64 ids mismatch");
    span(v,a[8],2,4,q,"QSA U4 selector output mismatch");
    if(erros)span(v,a[9],2,4,1,"QSA U4 selector errors mismatch");
    exigir(ini(a[6])==row*gcap && elems(v,a[6])==m*gcap && ini(a[7])==row*largura+f0 && elems(v,a[7])==m*largura &&
        ini(a[8])==row*largura+f0 && elems(v,a[8])==m*largura && (!erros || (ini(a[9])==row && elems(v,a[9])==m)),
        "QSA U4 selector row mismatch");
    distintos(a,erros ? 10u:9u,"QSA U4 selector requires distinct buffers");
    p.estados={1};
}
void atencao(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio,largura=par(g,t,Parametro::SELECIONADOS);
    const int32_t h=t.cabeca;
    exigir(t.opcode==uint32_t(Opcode::QSA_ATENDER) && m>=1 && m<=32 && row<m && h>=0 && h<24 &&
        t.acessos_quantidade==(h?7u:8u) && par(g,t,Parametro::HEADS_Q)==24 && par(g,t,Parametro::HEADS_KV)==2 &&
        par(g,t,Parametro::DIM)==256 && par(g,t,Parametro::PAGINA)==16 && largura>=1 && largura<=2051,
        "QSA U4 attention shape mismatch");
    const uint64_t off=(row*24+uint64_t(h))*256;
    span(v,a[0],1,2,256,"QSA U4 attention Q mismatch");
    exigir(ini(a[0])==off && elems(v,a[0])==m*6144,"QSA U4 attention head mismatch");
    pool(v,a[1],1,16*512,0,"QSA U4 attention K pool mismatch");
    pool(v,a[2],1,16*512,elems(v,a[1]),"QSA U4 attention V pool mismatch");
    span(v,a[3],1,4,largura,"QSA U4 attention ids mismatch");
    exigir(ini(a[3])==row*largura && elems(v,a[3])==m*largura,"QSA U4 attention ids row mismatch");
    controles(g,v,t,a[4],a[5],m);
    span(v,a[6],2,2,256,"QSA U4 attention output mismatch");
    exigir(ini(a[6])==off && elems(v,a[6])==m*6144,"QSA U4 attention output head mismatch");
    if(!h) {
        span(v,a[7],2,4,1,"QSA U4 attention status mismatch");
        exigir(ini(a[7])==row && elems(v,a[7])==m,"QSA U4 attention status row mismatch");
    }
    distintos(a,h?7u:8u,"QSA U4 attention requires distinct buffers");
    p.estados={1,2};
}
// R69b: atencao em tarefas split (CORPO 32) + redutor (CORPO 33); mesmos contratos do device
// (qsa_atencao_split.h). Particao do Original: part=ceil(n/(splits*bn))*bn, S=ceil(n/part).
inline bool familia_split_host(uint64_t splits,uint64_t bn) {
    return (splits==64 && (bn==32 || bn==64)) || ((splits==16 || splits==32) && bn==32);
}
inline uint64_t ativos_split_host(uint64_t n,uint64_t splits,uint64_t bn) {
    const uint64_t part=((n+splits*bn-1)/(splits*bn))*bn;return (n+part-1)/part;
}
void atencao_split(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio,w=par(g,t,Parametro::SELECIONADOS),
        splits=par(g,t,Parametro::QSA_KV_SPLITS),bn=par(g,t,Parametro::QSA_BLOCK_N),pp=par(g,t,Parametro::K_INICIO);
    const int32_t kh=t.cabeca;
    exigir(t.opcode==uint32_t(Opcode::QSA_ATENDER) && m>=1 && m<=32 && row<m && kh>=0 && kh<2 &&
        t.acessos_quantidade==9 && par(g,t,Parametro::HEADS_Q)==24 && par(g,t,Parametro::HEADS_KV)==2 &&
        par(g,t,Parametro::DIM)==256 && par(g,t,Parametro::PAGINA)==16 && w==2051 && familia_split_host(splits,bn) &&
        par(g,t,Parametro::EPS_BITS)==0x3d800000u,"QSA split attention shape mismatch");
    const uint64_t S=ativos_split_host(w,splits,bn),bloco=(row*2+uint64_t(kh))*S+pp;
    exigir(pp<S,"QSA split partition outside the Original configuration");
    span(v,a[0],1,2,12*256,"QSA split Q mismatch");
    exigir(ini(a[0])==(row*24+uint64_t(kh)*12)*256 && elems(v,a[0])==m*6144,"QSA split Q group mismatch");
    pool(v,a[1],1,16*512,0,"QSA split K pool mismatch");
    pool(v,a[2],1,16*512,elems(v,a[1]),"QSA split V pool mismatch");
    exigir(elems(v,a[1])/256<=0x7fffffffu,"QSA split K/V pools exceed the int32 row");  // alinhamento 16 B: device
    span(v,a[3],1,4,w,"QSA split ids mismatch");
    exigir(ini(a[3])==row*w && elems(v,a[3])==m*w,"QSA split ids row mismatch");
    controles(g,v,t,a[4],a[5],m);
    span(v,a[6],2,1,12*256,"QSA split partials mismatch");
    exigir(ini(a[6])==bloco*12*256 && elems(v,a[6])==m*2*S*12*256,"QSA split partials range mismatch");
    span(v,a[7],2,1,12,"QSA split maxima mismatch");
    exigir(ini(a[7])==bloco*12 && elems(v,a[7])==m*2*S*12,"QSA split maxima range mismatch");
    span(v,a[8],2,1,12,"QSA split denominators mismatch");
    exigir(ini(a[8])==bloco*12 && elems(v,a[8])==m*2*S*12,"QSA split denominators range mismatch");
    distintos(a,9,"QSA split attention requires distinct buffers");
    p.estados={1,2};
}
void atencao_reduzir(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio,w=par(g,t,Parametro::SELECIONADOS),
        splits=par(g,t,Parametro::QSA_KV_SPLITS),bn=par(g,t,Parametro::QSA_BLOCK_N);
    const int32_t h=t.cabeca;
    exigir(t.opcode==uint32_t(Opcode::QSA_ATENDER) && m>=1 && m<=32 && row<m && h>=0 && h<24 &&
        (t.acessos_quantidade==(h?6u:7u) || t.acessos_quantidade==(h?8u:10u)) &&
        par(g,t,Parametro::HEADS_Q)==24 && par(g,t,Parametro::HEADS_KV)==2 &&
        par(g,t,Parametro::DIM)==256 && par(g,t,Parametro::PAGINA)==16 && w==2051 && familia_split_host(splits,bn),
        "QSA attention reducer shape mismatch");
    const uint64_t S=ativos_split_host(w,splits,bn),g0=(row*2+uint64_t(h/12))*S;
    exigir(S<=33,"QSA attention reducer exceeds 33 partitions");
    span(v,a[0],1,1,S*12*256,"QSA reducer partials mismatch");
    exigir(ini(a[0])==g0*12*256 && elems(v,a[0])==m*2*S*12*256,"QSA reducer partials range mismatch");
    span(v,a[1],1,1,S*12,"QSA reducer maxima mismatch");
    exigir(ini(a[1])==g0*12 && elems(v,a[1])==m*2*S*12,"QSA reducer maxima range mismatch");
    span(v,a[2],1,1,S*12,"QSA reducer denominators mismatch");
    exigir(ini(a[2])==g0*12 && elems(v,a[2])==m*2*S*12,"QSA reducer denominators range mismatch");
    controles(g,v,t,a[3],a[4],m);
    span(v,a[5],2,2,256,"QSA reducer output mismatch");
    exigir(ini(a[5])==(row*24+uint64_t(h))*256 && elems(v,a[5])==m*6144,"QSA reducer output head mismatch");
    if(!h) {
        span(v,a[6],2,4,1,"QSA reducer status mismatch");
        exigir(ini(a[6])==row && elems(v,a[6])==m,"QSA reducer status row mismatch");
    }
    distintos(a,h?6u:7u,"QSA attention reducer requires distinct buffers");
    if(t.acessos_quantidade>(h?6u:7u)) {  // P3-QSA: gate fundido (mesmo contrato do device, reduzir_gate_p3)
        const uint32_t nb=h?6u:7u;
        span(v,a[nb],1,2,256,"QSA reducer fused gate mismatch");
        span(v,a[nb+1],2,2,256,"QSA reducer gated output mismatch");
        exigir(ini(a[nb+1])==ini(a[5]) && elems(v,a[nb+1])==m*6144,"QSA reducer gated head mismatch");
        if(!h) {
            span(v,a[nb+2],2,4,1,"QSA reducer gate status mismatch");
            exigir(ini(a[nb+2])==row && elems(v,a[nb+2])==m,"QSA reducer gate status row mismatch");
        }
        distintos(a,h?8u:10u,"Reducer with fused gate requires distinct buffers");
    }
}
// R69c: score de uma faixa de grupos de uma linha (CORPO 34); mesmo contrato do device (qsa_seletor_tarefas.h).
void score_tile(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio,pagina=par(g,t,Parametro::PAGINA),
        largura=par(g,t,Parametro::SELECIONADOS),gcap=par(g,t,Parametro::GRUPOS),k0=par(g,t,Parametro::K_INICIO),
        tg=par(g,t,Parametro::K_QUANTIDADE);
    // P3-QSA (score intercalado): 6+R acessos (R<=8) em passo constante múltiplo da faixa; mesmo contrato do device.
    const uint32_t na=t.acessos_quantidade;
    exigir(t.opcode==uint32_t(Opcode::QSA_SELECIONAR) && m>=1 && m<=32 && row<m && na>=7 && na<=14 &&
        pagina==4 && largura>=7 && largura<=2051 && gcap>=1 && gcap<=32768 && tg>=1 && tg<=4096 && !(k0%tg) &&
        k0<gcap && par(g,t,Parametro::BUDGET)==2048 && par(g,t,Parametro::COMPRESSAO)==4,
        "QSA range score shape mismatch");
    if(na>7) {
        exigir(tg<=512 && a[7].buffer==a[6].buffer && ini(a[7])>ini(a[6]) && !((ini(a[7])-ini(a[6]))%tg),
               "Interleaved QSA score: step mismatch");
        const uint64_t passo=ini(a[7])-ini(a[6]);
        for(uint32_t r=1;r<na-6;++r) {
            const uint64_t i0=k0+r*passo;
            exigir(i0<gcap && a[6+r].buffer==a[6].buffer && ini(a[6+r])==row*gcap+i0,
                   "Interleaved QSA score: range mismatch");
            span(v,a[6+r],2,1,gcap-i0<tg ? gcap-i0:tg,"Interleaved QSA score: range mismatch");
        }
    }
    const uint64_t n=gcap-k0<tg ? gcap-k0:tg;
    span(v,a[0],1,2,512,"QSA score query mismatch");
    exigir(ini(a[0])==row*512 && elems(v,a[0])==m*512,"QSA score query row mismatch");
    pool(v,a[1],1,pagina*128,0,"QSA score compressed pool mismatch");
    controles(g,v,t,a[2],a[3],m);
    inteiro(v,a[4],1,5,m,"QSA score positions mismatch");ctl(v,a[4],"QSA score positions readonly");
    inteiro(v,a[5],1,4,par(g,t,Parametro::PARTES),"QSA score lens mismatch");ctl(v,a[5],"QSA score lens readonly");
    span(v,a[6],2,1,n,"QSA range scores mismatch");
    exigir(ini(a[6])==row*gcap+k0 && elems(v,a[6])==m*gcap,"QSA scores range mismatch");
    distintos(a,7,"QSA range score requires distinct buffers");
    p.estados={1};
}
void gate(const GrafoHost&,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(t.opcode==uint32_t(Opcode::QSA_ATENDER) && t.acessos_quantidade==4 && t.quantidade==dimensoes_modelo::ATENCAO_DIM,
        "QSA U4 gate shape mismatch");
    span(v,a[0],1,2,dimensoes_modelo::ATENCAO_DIM,"QSA U4 gate input mismatch");
    span(v,a[1],1,2,dimensoes_modelo::ATENCAO_DIM,"QSA U4 gate mismatch");
    span(v,a[2],2,2,dimensoes_modelo::ATENCAO_DIM,"QSA U4 gate output mismatch");
    span(v,a[3],2,4,1,"QSA U4 gate status mismatch");
    distintos(a,4,"QSA U4 gate requires distinct buffers");
}
// U4b (R34): espelho HOST dos CORPOS 30/31 (qsa_composto_device.h). Os valores
// vivos (num_bonus, requests reais, coluna da pagina) so existem no device e
// sao conferidos antes do corpo; aqui: forma, dtype, modo, faixas, readonly e
// buffers distintos. Todos os acessos sao ativacoes/entradas (sem estado).
void draft_posicoes(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=par(g,t,Parametro::M),T=par(g,t,Parametro::TAMANHO),E=par(g,t,Parametro::PARTES);
    exigir(t.opcode==uint32_t(Opcode::COPIAR) && m>=1 && m<=32 && T>=1 && T<=4 && m%T==0 && (E==1 || E==3) &&
        t.requisicao>=0 && uint64_t(t.requisicao)<m/T && t.acessos_quantidade==2*E,
        "QSA U4b draft positions shape mismatch");
    const uint64_t b=uint64_t(t.requisicao);
    exigir(a[0].buffer<v.size() && a[E].buffer<v.size() && a[0].buffer!=a[E].buffer && (E==1 || ini(a[1])>=ini(a[0])),
        "QSA U4b draft positions require distinct source and destination");
    const uint64_t passo=E>1 ? ini(a[1])-ini(a[0]) : m;
    exigir(passo>=m && passo<=0xffffffffu && elems(v,a[0])==E*passo && elems(v,a[E])==E*m,
        "QSA U4b draft positions step/shape mismatch");
    for(uint64_t e=0;e<E;++e) {
        span(v,a[e],1,5,T,"QSA U4b target positions mismatch");
        span(v,a[E+e],2,5,T,"QSA U4b draft positions mismatch");
        exigir(a[e].buffer==a[0].buffer && ini(a[e])==e*passo+b*T && a[E+e].buffer==a[E].buffer &&
            ini(a[E+e])==e*m+b*T,"Draft QSA U4b positions range mismatch");
    }
}
void draft_metadados(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t B=par(g,t,Parametro::M),K=par(g,t,Parametro::K),E=par(g,t,Parametro::PARTES),
        cols=par(g,t,Parametro::TAMANHO);
    exigir(t.opcode==uint32_t(Opcode::COPIAR) && B>=1 && B<=8 && (!K || (K>=2 && K<=4)) && (E==1 || E==3) &&
        cols>=1 && cols<=131072 && par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::COMPRESSAO)==4 &&
        t.requisicao>=0 && uint64_t(t.requisicao)<B && t.acessos_quantidade==8+2*E+(K?1:0),
        "Draft QSA U4b metadata shape mismatch");
    const uint64_t b=uint64_t(t.requisicao),w=K?K:1,o=3+E+(K?1:0);
    span(v,a[0],1,4,1,"Previous draft QSA U4b length mismatch");
    exigir(ini(a[0])==b && elems(v,a[0])==B,"Previous draft QSA U4b length mismatch");
    inteiro(v,a[1],1,4,1,"QSA U4b draft real requests mismatch");ro(v,a[1],"QSA U4b draft real requests readonly");
    span(v,a[2],1,4,cols,"QSA U4b draft table mismatch");ro(v,a[2],"QSA U4b draft table readonly");
    exigir(ini(a[2])==b*cols && elems(v,a[2])==B*cols,"Draft QSA U4b table row mismatch");
    for(uint64_t e=0;e<E;++e) {
        span(v,a[3+e],1,5,w,"QSA U4b draft previous positions mismatch");
        exigir(a[3+e].buffer==a[3].buffer && ini(a[3+e])==e*B*w+b*w && elems(v,a[3])==E*B*w,
            "Draft QSA U4b previous positions range mismatch");
    }
    if(K) {
        span(v,a[3+E],1,4,1,"num_bonus draft QSA U4b mismatch");
        exigir(ini(a[3+E])==b && elems(v,a[3+E])==B,"num_bonus draft QSA U4b mismatch");
    }
    const uint32_t tipos[5]={4,5,4,5,5};
    for(uint64_t i=0;i<5;++i) {
        span(v,a[o+i],2,tipos[i],1,"Draft QSA U4b control mismatch");
        exigir(ini(a[o+i])==b && elems(v,a[o+i])==B,"Draft QSA U4b control mismatch");
    }
    for(uint64_t e=0;e<E;++e) {
        span(v,a[o+5+e],2,5,1,"QSA U4b draft positions mismatch");
        exigir(a[o+5+e].buffer==a[o+5].buffer && ini(a[o+5+e])==e*B+b && elems(v,a[o+5])==E*B,
            "Draft QSA U4b positions range mismatch");
    }
    std::vector<uint32_t> ids={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer};
    if(K)ids.push_back(a[3+E].buffer);
    for(uint64_t i=0;i<6;++i)ids.push_back(a[o+i].buffer);
    for(size_t i=0;i<ids.size();++i)for(size_t j=0;j<i;++j)
        exigir(ids[i]!=ids[j],"Draft QSA U4b metadata requires distinct buffers");
}
// R82: contratos HOST dos CORPOS 35/36 (mesmos do device em qsa_composto_device.h).
inline void norma_fusao(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU& x,
    const AcessoGPU& w,const AcessoGPU& out,const AcessoGPU& st,uint64_t op,uint64_t d,bool indexer) {
    const uint64_t eps=par(g,t,Parametro::EPS_BITS,0x358637bdu),gemma=par(g,t,Parametro::GEMMA);
    exigir((d==128 || d==256) && (op==2 || op==7) && (op!=7 || d==128) && gemma<=1 &&
        (!indexer || (d==128 && gemma==1 && eps==0x358637bdu)),"Fused QSA norm shape mismatch");
    span(v,x,x.modo,2,d,"Fused QSA norm input mismatch");
    exigir(w.buffer<v.size() && (v[w.buffer].dtype==2 || (!indexer && v[w.buffer].dtype==1)),"Fused QSA norm weight BF16/F32");
    inteiro(v,w,1,v[w.buffer].dtype,d,"Fused QSA norm weight mismatch");ro(v,w,"Fused QSA norm weight readonly");
    span(v,out,2,2,d,"Fused QSA norm output mismatch");span(v,st,2,4,1,"Fused QSA norm status mismatch");
}
inline void rope_fusao(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU& x,
    const AcessoGPU& out,const AcessoGPU& cs,const AcessoGPU& sn,const AcessoGPU& pos,const AcessoGPU* st,uint64_t eixo,
    uint64_t pos_n,uint64_t h) {
    const uint64_t d=par(g,t,Parametro::DIM),hq=par(g,t,Parametro::HEADS_Q),hk=par(g,t,Parametro::HEADS_KV),
        cap=par(g,t,Parametro::CONTEXTO),sec=par(g,t,Parametro::GRUPOS),inter=par(g,t,Parametro::ENTRADA_ISOLADA);
    exigir((d==dimensoes_modelo::INDEXADOR_DIM_CABECA || d==dimensoes_modelo::ATENCAO_DIM_CABECA) && hq>=1 && hq<=128 &&
        hk<=dimensoes_modelo::ATENCAO_CABECAS_KV && h<hq+hk && par(g,t,Parametro::ROTARY)==64 && cap>=1 &&
        cap<=1048576 && inter<=1 && eixo<=0xffffffffu && (sec&255)+((sec>>8)&255)+((sec>>16)&255)==32 && !(sec>>24) &&
        (eixo?2*eixo+1:1)<=pos_n && ((h==0)==(st!=nullptr)),"Fused QSA RoPE shape mismatch");
    const uint64_t hl=h<hq ? h:h-hq;
    exigir(cs.buffer<v.size() && (v[cs.buffer].dtype==1 || v[cs.buffer].dtype==2),"Fused QSA RoPE table F32/BF16");
    const uint32_t tab=v[cs.buffer].dtype;
    span(v,x,x.modo,2,d,"Fused QSA RoPE input mismatch");span(v,out,2,2,d,"Fused QSA RoPE output mismatch");
    exigir(ini(x)>=hl*d && ini(out)>=hl*d,"Fused QSA RoPE head out of range");
    inteiro(v,cs,1,tab,cap*32,"Fused QSA RoPE cos mismatch");ro(v,cs,"Fused QSA RoPE cos readonly");
    inteiro(v,sn,1,tab,cap*32,"fused QSA RoPE sin mismatch");ro(v,sn,"fused QSA RoPE sin readonly");
    span(v,pos,pos.modo,5,pos_n,"Fused QSA RoPE positions mismatch");
    if(st)span(v,*st,2,4,1,"Fused QSA RoPE status mismatch");
}
void pooling_unico(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p);
void pooling_preparado(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    if(t.acessos_quantidade!=15) { pooling_unico(g,v,t,a,p);return; }  // ALARGA-POOL: a cadeia do índice da camada
    exigir(t.opcode==uint32_t(Opcode::QSA_COMPRIMIR) && t.acessos_quantidade==15 && par(g,t,Parametro::DIM)==128 &&
        par(g,t,Parametro::HEADS_Q)==1 && !par(g,t,Parametro::HEADS_KV),"QSA prepared pooling shape mismatch");
    TarefaGPU tp=t;tp.acessos_quantidade=8;
    pooling(g,v,tp,a,p);
    exigir(ini(a[9])==uint64_t(t.inicio)*128 && elems(v,a[9])==elems(v,a[5]) && ini(a[13])==uint64_t(t.inicio)*128 &&
        elems(v,a[13])==elems(v,a[5]) && ini(a[10])==t.inicio && elems(v,a[10])==elems(v,a[7]) &&
        ini(a[14])==t.inicio && elems(v,a[14])==elems(v,a[7]),"QSA prepared pooling row mismatch");
    norma_fusao(g,v,t,a[5],a[8],a[9],a[10],7,128,true);
    rope_fusao(g,v,t,a[9],a[13],a[11],a[12],a[6],a+14,par(g,t,Parametro::K_QUANTIDADE),3,0);
    distintos(a,15,"QSA prepared pooling requires distinct buffers");
    p.estados={0};
}
// ALARGA-POOL: contrato HOST do CORPO 35 com 19+M acessos (mesmo do device em qsa_pooling_unico.h; o da linha tem
// 15 acessos). Acessos: [0] raw (estado),
// [1] slot_mapping, [2] status raw, [3] tabela, [4] token_to_req, [5] posições, [6] slots comprimidos, [7] pooled,
// [8] primeiras posições, [9] status pooling, [10] peso k_layernorm, [11] pooled_norm, [12] status norma, [13] cos,
// [14] sin, [15] pooled_rope, [16] status RoPE, [17] comprimido (estado), [18] status comprimido, [19..] index_qk.
// Os dois pools são estados com um writer só (esta tarefa); leitores posteriores (score) por dependência direta.
void pooling_unico(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),cap=par(g,t,Parametro::CONTEXTO),sec=par(g,t,Parametro::GRUPOS),
        inter=par(g,t,Parametro::ENTRADA_ISOLADA);
    exigir(t.opcode==uint32_t(Opcode::QSA_COMPRIMIR) && m>=1 && m<=32 && t.acessos_quantidade==19+m &&
        par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::ROPE_DESLOCAMENTO)<=1 && par(g,t,Parametro::DIM)==128 &&
        par(g,t,Parametro::HEADS_Q)==1 && !par(g,t,Parametro::HEADS_KV) && par(g,t,Parametro::K_QUANTIDADE)<=1 &&
        par(g,t,Parametro::EPS_BITS,0x358637bdu)==0x358637bdu && par(g,t,Parametro::GEMMA)==1 &&
        par(g,t,Parametro::ROTARY)==64 && cap>=1 && cap<=1048576 && inter<=1 && !(sec>>24) &&
        (sec&255)+((sec>>8)&255)+((sec>>16)&255)==32,"QSA single pooling shape mismatch");
    distintos(a,19,"QSA single pooling requires distinct buffers");
    pool(v,a[0],3,16*128,0,"QSA raw pool (single pooling) mismatch");
    inteiro(v,a[1],1,5,m,"QSA raw slots (single pooling) mismatch");ctl(v,a[1],"QSA raw slots (single pooling) readonly");
    inteiro(v,a[2],2,4,m,"QSA raw status (single pooling) mismatch");
    controles(g,v,t,a[3],a[4],m);
    inteiro(v,a[5],1,5,m,"QSA positions (single pooling) mismatch");ctl(v,a[5],"QSA positions (single pooling) readonly");
    inteiro(v,a[6],1,5,m,"QSA compressed slots (single pooling) mismatch");
    ctl(v,a[6],"QSA compressed slots (single pooling) readonly");
    inteiro(v,a[7],2,2,m*128,"QSA pooled (single pooling) mismatch");
    inteiro(v,a[8],2,5,m*3,"QSA first positions (single pooling) mismatch");
    inteiro(v,a[9],2,4,m,"QSA pooling status (single pooling) mismatch");
    inteiro(v,a[10],1,2,128,"QSA k_layernorm weight (single pooling) mismatch");
    ro(v,a[10],"QSA k_layernorm weight (single pooling) readonly");
    inteiro(v,a[11],2,2,m*128,"QSA pooled norm (single pooling) mismatch");
    inteiro(v,a[12],2,4,m,"QSA norm status (single pooling) mismatch");
    exigir(a[13].buffer<v.size() && (v[a[13].buffer].dtype==1 || v[a[13].buffer].dtype==2),
        "QSA RoPE table (single pooling) F32/BF16");
    const uint32_t tab=v[a[13].buffer].dtype;
    inteiro(v,a[13],1,tab,cap*32,"QSA cos (single pooling) mismatch");ro(v,a[13],"QSA cos (single pooling) readonly");
    inteiro(v,a[14],1,tab,cap*32,"QSA sin (single pooling) mismatch");ro(v,a[14],"QSA sin (single pooling) readonly");
    inteiro(v,a[15],2,2,m*128,"QSA pooled RoPE (single pooling) mismatch");
    inteiro(v,a[16],2,4,m,"QSA RoPE status (single pooling) mismatch");
    pool(v,a[17],3,4*128,0,"QSA compressed pool (single pooling) mismatch");
    inteiro(v,a[18],2,4,m,"Compressed QSA status (single pooling) mismatch");
    linhas(v,a+19,uint32_t(m),128,128,"QSA index_qk rows (single pooling) mismatch");
    for(uint32_t i=0;i<19;++i)exigir(a[i].buffer!=a[19].buffer,"QSA single pooling requires distinct buffers");
    p.estados={0,17};
}
void norma_rope(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t d=par(g,t,Parametro::DIM);
    exigir(t.opcode==uint32_t(Opcode::NORMA) && t.cabeca>=0 && t.quantidade==d &&
        t.acessos_quantidade==(t.cabeca ? 8u:9u) && a[0].modo==1 && a[6].modo==1,"QSA norm+RoPE shape mismatch");
    ctl(v,a[6],"QSA norm+RoPE positions readonly");
    norma_fusao(g,v,t,a[0],a[1],a[2],a[3],par(g,t,Parametro::K),d,false);
    rope_fusao(g,v,t,a[2],a[7],a[4],a[5],a[6],t.cabeca ? nullptr:a+8,par(g,t,Parametro::TAMANHO),qtd(a[6]),
        uint64_t(t.cabeca));
    distintos(a,t.cabeca ? 8u:9u,"QSA norm+RoPE requires distinct buffers");
}
inline bool corpo_u4(uint64_t corpo) { return corpo>=20 && corpo<=39; }
// Contrato por tarefa QSA; 30/31 = U4b (so com a saida U6), demais 30..39 reservados e recusados.
void tarefa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    switch(par(g,t,Parametro::CORPO)) {
    case 20: proj(g,v,t,a);return;
    case 21: norma(g,v,t,a,false);return;
    case 22: norma(g,v,t,a,true);return;
    case 23: rope(g,v,t,a);return;
    case 24: kv(g,v,t,a,p);return;
    case 25: cache(g,v,t,a,p);return;
    case 26: pooling(g,v,t,a,p);return;
    case 27: seletor(g,v,t,a,p);return;
    case 28: atencao(g,v,t,a,p);return;
    case 29: gate(g,v,t,a);return;
    case 32: atencao_split(g,v,t,a,p);return;
    case 33: atencao_reduzir(g,v,t,a);return;
    case 34: score_tile(g,v,t,a,p);return;
    case 35: pooling_preparado(g,v,t,a,p);return;
    case 36: norma_rope(g,v,t,a);return;
    case 30: draft_posicoes(g,v,t,a);return;
    case 31: draft_metadados(g,v,t,a);return;
    default: exigir(false,"QSA U4 task without explicit contract (CORPO 32..39 reserved)");
    }
}
}  // namespace qsa_composto_host
// R33: o laco admitir_u4_composto virou o despacho unico admitir_composto
// (admissao_composta.h); qsa_composto_host::tarefa e o contrato da faixa 20..39.
