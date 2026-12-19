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
    exigir(rr>=1 && rr<=8 && cols>=1 && cols<=131072,"Tabela QSA U4 exige B1-8 e colunas<=131072");
    inteiro(v,tabela,1,4,rr*cols,"Tabela de paginas QSA U4 divergente");ro(v,tabela,"Tabela QSA U4 readonly");
    inteiro(v,req,1,4,m,"token_to_req QSA U4 divergente");ctl(v,req,"token_to_req QSA U4 readonly");
}
void proj(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=par(g,t,Parametro::M),n=par(g,t,Parametro::N),k=par(g,t,Parametro::K);
    exigir(t.opcode==uint32_t(Opcode::GEMM) && !par(g,t,Parametro::FP8) && !par(g,t,Parametro::ENTRADA_ISOLADA) &&
        ((n==13312 && k==2560) || (n==640 && k==2560) || (n==2560 && k==6144)) && m>=1 && m<=32 &&
        t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio%16==0 && t.inicio<n
        && t.quantidade==16
        ,"Projecao QSA U4 BF16 policy0 forma/tile divergente (PTPC policy2 fora do U4)");
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    exigir(t.acessos_quantidade==2+rows,"Projecao QSA U4 acessos divergentes");
    inteiro(v,a[0],1,2,m*k,"Ativacao projecao QSA U4 divergente");
    inteiro(v,a[1],1,2,n*k,"Peso projecao QSA U4 divergente");ro(v,a[1],"Peso projecao QSA U4 readonly");
    distintos(a,3,"Projecao QSA U4 exige buffers distintos");
    exigir(elems(v,a[2])==m*n,"Saida projecao QSA U4 divergente");
    for(uint32_t r=0;r<rows;++r) {
        span(v,a[2+r],2,2,16,"Linha projecao QSA U4 divergente");
        exigir(a[2+r].buffer==a[2].buffer && ini(a[2+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,
            "Linha projecao QSA U4 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
void norma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,bool indexer) {
    const uint64_t d=t.quantidade,eps=par(g,t,Parametro::EPS_BITS,0x358637bdu),gemma=par(g,t,Parametro::GEMMA);
    exigir(t.opcode==uint32_t(Opcode::NORMA) && t.acessos_quantidade==4 && (d==128 || d==256) && gemma<=1 &&
        (!indexer || (d==128 && gemma==1 && eps==0x358637bdu)),"Norma QSA U4 forma divergente");
    span(v,a[0],1,2,d,"Entrada norma QSA U4 divergente");
    exigir(a[1].buffer<v.size() && (v[a[1].buffer].dtype==2 || (!indexer && v[a[1].buffer].dtype==1)),
        "Peso norma QSA U4 BF16/F32");
    inteiro(v,a[1],1,v[a[1].buffer].dtype,d,"Peso norma QSA U4 divergente");ro(v,a[1],"Peso norma QSA U4 readonly");
    span(v,a[2],2,2,d,"Saida norma QSA U4 divergente");span(v,a[3],2,4,1,"Status norma QSA U4 divergente");
    distintos(a,4,"Norma QSA U4 exige buffers distintos");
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
        "RoPE QSA U4 forma divergente");
    exigir(a[2].buffer<v.size() && (v[a[2].buffer].dtype==1 || v[a[2].buffer].dtype==2),"Tabela RoPE QSA U4 F32/BF16");
    const uint32_t tab=v[a[2].buffer].dtype;
    span(v,a[0],1,2,hq*d,"Q RoPE QSA U4 divergente");span(v,a[1],2,2,hq*d,"Saida Q RoPE QSA U4 divergente");
    inteiro(v,a[2],1,tab,cap*32,"cos RoPE QSA U4 divergente");ro(v,a[2],"cos RoPE QSA U4 readonly");
    inteiro(v,a[3],1,tab,cap*32,"sin RoPE QSA U4 divergente");ro(v,a[3],"sin RoPE QSA U4 readonly");
    span(v,a[4],1,5,eixo?2*eixo+1:1,"Posicoes RoPE QSA U4 divergentes");
    span(v,a[5],2,4,1,"Status RoPE QSA U4 divergente");
    if(hk) {span(v,a[6],1,2,hk*d,"K RoPE QSA U4 divergente");span(v,a[7],2,2,hk*d,"Saida K RoPE QSA U4 divergente");}
    distintos(a,hk?8u:6u,"RoPE QSA U4 exige buffers distintos");
}
void kv(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::QSA_CACHE) && m>=1 && m<=32 && t.acessos_quantidade==5+m &&
        par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::HEADS_KV)==dimensoes_modelo::ATENCAO_CABECAS_KV &&
        par(g,t,Parametro::DIM)==dimensoes_modelo::ATENCAO_DIM_CABECA,
        "Store K/V QSA U4 forma divergente");
    inteiro(v,a[0],1,2,m*dimensoes_modelo::ATENCAO_DIM_KV,"K store QSA U4 divergente");
    pool(v,a[1],3,16*dimensoes_modelo::ATENCAO_DIM_KV,0,"Pool K QSA U4 divergente");
    pool(v,a[2],3,16*dimensoes_modelo::ATENCAO_DIM_KV,elems(v,a[1]),"Pool V QSA U4 divergente");
    inteiro(v,a[3],1,5,m,"Slots K/V QSA U4 divergentes");ctl(v,a[3],"Slots K/V QSA U4 readonly");
    inteiro(v,a[4],2,4,m,"Status K/V QSA U4 divergente");
    distintos(a,6,"Store K/V QSA U4 exige buffers distintos");
    linhas(v,a+5,uint32_t(m),dimensoes_modelo::ATENCAO_DIM_KV,dimensoes_modelo::ATENCAO_DIM_KV,
        "Linhas V QSA U4 divergentes");
    p.estados={1,2};
}
void cache(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),pagina=par(g,t,Parametro::PAGINA);
    exigir(t.opcode==uint32_t(Opcode::QSA_CACHE) && m>=1 && m<=32 && t.acessos_quantidade==3+m &&
        pagina>=1 && pagina<=4096,"Store indexer QSA U4 forma divergente");
    pool(v,a[0],3,pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA,0,"Pool indexer QSA U4 divergente");
    inteiro(v,a[1],1,5,m,"Slots indexer QSA U4 divergentes");ctl(v,a[1],"Slots indexer QSA U4 readonly");
    inteiro(v,a[2],2,4,m,"Status indexer QSA U4 divergente");
    distintos(a,4,"Store indexer QSA U4 exige buffers distintos");
    linhas(v,a+3,uint32_t(m),dimensoes_modelo::INDEXADOR_DIM_CABECA,dimensoes_modelo::INDEXADOR_DIM_CABECA,
        "Linhas indexer QSA U4 divergentes");
    p.estados={0};
}
void pooling(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio;
    exigir(t.opcode==uint32_t(Opcode::QSA_COMPRIMIR) && m>=1 && m<=32 && row<m && t.acessos_quantidade==8 &&
        par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::ROPE_DESLOCAMENTO)<=1,"Pooling QSA U4 forma divergente");
    pool(v,a[0],1,16*dimensoes_modelo::INDEXADOR_DIM_CABECA,0,"Pool raw QSA U4 divergente");
    controles(g,v,t,a[1],a[2],m);
    inteiro(v,a[3],1,5,m,"Posicoes pooling QSA U4 divergentes");ctl(v,a[3],"Posicoes pooling QSA U4 readonly");
    inteiro(v,a[4],1,5,m,"Slots pooling QSA U4 divergentes");ctl(v,a[4],"Slots pooling QSA U4 readonly");
    span(v,a[5],2,2,dimensoes_modelo::INDEXADOR_DIM_CABECA,"Pooled QSA U4 divergente");
    span(v,a[6],2,5,3,"Primeiras posicoes QSA U4 divergentes");
    span(v,a[7],2,4,1,"Status pooling QSA U4 divergente");
    exigir(ini(a[5])==row*dimensoes_modelo::INDEXADOR_DIM_CABECA && elems(v,a[5])==m*dimensoes_modelo::INDEXADOR_DIM_CABECA &&
        ini(a[6])==row*3 && elems(v,a[6])==m*3 &&
        ini(a[7])==row && elems(v,a[7])==m,"Linha pooling QSA U4 divergente");
    distintos(a,8,"Pooling QSA U4 exige buffers distintos");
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
                   (f0+fq==largura || (f0+fq)%4==0) : !f0,"Faixa do seletor QSA (ALARGA-SEL) divergente");
    exigir(t.opcode==uint32_t(Opcode::QSA_SELECIONAR) && m>=1 && m<=32 && row<m && t.acessos_quantidade==(erros ? 10u:9u) &&
        pagina>=1 && pagina<=1024 && largura>=7 && largura<=2051 && (largura-3)%4==0 && gcap>=1 && gcap<=32768 &&
        par(g,t,Parametro::BUDGET)==2048 && par(g,t,Parametro::COMPRESSAO)==4,"Seletor QSA U4 forma divergente");
    span(v,a[0],1,2,dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA,
        "Query seletor QSA U4 divergente");
    exigir(ini(a[0])==row*(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA) &&
        elems(v,a[0])==m*(dimensoes_modelo::INDEXADOR_CABECAS*dimensoes_modelo::INDEXADOR_DIM_CABECA),
        "Linha query seletor QSA U4 divergente");
    pool(v,a[1],1,pagina*dimensoes_modelo::INDEXADOR_DIM_CABECA,0,"Pool comprimido QSA U4 divergente");
    controles(g,v,t,a[2],a[3],m);
    inteiro(v,a[4],1,5,m,"Posicoes seletor QSA U4 divergentes");ctl(v,a[4],"Posicoes seletor QSA U4 readonly");
    inteiro(v,a[5],1,4,par(g,t,Parametro::PARTES),"Lens seletor QSA U4 divergentes");ctl(v,a[5],"Lens QSA U4 readonly");
    // R69c: com ENTRADA_ISOLADA=1 os scores vem das tarefas CORPO 34 (leitura com RAW direto).
    const uint32_t modo_scores=par(g,t,Parametro::ENTRADA_ISOLADA)==1 ? 1:2;
    span(v,a[6],modo_scores,1,gcap,"Scores seletor QSA U4 divergentes");span(v,a[7],2,5,q,"Ids I64 seletor QSA U4 divergentes");
    span(v,a[8],2,4,q,"Saida seletor QSA U4 divergente");
    if(erros)span(v,a[9],2,4,1,"Erros seletor QSA U4 divergentes");
    exigir(ini(a[6])==row*gcap && elems(v,a[6])==m*gcap && ini(a[7])==row*largura+f0 && elems(v,a[7])==m*largura &&
        ini(a[8])==row*largura+f0 && elems(v,a[8])==m*largura && (!erros || (ini(a[9])==row && elems(v,a[9])==m)),
        "Linha seletor QSA U4 divergente");
    distintos(a,erros ? 10u:9u,"Seletor QSA U4 exige buffers distintos");
    p.estados={1};
}
void atencao(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=par(g,t,Parametro::M),row=t.inicio,largura=par(g,t,Parametro::SELECIONADOS);
    const int32_t h=t.cabeca;
    exigir(t.opcode==uint32_t(Opcode::QSA_ATENDER) && m>=1 && m<=32 && row<m && h>=0 && h<24 &&
        t.acessos_quantidade==(h?7u:8u) && par(g,t,Parametro::HEADS_Q)==24 && par(g,t,Parametro::HEADS_KV)==2 &&
        par(g,t,Parametro::DIM)==256 && par(g,t,Parametro::PAGINA)==16 && largura>=1 && largura<=2051,
        "Atencao QSA U4 forma divergente");
    const uint64_t off=(row*24+uint64_t(h))*256;
    span(v,a[0],1,2,256,"Q atencao QSA U4 divergente");
    exigir(ini(a[0])==off && elems(v,a[0])==m*6144,"Head atencao QSA U4 divergente");
    pool(v,a[1],1,16*512,0,"Pool K atencao QSA U4 divergente");
    pool(v,a[2],1,16*512,elems(v,a[1]),"Pool V atencao QSA U4 divergente");
    span(v,a[3],1,4,largura,"Ids atencao QSA U4 divergentes");
    exigir(ini(a[3])==row*largura && elems(v,a[3])==m*largura,"Linha ids atencao QSA U4 divergente");
    controles(g,v,t,a[4],a[5],m);
    span(v,a[6],2,2,256,"Saida atencao QSA U4 divergente");
    exigir(ini(a[6])==off && elems(v,a[6])==m*6144,"Head saida atencao QSA U4 divergente");
    if(!h) {
        span(v,a[7],2,4,1,"Status atencao QSA U4 divergente");
        exigir(ini(a[7])==row && elems(v,a[7])==m,"Linha status atencao QSA U4 divergente");
    }
    distintos(a,h?7u:8u,"Atencao QSA U4 exige buffers distintos");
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
        par(g,t,Parametro::EPS_BITS)==0x3d800000u,"Atencao split QSA forma divergente");
    const uint64_t S=ativos_split_host(w,splits,bn),bloco=(row*2+uint64_t(kh))*S+pp;
    exigir(pp<S,"Particao split QSA fora da configuracao Original");
    span(v,a[0],1,2,12*256,"Q split QSA divergente");
    exigir(ini(a[0])==(row*24+uint64_t(kh)*12)*256 && elems(v,a[0])==m*6144,"Grupo Q split QSA divergente");
    pool(v,a[1],1,16*512,0,"Pool K split QSA divergente");
    pool(v,a[2],1,16*512,elems(v,a[1]),"Pool V split QSA divergente");
    exigir(elems(v,a[1])/256<=0x7fffffffu,"Pools K/V split QSA excedem a linha int32");  // alinhamento 16 B: device
    span(v,a[3],1,4,w,"Ids split QSA divergentes");
    exigir(ini(a[3])==row*w && elems(v,a[3])==m*w,"Linha ids split QSA divergente");
    controles(g,v,t,a[4],a[5],m);
    span(v,a[6],2,1,12*256,"Parciais split QSA divergentes");
    exigir(ini(a[6])==bloco*12*256 && elems(v,a[6])==m*2*S*12*256,"Faixa parciais split QSA divergente");
    span(v,a[7],2,1,12,"Maximos split QSA divergentes");
    exigir(ini(a[7])==bloco*12 && elems(v,a[7])==m*2*S*12,"Faixa maximos split QSA divergente");
    span(v,a[8],2,1,12,"Denominadores split QSA divergentes");
    exigir(ini(a[8])==bloco*12 && elems(v,a[8])==m*2*S*12,"Faixa denominadores split QSA divergente");
    distintos(a,9,"Atencao split QSA exige buffers distintos");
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
        "Redutor atencao QSA forma divergente");
    const uint64_t S=ativos_split_host(w,splits,bn),g0=(row*2+uint64_t(h/12))*S;
    exigir(S<=33,"Redutor atencao QSA excede 33 particoes");
    span(v,a[0],1,1,S*12*256,"Parciais redutor QSA divergentes");
    exigir(ini(a[0])==g0*12*256 && elems(v,a[0])==m*2*S*12*256,"Faixa parciais redutor QSA divergente");
    span(v,a[1],1,1,S*12,"Maximos redutor QSA divergentes");
    exigir(ini(a[1])==g0*12 && elems(v,a[1])==m*2*S*12,"Faixa maximos redutor QSA divergente");
    span(v,a[2],1,1,S*12,"Denominadores redutor QSA divergentes");
    exigir(ini(a[2])==g0*12 && elems(v,a[2])==m*2*S*12,"Faixa denominadores redutor QSA divergente");
    controles(g,v,t,a[3],a[4],m);
    span(v,a[5],2,2,256,"Saida redutor QSA divergente");
    exigir(ini(a[5])==(row*24+uint64_t(h))*256 && elems(v,a[5])==m*6144,"Head saida redutor QSA divergente");
    if(!h) {
        span(v,a[6],2,4,1,"Status redutor QSA divergente");
        exigir(ini(a[6])==row && elems(v,a[6])==m,"Linha status redutor QSA divergente");
    }
    distintos(a,h?6u:7u,"Redutor atencao QSA exige buffers distintos");
    if(t.acessos_quantidade>(h?6u:7u)) {  // P3-QSA: gate fundido (mesmo contrato do device, reduzir_gate_p3)
        const uint32_t nb=h?6u:7u;
        span(v,a[nb],1,2,256,"Gate fundido redutor QSA divergente");
        span(v,a[nb+1],2,2,256,"Saida gated redutor QSA divergente");
        exigir(ini(a[nb+1])==ini(a[5]) && elems(v,a[nb+1])==m*6144,"Head gated redutor QSA divergente");
        if(!h) {
            span(v,a[nb+2],2,4,1,"Status gate redutor QSA divergente");
            exigir(ini(a[nb+2])==row && elems(v,a[nb+2])==m,"Linha status gate redutor QSA divergente");
        }
        distintos(a,h?8u:10u,"Redutor com gate fundido exige buffers distintos");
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
        "Score QSA em faixa forma divergente");
    if(na>7) {
        exigir(tg<=512 && a[7].buffer==a[6].buffer && ini(a[7])>ini(a[6]) && !((ini(a[7])-ini(a[6]))%tg),
               "Score QSA intercalado: passo divergente");
        const uint64_t passo=ini(a[7])-ini(a[6]);
        for(uint32_t r=1;r<na-6;++r) {
            const uint64_t i0=k0+r*passo;
            exigir(i0<gcap && a[6+r].buffer==a[6].buffer && ini(a[6+r])==row*gcap+i0,
                   "Score QSA intercalado: faixa divergente");
            span(v,a[6+r],2,1,gcap-i0<tg ? gcap-i0:tg,"Score QSA intercalado: faixa divergente");
        }
    }
    const uint64_t n=gcap-k0<tg ? gcap-k0:tg;
    span(v,a[0],1,2,512,"Query score QSA divergente");
    exigir(ini(a[0])==row*512 && elems(v,a[0])==m*512,"Linha query score QSA divergente");
    pool(v,a[1],1,pagina*128,0,"Pool comprimido score QSA divergente");
    controles(g,v,t,a[2],a[3],m);
    inteiro(v,a[4],1,5,m,"Posicoes score QSA divergentes");ctl(v,a[4],"Posicoes score QSA readonly");
    inteiro(v,a[5],1,4,par(g,t,Parametro::PARTES),"Lens score QSA divergentes");ctl(v,a[5],"Lens score QSA readonly");
    span(v,a[6],2,1,n,"Scores da faixa QSA divergentes");
    exigir(ini(a[6])==row*gcap+k0 && elems(v,a[6])==m*gcap,"Faixa scores QSA divergente");
    distintos(a,7,"Score QSA em faixa exige buffers distintos");
    p.estados={1};
}
void gate(const GrafoHost&,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(t.opcode==uint32_t(Opcode::QSA_ATENDER) && t.acessos_quantidade==4 && t.quantidade==dimensoes_modelo::ATENCAO_DIM,
        "Gate QSA U4 forma divergente");
    span(v,a[0],1,2,dimensoes_modelo::ATENCAO_DIM,"Entrada gate QSA U4 divergente");
    span(v,a[1],1,2,dimensoes_modelo::ATENCAO_DIM,"Gate QSA U4 divergente");
    span(v,a[2],2,2,dimensoes_modelo::ATENCAO_DIM,"Saida gate QSA U4 divergente");
    span(v,a[3],2,4,1,"Status gate QSA U4 divergente");
    distintos(a,4,"Gate QSA U4 exige buffers distintos");
}
// U4b (R34): espelho HOST dos CORPOS 30/31 (qsa_composto_device.h). Os valores
// vivos (num_bonus, requests reais, coluna da pagina) so existem no device e
// sao conferidos antes do corpo; aqui: forma, dtype, modo, faixas, readonly e
// buffers distintos. Todos os acessos sao ativacoes/entradas (sem estado).
void draft_posicoes(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=par(g,t,Parametro::M),T=par(g,t,Parametro::TAMANHO),E=par(g,t,Parametro::PARTES);
    exigir(t.opcode==uint32_t(Opcode::COPIAR) && m>=1 && m<=32 && T>=1 && T<=4 && m%T==0 && (E==1 || E==3) &&
        t.requisicao>=0 && uint64_t(t.requisicao)<m/T && t.acessos_quantidade==2*E,
        "Posicoes draft QSA U4b forma divergente");
    const uint64_t b=uint64_t(t.requisicao);
    exigir(a[0].buffer<v.size() && a[E].buffer<v.size() && a[0].buffer!=a[E].buffer && (E==1 || ini(a[1])>=ini(a[0])),
        "Posicoes draft QSA U4b exige origem e destino distintos");
    const uint64_t passo=E>1 ? ini(a[1])-ini(a[0]) : m;
    exigir(passo>=m && passo<=0xffffffffu && elems(v,a[0])==E*passo && elems(v,a[E])==E*m,
        "Posicoes draft QSA U4b passo/forma divergente");
    for(uint64_t e=0;e<E;++e) {
        span(v,a[e],1,5,T,"Posicoes target QSA U4b divergentes");
        span(v,a[E+e],2,5,T,"Posicoes draft QSA U4b divergentes");
        exigir(a[e].buffer==a[0].buffer && ini(a[e])==e*passo+b*T && a[E+e].buffer==a[E].buffer &&
            ini(a[E+e])==e*m+b*T,"Faixa de posicoes draft QSA U4b divergente");
    }
}
void draft_metadados(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t B=par(g,t,Parametro::M),K=par(g,t,Parametro::K),E=par(g,t,Parametro::PARTES),
        cols=par(g,t,Parametro::TAMANHO);
    exigir(t.opcode==uint32_t(Opcode::COPIAR) && B>=1 && B<=8 && (!K || (K>=2 && K<=4)) && (E==1 || E==3) &&
        cols>=1 && cols<=131072 && par(g,t,Parametro::PAGINA)==16 && par(g,t,Parametro::COMPRESSAO)==4 &&
        t.requisicao>=0 && uint64_t(t.requisicao)<B && t.acessos_quantidade==8+2*E+(K?1:0),
        "Metadados draft QSA U4b forma divergente");
    const uint64_t b=uint64_t(t.requisicao),w=K?K:1,o=3+E+(K?1:0);
    span(v,a[0],1,4,1,"Comprimento anterior draft QSA U4b divergente");
    exigir(ini(a[0])==b && elems(v,a[0])==B,"Comprimento anterior draft QSA U4b divergente");
    inteiro(v,a[1],1,4,1,"Requests reais draft QSA U4b divergentes");ro(v,a[1],"Requests reais draft QSA U4b readonly");
    span(v,a[2],1,4,cols,"Tabela draft QSA U4b divergente");ro(v,a[2],"Tabela draft QSA U4b readonly");
    exigir(ini(a[2])==b*cols && elems(v,a[2])==B*cols,"Linha da tabela draft QSA U4b divergente");
    for(uint64_t e=0;e<E;++e) {
        span(v,a[3+e],1,5,w,"Posicoes anteriores draft QSA U4b divergentes");
        exigir(a[3+e].buffer==a[3].buffer && ini(a[3+e])==e*B*w+b*w && elems(v,a[3])==E*B*w,
            "Faixa de posicoes anteriores draft QSA U4b divergente");
    }
    if(K) {
        span(v,a[3+E],1,4,1,"num_bonus draft QSA U4b divergente");
        exigir(ini(a[3+E])==b && elems(v,a[3+E])==B,"num_bonus draft QSA U4b divergente");
    }
    const uint32_t tipos[5]={4,5,4,5,5};
    for(uint64_t i=0;i<5;++i) {
        span(v,a[o+i],2,tipos[i],1,"Controle draft QSA U4b divergente");
        exigir(ini(a[o+i])==b && elems(v,a[o+i])==B,"Controle draft QSA U4b divergente");
    }
    for(uint64_t e=0;e<E;++e) {
        span(v,a[o+5+e],2,5,1,"Posicoes draft QSA U4b divergentes");
        exigir(a[o+5+e].buffer==a[o+5].buffer && ini(a[o+5+e])==e*B+b && elems(v,a[o+5])==E*B,
            "Faixa de posicoes draft QSA U4b divergente");
    }
    std::vector<uint32_t> ids={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer};
    if(K)ids.push_back(a[3+E].buffer);
    for(uint64_t i=0;i<6;++i)ids.push_back(a[o+i].buffer);
    for(size_t i=0;i<ids.size();++i)for(size_t j=0;j<i;++j)
        exigir(ids[i]!=ids[j],"Metadados draft QSA U4b exige buffers distintos");
}
// R82: contratos HOST dos CORPOS 35/36 (mesmos do device em qsa_composto_device.h).
inline void norma_fusao(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU& x,
    const AcessoGPU& w,const AcessoGPU& out,const AcessoGPU& st,uint64_t op,uint64_t d,bool indexer) {
    const uint64_t eps=par(g,t,Parametro::EPS_BITS,0x358637bdu),gemma=par(g,t,Parametro::GEMMA);
    exigir((d==128 || d==256) && (op==2 || op==7) && (op!=7 || d==128) && gemma<=1 &&
        (!indexer || (d==128 && gemma==1 && eps==0x358637bdu)),"Norma QSA fundida forma divergente");
    span(v,x,x.modo,2,d,"Entrada norma QSA fundida divergente");
    exigir(w.buffer<v.size() && (v[w.buffer].dtype==2 || (!indexer && v[w.buffer].dtype==1)),"Peso norma QSA fundida BF16/F32");
    inteiro(v,w,1,v[w.buffer].dtype,d,"Peso norma QSA fundida divergente");ro(v,w,"Peso norma QSA fundida readonly");
    span(v,out,2,2,d,"Saida norma QSA fundida divergente");span(v,st,2,4,1,"Status norma QSA fundida divergente");
}
inline void rope_fusao(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU& x,
    const AcessoGPU& out,const AcessoGPU& cs,const AcessoGPU& sn,const AcessoGPU& pos,const AcessoGPU* st,uint64_t eixo,
    uint64_t pos_n,uint64_t h) {
    const uint64_t d=par(g,t,Parametro::DIM),hq=par(g,t,Parametro::HEADS_Q),hk=par(g,t,Parametro::HEADS_KV),
        cap=par(g,t,Parametro::CONTEXTO),sec=par(g,t,Parametro::GRUPOS),inter=par(g,t,Parametro::ENTRADA_ISOLADA);
    exigir((d==dimensoes_modelo::INDEXADOR_DIM_CABECA || d==dimensoes_modelo::ATENCAO_DIM_CABECA) && hq>=1 && hq<=128 &&
        hk<=dimensoes_modelo::ATENCAO_CABECAS_KV && h<hq+hk && par(g,t,Parametro::ROTARY)==64 && cap>=1 &&
        cap<=1048576 && inter<=1 && eixo<=0xffffffffu && (sec&255)+((sec>>8)&255)+((sec>>16)&255)==32 && !(sec>>24) &&
        (eixo?2*eixo+1:1)<=pos_n && ((h==0)==(st!=nullptr)),"RoPE QSA fundida forma divergente");
    const uint64_t hl=h<hq ? h:h-hq;
    exigir(cs.buffer<v.size() && (v[cs.buffer].dtype==1 || v[cs.buffer].dtype==2),"Tabela RoPE QSA fundida F32/BF16");
    const uint32_t tab=v[cs.buffer].dtype;
    span(v,x,x.modo,2,d,"Entrada RoPE QSA fundida divergente");span(v,out,2,2,d,"Saida RoPE QSA fundida divergente");
    exigir(ini(x)>=hl*d && ini(out)>=hl*d,"Cabeca RoPE QSA fundida fora da faixa");
    inteiro(v,cs,1,tab,cap*32,"cos RoPE QSA fundida divergente");ro(v,cs,"cos RoPE QSA fundida readonly");
    inteiro(v,sn,1,tab,cap*32,"sin RoPE QSA fundida divergente");ro(v,sn,"sin RoPE QSA fundida readonly");
    span(v,pos,pos.modo,5,pos_n,"Posicoes RoPE QSA fundida divergentes");
    if(st)span(v,*st,2,4,1,"Status RoPE QSA fundida divergente");
}
void pooling_unico(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p);
void pooling_preparado(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    if(t.acessos_quantidade!=15) { pooling_unico(g,v,t,a,p);return; }  // ALARGA-POOL: a cadeia do índice da camada
    exigir(t.opcode==uint32_t(Opcode::QSA_COMPRIMIR) && t.acessos_quantidade==15 && par(g,t,Parametro::DIM)==128 &&
        par(g,t,Parametro::HEADS_Q)==1 && !par(g,t,Parametro::HEADS_KV),"Pooling preparado QSA forma divergente");
    TarefaGPU tp=t;tp.acessos_quantidade=8;
    pooling(g,v,tp,a,p);
    exigir(ini(a[9])==uint64_t(t.inicio)*128 && elems(v,a[9])==elems(v,a[5]) && ini(a[13])==uint64_t(t.inicio)*128 &&
        elems(v,a[13])==elems(v,a[5]) && ini(a[10])==t.inicio && elems(v,a[10])==elems(v,a[7]) &&
        ini(a[14])==t.inicio && elems(v,a[14])==elems(v,a[7]),"Linha pooling preparado QSA divergente");
    norma_fusao(g,v,t,a[5],a[8],a[9],a[10],7,128,true);
    rope_fusao(g,v,t,a[9],a[13],a[11],a[12],a[6],a+14,par(g,t,Parametro::K_QUANTIDADE),3,0);
    distintos(a,15,"Pooling preparado QSA exige buffers distintos");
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
        (sec&255)+((sec>>8)&255)+((sec>>16)&255)==32,"Pooling unico QSA forma divergente");
    distintos(a,19,"Pooling unico QSA exige buffers distintos");
    pool(v,a[0],3,16*128,0,"Pool raw QSA (pooling unico) divergente");
    inteiro(v,a[1],1,5,m,"Slots raw QSA (pooling unico) divergentes");ctl(v,a[1],"Slots raw QSA (pooling unico) readonly");
    inteiro(v,a[2],2,4,m,"Status raw QSA (pooling unico) divergente");
    controles(g,v,t,a[3],a[4],m);
    inteiro(v,a[5],1,5,m,"Posicoes QSA (pooling unico) divergentes");ctl(v,a[5],"Posicoes QSA (pooling unico) readonly");
    inteiro(v,a[6],1,5,m,"Slots comprimidos QSA (pooling unico) divergentes");
    ctl(v,a[6],"Slots comprimidos QSA (pooling unico) readonly");
    inteiro(v,a[7],2,2,m*128,"Pooled QSA (pooling unico) divergente");
    inteiro(v,a[8],2,5,m*3,"Primeiras posicoes QSA (pooling unico) divergentes");
    inteiro(v,a[9],2,4,m,"Status pooling QSA (pooling unico) divergente");
    inteiro(v,a[10],1,2,128,"Peso k_layernorm QSA (pooling unico) divergente");
    ro(v,a[10],"Peso k_layernorm QSA (pooling unico) readonly");
    inteiro(v,a[11],2,2,m*128,"Pooled norm QSA (pooling unico) divergente");
    inteiro(v,a[12],2,4,m,"Status norma QSA (pooling unico) divergente");
    exigir(a[13].buffer<v.size() && (v[a[13].buffer].dtype==1 || v[a[13].buffer].dtype==2),
        "Tabela RoPE QSA (pooling unico) F32/BF16");
    const uint32_t tab=v[a[13].buffer].dtype;
    inteiro(v,a[13],1,tab,cap*32,"cos QSA (pooling unico) divergente");ro(v,a[13],"cos QSA (pooling unico) readonly");
    inteiro(v,a[14],1,tab,cap*32,"sin QSA (pooling unico) divergente");ro(v,a[14],"sin QSA (pooling unico) readonly");
    inteiro(v,a[15],2,2,m*128,"Pooled RoPE QSA (pooling unico) divergente");
    inteiro(v,a[16],2,4,m,"Status RoPE QSA (pooling unico) divergente");
    pool(v,a[17],3,4*128,0,"Pool comprimido QSA (pooling unico) divergente");
    inteiro(v,a[18],2,4,m,"Status comprimido QSA (pooling unico) divergente");
    linhas(v,a+19,uint32_t(m),128,128,"Linhas index_qk QSA (pooling unico) divergentes");
    for(uint32_t i=0;i<19;++i)exigir(a[i].buffer!=a[19].buffer,"Pooling unico QSA exige buffers distintos");
    p.estados={0,17};
}
void norma_rope(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t d=par(g,t,Parametro::DIM);
    exigir(t.opcode==uint32_t(Opcode::NORMA) && t.cabeca>=0 && t.quantidade==d &&
        t.acessos_quantidade==(t.cabeca ? 8u:9u) && a[0].modo==1 && a[6].modo==1,"Norma+RoPE QSA forma divergente");
    ctl(v,a[6],"Posicoes norma+RoPE QSA readonly");
    norma_fusao(g,v,t,a[0],a[1],a[2],a[3],par(g,t,Parametro::K),d,false);
    rope_fusao(g,v,t,a[2],a[7],a[4],a[5],a[6],t.cabeca ? nullptr:a+8,par(g,t,Parametro::TAMANHO),qtd(a[6]),
        uint64_t(t.cabeca));
    distintos(a,t.cabeca ? 8u:9u,"Norma+RoPE QSA exige buffers distintos");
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
    default: exigir(false,"Tarefa QSA U4 sem contrato explicito (CORPO 32..39 reservado)");
    }
}
}  // namespace qsa_composto_host
// R33: o laco admitir_u4_composto virou o despacho unico admitir_composto
// (admissao_composta.h); qsa_composto_host::tarefa e o contrato da faixa 20..39.
