// Adapter opt-in da NORMA existente: mesmo childgraph e protocolo de leases.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
// R33: tabela de faixas no escopo global (antes do namespace anonimo).
#include "faixas_corpo.h"
// Escopo global antes do namespace anônimo: gdn_composto.h, qsa_composto.h e moe_composto.h, incluídos dentro dele mais
// abaixo, usam ::dimensoes_modelo. Os contratos HC deste arquivo ficam literais: espelham corpos de forma fixa do device
// (árvore da norma 2560, combine + norma, up + misturar K320 e GSU down/inject) e recusam outra forma.
#include "dimensoes_modelo.h"
namespace {
// Admissão do corpo HC existente em lista composta. Não altera o adapter
// standalone abaixo nem a matemática. Outros writers BF16 precisam de seus
// próprios contratos antes de integrar o forward completo.
uint64_t inicio_acesso_hc(const AcessoGPU& z) {
    return uint64_t(z.inicio_lo)|(uint64_t(z.inicio_hi)<<32);
}
uint64_t quantidade_acesso_hc(const AcessoGPU& z) {
    return uint64_t(z.quantidade_lo)|(uint64_t(z.quantidade_hi)<<32);
}
// Contrato por tarefa da NORMA HC composta (U1); devolve o offset da faixa.
// corpo=1: arvore Triton HC; corpo=18 (U3b-PLE): NORMA Gemma BF16 generica das
// normas norm_key/norm_conv do PLE, mesmo contrato de forma (4x2560, peso 10240).
uint64_t conferir_norma_hc_composta_tarefa(const GrafoHost& g,const std::vector<VinculoGPU>& v,
    const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo=1) {
    exigir(t.opcode==uint32_t(Opcode::NORMA) && !t.flags &&
        t.quantidade==2560 && t.acessos_quantidade==3 &&
        t.parametros_inicio<=g.parametros.size() &&
        t.parametros_quantidade<=g.parametros.size()-t.parametros_inicio &&
        parametro_host(g,t,Parametro::CORPO)==corpo &&
        parametro_host(g,t,Parametro::GEMMA)==1 &&
        parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu,
        "Writer BF16 composto sem contrato HC");
    const auto x=v[a[0].buffer],w=v[a[1].buffer],y=v[a[2].buffer];
    exigir(x.dtype==2 && w.dtype==2 && y.dtype==2 &&
        x.imutavel<=1 && w.imutavel==1 && y.imutavel==0 &&
        x.elementos==y.elementos && w.elementos==10240 &&
        x.elementos>=10240 && x.elementos<=32*10240 &&
        x.elementos%10240==0 &&
        (x.elementos<=8*10240 || x.elementos%(4*10240)==0),
        "Forma/dtype HC composto divergente");
    const VinculoGPU bs[]={x,w,y};
    for(unsigned i=0;i<3;++i) {
        const auto b=bs[i];
        exigir(b.endereco && b.endereco%2==0 &&
            b.endereco<=UINT64_MAX-b.elementos*2,
            "Span HC composto invalido");
        for(unsigned j=0;j<i;++j)
            exigir(!(b.endereco<bs[j].endereco+bs[j].elementos*2 &&
                bs[j].endereco<b.endereco+b.elementos*2),
                "Alias HC composto recusado");
    }
    const uint64_t off=inicio_acesso_hc(a[0]);
    exigir(off%2560==0 && off<=x.elementos && 2560<=x.elementos-off &&
        inicio_acesso_hc(a[2])==off &&
        inicio_acesso_hc(a[1])==((off/2560)%4)*2560,
        "Grupo HC composto divergente");
    for(unsigned i=0;i<3;++i)
        exigir(a[i].modo==(i==2?2u:1u) && quantidade_acesso_hc(a[i])==2560,
            "Modo/faixa HC composta divergente");
    return off;
}
void admitir_normas_hc_compostas(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==g.nbuffers,"Bindings da lista composta divergentes");
    struct Escrita {uint32_t buffer;uint64_t inicio;};
    std::vector<Escrita> escritas;
    for(const auto& t:g.tarefas) {
        exigir(t.acessos_inicio<=g.acessos.size() &&
            t.acessos_quantidade<=g.acessos.size()-t.acessos_inicio,
            "Acessos compostos fora da lista");
        if(!t.acessos_quantidade)continue;
        const auto* a=g.acessos.data()+t.acessos_inicio;
        bool escreve_bf16=false;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            exigir(a[i].buffer<v.size(),"Binding composto fora da lista");
            escreve_bf16|=(a[i].modo&2) && v[a[i].buffer].dtype==2;
        }
        if(!escreve_bf16)continue;
        const uint64_t off=conferir_norma_hc_composta_tarefa(g,v,t,a);
        escritas.push_back({a[2].buffer,off});
        if(!v[a[0].buffer].imutavel) {
            exigir(t.deps_inicio<=g.deps.size() &&
                t.deps_quantidade<=g.deps.size()-t.deps_inicio,
                "Dependencias HC compostas fora da lista");
            bool produtor=false;
            for(uint32_t j=0;j<t.deps_quantidade;++j) {
                const auto id=g.deps[t.deps_inicio+j];
                exigir(id<g.tarefas.size() && id!=t.id,
                    "Produtor HC composto invalido");
                const auto& p=g.tarefas[id];
                exigir(p.acessos_inicio<=g.acessos.size() &&
                    p.acessos_quantidade<=g.acessos.size()-p.acessos_inicio,
                    "Acessos do produtor HC fora da lista");
                for(uint32_t k=0;k<p.acessos_quantidade;++k) {
                    const auto& z=g.acessos[p.acessos_inicio+k];
                    const uint64_t start=inicio_acesso_hc(z),n=quantidade_acesso_hc(z);
                    produtor|=z.buffer==a[0].buffer && z.modo==2 &&
                        start<=off && off-start<=n && 2560<=n-(off-start);
                }
            }
            exigir(produtor,"HC composto le ativacao sem produtor predecessor");
        }
    }
    // Este primeiro domínio composto usa uma versão de cada faixa. Reuso de
    // arena exige uma futura admissão de ordem WAR/WAW; não basta encontrar
    // um produtor se outro writer puder correr em paralelo com o consumidor.
    std::sort(escritas.begin(),escritas.end(),[](const auto& a,const auto& b) {
        return a.buffer<b.buffer || (a.buffer==b.buffer && a.inicio<b.inicio);
    });
    for(size_t i=1;i<escritas.size();++i)
        exigir(escritas[i].buffer!=escritas[i-1].buffer ||
            escritas[i].inicio-escritas[i-1].inicio>=2560,
            "HC composto exige writer unico por faixa; reuso ainda nao admitido");
}
// U2: bloco HyperConnection inteiro (norma, down, ativar, up, misturar, inject,
// injetar) numa lista composta. Writers BF16 nao-NORMA (P6) com contrato proprio
// por opcode; writer unico por faixa (sem reuso de arena: nao ha versao), RAW
// por dependencia direta do writer da faixa lida e WAR recusado (uma leitura de
// faixa mutavel so e admitida depois do seu unico writer). Nao altera matematica.
namespace hc_composto {
const VinculoGPU& vinculo(const std::vector<VinculoGPU>& v,const AcessoGPU& a) { return v[a.buffer]; }
void conferir_spans_distintos(const std::vector<VinculoGPU>& v,const AcessoGPU* a,uint32_t n) {
    for(uint32_t i=0;i<n;++i) {
        const auto b=vinculo(v,a[i]);
        const uint64_t largura=bytes_elemento(b.dtype);
        exigir(largura && b.endereco && b.endereco%largura==0 &&
            b.endereco<=UINT64_MAX-b.elementos*largura,"Span HC composto invalido");
        for(uint32_t j=0;j<i;++j) {
            if(a[j].buffer==a[i].buffer)continue;
            const auto o=vinculo(v,a[j]);
            exigir(!(b.endereco<o.endereco+o.elementos*bytes_elemento(o.dtype) &&
                o.endereco<b.endereco+b.elementos*largura),"Alias HC composto recusado");
        }
    }
}
void acesso(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint64_t inicio,
    uint64_t quantidade,uint64_t elementos,const char* erro) {
    const auto b=vinculo(v,a);
    exigir(a.modo==modo && inicio_acesso_hc(a)==inicio && quantidade_acesso_hc(a)==quantidade &&
        b.dtype==2 && b.elementos==elementos && b.imutavel<=1 && (modo==1 || !b.imutavel),erro);
}
// GEMM CORPO=2: mesmo contrato do predicado device selecionar_gemm_hc_bf16.
void gemm(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),
        k=parametro_host(g,t,Parametro::K);
    exigir(((n==320 && k==10240) || (n==10240 && k==320) || (n==4 && k==10240)) &&
        !parametro_host(g,t,Parametro::FP8) && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX,
        "Contrato HC down/up/inject composto exigido");
    bool up32=false;
    // R72: up N10240/K320 com N32 por tarefa (duas waves, um tile N16 cada).
    up32=n==10240 && k==320 && t.quantidade==32 && t.inicio%32==0 && n-t.inicio>=32;
    exigir(m>=1 && m<=32 && t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio<n &&
        t.inicio%16==0 && (up32 || t.quantidade==std::min<uint64_t>(16,n-t.inicio)),"Tile HC GEMM composto divergente");
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    exigir(t.acessos_quantidade==2+rows,"Acessos HC GEMM compostos divergentes");
    const auto x=vinculo(v,a[0]),w=vinculo(v,a[1]),y=vinculo(v,a[2]);
    exigir(x.dtype==2 && x.elementos==m*k && x.imutavel<=1 && w.dtype==2 && w.elementos==n*k &&
        w.imutavel==1 && (y.dtype==2 || y.dtype==1) && y.elementos==m*n && !y.imutavel &&
        a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[1].buffer!=a[2].buffer,
        "HC GEMM composto BF16/BF16/(BF16|F32) divergente");
    for(uint32_t i=0;i<2;++i)
        exigir(a[i].modo==1 && !inicio_acesso_hc(a[i]) && quantidade_acesso_hc(a[i])==(i?n*k:m*k),
            "Span HC GEMM composto divergente");
    for(uint32_t r=0;r<rows;++r)
        exigir(a[2+r].buffer==a[2].buffer && a[2+r].modo==2 && quantidade_acesso_hc(a[2+r])==t.quantidade &&
            inicio_acesso_hc(a[2+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"Saida HC GEMM composta divergente");
    conferir_spans_distintos(v,a,3);
}
// R72: fatia GSU (GEMM_PARCIAL) e soma das fatias (SOMAR_PARCIAIS) do GEMM HC down/inject, CORPO 2;
// mesmo contrato do device validar_gemm_hc_gsu (gemm_hc_gsu_r72.h).
bool gemm_gsu_tarefa(const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::GEMM_PARCIAL) || t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS);
}
void gemm_gsu(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),
        k=parametro_host(g,t,Parametro::K);
    const bool down=n==320 && k==10240,inject=n==4 && k==10240;
    const bool sk2=false;
    const uint64_t bloco=down ? 512 : 256,gsu=down ? 6 : 13;
    exigir((down || inject) && bloco && parametro_host(g,t,Parametro::PARTES)==gsu && k%bloco==0 &&
        !parametro_host(g,t,Parametro::FP8) && parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX,
        "Contrato HC GSU down(G6)/inject(G13) composto exigido");
    exigir(m>=1 && m<=32 && t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio<n &&
        t.inicio%16==0 && t.quantidade==std::min<uint64_t>(16,n-t.inicio),"Tile HC GSU composto divergente");
    const uint64_t nb=(n+15)/16,mb=(m+15)/16,base=(uint64_t(t.cabeca)*nb+t.inicio/16)*gsu*256,
        parciais=mb*nb*gsu*256;
    if(t.opcode==uint32_t(Opcode::GEMM_PARCIAL)) {
        exigir(t.acessos_quantidade==3,"Acessos HC GSU parcial divergentes");
        const auto x=vinculo(v,a[0]),w=vinculo(v,a[1]),p=vinculo(v,a[2]);
        exigir(x.dtype==2 && x.elementos==m*k && x.imutavel<=1 && w.dtype==2 && w.elementos==n*k && w.imutavel==1 &&
            p.dtype==1 && p.elementos==parciais && !p.imutavel &&
            a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[1].buffer!=a[2].buffer,
            "HC GSU parcial BF16/BF16/F32 divergente");
        for(uint32_t i=0;i<2;++i)
            exigir(a[i].modo==1 && !inicio_acesso_hc(a[i]) && quantidade_acesso_hc(a[i])==(i?n*k:m*k),
                "Span HC GSU parcial divergente");
        const uint64_t ip=inicio_acesso_hc(a[2]);
        exigir(a[2].modo==2 && quantidade_acesso_hc(a[2])==256 && ip>=base && ip<base+gsu*256 && (ip-base)%256==0,
            "Parcial HC GSU fora do tile");
        const uint64_t g_=(ip-base)/256,nit=k/bloco,q=nit/gsu,r=nit%gsu,
            b0=sk2 ? (g_/4 ? nit/2 : 0) : g_*q+std::min(g_,r),b1=sk2 ? (g_/4 ? nit : nit/2) : b0+q+(g_<r?1:0);
        exigir(parametro_host(g,t,Parametro::K_INICIO)==b0*bloco &&
            parametro_host(g,t,Parametro::K_QUANTIDADE)==(b1-b0)*bloco,"Faixa K da fatia HC GSU divergente (GSUC)");
        conferir_spans_distintos(v,a,3);
        return;
    }
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    bool silu=false;
    // R72: soma do down com o scaled_silu fundido (HC=4): saídas silu depois das saídas down.
    silu=down && parametro_host(g,t,Parametro::HC)==4 && t.acessos_quantidade==1+2*rows;
    exigir(t.acessos_quantidade==(silu ? 1+2*rows : 1+rows),"Acessos HC GSU soma divergentes");
    const auto p=vinculo(v,a[0]),y=vinculo(v,a[1]);
    exigir(p.dtype==1 && p.elementos==parciais && !p.imutavel && a[0].modo==1 && inicio_acesso_hc(a[0])==base &&
        quantidade_acesso_hc(a[0])==gsu*256,"Leitura das fatias HC GSU divergente");
    exigir((y.dtype==2 || y.dtype==1) && y.elementos==m*n && !y.imutavel && a[0].buffer!=a[1].buffer,
        "Saida HC GSU (BF16|F32) divergente");
    for(uint32_t r=0;r<rows;++r)
        exigir(a[1+r].buffer==a[1].buffer && a[1+r].modo==2 && quantidade_acesso_hc(a[1+r])==t.quantidade &&
            inicio_acesso_hc(a[1+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"Saida HC GSU soma divergente");
    if(silu) {
        const auto s=vinculo(v,a[1+rows]);
        exigir(y.dtype==2 && s.dtype==2 && s.elementos==m*n && !s.imutavel && a[1+rows].buffer!=a[0].buffer &&
            a[1+rows].buffer!=a[1].buffer,"Saida HC GSU silu fundida (BF16) divergente");
        for(uint32_t r=0;r<rows;++r)
            exigir(a[1+rows+r].buffer==a[1+rows].buffer && a[1+rows+r].modo==2 &&
                quantidade_acesso_hc(a[1+rows+r])==t.quantidade &&
                inicio_acesso_hc(a[1+rows+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"Saida HC GSU silu divergente");
        const AcessoGPU tres[]={a[0],a[1],a[1+rows]};
        conferir_spans_distintos(v,tres,3);
        return;
    }
    conferir_spans_distintos(v,a,2);
}
// R72: combine_inject (linha, grupo h) + norma Gemma HC do grupo (HC_INJETAR CORPO 1); mesmo contrato do device
// validar_combine_norma (hc_residual_rapido_r72.h).
void combine_norma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(parametro_host(g,t,Parametro::HC)==4 && parametro_host(g,t,Parametro::GEMMA)==1 &&
        parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu && t.acessos_quantidade==6 && t.quantidade==2560 &&
        !t.inicio && !t.flags && t.requisicao>=0 && t.requisicao<32 && t.cabeca>=0 && t.cabeca<4,
        "HC combine+norma composto exige HC4/Gemma/eps 1e-6");
    const uint64_t row=uint64_t(t.requisicao),h=uint64_t(t.cabeca),base=(row*4+h)*2560;
    const uint64_t rows=vinculo(v,a[2]).elementos/10240;
    exigir(rows>=1 && rows<=32 && row<rows,"HC combine+norma T1-32 exigido");
    acesso(v,a[0],1,row*2560,2560,rows*2560,"Bloco HC combine+norma divergente");
    acesso(v,a[1],1,row*4,4,rows*4,"Raw HC combine+norma divergente");
    acesso(v,a[2],1,base,2560,rows*10240,"Hyper HC combine+norma divergente");
    acesso(v,a[3],2,base,2560,rows*10240,"Saida HC combine+norma divergente");
    exigir(a[4].modo==1 && inicio_acesso_hc(a[4])==h*2560 && quantidade_acesso_hc(a[4])==2560 &&
        vinculo(v,a[4]).dtype==2 && vinculo(v,a[4]).elementos==10240 && vinculo(v,a[4]).imutavel==1,
        "Peso da norma HC combine+norma divergente");
    acesso(v,a[5],2,base,2560,rows*10240,"Normed HC combine+norma divergente");
    for(uint32_t i=0;i<6;++i)for(uint32_t j=0;j<i;++j)exigir(a[i].buffer!=a[j].buffer,"HC combine+norma exige buffers distintos");
    conferir_spans_distintos(v,a,6);
}
// PROF-FUSAO: up do HC + HC_MISTURAR (opcode HC_MISTURAR, CORPO 2); mesmo contrato do device
// validar_hc_up_misturar (hc_up_misturar_fusao.h): 16 colunas c0.. nas 4 cabeças, M 1..16, acessos 2+9M.
bool up_misturar_tarefa(const GrafoHost& g,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::HC_MISTURAR) && parametro_host(g,t,Parametro::CORPO)==2;
}
void up_misturar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),
        k=parametro_host(g,t,Parametro::K);
    exigir(n==10240 && k==320 && parametro_host(g,t,Parametro::HC)==4 && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX,"Contrato HC up+misturar composto exigido");
    exigir(m>=1 && m<=16 && t.cabeca==0 && t.inicio%16==0 && t.inicio<2560 && t.quantidade==16,
        "Tile HC up+misturar composto divergente");
    exigir(t.acessos_quantidade==2+9*m,"Acessos HC up+misturar compostos divergentes");
    const uint32_t iu=2,in=2+4*uint32_t(m),im=2+8*uint32_t(m);
    const auto x=vinculo(v,a[0]),w=vinculo(v,a[1]);
    exigir(x.dtype==2 && x.elementos==m*k && x.imutavel<=1 && w.dtype==2 && w.elementos==n*k && w.imutavel==1,
        "HC up+misturar silu/peso BF16 divergente");
    for(uint32_t i=0;i<2;++i)
        exigir(a[i].modo==1 && !inicio_acesso_hc(a[i]) && quantidade_acesso_hc(a[i])==(i?n*k:m*k),
            "Span HC up+misturar divergente");
    for(uint32_t h=0;h<4;++h)
        for(uint32_t r=0;r<m;++r) {
            exigir(a[iu+h*m+r].buffer==a[iu].buffer && a[in+4*r+h].buffer==a[in].buffer,
                "Streams HC up+misturar divergentes");
            acesso(v,a[iu+h*m+r],2,r*n+h*2560+t.inicio,16,m*n,"Saida up HC up+misturar divergente");
            acesso(v,a[in+4*r+h],1,(r*4+h)*2560+t.inicio,16,m*n,"Normed HC up+misturar divergente");
        }
    for(uint32_t r=0;r<m;++r) {
        exigir(a[im+r].buffer==a[im].buffer,"Streams HC up+misturar divergentes");
        acesso(v,a[im+r],2,r*2560+t.inicio,16,m*2560,"Saida mix HC up+misturar divergente");
    }
    const AcessoGPU cinco[]={a[0],a[1],a[iu],a[in],a[im]};
    for(uint32_t i=0;i<5;++i)for(uint32_t j=0;j<i;++j)
        exigir(cinco[i].buffer!=cinco[j].buffer,"HC up+misturar exige buffers distintos");
    conferir_spans_distintos(v,cinco,5);
}
void residual(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(parametro_host(g,t,Parametro::HC)==4 && !t.flags && t.requisicao>=0 && t.requisicao<32,
        "HC residual composto exige HC4");
    const uint64_t row=uint64_t(t.requisicao);
    const auto op=t.opcode;
    if(op==uint32_t(Opcode::HC_ATIVAR)) {
        const uint64_t rows=vinculo(v,a[0]).elementos/320;
        exigir(t.acessos_quantidade==2 && !t.inicio && t.quantidade==320 && rows>=1 && rows<=32 && row<rows,
            "HC scaled_silu composto divergente");
        acesso(v,a[0],1,row*320,320,rows*320,"Entrada HC scaled_silu composta divergente");
        acesso(v,a[1],2,row*320,320,rows*320,"Saida HC scaled_silu composta divergente");
        conferir_spans_distintos(v,a,2);
        exigir(a[0].buffer!=a[1].buffer,"HC scaled_silu exige buffers distintos");
        return;
    }
    const bool mix=op==uint32_t(Opcode::HC_MISTURAR);
    exigir(t.acessos_quantidade==(mix?9u:10u) && t.quantidade==512 && t.inicio%512==0 && t.inicio<2560,
        "Tile HC residual composto divergente");
    const uint64_t rows=vinculo(v,a[0]).elementos/2560,off=t.inicio;
    exigir(rows>=1 && rows<=32 && row<rows,"HC residual composto T1-32 exigido");
    if(mix) {
        acesso(v,a[0],2,row*2560+off,512,rows*2560,"Saida HC mix composta divergente");
        for(uint32_t h=0;h<4;++h) {
            const uint64_t base=(row*4+h)*2560+off;
            acesso(v,a[1+2*h],1,base,512,rows*10240,"Normed HC mix composto divergente");
            acesso(v,a[2+2*h],1,base,512,rows*10240,"Gate HC mix composto divergente");
            exigir(a[1+2*h].buffer==a[1].buffer && a[2+2*h].buffer==a[2].buffer,"Streams HC mix divergentes");
        }
        exigir(a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[1].buffer!=a[2].buffer,
            "HC mix exige buffers distintos");
        conferir_spans_distintos(v,a,3);
        return;
    }
    acesso(v,a[0],1,row*2560+off,512,rows*2560,"Bloco HC inject composto divergente");
    acesso(v,a[1],1,row*4,4,rows*4,"Raw HC inject composto divergente");
    for(uint32_t h=0;h<4;++h) {
        const uint64_t base=(row*4+h)*2560+off;
        acesso(v,a[2+2*h],1,base,512,rows*10240,"Hyper HC inject composto divergente");
        acesso(v,a[3+2*h],2,base,512,rows*10240,"Saida HC inject composta divergente");
        exigir(a[2+2*h].buffer==a[2].buffer && a[3+2*h].buffer==a[3].buffer,"Streams HC inject divergentes");
    }
    const uint32_t ids[]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer};
    for(uint32_t i=0;i<4;++i)for(uint32_t j=0;j<i;++j)exigir(ids[i]!=ids[j],"HC inject exige buffers distintos");
    const AcessoGPU quatro[]={a[0],a[1],a[2],a[3]};
    conferir_spans_distintos(v,quatro,4);
}
}
void admitir_hc_composto(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==g.nbuffers,"Bindings da lista composta divergentes");
    struct Escrita {uint32_t buffer;uint64_t inicio,fim;uint32_t tarefa;};
    std::vector<Escrita> escritas;
    std::vector<char> hc(g.tarefas.size(),0);
    for(const auto& t:g.tarefas) {
        exigir(t.id<g.tarefas.size() && t.acessos_inicio<=g.acessos.size() &&
            t.acessos_quantidade<=g.acessos.size()-t.acessos_inicio &&
            t.deps_inicio<=g.deps.size() && t.deps_quantidade<=g.deps.size()-t.deps_inicio,
            "Acessos/dependencias compostos fora da lista");
        const auto* a=g.acessos.data()+t.acessos_inicio;
        bool escreve_bf16=false;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            exigir(a[i].buffer<v.size(),"Binding composto fora da lista");
            escreve_bf16|=(a[i].modo&2) && v[a[i].buffer].dtype==2;
        }
        const auto op=t.opcode;
        bool corpo_gemm=op==uint32_t(Opcode::GEMM) && parametro_host(g,t,Parametro::CORPO)==2;
        // R72: fatias/soma GSU (escrevem F32 nas parciais): contrato próprio + regras de writer/RAW abaixo.
        if(hc_composto::gemm_gsu_tarefa(t) && parametro_host(g,t,Parametro::CORPO)==2) {
            hc_composto::gemm_gsu(g,v,t,a);corpo_gemm=true;
        } else
        if(op==uint32_t(Opcode::NORMA) && (escreve_bf16 || parametro_host(g,t,Parametro::CORPO)==1))
            conferir_norma_hc_composta_tarefa(g,v,t,a);
        else if(corpo_gemm && op==uint32_t(Opcode::GEMM)) hc_composto::gemm(g,v,t,a);
        else if(op==uint32_t(Opcode::HC_INJETAR) && parametro_host(g,t,Parametro::CORPO)==1) {
            hc_composto::combine_norma(g,v,t,a);corpo_gemm=true;  // R72: entra nas regras writer/RAW abaixo
        }
        else if(hc_composto::up_misturar_tarefa(g,t)) {
            hc_composto::up_misturar(g,v,t,a);corpo_gemm=true;  // PROF-FUSAO: regras writer/RAW abaixo
        }
        else if(corpo_gemm) {}
        else if(op==uint32_t(Opcode::HC_ATIVAR) || op==uint32_t(Opcode::HC_MISTURAR) ||
                op==uint32_t(Opcode::HC_INJETAR)) {
            exigir(escreve_bf16,"HC residual composto exige publicacao BF16");
            hc_composto::residual(g,v,t,a);
        } else exigir(!escreve_bf16,"Writer BF16 composto sem contrato HC");
        if(!escreve_bf16 && !corpo_gemm)continue;
        hc[t.id]=1;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            exigir(a[i].modo==1 || a[i].modo==2,"HC composto recusa leitura-escrita no mesmo acesso");
            if(a[i].modo==2)escritas.push_back({a[i].buffer,inicio_acesso_hc(a[i]),
                inicio_acesso_hc(a[i])+quantidade_acesso_hc(a[i]),t.id});
        }
    }
    std::sort(escritas.begin(),escritas.end(),[](const auto& a,const auto& b) {
        return a.buffer<b.buffer || (a.buffer==b.buffer && a.inicio<b.inicio);
    });
    for(size_t i=1;i<escritas.size();++i)
        exigir(escritas[i].buffer!=escritas[i-1].buffer || escritas[i].inicio>=escritas[i-1].fim,
            "HC composto exige writer unico por faixa; reuso ainda nao admitido");
    // Toda leitura de faixa mutavel: coberta pelos writers unicos, cada um
    // dependencia DIRETA do leitor (RAW). Leitura antes do writer = WAR sem
    // versao, recusada pelo mesmo teste.
    for(const auto& t:g.tarefas) {
        if(!hc[t.id])continue;  // Outros owners validam suas leituras no device.
        const auto* a=g.acessos.data()+t.acessos_inicio;
        std::vector<uint32_t> deps(g.deps.begin()+t.deps_inicio,g.deps.begin()+t.deps_inicio+t.deps_quantidade);
        std::sort(deps.begin(),deps.end());
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            if(!(a[i].modo&1) || v[a[i].buffer].imutavel)continue;
            const uint64_t ini=inicio_acesso_hc(a[i]),fim=ini+quantidade_acesso_hc(a[i]);
            auto it=std::upper_bound(escritas.begin(),escritas.end(),Escrita{a[i].buffer,ini,0,0},
                [](const Escrita& x,const Escrita& y) {
                    return x.buffer<y.buffer || (x.buffer==y.buffer && x.inicio<y.inicio);
                });
            if(it!=escritas.begin() && std::prev(it)->buffer==a[i].buffer && std::prev(it)->fim>ini)--it;
            uint64_t cursor=ini;
            for(;it!=escritas.end() && it->buffer==a[i].buffer && it->inicio<fim;++it) {
                if(it->fim<=ini)continue;
                exigir(it->inicio<=cursor,"HC composto le faixa mutavel sem writer (lacuna)");
                exigir(it->tarefa!=t.id && std::binary_search(deps.begin(),deps.end(),it->tarefa),
                    "HC composto RAW/WAR sem dependencia direta do writer");
                cursor=std::max(cursor,it->fim);
            }
            exigir(cursor>=fim,"HC composto le ativacao sem produtor predecessor");
        }
    }
}
#include "gdn_composto.h"
#include "qsa_composto.h"
#include "moe_composto.h"
// R33: admissao HOST unica da lista composta (despacho por faixa de CORPO).
#include "admissao_composta.h"
void admitir_norma_hc(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==3 && g.nbuffers==3,"Norma HC exige tres bindings");
    const auto x=v[0],w=v[1],y=v[2];
    exigir(x.dtype==2 && (w.dtype==2 || w.dtype==1) && y.dtype==2 &&
        x.imutavel && w.imutavel && !y.imutavel && w.elementos==10240 &&
        x.elementos==y.elementos && x.elementos%10240==0 &&
        x.elementos>=10240 && x.elementos<=32*10240,"Fronteira HC BF16 T1-32 invalida");
    const uint64_t ends[]={x.endereco,w.endereco,y.endereco};
    const uint64_t sizes[]={x.elementos*2,w.elementos*bytes_elemento(w.dtype),y.elementos*2};
    for(unsigned i=0;i<3;++i) {
        exigir(ends[i] && ends[i]<=UINT64_MAX-sizes[i],"Span HC invalido");
        for(unsigned j=0;j<i;++j)
            exigir(!(ends[i]<ends[j]+sizes[j] && ends[j]<ends[i]+sizes[i]),"Alias HC recusado");
    }
    const uint32_t rows=uint32_t(x.elementos/2560);
    exigir(g.tarefas.size()==rows+1 && g.acessos.size()==rows*3,"Lista HC incompleta");
    for(uint32_t row=0;row<rows;++row) {
        const auto t=g.tarefas[row];
        exigir(t.id==row && t.opcode==uint32_t(Opcode::NORMA) && t.quantidade==2560 &&
            t.acessos_inicio==row*3 && t.acessos_quantidade==3 && !t.deps_quantidade &&
            parametro_host(g,t,Parametro::CORPO)==1 &&
            parametro_host(g,t,Parametro::GEMMA)==1 &&
            parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu,"Contrato Gemma HC divergente");
        for(uint32_t i=0;i<3;++i) {
            const auto a=g.acessos[row*3+i];
            const uint64_t inicio=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32);
            const uint64_t n=uint64_t(a.quantidade_lo)|(uint64_t(a.quantidade_hi)<<32);
            exigir(a.buffer==i && a.modo==(i==2?2u:1u) && n==2560 &&
                inicio==uint64_t(i==1?row%4:row)*2560,"Grupo/peso HC divergente");
        }
    }
    exigir(g.tarefas.back().opcode==uint32_t(Opcode::FIM) &&
        !g.tarefas.back().acessos_quantidade && g.tarefas.back().deps_quantidade==rows,
        "FIM HC deve depender de todas as normas");
}
}
