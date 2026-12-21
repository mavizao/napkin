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
        "Composite BF16 writer without HC contract");
    const auto x=v[a[0].buffer],w=v[a[1].buffer],y=v[a[2].buffer];
    exigir(x.dtype==2 && w.dtype==2 && y.dtype==2 &&
        x.imutavel<=1 && w.imutavel==1 && y.imutavel==0 &&
        x.elementos==y.elementos && w.elementos==10240 &&
        x.elementos>=10240 && x.elementos<=32*10240 &&
        x.elementos%10240==0 &&
        (x.elementos<=8*10240 || x.elementos%(4*10240)==0),
        "Composite HC shape/dtype mismatch");
    const VinculoGPU bs[]={x,w,y};
    for(unsigned i=0;i<3;++i) {
        const auto b=bs[i];
        exigir(b.endereco && b.endereco%2==0 &&
            b.endereco<=UINT64_MAX-b.elementos*2,
            "Invalid composite HC span");
        for(unsigned j=0;j<i;++j)
            exigir(!(b.endereco<bs[j].endereco+bs[j].elementos*2 &&
                bs[j].endereco<b.endereco+b.elementos*2),
                "Composite HC alias rejected");
    }
    const uint64_t off=inicio_acesso_hc(a[0]);
    exigir(off%2560==0 && off<=x.elementos && 2560<=x.elementos-off &&
        inicio_acesso_hc(a[2])==off &&
        inicio_acesso_hc(a[1])==((off/2560)%4)*2560,
        "Composite HC group mismatch");
    for(unsigned i=0;i<3;++i)
        exigir(a[i].modo==(i==2?2u:1u) && quantidade_acesso_hc(a[i])==2560,
            "Composite HC mode/range mismatch");
    return off;
}
void admitir_normas_hc_compostas(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==g.nbuffers,"Composite list bindings mismatch");
    struct Escrita {uint32_t buffer;uint64_t inicio;};
    std::vector<Escrita> escritas;
    for(const auto& t:g.tarefas) {
        exigir(t.acessos_inicio<=g.acessos.size() &&
            t.acessos_quantidade<=g.acessos.size()-t.acessos_inicio,
            "Composite accesses outside the list");
        if(!t.acessos_quantidade)continue;
        const auto* a=g.acessos.data()+t.acessos_inicio;
        bool escreve_bf16=false;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            exigir(a[i].buffer<v.size(),"Composite binding outside the list");
            escreve_bf16|=(a[i].modo&2) && v[a[i].buffer].dtype==2;
        }
        if(!escreve_bf16)continue;
        const uint64_t off=conferir_norma_hc_composta_tarefa(g,v,t,a);
        escritas.push_back({a[2].buffer,off});
        if(!v[a[0].buffer].imutavel) {
            exigir(t.deps_inicio<=g.deps.size() &&
                t.deps_quantidade<=g.deps.size()-t.deps_inicio,
                "Composite HC dependencies outside the list");
            bool produtor=false;
            for(uint32_t j=0;j<t.deps_quantidade;++j) {
                const auto id=g.deps[t.deps_inicio+j];
                exigir(id<g.tarefas.size() && id!=t.id,
                    "Invalid composite HC producer");
                const auto& p=g.tarefas[id];
                exigir(p.acessos_inicio<=g.acessos.size() &&
                    p.acessos_quantidade<=g.acessos.size()-p.acessos_inicio,
                    "HC producer accesses outside the list");
                for(uint32_t k=0;k<p.acessos_quantidade;++k) {
                    const auto& z=g.acessos[p.acessos_inicio+k];
                    const uint64_t start=inicio_acesso_hc(z),n=quantidade_acesso_hc(z);
                    produtor|=z.buffer==a[0].buffer && z.modo==2 &&
                        start<=off && off-start<=n && 2560<=n-(off-start);
                }
            }
            exigir(produtor,"Composite HC reads activation without a predecessor producer");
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
            "Composite HC requires a single writer per range; reuse not yet supported");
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
            b.endereco<=UINT64_MAX-b.elementos*largura,"Invalid composite HC span");
        for(uint32_t j=0;j<i;++j) {
            if(a[j].buffer==a[i].buffer)continue;
            const auto o=vinculo(v,a[j]);
            exigir(!(b.endereco<o.endereco+o.elementos*bytes_elemento(o.dtype) &&
                o.endereco<b.endereco+b.elementos*largura),"Composite HC alias rejected");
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
        "Composite HC down/up/inject contract required");
    bool up32=false;
    // R72: up N10240/K320 com N32 por tarefa (duas waves, um tile N16 cada).
    up32=n==10240 && k==320 && t.quantidade==32 && t.inicio%32==0 && n-t.inicio>=32;
    exigir(m>=1 && m<=32 && t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio<n &&
        t.inicio%16==0 && (up32 || t.quantidade==std::min<uint64_t>(16,n-t.inicio)),"Composite HC GEMM tile mismatch");
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    exigir(t.acessos_quantidade==2+rows,"Composite HC GEMM accesses mismatch");
    const auto x=vinculo(v,a[0]),w=vinculo(v,a[1]),y=vinculo(v,a[2]);
    exigir(x.dtype==2 && x.elementos==m*k && x.imutavel<=1 && w.dtype==2 && w.elementos==n*k &&
        w.imutavel==1 && (y.dtype==2 || y.dtype==1) && y.elementos==m*n && !y.imutavel &&
        a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[1].buffer!=a[2].buffer,
        "Composite HC GEMM BF16/BF16/(BF16|F32) mismatch");
    for(uint32_t i=0;i<2;++i)
        exigir(a[i].modo==1 && !inicio_acesso_hc(a[i]) && quantidade_acesso_hc(a[i])==(i?n*k:m*k),
            "Composite HC GEMM span mismatch");
    for(uint32_t r=0;r<rows;++r)
        exigir(a[2+r].buffer==a[2].buffer && a[2+r].modo==2 && quantidade_acesso_hc(a[2+r])==t.quantidade &&
            inicio_acesso_hc(a[2+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"HC composite GEMM output mismatch");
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
        "Composite HC GSU down(G6)/inject(G13) contract required");
    exigir(m>=1 && m<=32 && t.cabeca>=0 && uint64_t(t.cabeca)<(m+15)/16 && t.inicio<n &&
        t.inicio%16==0 && t.quantidade==std::min<uint64_t>(16,n-t.inicio),"Composite HC GSU tile mismatch");
    const uint64_t nb=(n+15)/16,mb=(m+15)/16,base=(uint64_t(t.cabeca)*nb+t.inicio/16)*gsu*256,
        parciais=mb*nb*gsu*256;
    if(t.opcode==uint32_t(Opcode::GEMM_PARCIAL)) {
        exigir(t.acessos_quantidade==3,"Partial HC GSU accesses mismatch");
        const auto x=vinculo(v,a[0]),w=vinculo(v,a[1]),p=vinculo(v,a[2]);
        exigir(x.dtype==2 && x.elementos==m*k && x.imutavel<=1 && w.dtype==2 && w.elementos==n*k && w.imutavel==1 &&
            p.dtype==1 && p.elementos==parciais && !p.imutavel &&
            a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[1].buffer!=a[2].buffer,
            "Partial HC GSU BF16/BF16/F32 mismatch");
        for(uint32_t i=0;i<2;++i)
            exigir(a[i].modo==1 && !inicio_acesso_hc(a[i]) && quantidade_acesso_hc(a[i])==(i?n*k:m*k),
                "Partial HC GSU span mismatch");
        const uint64_t ip=inicio_acesso_hc(a[2]);
        exigir(a[2].modo==2 && quantidade_acesso_hc(a[2])==256 && ip>=base && ip<base+gsu*256 && (ip-base)%256==0,
            "HC GSU partial outside the tile");
        const uint64_t g_=(ip-base)/256,nit=k/bloco,q=nit/gsu,r=nit%gsu,
            b0=sk2 ? (g_/4 ? nit/2 : 0) : g_*q+std::min(g_,r),b1=sk2 ? (g_/4 ? nit : nit/2) : b0+q+(g_<r?1:0);
        exigir(parametro_host(g,t,Parametro::K_INICIO)==b0*bloco &&
            parametro_host(g,t,Parametro::K_QUANTIDADE)==(b1-b0)*bloco,"K range of HC GSU slice mismatch (GSUC)");
        conferir_spans_distintos(v,a,3);
        return;
    }
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    bool silu=false;
    // R72: soma do down com o scaled_silu fundido (HC=4): saídas silu depois das saídas down.
    silu=down && parametro_host(g,t,Parametro::HC)==4 && t.acessos_quantidade==1+2*rows;
    exigir(t.acessos_quantidade==(silu ? 1+2*rows : 1+rows),"HC GSU sum accesses mismatch");
    const auto p=vinculo(v,a[0]),y=vinculo(v,a[1]);
    exigir(p.dtype==1 && p.elementos==parciais && !p.imutavel && a[0].modo==1 && inicio_acesso_hc(a[0])==base &&
        quantidade_acesso_hc(a[0])==gsu*256,"HC GSU slices read mismatch");
    exigir((y.dtype==2 || y.dtype==1) && y.elementos==m*n && !y.imutavel && a[0].buffer!=a[1].buffer,
        "HC GSU output (BF16|F32) mismatch");
    for(uint32_t r=0;r<rows;++r)
        exigir(a[1+r].buffer==a[1].buffer && a[1+r].modo==2 && quantidade_acesso_hc(a[1+r])==t.quantidade &&
            inicio_acesso_hc(a[1+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"HC GSU sum output mismatch");
    if(silu) {
        const auto s=vinculo(v,a[1+rows]);
        exigir(y.dtype==2 && s.dtype==2 && s.elementos==m*n && !s.imutavel && a[1+rows].buffer!=a[0].buffer &&
            a[1+rows].buffer!=a[1].buffer,"HC GSU fused silu output (BF16) mismatch");
        for(uint32_t r=0;r<rows;++r)
            exigir(a[1+rows+r].buffer==a[1+rows].buffer && a[1+rows+r].modo==2 &&
                quantidade_acesso_hc(a[1+rows+r])==t.quantidade &&
                inicio_acesso_hc(a[1+rows+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"HC GSU silu output mismatch");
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
        "Composite HC combine+norm requires HC4/Gemma/eps 1e-6");
    const uint64_t row=uint64_t(t.requisicao),h=uint64_t(t.cabeca),base=(row*4+h)*2560;
    const uint64_t rows=vinculo(v,a[2]).elementos/10240;
    exigir(rows>=1 && rows<=32 && row<rows,"HC combine+norm T1-32 required");
    acesso(v,a[0],1,row*2560,2560,rows*2560,"HC combine+norm block mismatch");
    acesso(v,a[1],1,row*4,4,rows*4,"Raw HC combine+norm mismatch");
    acesso(v,a[2],1,base,2560,rows*10240,"Hyper HC combine+norm mismatch");
    acesso(v,a[3],2,base,2560,rows*10240,"HC combine+norm output mismatch");
    exigir(a[4].modo==1 && inicio_acesso_hc(a[4])==h*2560 && quantidade_acesso_hc(a[4])==2560 &&
        vinculo(v,a[4]).dtype==2 && vinculo(v,a[4]).elementos==10240 && vinculo(v,a[4]).imutavel==1,
        "HC combine+norm norm weight mismatch");
    acesso(v,a[5],2,base,2560,rows*10240,"Normed HC combine+norm mismatch");
    for(uint32_t i=0;i<6;++i)for(uint32_t j=0;j<i;++j)exigir(a[i].buffer!=a[j].buffer,"HC combine+norm requires distinct buffers");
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
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX,"Composite HC up+mix contract required");
    exigir(m>=1 && m<=16 && t.cabeca==0 && t.inicio%16==0 && t.inicio<2560 && t.quantidade==16,
        "Composite HC up+mix tile mismatch");
    exigir(t.acessos_quantidade==2+9*m,"Composite HC up+mix accesses mismatch");
    const uint32_t iu=2,in=2+4*uint32_t(m),im=2+8*uint32_t(m);
    const auto x=vinculo(v,a[0]),w=vinculo(v,a[1]);
    exigir(x.dtype==2 && x.elementos==m*k && x.imutavel<=1 && w.dtype==2 && w.elementos==n*k && w.imutavel==1,
        "HC up+mix silu/weight BF16 mismatch");
    for(uint32_t i=0;i<2;++i)
        exigir(a[i].modo==1 && !inicio_acesso_hc(a[i]) && quantidade_acesso_hc(a[i])==(i?n*k:m*k),
            "HC up+mix span mismatch");
    for(uint32_t h=0;h<4;++h)
        for(uint32_t r=0;r<m;++r) {
            exigir(a[iu+h*m+r].buffer==a[iu].buffer && a[in+4*r+h].buffer==a[in].buffer,
                "HC up+mix streams mismatch");
            acesso(v,a[iu+h*m+r],2,r*n+h*2560+t.inicio,16,m*n,"HC up+mix up output mismatch");
            acesso(v,a[in+4*r+h],1,(r*4+h)*2560+t.inicio,16,m*n,"Normed HC up+mix mismatch");
        }
    for(uint32_t r=0;r<m;++r) {
        exigir(a[im+r].buffer==a[im].buffer,"HC up+mix streams mismatch");
        acesso(v,a[im+r],2,r*2560+t.inicio,16,m*2560,"HC up+mix mix output mismatch");
    }
    const AcessoGPU cinco[]={a[0],a[1],a[iu],a[in],a[im]};
    for(uint32_t i=0;i<5;++i)for(uint32_t j=0;j<i;++j)
        exigir(cinco[i].buffer!=cinco[j].buffer,"HC up+mix requires distinct buffers");
    conferir_spans_distintos(v,cinco,5);
}
void residual(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(parametro_host(g,t,Parametro::HC)==4 && !t.flags && t.requisicao>=0 && t.requisicao<32,
        "Composite HC residual requires HC4");
    const uint64_t row=uint64_t(t.requisicao);
    const auto op=t.opcode;
    if(op==uint32_t(Opcode::HC_ATIVAR)) {
        const uint64_t rows=vinculo(v,a[0]).elementos/320;
        exigir(t.acessos_quantidade==2 && !t.inicio && t.quantidade==320 && rows>=1 && rows<=32 && row<rows,
            "Composite HC scaled_silu mismatch");
        acesso(v,a[0],1,row*320,320,rows*320,"Composite HC scaled_silu input mismatch");
        acesso(v,a[1],2,row*320,320,rows*320,"HC composite scaled_silu output mismatch");
        conferir_spans_distintos(v,a,2);
        exigir(a[0].buffer!=a[1].buffer,"HC scaled_silu requires distinct buffers");
        return;
    }
    const bool mix=op==uint32_t(Opcode::HC_MISTURAR);
    exigir(t.acessos_quantidade==(mix?9u:10u) && t.quantidade==512 && t.inicio%512==0 && t.inicio<2560,
        "Composite HC residual tile mismatch");
    const uint64_t rows=vinculo(v,a[0]).elementos/2560,off=t.inicio;
    exigir(rows>=1 && rows<=32 && row<rows,"Composite HC residual T1-32 required");
    if(mix) {
        acesso(v,a[0],2,row*2560+off,512,rows*2560,"HC composite mix output mismatch");
        for(uint32_t h=0;h<4;++h) {
            const uint64_t base=(row*4+h)*2560+off;
            acesso(v,a[1+2*h],1,base,512,rows*10240,"Normed HC composite mix mismatch");
            acesso(v,a[2+2*h],1,base,512,rows*10240,"Composite HC mix gate mismatch");
            exigir(a[1+2*h].buffer==a[1].buffer && a[2+2*h].buffer==a[2].buffer,"HC mix streams mismatch");
        }
        exigir(a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[1].buffer!=a[2].buffer,
            "HC mix requires distinct buffers");
        conferir_spans_distintos(v,a,3);
        return;
    }
    acesso(v,a[0],1,row*2560+off,512,rows*2560,"Composite HC inject block mismatch");
    acesso(v,a[1],1,row*4,4,rows*4,"Raw HC composite inject mismatch");
    for(uint32_t h=0;h<4;++h) {
        const uint64_t base=(row*4+h)*2560+off;
        acesso(v,a[2+2*h],1,base,512,rows*10240,"Composite Hyper HC inject mismatch");
        acesso(v,a[3+2*h],2,base,512,rows*10240,"HC composite inject output mismatch");
        exigir(a[2+2*h].buffer==a[2].buffer && a[3+2*h].buffer==a[3].buffer,"HC inject streams mismatch");
    }
    const uint32_t ids[]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer};
    for(uint32_t i=0;i<4;++i)for(uint32_t j=0;j<i;++j)exigir(ids[i]!=ids[j],"HC inject requires distinct buffers");
    const AcessoGPU quatro[]={a[0],a[1],a[2],a[3]};
    conferir_spans_distintos(v,quatro,4);
}
}
void admitir_hc_composto(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==g.nbuffers,"Composite list bindings mismatch");
    struct Escrita {uint32_t buffer;uint64_t inicio,fim;uint32_t tarefa;};
    std::vector<Escrita> escritas;
    std::vector<char> hc(g.tarefas.size(),0);
    for(const auto& t:g.tarefas) {
        exigir(t.id<g.tarefas.size() && t.acessos_inicio<=g.acessos.size() &&
            t.acessos_quantidade<=g.acessos.size()-t.acessos_inicio &&
            t.deps_inicio<=g.deps.size() && t.deps_quantidade<=g.deps.size()-t.deps_inicio,
            "Composite accesses/dependencies outside the list");
        const auto* a=g.acessos.data()+t.acessos_inicio;
        bool escreve_bf16=false;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            exigir(a[i].buffer<v.size(),"Composite binding outside the list");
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
            exigir(escreve_bf16,"Composite HC residual requires BF16 publication");
            hc_composto::residual(g,v,t,a);
        } else exigir(!escreve_bf16,"Composite BF16 writer without HC contract");
        if(!escreve_bf16 && !corpo_gemm)continue;
        hc[t.id]=1;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            exigir(a[i].modo==1 || a[i].modo==2,"Composite HC rejects read-write on the same access");
            if(a[i].modo==2)escritas.push_back({a[i].buffer,inicio_acesso_hc(a[i]),
                inicio_acesso_hc(a[i])+quantidade_acesso_hc(a[i]),t.id});
        }
    }
    std::sort(escritas.begin(),escritas.end(),[](const auto& a,const auto& b) {
        return a.buffer<b.buffer || (a.buffer==b.buffer && a.inicio<b.inicio);
    });
    for(size_t i=1;i<escritas.size();++i)
        exigir(escritas[i].buffer!=escritas[i-1].buffer || escritas[i].inicio>=escritas[i-1].fim,
            "Composite HC requires a single writer per range; reuse not yet supported");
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
                exigir(it->inicio<=cursor,"Composite HC reads mutable range without a writer (gap)");
                exigir(it->tarefa!=t.id && std::binary_search(deps.begin(),deps.end(),it->tarefa),
                    "Composite HC RAW/WAR without direct dependency on the writer");
                cursor=std::max(cursor,it->fim);
            }
            exigir(cursor>=fim,"Composite HC reads activation without a predecessor producer");
        }
    }
}
#include "gdn_composto.h"
#include "qsa_composto.h"
#include "moe_composto.h"
// R33: admissao HOST unica da lista composta (despacho por faixa de CORPO).
#include "admissao_composta.h"
void admitir_norma_hc(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==3 && g.nbuffers==3,"HC norm requires three bindings");
    const auto x=v[0],w=v[1],y=v[2];
    exigir(x.dtype==2 && (w.dtype==2 || w.dtype==1) && y.dtype==2 &&
        x.imutavel && w.imutavel && !y.imutavel && w.elementos==10240 &&
        x.elementos==y.elementos && x.elementos%10240==0 &&
        x.elementos>=10240 && x.elementos<=32*10240,"Invalid HC BF16 T1-32 boundary");
    const uint64_t ends[]={x.endereco,w.endereco,y.endereco};
    const uint64_t sizes[]={x.elementos*2,w.elementos*bytes_elemento(w.dtype),y.elementos*2};
    for(unsigned i=0;i<3;++i) {
        exigir(ends[i] && ends[i]<=UINT64_MAX-sizes[i],"Invalid HC span");
        for(unsigned j=0;j<i;++j)
            exigir(!(ends[i]<ends[j]+sizes[j] && ends[j]<ends[i]+sizes[i]),"HC alias rejected");
    }
    const uint32_t rows=uint32_t(x.elementos/2560);
    exigir(g.tarefas.size()==rows+1 && g.acessos.size()==rows*3,"Incomplete HC list");
    for(uint32_t row=0;row<rows;++row) {
        const auto t=g.tarefas[row];
        exigir(t.id==row && t.opcode==uint32_t(Opcode::NORMA) && t.quantidade==2560 &&
            t.acessos_inicio==row*3 && t.acessos_quantidade==3 && !t.deps_quantidade &&
            parametro_host(g,t,Parametro::CORPO)==1 &&
            parametro_host(g,t,Parametro::GEMMA)==1 &&
            parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu,"Gemma HC contract mismatch");
        for(uint32_t i=0;i<3;++i) {
            const auto a=g.acessos[row*3+i];
            const uint64_t inicio=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32);
            const uint64_t n=uint64_t(a.quantidade_lo)|(uint64_t(a.quantidade_hi)<<32);
            exigir(a.buffer==i && a.modo==(i==2?2u:1u) && n==2560 &&
                inicio==uint64_t(i==1?row%4:row)*2560,"HC group/weight mismatch");
        }
    }
    exigir(g.tarefas.back().opcode==uint32_t(Opcode::FIM) &&
        !g.tarefas.back().acessos_quantidade && g.tarefas.back().deps_quantidade==rows,
        "HC END must depend on all norms");
}
}
