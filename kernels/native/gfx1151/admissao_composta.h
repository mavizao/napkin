// R33: admissão HOST única da lista composta — HC U2 + GDN U3 + PLE U3b + QSA U4 + MoE U5 + saída/MTP U6, e no gfx1151
// as formas W8A16 da INTEG (contratos_w8a16_host.h) — com UM laço e UM despacho por faixa de CORPO (faixas_corpo.h, a
// mesma tabela do device em operacoes.h).
//
// Responsabilidades:
// - contrato explícito por (opcode, CORPO) da etapa dona da faixa; tarefa da faixa sem contrato, ou faixa cuja etapa
//   não está compilada, é recusada. As formas W8A16 do gfx1151 (densa GDN e recorrência, MoE W4A16 e W8A16, QSA
//   CORPO 37 e HC W8A16) são reconhecidas antes dos contratos antigos, na mesma ordem do device, e as formas a16 da
//   PLE (ple_a16_host.h: gather Engram no CORPO 15, residual no 16, norma F32 no 18 e, sem CORPO, o PLE_HASH caller,
//   o gate a16, a conv a16 e o gather Engram) antes dos contratos antigos da PLE;
// - ids topológicos, acessos/dependências dentro da lista;
// - ativações: writer único por faixa e RAW por dependência DIRETA do writer; leitura-escrita no mesmo acesso
//   recusada;
// - estados (GDN conv/records/checkpoint/S_h, pools PLE ngram/conv, pools QSA k/v/raw/compressed, e no gfx1151 o
//   anel/registros/checkpoint da recorrência W8A16, os caches da QSA W8A16, o trabalho do roteador W4A16 e o
//   histórico BF16 da conv PLE a16): versões
//   ordenadas, todo RAW/WAR/WAW sobreposto exige dependência direta entre as tarefas;
// - grupos cooperativos W8A16: a sobreposição de gravações entre membros do mesmo grupo é aceita (o device grava
//   itens disjuntos), com os itens conferidos por contratos_w8a16::conferir_grupos por (chave, buffer, instancia) —
//   instância derivada da aresta direta entre membros, como as passadas do draft a16 —; o leitor de um buffer de
//   grupo depende diretamente de TODOS os membros que sobrepõem a leitura;
// - pesos/controles readonly conforme cada contrato (e nunca gravados).
// O catálogo de experts U5 continua conferido em conferir_bindings (conferir_catalogo_u5, antes de cat.empty()).
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por norma_hc_atom.h dentro do namespace anônimo, depois de gdn_composto.h (+ ple_composto,
//   saida_composta_host.h), qsa_composto.h, moe_composto.h e contratos_w8a16_host.h; inclui ple_a16_host.h. Substitui
//   os laços copiados
//   admitir_u3_composto (gdn_composto.h), admitir_u4_composto (qsa_composto.h) e admitir_u5_composto
//   (moe_composto.h). O harness de CPU do 395 (runtime/harness_admissao_395.py) compila este arquivo literal.
#pragma once
#include "faixas_corpo.h"
#include "contratos_w8a16_host.h"
#include "ple_a16_host.h"
namespace admissao_composta {
/**
 * Contrato de uma tarefa pela faixa do seu CORPO.
 *
 * @param g grafo
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos da tarefa
 * @param eh_estado por buffer: 1 se algum contrato o declara estado versionado (marcado aqui)
 * @param grupos membros cooperativos W8A16 (acrescentados aqui)
 * @return void
 * @throws std::runtime_error tarefa sem contrato explícito ou contrato divergente
 * @llmdoc As formas W8A16 (contratos_w8a16::tarefa) vêm antes do despacho por faixa; as formas a16 da PLE
 *   (ple_a16) vêm antes do contrato antigo do mesmo CORPO; as demais seguem o contrato antigo da faixa sem mudança.
 */
inline void tarefa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    std::vector<char>& eh_estado,std::vector<contratos_w8a16::MembroGrupo>& grupos) {
    {
        contratos_w8a16::Papel w;
        if(contratos_w8a16::tarefa(g,v,t,a,w)) {
            for(uint32_t b:w.estados)eh_estado[b]=1;
            grupos.insert(grupos.end(),w.grupos.begin(),w.grupos.end());
            return;
        }
    }
    const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
    const auto op=t.opcode;
    switch(megakernel::faixa_corpo(corpo)) {
    case megakernel::FaixaCorpo::HC: {  // U2: NORMA árvore (1), GEMM HC (2), residuais (0)
        if(op==uint32_t(Opcode::NORMA) && corpo==1) conferir_norma_hc_composta_tarefa(g,v,t,a);
        else if(op==uint32_t(Opcode::HC_INJETAR) && corpo==1) hc_composto::combine_norma(g,v,t,a);  // R72
        else if(op==uint32_t(Opcode::HC_MISTURAR) && corpo==2) hc_composto::up_misturar(g,v,t,a);  // PROF-FUSAO
        else if(op==uint32_t(Opcode::GEMM) && corpo==2) hc_composto::gemm(g,v,t,a);
        else if(corpo==2 && hc_composto::gemm_gsu_tarefa(t)) hc_composto::gemm_gsu(g,v,t,a);  // R72
        else if(!corpo && (op==uint32_t(Opcode::HC_ATIVAR) || op==uint32_t(Opcode::HC_MISTURAR) ||
                op==uint32_t(Opcode::HC_INJETAR))) {
            bool bf=false;for(uint32_t i=0;i<t.acessos_quantidade;++i)bf|=(a[i].modo&2) && v[a[i].buffer].dtype==2;
            exigir(bf,"Composite HC residual requires BF16 publication");
            hc_composto::residual(g,v,t,a);
        }
        // PORTE-395 ESPELHOS2: PLE do a16 sem CORPO (a lista da A4.3 e do Engram): o PLE_HASH caller com o contrato do
        // CORPO 15 e, em ple_a16_host.h, o gate a16, a conv a16 (histórico BF16 = estado) e o gather Engram.
        else if(!corpo && op==uint32_t(Opcode::PLE_HASH) && parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==1)
            ple_composto::literal(g,v,t,a);
        else if(std::vector<uint32_t> estados;!corpo && ple_a16::sem_corpo(g,v,t,a,estados))
            for(uint32_t b:estados)eh_estado[b]=1;
        else exigir(false,"Composite task without explicit contract (HC range 0..2, opcode/CORPO)");
        return;
    }
    case megakernel::FaixaCorpo::GDN_PLE: {  // U3 3..12, U3b-PLE 13..19
        gdn_composto::Papel p;
        if(op==uint32_t(Opcode::GEMM) && corpo==4) gdn_composto::gemm_densa(g,v,t,a);
        else if(op==uint32_t(Opcode::CONVOLUCAO) && corpo==6) gdn_composto::conv(g,v,t,a,p);
        else if(op==uint32_t(Opcode::GDN_PREPARAR) && corpo==7) gdn_composto::preparar(g,v,t,a);
        else if(op==uint32_t(Opcode::GDN_RECONSTRUIR) && corpo==8) gdn_composto::reconstruir(g,v,t,a,p);
        else if(op==uint32_t(Opcode::GDN_ATUALIZAR) && corpo==9) gdn_composto::atualizar(g,v,t,a,p);
        else if(op==uint32_t(Opcode::PUBLICAR_ESTADO) && corpo==10) gdn_composto::publicar(g,v,t,a,p);
        else if(op==uint32_t(Opcode::GDN_GATE) && corpo==11) gdn_composto::gate(g,v,t,a);
        else if(op==uint32_t(Opcode::COPIAR) && corpo==12) gdn_composto::copiar_estado(v,t,a,p);
        else if(corpo==13) ple_composto::snapshot(v,t,a,p);
        else if(corpo==14) ple_composto::publicar(g,v,t,a,p);
        else if(corpo==15 && ple_a16::gather_engram_forma(g,t)) ple_a16::gather_engram(g,v,t,a);  // ESPELHOS2: Engram
        else if(corpo==15) ple_composto::literal(g,v,t,a);
        else if(corpo==16 && ple_a16::residual_forma(g,t)) ple_a16::residual(v,t,a);  // ESPELHOS2: residual a16
        else if(corpo==16) ple_composto::bf16(v,t,a);
        else if(corpo==17 && op==uint32_t(Opcode::GEMM)) ple_composto::gemm(g,v,t,a);
        else if(corpo==18 && ple_a16::norma_forma(g,v,t,a)) ple_a16::norma(g,v,t,a);  // ESPELHOS2: norma a16 F32
        else if(corpo==18 && op==uint32_t(Opcode::NORMA)) conferir_norma_hc_composta_tarefa(g,v,t,a,18);
        else if(corpo==19) ple_composto::conv(g,v,t,a,p);
        else exigir(false,"Composite task without explicit contract (GDN/PLE range 3..19, opcode/CORPO)");
        for(const auto& e:p.estados)eh_estado[e.second]=1;
        return;
    }
    case megakernel::FaixaCorpo::QSA: {  // U4 20..29 (30..39 reservados: recusados pelo contrato; 37 = QSA W8A16 acima)
        qsa_composto_host::Papel p;qsa_composto_host::tarefa(g,v,t,a,p);
        for(uint32_t i:p.estados)eh_estado[a[i].buffer]=1;
        return;
    }
    case megakernel::FaixaCorpo::MOE: {  // U5 40..59 (só ativações; sem estado entre passos)
        moe_composto::contrato(g,v,t,a,corpo);
        return;
    }
    case megakernel::FaixaCorpo::SAIDA: {  // U6 60..69 (só ativações/readonly)
        saida_composta::tarefa(g,v,t,a,corpo);
        return;
    }
    default: exigir(false,"Composite task without explicit contract (CORPO outside ranges 0..69)");
    }
}
}  // namespace admissao_composta

/**
 * Lista composta: algum CORPO fora da faixa HC (0..2).
 *
 * @param g grafo
 * @return bool true se a lista vai à admissão única
 * @llmdoc Classificação explícita por faixa (inclui a faixa FORA >= 70, que o despacho recusa com erro alto). As formas
 *   HC W8A16 (CORPOS 1 e 2) só são admitidas aqui, numa lista que tenha outra faixa (a cadeia QSA + HC da §9.qsahc tem
 *   o CORPO 37); uma lista só de HC segue as admissões HC antigas, que não conhecem o W8A16.
 */
bool lista_composta(const GrafoHost& g) {
    for(const auto& t:g.tarefas) {
        const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
        if(megakernel::faixa_corpo(corpo)!=megakernel::FaixaCorpo::HC)return true;
        // @llmdoc O publicador PLE a16 isolado não tem CORPO. Encaminha ao contrato completo de sem_corpo;
        //   classificação não aprova dtype, faixas, readonly nem estado (ple_a16::publicar confere todos).
        const uint64_t m=parametro_host(g,t,Parametro::TAMANHO);
        if(!corpo && t.opcode==uint32_t(Opcode::PUBLICAR_ESTADO) && m>=2 && m<=4 &&
           !parametro_host(g,t,Parametro::ENTRADA_ISOLADA))return true;
    }
    return false;
}

/**
 * Admissão única da lista composta: contratos por faixa + regras de dependência de ativações e estados.
 *
 * @param g grafo
 * @param v bindings da sessão
 * @return void
 * @throws std::runtime_error contrato divergente, ids não topológicos, writer não único, RAW sem dependência direta,
 *   conflito de estado sem dependência direta ou grupo cooperativo incompleto/sobreposto
 * @llmdoc Ativações: gravações sobrepostas só entre membros do mesmo grupo cooperativo; o leitor depende diretamente
 *   de cada writer que sobrepõe a leitura (todos os membros, nos buffers de grupo). Estados: varredura por endereço
 *   que compara só os acessos sobrepostos ainda ativos; membros do mesmo grupo não conflitam entre si.
 */
void admitir_composto(const GrafoHost& g,const std::vector<VinculoGPU>& v) {
    exigir(v.size()==g.nbuffers,"Composite list bindings mismatch");
    struct Acesso {uint32_t buffer;uint64_t inicio,fim;uint32_t tarefa;uint32_t modo;};
    std::vector<Acesso> ativ,est;
    std::vector<char> eh_estado(v.size(),0);
    std::vector<contratos_w8a16::MembroGrupo> membros;
    for(const auto& t:g.tarefas) {
        exigir(t.id<g.tarefas.size() && t.acessos_inicio<=g.acessos.size() &&
            t.acessos_quantidade<=g.acessos.size()-t.acessos_inicio &&
            t.deps_inicio<=g.deps.size() && t.deps_quantidade<=g.deps.size()-t.deps_inicio,
            "Composite list accesses/dependencies outside the list");
        for(uint32_t d=0;d<t.deps_quantidade;++d)
            exigir(g.deps[t.deps_inicio+d]<t.id,"Composite list requires topological ids (backward dependency)");
        const auto* a=g.acessos.data()+t.acessos_inicio;
        for(uint32_t i=0;i<t.acessos_quantidade;++i)exigir(a[i].buffer<v.size(),"Composite list binding outside the list");
        if(t.opcode==uint32_t(Opcode::FIM)) {exigir(!t.acessos_quantidade,"Composite END without accesses");continue;}
        admissao_composta::tarefa(g,v,t,a,eh_estado,membros);
    }
    const auto grupo=contratos_w8a16::conferir_grupos(g,membros);
    std::vector<char> tem_grupo(v.size(),0);
    for(const auto& m:membros)tem_grupo[m.buffer]=1;
    // Dois acessos de tarefas distintas do mesmo grupo cooperativo (mesmo buffer): sobreposição admitida.
    auto cooperativos=[&](const Acesso& x,const Acesso& y) {
        if(x.tarefa==y.tarefa || x.buffer!=y.buffer || !tem_grupo[x.buffer])return false;
        const uint64_t i=grupo.de(x.tarefa,x.buffer);
        return i!=UINT64_MAX && i==grupo.de(y.tarefa,y.buffer);
    };
    for(const auto& t:g.tarefas) {
        const auto* a=g.acessos.data()+t.acessos_inicio;
        for(uint32_t i=0;i<t.acessos_quantidade;++i) {
            if(v[a[i].buffer].imutavel)continue;
            const uint64_t ini=inicio_acesso_hc(a[i]);
            const Acesso x{a[i].buffer,ini,ini+quantidade_acesso_hc(a[i]),t.id,a[i].modo};
            if(eh_estado[a[i].buffer])est.push_back(x);
            else {
                exigir(a[i].modo==1 || a[i].modo==2,"Composite activation rejects read-write in the same access");
                ativ.push_back(x);
            }
        }
    }
    std::vector<std::vector<uint32_t>> deps(g.tarefas.size());
    for(const auto& t:g.tarefas) {
        deps[t.id].assign(g.deps.begin()+t.deps_inicio,g.deps.begin()+t.deps_inicio+t.deps_quantidade);
        std::sort(deps[t.id].begin(),deps[t.id].end());
    }
    auto direta=[&](uint32_t depois,uint32_t antes) {
        return std::binary_search(deps[depois].begin(),deps[depois].end(),antes);
    };
    auto menor=[](const Acesso& x,const Acesso& y){return x.buffer<y.buffer || (x.buffer==y.buffer && x.inicio<y.inicio);};
    // Ativações: writer único por faixa (salvo entre membros do mesmo grupo) e RAW direto (regra U2/U3/U4/U5/U6).
    std::vector<Acesso> w;
    for(const auto& x:ativ)if(x.modo==2)w.push_back(x);
    std::sort(w.begin(),w.end(),menor);
    {
        std::vector<size_t> ativos;
        for(size_t y=0;y<w.size();++y) {
            std::vector<size_t> vivos;
            for(size_t x:ativos) {
                if(w[x].buffer!=w[y].buffer || w[x].fim<=w[y].inicio)continue;
                vivos.push_back(x);
                exigir(cooperativos(w[x],w[y]),"Composite requires a single writer per activation range; reuse not yet supported");
            }
            vivos.push_back(y);ativos.swap(vivos);
        }
    }
    for(const auto& r:ativ) {
        if(r.modo!=1)continue;
        auto it=std::upper_bound(w.begin(),w.end(),Acesso{r.buffer,r.inicio,0,0,0},menor);
        // Buffer de grupo: writers sobrepostos começam em qualquer ponto anterior; varre desde o 1º writer do buffer.
        if(tem_grupo[r.buffer])it=std::lower_bound(w.begin(),w.end(),Acesso{r.buffer,0,0,0,0},menor);
        else if(it!=w.begin() && std::prev(it)->buffer==r.buffer && std::prev(it)->fim>r.inicio)--it;
        uint64_t cursor=r.inicio;
        for(;it!=w.end() && it->buffer==r.buffer && it->inicio<r.fim;++it) {
            if(it->fim<=r.inicio)continue;
            exigir(it->inicio<=cursor,"Composite reads activation range without writer (gap)");
            exigir(it->tarefa!=r.tarefa && direta(r.tarefa,it->tarefa),"Composite RAW without direct dependency on the writer");
            cursor=std::max(cursor,it->fim);
        }
        exigir(cursor>=r.fim,"Composite reads activation without predecessor producer");
    }
    // Estados: versões ordenadas; todo conflito exige dependência direta (membros do mesmo grupo não conflitam).
    // Varredura por endereço: compara só os acessos sobrepostos ainda ativos.
    std::sort(est.begin(),est.end(),menor);
    std::vector<size_t> ativos;
    for(size_t y=0;y<est.size();++y) {
        const auto& B=est[y];
        std::vector<size_t> vivos;
        for(size_t x:ativos) {
            const auto& A=est[x];
            if(A.buffer!=B.buffer || A.fim<=B.inicio)continue;
            vivos.push_back(x);
            if(A.tarefa==B.tarefa || !((A.modo|B.modo)&2) || cooperativos(A,B))continue;
            const uint32_t depois=std::max(A.tarefa,B.tarefa),antes=std::min(A.tarefa,B.tarefa);
            exigir(direta(depois,antes),"Composite state: RAW/WAR/WAW without direct dependency between versions");
        }
        vivos.push_back(y);ativos.swap(vivos);
    }
}
