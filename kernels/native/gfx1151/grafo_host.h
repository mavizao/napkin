// Proprietário comum dos helpers host MKG1 e arena HIP.
// Extraído sem alterar o protocolo do prover; a migração do consumidor é separada.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <hip/hip_runtime_api.h>
#include "runtime_hip.h"
#include "dimensoes_modelo.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
namespace megakernel::host {
// Tetos exclusivos: o perfil legado conserva nt<100000. Opt-in do caller
// exige DLL capaz de configurar o limite; isto não comprova residência GPU.
inline constexpr uint32_t LIMITE_TAREFAS_PADRAO=100000;
// D-R32-2: teto 2^20 (passo de decode com U3+U4+U5 num lancamento). Os buffers de
// controle (visitas/tarefas/bandeiras do programa estatico) sao dimensionados pelo numero
// real de tarefas do grafo, nunca pelo teto; indices/offsets seguem uint32.
inline constexpr uint32_t LIMITE_TAREFAS_MAXIMO=1048576;
inline void hip(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
inline void exigir(bool ok, const char* mensagem) { if (!ok) throw std::runtime_error(mensagem); }
inline std::vector<char> ler(const std::string& nome) {
    std::ifstream f(nome,std::ios::binary);
    exigir(bool(f),"Arquivo ausente");
    return {(std::istreambuf_iterator<char>(f)),{}};
}
template<class T> T campo(const std::vector<char>& bytes,size_t offset) {
    exigir(offset<=bytes.size() && sizeof(T)<=bytes.size()-offset,"Campo truncado");
    T v; std::memcpy(&v,bytes.data()+offset,sizeof(T)); return v;
}
template<class T> std::vector<T> registros(const std::vector<char>& bytes) {
    exigir(bytes.size()%sizeof(T)==0,"Registro truncado");
    std::vector<T> v(bytes.size()/sizeof(T));
    if (!bytes.empty()) std::memcpy(v.data(),bytes.data(),bytes.size());
    return v;
}
struct Arena {
    struct Mapeada { void* host=nullptr; void* device=nullptr; size_t bytes=0, orcados=0; bool selada=false; };
    std::vector<void*> alocacoes;
    std::vector<Mapeada> mapeadas;
    size_t limite_mapeado=0, bytes_host_logicos=0, bytes_host_orcados=0, tentativas_host=0;
    size_t bloco_bytes=0, limite_bytes=std::numeric_limits<size_t>::max();
    size_t bytes_reservados=0, bytes_logicos=0, tentativas_malloc=0, reservas_logicas=0;
    char* bloco_atual=nullptr;
    size_t bloco_usado=0;
    Arena()=default;
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;
    ~Arena() {
        for (auto& p:mapeadas) if(p.host)hipHostFree(p.host);
        for (void* p:alocacoes) hipFree(p);
    }
    void configurar_mapeadas(size_t limite) {
        exigir(alocacoes.empty() && mapeadas.empty() && !reservas_logicas && !tentativas_malloc,
               "Configurar memoria mapeada antes da primeira reserva");
        exigir(limite>0,"Limite mapeado positivo exigido");
        limite_mapeado=limite;
    }
    void* reservar_mapeada(size_t bytes) {
        exigir(bytes && bytes<=std::numeric_limits<size_t>::max()-4095,"Reserva mapeada vazia/excessiva");
        const size_t paginas=(bytes+4095)/4096*4096;
        exigir(limite_mapeado && paginas<=limite_mapeado && bytes_host_orcados<=limite_mapeado-paginas,
               "Memoria mapeada excede limite antes hipHostMalloc");
        exigir(paginas<=limite_bytes && bytes_reservados<=limite_bytes-paginas,
               "Reserva mapeada excede limite total da arena");
        int pode=0;hip(hipDeviceGetAttribute(&pode,hipDeviceAttributeCanMapHostMemory,0));
        exigir(pode!=0,"Device0 nao comprova memoria host mapeada");
        // Registro anterior a HIP: um pointer parcial nunca perde seu owner.
        mapeadas.push_back({});auto& p=mapeadas.back();++tentativas_host;
        const auto erro=hipHostMalloc(&p.host,bytes,hipHostMallocMapped);
        if(p.host) {
            p.bytes=bytes;p.orcados=paginas;
            bytes_host_logicos+=bytes;bytes_host_orcados+=paginas;
            bytes_reservados+=paginas;bytes_logicos+=bytes;++reservas_logicas;
        }
        hip(erro);exigir(p.host!=nullptr,"hipHostMalloc retornou pointer nulo");
        hip(hipHostGetDevicePointer(&p.device,p.host,0));
        exigir(p.device && reinterpret_cast<uintptr_t>(p.device)%256==0,
               "Alias GPU mapeado nulo/desalinhado");
        return p.device;
    }
    void* host_mapeado(uint64_t endereco,uint64_t bytes) const {
        for(const auto& p:mapeadas) {
            const uint64_t base=reinterpret_cast<uint64_t>(p.device);
            if(base && endereco>=base && endereco-base<=p.bytes && bytes<=p.bytes-(endereco-base))
                return static_cast<char*>(p.host)+(endereco-base);
        }
        return nullptr;
    }
    bool mapeada_selada(uint64_t endereco,uint64_t bytes) const {
        for(const auto& p:mapeadas) {
            const uint64_t base=reinterpret_cast<uint64_t>(p.device);
            if(p.selada && base && endereco>=base && endereco-base<=p.bytes && bytes<=p.bytes-(endereco-base))return true;
        }
        return false;
    }
    void selar_mapeada(uint64_t endereco,uint64_t bytes) {
        for(auto& p:mapeadas) {
            const uint64_t base=reinterpret_cast<uint64_t>(p.device);
            if(base && endereco>=base && endereco-base<=p.bytes && bytes<=p.bytes-(endereco-base))p.selada=true;
        }
    }
    void configurar(size_t bloco,size_t limite) {
        exigir(alocacoes.empty() && mapeadas.empty() && !reservas_logicas && !tentativas_malloc,
            "Configurar arena somente antes da primeira reserva");
        exigir(limite>0 && (!bloco || (bloco>=256 && bloco<=64*1024*1024 && bloco%256==0)),
            "Arena exige limite positivo e bloco0 ou multiplo256 ate64MiB");
        bloco_bytes=bloco;limite_bytes=limite;
    }
    template<class T> static size_t bytes_pedido(size_t n) {
        static_assert(alignof(T)<=256,"Arena admite alinhamento de tipos ate256");
        n=std::max(size_t(1),n);
        exigir(n<=std::numeric_limits<size_t>::max()/sizeof(T),"Tamanho da reserva arena excedido");
        return n*sizeof(T);
    }
    void configurar_pedidos(const std::vector<size_t>& pedidos) {
        // Orçamento dos pais desta sequência concreta, incluindo seções vazias.
        // O teto64MiB de cada bloco é o contrato existente, não um cap do grafo.
        exigir(!pedidos.empty(),"Sequencia de reservas da arena vazia");
        size_t soma=0;
        for(size_t bytes:pedidos) {
            exigir(bytes && bytes<=std::numeric_limits<size_t>::max()-255,
                   "Pedido da arena vazio/excessivo");
            const size_t alinhados=(bytes+255)/256*256;
            exigir(soma<=std::numeric_limits<size_t>::max()-alinhados,
                   "Orcamento alinhado da arena excedido");
            soma+=alinhados;
        }
        const size_t bloco=std::min(soma,size_t(64)*1024*1024);
        size_t limite=0,usado=0;bool pai=false;
        for(size_t bytes:pedidos) {
            size_t adicional=0;
            if(bytes>bloco) adicional=bytes;
            else {
                const size_t alinhados=(bytes+255)/256*256;
                if(!pai || alinhados>bloco-usado) {adicional=bloco;pai=true;usado=0;}
                usado+=alinhados;
            }
            exigir(limite<=std::numeric_limits<size_t>::max()-adicional,
                   "Orcamento dos pais da arena excedido");
            limite+=adicional;
        }
        configurar(bloco,limite);
    }
    void* alocar_pai(size_t bytes,size_t logicos) {
        exigir(bytes<=limite_bytes && bytes_reservados<=limite_bytes-bytes,
            "Arena excede orcamento fisico antes de hipMalloc");
        exigir(tentativas_malloc<std::numeric_limits<size_t>::max(),"Ordinal hipMalloc excedido");
        ++tentativas_malloc;
        void* p=nullptr;auto e=hipMalloc(&p,bytes);
        if(e!=hipSuccess)throw std::runtime_error("hipMalloc ordinal="+std::to_string(tentativas_malloc)+
            " bytes="+std::to_string(bytes)+" pedido_logico="+std::to_string(logicos)+
            " reservado="+std::to_string(bytes_reservados)+" limite="+std::to_string(limite_bytes)+
            ": "+hipGetErrorString(e));
        if(!p || (bloco_bytes && reinterpret_cast<uintptr_t>(p)%256)) {
            if(p)hipFree(p);
            throw std::runtime_error("hipMalloc retornou pointer nulo/desalinhado para arena256");
        }
        // Falha no bookkeeping HOST não perde o único proprietário do pai.
        try { alocacoes.push_back(p); }
        catch(...) {hipFree(p);throw;}
        bytes_reservados+=bytes;
        return p;
    }
    template<class T> T* reservar(size_t n) {
        const size_t bytes=bytes_pedido<T>(n);
        exigir(bytes_logicos<=std::numeric_limits<size_t>::max()-bytes &&
            reservas_logicas<std::numeric_limits<size_t>::max(),"Contagem logica da arena excedida");
        void* p=nullptr;
        if(!bloco_bytes || bytes>bloco_bytes) p=alocar_pai(bytes,bytes);
        else {
            size_t alinhados=(bytes+255)/256*256; // bytes<=64MiB: soma não pode transbordar.
            if(!bloco_atual || alinhados>bloco_bytes-bloco_usado) {
                auto* novo=static_cast<char*>(alocar_pai(bloco_bytes,bytes));
                bloco_atual=novo;bloco_usado=0;
            }
            p=bloco_atual+bloco_usado;bloco_usado+=alinhados;
        }
        bytes_logicos+=bytes;++reservas_logicas;
        return static_cast<T*>(p);
    }
    // R38 (proposta a, opt-in): soma alinhada dos pedidos, igual à de configurar_pedidos.
    static size_t soma_pedidos(const std::vector<size_t>& pedidos) {
        size_t soma=0;
        for(size_t bytes:pedidos) {
            exigir(bytes && bytes<=std::numeric_limits<size_t>::max()-255,"Pedido da arena vazio/excessivo");
            const size_t alinhados=(bytes+255)/256*256;
            exigir(soma<=std::numeric_limits<size_t>::max()-alinhados,"Orcamento alinhado da arena excedido");
            soma+=alinhados;
        }
        return soma;
    }
    // R38 (proposta a, opt-in): adota uma faixa já reservada por outro owner (arena de
    // capturas da sessão). Não chama hipMalloc nem hipFree: `alocacoes` fica vazia e a
    // faixa só volta ao fechar a sessão. Pedido fora da faixa recusa (limite=bytes).
    void adotar(char* base,size_t bytes) {
        exigir(alocacoes.empty() && mapeadas.empty() && !reservas_logicas && !tentativas_malloc,
            "Adotar faixa somente em arena vazia");
        exigir(base && bytes && reinterpret_cast<uintptr_t>(base)%256==0 && bytes%256==0,
            "Faixa adotada nula/desalinhada");
        bloco_bytes=bytes;limite_bytes=bytes;bytes_reservados=bytes;
        bloco_atual=base;bloco_usado=0;
    }
    template<class T> T* copiar(const std::vector<T>& v) {
        T* p=reservar<T>(v.size());
        if (!v.empty()) hip(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
        return p;
    }
};
struct GrafoHost {
    uint32_t nbuffers;
    std::vector<TarefaGPU> tarefas;
    std::vector<AcessoGPU> acessos;
    std::vector<ParametroGPU> parametros;
    std::vector<uint32_t> deps, offsets, filhos;
};
inline GrafoHost carregar_grafo_bytes(const std::vector<char>& raw,
        uint32_t limite_tarefas=LIMITE_TAREFAS_PADRAO) {
    exigir(limite_tarefas>=LIMITE_TAREFAS_PADRAO && limite_tarefas<=LIMITE_TAREFAS_MAXIMO,
           "Limite de tarefas fora da capacidade admitida");
    exigir(raw.size()>=256 && std::memcmp(raw.data(),"MKG1",4)==0 && campo<uint32_t>(raw,4)==VERSAO_GRAFO && campo<uint32_t>(raw,8)==6,"Cabecalho MKG1 invalido");
    std::array<std::vector<char>,6> dados;
    const char* nomes[]={"tarefas","dependencias","acessos","parametros","filhos_offsets","filhos_ids"};
    uint64_t esperado=256;
    for (int i=0;i<6;++i) {
        std::array<char,24> nome={}; std::memcpy(nome.data(),nomes[i],std::strlen(nomes[i]));
        exigir(std::memcmp(raw.data()+16+i*40,nome.data(),24)==0,"Nome de secao invalido");
        uint64_t n=campo<uint64_t>(raw,40+i*40), off=campo<uint64_t>(raw,48+i*40);
        exigir(off==esperado && off<=raw.size() && n<=(raw.size()-off)/4,"Secao fora do arquivo");
        dados[i]={raw.begin()+off,raw.begin()+off+4*n}; esperado=off+4*n;
    }
    exigir(esperado==raw.size(),"Dados excedentes no grafo");
    GrafoHost g{campo<uint32_t>(raw,12),registros<TarefaGPU>(dados[0]),registros<AcessoGPU>(dados[2]),
        registros<ParametroGPU>(dados[3]),registros<uint32_t>(dados[1]),registros<uint32_t>(dados[4]),registros<uint32_t>(dados[5])};
    size_t nt=g.tarefas.size(); exigir(nt>0 && nt<limite_tarefas && g.nbuffers>0,"Grafo vazio/excessivo");
    exigir(g.offsets.size()==nt+1 && g.offsets.front()==0 && g.offsets.back()==g.filhos.size(),"CSR invalido");
    std::vector<std::vector<uint32_t>> filhos(nt);
    size_t dep=0, acesso=0, param=0;
    // R85 (opt-in): duplicata de predecessor por carimbo (O(deps)) em vez de std::find nos pais já vistos
    // (O(deps^2): uma tarefa sumidouro com ~1e5 deps custava ~7 s na lista t1 nível 4). Mesma condição de recusa.
    std::vector<uint32_t> carimbo(nt,0);
    for (size_t i=0;i<nt;++i) {
        auto t=g.tarefas[i];
        exigir(t.id==i && t.flags==0 && std::all_of(std::begin(t.reservados),std::end(t.reservados),[](auto x){return x==0;}),"Tarefa invalida");
        exigir(t.deps_inicio==dep && t.acessos_inicio==acesso && t.parametros_inicio==param,"Offsets nao contiguos");
        exigir(dep<=g.deps.size() && t.deps_quantidade<=g.deps.size()-dep && acesso<=g.acessos.size() &&
            t.acessos_quantidade<=g.acessos.size()-acesso && param<=g.parametros.size() && t.parametros_quantidade<=g.parametros.size()-param,"Faixa de secao invalida");
        for (uint32_t j=0;j<t.deps_quantidade;++j) {
            auto d=g.deps[dep+j]; exigir(d<nt && d!=i && carimbo[d]!=uint32_t(i)+1,"Predecessor invalido/duplicado");
            carimbo[d]=uint32_t(i)+1; filhos[d].push_back(uint32_t(i));
        }
        dep+=t.deps_quantidade; acesso+=t.acessos_quantidade; param+=t.parametros_quantidade;
    }
    exigir(dep==g.deps.size() && acesso==g.acessos.size() && param==g.parametros.size(),"Registros sem proprietario");
    for (size_t i=0;i<nt;++i) {
        exigir(g.offsets[i]<=g.offsets[i+1] && g.offsets[i+1]<=g.filhos.size(),"CSR excedido");
        exigir(std::vector<uint32_t>(g.filhos.begin()+g.offsets[i],g.filhos.begin()+g.offsets[i+1])==filhos[i],"CSR difere dos predecessores");
    }
    std::vector<uint32_t> pendentes, prontos;
    for (auto t:g.tarefas) { pendentes.push_back(t.deps_quantidade); if (!t.deps_quantidade) prontos.push_back(t.id); }
    size_t visitados=0;
    while (!prontos.empty()) { auto id=prontos.back(); prontos.pop_back(); ++visitados;
        for (auto f:filhos[id]) if (!--pendentes[f]) prontos.push_back(f); }
    exigir(visitados==nt,"Ciclo no grafo");
    return g;
}
inline void validar_grid(uint32_t grid,uint32_t maximo) { exigir(grid && grid<=maximo,"Grid excede residencia calculada"); }
inline size_t bytes_elemento(uint32_t tipo) {
    return tipo==1 || tipo==4 ? 4 : tipo==2 ? 2 : tipo==3 ? 1 : tipo==5 ? 8 : 0;
}
inline uint64_t parametro_host(const GrafoHost& g,const TarefaGPU& t,Parametro id,uint64_t padrao=0) {
    for (uint32_t i=t.parametros_inicio;i<t.parametros_inicio+t.parametros_quantidade;++i)
        if (g.parametros[i].id==uint32_t(id))
            return uint64_t(g.parametros[i].valor_lo)|(uint64_t(g.parametros[i].valor_hi)<<32);
    return padrao;
}
inline std::vector<bool> validar_paginas(const GrafoHost& g,const std::vector<VinculoGPU>& layout,const std::vector<char>& dados) {
    std::vector<bool> verificados(g.nbuffers,false);
    for (auto t:g.tarefas) {
        uint32_t indice=0;
        switch (static_cast<Opcode>(t.opcode)) {
            case Opcode::QSA_CACHE: indice=3; break;
            case Opcode::QSA_COMPRIMIR: case Opcode::QSA_PONTUAR: indice=2; break;
            case Opcode::QSA_ATENDER: indice=5; break;
            default: continue;
        }
        exigir(t.acessos_quantidade>indice,"Tabela de paginas ausente");
        uint32_t id=g.acessos[t.acessos_inicio+indice].buffer;
        exigir(id<g.nbuffers,"Tabela de paginas fora do binding");
        if (verificados[id]) continue;
        verificados[id]=true;
        auto b=layout[id]; exigir(b.dtype==4 && b.imutavel,"Tabela de paginas deve ser I32 imutavel");
        std::vector<bool> usados(size_t(b.elementos),false);
        for (uint64_t i=0;i<b.elementos;++i) {
            int32_t p=campo<int32_t>(dados,size_t(b.endereco+i*4));
            if (p<0 || uint64_t(p)>=b.elementos || usados[size_t(p)]) {
                std::fprintf(stderr,"Tabela=%u indice=%llu pagina=%d limite=%llu\n",id,(unsigned long long)i,p,(unsigned long long)b.elementos);
                throw std::runtime_error("Tabela de paginas nao e bijetiva");
            }
            usados[size_t(p)]=true;
        }
    }
    return verificados;
}
inline std::vector<uint64_t> carregar_catalogo(const std::string& pasta,const GrafoHost& g,
        const std::vector<VinculoGPU>& layout,char* memoria) {
    if (!std::ifstream(pasta+"/catalogo.bin",std::ios::binary).good()) return {};
    auto raw=ler(pasta+"/catalogo.bin");
    exigir(raw.size()>=12 && std::memcmp(raw.data(),"MKC1",4)==0 && campo<uint32_t>(raw,4)==1,"Catalogo invalido");
    uint32_t n=campo<uint32_t>(raw,8);
    exigir(n && raw.size()==12+uint64_t(n)*16,"Catalogo truncado/excedente");
    std::vector<uint64_t> stride(g.nbuffers,0),tabela(size_t(g.nbuffers)*dimensoes_modelo::EXPERTS,0);
    for (auto t:g.tarefas) if (t.opcode==uint32_t(Opcode::GEMM) &&
            parametro_host(g,t,Parametro::SLOT,UINT64_MAX)!=UINT64_MAX) {
        exigir(t.acessos_quantidade==5,"GEMM expert exige ids e escalas");
        uint64_t k=parametro_host(g,t,Parametro::K),ncol=parametro_host(g,t,Parametro::N);
        exigir(k && k<=65536 && ncol && ncol<=65536,"Forma expert invalida");
        uint32_t ids[]={g.acessos[t.acessos_inicio+1].buffer,g.acessos[t.acessos_inicio+3].buffer};
        uint64_t tamanhos[]={k*ncol,((k+127)/128)*((ncol+127)/128)*4};
        for (uint32_t i=0;i<2;++i) {
            exigir(ids[i]<g.nbuffers && (!stride[ids[i]] || stride[ids[i]]==tamanhos[i]),"Stride expert inconsistente");
            stride[ids[i]]=tamanhos[i];
        }
    }
    for (uint32_t i=0;i<n;++i) {
        uint32_t id=campo<uint32_t>(raw,12+i*16),expert=campo<uint32_t>(raw,16+i*16);
        uint64_t off=campo<uint64_t>(raw,20+i*16);
        exigir(id<g.nbuffers && expert<dimensoes_modelo::EXPERTS,"Id de catalogo invalido");
        auto b=layout[id]; uint64_t bytes=b.elementos*bytes_elemento(b.dtype),tam=stride[id];
        exigir(b.imutavel && (b.dtype==1 || b.dtype==3) && tam && off>=b.endereco &&
            off-b.endereco<=bytes && tam<=bytes-(off-b.endereco) && (off-b.endereco)%tam==0,
            "Matriz expert fora do binding/stride");
        auto& destino=tabela[size_t(id)*dimensoes_modelo::EXPERTS+expert]; exigir(!destino,"Expert duplicado no catalogo");
        destino=reinterpret_cast<uint64_t>(memoria+off);
    }
    return tabela;
}

inline GrafoHost carregar_grafo(const std::string& pasta) { return carregar_grafo_bytes(ler(pasta+"/grafo.bin")); }
// DEF-A3 (R34): nomes dos códigos locais/latch para diagnóstico HOST.
inline const char* nome_erro_runtime(uint32_t erro) {
    static const char* nomes[]={"NENHUM","TIMEOUT_RESIDENCIA","TIMEOUT_FILA","FILA_EXCEDIDA",
        "TAREFA_REPETIDA","DESCRITOR_INVALIDO","OPCODE_NAO_IMPLEMENTADO","CONTADOR_INVALIDO","ERRO_LATCH_ANTERIOR"};
    return erro<=latch::ERRO_LATCH_ANTERIOR ? nomes[erro] : "DESCONHECIDO";
}
inline std::string descrever_latch(const latch::LatchErroGPU& l,uint64_t grafo=0,uint32_t ordinal=latch::SEM_TAREFA) {
    if(!l.erro) return "latch DEF-A3 limpo";
    std::string s="latch DEF-A3 armado: erro="+std::to_string(l.erro)+"("+nome_erro_runtime(l.erro)+")";
    s+=" tarefa="+(l.tarefa==latch::SEM_TAREFA ? std::string("nao_atribuida") : std::to_string(l.tarefa));
    s+=" controle=0x"; char hex[17]; std::snprintf(hex,sizeof hex,"%llx",static_cast<unsigned long long>(l.controle)); s+=hex;
    if(grafo) { std::snprintf(hex,sizeof hex,"%llx",static_cast<unsigned long long>(grafo)); s+=" child=0x"; s+=hex; }
    if(ordinal!=latch::SEM_TAREFA) s+=" ordinal="+std::to_string(ordinal);
    s+=" children_pulados="+std::to_string(l.children_pulados)+" tarefas_puladas="+std::to_string(l.tarefas_puladas)+
       " interrompidos="+std::to_string(l.interrompidos);
    return s;
}
} // namespace megakernel::host
