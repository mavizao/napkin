// MOTOR-RESIDENTE: rastreio de recursos HIP criados e não liberados por um motor (diagnóstico de vazamento entre
// trocas).
// Responsabilidades:
//   1. trocar, na tabela de importação (IAT) da DLL do motor já carregada, as funções do amdhip64_7.dll que criam e
//      destroem recursos (hipMalloc/hipFree, hipHostMalloc/hipHostFree, hipHostRegister/hipHostUnregister, eventos,
//      streams, módulos, grafos, executáveis de grafo e o grafo devolvido por hipStreamEndCapture) por invólucros que
//      chamam a original e anotam o recurso vivo;
//   2. no fim da troca (motor retornou, DLL ainda carregada), relatar por API os recursos que ficaram vivos, com
//      quantidade e bytes, e os maiores, em JSON.
// @package megakernel.host_win
// @llmdoc Só o residente usa, e só com rastrear_hip=1 (rodada de diagnóstico): a troca da IAT acontece depois do
//   LoadLibrary e antes do mk395_motor_executar, então chamadas da iniciação estática da DLL (registro do fatbin) não
//   passam por aqui. Os invólucros não mudam argumentos nem retorno; o custo é uma trava e um mapa por chamada de
//   criação/destruição (nenhuma no laço de cópias e lançamentos). Recursos que o runtime cria por conta própria
//   (objetos de código, filas, pools internos) não aparecem: se a memória do processo cresce e o rastreio sai vazio,
//   a retenção é interna ao runtime.
#pragma once
#if !defined(_WIN32)
#error "rastreio_hip.h: só Windows"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace megakernel::host_win::rastreio_hip {

/** Recurso vivo: API que o criou e bytes (0 quando não se aplica). */
struct Vivo {
    const char* api;
    uint64_t bytes;
};

/** Estado global do rastreio (um motor por vez no residente). */
struct Estado {
    std::mutex trava;
    std::unordered_map<const void*,Vivo> vivos;
    std::map<std::string,uint64_t> chamadas;  ///< chamadas por API rastreada
    std::map<std::string,uint64_t> falhas;    ///< retornos != hipSuccess por API
};

/**
 * Estado único do rastreio.
 *
 * @return Estado& estado
 * @llmdoc Estático de função no residente (vive com o processo).
 */
inline Estado& estado() { static Estado e; return e; }

/** Ponteiros para as originais do amdhip64_7.dll. */
struct Originais {
    hipError_t (*hipMalloc)(void**,size_t)=nullptr;
    hipError_t (*hipFree)(void*)=nullptr;
    hipError_t (*hipHostMalloc)(void**,size_t,unsigned int)=nullptr;
    hipError_t (*hipHostFree)(void*)=nullptr;
    hipError_t (*hipHostRegister)(void*,size_t,unsigned int)=nullptr;
    hipError_t (*hipHostUnregister)(void*)=nullptr;
    hipError_t (*hipEventCreate)(hipEvent_t*)=nullptr;
    hipError_t (*hipEventCreateWithFlags)(hipEvent_t*,unsigned)=nullptr;
    hipError_t (*hipEventDestroy)(hipEvent_t)=nullptr;
    hipError_t (*hipStreamCreateWithFlags)(hipStream_t*,unsigned int)=nullptr;
    hipError_t (*hipStreamDestroy)(hipStream_t)=nullptr;
    hipError_t (*hipModuleLoadData)(hipModule_t*,const void*)=nullptr;
    hipError_t (*hipModuleLoadDataEx)(hipModule_t*,const void*,unsigned int,hipJitOption*,void**)=nullptr;
    hipError_t (*hipModuleUnload)(hipModule_t)=nullptr;
    hipError_t (*hipGraphCreate)(hipGraph_t*,unsigned int)=nullptr;
    hipError_t (*hipGraphDestroy)(hipGraph_t)=nullptr;
    hipError_t (*hipGraphInstantiate)(hipGraphExec_t*,hipGraph_t,hipGraphNode_t*,char*,size_t)=nullptr;
    hipError_t (*hipGraphExecDestroy)(hipGraphExec_t)=nullptr;
    hipError_t (*hipStreamEndCapture)(hipStream_t,hipGraph_t*)=nullptr;
};

/**
 * Originais resolvidas uma vez.
 *
 * @return Originais& tabela
 * @llmdoc Preenchida por instalar antes de qualquer invólucro rodar.
 */
inline Originais& originais() { static Originais o; return o; }

/**
 * Anota a criação de um recurso.
 *
 * @param api nome da API
 * @param r retorno da original
 * @param objeto recurso criado (nulo se a original falhou)
 * @param bytes tamanho (0 quando não se aplica)
 * @return hipError_t o mesmo r
 * @llmdoc Conta a chamada e, com sucesso, registra o recurso como vivo.
 */
inline hipError_t criado(const char* api,hipError_t r,const void* objeto,uint64_t bytes) {
    auto& e=estado();
    std::lock_guard<std::mutex> g(e.trava);
    ++e.chamadas[api];
    if(r!=hipSuccess) ++e.falhas[api];
    else if(objeto) e.vivos[objeto]={api,bytes};
    return r;
}

/**
 * Anota a liberação de um recurso.
 *
 * @param api nome da API
 * @param r retorno da original
 * @param objeto recurso liberado
 * @return hipError_t o mesmo r
 * @llmdoc Com sucesso, tira o recurso dos vivos; liberação de recurso não rastreado só conta a chamada.
 */
inline hipError_t liberado(const char* api,hipError_t r,const void* objeto) {
    auto& e=estado();
    std::lock_guard<std::mutex> g(e.trava);
    ++e.chamadas[api];
    if(r!=hipSuccess) ++e.falhas[api];
    else e.vivos.erase(objeto);
    return r;
}

/** @return hipError_t da original @llmdoc Invólucro do hipMalloc. */
inline hipError_t r_hipMalloc(void** p,size_t n) { const auto r=originais().hipMalloc(p,n); return criado("hipMalloc",r,r==hipSuccess ? *p : nullptr,n); }
/** @return hipError_t da original @llmdoc Invólucro do hipFree. */
inline hipError_t r_hipFree(void* p) { return liberado("hipFree",originais().hipFree(p),p); }
/** @return hipError_t da original @llmdoc Invólucro do hipHostMalloc. */
inline hipError_t r_hipHostMalloc(void** p,size_t n,unsigned int f) { const auto r=originais().hipHostMalloc(p,n,f); return criado("hipHostMalloc",r,r==hipSuccess ? *p : nullptr,n); }
/** @return hipError_t da original @llmdoc Invólucro do hipHostFree. */
inline hipError_t r_hipHostFree(void* p) { return liberado("hipHostFree",originais().hipHostFree(p),p); }
/** @return hipError_t da original @llmdoc Invólucro do hipHostRegister (chave = ponteiro do host). */
inline hipError_t r_hipHostRegister(void* p,size_t n,unsigned int f) { return criado("hipHostRegister",originais().hipHostRegister(p,n,f),p,n); }
/** @return hipError_t da original @llmdoc Invólucro do hipHostUnregister. */
inline hipError_t r_hipHostUnregister(void* p) { return liberado("hipHostUnregister",originais().hipHostUnregister(p),p); }
/** @return hipError_t da original @llmdoc Invólucro do hipEventCreate. */
inline hipError_t r_hipEventCreate(hipEvent_t* e) { const auto r=originais().hipEventCreate(e); return criado("hipEventCreate",r,r==hipSuccess ? *e : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipEventCreateWithFlags. */
inline hipError_t r_hipEventCreateWithFlags(hipEvent_t* e,unsigned f) { const auto r=originais().hipEventCreateWithFlags(e,f); return criado("hipEventCreate",r,r==hipSuccess ? *e : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipEventDestroy. */
inline hipError_t r_hipEventDestroy(hipEvent_t e) { return liberado("hipEventDestroy",originais().hipEventDestroy(e),e); }
/** @return hipError_t da original @llmdoc Invólucro do hipStreamCreateWithFlags. */
inline hipError_t r_hipStreamCreateWithFlags(hipStream_t* s,unsigned int f) { const auto r=originais().hipStreamCreateWithFlags(s,f); return criado("hipStreamCreate",r,r==hipSuccess ? *s : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipStreamDestroy. */
inline hipError_t r_hipStreamDestroy(hipStream_t s) { return liberado("hipStreamDestroy",originais().hipStreamDestroy(s),s); }
/** @return hipError_t da original @llmdoc Invólucro do hipModuleLoadData. */
inline hipError_t r_hipModuleLoadData(hipModule_t* m,const void* i) { const auto r=originais().hipModuleLoadData(m,i); return criado("hipModuleLoad",r,r==hipSuccess ? *m : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipModuleLoadDataEx. */
inline hipError_t r_hipModuleLoadDataEx(hipModule_t* m,const void* i,unsigned int n,hipJitOption* o,void** v) { const auto r=originais().hipModuleLoadDataEx(m,i,n,o,v); return criado("hipModuleLoad",r,r==hipSuccess ? *m : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipModuleUnload. */
inline hipError_t r_hipModuleUnload(hipModule_t m) { return liberado("hipModuleUnload",originais().hipModuleUnload(m),m); }
/** @return hipError_t da original @llmdoc Invólucro do hipGraphCreate. */
inline hipError_t r_hipGraphCreate(hipGraph_t* g,unsigned int f) { const auto r=originais().hipGraphCreate(g,f); return criado("hipGraph",r,r==hipSuccess ? *g : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipGraphDestroy. */
inline hipError_t r_hipGraphDestroy(hipGraph_t g) { return liberado("hipGraphDestroy",originais().hipGraphDestroy(g),g); }
/** @return hipError_t da original @llmdoc Invólucro do hipGraphInstantiate. */
inline hipError_t r_hipGraphInstantiate(hipGraphExec_t* x,hipGraph_t g,hipGraphNode_t* n,char* l,size_t t) { const auto r=originais().hipGraphInstantiate(x,g,n,l,t); return criado("hipGraphExec",r,r==hipSuccess ? *x : nullptr,0); }
/** @return hipError_t da original @llmdoc Invólucro do hipGraphExecDestroy. */
inline hipError_t r_hipGraphExecDestroy(hipGraphExec_t x) { return liberado("hipGraphExecDestroy",originais().hipGraphExecDestroy(x),x); }
/** @return hipError_t da original @llmdoc Invólucro do hipStreamEndCapture (o grafo devolvido é um recurso novo). */
inline hipError_t r_hipStreamEndCapture(hipStream_t s,hipGraph_t* g) { const auto r=originais().hipStreamEndCapture(s,g); return criado("hipGraph",r,r==hipSuccess ? *g : nullptr,0); }

/**
 * Resolve as originais e troca as entradas da IAT do motor.
 *
 * @param motor módulo da DLL do motor (LoadLibrary já feito)
 * @return uint32_t entradas trocadas
 * @throws std::runtime_error: amdhip64_7.dll ausente, função não exportada, cabeçalho PE inválido ou VirtualProtect
 *   recusado
 * @llmdoc Percorre os descritores de importação do amdhip64_7.dll e troca cada entrada cujo nome está na tabela. Zera
 *   os vivos e as contagens da troca anterior.
 */
inline uint32_t instalar(HMODULE motor) {
    HMODULE hip=GetModuleHandleW(L"amdhip64_7.dll");
    if(!hip) throw std::runtime_error("rastreio HIP: amdhip64_7.dll não carregada");
    auto& o=originais();
    struct Item { const char* nome; void** original; void* involucro; };
    const Item itens[]={
        {"hipMalloc",reinterpret_cast<void**>(&o.hipMalloc),reinterpret_cast<void*>(&r_hipMalloc)},
        {"hipFree",reinterpret_cast<void**>(&o.hipFree),reinterpret_cast<void*>(&r_hipFree)},
        {"hipHostMalloc",reinterpret_cast<void**>(&o.hipHostMalloc),reinterpret_cast<void*>(&r_hipHostMalloc)},
        {"hipHostFree",reinterpret_cast<void**>(&o.hipHostFree),reinterpret_cast<void*>(&r_hipHostFree)},
        {"hipHostRegister",reinterpret_cast<void**>(&o.hipHostRegister),reinterpret_cast<void*>(&r_hipHostRegister)},
        {"hipHostUnregister",reinterpret_cast<void**>(&o.hipHostUnregister),reinterpret_cast<void*>(&r_hipHostUnregister)},
        {"hipEventCreate",reinterpret_cast<void**>(&o.hipEventCreate),reinterpret_cast<void*>(&r_hipEventCreate)},
        {"hipEventCreateWithFlags",reinterpret_cast<void**>(&o.hipEventCreateWithFlags),reinterpret_cast<void*>(&r_hipEventCreateWithFlags)},
        {"hipEventDestroy",reinterpret_cast<void**>(&o.hipEventDestroy),reinterpret_cast<void*>(&r_hipEventDestroy)},
        {"hipStreamCreateWithFlags",reinterpret_cast<void**>(&o.hipStreamCreateWithFlags),reinterpret_cast<void*>(&r_hipStreamCreateWithFlags)},
        {"hipStreamDestroy",reinterpret_cast<void**>(&o.hipStreamDestroy),reinterpret_cast<void*>(&r_hipStreamDestroy)},
        {"hipModuleLoadData",reinterpret_cast<void**>(&o.hipModuleLoadData),reinterpret_cast<void*>(&r_hipModuleLoadData)},
        {"hipModuleLoadDataEx",reinterpret_cast<void**>(&o.hipModuleLoadDataEx),reinterpret_cast<void*>(&r_hipModuleLoadDataEx)},
        {"hipModuleUnload",reinterpret_cast<void**>(&o.hipModuleUnload),reinterpret_cast<void*>(&r_hipModuleUnload)},
        {"hipGraphCreate",reinterpret_cast<void**>(&o.hipGraphCreate),reinterpret_cast<void*>(&r_hipGraphCreate)},
        {"hipGraphDestroy",reinterpret_cast<void**>(&o.hipGraphDestroy),reinterpret_cast<void*>(&r_hipGraphDestroy)},
        {"hipGraphInstantiate",reinterpret_cast<void**>(&o.hipGraphInstantiate),reinterpret_cast<void*>(&r_hipGraphInstantiate)},
        {"hipGraphExecDestroy",reinterpret_cast<void**>(&o.hipGraphExecDestroy),reinterpret_cast<void*>(&r_hipGraphExecDestroy)},
        {"hipStreamEndCapture",reinterpret_cast<void**>(&o.hipStreamEndCapture),reinterpret_cast<void*>(&r_hipStreamEndCapture)},
    };
    for(const auto& i:itens) {
        *i.original=reinterpret_cast<void*>(GetProcAddress(hip,i.nome));
        if(!*i.original) throw std::runtime_error(std::string("rastreio HIP: amdhip64_7.dll não exporta ")+i.nome);
    }
    {
        auto& e=estado();
        std::lock_guard<std::mutex> g(e.trava);
        e.vivos.clear();e.chamadas.clear();e.falhas.clear();
    }
    auto* base=reinterpret_cast<uint8_t*>(motor);
    const auto* dos=reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if(dos->e_magic!=IMAGE_DOS_SIGNATURE) throw std::runtime_error("rastreio HIP: motor sem MZ");
    const auto* nt=reinterpret_cast<const IMAGE_NT_HEADERS64*>(base+dos->e_lfanew);
    if(nt->Signature!=IMAGE_NT_SIGNATURE) throw std::runtime_error("rastreio HIP: motor sem PE");
    const auto& dir=nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    uint32_t trocadas=0;
    for(auto* d=reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base+dir.VirtualAddress);d->Name;++d) {
        if(_stricmp(reinterpret_cast<const char*>(base+d->Name),"amdhip64_7.dll")) continue;
        auto* nomes=reinterpret_cast<const IMAGE_THUNK_DATA64*>(base+(d->OriginalFirstThunk ? d->OriginalFirstThunk : d->FirstThunk));
        auto* iat=reinterpret_cast<IMAGE_THUNK_DATA64*>(base+d->FirstThunk);
        for(;nomes->u1.AddressOfData;++nomes,++iat) {
            if(IMAGE_SNAP_BY_ORDINAL64(nomes->u1.Ordinal)) continue;
            const char* nome=reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base+nomes->u1.AddressOfData)->Name;
            const auto it=std::find_if(std::begin(itens),std::end(itens),[&](const Item& x){ return !std::strcmp(x.nome,nome); });
            if(it==std::end(itens)) continue;
            DWORD antiga=0;
            if(!VirtualProtect(&iat->u1.Function,sizeof iat->u1.Function,PAGE_READWRITE,&antiga))
                throw std::runtime_error("rastreio HIP: VirtualProtect da IAT");
            iat->u1.Function=reinterpret_cast<ULONGLONG>(it->involucro);
            DWORD restaurada=0;
            if(!VirtualProtect(&iat->u1.Function,sizeof iat->u1.Function,antiga,&restaurada))
                throw std::runtime_error("rastreio HIP: VirtualProtect da IAT (restauração)");
            ++trocadas;
        }
    }
    return trocadas;
}

/**
 * Relatório dos recursos vivos e das chamadas, em JSON.
 *
 * @param trocadas entradas da IAT trocadas por instalar
 * @return std::string objeto JSON {"iat":n,"vivos":[{"api","quantidade","bytes"}],"maiores":[{"api","bytes"}],
 *   "chamadas":{…},"falhas":{…}}
 * @llmdoc Chamado depois de o motor retornar e antes do FreeLibrary. "maiores" lista até 10 recursos vivos com bytes.
 */
inline std::string relatorio_JSON(uint32_t trocadas) {
    auto& e=estado();
    std::lock_guard<std::mutex> g(e.trava);
    std::map<std::string,std::pair<uint64_t,uint64_t>> por_api;
    std::vector<Vivo> com_bytes;
    for(const auto& [objeto,v]:e.vivos) {
        (void)objeto;
        auto& x=por_api[v.api];++x.first;x.second+=v.bytes;
        if(v.bytes) com_bytes.push_back(v);
    }
    std::sort(com_bytes.begin(),com_bytes.end(),[](const Vivo& a,const Vivo& b){ return a.bytes>b.bytes; });
    std::string s="{\"iat\":"+std::to_string(trocadas)+",\"vivos\":[";
    bool primeiro=true;
    for(const auto& [api,x]:por_api) {
        s+=std::string(primeiro ? "" : ",")+"{\"api\":\""+api+"\",\"quantidade\":"+std::to_string(x.first)+",\"bytes\":"+
           std::to_string(x.second)+"}";
        primeiro=false;
    }
    s+="],\"maiores\":[";
    for(size_t i=0;i<com_bytes.size() && i<10;++i)
        s+=std::string(i ? "," : "")+"{\"api\":\""+com_bytes[i].api+"\",\"bytes\":"+std::to_string(com_bytes[i].bytes)+"}";
    s+="],\"chamadas\":{";
    primeiro=true;
    for(const auto& [api,n]:e.chamadas) { s+=std::string(primeiro ? "" : ",")+"\""+api+"\":"+std::to_string(n);primeiro=false; }
    s+="},\"falhas\":{";
    primeiro=true;
    for(const auto& [api,n]:e.falhas) { s+=std::string(primeiro ? "" : ",")+"\""+api+"\":"+std::to_string(n);primeiro=false; }
    return s+"}}";
}

}  // namespace megakernel::host_win::rastreio_hip
