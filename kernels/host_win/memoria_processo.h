// MOTOR-RESIDENTE: medidas de memória do processo numa fronteira da troca (residente e DLL do motor).
// Responsabilidades:
//   1. hipMemGetInfo (livre e total) depois de sincronizar o dispositivo;
//   2. uso DXCore do próprio processo no adaptador (grupos local e não local: o que o WDDM cobra do processo,
//      inclusive alocações que o runtime HIP guarda no cache de recursos), na DLL também o orçamento que ele concede
//      e o reservável local, e o comprometido global do adaptador
//      (D3DKMTQueryStatistics, soma de todos os processos);
//   3. memória privada, conjunto de trabalho, HANDLE e fios do processo;
//   4. a linha de registro e o trecho JSON de uma medida.
// Fonte única (F-01, FONTE-UNICA-B4-20261202): o arquivo entra na DLL de lote e no residente_pesos.exe. Os trechos
// que diferem ficam em #if defined(MK395_MOTOR_DLL) (definida só pelo host_win/mk395_motor_hip.hip): o ramo da DLL é
// o texto da DLL ff9781e7 e o #else é o do residente 838-r1 (exe 9a843696), de modo que cada binário compila
// exatamente o que compilava.
// @package megakernel.host_win
// @llmdoc Só Windows e só na passada de host (a DLL o inclui sob !__HIP_DEVICE_COMPILE__). Sem initguid.h: os IID vêm
//   de __uuidof pelas sobrecargas-modelo do dxcore_interface.h, então nenhuma constante GUID é definida na unidade (com
//   initguid.h elas apareciam como dados no objeto de código da GPU). Exige dxcore.lib e Gdi32.Lib no link
//   (compilar.py os acrescenta à DLL e ao residente; o exe de produção não inclui este arquivo). As consultas DXCore/D3DKMT são as da sonda motor-residente-r2 (memoria_SO.h),
//   validadas neste Windows. Por que o DXCore: o hipMemGetInfo do CLR/PAL desconta o cache de recursos do que o
//   runtime conta como alocado, mas usa o uso do SO quando ele é maior; o uso DXCore separa "memória ainda alocada no
//   driver" (cache ou vazamento) de "conta do runtime".
#pragma once
#if !defined(_WIN32)
#error "memoria_processo.h: Windows only"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <dxcore.h>
#include <d3dkmthk.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace megakernel::host_win {

/** Memória do processo e do adaptador num instante. */
struct MemoriaProcesso {
    uint64_t livre_GPU=0,total_GPU=0;                   ///< hipMemGetInfo
    uint64_t dxcore_uso_local=0,dxcore_uso_nao_local=0;  ///< uso DXCore deste processo
#if defined(MK395_MOTOR_DLL)
    uint64_t dxcore_orcamento_local=0,dxcore_orcamento_nao_local=0;  ///< orçamento DXCore (budget) que o WDDM dá ao processo
    uint64_t dxcore_reservavel_local=0;                  ///< availableForReservation do grupo local
#endif  // MK395_MOTOR_DLL
    uint64_t global_comprometido=0;                      ///< soma dos segmentos do adaptador, todos os processos
    uint64_t privada_host=0,conjunto_host=0;             ///< PrivateUsage e WorkingSetSize
    uint32_t handles=0,fios=0;                           ///< HANDLE abertos e fios do processo
};

/**
 * LUID do dispositivo HIP 0.
 *
 * @return LUID
 * @throws std::runtime_error: hipGetDeviceProperties recusado
 * @llmdoc hipDeviceProp_t::luid (8 bytes, Windows) é o LUID do adaptador DXCore/D3DKMT.
 */
inline LUID luid_do_dispositivo() {
    hipDeviceProp_t p{};
    if(hipGetDeviceProperties(&p,0)!=hipSuccess) throw std::runtime_error("hipGetDeviceProperties for the LUID");
    LUID l{};
    static_assert(sizeof(l)==sizeof(p.luid));
    std::memcpy(&l,p.luid,sizeof l);
    return l;
}

/**
 * Mede a memória do processo e do adaptador.
 *
 * @param luid adaptador (luid_do_dispositivo)
 * @return MemoriaProcesso medidas
 * @throws std::runtime_error: falha HIP, DXCore, D3DKMT ou Win32
 * @llmdoc Sincroniza o dispositivo antes (nenhuma cópia ou kernel pendente altera a conta). Não aloca nada na GPU.
 */
inline MemoriaProcesso medir_memoria_processo(const LUID& luid) {
    MemoriaProcesso m;
    if(hipDeviceSynchronize()!=hipSuccess) throw std::runtime_error("hipDeviceSynchronize for the memory measurement");
    size_t livre=0,total=0;
    if(hipMemGetInfo(&livre,&total)!=hipSuccess) throw std::runtime_error("hipMemGetInfo for the memory measurement");
    m.livre_GPU=livre;m.total_GPU=total;
    IDXCoreAdapterFactory* fabrica=nullptr;
    if(FAILED(DXCoreCreateAdapterFactory(&fabrica))) throw std::runtime_error("DXCoreCreateAdapterFactory");
    IDXCoreAdapter* adaptador=nullptr;
    const HRESULT hr=fabrica->GetAdapterByLuid(luid,&adaptador);
    fabrica->Release();
    if(FAILED(hr)) throw std::runtime_error("IDXCoreAdapterFactory::GetAdapterByLuid");
    for(uint32_t grupo=0;grupo<2;++grupo) {
        DXCoreAdapterMemoryBudgetNodeSegmentGroup entrada{0,grupo==0 ? DXCoreSegmentGroup::Local : DXCoreSegmentGroup::NonLocal};
        DXCoreAdapterMemoryBudget orcamento{};
        const HRESULT q=adaptador->QueryState(DXCoreAdapterState::AdapterMemoryBudget,sizeof entrada,&entrada,sizeof orcamento,&orcamento);
        if(FAILED(q)) { adaptador->Release();throw std::runtime_error("IDXCoreAdapter::QueryState(AdapterMemoryBudget)"); }
        (grupo==0 ? m.dxcore_uso_local : m.dxcore_uso_nao_local)=orcamento.currentUsage;
#if defined(MK395_MOTOR_DLL)
        (grupo==0 ? m.dxcore_orcamento_local : m.dxcore_orcamento_nao_local)=orcamento.budget;
        if(grupo==0) m.dxcore_reservavel_local=orcamento.availableForReservation;
#endif  // MK395_MOTOR_DLL
    }
    adaptador->Release();
    D3DKMT_QUERYSTATISTICS q{};
    q.Type=D3DKMT_QUERYSTATISTICS_ADAPTER;q.AdapterLuid=luid;
    if(D3DKMTQueryStatistics(&q)!=0) throw std::runtime_error("D3DKMTQueryStatistics(ADAPTER)");
    for(ULONG s=0;s<q.QueryResult.AdapterInformation.NbSegments;++s) {
        D3DKMT_QUERYSTATISTICS qs{};
        qs.Type=D3DKMT_QUERYSTATISTICS_SEGMENT;qs.AdapterLuid=luid;qs.QuerySegment.SegmentId=s;
        if(D3DKMTQueryStatistics(&qs)!=0) throw std::runtime_error("D3DKMTQueryStatistics(SEGMENT)");
        m.global_comprometido+=qs.QueryResult.SegmentInformation.BytesCommitted;
    }
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if(!GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),sizeof pmc))
        throw std::runtime_error("GetProcessMemoryInfo");
    m.privada_host=pmc.PrivateUsage;m.conjunto_host=pmc.WorkingSetSize;
    DWORD handles=0;
    if(!GetProcessHandleCount(GetCurrentProcess(),&handles)) throw std::runtime_error("GetProcessHandleCount");
    m.handles=handles;
    HANDLE instantaneo=CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD,0);
    if(instantaneo==INVALID_HANDLE_VALUE) throw std::runtime_error("CreateToolhelp32Snapshot");
    THREADENTRY32 t{};t.dwSize=sizeof t;
    const DWORD pid=GetCurrentProcessId();
    for(BOOL ok=Thread32First(instantaneo,&t);ok;ok=Thread32Next(instantaneo,&t)) m.fios+=t.th32OwnerProcessID==pid;
    CloseHandle(instantaneo);
    return m;
}

/**
 * Medida em JSON (objeto com o nome da etapa).
 *
 * @param etapa nome da fronteira
 * @param m medida
 * @return std::string objeto JSON
 * @llmdoc Inteiros em bytes; o juiz (julgar.py) faz as diferenças.
 */
inline std::string memoria_JSON(const char* etapa,const MemoriaProcesso& m) {
    char b[600];
    std::snprintf(b,sizeof b,"{\"etapa\":\"%s\",\"livre_GPU\":%llu,\"dxcore_uso_local\":%llu,\"dxcore_uso_nao_local\":%llu,"
                  "\"global_comprometido\":%llu,\"privada_host\":%llu,\"conjunto_host\":%llu,\"handles\":%u,\"fios\":%u}",
                  etapa,(unsigned long long)m.livre_GPU,(unsigned long long)m.dxcore_uso_local,
                  (unsigned long long)m.dxcore_uso_nao_local,(unsigned long long)m.global_comprometido,
                  (unsigned long long)m.privada_host,(unsigned long long)m.conjunto_host,m.handles,m.fios);
    return b;
}

/**
 * Linha de registro de uma medida ("MEMORIA_TROCA etapa=… chave=valor …").
 *
 * @param etapa nome da fronteira
 * @param m medida
 * @return std::string linha sem '\n'
 * @llmdoc Formato chave=valor das linhas do stderr da captura. Na DLL, o orçamento DXCore (local e não local) e o
 *   reservável local vão no fim da linha, depois dos campos antigos, para quem lê por chave=valor não mudar; o JSON
 *   (memoria_JSON) não muda.
 */
inline std::string memoria_linha(const char* etapa,const MemoriaProcesso& m) {
#if defined(MK395_MOTOR_DLL)
    char b[800];
#else   // residente_pesos.exe
    char b[600];
#endif  // MK395_MOTOR_DLL
    std::snprintf(b,sizeof b,"MEMORIA_TROCA etapa=%s livre_GPU=%llu dxcore_uso_local=%llu dxcore_uso_nao_local=%llu "
#if defined(MK395_MOTOR_DLL)
                  "global_comprometido=%llu privada_host=%llu conjunto_host=%llu handles=%u fios=%u "
                  "dxcore_orcamento_local=%llu dxcore_orcamento_nao_local=%llu dxcore_reservavel_local=%llu",etapa,
#else   // residente_pesos.exe
                  "global_comprometido=%llu privada_host=%llu conjunto_host=%llu handles=%u fios=%u",etapa,
#endif  // MK395_MOTOR_DLL
                  (unsigned long long)m.livre_GPU,(unsigned long long)m.dxcore_uso_local,
                  (unsigned long long)m.dxcore_uso_nao_local,(unsigned long long)m.global_comprometido,
#if defined(MK395_MOTOR_DLL)
                  (unsigned long long)m.privada_host,(unsigned long long)m.conjunto_host,m.handles,m.fios,
                  (unsigned long long)m.dxcore_orcamento_local,(unsigned long long)m.dxcore_orcamento_nao_local,
                  (unsigned long long)m.dxcore_reservavel_local);
#else   // residente_pesos.exe
                  (unsigned long long)m.privada_host,(unsigned long long)m.conjunto_host,m.handles,m.fios);
#endif  // MK395_MOTOR_DLL
    return b;
}

}  // namespace megakernel::host_win
