/**
 * MOTOR-RESIDENTE (POSIX/Linux): medidas de memória do processo e da GPU numa fronteira da troca.
 *
 * Responsabilidades:
 * - ler `hipMemGetInfo` (quando compilado com HIP), uso de VRAM e GTT no sysfs `/sys/class/drm/cardN/device`,
 *   memória privada (`VmData`), RSS (`VmRSS`), contagem de threads (`/proc/self/status`) e descritores abertos
 *   (`/proc/self/fd`);
 * - serializar no mesmo formato JSON (`memoria_JSON`) e chave=valor (`memoria_linha`) de `memoria_processo.h`,
 *   mantendo compatibilidade total com o residente, o servidor HTTP e os logs de troca.
 *
 * @package megakernel.host_win
 * @llmdoc Equivalente POSIX de memoria_processo.h. Define um `LUID` leve compatível na assinatura com
 *   `residente_pesos.hip` e `mk395_host.cpp`, evitando `#ifdef` espalhados nos chamadores. Quando `MK395_SEM_HIP`
 *   está definido (harness CPU-only do WSL), pula as chamadas HIP e mede apenas `/proc` e sysfs.
 */
#pragma once
#if defined(_WIN32)
#error "memoria_processo_posix.h: POSIX/Linux only"
#endif

#if !defined(MK395_SEM_HIP)
#include <hip/hip_runtime_api.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace megakernel::host_win {

/** Identificador leve do adaptador (compatível em assinatura com o LUID do Windows). */
struct LUID {
    uint32_t LowPart=0;
    int32_t HighPart=0;
};

/** Memória do processo e do adaptador num instante (mesmos campos de memoria_processo.h). */
struct MemoriaProcesso {
    uint64_t livre_GPU=0,total_GPU=0;                   ///< hipMemGetInfo (ou sysfs vram+gtt livre)
    uint64_t dxcore_uso_local=0,dxcore_uso_nao_local=0;  ///< VRAM usada e GTT usada via sysfs amdgpu
#if defined(MK395_MOTOR_DLL)
    uint64_t dxcore_orcamento_local=0,dxcore_orcamento_nao_local=0;  ///< VRAM total e GTT total via sysfs amdgpu
    uint64_t dxcore_reservavel_local=0;                  ///< VRAM visível/total via sysfs
#endif
    uint64_t global_comprometido=0;                      ///< VRAM usada + GTT usada do adaptador
    uint64_t privada_host=0,conjunto_host=0;             ///< VmData e VmRSS de /proc/self/status
    uint32_t handles=0,fios=0;                           ///< fds abertos (/proc/self/fd) e Threads
};

namespace detalhe_mem_posix {

/**
 * Lê um inteiro uint64 de um arquivo sysfs de linha única.
 *
 * @param caminho arquivo sysfs
 * @param saida valor lido
 * @return bool verdadeiro se o arquivo existia e continha inteiro válido
 * @llmdoc Falhas de arquivo ausente (ex.: WSL sem /sys/class/drm) retornam false sem lançar.
 */
inline bool ler_u64_sysfs(const std::filesystem::path& caminho,uint64_t& saida) {
    std::ifstream f(caminho);
    if(!f) return false;
    unsigned long long v=0;
    if(!(f>>v)) return false;
    saida=uint64_t(v);
    return true;
}

/**
 * Localiza o primeiro diretório `device/` DRM de GPU AMD (vendor 0x1002) com `mem_info_vram_total`.
 *
 * @return std::filesystem::path caminho do dispositivo ou vazio se indisponível
 * @llmdoc Só leitura; no WSL sem /dev/kfd ou /sys/class/drm devolve vazio sem erro.
 */
inline std::filesystem::path localizar_device_amdgpu() {
    std::error_code ec;
    const std::filesystem::path raiz("/sys/class/drm");
    if(!std::filesystem::is_directory(raiz,ec)) return {};
    for(const auto& ent:std::filesystem::directory_iterator(raiz,ec)) {
        const std::string nome=ent.path().filename().string();
        if(nome.rfind("card",0)!=0 || nome.find('-')!=std::string::npos) continue;
        const auto dev=ent.path()/"device";
        std::ifstream fv(dev/"vendor");
        std::string vendor;
        if(!(fv>>vendor)) continue;
        if(vendor!="0x1002" && vendor!="0X1002") continue;
        if(std::filesystem::is_regular_file(dev/"mem_info_vram_total",ec)) return dev;
    }
    return {};
}

}  // namespace detalhe_mem_posix

/**
 * Identificador do dispositivo HIP 0 (no Linux, guarda pciDomainID/pciBusID para registro).
 *
 * @return LUID identificador preenchido (0,0 sob MK395_SEM_HIP)
 * @throws std::runtime_error: hipGetDeviceProperties recusado
 * @llmdoc Mantém a assinatura de luid_do_dispositivo() do Windows.
 */
inline LUID luid_do_dispositivo() {
    LUID l{};
#if !defined(MK395_SEM_HIP)
    hipDeviceProp_t p{};
    if(hipGetDeviceProperties(&p,0)!=hipSuccess) throw std::runtime_error("hipGetDeviceProperties for the adapter");
    l.LowPart=uint32_t(p.pciBusID);
    l.HighPart=int32_t(p.pciDomainID);
#endif
    return l;
}

/**
 * Mede a memória do processo e do adaptador no Linux.
 *
 * @param luid identificador do adaptador (compatibilidade de assinatura)
 * @return MemoriaProcesso medidas atuais
 * @throws std::runtime_error: falha HIP quando HIP está ativo
 * @llmdoc Sincroniza o dispositivo HIP antes da leitura; lê VRAM/GTT via sysfs quando presente e /proc/self para
 *   memória do host, threads e descritores abertos.
 */
inline MemoriaProcesso medir_memoria_processo(const LUID& luid) {
    (void)luid;
    MemoriaProcesso m;
#if !defined(MK395_SEM_HIP)
    if(hipDeviceSynchronize()!=hipSuccess) throw std::runtime_error("hipDeviceSynchronize for the memory measurement");
    size_t livre=0,total=0;
    if(hipMemGetInfo(&livre,&total)!=hipSuccess) throw std::runtime_error("hipMemGetInfo for the memory measurement");
    m.livre_GPU=uint64_t(livre);
    m.total_GPU=uint64_t(total);
#endif
    const auto dev=detalhe_mem_posix::localizar_device_amdgpu();
    if(!dev.empty()) {
        uint64_t vram_usada=0,gtt_usada=0,vram_total=0,gtt_total=0;
        (void)detalhe_mem_posix::ler_u64_sysfs(dev/"mem_info_vram_used",vram_usada);
        (void)detalhe_mem_posix::ler_u64_sysfs(dev/"mem_info_gtt_used",gtt_usada);
        (void)detalhe_mem_posix::ler_u64_sysfs(dev/"mem_info_vram_total",vram_total);
        (void)detalhe_mem_posix::ler_u64_sysfs(dev/"mem_info_gtt_total",gtt_total);
        m.dxcore_uso_local=vram_usada;
        m.dxcore_uso_nao_local=gtt_usada;
        m.global_comprometido=vram_usada+gtt_usada;
#if defined(MK395_MOTOR_DLL)
        m.dxcore_orcamento_local=vram_total;
        m.dxcore_orcamento_nao_local=gtt_total;
        m.dxcore_reservavel_local=vram_total;
#endif
        if(m.total_GPU==0 && (vram_total>0 || gtt_total>0)) {
            m.total_GPU=vram_total+gtt_total;
            m.livre_GPU=(m.total_GPU>m.global_comprometido) ? (m.total_GPU-m.global_comprometido) : 0ull;
        }
    }
    std::ifstream st("/proc/self/status");
    std::string linha;
    while(std::getline(st,linha)) {
        unsigned long long val=0;
        if(linha.rfind("VmRSS:",0)==0 && std::sscanf(linha.c_str()+6,"%llu",&val)==1)
            m.conjunto_host=uint64_t(val)*1024ull;
        else if(linha.rfind("VmData:",0)==0 && std::sscanf(linha.c_str()+7,"%llu",&val)==1)
            m.privada_host=uint64_t(val)*1024ull;
        else if(linha.rfind("Threads:",0)==0 && std::sscanf(linha.c_str()+8,"%llu",&val)==1)
            m.fios=uint32_t(val);
    }
    std::error_code ec;
    uint32_t fds=0;
    for(const auto& _:std::filesystem::directory_iterator("/proc/self/fd",ec)) { (void)_;++fds; }
    m.handles=fds;
    return m;
}

/**
 * Medida em JSON (objeto com o nome da etapa), idêntica à de memoria_processo.h.
 *
 * @param etapa nome da fronteira
 * @param m medida
 * @return std::string objeto JSON
 * @llmdoc Preserva todas as chaves esperadas pelo servidor HTTP e pelo residente.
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
 * Linha de registro de uma medida ("MEMORIA_TROCA etapa=... chave=valor ...").
 *
 * @param etapa nome da fronteira
 * @param m medida
 * @return std::string linha sem '\n'
 * @llmdoc Mesmo formato de memoria_processo.h.
 */
inline std::string memoria_linha(const char* etapa,const MemoriaProcesso& m) {
#if defined(MK395_MOTOR_DLL)
    char b[800];
#else
    char b[600];
#endif
    std::snprintf(b,sizeof b,"MEMORIA_TROCA etapa=%s livre_GPU=%llu dxcore_uso_local=%llu dxcore_uso_nao_local=%llu "
#if defined(MK395_MOTOR_DLL)
                  "global_comprometido=%llu privada_host=%llu conjunto_host=%llu handles=%u fios=%u "
                  "dxcore_orcamento_local=%llu dxcore_orcamento_nao_local=%llu dxcore_reservavel_local=%llu",etapa,
#else
                  "global_comprometido=%llu privada_host=%llu conjunto_host=%llu handles=%u fios=%u",etapa,
#endif
                  (unsigned long long)m.livre_GPU,(unsigned long long)m.dxcore_uso_local,
                  (unsigned long long)m.dxcore_uso_nao_local,(unsigned long long)m.global_comprometido,
#if defined(MK395_MOTOR_DLL)
                  (unsigned long long)m.privada_host,(unsigned long long)m.conjunto_host,m.handles,m.fios,
                  (unsigned long long)m.dxcore_orcamento_local,(unsigned long long)m.dxcore_orcamento_nao_local,
                  (unsigned long long)m.dxcore_reservavel_local);
#else
                  (unsigned long long)m.privada_host,(unsigned long long)m.conjunto_host,m.handles,m.fios);
#endif
    return b;
}

}  // namespace megakernel::host_win
