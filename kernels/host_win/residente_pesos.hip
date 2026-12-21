/**
 * MOTOR-RESIDENTE (opção 1 da motor-residente-r1): processo residente dono dos pesos na GPU, que troca o motor
 * (mk395_motor.dll) entre capturas SEMRGP sem recarregar os 71,7 GB.
 *
 * Responsabilidades:
 * - carregar os pesos uma vez com o plano e o carregador de produção (leiaute_pesos.h, carregador_pesos.h r77): um
 *   hipMalloc por banco de peso na ordem do plano (a mesma sequência do mk_alocar sem arena do mk395_host), zeragem e
 *   carga dos arquivos de pesos (sem módulo HSACO externo: todos os kernels residem na biblioteca compartilhada do motor);
 * - atender o canal de controle (pipe nomeado \\.\pipe\<controle>, uma linha JSON por pedido e por resposta):
 *   `estado`, `motor` (uma troca) e `encerrar`;
 * - em cada troca: memória antes, pipes nomeados da entrada e da saída do protocolo e o arquivo de stderr da captura
 *   como descritores padrão do motor, o ciclo da DLL (rodar_motor_dll de troca_win32.h) e memória depois;
 * - recusar toda troca seguinte depois de um erro real (motor com código ≠ 0, falha do ciclo da DLL, DLL que não
 *   descarrega, erro HIP): o residente fica "contaminado" e só aceita `encerrar`;
 * - com manter_vivo=1, preservar os bancos entre sessões normais de controle, aceitando somente um cliente
 *   por vez no mesmo pipe. Fechar uma sessão não limpa contaminação nem equivale a encerrar o processo.
 *
 * Uso: residente_pesos.exe controle=<nome do pipe> pesos=<dir> [cabecalhos=<dir>] [config=<config.json>]
 *                          [contexto=32768] [lote=1] [m=4] [rastrear_hip=0|1] [fio_motor=novo|principal] [manter_vivo=0|1]
 *                          [gdn_mxfp4=0..6] [mxfp4_delta_e8m0=0|1|nao|sim]
 *   fio_motor=principal (braço (b) da rodada discriminante, PLANO §6.4): o motor roda na thread principal do
 *   residente em vez de numa std::thread nova por troca.
 *   rastrear_hip=1 (só rodada de diagnóstico): cada troca troca a IAT do motor pelos invólucros de rastreio_hip.h e a
 *   resposta `fim` leva os recursos HIP que o motor criou e não liberou ("rastreio").
 *
 * @package megakernel.host_win
 * @llmdoc Compilado pela receita versionada (scripts/receita_build_395.sh compilar … --residente), do mesmo commit e
 *   com o mesmo SDK da DLL do motor, com o argv da receita HOST de produção. O residente prende a DLL obrigatória de
 *   DLL_PRESAS (o hiprtc do SDK da compilação, NOME_DLL_HIPRTC; LoadLibrary sem FreeLibrary) para não ser descarregada
 *   e recarregada a cada troca, e tenta prender opcionalmente `xrt_coreutil.dll` (quando presente no sistema): se
 *   `xrt_coreutil.dll` estiver ausente, registra aviso e expõe `npu_xrt_disponivel=false` no `estado`, permitindo que
 *   o servidor opere sem NPU na rota `GPU_declarada` (`--no-npu`); o amdhip64 já é importado pelo próprio residente.
 *   O contexto e os BOs da NPU são do motor e morrem com ele.
 *   Pesos: só os bancos de classe peso (o serve não aloca outros). Estado, KV, nível quente do Engram, arenas,
 *   streams, eventos, grafos e módulos são do motor e nascem e morrem em cada troca. O residente nunca escreve nem lê
 *   os bancos depois da carga. Saída: linhas chave=valor no stdout (o chamador grava em residente.log).
 */
#if defined(_WIN32)
#include "troca_win32.h"
#include "memoria_processo.h"
#include "rastreio_hip.h"
#else
#include "troca_posix.h"
#include "memoria_processo_posix.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>
#include "pesos_residentes.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"
#if defined(MK395_MODELO_MISTRAL5_NANO)
#include "interface_mistral5_abi.h"
#endif

using namespace megakernel::host_win;

namespace {

/** Prazo para o cliente abrir os dois pipes/sockets da troca depois da resposta `conectar`. */
constexpr uint32_t PRAZO_CONEXAO_MS=60000;
#if defined(_WIN32)
static_assert(HIP_VERSION_MAJOR>=0 && HIP_VERSION_MAJOR<100 && HIP_VERSION_MINOR>=0 && HIP_VERSION_MINOR<100,
              "the hiprtc DLL name uses two digits for the HIP major version and two for the minor");
/** Nome da DLL do hiprtc do SDK com que se compila: hiprtc + versão maior e menor do HIP com dois dígitos cada
 *  (hip/hip_version.h; HIP 7.16 do ROCm 10.1.0 dá hiprtc0716.dll, HIP 7.17 do 10.2.0 dá hiprtc0717.dll). É o mesmo
 *  nome que o hiprtc.lib desse SDK grava na tabela de importações da mk395_motor.dll. */
constexpr wchar_t NOME_DLL_HIPRTC[]={L'h',L'i',L'p',L'r',L't',L'c',
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MAJOR/10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MAJOR%10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MINOR/10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MINOR%10),
                                     L'.',L'd',L'l',L'l',L'\0'};
/** DLLs obrigatórias importadas pelo motor e não pelo residente, presas no processo para não serem descarregadas e
 *  recarregadas a cada troca. O hiprtc preso é o do SDK desta compilação. Nada no residente nem na troca confere que
 *  o motor importa esse mesmo hiprtc: o motor o importa estaticamente, então, se o nome que ele importa não puder ser
 *  achado na busca de DLLs, a carga dele falha no próprio carregador do Windows (LoadLibraryExW de troca_win32.h);
 *  se um hiprtc de outra versão estiver acessível, ele carrega ao lado do preso. A garantia de que os dois batem vem
 *  de compilar residente e motor pela receita com o mesmo SDK. */
constexpr const wchar_t* DLL_PRESAS[]={NOME_DLL_HIPRTC};
/** DLL opcional do runtime XRT da NPU: presa no processo quando instalada para evitar recarga a cada troca; sua
 *  ausência não impede o residente de subir (a DLL do motor usa `/DELAYLOAD:xrt_coreutil.dll` e opera na rota
 *  `GPU_declarada` sem tocar no XRT). */
constexpr wchar_t NOME_DLL_XRT[]=L"xrt_coreutil.dll";
#endif

/** @return unsigned long PID do processo atual @llmdoc Abstração Win32/POSIX para logs e nomes de canais. */
inline unsigned long pid_processo_atual() {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(getpid());
#endif
}

#if !defined(_WIN32)
volatile sig_atomic_t g_sinal_encerrar_residente=0;
volatile sig_atomic_t g_em_troca_ativa_residente=0;
int g_pipe_sinal_residente[2]={-1,-1};
char g_sock_controle_residente[256]={};
char g_lock_controle_residente[256]={};

void tratar_sinal_encerrar_residente(int sig) noexcept {
    g_sinal_encerrar_residente=1;
    if(g_pipe_sinal_residente[1]>=0) {
        const char b=1;
        (void)::write(g_pipe_sinal_residente[1],&b,1);
    }
    if(g_em_troca_ativa_residente) {
        // Durante troca ativa o motor bloqueia a thread principal: remove async-signal-safe o .sock/.lock do controle
        // (os .sock da troca já foram removidos após accept4) e restaura SIG_DFL para encerrar imediatamente.
        if(g_sock_controle_residente[0]) (void)::unlink(g_sock_controle_residente);
        if(g_lock_controle_residente[0]) (void)::unlink(g_lock_controle_residente);
        struct sigaction dfl{};
        dfl.sa_handler=SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        (void)::sigaction(sig,&dfl,nullptr);
        (void)::raise(sig);
    }
}

void instalar_tratadores_sinais_posix(const std::string& caminho_sock) {
    if(g_pipe_sinal_residente[0]<0) {
        if(::pipe2(g_pipe_sinal_residente,O_NONBLOCK|O_CLOEXEC)!=0)
            falha_posix("pipe2(signal self-pipe)");
    }
    std::strncpy(g_sock_controle_residente,caminho_sock.c_str(),sizeof(g_sock_controle_residente)-1);
    const std::string lock_path=caminho_sock+".lock";
    std::strncpy(g_lock_controle_residente,lock_path.c_str(),sizeof(g_lock_controle_residente)-1);
    struct sigaction sa{};
    sa.sa_handler=tratar_sinal_encerrar_residente;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags=0;  // sem SA_RESTART para interromper accept4/read imediatamente
    (void)::sigaction(SIGTERM,&sa,nullptr);
    (void)::sigaction(SIGINT,&sa,nullptr);
}
#endif

/** @return void @llmdoc Mantém o processo residente retido após contaminação até término externo; no POSIX aguarda o self-pipe de sinal via poll() (100% multithread-safe, sem corrida de despertar perdido mesmo com threads do runtime HIP/ROCr). */
inline void reter_processo_indefinidamente() {
#if defined(_WIN32)
    Sleep(INFINITE);
    std::abort();
#else
    while(!g_sinal_encerrar_residente) {
        if(g_pipe_sinal_residente[0]>=0) {
            pollfd pfd{};
            pfd.fd=g_pipe_sinal_residente[0];
            pfd.events=POLLIN;
            (void)::poll(&pfd,1,-1);
        } else {
            ::pause();
        }
    }
#endif
}

/**
 * Falha explícita de chamada HIP.
 *
 * @param r código devolvido
 * @param onde texto da chamada
 * @return void
 * @throws std::runtime_error: r != hipSuccess
 * @llmdoc Nenhum erro HIP vira resultado ou valor padrão.
 */
void hip_ok(hipError_t r,const char* onde) {
    if(r!=hipSuccess) throw std::runtime_error(std::string(onde)+": "+hipGetErrorString(r));
}
#define HIPR(x) hip_ok((x),#x)

/** Opções da linha de comando do residente (chave=valor). */
struct OpcoesResidente {
    std::string controle,pesos,cabecalhos,config;
    uint32_t contexto=32768,lote=1,m=4;
    bool rastrear_hip=false;  ///< diagnóstico: rastreio dos recursos HIP do motor (rastreio_hip.h)
    bool fio_novo=true;       ///< false com fio_motor=principal: motor na thread principal
    bool manter_vivo=false;   ///< mantém os bancos entre sessões limpas; erros retêm o processo sem nova sessão
    /// modo MXFP4 W4A16 (código de interpretar_gdn_mxfp4, leiaute_pesos.h): 0=INT8 (Normal); 1=tudo (GDN in_proj a partir
    /// da camada 1, a 0 fica em INT8 para a NPU, e out_proj); 2=sem_ab (como 1, com as portas b|a em INT8); 3=out (só GDN out_proj); 4=out_miolo (só GDN out_proj
    /// das camadas centrais, sem as 3 primeiras e as 4 últimas antes do MTP); 5=qsa_sem_ab (2 + QSA + densas MTP
    /// fc_embedding/fc_hidden, com os experts MoE do MTP também em MXFP4); 6=qsa_sem_ab_moe_int8 (5 com mtp.moe.* em
    /// INT8; modo --fast do Flash-Next)
    int gdn_mxfp4=0;
#if defined(MK395_MODELO_MISTRAL5_NANO)
    bool mxfp4_delta_e8m0=true;   ///< obrigatório no Mistral 5 Nano (kernels MoE decodificam Delta-E8M0)
#else
    bool mxfp4_delta_e8m0=false;  ///< comprime in-place os bancos MoE E8M0 em Delta-E8M0 e libera os brutos (-2,88 GiB VRAM)
#endif
};

/**
 * Lê as opções.
 *
 * @param argc número de argumentos
 * @param argv argumentos chave=valor
 * @return OpcoesResidente opções
 * @throws std::runtime_error: argumento sem '=', chave desconhecida ou repetida, controle ou pesos ausentes,
 *   rastrear_hip/manter_vivo fora de 0/1, gdn_mxfp4 (ou env MK395_GDN_MXFP4) fora de 0..6, fio_motor diferente de novo e principal
 * @throws std::invalid_argument: mxfp4_delta_e8m0 ou env MK395_DELTA_E8M0 fora de sim|nao|1|0, ou MK395_DELTA_E8M0=1|sim
 *   herdado no ambiente sem mxfp4_delta_e8m0= explícito no argv do residente
 * @llmdoc Padrões iguais aos do mk395_host: cabecalhos = pesos e config = <pesos>/config.json; contexto, lote e m
 *   com os padrões do serve. Quando `gdn_mxfp4=` não vem em argv, lê `MK395_GDN_MXFP4` do ambiente do berço. Já
 *   `mxfp4_delta_e8m0` altera o formato físico dos 144 bancos MoE: a sintaxe de `MK395_DELTA_E8M0` é sempre validada,
 *   e `MK395_DELTA_E8M0=1|sim` herdado sem `mxfp4_delta_e8m0=` explícito em argv falha imediatamente antes da carga
 *   de 71,7 GB (evitando comprimir bancos por acidente em berço que não pediu `mxfp4_delta_e8m0=1`).
 */
OpcoesResidente ler_opcoes(int argc,char** argv) {
    OpcoesResidente o;
    bool gdn_mxfp4_argv=false;
    bool delta_e8m0_argv=false;
    std::vector<std::string> vistas;
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];
        const auto p=a.find('=');
        if(p==std::string::npos || !p) throw std::runtime_error("argument without key=value: "+a);
        const std::string k=a.substr(0,p),v=a.substr(p+1);
        if(std::find(vistas.begin(),vistas.end(),k)!=vistas.end()) throw std::runtime_error("repeated option: "+k);
        vistas.push_back(k);
        if(k=="controle") o.controle=v; else if(k=="pesos") o.pesos=v; else if(k=="cabecalhos") o.cabecalhos=v;
        else if(k=="config") o.config=v; else if(k=="contexto") o.contexto=uint32_t(std::stoul(v));
        else if(k=="lote") o.lote=uint32_t(std::stoul(v)); else if(k=="m") o.m=uint32_t(std::stoul(v));
        else if(k=="rastrear_hip") {
            if(v!="0" && v!="1") throw std::runtime_error("rastrear_hip= accepts 0 or 1: "+v);
#if !defined(_WIN32)
            if(v=="1") throw std::runtime_error("rastrear_hip=1 unavailable on Linux; use rocprofv3");
#endif
            o.rastrear_hip=v=="1";
        }
        else if(k=="manter_vivo") {
            if(v!="0" && v!="1") throw std::runtime_error("manter_vivo= accepts 0 or 1: "+v);
            o.manter_vivo=v=="1";
        }
        else if(k=="gdn_mxfp4") {
            o.gdn_mxfp4=interpretar_gdn_mxfp4(v);
            gdn_mxfp4_argv=true;
        }
        else if(k=="mxfp4_delta_e8m0") {
            o.mxfp4_delta_e8m0=mxfp4_delta_e8m0::interpretar_delta_e8m0_texto(v.c_str(),"mxfp4_delta_e8m0");
            delta_e8m0_argv=true;
        }
        else if(k=="fio_motor") {
            if(v!="novo" && v!="principal") throw std::runtime_error("fio_motor= accepts novo or principal: "+v);
            o.fio_novo=v=="novo";
        }
        else throw std::runtime_error("unknown option: "+k);
    }
    if(!gdn_mxfp4_argv) {
        if(const char* env_mx=std::getenv("MK395_GDN_MXFP4"); env_mx && env_mx[0]!='\0')
            o.gdn_mxfp4=interpretar_gdn_mxfp4(env_mx);
    }
    {
        bool env_delta_def=false;
        const bool env_delta_val=mxfp4_delta_e8m0::ler_delta_e8m0_ambiente_opcional(env_delta_def);
        if(!delta_e8m0_argv && env_delta_def && env_delta_val) {
            throw std::invalid_argument(
                "MK395_DELTA_E8M0=1 in the environment requires an explicit mxfp4_delta_e8m0=1|0 in the resident argv before loading");
        }
    }
    if(o.controle.empty() || o.pesos.empty())
        throw std::runtime_error("controle= and pesos= are required");
    if(o.cabecalhos.empty()) o.cabecalhos=o.pesos;
    if(o.config.empty()) o.config=(std::filesystem::path(o.pesos)/"config.json").string();
    return o;
}

/** Estado do residente: plano, bancos e contas das trocas. */
struct Residente {
    OpcoesResidente o;
    Plano plano;
    std::vector<BancoResidente> bancos;  ///< bancos de peso na ordem do plano (fatias alinhadas a 256 B das arenas)
    std::vector<void*> arenas;           ///< alocações raiz hipMalloc donas das fatias em `bancos`
    uint32_t trocas=0;
    bool contaminado=false;
    bool npu_xrt_disponivel=false;  ///< true se xrt_coreutil.dll foi carregada e presa no processo
    std::string motivo;
    LUID luid{};             ///< adaptador do dispositivo HIP 0 (medidas DXCore/D3DKMT)
    MemoriaProcesso pronto;  ///< memória quando o residente ficou pronto (antes da primeira troca)
#if defined(MK395_MODELO_MISTRAL5_NANO)
    std::unique_ptr<megakernel::host_win::mistral5::PesosMistral5GPU> pesos_mistral5;
    megakernel::host_win::mistral5::TabelaPesosMistral5ABI tabela_mistral5_abi{};
#endif
    /**
     * Marca o residente como contaminado (só aceita `encerrar` daqui em diante).
     *
     * @param m motivo
     * @return void
     * @llmdoc Guarda o primeiro motivo.
     */
    void contaminar(const std::string& m) { if(!contaminado) { contaminado=true;motivo=m; } }
    /**
     * Libera os bancos de peso residentes.
     *
     * @return void
     * @llmdoc Chamado no encerramento normal e pelo destrutor; idempotente.
     */
    void liberar() {
#if defined(MK395_MODELO_MISTRAL5_NANO)
        bancos.clear();
        pesos_mistral5.reset();
#else
        for(void* a:arenas) if(a) (void)hipFree(a);
        arenas.clear();
        for(auto& b:bancos) b.endereco=0;
#endif
    }
    /** @return void @llmdoc Libera o que ainda estiver alocado. */
    ~Residente() { liberar(); }
};

/**
 * Carga única: plano, alocação, zeragem, carga dos pesos e compressão opcional Delta-E8M0.
 *
 * @param r residente (opções preenchidas)
 * @return void
 * @throws std::runtime_error: falha HIP, shard de pesos ausente, truncado ou ilegível, erro de roundtrip
 *   Delta-E8M0 ou ausência de redução líquida de bytes em banco MoE comprimido
 * @llmdoc A linha `carga` sai no formato da do mk395_host, para a mesma leitura. A carga lê os arquivos de pesos e
 *   não relê nem confere o que subiu: shard que falta ou não se lê é erro. Sem módulo HSACO externo (todos os kernels
 *   do NAPKIN residem na biblioteca compartilhada do motor). Com `mxfp4_delta_e8m0=1`, os `3 * CAMADAS` bancos MoE
 *   `E8M0` são comprimidos na GPU após a carga, trocam de dono para novos buffers compactos estritamente menores
 *   (`bytes_alinhados256 < b.bytes`) e liberam os buffers brutos por `hipFree` (-2,88 GiB reais de VRAM livre).
 */
void carregar(Residente& r) {
    const auto t0=std::chrono::steady_clock::now();
    HIPR(hipSetDevice(0));
    hipDeviceProp_t prop{};HIPR(hipGetDeviceProperties(&prop,0));
    size_t livre0=0,total=0;HIPR(hipMemGetInfo(&livre0,&total));
    std::printf("device=%s arch=%s memory_free=%.2fGiB total=%.2fGiB\n",prop.name,prop.gcnArchName,
                livre0/1073741824.0,total/1073741824.0);
#if defined(MK395_MODELO_MISTRAL5_NANO)
    {
        using namespace megakernel::host_win::mistral5;
        const ModoCargaMistral5 modo_m5=(r.o.gdn_mxfp4!=0)
            ? ModoCargaMistral5::FastMXFP4
            : ModoCargaMistral5::NormalINT8;
        r.pesos_mistral5=std::make_unique<PesosMistral5GPU>(
            carregar_pesos_mistral5_gpu(r.o.pesos,modo_m5,r.o.mxfp4_delta_e8m0));
        r.tabela_mistral5_abi=exportar_abi_mistral5(*r.pesos_mistral5);
        r.bancos.clear();
        r.bancos.push_back({reinterpret_cast<uint64_t>(&r.tabela_mistral5_abi),
                            uint64_t(sizeof(r.tabela_mistral5_abi))});
        r.plano.mtp_moe_mxfp4=false;  // Mistral 5 não usa opt-in de requantização de MTP (experts já vêm MXFP4 no checkpoint)
        const double seg=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        std::printf("RESULTADO load modelo=mistral-5-nano modo=%s delta_e8m0=%d bancos_alocados=%zu "
                    "bancos_bytes=%llu delta_economizado_gib=%.3f tempo_total=%.1fs\n",
                    (modo_m5==ModoCargaMistral5::FastMXFP4) ? "fast_mxfp4" : "normal_int8",
                    int(r.o.mxfp4_delta_e8m0),r.pesos_mistral5->alocacoes_.size(),
                    (unsigned long long)r.pesos_mistral5->bytes_alocados_total,
                    r.pesos_mistral5->bytes_economizados_delta/1073741824.0,seg);
        std::fflush(stdout);
        return;
    }
#else
    const json::Valor cfg=ler_config(r.o.config);
    r.plano=montar_plano(r.o.cabecalhos,cfg,r.o.contexto,r.o.lote,r.o.m,r.o.gdn_mxfp4);
    const auto indices=indices_bancos_peso(r.plano);
    std::printf("plan bancos=%zu banks_weight=%zu tensors_gpu=%zu gdn_mxfp4=%d\n",r.plano.bancos.size(),indices.size(),
                r.plano.tensores.size(),int(r.o.gdn_mxfp4));
    const auto a0=std::chrono::steady_clock::now();
    auto alinhar256=[](uint64_t n) -> uint64_t { return (n+255ull)&~255ull; };
    auto eh_moe_delta=[&](const Banco& b) -> bool {
        return r.o.mxfp4_delta_e8m0 && b.classe=="peso" && b.dtype=="E8M0" &&
               b.camada>=0 && b.camada<int(dimensoes_modelo::CAMADAS);
    };
    uint64_t total_perm=0,total_moe_bruto=0,bytes=0;
    for(const uint32_t i:indices) {
        const auto& b=r.plano.bancos[i];
        if(eh_moe_delta(b)) total_moe_bruto+=alinhar256(b.bytes);
        else total_perm+=alinhar256(b.bytes);
        bytes+=b.bytes;
    }
    void* arena_perm=nullptr;
    void* arena_moe=nullptr;
    auto alinhar4k=[](uint64_t n) -> uint64_t { return (n+4095ull)&~4095ull; };
    if(total_perm) {
        total_perm=alinhar4k(total_perm);
        HIPR(hipMalloc(&arena_perm,size_t(total_perm)));
        r.arenas.push_back(arena_perm);
    }
    if(total_moe_bruto) {
        total_moe_bruto=alinhar4k(total_moe_bruto);
        HIPR(hipMalloc(&arena_moe,size_t(total_moe_bruto)));
        r.arenas.push_back(arena_moe);
    }
    uint64_t off_perm=0,off_moe=0;
    r.bancos.reserve(indices.size());
    for(const uint32_t i:indices) {
        auto& b=r.plano.bancos[i];
        uint64_t end=0;
        if(eh_moe_delta(b)) {
            end=reinterpret_cast<uint64_t>(arena_moe)+off_moe;
            off_moe+=alinhar256(b.bytes);
        } else {
            end=reinterpret_cast<uint64_t>(arena_perm)+off_perm;
            off_perm+=alinhar256(b.bytes);
        }
        r.bancos.push_back({end,b.bytes});
        b.endereco=end;
    }
    const auto a1=std::chrono::steady_clock::now();
    if(arena_perm) {
        HIPR(hipMemset(arena_perm,0,size_t(total_perm)));
        HIPR(hipDeviceSynchronize());
    }
    if(arena_moe) {
        HIPR(hipMemset(arena_moe,0,size_t(total_moe_bruto)));
        HIPR(hipDeviceSynchronize());
    }
    const auto a2=std::chrono::steady_clock::now();
    std::printf("bancos alocados=%zu arenas=%zu bytes=%llu (%.2f GiB) alocacao=%.0fms zerar=%.0fms\n",r.bancos.size(),
                r.arenas.size(),(unsigned long long)bytes,bytes/1073741824.0,
                std::chrono::duration<double,std::milli>(a1-a0).count(),
                std::chrono::duration<double,std::milli>(a2-a1).count());
    const auto c=carregar_pesos(r.plano,r.o.pesos);
    std::printf("carga shards=%llu tensores=%llu (int8=%llu mxfp4=%llu mxfp4_densa=%llu bruto=%llu) ausentes=%llu sem_banco=%llu lidos=%.3fGB "
                "gpu=%.3fGB tempo=%.1fs (%.2f GB/s read)\n",(unsigned long long)c.shards,(unsigned long long)c.tensores,
                (unsigned long long)c.int8,(unsigned long long)c.mxfp4,(unsigned long long)c.mxfp4_densa,(unsigned long long)c.bruto,
                (unsigned long long)c.tensores_ausentes,(unsigned long long)c.tensores_sem_banco,c.bytes_lidos/1e9,
                c.bytes_gpu/1e9,c.segundos,c.segundos>0 ? c.bytes_lidos/1e9/c.segundos : 0.0);
    if(c.tensores_ausentes) throw std::runtime_error("load: "+std::to_string(c.tensores_ausentes)+
                                                     " tensors in missing or truncated shards in "+r.o.pesos);
    if(r.o.mxfp4_delta_e8m0) {
        constexpr uint64_t BYTES_BRUTOS_MOE =
            uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
            (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);
        constexpr uint32_t NUM_SB_MOE_ESPERADO =
            mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE));
        struct ItemComp {
            size_t pos=0;
            uint32_t bytes_comp=0;
            uint64_t bytes_alinhados256=0;
            void* tmp_dev=nullptr;
        };
        std::vector<ItemComp> itens;
        size_t qtd_moe=0u;
        uint64_t bruto_moe=0u,comp_moe=0u,aloc_moe=0u;
        try {
            for(size_t pos=0;pos<indices.size();++pos) {
                auto& b=r.plano.bancos[indices[pos]];
                if(!eh_moe_delta(b)) continue;
                auto comp=mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<NUM_SB_MOE_ESPERADO>(
                    reinterpret_cast<const uint8_t*>(b.endereco),uint32_t(b.bytes),b.nome);
                if(comp.bytes_alinhados256>=b.bytes) {
                    (void)hipFree(comp.ptr_dev);
                    throw std::runtime_error("delta_e8m0_residente: MoE bank without a net byte reduction ("+
                                             std::to_string(comp.bytes_alinhados256)+" >= "+std::to_string(b.bytes)+
                                             "): "+b.nome);
                }
                itens.push_back({pos,comp.bytes_comp,comp.bytes_alinhados256,comp.ptr_dev});
                bruto_moe+=b.bytes;
                comp_moe+=comp.bytes_comp;
                aloc_moe+=comp.bytes_alinhados256;
                ++qtd_moe;
            }
            void* arena_comp=nullptr;
            if(aloc_moe) {
                HIPR(hipMalloc(&arena_comp,size_t(aloc_moe)));
                r.arenas.push_back(arena_comp);
                uint64_t off_c=0;
                for(auto& it:itens) {
                    auto& b=r.plano.bancos[indices[it.pos]];
                    const uint64_t novo_end=reinterpret_cast<uint64_t>(arena_comp)+off_c;
                    HIPR(hipMemcpy(reinterpret_cast<void*>(novo_end),it.tmp_dev,size_t(it.bytes_alinhados256),hipMemcpyDeviceToDevice));
                    HIPR(hipFree(it.tmp_dev));
                    it.tmp_dev=nullptr;
                    r.bancos[it.pos]={novo_end,it.bytes_alinhados256};
                    b.endereco=novo_end;
                    b.bytes_delta_e8m0=it.bytes_comp;
                    bytes-=b.bytes;
                    bytes+=it.bytes_alinhados256;
                    off_c+=it.bytes_alinhados256;
                }
            }
            if(arena_moe) {
                HIPR(hipFree(arena_moe));
                r.arenas.erase(std::remove(r.arenas.begin(),r.arenas.end(),arena_moe),r.arenas.end());
                arena_moe=nullptr;
            }
        } catch(...) {
            for(auto& it:itens) if(it.tmp_dev) (void)hipFree(it.tmp_dev);
            throw;
        }
        std::printf("RESULTADO delta_e8m0_residente bancos=%zu bruto_bytes=%llu comp_bytes=%llu alocado_bytes=%llu "
                    "vram_liberada_gib=%.3f erros_roundtrip=0\n",
                    qtd_moe,(unsigned long long)bruto_moe,(unsigned long long)comp_moe,(unsigned long long)aloc_moe,
                    (double(bruto_moe)-double(aloc_moe))/1073741824.0);
    }
    std::printf("RESULTADO load bancos_peso=%zu bancos_bytes=%llu tempo_total=%.1fs\n",r.bancos.size(),
                (unsigned long long)bytes,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
    std::fflush(stdout);
#endif
}

/**
 * Uma troca do motor (pedido `motor`): pipes, ciclo da DLL e memória.
 *
 * @param r residente
 * @param pedido {"comando":"motor","dll":…,"argv":[dll,chave=valor…],"erros":<stderr da captura>,"rotulo":…}
 * @param canal canal de controle (respostas `recusa`, `conectar` e `fim`)
 * @return bool true se o canal de controle seguiu aberto após a resposta; false se o cliente fechou o canal ao final
 * @throws std::runtime_error: falha de preparação (pipes, arquivo, conexão) ou de SetStdHandle; quem chama
 *   responde `erro` e contamina o residente
 * @llmdoc O arquivo de stderr já existe (o medidor o cria, como no processo novo) e é aberto para escrita com
 *   compartilhamento de leitura e escrita. argv[0] do pedido vira o caminho da DLL. Erro real (falha do ciclo da DLL,
 *   motor com código ≠ 0, DLL que não descarrega, erro HIP) contamina o residente. A resposta `fim` leva a lista "memoria" com as medidas de memoria_processo.h em
 *   antes_troca, antes_carregar_dll, apos_motor (motor retornou, DLL carregada), apos_descarregar_dll e depois_troca;
 *   o motor escreve as fronteiras internas (MEMORIA_TROCA) no stderr da captura. O juiz faz as diferenças. Com
 *   rastrear_hip=1, "rastreio" leva os recursos HIP criados pelo motor e vivos quando ele retornou (senão null).
 *   Se o cliente fechar o canal de controle depois de a troca já concluir limpa (`!r.contaminado`), devolve `false`
 *   sem contaminar os pesos para que o laço principal reabra o canal em `manter_vivo=1`.
 */
bool atender_motor(Residente& r,const json::Valor& pedido,CanalControle& canal) {
    const uint32_t troca=++r.trocas;
    const auto recusar=[&](const std::string& motivo,const std::string& extra) {
        canal.escrever("{\"etapa\":\"recusa\",\"troca\":"+std::to_string(troca)+",\"motivo\":"+texto_JSON(motivo)+extra+"}");
    };
    if(r.contaminado) { recusar("resident contaminated: "+r.motivo,""); return true; }
    const std::string dll=pedido["dll"].str(),erros=pedido["erros"].str(),rotulo=pedido["rotulo"].str();
    const auto& lista=pedido["argv"];
    if(lista.tipo!=json::Valor::Tipo::LISTA || lista.lista.size()<2) { recusar("request without argv",""); return true; }
    std::vector<std::string> argumentos{dll};
    for(size_t i=1;i<lista.lista.size();++i) argumentos.push_back(lista.lista[i].str());
    if(r.o.mxfp4_delta_e8m0) {
        bool tem_serve_lote=false,delta_motor_ligado=false,delta_motor_desligado=false;
        for(size_t i=1;i<argumentos.size();++i) {
            const auto& ag=argumentos[i];
            if(ag.rfind("serve_lote=",0)==0) tem_serve_lote=true;
            else if(ag=="mxfp4_delta_e8m0=1" || ag=="mxfp4_delta_e8m0=sim") delta_motor_ligado=true;
            else if(ag=="mxfp4_delta_e8m0=0" || ag=="mxfp4_delta_e8m0=nao") delta_motor_desligado=true;
        }
        bool env_def=false;
        const bool env_val=mxfp4_delta_e8m0::ler_delta_e8m0_ambiente_opcional(env_def);
        const bool delta_efetivo=delta_motor_ligado || (!delta_motor_desligado && env_def && env_val);
        if(!tem_serve_lote || !delta_efetivo) {
            recusar("resident loaded with mxfp4_delta_e8m0=1 requires a serve_lote engine with mxfp4_delta_e8m0=sim","");
            return true;
        }
    }
    if(!r.npu_xrt_disponivel) {
        for(size_t i=1;i<argumentos.size();++i) {
            const auto& ag=argumentos[i];
            if(ag.rfind("prefill_NPU=",0)==0 && ag.size()>12) {
                recusar("xrt_coreutil.dll missing in the resident (npu_xrt=0): prefill_NPU route refused before loading the DLL; use GPU_declarada (--no-npu)","");
                return true;
            }
        }
    }
    std::printf("EXCHANGE %u start label=%s dll=%s arguments=%zu\n",troca,rotulo.c_str(),dll.c_str(),argumentos.size());
    std::fflush(stdout);
    std::string memoria="["+memoria_JSON("antes_troca",medir_memoria_processo(r.luid));
    const auto medir=[&](const char* etapa) { memoria+=","+memoria_JSON(etapa,medir_memoria_processo(r.luid)); };
    std::vector<char*> argv;
    for(auto& a:argumentos) argv.push_back(a.data());
    argv.push_back(nullptr);
    const InterfaceMotor i{uint32_t(r.bancos.size()),r.bancos.data(),int32_t(argumentos.size()),argv.data(),0,0,0};
#if defined(_WIN32)
    const std::wstring base=L"\\\\.\\pipe\\mk395-residente-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(troca);
    PipeTroca entrada(base+L"-entrada",PIPE_ACCESS_INBOUND),saida(base+L"-saida",PIPE_ACCESS_OUTBOUND);
    HANDLE arquivo=CreateFileW(largo(erros).c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL,nullptr);
    if(arquivo==INVALID_HANDLE_VALUE) falha_win32("CreateFileW(exchange stderr "+erros+")");
    const std::unique_ptr<void,decltype(&CloseHandle)> arquivo_dono(arquivo,&CloseHandle);
    LARGE_INTEGER tamanho{};
    if(!GetFileSizeEx(arquivo,&tamanho) || tamanho.QuadPart!=0) throw std::runtime_error("exchange stderr is not empty: "+erros);
    canal.escrever("{\"etapa\":\"conectar\",\"troca\":"+std::to_string(troca)+",\"entrada\":"+texto_JSON(entrada.nome())+
                   ",\"saida\":"+texto_JSON(saida.nome())+"}");
    entrada.conectar(PRAZO_CONEXAO_MS);
    saida.conectar(PRAZO_CONEXAO_MS);
    const HANDLE copias[3]={duplicar(entrada.handle()),duplicar(saida.handle()),duplicar(arquivo)};
    uint32_t entradas_IAT=0;
    const auto carregado=[&](HMODULE motor) {
        if(!r.o.rastrear_hip) return;
        entradas_IAT=rastreio_hip::instalar(motor);
        if(!entradas_IAT) throw std::runtime_error("HIP trace: no engine IAT entry was replaced");
    };
    const ResultadoDLL d=rodar_motor_dll(largo(dll),copias,i,r.o.fio_novo,medir,carregado);
    const std::string rastreio=r.o.rastrear_hip && d.executou ? rastreio_hip::relatorio_JSON(entradas_IAT) : "null";
#else
    if(r.o.rastrear_hip) throw std::runtime_error("rastrear_hip=1 unavailable on Linux; use rocprofv3");
    const std::string base=(diretorio_runtime_napkin()/("mk395-residente-"+std::to_string(pid_processo_atual())+"-"+std::to_string(troca))).string();
    PipeTroca entrada(base+"-entrada.sock"),saida(base+"-saida.sock");
    const int arq_fd=::open(erros.c_str(),O_WRONLY|O_CLOEXEC);
    if(arq_fd<0) falha_posix("open(exchange stderr "+erros+")");
    struct FecharFd { int fd; ~FecharFd() { if(fd>=0) ::close(fd); } } arquivo_dono{arq_fd};
    struct stat st{};
    if(::fstat(arq_fd,&st)!=0 || st.st_size!=0) throw std::runtime_error("exchange stderr is not empty: "+erros);
    canal.escrever("{\"etapa\":\"conectar\",\"troca\":"+std::to_string(troca)+",\"entrada\":"+texto_JSON(entrada.nome())+
                   ",\"saida\":"+texto_JSON(saida.nome())+"}");
    entrada.conectar(PRAZO_CONEXAO_MS);
    saida.conectar(PRAZO_CONEXAO_MS);
    const int copias[3]={duplicar(entrada.fd()),duplicar(saida.fd()),duplicar(arq_fd)};
    struct GuardaTrocaAtiva {
        GuardaTrocaAtiva() noexcept { g_em_troca_ativa_residente=1; }
        ~GuardaTrocaAtiva() noexcept { g_em_troca_ativa_residente=0; }
    } guarda_troca_ativa;
    const ResultadoDLL d=rodar_motor_dll(dll,copias,i,r.o.fio_novo,medir,nullptr);
    const std::string rastreio="null";
#endif
    const hipError_t sincronizacao=hipDeviceSynchronize();
    if(sincronizacao!=hipSuccess) {  // sem medir com o dispositivo em erro
        r.contaminar(std::string("HIP error after the exchange: ")+hipGetErrorString(sincronizacao));
        try {
            canal.escrever("{\"etapa\":\"fim\",\"troca\":"+std::to_string(troca)+",\"rotulo\":"+texto_JSON(rotulo)+
                           ",\"codigo\":"+std::to_string(d.codigo)+",\"falha\":"+texto_JSON(d.falha)+
                           ",\"contaminado\":true,\"motivo\":"+texto_JSON(r.motivo)+"}");
        } catch(const std::exception&) {
            return false;
        }
        return true;
    }
    medir("depois_troca");
    memoria+="]";
    // `CODIGO_ERRO_HOST_LIMPO` já garante verificação HIP/sessão/E3 na thread do motor e `hipDeviceSynchronize()`
    // acima confirmou a saúde global do dispositivo sem consultar `hipGetLastError()` thread-local desta thread.
    const bool erro_host_limpo=(d.codigo==CODIGO_ERRO_HOST_LIMPO && d.falha.empty() && d.descarregado);
    if(!d.falha.empty()) r.contaminar("exchange "+std::to_string(troca)+": "+d.falha);
    if(!d.executou && d.falha.empty()) r.contaminar("exchange "+std::to_string(troca)+" without engine execution");
    if(d.codigo!=0 && !erro_host_limpo) r.contaminar("engine of exchange "+std::to_string(troca)+" ended with code "+std::to_string(d.codigo));
    if(!d.descarregado) r.contaminar("engine DLL still loaded after FreeLibrary");
    if(erro_host_limpo) {
        std::printf("EXCHANGE %u host-only failure (code=%d), GPU healthy, resident weights kept\n",troca,d.codigo);
        std::fflush(stdout);
    }
    char numeros[400];
    std::snprintf(numeros,sizeof numeros,"\"codigo\":%d,\"executou\":%s,\"descarregado\":%s,\"s_carregar_dll\":%.3f,"
                  "\"s_motor\":%.3f,\"s_descarregar_dll\":%.3f",
                  d.codigo,d.executou ? "true" : "false",d.descarregado ? "true" : "false",d.s_carregar,d.s_motor,
                  d.s_descarregar);
    const std::string resposta_fim=
        "{\"etapa\":\"fim\",\"troca\":"+std::to_string(troca)+",\"rotulo\":"+texto_JSON(rotulo)+","+numeros+
        ",\"memoria\":"+memoria+",\"pronto\":"+memoria_JSON("pronto",r.pronto)+
        ",\"rastreio\":"+rastreio+
        ",\"falha\":"+texto_JSON(d.falha)+",\"contaminado\":"+(r.contaminado ? "true" : "false")+
        ",\"motivo\":"+texto_JSON(r.motivo)+"}";
    if(!r.contaminado) {
        try {
            canal.escrever(resposta_fim);
        } catch(const std::exception& e) {
            // A troca já concluiu limpa (hipDeviceSynchronize OK, DLL descarregada e !r.contaminado):
            // desconexão tardia do cliente no canal de controle (ex.: EPIPE no POSIX) não corrompe os pesos.
            std::printf("EXCHANGE %u finished cleanly (client closed control before final reply: %s); resident weights kept\n",
                        troca,e.what());
            std::fflush(stdout);
            return false;
        }
        return true;
    }
    try {
        canal.escrever(resposta_fim);
    } catch(const std::exception&) {
        return false;
    }
    return true;
}

/**
 * Resposta do pedido `estado`.
 *
 * @param r residente
 * @return std::string linha JSON
 * @llmdoc Trocas, regime (manter_vivo, fio_motor, rastrear_hip, gdn_mxfp4, mtp_moe_mxfp4, mxfp4_delta_e8m0,
 *   npu_xrt_disponivel), contaminação e a memória de quando o residente ficou pronto.
 */
std::string estado_JSON(const Residente& r) {
    return "{\"etapa\":\"estado\",\"trocas\":"+std::to_string(r.trocas)+",\"manter_vivo\":"+(r.o.manter_vivo ? "true" : "false")+",\"fio_motor\":"+(r.o.fio_novo ? "\"novo\"" : "\"principal\"")+",\"rastrear_hip\":"+
           (r.o.rastrear_hip ? "true" : "false")+",\"gdn_mxfp4\":"+(r.o.gdn_mxfp4 ? "true" : "false")+",\"gdn_mxfp4_modo\":"+std::to_string(r.o.gdn_mxfp4)+",\"mtp_moe_mxfp4\":"+(r.plano.mtp_moe_mxfp4 ? "true" : "false")+",\"mxfp4_delta_e8m0\":"+(r.o.mxfp4_delta_e8m0 ? "true" : "false")+",\"npu_xrt_disponivel\":"+(r.npu_xrt_disponivel ? "true" : "false")+",\"contaminado\":"+(r.contaminado ? "true" : "false")+",\"pronto\":"+
           memoria_JSON("pronto",r.pronto)+"}";
}

}  // namespace

/**
 * Residente: carga única e trocas em uma sessão normal ou em sessões sucessivas explicitamente persistentes.
 *
 * @param argc número de argumentos
 * @param argv ver o cabeçalho
 * @return int 0 = encerrado limpo; 1 = encerrado contaminado; 2 = erro (carga, canal ou exceção)
 * @llmdoc O canal só é criado depois da carga: o cliente que consegue abri-lo já tem o residente pronto.
 *   Pedido malformado ou falha de preparação de uma troca contamina o residente e responde `erro`, sem sair do laço.
 *   Sem manter_vivo, fechar o canal preserva o encerramento histórico. Com manter_vivo=1, EOF entre operações
 *   concluídas mantém os bancos e reabre o mesmo canal para uma sessão. Erro, contaminação ou interrupção de
 *   protocolo retêm o processo sem aceitar sessão nova; somente recuperação explícita pode liberá-lo.
 */
int main(int argc,char** argv) {
    try {
        const auto o=ler_opcoes(argc,argv);
        Residente r;
        r.o=o;
        std::printf("resident start pid=%lu controle=%s pesos=%s cabecalhos=%s gdn_mxfp4=%d mxfp4_delta_e8m0=%d\n",pid_processo_atual(),
                    o.controle.c_str(),o.pesos.c_str(),o.cabecalhos.c_str(),int(o.gdn_mxfp4),int(o.mxfp4_delta_e8m0));
        std::fflush(stdout);
#if defined(_WIN32)
        for(const wchar_t* presa:DLL_PRESAS)
            if(!LoadLibraryW(presa)) falha_win32("LoadLibraryW("+estreito(presa)+") to pin the DLL between exchanges");
        if(LoadLibraryW(NOME_DLL_XRT)) {
            r.npu_xrt_disponivel=true;
        } else {
            const DWORD err=GetLastError();
            std::printf("resident warning: %s missing (win32=%lu) — NPU unavailable; use the GPU_declarada route (--no-npu)\n",
                        estreito(NOME_DLL_XRT).c_str(),static_cast<unsigned long>(err));
            std::fflush(stdout);
        }
#else
        {
            const std::string soname_hip="libhiprtc.so."+std::to_string(HIP_VERSION_MAJOR);
            const char* candidatos[]={soname_hip.c_str(),"libhiprtc.so.7","libhiprtc.so.6","libhiprtc.so"};
            void* hiprtc_h=nullptr;
            for(const char* cand:candidatos) {
                hiprtc_h=::dlopen(cand,RTLD_NOW|RTLD_GLOBAL);
                if(hiprtc_h) break;
            }
            if(!hiprtc_h) {
                const char* err=::dlerror();
                throw std::runtime_error(std::string("dlopen(")+soname_hip+"/libhiprtc.so) to pin between exchanges failed: "+(err ? err : "unknown error"));
            }
        }
#if defined(MK395_COM_NPU_E3)
        if(::dlopen("libxrt_coreutil.so.2",RTLD_LAZY|RTLD_LOCAL) || ::dlopen("libxrt_coreutil.so",RTLD_LAZY|RTLD_LOCAL)) {
            r.npu_xrt_disponivel=true;
        } else {
            std::printf("resident warning: libxrt_coreutil.so missing — NPU unavailable; use the GPU_declarada route (--no-npu)\n");
            std::fflush(stdout);
        }
#else
        r.npu_xrt_disponivel=false;
        std::printf("resident warning: built without NPU/XRT support on Linux — use the GPU_declarada route (--no-npu)\n");
        std::fflush(stdout);
#endif
#endif
        carregar(r);
        auto canal=std::make_unique<CanalControle>(o.controle);
#if !defined(_WIN32)
        instalar_tratadores_sinais_posix(canal->caminho());
#endif
        r.luid=luid_do_dispositivo();
        r.pronto=medir_memoria_processo(r.luid);
#if defined(_WIN32)
        const std::string controle_log="\\\\.\\pipe\\"+o.controle;
#else
        const std::string controle_log=canal->caminho();
#endif
        std::printf("RESIDENTE pronto controle=%s gdn_mxfp4=%d mtp_moe_mxfp4=%d mxfp4_delta_e8m0=%d npu_xrt=%d %s\n",controle_log.c_str(),
                    int(o.gdn_mxfp4),int(r.plano.mtp_moe_mxfp4),int(o.mxfp4_delta_e8m0),int(r.npu_xrt_disponivel),memoria_linha("pronto",r.pronto).c_str());
        std::fflush(stdout);
        bool encerrar=false;
        bool encerrar_por_sinal=false;
        try {
            do {
#if defined(_WIN32)
                canal->aceitar();
                for(std::string linha;!encerrar && canal->ler_linha(linha);) {
#else
                if(!canal->aceitar(&g_sinal_encerrar_residente)) { encerrar=true; encerrar_por_sinal=true; break; }
                for(std::string linha;!encerrar && !g_sinal_encerrar_residente && canal->ler_linha(linha,&g_sinal_encerrar_residente);) {
#endif
                    std::printf("controle <- %s\n",linha.c_str());std::fflush(stdout);
                    try {
                        const json::Valor pedido=json::analisar(linha);
                        const std::string comando=pedido["comando"].str();
                        if(comando=="estado") canal->escrever(estado_JSON(r));
                        else if(comando=="motor") {
                            if(!atender_motor(r,pedido,*canal)) break;
                        }
                        else if(comando=="encerrar") encerrar=true;
                        else throw std::runtime_error("unknown command: "+comando);
                    } catch(const std::exception& e) {
                        r.contaminar(std::string("request failed: ")+e.what());
                        try {
                            canal->escrever("{\"etapa\":\"erro\",\"motivo\":"+texto_JSON(e.what())+"}");
                        } catch(const std::exception&) {
                            break;
                        }
                    }
                }
#if !defined(_WIN32)
                if(g_sinal_encerrar_residente) { encerrar=true; encerrar_por_sinal=true; }
#endif
                if(o.manter_vivo && !encerrar) {
                    if(r.contaminado) {
                        std::printf("RESIDENTE retained contaminated without a new session motivo=%s\n",r.motivo.c_str());
                        std::fflush(stdout);
                        reter_processo_indefinidamente();
                        encerrar=true; encerrar_por_sinal=true;
                        break;
                    }
                    canal.reset();
                    canal=std::make_unique<CanalControle>(o.controle);
                    std::printf("RESIDENTE clean session ended weights kept trocas=%u\n",r.trocas);
                    std::fflush(stdout);
                }
            } while(o.manter_vivo && !encerrar);
        } catch(const std::exception& e) {
            if(o.manter_vivo) {
                r.contaminar(std::string("control interrupted: ")+e.what());
                std::printf("RESIDENTE retained control interrupted without a new session motivo=%s\n",r.motivo.c_str());
                std::fflush(stdout);
                reter_processo_indefinidamente();
                encerrar=true; encerrar_por_sinal=true;
            } else {
                throw;
            }
        }
        const uint32_t trocas=r.trocas;
        const bool contaminado=r.contaminado;
        r.liberar();
        std::printf("RESIDENTE ended trocas=%u contaminado=%d motivo=%s pedido_encerrar=%d\n",trocas,int(contaminado),
                    r.motivo.c_str(),int(encerrar));
        std::fflush(stdout);
        if(encerrar && !encerrar_por_sinal) canal->escrever("{\"etapa\":\"encerrado\",\"trocas\":"+std::to_string(trocas)+",\"contaminado\":"+
                                    (contaminado ? "true" : "false")+"}");
        return contaminado ? 1 : 0;
    } catch(const std::exception& e) {
        std::printf("RESULTADO resident failed with exception: %s\n",e.what());
        std::fflush(stdout);
        return 2;
    }
}
