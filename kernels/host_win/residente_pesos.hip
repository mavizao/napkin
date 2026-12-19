/**
 * MOTOR-RESIDENTE (opção 1 da motor-residente-r1): processo residente dono dos pesos na GPU, que troca o motor
 * (mk395_motor.dll) entre capturas SEMRGP sem recarregar os 71,7 GB.
 *
 * Responsabilidades:
 * - carregar os pesos uma vez com o plano e o carregador de produção (leiaute_pesos.h, carregador_pesos.h r77): um
 *   hipMalloc por banco de peso na ordem do plano (a mesma sequência do mk_alocar sem arena do mk395_host), zeragem,
 *   carga dos arquivos de pesos; antes dos bancos, o berço (o persistente.hsaco
 *   e dois eventos, como o mk_criar do processo novo), liberado antes da primeira troca;
 * - atender o canal de controle (pipe nomeado \\.\pipe\<controle>, uma linha JSON por pedido e por resposta):
 *   `estado`, `motor` (uma troca) e `encerrar`;
 * - em cada troca: memória antes, pipes nomeados da entrada e da saída do protocolo e o arquivo de stderr da captura
 *   como descritores padrão do motor, o ciclo da DLL (rodar_motor_dll de troca_win32.h) e memória depois;
 * - recusar toda troca seguinte depois de um erro real (motor com código ≠ 0, falha do ciclo da DLL, DLL que não
 *   descarrega, erro HIP): o residente fica "contaminado" e só aceita `encerrar`;
 * - com manter_vivo=1, preservar os bancos entre sessões normais de controle, aceitando somente um cliente
 *   por vez no mesmo pipe. Fechar uma sessão não limpa contaminação nem equivale a encerrar o processo.
 *
 * Uso: residente_pesos.exe controle=<nome do pipe> pesos=<dir> hsaco=<persistente.hsaco> [cabecalhos=<dir>] [config=<config.json>]
 *   hsaco= (RESIDENTE-r5, PLANO §6.5): o módulo do motor, carregado com dois eventos antes dos bancos (berço, a
 *   sequência do mk_criar do processo novo) e liberado antes da primeira troca; a troca usa o hsaco que vier no argv.
 *                          [contexto=32768] [lote=1] [m=4] [rastrear_hip=0|1] [fio_motor=novo|principal] [manter_vivo=0|1]
 *                          [gdn_mxfp4=0..6] [mxfp4_delta_e8m0=0|1|nao|sim]
 *   fio_motor=principal (braço (b) da rodada discriminante, PLANO §6.4): o motor roda na thread principal do
 *   residente em vez de numa std::thread nova por troca.
 *   rastrear_hip=1 (só rodada de diagnóstico): cada troca troca a IAT do motor pelos invólucros de rastreio_hip.h e a
 *   resposta `fim` leva os recursos HIP que o motor criou e não liberou ("rastreio").
 *
 * @package megakernel.host_win
 * @llmdoc Compilado pela receita versionada (scripts/receita_build_395.sh compilar … --residente), do mesmo commit e
 *   com o mesmo SDK da DLL do motor, com o argv da receita HOST de produção. O residente prende as DLLs de
 *   DLL_PRESAS (xrt_coreutil e o hiprtc do SDK da compilação, NOME_DLL_HIPRTC; LoadLibrary sem FreeLibrary) para não
 *   serem descarregadas e recarregadas a cada troca; o amdhip64 já é importado pelo próprio residente. O contexto e os BOs da NPU são do motor e morrem com ele.
 *   Pesos: só os bancos de classe peso (o serve não aloca outros). Estado, KV, nível quente do Engram, arenas,
 *   streams, eventos, grafos e módulos são do motor e nascem e morrem em cada troca. O residente nunca escreve nem lê
 *   os bancos depois da carga. Saída: linhas chave=valor no stdout (o chamador grava em residente.log).
 */
#include "troca_win32.h"
#include "memoria_processo.h"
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
#include "rastreio_hip.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"

using namespace megakernel::host_win;

namespace {

/** Prazo para o cliente abrir os dois pipes da troca depois da resposta `conectar`. */
constexpr DWORD PRAZO_CONEXAO_MS=60000;
static_assert(HIP_VERSION_MAJOR>=0 && HIP_VERSION_MAJOR<100 && HIP_VERSION_MINOR>=0 && HIP_VERSION_MINOR<100,
              "o nome da DLL do hiprtc usa dois dígitos para a versão maior e dois para a menor do HIP");
/** Nome da DLL do hiprtc do SDK com que se compila: hiprtc + versão maior e menor do HIP com dois dígitos cada
 *  (hip/hip_version.h; HIP 7.16 do ROCm 10.1.0 dá hiprtc0716.dll, HIP 7.17 do 10.2.0 dá hiprtc0717.dll). É o mesmo
 *  nome que o hiprtc.lib desse SDK grava na tabela de importações da mk395_motor.dll. */
constexpr wchar_t NOME_DLL_HIPRTC[]={L'h',L'i',L'p',L'r',L't',L'c',
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MAJOR/10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MAJOR%10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MINOR/10),
                                     static_cast<wchar_t>(L'0'+HIP_VERSION_MINOR%10),
                                     L'.',L'd',L'l',L'l',L'\0'};
/** DLLs de terceiros importadas pelo motor e não pelo residente, presas no processo para não serem descarregadas e
 *  recarregadas a cada troca. O hiprtc preso é o do SDK desta compilação. Nada no residente nem na troca confere que
 *  o motor importa esse mesmo hiprtc: o motor o importa estaticamente, então, se o nome que ele importa não puder ser
 *  achado na busca de DLLs, a carga dele falha no próprio carregador do Windows (LoadLibraryExW de troca_win32.h);
 *  se um hiprtc de outra versão estiver acessível, ele carrega ao lado do preso. A garantia de que os dois batem vem
 *  de compilar residente e motor pela receita com o mesmo SDK. */
constexpr const wchar_t* DLL_PRESAS[]={L"xrt_coreutil.dll",NOME_DLL_HIPRTC};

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
    std::string hsaco;  ///< persistente.hsaco do berço (módulo carregado antes dos bancos, PLANO §6.5)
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
    bool mxfp4_delta_e8m0=false;  ///< comprime in-place os bancos MoE E8M0 em Delta-E8M0 e libera os brutos (-2,88 GiB VRAM)
};

/**
 * Lê as opções.
 *
 * @param argc número de argumentos
 * @param argv argumentos chave=valor
 * @return OpcoesResidente opções
 * @throws std::runtime_error: argumento sem '=', chave desconhecida ou repetida, controle, pesos ou hsaco ausentes,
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
        if(p==std::string::npos || !p) throw std::runtime_error("argumento sem chave=valor: "+a);
        const std::string k=a.substr(0,p),v=a.substr(p+1);
        if(std::find(vistas.begin(),vistas.end(),k)!=vistas.end()) throw std::runtime_error("opção repetida: "+k);
        vistas.push_back(k);
        if(k=="controle") o.controle=v; else if(k=="pesos") o.pesos=v; else if(k=="cabecalhos") o.cabecalhos=v;
        else if(k=="hsaco") o.hsaco=v;
        else if(k=="config") o.config=v; else if(k=="contexto") o.contexto=uint32_t(std::stoul(v));
        else if(k=="lote") o.lote=uint32_t(std::stoul(v)); else if(k=="m") o.m=uint32_t(std::stoul(v));
        else if(k=="rastrear_hip") {
            if(v!="0" && v!="1") throw std::runtime_error("rastrear_hip= aceita 0 ou 1: "+v);
            o.rastrear_hip=v=="1";
        }
        else if(k=="manter_vivo") {
            if(v!="0" && v!="1") throw std::runtime_error("manter_vivo= aceita 0 ou 1: "+v);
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
            if(v!="novo" && v!="principal") throw std::runtime_error("fio_motor= aceita novo ou principal: "+v);
            o.fio_novo=v=="novo";
        }
        else throw std::runtime_error("opção desconhecida: "+k);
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
                "MK395_DELTA_E8M0=1 no ambiente exige mxfp4_delta_e8m0=1|0 explícito no argv do residente antes da carga");
        }
    }
    if(o.controle.empty() || o.pesos.empty() || o.hsaco.empty())
        throw std::runtime_error("controle=, pesos= e hsaco= são obrigatórios");
    if(o.cabecalhos.empty()) o.cabecalhos=o.pesos;
    if(o.config.empty()) o.config=(std::filesystem::path(o.pesos)/"config.json").string();
    return o;
}

/** Estado do residente: plano, bancos e contas das trocas. */
struct Residente {
    OpcoesResidente o;
    Plano plano;
    std::vector<BancoResidente> bancos;  ///< bancos de peso na ordem do plano (hipMalloc do residente)
    uint32_t trocas=0;
    bool contaminado=false;
    std::string motivo;
    LUID luid{};             ///< adaptador do dispositivo HIP 0 (medidas DXCore/D3DKMT)
    MemoriaProcesso pronto;  ///< memória quando o residente ficou pronto (antes da primeira troca)
    hipModule_t berco_modulo=nullptr;                 ///< persistente.hsaco carregado antes dos bancos (PLANO §6.5)
    hipEvent_t berco_eventos[2]={nullptr,nullptr};    ///< os dois eventos que o mk_criar cria depois do módulo
    /**
     * Libera o berço: os dois eventos e o módulo carregados antes dos bancos.
     *
     * @return void
     * @throws std::runtime_error: hipEventDestroy ou hipModuleUnload recusado
     * @llmdoc Chamado depois da carga, antes de o residente ficar pronto: o mk_criar do motor
     *   encontra a mesma memória livre (e no cache do runtime) que o mk_criar do processo novo usa antes dos bancos.
     *   Idempotente.
     */
    void liberar_berco() {
        for(auto& e:berco_eventos) if(e) { HIPR(hipEventDestroy(e));e=nullptr; }
        if(berco_modulo) { HIPR(hipModuleUnload(berco_modulo));berco_modulo=nullptr; }
    }
    /**
     * Marca o residente como contaminado (só aceita `encerrar` daqui em diante).
     *
     * @param m motivo
     * @return void
     * @llmdoc Guarda o primeiro motivo.
     */
    void contaminar(const std::string& m) { if(!contaminado) { contaminado=true;motivo=m; } }
    /**
     * Libera o berço e os bancos.
     *
     * @return void
     * @llmdoc Chamado no encerramento normal e pelo destrutor; idempotente.
     */
    void liberar() {
        for(auto& e:berco_eventos) if(e) { (void)hipEventDestroy(e);e=nullptr; }
        if(berco_modulo) { (void)hipModuleUnload(berco_modulo);berco_modulo=nullptr; }
        for(auto& b:bancos) if(b.endereco) { (void)hipFree(reinterpret_cast<void*>(b.endereco));b.endereco=0; }
    }
    /** @return void @llmdoc Libera o que ainda estiver alocado. */
    ~Residente() { liberar(); }
};

/**
 * Carga única: berço, plano, alocação, zeragem, carga, compressão opcional Delta-E8M0 e liberação do berço.
 *
 * @param r residente (opções preenchidas)
 * @return void
 * @throws std::runtime_error: falha HIP, hsaco ilegível, shard de pesos ausente, truncado ou ilegível, erro de roundtrip
 *   Delta-E8M0 ou ausência de redução líquida de bytes em banco MoE comprimido
 * @llmdoc A linha `carga` sai no formato da do mk395_host, para a mesma leitura. A carga lê os arquivos de pesos e
 *   não relê nem confere o que subiu: shard que falta ou não se lê é erro. Sem `mxfp4_delta_e8m0`, a ordem das alocações
 *   de GPU reproduz a do processo novo (PLANO §6.5): módulo e dois eventos do mk_criar, os bancos de peso e os
 *   temporários da carga; com `mxfp4_delta_e8m0=1`, os `3 * CAMADAS` bancos MoE `E8M0` são comprimidos na GPU após a
 *   carga, trocam de dono para novos buffers compactos estritamente menores (`bytes_alinhados256 < b.bytes`) e liberam
 *   os buffers brutos por `hipFree` (abrindo mão da ordem exata do PLANO §6.5 em troca de ~2,88 GiB reais de VRAM livre).
 *   O berço sai antes do canal abrir.
 */
void carregar(Residente& r) {
    const auto t0=std::chrono::steady_clock::now();
    HIPR(hipSetDevice(0));
    hipDeviceProp_t prop{};HIPR(hipGetDeviceProperties(&prop,0));
    size_t livre0=0,total=0;HIPR(hipMemGetInfo(&livre0,&total));
    std::printf("dispositivo=%s arch=%s memoria_livre=%.2fGiB total=%.2fGiB\n",prop.name,prop.gcnArchName,
                livre0/1073741824.0,total/1073741824.0);
    {   // Berço (PLANO §6.5): no processo novo o mk_criar carrega o persistente.hsaco (hipModuleLoadDataEx sem opções)
        // e cria dois eventos antes de qualquer banco; aqui a mesma sequência, liberada antes da primeira troca.
        std::ifstream f(r.o.hsaco,std::ios::binary);
        const std::vector<char> codigo((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
        if(!f.good() && !f.eof()) throw std::runtime_error("leitura do hsaco do berço: "+r.o.hsaco);
        if(codigo.empty()) throw std::runtime_error("hsaco do berço vazio ou ausente: "+r.o.hsaco);
        HIPR(hipModuleLoadDataEx(&r.berco_modulo,codigo.data(),0,nullptr,nullptr));
        hipFunction_t persistente=nullptr;
        HIPR(hipModuleGetFunction(&persistente,r.berco_modulo,"persistente"));
        for(auto& e:r.berco_eventos) HIPR(hipEventCreate(&e));
        std::printf("berco hsaco=%s bytes=%zu modulo e 2 eventos carregados antes dos bancos\n",r.o.hsaco.c_str(),codigo.size());
    }
    const json::Valor cfg=ler_config(r.o.config);
    r.plano=montar_plano(r.o.cabecalhos,cfg,r.o.contexto,r.o.lote,r.o.m,r.o.gdn_mxfp4);
    const auto indices=indices_bancos_peso(r.plano);
    std::printf("plano bancos=%zu bancos_peso=%zu tensores_gpu=%zu gdn_mxfp4=%d\n",r.plano.bancos.size(),indices.size(),
                r.plano.tensores.size(),int(r.o.gdn_mxfp4));
    const auto a0=std::chrono::steady_clock::now();
    uint64_t bytes=0;
    for(const uint32_t i:indices) {  // mk_alocar sem arena: um hipMalloc por banco, na ordem do plano
        auto& b=r.plano.bancos[i];
        void* p=nullptr;
        HIPR(hipMalloc(&p,size_t(b.bytes)));
        r.bancos.push_back({reinterpret_cast<uint64_t>(p),b.bytes});
        b.endereco=reinterpret_cast<uint64_t>(p);bytes+=b.bytes;
    }
    const auto a1=std::chrono::steady_clock::now();
    for(const auto& b:r.bancos) HIPR(hipMemset(reinterpret_cast<void*>(b.endereco),0,size_t(b.bytes)));
    HIPR(hipDeviceSynchronize());
    const auto a2=std::chrono::steady_clock::now();
    std::printf("bancos alocados=%zu bytes=%llu (%.2f GiB) alocacao=%.0fms zerar=%.0fms\n",r.bancos.size(),
                (unsigned long long)bytes,bytes/1073741824.0,std::chrono::duration<double,std::milli>(a1-a0).count(),
                std::chrono::duration<double,std::milli>(a2-a1).count());
    const auto c=carregar_pesos(r.plano,r.o.pesos);
    std::printf("carga shards=%llu tensores=%llu (int8=%llu mxfp4=%llu mxfp4_densa=%llu bruto=%llu) ausentes=%llu sem_banco=%llu lidos=%.3fGB "
                "gpu=%.3fGB tempo=%.1fs (%.2f GB/s lidos)\n",(unsigned long long)c.shards,(unsigned long long)c.tensores,
                (unsigned long long)c.int8,(unsigned long long)c.mxfp4,(unsigned long long)c.mxfp4_densa,(unsigned long long)c.bruto,
                (unsigned long long)c.tensores_ausentes,(unsigned long long)c.tensores_sem_banco,c.bytes_lidos/1e9,
                c.bytes_gpu/1e9,c.segundos,c.segundos>0 ? c.bytes_lidos/1e9/c.segundos : 0.0);
    if(c.tensores_ausentes) throw std::runtime_error("carga: "+std::to_string(c.tensores_ausentes)+
                                                     " tensores em shards ausentes ou truncados em "+r.o.pesos);
    if(r.o.mxfp4_delta_e8m0) {
        constexpr uint64_t BYTES_BRUTOS_MOE =
            uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
            (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);
        constexpr uint32_t NUM_SB_MOE_ESPERADO =
            mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE));
        size_t qtd_moe=0u;
        uint64_t bruto_moe=0u,comp_moe=0u,aloc_moe=0u;
        for(size_t pos=0;pos<indices.size();++pos) {
            auto& b=r.plano.bancos[indices[pos]];
            if(b.classe!="peso" || b.dtype!="E8M0" || b.camada<0 || b.camada>=int(dimensoes_modelo::CAMADAS)) continue;
            auto comp=mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<NUM_SB_MOE_ESPERADO>(
                reinterpret_cast<const uint8_t*>(b.endereco),uint32_t(b.bytes),b.nome);
            if(comp.bytes_alinhados256>=b.bytes) {
                (void)hipFree(comp.ptr_dev);
                throw std::runtime_error("delta_e8m0_residente: banco MoE sem redução líquida de bytes ("+
                                         std::to_string(comp.bytes_alinhados256)+" >= "+std::to_string(b.bytes)+
                                         "): "+b.nome);
            }
            void* const bruto_antigo=reinterpret_cast<void*>(b.endereco);
            const uint64_t novo_end=reinterpret_cast<uint64_t>(comp.ptr_dev);
            r.bancos[pos]={novo_end,comp.bytes_alinhados256};
            b.endereco=novo_end;
            b.bytes_delta_e8m0=comp.bytes_comp;
            HIPR(hipFree(bruto_antigo));
            bytes-=b.bytes;
            bytes+=comp.bytes_alinhados256;
            bruto_moe+=b.bytes;
            comp_moe+=comp.bytes_comp;
            aloc_moe+=comp.bytes_alinhados256;
            ++qtd_moe;
        }
        std::printf("RESULTADO delta_e8m0_residente bancos=%zu bruto_bytes=%llu comp_bytes=%llu alocado_bytes=%llu "
                    "vram_liberada_gib=%.3f erros_roundtrip=0\n",
                    qtd_moe,(unsigned long long)bruto_moe,(unsigned long long)comp_moe,(unsigned long long)aloc_moe,
                    (double(bruto_moe)-double(aloc_moe))/1073741824.0);
    }
    std::printf("RESULTADO carga bancos_peso=%zu bancos_bytes=%llu tempo_total=%.1fs\n",r.bancos.size(),
                (unsigned long long)bytes,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
    std::fflush(stdout);
    r.liberar_berco();
    std::printf("RESULTADO berco liberado (modulo e eventos) antes da primeira troca\n");
    std::fflush(stdout);
}

/**
 * Uma troca do motor (pedido `motor`): pipes, ciclo da DLL e memória.
 *
 * @param r residente
 * @param pedido {"comando":"motor","dll":…,"argv":[exe,hsaco,chave=valor…],"erros":<stderr da captura>,"rotulo":…}
 * @param canal canal de controle (respostas `recusa`, `conectar` e `fim`)
 * @return void
 * @throws std::runtime_error: falha de preparação (pipes, arquivo, conexão) ou de SetStdHandle; quem chama
 *   responde `erro` e contamina o residente
 * @llmdoc O arquivo de stderr já existe (o medidor o cria, como no processo novo) e é aberto para escrita com
 *   compartilhamento de leitura e escrita. argv[0] do pedido vira o caminho da DLL. Erro real (falha do ciclo da DLL,
 *   motor com código ≠ 0, DLL que não descarrega, erro HIP) contamina o residente. A resposta `fim` leva a lista "memoria" com as medidas de memoria_processo.h em
 *   antes_troca, antes_carregar_dll, apos_motor (motor retornou, DLL carregada), apos_descarregar_dll e depois_troca;
 *   o motor escreve as fronteiras internas (MEMORIA_TROCA) no stderr da captura. O juiz faz as diferenças. Com
 *   rastrear_hip=1, "rastreio" leva os recursos HIP criados pelo motor e vivos quando ele retornou (senão null).
 */
void atender_motor(Residente& r,const json::Valor& pedido,CanalControle& canal) {
    const uint32_t troca=++r.trocas;
    const auto recusar=[&](const std::string& motivo,const std::string& extra) {
        canal.escrever("{\"etapa\":\"recusa\",\"troca\":"+std::to_string(troca)+",\"motivo\":"+texto_JSON(motivo)+extra+"}");
    };
    if(r.contaminado) { recusar("residente contaminado: "+r.motivo,""); return; }
    const std::string dll=pedido["dll"].str(),erros=pedido["erros"].str(),rotulo=pedido["rotulo"].str();
    const auto& lista=pedido["argv"];
    if(lista.tipo!=json::Valor::Tipo::LISTA || lista.lista.size()<2) { r.contaminar("pedido sem argv");recusar(r.motivo,""); return; }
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
            recusar("residente carregado com mxfp4_delta_e8m0=1 exige motor serve_lote com mxfp4_delta_e8m0=sim","");
            return;
        }
    }
    std::printf("TROCA %u inicio rotulo=%s dll=%s argumentos=%zu\n",troca,rotulo.c_str(),dll.c_str(),argumentos.size());
    std::fflush(stdout);
    std::string memoria="["+memoria_JSON("antes_troca",medir_memoria_processo(r.luid));
    const auto medir=[&](const char* etapa) { memoria+=","+memoria_JSON(etapa,medir_memoria_processo(r.luid)); };
    const std::wstring base=L"\\\\.\\pipe\\mk395-residente-"+std::to_wstring(GetCurrentProcessId())+L"-"+std::to_wstring(troca);
    PipeTroca entrada(base+L"-entrada",PIPE_ACCESS_INBOUND),saida(base+L"-saida",PIPE_ACCESS_OUTBOUND);
    HANDLE arquivo=CreateFileW(largo(erros).c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL,nullptr);
    if(arquivo==INVALID_HANDLE_VALUE) falha_win32("CreateFileW(stderr da troca "+erros+")");
    const std::unique_ptr<void,decltype(&CloseHandle)> arquivo_dono(arquivo,&CloseHandle);
    LARGE_INTEGER tamanho{};
    if(!GetFileSizeEx(arquivo,&tamanho) || tamanho.QuadPart!=0) throw std::runtime_error("stderr da troca não está vazio: "+erros);
    canal.escrever("{\"etapa\":\"conectar\",\"troca\":"+std::to_string(troca)+",\"entrada\":"+texto_JSON(entrada.nome())+
                   ",\"saida\":"+texto_JSON(saida.nome())+"}");
    entrada.conectar(PRAZO_CONEXAO_MS);
    saida.conectar(PRAZO_CONEXAO_MS);
    std::vector<char*> argv;
    for(auto& a:argumentos) argv.push_back(a.data());
    argv.push_back(nullptr);
    const HANDLE copias[3]={duplicar(entrada.handle()),duplicar(saida.handle()),duplicar(arquivo)};
    const InterfaceMotor i{uint32_t(r.bancos.size()),r.bancos.data(),int32_t(argumentos.size()),argv.data(),0,0,0};
    uint32_t entradas_IAT=0;
    const auto carregado=[&](HMODULE motor) {
        if(!r.o.rastrear_hip) return;
        entradas_IAT=rastreio_hip::instalar(motor);
        if(!entradas_IAT) throw std::runtime_error("rastreio HIP: nenhuma entrada da IAT do motor trocada");
    };
    const ResultadoDLL d=rodar_motor_dll(largo(dll),copias,i,r.o.fio_novo,medir,carregado);
    const std::string rastreio=r.o.rastrear_hip && d.executou ? rastreio_hip::relatorio_JSON(entradas_IAT) : "null";
    const hipError_t sincronizacao=hipDeviceSynchronize();
    if(sincronizacao!=hipSuccess) {  // sem medir com o dispositivo em erro
        r.contaminar(std::string("erro HIP depois da troca: ")+hipGetErrorString(sincronizacao));
        canal.escrever("{\"etapa\":\"fim\",\"troca\":"+std::to_string(troca)+",\"rotulo\":"+texto_JSON(rotulo)+
                       ",\"codigo\":"+std::to_string(d.codigo)+",\"falha\":"+texto_JSON(d.falha)+
                       ",\"contaminado\":true,\"motivo\":"+texto_JSON(r.motivo)+"}");
        return;
    }
    medir("depois_troca");
    memoria+="]";
    if(!d.falha.empty()) r.contaminar("troca "+std::to_string(troca)+": "+d.falha);
    if(!d.executou && d.falha.empty()) r.contaminar("troca "+std::to_string(troca)+" sem execução do motor");
    if(d.codigo!=0) r.contaminar("motor da troca "+std::to_string(troca)+" terminou com código "+std::to_string(d.codigo));
    if(!d.descarregado) r.contaminar("DLL do motor continua carregada depois do FreeLibrary");
    char numeros[400];
    std::snprintf(numeros,sizeof numeros,"\"codigo\":%d,\"executou\":%s,\"descarregado\":%s,\"s_carregar_dll\":%.3f,"
                  "\"s_motor\":%.3f,\"s_descarregar_dll\":%.3f",
                  d.codigo,d.executou ? "true" : "false",d.descarregado ? "true" : "false",d.s_carregar,d.s_motor,
                  d.s_descarregar);
    canal.escrever("{\"etapa\":\"fim\",\"troca\":"+std::to_string(troca)+",\"rotulo\":"+texto_JSON(rotulo)+","+numeros+
                   ",\"memoria\":"+memoria+",\"pronto\":"+memoria_JSON("pronto",r.pronto)+
                   ",\"rastreio\":"+rastreio+
                   ",\"falha\":"+texto_JSON(d.falha)+",\"contaminado\":"+(r.contaminado ? "true" : "false")+
                   ",\"motivo\":"+texto_JSON(r.motivo)+"}");
}

/**
 * Resposta do pedido `estado`.
 *
 * @param r residente
 * @return std::string linha JSON
 * @llmdoc Trocas, regime (manter_vivo, fio_motor, rastrear_hip, gdn_mxfp4, mtp_moe_mxfp4, mxfp4_delta_e8m0),
 *   contaminação e a memória de quando o residente ficou pronto.
 */
std::string estado_JSON(const Residente& r) {
    return "{\"etapa\":\"estado\",\"trocas\":"+std::to_string(r.trocas)+",\"manter_vivo\":"+(r.o.manter_vivo ? "true" : "false")+",\"fio_motor\":"+(r.o.fio_novo ? "\"novo\"" : "\"principal\"")+",\"rastrear_hip\":"+
           (r.o.rastrear_hip ? "true" : "false")+",\"gdn_mxfp4\":"+(r.o.gdn_mxfp4 ? "true" : "false")+",\"gdn_mxfp4_modo\":"+std::to_string(r.o.gdn_mxfp4)+",\"mtp_moe_mxfp4\":"+(r.plano.mtp_moe_mxfp4 ? "true" : "false")+",\"mxfp4_delta_e8m0\":"+(r.o.mxfp4_delta_e8m0 ? "true" : "false")+",\"contaminado\":"+(r.contaminado ? "true" : "false")+",\"pronto\":"+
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
        std::printf("residente inicio pid=%lu controle=%s pesos=%s cabecalhos=%s gdn_mxfp4=%d mxfp4_delta_e8m0=%d\n",GetCurrentProcessId(),
                    o.controle.c_str(),o.pesos.c_str(),o.cabecalhos.c_str(),int(o.gdn_mxfp4),int(o.mxfp4_delta_e8m0));
        std::fflush(stdout);
        for(const wchar_t* presa:DLL_PRESAS)
            if(!LoadLibraryW(presa)) falha_win32("LoadLibraryW("+estreito(presa)+") para prender a DLL entre trocas");
        carregar(r);
        auto canal=std::make_unique<CanalControle>(o.controle);
        r.luid=luid_do_dispositivo();
        r.pronto=medir_memoria_processo(r.luid);
        std::printf("RESIDENTE pronto controle=\\\\.\\pipe\\%s gdn_mxfp4=%d mtp_moe_mxfp4=%d mxfp4_delta_e8m0=%d %s\n",o.controle.c_str(),
                    int(o.gdn_mxfp4),int(r.plano.mtp_moe_mxfp4),int(o.mxfp4_delta_e8m0),memoria_linha("pronto",r.pronto).c_str());
        std::fflush(stdout);
        bool encerrar=false;
        try {
            do {
                canal->aceitar();
                for(std::string linha;!encerrar && canal->ler_linha(linha);) {
                    std::printf("controle <- %s\n",linha.c_str());std::fflush(stdout);
                    try {
                        const json::Valor pedido=json::analisar(linha);
                        const std::string comando=pedido["comando"].str();
                        if(comando=="estado") canal->escrever(estado_JSON(r));
                        else if(comando=="motor") atender_motor(r,pedido,*canal);
                        else if(comando=="encerrar") encerrar=true;
                        else throw std::runtime_error("comando desconhecido: "+comando);
                    } catch(const std::exception& e) {
                        r.contaminar(std::string("pedido falhou: ")+e.what());
                        canal->escrever("{\"etapa\":\"erro\",\"motivo\":"+texto_JSON(e.what())+"}");
                    }
                }
                if(o.manter_vivo && !encerrar) {
                    if(r.contaminado) {
                        std::printf("RESIDENTE retido contaminado sem nova sessao motivo=%s\n",r.motivo.c_str());
                        std::fflush(stdout);
                        Sleep(INFINITE);
                    }
                    canal.reset();
                    canal=std::make_unique<CanalControle>(o.controle);
                    std::printf("RESIDENTE sessao limpa encerrada pesos mantidos trocas=%u\n",r.trocas);
                    std::fflush(stdout);
                }
            } while(o.manter_vivo && !encerrar);
        } catch(const std::exception& e) {
            if(o.manter_vivo) {
                r.contaminar(std::string("controle interrompido: ")+e.what());
                std::printf("RESIDENTE retido controle interrompido sem nova sessao motivo=%s\n",r.motivo.c_str());
                std::fflush(stdout);
                Sleep(INFINITE);
            }
            throw;
        }
        const uint32_t trocas=r.trocas;
        const bool contaminado=r.contaminado;
        r.liberar();
        std::printf("RESIDENTE encerrado trocas=%u contaminado=%d motivo=%s pedido_encerrar=%d\n",trocas,int(contaminado),
                    r.motivo.c_str(),int(encerrar));
        std::fflush(stdout);
        if(encerrar) canal->escrever("{\"etapa\":\"encerrado\",\"trocas\":"+std::to_string(trocas)+",\"contaminado\":"+
                                    (contaminado ? "true" : "false")+"}");
        return contaminado ? 1 : 0;
    } catch(const std::exception& e) {
        std::printf("RESULTADO residente falhou excecao: %s\n",e.what());
        std::fflush(stdout);
        return 2;
    }
}
