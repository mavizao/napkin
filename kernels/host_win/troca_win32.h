// MOTOR-RESIDENTE: mecânica Win32 da troca do motor, sem HIP (canal de controle, pipes da troca, descritores
// padrão e o ciclo LoadLibrary → mk395_motor_executar → FreeLibrary).
// Responsabilidades:
//   1. utilitários Win32 com falha explícita (GetLastError) e conversão UTF-8 ⇄ UTF-16;
//   2. canal de controle (pipe nomeado duplex, uma linha por mensagem) e as pontas servidoras síncronas dos pipes de
//      entrada e saída do protocolo de uma troca, com conexão por prazo;
//   3. rodar_motor_dll: põe as cópias dos HANDLE da troca como descritores padrão do processo, carrega a DLL, acha o
//      símbolo do motor, roda o motor numa thread nova, descarrega a DLL e confere que ela saiu do processo.
// @package megakernel.host_win
// @llmdoc Usado pelo residente_pesos.hip e pelo lancador_motor.cpp. Nenhum teste desta árvore o exercita (não há
//   pasta testes/troca_crt). Só Windows.
#pragma once
#if !defined(_WIN32)
#error "troca_win32.h: Windows only"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include "interface_motor.h"

namespace megakernel::host_win {

/** Tamanho dos buffers dos pipes nomeados (o protocolo é de linhas curtas). */
constexpr DWORD BUFFER_PIPE=65536;

/**
 * Falha explícita de chamada Win32.
 *
 * @param onde texto da chamada
 * @return nunca retorna
 * @throws std::runtime_error: sempre, com o GetLastError
 * @llmdoc Lê o GetLastError na hora, antes de qualquer outra chamada.
 */
[[noreturn]] inline void falha_win32(const std::string& onde) {
    const DWORD e=GetLastError();
    throw std::runtime_error(onde+": GetLastError="+std::to_string(e));
}

/**
 * UTF-8 → UTF-16 para as APIs Win32.
 *
 * @param s texto UTF-8
 * @return std::wstring texto largo
 * @throws std::runtime_error: UTF-8 inválido
 * @llmdoc MB_ERR_INVALID_CHARS: byte inválido é erro, nunca '?'.
 */
inline std::wstring largo(const std::string& s) {
    if(s.empty()) return {};
    const int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0);
    if(n<=0) falha_win32("MultiByteToWideChar("+s+")");
    std::wstring w(size_t(n),L'\0');
    if(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),w.data(),n)!=n)
        falha_win32("MultiByteToWideChar("+s+")");
    return w;
}

/**
 * UTF-16 → UTF-8 para as respostas e os relatos.
 *
 * @param w texto largo
 * @return std::string texto UTF-8
 * @throws std::runtime_error: conversão recusada
 * @llmdoc Os nomes de pipe são ASCII; a conversão só existe para não misturar larguras.
 */
inline std::string estreito(const std::wstring& w) {
    if(w.empty()) return {};
    const int n=WideCharToMultiByte(CP_UTF8,0,w.data(),int(w.size()),nullptr,0,nullptr,nullptr);
    if(n<=0) falha_win32("WideCharToMultiByte");
    std::string s(size_t(n),'\0');
    if(WideCharToMultiByte(CP_UTF8,0,w.data(),int(w.size()),s.data(),n,nullptr,nullptr)!=n) falha_win32("WideCharToMultiByte");
    return s;
}

/**
 * Texto como literal JSON (com as aspas), para as respostas do canal de controle.
 *
 * @param s texto
 * @return std::string literal JSON
 * @llmdoc Escapa aspas, barra invertida (nomes de pipe e caminhos do Windows) e controles (\u00XX); o resto vai cru
 *   (UTF-8).
 */
inline std::string texto_JSON(const std::string& s) {
    std::string r="\"";
    for(const char c:s) {
        if(c=='"' || c=='\\') { r+='\\';r+=c; }
        else if(static_cast<unsigned char>(c)<0x20) { char b[8];std::snprintf(b,sizeof b,"\\u%04x",unsigned(c));r+=b; }
        else r+=c;
    }
    return r+"\"";
}

/** Canal de controle: pipe nomeado duplex, um cliente, linhas terminadas em '\n'. */
class CanalControle {
public:
    /**
     * Cria o pipe \\.\pipe\<nome>.
     *
     * @param nome nome do pipe (sem o prefixo)
     * @throws std::runtime_error: CreateNamedPipeW recusado (nome já em uso, por exemplo)
     * @llmdoc Uma instância só (FILE_FLAG_FIRST_PIPE_INSTANCE): outro residente com o mesmo nome é recusado.
     *   PIPE_REJECT_REMOTE_CLIENTS: só a própria máquina.
     */
    explicit CanalControle(const std::string& nome) {
        h_=CreateNamedPipeW(largo("\\\\.\\pipe\\"+nome).c_str(),PIPE_ACCESS_DUPLEX|FILE_FLAG_FIRST_PIPE_INSTANCE,
                            PIPE_TYPE_BYTE|PIPE_READMODE_BYTE|PIPE_WAIT|PIPE_REJECT_REMOTE_CLIENTS,1,BUFFER_PIPE,BUFFER_PIPE,
                            0,nullptr);
        if(h_==INVALID_HANDLE_VALUE) falha_win32("CreateNamedPipeW(controle "+nome+")");
    }
    CanalControle(const CanalControle&)=delete;
    CanalControle& operator=(const CanalControle&)=delete;
    /** @return void @llmdoc Fecha o pipe (o cliente vê o fim). */
    ~CanalControle() { CloseHandle(h_); }
    /**
     * Espera o cliente conectar.
     *
     * @return void
     * @throws std::runtime_error: ConnectNamedPipe recusado
     * @llmdoc Sem prazo: o residente só existe para o cliente que o lançou.
     */
    void aceitar() {
        if(!ConnectNamedPipe(h_,nullptr) && GetLastError()!=ERROR_PIPE_CONNECTED) falha_win32("ConnectNamedPipe(controle)");
    }
    /**
     * Próxima linha do cliente.
     *
     * @param linha recebe a linha sem '\n' nem '\r'
     * @return bool false quando o cliente fechou o pipe sem linha pendente
     * @throws std::runtime_error: ReadFile com erro diferente de ERROR_BROKEN_PIPE, ou linha incompleta no fim
     * @llmdoc Lê em blocos e guarda o excesso para a próxima chamada.
     */
    bool ler_linha(std::string& linha) {
        for(;;) {
            const auto p=pendente_.find('\n');
            if(p!=std::string::npos) {
                linha=pendente_.substr(0,p);pendente_.erase(0,p+1);
                if(!linha.empty() && linha.back()=='\r') linha.pop_back();
                return true;
            }
            char b[4096];DWORD n=0;
            if(!ReadFile(h_,b,sizeof b,&n,nullptr)) {
                if(GetLastError()==ERROR_BROKEN_PIPE) {
                    if(!pendente_.empty()) throw std::runtime_error("control: unterminated line when the client closed");
                    return false;
                }
                falha_win32("ReadFile(controle)");
            }
            pendente_.append(b,n);
        }
    }
    /**
     * Escreve uma linha e a repete no stdout do processo (registro).
     *
     * @param linha texto sem '\n'
     * @return void
     * @throws std::runtime_error: WriteFile recusado ou incompleto
     * @llmdoc Uma escrita só por linha (o pipe é de bytes; o cliente lê até '\n').
     */
    void escrever(const std::string& linha) {
        const std::string s=linha+"\n";
        DWORD n=0;
        if(!WriteFile(h_,s.data(),DWORD(s.size()),&n,nullptr) || n!=s.size()) falha_win32("WriteFile(controle)");
        std::printf("controle -> %s\n",linha.c_str());std::fflush(stdout);
    }
private:
    HANDLE h_=INVALID_HANDLE_VALUE;
    std::string pendente_;
};

/** Ponta servidora de um pipe da troca (síncrono: o motor lê e escreve nele pela CRT). */
class PipeTroca {
public:
    /**
     * Cria o pipe.
     *
     * @param nome nome completo (\\.\pipe\...)
     * @param direcao PIPE_ACCESS_INBOUND (o motor lê) ou PIPE_ACCESS_OUTBOUND (o motor escreve)
     * @throws std::runtime_error: CreateNamedPipeW recusado
     * @llmdoc Sem FILE_FLAG_OVERLAPPED: a CRT do motor faz ReadFile/WriteFile síncronos neste objeto.
     */
    PipeTroca(const std::wstring& nome,DWORD direcao):nome_(nome) {
        h_=CreateNamedPipeW(nome.c_str(),direcao|FILE_FLAG_FIRST_PIPE_INSTANCE,
                            PIPE_TYPE_BYTE|PIPE_READMODE_BYTE|PIPE_WAIT|PIPE_REJECT_REMOTE_CLIENTS,1,BUFFER_PIPE,BUFFER_PIPE,
                            0,nullptr);
        if(h_==INVALID_HANDLE_VALUE) falha_win32("CreateNamedPipeW("+estreito(nome)+")");
    }
    PipeTroca(const PipeTroca&)=delete;
    PipeTroca& operator=(const PipeTroca&)=delete;
    /** @return void @llmdoc Fecha a ponta original do residente (a cópia do motor é fechada pelo motor). */
    ~PipeTroca() { CloseHandle(h_); }
    /** @return HANDLE ponta servidora @llmdoc Dona: esta instância. */
    HANDLE handle() const { return h_; }
    /** @return std::string nome UTF-8 @llmdoc Vai na resposta `conectar`. */
    std::string nome() const { return estreito(nome_); }
    /**
     * Espera o cliente abrir o pipe, com prazo.
     *
     * @param prazo_ms prazo
     * @return void
     * @throws std::runtime_error: prazo esgotado ou ConnectNamedPipe recusado
     * @llmdoc ConnectNamedPipe síncrono numa thread auxiliar; no prazo, CancelSynchronousIo nela até ela sair (a
     *   repetição cobre o caso de o cancelamento chegar antes de a thread entrar na chamada).
     */
    void conectar(DWORD prazo_ms) {
        std::atomic<int> estado{0};
        DWORD erro=0;
        std::thread t([&] {
            if(ConnectNamedPipe(h_,nullptr) || GetLastError()==ERROR_PIPE_CONNECTED) estado=1;
            else { erro=GetLastError(); estado=2; }
        });
        const auto limite=std::chrono::steady_clock::now()+std::chrono::milliseconds(prazo_ms);
        while(!estado && std::chrono::steady_clock::now()<limite) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        while(!estado) { CancelSynchronousIo(t.native_handle()); std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
        t.join();
        if(estado!=1) throw std::runtime_error("client did not connect "+nome()+" (GetLastError="+std::to_string(erro)+")");
    }
private:
    std::wstring nome_;
    HANDLE h_=INVALID_HANDLE_VALUE;
};

/**
 * Cópia de um HANDLE no próprio processo, com o mesmo acesso.
 *
 * @param h original
 * @return HANDLE cópia (dona: quem a recebe)
 * @throws std::runtime_error: DuplicateHandle recusado
 * @llmdoc As cópias vão para a CRT do motor (SetStdHandle); o motor as fecha no fim do mk395_motor_executar.
 */
inline HANDLE duplicar(HANDLE h) {
    HANDLE c=nullptr;
    if(!DuplicateHandle(GetCurrentProcess(),h,GetCurrentProcess(),&c,0,FALSE,DUPLICATE_SAME_ACCESS)) falha_win32("DuplicateHandle");
    return c;
}

/** Restaura os três descritores padrão do processo ao sair do escopo. */
class PadraoSalvo {
public:
    /** @throws nada @llmdoc Guarda os HANDLE atuais de entrada, saída e erro padrão. */
    PadraoSalvo():o_{GetStdHandle(STD_INPUT_HANDLE),GetStdHandle(STD_OUTPUT_HANDLE),GetStdHandle(STD_ERROR_HANDLE)} {}
    PadraoSalvo(const PadraoSalvo&)=delete;
    PadraoSalvo& operator=(const PadraoSalvo&)=delete;
    /** @return void @llmdoc Devolve os originais (a CRT de quem chama nunca deixou de usá-los). */
    ~PadraoSalvo() { SetStdHandle(STD_INPUT_HANDLE,o_[0]);SetStdHandle(STD_OUTPUT_HANDLE,o_[1]);SetStdHandle(STD_ERROR_HANDLE,o_[2]); }
private:
    HANDLE o_[3];
};

/** Resultado do ciclo de uma DLL de motor. */
struct ResultadoDLL {
    int codigo=-1;            ///< código do mk395_motor_executar (-1 = não rodou)
    bool executou=false;      ///< o motor foi chamado
    bool descarregado=true;   ///< a DLL não está mais no processo depois do FreeLibrary
    std::string falha;        ///< vazio = carga, símbolo e descarga em ordem
    double s_carregar=0,s_motor=0,s_descarregar=0;
};

/**
 * Um ciclo completo do motor: descritores da troca, LoadLibrary, símbolo do motor, motor numa thread nova (ou na de
 * quem chama), FreeLibrary. Não confere versão nem fontes: residente e motor saem da mesma receita e do mesmo commit.
 *
 * @param dll caminho da DLL
 * @param copias cópias dos HANDLE de entrada, saída e erro da troca (passam a ser do motor quando ele carrega)
 * @param i interface da troca sem os HANDLE (preenchidos aqui com as cópias)
 * @param fio_novo true: o motor roda numa std::thread nova (padrão do residente); false: na thread de quem chama
 *   (braço (b) da rodada discriminante, PLANO §6.4)
 * @param marcar chamado nas fronteiras "antes_carregar_dll", "apos_motor" (motor retornou, DLL ainda carregada) e
 *   "apos_descarregar_dll" (só se a DLL carregou), para quem chama medir a memória em cada uma
 * @param carregado chamado com o módulo da DLL depois de achar o símbolo do motor e antes de ele rodar (o
 *   residente instala ali o rastreio HIP de diagnóstico; fora dele, função vazia)
 * @return ResultadoDLL códigos e tempos
 * @throws std::runtime_error: SetStdHandle recusado (as cópias são fechadas antes); exceções de `marcar`; exceção de
 *   `carregado` vira falha da troca (o motor não roda e a DLL é descarregada)
 * @llmdoc A DLL não pode estar carregada antes (senão os estáticos não recomeçam). As cópias viram descritores
 *   padrão do processo antes do LoadLibrary e os originais voltam no fim (PadraoSalvo). Se a DLL não carrega, a CRT
 *   dela nunca viu as cópias e elas são fechadas aqui; se carrega, são do motor (fechar_CRT_da_troca). A thread nova
 *   por troca faz cada motor começar como o fio principal de um processo novo. As medidas de `marcar` ficam fora
 *   dos tempos s_carregar/s_motor/s_descarregar.
 */
inline ResultadoDLL rodar_motor_dll(const std::wstring& dll,const HANDLE copias[3],InterfaceMotor i,
                                    bool fio_novo,const std::function<void(const char*)>& marcar,
                                    const std::function<void(HMODULE)>& carregado) {
    ResultadoDLL r;
    const auto fechar_copias=[&] { for(int k=0;k<3;++k) CloseHandle(copias[k]); };
    if(GetModuleHandleW(dll.c_str())) { fechar_copias();r.falha="engine already loaded in the process";return r; }
    marcar("antes_carregar_dll");
    const PadraoSalvo padrao;
    if(!SetStdHandle(STD_INPUT_HANDLE,copias[0]) || !SetStdHandle(STD_OUTPUT_HANDLE,copias[1]) ||
       !SetStdHandle(STD_ERROR_HANDLE,copias[2])) {
        const DWORD e=GetLastError();
        fechar_copias();
        throw std::runtime_error("SetStdHandle: GetLastError="+std::to_string(e));
    }
    const auto t0=std::chrono::steady_clock::now();
    HMODULE motor=LoadLibraryExW(dll.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
    const DWORD erro_carga=motor ? 0 : GetLastError();
    const auto t1=std::chrono::steady_clock::now();
    r.s_carregar=std::chrono::duration<double>(t1-t0).count();
    if(!motor) { fechar_copias();r.falha="LoadLibraryExW GetLastError="+std::to_string(erro_carga);return r; }
    using Executar=int(*)(const InterfaceMotor*);
    const auto executar=reinterpret_cast<Executar>(reinterpret_cast<void*>(GetProcAddress(motor,SIMBOLO_EXECUTAR_MOTOR)));
    if(!executar) r.falha=std::string("symbol ")+SIMBOLO_EXECUTAR_MOTOR+" missing in the engine DLL";
    else {
        try { carregado(motor); }
        catch(const std::exception& e) { r.falha=std::string("loaded engine preparation: ")+e.what(); }
    }
    if(r.falha.empty()) {
        i.entrada=uint64_t(reinterpret_cast<uintptr_t>(copias[0]));
        i.saida=uint64_t(reinterpret_cast<uintptr_t>(copias[1]));
        i.erros=uint64_t(reinterpret_cast<uintptr_t>(copias[2]));
        r.executou=true;
        if(fio_novo) {
            std::thread fio([&] { r.codigo=executar(&i); });
            fio.join();
        } else r.codigo=executar(&i);
    }
    r.s_motor=std::chrono::duration<double>(std::chrono::steady_clock::now()-t1).count();
    marcar("apos_motor");
    const auto t2=std::chrono::steady_clock::now();
    if(!FreeLibrary(motor)) r.falha+=(r.falha.empty() ? "" : "; ")+std::string("FreeLibrary GetLastError=")+std::to_string(GetLastError());
    r.descarregado=GetModuleHandleW(dll.c_str())==nullptr;
    r.s_descarregar=std::chrono::duration<double>(std::chrono::steady_clock::now()-t2).count();
    marcar("apos_descarregar_dll");
    return r;
}

}  // namespace megakernel::host_win
