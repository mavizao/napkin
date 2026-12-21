/**
 * MOTOR-RESIDENTE (POSIX/Linux): mecânica de troca do motor sem HIP (canal de controle em AF_UNIX, sockets da troca,
 * repasse de descritores por InterfaceMotor e ciclo dlopen -> mk395_motor_executar -> dlclose).
 *
 * Responsabilidades:
 * - prover utilitários POSIX com falha explícita (errno) e serialização JSON compatível com troca_win32.h;
 * - abrir o canal de controle (socket AF_UNIX SOCK_STREAM local no diretório de runtime do usuário com modo 0700/0600)
 *   e os sockets da troca (entrada e saída do protocolo) com conexão por prazo via poll();
 * - executar o ciclo da biblioteca compartilhada do motor (`libnapkin-engine.so`): garantir que não está carregada
 *   (RTLD_NOLOAD), carregar com dlopen(RTLD_NOW | RTLD_LOCAL), resolver mk395_motor_executar, repassar cópias dos
 *   descritores (entrada, saída, erros) via InterfaceMotor sem alterar stdin/stdout/stderr do residente, descarregar
 *   com dlclose e conferir a descarga efetiva via RTLD_NOLOAD.
 *
 * @package megakernel.host_win
 * @llmdoc Equivalente POSIX de troca_win32.h para o porte Linux nativo (Fase 1A). Ao contrário do Windows (onde cada
 *   DLL tem CRT estática isolada), no Linux a libc é compartilhada entre o residente e o `.so`: por isso os
 *   descritores da troca seguem explicitamente nos campos `entrada`, `saida` e `erros` de `InterfaceMotor` sem tocar
 *   nos descritores padrão 0, 1 e 2 do residente.
 */
#pragma once
#if defined(_WIN32)
#error "troca_posix.h: POSIX/Linux only"
#endif

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pwd.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include "interface_motor.h"

namespace megakernel::host_win {

/**
 * Falha explícita de chamada POSIX.
 *
 * @param onde texto da chamada
 * @return nunca retorna
 * @throws std::runtime_error: sempre, com errno e strerror
 * @llmdoc Lê errno imediatamente antes de qualquer outra chamada.
 */
[[noreturn]] inline void falha_posix(const std::string& onde) {
    const int e=errno;
    throw std::runtime_error(onde+": errno="+std::to_string(e)+" ("+std::strerror(e)+")");
}

/**
 * Texto como literal JSON (com as aspas), para as respostas do canal de controle.
 *
 * @param s texto UTF-8
 * @return std::string literal JSON
 * @llmdoc Escapa aspas, barra invertida e caracteres de controle (\u00XX); idêntico ao de troca_win32.h.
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

/**
 * Garante que `caminho` é um diretório real (não symlink) pertencente ao `euid` atual, com modo `0700`.
 *
 * @param caminho diretório alvo
 * @return void
 * @throws std::runtime_error: symlink, dono diferente do euid atual ou falha de criação/chmod
 * @llmdoc Impede sequestro de diretório `/tmp/napkin-<uid>` pré-criado por outro usuário ou via symlink.
 */
inline void garantir_diretorio_seguro_posix(const std::filesystem::path& caminho) {
    const uid_t eu=::geteuid();
    struct stat st{};
    if(::lstat(caminho.c_str(),&st)!=0) {
        if(errno!=ENOENT) falha_posix("lstat("+caminho.string()+")");
        if(::mkdir(caminho.c_str(),0700)!=0 && errno!=EEXIST) falha_posix("mkdir("+caminho.string()+")");
        if(::lstat(caminho.c_str(),&st)!=0) falha_posix("lstat("+caminho.string()+")");
    }
    if(S_ISLNK(st.st_mode) || !S_ISDIR(st.st_mode))
        throw std::runtime_error("invalid runtime directory (symlink or not a directory): "+caminho.string());
    if(st.st_uid!=eu)
        throw std::runtime_error("runtime directory belongs to another UID: "+caminho.string());
    if(::chmod(caminho.c_str(),0700)!=0) falha_posix("chmod("+caminho.string()+")");
}

/**
 * Diretório canônico de runtime do usuário para sockets e travas locais do residente.
 *
 * @return std::filesystem::path diretório garantidamente seguro (modo 0700, dono == euid, sem symlink)
 * @throws std::runtime_error: home indisponível/longo sem `NAPKIN_RUNTIME_DIR`, symlink, dono alheio ou erro de SO
 * @llmdoc Persistente fora de `/tmp`, `/var/tmp`, `/dev/shm` e `/run/user` (imune a `systemd-tmpfiles` e
 *   `RemoveIPC=yes`), independente de `$HOME`/`$XDG_RUNTIME_DIR` e sem depender de `~/.cache`: usa
 *   `NAPKIN_RUNTIME_DIR` quando definido ou `<pw_dir>/.napkin-run` (<= 55 bytes em `sun_path`). Em contas de serviço
 *   sem diretório home válido, falha alto exigindo `NAPKIN_RUNTIME_DIR` persistente. Mesma regra exata de
 *   `napkin/plataforma.py`.
 */
inline std::filesystem::path diretorio_runtime_napkin() {
    if(const char* override_dir=std::getenv("NAPKIN_RUNTIME_DIR"); override_dir && override_dir[0]!='\0') {
        const std::filesystem::path p(override_dir);
        garantir_diretorio_seguro_posix(p);
        return p;
    }
    const uid_t eu=::geteuid();
    if(const passwd* pw=::getpwuid(eu); pw && pw->pw_dir && pw->pw_dir[0]=='/') {
        const std::filesystem::path base_home(pw->pw_dir);
        const std::filesystem::path p_run=base_home/".napkin-run";
        if(p_run.string().size()<=55) {
            struct stat st_home{};
            if(::lstat(base_home.c_str(),&st_home)==0 && !S_ISLNK(st_home.st_mode) && S_ISDIR(st_home.st_mode) && st_home.st_uid==eu) {
                garantir_diretorio_seguro_posix(p_run);
                return p_run;
            }
        }
    }
    throw std::runtime_error(
        "user home directory unavailable or too long for an AF_UNIX socket: "
        "set NAPKIN_RUNTIME_DIR to a persistent user directory");
}

/**
 * Resolve o caminho de um socket AF_UNIX a partir do nome lógico (ou caminho absoluto já informado).
 *
 * @param nome nome lógico do canal (ex.: `mk395-residente-123`) ou caminho absoluto `/.../canal.sock`
 * @return std::string caminho do socket válido para `sockaddr_un::sun_path`
 * @throws std::runtime_error: nome vazio, contendo `..` ou maior que o limite de `sun_path`
 * @llmdoc Aceita nome lógico sem barra (vira `<runtime>/<nome>.sock`) ou caminho absoluto já pronto.
 */
inline std::string caminho_socket_unix(const std::string& nome) {
    if(nome.empty()) throw std::runtime_error("empty socket name");
    std::string caminho;
    if(nome.front()=='/') {
        caminho=nome;
    } else {
        if(nome.find('/')!=std::string::npos || nome.find("..")!=std::string::npos)
            throw std::runtime_error("invalid socket name: "+nome);
        const std::string sufixo=(nome.size()>=5 && nome.substr(nome.size()-5)==".sock") ? nome : (nome+".sock");
        caminho=(diretorio_runtime_napkin()/sufixo).string();
    }
    if(caminho.size()>=sizeof(sockaddr_un::sun_path))
        throw std::runtime_error("socket path exceeds sun_path: "+caminho);
    return caminho;
}

/**
 * Cria, faz bind e coloca em listen um socket AF_UNIX SOCK_STREAM local (modo 0600), recusando sobrescrever um
 * servidor vivo no mesmo caminho (paridade com `FILE_FLAG_FIRST_PIPE_INSTANCE` do Windows).
 *
 * @param caminho caminho completo do socket no sistema de arquivos
 * @return int descritor servidor com FD_CLOEXEC
 * @throws std::runtime_error: servidor ativo já ouvindo o caminho ou erro em socket/bind/chmod/listen
 * @llmdoc Sonda `connect` não-bloqueante antes de remover eventual arquivo órfão; só faz `unlink` se órfão.
 */
inline int criar_socket_servidor(const std::string& caminho) {
    struct stat st{};
    if(::lstat(caminho.c_str(),&st)==0) {
        const int sonda=::socket(AF_UNIX,SOCK_STREAM|SOCK_NONBLOCK|SOCK_CLOEXEC,0);
        if(sonda>=0) {
            sockaddr_un addr_s{};
            addr_s.sun_family=AF_UNIX;
            std::strncpy(addr_s.sun_path,caminho.c_str(),sizeof(addr_s.sun_path)-1);
            const int rc=::connect(sonda,reinterpret_cast<const sockaddr*>(&addr_s),sizeof(addr_s));
            const int err=errno;
            ::close(sonda);
            if(rc==0 || err==EAGAIN || err==EINPROGRESS)
                throw std::runtime_error("socket already in use by another active process: "+caminho);
        }
        (void)::unlink(caminho.c_str());
    }
    int fd=::socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0);
    if(fd<0) falha_posix("socket(AF_UNIX)");
    sockaddr_un addr{};
    addr.sun_family=AF_UNIX;
    std::strncpy(addr.sun_path,caminho.c_str(),sizeof(addr.sun_path)-1);
    if(::bind(fd,reinterpret_cast<const sockaddr*>(&addr),sizeof(addr))!=0) {
        const int e=errno;
        ::close(fd);
        errno=e;
        falha_posix("bind("+caminho+")");
    }
    if(::chmod(caminho.c_str(),0600)!=0) {
        const int e=errno;
        ::close(fd);
        (void)::unlink(caminho.c_str());
        errno=e;
        falha_posix("chmod("+caminho+")");
    }
    if(::listen(fd,1)!=0) {
        const int e=errno;
        ::close(fd);
        (void)::unlink(caminho.c_str());
        errno=e;
        falha_posix("listen("+caminho+")");
    }
    return fd;
}

/** Canal de controle POSIX: socket AF_UNIX duplex, um cliente por vez, com trava exclusiva de instância e recusa
 * imediata (`ECONNREFUSED`) a segundo cliente enquanto uma sessão está ativa (paridade com Named Pipe Win32). */
class CanalControle {
public:
    /**
     * Adquire trava exclusiva `<caminho>.lock` e cria o socket de controle local.
     *
     * @param nome nome lógico do canal (ou caminho absoluto)
     * @throws std::runtime_error: outro residente vivo já detém o nome ou falha ao criar/bind/listen
     * @llmdoc A trava `flock` impede que um segundo residente roube o caminho mesmo enquanto o socket servidor está
     *   temporariamente fechado atendendo o cliente atual.
     */
    explicit CanalControle(const std::string& nome):caminho_(caminho_socket_unix(nome)),caminho_lock_(caminho_+".lock") {
        lock_fd_=::open(caminho_lock_.c_str(),O_CREAT|O_RDWR|O_CLOEXEC,0600);
        if(lock_fd_<0) falha_posix("open("+caminho_lock_+")");
        if(::flock(lock_fd_,LOCK_EX|LOCK_NB)!=0) {
            const int e=errno;
            ::close(lock_fd_);
            lock_fd_=-1;
            if(e==EWOULDBLOCK || e==EAGAIN)
                throw std::runtime_error("control channel already in use by another active resident: "+caminho_);
            errno=e;
            falha_posix("flock("+caminho_lock_+")");
        }
        try {
            servidor_=criar_socket_servidor(caminho_);
        } catch(...) {
            ::close(lock_fd_);
            lock_fd_=-1;
            throw;
        }
    }
    CanalControle(const CanalControle&)=delete;
    CanalControle& operator=(const CanalControle&)=delete;
    /** @return void @llmdoc Fecha cliente, servidor, remove o `.sock`, libera e remove o `.lock`. */
    ~CanalControle() {
        if(cliente_>=0) ::close(cliente_);
        if(servidor_>=0) ::close(servidor_);
        (void)::unlink(caminho_.c_str());
        if(lock_fd_>=0) {
            (void)::unlink(caminho_lock_.c_str());
            ::close(lock_fd_);
        }
    }
    /** @return std::string caminho real do socket AF_UNIX @llmdoc Útil para log e testes. */
    std::string caminho() const { return caminho_; }
    /**
     * Espera um cliente conectar no socket de controle e fecha `servidor_` imediatamente após `accept4`.
     *
     * @param sinal_parada ponteiro opcional para flag `sig_atomic_t` de encerramento por SIGTERM/SIGINT
     * @return bool true se aceitou cliente; false se interrompido por `sinal_parada`
     * @throws std::runtime_error: accept recusado
     * @llmdoc Fechar `servidor_` após aceitar garante que um segundo cliente receba `ECONNREFUSED` imediato (em vez
     *   de ficar preso na fila do `listen`), replicando exatamente o comportamento de instância única do Windows.
     */
    bool aceitar(const volatile sig_atomic_t* sinal_parada=nullptr) {
        if(cliente_>=0) { ::close(cliente_);cliente_=-1; }
        pendente_.clear();
        if(servidor_<0) servidor_=criar_socket_servidor(caminho_);
        for(;;) {
            if(sinal_parada && *sinal_parada) return false;
            const int c=::accept4(servidor_,nullptr,nullptr,SOCK_CLOEXEC);
            if(c>=0) {
                cliente_=c;
                ::close(servidor_);
                servidor_=-1;
                return true;
            }
            if(errno==EINTR) {
                if(sinal_parada && *sinal_parada) return false;
                continue;
            }
            falha_posix("accept4(controle "+caminho_+")");
        }
    }
    /**
     * Lê a próxima linha do cliente (sem '\n' nem '\r').
     *
     * @param linha recebe a linha lida
     * @param sinal_parada ponteiro opcional para flag de encerramento por SIGTERM/SIGINT
     * @return bool false quando o cliente fechou a conexão sem bytes pendentes ou `sinal_parada` foi ativado
     * @throws std::runtime_error: erro de leitura ou linha incompleta no EOF
     * @llmdoc Acumula sobras no buffer interno entre chamadas sucessivas.
     */
    bool ler_linha(std::string& linha,const volatile sig_atomic_t* sinal_parada=nullptr) {
        for(;;) {
            if(sinal_parada && *sinal_parada) return false;
            const auto p=pendente_.find('\n');
            if(p!=std::string::npos) {
                linha=pendente_.substr(0,p);pendente_.erase(0,p+1);
                if(!linha.empty() && linha.back()=='\r') linha.pop_back();
                return true;
            }
            char b[4096];
            const ssize_t n=::read(cliente_,b,sizeof b);
            if(n<0) {
                if(errno==EINTR) {
                    if(sinal_parada && *sinal_parada) return false;
                    continue;
                }
                falha_posix("read(controle)");
            }
            if(n==0) {
                if(!pendente_.empty()) throw std::runtime_error("control: unterminated line when the client closed");
                return false;
            }
            pendente_.append(b,size_t(n));
        }
    }
    /**
     * Escreve uma linha terminada em '\n' ao cliente e registra no stdout do residente.
     *
     * @param linha texto sem '\n'
     * @return void
     * @throws std::runtime_error: escrita recusada ou parcial irrecuperável
     * @llmdoc Usa MSG_NOSIGNAL para não derrubar o residente com SIGPIPE se o cliente desconectar.
     */
    void escrever(const std::string& linha) {
        const std::string s=linha+"\n";
        size_t enviado=0;
        while(enviado<s.size()) {
            const ssize_t n=::send(cliente_,s.data()+enviado,s.size()-enviado,MSG_NOSIGNAL);
            if(n<0) {
                if(errno==EINTR) continue;
                falha_posix("send(controle)");
            }
            if(n==0) throw std::runtime_error("send(controle): connection closed");
            enviado+=size_t(n);
        }
        std::printf("controle -> %s\n",linha.c_str());std::fflush(stdout);
    }
private:
    std::string caminho_;
    std::string caminho_lock_;
    int lock_fd_=-1;
    int servidor_=-1;
    int cliente_=-1;
    std::string pendente_;
};

/** Ponta servidora de um socket da troca (entrada ou saída do protocolo do motor). */
class PipeTroca {
public:
    /**
     * Cria o socket da troca.
     *
     * @param caminho caminho completo do socket AF_UNIX
     * @throws std::runtime_error: falha ao criar/bind/listen
     * @llmdoc O cliente abre via AF_UNIX após receber a resposta `conectar` com `nome()`.
     */
    explicit PipeTroca(const std::string& caminho):caminho_(caminho) {
        servidor_=criar_socket_servidor(caminho_);
    }
    PipeTroca(const PipeTroca&)=delete;
    PipeTroca& operator=(const PipeTroca&)=delete;
    /** @return void @llmdoc Fecha descritores e remove o arquivo de socket. */
    ~PipeTroca() {
        if(cliente_>=0) ::close(cliente_);
        if(servidor_>=0) ::close(servidor_);
        (void)::unlink(caminho_.c_str());
    }
    /** @return int descritor conectado ao cliente @llmdoc Só válido após `conectar()`. */
    int fd() const { return cliente_; }
    /** @return std::string caminho do socket @llmdoc Vai na resposta JSON `conectar`. */
    std::string nome() const { return caminho_; }
    /**
     * Espera o cliente conectar com prazo em milissegundos usando poll().
     *
     * @param prazo_ms prazo máximo em ms
     * @return void
     * @throws std::runtime_error: prazo esgotado ou erro em poll/accept4
     * @llmdoc Sem thread auxiliar: poll() com timeout monotônico real.
     */
    void conectar(uint32_t prazo_ms) {
        const auto limite=std::chrono::steady_clock::now()+std::chrono::milliseconds(prazo_ms);
        for(;;) {
            const auto agora=std::chrono::steady_clock::now();
            if(agora>=limite)
                throw std::runtime_error("client did not connect "+caminho_+" within "+std::to_string(prazo_ms)+" ms");
            const auto restante=std::chrono::duration_cast<std::chrono::milliseconds>(limite-agora).count();
            pollfd pfd{};
            pfd.fd=servidor_;
            pfd.events=POLLIN;
            const int r=::poll(&pfd,1,int(restante>0 ? restante : 1));
            if(r<0) {
                if(errno==EINTR) continue;
                falha_posix("poll("+caminho_+")");
            }
            if(r==0) continue;
            const int c=::accept4(servidor_,nullptr,nullptr,SOCK_CLOEXEC);
            if(c>=0) {
                cliente_=c;
                // Socket ponto-a-ponto único: fecha o servidor e remove o arquivo .sock imediatamente após aceitar,
                // garantindo zero arquivos órfãos em caso de término brusco durante a troca.
                ::close(servidor_);
                servidor_=-1;
                (void)::unlink(caminho_.c_str());
                return;
            }
            if(errno==EINTR) continue;
            falha_posix("accept4("+caminho_+")");
        }
    }
private:
    std::string caminho_;
    int servidor_=-1;
    int cliente_=-1;
};

/**
 * Cópia de um descritor de arquivo POSIX no próprio processo (com FD_CLOEXEC).
 *
 * @param fd descritor original
 * @return int cópia independente (dona: quem a recebe)
 * @throws std::runtime_error: fcntl(F_DUPFD_CLOEXEC) recusado
 * @llmdoc As cópias são redirecionadas para 0, 1 e 2 durante a execução do motor e restauradas por PadraoSalvoPosix.
 */
inline int duplicar(int fd) {
    const int c=::fcntl(fd,F_DUPFD_CLOEXEC,0);
    if(c<0) falha_posix("fcntl(F_DUPFD_CLOEXEC)");
    return c;
}

/**
 * Redireciona os descritores padrão 0, 1 e 2 para a troca durante a execução do motor `.so` e restaura os originais
 * do residente no destrutor.
 *
 * @llmdoc Como o residente fica bloqueado em `join()` durante `mk395_motor_executar`, nenhum código do residente
 *   escreve em stdout/stderr nesse intervalo. No retorno (normal ou por exceção), descarrega `stdout`/`stderr`,
 *   limpa o estado de EOF de `stdin` e restaura os descritores originais antes de qualquer log ou resposta do residente.
 */
class PadraoSalvoPosix {
public:
    /**
     * Salva os fds 0, 1 e 2 atuais e substitui-os pelas cópias da troca (fechando `copias`).
     *
     * @param copias fds [entrada, saida, erros] duplicados para esta troca
     * @throws std::runtime_error: dup ou dup2 recusado (restaura o que já foi alterado)
     * @llmdoc Assume a posse de `copias` e as fecha após `dup2` (ou em erro).
     */
    explicit PadraoSalvoPosix(const int copias[3]) {
        std::fflush(stdout);
        std::fflush(stderr);
        try {
            for(int k=0;k<3;++k) salvos_[k]=duplicar(k);
            for(int k=0;k<3;++k) {
                if(::dup2(copias[k],k)<0) falha_posix("dup2(troca->std "+std::to_string(k)+")");
            }
            for(int k=0;k<3;++k) if(copias[k]>=0) ::close(copias[k]);
            ativo_=true;
            std::clearerr(stdin);
            std::cin.clear();
            std::cout.clear();
            std::cerr.clear();
        } catch(...) {
            for(int k=0;k<3;++k) if(copias[k]>=0) ::close(copias[k]);
            restaurar();
            throw;
        }
    }
    PadraoSalvoPosix(const PadraoSalvoPosix&)=delete;
    PadraoSalvoPosix& operator=(const PadraoSalvoPosix&)=delete;
    /** @return void @llmdoc Restaura os fds originais do residente sem lançar. */
    ~PadraoSalvoPosix() { restaurar(); }
private:
    void restaurar() noexcept {
        if(ativo_) {
            std::fflush(stdout);
            std::fflush(stderr);
            std::clearerr(stdin);
            std::cin.clear();
            std::cout.clear();
            std::cerr.clear();
        }
        for(int k=0;k<3;++k) {
            if(salvos_[k]>=0) {
                (void)::dup2(salvos_[k],k);
                ::close(salvos_[k]);
                salvos_[k]=-1;
            }
        }
        ativo_=false;
    }
    int salvos_[3]={-1,-1,-1};
    bool ativo_=false;
};

/** Resultado do ciclo de uma biblioteca compartilhada de motor (`.so`). */
struct ResultadoDLL {
    int codigo=-1;            ///< código do mk395_motor_executar (-1 = não rodou)
    bool executou=false;      ///< o motor foi chamado
    bool descarregado=true;   ///< a biblioteca não está mais no processo depois do dlclose (RTLD_NOLOAD == nullptr)
    std::string falha;        ///< vazio = carga, símbolo e descarga em ordem
    double s_carregar=0,s_motor=0,s_descarregar=0;
};

/**
 * Um ciclo completo do motor `.so` no Linux: dlopen(RTLD_NOW|RTLD_LOCAL), dlsym, redirecionamento RAII de 0/1/2,
 * execução em thread dedicada e dlclose com conferência RTLD_NOLOAD.
 *
 * @param biblioteca caminho da biblioteca `.so` do motor
 * @param copias três cópias de fd (entrada, saída e arquivo de stderr da troca); transferidas aqui
 * @param i interface da troca (campos entrada/saida/erros recebem 0, 1, 2 no POSIX)
 * @param fio_novo true para rodar numa std::thread nova; false para rodar na thread atual
 * @param marcar callback chamado em `antes_carregar_dll`, `apos_motor` e `apos_descarregar_dll`
 * @param carregado callback opcional chamado com o handle `void*` retornado por `dlopen` antes da execução
 * @return ResultadoDLL códigos, tempos e estado de descarga efetiva
 * @throws exceções de `marcar`; falhas de carga/símbolo/descarga voltam em `ResultadoDLL::falha`
 * @llmdoc `PadraoSalvoPosix` mantém `0, 1, 2` redirecionados apenas durante a chamada do motor e os restaura antes de
 *   `marcar("apos_motor")`. Confere `dlopen(..., RTLD_NOLOAD)` após `dlclose` para detectar retenção indevida.
 */
inline ResultadoDLL rodar_motor_dll(const std::string& biblioteca,const int copias[3],InterfaceMotor i,
                                    bool fio_novo,const std::function<void(const char*)>& marcar,
                                    const std::function<void(void*)>& carregado) {
    ResultadoDLL r;
    const auto fechar_copias=[&] { for(int k=0;k<3;++k) if(copias[k]>=0) ::close(copias[k]); };
    if(void* ja=::dlopen(biblioteca.c_str(),RTLD_LAZY|RTLD_NOLOAD)) {
        ::dlclose(ja);
        fechar_copias();
        r.falha="engine already loaded in the process";
        return r;
    }
    marcar("antes_carregar_dll");
    const auto t0=std::chrono::steady_clock::now();
    void* motor=::dlopen(biblioteca.c_str(),RTLD_NOW|RTLD_LOCAL);
    const auto t1=std::chrono::steady_clock::now();
    r.s_carregar=std::chrono::duration<double>(t1-t0).count();
    if(!motor) {
        const char* err=::dlerror();
        fechar_copias();
        r.falha=std::string("dlopen failed: ")+(err ? err : "unknown error");
        return r;
    }
    using Executar=int (*)(const InterfaceMotor*);
    ::dlerror();
    const auto executar=reinterpret_cast<Executar>(::dlsym(motor,SIMBOLO_EXECUTAR_MOTOR));
    const char* err_sim=::dlerror();
    if(!executar || err_sim) {
        fechar_copias();
        (void)::dlclose(motor);
        r.falha=std::string("dlsym(")+SIMBOLO_EXECUTAR_MOTOR+") failed: "+(err_sim ? err_sim : "missing symbol");
        return r;
    }
    i.entrada=0;
    i.saida=1;
    i.erros=2;
    try {
        if(carregado) carregado(motor);
        const PadraoSalvoPosix padrao(copias);
        const auto m0=std::chrono::steady_clock::now();
        if(fio_novo) {
            std::thread t([&] { r.codigo=executar(&i); });
            t.join();
        } else {
            r.codigo=executar(&i);
        }
        const auto m1=std::chrono::steady_clock::now();
        r.s_motor=std::chrono::duration<double>(m1-m0).count();
        r.executou=true;
    } catch(const std::exception& e) {
        r.falha=std::string("before/during engine execution: ")+e.what();
    }
    marcar("apos_motor");
    const auto d0=std::chrono::steady_clock::now();
    const int rc_close=::dlclose(motor);
    const auto d1=std::chrono::steady_clock::now();
    r.s_descarregar=std::chrono::duration<double>(d1-d0).count();
    if(rc_close!=0 && r.falha.empty()) {
        const char* err_close=::dlerror();
        r.falha=std::string("dlclose failed: ")+(err_close ? err_close : "unknown error");
    }
    if(void* ainda=::dlopen(biblioteca.c_str(),RTLD_LAZY|RTLD_NOLOAD)) {
        ::dlclose(ainda);
        r.descarregado=false;
    }
    marcar("apos_descarregar_dll");
    return r;
}

}  // namespace megakernel::host_win
