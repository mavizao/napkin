/**
 * VISAO-PREFILL (POSIX/Linux): definição de `ler_secao_pixels` (`secao_pixels.h`) sobre memória compartilhada POSIX.
 *
 * Responsabilidades:
 * - validar o nome da seção (ASCII sem path traversal), abrir o objeto `/dev/shm/<nome>` via `shm_open(O_RDONLY)`,
 *   conferir o tamanho real via `fstat()`, mapear só para leitura (`mmap(PROT_READ, MAP_SHARED)`), copiar os pixels
 *   BF16 e desmapear/fechar em qualquer saída via guarda RAII `VistaSecaoPixels`.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por `mk395_host.cpp` só na passada de host fora do Windows. Contrato simétrico ao de
 *   `secao_pixels_win32.h`: o servidor Python cria `SharedMemory(name="mk395-visao-<pid>-<n>")` em `/dev/shm`, grava
 *   os `pixel_values` BF16 alinhados a 64 B e mantém o objeto até o motor confirmar a leitura na linha `imagem`.
 */
#pragma once
#if defined(_WIN32)
#error "secao_pixels_posix.h: POSIX/Linux only"
#endif

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pwd.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "secao_pixels.h"

namespace megakernel::host_win {

/**
 * Pasta de runtime do NAPKIN, onde o servidor escreve as seções de pixels: `NAPKIN_RUNTIME_DIR` ou `<home>/.napkin-run`.
 * @return std::string caminho, ou vazio sem home
 * @llmdoc A regra de `diretorio_runtime_posix` (o servidor cria e valida a pasta; aqui só se lê). Fora de `/dev/shm`,
 *   que o `RemoveIPC=yes` do systemd-logind esvazia quando a última sessão do usuário fecha.
 */
inline std::string pasta_runtime_pixels() {
    if(const char* d=std::getenv("NAPKIN_RUNTIME_DIR"); d && d[0]) return d;
    const passwd* pw=::getpwuid(::geteuid());
    return pw && pw->pw_dir ? std::string(pw->pw_dir)+"/.napkin-run" : std::string();
}

/** Descritor e mapeamento POSIX fechados automaticamente no destrutor em qualquer saída. */
class VistaSecaoPixels {
    int fd_=-1;
    void* vista_=MAP_FAILED;
    size_t tamanho_=0;
public:
    VistaSecaoPixels()=default;
    VistaSecaoPixels(const VistaSecaoPixels&)=delete;
    VistaSecaoPixels& operator=(const VistaSecaoPixels&)=delete;
    /** @return void @llmdoc Desmapeia e fecha o descritor sem lançar exceções. */
    ~VistaSecaoPixels() {
        if(vista_!=MAP_FAILED && tamanho_>0) ::munmap(vista_,tamanho_);
        if(fd_>=0) ::close(fd_);
    }
    /**
     * Abre a memória compartilhada POSIX só para leitura e mapeia o objeto inteiro.
     *
     * @param nome_shm nome POSIX começando com '/' (ex.: `/mk395-visao-123-1`)
     * @param nome_orig nome original para mensagens de erro
     * @return void
     * @throws std::runtime_error: objeto ausente, vazio ou mmap recusado
     * @llmdoc Usa O_RDONLY|O_CLOEXEC; o chamador confere `deslocamento + bytes <= tamanho()`.
     */
    void abrir(const std::string& nome_shm,const std::string& nome_orig) {
        // a seção vem da pasta de runtime; /dev/shm fica para o servidor que ainda a publica ali
        const std::string pasta=pasta_runtime_pixels();
        fd_=pasta.empty() ? -1 : ::open((pasta+nome_shm).c_str(),O_RDONLY|O_CLOEXEC);
        if(fd_<0) fd_=::shm_open(nome_shm.c_str(),O_RDONLY|O_CLOEXEC,0);
        if(fd_<0) {
            const int e=errno;
            throw std::runtime_error("pixel section missing: "+nome_orig+" (errno "+std::to_string(e)+")");
        }
        struct stat st{};
        if(::fstat(fd_,&st)!=0 || st.st_size<=0) {
            const int e=errno;
            throw std::runtime_error("invalid size in pixel section "+nome_orig+" (errno "+std::to_string(e)+")");
        }
        tamanho_=size_t(st.st_size);
        vista_=::mmap(nullptr,tamanho_,PROT_READ,MAP_SHARED,fd_,0);
        if(vista_==MAP_FAILED) {
            const int e=errno;
            throw std::runtime_error("pixel section mmap refused: "+nome_orig+" (errno "+std::to_string(e)+")");
        }
    }
    /** @return const char* ponteiro para o início da vista mapeada */
    const char* dados() const noexcept { return static_cast<const char*>(vista_); }
    /** @return size_t tamanho total do objeto em bytes */
    size_t tamanho() const noexcept { return tamanho_; }
};

/**
 * @copydoc ler_secao_pixels
 * @llmdoc Aceita nome ASCII sem barras internas nem `..` (adiciona `/` inicial exigido por `shm_open` quando ausente).
 *   Valida `deslocamento + bytes <= tamanho()` sem risco de overflow antes da cópia.
 */
inline std::vector<uint16_t> ler_secao_pixels(const std::string& nome,uint64_t deslocamento,uint64_t bytes) {
    if(nome.empty() || bytes==0 || bytes%2)
        throw std::runtime_error("pixel section with an empty name or an odd size");
    std::string limpo=nome;
    if(!limpo.empty() && limpo.front()=='/') limpo.erase(limpo.begin());
    if(limpo.empty() || limpo.find('/')!=std::string::npos || limpo.find('\\')!=std::string::npos ||
       limpo.find("..")!=std::string::npos)
        throw std::runtime_error("invalid POSIX pixel section name: "+nome);
    for(const char c:limpo)
        if(static_cast<unsigned char>(c)>127 || static_cast<unsigned char>(c)<0x20)
            throw std::runtime_error("pixel section name outside printable ASCII");
    VistaSecaoPixels vista;
    vista.abrir("/"+limpo,nome);
    const uint64_t tam=uint64_t(vista.tamanho());
    if(deslocamento>tam || bytes>tam-deslocamento)
        throw std::runtime_error("image outside pixel section "+nome);
    std::vector<uint16_t> valores(size_t(bytes/2));
    std::memcpy(valores.data(),vista.dados()+deslocamento,size_t(bytes));
    return valores;
}

}  // namespace megakernel::host_win
