// Pedidos de páginas e prioridade de thread da leitura da tabela Engram no Linux.
//
// Responsabilidades:
// - avisar ao kernel que a vista da tabela é lida em posições aleatórias (o FILE_FLAG_RANDOM_ACCESS do Windows);
// - pedir faixas de páginas em lote (process_madvise) e, sem ele, uma a uma (madvise);
// - baixar a prioridade das threads leitoras (o THREAD_PRIORITY_BELOW_NORMAL do Windows).
// @package megakernel.native.gfx1151.engram
// @llmdoc Só POSIX/Linux e C++ padrão, sem HIP: tests/test_leitura_linux.py compila este arquivo sozinho na CPU.
#pragma once
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <vector>

namespace megakernel::engram {

/** Acréscimo de nice das threads leitoras, perto do THREAD_PRIORITY_BELOW_NORMAL do Windows. */
constexpr int NICE_LEITORAS=5;

/**
 * Avisa que a vista é lida em posições aleatórias.
 *
 * @param base início da vista (alinhado à página)
 * @param bytes tamanho da vista
 * @return bool true se o kernel aceitou; a recusa não muda os bytes lidos
 * @llmdoc Sem o aviso, cada falta de página lê também as vizinhas, e a tabela só precisa de 160 B por linha. O
 *   MADV_WILLNEED de pedir_paginas continua valendo: ele não depende da leitura antecipada da falta.
 */
inline bool avisar_acesso_aleatorio(void* base,size_t bytes) noexcept { return madvise(base,bytes,MADV_RANDOM)==0; }

/**
 * Baixa a prioridade da thread chamadora.
 *
 * @return bool true se o kernel aceitou
 * @llmdoc No Linux o nice é de cada thread, e PRIO_PROCESS com o tid muda só ela.
 */
inline bool baixar_prioridade_leitora() noexcept {
    const auto tid=static_cast<id_t>(::syscall(SYS_gettid));
    errno=0;
    const int atual=getpriority(PRIO_PROCESS,tid);
    if(atual==-1 && errno) return false;
    return setpriority(PRIO_PROCESS,tid,std::min(19,atual+NICE_LEITORAS))==0;
}

/** @return std::atomic<bool>& true enquanto o kernel não recusou o pedido em lote neste processo */
inline std::atomic<bool>& lote_de_paginas_aceito() noexcept {
    static std::atomic<bool> aceito{true};
    return aceito;
}

/**
 * Pede ao kernel as páginas das faixas, sem esperar por elas.
 *
 * @param faixas faixas alinhadas à página
 * @return void
 * @llmdoc process_madvise em lotes de até IOV_MAX = 1024 faixas. O kernel pode recusá-lo (falta de CAP_SYS_NICE, seccomp
 *   ou versão antiga), e a resposta não muda durante o processo: a primeira recusa fica guardada, e os pedidos seguintes
 *   vão direto ao madvise. Um lote aceito só em parte é repetido inteiro por madvise, o que é inofensivo.
 */
inline void pedir_paginas(const std::vector<struct iovec>& faixas) noexcept {
    size_t feitas=0;
#if defined(SYS_pidfd_open) && defined(SYS_process_madvise)
    if(lote_de_paginas_aceito().load(std::memory_order_relaxed)) {
        const int pfd=static_cast<int>(::syscall(SYS_pidfd_open,::getpid(),0u));
        if(pfd<0) {
            if(errno==ENOSYS || errno==EPERM) lote_de_paginas_aceito().store(false,std::memory_order_relaxed);
        } else {
            constexpr size_t LOTE_IOV=1024;
            while(feitas<faixas.size()) {
                const size_t n=std::min(LOTE_IOV,faixas.size()-feitas);
                size_t bytes=0;
                for(size_t i=0;i<n;++i) bytes+=faixas[feitas+i].iov_len;
                const long r=::syscall(SYS_process_madvise,pfd,faixas.data()+feitas,n,MADV_WILLNEED,0u);
                if(r<0 && (errno==ENOSYS || errno==EPERM || errno==EINVAL))
                    lote_de_paginas_aceito().store(false,std::memory_order_relaxed);
                if(r<0 || size_t(r)!=bytes) break;
                feitas+=n;
            }
            ::close(pfd);
        }
    }
#endif
    for(;feitas<faixas.size();++feitas) (void)madvise(faixas[feitas].iov_base,faixas[feitas].iov_len,MADV_WILLNEED);
}

}  // namespace megakernel::engram
#endif
