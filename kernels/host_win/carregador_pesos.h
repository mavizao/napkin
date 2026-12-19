// PORTE-395 F6 / HOST-SERVE: carga do checkpoint cru (safetensors MXFP4-PLEFP8) nos bancos da GPU do host Windows.
// Responsabilidades:
//   1. carga: ler o cru em leituras grandes e alinhadas, sem o cache de páginas do SO (FILE_FLAG_NO_BUFFERING no
//      Windows), com LEITORES_CARGA threads em paralelo, uma por shard de cada vez, e subir para a GPU os bytes que
//      `transformar_tensor` (leiaute_pesos.h) produz nos leiautes fundidos dos contratos (in_proj qkv|z|b|a, entrada
//      QSA de 13952 linhas, down+inject e up permutado do HC, INT8 por canal da int8_canal/v2, vetores do contrato em
//      F32, MXFP4 ladrilhado).
// O plano (classificação, bancos e destinos) está em leiaute_pesos.h, sem HIP, para a prova de CPU.
// @package megakernel.host_win
// @llmdoc Só C++ padrão + HIP (+ Win32 no Windows): roda no Windows (checkpoint em C:\mk395\pesos, NTFS) e no Linux
//   (pread, com o cache do SO). Os destinos dos tensores são disjuntos (prova da frente motor-residente-r1), então a
//   ordem das subidas entre as threads não muda nenhum byte dos bancos. O pico de RAM do host é, por leitor, a maior
//   corrida lida (o maior tensor, embed/lm_head BF16, 1,27 GB) mais a saída da transformação. Toda divergência é
//   exceção; a falha de uma thread para as demais e é relançada depois do join.
#pragma once
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>
#include "leiaute_pesos.h"

namespace megakernel::host_win {

/** Threads leitoras da carga (cada uma lê, transforma e sobe um shard por vez): fila 8 no NVMe e metade dos 16
 *  núcleos do 395 no ladrilho MXFP4, que na carga serial roda numa thread só. */
constexpr uint32_t LEITORES_CARGA=8;
/** Alinhamento de deslocamento, tamanho e endereço exigido pela leitura sem cache (múltiplo do setor do NVMe). */
constexpr uint64_t ALINHAMENTO_LEITURA=4096;
/** Tamanho máximo de uma corrida de tensores vizinhos lida de uma vez (um tensor maior vira corrida própria). */
constexpr uint64_t JANELA_LEITURA=64ull<<20;
/** Maior vão entre dois tensores que ainda os junta na mesma corrida (o vão é lido e descartado). */
constexpr uint64_t VAO_MAXIMO_LEITURA=1ull<<20;
/** Maior pedido único ao SO (ReadFile recebe DWORD). */
constexpr uint64_t PEDIDO_MAXIMO_LEITURA=64ull<<20;

/** Resumo da carga. */
struct ResumoCarga {
    uint64_t shards=0, tensores=0, tensores_ausentes=0, tensores_sem_banco=0, bytes_lidos=0, bytes_gpu=0, int8=0, mxfp4=0, mxfp4_densa=0, bruto=0, f32=0;
    uint64_t bytes_disco=0, leituras=0;           // bytes e pedidos de leitura alinhados (inclui vãos e bordas)
    double segundos=0;
    double leitura_s=0, transformacao_s=0, subida_s=0;  // soma por thread (não somam a parede)
};

/** Buffer do host alinhado a ALINHAMENTO_LEITURA, que cresce até a maior corrida. */
class BufferAlinhado {
public:
    BufferAlinhado()=default;
    BufferAlinhado(const BufferAlinhado&)=delete;
    BufferAlinhado& operator=(const BufferAlinhado&)=delete;
    /** @return void @llmdoc Libera a área (VirtualFree no Windows, free no POSIX). */
    ~BufferAlinhado() { liberar(); }
    /**
     * Garante ao menos `bytes` de capacidade (o conteúdo anterior não é preservado).
     *
     * @param bytes capacidade pedida
     * @return uint8_t* início alinhado
     * @throws std::runtime_error: alocação recusada
     * @llmdoc Cresce em múltiplos de ALINHAMENTO_LEITURA; nunca encolhe.
     */
    uint8_t* garantir(uint64_t bytes) {
        if(bytes<=capacidade_) return dados_;
        liberar();
        const uint64_t n=(bytes+ALINHAMENTO_LEITURA-1)/ALINHAMENTO_LEITURA*ALINHAMENTO_LEITURA;
#if defined(_WIN32)
        dados_=static_cast<uint8_t*>(VirtualAlloc(nullptr,SIZE_T(n),MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE));
#else
        dados_=static_cast<uint8_t*>(std::aligned_alloc(size_t(ALINHAMENTO_LEITURA),size_t(n)));
#endif
        if(!dados_) throw std::runtime_error("buffer alinhado da carga recusado: "+std::to_string(n)+" B");
        capacidade_=n;
        return dados_;
    }
private:
    /** @return void @llmdoc Devolve a área atual, se houver. */
    void liberar() {
        if(!dados_) return;
#if defined(_WIN32)
        VirtualFree(dados_,0,MEM_RELEASE);
#else
        std::free(dados_);
#endif
        dados_=nullptr;capacidade_=0;
    }
    uint8_t* dados_=nullptr;
    uint64_t capacidade_=0;
};

/** Shard aberto para leitura alinhada sem cache de páginas (Windows) ou com pread (POSIX). */
class ShardSemCache {
public:
    /**
     * Abre o shard.
     *
     * @param caminho shard
     * @throws std::runtime_error: abertura recusada
     * @llmdoc Windows: CreateFileW com FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, então os 79 GB lidos não
     *   passam pelo standby e não expulsam as páginas do Engram mapeado; o NTFS exige deslocamento, tamanho e
     *   endereço múltiplos do setor (ALINHAMENTO_LEITURA cobre 512 e 4096).
     */
    explicit ShardSemCache(const std::filesystem::path& caminho) {
#if defined(_WIN32)
        arquivo_=CreateFileW(caminho.wstring().c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL|FILE_FLAG_NO_BUFFERING|FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
        if(arquivo_==INVALID_HANDLE_VALUE)
            throw std::runtime_error("shard ilegível: "+caminho.string()+" erro "+std::to_string(GetLastError()));
#else
        fd_=open(caminho.c_str(),O_RDONLY);
        if(fd_<0) throw std::runtime_error("shard ilegível: "+caminho.string());
#endif
        nome_=caminho.string();
    }
    ShardSemCache(const ShardSemCache&)=delete;
    ShardSemCache& operator=(const ShardSemCache&)=delete;
    /** @return void @llmdoc Fecha o descritor. */
    ~ShardSemCache() {
#if defined(_WIN32)
        if(arquivo_!=INVALID_HANDLE_VALUE) CloseHandle(arquivo_);
#else
        if(fd_>=0) close(fd_);
#endif
    }
    /**
     * Lê [desl, desl + bytes) do shard em `destino`, em pedidos de até PEDIDO_MAXIMO_LEITURA.
     *
     * @param desl deslocamento (múltiplo de ALINHAMENTO_LEITURA)
     * @param bytes tamanho pedido (múltiplo de ALINHAMENTO_LEITURA; pode passar do fim do arquivo)
     * @param destino área alinhada com ao menos `bytes`
     * @param pedidos soma os pedidos feitos ao SO
     * @return uint64_t bytes efetivamente lidos (menos que `bytes` só no fim do arquivo)
     * @throws std::runtime_error: falha de leitura do SO
     */
    uint64_t ler(uint64_t desl,uint64_t bytes,uint8_t* destino,uint64_t& pedidos) {
        uint64_t feitos=0;
        while(feitos<bytes) {
            const uint64_t n=std::min(PEDIDO_MAXIMO_LEITURA,bytes-feitos);
            uint64_t lidos=0;
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t pos=desl+feitos;
            ov.Offset=DWORD(pos & 0xFFFFFFFFull);ov.OffsetHigh=DWORD(pos>>32);
            DWORD r=0;
            if(!ReadFile(arquivo_,destino+feitos,DWORD(n),&r,&ov)) {
                const DWORD e=GetLastError();
                if(e!=ERROR_HANDLE_EOF) throw std::runtime_error("leitura do shard "+nome_+": erro "+std::to_string(e));
            }
            lidos=r;
#else
            const ssize_t r=pread(fd_,destino+feitos,size_t(n),off_t(desl+feitos));
            if(r<0 && errno==EINTR) continue;  // sinal (ex.: pausa SIGSTOP/SIGCONT): repete o mesmo pedido
            if(r<0) throw std::runtime_error("leitura do shard "+nome_+": errno "+std::to_string(errno));
            lidos=uint64_t(r);
#endif
            ++pedidos;
            feitos+=lidos;
            if(lidos<n) break;  // fim do arquivo
        }
        return feitos;
    }
private:
#if defined(_WIN32)
    HANDLE arquivo_=INVALID_HANDLE_VALUE;
#else
    int fd_=-1;
#endif
    std::string nome_;
};

/**
 * Carrega na GPU os tensores dos shards presentes em `pasta_pesos`, com as transformações do plano.
 *
 * @param p plano (bancos já alocados: Banco::endereco != 0)
 * @param pasta_pesos diretório dos shards completos (C:\mk395\pesos no Windows)
 * @return ResumoCarga
 * @throws std::runtime_error: shard truncado, destino fora do banco, escala E8M0 NaN ou > 240, peso não finito, falha HIP
 *   ou de leitura (a primeira falha na ordem dos shards)
 * @llmdoc LEITORES_CARGA threads tiram o próximo shard de um contador; em cada shard os tensores do plano vão em
 *   ordem de deslocamento, agrupados em corridas (vão <= VAO_MAXIMO_LEITURA, corrida <= JANELA_LEITURA ou um
 *   tensor só), cada corrida numa leitura alinhada sem cache; cada tensor é transformado pelo mesmo
 *   `transformar_tensor` da carga serial a partir dos mesmos bytes crus e sobe por hipMemcpy síncrono da própria
 *   thread. Os destinos são disjuntos, então os bancos saem byte a byte iguais aos da carga serial. Os bancos
 *   calculados (RoPE) sobem depois do join. Shards ausentes (ou só com o cabeçalho) ficam contados em
 *   tensores_ausentes, como antes. Imprime a linha `carga_paralela` com a decomposição por thread.
 */
inline ResumoCarga carregar_pesos(const Plano& p,const std::filesystem::path& pasta_pesos) {
    using Par=std::pair<TensorCru,Destino>;
    const auto t0=std::chrono::steady_clock::now();
    ResumoCarga r;
    std::map<std::string,std::vector<const Par*>> por_shard;
    for(const auto& x:p.tensores) por_shard[x.first.shard].push_back(&x);
    struct Trabalho { std::filesystem::path caminho; std::vector<const Par*> lista; };
    std::vector<Trabalho> trabalhos;
    for(auto& [shard,lista]:por_shard) {
        const auto caminho=pasta_pesos/shard;
        uint64_t fim=0;
        for(const auto* par:lista) fim=std::max(fim,par->first.inicio+par->first.bytes);
        if(!std::filesystem::exists(caminho) || std::filesystem::file_size(caminho)<fim) {  // ausente ou só o cabeçalho
            r.tensores_ausentes+=lista.size(); continue;
        }
        std::sort(lista.begin(),lista.end(),[](auto a,auto b){ return a->first.inicio<b->first.inicio; });
        trabalhos.push_back({caminho,lista});
    }
    r.shards=trabalhos.size();
    const uint32_t nthreads=uint32_t(std::min<size_t>(LEITORES_CARGA,std::max<size_t>(1,trabalhos.size())));
    std::vector<ResumoCarga> parciais(nthreads);
    std::vector<std::exception_ptr> falhas(trabalhos.size());
    std::atomic<size_t> proximo{0};
    std::atomic<bool> parar{false};
    auto segundos=[](auto a,auto b) { return std::chrono::duration<double>(b-a).count(); };
    auto leitor=[&](uint32_t t) {
        ResumoCarga& q=parciais[t];
        BufferAlinhado buffer;
        AreaTransformacao area;
        if(hipSetDevice(0)!=hipSuccess) { parar=true; return; }  // o device da carga é o 0 (sem falha: o join relança abaixo)
        auto subir=[&](uint32_t b,uint64_t desl,const void* dados,uint64_t n) {
            const auto& bb=p.bancos[b];
            if(!bb.endereco || desl+n>bb.bytes) throw std::runtime_error("destino fora do banco: "+bb.nome);
            const auto s0=std::chrono::steady_clock::now();
            const hipError_t e=hipMemcpy(reinterpret_cast<void*>(bb.endereco+desl),dados,size_t(n),hipMemcpyHostToDevice);
            q.subida_s+=segundos(s0,std::chrono::steady_clock::now());
            if(e!=hipSuccess) throw std::runtime_error(std::string("hipMemcpy da carga: ")+hipGetErrorString(e));
            q.bytes_gpu+=n;
        };
        for(size_t i=proximo++;i<trabalhos.size() && !parar;i=proximo++) {
            try {
                const auto& lista=trabalhos[i].lista;
                ShardSemCache shard(trabalhos[i].caminho);
                for(size_t a=0;a<lista.size() && !parar;) {
                    // Corrida [a, z): tensores vizinhos com vão pequeno, até a janela (ou um tensor só, se maior).
                    const uint64_t ini=lista[a]->first.inicio;
                    uint64_t fim=ini+lista[a]->first.bytes;
                    size_t z=a+1;
                    while(z<lista.size()) {
                        const auto& y=lista[z]->first;
                        if(y.inicio<fim || y.inicio-fim>VAO_MAXIMO_LEITURA || y.inicio+y.bytes-ini>JANELA_LEITURA) break;
                        fim=y.inicio+y.bytes;++z;
                    }
                    const uint64_t base=ini/ALINHAMENTO_LEITURA*ALINHAMENTO_LEITURA;
                    const uint64_t n=(fim-base+ALINHAMENTO_LEITURA-1)/ALINHAMENTO_LEITURA*ALINHAMENTO_LEITURA;
                    uint8_t* dados=buffer.garantir(n);
                    const auto l0=std::chrono::steady_clock::now();
                    const uint64_t lidos=shard.ler(base,n,dados,q.leituras);
                    const auto l1=std::chrono::steady_clock::now();
                    q.leitura_s+=segundos(l0,l1);
                    q.bytes_disco+=lidos;
                    if(lidos<fim-base) throw std::runtime_error("shard truncado em "+lista[z-1]->first.nome);
                    const double subida_antes=q.subida_s;
                    for(size_t k=a;k<z;++k) {
                        const auto& x=lista[k]->first;const auto& d=lista[k]->second;
                        const bool tem_escala=d.t==Transformacao::INT8_CANAL || d.t==Transformacao::MXFP4_DENSA_BF16;
                        if(!p.bancos[d.banco].endereco || (tem_escala && !p.bancos[d.banco_escala].endereco)) {
                            ++q.tensores_sem_banco; continue; }  // banco fora do modo pedido (bancos=estado)
                        q.bytes_lidos+=x.bytes;
                        transformar_tensor(x,d,dados+(x.inicio-base),area,subir);
                        switch(d.t) {
                            case Transformacao::BRUTO: ++q.bruto;break;
                            case Transformacao::BF16_F32: ++q.f32;break;
                            case Transformacao::INT8_CANAL: ++q.int8;break;
                            case Transformacao::MXFP4_DENSA_BF16: ++q.mxfp4_densa;break;
                            default: ++q.mxfp4;break;
                        }
                        ++q.tensores;
                    }
                    q.transformacao_s+=segundos(l1,std::chrono::steady_clock::now())-(q.subida_s-subida_antes);
                    a=z;
                }
            } catch(...) {
                falhas[i]=std::current_exception();
                parar=true;
            }
        }
    };
    std::vector<std::thread> threads;
    for(uint32_t t=0;t<nthreads;++t) threads.emplace_back(leitor,t);
    for(auto& t:threads) t.join();
    for(const auto& f:falhas) if(f) std::rethrow_exception(f);
    if(parar) throw std::runtime_error("carga: hipSetDevice(0) recusado numa thread leitora");
    for(const auto& q:parciais) {
        r.tensores+=q.tensores;r.tensores_sem_banco+=q.tensores_sem_banco;r.bytes_lidos+=q.bytes_lidos;r.bytes_gpu+=q.bytes_gpu;
        r.int8+=q.int8;r.mxfp4+=q.mxfp4;r.mxfp4_densa+=q.mxfp4_densa;r.bruto+=q.bruto;r.f32+=q.f32;
        r.bytes_disco+=q.bytes_disco;r.leituras+=q.leituras;
        r.leitura_s+=q.leitura_s;r.transformacao_s+=q.transformacao_s;r.subida_s+=q.subida_s;
    }
    for(const auto& [b,v]:p.calculados) if(p.bancos[b].endereco) {
        const auto& bb=p.bancos[b];
        if(v.size()*4>bb.bytes) throw std::runtime_error("destino fora do banco: "+bb.nome);
        const hipError_t e=hipMemcpy(reinterpret_cast<void*>(bb.endereco),v.data(),v.size()*4,hipMemcpyHostToDevice);
        if(e!=hipSuccess) throw std::runtime_error(std::string("hipMemcpy da carga: ")+hipGetErrorString(e));
        r.bytes_gpu+=v.size()*4;
    }
    r.segundos=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    std::printf("carga_paralela leitores=%u sem_cache=%s leituras=%llu bytes_disco=%.3fGB janela=%lluMiB vao=%lluKiB "
                "leitura_s=%.1f transformacao_s=%.1f subida_s=%.1f (somas por thread) parede_s=%.1f\n",nthreads,
#if defined(_WIN32)
                "sim",
#else
                "nao",
#endif
                (unsigned long long)r.leituras,r.bytes_disco/1e9,(unsigned long long)(JANELA_LEITURA>>20),
                (unsigned long long)(VAO_MAXIMO_LEITURA>>10),r.leitura_s,r.transformacao_s,r.subida_s,r.segundos);
    std::fflush(stdout);
    return r;
}

}  // namespace megakernel::host_win
