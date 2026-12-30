// Engram síncrono do primeiro serve, lado do host. A tabela n-gram FP8 da PLE (51,2 GB) fica
// nos shards do checkpoint; um nível quente de linhas fica residente na GPU e o host o preenche antes de cada passo.
//
// Responsabilidades:
// - ConstantesPLE e ids_ngram: o hash n-gram da PLE no host, com as constantes lidas do checkpoint;
// - TabelaPLE: localiza os 128 tensores FP8 da tabela pelo model.safetensors.index.json e pelos cabeçalhos dos shards,
//   mapeia os arquivos (MapViewOfFile no Windows, mmap no POSIX) e entrega uma linha de 160 B por id global, recusando
//   id fora da tabela e código FP8 NaN (como a desquantizar_fp8_por_tensor da F5);
// - ContaNivelQuente e dimensionar_nivel_quente: S é o menor entre as linhas desejadas e o que cabe na memória livre da
//   GPU depois de ligar o programa, menos a reserva (2 GiB); abaixo das linhas de um passo, erro com a conta da memória;
// - NivelQuente: buffer FP8 [S][160] residente na GPU e diretório LRU no host (mapa direto id → slot e lista
//   duplamente encadeada por slot); resolve os ids de um passo, admite toda falta (despejando a linha menos recente
//   que não seja do passo nem de um passo protegido) e grava na GPU as linhas que faltam e a tabela do passo num só
//   lançamento;
// - gravação do passo: staging fixado e mapeado (hipHostMalloc) com as linhas das faltas contíguas, os slots de
//   destino e a tabela do passo, e um kernel de espalhamento (compilado uma vez por hiprtc) que lê o staging direto
//   da memória do host e grava nos slots do nível quente e nos vínculos da tabela do passo;
// - preparar_passo_no_fluxo: o passo inteiro antes do lançamento (ids → slots → tabela do passo na GPU), que é o que o
//   gather Engram do device lê, com a gravação enfileirada no stream do consumidor, sem parar a GPU.
// @package megakernel.native.gfx1151.engram
// @llmdoc A fase 1 (preparar: plano e leitura das linhas das faltas para o staging) não toca a GPU nem o diretório e pode
//   correr numa thread auxiliar enquanto a dona enfileira trabalho que não lê o nível quente (prefill grande: camada 0).
//   As fases 2 e 3 mexem no diretório e enfileiram um lançamento de gravação no stream do consumidor, que o lê depois.
//   Só uma falha HIP dessa gravação envenena o objeto. O nível quente fica em memória do dispositivo, no banco que a
//   sessão alocou. Depende do leitor JSON do host fino (host_win/json_minimo.h) e do hiprtc (hiprtc.lib, ligado por
//   #pragma no Windows).
//   As faltas são lidas em lotes contíguos paralelos (TabelaPLE::ler_linhas): cada lote pede as próprias páginas e copia
//   para a própria faixa do staging, então a fila de leitura do NVMe fica com várias requisições em voo e os bytes do
//   staging são os mesmos da leitura serial.
#pragma once
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if !defined(__HIP_DEVICE_COMPILE__)
#include <dxcore.h>
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#if defined(_WIN32)
#pragma comment(lib,"hiprtc.lib")
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "../../../host_win/json_minimo.h"
#include "../dimensoes_modelo.h"
#include "paginas_posix.h"

namespace megakernel::engram {

constexpr uint32_t CABECAS=uint32_t(dimensoes_modelo::ENGRAM_CABECAS),
    ORDENS=uint32_t(dimensoes_modelo::ENGRAM_ORDEM-1),
    CABECAS_POR_ORDEM=uint32_t(dimensoes_modelo::ENGRAM_CABECAS_POR_ORDEM),
    LARGURA=uint32_t(dimensoes_modelo::ENGRAM_LARGURA),
    NGRAM=uint32_t(dimensoes_modelo::ENGRAM_ORDEM);
static_assert(LARGURA % sizeof(uint64_t) == 0, "PLE WIDTH must be a multiple of 8 B for SWAR u64");
static_assert(LARGURA % 16 == 0, "PLE WIDTH must be a multiple of 16 B for engram_gravar_passo");
constexpr uint32_t SEM_SLOT=0xffffffffu;
constexpr uint32_t TOKENS_PASSO_MAX=64;  ///< Espelho do PLE_HASH/gather gfx1151; B1 admite o prefill até M64.
constexpr const char* PREFIXO="model.language_model.layers.1.ple.ple_embedding.";

/**
 * Testa em paralelo (SWAR) se algum dos 8 bytes de `w` contém código NaN FP8 E4M3FN (0x7F ou 0xFF).
 *
 * @param w 8 bytes FP8 E4M3FN
 * @return bool true se qualquer byte b satisfizer (b & 0x7F) == 0x7F
 * @llmdoc para todo byte x = b & 0x7F em [0, 127], x + 1 está em [1, 128] (sem carry para o byte vizinho)
 *   e o bit 7 de x + 1 liga se e somente se x == 0x7F. Equivalência exata byte a byte com o laço escalar (δ = 0).
 */
inline bool contem_nan_fp8_u64(uint64_t w) noexcept {
    const uint64_t m = w & 0x7F7F7F7F7F7F7F7Full;
    return ((m + 0x0101010101010101ull) & 0x8080808080808080ull) != 0ull;
}

/**
 * Pool persistente de threads trabalhadoras para a leitura das linhas PLE em lotes.
 *
 * @llmdoc Os lotes saem de um contador, tirados pelas trabalhadoras e também por quem chama. Com as páginas já em
 *   memória, quem chama lê quase tudo antes de alguém acordar; com páginas frias, as trabalhadoras dividem a fila do SSD.
 *   Uma trabalhadora que acorda depois do fim não participa, e ninguém espera por ela.
 */
class PoolLeituraPLE {
public:
    /**
     * Cria `num_trabalhadoras` threads persistentes prontas para despacho sem alocação.
     *
     * @param num_trabalhadoras número de threads auxiliares, além da thread chamadora
     * @throws std::runtime_error falha ao criar thread ou ajustar prioridade no Windows
     * @llmdoc No Windows, configura THREAD_PRIORITY_BELOW_NORMAL uma única vez na entrada de cada trabalhadora.
     */
    explicit PoolLeituraPLE(size_t num_trabalhadoras) {
        if (!num_trabalhadoras) return;
        std::vector<std::exception_ptr> errosInit(num_trabalhadoras);
        size_t prontasInit = 0;
        std::mutex mtxInit;
        std::condition_variable cvInit;
        trabalhadoras_.reserve(num_trabalhadoras);
        try {
            for (size_t idx = 1; idx <= num_trabalhadoras; ++idx) {
                trabalhadoras_.emplace_back([this, idx, num_trabalhadoras, &errosInit, &prontasInit, &mtxInit, &cvInit]() {
                    bool falhou_init = false;
                    try {
#if defined(_WIN32)
                        if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)) {
                            throw std::runtime_error("Engram read: reader thread priority rejected (error " +
                                                     std::to_string(GetLastError()) + ")");
                        }
#else
                        (void)baixar_prioridade_leitora();  // recusa não impede a leitura
#endif
                    } catch (...) {
                        errosInit[idx - 1] = std::current_exception();
                        falhou_init = true;
                    }
                    {
                        std::lock_guard<std::mutex> trava(mtxInit);
                        ++prontasInit;
                        if (prontasInit == num_trabalhadoras) cvInit.notify_one();
                    }
                    if (falhou_init) return;
                    laco_trabalhadora();
                });
            }
        } catch (...) {
            encerrar();
            throw;
        }
        {
            std::unique_lock<std::mutex> trava(mtxInit);
            cvInit.wait(trava, [&]() { return prontasInit == num_trabalhadoras; });
        }
        for (const auto& e : errosInit) {
            if (e) {
                encerrar();
                std::rethrow_exception(e);
            }
        }
    }

    PoolLeituraPLE(const PoolLeituraPLE&) = delete;
    PoolLeituraPLE& operator=(const PoolLeituraPLE&) = delete;
    ~PoolLeituraPLE() { encerrar(); }

    /**
     * Executa `fn(lote)` para `lote = 0 .. lotes - 1`, na thread chamadora e em até `ajudantes` trabalhadoras.
     *
     * @tparam Fn chamável `void(size_t lote)`
     * @param lotes total de lotes
     * @param ajudantes máximo de trabalhadoras acordadas
     * @param fn trabalho de cada lote
     * @return void
     * @throws std::exception a do lote de menor índice entre os que falharam
     * @llmdoc Serializado por mutex_chamada_. Todos os lotes terminam antes do retorno, também em erro. `fn` vive até
     *   aqui porque a volta fecha as vagas e espera as trabalhadoras que já entraram.
     */
    template <class Fn>
    void executar(size_t lotes, size_t ajudantes, Fn&& fn) {
        std::lock_guard<std::mutex> travaChamada(mutex_chamada_);
        ajudantes = std::min({ajudantes, trabalhadoras_.size(), lotes ? lotes - 1 : 0});
        {
            std::lock_guard<std::mutex> trava(mutex_);
            fn_ctx_ = &fn;
            fn_ptr_ = [](void* ctx, size_t lote) { (*static_cast<std::remove_reference_t<Fn>*>(ctx))(lote); };
            lotes_ = lotes;
            proximo_ = 0;
            vagas_ = ajudantes;
        }
        for (size_t i = 0; i < ajudantes; ++i) pedido_.notify_one();
        consumir();
        std::unique_lock<std::mutex> trava(mutex_);
        vagas_ = 0;
        pronto_.wait(trava, [&]() { return ativas_ == 0; });
        if (erro_) std::rethrow_exception(std::exchange(erro_, nullptr));
    }

private:
    /**
     * Tira lotes do contador até acabarem.
     * @return void
     * @llmdoc Exceção de um lote não para os outros: fica a do lote de menor índice, a mesma que a leitura serial daria.
     */
    void consumir() noexcept {
        for (size_t lote; (lote = proximo_.fetch_add(1)) < lotes_;) {
            try {
                fn_ptr_(fn_ctx_, lote);
            } catch (...) {
                std::lock_guard<std::mutex> trava(mutex_);
                if (!erro_ || lote < lote_erro_) { erro_ = std::current_exception(); lote_erro_ = lote; }
            }
        }
    }

    /**
     * Laço de uma trabalhadora: ocupa uma vaga do pedido em curso, lê lotes e avisa quem chamou.
     * @return void
     * @llmdoc Vaga e contagem de ativas mudam sob o mutex: depois de executar zerar as vagas, ninguém mais entra.
     */
    void laco_trabalhadora() {
        std::unique_lock<std::mutex> trava(mutex_);
        for (;;) {
            pedido_.wait(trava, [&]() { return parar_ || vagas_; });
            if (parar_) return;
            --vagas_;
            ++ativas_;
            trava.unlock();
            consumir();
            trava.lock();
            if (--ativas_ == 0) pronto_.notify_one();
        }
    }

    /**
     * Para e junta as trabalhadoras.
     * @return void
     */
    void encerrar() noexcept {
        {
            std::lock_guard<std::mutex> trava(mutex_);
            parar_ = true;
        }
        pedido_.notify_all();
        for (auto& t : trabalhadoras_) {
            if (t.joinable()) t.join();
        }
        trabalhadoras_.clear();
    }

    std::mutex mutex_chamada_;
    std::mutex mutex_;
    std::condition_variable pedido_;
    std::condition_variable pronto_;
    std::vector<std::thread> trabalhadoras_;
    void* fn_ctx_ = nullptr;
    void (*fn_ptr_)(void*, size_t) = nullptr;
    size_t lotes_ = 0;                 ///< lotes do pedido em curso
    std::atomic<size_t> proximo_{0};   ///< primeiro lote que ninguém pegou
    size_t vagas_ = 0;                 ///< trabalhadoras que ainda podem entrar no pedido
    size_t ativas_ = 0;                ///< trabalhadoras lendo lotes
    std::exception_ptr erro_;          ///< falha do lote de menor índice
    size_t lote_erro_ = 0;
    bool parar_ = false;
};

/** Constantes do hash n-gram, lidas do checkpoint. */
struct ConstantesPLE {
    std::array<int64_t,NGRAM> multiplicadores{};
    std::array<int64_t,CABECAS> tamanhos{}, deslocamentos{};
    uint64_t linhas=0;  ///< Σ tamanhos = linhas lógicas da tabela
};

/**
 * Ids n-gram de um passo, a conta do PLE_HASH caller no host.
 *
 * @param k constantes do hash
 * @param tokens tokens do passo, requisição após requisição
 * @param total_tokens tokens do passo (tamanho de tokens); tem de ser igual a inicios[requisicoes]
 * @param inicios [requisicoes + 1] início de cada requisição em tokens (inicios[0] = 0)
 * @param requisicoes requisições do passo
 * @param contextos [requisicoes][2] os dois tokens anteriores de cada requisição (o mais antigo primeiro)
 * @param eos token de fim de sequência (interrompe o n-grama)
 * @param ids saída [tokens][16]: cabeça (ordem − 1)·8 + h
 * @return void
 * @throws std::runtime_error: forma recusada: requisições
 *   fora de [1, 8], tokens fora de [1, 64], com mais de uma requisição tokens ≠ requisições e ≠ 4·requisições ou
 *   requisição com mais de 4 tokens; inicios[0] ≠ 0, inícios fora de ordem ou inicios[requisicoes] ≠ total_tokens
 * @llmdoc misto = token·m0 ⊕ anterior1·m1 [⊕ anterior2·m2] em u64 com overflow, anterior = EOS a partir do primeiro EOS
 *   (vivo), id = (misto como i64) mod tamanho (resto não negativo, o torch.remainder da F5) + deslocamento. Anterior
 *   dentro da requisição vem dos tokens do passo; antes dela, do contexto. A forma é conferida inteira ANTES de
 *   escrever qualquer id: o host recusa exatamente o que o device recusaria na admissão.
 */
inline void ids_ngram(const ConstantesPLE& k,const int64_t* tokens,size_t total_tokens,const int32_t* inicios,
                      uint32_t requisicoes,const int64_t* contextos,int64_t eos,int64_t* ids) {
    if(!requisicoes || requisicoes>8) throw std::runtime_error("ids_ngram: requests outside [1, 8]");
    if(inicios[0]!=0) throw std::runtime_error("ids_ngram: starts must begin at 0");
    for(uint32_t r=0;r<requisicoes;++r) {
        if(inicios[r+1]<inicios[r]) throw std::runtime_error("ids_ngram: starts out of order");
        if(requisicoes>1 && inicios[r+1]-inicios[r]>4) throw std::runtime_error("ids_ngram: request with more than 4 tokens");
    }
    const int64_t m=inicios[requisicoes];
    if(m<1 || m>TOKENS_PASSO_MAX) throw std::runtime_error("ids_ngram: step tokens outside [1, 64]");
    if(uint64_t(m)!=total_tokens) throw std::runtime_error("ids_ngram: inicios[requisicoes] differs from total_tokens");
    if(requisicoes>1 && m!=int64_t(requisicoes) && m!=4*int64_t(requisicoes))
        throw std::runtime_error("ids_ngram: tokens must be requests or 4*requests");
    for(uint32_t r=0;r<requisicoes;++r) {
        for(int32_t j=inicios[r];j<inicios[r+1];++j) {
            const int64_t local=j-inicios[r];
            uint64_t misto=uint64_t(tokens[j])*uint64_t(k.multiplicadores[0]);
            bool vivo=true;
            for(uint32_t desl=1;desl<NGRAM;++desl) {
                const int64_t anterior=local>=int64_t(desl) ? tokens[j-int64_t(desl)] :
                    contextos[uint64_t(r)*(NGRAM-1)+uint64_t(NGRAM-1+local-int64_t(desl))];
                vivo=vivo && anterior!=eos;
                misto^=uint64_t(vivo ? anterior : eos)*uint64_t(k.multiplicadores[desl]);
                int64_t com_sinal;
                std::memcpy(&com_sinal,&misto,8);
                for(uint32_t h=0;h<CABECAS_POR_ORDEM;++h) {
                    const uint32_t c=(desl-1)*CABECAS_POR_ORDEM+h;
                    int64_t resto=com_sinal%k.tamanhos[c];
                    if(resto<0) resto+=k.tamanhos[c];
                    ids[uint64_t(j)*CABECAS+c]=resto+k.deslocamentos[c];
                }
            }
        }
    }
}

/** Tensor de um shard safetensors: tipo, forma e faixa de bytes no arquivo. */
struct TensorShard {
    std::string dtype;
    std::vector<uint64_t> forma;
    uint64_t inicio=0, bytes=0;  ///< deslocamento absoluto no arquivo e tamanho
};

/**
 * Cabeçalho de um shard safetensors.
 *
 * @param caminho arquivo do shard
 * @return std::map<std::string, TensorShard> tensores por nome (sem __metadata__)
 * @throws std::runtime_error: arquivo ausente, cabeçalho truncado ou malformado, offsets negativos ou invertidos
 * @llmdoc Os 8 bytes do tamanho (u64 little-endian) e o JSON; os data_offsets são relativos ao fim do cabeçalho.
 *   Exige offsets I64 não negativos e ordenados antes de converter para U64. Como o cabeçalho tem no máximo
 *   64 MiB, somar 8, seu tamanho e um offset I64 não negativo cabe em U64. O limite do arquivo é conferido na abertura.
 */
inline std::map<std::string,TensorShard> ler_cabecalho_shard(const std::filesystem::path& caminho) {
    std::ifstream f(caminho,std::ios::binary);
    if(!f) throw std::runtime_error("missing shard: "+caminho.string());
    uint64_t n=0;
    f.read(reinterpret_cast<char*>(&n),8);
    if(!f || !n || n>(64ull<<20)) throw std::runtime_error("invalid safetensors header: "+caminho.string());
    std::string t(size_t(n),'\0');
    f.read(t.data(),std::streamsize(n));
    if(!f) throw std::runtime_error("truncated safetensors header: "+caminho.string());
    const auto raiz=host_win::json::analisar(t);
    std::map<std::string,TensorShard> r;
    for(size_t j=0;j<raiz.chaves.size();++j) {
        if(raiz.chaves[j]=="__metadata__") continue;
        const auto& v=raiz.valores[j];
        TensorShard x;
        x.dtype=v["dtype"].str();
        for(const auto& d:v["shape"].lista) x.forma.push_back(uint64_t(d.inteiro()));
        const auto& o=v["data_offsets"].lista;
        if(o.size()!=2) throw std::runtime_error("invalid data_offsets: "+raiz.chaves[j]);
        const int64_t inicioRelativo=o[0].inteiro(),fimRelativo=o[1].inteiro();
        if(inicioRelativo<0 || fimRelativo<inicioRelativo)
            throw std::runtime_error("invalid data_offsets: "+raiz.chaves[j]);
        x.inicio=8+n+uint64_t(inicioRelativo);
        x.bytes=uint64_t(fimRelativo)-uint64_t(inicioRelativo);
        r[raiz.chaves[j]]=x;
    }
    return r;
}

/** Arquivo mapeado só para leitura. */
struct ArquivoMapeado {
    std::filesystem::path caminho;
    const uint8_t* base=nullptr;
    uint64_t bytes=0;
#if defined(_WIN32)
    HANDLE arquivo=INVALID_HANDLE_VALUE, mapa=nullptr;
#else
    int descritor=-1;
#endif
};

inline void desmapear(ArquivoMapeado& a);

/**
 * Mapeia um arquivo inteiro só para leitura.
 *
 * @param caminho arquivo
 * @return ArquivoMapeado vista do arquivo
 * @throws std::runtime_error: abertura ou mapeamento recusado pelo sistema (o que já tinha sido aberto é fechado antes
 *   de lançar: nenhum HANDLE ou descritor vaza)
 * @llmdoc Windows: CreateFileW (acesso aleatório) + CreateFileMappingW + MapViewOfFile, o caminho escolhido na F8
 *   (cache de arquivos do Windows e NVMe pela mesma vista). POSIX: open + mmap +
 *   madvise(MADV_RANDOM).
 */
inline ArquivoMapeado mapear(const std::filesystem::path& caminho) {
    ArquivoMapeado a;
    a.caminho=caminho;
    auto falhar=[&](const std::string& texto) { desmapear(a); throw std::runtime_error(texto); };
#if defined(_WIN32)
    a.arquivo=CreateFileW(caminho.wstring().c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL|FILE_FLAG_RANDOM_ACCESS,nullptr);
    if(a.arquivo==INVALID_HANDLE_VALUE)
        falhar("CreateFileW "+caminho.string()+": error "+std::to_string(GetLastError()));
    LARGE_INTEGER tamanho{};
    if(!GetFileSizeEx(a.arquivo,&tamanho)) falhar("GetFileSizeEx "+caminho.string());
    a.bytes=uint64_t(tamanho.QuadPart);
    a.mapa=CreateFileMappingW(a.arquivo,nullptr,PAGE_READONLY,0,0,nullptr);
    if(!a.mapa) falhar("CreateFileMappingW "+caminho.string()+": error "+std::to_string(GetLastError()));
    a.base=static_cast<const uint8_t*>(MapViewOfFile(a.mapa,FILE_MAP_READ,0,0,0));
    if(!a.base) falhar("MapViewOfFile "+caminho.string()+": error "+std::to_string(GetLastError()));
#else
    a.descritor=open(caminho.c_str(),O_RDONLY);
    if(a.descritor<0) falhar("open "+caminho.string());
    struct stat st{};
    if(fstat(a.descritor,&st)) falhar("fstat "+caminho.string());
    a.bytes=uint64_t(st.st_size);
    void* p=mmap(nullptr,a.bytes,PROT_READ,MAP_SHARED,a.descritor,0);
    if(p==MAP_FAILED) { a.bytes=0; falhar("mmap "+caminho.string()); }
    a.base=static_cast<const uint8_t*>(p);
    (void)avisar_acesso_aleatorio(p,a.bytes);
#endif
    return a;
}

/**
 * Desfaz o mapeamento e fecha o arquivo.
 *
 * @param a arquivo mapeado, mesmo parcialmente (zerado na volta)
 * @return void
 * @llmdoc Desfaz somente vistas e descritores pertencentes ao objeto, sem acessar GPU.
 */
inline void desmapear(ArquivoMapeado& a) {
#if defined(_WIN32)
    if(a.base) UnmapViewOfFile(a.base);
    if(a.mapa) CloseHandle(a.mapa);
    if(a.arquivo!=INVALID_HANDLE_VALUE) CloseHandle(a.arquivo);
    a.mapa=nullptr; a.arquivo=INVALID_HANDLE_VALUE;
#else
    if(a.base) munmap(const_cast<uint8_t*>(a.base),a.bytes);
    if(a.descritor>=0) close(a.descritor);
    a.descritor=-1;
#endif
    a.base=nullptr; a.bytes=0;
}

/** Tabela n-gram FP8 da PLE lida direto dos shards do checkpoint. */
class TabelaPLE {
public:
    /**
     * Abre a tabela.
     *
     * @param pasta pasta do checkpoint (C:\mk395\pesos no Windows)
     * @throws std::runtime_error: índice ou shard ausente, tensor com tipo ou forma fora do contrato, constantes
     *   incoerentes (deslocamentos não contíguos, tamanho não positivo) ou escala que não seja BF16 finito positivo;
     *   as vistas já mapeadas são desfeitas antes de lançar (o destrutor não roda quando o construtor lança)
     * @llmdoc Shards numerados de 0 sem buraco, FP8 E4M3 [L, 160], os intermediários com o L do shard_0 (o leitor da
     *   F5 exige o mesmo) e Σ L ≥ linhas lógicas; o id global r está no shard r / L, linha r mod L.
     */
    explicit TabelaPLE(const std::filesystem::path& pasta) {
        try { abrir(pasta); }
        catch(...) { for(auto& a:arquivos_) desmapear(a); arquivos_.clear(); throw; }
    }
    TabelaPLE(const TabelaPLE&)=delete;
    TabelaPLE& operator=(const TabelaPLE&)=delete;
     /** Fecha as vistas.
      * @return void
      * @llmdoc Não possui nem libera os bancos do nível quente GPU.
      */
    ~TabelaPLE() { for(auto& a:arquivos_) desmapear(a); }

private:
    /**
     * Corpo da abertura (índice, constantes, escala e shards).
     *
     * @param pasta pasta do checkpoint
     * @return void
     * @throws std::runtime_error: os do construtor
     * @return void
     * @llmdoc Mantém os shards somente leitura e exige cobertura integral das linhas lógicas.
     */
    void abrir(const std::filesystem::path& pasta) {
        std::ifstream fi(pasta/"model.safetensors.index.json",std::ios::binary);
        if(!fi) throw std::runtime_error("model.safetensors.index.json missing in "+pasta.string());
        const std::string texto((std::istreambuf_iterator<char>(fi)),{});
        const auto indice=host_win::json::analisar(texto);
        const auto& mapa=indice["weight_map"];
        std::map<std::string,std::map<std::string,TensorShard>> cabecalhos;
        std::map<std::string,uint32_t> arquivo_de;
        /**
         * Resolve o tensor e confere sua faixa antes de qualquer leitura da vista.
         * @param nome nome do tensor no índice e no cabeçalho
         * @param arquivo recebe o índice da vista mapeada proprietária
         * @return TensorShard metadados com a faixa inteira dentro do arquivo
         * @throws std::runtime_error índice, cabeçalho, mapeamento ou faixa inválidos
         * @llmdoc Confere primeiro o início e depois os bytes restantes, sem somar início e tamanho.
         */
        auto tensor=[&](const std::string& nome,uint32_t& arquivo)->TensorShard {
            const std::string& f=mapa[nome].str();
            if(!cabecalhos.count(f)) cabecalhos[f]=ler_cabecalho_shard(pasta/f);
            const auto it=cabecalhos[f].find(nome);
            if(it==cabecalhos[f].end()) throw std::runtime_error("tensor missing from header of "+f+": "+nome);
            if(!arquivo_de.count(f)) { arquivo_de[f]=uint32_t(arquivos_.size()); arquivos_.push_back(mapear(pasta/f)); }
            arquivo=arquivo_de[f];
            if(it->second.inicio>arquivos_[arquivo].bytes ||
               it->second.bytes>arquivos_[arquivo].bytes-it->second.inicio)
                throw std::runtime_error("tensor beyond end of file: "+nome);
            return it->second;
        };
        // Constantes do hash (vetores I64).
        auto vetor=[&](const char* sufixo,int64_t* destino,uint64_t n) {
            uint32_t a=0;
            const TensorShard t=tensor(std::string(PREFIXO)+sufixo,a);
            if(t.dtype!="I64" || t.forma!=std::vector<uint64_t>{n} || t.bytes!=8*n)
                throw std::runtime_error(std::string("PLE constant outside the contract: ")+sufixo);
            std::memcpy(destino,arquivos_[a].base+t.inicio,8*n);
        };
        vetor("layer_multipliers",k_.multiplicadores.data(),NGRAM);
        vetor("ngram_heads_vocab_sizes",k_.tamanhos.data(),CABECAS);
        vetor("ngram_heads_offsets",k_.deslocamentos.data(),CABECAS);
        for(uint32_t c=0;c<CABECAS;++c) {
            if(k_.tamanhos[c]<=0 || k_.deslocamentos[c]!=int64_t(k_.linhas))
                throw std::runtime_error("inconsistent PLE constants (size or offset) in head "+std::to_string(c));
            k_.linhas+=uint64_t(k_.tamanhos[c]);
        }
        // Escala única BF16.
        {
            uint32_t a=0;
            const TensorShard t=tensor(std::string(PREFIXO)+"ngram_embedding.weight_scale",a);
            if(t.dtype!="BF16" || t.bytes!=2) throw std::runtime_error("PLE scale outside the single BF16");
            std::memcpy(&escala_bf16_,arquivos_[a].base+t.inicio,2);
            const uint32_t u=uint32_t(escala_bf16_)<<16;
            std::memcpy(&escala_,&u,4);
            if(!(escala_>0.0f) || escala_>3.4e38f) throw std::runtime_error("PLE scale is not finite and positive");
        }
        // Shards FP8, numerados de 0 sem buraco.
        const std::string base=std::string(PREFIXO)+"ngram_embedding.shard_";
        uint64_t cobertas=0;
        for(uint32_t s=0;mapa.tem(base+std::to_string(s)+".weight");++s) {
            Shard x;
            const TensorShard t=tensor(base+std::to_string(s)+".weight",x.arquivo);
            if(t.dtype!="F8_E4M3" || t.forma.size()!=2 || t.forma[1]!=LARGURA || t.bytes!=t.forma[0]*LARGURA)
                throw std::runtime_error("PLE shard "+std::to_string(s)+" outside FP8 E4M3 [L, 160]");
            x.inicio=t.inicio; x.linhas=t.forma[0];
            shards_.push_back(x);
            cobertas+=x.linhas;
        }
        if(shards_.empty()) throw std::runtime_error("PLE table without shards");
        for(size_t s=0;s+1<shards_.size();++s)
            if(shards_[s].linhas!=shards_[0].linhas) throw std::runtime_error("unequal intermediate PLE shards");
        if(shards_.back().linhas>shards_[0].linhas || cobertas<k_.linhas)
            throw std::runtime_error("PLE shards do not cover the logical rows");
    }

public:
    /** @return const ConstantesPLE& constantes do hash
     * @llmdoc Vista somente leitura das constantes já carregadas.
     */
    const ConstantesPLE& constantes() const { return k_; }
    /** @return float escala da tabela (valor exato do BF16 do checkpoint)
     * @llmdoc Não converte nem recalcula a escala durante o passo.
     */
    float escala() const { return escala_; }
    /** @return uint64_t linhas lógicas (Σ ngram_heads_vocab_sizes)
     * @llmdoc Capacidade lógica da tabela aberta, sem consulta ao dispositivo.
     */
    uint64_t linhas() const { return k_.linhas; }
    /** @return size_t arquivos mapeados
     * @llmdoc Cardinalidade das vistas persistentes somente leitura.
     */
    size_t arquivos() const { return arquivos_.size(); }

    /**
     * Onde a linha de um id está no disco.
     *
     * @param id id global
     * @return std::pair<std::filesystem::path, uint64_t> arquivo e deslocamento absoluto
     * @throws std::runtime_error: id fora das linhas lógicas
     * @llmdoc Para a releitura independente das provas (fopen/fseek, sem a vista).
     */
    std::pair<std::filesystem::path,uint64_t> localizar(int64_t id) const {
        const Shard& s=shard(id);
        return {arquivos_[s.arquivo].caminho,s.inicio+(uint64_t(id)%shards_[0].linhas)*LARGURA};
    }

    /**
     * Copia a linha FP8 de um id.
     *
     * @param id id global
     * @param destino 160 bytes
     * @return void
     * @throws std::runtime_error: id fora das linhas lógicas ou linha com código NaN (0x7f/0xff do E4M3FN)
     * @llmdoc Varre sempre as 20 palavras uint64_t via contem_nan_fp8_u64 (8× menos iterações, δ = 0).
     */
    void copiar_linha(int64_t id,uint8_t* destino) const {
        const Shard& s=shard(id);
        const uint8_t* p=arquivos_[s.arquivo].base+s.inicio+(uint64_t(id)%shards_[0].linhas)*LARGURA;
        std::memcpy(destino,p,LARGURA);
        constexpr size_t PALAVRAS=LARGURA/sizeof(uint64_t);
        for(size_t w=0;w<PALAVRAS;++w) {
            uint64_t bloco=0;
            std::memcpy(&bloco,destino+w*sizeof(uint64_t),sizeof(uint64_t));
            if(contem_nan_fp8_u64(bloco))
                throw std::runtime_error("PLE row with FP8 NaN code: id "+std::to_string(id));
        }
    }

    /**
     * Pede ao sistema as páginas das linhas antes da cópia.
     *
     * @param ids ids globais
     * @param n quantidade
     * @return void
     * @throws std::runtime_error: id fora das linhas lógicas
     * @llmdoc Windows: uma chamada de PrefetchVirtualMemory com as páginas de todas as linhas (a de 160 B que cruza a
     *   borda leva as duas); falha do prefetch não é erro (a cópia lê a página de qualquer jeito). POSIX: ordena e
     *   coalesce faixas contíguas de páginas e despacha em lote vetorial via `SYS_process_madvise(MADV_WILLNEED)`
     *   (em fatias de até `IOV_MAX` = 1024 faixas por syscall, equivalente ao `PrefetchVirtualMemory`), com fallback
     *   automático para `madvise(MADV_WILLNEED)` por faixa coalescida quando o kernel recusa o `process_madvise`
     *   (`pedir_paginas`, em paginas_posix.h).
     */
    void pre_carregar(const int64_t* ids,size_t n) const {
        if(!n) return;
#if defined(_WIN32)
        std::vector<WIN32_MEMORY_RANGE_ENTRY> faixas;
        faixas.reserve(n);
        for(size_t i=0;i<n;++i) {
            const Shard& s=shard(ids[i]);
            const uintptr_t p=uintptr_t(arquivos_[s.arquivo].base+s.inicio+(uint64_t(ids[i])%shards_[0].linhas)*LARGURA);
            const uintptr_t pagina=p&~uintptr_t(4095);
            faixas.push_back({reinterpret_cast<PVOID>(pagina),SIZE_T(((p+LARGURA+4095)&~uintptr_t(4095))-pagina)});
        }
        PrefetchVirtualMemory(GetCurrentProcess(),faixas.size(),faixas.data(),0);
#else
        // Coalesce páginas contíguas ordenadas e despacha em lote vetorial (`process_madvise` Linux 5.10+, até IOV_MAX).
        std::vector<std::pair<uintptr_t,uintptr_t>> faixas;
        faixas.reserve(n);
        for(size_t i=0;i<n;++i) {
            const Shard& s=shard(ids[i]);
            const uintptr_t p=uintptr_t(arquivos_[s.arquivo].base+s.inicio+(uint64_t(ids[i])%shards_[0].linhas)*LARGURA);
            const uintptr_t ini=p&~uintptr_t(4095);
            const uintptr_t fim=(p+LARGURA+4095)&~uintptr_t(4095);
            faixas.emplace_back(ini,fim);
        }
        std::sort(faixas.begin(),faixas.end());
        std::vector<struct iovec> iovs;
        iovs.reserve(faixas.size());
        uintptr_t cur_ini=faixas[0].first,cur_fim=faixas[0].second;
        for(size_t i=1;i<faixas.size();++i) {
            if(faixas[i].first<=cur_fim) {
                if(faixas[i].second>cur_fim) cur_fim=faixas[i].second;
            } else {
                iovs.push_back({reinterpret_cast<void*>(cur_ini),cur_fim-cur_ini});
                cur_ini=faixas[i].first;cur_fim=faixas[i].second;
            }
        }
        iovs.push_back({reinterpret_cast<void*>(cur_ini),cur_fim-cur_ini});

        pedir_paginas(iovs);
#endif
    }

    /** Leitura pequena (decode): até LINHAS_LEITURA_PEQUENA linhas, em lotes que caibam no tempo de um acordar. */
    static constexpr size_t LINHAS_LEITURA_PEQUENA=128, LINHAS_LOTE_PEQUENO=4, AJUDANTES_LEITURA_PEQUENA=11;
    /** Leitura grande (prefill): lotes que mantêm a fila de leitura aleatória do NVMe cheia. */
    static constexpr size_t LINHAS_LOTE_GRANDE=32, AJUDANTES_LEITURA_GRANDE=63;

    /**
     * Linhas por lote de ler_linhas.
     *
     * @param n linhas a ler
     * @return size_t linhas de cada lote; o último pode ter menos
     */
    static constexpr size_t linhas_por_lote(size_t n) noexcept {
        return n<=LINHAS_LEITURA_PEQUENA ? LINHAS_LOTE_PEQUENO : LINHAS_LOTE_GRANDE;
    }

    /**
     * Quantidade de lotes em que ler_linhas divide n linhas.
     *
     * @param n linhas a ler
     * @return size_t ⌈n / linhas_por_lote(n)⌉
     * @llmdoc Única fonte da conta: ler_linhas a usa e a linha engram_leitura_linhas do prefill a publica.
     */
    static constexpr size_t lotes_leitura(size_t n) noexcept { return (n+linhas_por_lote(n)-1)/linhas_por_lote(n); }

    /**
     * Lê as linhas FP8 de n ids para o destino contíguo, em lotes paralelos.
     *
     * @param ids ids globais (as faltas do passo, em ordem crescente)
     * @param n quantidade
     * @param destino n·LARGURA bytes: a linha de ids[j] vai para destino + j·LARGURA
     * @return void
     * @throws std::runtime_error: id fora das linhas lógicas, linha com código NaN, thread não criada ou prioridade da
     *   thread leitora recusada pelo Windows; com mais de um lote em erro, sobe o de menor índice (a mesma linha que a
     *   leitura serial recusaria primeiro)
     * @llmdoc Um PrefetchVirtualMemory com todas as páginas lê quase uma de cada vez. Aqui cada lote pede as próprias
     *   páginas e copia as próprias linhas para a sua faixa do destino, e o NVMe fica com dezenas de leituras em voo.
     *   Mesmos bytes e mesmas posições da leitura serial. As trabalhadoras do pool ficam bloqueadas em E/S, por isso o
     *   número delas não depende dos processadores, e no Windows rodam em THREAD_PRIORITY_BELOW_NORMAL: cedem o núcleo a
     *   quem acorda de uma espera do HIP. A thread chamadora não muda de prioridade.
     */
    void ler_linhas(const int64_t* ids,size_t n,uint8_t* destino) const {
        if(!n) return;
        const size_t linhas=linhas_por_lote(n);
        /**
         * Lê um lote contíguo de ids.
         * @param lote índice do lote
         * @return void
         * @throws std::runtime_error os de copiar_linha
         * @llmdoc Pedido das páginas do lote e cópia com recusa de NaN, na ordem dos índices.
         */
        auto ler_lote=[&](size_t lote) {
            const size_t inicio=lote*linhas,fim=std::min(n,inicio+linhas);
            pre_carregar(ids+inicio,fim-inicio);
            for(size_t j=inicio;j<fim;++j) copiar_linha(ids[j],destino+j*LARGURA);
        };
        obter_pool().executar(lotes_leitura(n),n<=LINHAS_LEITURA_PEQUENA ? AJUDANTES_LEITURA_PEQUENA : AJUDANTES_LEITURA_GRANDE,
                              ler_lote);
    }

    /**
     * Divide um trabalho de CPU com as threads da leitura.
     * @tparam Fn chamável `void(size_t lote)`
     * @param lotes total de lotes
     * @param ajudantes máximo de trabalhadoras acordadas
     * @param fn trabalho de cada lote
     * @return void
     * @throws std::exception os de PoolLeituraPLE::executar
     */
    template <class Fn>
    void executar_lotes(size_t lotes,size_t ajudantes,Fn&& fn) const { obter_pool().executar(lotes,ajudantes,fn); }

private:
    /** Tensor FP8 de um shard: arquivo, início do dado e linhas. */
    struct Shard { uint32_t arquivo=0; uint64_t inicio=0, linhas=0; };
    ConstantesPLE k_;
    uint16_t escala_bf16_=0;
    float escala_=0;
    std::vector<ArquivoMapeado> arquivos_;
    std::vector<Shard> shards_;
    mutable std::mutex mutex_pool_;
    mutable std::unique_ptr<PoolLeituraPLE> pool_;

    /**
     * Obtém (inicializando uma única vez) o pool persistente de leitura PLE.
     *
     * @return PoolLeituraPLE& referência ao pool persistente
     * @throws std::runtime_error falha na criação das threads trabalhadoras
     * @llmdoc Inicializado sob demanda com `AJUDANTES_LEITURA_GRANDE` trabalhadoras (`THREAD_PRIORITY_BELOW_NORMAL` no Windows).
     */
    PoolLeituraPLE& obter_pool() const {
        std::lock_guard<std::mutex> trava(mutex_pool_);
        if(!pool_) {
            pool_=std::make_unique<PoolLeituraPLE>(AJUDANTES_LEITURA_GRANDE);
        }
        return *pool_;
    }

    /**
     * Shard de um id global.
     *
     * @param id id global
     * @return const Shard& shard que contém a linha
     * @throws std::runtime_error: id fora das linhas lógicas ou além do shard
     * @llmdoc Resolve a vista persistente sem mapear arquivos novos durante o passo.
     */
    const Shard& shard(int64_t id) const {
        if(id<0 || uint64_t(id)>=k_.linhas) throw std::runtime_error("PLE id outside the table: "+std::to_string(id));
        const uint64_t s=uint64_t(id)/shards_[0].linhas;
        if(s>=shards_.size() || uint64_t(id)%shards_[0].linhas>=shards_[s].linhas)
            throw std::runtime_error("PLE id beyond the shards: "+std::to_string(id));
        return shards_[s];
    }
};

/** Conta do dimensionamento do nível quente pela memória livre da GPU. */
struct ContaNivelQuente {
    uint64_t livre=0;      ///< bytes livres na GPU depois de ligar o programa
    uint64_t reserva=0;    ///< bytes deixados livres
    uint64_t desejadas=0;  ///< linhas do molde, o máximo que o nível quente usa
    uint64_t linhas=0;     ///< S concedido, em linhas de 160 B
    uint64_t bytes=0;      ///< S·160
    /**
     * @return std::string a conta numa linha (GiB com duas casas, linhas desejadas e concedidas)
     * @llmdoc É o que o host escreve no log.
     */
    std::string resumo() const {
        char b[256];
        std::snprintf(b,sizeof b,"hot tier: wanted=%llu rows, granted=%llu rows (%.2f GiB), free=%.2f GiB, reserve=%.2f GiB",
                      (unsigned long long)desejadas,(unsigned long long)linhas,bytes/1073741824.0,
                      livre/1073741824.0,reserva/1073741824.0);
        return b;
    }
};

/**
 * Mensagem de falta de memória na abertura do motor, para quem usa o servidor.
 *
 * @param precisa bytes livres de que a abertura precisa neste ponto
 * @param livre bytes livres agora
 * @return std::string texto em inglês: quanto precisa, quanto há, quanto falta e o que fazer
 * @llmdoc O servidor entrega este texto na resposta da API sem reescrevê-lo.
 */
inline std::string mensagem_falta_memoria(uint64_t precisa,uint64_t livre) {
    char b[384];
    std::snprintf(b,sizeof b,"not enough free memory: the engine needs %.2f GiB and %.2f GiB is free (%.2f GiB short). "
                  "Close other programs and send the request again, or restart the server with fewer --slots or a smaller --context",
                  precisa/1073741824.0,livre/1073741824.0,(precisa>livre ? precisa-livre : 0)/1073741824.0);
    return b;
}

/**
 * Consulta a folga real de memória utilizável pela GPU sem sofrer do bug 2x do hipMemGetInfo no ROCm Windows nem de
 * carveouts UMA pequenos (`512 MB..16 GB`) no Windows WDDM ou no Linux `amdgpu`.
 *
 * @param livreOut saída: bytes livres efetivos utilizáveis pela GPU
 * @param totalOut saída: bytes totais de orçamento unificado (`Local + NonLocal` no DXCore ou `VRAM + GTT` no Linux)
 * @param viaDXCoreOut saída: verdadeiro quando a medida veio de DXCore + GlobalMemoryStatusEx
 * @return bool verdadeiro quando uma leitura coerente foi obtida
 * @llmdoc No Windows WDDM, consulta ambos `DXCoreSegmentGroup::Local` (UMA dedicada) e `DXCoreSegmentGroup::NonLocal`
 *   (RAM compartilhada WDDM): quando `orcNonLocal.budget > 0`, soma `folgaLocal + min(folgaNonLocal, ullAvailPhys)`,
 *   eliminando o falso `0.00 GiB free` quando os pesos transbordam o carveout UMA da BIOS (`512 MB..16 GB`); quando
 *   `orcNonLocal.budget == 0`, aplica `min(folgaLocal, folgaDed + ullAvailPhys)`. No Linux sysfs, casa primeiro o BDF
 *   PCI (`pciDomainID:pciBusID:pciDeviceID` em `uevent` `PCI_SLOT_NAME`) do dispositivo HIP 0 antes do fallback para o
 *   primeiro `0x1002`, evitando ler a VRAM de uma dGPU discreta em notebooks híbridos.
 */
inline bool consultar_folga_gpu_real(uint64_t& livreOut,uint64_t& totalOut,bool& viaDXCoreOut) {
    livreOut=0;totalOut=0;viaDXCoreOut=false;
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
    hipDeviceProp_t prop{};
    if(hipGetDeviceProperties(&prop,0)==hipSuccess) {
        LUID luid{};
        static_assert(sizeof(luid)==sizeof(prop.luid));
        std::memcpy(&luid,prop.luid,sizeof(luid));
        HMODULE modDxcore=GetModuleHandleW(L"dxcore.dll");
        bool carregouDxcore=false;
        if(!modDxcore) {
            modDxcore=LoadLibraryW(L"dxcore.dll");
            carregouDxcore=(modDxcore!=nullptr);
        }
        using FnFactory=HRESULT(WINAPI*)(REFIID,void**);
        auto fnFactory=modDxcore
            ? reinterpret_cast<FnFactory>(GetProcAddress(modDxcore,"DXCoreCreateAdapterFactory"))
            : nullptr;
        if(fnFactory) {
            IDXCoreAdapterFactory* fabrica=nullptr;
            if(SUCCEEDED(fnFactory(__uuidof(IDXCoreAdapterFactory),reinterpret_cast<void**>(&fabrica))) && fabrica) {
                IDXCoreAdapter* adaptador=nullptr;
                const HRESULT hrAd=fabrica->GetAdapterByLuid(luid,&adaptador);
                fabrica->Release();
                if(SUCCEEDED(hrAd) && adaptador) {
                    DXCoreAdapterMemoryBudgetNodeSegmentGroup grpLocal{0,DXCoreSegmentGroup::Local};
                    DXCoreAdapterMemoryBudget orcLocal{};
                    const HRESULT hrLocal=adaptador->QueryState(
                        DXCoreAdapterState::AdapterMemoryBudget,
                        sizeof(grpLocal),&grpLocal,sizeof(orcLocal),&orcLocal);
                    DXCoreAdapterMemoryBudgetNodeSegmentGroup grpNonLocal{0,DXCoreSegmentGroup::NonLocal};
                    DXCoreAdapterMemoryBudget orcNonLocal{};
                    const HRESULT hrNonLocal=adaptador->QueryState(
                        DXCoreAdapterState::AdapterMemoryBudget,
                        sizeof(grpNonLocal),&grpNonLocal,sizeof(orcNonLocal),&orcNonLocal);
                    uint64_t dedicada=0;
                    const bool temDedicada=SUCCEEDED(adaptador->GetProperty(
                        DXCoreAdapterProperty::DedicatedAdapterMemory,sizeof(dedicada),&dedicada));
                    adaptador->Release();
                    MEMORYSTATUSEX ms{};
                    ms.dwLength=sizeof(ms);
                    const bool temPhys=(GlobalMemoryStatusEx(&ms)!=0);
                    const bool temNonLocal=(SUCCEEDED(hrNonLocal) && orcNonLocal.budget>0);
                    if(SUCCEEDED(hrLocal) && (orcLocal.budget>0 || temNonLocal)) {
                        const uint64_t usoLocal=orcLocal.currentUsage;
                        const uint64_t folgaLocal=(orcLocal.budget>usoLocal) ? (orcLocal.budget-usoLocal) : 0ull;
                        if(temNonLocal) {
                            const uint64_t usoNonLocal=orcNonLocal.currentUsage;
                            const uint64_t folgaNonLocal=(orcNonLocal.budget>usoNonLocal)
                                ? (orcNonLocal.budget-usoNonLocal)
                                : 0ull;
                            const uint64_t folgaCompartilhada=temPhys
                                ? std::min<uint64_t>(folgaNonLocal,uint64_t(ms.ullAvailPhys))
                                : folgaNonLocal;
                            livreOut=folgaLocal+folgaCompartilhada;
                            totalOut=orcLocal.budget+orcNonLocal.budget;
                        } else {
                            uint64_t folga=folgaLocal;
                            if(temPhys) {
                                const uint64_t folgaDed=(temDedicada && dedicada>usoLocal) ? (dedicada-usoLocal) : 0ull;
                                const uint64_t folgaFisica=folgaDed+uint64_t(ms.ullAvailPhys);
                                folga=std::min<uint64_t>(folga,folgaFisica);
                            }
                            livreOut=folga;
                            totalOut=orcLocal.budget;
                        }
                        viaDXCoreOut=true;
                    }
                }
            }
        }
        if(carregouDxcore && modDxcore) FreeLibrary(modDxcore);
    } else {
        (void)hipGetLastError();
    }
    if(viaDXCoreOut) return true;
#endif
    size_t livre=0,total=0;
    const bool hipOk=(hipMemGetInfo(&livre,&total)==hipSuccess && total>0 && livre<=total);
    if(!hipOk) (void)hipGetLastError();
#if !defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
    // Em APUs unificadas Linux (RDNA 3.5 gfx1150/gfx1151/gfx1152), a particao VRAM fixa da BIOS pode ser pequena
    // (ex.: 512 MiB..16 GiB) enquanto a maior parte das alocacoes HIP vai para GTT (limitado por ttm.pages_limit /
    // amdgpu.gttsize e MemAvailable). Casa primeiro o BDF PCI do dispositivo HIP 0 para ignorar dGPUs discretas.
    {
        uint64_t memAvail=0,gttTotal=0,gttUsed=0,vramTotal=0,vramUsed=0;
        {
            std::ifstream fmem("/proc/meminfo");
            std::string ln;
            while(std::getline(fmem,ln)) {
                unsigned long long kb=0;
                if(ln.rfind("MemAvailable:",0)==0 && std::sscanf(ln.c_str()+13,"%llu",&kb)==1) {
                    memAvail=uint64_t(kb)*1024ull;
                    break;
                }
            }
        }
        hipDeviceProp_t propLnx{};
        const bool temPropLnx=(hipGetDeviceProperties(&propLnx,0)==hipSuccess);
        if(!temPropLnx) (void)hipGetLastError();
        char pciAlvo[32]{};
        if(temPropLnx) {
            std::snprintf(pciAlvo,sizeof(pciAlvo),"%04x:%02x:%02x.",
                          unsigned(propLnx.pciDomainID)&0xFFFFu,
                          unsigned(propLnx.pciBusID)&0xFFu,
                          unsigned(propLnx.pciDeviceID)&0xFFu);
        }
        std::error_code ec;
        const std::filesystem::path raizDrm("/sys/class/drm");
        if(std::filesystem::is_directory(raizDrm,ec)) {
            std::vector<std::filesystem::path> cartoes;
            for(const auto& ent:std::filesystem::directory_iterator(raizDrm,ec)) {
                if(ec) break;
                const std::string nome=ent.path().filename().string();
                if(nome.rfind("card",0)!=0 || nome.find('-')!=std::string::npos) continue;
                cartoes.push_back(ent.path());
            }
            std::sort(cartoes.begin(),cartoes.end());
            bool achouFallback=false;
            uint64_t fbVramTotal=0,fbVramUsed=0,fbGttTotal=0,fbGttUsed=0;
            bool casouBdf=false;
            for(const auto& cartao:cartoes) {
                const auto dev=cartao/"device";
                std::ifstream fv(dev/"vendor");
                std::string vendor;
                if(!(fv>>vendor) || (vendor!="0x1002" && vendor!="0X1002")) continue;
                uint64_t cVramTotal=0,cVramUsed=0,cGttTotal=0,cGttUsed=0;
                auto lerU64=[&](const char* arq,uint64_t& dst) {
                    std::ifstream f(dev/arq);
                    unsigned long long v=0;
                    if(f>>v) dst=uint64_t(v);
                };
                lerU64("mem_info_vram_total",cVramTotal);
                lerU64("mem_info_vram_used",cVramUsed);
                lerU64("mem_info_gtt_total",cGttTotal);
                lerU64("mem_info_gtt_used",cGttUsed);
                if(cVramTotal==0 && cGttTotal==0) continue;
                if(!achouFallback) {
                    achouFallback=true;
                    fbVramTotal=cVramTotal;fbVramUsed=cVramUsed;
                    fbGttTotal=cGttTotal;fbGttUsed=cGttUsed;
                }
                if(temPropLnx) {
                    std::ifstream fue(dev/"uevent");
                    std::string linha;
                    while(std::getline(fue,linha)) {
                        if(linha.rfind("PCI_SLOT_NAME=",0)!=0) continue;
                        std::string slot=linha.substr(14);
                        for(char& ch:slot) ch=char(std::tolower(static_cast<unsigned char>(ch)));
                        if(slot.rfind(pciAlvo,0)==0) {
                            vramTotal=cVramTotal;vramUsed=cVramUsed;
                            gttTotal=cGttTotal;gttUsed=cGttUsed;
                            casouBdf=true;
                            break;
                        }
                    }
                    if(casouBdf) break;
                }
            }
            if(!casouBdf && achouFallback) {
                vramTotal=fbVramTotal;vramUsed=fbVramUsed;
                gttTotal=fbGttTotal;gttUsed=fbGttUsed;
            }
        }
        if(vramTotal>0 || gttTotal>0) {
            const uint64_t livreVram=(vramTotal>vramUsed) ? (vramTotal-vramUsed) : 0ull;
            const uint64_t livreGtt=(gttTotal>gttUsed) ? (gttTotal-gttUsed) : 0ull;
            const uint64_t folgaGtt=(memAvail>0) ? std::min<uint64_t>(livreGtt,memAvail) : livreGtt;
            const uint64_t folgaUnif=livreVram+folgaGtt;
            const uint64_t totalUnif=vramTotal+gttTotal;
            if(hipOk && uint64_t(livre)>folgaUnif) {
                livreOut=uint64_t(livre);
                totalOut=uint64_t(total);
                return true;
            }
            if(folgaUnif>0) {
                livreOut=folgaUnif;
                totalOut=totalUnif;
                return true;
            }
        }
    }
#endif
    if(hipOk && livre>0) {
        livreOut=uint64_t(livre);
        totalOut=uint64_t(total);
        return true;
    }
    return false;
}

/**
 * Dimensiona o nível quente pela memória livre real da GPU.
 *
 * @param reserva bytes a deixar livres (2 GiB)
 * @param desejadas linhas do molde: o máximo que o nível quente usa
 * @param minimas linhas de que um passo precisa
 * @return ContaNivelQuente a conta, com S = min(desejadas, o que cabe)
 * @throws std::runtime_error: consulta de memória indisponível, desejadas < minimas ou memória livre menor que a
 *   reserva mais as linhas mínimas (mensagem_falta_memoria)
 * @llmdoc Chamar depois de ligar o programa inteiro (pesos, buffers próprios, estado), para a memória livre ser a real.
 *   Só consulta (consultar_folga_gpu_real); não aloca.
 */
inline ContaNivelQuente dimensionar_nivel_quente(uint64_t reserva,uint64_t desejadas,uint64_t minimas) {
    if(desejadas<minimas)
        throw std::runtime_error("hot tier: "+std::to_string(desejadas)+" rows requested, below the minimum of one step ("+
                                 std::to_string(minimas)+")");
    uint64_t livre=0,total=0;
    bool viaDXCore=false;
    if(!consultar_folga_gpu_real(livre,total,viaDXCore))
        throw std::runtime_error("hot tier: GPU free memory query unavailable (DXCore/hipMemGetInfo)");
    const uint64_t cabem=livre>reserva ? (livre-reserva)/LARGURA : 0;
    if(cabem<minimas) throw std::runtime_error(mensagem_falta_memoria(reserva+minimas*LARGURA,livre));
    const uint64_t linhas=std::min(desejadas,cabem);
    return {livre,reserva,desejadas,linhas,linhas*LARGURA};
}

/**
 * Fonte do kernel de gravação do passo (hiprtc).
 *
 * @llmdoc engram_gravar_passo(staging, faltas, n, tabela, quente, ids, slots): uma volta por grupo de 16 B. Os
 *   faltas·10 primeiros grupos são as linhas do staging (linha j nos bytes [160·j, 160·j + 160)), gravadas no slot
 *   destinos[j] (I32 logo depois das linhas) do nível quente; com ids não nulo, mais 3·n palavras de 4 B a partir do
 *   byte `tabela` do staging: as 2·n dos ids I64 e as n dos slots I32 da tabela do passo. Só cópia de bytes.
 *   engram_gravar_passo_adiado(staging, pedido, volta, n, quente, ids, slots) faz a mesma cópia, mas é lançado antes de o
 *   HOST saber o que gravar: espera o HOST publicar `volta` no pedido e só então lê dele as faltas e o byte da tabela.
 *   Passado o prazo, sai e marca o pedido como anulado, para a GPU nunca ficar presa a um HOST que parou. Os grupos vencem
 *   cada um por si; basta um para o passo não valer.
 */
inline constexpr const char* FONTE_GRAVAR_PASSO = R"(
struct alignas(16) Grupo { unsigned x, y, z, w; };
struct Pedido { unsigned volta, faltas, anulado, reservado; unsigned long long tabela; };
__device__ __forceinline__ void gravar(const unsigned char* staging, unsigned faltas, unsigned n,
                                       unsigned long long tabela, unsigned char* quente, unsigned* ids,
                                       unsigned* slots) {
    constexpr unsigned GRUPOS_LINHA = ENGRAM_LARGURA_BYTES / 16u;
    const unsigned grupos = faltas * GRUPOS_LINHA;
    const unsigned total = grupos + (ids ? 3u * n : 0u);
    const unsigned* destinos = reinterpret_cast<const unsigned*>(staging + (unsigned long long)(ENGRAM_LARGURA_BYTES) * faltas);
    const unsigned* palavras = reinterpret_cast<const unsigned*>(staging + tabela);
    for (unsigned g = blockIdx.x * blockDim.x + threadIdx.x; g < total; g += gridDim.x * blockDim.x) {
        if (g < grupos) {
            *reinterpret_cast<Grupo*>(quente + (unsigned long long)(ENGRAM_LARGURA_BYTES) * destinos[g / GRUPOS_LINHA] + 16u * (g % GRUPOS_LINHA)) =
                reinterpret_cast<const Grupo*>(staging)[g];
        } else {
            const unsigned w = g - grupos;
            if (w < 2u * n) ids[w] = palavras[w]; else slots[w - 2u * n] = palavras[w];
        }
    }
}
extern "C" __global__ void engram_gravar_passo(const unsigned char* staging, unsigned faltas, unsigned n,
                                               unsigned long long tabela, unsigned char* quente, unsigned* ids,
                                               unsigned* slots) {
    gravar(staging, faltas, n, tabela, quente, ids, slots);
}
extern "C" __global__ void engram_gravar_passo_adiado(const unsigned char* staging, Pedido* pedido, unsigned volta,
                                                      unsigned n, unsigned char* quente, unsigned* ids, unsigned* slots) {
    constexpr unsigned long long PRAZO = 20000000ull;  // 200 ms no relogio de 100 MHz
    __shared__ bool entregue;
    if (threadIdx.x == 0) {
        const unsigned long long inicio = __builtin_readsteadycounter();
        bool ok;
        while (!(ok = __hip_atomic_load(&pedido->volta, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == volta) &&
               __builtin_readsteadycounter() - inicio < PRAZO) __builtin_amdgcn_s_sleep(1);
        if (!ok) __hip_atomic_store(&pedido->anulado, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        entregue = ok;
    }
    __syncthreads();
    if (!entregue) return;
    gravar(staging, pedido->faltas, n, pedido->tabela, quente, ids, slots);
}
)";

/** Módulo hiprtc da gravação do passo e se ele já foi descarregado (só o motor em DLL descarrega). */
struct ModuloGravarPasso {
    hipModule_t modulo=nullptr;  ///< carregado por funcao_gravar_passo
    bool descarregado=false;     ///< descarregar_gravar_passo já rodou neste carregamento da DLL
};

/**
 * Estado único do módulo da gravação do passo.
 *
 * @return ModuloGravarPasso& estado (static local)
 * @llmdoc No exe vive até o fim do processo; na DLL do motor (residente) vive até o FreeLibrary, e o módulo HIP
 *   precisa ser descarregado antes por descarregar_gravar_passo, senão cada troca deixa um módulo carregado no runtime.
 */
inline ModuloGravarPasso& modulo_gravar_passo() { static ModuloGravarPasso m; return m; }

/**
 * Kernel de gravação do passo, compilado por hiprtc na primeira chamada do processo.
 *
 * @return hipFunction_t engram_gravar_passo para a arquitetura do dispositivo atual
 * @throws std::runtime_error: falha do hiprtc (com o log da compilação) ou do carregamento do módulo; chamada depois de
 *   descarregar_gravar_passo
 * @llmdoc Compila para o gcnArchName do dispositivo atual, carrega com hipModuleLoadData e guarda o módulo em
 *   modulo_gravar_passo (static local: uma compilação por processo ou por carregamento da DLL do motor; falha não fica
 *   guardada, a próxima chamada tenta de novo). O host fino é C++ de host (sem código de device no .cpp), por isso o
 *   kernel não vem do hipcc.
 */
inline hipFunction_t funcao_gravar_passo() {
    if(modulo_gravar_passo().descarregado)
        throw std::runtime_error("Engram step write: module already unloaded in this engine load");
    static const hipFunction_t funcao=[] {
        int dispositivo=0;
        hipDeviceProp_t pr{};
        if(hipGetDevice(&dispositivo)!=hipSuccess || hipGetDeviceProperties(&pr,dispositivo)!=hipSuccess)
            throw std::runtime_error("Engram step write: HIP device unavailable");
        hiprtcProgram programa=nullptr;
        if(hiprtcCreateProgram(&programa,FONTE_GRAVAR_PASSO,"engram_gravar_passo.hip",0,nullptr,nullptr)!=HIPRTC_SUCCESS)
            throw std::runtime_error("hiprtcCreateProgram of the Engram step write");
        const std::string arquitetura=std::string("--offload-arch=")+pr.gcnArchName;
        const std::string def_largura=std::string("-DENGRAM_LARGURA_BYTES=")+std::to_string(LARGURA)+"u";
        const char* opcoes[]={arquitetura.c_str(),"-O3",def_largura.c_str()};
        const hiprtcResult r=hiprtcCompileProgram(programa,3,opcoes);
        std::string log;
        size_t tamanho=0;
        if(hiprtcGetProgramLogSize(programa,&tamanho)==HIPRTC_SUCCESS && tamanho>1) {
            log.resize(tamanho);
            if(hiprtcGetProgramLog(programa,log.data())!=HIPRTC_SUCCESS) log="(log unavailable)";
        }
        std::vector<char> codigo;
        if(r==HIPRTC_SUCCESS && hiprtcGetCodeSize(programa,&tamanho)==HIPRTC_SUCCESS && tamanho) {
            codigo.resize(tamanho);
            if(hiprtcGetCode(programa,codigo.data())!=HIPRTC_SUCCESS) codigo.clear();
        }
        hiprtcDestroyProgram(&programa);
        if(codigo.empty())
            throw std::runtime_error(std::string("hiprtc of the Engram step write (")+hiprtcGetErrorString(r)+"): "+log);
        hipModule_t modulo=nullptr;
        hipFunction_t f=nullptr;
        if(hipModuleLoadData(&modulo,codigo.data())!=hipSuccess || hipModuleGetFunction(&f,modulo,"engram_gravar_passo")!=hipSuccess)
            throw std::runtime_error("hipModuleLoadData/hipModuleGetFunction of the Engram step write");
        modulo_gravar_passo().modulo=modulo;
        return f;
    }();
    return funcao;
}

/**
 * Kernel da gravação adiada, do mesmo módulo de funcao_gravar_passo.
 *
 * @return hipFunction_t engram_gravar_passo_adiado
 * @throws std::runtime_error os de funcao_gravar_passo ou kernel ausente do módulo
 */
inline hipFunction_t funcao_gravar_passo_adiado() {
    (void)funcao_gravar_passo();
    hipFunction_t f=nullptr;
    if(hipModuleGetFunction(&f,modulo_gravar_passo().modulo,"engram_gravar_passo_adiado")!=hipSuccess)
        throw std::runtime_error("hipModuleGetFunction of the deferred Engram write");
    return f;
}

/**
 * Descarrega o módulo hiprtc da gravação do passo (fim da troca do motor em DLL).
 *
 * @return bool true se havia módulo carregado e ele foi descarregado; false se o motor não chegou a compilar o kernel
 * @throws std::runtime_error: hipModuleUnload recusado
 * @llmdoc Só a DLL do motor chama, depois de a sessão e o nível quente terem sido destruídos e com o dispositivo
 *   sincronizado. Depois dela, funcao_gravar_passo recusa (o static da função guarda um handle que deixou de valer).
 */
inline bool descarregar_gravar_passo() {
    auto& m=modulo_gravar_passo();
    m.descarregado=true;
    if(!m.modulo) return false;
    const hipError_t r=hipModuleUnload(m.modulo);
    m.modulo=nullptr;
    if(r!=hipSuccess)
        throw std::runtime_error(std::string("hipModuleUnload of the Engram step write: ")+hipGetErrorString(r));
    return true;
}

/** Nível quente: linhas FP8 residentes na GPU com diretório LRU no host. */
class NivelQuente {
public:
    /**
     * Monta o diretório sobre o banco da GPU que a sessão alocou.
     *
     * @param capacidade S slots (linhas de 160 B)
     * @param linhas_logicas linhas lógicas da tabela (tamanho do mapa direto)
     * @param gpu banco FP8 [S][160] na GPU, já zerado e de quem chama
     * @param stagings vagas da sessão; o anel tem um lugar por vaga, e no mínimo STAGINGS_PREFILL
     * @throws std::runtime_error: capacidade 0 ou ≥ 2³¹ (o slot do device é I32), linhas, banco ou stagings inválidos,
     *   falha do hiprtc no kernel de gravação do passo ou falha da memória fixada, já com o que foi alocado liberado
     * @llmdoc O mapa direto custa 4 B por linha lógica (1,28 GB com a tabela inteira), e cada slot custa 16 B no host.
     *   O anel de stagings e eventos evita que uma vaga, ou um sub-bloco do prefill, espere a gravação do anterior. Cada
     *   lugar nasce com o tamanho do pior sub-bloco (4,7 MB com linhas de 128 B), para o pedido não alocar memória fixada.
     */
    NivelQuente(uint64_t capacidade,uint64_t linhas_logicas,uint8_t* gpu,size_t stagings):cap_(capacidade),gpu_(gpu) {
        if(!gpu) throw std::runtime_error("hot tier: null GPU bank");
        if(!capacidade || capacidade>=0x7fffffffull) throw std::runtime_error("hot tier: capacity outside [1, 2^31)");
        if(linhas_logicas>=SEM_SLOT) throw std::runtime_error("hot tier: logical rows beyond u32 id");
        if(stagings<1 || stagings>16) throw std::runtime_error("hot tier: stagings outside [1, 16]");
        anel_.resize(std::max(stagings,STAGINGS_PREFILL));
        mapa_.assign(linhas_logicas,SEM_SLOT);
        id_.assign(capacidade,SEM_SLOT); anterior_.assign(capacidade,SEM_SLOT); proximo_.assign(capacidade,SEM_SLOT);
        passo_.assign(capacidade,0);
        gravar_=funcao_gravar_passo();
        gravar_adiado_=funcao_gravar_passo_adiado();
        try {
            verificar(hipHostMalloc(reinterpret_cast<void**>(&pedido_),sizeof(PedidoAdiado),hipHostMallocMapped|hipHostMallocCoherent),
                      "hipHostMalloc of the deferred Engram write");
            *pedido_=PedidoAdiado{};
            verificar(hipHostGetDevicePointer(reinterpret_cast<void**>(&pedido_gpu_),pedido_,0),
                      "hipHostGetDevicePointer of the deferred Engram write");
            for(size_t i=0;i<anel_.size();++i) reservar_staging_slot(i,bytes_staging(size_t(TOKENS_SUBBLOCO)*CABECAS,true));
        } catch(...) { liberar();throw; }
    }
    NivelQuente(const NivelQuente&)=delete;
    NivelQuente& operator=(const NivelQuente&)=delete;
    /** Libera os stagings fixados do anel e os eventos.
     * @return void
     * @llmdoc Os passos estão em liberar, que o construtor também usa quando falha.
     */
    ~NivelQuente() { liberar(); }

    /**
     * Consulta somente leitura se um id global já reside no nível quente.
     *
     * @param id id global da tabela PLE
     * @return bool true se já existe slot válido no diretório HOST
     * @llmdoc Chamada apenas na thread dona antes de despachar prefetch/leitura, sem mutar LRU.
     */
    bool contem(int64_t id) const noexcept {
        return id >= 0 && uint64_t(id) < mapa_.size() && mapa_[size_t(id)] != SEM_SLOT;
    }

    /** @return uint8_t* buffer FP8 [S][160] na GPU (o a3 do gather Engram)
     * @llmdoc Endereço emprestado com a vida do dono do nível quente.
     */
    uint8_t* linhas_gpu() const { return gpu_; }
    /** @return uint64_t S slots
     * @llmdoc Capacidade real admitida na construção, sem reduzir o orçamento.
     */
    uint64_t capacidade() const { return cap_; }
    /** @return uint64_t número do último passo resolvido (0 antes do primeiro) */
    uint64_t passo_atual() const { return passo_atual_; }
    /**
     * Protege do despejo as linhas usadas de um passo em diante.
     *
     * @param passo passo mais antigo cuja tabela ainda vai ser lida por um lançamento, ou SEM_PASSO sem nenhuma pendente
     * @return void
     * @llmdoc Quem prepara tabelas de várias vagas antes do lançamento conjunto chama com o passo mais antigo pendente:
     *   efetivar_no_fluxo nunca entrega o slot de uma linha dele a outra linha.
     */
    void proteger_desde(uint64_t passo) { protegido_desde_=passo; }
    static constexpr uint64_t SEM_PASSO=UINT64_MAX;  ///< nenhum passo protegido
    /**
     * Lança a gravação de um passo cujos ids o HOST ainda não conhece.
     *
     * @param n ids do passo
     * @param ids_gpu destino I64 [n] na GPU
     * @param slots_gpu destino I32 [n] na GPU
     * @param fluxo stream do consumidor (o stream nulo é válido)
     * @return void
     * @throws std::runtime_error: outra gravação adiada em aberto, escritas pendentes em outro stream, passo maior que uma
     *   gravação adiada, objeto envenenado ou falha HIP
     * @llmdoc A GPU espera a entrega (entregar_adiada) dentro do lançamento. Quem abre tem de entregar ou desistir
     *   (desistir_adiada) antes de qualquer espera pelo que está atrás dela na fila. O lugar do anel fica reservado, e
     *   nenhum outro preparo pode vir no meio.
     */
    void abrir_adiada(size_t n,int64_t* ids_gpu,int32_t* slots_gpu,hipStream_t fluxo) {
        if(envenenado_) throw std::runtime_error("hot tier poisoned by previous HIP failure: the directory is not reliable");
        if(adiada_.aberta) throw std::runtime_error("hot tier: deferred write already open");
        if(!n || n>IDS_ADIADA_MAX || !ids_gpu || !slots_gpu)
            throw std::runtime_error("hot tier: deferred write outside the contract");
        const bool algum_pendente=std::any_of(anel_.begin(),anel_.end(),[](const EntradaStaging& s) { return s.pendente; });
        if(algum_pendente && ultimo_fluxo_pendente_!=fluxo)
            throw std::runtime_error("hot tier: pending writes on another stream");
        const size_t idx=proximo_slot_;
        reservar_staging_slot(idx,bytes_staging(n,true));
        concluir_slot(idx);
        EntradaStaging& s=anel_[idx];
        if(!s.evento)
            verificar(hipEventCreateWithFlags(&s.evento,hipEventDisableTiming),"hipEventCreateWithFlags of the Engram write on the stream");
        pedido_->anulado=0u;  // o último verify que o lê já terminou
        const uint32_t volta=pedido_->volta+1u;
        uint8_t* staging_gpu=s.gpu;
        uint8_t* quente=gpu_;
        uint32_t volta32=volta,n32=uint32_t(n);
        uint32_t* ids32=reinterpret_cast<uint32_t*>(ids_gpu);
        uint32_t* slots32=reinterpret_cast<uint32_t*>(slots_gpu);
        void* args[]={&staging_gpu,&pedido_gpu_,&volta32,&n32,&quente,&ids32,&slots32};
        const uint32_t blocos=uint32_t((n*(LARGURA/16)+3*n+255)/256);
        verificar(hipModuleLaunchKernel(gravar_adiado_,blocos,1,1,256,1,1,0,fluxo,args,nullptr),
                  "hipModuleLaunchKernel of the deferred Engram write");
        adiada_={true,idx,n,volta};
        const hipError_t r=hipEventRecord(s.evento,fluxo);
        if(r!=hipSuccess) { envenenado_=true;desistir_adiada(); }
        verificar(r,"hipEventRecord of the Engram step write on the stream");
        s.pendente=true;
        ultimo_fluxo_pendente_=fluxo;
    }
    /**
     * Entrega à GPU o passo da gravação adiada: lê as faltas, atualiza o diretório e publica o pedido.
     *
     * @param ids ids globais do passo, na quantidade de abrir_adiada
     * @param n quantidade
     * @param tabela tabela FP8 (fonte das faltas)
     * @return void
     * @throws std::runtime_error: sem gravação aberta, quantidade diferente ou os de preparar e do diretório; a GPU
     *   continua esperando, e o chamador desiste (desistir_adiada)
     */
    void entregar_adiada(const int64_t* ids,size_t n,const TabelaPLE& tabela) {
        if(!adiada_.aberta || adiada_.n!=n) throw std::runtime_error("hot tier: delivery without a matching deferred write");
        EntradaStaging& s=anel_[adiada_.indice];
        s.pendente=false;  // a gravação em voo é a que espera esta entrega: o staging está livre
        PreparoResolver p;
        std::vector<int32_t> slots(n);
        try {
            p=preparar_no_slot(ids,n,tabela,true,adiada_.indice);
            efetivar_diretorio(p,ids,n,slots.data(),true);
        } catch(...) { s.pendente=true;throw; }
        s.pendente=true;++s.geracao;
        proximo_slot_=(adiada_.indice+1)%anel_.size();
        pedido_->faltas=uint32_t(p.ids_faltas.size());pedido_->tabela=p.inicio_tabela;
        adiada_.aberta=false;
        __atomic_store_n(&pedido_->volta,adiada_.volta,__ATOMIC_RELEASE);
    }
    /**
     * Solta a GPU de uma gravação adiada que não vai ter entrega.
     * @return void
     * @throws Não lança.
     * @llmdoc Envenena o nível quente: a tabela do passo fica com o que estiver no staging, e o que foi lançado atrás dela não
     *   tem resultado válido. Sem gravação aberta não faz nada.
     */
    void desistir_adiada() noexcept {
        if(!adiada_.aberta) return;
        envenenado_=true;adiada_.aberta=false;
        std::memset(anel_[adiada_.indice].host,0,adiada_.n*12);
        pedido_->faltas=0;pedido_->tabela=0;
        __atomic_store_n(&pedido_->volta,adiada_.volta,__ATOMIC_RELEASE);
    }
    /**
     * Diz, com o lote já concluído, se a GPU desistiu de esperar a última gravação adiada.
     * @return bool verdadeiro quando o que foi lançado atrás dela não vale e o passo tem de ser refeito
     * @throws Não lança.
     */
    bool adiada_vencida() const noexcept { return __atomic_load_n(&pedido_->anulado,__ATOMIC_ACQUIRE)!=0u; }
    /**
     * Grava as linhas e a tabela da gravação adiada que venceu, com a entrega que chegou tarde.
     *
     * @param ids_gpu destino I64 [n] na GPU, o de abrir_adiada
     * @param slots_gpu destino I32 [n] na GPU, o de abrir_adiada
     * @param fluxo stream do consumidor
     * @return void
     * @throws std::runtime_error falha HIP (envenena)
     * @llmdoc O staging e o diretório estão prontos desde a entrega; só falta a GPU copiar. Contrato do chamador: o lote da
     *   gravação vencida terminou, e nenhum outro preparo veio no meio. Desfaz a anulação antes de lançar.
     */
    void regravar_adiada(int64_t* ids_gpu,int32_t* slots_gpu,hipStream_t fluxo) {
        pedido_->anulado=0u;
        lancar_gravacao(anel_[adiada_.indice],pedido_->faltas,adiada_.n,pedido_->tabela,ids_gpu,slots_gpu,fluxo);
    }
    /** @return const uint32_t* endereço GPU da marca de passo anulado, válido enquanto o nível quente existir */
    const uint32_t* anulado_gpu() const noexcept { return &pedido_gpu_->anulado; }
    /** @llmdoc Fase 1 do resolver concluída sem mutar o diretório: faltas em ordem de id e linhas já no staging. */
    struct PreparoResolver {
        const int64_t* ids=nullptr;      ///< ids do passo planejado (identidade conferida no efetivar)
        size_t n=0;
        bool com_tabela=false;           ///< a tabela do passo vai para a GPU
        uint64_t passo=0;                ///< passo_atual_ no planejamento: outro resolver no meio invalida o preparo
        uint64_t inicio_tabela=0;        ///< byte da tabela do passo no staging
        size_t indice_staging=0;         ///< slot do anel usado neste preparo
        uint64_t geracao_staging=0;      ///< geração do slot no planejamento (detecta reuso/realocação)
        std::vector<int64_t> ids_faltas; ///< ids ausentes, em ordem crescente (ordem das linhas no staging)
    };

    /**
     * Reserva o staging do pior caso do próximo preparo do prefill grande.
     * @param n ids do bloco
     * @param com_tabela a tabela do passo vai para a GPU
     * @return void
     * @throws std::runtime_error: objeto envenenado, bloco grande demais ou alocação recusada
     */
    void reservar_preparo(size_t n,bool com_tabela) {
        if(envenenado_) throw std::runtime_error("hot tier poisoned by previous HIP failure: the directory is not reliable");
        if(n>=(1ull<<28)) throw std::runtime_error("hot tier: step beyond the write's u32 indices");
        reservar_staging_slot(proximo_slot_,bytes_staging(n,com_tabela));
    }

    /**
     * Fase 1 do resolver no próximo lugar do anel, o que reservar_preparo reservou.
     * @param ids ids globais do bloco
     * @param n quantidade
     * @param tabela tabela FP8
     * @param com_tabela a tabela do passo vai para a GPU
     * @return PreparoResolver
     * @throws std::runtime_error os de preparar_no_slot
     * @llmdoc efetivar_no_fluxo avança o anel. Num lugar só, a leitura de um sub-bloco esperaria a placa rodar a camada 0
     *   de toda a chamada até a gravação do sub-bloco anterior.
     */
    PreparoResolver preparar(const int64_t* ids,size_t n,const TabelaPLE& tabela,bool com_tabela) {
        return preparar_no_slot(ids,n,tabela,com_tabela,proximo_slot_);
    }

    /**
     * Fase 1 do resolver gravando no slot `idx` do anel de stagings.
     *
     * @param ids ids globais do passo
     * @param n quantidade
     * @param tabela tabela FP8
     * @param com_tabela a tabela do passo vai para a GPU
     * @param idx índice do slot no anel [0, anel_.size())
     * @return PreparoResolver
     * @throws std::runtime_error os de preparar ou índice de slot fora do anel
     * @llmdoc Aguarda somente `anel_[idx].evento` quando pendente, evitando stalls entre vagas no B4.
     */
    PreparoResolver preparar_no_slot(const int64_t* ids,size_t n,const TabelaPLE& tabela,bool com_tabela,size_t idx) {
        if(envenenado_) throw std::runtime_error("hot tier poisoned by previous HIP failure: the directory is not reliable");
        if(idx>=anel_.size()) throw std::runtime_error("hot tier: staging slot index outside the ring");
        aguardar_slot(idx);
        if(n>=(1ull<<28)) throw std::runtime_error("hot tier: step beyond the write's u32 indices");
        if(com_tabela && !n) throw std::runtime_error("hot tier: empty step table");
        for(size_t i=0;i<n;++i)
            if(ids[i]<0 || uint64_t(ids[i])>=mapa_.size()) throw std::runtime_error("hot tier: id outside the table "+std::to_string(ids[i]));
        PreparoResolver p;
        p.ids=ids;p.n=n;p.com_tabela=com_tabela;p.passo=passo_atual_;
        p.indice_staging=idx;
        if(n<=256u) {
            int64_t buf_dist[256];
            std::memcpy(buf_dist,ids,n*sizeof(int64_t));
            std::sort(buf_dist,buf_dist+n);
            int64_t* fim_dist=std::unique(buf_dist,buf_dist+n);
            const size_t n_dist=size_t(fim_dist-buf_dist);
            if(n_dist>cap_) throw std::runtime_error("hot tier smaller than the step's distinct rows");
            for(size_t i=0;i<n_dist;++i) {
                const int64_t id=buf_dist[i];
                if(mapa_[size_t(id)]==SEM_SLOT) p.ids_faltas.push_back(id);
            }
        } else {
            // Bloco do prefill: ids[token·CABECAS + cabeça], e cada cabeça tem a sua faixa contígua da tabela. Ordenar as
            // cabeças em paralelo e juntá-las na ordem dá a mesma lista que ordenar o bloco inteiro.
            if(n%CABECAS) throw std::runtime_error("hot tier: step ids are not rows of all heads");
            std::array<std::vector<int64_t>,CABECAS> faltas;
            std::array<size_t,CABECAS> quantos{};
            auto planejar_cabeca=[&](size_t c) {
                std::vector<int64_t> da_cabeca(n/CABECAS);
                for(size_t j=0;j<da_cabeca.size();++j) da_cabeca[j]=ids[j*CABECAS+c];
                std::sort(da_cabeca.begin(),da_cabeca.end());
                da_cabeca.erase(std::unique(da_cabeca.begin(),da_cabeca.end()),da_cabeca.end());
                quantos[c]=da_cabeca.size();
                const auto& k=tabela.constantes();
                if(da_cabeca.front()<k.deslocamentos[c] || da_cabeca.back()>=k.deslocamentos[c]+k.tamanhos[c])
                    throw std::runtime_error("hot tier: id outside the rows of its head");
                for(const int64_t id:da_cabeca) if(mapa_[size_t(id)]==SEM_SLOT) faltas[c].push_back(id);
            };
            tabela.executar_lotes(CABECAS,CABECAS-1,planejar_cabeca);
            if(std::accumulate(quantos.begin(),quantos.end(),size_t(0))>cap_)
                throw std::runtime_error("hot tier smaller than the step's distinct rows");
            for(const auto& da_cabeca:faltas) p.ids_faltas.insert(p.ids_faltas.end(),da_cabeca.begin(),da_cabeca.end());
        }
        const size_t f=p.ids_faltas.size();
        p.inicio_tabela=(uint64_t(f)*(LARGURA+4)+15)/16*16;  // linhas [f][160], destinos u32 [f], tabela
        if(f || com_tabela)
            reservar_staging_slot(idx,p.inicio_tabela+(com_tabela ? uint64_t(n)*12 : 0));
        p.geracao_staging=anel_[idx].geracao;
        if(f) tabela.ler_linhas(p.ids_faltas.data(),f,anel_[idx].host);
        return p;
    }

    /**
     * Resolve os ids de um passo sem parar a GPU: preparar seguido de efetivar_no_fluxo.
     *
     * @param ids ids globais do passo
     * @param n quantidade
     * @param slots saída [n]: slot de cada id
     * @param tabela tabela FP8 (fonte das faltas)
     * @param ids_gpu destino I64 [n] na GPU da tabela do passo, ou nullptr para não gravá-la
     * @param slots_gpu destino I32 [n] na GPU da tabela do passo, nulo junto com ids_gpu
     * @param fluxo stream do consumidor (o stream nulo é válido)
     * @return void
     * @throws std::runtime_error: os de preparar e os de efetivar_no_fluxo
     * @llmdoc Contrato do chamador em efetivar_no_fluxo.
     */
    void resolver_no_fluxo(const int64_t* ids,size_t n,int32_t* slots,const TabelaPLE& tabela,int64_t* ids_gpu,
                               int32_t* slots_gpu,hipStream_t fluxo) {
        if((ids_gpu==nullptr)!=(slots_gpu==nullptr))
            throw std::runtime_error("hot tier: step table with only one of the destinations");
        // O anel tem sempre STAGINGS_PREFILL lugares ou mais: rotacionar evita esperar a gravação do passo anterior.
        const size_t idx=proximo_slot_;
        const auto p=preparar_no_slot(ids,n,tabela,ids_gpu!=nullptr,idx);
        efetivar_no_fluxo(p,ids,n,slots,ids_gpu,slots_gpu,fluxo);
    }

    /**
     * Fases 2 e 3 do resolver sem parar a GPU: LRU no HOST e gravação enfileirada no fluxo do consumidor.
     *
     * @param p preparo devolvido por preparar para estes ids, sem outro resolver no meio
     * @param ids ids globais do passo (os mesmos do preparo)
     * @param n quantidade
     * @param slots saída [n]: slot de cada id
     * @param ids_gpu destino I64 [n] na GPU da tabela do passo, ou nullptr se o preparo não tem tabela
     * @param slots_gpu destino I32 [n] na GPU da tabela do passo, nulo junto com ids_gpu
     * @param fluxo stream do único consumidor do nível quente (a PLE do prefill); o stream nulo é válido e é o do
     *   prefill grande de produção (ConfiguracaoPrefill::fluxo)
     * @return void
     * @throws std::runtime_error: preparo de outra identidade ou passo, só um dos destinos da tabela nulo ou objeto
     *   envenenado (antes de mutar), cauda do passo ou de um passo protegido (envenena: o diretório já mudou) e falha HIP
     *   no lançamento ou na gravação do evento (envenena: o buffer da GPU pode ter ficado sem o dado dos slots já
     *   apontados)
     * @llmdoc Contrato do chamador: todo leitor anterior do nível quente ou da tabela do passo foi enfileirado em `fluxo`
     *   ou já terminou. A gravação entra em `fluxo` depois do trabalho já enfileirado e antes do consumidor enfileirado a
     *   seguir. (2) O LRU, sem nada que lance: primeiro todos os acertos do passo vão para a frente e ficam marcados com
     *   o passo; depois, na ordem do passo, acerto renova a posição e falta ocupa um slot nunca usado (em ordem
     *   crescente) ou o da cauda, que assim nunca é de um id deste passo (com ids distintos ≤ S, a cauda é a linha menos
     *   recente fora do passo; sem essa marcação prévia, uma falta despejaria um acerto ainda não visitado e o gather
     *   leria a linha errada nos dois slots); os slots de destino e, com destinos, a tabela do passo vão para o staging.
     *   (3) Um lançamento de engram_gravar_passo lê o staging direto da memória do host e grava as linhas e a tabela do
     *   passo. O HOST não espera: um evento marca o fim da gravação, e toda escrita seguinte no mesmo staging espera esse
     *   evento antes. Sem falta e sem tabela, nenhuma chamada HIP.
     */
    void efetivar_no_fluxo(const PreparoResolver& p,const int64_t* ids,size_t n,int32_t* slots,int64_t* ids_gpu,
                               int32_t* slots_gpu,hipStream_t fluxo) {
        if(envenenado_) throw std::runtime_error("hot tier poisoned by previous HIP failure: the directory is not reliable");
        if((ids_gpu==nullptr)!=(slots_gpu==nullptr))
            throw std::runtime_error("hot tier: step table with only one of the destinations");
        if(p.indice_staging>=anel_.size())
            throw std::runtime_error("hot tier: preparation with invalid staging index");
        EntradaStaging& slotSt=anel_[p.indice_staging];
        if(p.ids!=ids || p.n!=n || p.com_tabela!=(ids_gpu!=nullptr) || p.passo!=passo_atual_ ||
           p.geracao_staging!=slotSt.geracao)
            throw std::runtime_error("hot tier: preparation of another identity or with another resolver in between");
        const bool algum_pendente=std::any_of(anel_.begin(),anel_.end(),[](const EntradaStaging& s) { return s.pendente; });
        if(algum_pendente && ultimo_fluxo_pendente_!=fluxo)
            throw std::runtime_error("hot tier: pending writes on another stream");
        concluir_slot(p.indice_staging);
        const size_t f=p.ids_faltas.size();
        const bool gravar=f || ids_gpu;
        if(gravar && !slotSt.evento)
            verificar(hipEventCreateWithFlags(&slotSt.evento,hipEventDisableTiming),
                      "hipEventCreateWithFlags of the Engram write on the stream");
        efetivar_diretorio(p,ids,n,slots,ids_gpu!=nullptr);
        // Fase 3: um lançamento grava as linhas das faltas e a tabela do passo; falha HIP envenena.
        if(gravar) {
            lancar_gravacao(slotSt,uint32_t(f),n,p.inicio_tabela,ids_gpu,slots_gpu,fluxo);
            proximo_slot_=(p.indice_staging+1)%anel_.size();
        }
    }

private:
    struct EntradaStaging;
    /**
     * Lança a gravação de um staging já pronto e marca o lugar do anel como pendente.
     *
     * @param s staging com as linhas em falta, os destinos e a tabela do passo
     * @param faltas linhas em falta
     * @param n ids do passo
     * @param inicio_tabela byte da tabela do passo no staging
     * @param ids_gpu destino I64 [n] na GPU, ou nullptr sem tabela do passo
     * @param slots_gpu destino I32 [n] na GPU, nulo junto com ids_gpu
     * @param fluxo stream do consumidor
     * @return void
     * @throws std::runtime_error falha HIP no lançamento ou no evento (envenena)
     */
    void lancar_gravacao(EntradaStaging& s,uint32_t faltas,size_t n,uint64_t inicio_tabela,int64_t* ids_gpu,int32_t* slots_gpu,
                         hipStream_t fluxo) {
        const uint64_t grupos=uint64_t(faltas)*(LARGURA/16)+(ids_gpu ? 3*uint64_t(n) : 0);
        uint8_t* staging_gpu=s.gpu;
        uint32_t n32=uint32_t(n);
        unsigned long long tabela_bytes=inicio_tabela;
        uint8_t* quente=gpu_;
        uint32_t* ids32=reinterpret_cast<uint32_t*>(ids_gpu);
        uint32_t* slots32=reinterpret_cast<uint32_t*>(slots_gpu);
        void* args[]={&staging_gpu,&faltas,&n32,&tabela_bytes,&quente,&ids32,&slots32};
        const uint32_t blocos=uint32_t(std::min<uint64_t>((grupos+255)/256,64));
        hipError_t r=hipModuleLaunchKernel(gravar_,blocos,1,1,256,1,1,0,fluxo,args,nullptr);
        if(r!=hipSuccess) envenenado_=true;
        verificar(r,"hipModuleLaunchKernel of the Engram step write");
        r=hipEventRecord(s.evento,fluxo);
        if(r!=hipSuccess) envenenado_=true;
        verificar(r,"hipEventRecord of the Engram step write on the stream");
        s.pendente=true;
        ++s.geracao;
        ultimo_fluxo_pendente_=fluxo;
    }
    /**
     * Efetiva no diretório o passo de um preparo e completa o staging com os destinos e a tabela do passo.
     *
     * @param p preparo dos mesmos ids, sem outro resolver no meio
     * @param ids ids globais do passo
     * @param n quantidade
     * @param slots saída [n]: slot de cada id
     * @param com_tabela a tabela do passo vai para a GPU
     * @return void
     * @throws std::runtime_error cauda do passo ou de um passo protegido (envenena: o diretório já mudou)
     * @llmdoc A regra do LRU está em efetivar_no_fluxo. Só estado do HOST: quem chama lança ou solta a gravação.
     */
    void efetivar_diretorio(const PreparoResolver& p,const int64_t* ids,size_t n,int32_t* slots,bool com_tabela) {
        EntradaStaging& slotSt=anel_[p.indice_staging];
        const std::vector<int64_t>& ids_faltas=p.ids_faltas;
        const size_t f=ids_faltas.size();
        ++passo_atual_;
        uint32_t* destinos=f ? reinterpret_cast<uint32_t*>(slotSt.host+uint64_t(f)*LARGURA) : nullptr;  // slot da linha j
        // 2a: todo acerto do passo é marcado e vai para a frente antes da primeira falta, para que nenhuma falta despeje
        // uma linha que um id posterior do mesmo passo ainda vai ler (com o slot já apontado para outra linha).
        for(size_t i=0;i<n;++i) {
            const uint32_t s=mapa_[size_t(ids[i])];
            if(s!=SEM_SLOT && passo_[s]!=passo_atual_) { desligar(s); ligar_na_frente(s); passo_[s]=passo_atual_; }
        }
        // 2b: na ordem do passo, acerto renova a posição na lista e falta ocupa um slot livre ou a cauda.
        for(size_t i=0;i<n;++i) {
            const int64_t id=ids[i];
            uint32_t s=mapa_[size_t(id)];
            if(s!=SEM_SLOT) {
                desligar(s); ligar_na_frente(s);
                passo_[s]=passo_atual_; slots[i]=int32_t(s);
                continue;
            }
            if(usados_<cap_) s=uint32_t(usados_++);
            else {
                s=cauda_;
                // Com S ≥ linhas do maior bloco mais as das tabelas pendentes, a cauda é sempre de um passo já lido.
                if(passo_[s]==passo_atual_ || passo_[s]>=protegido_desde_) {
                    envenenado_=true;
                    throw std::runtime_error("hot tier: the least recent row still belongs to a pending step (poisoned)");
                }
                mapa_[id_[s]]=SEM_SLOT; desligar(s);
            }
            mapa_[size_t(id)]=s; id_[s]=uint32_t(id); ligar_na_frente(s);
            passo_[s]=passo_atual_; slots[i]=int32_t(s);
            destinos[std::lower_bound(ids_faltas.begin(),ids_faltas.end(),id)-ids_faltas.begin()]=s;
        }
        if(com_tabela) {
            std::memcpy(slotSt.host+p.inicio_tabela,ids,n*8);
            std::memcpy(slotSt.host+p.inicio_tabela+uint64_t(n)*8,slots,n*4);
        }
    }
    static constexpr size_t STAGINGS_PREFILL=4;      ///< sub-blocos cheios da maior chamada do prefill (8.192 tokens)
    static constexpr uint32_t TOKENS_SUBBLOCO=2048;  ///< tokens do maior preparo do prefill

    /**
     * Bytes do staging de n ids no pior caso, com todas as linhas em falta.
     * @param n ids do passo
     * @param com_tabela a tabela do passo vai para a GPU
     * @return uint64_t linhas e destinos, alinhados a 16, mais a tabela
     */
    static constexpr uint64_t bytes_staging(size_t n,bool com_tabela) {
        return (uint64_t(n)*(LARGURA+4)+15)/16*16+(com_tabela ? uint64_t(n)*12 : 0);
    }

    /** Um staging fixado e mapeado do anel, com o evento da última gravação que o lê. */
    struct EntradaStaging {
        uint8_t* host=nullptr;
        uint8_t* gpu=nullptr;
        uint64_t bytes=0;
        hipEvent_t evento=nullptr;
        bool pendente=false;
        uint64_t geracao=0;
    };

    /**
     * Espera a gravação que lê um staging.
     * @param idx posição no anel
     * @return void
     * @throws std::runtime_error falha da espera
     * @llmdoc Pode rodar na thread auxiliar do preparar: só lê `pendente`, que a thread dona limpa em concluir_slot.
     */
    void aguardar_slot(size_t idx) const {
        const EntradaStaging& s=anel_[idx];
        if(!s.pendente) return;
        verificar(hipEventSynchronize(s.evento),"hipEventSynchronize of the Engram write enqueued on the stream");
    }

    /**
     * Espera a gravação que lê um staging e o libera para reescrita.
     * @param idx posição no anel
     * @return void
     * @throws std::runtime_error os de aguardar_slot
     */
    void concluir_slot(size_t idx) {
        aguardar_slot(idx);
        anel_[idx].pendente=false;
    }

    std::vector<EntradaStaging> anel_;           ///< anel de K stagings fixados + eventos
    size_t proximo_slot_=0;                      ///< próximo slot circular para resolver_no_fluxo
    hipStream_t ultimo_fluxo_pendente_=nullptr;  ///< invariante de stream único entre gravações pendentes
    uint64_t cap_, usados_=0, passo_atual_=0;
    bool envenenado_=false;                      ///< falha HIP após mutar o diretório: o nível quente não é confiável
    std::vector<uint32_t> mapa_;                 ///< id → slot (SEM_SLOT = ausente)
    std::vector<uint32_t> id_, anterior_, proximo_;  ///< por slot: id e vizinhos na lista LRU
    std::vector<uint64_t> passo_;                ///< por slot: último passo que o usou (proteção contra despejo)
    uint32_t cabeca_=SEM_SLOT, cauda_=SEM_SLOT;  ///< mais recente e menos recente
    uint8_t* gpu_=nullptr;                       ///< banco da sessão
    hipFunction_t gravar_=nullptr;               ///< engram_gravar_passo (funcao_gravar_passo)
    hipFunction_t gravar_adiado_=nullptr;        ///< engram_gravar_passo_adiado (funcao_gravar_passo_adiado)
    /** Pedido que a GPU lê na gravação adiada, em memória do HOST coerente (mesma forma do Pedido do kernel). */
    struct PedidoAdiado { uint32_t volta=0,faltas=0,anulado=0,reservado=0; uint64_t tabela=0; };
    static constexpr size_t IDS_ADIADA_MAX=size_t(TOKENS_PASSO_MAX)*CABECAS;  ///< maior passo de uma gravação adiada
    PedidoAdiado* pedido_=nullptr;               ///< memória do HOST
    PedidoAdiado* pedido_gpu_=nullptr;           ///< a mesma memória, vista da GPU
    /** Gravação adiada mais recente. */
    struct GravacaoAdiada { bool aberta=false; size_t indice=0,n=0; uint32_t volta=0; } adiada_;
    uint64_t protegido_desde_=SEM_PASSO;         ///< passo mais antigo cujas linhas não podem perder o slot

    /**
     * Libera a memória fixada e os eventos que existirem.
     * @return void
     * @throws Não lança.
     * @llmdoc Só o destrutor e o construtor que falha chamam, então o objeto não é usado depois. Sempre sincroniza os slots com
     *   gravação pendente antes de liberar eventos e stagings.
     */
    void liberar() noexcept {
        desistir_adiada();
        for(auto& s : anel_) {
            if(s.pendente && s.evento) (void)hipEventSynchronize(s.evento);
            if(s.evento) (void)hipEventDestroy(s.evento);
            if(s.host) (void)hipHostFree(s.host);
        }
        if(pedido_) (void)hipHostFree(pedido_);
    }

    /**
     * Garante staging fixado e mapeado no slot `idx` do anel com pelo menos `bytes`.
     *
     * @param idx índice do slot no anel [0, anel_.size())
     * @param bytes tamanho pedido
     * @return void
     * @throws std::runtime_error: falha do hipHostMalloc/hipHostGetDevicePointer
     * @llmdoc Cresce apenas o slot `idx` sem realocar nem inflar os demais slots do anel.
     */
    void reservar_staging_slot(size_t idx,uint64_t bytes) {
        EntradaStaging& s=anel_[idx];
        if(bytes<=s.bytes) return;
        concluir_slot(idx);
        const uint64_t novo=std::max<uint64_t>({bytes,2*s.bytes,64ull<<10});
        if(s.host) verificar(hipHostFree(s.host),"hipHostFree of the hot tier staging");
        s.host=nullptr; s.gpu=nullptr; s.bytes=0;
        verificar(hipHostMalloc(reinterpret_cast<void**>(&s.host),novo,hipHostMallocMapped),
                  "hipHostMalloc of the hot tier staging");
        s.bytes=novo;
        ++s.geracao;
        verificar(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.gpu),s.host,0),
                  "hipHostGetDevicePointer of the hot tier staging");
    }

    /**
     * Falha explícita de chamada HIP.
     *
     * @param r código devolvido
     * @param onde texto da chamada
     * @return void
     * @throws std::runtime_error: r != hipSuccess
     * @llmdoc Propaga a falha original; não inventa fence ou retorno bem-sucedido.
     */
    static void verificar(hipError_t r,const char* onde) {
        if(r!=hipSuccess) throw std::runtime_error(std::string(onde)+": "+hipGetErrorString(r));
    }
    /**
     * Tira um slot da lista LRU.
     *
     * @param s slot ligado
     * @return void
     * @llmdoc Altera somente os elos do diretório sob o dono serial da transação.
     */
    void desligar(uint32_t s) {
        if(anterior_[s]!=SEM_SLOT) proximo_[anterior_[s]]=proximo_[s]; else cabeca_=proximo_[s];
        if(proximo_[s]!=SEM_SLOT) anterior_[proximo_[s]]=anterior_[s]; else cauda_=anterior_[s];
        anterior_[s]=proximo_[s]=SEM_SLOT;
    }
    /**
     * Põe um slot na frente da lista LRU (o mais recente).
     *
     * @param s slot desligado
     * @return void
     * @llmdoc Publica o slot como mais recente sem operação HIP ou alocação.
     */
    void ligar_na_frente(uint32_t s) {
        anterior_[s]=SEM_SLOT; proximo_[s]=cabeca_;
        if(cabeca_!=SEM_SLOT) anterior_[cabeca_]=s; else cauda_=s;
        cabeca_=s;
    }
};

/**
 * Confere a forma do passo e calcula os ids n-gram, sem tocar o nível quente nem a GPU.
 *
 * @param tabela tabela FP8 (constantes do hash)
 * @param tokens tokens do passo
 * @param total_tokens tokens do passo (tamanho de tokens; conferido contra inicios[requisicoes])
 * @param inicios [requisicoes + 1] início de cada requisição em tokens
 * @param requisicoes requisições
 * @param contextos [requisicoes][2] tokens anteriores (o mais antigo primeiro)
 * @param eos token de fim de sequência
 * @param ids_gpu destino I64 da tabela do passo (só conferido não nulo)
 * @param slots_gpu destino I32 da tabela do passo (só conferido não nulo)
 * @return std::vector<int64_t> [tokens·16] ids
 * @throws std::runtime_error: requisições fora de [1, 8], inícios fora do contrato do PLE_HASH, destino nulo ou os de
 *   ids_ngram
 */
inline std::vector<int64_t> ids_do_passo(const TabelaPLE& tabela,const int64_t* tokens,size_t total_tokens,const int32_t* inicios,
                                uint32_t requisicoes,const int64_t* contextos,int64_t eos,const int64_t* ids_gpu,
                                const int32_t* slots_gpu) {
    if(!requisicoes || requisicoes>8) throw std::runtime_error("Engram step: requests outside [1, 8]");
    if(inicios[0]!=0 || inicios[requisicoes]<1 || inicios[requisicoes]>int32_t(TOKENS_PASSO_MAX))
        throw std::runtime_error("Engram step: starts outside the PLE_HASH contract");
    const size_t n=size_t(inicios[requisicoes])*CABECAS;
    std::vector<int64_t> ids(n);
    if(!ids_gpu || !slots_gpu) throw std::runtime_error("Engram step: step table destination null");
    ids_ngram(tabela.constantes(),tokens,total_tokens,inicios,requisicoes,contextos,eos,ids.data());
    return ids;
}

/**
 * Prepara o passo antes do lançamento, sem parar a GPU: ids n-gram, slots e gravação enfileirada das faltas e da tabela.
 *
 * @param tabela tabela FP8
 * @param quente nível quente
 * @param tokens tokens do passo
 * @param total_tokens tokens do passo (tamanho de tokens; conferido contra inicios[requisicoes])
 * @param inicios [requisicoes + 1] início de cada requisição em tokens
 * @param requisicoes requisições
 * @param contextos [requisicoes][2] tokens anteriores (o mais antigo primeiro)
 * @param eos token de fim de sequência
 * @param ids_gpu destino I64 [tokens·16] na GPU
 * @param slots_gpu destino I32 [tokens·16] na GPU
 * @param fluxo stream do consumidor (o stream nulo é válido)
 * @return void
 * @throws std::runtime_error: os de ids_do_passo e os de NivelQuente::resolver_no_fluxo
 * @llmdoc Contrato do chamador do efetivar_no_fluxo: nenhum leitor do nível quente nem da tabela do passo em voo fora
 *   de `fluxo`, e o consumidor enfileirado depois em `fluxo`.
 */
inline void preparar_passo_no_fluxo(const TabelaPLE& tabela,NivelQuente& quente,const int64_t* tokens,
                                    size_t total_tokens,const int32_t* inicios,uint32_t requisicoes,
                                           const int64_t* contextos,int64_t eos,int64_t* ids_gpu,int32_t* slots_gpu,
                                           hipStream_t fluxo) {
    const auto ids=ids_do_passo(tabela,tokens,total_tokens,inicios,requisicoes,contextos,eos,ids_gpu,slots_gpu);
    std::vector<int32_t> slots(ids.size());
    quente.resolver_no_fluxo(ids.data(),ids.size(),slots.data(),tabela,ids_gpu,slots_gpu,fluxo);
}

/**
 * Entrega o passo da gravação adiada: ids n-gram, slots e linhas em falta.
 *
 * @param tabela tabela FP8
 * @param quente nível quente com a gravação adiada aberta para estes tokens
 * @param tokens tokens do passo
 * @param total_tokens tokens do passo
 * @param inicios [requisicoes + 1] início de cada requisição em tokens
 * @param requisicoes requisições
 * @param contextos [requisicoes][2] tokens anteriores (o mais antigo primeiro)
 * @param eos token de fim de sequência
 * @param ids_gpu destino I64 da tabela do passo (só conferido não nulo)
 * @param slots_gpu destino I32 da tabela do passo (só conferido não nulo)
 * @return void
 * @throws std::runtime_error: os de ids_do_passo e os de NivelQuente::entregar_adiada
 */
inline void entregar_passo_adiado(const TabelaPLE& tabela,NivelQuente& quente,const int64_t* tokens,size_t total_tokens,
                                  const int32_t* inicios,uint32_t requisicoes,const int64_t* contextos,int64_t eos,
                                  const int64_t* ids_gpu,const int32_t* slots_gpu) {
    const auto ids=ids_do_passo(tabela,tokens,total_tokens,inicios,requisicoes,contextos,eos,ids_gpu,slots_gpu);
    quente.entregar_adiada(ids.data(),ids.size(),tabela);
}

}  // namespace megakernel::engram
