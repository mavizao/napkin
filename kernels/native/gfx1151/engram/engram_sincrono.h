// PORTE-395 ENGRAM-SERVE: Engram síncrono do primeiro serve, lado do host. A tabela n-gram FP8 da PLE (51,2 GB) fica
// nos shards do checkpoint; um nível quente de linhas fica residente na GPU e o host o preenche antes de cada passo.
//
// Responsabilidades:
// - ConstantesPLE e ids_ngram: o hash n-gram do PLE_HASH caller (operacoes_ple.h, executar_ple_caller_p3c0) no host,
//   bit a bit, com as constantes lidas do checkpoint;
// - TabelaPLE: localiza os 128 tensores FP8 da tabela pelo model.safetensors.index.json e pelos cabeçalhos dos shards,
//   mapeia os arquivos (MapViewOfFile no Windows, mmap no POSIX) e entrega uma linha de 160 B por id global, recusando
//   id fora da tabela e código FP8 NaN (como a desquantizar_fp8_por_tensor da F5);
// - ContaNivelQuente, sondar_memoria_livre e dimensionar_nivel_quente: S = memória livre da GPU depois de ligar o
//   programa, menos a reserva (2 GiB), em linhas de 160 B (D-MI300-32 item 4), medida pelo hipMemGetInfo e confirmada
//   por alocação em degraus; S menor só por força da linha de comando, e nunca abaixo das linhas de um passo;
// - NivelQuente: buffer FP8 [S][160] residente na GPU e diretório LRU no host (mapa direto id → slot e lista
//   duplamente encadeada por slot); resolve os ids de um passo, admite toda falta (despejando a linha menos recente
//   que não seja do passo) e grava na GPU as linhas que faltam e a tabela do passo num só lançamento;
// - gravação do passo: staging fixado e mapeado (hipHostMalloc) com as linhas das faltas contíguas, os slots de
//   destino e a tabela do passo, e um kernel de espalhamento (compilado uma vez por hiprtc) que lê o staging direto
//   da memória do host e grava nos slots do nível quente e nos vínculos da tabela do passo;
// - preparar_passo: o passo inteiro antes do lançamento (ids → slots → tabela do passo na GPU), que é o que o gather
//   Engram do device (contrato_ple_gather_engram) lê; preparar_passo_no_fluxo: o mesmo passo com a gravação
//   enfileirada no stream do consumidor, sem parar a GPU (verify do decode em lote);
// - preparar_bloco_mtp e contextos_apos_bloco_mtp: verificação separada com [âncora,d1,d2,d3] já lidos pelo host,
//   resolução única de todas as linhas e publicação do contexto somente pelo prefixo de 1 + num_bonus tokens.
// @package megakernel.native.gfx1151.engram
// @llmdoc Síncrono (primeiro serve, D1 do plano): o host só mexe no nível quente e na tabela do passo com a GPU parada
//   (nenhum lançamento em voo lendo o nível quente; imposto pelo hipDeviceSynchronize do efetivar, uma transação em
//   três fases em que só a falha HIP da gravação envenena o objeto). A fase 1 (preparar: plano e leitura das linhas
//   das faltas para o staging) não toca a GPU nem o diretório e pode correr numa thread auxiliar enquanto a dona
//   enfileira trabalho que não lê o nível quente (prefill grande: camada 0); a gravação é um lançamento no stream nulo seguido de
//   hipStreamSynchronize, então na volta do resolver tudo já está na GPU. Custo por passo O(1) chamadas HIP (antes,
//   um hipMemcpy paginável por faixa contígua de slots: ~50 µs cada no Windows, medido na ENGRAM-COPIA). O nível
//   quente fica em memória do dispositivo porque a sessão recusa banco mapeado no mk_executar. Sem caixa de correio e
//   sem pré-carga por frequência (D2/D3). Depende do leitor JSON do host fino (host_win/json_minimo.h, o mesmo blob do
//   porte395-f6; no mk395-win.sh, MK395_EXTRA=host_win) e do hiprtc (hiprtc.lib, ligado por #pragma no Windows).
//   Telemetria HOST opt-in delimita fases e chamadas já existentes, sem criar fences,
//   alterar staging ou atribuir duração GPU/DMA a paredes do consumidor HOST. No Windows,
//   separa montagem de faixas e chamada consultiva de prefetch (na thread chamadora) da leitura inteira das faltas;
//   conserva BOOL e erro Win32 observado sem alterar o tratamento consultivo da chamada.
//   As faltas de um passo grande são lidas em fatias contíguas paralelas (TabelaPLE::ler_linhas): cada fatia pede
//   as próprias páginas e copia para a própria faixa do staging, então a fila de leitura do NVMe fica com várias
//   requisições em voo e os bytes do staging são os mesmos da leitura serial.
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
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "../../../host_win/json_minimo.h"
#include "../dimensoes_modelo.h"
#include "../prefill_grande/telemetria_HOST_prefill.h"

namespace megakernel::engram {

constexpr uint32_t CABECAS=uint32_t(dimensoes_modelo::ENGRAM_CABECAS),
    ORDENS=uint32_t(dimensoes_modelo::ENGRAM_ORDEM-1),
    CABECAS_POR_ORDEM=uint32_t(dimensoes_modelo::ENGRAM_CABECAS_POR_ORDEM),
    LARGURA=uint32_t(dimensoes_modelo::ENGRAM_LARGURA),
    NGRAM=uint32_t(dimensoes_modelo::ENGRAM_ORDEM);
static_assert(LARGURA % sizeof(uint64_t) == 0, "A1.6a: PLE WIDTH must be a multiple of 8 B for SWAR u64");
static_assert(LARGURA % 16 == 0, "A1.2: PLE WIDTH must be a multiple of 16 B for engram_gravar_passo");
constexpr uint32_t SEM_SLOT=0xffffffffu;
constexpr uint32_t TOKENS_PASSO_MAX=64;  ///< Espelho do PLE_HASH/gather gfx1151; B1 admite o prefill até M64.
constexpr const char* PREFIXO="model.language_model.layers.1.ple.ple_embedding.";

/**
 * Testa em paralelo (SWAR) se algum dos 8 bytes de `w` contém código NaN FP8 E4M3FN (0x7F ou 0xFF).
 *
 * @param w 8 bytes FP8 E4M3FN
 * @return bool true se qualquer byte b satisfizer (b & 0x7F) == 0x7F
 * @llmdoc A1.6a: para todo byte x = b & 0x7F em [0, 127], x + 1 está em [1, 128] (sem carry para o byte vizinho)
 *   e o bit 7 de x + 1 liga se e somente se x == 0x7F. Equivalência exata byte a byte com o laço escalar (δ = 0).
 */
inline bool contem_nan_fp8_u64(uint64_t w) noexcept {
    const uint64_t m = w & 0x7F7F7F7F7F7F7F7Full;
    return ((m + 0x0101010101010101ull) & 0x8080808080808080ull) != 0ull;
}

/**
 * Pool persistente de threads trabalhadoras para leitura fatiada de linhas PLE (A1.6b).
 *
 * @llmdoc Elimina criação/destruição de até 63 std::thread + SetThreadPriority a cada bloco de prefill.
 *   Mantém as mesmas fatias [n·f/F, n·(f+1)/F) e propaga a exceção da menor fatia f em erro.
 */
class PoolLeituraPLE {
public:
    /**
     * Cria `num_trabalhadoras` threads persistentes prontas para despacho sem alocação.
     *
     * @param num_trabalhadoras número de threads auxiliares (1..63; fatia 0 roda na thread chamadora)
     * @throws std::runtime_error falha ao criar thread ou ajustar prioridade no Windows
     * @llmdoc No Windows, configura THREAD_PRIORITY_BELOW_NORMAL uma única vez na entrada de cada trabalhadora.
     */
    explicit PoolLeituraPLE(size_t num_trabalhadoras) : erros_(num_trabalhadoras + 1) {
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
                    laco_trabalhadora(idx);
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
     * Executa `fn(f)` em paralelo para `f = 0 .. fatias - 1` (f = 0 na thread chamadora, 1..fatias-1 no pool).
     *
     * @tparam Fn chamável `void(size_t f)`
     * @param fatias total de fatias (2 .. trabalhadoras_.size() + 1)
     * @param fn trabalho de cada fatia
     * @return void
     * @throws std::exception primeira exceção capturada em ordem crescente de fatia f
     * @llmdoc Serializado por mutex_chamada_; aguarda todas as fatias antes de retornar ou relançar.
     */
    template <class Fn>
    void executar(size_t fatias, Fn&& fn) {
        std::lock_guard<std::mutex> travaChamada(mutex_chamada_);
        if (fatias <= 1) {
            fn(0);
            return;
        }
        if (fatias > trabalhadoras_.size() + 1) {
            throw std::runtime_error("PoolLeituraPLE: slices above the pool capacity");
        }
        std::fill(erros_.begin(), erros_.begin() + ptrdiff_t(fatias), nullptr);
        auto thunk = [](void* ctx, size_t f) { (*static_cast<std::remove_reference_t<Fn>*>(ctx))(f); };
        {
            std::lock_guard<std::mutex> trava(mutex_);
            fn_ctx_ = &fn;
            fn_ptr_ = thunk;
            fatias_ativas_ = fatias;
            pendentes_ = fatias - 1;
            ++geracao_;
        }
        pedido_.notify_all();
        try {
            fn(0);
        } catch (...) {
            erros_[0] = std::current_exception();
        }
        {
            std::unique_lock<std::mutex> trava(mutex_);
            pronto_.wait(trava, [&]() { return pendentes_ == 0; });
            fn_ctx_ = nullptr;
            fn_ptr_ = nullptr;
            fatias_ativas_ = 0;
        }
        for (size_t f = 0; f < fatias; ++f) {
            if (erros_[f]) std::rethrow_exception(erros_[f]);
        }
    }

    size_t capacidade_fatias() const noexcept { return trabalhadoras_.size() + 1; }

private:
    void laco_trabalhadora(size_t idx) {
        uint64_t minha_geracao = 0;
        for (;;) {
            void* ctx = nullptr;
            void (*fn)(void*, size_t) = nullptr;
            bool participar = false;
            {
                std::unique_lock<std::mutex> trava(mutex_);
                pedido_.wait(trava, [&]() { return parar_ || geracao_ != minha_geracao; });
                if (parar_) return;
                minha_geracao = geracao_;
                if (idx < fatias_ativas_) {
                    participar = true;
                    ctx = fn_ctx_;
                    fn = fn_ptr_;
                }
            }
            if (participar) {
                try {
                    fn(ctx, idx);
                } catch (...) {
                    erros_[idx] = std::current_exception();
                }
                std::lock_guard<std::mutex> trava(mutex_);
                if (--pendentes_ == 0) pronto_.notify_one();
            }
        }
    }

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
    std::vector<std::exception_ptr> erros_;
    void* fn_ctx_ = nullptr;
    void (*fn_ptr_)(void*, size_t) = nullptr;
    size_t fatias_ativas_ = 0;
    size_t pendentes_ = 0;
    uint64_t geracao_ = 0;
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
 * @throws std::runtime_error: forma que o PLE_HASH do device recusa (validar_ple_caller em operacoes_ple.h): requisições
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
 *   (cache de arquivos do Windows e NVMe pela mesma vista). POSIX: open + mmap.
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
     *   automático para `madvise(MADV_WILLNEED)` por faixa coalescida em kernels sem `process_madvise`. Com telemetria
     *   HOST ativa no Windows, separa montagem de faixas e chamada, preserva o BOOL real e captura GetLastError
     *   imediatamente em falha, sem lançar por ela.
     */
    void pre_carregar(const int64_t* ids,size_t n) const {
        if(!n) return;
#if defined(_WIN32)
        prefill_grande::MedicaoHOSTPrefill medicaoFaixas("Engram_montagem_faixas_prefetch");
        std::vector<WIN32_MEMORY_RANGE_ENTRY> faixas;
        faixas.reserve(n);
        for(size_t i=0;i<n;++i) {
            const Shard& s=shard(ids[i]);
            const uintptr_t p=uintptr_t(arquivos_[s.arquivo].base+s.inicio+(uint64_t(ids[i])%shards_[0].linhas)*LARGURA);
            const uintptr_t pagina=p&~uintptr_t(4095);
            faixas.push_back({reinterpret_cast<PVOID>(pagina),SIZE_T(((p+LARGURA+4095)&~uintptr_t(4095))-pagina)});
        }
        medicaoFaixas.concluir();
        if(prefill_grande::telemetriaHOSTPrefillAtual) {
            prefill_grande::MedicaoHOSTPrefill medicaoPrefetch("Engram_chamada_PrefetchVirtualMemory");
            const BOOL retorno=PrefetchVirtualMemory(GetCurrentProcess(),faixas.size(),faixas.data(),0);
            if(!retorno) {
                const DWORD erro=GetLastError();
                medicaoPrefetch.concluir();
                medicaoPrefetch.registrar_erro_Win32(uint32_t(erro));
            } else medicaoPrefetch.concluir();
            medicaoPrefetch.registrar_retorno(int64_t(retorno));
        } else PrefetchVirtualMemory(GetCurrentProcess(),faixas.size(),faixas.data(),0);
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

        bool usou_lote=false;
#if defined(SYS_pidfd_open) && defined(SYS_process_madvise)
        const int pfd=static_cast<int>(::syscall(SYS_pidfd_open,::getpid(),0u));
        if(pfd>=0) {
            usou_lote=true;
            constexpr size_t LOTE_IOV=1024;
            for(size_t off=0;off<iovs.size();off+=LOTE_IOV) {
                const size_t cnt=std::min(LOTE_IOV,iovs.size()-off);
                if(::syscall(SYS_process_madvise,pfd,iovs.data()+off,cnt,MADV_WILLNEED,0u)<0) {
                    usou_lote=false;
                    break;
                }
            }
            ::close(pfd);
        }
#endif
        if(!usou_lote) {
            for(const auto& iv:iovs) {
                (void)madvise(iv.iov_base,iv.iov_len,MADV_WILLNEED);
            }
        }
#endif
    }

    /** Linhas mínimas por fatia de ler_linhas: abaixo disso a leitura fica numa fatia só, na thread chamadora (decode). */
    static constexpr size_t LINHAS_MINIMAS_POR_FATIA=256;
    /** Fatias máximas de ler_linhas para saturar a fila de I/O aleatório 4 KiB de um NVMe Gen4/Gen5 (QD 32..64). */
    static constexpr size_t FATIAS_MAXIMAS=64;

    /**
     * Quantidade de fatias (threads, contando a chamadora) que ler_linhas usa para n linhas.
     *
     * @param n linhas a ler
     * @return size_t F = min(64, ⌈n/256⌉); 0 com n = 0
     * @throws Nenhuma
     * @llmdoc Única fonte da conta: ler_linhas a usa e a instrumentação do prefill (linha engram_leitura_linhas) a
     *   publica, sem duplicar a regra.
     */
    static size_t fatias_leitura(size_t n) noexcept {
        return std::min(FATIAS_MAXIMAS,(n+LINHAS_MINIMAS_POR_FATIA-1)/LINHAS_MINIMAS_POR_FATIA);
    }

    /**
     * Lê as linhas FP8 de n ids para o destino contíguo, em fatias paralelas.
     *
     * @param ids ids globais (as faltas do passo, em ordem crescente)
     * @param n quantidade
     * @param destino n·160 bytes: a linha de ids[j] vai para destino + j·160
     * @return void
     * @throws std::runtime_error: id fora das linhas lógicas, linha com código NaN, thread não criada ou prioridade da
     *   thread leitora recusada pelo Windows; com mais de uma fatia em erro, sobe o da fatia de menor índice (a mesma
     *   linha que a leitura serial recusaria primeiro)
     * @llmdoc A leitura serial (um PrefetchVirtualMemory com todas as páginas e depois a cópia) deixava o NVMe com
     *   poucas requisições em voo: ~500 ms por bloco de 2048 com 18–25 mil faltas (584). Aqui cada fatia contígua
     *   [n·f/F, n·(f+1)/F) chama o próprio pre_carregar e copia as próprias linhas, cada thread na sua faixa do
     *   destino; a fatia 0 roda na thread chamadora. Mesmos bytes e mesmas posições da leitura serial; só lê a vista
     *   somente leitura e escreve faixas disjuntas do destino. F = fatias_leitura(n): passos pequenos (decode) seguem
     *   numa fatia só, sem thread nova. Todas as threads terminam antes do retorno, também em erro.
     *   As trabalhadoras (fatias 1..F−1) vêm do pool persistente `PoolLeituraPLE` (até 63 trabalhadoras + a thread
     *   chamadora = até 64 fatias, sem teto por `hardware_concurrency()` porque o gargalo no prefill frio é a fila de
     *   leitura aleatória 4 KiB do NVMe Gen4/Gen5, que satura em QD 32..64 com as threads bloqueadas em I/O). No Windows
     *   as trabalhadoras do pool rodam em THREAD_PRIORITY_BELOW_NORMAL: no prefill a leitura corre junto da abertura do
     *   bloco (estacionamento do draft-prefill, esperas HIP do HOST e do trabalhador E3), então abaixo do normal elas
     *   cedem o núcleo na hora a quem acorda de uma espera e continuam mantendo a fila de I/O cheia no tempo ocioso. A
     *   thread chamadora (fatia 0) não muda de prioridade. Prioridade não muda bytes, fatias nem a ordem de recusa.
     */
    void ler_linhas(const int64_t* ids,size_t n,uint8_t* destino) const {
        if(!n) return;
        const size_t fatias=fatias_leitura(n);
        /**
         * Lê uma fatia contígua de ids.
         * @param inicio primeiro índice da fatia
         * @param fim índice depois do último
         * @return void
         * @throws std::runtime_error os de copiar_linha
         * @llmdoc Prefetch das páginas da fatia e cópia com recusa de NaN, na ordem dos índices.
         */
        const auto ler_fatia=[&](size_t inicio,size_t fim) {
            pre_carregar(ids+inicio,fim-inicio);
            for(size_t j=inicio;j<fim;++j) copiar_linha(ids[j],destino+j*LARGURA);
        };
        if(fatias<=1) { ler_fatia(0,n); return; }
        PoolLeituraPLE& pool=obter_pool();
        const size_t fatias_ef=std::min(fatias,pool.capacidade_fatias());
        pool.executar(fatias_ef,[&](size_t f) {
            ler_fatia(n*f/fatias_ef,n*(f+1)/fatias_ef);
        });
    }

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
     * Obtém (inicializando uma única vez) o pool persistente de leitura PLE (A1.6b).
     *
     * @return PoolLeituraPLE& referência ao pool persistente
     * @throws std::runtime_error falha na criação das threads trabalhadoras
     * @llmdoc Inicializado sob demanda com `FATIAS_MAXIMAS - 1` trabalhadoras (`THREAD_PRIORITY_BELOW_NORMAL` no Windows).
     */
    PoolLeituraPLE& obter_pool() const {
        std::lock_guard<std::mutex> trava(mutex_pool_);
        if(!pool_) {
            pool_=std::make_unique<PoolLeituraPLE>(FATIAS_MAXIMAS-1);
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

/** Conta do dimensionamento do nível quente pela memória livre da GPU (D-MI300-32 item 4). */
struct ContaNivelQuente {
    uint64_t livre_informada=0;  ///< bytes livres segundo hipMemGetInfo (0 = a chamada falhou ou veio incoerente)
    uint64_t livre_medida=0;     ///< bytes de fato alocáveis: maior degrau que o hipMalloc aceitou + reserva
    uint64_t reserva=0;          ///< bytes deixados livres (2 GiB da decisão)
    uint64_t linhas=0;           ///< S, em linhas de 160 B
    uint64_t bytes=0;            ///< S·160
    bool forcada=false;          ///< S veio da linha de comando (menor que o calculado)
    bool sondada=false;          ///< consulta direta não foi confiável e a medida veio só da sondagem em degraus
    bool via_dxcore=false;       ///< folga lida via DXCore (budget - currentUsage) + GlobalMemoryStatusEx no Windows
    /**
     * @return std::string a conta numa linha (GiB com duas casas, S e bytes)
     * @llmdoc É o que o host escreve no log: "nivel_quente livre_informada=... livre_medida=... reserva=... S=... origem=...".
     */
    std::string resumo() const {
        char b[360];
        const char* orig=forcada ? "forcada" : (via_dxcore ? "dxcore" : (sondada ? "sondagem" : "hipMemGetInfo"));
        std::snprintf(b,sizeof b,"nivel_quente livre_informada=%.2fGiB livre_medida=%.2fGiB reserva=%.2fGiB S=%llu rows bytes=%llu (%.2fGiB) origem=%s",
                      livre_informada/1073741824.0,livre_medida/1073741824.0,reserva/1073741824.0,(unsigned long long)linhas,
                      (unsigned long long)bytes,bytes/1073741824.0,orig);
        return b;
    }
};

/**
 * Consulta a folga real de memória utilizável pela GPU sem sofrer do bug 2x do hipMemGetInfo no ROCm Windows.
 *
 * @param livreOut saída: bytes livres efetivos utilizáveis pela GPU
 * @param totalOut saída: bytes totais de orçamento local (ou total do hipMemGetInfo fora do Windows)
 * @param viaDXCoreOut saída: verdadeiro quando a medida veio de DXCore + GlobalMemoryStatusEx
 * @return bool verdadeiro quando uma leitura coerente foi obtida
 * @llmdoc No ROCm 10.2 para Windows em APUs (Strix Halo), hipMemGetInfo desconta 2,0x acima da partição dedicada
 *   da BIOS (64 GB) e zera em ~85 GiB mesmo com >20 GiB físicos livres e alocáveis via hipMalloc. No Windows,
 *   combina DXCore (budget - currentUsage e DedicatedAdapterMemory, carregado dinamicamente de dxcore.dll) com
 *   GlobalMemoryStatusEx (ullAvailPhys): folga_fisica = max(0, dedicada - uso_local) + avail_phys, retornando
 *   min(budget - uso_local, folga_fisica). Fora do Windows (ou sem DXCore), recorre ao hipMemGetInfo.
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
                    const HRESULT hrBudget=adaptador->QueryState(
                        DXCoreAdapterState::AdapterMemoryBudget,
                        sizeof(grpLocal),&grpLocal,sizeof(orcLocal),&orcLocal);
                    uint64_t dedicada=0;
                    const bool temDedicada=SUCCEEDED(adaptador->GetProperty(
                        DXCoreAdapterProperty::DedicatedAdapterMemory,sizeof(dedicada),&dedicada));
                    adaptador->Release();
                    MEMORYSTATUSEX ms{};
                    ms.dwLength=sizeof(ms);
                    const bool temPhys=(GlobalMemoryStatusEx(&ms)!=0);
                    if(SUCCEEDED(hrBudget) && orcLocal.budget>0) {
                        const uint64_t uso=orcLocal.currentUsage;
                        const uint64_t folgaDXCore=(orcLocal.budget>uso) ? (orcLocal.budget-uso) : 0ull;
                        uint64_t folga=folgaDXCore;
                        if(temPhys) {
                            const uint64_t folgaDed=(temDedicada && dedicada>uso) ? (dedicada-uso) : 0ull;
                            const uint64_t folgaFisica=folgaDed+uint64_t(ms.ullAvailPhys);
                            folga=std::min(folga,folgaFisica);
                        }
                        livreOut=folga;
                        totalOut=orcLocal.budget;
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
    // Em APUs unificadas Linux (Strix Halo gfx1151), a particao VRAM fixa da BIOS pode ser pequena (ex.: 512 MiB..4 GiB)
    // enquanto a maior parte das alocacoes HIP vai para GTT (limitado por ttm.pages_limit / amdgpu.gttsize e MemAvailable).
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
        std::error_code ec;
        const std::filesystem::path raizDrm("/sys/class/drm");
        if(std::filesystem::is_directory(raizDrm,ec)) {
            for(const auto& ent:std::filesystem::directory_iterator(raizDrm,ec)) {
                const std::string nome=ent.path().filename().string();
                if(nome.rfind("card",0)!=0 || nome.find('-')!=std::string::npos) continue;
                const auto dev=ent.path()/"device";
                std::ifstream fv(dev/"vendor");
                std::string vendor;
                if(!(fv>>vendor) || (vendor!="0x1002" && vendor!="0X1002")) continue;
                auto lerU64=[&](const char* arq,uint64_t& dst) {
                    std::ifstream f(dev/arq);
                    unsigned long long v=0;
                    if(f>>v) dst=uint64_t(v);
                };
                lerU64("mem_info_vram_total",vramTotal);
                lerU64("mem_info_vram_used",vramUsed);
                lerU64("mem_info_gtt_total",gttTotal);
                lerU64("mem_info_gtt_used",gttUsed);
                if(vramTotal>0 || gttTotal>0) break;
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
 * Mede quanto a GPU ainda aceita alocar, em degraus: tenta hipMalloc de `alvo` e a cada recusa desce `degrau`.
 *
 * @param alvo bytes do primeiro degrau (o que se espera livre menos a reserva)
 * @param degrau bytes descontados a cada recusa
 * @return uint64_t bytes do maior degrau aceito (o bloco é liberado antes de voltar)
 * @throws std::runtime_error: degrau 0, hipFree recusado ou nenhum degrau aceito
 * @llmdoc Usada apenas no dimensionamento automático sem `linhas_forcadas`, sempre com `alvo` já limitado pela folga
 *   real DXCore + RAM física (nunca com tentativa gigante acima do disponível, que pode envenenar o contexto HIP no
 *   ROCm 10.2 Windows). O bloco de prova é liberado na hora.
 */
inline uint64_t sondar_memoria_livre(uint64_t alvo,uint64_t degrau) {
    if(!degrau) throw std::runtime_error("free memory probing: step 0");
    for(uint64_t b=alvo;b>=degrau;b-=degrau) {
        void* p=nullptr;
        if(hipMalloc(&p,size_t(b))==hipSuccess && p) {
            if(hipFree(p)!=hipSuccess) throw std::runtime_error("hipFree of the free memory probe");
            return b;
        }
        (void)hipGetLastError();
    }
    throw std::runtime_error("free memory probing: the GPU did not accept even "+std::to_string(degrau)+" B");
}

/**
 * Dimensiona o nível quente: S = (memória livre real da GPU − reserva) / 160, ou menos se a linha de comando forçar.
 *
 * @param reserva bytes a deixar livres (2 GiB)
 * @param linhas_forcadas S pedido na linha de comando (0 = o calculado); maior que o calculado é erro
 * @param linhas_minimas linhas de um passo (16·M_max): S abaixo disso é erro
 * @param degrau degrau da sondagem em bytes
 * @return ContaNivelQuente a conta (livre informada e medida, reserva, S, bytes, origem)
 * @throws std::runtime_error: livre ≤ reserva, S < linhas_minimas, S forçado acima do calculado ou falha da sondagem
 * @llmdoc Chamar depois de ligar o programa inteiro (pesos, buffers próprios, estado), para a memória livre ser a real.
 *   Usa `consultar_folga_gpu_real` (DXCore + GlobalMemoryStatusEx no Windows; hipMemGetInfo fora dele). Com
 *   `linhas_forcadas > 0` (produção), valida diretamente contra `livre - reserva` sem disparar sondagem OOM gigante
 *   que envenene o contexto HIP; sem `linhas_forcadas`, confirma o alvo por `sondar_memoria_livre` dentro da folga real.
 */
inline ContaNivelQuente dimensionar_nivel_quente(uint64_t reserva,uint64_t linhas_forcadas,uint64_t linhas_minimas,
                                                 uint64_t degrau=256ull<<20) {
    ContaNivelQuente c;c.reserva=reserva;
    uint64_t livre=0,total=0;
    bool viaDXCore=false;
    const bool confiavel=consultar_folga_gpu_real(livre,total,viaDXCore);
    c.livre_informada=livre;c.via_dxcore=viaDXCore;c.sondada=!confiavel;
    if(!confiavel)
        throw std::runtime_error("hot tier: GPU free memory query unavailable (DXCore/hipMemGetInfo)");
    if(livre<=reserva)
        throw std::runtime_error("hot tier: free memory ("+std::to_string(livre)+" B) does not cover the reservation of "+std::to_string(reserva)+" B");
    const uint64_t alvo=livre-reserva;
    if(linhas_forcadas) {
        c.livre_medida=livre;
        const uint64_t linhasDisponiveis=alvo/LARGURA;
        if(linhas_forcadas>linhasDisponiveis)
            throw std::runtime_error("hot tier: S forced "+std::to_string(linhas_forcadas)+" above the computed "+std::to_string(linhasDisponiveis));
        if(linhas_forcadas<linhas_minimas)
            throw std::runtime_error("hot tier: S = "+std::to_string(linhas_forcadas)+" lines below the minimum of one step ("+std::to_string(linhas_minimas)+")");
        c.linhas=linhas_forcadas;c.bytes=linhas_forcadas*LARGURA;c.forcada=true;
        return c;
    }
    const uint64_t medido=sondar_memoria_livre(alvo,degrau);
    c.livre_medida=medido+reserva;
    const uint64_t linhas=medido/LARGURA;
    if(linhas<linhas_minimas) throw std::runtime_error("hot tier: S = "+std::to_string(linhas)+" lines below the minimum of one step ("+std::to_string(linhas_minimas)+")");
    c.linhas=linhas;c.bytes=linhas*LARGURA;
    return c;
}

/**
 * Fonte do kernel de gravação do passo (hiprtc).
 *
 * @llmdoc engram_gravar_passo(staging, faltas, n, tabela, quente, ids, slots): uma volta por grupo de 16 B. Os
 *   faltas·10 primeiros grupos são as linhas do staging (linha j nos bytes [160·j, 160·j + 160)), gravadas no slot
 *   destinos[j] (I32 logo depois das linhas) do nível quente; com ids não nulo, mais 3·n palavras de 4 B a partir do
 *   byte `tabela` do staging: as 2·n dos ids I64 e as n dos slots I32 da tabela do passo. Só cópia de bytes.
 */
inline constexpr const char* FONTE_GRAVAR_PASSO = R"(
struct alignas(16) Grupo { unsigned x, y, z, w; };
extern "C" __global__ void engram_gravar_passo(const unsigned char* staging, unsigned faltas, unsigned n,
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
    /** Contagem de consultas ao diretório. */
    struct Contagem {
        uint64_t acertos=0;   ///< id já no diretório ao ser consultado (inclui repetição dentro do passo)
        uint64_t faltas=0;    ///< id admitido (linha lida da tabela e gravada na GPU)
        uint64_t despejos=0;  ///< linha menos recente retirada para dar lugar a uma falta
        uint64_t copias=0;    ///< lançamentos do kernel de gravação do passo (0 ou 1 por resolver)
    };

    /**
     * Aloca o buffer na GPU e o diretório.
     *
     * @param capacidade S slots (linhas de 160 B)
     * @param linhas_logicas linhas lógicas da tabela (tamanho do mapa direto)
     * @throws std::runtime_error: capacidade 0 ou ≥ 2³¹ (o slot do device é I32), falha HIP ou falha do hiprtc no
     *   kernel de gravação do passo
     * @llmdoc O mapa direto custa 4 B por linha lógica (1,28 GB com a tabela inteira), e cada slot custa 16 B no host.
     *   O buffer da GPU começa zerado.
     */
    NivelQuente(uint64_t capacidade,uint64_t linhas_logicas):NivelQuente(capacidade,linhas_logicas,nullptr) {}
    /**
     * Usa um buffer da GPU que já existe (o vínculo do nível quente alocado pela sessão, `mk_alocar`) e o diretório.
     *
     * @param capacidade S slots (linhas de 160 B)
     * @param linhas_logicas linhas lógicas da tabela (tamanho do mapa direto)
     * @param gpu_externo buffer FP8 [S][160] na GPU, de quem chama (nullptr = alocar com hipMalloc e liberar no fim)
     * @param stagings quantidade K de stagings fixados no anel (A1.2; [1, 16], padrão 1; no B4 usar serve_lote = 4)
     * @param ja_zerado true somente quando `gpu_externo` já foi zerado pelo chamador (A1.6c; proibido com dono_ == true)
     * @throws std::runtime_error: capacidade/stagings inválidos, dono_ && ja_zerado, falha HIP ou falha do hiprtc
     * @llmdoc A admissão do mk_executar só aceita binding dentro da sessão: o modo serve do mk395_host passa o banco do
     *   vínculo `global.engram.nivel_quente`. A1.2: anel de K stagings + K eventos elimina 3 hipEventSynchronize seriais
     *   por passo mtp_lote no B4. A1.6c: ja_zerado evita dupla zeragem síncrona hipMemset sobre gpu_externo.
     */
    NivelQuente(uint64_t capacidade,uint64_t linhas_logicas,uint8_t* gpu_externo,
                size_t stagings=1,bool ja_zerado=false)
        :cap_(capacidade),gpu_(gpu_externo),dono_(gpu_externo==nullptr) {
        if(!capacidade || capacidade>=0x7fffffffull) throw std::runtime_error("hot tier: capacity outside [1, 2^31)");
        if(linhas_logicas>=SEM_SLOT) throw std::runtime_error("hot tier: logical rows beyond u32 id");
        if(stagings<1 || stagings>16) throw std::runtime_error("hot tier: engram_quente_stagings outside [1, 16]");
        if(dono_ && ja_zerado) throw std::runtime_error("hot tier: already_zeroed=true invalid for own buffer");
        anel_.resize(stagings);
        mapa_.assign(linhas_logicas,SEM_SLOT);
        id_.assign(capacidade,SEM_SLOT); anterior_.assign(capacidade,SEM_SLOT); proximo_.assign(capacidade,SEM_SLOT);
        passo_.assign(capacidade,0);
        gravar_=funcao_gravar_passo();
        if(dono_) verificar(hipMalloc(reinterpret_cast<void**>(&gpu_),capacidade*LARGURA),"hipMalloc of the hot tier");
        if(!ja_zerado) {
            const hipError_t r=hipMemset(gpu_,0,capacidade*LARGURA);
            if(r!=hipSuccess && dono_) { (void)hipFree(gpu_); gpu_=nullptr; }
            verificar(r,"hipMemset of the hot tier");
        }
    }
    NivelQuente(const NivelQuente&)=delete;
    NivelQuente& operator=(const NivelQuente&)=delete;
    /** Libera os stagings fixados do anel, eventos e o buffer da GPU quando ele é do nível quente.
     * @return void
     * @llmdoc Sempre sincroniza todos os slots com gravação pendente antes de liberar eventos e stagings (A1.2).
     */
    ~NivelQuente() {
        for(auto& s : anel_) {
            if(s.pendente && s.evento) (void)hipEventSynchronize(s.evento);
            if(s.evento) (void)hipEventDestroy(s.evento);
            if(s.host) (void)hipHostFree(s.host);
        }
        if(dono_ && gpu_) (void)hipFree(gpu_);
    }

    /** @return size_t quantidade K de slots de staging no anel (A1.2). */
    size_t stagings() const noexcept { return anel_.size(); }

    /**
     * Consulta somente leitura se um id global já reside no nível quente (A1.6a).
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
    /** @return const Contagem& contagem acumulada desde a criação
     * @llmdoc Contagens lógicas dos passos, sem métricas físicas de transporte.
     */
    const Contagem& total() const { return total_; }
    /**
     * Id guardado num slot.
     *
     * @param slot slot
     * @return int64_t id, ou −1 se o slot nunca foi ocupado
     * @throws std::runtime_error: slot fora da capacidade
     * @llmdoc Consulta só o diretório HOST, sem ler o buffer device.
     */
    int64_t id_do_slot(uint64_t slot) const {
        if(slot>=cap_) throw std::runtime_error("slot outside the hot tier");
        return id_[slot]==SEM_SLOT ? -1 : int64_t(id_[slot]);
    }

    /** @llmdoc Fase 1 do resolver concluída sem mutar o diretório: faltas em ordem de id e linhas já no staging. */
    struct PreparoResolver {
        const int64_t* ids=nullptr;      ///< ids do passo planejado (identidade conferida no efetivar)
        size_t n=0;
        bool com_tabela=false;           ///< a tabela do passo vai para a GPU
        uint64_t passo=0;                ///< passo_atual_ no planejamento: outro resolver no meio invalida o preparo
        uint64_t inicio_tabela=0;        ///< byte da tabela do passo no staging
        size_t indice_staging=0;         ///< slot do anel usado neste preparo (A1.2)
        uint64_t geracao_staging=0;      ///< geração do slot no planejamento (detecta reuso/realocação)
        std::vector<int64_t> ids_faltas; ///< ids ausentes, em ordem crescente (ordem das linhas no staging)
    };

    void reservar_preparo(size_t n,bool com_tabela) {
        if(envenenado_) throw std::runtime_error("hot tier poisoned by previous HIP failure: the directory is not reliable");
        if(n>=(1ull<<28)) throw std::runtime_error("hot tier: step beyond the write's u32 indices");
        // Prefill grande usa exclusivamente slot 0 para não multiplicar pico de memória fixada por K (A1.2).
        reservar_staging_slot(0,(uint64_t(n)*(LARGURA+4)+15)/16*16+(com_tabela ? uint64_t(n)*12 : 0));
    }

    PreparoResolver preparar(const int64_t* ids,size_t n,const TabelaPLE& tabela,bool com_tabela) {
        return preparar_no_slot(ids,n,tabela,com_tabela,0);
    }

    /**
     * Fase 1 do resolver gravando no slot `idx` do anel de stagings (A1.2).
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
        prefill_grande::MedicaoHOSTPrefill medicaoPlano("Engram_planejamento_IDS");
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
            std::vector<int64_t> distintos(ids,ids+n);
            std::sort(distintos.begin(),distintos.end());
            distintos.erase(std::unique(distintos.begin(),distintos.end()),distintos.end());
            if(distintos.size()>cap_) throw std::runtime_error("hot tier smaller than the step's distinct rows");
            for(const int64_t id:distintos) if(mapa_[size_t(id)]==SEM_SLOT) p.ids_faltas.push_back(id);
        }
        const size_t f=p.ids_faltas.size();
        p.inicio_tabela=(uint64_t(f)*(LARGURA+4)+15)/16*16;  // linhas [f][160], destinos u32 [f], tabela
        medicaoPlano.concluir();
        if(f || com_tabela)
            prefill_grande::medir_HOST_prefill("Engram_reserva_staging", [&] {
                reservar_staging_slot(idx,p.inicio_tabela+(com_tabela ? uint64_t(n)*12 : 0));
            }, p.inicio_tabela+(com_tabela ? uint64_t(n)*12 : 0), "HOST_mapeado");
        p.geracao_staging=anel_[idx].geracao;
        if(f) {
            prefill_grande::MedicaoHOSTPrefill medicaoLinhas("Engram_leitura_linhas_staging", uint64_t(f)*LARGURA, "arquivo_HOST");
            tabela.ler_linhas(p.ids_faltas.data(),f,anel_[idx].host);
            medicaoLinhas.concluir();
        }
        return p;
    }

    /**
     * Resolve os ids de um passo em slots e grava na GPU as linhas que faltam.
     *
     * @param ids ids globais do passo
     * @param n quantidade
     * @param slots saída [n]: slot de cada id
     * @param tabela tabela FP8 (fonte das faltas)
     * @param ids_gpu destino I64 [n] na GPU da tabela do passo (os ids), ou nullptr para não gravá-la
     * @param slots_gpu destino I32 [n] na GPU da tabela do passo (os slots), nulo junto com ids_gpu
     * @return Contagem deste passo
     * @throws std::runtime_error: os de preparar e os de efetivar
     * @llmdoc preparar (fase 1, sem mutar) seguido de efetivar (cerca do device, fases 2 e 3) na mesma thread. A
     *   cerca vem depois da leitura das linhas: a fase 1 não toca a GPU nem o nível quente, então os bytes gravados
     *   e a ordem das mutações são os mesmos da transação de antes.
     */
    Contagem resolver(const int64_t* ids,size_t n,int32_t* slots,const TabelaPLE& tabela,int64_t* ids_gpu=nullptr,
                      int32_t* slots_gpu=nullptr) {
        if((ids_gpu==nullptr)!=(slots_gpu==nullptr))
            throw std::runtime_error("hot tier: step table with only one of the destinations");
        const auto p=preparar(ids,n,tabela,ids_gpu!=nullptr);
        return efetivar(p,ids,n,slots,ids_gpu,slots_gpu);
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
     * @return Contagem deste passo
     * @throws std::runtime_error: os de preparar e os de efetivar_no_fluxo
     * @llmdoc ENGRAM-FLUXO-DECODE: o mesmo preparar e o mesmo LRU/staging/gravação do resolver; só a cerca do device e a
     *   espera da gravação dão lugar à ordem do stream e ao evento (contrato do chamador em efetivar_no_fluxo).
     */
    Contagem resolver_no_fluxo(const int64_t* ids,size_t n,int32_t* slots,const TabelaPLE& tabela,int64_t* ids_gpu,
                               int32_t* slots_gpu,hipStream_t fluxo) {
        if((ids_gpu==nullptr)!=(slots_gpu==nullptr))
            throw std::runtime_error("hot tier: step table with only one of the destinations");
        // No B4 (anel_.size() > 1), rotaciona o slot para eliminar hipEventSynchronize entre vagas (A1.2).
        const size_t idx=proximo_slot_;
        const auto p=preparar_no_slot(ids,n,tabela,ids_gpu!=nullptr,idx);
        return efetivar_no_fluxo(p,ids,n,slots,ids_gpu,slots_gpu,fluxo);
    }

    /**
     * Fases 2 e 3 do resolver sobre um preparo da mesma identidade: cerca do device, LRU e gravação.
     *
     * @param p preparo devolvido por preparar para estes ids, sem outro resolver no meio
     * @param ids ids globais do passo (os mesmos do preparo)
     * @param n quantidade
     * @param slots saída [n]: slot de cada id
     * @param ids_gpu destino I64 [n] na GPU da tabela do passo, ou nullptr se o preparo não tem tabela
     * @param slots_gpu destino I32 [n] na GPU da tabela do passo, nulo junto com ids_gpu
     * @return Contagem deste passo
     * @throws std::runtime_error: preparo de outra identidade/passo, só um dos destinos da tabela nulo ou objeto
     *   envenenado (antes de mutar), falha da cerca (antes de mutar, sem envenenar), falha HIP no lançamento ou na
     *   espera da gravação (envenena: o buffer da GPU pode ter ficado sem o dado dos slots já apontados)
     * @llmdoc (Cerca) hipDeviceSynchronize: a pré-condição "GPU parada" é imposta aqui, não presumida (um stream
     *   non-blocking pode ainda ler o nível quente). (2) Efetivar o LRU, sem nada que lance: primeiro todos os
     *   acertos do passo vão para a frente e ficam marcados com o passo; depois, na ordem do passo, acerto renova a
     *   posição e falta ocupa um slot nunca usado (em ordem crescente) ou o da cauda, que assim nunca é de um id deste
     *   passo (com ids distintos ≤ S, a cauda é a linha menos recente fora do passo; sem essa marcação prévia, uma
     *   falta despejaria um acerto ainda não visitado e o gather leria a linha errada nos dois slots); os slots de
     *   destino e, com destinos, a tabela do passo vão para o staging. (3) Um lançamento de engram_gravar_passo no
     *   stream nulo lê o staging direto da memória do host e grava as linhas e a tabela do passo, e o
     *   hipStreamSynchronize espera o fim (o staging é reusado no passo seguinte). Sem falta e sem tabela, nenhuma
     *   chamada HIP.
     */
    Contagem efetivar(const PreparoResolver& p,const int64_t* ids,size_t n,int32_t* slots,int64_t* ids_gpu,
                      int32_t* slots_gpu) {
        return efetivar_interno(p,ids,n,slots,ids_gpu,slots_gpu,false,nullptr);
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
     * @return Contagem deste passo
     * @throws std::runtime_error: os de efetivar ou falha da criação/gravação do evento (envenena)
     * @llmdoc Contrato do chamador, no lugar do hipDeviceSynchronize: todo leitor anterior do nível quente ou da
     *   tabela do passo foi enfileirado em `fluxo` ou já terminou (no prefill grande, o bloco anterior termina com
     *   hipStreamSynchronize no concluir e nenhum outro stream lê o nível quente durante o prefill). A gravação entra
     *   em `fluxo` depois do trabalho já enfileirado e antes do consumidor enfileirado a seguir, então o consumidor lê
     *   os mesmos bytes nos mesmos slots que leria com a GPU parada: o LRU é o mesmo código, na mesma ordem, sobre o
     *   mesmo diretório. O HOST não espera a gravação: um evento marca o fim dela e toda escrita seguinte no staging
     *   (preparar, efetivar, reservar_preparo, destrutor) espera esse evento antes (aguardar_gravacao_pendente). Assim
     *   a GPU não fica parada durante o LRU e a submissão; antes ficava ~3,4 ms por bloco [M camada0-excesso-r1].
     *   O stream nulo segue a mesma regra: ele é assíncrono ao HOST e ordenado consigo mesmo (e com os streams
     *   bloqueantes), então a gravação nele fica entre a camada 0 e a PLE do mesmo jeito. A escolha entre parado e no
     *   fluxo é do chamador (publicar_engram_prefill), nunca deduzida do valor do stream.
     */
    Contagem efetivar_no_fluxo(const PreparoResolver& p,const int64_t* ids,size_t n,int32_t* slots,int64_t* ids_gpu,
                               int32_t* slots_gpu,hipStream_t fluxo) {
        return efetivar_interno(p,ids,n,slots,ids_gpu,slots_gpu,true,fluxo);
    }

    /**
     * Espera a gravação enfileirada por efetivar_no_fluxo antes de qualquer reescrita do staging.
     *
     * @return void
     * @throws std::runtime_error: falha do hipEventSynchronize (a gravação pode não ter chegado à GPU)
     * @llmdoc Sem gravação pendente, nenhuma chamada HIP. Pode rodar na thread auxiliar do preparar: lá só lê
     *   gravacaoPendente_ (a thread dona não o escreve enquanto o preparo corre) e não o limpa; quem limpa é a
     *   thread dona (efetivar, reservar_preparo), e uma segunda espera num evento já concluído não custa trabalho.
     */
    void aguardar_gravacao_pendente() const {
        for(size_t i=0;i<anel_.size();++i) aguardar_slot(i);
    }

private:
    struct EntradaStaging {
        uint8_t* host=nullptr;
        uint8_t* gpu=nullptr;
        uint64_t bytes=0;
        hipEvent_t evento=nullptr;
        bool pendente=false;
        uint64_t geracao=0;
    };

    void aguardar_slot(size_t idx) const {
        const EntradaStaging& s=anel_[idx];
        if(!s.pendente) return;
        verificar(prefill_grande::medir_HOST_prefill("Engram_espera_gravacao_no_fluxo", [&] {
            return hipEventSynchronize(s.evento);
        }),"hipEventSynchronize of the Engram write enqueued on the stream");
    }

    void concluir_slot(size_t idx) {
        aguardar_slot(idx);
        anel_[idx].pendente=false;
    }

    void aguardar_todos_slots() {
        for(size_t i=0;i<anel_.size();++i) concluir_slot(i);
        tem_fluxo_pendente_=false;
    }

    Contagem efetivar_interno(const PreparoResolver& p,const int64_t* ids,size_t n,int32_t* slots,int64_t* ids_gpu,
                              int32_t* slots_gpu,bool noFluxo,hipStream_t fluxo) {
        if(envenenado_) throw std::runtime_error("hot tier poisoned by previous HIP failure: the directory is not reliable");
        if((ids_gpu==nullptr)!=(slots_gpu==nullptr))
            throw std::runtime_error("hot tier: step table with only one of the destinations");
        if(p.indice_staging>=anel_.size())
            throw std::runtime_error("hot tier: preparation with invalid staging index");
        EntradaStaging& slotSt=anel_[p.indice_staging];
        if(p.ids!=ids || p.n!=n || p.com_tabela!=(ids_gpu!=nullptr) || p.passo!=passo_atual_ ||
           p.geracao_staging!=slotSt.geracao)
            throw std::runtime_error("hot tier: preparation of another identity or with another resolver in between");
        if(noFluxo) {
            bool algum_pendente=false;
            for(const auto& s : anel_) if(s.pendente) { algum_pendente=true; break; }
            if(algum_pendente && tem_fluxo_pendente_ && ultimo_fluxo_pendente_!=fluxo)
                throw std::runtime_error("NivelQuente multi-staging requires the same stream across pending writes");
            concluir_slot(p.indice_staging);
        } else {
            aguardar_todos_slots();
        }
        const std::vector<int64_t>& ids_faltas=p.ids_faltas;
        const size_t f=ids_faltas.size();
        const bool gravar=f || ids_gpu;
        const uint64_t inicio_tabela=p.inicio_tabela;
        if(gravar && !noFluxo)
            verificar(prefill_grande::medir_HOST_prefill("Engram_cerca_device_existente", [&] {
                return hipDeviceSynchronize();
            }),"hipDeviceSynchronize before writing the hot tier");
        if(gravar && noFluxo && !slotSt.evento)
            verificar(hipEventCreateWithFlags(&slotSt.evento,hipEventDisableTiming),
                      "hipEventCreateWithFlags of the Engram write on the stream");
        // Fase 2: efetivar o diretório (nada lança daqui até a gravação).
        prefill_grande::MedicaoHOSTPrefill medicaoDiretorio("Engram_diretorio_e_tabela_staging", ids_gpu ? uint64_t(n)*12 : 0, "HOST_mapeado");
        ++passo_atual_;
        Contagem c;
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
                passo_[s]=passo_atual_; slots[i]=int32_t(s); ++c.acertos;
                continue;
            }
            if(usados_<cap_) s=uint32_t(usados_++);
            else {
                s=cauda_;
                if(passo_[s]==passo_atual_) {  // impossível após a guarda de distintos; se ocorrer, o diretório já mudou
                    envenenado_=true;
                    throw std::runtime_error("hot tier: current step tail after the distinct guard (poisoned)");
                }
                mapa_[id_[s]]=SEM_SLOT; desligar(s); ++c.despejos;
            }
            mapa_[size_t(id)]=s; id_[s]=uint32_t(id); ligar_na_frente(s);
            passo_[s]=passo_atual_; slots[i]=int32_t(s); ++c.faltas;
            destinos[std::lower_bound(ids_faltas.begin(),ids_faltas.end(),id)-ids_faltas.begin()]=s;
        }
        if(ids_gpu) {
            std::memcpy(slotSt.host+inicio_tabela,ids,n*8);
            std::memcpy(slotSt.host+inicio_tabela+uint64_t(n)*8,slots,n*4);
        }
        medicaoDiretorio.concluir();
        // Fase 3: um lançamento grava as linhas das faltas e a tabela do passo; falha HIP envenena.
        if(gravar) {
            const uint64_t grupos=uint64_t(f)*(LARGURA/16)+(ids_gpu ? 3*uint64_t(n) : 0);
            uint8_t* staging_gpu=slotSt.gpu;
            uint32_t faltas32=uint32_t(f), n32=uint32_t(n);
            unsigned long long tabela_bytes=inicio_tabela;
            uint8_t* quente=gpu_;
            uint32_t* ids32=reinterpret_cast<uint32_t*>(ids_gpu);
            uint32_t* slots32=reinterpret_cast<uint32_t*>(slots_gpu);
            void* args[]={&staging_gpu,&faltas32,&n32,&tabela_bytes,&quente,&ids32,&slots32};
            const uint32_t blocos=uint32_t(std::min<uint64_t>((grupos+255)/256,64));
            const hipStream_t fluxoGravacao=noFluxo ? fluxo : nullptr;
            hipError_t r=prefill_grande::medir_HOST_prefill("Engram_publicacao_kernel_submissao", [&] {
                return hipModuleLaunchKernel(gravar_,blocos,1,1,256,1,1,0,fluxoGravacao,args,nullptr);
            }, uint64_t(f)*LARGURA+(ids_gpu ? uint64_t(n)*12 : 0), "HOST_mapeado_para_device_por_kernel");
            if(r!=hipSuccess) envenenado_=true;
            verificar(r,"hipModuleLaunchKernel of the Engram step write");
            if(noFluxo) {
                r=hipEventRecord(slotSt.evento,fluxo);
                if(r!=hipSuccess) envenenado_=true;
                verificar(r,"hipEventRecord of the Engram step write on the stream");
                slotSt.pendente=true;
                ++slotSt.geracao;
                tem_fluxo_pendente_=true;
                ultimo_fluxo_pendente_=fluxo;
                proximo_slot_=(p.indice_staging+1)%anel_.size();
            } else {
                r=prefill_grande::medir_HOST_prefill("Engram_cerca_publicacao_existente", [&] {
                    return hipStreamSynchronize(nullptr);
                });
                if(r!=hipSuccess) envenenado_=true;
                verificar(r,"hipStreamSynchronize of the Engram step write");
                ++slotSt.geracao;
            }
            ++c.copias;
        }
        total_.acertos+=c.acertos; total_.faltas+=c.faltas; total_.despejos+=c.despejos; total_.copias+=c.copias;
        return c;
    }

public:
    /** @return bool o objeto foi envenenado por falha HIP no meio de uma transação
     * @llmdoc Objeto envenenado recusa qualquer próximo resolver, sem recuperação implícita.
     */
    bool envenenado() const { return envenenado_; }

private:
    std::vector<EntradaStaging> anel_;           ///< anel de K stagings fixados + eventos (A1.2)
    size_t proximo_slot_=0;                      ///< próximo slot circular para resolver_no_fluxo
    bool tem_fluxo_pendente_=false;              ///< algum slot pendente tem stream registrado
    hipStream_t ultimo_fluxo_pendente_=nullptr;  ///< invariante de stream único entre gravações pendentes
    uint64_t cap_, usados_=0, passo_atual_=0;
    bool envenenado_=false;                      ///< falha HIP após mutar o diretório: o nível quente não é confiável
    std::vector<uint32_t> mapa_;                 ///< id → slot (SEM_SLOT = ausente)
    std::vector<uint32_t> id_, anterior_, proximo_;  ///< por slot: id e vizinhos na lista LRU
    std::vector<uint64_t> passo_;                ///< por slot: último passo que o usou (proteção contra despejo)
    uint32_t cabeca_=SEM_SLOT, cauda_=SEM_SLOT;  ///< mais recente e menos recente
    uint8_t* gpu_=nullptr;
    bool dono_=true;                             ///< gpu_ alocado aqui (hipMalloc) e liberado no destrutor
    hipFunction_t gravar_=nullptr;               ///< engram_gravar_passo (funcao_gravar_passo)
    Contagem total_;

    /**
     * Garante staging fixado e mapeado no slot `idx` do anel com pelo menos `bytes`.
     *
     * @param idx índice do slot no anel [0, anel_.size())
     * @param bytes tamanho pedido
     * @return void
     * @throws std::runtime_error: falha do hipHostMalloc/hipHostGetDevicePointer
     * @llmdoc Cresce apenas o slot `idx` sem realocar nem inflar os demais slots do anel (A1.2).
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

/** Tabela de um passo: ids e slots, também gravados na GPU. */
struct PassoEngram {
    std::vector<int64_t> ids;   ///< [tokens][16]
    std::vector<int32_t> slots; ///< [tokens][16]
    NivelQuente::Contagem contagem;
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
 * @return PassoEngram ids calculados e slots dimensionados (contagem zerada)
 * @throws std::runtime_error: requisições fora de [1, 8], inícios fora do contrato do PLE_HASH, destino nulo ou os de
 *   ids_ngram
 * @llmdoc Parte comum de preparar_passo e preparar_passo_no_fluxo, na ordem de antes (forma, destinos, ids).
 */
inline PassoEngram ids_do_passo(const TabelaPLE& tabela,const int64_t* tokens,size_t total_tokens,const int32_t* inicios,
                                uint32_t requisicoes,const int64_t* contextos,int64_t eos,const int64_t* ids_gpu,
                                const int32_t* slots_gpu) {
    PassoEngram p;
    if(!requisicoes || requisicoes>8) throw std::runtime_error("preparar_passo: requests outside [1, 8]");
    if(inicios[0]!=0 || inicios[requisicoes]<1 || inicios[requisicoes]>int32_t(TOKENS_PASSO_MAX))
        throw std::runtime_error("preparar_passo: starts outside the PLE_HASH contract");
    const size_t n=size_t(inicios[requisicoes])*CABECAS;
    p.ids.resize(n); p.slots.resize(n);
    if(!ids_gpu || !slots_gpu) throw std::runtime_error("preparar_passo: step table destination null");
    ids_ngram(tabela.constantes(),tokens,total_tokens,inicios,requisicoes,contextos,eos,p.ids.data());
    return p;
}

/**
 * Prepara o passo antes do lançamento: ids n-gram, resolução no nível quente e tabela do passo na GPU.
 *
 * @param tabela tabela FP8
 * @param quente nível quente
 * @param tokens tokens do passo
 * @param total_tokens tokens do passo (tamanho de tokens; conferido contra inicios[requisicoes])
 * @param inicios [requisicoes + 1] início de cada requisição em tokens
 * @param requisicoes requisições
 * @param contextos [requisicoes][2] tokens anteriores (o mais antigo primeiro)
 * @param eos token de fim de sequência
 * @param ids_gpu destino I64 [tokens·16] na GPU (o a1 do gather Engram)
 * @param slots_gpu destino I32 [tokens·16] na GPU (o a2 do gather Engram)
 * @return PassoEngram ids, slots e contagem
 * @throws std::runtime_error: destino nulo, os de ids_ngram (forma do passo conferida antes de tocar o nível quente)
 *   ou os de NivelQuente::resolver
 * @llmdoc Síncrono: a forma é conferida antes de tudo (requisições ≤ 8 e ids ≤ 64·16 cabem no passo) e o resolver
 *   impõe a GPU parada por hipDeviceSynchronize. A tabela do passo vai para a GPU no mesmo lançamento que grava as
 *   linhas das faltas (NivelQuente::resolver): uma chamada de gravação por passo, qualquer que seja M. O gather
 *   confere na admissão que os ids do device (PLE_HASH) são estes.
 */
inline PassoEngram preparar_passo(const TabelaPLE& tabela,NivelQuente& quente,const int64_t* tokens,size_t total_tokens,
                                  const int32_t* inicios,uint32_t requisicoes,const int64_t* contextos,int64_t eos,
                                  int64_t* ids_gpu,int32_t* slots_gpu) {
    PassoEngram p=ids_do_passo(tabela,tokens,total_tokens,inicios,requisicoes,contextos,eos,ids_gpu,slots_gpu);
    p.contagem=quente.resolver(p.ids.data(),p.ids.size(),p.slots.data(),tabela,ids_gpu,slots_gpu);
    return p;
}

/**
 * Prepara o passo sem parar a GPU: os mesmos ids e a mesma resolução de preparar_passo, com a gravação enfileirada.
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
 * @return PassoEngram ids, slots e contagem
 * @throws std::runtime_error: os de ids_do_passo e os de NivelQuente::resolver_no_fluxo
 * @llmdoc ENGRAM-FLUXO-DECODE (verify do decode em lote): contrato do chamador do efetivar_no_fluxo — nenhum leitor do
 *   nível quente nem da tabela do passo em voo fora de `fluxo`, e o consumidor enfileirado depois em `fluxo`. Bytes e
 *   ordem LRU iguais aos do preparar_passo.
 */
inline PassoEngram preparar_passo_no_fluxo(const TabelaPLE& tabela,NivelQuente& quente,const int64_t* tokens,
                                           size_t total_tokens,const int32_t* inicios,uint32_t requisicoes,
                                           const int64_t* contextos,int64_t eos,int64_t* ids_gpu,int32_t* slots_gpu,
                                           hipStream_t fluxo) {
    PassoEngram p=ids_do_passo(tabela,tokens,total_tokens,inicios,requisicoes,contextos,eos,ids_gpu,slots_gpu);
    p.contagem=quente.resolver_no_fluxo(p.ids.data(),p.ids.size(),p.slots.data(),tabela,ids_gpu,slots_gpu,fluxo);
    return p;
}

/**
 * Confere o bloco de verificação MTP conhecido no host.
 *
 * @param tokens [requisições][4], âncora seguida dos três drafts
 * @param contextos [requisições][2], estado anterior à âncora
 * @return uint32_t número de requisições
 * @throws std::runtime_error bloco vazio, incompleto, maior que oito requisições ou contexto de outra forma
 * @llmdoc A forma fixa impede preparar os tokens separadamente e despejar uma linha necessária ao mesmo verify.
 */
inline uint32_t requisicoes_bloco_mtp(const std::vector<int64_t>& tokens,const std::vector<int64_t>& contextos) {
    if(tokens.empty() || tokens.size()>32 || tokens.size()%4 || contextos.size()!=tokens.size()/2)
        throw std::runtime_error("MTP block: requires 1..8 requests of four tokens and two context tokens");
    return uint32_t(tokens.size()/4);
}

/**
 * Prepara todas as linhas Engram da âncora e dos três drafts para uma verificação separada.
 *
 * @param tabela tabela FP8 @param quente nível quente
 * @param tokens [requisições][4], âncora e d1..d3 já conhecidos no host
 * @param contextos [requisições][2] antes da âncora; não é alterado
 * @param eos token que interrompe o n-grama
 * @param ids_gpu destino I64 [requisições·64] @param slots_gpu destino I32 [requisições·64]
 * @return PassoEngram tabela de todos os tokens
 * @throws std::runtime_error forma inválida ou falha de preparar_passo
 * @llmdoc Uma chamada ao resolver protege simultaneamente os ids do bloco contra despejo. O host deve lançar e
 *   terminar o verify antes de preparar outro passo no mesmo nível quente. Não é D2/D3 intrakernel: requer a leitura
 *   dos drafts antes do lançamento. O contexto só pode ser publicado após o aceite com contextos_apos_bloco_mtp.
 */
inline PassoEngram preparar_bloco_mtp(const TabelaPLE& tabela,NivelQuente& quente,const std::vector<int64_t>& tokens,
                                     const std::vector<int64_t>& contextos,int64_t eos,
                                     int64_t* ids_gpu,int32_t* slots_gpu) {
    const uint32_t r=requisicoes_bloco_mtp(tokens,contextos);
    std::array<int32_t,9> inicios{};
    for(uint32_t i=0;i<=r;++i) inicios[i]=int32_t(4*i);
    return preparar_passo(tabela,quente,tokens.data(),tokens.size(),inicios.data(),r,contextos.data(),eos,
                         ids_gpu,slots_gpu);
}

/**
 * Calcula o contexto n-gram publicado depois da verificação, sem alterar a origem.
 *
 * @param tokens [requisições][4], mesmo bloco fornecido a preparar_bloco_mtp
 * @param contextos [requisições][2] antes da âncora
 * @param num_bonus [requisições], drafts aceitos em 0..3 (CORPO 64)
 * @return std::vector<int64_t> contexto depois da âncora e dos drafts aceitos, antigo primeiro
 * @throws std::runtime_error forma ou aceite inválido
 * @llmdoc Confere todos os aceites antes de calcular. Zero drafts ainda consome a âncora; o token de substituição
 *   (próximo) não está consumido. EOS é guardado literalmente, como a janela n-gram da F5; ids_ngram aplica a quebra.
 */
inline std::vector<int64_t> contextos_apos_bloco_mtp(const std::vector<int64_t>& tokens,
    const std::vector<int64_t>& contextos,const std::vector<int32_t>& num_bonus) {
    const uint32_t r=requisicoes_bloco_mtp(tokens,contextos);
    if(num_bonus.size()!=r) throw std::runtime_error("MTP block: requires one acceptance per request");
    for(const int32_t a:num_bonus)
        if(a<0 || a>3) throw std::runtime_error("MTP block: num_bonus outside [0, 3]");
    std::vector<int64_t> novos(contextos);
    for(uint32_t i=0;i<r;++i) {
        const uint32_t a=uint32_t(num_bonus[i]);
        novos[2*i]=a ? tokens[4*i+a-1] : contextos[2*i+1];
        novos[2*i+1]=tokens[4*i+a];
    }
    return novos;
}

}  // namespace megakernel::engram
