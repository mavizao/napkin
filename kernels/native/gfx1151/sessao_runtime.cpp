// Sessão HIP nativa (NAPKIN / gfx1151): faixas de memória, cópias e janelas de lote.
// Responsabilidades: implementar os exports mk_* de sessao_runtime.h usados pelos executores nativos da biblioteca
// compartilhada (criação/destruição, alocação, cópias H2D/D2H, cerca dos lotes e diagnóstico de erro).
// @package megakernel.native.gfx1151
// @llmdoc Incluído diretamente em kernels/host_win/mk395_host.cpp.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "sessao_runtime.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace megakernel::host {
/** Converte falha HIP em exceção. @param e código devolvido @throws std::runtime_error quando e != hipSuccess */
inline void hip(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
/** Recusa com mensagem. @param ok condição exigida @param mensagem texto do erro @throws std::runtime_error quando falsa */
inline void exigir(bool ok, const char* mensagem) { if (!ok) throw std::runtime_error(mensagem); }
}

using namespace megakernel;
using namespace megakernel::host;

namespace {

thread_local std::string erro_criacao;

/** Estado da sessão HIP nativa (alocações próprias, faixas vinculáveis e cerca de lote). */
struct Sessao {
    std::vector<void*> alocacoes;
    std::vector<std::pair<uint64_t, uint64_t>> faixas;
    /** Faixa de endereços sem memória física (`mk_reservar`): `mk_comprometer` mapeia seus grânulos sob demanda. */
    struct Reserva {
        uint64_t base = 0, bytes = 0, granulo = 0;
        int dispositivo = 0;
        std::vector<hipMemGenericAllocationHandle_t> blocos;  ///< um por grânulo; nulo = ainda sem memória
    };
    std::vector<Reserva> reservas;
    hipEvent_t fim = nullptr;  ///< cerca do lote fechado antes da conclusão
    std::string erro;
    std::mutex mutex;
    struct LoteReplays {
        bool ativo = false;
        bool fechado = false;
        uint64_t stream = 0;
    } lote;

    ~Sessao() {
        if (lote.ativo) (void)hipStreamSynchronize(reinterpret_cast<hipStream_t>(lote.stream));
        if (fim) (void)hipEventDestroy(fim);
        for (void* p : alocacoes) (void)hipFree(p);
        for (auto& r : reservas) {
            for (size_t i = 0; i < r.blocos.size(); ++i) {
                if (!r.blocos[i]) continue;
                (void)hipMemUnmap(reinterpret_cast<void*>(r.base + i * r.granulo), size_t(r.granulo));
                (void)hipMemRelease(r.blocos[i]);
            }
            (void)hipMemAddressFree(reinterpret_cast<void*>(r.base), size_t(r.bytes));
        }
    }

    /**
     * Verifica se o intervalo `[endereco, endereco + bytes)` pertence a alguma faixa registrada na sessão.
     *
     * @param endereco endereço base na GPU
     * @param bytes tamanho em bytes
     * @return bool verdadeiro se inteiramente contido em alguma faixa da sessão
     * @llmdoc Cobre tanto alocações próprias quanto bancos de peso adotados do residente (`faixas`).
     */
    bool possui(uint64_t endereco, uint64_t bytes) const {
        if (!endereco || bytes > std::numeric_limits<size_t>::max()) return false;
        for (auto faixa : faixas) {
            if (endereco >= faixa.first && endereco - faixa.first <= faixa.second &&
                bytes <= faixa.second - (endereco - faixa.first)) {
                return true;
            }
        }
        return false;
    }
};

/**
 * Corpo comum dos exports mk_*: trava a sessão e converte exceção em código de erro.
 *
 * @tparam F função que recebe a sessão
 * @param ptr sessão
 * @param f trabalho da chamada
 * @return int 0 em sucesso; -1 com o erro registrado na sessão (ou em erro_criacao para sessão nula)
 * @llmdoc Toda exceção vira código -1 com diagnóstico recuperável por `mk_erro`.
 */
template<class F>
int chamada(void* ptr, F&& f) {
    if (!ptr) {
        erro_criacao = "Null session";
        return -1;
    }
    auto& s = *static_cast<Sessao*>(ptr);
    std::lock_guard<std::mutex> guard(s.mutex);
    try {
        s.erro.clear();
        hip(hipSetDevice(0));
        f(s);
        return 0;
    } catch (const std::exception& e) {
        s.erro = e.what();
        return -1;
    } catch (...) {
        s.erro = "Unknown native failure";
        return -1;
    }
}

/**
 * Recusa a abertura de um lote enquanto outro está aberto.
 *
 * @param s sessão
 * @return void
 * @throws std::runtime_error se um lote estiver aberto sem `mk_lote_concluir`
 */
void exigir_sem_lote(const Sessao& s) {
    exigir(!s.lote.ativo, "Synchronous operation rejected with open batch; finish with mk_lote_concluir");
}

/**
 * Conclui o lote nativo aberto no stream.
 *
 * @param s sessão
 * @param stream stream do lote
 * @return void
 * @throws std::runtime_error lote inativo, stream divergente ou erro HIP
 * @llmdoc Lote fechado sonda `hipEventQuery(s.fim)` em user-space antes de recorrer a `hipEventSynchronize(s.fim)`, sem
 *   aguardar o que entrou na fila depois dela; lote ainda aberto espera o stream inteiro, que termina no próprio lote.
 */
void concluir_lote(Sessao& s, uint64_t stream) {
    exigir(s.lote.ativo && s.lote.stream == stream, "Completion without an open batch in this stream");
    const bool fechado = s.lote.fechado;
    s.lote = Sessao::LoteReplays{};
    const auto fila = reinterpret_cast<hipStream_t>(stream);
    if (fechado) {
        for (int tentativa = 0; tentativa < 64; ++tentativa) {
            const hipError_t est = hipEventQuery(s.fim);
            if (est == hipSuccess) return;
            if (est != hipErrorNotReady) hip(est);
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
        hip(hipEventSynchronize(s.fim));
        return;
    }
    hip(hipStreamSynchronize(fila));
}

}  // namespace

/**
 * Cria uma sessão HIP nativa.
 *
 * @return void* ponteiro opaco da sessão, ou nullptr em erro (consultável via `mk_erro(nullptr)`)
 * @llmdoc Inicializa o dispositivo HIP 0, registra a contagem de MPs e cria o evento da cerca de lote, sem carimbo de
 *   tempo (hipEventDisableTiming): ninguém lê duração por ele.
 */
extern "C" MK_API void* mk_criar() {
    try {
        erro_criacao.clear();
        hip(hipSetDevice(0));
        auto s = std::make_unique<Sessao>();
        int mps = 0;
        hip(hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, 0));
        exigir(mps > 0, "Multiprocessors unavailable");
        std::printf("Native session: multiprocessadores=%d\n", mps);
        std::fflush(stdout);
        hip(hipEventCreateWithFlags(&s->fim, hipEventDisableTiming));
        return s.release();
    } catch (const std::exception& e) {
        erro_criacao = e.what();
        return nullptr;
    } catch (...) {
        erro_criacao = "Unknown native failure";
        return nullptr;
    }
}

/**
 * Destrói a sessão e libera as alocações dela.
 *
 * @param ptr sessão
 * @return int 0
 * @llmdoc As faixas adotadas do residente não são liberadas.
 */
extern "C" MK_API int mk_destruir_verificado(void* ptr) {
    delete static_cast<Sessao*>(ptr);
    return 0;
}

/**
 * Aloca um banco na GPU, liberado com a sessão.
 *
 * @param ptr sessão
 * @param bytes tamanho positivo em bytes
 * @return uint64_t endereço device ou 0 em erro
 * @llmdoc A falta de memória não toca a GPU: o erro HIP pendente é consumido aqui, senão o motor o acharia no fim da
 *   troca e o residente se daria por contaminado. Qualquer outro erro continua pendente.
 */
extern "C" MK_API uint64_t mk_alocar(void* ptr, uint64_t bytes) {
    uint64_t endereco = 0;
    if (chamada(ptr, [&](Sessao& s) {
        exigir(bytes && bytes <= std::numeric_limits<size_t>::max(), "Empty/excessive allocation");
        s.alocacoes.reserve(s.alocacoes.size() + 1);
        s.faixas.reserve(s.faixas.size() + 1);
        void* p = nullptr;
        const hipError_t e = hipMalloc(&p, size_t(bytes));
        if (e == hipErrorOutOfMemory) (void)hipGetLastError();
        if (e != hipSuccess || !p)
            throw std::runtime_error("hipMalloc ordinal=" + std::to_string(s.alocacoes.size() + 1) + " bytes=" +
                                     std::to_string(bytes) + ": " + hipGetErrorString(e));
        s.alocacoes.push_back(p);
        endereco = reinterpret_cast<uint64_t>(p);
        s.faixas.push_back({endereco, bytes});
    })) return 0;
    return endereco;
}

/** Memória física de um grânulo de reserva, no dispositivo da sessão. */
static hipMemAllocationProp propriedade_granulo(int dispositivo) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dispositivo;
    return prop;
}

/**
 * Reserva uma faixa de endereços na GPU sem memória física, liberada com a sessão (KV preguiçoso).
 *
 * @param ptr sessão
 * @param bytes tamanho positivo em bytes
 * @return uint64_t endereço base ou 0 em erro (sem memória virtual HIP no dispositivo, por exemplo: quem chama aloca inteiro)
 * @llmdoc A faixa vale para `possui` desde já; nenhum kernel pode tocá-la antes de `mk_comprometer` mapear o trecho.
 *   Grânulo = o recomendado pelo HIP, no mínimo 2 MiB, para poucas operações de mapa à medida que o pool cresce.
 */
extern "C" MK_API uint64_t mk_reservar(void* ptr, uint64_t bytes) {
    uint64_t endereco = 0;
    if (chamada(ptr, [&](Sessao& s) {
        exigir(bytes && bytes <= std::numeric_limits<size_t>::max(), "Empty/excessive reservation");
        int dispositivo = 0, vmm = 0;
        hip(hipGetDevice(&dispositivo));
        hip(hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dispositivo));
        exigir(vmm != 0, "HIP virtual memory is not supported on this device");
        const hipMemAllocationProp prop = propriedade_granulo(dispositivo);
        size_t g = 0;
        hip(hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended));
        const uint64_t granulo = std::max<uint64_t>(uint64_t(g), 2ull << 20);
        const uint64_t total = (bytes + granulo - 1) / granulo * granulo;
        s.reservas.reserve(s.reservas.size() + 1);
        s.faixas.reserve(s.faixas.size() + 1);
        void* base = nullptr;
        hip(hipMemAddressReserve(&base, size_t(total), size_t(granulo), nullptr, 0));
        endereco = reinterpret_cast<uint64_t>(base);
        s.reservas.push_back({endereco, total, granulo, dispositivo,
                              std::vector<hipMemGenericAllocationHandle_t>(size_t(total / granulo), nullptr)});
        s.faixas.push_back({endereco, bytes});
    })) return 0;
    return endereco;
}

/**
 * Dá memória física zerada a `[endereco, endereco + bytes)` de uma faixa de `mk_reservar`; grânulos já mapeados ficam.
 *
 * @param ptr sessão
 * @param endereco início do trecho, dentro de uma reserva
 * @param bytes tamanho do trecho (0 = nada a fazer)
 * @return int 0 em sucesso; -1 com o erro na sessão
 * @llmdoc A falta de memória não toca a GPU, como em `mk_alocar`: o erro HIP pendente é consumido e o trecho continua sem
 *   mapa, para que o pool recuse a requisição em vez de contaminar o residente. O zero vale o `hipMemset` da alocação
 *   inteira, de modo que a primeira escrita de cada página encontra o mesmo estado de antes (δ = 0).
 */
extern "C" MK_API int mk_comprometer(void* ptr, uint64_t endereco, uint64_t bytes) {
    return chamada(ptr, [&](Sessao& s) {
        if (!bytes) return;
        auto* r = static_cast<Sessao::Reserva*>(nullptr);
        for (auto& x : s.reservas)
            if (endereco >= x.base && endereco - x.base <= x.bytes && bytes <= x.bytes - (endereco - x.base)) { r = &x; break; }
        exigir(r != nullptr, "Commit outside a reservation");
        const hipMemAllocationProp prop = propriedade_granulo(r->dispositivo);
        hipMemAccessDesc acesso{};
        acesso.location = prop.location;
        acesso.flags = hipMemAccessFlagsProtReadWrite;
        const uint64_t i0 = (endereco - r->base) / r->granulo, i1 = (endereco - r->base + bytes + r->granulo - 1) / r->granulo;
        for (uint64_t i = i0; i < i1; ++i) {
            if (r->blocos[size_t(i)]) continue;
            void* em = reinterpret_cast<void*>(r->base + i * r->granulo);
            hipMemGenericAllocationHandle_t bloco = nullptr;
            hipError_t e = hipMemCreate(&bloco, size_t(r->granulo), &prop, 0);
            if (e == hipErrorOutOfMemory) (void)hipGetLastError();
            if (e != hipSuccess) throw std::runtime_error(std::string("hipMemCreate: ") + hipGetErrorString(e));
            e = hipMemMap(em, size_t(r->granulo), 0, bloco, 0);
            if (e == hipSuccess) e = hipMemSetAccess(em, size_t(r->granulo), &acesso, 1);
            if (e == hipSuccess) e = hipMemset(em, 0, size_t(r->granulo));
            if (e != hipSuccess) {
                (void)hipMemUnmap(em, size_t(r->granulo));
                (void)hipMemRelease(bloco);
                if (e == hipErrorOutOfMemory) (void)hipGetLastError();
                throw std::runtime_error(std::string("hipMemMap: ") + hipGetErrorString(e));
            }
            r->blocos[size_t(i)] = bloco;
        }
    });
}

/** @param ptr sessão @param endereco destino @param dados origem host @param bytes tamanho @return int 0 em sucesso */
extern "C" MK_API int mk_escrever(void* ptr, uint64_t endereco, const void* dados, uint64_t bytes) {
    return chamada(ptr, [&](Sessao& s) {
        exigir((dados || !bytes) && s.possui(endereco, bytes), "Write outside the session or null data");
        if (bytes) hip(hipMemcpy(reinterpret_cast<void*>(endereco), dados, size_t(bytes), hipMemcpyHostToDevice));
    });
}

/**
 * Abre um lote no stream do chamador (executores nativos).
 *
 * @param ptr sessão
 * @param stream stream HIP do lote (0 = stream nulo)
 * @return int 0 em sucesso
 * @llmdoc Só estado HOST: nada entra na fila da GPU.
 */
extern "C" MK_API int mk_lote_iniciar(void* ptr, uint64_t stream) {
    return chamada(ptr, [&](Sessao& s) {
        exigir_sem_lote(s);
        s.lote = Sessao::LoteReplays{true, false, stream};
    });
}

/**
 * Enfileira o evento `fim` no stream do lote sem esperar a GPU.
 *
 * @param ptr sessão
 * @param stream stream do lote
 * @return int 0 em sucesso
 */
extern "C" MK_API int mk_lote_fechar(void* ptr, uint64_t stream) {
    return chamada(ptr, [&](Sessao& s) {
        exigir(s.lote.ativo && s.lote.stream == stream, "Close without an open batch on this stream");
        exigir(!s.lote.fechado, "Batch already closed");
        hip(hipEventRecord(s.fim, reinterpret_cast<hipStream_t>(stream)));
        s.lote.fechado = true;
    });
}

/** @param ptr sessão @param stream stream @return int 0 em sucesso */
extern "C" MK_API int mk_lote_concluir(void* ptr, uint64_t stream) {
    return chamada(ptr, [&](Sessao& s) { concluir_lote(s, stream); });
}

/**
 * Encerra um lote aberto cujo fim o chamador já viu, sem esperar a GPU.
 *
 * @param ptr sessão
 * @param stream stream do lote
 * @return int 0 em sucesso
 * @llmdoc Só estado HOST. O chamador responde por ter visto o último lançamento do lote terminar.
 */
extern "C" MK_API int mk_lote_encerrar(void* ptr, uint64_t stream) {
    return chamada(ptr, [&](Sessao& s) {
        exigir(s.lote.ativo && !s.lote.fechado && s.lote.stream == stream, "End without an open batch in this stream");
        s.lote = Sessao::LoteReplays{};
    });
}

/** @param ptr sessão @return const char* última mensagem de erro */
extern "C" MK_API const char* mk_erro(void* ptr) {
    return ptr ? static_cast<Sessao*>(ptr)->erro.c_str() : erro_criacao.c_str();
}

