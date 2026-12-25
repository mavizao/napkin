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
 * @llmdoc Lote fechado espera a cerca `fim`, sem aguardar o que entrou na fila depois dela; lote ainda aberto espera o
 *   stream inteiro, que termina no próprio lote.
 */
void concluir_lote(Sessao& s, uint64_t stream) {
    exigir(s.lote.ativo && s.lote.stream == stream, "Completion without an open batch in this stream");
    const bool fechado = s.lote.fechado;
    s.lote = Sessao::LoteReplays{};
    const auto fila = reinterpret_cast<hipStream_t>(stream);
    hip(fechado ? hipEventSynchronize(s.fim) : hipStreamSynchronize(fila));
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
 */
extern "C" MK_API uint64_t mk_alocar(void* ptr, uint64_t bytes) {
    uint64_t endereco = 0;
    if (chamada(ptr, [&](Sessao& s) {
        exigir(bytes && bytes <= std::numeric_limits<size_t>::max(), "Empty/excessive allocation");
        s.alocacoes.reserve(s.alocacoes.size() + 1);
        s.faixas.reserve(s.faixas.size() + 1);
        void* p = nullptr;
        const hipError_t e = hipMalloc(&p, size_t(bytes));
        if (e != hipSuccess || !p)
            throw std::runtime_error("hipMalloc ordinal=" + std::to_string(s.alocacoes.size() + 1) + " bytes=" +
                                     std::to_string(bytes) + ": " + hipGetErrorString(e));
        s.alocacoes.push_back(p);
        endereco = reinterpret_cast<uint64_t>(p);
        s.faixas.push_back({endereco, bytes});
    })) return 0;
    return endereco;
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

