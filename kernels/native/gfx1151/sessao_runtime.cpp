// Sessão HIP nativa (NAPKIN / gfx1151): gestão de arenas/faixas, cópias e janelas de lote.
// Responsabilidades: implementar os exports mk_* de sessao_runtime.h usados pelos executores nativos da biblioteca
// compartilhada (criação/destruição, alocação na arena e em memória mapeada, cópias H2D/D2H/D2D, medição de lotes por
// eventos HIP e diagnóstico de erro).
// @package megakernel.native.gfx1151
// @llmdoc Incluído diretamente em kernels/host_win/mk395_host.cpp.
#include "constantes_producao.h"
#include "dimensoes_modelo.h"
#define NOMINMAX
#define MEGAKERNEL_SESSAO_EXPORTAR
#include "sessao_runtime.h"
#include "hip_plataforma.h"
#include "grafo_host.h"
#include "vinculo_gguf.h"
#include "ple_linhas_residentes.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include "alvo_gpu.h"
#include "calibracao.h"

using namespace megakernel;
using namespace megakernel::host;

namespace {

thread_local std::string erro_criacao;

/** Estado da sessão HIP nativa (arenas, faixas, transporte D2D e eventos de medição de lote). */
struct Sessao {
    Arena tensores;
    leitura::LeitorLote leitor;
    std::vector<std::pair<uint64_t, uint64_t>> faixas;
    hipEvent_t comeco = nullptr;
    hipEvent_t fim = nullptr;
    hipStream_t transporte = nullptr;
    std::string falha_transporte;
    uint32_t mps = 0;
    std::string erro;
    std::mutex mutex;
    struct LoteReplays {
        bool ativo = false;
        bool fechado = false;
        uint64_t stream = 0;
    } lote;

    ~Sessao() {
        if (lote.ativo) (void)hipStreamSynchronize(reinterpret_cast<hipStream_t>(lote.stream));
        if (transporte) (void)hipStreamDestroy(transporte);
        if (comeco) (void)hipEventDestroy(comeco);
        if (fim) (void)hipEventDestroy(fim);
    }

    /**
     * Verifica se o intervalo `[endereco, endereco + bytes)` pertence a alguma faixa registrada na sessão.
     *
     * @param endereco endereço base na GPU ou memória mapeada
     * @param bytes tamanho em bytes
     * @return bool verdadeiro se inteiramente contido em alguma faixa da sessão
     * @llmdoc Cobre tanto alocações da `Arena` quanto bancos de peso adotados do residente (`faixas`).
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

/** Limite de tarefas suportado pelo parser de descritores MKG1. */
constexpr uint32_t limite_parser() {
    return std::is_invocable_v<decltype(&carregar_grafo_bytes), const std::vector<char>&, uint32_t>
        ? LIMITE_TAREFAS_MAXIMO : 100000;
}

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
 * Confere retorno HIP no caminho de transporte D2D.
 *
 * @param rc código retornado pela chamada HIP
 * @param api nome descritivo da operação
 * @return void
 * @throws std::runtime_error quando rc != hipSuccess
 */
void conferir_hip_transporte(hipError_t rc, const char* api) {
    if (rc != hipSuccess) {
        throw std::runtime_error(std::string("HIP transport ") + api +
            " rc=" + std::to_string(static_cast<int>(rc)) + ": " + hipGetErrorString(rc));
    }
}

/**
 * Recusa operações síncronas que usam os eventos comeco/fim enquanto um lote está aberto.
 *
 * @param s sessão
 * @return void
 * @throws std::runtime_error se um lote estiver aberto sem `mk_lote_concluir`
 */
void exigir_sem_lote(const Sessao& s) {
    exigir(!s.lote.ativo, "Synchronous operation rejected with open batch; finish with mk_lote_concluir");
}

/**
 * Executa transporte assíncrono em stream dedicado com cerca finita de 15 s.
 *
 * @tparam Emitir callable que enfileira as cópias em `s.transporte`
 * @param s sessão
 * @param stream_produtor stream externo produtor/consumidor
 * @param emitir função emissora
 * @return void
 * @throws std::runtime_error em falha HIP ou timeout de 15 s (registra `falha_transporte`)
 */
template<class Emitir>
void transmitir_cuda(Sessao& s, uint64_t stream_produtor, Emitir emitir) {
    exigir_sem_lote(s);
    bool emitido = false;
    try {
        if (!s.transporte) {
            conferir_hip_transporte(hipStreamCreateWithFlags(&s.transporte, hipStreamNonBlocking),
                                    "hipStreamCreateWithFlags(transporte)");
        }
        conferir_hip_transporte(hipEventRecord(s.comeco, reinterpret_cast<hipStream_t>(stream_produtor)),
                                "hipEventRecord(produtor)");
        conferir_hip_transporte(hipStreamWaitEvent(s.transporte, s.comeco, 0),
                                "hipStreamWaitEvent(transporte)");
        emitido = true;
        emitir();
        conferir_hip_transporte(hipEventRecord(s.fim, s.transporte), "hipEventRecord(fim)");
        const auto prazo = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        for (;;) {
            const auto rc = hipEventQuery(s.fim);
            if (rc == hipSuccess) break;
            if (rc != hipErrorNotReady) conferir_hip_transporte(rc, "hipEventQuery(fim)");
            exigir(std::chrono::steady_clock::now() < prazo,
                   "D2D timeout 15s; source/destination retained by the caller");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    } catch (const std::exception& erro) {
        if (emitido) s.falha_transporte = erro.what();
        throw;
    }
}

/**
 * Copia bytes entre uma faixa da sessão e uma alocação GPU externa.
 *
 * @param s sessão
 * @param destino endereço destino
 * @param origem endereço origem
 * @param bytes quantidade de bytes
 * @param stream_produtor stream externo
 * @param leitura true = lê da sessão para externo; false = grava externo na sessão
 * @return void
 * @throws std::runtime_error span inválido, sobreposição ou erro HIP
 */
void transportar_cuda(Sessao& s, uint64_t destino, uint64_t origem, uint64_t bytes,
                      uint64_t stream_produtor, bool leitura) {
    const auto proprio = leitura ? origem : destino;
    const auto externo = leitura ? destino : origem;
    exigir(s.falha_transporte.empty(), s.falha_transporte.c_str());
    exigir(bytes && bytes <= UINT64_MAX - origem && bytes <= UINT64_MAX - destino &&
           s.possui(proprio, bytes), "D2D allocation/span outside the session");
    if (!leitura) exigir(!s.tensores.mapeada_selada(destino, bytes), "Readonly mapped bank sealed after binding");
    hipPointerAttribute_t attr{};
    conferir_hip_transporte(hipPointerGetAttributes(&attr, reinterpret_cast<const void*>(externo)),
                            "hipPointerGetAttributes(externo)");
    exigir(attr.type == hipMemoryTypeDevice && attr.device == 0, "External D2D allocation must be GPU device0");
    hipDeviceptr_t base = nullptr;
    size_t total = 0;
    conferir_hip_transporte(hipMemGetAddressRange(&base, &total, reinterpret_cast<hipDeviceptr_t>(externo)),
                            "hipMemGetAddressRange(externo)");
    const auto inicio = reinterpret_cast<uint64_t>(base);
    exigir(externo >= inicio && externo - inicio <= total && bytes <= total - (externo - inicio),
           "External D2D span exceeds allocation");
    exigir(destino <= origem ? bytes <= origem - destino : bytes <= destino - origem,
           "Overlapping D2D intervals");
    transmitir_cuda(s, stream_produtor, [&] {
        auto* host = s.tensores.host_mapeado(destino, bytes);
        conferir_hip_transporte(
            hipMemcpyAsync(host ? host : reinterpret_cast<void*>(destino), reinterpret_cast<const void*>(origem),
                           size_t(bytes), host ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice, s.transporte),
            host ? "hipMemcpyAsync(D2H_mapeado)" : "hipMemcpyAsync(D2D)");
    });
}

/**
 * Conclui o lote nativo aberto no stream, sincronizando o evento `fim` e calculando `tempo_ms`.
 *
 * @param s sessão
 * @param stream stream do lote
 * @param out resultado (recebe `tempo_ms`)
 * @return void
 * @throws std::runtime_error lote inativo, stream divergente, `out` nulo ou erro HIP
 */
void concluir_lote(Sessao& s, uint64_t stream, ResultadoSessao* out) {
    exigir(s.lote.ativo && s.lote.stream == stream, "Completion without an open batch in this stream");
    const bool fechado = s.lote.fechado;
    s.lote = Sessao::LoteReplays{};
    const auto fila = reinterpret_cast<hipStream_t>(stream);
    if (!fechado) hip(hipEventRecord(s.fim, fila));
    hip(hipEventSynchronize(s.fim));
    exigir(out != nullptr, "Null batch result");
    hip(hipEventElapsedTime(&out->tempo_ms, s.comeco, s.fim));
}

}  // namespace

/**
 * Cria uma sessão HIP nativa.
 *
 * @return void* ponteiro opaco da sessão, ou nullptr em erro (consultável via `mk_erro(nullptr)`)
 * @llmdoc Inicializa o dispositivo HIP 0, lê a contagem de MPs e cria os eventos de medição de lote.
 */
extern "C" MK_API void* mk_criar() {
    try {
        erro_criacao.clear();
        exigir(carregar_hip_plataforma(), "Loading the correct HIP SDK failed");
        hip(hipSetDevice(0));
        auto s = std::make_unique<Sessao>();
        int mps = 0;
        hip(hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, 0));
        exigir(mps > 0, "Multiprocessors unavailable");
        s->mps = uint32_t(mps);
        std::printf("Native session: multiprocessadores=%d\n", mps);
        std::fflush(stdout);
        hip(hipEventCreate(&s->comeco));
        hip(hipEventCreate(&s->fim));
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
 * Destrói a sessão verificando que não há transporte pendente com falha.
 *
 * @param ptr sessão
 * @return int 0 em sucesso; -1 se `falha_transporte` impede liberação segura
 */
extern "C" MK_API int mk_destruir_verificado(void* ptr) {
    if (!ptr) return 0;
    auto& s = *static_cast<Sessao*>(ptr);
    {
        std::lock_guard<std::mutex> guard(s.mutex);
        if (!s.falha_transporte.empty()) {
            s.erro = s.falha_transporte;
            return -1;
        }
    }
    delete &s;
    return 0;
}

/** @param ptr sessão @return void @llmdoc Atalho de `mk_destruir_verificado`. */
extern "C" MK_API void mk_destruir(void* ptr) {
    (void)mk_destruir_verificado(ptr);
}

/**
 * Aloca buffer na GPU gerenciado pela arena da sessão.
 *
 * @param ptr sessão
 * @param bytes tamanho positivo em bytes
 * @return uint64_t endereço device ou 0 em erro
 */
extern "C" MK_API uint64_t mk_alocar(void* ptr, uint64_t bytes) {
    uint64_t endereco = 0;
    if (chamada(ptr, [&](Sessao& s) {
        exigir(bytes && bytes <= std::numeric_limits<size_t>::max(), "Empty/excessive allocation");
        endereco = reinterpret_cast<uint64_t>(s.tensores.reservar<char>(size_t(bytes)));
        s.faixas.push_back({endereco, bytes});
    })) return 0;
    return endereco;
}

/** @param ptr sessão @param limite teto em bytes @return int 0 em sucesso */
extern "C" MK_API int mk_configurar_mapeadas(void* ptr, uint64_t limite) {
    return chamada(ptr, [&](Sessao& s) {
        exigir(s.faixas.empty(), "Configure mapped memory before allocating ranges");
        exigir(limite <= std::numeric_limits<size_t>::max(), "Mapped limit exceeds size_t");
        s.tensores.configurar_mapeadas(size_t(limite));
    });
}

/** @param ptr sessão @param bytes tamanho @return uint64_t endereço mapeado ou 0 em erro */
extern "C" MK_API uint64_t mk_alocar_mapeado(void* ptr, uint64_t bytes) {
    uint64_t endereco = 0;
    if (chamada(ptr, [&](Sessao& s) {
        exigir(s.falha_transporte.empty(), s.falha_transporte.c_str());
        exigir(bytes && bytes <= std::numeric_limits<size_t>::max(), "Mapped reservation empty/excessive");
        auto* p = s.tensores.reservar_mapeada(size_t(bytes));
        endereco = reinterpret_cast<uint64_t>(p);
        s.faixas.push_back({endereco, bytes});
    })) return 0;
    return endereco;
}

/** @param ptr sessão @param out 4 campos uint64_t @return int 0 em sucesso */
extern "C" MK_API int mk_estatisticas_mapeadas(void* ptr, uint64_t* out) {
    if (!ptr || !out) return -1;
    auto& s = *static_cast<Sessao*>(ptr);
    std::lock_guard<std::mutex> guard(s.mutex);
    const auto& a = s.tensores;
    out[0] = a.bytes_host_logicos;
    out[1] = a.bytes_host_orcados;
    out[2] = a.bytes_reservados - a.bytes_host_orcados;
    out[3] = a.tentativas_host;
    return 0;
}

/** @param ptr sessão @param bloco tamanho de bloco @param limite teto @return int 0 em sucesso */
extern "C" MK_API int mk_configurar_arena(void* ptr, uint64_t bloco, uint64_t limite) {
    return chamada(ptr, [&](Sessao& s) {
        exigir(s.faixas.empty(), "Configure arena before allocating ranges");
        exigir(bloco <= std::numeric_limits<size_t>::max() && limite <= std::numeric_limits<size_t>::max(),
               "Arena configuration exceeds size_t");
        s.tensores.configurar(size_t(bloco), size_t(limite));
    });
}

/** @param ptr sessão @param out destino @return int 0 em sucesso */
extern "C" MK_API int mk_estatisticas_arena(void* ptr, EstatisticasArena* out) {
    if (out) *out = {};
    if (!ptr) {
        if (erro_criacao.empty()) erro_criacao = "Null session";
        return -1;
    }
    auto& s = *static_cast<Sessao*>(ptr);
    std::lock_guard<std::mutex> guard(s.mutex);
    if (!out) {
        if (s.erro.empty()) s.erro = "Null arena statistics destination";
        return -1;
    }
    const auto& a = s.tensores;
    *out = {a.bytes_logicos, a.bytes_reservados, a.tentativas_malloc, a.reservas_logicas, a.bloco_bytes, a.limite_bytes};
    return 0;
}

/** @param ptr sessão @param endereco destino @param dados origem host @param bytes tamanho @return int 0 em sucesso */
extern "C" MK_API int mk_escrever(void* ptr, uint64_t endereco, const void* dados, uint64_t bytes) {
    return chamada(ptr, [&](Sessao& s) {
        exigir((dados || !bytes) && s.possui(endereco, bytes), "Write outside the session or null data");
        exigir(!s.tensores.mapeada_selada(endereco, bytes), "Readonly mapped bank sealed after binding");
        if (bytes) {
            exigir(s.falha_transporte.empty(), s.falha_transporte.c_str());
            if (auto* host = s.tensores.host_mapeado(endereco, bytes)) {
                std::memcpy(host, dados, size_t(bytes));
            } else {
                hip(hipMemcpy(reinterpret_cast<void*>(endereco), dados, size_t(bytes), hipMemcpyHostToDevice));
            }
        }
    });
}

/** @param ptr sessão @param destino destino @param origem origem @param bytes tamanho @param stream_produtor stream @return int 0 em sucesso */
extern "C" MK_API int mk_copiar_cuda(void* ptr, uint64_t destino, uint64_t origem, uint64_t bytes,
                                     uint64_t stream_produtor) {
    return chamada(ptr, [&](Sessao& s) { transportar_cuda(s, destino, origem, bytes, stream_produtor, false); });
}

/** @param ptr sessão @param destino destino @param origem origem @param bytes tamanho @param stream_destino stream @return int 0 em sucesso */
extern "C" MK_API int mk_ler_cuda(void* ptr, uint64_t destino, uint64_t origem, uint64_t bytes,
                                  uint64_t stream_destino) {
    return chamada(ptr, [&](Sessao& s) { transportar_cuda(s, destino, origem, bytes, stream_destino, true); });
}

/** @param ptr sessão @param destino destino @param entradas leituras @param n quantidade @param bytes total @param stream_destino stream @return int 0 em sucesso */
extern "C" MK_API int mk_ler_cuda_lote(void* ptr, uint64_t destino, const leitura::LeituraGPU* entradas,
                                       uint32_t n, uint64_t bytes, uint64_t stream_destino) {
    return chamada(ptr, [&](Sessao& s) {
        exigir(s.falha_transporte.empty(), s.falha_transporte.c_str());
        exigir(n && n <= leitura::MAX_LEITURAS && entradas &&
               reinterpret_cast<uintptr_t>(entradas) % alignof(leitura::LeituraGPU) == 0,
               "Batch D2D table missing/misaligned/excessive");
        exigir(destino && bytes && bytes <= UINT64_MAX - destino, "Invalid D2D batch destination");
        const std::vector<leitura::LeituraGPU> plano(entradas, entradas + n);
        leitura::validar_leituras(plano.data(), n, bytes, s.faixas);
        hipPointerAttribute_t attr{};
        conferir_hip_transporte(hipPointerGetAttributes(&attr, reinterpret_cast<const void*>(destino)),
                                "hipPointerGetAttributes(lote_destino)");
        exigir(attr.type == hipMemoryTypeDevice && attr.device == 0, "External D2D batch must be GPU device0");
        hipDeviceptr_t base = nullptr;
        size_t total = 0;
        conferir_hip_transporte(hipMemGetAddressRange(&base, &total, reinterpret_cast<hipDeviceptr_t>(destino)),
                                "hipMemGetAddressRange(lote_destino)");
        const auto inicio = reinterpret_cast<uint64_t>(base);
        exigir(destino >= inicio && destino - inicio <= total && bytes <= total - (destino - inicio),
               "D2D batch destination exceeds allocation");
        for (const auto& l : plano) {
            exigir(destino <= l.endereco ? bytes <= l.endereco - destino : l.nbytes <= destino - l.endereco,
                   "Overlapping D2D batch source/destination");
        }
        transmitir_cuda(s, stream_destino, [&] {
            for (size_t ordinal = 0; ordinal < plano.size(); ++ordinal) {
                const auto& l = plano[ordinal];
                const auto fase = std::string("hipMemcpyAsync(D2D_lote range=") + std::to_string(ordinal) + ")";
                conferir_hip_transporte(
                    hipMemcpyAsync(reinterpret_cast<void*>(destino + l.offset_destino),
                                   reinterpret_cast<const void*>(l.endereco), size_t(l.nbytes),
                                   hipMemcpyDeviceToDevice, s.transporte),
                    fase.c_str());
            }
        });
    });
}

/** @param ptr sessão @param endereco origem @param dados destino host @param bytes tamanho @return int 0 em sucesso */
extern "C" MK_API int mk_ler(void* ptr, uint64_t endereco, void* dados, uint64_t bytes) {
    return chamada(ptr, [&](Sessao& s) {
        exigir((dados || !bytes) && s.possui(endereco, bytes), "Read outside the session/null data");
        if (bytes) {
            if (auto* host = s.tensores.host_mapeado(endereco, bytes)) {
                exigir(s.falha_transporte.empty(), s.falha_transporte.c_str());
                std::memcpy(dados, host, size_t(bytes));
            } else {
                hip(hipMemcpy(dados, reinterpret_cast<const void*>(endereco), size_t(bytes), hipMemcpyDeviceToHost));
            }
        }
    });
}

/** @param ptr sessão @param leituras tabela @param quantidade total @param destino buffer host @param bytes tamanho @return int 0 em sucesso */
extern "C" MK_API int mk_ler_varios(void* ptr, const leitura::LeituraGPU* leituras,
                                    uint32_t quantidade, void* destino, uint64_t bytes) {
    return chamada(ptr, [&](Sessao& s) {
        s.leitor.ler(leituras, quantidade, destino, bytes, s.faixas);
    });
}

/**
 * Abre janela de medição de lote no stream do chamador (executores nativos na DLL).
 *
 * @param ptr sessão
 * @param stream stream HIP do lote (0 = stream nulo)
 * @return int 0 em sucesso
 */
extern "C" MK_API int mk_lote_iniciar(void* ptr, uint64_t stream) {
    return chamada(ptr, [&](Sessao& s) {
        exigir(s.falha_transporte.empty(), s.falha_transporte.c_str());
        exigir_sem_lote(s);
        hip(hipEventRecord(s.comeco, reinterpret_cast<hipStream_t>(stream)));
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

/** @param ptr sessão @param stream stream @param out resultado @return int 0 em sucesso */
extern "C" MK_API int mk_lote_concluir(void* ptr, uint64_t stream, ResultadoSessao* out) {
    if (out) *out = {};
    return chamada(ptr, [&](Sessao& s) { concluir_lote(s, stream, out); });
}

/** @param ptr sessão @param stream stream @param out resultado @param falha saída zerada @return int 0 em sucesso */
extern "C" MK_API int mk_lote_concluir_recuperavel(void* ptr, uint64_t stream, ResultadoSessao* out, FalhaLoteTF* falha) {
    if (out) *out = {};
    if (falha) *falha = {};
    return chamada(ptr, [&](Sessao& s) {
        exigir(falha != nullptr, "Null batch failure");
        concluir_lote(s, stream, out);
    });
}

/** @param ptr sessão @return const char* última mensagem de erro */
extern "C" MK_API const char* mk_erro(void* ptr) {
    return ptr ? static_cast<Sessao*>(ptr)->erro.c_str() : erro_criacao.c_str();
}

/** @return uint32_t limite máximo de tarefas do parser MKG1 */
extern "C" MK_API uint32_t mk_limite_tarefas() {
    return limite_parser();
}
