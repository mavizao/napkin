/**
 * Trabalhador persistente reutilizável para blocos de prefill NPU E3 (A4.2).
 *
 * Responsabilidades:
 * - manter uma única std::thread persistente durante toda a vida da sessão,
 *   eliminando create/join por bloco;
 * - sincronizar submissão e conclusão via máquina de estados explícita
 *   (OCIOSO | EXECUTANDO | CONCLUIDO | FALHA | ENCERRAR) com std::mutex e
 *   std::condition_variable;
 * - capturar qualquer exceção lançada pela tarefa via std::exception_ptr e
 *   propagá-la ao chamador sem invocar std::terminate;
 * - encerrar com join limpo no caminho normal e, em caso de tarefa travada além
 *   do prazo (ex.: PRAZO_FRONTEIRA_E3 = 20000 ms), devolver false retendo a thread
 *   sem chamar std::thread::join() bloqueante nem std::terminate no destrutor.
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Sem dependência de HIP ou XRT: usado diretamente pela prova de CPU
 *   (prova_fronteira_prefill_E3_cpu.cpp) e integrado ao ciclo de vida do adaptador
 *   E3 e da fronteira com prazo de 20000 ms (codigo_saida=70).
 */
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace megakernel::prefill_grande::npu {

/** Estados explícitos do trabalhador persistente E3 (A4.2). */
enum class EstadoTrabalhadorE3 : uint32_t {
  OCIOSO = 0,
  EXECUTANDO = 1,
  CONCLUIDO = 2,
  FALHA = 3,
  ENCERRAR = 4
};

/**
 * Registro persistente de threads retidas por impedimento além do prazo.
 * @llmdoc Alocado uma vez e nunca destruído: impede std::terminate caso um trabalhador
 *   fique bloqueado em chamada XRT além de PRAZO_FRONTEIRA_E3. Não é fence do hardware.
 */
class RegistroThreadsRetidasE3 {
  mutable std::mutex mutex_;
  std::vector<std::thread> retidas_;
  RegistroThreadsRetidasE3() = default;
  friend RegistroThreadsRetidasE3 &registro_threads_retidas_E3();

public:
  RegistroThreadsRetidasE3(const RegistroThreadsRetidasE3 &) = delete;
  RegistroThreadsRetidasE3 &operator=(const RegistroThreadsRetidasE3 &) = delete;

  /** Transfere uma thread travada para retenção persistente sem chamar join nem detach.
   * @param fio thread ainda joinable que não respondeu no prazo
   * @return void */
  void reter(std::thread &&fio) {
    if (!fio.joinable()) return;
    std::lock_guard<std::mutex> trava(mutex_);
    retidas_.push_back(std::move(fio));
  }

  /** Quantidade de threads retidas neste processo. @return size_t */
  size_t quantidade() const noexcept {
    std::lock_guard<std::mutex> trava(mutex_);
    return retidas_.size();
  }
};

/** Acessa o registro imortal de threads retidas do processo. @return RegistroThreadsRetidasE3& */
inline RegistroThreadsRetidasE3 &registro_threads_retidas_E3() {
  static auto *const registro = new RegistroThreadsRetidasE3();
  return *registro;
}

/**
 * Slot único de tarefa pendente do trabalhador persistente E3.
 * @llmdoc Guarda o trabalho do bloco atual, sua geração de disparo e eventual exceção.
 */
struct TarefaBlocoE3 {
  std::function<void()> trabalho;
  uint64_t geracao_disparo = 0;
  std::exception_ptr excecao;
};

/**
 * Trabalhador persistente com máquina de estados explícita e fechamento com prazo (A4.2).
 * @llmdoc Uma única thread criada em iniciar(). Cada bloco submete uma TarefaBlocoE3 e
 *   aguarda CONCLUIDO ou FALHA sem criar nem destruir threads. O destrutor nunca bloqueia
 *   indefinidamente nem dispara std::terminate se o trabalhador estiver retido por impedimento.
 */
class TrabalhadorPersistenteE3 {
  struct Nucleo {
    mutable std::mutex mutex;
    std::condition_variable sinal_trabalhador;
    std::condition_variable sinal_chamador;
    EstadoTrabalhadorE3 estado = EstadoTrabalhadorE3::OCIOSO;
    TarefaBlocoE3 slot{};
    uint64_t geracao_concluida = 0;
    uint64_t blocos_executados = 0;
    bool encerrado = false;
    std::thread::id id_thread{};
  };

  std::shared_ptr<Nucleo> nucleo_;
  std::thread fio_;
  uint64_t criacoes_thread_ = 0;
  bool retido_ = false;
  bool fatal_ = false;

  /** Laço principal da thread persistente.
   * @param nucleo estado compartilhado mantido vivo enquanto a thread existir
   * @return void
   * @llmdoc Nunca deixa exceção escapar para fora da thread (evita std::terminate). */
  static void laco(std::shared_ptr<Nucleo> nucleo) noexcept {
    {
      std::lock_guard<std::mutex> trava(nucleo->mutex);
      nucleo->id_thread = std::this_thread::get_id();
    }
    std::unique_lock<std::mutex> trava(nucleo->mutex);
    for (;;) {
      nucleo->sinal_trabalhador.wait(trava, [&] {
        return nucleo->estado == EstadoTrabalhadorE3::EXECUTANDO ||
               nucleo->estado == EstadoTrabalhadorE3::ENCERRAR;
      });
      if (nucleo->estado == EstadoTrabalhadorE3::ENCERRAR) {
        nucleo->encerrado = true;
        nucleo->sinal_chamador.notify_all();
        return;
      }
      auto trabalho = std::move(nucleo->slot.trabalho);
      const uint64_t geracao = nucleo->slot.geracao_disparo;
      nucleo->slot.excecao = nullptr;
      trava.unlock();

      std::exception_ptr erro;
      try {
        if (trabalho) trabalho();
      } catch (...) {
        erro = std::current_exception();
      }

      trava.lock();
      nucleo->slot.excecao = erro;
      nucleo->geracao_concluida = geracao;
      ++nucleo->blocos_executados;
      const bool pedido_encerrar = (nucleo->estado == EstadoTrabalhadorE3::ENCERRAR);
      nucleo->estado = erro ? EstadoTrabalhadorE3::FALHA : EstadoTrabalhadorE3::CONCLUIDO;
      nucleo->sinal_chamador.notify_all();
      if (pedido_encerrar) {
        nucleo->estado = EstadoTrabalhadorE3::ENCERRAR;
        nucleo->encerrado = true;
        nucleo->sinal_chamador.notify_all();
        return;
      }
    }
  }

public:
  TrabalhadorPersistenteE3() = default;
  TrabalhadorPersistenteE3(const TrabalhadorPersistenteE3 &) = delete;
  TrabalhadorPersistenteE3 &operator=(const TrabalhadorPersistenteE3 &) = delete;

  /** Destrutor seguro: faz join limpo se ocioso; se houver tarefa retida, nunca chama std::terminate. */
  ~TrabalhadorPersistenteE3() {
    (void)encerrar_com_prazo(std::chrono::milliseconds(0));
  }

  /** Inicia a thread trabalhadora persistente uma única vez.
   * @return void
   * @throws std::logic_error se já estiver ativa ou retida */
  void iniciar() {
    if (fio_.joinable() || retido_) {
      throw std::logic_error("trabalhador persistente E3 já ativo ou retido");
    }
    nucleo_ = std::make_shared<Nucleo>();
    fio_ = std::thread(&TrabalhadorPersistenteE3::laco, nucleo_);
    ++criacoes_thread_;
  }

  /** Submete uma tarefa ao slot único sem criar nova thread.
   * @param trabalho função do bloco a executar na thread persistente
   * @return uint64_t geração do disparo atribuída ao bloco
   * @throws std::logic_error se o trabalhador não estiver iniciado, estiver retido ou ocupado */
  uint64_t submeter(std::function<void()> trabalho) {
    if (!fio_.joinable() || !nucleo_ || retido_) {
      throw std::logic_error("trabalhador persistente E3 inativo ou retido");
    }
    std::lock_guard<std::mutex> trava(nucleo_->mutex);
    if (nucleo_->estado != EstadoTrabalhadorE3::OCIOSO) {
      throw std::logic_error("trabalhador persistente E3 ocupado ou em estado não ocioso");
    }
    nucleo_->slot.trabalho = std::move(trabalho);
    nucleo_->slot.excecao = nullptr;
    ++nucleo_->slot.geracao_disparo;
    const uint64_t geracao = nucleo_->slot.geracao_disparo;
    nucleo_->estado = EstadoTrabalhadorE3::EXECUTANDO;
    nucleo_->sinal_trabalhador.notify_one();
    return geracao;
  }

  /** Aguarda a conclusão do bloco submetido e propaga qualquer exceção capturada.
   * @return void
   * @throws std::logic_error se não houver bloco em curso
   * @throws qualquer exceção lançada pela tarefa do bloco, propagada via std::rethrow_exception */
  void aguardar() {
    if (!nucleo_) throw std::logic_error("trabalhador persistente E3 não iniciado");
    std::exception_ptr erro;
    {
      std::unique_lock<std::mutex> trava(nucleo_->mutex);
      if (nucleo_->estado == EstadoTrabalhadorE3::OCIOSO) {
        throw std::logic_error("nenhuma tarefa submetida ao trabalhador persistente E3");
      }
      nucleo_->sinal_chamador.wait(trava, [&] {
        return nucleo_->estado == EstadoTrabalhadorE3::CONCLUIDO ||
               nucleo_->estado == EstadoTrabalhadorE3::FALHA;
      });
      erro = nucleo_->slot.excecao;
      nucleo_->slot.excecao = nullptr;
      nucleo_->estado = EstadoTrabalhadorE3::OCIOSO;
    }
    if (erro) std::rethrow_exception(erro);
  }

  /** Atalho síncrono: submete no trabalhador persistente e aguarda o resultado.
   * @param trabalho função do bloco
   * @return void */
  void executar(std::function<void()> trabalho) {
    (void)submeter(std::move(trabalho));
    aguardar();
  }

  /**
   * Encerra o trabalhador persistente com prazo máximo de espera.
   * @param prazo tempo máximo para a thread encerrar e fazer join limpo
   * @return bool true = encerrado com join limpo (0 retidas, 0 fatais); false = prazo esgotado com
   *   tarefa travada (thread retida sem std::terminate e sem join bloqueante)
   * @llmdoc Integra-se diretamente ao contrato de PRAZO_FRONTEIRA_E3 (20000 ms) e codigo_saida=70.
   */
  bool encerrar_com_prazo(std::chrono::milliseconds prazo) noexcept {
    if (!fio_.joinable()) return !retido_;
    if (!nucleo_) return !retido_;
    bool pode_join = false;
    {
      std::unique_lock<std::mutex> trava(nucleo_->mutex);
      if (nucleo_->estado == EstadoTrabalhadorE3::OCIOSO ||
          nucleo_->estado == EstadoTrabalhadorE3::CONCLUIDO ||
          nucleo_->estado == EstadoTrabalhadorE3::FALHA) {
        nucleo_->estado = EstadoTrabalhadorE3::ENCERRAR;
        nucleo_->sinal_trabalhador.notify_all();
        pode_join = nucleo_->sinal_chamador.wait_for(trava, prazo, [&] { return nucleo_->encerrado; });
      } else {
        // Tarefa ainda em execução (ex.: presa em start/wait2 do XRT): sinaliza encerramento
        // e aguarda até o prazo sem bloquear indefinidamente.
        nucleo_->estado = EstadoTrabalhadorE3::ENCERRAR;
        nucleo_->sinal_trabalhador.notify_all();
        pode_join = nucleo_->sinal_chamador.wait_for(trava, prazo, [&] { return nucleo_->encerrado; });
      }
    }
    if (pode_join) {
      try {
        fio_.join();
        return true;
      } catch (...) {
        retido_ = true;
        fatal_ = true;
        try { registro_threads_retidas_E3().reter(std::move(fio_)); } catch (...) {}
        return false;
      }
    }
    retido_ = true;
    fatal_ = true;
    try { registro_threads_retidas_E3().reter(std::move(fio_)); } catch (...) {}
    return false;
  }

  /** Encerramento normal (espera padrão curta de 20000 ms). @return bool */
  bool encerrar() noexcept {
    return encerrar_com_prazo(std::chrono::milliseconds(20000));
  }

  bool ativo() const noexcept { return fio_.joinable() && !retido_; }
  bool retido() const noexcept { return retido_; }
  bool fatal() const noexcept { return fatal_; }
  size_t capacidades_retidas() const noexcept { return retido_ ? 1 : 0; }
  size_t quantidade_fatal() const noexcept { return fatal_ ? 1 : 0; }
  uint64_t criacoes_thread() const noexcept { return criacoes_thread_; }

  bool ocioso() const noexcept {
    if (!nucleo_ || !fio_.joinable() || retido_) return false;
    std::lock_guard<std::mutex> trava(nucleo_->mutex);
    return nucleo_->estado == EstadoTrabalhadorE3::OCIOSO;
  }

  std::thread::id id_thread() const noexcept {
    if (!nucleo_) return {};
    std::lock_guard<std::mutex> trava(nucleo_->mutex);
    return nucleo_->id_thread;
  }

  uint64_t blocos_executados() const noexcept {
    if (!nucleo_) return 0;
    std::lock_guard<std::mutex> trava(nucleo_->mutex);
    return nucleo_->blocos_executados;
  }
};

}  // namespace megakernel::prefill_grande::npu
