/**
 * Envio à GPU do trabalho já enfileirado num fluxo HIP, sem espera do HOST.
 *
 * Responsabilidades:
 * - tirar do runtime os comandos retidos, para a GPU começar enquanto o HOST segue;
 * - converter falha HIP da consulta em exceção.
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc Cabeçalho sem kernels, para o decode poder usá-lo sem trazer os GEMMs do prefill para a unidade dele.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace megakernel::prefill_denso {

/**
 * Força o envio à GPU do que já foi enfileirado no fluxo, sem esperar.
 * @param fluxo stream HIP cujo lote pendente deve sair do runtime
 * @return void
 * @throws std::runtime_error a consulta devolveu erro diferente de pronto/pendente
 * @llmdoc hipStreamQuery descarrega o lote de comandos retido pelo runtime HIP do
 *   Windows (sem isso os lançamentos só saem na próxima cerca ou no limite do
 *   lote); não cria cerca, não comprova término e não muda a ordem entre fluxos.
 *   O hipErrorNotReady esperado é consumido do erro corrente para não ser lido
 *   como falha pela próxima conferência hipGetLastError. Compartilhado pela faixa
 *   GPU da soma E3, pelo executor do prefill grande antes de esperar no HOST e pelo
 *   decode MTP e T = 8 antes do trabalho de CPU que corre junto da GPU.
 */
inline void enviar_fluxo_sem_espera(hipStream_t fluxo) {
    const auto exigir = [](hipError_t erro, const char* operacao) {
        if (erro != hipSuccess) throw std::runtime_error(std::string(operacao) + ": " + hipGetErrorString(erro));
    };
    const hipError_t codigo = hipStreamQuery(fluxo);
    if (codigo == hipSuccess) return;
    if (codigo != hipErrorNotReady) exigir(codigo, "hipStreamQuery of the no-wait submission");
    const hipError_t corrente = hipGetLastError();
    if (corrente != hipSuccess && corrente != hipErrorNotReady)
        exigir(corrente, "hipGetLastError of the no-wait submission");
}

}  // namespace megakernel::prefill_denso
