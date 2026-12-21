/**
 * Carimbo de parede do HOST para as linhas de falha e de relançamento do serve.
 *
 * Responsabilidades:
 * - devolver, numa chamada só, a hora local de parede (dd/mm/aaaa HH:MM:SS.mmm) e o instante do steady_clock em ns,
 *   a mesma base dos carimbos HOST_ns já impressos (perfil_HOST_E3, carimbos_abertura, engram_leitura_linhas);
 * - não chamar HIP, XRT nem o driver, para poder rodar dentro de um catch com o dispositivo em falha.
 *
 * @package megakernel.host_win
 * @llmdoc FALHA-E3-DPU (instrumento candidato de 02/12/2026): o stderr da troca não tem âncora entre HOST_ns e a hora
 *   de parede; com as duas no mesmo carimbo, a linha de falha casa com os eventos do Windows (WerKernel WATCHDOG,
 *   Kernel-PnP) e com os HOST_ns do perfil. Só lê relógios; nada muda em stream, cerca ou ordem.
 */
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <string>

namespace megakernel::host_win {

/**
 * Lê a hora local de parede e o steady_clock do HOST.
 * @return std::string `hora=dd/mm/aaaa HH:MM:SS.mmm HOST_ns=<steady ns>`, pronto para entrar numa linha chave=valor
 * @throws std::runtime_error strftime recusou a hora local; std::bad_alloc sem memória para a string curta
 * @llmdoc As duas leituras ficam lado a lado, sem chamada entre elas. localtime_s no Windows e localtime_r fora dele,
 *   para não depender do buffer estático do localtime (o serve tem threads auxiliares). Formato da hora igual ao do
 *   DIAG-TF (sessao_runtime.cpp), para as linhas se ordenarem pelo mesmo texto.
 */
inline std::string carimbo_parede_HOST() {
    const auto parede = std::chrono::system_clock::now();
    const auto monotonico = std::chrono::steady_clock::now();
    const std::time_t segundos = std::chrono::system_clock::to_time_t(parede);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &segundos);
#else
    localtime_r(&segundos, &local);
#endif
    char hora[32];
    if (!std::strftime(hora, sizeof(hora), "%d/%m/%Y %H:%M:%S", &local))
        throw std::runtime_error("HOST wall-clock stamp: strftime rejected the local time");
    const int milissegundos =
        int(std::chrono::duration_cast<std::chrono::milliseconds>(parede.time_since_epoch()).count() % 1000);
    const unsigned long long nanossegundos = static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(monotonico.time_since_epoch()).count());
    char linha[96];
    std::snprintf(linha, sizeof(linha), "hora=%s.%03d HOST_ns=%llu", hora, milissegundos, nanossegundos);
    return linha;
}

}  // namespace megakernel::host_win
