/**
 * Lançamento de kernel do decode com escolha do bit de barreira.
 *
 * Responsabilidades:
 * - lançar um kernel que pode correr junto do anterior, quando os dois são independentes;
 * - manter a conferência de tipos dos argumentos contra a assinatura do kernel.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Só HOST. Vale direto num stream e dentro de captura de hipGraph_t.
 */
#pragma once
#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <tuple>
#include <utility>

namespace megakernel::lote_real_m16 {

/** Relação de um lançamento com o que já está no mesmo fluxo. */
enum class OrdemM16 : uint32_t {
    DEPOIS = 0,                      ///< espera tudo o que veio antes, como hipLaunchKernelGGL
    JUNTO = hipExtAnyOrderLaunch     ///< pode correr junto do lançamento anterior
};

/**
 * Lança um kernel depois do que está no fluxo ou junto do lançamento anterior.
 *
 * @tparam P tipos dos parâmetros do kernel
 * @tparam A tipos dos argumentos, conversíveis para P
 * @param ordem OrdemM16::JUNTO tira só a espera deste lançamento
 * @param kernel função __global__
 * @param grade blocos em x, y e z
 * @param bloco threads por bloco
 * @param fluxo stream HIP
 * @param argumentos argumentos do kernel, na ordem
 * @return hipError_t retorno do lançamento
 * @llmdoc Um lançamento JUNTO começa depois de o anterior ter começado, então ainda vem depois de tudo o que o
 *   anterior esperou; o próximo lançamento DEPOIS espera os dois. Exige que os dois não escrevam o que o outro lê ou
 *   escreve; quem chama traz essa prova no lugar do lançamento.
 */
template <class... P, class... A>
inline hipError_t lancar_kernel_m16(OrdemM16 ordem, void (*kernel)(P...), dim3 grade, dim3 bloco, hipStream_t fluxo,
                                    A&&... argumentos) {
    static_assert(sizeof...(P) == sizeof...(A), "one argument per kernel parameter");
    std::tuple<P...> valores(std::forward<A>(argumentos)...);
    return std::apply([&](auto&... v) {
        void* ponteiros[] = {const_cast<void*>(static_cast<const void*>(&v))...};
        return hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), grade, bloco, ponteiros, 0, fluxo, nullptr,
                                  nullptr, int(ordem));
    }, valores);
}

}  // namespace megakernel::lote_real_m16
