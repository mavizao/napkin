/**
 * Aquecimento do código de um kernel do decode: traz as instruções dele para a L2 como dado, logo no início.
 *
 * Responsabilidades:
 * - ler, numa onda por WGP e em cargas paralelas, o código do kernel que chama, do ponto de chamada até o fim dele;
 * - tirar o tamanho da leitura do próprio montador, para nunca passar do fim do código.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Os pesos lidos por um kernel expulsam da L2 o código do seguinte. Sem isto, cada lançamento busca as próprias
 *   instruções na memória, uma linha depois da outra, em série com a execução. Vale para kernel com vários KiB de código e
 *   duração de dezenas de microssegundos.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace megakernel::lote_real_m16 {

/**
 * Leituras do código do kernel em voo. Construir no início do kernel e chamar soltar() depois do primeiro ponto de espera.
 *
 * @tparam CARGAS cargas de 32 linhas de 128 B: cada uma cobre 4 KiB de código
 * @llmdoc Com menos cargas do que o código pede, o final fica sem aquecer; com mais, as que sobram repetem o fim.
 */
template <int CARGAS>
class CodigoAquecido {
    static_assert(CARGAS >= 1 && CARGAS <= 16, "code warm-up covers 4 to 64 KiB");
    /** Grupos de trabalho que leem: o despacho põe os primeiros um em cada WGP. */
    static constexpr uint32_t GRUPOS = 20u;
    uint32_t lido[CARGAS];
    bool ativa;

public:
    /**
     * Dispara as leituras na primeira onda dos primeiros grupos, sem esperar por elas.
     *
     * @llmdoc O rótulo 777 vai para a subseção 1 da seção do kernel, que o montador põe depois de todo o código dela,
     *   inclusive dos blocos que ficam após o s_endpgm. A distância até ele é uma constante de montagem. Nenhum endereço
     *   passa da última palavra antes do rótulo.
     */
    __device__ __forceinline__ CodigoAquecido() {
        ativa = blockIdx.x < GRUPOS && blockIdx.y == 0u && threadIdx.x < 32u;
        uint64_t inicio;
        uint32_t bytes;
        asm volatile("s_getpc_b64 %0\n776:\n\ts_mov_b32 %1, 777f-776b\n\t.subsection 1\n777:\n\t.previous" : "=&s"(inicio), "=s"(bytes));
        if (ativa) {
            const uint8_t* codigo = reinterpret_cast<const uint8_t*>(inicio);
#pragma unroll
            for (int c = 0; c < CARGAS; ++c) {
                const uint32_t desl = min(threadIdx.x * 128u + uint32_t(c) * 4096u, bytes - 4u) & ~3u;
                lido[c] = *reinterpret_cast<const uint32_t*>(codigo + desl);
            }
        }
    }

    /**
     * Libera os registradores das leituras.
     *
     * @return void
     * @llmdoc Espera as leituras chegarem: chamar onde a onda já esperou por outra carga, ou no fim do kernel.
     */
    __device__ __forceinline__ void soltar() const {
        if (ativa) {
#pragma unroll
            for (int c = 0; c < CARGAS; ++c) asm volatile("" : : "v"(lido[c]));
        }
    }
};

}  // namespace megakernel::lote_real_m16
