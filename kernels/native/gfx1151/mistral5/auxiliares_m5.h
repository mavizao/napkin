/**
 * Auxiliares de dispositivo comuns aos kernels do Mistral 5 Nano: barreira de LDS, leiaute sem conflito de bancos, giro do
 * percurso de colunas e fixação de valores em registrador.
 *
 * @package megakernel.native.gfx1151.mistral5
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace megakernel::mistral5 {

/**
 * Barreira de grupo que espera só as operações de LDS (`lgkmcnt`).
 *
 * @return void
 * @llmdoc `__syncthreads()` em modo WGP também espera as leituras globais em voo (`s_waitcnt vmcnt(0)`), o que anula o
 *   pedido adiantado do próximo ladrilho. Só serve quando as threads trocam dados apenas pela LDS.
 */
__device__ __forceinline__ void barreira_lds_m5() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/**
 * Posição na LDS do par FP16 `ip` de uma fatia de `x`.
 *
 * @param ip índice linear do par na fatia
 * @return uint32_t índice permutado dentro do mesmo grupo de 16 pares
 * @llmdoc As vias leem blocos de 16 B a cada 64 B; em ordem linear, só 8 dos 32 bancos trabalhariam. Girar os quatro blocos
 *   de cada grupo por `(grupo / 2) % 4` põe as 32 vias em bancos distintos.
 */
__device__ __forceinline__ uint32_t par_lds_gemv_m5(uint32_t ip) {
    return (ip & ~12u) | ((ip + ((ip >> 5) & 3u) * 4u) & 12u);
}

/**
 * Trecho da linha lido no passo `p` por uma onda que começa no trecho `giro`.
 *
 * @tparam N trechos de 512 B por fatia da linha
 * @param p passo (`0..N-1`)
 * @param giro primeiro trecho (`0..N-1`)
 * @return uint32_t `(p + giro) mod N`
 * @llmdoc Linhas de 2 ou 4 KiB começam sempre nos mesmos canais de memória; se todas as ondas lessem as colunas na mesma
 *   ordem, disputariam poucos canais por vez. O giro depende só da linha, então não muda com o número de tokens.
 */
template <uint32_t N>
__device__ __forceinline__ uint32_t girar_passo_m5(uint32_t p, uint32_t giro) {
    const uint32_t i = p + giro;
    return (i >= N) ? (i - N) : i;
}

/**
 * Obriga o valor a estar pronto neste ponto, sem gerar instrução.
 *
 * @param v valor FP32
 * @return float o mesmo valor
 * @llmdoc Sem isto, o compilador adia a conta até o fim do laço e mantém todas as entradas dela em registrador.
 */
__device__ __forceinline__ float fixar_vgpr_m5(float v) {
    asm volatile("" : "+v"(v));
    return v;
}

/**
 * Pede a palavra alinhada de 32 bits que contém o BF16 `p[i]`.
 *
 * @param p vetor BF16
 * @param i índice
 * @return uint32_t palavra; o valor sai com `metade_bf16_m5(palavra, p, i)`
 * @llmdoc Uma leitura de 16 bits grava só metade do registrador, e o compilador espera cada uma antes de pedir a próxima.
 */
__device__ __forceinline__ uint32_t palavra_bf16_m5(const uint16_t* p, uint32_t i) {
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p + i) & ~uintptr_t(3));
}

/**
 * Extrai o BF16 `p[i]` da palavra lida por `palavra_bf16_m5`.
 *
 * @param w palavra lida
 * @param p vetor BF16
 * @param i índice
 * @return float valor FP32 exato
 */
__device__ __forceinline__ float metade_bf16_m5(uint32_t w, const uint16_t* p, uint32_t i) {
    const uint32_t desloca = (uint32_t(reinterpret_cast<uintptr_t>(p + i)) & 2u) * 8u;
    return __uint_as_float((w >> desloca) << 16);
}

/**
 * Multiplica por 256 uma das metades FP16 de `w`, com saída FP32.
 *
 * @tparam ALTA true = bits 16..31; false = bits 0..15
 * @param w par FP16
 * @return uint32_t bits FP32 exatos
 */
template <bool ALTA>
__device__ __forceinline__ uint32_t fp16_vezes_256_m5(uint32_t w) {
    uint32_t r;
    if constexpr (ALTA) {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(w), "s"(256.0f), "s"(-0.0f));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(w), "s"(256.0f), "s"(-0.0f));
    }
    return r;
}

/**
 * Desempacota 4 bytes OCP FP8 E4M3FN finitos em 4 BF16 exatos.
 *
 * @param w 4 bytes FP8
 * @return uint2 4 BF16, na ordem dos bytes
 * @llmdoc Deslocado para o expoente do FP16, o byte vale o número original dividido por 256, inclusive subnormais e zero; a
 *   multiplicação exata por 256 devolve o valor em FP32 com os 16 bits baixos zerados. São 11 instruções por 4 valores.
 */
__device__ __forceinline__ uint2 fp8x4_para_bf16x4_m5(uint32_t w) {
    typedef int16_t i16x2 __attribute__((ext_vector_type(2)));
    const uint32_t mascara = 0xBF80BF80u;
    const uint32_t impares = __builtin_bit_cast(uint32_t, __builtin_bit_cast(i16x2, w) >> i16x2{1, 1}) & mascara;
    const uint32_t pares = __builtin_bit_cast(uint32_t, __builtin_bit_cast(i16x2, w << 8) >> i16x2{1, 1}) & mascara;
    return make_uint2(
        __builtin_amdgcn_perm(fp16_vezes_256_m5<false>(impares), fp16_vezes_256_m5<false>(pares), 0x07060302u),
        __builtin_amdgcn_perm(fp16_vezes_256_m5<true>(impares), fp16_vezes_256_m5<true>(pares), 0x07060302u)
    );
}

/**
 * Desempacota 8 bytes OCP FP8 E4M3FN finitos em 8 BF16 exatos.
 *
 * @param pk 8 bytes FP8 em `(x, y)`
 * @return uint4 8 BF16, na ordem dos bytes
 */
__device__ __forceinline__ uint4 fp8x8_para_bf16x8_m5(uint2 pk) {
    const uint2 a = fp8x4_para_bf16x4_m5(pk.x);
    const uint2 b = fp8x4_para_bf16x4_m5(pk.y);
    return make_uint4(a.x, a.y, b.x, b.y);
}

/**
 * Valor da lane espelhada na outra metade da onda (`lane ^ 16`).
 *
 * @param v valor desta lane
 * @return uint32_t valor da lane `lane ^ 16`
 */
__device__ __forceinline__ uint32_t trocar_metades_m5(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}

}  // namespace megakernel::mistral5
