/** Down VOPD sem consulta ao contador da primeira parcela.
 * Responsabilidade: executar a variante sem alterar o símbolo legado.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Não muda a grade, a ordem aritmética ou a publicação global do down. */
#pragma once
#include "reducao.h"

namespace moe_grande {
/** Executa a redução VOPD com ordem zero direta em todas as faixas.
 * @param a CSR e latch originais.
 * @param b Bancos de pesos originais.
 * @param s Intermediário e acumulador fornecidos pelo chamador.
 * @return Nada.
 * @throws Não lança no dispositivo.
 * @llmdoc A forma VALU e as formas WMMA conservam toda a projeção e a publicação. */
static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) ATRIBUTOS_CALCULAR_REDUCAO
void calcular_reducao_VOPD_primeira_parcela(Agrupamento a, Bancos b, Saidas s) {
    executar_laco_reducao_VOPD<true, false>(a, b, s);
}

/** Variante Delta-E8M0 lossless de `calcular_reducao_VOPD_primeira_parcela` (8 ondas/SIMD <= 192 VGPR, 0 B/lane spill). */
static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) ATRIBUTOS_CALCULAR_REDUCAO_DELTA_E8M0
void calcular_reducao_VOPD_primeira_parcela_delta_e8m0(Agrupamento a, Bancos b, Saidas s) {
    executar_laco_reducao_VOPD<true, true>(a, b, s);
}
} // namespace moe_grande
