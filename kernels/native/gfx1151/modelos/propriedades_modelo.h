// Propriedades de execução de cada modelo suportado pelo MK395: os caminhos de código que valem para um modelo e não
// para o outro, como constantes do modelo, no lugar de macros de compilação.
//
// Responsabilidades:
//   - dizer, pelo MODELO_ID do arquivo de bases escolhido em `dimensoes_modelo.h`, quais caminhos medidos e
//     promovidos no Qwen3.8-Flash-Next valem no modelo compilado;
//   - ser a única fonte dessas escolhas para os `if constexpr` do persistente e da DLL.
//
// As otimizações de recorrência GDN do prefill (GDN_F3) e de porta/redução MoE do prefill (MOE_M2_F3) valem nos dois
// modelos (Qwen3.8-Flash-Next e Qwen4-35B-A3B, Onda 9B P9.4, δ = 0). MOE_M8C permanece restrita ao Flash-Next para
// preservar a paridade composicional (δ = 0) com os segmentos de 2.048 tokens do Radix Prefix Cache no Qwen4.
//
// @package megakernel.native.gfx1151.modelos
// @llmdoc Só constantes, sem código, e fora da gramática que o leitor Python de `dimensoes_modelo.h` lê (este arquivo
//     não é lido por ele). Cada propriedade é um bool constexpr derivado do MODELO_ID; quem usa testa com
//     `if constexpr`, e o caminho desligado não gera código.
#pragma once

#include "../dimensoes_modelo.h"

namespace propriedades_modelo {

/** @llmdoc Verdadeiro no Qwen3.8-Flash-Next, o modelo em que as otimizações abaixo foram medidas e promovidas. */
inline constexpr bool FLASH_NEXT = dimensoes_modelo::MODELO_ID == 1;

/** @llmdoc MoE M8C no prefill M8B: blocos acima de 4096 tokens usam a CSR única em vez dos segmentos de 2048. No
 *  Qwen4 fica desligado para manter a paridade composicional (δ = 0) entre o bloco direto e o incremental do Radix
 *  Prefix Cache. */
inline constexpr bool MOE_M8C = FLASH_NEXT;

/** @llmdoc Recorrência GDN do prefill com as leituras e gravações da F3 (pares de tokens em float2 e portas lidas só
 *  pela onda das portas; ativa em Flash-Next e Qwen4 na Onda 9B P9.4, δ = 0). */
inline constexpr bool GDN_F3 = true;

/** @llmdoc Expansão e redução do MoE do prefill com o M2 da F3 (bilhete dinâmico da porta sobre o acumulador e zeroing
 *  uint4; ativa em Flash-Next e Qwen4 na Onda 9B P9.4, δ = 0). */
inline constexpr bool MOE_M2_F3 = true;

/** @llmdoc Persistente: MoE em lote real (roteador com streaming de h e experts W4A16 por vagas, B7.1). */
inline constexpr bool LOTE_REAL_MOE = FLASH_NEXT;

/** @llmdoc Persistente: tabela unificada de vagas do MoE em lote real (só tem efeito com LOTE_REAL_MOE). */
inline constexpr bool LOTE_REAL_MOE_UNIFICADO = FLASH_NEXT;

/** @llmdoc Persistente: lm_head em lote real (M = 8, 12 ou 16) por WMMA cooperativo, B7.2. */
inline constexpr bool LOTE_REAL_LMHEAD = FLASH_NEXT;

/** @llmdoc Persistente: cabeça podada do draft em lote real (V até 4) por WMMA cooperativo, B7.4. */
inline constexpr bool LOTE_REAL_DRAFT = FLASH_NEXT;

}  // namespace propriedades_modelo
