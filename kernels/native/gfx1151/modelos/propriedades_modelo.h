// Propriedades de execução de cada modelo suportado pelo MK395: os caminhos de código que valem para um modelo e não
// para o outro, como constantes do modelo, no lugar de macros de compilação.
//
// Responsabilidades:
//   - dizer, pelo MODELO_ID do arquivo de bases escolhido em `dimensoes_modelo.h`, quais caminhos medidos e
//     promovidos no Qwen3.8-Flash-Next valem no modelo compilado;
//   - ser a única fonte dessas escolhas para os `if constexpr` do motor.
//
// @package megakernel.native.gfx1151.modelos
// @llmdoc Só constantes, sem código, e fora da gramática que o leitor Python de `dimensoes_modelo.h` lê (este arquivo
//     não é lido por ele). Cada propriedade deriva do MODELO_ID; quem escolhe caminho por um bool testa com
//     `if constexpr`, e o caminho desligado não gera código.
#pragma once

#include <cstdint>
#include "../dimensoes_modelo.h"

namespace propriedades_modelo {

/** @llmdoc Verdadeiro no Qwen3.8-Flash-Next, o modelo em que as otimizações abaixo foram medidas e promovidas. */
inline constexpr bool FLASH_NEXT = dimensoes_modelo::MODELO_ID == 1;

/** @llmdoc MoE M8C no prefill M8B: blocos acima de 4096 tokens usam a CSR única em vez dos segmentos de 2048. No
 *  Qwen4 fica desligado para manter a paridade composicional (δ = 0) entre o bloco direto e o incremental do Radix
 *  Prefix Cache. */
inline constexpr bool MOE_M8C = FLASH_NEXT;

/** @llmdoc Verify com 3 e 4 vagas: densas INT8 e HC por WMMA cooperativo. No Qwen4 ficam na rota VALU. */
inline constexpr bool VERIFY_DENSAS_WMMA = FLASH_NEXT;

/** @llmdoc Modo `gdn_mxfp4` do `--fast` do modelo, o mesmo `fast_mode` de `models/catalog.json`: 6 requantiza a
 *  entrada e a saída da GDN, a QSA e as densas do MTP; 3 requantiza só a saída da GDN. O outro modo aceito é 0. */
inline constexpr int MODO_MXFP4_RAPIDO = FLASH_NEXT ? 6 : 3;

/** @llmdoc O `--fast` do modelo requantiza a entrada da GDN e as densas da QSA. */
inline constexpr bool ENTRADAS_MXFP4 = MODO_MXFP4_RAPIDO == 6;

/**
 * Colunas que a triagem de 2 bits das cabeças do alvo e do rascunho soma com o peso exato, em ordem crescente.
 *
 * @tparam MODELO MODELO_ID
 * @llmdoc As de maior energia média nos estados finais capturados do modelo. A lista muda quantas linhas o refino refaz, não o valor
 *   que ele calcula.
 */
template <int MODELO>
struct ColunasExatasCabeca;

/** Colunas do qwen3.8-flash-next. */
template <>
struct ColunasExatasCabeca<1> {
    static constexpr uint16_t LISTA[16] = {88, 181, 490, 634, 723, 1027, 1303, 1391, 1413, 1820, 2028, 2187, 2190, 2213, 2234, 2442};
};

/** Colunas do qwen4-35b-a3b. */
template <>
struct ColunasExatasCabeca<2> {
    static constexpr uint16_t LISTA[16] = {375, 382, 425, 504, 867, 966, 999, 1014, 1031, 1131, 1237, 1343, 1381, 1627, 1728, 1812};
};

}  // namespace propriedades_modelo
