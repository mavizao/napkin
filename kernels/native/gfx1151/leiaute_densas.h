// Passo das linhas de peso nos bancos densos dos Qwen, comum ao carregador e a todos os kernels leitores.
//
// Responsabilidades:
//   - dizer a distância em bytes entre duas linhas INT8 (`passo_linha_int8`) e entre dois ladrilhos MXFP4 de 16 linhas
//     (`passo_ladrilho_mxfp4`) dos bancos de `leiaute_pesos.h`.
//
// @package megakernel.native.gfx1151
// @llmdoc Todas as ondas de uma densa começam na mesma coluna, cada uma na sua linha. Com linhas de 2 KiB, 4 KiB ou
//   múltiplos, esses pedidos simultâneos caem nos mesmos canais da LPDDR5X e a leitura fica entre 100 e 160 GB/s; com 256
//   B a mais por linha eles se espalham e a leitura chega perto de 200 GB/s. A folga nunca é lida: os pesos, a ordem das
//   somas e os bits da saída são os do leiaute contínuo. Ficam fora `global.embed_tokens`, lido por linha solta, e
//   `global.lm_head`, que a subida reempacota em planos próprios.
#pragma once
#include <cstdint>

namespace leiaute_densas {

/** @llmdoc Folga em bytes: um canal de memória à frente por linha, e o alinhamento de 256 B dos bancos se mantém. */
inline constexpr uint64_t FOLGA_CANAL = 256;
/** @llmdoc Linhas INT8 múltiplas deste tamanho repetem o canal da linha anterior. */
inline constexpr uint64_t PERIODO_CANAIS = 2048;

/**
 * Distância em bytes entre duas linhas de um banco denso INT8.
 *
 * @param k colunas da matriz, que são os bytes úteis da linha
 * @return uint64_t passo em bytes
 * @llmdoc As larguras fora do período (K = 256, 320 e 2560) já espalham os pedidos e ficam contínuas.
 */
constexpr uint64_t passo_linha_int8(uint64_t k) {
    return k % PERIODO_CANAIS == 0 ? k + FOLGA_CANAL : k;
}

/**
 * Distância em bytes entre dois ladrilhos de 16 linhas de um banco denso MXFP4.
 *
 * @param k colunas da matriz (múltiplo de 32); o ladrilho tem k/32 grupos de 256 B
 * @return uint64_t passo em bytes
 */
constexpr uint64_t passo_ladrilho_mxfp4(uint64_t k) {
    return k * 8u + FOLGA_CANAL;
}

}  // namespace leiaute_densas
