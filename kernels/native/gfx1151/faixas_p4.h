// PORTE-395 F4: número de faixas do P4 (P4-CABECA-DRAFT, cabeça do draft repartida em faixas de 64 colunas) no
// gfx1151, comum ao device (saida_composta.h) e ao host (saida_composta_host.h).
// No gfx942/gfx950 as faixas são o próprio grid base (608/512 CTAs: uma faixa por CTA, 384-512 colunas). No gfx1151
// o grid base é 40 (um CTA por CU; a sonda de residência do runtime decide o grid operacional): com 40 faixas cada uma
// teria 6272 colunas, e a escala e a cota da faixa (2 x 4 B por coluna) não cabem na FOLHA da LDS da união
// (LDS_FOLHA_BYTES = 7320: 256 + 8 x 6272 = 50 432 B). Com 8 faixas por CTA do grid base (320 faixas: 40 x 832 +
// 280 x 768 colunas) a faixa larga ocupa 256 + 8 x 832 = 6912 B e cabe; o argmax compara (chave, -id), em ordem
// total, então o vencedor não depende da partição.
// @package megakernel.native.gfx1151
// @llmdoc Header só de constantes (host e device). O plano do host que montar o P4 para o gfx1151 (F6) tem de usar
//   U6_P4_PARTES = MK_ALVO_GRID_BASE x MK_P4_FAIXAS_POR_CTA, e não o grid.
#pragma once
#include "alvo_gpu.h"  // MK_ALVO_GRID_BASE
#define MK_P4_FAIXAS_POR_CTA 8
static_assert(MK_ALVO_GRID_BASE*MK_P4_FAIXAS_POR_CTA==320, "P4 do gfx1151: 320 faixas (40 x 832 + 280 x 768 colunas)");
