// R33: faixas de CORPO da lista composta unificada (uma só tabela para HOST e device).
//
//   0..2   HC U2 (genérico/residual 0, NORMA árvore 1, GEMM HC 2)
//   3..19  GDN U3 (3..12) + PLE U3b (13..19)
//   20..39 QSA U4 (20..29; 30..39 reservados e recusados pelo contrato U4)
//   40..59 MoE U5 (no gfx1151 só as formas W8A16 e W4A16)
//   60..69 saída/MTP U6
//   >=70   fora de qualquer faixa: recusado (DESCRITOR_INVALIDO / exigir)
//
// O despacho por faixa substitui o predicado implícito CORPO>=3 (U3) e as
// classificações separadas u4/u5/u6: device (validar_tarefa/executar em
// operacoes.h) e HOST (admitir_composto em admissao_composta.h) usam esta
// mesma função. constexpr é implicitamente __host__ __device__ no clang/HIP.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include <cstdint>
#include "alvo_gpu.h"
namespace megakernel {
enum class FaixaCorpo : uint32_t { HC = 0, GDN_PLE = 1, QSA = 2, MOE = 3, SAIDA = 4, FORA = 5 };
constexpr FaixaCorpo faixa_corpo(uint64_t corpo) {
    return corpo <= 2 ? FaixaCorpo::HC : corpo <= 19 ? FaixaCorpo::GDN_PLE : corpo <= 39 ? FaixaCorpo::QSA
         : corpo <= 59 ? FaixaCorpo::MOE : corpo <= 69 ? FaixaCorpo::SAIDA : FaixaCorpo::FORA;
}
}  // namespace megakernel
