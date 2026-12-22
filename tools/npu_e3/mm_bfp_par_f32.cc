//===- mm_bfp_par_f32.cc -----------------------------------------*- C++ -*-===//
//
// Microkernels da NPU-PORTOES (portão E1 e variante C BF16), derivados do
// matmul_vectorized_2x2_bfp16 do mlir-aie (aie_kernels/linalg/mm_bfp.cc,
// Apache-2.0 WITH LLVM-exception). A e B já chegam em bfp16ebs8 (sem conversão
// no core); o C fica na L1 entre as chamadas.
//
// Modos (um por compilação, -DMODO_...):
//   - MODO_PAR: A em dois termos (alto + resto, ambos bfp16ebs8, intercalados
//     por bloco 8x8), cada bloco de B usado nos dois termos dentro do
//     registrador, C em FP32 (contrato A16);
//   - MODO_X1_F32: A em um termo, C em FP32 (referência: só a quantização da
//     ativação);
//   - MODO_X1_BF16: A em um termo, C em BF16 relido e regravado a cada chamada
//     (variante "C BF16 por fatia de K": a fatia é o k da chamada).
//
// Duas implementações (uma por compilação):
//   - padrão (v1, "seek"): laço 2×2 do mm_bfp.cc com pop_seek; leiaute A em
//     blocos [m/8][k/8][termos] (72 B por bloco), B^T em blocos [n/8][k/8], C
//     em sub-blocos 8×8 contíguos [m/8][n/8][64];
//   - -DLACO_PLANO (v2, "plano"): laço plano pós-pipelinado do config2 do ATB
//     (gemm_asymmetric_tile_buffering/config2/mm_bfp_mixed.cc), um bloco 16×16
//     de C por iteração com o k inteiro expandido e o C do bloco seguinte
//     pré-lido; fluxos sem seek, com leiaute em faixas:
//       A: faixa de 16 linhas, por passo de k [A0 (alto[, resto]), A1 (alto[,
//          resto])], cada bloco 8 linhas × 8 k;
//       B: faixa de 16 colunas, por passo de k [B0, B1], cada bloco B^T 8
//          colunas × 8 k;
//       C: [bloco 16×16 em ordem linha de blocos][4 sub-blocos 00,01,10,11][64];
//   - -DLACO_PLANO -DLACO_PICO (v3, "pico"): a v2 com o laço de k enrolado e
//     pipelinado em vez de expandido, para k longo com o acumulador parado no
//     registrador (técnica do peak-tops de Daniel Estévez, reimplementada).
//
// Responsabilidades:
//   - C[m×n] += A[m×k] · B[k×n] com blocos 2×2 de 8×8 no acumulador accfloat.
//
// @package megakernel.npu.portoes
// @llmdoc O leiaute do A em pares é o que a GPU escreveria no epílogo anterior
// (alto e resto do mesmo bloco lado a lado), então o fluxo de A é um só. Na v1
// os pops leem sempre bloco par, o que evita o defeito de pop_seek do aie_api
// (Xilinx/aie_api#17) citado no mm_bfp.cc, e o B usa só pop_seek, como o ramo
// de colA ímpar do original. Na v2 não há seek.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <utility>

#include "aie_kernel_utils.h"

#ifndef DIM_M
#define DIM_M 64
#endif
#ifndef DIM_K
#define DIM_K 64
#endif
#ifndef DIM_N
#define DIM_N 64
#endif

#if defined(MODO_PAR)
constexpr unsigned termos = 2; ///< termos de A por bloco
using tipo_c = float;          ///< tipo do C na L1
#define NOME_KERNEL matmul_par_f32
#elif defined(MODO_X1_F32)
constexpr unsigned termos = 1;
using tipo_c = float;
#define NOME_KERNEL matmul_x1_f32
#elif defined(MODO_X1_BF16)
constexpr unsigned termos = 1;
using tipo_c = bfloat16;
#define NOME_KERNEL matmul_x1_bf16
#else
#error "defina MODO_PAR, MODO_X1_F32 ou MODO_X1_BF16"
#endif

constexpr unsigned r = 8;            ///< linhas do MAC
constexpr unsigned s = 8;            ///< redução do MAC
constexpr unsigned t = 8;            ///< colunas do MAC
constexpr unsigned lin_a = DIM_M / r; ///< blocos de linha de A/C
constexpr unsigned col_a = DIM_K / s; ///< blocos de K
constexpr unsigned col_b = DIM_N / t; ///< blocos de coluna de B/C

static_assert(DIM_M % (2 * r) == 0 && DIM_N % (2 * t) == 0);
static_assert(DIM_K % (2 * s) == 0, "k múltiplo de 16 (dois blocos por passo no modo x1)");

using acc_t = aie::accum<accfloat, r * t>;
using fluxo_t = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;

/**
 * Lê um sub-bloco 8×8 do C (FP32 ou BF16) como acumulador.
 *
 * @param p endereço do sub-bloco
 * @return acumulador accfloat 8×8
 * @llmdoc No modo BF16 a conversão para accfloat é exata.
 */
static inline acc_t ler_c(const tipo_c *__restrict p) {
  return acc_t(aie::load_v<r * t>(p));
}

/**
 * Grava um acumulador no sub-bloco 8×8 do C.
 *
 * @param p endereço do sub-bloco
 * @param acc acumulador
 * @return void
 * @llmdoc No modo BF16 é aqui que a fatia de K arredonda (conv_even).
 */
static inline void gravar_c(tipo_c *__restrict p, const acc_t &acc) {
  aie::store_v(p, acc.template to_vector<tipo_c>());
}

#if defined(LACO_PLANO)

template <typename T, unsigned N, aie_dm_resource R>
using FluxoEntrada = aie::block_vector_restrict_input_buffer_stream<T, N, R>;
using FluxoA = FluxoEntrada<bfp16ebs8, r * s, aie_dm_resource::a>;
using FluxoB = FluxoEntrada<bfp16ebs8, s * t, aie_dm_resource::b>;
using PonteiroC = tipo_c __aie_dm_resource_c *__restrict;
using MMUL = aie::mmul<r, s, t, bfp16ebs8>;

constexpr int passos_k = DIM_K / s;              ///< passos de k por bloco
constexpr int blocos_col = DIM_N / (2 * t);      ///< blocos 16 de coluna
constexpr int blocos = (DIM_M / (2 * r)) * blocos_col; ///< blocos 16×16 do C
constexpr int bytes_bloco = r * s / 8 * 9;       ///< 72 bytes por bloco bfp16
constexpr int bytes_unidade = sizeof(bfp16ebs8); ///< 1 ou 9 conforme o Peano
static_assert(bytes_bloco % bytes_unidade == 0);
constexpr int unid_bloco = bytes_bloco / bytes_unidade; ///< unidades por bloco

#define NOME_PLANO_(x) x##_plano
#define NOME_PLANO(x) NOME_PLANO_(x)

extern "C" {

/**
 * C += A · B no modo da compilação, laço plano pós-pipelinado (v2).
 *
 * @param pA_in A em faixas de 16 linhas: por passo de k, A0 e A1 (cada um com
 *        `termos` blocos lado a lado)
 * @param pB_in B^T em faixas de 16 colunas: por passo de k, B0 e B1
 * @param pC_in C em [bloco 16×16][4 sub-blocos][64] (FP32 ou BF16)
 * @return void
 * @llmdoc Igual ao config2 do ATB, com C em FP32/BF16 em vez de bfp16 e o
 * passo de k dos pares fazendo 8 MACs com 2 blocos de B. O C do próximo bloco
 * é lido antes de gravar o atual; no último bloco relê o próprio (sem ler
 * além do buffer).
 */
void NOME_PLANO(NOME_KERNEL)(bfp16ebs8 *__restrict pA_in,
                             bfp16ebs8 *__restrict pB_in,
                             tipo_c *__restrict pC_in) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfp16ebs8 __aie_dm_resource_a *__restrict pA =
      (const bfp16ebs8 __aie_dm_resource_a *)pA_in;
  const bfp16ebs8 __aie_dm_resource_b *__restrict pB =
      (const bfp16ebs8 __aie_dm_resource_b *)pB_in;
  PonteiroC pC = (PonteiroC)pC_in;

  aie::vector<tipo_c, r * t> c0 = aie::load_v<r * t>(pC);
  aie::vector<tipo_c, r * t> c1 = aie::load_v<r * t>(pC + r * t);
  aie::vector<tipo_c, r * t> c2 = aie::load_v<r * t>(pC + 2 * r * t);
  aie::vector<tipo_c, r * t> c3 = aie::load_v<r * t>(pC + 3 * r * t);

  int br = 0, bc = 0;
  AIE_LOOP_GPR_REALLOC
  AIE_PREPARE_FOR_POSTPIPELINING
  for (int blk = 0; blk < blocos; blk++) {
    FluxoA fa(pA + br * (2 * termos * passos_k) * unid_bloco);
    FluxoB fb(pB + bc * (2 * passos_k) * unid_bloco);
    PonteiroC pAtual = pC + blk * (4 * r * t);
    PonteiroC pProx = (blk < blocos - 1) ? pAtual + 4 * r * t : pAtual;

    MMUL acc0((aie::accum<accfloat, r * t>(c0)));
    MMUL acc1((aie::accum<accfloat, r * t>(c1)));
    MMUL acc2((aie::accum<accfloat, r * t>(c2)));
    MMUL acc3((aie::accum<accfloat, r * t>(c3)));

    auto passo = [&]<bool BFILL>() __attribute__((always_inline)) {
      aie::block_vector<bfp16ebs8, s * t> B0, B1;
#if defined(MODO_PAR)
      aie::block_vector<bfp16ebs8, r * s> A0h, A0l, A1h, A1l;
      if constexpr (BFILL) {
        B0 = fb.pop();
        B1 = fb.pop();
      }
      A0h = fa.pop();
      A0l = fa.pop();
      A1h = fa.pop();
      A1l = fa.pop();
      if constexpr (!BFILL) {
        B0 = fb.pop();
        B1 = fb.pop();
      }
      acc0.mac(A0h, aie::op_transpose(B0));
      acc1.mac(A0h, aie::op_transpose(B1));
      acc2.mac(A1h, aie::op_transpose(B0));
      acc3.mac(A1h, aie::op_transpose(B1));
      acc0.mac(A0l, aie::op_transpose(B0));
      acc1.mac(A0l, aie::op_transpose(B1));
      acc2.mac(A1l, aie::op_transpose(B0));
      acc3.mac(A1l, aie::op_transpose(B1));
#else
      aie::block_vector<bfp16ebs8, r * s> A0, A1;
      if constexpr (BFILL) {
        B0 = fb.pop();
        B1 = fb.pop();
      }
      A0 = fa.pop();
      A1 = fa.pop();
      if constexpr (!BFILL) {
        B0 = fb.pop();
        B1 = fb.pop();
      }
      acc0.mac(A0, aie::op_transpose(B0));
      acc1.mac(A0, aie::op_transpose(B1));
      acc2.mac(A1, aie::op_transpose(B0));
      acc3.mac(A1, aie::op_transpose(B1));
#endif
    };
#if defined(LACO_PICO)
    // Técnica do peak-tops (D. Estévez): acumuladores parados no registrador
    // por um k longo, laço de k enrolado e pipelinado (código pequeno, k
    // grande sem estourar a memória de programa).
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(8)
    for (int i = 0; i < passos_k; ++i)
      passo.template operator()<false>();
#else
    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
      (passo.template operator()<(I % 8 == 0)>(), ...);
    }(std::make_integer_sequence<int, passos_k>{});
#endif

    c0 = aie::load_v<r * t>(pProx);
    c1 = aie::load_v<r * t>(pProx + r * t);
    c2 = aie::load_v<r * t>(pProx + 2 * r * t);
    c3 = aie::load_v<r * t>(pProx + 3 * r * t);

    aie::store_v(pAtual, acc0.template to_vector<tipo_c>());
    aie::store_v(pAtual + r * t, acc1.template to_vector<tipo_c>());
    aie::store_v(pAtual + 2 * r * t, acc2.template to_vector<tipo_c>());
    aie::store_v(pAtual + 3 * r * t, acc3.template to_vector<tipo_c>());

    bc = (bc == blocos_col - 1) ? 0 : bc + 1;
    br += (bc == 0) ? 1 : 0;
  }
  event1();
}
}

#else

extern "C" {

/**
 * C += A · B no modo da compilação.
 *
 * @param pA A em blocos bfp16ebs8 [m/8][k/8][termos]
 * @param pB B^T em blocos bfp16ebs8 [n/8][k/8]
 * @param pC C em sub-blocos 8×8 [m/8][n/8][64] (FP32 ou BF16)
 * @return void
 * @llmdoc Um grupo 2×2 de sub-blocos de C por iteração externa; o C do grupo
 * fica em 4 acumuladores durante todo o k da chamada.
 */
void NOME_KERNEL(bfp16ebs8 *__restrict pA, bfp16ebs8 *__restrict pB,
                 tipo_c *__restrict pC) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (unsigned zj = 0; zj < (lin_a / 2) * (col_b / 2); ++zj) {
    const unsigned z = 2 * (zj / (col_b / 2));
    const unsigned j = 2 * (zj % (col_b / 2));
    tipo_c *__restrict c00 = pC + (z * col_b + j) * (r * t);
    tipo_c *__restrict c01 = c00 + r * t;
    tipo_c *__restrict c10 = c00 + col_b * (r * t);
    tipo_c *__restrict c11 = c10 + r * t;
    acc_t a00 = ler_c(c00), a01 = ler_c(c01), a10 = ler_c(c10),
          a11 = ler_c(c11);

    fluxo_t fa(pA);
    fa.seek(z * col_a * termos);
    fluxo_t fb(pB);
    fb.seek(j * col_a);

#if defined(MODO_PAR)
    AIE_LOOP_MIN_ITERATION_COUNT(2)
    for (unsigned i = 0; i < col_a; ++i) {
      auto A0h = fa.pop();
      auto A0l = fa.pop_seek(2 * col_a - 2);
      auto A1h = fa.pop();
      auto A1l = fa.pop_seek(-(int)(2 * col_a));
      auto B0 = fb.pop_seek(col_a - 1);
      auto B1 = fb.pop_seek(-(int)col_a);
      a00 = mac_8x8_8x8T(A0h, B0, a00);
      a01 = mac_8x8_8x8T(A0h, B1, a01);
      a10 = mac_8x8_8x8T(A1h, B0, a10);
      a11 = mac_8x8_8x8T(A1h, B1, a11);
      a00 = mac_8x8_8x8T(A0l, B0, a00);
      a01 = mac_8x8_8x8T(A0l, B1, a01);
      a10 = mac_8x8_8x8T(A1l, B0, a10);
      a11 = mac_8x8_8x8T(A1l, B1, a11);
    }
#else
    AIE_LOOP_MIN_ITERATION_COUNT(1)
    for (unsigned i = 0; i < col_a; i += 2) {
      auto A0a = fa.pop();
      auto A0b = fa.pop_seek(col_a - 2);
      auto A1a = fa.pop();
      auto A1b = fa.pop_seek(-(int)col_a);
      auto B0a = fb.pop();
      auto B0b = fb.pop_seek(col_a - 2);
      auto B1a = fb.pop();
      auto B1b = fb.pop_seek(-(int)col_a);
      a00 = mac_8x8_8x8T(A0a, B0a, a00);
      a01 = mac_8x8_8x8T(A0a, B1a, a01);
      a10 = mac_8x8_8x8T(A1a, B0a, a10);
      a11 = mac_8x8_8x8T(A1a, B1a, a11);
      a00 = mac_8x8_8x8T(A0b, B0b, a00);
      a01 = mac_8x8_8x8T(A0b, B1b, a01);
      a10 = mac_8x8_8x8T(A1b, B0b, a10);
      a11 = mac_8x8_8x8T(A1b, B1b, a11);
    }
#endif
    gravar_c(c00, a00);
    gravar_c(c01, a01);
    gravar_c(c10, a10);
    gravar_c(c11, a11);
  }
  event1();
}
}

#endif
