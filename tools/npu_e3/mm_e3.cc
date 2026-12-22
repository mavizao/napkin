//===- mm_e3.cc --------------------------------------------------*- C++ -*-===//
//
// Microkernel do E3 da NPU (GEMM com DMA): o laço plano v2 da NPU-PORTOES
// (mm_bfp_par_f32.cc, incluído sem cópia) com o C da chamada deslocado por
// sub-ladrilho, para o buffer assimétrico (ATB): o C da L1 tem mc linhas e
// cada chamada recebe um A de ma = mc / rho linhas e atualiza só as ma linhas
// do sub-ladrilho `sub`.
//
// Responsabilidades:
//   - C[sub] += A[ma×k] · B[k×n] no modo da compilação (MODO_PAR, MODO_X1_F32
//     ou MODO_X1_BF16), com DIM_M = ma;
//   - nada além do deslocamento: a aritmética é a mesma do E1 (mesmo k por
//     chamada = mesma fatia de K no modo C BF16).
//
// @package megakernel.npu.e3
// @llmdoc O leiaute do C da L1 é [sub-ladrilho][bloco 16×16 em linha
// maior][4 sub-blocos 00,01,10,11][64], ou seja, o do laço plano para mc
// linhas; o deslocamento de um sub-ladrilho é ma·n elementos. Compilado com
// -I da pasta onde está o mm_bfp_par_f32.cc e com as mesmas flags do teto
// (-DLACO_PLANO e os limites do pós-pipelinador). O símbolo vem de
// NOME_SIMBOLO_E3, definido pelo fonte de cada variante (mm_e3_<marca>.cc),
// porque o IRON reaproveita o objeto quando só o -D muda.
//
//===----------------------------------------------------------------------===//

#include "mm_bfp_par_f32.cc"

#include <cstdint>

#ifndef NOME_SIMBOLO_E3
#error "defina NOME_SIMBOLO_E3 (o fonte da variante, gerado por gemm_e3_npu.montar, define)"
#endif

extern "C" {

/**
 * C[sub] += A · B, com o C do sub-ladrilho `sub` dentro do C da L1.
 *
 * @param pA A do sub-ladrilho (ma × k) em faixas, no leiaute do laço plano
 * @param pB B^T (k × n) em faixas, no leiaute do laço plano
 * @param pC C da L1 inteiro (mc × n), FP32 ou BF16 conforme o modo
 * @param sub índice do sub-ladrilho (0 .. rho − 1)
 * @return void
 * @llmdoc Só desloca o ponteiro do C e chama o laço plano v2.
 */
void NOME_SIMBOLO_E3(bfp16ebs8 *__restrict pA, bfp16ebs8 *__restrict pB,
                     tipo_c *__restrict pC, int32_t sub) {
  NOME_PLANO(NOME_KERNEL)(pA, pB, pC + sub * (DIM_M * DIM_N));
}
}
