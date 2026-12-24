/**
 * Preparo e consumo reais da cadeia GPU/NPU E3, restritos à bancada.
 * Responsabilidades: codificar X BF16 em A bfp16ebs8 e consumir C BF16 em
 * ladrilhos 8x8 diretamente do BO registrado no HIP, sem cópia de Y.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Não estabelece coerência do XRT nem dispara a NPU. O chamador
 *   verifica erros antes do DMA e estabelece visibilidade antes do consumo.
 *   Aritmética exclusivamente x1bf16/k128; pares ficam no caminho existente.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "controle_f4_e3.h"
#include "../leiaute_densas.h"

namespace cadeia_NPU_E3 {

/** Forma física do programa E3; dimensões incluem preenchimento.
 * @llmdoc K128 é a fatia aritmética, não o K total da projeção. passos_L2=0 é
 *   B residente na memtile ("r" no .e3); >=1 é B sem residência com esse
 *   número de passos de k por objeto da memtile. O leiaute host de A/B/C não
 *   depende de passos_L2 (indice_A e indice_B só usam mc/ma/k/n). */
struct Forma {
  int linhas, reducao, colunas, linhas_C, linhas_A, colunas_unidade;
  int passos_L2 = 0;
};

/** Verifica as restrições físicas de x1bf16/k128.
 * @param forma forma física do programa compilado
 * @return void
 * @throws std::invalid_argument forma inválida
 * @llmdoc Não escolhe parâmetros nem estende aprovação numérica. */
inline void validar_forma(const Forma &forma) {
  if (forma.linhas <= 0 || forma.reducao <= 0 || forma.colunas <= 0 ||
      forma.linhas_C <= 0 || forma.linhas_A <= 0 || forma.colunas_unidade <= 0 ||
      forma.linhas_A % 16 || forma.linhas_C % forma.linhas_A ||
      forma.linhas % (4LL * forma.linhas_C) || forma.reducao % 128 ||
      forma.colunas_unidade % 16 || forma.colunas % (8LL * forma.colunas_unidade) ||
      forma.passos_L2 < 0 || (forma.passos_L2 && forma.reducao % (128LL * forma.passos_L2)))
    throw std::invalid_argument("shape outside the E3 x1bf16/k128 contract");
}

/** Confere o alinhamento do consumo.
 * @param C início do BO
 * @param escalas escalas da faixa NPU
 * @param Y destino FP32 em linha maior
 * @return void
 * @throws std::invalid_argument algum endereço não múltiplo de 16 bytes
 * @llmdoc Lifetime, capacidades e visibilidade continuam com o chamador. */
inline void validar_consumo(const void *C, const void *escalas, const void *Y) {
  const auto alinhado = [](const void *p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (!alinhado(C) || !alinhado(escalas) || !alinhado(Y))
    throw std::invalid_argument("invalid Y range, alignment or step");
}

/** Índice do bloco de nove bytes de A sem o eixo byte.
 * @param linha linha física de X
 * @param grupo_K grupo de oito valores de K
 * @param forma forma validada
 * @return índice do bloco bfp16ebs8
 * @llmdoc Eixos: faixa,passoK,sub,faixa16,p8,meia,linha8. */
__host__ __device__ inline size_t indice_A(int linha, int grupo_K, const Forma &forma) {
  const int dentro_C = linha % forma.linhas_C;
  const int dentro_A = dentro_C % forma.linhas_A;
  size_t indice = linha / forma.linhas_C;
  indice = indice * (forma.reducao / 128) + grupo_K / 16;
  indice = indice * (forma.linhas_C / forma.linhas_A) + dentro_C / forma.linhas_A;
  indice = indice * (forma.linhas_A / 16) + dentro_A / 16;
  indice = indice * 16 + grupo_K % 16;
  indice = indice * 2 + (dentro_A % 16) / 8;
  return indice * 8 + dentro_A % 8;
}

/** Arredonda BF16 para a mantissa inteira do expoente compartilhado.
 * @param bits BF16 finito
 * @param expoente expoente compartilhado >= expoente da entrada
 * @return mantissa conv_even
 * @llmdoc Inteiros evitam FTZ: normal (128+f)/2^(E-e+1), subnormal f/2^E. */
__device__ inline int mantissa_BF16(uint16_t bits, unsigned expoente) {
  const unsigned origem = (bits >> 7) & 255u;
  const unsigned magnitude = origem ? 128u + (bits & 127u) : bits & 127u;
  const unsigned deslocamento = origem ? expoente - origem + 1 : expoente;
  unsigned inteira = 0;
  if (!deslocamento) {
    inteira = magnitude;
  } else if (deslocamento <= 8) {
    inteira = magnitude >> deslocamento;
    const unsigned resto = magnitude & ((1u << deslocamento) - 1u);
    const unsigned metade = 1u << (deslocamento - 1u);
    if (resto > metade || (resto == metade && (inteira & 1u))) ++inteira;
  }
  return bits & 0x8000u ? -static_cast<int>(inteira) : static_cast<int>(inteira);
}

/** Índice de um bloco B na ordem de consumo E3.
 * @param coluna coluna de saída física
 * @param grupo_K grupo de oito pesos
 * @param K largura física
 * @param n colunas por unidade NPU
 * @return índice em blocos de nove bytes
 * @llmdoc Eixos: faixaN,passoK128,faixa16,p8,meia,coluna8. */
__device__ inline size_t indice_B(int coluna, int grupo_K, int K, int n) {
  const int dentro = coluna % n;
  size_t indice = coluna / n;
  indice = indice * (K / 128) + grupo_K / 16;
  indice = indice * (n / 16) + dentro / 16;
  indice = indice * 16 + grupo_K % 16;
  indice = indice * 2 + (dentro % 16) / 8;
  return indice * 8 + dentro % 8;
}

/** Prepara pesos INT8 reais de uma faixa de canais em B do E3.
 * @param pesos bancoINT8[Ntotal,K] em ordem natural, uma linha a cada passo_linha_int8(K) bytes
 * @param B BO B do programa E3
 * @param forma forma física previamente validada
 * @return void
 * @llmdoc Cada grupo usa o expoente compartilhado da codificação host
 *   existente; INT8 estende exatamente a BF16. EscalasF32 por canal ficam no
 *   epílogo, não em B. A faixa NPU começa em N_FAIXA_GPU_E3 e enche as colunas físicas. */
__global__ void preparar_B_W8_E3(const int8_t *pesos, uint8_t *B, Forma forma) {
  const size_t total = static_cast<size_t>(forma.colunas) * (forma.reducao / 8);
  const size_t passo_peso = leiaute_densas::passo_linha_int8(static_cast<uint64_t>(forma.reducao));
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int coluna = static_cast<int>(grupo / (forma.reducao / 8));
    const int grupo_K = static_cast<int>(grupo % (forma.reducao / 8));
    uint16_t valores[8];
    unsigned expoente = 0;
    for (int elemento = 0; elemento < 8; ++elemento) {
      const float valor = pesos[static_cast<size_t>(N_FAIXA_GPU_E3 + coluna) * passo_peso + grupo_K * 8 + elemento];
      valores[elemento] = static_cast<uint16_t>(__float_as_uint(valor) >> 16);
      const unsigned atual = (valores[elemento] >> 7) & 255u;
      expoente = expoente > atual ? expoente : atual;
    }
    uint8_t *destino = B + indice_B(coluna, grupo_K, forma.reducao, forma.colunas_unidade) * 9;
    destino[0] = static_cast<uint8_t>(expoente);
    for (int elemento = 0; elemento < 8; ++elemento)
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_BF16(valores[elemento], expoente)));
  }
}

/** Quantiza X real e escreve A diretamente no BO mapeado.
 * @param X matriz BF16 [M][K]
 * @param A BO com M*K*9/8 bytes
 * @param erros estado previamente zerado
 * @param forma forma validada
 * @return void
 * @llmdoc Um item codifica oito valores. Erros: bit0 NaN/Inf, bit1 expoente255.
 *   Esperar, verificar erros e estabelecer visibilidade antes do DMA. */
__global__ void preparar_X_x1BF16_E3(const uint16_t *X, uint8_t *A, unsigned *erros, Forma forma) {
  const size_t total = static_cast<size_t>(forma.linhas) * (forma.reducao / 8);
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int linha = static_cast<int>(grupo / (forma.reducao / 8));
    const int grupo_K = static_cast<int>(grupo % (forma.reducao / 8));
    uint16_t valores[8];
    unsigned expoente = 0;
    bool invalido = false;
    for (int elemento = 0; elemento < 8; ++elemento) {
      const uint16_t bits = X[static_cast<size_t>(linha) * forma.reducao + grupo_K * 8 + elemento];
      valores[elemento] = bits;
      const unsigned atual = (bits >> 7) & 255u;
      invalido = invalido || atual == 255u;
      expoente = expoente > atual ? expoente : atual;
    }
    if (invalido) { atomicOr(erros, 1u); continue; }
    bool transporte = false;
    for (int elemento = 0; elemento < 8; ++elemento)
      transporte = transporte || mantissa_BF16(valores[elemento], expoente) > 127;
    if (transporte && ++expoente == 255u) { atomicOr(erros, 2u); continue; }
    uint8_t *destino = A + indice_A(linha, grupo_K, forma) * 9;
    destino[0] = static_cast<uint8_t>(expoente);
    for (int elemento = 0; elemento < 8; ++elemento) {
      const int mantissa = mantissa_BF16(valores[elemento], expoente);
      const int limitada = mantissa < -128 ? -128 : (mantissa > 127 ? 127 : mantissa);
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(limitada));
    }
  }
}

/** Consome C bruto 8x8 do BO e escreve a faixa NPU de Y em FP32.
 * @param C BO após o protocolo de visibilidade (registro fino hipHostRegisterMapped), alinhado a 16 bytes
 * @param escalas escala INT8 por coluna NPU, alinhada a 16 bytes
 * @param Y destino FP32 [M][N_TOTAL_ENTRADA_E3], alinhado a 16 bytes
 * @return void
 * @llmdoc Cada elemento recebe C*escala exatamente em FP32, sem cópia de C ou soma atômica. Em BO host_only com
 *   registro fino a PTE já força coerência de sistema; a carga de 16 B lê uma linha de bloco 8x8 de uma vez
 *   (218-227 GB/s medidos, contra 139-156 GB/s em cargas de 4 B). */
__global__ void consumir_Y_escalado_E3(const uint16_t *C, const float *escalas, float *Y) {
  constexpr int GRUPOS = N_FAIXA_NPU_E3 / 8;
  constexpr size_t TOTAL = static_cast<size_t>(LINHAS_BLOCO_E3) * GRUPOS;
  for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       item < TOTAL; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int linha = static_cast<int>(item / GRUPOS);
    const int grupo = static_cast<int>(item % GRUPOS);
    const size_t bloco = static_cast<size_t>(linha / 8) * GRUPOS + grupo;
    float valores[8];
    desempacotar_C_u4_em_f32(*reinterpret_cast<const uint4 *>(C + bloco * 64 + (linha % 8) * 8), valores);
    const auto *e = reinterpret_cast<const float4 *>(escalas + grupo * 8);
    auto *destino = reinterpret_cast<float4 *>(
        Y + static_cast<size_t>(linha) * N_TOTAL_ENTRADA_E3 + N_FAIXA_GPU_E3 + grupo * 8);
    const float4 e0 = e[0], e1 = e[1];
    destino[0] = make_float4(valores[0] * e0.x, valores[1] * e0.y, valores[2] * e0.z, valores[3] * e0.w);
    destino[1] = make_float4(valores[4] * e1.x, valores[5] * e1.y, valores[6] * e1.z, valores[7] * e1.w);
  }
}
} // namespace cadeia_NPU_E3
