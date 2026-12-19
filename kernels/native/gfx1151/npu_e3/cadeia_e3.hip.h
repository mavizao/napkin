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

namespace cadeia_NPU_E3 {

/** Forma física do programa E3; dimensões incluem preenchimento.
 * @llmdoc K128 é a fatia aritmética, não o K total da projeção. passos_L2=0 é
 *   B residente na memtile ("r" no .e3); >=1 é B sem residência com esse
 *   número de passos de k por objeto da memtile. O leiaute host de A/B/C não
 *   depende de passos_L2 (gemm_e3_npu.py: leiaute_a/leiaute_b só usam mc/ma/k/n). */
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
    throw std::invalid_argument("forma fora do contrato E3 x1bf16/k128");
}

/** Confere passo e capacidade do preparo.
 * @param forma forma física
 * @param passo_X distância entre linhas BF16
 * @param bytes_A capacidade do BO A
 * @return void
 * @throws std::invalid_argument forma, passo ou capacidade inválidos
 * @llmdoc X precisa conter padding físico explicitamente materializado. */
inline void validar_preparo(const Forma &forma, size_t passo_X, size_t bytes_A) {
  validar_forma(forma);
  if (passo_X < static_cast<size_t>(forma.reducao) ||
      bytes_A < static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9)
    throw std::invalid_argument("passo X ou capacidade A insuficiente");
}

/** Confere os limites da faixa de consumo.
 * @param forma forma física
 * @param C início do BO alinhado a quatro bytes
 * @param linhas_uteis linhas sem padding
 * @param colunas_uteis colunas sem padding
 * @param coluna_inicial início da faixa no destino
 * @param passo_Y distância entre linhas FP32
 * @return void
 * @throws std::invalid_argument alinhamento, passo ou faixa inválidos
 * @llmdoc Lifetime, capacidades e visibilidade continuam com o chamador. */
inline void validar_consumo(const Forma &forma, const void *C, int linhas_uteis,
                            int colunas_uteis, int coluna_inicial, size_t passo_Y) {
  validar_forma(forma);
  if (!C || reinterpret_cast<uintptr_t>(C) % 4 || linhas_uteis <= 0 ||
      linhas_uteis > forma.linhas || colunas_uteis <= 0 ||
      colunas_uteis > forma.colunas || coluna_inicial < 0 ||
      static_cast<size_t>(coluna_inicial) + colunas_uteis > passo_Y)
    throw std::invalid_argument("faixa, alinhamento ou passo Y inválido");
}

/** Índice do bloco de nove bytes de A sem o eixo byte.
 * @param linha linha física de X
 * @param grupo_K grupo de oito valores de K
 * @param forma forma validada
 * @return índice do bloco bfp16ebs8
 * @llmdoc Tradução de leiaute_a: faixa,passoK,sub,faixa16,p8,meia,linha8. */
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

/** Estende bits BF16 para FP32 sem arredondamento.
 * @param bits representação BF16
 * @return FP32
 * @llmdoc Preserva subnormais na representação. */
__device__ inline float ler_BF16(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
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
 * @llmdoc leiaute_b: faixaN,passoK128,faixa16,p8,meia,coluna8. */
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
 * @param pesos bancoINT8[Ntotal,K] em ordem natural
 * @param inicio início da faixa NPU no banco completo
 * @param quantidade canais úteis da faixa
 * @param B BO B do programa E3
 * @param forma forma física previamente validada
 * @return void
 * @llmdoc Cada grupo usa o expoente compartilhado da codificação host
 *   existente; INT8 estende exatamente a BF16. EscalasF32 por canal ficam no
 *   epílogo, não em B. Canais físicos adicionais recebem zero. */
__global__ void preparar_B_W8_E3(const int8_t *pesos, int inicio, int quantidade,
                                uint8_t *B, Forma forma) {
  const size_t total = static_cast<size_t>(forma.colunas) * (forma.reducao / 8);
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int coluna = static_cast<int>(grupo / (forma.reducao / 8));
    const int grupo_K = static_cast<int>(grupo % (forma.reducao / 8));
    uint16_t valores[8];
    unsigned expoente = 0;
    for (int elemento = 0; elemento < 8; ++elemento) {
      const float valor = coluna < quantidade
          ? static_cast<float>(pesos[static_cast<size_t>(inicio + coluna) * forma.reducao + grupo_K * 8 + elemento]) : 0.f;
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
 * @param X matriz BF16 com linhas_uteis linhas lidas
 * @param passo_X distância entre linhas em elementos
 * @param linhas_uteis linhas lidas de X,1..forma.linhas; as demais entram como zero
 * @param A BO com M*K*9/8 bytes
 * @param erros estado previamente zerado
 * @param forma forma validada
 * @return void
 * @llmdoc Um item codifica oito valores. Erros: bit0 NaN/Inf, bit1 expoente255.
 *   Esperar, verificar erros e estabelecer visibilidade antes do DMA. Linhas
 *   [linhas_uteis,forma.linhas) são codificadas como BF16 zero, idênticas a um
 *   padding zero materializado (mesmo padrão dos canais extras de B). */
__global__ void preparar_X_x1BF16_E3(const uint16_t *X, size_t passo_X, int linhas_uteis,
                                    uint8_t *A, unsigned *erros, Forma forma) {
  const size_t total = static_cast<size_t>(forma.linhas) * (forma.reducao / 8);
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int linha = static_cast<int>(grupo / (forma.reducao / 8));
    const int grupo_K = static_cast<int>(grupo % (forma.reducao / 8));
    uint16_t valores[8];
    unsigned expoente = 0;
    bool invalido = false;
    for (int elemento = 0; elemento < 8; ++elemento) {
      const uint16_t bits = linha < linhas_uteis
          ? X[static_cast<size_t>(linha) * passo_X + grupo_K * 8 + elemento] : uint16_t(0);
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

/** Lê BF16 do BO com carga atômica de sistema32 (caminho escalar de 4 B).
 * @param origem início do BO alinhado a quatro bytes
 * @param indice índice BF16
 * @return FP32
 * @llmdoc Extrai meia palavra; não substitui o protocolo XRT de visibilidade.
 *   Usado quando C, as colunas úteis ou as colunas físicas não permitem a carga de 16 B. */
__device__ inline float ler_C_sistema(const uint16_t *origem, size_t indice) {
  const auto *palavras = reinterpret_cast<const uint32_t *>(origem);
  const uint32_t palavra = __hip_atomic_load(palavras + indice / 2,
      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  return ler_BF16(static_cast<uint16_t>(palavra >> ((indice & 1u) * 16)));
}

/** Lê 8 elementos BF16 contíguos (16 B) do BO host_only registrado fino via carga uint4 (global_load_b128) (A4.3).
 * @param origem início do BO alinhado a 16 bytes (registrado com hipHostRegisterMapped fino)
 * @param indice_alinhado_8 índice BF16 múltiplo de 8 (linha completa de um bloco 8x8 de C)
 * @param saida vetor de 8 valores FP32 desempacotados em registradores
 * @return void
 * @llmdoc Em BO host_only com registro fino (hipHostRegisterMapped sem CoarseGrained), a PTE
 *   já força coerência de sistema (sem linha obsoleta em L2) e a carga vetorizada de 16 B
 *   emite global_load_b128 (218-227 GB/s medidos vs 139-156 GB/s em 4 B). */
__device__ inline void ler_C_sistema_u4(const uint16_t *origem, size_t indice_alinhado_8,
                                        float saida[8]) {
  const uint4 pacote = *reinterpret_cast<const uint4 *>(origem + indice_alinhado_8);
  desempacotar_C_u4_em_f32(pacote.x, pacote.y, pacote.z, pacote.w, saida);
}

/** Consome C bruto8x8 do BO e escreve faixa útil de YFP32 (A4.3: vetorizado dwordx4 com fallback escalar).
 * @param C BO após protocolo de visibilidade (registro fino hipHostRegisterMapped)
 * @param escalas escala INT8 por coluna útil NPU
 * @param Y destino FP32 em linha maior
 * @param passo_Y distância entre linhas em elementos
 * @param coluna_inicial início da faixa NPU
 * @param linhas_uteis linhas sem padding
 * @param colunas_uteis colunas sem padding
 * @param colunas_fisicas N físico
 * @return void
 * @llmdoc Cada elemento recebe C*escala exatamente em FP32, sem cópia de C ou soma atômica.
 *   Quando C está alinhado a 16 B com colunas múltiplas de 8,
 *   lê 8 BF16 por transação global_load_b128 (uint4) diretamente de uma linha de bloco 8x8,
 *   aplica escalas elemento a elemento e grava em float4 quando alinhado (ou 8 escalares).
 *   Desalinhado, segue pelo caminho escalar (ler_C_sistema). */
__global__ void consumir_Y_escalado_E3(const uint16_t *C, const float *escalas,
                                      float *Y, size_t passo_Y, int coluna_inicial,
                                      int linhas_uteis, int colunas_uteis,
                                      int colunas_fisicas) {
  const bool alinhado_C_16B = (reinterpret_cast<uintptr_t>(C) & 15u) == 0u;
  if (alinhado_C_16B && (colunas_uteis % 8) == 0 && (colunas_fisicas % 8) == 0) {
    const int grupos_col = colunas_uteis / 8;
    const int blocos_col_fisicos = colunas_fisicas / 8;
    const size_t total_grupos = static_cast<size_t>(linhas_uteis) * static_cast<size_t>(grupos_col);
    const bool alinhado_esc_16B = (reinterpret_cast<uintptr_t>(escalas) & 15u) == 0u;
    const bool alinhado_Y_base = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) &&
                                 ((passo_Y & 3u) == 0u) && ((coluna_inicial & 3) == 0);
    for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         item < total_grupos; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const int linha = static_cast<int>(item / static_cast<size_t>(grupos_col));
      const int grupo_col = static_cast<int>(item % static_cast<size_t>(grupos_col));
      const int coluna_base = grupo_col * 8;
      const size_t bloco = static_cast<size_t>(linha / 8) * static_cast<size_t>(blocos_col_fisicos) +
                           static_cast<size_t>(grupo_col);
      const size_t indice_C_base = bloco * 64 + static_cast<size_t>(linha % 8) * 8;
      float valores[8];
      ler_C_sistema_u4(C, indice_C_base, valores);
      float saida_reg[8];
      if (alinhado_esc_16B) {
        const float4 e0 = *reinterpret_cast<const float4 *>(escalas + coluna_base);
        const float4 e1 = *reinterpret_cast<const float4 *>(escalas + coluna_base + 4);
        saida_reg[0] = valores[0] * e0.x;
        saida_reg[1] = valores[1] * e0.y;
        saida_reg[2] = valores[2] * e0.z;
        saida_reg[3] = valores[3] * e0.w;
        saida_reg[4] = valores[4] * e1.x;
        saida_reg[5] = valores[5] * e1.y;
        saida_reg[6] = valores[6] * e1.z;
        saida_reg[7] = valores[7] * e1.w;
      } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          saida_reg[k] = valores[k] * escalas[coluna_base + k];
        }
      }
      float *destino = Y + static_cast<size_t>(linha) * passo_Y + coluna_inicial + coluna_base;
      if (alinhado_Y_base) {
        *reinterpret_cast<float4 *>(destino) = make_float4(saida_reg[0], saida_reg[1], saida_reg[2], saida_reg[3]);
        *reinterpret_cast<float4 *>(destino + 4) = make_float4(saida_reg[4], saida_reg[5], saida_reg[6], saida_reg[7]);
      } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          destino[k] = saida_reg[k];
        }
      }
    }
    return;
  }
  const size_t total = static_cast<size_t>(linhas_uteis) * colunas_uteis;
  for (size_t elemento = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       elemento < total; elemento += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int linha = static_cast<int>(elemento / colunas_uteis);
    const int coluna = static_cast<int>(elemento % colunas_uteis);
    const size_t bloco = static_cast<size_t>(linha / 8) * (colunas_fisicas / 8) + coluna / 8;
    const size_t indice_C = bloco * 64 + (linha % 8) * 8 + coluna % 8;
    Y[static_cast<size_t>(linha) * passo_Y + coluna_inicial + coluna] =
        ler_C_sistema(C, indice_C) * escalas[coluna];
  }
}
} // namespace cadeia_NPU_E3
