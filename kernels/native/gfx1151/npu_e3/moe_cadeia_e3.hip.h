/**
 * Preparo de entradas MoE por segmento CSR estável para bancadas NPU.
 * Responsabilidades: reunir XBF16 na ordem de tokens contratada por F4,
 * codificar pesos MXFP4 em B bfp16, preparar HFP16 e consumir gate/up/down.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Não converte pesos para INT8 nem muda a soma ordenada de F4.
 *   Aritmética NPU do MoE permanece contrato separado do E3W8, sem aprovação.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "../f3_moe/moe_w4a16_device.h"
#include "../f4_moe_grande/interface.h"
#include "../dimensoes_modelo.h"
#include "cadeia_e3.hip.h"

namespace cadeia_NPU_E3 {

/** Confere um segmento de expert da CSR antes do preparo.
 * @param inicio índice inicial do expert em tokensU32
 * @param fim índice final exclusivo
 * @param entradas total lógico da CSR
 * @param linhas_fisicas linhas com padding da entrada NPU
 * @param multiplo_linhas múltiplo M exigido pelo programa NPU
 * @return void
 * @throws std::invalid_argument segmento ou padding inválido
 * @llmdoc O chamador obtém inicio/fim da CSR pronta de F4, sem recalcular ordem. */
inline void validar_segmento_CSR(size_t inicio, size_t fim, size_t entradas,
                                 size_t linhas_fisicas, size_t multiplo_linhas) {
  if (inicio > fim || fim > entradas || !multiplo_linhas ||
      !linhas_fisicas || linhas_fisicas < fim - inicio ||
      linhas_fisicas % multiplo_linhas)
    throw std::invalid_argument("segmento CSR ou padding NPU inválido");
}

/** Reúne X na ordem estável de um expert e preenche linhas restantes com zero.
 * @param X entrada BF16[M,K]
 * @param tokens índicesU32 da CSR global de F4
 * @param inicio início do expert em tokens
 * @param quantidade número lógico de entradas do expert
 * @param M número de tokens da entrada
 * @param K largura da entrada
 * @param linhas_fisicas linhas do destino com padding
 * @param reunido saída BF16[linhas_fisicas,K]
 * @param erros estado zerado antes do lançamento, bit0 índice fora de M
 * @return void
 * @llmdoc Copia bits, sem aritmética. IDs são U32, sem TabelaSlots64 ou
 *   truncamento de token. Não altera tokens, coeficientes, mapa nem shared512.
 *   Um erro impede o próximo preparo/DMA; padding não substitui token inválido. */
__global__ void reunir_X_CSR(const uint16_t *X, const uint32_t *tokens,
                            size_t inicio, size_t quantidade, size_t M, size_t K,
                            size_t linhas_fisicas, uint16_t *reunido,
                            unsigned *erros) {
  const size_t total = linhas_fisicas * K;
  for (size_t elemento = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       elemento < total; elemento += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t linha = elemento / K;
    if (linha >= quantidade) {
      reunido[elemento] = 0;
      continue;
    }
    const uint32_t token = moe_grande::extrair_token_csr(tokens[inicio + linha]);
    if (token >= M) {
      atomicOr(erros, 1u);
      continue;
    }
    reunido[elemento] = X[static_cast<size_t>(token) * K + elemento % K];
  }
}
/** Número de meios representado pela magnitude E2M1.
 * @param codigo nibble MXFP4 incluindo sinal
 * @return magnitude em unidades de 0,5
 * @llmdoc Identidade inteira dos códigos E2M1, sem tabela ou FP32. */
__device__ inline unsigned meios_E2M1(unsigned codigo) {
  const unsigned magnitude = codigo & 7u;
  return magnitude < 2 ? magnitude : (2u + (magnitude & 1u)) << ((magnitude >> 1) - 1u);
}

/** Prepara B bfp16 a partir de UMA matriz MXFP4 de UM expert.
 * @tparam K largura de entrada (2560 gate/up ou640 down)
 * @tparam LINHAS saídas úteis (640 gate/up ou2560 down)
 * @tparam L lanes por linha do banco ladrilho (8 gate/up ou4 down)
 * @param pesos início da matriz do expert, leiaute ladrilho F3
 * @param escalas códigos E8M0 da mesma matriz/expert
 * @param B destino no leiaute B do E3
 * @param N_fisico colunas NPU com padding, múltiplo de8*n
 * @param n colunas por unidade NPU, múltiplo16
 * @param erros estado zerado, bit1 escala fora do contrato e<=240
 * @return void
 * @llmdoc Reutiliza Geometria de F3. Cada peso é u*2^(e-128), com u em
 *   meios assinados; escreve expoente=e+2 e mantissa=u*8. A identidade não
 *   acrescenta quantização de peso, mas exige conferênciaGPU antes do uso.
 *   A aritmética de acumulação NPU ainda NÃO tem aprovação MoE. */
template <int K, int LINHAS, int L>
__global__ void preparar_B_MXFP4_E3(const uint8_t *pesos, const uint8_t *escalas,
                                   uint8_t *B, int N_fisico, int n,
                                   unsigned *erros) {
  using Geometria = f3moe::Geometria<K, LINHAS, L>;
  static_assert(K % 128 == 0, "K do E3 precisa ser múltiplo de128");
  const size_t total = static_cast<size_t>(N_fisico) * (K / 8);
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int coluna = static_cast<int>(grupo / (K / 8));
    const int grupo_K = static_cast<int>(grupo % (K / 8));
    uint8_t *destino = B + indice_B(coluna, grupo_K, K, n) * 9;
    if (coluna >= LINHAS) {
      for (int byte = 0; byte < 9; ++byte) destino[byte] = 0;
      continue;
    }
    const int grupo32 = grupo_K / 4;
    const unsigned expoente = escalas[Geometria::template desl_escala<true>(coluna, grupo32)];
    if (expoente > 240u) { atomicOr(erros, 2u); continue; }
    const uint8_t *bloco = pesos + Geometria::template desl_peso<true>(coluna, grupo32);
    destino[0] = static_cast<uint8_t>(expoente + 2u);
    for (int elemento = 0; elemento < 8; ++elemento) {
      const int posicao = (grupo_K % 4) * 8 + elemento;
      const unsigned codigo = (bloco[posicao / 2] >> (4 * (posicao & 1))) & 15u;
      const int magnitude = static_cast<int>(meios_E2M1(codigo) * 8u);
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(codigo & 8u ? -magnitude : magnitude));
    }
  }
}
/** Índice do C bruto em blocos8x8.
 * @param linha linha física
 * @param coluna coluna física
 * @param N colunas físicas
 * @return índice BF16
 * @llmdoc Mesmo contrato do consumidor E3 denso. */
__device__ inline size_t indice_C_MoE(size_t linha, int coluna, int N) {
  return (linha / 8 * (N / 8) + coluna / 8) * 64 + (linha % 8) * 8 + coluna % 8;
}

/** Consome gate/up NPU em HFP16 na permutação F4 (A4.3: vetorizado dwordx4 com fallback escalar).
 * @param gate C BF16 bruto8x8 após visibilidade (registro fino hipHostRegisterMapped)
 * @param up C BF16 bruto8x8 após visibilidade (registro fino hipHostRegisterMapped)
 * @param H destinoFP16[MOE_PARCELAS*M, MOE_INTERMEDIARIO] de F4
 * @param inicio início do segmento do expert na CSR
 * @param quantidade linhas úteis do segmento
 * @param N_fisico colunas físicas dos dois programas E3, pelo menos MOE_INTERMEDIARIO
 * @return void
 * @llmdoc Mesma expressão SiLU(g)*u e conversão FP16 de F3, sem redução.
 *   Com gate/up alinhados a 16 B, usa ler_C_sistema_u4 (global_load_b128) para ler 8 elementos
 *   BF16 contíguos por linha de bloco 8x8; desalinhado, segue pelo caminho escalar (ler_C_sistema). */
__global__ void consumir_gate_up_MoE(const uint16_t *gate, const uint16_t *up,
                                    _Float16 *H, size_t inicio, size_t quantidade,
                                    int N_fisico) {
  static_assert((dimensoes_modelo::MOE_INTERMEDIARIO % 8) == 0,
                "MOE_INTERMEDIARIO deve ser múltiplo de 8 para leitura dwordx4 de C");
  const bool alinhado_16B = ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                            ((N_fisico % 8) == 0);
  if (alinhado_16B) {
    constexpr int grupos_col = dimensoes_modelo::MOE_INTERMEDIARIO / 8;
    const size_t total_grupos = quantidade * static_cast<size_t>(grupos_col);
    for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         item < total_grupos; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const size_t linha = item / static_cast<size_t>(grupos_col);
      const int grupo_col = static_cast<int>(item % static_cast<size_t>(grupos_col));
      const int coluna_base = grupo_col * 8;
      const size_t indice_base = indice_C_MoE(linha, coluna_base, N_fisico);
      float g[8], u[8];
      ler_C_sistema_u4(gate, indice_base, g);
      ler_C_sistema_u4(up, indice_base, u);
      const size_t base_H = (inicio + linha) * dimensoes_modelo::MOE_INTERMEDIARIO;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        H[base_H + f3moe::posicao_permutada(coluna_base + k)] =
            static_cast<_Float16>(g[k] / (1.f + expf(-g[k])) * u[k]);
      }
    }
    return;
  }
  const size_t total = quantidade * dimensoes_modelo::MOE_INTERMEDIARIO;
  for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       item < total; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t linha = item / dimensoes_modelo::MOE_INTERMEDIARIO;
    const int coluna = static_cast<int>(item % dimensoes_modelo::MOE_INTERMEDIARIO);
    const size_t indice = indice_C_MoE(linha, coluna, N_fisico);
    const float g = ler_C_sistema(gate, indice), u = ler_C_sistema(up, indice);
    H[(inicio + linha) * dimensoes_modelo::MOE_INTERMEDIARIO + f3moe::posicao_permutada(coluna)] =
        static_cast<_Float16>(g / (1.f + expf(-g)) * u);
  }
}

/** Arredonda FP32 normal exato de um FP16 para mantissa bfp.
 * @param bits FP32 normal finito, ou zero
 * @param expoente expoente compartilhado não menor que o da entrada
 * @return mantissa conv_even
 * @llmdoc FP16 mínimo2^-24 é normal em FP32; não há subnormalFP32 aqui. */
__device__ inline int mantissa_H_FP16(uint32_t bits, unsigned expoente) {
  const unsigned origem = (bits >> 23) & 255u;
  if (!origem) return 0;
  const unsigned magnitude = (bits & 0x7fffffu) | 0x800000u;
  const unsigned deslocamento = expoente - origem + 17;
  unsigned inteira = 0;
  if (deslocamento <= 24) {
    inteira = magnitude >> deslocamento;
    const unsigned resto = magnitude & ((1u << deslocamento) - 1u);
    const unsigned metade = 1u << (deslocamento - 1u);
    if (resto > metade || (resto == metade && (inteira & 1u))) ++inteira;
  }
  return bits & 0x80000000u ? -static_cast<int>(inteira) : static_cast<int>(inteira);
}

/** Prepara down diretamente de HFP16 permutado, sem arredondar a BF16.
 * @param H HFP16 permutado[11M,640]
 * @param inicio início CSR do expert
 * @param quantidade linhas úteis
 * @param A BO A do E3
 * @param erros estado zerado, bit0 não finito e bit1 expoente255
 * @param forma forma física com K640
 * @return void
 * @llmdoc Interpreta FP16 como FP16, estende a FP32 exatamente e quantiza
 *   um termo bfp. Padding é zero. Deve aguardar H, verificar erros e aplicar
 *   protocolo de visibilidade antes do DMA. Essa quantização exige aceiteMoE. */
__global__ void preparar_H_FP16_E3(const _Float16 *H, size_t inicio,
                                  size_t quantidade, uint8_t *A,
                                  unsigned *erros, Forma forma) {
  const size_t total = static_cast<size_t>(forma.linhas) * (dimensoes_modelo::MOE_INTERMEDIARIO / 8);
  for (size_t grupo = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       grupo < total; grupo += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t linha = grupo / (dimensoes_modelo::MOE_INTERMEDIARIO / 8);
    const int grupo_K = static_cast<int>(grupo % (dimensoes_modelo::MOE_INTERMEDIARIO / 8));
    uint32_t valores[8];
    unsigned expoente = 0;
    bool invalido = false;
    for (int elemento = 0; elemento < 8; ++elemento) {
      const float valor = linha < quantidade
          ? static_cast<float>(H[(inicio + linha) * dimensoes_modelo::MOE_INTERMEDIARIO +
                                 f3moe::posicao_permutada(grupo_K * 8 + elemento)]) : 0.f;
      const uint32_t bits = __float_as_uint(valor);
      valores[elemento] = bits;
      const unsigned atual = (bits >> 23) & 255u;
      invalido = invalido || atual == 255u;
      expoente = expoente > atual ? expoente : atual;
    }
    if (invalido) { atomicOr(erros, 1u); continue; }
    bool transporte = false;
    for (int elemento = 0; elemento < 8; ++elemento)
      transporte = transporte || mantissa_H_FP16(valores[elemento], expoente) > 127;
    if (transporte && ++expoente == 255u) { atomicOr(erros, 2u); continue; }
    uint8_t *destino = A + indice_A(static_cast<int>(linha), grupo_K, forma) * 9;
    destino[0] = static_cast<uint8_t>(expoente);
    for (int elemento = 0; elemento < 8; ++elemento)
      destino[elemento + 1] = static_cast<uint8_t>(static_cast<int8_t>(mantissa_H_FP16(valores[elemento], expoente)));
  }
}

/** Consome down NPU em YsF32 por linha CSR, já com coeficiente de roteamento (A4.3: dwordx4).
 * @param C acumuladorBF16 bruto8x8 após visibilidade (registro fino hipHostRegisterMapped)
 * @param coef coefF32[MOE_PARCELAS*M] da CSR de F4
 * @param Ys parciaisFP32[MOE_PARCELAS*M, OCULTO]
 * @param inicio início do segmento do expert
 * @param quantidade linhas úteis
 * @param N_fisico N físico do programa down, pelo menos OCULTO
 * @return void
 * @llmdoc Replica coef*(down.H) de F3 por slot. Não soma experts nem escreve Yfinal.
 *   Com C alinhado a 16 B, usa ler_C_sistema_u4 (global_load_b128); desalinhado, segue pelo caminho escalar. */
__global__ void consumir_down_MoE(const uint16_t *C, const float *coef, float *Ys,
                                 size_t inicio, size_t quantidade, int N_fisico) {
  static_assert((dimensoes_modelo::OCULTO % 8) == 0,
                "OCULTO deve ser múltiplo de 8 para leitura dwordx4 de C");
  const bool alinhado_16B = ((reinterpret_cast<uintptr_t>(C) & 15u) == 0u) && ((N_fisico % 8) == 0);
  if (alinhado_16B) {
    constexpr int grupos_col = dimensoes_modelo::OCULTO / 8;
    const size_t total_grupos = quantidade * static_cast<size_t>(grupos_col);
    const bool alinhado_Ys_16B = (reinterpret_cast<uintptr_t>(Ys) & 15u) == 0u;
    for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         item < total_grupos; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const size_t linha = item / static_cast<size_t>(grupos_col);
      const int grupo_col = static_cast<int>(item % static_cast<size_t>(grupos_col));
      const int coluna_base = grupo_col * 8;
      const size_t indice_base = indice_C_MoE(linha, coluna_base, N_fisico);
      float valores[8];
      ler_C_sistema_u4(C, indice_base, valores);
      const float c = coef[inicio + linha];
      float *destino = Ys + (inicio + linha) * dimensoes_modelo::OCULTO + coluna_base;
      if (alinhado_Ys_16B) {
        *reinterpret_cast<float4 *>(destino) =
            make_float4(c * valores[0], c * valores[1], c * valores[2], c * valores[3]);
        *reinterpret_cast<float4 *>(destino + 4) =
            make_float4(c * valores[4], c * valores[5], c * valores[6], c * valores[7]);
      } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) destino[k] = c * valores[k];
      }
    }
    return;
  }
  const size_t total = quantidade * dimensoes_modelo::OCULTO;
  for (size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       item < total; item += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t linha = item / dimensoes_modelo::OCULTO;
    const int coluna = static_cast<int>(item % dimensoes_modelo::OCULTO);
    Ys[(inicio + linha) * dimensoes_modelo::OCULTO + coluna] =
        coef[inicio + linha] * ler_C_sistema(C, indice_C_MoE(linha, coluna, N_fisico));
  }
}
} // namespace cadeia_NPU_E3
