/**
 * Geometria da entrada GDN cedida à NPU, preparo único de B e desempacotamento de C.
 *
 * Responsabilidades:
 * - derivar a geometria da projeção de entrada GDN exclusivamente de dimensoes_modelo::* (Qwen3.8 e Qwen4);
 * - validar a forma declarada no artefato contra a do modelo compilado, com erro que traz as dimensões esperadas e as
 *   obtidas;
 * - registrar o preparo único dos pesos imutáveis B e recusar bloco com ponteiro ou geometria diferente;
 * - desempacotar oito BF16 de uma carga de 16 bytes, bit a bit.
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Sem dependência de XRT ou Win32. Não aloca memória de dispositivo nem invoca APIs de driver.
 */
#pragma once

#include "../dimensoes_modelo.h"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <hip/hip_runtime.h>

namespace cadeia_NPU_E3 {

/** @llmdoc Linhas M do bloco de prefill cedido à NPU (não é dimensão de modelo). */
inline constexpr int LINHAS_BLOCO_E3 = 2048;

/** @llmdoc Largura K da projeção de entrada GDN. */
inline constexpr int K_ENTRADA_E3 = dimensoes_modelo::OCULTO;

/** @llmdoc Total de canais N da projeção de entrada GDN. */
inline constexpr int N_TOTAL_ENTRADA_E3 = dimensoes_modelo::GDN_LINHAS_ENTRADA;

/** @llmdoc Canais da faixa NPU: 6144 no Qwen3.8 e 4096 no Qwen4, o N físico dos artefatos publicados. */
inline constexpr int N_FAIXA_NPU_E3 = dimensoes_modelo::GDN_DIM_V;

/** @llmdoc Canais da faixa GPU, [0, N_FAIXA_GPU_E3); a NPU faz o complemento. */
inline constexpr int N_FAIXA_GPU_E3 = N_TOTAL_ENTRADA_E3 - N_FAIXA_NPU_E3;

static_assert(K_ENTRADA_E3 > 0 && K_ENTRADA_E3 % 128 == 0, "E3 input K must be a multiple of 128");
static_assert(N_FAIXA_GPU_E3 > 0 && N_FAIXA_NPU_E3 > 0 && N_FAIXA_NPU_E3 % 1024 == 0,
              "E3 NPU range must be a multiple of 1024 below the total of GDN input channels");
static_assert(N_FAIXA_GPU_E3 % 4 == 0 && N_TOTAL_ENTRADA_E3 % 4 == 0,
              "E3 consumption writes groups of four FP32 aligned to 16 bytes");

/**
 * Erro explícito de integração da cadeia E3 (ponteiro de pesos B, forma do artefato ou violação de contrato).
 * @llmdoc Nunca convertido em outro caminho nem em recarga implícita de pesos.
 */
struct ErroIntegracao : std::logic_error {
  using std::logic_error::logic_error;
};

/**
 * Controlador do preparo e da sincronização únicos dos pesos imutáveis B.
 * @llmdoc A montagem registra o banco uma vez; cada bloco confere que recebeu o mesmo ponteiro. Divergência dispara
 *   ErroIntegracao, nunca recarga silenciosa.
 */
class ControladorBUnicoE3 {
  const void *pesos_ = nullptr;
  uint64_t sincronizacoes_ = 0;

public:
  /**
   * Registra a execução única de preparo e sincronização de B.
   * @param pesos endereço do banco de pesos INT8 imutável
   * @param bytes tamanho do buffer B sincronizado
   * @return void
   * @throws ErroIntegracao ponteiro nulo ou segundo registro
   * @llmdoc Emite `serve NPU_E3 setup_B=assembly_single`.
   */
  void registrar(const void *pesos, size_t bytes) {
    if (!pesos || pesos_) throw ErroIntegracao("single E3 B preparation repeated or without a weights pointer");
    pesos_ = pesos;
    ++sincronizacoes_;
    std::fprintf(stderr, "serve NPU_E3 setup_B=assembly_single layer=0 operator=0 bytes=%zu\n", bytes);
    std::fflush(stderr);
  }

  /**
   * Confere que o bloco usa o banco preparado na montagem.
   * @param pesos ponteiro de pesos recebido neste bloco
   * @return void
   * @throws ErroIntegracao ponteiro diferente do registrado
   * @llmdoc Só leitura.
   */
  void conferir(const void *pesos) const {
    if (!pesos || pesos != pesos_)
      throw ErroIntegracao("pointer mismatch of the immutable B weights in E3 session (silent reload forbidden)");
  }

  /** Quantidade de sincronizações TO_DEVICE de B desde a montagem. @return uint64_t @llmdoc Só leitura. */
  uint64_t sincronizacoes() const noexcept { return sincronizacoes_; }

  /** Volta ao estado de antes da montagem. @return void @llmdoc Chamado no fechamento completo da sessão. */
  void reiniciar() noexcept { *this = {}; }
};

/**
 * Desempacota uma carga de 16 bytes (oito BF16) em oito FP32.
 * @param pacote quatro palavras de 32 bits, dois BF16 em cada uma, o de índice menor na metade baixa
 * @param saida vetor de oito floats na ordem dos BF16
 * @return void
 * @llmdoc Exato bit a bit em todos os valores BF16, incluindo subnormais, ±0, ±Inf e NaN.
 */
__device__ inline void desempacotar_C_u4_em_f32(uint4 pacote, float saida[8]) noexcept {
  const uint32_t palavras[4] = {pacote.x, pacote.y, pacote.z, pacote.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    saida[2 * i] = __uint_as_float(palavras[i] << 16);
    saida[2 * i + 1] = __uint_as_float(palavras[i] & 0xFFFF0000u);
  }
}

}  // namespace cadeia_NPU_E3
