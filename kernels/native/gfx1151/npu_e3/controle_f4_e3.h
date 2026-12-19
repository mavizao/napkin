/**
 * Contratos puros de controle, geometria paramétrica, preparo único de B,
 * desempacotamento vetorizado de C e diagnóstico da Frente 4 (NPU E3 no prefill).
 *
 * Responsabilidades:
 * - derivar toda a geometria da projeção de entrada GDN e de saída exclusivamente
 *   de dimensoes_modelo::* (A4.5, zero literais de dimensão, Qwen3.8 + Qwen4);
 * - validar compatibilidade entre metadados do xclbin e dimensoes_modelo::*,
 *   emitindo erro explícito com dimensões esperadas vs obtidas em mismatch;
 * - controlar o preparo e sincronização únicos dos pesos imutáveis B (A4.1),
 *   lançando ErroIntegracao em divergência de ponteiro ou geometria;
 * - fornecer desempacotamento idêntico bit a bit de 8 elementos BF16 em uint4
 *   (A4.3) para GPU e provas de CPU;
 * - coletar telemetria diagnóstica fora do caminho quente (A4.4, desligada por padrão).
 *
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Cabeçalho C++17/HIP sem dependência de XRT ou Win32: compilável tanto
 *   no host Linux/Windows com g++ (provas de CPU) quanto no hipcc para gfx1151.
 *   Não aloca memória de dispositivo nem invoca APIs de driver.
 */
#pragma once

#include "../dimensoes_modelo.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef __host__
#define MK395_F4_HOST_DEVICE_DEFINIDO_LOCALMENTE 1
#define __host__
#define __device__
#endif

namespace cadeia_NPU_E3 {

/** @llmdoc Tamanho de bloco M (linhas) do contrato de prefill NPU E3 (não é dimensão de modelo). */
inline constexpr int LINHAS_BLOCO_E3 = 2048;

/** @llmdoc Mínimo de linhas de prova da forma densa E3. */
inline constexpr int LINHAS_PROVA_CURTA_E3 = 256;

/** @llmdoc Largura de redução K da projeção de entrada GDN derivada de dimensoes_modelo::OCULTO. */
inline constexpr int K_ENTRADA_E3 = dimensoes_modelo::OCULTO;

/** @llmdoc Total de canais N da projeção de entrada GDN derivado de dimensoes_modelo::GDN_LINHAS_ENTRADA. */
inline constexpr int N_TOTAL_GDN_ENTRADA_E3 = dimensoes_modelo::GDN_LINHAS_ENTRADA;

/** @llmdoc Faixa padrão de canais NPU da entrada GDN derivada de dimensoes_modelo::GDN_DIM_V. */
inline constexpr int N_FAIXA_NPU_GDN_PADRAO_E3 = dimensoes_modelo::GDN_DIM_V;

/** @llmdoc Faixa padrão de canais GPU da entrada GDN (complemento exato de N_FAIXA_NPU_GDN_PADRAO_E3). */
inline constexpr int N_FAIXA_GPU_GDN_PADRAO_E3 = N_TOTAL_GDN_ENTRADA_E3 - N_FAIXA_NPU_GDN_PADRAO_E3;

/** @llmdoc Largura de redução K da projeção de saída derivada de dimensoes_modelo::SAIDA_MISTURADOR. */
inline constexpr int K_SAIDA_E3 = dimensoes_modelo::SAIDA_MISTURADOR;

/** @llmdoc Total de canais N da projeção de saída derivado de dimensoes_modelo::OCULTO. */
inline constexpr int N_SAIDA_E3 = dimensoes_modelo::OCULTO;

static_assert(K_ENTRADA_E3 > 0 && (K_ENTRADA_E3 % 8) == 0,
              "dimensoes_modelo::OCULTO deve ser positivo e múltiplo de 8 para a cadeia E3");
static_assert((K_ENTRADA_E3 % 128) == 0,
              "dimensoes_modelo::OCULTO deve ser múltiplo da fatia K128 do E3");
static_assert(N_FAIXA_NPU_GDN_PADRAO_E3 > 0 && (N_FAIXA_NPU_GDN_PADRAO_E3 % 8) == 0,
              "faixa NPU GDN padrão deve ser positiva e múltipla de 8 elementos BF16");
static_assert(N_FAIXA_GPU_GDN_PADRAO_E3 > 0,
              "faixa GPU GDN padrão deve ser positiva");
static_assert(N_FAIXA_GPU_GDN_PADRAO_E3 + N_FAIXA_NPU_GDN_PADRAO_E3 == N_TOTAL_GDN_ENTRADA_E3,
              "soma das faixas GPU e NPU deve igualar dimensoes_modelo::GDN_LINHAS_ENTRADA");
static_assert((dimensoes_modelo::MOE_INTERMEDIARIO % 8) == 0,
              "dimensoes_modelo::MOE_INTERMEDIARIO deve ser múltiplo de 8 para cargas dwordx4");
static_assert((dimensoes_modelo::OCULTO % 8) == 0,
              "dimensoes_modelo::OCULTO deve ser múltiplo de 8 para cargas dwordx4");

/**
 * Erro explícito de integração da cadeia E3 (divergência de ponteiro de pesos B,
 * mismatch entre metadados de xclbin e dimensoes_modelo::*, ou violação de contrato).
 * @llmdoc Nunca convertido em fallback silencioso nem recarga implícita de pesos.
 */
struct ErroIntegracao : std::logic_error {
  using std::logic_error::logic_error;
};

/**
 * Política de execução do trabalhador da sessão E3 (A4.2).
 * @llmdoc PERSISTENTE mantém 1 única thread por sessão; POR_BLOCO preserva criação/join
 *   por bloco para bisseção A/B.
 */
enum class ModoTrabalhadorE3 : uint32_t {
  PERSISTENTE = 0,
  POR_BLOCO = 1
};

/**
 * Descritor de um banco de pesos imutáveis B (camada, operador) fornecido na montagem única (A4.1 / Onda 4C).
 * @llmdoc Quando peso == nullptr, o preparo único de B ocorre no primeiro bloco e é
 *   reutilizado nos blocos seguintes com a mesma checagem estrita de ponteiro.
 *   operador: 0 = DENSA_ENTRADA, 1 = DENSA_SAIDA (compatível com inicialização agregada de 5 campos para camada 0).
 */
struct PesosBImutaveisE3 {
  const int8_t *peso = nullptr;
  int canais_GPU = 0;
  int canais_NPU = 0;
  int k = 0;
  int n_total = 0;
  uint32_t camada = 0;
  uint32_t operador = 0;
};

/**
 * Resumo mínimo de forma física de um artefato/xclbin E3 para validação paramétrica (A4.5).
 * @llmdoc Espelha os campos de Forma sem depender de cabeçalhos HIP/XRT.
 */
struct GeometriaFormaE3 {
  int linhas = 0;
  int reducao = 0;
  int colunas = 0;
  int linhas_C = 0;
  int linhas_A = 0;
  int colunas_unidade = 0;
  int passos_L2 = 0;
};

/**
 * Valida a geometria de uma projeção densa E3 contra o par (N_total, K) esperado (A4.5 / Onda 4C).
 * @param linhas linhas úteis do bloco (M)
 * @param reducao largura K da projeção
 * @param canais_GPU canais processados pela GPU
 * @param canais_NPU canais processados pela NPU
 * @param n_total_esperado total de canais N da projeção (GDN_LINHAS_ENTRADA, ATENCAO_LINHAS_ENTRADA ou OCULTO)
 * @param k_esperado largura K esperada (OCULTO ou SAIDA_MISTURADOR)
 * @return void
 * @throws ErroIntegracao quando qualquer dimensão diverge do modelo compilado ou do alinhamento
 * @llmdoc Generaliza a guarda de entrada GDN para cobrir entrada GDN, entrada QSA e saída GDN/QSA em Qwen3.8 e Qwen4.
 */
inline void validar_geometria_densa_E3(int linhas, int reducao, int canais_GPU, int canais_NPU,
                                       int n_total_esperado, int k_esperado) {
  if (linhas <= 0) {
    throw ErroIntegracao("geometria E3 inválida: linhas M=" + std::to_string(linhas) + " deve ser > 0");
  }
  if (reducao != k_esperado) {
    throw ErroIntegracao("mismatch de geometria E3 em K: esperado=" + std::to_string(k_esperado) +
                         ", obtido=" + std::to_string(reducao));
  }
  if (canais_GPU <= 0 || canais_NPU <= 0 || (canais_NPU % 8) != 0 ||
      canais_GPU + canais_NPU != n_total_esperado) {
    throw ErroIntegracao("mismatch de divisão densa E3: canais_GPU=" + std::to_string(canais_GPU) +
                         " canais_NPU=" + std::to_string(canais_NPU) +
                         " esperado_soma=" + std::to_string(n_total_esperado) +
                         " (canais_NPU múltiplo de 8 e ambos positivos)");
  }
}

/**
 * Valida uma geometria densa E3 contra qualquer uma das três projeções do modelo compilado (Onda 4C).
 * @param linhas linhas úteis do bloco (M)
 * @param reducao largura K da projeção
 * @param canais_GPU canais processados pela GPU
 * @param canais_NPU canais processados pela NPU
 * @return void
 * @throws ErroIntegracao quando (K, N_total) não pertence às projeções densas do modelo compilado
 */
inline void validar_geometria_densa_modelo_E3(int linhas, int reducao, int canais_GPU, int canais_NPU) {
  const int n_total = canais_GPU + canais_NPU;
  if (reducao == K_ENTRADA_E3 &&
      (n_total == N_TOTAL_GDN_ENTRADA_E3 || n_total == dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)) {
    validar_geometria_densa_E3(linhas, reducao, canais_GPU, canais_NPU, n_total, K_ENTRADA_E3);
    return;
  }
  if (reducao == K_SAIDA_E3 && n_total == N_SAIDA_E3) {
    validar_geometria_densa_E3(linhas, reducao, canais_GPU, canais_NPU, N_SAIDA_E3, K_SAIDA_E3);
    return;
  }
  throw ErroIntegracao("geometria densa E3 incompatível com dimensoes_modelo (modelo_id=" +
                       std::to_string(dimensoes_modelo::MODELO_ID) + "): M=" + std::to_string(linhas) +
                       " K=" + std::to_string(reducao) + " N_total=" + std::to_string(n_total));
}

/**
 * Valida a geometria da projeção de entrada GDN contra dimensoes_modelo::* (A4.5).
 * @param linhas linhas úteis do bloco (M)
 * @param reducao largura K da projeção (deve igualar dimensoes_modelo::OCULTO)
 * @param canais_GPU canais processados pela GPU
 * @param canais_NPU canais processados pela NPU
 * @return void
 * @throws ErroIntegracao quando qualquer dimensão diverge do modelo compilado ou do alinhamento
 * @llmdoc Wrapper compatível sobre validar_geometria_densa_E3 para entrada GDN.
 */
inline void validar_geometria_densa_entrada_E3(int linhas, int reducao, int canais_GPU, int canais_NPU) {
  validar_geometria_densa_E3(linhas, reducao, canais_GPU, canais_NPU, N_TOTAL_GDN_ENTRADA_E3, K_ENTRADA_E3);
}

/**
 * Valida a compatibilidade de um xclbin carregado contra qualquer projeção densa do modelo compilado (Onda 4C).
 * @param obtida geometria declarada nos metadados do xclbin carregado
 * @param linhas_esperadas M mínimo requerido
 * @param reducao_esperada K esperado (OCULTO ou SAIDA_MISTURADOR)
 * @param canais_NPU_esperados canais úteis da faixa NPU
 * @param n_total_esperado total de canais N da projeção (para impedir N físico >= N_total)
 * @return void
 * @throws ErroIntegracao descrevendo explicitamente as dimensões esperadas vs obtidas no xclbin
 * @llmdoc Aceita obtida.colunas >= colunas_minimas (múltiplo do passo de colunas) para permitir que uma forma mais
 *   larga já compilada (ex.: N6144 em Flash-Next) atenda entrada_QSA (5120 canais) com padding de B em zero.
 */
inline void validar_xclbin_geometria_densa_E3(const GeometriaFormaE3 &obtida,
                                              int linhas_esperadas,
                                              int reducao_esperada,
                                              int canais_NPU_esperados,
                                              int n_total_esperado) {
  const bool eh_saida = (reducao_esperada == K_SAIDA_E3);
  const int passo_M = eh_saida ? 1024 : 256;
  const int passo_N = eh_saida ? 512 : 1024;
  const int colunas_min = ((canais_NPU_esperados + passo_N - 1) / passo_N) * passo_N;
  const int linhas_fisicas_esperadas = ((linhas_esperadas + passo_M - 1) / passo_M) * passo_M;
  if (obtida.reducao != reducao_esperada || obtida.linhas < linhas_fisicas_esperadas ||
      obtida.colunas < colunas_min || obtida.colunas <= 0 ||
      (obtida.colunas % passo_N) != 0 || obtida.colunas >= n_total_esperado) {
    throw ErroIntegracao("mismatch entre xclbin E3 e dimensoes_modelo (modelo_id=" +
                         std::to_string(dimensoes_modelo::MODELO_ID) + "): esperado=(M>=" +
                         std::to_string(linhas_fisicas_esperadas) + ",K=" + std::to_string(reducao_esperada) +
                         ",N>=" + std::to_string(colunas_min) + "<" + std::to_string(n_total_esperado) +
                         "), obtido=(M=" + std::to_string(obtida.linhas) + ",K=" + std::to_string(obtida.reducao) +
                         ",N=" + std::to_string(obtida.colunas) + ")");
  }
}

/**
 * Valida a compatibilidade de um xclbin carregado contra a geometria da entrada GDN do modelo compilado (A4.5).
 * @param obtida geometria declarada nos metadados do xclbin carregado
 * @param linhas_esperadas M mínimo requerido
 * @param canais_NPU_esperados canais úteis da faixa NPU
 * @return void
 * @throws ErroIntegracao descrevendo explicitamente as dimensões esperadas vs obtidas no xclbin
 * @llmdoc Wrapper compatível sobre validar_xclbin_geometria_densa_E3.
 */
inline void validar_xclbin_geometria_entrada_E3(const GeometriaFormaE3 &obtida,
                                                int linhas_esperadas,
                                                int canais_NPU_esperados) {
  validar_xclbin_geometria_densa_E3(obtida, linhas_esperadas, K_ENTRADA_E3, canais_NPU_esperados,
                                    N_TOTAL_GDN_ENTRADA_E3);
}

/**
 * Controlador de preparo e sincronização únicos dos pesos imutáveis B por (camada, operador) (A4.1 / Onda 4C).
 * @llmdoc Sem dependência de HIP/XRT: encapsula a tabela de registros imutáveis por chave (camada, operador),
 *   checagem estrita do ponteiro de pesos e contadores de telemetria (preparos_B, sincronizacoes_B).
 *   Divergência de ponteiro ou geometria dispara ErroIntegracao, nunca recarga silenciosa.
 */
class ControladorBUnicoE3 {
  struct RegistroB {
    uint32_t camada = 0;
    uint32_t operador = 0;
    const void *ponteiro_pesos = nullptr;
    int canais_GPU = 0;
    int canais_NPU = 0;
    int k = 0;
    size_t bytes_B = 0;
  };

  bool habilitado_ = true;
  std::vector<RegistroB> registros_;
  size_t bytes_B_total_ = 0;
  uint64_t preparos_B_ = 0;
  uint64_t sincronizacoes_B_ = 0;

  const RegistroB *buscar_(uint32_t camada, uint32_t operador) const noexcept {
    for (const auto &r : registros_) {
      if (r.camada == camada && r.operador == operador) return &r;
    }
    return nullptr;
  }

public:
  /** Constrói o controlador indicando se o modo de montagem única está habilitado.
   * @param habilitado true para preparo/sync único; false para modo legado por bloco
   * @return ControladorBUnicoE3 instância limpa
   * @llmdoc Não toca dispositivos. */
  explicit ControladorBUnicoE3(bool habilitado = true) noexcept
      : habilitado_(habilitado) {}

  /** Indica se o modo B único (A4.1) está ativo. @return bool */
  bool habilitado() const noexcept { return habilitado_; }

  /** Indica se ao menos um banco de pesos imutáveis B já foi preparado e sincronizado. @return bool */
  bool esta_pronto() const noexcept { return !registros_.empty(); }

  /** Indica se o banco específico (camada, operador) já está pronto. @return bool */
  bool esta_pronto(uint32_t camada, uint32_t operador) const noexcept { return buscar_(camada, operador) != nullptr; }

  /** Ponteiro de pesos registrado na preparação única (camada 0, entrada por padrão). @return const void* */
  const void *ponteiro_montado(uint32_t camada = 0, uint32_t operador = 0) const noexcept {
    const auto *r = buscar_(camada, operador);
    return r ? r->ponteiro_pesos : nullptr;
  }

  /** Quantidade de bancos B distintos montados na sessão. @return size_t */
  size_t quantidade_entradas() const noexcept { return registros_.size(); }

  /** Quantidade de execuções do preparo de B desde a abertura da sessão. @return uint64_t */
  uint64_t preparos_B() const noexcept { return preparos_B_; }

  /** Quantidade de sincronizações TO_DEVICE de B desde a abertura da sessão. @return uint64_t */
  uint64_t sincronizacoes_B() const noexcept { return sincronizacoes_B_; }

  /** Soma dos bytes de todos os buffers B empacotados registrados. @return size_t */
  size_t bytes_B() const noexcept { return bytes_B_total_; }

  /**
   * Registra a execução única de preparo e sincronização de B para a chave (camada, operador).
   * @param camada índice da camada (0..CAMADAS-1)
   * @param operador 0 = DENSA_ENTRADA, 1 = DENSA_SAIDA
   * @param ponteiro_pesos endereço do banco de pesos INT8 imutável
   * @param canais_GPU início da faixa NPU
   * @param canais_NPU largura útil da faixa NPU
   * @param k largura de redução K
   * @param bytes_B tamanho em bytes do buffer B sincronizado
   * @param emitir_telemetria se true, emite linha `serve NPU_E3 preparo_B=montagem_unica`
   * @param saida fluxo de saída para telemetria (padrão stderr)
   * @return void
   * @throws ErroIntegracao ponteiro nulo ou chamada duplicada em modo único com ponteiro/geometria divergente
   */
  void registrar_montagem_unica(uint32_t camada, uint32_t operador, const void *ponteiro_pesos,
                                int canais_GPU, int canais_NPU, int k, size_t bytes_B,
                                bool emitir_telemetria = true, std::FILE *saida = stderr) {
    if (!ponteiro_pesos || !bytes_B) {
      throw ErroIntegracao("preparo único de B E3 exige ponteiro de pesos e tamanho válidos");
    }
    if (buscar_(camada, operador) != nullptr) {
      verificar_bloco(camada, operador, ponteiro_pesos, canais_GPU, canais_NPU, k);
      return;
    }
    registros_.push_back({camada, operador, ponteiro_pesos, canais_GPU, canais_NPU, k, bytes_B});
    bytes_B_total_ += bytes_B;
    ++preparos_B_;
    ++sincronizacoes_B_;
    if (emitir_telemetria && saida) {
      std::fprintf(saida, "serve NPU_E3 preparo_B=montagem_unica camada=%u operador=%u bytes=%zu\n",
                   camada, operador, bytes_B);
      std::fflush(saida);
    }
  }

  /**
   * Sobrecarga compatível para camada 0, entrada GDN (A4.1).
   * @param ponteiro_pesos endereço do banco de pesos INT8 da camada 0
   * @param canais_GPU início da faixa NPU
   * @param canais_NPU largura útil da faixa NPU
   * @param k largura de redução K
   * @param bytes_B tamanho em bytes do buffer B sincronizado
   * @param emitir_telemetria se true, emite a linha `serve NPU_E3 preparo_B=montagem_unica`
   * @param saida fluxo de saída para a linha de telemetria (padrão stderr)
   * @return void
   */
  void registrar_montagem_unica(const void *ponteiro_pesos, int canais_GPU, int canais_NPU, int k,
                                size_t bytes_B, bool emitir_telemetria = true,
                                std::FILE *saida = stderr) {
    registrar_montagem_unica(0u, 0u, ponteiro_pesos, canais_GPU, canais_NPU, k, bytes_B, emitir_telemetria, saida);
  }

  /**
   * Registra preparo/sync de B no modo legado por bloco (prefill_NPU_B_unico=nao).
   * @param bytes_B tamanho em bytes do buffer B sincronizado
   * @return void
   * @llmdoc Usado exclusivamente no modo de bisseção/fallback legado.
   */
  void registrar_bloco_legado(size_t bytes_B) noexcept {
    bytes_B_total_ += bytes_B;
    ++preparos_B_;
    ++sincronizacoes_B_;
  }

  /**
   * Decide se o bloco atual (camada, operador) deve executar preparo/sync de B e confere integridade do ponteiro.
   * @param camada índice da camada
   * @param operador 0 = DENSA_ENTRADA, 1 = DENSA_SAIDA
   * @param ponteiro_pesos ponteiro de pesos recebido neste bloco
   * @param canais_GPU início da faixa NPU neste bloco
   * @param canais_NPU largura útil da faixa NPU neste bloco
   * @param k largura de redução K neste bloco
   * @return bool true quando o bloco precisa preparar/sincronizar B; false quando B já está pronto e validado
   * @throws ErroIntegracao quando o ponteiro ou geometria diverge do registrado na montagem única
   */
  bool verificar_bloco(uint32_t camada, uint32_t operador, const void *ponteiro_pesos,
                       int canais_GPU, int canais_NPU, int k) const {
    if (!ponteiro_pesos) {
      throw ErroIntegracao("bloco E3 sem ponteiro de pesos B válido");
    }
    if (!habilitado_) return true;
    const auto *r = buscar_(camada, operador);
    if (!r) return true;
    if (ponteiro_pesos != r->ponteiro_pesos || canais_GPU != r->canais_GPU ||
        canais_NPU != r->canais_NPU || k != r->k) {
      throw ErroIntegracao("divergência de ponteiro ou geometria dos pesos imutáveis B na sessão E3 "
                           "(camada=" + std::to_string(camada) + " operador=" + std::to_string(operador) +
                           "; recarga silenciosa proibida)");
    }
    return false;
  }

  /** Sobrecarga compatível para camada 0, entrada GDN. */
  bool verificar_bloco(const void *ponteiro_pesos, int canais_GPU, int canais_NPU, int k) const {
    return verificar_bloco(0u, 0u, ponteiro_pesos, canais_GPU, canais_NPU, k);
  }

  /** Reseta o estado após fechamento completo da sessão. @return void */
  void reiniciar() noexcept {
    registros_.clear();
    bytes_B_total_ = 0;
    preparos_B_ = 0;
    sincronizacoes_B_ = 0;
  }
};

/**
 * Converte 16 bits BF16 em FP32 preservando subnormais, ±0, ±Inf e NaN bit a bit.
 * @param bits representação BF16
 * @return float valor FP32 exato
 * @llmdoc Portável entre host C++ (memcpy) e device HIP (__uint_as_float).
 */
__host__ __device__ inline float bf16_para_f32_exato(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
#if defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(u);
#else
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

/**
 * Desempacota 1 carga vetorizada de 16 bytes (4 palavras uint32 = 8 elementos BF16) em 8 FP32 (A4.3).
 * @param w0 primeiros 2 BF16 (elementos 0 e 1)
 * @param w1 próximos 2 BF16 (elementos 2 e 3)
 * @param w2 próximos 2 BF16 (elementos 4 e 5)
 * @param w3 últimos 2 BF16 (elementos 6 e 7)
 * @param saida vetor de 8 floats preenchido em ordem [0..7]
 * @return void
 * @llmdoc Paridade exata bit a bit com ler_C_sistema escalar em todos os valores BF16,
 *   incluindo subnormais, ±0, ±Inf e NaN.
 */
__host__ __device__ inline void desempacotar_C_u4_em_f32(uint32_t w0, uint32_t w1,
                                                         uint32_t w2, uint32_t w3,
                                                         float saida[8]) noexcept {
  saida[0] = bf16_para_f32_exato(static_cast<uint16_t>(w0 & 0xFFFFu));
  saida[1] = bf16_para_f32_exato(static_cast<uint16_t>(w0 >> 16));
  saida[2] = bf16_para_f32_exato(static_cast<uint16_t>(w1 & 0xFFFFu));
  saida[3] = bf16_para_f32_exato(static_cast<uint16_t>(w1 >> 16));
  saida[4] = bf16_para_f32_exato(static_cast<uint16_t>(w2 & 0xFFFFu));
  saida[5] = bf16_para_f32_exato(static_cast<uint16_t>(w2 >> 16));
  saida[6] = bf16_para_f32_exato(static_cast<uint16_t>(w3 & 0xFFFFu));
  saida[7] = bf16_para_f32_exato(static_cast<uint16_t>(w3 >> 16));
}

/**
 * Amostra diagnóstica de um passo de decode coletada fora do caminho quente (A4.4).
 * @llmdoc Registra tamanho do lote ativo (J2/J3/J4) e latência em ms em torno de blocos NPU.
 */
struct AmostraPassoDecodeE3 {
  uint32_t vagas_ativas = 0;
  double latencia_ms = 0.0;
  bool apos_bloco_NPU = false;
};

/**
 * Telemetria diagnóstica fora do caminho quente (prefill_NPU_diagnostico=sim|nao, A4.4).
 * @llmdoc Quando ativo_ == false (padrão de produção), nenhum relógio é consultado e nenhuma
 *   amostra é gravada. Quando ativo_ == true, acumula tempos de preparo_espera_lote, engram_espera,
 *   npu_start, npu_wait2, npu_join, contagem de retomadas D3→D0 (start > 2,0 ms) e janela de 20
 *   passos de decode anteriores e posteriores a cada bloco NPU.
 */
class DiagnosticoNPUE3 {
  static constexpr double LIMIAR_RETOMADA_D3_D0_MS = 2.0;
  static constexpr size_t JANELA_PASSOS_DECODE = 20;

  bool ativo_ = false;
  uint64_t blocos_medidos_ = 0;
  uint64_t retomadas_d3_d0_ = 0;
  double preparo_espera_lote_ms_soma_ = 0.0;
  double preparo_espera_lote_ms_max_ = 0.0;
  double npu_start_ms_soma_ = 0.0;
  double npu_start_ms_max_ = 0.0;
  double npu_wait2_ms_soma_ = 0.0;
  double npu_wait2_ms_max_ = 0.0;
  double npu_join_ms_soma_ = 0.0;
  double npu_join_ms_max_ = 0.0;
  double engram_espera_ms_soma_ = 0.0;
  double engram_espera_ms_max_ = 0.0;
  uint64_t engram_amostras_ = 0;

  std::array<AmostraPassoDecodeE3, JANELA_PASSOS_DECODE> antes_bloco_{};
  size_t cursor_antes_ = 0;
  size_t total_antes_ = 0;
  uint32_t restantes_apos_bloco_ = 0;
  double soma_decode_antes_ms_ = 0.0;
  uint64_t contagem_decode_antes_ = 0;
  double soma_decode_apos_ms_ = 0.0;
  uint64_t contagem_decode_apos_ = 0;

public:
  /** Constrói o diagnóstico (desligado por padrão). @param ativo true para coletar fora do caminho quente */
  explicit DiagnosticoNPUE3(bool ativo = false) noexcept : ativo_(ativo) {}

  /** Indica se o diagnóstico está ativo. @return bool */
  bool ativo() const noexcept { return ativo_; }

  /** Registra duração de preparo_espera_lote em ms. @param ms milissegundos medidos */
  void registrar_preparo_espera_lote_ms(double ms) noexcept {
    if (!ativo_) return;
    preparo_espera_lote_ms_soma_ += ms;
    if (ms > preparo_espera_lote_ms_max_) preparo_espera_lote_ms_max_ = ms;
  }

  /** Registra duração de start XRT em ms e contabiliza retomada D3→D0 quando > 2,0 ms. @param ms milissegundos */
  void registrar_start_ms(double ms) noexcept {
    if (!ativo_) return;
    npu_start_ms_soma_ += ms;
    if (ms > npu_start_ms_max_) npu_start_ms_max_ = ms;
    if (ms > LIMIAR_RETOMADA_D3_D0_MS) ++retomadas_d3_d0_;
    ++blocos_medidos_;
    // Captura o histórico dos até 20 passos anteriores e arma coleta dos 20 posteriores.
    const size_t n = std::min(total_antes_, JANELA_PASSOS_DECODE);
    for (size_t i = 0; i < n; ++i) {
      soma_decode_antes_ms_ += antes_bloco_[i].latencia_ms;
      ++contagem_decode_antes_;
    }
    total_antes_ = 0;
    cursor_antes_ = 0;
    restantes_apos_bloco_ = uint32_t(JANELA_PASSOS_DECODE);
  }

  /** Registra duração de wait2 XRT em ms. @param ms milissegundos */
  void registrar_wait2_ms(double ms) noexcept {
    if (!ativo_) return;
    npu_wait2_ms_soma_ += ms;
    if (ms > npu_wait2_ms_max_) npu_wait2_ms_max_ = ms;
  }

  /** Registra duração de espera/join do trabalhador em ms. @param ms milissegundos */
  void registrar_join_ms(double ms) noexcept {
    if (!ativo_) return;
    npu_join_ms_soma_ += ms;
    if (ms > npu_join_ms_max_) npu_join_ms_max_ = ms;
  }

  /** Registra espera de leitura Engram em ms. @param ms milissegundos */
  void registrar_engram_espera_ms(double ms) noexcept {
    if (!ativo_) return;
    engram_espera_ms_soma_ += ms;
    if (ms > engram_espera_ms_max_) engram_espera_ms_max_ = ms;
    ++engram_amostras_;
  }

  /** Registra um passo de decode (J2/J3/J4) para a janela de 20 passos antes/depois de bloco NPU.
   * @param vagas_ativas número de vagas ativas no passo (2, 3 ou 4)
   * @param latencia_ms latência medida do passo em milissegundos */
  void registrar_passo_decode(uint32_t vagas_ativas, double latencia_ms) noexcept {
    if (!ativo_) return;
    if (restantes_apos_bloco_ > 0) {
      soma_decode_apos_ms_ += latencia_ms;
      ++contagem_decode_apos_;
      --restantes_apos_bloco_;
    }
    antes_bloco_[cursor_antes_] = {vagas_ativas, latencia_ms, false};
    cursor_antes_ = (cursor_antes_ + 1) % JANELA_PASSOS_DECODE;
    ++total_antes_;
  }

  uint64_t blocos_medidos() const noexcept { return blocos_medidos_; }
  uint64_t retomadas_d3_d0() const noexcept { return retomadas_d3_d0_; }
  double preparo_espera_lote_ms_max() const noexcept { return preparo_espera_lote_ms_max_; }
  double npu_start_ms_max() const noexcept { return npu_start_ms_max_; }
  double npu_wait2_ms_max() const noexcept { return npu_wait2_ms_max_; }
  double npu_join_ms_max() const noexcept { return npu_join_ms_max_; }
  double engram_espera_ms_max() const noexcept { return engram_espera_ms_max_; }

  /** Emite resumo estruturado fora do caminho quente quando o diagnóstico está ativo.
   * @param sincronizacoes_B contador real de sincronizações de B da sessão
   * @param saida fluxo de destino (padrão stderr)
   * @return void */
  void emitir_resumo(uint64_t sincronizacoes_B, std::FILE *saida = stderr) const noexcept {
    if (!ativo_ || !saida) return;
    const double n = blocos_medidos_ ? double(blocos_medidos_) : 1.0;
    const double media_antes = contagem_decode_antes_ ? (soma_decode_antes_ms_ / double(contagem_decode_antes_)) : 0.0;
    const double media_apos = contagem_decode_apos_ ? (soma_decode_apos_ms_ / double(contagem_decode_apos_)) : 0.0;
    const double media_engram = engram_amostras_ ? (engram_espera_ms_soma_ / double(engram_amostras_)) : 0.0;
    std::fprintf(saida,
        "DIAGNOSTICO NPU_E3 blocos=%llu sincronizacoes_B=%llu retomadas_d3_d0=%llu "
        "preparo_espera_lote_med_ms=%.3f preparo_espera_lote_max_ms=%.3f "
        "npu_start_med_ms=%.3f npu_start_max_ms=%.3f "
        "npu_wait2_med_ms=%.3f npu_wait2_max_ms=%.3f "
        "npu_join_med_ms=%.3f npu_join_max_ms=%.3f "
        "engram_espera_med_ms=%.3f engram_espera_max_ms=%.3f "
        "decode_20_antes_med_ms=%.3f decode_20_apos_med_ms=%.3f\n",
        (unsigned long long)blocos_medidos_, (unsigned long long)sincronizacoes_B,
        (unsigned long long)retomadas_d3_d0_,
        preparo_espera_lote_ms_soma_ / n, preparo_espera_lote_ms_max_,
        npu_start_ms_soma_ / n, npu_start_ms_max_,
        npu_wait2_ms_soma_ / n, npu_wait2_ms_max_,
        npu_join_ms_soma_ / n, npu_join_ms_max_,
        media_engram, engram_espera_ms_max_,
        media_antes, media_apos);
    std::fflush(saida);
  }
};

}  // namespace cadeia_NPU_E3

#ifdef MK395_F4_HOST_DEVICE_DEFINIDO_LOCALMENTE
#undef __host__
#undef __device__
#undef MK395_F4_HOST_DEVICE_DEFINIDO_LOCALMENTE
#endif
