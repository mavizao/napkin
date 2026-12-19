/**
 * Leitura dos metadados e dos binários E3 produzidos pelo montador Python.
 * Responsabilidades: ler os metadados, conferir a forma e ler os binários pelo
 * caminho antes de criar recursos XRT; conservar os bytes lidos para o carregamento.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Windows nativo. Protocolo v1 preservado; v2 traz a declaração dos três
 *   únicos argumentos HOST feita pelo gerador. Os SHA-256 e o campo `fontes` dos
 *   metadados ficam só como registro. Não cria dispositivo, não compila e não
 *   constitui validação numérica da aritmética ou parser universal de instruções.
 */
#pragma once
#ifndef _WIN32
#error "Metadados E3 requerem Windows nativo"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "cadeia_e3.hip.h"
#include <windows.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

namespace cadeia_NPU_E3 {

/** Bytes e descrição do artefato, ainda sem recursos de dispositivo.
 * @llmdoc Vetores são os mesmos usados depois para construir XRT/instruções, sem
 *   reabrir os arquivos. A forma é a declarada nos metadados e é ela que dimensiona os
 *   BOs da instância (montador_moe_e3.hip.h); `fontes` é guardado como registro. */
struct ArtefatoE3 {
  Forma forma;
  std::string fontes;
  std::vector<uint8_t> binario, instrucoes;
};

/** Lê um arquivo inteiro.
 * @param caminho origem
 * @return bytes
 * @throws std::runtime_error arquivo ausente, vazio ou ilegível
 * @llmdoc Somente I/O, sem executar o conteúdo nem comparar o tamanho com valor declarado. */
inline std::vector<uint8_t> ler_arquivo_E3(const std::filesystem::path &caminho) {
  std::ifstream arquivo(caminho, std::ios::binary | std::ios::ate);
  if (!arquivo) throw std::runtime_error("não abriu " + caminho.string());
  const auto tamanho = arquivo.tellg();
  if (tamanho <= 0) throw std::runtime_error("arquivo vazio ou ilegível: " + caminho.string());
  std::vector<uint8_t> bytes(static_cast<size_t>(tamanho));
  arquivo.seekg(0);
  if (!arquivo.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
    throw std::runtime_error("leitura incompleta: " + caminho.string());
  return bytes;
}

/** Confere palavra fixa do protocolo de metadados.
 * @param entrada fluxo do arquivo
 * @param esperada palavra esperada
 * @return void
 * @throws std::runtime_error token ausente ou diferente
 * @llmdoc Não ignora campos desconhecidos nem aceita protocolo parcial. */
inline void exigir_campo_E3(std::istream &entrada, const char *esperada) {
  std::string recebida;
  if (!(entrada >> recebida) || recebida != esperada)
    throw std::runtime_error(std::string("campo E3 inválido: esperado ") + esperada);
}

/** Carrega os metadados e os binários de uma forma.
 * @param caminho arquivo .e3 criado pelo montador Python
 * @return artefato com os bytes lidos, sem criar dispositivo
 * @throws std::exception metadados que o parser não lê (campo fora de ordem, número ilegível, passos_L2 malformado,
 *   sufixo desconhecido), forma declarada fisicamente impossível (validar_forma, ou fatia de K diferente de 128, que o
 *   leiaute do host de cadeia_e3.hip.h não grava) ou binário ausente, vazio ou ilegível
 * @llmdoc Os binários são lidos inteiros pelo caminho que os metadados declaram. A forma do artefato é a declarada e
 *   não é comparada com a forma que a sessão pediu. Ficam só como registro, sem conferência: a versão, o modo, o
 *   campo `fontes` (guardado em ArtefatoE3::fontes), os tamanhos e os SHA-256 declarados do xclbin, das
 *   instruções e do IR do HOST, e a declaração de usos HOST da v2. O IR declarado não é lido. Não tenta descobrir
 *   constantes de dimensão pelo nome de arquivo.
 */
inline ArtefatoE3 carregar_artefato_E3(const std::filesystem::path &caminho) {
  std::ifstream entrada(caminho);
  if (!entrada) throw std::runtime_error("não abriu metadados: " + caminho.string());
  ArtefatoE3 artefato{};
  int versao = 0, fatia_K = 0;
  std::string modo, passos_L2, binario, instrucoes, SHA_binario, SHA_instrucoes;
  size_t bytes_binario = 0, bytes_instrucoes = 0, bytes_IR_HOST = 0;
  std::string contrato_HOST, IR_HOST, SHA_IR_HOST;
  exigir_campo_E3(entrada, "E3PROGRAMA"); entrada >> versao;
  exigir_campo_E3(entrada, "modo"); entrada >> std::quoted(modo);
  exigir_campo_E3(entrada, "forma");
  entrada >> artefato.forma.linhas >> artefato.forma.reducao >> artefato.forma.colunas
          >> artefato.forma.linhas_C >> artefato.forma.linhas_A >> fatia_K
          >> artefato.forma.colunas_unidade >> std::quoted(passos_L2);
  exigir_campo_E3(entrada, "fontes"); entrada >> artefato.fontes;
  exigir_campo_E3(entrada, "xclbin"); entrada >> std::quoted(binario) >> bytes_binario >> SHA_binario;
  exigir_campo_E3(entrada, "instrucoes"); entrada >> std::quoted(instrucoes) >> bytes_instrucoes >> SHA_instrucoes;
  if (versao == 2) {
    int quantidade_HOST = 0, primeiro_HOST = -1, segundo_HOST = -1, terceiro_HOST = -1;
    exigir_campo_E3(entrada, "usos_HOST");
    entrada >> std::quoted(contrato_HOST) >> quantidade_HOST >> primeiro_HOST >> segundo_HOST >> terceiro_HOST;
    exigir_campo_E3(entrada, "IR_HOST"); entrada >> std::quoted(IR_HOST) >> bytes_IR_HOST >> SHA_IR_HOST;
  }
  exigir_campo_E3(entrada, "fim");
  if (!entrada) throw std::runtime_error("metadados E3 ilegíveis: " + caminho.string());
  entrada >> std::ws;
  if (!entrada.eof()) throw std::runtime_error("metadados E3 contêm sufixo não reconhecido");
  if (passos_L2 == "r") artefato.forma.passos_L2 = 0;
  else if (!passos_L2.empty() && passos_L2.find_first_not_of("0123456789") == std::string::npos && passos_L2.size() <= 4)
    artefato.forma.passos_L2 = std::stoi(passos_L2);
  else throw std::invalid_argument("passos_L2 dos metadados E3 inválido");
  validar_forma(artefato.forma);
  if (fatia_K != 128)  // indice_A/indice_B (cadeia_e3.hip.h) gravam A e B em passos de K = 128
    throw std::invalid_argument("forma E3 fisicamente impossível: fatia de K " + std::to_string(fatia_K) +
                                " e o leiaute do host só grava passos de 128");
  artefato.binario = ler_arquivo_E3(std::filesystem::u8path(binario));
  artefato.instrucoes = ler_arquivo_E3(std::filesystem::u8path(instrucoes));
  return artefato;
}
} // namespace cadeia_NPU_E3
