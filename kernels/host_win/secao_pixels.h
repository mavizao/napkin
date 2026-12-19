/**
 * VISAO-PREFILL: leitura dos pixels de uma imagem numa seção nomeada de memória do Windows (fonte `pixels` da linha
 * `imagem`), declarada sem os cabeçalhos do Windows.
 *
 * Responsabilidades:
 * - declarar ler_secao_pixels, visível nas duas passadas da DLL (host e dispositivo) e no protocolo do lote;
 * - a definição, com OpenFileMappingW e MapViewOfFile, fica em secao_pixels_win32.h, incluído só na passada de host.
 *
 * @package megakernel.host_win
 * @llmdoc Contrato da frente V2 (servidor HTTP): o servidor cria `Local\mk395-visao-<pid>-<n>` sobre o arquivo de
 *   paginação, escreve os `pixel_values` BF16 little-endian [4·h·w][1536] de cada imagem num deslocamento múltiplo de
 *   64 e mantém o HANDLE aberto até o fim da requisição. O residente abre pelo nome, copia antes de responder à linha
 *   `imagem` e fecha a vista e o HANDLE dele.
 */
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace megakernel::host_win {

/**
 * Copia os pixels BF16 de uma imagem de uma seção nomeada de memória do Windows.
 * @param nome nome da seção (ASCII, como o servidor manda na linha `imagem`)
 * @param deslocamento início da imagem na seção, em bytes
 * @param bytes tamanho da imagem, em bytes (par)
 * @return std::vector<uint16_t> os bytes / 2 valores BF16, na ordem da seção
 * @throws std::runtime_error seção ausente, vista recusada, região fora da seção ou tamanho ímpar
 * @llmdoc Abre só para leitura e fecha tudo antes de voltar; nenhuma referência à seção fica depois da chamada.
 */
std::vector<uint16_t> ler_secao_pixels(const std::string& nome,uint64_t deslocamento,uint64_t bytes);

}  // namespace megakernel::host_win
