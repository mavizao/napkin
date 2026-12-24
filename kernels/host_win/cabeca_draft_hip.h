/**
 * Leitura do mapa de IDs da cabeça podada dos drafts.
 *
 * Responsabilidades: ler o mapa com o tamanho que as cópias para a GPU usam e recusar ID fora da cabeça ou fora de ordem.
 *
 * @package megakernel.host_win
 * @llmdoc Só HOST: não aloca nem lança nada na GPU.
 */
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../native/gfx1151/dimensoes_modelo.h"

namespace megakernel::host_win {

/**
 * Lê um arquivo pequeno de preparo, recusando tamanho inválido/truncamento.
 * @param caminho arquivo existente
 * @param limite máximo de bytes aceito
 * @return bytes integrais do arquivo
 * @throws std::runtime_error leitura/tamanho inválido
 * @llmdoc O limite é o tamanho do banco que vai receber o mapa: arquivo maior estouraria a cópia.
 */
inline std::vector<uint8_t> ler_arquivo_cabeca(const std::filesystem::path& caminho,uint64_t limite) {
    std::ifstream arquivo(caminho,std::ios::binary|std::ios::ate);
    if(!arquivo) throw std::runtime_error("draft head: file missing or unreadable");
    const auto tamanho=arquivo.tellg();
    if(tamanho<=0 || uint64_t(tamanho)>limite)
        throw std::runtime_error("draft head: invalid file size");
    std::vector<uint8_t> dados(static_cast<size_t>(tamanho));
    arquivo.seekg(0);
    arquivo.read(reinterpret_cast<char*>(dados.data()),std::streamsize(dados.size()));
    if(!arquivo || arquivo.gcount()!=std::streamsize(dados.size()))
        throw std::runtime_error("draft head: truncated read");
    return dados;
}

/**
 * Lê o mapa de IDs da cabeça draft.
 * @param caminho_ids mapa I32LE[capacidade]
 * @param capacidade linhas da seleção dos drafts unidos, as do banco do mapa que o chamador reservou
 * @return std::vector<int32_t> IDs crescentes, prontos para a cópia
 * @throws std::runtime_error arquivo ausente ou ilegível, mapa de tamanho diferente de capacidade × 4 (estouro nas
 *   cópias), ID além das linhas físicas da cabeça ou mapa fora de ordem
 * @llmdoc O tamanho do mapa tem de ser capacidade × 4 porque as cópias para a GPU leem exatamente esse número de bytes
 *   do vetor (maior estoura o banco, menor estoura o vetor). ID a partir de dimensoes_modelo::VOCABULARIO apontaria
 *   linha fora do banco de pesos da cabeça. A ordem crescente sem repetição é a do desempate pelo menor ID.
 */
inline std::vector<int32_t> carregar_selecao_cabeca_draft(const std::filesystem::path& caminho_ids,uint64_t capacidade) {
    const auto dados=ler_arquivo_cabeca(caminho_ids,capacidade*4);
    if(dados.size()!=capacidade*4)
        throw std::runtime_error("draft head: map with "+std::to_string(dados.size())+" bytes; the copies read "+
                                 std::to_string(capacidade*4)+" (estouro)");
    std::vector<int32_t> ids;
    ids.reserve(capacidade);
    for(size_t indice=0;indice<dados.size();indice+=4) {
        const uint32_t identificador=uint32_t(dados[indice]) | (uint32_t(dados[indice+1])<<8) |
            (uint32_t(dados[indice+2])<<16) | (uint32_t(dados[indice+3])<<24);
        if(identificador>=uint32_t(dimensoes_modelo::VOCABULARIO))
            throw std::runtime_error("draft head: ID beyond the physical rows of the head");
        if(!ids.empty() && identificador<=uint32_t(ids.back()))
            throw std::runtime_error("draft head: repeated or out-of-order ID");
        ids.push_back(int32_t(identificador));
    }
    return ids;
}
}  // namespace megakernel::host_win
