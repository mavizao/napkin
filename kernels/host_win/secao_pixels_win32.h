/**
 * VISAO-PREFILL: definição de ler_secao_pixels (secao_pixels.h) com a API do Windows.
 *
 * Responsabilidades:
 * - abrir a seção nomeada só para leitura (OpenFileMappingW), mapear a vista inteira (MapViewOfFile), conferir o
 *   tamanho da região (VirtualQuery), copiar a imagem e fechar a vista e o HANDLE pela guarda VistaSecaoPixels.
 *
 * @package megakernel.host_win
 * @llmdoc Incluído por mk395_host.cpp só na passada de host, como o memoria_processo.h: nada dos cabeçalhos do Windows
 *   entra no objeto de código da GPU. Só Windows. A definição não é inline: a DLL é uma unidade de tradução só
 *   (mk395_host.cpp), e a passada de dispositivo vê apenas a declaração.
 */
#pragma once
#if !defined(_WIN32)
#error "secao_pixels_win32.h: só Windows"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstring>
#include <stdexcept>
#include "secao_pixels.h"

namespace megakernel::host_win {

/** HANDLE da seção e vista mapeada, fechados no destrutor em qualquer saída (inclusive bad_alloc na cópia). */
class VistaSecaoPixels {
    HANDLE secao_=nullptr;
    void* vista_=nullptr;
public:
    VistaSecaoPixels()=default;
    VistaSecaoPixels(const VistaSecaoPixels&)=delete;
    VistaSecaoPixels& operator=(const VistaSecaoPixels&)=delete;
    /** @llmdoc Desmapeia a vista antes de fechar o HANDLE; sem lançar. */
    ~VistaSecaoPixels() {
        if(vista_) UnmapViewOfFile(vista_);
        if(secao_) CloseHandle(secao_);
    }
    /**
     * Abre a seção só para leitura e mapeia a vista inteira.
     * @param largo nome em UTF-16
     * @param nome nome em ASCII, para a mensagem de erro
     * @return void
     * @throws std::runtime_error seção ausente ou vista recusada (com o GetLastError)
     */
    void abrir(const std::wstring& largo,const std::string& nome) {
        secao_=OpenFileMappingW(FILE_MAP_READ,FALSE,largo.c_str());
        if(!secao_) throw std::runtime_error("seção de pixels ausente: "+nome+" (erro "+std::to_string(GetLastError())+")");
        vista_=MapViewOfFile(secao_,FILE_MAP_READ,0,0,0);
        if(!vista_)
            throw std::runtime_error("vista da seção de pixels recusada: "+nome+" (erro "+std::to_string(GetLastError())+")");
    }
    /** @return const char* início da vista */
    const char* dados() const noexcept { return static_cast<const char*>(vista_); }
};

/**
 * @copydoc ler_secao_pixels
 * @llmdoc O nome vem do protocolo em ASCII e vira UTF-16 caractere a caractere (nome fora de ASCII é recusado). A
 *   região mapeada é a da vista inteira; deslocamento + bytes acima dela é recusado antes da cópia. A vista e o HANDLE
 *   ficam numa guarda (VistaSecaoPixels) aberta antes de alocar o vetor, então nenhuma saída os deixa abertos.
 */
std::vector<uint16_t> ler_secao_pixels(const std::string& nome,uint64_t deslocamento,uint64_t bytes) {
    if(nome.empty() || bytes==0 || bytes%2) throw std::runtime_error("seção de pixels com nome vazio ou tamanho ímpar");
    std::wstring largo;
    for(const char c:nome) {
        if(static_cast<unsigned char>(c)>127) throw std::runtime_error("nome da seção de pixels fora de ASCII");
        largo.push_back(wchar_t(c));
    }
    VistaSecaoPixels vista;
    vista.abrir(largo,nome);
    MEMORY_BASIC_INFORMATION regiao{};
    const bool consultada=VirtualQuery(vista.dados(),&regiao,sizeof regiao)==sizeof regiao;
    if(!consultada || deslocamento>regiao.RegionSize || bytes>regiao.RegionSize-deslocamento)
        throw std::runtime_error("imagem fora da seção de pixels "+nome);
    std::vector<uint16_t> valores(size_t(bytes/2));
    std::memcpy(valores.data(),vista.dados()+deslocamento,size_t(bytes));
    return valores;
}

}  // namespace megakernel::host_win
