/**
 * Página da QSA e a linha `passo` do protocolo do lote (sem HIP).
 *
 * @package megakernel.host_win
 * @llmdoc A tabela de páginas da QSA é do pool compartilhado (pool_paginas_qsa_hip.h).
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

constexpr int32_t QSA_TOKENS_PAGINA = 16;

/** Token e posição de uma linha `passo`. */
struct PedidoPasso { int32_t token=0, posicao=0; };

/**
 * Interpreta os argumentos de uma linha `passo`.
 *
 * @param argumentos `<token> <posicao>`
 * @return PedidoPasso pedido lido
 * @throws std::runtime_error: argumentos fora do protocolo
 */
inline PedidoPasso ler_pedido(const std::string& argumentos) {
    long long token=-1,posicao=-1; char resto=0;
    if(std::sscanf(argumentos.c_str(),"%lld %lld %c",&token,&posicao,&resto)!=2 || token<0 || posicao<0 ||
       token>INT32_MAX || posicao>INT32_MAX)
        throw std::runtime_error("line outside the serve protocol: passo "+argumentos);
    return {int32_t(token),int32_t(posicao)};
}
