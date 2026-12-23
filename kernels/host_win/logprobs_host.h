/**
 * Log-probabilidades dos tokens mais prováveis de uma posição, calculadas no HOST a partir dos logits do alvo.
 *
 * Responsabilidades:
 * - normalizar os logits (log-softmax em `double`, sem temperatura nem cortes);
 * - escolher os `k` maiores, com desempate pelo menor ID, a mesma regra do argmax da cabeça;
 * - escrever o campo ` logprobs=<id>:<valor>,...` das respostas `argmax` do protocolo do lote.
 *
 * @package megakernel.host_win
 * @llmdoc C++ puro, sem HIP: só roda quando a requisição pede log-probabilidades (`logprobs=<k>` no `entrar`), sobre a
 *   cópia D2H dos logits que a cabeça do prefill já compara no argmax. Fora desse pedido nada aqui é chamado.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace megakernel::host_win {

/**
 * Monta o campo de log-probabilidades de uma resposta `argmax`.
 * @param logits logits F32 da posição, um por ID do vocabulário
 * @param vocabulario quantidade de logits
 * @param escolhido ID do token devolvido na resposta
 * @param k quantidade dos mais prováveis (>= 1)
 * @return std::string ` logprobs=<escolhido>:<lp>,<id1>:<lp1>,...,<idk>:<lpk>`: primeiro o token devolvido, depois os
 *   `k` mais prováveis em ordem decrescente (o devolvido se repete entre eles quando é um dos `k`)
 * @throws std::runtime_error escolhido fora do vocabulário, `k` fora de 1..vocabulario ou logit não finito
 * @llmdoc `%.9g` preserva os 24 bits significativos de um F32. A soma parte do maior logit para não estourar.
 */
inline std::string montar_campo_logprobs(const float* logits, size_t vocabulario, int32_t escolhido, uint32_t k) {
    if (!logits || escolhido < 0 || size_t(escolhido) >= vocabulario || k < 1u || k > vocabulario)
        throw std::runtime_error("logprobs request outside the contract");
    float maximo = logits[0];
    for (size_t i = 0; i < vocabulario; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("non-finite logits while computing logprobs");
        maximo = std::max(maximo, logits[i]);
    }
    double soma = 0.0;
    for (size_t i = 0; i < vocabulario; ++i) soma += std::exp(double(logits[i]) - double(maximo));
    const double normalizador = double(maximo) + std::log(soma);
    std::vector<int32_t> ids(vocabulario);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int32_t a, int32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    std::string campo = " logprobs=";
    const auto acrescentar = [&](int32_t id) {
        char texto[48];
        std::snprintf(texto, sizeof(texto), "%d:%.9g", id, double(logits[id]) - normalizador);
        campo += texto;
    };
    acrescentar(escolhido);
    for (uint32_t i = 0; i < k; ++i) {
        campo += ',';
        acrescentar(ids[i]);
    }
    return campo;
}

}  // namespace megakernel::host_win
