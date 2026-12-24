/**
 * Agrupamento GPU estável de rotas MoE sem limite de máscara de 64 tokens.
 *
 * Responsabilidades: contar por ladrilho, construir CSR, dispersar coeficientes
 * e emitir faixas; conservar a ordem inteira token/especialista da referência;
 * prefixar e emitir as faixas num único lançamento paralelo; no executor de prefill M8B, emitir as faixas por
 * segmento de tokens, com o bit pequeno decidido pela contagem do especialista no segmento.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Kernels em sequência no mesmo stream, sem espera entre CTAs. Atômicos
 *   operam somente sobre inteiros (histograma, máscaras e código de erro).
 */
#pragma once
#include <hip/hip_runtime.h>
#include "interface.h"
#include "../dimensoes_modelo.h"

namespace moe_grande {
enum Erro : uint32_t { ID_INVALIDO = 1, ID_REPETIDO = 2, PESO_INVALIDO = 4, CAPACIDADE_INVALIDA = 8 };

/**
 * Conta as rotas de 128 tokens, incluindo o compartilhado.
 * @param e entradas top-k já completas
 * @param a agrupamento com erro inicialmente zero
 * @return void
 * @throws Nenhuma; kernel sinaliza erros no latch inteiro existente.
 * @llmdoc Cada bloco grava uma linha completa do histograma, inclusive zeros.
 *   IDs/pesos inválidos são sinalizados, nunca substituídos por especialista zero.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void contar_rotas(Entrada e, Agrupamento a) {
    __shared__ uint32_t contagens[ESPECIALISTAS];
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO) contagens[i] = 0;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    if(token < e.tokens) {
        uint32_t erro = 0;
        for(uint32_t k = 0; k < ESCOLHAS; ++k) {
            const int32_t especialista = e.indices[size_t(token) * ESCOLHAS + k];
            const float peso = e.pesos[size_t(token) * ESCOLHAS + k];
            if(especialista < 0 || especialista >= int32_t(ROTEADOS)) erro |= ID_INVALIDO;
            if(!isfinite(peso) || peso < 0.f) erro |= PESO_INVALIDO;
            for(uint32_t j = 0; j < k; ++j)
                if(especialista == e.indices[size_t(token) * ESCOLHAS + j]) erro |= ID_REPETIDO;
        }
        const float compartilhado = e.compartilhado[token];
        if(!isfinite(compartilhado) || compartilhado < 0.f || compartilhado > 1.f) erro |= PESO_INVALIDO;
        if(erro) atomicOr(a.erro, erro);
        else {
            for(uint32_t k = 0; k < ESCOLHAS; ++k)
                atomicAdd(&contagens[e.indices[size_t(token) * ESCOLHAS + k]], 1u);
            atomicAdd(&contagens[ROTEADOS], 1u);
        }
    }
    __syncthreads();
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO)
        a.contagens[size_t(blockIdx.x) * ESPECIALISTAS + i] = contagens[i];
}

/** Threads da CTA única de prefixar_grupos_preparar_faixas: uma por especialista, em ondas inteiras. */
constexpr uint32_t TAMANHO_BLOCO_FAIXAS = (ESPECIALISTAS + 31) / 32 * 32;
/** Ondas wave32 dessa CTA. */
constexpr uint32_t ONDAS_BLOCO_FAIXAS = TAMANHO_BLOCO_FAIXAS / 32;
static_assert(ONDAS_BLOCO_FAIXAS <= 32, "per-wave totals fit in a single scan wave");

/**
 * Varredura inclusiva inteira de dois valores dentro da onda wave32.
 * @param valores par (quantidade, faixas) da lane; recebe a soma inclusiva das lanes 0..lane
 * @param lane via de 0 a 31
 * @return void
 * @throws Nenhuma; somente inteiros sem sinal e trocas entre vias.
 * @llmdoc Adição uint32_t é associativa (inclusive módulo 2^32), logo o resultado
 *   é exatamente o da soma serial em ordem crescente de via. Todas as 32 vias
 *   participam de cada __shfl_up; a via abaixo de d só não acumula.
 */
__device__ __forceinline__ void varrer_onda_faixas(uint32_t (&valores)[2], uint32_t lane) {
    #pragma unroll
    for(uint32_t d = 1; d < 32; d <<= 1) {
        const uint32_t quantidade = __shfl_up(valores[0], d, 32);
        const uint32_t faixas = __shfl_up(valores[1], d, 32);
        if(lane >= d) { valores[0] += quantidade; valores[1] += faixas; }
    }
}

/**
 * Prefixa ladrilhos e especialistas e emite as faixas num único lançamento.
 * @param e quantidade de tokens
 * @param a histogramas completos de contar_rotas, saídas e capacidade contratada
 * @return void
 * @throws Nenhuma; capacidade inconsistente vira CAPACIDADE_INVALIDA no latch inteiro.
 * @llmdoc Uma CTA de TAMANHO_BLOCO_FAIXAS threads, thread t = especialista t. Cada
 *   thread percorre as contagens dos ladrilhos do seu especialista (prefixo exclusivo
 *   por ladrilho em a.prefixos e total), depois a CTA calcula os prefixos exclusivos da
 *   quantidade (deslocamentos) e da quantidade de faixas, ceil(q/64), de cada
 *   especialista: varredura por onda, totais das ondas na LDS e varredura deles pela
 *   onda 0. Cada especialista grava as suas faixas a partir do seu índice, em ordem
 *   crescente de especialista (o compartilhado 512 por último), cortadas em
 *   TOKENS_POR_FAIXA, com o bit pequeno quando o especialista tem até 8 tokens. Tudo é
 *   inteiro: o resultado não depende da ordem das threads. No ramo de erro: deslocamentos[e]
 *   só se o índice da primeira faixa de e não passa da capacidade, faixa só com índice
 *   abaixo dela, e sem deslocamentos[513] nem numero_faixas quando a soma das faixas a
 *   excede; o teste base == 11M e a publicação final ficam com a thread 0. O latch é
 *   lido uma vez por todas as threads antes de qualquer barreira e nenhuma thread o
 *   escreve antes da última barreira: o retorno antecipado é uniforme na CTA.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_FAIXAS) void prefixar_grupos_preparar_faixas(Entrada e, Agrupamento a) {
    if(*a.erro) return;
    __shared__ uint32_t somas_ondas[2][ONDAS_BLOCO_FAIXAS];
    const uint32_t especialista = threadIdx.x, onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t quantidade = 0;
    if(especialista < ESPECIALISTAS) {
        const uint32_t grupos = (e.tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
        for(uint32_t grupo = 0; grupo < grupos; ++grupo) {
            const size_t indice = size_t(grupo) * ESPECIALISTAS + especialista;
            a.prefixos[indice] = quantidade;
            quantidade += a.contagens[indice];
        }
        a.totais[especialista] = quantidade;
    }
    const uint32_t faixas = quantidade / TOKENS_POR_FAIXA + (quantidade % TOKENS_POR_FAIXA != 0u);
    uint32_t inclusivos[2] = {quantidade, faixas};
    varrer_onda_faixas(inclusivos, lane);
    if(lane == 31) { somas_ondas[0][onda] = inclusivos[0]; somas_ondas[1][onda] = inclusivos[1]; }
    __syncthreads();
    if(onda == 0) {
        uint32_t totais_ondas[2] = {lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[0][lane] : 0u,
                                    lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[1][lane] : 0u};
        varrer_onda_faixas(totais_ondas, lane);
        if(lane < ONDAS_BLOCO_FAIXAS) { somas_ondas[0][lane] = totais_ondas[0]; somas_ondas[1][lane] = totais_ondas[1]; }
    }
    __syncthreads();
    const uint32_t base = (onda ? somas_ondas[0][onda - 1] : 0u) + inclusivos[0] - quantidade;
    const uint32_t numero = (onda ? somas_ondas[1][onda - 1] : 0u) + inclusivos[1] - faixas;
    const uint32_t base_total = somas_ondas[0][ONDAS_BLOCO_FAIXAS - 1];
    const uint32_t faixas_total = somas_ondas[1][ONDAS_BLOCO_FAIXAS - 1];
    if(especialista < ESPECIALISTAS) {
        if(numero <= a.capacidade_faixas) a.deslocamentos[especialista] = base;
        for(uint32_t j = 0; j < faixas; ++j) {
            const uint32_t indice = numero + j;
            if(indice >= a.capacidade_faixas) break;
            const uint32_t inicio = j * TOKENS_POR_FAIXA, restante = quantidade - inicio;
            a.faixas[indice] = {especialista, base + inicio,
                restante < TOKENS_POR_FAIXA ? restante : TOKENS_POR_FAIXA, quantidade <= 8 ? 1u : 0u};
        }
    }
    if(threadIdx.x) return;
    if(faixas_total > a.capacidade_faixas) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    a.deslocamentos[ESPECIALISTAS] = base_total;
    if(base_total != e.tokens * PARCELAS) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    *a.numero_faixas = faixas_total;
}

/** Maior contagem de faixa pequena: o "quantidade <= 8" de prefixar_grupos_preparar_faixas, aplicado aqui ao segmento. */
constexpr uint32_t TOKENS_FAIXA_PEQUENA = 8;

/**
 * Conta ou grava as faixas de um especialista com o bit pequeno decidido por segmento de tokens.
 * @tparam GRAVAR falso só conta; verdadeiro grava as faixas a partir de numero (até a capacidade)
 * @param a contagens por ladrilho de 128 tokens (contar_rotas), lista de faixas e capacidade
 * @param especialista especialista desta thread, de 0 a 512
 * @param grupos ladrilhos de 128 tokens do bloco
 * @param gruposSegmento ladrilhos de cada segmento (tokensSegmento/128), não nulo
 * @param base primeira linha compacta do especialista (deslocamentos[especialista]); só lida com GRAVAR
 * @param numero índice da primeira faixa do especialista; só lido com GRAVAR
 * @return quantidade de faixas do especialista (a mesma nas duas instâncias)
 * @throws Nenhuma; só inteiros.
 * @llmdoc As linhas compactas do especialista seguem a ordem dos tokens (dispersar_rotas: prefixo por ladrilho e
 *   posição dentro dele), e o segmento é múltiplo de 128 tokens: as linhas de cada segmento são contíguas e vêm em
 *   ordem de segmento. Segmento com quantidade q entre 1 e TOKENS_FAIXA_PEQUENA vira uma faixa pequena de q linhas
 *   (o bloco daquele segmento sozinho teria o especialista inteiro com q tokens, pequeno = 1); segmento com mais
 *   entra numa corrida larga, cortada em faixas de TOKENS_POR_FAIXA como em prefixar_grupos_preparar_faixas,
 *   com pequeno = 0.
 *   Segmentos largos seguidos do mesmo especialista ficam na mesma corrida (faixas que cruzam a fronteira entre
 *   segmentos: a via larga não depende da composição da faixa, medido no ensaio focal M4096 e no M8B de 25/11/2026);
 *   a corrida fecha antes de uma faixa pequena e no fim, e segmento vazio não a fecha (as linhas dos vizinhos seguem
 *   contíguas). Faixas de índice a partir da capacidade não são gravadas, como em prefixar_grupos_preparar_faixas.
 */
template <bool GRAVAR>
__device__ __forceinline__ uint32_t percorrer_faixas_segmentos(const Agrupamento& a, uint32_t especialista,
    uint32_t grupos, uint32_t gruposSegmento, uint32_t base, uint32_t numero) {
    uint32_t faixas = 0, consumidas = 0, corrida = 0;
    const auto gravar = [&](uint32_t primeira, uint32_t quantidade, uint32_t pequeno) {
        if constexpr (GRAVAR) {
            const uint32_t indice = numero + faixas;
            if(indice < a.capacidade_faixas) a.faixas[indice] = {especialista, primeira, quantidade, pequeno};
        }
        ++faixas;
    };
    const auto fechar_corrida = [&]() {
        for(uint32_t inicio = 0; inicio < corrida; inicio += TOKENS_POR_FAIXA) {
            const uint32_t restante = corrida - inicio;
            gravar(base + consumidas - corrida + inicio, restante < TOKENS_POR_FAIXA ? restante : TOKENS_POR_FAIXA, 0u);
        }
        corrida = 0;
    };
    for(uint32_t inicio = 0; inicio < grupos; inicio += gruposSegmento) {
        const uint32_t fim = inicio + gruposSegmento < grupos ? inicio + gruposSegmento : grupos;
        uint32_t quantidade = 0;
        for(uint32_t grupo = inicio; grupo < fim; ++grupo)
            quantidade += a.contagens[size_t(grupo) * ESPECIALISTAS + especialista];
        if(!quantidade) continue;
        if(quantidade > TOKENS_FAIXA_PEQUENA) {
            corrida += quantidade;
            consumidas += quantidade;
            continue;
        }
        fechar_corrida();
        gravar(base + consumidas, quantidade, 1u);
        consumidas += quantidade;
    }
    fechar_corrida();
    return faixas;
}

/**
 * Prefixa ladrilhos e especialistas e emite as faixas por segmento de tokens num único lançamento.
 * @param e quantidade de tokens
 * @param a histogramas completos de contar_rotas, saídas e capacidade (capacidade_faixas_segmentos)
 * @param gruposSegmento ladrilhos de 128 tokens por segmento (16 para segmentos de 2048), não nulo
 * @return void
 * @throws Nenhuma; segmento nulo ou capacidade insuficiente vira CAPACIDADE_INVALIDA no latch inteiro.
 * @llmdoc Mesmo texto de prefixar_grupos_preparar_faixas (CTA única, thread t = especialista t, prefixos por
 *   ladrilho, totais, deslocamentos e as duas varreduras de onda), com a contagem e a gravação das faixas de cada
 *   especialista feitas por percorrer_faixas_segmentos. prefixos, totais e deslocamentos saem idênticos aos da
 *   versão de produção (só dependem das contagens); as faixas mudam só no corte e no bit pequeno, decididos por
 *   segmento, e continuam em ordem crescente de especialista (o compartilhado por último), o que preserva a
 *   indução de progresso da espera da vez na redução (a parcela anterior de um token é de especialista de ID menor,
 *   logo de faixa de índice menor). Ramo de erro como na versão de produção; o teste do segmento nulo é uniforme
 *   (argumento do kernel) e vem antes de qualquer barreira. Texto do modo 1 da candidata
 *   MOE-M4096-BITS-IGUAIS-20261125, sem o argumento do modo 2.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_FAIXAS) void prefixar_grupos_preparar_faixas_segmentos(Entrada e,
    Agrupamento a, uint32_t gruposSegmento) {
    if(*a.erro) return;
    if(!gruposSegmento) {
        if(!threadIdx.x) atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    __shared__ uint32_t somas_ondas[2][ONDAS_BLOCO_FAIXAS];
    const uint32_t especialista = threadIdx.x, onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t grupos = (e.tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
    uint32_t quantidade = 0, faixas = 0;
    if(especialista < ESPECIALISTAS) {
        for(uint32_t grupo = 0; grupo < grupos; ++grupo) {
            const size_t indice = size_t(grupo) * ESPECIALISTAS + especialista;
            a.prefixos[indice] = quantidade;
            quantidade += a.contagens[indice];
        }
        a.totais[especialista] = quantidade;
        faixas = percorrer_faixas_segmentos<false>(a, especialista, grupos, gruposSegmento, 0u, 0u);
    }
    uint32_t inclusivos[2] = {quantidade, faixas};
    varrer_onda_faixas(inclusivos, lane);
    if(lane == 31) { somas_ondas[0][onda] = inclusivos[0]; somas_ondas[1][onda] = inclusivos[1]; }
    __syncthreads();
    if(onda == 0) {
        uint32_t totais_ondas[2] = {lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[0][lane] : 0u,
                                    lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[1][lane] : 0u};
        varrer_onda_faixas(totais_ondas, lane);
        if(lane < ONDAS_BLOCO_FAIXAS) { somas_ondas[0][lane] = totais_ondas[0]; somas_ondas[1][lane] = totais_ondas[1]; }
    }
    __syncthreads();
    const uint32_t base = (onda ? somas_ondas[0][onda - 1] : 0u) + inclusivos[0] - quantidade;
    const uint32_t numero = (onda ? somas_ondas[1][onda - 1] : 0u) + inclusivos[1] - faixas;
    const uint32_t base_total = somas_ondas[0][ONDAS_BLOCO_FAIXAS - 1];
    const uint32_t faixas_total = somas_ondas[1][ONDAS_BLOCO_FAIXAS - 1];
    if(especialista < ESPECIALISTAS) {
        if(numero <= a.capacidade_faixas) a.deslocamentos[especialista] = base;
        (void)percorrer_faixas_segmentos<true>(a, especialista, grupos, gruposSegmento, base, numero);
    }
    if(threadIdx.x) return;
    if(faixas_total > a.capacidade_faixas) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    a.deslocamentos[ESPECIALISTAS] = base_total;
    if(base_total != e.tokens * PARCELAS) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    *a.numero_faixas = faixas_total;
}

/**
 * Dispersa tokens e coeficientes na CSR, com posição estável em cada especialista.
 * @param e entradas válidas
 * @param a prefixos, deslocamentos e saídas
 * @return void
 * @throws Nenhuma; erro anterior no latch inteiro encerra o kernel sem escrita.
 * @llmdoc Máscara de 128 bits por especialista representa apenas este ladrilho;
 *   popcounts anteriores dão a posição por token, independente da ordem de CTAs.
 *   linhas[token][0..9] é ordenado por ID, não por probabilidade; shared ocupa 10.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void dispersar_rotas(Entrada e, Agrupamento a) {
    if(blockIdx.x == 0 && threadIdx.x == 0 && a.bilhete_porta)  // a CSR para a NPU não tem porta na GPU
        __hip_atomic_store(a.bilhete_porta, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if(*a.erro) return;
    __shared__ uint32_t mascaras[ESPECIALISTAS][4];
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS * 4; i += TAMANHO_BLOCO)
        reinterpret_cast<uint32_t*>(mascaras)[i] = 0;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    if(token < e.tokens) {
        for(uint32_t k = 0; k < ESCOLHAS; ++k)
            atomicOr(&mascaras[e.indices[size_t(token) * ESCOLHAS + k]][onda], 1u << lane);
        atomicOr(&mascaras[ROTEADOS][onda], 1u << lane);
    }
    __syncthreads();
    if(token < e.tokens) {
        for(uint32_t k = 0; k < PARCELAS; ++k) {
            const uint32_t especialista = k == ESCOLHAS ? ROTEADOS : uint32_t(e.indices[size_t(token) * ESCOLHAS + k]);
            uint32_t posicao = __popc(mascaras[especialista][onda] & ((1u << lane) - 1u));
            for(uint32_t anterior = 0; anterior < onda; ++anterior) posicao += __popc(mascaras[especialista][anterior]);
            const uint32_t linha = a.deslocamentos[especialista] +
                a.prefixos[size_t(blockIdx.x) * ESPECIALISTAS + especialista] + posicao;
            uint32_t ordem = ESCOLHAS;
            if(k < ESCOLHAS) {
                ordem = 0;
                for(uint32_t j = 0; j < ESCOLHAS; ++j)
                    ordem += e.indices[size_t(token) * ESCOLHAS + j] < int32_t(especialista);
            }
            a.tokens[linha] = empacotar_entrada_csr(token, ordem);
            a.coeficientes[linha] = k == ESCOLHAS ? e.compartilhado[token] : e.pesos[size_t(token) * ESCOLHAS + k];
            a.linhas[size_t(token) * PARCELAS + ordem] = linha;
        }
    }
}
} // namespace moe_grande
