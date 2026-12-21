/**
 * PLE causal em blocos grandes para o regime A16 do Ryzen 395.
 *
 * Responsabilidades:
 * - reunir linhas FP8 do Engram por slots já resolvidos pelo proprietário do cache;
 * - aplicar normas, gate, convolução causal dilatada e resíduo com ordem A16;
 * - publicar apenas os últimos nove valores BF16 do histórico ao fim da convolução;
 * - expor uma cadeia HIP ordenada sem sincronização ou alocação implícita.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Leiautes e ordem aritmética vêm de operacoes_ple.h. A diferença é a
 *   indexação global do bloco: tokens anteriores são lidos do tensor normado,
 *   com RNE BF16, não de histórico sendo escrito por outro bloco. A publicação
 *   tem lançamento separado. A aprovação numérica de cada forma pertence às
 *   provas do chamador; este cabeçalho não representa aprovação GPU.
 *   A cadeia depois das duas densas tem três kernels: normar_porta_PLE (norma da
 *   chave, norma da consulta, gate e norma conv por linha), convoluir_fechar_PLE
 *   (convolução e fechamento do resíduo, com o modulado recalculado como
 *   porta × value) e publicar_historico_PLE. Cada operação F32 é a mesma, nos
 *   mesmos operandos e na mesma ordem da cadeia de sete kernels de operacoes_ple.h;
 *   só some o tráfego F32 intermediário entre kernels.
 *   A combinação HC da camada que precede a PLE entra no
 *   normar_porta_combinando_PLE: ele lê o
 *   resíduo x', a saída do bloco y e os logits da injeção, faz a mesma FMA de
 *   combinar_HC_prefill, usa o valor como consulta e grava o resíduo combinado
 *   que o convoluir_fechar_PLE lê; some a passada separada da combinação.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include "contrato_prefill.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../prefill_denso/lancador_denso.h"
#include "../dimensoes_modelo.h"
#include "auxiliares_prefill.h"

namespace megakernel::prefill_grande {

/** @llmdoc Bancos readonly da PLE; pesos densos conservam o leiaute INT8 por canal. */
struct PesosPLE {
    const int8_t* chave;
    const float* escalaChave;
    const int8_t* valor;
    const float* escalaValor;
    const uint16_t* normaChave;
    const uint16_t* normaConsulta;
    const uint16_t* normaConvolucao;
    const uint16_t* convolucao;
};

/**
 * @llmdoc Três bancos HC reutilizados por fases, um banco value e o embedding BF16.
 *   chave recebe a saída da densa e é regravada como norm_conv, consulta fica reservada sem leitura nem escrita (conserva
 *   bytes_temporarios_PLE e o leiaute por fases) e modulado guarda só as M*4
 *   portas, uma por linha token×ramo.
 */
struct TemporariosPLE {
    uint16_t* embedding;
    float* chave;
    float* consulta;
    float* valor;
    float* modulado;
};

/** @llmdoc Entrada e estado de uma única sequência; slots/nível quente permanecem readonly no bloco. */
struct EntradaPLE {
    uint32_t tokens;
    const int32_t* slots;
    const uint8_t* nivelQuente;
    float escala;
    const float* residuo;
    float* saida;
    uint16_t* historico;
};

/**
 * @llmdoc Combinação HC adiada para dentro da PLE: x' (RESIDUO_B), y (SAIDA_MOE) e os logits (HC_INJECAO) da camada
 *   anterior, e o destino do resíduo combinado, que tem de ser exatamente EntradaPLE::residuo.
 */
struct CombinacaoAntesPLE {
    const float* residuo;
    const float* saidaBloco;
    const float* injecao;
    float* combinado;
};

/**
 * Materializa uma multiplicação FP32 sem contração FMA.
 * @param a primeiro fator
 * @param b segundo fator
 * @return float produto RN
 * @throws Não lança no device.
 * @llmdoc Mesmo contrato de mul_f32_isolado do core; compartilhado por estes kernels.
 */
__device__ __forceinline__ float multiplicar_PLE(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}

/**
 * Materializa uma soma FP32 sem contração FMA.
 * @param a primeira parcela
 * @param b segunda parcela
 * @return float soma RN
 * @throws Não lança no device.
 * @llmdoc Mesmo contrato de somar_f32_isolado do core.
 */
__device__ __forceinline__ float somar_PLE(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}

/**
 * Aplica uma divisão FP32 corretamente arredondada.
 * @param a dividendo
 * @param b divisor
 * @return float quociente RN
 * @throws Não lança no device.
 * @llmdoc Requer o mesmo modo HIP de divisão/raiz corretamente arredondadas do core A16.
 */
__device__ __forceinline__ float dividir_PLE(float a, float b) {
#pragma clang fp contract(off)
    return a / b;
}

/**
 * Converte FP8 E4M3FN em FP32.
 * @param bits byte FP8
 * @return float valor exato ou NaN canônico
 * @throws Não lança no device.
 * @llmdoc Mesmo mapa de fp8 em operacoes.h; escala e linhas já admitidas pelo Engram.
 */
__device__ __forceinline__ float expandir_FP8_PLE(uint8_t bits) {
    const int expoente = (bits >> 3) & 15, mantissa = bits & 7;
    float valor = expoente == 0 ? mantissa * 0.001953125f
        : (1.0f + mantissa * 0.125f) * ldexpf(1.0f, expoente - 7);
    if (expoente == 15 && mantissa == 7) valor = __uint_as_float(0x7fc00000u);
    return bits & 128 ? -valor : valor;
}

/**
 * Reúne o embedding PLE pelos slots do bloco inteiro.
 * @param entrada slots e nível quente admitidos pelo resolvedor síncrono
 * @param embedding saída BF16[M,2560]
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc A entrada i corresponde a token*16+cabeça; cada linha tem160bytes.
 *   Não resolve slots, não altera LRU e não calcula hash na GPU.
 */
__global__ void __launch_bounds__(256) reunir_PLE(EntradaPLE entrada, uint16_t* embedding) {
    constexpr uint64_t PLE_DIM_U = uint64_t(dimensoes_modelo::PLE_DIM);
    constexpr uint64_t ENGRAM_LARG_U = uint64_t(dimensoes_modelo::ENGRAM_LARGURA);
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= uint64_t(entrada.tokens) * PLE_DIM_U) return;
    const uint64_t slot = uint64_t(entrada.slots[i / ENGRAM_LARG_U]);
    const float valor = multiplicar_PLE(expandir_FP8_PLE(entrada.nivelQuente[slot * ENGRAM_LARG_U + i % ENGRAM_LARG_U]), entrada.escala);
    embedding[i] = f3_qsahc::f32_para_bf16(valor);
}

/**
 * Normaliza um ramo PLE FP32 por RMS/Gemma.
 * @param x entrada F32[M,4,OCULTO]
 * @param peso peso BF16[4,OCULTO]
 * @param y saída F32[M,4,OCULTO], pode coincidir exatamente com x
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Thread j soma os quadrados de 4j+512i+e, i=0..OCULTO/512-1 / e=0..3;
 *   __shfl_down16..1 e total(s0+s1)+(s2+s3), como executar_norma_ple_a16.
 */
__global__ void __launch_bounds__(128) normar_PLE(const float* x, const uint16_t* peso, float* y) {
    constexpr uint32_t PLE_POR = uint32_t(dimensoes_modelo::OCULTO / 512);
    constexpr uint32_t PLE_VAL = uint32_t(dimensoes_modelo::OCULTO / 128);
    __shared__ float parciais[4];
    const uint32_t j = threadIdx.x, ramo = blockIdx.x & 3u;
    const uint64_t base = uint64_t(blockIdx.x) * dimensoes_modelo::OCULTO;
    float valores[PLE_VAL];
    float soma = 0.0f;
    for (uint32_t i = 0; i < PLE_POR; ++i) {
        for (uint32_t e = 0; e < 4; ++e) {
            const float valor = x[base + 4 * j + 512 * i + e];
            valores[4 * i + e] = valor;
            soma = somar_PLE(soma, multiplicar_PLE(valor, valor));
        }
    }
    for (uint32_t d = 16; d; d /= 2) soma = somar_PLE(soma, __shfl_down(soma, d, 32));
    if ((j & 31u) == 0) parciais[j >> 5] = soma;
    __syncthreads();
    const float total = somar_PLE(somar_PLE(parciais[0], parciais[1]), somar_PLE(parciais[2], parciais[3]));
    const float inversa =
        dividir_PLE(1.0f, sqrtf(somar_PLE(dividir_PLE(total, float(dimensoes_modelo::OCULTO)), 1e-6f)));
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float w = f3_qsahc::bf16_para_f32(peso[ramo * dimensoes_modelo::OCULTO + d]);
            y[base + d] = multiplicar_PLE(multiplicar_PLE(valores[4 * i + e], inversa), somar_PLE(1.0f, w));
        }
}

/**
 * Aplica o gate A16 a um ramo por wave.
 * @param chave chave normada F32[M,4,OCULTO]
 * @param consulta consulta normada F32[M,4,OCULTO]
 * @param valor value F32[M,OCULTO]
 * @param modulado saída F32[M,4,OCULTO]
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Ordem por lane 4l+128i+e e árvore __shfl_down16..1, como o
 *   executar_ple_gate_a16. Produtos, somas, divisão e raiz não são fundidos.
 */
__global__ void __launch_bounds__(32) aplicar_porta_PLE(const float* chave, const float* consulta,
                                                      const float* valor, float* modulado) {
    constexpr uint32_t PLE_VAL = uint32_t(dimensoes_modelo::OCULTO / 128);
    const uint32_t via = threadIdx.x;
    const uint64_t base = uint64_t(blockIdx.x) * dimensoes_modelo::OCULTO;
    float soma = 0.0f;
    for (uint32_t i = 0; i < PLE_VAL; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * via + 128 * i + e;
            soma = somar_PLE(soma, multiplicar_PLE(chave[base + d], consulta[base + d]));
        }
    for (uint32_t d = 16; d; d /= 2) soma = somar_PLE(soma, __shfl_down(soma, d, 32));
    const float pontuacao = dividir_PLE(__shfl(soma, 0, 32), sqrtf(float(dimensoes_modelo::OCULTO)));
    const float sinal = pontuacao > 0.0f ? 1.0f : pontuacao < 0.0f ? -1.0f : 0.0f;
    const float argumento = multiplicar_PLE(sinal, sqrtf(fmaxf(fabsf(pontuacao), 1e-6f)));
    const float gate = dividir_PLE(1.0f, somar_PLE(1.0f, exp2f(multiplicar_PLE(-argumento, 0x1.715476p+0f))));
    const uint64_t baseValor = uint64_t(blockIdx.x / dimensoes_modelo::HC_RAMOS) * dimensoes_modelo::OCULTO;
    for (uint32_t d = via; d < dimensoes_modelo::OCULTO; d += 32)
        modulado[base + d] = multiplicar_PLE(gate, valor[baseValor + d]);
}

/**
 * Calcula a convolução causal sem tocar no histórico.
 * @param x norm_conv F32[M,10240]
 * @param peso peso BF16[10240,4]
 * @param historico estado anterior BF16[10240,9], somente leitura
 * @param y saída F32[M,10240]
 * @param tokens linhas reais, sem padding causal
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Taps t-9,t-6,t-3,t: anteriores do bloco usam RNE_BF16(x),
 *   anteriores ao bloco usam histórico; tap atual permanece F32. Soma0..3 semFMA.
 */
__global__ void __launch_bounds__(256) convoluir_PLE(const float* x, const uint16_t* peso,
                                                   const uint16_t* historico, float* y, uint32_t tokens) {
    const uint64_t indice = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (indice >= uint64_t(tokens) * dimensoes_modelo::HC_LARGURA) return;
    const uint32_t token = uint32_t(indice / dimensoes_modelo::HC_LARGURA),
                   canal = uint32_t(indice % dimensoes_modelo::HC_LARGURA);
    float soma = 0.0f;
    for (uint32_t tap = 0; tap < 4; ++tap) {
        const int64_t posicao = int64_t(token) - 9 + 3 * tap;
        float valor;
        if (tap == 3) valor = x[indice];
        else if (posicao >= 0)
            valor = f3_qsahc::bf16_para_f32(
                f3_qsahc::f32_para_bf16(x[uint64_t(posicao) * dimensoes_modelo::HC_LARGURA + canal]));
        else valor = f3_qsahc::bf16_para_f32(historico[uint64_t(canal) * 9 + uint32_t(9 + posicao)]);
        soma = somar_PLE(soma, multiplicar_PLE(valor, f3_qsahc::bf16_para_f32(peso[canal * 4 + tap])));
    }
    y[indice] = dividir_PLE(soma, somar_PLE(1.0f, exp2f(multiplicar_PLE(-soma, 0x1.715476p+0f))));
}

/**
 * Publica o histórico depois de todas as leituras causais terminarem.
 * @param x norm_conv F32[M,10240]
 * @param historico estado BF16[10240,9]
 * @param tokens linhas completas do bloco
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Uma thread possui os nove valores de um canal. Para M<9 conserva o
 *   prefixo causal anterior em registradores antes de escrever; para M>=9 os
 *   valores vêm todos do bloco. Nenhuma posição de padding é publicada.
 */
__global__ void __launch_bounds__(256) publicar_historico_PLE(const float* x, uint16_t* historico, uint32_t tokens) {
    const uint32_t canal = blockIdx.x * blockDim.x + threadIdx.x;
    if (canal >= dimensoes_modelo::HC_LARGURA) return;
    uint16_t anteriores[9];
    if (tokens < 9)
        for (uint32_t coluna = 0; coluna < 9; ++coluna) anteriores[coluna] = historico[uint64_t(canal) * 9 + coluna];
    for (uint32_t coluna = 0; coluna < 9; ++coluna) {
        const int64_t linha = int64_t(tokens) - 9 + coluna;
        historico[uint64_t(canal) * 9 + coluna] = linha >= 0
            ? f3_qsahc::f32_para_bf16(x[uint64_t(linha) * dimensoes_modelo::HC_LARGURA + canal])
            : anteriores[tokens + coluna];
    }
}

/**
 * Fecha o resíduo PLE em valores BF16 representados como F32.
 * @param x resíduo de entrada
 * @param modulado saída do gate
 * @param convolucao saída da convolução
 * @param y resíduo final F32, pode coincidir exatamente com x
 * @param elementos valores HC do bloco
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc RNE_BF16(x+(modulado+conv)), com duas somas RN nesta ordem.
 */
__global__ void __launch_bounds__(256) fechar_residuo_PLE(const float* x, const float* modulado,
                                                        const float* convolucao, float* y, uint64_t elementos) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elementos) y[i] = f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(somar_PLE(x[i], somar_PLE(modulado[i], convolucao[i]))));
}

/**
 * Fecha a redução RMS de uma linha de 2560 valores na ordem do normar_PLE.
 * @param soma soma sequencial dos quadrados dos 20 valores da thread (4j+512i+e)
 * @param parciais quatro F32 da LDS exclusivos desta redução
 * @return float 1/sqrt(total/2560+1e-6), igual em todas as threads da CTA
 * @throws Não lança no device.
 * @llmdoc CTA de 128 threads: __shfl_down16..1 por grupo de 32, parcial da lane 0
 *   de cada grupo na LDS, barreira e total(s0+s1)+(s2+s3), as mesmas operações do
 *   normar_PLE. Cada chamada usa parciais próprios, sem reuso entre reduções.
 */
__device__ __forceinline__ float inversa_RMS_PLE(float soma, float* parciais) {
    const uint32_t j = threadIdx.x;
    for (uint32_t d = 16; d; d /= 2) soma = somar_PLE(soma, __shfl_down(soma, d, 32));
    if ((j & 31u) == 0) parciais[j >> 5] = soma;
    __syncthreads();
    const float total = somar_PLE(somar_PLE(parciais[0], parciais[1]), somar_PLE(parciais[2], parciais[3]));
    return dividir_PLE(1.0f, sqrtf(somar_PLE(dividir_PLE(total, float(dimensoes_modelo::OCULTO)), 1e-6f)));
}

/**
 * Lê para registradores os vinte pesos da norma conv da thread, antes da barreira da redução do modulado.
 * @param normaConvolucao peso BF16[4,2560] da norma conv, somente leitura
 * @param ramo ramo HC da linha (blockIdx.x & 3)
 * @param j índice da thread na CTA de 128
 * @param pesos saída: os vinte F32 nas posições 4j+512i+e, na ordem 4i+e
 * @return void
 * @throws Não lança no device.
 * @llmdoc Sem esta leitura antecipada, cada peso é lido depois da gravação F32 anterior de chave, porque chave e
 *   normaConvolucao não têm garantia de disjunção no device, e a última fase vira vinte idas ao L2 em série. O peso é
 *   banco readonly dos pesos da PLE, nunca gravado por kernel, e o F32 convertido é o mesmo: bits iguais.
 */
__device__ __forceinline__ void carregar_pesos_convolucao_PLE(const uint16_t* normaConvolucao, uint32_t ramo,
                                                              uint32_t j, float* pesos) {
    constexpr uint32_t PLE_POR = uint32_t(dimensoes_modelo::OCULTO / 512);
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e)
            pesos[4 * i + e] =
                f3_qsahc::bf16_para_f32(normaConvolucao[ramo * dimensoes_modelo::OCULTO + 4 * j + 512 * i + e]);
}

/**
 * Normaliza chave e consulta, aplica o gate e normaliza o modulado de uma linha token×ramo.
 * @param consulta resíduo HC F32[M,4,OCULTO], somente leitura
 * @param valor value F32[M,OCULTO]
 * @param normaChave peso BF16[4,OCULTO] da norma da chave
 * @param normaConsulta peso BF16[4,OCULTO] da norma da consulta
 * @param normaConvolucao peso BF16[4,OCULTO] da norma conv
 * @param chave entrada: chave F32[M,4,OCULTO] da densa; saída: norm_conv F32[M,4,OCULTO]
 * @param portas saída F32[M*4], a porta de cada linha
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Uma CTA de 128 threads por linha (blockIdx = token*4+ramo). As normas
 *   seguem o normar_PLE (thread j com 4j+512i+e). O produto
 *   chaveNormada×consultaNormada de cada posição vai para a LDS, e cada grupo de
 *   32 lanes refaz a soma do aplicar_porta_PLE (lane l com 4l+128i+e, i0..PLE_VAL-1,
 *   e0..3, depois __shfl_down16..1), chegando à mesma porta nos quatro grupos.
 *   O modulado porta×value fica em registradores e não é gravado. Cada thread lê
 *   e grava só as próprias posições da chave. Os pesos da norma conv são lidos antes da última barreira
 *   (carregar_pesos_convolucao_PLE), com o mesmo F32 e a mesma conta.
 */
__global__ void __launch_bounds__(128) normar_porta_PLE(const float* consulta, const float* valor,
                                                      const uint16_t* normaChave, const uint16_t* normaConsulta,
                                                      const uint16_t* normaConvolucao, float* chave, float* portas) {
    constexpr uint32_t PLE_POR = uint32_t(dimensoes_modelo::OCULTO / 512);
    constexpr uint32_t PLE_VAL = uint32_t(dimensoes_modelo::OCULTO / 128);
    __shared__ float parciais[3][4];
    __shared__ float produtos[dimensoes_modelo::OCULTO];
    const uint32_t j = threadIdx.x, ramo = blockIdx.x & 3u;
    const uint64_t base = uint64_t(blockIdx.x) * dimensoes_modelo::OCULTO;
    float valoresChave[PLE_VAL], valoresConsulta[PLE_VAL];
    float somaChave = 0.0f, somaConsulta = 0.0f;
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float valorChave = chave[base + d], valorConsulta = consulta[base + d];
            valoresChave[4 * i + e] = valorChave;
            valoresConsulta[4 * i + e] = valorConsulta;
            somaChave = somar_PLE(somaChave, multiplicar_PLE(valorChave, valorChave));
            somaConsulta = somar_PLE(somaConsulta, multiplicar_PLE(valorConsulta, valorConsulta));
        }
    const float inversaChave = inversa_RMS_PLE(somaChave, parciais[0]);
    const float inversaConsulta = inversa_RMS_PLE(somaConsulta, parciais[1]);
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float pesoChave = f3_qsahc::bf16_para_f32(normaChave[ramo * dimensoes_modelo::OCULTO + d]);
            const float pesoConsulta = f3_qsahc::bf16_para_f32(normaConsulta[ramo * dimensoes_modelo::OCULTO + d]);
            const float chaveNormada = multiplicar_PLE(multiplicar_PLE(valoresChave[4 * i + e], inversaChave),
                                                       somar_PLE(1.0f, pesoChave));
            const float consultaNormada = multiplicar_PLE(multiplicar_PLE(valoresConsulta[4 * i + e], inversaConsulta),
                                                          somar_PLE(1.0f, pesoConsulta));
            produtos[d] = multiplicar_PLE(chaveNormada, consultaNormada);
        }
    __syncthreads();
    const uint32_t via = j & 31u;
    float soma = 0.0f;
    for (uint32_t i = 0; i < PLE_VAL; ++i)
        for (uint32_t e = 0; e < 4; ++e) soma = somar_PLE(soma, produtos[4 * via + 128 * i + e]);
    for (uint32_t d = 16; d; d /= 2) soma = somar_PLE(soma, __shfl_down(soma, d, 32));
    const float pontuacao = dividir_PLE(__shfl(soma, 0, 32), sqrtf(float(dimensoes_modelo::OCULTO)));
    const float sinal = pontuacao > 0.0f ? 1.0f : pontuacao < 0.0f ? -1.0f : 0.0f;
    const float argumento = multiplicar_PLE(sinal, sqrtf(fmaxf(fabsf(pontuacao), 1e-6f)));
    const float porta = dividir_PLE(1.0f, somar_PLE(1.0f, exp2f(multiplicar_PLE(-argumento, 0x1.715476p+0f))));
    const uint64_t baseValor = uint64_t(blockIdx.x / dimensoes_modelo::HC_RAMOS) * dimensoes_modelo::OCULTO;
    float modulados[PLE_VAL];
    float somaModulado = 0.0f;
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const float modulado = multiplicar_PLE(porta, valor[baseValor + 4 * j + 512 * i + e]);
            modulados[4 * i + e] = modulado;
            somaModulado = somar_PLE(somaModulado, multiplicar_PLE(modulado, modulado));
        }
    float pesosConvolucao[PLE_VAL];
    carregar_pesos_convolucao_PLE(normaConvolucao, ramo, j, pesosConvolucao);
    const float inversaModulado = inversa_RMS_PLE(somaModulado, parciais[2]);
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float w = pesosConvolucao[4 * i + e];
            chave[base + d] = multiplicar_PLE(multiplicar_PLE(modulados[4 * i + e], inversaModulado), somar_PLE(1.0f, w));
        }
    if (j == 0) portas[blockIdx.x] = porta;
}

/**
 * normar_porta_PLE com a combinação HC da camada anterior feita na leitura da consulta.
 * @param residuo x' F32[M,4,OCULTO] da camada anterior, somente leitura
 * @param saidaBloco y F32[M,OCULTO] da camada anterior, somente leitura
 * @param injecao logits F32[M*4] da injeção da camada anterior
 * @param combinado saída: resíduo combinado F32[M,4,OCULTO], a consulta e o resíduo de entrada do convoluir_fechar_PLE
 * @param valor value F32[M,OCULTO]
 * @param normaChave peso BF16[4,OCULTO] da norma da chave
 * @param normaConsulta peso BF16[4,OCULTO] da norma da consulta
 * @param normaConvolucao peso BF16[4,OCULTO] da norma conv
 * @param chave entrada: chave F32[M,4,OCULTO] da densa; saída: norm_conv F32[M,4,OCULTO]
 * @param portas saída F32[M*4], a porta de cada linha
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Mesmo corpo de normar_porta_PLE; só a consulta muda de origem: em vez de ler o resíduo combinado da DRAM,
 *   a thread calcula fmaf(y, fator_injecao_HC(logit), x') para cada posição, a mesma FMA com os mesmos três F32 de
 *   combinar_HC_prefill (o logit é uniforme na CTA e vai para VGPR, para a expansão do expf ficar na VALU como no
 *   combinar_HC_prefill, em que ele varia por thread), grava o valor em combinado e o usa como consulta. Cada
 *   thread grava só as próprias posições; combinado é disjunto de x', y, logits e temporários (o HOST confere).
 *   As cargas de chave, y e x' da thread saem em rajada antes da primeira gravação de combinado, e os pesos da
 *   norma conv antes da última barreira; intercaladas com as gravações, cada rodada de três cargas da DRAM
 *   esperaria a gravação anterior de combinado (ponteiros sem garantia de disjunção no device). Os operandos de cada FMA e de cada soma são os mesmos F32, na mesma ordem: bits
 *   iguais por construção; a disjunção que a ordem nova pressupõe é a que o HOST já exige.
 */
__global__ void __launch_bounds__(128) normar_porta_combinando_PLE(const float* residuo, const float* saidaBloco,
    const float* injecao, float* combinado, const float* valor, const uint16_t* normaChave,
    const uint16_t* normaConsulta, const uint16_t* normaConvolucao, float* chave, float* portas) {
    constexpr uint32_t PLE_POR = uint32_t(dimensoes_modelo::OCULTO / 512);
    constexpr uint32_t PLE_VAL = uint32_t(dimensoes_modelo::OCULTO / 128);
    __shared__ float parciais[3][4];
    __shared__ float produtos[dimensoes_modelo::OCULTO];
    const uint32_t j = threadIdx.x, ramo = blockIdx.x & 3u;
    const uint64_t base = uint64_t(blockIdx.x) * dimensoes_modelo::OCULTO;
    const uint64_t baseSaidaBloco = uint64_t(blockIdx.x / dimensoes_modelo::HC_RAMOS) * dimensoes_modelo::OCULTO;
    float logit = injecao[blockIdx.x];
    asm volatile("" : "+v"(logit));
    const float fator = fator_injecao_HC(logit);
    float valoresChave[PLE_VAL], valoresConsulta[PLE_VAL];
    float somaChave = 0.0f, somaConsulta = 0.0f;
    float residuos[PLE_VAL], saidas[PLE_VAL];
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            valoresChave[4 * i + e] = chave[base + d];
            saidas[4 * i + e] = saidaBloco[baseSaidaBloco + d];
            residuos[4 * i + e] = residuo[base + d];
        }
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float valorChave = valoresChave[4 * i + e];
            const float valorConsulta = fmaf(saidas[4 * i + e], fator, residuos[4 * i + e]);
            combinado[base + d] = valorConsulta;
            valoresChave[4 * i + e] = valorChave;
            valoresConsulta[4 * i + e] = valorConsulta;
            somaChave = somar_PLE(somaChave, multiplicar_PLE(valorChave, valorChave));
            somaConsulta = somar_PLE(somaConsulta, multiplicar_PLE(valorConsulta, valorConsulta));
        }
    const float inversaChave = inversa_RMS_PLE(somaChave, parciais[0]);
    const float inversaConsulta = inversa_RMS_PLE(somaConsulta, parciais[1]);
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float pesoChave = f3_qsahc::bf16_para_f32(normaChave[ramo * dimensoes_modelo::OCULTO + d]);
            const float pesoConsulta = f3_qsahc::bf16_para_f32(normaConsulta[ramo * dimensoes_modelo::OCULTO + d]);
            const float chaveNormada = multiplicar_PLE(multiplicar_PLE(valoresChave[4 * i + e], inversaChave),
                                                       somar_PLE(1.0f, pesoChave));
            const float consultaNormada = multiplicar_PLE(multiplicar_PLE(valoresConsulta[4 * i + e], inversaConsulta),
                                                          somar_PLE(1.0f, pesoConsulta));
            produtos[d] = multiplicar_PLE(chaveNormada, consultaNormada);
        }
    __syncthreads();
    const uint32_t via = j & 31u;
    float soma = 0.0f;
    for (uint32_t i = 0; i < PLE_VAL; ++i)
        for (uint32_t e = 0; e < 4; ++e) soma = somar_PLE(soma, produtos[4 * via + 128 * i + e]);
    for (uint32_t d = 16; d; d /= 2) soma = somar_PLE(soma, __shfl_down(soma, d, 32));
    const float pontuacao = dividir_PLE(__shfl(soma, 0, 32), sqrtf(float(dimensoes_modelo::OCULTO)));
    const float sinal = pontuacao > 0.0f ? 1.0f : pontuacao < 0.0f ? -1.0f : 0.0f;
    const float argumento = multiplicar_PLE(sinal, sqrtf(fmaxf(fabsf(pontuacao), 1e-6f)));
    const float porta = dividir_PLE(1.0f, somar_PLE(1.0f, exp2f(multiplicar_PLE(-argumento, 0x1.715476p+0f))));
    const uint64_t baseValor = uint64_t(blockIdx.x / dimensoes_modelo::HC_RAMOS) * dimensoes_modelo::OCULTO;
    float modulados[PLE_VAL];
    float somaModulado = 0.0f;
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const float modulado = multiplicar_PLE(porta, valor[baseValor + 4 * j + 512 * i + e]);
            modulados[4 * i + e] = modulado;
            somaModulado = somar_PLE(somaModulado, multiplicar_PLE(modulado, modulado));
        }
    float pesosConvolucao[PLE_VAL];
    carregar_pesos_convolucao_PLE(normaConvolucao, ramo, j, pesosConvolucao);
    const float inversaModulado = inversa_RMS_PLE(somaModulado, parciais[2]);
    for (uint32_t i = 0; i < PLE_POR; ++i)
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t d = 4 * j + 512 * i + e;
            const float w = pesosConvolucao[4 * i + e];
            chave[base + d] = multiplicar_PLE(multiplicar_PLE(modulados[4 * i + e], inversaModulado), somar_PLE(1.0f, w));
        }
    if (j == 0) portas[blockIdx.x] = porta;
}

/**
 * Calcula a convolução causal e fecha o resíduo PLE sem tocar no histórico.
 * @param x norm_conv F32[M,10240]
 * @param peso peso BF16[10240,4]
 * @param historico estado anterior BF16[10240,9], somente leitura
 * @param residuo resíduo HC de entrada F32[M,10240]
 * @param portas porta F32[M*4] de cada linha token×ramo
 * @param valor value F32[M,2560]
 * @param saida resíduo final F32[M,10240], pode coincidir exatamente com residuo
 * @return void
 * @throws Não lança no device; o executor verifica a conclusão HIP.
 * @llmdoc Grade (40, M) de 256 threads: blockIdx.y é o token e o canal é
 *   blockIdx.x*256+threadIdx.x. Taps t-9,t-6,t-3,t: anteriores do bloco usam
 *   RNE_BF16(x), anteriores ao bloco usam histórico; tap atual permanece F32;
 *   soma 0..3 sem FMA e silu por exp2, como convoluir_PLE. O modulado é
 *   porta×value, o mesmo produto do aplicar_porta_PLE; a saída é
 *   RNE_BF16(residuo+(modulado+conv)), com duas somas RN nesta ordem, como
 *   fechar_residuo_PLE. Cada thread lê o resíduo da própria posição antes de gravá-la.
 */
__global__ void __launch_bounds__(256) convoluir_fechar_PLE(const float* x, const uint16_t* peso,
                                                          const uint16_t* historico, const float* residuo,
                                                          const float* portas, const float* valor, float* saida) {
    const uint32_t token = blockIdx.y, canal = blockIdx.x * 256 + threadIdx.x;
    const uint64_t indice = uint64_t(token) * dimensoes_modelo::HC_LARGURA + canal;
    float soma = 0.0f;
    for (uint32_t tap = 0; tap < 4; ++tap) {
        const int64_t posicao = int64_t(token) - 9 + 3 * tap;
        float valorTap;
        if (tap == 3) valorTap = x[indice];
        else if (posicao >= 0)
            valorTap = f3_qsahc::bf16_para_f32(
                f3_qsahc::f32_para_bf16(x[uint64_t(posicao) * dimensoes_modelo::HC_LARGURA + canal]));
        else valorTap = f3_qsahc::bf16_para_f32(historico[uint64_t(canal) * 9 + uint32_t(9 + posicao)]);
        soma = somar_PLE(soma, multiplicar_PLE(valorTap, f3_qsahc::bf16_para_f32(peso[canal * 4 + tap])));
    }
    const float convolucao = dividir_PLE(soma, somar_PLE(1.0f, exp2f(multiplicar_PLE(-soma, 0x1.715476p+0f))));
    const uint32_t ramo = canal / dimensoes_modelo::OCULTO;
    const float modulado = multiplicar_PLE(portas[token * dimensoes_modelo::HC_RAMOS + ramo],
        valor[uint64_t(token) * dimensoes_modelo::OCULTO + (canal - ramo * dimensoes_modelo::OCULTO)]);
    saida[indice] = f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(somar_PLE(residuo[indice], somar_PLE(modulado, convolucao))));
}

/**
 * Recusa erros imediatos HIP sem convertê-los em caminho alternativo.
 * @param onde etapa enfileirada
 * @return void
 * @throws std::runtime_error erro imediato de lançamento
 * @llmdoc Falhas assíncronas continuam sendo verificadas pelo executor na fronteira do bloco.
 */
inline void conferir_lancamento_PLE(const char* onde) {
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess) throw std::runtime_error(std::string(onde) + ": " + hipGetErrorString(erro));
}

/**
 * Enfileira a cadeia PLE real sobre o bloco grande.
 * @param entrada tokens, slots resolvidos, resíduo e histórico persistente
 * @param pesos bancos readonly admitidos pelo integrador
 * @param temporarios bancos privados dimensionados por bytes_temporarios_PLE
 * @param capacidadeTemporarios bytes privados reservados, sem histórico ou pesos
 * @param fluxo stream ordenado do bloco
 * @return void
 * @throws std::runtime_error ponteiro, escala, capacidade ou lançamento inválido
 * @llmdoc O chamador garante temporários/estado disjuntos e slots em[0,S).
 *   entrada.saida pode coincidir EXATAMENTE com entrada.residuo: somente o
 *   fechamento ponto a ponto grava a saída, depois das demais leituras. Nenhum
 *   parâmetro usa restrict/noalias; alias parcial ou com temporário não é admitido.
 *   Não altera LRU no bloco nem usa o resolver limitado a64 comMgrande. Duas
 *   densas F3 reais e kernels causais; não promete lançamento únicoGPU.
 *   O normar_porta_PLE lê o resíduo antes, no mesmo
 *   stream, e só o convoluir_fechar_PLE grava a saída, ponto a ponto, depois de
 *   ler o resíduo da mesma posição; a publicação do histórico vem depois do
 *   único kernel que o lê. A grade (40, M) cabe no limite de blockIdx.y porque
 *   bytes_temporarios_PLE recusa M fora de 1..32768.
 *   Com combinacao não nula, o normar_porta_PLE dá
 *   lugar ao normar_porta_combinando_PLE, que grava o resíduo combinado em
 *   entrada.residuo antes do convoluir_fechar_PLE o ler; exige combinado igual a
 *   entrada.residuo e x', y, logits e combinado disjuntos entre si e da arena de
 *   temporários da PLE.
 * @param combinacao combinação HC adiada da camada anterior, ou nulo
 */
inline void enfileirar_PLE(const EntradaPLE& entrada, const PesosPLE& pesos, const TemporariosPLE& temporarios,
                          uint64_t capacidadeTemporarios, hipStream_t fluxo,
                          const CombinacaoAntesPLE* combinacao = nullptr) {
    const uint32_t m = entrada.tokens;
    uint32_t bitsEscala = 0;
    std::memcpy(&bitsEscala, &entrada.escala, sizeof bitsEscala);
    if (capacidadeTemporarios < bytes_temporarios_PLE(m) || !entrada.slots || !entrada.nivelQuente ||
        !entrada.residuo || !entrada.saida || !entrada.historico || !std::isfinite(entrada.escala) ||
        entrada.escala <= 0.0f || (bitsEscala & 0xffffu) || !pesos.chave || !pesos.escalaChave ||
        !pesos.valor || !pesos.escalaValor || !pesos.normaChave || !pesos.normaConsulta ||
        !pesos.normaConvolucao || !pesos.convolucao || !temporarios.embedding || !temporarios.chave ||
        !temporarios.consulta || !temporarios.valor || !temporarios.modulado)
        throw std::runtime_error("large PLE binding missing, short or with invalid scale");
    const uint32_t blocosEmbedding = (m * dimensoes_modelo::PLE_DIM + 255) / 256;
    const uint32_t blocosHC = (m * dimensoes_modelo::HC_LARGURA + 255) / 256;
    hipLaunchKernelGGL(reunir_PLE, dim3(blocosEmbedding), dim3(256), 0, fluxo, entrada, temporarios.embedding);
    conferir_lancamento_PLE("PLE gather");
    prefill_denso::ParametrosDensos chave{pesos.chave, pesos.escalaChave, temporarios.embedding,
        int(m), dimensoes_modelo::HC_LARGURA, dimensoes_modelo::PLE_DIM, temporarios.chave, nullptr, nullptr, nullptr, nullptr};
    prefill_denso::ParametrosDensos valor{pesos.valor, pesos.escalaValor, temporarios.embedding,
        int(m), dimensoes_modelo::OCULTO, dimensoes_modelo::PLE_DIM, temporarios.valor, nullptr, nullptr, nullptr, nullptr};
    prefill_denso::lancar_densa(chave, prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
    prefill_denso::lancar_densa(valor, prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
    (void)blocosHC;
    if (combinacao) {
        const uint64_t residuo = multiplicar_bytes(m, dimensoes_modelo::HC_LARGURA * 4);
        if (combinacao->combinado != entrada.residuo)
            throw std::runtime_error("combination in the PLE: the combined residual must be the PLE input residual");
        const IntervaloFusaoHC intervalos[] = {
            {combinacao->residuo, residuo},
            {combinacao->saidaBloco, multiplicar_bytes(m, dimensoes_modelo::OCULTO * 4)},
            {combinacao->injecao, multiplicar_bytes(m, dimensoes_modelo::HC_RAMOS * 4)},
            {combinacao->combinado, residuo},
            {temporarios.embedding, capacidadeTemporarios}};
        exigir_intervalos_disjuntos(intervalos, std::size(intervalos), "combination in the PLE");
        hipLaunchKernelGGL(normar_porta_combinando_PLE, dim3(m * dimensoes_modelo::HC_RAMOS), dim3(128), 0, fluxo,
                          combinacao->residuo, combinacao->saidaBloco, combinacao->injecao, combinacao->combinado,
                          temporarios.valor, pesos.normaChave, pesos.normaConsulta, pesos.normaConvolucao, temporarios.chave,
                          temporarios.modulado);
        conferir_lancamento_PLE("combination, norms and PLE gate");
    } else
    {
        hipLaunchKernelGGL(normar_porta_PLE, dim3(m * dimensoes_modelo::HC_RAMOS), dim3(128), 0, fluxo, entrada.residuo,
                          temporarios.valor, pesos.normaChave, pesos.normaConsulta, pesos.normaConvolucao, temporarios.chave,
                          temporarios.modulado);
        conferir_lancamento_PLE("PLE norms and gate");
    }
    hipLaunchKernelGGL(convoluir_fechar_PLE, dim3(dimensoes_modelo::HC_LARGURA / 256, m), dim3(256), 0, fluxo,
                      temporarios.chave, pesos.convolucao, entrada.historico, entrada.residuo, temporarios.modulado, temporarios.valor,
                      entrada.saida);
    conferir_lancamento_PLE("PLE conv and residual");
    hipLaunchKernelGGL(publicar_historico_PLE, dim3((dimensoes_modelo::HC_LARGURA + 255) / 256), dim3(256), 0, fluxo,
                      temporarios.chave, entrada.historico, m);
    conferir_lancamento_PLE("publish PLE history");
}

}  // namespace megakernel::prefill_grande
