/**
 * Expansão do embedding com a norma HC da atenção da camada 0 fundida, no prefill grande do Ryzen 395.
 *
 * Responsabilidades:
 * - expandir o embedding INT8 aos quatro ramos HC em FP32, como expandir_embedding (inclusive o vetor BF16 nas linhas
 *   de imagem da entrada multimodal);
 * - calcular, dos mesmos valores ainda em registrador, a norma HC da atenção da camada 0, como
 *   hc_normar_zerando_contadores<false>, sem reler da memória o resíduo recém-gravado;
 * - zerar os contadores split-K do HC baixo seguinte e publicar os comprimentos absolutos;
 * - conferir no HOST o contrato e a disjunção de todos os spans antes do lançamento;
 * - gravar o resíduo só no ramo 0 quando o executor pede (candidata K13b).
 *
 * @package megakernel.prefill_grande
 * @llmdoc O executor usa esta expansão em todo bloco ou sub-bloco com M >= 16 (blocoFusoes) sem perfil nem
 *   diagnóstico MoE/HC. Troca dois lançamentos (expandir_embedding,
 *   hc_normar_zerando_contadores<false>) por um e retira a releitura do resíduo F32 [M][4][2560] pela norma.
 *   Bits iguais por construção: o valor expandido é a mesma expressão de expandir_embedding; a norma segue a ordem
 *   de hc_normar_ramo<false, 256> (d = t + 256e com e crescente, soma_wave32, oito parciais somadas 0..7 a partir
 *   de 0, rsqrtf(s/2560 + EPS) e f32_para_bf16((v·rr)·(1 + w))). Como os quatro ramos recebem o mesmo valor
 *   expandido, a soma dos quadrados de cada ramo é a mesma sequência de operações, calculada uma vez por token.
 *   A paridade física fica a cargo do focal (comparação palavra a palavra com a rota original no mesmo bloco).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include "entrada_prefill.h"
#include "auxiliares_prefill.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/** @llmdoc Threads por CTA da expansão normada: as 256 threads virtuais do hc_normar_ramo<·,256>. */
constexpr uint32_t THREADS_ENTRADA_NORMADA = 256;

/**
 * Expande uma linha de embedding aos quatro ramos HC e grava a norma HC da atenção da camada 0 dessa linha.
 * @param entrada tokens, tabela INT8, escalas, resíduo [M][4][2560] F32, comprimentos e posição inicial
 * @param pesoNorma peso Gemma [4][2560] F32 da norma HC da atenção da camada 0
 * @param normado saída BF16 [M][4][2560]
 * @param contadores contadores split-K do HC baixo que o stream lança logo depois, zerados pelo CTA 0
 * @param quantidadeContadores quantos contadores zerar
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Grade (M), 256 threads; a thread t trata as colunas d = t + 256e (e = 0..9) dos quatro ramos do token
 *   blockIdx.x. O valor é bf16_para_f32(f32_para_bf16(__fmul_rn(float(q), escala))), a expressão de
 *   expandir_embedding, gravado nos quatro ramos do resíduo. A soma dos quadrados acumula s += v·v em e crescente a
 *   partir de 0, reduz por soma_wave32 e soma as oito parciais de onda na ordem 0..7 a partir de 0, como
 *   hc_normar_ramo<false, 256>; rsqrtf(s/2560 + EPS) é comum aos quatro ramos porque os quatro valores são iguais.
 *   Os contadores são zerados pelo CTA 0 com store atômico relaxado de escopo agent, como na norma substituída; a
 *   fronteira de kernel no mesmo stream os publica ao HC baixo. A thread 0 publica o comprimento da linha.
 *   A thread lê os seus dez bytes do embedding (ou BF16 multimodais) para registradores antes da gravação
 *   do resíduo, e após __syncthreads() carrega pesoNorma (__restrict__) fatiado por ramo em peso_r[POR] antes das
 *   gravações em normado (__restrict__), reduzindo a pressão de ~98 para ~92 VGPRs (16 ondas/SIMD, Onda 9B P9.3). O HOST
 *   já exige todos os spans gravados disjuntos de todos os lidos (enfileirar_entrada_normada); os mesmos bytes e os
 *   mesmos F32 entram nas mesmas expressões, na mesma ordem: bits iguais por construção.
 *   Candidata K13b: o kernel é template de RESIDUO_RAMO_UNICO; a instância verdadeira grava o
 *   resíduo só no ramo 0 (o executor só a pede quando o único leitor é a norma aos pares da camada 0, que lê o ramo 0
 *   para os quatro); a soma dos quadrados e o normado dos quatro ramos não mudam, porque já vinham de v[e].
 *   Linha de imagem (origem por slot não negativa, uniforme no CTA): a thread lê os seus dez BF16 do vetor no lugar dos
 *   dez INT8 da tabela, antes da primeira gravação, e v[e] = bf16_para_f32 do vetor; o resto (resíduo, soma dos
 *   quadrados, norma e normado) é o mesmo código sobre v. Na linha de texto v[e], a ordem da soma e as gravações são
 *   as de antes: só a ordem textual dos laços mudou (todas as cargas antes de todas as gravações, como já exigia).
 */
template <bool RESIDUO_RAMO_UNICO>
__global__ void __launch_bounds__(THREADS_ENTRADA_NORMADA)
__attribute__((amdgpu_waves_per_eu(16, 16)))
expandir_embedding_normar_HC(
    const EntradaPrefill entrada, const float* __restrict__ pesoNorma, uint16_t* __restrict__ normado,
    uint32_t* __restrict__ contadores, uint32_t quantidadeContadores) {
    using f3_qsahc::HIDDEN;
    using f3_qsahc::HC;
    // Ramos do resíduo gravados: os quatro, ou só o ramo 0 na entrada em ramo único.
    constexpr int RAMOS_RESIDUO_GRAVADOS = RESIDUO_RAMO_UNICO ? 1 : HC;
    constexpr int POR = HIDDEN / int(THREADS_ENTRADA_NORMADA);
    static_assert(POR * int(THREADS_ENTRADA_NORMADA) == HIDDEN && HC == 4,
                  "the 256 virtual threads of hc_normar_ramo<·,256> over four branches of 2560");
    const uint32_t linha = blockIdx.x;
    const int t = int(threadIdx.x);
    if (linha == 0)
        for (uint32_t i = uint32_t(t); i < quantidadeContadores; i += THREADS_ENTRADA_NORMADA)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int32_t origem = entrada.origemPorSlot ?
        entrada.origemPorSlot[entrada.slotPrimeiraLinha + int32_t(linha)] : -1;
    const size_t base = size_t(linha) * HC * HIDDEN;
    __shared__ float parciais[8];
    float v[POR];
    float s = 0.0f;
    if (origem >= 0) {
        const uint16_t* __restrict__ vetor = entrada.vetores + uint64_t(origem) * uint64_t(HIDDEN);
        uint16_t brutos[POR];
#pragma unroll
        for (int e = 0; e < POR; ++e) brutos[e] = vetor[t + 256 * e];
#pragma unroll
        for (int e = 0; e < POR; ++e) v[e] = f3_qsahc::bf16_para_f32(brutos[e]);
    } else {
        const uint64_t token = uint64_t(entrada.tokens[linha]);
        const int8_t* __restrict__ peso = entrada.peso + token * uint64_t(HIDDEN);
        const float escala = entrada.escala[token];
        int8_t quantizados[POR];
#pragma unroll
        for (int e = 0; e < POR; ++e) quantizados[e] = peso[t + 256 * e];
#pragma unroll
        for (int e = 0; e < POR; ++e)
            v[e] = f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(quantizados[e]), escala)));
    }
    float* __restrict__ const residuo = entrada.residuo;
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
#pragma unroll
        for (int r = 0; r < RAMOS_RESIDUO_GRAVADOS; ++r)
            residuo[base + size_t(r) * HIDDEN + d] = v[e];
        s += v[e] * v[e];
    }
    s = f3_qsahc::soma_wave32(s);
    if ((t & 31) == 0) parciais[t >> 5] = s;
    __syncthreads();
    float soma = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) soma += parciais[w];
    const float rr = rsqrtf(soma / float(HIDDEN) + f3_qsahc::EPS);
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float peso_r[POR];
        __builtin_amdgcn_sched_barrier(0);  // um ramo por vez: sem ela os endereços dos quatro passam de 96 VGPRs
#pragma unroll
        for (int e = 0; e < POR; ++e) peso_r[e] = pesoNorma[r * HIDDEN + t + 256 * e];
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = t + 256 * e;
            normado[base + size_t(r) * HIDDEN + d] = f3_qsahc::f32_para_bf16(v[e] * rr * (1.0f + peso_r[e]));
        }
    }
    if (t == 0) entrada.comprimentos[linha] = entrada.posicao + int32_t(linha);
}

/**
 * Enfileira a expansão do embedding com a norma HC da atenção da camada 0 fundida.
 * @param entrada ponteiros de device da entrada, com residuo igual a norma.x
 * @param bytesTokens capacidade do vetor de IDs
 * @param bytesPeso capacidade da tabela de embedding
 * @param bytesEscala capacidade do vetor de escalas
 * @param bytesResiduo capacidade do resíduo HC
 * @param bytesComprimentos capacidade das posições absolutas
 * @param norma x (o mesmo resíduo da entrada), w_norma da atenção da camada 0 e normado; y_bloco, inject, x_saida e
 *   carimbos nulos
 * @param capacidades capacidades reais dos spans HC
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @param residuoRamoUnico grava o resíduo só no ramo 0 (candidata K13b); o chamador tem de
 *   passar o mesmo valor à norma combinada da camada 0 (enfileirar_norma), a única leitora desse resíduo
 * @return void
 * @throws std::runtime_error contrato da entrada ou da norma inválido, span gravado sobreposto a outro span ou erro
 *   imediato de lançamento
 * @llmdoc Ocupa o lugar de enfileirar_entrada seguido de enfileirar_norma<false> da camada 0, sem nenhum lançamento
 *   entre os dois no stream original. Reusa conferir_entrada e conferir_norma<false>; a disjunção cobre todo span
 *   gravado (resíduo, normado, comprimentos e contadores) contra todos os demais, lidos ou gravados (inclusive a
 *   origem por slot e os vetores da entrada multimodal, quando presentes), porque um CTA
 *   grava a sua linha enquanto outros ainda leem tokens, tabela, escalas e peso da norma. Não sincroniza nem aloca.
 *   residuoRamoUnico escolhe a instância de
 *   expandir_embedding_normar_HC; a disjunção conferida continua a do resíduo inteiro.
 */
inline void enfileirar_entrada_normada(const EntradaPrefill& entrada, uint64_t bytesTokens, uint64_t bytesPeso,
    uint64_t bytesEscala, uint64_t bytesResiduo, uint64_t bytesComprimentos, const f3_qsahc::ParamHCNorma& norma,
    const CapacidadesHC& capacidades, uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores,
    hipStream_t stream, bool residuoRamoUnico) {
    conferir_entrada(entrada, bytesTokens, bytesPeso, bytesEscala, bytesResiduo, bytesComprimentos);
    const uint32_t m = entrada.quantidade;
    conferir_norma<false>(norma, m, capacidades);
    if (norma.x != entrada.residuo || norma.y_bloco || norma.inject || norma.x_saida || norma.carimbos ||
        !contadoresHCBaixo || !quantidadeContadores)
        throw std::runtime_error("normed input: norm without the input residual, with combination fields or without counters");
    const uint64_t residuo = multiplicar_bytes(m, dimensoes_modelo::HC_LARGURA * 4);
    const struct { const void* inicio; uint64_t bytes; } spans[] = {
        {entrada.tokens, multiplicar_bytes(m, 8)},
        {entrada.peso, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO},
        {entrada.escala, uint64_t(dimensoes_modelo::VOCABULARIO) * 4}, {norma.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {entrada.origemPorSlot ? entrada.origemPorSlot + entrada.slotPrimeiraLinha : nullptr, multiplicar_bytes(m, 4)},
        {entrada.vetores, multiplicar_bytes(entrada.linhasVetores, dimensoes_modelo::OCULTO * 2)},
        {entrada.residuo, residuo}, {norma.normado, multiplicar_bytes(m, dimensoes_modelo::HC_LARGURA * 2)},
        {entrada.comprimentos, multiplicar_bytes(m, 4)},
        {contadoresHCBaixo, uint64_t(quantidadeContadores) * sizeof(uint32_t)}};
    constexpr size_t PRIMEIRO_GRAVADO = 6;
    for (size_t i = PRIMEIRO_GRAVADO; i < std::size(spans); ++i)
        for (size_t j = 0; j < std::size(spans); ++j)
            if (i != j && intervalos_sobrepostos(spans[i].inicio, spans[i].bytes, spans[j].inicio, spans[j].bytes))
                throw std::runtime_error("normed input: written span overlaps another span");
    if (residuoRamoUnico)
        hipLaunchKernelGGL((expandir_embedding_normar_HC<true>), dim3(m), dim3(THREADS_ENTRADA_NORMADA), 0, stream,
                           entrada, norma.w_norma, norma.normado, contadoresHCBaixo, quantidadeContadores);
    else
        hipLaunchKernelGGL((expandir_embedding_normar_HC<false>), dim3(m), dim3(THREADS_ENTRADA_NORMADA), 0, stream,
                           entrada, norma.w_norma, norma.normado, contadoresHCBaixo, quantidadeContadores);
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("normed prefill input: ") + hipGetErrorString(erro));
}

}  // namespace megakernel::prefill_grande
