/**
 * Adaptadores dos auxiliares HC existentes para o prefill grande do Ryzen 395.
 *
 * Responsabilidades:
 * - admitir os spans de resíduos, norma e injeção antes do lançamento;
 * - enfileirar a primitiva HC já usada pelo porte, sem duplicar sua aritmética;
 * - zerar, na mesma norma, os contadores split-K do HC baixo que vem logo depois (sai o hipMemsetAsync);
 * - fundir a soma das parcelas MoE, a combinação HC e a norma HC seguinte num kernel só, sem gravar a saída F32 do
 *   MoE nem reler o resíduo novo da DRAM;
 * - preservar a ordem de um único stream sem sincronizações entre operadores;
 * - adiar o resíduo da atenção para a combinação MoE: a norma da atenção não grava x' e guarda só os fatores da
 *   injeção, e a combinação refaz x' em registrador a partir de x, da saída da atenção e desses fatores, gravando o
 *   resíduo novo no lugar de x;
 * - antecipar as cargas de peso das duas normas HC de um despacho por bloco (esta norma sem combinação e a entrada
 *   normada de entrada_norma_fundida.h);
 * - oferecer a instância da norma aos pares que lê o resíduo da entrada só do ramo 0 (candidata K13b).
 *
 * @package megakernel.prefill_grande
 * @llmdoc O eixo M do kernel HC é o eixo y da grade e independe do limite das
 *   recorrências GDN. A norma mantém as mesmas oito somas de wave da primitiva.
 *   A extensão a M grande ainda exige validação GPU; este adaptador não a aprova.
 *   A zeragem dos contadores dentro da norma só vale com os contadores disjuntos de todo span que a norma lê ou
 *   grava; enfileirar_norma confere isso no HOST e lança se não for. A combinação fundida
 *   (combinar_parcelas_normar_HC) tem a mesma aritmética da sequência que substitui e a mesma exigência de disjunção.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include "contrato_prefill.h"
#include "../f3_qsahc/qsahc_device.h"
#include "../f4_moe_grande/reducao.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/** @llmdoc Capacidades em bytes dos buffers fornecidos pelo chamador, sem alocação implícita. */
struct CapacidadesHC {
    uint64_t residuo;
    uint64_t saidaBloco;
    uint64_t injecao;
    uint64_t novoResiduo;
    uint64_t norma;
    uint64_t normado;
};

/**
 * Confere a ligação da norma HC antes de capturá-la no stream.
 * @tparam COMBINAR aplica o resíduo do operador anterior quando verdadeiro
 * @param parametros ponteiros da primitiva existente
 * @param tokens linhas do bloco externo
 * @param capacidades bytes efetivamente reservados por ponteiro
 * @return void
 * @throws std::runtime_error forma inválida, ponteiro nulo ou capacidade insuficiente
 * @llmdoc Não desreferencia memória device. Capacidades não utilizadas pelo modo
 *   sem combinação podem ser zero. O chamador garante spans não graváveis sem
 *   sobreposição com saídas, salvo resíduo in-place aceito pela própria primitiva.
 */
template <bool COMBINAR>
inline void conferir_norma(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
                          const CapacidadesHC& capacidades) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t normado = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2);
    if (!parametros.x || !parametros.w_norma || !parametros.normado ||
        capacidades.residuo < residuo || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < normado)
        throw std::runtime_error("buffers da norma HC ausentes ou curtos");
    if (parametros.carimbos)
        throw std::runtime_error("norma de produção do prefill não admite carimbos sem capacidade explícita");
    if constexpr (COMBINAR) {
        if (!parametros.y_bloco || !parametros.inject || !parametros.x_saida ||
            capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
            capacidades.injecao < multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4) ||
            capacidades.novoResiduo < residuo)
            throw std::runtime_error("buffers da combinação HC ausentes ou curtos");
    }
}

/**
 * Norma HC do prefill (f3_qsahc::hc_normar_ramo<COMBINAR, 256>) que também zera os contadores do HC baixo seguinte.
 * @tparam COMBINAR aplica a combinação residual antes da norma
 * @param p parâmetros da primitiva (ver f3_qsahc::ParamHCNorma)
 * @param contadores contadores de chegada split-K do HC baixo que o stream lança logo depois desta norma
 * @param quantidadeContadores quantos contadores zerar (um por ladrilho do HC baixo)
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Mesmo corpo do f3_qsahc::hc_normar<COMBINAR> (carimbos, LDS de 8 parciais, hc_normar_ramo<·,256>), com
 *   uma gravação atômica relaxada de 0 por contador feita pelas threads do bloco (0,0), de 256 em 256. A fronteira de
 *   kernel no mesmo stream publica os zeros para o HC baixo, como fazia o hipMemsetAsync que esta norma substitui.
 *   A aritmética da norma e a ordem das somas não mudam; os contadores não são lidos aqui. Motivo: no runtime HIP
 *   do Windows o hipMemsetAsync fecha a submissão e a fila só envia a seguinte depois de a GPU terminar a norma
 *   (~0,44 ms de GPU parada por HC baixo nas filas das capturas 760/763).
 *   A instância sem combinação (a única desta norma na rota M2048, um despacho por bloco) chama hc_normar_ramo com
 *   PESOS_ANTECIPADOS: os dez w_norma da thread saem antes da barreira, em vez de um depois de cada gravação BF16 do
 *   normado. enfileirar_norma exige w_norma disjunto de normado.
 */
template <bool COMBINAR>
__global__ void __launch_bounds__(256, 1) hc_normar_zerando_contadores(const f3_qsahc::ParamHCNorma p,
    uint32_t* contadores, uint32_t quantidadeContadores) {
    f3_qsahc::carimbar_inicio(p.carimbos);
    if (blockIdx.x == 0 && blockIdx.y == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += 256)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float parciais[8];
    constexpr bool PESOS_ANTECIPADOS = !COMBINAR;
    f3_qsahc::hc_normar_ramo<COMBINAR, 256, PESOS_ANTECIPADOS>(p, parciais, blockIdx.x, blockIdx.y);
    f3_qsahc::carimbar_fim(p.carimbos);
}

/**
 * Indica se dois intervalos de bytes do device se sobrepõem.
 * @param a início do primeiro
 * @param bytesA extensão do primeiro
 * @param b início do segundo
 * @param bytesB extensão do segundo
 * @return bool verdadeiro se houver ao menos um byte comum
 * @throws Não lança.
 * @llmdoc Intervalos semiabertos; ponteiro nulo ou extensão zero nunca sobrepõe.
 */
inline bool intervalos_sobrepostos(const void* a, uint64_t bytesA, const void* b, uint64_t bytesB) {
    if (!a || !b || !bytesA || !bytesB) return false;
    const uint64_t inicioA = reinterpret_cast<uintptr_t>(a), inicioB = reinterpret_cast<uintptr_t>(b);
    return inicioA < somar_bytes(inicioB, bytesB) && inicioB < somar_bytes(inicioA, bytesA);
}

/**
 * Fator da injeção HC de um ramo.
 * @param logit logit da injeção do ramo
 * @return 2*sigmoid(logit/4) em F32
 * @throws Não lança.
 * @llmdoc Fonte única do fator de combinar_HC_prefill e de combinar_parcelas_normar_HC: a mesma expressão nos dois
 *   kernels. Mesma expansão de expf e da divisão que o hc_normar_ramo<true> do f3_qsahc (ISA conferido na r45).
 */
__device__ __forceinline__ float fator_injecao_HC(float logit) {
    return 2.0f / (1.0f + expf(-logit * 0.25f));
}

/**
 * Combina e normaliza dois ramos HC que leem a mesma projeção F32.
 * @param p Bancos canônicos de projeção, resíduo, injeção, pesos e normado.
 * @param contadores Contadores split-K do HC baixo consumidor.
 * @param quantidadeContadores Quantidade de contadores reservados.
 * @return Nada.
 * @throws Não lança no dispositivo; o mesmo lançador valida forma e bancos.
 * @llmdoc Cada CTA calcula dois ramos consecutivos, com 256 vias virtuais por
 *   ramo. Para cada e, a mesma projeção F32 alimenta as duas FMAs. Cada ramo
 *   preserva a ordem dos dez quadrados por via, a redução wave32 e a soma das
 *   oito parcelas em ordem crescente. A barreira RMS é comum aos dois ramos.
 *   Os contadores continuam exclusivos do CTA (0,0) e o stream publica tudo.
 *   A thread lê para registradores as suas dez projeções, os seus vinte x e os seus vinte w_norma (dois ramos × POR)
 *   antes da primeira gravação de x'. x_saida, x, y_bloco e w_norma são ponteiros sem garantia de disjunção no
 *   device: sem essa leitura antecipada explícita, o compilador não adiantaria as cargas de x e y sobre a gravação de
 *   x' anterior, nem as de w_norma sobre a gravação BF16 anterior do normado. Na rota produtiva x_saida e x são bancos distintos (outro e atual), w_norma é
 *   banco de pesos só de leitura, e cada posição de x e x_saida é lida e gravada só pela sua thread: com x_saida
 *   igual a x a ordem também não muda o resultado. Os mesmos F32 entram na mesma fmaf(projecao, fator, x), nas mesmas
 *   somas na mesma ordem e na mesma expressão valor · inversoRMS · (1 + w): bits iguais por construção.
 *   Candidata K13b: o kernel é template de RESIDUO_RAMO_UNICO; a instância verdadeira (só a
 *   chamada da camada 0 depois da expansão normada em ramo único) lê x do ramo 0 do token para os dois ramos da CTA
 *   (início do token e passo de ramo zero); a falsa é o corpo de sempre. x' continua gravado nos quatro ramos. A
 *   instância verdadeira exige x_saida disjunto de x (enfileirar_norma confere), porque a CTA dos ramos 2 e 3 lê o
 *   ramo 0 que a CTA dos ramos 0 e 1 grava quando x_saida é x.
 */
template <bool RESIDUO_RAMO_UNICO>
__global__ void __launch_bounds__(256, 1) hc_normar_reusando_projecao_pares(
    const f3_qsahc::ParamHCNorma p, uint32_t* contadores, uint32_t quantidadeContadores) {
    constexpr int RAMOS = 2;
    constexpr int LARGURA = f3_qsahc::HIDDEN;
    constexpr int VIAS = 256;
    constexpr int POR = LARGURA / VIAS;
    static_assert(f3_qsahc::HC == 4 && LARGURA == dimensoes_modelo::OCULTO);
    const int via = int(threadIdx.x), token = int(blockIdx.y), primeiroRamo = int(blockIdx.x) * RAMOS;
    f3_qsahc::carimbar_inicio(p.carimbos);
    if (blockIdx.x == 0 && blockIdx.y == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += VIAS)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float parciais[RAMOS][8];
    float valores[RAMOS][POR], fatores[RAMOS], somas[RAMOS] = {};
    const size_t inicio = (size_t(token) * f3_qsahc::HC + primeiroRamo) * LARGURA;
    // Na entrada em ramo único, x é lido do ramo 0 do token para os dois ramos da CTA: início do token, passo zero.
    const size_t inicioResiduo = RESIDUO_RAMO_UNICO ? size_t(token) * f3_qsahc::HC * LARGURA : inicio;
    constexpr int PASSO_RAMO_RESIDUO = RESIDUO_RAMO_UNICO ? 0 : LARGURA;
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo)
        fatores[ramo] = fator_injecao_HC(p.inject[token * f3_qsahc::HC + primeiroRamo + ramo]);
    float projecoes[POR], residuos[RAMOS][POR], pesos[RAMOS][POR];
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = via + VIAS * e;
        projecoes[e] = p.y_bloco[size_t(token) * LARGURA + d];
#pragma unroll
        for (int ramo = 0; ramo < RAMOS; ++ramo) residuos[ramo][e] = p.x[inicioResiduo + ramo * PASSO_RAMO_RESIDUO + d];
    }
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo)
#pragma unroll
        for (int e = 0; e < POR; ++e) pesos[ramo][e] = p.w_norma[(primeiroRamo + ramo) * LARGURA + via + VIAS * e];
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = via + VIAS * e;
#pragma unroll
        for (int ramo = 0; ramo < RAMOS; ++ramo) {
            const float valor = fmaf(projecoes[e], fatores[ramo], residuos[ramo][e]);
            p.x_saida[inicio + ramo * LARGURA + d] = valor;
            valores[ramo][e] = valor;
            somas[ramo] += valor * valor;
        }
    }
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo) {
        const float soma = f3_qsahc::soma_wave32(somas[ramo]);
        if ((via & 31) == 0) parciais[ramo][via >> 5] = soma;
    }
    __syncthreads();
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo) {
        float soma = 0.0f;
#pragma unroll
        for (int onda = 0; onda < 8; ++onda) soma += parciais[ramo][onda];
        const float inversoRMS = rsqrtf(soma / float(LARGURA) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = via + VIAS * e;
            const size_t indice = inicio + ramo * LARGURA + d;
            p.normado[indice] = f3_qsahc::f32_para_bf16(valores[ramo][e] * inversoRMS * (1.0f + pesos[ramo][e]));
        }
    }
    f3_qsahc::carimbar_fim(p.carimbos);
}


/**
 * Norma HC da combinação da atenção, aos pares de ramos, sem gravar o resíduo novo: adia o resíduo da atenção.
 * @param p x (resíduo antes da atenção), y_bloco (saída F32 da atenção), inject (logits da injeção da atenção),
 *   w_norma e normado; x_saida e carimbos não são usados
 * @param fatoresAtencao saída F32 [M][4] com o fator da injeção da atenção de cada ramo
 * @param contadores contadores split-K do HC baixo consumidor
 * @param quantidadeContadores quantidade de contadores reservados
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Mesmo corpo de hc_normar_reusando_projecao_pares menos a gravação de x' = fmaf(y, fator, x): o valor de
 *   cada posição é o mesmo F32, calculado em registrador e usado só pela norma, então o normado sai com os mesmos
 *   bits. A via 0 de cada CTA grava os fatores dos seus dois ramos, os mesmos F32 usados nas FMAs daqui, e
 *   combinar_residuo_adiado_normar_HC refaz x' = fmaf(y, fator, x) com os mesmos três operandos, então o x' que a
 *   combinação usa tem os bits do x' que esta norma deixaria de gravar. Some a gravação de 84 MB de x' por camada.
 *   Os vinte w_norma da thread (dois ramos × POR) vão para registradores antes da barreira, junto com as cargas de x
 *   e y: o compilador não poderia adiantar a carga de w_norma sobre a gravação BF16 anterior do normado (ponteiros
 *   sem garantia de disjunção no device) e cada uma das vinte gravações esperaria a ida ao L2 do peso seguinte. O HOST já exige w_norma e normado disjuntos
 *   (enfileirar_norma_adiando_residuo), e a expressão valor · inversoRMS · (1 + w) é a mesma, na mesma ordem, com o
 *   mesmo F32 de w: bits iguais por construção.
 */
__global__ void __launch_bounds__(256, 1) hc_normar_adiando_residuo_pares(
    const f3_qsahc::ParamHCNorma p, float* fatoresAtencao, uint32_t* contadores, uint32_t quantidadeContadores) {
    constexpr int RAMOS = 2;
    constexpr int LARGURA = f3_qsahc::HIDDEN;
    constexpr int VIAS = 256;
    constexpr int POR = LARGURA / VIAS;
    static_assert(f3_qsahc::HC == 4 && LARGURA == dimensoes_modelo::OCULTO);
    const int via = int(threadIdx.x), token = int(blockIdx.y), primeiroRamo = int(blockIdx.x) * RAMOS;
    if (blockIdx.x == 0 && blockIdx.y == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += VIAS)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ float parciais[RAMOS][8];
    float valores[RAMOS][POR], fatores[RAMOS], somas[RAMOS] = {};
    const size_t inicio = (size_t(token) * f3_qsahc::HC + primeiroRamo) * LARGURA;
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo)
        fatores[ramo] = fator_injecao_HC(p.inject[token * f3_qsahc::HC + primeiroRamo + ramo]);
    if (via == 0)
#pragma unroll
        for (int ramo = 0; ramo < RAMOS; ++ramo)
            fatoresAtencao[token * f3_qsahc::HC + primeiroRamo + ramo] = fatores[ramo];
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = via + VIAS * e;
        const float projecao = p.y_bloco[size_t(token) * LARGURA + d];
#pragma unroll
        for (int ramo = 0; ramo < RAMOS; ++ramo) {
            const float x_ant = __builtin_nontemporal_load(&p.x[inicio + ramo * LARGURA + d]);
            const float valor = fmaf(projecao, fatores[ramo], x_ant);
            valores[ramo][e] = valor;
            somas[ramo] += valor * valor;
        }
    }
    float pesos[RAMOS][POR];
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo)
#pragma unroll
        for (int e = 0; e < POR; ++e) pesos[ramo][e] = p.w_norma[(primeiroRamo + ramo) * LARGURA + via + VIAS * e];
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo) {
        const float soma = f3_qsahc::soma_wave32(somas[ramo]);
        if ((via & 31) == 0) parciais[ramo][via >> 5] = soma;
    }
    __syncthreads();
#pragma unroll
    for (int ramo = 0; ramo < RAMOS; ++ramo) {
        float soma = 0.0f;
#pragma unroll
        for (int onda = 0; onda < 8; ++onda) soma += parciais[ramo][onda];
        const float inversoRMS = rsqrtf(soma / float(LARGURA) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const int d = via + VIAS * e;
            const size_t indice = inicio + ramo * LARGURA + d;
            p.normado[indice] = f3_qsahc::f32_para_bf16(valores[ramo][e] * inversoRMS * (1.0f + pesos[ramo][e]));
        }
    }
}

/**
 * Enfileira norma HC e, opcionalmente, a combinação residual precedente, zerando os contadores do HC baixo seguinte.
 * @tparam COMBINAR aplica a combinação residual na mesma primitiva
 * @param parametros ponteiros de entrada e saída estáveis durante a execução
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois desta norma
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @param reusarProjecaoAosPares verdadeiro nos blocos/sub-blocos do recorte combinado (tokens >= 16 sem perfil nem
 *   diagnóstico MoE/HC)
 * @param residuoRamoUnico verdadeiro na norma combinada da camada 0 depois da expansão normada que gravou só o ramo 0
 *   do resíduo (candidata K13b)
 * @return void
 * @throws std::runtime_error contrato inválido, contadores ausentes ou sobrepostos a um span da norma, w_norma
 *   sobreposto ao normado sem combinação, ou erro imediato de lançamento HIP
 * @throws std::logic_error residuoRamoUnico fora da norma combinada aos pares, ou com x_saida sobreposto a x
 * @llmdoc Grade (4,M), 256 threads, o mesmo corpo de f3_qsahc::hc_normar. Os contadores precisam ser disjuntos de
 *   x, y_bloco, inject, x_saida e normado (a norma os lê/grava enquanto o bloco (0,0) zera os contadores); a prova
 *   do plano por fases está em hc-baixo-prefill-r3/testes/prova_disjuncao.cpp. Não sincroniza nem aloca; verificar
 *   erros assíncronos na fronteira do bloco antes de publicar tokens ou estado de host.
 *   residuoRamoUnico escolhe a instância de
 *   hc_normar_reusando_projecao_pares que lê o ramo 0; ele só vale onde essa norma aos pares é a que roda (os ramos
 *   1 a 3 do resíduo não foram gravados) e com x_saida disjunto de x.
 */
template <bool COMBINAR>
inline void enfileirar_norma(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
                            const CapacidadesHC& capacidades, uint32_t* contadoresHCBaixo,
                            uint32_t quantidadeContadores, hipStream_t stream,
                            [[maybe_unused]] bool reusarProjecaoAosPares = false, bool residuoRamoUnico = false) {
    conferir_norma<COMBINAR>(parametros, tokens, capacidades);
    if (!contadoresHCBaixo || !quantidadeContadores)
        throw std::runtime_error("contadores do HC baixo ausentes na norma");
    const uint64_t bytesContadores = uint64_t(quantidadeContadores) * sizeof(uint32_t);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    if (intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.x, residuo) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.normado,
                               multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2)) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.y_bloco,
                               multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.inject,
                               multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4)) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.x_saida, residuo) ||
        intervalos_sobrepostos(contadoresHCBaixo, bytesContadores, parametros.w_norma,
                               dimensoes_modelo::HC_LARGURA * 4))
        throw std::runtime_error("contadores do HC baixo sobrepõem um span da norma HC");
    if (!COMBINAR &&
        intervalos_sobrepostos(parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4, parametros.normado,
                               multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2)))
        throw std::runtime_error("norma HC com pesos antecipados: w_norma sobrepõe o normado");
    if (residuoRamoUnico && !(COMBINAR && tokens >= 16 && reusarProjecaoAosPares))
        throw std::logic_error("resíduo da entrada em ramo único sem a norma combinada aos pares que o lê (K13b)");
    if (residuoRamoUnico && intervalos_sobrepostos(parametros.x, residuo, parametros.x_saida, residuo))
        throw std::logic_error("resíduo da entrada em ramo único com x_saida sobreposto a x (K13b)");
    if (COMBINAR && tokens >= 16 && reusarProjecaoAosPares) {
        if (residuoRamoUnico)
            hipLaunchKernelGGL((hc_normar_reusando_projecao_pares<true>), dim3(2, tokens), dim3(256), 0, stream,
                               parametros, contadoresHCBaixo, quantidadeContadores);
        else
            hipLaunchKernelGGL((hc_normar_reusando_projecao_pares<false>), dim3(2, tokens), dim3(256), 0, stream,
                               parametros, contadoresHCBaixo, quantidadeContadores);
    } else
    {
        hipLaunchKernelGGL((hc_normar_zerando_contadores<COMBINAR>), dim3(dimensoes_modelo::HC_RAMOS, tokens), dim3(256),
                           0, stream,
                           parametros, contadoresHCBaixo, quantidadeContadores);
    }
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("lançamento da norma HC do prefill: ") + hipGetErrorString(erro));
}

/** @llmdoc Intervalo de bytes de um banco device lido ou gravado por um kernel das fusões de resíduo e normas. */
struct IntervaloFusaoHC {
    const void* inicio;
    uint64_t bytes;
};

/**
 * Exige intervalos dois a dois disjuntos e não nulos.
 * @param intervalos bancos do lançamento
 * @param quantidade quantos intervalos
 * @param onde nome do lançamento para a mensagem
 * @return void
 * @throws std::runtime_error ponteiro nulo ou dois intervalos com um byte comum
 * @llmdoc Mais estrito que a disjunção da combinação fundida do controle: também os lidos entre si, o que o plano
 *   por fases garante para todos os bancos destes lançamentos.
 */
inline void exigir_intervalos_disjuntos(const IntervaloFusaoHC* intervalos, size_t quantidade, const char* onde) {
    for (size_t i = 0; i < quantidade; ++i) {
        if (!intervalos[i].inicio || !intervalos[i].bytes)
            throw std::runtime_error(std::string(onde) + ": ponteiro ausente");
        for (size_t j = 0; j < i; ++j)
            if (intervalos_sobrepostos(intervalos[i].inicio, intervalos[i].bytes, intervalos[j].inicio, intervalos[j].bytes))
                throw std::runtime_error(std::string(onde) + ": bancos sobrepostos");
    }
}

/**
 * Enfileira a norma HC da combinação da atenção que adia o resíduo da atenção, zerando os contadores do HC baixo.
 * @param parametros x, y_bloco, inject, w_norma e normado; x_saida e carimbos têm de ser nulos
 * @param fatoresAtencao destino F32 [M][4] dos fatores da injeção da atenção
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans HC
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @return void
 * @throws std::runtime_error ponteiro ausente ou indevido, capacidade curta, bancos sobrepostos ou erro imediato de
 *   lançamento
 * @llmdoc Grade (2, M) e 256 threads, como hc_normar_reusando_projecao_pares. Exige todos os bancos dois a dois
 *   disjuntos. Quem chama tem de enfileirar combinar_residuo_adiado_normar_HC na mesma camada, com os mesmos x, y e
 *   fatores vivos até lá.
 */
inline void enfileirar_norma_adiando_residuo(const f3_qsahc::ParamHCNorma& parametros, float* fatoresAtencao,
    uint32_t tokens, const CapacidadesHC& capacidades, uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores,
    hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t injecao = multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4);
    if (parametros.x_saida || parametros.carimbos || !quantidadeContadores)
        throw std::runtime_error("norma adiada do prefill: x_saida ou carimbos não nulos ou contadores vazios");
    if (capacidades.residuo < residuo ||
        capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
        capacidades.injecao < injecao || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2))
        throw std::runtime_error("norma adiada do prefill: buffers HC curtos");
    const IntervaloFusaoHC intervalos[] = {
        {parametros.x, residuo}, {parametros.y_bloco, multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)},
        {parametros.inject, injecao}, {parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {parametros.normado, multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2)}, {fatoresAtencao, injecao},
        {contadoresHCBaixo, uint64_t(quantidadeContadores) * sizeof(uint32_t)}};
    exigir_intervalos_disjuntos(intervalos, std::size(intervalos), "norma adiada do prefill");
    hipLaunchKernelGGL(hc_normar_adiando_residuo_pares, dim3(2, tokens), dim3(256), 0, stream,
                       parametros, fatoresAtencao, contadoresHCBaixo, quantidadeContadores);
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("norma adiada do prefill: ") + hipGetErrorString(erro));
}

/**
 * Combina um resíduo HC sem calcular uma norma que não terá consumidor.
 * @param parametros resíduos, saída do bloco e logits da injeção
 * @param elementos elementos F32 dos quatro ramos
 * @return void
 * @throws Não lança no device; a fronteira HIP confere o lançamento.
 * @llmdoc Mesmo fmaf de hc_normar_ramo<true>: x+y*2*sigmoid(inject/4).
 */
static __global__ void combinar_HC_prefill(f3_qsahc::ParamHCNorma parametros, uint64_t elementos) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elementos) return;
    const uint64_t token = i / dimensoes_modelo::HC_LARGURA;
    const uint32_t ramo = uint32_t(i / dimensoes_modelo::OCULTO) & 3u;
    const float fator = fator_injecao_HC(parametros.inject[token * dimensoes_modelo::HC_RAMOS + ramo]);
    parametros.x_saida[i] = fmaf(parametros.y_bloco[token * dimensoes_modelo::OCULTO + i % dimensoes_modelo::OCULTO],
                                 fator, parametros.x[i]);
}

/** @llmdoc Threads da CTA de combinar_parcelas_normar_HC: as 256 threads virtuais do hc_normar_ramo<·,256>. */
constexpr uint32_t THREADS_COMBINACAO_FUNDIDA = 256;
/**
 * @llmdoc Ondas por SIMD de combinar_parcelas_normar_HC e combinar_residuo_adiado_normar_HC, mínimo e máximo do
 *   amdgpu_waves_per_eu: 16 ondas/SIMD impõem o teto físico de 96 VGPRs no gfx1151. Com o carregamento de w_norma
 *   fatiado por ramo (peso_r[POR], 10 VGPRs no Flash-Next e 8 no Qwen4, em vez de 40 simultâneos sobrepostos a
 *   v[4][POR]), os dois kernels compilam com folga abaixo de 96 VGPRs (71/77 VGPRs no Flash-Next, 58/63 VGPRs no Qwen4,
 *   0 B/lane de spill), e usam acessos não temporais em RESIDUO_A para preservar p.normado no MALL de 32 MB.
 */
constexpr int ONDAS_SIMD_COMBINACAO_FUNDIDA = 16;

/**
 * Soma das parcelas MoE + combinação HC + norma HC seguinte de um token, num kernel só.
 * @param p x (resíduo atual), inject, x_saida (resíduo novo), w_norma (peso da norma seguinte) e normado; y_bloco e
 *   carimbos não são lidos
 * @param linhas mapa token para linha compacta [M][11] do agrupamento MoE
 * @param parcelas parcelas F32 [11M][2560] da redução MoE
 * @param erro latch de erro de dado do MoE
 * @param contadores contadores split-K do HC baixo do misturador seguinte, zerados pelo bloco 0
 * @param quantidadeContadores quantos contadores zerar
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Grade (M), 256 threads; a thread t trata as colunas d = t + 256e (e = 0..9) dos 4 ramos do token
 *   blockIdx.x. Bits iguais à sequência combinar_parcelas → combinar_HC_prefill → hc_normar_ramo<false,256> da
 *   norma seguinte: y = moe_grande::somar_parcelas (a mesma função de combinar_parcelas), resíduo novo =
 *   fmaf(y, fator_injecao_HC(inject), x) (o mesmo de combinar_HC_prefill), e por ramo a norma com a ordem do
 *   hc_normar_ramo: quadrados em e crescente a partir de 0, soma_wave32, parciais das 8 waves somadas 0..7 a partir
 *   de 0, rsqrtf(s/2560 + EPS) e f32_para_bf16((v·rr)·(1 + w)). O valor do resíduo novo é o mesmo F32 que a norma
 *   antiga relia da DRAM. As cargas de parcelas, x (não temporal) e inject vêm antes da primeira gravação não temporal
 *   em x_saida (__restrict__), e após __syncthreads() os pesos w_norma (__restrict__) são carregados por ramo em
 *   peso_r[POR] antes das gravações em normado (__restrict__) daquele ramo; a disjunção entre todos os spans gravados
 *   e lidos é exigida no HOST por enfileirar_combinacao_parcelas_normar_HC. O mapa
 *   e as parcelas são __restrict__: o mapa é uniforme no bloco e vira carga escalar. Com o latch de erro ligado não
 *   grava resíduo nem normado, como combinar_parcelas não grava a saída; os contadores são zerados antes do teste do latch, como na norma que este kernel substitui. Parcelas,
 *   mapa, x, inject, w_norma, x_saida, normado e contadores têm de ser disjuntos (o HOST confere). y é lido do
 *   acumulador [M][2560] no começo de parcelas, onde calcular_reducao já deixou o valor de somar_parcelas de cada
 *   coluna; o mapa não é lido.
 */
static __global__ void __launch_bounds__(THREADS_COMBINACAO_FUNDIDA)
__attribute__((amdgpu_waves_per_eu(ONDAS_SIMD_COMBINACAO_FUNDIDA, ONDAS_SIMD_COMBINACAO_FUNDIDA)))
combinar_parcelas_normar_HC(
    const f3_qsahc::ParamHCNorma p, const uint32_t* __restrict__ linhas, const float* __restrict__ parcelas,
    const uint32_t* erro, uint32_t* contadores, uint32_t quantidadeContadores) {
    using f3_qsahc::HIDDEN;
    using f3_qsahc::HC;
    constexpr int POR = HIDDEN / int(THREADS_COMBINACAO_FUNDIDA);
    static_assert(POR * int(THREADS_COMBINACAO_FUNDIDA) == HIDDEN && THREADS_COMBINACAO_FUNDIDA == 256,
                  "as threads virtuais do hc_normar_ramo<·,256>");
    if (blockIdx.x == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += THREADS_COMBINACAO_FUNDIDA)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (*erro) return;
    __shared__ float parciais[HC][8];
    const uint32_t m = blockIdx.x;
    const int t = int(threadIdx.x);
    float y[POR];
    (void)linhas;
#pragma unroll
    for (int e = 0; e < POR; ++e) y[e] = parcelas[size_t(m) * moe_grande::OCULTO + t + 256 * e];
    float v[HC][POR];
#pragma unroll
    for (int r = 0; r < HC; ++r)
#pragma unroll
        for (int e = 0; e < POR; ++e)
            v[r][e] = __builtin_nontemporal_load(&p.x[(size_t(m) * HC + r) * HIDDEN + t + 256 * e]);
    float fator[HC];
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float logit = p.inject[m * HC + r];
        // O logit é uniforme no bloco: sem isto o compilador faz a expansão do expf na SALU (s_mul_f32, s_fmamk_f32,
        // s_rndne_f32...), e combinar_HC_prefill, que esta fusão substitui, a faz na VALU. Em VGPR a cadeia é a
        // mesma, instrução a instrução.
        asm volatile("" : "+v"(logit));
        fator[r] = fator_injecao_HC(logit);
    }
    float* __restrict__ const x_saida = p.x_saida;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const size_t base = (size_t(m) * HC + r) * HIDDEN;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            v[r][e] = fmaf(y[e], fator[r], v[r][e]);
            __builtin_nontemporal_store(v[r][e], &x_saida[base + t + 256 * e]);
            s += v[r][e] * v[r][e];
        }
        s = f3_qsahc::soma_wave32(s);
        if ((t & 31) == 0) parciais[r][t >> 5] = s;
    }
    __syncthreads();
    const float* __restrict__ const w_norma = p.w_norma;
    uint16_t* __restrict__ const normado = p.normado;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float peso_r[POR];
#pragma unroll
        for (int e = 0; e < POR; ++e) peso_r[e] = w_norma[r * HIDDEN + t + 256 * e];
        const size_t base = (size_t(m) * HC + r) * HIDDEN;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += parciais[r][w];
        const float rr = rsqrtf(s / float(HIDDEN) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e)
            normado[base + t + 256 * e] = f3_qsahc::f32_para_bf16(v[r][e] * rr * (1.0f + peso_r[e]));
    }
}

/**
 * Enfileira a combinação fundida (parcelas MoE + combinação HC + norma seguinte), zerando os contadores do HC baixo.
 * @param parametros x, inject, x_saida, w_norma (norma seguinte) e normado; y_bloco e carimbos têm de ser nulos
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans HC
 * @param linhas mapa token para linha compacta do agrupamento MoE [M][11]
 * @param parcelas parcelas F32 da redução MoE [11M][2560]
 * @param erro latch de erro de dado do MoE
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @return void
 * @throws std::runtime_error ponteiro ausente, capacidade curta, spans sobrepostos ou erro imediato de lançamento
 * @llmdoc Substitui combinar_parcelas + combinar_HC_prefill + hc_normar_zerando_contadores<false> da norma seguinte:
 *   a saída F32 [M][2560] do MoE não existe mais e o resíduo novo não é relido. As parcelas e o mapa têm de estar
 *   vivos até aqui no plano por fases (TEMP_MOE vivo em COMBINAR_MOE), e o normado e os contadores também (NORMADO e
 *   TEMP_HC em COMBINAR_MOE). Confere a disjunção de todo span lido ou gravado entre si (o x é lido inteiro por
 *   token antes de x_saida ser gravado, mas os bancos são distintos por contrato). Não sincroniza nem aloca.
 */
inline void enfileirar_combinacao_parcelas_normar_HC(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
    const CapacidadesHC& capacidades, const uint32_t* linhas, const float* parcelas, const uint32_t* erro,
    uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores, hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t normado = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2);
    const uint64_t injecao = multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4);
    const uint64_t bytesLinhas = multiplicar_bytes(tokens, uint64_t(moe_grande::PARCELAS) * 4);
    const uint64_t bytesParcelas = multiplicar_bytes(multiplicar_bytes(tokens, moe_grande::PARCELAS),
                                                     uint64_t(moe_grande::OCULTO) * 4);
    const uint64_t bytesContadores = uint64_t(quantidadeContadores) * sizeof(uint32_t);
    if (!parametros.x || !parametros.inject || !parametros.x_saida || !parametros.w_norma || !parametros.normado ||
        parametros.y_bloco || parametros.carimbos || !linhas || !parcelas || !erro || !contadoresHCBaixo ||
        !quantidadeContadores)
        throw std::runtime_error("combinação fundida do prefill: ponteiro ausente ou y_bloco/carimbos não nulos");
    if (capacidades.residuo < residuo || capacidades.novoResiduo < residuo || capacidades.injecao < injecao ||
        capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 || capacidades.normado < normado)
        throw std::runtime_error("combinação fundida do prefill: buffers HC curtos");
    const struct { const void* inicio; uint64_t bytes; } spans[] = {
        {parametros.x, residuo}, {parametros.inject, injecao}, {parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {linhas, bytesLinhas}, {parcelas, bytesParcelas}, {erro, sizeof(uint32_t)},
        {parametros.x_saida, residuo}, {parametros.normado, normado}, {contadoresHCBaixo, bytesContadores}};
    constexpr size_t PRIMEIRO_GRAVADO = 6;
    for (size_t i = PRIMEIRO_GRAVADO; i < std::size(spans); ++i)
        for (size_t j = 0; j < i; ++j)
            if (intervalos_sobrepostos(spans[i].inicio, spans[i].bytes, spans[j].inicio, spans[j].bytes))
                throw std::runtime_error("combinação fundida do prefill: span gravado sobrepõe outro span");
    hipLaunchKernelGGL(combinar_parcelas_normar_HC, dim3(tokens), dim3(THREADS_COMBINACAO_FUNDIDA), 0, stream,
                       parametros, linhas, parcelas, erro, contadoresHCBaixo, quantidadeContadores);
    const hipError_t erroHIP = hipGetLastError();
    if (erroHIP != hipSuccess)
        throw std::runtime_error(std::string("combinação fundida do prefill: ") + hipGetErrorString(erroHIP));
}

/**
 * Resíduo da atenção adiado + acumulador MoE + combinação HC + norma HC seguinte de um token, num kernel só.
 * @param p x (resíduo antes da atenção, regravado no lugar), y_bloco (saída F32 da atenção), inject (logits da
 *   injeção do MoE), x_saida (o mesmo endereço de x), w_norma (peso da norma seguinte) e normado; carimbos não é lido
 * @param fatoresAtencao fatores F32 [M][4] da injeção da atenção gravados por hc_normar_adiando_residuo_pares
 * @param parcelas acumulador F32 [M][2560] no começo da área de parcelas do MoE
 * @param erro latch de erro de dado do MoE
 * @param contadores contadores split-K do HC baixo do misturador seguinte, zerados pelo bloco 0
 * @param quantidadeContadores quantos contadores zerar
 * @return void
 * @throws Não lança no device; o HOST confere forma e disjunção antes do lançamento.
 * @llmdoc Grade (M), 256 threads e o mesmo amdgpu_waves_per_eu de combinar_parcelas_normar_HC; a thread t trata as
 *   colunas d = t + 256e (e = 0..9) dos 4 ramos do token. Primeiro refaz x' = fmaf(yAtencao, fatorAtencao, x), a
 *   mesma FMA com os mesmos três F32 da norma adiada (logo os bits do x' que o controle gravava em RESIDUO_B), e
 *   depois segue o corpo de combinar_parcelas_normar_HC com x' no lugar do resíduo relido: fmaf(yMoE, fator, x'),
 *   gravação não temporal do resíduo novo, quadrados em e crescente, soma_wave32, parciais 0..7, rsqrtf e
 *   f32_para_bf16 com w_norma (__restrict__) fatiado por ramo peso_r[POR] sobre normado (__restrict__). Todas as
 *   cargas não temporais de x de uma thread são cercadas por __builtin_amdgcn_sched_barrier(0) antes da primeira
 *   gravação não temporal em x_saida (que aponta para o mesmo banco x, único alias aceito, sem __restrict__ entre x e
 *   x_saida), e cada posição é lida e gravada só pela sua thread. Com o latch de erro ligado não grava resíduo nem normado,
 *   e os contadores são zerados antes do teste, como no controle.
 */
static __global__ void __launch_bounds__(THREADS_COMBINACAO_FUNDIDA)
__attribute__((amdgpu_waves_per_eu(ONDAS_SIMD_COMBINACAO_FUNDIDA, ONDAS_SIMD_COMBINACAO_FUNDIDA)))
combinar_residuo_adiado_normar_HC(
    const f3_qsahc::ParamHCNorma p, const float* __restrict__ fatoresAtencao, const float* __restrict__ parcelas,
    const uint32_t* erro, uint32_t* contadores, uint32_t quantidadeContadores) {
    using f3_qsahc::HIDDEN;
    using f3_qsahc::HC;
    constexpr int POR = HIDDEN / int(THREADS_COMBINACAO_FUNDIDA);
    static_assert(POR * int(THREADS_COMBINACAO_FUNDIDA) == HIDDEN && THREADS_COMBINACAO_FUNDIDA == 256,
                  "as threads virtuais do hc_normar_ramo<·,256>");
    if (blockIdx.x == 0)
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += THREADS_COMBINACAO_FUNDIDA)
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (*erro) return;
    __shared__ float parciais[HC][8];
    const uint32_t m = blockIdx.x;
    const int t = int(threadIdx.x);
    float y[POR], atencao[POR];
#pragma unroll
    for (int e = 0; e < POR; ++e) y[e] = parcelas[size_t(m) * moe_grande::OCULTO + t + 256 * e];
#pragma unroll
    for (int e = 0; e < POR; ++e) atencao[e] = p.y_bloco[size_t(m) * HIDDEN + t + 256 * e];
    float fatorAtencao[HC];
#pragma unroll
    for (int r = 0; r < HC; ++r) fatorAtencao[r] = fatoresAtencao[m * HC + r];
    float v[HC][POR];
#pragma unroll
    for (int r = 0; r < HC; ++r)
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            const float x_ant = __builtin_nontemporal_load(&p.x[(size_t(m) * HC + r) * HIDDEN + t + 256 * e]);
            v[r][e] = fmaf(atencao[e], fatorAtencao[r], x_ant);
        }
    __builtin_amdgcn_sched_barrier(0);
    float fator[HC];
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float logit = p.inject[m * HC + r];
        // Mesmo motivo de combinar_parcelas_normar_HC: a expansão do expf fica na VALU, como no controle.
        asm volatile("" : "+v"(logit));
        fator[r] = fator_injecao_HC(logit);
    }
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        const size_t base = (size_t(m) * HC + r) * HIDDEN;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < POR; ++e) {
            v[r][e] = fmaf(y[e], fator[r], v[r][e]);
            __builtin_nontemporal_store(v[r][e], &p.x_saida[base + t + 256 * e]);
            s += v[r][e] * v[r][e];
        }
        s = f3_qsahc::soma_wave32(s);
        if ((t & 31) == 0) parciais[r][t >> 5] = s;
    }
    __syncthreads();
    const float* __restrict__ const w_norma = p.w_norma;
    uint16_t* __restrict__ const normado = p.normado;
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float peso_r[POR];
#pragma unroll
        for (int e = 0; e < POR; ++e) peso_r[e] = w_norma[r * HIDDEN + t + 256 * e];
        const size_t base = (size_t(m) * HC + r) * HIDDEN;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += parciais[r][w];
        const float rr = rsqrtf(s / float(HIDDEN) + f3_qsahc::EPS);
#pragma unroll
        for (int e = 0; e < POR; ++e)
            normado[base + t + 256 * e] = f3_qsahc::f32_para_bf16(v[r][e] * rr * (1.0f + peso_r[e]));
    }
}

/**
 * Enfileira a combinação com o resíduo da atenção adiado, zerando os contadores do HC baixo seguinte.
 * @param parametros x (= x_saida), y_bloco (saída da atenção), inject (logits do MoE), w_norma (norma seguinte) e
 *   normado; carimbos tem de ser nulo
 * @param fatoresAtencao fatores da injeção da atenção gravados pela norma adiada da mesma camada
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans HC
 * @param parcelas área de parcelas do MoE, com o acumulador [M][2560] no começo
 * @param erro latch de erro de dado do MoE
 * @param contadoresHCBaixo contadores split-K do HC baixo que o chamador enfileira logo depois
 * @param quantidadeContadores quantidade de contadores (pelo menos 1)
 * @param stream stream único da cadeia de prefill
 * @return void
 * @throws std::runtime_error x_saida diferente de x, ponteiro ausente, capacidade curta, bancos sobrepostos ou erro
 *   imediato de lançamento
 * @llmdoc Ocupa o lugar de enfileirar_combinacao_parcelas_normar_HC na camada em que a norma adiada rodou. O resíduo
 *   novo é gravado exatamente sobre x (único alias aceito); os demais bancos, inclusive a área inteira de parcelas
 *   que o controle confere, são dois a dois disjuntos.
 */
inline void enfileirar_combinacao_residuo_adiado_normar_HC(const f3_qsahc::ParamHCNorma& parametros,
    const float* fatoresAtencao, uint32_t tokens, const CapacidadesHC& capacidades, const float* parcelas,
    const uint32_t* erro, uint32_t* contadoresHCBaixo, uint32_t quantidadeContadores, hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    const uint64_t residuo = multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 4);
    const uint64_t injecao = multiplicar_bytes(tokens, dimensoes_modelo::HC_RAMOS * 4);
    if (parametros.x_saida != parametros.x || parametros.carimbos || !quantidadeContadores)
        throw std::runtime_error("combinação adiada do prefill: x_saida diferente de x, carimbos ou contadores vazios");
    if (capacidades.residuo < residuo || capacidades.novoResiduo < residuo ||
        capacidades.saidaBloco < multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4) ||
        capacidades.injecao < injecao || capacidades.norma < dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.normado < multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2))
        throw std::runtime_error("combinação adiada do prefill: buffers HC curtos");
    const IntervaloFusaoHC intervalos[] = {
        {parametros.x, residuo}, {parametros.y_bloco, multiplicar_bytes(tokens, dimensoes_modelo::OCULTO * 4)},
        {fatoresAtencao, injecao}, {parametros.inject, injecao},
        {parametros.w_norma, dimensoes_modelo::HC_LARGURA * 4},
        {parcelas, multiplicar_bytes(multiplicar_bytes(tokens, moe_grande::PARCELAS), uint64_t(moe_grande::OCULTO) * 4)},
        {erro, sizeof(uint32_t)}, {parametros.normado, multiplicar_bytes(tokens, dimensoes_modelo::HC_LARGURA * 2)},
        {contadoresHCBaixo, uint64_t(quantidadeContadores) * sizeof(uint32_t)}};
    exigir_intervalos_disjuntos(intervalos, std::size(intervalos), "combinação adiada do prefill");
    hipLaunchKernelGGL(combinar_residuo_adiado_normar_HC, dim3(tokens), dim3(THREADS_COMBINACAO_FUNDIDA), 0, stream,
                       parametros, fatoresAtencao, parcelas, erro, contadoresHCBaixo, quantidadeContadores);
    const hipError_t erroHIP = hipGetLastError();
    if (erroHIP != hipSuccess)
        throw std::runtime_error(std::string("combinação adiada do prefill: ") + hipGetErrorString(erroHIP));
}

/**
 * Enfileira somente a combinação depois do MoE.
 * @param parametros buffers do contrato HC
 * @param tokens linhas do bloco externo
 * @param capacidades capacidades reais dos spans
 * @param stream stream único da cadeia
 * @return void
 * @throws std::runtime_error contrato ou lançamento inválido
 * @llmdoc Evita normalizar antes da PLE da camada1; a próxima norma ocorre
 *   sobre o resíduo efetivamente consumido pelo próximo mixer.
 */
inline void enfileirar_combinacao(const f3_qsahc::ParamHCNorma& parametros, uint32_t tokens,
                                 const CapacidadesHC& capacidades, hipStream_t stream) {
    conferir_quantidade_prefill(tokens);
    if (!parametros.x || !parametros.y_bloco ||
        !parametros.inject || !parametros.x_saida ||
        capacidades.residuo < uint64_t(tokens) * dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.novoResiduo < uint64_t(tokens) * dimensoes_modelo::HC_LARGURA * 4 ||
        capacidades.saidaBloco < uint64_t(tokens) * dimensoes_modelo::OCULTO * 4 ||
        capacidades.injecao < uint64_t(tokens) * dimensoes_modelo::HC_RAMOS * 4)
        throw std::runtime_error("buffers da combinação HC do prefill inválidos");
    const uint64_t elementos = uint64_t(tokens) * dimensoes_modelo::HC_LARGURA;
    hipLaunchKernelGGL(combinar_HC_prefill, dim3(unsigned((elementos + 255) / 256)), dim3(256), 0, stream,
                      parametros, elementos);
    const hipError_t erro = hipGetLastError();
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("combinação HC do prefill: ") + hipGetErrorString(erro));
}

}  // namespace megakernel::prefill_grande
