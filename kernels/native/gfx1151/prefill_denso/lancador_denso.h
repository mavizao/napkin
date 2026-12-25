/**
 * Lançador HIP dos GEMMs densos/HC de bloco grande do porte Windows 395.
 *
 * Responsabilidades:
 * - consumir o contrato C++ puro do executor, sem alocar ou carregar pesos;
 * - lançar somente variantes de produção, com os contadores S8 do HC baixo já zerados pelo kernel anterior do stream;
 * - devolver falhas HIP por exceção explícita, sem sincronização global implícita;
 * - selecionar as representações privadas GDN/QSA pelo mesmo plano F32 integral;
 * - em lançamentos MXFP4 com cauda INT8 de portas GDN b|a (pesoAB), restringir a grade MXFP4 às colunas
 *   [0, inicioAB) e enfileirar sobrescrever_portas_ab_denso_w8a16 em [inicioAB, inicioAB + linhasAB) com
 *   hipExtAnyOrderLaunch (memória disjunta, preservando a sobreposição com a recorrência GDN);
 * - lançar a saída GDN K64 por faixa de linhas, com ou sem bit de barreira, para sobrepô-la à recorrência;
 * - lançar a entrada GDN N256 blocada por faixa de linhas, com ou sem bit de barreira, na mesma instância da rota
 *   inteira, aceitando blocos de 256 a 2048 linhas e a última faixa com cauda não múltipla de 128;
 * - lançar a última linha incompleta (resto de 1 a 64 tokens, como a cauda M1856) com ladrilho 64x128 logo depois
 *   do lançamento principal, no mesmo stream;
 * - lançar o HC baixo no ladrilho 128x336 S8 quando o plano o pede e, no M2048, como 15 linhas 128x336 mais a
 *   última linha em 64x336 sobre fatias disjuntas de parciais/contadores (hipExtAnyOrderLaunch na 2ª etapa), para
 *   fechar as rodadas de CTAs nos 20 WGPs sem barreira intermediária;
 * - lançar o HC baixo do modelo com 260 linhas de peso, acima de 96 tokens, nos ladrilhos próprios de gemm_hc_baixo.h:
 *   K inteiro com uma CTA por WGP a partir de 640 tokens e uma parte de K por CTA abaixo;
 * - lançar a entrada QSA elegível (m >= 256 múltiplo de 256) e o HC cima com m >= 128 no ladrilho 128x256
 *   (instâncias blocada QSA N256 e HC cima N256), com cauda 64x128 apenas quando sobra resto de 1 a 64 tokens;
 * - lançar os blocos de até 96 tokens em ladrilhos com uma linha só (lancar_densa_poucos_tokens e o HC baixo 96x48);
 * - lançar as saídas de K grande (out_proj GDN e o_proj QSA) em rodadas cheias de 128x256 mais a sobra em ladrilhos
 *   menores, sem barreira entre as peças (lancar_saida_dividida);
 * - exigir no HC cima N256 normado e saidaBF16 disjuntos, condição do epílogo que pede o normado antes de gravar.
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc O consumidor é o executor prefill_grande: reserva os bancos pelo PlanoDenso,
 *   chama lancar_densa em ordem no stream e só reutiliza scratch após a dependência
 *   de execução correspondente.
 *   F32_GDN_BLOCADA é selecionado pelo executor somente em GDN integral M2048/N16480/K2560
 *   não cedida à NPU, junto do leitor correspondente; a faixa E3 permanece textual e nominalmente original.
 *   O GEMM de entrada GDN blocado usa o passo interno K64 (etapa dupla em LDS).
 *   F32_QSA_BLOCADA é selecionado conjuntamente com a preparação Q/K somente na
 *   QSA integral M2048/M1856/N13952/K2560.
 */
#pragma once
#include <cstdio>
#include <string>
#ifdef MK395_SO_DECLARAR_LANCADOR_DENSO
#include <hip/hip_runtime.h>
#include "contrato_denso.h"
#else
#include "gemm_denso.h"
#include "gemm_hc_baixo.h"
#endif
#include "../dimensoes_modelo.h"
#include "envio_fluxo.h"
#include <hip/hip_ext.h>

namespace megakernel::prefill_denso {

/**
 * Confere o retorno de uma chamada HIP sem esperar pela execução da GPU.
 * @param erro código da chamada.
 * @param operacao nome da operação para diagnóstico.
 * @return Nada quando a chamada foi aceita.
 * @throws std::runtime_error Falha HIP.
 * @llmdoc Erros assíncronos posteriores pertencem à fronteira de espera do executor.
 */
inline void exigir_densa_hip(hipError_t erro, const char* operacao) {
    if (erro != hipSuccess) throw std::runtime_error(std::string(operacao) + ": " + hipGetErrorString(erro));
}

#ifdef MK395_SO_DECLARAR_LANCADOR_DENSO

void lancar_densa(const ParametrosDensos& entrada, ModoSaidaDensa modo,
                  uint64_t capacidadeParciais, uint64_t capacidadeContadores, hipStream_t fluxo);
void lancar_densa_primeiras_linhas_entrada_QSA(const ParametrosDensos& entrada, int quantidadeM, hipStream_t fluxo);
void lancar_densa_saida_QSA_N256(const ParametrosDensos& entrada, hipStream_t fluxo);
void lancar_densa_saida_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                   bool semBarreira, hipStream_t fluxo);
void lancar_densa_entrada_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                     bool semBarreira, hipStream_t fluxo);
void lancar_densa_faixa_INT8(const ParametrosDensos& entrada, int quantidadeN, hipStream_t fluxo);

#else

#ifdef MK395_DEFINIR_LANCADOR_DENSO
#define MK395_LINK_LANCADOR_DENSO
#else
#define MK395_LINK_LANCADOR_DENSO inline
#endif

/**
 * Devolve o total efetivo de colunas N calculadas pelo GEMM MXFP4 antes da cauda INT8 de portas GDN b|a.
 *
 * @param dados parâmetros do lançamento denso.
 * @return dados.inicioAB quando pesoMXFP4 e pesoAB estão presentes; caso contrário dados.n.
 * @throws Não lança.
 * @llmdoc Alinha a grade do host ao nEfetivo interno de gemm_denso_blocos: quando pesoAB cobre [inicioAB, n),
 *   o GEMM MXFP4 calcula e publica apenas [0, inicioAB), evitando a coluna extra de ladrilhos N256/N128 e
 *   tornando as gravações de gemm_denso_blocos e sobrescrever_portas_ab_denso_w8a16 estritamente disjuntas.
 */
inline int colunas_efetivas_mxfp4(const ParametrosDensos& dados) {
    return (dados.pesoMXFP4 && dados.pesoAB) ? dados.inicioAB : dados.n;
}

/**
 * Preenche as colunas das portas GDN b|a em FP32 usando os pesos INT8 dedicados (modo gdn_mxfp4=sem_ab).
 *
 * @tparam BLOCADA true para escrita na bijeção F32_GDN_BLOCADA; false para F32 linear.
 * @param p parâmetros densos (usa x, m, n, k, saidaF32, passoSaidaF32, pesoAB, escalaAB, inicioAB, linhasAB).
 * @return void
 * @llmdoc Grid (ceil(m/16), ceil(linhasAB/16)), bloco 256 threads (8 ondas de 32) com mínimo de 12 ondas/SIMD.
 *   Cada onda processa NL = 2 linhas de pesoAB (16 colunas por CTA) contra 16 tokens carregados em fatias de
 *   K=256 na LDS (8 KiB), cortando pela metade as releituras globais e de LDS de x e preservando exatamente a
 *   mesma cadeia __builtin_fmaf e redução __shfl_xor (δ = 0, 0 spill).
 */
template <bool BLOCADA>
static __global__ void __launch_bounds__(256, 12) sobrescrever_portas_ab_denso_w8a16(ParametrosDensos p) {
    constexpr int TM = 16;
    constexpr int NL = 2;
    constexpr int U4_FATIA = 32;  // 32 uint4 = 256 BF16 por fatia de K
    __shared__ uint4 x_lds[TM][U4_FATIA];

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int tok0 = int(blockIdx.x) * TM;
    const int ab0 = (int(blockIdx.y) * 8 + onda) * NL;
    const int ab1 = ab0 + 1;
    const bool ativa0 = ab0 < p.linhasAB;
    const bool ativa1 = ab1 < p.linhasAB;
    const int fatias = p.k >> 8;

    float acc0[TM], acc1[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const size_t passoLinha = leiaute_densas::passo_linha_int8(uint64_t(p.k));
    const uint2* ptr_w0 = ativa0 ? reinterpret_cast<const uint2*>(p.pesoAB + size_t(ab0) * passoLinha) : nullptr;
    const uint2* ptr_w1 = ativa1 ? reinterpret_cast<const uint2*>(p.pesoAB + size_t(ab1) * passoLinha) : ptr_w0;

#pragma unroll 1
    for (int fi = 0; fi < fatias; ++fi) {
        const int col_u4 = fi * U4_FATIA;
        for (int idx = tid; idx < TM * U4_FATIA; idx += 256) {
            const int t = idx >> 5;
            const int q = idx & 31;
            const int tok = tok0 + t;
            x_lds[t][q] = (tok < p.m) ? reinterpret_cast<const uint4*>(p.x + size_t(tok) * size_t(p.passoX))[col_u4 + q]
                                      : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (ativa0) {
            const uint2 wv0 = ptr_w0[fi * 32 + lane];
            const uint2 wv1 = ptr_w1[fi * 32 + lane];
            float wf0[8], wf1[8];
            wf0[0] = float(int32_t(wv0.x << 24) >> 24);
            wf0[1] = float(int32_t(wv0.x << 16) >> 24);
            wf0[2] = float(int32_t(wv0.x << 8) >> 24);
            wf0[3] = float(int32_t(wv0.x) >> 24);
            wf0[4] = float(int32_t(wv0.y << 24) >> 24);
            wf0[5] = float(int32_t(wv0.y << 16) >> 24);
            wf0[6] = float(int32_t(wv0.y << 8) >> 24);
            wf0[7] = float(int32_t(wv0.y) >> 24);
            wf1[0] = float(int32_t(wv1.x << 24) >> 24);
            wf1[1] = float(int32_t(wv1.x << 16) >> 24);
            wf1[2] = float(int32_t(wv1.x << 8) >> 24);
            wf1[3] = float(int32_t(wv1.x) >> 24);
            wf1[4] = float(int32_t(wv1.y << 24) >> 24);
            wf1[5] = float(int32_t(wv1.y << 16) >> 24);
            wf1[6] = float(int32_t(wv1.y << 8) >> 24);
            wf1[7] = float(int32_t(wv1.y) >> 24);

#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const uint4 xv = x_lds[t][lane];
                const float x0 = __uint_as_float((xv.x & 0xFFFFu) << 16);
                const float x1 = __uint_as_float(xv.x & 0xFFFF0000u);
                const float x2 = __uint_as_float((xv.y & 0xFFFFu) << 16);
                const float x3 = __uint_as_float(xv.y & 0xFFFF0000u);
                const float x4 = __uint_as_float((xv.z & 0xFFFFu) << 16);
                const float x5 = __uint_as_float(xv.z & 0xFFFF0000u);
                const float x6 = __uint_as_float((xv.w & 0xFFFFu) << 16);
                const float x7 = __uint_as_float(xv.w & 0xFFFF0000u);
                float a0 = acc0[t];
                a0 = __builtin_fmaf(wf0[0], x0, a0);
                a0 = __builtin_fmaf(wf0[1], x1, a0);
                a0 = __builtin_fmaf(wf0[2], x2, a0);
                a0 = __builtin_fmaf(wf0[3], x3, a0);
                a0 = __builtin_fmaf(wf0[4], x4, a0);
                a0 = __builtin_fmaf(wf0[5], x5, a0);
                a0 = __builtin_fmaf(wf0[6], x6, a0);
                a0 = __builtin_fmaf(wf0[7], x7, a0);
                acc0[t] = a0;
                float a1 = acc1[t];
                a1 = __builtin_fmaf(wf1[0], x0, a1);
                a1 = __builtin_fmaf(wf1[1], x1, a1);
                a1 = __builtin_fmaf(wf1[2], x2, a1);
                a1 = __builtin_fmaf(wf1[3], x3, a1);
                a1 = __builtin_fmaf(wf1[4], x4, a1);
                a1 = __builtin_fmaf(wf1[5], x5, a1);
                a1 = __builtin_fmaf(wf1[6], x6, a1);
                a1 = __builtin_fmaf(wf1[7], x7, a1);
                acc1[t] = a1;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }

    if (!ativa0) return;
    const int col0 = p.inicioAB + ab0;
    const float esc0 = p.escalaAB[ab0];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        float s0 = acc0[t];
        s0 += __shfl_xor(s0, 16, 32);
        s0 += __shfl_xor(s0, 8, 32);
        s0 += __shfl_xor(s0, 4, 32);
        s0 += __shfl_xor(s0, 2, 32);
        s0 += __shfl_xor(s0, 1, 32);
        const int tok = tok0 + t;
        if (lane == 0 && tok < p.m) {
            const float v0 = s0 * esc0;
            if constexpr (BLOCADA) {
                p.saidaF32[posicao_projecao_GDN_blocada(uint32_t(tok), uint32_t(col0), uint32_t(p.n))] = v0;
            } else {
                p.saidaF32[size_t(tok) * size_t(p.passoSaidaF32) + size_t(col0)] = v0;
            }
        }
    }
    if (!ativa1) return;
    const int col1 = p.inicioAB + ab1;
    const float esc1 = p.escalaAB[ab1];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        float s1 = acc1[t];
        s1 += __shfl_xor(s1, 16, 32);
        s1 += __shfl_xor(s1, 8, 32);
        s1 += __shfl_xor(s1, 4, 32);
        s1 += __shfl_xor(s1, 2, 32);
        s1 += __shfl_xor(s1, 1, 32);
        const int tok = tok0 + t;
        if (lane == 0 && tok < p.m) {
            const float v1 = s1 * esc1;
            if constexpr (BLOCADA) {
                p.saidaF32[posicao_projecao_GDN_blocada(uint32_t(tok), uint32_t(col1), uint32_t(p.n))] = v1;
            } else {
                p.saidaF32[size_t(tok) * size_t(p.passoSaidaF32) + size_t(col1)] = v1;
            }
        }
    }
}

/**
 * Lança o preenchimento INT8 das portas GDN b|a sem bit de barreira (hipExtAnyOrderLaunch) junto do GEMM MXFP4.
 *
 * @param dados parâmetros já ajustados (m, x, saidaF32, passoSaidaF32).
 * @param blocada true para F32_GDN_BLOCADA, false para F32 linear.
 * @param fluxo stream HIP de execução.
 * @return void
 * @throws std::runtime_error falha HIP no lançamento.
 * @llmdoc Como gemm_denso_blocos MXFP4 restringe nEfetivo a [0, inicioAB) quando pesoAB está presente, os dois
 *   kernels gravam regiões disjuntas de saidaF32 e leem o mesmo dados.x já publicado antes da barreira anterior do
 *   stream. O despacho com hipExtAnyOrderLaunch preserva a sobreposição da 2ª metade da entrada GDN com a 1ª faixa
 *   compactada da recorrência e permite drenar as CTAs de b|a junto da última onda do GEMM MXFP4; o consumidor
 *   seguinte do stream (com barreira padrão) espera ambos.
 */
inline void lancar_sobrescrever_portas_ab(const ParametrosDensos& dados, bool blocada, hipStream_t fluxo) {
    if (!dados.pesoAB) return;
    ParametrosDensos copia = dados;
    void* argumentos[] = {&copia};
    const dim3 grade(uint32_t((dados.m + 15) / 16), uint32_t((dados.linhasAB + 15) / 16));
    const void* funcao = blocada
        ? reinterpret_cast<const void*>(sobrescrever_portas_ab_denso_w8a16<true>)
        : reinterpret_cast<const void*>(sobrescrever_portas_ab_denso_w8a16<false>);
    exigir_densa_hip(hipExtLaunchKernel(funcao, grade, dim3(256), argumentos, 0, fluxo,
                                        nullptr, nullptr, hipExtAnyOrderLaunch),
                     "launch GDN INT8 b/a gates without barrier");
    exigir_densa_hip(hipGetLastError(), "launch GDN INT8 b/a gates without barrier");
}

/**
 * Lança a cauda de 1 a 64 tokens separada do lançamento principal de 128 tokens.
 * @param dados parâmetros completos já ajustados pelo lançador (passoSaidaF32 e grupoM).
 * @param modo epílogo pedido, inclusive as representações blocadas.
 * @param modoContrato epílogo validado pelo contrato (F32 para as blocadas).
 * @param principais tokens já cobertos pelo lançamento de 128, múltiplo de 128.
 * @param fluxo o mesmo stream do lançamento principal, logo depois dele.
 * @return Nada; a cauda é publicada pela GPU após a execução no stream.
 * @throws std::invalid_argument Modo fora da divisão ou cauda fora de 1..64 tokens.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Desloca x, saídas e normado pelas `principais` linhas, de modo que o token local τ da
 *   cauda é o token global principais+τ. Como principais é múltiplo de 16, as bijeções GDN/QSA
 *   blocadas do token global ficam iguais ao deslocamento principais*N mais a bijeção do token
 *   local, no mesmo banco. Cada elemento continua com a mesma cadeia de WMMA em K, a mesma escala
 *   e o mesmo epílogo; só a CTA que o calcula muda.
 */
inline void lancar_cauda_densa(const ParametrosDensos& dados, ModoSaidaDensa modo, ModoSaidaDensa modoContrato,
                               int principais, hipStream_t fluxo) {
    const PlanoDenso plano = planejar_cauda_densa(modoContrato, dados.m - principais, dados.n, dados.k);
    ParametrosDensos cauda = dados;
    cauda.m = dados.m - principais;
    cauda.x += size_t(principais) * size_t(dados.passoX);
    cauda.grupoM = plano.grupoM;
    switch (modo) {
    case ModoSaidaDensa::HC_CIMA:
        if (cauda.pesoMXFP4) throw std::invalid_argument("HC_CIMA dense tail does not support MXFP4 weight");
        cauda.saidaBF16 += size_t(principais) * size_t(dados.passoSaidaBF16);
        cauda.normado += size_t(principais) * dimensoes_modelo::PASSO_NORMADO;
        gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        break;
    case ModoSaidaDensa::F32_GDN_BLOCADA:
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        if (cauda.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128);
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, true>
                <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
        } else {
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        }
        break;
    case ModoSaidaDensa::F32_QSA_BLOCADA:
        if (cauda.pesoMXFP4) throw std::invalid_argument("F32_QSA_BLOCADA dense tail does not support MXFP4 weight");
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        break;
    case ModoSaidaDensa::F32:
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        if (cauda.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128);
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32, false, true>
                <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
        } else {
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        }
        break;
    default: throw std::invalid_argument("dense tail without a 64x128 instance for the epilogue");
    }
    exigir_densa_hip(hipGetLastError(), "launch 64x128 tail of the dense GEMM");
}

/**
 * Lança o HC baixo M2048 como 15 linhas de ladrilho 128x336 seguidas da última linha em dois ladrilhos 64x336.
 * @tparam COLUNAS_HC_BAIXO linhas de peso do ladrilho.
 * @param dados parâmetros completos já validados por lancar_densa (M2048, N320/N324, K10240, S8, ladrilho 128).
 * @param fluxo stream do lançamento; a 1ª etapa leva barreira padrão e a 2ª usa hipExtAnyOrderLaunch.
 * @return Nada; as saídas são publicadas pela GPU após a execução no stream.
 * @throws std::invalid_argument Forma fora de M2048.
 * @throws std::runtime_error Falha HIP em um dos dois lançamentos.
 * @llmdoc O 128x336 tem 28 ondas por CTA e cabe uma CTA por WGP: 128 CTAs nos 20 WGPs dão 7 rodadas, a
 *   última com 8 CTAs. Aqui o principal cobre os tokens 0..1919 (120 CTAs, 6 rodadas cheias, parciais[0..14] e
 *   contadores[0..14]) e a última linha (tokens 1920..2047) vai à instância 64x336 da produção (16 CTAs de 14 ondas)
 *   sobre a 16ª fatia reservada de dados.parciais (2 * PARTES * fiosUltima * 48 == PARTES * fiosPrincipal * 48) e
 *   contadores[15..16], com x, saidaBF16 e saidaF32 deslocados de 1920 linhas. Cada elemento mantém o ladrilho de
 *   onda 32x48, as fronteiras S8 de K, a cadeia de WMMA e a soma p0+...+p7 (δ = 0). Como parciais, contadores e saídas
 *   são disjuntos entre principal e última, a 1ª etapa espera a norma HC anterior com barreira padrão (flags = 0) e a
 *   2ª entra com hipExtAnyOrderLaunch nas vagas que a 1ª libera; o kernel seguinte do fluxo espera ambas. Com
 *   linhasInvertidas (HC baixo do misturador MoE ou da atenção) a última linha vai primeiro.
 */
template <int COLUNAS_HC_BAIXO>
inline void lancar_HC_baixo_ultima_linha_64(const ParametrosDensos& dados, hipStream_t fluxo) {
    constexpr int LINHAS_PRINCIPAL = 128, LINHAS_ULTIMA = 64, PARTES = 8, LINHAS_BLOCO = 2048;
    if (dados.m != LINHAS_BLOCO) throw std::invalid_argument("last 64x336 row of the low HC only applies in M2048");
    const int principais = LINHAS_BLOCO - LINHAS_PRINCIPAL;
    constexpr int ONDAS_N_HC_BAIXO = COLUNAS_HC_BAIXO / 48;
    const uint32_t ladrilhosPrincipal = uint32_t(principais / LINHAS_PRINCIPAL);
    const uint32_t blocosPrincipal = ladrilhosPrincipal * PARTES;
    const uint32_t blocosUltima = uint32_t(LINHAS_PRINCIPAL / LINHAS_ULTIMA) * PARTES;
    const uint32_t fiosPrincipal = uint32_t(ONDAS_N_HC_BAIXO * LINHAS_PRINCIPAL);
    const uint32_t fiosUltima = uint32_t(ONDAS_N_HC_BAIXO * LINHAS_ULTIMA);
    ParametrosDensos principal = dados;
    principal.m = principais;
    ParametrosDensos ultima = dados;
    ultima.m = LINHAS_PRINCIPAL;
    ultima.x += size_t(principais) * dimensoes_modelo::PASSO_NORMADO;
    ultima.saidaBF16 += size_t(principais) * dimensoes_modelo::HC_POSTO;
    if (dados.n == dimensoes_modelo::HC_LINHAS_BAIXO)
        ultima.saidaF32 += size_t(principais) * dimensoes_modelo::HC_RAMOS;
    ultima.parciais = dados.parciais + size_t(ladrilhosPrincipal) * size_t(PARTES) * size_t(fiosPrincipal) * 48u;
    ultima.contadores = dados.contadores + ladrilhosPrincipal;
    const bool ultimaPrimeiro = dados.linhasInvertidas;
    for (int etapa = 0; etapa < 2; ++etapa) {
        const uint32_t flags = (etapa == 0) ? 0u : uint32_t(hipExtAnyOrderLaunch);
        if ((etapa == 0) == ultimaPrimeiro) {
            void* argumentos[] = {&ultima};
            const void* funcao = reinterpret_cast<const void*>(
                gemm_denso_blocos<LINHAS_ULTIMA, COLUNAS_HC_BAIXO, 32, 3, PARTES, ModoSaidaDensa::HC_BAIXO, true>);
            exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocosUltima), dim3(fiosUltima), argumentos, 0, fluxo,
                                                nullptr, nullptr, flags),
                             "launch the last 64xCOLUNAS row of HC low");
            exigir_densa_hip(hipGetLastError(), "launch the last 64xCOLUNAS row of HC low");
        } else {
            void* argumentos[] = {&principal};
            const void* funcao = reinterpret_cast<const void*>(
                gemm_denso_blocos<LINHAS_PRINCIPAL, COLUNAS_HC_BAIXO, 32, 3, PARTES, ModoSaidaDensa::HC_BAIXO, true>);
            exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocosPrincipal), dim3(fiosPrincipal), argumentos, 0, fluxo,
                                                nullptr, nullptr, flags),
                             "launch the 128xCOLUNAS rows of HC low");
            exigir_densa_hip(hipGetLastError(), "launch the 128xCOLUNAS rows of HC low");
        }
    }
}

/**
 * Lança o HC baixo nos ladrilhos próprios de gemm_hc_baixo.h.
 * @tparam JOGOS passos de K que o kernel repartido pede adiante.
 * @param dados parâmetros já validados por lancar_densa.
 * @param fluxo stream dos lançamentos, todos com a barreira padrão.
 * @return Nada; as saídas são publicadas pela GPU após a execução no stream.
 * @throws std::runtime_error Falha HIP em um dos lançamentos.
 * @llmdoc O bloco vai em pedaços de até MAIOR_HC_BAIXO_REPARTIDO tokens; o de 2.048 cabe num só. forma_HC_baixo escolhe o
 *   kernel do pedaço. No repartido, grupoM leva as filas fixas por CTA: a parte inteira de F / 20, com F fragmentos de 16
 *   tokens. É template para só gerar os kernels no modelo que os usa.
 */
template <int JOGOS>
inline void lancar_HC_baixo_proprio(const ParametrosDensos& dados, hipStream_t fluxo) {
    for (int inicio = 0; inicio < dados.m; inicio += MAIOR_HC_BAIXO_REPARTIDO) {
        ParametrosDensos parte = dados;
        parte.m = dados.m - inicio < MAIOR_HC_BAIXO_REPARTIDO ? dados.m - inicio : MAIOR_HC_BAIXO_REPARTIDO;
        parte.x += size_t(inicio) * dimensoes_modelo::PASSO_NORMADO;
        parte.saidaBF16 += size_t(inicio) * dimensoes_modelo::HC_POSTO;
        if (parte.saidaF32) parte.saidaF32 += size_t(inicio) * dimensoes_modelo::HC_RAMOS;
        switch (forma_HC_baixo(parte.m)) {
        case FormaHCBaixo::PARTES_64:
            gemm_denso_blocos_HC_baixo_partes<64>
                <<<(parte.m + 63) / 64 * PARTES_HC_BAIXO, 64 * COLUNAS_ONDA_HC_BAIXO_PARTES, 0, fluxo>>>(parte);
            break;
        case FormaHCBaixo::PARTES_128:
            gemm_denso_blocos_HC_baixo_partes<128>
                <<<(parte.m + 127) / 128 * PARTES_HC_BAIXO, 128 * COLUNAS_ONDA_HC_BAIXO_PARTES, 0, fluxo>>>(parte);
            break;
        case FormaHCBaixo::INTEIRO:
            gemm_denso_blocos_HC_baixo_inteiro<LINHAS_HC_BAIXO_INTEIRO>
                <<<(parte.m + LINHAS_HC_BAIXO_INTEIRO - 1) / LINHAS_HC_BAIXO_INTEIRO,
                   LINHAS_HC_BAIXO_INTEIRO * COLUNAS_ONDA_HC_BAIXO_INTEIRO, 0, fluxo>>>(parte);
            break;
        case FormaHCBaixo::REPARTIDO:
            parte.grupoM = (parte.m + 15) / 16 / CTAS_HC_BAIXO_REPARTIDO;
            gemm_denso_blocos_HC_baixo_repartido<JOGOS>
                <<<CTAS_HC_BAIXO_REPARTIDO, 32 * ONDAS_HC_BAIXO_REPARTIDO, 0, fluxo>>>(parte);
            break;
        }
        exigir_densa_hip(hipGetLastError(), "launch HC low");
    }
}

/**
 * Lança a projeção de entrada QSA elegível (m >= 256 múltiplo de 256) inteira no ladrilho 128x256.
 * @param dados parâmetros já ajustados por lancar_densa (passoSaidaF32 = n e grupoM do plano F32).
 * @param plano plano F32 conferido por validar_densa para a mesma forma.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora da entrada QSA elegível / N13952 / K2560 ou plano sem S1 e sem contadores.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Instância gemm_denso_blocos<128,256,64,4,1,F32_QSA_BLOCADA>, com o laço da
 *   entrada GDN N256: no M2048 são 16 linhas × 55 colunas de ladrilhos = 880 CTAs de 512 threads, com a ordem de grade
 *   do grupoM do plano, como na GDN N256, cobrindo o bloco num lançamento único (22 rodadas exatas nas 40 vagas). Cada
 *   elemento recebe os mesmos WMMA na mesma ordem em K, o mesmo produto pela escala e a mesma posição blocada da
 *   128x128x32 (δ = 0). O chamador (lancar_densa) só pede esta rota com o modo F32_QSA_BLOCADA, que o executor escolhe
 *   fora da cessão NPU.
 */
inline void lancar_entrada_QSA_N256(const ParametrosDensos& dados, const PlanoDenso& plano, hipStream_t fluxo) {
    if (!bloco_m_elegivel_mod256(dados.m) || dados.n != int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) ||
        dados.k != int(dimensoes_modelo::OCULTO) || dados.passoSaidaF32 != dados.n)
        throw std::invalid_argument("QSA N256 input outside the model's contracted shape");
    if (plano.partesK != 1 || plano.bytesContadores || dados.k % 64)
        throw std::invalid_argument("QSA N256 input plan without S1, without K multiple of 64 or with counters");
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    const int blocos = (dados.m / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
        <<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch QSA N256 input");
}

/**
 * Lança o HC cima com m >= 128 no ladrilho 128x256 (K64, δ = 0).
 * @param dados parâmetros já ajustados por lancar_densa (forma conferida por validar_densa no modo HC_CIMA).
 * @param plano plano HC cima conferido para a mesma forma (128x128x32, S1, sem contadores).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do HC cima m >= 128 / N10240 / K320, plano com split-K ou contadores, ou
 *   normado e saidaBF16 com intervalos sobrepostos (o epílogo pede o normado antes de gravar).
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Instância gemm_denso_blocos<128,256,64,4,1,HC_CIMA>, com o laço da entrada GDN
 *   N256. Cobre qualquer m >= 128 (inclusive principal = 1792 na cauda M = 1841, ou resto 65..127 no último ladrilho): os
 *   descritores de buffer terminam no último token, e além dele a carga devolve zero e a gravação é descartada. Os WMMA são
 *   os mesmos, na mesma ordem em K, e o epílogo do quarteto é o mesmo (δ = 0). Os bancos (peso, escala, x, normado e saidaBF16) são os mesmos e não há área temporária.
 */
inline void lancar_HC_cima_N256(const ParametrosDensos& dados, const PlanoDenso& plano, hipStream_t fluxo) {
    if (dados.m < 128 || dados.n != int(dimensoes_modelo::HC_LARGURA) ||
        dados.k != int(dimensoes_modelo::HC_POSTO))
        throw std::invalid_argument("HC up N256 outside the model's contracted shape");
    if (plano.partesK != 1 || plano.bytesContadores || dados.k % 64)
        throw std::invalid_argument("HC up N256 plan without S1, without K multiple of 64 or with counters");
    {
        // O epílogo com o normado antecipado lê o normado antes de gravar saidaBF16: os bancos têm de ser disjuntos.
        const uintptr_t inicioNormado = reinterpret_cast<uintptr_t>(dados.normado);
        const uintptr_t fimNormado = inicioNormado + size_t(dados.m) * dimensoes_modelo::PASSO_NORMADO * sizeof(uint16_t);
        const uintptr_t inicioSaida = reinterpret_cast<uintptr_t>(dados.saidaBF16);
        const uintptr_t fimSaida = inicioSaida + size_t(dados.m) * size_t(dados.passoSaidaBF16) * sizeof(uint16_t);
        if (inicioNormado < fimSaida && inicioSaida < fimNormado)
            throw std::invalid_argument("HC up N256 with early normalized requires disjoint normalized and saidaBF16");
    }
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    static_assert(dimensoes_modelo::HC_LARGURA % COLUNAS == 0 && 2048 % LINHAS == 0,
                  "HC up M2048/N10240 closes in 128x256 tiles");
    const int blocos = ((dados.m + LINHAS - 1) / LINHAS) * (dados.n / COLUNAS);
    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::HC_CIMA><<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch HC up N256");
}

/**
 * Lança uma projeção F32 ou o HC cima de um bloco de poucos tokens no ladrilho feito para ele, se houver um.
 * @param dados parâmetros já ajustados e conferidos por lancar_densa.
 * @param modo epílogo pedido.
 * @param passoK passo de K do plano da projeção (32 ou 64).
 * @param fluxo stream de execução.
 * @return verdadeiro se lançou; falso quando o bloco ou a forma seguem pelo ladrilho de 128 tokens.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Uma linha de ladrilhos cobre o bloco e a grade só percorre N. As entradas INT8 de passo K32 saem, até 96
 *   tokens, em 96x64x32 acima de LIMIAR_COLUNAS_POUCOS_TOKENS linhas de peso e em 96x128x32 abaixo. O HC cima
 *   (32x128x32) e as saídas de passo K64, INT8 ou MXFP4 (32x32x64 com duas colunas de fragmentos), só mudam até 32
 *   tokens. Cada elemento recebe os mesmos WMMA na mesma ordem em K e o mesmo epílogo do ladrilho de 128: bits iguais.
 */
inline bool lancar_densa_poucos_tokens(const ParametrosDensos& dados, ModoSaidaDensa modo, int passoK, hipStream_t fluxo) {
    if (dados.m > LINHAS_POUCOS_TOKENS || dados.pesoAB) return false;
    const auto blocos = [&](int colunas) { return uint32_t((dados.n + colunas - 1) / colunas); };
    const bool umaOnda = dados.m <= LINHAS_UMA_ONDA;
    if (modo == ModoSaidaDensa::HC_CIMA && umaOnda) {
        gemm_denso_blocos<LINHAS_UMA_ONDA, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA><<<blocos(128), 64, 0, fluxo>>>(dados);
    } else if (modo == ModoSaidaDensa::F32 && passoK == 64 && umaOnda) {
        if (dados.pesoMXFP4)
            gemm_denso_blocos<LINHAS_UMA_ONDA, 32, 64, 2, 1, ModoSaidaDensa::F32, false, true>
                <<<blocos(32), 32, 0, fluxo>>>(dados);
        else
            gemm_denso_blocos<LINHAS_UMA_ONDA, 32, 64, 2, 1, ModoSaidaDensa::F32><<<blocos(32), 32, 0, fluxo>>>(dados);
    } else if (modo == ModoSaidaDensa::F32 && passoK == 32 && !dados.pesoMXFP4) {
        if (dados.n > LIMIAR_COLUNAS_POUCOS_TOKENS)
            gemm_denso_blocos<LINHAS_POUCOS_TOKENS, 64, 32, 4, 1, ModoSaidaDensa::F32><<<blocos(64), 96, 0, fluxo>>>(dados);
        else
            gemm_denso_blocos<LINHAS_POUCOS_TOKENS, 128, 32, 4, 1, ModoSaidaDensa::F32><<<blocos(128), 192, 0, fluxo>>>(dados);
    } else {
        return false;
    }
    exigir_densa_hip(hipGetLastError(), "launch dense GEMM for few tokens");
    return true;
}

/**
 * Lança uma peça de uma saída F32 linear num só ladrilho.
 * @tparam LINHAS tokens do ladrilho.
 * @tparam COLUNAS canais do ladrilho.
 * @tparam PASSO colunas de K por passo, 64 ou 32.
 * @param dados parâmetros da saída inteira, com passoSaidaF32 e grupoM já preenchidos.
 * @param inicio primeiro token da peça.
 * @param quantidade tokens da peça; zero não lança nada.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Quatro fragmentos de canais e K inteiro. Desloca x e saidaF32 por `inicio` linhas e escolhe a
 *   instância INT8 ou MXFP4 pelo peso.
 */
template <int LINHAS, int COLUNAS, int PASSO>
inline void lancar_peca_saida(const ParametrosDensos& dados, int inicio, int quantidade, bool semBarreira,
                              hipStream_t fluxo) {
    if (!quantidade) return;
    constexpr int FRAGMENTOS_N = 4, FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    ParametrosDensos peca = dados;
    peca.x += size_t(inicio) * size_t(dados.passoX);
    peca.saidaF32 += size_t(inicio) * size_t(dados.passoSaidaF32);
    peca.m = quantidade;
    void* argumentos[] = {&peca};
    const void* funcao = peca.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, PASSO, FRAGMENTOS_N, 1, ModoSaidaDensa::F32,
                                                        false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, PASSO, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>);
    const int blocos = ((quantidade + LINHAS - 1) / LINHAS) * ((peca.n + COLUNAS - 1) / COLUNAS);
    exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
                                        semBarreira ? hipExtAnyOrderLaunch : 0), "launch dense output piece");
    exigir_densa_hip(hipGetLastError(), "launch dense output piece");
}

/**
 * Lança uma saída densa de K grande (out_proj GDN ou o_proj QSA) em rodadas cheias mais a sobra.
 * @param dados parâmetros já conferidos, com passoSaidaF32 e grupoM preenchidos.
 * @param semBarreira verdadeiro para a primeira peça também ir sem bit de barreira.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Plano sem K64, com ordem agrupada ou com menos de 128 tokens.
 * @throws std::runtime_error Falha HIP num dos lançamentos.
 * @llmdoc As peças de dividir_saida_densa gravam linhas disjuntas e leem o mesmo x, completo antes da primeira. Por isso
 *   a segunda e a terceira vão sempre sem barreira e ocupam os WGPs que a primeira libera. O consumidor seguinte do
 *   fluxo tem barreira e espera todas.
 */
inline void lancar_saida_dividida(const ParametrosDensos& dados, bool semBarreira, hipStream_t fluxo) {
    if (dados.m < 128 || dados.k % 64 || dados.grupoM != 1 || dados.pesoAB)
        throw std::invalid_argument("divided dense output outside the K64 shape");
    const DivisaoSaidaDensa d = dividir_saida_densa(dados.m, dados.n, dados.pesoMXFP4 != nullptr);
    lancar_peca_saida<128, 256, 64>(dados, 0, d.grandes, semBarreira, fluxo);
    lancar_peca_saida<128, 128, 64>(dados, d.grandes, d.medias, semBarreira || d.grandes, fluxo);
    const bool finasSemBarreira = semBarreira || d.grandes || d.medias;
    if (d.finasK32) lancar_peca_saida<64, 128, 32>(dados, d.grandes + d.medias, d.finas, finasSemBarreira, fluxo);
    else lancar_peca_saida<64, 128, 64>(dados, d.grandes + d.medias, d.finas, finasSemBarreira, fluxo);
}

/**
 * Lança uma projeção densa, sem alocação e sem sincronização global.
 * @param entrada bancos e forma do lançamento.
 * @param modo epílogo contratado pelo consumidor.
 * @param capacidadeParciais bytes reservados para dados.parciais.
 * @param capacidadeContadores bytes reservados para dados.contadores.
 * @param fluxo stream de execução ou captura.
 * @return Nada; saídas são publicadas pela GPU após a execução no stream.
 * @throws std::invalid_argument Violação do contrato de bancos/forma.
 * @throws std::runtime_error Falha na preparação ou lançamento HIP.
 * @llmdoc HC baixo S8 mantém a soma da produção, inclusive o final N320 sem inject,
 *   no ladrilho de linhas_ladrilho_HC_baixo(m): 128x336 com m >= 128 (no M2048, por
 *   lancar_HC_baixo_ultima_linha_64), 64x336 de 97 a 127 e 96x48 até 96, com as mesmas partes e a mesma soma. Os contadores já chegam
 *   zerados pelo kernel que grava o normado (norma HC, expansão normada ou combinação fundida), no mesmo stream.
 *   HC cima faz o quarteto na lane e usa a ordem natural de ladrilhos (grupoM1).
 *   F32 com m >= 128, n >= 256, k >= 128, k múltiplo de 64, S1 e sem contadores sai no ladrilho
 *   gemm_denso_blocos<128,256,64,4,1,F32> (MXFP4 ou não, pelo peso); o resto do F32 lança a instância
 *   128x128 K64 quando o plano pede passoK 64 (saídas de K grande com menos de 128 tokens) e K32 nas demais.
 *   Todos recebem em dados.grupoM a ordem da grade escolhida pelo plano (grupoM8 nos pesos acima do limiar de MALL).
 *   Não se usa esta rota de WMMA para substituir o verify/redraft M1..4 VALU existente.
 *   F32_GDN_BLOCADA reutiliza validar_densa no modo F32. O executor o seleciona apenas na entrada GDN
 *   integral não cedida e liga o leitor da mesma representação. Com m >= 128 na forma N16480/K2560 a entrada
 *   GDN sai no ladrilho N256 (gemm_denso_blocos<128,256,64,4,1,F32_GDN_BLOCADA>, etapa dupla K64, última volta do
 *   laço K sem recarga nem barreira final), com o agrupamento M, a publicação blocada e as formas de exceção do
 *   contrato; as demais formas são recusadas.
 *   F32_QSA_BLOCADA também reutiliza o contrato F32; o executor exclui cessão NPU e formas fora de
 *   M2048/M1856/N13952/K2560 e seleciona a mesma representação na preparação, sem lançamento extra.
 *   F32/HC cima/blocadas com resto de 1 a 64 tokens sobre pelo menos uma linha completa lançam o principal
 *   até o múltiplo de 128 e, em seguida, a cauda por lancar_cauda_densa.
 *   A entrada QSA (F32_QSA_BLOCADA) e o HC cima com m elegível (bloco_m_elegivel_mod256, como M2048) saem inteiros por
 *   lancar_entrada_QSA_N256 e lancar_HC_cima_N256; os demais blocos (como o M1856, a cauda M1841 do 8k e o misturador
 *   final restrito ao último ladrilho) seguem pelo principal (128x256 em m >= 128) e, com resto 1..64, por
 *   lancar_cauda_densa.
 *   As saídas de K grande (passo K64 no plano) com pelo menos 128 tokens saem por lancar_saida_dividida.
 *   A entrada GDN INT8 de 97 a 255 tokens, que não é blocada, sai inteira em 128x128x64: com uma ou duas linhas de
 *   ladrilho, o 128x256 e o 128x128x32 deixam a segunda rodada quase vazia.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa(const ParametrosDensos& entrada, ModoSaidaDensa modo,
                         uint64_t capacidadeParciais, uint64_t capacidadeContadores, hipStream_t fluxo) {
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados,
        (modo == ModoSaidaDensa::F32_GDN_BLOCADA || modo == ModoSaidaDensa::F32_QSA_BLOCADA) ?
            ModoSaidaDensa::F32 : modo,
        capacidadeParciais, capacidadeContadores);
    if (dados.pesoMXFP4 && modo != ModoSaidaDensa::F32 && modo != ModoSaidaDensa::F32_GDN_BLOCADA)
        throw std::invalid_argument("dense MXFP4 weight accepts only modes F32 and F32_GDN_BLOCADA");
    dados.grupoM = p.grupoM;
    if (modo == ModoSaidaDensa::F32 && p.passoK == 64 && dados.m >= 128 && !dados.pesoAB) {
        lancar_saida_dividida(dados, false, fluxo);
        return;
    }
    if (modo == ModoSaidaDensa::F32 && dados.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) && !dados.pesoMXFP4 &&
        dados.m > 96 && dados.m < 256) {
        gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32>
            <<<((dados.m + 127) / 128) * ((dados.n + 127) / 128), 256, 0, fluxo>>>(dados);
        exigir_densa_hip(hipGetLastError(), "launch small GDN input");
        return;
    }
    if (modo == ModoSaidaDensa::F32_QSA_BLOCADA && bloco_m_elegivel_mod256(dados.m)) {
        lancar_entrada_QSA_N256(dados, p, fluxo);
        return;
    }
    if (modo == ModoSaidaDensa::HC_CIMA && bloco_m_elegivel_mod256(dados.m)) {
        lancar_HC_cima_N256(dados, p, fluxo);
        return;
    }
    if (lancar_densa_poucos_tokens(dados, modo, p.passoK, fluxo)) return;
    const int principais = linhas_principais_cauda_densa(modo, dados.m);
    ParametrosDensos principal = dados;
    PlanoDenso planoPrincipal = p;
    if (principais != dados.m) {
        principal.m = principais;
        planoPrincipal = planejar_densa(p.modo, principais, dados.n, dados.k);
    }
    switch (modo) {
    case ModoSaidaDensa::HC_BAIXO: {
        constexpr int COLUNAS_HC_BAIXO = ((int(dimensoes_modelo::HC_LINHAS_BAIXO) + 47) / 48) * 48;
        if (p.linhasLadrilho != linhas_ladrilho_HC_baixo(dados.m) ||
            p.colunasLadrilho != colunas_ladrilho_HC_baixo(dados.m) ||
            p.passoK != 32 || p.fragmentosN != 3 || p.partesK != 8)
            throw std::invalid_argument("HC low plan without a 96x48x32, 64x336x32 or 128x336x32 S8 instance");
        if (p.linhasLadrilho == LINHAS_POUCOS_TOKENS) {
            gemm_denso_blocos<LINHAS_POUCOS_TOKENS, 48, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
            break;
        }
        if constexpr (HC_baixo_proprio()) {
            lancar_HC_baixo_proprio<2>(dados, fluxo);
        } else if (p.linhasLadrilho == 128) {
            if (dados.m == 2048) {
                lancar_HC_baixo_ultima_linha_64<COLUNAS_HC_BAIXO>(dados, fluxo);
                break;
            }
            gemm_denso_blocos<128, COLUNAS_HC_BAIXO, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
        } else {
            gemm_denso_blocos<64, COLUNAS_HC_BAIXO, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
        }
        break;
    }
    case ModoSaidaDensa::HC_CIMA:
        if (principal.m >= 128 && principal.n == int(dimensoes_modelo::HC_LARGURA) &&
            principal.k == int(dimensoes_modelo::HC_POSTO)) {
            lancar_HC_cima_N256(principal, planoPrincipal, fluxo);
            break;
        }
        gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA>
            <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        break;
    case ModoSaidaDensa::F32_GDN_BLOCADA: {
            if (principal.m < 128 || principal.n != int(dimensoes_modelo::GDN_LINHAS_ENTRADA) ||
                principal.k != int(dimensoes_modelo::OCULTO))
                throw std::invalid_argument("blocked GDN input outside the 128x256 tile shape");
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int nLanc = colunas_efetivas_mxfp4(principal);
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
            if (principal.pesoMXFP4)
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA,
                                  false, true><<<blocos, FIOS, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
    case ModoSaidaDensa::F32_QSA_BLOCADA: {
            if (principal.m < 128 || principal.n != int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) ||
                principal.k != int(dimensoes_modelo::OCULTO) || planoPrincipal.partesK != 1 ||
                planoPrincipal.bytesContadores || principal.k % 64)
                throw std::invalid_argument("blocked QSA input outside the 128x256 tile shape");
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((principal.n + COLUNAS - 1) / COLUNAS);
            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
                <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
    case ModoSaidaDensa::F32:
        if (principal.m >= 128 && colunas_efetivas_mxfp4(principal) >= 256 && principal.k >= 128 &&
            (principal.k % 64 == 0) && planoPrincipal.partesK == 1 && !planoPrincipal.bytesContadores) {
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int nLanc = colunas_efetivas_mxfp4(principal);
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
            if (principal.pesoMXFP4)
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, true>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
        if (principal.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t(((principal.m + 127) / 128) *
                                               ((colunas_efetivas_mxfp4(principal) + 127) / 128));
            if (p.passoK == 64)
                gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32, false, true>
                    <<<blocosMX, planoPrincipal.threads, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32, false, true>
                    <<<blocosMX, planoPrincipal.threads, 0, fluxo>>>(principal);
        } else {
            if (p.passoK == 64)
                gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32>
                    <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32>
                    <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        }
        break;
    default: throw std::invalid_argument("unknown dense epilogue");
    }
    exigir_densa_hip(hipGetLastError(), "launch dense block GEMM");
    if (principais != dados.m) lancar_cauda_densa(dados, modo, p.modo, principais, fluxo);
    if (dados.pesoAB) {
        lancar_sobrescrever_portas_ab(dados, modo == ModoSaidaDensa::F32_GDN_BLOCADA, fluxo);
    }
}

/**
 * Lança as primeiras linhas da entrada QSA ao lado do lançamento anterior, sem bit de barreira.
 * @param entrada bancos e forma do bloco inteiro (N da entrada QSA, K OCULTO), como em lancar_densa.
 * @param quantidadeM linhas a lançar, a partir da primeira, múltiplas de 128 e menos que o bloco.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora da entrada QSA, faixa inválida, cauda pesoAB presente ou plano sem S1.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc A mesma instância 128x256 K64 que lancar_densa usa nessa forma: F32_QSA_BLOCADA com peso INT8 e F32 com peso
 *   MXFP4. A soma em K de cada elemento não depende de M nem da ordem da grade, então os bits são os da rota inteira. O
 *   resto do bloco sai por lancar_densa com x e saidaF32 avançados. Quem chama garante que o kernel anterior não lê nem
 *   grava estas linhas de x ou saidaF32; o lançamento seguinte com barreira espera os dois.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_primeiras_linhas_entrada_QSA(const ParametrosDensos& entrada, int quantidadeM,
                                                                         hipStream_t fluxo) {
    if (entrada.n != int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) || entrada.k != int(dimensoes_modelo::OCULTO) ||
        quantidadeM < 128 || quantidadeM % 128 || quantidadeM >= entrada.m || entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("first rows of the QSA input outside the contract");
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.partesK != 1 || p.bytesContadores || dados.k % 64)
        throw std::invalid_argument("first rows of the QSA input plan without S1");
    dados.grupoM = p.grupoM;
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    const int blocos = (dados.m / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
    void* argumentos[] = {&dados};
    const void* funcao = dados.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32, false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32_QSA_BLOCADA>);
    exigir_densa_hip(hipExtLaunchKernel(funcao, dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
                                        hipExtAnyOrderLaunch), "launch first rows of the QSA input");
    exigir_densa_hip(hipGetLastError(), "launch first rows of the QSA input");
}

/**
 * Lança a projeção de saída QSA (o_proj) de um bloco múltiplo de 256 tokens.
 * @param entrada bancos e forma do bloco (N2560, K6144, M2048), como em lancar_densa F32.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do o_proj elegível, cauda pesoAB presente ou plano sem K64/S1/grupoM1.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Mesmo plano conferido de lancar_densa F32 (K64, S1, grupoM1, sem
 *   contadores) e mesma divisão em peças (lancar_saida_dividida), na ordem natural da grade.
 *   Cada elemento recebe os mesmos WMMA na mesma ordem em K e o mesmo produto pela escala da 128x128x64, então os
 *   bits são os dela. O chamador só pede esta rota fora da cessão NPU.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_saida_QSA_N256(const ParametrosDensos& entrada, hipStream_t fluxo) {
    if (!bloco_m_elegivel_mod256(entrada.m) || entrada.n != int(dimensoes_modelo::OCULTO) ||
        entrada.k != int(dimensoes_modelo::SAIDA_MISTURADOR))
        throw std::invalid_argument("QSA N256 output outside the model contracted shape");
    if (entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("QSA N256 output does not support INT8 pesoAB tail");
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.passoK != 64 || p.partesK != 1 || p.grupoM != 1 || p.bytesContadores)
        throw std::invalid_argument("QSA N256 output plan without K64/S1/grupoM1");
    dados.grupoM = p.grupoM;
    lancar_saida_dividida(dados, false, fluxo);
}

/**
 * Lança a projeção de saída GDN F32 K64 só para uma faixa de linhas (tokens) do bloco.
 * @param entrada bancos e forma do bloco inteiro (out_proj GDN: N2560, K6144).
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, múltipla de 128.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do out_proj GDN, cauda pesoAB presente ou faixa fora do bloco.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Saída GDN sobreposta à recorrência. A faixa sai pelas mesmas peças da rota inteira
 *   (lancar_saida_dividida), com o mesmo plano (grupoM1, S1). x e saidaF32 avançam
 *   inicioM linhas, m vira quantidadeM. A soma em K de cada elemento não depende de M nem do ladrilho N, então os
 *   bits publicados são os da rota inteira. Sem barreira, o pacote só é processado depois de o pacote
 *   anterior do fluxo começar (despacho em ordem); quem chama garante que esse anterior tem barreira e que
 *   as linhas lidas já estavam completas quando ele começou, e que nada concorrente lê ou grava a faixa.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_saida_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                          bool semBarreira, hipStream_t fluxo) {
    if (entrada.n != int(dimensoes_modelo::OCULTO) || entrada.k != int(dimensoes_modelo::GDN_DIM_V) ||
        inicioM < 0 || quantidadeM < 128 ||
        inicioM % 128 || quantidadeM % 128 || inicioM > entrada.m - quantidadeM)
        throw std::invalid_argument("GDN output row range outside the contract");
    if (entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("row-wise GDN output does not support INT8 pesoAB tail");
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.x += size_t(inicioM) * size_t(dados.passoX);
    dados.saidaF32 += size_t(inicioM) * size_t(entrada.n);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.passoK != 64 || p.partesK != 1 || p.grupoM != 1 || p.bytesContadores)
        throw std::invalid_argument("GDN output by rows plan without K64/S1/grupoM1");
    dados.grupoM = p.grupoM;
    lancar_saida_dividida(dados, semBarreira, fluxo);
}

/**
 * Lança a cauda de 1 a 64 linhas da última faixa da entrada GDN blocada, com ou sem bit de barreira.
 * @param dados parâmetros da faixa já ajustados por lancar_densa_entrada_GDN_linhas (x e saidaF32 na primeira linha
 *   da faixa, m = linhas da faixa, passoSaidaF32 = N).
 * @param principais linhas da faixa já cobertas pelo lançamento principal, múltiplo de 128.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch), como o principal da faixa.
 * @param fluxo o mesmo stream do principal, logo depois dele.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument cauda fora de 1..64 linhas.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc O caso F32_GDN_BLOCADA de lancar_cauda_densa (mesmo plano planejar_cauda_densa no contrato F32, mesmos
 *   deslocamentos de x e saidaF32 por principais linhas e a mesma instância gemm_denso_blocos<64,128,32,4,1,
 *   F32_GDN_BLOCADA>, ou a de peso MXFP4 no modo -fast), lançado por hipExtLaunchKernel para
 *   poder ir sem barreira. A cauda grava linhas disjuntas das do
 *   principal e só lê o x da faixa, completo antes do pacote anterior com barreira; o consumidor seguinte do fluxo (a
 *   faixa 1 compactada) tem barreira e espera os dois.
 */
inline void lancar_cauda_entrada_GDN_linhas(const ParametrosDensos& dados, int principais, bool semBarreira,
                                            hipStream_t fluxo) {
    const PlanoDenso plano = planejar_cauda_densa(ModoSaidaDensa::F32, dados.m - principais, dados.n, dados.k);
    ParametrosDensos cauda = dados;
    cauda.m = dados.m - principais;
    cauda.x += size_t(principais) * size_t(dados.passoX);
    cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
    cauda.grupoM = plano.grupoM;
    void* argumentos[] = {&cauda};
    // Mesmas instâncias de lancar_cauda_densa no caso F32_GDN_BLOCADA, inclusive as do peso MXFP4 do modo -fast.
    static_assert(dimensoes_modelo::OCULTO != dimensoes_modelo::GDN_DIM_V &&
                  dimensoes_modelo::OCULTO != dimensoes_modelo::ATENCAO_DIM, "the GDN input always uses the K32 step");
    const void* funcao = !cauda.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, true>);
    const uint32_t blocos = cauda.pesoMXFP4
        ? uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128)
        : plano.blocos;
    exigir_densa_hip(hipExtLaunchKernel(
        funcao,
        dim3(blocos), dim3(plano.threads), argumentos, 0, fluxo, nullptr, nullptr,
        semBarreira ? hipExtAnyOrderLaunch : 0), "launch GDN input tail by rows");
    exigir_densa_hip(hipGetLastError(), "launch GDN input tail by rows");
}

/**
 * Lança a entrada GDN F32 blocada N256 só para uma faixa de linhas (tokens) do bloco.
 * @param entrada bancos e forma do bloco inteiro (entrada GDN: M de 256 a 2048, N16480, K2560).
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, múltipla de 128 (na última faixa do bloco, qualquer valor >= 128).
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora da entrada GDN ou faixa fora do bloco.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Mesma instância gemm_denso_blocos<128,256,64,4,1,F32_GDN_BLOCADA> e mesmas threads de lancar_densa
 *   (nenhuma instância nova). x avança inicioM linhas; saidaF32 avança inicioM·N, que é o deslocamento da
 *   bijeção blocada para tokens múltiplos de 16 (posicao_projecao_GDN_blocada(t + inicioM, c, N) =
 *   posicao_projecao_GDN_blocada(t, c, N) + inicioM·N); m vira quantidadeM. A soma em K de cada elemento não
 *   depende de M nem da ordem da grade (grupoM do plano da faixa), então os bits publicados são os da rota
 *   inteira. Sem barreira, o pacote só é processado depois de o anterior do fluxo começar; quem chama garante que
 *   nada concorrente lê ou grava a faixa nem o x dela.
 *   O bloco pode ter de 256 a 2048 linhas e a
 *   última faixa do bloco pode ter quantidade não múltipla de 128 (linhas_principais_entrada_GDN_faixa): o principal
 *   cobre ⌈principais/128⌉ linhas de ladrilho na mesma instância e, com resto de 1 a 64 linhas, a cauda vai a
 *   lancar_cauda_entrada_GDN_linhas com o mesmo bit de barreira. É a divisão que lancar_densa faz no bloco inteiro,
 *   então cada linha sai da mesma instância que a calcularia na rota inteira.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_entrada_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                            bool semBarreira, hipStream_t fluxo) {
    if (entrada.n != int(dimensoes_modelo::GDN_LINHAS_ENTRADA) || entrada.k != int(dimensoes_modelo::OCULTO))
        throw std::invalid_argument("GDN input row range outside the contract");
    const int principais = linhas_principais_entrada_GDN_faixa(entrada.m, inicioM, quantidadeM);
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.x += size_t(inicioM) * size_t(dados.passoX);
    dados.saidaF32 += size_t(inicioM) * size_t(entrada.n);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.partesK != 1 || p.bytesContadores)
        throw std::invalid_argument("GDN input by rows plan without S1");
    dados.grupoM = p.grupoM;
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    ParametrosDensos principal = dados;
    principal.m = principais;
    const int nLanc = colunas_efetivas_mxfp4(principal);
    const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
    void* argumentos[] = {&principal};
    const void* funcao = dados.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA>);
    exigir_densa_hip(hipExtLaunchKernel(
        funcao,
        dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
        semBarreira ? hipExtAnyOrderLaunch : 0), "launch GDN input by rows");
    exigir_densa_hip(hipGetLastError(), "launch GDN input by rows");
    if (principais != dados.m) lancar_cauda_entrada_GDN_linhas(dados, principais, semBarreira, fluxo);
    if (dados.pesoAB) {
        lancar_sobrescrever_portas_ab(dados, true, fluxo);
    }
}

/**
 * Produz os primeiros canais FP32 da cadeia mista GPU/NPU, com peso INT8.
 * @param entrada bancos completos; n é Ntotal e saidaF32 é a base de Y.
 * @param quantidadeN canais [0, quantidadeN) calculados na GPU, abaixo de Ntotal.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza a NPU nem as gravações da outra faixa.
 * @throws std::invalid_argument Forma, banco ou intervalo inválidos.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc O consumidor NPU possui a faixa complementar e faz a dependência explícita antes de consumir Y completo.
 *   A saída conserva o passo Ntotal. Usa a instância F32 N256.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_faixa_INT8(const ParametrosDensos& entrada, int quantidadeN, hipStream_t fluxo) {
    validar_densa(entrada, ModoSaidaDensa::F32, 0, 0);
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    if (entrada.pesoMXFP4 || entrada.m < LINHAS || entrada.k % 64 || quantidadeN < COLUNAS || quantidadeN >= entrada.n)
        throw std::invalid_argument("dense range outside the bank channels");
    const PlanoDenso plano = planejar_densa(ModoSaidaDensa::F32, entrada.m, entrada.n, entrada.k);
    ParametrosDensos dados = completar_passos_densa(entrada);
    dados.n = quantidadeN;
    dados.passoSaidaF32 = entrada.n;
    dados.grupoM = plano.grupoM;
    const int blocos = ((dados.m + LINHAS - 1) / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
    gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32><<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch GPU dense range");
}

#undef MK395_LINK_LANCADOR_DENSO
#endif  // MK395_SO_DECLARAR_LANCADOR_DENSO

}  // namespace megakernel::prefill_denso
