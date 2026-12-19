/**
 * DRAFT-PREFILL-BLOCO: executor HIP do caminho de bloco do draft-prefill MTP e a sua reserva antes do Engram.
 *
 * Responsabilidades:
 * - normas Gemma e soma do prólogo do draft em M linhas por lançamento, com as primitivas draft_a16 do persistente;
 * - calcular o KV do draft de cada sub-bloco do prompt com os kernels de bloco do prefill (embedding + norma Gemma
 *   fundidos em registradores, GEMM WMMA W8A16/MXFP4 F32, soma do prólogo + norma HC fundidas, mistura HC de bloco e
 *   preparação QSA de M linhas) sobre os pesos da camada MTP do re-draft M1 (ExecutorDraftPrefillBlocoHIP);
 * - reservar a arena e os dois eventos temporizados do caminho antes do Engram (ReservaDraftPrefillBlocoHIP).
 *
 * @package megakernel.host_win
 * @llmdoc Só entra em ação com draft_prefill_caminho=bloco; sem a opção nada aqui é construído nem lançado. Origem:
 *   frente A do decode (decode-draft-prefill-m2048-r1), rebaseada na árvore do 262k (CONTEXTO-262K-r4, cópia DEC26-E01-262K) com a lógica
 *   num header próprio e só ganchos no mk395_host.cpp e no modo_serve.h; portada sem mudança de lógica para a DLL de
 *   lote B4 (E01-PORTE-B4-20261202). No lote, uma reserva (arena e eventos) serve às N vagas, porque o draft-prefill
 *   de uma vaga roda na thread dela, com o lote do decode fechado, e termina (uma espera) antes da linha seguinte de
 *   qualquer vaga; cada vaga tem o seu executor, ligado aos caches do draft M1 dela. Bits: as normas do prólogo, a soma e a
 *   preparação QSA são as mesmas funções de device do persistente (mesmos bits por linha para a mesma entrada); os
 *   GEMMs W8A16 (fc_embedding, fc_hidden, HC baixo e cima, entrada QSA) e a norma HC são os de bloco do prefill, com
 *   outra ordem de soma, então o KV do draft pode mudar de bits. A saída greedy é decidida pelo verify.
 */
#pragma once
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "draft_prefill_bloco.h"
#include "executor_prefill_grande_hip.h"
#include "../native/gfx1151/draft_mtp/draft_a16_device.h"
#include "../native/gfx1151/dimensoes_modelo.h"

namespace megakernel::host_win {

static_assert(::draft_a16::THREADS == 128 && ::draft_a16::OCULTO == uint32_t(dimensoes_modelo::OCULTO) &&
              ::draft_a16::LARGURA_HIDDEN == REDRAFT_LARGURA_HIDDEN,
              "caminho de bloco do draft-prefill com as constantes do prólogo a16");

/**
 * Norma Gemma do prólogo do draft em M linhas de uma vez (pre_fc_norm_embedding ou pre_fc_norm_hidden).
 * @tparam N 2560 (linha do embedding) ou 10240 (resíduo HC alvo da linha anterior)
 * @param fonte primeira linha F32 da fonte, alinhada a 16 B
 * @param passoFonte floats entre linhas consecutivas da fonte
 * @param fronteira hidden F32[N] da linha 0 (fronteira) ou nulo; com ele a linha r ≥ 1 lê a linha r − 1 da fonte
 * @param peso peso Gemma [N] (BF16 ou F32), aplicado como 1 + w
 * @param pesoF32 o peso é F32
 * @param saida BF16[M][N] contígua
 * @return void
 * @llmdoc Grade M, 128 threads: uma linha por CTA com a primitiva draft_a16::norma_linha do persistente (CORPO 69 a16),
 *   então cada linha sai com os mesmos bits da microjanela para a mesma entrada. A LDS dos 4 parciais é um __shared__
 *   deste kernel.
 */
template <uint32_t N>
__global__ void __launch_bounds__(128) normar_linhas_draft_bloco(const float* fonte, uint64_t passoFonte,
    const float* fronteira, const void* peso, bool pesoF32, uint16_t* saida) {
    __shared__ float parciais[4];
    const uint32_t linha = blockIdx.x;
    const float* x = !fronteira ? fonte + uint64_t(linha) * passoFonte
                   : linha ? fonte + uint64_t(linha - 1) * passoFonte : fronteira;
    ::draft_a16::norma_linha<N>(x, peso, pesoF32, saida + uint64_t(linha) * N, parciais);
}

/**
 * Funde desquantização do embedding (texto INT8 ou vetor multimodal BF16) com a norma Gemma pre_fc_norm_embedding e
 * gravação de comprimentos em registradores (Onda 9B P9.2, δ = 0).
 *
 * @param entrada descritor EntradaPrefill (tokens, peso, escala, origemPorSlot/vetores opcionais, comprimentos e posicao)
 * @param pesoNorm peso Gemma [OCULTO] (BF16 ou F32)
 * @param pesoF32 true se pesoNorm é F32
 * @param saida BF16[M][OCULTO] contígua
 * @return void
 * @llmdoc Grade (M) × 128 threads: elimina a gravação intermediária de 4 × OCULTO F32 (83,9 MB/sub-bloco) em expandido
 *   e a releitura de 21,0 MB, mantendo POR = OCULTO / 512 float4 em VGPRs e 16 B de LDS (parciais[4]), com a mesma
 *   aritmética exata de expandir_embedding + draft_a16::norma_linha<OCULTO>.
 */
__global__ void __launch_bounds__(128) entrada_normar_embedding_draft_bloco(const prefill_grande::EntradaPrefill entrada,
    const void* __restrict__ pesoNorm, bool pesoF32, uint16_t* __restrict__ saida) {
#pragma clang fp contract(off)
    __shared__ float parciais[4];
    constexpr uint32_t N = ::draft_a16::OCULTO;
    constexpr uint32_t POR = N / (4u * ::draft_a16::THREADS);
    const uint32_t linha = blockIdx.x;
    const uint32_t j = threadIdx.x;
    if (j == 0) entrada.comprimentos[linha] = entrada.posicao + int32_t(linha);

    const int32_t origem = entrada.origemPorSlot ?
        entrada.origemPorSlot[entrada.slotPrimeiraLinha + int32_t(linha)] : -1;
    float4 v_reg[POR];
    float soma = 0.0f;
    if (origem >= 0) {
        const ushort4* vetor = reinterpret_cast<const ushort4*>(entrada.vetores + uint64_t(origem) * N);
#pragma unroll
        for (uint32_t i = 0; i < POR; ++i) {
            const ushort4 b = vetor[j + ::draft_a16::THREADS * i];
            const float4 vf = make_float4(f3_qsahc::bf16_para_f32(b.x), f3_qsahc::bf16_para_f32(b.y),
                                          f3_qsahc::bf16_para_f32(b.z), f3_qsahc::bf16_para_f32(b.w));
            v_reg[i] = vf;
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.x, vf.x));
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.y, vf.y));
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.z, vf.z));
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.w, vf.w));
        }
    } else {
        const uint64_t token = uint64_t(entrada.tokens[linha]);
        const char4* w = reinterpret_cast<const char4*>(entrada.peso + token * N);
        const float s = entrada.escala[token];
        auto conv = [s](signed char q) {
            return f3_qsahc::bf16_para_f32(f3_qsahc::f32_para_bf16(__fmul_rn(float(q), s)));
        };
#pragma unroll
        for (uint32_t i = 0; i < POR; ++i) {
            const char4 q = w[j + ::draft_a16::THREADS * i];
            const float4 vf = make_float4(conv(q.x), conv(q.y), conv(q.z), conv(q.w));
            v_reg[i] = vf;
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.x, vf.x));
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.y, vf.y));
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.z, vf.z));
            soma = ::draft_a16::somar(soma, ::draft_a16::multiplicar(vf.w, vf.w));
        }
    }
    for (uint32_t d = 16; d; d /= 2) soma = ::draft_a16::somar(soma, __shfl_down(soma, d, 32));
    if (j % 32 == 0) parciais[j / 32] = soma;
    __syncthreads();
    const float total = ::draft_a16::somar(::draft_a16::somar(parciais[0], parciais[1]),
                                           ::draft_a16::somar(parciais[2], parciais[3]));
    const float media = total / float(N);
    const float inversa = 1.0f / sqrtf(::draft_a16::somar(media, __uint_as_float(::draft_a16::EPS_BITS)));
    uint2* y4 = reinterpret_cast<uint2*>(saida + uint64_t(linha) * N);
#pragma unroll
    for (uint32_t i = 0; i < POR; ++i) {
        const uint32_t g = j + ::draft_a16::THREADS * i;
        const float4 vf = v_reg[i];
        const float4 p = ::draft_a16::peso_grupo(pesoNorm, pesoF32, g);
        const auto um = [inversa](float xi, float wi) {
            return uint32_t(::draft_a16::rne_bf16(
                ::draft_a16::multiplicar(::draft_a16::multiplicar(xi, inversa), ::draft_a16::somar(1.0f, wi))));
        };
        y4[g] = make_uint2(um(vf.x, p.x) | (um(vf.y, p.y) << 16), um(vf.z, p.z) | (um(vf.w, p.w) << 16));
    }
}

/**
 * Funde soma do prólogo do draft (fc_hidden + fc_embedding) + norma HC pré-atenção + zeragem dos contadores split-K
 * do HC baixo sem materializar nem reler residuoMTP na VRAM (Onda 9B P9.2, δ = 0).
 *
 * @param fcHidden F32[M][4][OCULTO]
 * @param fcEmbedding F32[M][OCULTO]
 * @param pesoNorma F32[4][OCULTO] (mtp.hc_attn.norma_hc)
 * @param normado destino BF16[M][4][OCULTO]
 * @param contadores contadores split-K do HC baixo seguinte
 * @param quantidadeContadores quantidade de contadores a zerar no bloco (0, 0)
 * @return void
 * @llmdoc Grade (4, M) × 256 threads. Elimina 167,8 MB/sub-bloco de escrita+leitura de residuoMTP (671 MB em 8k),
 *   preservando a mesma soma FP32 RN e a mesma redução RMS de hc_normar_zerando_contadores<false>.
 */
__global__ void __launch_bounds__(256) somar_prologo_normar_hc_draft_bloco(const float* __restrict__ fcHidden,
    const float* __restrict__ fcEmbedding, const float* __restrict__ pesoNorma, uint16_t* __restrict__ normado,
    uint32_t* __restrict__ contadores, uint32_t quantidadeContadores) {
#pragma clang fp contract(off)
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (uint32_t i = threadIdx.x; i < quantidadeContadores; i += 256u) {
            __hip_atomic_store(&contadores[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __shared__ float parciais[8];
    constexpr int HID = f3_qsahc::HIDDEN;
    constexpr int POR = HID / 256;
    const int ramo = int(blockIdx.x);
    const int linha = int(blockIdx.y);
    const int t = int(threadIdx.x);
    const size_t baseRamo = (size_t(linha) * f3_qsahc::HC + size_t(ramo)) * size_t(HID);
    const size_t baseEmb = size_t(linha) * size_t(HID);

    float vals[POR];
    float pesos[POR];
    float soma = 0.0f;
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        const float v = __fadd_rn(__builtin_nontemporal_load(&fcHidden[baseRamo + d]), fcEmbedding[baseEmb + d]);
        vals[e] = v;
        pesos[e] = pesoNorma[ramo * HID + d];
        soma += v * v;
    }
    soma = f3_qsahc::soma_wave32(soma);
    if ((t & 31) == 0) parciais[t >> 5] = soma;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += parciais[w];
    const float inv = rsqrtf(total / float(HID) + f3_qsahc::EPS);
#pragma unroll
    for (int e = 0; e < POR; ++e) {
        const int d = t + 256 * e;
        normado[baseRamo + d] = f3_qsahc::f32_para_bf16(vals[e] * inv * (1.0f + pesos[e]));
    }
}

/**
 * Marca com sentinela BF16 quiet-NaN (`0x7fc07fc0u`) o primeiro `uint4` de cada grupo comprimido QSA nas páginas
 * lógicas `[paginaInicio, paginaFim)` omitidas pela janela final do `draft_prefill_bloco` em `B=1` com DFlash2.
 *
 * @param tabela tabela de páginas QSA do draft (`I32 [capacidadeTokens / 16]`)
 * @param cacheComp cache de chaves comprimidas QSA do draft (`BF16 [paginas][4][128]`)
 * @param paginaInicio primeira página lógica omitida
 * @param totalGrupos total de grupos de 4 tokens (`(paginaFim - paginaInicio) * 4`)
 * @return void
 * @llmdoc Grid `(ceil(totalGrupos / 256))` × `256` (`24 KiB` escritos em 8k -> `< 5 µs`, sem `hipMemset`).
 */
__global__ void __launch_bounds__(256) marcar_paginas_omitidas_qsa_draft_bloco(const int32_t* __restrict__ tabela,
                                                                               uint16_t* __restrict__ cacheComp,
                                                                               uint32_t paginaInicio,
                                                                               uint32_t totalGrupos) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= totalGrupos) return;
    const uint32_t p_log = paginaInicio + (idx >> 2);
    const uint32_t off = idx & 3u;
    const int32_t pag = tabela[p_log];
    uint4* comp = reinterpret_cast<uint4*>(
        cacheComp + (size_t(pag) * size_t(f3_qsahc::PAGINA / f3_qsahc::COMPRESSAO) + size_t(off)) *
                        size_t(f3_qsahc::DIM_IDX));
    comp[0] = make_uint4(0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u);
}

/**
 * Bytes alinhados dos parciais e contadores split-K do HC baixo de `linhas` linhas.
 * @param linhas linhas do sub-bloco
 * @return uint64_t bytes da região TEMP_HC do caminho de bloco
 * @throws std::invalid_argument forma densa recusada pelo planejador
 * @llmdoc O mesmo planejar_densa HC_BAIXO (N324, K10240) que o misturador não final do prefill usa.
 */
inline uint64_t bytes_temporarios_HC_draft_bloco(uint32_t linhas) {
    const auto plano = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_BAIXO, int(linhas),
                                                     dimensoes_modelo::HC_LINHAS_BAIXO, dimensoes_modelo::HC_LARGURA);
    return prefill_grande::alinhar_bytes(plano.bytesParciais) + prefill_grande::alinhar_bytes(plano.bytesContadores);
}

/**
 * Executor HIP do caminho de bloco do draft-prefill (DRAFT-PREFILL-BLOCO).
 * @llmdoc Por sub-bloco, no fluxo nulo (o mesmo do prefill e do lote do draft-prefill), sem cerca entre operadores:
 *   entrada e norma Gemma do embedding fundidas em registradores (entrada_normar_embedding_draft_bloco, que também grava
 *   os comprimentos da QSA) → fc_embedding (GEMM F32 OCULTO×OCULTO) → norma do hidden (draft_a16, linha 0 da fronteira
 *   pelo anterior HOST) → fc_hidden (GEMM F32 de 4M linhas) → soma do prólogo + norma HC + zeragem dos contadores
 *   split-K fundidos sem materializar residuoMTP (somar_prologo_normar_hc_draft_bloco) → HC baixo/cima de bloco
 *   (enfileirar_misturador) → entrada QSA (GEMM F32 ATENCAO_LINHAS_ENTRADA×OCULTO) →
 *   prefill_recorrencias::lancar_preparacao_QSA de M linhas com deslocamento_rope 1 (8 ondas/CTA), que grava K, V, raw
 *   e comprimida nos caches do draft. Atenção, o_proj, MoE e cabeça do MTP não entram (o re-draft também os recorta).
 *   Não aloca: arena e eventos vêm da ReservaDraftPrefillBlocoHIP, feita antes do Engram. Com a entrada multimodal da
 *   requisição (definir_multimodal), as linhas de imagem recebem o vetor do slot do token (comprimento + 1) e a
 *   preparação QSA gira pelas posições T, H e W desse slot, como o MTP da referência.
 */
class ExecutorDraftPrefillBlocoHIP final : public ExecutorDraftPrefillBlocoMTP {
    VinculosDraftPrefillBlocoMTP v_;
    OrcamentoDraftPrefillBlocoMTP orcamento_;
    uint64_t arena_ = 0;
    hipEvent_t inicio_ = nullptr, fim_ = nullptr;
    int64_t* stagingTokens_ = nullptr;
    float* stagingAnteriores_ = nullptr;
    double ultimoGPU_ = 0.0;
    const prefill_grande::EntradaMultimodalPrefill* multimodal_ = nullptr;  ///< requisição aberta; nulo = texto puro

    /**
     * Ponteiro de uma região da arena.
     * @tparam T tipo do elemento
     * @param deslocamento deslocamento da região
     * @return T* endereço GPU, sem desreferência no HOST
     * @llmdoc Só aritmética de endereço.
     */
    template <class T>
    T* regiao(uint64_t deslocamento) const { return reinterpret_cast<T*>(arena_ + deslocamento); }

    /**
     * Converte um endereço emprestado no tipo do kernel.
     * @tparam T tipo do elemento
     * @param endereco endereço GPU
     * @return T* o mesmo endereço
     * @llmdoc Só conversão.
     */
    template <class T>
    static T* ponteiro(uint64_t endereco) { return reinterpret_cast<T*>(endereco); }

    /**
     * Converte erro HIP em exceção.
     * @param erro retorno HIP
     * @param etapa nome da etapa
     * @return void
     * @throws std::runtime_error erro HIP
     * @llmdoc Não sincroniza.
     */
    static void exigir(hipError_t erro, const char* etapa) {
        if (erro != hipSuccess) throw std::runtime_error(std::string("draft-prefill de bloco, ") + etapa + ": " +
                                                         hipGetErrorString(erro));
    }

    /**
     * Enfileira um GEMM W8A16 ou W4A16 MXFP4 de bloco com saída F32.
     * @param peso projeção INT8[N][K] ou U8_MXFP4_DENSA
     * @param escala escala F32[N] ou E8M0_DENSA
     * @param x ativação BF16[M][K]
     * @param m linhas
     * @param n saídas
     * @param k colunas reduzidas
     * @param saida F32[M][N]
     * @param mxfp4 true quando peso e escala estão em MXFP4 ladrilhado N16×K32 (modo=5)
     * @return void
     * @throws std::invalid_argument forma sem contrato de produção ou banco desalinhado
     * @throws std::runtime_error lançamento recusado
     * @llmdoc As formas 2560×2560 e 13952×2560 são do contrato denso (forma_densa_existente); o plano escolhe a
     *   geometria e o grupoM. Saída F32 linear (não a blocada da QSA do prefill), que é o que qsa_preparar lê.
     */
    static void densa(uint64_t peso, uint64_t escala, const uint16_t* x, uint32_t m, int n, int k, float* saida,
                      bool mxfp4) {
        prefill_denso::ParametrosDensos dados{};
        if (mxfp4) {
            dados.pesoMXFP4 = ponteiro<const uint8_t>(peso);
            dados.escalaE8M0 = ponteiro<const uint8_t>(escala);
        } else {
            dados.peso = ponteiro<const int8_t>(peso);
            dados.escala = ponteiro<const float>(escala);
        }
        dados.x = x;
        dados.m = int(m); dados.n = n; dados.k = k; dados.saidaF32 = saida;
        prefill_denso::lancar_densa(dados, prefill_denso::ModoSaidaDensa::F32, 0, 0, nullptr);
    }

    /**
     * Enfileira o draft de um sub-bloco, já com IDs e anterior copiados para a arena.
     * @param linhas linhas do draft do sub-bloco (1..orcamento_.linhas)
     * @param tokens IDs I64[linhas] na arena
     * @param fronteira hidden F32[10240] da linha 0 na arena, ou nulo sem fronteira
     * @param residuo resíduo HC alvo F32 do sub-bloco (linha r − 1 com fronteira, r sem ela)
     * @param primeiroComprimento comprimento da linha 0
     * @return void
     * @throws std::runtime_error ou std::invalid_argument contrato ou lançamento recusado por um operador
     * @llmdoc Ordem e reaproveitamento das regiões em OrcamentoDraftPrefillBlocoMTP; nenhuma espera do HOST.
     */
    void enfileirar_bloco(uint32_t linhas, const int64_t* tokens, const float* fronteira, const float* residuo,
                          int32_t primeiroComprimento) {
        const auto& o = orcamento_;
        // Span nominal de o.residuo exigido pelo contrato não nulo de conferir_entrada; entrada_normar_embedding_draft_bloco
        // e somar_prologo_normar_hc_draft_bloco operam em registradores sem gravar nem ler o.residuo (usado adiante por Q+IQ).
        auto* expandido = regiao<float>(o.residuo);
        auto* normado = regiao<uint16_t>(o.normado);
        auto* projecao = regiao<float>(o.projecao);
        auto* normaEmbedding = regiao<uint16_t>(o.normaEmbedding);
        auto* fcEmbedding = regiao<float>(o.fcEmbedding);
        auto* mistura = regiao<uint16_t>(o.mistura);
        auto* comprimentos = regiao<int32_t>(o.comprimentos);
        // Linha r do draft: token do slot primeiroComprimento + r + 1, o mesmo vetor e as mesmas posições do alvo.
        const prefill_grande::EntradaPrefill entrada = prefill_grande::com_multimodal({tokens,
            ponteiro<const int8_t>(v_.embedding), ponteiro<const float>(v_.escalaEmbedding), expandido, comprimentos,
            linhas, primeiroComprimento}, multimodal_, primeiroComprimento + 1);
        prefill_grande::conferir_entrada(entrada,
            uint64_t(linhas) * 8, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO,
            uint64_t(dimensoes_modelo::VOCABULARIO) * 4, uint64_t(o.linhas) * dimensoes_modelo::HC_LARGURA * 4,
            uint64_t(o.linhas) * 4);
        hipLaunchKernelGGL(entrada_normar_embedding_draft_bloco, dim3(linhas), dim3(::draft_a16::THREADS), 0,
                           nullptr, entrada, ponteiro<const void>(v_.normaEmbedding), v_.normaEmbeddingF32,
                           normaEmbedding);
        exigir(hipGetLastError(), "entrada e norma do embedding");
        densa(v_.fcEmbedding, v_.escalaFcEmbedding, normaEmbedding, linhas, dimensoes_modelo::OCULTO,
              dimensoes_modelo::OCULTO, fcEmbedding, v_.mxfp4);
        hipLaunchKernelGGL(normar_linhas_draft_bloco<::draft_a16::LARGURA_HIDDEN>, dim3(linhas),
                           dim3(::draft_a16::THREADS), 0, nullptr, residuo, uint64_t(dimensoes_modelo::HC_LARGURA),
                           fronteira, ponteiro<const void>(v_.normaHidden), v_.normaHiddenF32, normado);
        exigir(hipGetLastError(), "norma do hidden");
        densa(v_.fcHidden, v_.escalaFcHidden, normado, dimensoes_modelo::HC_RAMOS * linhas, dimensoes_modelo::OCULTO,
              dimensoes_modelo::OCULTO, projecao, v_.mxfp4);
        const std::pair<uint64_t, uint64_t> temporarios{arena_ + o.temporariosHC, o.bytesTemporariosHC};
        const auto reservaHC = prefill_grande::reservar_contadores_HC_baixo(linhas, false, temporarios);
        const uint32_t qtdContadoresHC = uint32_t(reservaHC.plano.bytesContadores / sizeof(uint32_t));
        if (!reservaHC.contadores || !qtdContadoresHC)
            throw std::runtime_error("contadores do HC baixo ausentes na soma e norma HC do draft-prefill");
        const uint64_t bytesContadoresHC = uint64_t(qtdContadoresHC) * sizeof(uint32_t);
        const uint64_t bytesProjecaoHC = prefill_grande::multiplicar_bytes(linhas, dimensoes_modelo::HC_LARGURA * 4);
        const uint64_t bytesFcEmb = prefill_grande::multiplicar_bytes(linhas, dimensoes_modelo::OCULTO * 4);
        const uint64_t bytesNormadoHC = prefill_grande::multiplicar_bytes(linhas, dimensoes_modelo::HC_LARGURA * 2);
        constexpr uint64_t bytesPesoNormaHC = uint64_t(dimensoes_modelo::HC_LARGURA) * 4;
        const float* const pesoNormaHC = ponteiro<const float>(v_.normaHC);
        if (prefill_grande::intervalos_sobrepostos(reservaHC.contadores, bytesContadoresHC, projecao, bytesProjecaoHC) ||
            prefill_grande::intervalos_sobrepostos(reservaHC.contadores, bytesContadoresHC, fcEmbedding, bytesFcEmb) ||
            prefill_grande::intervalos_sobrepostos(reservaHC.contadores, bytesContadoresHC, normado, bytesNormadoHC) ||
            prefill_grande::intervalos_sobrepostos(reservaHC.contadores, bytesContadoresHC, pesoNormaHC, bytesPesoNormaHC))
            throw std::runtime_error("contadores do HC baixo sobrepõem um span da soma e norma HC do draft-prefill");
        if (prefill_grande::intervalos_sobrepostos(pesoNormaHC, bytesPesoNormaHC, normado, bytesNormadoHC))
            throw std::runtime_error("norma HC do draft-prefill: w_norma sobrepõe o normado");
        hipLaunchKernelGGL(somar_prologo_normar_hc_draft_bloco, dim3(dimensoes_modelo::HC_RAMOS, linhas), dim3(256), 0,
                           nullptr, projecao, fcEmbedding, pesoNormaHC, normado, reservaHC.contadores, qtdContadoresHC);
        exigir(hipGetLastError(), "soma do prólogo e norma HC");
        const auto* contadores = reservaHC.contadores;
        const prefill_grande::PesosHC pesosHC{ponteiro<const float>(v_.normaHC), ponteiro<const int8_t>(v_.baixoHC),
            ponteiro<const float>(v_.escalaBaixoHC), ponteiro<const int8_t>(v_.cimaHC),
            ponteiro<const float>(v_.escalaCimaHC)};
        prefill_grande::enfileirar_misturador(pesosHC, linhas, normado, regiao<uint16_t>(o.baixo),
            regiao<float>(o.injecao), mistura, temporarios.first, temporarios.second, false, nullptr, {}, nullptr, {},
            nullptr, nullptr, false, contadores);
        densa(v_.entradaQSA, v_.escalaEntradaQSA, mistura, linhas, dimensoes_modelo::ATENCAO_LINHAS_ENTRADA,
              dimensoes_modelo::OCULTO, projecao, v_.mxfp4);
        f3_qsahc::ParamPreparar preparar{};
        preparar.entrada = projecao;
        preparar.w_qnorm = ponteiro<const float>(v_.qNorma); preparar.w_knorm = ponteiro<const float>(v_.kNorma);
        preparar.w_iqnorm = ponteiro<const float>(v_.iqNorma); preparar.w_iknorm = ponteiro<const float>(v_.ikNorma);
        preparar.frequencias = ponteiro<const float>(v_.frequencias);
        preparar.comprimentos = comprimentos;
        preparar.tabela = ponteiro<const int>(v_.tabela); preparar.passo_tabela = 0;
        preparar.cache_k = ponteiro<uint16_t>(v_.cacheK); preparar.cache_v = ponteiro<uint16_t>(v_.cacheV);
        preparar.escala_k = v_.escalaK ? ponteiro<float>(v_.escalaK) : nullptr;
        preparar.escala_v = v_.escalaV ? ponteiro<float>(v_.escalaV) : nullptr;
        preparar.cache_raw = ponteiro<uint16_t>(v_.cacheRaw); preparar.cache_comp = ponteiro<uint16_t>(v_.cacheComp);
        preparar.q = regiao<uint16_t>(o.residuo);
        preparar.iq = regiao<float>(o.residuo +
                                    prefill_grande::alinhar_bytes(uint64_t(o.linhas) * dimensoes_modelo::ATENCAO_DIM * 2));
        preparar.carimbos = nullptr;
        preparar.deslocamento_rope = 1;
        preparar.rope_por_slot = entrada.origemPorSlot ? multimodal_->ropePorSlot : nullptr;
        prefill_recorrencias::lancar_preparacao_QSA(preparar, linhas, false, nullptr, primeiroComprimento);
        exigir(hipGetLastError(), "preparação QSA");
    }

public:
    /**
     * Liga vínculos, arena e eventos já reservados.
     * @param vinculos vínculos da camada MTP (resolver_draft_prefill_bloco)
     * @param orcamento conta da arena (orcar_draft_prefill_bloco)
     * @param arena endereço GPU da arena, alinhado a 256 B
     * @param bytesArena bytes reservados
     * @param inicio evento temporizado reservado
     * @param fim evento temporizado reservado
     * @return executor pronto, sem lançar nada
     * @throws std::runtime_error arena nula, desalinhada ou curta, ou evento ausente
     * @llmdoc Não aloca nem libera; a reserva vive até o fim do processo.
     */
    ExecutorDraftPrefillBlocoHIP(const VinculosDraftPrefillBlocoMTP& vinculos,
                                 const OrcamentoDraftPrefillBlocoMTP& orcamento, uint64_t arena, uint64_t bytesArena,
                                 hipEvent_t inicio, hipEvent_t fim,
                                 int64_t* stagingTokens, float* stagingAnteriores)
        : v_(vinculos), orcamento_(orcamento), arena_(arena), inicio_(inicio), fim_(fim),
          stagingTokens_(stagingTokens), stagingAnteriores_(stagingAnteriores) {
        if (!arena || arena % 256 || bytesArena < orcamento.bytes || !inicio || !fim ||
            !stagingTokens || !stagingAnteriores)
            throw std::runtime_error("arena, eventos ou staging fixado do draft-prefill de bloco ausentes ou curtos");
    }

    /**
     * @copydoc ExecutorDraftPrefillBlocoMTP::executar
     * @llmdoc Todas as conferências e as cópias HOST→GPU (IDs I64 e hidden de fronteira de cada sub-bloco em memória
     *   fixada) antes do primeiro lançamento; depois os lançamentos de todos os sub-blocos no fluxo nulo seguidos da
     *   marcação pós-bloco `marcar_paginas_omitidas_qsa_draft_bloco` (quando `paginasOmitidasFim > paginasOmitidasInicio`),
     *   entre os dois eventos, e uma espera. Executar a marcação **depois** de `enfileirar_bloco` garante que o grupo de
     *   fronteira `paginasOmitidasFim * 4 - 1` (cujo 4º slot `ini - 1` é escrito pela linha 0 do primeiro sub-bloco
     *   executado sobre 3 raws omitidos) receba a sentinela NaN quieto `0x7fc07fc0u`. Em erro no enfileiramento, o fluxo
     *   é esperado antes de relançar a causa (a falha secundária não a substitui).
     */
    TemposDraftPrefillMTP executar(const std::vector<BlocoDraftPrefillUnidoMTP>& blocos,
                                   uint32_t paginasOmitidasInicio = 0,
                                   uint32_t paginasOmitidasFim = 0) override {
        const auto& o = orcamento_;
        if (blocos.empty() || blocos.size() > o.blocos)
            throw std::runtime_error("draft-prefill de bloco com sub-blocos fora da reserva");
        const uint64_t maxPaginas = v_.capacidadeTokens / uint64_t(f3_qsahc::PAGINA);
        if (paginasOmitidasFim > paginasOmitidasInicio && uint64_t(paginasOmitidasFim) > maxPaginas)
            throw std::runtime_error("páginas omitidas do draft-prefill de bloco acima da capacidade QSA");
        std::vector<LinhasDraftPrefillBlocoMTP> linhas;
        linhas.reserve(blocos.size());
        for (const auto& bloco : blocos) {
            if (!bloco.plano) throw std::runtime_error("draft-prefill de bloco sem plano");
            linhas.push_back(linhas_draft_prefill_bloco(*bloco.plano, bloco.anterior));
            const uint64_t quantidade = linhas.back().tokens.size();
            if (quantidade > o.linhas) throw std::runtime_error("sub-bloco do draft-prefill acima da capacidade da arena");
            if (quantidade && uint64_t(linhas.back().primeiro_comprimento) + quantidade > v_.capacidadeTokens)
                throw std::runtime_error("draft-prefill de bloco além da capacidade dos caches do draft");
            const uint64_t lidas = quantidade - (linhas.back().fronteira ? 1 : 0);
            if (quantidade && (!bloco.residuo || bloco.residuo % 16 ||
                (lidas && bloco.residuo < arena_ + o.bytes &&
                 arena_ < bloco.residuo + lidas * dimensoes_modelo::HC_LARGURA * 4)))
                throw std::runtime_error("resíduo do draft-prefill de bloco nulo, desalinhado ou sobre a arena");
            if (quantidade)
                (void)prefill_grande::chamada_usa_multimodal(multimodal_,
                                                             int64_t(linhas.back().primeiro_comprimento) + 1, quantidade);
        }
        TemposDraftPrefillMTP tempos;
        const auto inicioEnvio = std::chrono::steady_clock::now();
        try {
            // Staging fixado por sub-bloco + hipMemcpyAsync no stream nulo (zero cópia paginável síncrona).
            for (size_t b = 0; b < blocos.size(); ++b) {
                const auto& l = linhas[b];
                if (l.tokens.empty()) continue;
                int64_t* dstTok = stagingTokens_ + b * o.linhas;
                std::memcpy(dstTok, l.tokens.data(), l.tokens.size() * sizeof(int64_t));
                exigir(hipMemcpyAsync(regiao<int64_t>(o.tokens) + b * o.linhas, dstTok,
                                      l.tokens.size() * sizeof(int64_t), hipMemcpyHostToDevice, nullptr),
                       "cópia assíncrona dos IDs");
                if (l.fronteira) {
                    float* dstAnt = stagingAnteriores_ + b * dimensoes_modelo::HC_LARGURA;
                    std::memcpy(dstAnt, blocos[b].anterior, dimensoes_modelo::HC_LARGURA * sizeof(float));
                    exigir(hipMemcpyAsync(regiao<float>(o.anteriores) + b * dimensoes_modelo::HC_LARGURA, dstAnt,
                                          dimensoes_modelo::HC_LARGURA * sizeof(float), hipMemcpyHostToDevice, nullptr),
                           "cópia assíncrona do hidden de fronteira");
                }
            }
            exigir(hipEventRecord(inicio_, nullptr), "evento de início");
            for (size_t b = 0; b < blocos.size(); ++b) {
                const auto& l = linhas[b];
                if (l.tokens.empty()) continue;
                enfileirar_bloco(uint32_t(l.tokens.size()), regiao<int64_t>(o.tokens) + b * o.linhas,
                                 l.fronteira ? regiao<float>(o.anteriores) + b * dimensoes_modelo::HC_LARGURA : nullptr,
                                 reinterpret_cast<const float*>(blocos[b].residuo), l.primeiro_comprimento);
            }
            if (paginasOmitidasFim > paginasOmitidasInicio) {
                const uint32_t totalGrupos =
                    (paginasOmitidasFim - paginasOmitidasInicio) * uint32_t(f3_qsahc::PAGINA / f3_qsahc::COMPRESSAO);
                hipLaunchKernelGGL(marcar_paginas_omitidas_qsa_draft_bloco, dim3((totalGrupos + 255u) / 256u),
                                   dim3(256u), 0, nullptr, ponteiro<const int32_t>(v_.tabela),
                                   ponteiro<uint16_t>(v_.cacheComp), paginasOmitidasInicio, totalGrupos);
                exigir(hipGetLastError(), "marcar páginas omitidas QSA");
            }
            exigir(hipEventRecord(fim_, nullptr), "evento de fim");
        } catch (...) {
            (void)hipStreamSynchronize(nullptr);
            throw;
        }
        tempos.envio_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inicioEnvio).count();
        const auto inicioConclusao = std::chrono::steady_clock::now();
        exigir(hipStreamSynchronize(nullptr), "conclusão");
        tempos.conclusao_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inicioConclusao).count();
        float ms = 0.0f;
        exigir(hipEventElapsedTime(&ms, inicio_, fim_), "intervalo GPU");
        ultimoGPU_ = ms;
        return tempos;
    }

    /** @copydoc ExecutorDraftPrefillBlocoMTP::ultimo_GPU_ms */
    double ultimo_GPU_ms() const override { return ultimoGPU_; }

    /**
     * @copydoc ExecutorDraftPrefillBlocoMTP::definir_multimodal
     * @llmdoc Só guarda o ponteiro; o executar confere cada sub-bloco contra ele antes do primeiro lançamento.
     */
    void definir_multimodal(const prefill_grande::EntradaMultimodalPrefill* multimodal) override {
        multimodal_ = multimodal;
    }
};

/**
 * Reserva do caminho de bloco do draft-prefill: arena e dois eventos temporizados, feita antes do Engram.
 * @llmdoc Objeto próprio do servir_mtp e do servir_mtp_lote (uma reserva para as N vagas, que nunca rodam o
 *   draft-prefill ao mesmo tempo), para não tocar a ReservaPrefillGrandeHIP (outras frentes a alteram). A arena
 *   vem do alocador da sessão (mk_alocar) e vive até o fim do processo, como as demais reservas da rota grande; os
 *   eventos são liberados no destrutor. Vazia (nada reservado) quando a opção está desligada.
 */
struct ReservaDraftPrefillBlocoHIP {
    OrcamentoDraftPrefillBlocoMTP orcamento{};
    uint64_t arena = 0;
    hipEvent_t inicio = nullptr, fim = nullptr;
    int64_t* stagingTokens = nullptr;
    float* stagingAnteriores = nullptr;

    ReservaDraftPrefillBlocoHIP() = default;
    ReservaDraftPrefillBlocoHIP(const ReservaDraftPrefillBlocoHIP&) = delete;
    ReservaDraftPrefillBlocoHIP& operator=(const ReservaDraftPrefillBlocoHIP&) = delete;

    /**
     * Libera os descritores de evento e stagings fixados reservados, nunca buffers ou sessão.
     * @return void
     * @llmdoc A1.3c: libera stagingTokens e stagingAnteriores (hipHostFree) após concluir eventos.
     */
    ~ReservaDraftPrefillBlocoHIP() {
        if (stagingTokens) (void)hipHostFree(stagingTokens);
        if (stagingAnteriores) (void)hipHostFree(stagingAnteriores);
        for (auto evento : {inicio, fim}) if (evento) {
            const auto erro = hipEventDestroy(evento);
            if (erro != hipSuccess)
                std::fprintf(stderr, "draft-prefill de bloco evento liberar falhou: %s\n", hipGetErrorString(erro));
        }
    }

    /**
     * Reserva a arena, os eventos e os buffers fixados de staging do caminho de bloco.
     * @param sessao sessão do runtime dona da alocação (Host::s)
     * @param capacidadeTokens maior chamada do alvo da rota grande (capacidade_tokens_prefill)
     * @param blocos maior quantidade de sub-blocos numa chamada (LoteDraftPrefillHIP::segmentos_lote)
     * @return void
     * @throws std::runtime_error reserva repetida, orçamento, alocação, staging ou evento recusados
     * @llmdoc A1.3c: aloca stagingTokens e stagingAnteriores em memória fixada (hipHostMallocDefault), um slice
     *   por sub-bloco, eliminando hipMemcpy paginável síncrono no caminho quente.
     */
    void reservar(void* sessao, uint32_t capacidadeTokens, size_t blocos) {
        if (arena) throw std::runtime_error("reserva do draft-prefill de bloco repetida");
        const uint32_t linhas = linhas_draft_prefill_bloco_por_capacidade(capacidadeTokens);
        if (!blocos || blocos > UINT32_MAX) throw std::runtime_error("reserva do draft-prefill de bloco sem sub-blocos");
        orcamento = orcar_draft_prefill_bloco(linhas, uint32_t(blocos), bytes_temporarios_HC_draft_bloco(linhas));
        arena = mk_alocar(sessao, orcamento.bytes);
        if (!arena) throw std::runtime_error(std::string("arena do draft-prefill de bloco: ") + mk_erro(sessao));
        exigir_evento(hipHostMalloc(reinterpret_cast<void**>(&stagingTokens),
                                    size_t(orcamento.blocos) * size_t(orcamento.linhas) * sizeof(int64_t),
                                    hipHostMallocDefault));
        exigir_evento(hipHostMalloc(reinterpret_cast<void**>(&stagingAnteriores),
                                    size_t(orcamento.blocos) * size_t(dimensoes_modelo::HC_LARGURA) * sizeof(float),
                                    hipHostMallocDefault));
        exigir_evento(hipEventCreate(&inicio));
        exigir_evento(hipEventCreate(&fim));
        std::printf("serve reserva_draft_bloco_antes_engram=%llu linhas=%u blocos=%u\n",
            (unsigned long long)orcamento.bytes, orcamento.linhas, orcamento.blocos);
        std::fflush(stdout);
    }

private:
    /**
     * Converte erro HIP da criação de evento em exceção.
     * @param erro retorno HIP
     * @return void
     * @throws std::runtime_error erro HIP
     * @llmdoc Só HOST.
     */
    static void exigir_evento(hipError_t erro) {
        if (erro != hipSuccess)
            throw std::runtime_error(std::string("evento do draft-prefill de bloco: ") + hipGetErrorString(erro));
    }
};

}  // namespace megakernel::host_win
