/**
 * Lançador HIP dos GEMMs densos/HC de bloco grande do porte Windows 395.
 *
 * Responsabilidades:
 * - consumir o contrato C++ puro do executor, sem alocar ou carregar pesos;
 * - zerar contadores S8 no mesmo stream (ou aceitar que o kernel anterior do stream já os zerou, no HC baixo do
 *   prefill grande) e lançar somente variantes de produção;
 * - devolver falhas HIP por exceção explícita, sem sincronização global implícita;
 * - inicializar na GPU os contadores do HC baixo M2048 selecionados pelo chamador;
 * - recusar por exceção o testemunho535, que observava a geometria 32x336 retirada;
 * - selecionar as representações privadas GDN/QSA pelo mesmo plano F32 integral;
 * - em lançamentos MXFP4 com cauda INT8 de portas GDN b|a (pesoAB), restringir a grade MXFP4 às colunas
 *   [0, inicioAB) e enfileirar sobrescrever_portas_ab_denso_w8a16 em [inicioAB, inicioAB + linhasAB) com
 *   hipExtAnyOrderLaunch (memória disjunta, preservando a sobreposição com a recorrência GDN);
 * - lançar a saída GDN K64 por faixa de linhas, com ou sem bit de barreira, para sobrepô-la à recorrência, na
 *   instância 128x128 ou, quando o chamador pede, no ladrilho 128x256 (instância F32 N256);
 * - lançar a entrada GDN N256 blocada por faixa de linhas, com ou sem bit de barreira, na mesma instância da rota
 *   inteira, aceitando blocos de 256 a 2048 linhas e a última faixa com cauda não múltipla de 128 (candidata K2b);
 * - lançar a última linha incompleta (resto de 1 a 64 tokens, como a cauda M1856) com ladrilho 64x128 logo depois
 *   do lançamento principal, no mesmo stream;
 * - lançar o HC baixo no ladrilho 128x336 S8 quando o plano o pede e, no M2048, como 15 linhas 128x336 mais a
 *   última linha em 64x336 sobre fatias disjuntas de parciais/contadores (hipExtAnyOrderLaunch na 2ª etapa), para
 *   fechar as rodadas de CTAs nos 20 WGPs sem barreira intermediária;
 * - lançar o o_proj QSA elegível (m >= 256 múltiplo de 256) inteiro no ladrilho 128x256 (instância F32 N256);
 * - lançar a entrada QSA elegível (m >= 256 múltiplo de 256) e o HC cima com m >= 128 no ladrilho 128x256
 *   (instâncias blocada QSA N256 e HC cima N256), com cauda 64x128 apenas quando sobra resto de 1 a 64 tokens;
 * - exigir no HC cima N256 normado e saidaBF16 disjuntos, condição do epílogo que pede o normado antes de gravar.
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc O consumidor é o executor prefill_grande: reserva os bancos pelo PlanoDenso,
 *   chama lancar_densa em ordem no stream e só reutiliza scratch após a dependência
 *   de execução correspondente. O memset entra na captura junto do lançamento.
 *   O diagnóstico E3 opt-in empresta dois eventos temporizados exclusivos para
 *   um único F32 S1 K32; não cria cercas nem modifica o corpo do GEMM.
 *   F32_GDN_BLOCADA é selecionado pelo executor somente em GDN integral M2048/N16480/K2560
 *   não cedida à NPU, junto do leitor correspondente; a faixa E3 permanece textual e nominalmente original.
 *   O GEMM de entrada GDN blocado usa o passo interno K64 (etapa dupla em LDS).
 *   F32_QSA_BLOCADA é selecionado conjuntamente com a preparação Q/K somente na
 *   QSA integral M2048/M1856/N13952/K2560, sem diagnóstico opt-in nem cessão NPU.
 */
#pragma once
#include <cstdio>
#include <string>
#ifdef MK395_SO_DECLARAR_LANCADOR_DENSO
#include <hip/hip_runtime.h>
#include "contrato_denso.h"
#else
#include "gemm_denso.h"
#endif
#include "../dimensoes_modelo.h"
#include <hip/hip_ext.h>

namespace megakernel::prefill_denso {

/** Vista emprestada do par temporizado exclusivo do primeiro GEMM E3.
 * @llmdoc Estado fixo pertencente ao owner E3, sem destrutor ou alocação local.
 *   Os handles nunca recebem hipEventRecord. Aceite significa apenas retorno
 *   hipSuccess da extensão, não conclusão, cerca ou validade física do tempo. */
struct DiagnosticoLancamentoDenso {
    hipEvent_t inicio = nullptr, fim = nullptr;
    bool preparado = false, emprestado = false, tentativa = false;
    bool retornou = false, aceita = false;
    hipError_t retorno = hipSuccess;  ///< Só tem significado quando retornou=true.
    hipStream_t fluxo = nullptr;
    const void* funcao = nullptr;
    const char* simbolo = nullptr;
    int m = 0, n = 0, k = 0, canaisTotais = 0, inicioN = 0, passoX = 0, passoY = 0;
    uint32_t blocos = 0, tamanhoBloco = 0;
    uint64_t identidadeComando = 0;  ///< Capturada no incremento real do ordinal NPU, antes de start.
};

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


/**
 * Força o envio à GPU do que já foi enfileirado no fluxo, sem esperar.
 * @param fluxo stream HIP cujo lote pendente deve sair do runtime
 * @return void
 * @throws std::runtime_error a consulta devolveu erro diferente de pronto/pendente
 * @llmdoc hipStreamQuery descarrega o lote de comandos retido pelo runtime HIP do
 *   Windows (sem isso os lançamentos só saem na próxima cerca ou no limite do
 *   lote); não cria cerca, não comprova término e não muda a ordem entre fluxos.
 *   O hipErrorNotReady esperado é consumido do erro corrente para não ser lido
 *   como falha pela próxima conferência hipGetLastError. Compartilhado pela faixa
 *   GPU da soma E3 e pelo executor do prefill grande antes de esperar no HOST.
 */
inline void enviar_fluxo_sem_espera(hipStream_t fluxo) {
    const hipError_t codigo = hipStreamQuery(fluxo);
    if (codigo == hipSuccess) return;
    if (codigo != hipErrorNotReady) exigir_densa_hip(codigo, "hipStreamQuery of the no-wait submission");
    const hipError_t corrente = hipGetLastError();
    if (corrente != hipSuccess && corrente != hipErrorNotReady)
        exigir_densa_hip(corrente, "hipGetLastError of the no-wait submission");
}

#ifdef MK395_SO_DECLARAR_LANCADOR_DENSO

void lancar_densa(const ParametrosDensos& entrada, ModoSaidaDensa modo,
                  uint64_t capacidadeParciais, uint64_t capacidadeContadores, hipStream_t fluxo,
                  bool contadoresJaZerados = false);
void lancar_densa_saida_QSA_N256(const ParametrosDensos& entrada, hipStream_t fluxo);
void lancar_densa_saida_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                   bool semBarreira, hipStream_t fluxo, bool ladrilhoN256 = false);
void lancar_densa_entrada_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                     bool semBarreira, hipStream_t fluxo);
void lancar_densa_faixa(const ParametrosDensos& entrada, int inicioN, int quantidadeN,
                        int passoX, int passoY, hipStream_t fluxo,
                        DiagnosticoLancamentoDenso* diagnostico = nullptr);

#else

#ifdef MK395_DEFINIR_LANCADOR_DENSO
#define MK395_LINK_LANCADOR_DENSO
#else
#define MK395_LINK_LANCADOR_DENSO inline
#endif

/**
 * Inicializa na GPU os contadores do HC baixo após o memset aceito.
 * @param contadores banco real do mesmo lançamento HC baixo
 * @param quantidade contadores reservados pelo plano, de 1 a 64
 * @return void
 * @throws Não lança; o lançador confere erro HIP imediato e o executor conserva sua cerca.
 * @llmdoc Uma CTA de 64 threads e escritor único por contador executa atomic_store 0
 *   relaxado agent antes do GEMM no mesmo fluxo; threads além da quantidade não
 *   tocam memória. Conserva HIP memset, GEMM/S8, barreiras, cercas e eventos
 *   existentes; não cria sincronização adicional.
 */
static __global__ void inicializar_contadores_HC(uint32_t* contadores, uint32_t quantidade) {
    const uint32_t indice=threadIdx.x;
    if (indice>=quantidade) return;
    __hip_atomic_store(&contadores[indice],0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}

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

    const uint2* ptr_w0 = ativa0 ? reinterpret_cast<const uint2*>(p.pesoAB + size_t(ab0) * size_t(p.k)) : nullptr;
    const uint2* ptr_w1 = ativa1 ? reinterpret_cast<const uint2*>(p.pesoAB + size_t(ab1) * size_t(p.k)) : ptr_w0;

#pragma unroll 1
    for (int fi = 0; fi < fatias; ++fi) {
        const int col_u4 = fi * U4_FATIA;
        for (int idx = tid; idx < TM * U4_FATIA; idx += 256) {
            const int t = idx >> 5;
            const int q = idx & 31;
            const int tok = tok0 + t;
            x_lds[t][q] = (tok < p.m) ? reinterpret_cast<const uint4*>(p.x + size_t(tok) * size_t(p.k))[col_u4 + q]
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
    cauda.x += size_t(principais) * size_t(dados.k);
    cauda.grupoM = plano.grupoM;
    switch (modo) {
    case ModoSaidaDensa::HC_CIMA:
        if (cauda.pesoMXFP4) throw std::invalid_argument("HC_CIMA dense tail does not support MXFP4 weight");
        cauda.saidaBF16 += size_t(principais) * dimensoes_modelo::OCULTO;
        cauda.normado += size_t(principais) * dimensoes_modelo::HC_LARGURA;
        gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::HC_CIMA>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        break;
    case ModoSaidaDensa::F32_GDN_BLOCADA:
        cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
        if (cauda.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t((colunas_efetivas_mxfp4(cauda) + 127) / 128);
            if (plano.passoK == 64)
                gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 64, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, false, true>
                    <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
            else
                gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, false, true>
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
            if (plano.passoK == 64)
                gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 64, 4, 1, ModoSaidaDensa::F32, false, false, true>
                    <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
            else
                gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32, false, false, true>
                    <<<blocosMX, plano.threads, 0, fluxo>>>(cauda);
        } else {
            if (plano.passoK == 64)
                gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 64, 4, 1, ModoSaidaDensa::F32>
                    <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
            else
                gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::F32>
                    <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        }
        break;
    case ModoSaidaDensa::BF16:
        if (cauda.pesoMXFP4) throw std::invalid_argument("BF16 dense tail does not support MXFP4 weight");
        cauda.saidaBF16 += size_t(principais) * size_t(dados.n);
        if (plano.passoK == 64)
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 64, 4, 1, ModoSaidaDensa::BF16>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        else
            gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1, ModoSaidaDensa::BF16>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(cauda);
        break;
    default: throw std::invalid_argument("dense tail without a 64x128 instance for the epilogue");
    }
    exigir_densa_hip(hipGetLastError(), "launch 64x128 tail of the dense GEMM");
}

/**
 * Lança o HC baixo M2048 como 15 linhas de ladrilho 128x336 seguidas da última linha em dois ladrilhos 64x336.
 * @param dados parâmetros completos já validados por lancar_densa (M2048, N320/N324, K10240, S8, ladrilho 128).
 * @param fluxo stream do lançamento; a 1ª etapa leva barreira padrão e a 2ª usa hipExtAnyOrderLaunch.
 * @return Nada; as saídas são publicadas pela GPU após a execução no stream.
 * @throws std::invalid_argument Forma fora de M2048 ou inicialização GPU dos contadores pedida.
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
inline void lancar_HC_baixo_ultima_linha_64(const ParametrosDensos& dados, hipStream_t fluxo) {
    constexpr int LINHAS_PRINCIPAL = 128, LINHAS_ULTIMA = 64, PARTES = 8, LINHAS_BLOCO = 2048;
    if (dados.m != LINHAS_BLOCO || dados.inicializarContadoresHC)
        throw std::invalid_argument("last 64x336 row of the low HC only applies in M2048 without GPU initialization of the counters");
    const int principais = LINHAS_BLOCO - LINHAS_PRINCIPAL;
    constexpr int COLUNAS_HC_BAIXO = ((int(dimensoes_modelo::HC_LINHAS_BAIXO) + 47) / 48) * 48;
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
    ultima.x += size_t(principais) * size_t(dados.k);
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
 *   fora da cessão NPU e dos diagnósticos.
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
 *   N256 e guardas menor_denso / if (m < p.m) no epílogo. Cobre qualquer m >= 128 (inclusive principal = 1792 na cauda
 *   M = 1841, ou resto 65..127 no último ladrilho) com os mesmos WMMA na mesma ordem em K e o mesmo epílogo do quarteto
 *   (δ = 0). Os bancos (peso, escala, x, normado e saidaBF16) são os mesmos e não há área temporária.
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
        const uintptr_t fimNormado = inicioNormado + size_t(dados.m) * dimensoes_modelo::HC_LARGURA * sizeof(uint16_t);
        const uintptr_t inicioSaida = reinterpret_cast<uintptr_t>(dados.saidaBF16);
        const uintptr_t fimSaida = inicioSaida + size_t(dados.m) * dimensoes_modelo::OCULTO * sizeof(uint16_t);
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
 * Lança uma projeção densa, sem alocação e sem sincronização global.
 * @param entrada bancos e forma do lançamento.
 * @param modo epílogo contratado pelo consumidor.
 * @param capacidadeParciais bytes reservados para dados.parciais.
 * @param capacidadeContadores bytes reservados para dados.contadores.
 * @param fluxo stream de execução ou captura.
 * @param contadoresJaZerados verdadeiro quando o kernel anterior do mesmo stream já zerou dados.contadores (a norma
 *   HC do prefill, que precede todo HC baixo); aí o hipMemsetAsync dos contadores não é enfileirado.
 * @return Nada; saídas são publicadas pela GPU após a execução no stream.
 * @throws std::invalid_argument Violação do contrato de bancos/forma, ou contadoresJaZerados fora do HC baixo.
 * @throws std::runtime_error Falha na preparação ou lançamento HIP.
 * @llmdoc HC baixo S8 mantém a soma da produção, inclusive o final N320 sem inject,
 *   no ladrilho de linhas_ladrilho_HC_baixo(m): 128x336 com m >= 128 (no M2048, sem inicialização GPU dos
 *   contadores, por lancar_HC_baixo_ultima_linha_64) e 64x336 abaixo, com as mesmas partes e a mesma soma.
 *   HC cima faz o quarteto na lane e usa a ordem natural de ladrilhos (grupoM1).
 *   F32 com m >= 128, n >= 256, k >= 128, k múltiplo de 64, S1 e sem contadores sai no ladrilho
 *   gemm_denso_blocos<128,256,64,4,1,F32> (MXFP4 ou não, pelo peso); o resto do F32 e o BF16 lançam a instância
 *   128x128 K64 quando o plano pede passoK 64 (K=6144) e K32 nas demais. Todos recebem em dados.grupoM a ordem da
 *   grade escolhida pelo plano (grupoM8 nos pesos acima do limiar de MALL).
 *   Não se usa esta rota de WMMA para substituir o verify/redraft M1..4 VALU existente.
 *   A seleção explícita inicializarContadoresHC, desligada por padrão no contrato,
 *   grava 0 por store atômico em cada um dos 16 contadores do HC baixo M2048 (ladrilho 128x336)
 *   após a zeragem anterior (HIP memset ou, com contadoresJaZerados, a norma HC) e
 *   antes do GEMM no mesmo fluxo, sem depender de diagnóstico.
 *   Os executores nunca a ligam (contadores_HC_atencao_sem_reinicio); este lançador recusa formas
 *   diferentes de HC baixo N324/K10240/S8 na geometria de linhas_ladrilho_HC_baixo(2048).
 *   O testemunho535 observava a instância 32x336, que não é mais lançada: qualquer
 *   campo dele preenchido é recusado por exceção, sem lançar variante diagnóstica.
 *   F32_GDN_BLOCADA reutiliza validar_densa no modo F32. O executor o seleciona apenas na entrada GDN
 *   integral não cedida e liga o leitor da mesma representação. Com m >= 128 na forma N16480/K2560 a entrada
 *   GDN sai no ladrilho N256 (gemm_denso_blocos<128,256,64,4,1,F32_GDN_BLOCADA>, etapa dupla K64, última volta do
 *   laço K sem recarga nem barreira final), com o agrupamento M, a publicação blocada e as formas de exceção do
 *   contrato; as demais formas usam a geometria K32/S1.
 *   F32_QSA_BLOCADA também reutiliza o contrato F32; o executor exclui cessão NPU, diagnóstico e formas fora de
 *   M2048/M1856/N13952/K2560 e seleciona a mesma representação na preparação, sem lançamento extra.
 *   F32/BF16/HC cima/blocadas com resto de 1 a 64 tokens sobre pelo menos uma linha completa lançam o principal
 *   até o múltiplo de 128 e, em seguida, a cauda por lancar_cauda_densa.
 *   A entrada QSA (F32_QSA_BLOCADA) e o HC cima com m elegível (bloco_m_elegivel_mod256, como M2048) saem inteiros por
 *   lancar_entrada_QSA_N256 e lancar_HC_cima_N256; os demais blocos (como o M1856, a cauda M1841 do 8k e o misturador
 *   final restrito ao último ladrilho) seguem pelo principal (128x256 em m >= 128) e, com resto 1..64, por
 *   lancar_cauda_densa.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa(const ParametrosDensos& entrada, ModoSaidaDensa modo,
                         uint64_t capacidadeParciais, uint64_t capacidadeContadores, hipStream_t fluxo,
                         bool contadoresJaZerados = false) {
    ParametrosDensos dados = entrada;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados,
        (modo == ModoSaidaDensa::F32_GDN_BLOCADA || modo == ModoSaidaDensa::F32_QSA_BLOCADA) ?
            ModoSaidaDensa::F32 : modo,
        capacidadeParciais, capacidadeContadores);
    if (dados.pesoMXFP4 && modo != ModoSaidaDensa::F32 && modo != ModoSaidaDensa::F32_GDN_BLOCADA)
        throw std::invalid_argument("dense MXFP4 weight accepts only modes F32 and F32_GDN_BLOCADA");
    dados.grupoM = p.grupoM;
    // Geometria admitida do HC baixo M2048: ladrilho de linhas_ladrilho_HC_baixo(2048) = 128 linhas, S8.
    constexpr int linhasHCM2048 = linhas_ladrilho_HC_baixo(2048);
    constexpr int partesHCM2048 = 8;
    constexpr uint32_t ladrilhosHCM2048 = uint32_t(2048 / linhasHCM2048);
    constexpr int ondasNHC = (((int(dimensoes_modelo::HC_LINHAS_BAIXO) + 47) / 48) * 48) / 48;
    if (dados.inicializarContadoresHC &&
        (modo != ModoSaidaDensa::HC_BAIXO || dados.m != 2048 ||
         dados.n != int(dimensoes_modelo::HC_LINHAS_BAIXO) || dados.k != int(dimensoes_modelo::HC_LARGURA) ||
         p.linhasLadrilho != linhasHCM2048 || p.threads != uint32_t(ondasNHC * linhasHCM2048) ||
         p.blocos != uint32_t(partesHCM2048) * ladrilhosHCM2048 || p.ladrilhos != ladrilhosHCM2048 ||
         p.bytesContadores != uint64_t(ladrilhosHCM2048 + 1u) * sizeof(uint32_t)))
        throw std::invalid_argument("GPU initialization of HC counters outside the supported shape");
    if (dados.publicacaoHCAtencao || dados.bytesSaidaPublicacao || dados.identidadePublicacao.chamada)
        throw std::invalid_argument("publicadorHCbaixo535 rejected: it observed the low HC 32x336, replaced by 64x336");
    if (contadoresJaZerados && (modo != ModoSaidaDensa::HC_BAIXO || !p.bytesContadores))
        throw std::invalid_argument("already-zeroed counters only apply to low HC with counters");
    if (p.bytesContadores && !contadoresJaZerados)
        exigir_densa_hip(hipMemsetAsync(dados.contadores, 0, size_t(p.bytesContadores), fluxo), "zero dense counters");
    if (dados.inicializarContadoresHC) {
        inicializar_contadores_HC<<<1, 64, 0, fluxo>>>(dados.contadores, uint32_t(p.bytesContadores / sizeof(uint32_t)));
        exigir_densa_hip(hipGetLastError(), contadoresJaZerados ?
            "initialize HC low counters on the GPU after zeroing by the HC norm before GEMM" :
            "initialize HC low counters on the GPU after HIPmemset before GEMM");
    }
    if (modo == ModoSaidaDensa::F32_QSA_BLOCADA && bloco_m_elegivel_mod256(dados.m)) {
        lancar_entrada_QSA_N256(dados, p, fluxo);
        return;
    }
    if (modo == ModoSaidaDensa::HC_CIMA && bloco_m_elegivel_mod256(dados.m)) {
        lancar_HC_cima_N256(dados, p, fluxo);
        return;
    }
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
        if (p.linhasLadrilho != linhas_ladrilho_HC_baixo(dados.m) || p.colunasLadrilho != COLUNAS_HC_BAIXO ||
            p.passoK != 32 || p.fragmentosN != 3 || p.partesK != 8)
            throw std::invalid_argument("HC low plan without 64x336x32 or 128x336x32 S8 instance");
        if (p.linhasLadrilho == 128) {
            if (dados.m == 2048 && !dados.inicializarContadoresHC) {
                lancar_HC_baixo_ultima_linha_64(dados, fluxo);
                break;
            }
            gemm_denso_blocos<128, COLUNAS_HC_BAIXO, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
                <<<p.blocos, p.threads, 0, fluxo>>>(dados);
            break;
        }
        gemm_denso_blocos<64, COLUNAS_HC_BAIXO, 32, 3, 8, ModoSaidaDensa::HC_BAIXO, true>
            <<<p.blocos, p.threads, 0, fluxo>>>(dados);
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
    case ModoSaidaDensa::F32_GDN_BLOCADA:
        if (principal.m >= 128 && principal.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
            principal.k == int(dimensoes_modelo::OCULTO)) {
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int nLanc = colunas_efetivas_mxfp4(principal);
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
            if (principal.pesoMXFP4)
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA,
                                  false, false, true><<<blocos, FIOS, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_GDN_BLOCADA>
                    <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
        if (principal.pesoMXFP4) {
            const uint32_t blocosMX = uint32_t(((principal.m + 127) / 128) *
                                               ((colunas_efetivas_mxfp4(principal) + 127) / 128));
            gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA, false, false, true>
                <<<blocosMX, planoPrincipal.threads, 0, fluxo>>>(principal);
        } else
            gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32_GDN_BLOCADA>
                <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        break;
    case ModoSaidaDensa::F32_QSA_BLOCADA:
        if (principal.m >= 128 && principal.n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) &&
            principal.k == int(dimensoes_modelo::OCULTO) && planoPrincipal.partesK == 1 &&
            !planoPrincipal.bytesContadores && (principal.k % 64 == 0)) {
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((principal.n + COLUNAS - 1) / COLUNAS);
            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
                <<<blocos, FIOS, 0, fluxo>>>(principal);
            break;
        }
        gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32_QSA_BLOCADA>
            <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        break;
    case ModoSaidaDensa::F32:
        if (principal.m >= 128 && colunas_efetivas_mxfp4(principal) >= 256 && principal.k >= 128 &&
            (principal.k % 64 == 0) && planoPrincipal.partesK == 1 && !planoPrincipal.bytesContadores) {
            constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
            constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
            const int nLanc = colunas_efetivas_mxfp4(principal);
            const int blocos = ((principal.m + LINHAS - 1) / LINHAS) * ((nLanc + COLUNAS - 1) / COLUNAS);
            if (principal.pesoMXFP4)
                gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, false, true>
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
                gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32, false, false, true>
                    <<<blocosMX, planoPrincipal.threads, 0, fluxo>>>(principal);
            else
                gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32, false, false, true>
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
    case ModoSaidaDensa::BF16:
        if (p.passoK == 64)
            gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::BF16>
                <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
        else
            gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::BF16>
                <<<planoPrincipal.blocos, planoPrincipal.threads, 0, fluxo>>>(principal);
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
 * Lança a projeção de saída QSA (o_proj) M2048 inteira no ladrilho 128x256.
 * @param entrada bancos e forma do bloco (N2560, K6144, M2048), como em lancar_densa F32.
 * @param fluxo stream de execução.
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do o_proj elegível, cauda pesoAB presente ou plano sem K64/S1/grupoM1.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Mesmo plano conferido de lancar_densa F32 (K64, S1, grupoM1, sem
 *   contadores), mesmos bancos e a mesma instância gemm_denso_blocos<128,256,64,4,1,F32> que lancar_densa usa no
 *   F32 grande: no M2048 são 16·10 = 160 CTAs de 512 threads, na ordem natural da grade, num lançamento único.
 *   Cada elemento recebe os mesmos WMMA na mesma ordem em K e o mesmo produto pela escala da 128x128x64, então os
 *   bits são os dela. O chamador só pede esta rota fora da cessão NPU.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_saida_QSA_N256(const ParametrosDensos& entrada, hipStream_t fluxo) {
    if (!bloco_m_elegivel_mod256(entrada.m) || entrada.n != int(dimensoes_modelo::OCULTO) ||
        entrada.k != int(dimensoes_modelo::SAIDA_MISTURADOR))
        throw std::invalid_argument("QSA N256 output outside the model contracted shape");
    if (entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("QSA N256 output does not support INT8 pesoAB tail");
    ParametrosDensos dados = entrada;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.passoK != 64 || p.partesK != 1 || p.grupoM != 1 || p.bytesContadores)
        throw std::invalid_argument("QSA N256 output plan without K64/S1/grupoM1");
    dados.grupoM = p.grupoM;
    constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
    constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
    static_assert(dimensoes_modelo::OCULTO % COLUNAS == 0 && 2048 % LINHAS == 0,
                  "o_proj M2048/N2560 closes in 128x256 tiles");
    const int blocos = (dados.m / LINHAS) * (dados.n / COLUNAS);
    if (dados.pesoMXFP4)
        gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, false, true>
            <<<blocos, FIOS, 0, fluxo>>>(dados);
    else
        gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32><<<blocos, FIOS, 0, fluxo>>>(dados);
    exigir_densa_hip(hipGetLastError(), "launch QSA N256 output");
}

/**
 * Lança a projeção de saída GDN F32 K64 só para uma faixa de linhas (tokens) do bloco.
 * @param entrada bancos e forma do bloco inteiro (out_proj GDN: N2560, K6144).
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, múltipla de 128.
 * @param semBarreira verdadeiro para enfileirar sem bit de barreira (hipExtAnyOrderLaunch).
 * @param fluxo stream de execução.
 * @param ladrilhoN256 verdadeiro para lançar a faixa na instância 128x256 (usada nas duas metades da saída GDN sobreposta).
 * @return Nada; não sincroniza.
 * @throws std::invalid_argument Forma fora do out_proj GDN, cauda pesoAB presente ou faixa fora do bloco.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc Saída GDN sobreposta à recorrência. Sem ladrilhoN256, a faixa sai na instância
 *   gemm_denso_blocos<128,128,64,4,1,F32> com o mesmo plano (grupoM1, S1) de lancar_densa, cuja rota inteira usa
 *   a 128x256 K64 com os mesmos WMMA na mesma ordem em K e o mesmo produto pela escala: x e saidaF32 avançam
 *   inicioM linhas, m vira quantidadeM. A soma em K de cada elemento não depende de M nem do ladrilho N, então os
 *   bits publicados são os da rota inteira. Sem barreira, o pacote só é processado depois de o pacote
 *   anterior do fluxo começar (despacho em ordem); quem chama garante que esse anterior tem barreira e que
 *   as linhas lidas já estavam completas quando ele começou, e que nada concorrente lê ou grava a faixa.
 *   Com ladrilhoN256, a mesma faixa e o mesmo plano conferido saem em
 *   gemm_denso_blocos<128,256,64,4,1,F32>: (quantidadeM/128)·(2560/256) CTAs de 512 threads, grupoM1. Cada elemento
 *   recebe os mesmos WMMA na mesma ordem em K e o mesmo produto pela escala, então os bits são os da 128x128.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_saida_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                          bool semBarreira, hipStream_t fluxo, bool ladrilhoN256 = false) {
    if (entrada.n != int(dimensoes_modelo::OCULTO) || entrada.k != int(dimensoes_modelo::GDN_DIM_V) ||
        inicioM < 0 || quantidadeM < 128 ||
        inicioM % 128 || quantidadeM % 128 || inicioM > entrada.m - quantidadeM)
        throw std::invalid_argument("GDN output row range outside the contract");
    if (entrada.pesoAB || entrada.escalaAB)
        throw std::invalid_argument("row-wise GDN output does not support INT8 pesoAB tail");
    ParametrosDensos dados = entrada;
    dados.x += size_t(inicioM) * size_t(entrada.k);
    dados.saidaF32 += size_t(inicioM) * size_t(entrada.n);
    dados.m = quantidadeM;
    dados.passoSaidaF32 = dados.n;
    const PlanoDenso p = validar_densa(dados, ModoSaidaDensa::F32, 0, 0);
    if (p.passoK != 64 || p.partesK != 1 || p.grupoM != 1 || p.bytesContadores)
        throw std::invalid_argument("GDN output by rows plan without K64/S1/grupoM1");
    dados.grupoM = p.grupoM;
    void* argumentos[] = {&dados};
    if (ladrilhoN256) {
        constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
        constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
        static_assert(dimensoes_modelo::OCULTO % COLUNAS == 0, "the GDN N2560 output closes in tiles of 256 channels");
        const int blocos = (dados.m / LINHAS) * (dados.n / COLUNAS);
        const void* funcao = dados.pesoMXFP4 ?
            reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                            ModoSaidaDensa::F32, false, false, true>) :
            reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1,
                                                            ModoSaidaDensa::F32>);
        exigir_densa_hip(hipExtLaunchKernel(
            funcao,
            dim3(blocos), dim3(FIOS), argumentos, 0, fluxo, nullptr, nullptr,
            semBarreira ? hipExtAnyOrderLaunch : 0), "launch GDN N256 output by rows");
    } else {
        const void* funcao = dados.pesoMXFP4 ?
            reinterpret_cast<const void*>(gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32, false, false, true>) :
            reinterpret_cast<const void*>(gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32>);
        exigir_densa_hip(hipExtLaunchKernel(
            funcao,
            dim3(p.blocos), dim3(p.threads), argumentos, 0, fluxo, nullptr, nullptr,
            semBarreira ? hipExtAnyOrderLaunch : 0), "launch GDN output by rows");
    }
    exigir_densa_hip(hipGetLastError(), "launch GDN output by rows");
}

/**
 * Lança a cauda de 1 a 64 linhas da última faixa da entrada GDN blocada, com ou sem bit de barreira (candidata K2b).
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
 *   F32_GDN_BLOCADA>, ou a de peso MXFP4 com passo K do plano no modo -fast), lançado por hipExtLaunchKernel para
 *   poder ir sem barreira. A cauda grava linhas disjuntas das do
 *   principal e só lê o x da faixa, completo antes do pacote anterior com barreira; o consumidor seguinte do fluxo (a
 *   faixa 1 compactada) tem barreira e espera os dois.
 */
inline void lancar_cauda_entrada_GDN_linhas(const ParametrosDensos& dados, int principais, bool semBarreira,
                                            hipStream_t fluxo) {
    const PlanoDenso plano = planejar_cauda_densa(ModoSaidaDensa::F32, dados.m - principais, dados.n, dados.k);
    ParametrosDensos cauda = dados;
    cauda.m = dados.m - principais;
    cauda.x += size_t(principais) * size_t(dados.k);
    cauda.saidaF32 += size_t(principais) * size_t(dados.passoSaidaF32);
    cauda.grupoM = plano.grupoM;
    void* argumentos[] = {&cauda};
    // Mesmas instâncias de lancar_cauda_densa no caso F32_GDN_BLOCADA, inclusive as do peso MXFP4 do modo -fast.
    const void* funcao = !cauda.pesoMXFP4 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA>) :
        plano.passoK == 64 ?
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 64, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, false, true>) :
        reinterpret_cast<const void*>(gemm_denso_blocos<LINHAS_CAUDA_DENSA, 128, 32, 4, 1,
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, false, true>);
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
 *   Candidata K2b: o bloco pode ter de 256 a 2048 linhas e a
 *   última faixa do bloco pode ter quantidade não múltipla de 128 (linhas_principais_entrada_GDN_faixa): o principal
 *   cobre ⌈principais/128⌉ linhas de ladrilho na mesma instância e, com resto de 1 a 64 linhas, a cauda vai a
 *   lancar_cauda_entrada_GDN_linhas com o mesmo bit de barreira. É a divisão que lancar_densa faz no bloco inteiro,
 *   então cada linha sai da mesma instância que a calcularia na rota inteira. Em M2048 os lançamentos são os de antes.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_entrada_GDN_linhas(const ParametrosDensos& entrada, int inicioM, int quantidadeM,
                                            bool semBarreira, hipStream_t fluxo) {
    if (entrada.n != int(dimensoes_modelo::GDN_LINHAS_ENTRADA) || entrada.k != int(dimensoes_modelo::OCULTO))
        throw std::invalid_argument("GDN input row range outside the contract");
    const int principais = linhas_principais_entrada_GDN_faixa(entrada.m, inicioM, quantidadeM);
    ParametrosDensos dados = entrada;
    dados.x += size_t(inicioM) * size_t(entrada.k);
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
                                                        ModoSaidaDensa::F32_GDN_BLOCADA, false, false, true>) :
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
 * Produz somente uma faixa de canais FP32 da cadeia mista GPU/NPU.
 * @param entrada bancos completos; n é Ntotal e saidaF32 é a base de Y.
 * @param inicioN primeiro canal da faixa GPU.
 * @param quantidadeN número de canais da faixa GPU.
 * @param passoX elementos BF16 por linha de X, obrigatoriamente K.
 * @param passoY elementos FP32 por linha de Y, pelo menos Ntotal.
 * @param fluxo stream de execução ou captura.
 * @param diagnostico vista opcional do par exclusivo E3, nula na produção.
 * @return Nada; não sincroniza a NPU nem as gravações da outra faixa.
 * @throws std::invalid_argument Forma, banco, intervalo ou passo inválidos.
 * @throws std::runtime_error Falha HIP no lançamento.
 * @llmdoc O consumidor NPU-E3 possui a faixa complementar e faz a dependência
 *   explícita antes de consumir Y completo. Este lançador não escolhe divisão,
 *   não copia Y e não executa fallback silencioso. Caudas de N são limitadas.
 *   Com diagnóstico exige GDN M2048/Ntotal16480/K2560/faixa[0,10336), F32 S1
 *   K32 e passos originais. O único argumento do kernel é ParametrosDensos por
 *   valor; o vetor void** aponta para essa cópia já ajustada pelos offsets.
 *   PROPRIO=true distingue a especialização fonte; não garante ISA diferente.
 */
MK395_LINK_LANCADOR_DENSO void lancar_densa_faixa(const ParametrosDensos& entrada, int inicioN, int quantidadeN,
                               int passoX, int passoY, hipStream_t fluxo,
                               DiagnosticoLancamentoDenso* diagnostico = nullptr) {
    validar_densa(entrada, ModoSaidaDensa::F32, 0, 0);
    const PlanoDenso plano = planejar_faixa_densa(entrada.m, entrada.n, entrada.k, inicioN, quantidadeN);
    if (passoX != entrada.k || passoY < entrada.n)
        throw std::invalid_argument("dense range steps incompatible with the banks");
    ParametrosDensos dados = entrada;
    if (dados.pesoMXFP4) {
        if (diagnostico || dados.pesoAB)
            throw std::invalid_argument("MXFP4 dense range incompatible with E3 diagnostics or pesoAB tail");
        if ((inicioN & 15) != 0 || (quantidadeN & 15) != 0)
            throw std::invalid_argument("MXFP4 dense range requires inicioN and quantidadeN multiples of 16 (N16xK32 tile)");
        dados.pesoMXFP4 += size_t(inicioN) * size_t(entrada.k / 2);
        dados.escalaE8M0 += size_t(inicioN) * size_t(entrada.k / 32);
    } else {
        dados.peso += size_t(inicioN) * entrada.k;
        dados.escala += inicioN;
    }
    dados.saidaF32 += inicioN;
    dados.n = quantidadeN;
    dados.passoSaidaF32 = passoY;
    dados.grupoM = plano.grupoM;
    if (diagnostico) {
        auto& par = *diagnostico;
        if (!par.inicio || !par.fim || par.inicio == par.fim || !par.preparado ||
            !par.emprestado || par.tentativa || par.retornou || par.aceita || par.identidadeComando)
            throw std::invalid_argument("E3 bound pair incomplete, repeated or outside the preparation");
        constexpr int N_FAIXA_GPU_DIAG =
            int(dimensoes_modelo::GDN_LINHAS_ENTRADA) - int(dimensoes_modelo::GDN_DIM_V);
        const uint32_t blocosDiag = uint32_t((2048 / 128) * ((N_FAIXA_GPU_DIAG + 127) / 128));
        if (entrada.m != 2048 || entrada.n != int(dimensoes_modelo::GDN_LINHAS_ENTRADA) ||
            entrada.k != int(dimensoes_modelo::OCULTO) ||
            inicioN != 0 || quantidadeN != N_FAIXA_GPU_DIAG ||
            passoX != int(dimensoes_modelo::OCULTO) || passoY != int(dimensoes_modelo::GDN_LINHAS_ENTRADA) ||
            plano.modo != ModoSaidaDensa::F32 || plano.passoK != 32 || plano.partesK != 1 ||
            plano.linhasLadrilho != 128 || plano.colunasLadrilho != 128 || plano.fragmentosN != 4 ||
            plano.blocos != blocosDiag || plano.threads != 256 || !fluxo || par.fluxo != fluxo)
            throw std::invalid_argument("E3 diagnostic enabled outside the first contracted GDN range");
        par.funcao = reinterpret_cast<const void*>(
            gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32, true>);
        par.simbolo = "void megakernel::prefill_denso::gemm_denso_blocos<128, 128, 32, 4, 1, (megakernel::prefill_denso::ModoSaidaDensa)0, true, false, false>(megakernel::prefill_denso::ParametrosDensos)";
        par.m = dados.m; par.n = dados.n; par.k = dados.k; par.canaisTotais = entrada.n;
        par.inicioN = inicioN; par.passoX = passoX; par.passoY = passoY;
        par.blocos = plano.blocos; par.tamanhoBloco = plano.threads;
        void* argumentos[] = {&dados};
        par.tentativa = true;
        par.retorno = hipExtLaunchKernel(par.funcao, dim3(plano.blocos), dim3(plano.threads),
            argumentos, 0, fluxo, par.inicio, par.fim, 0);
        par.retornou = true;
        par.aceita = par.retorno == hipSuccess;
        exigir_densa_hip(par.retorno, "hipExtLaunchKernel bound E3 dense range");
    } else if (dados.m >= 128 && dados.n >= 256 && dados.k >= 128 && (dados.k % 64 == 0) &&
               plano.partesK == 1 && !plano.bytesContadores) {
        constexpr int LINHAS = 128, COLUNAS = 256, FRAGMENTOS_N = 4;
        constexpr int FIOS = 32 * (LINHAS / 32) * (COLUNAS / (16 * FRAGMENTOS_N));
        const int blocos = ((dados.m + LINHAS - 1) / LINHAS) * ((dados.n + COLUNAS - 1) / COLUNAS);
        if (dados.pesoMXFP4)
            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32, false, false, true>
                <<<blocos, FIOS, 0, fluxo>>>(dados);
        else
            gemm_denso_blocos<LINHAS, COLUNAS, 64, FRAGMENTOS_N, 1, ModoSaidaDensa::F32>
                <<<blocos, FIOS, 0, fluxo>>>(dados);
    } else if (dados.pesoMXFP4) {
        if (plano.passoK == 64)
            gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32, false, false, true>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(dados);
        else
            gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32, false, false, true>
                <<<plano.blocos, plano.threads, 0, fluxo>>>(dados);
    } else if (plano.passoK == 64) {
        gemm_denso_blocos<128, 128, 64, 4, 1, ModoSaidaDensa::F32>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(dados);
    } else {
        gemm_denso_blocos<128, 128, 32, 4, 1, ModoSaidaDensa::F32>
            <<<plano.blocos, plano.threads, 0, fluxo>>>(dados);
    }
    exigir_densa_hip(hipGetLastError(), "launch GPU dense range");
}

#undef MK395_LINK_LANCADOR_DENSO
#endif  // MK395_SO_DECLARAR_LANCADOR_DENSO

}  // namespace megakernel::prefill_denso
