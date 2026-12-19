/**
 * Kernels da torre de visão no gfx1151: conversão dos pixels, embedding de posição interpolado, LayerNorm, GEMM BF16
 * em WMMA com viés e epílogos (resíduo F32, GELU tanh, GELU exata), preparo do QKV com o RoPE 2D axial e atenção
 * bidirecional completa por imagem no estilo flash, com cabeça de 72 preenchida até 80.
 *
 * Responsabilidades:
 * - converter o pixel_values F32 do processador em BF16 (o `.to(dtype do peso)` do patch embed da referência);
 * - somar ao fluxo residual F32 o embedding de posição reamostrado por 4 taps bilineares calculados no host;
 * - normar uma linha F32 de 1.152 (LayerNorm com peso e viés BF16, eps 1e-6) em BF16 para a GEMM seguinte;
 * - multiplicar ativações BF16 [M][K] por pesos BF16 [N][K] em WMMA 16×16×16 com acumulação F32, somar o viés e
 *   publicar em F32, somar ao resíduo F32, ou publicar em BF16 com ou sem GELU;
 * - girar Q e K pelo RoPE 2D em F32 e gravar Q, K [cabeça][token][80] e V transposto [cabeça][80][token] em BF16;
 * - atender cada consulta a todas as chaves da própria imagem com softmax em linha (máximo e soma correntes), sem
 *   materializar os escores, e gravar a saída [token][cabeça·72 + d] em BF16.
 *
 * @package megakernel.native.gfx1151.visao
 * @llmdoc Fase própria, fora do programa estático do kernel persistente: o host (host_win/torre_visao_hip.h) lança
 *   estes kernels em sequência num fluxo. A referência é transformers/models/qwen4_exp/modeling_qwen4_exp.py:1684-2008:
 *   a ordem das operações segue a dela, com os operandos das GEMM e da atenção em BF16. Paridade com a referência é
 *   por tolerância, não por bits: o critério é o erro contra a referência FP32 não passar o da referência BF16 contra
 *   a FP32, e para isso o kernel mantém F32 onde a referência BF16 arredonda. Divergências declaradas, cada uma no
 *   @llmdoc do seu ponto: fluxo residual em F32 (a referência BF16 arredonda o resíduo a cada soma); posição
 *   interpolada somada em F32 sem o `.to(bf16)` (gravar_posicao_interpolada); GELU sobre acc + viés em F32 sem
 *   arredondar a saída do linear antes (gemm_torre); RoPE sobre o QKV em F32 sem arredondar o QKV antes
 *   (preparar_QKV_torre); cossenos e senos em double arredondados para F32 (host_win/torre_visao.h).
 *   Kernels não molde são `static __global__` (ligação interna, como f4_moe_grande/roteamento.h), então o cabeçalho
 *   pode entrar em mais de uma unidade de tradução. Layout dos operandos WMMA do gfx11 em wave32
 *   (o mesmo de prefill_denso/gemm_denso.h): a via l guarda a linha (A) ou a coluna (B) l % 16, com 16 elementos de
 *   K, e as vias l e l + 16 repetem os mesmos dados; o acumulador da via l guarda a coluna l % 16 e as linhas
 *   2·i + l / 16, i de 0 a 7. Exige k múltiplo de 8 nas GEMM e ponteiros alinhados a 16 bytes.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "dimensoes_torre_visao.h"
#include "../f3_qsahc/qsahc_device.h"

namespace megakernel::torre_visao {

typedef uint32_t PalavraTorre4 __attribute__((ext_vector_type(4)));
typedef short CurtoTorre16 __attribute__((ext_vector_type(16)));
typedef float RealTorre8 __attribute__((ext_vector_type(8)));

using f3_qsahc::bf16_para_f32;
using f3_qsahc::f32_para_bf16;

/**
 * Valor da via do outro meio da onda (via l ↔ via l ^ 16).
 * @param valor valor desta via
 * @return valor da via l ^ 16
 * @throws Não lança.
 * @llmdoc v_permlanex16 com seleção identidade, a mesma forma de prefill_recorrencias/gdn_blocos.h. Exige a onda
 *   inteira ativa.
 */
__device__ __forceinline__ float valor_outra_metade(float valor) {
    const int bits = __float_as_int(valor);
    return __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
}

/**
 * Soma de um valor sobre as 32 vias da onda.
 * @param valor parcela desta via
 * @return soma das 32 parcelas, igual em todas as vias
 * @throws Não lança.
 * @llmdoc Borboleta por __shfl_xor de 16 a 1. Exige a onda inteira ativa.
 */
__device__ __forceinline__ float somar_onda_torre(float valor) {
    #pragma unroll
    for (int passo = 16; passo >= 1; passo >>= 1) valor += __shfl_xor(valor, passo, 32);
    return valor;
}

/**
 * Converte o pixel_values F32 em BF16 com arredondamento ao par mais próximo.
 * @param entrada pixel_values F32 [patches][1536]
 * @param saida BF16 [patches][1536]
 * @param quantidade elementos
 * @return void
 * @throws Não lança.
 * @llmdoc Laço com passo da grade. É o `.to(torch.bfloat16)` que o patch embed da referência aplica à entrada.
 */
static __global__ void __launch_bounds__(256) converter_pixels_BF16(const float* entrada, uint16_t* saida, uint64_t quantidade) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quantidade; i += uint64_t(gridDim.x) * blockDim.x)
        saida[i] = f32_para_bf16(entrada[i]);
}

/**
 * Grava no fluxo residual F32 o embedding de posição aprendido reamostrado para a grade da imagem.
 * @param tabela pos_embed BF16 [2304][1152]
 * @param indices quatro linhas da tabela por patch, int32 [patches][4]
 * @param pesos quatro pesos bilineares F32 por patch [patches][4]
 * @param residuo recebe o embedding de posição F32 [patches][1152] (a GEMM do patch embed soma por cima)
 * @param patches patches da chamada
 * @return void
 * @throws Não lança.
 * @llmdoc Um bloco de 128 por patch. Cada parcela é peso · BF16 em F32, como em
 *   `(pos_embed(indices) * pesos[:, :, None]).sum(1)` da referência, somadas na ordem dos taps
 *   (((p0 + p1) + p2) + p3); o `.sum(1)` do torch não garante essa ordem. Divergência declarada: a soma fica em F32
 *   no resíduo e a GEMM do patch embed soma acc + viés por cima, sem o `.to(bf16)` que a referência aplica ao
 *   pos_embeds e sem arredondar o patch embed antes da soma.
 */
static __global__ void __launch_bounds__(128) gravar_posicao_interpolada(const uint16_t* tabela, const int32_t* indices,
    const float* pesos, float* residuo, uint32_t patches) {
    const uint32_t patch = blockIdx.x;
    if (patch >= patches) return;
    int32_t linhas[TAPS_POSICAO];
    float fatores[TAPS_POSICAO];
    #pragma unroll
    for (int j = 0; j < TAPS_POSICAO; ++j) {
        linhas[j] = indices[size_t(patch) * TAPS_POSICAO + j];
        fatores[j] = pesos[size_t(patch) * TAPS_POSICAO + j];
    }
    for (uint32_t canal = threadIdx.x; canal < uint32_t(OCULTO_TORRE); canal += blockDim.x) {
        float soma = __fmul_rn(bf16_para_f32(tabela[size_t(linhas[0]) * OCULTO_TORRE + canal]), fatores[0]);
        #pragma unroll
        for (int j = 1; j < TAPS_POSICAO; ++j)
            soma = __fadd_rn(soma, __fmul_rn(bf16_para_f32(tabela[size_t(linhas[j]) * OCULTO_TORRE + canal]), fatores[j]));
        residuo[size_t(patch) * OCULTO_TORRE + canal] = soma;
    }
}

/**
 * LayerNorm de linhas F32 de 1.152 com peso e viés BF16, publicada em BF16.
 * @param entrada F32 [linhas][1152]
 * @param peso BF16 [1152]
 * @param vies BF16 [1152]
 * @param saida BF16 [linhas][1152]
 * @param linhas linhas
 * @return void
 * @throws Não lança.
 * @llmdoc Uma onda por linha, quatro linhas por bloco de 128. Média e variância em duas passadas sobre os 36 valores
 *   da via (variância populacional, como nn.LayerNorm), 1/sqrt(var + 1e-6), y = (x − média)·r·peso + viés.
 */
static __global__ void __launch_bounds__(128) normar_camada_torre(const float* entrada, const uint16_t* peso, const uint16_t* vies,
    uint16_t* saida, uint32_t linhas) {
    constexpr int POR_VIA = OCULTO_TORRE / 32 / 4;
    const uint32_t linha = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint32_t via = threadIdx.x & 31;
    if (linha >= linhas) return;
    const float4* origem = reinterpret_cast<const float4*>(entrada + size_t(linha) * OCULTO_TORRE);
    float4 valores[POR_VIA];
    float soma = 0.0f;
    #pragma unroll
    for (int j = 0; j < POR_VIA; ++j) {
        valores[j] = origem[via + 32 * j];
        soma += (valores[j].x + valores[j].y) + (valores[j].z + valores[j].w);
    }
    const float media = somar_onda_torre(soma) / float(OCULTO_TORRE);
    float quadrados = 0.0f;
    #pragma unroll
    for (int j = 0; j < POR_VIA; ++j) {
        const float a = valores[j].x - media, b = valores[j].y - media, c = valores[j].z - media, d = valores[j].w - media;
        quadrados += (a * a + b * b) + (c * c + d * d);
    }
    const float inverso = 1.0f / sqrtf(somar_onda_torre(quadrados) / float(OCULTO_TORRE) + EPS_NORMA);
    uint16_t* destino = saida + size_t(linha) * OCULTO_TORRE;
    #pragma unroll
    for (int j = 0; j < POR_VIA; ++j) {
        const int canal = 4 * (via + 32 * j);
        const float x[4] = {valores[j].x, valores[j].y, valores[j].z, valores[j].w};
        uint16_t bits[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
            bits[e] = f32_para_bf16((x[e] - media) * inverso * bf16_para_f32(peso[canal + e]) + bf16_para_f32(vies[canal + e]));
        *reinterpret_cast<uint2*>(destino + canal) =
            make_uint2(uint32_t(bits[0]) | (uint32_t(bits[1]) << 16), uint32_t(bits[2]) | (uint32_t(bits[3]) << 16));
    }
}

/** Epílogo da GEMM da torre. */
enum class EpilogoTorre {
    F32,              ///< saida_f32 = acc + viés
    SOMA_F32,         ///< saida_f32 += acc + viés (fluxo residual)
    BF16,             ///< saida_bf16 = BF16(acc + viés)
    BF16_GELU_TANH,   ///< saida_bf16 = BF16(gelu_tanh(acc + viés))
    BF16_GELU_EXATA,  ///< saida_bf16 = BF16(gelu_erf(acc + viés))
};

/** Operandos e forma de uma GEMM da torre: saída [m][n] = A [m][k] · W [n][k]ᵀ + viés [n]. */
struct ParametrosGEMMTorre {
    const uint16_t* a;     ///< ativações BF16 [m][k]
    const uint16_t* w;     ///< pesos BF16 [n][k] (o leiaute do nn.Linear)
    const uint16_t* vies;  ///< viés BF16 [n]
    float* saida_f32;      ///< F32 [m][n] nos epílogos F32 e SOMA_F32
    uint16_t* saida_bf16;  ///< BF16 [m][n] nos epílogos BF16
    uint32_t m, n, k;
};

/** @llmdoc Ladrilho da GEMM da torre: 128 linhas × 128 colunas por bloco, passo de K de 64. */
inline constexpr int GEMM_MT = 128, GEMM_NT = 128, GEMM_KT = 64;
/** @llmdoc Passo de linha na LDS (64 + 8 BF16 = 144 B, múltiplo de 16 B), para espalhar os bancos. */
inline constexpr int GEMM_PASSO_LDS = GEMM_KT + 8;

/**
 * Fragmento WMMA de 16 BF16 (duas palavras de 16 B) de uma linha da LDS.
 * @param base início do ladrilho na LDS
 * @param linha linha local
 * @param coluna primeira coluna (múltiplo de 8)
 * @param passo passo de linha em elementos
 * @return operando BF16 wave32
 * @throws Não lança.
 */
__device__ __forceinline__ CurtoTorre16 fragmento_torre(const uint16_t* base, int linha, int coluna, int passo) {
    const PalavraTorre4 primeiro = *reinterpret_cast<const PalavraTorre4*>(base + linha * passo + coluna);
    const PalavraTorre4 segundo = *reinterpret_cast<const PalavraTorre4*>(base + linha * passo + coluna + 8);
    return __builtin_bit_cast(CurtoTorre16, __builtin_shufflevector(primeiro, segundo, 0, 1, 2, 3, 4, 5, 6, 7));
}

/**
 * GELU com tanh (`gelu_pytorch_tanh`).
 * @param x entrada
 * @return 0,5·x·(1 + tanh(√(2/π)·(x + 0,044715·x³)))
 * @throws Não lança.
 */
__device__ __forceinline__ float gelu_tanh_torre(float x) {
    constexpr float RAIZ_2_PI = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(RAIZ_2_PI * (x + 0.044715f * x * x * x)));
}

/**
 * GELU exata (`nn.GELU()`).
 * @param x entrada
 * @return 0,5·x·(1 + erf(x/√2))
 * @throws Não lança.
 */
__device__ __forceinline__ float gelu_exata_torre(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

/**
 * GEMM BF16 da torre em WMMA, com viés e epílogo.
 * @tparam EPILOGO destino e ativação
 * @param p operandos e forma
 * @return void
 * @throws Não lança.
 * @llmdoc Grade (⌈n/128⌉, ⌈m/128⌉), 256 threads em 8 ondas 4 (linhas) × 2 (colunas); cada onda acumula 32 × 64 em
 *   2 × 4 fragmentos F32. Cada passo de 64 colunas de K sobe A e W para a LDS por palavras de 16 B (quatro por
 *   thread e por operando), já com o passo seguinte pedido aos registradores antes do cálculo do atual. Linhas além de m
 *   ou de n e colunas além de k entram como zero, então m, n e k quaisquer, com k múltiplo de 8. A soma de K é a
 *   ordem dos WMMA; o viés entra depois do acumulador (acc + viés), e o resíduo depois (resíduo + (acc + viés)).
 *   Divergência declarada nos epílogos com GELU (fc1 dos blocos e do merger): a GELU age sobre acc + viés em F32 e
 *   só a saída dela é arredondada para BF16; a referência BF16 arredonda a saída do linear antes da GELU e de novo
 *   depois.
 */
template <EpilogoTorre EPILOGO>
__global__ void __launch_bounds__(256) gemm_torre(ParametrosGEMMTorre p) {
    __shared__ __attribute__((aligned(16))) uint16_t ladrilhoA[GEMM_MT * GEMM_PASSO_LDS];
    __shared__ __attribute__((aligned(16))) uint16_t ladrilhoW[GEMM_NT * GEMM_PASSO_LDS];
    const int tid = threadIdx.x, onda = tid >> 5, via = tid & 31, colunaVia = via & 15, metade = via >> 4;
    const int ondaM = onda & 3, ondaN = onda >> 2;
    const uint32_t m0 = blockIdx.y * GEMM_MT, n0 = blockIdx.x * GEMM_NT;
    RealTorre8 acc[2][4];
    #pragma unroll
    for (int f = 0; f < 2; ++f)
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[f][t] = RealTorre8{0, 0, 0, 0, 0, 0, 0, 0};
    constexpr int PEDACOS_LINHA = GEMM_KT / 8, POR_THREAD = GEMM_MT * PEDACOS_LINHA / 256;
    static_assert(GEMM_MT == GEMM_NT && GEMM_MT * PEDACOS_LINHA % 256 == 0, "ladrilho da GEMM fora da repartição");
    PalavraTorre4 registrosA[POR_THREAD], registrosW[POR_THREAD];
    auto carregar = [&](uint32_t k0) {
        #pragma unroll
        for (int u = 0; u < POR_THREAD; ++u) {
            const int pedaco = tid + 256 * u, linha = pedaco / PEDACOS_LINHA, coluna = (pedaco % PEDACOS_LINHA) * 8;
            const uint32_t kk = k0 + uint32_t(coluna);
            const uint32_t linhaA = m0 + uint32_t(linha), linhaW = n0 + uint32_t(linha);
            registrosA[u] = (linhaA < p.m && kk < p.k)
                ? *reinterpret_cast<const PalavraTorre4*>(p.a + size_t(linhaA) * p.k + kk) : PalavraTorre4{0, 0, 0, 0};
            registrosW[u] = (linhaW < p.n && kk < p.k)
                ? *reinterpret_cast<const PalavraTorre4*>(p.w + size_t(linhaW) * p.k + kk) : PalavraTorre4{0, 0, 0, 0};
        }
    };
    auto gravar = [&]() {
        #pragma unroll
        for (int u = 0; u < POR_THREAD; ++u) {
            const int pedaco = tid + 256 * u, linha = pedaco / PEDACOS_LINHA, coluna = (pedaco % PEDACOS_LINHA) * 8;
            *reinterpret_cast<PalavraTorre4*>(ladrilhoA + linha * GEMM_PASSO_LDS + coluna) = registrosA[u];
            *reinterpret_cast<PalavraTorre4*>(ladrilhoW + linha * GEMM_PASSO_LDS + coluna) = registrosW[u];
        }
    };
    const uint32_t passos = (p.k + GEMM_KT - 1) / GEMM_KT;
    carregar(0);
    for (uint32_t passo = 0; passo < passos; ++passo) {
        gravar();
        __syncthreads();
        if (passo + 1 < passos) carregar((passo + 1) * GEMM_KT);
        #pragma unroll
        for (int sub = 0; sub < GEMM_KT / 16; ++sub) {
            CurtoTorre16 fragmentosA[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f)
                fragmentosA[f] = fragmento_torre(ladrilhoA, ondaM * 32 + f * 16 + colunaVia, sub * 16, GEMM_PASSO_LDS);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const CurtoTorre16 fragmentoW =
                    fragmento_torre(ladrilhoW, ondaN * 64 + t * 16 + colunaVia, sub * 16, GEMM_PASSO_LDS);
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                    acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fragmentosA[f], fragmentoW, acc[f][t]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t n = n0 + uint32_t(ondaN * 64 + t * 16 + colunaVia);
        if (n >= p.n) continue;
        const float vies = bf16_para_f32(p.vies[n]);
        #pragma unroll
        for (int f = 0; f < 2; ++f)
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t m = m0 + uint32_t(ondaM * 32 + f * 16 + 2 * v + metade);
                if (m >= p.m) continue;
                const float valor = acc[f][t][v] + vies;
                const size_t indice = size_t(m) * p.n + n;
                if constexpr (EPILOGO == EpilogoTorre::F32) p.saida_f32[indice] = valor;
                else if constexpr (EPILOGO == EpilogoTorre::SOMA_F32) p.saida_f32[indice] = p.saida_f32[indice] + valor;
                else if constexpr (EPILOGO == EpilogoTorre::BF16) p.saida_bf16[indice] = f32_para_bf16(valor);
                else if constexpr (EPILOGO == EpilogoTorre::BF16_GELU_TANH) p.saida_bf16[indice] = f32_para_bf16(gelu_tanh_torre(valor));
                else p.saida_bf16[indice] = f32_para_bf16(gelu_exata_torre(valor));
            }
    }
}

/** Ponteiros de uma imagem para o preparo do QKV e para a atenção. */
struct ParametrosImagemTorre {
    const float* qkv;           ///< QKV F32 [tokens][3456] da imagem (já deslocado ao primeiro patch dela)
    const int32_t* posicoes;    ///< (linha, coluna) int32 [tokens][2] da imagem, na ordem dos blocos de junção
    const float* cossenos;      ///< cos F32 [posição][18] (posição de 0 ao maior lado da grade da chamada)
    const float* senos;         ///< sen F32 [posição][18]
    uint16_t* q;                ///< Q BF16 [16][passo][80], já deslocado ao primeiro token preenchido da imagem
    uint16_t* k;                ///< K BF16 [16][passo][80], idem
    uint16_t* vt;               ///< V transposto BF16 [16][80][passo], idem
    uint16_t* saida;            ///< saída da atenção BF16 [tokens][1152] da imagem
    uint32_t tokens;            ///< tokens (patches) da imagem
    uint32_t passo;             ///< tokens preenchidos da chamada inteira (passo entre cabeças de Q e K e linha de Vᵀ)
    float escala_log2;          ///< 72^−0,5 · log2(e)
};

/** @llmdoc Tokens por bloco do preparo do QKV. */
inline constexpr int PREPARO_TOKENS = 64;
/** @llmdoc Passo de linha da LDS de V no preparo (80 + 2 BF16, para espalhar os bancos na leitura transposta). */
inline constexpr int PREPARO_PASSO_V = DIM_CABECA_WMMA + 2;

/**
 * Gira Q e K pelo RoPE 2D axial em F32 e grava Q, K e Vᵀ em BF16 preenchidos para a atenção.
 * @param p ponteiros da imagem
 * @return void
 * @throws Não lança.
 * @llmdoc Grade (preenchidos/64, 16 cabeças), 256 threads; cada bloco cobre 64 tokens × 80 dimensões de uma cabeça,
 *   com a dimensão variando mais rápido (leitura do QKV e escrita de Q e K coalescidas). V passa pela LDS e sai
 *   transposto com o token variando mais rápido. Dimensões 72 a 79 e tokens além da imagem (até o preenchimento) são
 *   gravados como zero, então os buffers não precisam de memset. Para d < 36 o ângulo usa a frequência d % 18 da
 *   linha (d < 18) ou da coluna (18 ≤ d < 36), e para d ≥ 36 o mesmo ângulo de d − 36 (o leiaute
 *   [h18, w18, h18, w18] da referência). Gira como `q·cos + rotate_half(q)·sen` em F32 sem FMA:
 *   d < 36: q[d]·c − q[d+36]·s; d ≥ 36: q[d]·c + q[d−36]·s. Divergência declarada: o giro age sobre o QKV F32 que a
 *   GEMM publica (acc + viés), sem o arredondamento para BF16 que a saída do nn.Linear tem na referência BF16 antes
 *   do `.float()`; Q, K e V só são arredondados aqui, uma vez.
 */
static __global__ void __launch_bounds__(256) preparar_QKV_torre(ParametrosImagemTorre p) {
    __shared__ uint16_t valores[PREPARO_TOKENS * PREPARO_PASSO_V];
    const uint32_t token0 = blockIdx.x * PREPARO_TOKENS, cabeca = blockIdx.y;
    uint16_t* q = p.q + size_t(cabeca) * p.passo * DIM_CABECA_WMMA;
    uint16_t* k = p.k + size_t(cabeca) * p.passo * DIM_CABECA_WMMA;
    for (int indice = threadIdx.x; indice < PREPARO_TOKENS * DIM_CABECA_WMMA; indice += 256) {
        const int local = indice / DIM_CABECA_WMMA, d = indice % DIM_CABECA_WMMA;
        const uint32_t token = token0 + uint32_t(local);
        uint16_t bitsQ = 0, bitsK = 0, bitsV = 0;
        if (token < p.tokens && d < DIM_CABECA) {
            const float* linha = p.qkv + size_t(token) * LINHAS_QKV + cabeca * DIM_CABECA;
            const int32_t posLinha = p.posicoes[2 * token], posColuna = p.posicoes[2 * token + 1];
            const int j = d % METADE_ROTACAO;
            const int indiceTabela = j < FREQUENCIAS_EIXO ? posLinha * FREQUENCIAS_EIXO + j
                                                          : posColuna * FREQUENCIAS_EIXO + j - FREQUENCIAS_EIXO;
            const float c = p.cossenos[indiceTabela], s = p.senos[indiceTabela];
            const int par = d < METADE_ROTACAO ? d + METADE_ROTACAO : d - METADE_ROTACAO;
            const float rq = d < METADE_ROTACAO ? -linha[par] : linha[par];
            const float rk = d < METADE_ROTACAO ? -linha[OCULTO_TORRE + par] : linha[OCULTO_TORRE + par];
            bitsQ = f32_para_bf16(__fadd_rn(__fmul_rn(linha[d], c), __fmul_rn(rq, s)));
            bitsK = f32_para_bf16(__fadd_rn(__fmul_rn(linha[OCULTO_TORRE + d], c), __fmul_rn(rk, s)));
            bitsV = f32_para_bf16(linha[2 * OCULTO_TORRE + d]);
        }
        q[size_t(token) * DIM_CABECA_WMMA + d] = bitsQ;
        k[size_t(token) * DIM_CABECA_WMMA + d] = bitsK;
        valores[local * PREPARO_PASSO_V + d] = bitsV;
    }
    __syncthreads();
    uint16_t* vt = p.vt + size_t(cabeca) * DIM_CABECA_WMMA * p.passo + token0;
    for (int indice = threadIdx.x; indice < PREPARO_TOKENS * DIM_CABECA_WMMA; indice += 256) {
        const int d = indice / PREPARO_TOKENS, local = indice % PREPARO_TOKENS;
        vt[size_t(d) * p.passo + local] = valores[local * PREPARO_PASSO_V + d];
    }
}

/** @llmdoc Chaves por estágio da LDS na atenção da torre. */
inline constexpr int ATENCAO_CHAVES = 64;
/** @llmdoc Passo de linha de K na LDS (80 + 8 BF16 = 176 B). */
inline constexpr int ATENCAO_PASSO_K = DIM_CABECA_WMMA + 8;
/** @llmdoc Passo de linha de Vᵀ na LDS (64 + 8 BF16 = 144 B). */
inline constexpr int ATENCAO_PASSO_V = ATENCAO_CHAVES + 8;
/** @llmdoc Consultas por bloco da atenção: 8 ondas de 16. */
inline constexpr int ATENCAO_CONSULTAS = 8 * 16;

static_assert(TOKENS_ALINHAMENTO % ATENCAO_CONSULTAS == 0 && TOKENS_ALINHAMENTO % ATENCAO_CHAVES == 0 &&
                  TOKENS_ALINHAMENTO % PREPARO_TOKENS == 0,
              "o preenchimento por imagem tem de cobrir os blocos de consultas, de chaves e do preparo sem sair da imagem");

/**
 * Atenção bidirecional completa de uma imagem, no estilo flash, em WMMA.
 * @param p ponteiros da imagem (Q, K e Vᵀ já preparados)
 * @return void
 * @throws Não lança.
 * @llmdoc Grade (preenchidos/ATENCAO_CONSULTAS, 16 cabeças), 256 threads; cada onda cuida de 16 consultas. Os escores saem
 *   transpostos, Sᵀ = K·Qᵀ (A = 16 chaves × 16 dimensões da LDS, B = Qᵀ nos registradores): a via guarda uma consulta
 *   e 8 chaves por fragmento, então o máximo e a soma da linha são locais mais uma troca com a via l ^ 16. Softmax em
 *   linha na base 2 (escores · 72^−0,5 · log2 e), com chaves além dos tokens em −∞ e a exponencial pelo v_exp_f32
 *   direto (__builtin_amdgcn_exp2f, argumentos sempre ≤ 0). A saída também sai transposta,
 *   Oᵀ += Vᵀ·Pᵀ (A = 16 dimensões × 16 chaves de Vᵀ na LDS, B = Pᵀ em BF16 montado das duas metades da onda), e o
 *   reescalonamento é um escalar por via. No fim divide pela soma e grava as dimensões < 72 dos tokens válidos.
 *   Cada estágio sobe 64 chaves de K e de Vᵀ para a LDS (o preenchimento por imagem é múltiplo de
 *   TOKENS_ALINHAMENTO, que o static_assert acima amarra a ATENCAO_CONSULTAS, ATENCAO_CHAVES e PREPARO_TOKENS, então
 *   nenhuma leitura sai da imagem), com o estágio seguinte já pedido aos registradores antes do cálculo do atual.
 */
static __global__ void __launch_bounds__(256) atencao_bidirecional_torre(ParametrosImagemTorre p) {
    __shared__ __attribute__((aligned(16))) uint16_t chaves[ATENCAO_CHAVES * ATENCAO_PASSO_K];
    __shared__ __attribute__((aligned(16))) uint16_t valoresT[DIM_CABECA_WMMA * ATENCAO_PASSO_V];
    constexpr int FRAG = DIM_CABECA_WMMA / 16;
    const int tid = threadIdx.x, onda = tid >> 5, via = tid & 31, colunaVia = via & 15, metade = via >> 4;
    const uint32_t cabeca = blockIdx.y;
    const uint32_t consulta0 = blockIdx.x * ATENCAO_CONSULTAS + uint32_t(onda) * 16;
    const uint16_t* q = p.q + size_t(cabeca) * p.passo * DIM_CABECA_WMMA;
    const uint16_t* k = p.k + size_t(cabeca) * p.passo * DIM_CABECA_WMMA;
    const uint16_t* vt = p.vt + size_t(cabeca) * DIM_CABECA_WMMA * p.passo;
    CurtoTorre16 fragmentosQ[FRAG];
    #pragma unroll
    for (int c = 0; c < FRAG; ++c) {
        const uint16_t* origem = q + size_t(consulta0 + colunaVia) * DIM_CABECA_WMMA + c * 16;
        const PalavraTorre4 a = *reinterpret_cast<const PalavraTorre4*>(origem);
        const PalavraTorre4 b = *reinterpret_cast<const PalavraTorre4*>(origem + 8);
        fragmentosQ[c] = __builtin_bit_cast(CurtoTorre16, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
    }
    RealTorre8 saida[FRAG];
    #pragma unroll
    for (int c = 0; c < FRAG; ++c) saida[c] = RealTorre8{0, 0, 0, 0, 0, 0, 0, 0};
    float maximo = -__builtin_inff(), somaParcial = 0.0f;
    constexpr int PEDACOS = ATENCAO_CHAVES * (DIM_CABECA_WMMA / 8), POR_THREAD = (PEDACOS + 255) / 256;
    PalavraTorre4 proximosK[POR_THREAD], proximosV[POR_THREAD];
    auto carregar = [&](uint32_t chave0) {
        #pragma unroll
        for (int u = 0; u < POR_THREAD; ++u) {
            const int pedaco = tid + 256 * u;
            if (pedaco >= PEDACOS) continue;
            const int linhaK = pedaco / (DIM_CABECA_WMMA / 8), colunaK = (pedaco % (DIM_CABECA_WMMA / 8)) * 8;
            const int linhaV = pedaco / (ATENCAO_CHAVES / 8), colunaV = (pedaco % (ATENCAO_CHAVES / 8)) * 8;
            proximosK[u] = *reinterpret_cast<const PalavraTorre4*>(k + size_t(chave0 + linhaK) * DIM_CABECA_WMMA + colunaK);
            proximosV[u] = *reinterpret_cast<const PalavraTorre4*>(vt + size_t(linhaV) * p.passo + chave0 + colunaV);
        }
    };
    auto gravar = [&]() {
        #pragma unroll
        for (int u = 0; u < POR_THREAD; ++u) {
            const int pedaco = tid + 256 * u;
            if (pedaco >= PEDACOS) continue;
            const int linhaK = pedaco / (DIM_CABECA_WMMA / 8), colunaK = (pedaco % (DIM_CABECA_WMMA / 8)) * 8;
            const int linhaV = pedaco / (ATENCAO_CHAVES / 8), colunaV = (pedaco % (ATENCAO_CHAVES / 8)) * 8;
            *reinterpret_cast<PalavraTorre4*>(chaves + linhaK * ATENCAO_PASSO_K + colunaK) = proximosK[u];
            *reinterpret_cast<PalavraTorre4*>(valoresT + linhaV * ATENCAO_PASSO_V + colunaV) = proximosV[u];
        }
    };
    carregar(0);
    for (uint32_t chave0 = 0; chave0 < p.tokens; chave0 += ATENCAO_CHAVES) {
        __syncthreads();
        gravar();
        __syncthreads();
        if (chave0 + ATENCAO_CHAVES < p.tokens) carregar(chave0 + ATENCAO_CHAVES);
        RealTorre8 escores[ATENCAO_CHAVES / 16];
        #pragma unroll
        for (int kt = 0; kt < ATENCAO_CHAVES / 16; ++kt) {
            escores[kt] = RealTorre8{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int c = 0; c < FRAG; ++c)
                escores[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    fragmento_torre(chaves, kt * 16 + colunaVia, c * 16, ATENCAO_PASSO_K), fragmentosQ[c], escores[kt]);
        }
        float maximoBloco = -__builtin_inff();
        #pragma unroll
        for (int kt = 0; kt < ATENCAO_CHAVES / 16; ++kt)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t chave = chave0 + uint32_t(kt * 16 + 2 * i + metade);
                const float t = chave < p.tokens ? escores[kt][i] * p.escala_log2 : -__builtin_inff();
                escores[kt][i] = t;
                maximoBloco = fmaxf(maximoBloco, t);
            }
        maximoBloco = fmaxf(maximoBloco, valor_outra_metade(maximoBloco));
        const float maximoNovo = fmaxf(maximo, maximoBloco);
        const float fator = __builtin_amdgcn_exp2f(maximo - maximoNovo);
        maximo = maximoNovo;
        somaParcial *= fator;
        #pragma unroll
        for (int c = 0; c < FRAG; ++c) saida[c] *= fator;
        #pragma unroll
        for (int kt = 0; kt < ATENCAO_CHAVES / 16; ++kt) {
            uint16_t meus[8], outros[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float probabilidade = __builtin_amdgcn_exp2f(escores[kt][i] - maximoNovo);
                somaParcial += probabilidade;
                meus[i] = f32_para_bf16(probabilidade);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                outros[i] = uint16_t(__builtin_amdgcn_permlanex16(int(meus[i]), int(meus[i]), 0x76543210u, 0xfedcba98u,
                                                                  false, false));
            PalavraTorre4 a, b;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t par0 = metade ? outros[2 * i] : meus[2 * i], impar0 = metade ? meus[2 * i] : outros[2 * i];
                const uint16_t par1 = metade ? outros[2 * i + 1] : meus[2 * i + 1],
                               impar1 = metade ? meus[2 * i + 1] : outros[2 * i + 1];
                const uint32_t primeira = uint32_t(par0) | (uint32_t(impar0) << 16);
                const uint32_t segunda = uint32_t(par1) | (uint32_t(impar1) << 16);
                if (i < 2) { a[2 * i] = primeira; a[2 * i + 1] = segunda; }
                else { b[2 * i - 4] = primeira; b[2 * i - 3] = segunda; }
            }
            const CurtoTorre16 probabilidades = __builtin_bit_cast(CurtoTorre16, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
            #pragma unroll
            for (int c = 0; c < FRAG; ++c)
                saida[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    fragmento_torre(valoresT, c * 16 + colunaVia, kt * 16, ATENCAO_PASSO_V), probabilidades, saida[c]);
        }
    }
    const float soma = somaParcial + valor_outra_metade(somaParcial);
    const uint32_t consulta = consulta0 + uint32_t(colunaVia);
    if (consulta >= p.tokens) return;
    uint16_t* destino = p.saida + size_t(consulta) * OCULTO_TORRE + cabeca * DIM_CABECA;
    #pragma unroll
    for (int c = 0; c < FRAG; ++c)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = c * 16 + 2 * i + metade;
            if (d < DIM_CABECA) destino[d] = f32_para_bf16(saida[c][i] / soma);
        }
}

}  // namespace megakernel::torre_visao
