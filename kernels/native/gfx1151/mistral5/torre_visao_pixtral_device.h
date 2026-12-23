/**
 * Kernels nativos `gfx1151` para os primitivos da torre de visão Pixtral (30 camadas) do Mistral 5 Nano.
 *
 * Responsabilidades:
 * - `RMSNorm` (`hidden=2048`) para `ln_pre`, `attention_norm`, `ffn_norm` e `pre_mm_projector_norm`;
 * - `RoPE2D` exato em `head_dim = 128` (`16` cabeças, `theta = 10000`, 0 padding para WMMA);
 * - `SwiGLU` (`SiLU(w1) * w3`, `inter=6144`) das 30 camadas ViT;
 * - `GELU tanh` do `vision_language_adapter` (`2048 -> 3072 -> 3072`) após o `patch_merger` 2×2 (`8192 -> 2048`).
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Complementa os GEMMs WMMA BF16 existentes em `visao/torre_visao_device.h` com as operações específicas do
 *   Pixtral (RMSNorm em vez de LayerNorm, SwiGLU em vez de GELU 2-matrizes, RoPE2D sem tabela posicional aprendida e
 *   head_dim = 128). Todos os kernels garantem `0 B/lane` de spill.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/**
 * RMSNorm BF16 (`dim = 2048`) para a torre de visão Pixtral.
 *
 * @param x [N, 2048] BF16 entrada
 * @param peso [2048] BF16 peso da RMSNorm
 * @param y [N, 2048] BF16 saída normalizada
 * @param n_patches número de patches
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(n_patches)`, Block: `(256)` (`8` elementos/thread, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 8)
void pixtral_rmsnorm_2048(
    const uint16_t* x,
    const uint16_t* __restrict__ peso,
    uint16_t* y,
    uint32_t n_patches,
    float eps
) {
    const uint32_t p = blockIdx.x;
    if (p >= n_patches) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* xp = x + uint64_t(p) * 2048ull;
    float vals[8];
    float s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = bf16_para_f32(xp[tid + uint32_t(k * 256)]);
        vals[k] = v;
        s2 = fmaf(v, v, s2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float t = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(t * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    uint16_t* yp = y + uint64_t(p) * 2048ull;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t c = tid + uint32_t(k * 256);
        yp[c] = f32_para_bf16(vals[k] * inv * bf16_para_f32(peso[c]));
    }
}

/**
 * Aplica RoPE 2D (`theta = 10000`) em `Q` ou `K` do Pixtral (`[n_patches, 16, 128]` BF16, in-place).
 *
 * @param qk [n_patches, 16, 128] BF16 atualizado in-place
 * @param pos_h [n_patches] int32 coordenada vertical do patch na grade
 * @param pos_w [n_patches] int32 coordenada horizontal do patch na grade
 * @param n_patches quantidade de patches
 * @param theta base RoPE (`10000.0f`)
 * @return void
 * @llmdoc Grid: `(n_patches, 16)`, Block: `(64)` (`32` pares para altura H + `32` pares para largura W = `128` dims).
 */
__global__ __launch_bounds__(64, 16)
void pixtral_rope2d_128(
    uint16_t* __restrict__ qk,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    uint32_t n_patches,
    float theta
) {
    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t par = threadIdx.x;  // 0..63
    if (p >= n_patches || h >= 16u || par >= 64u) return;

    const bool eh_w = (par >= 32u);
    const uint32_t j = eh_w ? (par - 32u) : par;  // 0..31
    const float coord = float(eh_w ? pos_w[p] : pos_h[p]);
    // Pixtral RoPE2D: altura usa freqs[2j] = theta^(-4j/128), largura usa freqs[2j+1] = theta^(-(4j+2)/128).
    const uint32_t k_freq = eh_w ? (2u * j + 1u) : (2u * j);
    const float inv_freq = powf(theta, -float(2u * k_freq) / 128.0f);
    const float ang = coord * inv_freq;
    const float c = cosf(ang);
    const float s = sinf(ang);

    uint16_t* base = qk + (uint64_t(p) * 16ull + h) * 128ull + uint64_t(2u * par);
    const float x0 = bf16_para_f32(base[0]);
    const float x1 = bf16_para_f32(base[1]);
    base[0] = f32_para_bf16(fmaf(x0, c, -x1 * s));
    base[1] = f32_para_bf16(fmaf(x0, s,  x1 * c));
}

/**
 * Ativação SwiGLU (`SiLU(w1) * w3`) para o FFN das 30 camadas Pixtral (`inter = 6144`).
 *
 * @param porta [N, 6144] BF16 saída de `w1`
 * @param valor [N, 6144] BF16 saída de `w3`
 * @param saida [N, 6144] BF16 entrada para `w2`
 * @param total elementos (`N * 6144`)
 * @return void
 * @llmdoc Grid: `((total + 255) / 256)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void pixtral_swiglu_bf16(
    const uint16_t* porta,
    const uint16_t* __restrict__ valor,
    uint16_t* saida,
    uint64_t total
) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + uint64_t(threadIdx.x);
    if (idx >= total) return;
    const float g = bf16_para_f32(porta[idx]);
    const float u = bf16_para_f32(valor[idx]);
    const float silu = g / (1.0f + expf(-g));
    saida[idx] = f32_para_bf16(silu * u);
}

/**
 * Ativação GELU aproximada por tanh (`projector_gelu_tanh_approximate = true`) do `vision_language_adapter`.
 *
 * @param dados [N, 3072] BF16 atualizado in-place entre `w_in` e `w_out`
 * @param total elementos (`N * 3072`)
 * @return void
 * @llmdoc Grid: `((total + 255) / 256)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void pixtral_gelu_tanh_inplace(uint16_t* __restrict__ dados, uint64_t total) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + uint64_t(threadIdx.x);
    if (idx >= total) return;
    const float x = bf16_para_f32(dados[idx]);
    constexpr float K = 0.7978845608028654f;  // sqrt(2 / pi)
    const float inner = K * fmaf(0.044715f, x * x * x, x);
    dados[idx] = f32_para_bf16(0.5f * x * (1.0f + tanhf(inner)));
}

typedef uint32_t PalavraPixtral4 __attribute__((ext_vector_type(4)));
typedef short CurtoPixtral16 __attribute__((ext_vector_type(16)));
typedef float RealPixtral8 __attribute__((ext_vector_type(8)));

/**
 * Monta um operando 16×16 BF16 de WMMA a partir de uma linha da LDS (passo múltiplo de 8 BF16).
 *
 * @param base ponteiro da LDS alinhado a 16 bytes
 * @param linha índice da linha no ladrilho
 * @param coluna coluna inicial (múltiplo de 16)
 * @param passo stride entre linhas na LDS (em elementos BF16)
 * @return CurtoPixtral16 operando pronto para `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`
 */
__device__ __forceinline__ CurtoPixtral16 fragmento_pixtral(
    const uint16_t* base, int linha, int coluna, int passo
) {
    const uint16_t* p = base + linha * passo + coluna;
    const PalavraPixtral4 a = *reinterpret_cast<const PalavraPixtral4*>(p);
    const PalavraPixtral4 b = *reinterpret_cast<const PalavraPixtral4*>(p + 8);
    return __builtin_bit_cast(CurtoPixtral16, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
}

/**
 * Troca um `float` entre a via `l` e a via `l ^ 16` da mesma wave32 via `v_permlanex16`.
 *
 * @param valor valor desta via
 * @return float valor da via parceira na outra metade da onda
 */
__device__ __forceinline__ float pixtral_outra_metade(float valor) {
    const int bits = __float_as_int(valor);
    return __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
}

/**
 * Lê até 8 elementos BF16 (preenchendo com 0 além de `k`) com acesso alinhado seguro para qualquer `k` múltiplo de 4.
 *
 * @param base início da linha na memória global
 * @param kk coluna inicial
 * @param k largura total da linha
 * @return PalavraPixtral4 8 valores BF16 empacotados em 4 `uint32_t`
 */
__device__ __forceinline__ PalavraPixtral4 carregar_8_bf16_seguro(
    const uint16_t* base, uint32_t kk, uint32_t k
) {
    if (kk >= k) return PalavraPixtral4{0u, 0u, 0u, 0u};
    if ((k & 7u) == 0u) {
        return *reinterpret_cast<const PalavraPixtral4*>(base + kk);
    }
    PalavraPixtral4 r{0u, 0u, 0u, 0u};
    const uint32_t disp = k - kk;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base + kk);
    if (disp >= 2u) r[0] = p32[0];
    if (disp >= 4u) r[1] = p32[1];
    if (disp >= 6u) r[2] = p32[2];
    if (disp >= 8u) r[3] = p32[3];
    return r;
}

/**
 * Multiplicação densa `Y[M, N] = X[M, K] @ W[N, K]^T` em BF16 usando WMMA `16×16×16` com ladrilhamento `128×128×64`
 * em LDS (acumulação opcional em `Y` quando `somar != 0`) para todas as 214 projeções da torre Pixtral (`K=588`,
 * `2048`, `3072`, `6144`, `8192`).
 *
 * @param x [M, K] BF16 matriz de entrada
 * @param w [N, K] BF16 matriz de pesos (row-major `[N, K]`)
 * @param y [M, N] BF16 saída (ou acumulador residual se `somar == 1`)
 * @param m número de linhas/patches M
 * @param n número de colunas de saída N
 * @param k dimensão interna K (múltiplo de 4, inclusive `K = 588` do `patch_conv`)
 * @param somar 0 para sobrescrever `y`, 1 para somar ao conteúdo existente de `y` (residual)
 * @return void
 * @llmdoc Grid: `((N + 127) / 128, (M + 127) / 128)`, Block: `(256)` (`8` waves32 = `4×2` ondas; cada onda acumula
 *   `32×64` em `2×4` fragmentos WMMA FP32). Reuso de `128×` em `W` e `X` via LDS (`36 KiB`), `0 B/lane` spill.
 */
__global__ __launch_bounds__(256)
void pixtral_gemm_bf16_nt(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t somar
) {
    constexpr int MT = 128;
    constexpr int NT = 128;
    constexpr int KT = 64;
    constexpr int PASSO_LDS = 72;  // 64 + 8 BF16 padding contra conflitos de banco LDS
    __shared__ __attribute__((aligned(16))) uint16_t ladrilhoA[MT * PASSO_LDS];
    __shared__ __attribute__((aligned(16))) uint16_t ladrilhoW[NT * PASSO_LDS];

    const int tid = threadIdx.x;
    const int onda = tid >> 5;
    const int via = tid & 31;
    const int colunaVia = via & 15;
    const int metade = via >> 4;
    const int ondaM = onda & 3;
    const int ondaN = onda >> 2;
    const uint32_t m0 = blockIdx.y * uint32_t(MT);
    const uint32_t n0 = blockIdx.x * uint32_t(NT);

    RealPixtral8 acc[2][4];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[f][t] = RealPixtral8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    constexpr int PEDACOS_LINHA = KT / 8;  // 8 pedaços de 8 BF16 por linha
    constexpr int POR_THREAD = (MT * PEDACOS_LINHA) / 256;  // 4
    PalavraPixtral4 regA[POR_THREAD], regW[POR_THREAD];

    auto carregar = [&](uint32_t k0) {
        #pragma unroll
        for (int u = 0; u < POR_THREAD; ++u) {
            const int pedaco = tid + 256 * u;
            const int linha = pedaco / PEDACOS_LINHA;
            const int coluna = (pedaco % PEDACOS_LINHA) * 8;
            const uint32_t kk = k0 + uint32_t(coluna);
            const uint32_t linhaA = m0 + uint32_t(linha);
            const uint32_t linhaW = n0 + uint32_t(linha);
            regA[u] = (linhaA < m) ? carregar_8_bf16_seguro(x + size_t(linhaA) * k, kk, k)
                                   : PalavraPixtral4{0u, 0u, 0u, 0u};
            regW[u] = (linhaW < n) ? carregar_8_bf16_seguro(w + size_t(linhaW) * k, kk, k)
                                   : PalavraPixtral4{0u, 0u, 0u, 0u};
        }
    };
    auto gravar = [&]() {
        #pragma unroll
        for (int u = 0; u < POR_THREAD; ++u) {
            const int pedaco = tid + 256 * u;
            const int linha = pedaco / PEDACOS_LINHA;
            const int coluna = (pedaco % PEDACOS_LINHA) * 8;
            *reinterpret_cast<PalavraPixtral4*>(ladrilhoA + linha * PASSO_LDS + coluna) = regA[u];
            *reinterpret_cast<PalavraPixtral4*>(ladrilhoW + linha * PASSO_LDS + coluna) = regW[u];
        }
    };

    const uint32_t passos = (k + uint32_t(KT) - 1u) / uint32_t(KT);
    if (passos > 0u) carregar(0u);
    for (uint32_t passo = 0u; passo < passos; ++passo) {
        gravar();
        __syncthreads();
        if (passo + 1u < passos) carregar((passo + 1u) * uint32_t(KT));
        #pragma unroll
        for (int sub = 0; sub < KT / 16; ++sub) {
            CurtoPixtral16 fragA[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                fragA[f] = fragmento_pixtral(ladrilhoA, ondaM * 32 + f * 16 + colunaVia, sub * 16, PASSO_LDS);
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const CurtoPixtral16 fragW =
                    fragmento_pixtral(ladrilhoW, ondaN * 64 + t * 16 + colunaVia, sub * 16, PASSO_LDS);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fragA[f], fragW, acc[f][t]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t col_n = n0 + uint32_t(ondaN * 64 + t * 16 + colunaVia);
        if (col_n >= n) continue;
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t lin_m = m0 + uint32_t(ondaM * 32 + f * 16 + 2 * v + metade);
                if (lin_m >= m) continue;
                const size_t idx = size_t(lin_m) * n + col_n;
                const float val = acc[f][t][v];
                y[idx] = f32_para_bf16(somar ? (bf16_para_f32(y[idx]) + val) : val);
            }
        }
    }
}

/**
 * Atenção bidirecional completa (sem máscara causal) para o ViT Pixtral (`16` cabeças × `head_dim = 128`) em
 * FlashAttention WMMA `16×16×16` ladrilhada (`BQ = 64` queries × `BKV = 32` chaves em LDS, online softmax FP32).
 *
 * @param q [n_patches, 16, 128] BF16 queries já com RoPE2D
 * @param k [n_patches, 16, 128] BF16 keys já com RoPE2D
 * @param v [n_patches, 16, 128] BF16 values
 * @param out [n_patches, 16, 128] BF16 saída da atenção
 * @param n_patches número de patches da imagem
 * @return void
 * @llmdoc Grid: `((n_patches + 63) / 64, 16)`, Block: `(128)` (`4` waves32 = `16` queries por wave). Cada bloco
 *   carrega 32 chaves `K` em `chaves[32][136]` e 32 valores `V` transpostos em `valoresT[128][40]` (`18,5 KiB` LDS),
 *   reutilizando `K`/`V` 64× e executando `Q@K^T` e `P@V` em WMMA `16×16×16` (`0 B/lane` spill).
 */
__global__ __launch_bounds__(128)
void pixtral_atencao_bidirecional_128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    uint32_t n_patches
) {
    constexpr int BQ = 64;
    constexpr int BKV = 32;
    constexpr int D = 128;
    constexpr int FRAG = D / 16;  // 8
    constexpr int PASSO_K = D + 8;     // 136 (múltiplo de 8)
    constexpr int PASSO_V = BKV + 8;   // 40 (múltiplo de 8)
    constexpr float ESCALA_LOG2 = 0.08838834764831844f * 1.4426950408889634f;  // (1/sqrt(128)) * log2(e)

    __shared__ __attribute__((aligned(16))) uint16_t chaves[BKV * PASSO_K];
    __shared__ __attribute__((aligned(16))) uint16_t valoresT[D * PASSO_V];

    const int tid = threadIdx.x;
    const int onda = tid >> 5;
    const int via = tid & 31;
    const int colunaVia = via & 15;
    const int metade = via >> 4;
    const uint32_t cabeca = blockIdx.y;
    const uint32_t consulta0 = blockIdx.x * uint32_t(BQ) + uint32_t(onda) * 16u;
    const uint32_t consulta = consulta0 + uint32_t(colunaVia);

    CurtoPixtral16 fragQ[FRAG];
    #pragma unroll
    for (int c = 0; c < FRAG; ++c) {
        if (consulta < n_patches) {
            const uint16_t* orig = q + (size_t(consulta) * 16ull + cabeca) * D + c * 16;
            const PalavraPixtral4 a = *reinterpret_cast<const PalavraPixtral4*>(orig);
            const PalavraPixtral4 b = *reinterpret_cast<const PalavraPixtral4*>(orig + 8);
            fragQ[c] = __builtin_bit_cast(CurtoPixtral16, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
        } else {
            const PalavraPixtral4 z{0u, 0u, 0u, 0u};
            fragQ[c] = __builtin_bit_cast(CurtoPixtral16, __builtin_shufflevector(z, z, 0, 1, 2, 3, 4, 5, 6, 7));
        }
    }

    RealPixtral8 saida[FRAG];
    #pragma unroll
    for (int c = 0; c < FRAG; ++c) saida[c] = RealPixtral8{0, 0, 0, 0, 0, 0, 0, 0};
    float maximo = -__builtin_inff();
    float somaParcial = 0.0f;

    // 128 threads carregam 32 chaves × 128 dims = 512 blocos de 8 BF16 (4 por thread)
    for (uint32_t chave0 = 0u; chave0 < n_patches; chave0 += uint32_t(BKV)) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int pedaco = tid + 128 * u;
            const int j_loc = pedaco >> 4;         // 0..31 (16 pedaços de 8 por chave)
            const int d_loc = (pedaco & 15) * 8;   // 0, 8, ..., 120
            const uint32_t j_glob = chave0 + uint32_t(j_loc);
            PalavraPixtral4 pk{0u, 0u, 0u, 0u};
            PalavraPixtral4 pv{0u, 0u, 0u, 0u};
            if (j_glob < n_patches) {
                const size_t off = (size_t(j_glob) * 16ull + cabeca) * D + uint32_t(d_loc);
                pk = *reinterpret_cast<const PalavraPixtral4*>(k + off);
                pv = *reinterpret_cast<const PalavraPixtral4*>(v + off);
            }
            *reinterpret_cast<PalavraPixtral4*>(chaves + j_loc * PASSO_K + d_loc) = pk;
            const uint16_t* pv16 = reinterpret_cast<const uint16_t*>(&pv);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                valoresT[(d_loc + r) * PASSO_V + j_loc] = pv16[r];
            }
        }
        __syncthreads();

        RealPixtral8 escores[BKV / 16];
        #pragma unroll
        for (int kt = 0; kt < BKV / 16; ++kt) {
            escores[kt] = RealPixtral8{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int c = 0; c < FRAG; ++c) {
                escores[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    fragmento_pixtral(chaves, kt * 16 + colunaVia, c * 16, PASSO_K), fragQ[c], escores[kt]);
            }
        }

        float maximoBloco = -__builtin_inff();
        #pragma unroll
        for (int kt = 0; kt < BKV / 16; ++kt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ch = chave0 + uint32_t(kt * 16 + 2 * i + metade);
                const float t = (ch < n_patches) ? (escores[kt][i] * ESCALA_LOG2) : -__builtin_inff();
                escores[kt][i] = t;
                maximoBloco = fmaxf(maximoBloco, t);
            }
        }
        maximoBloco = fmaxf(maximoBloco, pixtral_outra_metade(maximoBloco));
        const float maximoNovo = fmaxf(maximo, maximoBloco);
        const float fator = (maximo == -__builtin_inff()) ? 0.0f : __builtin_amdgcn_exp2f(maximo - maximoNovo);
        maximo = maximoNovo;
        somaParcial *= fator;
        #pragma unroll
        for (int c = 0; c < FRAG; ++c) saida[c] *= fator;

        #pragma unroll
        for (int kt = 0; kt < BKV / 16; ++kt) {
            uint16_t meus[8], outros[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float prob = __builtin_amdgcn_exp2f(escores[kt][i] - maximoNovo);
                somaParcial += prob;
                meus[i] = f32_para_bf16(prob);
            }
            __builtin_amdgcn_sched_barrier(0);  // adiantar as do ladrilho seguinte não caberia em registrador
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                outros[i] = uint16_t(__builtin_amdgcn_permlanex16(
                    int(meus[i]), int(meus[i]), 0x76543210u, 0xfedcba98u, false, false));
            }
            PalavraPixtral4 a, b;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t par0 = metade ? outros[2 * i] : meus[2 * i];
                const uint16_t impar0 = metade ? meus[2 * i] : outros[2 * i];
                const uint16_t par1 = metade ? outros[2 * i + 1] : meus[2 * i + 1];
                const uint16_t impar1 = metade ? meus[2 * i + 1] : outros[2 * i + 1];
                const uint32_t primeira = uint32_t(par0) | (uint32_t(impar0) << 16);
                const uint32_t segunda = uint32_t(par1) | (uint32_t(impar1) << 16);
                if (i < 2) { a[2 * i] = primeira; a[2 * i + 1] = segunda; }
                else { b[2 * i - 4] = primeira; b[2 * i - 3] = segunda; }
            }
            const CurtoPixtral16 probs =
                __builtin_bit_cast(CurtoPixtral16, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
            #pragma unroll
            for (int c = 0; c < FRAG; ++c) {
                saida[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    fragmento_pixtral(valoresT, c * 16 + colunaVia, kt * 16, PASSO_V), probs, saida[c]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    if (consulta >= n_patches) return;
    const float soma = somaParcial + pixtral_outra_metade(somaParcial);
    const float inv = (soma > 0.0f) ? (1.0f / soma) : 0.0f;
    uint16_t* dst = out + (size_t(consulta) * 16ull + cabeca) * D;
    #pragma unroll
    for (int c = 0; c < FRAG; ++c) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = c * 16 + 2 * i + metade;
            dst[d] = f32_para_bf16(saida[c][i] * inv);
        }
    }
}

/**
 * Reorganiza os patches `[H_p, W_p, 2048]` no layout exato de `F.unfold(kernel_size=2, stride=2)` do
 * `Mistral3PatchMerger`: `dst[mr*W_m + mc, c*4 + dy*2 + dx] = src[(2*mr+dy)*W_p + (2*mc+dx), c]`.
 *
 * @param src [H_p * W_p, 2048] BF16 saída pós-`pre_mm_projector_norm`
 * @param dst [H_m * W_m, 8192] BF16 entrada pronta para `patch_merger.merging_layer` (`[2048, 8192]`)
 * @param h_m linhas pós-merge (`H_p / 2`)
 * @param w_m colunas pós-merge (`W_p / 2`)
 * @return void
 * @llmdoc Grid: `(h_m * w_m, 8)`, Block: `(256)` (`8 * 256 = 2048` canais por token merged, `0 B/lane` spill).
 */
__global__ __launch_bounds__(256, 8)
void pixtral_patch_merger_unfold2x2(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t h_m,
    uint32_t w_m
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t c = blockIdx.y * 256u + threadIdx.x;
    if (tok >= h_m * w_m || c >= 2048u) return;

    const uint32_t mr = tok / w_m;
    const uint32_t mc = tok % w_m;
    const uint32_t w_p = w_m * 2u;
    const uint64_t p00 = uint64_t(2u * mr + 0u) * w_p + uint64_t(2u * mc + 0u);
    const uint64_t p01 = p00 + 1ull;
    const uint64_t p10 = uint64_t(2u * mr + 1u) * w_p + uint64_t(2u * mc + 0u);
    const uint64_t p11 = p10 + 1ull;

    uint16_t* out = dst + uint64_t(tok) * 8192ull + uint64_t(c) * 4ull;
    out[0] = src[p00 * 2048ull + c];
    out[1] = src[p01 * 2048ull + c];
    out[2] = src[p10 * 2048ull + c];
    out[3] = src[p11 * 2048ull + c];
}

}  // namespace megakernel::mistral5
