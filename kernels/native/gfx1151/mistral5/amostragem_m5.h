/**
 * Sorteio com temperatura do Mistral 5 Nano espalhado por 128 grupos por posição (`0 B/lane` spill):
 * - `amostra_maior_m5`: maior logit e detecção de não finito;
 * - `amostra_candidatos_m5`: sem cortes, já faz o sorteio inteiro; com `top_p` ou `top_k`, lista os tokens que podem passar deles;
 * - `amostra_escolher_m5`: fecha o sorteio, com `amostrar_nucleo_m16` sobre a lista quando há cortes.
 *
 * Responsabilidades: dar o mesmo token que `amostrar_linha_nucleo_m16` sobre o vocabulário inteiro, com a mesma semente, sem varrer
 * os 262.144 logits até 11 vezes num grupo só.
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Com `top_p < 1`, a massa de cada token entra em ponto fixo de `2^-24`: abaixo de `17,33 T` do maior logit ela é zero e o
 *   token não muda corte nem sorteio. Com `top_k`, a lista serve quando tem ao menos `top_k` tokens; senão vale o vocabulário inteiro.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

#include "../amostragem_estocastica_m16.h"

namespace megakernel::mistral5 {

constexpr uint32_t AMOSTRA_BLOCOS = 128u;           ///< grupos por posição
constexpr uint32_t AMOSTRA_POR_THREAD = 8u;         ///< logits por thread (`128 * 256 * 8 = 262.144`)
constexpr float AMOSTRA_JANELA_TOP_P = 17.5f;       ///< em unidades de `T`; a massa em ponto fixo zera em `25 ln 2 = 17,33`
constexpr float AMOSTRA_JANELA_TOP_K = 13.0f;       ///< janela mínima, em logits, da lista com `top_k`

/** Redução de uma posição do sorteio; `amostra_escolher_m5` a deixa zerada para o passo seguinte. */
struct EstadoAmostraM5 {
    unsigned int chave_maior;           ///< `chave_ord_u32_amostragem` do maior logit
    unsigned int nao_finito;            ///< diferente de zero se algum logit não é finito
    unsigned int candidatos;            ///< tokens na lista
    unsigned int reservado;
    unsigned long long melhor;          ///< sem cortes: chave da maior pontuação `<< 32 | ~token`
    unsigned long long massa;           ///< sem cortes: soma de `exp((z - maior) / T)` em ponto fixo
};

/** @param p parâmetros @return bool verdadeiro sem `top_p` nem `top_k`: todo token concorre */
__device__ __forceinline__ bool amostra_sem_cortes_m5(const amostragem::ParamAmostragemDev& p) {
    return !(p.top_p < 1.0f && p.top_p > 0.0f) && (p.top_k == 0u || p.top_k >= uint32_t(dimensoes_mistral5::VOCABULARIO));
}

/** @param chave saída de `chave_ord_u32_amostragem` @return float valor original */
__device__ __forceinline__ float valor_da_chave_m5(uint32_t chave) {
    return __uint_as_float((chave & 0x80000000u) ? (chave ^ 0x80000000u) : ~chave);
}

/**
 * Maior logit de cada posição.
 *
 * @param logits `[M, 262144]` FP32
 * @param estado `[M]` zerado; recebe `chave_maior` e `nao_finito`
 * @return void
 * @llmdoc Grid: `(128, M)`, Block: `(256)`.
 */
__global__ __launch_bounds__(256)
void amostra_maior_m5(const float* __restrict__ logits, EstadoAmostraM5* estado) {
    const float* z = logits + uint64_t(blockIdx.y) * uint32_t(dimensoes_mistral5::VOCABULARIO) +
                     blockIdx.x * (256u * AMOSTRA_POR_THREAD) + threadIdx.x;
    uint32_t maior = 0u, ruim = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < AMOSTRA_POR_THREAD; ++j) {
        const float v = z[j * 256u];
        if (!isfinite(v)) ruim = 1u;
        const uint32_t ch = amostragem::chave_ord_u32_amostragem(v);
        maior = (ch > maior) ? ch : maior;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor(maior, off, 32);
        maior = (o > maior) ? o : maior;
    }
    const uint32_t algum = __builtin_amdgcn_ballot_w32(ruim != 0u);
    if ((threadIdx.x & 31u) == 0u) {
        atomicMax(&estado[blockIdx.y].chave_maior, maior);
        if (algum != 0u) atomicOr(&estado[blockIdx.y].nao_finito, 1u);
    }
}

/**
 * Sem cortes, pontua todos os tokens (Gumbel-Max) e soma a massa; com cortes, lista os que podem passar deles.
 *
 * @param logits `[M, 262144]` FP32
 * @param m quantidade de posições M
 * @param tokens_entrada `[M]` int32: âncora e rascunhos
 * @param param_dev `[1]` parâmetros da amostragem
 * @param estado `[M]` saída de `amostra_maior_m5`; recebe `candidatos`, ou `melhor` e `massa`
 * @param lista `[M, 262144]` uint32 tokens listados
 * @return void
 * @llmdoc Grid: `(128, M)`, Block: `(256)`. Com rascunho na posição, o sorteio é o da correção (canal 4, sem o rascunho).
 */
__global__ __launch_bounds__(256)
void amostra_candidatos_m5(const float* __restrict__ logits, uint32_t m, const int32_t* __restrict__ tokens_entrada,
                           const amostragem::ParamAmostragemDev* __restrict__ param_dev, EstadoAmostraM5* estado, uint32_t* __restrict__ lista) {
    using namespace amostragem;
    constexpr uint32_t V = uint32_t(dimensoes_mistral5::VOCABULARIO);
    const uint32_t pos = blockIdx.y;
    EstadoAmostraM5& e = estado[pos];
    if (e.nao_finito != 0u) return;
    const ParamAmostragemDev p = *param_dev;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tok0 = blockIdx.x * (256u * AMOSTRA_POR_THREAD) + threadIdx.x;
    const float* z = logits + uint64_t(pos) * V;
    const float maior = valor_da_chave_m5(e.chave_maior);
    if (amostra_sem_cortes_m5(p)) {
        const int32_t rascunho = (pos + 1u < m) ? tokens_entrada[pos + 1u] : -1;
        const uint32_t canal = (rascunho >= 0) ? 4u : 0u;
        uint32_t melhor_ch = 0u, melhor_tk = 0u;
        uint64_t massa = 0ull;
        #pragma unroll 1
        for (uint32_t j = 0u; j < AMOSTRA_POR_THREAD; ++j) {
            const uint32_t tk = tok0 + j * 256u;
            const float c = (z[tk] - maior) * p.inv_temp;
            if (rascunho >= 0) massa += uint64_t(expf(c) * ESCALA_SOMA_EXATA);
            if (int32_t(tk) == rascunho) continue;
            const float g = -logf(-logf(philox_u01(p.seed, p.pos_base + uint64_t(pos), canal, tk)));
            const uint32_t ch = chave_ord_u32_amostragem(c + g);
            if (ch > melhor_ch) {                          // em empate fica o menor token, visto antes
                melhor_ch = ch;
                melhor_tk = tk;
            }
        }
        uint32_t inv = ~melhor_tk;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t oc = __shfl_xor(melhor_ch, off, 32), oi = __shfl_xor(inv, off, 32);
            if (oc > melhor_ch || (oc == melhor_ch && oi > inv)) {
                melhor_ch = oc;
                inv = oi;
            }
            const uint32_t lo = __shfl_xor(uint32_t(massa), off, 32), hi = __shfl_xor(uint32_t(massa >> 32), off, 32);
            massa += (uint64_t(hi) << 32) | uint64_t(lo);
        }
        if (lane == 0u) {
            atomicMax(&e.melhor, (static_cast<unsigned long long>(melhor_ch) << 32) | inv);
            if (rascunho >= 0) atomicAdd(&e.massa, static_cast<unsigned long long>(massa));
        }
        return;
    }
    const float janela_p = AMOSTRA_JANELA_TOP_P / p.inv_temp;
    const float corte = maior - ((p.top_k > 1u) ? fmaxf(janela_p, AMOSTRA_JANELA_TOP_K) : janela_p);
    uint32_t vivos[AMOSTRA_POR_THREAD], total = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < AMOSTRA_POR_THREAD; ++j) {
        vivos[j] = __builtin_amdgcn_ballot_w32(z[tok0 + j * 256u] >= corte);
        total += uint32_t(__builtin_popcount(vivos[j]));
    }
    if (total == 0u) return;
    uint32_t base = (lane == 0u) ? atomicAdd(&e.candidatos, total) : 0u;
    base = __builtin_amdgcn_readfirstlane(base);
    #pragma unroll
    for (uint32_t j = 0u; j < AMOSTRA_POR_THREAD; ++j) {
        if ((vivos[j] >> lane) & 1u) lista[uint64_t(pos) * V + base + __builtin_amdgcn_mbcnt_lo(vivos[j], 0u)] = tok0 + j * 256u;
        base += uint32_t(__builtin_popcount(vivos[j]));
    }
}

/**
 * Fecha o sorteio de cada posição e zera `estado`.
 *
 * @param logits `[M, 262144]` FP32
 * @param m quantidade de posições M
 * @param tokens_entrada `[M]` int32: âncora e rascunhos
 * @param param_dev `[1]` parâmetros da amostragem
 * @param estado `[M]` redução das etapas anteriores
 * @param lista `[M, 262144]` uint32 tokens listados
 * @param token_out `[M]` int32: rascunho aceito, correção ou token livre; `-1` com logit não finito
 * @return void
 * @llmdoc Grid: `(M)`, Block: `(256)`.
 */
__global__ __launch_bounds__(256)
void amostra_escolher_m5(const float* __restrict__ logits, uint32_t m, const int32_t* __restrict__ tokens_entrada,
                         const amostragem::ParamAmostragemDev* __restrict__ param_dev, EstadoAmostraM5* estado,
                         const uint32_t* __restrict__ lista, int32_t* __restrict__ token_out) {
    using namespace amostragem;
    constexpr uint32_t V = uint32_t(dimensoes_mistral5::VOCABULARIO);
    const uint32_t pos = blockIdx.x;
    const EstadoAmostraM5 e = estado[pos];
    const ParamAmostragemDev p = *param_dev;
    const float* z = logits + uint64_t(pos) * V;
    const uint64_t pos_abs = p.pos_base + uint64_t(pos);
    const int32_t rascunho = (pos + 1u < m) ? tokens_entrada[pos + 1u] : -1;
    int32_t tok = -1;
    if (e.nao_finito == 0u) {
        if (amostra_sem_cortes_m5(p)) {
            tok = int32_t(~uint32_t(e.melhor));
            if (rascunho >= 0) {
                const float massa = float(e.massa) / ESCALA_SOMA_EXATA;
                const float chance = expf((z[rascunho] - valor_da_chave_m5(e.chave_maior)) * p.inv_temp) / massa;
                if (philox_u01(p.seed, pos_abs, 1u, 0u) < chance) tok = rascunho;
            }
        } else if (p.top_k > 1u && e.candidatos < p.top_k) {
            tok = amostrar_nucleo_m16(FonteVocabulario{z, V}, p, pos_abs, rascunho);
        } else {
            tok = amostrar_nucleo_m16(FonteLista{z, V, lista + uint64_t(pos) * V, e.candidatos}, p, pos_abs, rascunho);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        token_out[pos] = tok;
        estado[pos] = EstadoAmostraM5{};
    }
}

}  // namespace megakernel::mistral5
