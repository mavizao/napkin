/**
 * Sorteio com temperatura comum aos três motores, por linha de logits e independente dos rascunhos (`0 B/lane` spill):
 * - `LinhasSorteio` e `SorteioDaLinha`: dono, semente e posição de cada linha de um lançamento;
 * - `pontos_sorteio`: pontuação de um token (Gumbel-Max), usada também pela triagem e pelo refino da cabeça;
 * - `sorteio_maior_m16`, `sorteio_candidatos_m16` e `sorteio_escolher_m16`: escolha sobre os logits do vocabulário inteiro, em
 *   vários grupos por linha, para pedidos com `top_p` ou `top_k`.
 *
 * Responsabilidades: sortear cada posição só com `(semente, posição, logits)`. O rascunho é aceito quando é igual ao token
 * sorteado, o que tem a chance `p(rascunho)`, a mesma da amostragem por rejeição com proposta determinística, sem precisar da soma
 * das probabilidades. Por isso, com os mesmos logits, a escolha não muda com a quantidade de rascunhos nem com os outros pedidos do
 * passo. Os logits, porém, podem mudar no arredondamento: nos Qwen, a quantidade de vagas do passo e, com até duas vagas, o `top_p`
 * ou `top_k` de qualquer uma escolhem o kernel da cabeça, e com ele a ordem das somas.
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Com `top_p < 1`, a massa de cada token entra em ponto fixo de `2^-24`: abaixo de `17,33 T` do maior logit ela é zero e o
 *   token não muda corte nem sorteio. Com `top_k`, a lista serve quando tem ao menos `top_k` tokens; senão vale o vocabulário inteiro.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <stdexcept>

#include "amostragem_estocastica_m16.h"

namespace megakernel::amostragem {

constexpr uint32_t SORTEIO_POR_THREAD = 8u;           ///< logits por thread
constexpr uint32_t SORTEIO_POR_GRUPO = 256u * SORTEIO_POR_THREAD;  ///< logits por grupo de trabalho
constexpr float SORTEIO_JANELA_TOP_P = 17.5f;         ///< em unidades de `T`; a massa em ponto fixo zera em `25 ln 2 = 17,33`
constexpr float SORTEIO_JANELA_TOP_K = 13.0f;         ///< janela mínima, em logits, da lista com `top_k`

/** @param vocab tamanho do vocabulário @return uint32_t grupos de trabalho por linha */
constexpr uint32_t blocos_sorteio(uint32_t vocab) { return (vocab + SORTEIO_POR_GRUPO - 1u) / SORTEIO_POR_GRUPO; }

/** Redução de uma linha do sorteio; `sorteio_escolher_m16` a deixa zerada para o passo seguinte. */
struct EstadoSorteio {
    unsigned int chave_maior;           ///< `chave_ord_u32_amostragem` do maior logit
    unsigned int nao_finito;            ///< diferente de zero se algum logit não é finito
    unsigned int candidatos;            ///< tokens na lista
    unsigned int reservado;
    unsigned long long melhor;          ///< sem lista: chave da maior pontuação `<< 32 | ~token`
};

/** Como pontuar os tokens de uma linha sem cortes: `z * escala + ruído`; com `escala = 1` e sem ruído, é o próprio logit. */
struct SorteioDaLinha {
    uint64_t semente;
    uint64_t posicao;   ///< posição absoluta da linha
    float escala;       ///< `1 / T`, ou `1` no modo guloso
    bool ativo;         ///< verdadeiro com temperatura
};

/** Escolha do maior logit, sem sorteio. */
constexpr SorteioDaLinha SEM_SORTEIO{0ull, 0ull, 1.0f, false};

/**
 * Como pontuar uma linha, sem levar em conta `top_p` nem `top_k`.
 *
 * @param p parâmetros do pedido
 * @param deslocamento linhas depois da posição `p.pos_base`
 * @return SorteioDaLinha guloso com `temperature` zero ou `top_k = 1`
 */
__host__ __device__ __forceinline__ SorteioDaLinha sorteio_da_linha(const ParamAmostragemDev& p, uint32_t deslocamento) {
    const bool ativo = p.inv_temp > 0.0f && p.top_k != 1u;
    return {p.seed, p.pos_base + uint64_t(deslocamento), ativo ? p.inv_temp : 1.0f, ativo};
}

/** @param s sorteio da linha @param token token @return float ruído de Gumbel do token, `0` no modo guloso */
__device__ __forceinline__ float ruido_sorteio(const SorteioDaLinha& s, uint32_t token) {
    return s.ativo ? -logf(-logf(philox_u01(s.semente, s.posicao, 0u, token))) : 0.0f;
}

/** @param s sorteio da linha @param z logit @param ruido saída de `ruido_sorteio` @return float pontuação do token */
__device__ __forceinline__ float pontos_sorteio(const SorteioDaLinha& s, float z, float ruido) { return fmaf(z, s.escala, ruido); }

/** Pedidos donos das linhas de um lançamento, com linhas seguidas para cada um; sem nenhum pedido, todas são gulosas. */
struct LinhasSorteio {
    static constexpr uint32_t PEDIDOS = 4u;
    const ParamAmostragemDev* param[PEDIDOS];  ///< parâmetros de cada pedido, na GPU
    uint32_t primeira[PEDIDOS];                ///< primeira linha de cada pedido
    uint32_t pedidos;                          ///< pedidos válidos
    uint32_t total;                            ///< linhas somadas

    /**
     * Acrescenta um pedido depois dos que já entraram.
     *
     * @param p parâmetros na GPU; `pos_base` é a posição da primeira linha do pedido
     * @param linhas linhas do pedido
     * @return void
     * @throws std::logic_error com mais de `PEDIDOS` pedidos
     */
    void acrescentar(const ParamAmostragemDev* p, uint32_t linhas) {
        if (pedidos >= PEDIDOS) throw std::logic_error("LinhasSorteio: more than 4 requests in one sampling launch");
        param[pedidos] = p;
        primeira[pedidos] = total;
        total += linhas;
        ++pedidos;
    }

    /** @param m linha de logits @return uint32_t pedido dono dela */
    __device__ __forceinline__ uint32_t dono(uint32_t m) const {
        uint32_t i = 0u;
        #pragma unroll
        for (uint32_t j = 1u; j < PEDIDOS; ++j) {
            if (j < pedidos && m >= primeira[j]) i = j;
        }
        return i;
    }

    /** @param m linha de logits @return SorteioDaLinha como pontuar os tokens dela, sem `top_p` nem `top_k` */
    __device__ __forceinline__ SorteioDaLinha sorteio(uint32_t m) const {
        if (pedidos == 0u) return {0ull, 0ull, 1.0f, false};
        const uint32_t i = dono(m);
        return sorteio_da_linha(*param[i], m - primeira[i]);
    }
};

/**
 * Sorteio de uma linha igual em toda a onda, em registradores escalares.
 *
 * @param linhas donos das linhas
 * @param m linha, a mesma em todas as vias da onda
 * @return SorteioDaLinha como pontuar os tokens dela
 */
__device__ __forceinline__ SorteioDaLinha sorteio_da_onda(const LinhasSorteio& linhas, uint32_t m) {
    const SorteioDaLinha s = linhas.sorteio(m);
    auto escalar = [](uint32_t v) __attribute__((always_inline)) { return uint32_t(__builtin_amdgcn_readfirstlane(v)); };
    auto escalar64 = [&](uint64_t v) __attribute__((always_inline)) {
        return (uint64_t(escalar(uint32_t(v >> 32))) << 32) | uint64_t(escalar(uint32_t(v)));
    };
    return {escalar64(s.semente), escalar64(s.posicao), __uint_as_float(escalar(__float_as_uint(s.escala))), escalar(s.ativo ? 1u : 0u) != 0u};
}

/** @param p parâmetros @param vocab tamanho do vocabulário @return bool verdadeiro se `top_p` ou `top_k` tiram tokens do sorteio */
__host__ __device__ inline bool tem_cortes_sorteio(const ParamAmostragemDev& p, uint32_t vocab) {
    if (!(p.inv_temp > 0.0f) || p.top_k == 1u) return false;
    return (p.top_p < 1.0f && p.top_p > 0.0f) || (p.top_k != 0u && p.top_k < vocab);
}

/** @param chave saída de `chave_ord_u32_amostragem` @return float valor original */
__device__ __forceinline__ float valor_da_chave_sorteio(uint32_t chave) {
    return __uint_as_float((chave & 0x80000000u) ? (chave ^ 0x80000000u) : ~chave);
}

/**
 * Maior logit de cada linha.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param estado `[M]` zerado; recebe `chave_maior` e `nao_finito`
 * @return void
 * @llmdoc Grid: `(blocos_sorteio(VOCAB), M)`, Block: `(256)`.
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_maior_m16(const float* __restrict__ logits, EstadoSorteio* estado) {
    const float* z = logits + uint64_t(blockIdx.y) * VOCAB;
    const uint32_t tok0 = blockIdx.x * SORTEIO_POR_GRUPO + threadIdx.x;
    uint32_t maior = 0u, ruim = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
        const uint32_t tk = tok0 + j * 256u;
        if (VOCAB % SORTEIO_POR_GRUPO != 0u && tk >= VOCAB) break;
        const float v = z[tk];
        if (!isfinite(v)) ruim = 1u;
        const uint32_t ch = chave_ord_u32_amostragem(v);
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
 * Sem cortes, pontua todos os tokens e guarda o melhor; com cortes, lista os que podem passar deles.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param linhas donos das linhas
 * @param estado `[M]` saída de `sorteio_maior_m16`; recebe `melhor` ou `candidatos`
 * @param lista `[M, VOCAB]` uint32 tokens listados
 * @return void
 * @llmdoc Grid: `(blocos_sorteio(VOCAB), M)`, Block: `(256)`.
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_candidatos_m16(const float* __restrict__ logits, LinhasSorteio linhas, EstadoSorteio* estado, uint32_t* __restrict__ lista) {
    constexpr bool PARCIAL = VOCAB % SORTEIO_POR_GRUPO != 0u;
    const uint32_t m = blockIdx.y;
    EstadoSorteio& e = estado[m];
    if (e.nao_finito != 0u) return;
    const ParamAmostragemDev p = *linhas.param[linhas.dono(m)];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tok0 = blockIdx.x * SORTEIO_POR_GRUPO + threadIdx.x;
    const float* z = logits + uint64_t(m) * VOCAB;
    if (!tem_cortes_sorteio(p, VOCAB)) {
        const SorteioDaLinha s = linhas.sorteio(m);
        uint32_t melhor_ch = 0u, melhor_tk = 0u;
        #pragma unroll 1
        for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
            const uint32_t tk = tok0 + j * 256u;
            if (PARCIAL && tk >= VOCAB) break;
            const uint32_t ch = chave_ord_u32_amostragem(pontos_sorteio(s, z[tk], ruido_sorteio(s, tk)));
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
        }
        if (lane == 0u && melhor_ch != 0u) atomicMax(&e.melhor, (static_cast<unsigned long long>(melhor_ch) << 32) | inv);
        return;
    }
    const float janela_p = SORTEIO_JANELA_TOP_P / p.inv_temp;
    const float corte = valor_da_chave_sorteio(e.chave_maior) - ((p.top_k > 1u) ? fmaxf(janela_p, SORTEIO_JANELA_TOP_K) : janela_p);
    uint32_t vivos[SORTEIO_POR_THREAD], total = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
        const uint32_t tk = tok0 + j * 256u;
        const bool existe = !PARCIAL || tk < VOCAB;
        vivos[j] = __builtin_amdgcn_ballot_w32(existe && z[existe ? tk : 0u] >= corte);
        total += uint32_t(__builtin_popcount(vivos[j]));
    }
    if (total == 0u) return;
    uint32_t base = (lane == 0u) ? atomicAdd(&e.candidatos, total) : 0u;
    base = __builtin_amdgcn_readfirstlane(base);
    #pragma unroll
    for (uint32_t j = 0u; j < SORTEIO_POR_THREAD; ++j) {
        if ((vivos[j] >> lane) & 1u) lista[uint64_t(m) * VOCAB + base + __builtin_amdgcn_mbcnt_lo(vivos[j], 0u)] = tok0 + j * 256u;
        base += uint32_t(__builtin_popcount(vivos[j]));
    }
}

/**
 * Fecha a escolha de cada linha e zera `estado`.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @param logits `[M, VOCAB]` FP32
 * @param linhas donos das linhas
 * @param estado `[M]` redução das etapas anteriores
 * @param lista `[M, VOCAB]` uint32 tokens listados
 * @param token_out `[M]` int32 token escolhido; `-1` com logit não finito
 * @return void
 * @llmdoc Grid: `(M)`, Block: `(256)`.
 */
template <uint32_t VOCAB>
__global__ __launch_bounds__(256)
void sorteio_escolher_m16(const float* __restrict__ logits, LinhasSorteio linhas, EstadoSorteio* estado,
                          const uint32_t* __restrict__ lista, int32_t* __restrict__ token_out) {
    const uint32_t m = blockIdx.x;
    const EstadoSorteio e = estado[m];
    const uint32_t i = linhas.dono(m);
    const ParamAmostragemDev p = *linhas.param[i];
    const float* z = logits + uint64_t(m) * VOCAB;
    const uint64_t pos_abs = p.pos_base + uint64_t(m - linhas.primeira[i]);
    int32_t tok = -1;
    if (e.nao_finito == 0u) {
        if (!tem_cortes_sorteio(p, VOCAB)) tok = int32_t(~uint32_t(e.melhor));
        else if (p.top_k > 1u && e.candidatos < p.top_k) tok = amostrar_nucleo_m16(FonteVocabulario{z, VOCAB}, p, pos_abs);
        else tok = amostrar_nucleo_m16(FonteLista{z, VOCAB, lista + uint64_t(m) * VOCAB, e.candidatos}, p, pos_abs);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        token_out[m] = tok;
        estado[m] = EstadoSorteio{};
    }
}

/**
 * Enfileira o sorteio de todas as linhas de `linhas` sobre os logits do vocabulário inteiro.
 *
 * @tparam VOCAB tamanho do vocabulário
 * @tparam Checar `void(const char*)`
 * @param logits `[linhas.total, VOCAB]` FP32
 * @param linhas donos das linhas, com ao menos um pedido
 * @param estado `[linhas.total]` zerado antes do primeiro uso
 * @param lista `[linhas.total, VOCAB]` uint32 de rascunho
 * @param token_out `[linhas.total]` int32 tokens escolhidos
 * @param fluxo fluxo HIP, em execução ou em captura
 * @param checar confere o lançamento que acabou de sair
 * @return void
 */
template <uint32_t VOCAB, class Checar>
inline void lancar_sorteio(const float* logits, const LinhasSorteio& linhas, EstadoSorteio* estado, uint32_t* lista,
                           int32_t* token_out, hipStream_t fluxo, Checar&& checar) {
    const dim3 grade(blocos_sorteio(VOCAB), linhas.total);
    hipLaunchKernelGGL((sorteio_maior_m16<VOCAB>), grade, dim3(256u), 0, fluxo, logits, estado);
    checar("sorteio_maior_m16");
    hipLaunchKernelGGL((sorteio_candidatos_m16<VOCAB>), grade, dim3(256u), 0, fluxo, logits, linhas, estado, lista);
    checar("sorteio_candidatos_m16");
    hipLaunchKernelGGL((sorteio_escolher_m16<VOCAB>), dim3(linhas.total), dim3(256u), 0, fluxo, logits, linhas, estado, lista,
                       token_out);
    checar("sorteio_escolher_m16");
}

}  // namespace megakernel::amostragem
