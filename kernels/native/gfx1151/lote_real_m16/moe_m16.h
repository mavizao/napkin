/**
 * Kernels dedicados do MoE W4A16 (MXFP4) híbrido para o lote M = 4·V (Frente D: VALU anel <=8 + WMMA >=9).
 *
 * Responsabilidades:
 * - executar o roteador BF16 + top-10 + TabelaSlots + ListaTrabalhoMoE num único lançamento fundido
 *   (`moe_roteador_topk_fundido_lote_m16<V>`) em `(N_EXPERTS / 8 + 1) × 256` threads (8 experts/CTA, cargas NT de
 *   `W_gate` preservando o GL2, conversão `x_fp16` paralela antes do ticket `ultimo_bloco` e 0 B de LDS `logits_coh`,
 *   em VALU FP32 δ = 0, ordenando maiores primeiro: WMMA `n >= 9` -> VALU `5..8` -> VALU `2..4` -> VALU `1`);
 * - executar gate+up W4A16 num único kernel híbrido (20 KiB LDS em union):
 *     * n <= 4: anel v[10] (gate -> up -> próximo ladrilho) + leiaute LDS transposto L = 8 sem conflito de banco;
 *     * 5 <= n <= 8: anel em 2 meias-linhas K/2 na LDS transposta L = 8 (20 KiB / 16 KiB) com T/2 cargas em paralelo e SMEM assíncrono;
 *     * n >= 9 (apenas V >= 3): WMMA 16×16×16 FP16→FP32 com streaming KT = 256 em buffer duplo (16 KiB LDS), 10 blocos paralelos/slot;
 * - executar down W4A16 num único kernel híbrido (5/4 KiB LDS em V = 1, 10/8 KiB LDS em V = 2, 20/16 KiB LDS em V >= 3):
 *     * n <= 4 e 5 <= n <= 8: anel vd[5] com pré-carga it + 1 + leiaute LDS transposto L = 4 sem conflito de banco;
 *     * n >= 9 (apenas V >= 3): WMMA 16×16×16 FP16→FP32 com h inteiro na LDS (20 KiB), 20 blocos paralelos/slot (128 linhas/bloco);
 * - entregar y_slot quente no cache L2 para consumo fundido por hc_combinar_normar_pos_moe_lote_m16 (zero moe_combinar,
 *   zero atomicAdd FP32 B6.3c).
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Todos os kernels rodam fora do persistente.hsaco (64 KiB de LDS disponíveis). Quando usar_wmma = false
 *   (modo δ = 0 puro ou J2), todos os slots usam exclusivamente VALU com paridade bit a bit contra a referência.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "memoria_m16.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "../f3_saida/w8a16_device.h"
#include "../mxfp4_delta_e8m0.h"

namespace megakernel::lote_real_m16 {

/** Máximo de slots ativos para M <= 16 (16 × 10 + 1 = 161). */
inline constexpr int MOE_SLOTS_GRID_MAX = LINHAS_MAXIMAS * f3moe::TOPK + 1;

/**
 * Posição transposta na LDS para eliminar conflitos de banco entre L lanes na leitura ds_load_b128.
 *
 * @tparam L lanes por linha (8 no gate+up, 4 no down)
 * @param u índice natural de uint4 na linha (g = u >> 2, d = u & 3)
 * @return uint32_t índice transposto (g / L) * 4L + d * L + (g % L)
 */
template <int L>
__device__ __forceinline__ uint32_t moe_posicao_lds(uint32_t u) {
    const uint32_t g = u >> 2;
    const uint32_t d = u & 3u;
    return (g / uint32_t(L)) * (4u * uint32_t(L)) + d * uint32_t(L) + (g % uint32_t(L));
}

/**
 * Deslocamento inicial em uint4 na LDS transposta para a fileira q e a lane lado.
 *
 * @tparam L lanes por linha (8 no gate+up, 4 no down)
 * @param q índice da fileira (g / L)
 * @param lado índice da lane na linha (g % L)
 * @return int índice do primeiro uint4 do grupo
 */
template <int L>
__device__ __forceinline__ int moe_grupo_lds(int q, int lado) {
    return q * (4 * L) + lado;
}

/**
 * Produto escalar de 32 elementos FP16 com passo explícito PASSO na LDS (independe de MK395_MOTOR_DLL).
 *
 * @tparam PASSO passo entre os 4 uint4 do grupo (8 no gate+up transposto, 4 no down transposto, 1 no natural)
 * @param p 16 pares FP16 desquantizados do grupo
 * @param xg ponteiro na LDS para o primeiro uint4 do grupo
 * @return float soma parcial FP32 exata em 4 cadeias independentes (v_dual_dot2acc)
 */
template <int PASSO>
__device__ __forceinline__ float moe_produto_grupo_passo(const uint32_t (&p)[16], const uint4* xg) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint4 xv = xg[PASSO * d];
        a0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(f3moe::meio2, p[4 * d + 0]),
                                    __builtin_bit_cast(f3moe::meio2, xv.x), a0, false);
        a1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(f3moe::meio2, p[4 * d + 1]),
                                    __builtin_bit_cast(f3moe::meio2, xv.y), a1, false);
        a2 = __builtin_amdgcn_fdot2(__builtin_bit_cast(f3moe::meio2, p[4 * d + 2]),
                                    __builtin_bit_cast(f3moe::meio2, xv.z), a2, false);
        a3 = __builtin_amdgcn_fdot2(__builtin_bit_cast(f3moe::meio2, p[4 * d + 3]),
                                    __builtin_bit_cast(f3moe::meio2, xv.w), a3, false);
    }
    return (a0 + a1) + (a2 + a3);
}

/**
 * Converte 8 elementos BF16 (uint4) para 8 FP16 no leiaute permutado [0,4,1,5,2,6,3,7] de f3moe.
 *
 * @param raw 8 elementos BF16 empacotados
 * @return uint4 8 elementos FP16 permutados
 */
__device__ __forceinline__ uint4 moe_bf16_para_fp16_perm(const uint4 raw) {
    const float f0 = __uint_as_float(raw.x << 16);
    const float f1 = __uint_as_float(raw.x & 0xffff0000u);
    const float f2 = __uint_as_float(raw.y << 16);
    const float f3 = __uint_as_float(raw.y & 0xffff0000u);
    const float f4 = __uint_as_float(raw.z << 16);
    const float f5 = __uint_as_float(raw.z & 0xffff0000u);
    const float f6 = __uint_as_float(raw.w << 16);
    const float f7 = __uint_as_float(raw.w & 0xffff0000u);
    const f3moe::meio2 p0 = {(_Float16)f0, (_Float16)f4};
    const f3moe::meio2 p1 = {(_Float16)f1, (_Float16)f5};
    const f3moe::meio2 p2 = {(_Float16)f2, (_Float16)f6};
    const f3moe::meio2 p3 = {(_Float16)f3, (_Float16)f7};
    return make_uint4(__builtin_bit_cast(uint32_t, p0), __builtin_bit_cast(uint32_t, p1),
                      __builtin_bit_cast(uint32_t, p2), __builtin_bit_cast(uint32_t, p3));
}

/**
 * Acumula 8 produtos BF16 × BF16 de uma carga b128 na ordem exata de roteador_f3.h (δ = 0).
 *
 * @param v 8 pesos BF16
 * @param xb 8 ativações BF16
 * @param s acumulador FP32 atualizado
 * @return void
 */
__device__ __forceinline__ void moe_acumular_b128_m16(const uint4 v, const uint4 xb, float& s) {
    s = fmaf(__uint_as_float(v.x << 16), __uint_as_float(xb.x << 16), s);
    s = fmaf(__uint_as_float(v.x & 0xffff0000u), __uint_as_float(xb.x & 0xffff0000u), s);
    s = fmaf(__uint_as_float(v.y << 16), __uint_as_float(xb.y << 16), s);
    s = fmaf(__uint_as_float(v.y & 0xffff0000u), __uint_as_float(xb.y & 0xffff0000u), s);
    s = fmaf(__uint_as_float(v.z << 16), __uint_as_float(xb.z << 16), s);
    s = fmaf(__uint_as_float(v.z & 0xffff0000u), __uint_as_float(xb.z & 0xffff0000u), s);
    s = fmaf(__uint_as_float(v.w << 16), __uint_as_float(xb.w << 16), s);
    s = fmaf(__uint_as_float(v.w & 0xffff0000u), __uint_as_float(xb.w & 0xffff0000u), s);
}

/**
 * Carrega 16 bytes (uint4) de peso do roteador BF16 com dica non-temporal para não poluir o cache L2 (Onda 8A).
 *
 * @param p endereço alinhado a 16 B do peso
 * @return uint4 quatro palavras de 32 bits lidas com __builtin_nontemporal_load
 * @llmdoc Os 2,56 MiB/camada do roteador BF16 têm reuso zero entre as 48 camadas; leitura NT preserva as ativações no GL2.
 */
__device__ __forceinline__ uint4 moe_carregar_u4_nt(const uint4* p) {
    const auto v = __builtin_nontemporal_load(reinterpret_cast<const f3_gdn::v4i32*>(p));
    return make_uint4(uint32_t(v[0]), uint32_t(v[1]), uint32_t(v[2]), uint32_t(v[3]));
}

/**
 * Monta ListaTrabalhoMoE em paralelo (blockDim.x threads) a partir da TabelaSlots, ordenando maiores primeiro:
 * WMMA >=9 -> VALU 5..8 -> VALU 2..4 (incluindo especialista compartilhado) -> VALU 1.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param tab TabelaSlots já construída por f3moe::corpo_topk
 * @param lista destino ListaTrabalhoMoE
 * @param usar_wmma 1 habilita WMMA em n_tok >= 9; 0 força VALU puro
 * @return void
 * @llmdoc Despacha slots n_tok >= 2 (incluindo especialista compartilhado) antes dos n_tok == 1 para equilibrar ondas.
 */
template <int V>
__device__ __forceinline__ void preencher_lista_trabalho_moe_m16(const f3moe::TabelaSlots* __restrict__ tab,
                                                                 ListaTrabalhoMoE* __restrict__ lista,
                                                                 int usar_wmma) {
    __shared__ uint16_t s_grd[MOE_SLOTS_GRID_MAX];
    __shared__ uint16_t s_med[MOE_SLOTS_GRID_MAX];
    __shared__ uint16_t s_peq[MOE_SLOTS_GRID_MAX];
    __shared__ uint32_t cnt[3];

    // V == 1: mantém 4 faixas em gu e down para saturar os CTAs.
    // V >= 2: 2 faixas em gu e down (tipo = 4), cortando metade das recargas de h na LDS e partidas frias em B=4.
    constexpr uint32_t FAIXAS_PEQ = (V == 1) ? 4u : 2u;
    constexpr uint8_t TIPO_PEQ = (V == 1) ? 0u : 4u;

    if (threadIdx.x == 0u) {
        const uint32_t ns = tab->n_slots;
        uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
        // 1ª passada: >=9, 5..8 e 2..4 (coloca o especialista compartilhado e slots multi-token no t = 0).
        for (uint32_t s = 0u; s < ns; ++s) {
            const uint32_t n = tab->slot[s].n_tok;
            if (n >= 9u) s_grd[n0++] = uint16_t(s);
            else if (n >= 5u) s_med[n1++] = uint16_t(s);
            else if (n >= 2u) s_peq[n2++] = uint16_t(s);
        }
        // 2ª passada: n == 1 no fim da fila para equilibrar o término das ondas.
        for (uint32_t s = 0u; s < ns; ++s) {
            if (tab->slot[s].n_tok == 1u) s_peq[n2++] = uint16_t(s);
        }
        cnt[0] = n0;
        cnt[1] = n1;
        cnt[2] = n2;
        const uint32_t g_grd = usar_wmma ? uint32_t(f3moe::INTER / 64) : 8u;
        const uint32_t d_grd = usar_wmma ? uint32_t(f3moe::OCULTO / 128) : 8u;
        lista->n_gu = n0 * g_grd + n1 * 4u + n2 * FAIXAS_PEQ;
        lista->n_down = n0 * d_grd + n1 * 4u + n2 * FAIXAS_PEQ;
    }
    __syncthreads();

    const uint32_t tid = threadIdx.x;
    const uint32_t passo_t = blockDim.x;
    const uint32_t n0 = cnt[0], n1 = cnt[1], n2 = cnt[2];
    const uint32_t g_grd = usar_wmma ? uint32_t(f3moe::INTER / 64) : 8u;
    const uint32_t d_grd = usar_wmma ? uint32_t(f3moe::OCULTO / 128) : 8u;
    const uint8_t t_grd = usar_wmma ? 2u : 3u;

    const uint32_t gu0 = n0 * g_grd;
    const uint32_t gu1 = gu0 + n1 * 4u;
    const uint32_t gu_tot = gu1 + n2 * FAIXAS_PEQ;
    for (uint32_t i = tid; i < gu_tot; i += passo_t) {
        if (i < gu0) {
            lista->gu[i] = {s_grd[i / g_grd], t_grd, uint8_t(i % g_grd)};
        } else if (i < gu1) {
            const uint32_t k = i - gu0;
            lista->gu[i] = {s_med[k >> 2], 1u, uint8_t(k & 3u)};
        } else {
            const uint32_t k = i - gu1;
            lista->gu[i] = {s_peq[k / FAIXAS_PEQ], TIPO_PEQ, uint8_t(k % FAIXAS_PEQ)};
        }
    }

    const uint32_t dn0 = n0 * d_grd;
    const uint32_t dn1 = dn0 + n1 * 4u;
    const uint32_t dn_tot = dn1 + n2 * FAIXAS_PEQ;
    for (uint32_t i = tid; i < dn_tot; i += passo_t) {
        if (i < dn0) {
            lista->down[i] = {s_grd[i / d_grd], t_grd, uint8_t(i % d_grd)};
        } else if (i < dn1) {
            const uint32_t k = i - dn0;
            lista->down[i] = {s_med[k >> 2], 1u, uint8_t(k & 3u)};
        } else {
            const uint32_t k = i - dn1;
            lista->down[i] = {s_peq[k / FAIXAS_PEQ], TIPO_PEQ, uint8_t(k % FAIXAS_PEQ)};
        }
    }
}

/**
 * Funde roteador MoE BF16 + pré-conversão paralela x_fp16 + top-10 softmax + TabelaSlots + ListaTrabalhoMoE num único
 * lançamento via ticket do último bloco, sem LDS de logits_coh (δ = 0, Onda 8A D3).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param x ativação BF16 [4·V][OCULTO] (hc_mix)
 * @param router peso L<LL>.moe.router BF16 [N_EXPERTS][OCULTO]
 * @param shared_gate peso L<LL>.moe.shared_gate BF16 [OCULTO]
 * @param logits buffer intermediário F32 [4·V][LINHAS_ROUTER] (gravado de forma coerente no GL2)
 * @param ticket contador global zerado (resetado a 0 pelo último bloco antes de sair)
 * @param tab destino TabelaSlots unificada
 * @param lista destino ListaTrabalhoMoE compacta
 * @param ids_saida ids escolhidos I32 [4·V][TOPK]
 * @param pesos_saida pesos renormalizados F32 [4·V][TOPK]
 * @param x_fp16 destino FP16 permutado U4 [4·V][OCULTO/8] convertido em paralelo por todos os blocos antes do ticket
 * @param usar_wmma 1 habilita itens WMMA em slots n_tok >= 9; 0 força VALU puro
 * @return void
 * @llmdoc Grid (N_EXPERTS / 8 + 1) × 256 (65 blocos em Flash-Next, 33 em Qwen4): cada bloco calcula 8 experts (1 por
 *   wave32) com leitura non-temporal dos pesos BF16 e 0 B de LDS de logits (remove os 32,8 KiB de logits_coh[16][513]
 *   que limitavam a ocupação em B=4). Todos os blocos convertem uma fatia de x -> x_fp16 antes de f3s::ultimo_bloco, e
 *   o último bloco executa f3moe::corpo_topk<true> lendo logits direto do GL2 em registradores.
 */
template <int V>
__global__ void __launch_bounds__(256) moe_roteador_topk_fundido_lote_m16(const uint16_t* __restrict__ x,
                                                                          const uint16_t* __restrict__ router,
                                                                          const uint16_t* __restrict__ shared_gate,
                                                                          float* __restrict__ logits,
                                                                          unsigned int* __restrict__ ticket,
                                                                          f3moe::TabelaSlots* __restrict__ tab,
                                                                          ListaTrabalhoMoE* __restrict__ lista,
                                                                          int32_t* __restrict__ ids_saida,
                                                                          float* __restrict__ pesos_saida,
                                                                          uint4* __restrict__ x_fp16,
                                                                          int usar_wmma) {
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int H = f3moe::OCULTO;
    constexpr int KT = 256;
    constexpr int FATIAS = H / KT;
    constexpr int U4_KT = KT / 8;

    __shared__ bool ultimo;

    const int tid = int(threadIdx.x);
    const int onda = tid >> 5;
    const int lane = tid & 31;
    const int blk = int(blockIdx.x);
    const bool e_shared = (blk == f3moe::N_EXPERTS / 8);

    const int r0 = e_shared ? f3moe::N_EXPERTS : (blk * 8 + onda);
    const bool ativa = !e_shared || (onda == 0);

    if (ativa) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        const uint4* w_ptr = e_shared ? reinterpret_cast<const uint4*>(shared_gate)
                                      : reinterpret_cast<const uint4*>(router + size_t(r0) * H);
        const uint4* x_ptr[M];
#pragma unroll
        for (int m = 0; m < M; ++m) x_ptr[m] = reinterpret_cast<const uint4*>(x + size_t(m) * H) + lane;

        uint4 w_prox = moe_carregar_u4_nt(w_ptr + lane);
#pragma unroll 1
        for (int c = 0; c < FATIAS; ++c) {
            const uint4 wv = w_prox;
            if (c + 1 < FATIAS) w_prox = moe_carregar_u4_nt(w_ptr + (c + 1) * U4_KT + lane);
            const int desl_u4 = c * U4_KT;
#pragma unroll
            for (int m = 0; m < M; ++m) moe_acumular_b128_m16(wv, x_ptr[m][desl_u4], acc[m]);
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s0 = f3moe::somar_grupo<32>(acc[m]);
            if (lane == 0) {
                __hip_atomic_store(&logits[size_t(m) * f3moe::LINHAS_ROUTER + r0], s0,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    // Conversão BF16 -> FP16 permutado distribuída entre todos os CTAs antes da barreira global ultimo_bloco.
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    constexpr int TOTAL_X_U4 = M * (H / 8);
    const int stride_grid = int(gridDim.x) * 256;
    for (int idx = blk * 256 + tid; idx < TOTAL_X_U4; idx += stride_grid) {
        x_fp16[idx] = moe_bf16_para_fp16_perm(x_u4[idx]);
    }

    if (!f3s::ultimo_bloco(ticket, &ultimo)) return;

    f3moe::corpo_topk<true>(logits, M, tab, ids_saida, pesos_saida);
    __syncthreads();
    preencher_lista_trabalho_moe_m16<V>(tab, lista, usar_wmma);
}

/**
 * Carrega até 4 linhas de x_fp16 [M][OCULTO/8] já em FP16 permutado na LDS transposta L = 8 (zero bank conflict,
 * sem reconversão BF16->FP16 por slot).
 *
 * @param xs destino LDS [4][OCULTO/8]
 * @param x_fp16 ativação FP16 permutada U4 [M][OCULTO/8]
 * @param tok índices dos tokens do slot
 * @param n quantidade de tokens (1..4)
 * @return void
 */
__device__ __forceinline__ void moe_carregar_x_transposto_l8(uint4 (*xs)[f3moe::OCULTO / 8],
                                                             const uint4* __restrict__ x_fp16,
                                                             const uint8_t* tok,
                                                             int n) {
    constexpr int NB = f3moe::OCULTO / 8;
    for (int i = int(threadIdx.x); i < n * NB; i += 128) {
        const int j = i / NB;
        const int u = i - j * NB;
        xs[j][moe_posicao_lds<8>(uint32_t(u))] = x_fp16[size_t(tok[j]) * NB + u];
    }
}

/**
 * Carrega metade da linha K/2 (`OCULTO / 16` `uint4`) de até 8 tokens já em FP16 permutado na LDS transposta `L = 8`
 * (zero conflito de banco, cabendo nos mesmos 20 KiB / 16 KiB já reservados por `v4`).
 *
 * @param dst destino LDS `[8][OCULTO / 16]`
 * @param x_fp16 ativação FP16 permutada U4 `[M][OCULTO / 8]`
 * @param tok índices dos tokens do slot (a partir de `t0`)
 * @param n quantidade de tokens (`1..8`)
 * @param meia metade da dimensão K (`0` = primeira metade, `1` = segunda metade)
 * @return void
 * @llmdoc Preserva exatamente a correspondência `moe_grupo_lds<8>(q_loc, lado)` para `q_loc = 0 .. Geo::T/2 - 1` (`δ = 0`).
 */
__device__ __forceinline__ void moe_carregar_x_meia_transposto_l8(uint4 (*dst)[f3moe::OCULTO / 16],
                                                                  const uint4* __restrict__ x_fp16,
                                                                  const uint8_t* tok,
                                                                  int n,
                                                                  int meia) {
    constexpr int NB = f3moe::OCULTO / 8;
    constexpr int NB_MEIA = NB / 2;
    const int base_u = meia * NB_MEIA;
    for (int i = int(threadIdx.x); i < n * NB_MEIA; i += 128) {
        const int j = i / NB_MEIA;
        const int u = i - j * NB_MEIA;
        dst[j][moe_posicao_lds<8>(uint32_t(u))] = x_fp16[size_t(tok[j]) * NB + base_u + u];
    }
}

/**
 * Carrega fatia KT = 256 (NB_KT = 32 uint4) de até 16 tokens já em FP16 permutado natural na LDS (WMMA 16×16×16).
 *
 * @param dst destino LDS [16][32]
 * @param x_fp16 ativação FP16 permutada U4 [M][OCULTO/8]
 * @param tok índices dos tokens do slot
 * @param n quantidade de tokens válidos (<= 16)
 * @param step índice da fatia de 256 elementos (0..9)
 * @return void
 */
__device__ __forceinline__ void moe_carregar_x_fatia256_wmma(uint4 (*dst)[32],
                                                             const uint4* __restrict__ x_fp16,
                                                             const uint8_t* tok,
                                                             int n,
                                                             int step) {
    constexpr int NB = f3moe::OCULTO / 8;
    const int desl_u4 = step * 32;
    for (int i = int(threadIdx.x); i < 16 * 32; i += 128) {
        const int j = i >> 5;
        const int u = i & 31;
        dst[j][u] = (j < n) ? x_fp16[size_t(tok[j]) * NB + desl_u4 + u] : make_uint4(0, 0, 0, 0);
    }
}

/**
 * Kernel unificado MoE gate+up W4A16 híbrido (Frente D): VALU anel <=4 + VALU streaming 5..8 + WMMA >=9 com x_fp16
 * pré-convertido 1× no roteador/topk (elimina reconversão BF16->FP16 em todos os ramos preservando a LDS no port lgkm).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam DELTA_E8M0 verdadeiro quando `b.gate_s` e `b.up_s` apontam para bancos comprimidos Delta-E8M0
 * @param b banco de experts MXFP4 (leiaute ladrilho)
 * @param tab TabelaSlots unificada dos M = 4·V tokens
 * @param lista ListaTrabalhoMoE ordenada maiores primeiro
 * @param x_fp16 ativação FP16 permutada U4 [4·V][OCULTO/8] (pré-convertida 1× no roteador/topk)
 * @param h saída FP16 [n_compactos][640] permutada
 * @return void
 * @llmdoc Grid (120) × 128, 20 KiB LDS em union. Consome itens em passo determinístico gridDim.x preservando localidade
 *   de cache GL2 entre faixas adjacentes do mesmo especialista (δ = 0).
 */
template <int V, bool DELTA_E8M0 = false>
__global__ void __launch_bounds__(128) moe_gate_up_hibrido_lote_m16(f3moe::BancoExperts b,
                                                                    const f3moe::TabelaSlots* __restrict__ tab,
                                                                    const ListaTrabalhoMoE* __restrict__ lista,
                                                                    const uint4* __restrict__ x_fp16,
                                                                    _Float16* __restrict__ h) {
    using Geo = f3moe::Geometria<f3moe::OCULTO, f3moe::INTER, 8>;  // L = 8, T = 10, W = 4, N_LAD = 160
    constexpr int NB = f3moe::OCULTO / 8;  // 320

    static_assert(Geo::T % 2 == 0, "Geo::T deve ser par para meia-linha K/2 em VALU 5..8");
    __shared__ __attribute__((aligned(16))) union {
        uint4 v4[4][NB];            // 20.480 B / 16.384 B (VALU n <= 4 inteiro transposto L = 8)
        uint4 v8_meia[8][NB / 2];   // 20.480 B / 16.384 B (VALU 5..8 meia-linha K/2 transposta L = 8, 0 B extras)
        uint4 wm[2][16][32];        // 16.384 B (WMMA n >= 9 streaming KT = 256 buffer duplo em V >= 3)
    } lds;

    static_assert((f3moe::BYTES_ESCALA % 256) == 0, "BYTES_ESCALA deve ser múltiplo de 256 para Delta-E8M0");
    constexpr uint32_t NUM_SB_MOE = (uint32_t(f3moe::N_EXPERTS + 1) * uint32_t(f3moe::BYTES_ESCALA)) / 256u;

    const int onda = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int lado = lane & 7;
    const int sub = lane >> 3;
    const uint32_t total = lista->n_gu;

#pragma unroll 1
    for (uint32_t idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const ItemTrabalhoMoE item = lista->gu[idx];
        const f3moe::Slot* sl = &tab->slot[item.slot];
        const int expert = sl->expert;
        const uint32_t base = sl->base;
        const int n_total = int(sl->n_tok);
        const uint8_t* gw = b.gate_w + size_t(expert) * f3moe::BYTES_PESO;
        const uint8_t* uw = b.up_w + size_t(expert) * f3moe::BYTES_PESO;
        const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(expert) * uint32_t(f3moe::BYTES_ESCALA));
        const uint32_t exp_w32_s = __builtin_amdgcn_readfirstlane(uint32_t(expert) * uint32_t(f3moe::BYTES_ESCALA / 32));
        const uint8_t* gs = DELTA_E8M0 ? nullptr : (b.gate_s + exp_off_s);
        const uint8_t* us = DELTA_E8M0 ? nullptr : (b.up_s + exp_off_s);
        auto ler_gs_arb = [&](uint32_t rel) __attribute__((always_inline)) -> uint32_t {
            if constexpr (DELTA_E8M0) return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE>(b.gate_s, exp_off_s + rel);
            else return f3moe::carregar_escala<false>(gs + rel);
        };
        auto ler_us_arb = [&](uint32_t rel) __attribute__((always_inline)) -> uint32_t {
            if constexpr (DELTA_E8M0) return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE>(b.up_s, exp_off_s + rel);
            else return f3moe::carregar_escala<false>(us + rel);
        };

        if (V == 1 || item.tipo == 0u || item.tipo == 4u) {
            // VALU anel (n <= 4): tipo 0 = 4 faixas, tipo 4 = 2 faixas (cópia direta x_fp16 -> lds.v4, zero BF16->FP16).
            constexpr int LAD_TOT_ONDA = Geo::N_LAD / f3moe::ONDAS;
            const int lad_por_onda = (item.tipo == 4u) ? (LAD_TOT_ONDA / 2) : (LAD_TOT_ONDA / 4);
            moe_carregar_x_transposto_l8(lds.v4, x_fp16, sl->tok, n_total);
            __syncthreads();

            const int lad_base = int(item.faixa) * lad_por_onda;
            constexpr uint32_t PASSO_W_IT = uint32_t(f3moe::ONDAS * Geo::T) * 512u;
            constexpr uint32_t PASSO_S_IT = uint32_t(f3moe::ONDAS * Geo::T) * 32u;
            const uint32_t lad_ini = uint32_t(lad_base * f3moe::ONDAS + onda);
            uint32_t off_w = lad_ini * (uint32_t(Geo::T) * 512u) + uint32_t(lane) * 16u;
            uint32_t off_s = DELTA_E8M0 ? 0u : (lad_ini * (uint32_t(Geo::T) * 32u) + uint32_t(lane));

            uint4 v[Geo::T];
            uint32_t e[Geo::T];
            int ln = (lad_base * f3moe::ONDAS + onda) * Geo::W + sub;
#pragma unroll
            for (int q = 0; q < Geo::T; ++q) {
                v[q] = f3moe::carregar_peso(gw + off_w + uint32_t(q) * 512u);
                if constexpr (!DELTA_E8M0) e[q] = f3moe::carregar_escala<false>(gs + off_s + uint32_t(q) * 32u);
            }
            if constexpr (DELTA_E8M0) {
                mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                    b.gate_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w >> 9), (off_w >> 4) & 31u, e);
            }
#pragma unroll 1
            for (int it = 0; it < lad_por_onda; ++it) {
                const bool ha_prox = (it + 1 < lad_por_onda);
                const uint32_t off_w_prox = off_w + PASSO_W_IT;
                const uint32_t off_s_prox = DELTA_E8M0 ? 0u : (off_s + PASSO_S_IT);
                float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_u{};
                if constexpr (DELTA_E8M0) {
                    pf_u = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                        b.up_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w >> 9));
                }
                // Cadeia gate: enquanto consome v[q], já dispara up do mesmo ladrilho no mesmo v[q] (SMEM pf_u em voo).
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    uint32_t pp[16];
                    f3moe::desquantizar_grupo(v[q], pp);
                    const float fg = f3moe::escala_grupo(e[q]);
                    v[q] = f3moe::carregar_peso(uw + off_w + uint32_t(q) * 512u);
                    if constexpr (!DELTA_E8M0) e[q] = f3moe::carregar_escala<false>(us + off_s + uint32_t(q) * 32u);
                    const int desl_lds = moe_grupo_lds<8>(q, lado);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < n_total) ag[j] = fmaf(moe_produto_grupo_passo<8>(pp, &lds.v4[j][desl_lds]), fg, ag[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                // Decodifica pf_u já retornado do K$ e dispara pf_g_prox em voo durante toda a cadeia up + epílogo.
                mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_g_prox{};
                if constexpr (DELTA_E8M0) {
                    pf_u.decodificar_todos(
                        b.up_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w >> 9), (off_w >> 4) & 31u, e);
                    if (ha_prox) {
                        pf_g_prox = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                            b.gate_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w_prox >> 9));
                    }
                }
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    uint32_t pp[16];
                    f3moe::desquantizar_grupo(v[q], pp);
                    const float fu = f3moe::escala_grupo(e[q]);
                    if (ha_prox) {
                        v[q] = f3moe::carregar_peso(gw + off_w_prox + uint32_t(q) * 512u);
                        if constexpr (!DELTA_E8M0) e[q] = f3moe::carregar_escala<false>(gs + off_s_prox + uint32_t(q) * 32u);
                    }
                    const int desl_lds = moe_grupo_lds<8>(q, lado);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < n_total) au[j] = fmaf(moe_produto_grupo_passo<8>(pp, &lds.v4[j][desl_lds]), fu, au[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                const int pos_perm = f3moe::posicao_permutada(ln);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < n_total) {
                        const float vgt = f3moe::somar_grupo<8>(ag[j]);
                        const float vut = f3moe::somar_grupo<8>(au[j]);
                        if (lado == 0) {
                            const float silu = vgt / (1.0f + expf(-vgt));
                            h[size_t(base + j) * f3moe::INTER + pos_perm] = (_Float16)(silu * vut);
                        }
                    }
                }
                if constexpr (DELTA_E8M0) {
                    if (ha_prox) {
                        pf_g_prox.decodificar_todos(
                            b.gate_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w_prox >> 9), (off_w >> 4) & 31u, e);
                    }
                }
                off_w = off_w_prox;
                if constexpr (!DELTA_E8M0) off_s = off_s_prox;
                ln += f3moe::ONDAS * Geo::W;
            }
            __syncthreads();
        } else if constexpr (V > 1) {
            if (V == 2 || item.tipo == 1u || item.tipo == 3u) {
                // VALU anel K/2 (5..8 tokens, ou metades de 8 em modo δ = 0 puro): 2 meias-linhas na LDS de 20/16 KiB
                // com T/2 cargas de peso em voo simultâneo e PrefetchOnda32DeltaE8M0 assíncrono em SMEM (δ = 0).
                constexpr int TH = Geo::T / 2;
                constexpr int LAD_POR_ONDA = (Geo::N_LAD / f3moe::ONDAS) / 4;
                const int metade = (item.tipo == 3u) ? int(item.faixa >> 2) : 0;
                const int subfaixa = int(item.faixa & 3u);
                const int t0 = metade * 8;
                const int n = min(8, n_total - t0);
                if (n <= 0) continue;
                const int lad_base = subfaixa * LAD_POR_ONDA;
                constexpr uint32_t PASSO_W_IT = uint32_t(f3moe::ONDAS * Geo::T) * 512u;
                constexpr uint32_t PASSO_S_IT = uint32_t(f3moe::ONDAS * Geo::T) * 32u;
                constexpr uint32_t PASSO_W32_IT = uint32_t(f3moe::ONDAS * Geo::T);
                const uint32_t lad_ini = uint32_t(lad_base * f3moe::ONDAS + onda);
                uint32_t off_w = lad_ini * (uint32_t(Geo::T) * 512u) + uint32_t(lane) * 16u;
                uint32_t off_s = DELTA_E8M0 ? 0u : (lad_ini * (uint32_t(Geo::T) * 32u) + uint32_t(lane));
                uint32_t w32_s = __builtin_amdgcn_readfirstlane((exp_off_s >> 5) + lad_ini * uint32_t(Geo::T));
                int ln = (lad_base * f3moe::ONDAS + onda) * Geo::W + sub;

#pragma unroll 1
                for (int it = 0; it < LAD_POR_ONDA; ++it) {
                    float ag[8], au[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) ag[j] = au[j] = 0.0f;

#pragma unroll 1
                    for (int meia = 0; meia < 2; ++meia) {
                        const uint32_t off_w_m = off_w + uint32_t(meia * TH) * 512u;
                        const uint32_t off_s_m = DELTA_E8M0 ? 0u : (off_s + uint32_t(meia * TH) * 32u);
                        const uint32_t w32_m = w32_s + uint32_t(meia * TH);

                        moe_carregar_x_meia_transposto_l8(lds.v8_meia, x_fp16, sl->tok + t0, n, meia);
                        __syncthreads();

                        uint4 vm[TH];
                        uint32_t em[TH];
#pragma unroll
                        for (int q = 0; q < TH; ++q) {
                            vm[q] = f3moe::carregar_peso(gw + off_w_m + uint32_t(q) * 512u);
                            if constexpr (!DELTA_E8M0) em[q] = f3moe::carregar_escala<false>(gs + off_s_m + uint32_t(q) * 32u);
                        }
                        if constexpr (DELTA_E8M0) {
                            mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, TH>(
                                b.gate_s, w32_m, uint32_t(lane), em);
                        }
                        mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, TH> pf_u_m{};
                        if constexpr (DELTA_E8M0) {
                            pf_u_m = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, TH>(b.up_s, w32_m);
                        }
#pragma unroll
                        for (int q = 0; q < TH; ++q) {
                            uint32_t pp[16];
                            f3moe::desquantizar_grupo(vm[q], pp);
                            const float fg = f3moe::escala_grupo(em[q]);
                            vm[q] = f3moe::carregar_peso(uw + off_w_m + uint32_t(q) * 512u);
                            if constexpr (!DELTA_E8M0) em[q] = f3moe::carregar_escala<false>(us + off_s_m + uint32_t(q) * 32u);
                            const int desl_lds = moe_grupo_lds<8>(q, lado);
#pragma unroll 4
                            for (int j = 0; j < 8; ++j)
                                if (j < n) ag[j] = fmaf(moe_produto_grupo_passo<8>(pp, &lds.v8_meia[j][desl_lds]), fg, ag[j]);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        if constexpr (DELTA_E8M0) {
                            pf_u_m.decodificar_todos(b.up_s, w32_m, uint32_t(lane), em);
                        }
#pragma unroll
                        for (int q = 0; q < TH; ++q) {
                            uint32_t pp[16];
                            f3moe::desquantizar_grupo(vm[q], pp);
                            const float fu = f3moe::escala_grupo(em[q]);
                            const int desl_lds = moe_grupo_lds<8>(q, lado);
#pragma unroll 4
                            for (int j = 0; j < 8; ++j)
                                if (j < n) au[j] = fmaf(moe_produto_grupo_passo<8>(pp, &lds.v8_meia[j][desl_lds]), fu, au[j]);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        __syncthreads();
                    }

                    const int pos_perm = f3moe::posicao_permutada(ln);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < n) {
                            const float vgt = f3moe::somar_grupo<8>(ag[j]);
                            const float vut = f3moe::somar_grupo<8>(au[j]);
                            if (lado == 0) {
                                const float silu = vgt / (1.0f + expf(-vgt));
                                h[size_t(base + t0 + j) * f3moe::INTER + pos_perm] = (_Float16)(silu * vut);
                            }
                        }
                    }
                    off_w += PASSO_W_IT;
                    if constexpr (!DELTA_E8M0) off_s += PASSO_S_IT;
                    w32_s += PASSO_W32_IT;
                    ln += f3moe::ONDAS * Geo::W;
                }
            } else if constexpr (V > 2) {
                // WMMA 16×16×16 FP16→FP32 (n >= 9, 10 blocos paralelos × 64 linhas, KT = 256 em buffer duplo 16 KiB).
                constexpr int KT = 256;
                constexpr int GC = KT / 32;            // 8
                constexpr int PASSOS_K = f3moe::OCULTO / KT;  // 10
                const int rb = int(item.faixa);
                const int r0 = rb * 64 + onda * 16;
                const int ln = r0 + (lane & 15);
                const int linha_esc = r0 + (((lane & 15) + (lane >> 4)) & 15);
                const uint32_t base_w = uint32_t(ln / Geo::W) * (uint32_t(Geo::T) * 512u) +
                                        uint32_t((ln % Geo::W) * Geo::L) * 16u;
                const uint32_t base_s = uint32_t(linha_esc / Geo::W) * (uint32_t(Geo::T) * 32u) +
                                        uint32_t((linha_esc % Geo::W) * Geo::L);

                f3moe::real8 cg = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f3moe::real8 cu = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                moe_carregar_x_fatia256_wmma(lds.wm[0], x_fp16, sl->tok, n_total, 0);
                __syncthreads();

#pragma unroll 1
                for (int step = 0; step < PASSOS_K; ++step) {
                    const uint32_t step_w = base_w + uint32_t(step) * 512u;
                    const uint32_t step_s = base_s + uint32_t(step) * 32u;
                    if (step + 1 < PASSOS_K) moe_carregar_x_fatia256_wmma(lds.wm[(step + 1) & 1], x_fp16, sl->tok, n_total, step + 1);
                    const uint4 (*xs)[32] = lds.wm[step & 1];
                    uint4 vg_p = f3moe::carregar_peso<false>(gw + step_w);
                    uint32_t eg_p = ler_gs_arb(step_s);
                    uint4 vu_p = f3moe::carregar_peso<false>(uw + step_w);
                    uint32_t eu_p = ler_us_arb(step_s);
#pragma unroll 1
                    for (int q = 0; q < GC; ++q) {
                        const uint4 vg = vg_p, vu = vu_p;
                        const uint32_t eg = eg_p, eu = eu_p;
                        if (q + 1 < GC) {
                            const uint32_t qp = uint32_t(q + 1);
                            vg_p = f3moe::carregar_peso<false>(gw + step_w + qp * 16u);
                            eg_p = ler_gs_arb(step_s + qp);
                            vu_p = f3moe::carregar_peso<false>(uw + step_w + qp * 16u);
                            eu_p = ler_us_arb(step_s + qp);
                        }
                        {
                            uint32_t pp[16];
                            f3moe::desquantizar_grupo(vg, pp);
                            float e8[8];
                            f3moe::escalas_acumulador(f3moe::escala_grupo(eg), e8);
                            f3moe::grupo_wmma(pp, &xs[lane & 15][q * 4], e8, cg);
                        }
                        {
                            uint32_t pp[16];
                            f3moe::desquantizar_grupo(vu, pp);
                            float e8[8];
                            f3moe::escalas_acumulador(f3moe::escala_grupo(eu), e8);
                            f3moe::grupo_wmma(pp, &xs[lane & 15][q * 4], e8, cu);
                        }
                    }
                    __syncthreads();
                }

                const int j = lane & 15;
                if (j < n_total) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int r = r0 + 2 * k + (lane >> 4);
                        const float g = cg[k], u = cu[k];
                        h[size_t(base + j) * f3moe::INTER + f3moe::posicao_permutada(r)] = (_Float16)(g / (1.0f + expf(-g)) * u);
                    }
                }
            }
        }
    }
}

/**
 * Armazenamento LDS especializado do MoE down híbrido: em V = 1 (M = 4) reserva apenas 4 linhas (5 KiB / 4 KiB) em vez
 * dos 20 KiB / 16 KiB exigidos pelo ramo WMMA de V >= 2.
 *
 * @tparam V_LOTE número de vagas do conjunto (1..4)
 * @tparam NB_LOTE vetores uint4 por linha de ativação intermediária (INTER / 8)
 * @llmdoc Evita que V = 1 pague o teto de ocupação da LDS de 16 linhas WMMA, inalcançável com M = 4 tokens.
 */
template <int V_LOTE, int NB_LOTE>
struct LdsMoeDownM16 {
    union {
        uint4 v8[8][NB_LOTE];    // 10.240 B / 8.192 B (VALU n <= 4 e 5..8 transposto L = 4)
        uint4 wm[16][NB_LOTE];   // 20.480 B / 16.384 B (WMMA n >= 9 inteiro natural)
    };
};

/** Especialização de LDS do MoE down para V = 1 (n_tok <= 4 sempre). */
template <int NB_LOTE>
struct LdsMoeDownM16<1, NB_LOTE> {
    uint4 v8[4][NB_LOTE];        // 5.120 B (Flash-Next) / 4.096 B (Qwen4)
};

/** Especialização de LDS do MoE down para V = 2 (n_tok <= 8 sempre: ramo WMMA >= 9 é matematicamente inalcançável). */
template <int NB_LOTE>
struct LdsMoeDownM16<2, NB_LOTE> {
    uint4 v8[8][NB_LOTE];        // 10.240 B (Flash-Next) / 8.192 B (Qwen4)
};

/**
 * Kernel unificado MoE down W4A16 híbrido (Frente D): VALU anel <=8 + WMMA >=9 (especializado em V = 1..2 sem ramos mortos).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param b banco de experts MXFP4 (leiaute ladrilho)
 * @param tab TabelaSlots unificada dos M = 4·V tokens
 * @param lista ListaTrabalhoMoE ordenada maiores primeiro
 * @param h entrada FP16 [n_compactos][640] permutada
 * @param y_slot saída F32 [n_compactos][2560] (consumida direto do L2 por hc_combinar_normar_pos_moe_lote_m16)
 * @return void
 * @llmdoc Grid (200 em V=1..2, 120 em V>=3) × 128. Em V <= 2 omite o ramo WMMA inalcançável (n >= 9), dobrando a
 *   ocupação de V = 2 (de 6 para >= 10–12 ondas/SIMD) com 100% δ = 0.
 */
template <int V, bool DELTA_E8M0 = false>
__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(6)))
moe_down_hibrido_lote_m16(f3moe::BancoExperts b,
                                                                 const f3moe::TabelaSlots* __restrict__ tab,
                                                                 const ListaTrabalhoMoE* __restrict__ lista,
                                                                 const _Float16* __restrict__ h,
                                                                 float* __restrict__ y_slot) {
    using Geo = f3moe::Geometria<f3moe::INTER, f3moe::OCULTO, 4>;  // L = 4, T = 5, W = 8, N_LAD = 320
    constexpr int NB = f3moe::INTER / 8;  // 80 (Flash-Next) ou 64 (Qwen4)

    __shared__ __attribute__((aligned(16))) LdsMoeDownM16<V, NB> lds;

    static_assert((f3moe::BYTES_ESCALA % 256) == 0, "BYTES_ESCALA deve ser múltiplo de 256 para Delta-E8M0");
    constexpr uint32_t NUM_SB_MOE = (uint32_t(f3moe::N_EXPERTS + 1) * uint32_t(f3moe::BYTES_ESCALA)) / 256u;

    const int onda = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int lado = lane & 3;
    const int sub = lane >> 2;
    const uint32_t total = lista->n_down;

#pragma unroll 1
    for (uint32_t idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const ItemTrabalhoMoE item = lista->down[idx];
        const f3moe::Slot* sl = &tab->slot[item.slot];
        const int expert = sl->expert;
        const uint32_t base = sl->base;
        const int n_total = int(sl->n_tok);
        const uint8_t* dw = b.down_w + size_t(expert) * f3moe::BYTES_PESO;
        const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(expert) * uint32_t(f3moe::BYTES_ESCALA));
        const uint32_t exp_w32_s = __builtin_amdgcn_readfirstlane(uint32_t(expert) * uint32_t(f3moe::BYTES_ESCALA / 32));
        const uint8_t* dsc = DELTA_E8M0 ? nullptr : (b.down_s + exp_off_s);
        auto ler_ds_arb = [&](uint32_t rel) __attribute__((always_inline)) -> uint32_t {
            if constexpr (DELTA_E8M0) return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE>(b.down_s, exp_off_s + rel);
            else return f3moe::carregar_escala<false>(dsc + rel);
        };

        if (V == 1 || item.tipo == 0u || item.tipo == 4u) {
            // VALU anel (n <= 4): tipo 0 = 4 faixas, tipo 4 = 2 faixas (mesmo laço único com offsets de 32 bits).
            constexpr int LAD_TOT_ONDA = Geo::N_LAD / f3moe::ONDAS;
            const int lad_por_onda = (item.tipo == 4u) ? (LAD_TOT_ONDA / 2) : (LAD_TOT_ONDA / 4);
            const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base) * f3moe::INTER);
            for (int k = int(threadIdx.x); k < n_total * NB; k += 128)
                lds.v8[k / NB][moe_posicao_lds<4>(uint32_t(k % NB))] = hm[k];
            __syncthreads();

            float cf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) cf[j] = (j < n_total) ? sl->coef[j] : 0.0f;

            const int lad_base = int(item.faixa) * lad_por_onda;
            constexpr uint32_t PASSO_W_IT = uint32_t(f3moe::ONDAS * Geo::T) * 512u;
            constexpr uint32_t PASSO_S_IT = uint32_t(f3moe::ONDAS * Geo::T) * 32u;
            const uint32_t lad_ini = uint32_t(lad_base * f3moe::ONDAS + onda);
            uint32_t off_w = lad_ini * (uint32_t(Geo::T) * 512u) + uint32_t(lane) * 16u;
            uint32_t off_s = lad_ini * (uint32_t(Geo::T) * 32u) + uint32_t(lane);

            uint4 vd[Geo::T];
            uint32_t ed[Geo::T];
            int ln = (lad_base * f3moe::ONDAS + onda) * Geo::W + sub;
#pragma unroll
            for (int q = 0; q < Geo::T; ++q) {
                vd[q] = f3moe::carregar_peso(dw + off_w + uint32_t(q) * 512u);
                if constexpr (!DELTA_E8M0) ed[q] = f3moe::carregar_escala<false>(dsc + off_s + uint32_t(q) * 32u);
            }
            if constexpr (DELTA_E8M0) {
                mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                    b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
            }
#pragma unroll 1
            for (int it = 0; it < lad_por_onda; ++it) {
                const bool ha_prox = (it + 1 < lad_por_onda);
                off_w += PASSO_W_IT;
                off_s += PASSO_S_IT;
                float ad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_d_prox{};
                if constexpr (DELTA_E8M0) {
                    if (ha_prox) {
                        pf_d_prox = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                            b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5));
                    }
                }
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    uint32_t pd[16];
                    f3moe::desquantizar_grupo(vd[q], pd);
                    const float fd = f3moe::escala_grupo(ed[q]);
                    if (ha_prox) {
                        vd[q] = f3moe::carregar_peso(dw + off_w + uint32_t(q) * 512u);
                        if constexpr (!DELTA_E8M0) ed[q] = f3moe::carregar_escala<false>(dsc + off_s + uint32_t(q) * 32u);
                    }
                    const int desl_lds = moe_grupo_lds<4>(q, lado);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < n_total) ad[j] = fmaf(moe_produto_grupo_passo<4>(pd, &lds.v8[j][desl_lds]), fd, ad[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < n_total) {
                        const float val = f3moe::somar_grupo<4>(ad[j]);
                        if (lado == 0) y_slot[size_t(base + j) * f3moe::OCULTO + ln] = cf[j] * val;
                    }
                }
                if constexpr (DELTA_E8M0) {
                    if (ha_prox) {
                        pf_d_prox.decodificar_todos(
                            b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
                    }
                }
                ln += f3moe::ONDAS * Geo::W;
            }
            __syncthreads();
        } else if constexpr (V > 1) {
            if (V == 2 || item.tipo == 1u || item.tipo == 3u) {
                // VALU anel (5..8 tokens, ou metades de 8 em modo δ = 0 puro): h inteiro na LDS + pré-carga it + 1.
                constexpr int LAD_POR_ONDA = (Geo::N_LAD / f3moe::ONDAS) / 4;
                const int metade = (item.tipo == 3u) ? int(item.faixa >> 2) : 0;
                const int subfaixa = int(item.faixa & 3u);
                const int t0 = metade * 8;
                const int n = min(8, n_total - t0);
                if (n <= 0) continue;

                const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base + t0) * f3moe::INTER);
                for (int k = int(threadIdx.x); k < n * NB; k += 128)
                    lds.v8[k / NB][moe_posicao_lds<4>(uint32_t(k % NB))] = hm[k];
                __syncthreads();

                const int lad_base = subfaixa * LAD_POR_ONDA;
                constexpr uint32_t PASSO_S_IT = uint32_t(f3moe::ONDAS * Geo::T) * 32u;
                const uint32_t lad_ini = uint32_t(lad_base * f3moe::ONDAS + onda);
                uint32_t off_s = lad_ini * (uint32_t(Geo::T) * 32u) + uint32_t(lane);
                uint4 vd[Geo::T];
                uint32_t ed[Geo::T];
                int ln = (lad_base * f3moe::ONDAS + onda) * Geo::W + sub;
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    vd[q] = f3moe::carregar_peso(dw + (off_s << 4) + uint32_t(q) * 512u);
                    if constexpr (!DELTA_E8M0) ed[q] = f3moe::carregar_escala<false>(dsc + off_s + uint32_t(q) * 32u);
                }
                if constexpr (DELTA_E8M0) {
                    mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                        b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
                }
#pragma unroll 1
                for (int it = 0; it < LAD_POR_ONDA; ++it) {
                    const bool ha_prox = (it + 1 < LAD_POR_ONDA);
                    off_s += PASSO_S_IT;
                    float ad[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) ad[j] = 0.0f;
                    mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_d58_prox{};
                    if constexpr (DELTA_E8M0) {
                        if (ha_prox) {
                            pf_d58_prox = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                                b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5));
                        }
                    }
#pragma unroll
                    for (int q = 0; q < Geo::T; ++q) {
                        uint32_t pd[16];
                        f3moe::desquantizar_grupo(vd[q], pd);
                        const float fd = f3moe::escala_grupo(ed[q]);
                        if (ha_prox) {
                            vd[q] = f3moe::carregar_peso(dw + (off_s << 4) + uint32_t(q) * 512u);
                            if constexpr (!DELTA_E8M0) ed[q] = f3moe::carregar_escala<false>(dsc + off_s + uint32_t(q) * 32u);
                        }
                        const int desl_lds = moe_grupo_lds<4>(q, lado);
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            if (j < n) ad[j] = fmaf(moe_produto_grupo_passo<4>(pd, &lds.v8[j][desl_lds]), fd, ad[j]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < n) {
                            const float val = f3moe::somar_grupo<4>(ad[j]);
                            if (lado == 0) y_slot[size_t(base + t0 + j) * f3moe::OCULTO + ln] = sl->coef[t0 + j] * val;
                        }
                    }
                    if constexpr (DELTA_E8M0) {
                        if (ha_prox) {
                            pf_d58_prox.decodificar_todos(
                                b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
                        }
                    }
                    ln += f3moe::ONDAS * Geo::W;
                }
                __syncthreads();
            } else if constexpr (V > 2) {
                // WMMA 16×16×16 FP16→FP32 (n >= 9): h inteiro em 20 KiB LDS, 20 blocos × 128 linhas (2 sub-blocos de 64).
                const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base) * f3moe::INTER);
                for (int k = int(threadIdx.x); k < 16 * NB; k += 128) {
                    const int j = k / NB;
                    const int u = k - j * NB;
                    lds.wm[j][u] = (j < n_total) ? hm[k] : make_uint4(0, 0, 0, 0);
                }
                __syncthreads();

                const int j_tok = lane & 15;
                const float cf = (j_tok < n_total) ? sl->coef[j_tok] : 0.0f;
                const uint4* x_tok = lds.wm[j_tok];

#pragma unroll 1
                for (int sub64 = 0; sub64 < 2; ++sub64) {
                    const int rb = int(item.faixa) * 2 + sub64;
                    const int r0 = rb * 64 + onda * 16;
                    const int ln = r0 + (lane & 15);
                    const int linha_esc = r0 + (((lane & 15) + (lane >> 4)) & 15);
                    const uint32_t base_w = uint32_t(ln / Geo::W) * (uint32_t(Geo::T) * 512u) +
                                            uint32_t((ln % Geo::W) * Geo::L) * 16u;
                    const uint32_t base_s = uint32_t(linha_esc / Geo::W) * (uint32_t(Geo::T) * 32u) +
                                            uint32_t((linha_esc % Geo::W) * Geo::L);
                    f3moe::real8 cd = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

                    uint4 vd_p = f3moe::carregar_peso<false>(dw + base_w);
                    uint32_t ed_p = ler_ds_arb(base_s);
#pragma unroll 1
                    for (int g = 0; g < Geo::G; ++g) {
                        const uint4 vd = vd_p;
                        const uint32_t ed = ed_p;
                        if (g + 1 < Geo::G) {
                            const uint32_t gp = uint32_t(g + 1);
                            vd_p = f3moe::carregar_peso<false>(dw + base_w + (gp >> 2) * 512u + (gp & 3u) * 16u);
                            ed_p = ler_ds_arb(base_s + (gp >> 2) * 32u + (gp & 3u));
                        }
                        uint32_t pd[16];
                        f3moe::desquantizar_grupo(vd, pd);
                        float e8[8];
                        f3moe::escalas_acumulador(f3moe::escala_grupo(ed), e8);
                        __builtin_amdgcn_sched_barrier(0);
                        f3moe::grupo_wmma(pd, x_tok + g * 4, e8, cd);
                    }
                    if (j_tok < n_total) {
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                            y_slot[size_t(base + j_tok) * f3moe::OCULTO + r0 + 2 * k + (lane >> 4)] = cf * cd[k];
                    }
                }
                __syncthreads();
            }
        }
    }
}

}  // namespace megakernel::lote_real_m16
