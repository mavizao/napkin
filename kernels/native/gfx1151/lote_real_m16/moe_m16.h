/**
 * Kernels dedicados do MoE W4A16 (MXFP4) híbrido para o lote M = 4·V (VALU anel <=8 + WMMA >=9).
 *
 * Responsabilidades:
 * - executar o roteador BF16 + top-10 + TabelaSlots + CustosMoE num único lançamento fundido
 *   (`moe_roteador_topk_fundido_lote_m16<V>`) em `(N_EXPERTS / 8 + 1) × 256` threads (8 experts/CTA, cargas NT de
 *   `W_gate` preservando o GL2, conversão `x_fp16` paralela antes do ticket `ultimo_bloco` e 0 B de LDS `logits_coh`,
 *   em VALU FP32 δ = 0);
 * - dividir o gate+up e o down em fatias de mesmo custo, uma por grupo de trabalho da grade (`moe_percorrer_fatia`);
 * - executar gate+up W4A16 num único kernel híbrido (20 KiB LDS em union):
 *     * n <= 4: anel v[10] (gate -> up -> próximo ladrilho) + leiaute LDS transposto L = 8 sem conflito de banco;
 *     * n >= 5: anel em 2 meias-linhas K/2 na LDS transposta L = 8 (20 KiB / 16 KiB) com T/2 cargas em paralelo e SMEM
 *       assíncrono, 8 tokens por vez;
 *     * n >= 9 com MOE_WMMA<V>: WMMA 16×16×16 FP16→FP32 com streaming KT = 256 em buffer duplo (16 KiB LDS);
 * - executar down W4A16 num único kernel híbrido (5/4 KiB LDS em V = 1, 10/8 KiB no VALU, 20 KiB com MOE_WMMA<V>):
 *     * anel vd[5] com pré-carga it + 1 + leiaute LDS transposto L = 4 sem conflito de banco, até 8 tokens por vez;
 *     * n >= 9 com MOE_WMMA<V>: WMMA 16×16×16 FP16→FP32 com h inteiro na LDS;
 * - no Qwen4 (MOE_FUNDIDO), executar gate+up e down num lançamento só (`moe_fundido_lote_m16`), com fila de trabalho comum,
 *   no lugar dos dois kernels acima, que ficam com o Flash-Next; `lancar_experts_moe_m16` escolhe pelo modelo;
 * - entregar y_slot quente no cache L2 para consumo fundido por hc_combinar_normar_pos_moe_lote_m16 (zero moe_combinar,
 *   zero atomicAdd FP32 B6.3c).
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Sem MOE_WMMA<V>, todos os slots usam exclusivamente VALU com paridade bit a bit contra a referência.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "aquecer_codigo.h"
#include "memoria_m16.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "../f3_saida/w8a16_device.h"
#include "../modelos/propriedades_modelo.h"
#include "../mxfp4_delta_e8m0.h"

namespace megakernel::lote_real_m16 {

/** Com V vagas, os slots de 9 ou mais tokens vão pelo WMMA; no Qwen4 ficam no VALU, em metades de 8 tokens. */
template <int V>
inline constexpr bool MOE_WMMA = V >= 3 && propriedades_modelo::VERIFY_DENSAS_WMMA;

/** No Qwen4, gate+up e down são um lançamento só (moe_fundido_lote_m16); no Flash-Next, x não cabe na LDS e são dois. */
inline constexpr bool MOE_FUNDIDO = !propriedades_modelo::VERIFY_DENSAS_WMMA;

/** Passos de um slot no gate+up: cada um são 4 ladrilhos, um por wave do grupo de trabalho. */
inline constexpr uint32_t PASSOS_MOE_GU = uint32_t(f3moe::Geometria<f3moe::OCULTO, f3moe::INTER, 8>::N_LAD / f3moe::ONDAS);
/** Passos de um slot no down. */
inline constexpr uint32_t PASSOS_MOE_DOWN = uint32_t(f3moe::Geometria<f3moe::INTER, f3moe::OCULTO, 4>::N_LAD / f3moe::ONDAS);
/** Linhas de saída que o WMMA calcula de uma vez no grupo de trabalho (16 por wave). */
inline constexpr uint32_t LINHAS_WMMA_MOE = 64u;
/** Cargas de 4 KiB que cobrem o código do gate+up: ele cresce com os passos por linha do modelo e com os ramos de mais vagas. */
template <int V>
inline constexpr int CARGAS_CODIGO_GU = f3moe::OCULTO > 2048 ? (V == 1 ? 10 : 16) : (V == 1 ? 7 : 11);
/** Grupos de trabalho do gate+up e do down: 5 em cada um dos 20 WGPs. */
inline constexpr uint32_t GRADE_MOE = 100u;

/**
 * Custo de um passo de ladrilhos do slot, com o do gate+up nos 16 bits baixos e o do down nos 16 altos.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param n tokens do slot (1..4·V)
 * @return uint32_t custo relativo; 16 é o de um token
 * @llmdoc Ajustado ao tempo por item do Qwen4 na placa (gfx1151). De 1 a 4 tokens o passo é quase todo leitura dos
 *   pesos; de 5 a 8, a ativação é recarregada na LDS a cada meia linha; acima de 8 no VALU, são duas metades.
 */
template <int V>
__device__ __forceinline__ uint32_t moe_custo_slot(uint32_t n) {
    const auto ate8 = [](uint32_t m) -> uint32_t { return (25u + 2u * m) | ((12u + 3u * m) << 16); };
    if (V == 1 || n <= 4u) return (15u + n) | ((15u + n) << 16);
    if (n <= 8u) return ate8(n);
    if constexpr (MOE_WMMA<V>) return 41u | (36u << 16);
    else return ate8(8u) + ate8(n - 8u);
}

/**
 * Soma prefixa exclusiva de dois inteiros por via no grupo de trabalho, com os dois totais.
 *
 * @tparam ONDAS ondas do grupo de trabalho, de 1 a 32
 * @param v parcelas da via
 * @param lds uma posição por onda na LDS, livre até a barreira seguinte do chamador
 * @param total saída: somas do grupo, em todas as vias
 * @return uint2 somas das vias anteriores
 * @llmdoc Uma barreira só, entre a soma de cada onda e a leitura das somas pelas outras.
 */
template <int ONDAS>
__device__ __forceinline__ uint2 moe_prefixo_duplo(uint2 v, uint2 (&lds)[ONDAS], uint2& total) {
    const int lane = threadIdx.x & 31, onda = threadIdx.x >> 5;
    const uint32_t a = f3moe::soma_prefixa_onda(v.x, lane), b = f3moe::soma_prefixa_onda(v.y, lane);
    if (lane == 31) lds[onda] = make_uint2(a, b);
    __syncthreads();
    const uint2 s = lane < ONDAS ? lds[lane] : make_uint2(0u, 0u);
    uint2 antes = make_uint2(0u, 0u);
    total = make_uint2(0u, 0u);
#pragma unroll
    for (int w = 0; w < ONDAS; ++w) {
        const uint32_t x = __builtin_amdgcn_readlane(s.x, w), y = __builtin_amdgcn_readlane(s.y, w);
        if (w < onda) { antes.x += x; antes.y += y; }
        total.x += x; total.y += y;
    }
    return make_uint2(antes.x + a - v.x, antes.y + b - v.y);
}

/**
 * Top-k, tabela de slots e custo acumulado do passo, num grupo de trabalho de 8 ondas que roda depois de todos os logits.
 *
 * @tparam M tokens do passo (1..16)
 * @tparam V vagas do verify, que escolhem o custo de cada slot; 0 no rascunho, que não divide o MoE por custo
 * @param logits F32 [M][LINHAS_ROUTER], gravados de forma coerente pelos outros grupos
 * @param tab TabelaSlots de saída
 * @param custos custo acumulado de saída; não é lido nem gravado com V = 0
 * @return void
 * @llmdoc Softmax FP32, TOPK rodadas de máximo com desempate pelo menor índice, slots em ordem crescente de expert e o
 *   compartilhado por último. Este trecho roda sozinho
 *   na placa e com o código frio, então o que conta é a corrente em série e o tamanho do código: as rodadas são um laço, a
 *   união dos experts é feita por todas as vias (uma por expert) e o custo sai dos registradores, sem reler a tabela.
 *   custos->ate[s] é a soma dos custos dos slots anteriores a s; depois do último slot, é o total. Com MOE_FUNDIDO não há
 *   custo: a mesma área é a FilaMoE, que sai zerada.
 */
template <int M, int V>
__device__ __forceinline__ void moe_topk_tabela_custos(const float* __restrict__ logits, f3moe::TabelaSlots* __restrict__ tab,
                                                       CustosMoE* __restrict__ custos) {
    using namespace f3moe;
    constexpr int ONDAS = 8, VIAS = 32 * ONDAS, POR_VIA = N_EXPERTS / 32;
    static_assert(N_EXPERTS % VIAS == 0 && TOPK <= 32 && M * TOPK <= VIAS && ENTRADAS_CUSTO_MOE<V> <= VIAS, "one work-group covers the step");
    static_assert(V == 0 || M == TOKENS_POR_VAGA * V, "the verify step has four tokens per slot");
    const auto custear = [](uint32_t n_tok) __attribute__((always_inline)) -> uint32_t {
        if constexpr (V > 0) return moe_custo_slot<V>(n_tok);
        else return 0u;
    };
    __shared__ uint32_t mascara[N_EXPERTS];  // tokens que escolheram o expert
    __shared__ uint32_t lugar[N_EXPERTS];    // slot nos 16 bits baixos, primeira linha compacta nos altos
    __shared__ int ids_l[M][TOPK];
    __shared__ float pesos_l[M][TOPK];
    __shared__ float gate_l[M];
    __shared__ uint2 somas[N_EXPERTS / VIAS][ONDAS];
    const int tid = int(threadIdx.x), onda = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int i = tid; i < N_EXPERTS; i += VIAS) mascara[i] = 0u;
    __syncthreads();
#pragma unroll 1
    for (int m = onda; m < M; m += ONDAS) {
        const float* lg = logits + size_t(m) * LINHAS_ROUTER;
        float v[POR_VIA];
        const float lg_compartilhado = f3s::ler_coerente(&lg[N_EXPERTS]);
#pragma unroll
        for (int j = 0; j < POR_VIA; ++j) v[j] = f3s::ler_coerente(&lg[lane + 32 * j]);
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < POR_VIA; ++j) mx = fmaxf(mx, v[j]);
        mx = fmaxf(mx, trocar_xor<1>(mx));
        mx = fmaxf(mx, trocar_xor<2>(mx));
        mx = fmaxf(mx, trocar_xor<4>(mx));
        mx = fmaxf(mx, trocar_xor<8>(mx));
        mx = fmaxf(mx, trocar_xor<16>(mx));
        float soma = 0.0f;
#pragma unroll
        for (int j = 0; j < POR_VIA; ++j) {
            v[j] = expf(v[j] - mx);
            soma += v[j];
        }
        soma = somar_grupo<32>(soma);
#pragma unroll
        for (int j = 0; j < POR_VIA; ++j) v[j] = v[j] / soma;
        float prob = 0.0f, soma_top = 0.0f;
        int expert = 0;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = v[0];
            int bi = lane;
#pragma unroll
            for (int j = 1; j < POR_VIA; ++j)
                if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; }
            float mb = bv;
            mb = fmaxf(mb, trocar_xor<1>(mb));
            mb = fmaxf(mb, trocar_xor<2>(mb));
            mb = fmaxf(mb, trocar_xor<4>(mb));
            mb = fmaxf(mb, trocar_xor<8>(mb));
            mb = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(fmaxf(mb, trocar_xor<16>(mb))), 0));
            // Entre as vias empatadas no máximo, vale o menor índice.
            uint32_t vias = __builtin_amdgcn_ballot_w32(bv == mb);
            int vencedor = __builtin_amdgcn_readlane(bi, __builtin_ctz(vias | 0x80000000u));
            for (vias &= vias - 1u; vias; vias &= vias - 1u)
                vencedor = min(vencedor, int(__builtin_amdgcn_readlane(bi, __builtin_ctz(vias))));
            if (lane == k) { prob = mb; expert = vencedor; }
            soma_top += mb;
#pragma unroll
            for (int j = 0; j < POR_VIA; ++j)
                if (vencedor == lane + 32 * j) v[j] = -1.0f;
        }
        const float peso = prob / soma_top, gate = 1.0f / (1.0f + expf(-lg_compartilhado));
        if (lane < TOPK) {
            ids_l[m][lane] = expert;
            pesos_l[m][lane] = peso;
            atomicOr(&mascara[expert], 1u << m);
        }
        if (lane == 0) gate_l[m] = gate;
    }
    __syncthreads();
    uint2 antes = make_uint2(0u, 0u);  // x: slots nos 16 bits baixos e linhas compactas nos altos; y: custo
#pragma unroll
    for (int q = 0; q < N_EXPERTS / VIAS; ++q) {
        const int e = q * VIAS + tid;
        const uint32_t n_tok = __popc(mascara[e]), custo = n_tok ? custear(n_tok) : 0u;
        uint2 total;
        uint2 aqui = moe_prefixo_duplo<ONDAS>(make_uint2(n_tok ? (1u | (n_tok << 16)) : 0u, custo), somas[q], total);
        aqui.x += antes.x;
        aqui.y += antes.y;
        if (n_tok) {
            const uint32_t pos = aqui.x & 0xffffu;
            Slot& s = tab->slot[pos];
            s.expert = e;
            s.n_tok = n_tok;
            s.base = aqui.x >> 16;
            if constexpr (V > 0 && !MOE_FUNDIDO) custos->ate[pos] = aqui.y;
            lugar[e] = aqui.x;
        }
        antes.x += total.x;
        antes.y += total.y;
    }
    const uint32_t n = antes.x & 0xffffu, base = antes.x >> 16;
    if constexpr (V > 0 && MOE_FUNDIDO) {
        constexpr int PALAVRAS = 4 + ENTRADAS_CUSTO_MOE<V>;  // o bilhete, a reserva e os contadores
        static_assert(PALAVRAS <= VIAS, "one work-group clears the queue");
        if (tid < PALAVRAS) reinterpret_cast<uint32_t*>(custos)[tid] = 0u;
    } else if constexpr (V > 0) {
        if (uint32_t(tid) >= n && tid < ENTRADAS_CUSTO_MOE<V>)
            custos->ate[tid] = uint32_t(tid) == n ? antes.y : antes.y + custear(uint32_t(M));
    }
    if (tid == 0) {
        Slot& s = tab->slot[n];
        s.expert = COMPARTILHADO;
        s.n_tok = M;
        s.base = base;
        tab->n_slots = n + 1u;
        tab->n_compactos = base + M;
    }
    __syncthreads();
    if (tid < M * TOPK) {
        const int m = tid / TOPK, k = tid % TOPK, e = ids_l[m][k];
        const uint32_t l = lugar[e], pos = __popc(mascara[e] & ((1u << m) - 1u));
        Slot& s = tab->slot[l & 0xffffu];
        s.tok[pos] = uint8_t(m);
        s.coef[pos] = pesos_l[m][k];
        int ordem = 0;  // posição do expert entre as escolhas do token, em ordem crescente de índice
#pragma unroll
        for (int k2 = 0; k2 < TOPK; ++k2) ordem += ids_l[m][k2] < e;
        tab->linha[m][ordem] = (l >> 16) + pos;
    }
    if (tid < M) {
        tab->slot[n].tok[tid] = uint8_t(tid);
        tab->slot[n].coef[tid] = gate_l[tid];
        tab->linha[tid][TOPK] = base + tid;
        tab->n_linhas[tid] = LINHAS_TOKEN;
    }
}

/**
 * Percorre a fatia do grupo de trabalho no MoE: todas as fatias do lançamento têm o mesmo custo.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam PASSOS passos de ladrilhos por slot (PASSOS_MOE_GU ou PASSOS_MOE_DOWN)
 * @tparam FASE 0 no gate+up e 1 no down: metade do custo acumulado que vale
 * @param custos custo acumulado dos slots
 * @param tab TabelaSlots do passo
 * @param executar recebe (slot, primeiro passo, fim) e calcula esses passos; todas as threads do bloco a chamam junto
 * @return void
 * @llmdoc O custo total do lançamento é cortado em gridDim.x fatias contíguas. O passo p do slot s começa na posição
 *   ate[s]·PASSOS + p·custo(s) e pertence à fatia que contém essa posição: cada passo é feito uma vez só. O primeiro
 *   slot sai da contagem das entradas que não passam do início da fatia, lidas de uma vez pela wave. No WMMA, o corte
 *   cai em blocos de LINHAS_WMMA_MOE linhas.
 */
template <int V, uint32_t PASSOS, int FASE, class Executar>
__device__ __forceinline__ void moe_percorrer_fatia(const CustosMoE* __restrict__ custos,
                                                    const f3moe::TabelaSlots* __restrict__ tab, const Executar& executar) {
    constexpr uint32_t ENTRADAS = uint32_t(ENTRADAS_CUSTO_MOE<V>), BLOCOS = ENTRADAS / 4u;
    constexpr uint32_t PASSOS_WMMA = LINHAS_WMMA_MOE * PASSOS / uint32_t(FASE == 0 ? f3moe::INTER : f3moe::OCULTO);
    const auto parte = [](uint32_t par) -> uint32_t { return FASE == 0 ? (par & 0xffffu) : (par >> 16); };
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total = parte(custos->ate[ENTRADAS - 1u]) * PASSOS;
    const uint32_t inicio = blockIdx.x * total / gridDim.x, fim = (blockIdx.x + 1u) * total / gridDim.x;
    const uint32_t limite = inicio / PASSOS;
    uint32_t s = 0u;
#pragma unroll
    for (uint32_t b = 0u; b < BLOCOS; b += 32u) {
        const bool valido = b + lane < BLOCOS;
        const uint4 u = valido ? reinterpret_cast<const uint4*>(custos->ate)[b + lane] : make_uint4(0u, 0u, 0u, 0u);
        s += uint32_t(__popc(__builtin_amdgcn_ballot_w32(valido && parte(u.x) <= limite))) +
             uint32_t(__popc(__builtin_amdgcn_ballot_w32(valido && parte(u.y) <= limite))) +
             uint32_t(__popc(__builtin_amdgcn_ballot_w32(valido && parte(u.z) <= limite))) +
             uint32_t(__popc(__builtin_amdgcn_ballot_w32(valido && parte(u.w) <= limite)));
    }
#pragma unroll 1
    for (--s;; ++s) {
        const uint32_t antes = parte(custos->ate[s]), comeco = antes * PASSOS;
        if (comeco >= fim) break;
        const f3moe::Slot* sl = &tab->slot[s];
        const uint32_t grao = MOE_WMMA<V> && sl->n_tok > 8u ? PASSOS_WMMA : 1u;
        const uint32_t custo = (parte(custos->ate[s + 1u]) - antes) * grao;
        const uint32_t p0 = inicio > comeco ? (inicio - comeco + custo - 1u) / custo : 0u;
        const uint32_t p1 = min(PASSOS / grao, (fim - comeco + custo - 1u) / custo);
        if (p0 < p1) executar(sl, int(p0 * grao), int(p1 * grao));
    }
}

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
 * Carrega 16 bytes (uint4) de peso do roteador BF16 com dica non-temporal para não poluir o cache L2.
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
 * Produto de uma linha do roteador por NT tokens, com a leitura adiantada que o número de ondas comporta.
 *
 * @tparam NT tokens
 * @tparam FATIAS fatias de 256 elementos da linha
 * @tparam U4_KT blocos de 16 B entre uma fatia e a seguinte da mesma via
 * @param w primeiro bloco da via na linha de pesos
 * @param x primeiro bloco da via em cada token
 * @param acc acumuladores FP32 por token (atualizados)
 * @return void
 * @llmdoc Cada acumulador recebe as fatias em ordem crescente, na cadeia de moe_acumular_b128_m16. Cada onda
 *   cuida de uma linha. Com até 320 ondas (257 linhas no Qwen4), o tempo é o das idas à memória em série: até 4 tokens, os
 *   pesos vão todos em voo e a ativação vem em duas metades; acima disso os registradores não comportam a linha, e a fatia
 *   seguinte inteira (peso e ativação) é pedida antes da conta da atual. Com as 513 linhas do Flash-Next, um peso adiantado
 *   por via já enche a memória, e pedir mais só aumenta a fila.
 */
template <int NT, int FATIAS, int U4_KT>
__device__ __forceinline__ void moe_pontuar_linha_roteador_m16(const uint4* w, const uint4* const (&x)[NT], float (&acc)[NT]) {
    constexpr bool POUCAS_ONDAS = f3moe::LINHAS_ROUTER <= 320;
    if constexpr (POUCAS_ONDAS && NT <= 4) {
        constexpr int METADE = FATIAS / 2;
        static_assert(FATIAS % 2 == 0, "the router row splits into two whole halves");
        uint4 pesos[FATIAS];
#pragma unroll
        for (int c = 0; c < FATIAS; ++c) pesos[c] = moe_carregar_u4_nt(w + c * U4_KT);
#pragma unroll
        for (int c0 = 0; c0 < FATIAS; c0 += METADE) {
            uint4 ativacao[METADE][NT];
#pragma unroll
            for (int j = 0; j < METADE; ++j)
#pragma unroll
                for (int m = 0; m < NT; ++m) ativacao[j][m] = x[m][(c0 + j) * U4_KT];
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j = 0; j < METADE; ++j)
#pragma unroll
                for (int m = 0; m < NT; ++m) moe_acumular_b128_m16(pesos[c0 + j], ativacao[j][m], acc[m]);
        }
    } else {
        uint4 peso_prox = moe_carregar_u4_nt(w);
        uint4 ativacao_prox[NT] = {};
#pragma unroll
        for (int m = 0; POUCAS_ONDAS && m < NT; ++m) ativacao_prox[m] = x[m][0];
#pragma unroll 1
        for (int c = 0; c < FATIAS; ++c) {
            const uint4 peso = peso_prox;
            uint4 ativacao[NT];
#pragma unroll
            for (int m = 0; m < NT; ++m) ativacao[m] = POUCAS_ONDAS ? ativacao_prox[m] : x[m][c * U4_KT];
            if (c + 1 < FATIAS) {
                peso_prox = moe_carregar_u4_nt(w + (c + 1) * U4_KT);
#pragma unroll
                for (int m = 0; POUCAS_ONDAS && m < NT; ++m) ativacao_prox[m] = x[m][(c + 1) * U4_KT];
            }
#pragma unroll
            for (int m = 0; m < NT; ++m) moe_acumular_b128_m16(peso, ativacao[m], acc[m]);
        }
    }
}

/**
 * Funde roteador MoE BF16 + pré-conversão paralela x_fp16 + top-10 softmax + TabelaSlots + CustosMoE num único
 * lançamento via ticket do último bloco, sem LDS de logits_coh (δ = 0).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param x ativação BF16 [4·V][OCULTO] (hc_mix)
 * @param router peso L<LL>.moe.router BF16 [N_EXPERTS][OCULTO]
 * @param shared_gate peso L<LL>.moe.shared_gate BF16 [OCULTO]
 * @param logits buffer intermediário F32 [4·V][LINHAS_ROUTER] (gravado de forma coerente no GL2)
 * @param ticket contador global zerado (resetado a 0 pelo último bloco antes de sair)
 * @param tab destino TabelaSlots unificada
 * @param custos destino do custo acumulado dos slots
 * @param x_fp16 destino FP16 permutado U4 [4·V][OCULTO/8] convertido em paralelo por todos os blocos antes do ticket
 * @return void
 * @llmdoc Grid (N_EXPERTS / 8 + 1) × 256 (65 blocos em Flash-Next, 33 em Qwen4): cada bloco calcula 8 experts (1 por
 *   wave32) com leitura non-temporal dos pesos BF16 e 0 B de LDS de logits (remove os 32,8 KiB de logits_coh[16][513]
 *   que limitavam a ocupação em B=4). Todos os blocos convertem uma fatia de x -> x_fp16 antes de f3s::ultimo_bloco, e
 *   o último bloco executa moe_topk_tabela_custos lendo logits direto do GL2 em registradores. O fim roda num bloco só,
 *   por isso o código dele vai para a L2 logo no início (CodigoAquecido).
 */
template <int V>
__global__ void __launch_bounds__(256) moe_roteador_topk_fundido_lote_m16(const uint16_t* __restrict__ x,
                                                                          const uint16_t* __restrict__ router,
                                                                          const uint16_t* __restrict__ shared_gate,
                                                                          float* __restrict__ logits,
                                                                          unsigned int* __restrict__ ticket,
                                                                          f3moe::TabelaSlots* __restrict__ tab,
                                                                          CustosMoE* __restrict__ custos,
                                                                          uint4* __restrict__ x_fp16) {
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int H = f3moe::OCULTO;
    constexpr int KT = 256;
    constexpr int FATIAS = H / KT;
    constexpr int U4_KT = KT / 8;

    __shared__ bool ultimo;
    const CodigoAquecido<3> codigo;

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

        moe_pontuar_linha_roteador_m16<M, FATIAS, U4_KT>(w_ptr + lane, x_ptr, acc);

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

    codigo.soltar();
    if (!f3s::ultimo_bloco(ticket, &ultimo)) return;

    moe_topk_tabela_custos<M, V>(logits, tab, custos);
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
 * Kernel unificado MoE gate+up W4A16 híbrido: VALU anel <=4 + VALU streaming 5..8 + WMMA >=9 com x_fp16
 * pré-convertido 1× no roteador/topk (elimina reconversão BF16->FP16 em todos os ramos preservando a LDS no port lgkm).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param b banco de experts MXFP4 (leiaute ladrilho, escalas Delta-E8M0)
 * @param tab TabelaSlots unificada dos M = 4·V tokens
 * @param custos custo acumulado dos slots
 * @param x_fp16 ativação FP16 permutada U4 [4·V][OCULTO/8] (pré-convertida 1× no roteador/topk)
 * @param h saída FP16 [n_compactos][640] permutada
 * @return void
 * @llmdoc Grid (GRADE_MOE) × 128, 20 KiB LDS em union. Cada bloco calcula uma fatia de mesmo custo
 *   (moe_percorrer_fatia). Cada linha de saída é somada sempre na mesma ordem, seja qual for o corte (δ = 0). O código vai
 *   para a L2 logo no início (CodigoAquecido).
 */
template <int V>
__global__ void __launch_bounds__(128) moe_gate_up_hibrido_lote_m16(f3moe::BancoExperts b,
                                                                    const f3moe::TabelaSlots* __restrict__ tab,
                                                                    const CustosMoE* __restrict__ custos,
                                                                    const uint4* __restrict__ x_fp16,
                                                                    _Float16* __restrict__ h) {
    using Geo = f3moe::Geometria<f3moe::OCULTO, f3moe::INTER, 8>;  // L = 8, T = 10, W = 4, N_LAD = 160
    constexpr int NB = f3moe::OCULTO / 8;  // 320

    static_assert(Geo::T % 2 == 0, "Geo::T must be even for half-row K/2 in VALU 5..8");
    __shared__ __attribute__((aligned(16))) union {
        uint4 v4[4][NB];            // 20.480 B / 16.384 B (VALU n <= 4 inteiro transposto L = 8)
        uint4 v8_meia[8][NB / 2];   // 20.480 B / 16.384 B (VALU 5..8 meia-linha K/2 transposta L = 8, 0 B extras)
        uint4 wm[2][16][32];        // 16.384 B (WMMA n >= 9 streaming KT = 256 buffer duplo em V >= 3)
    } lds;
    const CodigoAquecido<CARGAS_CODIGO_GU<V>> codigo;

    static_assert((f3moe::BYTES_ESCALA % 256) == 0, "BYTES_ESCALA must be a multiple of 256 for Delta-E8M0");
    constexpr uint32_t NUM_SB_MOE = (uint32_t(f3moe::N_EXPERTS + 1) * uint32_t(f3moe::BYTES_ESCALA)) / 256u;

    const int onda = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int lado = lane & 7;
    const int sub = lane >> 3;

    moe_percorrer_fatia<V, PASSOS_MOE_GU, 0>(custos, tab, [&](const f3moe::Slot* sl, int passo_ini, int passo_fim) __attribute__((always_inline)) {
        const int expert = sl->expert;
        const uint32_t base = sl->base;
        const int n_total = int(sl->n_tok);
        const uint8_t* gw = b.gate_w + size_t(expert) * f3moe::BYTES_PESO;
        const uint8_t* uw = b.up_w + size_t(expert) * f3moe::BYTES_PESO;
        const uint32_t exp_w32_s = __builtin_amdgcn_readfirstlane(uint32_t(expert) * uint32_t(f3moe::BYTES_ESCALA / 32));

        if (V == 1 || n_total <= 4) {
            // VALU anel (n <= 4): cópia direta x_fp16 -> lds.v4, zero BF16->FP16.
            moe_carregar_x_transposto_l8(lds.v4, x_fp16, sl->tok, n_total);
            __syncthreads();

            constexpr uint32_t PASSO_W_IT = uint32_t(f3moe::ONDAS * Geo::T) * 512u;
            const uint32_t lad_ini = uint32_t(passo_ini * f3moe::ONDAS + onda);
            uint32_t off_w = lad_ini * (uint32_t(Geo::T) * 512u) + uint32_t(lane) * 16u;
            uint32_t lad = __builtin_amdgcn_readfirstlane(lad_ini);  // ladrilho da wave, em SGPR

            uint4 v[Geo::T];
            uint32_t e[Geo::T];
            int ln = int(lad_ini) * Geo::W + sub;
#pragma unroll
            for (int q = 0; q < Geo::T; ++q) v[q] = f3moe::carregar_peso(gw + Geo::desl_passo(lad, q) + off_w);
            mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                b.gate_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w >> 9), (off_w >> 4) & 31u, e);
#pragma unroll 1
            for (int it = passo_ini; it < passo_fim; ++it) {
                const bool ha_prox = (it + 1 < passo_fim);
                const uint32_t off_w_prox = off_w + PASSO_W_IT;
                float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const auto pf_u = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                    b.up_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w >> 9));
                // Cadeia gate: enquanto consome v[q], já dispara up do mesmo ladrilho no mesmo v[q] (SMEM pf_u em voo).
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    uint32_t pp[16];
                    f3moe::desquantizar_grupo(v[q], pp);
                    const float fg = f3moe::escala_grupo(e[q]);
                    v[q] = f3moe::carregar_peso(uw + Geo::desl_passo(lad, q) + off_w);
                    const int desl_lds = moe_grupo_lds<8>(q, lado);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < n_total) ag[j] = fmaf(moe_produto_grupo_passo<8>(pp, &lds.v4[j][desl_lds]), fg, ag[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                // Decodifica pf_u já retornado do K$ e dispara pf_g_prox em voo durante toda a cadeia up + epílogo.
                mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_g_prox{};
                pf_u.decodificar_todos(
                    b.up_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w >> 9), (off_w >> 4) & 31u, e);
                if (ha_prox) {
                    pf_g_prox = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                        b.gate_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w_prox >> 9));
                }
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    uint32_t pp[16];
                    f3moe::desquantizar_grupo(v[q], pp);
                    const float fu = f3moe::escala_grupo(e[q]);
                    if (ha_prox) v[q] = f3moe::carregar_peso(gw + Geo::desl_passo(lad + uint32_t(f3moe::ONDAS), q) + off_w_prox);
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
                if (ha_prox) {
                    pf_g_prox.decodificar_todos(
                        b.gate_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_w_prox >> 9), (off_w >> 4) & 31u, e);
                }
                off_w = off_w_prox;
                lad += uint32_t(f3moe::ONDAS);
                ln += f3moe::ONDAS * Geo::W;
            }
            __syncthreads();
        } else if constexpr (V > 1) {
            if (!MOE_WMMA<V> || n_total <= 8) {
                // VALU anel K/2 (5..8 tokens, e metades de 8 acima disso): 2 meias-linhas na LDS de 20/16 KiB com T/2
                // cargas de peso em voo simultâneo e PrefetchOnda32DeltaE8M0 assíncrono em SMEM (δ = 0).
                constexpr int TH = Geo::T / 2;
                constexpr uint32_t PASSO_W_IT = uint32_t(f3moe::ONDAS * Geo::T) * 512u;
                constexpr uint32_t PASSO_W32_IT = uint32_t(f3moe::ONDAS * Geo::T);
                const uint32_t lad_ini = uint32_t(passo_ini * f3moe::ONDAS + onda);
                uint32_t off_w = lad_ini * (uint32_t(Geo::T) * 512u) + uint32_t(lane) * 16u;
                uint32_t w32_s = __builtin_amdgcn_readfirstlane(exp_w32_s + lad_ini * uint32_t(Geo::T));
                uint32_t lad = __builtin_amdgcn_readfirstlane(lad_ini);  // ladrilho da wave, em SGPR
                int ln = int(lad_ini) * Geo::W + sub;

                // A segunda metade de um slot com mais de 8 tokens vem logo depois da primeira: os pesos ainda estão no cache.
                int t0 = 0;
#pragma unroll 1
                for (int it = passo_ini; it < passo_fim;) {
                    const int n = min(8, n_total - t0);
                    float ag[8], au[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) ag[j] = au[j] = 0.0f;

#pragma unroll 1
                    for (int meia = 0; meia < 2; ++meia) {
                        const uint32_t w32_m = w32_s + uint32_t(meia * TH);

                        moe_carregar_x_meia_transposto_l8(lds.v8_meia, x_fp16, sl->tok + t0, n, meia);
                        __syncthreads();

                        uint4 vm[TH];
                        uint32_t em[TH];
#pragma unroll
                        for (int q = 0; q < TH; ++q) vm[q] = f3moe::carregar_peso(gw + Geo::desl_passo(lad, meia * TH + q) + off_w);
                        mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, TH>(b.gate_s, w32_m, uint32_t(lane), em);
                        const auto pf_u_m = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, TH>(b.up_s, w32_m);
#pragma unroll
                        for (int q = 0; q < TH; ++q) {
                            uint32_t pp[16];
                            f3moe::desquantizar_grupo(vm[q], pp);
                            const float fg = f3moe::escala_grupo(em[q]);
                            vm[q] = f3moe::carregar_peso(uw + Geo::desl_passo(lad, meia * TH + q) + off_w);
                            const int desl_lds = moe_grupo_lds<8>(q, lado);
#pragma unroll 4
                            for (int j = 0; j < 8; ++j)
                                if (j < n) ag[j] = fmaf(moe_produto_grupo_passo<8>(pp, &lds.v8_meia[j][desl_lds]), fg, ag[j]);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        pf_u_m.decodificar_todos(b.up_s, w32_m, uint32_t(lane), em);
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
                    t0 += 8;
                    if (t0 < n_total) continue;
                    t0 = 0;
                    ++it;
                    off_w += PASSO_W_IT;
                    w32_s += PASSO_W32_IT;
                    lad += uint32_t(f3moe::ONDAS);
                    ln += f3moe::ONDAS * Geo::W;
                }
            } else if constexpr (MOE_WMMA<V>) {
                // WMMA 16×16×16 FP16→FP32 (n >= 9), LINHAS_WMMA_MOE linhas por vez, KT = 256 em buffer duplo de 16 KiB.
                constexpr int KT = 256;
                constexpr int GC = KT / 32;            // 8
                constexpr int PASSOS_K = f3moe::OCULTO / KT;  // 10
                constexpr int LINHAS_PASSO = f3moe::ONDAS * Geo::W;
                const uint32_t exp_off_s = exp_w32_s * 32u;
                const auto ler_gs_arb = [&](uint32_t rel) __attribute__((always_inline)) -> uint32_t {
                    return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE>(b.gate_s, exp_off_s + rel);
                };
                const auto ler_us_arb = [&](uint32_t rel) __attribute__((always_inline)) -> uint32_t {
                    return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE>(b.up_s, exp_off_s + rel);
                };
#pragma unroll 1
                for (int linha = passo_ini * LINHAS_PASSO; linha < passo_fim * LINHAS_PASSO; linha += int(LINHAS_WMMA_MOE)) {
                    const int r0 = linha + onda * 16;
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
                        const uint32_t step_w = base_w + Geo::desl_passo(uint32_t(ln / Geo::W), uint32_t(step));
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
    });
    codigo.soltar();
}

/**
 * Kernel unificado MoE down W4A16 híbrido: VALU anel <=8 + WMMA >=9 (só em MOE_WMMA<V>).
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param b banco de experts MXFP4 (leiaute ladrilho, escalas Delta-E8M0)
 * @param tab TabelaSlots unificada dos M = 4·V tokens
 * @param custos custo acumulado dos slots
 * @param h entrada FP16 [n_compactos][640] permutada
 * @param y_slot saída F32 [n_compactos][2560] (consumida direto do L2 por hc_combinar_normar_pos_moe_lote_m16)
 * @return void
 * @llmdoc Grid (GRADE_MOE) × 128. Cada bloco calcula uma fatia de mesmo custo (moe_percorrer_fatia). A LDS tem
 *   só as linhas de h que o maior slot da variante usa de uma vez: 4 com uma vaga, 8 no VALU e 16 no WMMA. O código vai
 *   para a L2 logo no início (CodigoAquecido).
 */
template <int V>
__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(6)))
moe_down_hibrido_lote_m16(f3moe::BancoExperts b,
                                                                 const f3moe::TabelaSlots* __restrict__ tab,
                                                                 const CustosMoE* __restrict__ custos,
                                                                 const _Float16* __restrict__ h,
                                                                 float* __restrict__ y_slot) {
    using Geo = f3moe::Geometria<f3moe::INTER, f3moe::OCULTO, 4>;  // L = 4, T = 5, W = 8, N_LAD = 320
    constexpr int NB = f3moe::INTER / 8;  // 80 (Flash-Next) ou 64 (Qwen4)

    __shared__ __attribute__((aligned(16))) uint4 lds[MOE_WMMA<V> ? 16 : V == 1 ? 4 : 8][NB];
    const CodigoAquecido<V == 1 ? 3 : 7> codigo;

    static_assert((f3moe::BYTES_ESCALA % 256) == 0, "BYTES_ESCALA must be a multiple of 256 for Delta-E8M0");
    constexpr uint32_t NUM_SB_MOE = (uint32_t(f3moe::N_EXPERTS + 1) * uint32_t(f3moe::BYTES_ESCALA)) / 256u;

    const int onda = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int lado = lane & 3;
    const int sub = lane >> 2;

    moe_percorrer_fatia<V, PASSOS_MOE_DOWN, 1>(custos, tab, [&](const f3moe::Slot* sl, int passo_ini, int passo_fim) __attribute__((always_inline)) {
        const int expert = sl->expert;
        const uint32_t base = sl->base;
        const int n_total = int(sl->n_tok);
        const uint8_t* dw = b.down_w + size_t(expert) * f3moe::BYTES_PESO;
        const uint32_t exp_w32_s = __builtin_amdgcn_readfirstlane(uint32_t(expert) * uint32_t(f3moe::BYTES_ESCALA / 32));

        if (V == 1 || n_total <= 4) {
            // VALU anel (n <= 4).
            const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base) * f3moe::INTER);
            for (int k = int(threadIdx.x); k < n_total * NB; k += 128)
                lds[k / NB][moe_posicao_lds<4>(uint32_t(k % NB))] = hm[k];
            __syncthreads();

            float cf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) cf[j] = (j < n_total) ? sl->coef[j] : 0.0f;

            constexpr uint32_t PASSO_S_IT = uint32_t(f3moe::ONDAS * Geo::T) * 32u;
            const uint32_t lad_ini = uint32_t(passo_ini * f3moe::ONDAS + onda);
            uint32_t lad = __builtin_amdgcn_readfirstlane(lad_ini);  // ladrilho da wave, em SGPR
            uint32_t off_s = lad_ini * (uint32_t(Geo::T) * 32u) + uint32_t(lane);

            uint4 vd[Geo::T];
            uint32_t ed[Geo::T];
            int ln = int(lad_ini) * Geo::W + sub;
#pragma unroll
            for (int q = 0; q < Geo::T; ++q) vd[q] = f3moe::carregar_peso(dw + Geo::desl_ladrilho(lad, q) + uint32_t(lane) * 16u);
            mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
#pragma unroll 1
            for (int it = passo_ini; it < passo_fim; ++it) {
                const bool ha_prox = (it + 1 < passo_fim);
                lad += uint32_t(f3moe::ONDAS);
                off_s += PASSO_S_IT;
                float ad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_d_prox{};
                if (ha_prox) {
                    pf_d_prox = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                        b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5));
                }
#pragma unroll
                for (int q = 0; q < Geo::T; ++q) {
                    uint32_t pd[16];
                    f3moe::desquantizar_grupo(vd[q], pd);
                    const float fd = f3moe::escala_grupo(ed[q]);
                    if (ha_prox) vd[q] = f3moe::carregar_peso(dw + Geo::desl_ladrilho(lad, q) + uint32_t(lane) * 16u);
                    const int desl_lds = moe_grupo_lds<4>(q, lado);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < n_total) ad[j] = fmaf(moe_produto_grupo_passo<4>(pd, &lds[j][desl_lds]), fd, ad[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < n_total) {
                        const float val = f3moe::somar_grupo<4>(ad[j]);
                        if (lado == 0) y_slot[size_t(base + j) * f3moe::OCULTO + ln] = cf[j] * val;
                    }
                }
                if (ha_prox) {
                    pf_d_prox.decodificar_todos(
                        b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
                }
                ln += f3moe::ONDAS * Geo::W;
            }
            __syncthreads();
        } else if constexpr (V > 1) {
            if (!MOE_WMMA<V> || n_total <= 8) {
                // VALU anel (5..8 tokens, e metades de 8 acima disso): h inteiro na LDS + pré-carga it + 1.
                constexpr uint32_t PASSO_S_IT = uint32_t(f3moe::ONDAS * Geo::T) * 32u;
                const uint32_t lad_ini = uint32_t(passo_ini * f3moe::ONDAS + onda);
#pragma unroll 1
                for (int t0 = 0; t0 < n_total; t0 += 8) {
                    // Contagem opaca: se o compilador souber que passa de 4, adianta a leitura das 4 primeiras linhas e derrama.
                    int n = __builtin_amdgcn_readfirstlane(min(8, n_total - t0));
                    asm volatile("" : "+s"(n));
                    const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base + t0) * f3moe::INTER);
                    for (int k = int(threadIdx.x); k < n * NB; k += 128)
                        lds[k / NB][moe_posicao_lds<4>(uint32_t(k % NB))] = hm[k];
                    __syncthreads();

                    uint32_t off_s = lad_ini * (uint32_t(Geo::T) * 32u) + uint32_t(lane);
                    uint32_t lad = __builtin_amdgcn_readfirstlane(lad_ini);  // ladrilho da wave, em SGPR
                    uint4 vd[Geo::T];
                    uint32_t ed[Geo::T];
                    int ln = int(lad_ini) * Geo::W + sub;
#pragma unroll
                    for (int q = 0; q < Geo::T; ++q) vd[q] = f3moe::carregar_peso(dw + Geo::desl_ladrilho(lad, q) + uint32_t(lane) * 16u);
                    mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                        b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
#pragma unroll 1
                    for (int it = passo_ini; it < passo_fim; ++it) {
                        const bool ha_prox = (it + 1 < passo_fim);
                        off_s += PASSO_S_IT;
                        lad += uint32_t(f3moe::ONDAS);
                        float ad[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) ad[j] = 0.0f;
                        mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, Geo::T> pf_d58_prox{};
                        if (ha_prox) {
                            pf_d58_prox = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, Geo::T>(
                                b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5));
                        }
#pragma unroll
                        for (int q = 0; q < Geo::T; ++q) {
                            uint32_t pd[16];
                            f3moe::desquantizar_grupo(vd[q], pd);
                            const float fd = f3moe::escala_grupo(ed[q]);
                            if (ha_prox) vd[q] = f3moe::carregar_peso(dw + Geo::desl_ladrilho(lad, q) + uint32_t(lane) * 16u);
                            const int desl_lds = moe_grupo_lds<4>(q, lado);
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                if (j < n) ad[j] = fmaf(moe_produto_grupo_passo<4>(pd, &lds[j][desl_lds]), fd, ad[j]);
                            __builtin_amdgcn_sched_barrier(0);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < n) {
                                const float val = f3moe::somar_grupo<4>(ad[j]);
                                if (lado == 0) y_slot[size_t(base + t0 + j) * f3moe::OCULTO + ln] = sl->coef[t0 + j] * val;
                            }
                        }
                        if (ha_prox) {
                            pf_d58_prox.decodificar_todos(
                                b.down_s, exp_w32_s + __builtin_amdgcn_readfirstlane(off_s >> 5), off_s & 31u, ed);
                        }
                        ln += f3moe::ONDAS * Geo::W;
                    }
                    __syncthreads();
                }
            } else if constexpr (MOE_WMMA<V>) {
                // WMMA 16×16×16 FP16→FP32 (n >= 9): h inteiro em 20 KiB de LDS, LINHAS_WMMA_MOE linhas por vez.
                constexpr int LINHAS_PASSO = f3moe::ONDAS * Geo::W;
                const auto ler_ds_arb = [&](uint32_t rel) __attribute__((always_inline)) -> uint32_t {
                    return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE>(b.down_s, exp_w32_s * 32u + rel);
                };
                const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base) * f3moe::INTER);
                for (int k = int(threadIdx.x); k < 16 * NB; k += 128) {
                    const int j = k / NB;
                    const int u = k - j * NB;
                    lds[j][u] = (j < n_total) ? hm[k] : make_uint4(0, 0, 0, 0);
                }
                __syncthreads();

                const int j_tok = lane & 15;
                const float cf = (j_tok < n_total) ? sl->coef[j_tok] : 0.0f;
                const uint4* x_tok = lds[j_tok];

#pragma unroll 1
                for (int linha = passo_ini * LINHAS_PASSO; linha < passo_fim * LINHAS_PASSO; linha += int(LINHAS_WMMA_MOE)) {
                    const int r0 = linha + onda * 16;
                    const int ln = r0 + (lane & 15);
                    const int linha_esc = r0 + (((lane & 15) + (lane >> 4)) & 15);
                    const uint32_t base_s = uint32_t(linha_esc / Geo::W) * (uint32_t(Geo::T) * 32u) +
                                            uint32_t((linha_esc % Geo::W) * Geo::L);
                    f3moe::real8 cd = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

                    uint4 vd_p = f3moe::carregar_peso<false>(dw + Geo::desl_peso(ln, 0));
                    uint32_t ed_p = ler_ds_arb(base_s);
#pragma unroll 1
                    for (int g = 0; g < Geo::G; ++g) {
                        const uint4 vd = vd_p;
                        const uint32_t ed = ed_p;
                        if (g + 1 < Geo::G) {
                            const uint32_t gp = uint32_t(g + 1);
                            vd_p = f3moe::carregar_peso<false>(dw + Geo::desl_peso(ln, g + 1));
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
    });
    codigo.soltar();
}

/**
 * Forma do MoE fundido com V vagas.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @llmdoc A LDS do grupo guarda x inteiro (4 KiB por token) e depois h, uma parte por onda, com as linhas de um bloco de
 *   tokens. A grade ocupa os 128 KiB de LDS de cada um dos 20 WGPs com 1, 2 e 4 vagas.
 */
template <int V>
struct FormaMoEFundido {
    static constexpr int ONDAS = V <= 2 ? 4 : 8;              ///< ondas por grupo de trabalho
    static constexpr int BLOCO = V == 1 ? 4 : 8;              ///< tokens calculados por passada sobre os pesos
    static constexpr int BLOCOS = V <= 2 ? 1 : 2;             ///< passadas no slot com todos os tokens
    static constexpr int LINHAS_X = V <= 2 ? 4 * V : 16;      ///< linhas de x na LDS
    static constexpr uint32_t GRADE = V <= 2 ? 80u : 40u;     ///< grupos de trabalho do lançamento
    static constexpr int CARGAS_CODIGO = V == 1 ? 8 : 11;  ///< cargas de 4 KiB que cobrem o código
};

/** Cabeçalho de um slot e os seus tokens, lidos pela via escalar. */
template <int V>
struct SlotEscalar {
    uint32_t expert, n_tok, base, tok[V];

    /**
     * Lê o slot s da tabela.
     *
     * @param tab TabelaSlots do passo
     * @param s índice do slot, igual em toda a onda
     * @return SlotEscalar<V>
     * @llmdoc A tabela foi escrita pelo lançamento anterior e não muda neste: pode vir do cache escalar.
     */
    __device__ __forceinline__ static SlotEscalar ler(const f3moe::TabelaSlots* tab, uint32_t s) {
        const auto p = __builtin_bit_cast(mxfp4_delta_e8m0::PtrConstU32DeltaE8M0, &tab->slot[__builtin_amdgcn_readfirstlane(s)]);
        SlotEscalar r{};
        r.expert = p[0];
        r.n_tok = p[1];
        r.base = p[2];
#pragma unroll
        for (int k = 0; k < V; ++k) r.tok[k] = p[4 + k];
        return r;
    }
};

/**
 * Contagem de tokens de uma passada, escondida do compilador.
 *
 * @param n tokens da passada, igual em toda a onda
 * @return int o mesmo valor
 * @llmdoc Se o compilador souber que há ao menos um token, ele adianta as leituras da LDS do primeiro em todos os passos
 *   da linha e derrama registradores.
 */
__device__ __forceinline__ int moe_contagem_opaca(int n) {
    n = __builtin_amdgcn_readfirstlane(n);
    asm volatile("" : "+s"(n));
    return n;
}

/**
 * gate+up e down do MoE W4A16 num lançamento só, com a fila de trabalho comum a todas as ondas.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param b banco de experts MXFP4 (leiaute ladrilho, escalas Delta-E8M0)
 * @param tab TabelaSlots unificada dos M = 4·V tokens
 * @param fila bilhete e contadores, zerados pelo roteador
 * @param x_fp16 ativação FP16 permutada U4 [4·V][OCULTO/8]
 * @param h área de trabalho FP16 [n_compactos][INTER] permutada: saída do gate+up e entrada do down
 * @param y_slot saída F32 [n_compactos][OCULTO] (consumida direto do L2 por hc_combinar_normar_pos_moe_lote_m16)
 * @return void
 * @llmdoc Cada onda tira um bilhete por vez: primeiro os ladrilhos do gate+up, em ordem de slot, depois os do down, de
 *   dois em dois. O bilhete seguinte e os pesos dele são pedidos antes de acabar o atual, inclusive na passagem do gate+up
 *   para o down, e assim a memória não esvazia. O down de um slot espera prontos[s] chegar a todos os ladrilhos do
 *   gate+up. Não há impasse: quem tem bilhete do gate+up já está na placa e nunca espera pelo down. Cada linha de saída
 *   é somada inteira por uma onda, na ordem dos kernels separados (δ = 0). Gate e up dividem o mesmo laço, para o código
 *   ser menor.
 */
template <int V>
__global__ void __launch_bounds__(FormaMoEFundido<V>::ONDAS * 32) moe_fundido_lote_m16(f3moe::BancoExperts b,
                                                                                       const f3moe::TabelaSlots* __restrict__ tab,
                                                                                       FilaMoE* __restrict__ fila,
                                                                                       const uint4* __restrict__ x_fp16,
                                                                                       _Float16* __restrict__ h,
                                                                                       float* __restrict__ y_slot) {
    using Forma = FormaMoEFundido<V>;
    using GeoG = f3moe::Geometria<f3moe::OCULTO, f3moe::INTER, 8>;
    using GeoD = f3moe::Geometria<f3moe::INTER, f3moe::OCULTO, 4>;
    constexpr int NBX = f3moe::OCULTO / 8, NBH = f3moe::INTER / 8, T = GeoG::T, TD = GeoD::T, BT = Forma::BLOCO;
    static_assert(T == 2 * TD, "two down tiles must match one gate tile");
    constexpr uint32_t E32 = uint32_t(f3moe::BYTES_ESCALA / 32), LG = uint32_t(GeoG::N_LAD), LD = uint32_t(GeoD::N_LAD / 2);
    constexpr uint32_t NUM_SB_MOE = (uint32_t(f3moe::N_EXPERTS + 1) * uint32_t(f3moe::BYTES_ESCALA)) / 256u;
    constexpr uint32_t THREADS = uint32_t(Forma::ONDAS) * 32u;

    __shared__ __attribute__((aligned(16))) union {
        uint4 x[Forma::LINHAS_X][NBX];
        uint4 h[Forma::ONDAS][BT][NBH];
    } lds;
    static_assert(sizeof(lds.h) <= sizeof(lds.x), "h must fit in the LDS area of x");

    const CodigoAquecido<Forma::CARGAS_CODIGO> codigo;
    const uint32_t onda = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const auto pedir = [&]() __attribute__((always_inline)) -> uint32_t {
        return lane == 0u ? __hip_atomic_fetch_add(&fila->bilhete, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0u;
    };
    const auto entregar = [&](uint32_t s) __attribute__((always_inline)) {
        if (lane == 0u) __hip_atomic_fetch_add(&fila->prontos[s], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    };
    uint32_t seguinte = pedir();
    const uint32_t slots = __builtin_bit_cast(mxfp4_delta_e8m0::PtrConstU32DeltaE8M0, tab)[0];
    const uint32_t total_g = slots * LG, total = total_g + slots * LD;

    // Trecho de um bilhete: slot, peso (4 KiB por onda) e posição das escalas.
    SlotEscalar<V> prox{};
    uint32_t s_prox = 0u, l_prox = 0u, w32_prox = 0u;
    const uint8_t* w_prox = b.gate_w;
    const auto localizar = [&](uint32_t t) __attribute__((always_inline)) {
        const bool gu = t < total_g;
        const uint32_t i = gu ? t : t - total_g;
        s_prox = gu ? i / LG : i / LD;
        l_prox = gu ? i % LG : i % LD;
        prox = SlotEscalar<V>::ler(tab, s_prox);
        w_prox = (gu ? b.gate_w : b.down_w) + size_t(prox.expert) * f3moe::BYTES_PESO + l_prox * uint32_t(T * 512);
        w32_prox = prox.expert * E32 + l_prox * uint32_t(T);
    };
    uint4 v[T];
    uint32_t e[T];
    mxfp4_delta_e8m0::PrefetchOnda32DeltaE8M0<NUM_SB_MOE, T> pf{};

    for (uint32_t i = threadIdx.x; i < uint32_t(4 * V * NBX); i += THREADS) {
        lds.x[i / uint32_t(NBX)][moe_posicao_lds<8>(i % uint32_t(NBX))] = x_fp16[i];
    }
    uint32_t t = __builtin_amdgcn_readfirstlane(seguinte);
    if (t < total) {
        localizar(t);
        pf = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, T>(t < total_g ? b.gate_s : b.down_s, w32_prox);
#pragma unroll
        for (int q = 0; q < T; ++q) v[q] = f3moe::carregar_peso(w_prox + GeoG::desl_passo(l_prox, q) + lane * 16u);
    }
    __syncthreads();
    codigo.soltar();

    if (t < total_g) {
        const int lado = int(lane & 7u), sub = int(lane >> 3);
        float g[Forma::BLOCOS][BT];
        uint32_t anterior = ~0u;
        SlotEscalar<V> sl = prox;
        uint32_t s = s_prox, l = l_prox, w32 = w32_prox;
#pragma unroll 1
        for (uint32_t meia = 0u;; meia ^= 1u) {
            const bool eh_up = __builtin_amdgcn_readfirstlane(meia) != 0u;
            pf.decodificar_todos(eh_up ? b.up_s : b.gate_s, w32, lane, e);
            bool ha = true;
            const uint8_t* w_seg;
            uint32_t giro_seg;
            if (!eh_up) {
                // O up do mesmo ladrilho; o bilhete seguinte sai agora e só é lido na outra metade.
                seguinte = pedir();
                w_seg = b.up_w + size_t(sl.expert) * f3moe::BYTES_PESO + l * uint32_t(T * 512);
                giro_seg = l;
                pf = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, T>(b.up_s, w32);
            } else {
                // O h do ladrilho anterior já saiu há meio ladrilho: a espera da liberação é curta.
                if (anterior != ~0u) entregar(anterior);
                t = __builtin_amdgcn_readfirstlane(seguinte);
                ha = t < total;
                if (ha) {
                    localizar(t);
                    pf = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, T>(t < total_g ? b.gate_s : b.down_s, w32_prox);
                }
                w_seg = w_prox;
                giro_seg = l_prox;
            }
            const int pos = f3moe::posicao_permutada(int(l) * GeoG::W + sub);
            // Só o conjunto de 3 ou 4 vagas tem slot com mais tokens que o bloco: os pesos ficam nos registradores.
            const int n_total = int(sl.n_tok);
#pragma unroll 1
            for (int bloco = 0; bloco < Forma::BLOCOS && bloco * BT < n_total; ++bloco) {
                const int t0 = bloco * BT;
                const int n = moe_contagem_opaca(min(BT, n_total - t0));
                const bool pede = ha && t0 + BT >= n_total;
                const uint4* xj[BT];
#pragma unroll
                for (int j = 0; j < BT; ++j) {
                    const uint32_t quatro = Forma::BLOCOS > 1 && bloco > 0 ? sl.tok[(BT + j) / 4 % V] : sl.tok[j / 4];
                    xj[j] = &lds.x[(quatro >> (8 * (j & 3))) & uint32_t(Forma::LINHAS_X - 1)][lado];
                }
                float a[BT];
#pragma unroll
                for (int j = 0; j < BT; ++j) a[j] = 0.0f;
#pragma unroll
                for (int q = 0; q < T; ++q) {
                    uint32_t pp[16];
                    f3moe::desquantizar_grupo(v[q], pp);
                    const float f = f3moe::escala_grupo(e[q]);
                    if (pede) v[q] = f3moe::carregar_peso(w_seg + GeoG::desl_passo(giro_seg, q) + lane * 16u);
#pragma unroll
                    for (int j = 0; j < BT; ++j)
                        if (j < n) a[j] = fmaf(moe_produto_grupo_passo<8>(pp, xj[j] + 32 * q), f, a[j]);
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int j = 0; j < BT; ++j) {
                    if (j < n) {
                        const float r = f3moe::somar_grupo<8>(a[j]);
                        float& gj = Forma::BLOCOS > 1 && bloco > 0 ? g[Forma::BLOCOS - 1][j] : g[0][j];
                        if (!eh_up) {
                            gj = r;
                        } else if (lado == 0) {
                            const float vg = gj;
                            h[size_t(sl.base + uint32_t(t0 + j)) * f3moe::INTER + pos] = (_Float16)(vg / (1.0f + expf(-vg)) * r);
                        }
                    }
                }
            }
            if (eh_up) {
                anterior = s;
                if (t >= total_g) break;
                sl = prox;
                s = s_prox;
                l = l_prox;
                w32 = w32_prox;
            }
        }
        entregar(anterior);
    }

    // As ondas do grupo deixam de usar x antes de a LDS receber h.
    asm volatile("" : : : "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" : : : "memory");
    if (t >= total) return;

    const int lado = int(lane & 3u), sub = int(lane >> 2);
    uint32_t carregado = ~0u;
    float cf[BT];
#pragma unroll 1
    for (;;) {
        seguinte = pedir();
        const SlotEscalar<V> sl = prox;
        const uint32_t s = s_prox, l = l_prox;
        const int n_total = int(sl.n_tok);
        // Só espera na troca de slot: todo o gate+up dele tem de estar em h.
        if (carregado / uint32_t(Forma::BLOCOS) != s) {
            while (__hip_atomic_load(&fila->prontos[s], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != LG) __builtin_amdgcn_s_sleep(1);
        }
        pf.decodificar_todos(b.down_s, w32_prox, lane, e);
        t = __builtin_amdgcn_readfirstlane(seguinte);
        const bool ha = t < total;
        if (ha) {
            localizar(t);
            pf = mxfp4_delta_e8m0::preparar_onda32_lote_delta_e8m0<NUM_SB_MOE, T>(b.down_s, w32_prox);
        }
#pragma unroll 1
        for (int bloco = 0; bloco < Forma::BLOCOS && bloco * BT < n_total; ++bloco) {
            const int t0 = bloco * BT;
            const int n = moe_contagem_opaca(min(BT, n_total - t0));
            const bool pede = ha && t0 + BT >= n_total;
            const uint32_t chave = s * uint32_t(Forma::BLOCOS) + uint32_t(bloco);
            if (carregado != chave) {
                carregado = chave;
                const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(sl.base + uint32_t(t0)) * f3moe::INTER);
                for (int k = int(lane); k < n * NBH; k += 32) lds.h[onda][k / NBH][moe_posicao_lds<4>(uint32_t(k % NBH))] = hm[k];
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int j = 0; j < BT; ++j) cf[j] = j < n ? tab->slot[s].coef[t0 + j] : 0.0f;
            }
            float a[2][BT];
#pragma unroll
            for (int j = 0; j < BT; ++j) a[0][j] = a[1][j] = 0.0f;
#pragma unroll
            for (int q = 0; q < T; ++q) {
                uint32_t pd[16];
                f3moe::desquantizar_grupo(v[q], pd);
                const float f = f3moe::escala_grupo(e[q]);
                if (pede) v[q] = f3moe::carregar_peso(w_prox + GeoD::desl_passo(l_prox, q) + lane * 16u);
                const int desl_lds = moe_grupo_lds<4>(q % TD, lado);
#pragma unroll
                for (int j = 0; j < BT; ++j)
                    if (j < n) a[q / TD][j] = fmaf(moe_produto_grupo_passo<4>(pd, &lds.h[onda][j][desl_lds]), f, a[q / TD][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t ln = (2u * l + uint32_t(p)) * uint32_t(GeoD::W) + uint32_t(sub);
#pragma unroll
                for (int j = 0; j < BT; ++j) {
                    if (j < n) {
                        const float val = f3moe::somar_grupo<4>(a[p][j]);
                        if (lado == 0) y_slot[size_t(sl.base + uint32_t(t0 + j)) * f3moe::OCULTO + ln] = cf[j] * val;
                    }
                }
            }
        }
        if (!ha) break;
    }
}

/**
 * Lança os experts do MoE de uma camada: o kernel fundido no Qwen4, os dois separados no Flash-Next.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @tparam Checar função que recebe o nome do lançamento e lança exceção se ele falhou
 * @param fluxo fluxo HIP do passo (ou da captura do grafo)
 * @param banco banco de experts da camada
 * @param arena arena do verify, com a tabela, a divisão do trabalho e x já escritos pelo roteador
 * @param checar conferência chamada depois de cada lançamento
 * @return void
 * @throws std::runtime_error pela conferência, se um lançamento falhar
 */
template <int V, class Checar>
inline void lancar_experts_moe_m16(hipStream_t fluxo, const f3moe::BancoExperts& banco, const ArenaVerifyM16& arena, const Checar& checar) {
    if constexpr (MOE_FUNDIDO) {
        using Forma = FormaMoEFundido<V>;
        hipLaunchKernelGGL((moe_fundido_lote_m16<V>), dim3(Forma::GRADE), dim3(uint32_t(Forma::ONDAS) * 32u), 0, fluxo,
                           banco, arena.moe_tabela, reinterpret_cast<FilaMoE*>(arena.moe_custos), arena.moe_x_fp16, arena.moe_h,
                           arena.moe_y_slot);
        checar("moe_fundido");
    } else {
        hipLaunchKernelGGL((moe_gate_up_hibrido_lote_m16<V>), dim3(GRADE_MOE), dim3(128), 0, fluxo,
                           banco, arena.moe_tabela, arena.moe_custos, arena.moe_x_fp16, arena.moe_h);
        checar("moe_gate_up_hibrido");
        hipLaunchKernelGGL((moe_down_hibrido_lote_m16<V>), dim3(GRADE_MOE), dim3(128), 0, fluxo,
                           banco, arena.moe_tabela, arena.moe_custos, arena.moe_h, arena.moe_y_slot);
        checar("moe_down_hibrido");
    }
}

}  // namespace megakernel::lote_real_m16
