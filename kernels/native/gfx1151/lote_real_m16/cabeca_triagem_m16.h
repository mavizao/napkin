/**
 * Cabeça do alvo no verify M = 4·V, V ∈ 1..4: triagem de 2 bits e refino INT8 exato das linhas que ainda podem ganhar.
 *
 * Responsabilidades:
 * - estimar todos os logits em WMMA com 2 a 4 vagas e no verify de oito tokens; com uma vaga, a triagem é a de dois estágios em VALU;
 * - refinar em VALU (V = 1..2, também no verify de oito tokens) ou em WMMA (V = 3..4) as unidades de duas linhas que passam do corte da
 *   triagem, com a mesma ordem de somas das cabeças inteiras correspondentes;
 * - gravar argmax e verificação MTP a partir da saída do refino ou do sorteio com cortes.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc O corte de cada token é a pontuação exata da linha de maior estimativa, refeita por todo grupo do refino. O refino lê a
 *   `lm_head` INT8 residente; além dela, a cabeça só guarda o plano de 2 bits e a estatística das linhas.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "memoria_m16.h"
#include "densas_hc_m16.h"
#include "aquecer_codigo.h"
#include "cabeca_dois_bits_m16.h"
#include "../amostragem_espalhada_m16.h"
#include "../dimensoes_modelo.h"
#include "../f3_saida/cabeca_w8a16.h"

namespace megakernel::lote_real_m16 {

/** Unidades de duas linhas do vocabulário. */
inline constexpr int CABECA_UNIDADES = dimensoes_modelo::VOCABULARIO / CABECA_LINHAS_COTA;
/** Unidades olhadas por via no refino: cada via tem uma faixa seguida do vocabulário, repartida entre as ondas. */
inline constexpr int CABECA_UNIDADES_VIA = CABECA_UNIDADES / 32;
static_assert(CABECA_UNIDADES_VIA * 32 == CABECA_UNIDADES && f3s::CAB_RU == CABECA_LINHAS_COTA, "one bound per refinement unit");

/** Sorteio das linhas `2 i` e `2 i + 1`, que são sempre do mesmo pedido: a via da metade alta da onda cuida da segunda. */
struct SorteioDoParM16 {
    megakernel::amostragem::SorteioDaLinha base;  ///< sorteio da linha `2 i`, igual em toda a onda

    /** @param metade `0` = linha `2 i`, `1` = linha `2 i + 1` @param token token @return float ruído do token */
    __device__ __forceinline__ float ruido(int metade, uint32_t token) const {
        megakernel::amostragem::SorteioDaLinha s = base;
        s.posicao += uint64_t(metade);
        return megakernel::amostragem::ruido_sorteio(s, token);
    }
    /** @param z logit @param r saída de `ruido` @return float pontuação */
    __device__ __forceinline__ float pontos(float z, float r) const { return megakernel::amostragem::pontos_sorteio(base, z, r); }
};

/** Grupos de 256 threads da triagem em WMMA: três por WGP, que é o que a ativação na LDS deixa. */
inline constexpr uint32_t CABECA_GRUPOS_WMMA = 60u;

/**
 * Triagem de 2 bits por WMMA 16×16×16 INT8, para 2 a 4 vagas e para o verify de oito tokens.
 *
 * @tparam V vagas do conjunto (2..4 -> M = 4·V tokens)
 * @param plano níveis e colunas exatas da `lm_head`
 * @param par estatística, bytes_par_dois_bits(VOCABULARIO)
 * @param colunas colunas exatas
 * @param x ativação BF16 [4·V][OCULTO]
 * @param z janela em desvios-padrão
 * @param linhas donos dos tokens, com um número par de linhas por pedido
 * @param cotas saída [CABECA_UNIDADES][4·V]: maior cota superior de cada par de linhas
 * @param melhor saída [4·V]: `chave << 32 | ~linha` da maior estimativa (começa em `INT32_MIN` nas duas metades; o refino reinicia)
 * @param x_f16 destino opcional [4·V][OCULTO/2] de `x` em pares F16, para o refino em VALU
 * @return void
 * @llmdoc Grade (CABECA_GRUPOS_WMMA) × 256. A mesma conta de cabeca_triagem_valu_m16<M, 2>, com 16 linhas por onda: a via `l` tem os níveis da
 *   linha `l % 16`, metade das colunas em cada metade da onda, e recebe os tokens `2 i + l / 16`. As colunas exatas entram numa
 *   multiplicação BF16. As leituras vão um quarto de ladrilho à frente da conta.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_triagem_wmma_lote_m16(const uint8_t* __restrict__ plano,
                                                                    const ParDoisBitsM16* __restrict__ par,
                                                                    const ColunasCabecaM16* __restrict__ colunas,
                                                                    const uint16_t* __restrict__ x, float z,
                                                                    megakernel::amostragem::LinhasSorteio linhas,
                                                                    float* __restrict__ cotas, long long* __restrict__ melhor,
                                                                    uint32_t* __restrict__ x_f16) {
    static_assert(V >= 2 && V <= VAGAS_MAXIMAS, "cabeca_triagem_wmma_lote_m16: V in 2..4");
    constexpr int M = TOKENS_POR_VAGA * V, M_PARES = M / 2, K = dimensoes_modelo::OCULTO;
    constexpr int NW = CABECA_QUARTETOS / 4;                                 // palavras de 16 colunas em cada leitura de uma linha
    constexpr int PASSOS = 4, PARES_PASSO = 4;                               // 32 leituras por linha, duas a duas entre as metades
    constexpr int LADRILHOS = dimensoes_modelo::VOCABULARIO / 16;
    typedef int v8i32 __attribute__((ext_vector_type(8)));

    alignas(16) __shared__ uint16_t s_x[K / 16][M][8];                       // tokens lado a lado: num bloco por token, a onda bateria nos mesmos bancos
    alignas(16) __shared__ uint16_t s_exato[M][CABECA_EXATAS];
    __shared__ uint32_t s_a[M][8], s_b[M][8];
    __shared__ float s_escala[M], s_norma[M];
    __shared__ int32_t s_total[M];

    const int via = int(threadIdx.x) & 31, onda_local = int(threadIdx.x) >> 5;
    const int l16 = via & 15, metade = via >> 4, r = l16 & 7;
    const int onda = int(blockIdx.x) * 8 + onda_local, ondas = int(gridDim.x) * 8;

    struct Leitura {
        uint4 niveis[PARES_PASSO];
        uint32_t quintas[PARES_PASSO];                                       // só com 80 colunas por leitura
    };
    auto pedir = [&](int ladrilho, int passo, Leitura& f) __attribute__((always_inline)) {
        const size_t bloco = size_t(min(ladrilho, LADRILHOS - 1)) * 2u + size_t(l16 >> 3);   // além do fim relê o último, que não é usado
        const uint8_t* p = plano + bloco * BYTES_BLOCO_CABECA<2> + size_t(passo * 2 * PARES_PASSO + metade) * 16u;
#pragma unroll
        for (int j = 0; j < PARES_PASSO; ++j) {
            f.niveis[j] = f3moe::carregar_peso<true>(p + size_t(r) * 512u + size_t(j) * 32u);
            if constexpr (NW == 5)
                f.quintas[j] = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p + size_t(8 + (r >> 2)) * 512u + size_t(r & 3) * 4u + size_t(j) * 32u));
        }
    };
    const CodigoAquecido<V + 2> codigo;
    Leitura seguinte;
    pedir(onda, 0, seguinte);

    preparar_ativacao_cabeca_m16<M>(x, colunas, x_f16, &s_x[0][0][0], &s_exato[0][0], &s_a[0][0], &s_b[0][0], s_escala, s_norma, s_total,
                                    [](int m, int c) __attribute__((always_inline)) { return ((c >> 4) * M + m) * 8 + ((c & 15) >> 1); });

    codigo.soltar();
    const int token = min(l16, M - 1);
    const auto* px = reinterpret_cast<const f3_gdn::v4i32*>(&s_x[0][token][0]);   // 16 colunas a cada M elementos
    const f3_gdn::v16i16 x_exato = f3_gdn::ler_fragmento(&s_exato[token][0]);
    float escala_x[M_PARES], norma_x[M_PARES];
    int32_t total[M_PARES], bc[M_PARES];
    uint32_t bi[M_PARES];
    SorteioDoParM16 sorteio[M_PARES];
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        escala_x[i] = s_escala[2 * i + metade];
        norma_x[i] = s_norma[2 * i + metade];
        total[i] = s_total[2 * i + metade];
        bc[i] = INT32_MIN;
        bi[i] = UINT32_MAX;
        sorteio[i] = {megakernel::amostragem::sorteio_da_onda(linhas, uint32_t(2 * i))};
    }

    auto outra_metade = [](uint32_t w) __attribute__((always_inline)) { return __builtin_amdgcn_permlanex16(w, w, 0x76543210u, 0xfedcba98u, false, false); };
    // Soma 16 colunas: `w` tem os códigos da linha da via, e `ativacao` tem o token dela.
    auto somar = [&](v8i32 c, uint32_t w, const f3_gdn::v4i32& ativacao) __attribute__((always_inline)) {
        constexpr uint32_t MASCARA = 0x03030303u;
        const f3_gdn::v4i32 codigos = {int(w & MASCARA), int((w >> 2) & MASCARA), int((w >> 4) & MASCARA), int((w >> 6) & MASCARA)};
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ativacao, false, codigos, c, false);
    };

    for (int ladrilho = onda; ladrilho < LADRILHOS; ladrilho += ondas) {
        const uint32_t linha = uint32_t(ladrilho * 16 + l16);
        const uint4 par4 = f3moe::carregar_peso<true>(reinterpret_cast<const uint8_t*>(par + linha));
        const float escala = reinterpret_cast<const float*>(par + dimensoes_modelo::VOCABULARIO)[linha];
        const f3_gdn::v4i32 exatos = f3_gdn::carregar_peso<true>(reinterpret_cast<const f3_gdn::v4i32*>(
            plano + size_t(linha >> 3) * BYTES_BLOCO_CABECA<2> + size_t(LEITURAS_CABECA<2>) * 512u + size_t(r) * 16u));
        v8i32 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int passo = 0; passo < PASSOS; ++passo) {
            const Leitura f = seguinte;
            const bool ultimo = passo + 1 == PASSOS;
            pedir(ultimo ? ladrilho + ondas : ladrilho, ultimo ? 0 : passo + 1, seguinte);
            const auto* pc = px + passo * 2 * PARES_PASSO * NW * M;
#pragma unroll
            for (int j = 0; j < PARES_PASSO; ++j) {
                const uint32_t meus[5] = {f.niveis[j].x, f.niveis[j].y, f.niveis[j].z, f.niveis[j].w, NW == 5 ? f.quintas[j] : 0u};
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    const uint32_t outros = outra_metade(meus[w]);
                    c = somar(c, metade ? outros : meus[w], pc[(2 * j * NW + w) * M]);
                    c = somar(c, metade ? meus[w] : outros, pc[((2 * j + 1) * NW + w) * M]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        const f3_gdn::v8f32 exato = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_exato, f3_gdn::int8_para_bf16(exatos),
                                                                                 f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0});
        const ParDoisBitsM16 p = __builtin_bit_cast(ParDoisBitsM16, par4);
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            const float logit = estimativa_cabeca<2>(p, escala, c[i], total[i], escala_x[i], norma_x[i], exato[i]);
            const float ruido = sorteio[i].ruido(metade, linha);
            const int32_t chave = u6_chave(sorteio[i].pontos(logit, ruido));
            float cota = sorteio[i].pontos(fmaf(z * p.s_rho, norma_x[i], logit), ruido);
            cota = fmaxf(cota, f3s::trocar_xor<1>(cota));
            if ((l16 & 1) == 0) cotas[size_t(linha >> 1) * M + size_t(2 * i + metade)] = cota;
            if (u6_melhor(chave, linha, bc[i], bi[i])) {
                bc[i] = chave;
                bi[i] = linha;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) {
            const int32_t oc = trocar_int_cabeca(bc[i], d);
            const uint32_t oi = uint32_t(trocar_int_cabeca(int32_t(bi[i]), d));
            if (u6_melhor(oc, oi, bc[i], bi[i])) {
                bc[i] = oc;
                bi[i] = oi;
            }
        }
        if (l16 == 0) {
            s_a[2 * i + metade][onda_local] = uint32_t(bc[i]);
            s_b[2 * i + metade][onda_local] = bi[i];
        }
    }
    __syncthreads();
    publicar_melhor_cabeca_m16<M>(&s_a[0][0], &s_b[0][0], melhor);
}

/**
 * Máscara das vias cuja unidade alcança o corte de algum token.
 *
 * @tparam M tokens
 * @param cotas saída da triagem [CABECA_UNIDADES][M]
 * @param unidade unidade desta via, ou negativa para nenhuma
 * @param corte chave do corte de cada token
 * @return uint32_t bit `l` ligado = a unidade da via `l` precisa de refino
 */
template <int M>
__device__ __forceinline__ uint32_t unidades_vivas(const float* __restrict__ cotas, int unidade, const int32_t (&corte)[M]) {
    bool viva = false;
    if (unidade >= 0) {
        const float* c = cotas + size_t(unidade) * M;
#pragma unroll
        for (int m = 0; m < M; ++m) viva |= u6_chave(c[m]) >= corte[m];
    }
    return uint32_t(__ballot(viva));
}

/**
 * Refino INT8 exato por WMMA 16×16×16 BF16→FP32 das unidades vivas da triagem.
 *
 * @tparam V número de vagas do conjunto (3 ou 4)
 * @param peso_int8 global.lm_head.peso INT8 [VOCAB][OCULTO]
 * @param escala global.lm_head.escala FP32 [VOCAB]
 * @param x ativação BF16 direta [4·V][OCULTO]
 * @param linhas donos das linhas, os mesmos da triagem
 * @param cotas saída da triagem [CABECA_UNIDADES][4·V]
 * @param melhor linha de maior estimativa por token [4·V] (reiniciada pelo último bloco)
 * @param parcial scratch [gridDim.x * 4·V] para redução inter-blocos
 * @param ticket contador atômico de último bloco (auto-reiniciado em 0)
 * @param saida destino final ResultadoCabeca [4·V]
 * @return void
 * @llmdoc Grid (CABECA_GRUPOS) × 256. Cada multiplicação junta oito unidades vivas da onda, e a conta de uma linha não depende das
 *   vizinhas: os bits são os de cabeca_faixa_wmma_lote_m16. 0 B de LDS de ativação. A primeira volta do laço dá o corte, e as linhas de cada
 *   volta vão para a L2 de uma vez, antes da conta, que as lê em série.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_refino_wmma_lote_m16(const uint8_t* __restrict__ peso_int8,
                                                                   const float* __restrict__ escala,
                                                                   const uint16_t* __restrict__ x,
                                                                   megakernel::amostragem::LinhasSorteio linhas,
                                                                   const float* __restrict__ cotas,
                                                                   long long* __restrict__ melhor,
                                                                   f3s::ResultadoCabeca* __restrict__ parcial,
                                                                   unsigned int* __restrict__ ticket,
                                                                   f3s::ResultadoCabeca* __restrict__ saida) {
    static_assert(V >= 3 && V <= VAGAS_MAXIMAS, "cabeca_refino_wmma_lote_m16: V in 3..4");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int M_PARES = M / 2;
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int NBLOCOS64 = K / 64;

    __shared__ int32_t lchv[256];
    __shared__ uint32_t lids[256];
    __shared__ int32_t s_corte[M];
    __shared__ bool ultimo;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda_local = tid >> 5;
    const int l16 = lane & 15;
    const int metade = lane >> 4;
    const uint16_t* pa = x + size_t(min(l16, M - 1)) * K;
    const int onda = int(blockIdx.x) * 8 + onda_local;
    const int ondas = int(gridDim.x) * 8;
    const CodigoAquecido<V + 2> codigo;

    int32_t bc[M_PARES];
    uint32_t bi[M_PARES];
    SorteioDoParM16 sorteio[M_PARES];
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
        bc[i] = INT32_MIN;
        bi[i] = UINT32_MAX;
        sorteio[i] = {megakernel::amostragem::sorteio_da_onda(linhas, uint32_t(2 * i))};
    }
    const int8_t* W = reinterpret_cast<const int8_t*>(peso_int8);
    auto perm_c = [](const f3_gdn::v4i32& v) {
        f3_gdn::v4i32 o;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o[i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);
        return o;
    };
    // Pontuações exatas de 16 linhas, uma por via da metade: a via devolve os tokens `2 i + metade` e guarda os melhores.
    auto refinar = [&](uint32_t linha, int32_t (&chaves)[M_PARES]) {
        const int8_t* pl = W + size_t(linha) * K + 32 * metade;
        uint32_t trazida[K / 256];                           // metade das linhas de cache da linha, uma sim e outra não
#pragma unroll
        for (int i = 0; i < K / 256; ++i) trazida[i] = *reinterpret_cast<const uint32_t*>(pl + 96 * metade + 256 * i);
        const auto* p64_ini = reinterpret_cast<const f3_gdn::v4i32*>(pl);
        f3_gdn::v4i32 m0 = f3_gdn::carregar_peso<false>(p64_ini + 0);
        f3_gdn::v4i32 m1 = f3_gdn::carregar_peso<false>(p64_ini + 1);
        f3_gdn::v8f32 acc = f3_gdn::v8f32{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int g64 = 0; g64 < NBLOCOS64; ++g64) {
            const f3_gdn::v4i32 c0 = m0;
            const f3_gdn::v4i32 c1 = m1;
            if (g64 + 1 < NBLOCOS64) {
                const auto* p64 = reinterpret_cast<const f3_gdn::v4i32*>(pl + (g64 + 1) * 64);
                m0 = f3_gdn::carregar_peso<false>(p64 + 0);
                m1 = f3_gdn::carregar_peso<false>(p64 + 1);
            }
            const int kf = g64 * 64;
            const f3_gdn::v4i32 o0 = perm_c(c0), o1 = perm_c(c1);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pa + kf + 0),
                                                             f3_gdn::int8_para_bf16(metade ? o0 : c0), acc);
            __builtin_amdgcn_sched_barrier(0);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pa + kf + 16),
                                                             f3_gdn::int8_para_bf16(metade ? o1 : c1), acc);
            __builtin_amdgcn_sched_barrier(0);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pa + kf + 32),
                                                             f3_gdn::int8_para_bf16(metade ? c0 : o0), acc);
            __builtin_amdgcn_sched_barrier(0);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(f3_gdn::ler_fragmento(pa + kf + 48),
                                                             f3_gdn::int8_para_bf16(metade ? c1 : o1), acc);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i = 0; i < K / 256; ++i) asm volatile("" : : "v"(trazida[i]));
        const float esc = escala[linha];
#pragma unroll
        for (int i = 0; i < M_PARES; ++i) {
            chaves[i] = u6_chave(sorteio[i].pontos(acc[i] * esc, sorteio[i].ruido(metade, linha)));
            if (u6_melhor(chaves[i], linha, bc[i], bi[i])) {
                bc[i] = chaves[i];
                bi[i] = linha;
            }
        }
    };

    int32_t corte[M], chaves[M_PARES];
    int fila[8] = {0, 0, 0, 0, 0, 0, 0, 0};                  // unidades vivas à espera, iguais em toda a onda
    int atual = 0, proxima = onda;
    uint32_t mascara = 0u;
#pragma unroll 1
    for (bool cortado = false, fim = false; !fim; cortado = true) {
        uint32_t linha = 0u;
        bool calcula = onda_local == 0;
        if (!cortado) {                                      // a via `l16` refaz a melhor linha do token `l16`
            linha = linha_da_triagem(melhor, min(l16, M - 1));
        } else {
            int n = 0;
            while (n < 8) {
                if (mascara == 0u) {
                    fim = proxima >= CABECA_UNIDADES_VIA;
                    if (fim) break;
                    atual = proxima;
                    proxima += ondas;
                    mascara = unidades_vivas<M>(cotas, lane * CABECA_UNIDADES_VIA + atual, corte);
                    continue;
                }
                const int b = __builtin_ctz(mascara);
                mascara &= mascara - 1u;
#pragma unroll
                for (int i = 0; i < 8; ++i) fila[i] = (i == n) ? b * CABECA_UNIDADES_VIA + atual : fila[i];
                ++n;
            }
            int unidade = fila[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) unidade = (i < n && (l16 >> 1) == i) ? fila[i] : unidade;
            linha = uint32_t(unidade * CABECA_LINHAS_COTA + (l16 & 1));
            calcula = n > 0;
        }
        if (calcula) refinar(linha, chaves);
        if (!cortado) {
            codigo.soltar();
#pragma unroll
            for (int i = 0; i < M_PARES; ++i) {
                if (onda_local == 0 && l16 == 2 * i + metade) s_corte[l16] = chaves[i];
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < M; ++m) corte[m] = s_corte[m];
        }
    }

    // Redução intra-wave nas 16 lanes l16 e depois nas 8 waves do bloco.
#pragma unroll
    for (int i = 0; i < M_PARES; ++i) {
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) {
            const int32_t oc = __shfl_xor(bc[i], d, 32);
            const uint32_t oi = __shfl_xor(bi[i], d, 32);
            if (u6_melhor(oc, oi, bc[i], bi[i])) {
                bc[i] = oc;
                bi[i] = oi;
            }
        }
        if (l16 == 0) {
            const int m = 2 * i + metade;
            lchv[onda_local * M + m] = bc[i];
            lids[onda_local * M + m] = bi[i];
        }
    }
    __syncthreads();

    if (tid < M) {
        int32_t fc = INT32_MIN;
        uint32_t fi = UINT32_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int32_t k = lchv[w * M + tid];
            const uint32_t id = lids[w * M + tid];
            if (u6_melhor(k, id, fc, fi)) {
                fc = k;
                fi = id;
            }
        }
        parcial[int(blockIdx.x) * M + tid] = {fc, fi};
    }

    if (!f3s::ultimo_bloco(ticket, &ultimo)) return;

    // Último bloco: 16 threads por linha m (16 × M <= 256) reduzem todos os blocos da grade com leitura coerente.
    constexpr int POR_M = 16;
    const int mm = tid >> 4;
    const int fat = tid & 15;
    int32_t rc = INT32_MIN;
    uint32_t ri = UINT32_MAX;
    if (mm < M) {
        for (int b = fat; b < int(gridDim.x); b += POR_M) {
            const f3s::ResultadoCabeca* p = parcial + b * M + mm;
            const int32_t kc = f3s::ler_coerente(&p->chave);
            const uint32_t ki = f3s::ler_coerente(&p->id);
            if (u6_melhor(kc, ki, rc, ri)) {
                rc = kc;
                ri = ki;
            }
        }
    }
    lchv[tid] = rc;
    lids[tid] = ri;
    __syncthreads();
    if (tid < M) {
        int32_t fc = INT32_MIN;
        uint32_t fi = UINT32_MAX;
#pragma unroll
        for (int s = 0; s < POR_M; ++s) {
            const int32_t k = lchv[tid * POR_M + s];
            const uint32_t id = lids[tid * POR_M + s];
            if (u6_melhor(k, id, fc, fi)) {
                fc = k;
                fi = id;
            }
        }
        saida[tid] = {fc, fi};
    }
    if (tid < 2 * M) reinterpret_cast<int32_t*>(melhor)[tid] = INT32_MIN;
}

/**
 * Refino INT8 exato em VALU (dot2 F16->FP32) das unidades vivas da triagem, sem LDS de ativação.
 *
 * @tparam V número de vagas do conjunto (1 ou 2 -> M = 4 ou 8)
 * @param peso_int8 global.lm_head.peso INT8 [VOCAB][OCULTO]
 * @param escala global.lm_head.escala FP32 [VOCAB]
 * @param x_f16 ativação F16 permutada SUB = 32 [4·V][OCULTO/2] gravada pela triagem
 * @param linhas donos das linhas, os mesmos da triagem
 * @param cotas saída da triagem [CABECA_UNIDADES][4·V]
 * @param melhor linha de maior estimativa por token [4·V] (reiniciada pelo último bloco)
 * @param parcial scratch [gridDim.x * 4·V] para redução inter-blocos
 * @param ticket contador atômico de último bloco (auto-reiniciado em 0)
 * @param saida destino final ResultadoCabeca [4·V]
 * @return void
 * @llmdoc Grid (CABECA_GRUPOS) × 256. Cada via soma fatias de 32 colunas em ordem crescente, e a borboleta junta as fatias. A primeira volta do
 *   laço dá o corte, e a unidade de cada volta vai para a L2 de uma vez, antes da conta, que a lê em série.
 */
template <int V>
__global__ void __launch_bounds__(256) cabeca_refino_valu_lote_m16(const uint8_t* __restrict__ peso_int8,
                                                                   const float* __restrict__ escala,
                                                                   const uint32_t* __restrict__ x_f16,
                                                                   megakernel::amostragem::LinhasSorteio linhas,
                                                                   const float* __restrict__ cotas,
                                                                   long long* __restrict__ melhor,
                                                                   f3s::ResultadoCabeca* __restrict__ parcial,
                                                                   unsigned int* __restrict__ ticket,
                                                                   f3s::ResultadoCabeca* __restrict__ saida) {
    static_assert(V >= 1 && V <= 2, "cabeca_refino_valu_lote_m16: V in 1..2");
    constexpr int M = TOKENS_POR_VAGA * V;
    constexpr int K = dimensoes_modelo::OCULTO;
    constexpr int V_BORB = f3s::CAB_RU * M;
    constexpr int FPL = K / 32;
    constexpr int NC = f3s::CAB_RU * FPL;
    constexpr int NL = NC / f3s::ONDA;
    static_assert(K % 32 == 0 && NC % f3s::ONDA == 0, "a unit must cover whole wave32 loads");

    __shared__ int32_t s_corte[M];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int onda_local = tid >> 5;
    const int onda = int(blockIdx.x) * f3s::CAB_ONDAS_BLOCO + onda_local;
    const int ondas = int(gridDim.x) * f3s::CAB_ONDAS_BLOCO;
    const int idx = f3s::indice_borboleta<V_BORB>(lane);
    const int r = idx / M;
    const int m = idx - r * M;
    const megakernel::amostragem::SorteioDaLinha sorteio = linhas.sorteio(uint32_t(m));
    const CodigoAquecido<3> codigo;

    int32_t chv[1] = {INT32_MIN};
    uint32_t ids[1] = {0xFFFFFFFFu};

    // Pontuação exata da linha `r` da unidade com o token `m` desta via; guarda a melhor.
    auto refinar = [&](int unidade) {
        const int base = unidade * f3s::CAB_RU;
        const uint8_t* pw = peso_int8 + size_t(base) * size_t(K);
        const uint32_t trazida[2] = {*reinterpret_cast<const uint32_t*>(pw + size_t(lane) * 128u),
                                     *reinterpret_cast<const uint32_t*>(pw + size_t(min(lane + 32, K / 64 - 1)) * 128u)};
        auto ler = [&](int c, uint4 (&w)[2]) {
            const uint4* p = reinterpret_cast<const uint4*>(pw + size_t(c) * 32u);
            w[0] = p[0];
            w[1] = p[1];
        };
        float acc[V_BORB];
#pragma unroll
        for (int j = 0; j < V_BORB; ++j) acc[j] = 0.0f;
        uint4 prox[2];
        ler(lane, prox);
#pragma unroll 1
        for (int i = 0; i < NL; ++i) {
            const uint4 w0 = prox[0], w1 = prox[1];
            if (i + 1 < NL) ler(lane + f3s::ONDA * (i + 1), prox);
            const int c = lane + f3s::ONDA * i;
            const int rr = c / FPL;
            const int kc = c - rr * FPL;
            const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            f3s::meio2 wq[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) f3s::int8x4_para_meio2(w[j], wq[2 * j], wq[2 * j + 1]);
#pragma unroll
            for (int mm = 0; mm < M; ++mm) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + size_t(mm) * size_t(K / 2)) + kc;
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 xv = xp[j * (K / 32)];
                    p = f3s::dot2(wq[4 * j + 0], f3s::como_meio2(xv.x), p);
                    p = f3s::dot2(wq[4 * j + 1], f3s::como_meio2(xv.y), p);
                    p = f3s::dot2(wq[4 * j + 2], f3s::como_meio2(xv.z), p);
                    p = f3s::dot2(wq[4 * j + 3], f3s::como_meio2(xv.w), p);
                }
#pragma unroll
                for (int q = 0; q < f3s::CAB_RU; ++q) acc[q * M + mm] = (rr == q) ? acc[q * M + mm] + p : acc[q * M + mm];
                if ((mm & 3) == 3) __builtin_amdgcn_sched_barrier(0);   // sem ela, a ativação de todos os tokens entra junta em registradores
            }
        }
        asm volatile("" : : "v"(trazida[0]), "v"(trazida[1]));
        f3s::reduzir_borboleta<V_BORB>(acc, lane);
        const uint32_t n = uint32_t(base + r);
        const int32_t chave = u6_chave(megakernel::amostragem::pontos_sorteio(sorteio, acc[0] * escala[n],
                                                                             megakernel::amostragem::ruido_sorteio(sorteio, n)));
        f3s::inserir_topk<1>(chv, ids, chave, n);
        return chave;
    };

    int32_t corte[M];
    int atual = 0, proxima = onda;
    uint32_t mascara = 0u;
#pragma unroll 1
    for (bool cortado = false, fim = false; !fim; cortado = true) {
        uint32_t linha = 0u;
        bool calcula = onda_local < M;
        if (!cortado) {                                      // cada onda do grupo refaz a unidade da melhor linha de um token
            linha = __builtin_amdgcn_readfirstlane(linha_da_triagem(melhor, min(onda_local, M - 1)));
        } else {
            while (mascara == 0u && proxima < CABECA_UNIDADES_VIA) {
                atual = proxima;
                proxima += ondas;
                mascara = unidades_vivas<M>(cotas, lane * CABECA_UNIDADES_VIA + atual, corte);
            }
            calcula = mascara != 0u;
            fim = !calcula;
            if (calcula) linha = uint32_t(__builtin_ctz(mascara) * CABECA_UNIDADES_VIA + atual) * uint32_t(f3s::CAB_RU);
            mascara &= mascara - 1u;
        }
        const int32_t chave = calcula ? refinar(int(linha) / f3s::CAB_RU) : INT32_MIN;
        if (!cortado) {
            codigo.soltar();
            if (calcula && m == onda_local && r == int(linha % uint32_t(f3s::CAB_RU))) s_corte[m] = chave;
            __syncthreads();
#pragma unroll
            for (int mm = 0; mm < M; ++mm) corte[mm] = s_corte[mm];
        }
    }

    const bool unica = (lane & ((f3s::ONDA / V_BORB) - 1)) == 0;
    const bool fim = f3s::juntar_topk<M, 1>(chv, ids, m, unica, parcial, ticket, saida);
    if (fim && tid < 2 * M) reinterpret_cast<int32_t*>(melhor)[tid] = INT32_MIN;
}

/**
 * Grava argmax e verificação MTP (T = 4) de cada vaga a partir dos resultados do refino da cabeça.
 *
 * @tparam V número de vagas do conjunto (1..4)
 * @param banco ponteiros das vagas (token_entrada, argmax, mtp_tokens, mtp_num_bonus, mtp_proximo_token)
 * @param saida resultados [4·V] produzidos por cabeca_refino_valu_lote_m16<V> ou cabeca_refino_wmma_lote_m16<V>
 * @param resumo_dev opcional [V][9] (argmax[4], num_bonus, mtp_tokens[4]) para leitura D2H única de 36 B por vaga
 * @return void
 * @llmdoc Grid (V) × 32 (1 wave por vaga). A proposta da posição p + 1 vale se for igual ao argmax da posição p. mtp_tokens
 *   recebe os argmax até a primeira diferença, inclusive, e -1 depois dela; a última posição só recebe o seu argmax se todas
 *   as propostas valerem. mtp_num_bonus é o índice do último token gravado, e mtp_proximo_token é esse token.
 */
template <int V>
__global__ void __launch_bounds__(32) argmax_verificar_mtp_triagem_lote_m16(
    BancoVagasVerifyM16<V> banco,
    const f3s::ResultadoCabeca* __restrict__ saida,
    int32_t* __restrict__ resumo_dev = nullptr) {
    const uint32_t v = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(TOKENS_POR_VAGA)) {
        const f3s::ResultadoCabeca r = saida[v * uint32_t(TOKENS_POR_VAGA) + lane];
        banco.vagas[v].argmax[lane] = u6_coluna_finita(r.chave, r.id);
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.vagas[v].token_entrada;
        int32_t* out = banco.vagas[v].mtp_tokens;
        int32_t argm[TOKENS_POR_VAGA];
        for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) {
            const f3s::ResultadoCabeca r = saida[v * uint32_t(TOKENS_POR_VAGA) + p];
            argm[p] = u6_coluna_finita(r.chave, r.id);
        }
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        int32_t saidas[TOKENS_POR_VAGA];
        for (uint32_t pos = 0u; pos + 1u < uint32_t(TOKENS_POR_VAGA); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = argm[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
            saidas[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = argm[TOKENS_POR_VAGA - 1u];
            ++bonus_idx;
        }
        out[TOKENS_POR_VAGA - 1u] = bonus;
        saidas[TOKENS_POR_VAGA - 1u] = bonus;
        banco.vagas[v].mtp_num_bonus[0] = bonus_idx;
        banco.vagas[v].mtp_proximo_token[0] = saidas[bonus_idx];
        if (resumo_dev) {
            int32_t* r = resumo_dev + size_t(v) * 9u;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[p] = argm[p];
            r[4] = bonus_idx;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[5u + p] = saidas[p];
        }
    }
}

/**
 * Consolida os tokens amostrados/verificados `[4*V]` nas saídas padrão do verify (`argmax`, `mtp_tokens`,
 * `mtp_num_bonus`, `mtp_proximo_token` e `resumo_dev`), mantendo `CORPO64`, `publicar-m4` e rollback 100% compatíveis.
 *
 * @tparam V número de vagas do conjunto (`1..4`)
 * @param banco ponteiros das vagas
 * @param saida_tokens tokens `[4*V]` produzidos por `sorteio_escolher_m16`
 * @param resumo_dev opcional `[V][9]` para leitura D2H única de 36 B por vaga
 * @return void
 * @llmdoc Grid `(V) × 32`. Preserva integralmente o contrato downstream de `argmax_verificar_mtp_triagem_lote_m16<V>`.
 */
template <int V>
__global__ void __launch_bounds__(32) consolidar_verificar_estocastico_lote_m16(
    BancoVagasVerifyM16<V> banco,
    const int32_t* __restrict__ saida_tokens,
    int32_t* __restrict__ resumo_dev = nullptr) {
    const uint32_t v = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane < uint32_t(TOKENS_POR_VAGA)) {
        banco.vagas[v].argmax[lane] = saida_tokens[v * uint32_t(TOKENS_POR_VAGA) + lane];
    }
    if (lane == 0u) {
        const int32_t* entrada = banco.vagas[v].token_entrada;
        int32_t* out = banco.vagas[v].mtp_tokens;
        int32_t argm[TOKENS_POR_VAGA];
        for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) {
            argm[p] = saida_tokens[v * uint32_t(TOKENS_POR_VAGA) + p];
        }
        bool rejeitado = false;
        int32_t bonus_idx = -1;
        int32_t saidas[TOKENS_POR_VAGA];
        for (uint32_t pos = 0u; pos + 1u < uint32_t(TOKENS_POR_VAGA); ++pos) {
            int32_t alvo = -1;
            if (!rejeitado) {
                const int32_t draft = entrada[pos + 1u];
                alvo = argm[pos];
                if (draft != alvo) rejeitado = true;
                ++bonus_idx;
            }
            out[pos] = alvo;
            saidas[pos] = alvo;
        }
        int32_t bonus = -1;
        if (!rejeitado) {
            bonus = argm[TOKENS_POR_VAGA - 1u];
            ++bonus_idx;
        }
        out[TOKENS_POR_VAGA - 1u] = bonus;
        saidas[TOKENS_POR_VAGA - 1u] = bonus;
        banco.vagas[v].mtp_num_bonus[0] = bonus_idx;
        banco.vagas[v].mtp_proximo_token[0] = saidas[bonus_idx];
        if (resumo_dev) {
            int32_t* r = resumo_dev + size_t(v) * 9u;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[p] = argm[p];
            r[4] = bonus_idx;
            for (uint32_t p = 0u; p < uint32_t(TOKENS_POR_VAGA); ++p) r[5u + p] = saidas[p];
        }
    }
}

}  // namespace megakernel::lote_real_m16
