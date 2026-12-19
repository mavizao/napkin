// MoE W8A16 INT8 por canal do gfx1151 (PORTE-395 MOE-W8): gate+up com SiLU·mul e down dos experts do MTP, que a F1
// grava pela regra int8_canal/v2 (quantizar_int8_por_canal da F5), em wave32, sem MFMA e sem WMMA (slots com
// n_tok ≤ 8, decode do MTP).
//
// Responsabilidades:
// - gate+up: g = GS[e][n]·Σ_k q_gate[e][n][k]·x[tok][k], idem u (a conta e a ordem de soma do GEMV
//   f3_gdn::gemv_w8a16_onda_escrita, K = 2560, com gate e up na mesma passada), h[base + j][n] =
//   BF16 RNE(g/(1 + expf(−g))·u), por item (slot, pedaço de linhas) com passo P;
// - down: y_slot[base + j][n] = coef_j·(DS[e][n]·Σ_k q_down[e][n][k]·h[base + j][k]), K = 640 = 40 pedaços de 16 B
//   (a lane l soma o pedaço l e, com l < 8, o pedaço l + 32), soma entre lanes por f3_gdn::somar_onda;
// - nos dois: itens da CTA no mesmo slot agrupados (ativação na LDS uma vez por grupo) e linhas em lotes por wave
//   com as cargas do lote em voo juntas (W8_RL_GATE_UP, W8_RL_DOWN), sem mudar a conta de nenhuma linha.
//
// Leiautes: peso INT8 [513][N][K] natural (linha-maior, o que o quantizar_int8_por_canal devolve), escala F32
// [513][N]; o expert 512 é o shared_expert. x BF16 [M][2560]; h BF16 [M·11][640] em ordem natural (linhas
// compactas da tabela de slots); y_slot F32 [M·11][2560].
//
// @package megakernel.native.gfx1151.f3_moe
// @llmdoc Device só, sem __shared__ e sem instrumentação: a LDS vem por argumento (a arena LDS-UNICA no core, um
//   __shared__ do kernel na prova isolada) e a partição (p, P) também, para o core (moe_w8a16.h, tarefas 43/45 do
//   persistente) e a primitiva isolada (integ/prova_integ_moe_w8.hip) chamarem as mesmas funções. A ordem de soma
//   em k é fixa por (lane, pedaço de 16 B), sem atomic: o resultado de cada linha não depende de P nem de TAMANHO.
//   Contrato numérico em docs/PORTE-GFX1151-STUBS.md §9.moe-w8. O W8_JA = 4 atende também a cabeça podada do draft
//   em lote real do persistente (propriedade do modelo, ligada no Qwen3.8-Flash-Next); o static_assert que o exige é
//   verdadeiro em qualquer modelo e não gera código, por isso vale também na DLL, que não tem lote real.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "moe_w4a16_device.h"
#include "../f3_gdn/gdn_w8a16.h"

namespace f3moe {

constexpr int W8_M_MAX = 8;   // só o caminho VALU (n_tok ≤ 8)
constexpr int W8_JA = 4;      // tokens de x por passada na LDS (gate+up): até 3 na arena + 1 na FOLHA
// Vale em todos os modelos; quem depende dele é a cabeça podada do draft em lote real do persistente (V ≤ 4).
static_assert(W8_JA >= 4, "B7.4 draft lote real (V <= 4): exige W8_JA >= 4 para leitura única no shared_expert");
constexpr int W8_LDS_GATE_UP = (W8_JA > 3 ? 3 : W8_JA) * OCULTO * 2;    // bytes na arena LDS-UNICA (até 3 linhas)
constexpr int W8_LDS_GATE_UP_FOLHA = (W8_JA > 3 ? (W8_JA - 3) : 0) * OCULTO * 2;  // 4ª linha na FOLHA
constexpr int W8_LDS_DOWN = W8_M_MAX * INTER * 2;     // bytes de LDS do down
// Linhas por wave com as cargas em voo juntas. Os tamanhos são os que mantêm os registradores de cada função MoE W8
// (mw8_*) dentro dos da produção: registrador a mais numa delas muda a alocação do `persistente` que as chama
// (IPRA: a máscara de registradores destruídos pela chamada vem do uso real da função), e o lote de 8 do down da
// drafts-r1 levou o spill de SGPR do `persistente` de 237 a 260.
constexpr int W8_RL_GATE_UP = 1;  // gate+up (5 KB por linha): 1, só o agrupamento por slot
constexpr int W8_RL_DOWN = 4;     // down com MC = 1 (640 B por linha); MC 4 e 8 ficam com 1
static_assert(OCULTO % 512 == 0, "gate+up W8: K múltiplo de 512 (gemv_w8a16_onda_escrita)");
static_assert(INTER % 16 == 0 && INTER / 16 <= 64, "down W8: até 2 pedaços de 16 B por lane");

/**
 * Valor uniforme da wave (campo da tabela de slots ou índice da wave) em SGPR.
 *
 * @param v valor lido por todas as lanes do mesmo endereço
 * @return o valor da primeira lane ativa
 * @llmdoc Sem ele o expert e a base do slot ficam em VGPR e cada carga do peso pede um endereço de 64 bits em VGPR.
 */
__device__ __forceinline__ uint32_t w8_uniforme(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }

/**
 * Gate+up de RL linhas do expert (as cargas das RL linhas em voo juntas) para J tokens de x já na LDS
 * (BF16 [J][2560]) e gravação de h.
 *
 * @tparam J tokens desta passada (1..W8_JA)
 * @tparam RL linhas do lote
 * @param gw peso INT8 do gate do expert [640][2560]
 * @param gs escala F32 do gate do expert [640]
 * @param uw peso INT8 do up do expert
 * @param us escala F32 do up do expert
 * @param xl x dos J tokens na LDS
 * @param ln linha de cada posição (0..639; 0 nas posições fora do grupo)
 * @param ok a posição grava h
 * @param h h BF16 [M·11][640]
 * @param linha0 linha compacta do primeiro token da passada
 * @return void
 * @llmdoc A conta do f3_gdn::gemv_w8a16_onda_escrita (R = 1) para gate e up na mesma passada, com o x de cada pedaço
 *   lido da LDS uma vez para todas as linhas. A ordem de soma de cada acumulador (linha r, token m) é a do GEMV da
 *   F3-GDN (pedaço g·32 + lane crescente, elemento crescente, FMA FP32; borboleta de somar_onda; escala depois), a
 *   mesma de uma linha sozinha: o lote só intercala as linhas, então g e u têm os mesmos bits. Os 5 pedaços de 16 B
 *   por lane passam num laço de verdade (unroll 1) com as cargas 2 pedaços adiante (4·RL a 6·RL cargas b128 em voo
 *   por lane): com os 5 pedaços desenrolados o compilador antecipava a extração dos bytes de todos e passava dos VGPR
 *   que a ABI não manda salvar (salvamento no prólogo do corpo). Posição fora (ok falso) lê a linha 0 e não grava.
 *   A lane 0 grava h = BF16 RNE(g/(1 + expf(−g))·u).
 */
/**
 * Gate+up de RL linhas do expert (as cargas das RL linhas em voo juntas) para J tokens de x já na LDS
 * (linhas 0..2 na arena e linha 3 opcional na FOLHA) e gravação de h.
 *
 * @tparam J tokens desta passada (1..W8_JA)
 * @tparam RL linhas do lote
 * @param gw peso INT8 do gate do expert [INTER][OCULTO]
 * @param gs escala F32 do gate do expert [INTER]
 * @param uw peso INT8 do up do expert
 * @param us escala F32 do up do expert
 * @param xl ponteiro de LDS de cada linha m (0..J-1)
 * @param ln linha de cada posição (0..INTER-1; 0 nas posições fora do grupo)
 * @param ok a posição grava h
 * @param h h BF16 [M·LINHAS_TOKEN][INTER]
 * @param linha0 linha compacta do primeiro token da passada
 * @return void
 * @llmdoc A2.4: com J = 4 (W8_JA = 4), elimina a 2ª passada sobre os pesos em n_tok = 4 (shared_expert em M4)
 *   carregando px em pares de até 2 tokens por vez quando J > 3 para preservar VGPRs sem spill (mesma ordem fmaf, δ = 0).
 */
template <int J, int RL>
__device__ __forceinline__ void w8_linhas_gate_up(const int8_t* gw, const float* gs, const int8_t* uw, const float* us,
                                                  const uint16_t* const (&xl)[J], const int (&ln)[RL], const bool (&ok)[RL],
                                                  uint16_t* h, uint32_t linha0) {
    constexpr int G = OCULTO / 512;  // pedaços de 512 B por linha (16 B por lane)
    static_assert(G >= 2, "cargas 2 pedaços adiante");
    const int lane = threadIdx.x & 31;
    const ::f3_gdn::v4i32* lg[RL];
    const ::f3_gdn::v4i32* lu[RL];
    ::f3_gdn::v4i32 g0[RL], u0[RL], g1[RL], u1[RL];
    float ag[RL][J], au[RL][J];
#pragma unroll
    for (int r = 0; r < RL; ++r) {
        lg[r] = reinterpret_cast<const ::f3_gdn::v4i32*>(gw + size_t(ln[r]) * OCULTO);
        lu[r] = reinterpret_cast<const ::f3_gdn::v4i32*>(uw + size_t(ln[r]) * OCULTO);
        g0[r] = ::f3_gdn::carregar_peso(lg[r] + lane);
        u0[r] = ::f3_gdn::carregar_peso(lu[r] + lane);
    }
#pragma unroll
    for (int r = 0; r < RL; ++r) {
        g1[r] = ::f3_gdn::carregar_peso(lg[r] + 32 + lane);
        u1[r] = ::f3_gdn::carregar_peso(lu[r] + 32 + lane);
#pragma unroll
        for (int m = 0; m < J; ++m) ag[r][m] = au[r][m] = 0.f;
    }
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        ::f3_gdn::v4i32 wg[RL], wu[RL];
#pragma unroll
        for (int r = 0; r < RL; ++r) {
            ::f3_gdn::v4i32 g2 = {0, 0, 0, 0}, u2 = {0, 0, 0, 0};
            if (g + 2 < G) {
                g2 = ::f3_gdn::carregar_peso(lg[r] + (g + 2) * 32 + lane);
                u2 = ::f3_gdn::carregar_peso(lu[r] + (g + 2) * 32 + lane);
            }
            wg[r] = g0[r]; wu[r] = u0[r];
            g0[r] = g1[r]; u0[r] = u1[r]; g1[r] = g2; u1[r] = u2;
        }
        const int k0 = (g * 32 + lane) * 16;
        if constexpr (J <= 3) {
            uint32_t px[J][8];
#pragma unroll
            for (int m = 0; m < J; ++m) {
                const uint4* q = reinterpret_cast<const uint4*>(xl[m] + k0);
                const uint4 a = q[0], b = q[1];
                px[m][0] = a.x; px[m][1] = a.y; px[m][2] = a.z; px[m][3] = a.w;
                px[m][4] = b.x; px[m][5] = b.y; px[m][6] = b.z; px[m][7] = b.w;
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const float fg = float(int32_t(uint32_t(wg[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                    const float fu = float(int32_t(uint32_t(wu[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll
                    for (int m = 0; m < J; ++m) {
                        const float xf = j & 1 ? __uint_as_float(px[m][j >> 1] & 0xFFFF0000u)
                                               : __uint_as_float(px[m][j >> 1] << 16);
                        ag[r][m] = __builtin_fmaf(fg, xf, ag[r][m]);
                        au[r][m] = __builtin_fmaf(fu, xf, au[r][m]);
                    }
                }
            }
        } else {
            // J = 4: processa 2 tokens por vez mantendo wg/wu em registrador (16 VGPRs de px em vez de 32; δ = 0)
#pragma unroll
            for (int m0 = 0; m0 < J; m0 += 2) {
                uint32_t px[2][8];
#pragma unroll
                for (int dm = 0; dm < 2; ++dm) {
                    const uint4* q = reinterpret_cast<const uint4*>(xl[m0 + dm] + k0);
                    const uint4 a = q[0], b = q[1];
                    px[dm][0] = a.x; px[dm][1] = a.y; px[dm][2] = a.z; px[dm][3] = a.w;
                    px[dm][4] = b.x; px[dm][5] = b.y; px[dm][6] = b.z; px[dm][7] = b.w;
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) {
#pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        const float fg = float(int32_t(uint32_t(wg[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                        const float fu = float(int32_t(uint32_t(wu[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
#pragma unroll
                        for (int dm = 0; dm < 2; ++dm) {
                            const float xf = j & 1 ? __uint_as_float(px[dm][j >> 1] & 0xFFFF0000u)
                                                   : __uint_as_float(px[dm][j >> 1] << 16);
                            ag[r][m0 + dm] = __builtin_fmaf(fg, xf, ag[r][m0 + dm]);
                            au[r][m0 + dm] = __builtin_fmaf(fu, xf, au[r][m0 + dm]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RL; ++r) {
        const float eg = gs[ln[r]], eu = us[ln[r]];
#pragma unroll
        for (int m = 0; m < J; ++m) {
            const float gv = ::f3_gdn::somar_onda(ag[r][m]) * eg;
            const float uv = ::f3_gdn::somar_onda(au[r][m]) * eu;
            if (ok[r] && lane == 0)
                h[size_t(linha0 + m) * INTER + ln[r]] = ::f3_gdn::f32_para_bf16(gv / (1.f + expf(-gv)) * uv);
        }
    }
}

/**
 * Linhas (por wave) do lote [r0, r0 + RL) de um grupo de itens da CTA no mesmo slot.
 *
 * @tparam RL linhas do lote
 * @tparam LIM linhas da matriz (INTER no gate+up, OCULTO no down)
 * @param r0 primeira linha do lote na lista do grupo (j = k·tpw + it: item k do grupo, linha it do item)
 * @param R linhas do grupo por wave (itens do grupo · tpw)
 * @param cc0 pedaço do slot do 1º item do grupo (os seguintes são cc0 + k·P)
 * @param P passo entre itens
 * @param tpw linhas por wave e item
 * @param onda wave da CTA
 * @param ln saída: linha de cada posição do lote (0 nas posições fora, para a carga ficar dentro do banco)
 * @param ok saída: a posição é uma linha do grupo dentro da matriz
 * @return void
 * @llmdoc A linha da posição j é a mesma que o laço original dava ao item cc0 + k·P na volta it,
 *   ((cc0 + k·P)·tpw + it)·ONDAS + onda; as que passam de LIM são as que o original pulava pelo break.
 */
template <int RL, int LIM>
__device__ __forceinline__ void w8_lote_linhas(uint32_t r0, uint32_t R, uint32_t cc0, uint32_t P, uint32_t tpw,
                                               int onda, int (&ln)[RL], bool (&ok)[RL]) {
#pragma unroll
    for (int r = 0; r < RL; ++r) {
        const uint32_t j = r0 + uint32_t(r), k = j / tpw, it = j % tpw;
        const int l = int(((cc0 + k * P) * tpw + it) * ONDAS) + onda;
        ok[r] = j < R && l < LIM;
        ln[r] = ok[r] ? l : 0;
    }
}

/**
 * Gate+up W8A16 (slots com n_tok ≤ W8_M_MAX): itens (slot, pedaço de 4·tpw linhas) com passo P a partir de p.
 *
 * @param x ativação BF16 [M][2560]
 * @param tab tabela de slots do passo
 * @param gw0 banco INT8 do gate [513][640][2560]
 * @param gs0 escala F32 do gate [513][640]
 * @param uw0 banco INT8 do up
 * @param us0 escala F32 do up
 * @param h saída BF16 [M·11][640]
 * @param p primeiro item desta CTA
 * @param P passo entre itens (CTAs da partição)
 * @param tpw linhas por wave e passada (1..160)
 * @param xl LDS de até 3·OCULTO uint16_t (ou cap_xl·OCULTO quando cap_xl < 3), alinhada a 16 B
 * @param xl_folha 4ª linha opcional em LDS para W8_JA == 4 (nullptr quando ausente)
 * @param cap_xl capacidade total de linhas em LDS (1..4; limita cada passada para nunca exceder a LDS alocada)
 * @return void
 * @llmdoc blockDim 128 (ONDAS = 4). Os itens da CTA no mesmo slot (i, i + P, … até o fim do slot) formam um grupo:
 *   x dos tokens do slot em BF16 na LDS, até min(W8_JA, cap_xl) por passada (slot maior passa em blocos de ja_efetivo,
 *   relendo o peso: a conta de cada token é a mesma), carregado uma vez por grupo e passada e não recarregado quando a
 *   passada é de 1 token igual ao que já está na LDS (no M1 todos os slots usam o token 0). As linhas do grupo passam
 *   em lotes de W8_RL_GATE_UP por wave (w8_lote_linhas: as mesmas linhas, cada uma com a conta de antes). Barreira
 *   antes de reescrever a LDS e uma no fim. Item de slot com n_tok > W8_M_MAX sai cedo (é de outro caminho).
 */
__device__ __forceinline__ void corpo_gate_up_w8(const uint16_t* x, const TabelaSlots* tab, const int8_t* gw0,
                                                 const float* gs0, const int8_t* uw0, const float* us0, uint16_t* h,
                                                 uint32_t p, uint32_t P, uint32_t tpw, uint16_t* xl,
                                                 uint16_t* xl_folha = nullptr, int cap_xl = 4) {
    const uint32_t bps = (uint32_t(INTER) + ONDAS * tpw - 1) / (ONDAS * tpw);
    const uint32_t itens = w8_uniforme(tab->n_slots) * bps;
    const int onda = int(w8_uniforme(threadIdx.x / 32));
    const int ja_efetivo = (W8_JA == 4 && xl_folha != nullptr && cap_xl >= 4) ? 4 : min(3, max(1, cap_xl));
    uint16_t* const xl_ptr[4] = {
        xl,
        (cap_xl >= 2) ? (xl + OCULTO) : xl,
        (cap_xl >= 3) ? (xl + 2 * OCULTO) : xl,
        (xl_folha != nullptr && cap_xl >= 4) ? xl_folha : xl,
    };
    const uint16_t* const xl_c1[1] = {xl_ptr[0]};
    const uint16_t* const xl_c2[2] = {xl_ptr[0], xl_ptr[1]};
    const uint16_t* const xl_c3[3] = {xl_ptr[0], xl_ptr[1], xl_ptr[2]};
    const uint16_t* const xl_c4[4] = {xl_ptr[0], xl_ptr[1], xl_ptr[2], xl_ptr[3]};
    constexpr uint32_t SEM_TOKEN = 0xFFFFFFFFu;
    uint32_t tok_lds = SEM_TOKEN;  // token de x na LDS quando a última passada carregada foi de 1 token
    bool escreveu = false;
#pragma unroll 1
    for (uint32_t i = p; i < itens;) {
        const uint32_t s = i / bps, cc0 = i % bps;
        const uint32_t ng = (min((s + 1) * bps, itens) - i + P - 1) / P;  // itens da CTA neste slot: i, i + P, ...
        const uint32_t prox = i + ng * P;
        const Slot* sl = &tab->slot[s];
        const int n = int(w8_uniforme(sl->n_tok));
        if (n > W8_M_MAX) { i = prox; continue; }
        const int expert = int(w8_uniforme(uint32_t(sl->expert)));
        const uint32_t base = w8_uniforme(sl->base);
        const int8_t* gw = gw0 + size_t(expert) * INTER * OCULTO;
        const int8_t* uw = uw0 + size_t(expert) * INTER * OCULTO;
        const float* gs = gs0 + size_t(expert) * INTER;
        const float* us = us0 + size_t(expert) * INTER;
        const uint32_t R = ng * tpw;
#pragma unroll 1
        for (int j0 = 0; j0 < n; j0 += ja_efetivo) {
            const int nj = min(ja_efetivo, n - j0);
            const uint32_t tok0 = w8_uniforme(sl->tok[j0]);
            if (nj != 1 || tok0 != tok_lds) {
                if (escreveu) __syncthreads();
                for (int k = threadIdx.x; k < nj * (OCULTO / 8); k += blockDim.x) {
                    const int j = k / (OCULTO / 8), q = k % (OCULTO / 8);
                    reinterpret_cast<uint4*>(xl_ptr[j])[q] =
                        reinterpret_cast<const uint4*>(x + size_t(sl->tok[j0 + j]) * OCULTO)[q];
                }
                __syncthreads();
                escreveu = true;
                tok_lds = nj == 1 ? tok0 : SEM_TOKEN;
            }
#pragma unroll 1
            for (uint32_t r0 = 0; r0 < R; r0 += W8_RL_GATE_UP) {
                int ln[W8_RL_GATE_UP];
                bool ok[W8_RL_GATE_UP];
                w8_lote_linhas<W8_RL_GATE_UP, INTER>(r0, R, cc0, P, tpw, onda, ln, ok);
                if (nj == 1) w8_linhas_gate_up<1, W8_RL_GATE_UP>(gw, gs, uw, us, xl_c1, ln, ok, h, base + j0);
                else if (nj == 2) w8_linhas_gate_up<2, W8_RL_GATE_UP>(gw, gs, uw, us, xl_c2, ln, ok, h, base + j0);
                else if (nj == 3) w8_linhas_gate_up<3, W8_RL_GATE_UP>(gw, gs, uw, us, xl_c3, ln, ok, h, base + j0);
                else w8_linhas_gate_up<4, W8_RL_GATE_UP>(gw, gs, uw, us, xl_c4, ln, ok, h, base + j0);
            }
        }
        i = prox;
    }
    if (escreveu) __syncthreads();
}

/**
 * Soma na cadeia do token um pedaço de 16 INT8 do peso contra 16 BF16 de h na LDS.
 *
 * @param w 16 bytes do peso (elemento e no byte e)
 * @param hl 16 BF16 de h (LDS, alinhados a 32 B)
 * @param acc acumulador FP32 do token
 * @return float acumulador atualizado
 * @llmdoc INT8 → FP32 e BF16 → FP32 exatos; FMA FP32 em k crescente dentro do pedaço (a mesma conversão e ordem do
 *   gemv_w8a16_onda_escrita).
 */
__device__ __forceinline__ float w8_pedaco(const ::f3_gdn::v4i32 w, const uint16_t* hl, float acc) {
    const uint4 a = reinterpret_cast<const uint4*>(hl)[0], b = reinterpret_cast<const uint4*>(hl)[1];
    const uint32_t p[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float xf = j & 1 ? __uint_as_float(p[j >> 1] & 0xFFFF0000u) : __uint_as_float(p[j >> 1] << 16);
        const float wf = float(int32_t(uint32_t(w[j >> 2]) << (24 - 8 * (j & 3))) >> 24);
        acc = __builtin_fmaf(wf, xf, acc);
    }
    return acc;
}

/**
 * Down W8A16 (slots com n_tok ≤ MC): itens (slot, pedaço de 4·tpw linhas) com passo P a partir de p.
 *
 * @tparam MC maior n_tok do caminho (1, 4 ou 8)
 * @param tab tabela de slots do passo
 * @param h h BF16 [M·11][640]
 * @param dw0 banco INT8 do down [513][2560][640]
 * @param ds0 escala F32 do down [513][2560]
 * @param ys saída F32 [M·11][2560]
 * @param p primeiro item desta CTA
 * @param P passo entre itens
 * @param tpw linhas por wave e passada (1..640)
 * @param hl LDS de W8_LDS_DOWN bytes, alinhada a 16 B
 * @return void
 * @llmdoc blockDim 128. Os itens da CTA no mesmo slot (i, i + P, … até o fim do slot) formam um grupo: h dos tokens
 *   do slot na LDS (1.280 B por token) uma vez por grupo, e as linhas do grupo em lotes de W8_RL_DOWN por wave com as
 *   cargas do lote (peso e escala) emitidas antes da conta (w8_lote_linhas: as mesmas linhas de antes). Linha de
 *   640 B = 40 pedaços de 16 B: a lane l soma o pedaço l e, com l < 8, o pedaço l + 32; soma entre lanes por
 *   somar_onda; y_slot = coef·(escala·Σ), a mesma conta por linha. Barreira antes de reescrever a LDS e uma no fim.
 */
template <int MC>
__device__ __forceinline__ void corpo_down_w8(const TabelaSlots* tab, const uint16_t* h, const int8_t* dw0,
                                              const float* ds0, float* ys, uint32_t p, uint32_t P, uint32_t tpw,
                                              uint16_t* hl) {
    constexpr int PEDACOS = INTER / 16;
    const uint32_t bps = (uint32_t(OCULTO) + ONDAS * tpw - 1) / (ONDAS * tpw);
    const uint32_t itens = w8_uniforme(tab->n_slots) * bps;
    const int onda = int(w8_uniforme(threadIdx.x / 32)), lane = threadIdx.x % 32;
    const bool dois = lane < PEDACOS - 32;
    bool escreveu = false;
#pragma unroll 1
    for (uint32_t i = p; i < itens;) {
        const uint32_t s = i / bps, cc0 = i % bps;
        const uint32_t ng = (min((s + 1) * bps, itens) - i + P - 1) / P;  // itens da CTA neste slot: i, i + P, ...
        const uint32_t prox = i + ng * P;
        const Slot* sl = &tab->slot[s];
        const int n = int(w8_uniforme(sl->n_tok));
        if (n > MC) { i = prox; continue; }
        const int expert = int(w8_uniforme(uint32_t(sl->expert)));
        const uint32_t base = w8_uniforme(sl->base);
        float coef[MC];
#pragma unroll
        for (int j = 0; j < MC; ++j) coef[j] = j < n ? sl->coef[j] : 0.f;
        if (escreveu) __syncthreads();
        {
            const uint4* hm = reinterpret_cast<const uint4*>(h + size_t(base) * INTER);
            for (int k = threadIdx.x; k < n * (INTER / 8); k += blockDim.x) reinterpret_cast<uint4*>(hl)[k] = hm[k];
        }
        __syncthreads();
        escreveu = true;
        const int8_t* dw = dw0 + size_t(expert) * OCULTO * INTER;
        const float* ds = ds0 + size_t(expert) * OCULTO;
        const uint32_t R = ng * tpw;
        constexpr int RL = MC == 1 ? W8_RL_DOWN : 1;
#pragma unroll 1
        for (uint32_t r0 = 0; r0 < R; r0 += RL) {
            int ln[RL];
            bool ok[RL];
            w8_lote_linhas<RL, OCULTO>(r0, R, cc0, P, tpw, onda, ln, ok);
            ::f3_gdn::v4i32 w0[RL], w1[RL];
            float esc[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const ::f3_gdn::v4i32* wl = reinterpret_cast<const ::f3_gdn::v4i32*>(dw + size_t(ln[r]) * INTER);
                w0[r] = ::f3_gdn::carregar_peso(wl + lane);
                w1[r] = ::f3_gdn::v4i32{0, 0, 0, 0};
                if (dois) w1[r] = ::f3_gdn::carregar_peso(wl + 32 + lane);
                esc[r] = ds[ln[r]];
            }
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                if (!ok[r]) continue;
                float acc[MC];
#pragma unroll
                for (int j = 0; j < MC; ++j) {
                    acc[j] = 0.f;
                    if (j < n) {
                        acc[j] = w8_pedaco(w0[r], hl + j * INTER + lane * 16, acc[j]);
                        if (dois) acc[j] = w8_pedaco(w1[r], hl + j * INTER + (32 + lane) * 16, acc[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < MC; ++j) {
                    if (j < n) {
                        const float v = ::f3_gdn::somar_onda(acc[j]);
                        if (lane == 0) ys[size_t(base + j) * OCULTO + ln[r]] = coef[j] * (v * esc[r]);
                    }
                }
            }
        }
        i = prox;
    }
    if (escreveu) __syncthreads();
}

}  // namespace f3moe
