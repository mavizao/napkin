#pragma once
// PESOS-PRE (docs/P2-CANDIDATOS.md §87): pré-carga dos pesos da entrada do programa estático durante a espera dos pais,
// mais funda e interrompível, no lugar do laço do bit 16 (MODO_CADEIA_PRE) do modo cadeia:
//  - limite por entrada de 64 KiB -> 256 KiB (o HOST passa a descrever as fatias de linhas dos GEMM 2D: in_proj,
//    out_proj, o_proj, qkv, projeções; ver cadeia_estatica_mi300.pre_carga);
//  - 32 cargas de 16 B em voo por lane da wave 1 (antes 8: ~4,4 GB/s por CTA, medido na rodada pb);
//  - interrompível: entre levas, se a wave 0 já viu os pais prontos (cal_pronto), a pré-carga para. Nunca atrasa o corpo.
// Só leituras de peso dentro do buffer (o HOST confere os limites); o valor lido é descartado: bits iguais por construção.
// Responsabilidades: ordem das unidades de 16 B da região descrita na EntradaCadeia (deslocamento) e as levas de cargas
// da wave 1 (carregar).
// @package megakernel.native.gfx1151
// @llmdoc PRE-HC-BAIXO (frente hc-cima-espera-r1): com segmentos de múltiplo de 512 B a ordem é intercalada por pedaço
//   (o pedaço p de todos os segmentos antes do pedaço p + 1), a ordem em que as 4 waves do anel do GEMV VALU M = 4
//   (qh_gemv_valu_anel, qsahc_w8a16.h) consomem as linhas da tarefa: uma pré-carga interrompida cobre os primeiros
//   passos de todas as linhas, e não as primeiras linhas inteiras. Com um segmento só, ou segmento fora de múltiplo de
//   512 B, a ordem é a de antes (segmento a segmento). Mesmo conjunto de endereços nas duas ordens.
#include <cstdint>

namespace pesos_pre {
inline constexpr uint32_t MAXIMO_BYTES=262144;
inline constexpr uint32_t PROFUNDIDADE=32;  // cargas de 16 B em voo por lane
inline constexpr uint32_t PEDACO_UNIDADES=32;  // pedaço de 512 B (32 unidades de 16 B): um passo do anel por linha

/**
 * Deslocamento, a partir da base, da unidade de 16 B número i da pré-carga.
 *
 * @param i índice da unidade (0..tot-1; acima disso, a unidade 0, endereço válido)
 * @param tot unidades da região (u · nseg)
 * @param u unidades por segmento (seg_bytes / 16)
 * @param nseg segmentos
 * @param passo_bytes distância entre o início de dois segmentos
 * @return uint64_t bytes a partir da base
 * @llmdoc Com u múltiplo de PEDACO_UNIDADES: p = i / (nseg · 32), segmento q = (i mod nseg · 32) / 32, unidade
 *   p · 32 + i mod 32 do segmento. Cada 32 índices seguidos são 512 B contíguos de um segmento (uma wave32 lê 512 B
 *   por instrução, como antes), e com nseg = 1 a ordem é a identidade. Senão: segmento i / u, unidade i mod u (a ordem
 *   de antes). As duas são permutações das mesmas tot unidades.
 */
__device__ __forceinline__ uint64_t deslocamento(uint32_t i, uint32_t tot, uint32_t u, uint32_t nseg,
                                                 uint64_t passo_bytes) {
    if (i>=tot) return 0;
    uint32_t q, r_;
    if (u%PEDACO_UNIDADES==0u) {
        const uint32_t largura=nseg*PEDACO_UNIDADES, p=i/largura, resto=i-p*largura;
        q=resto/PEDACO_UNIDADES; r_=p*PEDACO_UNIDADES+resto%PEDACO_UNIDADES;
    } else {
        q=i/u; r_=i%u;
    }
    return uint64_t(q)*passo_bytes+uint64_t(r_)*16u;
}

/**
 * Pré-carga da região (nseg segmentos de seg_bytes a cada passo_bytes) pelas lanes da wave 1, em levas de
 * 64 · PROFUNDIDADE cargas de 16 B, até o fim da região ou até a wave 0 marcar os pais prontos.
 *
 * @param base endereço do início da região
 * @param passo_bytes distância entre segmentos
 * @param nseg segmentos
 * @param seg_bytes bytes por segmento (múltiplo de 16)
 * @param l lane na wave 1 (0..63)
 * @param pronto flag na LDS que a wave 0 põe em 1 ao fim do poll
 * @return void
 * @llmdoc O valor lido é descartado (xor num VGPR preso por asm vazio): só leituras dentro da região, que o HOST
 *   descreve dentro do buffer da tarefa; nenhuma gravação.
 */
__device__ __forceinline__ void carregar(uint64_t base, uint64_t passo_bytes, uint32_t nseg, uint32_t seg_bytes,
                                         uint32_t l, const volatile uint32_t* pronto) {
    const uint32_t u=seg_bytes/16u, tot=u*nseg;
    uint32_t acc=0;
    for (uint32_t i0=0;i0<tot;i0+=64u*PROFUNDIDADE) {
        // Decisão uniforme na wave (lição da B-E1P: valor lido da LDS dentro de laço vira desvio escalar).
        // v2: confere também antes da 1ª leva (CTA ocupada: os pais já estão prontos, não pré-carrega nada).
        if (__builtin_amdgcn_readfirstlane(*pronto)) break;
        uint4 v[PROFUNDIDADE];
#pragma unroll
        for (uint32_t j=0;j<PROFUNDIDADE;++j)
            v[j]=*reinterpret_cast<const uint4*>(base+deslocamento(i0+j*64u+l,tot,u,nseg,passo_bytes));
#pragma unroll
        for (uint32_t j=0;j<PROFUNDIDADE;++j) acc^=v[j].x^v[j].w;
    }
    asm volatile("" :: "v"(acc));
}
}  // namespace pesos_pre
