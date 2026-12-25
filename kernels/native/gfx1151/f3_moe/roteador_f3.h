/**
 * Cauda do roteador top-10 de 512 experts do MoE do prefill (gfx1151, wave32).
 *
 * Responsabilidades:
 * - fixar as entradas e saídas do roteador (EntradaRoteador) e a área de trabalho de um ladrilho de até 64 tokens;
 * - acumular_b128: a cadeia de 8 produtos BF16 × BF16 em FP32 dos escores;
 * - cauda: softmax FP32 dos 512, top-TOPK por rodadas de máximo na wave com desempate pelo menor índice e pesos
 *   renormalizados FP32; grava ids [M][10] e pesos [M][10] em ordem decrescente de score.
 *
 * @package megakernel.native.gfx1151.f3_moe
 * @llmdoc Os escores são do f4_moe_grande/ligacao.h, que grava os logits na área de trabalho e chama a cauda. Ordem de
 *     saída: score igual desempata pelo menor índice de expert, a ordem do argsort estável da referência.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "moe_w4a16_device.h"

namespace roteador {

constexpr uint32_t OCULTO = uint32_t(dimensoes_modelo::OCULTO);     ///< dimensão do hidden (colunas de W_gate)
constexpr uint32_t EXPERTS = uint32_t(dimensoes_modelo::EXPERTS);   ///< experts roteados (linhas de W_gate)
constexpr uint32_t TOPK = uint32_t(dimensoes_modelo::TOPK);         ///< experts escolhidos por token

/**
 * Entradas e saídas de um ladrilho de M tokens.
 *
 * @llmdoc Todos os ponteiros são de memória global do device, alinhados a 256 B na base. h e w_gate são bits BF16
 *     (uint16_t; valor = bits << 16 reinterpretado como float), em linhas: h[m * OCULTO + k] e
 *     w_gate[e * OCULTO + k]. Saídas em linhas de TOPK: ids[m * TOPK + s] e pesos[m * TOPK + s].
 */
struct EntradaRoteador {
    const uint16_t* h;        ///< BF16 [M][OCULTO]
    const uint16_t* w_gate;   ///< BF16 [EXPERTS][OCULTO], linha e = expert e
    int32_t* ids;             ///< saída int32 [M][TOPK], score decrescente, empate pelo menor índice
    float* pesos;             ///< saída FP32 [M][TOPK], na ordem de ids
    void* trabalho;           ///< área global de candidato::BYTES_TRABALHO bytes
};

}  // namespace roteador

namespace candidato {

constexpr uint32_t BLOCO = 128;                          ///< threads por tarefa (a CTA do core)
constexpr uint32_t ONDAS = BLOCO / 32;                   ///< waves por tarefa
constexpr uint32_t M_MAXIMO = 64;                        ///< tokens por passo admitidos
constexpr uint64_t BYTES_CONTADOR = 128;                 ///< linha do contador de blocos (início da área)
constexpr uint64_t BYTES_TRABALHO = BYTES_CONTADOR + uint64_t(M_MAXIMO) * roteador::EXPERTS * 4;  ///< + logits FP32
constexpr uint32_t EXP_POR_LANE = roteador::EXPERTS / 32; ///< experts mantidos por lane na cauda
static_assert(roteador::EXPERTS % 32 == 0, "router: EXPERTS multiple of 32");

/**
 * Logits FP32 da área de trabalho ([M][512], depois do contador).
 *
 * @param e entradas do lançamento
 * @return ponteiro dos logits
 * @llmdoc Gravados pelos escores de todos os blocos e lidos pela cauda do último.
 */
__device__ __forceinline__ float* logits(const roteador::EntradaRoteador& e) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(e.trabalho) + BYTES_CONTADOR);
}

/**
 * Soma em cadeia dos 8 produtos BF16 × BF16 de uma carga b128 (a ordem do corpo_router da F3).
 *
 * @param v 8 pesos BF16 da lane (elementos 8c..8c+7 da linha)
 * @param xb 8 valores BF16 de h da lane (os mesmos elementos)
 * @param s acumulador FP32 (atualizado)
 * @return void
 * @llmdoc fmaf(peso, x, s) nos pares (lo, hi) de x, y, z, w; é a mesma cadeia por lane de antes da frente MOE-M1,
 *     então os escores não mudam de bits.
 */
__device__ __forceinline__ void acumular_b128(const uint4 v, const uint4 xb, float& s) {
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
 * Softmax FP32 + top-TOPK por rodadas de máximo na wave para um único token.
 *
 * @param lg logits FP32 [EXPERTS] do token
 * @param lane lane da wave (0..31)
 * @param escolhido_i saída: índices dos TOPK experts vencedores
 * @param escolhido_v saída: probabilidades softmax dos TOPK experts vencedores
 * @param soma_top saída: soma das TOPK probabilidades para renormalização
 * @return void
 * @llmdoc As mesmas operações FP32 e o mesmo desempate pelo menor índice de lote_real_m16::moe_topk_tabela_custos. Em
 *   cada rodada só o valor passa entre as vias; a posição sai das máscaras de igualdade com o máximo, em SGPR: a
 *   primeira linha j com alguma via e a menor via dela dão o menor índice lane + 32j. O vencedor vira −1.
 */
__device__ __forceinline__ void cauda_token(const float* lg, uint32_t lane, int (&escolhido_i)[roteador::TOPK],
                                            float (&escolhido_v)[roteador::TOPK], float& soma_top) {
    float __attribute__((ext_vector_type(EXP_POR_LANE))) v;  // vetor: a escrita na linha do vencedor é indexada por M0
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < int(EXP_POR_LANE); ++j) {
        v[j] = lg[lane + 32 * j];
        mx = fmaxf(mx, v[j]);
    }
    mx = fmaxf(mx, f3moe::trocar_xor<1>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<2>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<4>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<8>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<16>(mx));
    float soma = 0.f;
#pragma unroll
    for (int j = 0; j < int(EXP_POR_LANE); ++j) {
        v[j] = expf(v[j] - mx);
        soma += v[j];
    }
    soma = f3moe::somar_grupo<32>(soma);
#pragma unroll
    for (int j = 0; j < int(EXP_POR_LANE); ++j) v[j] = v[j] / soma;
    soma_top = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < roteador::TOPK; ++k) {
        float maior = v[0];
#pragma unroll
        for (int j = 1; j < int(EXP_POR_LANE); ++j) maior = fmaxf(maior, v[j]);
        maior = fmaxf(maior, f3moe::trocar_xor<1>(maior));
        maior = fmaxf(maior, f3moe::trocar_xor<2>(maior));
        maior = fmaxf(maior, f3moe::trocar_xor<4>(maior));
        maior = fmaxf(maior, f3moe::trocar_xor<8>(maior));
        maior = fmaxf(maior, f3moe::trocar_xor<16>(maior));
        uint32_t vias = 0, linha = 0;
#pragma unroll
        for (int j = int(EXP_POR_LANE) - 1; j >= 0; --j) {
            const uint32_t iguais = __builtin_amdgcn_ballot_w32(v[j] == maior);
            if (iguais) { vias = iguais; linha = uint32_t(j); }
        }
        const uint32_t via = __builtin_ctz(vias | 0x80000000u);
        v[linha] = lane == via ? -1.f : v[linha];
        escolhido_v[k] = maior;
        escolhido_i[k] = int(via + 32 * linha);
        soma_top += maior;
    }
}

/**
 * Cauda: top-TOPK e pesos renormalizados dos M tokens a partir dos logits da área de trabalho.
 *
 * @param e entradas (trabalho com os logits completos; saídas ids e pesos)
 * @param m tokens
 * @return void
 * @llmdoc Wave w trata os tokens w, w + 4, ... chamando cauda_token.
 */
__device__ __forceinline__ void cauda(const roteador::EntradaRoteador& e, uint32_t m) {
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* lgb = logits(e);
#pragma unroll 1
    for (uint32_t mm = onda; mm < m; mm += ONDAS) {
        float escolhido_v[roteador::TOPK];
        int escolhido_i[roteador::TOPK];
        float soma_top = 0.f;
        cauda_token(lgb + size_t(mm) * roteador::EXPERTS, lane, escolhido_i, escolhido_v, soma_top);
#pragma unroll
        for (uint32_t k = 0; k < roteador::TOPK; ++k) {
            if (lane == k) {
                e.ids[mm * roteador::TOPK + k] = escolhido_i[k];
                e.pesos[mm * roteador::TOPK + k] = escolhido_v[k] / soma_top;
            }
        }
    }
}

}  // namespace candidato
