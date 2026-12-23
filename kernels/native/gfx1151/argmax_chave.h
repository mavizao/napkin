// Chave/desempate do argmax Original (topk_select k=1), fatorados de saida_composta.h (CORPOS 62/63 e cabeças
// fundidas) para o harness native/prova_gemm_hc_mi300.hip (modo 8, porte-bf16-resto C2) provar a mesma função na GPU.
// Sem includes próprios: o includer já trouxe hip_runtime/stdint. Texto idêntico ao bloco original.
#pragma once
// Ordem do argmax Original (D-R32-1): topk_select(logits,1,tie="low") do AITER
// c99c361 despacha k=1 para topk_per_row_argmax, que compara a chave
// ord_signed_f32(float(x)) (kernels_common.py:64-81) e desempata pela menor
// coluna. Consequencias replicadas aqui, sem abortar:
//  - NaN (qualquer sinal/payload) tem a chave maxima 0x7fffffff: vence +inf, e
//    entre NaNs vence a menor coluna;
//  - -0.0 e +0.0 tem a mesma chave (empate -> menor coluna);
//  - +-inf ordenam como valores; toda chave real e > INT32_MIN (sem linha vazia).
// Vale para o sampler greedy (sampler.py:137-143), rejection_sampler (alvos) e
// compute_argmax_token do draft (embed_head.py:330): os tres usam o mesmo topk_select.
constexpr int32_t U6_CHAVE_NAN=0x7fffffff;
__device__ int32_t u6_chave(float x) {
    int32_t bits=int32_t(__float_as_uint(x));
    if(bits==int32_t(0x80000000u))bits=0;                      // -0.0 -> +0.0
    const int32_t ordenada=bits^((bits>>31)&0x7fffffff);
    return (bits&0x7fffffff)>0x7f800000 ? U6_CHAVE_NAN : ordenada;
}
/**
 * Resultado final do argmax: a coluna vencedora, ou `-1` quando o maior logit não é finito.
 * @param chave chave ordenada do vencedor (`u6_chave`)
 * @param id coluna do vencedor
 * @return int32_t coluna, ou `-1` se a chave é de NaN, `+inf` ou `-inf`
 * @llmdoc NaN e `+inf` vencem qualquer valor real, então basta olhar o vencedor. O `-1` é a mesma marca da rota estocástica, e o
 *   HOST a transforma em erro.
 */
__device__ int32_t u6_coluna_finita(int32_t chave,uint32_t id) {
    return (chave>=0x7f800000 || chave<=int32_t(0x807fffffu)) ? -1 : int32_t(id);
}
// Ordem total estrita em (chave, -coluna): qualquer arvore de reducao da o mesmo vencedor.
__device__ bool u6_melhor(int32_t chave,uint32_t id,int32_t chave_atual,uint32_t id_atual) {
    return chave>chave_atual || (chave==chave_atual && id<id_atual);
}
