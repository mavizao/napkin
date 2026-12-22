/**
 * Executor HIP nativo `gfx1151` dos 44 blocos físicos + cabeça MTP (`depth = 3`) do Mistral 5 Nano.
 *
 * Responsabilidades:
 * - prover kernels auxiliares `0 B/lane` spill (`mistral5_gemv_int8_m16`, `mistral5_gemv_mxfp4_m16`,
 *   `mistral5_gemv_bf16_m16`, `mistral5_sqrelu_clamp_m16`, `mistral5_embedding_wide_init_m16`,
 *   `mistral5_wide_readout_bruto_m16`, `mistral5_rmsnorm_vetor_m16`, `mistral5_layernorm_vetor_m16`,
 *   `mistral5_somar_residual_bf16_m16`, `mistral5_dsa_topk_selecionar_m16` em `O(comprimento)` via Radix Select,
 *   `mistral5_argmax_vocab_m16`) cobrindo projeções densas (Normal INT8 e `--fast` MXFP4), embeddings, cabeça de
 *   vocabulário `262.144`, `q_input_norm` do Lightning Indexer e seleção exata top-2048;
 * - gerenciar o estado dinâmico RAII por vaga (`EstadoVagaMistral5HIP`: 32 estados GDP = `30,19 MiB`, 8 bancos
 *   paginados KV+indexador DSA FP8 + 1 banco dedicado para a camada DSA do MTP, e buffers scratch reutilizáveis)
 *   com guarda `contaminada` fail-loud contra falhas parciais;
 * - orquestrar a execução completa dos **44 blocos físicos** (`dimensoes_mistral5::BLOCOS_FISICOS`: `12 GDP_PURO`,
 *   `4 DENSA_PURA`, `20 GDP_MOE`, `8 DSA_MOE`) em `executar_passo_alvo` e da cabeça especulativa completa
 *   `mtp_layers.0` (fusão `mtp_linear` + DSA + Shortcut Latent-MoE + residual + `mtp_norm`, `depth = 3`) em
 *   `executar_draft_mtp`.
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Compila integralmente para `gfx1151` com `0 B/lane` de spill e zero dependência de `.mkg1` legado.
 *   Pronto para calibração numérica camada a camada (`δ = 0`) assim que os 4 shards de 58,94 GiB forem baixados.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "../native/gfx1151/amostragem_estocastica_m16.h"
#include "../native/gfx1151/mistral5/cabeca_triagem_m5.h"
#include "../native/gfx1151/mistral5/dsa_m16.h"
#include "../native/gfx1151/mistral5/gdp_m16.h"
#include "../native/gfx1151/mistral5/moe_latente_m16.h"
#include "../native/gfx1151/mistral5/prefill_wmma_m5.h"
#include "../native/gfx1151/mistral5/wide_residual_m16.h"
#include "../native/gfx1151/modelos/mistral5_nano.h"
#include "carregador_pesos_mistral5.h"
#include "lookup_draft.h"

namespace megakernel::mistral5 {

/**
 * Converte um `float` IEEE-754 em `uint32_t` preservando a ordem total crescente (`NaN` mapeado para `0u`).
 *
 * @param v valor FP32
 * @return uint32_t chave monotonicamente ordenável (`a < b => chave(a) < chave(b)`)
 * @llmdoc Usado pelo Radix Select em `mistral5_dsa_topk_selecionar_m16`.
 */
__device__ __forceinline__ uint32_t float_para_ordenavel_u32(float v) {
    if (isnan(v)) return 0u;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/**
 * Inicializa as 3 trilhas `wide_residual[M, 3, 3072]` a partir de `tok_embeddings[tokens_ids[t]]`.
 *
 * @param embeddings [262144, 3072] BF16 tabela `tok_embeddings.weight`
 * @param tokens_ids [M] int32 IDs Tekken v15 dos tokens (validados pelo host em `[0, 262144)`)
 * @param wide_out [M, 3, 3072] BF16 saída com as 3 trilhas inicializadas iguais ao embedding
 * @param tokens quantidade M de tokens
 * @return void
 * @llmdoc Grid: `(12, tokens)`, Block: `(256)` (`12 * 256 = 3072` dims), `0 B/lane` spill. Token fora da faixa
 *   escreve `NaN` (`0x7FC0u`) como barreira de segurança caso chamado diretamente sem o wrapper host.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_embedding_wide_init_m16(
    const uint16_t* __restrict__ embeddings,
    const int32_t* __restrict__ tokens_ids,
    uint16_t* __restrict__ wide_out,
    uint32_t tokens,
    const uint16_t* __restrict__ emb_visao = nullptr,
    const int32_t* __restrict__ visao_idx = nullptr
) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (t >= tokens || d >= uint32_t(dimensoes_mistral5::OCULTO)) return;
    const int32_t v_idx = (emb_visao != nullptr && visao_idx != nullptr) ? visao_idx[t] : -1;
    uint16_t v;
    if (v_idx >= 0) {
        v = emb_visao[uint64_t(uint32_t(v_idx)) * uint64_t(dimensoes_mistral5::OCULTO) + d];
    } else {
        const int32_t tid_s = tokens_ids[t];
        v = (tid_s >= 0 && tid_s < dimensoes_mistral5::VOCABULARIO)
            ? embeddings[uint64_t(uint32_t(tid_s)) * uint64_t(dimensoes_mistral5::OCULTO) + d]
            : uint16_t(0x7FC0u);
    }
    uint16_t* dst = wide_out + uint64_t(t) * uint64_t(dimensoes_mistral5::WIDE_RESIDUAL_LARGURA);
    dst[d] = v;
    dst[uint64_t(dimensoes_mistral5::OCULTO) + d] = v;
    dst[2ull * uint64_t(dimensoes_mistral5::OCULTO) + d] = v;
}

/**
 * Combina as 3 trilhas de `wide_buf[0..tokens-1]` via `sigmoid(wide_readout_logit)` sem aplicar `norm_final`.
 *
 * @param wide_buf [tokens, 3, 3072] BF16 trilhas residuais
 * @param read_logit [3] BF16 `wide_residual_readout.read_logit`
 * @param saida [tokens, 3072] BF16 estados ocultos brutos do passo
 * @param tokens quantidade M de tokens do passo
 * @return void
 * @llmdoc Grid: `(12, tokens)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_wide_readout_bruto_m16(
    const uint16_t* __restrict__ wide_buf,
    const uint16_t* __restrict__ read_logit,
    uint16_t* __restrict__ saida,
    uint32_t tokens
) {
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (t >= tokens || d >= uint32_t(dimensoes_mistral5::OCULTO)) return;
    const float a0 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit[0])));
    const float a1 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit[1])));
    const float a2 = 1.0f / (1.0f + expf(-bf16_para_f32(read_logit[2])));
    const uint16_t* base = wide_buf + uint64_t(t) * uint64_t(dimensoes_mistral5::WIDE_RESIDUAL_LARGURA);
    const float x = fmaf(a0, bf16_para_f32(base[d]),
                    fmaf(a1, bf16_para_f32(base[uint64_t(dimensoes_mistral5::OCULTO) + d]),
                         a2 * bf16_para_f32(base[2ull * uint64_t(dimensoes_mistral5::OCULTO) + d])));
    saida[uint64_t(t) * uint64_t(dimensoes_mistral5::OCULTO) + d] = f32_para_bf16(x);
}

/**
 * Monta em lote os vetores concatenados `[mtp_norm_e(emb_{p+1}) || mtp_norm_h(h_p)]` (`[n_pares, 6144]`) na ordem
 * oficial do `MistralLarge5MTPInputProjection` (`torch.cat((inputs_embeds, hidden_states), dim=-1)`) para
 * alimentar causalmente o banco KV da camada DSA do MTP (`IDX_DSA_MTP`) durante `executar_passo_alvo`.
 *
 * @param oculto_anterior [3072] BF16 estado oculto final pós-norm do último token do passo anterior (se `tem_anterior=1`)
 * @param readout_passo [M, 3072] BF16 estados ocultos finais pós-norm dos tokens do passo atual
 * @param embeddings [262144, 3072] BF16 tabela `tok_embeddings.weight`
 * @param tokens_ids [M] int32 IDs dos tokens do passo atual (validados em `[0, 262144)`)
 * @param norm_h [3072] BF16 `mtp_norm_h.weight`
 * @param norm_e [3072] BF16 `mtp_norm_e.weight`
 * @param cat_out [n_pares, 6144] BF16 saída concatenada `[norm_e || norm_h]` para `mtp_linear`
 * @param n_pares quantidade de pares `(emb_{p+1}, h_p)` (`n_tokens` se `tem_anterior=1`, senão `n_tokens - 1`)
 * @param tem_anterior 1 se `oculto_anterior` contém o estado da posição `posicao_atual - 1`, 0 no primeiro passo
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(n_pares)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_preparar_cat_mtp_m16(
    const uint16_t* __restrict__ oculto_anterior,
    const uint16_t* __restrict__ readout_passo,
    const uint16_t* __restrict__ embeddings,
    const int32_t* __restrict__ tokens_ids,
    const uint16_t* __restrict__ norm_h,
    const uint16_t* __restrict__ norm_e,
    uint16_t* __restrict__ cat_out,
    uint32_t n_pares,
    uint32_t tem_anterior,
    float eps,
    const uint16_t* __restrict__ emb_visao = nullptr,
    const int32_t* __restrict__ visao_idx = nullptr
) {
    const uint32_t p = blockIdx.x;
    if (p >= n_pares) return;
    constexpr uint32_t D = uint32_t(dimensoes_mistral5::OCULTO);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;

    const uint16_t* h_src = (tem_anterior && p == 0u)
        ? oculto_anterior
        : (readout_passo + uint64_t(p - tem_anterior) * D);
    const uint32_t idx_tok_e = tem_anterior ? p : (p + 1u);
    const int32_t v_idx = (emb_visao != nullptr && visao_idx != nullptr) ? visao_idx[idx_tok_e] : -1;
    const uint16_t* e_src = nullptr;
    if (v_idx >= 0) {
        e_src = emb_visao + uint64_t(uint32_t(v_idx)) * D;
    } else {
        const int32_t tok_id = tokens_ids[idx_tok_e];
        if (tok_id >= 0 && tok_id < dimensoes_mistral5::VOCABULARIO) {
            e_src = embeddings + uint64_t(uint32_t(tok_id)) * D;
        }
    }
    uint16_t* dst_e = cat_out + uint64_t(p) * (2ull * D);
    uint16_t* dst_h = dst_e + D;

    __shared__ float lds[8];
    float s2_h = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = bf16_para_f32(h_src[d]);
        s2_h = fmaf(x, x, s2_h);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_h += __shfl_xor(s2_h, off, 32);
    if (lane == 0u) lds[onda] = s2_h;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_h = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        dst_h[d] = f32_para_bf16(bf16_para_f32(h_src[d]) * inv_h * bf16_para_f32(norm_h[d]));
    }
    __syncthreads();

    float s2_e = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        s2_e = fmaf(x, x, s2_e);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2_e += __shfl_xor(s2_e, off, 32);
    if (lane == 0u) lds[onda] = s2_e;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_e = lds[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        const float x = e_src ? bf16_para_f32(e_src[d]) : NAN;
        dst_e[d] = f32_para_bf16(x * inv_e * bf16_para_f32(norm_e[d]));
    }
}

/**
 * RMSNorm sobre vetores `[M, D]` BF16 (`D` múltiplo de 256: `768` para `routed_expert_norm` ou `3072` para `norm`).
 *
 * @param entrada [M, D] BF16
 * @param peso [D] BF16
 * @param saida [M, D] BF16
 * @param tokens quantidade M
 * @param dim dimensão D (`768` ou `3072`)
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_rmsnorm_vetor_m16(
    const uint16_t* entrada,
    const uint16_t* __restrict__ peso,
    uint16_t* saida,
    uint32_t tokens,
    uint32_t dim,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint16_t* src = entrada + uint64_t(t) * dim;
    uint16_t* dst = saida + uint64_t(t) * dim;

    float s2 = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float x = bf16_para_f32(src[d]);
        s2 = fmaf(x, x, s2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = s2;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < dim; d += 256u) {
        dst[d] = f32_para_bf16(bf16_para_f32(src[d]) * inv * bf16_para_f32(peso[d]));
    }
}

/**
 * LayerNorm completo (média + variância + `weight` + `bias`) sobre `[M, D]` BF16 para `attention.indexer.q_input_norm`.
 *
 * @param entrada [M, D] BF16
 * @param peso [D] BF16 `q_input_norm.weight`
 * @param bias [D] BF16 `q_input_norm.bias`
 * @param saida [M, D] BF16 saída normalizada para `indexer.wq_b`
 * @param tokens quantidade M
 * @param dim dimensão D (`3072`)
 * @param eps epsilon (`1e-5f`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_layernorm_vetor_m16(
    const uint16_t* __restrict__ entrada,
    const uint16_t* __restrict__ peso,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ saida,
    uint32_t tokens,
    uint32_t dim,
    float eps
) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    const uint16_t* src = entrada + uint64_t(t) * dim;
    uint16_t* dst = saida + uint64_t(t) * dim;

    float soma = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) soma += bf16_para_f32(src[d]);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) soma += __shfl_xor(soma, off, 32);
    __shared__ float lds[8];
    if (lane == 0u) lds[onda] = soma;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = tot / float(dim);
    }
    __syncthreads();
    const float media = lds[0];
    __syncthreads();

    float var = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float dif = bf16_para_f32(src[d]) - media;
        var = fmaf(dif, dif, var);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) var += __shfl_xor(var, off, 32);
    if (lane == 0u) lds[onda] = var;
    __syncthreads();
    if (onda == 0u) {
        float tot = (lane < 8u) ? lds[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0u) lds[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv = lds[0];
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float n = (bf16_para_f32(src[d]) - media) * inv;
        dst[d] = f32_para_bf16(fmaf(n, bf16_para_f32(peso[d]), bf16_para_f32(bias[d])));
    }
}

/**
 * Soma residual de 2 termos BF16 (`saida[i] = a[i] + b[i]`), usado no bloco sequencial `mtp_layers.0`.
 *
 * @param a [total] BF16 primeiro termo
 * @param b [total] BF16 segundo termo
 * @param saida [total] BF16 resultado (pode ser alias de `a` ou `b`)
 * @param total quantidade de elementos
 * @return void
 * @llmdoc Grid: `((total + 255) / 256)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_somar_par_bf16_m16(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* saida,
    uint32_t total
) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    saida[idx] = f32_para_bf16(bf16_para_f32(a[idx]) + bf16_para_f32(b[idx]));
}

/**
 * Soma residual de 3 termos BF16 (`saida[i] = a[i] + b[i] + c[i]`), usado no bloco `mtp_layers.0` (h0 + DSA + MoE).
 *
 * @param a [total] BF16 base residual
 * @param b [total] BF16 ramo 1 (DSA)
 * @param c [total] BF16 ramo 2 (Shortcut MoE)
 * @param saida [total] BF16 resultado acumulado
 * @param total quantidade de elementos
 * @return void
 * @llmdoc Grid: `((total + 255) / 256)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_somar_residual_bf16_m16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ c,
    uint16_t* __restrict__ saida,
    uint32_t total
) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    saida[idx] = f32_para_bf16(bf16_para_f32(a[idx]) + bf16_para_f32(b[idx]) + bf16_para_f32(c[idx]));
}

/**
 * Projeção linear densa `INT8` por canal via `v_perm_b32` (`0x6400`) + `v_dot2_f32_f16` + LDS FP16 em fatias largas
 * (`4096` elems para `TM=1` e `3072` para `TM=4`: zero barreiras no loop interno para `K <= 3072`!) com suporte a
 * fusão de prólogo (`FUSAO_ENTRADA = 1`: `wide_pre + RMSNorm`) e epílogo (`FUSAO_SAIDA = 1`: `wide_pos`; `2`: `sqReLU`).
 *
 * @tparam TM número máximo de tokens por tile (`1` ou `4`)
 * @tparam REP linhas processadas por wave32 (`1` ou `4`; `8 * REP` linhas por CTA)
 * @tparam FUSAO_ENTRADA `0` = lê `x` BF16 direto; `1` = calcula `wide_residual_ler + RMSNorm` sobre `x` (`wide_buf`)
 * @tparam FUSAO_SAIDA `0` = grava/soma `y_bf16`/`y_f32`; `1` = atualiza `wide_out_buf` in-place; `2` = `sqReLU` clamp
 * @param x entrada `[M, K]` BF16 (ou `wide_buf[M, 3, 3072]` se `FUSAO_ENTRADA == 1`)
 * @param w_i8 `[N, K]` int8 pesos quantizados por canal
 * @param esc `[N]` FP32 escala por linha de saída
 * @param y_bf16 `[M, N]` BF16 saída (ou termo prévio a somar se `somar == 1` com `FUSAO_SAIDA == 1`)
 * @param y_f32 `[M, N]` FP32 saída (nullptr quando `y_bf16 != nullptr` ou `FUSAO_SAIDA != 0`)
 * @param tokens quantidade M
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 16; `3072` quando `FUSAO_ENTRADA == 1`)
 * @param somar quando 1, acumula com `y_bf16`
 * @param wide_in_read_logit `[3]` BF16 logits de leitura (usado apenas se `FUSAO_ENTRADA == 1`)
 * @param wide_in_norm `[3072]` BF16 peso RMSNorm (usado apenas se `FUSAO_ENTRADA == 1`)
 * @param wide_out_buf `[M, 3, N]` BF16 atualizado in-place (usado apenas se `FUSAO_SAIDA == 1`)
 * @param wide_out_write `[3]` BF16 logits de escrita (usado apenas se `FUSAO_SAIDA == 1`)
 * @param wide_out_ret `[3]` BF16 logits de retenção (usado apenas se `FUSAO_SAIDA == 1`)
 * @return void
 * @llmdoc Grid: `((N + 8*REP - 1) / (8*REP), (tokens + TM - 1) / TM)`, Block: `(256)` (`8` waves32), `0 B/lane` spill.
 */
template <int TM, int REP, int FUSAO_ENTRADA = 0, int FUSAO_SAIDA = 0>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_int8_m16(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ esc,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    const uint16_t* __restrict__ wide_in_read_logit = nullptr,
    const uint16_t* __restrict__ wide_in_norm = nullptr,
    uint16_t* __restrict__ wide_out_buf = nullptr,
    const uint16_t* __restrict__ wide_out_write = nullptr,
    const uint16_t* __restrict__ wide_out_ret = nullptr
) {
    const uint32_t t_base = blockIdx.y * uint32_t(TM);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    if (t_base >= tokens) return;
    const uint32_t tm = (tokens - t_base < uint32_t(TM)) ? (tokens - t_base) : uint32_t(TM);

    constexpr uint32_t FATIA = (TM == 1) ? 4096u : 3072u;
    constexpr uint32_t PARES_FATIA = FATIA >> 1;
    alignas(16) __shared__ uint32_t lds_x_f16[TM][PARES_FATIA];
    __shared__ float lds_rms[8];

    const uint32_t linha_base = blockIdx.x * (8u * uint32_t(REP)) + onda;
    float acc[REP][TM];
    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }

    for (uint32_t c0 = 0; c0 < k; c0 += FATIA) {
        const uint32_t fatia = (k - c0 < FATIA) ? (k - c0) : FATIA;
        const uint32_t n_pares = fatia >> 1;
        if constexpr (FUSAO_ENTRADA == 1) {
            constexpr uint32_t OC = uint32_t(dimensoes_mistral5::OCULTO);
            const float a0 = 1.0f / (1.0f + expf(-bf16_para_f32(wide_in_read_logit[0])));
            const float a1 = 1.0f / (1.0f + expf(-bf16_para_f32(wide_in_read_logit[1])));
            const float a2 = 1.0f / (1.0f + expf(-bf16_para_f32(wide_in_read_logit[2])));
            #pragma nounroll
            for (uint32_t m = 0; m < tm; ++m) {
                const uint16_t* r0 = x + uint64_t(t_base + m) * uint64_t(3u * OC);
                const uint16_t* r1 = r0 + OC;
                const uint16_t* r2 = r1 + OC;
                float va[6], vb[6];
                float s2 = 0.0f;
                #pragma unroll
                for (int p = 0; p < 6; ++p) {
                    const uint32_t ip = tid + uint32_t(p * 256);
                    const uint32_t c_lo = ip * 2u;
                    const uint32_t c_hi = c_lo + 1u;
                    const float v0 = fmaf(a0, bf16_para_f32(r0[c_lo]),
                                     fmaf(a1, bf16_para_f32(r1[c_lo]), a2 * bf16_para_f32(r2[c_lo])));
                    const float v1 = fmaf(a0, bf16_para_f32(r0[c_hi]),
                                     fmaf(a1, bf16_para_f32(r1[c_hi]), a2 * bf16_para_f32(r2[c_hi])));
                    va[p] = v0;
                    vb[p] = v1;
                    s2 = fmaf(v0, v0, fmaf(v1, v1, s2));
                }
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
                if (lane == 0u) lds_rms[onda] = s2;
                __syncthreads();
                if (onda == 0u) {
                    float tot = (lane < 8u) ? lds_rms[lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
                    if (lane == 0u) lds_rms[0] = rsqrtf(tot / float(OC) + dimensoes_mistral5::NORM_EPS);
                }
                __syncthreads();
                const float inv_rms = lds_rms[0];
                #pragma unroll
                for (int p = 0; p < 6; ++p) {
                    const uint32_t ip = tid + uint32_t(p * 256);
                    const uint32_t c_lo = ip * 2u;
                    const uint32_t c_hi = c_lo + 1u;
                    const uint16_t b0 = f32_para_bf16(va[p] * inv_rms * bf16_para_f32(wide_in_norm[c_lo]));
                    const uint16_t b1 = f32_para_bf16(vb[p] * inv_rms * bf16_para_f32(wide_in_norm[c_hi]));
                    lds_x_f16[m][ip] = par_bf16_para_par_f16(uint32_t(b0) | (uint32_t(b1) << 16));
                }
                __syncthreads();
            }
        } else {
            #pragma nounroll
            for (uint32_t m = 0; m < tm; ++m) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(t_base + m) * k + c0);
                for (uint32_t i = tid; i < n_pares; i += 256u) {
                    lds_x_f16[m][i] = par_bf16_para_par_f16(xp[i]);
                }
            }
            __syncthreads();
        }

        const uint32_t blocos16 = fatia >> 4;
        #pragma unroll
        for (int r = 0; r < REP; ++r) {
            const uint32_t linha = linha_base + uint32_t(r) * 8u;
            if (linha < n) {
                const int8_t* wl = w_i8 + uint64_t(linha) * k + c0;
                for (uint32_t b = lane; b < blocos16; b += 32u) {
                    const uint4 w4 = carregar_peso_nt(wl + b * 16u);
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        if (uint32_t(m) < tm) {
                            const uint4* x2 = reinterpret_cast<const uint4*>(lds_x_f16[m] + b * 8u);
                            acc[r][m] += dot16_int8_f16_fast(w4, x2);
                        }
                    }
                }
            }
        }
        if (c0 + FATIA < k) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        const uint32_t linha = linha_base + uint32_t(r) * 8u;
        if (linha < n) {
            const float es = esc[linha];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (uint32_t(m) < tm) {
                    float a = acc[r][m];
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (lane == 0u) {
                        const float val = a * es;
                        const uint64_t idx = uint64_t(t_base + uint32_t(m)) * n + linha;
                        if constexpr (FUSAO_SAIDA == 1) {
                            const float delta = somar ? (bf16_para_f32(y_bf16[idx]) + val) : val;
                            const float da = bf16_para_f32(f32_para_bf16(delta));
                            uint16_t* base = wide_out_buf + uint64_t(t_base + uint32_t(m)) * uint64_t(3u * n) + linha;
                            #pragma unroll
                            for (int st = 0; st < 3; ++st) {
                                const float v = bf16_para_f32(base[uint64_t(st) * n]);
                                const float sig_neg = 1.0f / (1.0f + expf(bf16_para_f32(wide_out_ret[st])));
                                const float rho = 1.0f - dimensoes_mistral5::WIDE_RESIDUAL_MAX_FORGET * sig_neg;
                                const float ww = 2.0f / (1.0f + expf(-bf16_para_f32(wide_out_write[st])));
                                base[uint64_t(st) * n] = f32_para_bf16(fmaf(rho, v, ww * da));
                            }
                        } else if constexpr (FUSAO_SAIDA == 2) {
                            y_bf16[idx] = f32_para_bf16(
                                sqrelu_clamp_seguro_m5(val, dimensoes_mistral5::SQRELU_TANH_CLAMP));
                        } else if (y_f32) {
                            y_f32[idx] = somar ? (y_f32[idx] + val) : val;
                        } else if (y_bf16) {
                            y_bf16[idx] = f32_para_bf16(somar ? (bf16_para_f32(y_bf16[idx]) + val) : val);
                        }
                    }
                }
            }
        }
    }
}

/**
 * Projeção linear densa `MXFP4 W4A16` via `v_perm_b32` + `v_dot2_f32_f16` + LDS FP16 em fatias largas (`4096` elems
 * para `TM=1` e `3072` para `TM=4`: zero barreiras no loop interno para `K <= 3072`!) com suporte a fusão de prólogo
 * (`FUSAO_ENTRADA = 1`: `wide_pre + RMSNorm`) e epílogo (`FUSAO_SAIDA = 1`: `wide_pos`; `2`: `sqReLU`).
 *
 * @tparam TM número máximo de tokens por tile (`1` ou `4`)
 * @tparam REP linhas processadas por wave32 (`1` ou `4`; `8 * REP` linhas por CTA)
 * @tparam FUSAO_ENTRADA `0` = lê `x` BF16 direto; `1` = calcula `wide_residual_ler + RMSNorm` sobre `x` (`wide_buf`)
 * @tparam FUSAO_SAIDA `0` = grava/soma `y_bf16`; `1` = atualiza `wide_out_buf` in-place; `2` = `sqReLU` clamp
 * @param x entrada `[M, K]` BF16 (ou `wide_buf[M, 3, 3072]` se `FUSAO_ENTRADA == 1`)
 * @param w_pk `[N, K/2]` U8 pesos E2M1 empacotados
 * @param w_esc `[N, K/32]` U8 escalas UE8M0
 * @param y_bf16 `[M, N]` BF16 saída (ou termo prévio a somar se `somar == 1` com `FUSAO_SAIDA == 1`)
 * @param tokens quantidade M
 * @param n linhas de saída N
 * @param k colunas de entrada K (múltiplo de 32; `3072` quando `FUSAO_ENTRADA == 1`)
 * @param somar quando 1, soma à saída existente
 * @param wide_in_read_logit `[3]` BF16 logits de leitura (se `FUSAO_ENTRADA == 1`)
 * @param wide_in_norm `[3072]` BF16 peso RMSNorm (se `FUSAO_ENTRADA == 1`)
 * @param wide_out_buf `[M, 3, N]` BF16 atualizado in-place (se `FUSAO_SAIDA == 1`)
 * @param wide_out_write `[3]` BF16 logits de escrita (se `FUSAO_SAIDA == 1`)
 * @param wide_out_ret `[3]` BF16 logits de retenção (se `FUSAO_SAIDA == 1`)
 * @return void
 * @llmdoc Grid: `((N + 8*REP - 1) / (8*REP), (tokens + TM - 1) / TM)`, Block: `(256)` (`8` waves32), `0 B/lane` spill.
 */
template <int TM, int REP, int FUSAO_ENTRADA = 0, int FUSAO_SAIDA = 0>
__global__ __launch_bounds__(256, (TM == 1) ? 4 : 2)
void mistral5_gemv_mxfp4_m16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_esc,
    uint16_t* __restrict__ y_bf16,
    uint32_t tokens,
    uint32_t n,
    uint32_t k,
    uint32_t somar,
    const uint16_t* __restrict__ wide_in_read_logit = nullptr,
    const uint16_t* __restrict__ wide_in_norm = nullptr,
    uint16_t* __restrict__ wide_out_buf = nullptr,
    const uint16_t* __restrict__ wide_out_write = nullptr,
    const uint16_t* __restrict__ wide_out_ret = nullptr
) {
    const uint32_t t_base = blockIdx.y * uint32_t(TM);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    if (t_base >= tokens) return;
    const uint32_t tm = (tokens - t_base < uint32_t(TM)) ? (tokens - t_base) : uint32_t(TM);

    constexpr uint32_t FATIA_G = (TM == 1) ? 128u : 96u;       // 4096 ou 3072 elementos
    constexpr uint32_t PARES_FATIA = FATIA_G * 16u;            // 2048 ou 1536 pares FP16
    alignas(16) __shared__ uint32_t lds_x_f16[TM][PARES_FATIA];
    __shared__ float lds_rms[8];
    const uint32_t grupos_tot = k >> 5;

    const uint32_t linha_base = blockIdx.x * (8u * uint32_t(REP)) + onda;
    float acc[REP][TM];
    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }

    for (uint32_t g0 = 0; g0 < grupos_tot; g0 += FATIA_G) {
        const uint32_t ng = (grupos_tot - g0 < FATIA_G) ? (grupos_tot - g0) : FATIA_G;
        const uint32_t n_pares = ng * 16u;
        const uint32_t c0 = g0 * 32u;
        if constexpr (FUSAO_ENTRADA == 1) {
            constexpr uint32_t OC = uint32_t(dimensoes_mistral5::OCULTO);
            const float a0 = 1.0f / (1.0f + expf(-bf16_para_f32(wide_in_read_logit[0])));
            const float a1 = 1.0f / (1.0f + expf(-bf16_para_f32(wide_in_read_logit[1])));
            const float a2 = 1.0f / (1.0f + expf(-bf16_para_f32(wide_in_read_logit[2])));
            #pragma nounroll
            for (uint32_t m = 0; m < tm; ++m) {
                const uint16_t* r0 = x + uint64_t(t_base + m) * uint64_t(3u * OC);
                const uint16_t* r1 = r0 + OC;
                const uint16_t* r2 = r1 + OC;
                float va[6], vb[6];
                float s2 = 0.0f;
                #pragma unroll
                for (int p = 0; p < 6; ++p) {
                    const uint32_t ip = tid + uint32_t(p * 256);
                    const uint32_t c_lo = ip * 2u;
                    const uint32_t c_hi = c_lo + 1u;
                    const float v0 = fmaf(a0, bf16_para_f32(r0[c_lo]),
                                     fmaf(a1, bf16_para_f32(r1[c_lo]), a2 * bf16_para_f32(r2[c_lo])));
                    const float v1 = fmaf(a0, bf16_para_f32(r0[c_hi]),
                                     fmaf(a1, bf16_para_f32(r1[c_hi]), a2 * bf16_para_f32(r2[c_hi])));
                    va[p] = v0;
                    vb[p] = v1;
                    s2 = fmaf(v0, v0, fmaf(v1, v1, s2));
                }
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) s2 += __shfl_xor(s2, off, 32);
                if (lane == 0u) lds_rms[onda] = s2;
                __syncthreads();
                if (onda == 0u) {
                    float tot = (lane < 8u) ? lds_rms[lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off >= 1; off >>= 1) tot += __shfl_xor(tot, off, 32);
                    if (lane == 0u) lds_rms[0] = rsqrtf(tot / float(OC) + dimensoes_mistral5::NORM_EPS);
                }
                __syncthreads();
                const float inv_rms = lds_rms[0];
                #pragma unroll
                for (int p = 0; p < 6; ++p) {
                    const uint32_t ip = tid + uint32_t(p * 256);
                    const uint32_t c_lo = ip * 2u;
                    const uint32_t c_hi = c_lo + 1u;
                    const uint16_t b0 = f32_para_bf16(va[p] * inv_rms * bf16_para_f32(wide_in_norm[c_lo]));
                    const uint16_t b1 = f32_para_bf16(vb[p] * inv_rms * bf16_para_f32(wide_in_norm[c_hi]));
                    lds_x_f16[m][ip] = par_bf16_para_par_f16(uint32_t(b0) | (uint32_t(b1) << 16));
                }
                __syncthreads();
            }
        } else {
            #pragma nounroll
            for (uint32_t m = 0; m < tm; ++m) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(t_base + m) * k + c0);
                for (uint32_t i = tid; i < n_pares; i += 256u) {
                    lds_x_f16[m][i] = par_bf16_para_par_f16(xp[i]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < REP; ++r) {
            const uint32_t linha = linha_base + uint32_t(r) * 8u;
            if (linha < n) {
                const uint8_t* wl = w_pk + uint64_t(linha) * (k >> 1) + uint64_t(g0) * 16u;
                const uint8_t* sl = w_esc + uint64_t(linha) * grupos_tot + g0;
                for (uint32_t gl = lane; gl < ng; gl += 32u) {
                    const float esc = decodificar_e8m0_f16_escala(sl[gl]);
                    const uint4 pk4 = carregar_peso_nt(wl + uint64_t(gl) * 16u);
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        if (uint32_t(m) < tm) {
                            const uint4* x4 = reinterpret_cast<const uint4*>(lds_x_f16[m] + gl * 16u);
                            acc[r][m] = fmaf(dot32_mxfp4_f16_fast(pk4, x4), esc, acc[r][m]);
                        }
                    }
                }
            }
        }
        if (g0 + FATIA_G < grupos_tot) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < REP; ++r) {
        const uint32_t linha = linha_base + uint32_t(r) * 8u;
        if (linha < n) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (uint32_t(m) < tm) {
                    float a = acc[r][m];
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
                    if (lane == 0u) {
                        const uint64_t idx = uint64_t(t_base + uint32_t(m)) * n + linha;
                        if constexpr (FUSAO_SAIDA == 1) {
                            const float delta = somar ? (bf16_para_f32(y_bf16[idx]) + a) : a;
                            const float da = bf16_para_f32(f32_para_bf16(delta));
                            uint16_t* base = wide_out_buf + uint64_t(t_base + uint32_t(m)) * uint64_t(3u * n) + linha;
                            #pragma unroll
                            for (int st = 0; st < 3; ++st) {
                                const float v = bf16_para_f32(base[uint64_t(st) * n]);
                                const float sig_neg = 1.0f / (1.0f + expf(bf16_para_f32(wide_out_ret[st])));
                                const float rho = 1.0f - dimensoes_mistral5::WIDE_RESIDUAL_MAX_FORGET * sig_neg;
                                const float ww = 2.0f / (1.0f + expf(-bf16_para_f32(wide_out_write[st])));
                                base[uint64_t(st) * n] = f32_para_bf16(fmaf(rho, v, ww * da));
                            }
                        } else if constexpr (FUSAO_SAIDA == 2) {
                            y_bf16[idx] = f32_para_bf16(
                                sqrelu_clamp_seguro_m5(a, dimensoes_mistral5::SQRELU_TANH_CLAMP));
                        } else {
                            y_bf16[idx] = f32_para_bf16(somar ? (bf16_para_f32(y_bf16[idx]) + a) : a);
                        }
                    }
                }
            }
        }
    }
}

/**
 * Projeção INT8 por canal vetorizada (`v_perm_b32` + `v_dot2_f32_f16`) da cabeça `lm_head` (`[262144, 3072]`, `768 MiB`)
 * para `--fast`, amortizando `lds_x_f16` em `64` linhas/CTA (`~3,8 ms` em `M=1` e em cada passo draft MTP!).
 *
 * @tparam TM número de tokens simultâneos (`1` ou `4`)
 * @param x [tokens, 3072] BF16 estados ocultos finais pós-norm
 * @param lm_i8 [262144, 3072] int8 matriz `output.weight` quantizada por canal
 * @param lm_esc [262144] FP32 escalas por token do vocabulário
 * @param logits [tokens, 262144] FP32 saída
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @return void
 * @llmdoc Grid: `(262144 / 64)`, Block: `(256)` (`8` waves32 × `8` linhas/onda = `64` linhas/CTA).
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_lm_head_int8_m16(
    const uint16_t* __restrict__ x,
    const int8_t* __restrict__ lm_i8,
    const float* __restrict__ lm_esc,
    float* __restrict__ logits,
    uint32_t tokens
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t K_PARES = K >> 1;   // 1536 pares FP16
    constexpr uint32_t K16 = K >> 4;       // 192 blocos de 16 int8

    alignas(16) __shared__ uint32_t lds_x_f16[TM][K_PARES];
    #pragma nounroll
    for (uint32_t m = 0; m < tokens; ++m) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + uint64_t(m) * K);
        for (uint32_t i = tid; i < K_PARES; i += 256u) {
            lds_x_f16[m][i] = par_bf16_para_par_f16(xp[i]);
        }
    }
    __syncthreads();

    const uint32_t linha_base = blockIdx.x * 64u + onda;
    for (uint32_t rep = 0; rep < 8u; ++rep) {
        const uint32_t linha = linha_base + rep * 8u;
        if (linha >= uint32_t(dimensoes_mistral5::VOCABULARIO)) break;

        const int8_t* wl = lm_i8 + uint64_t(linha) * K;
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

        for (uint32_t b = lane; b < K16; b += 32u) {
            const uint4 w4 = carregar_peso_nt(wl + b * 16u);
            #pragma nounroll
            for (uint32_t m = 0; m < tokens; ++m) {
                const uint4* x2 = reinterpret_cast<const uint4*>(lds_x_f16[m] + b * 8u);
                acc[m] += dot16_int8_f16_fast(w4, x2);
            }
        }

        const float es = lm_esc[linha];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (uint32_t(m) >= tokens) break;
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
            if (lane == 0u) logits[uint64_t(m) * uint64_t(dimensoes_mistral5::VOCABULARIO) + linha] = a * es;
        }
    }
}

/**
 * Projeção BF16 exata vetorizada 128-bit da cabeça de vocabulário `lm_head` (`[262144, 3072]`) para `TM` tokens
 * simultâneos (`1` para decode `M=1`, `4` para verify MTP `M=4`, `64` linhas por CTA amortizando `lds_x` em 8×).
 *
 * @tparam TM número de tokens simultâneos (`1` ou `4`)
 * @param x [tokens, 3072] BF16 estados ocultos finais pós-norm
 * @param lm_head [262144, 3072] BF16 matriz `output.weight`
 * @param logits [tokens, 262144] FP32 saída
 * @param tokens quantidade efetiva de tokens (`1..TM`)
 * @return void
 * @llmdoc Grid: `(262144 / 64)`, Block: `(256)` (`8` waves32 × `8` linhas/onda = `64` linhas/CTA). Faz cache
 *   cooperativo de `x[TM, 3072]` em LDS uma vez para 64 linhas (8× menos tráfego LDS) e lê `lm_head` em `uint4`
 *   (8 BF16 por instrução), garantindo `0 B/lane` de spill e `δ = 0` bit-idêntico entre `TM=1` e `TM=4`.
 */
template <int TM>
__global__ __launch_bounds__(256, 2)
void mistral5_gemv_bf16_m16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ lm_head,
    float* __restrict__ logits,
    uint32_t tokens
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    constexpr uint32_t K = uint32_t(dimensoes_mistral5::OCULTO);
    constexpr uint32_t K8 = K >> 3;  // 384 uint4 por vetor

    alignas(16) __shared__ uint16_t lds_x[TM][K];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        if (uint32_t(m) < tokens) {
            const uint4* src4 = reinterpret_cast<const uint4*>(x + uint64_t(m) * K);
            uint4* dst4 = reinterpret_cast<uint4*>(lds_x[m]);
            for (uint32_t i = tid; i < K8; i += 256u) dst4[i] = src4[i];
        }
    }
    __syncthreads();

    const uint32_t linha_base = blockIdx.x * 64u + onda;
    for (uint32_t rep = 0; rep < 8u; ++rep) {
        const uint32_t linha = linha_base + rep * 8u;
        if (linha >= uint32_t(dimensoes_mistral5::VOCABULARIO)) break;

        const uint4* wl4 = reinterpret_cast<const uint4*>(lm_head + uint64_t(linha) * K);
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

        for (uint32_t c8 = lane; c8 < K8; c8 += 32u) {
            const uint4 w4 = wl4[c8];
            const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma nounroll
            for (uint32_t m = 0; m < tokens; ++m) {
                const uint4 xv = reinterpret_cast<const uint4*>(lds_x[m])[c8];
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                float s = acc[m];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    s = fmaf(bf16_para_f32(uint16_t(ww[q] & 0xFFFFu)), bf16_para_f32(uint16_t(xw[q] & 0xFFFFu)), s);
                    s = fmaf(bf16_para_f32(uint16_t(ww[q] >> 16)), bf16_para_f32(uint16_t(xw[q] >> 16)), s);
                }
                acc[m] = s;
            }
        }

        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (uint32_t(m) >= tokens) break;
            float a = acc[m];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) a += __shfl_xor(a, off, 32);
            if (lane == 0u) logits[uint64_t(m) * uint64_t(dimensoes_mistral5::VOCABULARIO) + linha] = a;
        }
    }
}

/**
 * Ativação `squared_relu` com clamp `tanh_clamp_scale = 16.0` in-place (Dense FFN e Shared Experts).
 *
 * @param dados [total] BF16 atualizado in-place
 * @param total quantidade total de elementos
 * @param clamp_scale escala do clamp (`16.0f`)
 * @return void
 * @llmdoc Grid: `((total + 255) / 256)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_sqrelu_clamp_m16(uint16_t* __restrict__ dados, uint64_t total, float clamp_scale) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (idx >= total) return;
    dados[idx] = f32_para_bf16(sqrelu_clamp_seguro_m5(bf16_para_f32(dados[idx]), clamp_scale));
}

/**
 * Seleciona os `k_sel` (`<= 2048`) maiores escores do Lightning Indexer DSA em `[0 .. comprimento)` via Radix Select
 * exato em `O(comprimento)` (`4` passadas de histograma de 8 bits em LDS + `2` varreduras de coleta, sem alterar o
 * buffer de entrada).
 *
 * @param pontuacoes [comprimento] FP32 escores por posição (somente leitura)
 * @param indices_out [k_sel] int32 posições selecionadas
 * @param comprimento número total de posições válidas
 * @param k_sel quantidade de posições a selecionar (`min(comprimento, 2048)`)
 * @return void
 * @llmdoc Grid: `(1)`, Block: `(256)` (`0 B/lane` spill). Reduz de `2048 × comprimento` para `6 × comprimento`
 *   leituras de memória em contextos longos (`128k–262k`), selecionando exatamente os `k_sel` maiores valores
 *   (desempate determinístico pelos menores índices na fronteira `chave == chave_corte`).
 */
__global__ __launch_bounds__(256, 4)
void mistral5_dsa_topk_selecionar_m16(
    const float* __restrict__ pontuacoes,
    int32_t* __restrict__ indices_out,
    uint32_t comprimento,
    uint32_t k_sel
) {
    const uint32_t tid = threadIdx.x;
    if (comprimento <= k_sel) {
        for (uint32_t i = tid; i < comprimento; i += 256u) indices_out[i] = int32_t(i);
        return;
    }

    __shared__ uint32_t lds_hist[256];
    __shared__ uint32_t lds_prefixo;
    __shared__ uint32_t lds_faltam;
    __shared__ uint32_t lds_gravados;
    __shared__ uint32_t lds_nao_finito;

    if (tid == 0u) {
        lds_prefixo = 0u;
        lds_faltam = k_sel;
        lds_gravados = 0u;
        lds_nao_finito = 0u;
    }
    __syncthreads();

    uint32_t mascara_acima = 0u;
    for (int passo = 0; passo < 4; ++passo) {
        const uint32_t shift = uint32_t(24 - passo * 8);
        const uint32_t pref = lds_prefixo;
        lds_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < comprimento; i += 256u) {
            const float v = pontuacoes[i];
            if (passo == 0 && !isfinite(v)) atomicOr(&lds_nao_finito, 1u);
            const uint32_t chave = float_para_ordenavel_u32(v);
            if ((chave & mascara_acima) == pref) {
                const uint32_t balde = (chave >> shift) & 0xFFu;
                atomicAdd(&lds_hist[balde], 1u);
            }
        }
        __syncthreads();

        if (passo == 0 && lds_nao_finito != 0u) {
            if (tid == 0u) indices_out[0] = -1;
            return;
        }

        if (tid == 0u) {
            uint32_t acum = 0u;
            uint32_t escolhido = 0u;
            const uint32_t alvo = lds_faltam;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = lds_hist[b];
                if (acum + cnt >= alvo) {
                    escolhido = uint32_t(b);
                    lds_faltam = alvo - acum;
                    break;
                }
                acum += cnt;
            }
            lds_prefixo = pref | (escolhido << shift);
        }
        mascara_acima |= (0xFFu << shift);
        __syncthreads();
    }

    const uint32_t chave_corte = lds_prefixo;
    const uint32_t lane = tid & 31u;
    const uint32_t onda = tid >> 5;
    __shared__ uint32_t lds_ondas[8];

    // Passada 5 determinística (ordem estritamente crescente de índice 0..comprimento-1, zero atomicAdd):
    // garante δ = 0 bit-exato em contextos > 2048 entre execuções e entre M=1 e verify MTP M=4.
    for (uint32_t base = 0u; base < comprimento; base += 256u) {
        const uint32_t idx = base + tid;
        const bool maior = (idx < comprimento) && (float_para_ordenavel_u32(pontuacoes[idx]) > chave_corte);
        const uint64_t masc = __ballot(maior);
        const uint32_t m32 = uint32_t(masc);
        const uint32_t masc_antes = (lane == 0u) ? 0u : ((1u << lane) - 1u);
        const uint32_t rank_lane = uint32_t(__popc(m32 & masc_antes));
        const uint32_t cnt_onda = uint32_t(__popc(m32));
        if (lane == 0u) lds_ondas[onda] = cnt_onda;
        __syncthreads();
        const uint32_t base_grav = lds_gravados;
        uint32_t pref_onda = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < onda) pref_onda += lds_ondas[w];
        }
        if (maior) {
            const uint32_t pos = base_grav + pref_onda + rank_lane;
            if (pos < k_sel) indices_out[pos] = int32_t(idx);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot_bloco = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot_bloco += lds_ondas[w];
            lds_gravados = base_grav + tot_bloco;
        }
        __syncthreads();
    }

    // Passada 6: completa exatamente até k_sel com os menores índices cujo valor iguala chave_corte.
    if (tid == 0u) {
        uint32_t pos = lds_gravados;
        for (uint32_t i = 0u; i < comprimento && pos < k_sel; ++i) {
            if (float_para_ordenavel_u32(pontuacoes[i]) == chave_corte) {
                indices_out[pos++] = int32_t(i);
            }
        }
    }
}

/**
 * Argmax determinístico em `M` blocos sobre os `262.144` logits do vocabulário Tekken v15 (desempate pelo menor ID),
 * emitindo sentinela `-1` (`fail-loud`) caso qualquer logit seja não-finito (`NaN`/`±Inf`).
 *
 * @param logits [M, 262144] FP32
 * @param token_out [M] int32 tokens vencedores (ou `-1` se qualquer logit do token for não-finito)
 * @param tokens quantidade M (`1..4`)
 * @return void
 * @llmdoc Grid: `(tokens)`, Block: `(256)` (`1024` logits por thread), `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 4)
void mistral5_argmax_vocab_m16(const float* __restrict__ logits, int32_t* __restrict__ token_out, uint32_t tokens) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const float* lg = logits + uint64_t(t) * uint64_t(dimensoes_mistral5::VOCABULARIO);
    float melhor = -INFINITY;
    int32_t melhor_id = 0;
    int32_t nfin_local = 0;
    for (uint32_t i = tid; i < uint32_t(dimensoes_mistral5::VOCABULARIO); i += 256u) {
        const float v = lg[i];
        if (!isfinite(v)) {
            nfin_local = 1;
        } else if (v > melhor || (v == melhor && int32_t(i) < melhor_id)) {
            melhor = v;
            melhor_id = int32_t(i);
        }
    }
    __shared__ float lds_val[256];
    __shared__ int32_t lds_id[256];
    __shared__ int32_t lds_nfin;
    if (tid == 0u) lds_nfin = 0;
    lds_val[tid] = melhor;
    lds_id[tid] = melhor_id;
    __syncthreads();
    if (nfin_local != 0) atomicOr(&lds_nfin, 1);
    __syncthreads();
    for (uint32_t s = 128u; s >= 1u; s >>= 1) {
        if (tid < s) {
            const float vo = lds_val[tid + s];
            const int32_t io = lds_id[tid + s];
            if (vo > lds_val[tid] || (vo == lds_val[tid] && io < lds_id[tid])) {
                lds_val[tid] = vo;
                lds_id[tid] = io;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) token_out[t] = (lds_nfin != 0) ? -1 : lds_id[0];
}

}  // namespace megakernel::mistral5

namespace megakernel::host_win::mistral5 {

/**
 * Estado dinâmico RAII de uma vaga de atendimento do Mistral 5 Nano na GPU HIP.
 *
 * @llmdoc Aloca os 32 estados GDP em blocos contíguos (`24 MiB` estado S + `6,19 MiB` conv) com 3 snapshots
 *   para rollback instantâneo (`2` cópias D2D) na verificação MTP `M=4`, os 8 bancos paginados de KV+indexador
 *   DSA FP8 + 1 banco dedicado do MTP, stream dedicado não-bloqueante e grafos HIP capturados (`M=1`, `M=4`, `MTP`).
 */
struct EstadoVagaMistral5HIP {
    uint32_t contexto_max = 0;
    uint32_t num_paginas = 0;
    uint32_t posicao_atual = 0;
    uint32_t mtp_kv_posicao = 0;
    uint32_t max_tokens_passo = 16;
    bool ultimo_oculto_pronto = false;
    bool contaminada = false;

    // Estado do MTP adaptativo/híbrido (M=2 <-> M=4) e Prompt Lookup por vaga (reiniciado a cada nova requisição)
    float mtp_ema_aceitos = 2.5f;
    uint32_t mtp_pular_restantes = 0u;
    uint32_t mtp_pausa_atual = 4u;
    uint32_t mtp_rodadas_baixas = 0u;
    uint32_t mtp_streak_cheio = 0u;
    bool mtp_em_m4 = false;
    std::vector<int32_t> historico_tokens;  ///< Histórico confirmado `[0 .. posicao_atual)` para Prompt Lookup CPU
    uint32_t lookup_falhas_seguidas = 0u;
    uint32_t lookup_pular_restantes = 0u;
    megakernel::amostragem::ConfigAmostragemReq amostragem{}; ///< Amostragem da requisição (`temperatura==0` = greedy)

    // Stream dedicado não-bloqueante + grafos HIP capturados para contexto curto (`pos + M <= 2048`)
    hipStream_t stream_exec = nullptr;
    hipGraphExec_t grafo_m_curto[4] = {nullptr, nullptr, nullptr, nullptr};       ///< M = 1..4 greedy (`T == 0`)
    hipGraphExec_t grafo_m_curto_stoch[4] = {nullptr, nullptr, nullptr, nullptr}; ///< M = 1..4 estocástico (`T > 0`)
    hipGraphExec_t grafo_mtp_curto = nullptr;
    uint32_t* d_pos_atual = nullptr;      ///< [1] uint32 posição base atual (para nós DSA no grafo HIP)
    uint32_t* d_pos_mtp = nullptr;        ///< [1] uint32 posição MTP atual (para nós DSA do MTP no grafo HIP)
    megakernel::amostragem::ParamAmostragemDev* d_param_amostragem = nullptr; ///< [1] parâmetros de amostragem (32 B)

    // 32 camadas GDP em blocos contíguos + 3 snapshots (t=0,1,2) para rollback O(1) no MTP M=4
    static constexpr uint64_t FLOATS_S_POR_CAMADA =
        uint64_t(dimensoes_mistral5::GDP_CABECAS_QK) * dimensoes_mistral5::GDP_DIM_V_CABECA *
        dimensoes_mistral5::GDP_DIM_QK_CABECA;
    static constexpr uint64_t FLOATS_S_TOTAL = uint64_t(dimensoes_mistral5::CAMADAS_GDP) * FLOATS_S_POR_CAMADA;
    static constexpr uint64_t FLOATS_CONV_Q = uint64_t(dimensoes_mistral5::GDP_DIM_Q) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_K = uint64_t(dimensoes_mistral5::GDP_DIM_K) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_V = uint64_t(dimensoes_mistral5::GDP_DIM_V) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_POR_CAMADA = FLOATS_CONV_Q + FLOATS_CONV_K + FLOATS_CONV_V;
    static constexpr uint64_t FLOATS_CONV_TOTAL = uint64_t(dimensoes_mistral5::CAMADAS_GDP) * FLOATS_CONV_POR_CAMADA;

    float* gdp_estado_s_bloco = nullptr;  ///< [32, 24, 64, 128] FP32 contíguo (24 MiB)
    float* gdp_conv_bloco = nullptr;      ///< [32, 16896, 3] FP32 contíguo (6,19 MiB)
    float* gdp_snap_s_bloco = nullptr;    ///< [3, 32, 24, 64, 128] FP32 snapshots t=0..2 (72 MiB)
    float* gdp_snap_conv_bloco = nullptr; ///< [3, 32, 16896, 3] FP32 snapshots t=0..2 (18,56 MiB)
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_estado_s{};
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_conv_q{};
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_conv_k{};
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_conv_v{};

    // 8 camadas DSA do tronco + 1 camada DSA dedicada do MTP (índice 8) paginadas em FP8
    static constexpr int CAMADAS_DSA_TOTAL = dimensoes_mistral5::CAMADAS_DSA + 1;
    int32_t* tabela_paginas = nullptr;
    std::array<uint8_t*, CAMADAS_DSA_TOTAL> dsa_k_fp8{};
    std::array<float*, CAMADAS_DSA_TOTAL> dsa_k_esc{};
    std::array<uint8_t*, CAMADAS_DSA_TOTAL> dsa_v_fp8{};
    std::array<float*, CAMADAS_DSA_TOTAL> dsa_v_esc{};
    std::array<uint8_t*, CAMADAS_DSA_TOTAL> dsa_idx_k_fp8{};
    std::array<float*, CAMADAS_DSA_TOTAL> dsa_idx_k_esc{};

    // Buffers de ativação/scratch do passo (`<= max_tokens_passo`)
    uint16_t* wide_buf = nullptr;          ///< [M, 3, 3072] BF16
    uint16_t* x_norm = nullptr;            ///< [M, 3072] BF16
    uint16_t* x_idx_q_norm = nullptr;      ///< [M, 3072] BF16 (saída de `indexer.q_input_norm`)
    uint16_t* x_moe_norm = nullptr;        ///< [M, 3072] BF16 (ramo shortcut MoE paralelo)
    uint16_t* y_bloco = nullptr;           ///< [M, 3072] BF16 saída do mixer ou FFN
    uint16_t* y_moe = nullptr;             ///< [M, 3072] BF16 saída do Shortcut MoE
    uint16_t* buf_readout_passo = nullptr; ///< [M, 3072] BF16 estados ocultos finais pós-norm dos tokens do passo
    uint16_t* buf_oculto_ultimo = nullptr; ///< [3072] BF16 estado oculto final pós-norm do último token
    uint16_t* buf_mtp_h = nullptr;         ///< [3072] BF16 estado oculto corrente da cadeia MTP
    uint16_t* buf_mtp_h0 = nullptr;        ///< [M, 3072] BF16 saída de `mtp_linear` (base residual do bloco MTP)
    uint16_t* buf_q = nullptr;             ///< [M, 4096] BF16 (DSA 4096)
    uint16_t* buf_k = nullptr;             ///< [M, 256] BF16 (DSA 256)
    uint16_t* buf_v = nullptr;             ///< [M, 256] BF16 (DSA 256)
    uint16_t* buf_gdp_in = nullptr;        ///< [M, 18432] BF16 saída fundida `[q|k|v|z_gate]` de `w_in_proj`
    uint16_t* buf_gdp_bd = nullptr;        ///< [M, 96] BF16 saída fundida `[beta|decay]` de `w_beta_decay`
    float* buf_gdp_qkv_f32 = nullptr;      ///< [M, 16896] FP32 pós-conv+SiLU contíguo `[q|k|v]`
    uint16_t* buf_o_gdp = nullptr;         ///< [M, 1536] BF16 saída `gdp_recorrencia_h3_m16`
    uint16_t* buf_idx_q = nullptr;         ///< [M, 512] BF16
    uint16_t* buf_idx_k = nullptr;         ///< [M, 128] BF16
    uint16_t* buf_idx_w = nullptr;         ///< [M, 4] BF16
    uint16_t* buf_ffn_inter = nullptr;     ///< [M, 12288] BF16 (Dense FFN / Shared 4096 / DSA out 4096)
    float* buf_router_logits = nullptr;    ///< [M, 512] FP32
    int32_t* buf_expert_ids = nullptr;     ///< [M, 10] int32
    float* buf_expert_pesos = nullptr;     ///< [M, 10] FP32
    uint16_t* buf_latente_in = nullptr;    ///< [M, 768] BF16
    uint16_t* buf_latente_norm = nullptr;  ///< [M, 768] BF16
    uint16_t* buf_moe_h = nullptr;         ///< [M, 10, 4096] BF16
    float* buf_moe_parcial_f32 = nullptr;  ///< [4, 10, 768] FP32 (saída deduplicada de `w2` para M=2..4)
    uint32_t* buf_m4_n_unicos = nullptr;   ///< [1] uint32 quantidade de experts distintos em M=2..4
    int32_t* buf_m4_exp_u = nullptr;       ///< [40] int32 IDs de experts distintos
    uint8_t* buf_m4_cnt_u = nullptr;       ///< [40] uint8 contagem por expert distinto
    uint32_t* buf_m4_pares_u = nullptr;    ///< [40] uint32 pares `(tok << 4) | slot` empacotados
    unsigned int* buf_m4_unicos_diag = nullptr; ///< [1] uint32 acumulador diagnóstico de experts únicos no perfil
    uint16_t* buf_latente_out = nullptr;   ///< [M, 768] BF16
    float* buf_dsa_parciais = nullptr;     ///< [M, 32, 4128] FP32 softmax parciais da atenção dividida
    uint16_t* buf_mtp_cat = nullptr;       ///< [M, 6144] BF16 (`mtp_norm_e || mtp_norm_h`)
    float* buf_logits_vocab = nullptr;     ///< [4, 262144] FP32 (modo Normal BF16 ou triagem desativada)
    float* buf_lm_sup = nullptr;           ///< [4, 16384] FP32 cotas superiores da triagem 2-planos
    int32_t* buf_lm_inf = nullptr;         ///< [4] int32 maior limite inferior da triagem (init INT32_MIN)
    int32_t* buf_lm_nfin = nullptr;        ///< [4] int32 detector de não-finito da triagem
    uint32_t* buf_lm_xf16 = nullptr;       ///< [4, 1536] U32 pares FP16 para o refino INT8 exato
    megakernel::mistral5::ParcialCabecaM5* buf_lm_parcial = nullptr; ///< [80 * 4] redução inter-blocos do refino
    unsigned int* buf_lm_ticket = nullptr; ///< [1] contador atômico de último bloco do refino
    int32_t* buf_tokens_in = nullptr;      ///< [M] int32
    int32_t* buf_token_out = nullptr;      ///< [4] int32
    uint16_t* buf_visao_emb = nullptr;     ///< [max_linhas_visao, 3072] BF16 embeddings Pixtral da requisição
    int32_t* buf_visao_idx = nullptr;      ///< [M] int32 índices em buf_visao_emb (-1 para texto)
    uint32_t max_linhas_visao = 0u;

    // Bloco host fixado (pinned via hipHostMalloc) para H2D/D2H assíncronos sem staging de memória paginada
    void* bloco_host_fixado_ = nullptr;
    int32_t* h_tokens_in = nullptr;
    int32_t* h_visao_idx = nullptr;
    int32_t* h_token_out = nullptr;
    uint32_t* h_pos_atual = nullptr;
    uint32_t* h_pos_mtp = nullptr;
    megakernel::amostragem::ParamAmostragemDev* h_param_amostragem = nullptr;

    std::vector<void*> alocacoes_;

    EstadoVagaMistral5HIP() = default;
    EstadoVagaMistral5HIP(const EstadoVagaMistral5HIP&) = delete;
    EstadoVagaMistral5HIP& operator=(const EstadoVagaMistral5HIP&) = delete;
    ~EstadoVagaMistral5HIP() { liberar(); }

    /**
     * Inicializa e zera toda a memória de uma vaga para `contexto` tokens e passos de até `max_m` tokens.
     *
     * @param contexto comprimento máximo da vaga (múltiplo de 16)
     * @param max_m máximo de tokens por passo (padrão 16)
     * @param linhas_visao capacidade de embeddings visuais Pixtral por vaga (`0` = texto puro)
     * @return void
     * @throws std::invalid_argument se `contexto` ou `max_m` forem inválidos
     * @throws std::runtime_error erro HIP
     */
    void inicializar(uint32_t contexto, uint32_t max_m = 16, uint32_t linhas_visao = 0u) {
        if (contexto == 0 || (contexto % 16u) != 0u || max_m == 0) {
            throw std::invalid_argument("EstadoVagaMistral5HIP: context must be a multiple of 16 and > 0");
        }
        liberar();
        contexto_max = contexto;
        num_paginas = contexto / 16u;
        max_tokens_passo = max_m;
        max_linhas_visao = linhas_visao;
        posicao_atual = 0;
        mtp_kv_posicao = 0;
        ultimo_oculto_pronto = false;
        contaminada = false;
        historico_tokens.clear();
        lookup_falhas_seguidas = 0u;
        lookup_pular_restantes = 0u;
        amostragem = {};

        if (hipStreamCreateWithFlags(&stream_exec, hipStreamNonBlocking) != hipSuccess) {
            stream_exec = nullptr;
            throw std::runtime_error("EstadoVagaMistral5HIP: hipStreamCreateWithFlags failed");
        }

        auto alocar_z = [&](size_t bytes) -> void* {
            const size_t al = ((bytes + 255u) / 256u) * 256u;
            alocacoes_.reserve(alocacoes_.size() + 1u);
            void* p = nullptr;
            if (hipMalloc(&p, al) != hipSuccess || hipMemset(p, 0, al) != hipSuccess) {
                if (p) (void)hipFree(p);
                throw std::runtime_error("EstadoVagaMistral5HIP: hipMalloc/hipMemset failure");
            }
            alocacoes_.push_back(p);
            return p;
        };

        using namespace dimensoes_mistral5;
        d_pos_atual = static_cast<uint32_t*>(alocar_z(sizeof(uint32_t)));
        d_pos_mtp = static_cast<uint32_t*>(alocar_z(sizeof(uint32_t)));
        d_param_amostragem = static_cast<megakernel::amostragem::ParamAmostragemDev*>(
            alocar_z(sizeof(megakernel::amostragem::ParamAmostragemDev)));

        gdp_estado_s_bloco = static_cast<float*>(alocar_z(size_t(FLOATS_S_TOTAL) * sizeof(float)));
        gdp_conv_bloco = static_cast<float*>(alocar_z(size_t(FLOATS_CONV_TOTAL) * sizeof(float)));
        gdp_snap_s_bloco = static_cast<float*>(alocar_z(3u * size_t(FLOATS_S_TOTAL) * sizeof(float)));
        gdp_snap_conv_bloco = static_cast<float*>(alocar_z(3u * size_t(FLOATS_CONV_TOTAL) * sizeof(float)));
        for (int i = 0; i < CAMADAS_GDP; ++i) {
            gdp_estado_s[i] = gdp_estado_s_bloco + uint64_t(i) * FLOATS_S_POR_CAMADA;
            float* cbase = gdp_conv_bloco + uint64_t(i) * FLOATS_CONV_POR_CAMADA;
            gdp_conv_q[i] = cbase;
            gdp_conv_k[i] = cbase + FLOATS_CONV_Q;
            gdp_conv_v[i] = cbase + FLOATS_CONV_Q + FLOATS_CONV_K;
        }

        tabela_paginas = static_cast<int32_t*>(alocar_z(size_t(num_paginas) * sizeof(int32_t)));
        std::vector<int32_t> mapa_ident(num_paginas);
        for (uint32_t p = 0; p < num_paginas; ++p) mapa_ident[p] = int32_t(p);
        if (hipMemcpy(tabela_paginas, mapa_ident.data(), size_t(num_paginas) * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error("EstadoVagaMistral5HIP: hipMemcpy of tabela_paginas failed");
        }
        for (int i = 0; i < CAMADAS_DSA_TOTAL; ++i) {
            dsa_k_fp8[i] = static_cast<uint8_t*>(alocar_z(size_t(contexto) * DSA_DIM_CABECA));
            dsa_k_esc[i] = static_cast<float*>(alocar_z(size_t(contexto) * sizeof(float)));
            dsa_v_fp8[i] = static_cast<uint8_t*>(alocar_z(size_t(contexto) * DSA_DIM_CABECA));
            dsa_v_esc[i] = static_cast<float*>(alocar_z(size_t(contexto) * sizeof(float)));
            dsa_idx_k_fp8[i] = static_cast<uint8_t*>(alocar_z(size_t(contexto) * DSA_IDX_DIM));
            dsa_idx_k_esc[i] = static_cast<float*>(alocar_z(size_t(contexto) * sizeof(float)));
        }

        const size_t M = max_m;
        wide_buf = static_cast<uint16_t*>(alocar_z(M * WIDE_RESIDUAL_LARGURA * sizeof(uint16_t)));
        x_norm = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        x_idx_q_norm = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        x_moe_norm = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        y_bloco = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        y_moe = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        buf_readout_passo = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        buf_oculto_ultimo = static_cast<uint16_t*>(alocar_z(OCULTO * sizeof(uint16_t)));
        buf_mtp_h = static_cast<uint16_t*>(alocar_z(OCULTO * sizeof(uint16_t)));
        buf_mtp_h0 = static_cast<uint16_t*>(alocar_z(M * OCULTO * sizeof(uint16_t)));
        buf_q = static_cast<uint16_t*>(alocar_z(M * DSA_DIM_Q * sizeof(uint16_t)));
        buf_k = static_cast<uint16_t*>(alocar_z(M * DSA_DIM_CABECA * sizeof(uint16_t)));
        buf_v = static_cast<uint16_t*>(alocar_z(M * DSA_DIM_CABECA * sizeof(uint16_t)));
        buf_gdp_in = static_cast<uint16_t*>(alocar_z(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA) * sizeof(uint16_t)));
        buf_gdp_bd = static_cast<uint16_t*>(alocar_z(M * (GDP_LINHAS_BETA + GDP_LINHAS_DECAY) * sizeof(uint16_t)));
        buf_gdp_qkv_f32 = static_cast<float*>(alocar_z(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V) * sizeof(float)));
        buf_o_gdp = static_cast<uint16_t*>(alocar_z(M * GDP_DIM_SAIDA * sizeof(uint16_t)));
        buf_idx_q = static_cast<uint16_t*>(alocar_z(M * DSA_IDX_DIM_Q * sizeof(uint16_t)));
        buf_idx_k = static_cast<uint16_t*>(alocar_z(M * DSA_IDX_DIM * sizeof(uint16_t)));
        buf_idx_w = static_cast<uint16_t*>(alocar_z(M * DSA_IDX_CABECAS * sizeof(uint16_t)));
        buf_ffn_inter = static_cast<uint16_t*>(alocar_z(M * DENSA_INTERMEDIARIO * sizeof(uint16_t)));
        buf_router_logits = static_cast<float*>(alocar_z(M * EXPERTS * sizeof(float)));
        buf_expert_ids = static_cast<int32_t*>(alocar_z(M * TOPK * sizeof(int32_t)));
        buf_expert_pesos = static_cast<float*>(alocar_z(M * TOPK * sizeof(float)));
        buf_latente_in = static_cast<uint16_t*>(alocar_z(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_latente_norm = static_cast<uint16_t*>(alocar_z(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_moe_h = static_cast<uint16_t*>(alocar_z(M * TOPK * MOE_INTERMEDIARIO * sizeof(uint16_t)));
        buf_moe_parcial_f32 = static_cast<float*>(alocar_z(M * TOPK * MOE_LATENTE * sizeof(float)));
        buf_m4_n_unicos = static_cast<uint32_t*>(alocar_z(sizeof(uint32_t)));
        buf_m4_exp_u = static_cast<int32_t*>(alocar_z(40u * sizeof(int32_t)));
        buf_m4_cnt_u = static_cast<uint8_t*>(alocar_z(40u * sizeof(uint8_t)));
        buf_m4_pares_u = static_cast<uint32_t*>(alocar_z(40u * sizeof(uint32_t)));
        buf_m4_unicos_diag = static_cast<unsigned int*>(alocar_z(sizeof(unsigned int)));
        buf_latente_out = static_cast<uint16_t*>(alocar_z(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_dsa_parciais = static_cast<float*>(alocar_z(
            M * megakernel::mistral5::DSA_PEDACOS_DECODE * megakernel::mistral5::DSA_FLOATS_PARCIAL * sizeof(float)));
        buf_mtp_cat = static_cast<uint16_t*>(alocar_z(M * 2u * OCULTO * sizeof(uint16_t)));
        buf_logits_vocab = static_cast<float*>(alocar_z(4u * size_t(VOCABULARIO) * sizeof(float)));
        buf_lm_sup = static_cast<float*>(alocar_z(4u * size_t(megakernel::mistral5::M5_CABECA_TILES) * sizeof(float)));
        buf_lm_inf = static_cast<int32_t*>(alocar_z(4u * sizeof(int32_t)));
        {
            const int32_t inf_init[4] = {INT32_MIN, INT32_MIN, INT32_MIN, INT32_MIN};
            if (hipMemcpy(buf_lm_inf, inf_init, sizeof(inf_init), hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("EstadoVagaMistral5HIP: hipMemcpy of buf_lm_inf failed");
            }
        }
        buf_lm_nfin = static_cast<int32_t*>(alocar_z(4u * sizeof(int32_t)));
        buf_lm_xf16 = static_cast<uint32_t*>(alocar_z(4u * size_t(OCULTO / 2u) * sizeof(uint32_t)));
        buf_lm_parcial = static_cast<megakernel::mistral5::ParcialCabecaM5*>(
            alocar_z(size_t(megakernel::mistral5::M5_CABECA_BLOCOS) * 4u * sizeof(megakernel::mistral5::ParcialCabecaM5)));
        buf_lm_ticket = static_cast<unsigned int*>(alocar_z(sizeof(unsigned int)));
        buf_tokens_in = static_cast<int32_t*>(alocar_z(M * sizeof(int32_t)));
        buf_token_out = static_cast<int32_t*>(alocar_z(4u * sizeof(int32_t)));
        if (max_linhas_visao > 0u) {
            buf_visao_emb = static_cast<uint16_t*>(alocar_z(size_t(max_linhas_visao) * OCULTO * sizeof(uint16_t)));
            buf_visao_idx = static_cast<int32_t*>(alocar_z(M * sizeof(int32_t)));
        }

        const auto alinhar64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
        const size_t tam_tok_in = std::max<size_t>(M, 4u) * sizeof(int32_t);
        const size_t off_tok_in = 0u;
        const size_t off_vis_idx = alinhar64(off_tok_in + tam_tok_in);
        const size_t tam_vis_idx = (max_linhas_visao > 0u) ? (M * sizeof(int32_t)) : 0u;
        const size_t off_tok_out = alinhar64(off_vis_idx + tam_vis_idx);
        const size_t off_pos_at = alinhar64(off_tok_out + 4u * sizeof(int32_t));
        const size_t off_pos_mtp = alinhar64(off_pos_at + sizeof(uint32_t));
        const size_t off_param_am = alinhar64(off_pos_mtp + sizeof(uint32_t));
        const size_t total_fixado = alinhar64(off_param_am + sizeof(megakernel::amostragem::ParamAmostragemDev));
        if (hipHostMalloc(&bloco_host_fixado_, total_fixado, hipHostMallocDefault) != hipSuccess) {
            bloco_host_fixado_ = nullptr;
            throw std::runtime_error("EstadoVagaMistral5HIP: hipHostMalloc failure");
        }
        std::memset(bloco_host_fixado_, 0, total_fixado);
        auto* base_h = static_cast<uint8_t*>(bloco_host_fixado_);
        h_tokens_in = reinterpret_cast<int32_t*>(base_h + off_tok_in);
        h_visao_idx = (max_linhas_visao > 0u) ? reinterpret_cast<int32_t*>(base_h + off_vis_idx) : nullptr;
        h_token_out = reinterpret_cast<int32_t*>(base_h + off_tok_out);
        h_pos_atual = reinterpret_cast<uint32_t*>(base_h + off_pos_at);
        h_pos_mtp = reinterpret_cast<uint32_t*>(base_h + off_pos_mtp);
        h_param_amostragem = reinterpret_cast<megakernel::amostragem::ParamAmostragemDev*>(base_h + off_param_am);
    }

    /** @return void @llmdoc Sincroniza o stream da vaga, destrói grafos HIP capturados, stream dedicado, bloco host fixado e libera todos os buffers da vaga sem lançar. */
    void liberar() noexcept {
        if (stream_exec) { (void)hipStreamSynchronize(stream_exec); }
        for (int i = 0; i < 4; ++i) {
            if (grafo_m_curto[i]) { (void)hipGraphExecDestroy(grafo_m_curto[i]); grafo_m_curto[i] = nullptr; }
            if (grafo_m_curto_stoch[i]) { (void)hipGraphExecDestroy(grafo_m_curto_stoch[i]); grafo_m_curto_stoch[i] = nullptr; }
        }
        if (grafo_mtp_curto) { (void)hipGraphExecDestroy(grafo_mtp_curto); grafo_mtp_curto = nullptr; }
        if (stream_exec) { (void)hipStreamDestroy(stream_exec); stream_exec = nullptr; }
        if (bloco_host_fixado_) { (void)hipHostFree(bloco_host_fixado_); bloco_host_fixado_ = nullptr; }
        h_tokens_in = nullptr;
        h_visao_idx = nullptr;
        h_token_out = nullptr;
        h_pos_atual = nullptr;
        h_pos_mtp = nullptr;
        h_param_amostragem = nullptr;
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            if (*it) (void)hipFree(*it);
        }
        alocacoes_.clear();
        gdp_estado_s_bloco = nullptr;
        gdp_conv_bloco = nullptr;
        gdp_snap_s_bloco = nullptr;
        gdp_snap_conv_bloco = nullptr;
        d_pos_atual = nullptr;
        d_pos_mtp = nullptr;
        d_param_amostragem = nullptr;
        amostragem = {};
        buf_visao_emb = nullptr;
        buf_visao_idx = nullptr;
        max_linhas_visao = 0u;
        contexto_max = 0;
        num_paginas = 0;
        posicao_atual = 0;
        mtp_kv_posicao = 0;
        ultimo_oculto_pronto = false;
        contaminada = false;
        historico_tokens.clear();
        lookup_falhas_seguidas = 0u;
        lookup_pular_restantes = 0u;
    }
};

/**
 * Arena compartilhada única (`~670 MiB`, independente do número de vagas) para prefill WMMA ladrilhado em blocos
 * de até `M_MAX = 2048` tokens no `ExecutorMistral5HIP`, reservada na abertura por `reservar_arena` quando o
 * contexto passa de `2048` (senão, alocada na primeira chamada de prefill).
 *
 * @llmdoc Mantém `EstadoVagaMistral5HIP` compacto para decode/verify (`M <= 16`) enquanto libera blocos de até 2.048
 *   tokens com reuso `64×`/`128×` em GEMM WMMA e `~40×` nos experts Delta-E8M0 do Latent MoE. Os buffers `*_dsa_lote`
 *   também servem o decode e o draft MTP acima de `2048` tokens; é seguro porque o motor executa uma vaga por vez e
 *   sincroniza o fluxo ao fim de cada passo.
 */
struct ArenaPrefillMistral5HIP {
    static constexpr uint32_t M_MAX = 2048u;
    static constexpr uint32_t DSA_LOTE_MAX_M = 64u;
    static constexpr uint32_t DSA_LOTE_SCORES_FLOATS = 4u * 1024u * 1024u;  ///< 16 MiB fixos (64×64k ou 16×262k)
    bool pronta = false;

    uint16_t* wide_buf = nullptr;          ///< [2048, 3, 3072] BF16
    uint16_t* x_norm = nullptr;            ///< [2048, 3072] BF16
    uint16_t* x_idx_q_norm = nullptr;      ///< [2048, 3072] BF16
    uint16_t* x_moe_norm = nullptr;        ///< [2048, 3072] BF16
    uint16_t* y_bloco = nullptr;           ///< [2048, 3072] BF16
    uint16_t* y_moe = nullptr;             ///< [2048, 3072] BF16
    uint16_t* buf_readout_passo = nullptr; ///< [2048, 3072] BF16
    uint16_t* buf_mtp_h0 = nullptr;        ///< [2048, 3072] BF16
    uint16_t* buf_gdp_in = nullptr;        ///< [2048, 18432] BF16
    uint16_t* buf_gdp_bd = nullptr;        ///< [2048, 96] BF16
    float* buf_gdp_qkv_f32 = nullptr;      ///< [2048, 16896] FP32
    uint16_t* buf_o_gdp = nullptr;         ///< [2048, 1536] BF16
    uint16_t* buf_q = nullptr;             ///< [2048, 4096] BF16
    uint16_t* buf_k = nullptr;             ///< [2048, 256] BF16
    uint16_t* buf_v = nullptr;             ///< [2048, 256] BF16
    uint16_t* buf_idx_q = nullptr;         ///< [2048, 512] BF16
    uint16_t* buf_idx_k = nullptr;         ///< [2048, 128] BF16
    uint16_t* buf_idx_w = nullptr;         ///< [2048, 4] BF16
    uint16_t* buf_ffn_inter = nullptr;     ///< [2048, 12288] BF16
    float* buf_router_logits = nullptr;    ///< [2048, 512] FP32
    int32_t* buf_expert_ids = nullptr;     ///< [2048, 10] int32
    float* buf_expert_pesos = nullptr;     ///< [2048, 10] FP32
    uint16_t* buf_latente_in = nullptr;    ///< [2048, 768] BF16
    uint16_t* buf_latente_norm = nullptr;  ///< [2048, 768] BF16
    uint16_t* buf_moe_h = nullptr;         ///< [20480, 4096] BF16, um por par agrupado
    float* buf_moe_parcial_f32 = nullptr;  ///< [2048, 10, 768] FP32
    uint16_t* buf_latente_out = nullptr;   ///< [2048, 768] BF16
    uint32_t* buf_cnt_exp = nullptr;       ///< [512] uint32
    uint32_t* buf_off_exp = nullptr;       ///< [512] uint32
    uint16_t* buf_pares_tok = nullptr;     ///< [20480] uint16
    uint8_t* buf_pares_slot = nullptr;     ///< [20480] uint8
    uint16_t* buf_mtp_cat = nullptr;       ///< [2048, 6144] BF16
    int32_t* buf_tokens_in = nullptr;      ///< [2048] int32
    int32_t* buf_visao_idx = nullptr;      ///< [2048] int32
    float* buf_scores_dsa_lote = nullptr;  ///< [4M] FP32 (16 MiB fixos para sub-lotes esparsos DSA)
    int32_t* buf_topk_dsa_lote = nullptr;  ///< [64, 2048] int32 (512 KiB fixos)
    std::vector<void*> alocacoes_;

    ArenaPrefillMistral5HIP() = default;
    ArenaPrefillMistral5HIP(const ArenaPrefillMistral5HIP&) = delete;
    ArenaPrefillMistral5HIP& operator=(const ArenaPrefillMistral5HIP&) = delete;
    ~ArenaPrefillMistral5HIP() { liberar(); }

    /** @return void @llmdoc Aloca os buffers de prefill de 2.048 tokens na primeira chamada; nas seguintes não faz nada. */
    void garantir() {
        if (pronta) return;
        using namespace dimensoes_mistral5;
        auto alocar = [&](size_t bytes) -> void* {
            const size_t al = ((bytes + 255u) / 256u) * 256u;
            alocacoes_.reserve(alocacoes_.size() + 1u);
            void* p = nullptr;
            if (hipMalloc(&p, al) != hipSuccess || !p) {
                liberar();
                throw std::runtime_error("ArenaPrefillMistral5HIP: hipMalloc failure");
            }
            alocacoes_.push_back(p);
            return p;
        };
        const size_t M = M_MAX;
        wide_buf = static_cast<uint16_t*>(alocar(M * WIDE_RESIDUAL_LARGURA * sizeof(uint16_t)));
        x_norm = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        x_idx_q_norm = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        x_moe_norm = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        y_bloco = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        y_moe = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        buf_readout_passo = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        buf_mtp_h0 = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        buf_gdp_in = static_cast<uint16_t*>(alocar(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA) * sizeof(uint16_t)));
        buf_gdp_bd = static_cast<uint16_t*>(alocar(M * (GDP_LINHAS_BETA + GDP_LINHAS_DECAY) * sizeof(uint16_t)));
        buf_gdp_qkv_f32 = static_cast<float*>(alocar(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V) * sizeof(float)));
        buf_o_gdp = static_cast<uint16_t*>(alocar(M * GDP_DIM_SAIDA * sizeof(uint16_t)));
        buf_q = static_cast<uint16_t*>(alocar(M * DSA_DIM_Q * sizeof(uint16_t)));
        buf_k = static_cast<uint16_t*>(alocar(M * DSA_DIM_CABECA * sizeof(uint16_t)));
        buf_v = static_cast<uint16_t*>(alocar(M * DSA_DIM_CABECA * sizeof(uint16_t)));
        buf_idx_q = static_cast<uint16_t*>(alocar(M * DSA_IDX_DIM_Q * sizeof(uint16_t)));
        buf_idx_k = static_cast<uint16_t*>(alocar(M * DSA_IDX_DIM * sizeof(uint16_t)));
        buf_idx_w = static_cast<uint16_t*>(alocar(M * DSA_IDX_CABECAS * sizeof(uint16_t)));
        buf_ffn_inter = static_cast<uint16_t*>(alocar(M * DENSA_INTERMEDIARIO * sizeof(uint16_t)));
        buf_router_logits = static_cast<float*>(alocar(M * EXPERTS * sizeof(float)));
        buf_expert_ids = static_cast<int32_t*>(alocar(M * TOPK * sizeof(int32_t)));
        buf_expert_pesos = static_cast<float*>(alocar(M * TOPK * sizeof(float)));
        buf_latente_in = static_cast<uint16_t*>(alocar(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_latente_norm = static_cast<uint16_t*>(alocar(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_moe_h = static_cast<uint16_t*>(alocar(M * TOPK * MOE_INTERMEDIARIO * sizeof(uint16_t)));
        buf_moe_parcial_f32 = static_cast<float*>(alocar(M * TOPK * MOE_LATENTE * sizeof(float)));
        buf_latente_out = static_cast<uint16_t*>(alocar(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_cnt_exp = static_cast<uint32_t*>(alocar(size_t(EXPERTS) * sizeof(uint32_t)));
        buf_off_exp = static_cast<uint32_t*>(alocar(size_t(EXPERTS) * sizeof(uint32_t)));
        buf_pares_tok = static_cast<uint16_t*>(alocar(M * TOPK * sizeof(uint16_t)));
        buf_pares_slot = static_cast<uint8_t*>(alocar(M * TOPK * sizeof(uint8_t)));
        buf_mtp_cat = static_cast<uint16_t*>(alocar(M * 2u * OCULTO * sizeof(uint16_t)));
        buf_tokens_in = static_cast<int32_t*>(alocar(M * sizeof(int32_t)));
        buf_visao_idx = static_cast<int32_t*>(alocar(M * sizeof(int32_t)));
        buf_scores_dsa_lote = static_cast<float*>(alocar(size_t(DSA_LOTE_SCORES_FLOATS) * sizeof(float)));
        buf_topk_dsa_lote = static_cast<int32_t*>(alocar(size_t(DSA_LOTE_MAX_M) * DSA_TOPK * sizeof(int32_t)));
        pronta = true;
    }

    /** @return void @llmdoc Libera todos os buffers da arena sem lançar. */
    void liberar() noexcept {
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            if (*it) (void)hipFree(*it);
        }
        alocacoes_.clear();
        pronta = false;
    }
};

/**
 * Executor HIP completo do Mistral 5 Nano: 44 blocos físicos + verificação especulativa MTP `M=4` (`depth = 3`) +
 * captura de grafo HIP inteiro (`hipGraphExec_t`) para decode `M=1`, verify `M=4` e draft `MTP`.
 *
 * @llmdoc Todos os lançamentos são conferidos com `hipGetLastError()` e respeitam `0 B/lane` de spill em `gfx1151`.
 *   Os kernels densos (`INT8`, `MXFP4`, `lm_head BF16`) usam cargas vetorizadas de 128 bits (`uint4`) e reuso
 *   multi-token (`TM=4`) garantindo `δ = 0` bit-exato entre `M=1` e `M=4`.
 */
class ExecutorMistral5HIP {
public:
    /**
     * Constrói o executor associado aos pesos residentes, validando imediatamente a completude de todos os ponteiros.
     *
     * @param pesos referência aos pesos residentes na GPU (deve sobreviver ao executor)
     * @param usar_mtp habilita decodificação especulativa MTP `M=4`
     * @param usar_grafo habilita captura de grafos HIP (`M=1`, `M=4`, `MTP`)
     * @param perfil_ativo imprime decomposição por operador na GPU via `hipEventElapsedTime`
     * @throws std::runtime_error se `pesos` estiver incompleto
     */
    explicit ExecutorMistral5HIP(const PesosMistral5GPU& pesos, bool usar_mtp = true,
                                 bool usar_grafo = true, bool perfil_ativo = false,
                                 bool usar_triagem = true, uint32_t mtp_profundidade = 1u,
                                 bool mtp_adaptativo = false, bool dedup_moe_m4 = true,
                                 bool mtp_hibrido = true, bool usar_lookup = true)
        : pesos_(pesos), usar_grafo_(usar_grafo), usar_mtp_(usar_mtp), perfil_ativo_(perfil_ativo),
          mtp_profundidade_(std::min<uint32_t>(std::max<uint32_t>(mtp_profundidade, 1u),
                                               uint32_t(dimensoes_mistral5::MTP_PROFUNDIDADE))),
          mtp_adaptativo_(mtp_adaptativo), dedup_moe_m4_(dedup_moe_m4), mtp_hibrido_(mtp_hibrido),
          usar_lookup_(usar_lookup) {
        pesos_.validar_completude();
        if (!pesos_.delta_e8m0) {
            throw std::runtime_error("ExecutorMistral5HIP: Mistral 5 Nano requires mxfp4_delta_e8m0=1");
        }
        const char* env_tri = std::getenv("NAPKIN_M5_TRIAGEM");
        const bool permitir_triagem = usar_triagem && !(env_tri && (std::string(env_tri) == "0" || std::string(env_tri) == "nao"));
        if (permitir_triagem && pesos_.output_lm_head_int8.pronta()) {
            using namespace dimensoes_mistral5;
            using namespace megakernel::mistral5;
            const size_t bytes_alto = size_t(VOCABULARIO) * size_t(OCULTO / 2u);
            const size_t bytes_par = size_t(VOCABULARIO) * sizeof(ParLinhaM5);
            if (hipMalloc(reinterpret_cast<void**>(&lm_alto_), bytes_alto) != hipSuccess ||
                hipMalloc(reinterpret_cast<void**>(&lm_par_), bytes_par) != hipSuccess) {
                liberar_triagem_();
                throw std::runtime_error("ExecutorMistral5HIP: hipMalloc failed for 2-plane lm_head triage");
            }
            hipLaunchKernelGGL(mistral5_empacotar_planos_cabeca_m16, dim3(VOCABULARIO / 4u), dim3(128u), 0, nullptr,
                               reinterpret_cast<const int8_t*>(pesos_.output_lm_head_int8.dados),
                               pesos_.output_lm_head_int8.escalas_f32, uint32_t(VOCABULARIO), lm_alto_, lm_par_);
            const hipError_t e1 = hipGetLastError();
            const hipError_t e2 = hipDeviceSynchronize();
            if (e1 != hipSuccess || e2 != hipSuccess) {
                liberar_triagem_();
                throw std::runtime_error("ExecutorMistral5HIP: 2-plane lm_head packing kernel failed");
            }
        }
    }

    ExecutorMistral5HIP(const ExecutorMistral5HIP&) = delete;
    ExecutorMistral5HIP& operator=(const ExecutorMistral5HIP&) = delete;
    ~ExecutorMistral5HIP() { liberar_triagem_(); }

    /** Guarda RAII para `hipEvent_t` evitando vazamento em caminhos de exceção durante perfilamento. */
    struct GuardaEventoHIP {
        hipEvent_t ev = nullptr;
        GuardaEventoHIP() = default;
        GuardaEventoHIP(const GuardaEventoHIP&) = delete;
        GuardaEventoHIP& operator=(const GuardaEventoHIP&) = delete;
        ~GuardaEventoHIP() { if (ev) (void)hipEventDestroy(ev); }
        void criar() {
            if (!ev && hipEventCreate(&ev) != hipSuccess) {
                ev = nullptr;
                throw std::runtime_error("ExecutorMistral5HIP: hipEventCreate failed");
            }
        }
    };

    /** @return bool verdadeiro se a verificação especulativa MTP `M=4` está habilitada. */
    bool mtp_habilitado() const noexcept { return usar_mtp_; }

    /**
     * Reserva a arena compartilhada na abertura do motor quando alguma vaga pode passar de `DSA_TOPK` tokens.
     *
     * @param contexto capacidade em tokens de cada vaga
     * @return void
     * @throws std::runtime_error se faltar memória na GPU
     * @llmdoc O decode acima de `2048` usa a arena mesmo sem prefill WMMA; reservá-la antes da linha de prontidão faz a
     *   falta de memória aparecer na abertura, e não no meio de uma geração com outras vagas ativas.
     */
    void reservar_arena(uint32_t contexto) const {
        if (contexto > dimensoes_mistral5::DSA_TOPK) arena_prefill_.garantir();
    }

    /**
     * Confere erro pendente do runtime HIP após um lançamento de kernel (`fail-loud`).
     *
     * @param contexto nome do kernel ou etapa para diagnóstico
     * @return void
     * @throws std::runtime_error se `hipGetLastError() != hipSuccess`
     */
    static void checar_lancamento_hip(const char* contexto) {
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("ExecutorMistral5HIP HIP error at ") + contexto + ": " +
                                     hipGetErrorString(err));
        }
    }

    /**
     * Despacha uma projeção linear densa vetorizada (`INT8PorCanal` ou `MXFP4Bloco32`) com fusão opcional de prólogo
     * (`FUSAO_ENTRADA = 1`: `wide_pre + RMSNorm`) e epílogo (`FUSAO_SAIDA = 1`: `wide_pos`; `2`: `sqReLU`).
     *
     * @tparam FUSAO_ENTRADA `0` = entrada BF16 direta; `1` = `wide_pre + RMSNorm`
     * @tparam FUSAO_SAIDA `0` = gravação normal; `1` = `wide_pos`; `2` = `sqReLU` clamp
     * @param m matriz residente na GPU
     * @param x entrada `[tokens, m.colunas]` BF16 (ou `wide_buf` quando `FUSAO_ENTRADA == 1`)
     * @param y_bf16 saída BF16 (ou termo prévio se `somar == 1`)
     * @param y_f32 saída FP32 (nullptr quando `y_bf16 != nullptr` ou `FUSAO_SAIDA != 0`)
     * @param tokens quantidade M
     * @param somar 1 para acumular, 0 para sobrescrever
     * @param stream fluxo HIP
     * @param wide_in_read_logit logits de leitura (se `FUSAO_ENTRADA == 1`)
     * @param wide_in_norm peso RMSNorm (se `FUSAO_ENTRADA == 1`)
     * @param wide_out_buf buffer `wide_buf` destino (se `FUSAO_SAIDA == 1`)
     * @param wide_out_write logits de escrita (se `FUSAO_SAIDA == 1`)
     * @param wide_out_ret logits de retenção (se `FUSAO_SAIDA == 1`)
     * @return void
     */
    template <int FUSAO_ENTRADA = 0, int FUSAO_SAIDA = 0>
    static void lancar_densa_fusao(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                   uint32_t tokens, uint32_t somar, hipStream_t stream,
                                   const uint16_t* wide_in_read_logit = nullptr,
                                   const uint16_t* wide_in_norm = nullptr,
                                   uint16_t* wide_out_buf = nullptr,
                                   const uint16_t* wide_out_write = nullptr,
                                   const uint16_t* wide_out_ret = nullptr) {
        using namespace megakernel::mistral5;
        if constexpr (FUSAO_ENTRADA == 1) {
            if (m.colunas != uint32_t(dimensoes_mistral5::OCULTO)) {
                throw std::runtime_error(
                    "ExecutorMistral5HIP::lancar_densa_fusao: FUSAO_ENTRADA=1 requires m.colunas == OCULTO (3072)");
            }
        }
        const bool larga = (m.linhas > 1024u);
        if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
            if ((m.colunas % 16u) != 0u) {
                throw std::runtime_error("ExecutorMistral5HIP::lancar_densa: INT8 K must be a multiple of 16");
            }
            if (tokens == 1u) {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<1, 4, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, 1u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<1, 1, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, 1u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            } else {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<4, 4, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<4, 1, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            }
            checar_lancamento_hip("mistral5_gemv_int8_m16");
        } else if (m.formato == FormatoMatrizDensa::MXFP4Bloco32 && (y_bf16 != nullptr || FUSAO_SAIDA == 1)) {
            if ((m.colunas % 32u) != 0u) {
                throw std::runtime_error("ExecutorMistral5HIP::lancar_densa: MXFP4 K must be a multiple of 32");
            }
            if (tokens == 1u) {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<1, 4, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, 1u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<1, 1, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, 1u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            } else {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<4, 4, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<4, 1, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            }
            checar_lancamento_hip("mistral5_gemv_mxfp4_m16");
        } else {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa: invalid matrix format");
        }
    }

    /** Wrapper padrão sem fusões de prólogo/epílogo. */
    static void lancar_densa(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                             uint32_t tokens, uint32_t somar, hipStream_t stream) {
        lancar_densa_fusao<0, 0>(m, x, y_bf16, y_f32, tokens, somar, stream);
    }

    /**
     * Despacha a atenção MQA `16:1` do decode, verify e draft: `32` grupos por token com softmax parcial + redução.
     *
     * @param vaga estado da vaga (tabela de páginas, bancos KV e `buf_dsa_parciais`)
     * @param di índice do banco KV em `vaga.dsa_*` (`0..7` para tronco, `8` para MTP)
     * @param q [tokens, 16, 256] BF16 consultas
     * @param indices [tokens, 2048] int32 posições selecionadas; pode ser nullptr se nenhum token passa de `2048`
     * @param saida [tokens, 16, 256] BF16 saída da atenção
     * @param pos_dev ponteiro device `[1]` com a posição do primeiro token (captura de grafo), ou nullptr
     * @param pos_base posição do primeiro token quando `pos_dev == nullptr`
     * @param tokens quantidade de tokens (`<= vaga.max_tokens_passo`)
     * @param st fluxo HIP
     * @return void
     * @llmdoc Único caminho de atenção fora do prefill (denso, esparso e grafo), por isso `M=1` e verify coincidem.
     */
    static void lancar_atencao_dividida(const EstadoVagaMistral5HIP& vaga, int di, const uint16_t* q,
                                        const int32_t* indices, uint16_t* saida, const uint32_t* pos_dev,
                                        uint32_t pos_base, uint32_t tokens, hipStream_t st) {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (tokens > vaga.max_tokens_passo) {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_atencao_dividida: tokens exceed the slot step capacity");
        }
        hipLaunchKernelGGL(dsa_atender_parcial_m16, dim3(DSA_PEDACOS_DECODE, tokens), dim3(64u), 0, st,
                           q, vaga.tabela_paginas, indices, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                           vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.buf_dsa_parciais, pos_dev, pos_base, tokens);
        checar_lancamento_hip("dsa_atender_parcial_m16");
        hipLaunchKernelGGL(dsa_atender_reduzir_m16, dim3(DSA_CABECAS_Q, tokens), dim3(256u), 0, st,
                           vaga.buf_dsa_parciais, saida, tokens);
        checar_lancamento_hip("dsa_atender_reduzir_m16");
    }

    /**
     * Despacha a DSA esparsa de `tokens` posições consecutivas (Lightning Indexer -> top-2048 -> atenção) em sub-lotes
     * paralelos, usando os `16 MiB` fixos de escores da arena compartilhada.
     *
     * @tparam ATENCAO_WMMA verdadeiro no prefill (1 grupo de trabalho por token, para blocos grandes); falso no
     *   decode/draft (32 grupos por token, que ocupam a GPU mesmo com `M=1`)
     * @param vaga estado da vaga (somente leitura: tabela de páginas e bancos KV já gravados até `pos_base + tokens`)
     * @param di índice do banco KV em `vaga.dsa_*` (`0..7` para tronco, `8` para MTP)
     * @param q [tokens, 16, 256] BF16 consultas
     * @param idx_q [tokens, 4, 128] BF16 consultas do indexador
     * @param idx_pesos [tokens, 4] BF16 pesos por cabeça do indexador
     * @param saida [tokens, 16, 256] BF16 saída da atenção
     * @param pos_base posição absoluta do primeiro token
     * @param tokens quantidade de tokens
     * @param st fluxo HIP
     * @return void
     * @llmdoc Único ponto de despacho do indexador e da seleção em lote, usado pelo prefill e pelo decode/draft acima de
     *   `2048`. O resultado de cada token depende só da posição dele, não da divisão em sub-lotes, o que sustenta `δ = 0`
     *   entre `M=1` e verify `M=2..4`. A arena já vem reservada da abertura do motor (`reservar_arena`).
     */
    template <bool ATENCAO_WMMA>
    void lancar_dsa_esparsa_lote(const EstadoVagaMistral5HIP& vaga, int di, const uint16_t* q, const uint16_t* idx_q,
                                 const uint16_t* idx_pesos, uint16_t* saida, uint32_t pos_base, uint32_t tokens,
                                 hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        arena_prefill_.garantir();
        auto& ar = arena_prefill_;
        const uint32_t sub_cap = std::min<uint32_t>(
            ArenaPrefillMistral5HIP::DSA_LOTE_MAX_M,
            std::max<uint32_t>(1u, ArenaPrefillMistral5HIP::DSA_LOTE_SCORES_FLOATS / (pos_base + tokens)));
        for (uint32_t t0 = 0u; t0 < tokens; ) {
            const uint32_t pos_sub = pos_base + t0;
            const uint32_t sub_m = std::min<uint32_t>(tokens - t0, sub_cap);
            const uint32_t comp_max = pos_sub + sub_m;
            if (comp_max > DSA_TOPK) {
                hipLaunchKernelGGL(dsa_indexador_pontuar_lote_m5,
                                   dim3((comp_max + 7u) / 8u, (sub_m + 7u) / 8u), dim3(256u), 0, st,
                                   idx_q + uint64_t(t0) * DSA_IDX_DIM_Q, idx_pesos + uint64_t(t0) * DSA_IDX_CABECAS,
                                   vaga.tabela_paginas, vaga.dsa_idx_k_fp8[di], vaga.dsa_idx_k_esc[di],
                                   ar.buf_scores_dsa_lote, pos_sub, sub_m, comp_max);
                checar_lancamento_hip("dsa_indexador_pontuar_lote_m5");
                hipLaunchKernelGGL(mistral5_dsa_topk_selecionar_lote_m5, dim3(sub_m), dim3(256u), 0, st,
                                   ar.buf_scores_dsa_lote, ar.buf_topk_dsa_lote, pos_sub, sub_m, comp_max);
                checar_lancamento_hip("mistral5_dsa_topk_selecionar_lote_m5");
            }
            if constexpr (ATENCAO_WMMA) {
                hipLaunchKernelGGL(dsa_atender_mqa16_fp8_wmma_esparso_lote_m5, dim3(sub_m), dim3(64u), 0, st,
                                   q + uint64_t(t0) * DSA_DIM_Q, vaga.tabela_paginas, ar.buf_topk_dsa_lote,
                                   vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di], vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di],
                                   saida + uint64_t(t0) * DSA_DIM_Q, pos_sub, sub_m);
                checar_lancamento_hip("dsa_atender_mqa16_fp8_wmma_esparso_lote_m5");
            } else {
                lancar_atencao_dividida(vaga, di, q + uint64_t(t0) * DSA_DIM_Q, ar.buf_topk_dsa_lote,
                                        saida + uint64_t(t0) * DSA_DIM_Q, nullptr, pos_sub, sub_m, st);
            }
            t0 += sub_m;
        }
    }

    /**
     * Executa uma camada DSA Sparse-MQA `16:1` + Lightning Indexer (modo eager ou capturável por `pos_dev`).
     *
     * @param d pesos da camada DSA (tronco `0..7` ou `mtp.dsa`)
     * @param di índice do banco KV em `vaga.dsa_*` (`0..7` para tronco, `8` para MTP)
     * @param x_in [tokens, 3072] BF16 entrada já normalizada por `attention_norm`
     * @param vaga estado e buffers da vaga
     * @param saida [tokens, 3072] BF16 saída da projeção `wo`
     * @param pos_base posição inicial no cache KV (usado quando `pos_dev == nullptr`)
     * @param pos_dev ponteiro device `[1]` com `pos_base` para captura de grafo HIP (`pos_base + tokens <= 2048`), ou nullptr
     * @param tokens quantidade M de tokens
     * @param stream fluxo HIP
     * @return void
     * @llmdoc No modo eager a seleção é decidida por token, nunca pela rodada: comprimento `<= 2048` atende todas as
     *   posições (bit-idêntico ao grafo) e `> 2048` atende as `2048` escolhidas em lote. A atenção é a mesma divisão em
     *   grupos nos dois casos e em qualquer `M`, o que sustenta `δ = 0` entre `M=1` e verify `M=2..4`.
     */
    void executar_dsa_camada(const PesosCamadaDSAGPU& d, int di, const uint16_t* x_in, EstadoVagaMistral5HIP& vaga,
                             uint16_t* saida, uint32_t pos_base, const uint32_t* pos_dev,
                             uint32_t tokens, hipStream_t stream,
                             const PesosConexaoWideGPU* cx_wide_out = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;

        lancar_densa(d.wq, x_in, vaga.buf_q, nullptr, tokens, 0u, stream);
        lancar_densa(d.wk, x_in, vaga.buf_k, nullptr, tokens, 0u, stream);
        lancar_densa(d.wv, x_in, vaga.buf_v, nullptr, tokens, 0u, stream);

        // Lightning Indexer exige `q_input_norm` (LayerNorm com bias, eps = 1e-6) antes de `idx_wq_b`.
        hipLaunchKernelGGL(mistral5_layernorm_vetor_m16, dim3(tokens), dim3(256u), 0, stream,
                           x_in, d.idx_q_input_norm_w, d.idx_q_input_norm_b, vaga.x_idx_q_norm,
                           tokens, OCULTO, DSA_IDX_NORM_EPS);
        checar_lancamento_hip("mistral5_layernorm_vetor_m16");
        lancar_densa(d.idx_wq_b, vaga.x_idx_q_norm, vaga.buf_idx_q, nullptr, tokens, 0u, stream);
        lancar_densa(d.idx_wk, x_in, vaga.buf_idx_k, nullptr, tokens, 0u, stream);
        lancar_densa(d.idx_weights_proj, x_in, vaga.buf_idx_w, nullptr, tokens, 0u, stream);

        if (pos_dev != nullptr) {
            hipLaunchKernelGGL(dsa_preparar_fp8_dev_m16, dim3(tokens), dim3(256u), 0, stream,
                               vaga.buf_k, vaga.buf_v, vaga.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                               vaga.tabela_paginas, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                               vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.dsa_idx_k_fp8[di],
                               vaga.dsa_idx_k_esc[di], pos_dev, tokens);
            checar_lancamento_hip("dsa_preparar_fp8_dev_m16");
            lancar_atencao_dividida(vaga, di, vaga.buf_q, nullptr, vaga.buf_ffn_inter, pos_dev, 0u, tokens, stream);
        } else {
            hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(tokens), dim3(256u), 0, stream,
                               vaga.buf_k, vaga.buf_v, vaga.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                               vaga.tabela_paginas, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                               vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.dsa_idx_k_fp8[di],
                               vaga.dsa_idx_k_esc[di], pos_base, tokens);
            checar_lancamento_hip("dsa_preparar_fp8_m16");

            // Tokens com comprimento (`pos_base + t + 1`) até 2048 ficam no caminho denso; os demais vão em lote.
            const uint32_t densos = (pos_base < DSA_TOPK) ? std::min<uint32_t>(tokens, DSA_TOPK - pos_base) : 0u;
            if (densos > 0u) {
                lancar_atencao_dividida(vaga, di, vaga.buf_q, nullptr, vaga.buf_ffn_inter, nullptr, pos_base, densos,
                                        stream);
            }
            if (densos < tokens) {
                lancar_dsa_esparsa_lote<false>(vaga, di, vaga.buf_q + uint64_t(densos) * DSA_DIM_Q,
                                               vaga.buf_idx_q + uint64_t(densos) * DSA_IDX_DIM_Q,
                                               vaga.buf_idx_w + uint64_t(densos) * DSA_IDX_CABECAS,
                                               vaga.buf_ffn_inter + uint64_t(densos) * DSA_DIM_Q,
                                               pos_base + densos, tokens - densos, stream);
            }
        }
        if (cx_wide_out != nullptr) {
            lancar_densa_fusao<0, 1>(d.wo, vaga.buf_ffn_inter, nullptr, nullptr, tokens, 0u, stream,
                                     nullptr, nullptr, vaga.wide_buf, cx_wide_out->write_logit,
                                     cx_wide_out->retention_logit);
        } else {
            lancar_densa(d.wo, vaga.buf_ffn_inter, saida, nullptr, tokens, 0u, stream);
        }
    }

    /**
     * Executa um bloco Shortcut Latent-MoE completo (`routed(x_routed)` + `shared_experts(x_shared)`), fundindo
     * `sqReLU` em `shared_w1` e, no tronco (`wide_tronco=true`), fundindo `wide_pre+ffn_norm` em `shared_w1` e
     * `wide_pos` em `shared_w2`.
     *
     * @param bloco pesos do bloco MoE (tronco ou MTP)
     * @param x_routed [tokens, 3072] BF16 entrada normalizada do ramo roteado (pré-mixer via `shortcut_moe_pre_norm`)
     * @param x_shared [tokens, 3072] BF16 entrada normalizada do ramo compartilhado (usado apenas se `wide_tronco=false`)
     * @param vaga estado/buffers scratch da vaga
     * @param saida [tokens, 3072] BF16 saída intermediária/final `routed + shared`
     * @param tokens quantidade M de tokens
     * @param stream fluxo HIP
     * @param wide_tronco quando true, funde `wide_pre+ffn_norm` em `shared_w1` e `wide_pos` em `shared_w2` sobre `vaga.wide_buf`
     * @return void
     */
    void executar_moe_latente(const PesosBlocoMoEGPU& bloco, const uint16_t* x_routed, const uint16_t* x_shared,
                              EstadoVagaMistral5HIP& vaga, uint16_t* saida, uint32_t tokens,
                              hipStream_t stream, bool wide_tronco = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;

        lancar_densa(bloco.gate, x_routed, nullptr, vaga.buf_router_logits, tokens, 0u, stream);
        hipLaunchKernelGGL(moe_roteador_sigmoid_bias_m16, dim3(tokens), dim3(32u), 0, stream,
                           vaga.buf_router_logits, bloco.router_biases, vaga.buf_expert_ids,
                           vaga.buf_expert_pesos, tokens, MOE_ESCALA_ROTEADO);
        checar_lancamento_hip("moe_roteador_sigmoid_bias_m16");

        lancar_densa(bloco.down_proj, x_routed, vaga.buf_latente_in, nullptr, tokens, 0u, stream);

        if (dedup_moe_m4_ && tokens >= 2u && tokens <= 4u) {
            unsigned int* diag_ptr = (perfil_ativo_ && wide_tronco) ? vaga.buf_m4_unicos_diag : nullptr;
            hipLaunchKernelGGL(moe_latente_dedup_m4_m16, dim3(1u), dim3(32u), 0, stream,
                               vaga.buf_expert_ids, vaga.buf_m4_n_unicos, vaga.buf_m4_exp_u,
                               vaga.buf_m4_cnt_u, vaga.buf_m4_pares_u, tokens, diag_ptr);
            checar_lancamento_hip("moe_latente_dedup_m4_m16");
            const uint32_t max_u = tokens * uint32_t(TOPK);
            hipLaunchKernelGGL(moe_latente_w1_dedup_m4_m16, dim3(MOE_INTERMEDIARIO / 32u, max_u), dim3(256u), 0, stream,
                               vaga.buf_latente_in, bloco.w1_dados, bloco.w1_escalas,
                               vaga.buf_m4_n_unicos, vaga.buf_m4_exp_u, vaga.buf_m4_cnt_u, vaga.buf_m4_pares_u,
                               vaga.buf_moe_h, SQRELU_TANH_CLAMP);
            checar_lancamento_hip("moe_latente_w1_dedup_m4_m16");
            hipLaunchKernelGGL(moe_latente_w2_dedup_m4_m16, dim3(MOE_LATENTE / 8u, max_u), dim3(256u), 0, stream,
                               vaga.buf_moe_h, bloco.w2_dados, bloco.w2_escalas,
                               vaga.buf_m4_n_unicos, vaga.buf_m4_exp_u, vaga.buf_m4_cnt_u, vaga.buf_m4_pares_u,
                               vaga.buf_moe_parcial_f32);
            checar_lancamento_hip("moe_latente_w2_dedup_m4_m16");
            hipLaunchKernelGGL(moe_latente_reduzir_w2_m5, dim3(3u, tokens), dim3(256u), 0, stream,
                               vaga.buf_moe_parcial_f32, vaga.buf_expert_pesos, vaga.buf_latente_out, tokens);
            checar_lancamento_hip("moe_latente_reduzir_w2_m5(m4)");
        } else {
            hipLaunchKernelGGL(moe_latente_w1_delta_m16, dim3(MOE_INTERMEDIARIO / 32u, TOPK, tokens), dim3(256u), 0, stream,
                               vaga.buf_latente_in, bloco.w1_dados, bloco.w1_escalas, vaga.buf_expert_ids,
                               vaga.buf_moe_h, tokens, SQRELU_TANH_CLAMP);
            checar_lancamento_hip("moe_latente_w1_delta_m16");
            hipLaunchKernelGGL(moe_latente_w2_delta_m16, dim3(MOE_LATENTE / 16u, TOPK, tokens), dim3(256u), 0, stream,
                               vaga.buf_moe_h, bloco.w2_dados, bloco.w2_escalas, vaga.buf_expert_ids,
                               vaga.buf_moe_parcial_f32, tokens);
            checar_lancamento_hip("moe_latente_w2_delta_m16");
            hipLaunchKernelGGL(moe_latente_reduzir_w2_m5, dim3(3u, tokens), dim3(256u), 0, stream,
                               vaga.buf_moe_parcial_f32, vaga.buf_expert_pesos, vaga.buf_latente_out, tokens);
            checar_lancamento_hip("moe_latente_reduzir_w2_m5(m1)");
        }

        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(tokens), dim3(256u), 0, stream,
                           vaga.buf_latente_out, bloco.routed_norm, vaga.buf_latente_norm, tokens, MOE_LATENTE, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(routed)");
        lancar_densa(bloco.up_proj, vaga.buf_latente_norm, saida, nullptr, tokens, 0u, stream);

        if (wide_tronco) {
            lancar_densa_fusao<1, 2>(bloco.shared_w1, vaga.wide_buf, vaga.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                     bloco.conexao_ffn.read_logit, bloco.ffn_norm);
            lancar_densa_fusao<0, 1>(bloco.shared_w2, vaga.buf_ffn_inter, saida, nullptr, tokens, 1u, stream,
                                     nullptr, nullptr, vaga.wide_buf, bloco.conexao_ffn.write_logit,
                                     bloco.conexao_ffn.retention_logit);
        } else {
            lancar_densa_fusao<0, 2>(bloco.shared_w1, x_shared, vaga.buf_ffn_inter, nullptr, tokens, 0u, stream);
            lancar_densa(bloco.shared_w2, vaga.buf_ffn_inter, saida, nullptr, tokens, 1u, stream);
        }
    }

    /**
     * Executa um dos 44 blocos físicos de `dimensoes_mistral5::BLOCOS_FISICOS` sobre `vaga.wide_buf`,
     * aplicando todas as fusões da Onda 4 (`wide_pre+RMSNorm`, `wide_pos+out_proj`, `gdp.w_in_proj`, `gdp.w_beta_decay`,
     * `gdp_conv1d_silu_qkv_m16`, `sqReLU` epílogo e `wide_ler_duplo_rmsnorm`).
     *
     * @param idx_bloco índice físico `0..43`
     * @param vaga estado da vaga
     * @param tokens quantidade M de tokens no passo
     * @param pos_dev ponteiro device `[1]` com `pos_base` para captura de grafo HIP (ou nullptr para eager)
     * @param gravar_snaps verdadeiro durante verify MTP `M=4` para salvar snapshots GDP em `t = 0..2`
     * @param stream fluxo HIP
     * @return void
     */
    void executar_bloco_fisico(int idx_bloco, EstadoVagaMistral5HIP& vaga, uint32_t tokens,
                               const uint32_t* pos_dev, bool gravar_snaps, hipStream_t stream) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const auto& desc = BLOCOS_FISICOS[idx_bloco];
        constexpr uint32_t GDP_CANAIS_QKV = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V;              // 16896
        constexpr uint32_t GDP_STRIDE_IN = GDP_CANAIS_QKV + GDP_DIM_SAIDA;                  // 18432

        const bool tem_moe = (desc.indice_moe >= 0);

        if (desc.indice_gdp >= 0) {
            const auto& g = pesos_.gdp[desc.indice_gdp];
            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(tokens), dim3(256u), 0, stream,
                                   vaga.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, vaga.x_moe_norm,
                                   g.conexao.read_logit, g.attn_norm, vaga.x_norm, tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(gdp_moe)");
                lancar_densa(g.w_in_proj, vaga.x_norm, vaga.buf_gdp_in, nullptr, tokens, 0u, stream);
                lancar_densa(g.w_beta_decay, vaga.x_norm, vaga.buf_gdp_bd, nullptr, tokens, 0u, stream);
            } else {
                lancar_densa_fusao<1, 0>(g.w_in_proj, vaga.wide_buf, vaga.buf_gdp_in, nullptr, tokens, 0u, stream,
                                         g.conexao.read_logit, g.attn_norm);
                lancar_densa_fusao<1, 0>(g.w_beta_decay, vaga.wide_buf, vaga.buf_gdp_bd, nullptr, tokens, 0u, stream,
                                         g.conexao.read_logit, g.attn_norm);
            }

            float* snap_conv = nullptr;
            float* snap_s = nullptr;
            if (gravar_snaps) {
                snap_conv = vaga.gdp_snap_conv_bloco +
                            uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                snap_s = vaga.gdp_snap_s_bloco +
                         uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
            }
            hipLaunchKernelGGL(gdp_conv1d_silu_qkv_m16, dim3((GDP_CANAIS_QKV + 255u) / 256u), dim3(256u), 0, stream,
                               vaga.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp],
                               vaga.buf_gdp_qkv_f32, GDP_CANAIS_QKV, GDP_STRIDE_IN,
                               tokens, snap_conv, EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL);
            checar_lancamento_hip("gdp_conv1d_silu_qkv_m16");

            hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), 0, stream,
                               vaga.buf_gdp_qkv_f32, vaga.buf_gdp_bd, vaga.buf_gdp_in,
                               g.a_log, g.dt_bias, g.o_norm, vaga.gdp_estado_s[desc.indice_gdp],
                               vaga.buf_o_gdp, tokens, 1.0f, NORM_EPS, snap_s, EstadoVagaMistral5HIP::FLOATS_S_TOTAL);
            checar_lancamento_hip("gdp_recorrencia_h3_m16");
            lancar_densa_fusao<0, 1>(g.wo, vaga.buf_o_gdp, nullptr, nullptr, tokens, 0u, stream,
                                     nullptr, nullptr, vaga.wide_buf, g.conexao.write_logit, g.conexao.retention_logit);
        } else if (desc.indice_dsa >= 0) {
            const auto& d = pesos_.dsa[desc.indice_dsa];
            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(tokens), dim3(256u), 0, stream,
                                   vaga.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, vaga.x_moe_norm,
                                   d.conexao.read_logit, d.attn_norm, vaga.x_norm, tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(dsa_moe)");
            } else {
                hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(tokens), dim3(256u), 0, stream,
                                   vaga.wide_buf, d.conexao.read_logit, d.attn_norm, vaga.x_norm, tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(dsa)");
            }
            executar_dsa_camada(d, desc.indice_dsa, vaga.x_norm, vaga, nullptr,
                                vaga.posicao_atual, pos_dev, tokens, stream, &d.conexao);
        } else if (desc.indice_densa >= 0) {
            const auto& f = pesos_.densa[desc.indice_densa];
            lancar_densa_fusao<1, 2>(f.w1, vaga.wide_buf, vaga.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                     f.conexao.read_logit, f.ffn_norm);
            lancar_densa_fusao<0, 1>(f.w2, vaga.buf_ffn_inter, nullptr, nullptr, tokens, 0u, stream,
                                     nullptr, nullptr, vaga.wide_buf, f.conexao.write_logit, f.conexao.retention_logit);
        }

        if (tem_moe) {
            const auto& bm = pesos_.moe[desc.indice_moe];
            executar_moe_latente(bm, vaga.x_moe_norm, nullptr, vaga, vaga.y_moe, tokens, stream, true);
        }
    }

    /**
     * Alimenta causalmente o banco KV da camada DSA do MTP (`IDX_DSA_MTP`) para `n_pares_mtp` pares `(emb, h)`.
     *
     * @param vaga estado da vaga
     * @param n_pares_mtp quantidade de pares a gravar em `vaga.mtp_kv_posicao .. + n_pares_mtp - 1`
     * @param tinha_anterior verdadeiro quando `vaga.buf_oculto_ultimo` guarda o estado de `posicao_atual - 1`
     * @param stream fluxo HIP
     * @return void
     */
    void alimentar_kv_mtp(EstadoVagaMistral5HIP& vaga, uint32_t n_pares_mtp, bool tinha_anterior,
                          hipStream_t stream, bool tem_visao_passo = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (n_pares_mtp == 0u) return;
        constexpr int IDX_DSA_MTP = CAMADAS_DSA;
        const uint32_t tem_ant_u = tinha_anterior ? 1u : 0u;
        const uint16_t* emb_v = tem_visao_passo ? vaga.buf_visao_emb : nullptr;
        const int32_t* idx_v = tem_visao_passo ? vaga.buf_visao_idx : nullptr;
        hipLaunchKernelGGL(mistral5_preparar_cat_mtp_m16, dim3(n_pares_mtp), dim3(256u), 0, stream,
                           vaga.buf_oculto_ultimo, vaga.buf_readout_passo, pesos_.tok_embeddings,
                           vaga.buf_tokens_in, pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed,
                           vaga.buf_mtp_cat, n_pares_mtp, tem_ant_u, NORM_EPS, emb_v, idx_v);
        checar_lancamento_hip("mistral5_preparar_cat_mtp_m16");
        lancar_densa(pesos_.mtp.linear_fusao, vaga.buf_mtp_cat, vaga.buf_mtp_h0, nullptr, n_pares_mtp, 0u, stream);
        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(n_pares_mtp), dim3(256u), 0, stream,
                           vaga.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, vaga.x_norm, n_pares_mtp, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_kv_fill)");
        lancar_densa(pesos_.mtp.dsa.wk, vaga.x_norm, vaga.buf_k, nullptr, n_pares_mtp, 0u, stream);
        lancar_densa(pesos_.mtp.dsa.wv, vaga.x_norm, vaga.buf_v, nullptr, n_pares_mtp, 0u, stream);
        lancar_densa(pesos_.mtp.dsa.idx_wk, vaga.x_norm, vaga.buf_idx_k, nullptr, n_pares_mtp, 0u, stream);
        hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(n_pares_mtp), dim3(256u), 0, stream,
                           vaga.buf_k, vaga.buf_v, vaga.buf_idx_k, pesos_.mtp.dsa.idx_k_norm_w,
                           pesos_.mtp.dsa.idx_k_norm_b, vaga.tabela_paginas,
                           vaga.dsa_k_fp8[IDX_DSA_MTP], vaga.dsa_k_esc[IDX_DSA_MTP],
                           vaga.dsa_v_fp8[IDX_DSA_MTP], vaga.dsa_v_esc[IDX_DSA_MTP],
                           vaga.dsa_idx_k_fp8[IDX_DSA_MTP], vaga.dsa_idx_k_esc[IDX_DSA_MTP],
                           vaga.mtp_kv_posicao, n_pares_mtp);
        checar_lancamento_hip("dsa_preparar_fp8_m16(mtp_kv_fill)");
    }

    /**
     * Despacha a cabeça de vocabulário `lm_head` (`INT8` em `--fast` ou `BF16` em `Normal`) + `argmax` (quando
     * `temperatura == 0` ou `forcar_greedy == true`) ou amostragem estocástica/rejection sampling GPU (quando
     * `vaga.amostragem.ativa()` e `!forcar_greedy`).
     *
     * @param x [n_logits, 3072] BF16 estados ocultos finais pós-norm
     * @param vaga estado da vaga (saídas em `buf_logits_vocab` e `buf_token_out`)
     * @param n_logits quantidade de posições (`1` ou `2..4`)
     * @param st fluxo HIP
     * @param forcar_greedy verdadeiro para manter sempre `argmax` + triagem 2-planos (ex.: draft MTP)
     * @return void
     */
    void lancar_lm_head(const uint16_t* x, EstadoVagaMistral5HIP& vaga, uint32_t n_logits, hipStream_t st,
                        bool forcar_greedy = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const bool estocastico = !forcar_greedy && vaga.amostragem.ativa();
        if (!estocastico && lm_alto_ != nullptr && lm_par_ != nullptr && pesos_.output_lm_head_int8.pronta()) {
            const auto* w_i8 = reinterpret_cast<const int8_t*>(pesos_.output_lm_head_int8.dados);
            const float* esc = pesos_.output_lm_head_int8.escalas_f32;
            if (n_logits == 1u) {
                hipLaunchKernelGGL(mistral5_cabeca_triagem_wmma_m16<1>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   lm_alto_, lm_par_, x, 1u, M5_CABECA_Z_PADRAO,
                                   vaga.buf_lm_sup, vaga.buf_lm_inf, vaga.buf_lm_nfin, vaga.buf_lm_xf16);
                checar_lancamento_hip("mistral5_cabeca_triagem_wmma_m16<1>");
                hipLaunchKernelGGL(mistral5_cabeca_refino_int8_m16<1>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   w_i8, esc, vaga.buf_lm_xf16, 1u, vaga.buf_lm_sup, vaga.buf_lm_inf,
                                   vaga.buf_lm_nfin, vaga.buf_lm_parcial, vaga.buf_lm_ticket, vaga.buf_token_out);
                checar_lancamento_hip("mistral5_cabeca_refino_int8_m16<1>");
            } else {
                hipLaunchKernelGGL(mistral5_cabeca_triagem_wmma_m16<4>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   lm_alto_, lm_par_, x, n_logits, M5_CABECA_Z_PADRAO,
                                   vaga.buf_lm_sup, vaga.buf_lm_inf, vaga.buf_lm_nfin, vaga.buf_lm_xf16);
                checar_lancamento_hip("mistral5_cabeca_triagem_wmma_m16<4>");
                hipLaunchKernelGGL(mistral5_cabeca_refino_int8_m16<4>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   w_i8, esc, vaga.buf_lm_xf16, n_logits, vaga.buf_lm_sup, vaga.buf_lm_inf,
                                   vaga.buf_lm_nfin, vaga.buf_lm_parcial, vaga.buf_lm_ticket, vaga.buf_token_out);
                checar_lancamento_hip("mistral5_cabeca_refino_int8_m16<4>");
            }
            return;
        }
        if (pesos_.output_lm_head_int8.pronta()) {
            const auto* w_i8 = reinterpret_cast<const int8_t*>(pesos_.output_lm_head_int8.dados);
            const float* esc = pesos_.output_lm_head_int8.escalas_f32;
            if (n_logits == 1u) {
                hipLaunchKernelGGL(mistral5_gemv_lm_head_int8_m16<1>, dim3(VOCABULARIO / 64u), dim3(256u), 0, st,
                                   x, w_i8, esc, vaga.buf_logits_vocab, 1u);
                checar_lancamento_hip("mistral5_gemv_lm_head_int8_m16<1>");
            } else {
                hipLaunchKernelGGL(mistral5_gemv_lm_head_int8_m16<4>, dim3(VOCABULARIO / 64u), dim3(256u), 0, st,
                                   x, w_i8, esc, vaga.buf_logits_vocab, n_logits);
                checar_lancamento_hip("mistral5_gemv_lm_head_int8_m16<4>");
            }
        } else {
            if (n_logits == 1u) {
                hipLaunchKernelGGL(mistral5_gemv_bf16_m16<1>, dim3(VOCABULARIO / 64u), dim3(256u), 0, st,
                                   x, pesos_.output_lm_head, vaga.buf_logits_vocab, 1u);
                checar_lancamento_hip("mistral5_gemv_bf16_m16<1>");
            } else {
                hipLaunchKernelGGL(mistral5_gemv_bf16_m16<4>, dim3(VOCABULARIO / 64u), dim3(256u), 0, st,
                                   x, pesos_.output_lm_head, vaga.buf_logits_vocab, n_logits);
                checar_lancamento_hip("mistral5_gemv_bf16_m16<4>");
            }
        }
        if (estocastico) {
            hipLaunchKernelGGL(megakernel::amostragem::amostrar_verificar_mtp_m5_m16, dim3(n_logits), dim3(256u), 0, st,
                               vaga.buf_logits_vocab, uint32_t(VOCABULARIO), n_logits,
                               vaga.buf_tokens_in, vaga.d_param_amostragem, vaga.buf_token_out);
            checar_lancamento_hip("amostrar_verificar_mtp_m5_m16");
        } else {
            hipLaunchKernelGGL(mistral5_argmax_vocab_m16, dim3(n_logits), dim3(256u), 0, st,
                               vaga.buf_logits_vocab, vaga.buf_token_out, n_logits);
            checar_lancamento_hip("mistral5_argmax_vocab_m16");
        }
    }

    /**
     * Enfileira o tronco completo (embedding -> 44 blocos -> readout final -> `lm_head` -> `argmax`) sobre `stream`.
     *
     * @param vaga estado da vaga
     * @param n_tokens quantidade de tokens (`1..max_tokens_passo`)
     * @param n_logits quantidade de posições a projetar na `lm_head` (`1` para último token ou `n_tokens` para verify `M<=4`)
     * @param pos_dev ponteiro device `[1]` com `pos_base` (capturável em grafo HIP) ou nullptr (eager)
     * @param gravar_snaps verdadeiro para gravar snapshots GDP em `t = 0..2`
     * @param stream fluxo HIP
     * @return void
     */
    void enfileirar_tronco_e_cabeca(EstadoVagaMistral5HIP& vaga, uint32_t n_tokens, uint32_t n_logits,
                                    const uint32_t* pos_dev, bool gravar_snaps, hipStream_t stream,
                                    bool tem_visao_passo = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const uint16_t* emb_v = tem_visao_passo ? vaga.buf_visao_emb : nullptr;
        const int32_t* idx_v = tem_visao_passo ? vaga.buf_visao_idx : nullptr;
        hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, stream,
                           pesos_.tok_embeddings, vaga.buf_tokens_in, vaga.wide_buf, n_tokens, emb_v, idx_v);
        checar_lancamento_hip("mistral5_embedding_wide_init_m16");

        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            executar_bloco_fisico(b, vaga, n_tokens, pos_dev, gravar_snaps, stream);
        }

        hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, stream,
                           vaga.wide_buf, pesos_.wide_readout_logit, pesos_.norm_final, vaga.buf_readout_passo,
                           n_tokens, NORM_EPS);
        checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(final)");

        const uint16_t* x_lm = (n_logits == 1u)
            ? (vaga.buf_readout_passo + uint64_t(n_tokens - 1u) * OCULTO)
            : vaga.buf_readout_passo;
        lancar_lm_head(x_lm, vaga, n_logits, stream);
    }

    /**
     * Captura e instancia um `hipGraphExec_t` em `vaga.stream_exec` a partir de uma função geradora de lançamentos.
     *
     * @tparam Fn functor `void(hipStream_t)` contendo os lançamentos HIP capturáveis
     * @param st stream não-bloqueante onde a captura ocorre
     * @param destino referência ao `hipGraphExec_t` de saída
     * @param fn gerador dos lançamentos
     * @return void
     * @throws std::runtime_error falha de captura ou instanciação HIP
     */
    template <typename Fn>
    static void capturar_grafo_hip(hipStream_t st, hipGraphExec_t& destino, Fn&& fn) {
        hipGraph_t grafo = nullptr;
        if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: hipStreamBeginCapture failed");
        }
        try {
            fn(st);
        } catch (...) {
            (void)hipStreamEndCapture(st, &grafo);
            if (grafo) (void)hipGraphDestroy(grafo);
            throw;
        }
        if (hipStreamEndCapture(st, &grafo) != hipSuccess || !grafo) {
            if (grafo) (void)hipGraphDestroy(grafo);
            throw std::runtime_error("ExecutorMistral5HIP: hipStreamEndCapture failed");
        }
        const hipError_t ei = hipGraphInstantiate(&destino, grafo, nullptr, nullptr, 0);
        (void)hipGraphDestroy(grafo);
        if (ei != hipSuccess || !destino) {
            destino = nullptr;
            throw std::runtime_error("ExecutorMistral5HIP: hipGraphInstantiate failed");
        }
    }

    /**
     * Mede o perfil por componente na GPU em 1 passo eager quando `NAPKIN_M5_PROFILE=1` e imprime em `stderr`.
     *
     * @param vaga estado da vaga
     * @param n_tokens quantidade de tokens do passo
     * @param st stream HIP
     * @return void
     */
    void executar_tronco_perfilado(EstadoVagaMistral5HIP& vaga, uint32_t n_tokens, hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        GuardaEventoHIP e0, e1;
        e0.criar();
        e1.criar();
        auto medir = [&](const char* etapa, auto&& bloco) -> float {
            if (hipEventRecord(e0.ev, st) != hipSuccess) {
                throw std::runtime_error(std::string("executar_tronco_perfilado: hipEventRecord(e0) failed in ") + etapa);
            }
            bloco();
            checar_lancamento_hip(etapa);
            if (hipEventRecord(e1.ev, st) != hipSuccess || hipEventSynchronize(e1.ev) != hipSuccess) {
                throw std::runtime_error(std::string("executar_tronco_perfilado: hipEvent sync failed in ") + etapa);
            }
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, e0.ev, e1.ev) != hipSuccess) {
                throw std::runtime_error(std::string("executar_tronco_perfilado: hipEventElapsedTime failed in ") + etapa);
            }
            return ms;
        };

        float ms_emb = medir("perfil_emb", [&] {
            hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                               pesos_.tok_embeddings, vaga.buf_tokens_in, vaga.wide_buf, n_tokens);
        });
        float ms_gdp = 0.0f, ms_dsa = 0.0f, ms_densa = 0.0f, ms_moe = 0.0f, ms_wide = 0.0f;
        float ms_moe_rot = 0.0f, ms_moe_down = 0.0f, ms_moe_w1 = 0.0f, ms_moe_w2 = 0.0f, ms_moe_up = 0.0f, ms_moe_sh = 0.0f;
        float ms_gdp_in = 0.0f, ms_gdp_rec = 0.0f, ms_gdp_wo = 0.0f;
        constexpr uint32_t GDP_CANAIS_QKV = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V;
        constexpr uint32_t GDP_STRIDE_IN = GDP_CANAIS_QKV + GDP_DIM_SAIDA;
        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            const auto& desc = BLOCOS_FISICOS[b];
            const bool tem_moe = (desc.indice_moe >= 0);
            if (desc.indice_gdp >= 0) {
                const auto& g = pesos_.gdp[desc.indice_gdp];
                float t_in = 0.0f;
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    ms_wide += medir("perfil_wide_gdp_moe", [&] {
                        hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                           vaga.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, vaga.x_moe_norm,
                                           g.conexao.read_logit, g.attn_norm, vaga.x_norm, n_tokens, NORM_EPS);
                    });
                    t_in = medir("perfil_gdp_in", [&] {
                        lancar_densa(g.w_in_proj, vaga.x_norm, vaga.buf_gdp_in, nullptr, n_tokens, 0u, st);
                        lancar_densa(g.w_beta_decay, vaga.x_norm, vaga.buf_gdp_bd, nullptr, n_tokens, 0u, st);
                    });
                } else {
                    t_in = medir("perfil_gdp_in", [&] {
                        lancar_densa_fusao<1, 0>(g.w_in_proj, vaga.wide_buf, vaga.buf_gdp_in, nullptr, n_tokens, 0u, st,
                                                 g.conexao.read_logit, g.attn_norm);
                        lancar_densa_fusao<1, 0>(g.w_beta_decay, vaga.wide_buf, vaga.buf_gdp_bd, nullptr, n_tokens, 0u, st,
                                                 g.conexao.read_logit, g.attn_norm);
                    });
                }
                const float t_rec = medir("perfil_gdp_rec", [&] {
                    hipLaunchKernelGGL(gdp_conv1d_silu_qkv_m16, dim3((GDP_CANAIS_QKV + 255u) / 256u), dim3(256u), 0, st,
                                       vaga.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp],
                                       vaga.buf_gdp_qkv_f32, GDP_CANAIS_QKV, GDP_STRIDE_IN, n_tokens);
                    checar_lancamento_hip("perfil_gdp_conv1d");
                    hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), 0, st,
                                       vaga.buf_gdp_qkv_f32, vaga.buf_gdp_bd, vaga.buf_gdp_in,
                                       g.a_log, g.dt_bias, g.o_norm, vaga.gdp_estado_s[desc.indice_gdp],
                                       vaga.buf_o_gdp, n_tokens, 1.0f, NORM_EPS);
                    checar_lancamento_hip("perfil_gdp_recorrencia");
                });
                const float t_wo = medir("perfil_gdp_wo", [&] {
                    lancar_densa_fusao<0, 1>(g.wo, vaga.buf_o_gdp, nullptr, nullptr, n_tokens, 0u, st,
                                             nullptr, nullptr, vaga.wide_buf, g.conexao.write_logit, g.conexao.retention_logit);
                });
                ms_gdp_in += t_in; ms_gdp_rec += t_rec; ms_gdp_wo += t_wo;
                ms_gdp += (t_in + t_rec + t_wo);
            } else if (desc.indice_dsa >= 0) {
                const auto& d = pesos_.dsa[desc.indice_dsa];
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    ms_wide += medir("perfil_wide_dsa_moe", [&] {
                        hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                           vaga.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, vaga.x_moe_norm,
                                           d.conexao.read_logit, d.attn_norm, vaga.x_norm, n_tokens, NORM_EPS);
                    });
                } else {
                    ms_wide += medir("perfil_wide_dsa", [&] {
                        hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                           vaga.wide_buf, d.conexao.read_logit, d.attn_norm, vaga.x_norm, n_tokens, NORM_EPS);
                    });
                }
                ms_dsa += medir("perfil_dsa", [&] {
                    executar_dsa_camada(d, desc.indice_dsa, vaga.x_norm, vaga, nullptr,
                                        vaga.posicao_atual, nullptr, n_tokens, st, &d.conexao);
                });
            } else if (desc.indice_densa >= 0) {
                const auto& f = pesos_.densa[desc.indice_densa];
                ms_densa += medir("perfil_densa", [&] {
                    lancar_densa_fusao<1, 2>(f.w1, vaga.wide_buf, vaga.buf_ffn_inter, nullptr, n_tokens, 0u, st,
                                             f.conexao.read_logit, f.ffn_norm);
                    lancar_densa_fusao<0, 1>(f.w2, vaga.buf_ffn_inter, nullptr, nullptr, n_tokens, 0u, st,
                                             nullptr, nullptr, vaga.wide_buf, f.conexao.write_logit, f.conexao.retention_logit);
                });
            }
            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                const float t_rot = medir("perfil_moe_rot", [&] {
                    lancar_densa(bm.gate, vaga.x_moe_norm, nullptr, vaga.buf_router_logits, n_tokens, 0u, st);
                    hipLaunchKernelGGL(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), 0, st,
                                       vaga.buf_router_logits, bm.router_biases, vaga.buf_expert_ids,
                                       vaga.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);
                });
                const float t_down = medir("perfil_moe_down", [&] {
                    lancar_densa(bm.down_proj, vaga.x_moe_norm, vaga.buf_latente_in, nullptr, n_tokens, 0u, st);
                });
                const float t_w1 = medir("perfil_moe_w1", [&] {
                    hipLaunchKernelGGL(moe_latente_w1_delta_m16, dim3(MOE_INTERMEDIARIO / 32u, TOPK, n_tokens), dim3(256u), 0, st,
                                       vaga.buf_latente_in, bm.w1_dados, bm.w1_escalas, vaga.buf_expert_ids,
                                       vaga.buf_moe_h, n_tokens, SQRELU_TANH_CLAMP);
                });
                const float t_w2 = medir("perfil_moe_w2", [&] {
                    hipLaunchKernelGGL(moe_latente_w2_delta_m16, dim3(MOE_LATENTE / 16u, TOPK, n_tokens), dim3(256u), 0, st,
                                       vaga.buf_moe_h, bm.w2_dados, bm.w2_escalas, vaga.buf_expert_ids,
                                       vaga.buf_moe_parcial_f32, n_tokens);
                    checar_lancamento_hip("perfil_moe_w2_delta");
                    hipLaunchKernelGGL(moe_latente_reduzir_w2_m5, dim3(3u, n_tokens), dim3(256u), 0, st,
                                       vaga.buf_moe_parcial_f32, vaga.buf_expert_pesos, vaga.buf_latente_out, n_tokens);
                });
                const float t_up = medir("perfil_moe_up", [&] {
                    hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(n_tokens), dim3(256u), 0, st,
                                       vaga.buf_latente_out, bm.routed_norm, vaga.buf_latente_norm, n_tokens, MOE_LATENTE, NORM_EPS);
                    checar_lancamento_hip("perfil_moe_routed_norm");
                    lancar_densa(bm.up_proj, vaga.buf_latente_norm, vaga.y_moe, nullptr, n_tokens, 0u, st);
                });
                const float t_sh = medir("perfil_moe_sh", [&] {
                    lancar_densa_fusao<1, 2>(bm.shared_w1, vaga.wide_buf, vaga.buf_ffn_inter, nullptr, n_tokens, 0u, st,
                                             bm.conexao_ffn.read_logit, bm.ffn_norm);
                    lancar_densa_fusao<0, 1>(bm.shared_w2, vaga.buf_ffn_inter, vaga.y_moe, nullptr, n_tokens, 1u, st,
                                             nullptr, nullptr, vaga.wide_buf, bm.conexao_ffn.write_logit,
                                             bm.conexao_ffn.retention_logit);
                });
                ms_moe_rot += t_rot; ms_moe_down += t_down; ms_moe_w1 += t_w1;
                ms_moe_w2 += t_w2; ms_moe_up += t_up; ms_moe_sh += t_sh;
                ms_moe += (t_rot + t_down + t_w1 + t_w2 + t_up + t_sh);
            }
        }
        float ms_lm_tri = 0.0f, ms_lm_ref = 0.0f;
        unsigned int vivos_h = 0u;
        float ms_lm = 0.0f;
        if (!vaga.amostragem.ativa() && lm_alto_ != nullptr && lm_par_ != nullptr && pesos_.output_lm_head_int8.pronta()) {
            struct GuardaDevU32 {
                unsigned int* p = nullptr;
                ~GuardaDevU32() { if (p) (void)hipFree(p); }
            } d_vivos;
            if (hipMalloc(reinterpret_cast<void**>(&d_vivos.p), sizeof(unsigned int)) != hipSuccess ||
                hipMemsetAsync(d_vivos.p, 0, sizeof(unsigned int), st) != hipSuccess) {
                throw std::runtime_error("executar_tronco_perfilado: failed to allocate/zero d_vivos");
            }
            const auto* w_i8 = reinterpret_cast<const int8_t*>(pesos_.output_lm_head_int8.dados);
            const float* esc = pesos_.output_lm_head_int8.escalas_f32;
            const uint16_t* ult_readout = vaga.buf_readout_passo + uint64_t(n_tokens - 1u) * OCULTO;
            ms_lm_tri = medir("perfil_lm_triagem", [&] {
                hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   vaga.wide_buf, pesos_.wide_readout_logit, pesos_.norm_final, vaga.buf_readout_passo,
                                   n_tokens, NORM_EPS);
                checar_lancamento_hip("perfil_wide_final");
                hipLaunchKernelGGL(mistral5_cabeca_triagem_wmma_m16<1>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   lm_alto_, lm_par_, ult_readout, 1u, M5_CABECA_Z_PADRAO,
                                   vaga.buf_lm_sup, vaga.buf_lm_inf, vaga.buf_lm_nfin, vaga.buf_lm_xf16);
            });
            ms_lm_ref = medir("perfil_lm_refino", [&] {
                hipLaunchKernelGGL(mistral5_cabeca_refino_int8_m16<1>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   w_i8, esc, vaga.buf_lm_xf16, 1u, vaga.buf_lm_sup, vaga.buf_lm_inf,
                                   vaga.buf_lm_nfin, vaga.buf_lm_parcial, vaga.buf_lm_ticket, vaga.buf_token_out,
                                   d_vivos.p);
            });
            ms_lm = ms_lm_tri + ms_lm_ref;
            if (hipMemcpy(&vivos_h, d_vivos.p, sizeof(unsigned int), hipMemcpyDeviceToHost) != hipSuccess) {
                throw std::runtime_error("executar_tronco_perfilado: D2H of d_vivos failed");
            }
        } else {
            ms_lm = medir("perfil_lm_densa", [&] {
                hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   vaga.wide_buf, pesos_.wide_readout_logit, pesos_.norm_final, vaga.buf_readout_passo,
                                   n_tokens, NORM_EPS);
                checar_lancamento_hip("perfil_wide_final");
                const uint16_t* ult_readout = vaga.buf_readout_passo + uint64_t(n_tokens - 1u) * OCULTO;
                lancar_lm_head(ult_readout, vaga, 1u, st);
            });
        }
        const float tot = ms_emb + ms_gdp + ms_dsa + ms_densa + ms_moe + ms_wide + ms_lm;
        std::fprintf(stderr,
                     "RESULTADO m5_perfil tokens=%u total_ms=%.3f emb=%.3f gdp=%.3f (in=%.3f rec=%.3f wo=%.3f) dsa=%.3f densa=%.3f moe=%.3f (rot=%.3f down=%.3f w1=%.3f w2=%.3f up=%.3f sh=%.3f) wide=%.3f lm_head=%.3f (tri=%.3f ref=%.3f vivos=%u)\n",
                     n_tokens, tot, ms_emb, ms_gdp, ms_gdp_in, ms_gdp_rec, ms_gdp_wo, ms_dsa, ms_densa,
                     ms_moe, ms_moe_rot, ms_moe_down, ms_moe_w1, ms_moe_w2, ms_moe_up, ms_moe_sh,
                     ms_wide, ms_lm, ms_lm_tri, ms_lm_ref, vivos_h);
        std::fflush(stderr);
    }

    /**
     * Despacha projeção linear densa em WMMA `16×16×16` ladrilhado `64×128×64` para blocos de prefill (`M >= 16`).
     *
     * @param m matriz residente (`INT8PorCanal` ou `MXFP4Bloco32`, `colunas` múltiplo de 32)
     * @param x entrada `[tokens, m.colunas]` BF16
     * @param y_bf16 saída BF16 (ou nullptr se `y_f32 != nullptr`)
     * @param y_f32 saída FP32 (ou nullptr se `y_bf16 != nullptr`)
     * @param tokens quantidade M de tokens (`1..2048`)
     * @param somar 1 para acumular, 0 para sobrescrever
     * @param sqrelu 1 para aplicar `sqReLU` clamp `16.0` no epílogo
     * @param stream fluxo HIP
     * @return void
     */
    static void lancar_densa_wmma(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                  uint32_t tokens, uint32_t somar, uint32_t sqrelu, hipStream_t stream) {
        using namespace megakernel::mistral5;
        const dim3 grid((tokens + 63u) / 64u, (m.linhas + 127u) / 128u);
        if (m.formato == FormatoMatrizDensa::MXFP4Bloco32 && y_bf16 != nullptr) {
            hipLaunchKernelGGL(mistral5_gemm_mxfp4_wmma_m5, grid, dim3(256u), 0, stream,
                               x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, somar, sqrelu);
            checar_lancamento_hip("mistral5_gemm_mxfp4_wmma_m5");
        } else if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
            hipLaunchKernelGGL(mistral5_gemm_int8_wmma_m5, grid, dim3(256u), 0, stream,
                               x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                               y_bf16, y_f32, tokens, m.linhas, m.colunas, somar, sqrelu);
            checar_lancamento_hip("mistral5_gemm_int8_wmma_m5");
        } else {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: invalid matrix format");
        }
    }

    /**
     * Executa um macro-bloco de prefill (`16..2048` tokens) via GEMM WMMA `64×128×64`, Latent MoE agrupado por expert
     * e atenção MQA `16:1` WMMA FP8, pulando `lm_head` em blocos intermediários (`calcular_logits = false`).
     *
     * @param vaga estado da vaga (avança `posicao_atual` e `mtp_kv_posicao` somente se concluir sem erro)
     * @param tokens_ids_host arranjo host `[n_tokens]` de IDs Tekken v15
     * @param n_tokens quantidade de tokens no bloco (`1..2048`)
     * @param calcular_logits verdadeiro apenas no último bloco do prompt (retorna argmax; senão retorna `-1` omitido)
     * @param stream fluxo HIP (quando nullptr, usa `vaga.stream_exec`)
     * @param visao_idx_host opcional `[n_tokens]` índices em `vaga.buf_visao_emb` (`-1` para texto)
     * @return int32_t próximo token se `calcular_logits=true`, ou `-1` se intermediário
     */
    int32_t executar_prefill_bloco(EstadoVagaMistral5HIP& vaga, const int32_t* tokens_ids_host,
                                   uint32_t n_tokens, bool calcular_logits,
                                   hipStream_t stream = nullptr,
                                   const int32_t* visao_idx_host = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: slot contaminated");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: weights were moved or released");
        }
        if (!tokens_ids_host || n_tokens == 0u || n_tokens > ArenaPrefillMistral5HIP::M_MAX ||
            vaga.posicao_atual + n_tokens > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: block outside slot bounds");
        }
        for (uint32_t i = 0u; i < n_tokens; ++i) {
            if (tokens_ids_host[i] < 0 || tokens_ids_host[i] >= VOCABULARIO) {
                throw std::invalid_argument("ExecutorMistral5HIP::executar_prefill_bloco: token_id out of range");
            }
        }
        const bool tem_visao = (visao_idx_host != nullptr);
        if (tem_visao) {
            if (!vaga.buf_visao_emb) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: vision buffers absent");
            }
            for (uint32_t i = 0u; i < n_tokens; ++i) {
                if (visao_idx_host[i] >= int32_t(vaga.max_linhas_visao)) {
                    throw std::invalid_argument("ExecutorMistral5HIP::executar_prefill_bloco: vision index out of range");
                }
            }
        }

        arena_prefill_.garantir();
        auto& ar = arena_prefill_;
        hipStream_t st = stream ? stream : vaga.stream_exec;

        if (hipMemcpyAsync(ar.buf_tokens_in, tokens_ids_host, size_t(n_tokens) * sizeof(int32_t),
                           hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D tokens failed");
        }
        if (tem_visao && hipMemcpyAsync(ar.buf_visao_idx, visao_idx_host, size_t(n_tokens) * sizeof(int32_t),
                                        hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D visao_idx failed");
        }

        const bool tinha_anterior = vaga.ultimo_oculto_pronto;
        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;

        const uint16_t* emb_v = tem_visao ? vaga.buf_visao_emb : nullptr;
        const int32_t* idx_v = tem_visao ? ar.buf_visao_idx : nullptr;
        hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                           pesos_.tok_embeddings, ar.buf_tokens_in, ar.wide_buf, n_tokens, emb_v, idx_v);
        checar_lancamento_hip("mistral5_embedding_wide_init_m16(prefill)");

        constexpr uint32_t GDP_CANAIS_QKV = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V;
        constexpr uint32_t GDP_STRIDE_IN = GDP_CANAIS_QKV + GDP_DIM_SAIDA;

        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            const auto& desc = BLOCOS_FISICOS[b];
            const bool tem_moe = (desc.indice_moe >= 0);

            if (desc.indice_gdp >= 0) {
                const auto& g = pesos_.gdp[desc.indice_gdp];
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                       ar.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                       g.conexao.read_logit, g.attn_norm, ar.x_norm, n_tokens, NORM_EPS);
                    checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(prefill_gdp_moe)");
                } else {
                    hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                       ar.wide_buf, g.conexao.read_logit, g.attn_norm, ar.x_norm, n_tokens, NORM_EPS);
                    checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(prefill_gdp)");
                }
                lancar_densa_wmma(g.w_in_proj, ar.x_norm, ar.buf_gdp_in, nullptr, n_tokens, 0u, 0u, st);
                lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(gdp_conv1d_silu_qkv_m16, dim3((GDP_CANAIS_QKV + 255u) / 256u), dim3(256u), 0, st,
                                   ar.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp],
                                   ar.buf_gdp_qkv_f32, GDP_CANAIS_QKV, GDP_STRIDE_IN, n_tokens);
                checar_lancamento_hip("gdp_conv1d_silu_qkv_m16(prefill)");
                hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), 0, st,
                                   ar.buf_gdp_qkv_f32, ar.buf_gdp_bd, ar.buf_gdp_in,
                                   g.a_log, g.dt_bias, g.o_norm, vaga.gdp_estado_s[desc.indice_gdp],
                                   ar.buf_o_gdp, n_tokens, 1.0f, NORM_EPS);
                checar_lancamento_hip("gdp_recorrencia_h3_m16(prefill)");
                lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(wide_residual_escrever_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, ar.y_bloco, g.conexao.write_logit, g.conexao.retention_logit,
                                   nullptr, nullptr, nullptr, n_tokens, WIDE_RESIDUAL_MAX_FORGET);
                checar_lancamento_hip("wide_residual_escrever_m16(prefill_gdp)");
            } else if (desc.indice_dsa >= 0) {
                const auto& d = pesos_.dsa[desc.indice_dsa];
                const int di = desc.indice_dsa;
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                       ar.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                       d.conexao.read_logit, d.attn_norm, ar.x_norm, n_tokens, NORM_EPS);
                    checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(prefill_dsa_moe)");
                } else {
                    hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                       ar.wide_buf, d.conexao.read_logit, d.attn_norm, ar.x_norm, n_tokens, NORM_EPS);
                    checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(prefill_dsa)");
                }
                lancar_densa_wmma(d.wq, ar.x_norm, ar.buf_q, nullptr, n_tokens, 0u, 0u, st);
                lancar_densa_wmma(d.wk, ar.x_norm, ar.buf_k, nullptr, n_tokens, 0u, 0u, st);
                lancar_densa_wmma(d.wv, ar.x_norm, ar.buf_v, nullptr, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(mistral5_layernorm_vetor_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.x_norm, d.idx_q_input_norm_w, d.idx_q_input_norm_b, ar.x_idx_q_norm,
                                   n_tokens, OCULTO, DSA_IDX_NORM_EPS);
                checar_lancamento_hip("mistral5_layernorm_vetor_m16(prefill_dsa)");
                lancar_densa_wmma(d.idx_wq_b, ar.x_idx_q_norm, ar.buf_idx_q, nullptr, n_tokens, 0u, 0u, st);
                lancar_densa_wmma(d.idx_wk, ar.x_norm, ar.buf_idx_k, nullptr, n_tokens, 0u, 0u, st);
                lancar_densa_wmma(d.idx_weights_proj, ar.x_norm, ar.buf_idx_w, nullptr, n_tokens, 0u, 0u, st);

                hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.buf_k, ar.buf_v, ar.buf_idx_k, d.idx_k_norm_w, d.idx_k_norm_b,
                                   vaga.tabela_paginas, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                                   vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.dsa_idx_k_fp8[di],
                                   vaga.dsa_idx_k_esc[di], vaga.posicao_atual, n_tokens);
                checar_lancamento_hip("dsa_preparar_fp8_m16(prefill)");

                if (vaga.posicao_atual + n_tokens <= DSA_TOPK) {
                    hipLaunchKernelGGL(dsa_atender_mqa16_fp8_wmma_prefill_m5, dim3((n_tokens + 1u) / 2u), dim3(128u), 0, st,
                                       ar.buf_q, vaga.tabela_paginas, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                                       vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], ar.buf_ffn_inter,
                                       vaga.posicao_atual, n_tokens);
                    checar_lancamento_hip("dsa_atender_mqa16_fp8_wmma_prefill_m5");
                } else {
                    lancar_dsa_esparsa_lote<true>(vaga, di, ar.buf_q, ar.buf_idx_q, ar.buf_idx_w, ar.buf_ffn_inter,
                                                  vaga.posicao_atual, n_tokens, st);
                }
                lancar_densa_wmma(d.wo, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(wide_residual_escrever_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, ar.y_bloco, d.conexao.write_logit, d.conexao.retention_logit,
                                   nullptr, nullptr, nullptr, n_tokens, WIDE_RESIDUAL_MAX_FORGET);
                checar_lancamento_hip("wide_residual_escrever_m16(prefill_dsa)");
            } else if (desc.indice_densa >= 0) {
                const auto& f = pesos_.densa[desc.indice_densa];
                hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, f.conexao.read_logit, f.ffn_norm, ar.x_norm, n_tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(prefill_densa)");
                lancar_densa_wmma(f.w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, st);
                lancar_densa_wmma(f.w2, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(wide_residual_escrever_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, ar.y_bloco, f.conexao.write_logit, f.conexao.retention_logit,
                                   nullptr, nullptr, nullptr, n_tokens, WIDE_RESIDUAL_MAX_FORGET);
                checar_lancamento_hip("wide_residual_escrever_m16(prefill_densa)");
            }

            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                lancar_densa_wmma(bm.gate, ar.x_moe_norm, nullptr, ar.buf_router_logits, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), 0, st,
                                   ar.buf_router_logits, bm.router_biases, ar.buf_expert_ids,
                                   ar.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);
                checar_lancamento_hip("moe_roteador_sigmoid_bias_m16(prefill)");

                lancar_densa_wmma(bm.down_proj, ar.x_moe_norm, ar.buf_latente_in, nullptr, n_tokens, 0u, 0u, st);
                hipLaunchKernelGGL(moe_latente_agrupar_m5, dim3(1u), dim3(256u), 0, st,
                                   ar.buf_expert_ids, ar.buf_cnt_exp, ar.buf_off_exp,
                                   ar.buf_pares_tok, ar.buf_pares_slot, n_tokens);
                checar_lancamento_hip("moe_latente_agrupar_m5");
                hipLaunchKernelGGL((moe_latente_expert_wmma_m5<false>), dim3(MOE_INTERMEDIARIO / 128u, EXPERTS),
                                   dim3(256u), 0, st, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                   ar.buf_off_exp, ar.buf_pares_tok, ar.buf_pares_slot, ar.buf_moe_h,
                                   static_cast<float*>(nullptr), SQRELU_TANH_CLAMP);
                checar_lancamento_hip("moe_latente_expert_wmma_m5<w1>");
                hipLaunchKernelGGL((moe_latente_expert_wmma_m5<true>), dim3(MOE_LATENTE / 128u, EXPERTS),
                                   dim3(256u), 0, st, ar.buf_moe_h, bm.w2_dados, bm.w2_escalas, ar.buf_cnt_exp,
                                   ar.buf_off_exp, ar.buf_pares_tok, ar.buf_pares_slot,
                                   static_cast<uint16_t*>(nullptr), ar.buf_moe_parcial_f32, 0.0f);
                checar_lancamento_hip("moe_latente_expert_wmma_m5<w2>");
                hipLaunchKernelGGL(moe_latente_reduzir_w2_m5, dim3(3u, n_tokens), dim3(256u), 0, st,
                                   ar.buf_moe_parcial_f32, ar.buf_expert_pesos, ar.buf_latente_out, n_tokens);
                checar_lancamento_hip("moe_latente_reduzir_w2_m5");

                hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.buf_latente_out, bm.routed_norm, ar.buf_latente_norm, n_tokens, MOE_LATENTE, NORM_EPS);
                checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(prefill_routed)");
                lancar_densa_wmma(bm.up_proj, ar.buf_latente_norm, ar.y_moe, nullptr, n_tokens, 0u, 0u, st);

                hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm, n_tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(prefill_shared)");
                lancar_densa_wmma(bm.shared_w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, st);
                lancar_densa_wmma(bm.shared_w2, ar.buf_ffn_inter, ar.y_moe, nullptr, n_tokens, 1u, 0u, st);
                hipLaunchKernelGGL(wide_residual_escrever_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, ar.y_moe, bm.conexao_ffn.write_logit, bm.conexao_ffn.retention_logit,
                                   nullptr, nullptr, nullptr, n_tokens, WIDE_RESIDUAL_MAX_FORGET);
                checar_lancamento_hip("wide_residual_escrever_m16(prefill_moe)");
            }
        }

        // Readout final pós-norm de todos os n_tokens (para alimentar KV do MTP e salvar buf_oculto_ultimo)
        hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                           ar.wide_buf, pesos_.wide_readout_logit, pesos_.norm_final, ar.buf_readout_passo,
                           n_tokens, NORM_EPS);
        checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(prefill_final)");

        // Alimenta KV do MTP em lote via WMMA
        const uint32_t n_pares_mtp = tinha_anterior ? n_tokens : (n_tokens - 1u);
        if (n_pares_mtp > 0u) {
            constexpr int IDX_DSA_MTP = CAMADAS_DSA;
            const uint32_t tem_ant_u = tinha_anterior ? 1u : 0u;
            hipLaunchKernelGGL(mistral5_preparar_cat_mtp_m16, dim3(n_pares_mtp), dim3(256u), 0, st,
                               vaga.buf_oculto_ultimo, ar.buf_readout_passo, pesos_.tok_embeddings,
                               ar.buf_tokens_in, pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed,
                               ar.buf_mtp_cat, n_pares_mtp, tem_ant_u, NORM_EPS, emb_v, idx_v);
            checar_lancamento_hip("mistral5_preparar_cat_mtp_m16(prefill)");
            lancar_densa_wmma(pesos_.mtp.linear_fusao, ar.buf_mtp_cat, ar.buf_mtp_h0, nullptr, n_pares_mtp, 0u, 0u, st);
            hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(n_pares_mtp), dim3(256u), 0, st,
                               ar.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, ar.x_norm, n_pares_mtp, OCULTO, NORM_EPS);
            checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(prefill_mtp_kv)");
            lancar_densa_wmma(pesos_.mtp.dsa.wk, ar.x_norm, ar.buf_k, nullptr, n_pares_mtp, 0u, 0u, st);
            lancar_densa_wmma(pesos_.mtp.dsa.wv, ar.x_norm, ar.buf_v, nullptr, n_pares_mtp, 0u, 0u, st);
            lancar_densa_wmma(pesos_.mtp.dsa.idx_wk, ar.x_norm, ar.buf_idx_k, nullptr, n_pares_mtp, 0u, 0u, st);
            hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(n_pares_mtp), dim3(256u), 0, st,
                               ar.buf_k, ar.buf_v, ar.buf_idx_k, pesos_.mtp.dsa.idx_k_norm_w,
                               pesos_.mtp.dsa.idx_k_norm_b, vaga.tabela_paginas,
                               vaga.dsa_k_fp8[IDX_DSA_MTP], vaga.dsa_k_esc[IDX_DSA_MTP],
                               vaga.dsa_v_fp8[IDX_DSA_MTP], vaga.dsa_v_esc[IDX_DSA_MTP],
                               vaga.dsa_idx_k_fp8[IDX_DSA_MTP], vaga.dsa_idx_k_esc[IDX_DSA_MTP],
                               vaga.mtp_kv_posicao, n_pares_mtp);
            checar_lancamento_hip("dsa_preparar_fp8_m16(prefill_mtp)");
        }

        const uint16_t* ult_readout = ar.buf_readout_passo + uint64_t(n_tokens - 1u) * OCULTO;
        if (hipMemcpyAsync(vaga.buf_oculto_ultimo, ult_readout, size_t(OCULTO) * sizeof(uint16_t),
                           hipMemcpyDeviceToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: D2D oculto_ultimo failed");
        }

        int32_t prox = -1;
        if (calcular_logits) {
            if (vaga.amostragem.ativa()) {
                *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                    vaga.amostragem, uint64_t(vaga.posicao_atual) + uint64_t(n_tokens - 1u));
                if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                                   hipMemcpyHostToDevice, st) != hipSuccess) {
                    throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: H2D of d_param_amostragem failed");
                }
            }
            lancar_lm_head(ult_readout, vaga, 1u, st);
            *vaga.h_token_out = -1;
            if (hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess ||
                hipStreamSynchronize(st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: token sync failed");
            }
            prox = vaga.h_token_out[0];
            if (prox < 0 || prox >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: non-finite logits (token=" +
                                         std::to_string(prox) + ")");
            }
        } else {
            if (hipStreamSynchronize(st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: intermediate sync failed");
            }
        }

        vaga.posicao_atual += n_tokens;
        vaga.mtp_kv_posicao += n_pares_mtp;
        vaga.historico_tokens.insert(vaga.historico_tokens.end(), tokens_ids_host, tokens_ids_host + n_tokens);
        vaga.ultimo_oculto_pronto = true;
        vaga.contaminada = false;
        return prox;
    }

    /**
     * Executa um passo completo do tronco (embedding -> 44 blocos físicos -> readout final -> `lm_head` -> argmax)
     * salvando o estado oculto pós-norm do último token (`n_tokens - 1`) em `vaga.buf_oculto_ultimo` para o MTP.
     *
     * @param vaga estado da vaga (avança `vaga.posicao_atual += n_tokens` somente se concluir sem erro)
     * @param tokens_ids_host arranjo host `[n_tokens]` de IDs Tekken v15 (todos validados em `[0, 262144)`)
     * @param n_tokens quantidade de tokens no passo (`1..vaga.max_tokens_passo`)
     * @param stream fluxo HIP (quando nullptr, usa `vaga.stream_exec`)
     * @return int32_t próximo token predito para a última posição do passo
     * @throws std::invalid_argument se ponteiro nulo ou token fora de `[0, 262144)`
     * @throws std::runtime_error se vaga contaminada, fora dos limites ou falha HIP
     */
    int32_t executar_passo_alvo(EstadoVagaMistral5HIP& vaga, const int32_t* tokens_ids_host,
                                uint32_t n_tokens, hipStream_t stream = nullptr,
                                const int32_t* visao_idx_host = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP: slot contaminated by an earlier failure; reinitialize the slot");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP: weights were moved or released");
        }
        if (!tokens_ids_host || n_tokens == 0 || n_tokens > vaga.max_tokens_passo ||
            vaga.posicao_atual + n_tokens > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP: step outside the slot bounds");
        }
        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (tokens_ids_host[i] < 0 || tokens_ids_host[i] >= VOCABULARIO) {
                throw std::invalid_argument("ExecutorMistral5HIP: token_id outside [0, 262144): " +
                                            std::to_string(tokens_ids_host[i]));
            }
        }
        const bool tem_visao = (visao_idx_host != nullptr);
        if (tem_visao) {
            if (!vaga.buf_visao_emb || !vaga.buf_visao_idx) {
                throw std::runtime_error("ExecutorMistral5HIP: vision indices supplied without vision buffers");
            }
            for (uint32_t i = 0; i < n_tokens; ++i) {
                if (visao_idx_host[i] >= int32_t(vaga.max_linhas_visao)) {
                    throw std::invalid_argument("ExecutorMistral5HIP: vision embedding index out of range");
                }
            }
        }
        hipStream_t st = stream ? stream : vaga.stream_exec;
        std::memcpy(vaga.h_tokens_in, tokens_ids_host, size_t(n_tokens) * sizeof(int32_t));
        if (hipMemcpyAsync(vaga.buf_tokens_in, vaga.h_tokens_in, size_t(n_tokens) * sizeof(int32_t),
                           hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: hipMemcpyAsync of tokens failed");
        }
        if (tem_visao) {
            std::memcpy(vaga.h_visao_idx, visao_idx_host, size_t(n_tokens) * sizeof(int32_t));
            if (hipMemcpyAsync(vaga.buf_visao_idx, vaga.h_visao_idx, size_t(n_tokens) * sizeof(int32_t),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: hipMemcpyAsync of visao_idx failed");
            }
        }

        const bool tinha_anterior = vaga.ultimo_oculto_pronto;
        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;

        if (vaga.amostragem.ativa()) {
            *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                vaga.amostragem, uint64_t(vaga.posicao_atual) + uint64_t(n_tokens - 1u));
            if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: H2D of d_param_amostragem failed");
            }
        }

        if (perfil_ativo_ && n_tokens == 1u && !tem_visao && !perfil_impresso_) {
            perfil_impresso_ = true;
            executar_tronco_perfilado(vaga, n_tokens, st);
        } else if (usar_grafo_ && n_tokens == 1u && !tem_visao && (vaga.posicao_atual + 1u) <= DSA_TOPK) {
            *vaga.h_pos_atual = vaga.posicao_atual;
            if (hipMemcpyAsync(vaga.d_pos_atual, vaga.h_pos_atual, sizeof(uint32_t), hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: H2D of d_pos_atual failed");
            }
            hipGraphExec_t& g_ref = vaga.amostragem.ativa() ? vaga.grafo_m_curto_stoch[0] : vaga.grafo_m_curto[0];
            if (!g_ref) {
                capturar_grafo_hip(st, g_ref, [&](hipStream_t sc) {
                    enfileirar_tronco_e_cabeca(vaga, 1u, 1u, vaga.d_pos_atual, false, sc, false);
                });
            }
            if (hipGraphLaunch(g_ref, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: hipGraphLaunch(m1) failed");
            }
        } else {
            enfileirar_tronco_e_cabeca(vaga, n_tokens, 1u, nullptr, false, st, tem_visao);
        }

        const uint32_t n_pares_mtp = tinha_anterior ? n_tokens : (n_tokens - 1u);
        alimentar_kv_mtp(vaga, n_pares_mtp, tinha_anterior, st, tem_visao);

        const uint16_t* ult_readout = vaga.buf_readout_passo + uint64_t(n_tokens - 1u) * OCULTO;
        if (hipMemcpyAsync(vaga.buf_oculto_ultimo, ult_readout, size_t(OCULTO) * sizeof(uint16_t),
                           hipMemcpyDeviceToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: D2D of buf_oculto_ultimo failed");
        }

        *vaga.h_token_out = -1;
        if (hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipStreamSynchronize(st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: token synchronization/read failed");
        }
        const int32_t prox = vaga.h_token_out[0];
        if (prox < 0 || prox >= VOCABULARIO) {
            throw std::runtime_error("ExecutorMistral5HIP: non-finite logits detected in argmax (token=" +
                                     std::to_string(prox) + ")");
        }
        vaga.posicao_atual += n_tokens;
        vaga.mtp_kv_posicao += n_pares_mtp;
        vaga.historico_tokens.insert(vaga.historico_tokens.end(), tokens_ids_host, tokens_ids_host + n_tokens);
        vaga.ultimo_oculto_pronto = true;
        vaga.contaminada = false;
        return prox;
    }

    /**
     * Enfileira 1 passo do bloco `mtp_layers.0` (capturável em `hipGraph_t` quando `pos_dev != nullptr`).
     *
     * @param vaga estado da vaga
     * @param pos_mtp posição no banco KV `IDX_DSA_MTP` (usada quando `pos_dev == nullptr`)
     * @param pos_dev ponteiro device `[1]` com `pos_mtp` para captura em grafo HIP (ou nullptr)
     * @param st fluxo HIP
     * @return void
     */
    void enfileirar_um_passo_mtp(EstadoVagaMistral5HIP& vaga, uint32_t pos_mtp, const uint32_t* pos_dev,
                                 hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        constexpr int IDX_DSA_MTP = CAMADAS_DSA;

        hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, 1u), dim3(256u), 0, st,
                           pesos_.tok_embeddings, vaga.buf_tokens_in, vaga.wide_buf, 1u);
        checar_lancamento_hip("mistral5_embedding_wide_init_m16(mtp)");

        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.wide_buf, pesos_.mtp.norm_embed, vaga.buf_mtp_cat, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_norm_e)");
        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, pesos_.mtp.norm_oculto, vaga.buf_mtp_cat + OCULTO, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_norm_h)");
        lancar_densa(pesos_.mtp.linear_fusao, vaga.buf_mtp_cat, vaga.buf_mtp_h0, nullptr, 1u, 0u, st);

        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, vaga.x_norm, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_attn_norm)");
        executar_dsa_camada(pesos_.mtp.dsa, IDX_DSA_MTP, vaga.x_norm, vaga, vaga.y_bloco, pos_mtp, pos_dev, 1u, st);

        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h0, pesos_.mtp.moe.shortcut_pre_norm, vaga.x_moe_norm, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_moe_shortcut)");
        hipLaunchKernelGGL(mistral5_somar_par_bf16_m16, dim3(12u), dim3(256u), 0, st,
                           vaga.buf_mtp_h0, vaga.y_bloco, vaga.buf_mtp_h, OCULTO);
        checar_lancamento_hip("mistral5_somar_par_bf16_m16(mtp_res1)");
        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, pesos_.mtp.moe.ffn_norm, vaga.x_norm, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_ffn_norm)");
        executar_moe_latente(pesos_.mtp.moe, vaga.x_moe_norm, vaga.x_norm, vaga, vaga.y_moe, 1u, st);

        hipLaunchKernelGGL(mistral5_somar_par_bf16_m16, dim3(12u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, vaga.y_moe, vaga.buf_mtp_h, OCULTO);
        checar_lancamento_hip("mistral5_somar_par_bf16_m16(mtp_res2)");

        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, pesos_.mtp.norm_final, vaga.buf_mtp_h, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_norm)");
        lancar_lm_head(vaga.buf_mtp_h, vaga, 1u, st, true);
    }

    /**
     * Executa o draft especulativo MTP (`mtp_layers.0`, até `passos <= 3`) reutilizando `vaga.buf_oculto_ultimo`.
     *
     * @param vaga estado da vaga após `executar_passo_alvo`
     * @param token_ancora token recém-emitido pelo alvo (validado em `[0, 262144)`)
     * @param tokens_draft_out saída host `[3]` com os tokens especulativos propostos
     * @param n_passos quantidade de rascunhos a gerar (`1..3`, padrão `3`)
     * @param stream fluxo HIP
     * @return void
     */
    void executar_draft_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora,
                            int32_t (&tokens_draft_out)[dimensoes_mistral5::MTP_PROFUNDIDADE],
                            int n_passos = dimensoes_mistral5::MTP_PROFUNDIDADE,
                            hipStream_t stream = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: slot contaminated");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: weights were moved or released");
        }
        if (!vaga.ultimo_oculto_pronto || vaga.posicao_atual == 0u ||
            vaga.mtp_kv_posicao != vaga.posicao_atual - 1u) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: requires a synchronized executar_passo_alvo first");
        }
        if (token_ancora < 0 || token_ancora >= VOCABULARIO) {
            throw std::invalid_argument("ExecutorMistral5HIP::executar_draft_mtp: token_ancora outside [0, 262144)");
        }
        if (n_passos < 1 || n_passos > MTP_PROFUNDIDADE ||
            vaga.mtp_kv_posicao + uint32_t(n_passos) > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: insufficient context or invalid n_passos");
        }

        hipStream_t st = stream ? stream : vaga.stream_exec;
        vaga.contaminada = true;
        if (hipMemcpyAsync(vaga.buf_mtp_h, vaga.buf_oculto_ultimo, size_t(OCULTO) * sizeof(uint16_t),
                           hipMemcpyDeviceToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: hidden state D2D failed");
        }

        int32_t tok_atual = token_ancora;
        for (int passo = 0; passo < n_passos; ++passo) {
            if (tok_atual < 0 || tok_atual >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: invalid draft token");
            }
            vaga.h_tokens_in[0] = tok_atual;
            if (hipMemcpyAsync(vaga.buf_tokens_in, vaga.h_tokens_in, sizeof(int32_t), hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: token H2D failed");
            }
            const uint32_t pos_mtp = vaga.mtp_kv_posicao + uint32_t(passo);
            if (usar_grafo_ && (pos_mtp + 1u) <= DSA_TOPK) {
                *vaga.h_pos_mtp = pos_mtp;
                if (hipMemcpyAsync(vaga.d_pos_mtp, vaga.h_pos_mtp, sizeof(uint32_t), hipMemcpyHostToDevice, st) != hipSuccess) {
                    throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: H2D of d_pos_mtp failed");
                }
                if (!vaga.grafo_mtp_curto) {
                    capturar_grafo_hip(st, vaga.grafo_mtp_curto, [&](hipStream_t sc) {
                        enfileirar_um_passo_mtp(vaga, 0u, vaga.d_pos_mtp, sc);
                    });
                }
                if (hipGraphLaunch(vaga.grafo_mtp_curto, st) != hipSuccess) {
                    throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: hipGraphLaunch(mtp) failed");
                }
            } else {
                enfileirar_um_passo_mtp(vaga, pos_mtp, nullptr, st);
            }

            vaga.h_token_out[0] = -1;
            if (hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess ||
                hipStreamSynchronize(st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: synchronization failed");
            }
            tok_atual = vaga.h_token_out[0];
            if (tok_atual < 0 || tok_atual >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_draft_mtp: non-finite logits in draft argmax (token=" +
                                         std::to_string(tok_atual) + ")");
            }
            tokens_draft_out[passo] = tok_atual;
        }
        vaga.contaminada = false;
    }

    /**
     * Executa um passo completo de decodificação especulativa MTP `M=4` (`1` âncora + até `3` rascunhos) com
     * verificação greedy exata (`δ = 0` bit-idêntica a `executar_passo_alvo` `M=1`) e rollback O(1) dos estados GDP.
     *
     * @param vaga estado sincronizado da vaga
     * @param token_ancora último token confirmado da sequência
     * @param limite_aceitos máximo de tokens aceitáveis neste passo (`1..4`, respeitando `max_saida` e `contexto_max`)
     * @param tokens_aceitos_out buffer host `[4]` recebendo os `n_aceitos` novos tokens confirmados
     * @param stream fluxo HIP (quando nullptr, usa `vaga.stream_exec`)
     * @return uint32_t quantidade de tokens aceitos em `[1, limite_aceitos]`
     * @throws std::runtime_error em erro de contrato ou falha HIP
     * @llmdoc Usa `grafo_m4_curto` (1 único `hipGraphLaunch` para todo o tronco de 44 blocos + `lm_head<4>`) sempre
     *   que `limite_aceitos == 4 && posicao_atual + 4 <= 2048`. Se `aceitos < m_verif`, restaura os 32 estados GDP
     *   em 2 cópias D2D (`30,19 MiB` total, ~0,14 ms) sem recomputação.
     */
    uint32_t executar_verificar_mtp_m4(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos,
                                       int32_t (&tokens_aceitos_out)[4], hipStream_t stream = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: slot contaminated");
        }
        if (!pesos_.tok_embeddings) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: weights were moved or released");
        }
        if (token_ancora < 0 || token_ancora >= VOCABULARIO) {
            throw std::invalid_argument("ExecutorMistral5HIP::executar_verificar_mtp_m4: token_ancora outside [0, 262144)");
        }
        auto recuar_para_m1 = [&]() -> uint32_t {
            tokens_aceitos_out[0] = executar_passo_alvo(vaga, &token_ancora, 1u, stream);
            if (vaga.lookup_pular_restantes > 0u) --vaga.lookup_pular_restantes;
            return 1u;
        };
        if (!usar_mtp_ || limite_aceitos <= 1u || vaga.posicao_atual + 2u > vaga.contexto_max) {
            return recuar_para_m1();
        }
        // MTP adaptativo com histerese exponencial (4 -> 8 -> 16 -> 32 passos): em prosa aberta de baixa aceitação,
        // opera em M=1 e sonda periodicamente para retornar imediatamente a MTP ao entrar em código/JSON.
        if (mtp_adaptativo_ && vaga.mtp_pular_restantes > 0u) {
            --vaga.mtp_pular_restantes;
            return recuar_para_m1();
        }
        const uint32_t folga_ctx = vaga.contexto_max - vaga.posicao_atual;
        const bool hibrido_ativo = (mtp_hibrido_ && mtp_profundidade_ == 1u && !mtp_adaptativo_);

        // Prompt Lookup em CPU (<0,03 ms): em código/edição/JSON repetitivo pula executar_draft_mtp (~10,5 ms GPU)
        // e propõe até 3 tokens direto para verify M=4 mantendo δ = 0 bit-exato com M=1.
        bool usou_lookup = false;
        int32_t drafts[MTP_PROFUNDIDADE] = {0, 0, 0};
        uint32_t m_alvo = hibrido_ativo ? (vaga.mtp_em_m4 ? 4u : 2u) : (1u + mtp_profundidade_);
        uint32_t m_verif = std::min<uint32_t>({limite_aceitos, m_alvo, 4u, folga_ctx});
        if (usar_lookup_ && vaga.lookup_pular_restantes == 0u && limite_aceitos >= 2u && folga_ctx >= 2u) {
            const uint32_t k_lookup = std::min<uint32_t>({limite_aceitos - 1u, uint32_t(MTP_PROFUNDIDADE), folga_ctx - 1u});
            if (k_lookup >= 1u) {
                const auto lk = ::megakernel::host_win::buscar_lookup_ngram(
                    vaga.historico_tokens, token_ancora, int32_t(k_lookup), 5, 8, int64_t(VOCABULARIO));
                if (lk.encontrou && lk.quantidade >= 1) {
                    const uint32_t q_lk = std::min<uint32_t>(uint32_t(lk.quantidade), k_lookup);
                    for (uint32_t j = 0u; j < q_lk; ++j) drafts[j] = lk.propostas[j];
                    usou_lookup = true;
                    m_alvo = 1u + q_lk;
                    m_verif = m_alvo;
                }
            }
        }
        if (m_verif <= 1u) {
            return recuar_para_m1();
        }
        if (!vaga.ultimo_oculto_pronto || vaga.posicao_atual == 0u ||
            vaga.mtp_kv_posicao != vaga.posicao_atual - 1u) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: requires a synchronized executar_passo_alvo first");
        }

        hipStream_t st = stream ? stream : vaga.stream_exec;
        GuardaEventoHIP ev_a, ev_b, ev_c, ev_d;
        const bool medir_mtp = (perfil_ativo_ && m_verif == m_alvo && !perfil_mtp_impresso_);
        if (medir_mtp) {
            perfil_mtp_impresso_ = true;
            if (vaga.buf_m4_unicos_diag) {
                (void)hipMemsetAsync(vaga.buf_m4_unicos_diag, 0, sizeof(unsigned int), st);
            }
            ev_a.criar();
            ev_b.criar();
            ev_c.criar();
            ev_d.criar();
            (void)hipEventRecord(ev_a.ev, st);
        }
        if (!usou_lookup) {
            executar_draft_mtp(vaga, token_ancora, drafts, int(m_verif - 1u), st);
        }
        if (medir_mtp) (void)hipEventRecord(ev_b.ev, st);

        vaga.h_tokens_in[0] = token_ancora;
        vaga.h_tokens_in[1] = drafts[0];
        vaga.h_tokens_in[2] = drafts[1];
        vaga.h_tokens_in[3] = drafts[2];
        if (hipMemcpyAsync(vaga.buf_tokens_in, vaga.h_tokens_in, size_t(m_verif) * sizeof(int32_t),
                           hipMemcpyHostToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: H2D of entrada failed");
        }

        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;

        if (vaga.amostragem.ativa()) {
            *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                vaga.amostragem, uint64_t(vaga.posicao_atual));
            if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: H2D of d_param_amostragem failed");
            }
        }

        if (usar_grafo_ && m_verif >= 2u && m_verif <= 4u && (vaga.posicao_atual + m_verif) <= DSA_TOPK) {
            *vaga.h_pos_atual = vaga.posicao_atual;
            if (hipMemcpyAsync(vaga.d_pos_atual, vaga.h_pos_atual, sizeof(uint32_t), hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: H2D of d_pos_atual failed");
            }
            hipGraphExec_t& g_ref = vaga.amostragem.ativa() ? vaga.grafo_m_curto_stoch[m_verif - 1u] : vaga.grafo_m_curto[m_verif - 1u];
            if (!g_ref) {
                capturar_grafo_hip(st, g_ref, [&](hipStream_t sc) {
                    enfileirar_tronco_e_cabeca(vaga, m_verif, m_verif, vaga.d_pos_atual, true, sc);
                });
            }
            if (hipGraphLaunch(g_ref, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: hipGraphLaunch(m) failed");
            }
        } else {
            enfileirar_tronco_e_cabeca(vaga, m_verif, m_verif, nullptr, true, st);
        }
        if (medir_mtp) (void)hipEventRecord(ev_c.ev, st);

        for (uint32_t k = 0u; k < 4u; ++k) vaga.h_token_out[k] = -1;
        if (hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, size_t(m_verif) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipStreamSynchronize(st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: verify sync failed");
        }
        int32_t alvo[4] = {vaga.h_token_out[0], vaga.h_token_out[1], vaga.h_token_out[2], vaga.h_token_out[3]};
        for (uint32_t k = 0u; k < m_verif; ++k) {
            if (alvo[k] < 0 || alvo[k] >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: non-finite logits in verify argmax (pos=" +
                                         std::to_string(k) + ", token=" + std::to_string(alvo[k]) + ")");
            }
        }

        // Verificação greedy exata (δ = 0): alvo[0] sempre aceito; aceita alvo[k+1] enquanto alvo[k] == drafts[k]
        uint32_t aceitos = 1u;
        tokens_aceitos_out[0] = alvo[0];
        for (uint32_t k = 0u; k + 1u < m_verif; ++k) {
            if (alvo[k] == drafts[k]) {
                tokens_aceitos_out[aceitos] = alvo[k + 1u];
                ++aceitos;
            } else {
                break;
            }
        }

        // Rollback O(1) dos 32 estados GDP caso aceitos < m_verif (2 cópias D2D contíguas de 30,19 MiB)
        if (aceitos < m_verif) {
            const uint32_t snap_idx = aceitos - 1u;  // 0, 1 ou 2
            const float* src_s = vaga.gdp_snap_s_bloco + uint64_t(snap_idx) * EstadoVagaMistral5HIP::FLOATS_S_TOTAL;
            const float* src_c = vaga.gdp_snap_conv_bloco + uint64_t(snap_idx) * EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL;
            if (hipMemcpyAsync(vaga.gdp_estado_s_bloco, src_s,
                               size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL) * sizeof(float),
                               hipMemcpyDeviceToDevice, st) != hipSuccess ||
                hipMemcpyAsync(vaga.gdp_conv_bloco, src_c,
                               size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL) * sizeof(float),
                               hipMemcpyDeviceToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: GDP rollback D2D failed");
            }
        }

        // Alimenta causalmente o KV do MTP somente para os `aceitos` tokens confirmados (sobrescreve rascunhos rejeitados)
        alimentar_kv_mtp(vaga, aceitos, true, st);
        const uint16_t* ult_aceito = vaga.buf_readout_passo + uint64_t(aceitos - 1u) * OCULTO;
        if (hipMemcpyAsync(vaga.buf_oculto_ultimo, ult_aceito, size_t(OCULTO) * sizeof(uint16_t),
                           hipMemcpyDeviceToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: commit D2D failed");
        }
        if (medir_mtp) (void)hipEventRecord(ev_d.ev, st);
        // O commit (rollback GDP + alimentar_kv_mtp + buf_oculto_ultimo) toca apenas buffers exclusivos da vaga no
        // mesmo stream FIFO `vaga.stream_exec`; sem perfil nem stream externo, evita a barreira redundante no host.
        if (medir_mtp || stream != nullptr) {
            if (hipStreamSynchronize(st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: commit sync failed");
            }
        }
        if (medir_mtp) {
            float ms_draft = 0.0f, ms_verif = 0.0f, ms_commit = 0.0f;
            (void)hipEventElapsedTime(&ms_draft, ev_a.ev, ev_b.ev);
            (void)hipEventElapsedTime(&ms_verif, ev_b.ev, ev_c.ev);
            (void)hipEventElapsedTime(&ms_commit, ev_c.ev, ev_d.ev);
            unsigned int unicos_tot = 0u;
            if (dedup_moe_m4_ && vaga.buf_m4_unicos_diag) {
                (void)hipMemcpy(&unicos_tot, vaga.buf_m4_unicos_diag, sizeof(unsigned int), hipMemcpyDeviceToHost);
            }
            const float unicos_med = float(unicos_tot) / float(CAMADAS_MOE);
            std::fprintf(stderr,
                         "RESULTADO m5_mtp_perfil m=%u aceitos=%u lookup=%d draft_ms=%.3f verif_ms=%.3f commit_ms=%.3f total_ms=%.3f unicos_med=%.2f/%u\n",
                         m_verif, aceitos, usou_lookup ? 1 : 0, ms_draft, ms_verif, ms_commit,
                         ms_draft + ms_verif + ms_commit, unicos_med, m_verif * uint32_t(TOPK));
            std::fflush(stderr);
        }

        // Guarda anti-falso-positivo do Prompt Lookup: 2 falhas consecutivas (aceitos==1) ativam pausa de 4 passos.
        if (usou_lookup) {
            if (aceitos <= 1u) {
                ++vaga.lookup_falhas_seguidas;
                if (vaga.lookup_falhas_seguidas >= 2u) {
                    vaga.lookup_pular_restantes = 4u;
                    vaga.lookup_falhas_seguidas = 0u;
                }
            } else {
                vaga.lookup_falhas_seguidas = 0u;
            }
        } else if (vaga.lookup_pular_restantes > 0u) {
            --vaga.lookup_pular_restantes;
        }

        // Escalonador híbrido M=2 <-> M=4 (atualizado apenas em rodadas do MTP neural).
        if (!usou_lookup && hibrido_ativo && m_verif == m_alvo) {
            constexpr uint32_t STREAK_PROMOCAO_M4 = 3u;
            if (!vaga.mtp_em_m4) {
                if (aceitos == 2u) {
                    ++vaga.mtp_streak_cheio;
                    if (vaga.mtp_streak_cheio >= STREAK_PROMOCAO_M4) {
                        vaga.mtp_em_m4 = true;
                        vaga.mtp_streak_cheio = 0u;
                    }
                } else {
                    vaga.mtp_streak_cheio = 0u;
                }
            } else {
                if (aceitos < 4u) {
                    vaga.mtp_em_m4 = false;
                    vaga.mtp_streak_cheio = 0u;
                }
            }
        }

        // Atualiza a histerese do MTP adaptativo a partir da taxa real de tokens aceitos por rodada
        if (!usou_lookup && mtp_adaptativo_ && m_verif == m_alvo) {
            vaga.mtp_ema_aceitos = 0.70f * vaga.mtp_ema_aceitos + 0.30f * float(aceitos);
            // Ponto de equilíbrio depende de m_verif: M=4 precisa >= ~2,05 tok/rodada; M=3 >= ~1,80; M=2 >= ~1,45
            const float limiar = (m_verif == 4u) ? 2.05f : ((m_verif == 3u) ? 1.80f : 1.45f);
            if (aceitos >= (m_verif >= 3u ? 3u : 2u) || vaga.mtp_ema_aceitos >= limiar + 0.15f) {
                vaga.mtp_rodadas_baixas = 0u;
                vaga.mtp_pausa_atual = 4u;
                if (aceitos >= 3u && vaga.mtp_ema_aceitos < 2.5f) {
                    vaga.mtp_ema_aceitos = 2.5f;
                }
            } else if (vaga.mtp_ema_aceitos < limiar) {
                ++vaga.mtp_rodadas_baixas;
                if (vaga.mtp_rodadas_baixas >= 2u || (vaga.mtp_pausa_atual > 4u && aceitos <= 1u)) {
                    vaga.mtp_pular_restantes = vaga.mtp_pausa_atual;
                    vaga.mtp_pausa_atual = std::min<uint32_t>(vaga.mtp_pausa_atual * 2u, 32u);
                    vaga.mtp_rodadas_baixas = 0u;
                }
            }
        }

        vaga.posicao_atual += aceitos;
        vaga.mtp_kv_posicao += aceitos;
        vaga.historico_tokens.insert(vaga.historico_tokens.end(), vaga.h_tokens_in, vaga.h_tokens_in + aceitos);
        vaga.ultimo_oculto_pronto = true;
        vaga.contaminada = false;
        return aceitos;
    }

private:
    void liberar_triagem_() noexcept {
        if (lm_alto_) { (void)hipFree(lm_alto_); lm_alto_ = nullptr; }
        if (lm_par_) { (void)hipFree(lm_par_); lm_par_ = nullptr; }
    }

    const PesosMistral5GPU& pesos_;
    mutable ArenaPrefillMistral5HIP arena_prefill_;
    uint8_t* lm_alto_ = nullptr;
    megakernel::mistral5::ParLinhaM5* lm_par_ = nullptr;
    bool usar_grafo_ = true;
    bool usar_mtp_ = true;
    bool perfil_ativo_ = false;
    uint32_t mtp_profundidade_ = 1u;
    bool mtp_adaptativo_ = false;
    bool dedup_moe_m4_ = true;
    bool mtp_hibrido_ = true;
    bool usar_lookup_ = true;
    mutable bool perfil_impresso_ = false;
    mutable bool perfil_mtp_impresso_ = false;
};

}  // namespace megakernel::host_win::mistral5
