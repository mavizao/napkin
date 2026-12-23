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
 *   `enfileirar_draft_mtp`.
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Compila integralmente para `gfx1151` com `0 B/lane` de spill e zero dependência de `.mkg1` legado.
 *   Pronto para calibração numérica camada a camada (`δ = 0`) assim que os 4 shards de 58,94 GiB forem baixados.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <initializer_list>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../native/gfx1151/amostragem_estocastica_m16.h"
#include "../native/gfx1151/mistral5/amostragem_m5.h"
#include "../native/gfx1151/mistral5/cabeca_triagem_m5.h"
#include "../native/gfx1151/mistral5/dsa_m16.h"
#include "../native/gfx1151/mistral5/gdp_m16.h"
#include "../native/gfx1151/mistral5/gemv_m5.h"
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
 * @return void
 * @llmdoc Grid: `((total + 255) / 256)`, Block: `(256)`, `0 B/lane` spill.
 */
__global__ __launch_bounds__(256, 8)
void mistral5_sqrelu_clamp_m16(uint16_t* __restrict__ dados, uint64_t total) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (idx >= total) return;
    dados[idx] = f32_para_bf16(sqrelu_clamp_seguro_m5(bf16_para_f32(dados[idx])));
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
 * Escolhe quantos tokens verificar por passo no modo híbrido, pelo acerto recente de cada rascunho do MTP.
 *
 * @llmdoc Guarda a chance condicional do 1o, 2o e 3o rascunho em médias móveis e pega o `M` de mais tokens esperados por tempo. O
 *   passo da média começa em 1/16 e cai a 5%; cada resultado também puxa as outras posições, com 30% do peso. Com `M = 1`
 *   nada se aprende, então um `M = 2` sai a cada 9 passos assim. Só muda a velocidade: os tokens são sempre os do alvo.
 */
struct EscolhaProfundidadeMTP {
    /** Tempo do passo relativo ao `M = 1`, por `[Normal][com temperatura][M]`: a cabeça inteira pesa igual em qualquer `M`. */
    static constexpr float CUSTO[2][2][5] = {{{0.0f, 1.0f, 1.39f, 1.71f, 2.02f}, {0.0f, 1.0f, 1.26f, 1.48f, 1.65f}},
                                             {{0.0f, 1.0f, 1.27f, 1.44f, 1.62f}, {0.0f, 1.0f, 1.15f, 1.27f, 1.38f}}};
    float chance[3] = {0.6f, 0.6f, 0.6f};
    uint32_t rodadas = 0u;                 ///< passos com rascunho já observados
    uint32_t sem_rascunho = 0u;            ///< passos `M = 1` seguidos

    /**
     * Escolhe a profundidade do próximo passo.
     *
     * @param normal verdadeiro com a `lm_head` em BF16 (modo Normal)
     * @param temperatura verdadeiro quando a vaga sorteia os tokens
     * @return uint32_t tokens a verificar (`1..4`)
     */
    uint32_t escolher(bool normal, bool temperatura) {
        const float (&custo)[5] = CUSTO[normal ? 1 : 0][temperatura ? 1 : 0];
        uint32_t melhor = 1u;
        float nota = 1.0f / custo[1], todos = 1.0f, esperado = 1.0f;
        for (uint32_t m = 2u; m <= 4u; ++m) {
            todos *= chance[m - 2u];
            esperado += todos;
            if (esperado / custo[m] > nota) {
                nota = esperado / custo[m];
                melhor = m;
            }
        }
        if (melhor > 1u) return melhor;
        if (++sem_rascunho <= 8u) return 1u;
        sem_rascunho = 0u;
        return 2u;
    }

    /**
     * Aprende com um passo do MTP.
     *
     * @param m tokens verificados (`2..4`)
     * @param aceitos tokens aceitos (`1..m`)
     * @return void
     */
    void registrar(uint32_t m, uint32_t aceitos) {
        const float passo = std::max(0.05f, 1.0f / float(++rodadas + 16u));
        for (uint32_t i = 0u; i + 1u < m; ++i) {
            const float certo = (aceitos > i + 1u) ? 1.0f : 0.0f;
            for (uint32_t j = 0u; j < 3u; ++j) chance[j] += passo * ((i == j) ? 1.0f : 0.3f) * (certo - chance[j]);
            if (certo == 0.0f) break;
        }
    }
};

/** Passo do MTP já decidido: o que verificar e, com `na_fila`, lançado na GPU e ainda sem resultado lido. */
struct PlanoMTP {
    bool pronto = false;
    bool na_fila = false;
    bool usou_lookup = false;              ///< rascunhos vindos do histórico, e não do MTP
    int32_t ancora = -1;                   ///< token de entrada do passo
    uint32_t m_alvo = 1u;                  ///< tokens que a escolha da profundidade pediu
    uint32_t m_verif = 1u;                 ///< tokens a verificar (`1` = passo simples, sem rascunho)
    int32_t rascunhos[3] = {0, 0, 0};      ///< só os do histórico; os do MTP ficam na GPU até o fim do passo

    /** @return bool verdadeiro se o MTP gera os rascunhos deste passo */
    bool rascunhos_do_mtp() const noexcept { return m_verif > 1u && !usou_lookup; }
};

/**
 * Estado dinâmico RAII de uma vaga de atendimento do Mistral 5 Nano na GPU HIP.
 *
 * @llmdoc Aloca os 32 estados GDP em blocos contíguos (`24 MiB` estado S + `6,19 MiB` conv) num
 *   anel de 4 versões (aceitar parte de uma verificação MTP só troca o índice), os 8 bancos paginados de KV+indexador
 *   DSA FP8 + 1 banco dedicado do MTP e stream dedicado não-bloqueante.
 */
struct EstadoVagaMistral5HIP {
    uint32_t contexto_max = 0;
    uint32_t num_paginas = 0;
    uint32_t posicao_atual = 0;
    uint32_t mtp_kv_posicao = 0;
    uint32_t max_tokens_passo = 16;
    bool ultimo_oculto_pronto = false;
    bool contaminada = false;

    // Estado do MTP adaptativo/híbrido (M=1..4) e Prompt Lookup por vaga (reiniciado a cada nova requisição)
    float mtp_ema_aceitos = 2.5f;
    uint32_t mtp_pular_restantes = 0u;
    uint32_t mtp_pausa_atual = 4u;
    uint32_t mtp_rodadas_baixas = 0u;
    EscolhaProfundidadeMTP escolha_mtp{};
    std::vector<int32_t> historico_tokens;  ///< Histórico confirmado `[0 .. posicao_atual)` para Prompt Lookup CPU
    uint32_t lookup_falhas_seguidas = 0u;
    uint32_t lookup_pular_restantes = 0u;
    megakernel::amostragem::ConfigAmostragemReq amostragem{}; ///< Amostragem da requisição (`temperatura==0` = greedy)

    hipStream_t stream_exec = nullptr;
    hipStream_t fluxo_conjunto = nullptr;  ///< fluxo de outra vaga com o fim do último passo conjunto desta, ou nullptr
    megakernel::amostragem::ParamAmostragemDev* d_param_amostragem = nullptr; ///< [1] parâmetros de amostragem (32 B)

    // Passo `M=1` sem MTP enfileirado enquanto o anterior ainda roda, com o token vindo da própria GPU
    PlanoMTP plano_mtp{};                 ///< passo do MTP decidido antes de ser pedido
    bool pode_adiantar = false;           ///< a requisição ainda pede outro token e nenhuma outra vaga usa a GPU
    bool passo_adiantado = false;         ///< há um passo na fila além de `posicao_atual`
    int32_t token_adiantado = -1;         ///< token de entrada desse passo
    uint32_t lado_token = 0u;             ///< metade de `h_token_out` e evento do último passo enfileirado (`0..1`)
    hipEvent_t ev_token[2] = {nullptr, nullptr};

    // 32 camadas GDP em blocos contíguos
    static constexpr uint64_t FLOATS_S_POR_CAMADA =
        uint64_t(dimensoes_mistral5::GDP_CABECAS_QK) * dimensoes_mistral5::GDP_DIM_V_CABECA *
        dimensoes_mistral5::GDP_DIM_QK_CABECA;
    static constexpr uint64_t FLOATS_S_TOTAL = uint64_t(dimensoes_mistral5::CAMADAS_GDP) * FLOATS_S_POR_CAMADA;
    static constexpr uint64_t FLOATS_CONV_Q = uint64_t(dimensoes_mistral5::GDP_DIM_Q) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_K = uint64_t(dimensoes_mistral5::GDP_DIM_K) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_V = uint64_t(dimensoes_mistral5::GDP_DIM_V) * (dimensoes_mistral5::GDP_CONV - 1);
    static constexpr uint64_t FLOATS_CONV_POR_CAMADA = FLOATS_CONV_Q + FLOATS_CONV_K + FLOATS_CONV_V;
    static constexpr uint64_t FLOATS_CONV_TOTAL = uint64_t(dimensoes_mistral5::CAMADAS_GDP) * FLOATS_CONV_POR_CAMADA;

    // Anel de versões do estado: o passo lê a atual e grava uma por token nas seguintes; aceitar `n` tokens só avança o índice.
    static constexpr uint32_t VERSOES_GDP = 4u;
    float* gdp_s_versoes = nullptr;       ///< [4, 32, 24, 64, 128] FP32 (96 MiB)
    float* gdp_conv_versoes = nullptr;    ///< [4, 32, 16896, 3] FP32 (24,75 MiB)
    uint32_t versao_gdp = 0u;             ///< versão atual (`0..3`)
    float* gdp_estado_s_bloco = nullptr;  ///< [32, 24, 64, 128] FP32 da versão atual
    float* gdp_conv_bloco = nullptr;      ///< [32, 16896, 3] FP32 da versão atual
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_estado_s{};
    std::array<float*, dimensoes_mistral5::CAMADAS_GDP> gdp_conv_q{};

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
    float* buf_moe_parcial_f32 = nullptr;  ///< [M, 10, MOE_W2_PARTES, 768] FP32 (parcelas de `w2` por par)
    float* buf_dsa_parciais = nullptr;     ///< [M, 32, 4128] FP32 softmax parciais da atenção dividida
    uint16_t* buf_mtp_cat = nullptr;       ///< [M, 6144] BF16 (`mtp_norm_e || mtp_norm_h`)
    float* buf_logits_vocab = nullptr;     ///< [4, 262144] FP32 (modo Normal BF16 ou triagem desativada)
    float* buf_lm_sup = nullptr;           ///< [4, 262144] FP32 cotas superiores da triagem; com temperatura, lista de candidatos
    megakernel::mistral5::EstadoAmostraM5* buf_amostra = nullptr;  ///< [4] redução do sorteio com temperatura
    unsigned long long* buf_lm_melhor = nullptr;  ///< [4] linha de maior estimativa da triagem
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
        fluxo_conjunto = nullptr;
        historico_tokens.clear();
        lookup_falhas_seguidas = 0u;
        lookup_pular_restantes = 0u;
        amostragem = {};

        if (hipStreamCreateWithFlags(&stream_exec, hipStreamNonBlocking) != hipSuccess) {
            stream_exec = nullptr;
            throw std::runtime_error("EstadoVagaMistral5HIP: hipStreamCreateWithFlags failed");
        }

        for (hipEvent_t& ev : ev_token) {
            if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
                ev = nullptr;
                throw std::runtime_error("EstadoVagaMistral5HIP: hipEventCreateWithFlags failed");
            }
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
        d_param_amostragem = static_cast<megakernel::amostragem::ParamAmostragemDev*>(
            alocar_z(sizeof(megakernel::amostragem::ParamAmostragemDev)));

        gdp_s_versoes = static_cast<float*>(alocar_z(size_t(VERSOES_GDP) * size_t(FLOATS_S_TOTAL) * sizeof(float)));
        gdp_conv_versoes = static_cast<float*>(alocar_z(size_t(VERSOES_GDP) * size_t(FLOATS_CONV_TOTAL) * sizeof(float)));
        usar_versao_gdp(0u);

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
        buf_moe_parcial_f32 = static_cast<float*>(alocar_z(M * TOPK * megakernel::mistral5::MOE_W2_PARTES * MOE_LATENTE * sizeof(float)));
        buf_dsa_parciais = static_cast<float*>(alocar_z(
            M * megakernel::mistral5::DSA_PEDACOS_DECODE * megakernel::mistral5::DSA_FLOATS_PARCIAL * sizeof(float)));
        buf_mtp_cat = static_cast<uint16_t*>(alocar_z(M * 2u * OCULTO * sizeof(uint16_t)));
        buf_logits_vocab = static_cast<float*>(alocar_z(4u * size_t(VOCABULARIO) * sizeof(float)));
        buf_amostra = static_cast<megakernel::mistral5::EstadoAmostraM5*>(alocar_z(4u * sizeof(megakernel::mistral5::EstadoAmostraM5)));
        buf_lm_sup = static_cast<float*>(alocar_z(4u * size_t(VOCABULARIO) * sizeof(float)));
        buf_lm_melhor = static_cast<unsigned long long*>(alocar_z(4u * sizeof(unsigned long long)));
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
        const size_t off_param_am = alinhar64(off_tok_out + 4u * sizeof(int32_t));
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
        h_param_amostragem = reinterpret_cast<megakernel::amostragem::ParamAmostragemDev*>(base_h + off_param_am);
    }

    /**
     * Troca a versão atual do estado GDP.
     *
     * @param versao índice no anel (reduzido módulo `VERSOES_GDP`)
     * @return void
     */
    void usar_versao_gdp(uint32_t versao) {
        versao_gdp = versao % VERSOES_GDP;
        gdp_estado_s_bloco = gdp_s_versoes + uint64_t(versao_gdp) * FLOATS_S_TOTAL;
        gdp_conv_bloco = gdp_conv_versoes + uint64_t(versao_gdp) * FLOATS_CONV_TOTAL;
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_GDP; ++i) {
            gdp_estado_s[i] = gdp_estado_s_bloco + uint64_t(i) * FLOATS_S_POR_CAMADA;
            gdp_conv_q[i] = gdp_conv_bloco + uint64_t(i) * FLOATS_CONV_POR_CAMADA;
        }
    }

    /** @return void @llmdoc Sincroniza e destrói o stream da vaga, e libera o bloco host fixado e todos os buffers da vaga sem lançar. */
    void liberar() noexcept {
        if (stream_exec) { (void)hipStreamSynchronize(stream_exec); }
        if (stream_exec) { (void)hipStreamDestroy(stream_exec); stream_exec = nullptr; }
        if (bloco_host_fixado_) { (void)hipHostFree(bloco_host_fixado_); bloco_host_fixado_ = nullptr; }
        h_tokens_in = nullptr;
        h_visao_idx = nullptr;
        h_token_out = nullptr;
        h_param_amostragem = nullptr;
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            if (*it) (void)hipFree(*it);
        }
        alocacoes_.clear();
        gdp_estado_s_bloco = nullptr;
        gdp_conv_bloco = nullptr;
        gdp_s_versoes = nullptr;
        gdp_conv_versoes = nullptr;
        versao_gdp = 0u;
        plano_mtp = {};
        passo_adiantado = false;
        pode_adiantar = false;
        for (hipEvent_t& ev : ev_token) {
            if (ev) { (void)hipEventDestroy(ev); ev = nullptr; }
        }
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
 * Arena compartilhada única (`~1.059 MiB`, independente do número de vagas) para prefill WMMA ladrilhado em blocos
 * de até `M_MAX = 4096` tokens no `ExecutorMistral5HIP`, reservada na abertura por `reservar_arena` quando o
 * contexto passa de `2048` (senão, alocada na primeira chamada de prefill).
 *
 * @llmdoc Mantém `EstadoVagaMistral5HIP` compacto para decode/verify (`M <= 16`) enquanto libera blocos de até 4.096
 *   tokens com reuso `64×`/`128×` em GEMM WMMA e `~40×` nos experts Delta-E8M0 do Latent MoE. Os buffers `*_dsa_lote`
 *   também servem o decode e o draft MTP acima de `2048` tokens; é seguro porque o motor executa uma vaga por vez e
 *   sincroniza o fluxo ao fim de cada passo.
 */
struct ArenaPrefillMistral5HIP {
    static constexpr uint32_t M_MAX = 4096u;
    static constexpr uint32_t MOE_MT_PREFILL = 64u;
    static constexpr uint32_t MOE_PASSAS_MAX =
        uint32_t(dimensoes_mistral5::EXPERTS) + (M_MAX * uint32_t(dimensoes_mistral5::TOPK) - 1u) / MOE_MT_PREFILL;
    static constexpr uint32_t DSA_LOTE_MAX_M = M_MAX;
    static constexpr uint32_t DSA_LOTE_SCORES_MALL_FLOATS = 4u * 1024u * 1024u;  ///< 16 MiB alvo residente na MALL (32 MiB)
    static constexpr uint32_t DSA_LOTE_MIN_SATURACAO = 128u;                     ///< piso de CTAs para saturar 40 CUs em 64k..262k
    static constexpr size_t DSA_LOTE_SCORES_CAP_FLOATS =
        (size_t(M_MAX) * dimensoes_mistral5::TOPK * dimensoes_mistral5::MOE_INTERMEDIARIO * sizeof(uint16_t)) / sizeof(float);
    static_assert(size_t(DSA_LOTE_MAX_M) * dimensoes_mistral5::DSA_TOPK * sizeof(int32_t) <=
                      size_t(M_MAX) * dimensoes_mistral5::TOPK * dimensoes_mistral5::MOE_LATENTE * sizeof(float),
                  "buf_moe_parcial_f32 must accommodate DSA top-k indices for DSA_LOTE_MAX_M tokens");
    bool pronta = false;

    uint16_t* wide_buf = nullptr;          ///< [M_MAX, 3, 3072] BF16
    uint16_t* x_norm = nullptr;            ///< [M_MAX, 3072 + folga] BF16
    uint16_t* x_idx_q_norm = nullptr;      ///< [M_MAX, 3072] BF16
    uint16_t* x_moe_norm = nullptr;        ///< [M_MAX, 3072 + folga] BF16
    uint16_t* y_bloco = nullptr;           ///< [M_MAX, 3072] BF16
    uint16_t* y_moe = nullptr;             ///< [M_MAX, 3072] BF16
    uint16_t* buf_readout_passo = nullptr; ///< [M_MAX, 3072] BF16
    uint16_t* buf_mtp_h0 = nullptr;        ///< [M_MAX, 3072] BF16
    uint16_t* buf_gdp_in = nullptr;        ///< [M_MAX, 18432] BF16
    uint16_t* buf_gdp_bd = nullptr;        ///< [M_MAX, 96] BF16
    uint16_t* buf_o_gdp = nullptr;         ///< [M_MAX, 1536] BF16
    uint16_t* buf_q = nullptr;             ///< [M_MAX, 4096] BF16
    uint16_t* buf_k = nullptr;             ///< [M_MAX, 256] BF16
    uint16_t* buf_v = nullptr;             ///< [M_MAX, 256] BF16
    uint16_t* buf_idx_q = nullptr;         ///< [M_MAX, 512] BF16
    uint16_t* buf_idx_k = nullptr;         ///< [M_MAX, 128] BF16
    uint16_t* buf_idx_w = nullptr;         ///< [M_MAX, 4] BF16
    uint16_t* buf_ffn_inter = nullptr;     ///< [M_MAX, 12288 + folga] BF16
    float* buf_router_logits = nullptr;    ///< [M_MAX, 512] FP32
    int32_t* buf_expert_ids = nullptr;     ///< [M_MAX, 10] int32
    float* buf_expert_pesos = nullptr;     ///< [M_MAX, 10] FP32
    uint16_t* buf_latente_in = nullptr;    ///< [M_MAX, 768] BF16
    uint16_t* buf_latente_norm = nullptr;  ///< [M_MAX, 768] BF16
    uint16_t* buf_moe_h = nullptr;         ///< [M_MAX * 10, 4096] BF16 em ladrilhos (`pos_moe_h_m5`)
    float* buf_moe_parcial_f32 = nullptr;  ///< [M_MAX, 10, 768] FP32
    uint32_t* buf_cnt_exp = nullptr;       ///< [512] uint32
    uint32_t* buf_off_exp = nullptr;       ///< [512] uint32
    uint16_t* buf_passa_exp = nullptr;     ///< [MOE_PASSAS_MAX] uint16 expert_id de cada passada paralela
    uint16_t* buf_passa_p0 = nullptr;      ///< [MOE_PASSAS_MAX] uint16 deslocamento p0 de cada passada paralela
    uint32_t* buf_num_passas = nullptr;    ///< [1] uint32 total efetivo de passadas ativas
    uint16_t* buf_moe_usadas = nullptr;    ///< [MOE_PASSAS_MAX, 4096 / 16] uint16 linhas de `w1` com ativação, por passada
    uint16_t* buf_pares_tok = nullptr;     ///< [M_MAX * 10] uint16
    uint8_t* buf_pares_slot = nullptr;     ///< [M_MAX * 10] uint8
    uint16_t* buf_mtp_cat = nullptr;       ///< [M_MAX, 6144] BF16
    int32_t* buf_tokens_in = nullptr;      ///< [M_MAX] int32
    int32_t* buf_visao_idx = nullptr;      ///< [M_MAX] int32
    std::vector<void*> alocacoes_;

    ArenaPrefillMistral5HIP() = default;
    ArenaPrefillMistral5HIP(const ArenaPrefillMistral5HIP&) = delete;
    ArenaPrefillMistral5HIP& operator=(const ArenaPrefillMistral5HIP&) = delete;
    ~ArenaPrefillMistral5HIP() { liberar(); }

    /** @return void @llmdoc Aloca os buffers de prefill de `M_MAX` tokens na primeira chamada; nas seguintes não faz nada. */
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
        constexpr size_t FOLGA = megakernel::mistral5::FOLGA_LINHA_M5;
        x_norm = static_cast<uint16_t*>(alocar(M * (OCULTO + FOLGA) * sizeof(uint16_t)));
        x_idx_q_norm = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        x_moe_norm = static_cast<uint16_t*>(alocar(M * (OCULTO + FOLGA) * sizeof(uint16_t)));
        y_bloco = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        y_moe = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        buf_readout_passo = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        buf_mtp_h0 = static_cast<uint16_t*>(alocar(M * OCULTO * sizeof(uint16_t)));
        buf_gdp_in = static_cast<uint16_t*>(alocar(M * (GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA) * sizeof(uint16_t)));
        buf_gdp_bd = static_cast<uint16_t*>(alocar(M * (GDP_LINHAS_BETA + GDP_LINHAS_DECAY) * sizeof(uint16_t)));
        buf_o_gdp = static_cast<uint16_t*>(alocar(M * GDP_DIM_SAIDA * sizeof(uint16_t)));
        buf_q = static_cast<uint16_t*>(alocar(M * DSA_DIM_Q * sizeof(uint16_t)));
        buf_k = static_cast<uint16_t*>(alocar(M * DSA_DIM_CABECA * sizeof(uint16_t)));
        buf_v = static_cast<uint16_t*>(alocar(M * DSA_DIM_CABECA * sizeof(uint16_t)));
        buf_idx_q = static_cast<uint16_t*>(alocar(M * DSA_IDX_DIM_Q * sizeof(uint16_t)));
        buf_idx_k = static_cast<uint16_t*>(alocar(M * DSA_IDX_DIM * sizeof(uint16_t)));
        buf_idx_w = static_cast<uint16_t*>(alocar(M * DSA_IDX_CABECAS * sizeof(uint16_t)));
        buf_ffn_inter = static_cast<uint16_t*>(alocar(M * (DENSA_INTERMEDIARIO + FOLGA) * sizeof(uint16_t)));
        buf_router_logits = static_cast<float*>(alocar(M * EXPERTS * sizeof(float)));
        buf_expert_ids = static_cast<int32_t*>(alocar(M * TOPK * sizeof(int32_t)));
        buf_expert_pesos = static_cast<float*>(alocar(M * TOPK * sizeof(float)));
        buf_latente_in = static_cast<uint16_t*>(alocar(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_latente_norm = static_cast<uint16_t*>(alocar(M * MOE_LATENTE * sizeof(uint16_t)));
        buf_moe_h = static_cast<uint16_t*>(alocar(M * TOPK * MOE_INTERMEDIARIO * sizeof(uint16_t)));
        buf_moe_parcial_f32 = static_cast<float*>(alocar(M * TOPK * MOE_LATENTE * sizeof(float)));
        buf_cnt_exp = static_cast<uint32_t*>(alocar(size_t(EXPERTS) * sizeof(uint32_t)));
        buf_off_exp = static_cast<uint32_t*>(alocar(size_t(EXPERTS) * sizeof(uint32_t)));
        buf_passa_exp = static_cast<uint16_t*>(alocar(size_t(MOE_PASSAS_MAX) * sizeof(uint16_t)));
        buf_passa_p0 = static_cast<uint16_t*>(alocar(size_t(MOE_PASSAS_MAX) * sizeof(uint16_t)));
        buf_num_passas = static_cast<uint32_t*>(alocar(sizeof(uint32_t)));
        buf_moe_usadas = static_cast<uint16_t*>(alocar(size_t(MOE_PASSAS_MAX) * (MOE_INTERMEDIARIO / 8u)));
        buf_pares_tok = static_cast<uint16_t*>(alocar(M * TOPK * sizeof(uint16_t)));
        buf_pares_slot = static_cast<uint8_t*>(alocar(M * TOPK * sizeof(uint8_t)));
        buf_mtp_cat = static_cast<uint16_t*>(alocar(M * 2u * OCULTO * sizeof(uint16_t)));
        buf_tokens_in = static_cast<int32_t*>(alocar(M * sizeof(int32_t)));
        buf_visao_idx = static_cast<int32_t*>(alocar(M * sizeof(int32_t)));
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

/** Destino do estado recorrente após os primeiros `tokens` tokens de um bloco de prefill. */
struct GuardaPrefixoBloco {
    uint32_t tokens = 0u;          ///< tokens do bloco dentro do prefixo guardado (`0` = nada a guardar)
    float* gdp_s = nullptr;        ///< [32, 24, 64, 128] FP32
    float* gdp_conv = nullptr;     ///< [32, 16896, 3] FP32
    uint16_t* oculto = nullptr;    ///< [3072] BF16 estado oculto do último token do prefixo
};

/** Linhas seguidas de um passo que pertencem à mesma vaga: o estado GDP e o KV são dela; o resto do passo é comum. */
struct ParteDoPasso {
    EstadoVagaMistral5HIP* vaga;
    uint32_t linha;    ///< primeira linha da parte no passo
    uint32_t tokens;   ///< linhas da parte
    uint32_t posicao;  ///< posição da primeira delas no KV
};

/** Fim do passo de uma vaga: pares a gravar no KV do MTP e linha do último token aceito. */
struct FimDoPasso {
    EstadoVagaMistral5HIP* vaga;
    uint32_t linha;           ///< primeira linha da vaga no passo
    uint32_t aceitos;         ///< linhas que valem
    uint32_t pares;           ///< pares `(token, estado anterior)` a gravar em `posicao ..`
    uint32_t posicao;         ///< posição do primeiro par no KV do MTP
    bool tinha_anterior;      ///< `buf_oculto_ultimo` guarda o estado anterior ao da primeira linha
};

/**
 * Executor HIP completo do Mistral 5 Nano: 44 blocos físicos + verificação especulativa MTP `M=4` (`depth = 3`).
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
     * @param perfil_ativo imprime decomposição por operador na GPU via `hipEventElapsedTime`
     * @throws std::runtime_error se `pesos` estiver incompleto
     */
    explicit ExecutorMistral5HIP(const PesosMistral5GPU& pesos, bool usar_mtp = true,
                                 bool perfil_ativo = false,
                                 bool usar_triagem = true, uint32_t mtp_profundidade = 1u,
                                 bool mtp_adaptativo = false, bool dedup_moe_m4 = true,
                                 bool mtp_hibrido = true, bool usar_lookup = true)
        : pesos_(pesos), usar_mtp_(usar_mtp), perfil_ativo_(perfil_ativo),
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
        if (permitir_triagem) {
            using namespace dimensoes_mistral5;
            using namespace megakernel::mistral5;
            const size_t bytes_par = size_t(VOCABULARIO) * sizeof(ParLinhaM5);
            ColunasCabecaM5 colunas{};
            for (int i = 0; i < CABECA_EXATAS; ++i) {
                const uint32_t c = CABECA_COLUNAS_EXATAS[i];
                colunas.lista[i] = uint16_t(c);
                colunas.mapa[c >> 5] |= 1u << (c & 31u);
            }
            if (hipMalloc(reinterpret_cast<void**>(&lm_plano_), size_t(M5_CABECA_BYTES_PLANO)) != hipSuccess ||
                hipMalloc(reinterpret_cast<void**>(&lm_par_), bytes_par) != hipSuccess ||
                hipMalloc(reinterpret_cast<void**>(&lm_colunas_), sizeof(colunas)) != hipSuccess ||
                (!cabeca_int8() && hipMalloc(reinterpret_cast<void**>(&lm_escala_), size_t(VOCABULARIO) * sizeof(float)) != hipSuccess) ||
                hipMemcpy(lm_colunas_, &colunas, sizeof(colunas), hipMemcpyHostToDevice) != hipSuccess) {
                liberar_triagem_();
                throw std::runtime_error("ExecutorMistral5HIP: hipMalloc failed for the lm_head triage plane");
            }
            if (cabeca_int8()) {
                hipLaunchKernelGGL(mistral5_empacotar_planos_cabeca_m16<false>, dim3(VOCABULARIO / 4u), dim3(128u), 0, nullptr,
                                   pesos_.output_lm_head_int8.dados, pesos_.output_lm_head_int8.escalas_f32, lm_colunas_,
                                   uint32_t(VOCABULARIO), lm_plano_, lm_par_);
            } else {
                hipLaunchKernelGGL(mistral5_empacotar_planos_cabeca_m16<true>, dim3(VOCABULARIO / 4u), dim3(128u), 0, nullptr,
                                   pesos_.output_lm_head, lm_escala_, lm_colunas_, uint32_t(VOCABULARIO), lm_plano_, lm_par_);
            }
            const hipError_t e1 = hipGetLastError();
            const hipError_t e2 = hipDeviceSynchronize();
            if (e1 != hipSuccess || e2 != hipSuccess) {
                liberar_triagem_();
                throw std::runtime_error("ExecutorMistral5HIP: lm_head packing kernel failed");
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

    /** @return bool verdadeiro se a `lm_head` está em INT8 (`--fast`); falso, em BF16. */
    bool cabeca_int8() const noexcept { return pesos_.output_lm_head_int8.pronta(); }

    /** @return bool verdadeiro se a verificação especulativa MTP `M=4` está habilitada. */
    bool mtp_habilitado() const noexcept { return usar_mtp_; }

    /** @return bool verdadeiro se a profundidade do MTP é escolhida a cada passo pelos aceites recentes. */
    bool escolhe_profundidade() const noexcept { return mtp_hibrido_ && mtp_profundidade_ == 1u && !mtp_adaptativo_; }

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
     * Lança a projeção densa na variante de `PASSOS` passos de 1.024 colunas por fatia (ver `lancar_densa_fusao`).
     *
     * @tparam PASSOS resultado de `passos_gemv_m5`
     * @return void
     */
    template <uint32_t PASSOS, int FUSAO_ENTRADA, int FUSAO_SAIDA>
    static void lancar_densa_passos(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                    uint32_t tokens, uint32_t somar, hipStream_t stream,
                                    const uint16_t* wide_in_read_logit, const uint16_t* wide_in_norm,
                                    uint16_t* wide_out_buf, const uint16_t* wide_out_write,
                                    const uint16_t* wide_out_ret) {
        using namespace megakernel::mistral5;
        const bool larga = (m.linhas > 1024u);
        if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
            if ((m.colunas % 16u) != 0u) {
                throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_passos: INT8 K must be a multiple of 16");
            }
            if (tokens == 1u) {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<1, 4, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, 1u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<1, 1, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, 1u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            } else {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<4, 4, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_int8_m16<4, 1, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, reinterpret_cast<const int8_t*>(m.dados), m.escalas_f32,
                                       y_bf16, y_f32, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            }
            checar_lancamento_hip("mistral5_gemv_int8_m16");
        } else if (m.formato == FormatoMatrizDensa::MXFP4Bloco32 && (y_bf16 != nullptr || FUSAO_SAIDA == 1)) {
            if ((m.colunas % 32u) != 0u) {
                throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_passos: MXFP4 K must be a multiple of 32");
            }
            if (tokens == 1u) {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<1, 4, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, 1u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<1, 1, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, 1u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, 1u, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            } else {
                if (larga) {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<4, 4, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 31u) / 32u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                } else {
                    hipLaunchKernelGGL((mistral5_gemv_mxfp4_m16<4, 1, PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>),
                                       dim3((m.linhas + 7u) / 8u, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                       x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, somar,
                                       wide_in_read_logit, wide_in_norm, wide_out_buf, wide_out_write, wide_out_ret);
                }
            }
            checar_lancamento_hip("mistral5_gemv_mxfp4_m16");
        } else {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_passos: invalid matrix format");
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
     * @llmdoc Matriz com cópia por coluna (`w2` depois de `sqReLU`) vai para o kernel esparso.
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
        if constexpr (FUSAO_ENTRADA == 0 && FUSAO_SAIDA == 1) {
            if (m.dados_coluna != nullptr) {
                if (m.linhas % 256u != 0u || m.colunas % 4096u != 0u) {
                    throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_fusao: invalid shape for the sparse w2 projection");
                }
                auto lancar_esparsa = [&]<int TM>() {
                    hipLaunchKernelGGL(megakernel::mistral5::mistral5_gemv_w2_esparso_m5<TM>,
                                       dim3(m.linhas / 256u, (tokens + uint32_t(TM) - 1u) / uint32_t(TM)), dim3(512u), 0, stream,
                                       x, m.dados_coluna, m.escalas_coluna, y_bf16, tokens, m.linhas, m.colunas, somar,
                                       wide_out_buf, wide_out_write, wide_out_ret);
                };
                if (tokens == 1u) lancar_esparsa.template operator()<1>();
                else if (tokens == 2u) lancar_esparsa.template operator()<2>();
                else lancar_esparsa.template operator()<4>();
                checar_lancamento_hip("mistral5_gemv_w2_esparso_m5");
                return;
            }
        }
        auto lancar = [&]<uint32_t PASSOS>(std::integral_constant<uint32_t, PASSOS>) {
            lancar_densa_passos<PASSOS, FUSAO_ENTRADA, FUSAO_SAIDA>(m, x, y_bf16, y_f32, tokens, somar, stream,
                                                                    wide_in_read_logit, wide_in_norm, wide_out_buf,
                                                                    wide_out_write, wide_out_ret);
        };
        const uint32_t passos = passos_gemv_m5(m.colunas);
        if constexpr (FUSAO_ENTRADA == 1 || FUSAO_SAIDA == 2) {
            lancar(std::integral_constant<uint32_t, 3u>{});
        } else if constexpr (FUSAO_SAIDA == 1) {
            if (passos <= 2u) lancar(std::integral_constant<uint32_t, 2u>{});
            else lancar(std::integral_constant<uint32_t, 4u>{});
        } else {
            switch (passos) {
                case 1u: lancar(std::integral_constant<uint32_t, 1u>{}); break;
                case 2u: lancar(std::integral_constant<uint32_t, 2u>{}); break;
                case 3u: lancar(std::integral_constant<uint32_t, 3u>{}); break;
                default: lancar(std::integral_constant<uint32_t, 4u>{}); break;
            }
        }
    }

    /** Wrapper padrão sem fusões de prólogo/epílogo. */
    static void lancar_densa(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                             uint32_t tokens, uint32_t somar, hipStream_t stream) {
        lancar_densa_fusao<0, 0>(m, x, y_bf16, y_f32, tokens, somar, stream);
    }

    /** Projeção de um lançamento conjunto: matriz, entrada e uma das duas saídas. */
    struct ItemDensaConjunta {
        const MatrizDensaGPU& m;
        const uint16_t* x;
        uint16_t* y_bf16;
        float* y_f32;
    };

    /**
     * Despacha projeções densas independentes de `3072` colunas: as MXFP4 e as INT8 pequenas dividem um lançamento; as
     * demais saem sozinhas.
     *
     * @param itens projeções; nenhuma pode ler a saída de outra
     * @param tokens quantidade M
     * @param stream fluxo HIP
     * @return void
     */
    static void lancar_densas_conjuntas(std::initializer_list<ItemDensaConjunta> itens, uint32_t tokens, hipStream_t stream) {
        using namespace megakernel::mistral5;
        GrupoEntradaM5 grupo{};
        uint32_t blocos_i8 = 0u;
        for (const auto& it : itens) {
            const bool cabe = (it.m.colunas == uint32_t(dimensoes_mistral5::OCULTO));
            if (cabe && it.m.formato == FormatoMatrizDensa::MXFP4Bloco32 && it.y_bf16 != nullptr &&
                grupo.quantidade < GEMV_MXFP4_CONJUNTAS) {
                grupo.mxfp4[grupo.quantidade] = {it.x, it.m.dados, it.m.escalas_e8m0, it.y_bf16, it.m.linhas, it.m.colunas};
                grupo.bloco0[grupo.quantidade++] = grupo.blocos_mxfp4;
                grupo.blocos_mxfp4 += (it.m.linhas + 31u) / 32u;
            } else if (cabe && it.m.formato == FormatoMatrizDensa::INT8PorCanal && it.m.linhas <= 1024u &&
                       grupo.int8.quantidade < GEMV_INT8_CONJUNTAS) {
                grupo.int8.alvo[grupo.int8.quantidade++] = {it.x, reinterpret_cast<const int8_t*>(it.m.dados), it.m.escalas_f32,
                                                            it.y_bf16, it.y_f32, it.m.linhas, blocos_i8};
                blocos_i8 += (it.m.linhas + 7u) / 8u;
            } else {
                lancar_densa(it.m, it.x, it.y_bf16, it.y_f32, tokens, 0u, stream);
            }
        }
        const uint32_t grade_t = (tokens + 3u) / 4u;
        if (grupo.quantidade > 0u) {
            const uint32_t total = grupo.blocos_mxfp4 + blocos_i8;
            if (tokens == 1u) {
                hipLaunchKernelGGL(mistral5_gemv_entrada_bloco_m5<1>, dim3(total, 1u), dim3(256u), 0, stream, grupo, 1u);
            } else {
                hipLaunchKernelGGL(mistral5_gemv_entrada_bloco_m5<4>, dim3(total, grade_t), dim3(256u), 0, stream, grupo, tokens);
            }
            checar_lancamento_hip("mistral5_gemv_entrada_bloco_m5");
        } else if (blocos_i8 > 0u) {
            if (tokens == 1u) {
                hipLaunchKernelGGL(mistral5_gemv_int8_grupo_m5<1>, dim3(blocos_i8, 1u), dim3(256u), 0, stream, grupo.int8, 1u);
            } else {
                hipLaunchKernelGGL(mistral5_gemv_int8_grupo_m5<4>, dim3(blocos_i8, grade_t), dim3(256u), 0, stream, grupo.int8, tokens);
            }
            checar_lancamento_hip("mistral5_gemv_int8_grupo_m5");
        }
    }

    /**
     * Despacha `w_in` e `w_beta_decay` de um bloco GDP sem MoE, com `wide_pre + RMSNorm` fundido, num lançamento só quando os
     * formatos permitem.
     *
     * @param g pesos da camada GDP
     * @param vaga estado da vaga (lê `wide_buf`; grava `buf_gdp_in` e `buf_gdp_bd`)
     * @param tokens quantidade M
     * @param stream fluxo HIP
     * @return void
     */
    static void lancar_entrada_gdp(const PesosCamadaGDPGPU& g, const EstadoVagaMistral5HIP& vaga, uint32_t tokens, hipStream_t stream) {
        using namespace megakernel::mistral5;
        const MatrizDensaGPU& w = g.w_in_proj;
        const MatrizDensaGPU& bd = g.w_beta_decay;
        if (w.formato != FormatoMatrizDensa::MXFP4Bloco32 || bd.formato != FormatoMatrizDensa::INT8PorCanal || bd.linhas > 1024u) {
            lancar_densa_fusao<1, 0>(w, vaga.wide_buf, vaga.buf_gdp_in, nullptr, tokens, 0u, stream, g.conexao.read_logit, g.attn_norm);
            lancar_densa_fusao<1, 0>(bd, vaga.wide_buf, vaga.buf_gdp_bd, nullptr, tokens, 0u, stream, g.conexao.read_logit, g.attn_norm);
            return;
        }
        const ProjecaoGemvM5 p = {vaga.wide_buf, w.dados, w.escalas_e8m0, vaga.buf_gdp_in, w.linhas, w.colunas};
        const AlvoGemvInt8M5 a = {vaga.wide_buf, reinterpret_cast<const int8_t*>(bd.dados), bd.escalas_f32, vaga.buf_gdp_bd, nullptr,
                                  bd.linhas, 0u};
        const uint32_t total = (w.linhas + 31u) / 32u + (bd.linhas + 7u) / 8u;
        if (tokens == 1u) {
            hipLaunchKernelGGL(mistral5_gemv_entrada_gdp_m5<1>, dim3(total, 1u), dim3(256u), 0, stream,
                               p, a, g.conexao.read_logit, g.attn_norm, 1u);
        } else {
            hipLaunchKernelGGL(mistral5_gemv_entrada_gdp_m5<4>, dim3(total, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                               p, a, g.conexao.read_logit, g.attn_norm, tokens);
        }
        checar_lancamento_hip("mistral5_gemv_entrada_gdp_m5");
    }

    /**
     * Despacha a atenção MQA `16:1` do decode, verify e draft: `32` grupos por token com softmax parcial + redução.
     *
     * @param vaga estado da vaga (tabela de páginas, bancos KV e `buf_dsa_parciais`)
     * @param di índice do banco KV em `vaga.dsa_*` (`0..7` para tronco, `8` para MTP)
     * @param q [tokens, 16, 256] BF16 consultas
     * @param indices [tokens, 2048] int32 posições selecionadas; pode ser nullptr se nenhum token passa de `2048`
     * @param saida [tokens, 16, 256] BF16 saída da atenção
     * @param pos_base posição do primeiro token
     * @param tokens quantidade de tokens (`<= vaga.max_tokens_passo`)
     * @param st fluxo HIP
     * @return void
     * @llmdoc Único caminho de atenção fora do prefill (denso e esparso), por isso `M=1` e verify coincidem.
     */
    static void lancar_atencao_dividida(const EstadoVagaMistral5HIP& vaga, int di, const uint16_t* q,
                                        const int32_t* indices, uint16_t* saida,
                                        uint32_t pos_base, uint32_t tokens, hipStream_t st) {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (tokens > vaga.max_tokens_passo) {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_atencao_dividida: tokens exceed the slot step capacity");
        }
        hipLaunchKernelGGL(dsa_atender_parcial_m16, dim3(DSA_PEDACOS_DECODE, tokens), dim3(64u), 0, st,
                           q, vaga.tabela_paginas, indices, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                           vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], vaga.buf_dsa_parciais, pos_base, tokens);
        checar_lancamento_hip("dsa_atender_parcial_m16");
        hipLaunchKernelGGL(dsa_atender_reduzir_m16, dim3(DSA_CABECAS_Q, tokens), dim3(256u), 0, st,
                           vaga.buf_dsa_parciais, saida, tokens);
        checar_lancamento_hip("dsa_atender_reduzir_m16");
    }

    /**
     * Despacha a DSA esparsa de `tokens` posições consecutivas (Lightning Indexer -> top-2048 -> atenção) em sub-lotes
     * paralelos amplos, reusando `buf_moe_h` (`320 MiB`) para escores e `buf_moe_parcial_f32` (`120 MiB`) para índices
     * top-2048 (ambos inativos durante a atenção DSA, com `0 B` de VRAM adicional).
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
     *   `2048`. A política híbrida mantém o buffer de escores em `~24 MiB` (residente na MALL de `32 MiB`) em contextos
     *   `4k..32k` e preserva piso de `128` CTAs em `64k..262k` (até o teto de `320 MiB` de `buf_moe_h`), equilibrando os
     *   sub-lotes para eliminar cauda e reduzindo dispatches em `10..20×` com `δ = 0` literal.
     */
    template <bool ATENCAO_WMMA>
    void lancar_dsa_esparsa_lote(const EstadoVagaMistral5HIP& vaga, int di, const uint16_t* q, const uint16_t* idx_q,
                                 const uint16_t* idx_pesos, uint16_t* saida, uint32_t pos_base, uint32_t tokens,
                                 hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (tokens == 0u) return;
        arena_prefill_.garantir();
        auto& ar = arena_prefill_;
        float* scores_dsa = reinterpret_cast<float*>(ar.buf_moe_h);
        int32_t* topk_dsa = reinterpret_cast<int32_t*>(ar.buf_moe_parcial_f32);
        const uint32_t comp_fim = pos_base + tokens;
        const uint32_t cap_buf = std::max<uint32_t>(
            1u, static_cast<uint32_t>(ArenaPrefillMistral5HIP::DSA_LOTE_SCORES_CAP_FLOATS / comp_fim));
        const uint32_t alvo_mall = std::max<uint32_t>(
            ArenaPrefillMistral5HIP::DSA_LOTE_MIN_SATURACAO,
            ArenaPrefillMistral5HIP::DSA_LOTE_SCORES_MALL_FLOATS / comp_fim);
        const uint32_t sub_cap = std::min<uint32_t>(
            ArenaPrefillMistral5HIP::DSA_LOTE_MAX_M, std::min<uint32_t>(cap_buf, alvo_mall));
        const uint32_t n_sub = (tokens + sub_cap - 1u) / sub_cap;
        const uint32_t sub_passo = (tokens + n_sub - 1u) / n_sub;
        for (uint32_t t0 = 0u; t0 < tokens; ) {
            const uint32_t pos_sub = pos_base + t0;
            const uint32_t sub_m = std::min<uint32_t>(tokens - t0, sub_passo);
            const uint32_t comp_max = pos_sub + sub_m;
            if (comp_max > DSA_TOPK) {
                hipLaunchKernelGGL(dsa_indexador_pontuar_lote_m5,
                                   dim3((comp_max + IDX_POSICOES_GRUPO - 1u) / IDX_POSICOES_GRUPO,
                                        (sub_m + IDX_TOKENS_GRUPO - 1u) / IDX_TOKENS_GRUPO),
                                   dim3(256u), 0, st,
                                   idx_q + uint64_t(t0) * DSA_IDX_DIM_Q, idx_pesos + uint64_t(t0) * DSA_IDX_CABECAS,
                                   vaga.tabela_paginas, vaga.dsa_idx_k_fp8[di], vaga.dsa_idx_k_esc[di],
                                   scores_dsa, pos_sub, sub_m, comp_max);
                checar_lancamento_hip("dsa_indexador_pontuar_lote_m5");
                hipLaunchKernelGGL(mistral5_dsa_topk_selecionar_lote_m5, dim3(sub_m), dim3(256u), 0, st,
                                   scores_dsa, topk_dsa, pos_sub, sub_m, comp_max);
                checar_lancamento_hip("mistral5_dsa_topk_selecionar_lote_m5");
            }
            if constexpr (ATENCAO_WMMA) {
                hipLaunchKernelGGL(dsa_atender_mqa16_fp8_wmma_prefill_m5<false>, dim3(sub_m), dim3(64u), 0, st,
                                   q + uint64_t(t0) * DSA_DIM_Q, vaga.tabela_paginas, topk_dsa,
                                   vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di], vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di],
                                   saida + uint64_t(t0) * DSA_DIM_Q, pos_sub, sub_m);
                checar_lancamento_hip("dsa_atender_mqa16_fp8_wmma_prefill_m5");
            } else {
                lancar_atencao_dividida(vaga, di, q + uint64_t(t0) * DSA_DIM_Q, topk_dsa,
                                        saida + uint64_t(t0) * DSA_DIM_Q, pos_sub, sub_m, st);
            }
            t0 += sub_m;
        }
    }

    /**
     * Executa uma camada DSA Sparse-MQA `16:1` + Lightning Indexer.
     *
     * @param d pesos da camada DSA (tronco `0..7` ou `mtp.dsa`)
     * @param di índice do banco KV em `vaga.dsa_*` (`0..7` para tronco, `8` para MTP)
     * @param x_in [tokens, 3072] BF16 entrada já normalizada por `attention_norm`
     * @param vaga vaga cujos buffers de ativação o passo usa
     * @param saida [tokens, 3072] BF16 saída da projeção `wo`
     * @param partes linhas de cada vaga no passo, com a posição delas no KV
     * @param tokens quantidade M de tokens, somadas as partes
     * @param stream fluxo HIP
     * @param cx_wide_out conexão residual em que `wo` escreve, ou nullptr para gravar em `saida`
     * @param moe bloco MoE cujos `gate` e `down_proj` leem `vaga.x_moe_norm` e entram no mesmo lançamento, ou nullptr
     * @return void
     * @llmdoc A seleção é decidida por token, nunca pela rodada: comprimento `<= 2048` atende todas as
     *   posições e `> 2048` atende as `2048` escolhidas em lote. A atenção é a mesma divisão em
     *   grupos nos dois casos e em qualquer `M`, o que sustenta `δ = 0` entre `M=1` e verify `M=2..4`.
     */
    void executar_dsa_camada(const PesosCamadaDSAGPU& d, int di, const uint16_t* x_in, EstadoVagaMistral5HIP& vaga,
                             uint16_t* saida, std::span<const ParteDoPasso> partes, uint32_t tokens, hipStream_t stream,
                             const PesosConexaoWideGPU* cx_wide_out = nullptr, const PesosBlocoMoEGPU* moe = nullptr) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;

        // Lightning Indexer exige `q_input_norm` (LayerNorm com bias, eps = 1e-6) antes de `idx_wq_b`.
        hipLaunchKernelGGL(mistral5_layernorm_vetor_m16, dim3(tokens), dim3(256u), 0, stream,
                           x_in, d.idx_q_input_norm_w, d.idx_q_input_norm_b, vaga.x_idx_q_norm,
                           tokens, OCULTO, DSA_IDX_NORM_EPS);
        checar_lancamento_hip("mistral5_layernorm_vetor_m16");
        const ItemDensaConjunta q = {d.wq, x_in, vaga.buf_q, nullptr}, k = {d.wk, x_in, vaga.buf_k, nullptr},
                                v = {d.wv, x_in, vaga.buf_v, nullptr}, iq = {d.idx_wq_b, vaga.x_idx_q_norm, vaga.buf_idx_q, nullptr},
                                ik = {d.idx_wk, x_in, vaga.buf_idx_k, nullptr}, iw = {d.idx_weights_proj, x_in, vaga.buf_idx_w, nullptr};
        if (moe != nullptr) {
            lancar_densas_conjuntas({q, k, v, iq, ik, iw, {moe->gate, vaga.x_moe_norm, nullptr, vaga.buf_router_logits},
                                     {moe->down_proj, vaga.x_moe_norm, vaga.buf_latente_in, nullptr}}, tokens, stream);
        } else {
            lancar_densas_conjuntas({q, k, v, iq, ik, iw}, tokens, stream);
        }

        for (const ParteDoPasso& p : partes) {
            const EstadoVagaMistral5HIP& kv = *p.vaga;
            const uint64_t l = p.linha;
            hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(p.tokens), dim3(256u), 0, stream,
                               vaga.buf_k + l * DSA_DIM_KV, vaga.buf_v + l * DSA_DIM_KV, vaga.buf_idx_k + l * DSA_IDX_DIM,
                               d.idx_k_norm_w, d.idx_k_norm_b, kv.tabela_paginas, kv.dsa_k_fp8[di], kv.dsa_k_esc[di],
                               kv.dsa_v_fp8[di], kv.dsa_v_esc[di], kv.dsa_idx_k_fp8[di],
                               kv.dsa_idx_k_esc[di], p.posicao, p.tokens);
            checar_lancamento_hip("dsa_preparar_fp8_m16");

            // Tokens com comprimento (`posicao + t + 1`) até 2048 ficam no caminho denso; os demais vão em lote.
            const uint32_t densos = (p.posicao < DSA_TOPK) ? std::min<uint32_t>(p.tokens, DSA_TOPK - p.posicao) : 0u;
            if (densos > 0u) {
                lancar_atencao_dividida(kv, di, vaga.buf_q + l * DSA_DIM_Q, nullptr, vaga.buf_ffn_inter + l * DSA_DIM_Q, p.posicao,
                                        densos, stream);
            }
            if (densos < p.tokens) {
                const uint64_t e = l + densos;
                lancar_dsa_esparsa_lote<false>(kv, di, vaga.buf_q + e * DSA_DIM_Q, vaga.buf_idx_q + e * DSA_IDX_DIM_Q,
                                               vaga.buf_idx_w + e * DSA_IDX_CABECAS, vaga.buf_ffn_inter + e * DSA_DIM_Q,
                                               p.posicao + densos, p.tokens - densos, stream);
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
     * @param x_shared [tokens, 3072] BF16 entrada normalizada do ramo compartilhado (usado apenas se `wide_tronco=false`)
     * @param vaga estado/buffers scratch da vaga
     * @param saida [tokens, 3072] BF16 saída intermediária/final `routed + shared`
     * @param tokens quantidade M de tokens
     * @param stream fluxo HIP
     * @param wide_tronco quando true, funde `wide_pre+ffn_norm` em `shared_w1` e `wide_pos` em `shared_w2` sobre `vaga.wide_buf`
     * @param roteado verdadeiro quando o roteador já saiu junto com a recorrência GDP
     * @return void
     * @llmdoc `gate` e `down_proj` já foram lançados junto com as projeções do mixer: aqui só se leem `buf_router_logits` e
     *   `buf_latente_in`.
     */
    void executar_moe_latente(const PesosBlocoMoEGPU& bloco, const uint16_t* x_shared,
                              EstadoVagaMistral5HIP& vaga, uint16_t* saida, uint32_t tokens,
                              hipStream_t stream, bool wide_tronco = false, bool roteado = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;

        if (!roteado) {
            hipLaunchKernelGGL(moe_roteador_sigmoid_bias_m16, dim3(tokens), dim3(32u), 0, stream,
                               vaga.buf_router_logits, bloco.router_biases, vaga.buf_expert_ids,
                               vaga.buf_expert_pesos, tokens, MOE_ESCALA_ROTEADO);
            checar_lancamento_hip("moe_roteador_sigmoid_bias_m16");
        }

        const auto grade = dim3(MOE_INTERMEDIARIO / 32u, tokens * uint32_t(TOPK));
        if (dedup_moe_m4_ && tokens >= 2u && tokens <= 4u) {
            hipLaunchKernelGGL(moe_latente_w1_m5<4>, grade, dim3(256u), 0, stream, vaga.buf_latente_in, bloco.w1_dados,
                               bloco.w1_escalas, vaga.buf_expert_ids, vaga.buf_moe_h, tokens);
        } else {
            hipLaunchKernelGGL(moe_latente_w1_m5<1>, grade, dim3(256u), 0, stream, vaga.buf_latente_in, bloco.w1_dados,
                               bloco.w1_escalas, vaga.buf_expert_ids, vaga.buf_moe_h, tokens);
        }
        checar_lancamento_hip("moe_latente_w1_m5");
        hipLaunchKernelGGL(moe_latente_w2_esparso_m5, dim3(MOE_W2_PARTES, TOPK, tokens), dim3(256u), 0, stream,
                           vaga.buf_moe_h, bloco.w2_dados, bloco.w2_escalas, vaga.buf_expert_ids, vaga.buf_moe_parcial_f32, tokens);
        checar_lancamento_hip("moe_latente_w2_esparso_m5");

        hipLaunchKernelGGL(moe_latente_reduzir_norma_m5<MOE_W2_PARTES>, dim3(tokens), dim3(192u), 0, stream,
                           vaga.buf_moe_parcial_f32, vaga.buf_expert_pesos, bloco.routed_norm, vaga.buf_latente_norm, tokens, NORM_EPS);
        checar_lancamento_hip("moe_latente_reduzir_norma_m5(routed)");

        const MatrizDensaGPU& w1 = bloco.shared_w1;
        const MatrizDensaGPU& up = bloco.up_proj;
        const bool w1_com_up = wide_tronco && w1.formato == FormatoMatrizDensa::MXFP4Bloco32 && w1.linhas > 1024u &&
                               w1.colunas == uint32_t(OCULTO) && up.formato == FormatoMatrizDensa::INT8PorCanal &&
                               up.linhas > 1024u && up.colunas <= 1024u;
        if (w1_com_up) {
            const ProjecaoGemvM5 p_w1 = {vaga.wide_buf, w1.dados, w1.escalas_e8m0, vaga.buf_ffn_inter, w1.linhas, w1.colunas};
            const ProjecaoGemvM5 p_up = {vaga.buf_latente_norm, up.dados, up.escalas_f32, saida, up.linhas, up.colunas};
            const uint32_t blocos = (w1.linhas + 31u) / 32u + (up.linhas + 31u) / 32u;
            if (tokens == 1u) {
                hipLaunchKernelGGL(mistral5_gemv_w1_e_up_m5<1>, dim3(blocos, 1u), dim3(256u), 0, stream,
                                   p_w1, bloco.conexao_ffn.read_logit, bloco.ffn_norm, p_up, 1u);
            } else {
                hipLaunchKernelGGL(mistral5_gemv_w1_e_up_m5<4>, dim3(blocos, (tokens + 3u) / 4u), dim3(256u), 0, stream,
                                   p_w1, bloco.conexao_ffn.read_logit, bloco.ffn_norm, p_up, tokens);
            }
            checar_lancamento_hip("mistral5_gemv_w1_e_up_m5");
        } else {
            lancar_densa(up, vaga.buf_latente_norm, saida, nullptr, tokens, 0u, stream);
        }

        if (wide_tronco) {
            if (!w1_com_up) {
                lancar_densa_fusao<1, 2>(w1, vaga.wide_buf, vaga.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                         bloco.conexao_ffn.read_logit, bloco.ffn_norm);
            }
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
     * convolução do GDP dentro da recorrência, `sqReLU` epílogo e `wide_ler_duplo_rmsnorm`).
     *
     * @param idx_bloco índice físico `0..43`
     * @param vaga vaga cujos buffers de ativação o passo usa
     * @param partes linhas de cada vaga no passo
     * @param tokens quantidade M de tokens no passo, somadas as partes
     * @param gravar_snaps verdadeiro no verify MTP: uma versão do estado GDP por token; falso, só a do último
     * @param stream fluxo HIP
     * @return void
     */
    void executar_bloco_fisico(int idx_bloco, EstadoVagaMistral5HIP& vaga, std::span<const ParteDoPasso> partes, uint32_t tokens,
                               bool gravar_snaps, hipStream_t stream) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const auto& desc = BLOCOS_FISICOS[idx_bloco];

        const bool tem_moe = (desc.indice_moe >= 0);

        if (desc.indice_gdp >= 0) {
            const auto& g = pesos_.gdp[desc.indice_gdp];
            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(tokens), dim3(256u), 0, stream,
                                   vaga.wide_buf, bm.shortcut_read_logit, bm.shortcut_pre_norm, vaga.x_moe_norm,
                                   g.conexao.read_logit, g.attn_norm, vaga.x_norm, tokens, NORM_EPS);
                checar_lancamento_hip("wide_residual_ler_duplo_rmsnorm_m16(gdp_moe)");
                lancar_densas_conjuntas({{g.w_in_proj, vaga.x_norm, vaga.buf_gdp_in, nullptr},
                                         {g.w_beta_decay, vaga.x_norm, vaga.buf_gdp_bd, nullptr},
                                         {bm.gate, vaga.x_moe_norm, nullptr, vaga.buf_router_logits},
                                         {bm.down_proj, vaga.x_moe_norm, vaga.buf_latente_in, nullptr}}, tokens, stream);
            } else {
                lancar_entrada_gdp(g, vaga, tokens, stream);
            }

            GrupoGdpM5 grupo{};
            for (const ParteDoPasso& p : partes) {
                // Estado final `p.tokens` versões à frente com um estado por token, ou na versão seguinte com um só.
                const EstadoVagaMistral5HIP& dona = *p.vaga;
                const bool guardar = gravar_snaps && p.tokens > 1u;
                const uint32_t passos_anel = guardar ? p.tokens : 1u;
                const uint64_t fim = (dona.versao_gdp + passos_anel) % EstadoVagaMistral5HIP::VERSOES_GDP;
                float* anel_s = dona.gdp_s_versoes + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA;
                float* anel_conv = dona.gdp_conv_versoes + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA;
                grupo.g[grupo.vagas++] = {vaga.buf_gdp_in + uint64_t(p.linha) * g.w_in_proj.linhas, g.qkv_conv1d,
                                          dona.gdp_conv_q[desc.indice_gdp], anel_conv + fim * EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL,
                                          vaga.buf_gdp_bd + uint64_t(p.linha) * g.w_beta_decay.linhas, g.a_log, g.dt_bias, g.o_norm,
                                          dona.gdp_estado_s[desc.indice_gdp], anel_s + fim * EstadoVagaMistral5HIP::FLOATS_S_TOTAL,
                                          vaga.buf_o_gdp + uint64_t(p.linha) * GDP_DIM_SAIDA, p.tokens, NORM_EPS,
                                          guardar ? anel_s : nullptr, EstadoVagaMistral5HIP::FLOATS_S_TOTAL,
                                          guardar ? anel_conv : nullptr, EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL,
                                          0u, passos_anel - 1u, dona.versao_gdp + 1u};
            }
            // O roteador só depende do `gate`, já lançado: divide a grade com a recorrência.
            const float* biases = tem_moe ? pesos_.moe[desc.indice_moe].router_biases : nullptr;
            const uint32_t blocos = uint32_t(GDP_CABECAS_V) * grupo.vagas + (tem_moe ? tokens : 0u);
            if (grupo.vagas > 1u) {
                hipLaunchKernelGGL(gdp_vagas_m5, dim3(blocos), dim3(256u), 0, stream, grupo, vaga.buf_router_logits, biases,
                                   vaga.buf_expert_ids, vaga.buf_expert_pesos, MOE_ESCALA_ROTEADO);
                checar_lancamento_hip("gdp_vagas_m5");
            } else if (tem_moe) {
                hipLaunchKernelGGL(gdp_com_roteador_m5, dim3(blocos), dim3(256u), 0, stream, grupo.g[0], vaga.buf_router_logits, biases,
                                   vaga.buf_expert_ids, vaga.buf_expert_pesos, MOE_ESCALA_ROTEADO);
                checar_lancamento_hip("gdp_com_roteador_m5");
            } else {
                const ArgsGdpM5& u = grupo.g[0];
                hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(blocos), dim3(256u), 0, stream,
                                   u.entrada_in, u.peso_conv, u.estado_conv, u.estado_conv_saida, u.beta_decay_bruto, u.a_log, u.dt_bias,
                                   u.o_norm_peso, u.estado_s, u.estado_s_saida, u.saida_o, u.tokens, 1.0f, u.eps_norm, u.snap_s,
                                   u.stride_snap_s, u.snap_conv, u.stride_snap_conv, u.snap_ini, u.snap_qtd, u.snap_desl);
                checar_lancamento_hip("gdp_recorrencia_h3_m16");
            }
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
                                partes, tokens, stream, &d.conexao,
                                tem_moe ? &pesos_.moe[desc.indice_moe] : nullptr);
        } else if (desc.indice_densa >= 0) {
            const auto& f = pesos_.densa[desc.indice_densa];
            lancar_densa_fusao<1, 2>(f.w1, vaga.wide_buf, vaga.buf_ffn_inter, nullptr, tokens, 0u, stream,
                                     f.conexao.read_logit, f.ffn_norm);
            lancar_densa_fusao<0, 1>(f.w2, vaga.buf_ffn_inter, nullptr, nullptr, tokens, 0u, stream,
                                     nullptr, nullptr, vaga.wide_buf, f.conexao.write_logit, f.conexao.retention_logit);
        }

        if (tem_moe) {
            const auto& bm = pesos_.moe[desc.indice_moe];
            executar_moe_latente(bm, nullptr, vaga, vaga.y_moe, tokens, stream, true, desc.indice_gdp >= 0);
        }
    }

    /**
     * Grava no KV do MTP (`IDX_DSA_MTP`) os pares `(emb, h)` que cada vaga confirmou e guarda o estado final do último token dela.
     *
     * @param tela vaga cujos buffers o passo usou: `buf_tokens_in` e `buf_readout_passo` têm as linhas de todas
     * @param fins fim do passo de cada vaga
     * @param stream fluxo HIP
     * @param tem_visao_passo verdadeiro quando `buf_visao_idx` aponta embeddings de imagem
     * @return void
     * @llmdoc Sem MTP, ninguém lê esse banco e só o estado final é copiado.
     */
    void encerrar_passo(EstadoVagaMistral5HIP& tela, std::span<const FimDoPasso> fins, hipStream_t stream, bool tem_visao_passo = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        constexpr int IDX_DSA_MTP = CAMADAS_DSA;
        uint32_t total = 0u;
        for (const FimDoPasso& f : fins) {
            if (f.pares == 0u || !usar_mtp_) continue;
            hipLaunchKernelGGL(mistral5_preparar_cat_mtp_m16, dim3(f.pares), dim3(256u), 0, stream,
                               f.vaga->buf_oculto_ultimo, tela.buf_readout_passo + uint64_t(f.linha) * OCULTO, pesos_.tok_embeddings,
                               tela.buf_tokens_in + f.linha, pesos_.mtp.norm_oculto, pesos_.mtp.norm_embed,
                               tela.buf_mtp_cat + uint64_t(total) * (2u * OCULTO), f.pares, f.tinha_anterior ? 1u : 0u, NORM_EPS,
                               tem_visao_passo ? tela.buf_visao_emb : nullptr, tem_visao_passo ? tela.buf_visao_idx : nullptr);
            checar_lancamento_hip("mistral5_preparar_cat_mtp_m16");
            total += f.pares;
        }
        if (total > 0u) {
            lancar_densa(pesos_.mtp.linear_fusao, tela.buf_mtp_cat, tela.buf_mtp_h0, nullptr, total, 0u, stream);
            hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(total), dim3(256u), 0, stream,
                               tela.buf_mtp_h0, pesos_.mtp.dsa.attn_norm, tela.x_norm, total, OCULTO, NORM_EPS);
            checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_kv_fill)");
            lancar_densas_conjuntas({{pesos_.mtp.dsa.wk, tela.x_norm, tela.buf_k, nullptr},
                                     {pesos_.mtp.dsa.wv, tela.x_norm, tela.buf_v, nullptr},
                                     {pesos_.mtp.dsa.idx_wk, tela.x_norm, tela.buf_idx_k, nullptr}}, total, stream);
            uint64_t l = 0u;
            for (const FimDoPasso& f : fins) {
                if (f.pares == 0u) continue;
                const EstadoVagaMistral5HIP& kv = *f.vaga;
                hipLaunchKernelGGL(dsa_preparar_fp8_m16, dim3(f.pares), dim3(256u), 0, stream,
                                   tela.buf_k + l * DSA_DIM_KV, tela.buf_v + l * DSA_DIM_KV, tela.buf_idx_k + l * DSA_IDX_DIM,
                                   pesos_.mtp.dsa.idx_k_norm_w, pesos_.mtp.dsa.idx_k_norm_b, kv.tabela_paginas,
                                   kv.dsa_k_fp8[IDX_DSA_MTP], kv.dsa_k_esc[IDX_DSA_MTP],
                                   kv.dsa_v_fp8[IDX_DSA_MTP], kv.dsa_v_esc[IDX_DSA_MTP],
                                   kv.dsa_idx_k_fp8[IDX_DSA_MTP], kv.dsa_idx_k_esc[IDX_DSA_MTP], f.posicao, f.pares);
                checar_lancamento_hip("dsa_preparar_fp8_m16(mtp_kv_fill)");
                l += f.pares;
            }
        }
        for (const FimDoPasso& f : fins) {
            if (hipMemcpyAsync(f.vaga->buf_oculto_ultimo, tela.buf_readout_passo + uint64_t(f.linha + f.aceitos - 1u) * OCULTO,
                               size_t(OCULTO) * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP: D2D of buf_oculto_ultimo failed");
            }
        }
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
     * @param forcar_greedy verdadeiro para manter sempre `argmax` + triagem (ex.: draft MTP)
     * @return void
     */
    void lancar_lm_head(const uint16_t* x, EstadoVagaMistral5HIP& vaga, uint32_t n_logits, hipStream_t st,
                        bool forcar_greedy = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const bool estocastico = !forcar_greedy && vaga.amostragem.ativa();
        if (!estocastico && lm_plano_ != nullptr && lm_par_ != nullptr) {
            const float* esc = cabeca_int8() ? pesos_.output_lm_head_int8.escalas_f32 : lm_escala_;
            auto refinar = [&]<int TM>() {
                auto lancar = [&]<bool BF16>(const void* pesos, const void* x_refino) {
                    hipLaunchKernelGGL((mistral5_cabeca_refino_m16<TM, BF16>), dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                       pesos, esc, x_refino, n_logits, vaga.buf_lm_sup, vaga.buf_lm_melhor,
                                       vaga.buf_lm_nfin, vaga.buf_lm_parcial, vaga.buf_lm_ticket, vaga.buf_token_out);
                };
                if (cabeca_int8()) lancar.template operator()<false>(pesos_.output_lm_head_int8.dados, vaga.buf_lm_xf16);
                else lancar.template operator()<true>(pesos_.output_lm_head, x);
                checar_lancamento_hip("mistral5_cabeca_refino_m16");
            };
            if (n_logits == 1u) {
                hipLaunchKernelGGL(mistral5_cabeca_triagem_m16<1>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   lm_plano_, lm_par_, esc, lm_colunas_, x, 1u, forcar_greedy ? M5_CABECA_Z_RASCUNHO : M5_CABECA_Z_PADRAO,
                                   vaga.buf_lm_sup, vaga.buf_lm_melhor, vaga.buf_lm_nfin, vaga.buf_lm_xf16);
                checar_lancamento_hip("mistral5_cabeca_triagem_m16<1>");
                refinar.template operator()<1>();
            } else {
                hipLaunchKernelGGL(mistral5_cabeca_triagem_m16<4>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   lm_plano_, lm_par_, esc, lm_colunas_, x, n_logits, M5_CABECA_Z_PADRAO,
                                   vaga.buf_lm_sup, vaga.buf_lm_melhor, vaga.buf_lm_nfin, vaga.buf_lm_xf16);
                checar_lancamento_hip("mistral5_cabeca_triagem_m16<4>");
                refinar.template operator()<4>();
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
            uint32_t* lista = reinterpret_cast<uint32_t*>(vaga.buf_lm_sup);  // livre: a triagem não roda com temperatura
            hipLaunchKernelGGL(amostra_maior_m5, dim3(AMOSTRA_BLOCOS, n_logits), dim3(256u), 0, st,
                               vaga.buf_logits_vocab, vaga.buf_amostra);
            checar_lancamento_hip("amostra_maior_m5");
            hipLaunchKernelGGL(amostra_candidatos_m5, dim3(AMOSTRA_BLOCOS, n_logits), dim3(256u), 0, st,
                               vaga.buf_logits_vocab, n_logits, vaga.buf_tokens_in, vaga.d_param_amostragem, vaga.buf_amostra, lista);
            checar_lancamento_hip("amostra_candidatos_m5");
            hipLaunchKernelGGL(amostra_escolher_m5, dim3(n_logits), dim3(256u), 0, st,
                               vaga.buf_logits_vocab, n_logits, vaga.buf_tokens_in, vaga.d_param_amostragem, vaga.buf_amostra, lista,
                               vaga.buf_token_out);
            checar_lancamento_hip("amostra_escolher_m5");
        } else {
            hipLaunchKernelGGL(mistral5_argmax_vocab_m16, dim3(n_logits), dim3(256u), 0, st,
                               vaga.buf_logits_vocab, vaga.buf_token_out, n_logits);
            checar_lancamento_hip("mistral5_argmax_vocab_m16");
        }
    }

    /**
     * Enfileira o tronco (embedding -> 44 blocos -> readout final) sobre `stream`, a partir de `vaga.buf_tokens_in`.
     *
     * @param vaga vaga cujos buffers de ativação o passo usa; o resultado fica em `buf_readout_passo` dela
     * @param partes linhas de cada vaga no passo
     * @param n_tokens quantidade de tokens (`1..max_tokens_passo`), somadas as partes
     * @param gravar_snaps verdadeiro para gravar uma versão do estado GDP por token; falso, só a do último
     * @param stream fluxo HIP
     * @param tem_visao_passo verdadeiro quando `buf_visao_idx` aponta embeddings de imagem
     * @return void
     */
    void enfileirar_tronco(EstadoVagaMistral5HIP& vaga, std::span<const ParteDoPasso> partes, uint32_t n_tokens, bool gravar_snaps,
                           hipStream_t stream, bool tem_visao_passo = false) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        const uint16_t* emb_v = tem_visao_passo ? vaga.buf_visao_emb : nullptr;
        const int32_t* idx_v = tem_visao_passo ? vaga.buf_visao_idx : nullptr;
        hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, stream,
                           pesos_.tok_embeddings, vaga.buf_tokens_in, vaga.wide_buf, n_tokens, emb_v, idx_v);
        checar_lancamento_hip("mistral5_embedding_wide_init_m16");

        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            executar_bloco_fisico(b, vaga, partes, n_tokens, gravar_snaps, stream);
        }

        hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, stream,
                           vaga.wide_buf, pesos_.wide_readout_logit, pesos_.norm_final, vaga.buf_readout_passo,
                           n_tokens, NORM_EPS);
        checar_lancamento_hip("wide_residual_ler_rmsnorm_m16(final)");
    }

    /**
     * Enfileira o tronco e a cabeça (`lm_head` -> `argmax` ou amostragem) de uma vaga só.
     *
     * @param vaga estado da vaga
     * @param n_tokens quantidade de tokens (`1..max_tokens_passo`)
     * @param n_logits quantidade de posições a projetar na `lm_head` (`1` para último token ou `n_tokens` para verify `M<=4`)
     * @param gravar_snaps verdadeiro para gravar uma versão do estado GDP por token; falso, só a do último
     * @param stream fluxo HIP
     * @param tem_visao_passo verdadeiro quando `buf_visao_idx` aponta embeddings de imagem
     * @return void
     */
    void enfileirar_tronco_e_cabeca(EstadoVagaMistral5HIP& vaga, uint32_t n_tokens, uint32_t n_logits,
                                    bool gravar_snaps, hipStream_t stream,
                                    bool tem_visao_passo = false) const {
        const ParteDoPasso parte = {&vaga, 0u, n_tokens, vaga.posicao_atual};
        enfileirar_tronco(vaga, {&parte, 1u}, n_tokens, gravar_snaps, stream, tem_visao_passo);
        const uint16_t* x_lm = (n_logits == 1u)
            ? (vaga.buf_readout_passo + uint64_t(n_tokens - 1u) * dimensoes_mistral5::OCULTO)
            : vaga.buf_readout_passo;
        lancar_lm_head(x_lm, vaga, n_logits, stream);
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

        const ParteDoPasso parte = {&vaga, 0u, n_tokens, vaga.posicao_atual};
        float ms_emb = medir("perfil_emb", [&] {
            hipLaunchKernelGGL(mistral5_embedding_wide_init_m16, dim3(12u, n_tokens), dim3(256u), 0, st,
                               pesos_.tok_embeddings, vaga.buf_tokens_in, vaga.wide_buf, n_tokens);
        });
        float ms_gdp = 0.0f, ms_dsa = 0.0f, ms_densa = 0.0f, ms_moe = 0.0f, ms_wide = 0.0f;
        float ms_moe_rot = 0.0f, ms_moe_down = 0.0f, ms_moe_w1 = 0.0f, ms_moe_w2 = 0.0f, ms_moe_up = 0.0f, ms_moe_sh = 0.0f;
        float ms_gdp_in = 0.0f, ms_gdp_rec = 0.0f, ms_gdp_wo = 0.0f;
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
                    hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), 0, st,
                                       vaga.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp],
                                       vaga.gdp_conv_versoes + uint64_t((vaga.versao_gdp + 1u) % EstadoVagaMistral5HIP::VERSOES_GDP) *
                                           EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA,
                                       vaga.buf_gdp_bd, g.a_log, g.dt_bias, g.o_norm, vaga.gdp_estado_s[desc.indice_gdp],
                                       vaga.gdp_s_versoes + uint64_t((vaga.versao_gdp + 1u) % EstadoVagaMistral5HIP::VERSOES_GDP) *
                                           EstadoVagaMistral5HIP::FLOATS_S_TOTAL + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA,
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
                                        {&parte, 1u}, n_tokens, st, &d.conexao);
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
                    hipLaunchKernelGGL(moe_latente_w1_m5<1>, dim3(MOE_INTERMEDIARIO / 32u, n_tokens * uint32_t(TOPK)), dim3(256u), 0, st,
                                       vaga.buf_latente_in, bm.w1_dados, bm.w1_escalas, vaga.buf_expert_ids,
                                       vaga.buf_moe_h, n_tokens);
                });
                const float t_w2 = medir("perfil_moe_w2", [&] {
                    hipLaunchKernelGGL(moe_latente_w2_esparso_m5, dim3(MOE_W2_PARTES, TOPK, n_tokens), dim3(256u), 0, st,
                                       vaga.buf_moe_h, bm.w2_dados, bm.w2_escalas, vaga.buf_expert_ids,
                                       vaga.buf_moe_parcial_f32, n_tokens);
                    checar_lancamento_hip("perfil_moe_w2");
                });
                const float t_up = medir("perfil_moe_up", [&] {
                    hipLaunchKernelGGL(moe_latente_reduzir_norma_m5<MOE_W2_PARTES>, dim3(n_tokens), dim3(192u), 0, st,
                                       vaga.buf_moe_parcial_f32, vaga.buf_expert_pesos, bm.routed_norm, vaga.buf_latente_norm, n_tokens, NORM_EPS);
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
        if (!vaga.amostragem.ativa() && lm_plano_ != nullptr && lm_par_ != nullptr && pesos_.output_lm_head_int8.pronta()) {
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
                hipLaunchKernelGGL(mistral5_cabeca_triagem_m16<1>, dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   lm_plano_, lm_par_, esc, lm_colunas_, ult_readout, 1u, M5_CABECA_Z_PADRAO,
                                   vaga.buf_lm_sup, vaga.buf_lm_melhor, vaga.buf_lm_nfin, vaga.buf_lm_xf16);
            });
            ms_lm_ref = medir("perfil_lm_refino", [&] {
                hipLaunchKernelGGL((mistral5_cabeca_refino_m16<1, false>), dim3(M5_CABECA_BLOCOS), dim3(256u), 0, st,
                                   w_i8, esc, vaga.buf_lm_xf16, 1u, vaga.buf_lm_sup, vaga.buf_lm_melhor,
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
     * Despacha projeção linear densa em WMMA `16×16×16` para blocos de prefill (`M >= 16`), com o tamanho do grupo escolhido
     * pela quantidade deles.
     *
     * @param m matriz residente (`INT8PorCanal`, `colunas` múltiplo de 32, ou `MXFP4Bloco32`, múltiplo de 64)
     * @param x entrada `[tokens, passo_x]` BF16, com `m.colunas` usadas em cada linha
     * @param y_bf16 saída BF16 (ou nullptr se `y_f32 != nullptr`)
     * @param y_f32 saída FP32 (ou nullptr se `y_bf16 != nullptr`)
     * @param tokens quantidade M de tokens (`1..4096`)
     * @param somar 1 para acumular, 0 para sobrescrever
     * @param sqrelu 1 para aplicar `sqReLU` clamp `16.0` no epílogo
     * @param stream fluxo HIP
     * @param passo_x BF16 entre linhas de `x` (`0` = linhas seguidas)
     * @param passo_y elementos entre linhas da saída (`0` = linhas seguidas)
     * @return void
     */
    static void lancar_densa_wmma(const MatrizDensaGPU& m, const uint16_t* x, uint16_t* y_bf16, float* y_f32,
                                  uint32_t tokens, uint32_t somar, uint32_t sqrelu, hipStream_t stream, uint32_t passo_x = 0u,
                                  uint32_t passo_y = 0u) {
        using namespace megakernel::mistral5;
        const uint32_t px = (passo_x != 0u) ? passo_x : m.colunas;
        const uint32_t py = (passo_y != 0u) ? passo_y : m.linhas;
        const uint32_t faixas_m = (tokens + GEMM_MT - 1u) / GEMM_MT;
        constexpr uint32_t WGPS = 20u;  // da gfx1151
        // Turnos por WGP até o último grupo acabar. O largo divide melhor cada leitura (o estreito custa ~15% a mais por linha), mas
        // com poucos grupos o último turno dele fica quase vazio.
        auto turnos = [](uint32_t grupos) { return (grupos + WGPS - 1u) / WGPS; };
        const uint32_t largos = faixas_m * ((m.linhas + 255u) / 256u);
        const bool estreito = turnos(2u * largos) * 23u < turnos(largos) * 40u;
        if (m.formato == FormatoMatrizDensa::MXFP4Bloco32 && y_bf16 != nullptr) {
            if (m.colunas % 64u != 0u) throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: MXFP4 columns must be a multiple of 64");
            auto lancar = [&]<uint32_t NT, SaidaGemmM5 SAIDA>() {
                hipLaunchKernelGGL((mistral5_gemm_mxfp4_wmma_m5<NT, SAIDA>), dim3(faixas_m, (m.linhas + NT - 1u) / NT), dim3(NT), 0, stream,
                                   x, m.dados, m.escalas_e8m0, y_bf16, tokens, m.linhas, m.colunas, px, py);
            };
            auto escolher = [&]<SaidaGemmM5 SAIDA>() {
                if (estreito) lancar.template operator()<128u, SAIDA>();
                else lancar.template operator()<256u, SAIDA>();
            };
            if (sqrelu) escolher.template operator()<SaidaGemmM5::SQRELU>();
            else if (somar) escolher.template operator()<SaidaGemmM5::SOMAR>();
            else escolher.template operator()<SaidaGemmM5::GRAVAR>();
            checar_lancamento_hip("mistral5_gemm_mxfp4_wmma_m5");
        } else if (m.formato == FormatoMatrizDensa::INT8PorCanal) {
            auto lancar = [&]<int F, uint32_t NT, SaidaGemmM5 SAIDA>(TipoSaidaGemmM5<SAIDA>* y) {
                constexpr uint32_t MT = 32u * uint32_t(F);
                hipLaunchKernelGGL((mistral5_gemm_int8_wmma_m5<F, NT, SAIDA>), dim3((tokens + MT - 1u) / MT, (m.linhas + NT - 1u) / NT),
                                   dim3(threads_gemm_int8_m5(F, NT)), 0, stream, x, reinterpret_cast<const int8_t*>(m.dados),
                                   m.escalas_f32, y, tokens, m.linhas, m.colunas, px, py);
            };
            auto escolher = [&]<SaidaGemmM5 SAIDA>(TipoSaidaGemmM5<SAIDA>* y) {
                if (estreito) lancar.template operator()<4, 128u, SAIDA>(y);
                else lancar.template operator()<4, 256u, SAIDA>(y);
            };
            const bool larga = m.linhas > 256u;
            if (sqrelu && larga && y_bf16) escolher.template operator()<SaidaGemmM5::SQRELU>(y_bf16);
            else if (somar && larga && y_bf16) escolher.template operator()<SaidaGemmM5::SOMAR>(y_bf16);
            else if (sqrelu || somar) throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: unsupported INT8 output");
            else if (y_f32 && larga) escolher.template operator()<SaidaGemmM5::GRAVAR_F32>(y_f32);
            else if (y_f32) lancar.template operator()<2, 128u, SaidaGemmM5::GRAVAR_F32>(y_f32);
            else if (larga) escolher.template operator()<SaidaGemmM5::GRAVAR>(y_bf16);
            else lancar.template operator()<2, 128u, SaidaGemmM5::GRAVAR>(y_bf16);
            checar_lancamento_hip("mistral5_gemm_int8_wmma_m5");
        } else {
            throw std::runtime_error("ExecutorMistral5HIP::lancar_densa_wmma: invalid matrix format");
        }
    }

    /**
     * Executa um macro-bloco de prefill (`16..4096` tokens) via GEMM WMMA `128×256×64`, Latent MoE agrupado por expert
     * e atenção MQA `16:1` WMMA FP8, pulando `lm_head` em blocos intermediários (`calcular_logits = false`).
     *
     * @param vaga estado da vaga (avança `posicao_atual` e `mtp_kv_posicao` somente se concluir sem erro)
     * @param tokens_ids_host arranjo host `[n_tokens]` de IDs Tekken v15
     * @param n_tokens quantidade de tokens no bloco (`1..M_MAX`)
     * @param calcular_logits verdadeiro apenas no último bloco do prompt (retorna argmax; senão retorna `-1` omitido)
     * @param stream fluxo HIP (quando nullptr, usa `vaga.stream_exec`)
     * @param visao_idx_host opcional `[n_tokens]` índices em `vaga.buf_visao_emb` (`-1` para texto)
     * @param guarda estado recorrente a gravar no meio ou no fim do bloco (o prefixo não corta o bloco)
     * @return int32_t próximo token se `calcular_logits=true`, ou `-1` se intermediário
     */
    int32_t executar_prefill_bloco(EstadoVagaMistral5HIP& vaga, const int32_t* tokens_ids_host,
                                   uint32_t n_tokens, bool calcular_logits,
                                   hipStream_t stream = nullptr,
                                   const int32_t* visao_idx_host = nullptr,
                                   const GuardaPrefixoBloco& guarda = {}) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: slot contaminated");
        }
        if (guarda.tokens > n_tokens || (guarda.tokens > 0u && (!guarda.gdp_s || !guarda.gdp_conv || !guarda.oculto))) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: invalid prefix snapshot request");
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

        descartar_passo_adiantado(vaga, true);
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

        // A saída de cada sub-bloco só entra nos streams residuais na leitura seguinte, num kernel só. Até lá, `delta` não
        // pode ser regravado. Devolve os BF16 entre linhas da saída: `passo`, ou linhas seguidas na primeira leitura do bloco.
        struct EscritaResidual {
            const uint16_t* delta;
            const uint16_t* write_logit;
            const uint16_t* retention_logit;
        };
        EscritaResidual pendente = {nullptr, nullptr, nullptr};
        auto ler_residual = [&](uint32_t passo, const uint16_t* read_a, const uint16_t* norma_a, uint16_t* saida_a,
                                const uint16_t* read_b = nullptr, const uint16_t* norma_b = nullptr,
                                uint16_t* saida_b = nullptr) -> uint32_t {
            if (pendente.delta == nullptr) passo = uint32_t(OCULTO);  // só o kernel que também escreve aceita folga
            if (pendente.delta != nullptr) {
                if (read_b != nullptr) {
                    hipLaunchKernelGGL((wide_residual_escrever_ler_m5<true>), dim3(n_tokens), dim3(256u), 0, st,
                                       ar.wide_buf, pendente.delta, pendente.write_logit, pendente.retention_logit,
                                       read_a, norma_a, saida_a, read_b, norma_b, saida_b, passo,
                                       n_tokens, WIDE_RESIDUAL_MAX_FORGET, NORM_EPS);
                } else {
                    hipLaunchKernelGGL((wide_residual_escrever_ler_m5<false>), dim3(n_tokens), dim3(256u), 0, st,
                                       ar.wide_buf, pendente.delta, pendente.write_logit, pendente.retention_logit,
                                       read_a, norma_a, saida_a, read_b, norma_b, saida_b, passo,
                                       n_tokens, WIDE_RESIDUAL_MAX_FORGET, NORM_EPS);
                }
                pendente.delta = nullptr;
            } else if (read_b != nullptr) {
                hipLaunchKernelGGL(wide_residual_ler_duplo_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, read_a, norma_a, saida_a, read_b, norma_b, saida_b, n_tokens, NORM_EPS);
            } else {
                hipLaunchKernelGGL(wide_residual_ler_rmsnorm_m16, dim3(n_tokens), dim3(256u), 0, st,
                                   ar.wide_buf, read_a, norma_a, saida_a, n_tokens, NORM_EPS);
            }
            checar_lancamento_hip("wide_residual_ler(prefill)");
            return passo;
        };
        constexpr uint32_t PASSO_OCULTO = uint32_t(OCULTO) + FOLGA_LINHA_M5;

        // Ramo roteado do MoE até o agrupamento dos tokens em passadas paralelas por expert.
        const uint32_t total_pares_moe = n_tokens * uint32_t(TOPK);
        const uint32_t passas_max_bloco =
            std::min<uint32_t>(uint32_t(EXPERTS), total_pares_moe) +
            (total_pares_moe - 1u) / ArenaPrefillMistral5HIP::MOE_MT_PREFILL;
        const bool cachear_pesos_moe = (n_tokens > 512u);
        auto preparar_moe = [&](const PesosBlocoMoEGPU& bm, uint32_t passo) {
            lancar_densa_wmma(bm.gate, ar.x_moe_norm, nullptr, ar.buf_router_logits, n_tokens, 0u, 0u, st, passo);
            hipLaunchKernelGGL(moe_roteador_sigmoid_bias_m16, dim3(n_tokens), dim3(32u), 0, st,
                               ar.buf_router_logits, bm.router_biases, ar.buf_expert_ids,
                               ar.buf_expert_pesos, n_tokens, MOE_ESCALA_ROTEADO);
            checar_lancamento_hip("moe_roteador_sigmoid_bias_m16(prefill)");

            lancar_densa_wmma(bm.down_proj, ar.x_moe_norm, ar.buf_latente_in, nullptr, n_tokens, 0u, 0u, st, passo);
            hipLaunchKernelGGL(moe_latente_agrupar_m5, dim3(1u), dim3(256u), 0, st,
                               ar.buf_expert_ids, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_passa_exp,
                               ar.buf_passa_p0, ar.buf_num_passas, ar.buf_pares_tok, ar.buf_pares_slot, n_tokens);
            checar_lancamento_hip("moe_latente_agrupar_m5");
        };

        for (int b = 0; b < CAMADAS_FISICAS; ++b) {
            const auto& desc = BLOCOS_FISICOS[b];
            const bool tem_moe = (desc.indice_moe >= 0);
            uint32_t passo_x = uint32_t(OCULTO);  // BF16 entre linhas de `x_norm` e `x_moe_norm`

            if (desc.indice_gdp >= 0) {
                const auto& g = pesos_.gdp[desc.indice_gdp];
                float* snap_s = (guarda.tokens > 0u)
                    ? guarda.gdp_s + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_S_POR_CAMADA : nullptr;
                float* snap_conv = (guarda.tokens > 0u)
                    ? guarda.gdp_conv + uint64_t(desc.indice_gdp) * EstadoVagaMistral5HIP::FLOATS_CONV_POR_CAMADA : nullptr;
                const uint32_t snap_t = (guarda.tokens > 0u) ? guarda.tokens - 1u : 0u;
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    passo_x = ler_residual(PASSO_OCULTO, bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                           g.conexao.read_logit, g.attn_norm, ar.x_norm);
                } else {
                    passo_x = ler_residual(PASSO_OCULTO, g.conexao.read_logit, g.attn_norm, ar.x_norm);
                }
                lancar_densa_wmma(g.w_in_proj, ar.x_norm, ar.buf_gdp_in, nullptr, n_tokens, 0u, 0u, st, passo_x);
                lancar_densa_wmma(g.w_beta_decay, ar.x_norm, ar.buf_gdp_bd, nullptr, n_tokens, 0u, 0u, st, passo_x);
                if (tem_moe) {
                    // O ramo roteado só depende da norma já calculada: `w1` divide a grade com a recorrência.
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    preparar_moe(bm, passo_x);
                    const ArgsGdpM5 args_gdp = {ar.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp],
                                                vaga.gdp_conv_q[desc.indice_gdp], ar.buf_gdp_bd, g.a_log, g.dt_bias, g.o_norm,
                                                vaga.gdp_estado_s[desc.indice_gdp], vaga.gdp_estado_s[desc.indice_gdp],
                                                ar.buf_o_gdp, n_tokens, NORM_EPS, snap_s, 0ull, snap_conv, 0ull, snap_t, 1u};
                    auto lancar_gdp_w1 = [&]<bool CACHEAR_W, bool GUARDA>() {
                        hipLaunchKernelGGL((gdp_com_moe_w1_m5<CACHEAR_W, GUARDA>),
                                           dim3(uint32_t(GDP_CABECAS_V) + (MOE_INTERMEDIARIO / 128u) * passas_max_bloco), dim3(256u), 0, st,
                                           args_gdp, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                           ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h,
                                           ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas,
                                   ar.buf_moe_usadas);
                    };
                    if (guarda.tokens > 0u) {
                        if (cachear_pesos_moe) lancar_gdp_w1.template operator()<true, true>();
                        else lancar_gdp_w1.template operator()<false, true>();
                    } else {
                        if (cachear_pesos_moe) lancar_gdp_w1.template operator()<true, false>();
                        else lancar_gdp_w1.template operator()<false, false>();
                    }
                    checar_lancamento_hip("gdp_com_moe_w1_m5");
                } else {
                    hipLaunchKernelGGL(gdp_recorrencia_h3_m16, dim3(GDP_CABECAS_V), dim3(256u), 0, st,
                                       ar.buf_gdp_in, g.qkv_conv1d, vaga.gdp_conv_q[desc.indice_gdp], vaga.gdp_conv_q[desc.indice_gdp],
                                       ar.buf_gdp_bd, g.a_log, g.dt_bias, g.o_norm, vaga.gdp_estado_s[desc.indice_gdp],
                                       vaga.gdp_estado_s[desc.indice_gdp],
                                       ar.buf_o_gdp, n_tokens, 1.0f, NORM_EPS, snap_s, 0ull, snap_conv, 0ull, snap_t, 1u);
                    checar_lancamento_hip("gdp_recorrencia_h3_m16(prefill)");
                }
                lancar_densa_wmma(g.wo, ar.buf_o_gdp, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st);
                pendente = {ar.y_bloco, g.conexao.write_logit, g.conexao.retention_logit};
            } else if (desc.indice_dsa >= 0) {
                const auto& d = pesos_.dsa[desc.indice_dsa];
                const int di = desc.indice_dsa;
                if (tem_moe) {
                    const auto& bm = pesos_.moe[desc.indice_moe];
                    ler_residual(passo_x, bm.shortcut_read_logit, bm.shortcut_pre_norm, ar.x_moe_norm,
                                 d.conexao.read_logit, d.attn_norm, ar.x_norm);
                } else {
                    ler_residual(passo_x, d.conexao.read_logit, d.attn_norm, ar.x_norm);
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

                // Tokens com até 2048 posições atendem todas; os demais, só as escolhidas pelo indexador.
                const uint32_t densos = (vaga.posicao_atual < uint32_t(DSA_TOPK))
                                            ? std::min<uint32_t>(n_tokens, uint32_t(DSA_TOPK) - vaga.posicao_atual) : 0u;
                if (densos > 0u) {
                    hipLaunchKernelGGL(dsa_atender_mqa16_fp8_wmma_prefill_m5<true>, dim3(densos), dim3(64u), 0, st,
                                       ar.buf_q, vaga.tabela_paginas, nullptr, vaga.dsa_k_fp8[di], vaga.dsa_k_esc[di],
                                       vaga.dsa_v_fp8[di], vaga.dsa_v_esc[di], ar.buf_ffn_inter,
                                       vaga.posicao_atual, densos);
                    checar_lancamento_hip("dsa_atender_mqa16_fp8_wmma_prefill_m5");
                }
                if (densos < n_tokens) {
                    lancar_dsa_esparsa_lote<true>(vaga, di, ar.buf_q + uint64_t(densos) * DSA_DIM_Q,
                                                  ar.buf_idx_q + uint64_t(densos) * DSA_IDX_DIM_Q,
                                                  ar.buf_idx_w + uint64_t(densos) * DSA_IDX_CABECAS,
                                                  ar.buf_ffn_inter + uint64_t(densos) * DSA_DIM_Q,
                                                  vaga.posicao_atual + densos, n_tokens - densos, st);
                }
                lancar_densa_wmma(d.wo, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st);
                pendente = {ar.y_bloco, d.conexao.write_logit, d.conexao.retention_logit};
            } else if (desc.indice_densa >= 0) {
                const auto& f = pesos_.densa[desc.indice_densa];
                passo_x = ler_residual(PASSO_OCULTO, f.conexao.read_logit, f.ffn_norm, ar.x_norm);
                const uint32_t passo_h = f.w1.linhas + FOLGA_LINHA_M5;
                lancar_densa_wmma(f.w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, st, passo_x, passo_h);
                lancar_densa_wmma(f.w2, ar.buf_ffn_inter, ar.y_bloco, nullptr, n_tokens, 0u, 0u, st, passo_h);
                pendente = {ar.y_bloco, f.conexao.write_logit, f.conexao.retention_logit};
            }

            if (tem_moe) {
                const auto& bm = pesos_.moe[desc.indice_moe];
                if (desc.indice_gdp < 0) {
                    preparar_moe(bm, passo_x);
                    if (cachear_pesos_moe) {
                        hipLaunchKernelGGL(moe_latente_w1_wmma_m5<true>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                           dim3(256u), 0, st, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                           ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                           ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                    } else {
                        hipLaunchKernelGGL(moe_latente_w1_wmma_m5<false>, dim3(MOE_INTERMEDIARIO / 128u, passas_max_bloco),
                                           dim3(256u), 0, st, ar.buf_latente_in, bm.w1_dados, bm.w1_escalas, ar.buf_cnt_exp,
                                           ar.buf_off_exp, ar.buf_pares_tok, ar.buf_moe_h, ar.buf_passa_exp,
                                           ar.buf_passa_p0, ar.buf_num_passas, ar.buf_moe_usadas);
                    }
                    checar_lancamento_hip("moe_latente_w1_wmma_m5");
                }
                hipLaunchKernelGGL(moe_latente_w2_prefill_m5, dim3(MOE_LATENTE / 256u, passas_max_bloco), dim3(512u), 0, st,
                                   ar.buf_moe_h, bm.w2_dados, bm.w2_escalas, ar.buf_cnt_exp, ar.buf_off_exp, ar.buf_pares_tok,
                                   ar.buf_pares_slot, ar.buf_moe_parcial_f32, ar.buf_passa_exp, ar.buf_passa_p0, ar.buf_num_passas,
                                   ar.buf_moe_usadas);
                checar_lancamento_hip("moe_latente_w2_prefill_m5");

                hipLaunchKernelGGL(moe_latente_reduzir_norma_m5<1>, dim3(n_tokens), dim3(192u), 0, st,
                                   ar.buf_moe_parcial_f32, ar.buf_expert_pesos, bm.routed_norm, ar.buf_latente_norm, n_tokens, NORM_EPS);
                checar_lancamento_hip("moe_latente_reduzir_norma_m5(prefill_routed)");
                lancar_densa_wmma(bm.up_proj, ar.buf_latente_norm, ar.y_moe, nullptr, n_tokens, 0u, 0u, st);

                passo_x = ler_residual(PASSO_OCULTO, bm.conexao_ffn.read_logit, bm.ffn_norm, ar.x_norm);
                const uint32_t passo_h = bm.shared_w1.linhas + FOLGA_LINHA_M5;
                lancar_densa_wmma(bm.shared_w1, ar.x_norm, ar.buf_ffn_inter, nullptr, n_tokens, 0u, 1u, st, passo_x, passo_h);
                lancar_densa_wmma(bm.shared_w2, ar.buf_ffn_inter, ar.y_moe, nullptr, n_tokens, 1u, 0u, st, passo_h);
                pendente = {ar.y_moe, bm.conexao_ffn.write_logit, bm.conexao_ffn.retention_logit};
            }
        }

        // Readout final pós-norm de todos os n_tokens (para alimentar KV do MTP e salvar buf_oculto_ultimo)
        ler_residual(uint32_t(OCULTO), pesos_.wide_readout_logit, pesos_.norm_final, ar.buf_readout_passo);

        // Alimenta KV do MTP em lote via WMMA; sem MTP, ninguém o lê
        const uint32_t n_pares_mtp = tinha_anterior ? n_tokens : (n_tokens - 1u);
        if (n_pares_mtp > 0u && usar_mtp_) {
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
        if (guarda.tokens > 0u &&
            hipMemcpyAsync(guarda.oculto, ar.buf_readout_passo + uint64_t(guarda.tokens - 1u) * OCULTO,
                           size_t(OCULTO) * sizeof(uint16_t), hipMemcpyDeviceToDevice, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_prefill_bloco: D2D of the prefix hidden state failed");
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
     * Enfileira um passo `M=1` guloso em `posicao_atual`, com a leitura do token e o evento que a marca.
     *
     * @param vaga estado da vaga (avança `versao_gdp` e alterna `lado_token`)
     * @param token_da_gpu verdadeiro: a entrada é a saída do passo anterior, ainda na GPU; falso: `vaga.h_tokens_in[0]`
     * @return void
     * @throws std::runtime_error falha HIP
     */
    void enfileirar_passo_guloso(EstadoVagaMistral5HIP& vaga, bool token_da_gpu) const {
        using namespace dimensoes_mistral5;
        hipStream_t st = vaga.stream_exec;
        const hipError_t entrada = token_da_gpu
            ? hipMemcpyAsync(vaga.buf_tokens_in, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToDevice, st)
            : hipMemcpyAsync(vaga.buf_tokens_in, vaga.h_tokens_in, sizeof(int32_t), hipMemcpyHostToDevice, st);
        if (entrada != hipSuccess) throw std::runtime_error("ExecutorMistral5HIP: input token copy failed");
        enfileirar_tronco_e_cabeca(vaga, 1u, 1u, false, st);
        vaga.usar_versao_gdp(vaga.versao_gdp + 1u);
        vaga.lado_token ^= 1u;
        vaga.h_token_out[vaga.lado_token] = -1;
        if (hipMemcpyAsync(vaga.buf_oculto_ultimo, vaga.buf_readout_passo, size_t(OCULTO) * sizeof(uint16_t),
                           hipMemcpyDeviceToDevice, st) != hipSuccess ||
            hipMemcpyAsync(vaga.h_token_out + vaga.lado_token, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess ||
            hipEventRecord(vaga.ev_token[vaga.lado_token], st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: enqueue of token read failed");
        }
    }

    /**
     * Passo `M=1` guloso sem MTP: espera o token deste passo já com o seguinte na fila, para a GPU não parar entre eles.
     *
     * @param vaga estado da vaga
     * @param token token de entrada em `posicao_atual`
     * @return int32_t próximo token
     * @throws std::runtime_error falha HIP ou logits não finitos
     * @llmdoc O passo adiantado grava o estado GDP em outra versão do anel e o KV além de `posicao_atual`: se a chamada seguinte
     *   trouxer outro token, ou não vier, `descartar_passo_adiantado` volta a versão e nada do que ele gravou é lido.
     */
    int32_t executar_passo_encadeado(EstadoVagaMistral5HIP& vaga, int32_t token) const {
        if (vaga.passo_adiantado && token != vaga.token_adiantado) descartar_passo_adiantado(vaga);
        vaga.contaminada = true;
        if (!vaga.passo_adiantado) {
            vaga.h_tokens_in[0] = token;
            enfileirar_passo_guloso(vaga, false);
        }
        const uint32_t lado = vaga.lado_token;
        vaga.passo_adiantado = false;
        vaga.posicao_atual += 1u;
        const bool adiantar = vaga.pode_adiantar && vaga.posicao_atual < vaga.contexto_max;
        if (adiantar) enfileirar_passo_guloso(vaga, true);
        if (hipEventSynchronize(vaga.ev_token[lado]) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP: token synchronization/read failed");
        }
        const int32_t prox = vaga.h_token_out[lado];
        if (prox < 0 || prox >= dimensoes_mistral5::VOCABULARIO) {
            throw std::runtime_error("ExecutorMistral5HIP: non-finite logits detected in argmax (token=" + std::to_string(prox) + ")");
        }
        vaga.passo_adiantado = adiantar;
        vaga.token_adiantado = prox;
        vaga.historico_tokens.push_back(token);
        vaga.ultimo_oculto_pronto = true;
        vaga.contaminada = false;
        return prox;
    }

    /**
     * Espera a GPU terminar o que a vaga deixou na fila: o passo adiantado (simples ou do MTP), que continua valendo, e o fim do
     * último passo conjunto, que corre no fluxo de outra vaga.
     *
     * @param vaga estado da vaga
     * @return void
     * @throws std::runtime_error falha HIP
     * @llmdoc O passo usa buffers comuns a todas as vagas (`arena_prefill_`): nenhuma outra pode lançar nada antes desta espera.
     *   O resultado fica em buffers só desta vaga e serve ao próximo passo dela.
     */
    void esperar_passo_adiantado(EstadoVagaMistral5HIP& vaga) const {
        const hipStream_t conjunto = std::exchange(vaga.fluxo_conjunto, nullptr);
        if (conjunto != nullptr && hipStreamSynchronize(conjunto) != hipSuccess) {
            vaga.contaminada = true;
            throw std::runtime_error("ExecutorMistral5HIP: sync of the shared step failed");
        }
        if (!vaga.passo_adiantado && !vaga.plano_mtp.na_fila) return;
        if (hipStreamSynchronize(vaga.stream_exec) != hipSuccess) {
            vaga.contaminada = true;
            throw std::runtime_error("ExecutorMistral5HIP: sync of the queued step failed");
        }
    }

    /**
     * Desfaz o passo adiantado da vaga (simples ou do MTP), se houver, depois de esperar a GPU terminá-lo.
     *
     * @param vaga estado da vaga
     * @param continua verdadeiro quando a mesma sequência segue depois; falso quando a vaga termina ou recomeça
     * @return void
     * @throws std::runtime_error falha HIP, ou passo que não dá para desfazer com `continua`
     * @llmdoc O passo do MTP só avança o estado quando o resultado é lido, então basta esquecê-lo. A exceção é o de 4 tokens: ele
     *   dá a volta no anel e grava o estado GDP final por cima do atual.
     */
    void descartar_passo_adiantado(EstadoVagaMistral5HIP& vaga, bool continua = false) const {
        esperar_passo_adiantado(vaga);
        if (continua && vaga.plano_mtp.na_fila && vaga.plano_mtp.m_verif >= EstadoVagaMistral5HIP::VERSOES_GDP) {
            vaga.contaminada = true;
            throw std::runtime_error("ExecutorMistral5HIP: the queued step does not match the next request of the sequence");
        }
        if (vaga.passo_adiantado) vaga.usar_versao_gdp(vaga.versao_gdp + EstadoVagaMistral5HIP::VERSOES_GDP - 1u);
        vaga.passo_adiantado = false;
        vaga.plano_mtp = {};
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
        if (n_tokens == 1u && !tem_visao && !usar_mtp_ && !perfil_ativo_ && stream == nullptr && !vaga.amostragem.ativa()) {
            return executar_passo_encadeado(vaga, tokens_ids_host[0]);
        }
        descartar_passo_adiantado(vaga, true);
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
        } else {
            enfileirar_tronco_e_cabeca(vaga, n_tokens, 1u, false, st, tem_visao);
        }
        vaga.usar_versao_gdp(vaga.versao_gdp + 1u);

        const uint32_t n_pares_mtp = tinha_anterior ? n_tokens : (n_tokens - 1u);
        const FimDoPasso fim = {&vaga, 0u, n_tokens, n_pares_mtp, vaga.mtp_kv_posicao, tinha_anterior};
        encerrar_passo(vaga, {&fim, 1u}, st, tem_visao);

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
     * Enfileira 1 passo do bloco `mtp_layers.0`.
     *
     * @param vaga estado da vaga
     * @param pos_mtp posição no banco KV `IDX_DSA_MTP`
     * @param st fluxo HIP
     * @return void
     */
    void enfileirar_um_passo_mtp(EstadoVagaMistral5HIP& vaga, uint32_t pos_mtp, hipStream_t st) const {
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
        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h0, pesos_.mtp.moe.shortcut_pre_norm, vaga.x_moe_norm, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_moe_shortcut)");
        const ParteDoPasso parte = {&vaga, 0u, 1u, pos_mtp};
        executar_dsa_camada(pesos_.mtp.dsa, IDX_DSA_MTP, vaga.x_norm, vaga, vaga.y_bloco, {&parte, 1u}, 1u, st, nullptr,
                            &pesos_.mtp.moe);
        hipLaunchKernelGGL(mistral5_somar_par_bf16_m16, dim3(12u), dim3(256u), 0, st,
                           vaga.buf_mtp_h0, vaga.y_bloco, vaga.buf_mtp_h, OCULTO);
        checar_lancamento_hip("mistral5_somar_par_bf16_m16(mtp_res1)");
        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, pesos_.mtp.moe.ffn_norm, vaga.x_norm, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_ffn_norm)");
        executar_moe_latente(pesos_.mtp.moe, vaga.x_norm, vaga, vaga.y_moe, 1u, st);

        hipLaunchKernelGGL(mistral5_somar_par_bf16_m16, dim3(12u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, vaga.y_moe, vaga.buf_mtp_h, OCULTO);
        checar_lancamento_hip("mistral5_somar_par_bf16_m16(mtp_res2)");

        hipLaunchKernelGGL(mistral5_rmsnorm_vetor_m16, dim3(1u), dim3(256u), 0, st,
                           vaga.buf_mtp_h, pesos_.mtp.norm_final, vaga.buf_mtp_h, 1u, OCULTO, NORM_EPS);
        checar_lancamento_hip("mistral5_rmsnorm_vetor_m16(mtp_norm)");
        lancar_lm_head(vaga.buf_mtp_h, vaga, 1u, st, true);
    }

    /**
     * Enfileira até 3 passos do MTP (`mtp_layers.0`) a partir de `vaga.buf_oculto_ultimo`, sem esperar por nenhum: cada
     * rascunho vira a entrada do passo seguinte por cópia na GPU.
     *
     * @param vaga estado da vaga após `executar_passo_alvo`
     * @param token_ancora token recém-emitido pelo alvo (validado em `[0, 262144)`)
     * @param n_passos quantidade de rascunhos a gerar (`1..3`)
     * @param st fluxo HIP
     * @return void
     * @throws std::runtime_error em erro de contrato ou falha HIP
     * @llmdoc No fim, `vaga.buf_tokens_in` guarda `[token_ancora, rascunhos...]`, a entrada da verificação. Quem chama confere a
     *   faixa dos rascunhos depois de sincronizar.
     */
    void enfileirar_draft_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t n_passos, hipStream_t st) const {
        using namespace megakernel::mistral5;
        using namespace dimensoes_mistral5;
        if (vaga.contaminada) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: slot contaminated");
        }
        if (!vaga.ultimo_oculto_pronto || vaga.posicao_atual == 0u ||
            vaga.mtp_kv_posicao != vaga.posicao_atual - 1u) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: requires a synchronized executar_passo_alvo first");
        }
        if (n_passos < 1u || n_passos > uint32_t(MTP_PROFUNDIDADE) || vaga.mtp_kv_posicao + n_passos > vaga.contexto_max) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: insufficient context or invalid n_passos");
        }

        vaga.contaminada = true;
        auto copiar = [&](void* destino, const void* origem, size_t bytes, hipMemcpyKind tipo) {
            if (hipMemcpyAsync(destino, origem, bytes, tipo, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::enfileirar_draft_mtp: copy failed");
            }
        };
        copiar(vaga.buf_mtp_h, vaga.buf_oculto_ultimo, size_t(OCULTO) * sizeof(uint16_t), hipMemcpyDeviceToDevice);
        vaga.h_tokens_in[0] = token_ancora;
        copiar(vaga.buf_tokens_in, vaga.h_tokens_in, sizeof(int32_t), hipMemcpyHostToDevice);
        for (uint32_t passo = 0u; passo < n_passos; ++passo) {
            if (passo > 0u) copiar(vaga.buf_tokens_in, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToDevice);
            const uint32_t pos_mtp = vaga.mtp_kv_posicao + passo;
            enfileirar_um_passo_mtp(vaga, pos_mtp, st);
            copiar(vaga.buf_tokens_in + 1u + passo, vaga.buf_token_out, sizeof(int32_t), hipMemcpyDeviceToDevice);
        }
        if (n_passos > 1u) copiar(vaga.buf_tokens_in, vaga.h_tokens_in, sizeof(int32_t), hipMemcpyHostToDevice);
        vaga.contaminada = false;
    }

    /**
     * Decide o próximo passo especulativo: quantos tokens verificar e de onde vêm os rascunhos.
     *
     * @param vaga estado sincronizado da vaga
     * @param token_ancora último token confirmado da sequência
     * @param limite_aceitos máximo de tokens aceitáveis no passo (`1..4`)
     * @return PlanoMTP plano pronto, fora da fila
     */
    PlanoMTP planejar_passo_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos) const {
        using namespace dimensoes_mistral5;
        PlanoMTP plano;
        plano.pronto = true;
        plano.ancora = token_ancora;
        if (!usar_mtp_ || limite_aceitos <= 1u || vaga.posicao_atual + 2u > vaga.contexto_max) return plano;
        // MTP adaptativo com histerese exponencial (4 -> 8 -> 16 -> 32 passos): em prosa aberta de baixa aceitação,
        // opera em M=1 e sonda periodicamente para retornar imediatamente a MTP ao entrar em código/JSON.
        if (mtp_adaptativo_ && vaga.mtp_pular_restantes > 0u) {
            --vaga.mtp_pular_restantes;
            return plano;
        }
        const uint32_t folga_ctx = vaga.contexto_max - vaga.posicao_atual;
        plano.m_alvo = std::min(limite_aceitos, escolhe_profundidade()
            ? vaga.escolha_mtp.escolher(!cabeca_int8(), vaga.amostragem.ativa()) : (1u + mtp_profundidade_));
        plano.m_verif = std::min<uint32_t>({plano.m_alvo, 4u, folga_ctx});
        // Prompt Lookup em CPU (<0,03 ms): em código, edição e JSON repetitivo dispensa o MTP e propõe até 3 tokens.
        if (usar_lookup_ && vaga.lookup_pular_restantes == 0u) {
            const uint32_t k_lookup = std::min<uint32_t>({limite_aceitos - 1u, uint32_t(MTP_PROFUNDIDADE), folga_ctx - 1u});
            const auto lk = ::megakernel::host_win::buscar_lookup_ngram(
                vaga.historico_tokens, token_ancora, int32_t(k_lookup), 5, 8, int64_t(VOCABULARIO));
            if (lk.encontrou && lk.quantidade >= 1) {
                const uint32_t q_lk = std::min<uint32_t>(uint32_t(lk.quantidade), k_lookup);
                for (uint32_t j = 0u; j < q_lk; ++j) plano.rascunhos[j] = lk.propostas[j];
                plano.usou_lookup = true;
                plano.m_alvo = plano.m_verif = 1u + q_lk;
            }
        }
        return plano;
    }

    /**
     * Lança na GPU os rascunhos, se houver, e a verificação do plano da vaga, sem esperar.
     *
     * @param vaga estado sincronizado da vaga, com o plano pronto
     * @return void
     * @throws std::runtime_error em erro de contrato ou falha HIP
     * @llmdoc Nada do que o passo grava vale antes de `executar_verificar_mtp_m4` ler o resultado: o KV fica além de
     *   `posicao_atual` e o estado GDP, nas versões seguintes do anel.
     */
    void enfileirar_passo_mtp(EstadoVagaMistral5HIP& vaga) const {
        PlanoMTP& plano = vaga.plano_mtp;
        if (!vaga.ultimo_oculto_pronto || vaga.posicao_atual == 0u || vaga.mtp_kv_posicao != vaga.posicao_atual - 1u) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: requires a synchronized executar_passo_alvo first");
        }
        hipStream_t st = vaga.stream_exec;
        const bool rascunhos_na_gpu = plano.rascunhos_do_mtp();
        if (!rascunhos_na_gpu) {
            vaga.h_tokens_in[0] = plano.ancora;
            for (uint32_t k = 0u; k + 1u < plano.m_verif; ++k) vaga.h_tokens_in[1u + k] = plano.rascunhos[k];
            if (hipMemcpyAsync(vaga.buf_tokens_in, vaga.h_tokens_in, size_t(plano.m_verif) * sizeof(int32_t),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: H2D of entrada failed");
            }
        } else {
            enfileirar_draft_mtp(vaga, plano.ancora, plano.m_verif - 1u, st);
        }

        vaga.contaminada = true;
        if (vaga.amostragem.ativa()) {
            *vaga.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(
                vaga.amostragem, uint64_t(vaga.posicao_atual));
            if (hipMemcpyAsync(vaga.d_param_amostragem, vaga.h_param_amostragem, sizeof(*vaga.h_param_amostragem),
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: H2D of d_param_amostragem failed");
            }
        }
        enfileirar_tronco_e_cabeca(vaga, plano.m_verif, plano.m_verif, plano.m_verif > 1u, st);

        for (uint32_t k = 0u; k < 4u; ++k) vaga.h_token_out[k] = -1;
        if ((rascunhos_na_gpu && hipMemcpyAsync(vaga.h_tokens_in + 1, vaga.buf_tokens_in + 1,
                                                size_t(plano.m_verif - 1u) * sizeof(int32_t), hipMemcpyDeviceToHost, st) != hipSuccess) ||
            hipMemcpyAsync(vaga.h_token_out, vaga.buf_token_out, size_t(plano.m_verif) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, st) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::enfileirar_passo_mtp: D2H of the verified tokens failed");
        }
        plano.na_fila = true;
        vaga.contaminada = false;
    }

    /**
     * Decide e lança o passo seguinte antes de a requisição pedi-lo, para a GPU trabalhar enquanto a resposta viaja.
     *
     * @param vaga estado sincronizado da vaga
     * @param token_ancora último token confirmado da sequência
     * @param limite_aceitos máximo de tokens que a requisição ainda aceita (`1..4`)
     * @return void
     * @throws std::runtime_error falha HIP
     * @llmdoc Se o pedido seguinte não combinar com o plano, ou não vier, `descartar_passo_adiantado` o desfaz.
     */
    void adiantar_passo_mtp(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos) const {
        if (!usar_mtp_ || perfil_ativo_ || vaga.posicao_atual >= vaga.contexto_max) return;
        vaga.plano_mtp = planejar_passo_mtp(vaga, token_ancora, limite_aceitos);
        enfileirar_passo_mtp(vaga);
    }

    /**
     * Executa um passo completo de decodificação especulativa MTP `M=4` (`1` âncora + até `3` rascunhos) com
     * verificação greedy exata (`δ = 0` bit-idêntica a `executar_passo_alvo` `M=1`) e retorno dos estados GDP sem cópia.
     *
     * @param vaga estado sincronizado da vaga
     * @param token_ancora último token confirmado da sequência
     * @param limite_aceitos máximo de tokens aceitáveis neste passo (`1..4`, respeitando `max_saida` e `contexto_max`)
     * @param tokens_aceitos_out buffer host `[4]` recebendo os `n_aceitos` novos tokens confirmados
     * @return uint32_t quantidade de tokens aceitos em `[1, limite_aceitos]`
     * @throws std::runtime_error em erro de contrato ou falha HIP
     * @llmdoc Aproveita o passo deixado por `adiantar_passo_mtp` se ele servir. A verificação grava uma versão do estado GDP por
     *   token no anel da vaga: aceitar só parte dela é trocar o índice, sem cópia nem conta refeita.
     */
    uint32_t executar_verificar_mtp_m4(EstadoVagaMistral5HIP& vaga, int32_t token_ancora, uint32_t limite_aceitos,
                                       int32_t (&tokens_aceitos_out)[4]) const {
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
        if (vaga.fluxo_conjunto != nullptr) esperar_passo_adiantado(vaga);
        const PlanoMTP& previsto = vaga.plano_mtp;
        if (previsto.pronto && previsto.ancora != token_ancora) descartar_passo_adiantado(vaga, true);
        if (!previsto.pronto) vaga.plano_mtp = planejar_passo_mtp(vaga, token_ancora, limite_aceitos);
        const PlanoMTP plano = vaga.plano_mtp;
        if (plano.m_verif <= 1u && !plano.na_fila) {
            vaga.plano_mtp = {};
            tokens_aceitos_out[0] = executar_passo_alvo(vaga, &token_ancora, 1u);
            if (vaga.lookup_pular_restantes > 0u) --vaga.lookup_pular_restantes;
            return 1u;
        }
        if (!plano.na_fila) enfileirar_passo_mtp(vaga);

        vaga.plano_mtp = {};
        vaga.contaminada = true;
        vaga.ultimo_oculto_pronto = false;
        if (hipStreamSynchronize(vaga.stream_exec) != hipSuccess) {
            throw std::runtime_error("ExecutorMistral5HIP::executar_verificar_mtp_m4: verify sync failed");
        }
        const FimDoPasso fim = confirmar_passo_mtp(vaga, plano, 0u, limite_aceitos, vaga.h_token_out, tokens_aceitos_out);
        // O fim do passo toca apenas buffers da vaga, no mesmo fluxo em ordem: ninguém precisa esperar por ele.
        encerrar_passo(vaga, {&fim, 1u}, vaga.stream_exec);
        vaga.contaminada = false;
        return fim.aceitos;
    }

    /**
     * Aceita os tokens de um passo já lido e avança o estado da vaga.
     *
     * @param vaga vaga do passo; `h_tokens_in` guarda a âncora e os rascunhos
     * @param plano plano com que o passo foi lançado
     * @param linha primeira linha da vaga no passo
     * @param limite máximo de tokens a aceitar (`>= 1`): um passo adiantado pode ter verificado mais
     * @param alvo `[plano.m_verif]` token que o modelo escolheu depois de cada entrada
     * @param tokens_aceitos_out `[4]` tokens confirmados
     * @return FimDoPasso o que falta gravar na GPU, por `encerrar_passo`, com `aceitos` em `[1, plano.m_verif]`
     * @throws std::runtime_error token inválido (logits não finitos)
     */
    FimDoPasso confirmar_passo_mtp(EstadoVagaMistral5HIP& vaga, const PlanoMTP& plano, uint32_t linha, uint32_t limite, const int32_t* alvo,
                                   int32_t (&tokens_aceitos_out)[4]) const {
        using namespace dimensoes_mistral5;
        const uint32_t m_verif = plano.m_verif;
        int32_t drafts[MTP_PROFUNDIDADE] = {0, 0, 0};
        for (uint32_t k = 0u; k + 1u < m_verif; ++k) {
            drafts[k] = vaga.h_tokens_in[1u + k];
            if (drafts[k] < 0 || drafts[k] >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::confirmar_passo_mtp: non-finite logits in draft argmax (token=" +
                                         std::to_string(drafts[k]) + ")");
            }
        }
        for (uint32_t k = 0u; k < m_verif; ++k) {
            if (alvo[k] < 0 || alvo[k] >= VOCABULARIO) {
                throw std::runtime_error("ExecutorMistral5HIP::confirmar_passo_mtp: non-finite logits in verify argmax (pos=" +
                                         std::to_string(k) + ", token=" + std::to_string(alvo[k]) + ")");
            }
        }

        // Verificação greedy exata (δ = 0): alvo[0] sempre aceito; aceita alvo[k+1] enquanto alvo[k] == drafts[k]
        uint32_t aceitos = 1u;
        tokens_aceitos_out[0] = alvo[0];
        for (uint32_t k = 0u; k + 1u < std::min(m_verif, limite); ++k) {
            if (alvo[k] == drafts[k]) {
                tokens_aceitos_out[aceitos] = alvo[k + 1u];
                ++aceitos;
            } else {
                break;
            }
        }

        vaga.usar_versao_gdp(vaga.versao_gdp + aceitos);

        // Grava no KV do MTP os pares dos tokens aceitos, por cima dos rascunhos. O da âncora já está lá quando o MTP rascunhou.
        const uint32_t ja_gravados = plano.rascunhos_do_mtp() ? 1u : 0u;
        const FimDoPasso fim = {&vaga, linha, aceitos, aceitos - ja_gravados, vaga.mtp_kv_posicao + ja_gravados, ja_gravados == 0u};

        // Guarda anti-falso-positivo do Prompt Lookup: 2 falhas consecutivas (aceitos==1) ativam pausa de 4 passos.
        if (plano.usou_lookup) {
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

        // Só as rodadas do MTP neural que puderam aceitar tudo ensinam a escolha da profundidade.
        if (plano.rascunhos_do_mtp() && escolhe_profundidade() && m_verif == plano.m_alvo && limite >= m_verif) vaga.escolha_mtp.registrar(m_verif, aceitos);

        // Atualiza a histerese do MTP adaptativo a partir da taxa real de tokens aceitos por rodada
        if (plano.rascunhos_do_mtp() && mtp_adaptativo_ && m_verif == plano.m_alvo) {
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
        return fim;
    }

    /**
     * Um passo do tronco para 2 a 4 vagas ao mesmo tempo: as matrizes, os experts e a cabeça são lidos uma vez para todas, e cada
     * uma confirma os seus tokens como em `executar_verificar_mtp_m4`.
     *
     * @param vagas vagas do passo, todas diferentes; a primeira empresta os buffers e o fluxo
     * @param ancoras último token confirmado de cada uma
     * @param limites máximo de tokens que cada uma aceita (`1..4`)
     * @param aceitos `[vagas]` tokens confirmados de cada uma
     * @param n_aceitos `[vagas]` quantidade confirmada
     * @return void
     * @throws std::runtime_error em erro de contrato ou falha HIP
     * @llmdoc O passo tem até 4 linhas, o que os GEMVs leem numa passada: com duas vagas, cada uma pode levar um rascunho; com três ou
     *   quatro, uma linha cada. O fim do passo (KV do MTP e estado oculto) fica no fluxo da primeira vaga, e
     *   `esperar_passo_adiantado` o espera antes de qualquer outro uso.
     */
    void executar_passo_conjunto(std::span<EstadoVagaMistral5HIP* const> vagas, std::span<const int32_t> ancoras,
                                 std::span<const uint32_t> limites, std::span<int32_t[4]> aceitos, std::span<uint32_t> n_aceitos) const {
        using namespace dimensoes_mistral5;
        constexpr uint32_t LINHAS = 4u;
        const uint32_t total_vagas = uint32_t(vagas.size());
        if (total_vagas < 2u || total_vagas > LINHAS) throw std::runtime_error("ExecutorMistral5HIP: a shared step takes 2 to 4 slots");
        EstadoVagaMistral5HIP& lider = *vagas[0];
        hipStream_t st = lider.stream_exec;
        std::array<ParteDoPasso, LINHAS> partes{};
        std::array<PlanoMTP, LINHAS> planos{};
        uint32_t linhas = 0u;
        bool guloso = true;
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            if (v.contaminada || (usar_mtp_ && !v.ultimo_oculto_pronto) || v.posicao_atual == 0u || v.posicao_atual >= v.contexto_max) {
                throw std::runtime_error("ExecutorMistral5HIP: shared step on a slot that is not ready");
            }
            if (ancoras[i] < 0 || ancoras[i] >= VOCABULARIO) throw std::invalid_argument("ExecutorMistral5HIP: token outside [0, 262144)");
            descartar_passo_adiantado(v, true);
            if (hipStreamSynchronize(v.stream_exec) != hipSuccess) throw std::runtime_error("ExecutorMistral5HIP: slot sync failed");
            planos[i] = planejar_passo_mtp(v, ancoras[i], std::min<uint32_t>(limites[i], LINHAS / total_vagas));
            partes[i] = {&v, linhas, planos[i].m_verif, v.posicao_atual};
            linhas += planos[i].m_verif;
            guloso = guloso && !v.amostragem.ativa();
        }
        auto copiar = [&](void* destino, const void* origem, size_t bytes, hipMemcpyKind tipo) {
            if (hipMemcpyAsync(destino, origem, bytes, tipo, st) != hipSuccess) {
                throw std::runtime_error("ExecutorMistral5HIP::executar_passo_conjunto: copy failed");
            }
        };
        // Entrada de cada vaga: os rascunhos saem no buffer dela, e as linhas do passo ficam em sequência no da primeira.
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            const PlanoMTP& plano = planos[i];
            if (plano.rascunhos_do_mtp()) {
                enfileirar_draft_mtp(v, plano.ancora, plano.m_verif - 1u, st);
                copiar(v.h_tokens_in + 1, v.buf_tokens_in + 1, size_t(plano.m_verif - 1u) * sizeof(int32_t), hipMemcpyDeviceToHost);
            } else {
                v.h_tokens_in[0] = plano.ancora;
                for (uint32_t k = 0u; k + 1u < plano.m_verif; ++k) v.h_tokens_in[1u + k] = plano.rascunhos[k];
                copiar(v.buf_tokens_in, v.h_tokens_in, size_t(plano.m_verif) * sizeof(int32_t), hipMemcpyHostToDevice);
            }
            if (i > 0u) {
                copiar(lider.buf_tokens_in + partes[i].linha, v.buf_tokens_in, size_t(plano.m_verif) * sizeof(int32_t), hipMemcpyDeviceToDevice);
            }
            v.contaminada = true;
            v.ultimo_oculto_pronto = false;
        }
        enfileirar_tronco(lider, {partes.data(), total_vagas}, linhas, true, st);

        for (uint32_t i = 0u; i < total_vagas; ++i) {
            EstadoVagaMistral5HIP& v = *vagas[i];
            const uint32_t m = planos[i].m_verif;
            const uint16_t* final_vaga = lider.buf_readout_passo + uint64_t(partes[i].linha) * OCULTO;
            for (uint32_t k = 0u; k < LINHAS; ++k) v.h_token_out[k] = -1;
            if (guloso) continue;
            if (v.amostragem.ativa()) {
                *v.h_param_amostragem = megakernel::amostragem::montar_param_amostragem(v.amostragem, uint64_t(v.posicao_atual));
                copiar(v.d_param_amostragem, v.h_param_amostragem, sizeof(*v.h_param_amostragem), hipMemcpyHostToDevice);
            }
            lancar_lm_head(final_vaga, v, m, st);
            copiar(v.h_token_out, v.buf_token_out, size_t(m) * sizeof(int32_t), hipMemcpyDeviceToHost);
        }
        if (guloso) {
            lancar_lm_head(lider.buf_readout_passo, lider, linhas, st, true);
            copiar(lider.h_token_out, lider.buf_token_out, size_t(linhas) * sizeof(int32_t), hipMemcpyDeviceToHost);
        }
        if (hipStreamSynchronize(st) != hipSuccess) throw std::runtime_error("ExecutorMistral5HIP::executar_passo_conjunto: sync failed");

        std::array<FimDoPasso, LINHAS> fins{};
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            const int32_t* alvo = guloso ? (lider.h_token_out + partes[i].linha) : vagas[i]->h_token_out;
            fins[i] = confirmar_passo_mtp(*vagas[i], planos[i], partes[i].linha, limites[i], alvo, aceitos[i]);
            n_aceitos[i] = fins[i].aceitos;
        }
        encerrar_passo(lider, {fins.data(), total_vagas}, st);
        for (uint32_t i = 0u; i < total_vagas; ++i) {
            vagas[i]->contaminada = false;
            if (i > 0u) vagas[i]->fluxo_conjunto = st;
        }
    }

private:
    void liberar_triagem_() noexcept {
        if (lm_plano_) { (void)hipFree(lm_plano_); lm_plano_ = nullptr; }
        if (lm_par_) { (void)hipFree(lm_par_); lm_par_ = nullptr; }
        if (lm_escala_) { (void)hipFree(lm_escala_); lm_escala_ = nullptr; }
        if (lm_colunas_) { (void)hipFree(lm_colunas_); lm_colunas_ = nullptr; }
    }

    const PesosMistral5GPU& pesos_;
    mutable ArenaPrefillMistral5HIP arena_prefill_;
    uint32_t* lm_plano_ = nullptr;
    megakernel::mistral5::ParLinhaM5* lm_par_ = nullptr;
    megakernel::mistral5::ColunasCabecaM5* lm_colunas_ = nullptr;
    float* lm_escala_ = nullptr;           ///< [262144] FP32 escala por linha do plano, só com a `lm_head` em BF16
    bool usar_mtp_ = true;
    bool perfil_ativo_ = false;
    uint32_t mtp_profundidade_ = 1u;
    bool mtp_adaptativo_ = false;
    bool dedup_moe_m4_ = true;
    bool mtp_hibrido_ = true;
    bool usar_lookup_ = true;
    mutable bool perfil_impresso_ = false;
};

}  // namespace megakernel::host_win::mistral5
