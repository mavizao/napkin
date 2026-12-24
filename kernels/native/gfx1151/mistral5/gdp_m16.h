/**
 * Kernels nativos `gfx1151` para o mixer Gated DeltaProduct (`gdp`, `H=3` reflexões Householder, `mamba2` gate).
 *
 * Responsabilidades:
 * - aplicar a convolução causal `conv1d` (`k=4`) + `SiLU` sobre `q[3072]`, `k[9216]` e `v[4608]` atualizando o
 *   histórico circular de 3 estados anteriores;
 * - executar a recorrência Gated DeltaProduct com `3` reflexões Householder (`num_householder=3`) 100% fundida em
 *   registradores VGPR (`32` floats de estado por thread em `24` CTAs × `256` threads = `0 B/lane` spill, 0 LDS por
 *   passo de reflexão), aplicando `softplus` decay (`exp(-exp(A_log) * softplus(a + dt_bias))`), L2-norm em `q` e
 *   `k_j`, e `RMSNorm(o_norm) * SiLU(wo_gate)` (output gate estilo Mamba2) na mesma passada!
 *
 * @package megakernel.native.gfx1151.mistral5
 * @llmdoc Estado por cabeça é `128 × 64` FP32 (`32 KiB`, metade do Qwen GDN `128 × 128`). Com `1` CTA por cabeça
 *   (`24` CTAs total para `24` cabeças), cada CTA processa todas as `64` colunas V com `256` threads (`4` threads
 *   por coluna V, `32` linhas K por thread), permitindo reduzir a `o_norm` exata sobre as 64 dimensões da cabeça em
 *   `lds_o[64]`. Cada produto `S^T k_j` e `S^T q` reduz os 4 lanes da mesma coluna via `__shfl_xor` intra-wave32 sem
 *   nenhuma barreira LDS dentro do loop Householder!
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "auxiliares_m5.h"
#include "wide_residual_m16.h"

namespace megakernel::mistral5 {

/**
 * Lê da LDS os 32 elementos da parte K desta via, cada um uma vez por linha de 16 vias, e os distribui na linha.
 *
 * @param vetor vetor de 128 floats em LDS no leiaute `[elemento 0..31][parte 0..3]`
 * @param coluna coluna V da via dentro da linha de 16 (`0..3`)
 * @param parte parte K da via (`0..3`)
 * @param saida 32 elementos da parte, na ordem original
 * @return void
 * @llmdoc Com o vetor contíguo, as 32 vias liam os mesmos 4 bancos da LDS (as partes distam 32 palavras e as 8 colunas
 *   repetem o endereço): 32 ciclos por leitura. Aqui a via da coluna `c` lê só os elementos `c + 4r`, em 16 bancos
 *   distintos, e o `permlane16` copia os da coluna `c'` para as quatro colunas da linha. O `bound_ctrl` ligado dispensa o
 *   valor antigo do destino, e com ele uma cópia de registrador por elemento; todas as vias estão ativas.
 */
__device__ __forceinline__ void ler_parte_k_lds(const float* vetor, uint32_t coluna, uint32_t parte, float (&saida)[32]) {
    constexpr uint32_t SELETOR[4] = {0x32103210u, 0x76547654u, 0xBA98BA98u, 0xFEDCFEDCu};
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t x = __float_as_uint(vetor[(coluna + 4u * r) * 4u + parte]);
        #pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            saida[4u * r + c] = __uint_as_float(__builtin_amdgcn_permlane16(x, x, SELETOR[c], SELETOR[c], false, true));
        }
    }
}

constexpr uint32_t GDP_BYTES_LDS = 3328u;  ///< LDS de `corpo_gdp_recorrencia_m5`
constexpr uint32_t SNAP_NENHUM = 0xFFFFFFFFu;  ///< `snap_outro` sem segundo token a guardar

/**
 * Corpo de `gdp_recorrencia_h3_m16` para uma cabeça. Demais parâmetros como no kernel.
 *
 * @param cabeca cabeça GDP (`0..23`)
 * @param lds `GDP_BYTES_LDS` bytes de LDS, alinhados a 16
 * @param snap_ini primeiro token com estado gravado em `snap_*_out`
 * @param snap_qtd tokens seguidos com estado gravado, um por `stride_snap_*`
 * @param snap_desl posição do primeiro deles no anel de 4 versões
 * @param snap_outro mais um token com estado gravado, um `stride_snap_*` depois do primeiro, ou `SNAP_NENHUM`
 * @return void
 */
__device__ __forceinline__ void corpo_gdp_recorrencia_m5(
    uint32_t cabeca,
    void* lds,
    const uint16_t* __restrict__ entrada_in,
    const uint16_t* __restrict__ peso_conv,
    const float* estado_conv,
    float* estado_conv_saida,
    const uint16_t* __restrict__ beta_decay_bruto,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ o_norm_peso,
    const float* estado_s,
    float* estado_s_saida,
    uint16_t* __restrict__ saida_o,
    uint32_t tokens,
    float escala_beta,
    float eps_norm,
    float* __restrict__ snap_s_out,
    uint64_t stride_snap_floats,
    float* __restrict__ snap_conv_out,
    uint64_t stride_snap_conv,
    uint32_t snap_ini,
    uint32_t snap_qtd,
    uint32_t snap_desl,
    uint32_t snap_outro
) {
    // 1 CTA = 1 cabeça (Grid = 24 CTAs; 256 threads = 64 colunas V × 4 partes de 32 linhas K = 128 linhas K)
    if (cabeca >= uint32_t(dimensoes_mistral5::GDP_CABECAS_V) || tokens == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t col_v = tid >> 2;      // 0..63
    const uint32_t parte_k = tid & 3u;    // 0..3 -> linhas [parte_k*32 .. parte_k*32 + 31]
    const uint32_t k_base = parte_k * 32u;

    constexpr uint32_t DK = uint32_t(dimensoes_mistral5::GDP_DIM_QK_CABECA);  // 128
    constexpr uint32_t DV = uint32_t(dimensoes_mistral5::GDP_DIM_V_CABECA);   // 64
    constexpr uint32_t NH = uint32_t(dimensoes_mistral5::GDP_CABECAS_V);      // 24
    constexpr uint32_t HH = uint32_t(dimensoes_mistral5::GDP_HOUSEHOLDER);    // 3
    constexpr uint32_t OFF_K = uint32_t(dimensoes_mistral5::GDP_DIM_Q);                      // 3072
    constexpr uint32_t OFF_V = OFF_K + uint32_t(dimensoes_mistral5::GDP_DIM_K);              // 12288
    constexpr uint32_t STRIDE_QKV = OFF_V + uint32_t(dimensoes_mistral5::GDP_DIM_V);         // 16896
    constexpr uint32_t STRIDE_IN = STRIDE_QKV + uint32_t(dimensoes_mistral5::GDP_DIM_SAIDA); // 18432
    constexpr uint32_t OFF_DECAY = uint32_t(dimensoes_mistral5::GDP_LINHAS_BETA);            // 72
    constexpr uint32_t STRIDE_BD = OFF_DECAY + uint32_t(dimensoes_mistral5::GDP_LINHAS_DECAY); // 96
    constexpr float ESCALA_Q = 0.08838834764831844f;                          // 1 / sqrt(128)
    constexpr float EPS_L2 = 1e-6f;

    // Carrega os 32 floats do estado S[cabeca, col_v, k_base..k_base+31] via 8 × float4 (128-bit alinhado)
    const uint64_t off_s = (uint64_t(cabeca) * DV + col_v) * DK + k_base;
    float s_reg[32];
    const float4* s_ptr4 = reinterpret_cast<const float4*>(estado_s + off_s);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const float4 v = s_ptr4[i];
        s_reg[i * 4u + 0u] = v.x;
        s_reg[i * 4u + 1u] = v.y;
        s_reg[i * 4u + 2u] = v.z;
        s_reg[i * 4u + 3u] = v.w;
    }

    const float exp_alog = expf(bf16_para_f32(a_log[cabeca]));
    const float bias_dt = bf16_para_f32(dt_bias[cabeca]);
    const uint32_t onda = tid >> 5;
    const uint32_t lane = tid & 31u;
    float (*lds_qk)[DK] = reinterpret_cast<float (*)[DK]>(lds);  // q e k[0..2] já normalizados, `[elemento][parte]`
    float* lds_v = lds_qk[1u + HH];                              // [HH * DV]
    float (*lds_o)[DV] = reinterpret_cast<float (*)[DV]>(lds_v + HH * DV);  // alterna por token: a onda 7 lê um deles
    static_assert(((1u + HH) * DK + HH * DV + 2u * DV) * sizeof(float) == GDP_BYTES_LDS, "GDP LDS layout");

    // Ondas 0..3: q, k0, k1, k2; ondas 4 e 5: v[0..127] e v[64..191]; ondas 6 e 7 repetem q e não gravam.
    const uint32_t off_vet = (onda == 0u || onda > 5u) ? cabeca * DK
                             : (onda < 4u)             ? OFF_K + (cabeca * HH + onda - 1u) * DK
                                                       : OFF_V + cabeca * HH * DV + (onda - 4u) * DV;
    const uint32_t canal0 = off_vet + lane;  // a thread cuida dos canais `canal0 + 32 * i`, i = 0..3
    // Os BF16 vêm na palavra de 32 bits alinhada que os contém, e a metade certa sai no uso: com leituras de 16 bits o
    // compilador junta duas num registrador e espera a memória logo depois do pedido.
    const uint32_t* vet_base = reinterpret_cast<const uint32_t*>(entrada_in) + (canal0 >> 1);
    const uint32_t* z_base = reinterpret_cast<const uint32_t*>(entrada_in) + ((STRIDE_QKV + cabeca * DV + col_v) >> 1);
    static_assert(STRIDE_IN % 2u == 0u && STRIDE_QKV % 2u == 0u && DV % 2u == 0u,
                  "BF16 pairs must keep the same alignment for every token");
    auto metade_f32 = [](uint32_t palavra, uint32_t indice) __attribute__((always_inline)) {
        return __uint_as_float((indice & 1u) ? (palavra & 0xFFFF0000u) : (palavra << 16));
    };
    const float w_onorm0 = bf16_para_f32(o_norm_peso[cabeca * DV + lane]);
    const float w_onorm1 = bf16_para_f32(o_norm_peso[cabeca * DV + lane + 32u]);

    // Convolução causal: pesos e os 3 tokens anteriores dos 4 canais da thread.
    uint2 w_conv[4];
    float h0[4], h1[4], h2[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint64_t c = canal0 + i * 32u;
        w_conv[i] = reinterpret_cast<const uint2*>(peso_conv)[c];
        h0[i] = estado_conv[c * 3ull];
        h1[i] = estado_conv[c * 3ull + 1ull];
        h2[i] = estado_conv[c * 3ull + 2ull];
    }

    // Entradas de um token lidas por esta thread, pedidas ADIANTE tokens antes do uso.
    struct EntradaToken {
        uint32_t vet[4];
        uint32_t z;
    };
    constexpr uint32_t ADIANTE = 4u;
    EntradaToken fila[ADIANTE];
    // Sem desvio no fim do bloco (repete o último token): com um caminho sem leitura, o compilador perde a conta das
    // leituras mais novas e espera todas elas (`vmcnt(0)`).
    auto pedir = [&](uint32_t t_pedido, EntradaToken& e) __attribute__((always_inline)) {
        const uint32_t t = (t_pedido < tokens) ? t_pedido : tokens - 1u;
        const uint32_t* vp = vet_base + uint64_t(t) * (STRIDE_IN / 2u);
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) e.vet[i] = vp[i * 16u];
        e.z = z_base[uint64_t(t) * (STRIDE_IN / 2u)];
    };
    #pragma unroll
    for (uint32_t s = 0; s < ADIANTE; ++s) pedir(s, fila[s]);

    // Decaimento e betas de LOTE_BD tokens de uma vez, um token por via: iguais para a cabeça toda, custariam a cada token uma
    // cadeia escalar de ~250 instruções. O lote seguinte é pedido no começo do atual.
    constexpr uint32_t LOTE_BD = 32u;
    uint32_t bd_bruto[1u + HH];
    float g_lote, beta_lote[HH];
    auto pedir_bd = [&](uint32_t tb) __attribute__((always_inline)) {
        const uint32_t t = (tb + lane < tokens) ? tb + lane : tokens - 1u;
        const uint16_t* bd_t = beta_decay_bruto + uint64_t(t) * STRIDE_BD;
        bd_bruto[0] = bd_t[OFF_DECAY + cabeca];
        #pragma unroll
        for (uint32_t j = 0; j < HH; ++j) bd_bruto[1u + j] = bd_t[cabeca * HH + j];
    };
    auto converter_bd = [&]() __attribute__((always_inline)) {
        // Decaimento softplus: g = exp(-exp(A_log) * softplus(a + dt_bias))
        const float x_dt = __uint_as_float(bd_bruto[0] << 16) + bias_dt;
        const float sp_dt = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        g_lote = expf(-exp_alog * sp_dt);
        #pragma unroll
        for (uint32_t j = 0; j < HH; ++j) beta_lote[j] = escala_beta / (1.0f + expf(-__uint_as_float(bd_bruto[1u + j] << 16)));
    };
    auto da_via = [](float x, uint32_t via) __attribute__((always_inline)) {
        return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), via));
    };
    pedir_bd(0u);
    auto guarda_estado = [&](uint32_t t) __attribute__((always_inline)) { return t == snap_outro || t - snap_ini < snap_qtd; };
    auto banco_estado = [&](uint32_t t) __attribute__((always_inline)) {
        return uint64_t((t == snap_outro) ? 1u : ((t - snap_ini + snap_desl) & 3u));
    };

    auto passo = [&](uint32_t t, EntradaToken& e) __attribute__((always_inline)) {
        // L2-norm em q (escalado por 1/sqrt(128)) e k[0..2]: a onda inteira segura um vetor de 128
        if (onda < 6u) {
            float y[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float x = metade_f32(e.vet[i], lane);
                const float acc = fmaf(metade_f32(w_conv[i].y, 1u), x,
                                  fmaf(metade_f32(w_conv[i].y, 0u), h2[i],
                                  fmaf(metade_f32(w_conv[i].x, 1u), h1[i], metade_f32(w_conv[i].x, 0u) * h0[i])));
                y[i] = acc / (1.0f + expf(-acc));
                h0[i] = h1[i];
                h1[i] = h2[i];
                h2[i] = x;
            }
            if (snap_conv_out != nullptr && guarda_estado(t)) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    float* dst = snap_conv_out + banco_estado(t) * stride_snap_conv + uint64_t(canal0 + i * 32u) * 3ull;
                    dst[0] = h0[i];
                    dst[1] = h1[i];
                    dst[2] = h2[i];
                }
            }
            float inv = 1.0f;
            if (onda < 4u) {
                float n2 = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) n2 = fmaf(y[i], y[i], n2);
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) n2 += __shfl_xor(n2, off, 32);
                inv = rsqrtf(n2 + EPS_L2) * ((onda == 0u) ? ESCALA_Q : 1.0f);
            }
            if (onda < 4u) {
                // elemento lane + 32 * parte -> [lane][parte]
                *reinterpret_cast<float4*>(lds_qk[onda] + lane * 4u) =
                    make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) lds_v[(onda - 4u) * DV + lane + i * 32u] = y[i];
            }
        }
        const float z = metade_f32(e.z, col_v);
        pedir(t + ADIANTE, e);
        barreira_lds_m5();

        const float g = da_via(g_lote, t % LOTE_BD);
        #pragma unroll
        for (uint32_t i = 0; i < 32u; ++i) s_reg[i] *= g;

        // 3 reflexões Householder sequenciais 100% em registradores VGPR (zero __syncthreads no loop!)
        #pragma unroll
        for (uint32_t j = 0; j < HH; ++j) {
            const float beta = da_via(beta_lote[j], t % LOTE_BD);

            float kj[32];
            ler_parte_k_lds(lds_qk[1u + j], col_v & 3u, parte_k, kj);
            float dot_sk = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) dot_sk = fmaf(s_reg[i], kj[i], dot_sk);
            // Redução exata dos 4 lanes da mesma coluna V (parte_k = 0..3) intra-wave32
            dot_sk += __shfl_xor(dot_sk, 1, 32);
            dot_sk += __shfl_xor(dot_sk, 2, 32);

            const float erro_v = beta * (lds_v[j * DV + col_v] - dot_sk);
            #pragma unroll
            for (uint32_t i = 0; i < 32u; ++i) s_reg[i] = fmaf(kj[i], erro_v, s_reg[i]);
        }

        // Estado S exato após o token t (8 × float4), para o rollback do MTP e para o prefixo guardado
        if (snap_s_out != nullptr && guarda_estado(t)) {
            float4* dst_snap4 = reinterpret_cast<float4*>(snap_s_out + banco_estado(t) * stride_snap_floats + off_s);
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                dst_snap4[i] = make_float4(s_reg[i * 4u + 0u], s_reg[i * 4u + 1u],
                                           s_reg[i * 4u + 2u], s_reg[i * 4u + 3u]);
            }
        }

        // Leitura da saída y = S^T q e multiplicação pelo gate SiLU(z) ANTES da RMSNorm (norm_before_gate=False)
        float q_parte[32];
        ler_parte_k_lds(lds_qk[0], col_v & 3u, parte_k, q_parte);
        float dot_sq = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 32u; ++i) dot_sq = fmaf(s_reg[i], q_parte[i], dot_sq);
        dot_sq += __shfl_xor(dot_sq, 1, 32);
        dot_sq += __shfl_xor(dot_sq, 2, 32);
        if (parte_k == 0u) {
            const float silu_z = z / (1.0f + expf(-z));
            lds_o[t & 1u][col_v] = dot_sq * silu_z;
        }
        barreira_lds_m5();

        // RMSNorm(o * SiLU(z)) * o_norm_peso nos 64 elementos da cabeça (Mamba2 RMSNormGated norm_before_gate=False)
        if (onda == 7u) {
            const float v0 = lds_o[t & 1u][lane];
            const float v1 = lds_o[t & 1u][lane + 32u];
            float e2 = fmaf(v0, v0, v1 * v1);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) e2 += __shfl_xor(e2, off, 32);
            const float inv_rms = rsqrtf(e2 / float(DV) + eps_norm);
            uint16_t* o_t = saida_o + (uint64_t(t) * NH + cabeca) * DV + lane;
            o_t[0] = f32_para_bf16(v0 * inv_rms * w_onorm0);
            o_t[32] = f32_para_bf16(v1 * inv_rms * w_onorm1);
        }
    };

    static_assert(LOTE_BD % ADIANTE == 0u, "each batch must start at the first queue slot");
    for (uint32_t tb = 0; tb < tokens; tb += LOTE_BD) {
        converter_bd();
        if (tb + LOTE_BD < tokens) pedir_bd(tb + LOTE_BD);
        const uint32_t fim = (tb + LOTE_BD < tokens) ? tb + LOTE_BD : tokens;
        for (uint32_t t0 = tb; t0 < fim; t0 += ADIANTE) {
            passo(t0, fila[0]);
            if (t0 + 1u >= fim) break;
            passo(t0 + 1u, fila[1]);
            if (t0 + 2u >= fim) break;
            passo(t0 + 2u, fila[2]);
            if (t0 + 3u >= fim) break;
            passo(t0 + 3u, fila[3]);
        }
    }

    // Canais repetidos entre as ondas 4 e 5 recebem o mesmo valor das duas.
    if (onda < 6u) {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            float* st = estado_conv_saida + uint64_t(canal0 + i * 32u) * 3ull;
            st[0] = h0[i];
            st[1] = h1[i];
            st[2] = h2[i];
        }
    }

    // Grava o estado S atualizado de volta na memória global via 8 × float4 (128-bit alinhado)
    float4* s_dst4 = reinterpret_cast<float4*>(estado_s_saida + off_s);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        s_dst4[i] = make_float4(s_reg[i * 4u + 0u], s_reg[i * 4u + 1u],
                                s_reg[i * 4u + 2u], s_reg[i * 4u + 3u]);
    }
}

/**
 * Bloco GDP completo por cabeça: convolução causal depthwise `k=4` + `SiLU` dos canais `[q(3072) | k(9216) | v(4608)]`,
 * recorrência Gated DeltaProduct com 3 reflexões Householder em VGPRs e `RMSNormGated(norm_before_gate=False)`, com
 * gravação opcional dos estados após alguns tokens, para o rollback MTP `M=4` e o prefixo guardado (`δ = 0`).
 *
 * @param entrada_in [M, 18432] BF16 saída fundida `[q | k | v | z_gate]` de `w_in_proj`; `z_gate` é aplicado ANTES da RMSNorm
 * @param peso_conv [16896, 4] BF16 pesos concatenados `[q_conv1d | k_conv1d | v_conv1d]`
 * @param estado_conv [16896, 3] FP32 os 3 tokens anteriores de cada canal
 * @param estado_conv_saida [16896, 3] FP32 o mesmo após o último token (pode ser `estado_conv`)
 * @param beta_decay_bruto [M, 96] BF16 `[beta(24, 3) | decay(24)]`, antes de sigmoid e softplus
 * @param a_log [24] BF16 parâmetro `decay.A_log`
 * @param dt_bias [24] BF16 parâmetro `decay.dt_bias`
 * @param o_norm_peso [1536] BF16 parâmetro `o_norm.weight` (aplicado sobre os 64 dims da cabeça)
 * @param estado_s [24, 64, 128] FP32 estado matricial `S` (layout `[cabeca, col_v, lin_k]` contíguo por thread)
 * @param estado_s_saida [24, 64, 128] FP32 `S` após o último token (pode ser `estado_s`)
 * @param saida_o [M, 24, 64] BF16 saída pós-`RMSNorm(o * SiLU(z)) * o_norm` pronta para `wo`
 * @param tokens quantidade M de tokens sequenciais (`1..4096`)
 * @param escala_beta multiplicador de `sigmoid(beta)` (`1.0f` padrão ML5)
 * @param eps_norm epsilon da `o_norm` (`1e-5f`)
 * @param snap_s_out opcional `[snap_qtd, stride_snap_floats]` FP32 gravando `S` após cada token a partir de `snap_ini`
 * @param stride_snap_floats stride em floats entre snapshots consecutivos (`t` e `t+1`), ignorado se `snap_s_out == nullptr`
 * @param snap_conv_out opcional `[snap_qtd, stride_snap_conv]` FP32 gravando `estado_conv` após os mesmos tokens
 * @param stride_snap_conv stride em floats entre snapshots consecutivos, ignorado se `snap_conv_out == nullptr`
 * @param snap_ini primeiro token com estado gravado (`0` no verify MTP; o último token do prefixo no prefill)
 * @param snap_qtd tokens seguidos com estado gravado (`tokens - 1` no verify MTP; `1` no prefill)
 * @param snap_desl posição do primeiro deles no anel de 4 versões
 * @param snap_outro no prefill, último token do segundo prefixo guardado no mesmo bloco, ou `SNAP_NENHUM`
 * @return void
 * @llmdoc Grid: `(24)` (`1` CTA por cabeça `0..23`), Block: `(256)` (`8` waves32; cada grupo de 4 threads consecutivas
 *   cobre 1 coluna V `0..63`, com cada thread retendo `32` linhas K do estado `S[24, 64, 128]` em `32 VGPRs`,
 *   L2-norm em `q` (escalado por `1/sqrt(128)`) e `k[0..2]`, e `RMSNormGated(norm_before_gate=False)` sobre todas
 *   as 64 dimensões da cabeça via `lds_o`, com `0 B/lane` spill). As entradas de cada token são pedidas quatro tokens
 *   antes, em registradores alternados por nome; decaimento e betas, 32 tokens por vez, um por via. Cada token usa duas
 *   barreiras só de LDS (`barreira_lds_m5`). Cada
 *   thread das ondas 0..5 cuida de 4 canais da convolução e os guarda em registrador entre um token e outro.
 */
__global__ __launch_bounds__(256, 4)
void gdp_recorrencia_h3_m16(
    const uint16_t* __restrict__ entrada_in,
    const uint16_t* __restrict__ peso_conv,
    const float* estado_conv,
    float* estado_conv_saida,
    const uint16_t* __restrict__ beta_decay_bruto,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ o_norm_peso,
    const float* estado_s,
    float* estado_s_saida,
    uint16_t* __restrict__ saida_o,
    uint32_t tokens,
    float escala_beta,
    float eps_norm,
    float* __restrict__ snap_s_out = nullptr,
    uint64_t stride_snap_floats = 0ull,
    float* __restrict__ snap_conv_out = nullptr,
    uint64_t stride_snap_conv = 0ull,
    uint32_t snap_ini = 0u,
    uint32_t snap_qtd = 3u,
    uint32_t snap_desl = 0u,
    uint32_t snap_outro = SNAP_NENHUM
) {
    __shared__ uint4 lds[GDP_BYTES_LDS / 16u];
    corpo_gdp_recorrencia_m5(blockIdx.x, lds, entrada_in, peso_conv, estado_conv, estado_conv_saida, beta_decay_bruto, a_log, dt_bias,
                             o_norm_peso, estado_s, estado_s_saida, saida_o, tokens, escala_beta, eps_norm, snap_s_out, stride_snap_floats,
                             snap_conv_out, stride_snap_conv, snap_ini, snap_qtd, snap_desl, snap_outro);
}

}  // namespace megakernel::mistral5
