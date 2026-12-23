/**
 * Amostragem estocástica real na GPU (`temperature`, `top_p`, `top_k`, `seed`) com PRNG determinístico
 * Philox-4x32-10 e verificação especulativa exata por rejection sampling (`q_k = delta`), preservando
 * `temperature == 0` 100% bit-exato (`argmax` puro) e `0 B/lane` de spill em `gfx1151`.
 *
 * Responsabilidades:
 * - definir `ConfigAmostragemReq` (host) e `ParamAmostragemDev` (32 B `trivially_copyable` para H2D/HIP Graph),
 *   junto com o parser estrito `analisar_campo_amostragem` compartilhado por Qwen e Mistral 5 no comando `entrar`;
 * - implementar `philox_u01` (Philox-4x32-10, 10 rodadas, determinístico por `(seed, posicao, canal, id)`) invariante
 *   à ordem de threads na GPU (garantindo a mesma distribuição-alvo exata `p` sob qualquer concorrência e
 *   reprodutibilidade bit a bit sob a mesma trajetória de rascunhos/lote);
 * - implementar o núcleo `amostrar_nucleo_m16`, sobre o vocabulário inteiro ou uma lista de candidatos (1 CTA × 256 threads por posição, `2 KiB` LDS, `0 B/lane` spill):
 *   - `inv_temp <= 0` ou `!isfinite(inv_temp)`: `argmax` exato (desempate pelo menor ID; qualquer `!isfinite` devolve `-1`);
 *   - `top_k > 0`: corte exato via 4 passadas radix de 8 bits em LDS sobre chave IEEE-754 ordenável;
 *   - `top_p < 1`: corte determinístico de massa acumulada via 4 passadas radix de 8 bits em LDS com soma inteira
 *     `uint64_t` em ponto fixo (`2^24`, 100% associativa e independente da ordem das waves);
 *   - amostragem livre via Gumbel-Max restrito ao núcleo (`log p - log(-log U)`, matematicamente equivalente à
 *     distribuição categórica truncada) e rejection sampling exato para verificação especulativa (`u < p(draft)` aceita;
 *     rejeição amostra de `S \ {draft}`, equivalente a `norm(max(0, p - delta_draft))`);
 * - expor kernels prontos para prefill/M1 (`amostrar_vocab_unico_m16`); os do Mistral 5 ficam em `mistral5/amostragem_m5.h`
 *   e Qwen verify em lote (`amostrar_verificar_mtp_qwen_m16<V>` + `consolidar_verificar_estocastico_lote_m16<V>`).
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Compartilhado entre `ExecutorMistral5HIP`, `ExecutorVerifyLoteHIP<V>` e `ExecutorPrefillGrandeServeHIP`.
 *   Nenhum grafo ou kernel do caminho `temperature == 0` é alterado quando `inv_temp == 0`.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>

namespace megakernel::amostragem {

/** Piso seguro de temperatura positiva (`< 1e-5` equivale a greedy `T = 0`, evitando `1/T = +Inf` e `0 * Inf = NaN`). */
inline constexpr float TEMP_MINIMA_ESTOCASTICA = 1.0e-5f;
/** Maior quantidade de log-probabilidades por token (`logprobs=` do `entrar`). */
inline constexpr uint32_t LOGPROBS_MAXIMO = 20u;

/** Configuração lógica de amostragem de uma requisição no host. */
struct ConfigAmostragemReq {
    float temperatura = 0.0f; ///< `< 1e-5` = greedy determinístico (`argmax`); `>= 1e-5` = estocástico
    float top_p = 1.0f;       ///< núcleo acumulado em (0.0, 1.0]
    uint32_t top_k = 0u;      ///< 0 = sem corte top-K; >= 1 = limita aos `top_k` maiores logits
    uint64_t seed = 0ull;     ///< semente Philox-4x32-10 da requisição
    uint32_t logprobs = 0u;   ///< log-probabilidades por token pedidas (0 = nenhuma); não muda a escolha do token

    /** @return bool verdadeiro quando a requisição usa amostragem estocástica (`temperatura >= 1e-5`). */
    bool ativa() const noexcept { return std::isfinite(temperatura) && temperatura >= TEMP_MINIMA_ESTOCASTICA; }
};

/** Parâmetros compactos de amostragem enviados à GPU (compatível com H2D assíncrono antes de `hipGraphLaunch`). */
struct ParamAmostragemDev {
    float inv_temp = 0.0f;    ///< `0.0f` = greedy; `1.0f / temperatura` quando estocástico
    float top_p = 1.0f;       ///< núcleo em `(0, 1]`
    uint32_t top_k = 0u;      ///< `0` = desligado; `>= 1` = top-K
    uint32_t reservado = 0u;  ///< alinhamento a 8 bytes
    uint64_t seed = 0ull;     ///< semente da requisição
    uint64_t pos_base = 0ull; ///< posição absoluta do 1º token da rodada (`posicao_atual`)
};
static_assert(sizeof(ParamAmostragemDev) == 32u, "ParamAmostragemDev precisa ter 32 bytes");
static_assert(std::is_trivially_copyable_v<ParamAmostragemDev>, "ParamAmostragemDev precisa ser trivially_copyable");

/**
 * Monta `ParamAmostragemDev` a partir da configuração lógica e da posição absoluta atual.
 *
 * @param cfg configuração validada da requisição
 * @param pos_base posição absoluta do primeiro token avaliado na rodada
 * @return ParamAmostragemDev estrutura pronta para kernel ou H2D
 */
inline ParamAmostragemDev montar_param_amostragem(const ConfigAmostragemReq& cfg, uint64_t pos_base) noexcept {
    ParamAmostragemDev p{};
    const float inv = cfg.ativa() ? (1.0f / cfg.temperatura) : 0.0f;
    p.inv_temp = std::isfinite(inv) ? inv : 0.0f;
    p.top_p = cfg.top_p;
    p.top_k = cfg.top_k;
    p.reservado = 0u;
    p.seed = cfg.seed;
    p.pos_base = pos_base;
    return p;
}

/**
 * Analisa um token opcional `chave=valor` de amostragem no comando `entrar` (`temp=`, `top_p=`, `top_k=`, `seed=`,
 * `logprobs=`).
 *
 * @param tok token `chave=valor`
 * @param cfg configuração a preencher
 * @param mascara_vistas bitmask de chaves já vistas (bit 0=temp, 1=top_p, 2=top_k, 3=seed, 4=logprobs)
 * @param erro recebe mensagem de erro em caso de chave/valor inválido
 * @return bool verdadeiro se o token foi reconhecido como campo válido de amostragem; falso caso contrário (com
 *   `erro` vazio se a chave não pertence à amostragem, ou preenchido se pertence e é inválida/repetida)
 */
inline bool analisar_campo_amostragem(std::string_view tok, ConfigAmostragemReq& cfg,
                                      uint32_t& mascara_vistas, std::string& erro) {
    erro.clear();
    const size_t eq = tok.find('=');
    if (eq == std::string_view::npos || eq == 0u || eq + 1u >= tok.size()) return false;
    const std::string_view chave = tok.substr(0u, eq);
    const std::string_view val = tok.substr(eq + 1u);
    auto ler_float = [&](float& out) -> bool {
        const std::string s(val);
        char* fim = nullptr;
        errno = 0;
        const double d = std::strtod(s.c_str(), &fim);
        if (errno != 0 || fim != s.c_str() + s.size() || !std::isfinite(d)) return false;
        out = float(d);
        return std::isfinite(out);
    };
    auto ler_u64 = [&](uint64_t& out) -> bool {
        if (val.empty() || val[0] == '-' || val[0] == '+') return false;
        const auto res = std::from_chars(val.data(), val.data() + val.size(), out);
        return res.ec == std::errc{} && res.ptr == val.data() + val.size();
    };
    if (chave == "temp") {
        if (mascara_vistas & 1u) { erro = "duplicate temp in entrar"; return false; }
        float v = 0.0f;
        if (!ler_float(v) || v < 0.0f || v > 100.0f) { erro = "invalid temp in entrar"; return false; }
        cfg.temperatura = v;
        mascara_vistas |= 1u;
        return true;
    }
    if (chave == "top_p") {
        if (mascara_vistas & 2u) { erro = "duplicate top_p in entrar"; return false; }
        float v = 1.0f;
        if (!ler_float(v) || v <= 0.0f || v > 1.0f) { erro = "invalid top_p in entrar"; return false; }
        cfg.top_p = v;
        mascara_vistas |= 2u;
        return true;
    }
    if (chave == "top_k") {
        if (mascara_vistas & 4u) { erro = "duplicate top_k in entrar"; return false; }
        uint64_t v = 0ull;
        if (!ler_u64(v) || v > 0xFFFFFFFFull) { erro = "invalid top_k in entrar"; return false; }
        cfg.top_k = uint32_t(v);
        mascara_vistas |= 4u;
        return true;
    }
    if (chave == "seed") {
        if (mascara_vistas & 8u) { erro = "duplicate seed in entrar"; return false; }
        uint64_t v = 0ull;
        if (!ler_u64(v)) { erro = "invalid seed in entrar"; return false; }
        cfg.seed = v;
        mascara_vistas |= 8u;
        return true;
    }
    if (chave == "logprobs") {
        if (mascara_vistas & 16u) { erro = "duplicate logprobs in entrar"; return false; }
        uint64_t v = 0ull;
        if (!ler_u64(v) || v < 1ull || v > uint64_t(LOGPROBS_MAXIMO)) { erro = "invalid logprobs in entrar"; return false; }
        cfg.logprobs = uint32_t(v);
        mascara_vistas |= 16u;
        return true;
    }
    return false;
}

#if defined(__HIPCC__)

/**
 * Converte um `float` finito IEEE-754 em `uint32_t` estritamente crescente (`-0.0f == +0.0f`).
 *
 * @param v valor FP32 finito
 * @return uint32_t chave ordenável em `[0, 0xFFFFFFFF]`
 */
__device__ __forceinline__ uint32_t chave_ord_u32_amostragem(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

/**
 * Gera um uniforme estritamente aberto em `(0, 1)` via Philox-4x32-10 determinístico.
 *
 * @param seed semente de 64 bits da requisição
 * @param pos posição absoluta do token
 * @param canal seletor de fluxo (`0`=livre/bônus, `1`=aceite, `4`=residual)
 * @param sub_id índice do candidato no vocabulário (ou 0 para escalar)
 * @return float uniforme em `[1e-7f, 1.0f - 1e-7f]` (seguro para `logf(-logf(u))`)
 */
__device__ __forceinline__ float philox_u01(uint64_t seed, uint64_t pos, uint32_t canal, uint32_t sub_id) {
    uint32_t c0 = uint32_t(pos & 0xFFFFFFFFull);
    uint32_t c1 = uint32_t(pos >> 32u);
    uint32_t c2 = canal;
    uint32_t c3 = sub_id;
    uint32_t k0 = uint32_t(seed & 0xFFFFFFFFull);
    uint32_t k1 = uint32_t(seed >> 32u);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(M0) * uint64_t(c0);
        const uint64_t p1 = uint64_t(M1) * uint64_t(c2);
        const uint32_t hi0 = uint32_t(p0 >> 32u);
        const uint32_t lo0 = uint32_t(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = uint32_t(p1 >> 32u);
        const uint32_t lo1 = uint32_t(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    // 24 bits de mantissa uniformes mapeados estritamente em [1e-7f, 1 - 1e-7f].
    const float u = (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1.0e-7f), 1.0f - 1.0e-7f);
}

/**
 * Reduz `(melhor_val, melhor_id)` entre as 256 threads do CTA (8 waves32) via LDS, empatando pelo menor ID.
 *
 * @param val melhor valor local da thread
 * @param id melhor ID local da thread
 * @param lds_v buffer compartilhado de 8 floats
 * @param lds_id buffer compartilhado de 8 int32
 * @param out_val opcional: recebe o maior valor reduzido antes da barreira final (livre de corrida LDS)
 * @return int32_t ID vencedor (igual em todas as threads, com barreira final garantindo reuso seguro de `lds_v`/`lds_id`)
 */
__device__ __forceinline__ int32_t reduzir_max_cta_256(float val, int32_t id,
                                                       float (&lds_v)[8], int32_t (&lds_id)[8],
                                                       float* out_val = nullptr) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(val, off, 32);
        const int32_t oi = __shfl_xor(id, off, 32);
        if (ov > val || (ov == val && oi >= 0 && (id < 0 || oi < id))) {
            val = ov;
            id = oi;
        }
    }
    if (lane == 0u) {
        lds_v[wave] = val;
        lds_id[wave] = id;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = -INFINITY;
        int32_t bi = -1;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float ov = lds_v[w];
            const int32_t oi = lds_id[w];
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        lds_v[0] = bv;
        lds_id[0] = bi;
    }
    __syncthreads();
    const float res_v = lds_v[0];
    const int32_t res_id = lds_id[0];
    __syncthreads();
    if (out_val) *out_val = res_v;
    return res_id;
}

/**
 * Reduz uma soma FP32 entre as 256 threads do CTA (8 waves32) via LDS com barreira final anti-corrida.
 *
 * @param soma soma local da thread
 * @param lds_v buffer compartilhado de 8 floats
 * @return float soma total igual em todas as threads
 */
__device__ __forceinline__ float reduzir_soma_cta_256(float soma, float (&lds_v)[8]) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        soma += __shfl_xor(soma, off, 32);
    }
    if (lane == 0u) lds_v[wave] = soma;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += lds_v[w];
        lds_v[0] = tot;
    }
    __syncthreads();
    const float res = lds_v[0];
    __syncthreads();
    return res;
}

/**
 * Reduz uma soma inteira `uint64_t` exata entre as 256 threads do CTA (8 waves32) via LDS (100% associativa).
 *
 * @param soma soma local da thread
 * @param lds_u64 buffer compartilhado de 8 unsigned long long
 * @return uint64_t soma exata igual em todas as threads
 */
__device__ __forceinline__ uint64_t reduzir_soma_u64_cta_256(uint64_t soma, unsigned long long (&lds_u64)[8]) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor(uint32_t(soma & 0xFFFFFFFFull), off, 32);
        const uint32_t hi = __shfl_xor(uint32_t(soma >> 32u), off, 32);
        soma += (uint64_t(hi) << 32u) | uint64_t(lo);
    }
    if (lane == 0u) lds_u64[wave] = static_cast<unsigned long long>(soma);
    __syncthreads();
    if (tid == 0u) {
        uint64_t tot = 0ull;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += uint64_t(lds_u64[w]);
        lds_u64[0] = static_cast<unsigned long long>(tot);
    }
    __syncthreads();
    const uint64_t res = uint64_t(lds_u64[0]);
    __syncthreads();
    return res;
}

/** Escala (`2^44`) das somas de massa em ponto fixo que não podem depender da ordem dos tokens. */
inline constexpr float ESCALA_SOMA_EXATA = 17592186044416.0f;

/** Vocabulário inteiro como fonte de `amostrar_nucleo_m16`. */
struct FonteVocabulario {
    static constexpr bool LISTA = false;
    const float* __restrict__ logits;  ///< `[vocab]` FP32
    uint32_t vocab;

    /** @return uint32_t candidatos a percorrer */
    __device__ __forceinline__ uint32_t quantidade() const { return vocab; }
    /** @param i candidato @return uint32_t token dele */
    __device__ __forceinline__ uint32_t token(uint32_t i) const { return i; }
};

/** Só os tokens de uma lista, sem ordem definida, como fonte de `amostrar_nucleo_m16`. */
struct FonteLista {
    static constexpr bool LISTA = true;
    const float* __restrict__ logits;  ///< `[vocab]` FP32
    uint32_t vocab;
    const uint32_t* __restrict__ ids;  ///< `[n]` tokens da lista
    uint32_t n;

    /** @return uint32_t candidatos a percorrer */
    __device__ __forceinline__ uint32_t quantidade() const { return n; }
    /** @param i candidato @return uint32_t token dele */
    __device__ __forceinline__ uint32_t token(uint32_t i) const { return ids[i]; }
};

/**
 * Amostra (ou verifica por rejection sampling exato) um token entre os candidatos de `fonte` em 1 CTA × 256 threads.
 *
 * @tparam Fonte `FonteVocabulario` ou `FonteLista`; a lista tem de conter todo token que possa passar dos cortes
 * @param fonte candidatos e logits da posição
 * @param param parâmetros de amostragem (`inv_temp`, `top_p`, `top_k`, `seed`)
 * @param pos_abs posição absoluta deste token na sequência
 * @param draft_id `< 0` para amostragem livre (prefill/M1/bônus); `>= 0` para rejection sampling contra `draft_id`
 * @return int32_t token escolhido (`0..vocab-1`), ou `-1` se qualquer logit não for finito
 * @llmdoc Usa `~2 KiB` de LDS (`lds_massa_u64[256]` reutilizado em union com `lds_hist[256]`) e `0 B/lane` de spill.
 *   Quando `inv_temp <= 0` ou `!isfinite(inv_temp)`, devolve exatamente o `argmax` determinístico.
 */
template <class Fonte>
__device__ inline int32_t amostrar_nucleo_m16(const Fonte& fonte, const ParamAmostragemDev& param, uint64_t pos_abs,
                                              int32_t draft_id) {
    const float* __restrict__ logits = fonte.logits;
    const uint32_t vocab = fonte.vocab;
    const uint32_t total = fonte.quantidade();
    __shared__ union {
        uint32_t hist[256];
        unsigned long long massa_u64[256];
    } lds_balde;
    __shared__ float lds_v[8];
    __shared__ int32_t lds_id[8];
    __shared__ unsigned long long lds_u64[8];
    __shared__ uint32_t lds_nfin;
    __shared__ uint32_t lds_limiar;
    __shared__ uint32_t lds_rest;
    __shared__ unsigned long long lds_alvo_u64;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) lds_nfin = 0u;
    __syncthreads();

    // Passada 1: max_z, argmax_id e detecção fail-loud de qualquer logit não-finito.
    float max_loc = -INFINITY;
    int32_t arg_loc = -1;
    uint32_t nfin_loc = 0u;
    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t tk = fonte.token(i);
        const float z = logits[tk];
        if (!isfinite(z)) {
            nfin_loc = 1u;
        } else if (z > max_loc || (z == max_loc && (arg_loc < 0 || int32_t(tk) < arg_loc))) {
            max_loc = z;
            arg_loc = int32_t(tk);
        }
    }
    if (nfin_loc) atomicOr(&lds_nfin, 1u);
    float max_z = -INFINITY;
    const int32_t argmax_id = reduzir_max_cta_256(max_loc, arg_loc, lds_v, lds_id, &max_z);
    if (lds_nfin != 0u || argmax_id < 0 || !isfinite(max_z)) return -1;
    const uint32_t chave_max = chave_ord_u32_amostragem(max_z);

    if (!isfinite(param.inv_temp) || param.inv_temp <= 0.0f || param.top_k == 1u) {
        return argmax_id;
    }

    const float inv_t = param.inv_temp;
    uint32_t limiar_k = 0u;

    // Corte top-K exato via 4 passadas radix de 8 bits em LDS (sem ordenar o vocabulário).
    if (param.top_k > 1u && param.top_k < vocab) {
        if (tid == 0u) {
            lds_limiar = 0u;
            lds_rest = param.top_k;
        }
        __syncthreads();
        for (int shift = 24; shift >= 0; shift -= 8) {
            lds_balde.hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = lds_limiar;
            const uint32_t masc = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (uint32_t i = tid; i < total; i += 256u) {
                const uint32_t tk = fonte.token(i);
                const uint32_t ch = chave_ord_u32_amostragem(logits[tk]);
                if ((ch & masc) == pref) {
                    atomicAdd(&lds_balde.hist[(ch >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rest = lds_rest;
                uint32_t escolhido = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = lds_balde.hist[b];
                    if (c >= rest) {
                        escolhido = uint32_t(b);
                        break;
                    }
                    rest -= c;
                }
                lds_limiar = pref | (escolhido << shift);
                lds_rest = rest;
            }
            __syncthreads();
        }
        limiar_k = lds_limiar;
        if (limiar_k > chave_max) limiar_k = chave_max;
    }

    uint32_t limiar_final = limiar_k;
    const bool precisa_top_p = (param.top_p < 1.0f && param.top_p > 0.0f);

    // Corte top-P determinístico em ponto fixo uint64_t (escala 2^24): atomicAdd inteiro é 100% associativo
    // entre waves e imune à variação de ordem de arredondamento FP32.
    if (precisa_top_p) {
        constexpr float ESCALA_MASSA = 16777216.0f;  // 2^24; max soma <= 262144 * 2^24 = 2^42 << 2^64
        uint64_t soma_u64_loc = 0ull;
        for (uint32_t i = tid; i < total; i += 256u) {
            const uint32_t tk = fonte.token(i);
            const float z = logits[tk];
            if (chave_ord_u32_amostragem(z) >= limiar_k) {
                soma_u64_loc += uint64_t(expf((z - max_z) * inv_t) * ESCALA_MASSA + 0.5f);
            }
        }
        const uint64_t z_tot_u64 = reduzir_soma_u64_cta_256(soma_u64_loc, lds_u64);
        if (z_tot_u64 > 0ull) {
            if (tid == 0u) {
                lds_limiar = 0u;
                const double alvo_d = double(param.top_p) * double(z_tot_u64);
                const uint64_t alvo_u = (alvo_d < 1.0) ? 1ull : uint64_t(alvo_d);
                lds_alvo_u64 = (alvo_u > z_tot_u64) ? z_tot_u64 : alvo_u;
            }
            __syncthreads();
            for (int shift = 24; shift >= 0; shift -= 8) {
                lds_balde.massa_u64[tid] = 0ull;
                __syncthreads();
                const uint32_t pref = lds_limiar;
                const uint32_t masc = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                for (uint32_t i = tid; i < total; i += 256u) {
                    const uint32_t tk = fonte.token(i);
                    const float z = logits[tk];
                    const uint32_t ch = chave_ord_u32_amostragem(z);
                    if (ch >= limiar_k && (ch & masc) == pref) {
                        const unsigned long long q =
                            static_cast<unsigned long long>(uint64_t(expf((z - max_z) * inv_t) * ESCALA_MASSA + 0.5f));
                        if (q > 0ull) atomicAdd(&lds_balde.massa_u64[(ch >> shift) & 0xFFu], q);
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    uint64_t rest_p = uint64_t(lds_alvo_u64);
                    uint32_t escolhido = 0u;
                    int ultimo_nao_zero = -1;
                    bool achou = false;
                    for (int b = 255; b >= 0; --b) {
                        const uint64_t m = uint64_t(lds_balde.massa_u64[b]);
                        if (m > 0ull) ultimo_nao_zero = b;
                        if (m >= rest_p) {
                            escolhido = uint32_t(b);
                            achou = true;
                            break;
                        }
                        rest_p -= m;
                    }
                    if (!achou && ultimo_nao_zero >= 0) {
                        escolhido = uint32_t(ultimo_nao_zero);
                        rest_p = 1ull;
                    }
                    lds_limiar = pref | (escolhido << shift);
                    lds_alvo_u64 = static_cast<unsigned long long>(rest_p);
                }
                __syncthreads();
            }
            if (lds_limiar > limiar_final) limiar_final = lds_limiar;
            if (limiar_final > chave_max) limiar_final = chave_max;
        }
    }

    // Caso 1: verificação especulativa por rejection sampling exato contra `draft_id` (`q_k = delta`).
    if (draft_id >= 0 && uint32_t(draft_id) < vocab) {
        float z_nuc;
        if constexpr (Fonte::LISTA) {
            // A lista não tem ordem: a soma vai em ponto fixo, que não depende dela.
            uint64_t soma_fixa = 0ull;
            for (uint32_t i = tid; i < total; i += 256u) {
                const float z = logits[fonte.token(i)];
                if (chave_ord_u32_amostragem(z) >= limiar_final) soma_fixa += uint64_t(expf((z - max_z) * inv_t) * ESCALA_SOMA_EXATA);
            }
            z_nuc = float(reduzir_soma_u64_cta_256(soma_fixa, lds_u64)) / ESCALA_SOMA_EXATA;
        } else {
            float soma_loc = 0.0f;
            for (uint32_t i = tid; i < total; i += 256u) {
                const uint32_t tk = fonte.token(i);
                const float z = logits[tk];
                if (chave_ord_u32_amostragem(z) >= limiar_final) {
                    soma_loc += expf((z - max_z) * inv_t);
                }
            }
            z_nuc = reduzir_soma_cta_256(soma_loc, lds_v);
        }
        const float z_dr = logits[draft_id];
        const float p_draft = (z_nuc > 0.0f && chave_ord_u32_amostragem(z_dr) >= limiar_final)
            ? (expf((z_dr - max_z) * inv_t) / z_nuc)
            : 0.0f;
        const float u_acc = philox_u01(param.seed, pos_abs, 1u, 0u);
        if (u_acc < p_draft) {
            return draft_id;
        }
        // Rejeitado: amostra exatamente de `norm(max(0, p_k - delta_draft))` via Gumbel-Max em `S \ {draft_id}`.
        float best_s = -INFINITY;
        int32_t best_i = -1;
        for (uint32_t i = tid; i < total; i += 256u) {
            const uint32_t tk = fonte.token(i);
            if (int32_t(tk) == draft_id) continue;
            const float z = logits[tk];
            if (chave_ord_u32_amostragem(z) < limiar_final) continue;
            const float u = philox_u01(param.seed, pos_abs, 4u, tk);
            const float g = -logf(-logf(u));
            const float sc = (z - max_z) * inv_t + g;
            if (sc > best_s || (sc == best_s && (best_i < 0 || int32_t(tk) < best_i))) {
                best_s = sc;
                best_i = int32_t(tk);
            }
        }
        const int32_t corr = reduzir_max_cta_256(best_s, best_i, lds_v, lds_id);
        return (corr >= 0) ? corr : draft_id;
    }

    // Caso 2: amostragem livre no núcleo `S` via Gumbel-Max exato (`canal = 0`).
    float best_s = -INFINITY;
    int32_t best_i = -1;
    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t tk = fonte.token(i);
        const float z = logits[tk];
        if (chave_ord_u32_amostragem(z) < limiar_final) continue;
        const float u = philox_u01(param.seed, pos_abs, 0u, tk);
        const float g = -logf(-logf(u));
        const float sc = (z - max_z) * inv_t + g;
        if (sc > best_s || (sc == best_s && (best_i < 0 || int32_t(tk) < best_i))) {
            best_s = sc;
            best_i = int32_t(tk);
        }
    }
    const int32_t escolhido = reduzir_max_cta_256(best_s, best_i, lds_v, lds_id);
    return (escolhido >= 0) ? escolhido : argmax_id;
}

/**
 * `amostrar_nucleo_m16` sobre o vocabulário inteiro.
 *
 * @param logits ponteiro FP32 `[vocab]` dos logits da posição
 * @param vocab tamanho do vocabulário
 * @param param parâmetros de amostragem (`inv_temp`, `top_p`, `top_k`, `seed`)
 * @param pos_abs posição absoluta deste token na sequência
 * @param draft_id `< 0` para amostragem livre; `>= 0` para rejection sampling contra `draft_id`
 * @return int32_t token escolhido (`0..vocab-1`), ou `-1` se qualquer logit não for finito
 */
__device__ inline int32_t amostrar_linha_nucleo_m16(const float* __restrict__ logits, uint32_t vocab,
                                                    const ParamAmostragemDev& param, uint64_t pos_abs,
                                                    int32_t draft_id) {
    return amostrar_nucleo_m16(FonteVocabulario{logits, vocab}, param, pos_abs, draft_id);
}

/**
 * Amostra 1 token de `logits[vocab]` e grava em `*token_out` (`Grid(1) × Block(256)`).
 *
 * @param logits ponteiro device FP32 `[vocab]`
 * @param vocab tamanho do vocabulário
 * @param param parâmetros de amostragem (`pos_base` = posição absoluta do token)
 * @param token_out destino device `int32_t[1]` (`-1` em não-finito)
 * @return void
 */
static __global__ void __launch_bounds__(256) amostrar_vocab_unico_m16(const float* __restrict__ logits,
                                                                uint32_t vocab,
                                                                ParamAmostragemDev param,
                                                                int32_t* __restrict__ token_out) {
    const int32_t tok = amostrar_linha_nucleo_m16(logits, vocab, param, param.pos_base, -1);
    if (threadIdx.x == 0u) token_out[0] = tok;
}

#endif  // __HIPCC__

}  // namespace megakernel::amostragem
