/**
 * Sintetização nativa em memória dos descritores de formas e estados por vaga dos modelos Qwen (`Qwen3.8-Flash-Next` e
 * `Qwen4-35B-A3B`) diretamente a partir de `dimensoes_modelo.h` e `Plano`, eliminando a dependência de arquivos
 * `.mkg1`, `.tsv` e `plano-j*.tsv` em disco.
 *
 * Responsabilidades:
 * - construir os vetores `std::vector<Ligacao>` das formas B1 (`decode-m1`, `verify-m4`, `draft-passo-m1`,
 *   `publicar-m4`, `draft-passo-m1x3-podada`, `draft-passo-m1x3-r{1..3}` e `redraft-m<M>`) e suas justaposições
 *   `J2`/`J3`/`J4` diretamente de `dimensoes_modelo.h`, `Plano` e `(contexto, S, cap, vocab_podado)`;
 * - calcular sob demanda as 32 frequências NTK-by-parts e a escala de temperatura `mscale^2` do YaRN opt-in (para
 *   extensão 262k → 512k no `Qwen3.8-Flash-Next`, preservando `δ = 0` quando `yarn_fator == 1.0`);
 * - oferecer a mesma interface de `Ligacao` já consumida pelos executores nativos `hipGraph_t`
 *   (`ExecutorVerifyLoteHIP`, `ExecutorDraftLoteHIP`, `ExecutorPublicarLoteHIP`, `ExecutorPrefillGrandeHIP`,
 *   `ExecutorDraftPrefillBlocoHIP`, `ExecutorAdaptativoB1HIP`, `ArvorePrefixoRadixHIP`, `LacoServeMTP`,
 *   `CoordenadorLote`), com zero buffers temporários mortos de `.mkg1`.
 *
 * @package megakernel.host_win
 * @llmdoc Portável Windows/Linux (C++20, sem HIP). Nenhuma leitura de `.mkg1`/`.tsv` em disco. Os nomes, tipos e
 *   tamanhos respeitam bit a bit o contrato validado contra `b1-65536` e `batch-65536`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "../native/gfx1151/dimensoes_modelo.h"
#include "leiaute_pesos.h"

namespace megakernel::host_win {

/** Descritor em memória de um buffer de uma forma nativa dos modelos Qwen. */
struct BufferManifesto {
    uint32_t id = 0;
    std::string nome, dtype, categoria;
    uint64_t elementos = 0;
};

/** Ligação de um buffer de forma nativa a um banco de pesos do `Plano` ou a um banco próprio da vaga. */
struct Ligacao {
    uint32_t buffer = 0;
    std::string nome, categoria, banco;  // banco: nome no plano (peso) ou "programa.<nome>" (próprio)
    uint32_t tipo = 0;                   // 1 F32, 2 BF16, 3 FP8, 4 I32, 5 I64
    uint64_t elementos = 0, bytes = 0;
    bool imutavel = false, proprio = false;
    int64_t banco_plano = -1;            // índice em Plano::bancos (peso)
};

/**
 * Largura em bytes e código `tipo` de um dtype de buffer nativo.
 *
 * @param dtype `f32`, `bf16`, `fp8`, `i32` ou `i64`
 * @param tipo recebe o código numérico do tipo
 * @return uint32_t bytes por elemento
 * @throws std::runtime_error dtype desconhecido
 * @llmdoc Mantém os mesmos códigos `1..5` consumidos por `modo_serve.h` e pelos executores HIP.
 */
inline uint32_t largura_dtype(const std::string& dtype, uint32_t& tipo) {
    if (dtype == "f32") { tipo = 1; return 4; }
    if (dtype == "bf16") { tipo = 2; return 2; }
    if (dtype == "fp8") { tipo = 3; return 1; }
    if (dtype == "i32") { tipo = 4; return 4; }
    if (dtype == "i64") { tipo = 5; return 8; }
    throw std::runtime_error("unknown buffer dtype: " + dtype);
}

/**
 * Liga os buffers sintetizados de uma forma aos bancos do plano (pesos) ou a bancos próprios (estado/entrada/temporário).
 *
 * @param p plano da carga do residente
 * @param m lista de buffers da forma
 * @return std::vector<Ligacao> na ordem dos ids
 * @throws std::runtime_error peso sem banco, tamanho ou dtype divergente, categoria desconhecida
 * @llmdoc Aceita automaticamente bancos densos MXFP4 (`U8_MXFP4_DENSA`/`E8M0_DENSA`) e MTP MoE MXFP4 quando ativos no plano.
 */
inline std::vector<Ligacao> ligar_programa(const Plano& p, const std::vector<BufferManifesto>& m) {
    std::vector<Ligacao> r;
    r.reserve(m.size());
    for (const auto& b : m) {
        Ligacao l;
        l.buffer = b.id; l.nome = b.nome; l.categoria = b.categoria; l.elementos = b.elementos;
        const uint32_t largura = largura_dtype(b.dtype, l.tipo);
        if (b.elementos > (UINT64_MAX - 255) / largura)
            throw std::runtime_error("buffer bytes are not representable with alignment: " + b.nome);
        l.bytes = b.elementos * largura;
        if (b.categoria == "peso") {
            l.banco = banco_do_binding(b.nome);
            const uint32_t i = p.exigir(l.banco);
            const auto& x = p.bancos[i];
            const bool mxfp4_densa_peso = p.gdn_mxfp4 && b.dtype == "fp8" && x.dtype == "U8_MXFP4_DENSA";
            const bool mxfp4_densa_escala = p.gdn_mxfp4 && b.dtype == "f32" && x.dtype == "E8M0_DENSA";
            const bool mxfp4_mtp_exp_peso = p.mtp_moe_mxfp4 && b.dtype == "fp8" && x.dtype == "U8_MXFP4" &&
                                            x.nome.rfind("mtp.moe.", 0) == 0;
            const bool mxfp4_mtp_exp_escala = p.mtp_moe_mxfp4 && b.dtype == "f32" && x.dtype == "E8M0" &&
                                              x.nome.rfind("mtp.moe.", 0) == 0;
            const bool dtype_ok = mxfp4_densa_peso || mxfp4_densa_escala || mxfp4_mtp_exp_peso || mxfp4_mtp_exp_escala ||
                (b.dtype == "fp8" && (x.dtype == "I8" || x.dtype == "U8_MXFP4" || x.dtype == "E8M0")) ||
                (b.dtype == "f32" && (x.dtype == "F32" || x.dtype == "F32_ESCALA")) || (b.dtype == "bf16" && x.dtype == "BF16") ||
                (b.dtype == "i64" && x.dtype == "I64");
            if (!dtype_ok) throw std::runtime_error("weight " + b.nome + " (" + b.dtype + ") in bank " + x.nome + " (" + x.dtype + ")");
            if (mxfp4_densa_peso) {
                const uint64_t bytes_reais = l.bytes / 2u;
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if ((l.bytes & 1u) != 0u || bytes_reais == 0u || esperado != x.bytes)
                    throw std::runtime_error("dense MXFP4 weight " + b.nome + " with " + std::to_string(l.bytes) +
                                             " original B in bank " + x.nome + " of " + std::to_string(x.bytes) + " B");
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if (mxfp4_densa_escala) {
                const std::string prefixo = "[" + std::to_string(l.elementos) + ", ";
                uint64_t grupos_k = 0;
                bool forma_ok = l.elementos > 0 && x.forma.size() > prefixo.size() + 1 &&
                                x.forma.compare(0, prefixo.size(), prefixo) == 0 && x.forma.back() == ']';
                if (forma_ok) {
                    const std::string meio = x.forma.substr(prefixo.size(), x.forma.size() - prefixo.size() - 1);
                    forma_ok = !meio.empty() && std::all_of(meio.begin(), meio.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
                    if (forma_ok) grupos_k = std::stoull(meio);
                }
                if (!forma_ok || grupos_k == 0 || l.elementos > (UINT64_MAX - 255u) / grupos_k)
                    throw std::runtime_error("incompatible dense MXFP4 scale in " + b.nome + " (bank shape " + x.forma + ")");
                const uint64_t bytes_reais = l.elementos * grupos_k;
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if (esperado != x.bytes)
                    throw std::runtime_error("dense MXFP4 scale " + b.nome + " expected " + std::to_string(esperado) +
                                             " B in bank " + x.nome + " of " + std::to_string(x.bytes) + " B");
                l.tipo = 3;
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if (mxfp4_mtp_exp_peso) {
                const uint64_t bytes_reais = l.bytes / 2u;
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if ((l.bytes & 1u) != 0u || bytes_reais == 0u || esperado != x.bytes)
                    throw std::runtime_error("MTP MoE MXFP4 weight " + b.nome + " with " + std::to_string(l.bytes) +
                                             " original B in bank " + x.nome + " of " + std::to_string(x.bytes) + " B");
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if (mxfp4_mtp_exp_escala) {
                const uint64_t k_exp = (x.nome.find(".down.") != std::string::npos)
                    ? uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO)
                    : uint64_t(dimensoes_modelo::OCULTO);
                const uint64_t bytes_reais = l.elementos * (k_exp / 32u);
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if (esperado != x.bytes)
                    throw std::runtime_error("MTP MoE MXFP4 scale " + b.nome + " expected " + std::to_string(esperado) +
                                             " B in bank " + x.nome + " of " + std::to_string(x.bytes) + " B");
                l.tipo = 3;
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if ((l.bytes + 255) / 256 * 256 != x.bytes) {
                throw std::runtime_error("weight " + b.nome + " with " + std::to_string(l.bytes) + " B in bank " + x.nome + " of " + std::to_string(x.bytes) + " B");
            }
            l.banco_plano = i; l.imutavel = true;
        } else if (b.categoria == "estado" || b.categoria == "temporario" || b.categoria == "entrada") {
            l.banco = "programa." + b.nome; l.proprio = true; l.imutavel = b.categoria == "entrada";
        } else {
            throw std::runtime_error("unknown category in shape descriptor: " + b.categoria);
        }
        r.push_back(l);
    }
    return r;
}

/** Controle do passo da recorrência da GDN de uma requisição: `{ini, w, modo, p}`. */
using ControleGDN = std::array<int32_t, 4>;

constexpr int32_t GDN_ANEL = 8, GDN_CAP_MAX = 16;

/**
 * Controle que o host grava antes do passo da recorrência GDN.
 *
 * @param ini início dos registros válidos (`0..CAP-1`)
 * @param w registros válidos
 * @param p início do histórico da conv no anel de 8
 * @param T tokens do passo
 * @param cap capacidade `CAP` do anel
 * @return ControleGDN `{ini, w, modo, p}`
 * @throws std::runtime_error estado fora das faixas ou `CAP < 2T` no decode
 * @llmdoc `modo = 2` se `T > 4` (prefill); senão `modo = 1` se `w + 2T > CAP`, `modo = 0` nos demais casos.
 */
inline ControleGDN controle_gdn_antes(int32_t ini, int32_t w, int32_t p, int32_t T, int32_t cap) {
    if (!(0 <= ini && ini < cap && 0 <= w && w <= cap && 0 <= p && p < GDN_ANEL && cap <= GDN_CAP_MAX))
        throw std::runtime_error("GDN control outside the ranges: ini=" + std::to_string(ini) + " w=" + std::to_string(w) + " p=" + std::to_string(p));
    if (T > 4) return {ini, w, 2, p};
    if (cap < 2 * T) throw std::runtime_error("CAP=" + std::to_string(cap) + " < 2T in decode");
    return {ini, w, w + 2 * T > cap ? 1 : 0, p};
}

/**
 * Estado `{ini, w, p}` depois do passo da recorrência GDN com `aceitos` tokens.
 *
 * @param c controle gravado antes do passo
 * @param aceitos tokens aceitos (`1..T`; `T` no prefill)
 * @param T tokens do passo
 * @param cap capacidade `CAP` do anel
 * @return std::array<int32_t, 3> `{ini, w, p}`
 * @throws std::runtime_error `aceitos` fora de `1..T`
 * @llmdoc Atualiza o cursor do anel de checkpoints e do histórico da conv1d.
 */
inline std::array<int32_t, 3> controle_gdn_depois(const ControleGDN& c, int32_t aceitos, int32_t T, int32_t cap) {
    if (aceitos < 1 || aceitos > T) throw std::runtime_error("aceitos=" + std::to_string(aceitos) + " outside 1.." + std::to_string(T));
    const int32_t ini = c[0], w = c[1], modo = c[2], p = c[3];
    if (modo == 2) return {0, 0, (p + 3) % GDN_ANEL};
    if (modo == 1) return {(ini + w) % cap, aceitos, (p + aceitos) % GDN_ANEL};
    return {ini, w + aceitos, (p + aceitos) % GDN_ANEL};
}

/** Controles de todas as camadas GDN da forma (um por buffer `.controle`, `B` requisições). */
struct ControlesGDN {
    struct Camada { uint32_t buffer = 0; std::vector<std::array<int32_t, 3>> estado; std::vector<ControleGDN> atual; };
    std::vector<Camada> camadas;
    int32_t T = 1, cap = 8;

    /**
     * Acha os buffers de controle (`I32 [B][4]`, nome terminado em `.controle`) e zera o estado.
     *
     * @param ligacoes ligações da forma
     * @param tokens `T` do passo
     * @param capacidade `CAP` da recorrência
     * @return void
     * @throws std::runtime_error controle com elementos fora de múltiplo de 4
     * @llmdoc Preparado uma vez por forma no início da troca e zerado a cada nova requisição.
     */
    void preparar(const std::vector<Ligacao>& ligacoes, int32_t tokens, int32_t capacidade) {
        T = tokens; cap = capacidade; camadas.clear();
        for (const auto& l : ligacoes) {
            const std::string suf = ".controle";
            if (l.nome.size() < suf.size() || l.nome.compare(l.nome.size() - suf.size(), suf.size(), suf)) continue;
            if (l.tipo != 4 || l.elementos % 4 || l.categoria != "entrada") throw std::runtime_error("GDN control outside I32 [B][4]: " + l.nome);
            Camada c; c.buffer = l.buffer; c.estado.assign(size_t(l.elementos / 4), {0, 0, 0});
            camadas.push_back(c);
        }
    }

    /**
     * Calcula o controle de cada camada para o passo antes do lançamento.
     *
     * @return void
     * @llmdoc `atual` fica inalterado até o próximo `antes`; `depois` apenas o lê.
     */
    void antes() {
        for (auto& c : camadas) {
            c.atual.clear();
            for (const auto& e : c.estado) c.atual.push_back(controle_gdn_antes(e[0], e[1], e[2], T, cap));
        }
    }

    /**
     * Avança o estado com os tokens aceitos de cada requisição.
     *
     * @param aceitos tokens aceitos por requisição
     * @return void
     * @throws std::runtime_error tamanho divergente
     * @llmdoc Todas as camadas GDN aceitam o mesmo número de tokens na mesma sequência.
     */
    void depois(const std::vector<int32_t>& aceitos) {
        for (auto& c : camadas) {
            if (aceitos.size() != c.estado.size()) throw std::runtime_error("aceitos with another request count");
            for (size_t b = 0; b < c.estado.size(); ++b) c.estado[b] = controle_gdn_depois(c.atual[b], aceitos[b], T, cap);
        }
    }
};

/**
 * Calcula as 32 frequências inversas do RoPE com escalonamento NTK-by-parts YaRN (padrão Qwen / HuggingFace).
 *
 * @param fator fator de extensão de contexto (> 1.0, ex.: `2.0` para 262k → 512k)
 * @param contexto_orig `original_max_position_embeddings` do checkpoint (ex.: `262144`)
 * @param rotary dimensões rotacionadas (`64`)
 * @param theta `rope_theta` (`1e7`)
 * @param beta_fast parâmetro NTK-by-parts (`32.0`)
 * @param beta_slow parâmetro NTK-by-parts (`1.0`)
 * @return std::vector<float> `rotary / 2` frequências inversas ajustadas em FP32
 * @throws std::invalid_argument se `fator <= 1.0` ou dimensões inválidas
 * @llmdoc Quando `fator == 1.0` o chamador mantém `global.rope_freq` original do residente (δ = 0 bit-exato).
 */
inline std::vector<float> calcular_frequencias_yarn_qwen(double fator,
                                                         uint32_t contexto_orig = 262144u,
                                                         uint32_t rotary = 64u,
                                                         double theta = 1e7,
                                                         double beta_fast = 32.0,
                                                         double beta_slow = 1.0) {
    if (!(fator > 1.0 && fator <= 16.0) || contexto_orig < 4096u || rotary != 64u || !(theta > 1.0)) {
        throw std::invalid_argument("calcular_frequencias_yarn_qwen: invalid YaRN parameters");
    }
    const auto base_f32 = frequencias_rope(rotary, theta);
    constexpr double TWO_PI = 6.28318530717958647692;
    const auto achar_dim = [&](double num_rot) -> double {
        return (double(rotary) * std::log(double(contexto_orig) / (num_rot * TWO_PI))) / (2.0 * std::log(theta));
    };
    const double low = std::max(std::floor(achar_dim(beta_fast)), 0.0);
    const double high = std::min(std::ceil(achar_dim(beta_slow)), double(rotary) - 1.0);
    const double denom = (low == high) ? 0.001 : (high - low);

    std::vector<float> out(rotary / 2u);
    for (uint32_t i = 0u; i < rotary / 2u; ++i) {
        const double inv_extrap = double(base_f32[i]);
        const double inv_interp = inv_extrap / fator;
        const double rampa = std::clamp((double(i) - low) / denom, 0.0, 1.0);
        const double fator_extrap = 1.0 - rampa;
        out[i] = static_cast<float>(inv_interp * (1.0 - fator_extrap) + inv_extrap * fator_extrap);
    }
    return out;
}

/**
 * Calcula o fator de atenção YaRN (`attention_factor = 0.1 * ln(fator) + 1.0`, padrão Qwen/HuggingFace) aplicado
 * exclusivamente a `cos`/`sin` das dimensões rotacionadas (`[0, ROTARY)`) em `ParamPreparar::mscale_yarn`.
 *
 * @param fator fator YaRN (`1.0` = desligado, retorna `1.0f` para preservar o caminho nativo `δ = 0` bit a bit)
 * @return float `mscale` pronto para `ParamPreparar::mscale_yarn` (`1.0f` quando YaRN inativo)
 * @throws std::invalid_argument se `fator < 1.0` ou `> 16.0`
 */
inline float mscale_yarn_qwen(double fator) {
    if (fator == 1.0) return 1.0f;
    if (!(fator > 1.0 && fator <= 16.0)) {
        throw std::invalid_argument("mscale_yarn_qwen: factor must be in [1.0, 16.0]");
    }
    return static_cast<float>(0.1 * std::log(fator) + 1.0);
}

/**
 * Formata o prefixo canônico de camada `L00`..`L47`.
 *
 * @param c índice da camada (0..CAMADAS-1)
 * @return std::string `"L%02d"`
 */
inline std::string prefixo_camada_qwen(int c) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "L%02d", c);
    return std::string(buf);
}

/**
 * Anexa um registro `BufferManifesto` com `id` sequencial automático.
 *
 * @param man vetor destino
 * @param nome nome canônico do buffer
 * @param dtype `"f32"`, `"bf16"`, `"fp8"`, `"i32"` ou `"i64"`
 * @param categoria `"peso"`, `"estado"`, `"entrada"` ou `"temporario"`
 * @param elementos quantidade lógica de elementos
 * @return void
 */
inline void adicionar_buf_manifesto(std::vector<BufferManifesto>& man,
                                    std::string nome,
                                    const char* dtype,
                                    const char* categoria,
                                    uint64_t elementos) {
    BufferManifesto b;
    b.id = uint32_t(man.size());
    b.nome = std::move(nome);
    b.dtype = dtype;
    b.categoria = categoria;
    b.elementos = elementos;
    man.push_back(std::move(b));
}

/**
 * Descobre o dtype (`"bf16"` ou `"f32"`) de uma norma flexível do MTP no `Plano`.
 *
 * @param plano plano de pesos carregado pelo residente
 * @param nome nome lógico do binding (ex.: `"mtp.pre_fc_norm_embedding"`)
 * @return const char* `"f32"` se o banco no plano for `F32`, senão `"bf16"`
 */
inline const char* dtype_norma_mtp_no_plano(const Plano& plano, const std::string& nome) {
    const uint32_t ib = plano.exigir(banco_do_binding(nome));
    return (plano.bancos[ib].dtype == "F32") ? "f32" : "bf16";
}

/**
 * Anexa os 5 pesos de uma conexão Hyper-Connection (`norma_hc`, `hc_down`, `hc_up`).
 *
 * @param man manifesto destino
 * @param pref prefixo (ex.: `"L00.hc_attn"`, `"global.hc_final"`, `"mtp.hc_attn"`)
 * @param linhas_baixo `HC_LINHAS_BAIXO` (camadas/MTP) ou `HC_POSTO` (hc_final)
 * @return void
 */
inline void anexar_pesos_hc_manifesto(std::vector<BufferManifesto>& man,
                                      const std::string& pref,
                                      uint64_t linhas_baixo) {
    using namespace dimensoes_modelo;
    adicionar_buf_manifesto(man, pref + ".norma_hc", "f32", "peso", HC_LARGURA);
    adicionar_buf_manifesto(man, pref + ".hc_down.peso", "fp8", "peso", linhas_baixo * HC_LARGURA);
    adicionar_buf_manifesto(man, pref + ".hc_down.escala", "f32", "peso", linhas_baixo);
    adicionar_buf_manifesto(man, pref + ".hc_up.peso", "fp8", "peso", uint64_t(HC_LARGURA) * HC_POSTO);
    adicionar_buf_manifesto(man, pref + ".hc_up.escala", "f32", "peso", HC_LARGURA);
}

/**
 * Anexa os 4 caches QSA de estado para uma camada alvo (`L<cc>.self_attn.w8a16.*`) ou MTP (`mtp.self_attn.w8a16.*`).
 *
 * @param man manifesto destino
 * @param pref prefixo (`"L03.self_attn.w8a16."` ou `"mtp.self_attn.w8a16."`)
 * @param contexto capacidade lógica em tokens (múltiplo de 16)
 * @return void
 */
inline void anexar_estados_qsa_manifesto(std::vector<BufferManifesto>& man,
                                         const std::string& pref,
                                         uint32_t contexto) {
    using namespace dimensoes_modelo;
    adicionar_buf_manifesto(man, pref + "k_cache", "bf16", "estado", uint64_t(contexto) * ATENCAO_DIM_KV);
    adicionar_buf_manifesto(man, pref + "v_cache", "bf16", "estado", uint64_t(contexto) * ATENCAO_DIM_KV);
    adicionar_buf_manifesto(man, pref + "raw_key_cache", "bf16", "estado", uint64_t(contexto) * INDEXADOR_DIM_CABECA);
    adicionar_buf_manifesto(man, pref + "compressed_key_cache", "bf16", "estado",
                            uint64_t(contexto / 4u) * INDEXADOR_DIM_CABECA);
}

/**
 * Anexa os pesos do prólogo + QSA do MTP (usados em `redraft-m<M>`, `draft-passo-m1`, `draft-passo-m1x3-*`).
 *
 * @param man manifesto destino
 * @param plano plano de pesos carregado
 * @param incluir_o_proj_e_moe verdadeiro para formas completas de draft; falso para `redraft-m<M>`
 * @return void
 */
inline void anexar_pesos_mtp_manifesto(std::vector<BufferManifesto>& man,
                                       const Plano& plano,
                                       bool incluir_o_proj_e_moe) {
    using namespace dimensoes_modelo;
    adicionar_buf_manifesto(man, "global.embed_tokens.peso", "fp8", "peso", uint64_t(VOCABULARIO) * OCULTO);
    adicionar_buf_manifesto(man, "global.embed_tokens.escala", "f32", "peso", VOCABULARIO);
    adicionar_buf_manifesto(man, "mtp.pre_fc_norm_embedding",
                            dtype_norma_mtp_no_plano(plano, "mtp.pre_fc_norm_embedding"), "peso", OCULTO);
    adicionar_buf_manifesto(man, "mtp.pre_fc_norm_hidden",
                            dtype_norma_mtp_no_plano(plano, "mtp.pre_fc_norm_hidden"), "peso", HC_LARGURA);
    adicionar_buf_manifesto(man, "mtp.fc_embedding.peso", "fp8", "peso", uint64_t(OCULTO) * OCULTO);
    adicionar_buf_manifesto(man, "mtp.fc_embedding.escala", "f32", "peso", OCULTO);
    adicionar_buf_manifesto(man, "mtp.fc_hidden.peso", "fp8", "peso", uint64_t(OCULTO) * OCULTO);
    adicionar_buf_manifesto(man, "mtp.fc_hidden.escala", "f32", "peso", OCULTO);
    anexar_pesos_hc_manifesto(man, "mtp.hc_attn", HC_LINHAS_BAIXO);
    adicionar_buf_manifesto(man, "mtp.qsa.entrada.peso", "fp8", "peso",
                            uint64_t(ATENCAO_LINHAS_ENTRADA) * OCULTO);
    adicionar_buf_manifesto(man, "mtp.qsa.entrada.escala", "f32", "peso", ATENCAO_LINHAS_ENTRADA);
    adicionar_buf_manifesto(man, "mtp.qsa.q_norm", "f32", "peso", ATENCAO_DIM_CABECA);
    adicionar_buf_manifesto(man, "mtp.qsa.k_norm", "f32", "peso", ATENCAO_DIM_CABECA);
    adicionar_buf_manifesto(man, "mtp.qsa.iq_norm", "f32", "peso", INDEXADOR_DIM_CABECA);
    adicionar_buf_manifesto(man, "mtp.qsa.ik_norm", "f32", "peso", INDEXADOR_DIM_CABECA);
    adicionar_buf_manifesto(man, "mtp.qsa.freq", "f32", "peso", 32u);
    if (!incluir_o_proj_e_moe) return;

    adicionar_buf_manifesto(man, "mtp.qsa.o_proj.peso", "fp8", "peso", uint64_t(OCULTO) * ATENCAO_DIM);
    adicionar_buf_manifesto(man, "mtp.qsa.o_proj.escala", "f32", "peso", OCULTO);
    anexar_pesos_hc_manifesto(man, "mtp.hc_mlp", HC_LINHAS_BAIXO);
    anexar_pesos_hc_manifesto(man, "mtp.hc_final", HC_POSTO);
    const uint64_t n_exp = uint64_t(EXPERTS + 1);
    const uint64_t banco_w = n_exp * MOE_INTERMEDIARIO * OCULTO;
    adicionar_buf_manifesto(man, "mtp.moe.router", "bf16", "peso", uint64_t(EXPERTS) * OCULTO);
    adicionar_buf_manifesto(man, "mtp.moe.shared_gate", "bf16", "peso", OCULTO);
    adicionar_buf_manifesto(man, "mtp.moe.gate.peso", "fp8", "peso", banco_w);
    adicionar_buf_manifesto(man, "mtp.moe.gate.escala", "f32", "peso", n_exp * MOE_INTERMEDIARIO);
    adicionar_buf_manifesto(man, "mtp.moe.up.peso", "fp8", "peso", banco_w);
    adicionar_buf_manifesto(man, "mtp.moe.up.escala", "f32", "peso", n_exp * MOE_INTERMEDIARIO);
    adicionar_buf_manifesto(man, "mtp.moe.down.peso", "fp8", "peso", banco_w);
    adicionar_buf_manifesto(man, "mtp.moe.down.escala", "f32", "peso", n_exp * OCULTO);
}

/**
 * Sintetiza o manifesto ligado de uma forma alvo (`decode-m1` com `M = 1` ou `verify-m4` com `M = 4`).
 *
 * @param plano plano de pesos do residente
 * @param M `1` (`decode-m1`) ou `4` (`verify-m4`)
 * @param contexto capacidade lógica da vaga em tokens (múltiplo de 16)
 * @param S_engram slots do nível quente Engram
 * @param cap capacidade do anel ReplaySSM da GDN (`16`)
 * @return std::vector<Ligacao> ligações completas, zero buffers temporários mortos
 */
inline std::vector<Ligacao> sintetizar_forma_alvo_qwen(const Plano& plano,
                                                       uint32_t M,
                                                       uint32_t contexto,
                                                       uint64_t S_engram,
                                                       int32_t cap) {
    using namespace dimensoes_modelo;
    std::vector<BufferManifesto> man;
    man.reserve(1400);

    // Entradas comuns do passo alvo
    adicionar_buf_manifesto(man, "global.token_entrada", "i32", "entrada", uint64_t(M) + 1u);
    adicionar_buf_manifesto(man, "global.token_entrada.i64", "i64", "entrada", M);
    adicionar_buf_manifesto(man, "global.engram.contexto", "i64", "entrada", 2u);
    adicionar_buf_manifesto(man, "global.engram.inicios", "i32", "entrada", 2u);
    adicionar_buf_manifesto(man, "global.engram.ids", "i64", "entrada", uint64_t(ENGRAM_CABECAS) * M);
    adicionar_buf_manifesto(man, "global.engram.slots", "i32", "entrada", uint64_t(ENGRAM_CABECAS) * M);
    adicionar_buf_manifesto(man, "global.engram.nivel_quente", "fp8", "entrada", S_engram * ENGRAM_LARGURA);
    adicionar_buf_manifesto(man, "global.engram.escala", "f32", "entrada", 1u);
    adicionar_buf_manifesto(man, "global.qsa.comprimentos", "i32", "entrada", M);
    adicionar_buf_manifesto(man, "global.qsa.tabela", "i32", "entrada", contexto / 16u);

    // Estado PLE + saídas/pontes do passo alvo
    adicionar_buf_manifesto(man, "L01.ple.ple_conv_state", "bf16", "estado", uint64_t(HC_LARGURA) * 9u);
    adicionar_buf_manifesto(man, "L01.ple.conv.entrada", "f32", "temporario", uint64_t(M) * HC_LARGURA);
    adicionar_buf_manifesto(man, "global.hyper_connection_mixer.hyper_input", "f32", "temporario",
                            uint64_t(M) * HC_LARGURA);
    adicionar_buf_manifesto(man, "global.argmax", "i32", "temporario", M);
    if (M == 4u) {
        adicionar_buf_manifesto(man, "mtp.tokens", "i32", "temporario", 4u);
        adicionar_buf_manifesto(man, "mtp.num_bonus", "i32", "temporario", 1u);
        adicionar_buf_manifesto(man, "mtp.proximo_token", "i32", "temporario", 1u);
    }

    // Pesos globais e PLE
    adicionar_buf_manifesto(man, "global.embed_tokens.peso", "fp8", "peso", uint64_t(VOCABULARIO) * OCULTO);
    adicionar_buf_manifesto(man, "global.embed_tokens.escala", "f32", "peso", VOCABULARIO);
    adicionar_buf_manifesto(man, "L01.ple.key_proj.peso", "fp8", "peso", uint64_t(HC_LARGURA) * OCULTO);
    adicionar_buf_manifesto(man, "L01.ple.key_proj.escala", "f32", "peso", HC_LARGURA);
    adicionar_buf_manifesto(man, "L01.ple.value_proj.peso", "fp8", "peso", uint64_t(OCULTO) * OCULTO);
    adicionar_buf_manifesto(man, "L01.ple.value_proj.escala", "f32", "peso", OCULTO);
    adicionar_buf_manifesto(man, "L01.ple.norm_key", "bf16", "peso", HC_LARGURA);
    adicionar_buf_manifesto(man, "L01.ple.norm_query", "bf16", "peso", HC_LARGURA);
    adicionar_buf_manifesto(man, "L01.ple.norm_conv", "bf16", "peso", HC_LARGURA);
    adicionar_buf_manifesto(man, "L01.ple.conv1d", "bf16", "peso", uint64_t(HC_LARGURA) * 4u);

    constexpr uint64_t MOE_BANCO_W = uint64_t(MOE_LINHAS_ROTEADOR) * MOE_INTERMEDIARIO * OCULTO / 2u;
    constexpr uint64_t MOE_BANCO_S = uint64_t(MOE_LINHAS_ROTEADOR) * MOE_INTERMEDIARIO * OCULTO / 32u;

    for (int c = 0; c < CAMADAS; ++c) {
        const std::string L = prefixo_camada_qwen(c);
        const bool eh_qsa = ((c + 1) % INTERVALO_ATENCAO == 0);
        anexar_pesos_hc_manifesto(man, L + ".hc_attn", HC_LINHAS_BAIXO);
        anexar_pesos_hc_manifesto(man, L + ".hc_mlp", HC_LINHAS_BAIXO);
        adicionar_buf_manifesto(man, L + ".mlp.w4a16.trabalho", "f32", "estado",
                                64ull * uint64_t(MOE_LINHAS_ROTEADOR));
        if (eh_qsa) {
            anexar_estados_qsa_manifesto(man, L + ".self_attn.w8a16.", contexto);
            adicionar_buf_manifesto(man, L + ".qsa.entrada.peso", "fp8", "peso",
                                    uint64_t(ATENCAO_LINHAS_ENTRADA) * OCULTO);
            adicionar_buf_manifesto(man, L + ".qsa.entrada.escala", "f32", "peso", ATENCAO_LINHAS_ENTRADA);
            adicionar_buf_manifesto(man, L + ".qsa.o_proj.peso", "fp8", "peso", uint64_t(OCULTO) * ATENCAO_DIM);
            adicionar_buf_manifesto(man, L + ".qsa.o_proj.escala", "f32", "peso", OCULTO);
            adicionar_buf_manifesto(man, L + ".qsa.q_norm", "f32", "peso", ATENCAO_DIM_CABECA);
            adicionar_buf_manifesto(man, L + ".qsa.k_norm", "f32", "peso", ATENCAO_DIM_CABECA);
            adicionar_buf_manifesto(man, L + ".qsa.iq_norm", "f32", "peso", INDEXADOR_DIM_CABECA);
            adicionar_buf_manifesto(man, L + ".qsa.ik_norm", "f32", "peso", INDEXADOR_DIM_CABECA);
            adicionar_buf_manifesto(man, L + ".qsa.freq", "f32", "peso", 32u);
        } else {
            adicionar_buf_manifesto(man, L + ".gdn.controle", "i32", "entrada", 4u);
            adicionar_buf_manifesto(man, L + ".linear_attn.rec.anel", "f32", "estado",
                                    uint64_t(GDN_CANAIS_CONV) * 8u);
            adicionar_buf_manifesto(man, L + ".linear_attn.rec.registros_k", "f32", "estado",
                                    uint64_t(GDN_CABECAS_QK) * uint64_t(cap) * GDN_DIM_CABECA);
            adicionar_buf_manifesto(man, L + ".linear_attn.rec.checkpoint", "f32", "estado",
                                    uint64_t(GDN_CABECAS_V) * 4u * GDN_DIM_CABECA * 32u);
            adicionar_buf_manifesto(man, L + ".linear_attn.rec.erro", "f32", "estado",
                                    uint64_t(GDN_CABECAS_V) * 4u * uint64_t(cap) * 32u);
            adicionar_buf_manifesto(man, L + ".linear_attn.rec.decaimento", "f32", "estado",
                                    uint64_t(GDN_CABECAS_V) * 4u * uint64_t(cap));
            adicionar_buf_manifesto(man, L + ".gdn.in_proj.peso", "fp8", "peso",
                                    uint64_t(GDN_LINHAS_ENTRADA) * OCULTO);
            adicionar_buf_manifesto(man, L + ".gdn.in_proj.escala", "f32", "peso", GDN_LINHAS_ENTRADA);
            adicionar_buf_manifesto(man, L + ".gdn.out_proj.peso", "fp8", "peso", uint64_t(OCULTO) * GDN_DIM_V);
            adicionar_buf_manifesto(man, L + ".gdn.out_proj.escala", "f32", "peso", OCULTO);
            adicionar_buf_manifesto(man, L + ".gdn.conv_w", "f32", "peso", uint64_t(GDN_CANAIS_CONV) * 4u);
            adicionar_buf_manifesto(man, L + ".gdn.a_log", "f32", "peso", GDN_CABECAS_V);
            adicionar_buf_manifesto(man, L + ".gdn.dt_bias", "f32", "peso", GDN_CABECAS_V);
            adicionar_buf_manifesto(man, L + ".gdn.norma", "f32", "peso", GDN_DIM_CABECA);
        }
        adicionar_buf_manifesto(man, L + ".moe.router", "bf16", "peso", uint64_t(EXPERTS) * OCULTO);
        adicionar_buf_manifesto(man, L + ".moe.shared_gate", "bf16", "peso", OCULTO);
        adicionar_buf_manifesto(man, L + ".moe.gw", "fp8", "peso", MOE_BANCO_W);
        adicionar_buf_manifesto(man, L + ".moe.gs", "fp8", "peso", MOE_BANCO_S);
        adicionar_buf_manifesto(man, L + ".moe.uw", "fp8", "peso", MOE_BANCO_W);
        adicionar_buf_manifesto(man, L + ".moe.us", "fp8", "peso", MOE_BANCO_S);
        adicionar_buf_manifesto(man, L + ".moe.dw", "fp8", "peso", MOE_BANCO_W);
        adicionar_buf_manifesto(man, L + ".moe.ds", "fp8", "peso", MOE_BANCO_S);
    }

    anexar_pesos_hc_manifesto(man, "global.hc_final", HC_POSTO);
    adicionar_buf_manifesto(man, "global.lm_head.peso", "fp8", "peso", uint64_t(VOCABULARIO) * OCULTO);
    adicionar_buf_manifesto(man, "global.lm_head.escala", "f32", "peso", VOCABULARIO);
    return ligar_programa(plano, man);
}

/**
 * Sintetiza o manifesto ligado de `publicar-m4` (vista do verify que avança `L01.ple.ple_conv_state`).
 *
 * @param plano plano de pesos (não lê pesos)
 * @return std::vector<Ligacao>
 */
inline std::vector<Ligacao> sintetizar_forma_publicar_qwen(const Plano& plano) {
    using namespace dimensoes_modelo;
    std::vector<BufferManifesto> man;
    adicionar_buf_manifesto(man, "L01.ple.conv.entrada", "f32", "temporario", 4ull * HC_LARGURA);
    adicionar_buf_manifesto(man, "L01.ple.ple_conv_state", "bf16", "estado", uint64_t(HC_LARGURA) * 9u);
    adicionar_buf_manifesto(man, "mtp.num_bonus", "i32", "temporario", 1u);
    return ligar_programa(plano, man);
}

/**
 * Sintetiza o manifesto ligado de `draft-passo-m1` (dono dos 4 caches QSA do MTP).
 *
 * @param plano plano de pesos do residente
 * @param contexto capacidade lógica da vaga em tokens
 * @return std::vector<Ligacao>
 */
inline std::vector<Ligacao> sintetizar_forma_draft_m1_qwen(const Plano& plano, uint32_t contexto) {
    using namespace dimensoes_modelo;
    std::vector<BufferManifesto> man;
    adicionar_buf_manifesto(man, "global.argmax", "i32", "entrada", 1u);
    adicionar_buf_manifesto(man, "global.hyper_connection_mixer.hyper_input", "f32", "entrada", HC_LARGURA);
    adicionar_buf_manifesto(man, "global.qsa.tabela", "i32", "entrada", contexto / 16u);
    adicionar_buf_manifesto(man, "global.draft.d1.qsa.comprimentos", "i32", "entrada", 1u);
    anexar_estados_qsa_manifesto(man, "mtp.self_attn.w8a16.", contexto);
    adicionar_buf_manifesto(man, "global.draft.d1", "i32", "temporario", 1u);
    adicionar_buf_manifesto(man, "global.draft.d1.mtp.hyper_connection_mixer.hyper_input", "f32", "temporario",
                            HC_LARGURA);
    anexar_pesos_mtp_manifesto(man, plano, true);
    return ligar_programa(plano, man);
}

/**
 * Sintetiza o manifesto ligado de `draft-passo-m1x3-podada` (`R = 0`) ou `draft-passo-m1x3-r<R>` (`R = 1..3`).
 *
 * @param plano plano de pesos do residente
 * @param contexto capacidade lógica da vaga em tokens
 * @param vocab_podado linhas da cabeça podada (ex.: `69760` ou `36992`)
 * @param R linhas de re-draft fundido (`0..3`)
 * @return std::vector<Ligacao>
 */
inline std::vector<Ligacao> sintetizar_forma_draft_unido_qwen(const Plano& plano,
                                                              uint32_t contexto,
                                                              uint64_t vocab_podado,
                                                              uint32_t R) {
    using namespace dimensoes_modelo;
    std::vector<BufferManifesto> man;
    adicionar_buf_manifesto(man, "global.argmax", "i32", "entrada", 1u);
    adicionar_buf_manifesto(man, "global.hyper_connection_mixer.hyper_input", "f32", "entrada", HC_LARGURA);
    adicionar_buf_manifesto(man, "global.qsa.tabela", "i32", "entrada", contexto / 16u);
    adicionar_buf_manifesto(man, "global.draft.d1.qsa.comprimentos", "i32", "entrada", 1u);
    adicionar_buf_manifesto(man, "global.draft.d2.qsa.comprimentos", "i32", "entrada", 1u);
    adicionar_buf_manifesto(man, "global.draft.d3.qsa.comprimentos", "i32", "entrada", 1u);
    if (R > 0u) {
        adicionar_buf_manifesto(man, "global.redraft.argmax", "i32", "entrada", R);
        adicionar_buf_manifesto(man, "global.redraft.hyper_input", "f32", "entrada", uint64_t(R) * HC_LARGURA);
        adicionar_buf_manifesto(man, "global.redraft.qsa.comprimentos", "i32", "entrada", R);
    }
    if (vocab_podado > 0u) {
        adicionar_buf_manifesto(man, "global.draft.cabeca_podada.peso", "fp8", "entrada", vocab_podado * OCULTO);
        adicionar_buf_manifesto(man, "global.draft.cabeca_podada.escala", "f32", "entrada", vocab_podado);
        adicionar_buf_manifesto(man, "global.draft.cabeca_podada.mapa", "i32", "entrada", vocab_podado);
    }
    anexar_estados_qsa_manifesto(man, "mtp.self_attn.w8a16.", contexto);
    adicionar_buf_manifesto(man, "global.draft.d1", "i32", "temporario", 1u);
    adicionar_buf_manifesto(man, "global.draft.d2", "i32", "temporario", 1u);
    adicionar_buf_manifesto(man, "global.draft.d3", "i32", "temporario", 1u);
    anexar_pesos_mtp_manifesto(man, plano, true);
    return ligar_programa(plano, man);
}

/**
 * Sintetiza o manifesto ligado de `redraft-m<M>` (`M = 1..8`, `16`, `32`, `64`).
 *
 * @param plano plano de pesos do residente
 * @param contexto capacidade lógica da vaga em tokens
 * @param M linhas da forma de re-draft
 * @return std::vector<Ligacao>
 */
inline std::vector<Ligacao> sintetizar_forma_redraft_qwen(const Plano& plano, uint32_t contexto, uint32_t M) {
    using namespace dimensoes_modelo;
    std::vector<BufferManifesto> man;
    adicionar_buf_manifesto(man, "global.argmax", "i32", "entrada", M);
    adicionar_buf_manifesto(man, "global.hyper_connection_mixer.hyper_input", "f32", "entrada",
                            uint64_t(M) * HC_LARGURA);
    adicionar_buf_manifesto(man, "global.draft.d1.qsa.comprimentos", "i32", "entrada", M);
    adicionar_buf_manifesto(man, "global.qsa.tabela", "i32", "entrada", contexto / 16u);
    anexar_estados_qsa_manifesto(man, "mtp.self_attn.w8a16.", contexto);
    anexar_pesos_mtp_manifesto(man, plano, false);
    return ligar_programa(plano, man);
}

/**
 * Deduz o número de linhas da cabeça podada (`vocab_podado`) a partir do arquivo `draft_selecao` (`ids.i32le`).
 *
 * @param caminho_selecao caminho do arquivo `ids.i32le` (vazio = sem cabeça podada)
 * @param cauda_texto verdadeiro quando `draft_selecao_texto=sim` (`+ 4224` linhas)
 * @return uint64_t `N` da cabeça podada (`69760`, `65536`, `36992`, `32768`, etc.) ou `0` sem seleção
 * @throws std::runtime_error se o arquivo não existir ou não for múltiplo de 4 bytes
 */
inline uint64_t inferir_vocab_podado_selecao(const std::string& caminho_selecao, bool cauda_texto) {
    if (caminho_selecao.empty()) return 0u;
    const auto arq = std::filesystem::path(caminho_selecao);
    if (!std::filesystem::is_regular_file(arq)) {
        throw std::runtime_error("draft_selecao file not found: " + caminho_selecao);
    }
    const uint64_t bytes = std::filesystem::file_size(arq);
    if (bytes == 0u || (bytes % 4u) != 0u) {
        throw std::runtime_error("invalid draft_selecao file size (not multiple of 4 B): " + caminho_selecao);
    }
    return (bytes / 4u) + (cauda_texto ? 4224ull : 0ull);
}

}  // namespace megakernel::host_win
