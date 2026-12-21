/**
 * Carregador nativo de checkpoints DFlash2 (`config.json` + `model.safetensors`) com quantização
 * online BF16 → MXFP4 W4A16 (`N16×K32` + E8M0) para `gfx1151` (Strix Halo).
 *
 * Responsabilidades:
 * - ler e validar `config.json` contra a geometria compilada de `contratos_dflash2.h` (fail-loud);
 * - analisar o cabeçalho de `model.safetensors` via `json_minimo.h` e validar todos os 81 tensores BF16;
 * - quantizar todas as matrizes lineares (`fc`, `qkv` fundido, `o`, `gate`, `up`, `down`, `conv_proj`,
 *   `seletor_h_proj`) no leiaute ladrilhado MXFP4 `N16×K32` compatível com `densa_w4a16_wmma_lote_m16`;
 * - manter `kv_ctx_mxfp4` como vista zero-copy sobre as linhas `[K; V]` de `qkv_mxfp4`;
 * - subir pesos MXFP4 e vetores/codebooks BF16 para VRAM HIP e liberar tudo no destrutor.
 *
 * @package megakernel.host_win
 * @llmdoc Sem dependências externas além de C++20 padrão, `json_minimo.h` e HIP. Não duplica `embed_tokens`
 *   nem `lm_head` do modelo alvo.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "json_minimo.h"
#include "../native/gfx1151/dflash2/contratos_dflash2.h"

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#endif

namespace megakernel::host_win {

/**
 * Converte um valor BF16 (`uint16_t`) para FP32 na CPU.
 *
 * @param b bits BF16
 * @return float valor FP32 exato
 * @llmdoc Auxiliar determinístico da quantização MXFP4 no host.
 */
inline float df2_host_bf16_para_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/**
 * Quantiza um valor normalizado `v` para o código E2M1 de 4 bits (OCP MXFP4, arredondamento ties-to-even, `+0.0` canônico).
 *
 * @param v valor já dividido pela escala E8M0 do bloco de 32 elementos
 * @return uint8_t nibble em `0..15` (bit 3 = sinal exceto em zero, onde `mag == 0` devolve sempre `0x0`)
 * @llmdoc Idêntico bit a bit a `quantizar_bf16_mxfp4_bloco32` (`leiaute_pesos.h`) e `quantizar_cabeca_draft_mxfp4_n16`
 *   (`draft_mxfp4_m16.h`): empates (`0,25`, `0,75`, `1,25`, `1,75`, `2,5`, `3,5`, `5,0`) arredondam para o código par
 *   e `-0,0` (`0x8`) é canonicalizado para `+0,0` (`0x0`).
 */
inline uint8_t quantizar_e2m1_nibble(float v) noexcept {
    const uint8_t sinal = (v < 0.0f) ? 8u : 0u;
    const float av = std::fabs(v);
    uint8_t mag = 7u;
    if (av <= 0.25f) mag = 0u;
    else if (av < 0.75f) mag = 1u;
    else if (av <= 1.25f) mag = 2u;
    else if (av < 1.75f) mag = 3u;
    else if (av <= 2.5f) mag = 4u;
    else if (av < 3.5f) mag = 5u;
    else if (av <= 5.0f) mag = 6u;
    return (mag == 0u) ? 0u : uint8_t(sinal | mag);
}

/**
 * Quantiza uma matriz BF16 row-major `[N, K]` para MXFP4 ladrilhado `N16×K32` + escalas E8M0.
 *
 * @param bf16 matriz fonte BF16 `[N * K]`
 * @param N número de linhas de saída (múltiplo de 16)
 * @param K número de colunas de entrada (múltiplo de 32)
 * @param dados_u4 saída `[N/16][K/32][16][16 B]`
 * @param escalas_e8m0 saída `[N/16][K/32][16 B]`
 * @return void
 * @throws std::runtime_error quando N não é múltiplo de 16, K não é múltiplo de 32 ou há peso BF16 não finito
 * @llmdoc Exatamente o leiaute consumido por `dflash2_gemm_mxfp4_bf16_w32` e `densa_w4a16_wmma_lote_m16`:
 *   recusa valores `NaN`/`Inf` fail-loud e extrai o expoente IEEE-754 de `max_abs` sem conversão `double -> int`
 *   fora de faixa, igual a `quantizar_bf16_mxfp4_bloco32`.
 */
inline void quantizar_bf16_para_mxfp4_n16k32(const uint16_t* bf16,
                                             int N,
                                             int K,
                                             std::vector<uint8_t>& dados_u4,
                                             std::vector<uint8_t>& escalas_e8m0) {
    if (!bf16 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0) {
        throw std::runtime_error("DFlash2 MXFP4: invalid dimensions (N must be a multiple of 16, K a multiple of 32)");
    }
    const size_t n_tiles = size_t(N / 16);
    const size_t n_grupos_k = size_t(K / 32);
    escalas_e8m0.assign(n_tiles * n_grupos_k * 16u, 0u);
    dados_u4.assign(n_tiles * n_grupos_k * 16u * 16u, 0u);

    for (size_t tile = 0; tile < n_tiles; ++tile) {
        for (size_t l16 = 0; l16 < 16u; ++l16) {
            const uint16_t* linha = bf16 + (tile * 16u + l16) * size_t(K);
            for (size_t g = 0; g < n_grupos_k; ++g) {
                float vals[32];
                float max_abs = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v = df2_host_bf16_para_f32(linha[g * 32u + size_t(j)]);
                    if (!std::isfinite(v)) {
                        throw std::runtime_error("DFlash2 MXFP4: non-finite BF16 weight cannot be quantized");
                    }
                    vals[j] = v;
                    const float a = std::fabs(v);
                    if (a > max_abs) max_abs = a;
                }
                uint8_t e8m0 = 0u;
                float inv_esc = 0.0f;
                if (max_abs > 0.0f) {
                    uint32_t bits_max = 0u;
                    std::memcpy(&bits_max, &max_abs, sizeof(uint32_t));
                    const int exp_max = int((bits_max >> 23) & 0xFFu) - 127;
                    const int exp_s = (max_abs > 6.0f * std::ldexp(1.0f, exp_max - 2)) ? (exp_max - 1) : (exp_max - 2);
                    const int exp_clamped = std::clamp(exp_s + 127, 0, 240);
                    e8m0 = uint8_t(exp_clamped);
                    inv_esc = std::ldexp(1.0f, 127 - exp_clamped);
                }
                const size_t idx_e = (tile * n_grupos_k + g) * 16u + l16;
                escalas_e8m0[idx_e] = e8m0;
                uint8_t* dst = dados_u4.data() + idx_e * 16u;
                for (int b = 0; b < 16; ++b) {
                    const uint8_t n0 = quantizar_e2m1_nibble(vals[2 * b] * inv_esc);
                    const uint8_t n1 = quantizar_e2m1_nibble(vals[2 * b + 1] * inv_esc);
                    dst[b] = uint8_t((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
                }
            }
        }
    }
}

/** Metadado de um tensor indexado em `model.safetensors`. */
struct EntradaSafetensorsDF2 {
    std::string dtype;
    std::vector<int64_t> forma;
    uint64_t ini = 0;
    uint64_t fim = 0;
};

/**
 * Lê e valida `config.json` de um diretório de checkpoint DFlash2 contra a geometria compilada.
 *
 * @param dir_checkpoint pasta contendo `config.json` e `model.safetensors`
 * @return void
 * @throws std::runtime_error quando o arquivo falta ou qualquer dimensão diverge do alvo compilado
 * @llmdoc Garante fail-loud antes de alocar qualquer byte de VRAM.
 */
inline void validar_config_dflash2(const std::filesystem::path& dir_checkpoint) {
    const auto arq = dir_checkpoint / "config.json";
    std::ifstream f(arq, std::ios::binary);
    if (!f) throw std::runtime_error("DFlash2: config.json missing in " + dir_checkpoint.string());
    const std::string texto((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto raiz = json::analisar(texto);

    auto achar = [&](const std::string& chave) -> const json::Valor* {
        if (raiz.tem("dflash_config") && raiz["dflash_config"].tem(chave)) return &raiz["dflash_config"][chave];
        if (raiz.tem(chave)) return &raiz[chave];
        return nullptr;
    };
    auto ler_int = [&](const std::string& chave) -> int64_t {
        if (const auto* v = achar(chave)) return v->inteiro();
        throw std::runtime_error("DFlash2 config.json: required key missing: " + chave);
    };

    const int64_t h = ler_int("hidden_size");
    const int64_t inter = ler_int("intermediate_size");
    const int64_t camadas = ler_int("num_hidden_layers");
    const int64_t n_q = ler_int("num_attention_heads");
    const int64_t n_kv = ler_int("num_key_value_heads");
    const auto* hd_val = achar("head_dim");
    const int64_t hd = (hd_val != nullptr) ? hd_val->inteiro() : (h / n_q);

    if (h != dflash2::OCULTO_DF2 || inter != dflash2::INTERMEDIARIA_DF2 || camadas != dflash2::CAMADAS_DF2 ||
        n_q != dflash2::CABECAS_Q_DF2 || n_kv != dflash2::CABECAS_KV_DF2 || hd != dflash2::HEAD_DIM_DF2) {
        throw std::runtime_error("DFlash2 config.json incompatible with the compiled model: H=" + std::to_string(h) +
                                 " I=" + std::to_string(inter) + " L=" + std::to_string(camadas) +
                                 " Q=" + std::to_string(n_q) + " KV=" + std::to_string(n_kv) +
                                 " head_dim=" + std::to_string(hd));
    }

    const int64_t blk = ler_int("block_size");
    const int64_t mask_id = ler_int("mask_token_id");
    if (blk != dflash2::BLOCO_T_DF2 || mask_id != dflash2::MASK_TOKEN_ID_DF2) {
        throw std::runtime_error("DFlash2 config.json incompatible: block_size=" + std::to_string(blk) +
                                 " mask_token_id=" + std::to_string(mask_id));
    }
    if (const auto* ck = achar("conv_kernel_size"); ck && ck->inteiro() != dflash2::CONV_K_DF2) {
        throw std::runtime_error("DFlash2 config.json: incompatible conv_kernel_size");
    }
    if (const auto* cg = achar("conv_group_size"); cg && cg->inteiro() != dflash2::CONV_GRUPO_DF2) {
        throw std::runtime_error("DFlash2 config.json: incompatible conv_group_size");
    }
    if (const auto* sr = achar("selector_rank"); sr && sr->inteiro() != dflash2::SELETOR_RANK_DF2) {
        throw std::runtime_error("DFlash2 config.json: incompatible selector_rank");
    }
    if (const auto* stk = achar("selector_top_k"); stk && stk->inteiro() != dflash2::SELETOR_TOPK_DF2) {
        throw std::runtime_error("DFlash2 config.json: incompatible selector_top_k");
    }
    if (const auto* sw = achar("sliding_window"); sw && sw->inteiro() != dflash2::JANELA_SWA_DF2) {
        throw std::runtime_error("DFlash2 config.json: incompatible sliding_window");
    }

    const auto* taps_val = achar("target_layer_ids");
    if (!taps_val || taps_val->tipo != json::Valor::Tipo::LISTA ||
        taps_val->lista.size() != size_t(dflash2::NUM_TAPS_DF2)) {
        throw std::runtime_error("DFlash2 config.json: target_layer_ids missing or with a mismatched size");
    }
    for (size_t i = 0; i < size_t(dflash2::NUM_TAPS_DF2); ++i) {
        if (taps_val->lista[i].inteiro() != int64_t(dflash2::CAMADAS_TAP_DF2[i])) {
            throw std::runtime_error("DFlash2 config.json: target_layer_ids[" + std::to_string(i) + "] incompatible");
        }
    }

    const json::Valor* rope_val = achar("rope_theta");
    if (!rope_val && raiz.tem("rope_parameters") && raiz["rope_parameters"].tem("rope_theta")) {
        rope_val = &raiz["rope_parameters"]["rope_theta"];
    }
    if (!rope_val || rope_val->tipo != json::Valor::Tipo::NUMERO ||
        std::fabs(rope_val->numero - double(dflash2::ROPE_THETA_DF2)) > 1.0) {
        throw std::runtime_error("DFlash2 config.json: rope_theta missing or incompatible with ROPE_THETA_DF2");
    }

    const json::Valor* causal_val = achar("block_causal");
    if (!causal_val) causal_val = achar("is_causal");
    if (!causal_val || causal_val->tipo != json::Valor::Tipo::BOOLEANO ||
        causal_val->booleano != dflash2::BLOCO_CAUSAL_DF2) {
        throw std::runtime_error("DFlash2 config.json: causal mode missing or incompatible with BLOCO_CAUSAL_DF2");
    }
}

/**
 * Índice leve do cabeçalho de `model.safetensors` para leitura sob demanda de cada tensor BF16.
 *
 * @llmdoc Não carrega o arquivo inteiro de 1,2 GB em RAM de uma vez: lê tensor por tensor e descarta o buffer
 *   BF16 logo após quantizar para MXFP4 e subir para a GPU.
 */
class LeitorSafetensorsDF2 {
public:
    /**
     * Abre `model.safetensors` e indexa todos os tensores do cabeçalho JSON.
     *
     * @param caminho caminho completo de `model.safetensors`
     * @throws std::runtime_error arquivo ilegível ou cabeçalho malformado
     */
    explicit LeitorSafetensorsDF2(const std::filesystem::path& caminho) : caminho_(caminho) {
        arquivo_.open(caminho, std::ios::binary);
        if (!arquivo_) throw std::runtime_error("DFlash2: failed to open " + caminho.string());
        uint64_t tam_cab = 0;
        arquivo_.read(reinterpret_cast<char*>(&tam_cab), sizeof(uint64_t));
        if (!arquivo_ || tam_cab == 0 || tam_cab > (64ull << 20))
            throw std::runtime_error("DFlash2: invalid safetensors header");
        std::string cab(size_t(tam_cab), '\0');
        arquivo_.read(cab.data(), std::streamsize(tam_cab));
        if (!arquivo_) throw std::runtime_error("DFlash2: truncated safetensors header");
        base_dados_ = 8ull + tam_cab;

        const auto obj = json::analisar(cab);
        if (obj.tipo != json::Valor::Tipo::OBJETO)
            throw std::runtime_error("DFlash2: safetensors header is not a JSON object");
        for (size_t i = 0; i < obj.chaves.size(); ++i) {
            const std::string& nome = obj.chaves[i];
            if (nome == "__metadata__") continue;
            const auto& meta = obj.valores[i];
            EntradaSafetensorsDF2 e{};
            e.dtype = meta["dtype"].texto;
            for (const auto& dim : meta["shape"].lista) e.forma.push_back(dim.inteiro());
            const auto& offs = meta["data_offsets"].lista;
            if (offs.size() != 2) throw std::runtime_error("DFlash2: invalid data_offsets in " + nome);
            e.ini = uint64_t(offs[0].inteiro());
            e.fim = uint64_t(offs[1].inteiro());
            if (e.fim < e.ini) throw std::runtime_error("DFlash2: inverted range in " + nome);
            indice_.emplace(nome, std::move(e));
        }
    }

    /**
     * Lê um tensor BF16 conferindo nome (com alias opcional) e forma exata.
     *
     * @param nome nome canônico do tensor
     * @param forma_esperada dimensões exatas esperadas
     * @param alias nome alternativo opcional (ex.: `candidate_selector.*_codebook.weight`)
     * @return std::vector<uint16_t> dados BF16 em memória de host
     * @throws std::runtime_error tensor ausente, dtype != BF16 ou forma divergente
     */
    std::vector<uint16_t> ler_bf16(const std::string& nome,
                                   const std::vector<int64_t>& forma_esperada,
                                   const std::string& alias = "") {
        auto it = indice_.find(nome);
        if (it == indice_.end() && !alias.empty()) it = indice_.find(alias);
        if (it == indice_.end()) throw std::runtime_error("DFlash2: tensor missing in safetensors: " + nome);
        const auto& e = it->second;
        if (e.dtype != "BF16")
            throw std::runtime_error("DFlash2: expected dtype BF16 in " + it->first + ", obtido " + e.dtype);
        if (e.forma != forma_esperada)
            throw std::runtime_error("DFlash2: mismatched shape in " + it->first);
        uint64_t elems = 1;
        for (int64_t d : forma_esperada) elems *= uint64_t(d);
        const uint64_t bytes = elems * 2ull;
        if (e.fim - e.ini != bytes)
            throw std::runtime_error("DFlash2: inconsistent byte count in " + it->first);
        std::vector<uint16_t> buf(static_cast<size_t>(elems));
        arquivo_.seekg(std::streamoff(base_dados_ + e.ini), std::ios::beg);
        arquivo_.read(reinterpret_cast<char*>(buf.data()), std::streamsize(bytes));
        if (!arquivo_) throw std::runtime_error("DFlash2: truncated read in " + it->first);
        return buf;
    }

private:
    std::filesystem::path caminho_;
    std::ifstream arquivo_;
    uint64_t base_dados_ = 0;
    std::map<std::string, EntradaSafetensorsDF2> indice_;
};

#if defined(__HIPCC__) || defined(__HIP__)

/**
 * Posse RAII dos pesos DFlash2 residentes na GPU (corpo MXFP4 + normas/codebooks BF16).
 *
 * @llmdoc Aloca todos os buffers do proponente com `hipMalloc` e libera tudo no destrutor; nunca libera os
 *   ponteiros compartilhados `embed_tokens` e `cabeca_*` que pertencem ao residente do modelo alvo.
 */
class BancoPesosDFlash2GPU {
public:
    BancoPesosDFlash2GPU() = default;
    BancoPesosDFlash2GPU(const BancoPesosDFlash2GPU&) = delete;
    BancoPesosDFlash2GPU& operator=(const BancoPesosDFlash2GPU&) = delete;

    /**
     * Libera todos os buffers GPU alocados pelo carregador DFlash2.
     *
     * @llmdoc Seguro mesmo após falha parcial na carga.
     */
    ~BancoPesosDFlash2GPU() {
        for (void* p : alocacoes_) {
            if (p) (void)hipFree(p);
        }
        alocacoes_.clear();
    }

    /**
     * Carrega `config.json` + `model.safetensors`, quantiza lineares para MXFP4 `N16×K32` e sobe para a GPU.
     *
     * @param dir_checkpoint pasta contendo `config.json` e `model.safetensors`
     * @param embed_peso ponteiro residente `embed_tokens` INT8 do alvo
     * @param embed_escala ponteiro residente `embed_tokens` F32 do alvo
     * @param cabeca_peso ponteiro residente da cabeça podada (ou cheia) INT8
     * @param cabeca_escala ponteiro residente das escalas F32 da cabeça
     * @param cabeca_mapa mapa I32 da cabeça podada (`nullptr` se cheia)
     * @param cabeca_linhas número de linhas da cabeça (`N_cabeca`)
     * @return void
     * @throws std::runtime_error falha de validação, leitura safetensors ou HIP
     * @llmdoc `kv_ctx_mxfp4` aponta diretamente para a fatia `[K; V]` de `qkv_mxfp4` (0 bytes duplicados).
     */
    void carregar(const std::filesystem::path& dir_checkpoint,
                  const int8_t* embed_peso,
                  const float* embed_escala,
                  const int8_t* cabeca_peso,
                  const float* cabeca_escala,
                  const int32_t* cabeca_mapa,
                  int32_t cabeca_linhas) {
        using namespace dflash2;
        if (!embed_peso || !embed_escala || !cabeca_peso || !cabeca_escala || cabeca_linhas <= 0) {
            throw std::runtime_error("DFlash2: resident embed/head pointers are null or cabeca_linhas <= 0");
        }
        validar_config_dflash2(dir_checkpoint);
        LeitorSafetensorsDF2 leitor(dir_checkpoint / "model.safetensors");

        auto subir_bf16 = [&](const std::vector<uint16_t>& v, const char* rotulo) -> const uint16_t* {
            void* ptr = nullptr;
            const size_t bytes = v.size() * sizeof(uint16_t);
            const hipError_t e1 = hipMalloc(&ptr, bytes);
            if (e1 != hipSuccess)
                throw std::runtime_error(std::string("DFlash2 hipMalloc ") + rotulo + ": " + hipGetErrorString(e1));
            alocacoes_.push_back(ptr);
            const hipError_t e2 = hipMemcpy(ptr, v.data(), bytes, hipMemcpyHostToDevice);
            if (e2 != hipSuccess)
                throw std::runtime_error(std::string("DFlash2 hipMemcpy ") + rotulo + ": " + hipGetErrorString(e2));
            bytes_gpu_ += bytes;
            return reinterpret_cast<const uint16_t*>(ptr);
        };

        auto subir_mxfp4 = [&](const uint16_t* bf16, int N, int K, const char* rotulo) -> MatrizMXFP4DFlash2 {
            std::vector<uint8_t> u4, esc;
            quantizar_bf16_para_mxfp4_n16k32(bf16, N, K, u4, esc);
            void* pu4 = nullptr;
            void* pesc = nullptr;
            hipError_t err = hipMalloc(&pu4, u4.size());
            if (err != hipSuccess)
                throw std::runtime_error(std::string("DFlash2 hipMalloc u4 ") + rotulo + ": " + hipGetErrorString(err));
            alocacoes_.push_back(pu4);
            err = hipMalloc(&pesc, esc.size());
            if (err != hipSuccess)
                throw std::runtime_error(std::string("DFlash2 hipMalloc esc ") + rotulo + ": " + hipGetErrorString(err));
            alocacoes_.push_back(pesc);
            err = hipMemcpy(pu4, u4.data(), u4.size(), hipMemcpyHostToDevice);
            if (err != hipSuccess)
                throw std::runtime_error(std::string("DFlash2 hipMemcpy u4 ") + rotulo + ": " + hipGetErrorString(err));
            err = hipMemcpy(pesc, esc.data(), esc.size(), hipMemcpyHostToDevice);
            if (err != hipSuccess)
                throw std::runtime_error(std::string("DFlash2 hipMemcpy esc ") + rotulo + ": " + hipGetErrorString(err));
            bytes_gpu_ += u4.size() + esc.size();
            return MatrizMXFP4DFlash2{
                reinterpret_cast<const uint8_t*>(pu4),
                reinterpret_cast<const uint8_t*>(pesc),
                N,
                K,
            };
        };

        constexpr int64_t H = OCULTO_DF2;
        constexpr int64_t I = INTERMEDIARIA_DF2;
        constexpr int64_t DQ = DIM_Q_DF2;
        constexpr int64_t DKV = DIM_KV_DF2;
        constexpr int64_t V = int64_t(dimensoes_modelo::VOCABULARIO);

        {
            const auto fc = leitor.ler_bf16("fc.weight", {H, int64_t(DIM_CONTEXTO_DF2)});
            pesos_.fc_mxfp4 = subir_mxfp4(fc.data(), OCULTO_DF2, DIM_CONTEXTO_DF2, "fc");
        }
        pesos_.hidden_norm = subir_bf16(leitor.ler_bf16("hidden_norm.weight", {H}), "hidden_norm");
        pesos_.norm_final = subir_bf16(leitor.ler_bf16("norm.weight", {H}), "norm");
        {
            const auto hp = leitor.ler_bf16("candidate_selector.hidden_projection.weight", {SELETOR_RANK_DF2, H});
            pesos_.seletor_h_proj_mxfp4 = subir_mxfp4(hp.data(), SELETOR_RANK_DF2, OCULTO_DF2, "seletor_h_proj");
        }
        pesos_.seletor_pred_codebook = subir_bf16(
            leitor.ler_bf16("candidate_selector.predecessor_codebook", {V, SELETOR_RANK_DF2},
                            "candidate_selector.predecessor_codebook.weight"),
            "pred_codebook");
        pesos_.seletor_succ_codebook = subir_bf16(
            leitor.ler_bf16("candidate_selector.successor_codebook", {V, SELETOR_RANK_DF2},
                            "candidate_selector.successor_codebook.weight"),
            "succ_codebook");

        static_assert(CONV_GRUPOS_DF2 % 8 == 0, "CONV_GRUPOS_DF2 must be a multiple of 8 for the conv_pre tile");
        auto permutar_conv_proj_pre = [](const std::vector<uint16_t>& src) -> std::vector<uint16_t> {
            // Reordena sem perda as linhas [0..2*G) em tiles de 16 linhas [pre_k0[8b..8b+7], pre_k1[8b..8b+7]]
            // para fusão direta do epílogo conv_pre no Split-K4; mantém [2*G..4*G) intacto para conv_pos.
            std::vector<uint16_t> out(src.size());
            constexpr size_t G = size_t(CONV_GRUPOS_DF2);
            constexpr size_t K = size_t(OCULTO_DF2);
            for (size_t b = 0; b < G / 8u; ++b) {
                for (size_t i = 0; i < 8u; ++i) {
                    std::memcpy(out.data() + (16u * b + i) * K, src.data() + (8u * b + i) * K, K * sizeof(uint16_t));
                    std::memcpy(out.data() + (16u * b + 8u + i) * K, src.data() + (G + 8u * b + i) * K,
                                K * sizeof(uint16_t));
                }
            }
            std::memcpy(out.data() + 2u * G * K, src.data() + 2u * G * K, 2u * G * K * sizeof(uint16_t));
            return out;
        };

        for (int c = 0; c < CAMADAS_DF2; ++c) {
            const std::string p = "layers." + std::to_string(c);
            auto& dst = pesos_.camadas[c];
            dst.input_layernorm = subir_bf16(leitor.ler_bf16(p + ".input_layernorm.weight", {H}), "in_ln");
            dst.post_attn_layernorm = subir_bf16(leitor.ler_bf16(p + ".post_attention_layernorm.weight", {H}), "post_ln");
            dst.attn_conv_base = subir_bf16(leitor.ler_bf16(p + ".attention_conv.base_kernel", {2, CONV_K_DF2, H}), "aconv_b");
            {
                const auto w = permutar_conv_proj_pre(
                    leitor.ler_bf16(p + ".attention_conv.kernel_projection.weight", {CONV_PROJ_N_DF2, H}));
                dst.attn_conv_proj = subir_mxfp4(w.data(), CONV_PROJ_N_DF2, OCULTO_DF2, "aconv_p");
            }
            dst.mlp_conv_base = subir_bf16(leitor.ler_bf16(p + ".mlp_conv.base_kernel", {2, CONV_K_DF2, H}), "mconv_b");
            {
                const auto w = permutar_conv_proj_pre(
                    leitor.ler_bf16(p + ".mlp_conv.kernel_projection.weight", {CONV_PROJ_N_DF2, H}));
                dst.mlp_conv_proj = subir_mxfp4(w.data(), CONV_PROJ_N_DF2, OCULTO_DF2, "mconv_p");
            }
            // Funde [Q; K; V] em uma única matriz MXFP4; kv_ctx_mxfp4 reutiliza exatamente os tiles [Q/16..fim].
            {
                const auto wq = leitor.ler_bf16(p + ".self_attn.q_proj.weight", {DQ, H});
                const auto wk = leitor.ler_bf16(p + ".self_attn.k_proj.weight", {DKV, H});
                const auto wv = leitor.ler_bf16(p + ".self_attn.v_proj.weight", {DKV, H});
                std::vector<uint16_t> qkv;
                qkv.reserve(wq.size() + wk.size() + wv.size());
                qkv.insert(qkv.end(), wq.begin(), wq.end());
                qkv.insert(qkv.end(), wk.begin(), wk.end());
                qkv.insert(qkv.end(), wv.begin(), wv.end());
                dst.qkv_mxfp4 = subir_mxfp4(qkv.data(), DIM_QKV_DF2, OCULTO_DF2, "qkv");
                const size_t tiles_q = size_t(DIM_Q_DF2 / 16);
                const size_t grupos_k = size_t(OCULTO_DF2 / 32);
                const size_t off_e = tiles_q * grupos_k * 16u;
                dst.kv_ctx_mxfp4 = MatrizMXFP4DFlash2{
                    dst.qkv_mxfp4.dados_u4 + off_e * 16u,
                    dst.qkv_mxfp4.escalas_e8m0 + off_e,
                    DIM_KV_CTX_DF2,
                    OCULTO_DF2,
                };
            }
            {
                const auto wo = leitor.ler_bf16(p + ".self_attn.o_proj.weight", {H, DQ});
                dst.o_mxfp4 = subir_mxfp4(wo.data(), OCULTO_DF2, DIM_Q_DF2, "o_proj");
            }
            dst.q_norm = subir_bf16(leitor.ler_bf16(p + ".self_attn.q_norm.weight", {HEAD_DIM_DF2}), "q_norm");
            dst.k_norm = subir_bf16(leitor.ler_bf16(p + ".self_attn.k_norm.weight", {HEAD_DIM_DF2}), "k_norm");
            {
                const auto wg = leitor.ler_bf16(p + ".mlp.gate_proj.weight", {I, H});
                dst.gate_mxfp4 = subir_mxfp4(wg.data(), INTERMEDIARIA_DF2, OCULTO_DF2, "gate");
            }
            {
                const auto wu = leitor.ler_bf16(p + ".mlp.up_proj.weight", {I, H});
                dst.up_mxfp4 = subir_mxfp4(wu.data(), INTERMEDIARIA_DF2, OCULTO_DF2, "up");
            }
            {
                const auto wd = leitor.ler_bf16(p + ".mlp.down_proj.weight", {H, I});
                dst.down_mxfp4 = subir_mxfp4(wd.data(), OCULTO_DF2, INTERMEDIARIA_DF2, "down");
            }
        }

        pesos_.embed_peso_int8 = embed_peso;
        pesos_.embed_escala_f32 = embed_escala;
        pesos_.cabeca_peso_int8 = cabeca_peso;
        pesos_.cabeca_escala_f32 = cabeca_escala;
        pesos_.cabeca_mapa_ids = cabeca_mapa;
        pesos_.cabeca_linhas = cabeca_linhas;
    }

    /**
     * Vincula ponteiros residentes da base comum MXFP4 (65.536 linhas) e da cauda privada INT8 guiada pelo prompt.
     *
     * @param peso_mx pesos MXFP4 ladrilhados `[N_mx/16][H/32][16][16 B]` (`nullptr` desativa MXFP4 na cabeça)
     * @param escala_e8m0 escalas E8M0 `[N_mx/16][H/32][16 B]`
     * @param mapa_mx mapa de IDs I32 `[N_mx]`
     * @param linhas_mx número de linhas MXFP4 (múltiplo de 16)
     * @param cauda_peso pesos INT8 `[N_cauda, H]` da cauda privada do prompt (`nullptr` se sem cauda)
     * @param cauda_escala escalas F32 `[N_cauda]` da cauda privada
     * @param cauda_mapa mapa de IDs I32 `[N_cauda]` da cauda privada
     * @param cauda_linhas número de linhas da cauda privada (`4224` ou `0`)
     * @return void
     * @throws std::runtime_error vínculo parcial ou dimensões inválidas (fail-loud)
     * @llmdoc Zero alocação: referencia diretamente `BaseCabecaDraftMXFP4HIP` e os bancos fixos da vaga 0.
     */
    void configurar_cabeca_mxfp4(const uint8_t* peso_mx,
                                 const uint8_t* escala_e8m0,
                                 const int32_t* mapa_mx,
                                 int32_t linhas_mx,
                                 const int8_t* cauda_peso,
                                 const float* cauda_escala,
                                 const int32_t* cauda_mapa,
                                 int32_t cauda_linhas) {
        const bool mx_vazio = (peso_mx == nullptr && escala_e8m0 == nullptr && mapa_mx == nullptr && linhas_mx == 0);
        const bool cauda_vazia =
            (cauda_peso == nullptr && cauda_escala == nullptr && cauda_mapa == nullptr && cauda_linhas == 0);
        if (mx_vazio) {
            if (!cauda_vazia) {
                throw std::runtime_error("DFlash2: private INT8 tail given without a valid MXFP4 base");
            }
            pesos_.cabeca_peso_mxfp4 = nullptr;
            pesos_.cabeca_escala_e8m0 = nullptr;
            pesos_.cabeca_mapa_mxfp4 = nullptr;
            pesos_.cabeca_linhas_mxfp4 = 0;
            pesos_.cauda_peso_int8 = nullptr;
            pesos_.cauda_escala_f32 = nullptr;
            pesos_.cauda_mapa_ids = nullptr;
            pesos_.cauda_linhas = 0;
            return;
        }
        if (!peso_mx || !escala_e8m0 || !mapa_mx || linhas_mx < 256 || (linhas_mx % 16) != 0) {
            throw std::runtime_error(
                "DFlash2: partial or invalid MXFP4 head binding (requires non-null pointers, >= 256 and a multiple of 16)");
        }
        pesos_.cabeca_peso_mxfp4 = peso_mx;
        pesos_.cabeca_escala_e8m0 = escala_e8m0;
        pesos_.cabeca_mapa_mxfp4 = mapa_mx;
        pesos_.cabeca_linhas_mxfp4 = linhas_mx;
        if (cauda_vazia) {
            pesos_.cauda_peso_int8 = nullptr;
            pesos_.cauda_escala_f32 = nullptr;
            pesos_.cauda_mapa_ids = nullptr;
            pesos_.cauda_linhas = 0;
        } else {
            if (!cauda_peso || !cauda_escala || !cauda_mapa || cauda_linhas <= 0) {
                throw std::runtime_error("DFlash2: partial or invalid binding of the head's private INT8 tail");
            }
            pesos_.cauda_peso_int8 = cauda_peso;
            pesos_.cauda_escala_f32 = cauda_escala;
            pesos_.cauda_mapa_ids = cauda_mapa;
            pesos_.cauda_linhas = cauda_linhas;
        }
    }

    const dflash2::PesosDFlash2GPU& pesos() const noexcept { return pesos_; }
    size_t bytes_gpu() const noexcept { return bytes_gpu_; }

private:
    dflash2::PesosDFlash2GPU pesos_{};
    std::vector<void*> alocacoes_;
    size_t bytes_gpu_ = 0;
};

#endif

}  // namespace megakernel::host_win
