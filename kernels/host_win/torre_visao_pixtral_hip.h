/**
 * Carregador RAII e executor HIP nativo `gfx1151` da torre de visão Pixtral 30L (`torre_visao.safetensors`,
 * `276` tensores BF16 = `3,110 GiB`) para o Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).
 *
 * Responsabilidades:
 * - ler e validar estritamente todos os `276` tensores BF16 de `torre_visao.safetensors` (`patch_conv [2048,3,14,14]`,
 *   `ln_pre [2048]`, `30` camadas ViT `attention_norm/wq/wk/wv/wo/ffn_norm/w1/w2/w3`, `pre_mm_projector_norm [2048]`,
 *   `patch_merger.merging_layer [2048,8192]`, `vision_language_adapter.w_in [3072,2048]` e `w_out [3072,3072]`) num
 *   único banco contíguo na GPU (`hipMalloc`/`hipFree` RAII);
 * - pré-alocar buffers scratch para até `imagem_linhas_max` tokens visuais (`4 * imagem_linhas_max` patches) na
 *   abertura da troca;
 * - executar a torre Pixtral completa sobre `pixels_bf16` (`[4 * h_m * w_m, 588]`), devolvendo `[h_m * w_m, 3072]`
 *   BF16 diretamente no banco de embeddings visuais da vaga, com verificação CRC-32 dos bytes recebidos.
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Todos os kernels executados vêm de `torre_visao_pixtral_device.h` (`0 B/lane` spill). A torre é carregada
 *   na DLL da troca (como `torre_visao_serve_hip.h` no Qwen), mantendo o residente de texto intocado.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../native/gfx1151/mistral5/torre_visao_pixtral_device.h"
#include "json_minimo.h"

namespace megakernel::host_win::mistral5 {

/** Constantes fixas da torre de visão Pixtral 30L do Mistral 5 Nano. */
namespace dimensoes_pixtral {
inline constexpr uint32_t CAMADAS = 30u;
inline constexpr uint32_t OCULTO = 2048u;
inline constexpr uint32_t INTERMEDIARIO = 6144u;
inline constexpr uint32_t CABECAS = 16u;
inline constexpr uint32_t DIM_CABECA = 128u;
inline constexpr uint32_t PATCH = 14u;
inline constexpr uint32_t CANAIS = 3u;
inline constexpr uint32_t ENTRADA_PATCH = CANAIS * PATCH * PATCH;  ///< 588
inline constexpr uint32_t MERGE = 2u;
inline constexpr uint32_t PATCHES_POR_TOKEN = MERGE * MERGE;       ///< 4
inline constexpr uint32_t MERGE_ENTRADA = OCULTO * PATCHES_POR_TOKEN;  ///< 8192
inline constexpr uint32_t SAIDA_LLM = 3072u;
inline constexpr uint32_t TENSORES_ESPERADOS = 276u;
inline constexpr uint64_t BYTES_DADOS_ESPERADOS = 3339231232ull;
inline constexpr float NORM_EPS = 1e-5f;
inline constexpr float ROPE_THETA = 10000.0f;
}  // namespace dimensoes_pixtral

/**
 * Calcula CRC-32 IEEE-802.3 (mesmo polinômio de `zlib.crc32` em Python) para conferência dos pixels BF16.
 *
 * @param dados ponteiro para os bytes
 * @param bytes quantidade de bytes
 * @return uint32_t CRC-32 sem sinal
 */
inline uint32_t crc32_bytes_pixtral(const void* dados, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(dados);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < bytes; ++i) {
        crc ^= uint32_t(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t masc = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & masc);
        }
    }
    return ~crc;
}

/** Ponteiros device de uma camada do ViT Pixtral (todos BF16 dentro do banco único). */
struct PesosCamadaPixtralGPU {
    const uint16_t* attention_norm = nullptr;  ///< [2048]
    const uint16_t* wq = nullptr;              ///< [2048, 2048]
    const uint16_t* wk = nullptr;              ///< [2048, 2048]
    const uint16_t* wv = nullptr;              ///< [2048, 2048]
    const uint16_t* wo = nullptr;              ///< [2048, 2048]
    const uint16_t* ffn_norm = nullptr;        ///< [2048]
    const uint16_t* w1 = nullptr;              ///< [6144, 2048]
    const uint16_t* w2 = nullptr;              ///< [2048, 6144]
    const uint16_t* w3 = nullptr;              ///< [6144, 2048]
};

/** Banco contíguo RAII dos 276 tensores BF16 da torre Pixtral 30L na GPU. */
struct PesosTorrePixtralGPU {
    uint8_t* banco_dev = nullptr;
    uint64_t bytes_banco = 0ull;

    const uint16_t* patch_conv = nullptr;            ///< [2048, 588]
    const uint16_t* ln_pre = nullptr;                ///< [2048]
    std::array<PesosCamadaPixtralGPU, dimensoes_pixtral::CAMADAS> camadas{};
    const uint16_t* pre_mm_projector_norm = nullptr; ///< [2048]
    const uint16_t* patch_merger = nullptr;          ///< [2048, 8192]
    const uint16_t* adapter_w_in = nullptr;          ///< [3072, 2048]
    const uint16_t* adapter_w_out = nullptr;         ///< [3072, 3072]

    PesosTorrePixtralGPU() = default;
    PesosTorrePixtralGPU(const PesosTorrePixtralGPU&) = delete;
    PesosTorrePixtralGPU& operator=(const PesosTorrePixtralGPU&) = delete;
    PesosTorrePixtralGPU(PesosTorrePixtralGPU&& outro) noexcept { *this = std::move(outro); }
    PesosTorrePixtralGPU& operator=(PesosTorrePixtralGPU&& outro) noexcept {
        if (this != &outro) {
            liberar();
            banco_dev = outro.banco_dev;
            bytes_banco = outro.bytes_banco;
            patch_conv = outro.patch_conv;
            ln_pre = outro.ln_pre;
            camadas = outro.camadas;
            pre_mm_projector_norm = outro.pre_mm_projector_norm;
            patch_merger = outro.patch_merger;
            adapter_w_in = outro.adapter_w_in;
            adapter_w_out = outro.adapter_w_out;
            outro.banco_dev = nullptr;
            outro.bytes_banco = 0ull;
            outro.patch_conv = nullptr;
            outro.ln_pre = nullptr;
            outro.camadas = {};
            outro.pre_mm_projector_norm = nullptr;
            outro.patch_merger = nullptr;
            outro.adapter_w_in = nullptr;
            outro.adapter_w_out = nullptr;
        }
        return *this;
    }
    ~PesosTorrePixtralGPU() { liberar(); }

    /** @return void @llmdoc Libera o banco único HIP sem lançar. */
    void liberar() noexcept {
        if (banco_dev) {
            (void)hipFree(banco_dev);
            banco_dev = nullptr;
        }
        bytes_banco = 0ull;
        patch_conv = nullptr;
        ln_pre = nullptr;
        camadas = {};
        pre_mm_projector_norm = nullptr;
        patch_merger = nullptr;
        adapter_w_in = nullptr;
        adapter_w_out = nullptr;
    }

    /**
     * Valida que todos os 276 ponteiros de pesos foram preenchidos.
     *
     * @return void
     * @throws std::runtime_error se qualquer tensor estiver ausente
     */
    void validar_completude() const {
        if (!banco_dev || !patch_conv || !ln_pre || !pre_mm_projector_norm ||
            !patch_merger || !adapter_w_in || !adapter_w_out) {
            throw std::runtime_error("PesosTorrePixtralGPU: missing global vision tensor");
        }
        for (uint32_t i = 0u; i < dimensoes_pixtral::CAMADAS; ++i) {
            const auto& c = camadas[i];
            if (!c.attention_norm || !c.wq || !c.wk || !c.wv || !c.wo ||
                !c.ffn_norm || !c.w1 || !c.w2 || !c.w3) {
                throw std::runtime_error("PesosTorrePixtralGPU: incomplete vision layer " + std::to_string(i));
            }
        }
    }
};

/**
 * Carrega `torre_visao.safetensors` do Pixtral 30L em 1 banco contíguo na GPU, conferindo cabeçalho, shapes e
 * completude dos 276 tensores BF16.
 *
 * @param caminho caminho do arquivo `torre_visao.safetensors`
 * @return PesosTorrePixtralGPU banco residente pronto para `ExecutorTorrePixtralHIP`
 * @throws std::runtime_error arquivo ausente/truncado, tensor inesperado/divergente ou falha HIP
 */
inline PesosTorrePixtralGPU carregar_torre_pixtral_gpu(const std::filesystem::path& caminho) {
    using namespace dimensoes_pixtral;
    std::ifstream fs(caminho, std::ios::binary | std::ios::ate);
    if (!fs) throw std::runtime_error("Pixtral vision shard not found: " + caminho.string());
    const std::streamoff tam_off = fs.tellg();
    if (tam_off < 8) throw std::runtime_error("Pixtral vision shard smaller than 8 bytes");
    const uint64_t tam_arq = uint64_t(tam_off);
    fs.seekg(0, std::ios::beg);

    uint64_t tam_cab = 0ull;
    fs.read(reinterpret_cast<char*>(&tam_cab), 8);
    if (!fs || tam_cab == 0ull || tam_cab > (64ull << 20) || 8ull + tam_cab > tam_arq) {
        throw std::runtime_error("invalid safetensors header in Pixtral vision shard");
    }
    std::string cab_txt(size_t(tam_cab), '\0');
    fs.read(cab_txt.data(), std::streamsize(tam_cab));
    if (!fs) throw std::runtime_error("truncated header in Pixtral vision shard");

    const uint64_t base_dados = 8ull + tam_cab;
    const uint64_t bytes_dados = tam_arq - base_dados;
    if (bytes_dados != BYTES_DADOS_ESPERADOS) {
        throw std::runtime_error("Pixtral vision shard data size mismatch: got " + std::to_string(bytes_dados) +
                                 ", expected " + std::to_string(BYTES_DADOS_ESPERADOS));
    }

    const auto cab = json::analisar(cab_txt);
    PesosTorrePixtralGPU pesos;
    pesos.bytes_banco = bytes_dados;
    const size_t aloc_bytes = size_t(((bytes_dados + 255ull) / 256ull) * 256ull);
    if (hipMalloc(reinterpret_cast<void**>(&pesos.banco_dev), aloc_bytes) != hipSuccess || !pesos.banco_dev) {
        throw std::runtime_error("hipMalloc failed for Pixtral vision tower (" + std::to_string(aloc_bytes) + " B)");
    }

    // Sobe os dados em fatias de 64 MiB direto do disco para o banco único na GPU (sem pico de 3,1 GiB em RAM!)
    constexpr size_t FATIA = size_t(64u) << 20;
    std::vector<uint8_t> buf(FATIA);
    uint64_t copiados = 0ull;
    while (copiados < bytes_dados) {
        const size_t n = size_t(std::min<uint64_t>(FATIA, bytes_dados - copiados));
        fs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(n));
        if (!fs) throw std::runtime_error("truncated data read in Pixtral vision shard");
        if (hipMemcpy(pesos.banco_dev + copiados, buf.data(), n, hipMemcpyHostToDevice) != hipSuccess) {
            throw std::runtime_error("hipMemcpy H2D failed for Pixtral vision tower");
        }
        copiados += uint64_t(n);
    }

    std::vector<std::pair<uint64_t, uint64_t>> intervalos;
    intervalos.reserve(TENSORES_ESPERADOS);
    std::unordered_set<std::string> nomes_vistos;
    nomes_vistos.reserve(TENSORES_ESPERADOS);

    auto checar_shape = [&](const json::Valor& meta, const std::string& nome,
                            std::initializer_list<uint64_t> esp) -> uint64_t {
        if (meta["dtype"].str() != "BF16") {
            throw std::runtime_error("Pixtral tensor " + nome + ": expected BF16");
        }
        const auto& sh = meta["shape"].lista;
        if (sh.size() != esp.size()) {
            throw std::runtime_error("Pixtral tensor " + nome + ": unexpected rank");
        }
        uint64_t elems = 1ull;
        size_t idx = 0u;
        for (uint64_t d : esp) {
            if (uint64_t(sh[idx].inteiro()) != d) {
                throw std::runtime_error("Pixtral tensor " + nome + ": shape mismatch");
            }
            elems *= d;
            ++idx;
        }
        const auto& offs = meta["data_offsets"].lista;
        if (offs.size() != 2u) throw std::runtime_error("Pixtral tensor " + nome + ": invalid data_offsets");
        const int64_t ini = offs[0].inteiro();
        const int64_t fim = offs[1].inteiro();
        if (ini < 0 || fim < ini || uint64_t(fim) > BYTES_DADOS_ESPERADOS || uint64_t(fim - ini) != elems * 2ull) {
            throw std::runtime_error("Pixtral tensor " + nome + ": byte span mismatch");
        }
        if ((uint64_t(ini) & 1ull) != 0ull) {
            throw std::runtime_error("Pixtral tensor " + nome + ": unaligned BF16 offset");
        }
        intervalos.emplace_back(uint64_t(ini), uint64_t(fim));
        return uint64_t(ini);
    };

    uint32_t contados = 0u;
    for (size_t i = 0; i < cab.chaves.size(); ++i) {
        const std::string& nome = cab.chaves[i];
        if (nome == "__metadata__") continue;
        if (!nomes_vistos.insert(nome).second) {
            throw std::runtime_error("duplicate tensor name in Pixtral vision shard: " + nome);
        }
        ++contados;
        const auto& meta = cab.valores[i];
        auto ptr_at = [&](uint64_t off) -> const uint16_t* {
            return reinterpret_cast<const uint16_t*>(pesos.banco_dev + off);
        };

        if (nome == "vision_encoder.patch_conv.weight") {
            pesos.patch_conv = ptr_at(checar_shape(meta, nome, {OCULTO, CANAIS, PATCH, PATCH}));
        } else if (nome == "vision_encoder.ln_pre.weight") {
            pesos.ln_pre = ptr_at(checar_shape(meta, nome, {OCULTO}));
        } else if (nome == "pre_mm_projector_norm.weight") {
            pesos.pre_mm_projector_norm = ptr_at(checar_shape(meta, nome, {OCULTO}));
        } else if (nome == "patch_merger.merging_layer.weight") {
            pesos.patch_merger = ptr_at(checar_shape(meta, nome, {OCULTO, MERGE_ENTRADA}));
        } else if (nome == "vision_language_adapter.w_in.weight") {
            pesos.adapter_w_in = ptr_at(checar_shape(meta, nome, {SAIDA_LLM, OCULTO}));
        } else if (nome == "vision_language_adapter.w_out.weight") {
            pesos.adapter_w_out = ptr_at(checar_shape(meta, nome, {SAIDA_LLM, SAIDA_LLM}));
        } else {
            const std::string pref = "vision_encoder.transformer.layers.";
            if (nome.rfind(pref, 0) != 0) {
                throw std::runtime_error("unexpected tensor in Pixtral vision shard: " + nome);
            }
            const size_t p_dot = nome.find('.', pref.size());
            if (p_dot == std::string::npos || p_dot == pref.size()) {
                throw std::runtime_error("malformed Pixtral layer name: " + nome);
            }
            uint32_t l_idx = 0u;
            for (size_t c = pref.size(); c < p_dot; ++c) {
                if (nome[c] < '0' || nome[c] > '9') throw std::runtime_error("invalid Pixtral layer index: " + nome);
                l_idx = l_idx * 10u + uint32_t(nome[c] - '0');
            }
            if (l_idx >= CAMADAS) throw std::runtime_error("Pixtral layer index out of range: " + nome);
            const std::string sub = nome.substr(p_dot + 1u);
            auto& cam = pesos.camadas[l_idx];
            if (sub == "attention_norm.weight") cam.attention_norm = ptr_at(checar_shape(meta, nome, {OCULTO}));
            else if (sub == "attention.wq.weight") cam.wq = ptr_at(checar_shape(meta, nome, {OCULTO, OCULTO}));
            else if (sub == "attention.wk.weight") cam.wk = ptr_at(checar_shape(meta, nome, {OCULTO, OCULTO}));
            else if (sub == "attention.wv.weight") cam.wv = ptr_at(checar_shape(meta, nome, {OCULTO, OCULTO}));
            else if (sub == "attention.wo.weight") cam.wo = ptr_at(checar_shape(meta, nome, {OCULTO, OCULTO}));
            else if (sub == "ffn_norm.weight") cam.ffn_norm = ptr_at(checar_shape(meta, nome, {OCULTO}));
            else if (sub == "feed_forward.w1.weight") cam.w1 = ptr_at(checar_shape(meta, nome, {INTERMEDIARIO, OCULTO}));
            else if (sub == "feed_forward.w2.weight") cam.w2 = ptr_at(checar_shape(meta, nome, {OCULTO, INTERMEDIARIO}));
            else if (sub == "feed_forward.w3.weight") cam.w3 = ptr_at(checar_shape(meta, nome, {INTERMEDIARIO, OCULTO}));
            else throw std::runtime_error("unexpected Pixtral layer tensor: " + nome);
        }
    }
    if (contados != TENSORES_ESPERADOS) {
        throw std::runtime_error("Pixtral vision shard tensor count mismatch: got " + std::to_string(contados) +
                                 ", expected " + std::to_string(TENSORES_ESPERADOS));
    }
    std::sort(intervalos.begin(), intervalos.end());
    uint64_t cursor = 0ull;
    for (const auto& [ini, fim] : intervalos) {
        if (ini != cursor) {
            throw std::runtime_error("Pixtral vision shard has overlapping or non-contiguous data_offsets at byte " +
                                     std::to_string(ini) + " (expected " + std::to_string(cursor) + ")");
        }
        cursor = fim;
    }
    if (cursor != BYTES_DADOS_ESPERADOS) {
        throw std::runtime_error("Pixtral vision shard data_offsets coverage mismatch: " + std::to_string(cursor) +
                                 " vs " + std::to_string(BYTES_DADOS_ESPERADOS));
    }
    pesos.validar_completude();
    return pesos;
}

/** Executor RAII da torre de visão Pixtral 30L pré-alocado na abertura da troca. */
class ExecutorTorrePixtralHIP {
public:
    /**
     * Carrega a torre Pixtral do shard e pré-aloca os buffers scratch para até `linhas_max` tokens visuais.
     *
     * @param caminho_shard caminho do arquivo `torre_visao.safetensors`
     * @param linhas_max teto `imagem_linhas_max` de tokens pós-merge 2×2 por imagem
     * @throws std::runtime_error falha de shard ou alocação HIP
     */
    ExecutorTorrePixtralHIP(const std::filesystem::path& caminho_shard, uint32_t linhas_max)
        : pesos_(carregar_torre_pixtral_gpu(caminho_shard)), linhas_max_(linhas_max) {
        if (linhas_max_ == 0u) {
            throw std::runtime_error("ExecutorTorrePixtralHIP: linhas_max must be > 0");
        }
        using namespace dimensoes_pixtral;
        const uint64_t patches_max = uint64_t(linhas_max_) * PATCHES_POR_TOKEN;
        auto alocar = [&](size_t bytes) -> void* {
            const size_t al = ((bytes + 255u) / 256u) * 256u;
            alocacoes_.reserve(alocacoes_.size() + 1u);
            void* p = nullptr;
            if (hipMalloc(&p, al) != hipSuccess || !p) {
                throw std::runtime_error("ExecutorTorrePixtralHIP: hipMalloc failed (" + std::to_string(al) + " B)");
            }
            alocacoes_.push_back(p);
            return p;
        };
        try {
            d_pixels_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * ENTRADA_PATCH * sizeof(uint16_t)));
            d_pos_h_ = static_cast<int32_t*>(alocar(size_t(patches_max) * sizeof(int32_t)));
            d_pos_w_ = static_cast<int32_t*>(alocar(size_t(patches_max) * sizeof(int32_t)));
            d_x_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * OCULTO * sizeof(uint16_t)));
            d_x_norm_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * OCULTO * sizeof(uint16_t)));
            d_q_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * OCULTO * sizeof(uint16_t)));
            d_k_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * OCULTO * sizeof(uint16_t)));
            d_v_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * OCULTO * sizeof(uint16_t)));
            d_o_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * OCULTO * sizeof(uint16_t)));
            d_ffn_g_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * INTERMEDIARIO * sizeof(uint16_t)));
            d_ffn_u_ = static_cast<uint16_t*>(alocar(size_t(patches_max) * INTERMEDIARIO * sizeof(uint16_t)));
            d_merged_ = static_cast<uint16_t*>(alocar(size_t(linhas_max_) * MERGE_ENTRADA * sizeof(uint16_t)));
            d_proj_h_ = static_cast<uint16_t*>(alocar(size_t(linhas_max_) * OCULTO * sizeof(uint16_t)));
            d_adapter_mid_ = static_cast<uint16_t*>(alocar(size_t(linhas_max_) * SAIDA_LLM * sizeof(uint16_t)));
        } catch (...) {
            liberar_scratch();
            throw;
        }
    }

    ExecutorTorrePixtralHIP(const ExecutorTorrePixtralHIP&) = delete;
    ExecutorTorrePixtralHIP& operator=(const ExecutorTorrePixtralHIP&) = delete;
    ~ExecutorTorrePixtralHIP() { liberar_scratch(); }

    /** @return uint32_t máximo de tokens pós-merge suportado pela reserva. */
    uint32_t linhas_max() const noexcept { return linhas_max_; }

    /**
     * Executa a torre Pixtral 30L sobre `pixels_bf16_host` (`[4 * h_m * w_m, 588]`) gravando `[h_m * w_m, 3072]` BF16
     * em `d_saida_emb`.
     *
     * @param pixels_bf16_host pixels BF16 normalizados (`4 * h_m * w_m * 588` elementos `uint16_t`)
     * @param h_m linhas pós-merge (`H_p / 2`, `>= 1`)
     * @param w_m colunas pós-merge (`W_p / 2`, `>= 1`)
     * @param d_saida_emb destino device `[h_m * w_m, 3072]` BF16 no banco visual da vaga
     * @param stream fluxo HIP de execução
     * @return void
     * @throws std::runtime_error dimensões inválidas ou falha HIP
     */
    void executar_imagem(const std::vector<uint16_t>& pixels_bf16_host, uint32_t h_m, uint32_t w_m,
                         uint16_t* d_saida_emb, hipStream_t stream) const {
        using namespace dimensoes_pixtral;
        using namespace megakernel::mistral5;
        if (h_m == 0u || w_m == 0u || !d_saida_emb) {
            throw std::runtime_error("ExecutorTorrePixtralHIP::executar_imagem: invalid grid or output pointer");
        }
        const uint64_t linhas64 = uint64_t(h_m) * uint64_t(w_m);
        if (linhas64 > uint64_t(linhas_max_)) {
            throw std::runtime_error("ExecutorTorrePixtralHIP: image tokens (" + std::to_string(linhas64) +
                                     ") exceed imagem_linhas_max (" + std::to_string(linhas_max_) + ")");
        }
        const uint32_t linhas = uint32_t(linhas64);
        const uint32_t h_p = h_m * MERGE;
        const uint32_t w_p = w_m * MERGE;
        const uint32_t n_patches = h_p * w_p;
        if (pixels_bf16_host.size() != size_t(n_patches) * ENTRADA_PATCH) {
            throw std::runtime_error("ExecutorTorrePixtralHIP: pixel count mismatch (got " +
                                     std::to_string(pixels_bf16_host.size()) + ", expected " +
                                     std::to_string(size_t(n_patches) * ENTRADA_PATCH) + ")");
        }

        std::vector<int32_t> pos_h(n_patches);
        std::vector<int32_t> pos_w(n_patches);
        for (uint32_t r = 0u; r < h_p; ++r) {
            for (uint32_t c = 0u; c < w_p; ++c) {
                const uint32_t idx = r * w_p + c;
                pos_h[idx] = int32_t(r);
                pos_w[idx] = int32_t(c);
            }
        }
        if (hipMemcpyAsync(d_pixels_, pixels_bf16_host.data(), pixels_bf16_host.size() * sizeof(uint16_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_pos_h_, pos_h.data(), pos_h.size() * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_pos_w_, pos_w.data(), pos_w.size() * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            throw std::runtime_error("ExecutorTorrePixtralHIP: H2D of pixels/positions failed");
        }

        auto checar = [](const char* onde) {
            const hipError_t e = hipGetLastError();
            if (e != hipSuccess) {
                throw std::runtime_error(std::string("ExecutorTorrePixtralHIP HIP error at ") + onde + ": " +
                                         hipGetErrorString(e));
            }
        };
        auto gemm = [&](const uint16_t* x, const uint16_t* w, uint16_t* y,
                        uint32_t m, uint32_t n, uint32_t k, uint32_t somar, const char* tag) {
            hipLaunchKernelGGL(pixtral_gemm_bf16_nt, dim3((n + 127u) / 128u, (m + 127u) / 128u), dim3(256u), 0, stream,
                               x, w, y, m, n, k, somar);
            checar(tag);
        };

        // 1) patch_conv [N, 588] -> [N, 2048] + ln_pre
        gemm(d_pixels_, pesos_.patch_conv, d_x_, n_patches, OCULTO, ENTRADA_PATCH, 0u, "patch_conv");
        hipLaunchKernelGGL(pixtral_rmsnorm_2048, dim3(n_patches), dim3(256u), 0, stream,
                           d_x_, pesos_.ln_pre, d_x_, n_patches, NORM_EPS);
        checar("ln_pre");

        // 2) 30 camadas ViT Pixtral
        for (uint32_t l = 0u; l < CAMADAS; ++l) {
            const auto& cam = pesos_.camadas[l];
            hipLaunchKernelGGL(pixtral_rmsnorm_2048, dim3(n_patches), dim3(256u), 0, stream,
                               d_x_, cam.attention_norm, d_x_norm_, n_patches, NORM_EPS);
            checar("attn_norm");
            gemm(d_x_norm_, cam.wq, d_q_, n_patches, OCULTO, OCULTO, 0u, "wq");
            gemm(d_x_norm_, cam.wk, d_k_, n_patches, OCULTO, OCULTO, 0u, "wk");
            gemm(d_x_norm_, cam.wv, d_v_, n_patches, OCULTO, OCULTO, 0u, "wv");

            hipLaunchKernelGGL(pixtral_rope2d_128, dim3(n_patches, CABECAS), dim3(64u), 0, stream,
                               d_q_, d_pos_h_, d_pos_w_, n_patches, ROPE_THETA);
            checar("rope2d_q");
            hipLaunchKernelGGL(pixtral_rope2d_128, dim3(n_patches, CABECAS), dim3(64u), 0, stream,
                               d_k_, d_pos_h_, d_pos_w_, n_patches, ROPE_THETA);
            checar("rope2d_k");

            hipLaunchKernelGGL(pixtral_atencao_bidirecional_128, dim3((n_patches + 63u) / 64u, CABECAS), dim3(128u), 0, stream,
                               d_q_, d_k_, d_v_, d_o_, n_patches);
            checar("atencao");
            gemm(d_o_, cam.wo, d_x_, n_patches, OCULTO, OCULTO, 1u, "wo_res");

            hipLaunchKernelGGL(pixtral_rmsnorm_2048, dim3(n_patches), dim3(256u), 0, stream,
                               d_x_, cam.ffn_norm, d_x_norm_, n_patches, NORM_EPS);
            checar("ffn_norm");
            gemm(d_x_norm_, cam.w1, d_ffn_g_, n_patches, INTERMEDIARIO, OCULTO, 0u, "w1");
            gemm(d_x_norm_, cam.w3, d_ffn_u_, n_patches, INTERMEDIARIO, OCULTO, 0u, "w3");
            const uint64_t tot_ffn = uint64_t(n_patches) * INTERMEDIARIO;
            hipLaunchKernelGGL(pixtral_swiglu_bf16, dim3(unsigned((tot_ffn + 255ull) / 256ull)), dim3(256u), 0, stream,
                               d_ffn_g_, d_ffn_u_, d_ffn_g_, tot_ffn);
            checar("swiglu");
            gemm(d_ffn_g_, cam.w2, d_x_, n_patches, OCULTO, INTERMEDIARIO, 1u, "w2_res");
        }

        // 3) pre_mm_projector_norm -> patch_merger (F.unfold 2x2 + Linear 8192->2048) -> adapter (2048->3072->3072)
        hipLaunchKernelGGL(pixtral_rmsnorm_2048, dim3(n_patches), dim3(256u), 0, stream,
                           d_x_, pesos_.pre_mm_projector_norm, d_x_norm_, n_patches, NORM_EPS);
        checar("pre_mm_projector_norm");
        hipLaunchKernelGGL(pixtral_patch_merger_unfold2x2, dim3(linhas, 8u), dim3(256u), 0, stream,
                           d_x_norm_, d_merged_, h_m, w_m);
        checar("patch_merger_unfold");
        gemm(d_merged_, pesos_.patch_merger, d_proj_h_, linhas, OCULTO, MERGE_ENTRADA, 0u, "patch_merger_linear");
        gemm(d_proj_h_, pesos_.adapter_w_in, d_adapter_mid_, linhas, SAIDA_LLM, OCULTO, 0u, "adapter_w_in");
        const uint64_t tot_ad = uint64_t(linhas) * SAIDA_LLM;
        hipLaunchKernelGGL(pixtral_gelu_tanh_inplace, dim3(unsigned((tot_ad + 255ull) / 256ull)), dim3(256u), 0, stream,
                           d_adapter_mid_, tot_ad);
        checar("adapter_gelu");
        gemm(d_adapter_mid_, pesos_.adapter_w_out, d_saida_emb, linhas, SAIDA_LLM, SAIDA_LLM, 0u, "adapter_w_out");

        if (hipStreamSynchronize(stream) != hipSuccess) {
            throw std::runtime_error("ExecutorTorrePixtralHIP: hipStreamSynchronize failed");
        }
    }

private:
    void liberar_scratch() noexcept {
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            if (*it) (void)hipFree(*it);
        }
        alocacoes_.clear();
        d_pixels_ = nullptr;
        d_pos_h_ = nullptr;
        d_pos_w_ = nullptr;
        d_x_ = nullptr;
        d_x_norm_ = nullptr;
        d_q_ = nullptr;
        d_k_ = nullptr;
        d_v_ = nullptr;
        d_o_ = nullptr;
        d_ffn_g_ = nullptr;
        d_ffn_u_ = nullptr;
        d_merged_ = nullptr;
        d_proj_h_ = nullptr;
        d_adapter_mid_ = nullptr;
    }

    PesosTorrePixtralGPU pesos_;
    uint32_t linhas_max_ = 0u;
    std::vector<void*> alocacoes_;
    uint16_t* d_pixels_ = nullptr;
    int32_t* d_pos_h_ = nullptr;
    int32_t* d_pos_w_ = nullptr;
    uint16_t* d_x_ = nullptr;
    uint16_t* d_x_norm_ = nullptr;
    uint16_t* d_q_ = nullptr;
    uint16_t* d_k_ = nullptr;
    uint16_t* d_v_ = nullptr;
    uint16_t* d_o_ = nullptr;
    uint16_t* d_ffn_g_ = nullptr;
    uint16_t* d_ffn_u_ = nullptr;
    uint16_t* d_merged_ = nullptr;
    uint16_t* d_proj_h_ = nullptr;
    uint16_t* d_adapter_mid_ = nullptr;
};

}  // namespace megakernel::host_win::mistral5
