/**
 * Carregador streaming dos 4 shards oficiais do Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) para a GPU HIP.
 *
 * Responsabilidades:
 * - abrir `consolidated.safetensors.index.json` e os cabeçalhos dos 4 shards (`60.861` tensores) via `json_minimo.h`,
 *   validando cada chave com `classificar_tensor_mistral5`, exigindo dtype, shape, offsets e tamanho exatos por tensor
 *   e recusando tensores desconhecidos, duplicados ou ausentes;
 * - carregar os 29 blocos MoE (`28` do tronco + `1` de `mtp_layers.0`, `512` experts cada) em bancos pré-alocados com
 *   máscara de presença 4-bits por expert (`w1.weight`, `w2.weight`, `w1.weight_scale`, `w2.weight_scale`, cobertura
 *   100% obrigatória antes do uso), preservando os dados `MXFP4` (`U8`) intactos e comprimindo os 58 bancos de escalas
 *   `UE8M0` na GPU via `Delta-E8M0` lossless (`δ = 0`, roundtrip verificado em
 *   `comprimir_um_banco_moe_delta_e8m0_hip<196608>`) com liberação segura do bruto;
 * - carregar os 4 shards em paralelo (1 thread por shard, janelas sequenciais de 64 MiB no Windows/bare-metal ou
 *   16 MiB com `pread` + `posix_fadvise(POSIX_FADV_DONTNEED)` por fatia e retry com backoff em `ENOMEM` transitório do
 *   9p no POSIX/WSL2, liberação imediata de `buf_host` após tensores `> 64 MiB`, sincronização periódica de `hipMemcpy`
 *   no POSIX para conter `inactive_anon`, log de progresso por shard e quantização CPU livre de lock, serializando
 *   apenas alocações/cópias H2D sob mutex; sem duplicar o checkpoint em RAM) quantizando `BF16` para:
 *   - modo `NormalINT8`: `INT8` simétrico por canal (`int8_t[N, K] + float escala[N]`, imune a subnormais);
 *   - modo `FastMXFP4` (`--fast`): `MXFP4 W4A16` (`uint8_t[N, K/2] + uint8_t escala_e8m0[N, K/32]`) em `GDP L1..31`,
 *     `DSA`, `FFN Densa` e `Shared Experts`, `INT8` em `GDP L0`, `Indexador`, `MoE Latente/Router`, `MTP Denso` e
 *     `output` (`output_lm_head_int8`, deixando `output_lm_head = nullptr`), mantendo `tok_embeddings`/`normas`/`wide_residual`
 *     em `BF16` integral;
 * - gerenciar toda memória HIP de forma estritamente RAII (`PesosMistral5GPU`) com `validar_completude()` exaustiva
 *   de 100% dos ponteiros usados por `ExecutorMistral5HIP` (tronco + `mtp_layers.0` DSA + MoE + fusão).
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Portável Windows/Linux (C++20 + HIP runtime + `json_minimo.h`). Os 276 tensores da torre visual Pixtral
 *   são ignorados nesta carga de texto (ficam no shard dedicado `torre_visao.safetensors` extraído por
 *   `conversor_mistral5.py`).
 */
#pragma once

#include <hip/hip_runtime.h>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../native/gfx1151/modelos/mistral5_nano.h"
#include "../native/gfx1151/mxfp4_delta_e8m0.h"
#include "json_minimo.h"
#include "leiaute_pesos_mistral5.h"

namespace megakernel::host_win::mistral5 {

/** Piso mínimo normal para escalas de quantização (evita overflow `127/amax -> +inf` em subnormais BF16). */
inline constexpr float AMAX_MINIMO_NORMAL = 1.0e-30f;

/** Formato de armazenamento residente de uma projeção linear densa na GPU. */
enum class FormatoMatrizDensa : uint8_t {
    Ausente = 0,
    INT8PorCanal = 1,
    MXFP4Bloco32 = 2,
};

/** Descritor de uma matriz linear `[linhas, colunas]` residente na GPU (`INT8` por canal ou `MXFP4 W4A16`). */
struct MatrizDensaGPU {
    FormatoMatrizDensa formato = FormatoMatrizDensa::Ausente;
    uint32_t linhas = 0;
    uint32_t colunas = 0;
    uint8_t* dados = nullptr;        ///< `int8_t[N, K]` (INT8) ou `uint8_t[N, K/2]` (MXFP4)
    float* escalas_f32 = nullptr;    ///< `float[N]` quando `INT8PorCanal`
    uint8_t* escalas_e8m0 = nullptr; ///< `uint8_t[N, K/32]` quando `MXFP4Bloco32`
    uint8_t* dados_coluna = nullptr;   ///< cópia MXFP4 por coluna `[K, N/2]` para o decode esparso, ou nullptr
    uint8_t* escalas_coluna = nullptr; ///< `[K/32, N/2]` expoentes de 4 bits por coluna + `[K/32]` bases, ou nullptr

    /** @return bool verdadeiro se a matriz estiver alocada na GPU com ponteiros consistentes. */
    bool pronta() const noexcept {
        if (formato == FormatoMatrizDensa::INT8PorCanal) return dados != nullptr && escalas_f32 != nullptr;
        if (formato == FormatoMatrizDensa::MXFP4Bloco32) return dados != nullptr && escalas_e8m0 != nullptr;
        return false;
    }
};

/** Pesos residentes de uma conexão `wide_residual` (3 trilhas: `read_logit`, `write_logit`, `retention_logit`). */
struct PesosConexaoWideGPU {
    uint16_t* read_logit = nullptr;      ///< BF16[3]
    uint16_t* write_logit = nullptr;     ///< BF16[3]
    uint16_t* retention_logit = nullptr; ///< BF16[3]

    /** @return bool verdadeiro se os 3 vetores da conexão estiverem presentes. */
    bool completa() const noexcept {
        return read_logit != nullptr && write_logit != nullptr && retention_logit != nullptr;
    }
};

/** Pesos residentes de uma camada Gated DeltaProduct (`GDP`, 32 camadas) com projeções de entrada e conv1d fundidas. */
struct PesosCamadaGDPGPU {
    PesosConexaoWideGPU conexao;
    uint16_t* attn_norm = nullptr;  ///< BF16[3072]
    MatrizDensaGPU w_in_proj;       ///< [18432, 3072] fundida `[wq(3072) | wk(9216) | wv(4608) | wo_gate(1536)]`
    MatrizDensaGPU w_beta_decay;    ///< [96, 3072] INT8 fundida `[w_beta(72) | w_decay(24)]`
    MatrizDensaGPU wo;              ///< [3072, 1536]
    uint16_t* qkv_conv1d = nullptr; ///< BF16[16896, 4] fundida `[q_conv1d(3072) | k_conv1d(9216) | v_conv1d(4608)]`
    uint16_t* o_norm = nullptr;     ///< BF16[1536]
    uint16_t* a_log = nullptr;      ///< BF16[24]
    uint16_t* dt_bias = nullptr;    ///< BF16[24]
};

/** Pesos residentes de uma camada DSA Sparse-MQA `16:1` + Lightning Indexer (`8` tronco + `1` MTP). */
struct PesosCamadaDSAGPU {
    PesosConexaoWideGPU conexao;            ///< usado nas 8 camadas do tronco (ausente em `mtp_layers.0`)
    uint16_t* attn_norm = nullptr;          ///< BF16[3072]
    MatrizDensaGPU wq;                      ///< [4096, 3072]
    MatrizDensaGPU wk;                      ///< [256, 3072]
    MatrizDensaGPU wv;                      ///< [256, 3072]
    MatrizDensaGPU wo;                      ///< [3072, 4096]
    MatrizDensaGPU idx_wq_b;                ///< [512, 3072]
    MatrizDensaGPU idx_wk;                  ///< [128, 3072]
    MatrizDensaGPU idx_weights_proj;        ///< [4, 3072]
    uint16_t* idx_q_input_norm_w = nullptr; ///< BF16[3072]
    uint16_t* idx_q_input_norm_b = nullptr; ///< BF16[3072]
    uint16_t* idx_k_norm_w = nullptr;       ///< BF16[128]
    uint16_t* idx_k_norm_b = nullptr;       ///< BF16[128]
};

/** Pesos residentes de uma camada Dense FFN pura (`4` camadas: `L1, L3, L69, L71`). */
struct PesosCamadaDensaFFNGPU {
    PesosConexaoWideGPU conexao;
    uint16_t* ffn_norm = nullptr; ///< BF16[3072]
    MatrizDensaGPU w1;            ///< [12288, 3072]
    MatrizDensaGPU w2;            ///< [3072, 12288]
};

/** Pesos residentes de um bloco Shortcut Latent-MoE (`28` alvo + `1` MTP, `512` experts MXFP4 + Delta-E8M0). */
struct PesosBlocoMoEGPU {
    PesosConexaoWideGPU conexao_ffn;         ///< usado nos 28 blocos do tronco (ausente em `mtp_layers.0`)
    uint16_t* shortcut_read_logit = nullptr; ///< BF16[3] (usado nos 28 blocos do tronco)
    uint16_t* shortcut_pre_norm = nullptr;   ///< BF16[3072]
    uint16_t* ffn_norm = nullptr;            ///< BF16[3072]
    MatrizDensaGPU gate;                     ///< [512, 3072]
    float* router_biases = nullptr;          ///< F32[512]
    MatrizDensaGPU down_proj;                ///< [768, 3072]
    uint16_t* routed_norm = nullptr;         ///< BF16[768]
    MatrizDensaGPU up_proj;                  ///< [3072, 768]
    MatrizDensaGPU shared_w1;                ///< [4096, 3072]
    MatrizDensaGPU shared_w2;                ///< [3072, 4096]
    uint8_t* w1_dados = nullptr;             ///< U8[512, 4096, 384] MXFP4
    uint8_t* w1_escalas = nullptr;           ///< Delta-E8M0 (se `delta_e8m0=true`) ou U8[512, 4096, 24]
    uint8_t* w2_dados = nullptr;             ///< U8[512, 4096, 384] MXFP4 por coluna (`transpor_mxfp4`)
    uint8_t* w2_escalas = nullptr;           ///< U8[512, 128, 384] expoentes de 4 bits por coluna + U8[512, 128] bases (`empacotar_escalas_coluna`)
};

/** Pesos residentes da cabeça MTP (`mtp_layers.0`, `depth = 3`): fusão + DSA + Shortcut Latent-MoE + norm final. */
struct PesosMTPMistral5GPU {
    MatrizDensaGPU linear_fusao;    ///< `mtp_linear.weight` [3072, 6144]
    uint16_t* norm_oculto = nullptr; ///< `mtp_norm_h.weight` BF16[3072]
    uint16_t* norm_embed = nullptr;  ///< `mtp_norm_e.weight` BF16[3072]
    uint16_t* norm_final = nullptr;  ///< `mtp_norm.weight` BF16[3072]
    PesosCamadaDSAGPU dsa;           ///< `mtp_layers.0.attention.*` + `attention_norm`
    PesosBlocoMoEGPU moe;            ///< `mtp_layers.0.*` MoE + Shared Experts
};

/**
 * Contêiner RAII completo dos pesos residentes do Mistral 5 Nano na GPU HIP.
 *
 * @llmdoc Mantém lista `alocacoes_` de todo `hipMalloc` realizado durante a carga para garantir liberação integral
 *   tanto na destruição normal quanto em rollback de exceção no meio do carregamento.
 */
struct PesosMistral5GPU {
    ModoCargaMistral5 modo = ModoCargaMistral5::NormalINT8;
    bool delta_e8m0 = true;
    uint64_t bytes_alocados_total = 0;
    uint64_t bytes_economizados_delta = 0;

    uint16_t* tok_embeddings = nullptr;     ///< BF16[262144, 3072]
    uint16_t* output_lm_head = nullptr;     ///< BF16[262144, 3072] (NormalINT8) ou nullptr em FastMXFP4
    MatrizDensaGPU output_lm_head_int8{};   ///< INT8[262144, 3072] (FastMXFP4: 768 MiB, 2× banda em target e MTP)
    uint16_t* norm_final = nullptr;         ///< BF16[3072]
    uint16_t* wide_readout_logit = nullptr; ///< BF16[3]

    std::array<PesosCamadaGDPGPU, dimensoes_mistral5::CAMADAS_GDP> gdp{};
    std::array<PesosCamadaDSAGPU, dimensoes_mistral5::CAMADAS_DSA> dsa{};
    std::array<PesosCamadaDensaFFNGPU, dimensoes_mistral5::CAMADAS_DENSA> densa{};
    std::array<PesosBlocoMoEGPU, dimensoes_mistral5::CAMADAS_MOE> moe{};
    PesosMTPMistral5GPU mtp{};

    std::vector<void*> alocacoes_;

    /** @return void @llmdoc Zera todos os ponteiros e metadados sem liberar VRAM (usado após move e em `liberar`). */
    void zerar_campos_() noexcept {
        delta_e8m0 = false;
        bytes_alocados_total = 0;
        bytes_economizados_delta = 0;
        tok_embeddings = nullptr;
        output_lm_head = nullptr;
        output_lm_head_int8 = {};
        norm_final = nullptr;
        wide_readout_logit = nullptr;
        gdp = {};
        dsa = {};
        densa = {};
        moe = {};
        mtp = {};
    }

    PesosMistral5GPU() = default;
    PesosMistral5GPU(const PesosMistral5GPU&) = delete;
    PesosMistral5GPU& operator=(const PesosMistral5GPU&) = delete;
    PesosMistral5GPU(PesosMistral5GPU&& outro) noexcept { *this = std::move(outro); }
    PesosMistral5GPU& operator=(PesosMistral5GPU&& outro) noexcept {
        if (this != &outro) {
            liberar();
            modo = outro.modo;
            delta_e8m0 = outro.delta_e8m0;
            bytes_alocados_total = outro.bytes_alocados_total;
            bytes_economizados_delta = outro.bytes_economizados_delta;
            tok_embeddings = outro.tok_embeddings;
            output_lm_head = outro.output_lm_head;
            output_lm_head_int8 = outro.output_lm_head_int8;
            norm_final = outro.norm_final;
            wide_readout_logit = outro.wide_readout_logit;
            gdp = outro.gdp;
            dsa = outro.dsa;
            densa = outro.densa;
            moe = outro.moe;
            mtp = outro.mtp;
            alocacoes_ = std::move(outro.alocacoes_);
            outro.alocacoes_.clear();
            outro.zerar_campos_();
        }
        return *this;
    }

    /** @return void @llmdoc Libera todos os buffers HIP registrados sem lançar. */
    ~PesosMistral5GPU() { liberar(); }

    /**
     * Aloca `bytes` alinhados a 256 B na GPU e registra o ponteiro para liberação automática.
     *
     * @param bytes tamanho mínimo em bytes
     * @param etiqueta rótulo diagnóstico em caso de OOM
     * @param zerar quando verdadeiro, executa `hipMemset(ptr, 0, alinhado)`
     * @return void* ponteiro device válido
     * @throws std::runtime_error erro HIP ou `std::bad_alloc` sem vazamento na GPU
     */
    void* alocar(size_t bytes, const std::string& etiqueta, bool zerar = false) {
        const size_t alinhado = ((bytes + 255u) / 256u) * 256u;
        alocacoes_.reserve(alocacoes_.size() + 1u);
        void* ptr = nullptr;
        const hipError_t err = hipMalloc(&ptr, alinhado);
        if (err != hipSuccess || !ptr) {
            throw std::runtime_error("hipMalloc failed at " + etiqueta + " (" + std::to_string(alinhado) +
                                     " B): " + hipGetErrorString(err));
        }
        if (zerar) {
            const hipError_t ez = hipMemset(ptr, 0, alinhado);
            if (ez != hipSuccess) {
                (void)hipFree(ptr);
                throw std::runtime_error("hipMemset failed at " + etiqueta + ": " + hipGetErrorString(ez));
            }
        }
        alocacoes_.push_back(ptr);
        bytes_alocados_total += alinhado;
        return ptr;
    }

    /**
     * Registra um ponteiro já alocado externamente (ex.: retorno de `comprimir_um_banco_moe_delta_e8m0_hip`).
     *
     * @param ptr ponteiro device a assumir posse
     * @param bytes tamanho contabilizado
     * @return void
     * @llmdoc Chamar `alocacoes_.reserve(...)` antes de descartar o proprietário anterior impede qualquer vazamento.
     */
    void registrar_alocacao(void* ptr, size_t bytes) {
        if (!ptr) return;
        alocacoes_.push_back(ptr);
        bytes_alocados_total += bytes;
    }

    /** @return void @llmdoc Libera todas as alocações em ordem inversa e zera os ponteiros/descritores. */
    void liberar() noexcept {
        for (auto it = alocacoes_.rbegin(); it != alocacoes_.rend(); ++it) {
            if (*it) (void)hipFree(*it);
        }
        alocacoes_.clear();
        zerar_campos_();
    }

    /**
     * Valida que 100% dos ponteiros obrigatórios dos 44 blocos físicos, globais e MTP foram preenchidos.
     *
     * @return void
     * @throws std::runtime_error se qualquer tensor obrigatório estiver ausente
     * @llmdoc Cobre todos os tensores lidos por `ExecutorMistral5HIP` (incluindo conexões `wide_residual`,
     *   `shortcut_read_logit`, `shortcut_pre_norm`, `ffn_norm`, `idx_q_input_norm_*` e bloco completo `mtp_layers.0`).
     */
    void validar_completude() const {
        auto exigir = [](bool cond, const std::string& msg) {
            if (!cond) throw std::runtime_error("PesosMistral5GPU incomplete: missing " + msg);
        };
        exigir(tok_embeddings && (output_lm_head != nullptr || output_lm_head_int8.pronta()) &&
               norm_final && wide_readout_logit, "global tensors");
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_GDP; ++i) {
            const auto& g = gdp[i];
            exigir(g.conexao.completa() && g.attn_norm && g.w_in_proj.pronta() && g.w_beta_decay.pronta() &&
                   g.wo.pronta() && g.qkv_conv1d && g.o_norm && g.a_log && g.dt_bias,
                   "GDP layer " + std::to_string(i));
        }
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_DSA; ++i) {
            const auto& d = dsa[i];
            exigir(d.conexao.completa() && d.attn_norm && d.wq.pronta() && d.wk.pronta() && d.wv.pronta() &&
                   d.wo.pronta() && d.idx_wq_b.pronta() && d.idx_wk.pronta() && d.idx_weights_proj.pronta() &&
                   d.idx_q_input_norm_w && d.idx_q_input_norm_b && d.idx_k_norm_w && d.idx_k_norm_b,
                   "DSA layer " + std::to_string(i));
        }
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_DENSA; ++i) {
            const auto& f = densa[i];
            exigir(f.conexao.completa() && f.ffn_norm && f.w1.pronta() && f.w2.pronta(),
                   "dense FFN layer " + std::to_string(i));
        }
        for (int i = 0; i < dimensoes_mistral5::CAMADAS_MOE; ++i) {
            const auto& m = moe[i];
            exigir(m.conexao_ffn.completa() && m.shortcut_read_logit && m.shortcut_pre_norm && m.ffn_norm &&
                   m.gate.pronta() && m.router_biases && m.down_proj.pronta() && m.routed_norm &&
                   m.up_proj.pronta() && m.shared_w1.pronta() && m.shared_w2.pronta() &&
                   m.w1_dados && m.w1_escalas && m.w2_dados && m.w2_escalas,
                   "MoE block " + std::to_string(i));
        }
        exigir(mtp.linear_fusao.pronta() && mtp.norm_oculto && mtp.norm_embed && mtp.norm_final,
               "MTP fusion head/norms");
        exigir(mtp.dsa.attn_norm && mtp.dsa.wq.pronta() && mtp.dsa.wk.pronta() && mtp.dsa.wv.pronta() &&
               mtp.dsa.wo.pronta() && mtp.dsa.idx_wq_b.pronta() && mtp.dsa.idx_wk.pronta() &&
               mtp.dsa.idx_weights_proj.pronta() && mtp.dsa.idx_q_input_norm_w && mtp.dsa.idx_q_input_norm_b &&
               mtp.dsa.idx_k_norm_w && mtp.dsa.idx_k_norm_b,
               "MTP DSA layer");
        exigir(mtp.moe.ffn_norm && mtp.moe.shortcut_pre_norm && mtp.moe.gate.pronta() && mtp.moe.router_biases &&
               mtp.moe.down_proj.pronta() && mtp.moe.routed_norm && mtp.moe.up_proj.pronta() &&
               mtp.moe.shared_w1.pronta() && mtp.moe.shared_w2.pronta() &&
               mtp.moe.w1_dados && mtp.moe.w1_escalas && mtp.moe.w2_dados && mtp.moe.w2_escalas,
               "MTP MoE block");
    }
};

/** Converte `uint16_t` BF16 para `float` IEEE-754 no host. */
inline float host_bf16_para_f32(uint16_t v) noexcept {
    uint32_t u = uint32_t(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/**
 * Devolve o tamanho em bytes por elemento para um `dtype` safetensors suportado.
 *
 * @param dtype string do campo `"dtype"` do cabeçalho safetensors
 * @return size_t bytes por elemento (`1`, `2` ou `4`)
 * @throws std::runtime_error se `dtype` não for suportado
 */
inline size_t bytes_por_elemento_dtype(std::string_view dtype) {
    if (dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3") return 1u;
    if (dtype == "BF16" || dtype == "F16") return 2u;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4u;
    throw std::runtime_error("unsupported safetensors dtype: " + std::string(dtype));
}

/**
 * Valida estritamente `dtype`, `shape` e `tam` de um tensor antes de interpretá-lo ou copiá-lo para a GPU.
 *
 * @param meta objeto JSON do tensor no cabeçalho safetensors
 * @param nome chave canônica do tensor
 * @param dtype_esperado dtype esperado (`"BF16"`, `"F32"` ou `"U8"`)
 * @param shape_esperada dimensões exatas esperadas
 * @param tam tamanho em bytes extraído de `data_offsets`
 * @return void
 * @throws std::runtime_error se `dtype`, `shape` ou `tam` divergirem
 */
inline void validar_meta_tensor(const json::Valor& meta, const std::string& nome, std::string_view dtype_esperado,
                                std::initializer_list<uint32_t> shape_esperada, size_t tam) {
    const std::string dtype = meta["dtype"].str();
    if (dtype != dtype_esperado) {
        throw std::runtime_error("invalid dtype in " + nome + ": expected " + std::string(dtype_esperado) +
                                 ", obtido " + dtype);
    }
    const auto& shp = meta["shape"].lista;
    if (shp.size() != shape_esperada.size()) {
        throw std::runtime_error("invalid rank in " + nome + ": expected " + std::to_string(shape_esperada.size()) +
                                 ", obtido " + std::to_string(shp.size()));
    }
    uint64_t nelem = 1ull;
    size_t idx = 0u;
    for (uint32_t dim_esp : shape_esperada) {
        const int64_t dim_obt = shp[idx].inteiro();
        if (dim_obt != int64_t(dim_esp)) {
            throw std::runtime_error("invalid shape in " + nome + " eixo " + std::to_string(idx) + ": expected " +
                                     std::to_string(dim_esp) + ", obtido " + std::to_string(dim_obt));
        }
        nelem *= uint64_t(dim_esp);
        ++idx;
    }
    const uint64_t bytes_esp = nelem * bytes_por_elemento_dtype(dtype_esperado);
    if (uint64_t(tam) != bytes_esp) {
        throw std::runtime_error("invalid byte size in " + nome + ": expected " + std::to_string(bytes_esp) +
                                 ", obtido " + std::to_string(tam));
    }
}

/** Buffers host de uma matriz já quantizada em INT8 simétrico por canal (prontos para upload HIP). */
struct MatrizINT8Host {
    std::vector<int8_t> dados;
    std::vector<float> escalas;
};

/** Buffers host de uma matriz já quantizada em OCP MXFP4 bloco 32 (prontos para upload HIP). */
struct MatrizMXFP4Host {
    std::vector<uint8_t> dados;
    std::vector<uint8_t> escalas;
};

/**
 * Quantiza uma matriz BF16 `[linhas, colunas]` no host para `INT8` simétrico por canal (`[-127, 127]`), sem tocar GPU.
 *
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas N
 * @param colunas número de colunas K
 * @param nome etiqueta para erro
 * @return MatrizINT8Host buffers quantizados prontos para cópia H2D
 * @throws std::runtime_error em elemento não-finito
 * @llmdoc Livre de estado compartilhado (thread-safe para quantização paralela entre shards). Linhas com
 *   `amax < AMAX_MINIMO_NORMAL` recebem `s = 1.0f` e `int8 = 0`, impedindo overflow em subnormais BF16.
 */
inline MatrizINT8Host quantizar_bf16_para_int8_host(const uint16_t* bf16, uint32_t linhas, uint32_t colunas,
                                                    const std::string& nome) {
    MatrizINT8Host out;
    out.dados.resize(size_t(linhas) * colunas);
    out.escalas.resize(linhas);
    for (uint32_t r = 0; r < linhas; ++r) {
        const uint16_t* src = bf16 + size_t(r) * colunas;
        float amax = 0.0f;
        for (uint32_t c = 0; c < colunas; ++c) {
            const float v = host_bf16_para_f32(src[c]);
            if (!std::isfinite(v)) throw std::runtime_error("non-finite value in " + nome);
            amax = std::max(amax, std::fabs(v));
        }
        int8_t* dst = out.dados.data() + size_t(r) * colunas;
        if (amax < AMAX_MINIMO_NORMAL) {
            out.escalas[r] = 1.0f;
            std::memset(dst, 0, colunas);
            continue;
        }
        const float s = amax / 127.0f;
        const float inv = 127.0f / amax;
        out.escalas[r] = s;
        for (uint32_t c = 0; c < colunas; ++c) {
            const int qi = static_cast<int>(std::lrintf(host_bf16_para_f32(src[c]) * inv));
            dst[c] = static_cast<int8_t>(std::clamp(qi, -127, 127));
        }
    }
    return out;
}

/**
 * Quantiza uma matriz BF16 `[linhas, colunas]` (`colunas % 32 == 0`) no host para OCP MXFP4 (E2M1 + UE8M0), sem GPU.
 *
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas N
 * @param colunas número de colunas K (múltiplo de 32)
 * @param nome etiqueta para erro
 * @return MatrizMXFP4Host buffers empacotados prontos para cópia H2D
 * @throws std::runtime_error em K não múltiplo de 32 ou valor não-finito
 * @llmdoc Livre de estado compartilhado (thread-safe para quantização paralela entre shards). Grupos com
 *   `amax < AMAX_MINIMO_NORMAL` recebem `e8m0 = 0` e nibbles `0`, evitando subnormais/overflow.
 */
inline MatrizMXFP4Host quantizar_bf16_para_mxfp4_host(const uint16_t* bf16, uint32_t linhas, uint32_t colunas,
                                                      const std::string& nome) {
    if (colunas % 32u != 0u) {
        throw std::runtime_error("MXFP4 requires a column count that is a multiple of 32 in " + nome);
    }
    constexpr float TAB_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t grupos = colunas / 32u;
    MatrizMXFP4Host out;
    out.dados.resize(size_t(linhas) * (colunas / 2u));
    out.escalas.resize(size_t(linhas) * grupos);
    for (uint32_t r = 0; r < linhas; ++r) {
        const uint16_t* src = bf16 + size_t(r) * colunas;
        uint8_t* dst_p = out.dados.data() + size_t(r) * (colunas / 2u);
        uint8_t* dst_s = out.escalas.data() + size_t(r) * grupos;
        for (uint32_t g = 0; g < grupos; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (uint32_t i = 0; i < 32u; ++i) {
                const float v = host_bf16_para_f32(src[g * 32u + i]);
                if (!std::isfinite(v)) throw std::runtime_error("non-finite value in " + nome);
                vals[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            if (amax < AMAX_MINIMO_NORMAL) {
                dst_s[g] = 0u;
                std::memset(dst_p + g * 16u, 0, 16u);
                continue;
            }
            int exp_i = 0;
            (void)std::frexp(amax / 6.0f, &exp_i);
            const int codigo = std::clamp(exp_i + 127, 1, 240);
            const uint8_t e8m0 = static_cast<uint8_t>(codigo);
            const float inv_esc = 1.0f / std::ldexp(1.0f, codigo - 127);
            dst_s[g] = e8m0;
            for (uint32_t b = 0; b < 16u; ++b) {
                auto quant_nib = [&](float x) -> uint8_t {
                    const uint8_t sinal = (x < 0.0f) ? 8u : 0u;
                    const float ax = std::fabs(x) * inv_esc;
                    uint8_t best = 0u;
                    float best_d = std::fabs(ax - TAB_E2M1[0]);
                    for (uint8_t k = 1u; k < 8u; ++k) {
                        const float d = std::fabs(ax - TAB_E2M1[k]);
                        if (d < best_d) { best_d = d; best = k; }
                    }
                    return static_cast<uint8_t>(sinal | best);
                };
                dst_p[g * 16u + b] = static_cast<uint8_t>(quant_nib(vals[2u * b]) | (quant_nib(vals[2u * b + 1u]) << 4));
            }
        }
    }
    return out;
}

/**
 * Aloca e sobe uma matriz INT8 já quantizada no host para `PesosMistral5GPU`.
 *
 * @param pesos contêiner RAII dono das alocações HIP
 * @param host buffers quantizados no host
 * @param linhas número de linhas N
 * @param colunas número de colunas K
 * @param nome etiqueta diagnóstica
 * @return MatrizDensaGPU descritor pronto na GPU
 */
inline MatrizDensaGPU subir_matriz_int8_gpu(PesosMistral5GPU& pesos, const MatrizINT8Host& host,
                                            uint32_t linhas, uint32_t colunas, const std::string& nome) {
    MatrizDensaGPU m{};
    m.formato = FormatoMatrizDensa::INT8PorCanal;
    m.linhas = linhas;
    m.colunas = colunas;
    m.dados = static_cast<uint8_t*>(pesos.alocar(host.dados.size(), nome + ".int8"));
    m.escalas_f32 = static_cast<float*>(pesos.alocar(host.escalas.size() * sizeof(float), nome + ".esc"));
    if (hipMemcpy(m.dados, host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(m.escalas_f32, host.escalas.data(), host.escalas.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
    return m;
}

/**
 * Sobe uma faixa de linhas INT8 já quantizada no host para o deslocamento `linha_ini` de `dst`.
 *
 * @param dst matriz densa INT8 pré-alocada na GPU
 * @param linha_ini linha inicial em `dst`
 * @param host buffers quantizados no host
 * @param linhas número de linhas da submatriz
 * @param colunas número de colunas (`== dst.colunas`)
 * @param nome etiqueta diagnóstica
 * @return void
 */
inline void subir_faixa_int8_gpu(MatrizDensaGPU& dst, uint32_t linha_ini, const MatrizINT8Host& host,
                                 uint32_t linhas, uint32_t colunas, const std::string& nome) {
    if (dst.formato != FormatoMatrizDensa::INT8PorCanal || dst.colunas != colunas || linha_ini + linhas > dst.linhas) {
        throw std::runtime_error("subir_faixa_int8_gpu: invalid target bounds at " + nome);
    }
    if (hipMemcpy(dst.dados + size_t(linha_ini) * colunas, host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(dst.escalas_f32 + linha_ini, host.escalas.data(), host.escalas.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
}

/**
 * Aloca e sobe uma matriz MXFP4 já quantizada no host para `PesosMistral5GPU`.
 *
 * @param pesos contêiner RAII dono das alocações HIP
 * @param host buffers quantizados no host
 * @param linhas número de linhas N
 * @param colunas número de colunas K (múltiplo de 32)
 * @param nome etiqueta diagnóstica
 * @return MatrizDensaGPU descritor pronto na GPU
 */
inline MatrizDensaGPU subir_matriz_mxfp4_gpu(PesosMistral5GPU& pesos, const MatrizMXFP4Host& host,
                                             uint32_t linhas, uint32_t colunas, const std::string& nome) {
    MatrizDensaGPU m{};
    m.formato = FormatoMatrizDensa::MXFP4Bloco32;
    m.linhas = linhas;
    m.colunas = colunas;
    m.dados = static_cast<uint8_t*>(pesos.alocar(host.dados.size(), nome + ".mxfp4"));
    m.escalas_e8m0 = static_cast<uint8_t*>(pesos.alocar(host.escalas.size(), nome + ".e8m0"));
    if (hipMemcpy(m.dados, host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(m.escalas_e8m0, host.escalas.data(), host.escalas.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
    return m;
}

/**
 * Sobe uma faixa de linhas MXFP4 já quantizada no host para o deslocamento `linha_ini` de `dst`.
 *
 * @param dst matriz densa MXFP4 pré-alocada na GPU
 * @param linha_ini linha inicial em `dst`
 * @param host buffers quantizados no host
 * @param linhas número de linhas da submatriz
 * @param colunas número de colunas (`== dst.colunas`, múltiplo de 32)
 * @param nome etiqueta diagnóstica
 * @return void
 */
inline void subir_faixa_mxfp4_gpu(MatrizDensaGPU& dst, uint32_t linha_ini, const MatrizMXFP4Host& host,
                                  uint32_t linhas, uint32_t colunas, const std::string& nome) {
    if (dst.formato != FormatoMatrizDensa::MXFP4Bloco32 || dst.colunas != colunas ||
        (colunas % 32u) != 0u || linha_ini + linhas > dst.linhas) {
        throw std::runtime_error("subir_faixa_mxfp4_gpu: invalid target bounds at " + nome);
    }
    const uint32_t grupos = colunas / 32u;
    if (hipMemcpy(dst.dados + size_t(linha_ini) * (colunas / 2u), host.dados.data(), host.dados.size(), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(dst.escalas_e8m0 + size_t(linha_ini) * grupos, host.escalas.data(), host.escalas.size(), hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("hipMemcpy failed at " + nome);
    }
}

/**
 * Quantiza uma matriz BF16 `[linhas, colunas]` no host para `INT8` simétrico por canal (`[-127, 127]`) e envia à GPU.
 *
 * @param pesos contêiner RAII dono das alocações HIP
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas N
 * @param colunas número de colunas K
 * @param nome etiqueta para erro
 * @return MatrizDensaGPU descritor pronto na GPU (`FormatoMatrizDensa::INT8PorCanal`)
 * @throws std::runtime_error em erro HIP ou elemento não-finito
 */
inline MatrizDensaGPU enviar_matriz_int8_gpu(PesosMistral5GPU& pesos, const uint16_t* bf16,
                                             uint32_t linhas, uint32_t colunas, const std::string& nome) {
    const auto host = quantizar_bf16_para_int8_host(bf16, linhas, colunas, nome);
    return subir_matriz_int8_gpu(pesos, host, linhas, colunas, nome);
}

/**
 * Quantiza uma faixa de linhas BF16 `[linhas, colunas]` para `INT8` por canal e grava no deslocamento `linha_ini`.
 *
 * @param dst matriz densa INT8 pré-alocada na GPU
 * @param linha_ini linha inicial em `dst`
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas da submatriz
 * @param colunas número de colunas (`== dst.colunas`)
 * @param nome etiqueta para diagnóstico
 * @return void
 */
inline void gravar_faixa_int8_gpu(MatrizDensaGPU& dst, uint32_t linha_ini, const uint16_t* bf16,
                                  uint32_t linhas, uint32_t colunas, const std::string& nome) {
    const auto host = quantizar_bf16_para_int8_host(bf16, linhas, colunas, nome);
    subir_faixa_int8_gpu(dst, linha_ini, host, linhas, colunas, nome);
}

/**
 * Quantiza uma faixa de linhas BF16 `[linhas, colunas]` para `MXFP4` e grava no deslocamento `linha_ini`.
 *
 * @param dst matriz densa MXFP4 pré-alocada na GPU
 * @param linha_ini linha inicial em `dst`
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas da submatriz
 * @param colunas número de colunas (`== dst.colunas`, múltiplo de 32)
 * @param nome etiqueta para diagnóstico
 * @return void
 */
inline void gravar_faixa_mxfp4_gpu(MatrizDensaGPU& dst, uint32_t linha_ini, const uint16_t* bf16,
                                   uint32_t linhas, uint32_t colunas, const std::string& nome) {
    const auto host = quantizar_bf16_para_mxfp4_host(bf16, linhas, colunas, nome);
    subir_faixa_mxfp4_gpu(dst, linha_ini, host, linhas, colunas, nome);
}

/**
 * Quantiza uma matriz BF16 `[linhas, colunas]` (`colunas % 32 == 0`) para OCP MXFP4 (E2M1 + UE8M0) e envia à GPU.
 *
 * @param pesos contêiner RAII dono das alocações HIP
 * @param bf16 buffer host `[linhas * colunas]`
 * @param linhas número de linhas N
 * @param colunas número de colunas K (múltiplo de 32)
 * @param nome etiqueta para erro
 * @return MatrizDensaGPU descritor pronto na GPU (`FormatoMatrizDensa::MXFP4Bloco32`)
 * @throws std::runtime_error em K não múltiplo de 32, valor não-finito ou erro HIP
 */
inline MatrizDensaGPU enviar_matriz_mxfp4_gpu(PesosMistral5GPU& pesos, const uint16_t* bf16,
                                              uint32_t linhas, uint32_t colunas, const std::string& nome) {
    const auto host = quantizar_bf16_para_mxfp4_host(bf16, linhas, colunas, nome);
    return subir_matriz_mxfp4_gpu(pesos, host, linhas, colunas, nome);
}

/**
 * Copia um tensor bruto (BF16/F32) do host para um novo buffer HIP registrado em `pesos`.
 *
 * @param pesos contêiner RAII dono da alocação
 * @param dados bytes lidos do shard
 * @param bytes tamanho exato em bytes
 * @param nome etiqueta diagnóstica
 * @return void* ponteiro device preenchido
 */
inline void* enviar_bruto_gpu(PesosMistral5GPU& pesos, const void* dados, size_t bytes, const std::string& nome) {
    void* dst = pesos.alocar(bytes, nome);
    if (hipMemcpy(dst, dados, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        throw std::runtime_error("raw hipMemcpy failed at " + nome);
    }
    return dst;
}

/**
 * Comprime no lugar um banco de escalas `E8M0` dos 512 experts do Mistral 5 Nano via `Delta-E8M0` (`NUM_SB = 196608`)
 * com verificação de roundtrip `δ = 0` e libera o buffer bruto temporário sem risco de double-free ou leak.
 *
 * @param pesos contêiner RAII que assumirá a posse do banco final
 * @param bruto_dev ponteiro device temporário (`hipMalloc` externo, sempre consumido ou liberado aqui)
 * @param bytes_brutos tamanho do banco bruto (`50.331.648 B`)
 * @param nome etiqueta diagnóstica
 * @return uint8_t* ponteiro device final (comprimido se `pesos.delta_e8m0`, senão o próprio bruto registrado)
 * @llmdoc Reserva capacidade em `pesos.alocacoes_` antes de liberar `bruto_dev`, eliminando double-free e vazamento.
 */
inline uint8_t* finalizar_banco_escalas_moe(PesosMistral5GPU& pesos, uint8_t* bruto_dev,
                                            uint32_t bytes_brutos, const std::string& nome) {
    if (!pesos.delta_e8m0) {
        if (bruto_dev) (void)hipFree(bruto_dev);
        throw std::invalid_argument("finalizar_banco_escalas_moe: Mistral 5 Nano requires delta_e8m0=true");
    }
    constexpr uint32_t SB = dimensoes_mistral5::MOE_W1_SB_POR_BANCO;
    uint8_t* comp_ptr = nullptr;
    try {
        pesos.alocacoes_.reserve(pesos.alocacoes_.size() + 1u);
        const auto comp = ::mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<SB>(bruto_dev, bytes_brutos, nome);
        comp_ptr = comp.ptr_dev;
        (void)hipFree(bruto_dev);
        bruto_dev = nullptr;
        pesos.registrar_alocacao(comp_ptr, comp.bytes_alinhados256);
        comp_ptr = nullptr;
        if (bytes_brutos > comp.bytes_alinhados256) {
            pesos.bytes_economizados_delta += (bytes_brutos - comp.bytes_alinhados256);
        }
        return comp.ptr_dev;
    } catch (...) {
        if (comp_ptr) (void)hipFree(comp_ptr);
        if (bruto_dev) (void)hipFree(bruto_dev);
        throw;
    }
}

/**
 * Transpõe pesos MXFP4 de `[linhas, colunas]` para `[colunas, linhas]`.
 *
 * @param origem `[linhas, colunas / 2]` U8 (nibble baixo = coluna par)
 * @param destino `[colunas, linhas / 2]` U8 (nibble baixo = linha par)
 * @param linhas múltiplo de 16
 * @param colunas múltiplo de 16
 * @return void
 * @llmdoc A entrada das `w2` sai de `sqReLU` e é zero exato em ~88% das colunas nos experts, ~72% nas densas e ~50% no ramo
 *   compartilhado: por coluna, o decode lê só as que contam. A troca é feita em duas etapas, pares de nibbles e depois blocos
 *   de 8x8 bytes.
 */
inline void transpor_mxfp4(const uint8_t* origem, uint8_t* destino, size_t linhas, size_t colunas) {
    const size_t BK = colunas / 2u, BL = linhas / 2u;
    if (BL % 8u != 0u || BK % 8u != 0u) throw std::runtime_error("transpor_mxfp4: dimensions must be multiples of 16");
    std::vector<uint8_t> pares(8u * 2u * BK);
    uint8_t* baixos = pares.data();                        // [8 pares de linhas][BK]: colunas pares
    uint8_t* altos = baixos + 8u * BK;                     // colunas ímpares
    for (size_t p0 = 0u; p0 < BL; p0 += 8u) {
        for (size_t p = 0u; p < 8u; ++p) {
            const uint8_t* a = origem + (2u * (p0 + p)) * BK;
            const uint8_t* b = a + BK;
            for (size_t j = 0u; j < BK; ++j) {
                baixos[p * BK + j] = uint8_t((a[j] & 0x0Fu) | (b[j] << 4));
                altos[p * BK + j] = uint8_t((a[j] >> 4) | (b[j] & 0xF0u));
            }
        }
        for (size_t metade = 0u; metade < 2u; ++metade) {
            const uint8_t* m = (metade == 0u) ? baixos : altos;
            for (size_t j0 = 0u; j0 < BK; j0 += 8u) {
                uint64_t x[8];
                for (size_t p = 0u; p < 8u; ++p) std::memcpy(&x[p], m + p * BK + j0, 8u);
                auto trocar = [&](size_t dist, uint32_t desloca, uint64_t mascara) {
                    for (size_t p = 0u; p < 8u; ++p) {
                        if (p & dist) continue;
                        const uint64_t d = ((x[p] >> desloca) ^ x[p + dist]) & mascara;
                        x[p] ^= d << desloca;
                        x[p + dist] ^= d;
                    }
                };
                trocar(4u, 32u, 0x00000000FFFFFFFFull);
                trocar(2u, 16u, 0x0000FFFF0000FFFFull);
                trocar(1u, 8u, 0x00FF00FF00FF00FFull);
                for (size_t c = 0u; c < 8u; ++c) std::memcpy(destino + (2u * (j0 + c) + metade) * BL + p0, &x[c], 8u);
            }
        }
    }
}

/**
 * Empacota escalas E8M0 por coluna, em 4 bits acima de uma base por bloco de 32 colunas.
 *
 * @param origem `[L, G]` U8 expoentes por linha e bloco
 * @param destino `[G, L / 2]` U8, dois expoentes por byte (nibble baixo = linha par)
 * @param bases `[G]` U8 saída: o expoente original é `bases[bloco] + nibble`
 * @param L linhas (par)
 * @param G blocos de 32 colunas
 * @param nome etiqueta diagnóstica
 * @return void
 * @throws std::runtime_error se a faixa de um bloco passar de 15 ou houver escala não finita
 */
inline void empacotar_escalas_coluna(const uint8_t* origem, uint8_t* destino, uint8_t* bases, size_t L, size_t G, const std::string& nome) {
    for (size_t g = 0u; g < G; ++g) {
        uint8_t menor = 255u, maior = 0u;
        for (size_t l = 0u; l < L; ++l) {
            menor = std::min(menor, origem[l * G + g]);
            maior = std::max(maior, origem[l * G + g]);
        }
        if (maior - menor > 15 || maior > 240u) {
            throw std::runtime_error("scale exponents outside the 4-bit range in " + nome);
        }
        bases[g] = menor;
        for (size_t p = 0u; p < L / 2u; ++p) {
            destino[g * (L / 2u) + p] = uint8_t((origem[2u * p * G + g] - menor) | ((origem[(2u * p + 1u) * G + g] - menor) << 4));
        }
    }
}

/**
 * Extrai e valida o índice numérico de expert (`0..511`) e o sufixo a partir de `*.experts.<id>.<sub>`.
 *
 * @param nome nome canônico do tensor
 * @param exp_id_out índice validado em `[0, 512)`
 * @param sub_out sufixo após `experts.<id>.`
 * @return void
 * @throws std::runtime_error se o formato ou intervalo for inválido
 */
inline void extrair_expert_id_e_sufixo(const std::string& nome, uint32_t& exp_id_out, std::string& sub_out) {
    const size_t pos_exp = nome.find(".experts.");
    if (pos_exp == std::string::npos) {
        throw std::runtime_error("invalid expert tensor name: " + nome);
    }
    const size_t p_ini = pos_exp + 9u;
    const size_t p_fim = nome.find('.', p_ini);
    if (p_fim == std::string::npos || p_fim == p_ini || (p_fim - p_ini) > 3u) {
        throw std::runtime_error("invalid expert index in " + nome);
    }
    uint32_t id = 0u;
    for (size_t i = p_ini; i < p_fim; ++i) {
        const char c = nome[i];
        if (c < '0' || c > '9') {
            throw std::runtime_error("non-numeric expert index in " + nome);
        }
        id = id * 10u + uint32_t(c - '0');
    }
    if (id >= uint32_t(dimensoes_mistral5::EXPERTS)) {
        throw std::runtime_error("expert index outside the range [0, 512) in " + nome);
    }
    exp_id_out = id;
    sub_out = nome.substr(p_fim + 1u);
}

/**
 * Carrega integralmente o checkpoint Mistral 5 Nano (4 shards safetensors) em `PesosMistral5GPU` na GPU HIP.
 *
 * @param pasta_pesos diretório contendo `consolidated.safetensors.index.json` e os 4 shards `.safetensors`
 * @param modo `ModoCargaMistral5::NormalINT8` (`δ = 0`) ou `ModoCargaMistral5::FastMXFP4` (`--fast`)
 * @param usar_delta_e8m0 ativa compressão lossless `Delta-E8M0` nos 29 bancos de escalas de `w1` do MoE
 * @return PesosMistral5GPU pesos completos, validados e prontos para `ExecutorMistral5HIP`
 * @throws std::runtime_error se índice, shard, tensor, dtype, dimensão, completude ou `hipMalloc` falhar
 * @llmdoc Lê os 4 shards em paralelo (1 worker por shard em janelas sequenciais de 64 MiB e quantização CPU fora do
 *   mutex), conferindo estritamente `dtype`, `shape`, `data_offsets`, unicidade e completude de todos os
 *   `29 × 512 × 4` subtensores dos experts e de todos os blocos densos/MTP.
 */
inline PesosMistral5GPU carregar_pesos_mistral5_gpu(const std::filesystem::path& pasta_pesos,
                                                    ModoCargaMistral5 modo = ModoCargaMistral5::NormalINT8,
                                                    bool usar_delta_e8m0 = true) {
    using namespace dimensoes_mistral5;
    if (!usar_delta_e8m0) {
        throw std::invalid_argument("carregar_pesos_mistral5_gpu: Mistral 5 Nano requires mxfp4_delta_e8m0=1");
    }
    const auto arq_indice = pasta_pesos / "consolidated.safetensors.index.json";
    std::ifstream f_idx(arq_indice, std::ios::binary);
    if (!f_idx) throw std::runtime_error("index not found: " + arq_indice.string());
    const std::string texto_idx((std::istreambuf_iterator<char>(f_idx)), std::istreambuf_iterator<char>());
    const auto root_idx = json::analisar(texto_idx);
    const auto& mapa = root_idx["weight_map"];

    std::vector<std::string> shards;
    {
        std::unordered_map<std::string, bool> vistos;
        for (size_t i = 0; i < mapa.chaves.size(); ++i) {
            const std::string& sh = mapa.valores[i].str();
            if (vistos.emplace(sh, true).second) shards.push_back(sh);
        }
        std::sort(shards.begin(), shards.end());
    }
    if (shards.empty()) throw std::runtime_error("empty weight_map in " + arq_indice.string());

    PesosMistral5GPU pesos;
    pesos.modo = modo;
    pesos.delta_e8m0 = usar_delta_e8m0;

    constexpr uint32_t BYTES_W1_EXP = uint32_t(MOE_INTERMEDIARIO) * (MOE_LATENTE / 2u);
    constexpr uint32_t BYTES_W2_EXP = uint32_t(MOE_LATENTE) * (MOE_INTERMEDIARIO / 2u);
    constexpr uint32_t ESC_W1_EXP = uint32_t(MOE_INTERMEDIARIO) * MOE_W1_GRUPOS_K;
    constexpr uint32_t BYTES_ESC_BANCO = uint32_t(EXPERTS) * ESC_W1_EXP;

    std::array<uint8_t*, CAMADAS_MOE + 1> esc_w1_bruto{};
    std::array<std::array<uint8_t, EXPERTS>, CAMADAS_MOE + 1> exp_mask{};
    std::array<uint8_t, CAMADAS_GDP> gdp_in_mask{};
    std::array<uint8_t, CAMADAS_GDP> gdp_conv_mask{};

    constexpr uint32_t GDP_LINHAS_IN = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V + GDP_DIM_SAIDA;       // 18432
    constexpr uint32_t GDP_LINHAS_BD = GDP_LINHAS_BETA + GDP_LINHAS_DECAY;                       // 96
    constexpr uint32_t GDP_CANAIS_QKV = GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V;                       // 16896

    auto limpar_brutos = [&]() noexcept {
        for (auto*& p : esc_w1_bruto) if (p) { (void)hipFree(p); p = nullptr; }
    };

    try {
        // Pré-aloca as matrizes fundidas de entrada e conv1d das 32 camadas GDP (streaming em ordem arbitrária dos shards).
        // Sem hipMemset em massa: `gdp_in_mask == 0x3Fu`, `gdp_conv_mask == 0x07u` e `exp_mask == 0x0Fu` exigem 100% de
        // sobrescrita antes do uso, evitando enfileirar ~48 GiB de hipMemset assíncronos (timeout 30 s no WSL2 /dev/dxg).
        for (size_t gi = 0; gi < CAMADAS_GDP; ++gi) {
            auto& g = pesos.gdp[gi];
            const std::string tag = "gdp" + std::to_string(gi);
            const bool usar_mxfp4 = (modo == ModoCargaMistral5::FastMXFP4 && gi > 0u);
            g.w_in_proj.linhas = GDP_LINHAS_IN;
            g.w_in_proj.colunas = OCULTO;
            if (usar_mxfp4) {
                g.w_in_proj.formato = FormatoMatrizDensa::MXFP4Bloco32;
                g.w_in_proj.dados = static_cast<uint8_t*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * (OCULTO / 2u), tag + ".in_proj.mxfp4", false));
                g.w_in_proj.escalas_e8m0 = static_cast<uint8_t*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * (OCULTO / 32u), tag + ".in_proj.e8m0", false));
            } else {
                g.w_in_proj.formato = FormatoMatrizDensa::INT8PorCanal;
                g.w_in_proj.dados = static_cast<uint8_t*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * OCULTO, tag + ".in_proj.int8", false));
                g.w_in_proj.escalas_f32 = static_cast<float*>(
                    pesos.alocar(size_t(GDP_LINHAS_IN) * sizeof(float), tag + ".in_proj.esc", false));
            }
            g.w_beta_decay.formato = FormatoMatrizDensa::INT8PorCanal;
            g.w_beta_decay.linhas = GDP_LINHAS_BD;
            g.w_beta_decay.colunas = OCULTO;
            g.w_beta_decay.dados = static_cast<uint8_t*>(
                pesos.alocar(size_t(GDP_LINHAS_BD) * OCULTO, tag + ".bd.int8", false));
            g.w_beta_decay.escalas_f32 = static_cast<float*>(
                pesos.alocar(size_t(GDP_LINHAS_BD) * sizeof(float), tag + ".bd.esc", false));
            g.qkv_conv1d = static_cast<uint16_t*>(
                pesos.alocar(size_t(GDP_CANAIS_QKV) * GDP_CONV * sizeof(uint16_t), tag + ".qkv_conv1d", false));
        }

        for (size_t m = 0; m < CAMADAS_MOE + 1; ++m) {
            PesosBlocoMoEGPU& dst = (m < CAMADAS_MOE) ? pesos.moe[m] : pesos.mtp.moe;
            const std::string tag = (m < CAMADAS_MOE) ? ("moe" + std::to_string(m)) : "mtp_moe";
            dst.w1_dados = static_cast<uint8_t*>(
                pesos.alocar(size_t(EXPERTS) * BYTES_W1_EXP, tag + ".w1_dados", false));
            dst.w2_dados = static_cast<uint8_t*>(
                pesos.alocar(size_t(EXPERTS) * BYTES_W2_EXP, tag + ".w2_dados", false));
            dst.w2_escalas = static_cast<uint8_t*>(
                pesos.alocar(size_t(EXPERTS) * (MOE_W2_BYTES_ESC_EXPERT + MOE_W2_GRUPOS_K), tag + ".w2_escalas", false));
            if (hipMalloc(reinterpret_cast<void**>(&esc_w1_bruto[m]), BYTES_ESC_BANCO) != hipSuccess) {
                throw std::runtime_error("hipMalloc of raw MoE scales failed at " + tag);
            }
        }

        uint64_t tam_janela_seq = 64ull << 20;
        uint64_t pedido_max_posix = 64ull << 20;
#if !defined(_WIN32)
        {
            struct statfs stfs{};
            constexpr unsigned long V9FS_MAGIC_WSL = 0x01021997ul;
            if (::statfs(pasta_pesos.c_str(), &stfs) == 0 &&
                static_cast<unsigned long>(stfs.f_type) == V9FS_MAGIC_WSL) {
                tam_janela_seq = 16ull << 20;
                pedido_max_posix = 512ull << 10;
            }
        }
#endif
        int dev_ativo = 0;
        if (hipGetDevice(&dev_ativo) != hipSuccess) {
            throw std::runtime_error("hipGetDevice failed before parallel shard load");
        }
        std::mutex mtx_gpu;
        std::mutex mtx_log;
        std::mutex mtx_erro;
        std::exception_ptr primeiro_erro;
        std::atomic<bool> cancelar{false};
        auto registrar_erro_worker = [&](std::exception_ptr ep) noexcept {
            cancelar.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(mtx_erro);
            if (!primeiro_erro) primeiro_erro = ep;
        };
#if !defined(_WIN32)
        size_t copias_h2d_desde_sync = 0u;
        size_t bytes_h2d_desde_sync = 0u;
        auto contabilizar_sync_posix_sob_lock = [&](size_t bytes_copiados) {
            copias_h2d_desde_sync += 1u;
            bytes_h2d_desde_sync += bytes_copiados;
            if (bytes_copiados >= (64ull << 20) || copias_h2d_desde_sync >= 128u ||
                bytes_h2d_desde_sync >= (128ull << 20)) {
                const hipError_t es = hipDeviceSynchronize();
                if (es != hipSuccess) {
                    throw std::runtime_error(std::string("hipDeviceSynchronize failed during shard load: ") +
                                             hipGetErrorString(es));
                }
                copias_h2d_desde_sync = 0u;
                bytes_h2d_desde_sync = 0u;
            }
        };
#else
        auto contabilizar_sync_posix_sob_lock = [&](size_t) {};
#endif

        /** Leitor RAII de shard: `std::ifstream` no Windows; `open`/`fstat`/`pread` + `DONTNEED` + backoff `ENOMEM` no POSIX. */
        class LeitorShardMistral5 {
        public:
            LeitorShardMistral5(const std::filesystem::path& caminho, uint64_t pedido_max,
                                const std::atomic<bool>& cancelar_ref)
                : nome_(caminho.filename().string()), pedido_max_(pedido_max), cancelar_(cancelar_ref) {
#if defined(_WIN32)
                fs_.open(caminho, std::ios::binary | std::ios::ate);
                if (!fs_) throw std::runtime_error("shard not found: " + caminho.string());
                const std::streamoff off = fs_.tellg();
                if (off < 8) throw std::runtime_error("shard smaller than 8 bytes: " + nome_);
                tam_arq_ = uint64_t(off);
                fs_.seekg(0, std::ios::beg);
#else
                int tent_open = 0;
                while (true) {
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    fd_ = ::open(caminho.c_str(), O_RDONLY);
                    if (fd_ >= 0) break;
                    const int e = errno;
                    if (e == EINTR) continue;
                    if (e == ENOMEM && tent_open < 32 && !cancelar_.load(std::memory_order_relaxed)) {
                        ++tent_open;
                        const unsigned espera_ms = std::min<unsigned>(500u, 50u * unsigned(tent_open));
                        std::this_thread::sleep_for(std::chrono::milliseconds(espera_ms));
                        continue;
                    }
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    throw std::runtime_error("open failed for " + caminho.string() + ": errno " + std::to_string(e));
                }
                struct stat st{};
                int tent_stat = 0;
                while (true) {
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        ::close(fd_);
                        fd_ = -1;
                        cancelado_ = true;
                        return;
                    }
                    if (::fstat(fd_, &st) == 0) break;
                    const int e = errno;
                    if (e == EINTR) continue;
                    if (e == ENOMEM && tent_stat < 32 && !cancelar_.load(std::memory_order_relaxed)) {
                        ++tent_stat;
                        const unsigned espera_ms = std::min<unsigned>(500u, 50u * unsigned(tent_stat));
                        std::this_thread::sleep_for(std::chrono::milliseconds(espera_ms));
                        continue;
                    }
                    ::close(fd_);
                    fd_ = -1;
                    if (cancelar_.load(std::memory_order_relaxed)) {
                        cancelado_ = true;
                        return;
                    }
                    throw std::runtime_error("fstat failed for " + nome_ + ": errno " + std::to_string(e));
                }
                if (st.st_size < 8) {
                    ::close(fd_);
                    fd_ = -1;
                    throw std::runtime_error("shard smaller than 8 bytes: " + nome_);
                }
                tam_arq_ = uint64_t(st.st_size);
#endif
            }
            LeitorShardMistral5(const LeitorShardMistral5&) = delete;
            LeitorShardMistral5& operator=(const LeitorShardMistral5&) = delete;
            ~LeitorShardMistral5() {
#if !defined(_WIN32)
                if (fd_ >= 0) {
                    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
                    ::close(fd_);
                }
#endif
            }
            bool cancelado() const noexcept { return cancelado_; }
            uint64_t tamanho() const noexcept { return tam_arq_; }
            /** Lê `n` bytes em `pos`; retorna `false` sem lançar se outro worker sinalizou `cancelar_`. */
            bool ler_em(uint64_t pos, void* destino, size_t n, const std::string& contexto) {
                auto* dst = static_cast<uint8_t*>(destino);
#if defined(_WIN32)
                if (cancelar_.load(std::memory_order_relaxed)) return false;
                fs_.clear();
                fs_.seekg(std::streamoff(pos), std::ios::beg);
                fs_.read(reinterpret_cast<char*>(dst), std::streamsize(n));
                if (!fs_) {
                    if (cancelar_.load(std::memory_order_relaxed)) return false;
                    throw std::runtime_error("truncated read in " + nome_ + " (" + contexto + ")");
                }
                return true;
#else
                size_t feitos = 0;
                uint64_t ped_atual = pedido_max_;
                int tentativas_enomem = 0;
                while (feitos < n) {
                    if (cancelar_.load(std::memory_order_relaxed)) return false;
                    const size_t ped = size_t(std::min<uint64_t>(ped_atual, uint64_t(n - feitos)));
                    const ssize_t r = ::pread(fd_, dst + feitos, ped, off_t(pos + feitos));
                    if (r < 0) {
                        const int e = errno;
                        if (e == EINTR) continue;
                        if (cancelar_.load(std::memory_order_relaxed)) return false;
                        if (e == ENOMEM && tentativas_enomem < 32) {
                            ++tentativas_enomem;
                            if (ped_atual > 32768u) {
                                ped_atual = std::max<uint64_t>(32768u, ped_atual / 2u);
                            }
                            const unsigned espera_ms = std::min<unsigned>(500u, 50u * unsigned(tentativas_enomem));
                            std::this_thread::sleep_for(std::chrono::milliseconds(espera_ms));
                            continue;
                        }
                        throw std::runtime_error("read error in " + nome_ + " (" + contexto + "): errno " +
                                                 std::to_string(e));
                    }
                    if (r == 0) {
                        throw std::runtime_error("truncated read in " + nome_ + " (" + contexto + ")");
                    }
                    tentativas_enomem = 0;
                    (void)::posix_fadvise(fd_, off_t(pos + feitos), off_t(r), POSIX_FADV_DONTNEED);
                    feitos += size_t(r);
                }
                return true;
#endif
            }
        private:
            std::string nome_;
            uint64_t pedido_max_ = 64ull << 20;
            uint64_t tam_arq_ = 0;
            const std::atomic<bool>& cancelar_;
            bool cancelado_ = false;
#if defined(_WIN32)
            std::ifstream fs_;
#else
            int fd_ = -1;
#endif
        };

        auto carregar_um_shard = [&](const std::string& nome_shard) {
            if (cancelar.load(std::memory_order_relaxed)) return;
            if (hipSetDevice(dev_ativo) != hipSuccess) {
                throw std::runtime_error("hipSetDevice failed in shard worker: " + nome_shard);
            }
            const auto arq_sh = pasta_pesos / nome_shard;
            LeitorShardMistral5 leitor(arq_sh, pedido_max_posix, cancelar);
            if (leitor.cancelado()) return;
            const uint64_t tam_arq = leitor.tamanho();

            uint64_t tam_cab = 0;
            if (!leitor.ler_em(0u, &tam_cab, 8u, "header_len")) return;
            if (tam_cab == 0 || tam_cab > (64ull << 20) || 8ull + tam_cab > tam_arq) {
                throw std::runtime_error("invalid safetensors header in " + nome_shard);
            }
            std::string cab_txt(size_t(tam_cab), '\0');
            if (!leitor.ler_em(8u, cab_txt.data(), size_t(tam_cab), "header")) return;
            const auto cab = json::analisar(cab_txt);
            const uint64_t base_dados = 8ull + tam_cab;
            const uint64_t max_dados = tam_arq - base_dados;

            struct ItemShard {
                uint64_t ini;
                uint64_t fim;
                size_t idx_cab;
                ClassificacaoTensorMistral5 cls;
            };
            std::vector<ItemShard> itens_shard;
            itens_shard.reserve(cab.chaves.size());
            for (size_t k = 0; k < cab.chaves.size(); ++k) {
                const std::string& nome = cab.chaves[k];
                if (nome == "__metadata__") continue;
                const auto cls = classificar_tensor_mistral5(nome);
                if (cls.grupo == GrupoTensorMistral5::Desconhecido) {
                    throw std::runtime_error("unknown tensor in the Mistral 5 Nano checkpoint: " + nome);
                }
                if (!cls.vai_no_residente_texto) continue;  // Torre Pixtral vai em torre_visao.safetensors
                if (cls.eh_escala && termina_com(nome, ".qscale_weight")) continue;  // Escalas de referência BF16
                const auto& meta = cab.valores[k];
                const auto& offs = meta["data_offsets"];
                if (offs.tipo != json::Valor::Tipo::LISTA || offs.lista.size() != 2u) {
                    throw std::runtime_error("invalid data_offsets in " + nome);
                }
                const int64_t ini_i = offs.lista[0].inteiro();
                const int64_t fim_i = offs.lista[1].inteiro();
                if (ini_i < 0 || fim_i < ini_i || uint64_t(fim_i) > max_dados) {
                    throw std::runtime_error("data_offsets outside the shard bounds in " + nome);
                }
                itens_shard.push_back({uint64_t(ini_i), uint64_t(fim_i), k, cls});
            }
            // Leitura 100% sequencial por deslocamento em janelas (64 MiB NVMe / 16 MiB WSL2 9p, paralela entre shards).
            std::sort(itens_shard.begin(), itens_shard.end(),
                      [](const ItemShard& a, const ItemShard& b) { return a.ini < b.ini; });

            std::vector<uint8_t> janela_arq;
            janela_arq.reserve(size_t(tam_janela_seq));
            std::vector<uint8_t> buf_host;
            std::vector<uint8_t> buf_w2;                   // `w2` do expert já por coluna
            uint64_t jan_ini = 0u, jan_fim = 0u;
            uint64_t bytes_itens_total = 0u;
            for (const auto& it : itens_shard) bytes_itens_total += (it.fim - it.ini);
            uint64_t bytes_itens_lidos = 0u;
            unsigned proximo_marco_pct = 25u;
            constexpr size_t TETO_CAPACIDADE_BUF_HOST = 64ull << 20;

            for (const auto& it : itens_shard) {
                if (cancelar.load(std::memory_order_relaxed)) return;
                const size_t k = it.idx_cab;
                const std::string& nome = cab.chaves[k];
                const auto& cls = it.cls;
                const auto& meta = cab.valores[k];
                const uint64_t ini = it.ini;
                const size_t tam = size_t(it.fim - it.ini);
                struct LiberarBufGrande {
                    std::vector<uint8_t>& buf;
                    ~LiberarBufGrande() {
                        if (buf.capacity() > TETO_CAPACIDADE_BUF_HOST) {
                            std::vector<uint8_t>().swap(buf);
                        }
                    }
                } liberar_buf_grande{buf_host};
                buf_host.resize(tam);
                if (tam <= tam_janela_seq) {
                    if (ini < jan_ini || it.fim > jan_fim) {
                        const uint64_t ler_tam = std::min<uint64_t>(tam_janela_seq, max_dados - ini);
                        janela_arq.resize(size_t(ler_tam));
                        if (!leitor.ler_em(base_dados + ini, janela_arq.data(), size_t(ler_tam), nome)) return;
                        jan_ini = ini;
                        jan_fim = ini + ler_tam;
                    }
                    std::memcpy(buf_host.data(), janela_arq.data() + size_t(ini - jan_ini), tam);
                } else {
                    if (!leitor.ler_em(base_dados + ini, buf_host.data(), tam, nome)) return;
                }
                if (cancelar.load(std::memory_order_relaxed)) return;

                auto registrar_progresso_pos_upload = [&]() {
                    bytes_itens_lidos += uint64_t(tam);
                    if (bytes_itens_total > 0u) {
                        const unsigned pct = unsigned((bytes_itens_lidos * 100u) / bytes_itens_total);
                        if (pct >= proximo_marco_pct) {
                            while (proximo_marco_pct <= pct && proximo_marco_pct < 100u) proximo_marco_pct += 25u;
                            if (pct >= 100u) proximo_marco_pct = 101u;
                            std::lock_guard<std::mutex> lk(mtx_log);
                            std::fprintf(stderr, "resident load %s: %u%% (%.2f/%.2f GiB)\n",
                                         nome_shard.c_str(), pct,
                                         double(bytes_itens_lidos) / double(1ull << 30),
                                         double(bytes_itens_total) / double(1ull << 30));
                            std::fflush(stderr);
                        }
                    }
                };

                // `por_coluna`: a matriz recebe a saída de uma `sqReLU` e ganha uma cópia por coluna para o decode esparso.
                auto gravar_densa = [&](MatrizDensaGPU& dst, uint32_t n_esp, uint32_t k_esp, bool permite_fast, bool por_coluna = false) {
                    validar_meta_tensor(meta, nome, "BF16", {n_esp, k_esp}, tam);
                    if (permite_fast && modo == ModoCargaMistral5::FastMXFP4 && (k_esp % 32u == 0u)) {
                        const auto host = quantizar_bf16_para_mxfp4_host(
                            reinterpret_cast<const uint16_t*>(buf_host.data()), n_esp, k_esp, nome);
                        std::vector<uint8_t> dados_col, esc_col;
                        if (por_coluna) {
                            dados_col.resize(host.dados.size());
                            transpor_mxfp4(host.dados.data(), dados_col.data(), n_esp, k_esp);
                            const size_t blocos = k_esp / 32u, bytes_nib = blocos * (n_esp / 2u);
                            esc_col.resize(bytes_nib + blocos);
                            empacotar_escalas_coluna(host.escalas.data(), esc_col.data(), esc_col.data() + bytes_nib, n_esp, blocos, nome);
                        }
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if (dst.pronta()) throw std::runtime_error("tensor denso duplicado: " + nome);
                        dst = subir_matriz_mxfp4_gpu(pesos, host, n_esp, k_esp, nome);
                        if (por_coluna) {
                            dst.dados_coluna = static_cast<uint8_t*>(enviar_bruto_gpu(pesos, dados_col.data(), dados_col.size(), nome + ".col"));
                            dst.escalas_coluna = static_cast<uint8_t*>(enviar_bruto_gpu(pesos, esc_col.data(), esc_col.size(), nome + ".col.e8m0"));
                        }
                        contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() + dados_col.size() + esc_col.size());
                    } else {
                        const auto host = quantizar_bf16_para_int8_host(
                            reinterpret_cast<const uint16_t*>(buf_host.data()), n_esp, k_esp, nome);
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if (dst.pronta()) throw std::runtime_error("tensor denso duplicado: " + nome);
                        dst = subir_matriz_int8_gpu(pesos, host, n_esp, k_esp, nome);
                        contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                    }
                };

                auto gravar_bf16 = [&](uint16_t*& dst, std::initializer_list<uint32_t> shp_esp) {
                    validar_meta_tensor(meta, nome, "BF16", shp_esp, tam);
                    std::lock_guard<std::mutex> lk(mtx_gpu);
                    if (dst != nullptr) throw std::runtime_error("tensor BF16 duplicado: " + nome);
                    dst = static_cast<uint16_t*>(enviar_bruto_gpu(pesos, buf_host.data(), tam, nome));
                    contabilizar_sync_posix_sob_lock(tam);
                };

                auto gravar_f32 = [&](float*& dst, std::initializer_list<uint32_t> shp_esp) {
                    validar_meta_tensor(meta, nome, "F32", shp_esp, tam);
                    std::lock_guard<std::mutex> lk(mtx_gpu);
                    if (dst != nullptr) throw std::runtime_error("tensor F32 duplicado: " + nome);
                    dst = static_cast<float*>(enviar_bruto_gpu(pesos, buf_host.data(), tam, nome));
                    contabilizar_sync_posix_sob_lock(tam);
                };

                // 1) Globais
                if (cls.grupo == GrupoTensorMistral5::Global) {
                    if (nome == "tok_embeddings.weight") gravar_bf16(pesos.tok_embeddings, {VOCABULARIO, OCULTO});
                    else if (nome == "output.weight") {
                        if (modo == ModoCargaMistral5::FastMXFP4) {
                            gravar_densa(pesos.output_lm_head_int8, VOCABULARIO, OCULTO, false);
                        } else {
                            gravar_bf16(pesos.output_lm_head, {VOCABULARIO, OCULTO});
                        }
                    }
                    else if (nome == "norm.weight") gravar_bf16(pesos.norm_final, {OCULTO});
                    else if (nome == "wide_residual_readout.read_logit") gravar_bf16(pesos.wide_readout_logit, {WIDE_RESIDUAL_RAMOS});
                    else throw std::runtime_error("tensor global inesperado: " + nome);
                    registrar_progresso_pos_upload();
                    continue;
                }

                // 2) Experts roteados MXFP4 (alvo + MTP)
                if (cls.grupo == GrupoTensorMistral5::ExpertRoteadoMXFP4 ||
                    cls.grupo == GrupoTensorMistral5::MTPRoteadoMXFP4) {
                    uint32_t exp_id = 0u;
                    std::string sub;
                    extrair_expert_id_e_sufixo(nome, exp_id, sub);
                    const size_t m_idx = (cls.grupo == GrupoTensorMistral5::MTPRoteadoMXFP4)
                        ? size_t(CAMADAS_MOE)
                        : size_t(BLOCOS_FISICOS[cls.bloco_fisico].indice_moe);
                    PesosBlocoMoEGPU& dst = (m_idx < CAMADAS_MOE) ? pesos.moe[m_idx] : pesos.mtp.moe;
                    void* alvo = nullptr;
                    const uint8_t* fonte = buf_host.data();
                    size_t tam_gpu = tam;
                    std::array<uint8_t, MOE_W2_GRUPOS_K> bases_esc{};
                    uint8_t bit = 0u;
                    if (sub == "w1.weight") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_INTERMEDIARIO, MOE_LATENTE / 2u}, tam);
                        alvo = dst.w1_dados + size_t(exp_id) * BYTES_W1_EXP;
                        bit = 0x01u;
                    } else if (sub == "w2.weight") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_LATENTE, MOE_INTERMEDIARIO / 2u}, tam);
                        alvo = dst.w2_dados + size_t(exp_id) * BYTES_W2_EXP;
                        buf_w2.resize(BYTES_W2_EXP);
                        transpor_mxfp4(buf_host.data(), buf_w2.data(), MOE_LATENTE, MOE_INTERMEDIARIO);
                        fonte = buf_w2.data();
                        bit = 0x02u;
                    } else if (sub == "w1.weight_scale") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_INTERMEDIARIO, MOE_W1_GRUPOS_K}, tam);
                        alvo = esc_w1_bruto[m_idx] + size_t(exp_id) * ESC_W1_EXP;
                        bit = 0x04u;
                    } else if (sub == "w2.weight_scale") {
                        validar_meta_tensor(meta, nome, "U8", {MOE_LATENTE, MOE_W2_GRUPOS_K}, tam);
                        alvo = dst.w2_escalas + size_t(exp_id) * MOE_W2_BYTES_ESC_EXPERT;
                        buf_w2.resize(MOE_W2_BYTES_ESC_EXPERT);
                        empacotar_escalas_coluna(buf_host.data(), buf_w2.data(), bases_esc.data(), MOE_LATENTE, MOE_W2_GRUPOS_K, nome);
                        fonte = buf_w2.data();
                        tam_gpu = MOE_W2_BYTES_ESC_EXPERT;
                        bit = 0x08u;
                    } else {
                        throw std::runtime_error("subtensor expert inesperado: " + nome);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if ((exp_mask[m_idx][exp_id] & bit) != 0u) {
                            throw std::runtime_error("subtensor expert duplicado: " + nome);
                        }
                        if (hipMemcpy(alvo, fonte, tam_gpu, hipMemcpyHostToDevice) != hipSuccess ||
                            (bit == 0x08u && hipMemcpy(dst.w2_escalas + size_t(EXPERTS) * MOE_W2_BYTES_ESC_EXPERT + size_t(exp_id) * bases_esc.size(),
                                                       bases_esc.data(), bases_esc.size(), hipMemcpyHostToDevice) != hipSuccess)) {
                            throw std::runtime_error("expert hipMemcpy failed at " + nome);
                        }
                        exp_mask[m_idx][exp_id] |= bit;
                        contabilizar_sync_posix_sob_lock(tam);
                    }
                    registrar_progresso_pos_upload();
                    continue;
                }

                // 3) MTP compartilhado e denso (nomes exatos verificados em consolidated.safetensors.index.json)
                if (cls.grupo == GrupoTensorMistral5::MTPCompartilhado) {
                    if (nome == "mtp_layers.0.shared_experts.w1.weight") gravar_densa(pesos.mtp.moe.shared_w1, SHARED_INTERMEDIARIO, OCULTO, false);
                    else if (nome == "mtp_layers.0.shared_experts.w2.weight") gravar_densa(pesos.mtp.moe.shared_w2, OCULTO, SHARED_INTERMEDIARIO, false);
                    else throw std::runtime_error("subtensor MTPCompartilhado inesperado: " + nome);
                    registrar_progresso_pos_upload();
                    continue;
                }
                if (cls.grupo == GrupoTensorMistral5::MTPDenso) {
                    if (nome == "mtp_linear.weight") gravar_densa(pesos.mtp.linear_fusao, OCULTO, 2u * OCULTO, false);
                    else if (nome == "mtp_norm_h.weight") gravar_bf16(pesos.mtp.norm_oculto, {OCULTO});
                    else if (nome == "mtp_norm_e.weight") gravar_bf16(pesos.mtp.norm_embed, {OCULTO});
                    else if (nome == "mtp_norm.weight") gravar_bf16(pesos.mtp.norm_final, {OCULTO});
                    else if (nome == "mtp_layers.0.attention_norm.weight") gravar_bf16(pesos.mtp.dsa.attn_norm, {OCULTO});
                    else if (nome == "mtp_layers.0.attention.wq.weight") gravar_densa(pesos.mtp.dsa.wq, DSA_DIM_Q, OCULTO, false);
                    else if (nome == "mtp_layers.0.attention.wk.weight") gravar_densa(pesos.mtp.dsa.wk, DSA_DIM_CABECA, OCULTO, false);
                    else if (nome == "mtp_layers.0.attention.wv.weight") gravar_densa(pesos.mtp.dsa.wv, DSA_DIM_CABECA, OCULTO, false);
                    else if (nome == "mtp_layers.0.attention.wo.weight") gravar_densa(pesos.mtp.dsa.wo, OCULTO, DSA_DIM_Q, false);
                    else if (nome == "mtp_layers.0.attention.indexer.wq_b.weight") gravar_densa(pesos.mtp.dsa.idx_wq_b, DSA_IDX_DIM_Q, OCULTO, false);
                    else if (nome == "mtp_layers.0.attention.indexer.wk.weight") gravar_densa(pesos.mtp.dsa.idx_wk, DSA_IDX_DIM, OCULTO, false);
                    else if (nome == "mtp_layers.0.attention.indexer.weights_proj.weight") gravar_densa(pesos.mtp.dsa.idx_weights_proj, DSA_IDX_CABECAS, OCULTO, false);
                    else if (nome == "mtp_layers.0.attention.indexer.q_input_norm.weight") gravar_bf16(pesos.mtp.dsa.idx_q_input_norm_w, {OCULTO});
                    else if (nome == "mtp_layers.0.attention.indexer.q_input_norm.bias") gravar_bf16(pesos.mtp.dsa.idx_q_input_norm_b, {OCULTO});
                    else if (nome == "mtp_layers.0.attention.indexer.k_norm.weight") gravar_bf16(pesos.mtp.dsa.idx_k_norm_w, {DSA_IDX_DIM});
                    else if (nome == "mtp_layers.0.attention.indexer.k_norm.bias") gravar_bf16(pesos.mtp.dsa.idx_k_norm_b, {DSA_IDX_DIM});
                    else if (nome == "mtp_layers.0.ffn_norm.weight") gravar_bf16(pesos.mtp.moe.ffn_norm, {OCULTO});
                    else if (nome == "mtp_layers.0.shortcut_moe_pre_norm.weight") gravar_bf16(pesos.mtp.moe.shortcut_pre_norm, {OCULTO});
                    else if (nome == "mtp_layers.0.gate.weight") gravar_densa(pesos.mtp.moe.gate, EXPERTS, OCULTO, false);
                    else if (nome == "mtp_layers.0.router_biases") gravar_f32(pesos.mtp.moe.router_biases, {EXPERTS});
                    else if (nome == "mtp_layers.0.routed_expert_down_proj.weight") gravar_densa(pesos.mtp.moe.down_proj, MOE_LATENTE, OCULTO, false);
                    else if (nome == "mtp_layers.0.routed_expert_norm.weight") gravar_bf16(pesos.mtp.moe.routed_norm, {MOE_LATENTE});
                    else if (nome == "mtp_layers.0.routed_expert_up_proj.weight") gravar_densa(pesos.mtp.moe.up_proj, OCULTO, MOE_LATENTE, false);
                    else throw std::runtime_error("subtensor MTPDenso inesperado: " + nome);
                    registrar_progresso_pos_upload();
                    continue;
                }

                // 4) Camadas do tronco (44 blocos físicos)
                const auto& desc = BLOCOS_FISICOS[cls.bloco_fisico];
                const size_t pos_sub = nome.find('.', 7u) + 1u;
                const std::string_view sub(nome.data() + pos_sub, nome.size() - pos_sub);

                if (cls.grupo == GrupoTensorMistral5::GDP) {
                    const size_t gi = size_t(desc.indice_gdp);
                    auto& g = pesos.gdp[gi];
                    const bool fast_ok = (desc.indice_gdp > 0);  // L0 GDP permanece em INT8
                    auto gravar_in_faixa = [&](uint32_t lin_ini, uint32_t n_lin, uint8_t bit) {
                        validar_meta_tensor(meta, nome, "BF16", {n_lin, OCULTO}, tam);
                        if (g.w_in_proj.formato == FormatoMatrizDensa::MXFP4Bloco32) {
                            const auto host = quantizar_bf16_para_mxfp4_host(
                                reinterpret_cast<const uint16_t*>(buf_host.data()), n_lin, OCULTO, nome);
                            std::lock_guard<std::mutex> lk(mtx_gpu);
                            if ((gdp_in_mask[gi] & bit) != 0u) throw std::runtime_error("tensor GDP duplicado: " + nome);
                            subir_faixa_mxfp4_gpu(g.w_in_proj, lin_ini, host, n_lin, OCULTO, nome);
                            gdp_in_mask[gi] |= bit;
                            contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size());
                        } else {
                            const auto host = quantizar_bf16_para_int8_host(
                                reinterpret_cast<const uint16_t*>(buf_host.data()), n_lin, OCULTO, nome);
                            std::lock_guard<std::mutex> lk(mtx_gpu);
                            if ((gdp_in_mask[gi] & bit) != 0u) throw std::runtime_error("tensor GDP duplicado: " + nome);
                            subir_faixa_int8_gpu(g.w_in_proj, lin_ini, host, n_lin, OCULTO, nome);
                            gdp_in_mask[gi] |= bit;
                            contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                        }
                    };
                    auto gravar_bd_faixa = [&](uint32_t lin_ini, uint32_t n_lin, uint8_t bit) {
                        validar_meta_tensor(meta, nome, "BF16", {n_lin, OCULTO}, tam);
                        const auto host = quantizar_bf16_para_int8_host(
                            reinterpret_cast<const uint16_t*>(buf_host.data()), n_lin, OCULTO, nome);
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if ((gdp_in_mask[gi] & bit) != 0u) throw std::runtime_error("tensor GDP duplicado: " + nome);
                        subir_faixa_int8_gpu(g.w_beta_decay, lin_ini, host, n_lin, OCULTO, nome);
                        gdp_in_mask[gi] |= bit;
                        contabilizar_sync_posix_sob_lock(host.dados.size() + host.escalas.size() * sizeof(float));
                    };
                    auto gravar_conv_faixa = [&](uint32_t canal_ini, uint32_t n_canais, uint8_t bit) {
                        validar_meta_tensor(meta, nome, "BF16", {n_canais, GDP_CONV}, tam);
                        std::lock_guard<std::mutex> lk(mtx_gpu);
                        if ((gdp_conv_mask[gi] & bit) != 0u) throw std::runtime_error("tensor GDP conv duplicado: " + nome);
                        if (hipMemcpy(g.qkv_conv1d + size_t(canal_ini) * GDP_CONV, buf_host.data(), tam,
                                      hipMemcpyHostToDevice) != hipSuccess) {
                            throw std::runtime_error("hipMemcpy failed at " + nome);
                        }
                        gdp_conv_mask[gi] |= bit;
                        contabilizar_sync_posix_sob_lock(tam);
                    };
                    if (sub == "attention.wq.weight") gravar_in_faixa(0u, GDP_DIM_Q, 0x01u);
                    else if (sub == "attention.wk.weight") gravar_in_faixa(GDP_DIM_Q, GDP_DIM_K, 0x02u);
                    else if (sub == "attention.wv.weight") gravar_in_faixa(GDP_DIM_Q + GDP_DIM_K, GDP_DIM_V, 0x04u);
                    else if (sub == "attention.wo_gate.weight") gravar_in_faixa(GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V, GDP_DIM_SAIDA, 0x08u);
                    else if (sub == "attention.w_beta.weight") gravar_bd_faixa(0u, GDP_LINHAS_BETA, 0x10u);
                    else if (sub == "attention.w_decay.weight") gravar_bd_faixa(GDP_LINHAS_BETA, GDP_LINHAS_DECAY, 0x20u);
                    else if (sub == "attention.wo.weight") gravar_densa(g.wo, OCULTO, GDP_DIM_SAIDA, fast_ok);
                    else if (sub == "attention.q_conv1d.weight") gravar_conv_faixa(0u, GDP_DIM_Q, 0x01u);
                    else if (sub == "attention.k_conv1d.weight") gravar_conv_faixa(GDP_DIM_Q, GDP_DIM_K, 0x02u);
                    else if (sub == "attention.v_conv1d.weight") gravar_conv_faixa(GDP_DIM_Q + GDP_DIM_K, GDP_DIM_V, 0x04u);
                    else if (sub == "attention.o_norm.weight") gravar_bf16(g.o_norm, {GDP_DIM_SAIDA});
                    else if (sub == "attention.decay.A_log") gravar_bf16(g.a_log, {GDP_CABECAS_V});
                    else if (sub == "attention.decay.dt_bias") gravar_bf16(g.dt_bias, {GDP_CABECAS_V});
                    else throw std::runtime_error("subtensor GDP inesperado: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::DSA) {
                    auto& d = pesos.dsa[desc.indice_dsa];
                    if (sub == "attention.wq.weight") gravar_densa(d.wq, DSA_DIM_Q, OCULTO, true);
                    else if (sub == "attention.wk.weight") gravar_densa(d.wk, DSA_DIM_CABECA, OCULTO, true);
                    else if (sub == "attention.wv.weight") gravar_densa(d.wv, DSA_DIM_CABECA, OCULTO, true);
                    else if (sub == "attention.wo.weight") gravar_densa(d.wo, OCULTO, DSA_DIM_Q, true);
                    else throw std::runtime_error("subtensor DSA inesperado: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::IndexadorDSA) {
                    auto& d = pesos.dsa[desc.indice_dsa];
                    if (sub == "attention.indexer.wq_b.weight") gravar_densa(d.idx_wq_b, DSA_IDX_DIM_Q, OCULTO, false);
                    else if (sub == "attention.indexer.wk.weight") gravar_densa(d.idx_wk, DSA_IDX_DIM, OCULTO, false);
                    else if (sub == "attention.indexer.weights_proj.weight") gravar_densa(d.idx_weights_proj, DSA_IDX_CABECAS, OCULTO, false);
                    else if (sub == "attention.indexer.q_input_norm.weight") gravar_bf16(d.idx_q_input_norm_w, {OCULTO});
                    else if (sub == "attention.indexer.q_input_norm.bias") gravar_bf16(d.idx_q_input_norm_b, {OCULTO});
                    else if (sub == "attention.indexer.k_norm.weight") gravar_bf16(d.idx_k_norm_w, {DSA_IDX_DIM});
                    else if (sub == "attention.indexer.k_norm.bias") gravar_bf16(d.idx_k_norm_b, {DSA_IDX_DIM});
                    else throw std::runtime_error("subtensor IndexadorDSA inesperado: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::FFNDensa) {
                    auto& f = pesos.densa[desc.indice_densa];
                    if (sub == "ffn.ffn.w1.weight") gravar_densa(f.w1, DENSA_INTERMEDIARIO, OCULTO, true);
                    else if (sub == "ffn.ffn.w2.weight") gravar_densa(f.w2, OCULTO, DENSA_INTERMEDIARIO, true, true);
                    else throw std::runtime_error("subtensor FFNDensa inesperado: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::ExpertCompartilhado) {
                    auto& m = pesos.moe[desc.indice_moe];
                    if (sub == "shared_experts.w1.weight") gravar_densa(m.shared_w1, SHARED_INTERMEDIARIO, OCULTO, true);
                    else if (sub == "shared_experts.w2.weight") gravar_densa(m.shared_w2, OCULTO, SHARED_INTERMEDIARIO, true, true);
                    else throw std::runtime_error("subtensor ExpertCompartilhado inesperado: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::MoELatente) {
                    auto& m = pesos.moe[desc.indice_moe];
                    if (sub == "gate.weight") gravar_densa(m.gate, EXPERTS, OCULTO, false);
                    else if (sub == "router_biases") gravar_f32(m.router_biases, {EXPERTS});
                    else if (sub == "routed_expert_down_proj.weight") gravar_densa(m.down_proj, MOE_LATENTE, OCULTO, false);
                    else if (sub == "routed_expert_norm.weight") gravar_bf16(m.routed_norm, {MOE_LATENTE});
                    else if (sub == "routed_expert_up_proj.weight") gravar_densa(m.up_proj, OCULTO, MOE_LATENTE, false);
                    else throw std::runtime_error("subtensor MoELatente inesperado: " + nome);
                } else if (cls.grupo == GrupoTensorMistral5::WideResidualNorm) {
                    if (sub == "attention_norm.weight") {
                        if (desc.indice_gdp >= 0) gravar_bf16(pesos.gdp[desc.indice_gdp].attn_norm, {OCULTO});
                        else if (desc.indice_dsa >= 0) gravar_bf16(pesos.dsa[desc.indice_dsa].attn_norm, {OCULTO});
                        else throw std::runtime_error("attention_norm in a block without attention: " + nome);
                    } else if (sub == "ffn_norm.weight") {
                        if (desc.indice_densa >= 0) gravar_bf16(pesos.densa[desc.indice_densa].ffn_norm, {OCULTO});
                        else if (desc.indice_moe >= 0) gravar_bf16(pesos.moe[desc.indice_moe].ffn_norm, {OCULTO});
                        else throw std::runtime_error("ffn_norm in a block without FFN/MoE: " + nome);
                    } else if (sub == "shortcut_moe_pre_norm.weight" && desc.indice_moe >= 0) {
                        gravar_bf16(pesos.moe[desc.indice_moe].shortcut_pre_norm, {OCULTO});
                    } else if (sub == "shortcut_moe_reader.read_logit" && desc.indice_moe >= 0) {
                        gravar_bf16(pesos.moe[desc.indice_moe].shortcut_read_logit, {WIDE_RESIDUAL_RAMOS});
                    } else if (comeca_com(sub, "attention_connection.")) {
                        PesosConexaoWideGPU* cx = (desc.indice_gdp >= 0) ? &pesos.gdp[desc.indice_gdp].conexao
                                                : ((desc.indice_dsa >= 0) ? &pesos.dsa[desc.indice_dsa].conexao : nullptr);
                        if (!cx) throw std::runtime_error("attention_connection without an owner: " + nome);
                        if (sub == "attention_connection.reader.read_logit") gravar_bf16(cx->read_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "attention_connection.writer.write_logit") gravar_bf16(cx->write_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "attention_connection.writer.discount.retention_logit") gravar_bf16(cx->retention_logit, {WIDE_RESIDUAL_RAMOS});
                        else throw std::runtime_error("subtensor attention_connection inesperado: " + nome);
                    } else if (comeca_com(sub, "ffn_connection.")) {
                        PesosConexaoWideGPU* cx = (desc.indice_densa >= 0) ? &pesos.densa[desc.indice_densa].conexao
                                                : ((desc.indice_moe >= 0) ? &pesos.moe[desc.indice_moe].conexao_ffn : nullptr);
                        if (!cx) throw std::runtime_error("ffn_connection without an owner: " + nome);
                        if (sub == "ffn_connection.reader.read_logit") gravar_bf16(cx->read_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "ffn_connection.writer.write_logit") gravar_bf16(cx->write_logit, {WIDE_RESIDUAL_RAMOS});
                        else if (sub == "ffn_connection.writer.discount.retention_logit") gravar_bf16(cx->retention_logit, {WIDE_RESIDUAL_RAMOS});
                        else throw std::runtime_error("subtensor ffn_connection inesperado: " + nome);
                    } else {
                        throw std::runtime_error("subtensor WideResidualNorm inesperado: " + nome);
                    }
                } else {
                    throw std::runtime_error("unhandled tensor group: " + nome);
                }
                registrar_progresso_pos_upload();
            }
        };

        if (shards.size() <= 1u) {
            carregar_um_shard(shards[0]);
        } else {
            // 1 thread por shard (4 threads no checkpoint oficial): I/O 64 MiB e quantização CPU 100% paralelos.
            std::vector<std::thread> workers;
            workers.reserve(shards.size());
            auto juntar_workers = [&]() noexcept {
                for (auto& w : workers) {
                    if (w.joinable()) w.join();
                }
            };
            try {
                for (size_t i = 0; i < shards.size(); ++i) {
                    workers.emplace_back([&, i]() {
                        try {
                            carregar_um_shard(shards[i]);
                        } catch (...) {
                            registrar_erro_worker(std::current_exception());
                        }
                    });
                }
            } catch (...) {
                registrar_erro_worker(std::current_exception());
                juntar_workers();
                throw;
            }
            juntar_workers();
            if (primeiro_erro) std::rethrow_exception(primeiro_erro);
        }

        // Verifica que todas as 32 camadas GDP receberam os 6 subtensores de entrada e os 3 de conv1d.
        for (size_t gi = 0; gi < CAMADAS_GDP; ++gi) {
            if (gdp_in_mask[gi] != 0x3Fu || gdp_conv_mask[gi] != 0x07u) {
                throw std::runtime_error("incomplete fused GDP layer " + std::to_string(gi) +
                                         " in_mask=" + std::to_string(unsigned(gdp_in_mask[gi])) +
                                         " conv_mask=" + std::to_string(unsigned(gdp_conv_mask[gi])));
            }
        }

        // Verifica que 100% dos 29 × 512 × 4 subtensores de experts chegaram antes de comprimir as escalas.
        for (size_t m = 0; m < CAMADAS_MOE + 1; ++m) {
            const std::string tag = (m < CAMADAS_MOE) ? ("moe" + std::to_string(m)) : "mtp_moe";
            for (uint32_t e = 0; e < uint32_t(EXPERTS); ++e) {
                if (exp_mask[m][e] != 0x0Fu) {
                    throw std::runtime_error("incomplete expert in " + tag + " expert=" + std::to_string(e) +
                                             " mask=" + std::to_string(unsigned(exp_mask[m][e])));
                }
            }
        }

        // Comprime os 29 bancos de escalas de w1 com Delta-E8M0 (validando roundtrip δ=0) e libera os brutos.
        for (size_t m = 0; m < CAMADAS_MOE + 1; ++m) {
            PesosBlocoMoEGPU& dst = (m < CAMADAS_MOE) ? pesos.moe[m] : pesos.mtp.moe;
            const std::string tag = (m < CAMADAS_MOE) ? ("moe" + std::to_string(m)) : "mtp_moe";
            uint8_t* b1 = esc_w1_bruto[m];
            esc_w1_bruto[m] = nullptr;
            dst.w1_escalas = finalizar_banco_escalas_moe(pesos, b1, BYTES_ESC_BANCO, tag + ".w1");
        }

        pesos.validar_completude();
        return pesos;
    } catch (...) {
        limpar_brutos();
        throw;
    }
}

}  // namespace megakernel::host_win::mistral5
