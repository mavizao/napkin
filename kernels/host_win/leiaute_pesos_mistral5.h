/**
 * Leiaute de pesos no host e planejador de memória residente para Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).
 *
 * Responsabilidades:
 * - classificar determinística e exaustivamente todos os 60.861 tensores do checkpoint oficial de 4 shards
 *   (`consolidated-0000{1..4}-of-00004.safetensors`) em seus grupos funcionais (`Global`, `GDP`, `DSA`,
 *   `IndexadorDSA`, `FFNDensa`, `MoELatente`, `ExpertRoteadoMXFP4`, `ExpertCompartilhado`, `MTP`, `VisaoPixtral`,
 *   `WideResidualNorm`);
 * - planejar os tamanhos exatos de bancos residentes na GPU para o modo Normal (`δ = 0`, BF16 -> INT8/canal nas
 *   matrizes densas + Delta-E8M0 lossless nos 58 bancos MoE) e o modo opt-in `--fast` (`GDP L1..70`, `shared_experts`,
 *   `DSA` e projeções latentes em MXFP4 W4A16, preservando os 512 experts, `L0` e `lm_head` intactos);
 * - calcular o orçamento de estado dinâmico por vaga (KV cache DSA FP8/BF16, estado GDP `30,19 MiB/vaga` e
 *   `wide_residual`) para que o residente e o pool paginado dimensionem `B = 1..4` sem adivinhação.
 *
 * @package megakernel.host_win.mistral5
 * @llmdoc Header puro C++20 (compilável tanto em `g++` no host quanto via `clang.exe`/HIP), sem dependência de
 *   runtime HIP para permitir validação integral em CPU contra o índice real de 60.861 tensores.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../native/gfx1151/modelos/mistral5_nano.h"

namespace megakernel::host_win::mistral5 {

/**
 * Grupos funcionais de tensores no checkpoint oficial `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
 *
 * @llmdoc Cada tensor dos 4 shards cai em exatamente um grupo; `Desconhecido` causa falha explícita no carregador.
 */
enum class GrupoTensorMistral5 : uint8_t {
    Desconhecido = 0,
    Global,
    WideResidualNorm,
    GDP,
    DSA,
    IndexadorDSA,
    FFNDensa,
    MoELatente,
    ExpertRoteadoMXFP4,
    ExpertCompartilhado,
    MTPRoteadoMXFP4,
    MTPCompartilhado,
    MTPDenso,
    VisaoPixtral,
};

/**
 * Modo de carregamento das matrizes densas no residente do Mistral 5 Nano.
 *
 * @llmdoc `NormalINT8` é o padrão de qualidade máxima (`δ = 0` sobre a referência); `FastMXFP4` corresponde a
 *   `--fast` (`fast_mode = 6`), quantizando apenas projeções densas não-expert para MXFP4 W4A16.
 */
enum class ModoCargaMistral5 : uint8_t {
    NormalINT8 = 0,
    FastMXFP4 = 6,
};

/**
 * Classificação de um tensor individual extraída do nome canônico no `consolidated.safetensors.index.json`.
 *
 * @llmdoc Carrega o índice lógico da camada (`-1` para globais/MTP/visão), o índice físico do bloco (`-1` se não
 *   pertencer a `layers.*`), e se o tensor é uma escala de quantização (`.weight_scale` ou `.qscale_weight`).
 */
struct ClassificacaoTensorMistral5 {
    GrupoTensorMistral5 grupo = GrupoTensorMistral5::Desconhecido;
    int camada_logica = -1;
    int bloco_fisico = -1;
    bool eh_escala = false;
    bool vai_no_residente_texto = true;
};

/**
 * Orçamento de memória residente planejado para o Mistral 5 Nano.
 *
 * @llmdoc Todos os valores estão em bytes exatos. `bytes_delta_e8m0_estimado` usa a taxa conservadora de 0,55× sobre
 *   os bancos de escala E8M0 (medida em 0,50–0,54× nos bancos MXFP4 do Flash-Next/Qwen4).
 */
struct PlanoBancosMistral5 {
    ModoCargaMistral5 modo = ModoCargaMistral5::NormalINT8;
    bool usar_delta_e8m0 = true;
    bool carregar_visao = false;

    uint64_t bytes_experts_dados = 0;
    uint64_t bytes_experts_escalas = 0;
    uint64_t bytes_gdp = 0;
    uint64_t bytes_dsa_e_indexador = 0;
    uint64_t bytes_ffn_densa = 0;
    uint64_t bytes_shared_e_latente = 0;
    uint64_t bytes_mtp_denso = 0;
    uint64_t bytes_globais_e_normas = 0;
    uint64_t bytes_visao_pixtral = 0;

    /**
     * Soma total de bytes residentes na GPU para o plano atual.
     *
     * @return uint64_t bytes totais de pesos residentes (incluindo visão se `carregar_visao == true`)
     * @llmdoc Não inclui estado dinâmico por vaga (KV cache + GDP), calculado por `calcular_estado_vaga_mistral5`.
     */
    constexpr uint64_t total_pesos_bytes() const noexcept {
        return bytes_experts_dados + bytes_experts_escalas + bytes_gdp + bytes_dsa_e_indexador +
               bytes_ffn_densa + bytes_shared_e_latente + bytes_mtp_denso + bytes_globais_e_normas +
               (carregar_visao ? bytes_visao_pixtral : 0ull);
    }
};

/**
 * Memória dinâmica alocada por vaga de atendimento no Mistral 5 Nano.
 *
 * @llmdoc Separa estado recorrente fixo (GDP + conv1d + wide_residual) do KV cache proporcional ao contexto
 *   (`8` camadas DSA MQA-16 + indexador FP8).
 */
struct OrcamentoVagaMistral5 {
    uint64_t bytes_estado_gdp = 0;
    uint64_t bytes_kv_dsa = 0;
    uint64_t bytes_indexador_dsa = 0;
    uint64_t bytes_wide_residual = 0;

    /**
     * Memória total de uma vaga para o contexto configurado.
     *
     * @return uint64_t bytes totais por vaga
     * @llmdoc Somar para `B` vagas e adicionar ao `total_pesos_bytes()` do residente.
     */
    constexpr uint64_t total_vaga_bytes() const noexcept {
        return bytes_estado_gdp + bytes_kv_dsa + bytes_indexador_dsa + bytes_wide_residual;
    }
};

/**
 * Verifica se `texto` começa com `prefixo`.
 *
 * @param texto string de entrada
 * @param prefixo prefixo procurado
 * @return bool verdadeiro se `texto` iniciar por `prefixo`
 * @llmdoc Helper constexpr para compatibilidade com C++20 em qualquer toolchain.
 */
constexpr bool comeca_com(std::string_view texto, std::string_view prefixo) noexcept {
    return texto.size() >= prefixo.size() && texto.substr(0, prefixo.size()) == prefixo;
}

/**
 * Verifica se `texto` termina com `sufixo`.
 *
 * @param texto string de entrada
 * @param sufixo sufixo procurado
 * @return bool verdadeiro se `texto` terminar por `sufixo`
 * @llmdoc Helper constexpr sem alocação dinâmica.
 */
constexpr bool termina_com(std::string_view texto, std::string_view sufixo) noexcept {
    return texto.size() >= sufixo.size() && texto.substr(texto.size() - sufixo.size()) == sufixo;
}

/**
 * Localiza o índice físico (`0..43`) correspondente a uma camada lógica (`0..71`), ou `-1` se vazia.
 *
 * @param camada_logica índice lógico `0..71`
 * @return int índice em `dimensoes_mistral5::BLOCOS_FISICOS` ou `-1`
 * @llmdoc Busca linear curta sobre os 44 descritores constexpr; usada apenas no planejamento/carga.
 */
constexpr int encontrar_bloco_fisico(int camada_logica) noexcept {
    for (int i = 0; i < dimensoes_mistral5::CAMADAS_FISICAS; ++i) {
        if (int(dimensoes_mistral5::BLOCOS_FISICOS[i].indice_checkpoint) == camada_logica) {
            return i;
        }
    }
    return -1;
}

/**
 * Classifica um nome de tensor do checkpoint Mistral 5 Nano no seu grupo funcional e bloco físico.
 *
 * @param nome chave exata do tensor em `consolidated.safetensors.index.json`
 * @return ClassificacaoTensorMistral5 classificação completa (grupo `Desconhecido` se não reconhecido)
 * @llmdoc Cobre todos os 60.861 tensores verificados na F0: visão Pixtral, MTP (`mtp_layers.0.*`, `mtp_*`),
 *   globais (`tok_embeddings`, `norm`, `output`, `wide_residual_readout`) e os 44 blocos físicos de `layers.*`.
 */
inline ClassificacaoTensorMistral5 classificar_tensor_mistral5(std::string_view nome) noexcept {
    ClassificacaoTensorMistral5 res{};
    res.eh_escala = termina_com(nome, ".weight_scale") || termina_com(nome, ".qscale_weight");

    if (comeca_com(nome, "vision_encoder.") || comeca_com(nome, "patch_merger.") ||
        comeca_com(nome, "pre_mm_projector_norm.") || comeca_com(nome, "vision_language_adapter.")) {
        res.grupo = GrupoTensorMistral5::VisaoPixtral;
        res.vai_no_residente_texto = false;
        return res;
    }

    if (nome == "tok_embeddings.weight" || nome == "norm.weight" || nome == "output.weight" ||
        comeca_com(nome, "wide_residual_readout.")) {
        res.grupo = GrupoTensorMistral5::Global;
        return res;
    }

    if (comeca_com(nome, "mtp_")) {
        if (nome.find(".experts.") != std::string_view::npos) {
            res.grupo = GrupoTensorMistral5::MTPRoteadoMXFP4;
        } else if (nome.find(".shared_experts.") != std::string_view::npos) {
            res.grupo = GrupoTensorMistral5::MTPCompartilhado;
        } else {
            res.grupo = GrupoTensorMistral5::MTPDenso;
        }
        return res;
    }

    if (comeca_com(nome, "layers.")) {
        const size_t pos_ponto = nome.find('.', 7);
        if (pos_ponto == std::string_view::npos || pos_ponto == 7 || (pos_ponto - 7) > 3) {
            return res;
        }
        int idx = 0;
        for (size_t i = 7; i < pos_ponto; ++i) {
            const char c = nome[i];
            if (c < '0' || c > '9') return res;
            idx = idx * 10 + (c - '0');
        }
        if (idx < 0 || idx >= dimensoes_mistral5::CAMADAS_LOGICAS) {
            return res;
        }
        const int bf = encontrar_bloco_fisico(idx);
        if (bf < 0) {
            return res;  // Slot lógico vazio (shortcut_moe_pos1) -> Desconhecido (fail-loud)
        }
        res.camada_logica = idx;
        res.bloco_fisico = bf;
        const auto tipo_bloco = dimensoes_mistral5::BLOCOS_FISICOS[bf].tipo;
        const bool tem_gdp = (tipo_bloco == dimensoes_mistral5::TipoBlocoMistral5::GDP_PURO ||
                              tipo_bloco == dimensoes_mistral5::TipoBlocoMistral5::GDP_MOE);
        const bool tem_dsa = (tipo_bloco == dimensoes_mistral5::TipoBlocoMistral5::DSA_MOE);
        const bool tem_moe = (tipo_bloco == dimensoes_mistral5::TipoBlocoMistral5::GDP_MOE ||
                              tipo_bloco == dimensoes_mistral5::TipoBlocoMistral5::DSA_MOE);
        const bool tem_densa = (tipo_bloco == dimensoes_mistral5::TipoBlocoMistral5::DENSA_PURA);
        const std::string_view resto = nome.substr(pos_ponto + 1);

        if ((comeca_com(resto, "attention_connection.") || resto == "attention_norm.weight") && (tem_gdp || tem_dsa)) {
            res.grupo = GrupoTensorMistral5::WideResidualNorm;
            return res;
        }
        if ((comeca_com(resto, "ffn_connection.") || resto == "ffn_norm.weight") && (tem_densa || tem_moe)) {
            res.grupo = GrupoTensorMistral5::WideResidualNorm;
            return res;
        }
        if ((comeca_com(resto, "shortcut_moe_reader.") || resto == "shortcut_moe_pre_norm.weight") && tem_moe) {
            res.grupo = GrupoTensorMistral5::WideResidualNorm;
            return res;
        }
        if (comeca_com(resto, "attention.indexer.")) {
            if (tem_dsa) res.grupo = GrupoTensorMistral5::IndexadorDSA;
            return res;
        }
        if (comeca_com(resto, "attention.")) {
            if (tem_dsa) {
                res.grupo = GrupoTensorMistral5::DSA;
            } else if (tem_gdp) {
                res.grupo = GrupoTensorMistral5::GDP;
            }
            return res;
        }
        if (comeca_com(resto, "ffn.ffn.") && tem_densa) {
            res.grupo = GrupoTensorMistral5::FFNDensa;
            return res;
        }
        if (comeca_com(resto, "experts.") && tem_moe) {
            res.grupo = GrupoTensorMistral5::ExpertRoteadoMXFP4;
            return res;
        }
        if (comeca_com(resto, "shared_experts.") && tem_moe) {
            res.grupo = GrupoTensorMistral5::ExpertCompartilhado;
            return res;
        }
        if ((resto == "gate.weight" || resto == "router_biases" || comeca_com(resto, "routed_expert_")) && tem_moe) {
            res.grupo = GrupoTensorMistral5::MoELatente;
            return res;
        }
    }

    return res;
}

/**
 * Calcula o orçamento de bancos residentes do Mistral 5 Nano a partir da geometria verificada em `dimensoes_mistral5`.
 *
 * @param modo `ModoCargaMistral5::NormalINT8` (`δ = 0`) ou `ModoCargaMistral5::FastMXFP4` (`--fast`)
 * @param usar_delta_e8m0 ativa compressão lossless Delta-E8M0 v2.2 nos 58 bancos de escalas MoE (alvo + MTP)
 * @param carregar_visao inclui os `3.339.231.232 B` (`3,110 GiB`) da torre Pixtral BF16
 * @return PlanoBancosMistral5 orçamento detalhado em bytes
 * @llmdoc Os números de referência provêm diretamente das dimensões auditadas na F0 (`f0_resumo.json`):
 *   - 29 blocos MoE (28 alvo + 1 MTP) × 512 experts × (`w1` 1.572.864 B + `w2` 1.572.864 B) = `46.697.029.632 B`
 *     de dados MXFP4 + `2.918.564.352 B` de escalas E8M0 (ou ~`1.605.210.394 B` com Delta-E8M0 a 0,55×);
 *   - no modo `NormalINT8`, projeções densas BF16 viram INT8 por canal (~0,50× em bytes); no modo `FastMXFP4`,
 *     GDP `L1..70`, `shared_experts`, `DSA` e projeções latentes viram MXFP4 W4A16 (~0,2656× sobre BF16), mantendo
 *     `L0` e `lm_head` preservados em precisão integral.
 */
constexpr PlanoBancosMistral5 planejar_bancos_mistral5(ModoCargaMistral5 modo,
                                                       bool usar_delta_e8m0 = true,
                                                       bool carregar_visao = false) noexcept {
    using namespace dimensoes_mistral5;
    PlanoBancosMistral5 p{};
    p.modo = modo;
    p.usar_delta_e8m0 = usar_delta_e8m0;
    p.carregar_visao = carregar_visao;

    // 28 camadas MoE do alvo + 1 camada MTP = 29 blocos de 512 experts
    constexpr uint64_t BLOCOS_MOE_TOTAL = uint64_t(CAMADAS_MOE) + 1ull;
    constexpr uint64_t BYTES_DADOS_W1 = uint64_t(MOE_INTERMEDIARIO) * uint64_t(MOE_LATENTE / 2);
    constexpr uint64_t BYTES_DADOS_W2 = uint64_t(MOE_LATENTE) * uint64_t(MOE_INTERMEDIARIO / 2);
    constexpr uint64_t BYTES_ESC_W1 = uint64_t(MOE_INTERMEDIARIO) * uint64_t(MOE_W1_GRUPOS_K);
    constexpr uint64_t BYTES_ESC_W2 = uint64_t(MOE_LATENTE) * uint64_t(MOE_W2_GRUPOS_K);
    p.bytes_experts_dados = BLOCOS_MOE_TOTAL * uint64_t(EXPERTS) * (BYTES_DADOS_W1 + BYTES_DADOS_W2);
    const uint64_t escalas_brutas = BLOCOS_MOE_TOTAL * uint64_t(EXPERTS) * (BYTES_ESC_W1 + BYTES_ESC_W2);
    p.bytes_experts_escalas = usar_delta_e8m0 ? ((escalas_brutas * 55ull) / 100ull) : escalas_brutas;

    // Matrizes densas em BF16 medidas na F0 (sem contar .qscale_weight de checkpoint que são descartados após carga):
    constexpr uint64_t DIM = uint64_t(OCULTO);
    constexpr uint64_t GDP_BF16_POR_CAMADA =
        2ull * (DIM * DIM + 9216ull * DIM + 4608ull * DIM + DIM * 1536ull + 1536ull * DIM +
                72ull * DIM + 24ull * DIM);
    constexpr uint64_t GDP_CONVS_E_NORMAS_32 = 32ull * 138336ull;
    constexpr uint64_t DSA_BF16_8 = 8ull * 2ull * (4096ull * DIM + 256ull * DIM + 256ull * DIM + DIM * 4096ull);
    constexpr uint64_t IDX_BF16_8 = 8ull * 2ull * (512ull * DIM + 128ull * DIM + 4ull * DIM);
    constexpr uint64_t FFN_DENSA_BF16_4 = 4ull * 2ull * (12288ull * DIM + DIM * 12288ull);
    constexpr uint64_t SHARED_BF16_29 = 29ull * 2ull * (4096ull * DIM + DIM * 4096ull);
    constexpr uint64_t LATENTE_ROUTER_BF16_29 = 29ull * 2ull * (768ull * DIM + DIM * 768ull + 512ull * DIM);
    constexpr uint64_t MTP_DENSO_BF16 = 113717248ull;
    // tok_embeddings (1.610.612.736 B) + output lm_head (1.610.612.736 B) + normas/wide_residual
    constexpr uint64_t GLOBAIS_BF16 = 3221231622ull + 443664ull;

    if (modo == ModoCargaMistral5::FastMXFP4) {
        // L0 GDP mantida em INT8 (~0,50x); L1..31 GDP em MXFP4 W4A16 (17/64 = 0,265625x do BF16)
        p.bytes_gdp = (GDP_BF16_POR_CAMADA / 2ull) + ((31ull * GDP_BF16_POR_CAMADA * 17ull) / 64ull) + GDP_CONVS_E_NORMAS_32;
        p.bytes_dsa_e_indexador = ((DSA_BF16_8 * 17ull) / 64ull) + (IDX_BF16_8 / 2ull);
        p.bytes_ffn_densa = (FFN_DENSA_BF16_4 * 17ull) / 64ull;
        p.bytes_shared_e_latente = ((SHARED_BF16_29 * 17ull) / 64ull) + (LATENTE_ROUTER_BF16_29 / 2ull);
        p.bytes_mtp_denso = MTP_DENSO_BF16 / 2ull;
    } else {
        // Modo Normal: todas as projeções densas em INT8 por canal (~0,50x + 0,5% de escalas FP32)
        p.bytes_gdp = (32ull * GDP_BF16_POR_CAMADA) / 2ull + GDP_CONVS_E_NORMAS_32;
        p.bytes_dsa_e_indexador = (DSA_BF16_8 + IDX_BF16_8) / 2ull;
        p.bytes_ffn_densa = FFN_DENSA_BF16_4 / 2ull;
        p.bytes_shared_e_latente = (SHARED_BF16_29 + LATENTE_ROUTER_BF16_29) / 2ull;
        p.bytes_mtp_denso = MTP_DENSO_BF16 / 2ull;
    }
    p.bytes_globais_e_normas = GLOBAIS_BF16;
    p.bytes_visao_pixtral = 3339231232ull;
    return p;
}

/**
 * Calcula o orçamento de memória dinâmica de uma vaga do Mistral 5 Nano para o contexto `contexto` pedido.
 *
 * @param contexto comprimento máximo de contexto da vaga (ex.: 65536, 131072, 262144)
 * @param kv_fp8 verdadeiro para KV cache DSA em FP8 E4M3FN (`1 B/el + escala`), falso para BF16 (`2 B/el`)
 * @return OrcamentoVagaMistral5 decomposição exata por componente de estado
 * @llmdoc Como a DSA usa MQA (`n_kv_heads = 1`, `head_dim = 256`) em apenas 8 camadas, o KV cache + indexador custa
 *   exatamente `5.216 B/token` (`5,09 KiB/token`, ou `1,27 GiB` em `262.144` tokens) em FP8 e `9.248 B/token`
 *   (`9,03 KiB/token`, ou `2,26 GiB` em `262.144` tokens) em BF16. Somados aos `30,19 MiB/vaga` de estado recorrente
 *   GDP (`estado_s` FP32 + `estado_conv[canais, 3]` FP32, batendo exatamente `gdp_conv1d_silu_m16`), o total por vaga
 *   em `262.144` tokens é `1,30 GiB` (FP8) ou `2,29 GiB` (BF16).
 */
constexpr OrcamentoVagaMistral5 calcular_estado_vaga_mistral5(uint64_t contexto, bool kv_fp8 = true) noexcept {
    using namespace dimensoes_mistral5;
    OrcamentoVagaMistral5 o{};
    // 32 camadas GDP: estado_s FP32 (24 * 128 * 64 * 4 = 786.432 B) + estado_conv FP32 ((3072+9216+4608) * 3 * 4 = 202.752 B)
    constexpr uint64_t GDP_POR_CAMADA =
        uint64_t(GDP_CABECAS_QK) * uint64_t(GDP_DIM_QK_CABECA) * uint64_t(GDP_DIM_V_CABECA) * sizeof(float) +
        uint64_t(GDP_DIM_Q + GDP_DIM_K + GDP_DIM_V) * uint64_t(GDP_CONV - 1) * sizeof(float);
    o.bytes_estado_gdp = uint64_t(CAMADAS_GDP) * GDP_POR_CAMADA;

    // 8 camadas DSA: K + V (1 cabeça * 256 dims * 2 tensores * 8 camadas = 4.096 elementos/token)
    const uint64_t bytes_el_kv = kv_fp8 ? 1ull : 2ull;
    const uint64_t escalas_kv = kv_fp8 ? (uint64_t(CAMADAS_DSA) * 2ull * 4ull) : 0ull;  // 2 FP32/camada/token
    o.bytes_kv_dsa = contexto * (uint64_t(CAMADAS_DSA) * 2ull * uint64_t(DSA_DIM_CABECA) * bytes_el_kv + escalas_kv);

    // 8 camadas indexador DSA: k_index [contexto, 128] em FP8 + 1 escala FP32/token
    o.bytes_indexador_dsa = contexto * uint64_t(CAMADAS_DSA) * (uint64_t(DSA_IDX_DIM) + 4ull);

    // Buffer de trilhas wide_residual: 3 trilhas * 3072 * 2 B (BF16) por token em voo (ex.: janela de prefill 64)
    o.bytes_wide_residual = uint64_t(WIDE_RESIDUAL_RAMOS) * uint64_t(OCULTO) * 2ull * 64ull;
    return o;
}

}  // namespace megakernel::host_win::mistral5
