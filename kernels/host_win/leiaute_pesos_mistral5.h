/**
 * Leiaute de pesos no host para Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).
 *
 * Responsabilidades:
 * - classificar determinística e exaustivamente todos os 60.861 tensores do checkpoint oficial de 4 shards
 *   (`consolidated-0000{1..4}-of-00004.safetensors`) em seus grupos funcionais (`Global`, `GDP`, `DSA`,
 *   `IndexadorDSA`, `FFNDensa`, `MoELatente`, `ExpertRoteadoMXFP4`, `ExpertCompartilhado`, `MTP`, `VisaoPixtral`,
 *   `WideResidualNorm`).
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
 * @llmdoc Carrega o índice físico do bloco (`-1` se não pertencer a `layers.*`) e se o tensor é uma escala de quantização
 *   (`.weight_scale` ou `.qscale_weight`).
 */
struct ClassificacaoTensorMistral5 {
    GrupoTensorMistral5 grupo = GrupoTensorMistral5::Desconhecido;
    int bloco_fisico = -1;
    bool eh_escala = false;
    bool vai_no_residente_texto = true;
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

}  // namespace megakernel::host_win::mistral5
