/**
 * Adaptador NPU E3 → prefill grande: plug sobre a sessão persistente E3 (API v3 da F3).
 *
 * Responsabilidades:
 * - guardar a política estática da receita (operadores cedidos e divisões densas);
 * - montar UMA SessaoE3 por sessão de prefill (artefatos, xclbin, contexto e BOs uma vez);
 * - operar pelo trabalhador dedicado (submeter → aguardar), com publicação por evento;
 * - converter descritores F3/F4 do prefill nos descritores públicos da sessão;
 * - tratar falha comum por drenar() + encerramento; reter só o INDETERMINADO fatal;
 * - publicar a reserva de bytes (extras e BOs) e as formas densas pedidas à F11;
 * - por opção do executor, rodar uma ação HOST (zeragem adiada da abertura) entre a submissão
 *   densa E3 e a espera, relançando a falha dela só depois do join;
 * - expor ao HOST o ordinal global da requisição corrente da sessão aberta (lote de vagas com a NPU).
 *
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Contrato de origem: PONTE-CODIGO/CONTRATOS/F3-OWNER-F7-interface.md (v3);
 *   onde doc e código divergem vale o código do diretório npu_e3. Não altera aritmética,
 *   formatos nem a soma final F4 (combinar_parcelas). A política padrão não cede
 *   operador algum. A entrada GDN camada0 usa plano finito explícito de blocos
 *   M2048 contíguos num prefixo finito de1..128 comandos (contexto de 262144) ou lote explícito de até quatro requisições,
 *   com os artefatos do diretório E3 e donos reais. O lote conserva contexto/BOs entre fins
 *   quiescentes; somente o término global fecha e exige DESTRUIDA. A sessão aberta
 *   (politica.sessaoAberta, FRENTE-SESSAO) usa o mesmo caminho do lote sem limite de
 *   requisições: cada cabeçalho declara o prompt e amplia a capacidade com o prefixo dele;
 *   a requisição recusada antes do primeiro bloco devolve o que ampliou. No lote e na
 *   sessão aberta, cada requisição pode começar numa base múltipla de 2048 (prefixo
 *   reaproveitado, KVPREFIXO): os blocos dela vão da base ao último múltiplo de 2048 do
 *   prompt, e só a conferência da posição muda.
 *   Multibloco é intervenção não qualificada; MoE e outras camadas são recusados.
 *   Nenhum fallback: plug que recusa lança exceção explícita; o caminho GPU só
 *   existe quando declarado na receita. Cada bloco aguarda COMPLETED/FROM_DEVICE,
 *   consumo HIP comprovado e join do trabalhador antes do próximo start.
 *   Telemetria HOST opt-in conserva o ordinal por comando e só é publicada pelo
 *   wrapper após o retorno cercado, nunca como duração isolada NPU ou DMA.
 *   A sonda GPU opcional pertence ao controle E3, não ao perfil HOST; coleta
 *   nove marcas do comando1 somente no término normal, antes de destruir a sessão.
 *   O modo do preparo de B das densas (opção HOST prefill_preparo_B) passa da
 *   política à configuração da sessão sem alteração; o padrão é NORMAL.
 *   Depende de moe_grande::enfileirar_agrupamento / enfileirar_combinacao_parcelas,
 *   introduzidos pela divisão de ligacao.h no delta de import desta frente.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "../npu_e3/soma_densa_e3.hip.h"
#include "../f4_moe_grande/ligacao.h"
#include "../dimensoes_modelo.h"
#include "plug_prefill_e3.h"
#include "trabalhador_persistente_e3.h"
#include <string_view>

namespace megakernel::prefill_grande::npu {

namespace e3 = ::cadeia_NPU_E3;

/** @llmdoc Índices de e3::PROJECOES_DENSAS_E3 (mesma ordem da F3 e da F11). */
enum class ProjecaoDensaPrefillE3 : size_t { ENTRADA_GDN = 0, ENTRADA_QSA = 1, SAIDA = 2 };

/** @llmdoc Divisão de canais de uma projeção densa: [0,canaisGPU) na faixa GPU
 *   (fluxo 1 da sessão), complemento na NPU. */
struct DivisaoDensaE3 {
    bool presente = false;
    int canaisGPU = 0;
};

/** @llmdoc Fração padrão da faixa NPU derivada exclusivamente de dimensoes_modelo::* (A4.5):
 *   GDN_DIM_V / GDN_LINHAS_ENTRADA (Qwen3.8: 6144/16480; Qwen4: 4096/12352). Zero literais fixos. */
constexpr std::array<int, 2> FRACAO_NPU_MEDIDA_E3{
    e3::N_FAIXA_NPU_GDN_PADRAO_E3, e3::N_TOTAL_GDN_ENTRADA_E3};

/** @llmdoc Candidatos de forma densa (decisão da MAIN): M=256 (prova) e M=2048
 *   (primeiro caso real). Bloco denso maior que 2048 é recusado com erro explícito. */
constexpr std::array<uint32_t, 2> M_PROVA_DENSA_E3{
    uint32_t(e3::LINHAS_PROVA_CURTA_E3), uint32_t(e3::LINHAS_BLOCO_E3)};

/**
 * Divisão padrão de canais NPU: a mesma regra da F11.
 * @param canais N total da projeção
 * @return int canais NPU, múltiplo de 1024 mais próximo de N*6144/16480, mínimo 1024
 * @throws std::invalid_argument projeção estreita demais para ceder a faixa
 * @llmdoc GDN 16480 → 6144; QSA 13952 → 5120; saída 2560 → 1024. Só o GDN tem
 *   ponto medido; QSA e saída usam a mesma fração por convenção declarada (F11).
 */
inline int canais_NPU_padrao_E3(int canais) {
    const int64_t numerador = FRACAO_NPU_MEDIDA_E3[0], denominador = FRACAO_NPU_MEDIDA_E3[1];
    const int64_t blocos = std::max<int64_t>(1, (int64_t(canais) * numerador * 2 + denominador * 1024) /
                                                (denominador * 2048));
    const int64_t escolhido = blocos * 1024;
    if (escolhido >= canais) throw std::invalid_argument("projeção não comporta a faixa NPU padrão");
    return int(escolhido);
}

/** @llmdoc Política estática da receita. Padrão: nenhum operador cedido ao E3. */
struct PoliticaPrefillE3 {
    std::array<bool, size_t(OperadorPrefillE3::TOTAL)> cedidos{};  ///< indexado por OperadorPrefillE3
    bool selecaoCamadasExplicita = false;  ///< ausente conserva a cessão antiga em todas as 48 camadas
    std::array<bool, dimensoes_modelo::CAMADAS> camadas{};  ///< lista estática comum aos operadores cedidos
    bool selecaoCamadasPorOperador = false;  ///< Onda 4C: true quando camadasPorOperador define listas independentes
    std::array<std::array<bool, dimensoes_modelo::CAMADAS>, size_t(OperadorPrefillE3::TOTAL)> camadasPorOperador{};
    std::filesystem::path diretorioE3;  ///< contratos .e3 do MoE e das densas
    std::array<DivisaoDensaE3, 3> divisoes{};  ///< indexado por ProjecaoDensaPrefillE3
    uint32_t tokensEntrada = 2048;  ///< extensão imutável do prefixo NPU em blocos2048; cauda pertence ao targetM1
    std::vector<uint32_t> tokensRequisicoes;  ///< vazio conserva legado; lote imutável de1..4 prompts NPU
    /// KVPREFIXO: posição absoluta do primeiro bloco NPU de cada requisição do lote (prefixo reaproveitado, múltiplo
    /// de 2048); vazio = todas em 0. tokensRequisicoes[i] passa a ser a extensão a partir dessa base. Na sessão aberta
    /// a base vem do cabeçalho de cada requisição (abrir_requisicao_sessao) e este vetor fica vazio.
    std::vector<uint32_t> basesRequisicoes;
    bool sondaGPUPrimeiroComando = false;  ///< nove marcas GPU, sem relógio HOST ou novos encontros
    bool sessaoAberta = false;  ///< plano por requisição, declarado no cabeçalho; exclui tokensRequisicoes
    e3::ModoPreparoBE3 modoPreparoB = e3::ModoPreparoBE3::NORMAL;  ///< opção HOST prefill_preparo_B das densas E3
    bool pesosBUnico = true;                                       ///< A4.1: prefill_NPU_B_unico=sim|nao
    e3::PesosBImutaveisE3 pesosBImutaveis{};                       ///< A4.1: ponteiro de pesos B da camada 0 na montagem
    std::vector<e3::PesosBImutaveisE3> pesosBImutaveisLista;       ///< Onda 4C: lista multi-camada/operador de pesos B
    e3::ModoTrabalhadorE3 modoTrabalhador = e3::ModoTrabalhadorE3::PERSISTENTE;  ///< A4.2: prefill_NPU_worker
    bool engramParalelo = true;                                    ///< A4.4: prefill_NPU_engram_paralelo=sim|nao
    bool esperaLoteAssincrona = true;                              ///< A4.4: prefill_NPU_espera_lote_assincrona=sim|nao
    bool diagnostico = false;                                      ///< A4.4: prefill_NPU_diagnostico=sim|nao (fora do caminho quente)
    std::string politicaLote = "sempre";                           ///< A4.4: prefill_NPU_politica_lote=sempre|agrupar_prefill_d0
};

/**
 * Aplica uma opção de linha de comando da Frente 4 na PoliticaPrefillE3 (A4.1, A4.2, A4.4).
 * @param politica estrutura de política a atualizar
 * @param chave nome da opção (`prefill_NPU_B_unico`, `prefill_NPU_worker`,
 *   `prefill_NPU_engram_paralelo`, `prefill_NPU_espera_lote_assincrona`,
 *   `prefill_NPU_politica_lote`, `prefill_NPU_diagnostico`)
 * @param valor valor textual da opção
 * @return bool true se a chave pertence à Frente 4 e foi aplicada; false para outras opções
 * @throws std::invalid_argument valor inválido para chave reconhecida
 * @llmdoc Permite conectar todas as opções de runtime de F4 em mk395_host.cpp sem duplicar parsing.
 */
inline bool aplicar_opcao_prefill_NPU_F4(PoliticaPrefillE3& politica,
                                         std::string_view chave,
                                         std::string_view valor) {
    const auto parsear_sim_nao = [&](const char* nome) -> bool {
        if (valor == "sim") return true;
        if (valor == "nao") return false;
        throw std::invalid_argument(std::string(nome) + " aceita somente sim|nao, recebeu: " + std::string(valor));
    };
    if (chave == "prefill_NPU_B_unico") {
        politica.pesosBUnico = parsear_sim_nao("prefill_NPU_B_unico");
        return true;
    }
    if (chave == "prefill_NPU_worker") {
        if (valor == "persistente") politica.modoTrabalhador = e3::ModoTrabalhadorE3::PERSISTENTE;
        else if (valor == "por_bloco") politica.modoTrabalhador = e3::ModoTrabalhadorE3::POR_BLOCO;
        else throw std::invalid_argument("prefill_NPU_worker aceita somente persistente|por_bloco");
        return true;
    }
    if (chave == "prefill_NPU_engram_paralelo") {
        politica.engramParalelo = parsear_sim_nao("prefill_NPU_engram_paralelo");
        return true;
    }
    if (chave == "prefill_NPU_espera_lote_assincrona") {
        politica.esperaLoteAssincrona = parsear_sim_nao("prefill_NPU_espera_lote_assincrona");
        return true;
    }
    if (chave == "prefill_NPU_diagnostico") {
        politica.diagnostico = parsear_sim_nao("prefill_NPU_diagnostico");
        return true;
    }
    if (chave == "prefill_NPU_politica_lote") {
        if (valor != "sempre" && valor != "agrupar_prefill_d0") {
            throw std::invalid_argument("prefill_NPU_politica_lote aceita somente sempre|agrupar_prefill_d0");
        }
        politica.politicaLote = std::string(valor);
        return true;
    }
    return false;
}

/** Confere o total finito de blocos M2048 de um prompt, sem alocação ou dispositivo.
 * @param tokens extensão exata do prefixo NPU, múltipla de 2048
 * @return uint32_t quantidade exata de blocos M2048 (1..BLOCOS_ENTRADA_E3_MAX)
 * @throws std::invalid_argument prefixo fora de 2048..262144 ou com cauda
 */
inline uint32_t comandos_entrada_E3(uint32_t tokens) {
    if (tokens < 2048 || tokens > e3::BLOCOS_ENTRADA_E3_MAX * 2048 || tokens % 2048)
        throw std::invalid_argument("entrada E3 exige prefixo múltiplo de 2048 entre 2048 e 262144");
    return tokens / 2048;
}

/**
 * Consulta a cessão estática de um operador e camada (suporta lista comum ou por operador na Onda 4C).
 * @param politica operadores e seleção explícita opcional
 * @param operador operador do prefill
 * @param camada índice 0..47
 * @return bool verdadeiro somente para par cedido pela receita
 */
inline bool usa_NPU_E3(const PoliticaPrefillE3& politica, OperadorPrefillE3 operador, uint32_t camada) noexcept {
    if (camada >= politica.camadas.size() || operador >= OperadorPrefillE3::TOTAL) return false;
    if (!politica.cedidos[size_t(operador)]) return false;
    if (politica.selecaoCamadasPorOperador) return politica.camadasPorOperador[size_t(operador)][camada];
    return !politica.selecaoCamadasExplicita || politica.camadas[camada];
}

/**
 * Conta quantas operações densas NPU (camada × operador) são executadas para cada bloco M2048 (Onda 4C).
 * @param politica política estática da receita
 * @return uint32_t número de operações densas cedidas por bloco (1 no modo legado camada 0 entrada GDN)
 */
inline uint32_t operacoes_densas_por_bloco_E3(const PoliticaPrefillE3& politica) noexcept {
    uint32_t total = 0u;
    for (uint32_t c = 0; c < uint32_t(dimensoes_modelo::CAMADAS); ++c) {
        if (usa_NPU_E3(politica, OperadorPrefillE3::DENSA_ENTRADA, c)) ++total;
        if (usa_NPU_E3(politica, OperadorPrefillE3::DENSA_SAIDA, c)) ++total;
    }
    return total;
}

/** Confere o lote finito sem recursos e soma seus comandos E3 declarados (blocos × operações por bloco).
 * @param politica plano imutável, vazio somente no contrato legado
 * @return uint32_t total de comandos E3 admitidos
 * @throws std::invalid_argument lote maior que quatro ou total não admitido
 */
inline uint32_t comandos_plano_E3(const PoliticaPrefillE3& politica) {
    const uint32_t ops = std::max<uint32_t>(1u, operacoes_densas_por_bloco_E3(politica));
    if (politica.tokensRequisicoes.empty()) return comandos_entrada_E3(politica.tokensEntrada) * ops;
    if (politica.tokensRequisicoes.size() > 4)
        throw std::invalid_argument("lote E3 exige de 1 a 4 requisições finitas");
    uint32_t comandos = 0;
    for (const auto total : politica.tokensRequisicoes) comandos += comandos_entrada_E3(total) * ops;
    return comandos;
}

/**
 * Confere combinações da seleção de camadas sem tocar dispositivos.
 * @param politica operadores e lista da receita
 * @return void
 * @throws std::invalid_argument lista explícita vazia, sem operador ou lista implícita preenchida
 */
inline void validar_selecao_camadas_E3(const PoliticaPrefillE3& politica) {
    bool algumaCamada = false, algumOperador = false;
    for (bool cedido : politica.cedidos) algumOperador = algumOperador || cedido;
    if (politica.selecaoCamadasPorOperador) {
        for (size_t op = 0; op < size_t(OperadorPrefillE3::TOTAL); ++op) {
            bool temCamadaOp = false;
            for (bool camada : politica.camadasPorOperador[op]) temCamadaOp = temCamadaOp || camada;
            if (politica.cedidos[op] && !temCamadaOp)
                throw std::invalid_argument("operador prefill_NPU cedido sem nenhuma camada selecionada");
            algumaCamada = algumaCamada || temCamadaOp;
        }
        if (!algumaCamada || !algumOperador)
            throw std::invalid_argument("seleção de camadas por operador E3 exige lista não vazia e operador cedido");
        return;
    }
    for (bool camada : politica.camadas) algumaCamada = algumaCamada || camada;
    if (politica.selecaoCamadasExplicita ? (!algumaCamada || !algumOperador) : algumaCamada)
        throw std::invalid_argument("seleção de camadas E3 exige lista explícita não vazia e operador cedido");
}

/**
 * Consulta se uma projeção aparece em alguma camada realmente cedida.
 * @param politica cessões e lista estática
 * @param indice índice de ProjecaoDensaPrefillE3
 * @return bool projeção exigida pela receita
 */
inline bool projecao_cedida_E3(const PoliticaPrefillE3& politica, size_t indice) noexcept {
    if (indice >= e3::PROJECOES_DENSAS_E3.size()) return false;
    const bool saida = indice == size_t(ProjecaoDensaPrefillE3::SAIDA);
    for (uint32_t camada = 0; camada < politica.camadas.size(); ++camada)
        if (usa_NPU_E3(politica, saida ? OperadorPrefillE3::DENSA_SAIDA : OperadorPrefillE3::DENSA_ENTRADA, camada) &&
            (saida || ((camada + 1) % dimensoes_modelo::INTERVALO_ATENCAO == 0) ==
                          (indice == size_t(ProjecaoDensaPrefillE3::ENTRADA_QSA))))
            return true;
    return false;
}

/** Confere política densa multi-camada E3 e plano finito explícito de forma paramétrica (A4.5 / Onda 4C).
 * @param politica cessões, camadas, divisões e total do prompt declarados
 * @param maximoTokens capacidade do bloco declarada
 * @return void
 * @throws std::invalid_argument ou e3::ErroIntegracao operador, camada, divisão ou capacidade divergentes
 */
inline void validar_politica_normal_entrada_E3(const PoliticaPrefillE3& politica, uint32_t maximoTokens) {
    validar_selecao_camadas_E3(politica);
    (void)comandos_plano_E3(politica);
    const bool temDensa = politica.cedidos[size_t(OperadorPrefillE3::DENSA_ENTRADA)] ||
                          politica.cedidos[size_t(OperadorPrefillE3::DENSA_SAIDA)];
    if (maximoTokens != uint32_t(e3::LINHAS_BLOCO_E3) ||
        (!politica.selecaoCamadasExplicita && !politica.selecaoCamadasPorOperador) ||
        !temDensa || politica.cedidos[size_t(OperadorPrefillE3::MOE)] ||
        operacoes_densas_por_bloco_E3(politica) == 0u)
        throw std::invalid_argument("política densa E3 exige bloco M2048, camadas explícitas, operador denso e sem MoE");
    for (size_t i = 0; i < e3::PROJECOES_DENSAS_E3.size(); ++i) {
        if (!projecao_cedida_E3(politica, i)) continue;
        if (!politica.divisoes[i].presente)
            throw std::invalid_argument(std::string("divisão densa E3 ausente para ") + e3::PROJECOES_DENSAS_E3[i].nome);
        const auto& proj = e3::PROJECOES_DENSAS_E3[i];
        const int canaisGPU = politica.divisoes[i].canaisGPU;
        const int canaisNPU = proj.N - canaisGPU;
        e3::validar_geometria_densa_E3(int(maximoTokens), proj.K, canaisGPU, canaisNPU, proj.N, proj.K);
    }
    if (politica.politicaLote != "sempre" && politica.politicaLote != "agrupar_prefill_d0")
        throw std::invalid_argument("prefill_NPU_politica_lote aceita somente sempre|agrupar_prefill_d0");
    if (politica.sondaGPUPrimeiroComando) {
        constexpr int N_FAIXA_GPU_DIAG =
            int(dimensoes_modelo::GDN_LINHAS_ENTRADA) - int(dimensoes_modelo::GDN_DIM_V);
        const auto& divGdn = politica.divisoes[size_t(ProjecaoDensaPrefillE3::ENTRADA_GDN)];
        if (!usa_NPU_E3(politica, OperadorPrefillE3::DENSA_ENTRADA, 0u) ||
            !divGdn.presente || divGdn.canaisGPU != N_FAIXA_GPU_DIAG) {
            throw std::invalid_argument(
                "sonda_NPU_GPU=primeiro_comando exige camada 0 entrada_GDN cedida na divisão padrão contratada");
        }
    }
}

/**
 * Confere a forma real antes de o caller avançar estados da requisição.
 * @param politica operadores e camadas cedidos
 * @param linhas M real do bloco, não a capacidade reservada
 * @param maximoTokens capacidade inalterada da receita
 * @return void
 * @throws std::invalid_argument política não qualificada ou M diferente de2048
 * @llmdoc M256 continua sendo artefato exigido, mas não um caso NORMAL longo D41.
 *   A rota GPU sem plug conserva sua capacidade32768 e todas as formas.
 */
inline void validar_forma_prefill_E3(const PoliticaPrefillE3& politica, uint32_t linhas, uint32_t maximoTokens) {
    validar_politica_normal_entrada_E3(politica, maximoTokens);
    if (linhas != uint32_t(e3::LINHAS_BLOCO_E3))
        throw std::invalid_argument("entrada GDN E3 exige bloco cheio M2048; M256 é apenas artefato de prova");
}

/**
 * Divisões padrão das três projeções (regra da F11 + correção Qwen4 entrada_QSA = 4096 da Onda 4C).
 * @return std::array<DivisaoDensaE3,3> Flash-Next: 10336/6144, 8832/5120, 1536/1024; Qwen4: 8256/4096, 5760/4096, 1024/1024
 * @throws std::invalid_argument projeção estreita demais
 */
inline std::array<DivisaoDensaE3, 3> divisoes_padrao_E3() {
    std::array<DivisaoDensaE3, 3> divisoes{};
    for (size_t i = 0; i < divisoes.size(); ++i) {
        const int N = e3::PROJECOES_DENSAS_E3[i].N;
        int npu = canais_NPU_padrao_E3(N);
        // Qwen4 entrada_QSA (N=9856, K=2048): plano_densas.json usa canais_NPU=4096 (compartilha densa_M*_K2048_N4096.e3).
        if (i == size_t(ProjecaoDensaPrefillE3::ENTRADA_QSA) &&
            N == 9856 && e3::N_FAIXA_NPU_GDN_PADRAO_E3 == 4096) {
            npu = 4096;
        }
        divisoes[i] = {true, N - npu};
    }
    return divisoes;
}

/**
 * Carrega divisões explícitas de `<diretorio>/plano_densas.json` sobrepondo divisoes_padrao_E3 (Onda 4C).
 * @param diretorio pasta dos artefatos .e3 (onde pode residir plano_densas.json)
 * @return std::array<DivisaoDensaE3,3> divisões atualizadas conforme plano_densas.json quando presente
 * @throws std::invalid_argument quando plano_densas.json contém divisão inconsistente com o modelo compilado
 * @llmdoc Ausência de plano_densas.json conserva divisoes_padrao_E3() sem erro; divergência de K/N é fail-loud.
 */
inline std::array<DivisaoDensaE3, 3> carregar_divisoes_plano_densas_E3(const std::filesystem::path& diretorio) {
    auto divisoes = divisoes_padrao_E3();
    if (diretorio.empty()) return divisoes;
    const auto arq = diretorio / "plano_densas.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(arq, ec)) return divisoes;
    std::ifstream in(arq);
    if (!in) throw std::runtime_error("plano_densas.json existente mas ilegível: " + arq.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string texto = ss.str();

    auto extrair_int_chave = [&](size_t pos_ini, size_t pos_fim, const char* chave, int& out) -> bool {
        const std::string padrao = std::string("\"") + chave + "\"";
        const size_t p = texto.find(padrao, pos_ini);
        if (p == std::string::npos || p >= pos_fim) return false;
        size_t c = texto.find(':', p + padrao.size());
        if (c == std::string::npos || c >= pos_fim) return false;
        ++c;
        while (c < pos_fim && (texto[c] == ' ' || texto[c] == '\t' || texto[c] == '\r' || texto[c] == '\n')) ++c;
        if (c >= pos_fim || texto[c] < '0' || texto[c] > '9') return false;
        int val = 0;
        while (c < pos_fim && texto[c] >= '0' && texto[c] <= '9') {
            val = val * 10 + (texto[c] - '0');
            ++c;
        }
        out = val;
        return true;
    };

    const size_t p_div = texto.find("\"divisoes\"");
    if (p_div == std::string::npos) return divisoes;
    const size_t p_formas = texto.find("\"formas\"", p_div);
    const size_t limite_div = (p_formas == std::string::npos) ? texto.size() : p_formas;

    for (size_t i = 0; i < e3::PROJECOES_DENSAS_E3.size(); ++i) {
        const auto& proj = e3::PROJECOES_DENSAS_E3[i];
        const std::string chave = std::string("\"") + proj.nome + "\"";
        const size_t p_proj = texto.find(chave, p_div);
        if (p_proj == std::string::npos || p_proj >= limite_div) continue;
        const size_t p_abre = texto.find('{', p_proj + chave.size());
        if (p_abre == std::string::npos || p_abre >= limite_div) continue;
        const size_t p_fecha = texto.find('}', p_abre + 1);
        if (p_fecha == std::string::npos || p_fecha > limite_div) continue;

        int k_lido = 0, n_lido = 0, c_gpu = 0, c_npu = 0;
        if (extrair_int_chave(p_abre, p_fecha, "K", k_lido) && k_lido != proj.K)
            throw std::invalid_argument(std::string("plano_densas.json: K divergente em ") + proj.nome);
        if (extrair_int_chave(p_abre, p_fecha, "N", n_lido) && n_lido != proj.N)
            throw std::invalid_argument(std::string("plano_densas.json: N divergente em ") + proj.nome);
        const bool tem_gpu = extrair_int_chave(p_abre, p_fecha, "canais_GPU", c_gpu);
        const bool tem_npu = extrair_int_chave(p_abre, p_fecha, "canais_NPU", c_npu);
        if (tem_gpu && tem_npu) {
            if (c_gpu <= 0 || c_npu <= 0 || c_gpu + c_npu != proj.N)
                throw std::invalid_argument(std::string("plano_densas.json: canais_GPU+canais_NPU inválido em ") + proj.nome);
            divisoes[i] = {true, c_gpu};
        } else if (tem_gpu) {
            if (c_gpu <= 0 || c_gpu >= proj.N)
                throw std::invalid_argument(std::string("plano_densas.json: canais_GPU fora da faixa em ") + proj.nome);
            divisoes[i] = {true, c_gpu};
        } else if (tem_npu) {
            if (c_npu <= 0 || c_npu >= proj.N)
                throw std::invalid_argument(std::string("plano_densas.json: canais_NPU fora da faixa em ") + proj.nome);
            divisoes[i] = {true, proj.N - c_npu};
        }
    }
    return divisoes;
}

/** @llmdoc Forma densa pedida ao gerador F11: projeções, M, forma, nome e presença. */
struct FormaDensaPedidaE3 {
    std::string projecoes;
    uint32_t M = 0;
    e3::Forma forma{};
    std::string nome;
    bool presente = false;  ///< arquivo regular em diretorioE3
};

/**
 * Lista somente as formas densas das projeções realmente cedidas.
 * @param politica divisões, seleção de camadas, operadores e diretório
 * @return std::vector<FormaDensaPedidaE3> sem nomes repetidos
 * @throws std::invalid_argument divisão ausente ou inválida
 * @llmdoc Usa a mesma seleção estática do executor. Usa
 *   e3::selecionar_forma_densa_E3 e e3::nome_metadados_densa_E3, sem conta local:
 *   K2560 arredonda linhas a 256 (B residente); K6144 a 1024 (passos_L2=1), então
 *   M=256 da saída vira a forma M1024.
 */
inline std::vector<FormaDensaPedidaE3> formas_densas_pedidas_E3(const PoliticaPrefillE3& politica) {
    validar_selecao_camadas_E3(politica);
    std::vector<FormaDensaPedidaE3> pedidas;
    for (uint32_t M : M_PROVA_DENSA_E3)
        for (size_t i = 0; i < e3::PROJECOES_DENSAS_E3.size(); ++i) {
            if (!projecao_cedida_E3(politica, i)) continue;
            const auto& projecao = e3::PROJECOES_DENSAS_E3[i];
            const auto& divisao = politica.divisoes[i];
            if (!divisao.presente || divisao.canaisGPU <= 0 || divisao.canaisGPU >= projecao.N)
                throw std::invalid_argument(std::string("divisão densa ausente ou inválida: ") + projecao.nome);
            e3::Forma forma = e3::selecionar_forma_densa_E3(int(M), projecao.K, projecao.N - divisao.canaisGPU);
            std::string nome = e3::nome_metadados_densa_E3(forma);
            std::error_code erro;
            if (!std::filesystem::is_regular_file(politica.diretorioE3 / nome, erro) &&
                i == size_t(ProjecaoDensaPrefillE3::ENTRADA_QSA) &&
                projecao.K == e3::K_ENTRADA_E3 &&
                e3::N_FAIXA_NPU_GDN_PADRAO_E3 > (projecao.N - divisao.canaisGPU)) {
                // Reaproveita forma de entrada GDN mais larga já presente em disco (ex.: Flash-Next N6144 cobre N5120).
                const e3::Forma larga = e3::selecionar_forma_densa_E3(int(M), projecao.K, e3::N_FAIXA_NPU_GDN_PADRAO_E3);
                const std::string nome_larga = e3::nome_metadados_densa_E3(larga);
                if (std::filesystem::is_regular_file(politica.diretorioE3 / nome_larga, erro)) {
                    forma = larga;
                    nome = nome_larga;
                }
            }
            bool repetida = false;
            for (auto& pedida : pedidas)
                if (pedida.nome == nome) { pedida.projecoes += std::string(",") + projecao.nome; repetida = true; }
            if (repetida) continue;
            pedidas.push_back({projecao.nome, M, forma, nome,
                               std::filesystem::is_regular_file(politica.diretorioE3 / nome, erro)});
        }
    return pedidas;
}

/**
 * Monta a configuração da sessão E3 a partir da política e do maior M.
 * @param politica operadores cedidos e divisões
 * @param maximoTokens maior M de bloco do prefill
 * @return e3::ConfiguracaoSessaoE3 linhas MoE, formas densas e orçamento de BO exato
 * @throws std::invalid_argument divisão inválida, K sem forma, M fora do contrato ou
 *   M máximo sem forma densa declarada numa projeção cedida (recusa antes do Engram)
 * @llmdoc MoE: e3::linhas_MoE_padrao_E3(Mmax) (potências de 2 de 256 até Mmax).
 *   Densas: as formas pedidas somente das projeções das camadas cedidas, sem repetição.
 *   orcamento_bytes_BO = e3::bytes_BO_sessao_E3 da própria configuração (reserva
 *   real declarada pelos shapes; não é estimativa de memória física).
 *   Sonda GPU e modo do preparo de B são copiados da política sem alteração.
 */
inline e3::ConfiguracaoSessaoE3 configurar_sessao_E3(const PoliticaPrefillE3& politica, uint32_t maximoTokens) {
    validar_selecao_camadas_E3(politica);
    e3::ConfiguracaoSessaoE3 configuracao;
    configuracao.diretorio = politica.diretorioE3;
    configuracao.sondaGPUPrimeiroComando = politica.sondaGPUPrimeiroComando;
    configuracao.modoPreparoB = politica.modoPreparoB;
    configuracao.pesosBUnico = politica.pesosBUnico;
    configuracao.pesosBMontagem = politica.pesosBImutaveis;
    configuracao.pesosBMontagemLista = politica.pesosBImutaveisLista;
    configuracao.esperaLoteAssincrona = politica.esperaLoteAssincrona;
    configuracao.diagnostico = politica.diagnostico;
    if (politica.cedidos[size_t(OperadorPrefillE3::MOE)]) configuracao.linhas_MoE = e3::linhas_MoE_padrao_E3(maximoTokens);
    for (const auto& pedida : formas_densas_pedidas_E3(politica)) configuracao.formas_densas.push_back(pedida.forma);
    // O maior bloco precisa de forma em cada projeção realmente cedida, antes do Engram.
    for (size_t i = 0; i < e3::PROJECOES_DENSAS_E3.size(); ++i) {
        if (!projecao_cedida_E3(politica, i)) continue;
        const auto& projecao = e3::PROJECOES_DENSAS_E3[i];
        const auto exigida = e3::selecionar_forma_densa_E3(int(maximoTokens), projecao.K,
                                                           projecao.N - politica.divisoes[i].canaisGPU);
        bool coberta = false;
        for (const auto& forma : configuracao.formas_densas)
            coberta = coberta || (forma.reducao == exigida.reducao && forma.linhas >= exigida.linhas &&
                                  forma.colunas >= exigida.colunas);
        if (!coberta)
            throw std::invalid_argument(std::string("densa E3 cedida sem forma para M máximo ") +
                                        std::to_string(maximoTokens) + " em " + projecao.nome +
                                        " (exige " + e3::nome_metadados_densa_E3(exigida) + ")");
    }
    configuracao.orcamento_bytes_BO = e3::bytes_BO_sessao_E3(configuracao);
    return configuracao;
}

/**
 * Valida TODA a política E3 sem mutação, para o host recusar antes de alocar e do Engram.
 * @param politica operadores cedidos, divisões e diretório
 * @param maximoTokens maior M de bloco (opção prefill_grande)
 * @return e3::ConfiguracaoSessaoE3 configuração da sessão já conferida
 * @throws std::invalid_argument nenhum operador cedido, M fora de 1..32768, diretório vazio, divisão inválida, K sem
 *   forma ou M máximo sem forma densa cedida
 * @throws std::runtime_error artefato .e3 declarado ausente (lista no texto), metadados ilegíveis ou binário
 *   ausente, vazio ou ilegível
 * @llmdoc Só lê o disco, sem HIP/XRT. Recusas previsíveis: operador, M máximo, divisões, bases do prefixo
 *   reaproveitado (KVPREFIXO), formas pedidas e artefatos MoE/densos que não se leem. Nenhum SHA-256, versão, modo,
 *   forma ou tamanho declarado do artefato é comparado com valor esperado. montar() lê os artefatos de novo, confere
 *   que os BOs das formas declaradas cabem no orçamento e conserva os bytes então lidos. Limites do driver e criação
 *   de contexto só são conhecidos em montar().
 */
inline e3::ConfiguracaoSessaoE3 validar_politica_E3(const PoliticaPrefillE3& politica, uint32_t maximoTokens) {
    validar_politica_normal_entrada_E3(politica, maximoTokens);
    // KVPREFIXO: bases só no lote, uma por requisição, múltiplas de 2048, a primeira em 0 e dentro do contexto.
    if (!politica.basesRequisicoes.empty()) {
        if (politica.basesRequisicoes.size() != politica.tokensRequisicoes.size() || politica.basesRequisicoes.front())
            throw std::invalid_argument("bases E3 do prefixo reaproveitado exigem lote, uma por requisição, a primeira em 0");
        for (size_t i = 0; i < politica.basesRequisicoes.size(); ++i)
            if (politica.basesRequisicoes[i] % 2048 ||
                uint64_t(politica.basesRequisicoes[i]) + politica.tokensRequisicoes[i] > 32768)
                throw std::invalid_argument("base E3 do prefixo reaproveitado fora de múltiplo de 2048 ou do contexto");
    }
    bool algum = false;
    for (bool cedido : politica.cedidos) algum = algum || cedido;
    if (!algum) throw std::invalid_argument("plug E3 sem operador cedido: usar ponteiro nulo (caminho GPU)");
    if (!maximoTokens || maximoTokens > moe_grande::TOKENS_MAXIMOS || politica.diretorioE3.empty())
        throw std::invalid_argument("política E3 sem diretório ou M máximo válido");
    auto configuracao = configurar_sessao_E3(politica, maximoTokens);
    std::string ausentes;
    const auto exigir = [&](const std::string& nome) {
        std::error_code erro;
        if (!std::filesystem::is_regular_file(politica.diretorioE3 / nome, erro)) ausentes += " " + nome;
    };
    for (const int linhas : configuracao.linhas_MoE) {
        exigir(e3::nome_metadados_MoE(e3::forma_MoE_E3(linhas, dimensoes_modelo::OCULTO)));
        exigir(e3::nome_metadados_MoE(e3::forma_MoE_E3(linhas, dimensoes_modelo::MOE_INTERMEDIARIO)));
    }
    for (const auto& forma : configuracao.formas_densas) exigir(e3::nome_metadados_densa_E3(forma));
    if (!ausentes.empty()) throw std::runtime_error("artefatos E3 ausentes:" + ausentes);
    for (const int linhas : configuracao.linhas_MoE)
        for (const int reducao : {dimensoes_modelo::OCULTO, dimensoes_modelo::MOE_INTERMEDIARIO}) {
            const auto forma = e3::forma_MoE_E3(linhas, reducao);
            (void)e3::carregar_artefato_E3(politica.diretorioE3 / e3::nome_metadados_MoE(forma));
        }
    for (const auto& forma : configuracao.formas_densas)
        (void)e3::carregar_artefato_E3(politica.diretorioE3 / e3::nome_metadados_densa_E3(forma));
    return configuracao;
}

/**
 * Bytes que o host reserva na sessão HIP (mk_alocar), antes do Engram.
 * @param politica política da receita
 * @param maximoTokens maior M de bloco
 * @return size_t e3::bytes_extras_MoE_E3(linhas_MoE, Mmax): reunido + palavra de erro
 * @throws std::invalid_argument configuração inválida
 * @llmdoc Densa não acrescenta bytes de pipeline (padding no preparo de A/B);
 *   sem MoE cedido sobra só a palavra de erro (256 B). Os BOs XRT são da sessão E3
 *   e entram em bytes_BO_reserva_E3.
 */
inline size_t bytes_reserva_E3(const PoliticaPrefillE3& politica, uint32_t maximoTokens) {
    const auto configuracao = configurar_sessao_E3(politica, maximoTokens);
    return e3::bytes_extras_MoE_E3(configuracao.linhas_MoE, maximoTokens);
}

/**
 * Bytes dos BOs XRT persistentes da sessão E3, montados uma vez antes do Engram.
 * @param politica política da receita
 * @param maximoTokens maior M de bloco
 * @return size_t e3::bytes_BO_sessao_E3 (A, B, C de cada instância, arredondados a 64 KiB)
 * @throws std::invalid_argument configuração inválida
 * @llmdoc Mesmo valor passado em orcamento_bytes_BO; a sessão recusa se exceder.
 */
inline size_t bytes_BO_reserva_E3(const PoliticaPrefillE3& politica, uint32_t maximoTokens) {
    return configurar_sessao_E3(politica, maximoTokens).orcamento_bytes_BO;
}

/**
 * Converte o estado do owner em texto de diagnóstico.
 * @param estado estado lógico E3
 * @return const char* nome estável
 * @llmdoc Só para mensagens; não decide liberação.
 */
inline const char* nome_estado_E3(e3::EstadoOperacaoE3 estado) noexcept {
    using E = e3::EstadoOperacaoE3;
    switch (estado) {
        case E::VAZIO: return "VAZIO"; case E::MONTAGEM: return "MONTAGEM";
        case E::PREPARO_GPU: return "PREPARO_GPU"; case E::PUBLICACAO_XRT: return "PUBLICACAO_XRT";
        case E::SUBMETENDO: return "SUBMETENDO"; case E::NPU_EM_VOO: return "NPU_EM_VOO";
        case E::PUBLICACAO_C: return "PUBLICACAO_C"; case E::CONSUMO_GPU: return "CONSUMO_GPU";
        case E::QUIESCENTE: return "QUIESCENTE"; case E::QUIESCENTE_COM_FALHA: return "QUIESCENTE_COM_FALHA";
        case E::INDETERMINADO: return "INDETERMINADO"; case E::LIBERANDO: return "LIBERANDO";
        case E::FALHA_LIBERACAO: return "FALHA_LIBERACAO";
    }
    return "DESCONHECIDO";
}

/**
 * Lança runtime_error aninhando a causa original da sessão, quando houver.
 * @param mensagem contexto do adaptador
 * @param causa primeira falha capturada pela sessão
 * @return não retorna
 * @throws std::runtime_error sempre, com std::nested_exception quando há causa
 * @llmdoc Preserva a exceção original para o CicloPrefill::erroOriginal.
 */
[[noreturn]] inline void lancar_com_causa_E3(const std::string& mensagem, std::exception_ptr causa) {
    if (causa) {
        try { std::rethrow_exception(causa); }
        catch (...) { std::throw_with_nested(std::runtime_error(mensagem)); }
    }
    throw std::runtime_error(mensagem);
}

/**
 * Plug concreto: uma SessaoE3 persistente por sessão de prefill, com trabalhador dedicado.
 * @llmdoc Serial, chamado só pelo fio despachante do executor. Construir → montar()
 *   antes do Engram → operações → encerrar() (ou destrutor). Falha comum: drenar()
 *   se INDETERMINADO não fatal, depois encerrar_sessao_E3; o plug fica inválido.
 *   INDETERMINADO fatal, dreno sem prova ou fechamento não DESTRUIDA: sessão retida
 *   (nunca destruída aqui), leases seguram o dono das alocações.
 */
class CoordenadorPrefillE3 final : public PlugPrefillE3 {
    const PoliticaPrefillE3 politica_;
    e3::ConfiguracaoSessaoE3 configuracao_;
    std::vector<e3::DonoAlocacaoE3> alocacoes_;
    uint16_t* reunido_ = nullptr;
    size_t capacidadeReunido_ = 0;
    unsigned* erroE3_ = nullptr;
    uint32_t maximoTokens_ = 0;
    e3::SessaoE3* sessao_ = nullptr;
    bool montada_ = false;
    bool invalida_ = false;
    bool retida_ = false;
    uint32_t blocosConcluidos_ = 0;  ///< blocos M2048 concluídos (avança após todas as ops do bloco/chamada M8B)
    uint32_t comandosConcluidos_ = 0;  ///< total de execuções densas NPU concluídas (= identidade_comando da SessaoE3)
    uint32_t opsPorBloco_ = 1;  ///< quantidade de operações densas cedidas por bloco M2048 (Onda 4C)
    struct PassoEsperadoE3 {
        uint32_t camada = 0;
        OperadorPrefillE3 operador = OperadorPrefillE3::DENSA_ENTRADA;
        uint32_t posicao = 0;
    };
    std::vector<PassoEsperadoE3> planoAtivo_;  ///< sequência exata esperada no bloco atual ou na chamada M8B ativa
    size_t cursorPlanoAtivo_ = 0;
    uint32_t subblocosPlanoAtivo_ = 0;
    uint32_t requisicaoAtual_=0, inicioRequisicao_=0;  ///< cursores do plano em blocos M2048, avançados apenas no fim
    uint32_t inicioComandosRequisicao_ = 0;  ///< cursor em comandos E3 no início da requisição atual
    e3::SessaoRetidaE3 retencao_{0};  ///< handle da sessão transferida ao RegistroRetencaoE3 do HOST
    std::optional<e3::TerminoSessaoE3> ultimoTermino_;  ///< diagnóstico copiado antes de esvaziar a capacidade
    std::shared_ptr<e3::AdmissaoNormalEntradaE3> admissaoSessao_;  ///< só na sessão aberta: capacidade ampliável
    std::optional<uint32_t> prefixoSessao_;  ///< blocos M2048 da requisição aberta na sessão (0 = só GPU)
    uint32_t baseSessao_ = 0;  ///< KVPREFIXO na sessão aberta: base (prefixo reaproveitado) da requisição aberta
    bool densaAssincronaEmVoo_ = false;  ///< A4.4: operação submetida via iniciar_densa_assincrona aguardando conclusão
    e3::EstadoOperacaoE3 estadoAssincrono_ = e3::EstadoOperacaoE3::VAZIO;
    uint32_t camadaAssincrona_ = 0;
    OperadorPrefillE3 operadorAssincrono_ = OperadorPrefillE3::DENSA_ENTRADA;
    uint32_t posicaoAssincrona_ = 0;
    std::exception_ptr falhaAposSubmissaoAssincrona_;
    uint64_t ultimoSincronizacoesB_ = 0;  ///< A4.1: cópia preservada após fechamento da sessão

    bool plano_em_andamento() const noexcept { return cursorPlanoAtivo_ < planoAtivo_.size(); }

    static const char* nome_operador_log_E3(OperadorPrefillE3 op, uint32_t camada) noexcept {
        const bool qsa = ((camada + 1u) % uint32_t(dimensoes_modelo::INTERVALO_ATENCAO)) == 0u;
        if (op == OperadorPrefillE3::DENSA_SAIDA) return qsa ? "saida_QSA" : "saida_GDN";
        return qsa ? "entrada_QSA" : "entrada_GDN";
    }

    /**
     * KVPREFIXO: posição absoluta do primeiro bloco NPU da requisição atual.
     * @return int64_t base do prefixo reaproveitado (do cabeçalho na sessão aberta, de basesRequisicoes no lote), ou 0
     *   (legado, lote sem bases, após a última requisição ou sessão sem requisição aberta)
     * @llmdoc Só metadados: o bloco k da requisição fica na posição base + 2048·k. A NPU calcula a projeção de entrada
     *   da GDN camada 0 linha a linha, sem estado entre blocos, então a base só muda a conferência da posição.
     */
    int64_t base_requisicao_atual() const noexcept {
        if (politica_.sessaoAberta) return prefixoSessao_ ? int64_t(baseSessao_) : 0;
        if (politica_.basesRequisicoes.empty() || requisicaoAtual_ >= politica_.basesRequisicoes.size()) return 0;
        return int64_t(politica_.basesRequisicoes[requisicaoAtual_]);
    }

    /**
     * Comandos M2048 admitidos até agora.
     * @return uint32_t plano imutável (legado e lote) ou total acumulado da sessão aberta
     * @throws std::invalid_argument plano legado inválido
     * @llmdoc Fonte única do limite global usado por validar_forma, validar_sequencia_M8B,
     *   executar_densa e pelas conferências de fim.
     */
    uint32_t comandos_admitidos() const {
        return politica_.sessaoAberta ? admissaoSessao_->obter_comandos_previstos() : comandos_plano_E3(politica_);
    }

    /**
     * Blocos M2048 do prefixo da requisição atual.
     * @return uint32_t do cabeçalho (sessão aberta), do lote ou do prefixo único
     * @throws std::invalid_argument sessão aberta sem requisição aberta, lote esgotado ou prefixo inválido
     * @llmdoc Só metadados HOST; não toca a sessão E3.
     */
    uint32_t blocos_requisicao_atual() const {
        if (politica_.sessaoAberta) {
            if (!prefixoSessao_) throw std::invalid_argument("entrada E3 sem requisição aberta na sessão");
            return *prefixoSessao_;
        }
        const bool lote = !politica_.tokensRequisicoes.empty();
        if (lote && requisicaoAtual_ >= politica_.tokensRequisicoes.size())
            throw std::invalid_argument("entrada E3 após última requisição do lote");
        return comandos_entrada_E3(lote ? politica_.tokensRequisicoes[requisicaoAtual_] : politica_.tokensEntrada);
    }

    /**
     * Exige operador cedido e sessão montada, válida e não retida.
     * @param operador operador pedido
     * @param camada índice da camada
     * @return void
     * @throws std::logic_error operador não cedido ou sessão inválida
     * @llmdoc Chamada fora da política é erro de integração, não fallback.
     */
    void exigir_admissao(OperadorPrefillE3 operador, uint32_t camada) const {
        if (!sessao_ || !montada_ || invalida_ || retida_)
            throw std::logic_error("plug E3 sem sessão montada válida: sessão prefill inválida");
        if (camada >= dimensoes_modelo::CAMADAS || !usa_NPU(operador, camada))
            throw std::logic_error("operador prefill não cedido ao E3 pela receita");
    }

    /**
     * Fecha o trabalhador e a sessão; marca retenção se não destruir.
     * @return void
     * @llmdoc noexcept: encerrar_sessao_E3 só lança com ponteiro nulo (excluído).
     */
    void fechar_sessao() noexcept {
        invalida_ = true;
        if (!sessao_) return;
        ultimoSincronizacoesB_ = sessao_->obter_sincronizacoes_B();
        if (politica_.diagnostico) {
            sessao_->obter_diagnostico().emitir_resumo(ultimoSincronizacoesB_);
        }
        if (!sessao_->encerrar_trabalhador()) { reter(); return; }
        try {
            ultimoTermino_ = e3::encerrar_sessao_E3(sessao_);
            if (ultimoTermino_->desfecho != e3::DesfechoFechamentoE3::DESTRUIDA) reter();
        } catch (...) {
            reter();
        }
    }

    /**
     * Transfere a sessão que não terminou ao dono persistente do HOST (RegistroRetencaoE3).
     * @return void
     * @llmdoc §7 da F3: extrair_sessao_retida_E3 zera sessao_ e o registro (nunca destruído)
     *   passa a possuí-la; retencao_ guarda o handle. Se a transferência for recusada
     *   (trabalhador com operação não aguardada), sessao_ continua no plug, que nunca a
     *   destrói. Retenção não é sucesso: o host confere quantidade_fatal/listar.
     */
    void reter() noexcept {
        retida_ = true;
        if (!sessao_) return;
        try { retencao_ = e3::extrair_sessao_retida_E3(sessao_); }
        catch (...) { /* sessao_ fica no plug; destrutor tenta de novo e nunca a solta */ }
    }

    /**
     * Trata um estado não QUIESCENTE de operação ou montagem e lança.
     * @param estado estado devolvido pela sessão
     * @param contexto rótulo da operação
     * @return não retorna
     * @throws std::runtime_error sempre, aninhando obter_resultado().falha
     * @llmdoc INDETERMINADO não fatal → um drenar() explícito; QUIESCENTE_COM_FALHA →
     *   fechar. INDETERMINADO fatal ou que segue INDETERMINADO → reter (transferida ao RegistroRetencaoE3;
     *   nova tentativa por tentar_encerrar_retida ou pelo registro). Sem retry da operação.
     */
    [[noreturn]] void falhar(e3::EstadoOperacaoE3 estado, const std::string& contexto) {
        invalida_ = true;
        const bool fatal = sessao_->obter_falha_fatal();
        if (estado == e3::EstadoOperacaoE3::INDETERMINADO && !fatal) estado = sessao_->drenar();
        const e3::ResultadoOperacaoE3 resultado = sessao_->obter_resultado();
        if (estado == e3::EstadoOperacaoE3::QUIESCENTE_COM_FALHA) fechar_sessao();
        else reter();
        lancar_com_causa_E3(contexto + " estado " + nome_estado_E3(estado) + (fatal ? " (fatal)" : "") +
                            (retida_ ? ": sessão E3 retida, arena e pesos não podem ser liberados" : ": sessão E3 fechada"),
                            resultado.falha);
    }

    /**
     * Conclui uma operação entregue ao trabalhador.
     * @param estado retorno de submeter_*
     * @param fluxo stream do executor
     * @param contexto rótulo
     * @return void
     * @throws std::runtime_error falha da operação
     * @llmdoc Uma espera de variável de condição no despachante (aguardar_operacao);
     *   QUIESCENTE traz consumo E3 comprovado e publicação encadeada no fluxo.
     */
    void concluir(e3::EstadoOperacaoE3 estado, hipStream_t fluxo, const std::string& contexto) {
        if (estado == e3::EstadoOperacaoE3::SUBMETENDO) estado = sessao_->aguardar_operacao(fluxo);
        if (estado != e3::EstadoOperacaoE3::QUIESCENTE) falhar(estado, contexto);
    }

public:
    /**
     * Cria o plug e a capacidade da sessão E3, sem montar.
     * @param politica operadores cedidos, divisões e artefatos
     * @param alocacoes donos fortes da arena, da reserva E3 e dos bancos de pesos
     * @param maximoTokens maior M de bloco (opção prefill_grande)
     * @param extras início da reserva E3 do host (bytes_reserva_E3), alinhado a 256
     * @param bytesExtras bytes da reserva
     * @throws std::invalid_argument política, alocações, reserva ou M inválidos
     * @throws std::runtime_error artefatos .e3 ausentes (lista no texto)
     * @throws std::logic_error admissão NORMAL não qualificada
     * @llmdoc Repete validar_politica_E3 (o host já a chamou ao ler as opções, antes de
     *   qualquer alocação); artefatos ausentes são erro explícito antes de criar.
     *   O plug não aloca memória HIP; os BOs XRT nascem em montar(). Na sessão aberta
     *   a capacidade nasce com zero comandos e fica guardada para abrir_requisicao_sessao.
     */
    CoordenadorPrefillE3(PoliticaPrefillE3 politica, std::vector<e3::DonoAlocacaoE3> alocacoes, uint32_t maximoTokens,
                         void* extras, size_t bytesExtras)
        : politica_(std::move(politica)), alocacoes_(std::move(alocacoes)), maximoTokens_(maximoTokens) {
        if (alocacoes_.empty()) throw std::invalid_argument("plug E3 sem alocações com dono");
        configuracao_ = validar_politica_E3(politica_, maximoTokens_);
        opsPorBloco_ = operacoes_densas_por_bloco_E3(politica_);
        capacidadeReunido_ = e3::capacidade_reunido_MoE_E3(configuracao_.linhas_MoE, maximoTokens_);
        const size_t deslocamentoErro = e3::deslocamento_erro_extras_E3(configuracao_.linhas_MoE, maximoTokens_);
        if (!extras || reinterpret_cast<uintptr_t>(extras) % 256 ||
            bytesExtras < e3::bytes_extras_MoE_E3(configuracao_.linhas_MoE, maximoTokens_))
            throw std::invalid_argument("reserva E3 do host ausente, desalinhada ou menor que bytes_reserva_E3");
        (void)e3::arrendar_regiao_E3(alocacoes_, extras, bytesExtras);  // exige dono declarado; lease descartado
        reunido_ = capacidadeReunido_ ? static_cast<uint16_t*>(extras) : nullptr;
        erroE3_ = reinterpret_cast<unsigned*>(static_cast<unsigned char*>(extras) + deslocamentoErro);
        if (politica_.sessaoAberta && !politica_.tokensRequisicoes.empty())
            throw std::invalid_argument("sessão aberta E3 não admite lote de requisições declarado");
        std::shared_ptr<const e3::AdmissaoNormalEntradaE3> permissao;
        if (politica_.sessaoAberta) {
            admissaoSessao_.reset(new e3::AdmissaoNormalEntradaE3(alocacoes_, e3::SessaoAbertaEntradaE3{}));
            permissao = admissaoSessao_;
        } else {
            permissao.reset(politica_.tokensRequisicoes.empty()
                ? new e3::AdmissaoNormalEntradaE3(alocacoes_, comandos_entrada_E3(politica_.tokensEntrada) * opsPorBloco_)
                : new e3::AdmissaoNormalEntradaE3(alocacoes_, politica_.tokensRequisicoes, opsPorBloco_));
        }
        sessao_ = e3::SessaoE3::criar(configuracao_, std::move(permissao));
    }

    CoordenadorPrefillE3(const CoordenadorPrefillE3&) = delete;
    CoordenadorPrefillE3& operator=(const CoordenadorPrefillE3&) = delete;

    /**
     * Monta a sessão uma vez e inicia o trabalhador dedicado.
     * @return void
     * @throws std::runtime_error montagem falhou (sessão fechada ou retida)
     * @throws std::exception falha ao iniciar o trabalhador
     * @llmdoc Chamado pelo host antes do Engram: device, xclbin, contextos, instruções
     *   e BOs (bytes_BO_reserva_E3) passam a existir aqui, não por camada.
     */
    void montar() {
        if (!sessao_ || montada_ || invalida_) throw std::logic_error("montagem E3 repetida ou sem sessão");
        const auto estado = sessao_->montar();
        if (estado != e3::EstadoOperacaoE3::QUIESCENTE) falhar(estado, "montagem E3");
        sessao_->iniciar_trabalhador();
        montada_ = true;
    }

    /**
     * Fecha trabalhador e sessão no fim do serve.
     * @return bool true quando a sessão foi destruída (ou nunca existiu)
     * @llmdoc false = sessão retida (no RegistroRetencaoE3 do HOST ou, se a
     *   transferência foi recusada, no plug); os leases seguram h.dono.
     */
    bool encerrar() noexcept {
        if (sessao_ && !retida_) fechar_sessao();
        return !sessao_ && !retida_;
    }

    /**
     * Nova tentativa explícita de encerramento da sessão retida (A7).
     * @return e3::TerminoSessaoE3 DESTRUIDA libera; senão continua retida
     * @throws std::logic_error nenhuma sessão retida transferida
     * @llmdoc Delegada a SessaoRetidaE3::tentar_encerrar (§7 F3): fatal sem ação;
     *   drenável → drenar() e fechar se comprovado; QUIESCENTE_COM_FALHA ou
     *   FALHA_LIBERACAO → fechar de novo. Uma chamada, uma tentativa; sem laço.
     */
    e3::TerminoSessaoE3 tentar_encerrar_retida() {
        if (retencao_.obter_identificador()) {
            auto termino = retencao_.tentar_encerrar();
            ultimoTermino_ = termino;
            if (termino.desfecho == e3::DesfechoFechamentoE3::DESTRUIDA && !sessao_) retida_ = false;
            return termino;
        }
        if (!retida_ || !sessao_) throw std::logic_error("plug E3 sem sessão retida");
        if (!sessao_->encerrar_trabalhador())
            throw std::logic_error("retenção local E3 com operação não aguardada: HOST segue impedido");
        auto estado = sessao_->obter_estado();
        if (estado == e3::EstadoOperacaoE3::INDETERMINADO && !sessao_->obter_falha_fatal())
            estado = sessao_->drenar();
        if (estado == e3::EstadoOperacaoE3::INDETERMINADO)
            return {e3::DesfechoFechamentoE3::RETIDA_COM_USUARIO, sessao_->obter_resultado(), estado};
        auto termino = e3::encerrar_sessao_E3(sessao_);
        ultimoTermino_ = termino;
        retida_ = termino.desfecho != e3::DesfechoFechamentoE3::DESTRUIDA;
        return termino;
    }

    /**
     * Fecha a sessão normal; a que não termina vai ao registro persistente do HOST.
     * @return void
     * @llmdoc Nunca descarta retenção: encerrar() → se sobrar sessão, reter(). O
     *   handle retencao_ pode morrer com o plug; o registro continua dono.
     */
    ~CoordenadorPrefillE3() override {
        if (!encerrar() && sessao_) reter();
    }

    /**
     * Informa se o operador foi cedido pela receita.
     * @param operador operador do prefill
     * @param camada índice da camada
     * @return bool cedido
     * @llmdoc Consulta a mesma seleção estática usada no planejamento das formas.
     */
    bool usa_NPU(OperadorPrefillE3 operador, uint32_t camada) const noexcept override {
        return usa_NPU_E3(politica_, operador, camada);
    }

    /**
     * Confere a forma real sem mutar sessão nem estados da requisição.
     * @param linhas M real do bloco
     * @param posicao primeira posição absoluta, previamente conferida pelo laço
     * @return void
     * @throws std::invalid_argument bloco fora do plano finito ou M diferente de2048
     * @llmdoc Chamado antes da abertura/zeramento HOST. Só aceita a próxima posição
     *   exata; no lote exige fim explícito entre prompts. Não renova o plano nem toca hardware.
     *   Na sessão aberta o tamanho do prefixo vem do cabeçalho (abrir_requisicao_sessao).
     *   Com prefixo reaproveitado (KVPREFIXO), a próxima posição conta a partir da base da requisição.
     */
    void validar_forma(uint32_t linhas, int64_t posicao) const override {
        validar_forma_prefill_E3(politica_, linhas, maximoTokens_);
        const uint32_t blocosRequisicao = blocos_requisicao_atual();
        if (invalida_ || retida_ || plano_em_andamento() || blocosConcluidos_ < inicioRequisicao_ ||
            blocosConcluidos_ - inicioRequisicao_ >= blocosRequisicao ||
            uint64_t(comandosConcluidos_) + opsPorBloco_ > comandos_admitidos() ||
            posicao != base_requisicao_atual() + int64_t(blocosConcluidos_ - inicioRequisicao_) * 2048)
            throw std::invalid_argument("entrada E3 fora da próxima posição do plano finito M2048");
    }

    void validar_sequencia_M8B(uint32_t subblocosCheios, int64_t posicao) const override {
        if (!subblocosCheios) throw std::invalid_argument("chamada M8B com NPU sem sub-bloco de 2048 linhas");
        validar_forma(2048, posicao);
        const uint32_t blocosRequisicao = blocos_requisicao_atual();
        const uint64_t ateBlocos = uint64_t(blocosConcluidos_) + subblocosCheios;
        const uint64_t ateCmds = uint64_t(comandosConcluidos_) + uint64_t(subblocosCheios) * opsPorBloco_;
        if (ateBlocos - inicioRequisicao_ > blocosRequisicao || ateCmds > comandos_admitidos())
            throw std::invalid_argument("sub-blocos M8B além do plano finito M2048 da requisição");
    }

    void validar_identidade_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) const {
        validar_forma(linhas, posicao);
        if (requisicao != requisicaoAtual_)
            throw std::invalid_argument("entrada E3 fora da identidade da requisição prevista");
    }

    void iniciar_bloco(uint64_t requisicao, uint32_t linhas, int64_t posicao) override {
        validar_identidade_bloco(requisicao, linhas, posicao);
        planoAtivo_.clear();
        planoAtivo_.reserve(opsPorBloco_);
        for (uint32_t c = 0; c < uint32_t(dimensoes_modelo::CAMADAS); ++c) {
            if (usa_NPU(OperadorPrefillE3::DENSA_ENTRADA, c))
                planoAtivo_.push_back({c, OperadorPrefillE3::DENSA_ENTRADA, uint32_t(posicao)});
            if (usa_NPU(OperadorPrefillE3::DENSA_SAIDA, c))
                planoAtivo_.push_back({c, OperadorPrefillE3::DENSA_SAIDA, uint32_t(posicao)});
        }
        cursorPlanoAtivo_ = 0;
        subblocosPlanoAtivo_ = 1;
    }

    void iniciar_chamada_M8B(uint64_t requisicao, uint32_t subblocosCheios, int64_t posicao) override {
        validar_sequencia_M8B(subblocosCheios, posicao);
        if (requisicao != requisicaoAtual_)
            throw std::invalid_argument("chamada M8B E3 fora da identidade da requisição prevista");
        planoAtivo_.clear();
        planoAtivo_.reserve(size_t(subblocosCheios) * size_t(opsPorBloco_));
        for (uint32_t c = 0; c < uint32_t(dimensoes_modelo::CAMADAS); ++c) {
            const bool ent = usa_NPU(OperadorPrefillE3::DENSA_ENTRADA, c);
            const bool sai = usa_NPU(OperadorPrefillE3::DENSA_SAIDA, c);
            if (!ent && !sai) continue;
            for (uint32_t k = 0; k < subblocosCheios; ++k) {
                const uint32_t posK = uint32_t(posicao) + k * uint32_t(e3::LINHAS_BLOCO_E3);
                if (ent) planoAtivo_.push_back({c, OperadorPrefillE3::DENSA_ENTRADA, posK});
                if (sai) planoAtivo_.push_back({c, OperadorPrefillE3::DENSA_SAIDA, posK});
            }
        }
        cursorPlanoAtivo_ = 0;
        subblocosPlanoAtivo_ = subblocosCheios;
    }

    void concluir_requisicao_lote(uint64_t requisicao) {
        if (politica_.tokensRequisicoes.empty() || requisicao != requisicaoAtual_ ||
            requisicaoAtual_ >= politica_.tokensRequisicoes.size() || invalida_ || retida_ || !sessao_ ||
            plano_em_andamento())
            throw std::logic_error("fim E3 fora da requisição do lote");
        const uint32_t blocosReq = comandos_entrada_E3(politica_.tokensRequisicoes[requisicaoAtual_]);
        const uint32_t esperadosBlocos = inicioRequisicao_ + blocosReq;
        const uint32_t esperadosCmds = inicioComandosRequisicao_ + blocosReq * opsPorBloco_;
        const auto resultado = sessao_->obter_resultado();
        const bool trabalhadorOk = (politica_.modoTrabalhador == e3::ModoTrabalhadorE3::PERSISTENTE)
            ? sessao_->trabalhador_ocioso()
            : sessao_->encerrar_trabalhador();
        if (blocosConcluidos_ != esperadosBlocos || comandosConcluidos_ != esperadosCmds ||
            resultado.estado != e3::EstadoOperacaoE3::QUIESCENTE ||
            resultado.estado_ERT != ERT_CMD_STATE_COMPLETED || resultado.identidade_comando != esperadosCmds ||
            resultado.comandos_consumidos != esperadosCmds || resultado.falha || resultado.falha_diagnostico ||
            !trabalhadorOk)
            throw std::logic_error("fim E3 sem plano consumido e quiescência comprovada");
        std::fprintf(stderr, "RESULTADO NPU REQUISICAO requisicao=%llu comandos_consumidos=%u sincronizacoes_B=%llu estado=QUIESCENTE contexto_vivo=sim BOs_reusados=sim fechamento=adiado_ao_fim_lote\n",
            (unsigned long long)requisicao, esperadosCmds, (unsigned long long)resultado.sincronizacoes_B);
        std::fflush(stderr);
        inicioRequisicao_ = esperadosBlocos;
        inicioComandosRequisicao_ = esperadosCmds;
        ++requisicaoAtual_;
    }

    uint64_t requisicao_atual() const noexcept { return requisicaoAtual_; }

    void abrir_requisicao_sessao(uint64_t requisicao, uint32_t tokensPrompt, uint32_t base = 0) {
        if (!politica_.sessaoAberta || prefixoSessao_ || requisicao != requisicaoAtual_ || invalida_ || retida_ ||
            !sessao_ || !montada_ || plano_em_andamento() || blocosConcluidos_ != inicioRequisicao_ ||
            comandosConcluidos_ != comandos_admitidos())
            throw std::logic_error("abertura de requisição E3 fora da sessão aberta ou com plano pendente");
        if (!tokensPrompt) throw std::invalid_argument("requisição da sessão E3 sem prompt");
        if (base % 2048 || base >= tokensPrompt)
            throw std::invalid_argument("base da requisição da sessão E3 fora de múltiplo de 2048 abaixo do prompt");
        const uint32_t prefixo = tokensPrompt / 2048 - base / 2048;
        if (prefixo) admissaoSessao_->ampliar_sessao(comandos_entrada_E3(prefixo * 2048) * opsPorBloco_);
        prefixoSessao_ = prefixo;
        baseSessao_ = base;
    }

    void cancelar_requisicao_sessao(uint64_t requisicao) {
        if (!politica_.sessaoAberta || !prefixoSessao_ || requisicao != requisicaoAtual_ || invalida_ || retida_ ||
            !sessao_ || plano_em_andamento() || blocosConcluidos_ != inicioRequisicao_ ||
            sessao_->obter_resultado().identidade_comando != comandosConcluidos_)
            throw std::logic_error("cancelamento E3 de requisição da sessão com bloco iniciado ou comando submetido");
        if (*prefixoSessao_) admissaoSessao_->recolher_sessao((*prefixoSessao_) * opsPorBloco_);
        prefixoSessao_.reset();
        baseSessao_ = 0;
    }

    void concluir_requisicao_sessao(uint64_t requisicao) {
        if (!politica_.sessaoAberta || !prefixoSessao_ || requisicao != requisicaoAtual_ || invalida_ || retida_ ||
            !sessao_ || plano_em_andamento())
            throw std::logic_error("fim E3 fora da requisição aberta da sessão");
        const uint32_t esperadosBlocos = inicioRequisicao_ + *prefixoSessao_;
        const uint32_t cmdsReq = (*prefixoSessao_) * opsPorBloco_;
        const uint32_t esperadosCmds = inicioComandosRequisicao_ + cmdsReq;
        if (blocosConcluidos_ != esperadosBlocos || comandosConcluidos_ != esperadosCmds ||
            esperadosCmds != comandos_admitidos())
            throw std::logic_error("fim E3 com prefixo da requisição da sessão não consumido");
        if (*prefixoSessao_) {
            const auto resultado = sessao_->obter_resultado();
            const bool trabalhadorOk = (politica_.modoTrabalhador == e3::ModoTrabalhadorE3::PERSISTENTE)
                ? sessao_->trabalhador_ocioso()
                : sessao_->encerrar_trabalhador();
            if (resultado.estado != e3::EstadoOperacaoE3::QUIESCENTE || resultado.estado_ERT != ERT_CMD_STATE_COMPLETED ||
                resultado.identidade_comando != esperadosCmds || resultado.comandos_consumidos != esperadosCmds ||
                resultado.falha || resultado.falha_diagnostico || !trabalhadorOk)
                throw std::logic_error("fim E3 da sessão sem plano consumido e quiescência comprovada");
        }
        std::fprintf(stderr, "RESULTADO NPU REQUISICAO requisicao=%llu comandos_requisicao=%u comandos_consumidos=%u base=%u sincronizacoes_B=%llu estado=QUIESCENTE contexto_vivo=sim BOs_reusados=sim fechamento=adiado_ao_fim_sessao\n",
            (unsigned long long)requisicao, cmdsReq, esperadosCmds, baseSessao_,
            (unsigned long long)sessao_->obter_sincronizacoes_B());
        std::fflush(stderr);
        inicioRequisicao_ = esperadosBlocos;
        inicioComandosRequisicao_ = esperadosCmds;
        ++requisicaoAtual_;
        prefixoSessao_.reset();
        baseSessao_ = 0;
    }

    void conferir_sessao_consumida() const {
        if (!politica_.sessaoAberta || prefixoSessao_ || plano_em_andamento() || invalida_ || retida_ ||
            comandosConcluidos_ != comandos_admitidos())
            throw std::logic_error("sessão aberta E3 encerrada com requisição ou comando pendente");
    }

    void conferir_prefixo_consumido() const {
        if (!sessao_ || invalida_ || retida_ || plano_em_andamento() ||
            comandosConcluidos_ != comandos_admitidos())
            throw std::logic_error("prefixo textual E3 incompleto ou inválido");
        const auto resultado = sessao_->obter_resultado();
        if (resultado.estado != e3::EstadoOperacaoE3::QUIESCENTE || resultado.falha || resultado.falha_diagnostico ||
            resultado.estado_ERT != ERT_CMD_STATE_COMPLETED || resultado.identidade_comando != comandosConcluidos_ ||
            resultado.comandos_consumidos != comandosConcluidos_)
            throw std::logic_error("prefixo textual E3 sem consumidor comprovado");
    }

    void coletar_sonda_GPU_normal() {
        if (!politica_.sondaGPUPrimeiroComando) return;
        conferir_prefixo_consumido();
        // A4.2: com trabalhador persistente ativo no fim normal do plano, encerrar antes de coletar a sonda.
        if (politica_.modoTrabalhador == e3::ModoTrabalhadorE3::PERSISTENTE && !sessao_->encerrar_trabalhador()) {
            invalida_ = true;
            reter();
            throw std::runtime_error("encerramento do trabalhador persistente E3 antes da sonda falhou");
        }
        sessao_->coletar_sonda_GPU_normal();
    }

    void conferir_lote_consumido() const {
        if (politica_.tokensRequisicoes.empty() || requisicaoAtual_ != politica_.tokensRequisicoes.size() ||
            comandosConcluidos_ != comandos_plano_E3(politica_) || plano_em_andamento() || invalida_ || retida_)
            throw std::logic_error("lote E3 não consumiu integralmente todas as requisições");
    }

    /**
     * Quantidade de sessões E3 retidas (0 ou 1).
     * @return size_t 1 quando a sessão não pode ser destruída
     * @llmdoc Diferente de zero: arena/pesos cedidos não podem ser liberados.
     */
    size_t capacidades_retidas() const noexcept override { return retida_ ? 1 : 0; }

    /**
     * Consulta o último fechamento sem tocar uma capacidade já destruída.
     * @return std::optional<e3::TerminoSessaoE3> diagnóstico capturado, ausente antes de fechar
     * @llmdoc Preserva resultado e estado antes de esvaziar sessão ou handle. Uso serial pelo dono HOST.
     */
    std::optional<e3::TerminoSessaoE3> obter_ultimo_termino() const { return ultimoTermino_; }

    /**
     * Informa capacidade ainda viva, mesmo quando a transferência foi recusada.
     * @return bool sessão local ou retida no registro
     * @llmdoc O HOST mantém o coordenador forte desde antes da montagem até DESTRUIDA.
     */
    bool possui_sessao() const noexcept { return sessao_ || retida_; }

    /**
     * Informa fatalidade da retenção já transferida.
     * @return bool verdadeiro somente com diagnóstico fatal do provider
     * @throws std::exception consulta do registro falhou
     * @llmdoc Retenção local não transferida é impedimento mesmo sem fatalidade conhecida.
     */
    bool retencao_fatal() const {
        return retencao_.obter_identificador() &&
            retencao_.consultar().situacao == e3::SituacaoRetencaoE3::INDETERMINADO_FATAL;
    }

    /**
     * Esperas reais desde a montagem: (EventSynchronize, wait2).
     * @return std::pair<uint64_t,uint64_t> contadores da sessão
     * @llmdoc Diagnóstico para cruzar com a tabela §3 da F3; zero sem sessão.
     */
    std::pair<uint64_t, uint64_t> esperas() const noexcept {
        return sessao_ ? sessao_->obter_esperas() : std::pair<uint64_t, uint64_t>{0, 0};
    }

    /** Quantidade de sincronizações TO_DEVICE de B na sessão (A4.1). @return uint64_t */
    uint64_t sincronizacoes_B() const noexcept {
        return sessao_ ? sessao_->obter_sincronizacoes_B() : ultimoSincronizacoesB_;
    }

    /** Quantidade de threads trabalhadoras criadas na sessão (1 no modo persistente A4.2). @return uint64_t */
    uint64_t criacoes_trabalhador() const noexcept {
        return sessao_ ? sessao_->obter_criacoes_trabalhador() : 0;
    }

    /** Retorna o evento HIP de publicação da sessão E3 para hipStreamWaitEvent (A4.4). @return hipEvent_t */
    hipEvent_t obter_evento_publicacao_E3() const noexcept override {
        return sessao_ ? sessao_->obter_evento_publicacao() : nullptr;
    }

    /** Informa se o desacoplamento Engram × NPU (prefill_NPU_engram_paralelo) está ativo (A4.4). @return bool */
    bool usa_engram_paralelo() const noexcept override { return politica_.engramParalelo; }

    /** Informa se a espera assíncrona de lote (prefill_NPU_espera_lote_assincrona) está ativa (A4.4). @return bool */
    bool usa_espera_lote_assincrona() const noexcept override { return politica_.esperaLoteAssincrona; }

    /** Consulta não-bloqueante se a densa assíncrona pendente já terminou (A4.4). @return bool */
    bool consultar_densa_concluida() const noexcept override {
        return !densaAssincronaEmVoo_ || (sessao_ && sessao_->operacao_concluida_sem_bloqueio());
    }

    /** Registra tempo de espera Engram no diagnóstico fora do caminho quente (A4.4). @param ms milissegundos */
    void registrar_engram_espera_ms(double ms) noexcept {
        if (sessao_ && politica_.diagnostico) sessao_->obter_diagnostico().registrar_engram_espera_ms(ms);
    }

    /** Registra passo de decode J2/J3/J4 no diagnóstico fora do caminho quente (A4.4).
     * @param vagasAtivas número de vagas ativas no passo @param latenciaMs latência em ms */
    void registrar_passo_decode_diagnostico(uint32_t vagasAtivas, double latenciaMs) noexcept {
        if (sessao_ && politica_.diagnostico)
            sessao_->obter_diagnostico().registrar_passo_decode(vagasAtivas, latenciaMs);
    }

    /** Emite o resumo diagnóstico fora do caminho quente (A4.4). @param saida fluxo de saída */
    void emitir_resumo_diagnostico(std::FILE* saida = stderr) const noexcept {
        if (sessao_ && politica_.diagnostico)
            sessao_->obter_diagnostico().emitir_resumo(sessao_->obter_sincronizacoes_B(), saida);
    }

    /**
     * Executa o MoE da camada pela sessão persistente e pelo trabalhador.
     * @param camada índice da camada
     * @param entrada X BF16 e top-k do roteador
     * @param agrupamento áreas CSR F4 com latch persistente
     * @param bancos bancos F3 da camada
     * @param saidas intermediario (H), parcelas (Ys) e saida
     * @param fluxo stream do executor
     * @param blocos grade da combinação F4
     * @return void
     * @throws std::exception latch F4, guarda E3, HIP, falha ou retenção
     * @llmdoc Ordem: agrupamento F4 no fluxo → leases → submeter_CSR (grava a entrada
     *   por evento; latch F4 conferido pela sessão, que zera a própria palavra) →
     *   aguardar_operacao (publicação encadeada) → combinar_parcelas no fluxo.
     */
    void executar_MoE(uint32_t camada, const moe_grande::Entrada& entrada,
        const moe_grande::Agrupamento& agrupamento, const moe_grande::Bancos& bancos,
        const moe_grande::Saidas& saidas, hipStream_t fluxo, uint32_t blocos) override {
        exigir_admissao(OperadorPrefillE3::MOE, camada);
        if (!entrada.tokens || entrada.tokens > maximoTokens_)
            throw std::invalid_argument("MoE E3: M fora do máximo reservado no plug");
        e3::TrabalhoMoE areas{entrada.x, agrupamento.tokens, agrupamento.coeficientes, reunido_,
            reinterpret_cast<_Float16*>(saidas.intermediario), saidas.parcelas, erroE3_, agrupamento.erro,
            size_t(entrada.tokens), capacidadeReunido_};
        f3moe::BancoExperts pesos{};
        pesos.gate_w = bancos.porta;   pesos.gate_s = bancos.escala_porta;
        pesos.up_w = bancos.expansao;  pesos.up_s = bancos.escala_expansao;
        pesos.down_w = bancos.reducao; pesos.down_s = bancos.escala_reducao;
        (void)moe_grande::exigir_agrupamento(entrada, agrupamento);
        moe_grande::exigir_aritmetica(bancos, saidas, blocos);
        auto leases = e3::montar_leases_MoE_E3(alocacoes_, agrupamento.deslocamentos, pesos, areas);
        moe_grande::enfileirar_agrupamento(entrada, agrupamento, fluxo);
        concluir(sessao_->submeter_CSR(fluxo, agrupamento.deslocamentos, pesos, areas, std::move(leases)),
                 fluxo, "MoE E3 camada " + std::to_string(camada));
        moe_grande::enfileirar_combinacao_parcelas(entrada, agrupamento, saidas, fluxo, blocos);
    }

    /**
     * Executa uma projeção densa dividida GPU/NPU pela sessão.
     * @param operador DENSA_ENTRADA (GDN/QSA pelo N) ou DENSA_SAIDA
     * @param camada índice da camada
     * @param dados descritor F3 do caminho GPU, modo F32 sem split-K
     * @param fluxo stream do executor
     * @param aposSubmissao ação HOST opcional, executada uma vez entre a submissão E3 e a espera
     * @return void
     * @throws std::invalid_argument projeção/camada incompatível ou M diferente de2048
     * @throws std::exception HIP, XRT, falha, retenção ou falha da ação HOST (relançada após o join)
     * @llmdoc Só executa o bloco vinculado pelo caller. COMPLETED/FROM_DEVICE e
     *   consumo HIP são comprovados na sessão; depois faz join antes de avançar
     *   o ordinal. Falha nunca renova o plano nem libera recursos ainda vivos.
     *   A ação opcional não toca regiões cedidas ao E3; falha dela invalida a sessão
     *   sem avançar o ordinal. A posição vinculada conta a partir da base da requisição (KVPREFIXO).
     */
    /**
     * Submete a projeção densa ao trabalhador persistente sem bloquear no aguardar (A4.2 + A4.4).
     * @param operador DENSA_ENTRADA ou DENSA_SAIDA
     * @param camada índice da camada
     * @param dados descritor F3 do caminho GPU
     * @param fluxo stream produtor do executor
     * @param aposSubmissao ação HOST opcional (ex.: disparo paralelo Engram ou zeragem adiada)
     * @return void
     * @throws std::exception guarda, forma ou erro de submissão
     * @llmdoc No modo PERSISTENTE (A4.2), zero std::thread é criada por bloco. O chamador pode
     *   iniciar a leitura Engram assíncrona imediatamente antes de chamar concluir_densa_assincrona(fluxo).
     */
    void iniciar_densa_assincrona(OperadorPrefillE3 operador, uint32_t camada,
        const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao = nullptr) override {
        if (densaAssincronaEmVoo_)
            throw std::logic_error("densa E3 assíncrona iniciada com operação anterior ainda em voo");
        if (operador != OperadorPrefillE3::DENSA_ENTRADA && operador != OperadorPrefillE3::DENSA_SAIDA)
            throw std::logic_error("executar_densa com operador não denso");
        exigir_admissao(operador, camada);
        size_t indice = e3::PROJECOES_DENSAS_E3.size();
        for (size_t i = 0; i < e3::PROJECOES_DENSAS_E3.size(); ++i)
            if (e3::PROJECOES_DENSAS_E3[i].N == dados.n && e3::PROJECOES_DENSAS_E3[i].K == dados.k) indice = i;
        if (indice == e3::PROJECOES_DENSAS_E3.size() ||
            (indice == size_t(ProjecaoDensaPrefillE3::SAIDA)) != (operador == OperadorPrefillE3::DENSA_SAIDA))
            throw std::invalid_argument("projeção densa incompatível com o operador E3");
        if (dados.m <= 0) throw std::invalid_argument("densa E3: M não positivo");
        validar_forma_prefill_E3(politica_, uint32_t(dados.m), maximoTokens_);
        if (operador == OperadorPrefillE3::DENSA_ENTRADA &&
            ((camada + 1) % dimensoes_modelo::INTERVALO_ATENCAO == 0) !=
                (indice == size_t(ProjecaoDensaPrefillE3::ENTRADA_QSA)))
            throw std::invalid_argument("projeção densa E3 incompatível com a camada declarada");

        if (!plano_em_andamento() || comandosConcluidos_ >= comandos_admitidos())
            throw std::logic_error("densa E3 sem bloco ou chamada M8B vinculada ao plano finito");
        const auto& passoAtual = planoAtivo_[cursorPlanoAtivo_];
        if (passoAtual.camada != camada || passoAtual.operador != operador)
            throw std::logic_error("densa E3 fora da ordem esperada do plano (esperado camada=" +
                                   std::to_string(passoAtual.camada) + " op=" +
                                   std::to_string(uint32_t(passoAtual.operador)) + ", recebido camada=" +
                                   std::to_string(camada) + " op=" + std::to_string(uint32_t(operador)) + ")");
        const int canaisGPU = politica_.divisoes[indice].canaisGPU;
        (void)prefill_denso::planejar_faixa_densa(dados.m, dados.n, dados.k, 0, canaisGPU);
        prefill_denso::validar_densa(dados, prefill_denso::ModoSaidaDensa::F32, 0, 0);
        auto leases = e3::montar_leases_densa_E3(alocacoes_, dados, erroE3_);
        ContextoHOSTPrefill contextoMedicao(telemetriaHOSTPrefillAtual, uint64_t(comandosConcluidos_) + 1);
        // A4.2: no modo PERSISTENTE, a thread criada em montar() é reutilizada sem create/join por bloco.
        if (politica_.modoTrabalhador == e3::ModoTrabalhadorE3::POR_BLOCO && comandosConcluidos_) {
            medir_HOST_prefill("E3_iniciar_trabalhador", [&] { sessao_->iniciar_trabalhador(); });
        } else if (politica_.modoTrabalhador == e3::ModoTrabalhadorE3::PERSISTENTE && !sessao_->trabalhador_ocioso()) {
            throw std::logic_error("trabalhador persistente E3 não está ocioso antes da submissão");
        }
        estadoAssincrono_ = medir_HOST_prefill("E3_submissao_operacao", [&] {
            return e3::submeter_soma_densa_E3(*sessao_, fluxo, dados, canaisGPU, erroE3_, std::move(leases),
                                              camada, uint32_t(operador));
        });
        camadaAssincrona_ = camada;
        operadorAssincrono_ = operador;
        posicaoAssincrona_ = passoAtual.posicao;
        falhaAposSubmissaoAssincrona_ = nullptr;
        densaAssincronaEmVoo_ = true;
        // Opt-in prefill_zeragem=apos_entrada_camada0 / disparo paralelo Engram (A4.4):
        // roda enquanto a operação E3 já submetida avança.
        if (aposSubmissao && *aposSubmissao) {
            try {
                medir_HOST_prefill("zeragem_abertura_adiada_submissao_HOST", [&] {
                    std::exchange(*aposSubmissao, nullptr)();
                });
            } catch (...) {
                falhaAposSubmissaoAssincrona_ = std::current_exception();
            }
        }
    }

    void concluir_densa_assincrona(hipStream_t fluxo) override {
        if (!densaAssincronaEmVoo_)
            throw std::logic_error("concluir_densa_assincrona sem operação densa E3 em voo");
        densaAssincronaEmVoo_ = false;
        ContextoHOSTPrefill contextoMedicao(telemetriaHOSTPrefillAtual, uint64_t(comandosConcluidos_) + 1);
        const auto inicioEspera = politica_.diagnostico
            ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        medir_HOST_prefill("E3_aguardar_operacao_publicacao", [&] {
            concluir(estadoAssincrono_, fluxo, "densa E3 camada " + std::to_string(camadaAssincrona_));
        });
        const bool persistente = (politica_.modoTrabalhador == e3::ModoTrabalhadorE3::PERSISTENTE);
        if (!persistente) {
            if (!medir_HOST_prefill("E3_join_trabalhador", [&] { return sessao_->encerrar_trabalhador(); })) {
                invalida_ = true;
                reter();
                throw std::runtime_error("join do bloco E3 falhou; owner conservado, sem reuso");
            }
        } else if (!sessao_->trabalhador_ocioso()) {
            invalida_ = true;
            reter();
            throw std::runtime_error("trabalhador persistente E3 não retornou a ocioso; owner conservado, sem reuso");
        }
        if (politica_.diagnostico) {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - inicioEspera).count();
            sessao_->obter_diagnostico().registrar_join_ms(ms);
        }
        if (falhaAposSubmissaoAssincrona_) {
            invalida_ = true;
            auto erro = std::exchange(falhaAposSubmissaoAssincrona_, nullptr);
            std::rethrow_exception(erro);
        }
        const auto resultado = sessao_->obter_resultado();
        if (resultado.identidade_comando != uint64_t(comandosConcluidos_) + 1 ||
            resultado.comandos_consumidos != resultado.identidade_comando ||
            resultado.estado_ERT != ERT_CMD_STATE_COMPLETED) {
            invalida_ = true;
            throw std::logic_error("bloco E3 sem ordinal e consumidor comprovados");
        }
        const char* nomeOp = nome_operador_log_E3(operadorAssincrono_, camadaAssincrona_);
        std::fprintf(stderr, "RESULTADO NPU BLOCO camada=%u operador=%s M=%d p=%u commandID=%llu estado_ERT=COMPLETED FROM_DEVICE=concluido consumidor_HIP=concluido trabalhador=%s sincronizacoes_B=%llu comandos_previstos=%llu intervencao_multibloco=%u\n",
            camadaAssincrona_, nomeOp, e3::LINHAS_BLOCO_E3, posicaoAssincrona_,
            (unsigned long long)resultado.identidade_comando,
            persistente ? "persistente" : "join",
            (unsigned long long)resultado.sincronizacoes_B,
            (unsigned long long)resultado.comandos_previstos,
            (!politica_.tokensRequisicoes.empty() || politica_.tokensEntrada > uint32_t(e3::LINHAS_BLOCO_E3) || politica_.sessaoAberta) ? 1u : 0u);
        if (!politica_.tokensRequisicoes.empty() || politica_.sessaoAberta)
            std::fprintf(stderr, "NPU %s requisicao=%u p=%u M=%d camada=%u operador=%s commandID=%llu\n",
                politica_.sessaoAberta ? "sessao" : "lote", requisicaoAtual_, posicaoAssincrona_,
                e3::LINHAS_BLOCO_E3, camadaAssincrona_, nomeOp, (unsigned long long)resultado.identidade_comando);
        std::fflush(stderr);
        ++comandosConcluidos_;
        ++cursorPlanoAtivo_;
        if (cursorPlanoAtivo_ == planoAtivo_.size()) {
            blocosConcluidos_ += subblocosPlanoAtivo_;
            planoAtivo_.clear();
            cursorPlanoAtivo_ = 0;
            subblocosPlanoAtivo_ = 0;
        }
    }

    void executar_densa(OperadorPrefillE3 operador, uint32_t camada,
        const prefill_denso::ParametrosDensos& dados, hipStream_t fluxo,
        std::function<void()>* aposSubmissao = nullptr) override {
        iniciar_densa_assincrona(operador, camada, dados, fluxo, aposSubmissao);
        concluir_densa_assincrona(fluxo);
    }
};

}  // namespace megakernel::prefill_grande::npu
