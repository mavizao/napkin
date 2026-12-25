/**
 * Partição do prompt e plano de arena do executor de prefill M8B (MoE de N linhas, passos de até 2048 linhas).
 *
 * Responsabilidades:
 * - partir o prefixo do prefill grande em sub-blocos de 2048 linhas mais a cauda, como a produção parte em blocos, e dizer
 *   em que linha do último cai a guarda do prefixo;
 * - dimensionar os bancos persistentes de N linhas, os bancos do passo (um sub-bloco por vez, coloridos por fases como
 *   o plano por fases da produção) e a área do MoE de N linhas com a capacidade de faixas da CSR por segmentos;
 * - provar, pela mesma conferência de vidas do plano por fases, que nenhum par simultâneo sobrepõe bytes;
 * - devolver o maior plano para a reserva da arena do host.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Só capacidades e metadados HOST (C++ puro): não aloca, não lança e não estima tempo. Contrato em execucoes/PORTE-395/EXECUTOR-M8B-20261125/CONTRATO.md (seções 2 e 5).
 *   Bancos persistentes (vivos em todas as fases): RESIDUO_A e RESIDUO_B F32 [N][10240] (o ping-pong da produção, um
 *   par de fatias por sub-bloco), SAIDA_MOE F32 [N][2560], HC_INJECAO F32 [N][4], ENTRADA_MOE BF16 [N][2560], TOKENS,
 *   COMPRIMENTOS, ENGRAM_IDS, ENGRAM_SLOTS e ERRO_MOE. Bancos do passo com as fases da produção, menos as que passaram
 *   aos persistentes: ENTRADA_DENSA deixa de viver em MISTURADOR_MOE e MOE (o HC do MoE grava ENTRADA_MOE). A parte da
 *   frente da área do MoE (roteador, CSR e intermediário) vive em MOE e COMBINAR_MOE, porque a combinação fundida
 *   confere o mapa de linhas contra o que ela grava (NORMADO e TEMP_HC); as parcelas (acumulador F32 [N][2560] no
 *   começo) e o trabalho do roteador vivem em todas as fases, porque a combinação do sub-bloco k só roda no passo k da
 *   camada seguinte, depois do corpo dos passos anteriores.
 */
#pragma once
#include <algorithm>
#include <array>
#include <initializer_list>
#include <numeric>
#include <vector>
#include "memoria_por_fases.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {

/** @llmdoc Linhas de um sub-bloco cheio do executor M8B (o bloco da produção). */
constexpr uint32_t LINHAS_SUBBLOCO_M8B = 2048;
/** @llmdoc Maior cauda que fica fora do executor M8B e roda depois dele como bloco pequeno da rota legada. */
constexpr uint32_t RESTO_MAXIMO_M8B = 64;

/** @llmdoc Partição de um prefixo do prefill grande; tokens = 0 quando o prefixo não passa de 2048 (sem M8B). */
struct ParticaoPrefillM8B {
    uint32_t tokens = 0;        ///< N efetivo do executor M8B (múltiplo de 2048 mais a cauda grande), 0 sem M8B
    uint32_t subblocos = 0;     ///< K = ceil(tokens / 2048)
    uint32_t linhasUltimo = 0;  ///< linhas do último sub-bloco: 2048 ou a cauda de 65 a 2047
    uint32_t resto = 0;         ///< linhas que ficam fora do M8B, depois dele: 0 ou a cauda de 1 a 64
    uint32_t corte = 0;         ///< linhas antes da guarda do prefixo no meio da chamada; 0 = chamada sem guarda
};

/**
 * Parte uma chamada que guarda o prefixo no meio do último sub-bloco, ou no começo dele.
 * @param linhas tokens da chamada
 * @param corte linhas antes da guarda
 * @return ParticaoPrefillM8B com sub-blocos cheios e um último de 65 a 2048 linhas, que contém a guarda
 * @throws std::invalid_argument guarda a menos de 65 linhas do começo ou do fim, ou antes do último sub-bloco
 * @llmdoc A guarda não corta sub-bloco: densas, normas, atenção e PLE rodam uma vez, e só a recorrência GDN para nela
 *   (linhas_antes_da_guarda_M8B). Nenhum sub-bloco fica com menos de 65 linhas, porque abaixo de 33 a atenção usa outra
 *   divisão em partes: o último curto toma 64 linhas do cheio anterior, que fica com 1984 (inicio_subbloco_M8B).
 */
inline ParticaoPrefillM8B particionar_na_guarda_M8B(uint32_t linhas, uint32_t corte) {
    if (corte <= RESTO_MAXIMO_M8B || linhas <= corte + RESTO_MAXIMO_M8B)
        throw std::invalid_argument("M8B prefix guard too close to an end of the call");
    const uint32_t subblocos = (linhas + LINHAS_SUBBLOCO_M8B - 1) / LINHAS_SUBBLOCO_M8B;
    uint32_t ultimo = linhas - (subblocos - 1) * LINHAS_SUBBLOCO_M8B;
    if (subblocos > 1 && ultimo <= RESTO_MAXIMO_M8B) ultimo += RESTO_MAXIMO_M8B;
    if (corte < linhas - ultimo) throw std::invalid_argument("M8B prefix guard before the last sub-block");
    return {linhas, subblocos, ultimo, 0, corte};
}

/**
 * Parte o prefixo do prefill grande da requisição entre o executor M8B e a cauda pequena.
 * @param prefixo tokens do prefill grande da requisição, de 1 a 32768
 * @return ParticaoPrefillM8B; tokens = 0 quando prefixo <= 2048 (tudo como hoje, um bloco do executor de hoje)
 * @throws std::runtime_error prefixo fora de 1..32768
 * @llmdoc Cauda c = prefixo mod 2048: c = 0 dá K sub-blocos cheios; c de 1 a 64 fica fora (resto = c, rota legada
 *   de bloco pequeno, a mesma que a produção usa para uma cauda dessas); c > 64 vira o último sub-bloco. De 2049 a
 *   2112 tokens a partição dá tokens = 2048, que o executor M8B delega ao executor de hoje.
 */
inline ParticaoPrefillM8B particionar_prefill_M8B(uint32_t prefixo) {
    conferir_quantidade_prefill(prefixo);
    if (prefixo <= LINHAS_SUBBLOCO_M8B) return {};
    const uint32_t cauda = prefixo % LINHAS_SUBBLOCO_M8B;
    if (cauda == 0) return {prefixo, prefixo / LINHAS_SUBBLOCO_M8B, LINHAS_SUBBLOCO_M8B, 0};
    if (cauda <= RESTO_MAXIMO_M8B) {
        const uint32_t tokens = prefixo - cauda;
        return {tokens, tokens / LINHAS_SUBBLOCO_M8B, LINHAS_SUBBLOCO_M8B, cauda};
    }
    return {prefixo, prefixo / LINHAS_SUBBLOCO_M8B + 1, cauda, 0};
}

/**
 * Exige uma partição com M8B de verdade (mais de 2048 tokens) e coerente consigo mesma.
 * @param particao partição devolvida por particionar_prefill_M8B
 * @return void
 * @throws std::invalid_argument tokens até 2048, K, linhas do último sub-bloco ou resto incoerentes
 * @llmdoc tokens = 2048·(K − 1) + linhasUltimo, linhasUltimo em 65..2048 e resto em 0..64.
 */
inline void conferir_particao_M8B(const ParticaoPrefillM8B& particao) {
    if (particao.corte) {
        const auto esperada = particionar_na_guarda_M8B(particao.tokens, particao.corte);
        if (particao.tokens > 32768 || particao.subblocos != esperada.subblocos || particao.resto ||
            particao.linhasUltimo != esperada.linhasUltimo)
            throw std::invalid_argument("M8B partition incoherent around the prefix guard");
        return;
    }
    if (particao.tokens <= LINHAS_SUBBLOCO_M8B || particao.tokens > 32768 || particao.subblocos < 2 ||
        particao.linhasUltimo <= RESTO_MAXIMO_M8B || particao.linhasUltimo > LINHAS_SUBBLOCO_M8B ||
        particao.resto > RESTO_MAXIMO_M8B ||
        uint64_t(particao.subblocos - 1) * LINHAS_SUBBLOCO_M8B + particao.linhasUltimo != particao.tokens)
        throw std::invalid_argument("M8B partition incoherent or without more than 2048 tokens");
}

/**
 * Primeira linha do sub-bloco k em todos os bancos persistentes.
 * @param particao partição conferida
 * @param k índice do sub-bloco, de 0 a K (K dá o total de linhas)
 * @return uint32_t 2048·k; no último, as linhas dele a menos que o total (64 antes de 2048·k quando ele tomou linhas)
 * @throws std::invalid_argument k fora de 0..K
 */
inline uint32_t inicio_subbloco_M8B(const ParticaoPrefillM8B& particao, uint32_t k) {
    if (k > particao.subblocos) throw std::invalid_argument("M8B sub-block outside the partition");
    if (k == particao.subblocos) return particao.tokens;
    return k + 1 == particao.subblocos ? particao.tokens - particao.linhasUltimo : k * LINHAS_SUBBLOCO_M8B;
}

/**
 * Linhas do último sub-bloco antes da guarda do prefixo.
 * @param particao partição conferida
 * @return uint32_t 0 sem guarda ou com ela no começo do sub-bloco; senão, onde a recorrência GDN dele para
 * @throws Não lança.
 * @llmdoc Com a guarda no começo do sub-bloco, os estados já estão nela quando ele começa, e a recorrência não se divide.
 */
inline uint32_t linhas_antes_da_guarda_M8B(const ParticaoPrefillM8B& particao) {
    return particao.corte ? particao.corte - (particao.tokens - particao.linhasUltimo) : 0u;
}

/**
 * Vezes que a recorrência GDN publica o estado numa chamada: uma por sub-bloco e outra na guarda dentro do último.
 * @param particao partição conferida
 * @return uint32_t aplicações de controle_gdn_final na chamada
 * @throws Não lança.
 * @llmdoc O HOST refaz com ela o controle de cada camada nas guardas: o do fim tem uma publicação a menos que o da chamada.
 */
inline uint32_t publicacoes_GDN_M8B(const ParticaoPrefillM8B& particao) {
    return particao.subblocos + (linhas_antes_da_guarda_M8B(particao) ? 1u : 0u);
}

/**
 * Linhas do sub-bloco k.
 * @param particao partição conferida
 * @param k índice do sub-bloco, de 0 a K − 1
 * @return uint32_t linhas entre o começo dele e o do seguinte
 * @throws std::invalid_argument k fora de 0..K − 1
 */
inline uint32_t linhas_subbloco_M8B(const ParticaoPrefillM8B& particao, uint32_t k) {
    if (k >= particao.subblocos) throw std::invalid_argument("M8B sub-block outside the partition");
    return inicio_subbloco_M8B(particao, k + 1) - inicio_subbloco_M8B(particao, k);
}

/** @llmdoc Bancos do plano M8B: persistentes de N linhas, do passo (até 2048 linhas) e as duas partes da área MoE. */
enum class BancoM8B : uint32_t {
    RESIDUO_A, RESIDUO_B, SAIDA_MOE, HC_INJECAO, ENTRADA_MOE, TOKENS, COMPRIMENTOS, ENGRAM_IDS, ENGRAM_SLOTS, ERRO_MOE,
    NORMADO, ENTRADA_DENSA, HC_BAIXO, PROJECAO, ATENCAO,
    TEMP_HC, TEMP_RECORRENCIAS, TEMP_PLE, TEMP_SAIDA,
    MOE_FRENTE, MOE_PARCELAS, TOTAL
};
/** @llmdoc Primeiro banco do passo (os anteriores são os persistentes). */
constexpr uint32_t PRIMEIRO_BANCO_PASSO_M8B = uint32_t(BancoM8B::NORMADO);
/** @llmdoc Primeiro banco da área MoE (os anteriores, a partir de NORMADO, são os do passo). */
constexpr uint32_t PRIMEIRO_BANCO_MOE_M8B = uint32_t(BancoM8B::MOE_FRENTE);

/** @llmdoc Plano M8B admitido: faixas por banco, capacidade de faixas da CSR, total e vidas para a conferência. */
struct PlanoMemoriaM8B {
    ParticaoPrefillM8B particao{};
    std::array<FaixaPrefill, uint32_t(BancoM8B::TOTAL)> bancos{};
    uint32_t capacidadeFaixas = 0;  ///< capacidade_faixas_segmentos(N, 2048)
    uint64_t bytes = 0;             ///< extensão da arena exigida
    std::vector<BancoVivoPrefill> vidas;  ///< um por banco, na ordem de BancoM8B
};

/**
 * Orçamento do MoE de N linhas com a lista de faixas da CSR por segmentos de 2048 tokens.
 * @param tokens N, de 1 a 32768
 * @return moe_grande::Orcamento de orcar(N) com faixas = capacidade_faixas_segmentos(N, 2048) faixas (total ajustado)
 * @throws std::invalid_argument tokens fora do contrato do MoE
 * @llmdoc Única fonte das capacidades da área MoE do plano e do ligar_MoE_segmentos do executor M8B.
 */
inline moe_grande::Orcamento orcar_MoE_M8B(uint32_t tokens) {
    auto o = moe_grande::orcar(tokens);
    const size_t faixas = size_t(moe_grande::capacidade_faixas_segmentos(tokens, LINHAS_SUBBLOCO_M8B)) *
        sizeof(moe_grande::FaixaEspecialista);
    o.total = o.total - o.faixas + faixas;
    o.faixas = faixas;
    return o;
}

/**
 * Bytes da frente da área MoE: do roteador ao intermediário, na ordem das reservas do ligar_MoE.
 * @param o orçamento de orcar_MoE_M8B
 * @return uint64_t soma alinhada a 256 por banco
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc indices, pesos, compartilhado, contagens, prefixos, totais, deslocamentos, tokens, coeficientes, linhas,
 *   faixas, numero_faixas e intermediario; as parcelas começam logo depois.
 */
inline uint64_t bytes_frente_MoE_M8B(const moe_grande::Orcamento& o) {
    return somar_bancos({o.indices, o.pesos, o.compartilhado, o.contagens, o.prefixos, o.totais, o.deslocamentos,
        o.tokens, o.coeficientes, o.linhas, o.faixas, o.numero_faixas, o.intermediario});
}

/**
 * Bytes das parcelas e do trabalho do roteador, a parte da área MoE que vive em todas as fases.
 * @param o orçamento de orcar_MoE_M8B
 * @return uint64_t soma alinhada a 256 por banco
 * @throws std::runtime_error overflow de capacidade
 * @llmdoc O trabalho do roteador fica logo depois das parcelas (cópia FP16 da entrada da porta).
 */
inline uint64_t bytes_parcelas_MoE_M8B(const moe_grande::Orcamento& o) {
    return somar_bancos({o.parcelas, o.trabalho_roteador});
}

/**
 * Monta o plano de arena do executor M8B para uma partição.
 * @param particao partição com mais de 2048 tokens (particionar_prefill_M8B)
 * @param capacidadeTokens contexto físico reservado
 * @param janela janela QSA da configuração do executor
 * @param partes partes da atenção da configuração do executor
 * @param tilesPorParte tiles por parte da configuração do executor
 * @param blocosCabeca grade explícita da cabeça
 * @return PlanoMemoriaM8B com as vidas conferidas
 * @throws std::invalid_argument partição incoerente ou forma inválida nos planejadores dos operadores
 * @throws std::runtime_error overflow, sub-bloco maior que o contexto ou conflito de vidas
 * @llmdoc Persistentes em sequência a partir de 0. Bancos do passo com 2048 linhas (há sempre um sub-bloco cheio) e
 *   temporários pelo máximo por classe entre 2048 e a cauda, cada um com o contrato da última posição possível
 *   (posição = contexto − m), como planejar_memoria_executor; colocados pelo mesmo primeiro encaixe por fases do
 *   plano por fases, em ordem decrescente de bytes, a partir do fim dos persistentes. Área MoE: começa no maior entre
 *   o fim dos persistentes e o fim dos bancos do passo menos a frente (as parcelas ficam depois de todo banco do
 *   passo) e é empurrada para depois de NORMADO e TEMP_HC enquanto a frente os sobrepuser.
 */
inline PlanoMemoriaM8B planejar_memoria_M8B(const ParticaoPrefillM8B& particao, uint32_t capacidadeTokens,
    uint32_t janela, uint32_t partes, uint32_t tilesPorParte, uint32_t blocosCabeca) {
    conferir_particao_M8B(particao);
    using F = FaseMemoriaPrefill;
    const auto fases = [](std::initializer_list<F> lista) {
        uint32_t bits = 0; for (auto fase : lista) bits |= bit_fase(fase); return bits;
    };
    const uint32_t todas = (1u << uint32_t(F::TOTAL)) - 1;
    const auto temporarios = [&](uint32_t m) {
        if (m > capacidadeTokens) throw std::runtime_error("M8B sub-block larger than the reserved context");
        return planejar_temporarios(prefill_recorrencias::montar_contrato_bloco(m, capacidadeTokens - m,
            capacidadeTokens, janela, partes, tilesPorParte), blocosCabeca);
    };
    // Os bancos do passo têm 2048 linhas; os temporários cobrem também os sub-blocos menores da partição.
    const TemporariosPrefill cheio = temporarios(LINHAS_SUBBLOCO_M8B);
    TemporariosPrefill ultimo = cheio;
    for (uint32_t k = 0; k < particao.subblocos; ++k) {
        const uint32_t linhas = linhas_subbloco_M8B(particao, k);
        if (linhas == LINHAS_SUBBLOCO_M8B) continue;
        const TemporariosPrefill parcial = temporarios(linhas);
        ultimo.HC = std::max(ultimo.HC, parcial.HC);
        ultimo.recorrencias = std::max(ultimo.recorrencias, parcial.recorrencias);
        ultimo.PLE = std::max(ultimo.PLE, parcial.PLE);
        ultimo.saida = std::max(ultimo.saida, parcial.saida);
    }
    const uint64_t n = particao.tokens;
    const uint64_t m = LINHAS_SUBBLOCO_M8B;
    const auto o = orcar_MoE_M8B(particao.tokens);
    PlanoMemoriaM8B plano;
    plano.particao = particao;
    plano.capacidadeFaixas = moe_grande::capacidade_faixas_segmentos(particao.tokens, LINHAS_SUBBLOCO_M8B);
    const auto registrar = [&](BancoM8B banco, const char* nome, uint64_t bytes, uint32_t vivos) {
        if (plano.vidas.size() != uint32_t(banco) || !bytes || !vivos)
            throw std::runtime_error(std::string("M8B bank empty or out of order: ") + nome);
        plano.vidas.push_back({nome, bytes, 0, vivos, false});
    };
    registrar(BancoM8B::RESIDUO_A, "RESIDUO_A_N", multiplicar_bytes(n, dimensoes_modelo::HC_LARGURA * 4), todas);
    registrar(BancoM8B::RESIDUO_B, "RESIDUO_B_N", multiplicar_bytes(n, dimensoes_modelo::HC_LARGURA * 4), todas);
    registrar(BancoM8B::SAIDA_MOE, "SAIDA_MOE_N", multiplicar_bytes(n, dimensoes_modelo::OCULTO * 4), todas);
    registrar(BancoM8B::HC_INJECAO, "HC_INJECAO_N", multiplicar_bytes(n, dimensoes_modelo::HC_RAMOS * 4), todas);
    registrar(BancoM8B::ENTRADA_MOE, "ENTRADA_MOE_N", multiplicar_bytes(n, dimensoes_modelo::OCULTO * 2), todas);
    registrar(BancoM8B::TOKENS, "TOKENS_N", multiplicar_bytes(n, 8), todas);
    registrar(BancoM8B::COMPRIMENTOS, "COMPRIMENTOS_N", multiplicar_bytes(n, 4), todas);
    registrar(BancoM8B::ENGRAM_IDS, "ENGRAM_IDS_N", multiplicar_bytes(n, 16 * 8), todas);
    registrar(BancoM8B::ENGRAM_SLOTS, "ENGRAM_SLOTS_N", multiplicar_bytes(n, 16 * 4), todas);
    registrar(BancoM8B::ERRO_MOE, "ERRO_MOE", 4, todas);
    // A segunda faixa da combinação e o HC dela rodam depois do começo da entrada densa: NORMADO, HC_BAIXO e TEMP_HC
    // vivem também em DENSA_ENTRADA.
    registrar(BancoM8B::NORMADO, "NORMADO", multiplicar_bytes(m, dimensoes_modelo::PASSO_NORMADO * 2),
        fases({F::NORMA_ATENCAO, F::MISTURADOR_ATENCAO, F::DENSA_ENTRADA, F::ATUALIZAR_ATENCAO, F::MISTURADOR_MOE, F::COMBINAR_MOE,
               F::NORMA_FINAL, F::MISTURADOR_FINAL}));
    // A segunda metade da entrada GDN lê ENTRADA_DENSA na recorrência.
    registrar(BancoM8B::ENTRADA_DENSA, "ENTRADA_DENSA", multiplicar_bytes(m, dimensoes_modelo::PASSO_ENTRADA_DENSA * 2),
        fases({F::MISTURADOR_ATENCAO, F::DENSA_ENTRADA, F::RECORRENCIA, F::MISTURADOR_FINAL, F::CABECA}));
    registrar(BancoM8B::HC_BAIXO, "HC_BAIXO", multiplicar_bytes(m, dimensoes_modelo::HC_POSTO * 2),
        fases({F::MISTURADOR_ATENCAO, F::DENSA_ENTRADA, F::MISTURADOR_MOE, F::MISTURADOR_FINAL}));
    registrar(BancoM8B::PROJECAO, "PROJECAO", multiplicar_bytes(m, dimensoes_modelo::PROJECAO_ENTRADA_LINHAS * 4),
        fases({F::DENSA_ENTRADA, F::RECORRENCIA}));
    registrar(BancoM8B::ATENCAO, "ATENCAO", multiplicar_bytes(m, dimensoes_modelo::SAIDA_MISTURADOR * 2),
        fases({F::RECORRENCIA, F::DENSA_SAIDA}));
    registrar(BancoM8B::TEMP_HC, "TEMP_HC", std::max(cheio.HC, ultimo.HC),
        fases({F::MISTURADOR_ATENCAO, F::DENSA_ENTRADA, F::MISTURADOR_MOE, F::COMBINAR_MOE, F::MISTURADOR_FINAL}));
    registrar(BancoM8B::TEMP_RECORRENCIAS, "TEMP_RECORRENCIAS", std::max(cheio.recorrencias, ultimo.recorrencias),
        bit_fase(F::RECORRENCIA));
    registrar(BancoM8B::TEMP_PLE, "TEMP_PLE", std::max(cheio.PLE, ultimo.PLE), bit_fase(F::PLE));
    registrar(BancoM8B::TEMP_SAIDA, "TEMP_SAIDA", std::max(cheio.saida, ultimo.saida), bit_fase(F::CABECA));
    registrar(BancoM8B::MOE_FRENTE, "MOE_FRENTE", bytes_frente_MoE_M8B(o), fases({F::MOE, F::COMBINAR_MOE}));
    registrar(BancoM8B::MOE_PARCELAS, "MOE_PARCELAS", bytes_parcelas_MoE_M8B(o), todas);
    uint64_t fimPersistentes = 0;
    for (uint32_t id = 0; id < PRIMEIRO_BANCO_PASSO_M8B; ++id) {
        plano.vidas[id].deslocamento = fimPersistentes;
        fimPersistentes = alinhar_bytes(somar_bytes(fimPersistentes, plano.vidas[id].bytes));
    }
    const auto sobrepoe = [](uint64_t inicio, uint64_t bytes, const BancoVivoPrefill& outro) {
        return inicio < somar_bytes(outro.deslocamento, outro.bytes) && outro.deslocamento < somar_bytes(inicio, bytes);
    };
    std::vector<uint32_t> ordem(PRIMEIRO_BANCO_MOE_M8B - PRIMEIRO_BANCO_PASSO_M8B);
    std::iota(ordem.begin(), ordem.end(), PRIMEIRO_BANCO_PASSO_M8B);
    std::stable_sort(ordem.begin(), ordem.end(), [&](uint32_t a, uint32_t b) {
        return plano.vidas[a].bytes > plano.vidas[b].bytes;
    });
    std::vector<uint32_t> colocados;
    uint64_t fimPasso = fimPersistentes;
    for (auto id : ordem) {
        auto& banco = plano.vidas[id];
        uint64_t inicio = fimPersistentes;
        for (;;) {
            uint64_t proximo = inicio;
            for (auto anterior : colocados) {
                const auto& outro = plano.vidas[anterior];
                if ((banco.fases & outro.fases) && sobrepoe(inicio, banco.bytes, outro))
                    proximo = std::max(proximo, alinhar_bytes(somar_bytes(outro.deslocamento, outro.bytes)));
            }
            if (proximo == inicio) break;
            inicio = proximo;
        }
        banco.deslocamento = inicio;
        colocados.push_back(id);
        fimPasso = std::max(fimPasso, alinhar_bytes(somar_bytes(inicio, banco.bytes)));
    }
    auto& frente = plano.vidas[uint32_t(BancoM8B::MOE_FRENTE)];
    auto& parcelas = plano.vidas[uint32_t(BancoM8B::MOE_PARCELAS)];
    uint64_t inicioMoE = alinhar_bytes(std::max(fimPersistentes, fimPasso > frente.bytes ? fimPasso - frente.bytes : 0));
    for (bool mudou = true; mudou;) {
        mudou = false;
        for (const BancoM8B vivo : {BancoM8B::NORMADO, BancoM8B::TEMP_HC}) {
            const auto& outro = plano.vidas[uint32_t(vivo)];
            if (sobrepoe(inicioMoE, frente.bytes, outro)) {
                inicioMoE = alinhar_bytes(somar_bytes(outro.deslocamento, outro.bytes));
                mudou = true;
            }
        }
    }
    frente.deslocamento = inicioMoE;
    parcelas.deslocamento = alinhar_bytes(somar_bytes(inicioMoE, frente.bytes));
    if (parcelas.deslocamento != somar_bytes(inicioMoE, frente.bytes) || parcelas.deslocamento < fimPasso)
        throw std::runtime_error("M8B plan: MoE terms outside the end of the front or over step banks");
    for (uint32_t id = 0; id < plano.vidas.size(); ++id) {
        const auto& banco = plano.vidas[id];
        plano.bancos[id] = {banco.deslocamento, banco.bytes};
        plano.bytes = std::max(plano.bytes, alinhar_bytes(somar_bytes(banco.deslocamento, banco.bytes)));
    }
    PlanoMemoriaPorFases conferencia;
    conferencia.comum.tokens = particao.tokens;
    conferencia.comum.bytes = plano.bytes;
    conferencia.vidas = plano.vidas;
    conferir_vidas_prefill(conferencia);
    return plano;
}

/**
 * Admite a arena física já reservada para o plano M8B.
 * @param plano plano de planejar_memoria_M8B
 * @param endereco endereço real da arena, sem desreferenciar
 * @param capacidade bytes efetivamente reservados
 * @return void
 * @throws std::runtime_error arena nula, desalinhada ou curta, ou vidas inválidas
 * @llmdoc Mesmas recusas de conferir_arena_por_fases, sobre as vidas do plano M8B.
 */
inline void conferir_arena_M8B(const PlanoMemoriaM8B& plano, uint64_t endereco, uint64_t capacidade) {
    if (!endereco || endereco % 256 || capacidade < plano.bytes || plano.vidas.size() != uint32_t(BancoM8B::TOTAL))
        throw std::runtime_error("M8B arena missing, misaligned or short");
    (void)somar_bytes(endereco, plano.bytes);
    PlanoMemoriaPorFases conferencia;
    conferencia.comum.tokens = plano.particao.tokens;
    conferencia.comum.bytes = plano.bytes;
    conferencia.vidas = plano.vidas;
    conferir_vidas_prefill(conferencia);
}

/**
 * Resolve o endereço de um banco do plano M8B depois da admissão da arena.
 * @param plano plano admitido
 * @param endereco endereço da arena
 * @param banco banco desejado
 * @return uint64_t endereço numérico, sem leitura de memória
 * @throws std::runtime_error banco inválido ou overflow de endereço
 * @llmdoc Igual a endereco_banco do plano comum.
 */
inline uint64_t endereco_M8B(const PlanoMemoriaM8B& plano, uint64_t endereco, BancoM8B banco) {
    const auto indice = uint32_t(banco);
    if (indice >= plano.bancos.size()) throw std::runtime_error("invalid M8B bank");
    return somar_bytes(endereco, plano.bancos[indice].deslocamento);
}

/**
 * Maior plano M8B para os prefixos de 2049 a maximo, para a reserva da arena do host.
 * @param maximo maior prefixo do prefill grande aceito pelo host
 * @param contexto capacidade física do cache
 * @param blocosCabeca grade explícita da cabeça
 * @return uint64_t bytes do maior plano, ou 0 quando maximo <= 2048 (sem M8B)
 * @throws std::runtime_error maximo fora de 1..32768, maior que o contexto, ou overflow
 * @llmdoc Enumera todas as partições (sem supor monotonicidade do encaixe) e memoiza a conta por receita na mesma
 *   thread, como bytes_arena_prefill_grande. Usa a configuração de configurar_bloco_prefill_grande para M > 32
 *   (janela JANELA_QSA_PRODUCAO, 16 tiles por parte, ceil(129/16) partes), a mesma do executor para N e para cada
 *   sub-bloco; se a configuração do executor pedir mais, conferir_arena_M8B recusa a arena curta.
 *   A reserva do host é o maior entre este valor e bytes_arena_prefill_grande(min(maximo, 2048), ...).
 */
inline uint64_t bytes_arena_prefill_M8B(uint32_t maximo, uint32_t contexto, uint32_t blocosCabeca) {
    conferir_quantidade_prefill(maximo);
    if (maximo > contexto) throw std::runtime_error("M8B prefill larger than the reserved context");
    if (maximo <= LINHAS_SUBBLOCO_M8B) return 0;
    struct ContaAnterior { uint32_t maximo, contexto, grade; uint64_t bytes; bool pronta; };
    static thread_local ContaAnterior anterior{};
    if (anterior.pronta && anterior.maximo == maximo && anterior.contexto == contexto && anterior.grade == blocosCabeca)
        return anterior.bytes;
    constexpr uint32_t TILES = 16;
    constexpr uint32_t PARTES = (129 + TILES - 1) / TILES;
    uint64_t maior = 0;
    uint32_t tokensAnterior = 0;
    // Chamadas com a guarda no meio: ela cai no último múltiplo de 16 que deixa 65 linhas ou mais depois dela.
    for (uint32_t linhas = 2 * RESTO_MAXIMO_M8B + 17; linhas <= maximo; ++linhas) {
        const auto plano = planejar_memoria_M8B(particionar_na_guarda_M8B(linhas, (linhas - RESTO_MAXIMO_M8B - 1) / 16 * 16),
            contexto, prefill_recorrencias::JANELA_QSA_PRODUCAO, PARTES, TILES, blocosCabeca);
        maior = std::max(maior, plano.bytes);
    }
    for (uint32_t prefixo = LINHAS_SUBBLOCO_M8B + 1; prefixo <= maximo; ++prefixo) {
        const auto particao = particionar_prefill_M8B(prefixo);
        if (particao.tokens <= LINHAS_SUBBLOCO_M8B || particao.tokens == tokensAnterior) continue;
        tokensAnterior = particao.tokens;
        const auto plano = planejar_memoria_M8B(particao, contexto, prefill_recorrencias::JANELA_QSA_PRODUCAO, PARTES,
            TILES, blocosCabeca);
        maior = std::max(maior, plano.bytes);
    }
    anterior = {maximo, contexto, blocosCabeca, maior, true};
    return maior;
}

}  // namespace megakernel::prefill_grande
