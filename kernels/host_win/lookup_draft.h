/**
 * Prompt Lookup Drafting (N-gram / sufixo no histórico da requisição) em CPU (<0,05 ms) para especulação δ = 0.
 *
 * Responsabilidades:
 * - manter a busca reversa do sufixo mais recente (N de max_ngram até min_ngram) no histórico de tokens da vaga;
 * - extrair até k_desejado tokens candidatos (até 7 para Adaptive-K M = 8 ou 3 para M = 4) sem alterar o alvo;
 * - validar estritamente todos os IDs extraídos contra o vocabulário antes de devolvê-los ao laço MTP.
 *
 * @package megakernel.host_win
 * @llmdoc Puramente determinístico e em CPU pura (sem GPU, sem estado global). Como o verify do modelo alvo sempre
 *   valida todas as propostas contra o argmax exato do alvo (CORPO64), as propostas do lookup nunca alteram os bits
 *   dos tokens gerados (100% δ = 0).
 */
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace megakernel::host_win {

/** Quantidade máxima de propostas devolvidas pelo Prompt Lookup (M = 8 -> âncora + 7 propostas). */
inline constexpr int32_t LOOKUP_MAX_PROPOSTAS = 7;

/** Resultado de uma busca de Prompt Lookup N-gram sobre o histórico da requisição. */
struct ResultadoLookupDraft {
    bool encontrou = false;                                  ///< verdadeiro quando achou casamento >= min_ngram
    int32_t tamanho_ngram = 0;                               ///< comprimento N do casamento encontrado
    int32_t posicao_match = -1;                              ///< índice no histórico onde termina o N-gram casado
    int32_t quantidade = 0;                                  ///< quantidade de propostas válidas (0..7)
    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> propostas{};   ///< tokens propostos em ordem
};

/**
 * Busca reversa do casamento de sufixo mais longo e mais recente no histórico de tokens (prompt + gerados).
 *
 * @param historico tokens comprometidos [0, L), anteriores à âncora atual
 * @param ancora token âncora na posição L
 * @param k_desejado quantidade de propostas desejadas (1..7)
 * @param min_ngram tamanho mínimo do N-gram para aceitar o casamento (recomendado >= 4 ou 5)
 * @param max_ngram tamanho máximo do N-gram verificado (ex.: 6 ou 8)
 * @param vocab tamanho do vocabulário para validação estrita dos IDs
 * @return ResultadoLookupDraft propostas extraídas ou encontrou=false quando sem casamento suficiente
 * @llmdoc Varre de trás para frente em passagem única (compara primeiro o último token contra `ancora`, tocando o
 *   restante do sufixo só nas ocorrências da âncora -> <0,02 ms para L = 8192). Prefere o maior N-gram dentro de
 *   [min_ngram, max_ngram] e, em empate, o casamento mais recente; para imediatamente ao achar um casamento de
 *   tamanho max_ngram. Aceita sobreposição periódica (padrões repetitivos) lendo o próprio prefixo proposto.
 */
inline ResultadoLookupDraft buscar_lookup_ngram(const std::vector<int32_t>& historico,
                                                int32_t ancora,
                                                int32_t k_desejado,
                                                int32_t min_ngram,
                                                int32_t max_ngram,
                                                int64_t vocab) {
    ResultadoLookupDraft r{};
    if (k_desejado < 1 || k_desejado > LOOKUP_MAX_PROPOSTAS || vocab <= 0) return r;
    if (min_ngram < 2) min_ngram = 2;
    if (max_ngram < min_ngram) max_ngram = min_ngram;
    const int64_t L = int64_t(historico.size());
    // A sequência completa até a âncora tem comprimento L + 1: historico[0..L-1] seguido de ancora em L.
    if (L < int64_t(min_ngram)) return r;

    auto token_seq = [&](int64_t idx) -> int32_t {
        return (idx == L) ? ancora : historico[size_t(idx)];
    };

    int32_t melhor_n = 0;
    int64_t melhor_pos = -1;

    // Limita a janela de busca aos últimos 16384 tokens para manter tempo < 0,03 ms mesmo em contexto 65k/262k.
    const int64_t ini_busca = std::max<int64_t>(int64_t(min_ngram - 1), L - 16384);
    for (int64_t i = L - 1; i >= ini_busca; --i) {
        if (historico[size_t(i)] != ancora) continue;
        // Já casou o último token (d = 0); verifica d = 1 .. max_ngram - 1.
        int32_t n = 1;
        const int32_t limite_d = int32_t(std::min<int64_t>(int64_t(max_ngram), i + 1));
        while (n < limite_d && historico[size_t(i - n)] == token_seq(L - n)) {
            ++n;
        }
        if (n >= min_ngram && n > melhor_n) {
            melhor_n = n;
            melhor_pos = i;
            if (melhor_n >= max_ngram) break;  // mais recente com o maior N possível
        }
    }

    if (melhor_pos < 0 || melhor_n < min_ngram) return r;

    auto token_estendido = [&](int64_t pos_base, int32_t j, const std::array<int32_t, LOOKUP_MAX_PROPOSTAS>& prop) -> int32_t {
        const int64_t idx = pos_base + 1 + j;
        if (idx < L) return historico[size_t(idx)];
        if (idx == L) return ancora;
        const int64_t d = idx - L - 1;
        if (d >= 0 && d < LOOKUP_MAX_PROPOSTAS) return prop[size_t(d)];
        return -1;
    };

    // Extrai k_desejado continuações a partir de melhor_pos + 1 (suportando padrões periódicos se cruzar L).
    std::array<int32_t, LOOKUP_MAX_PROPOSTAS> c1{};
    for (int32_t j = 0; j < k_desejado; ++j) {
        const int32_t tk = token_estendido(melhor_pos, j, c1);
        if (tk < 0 || int64_t(tk) >= vocab) return ResultadoLookupDraft{};
        c1[size_t(j)] = tk;
    }

    // Procura ocorrência anterior (pos2) do mesmo sufixo (>= min_ngram) para detectar campos variáveis/contadores
    // (ex.: "id": 19 -> 20 -> 21) antes de desperdiçar um passo de verify colidindo no valor antigo.
    int64_t pos2 = -1;
    const int64_t ini_pos2 = std::max<int64_t>(int64_t(min_ngram - 1), melhor_pos - 4096);
    for (int64_t i = melhor_pos - 1; i >= ini_pos2; --i) {
        if (historico[size_t(i)] != ancora) continue;
        int32_t n = 1;
        while (n < min_ngram && historico[size_t(i - n)] == token_seq(L - n)) {
            ++n;
        }
        if (n >= min_ngram) {
            pos2 = i;
            break;
        }
    }

    if (pos2 >= 0) {
        auto ler_hist = [&](int64_t pos_base, int32_t j) -> int32_t {
            const int64_t idx = pos_base + 1 + j;
            if (idx >= 0 && idx < L) return historico[size_t(idx)];
            if (idx == L) return ancora;
            return -2;
        };
        const int32_t min_util = (k_desejado >= 7) ? 4 : 2;
        int32_t j = 0;
        while (j < k_desejado) {
            const int32_t t1 = c1[size_t(j)];
            const int32_t t2 = ler_hist(pos2, j);
            if (t2 < 0) break;
            if (t1 == t2) {
                ++j;
                continue;
            }
            const int64_t d0 = int64_t(t1) - int64_t(t2);
            const int32_t a1_1 = (j + 1 < k_desejado) ? c1[size_t(j + 1)] : ler_hist(melhor_pos, j + 1);
            const int32_t a2_1 = ler_hist(pos2, j + 1);
            const int32_t a1_2 = (j + 2 < k_desejado) ? c1[size_t(j + 2)] : ler_hist(melhor_pos, j + 2);
            const int32_t a2_2 = ler_hist(pos2, j + 2);
            // Caso 1: contador linear de 1 token (ex.: '0'->'1'->'2') ancorado por >= 2 tokens idênticos do molde.
            if ((d0 == 1 || d0 == -1) && a1_1 >= 0 && a1_1 == a2_1 && a1_2 >= 0 && a1_2 == a2_2) {
                const int64_t extrap = int64_t(t1) + d0;
                if (extrap >= 0 && extrap < vocab) {
                    c1[size_t(j)] = int32_t(extrap);
                    j += 3;
                    continue;
                }
            }
            // Caso 2: pós-vai-um decimal de 2 dígitos (ex.: "19" -> "20" -> "21": d0 == +1 e d1 == -9) ancorado.
            const int32_t a1_3 = (j + 3 < k_desejado) ? c1[size_t(j + 3)] : ler_hist(melhor_pos, j + 3);
            const int32_t a2_3 = ler_hist(pos2, j + 3);
            if (j + 1 < k_desejado && d0 == 1 && a1_1 >= 0 && a2_1 >= 0 &&
                (int64_t(a1_1) - int64_t(a2_1)) == -9 && a1_2 >= 0 && a1_2 == a2_2 && a1_3 >= 0 && a1_3 == a2_3) {
                const int64_t extrap1 = int64_t(a1_1) + 1;
                if (extrap1 >= 0 && extrap1 < vocab) {
                    c1[size_t(j + 1)] = int32_t(extrap1);
                    j += 4;
                    continue;
                }
            }
            // Divergência não extrapolável: se ocorre antes de min_util tokens úteis, cede a vez ao MTP neural.
            if (j < min_util) return ResultadoLookupDraft{};
            break;
        }
    }

    r.encontrou = true;
    r.tamanho_ngram = melhor_n;
    r.posicao_match = int32_t(melhor_pos);
    r.quantidade = k_desejado;
    r.propostas = c1;
    return r;
}

}  // namespace megakernel::host_win
