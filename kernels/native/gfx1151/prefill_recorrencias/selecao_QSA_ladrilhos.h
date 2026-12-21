/**
 * Seleção top-512 do indexador QSA do prefill acima de LIMIAR_LADRILHOS_SELECAO_QSA grupos, com as chaves em ladrilhos.
 *
 * Responsabilidades:
 * - pontuar os grupos de um ladrilho de GRUPOS_LADRILHO_SELECAO grupos de uma linha no próprio CTA (os mesmos escores
 *   F32 de f3_qsahc::calcular_escore_grupo) e guardar as chaves na LDS;
 * - escolher no ladrilho os 512 melhores pela ordem da seleção da primitiva (chave decrescente, desempate pelo menor
 *   grupo) e gravá-los como candidatos (chave e grupo) na área da própria linha no banco de escores;
 * - fundir os candidatos dos ladrilhos de cada linha com o mesmo radix e publicar os ids em ordem de posição, mais a
 *   cauda causal e a contagem, como f3_qsahc::selecionar_QSA_linha;
 * - linha com até GRUPOS_LADRILHO_SELECAO grupos (um ladrilho só) sai pronta do primeiro kernel; linha com até 512
 *   grupos publica todos os tokens.
 *
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc Regra exata da primitiva (f3_qsahc::selecionar_QSA_linha): com mais de 512 grupos completos, o conjunto
 *   escolhido são os 512 primeiros grupos na ordem total "chave_escore decrescente, índice crescente" (o radix acha a
 *   chave do 512º e toma os iguais de menor índice), publicados em ordem crescente de grupo, cada um como 4 tokens, e
 *   depois a cauda de tamanho − 4·grupos tokens; contagem = 4·512 + cauda. Por que os ladrilhos dão o mesmo conjunto:
 *   todo grupo do conjunto tem menos de 512 grupos da linha à frente dele nessa ordem, logo menos de 512 do seu
 *   ladrilho, e por isso está entre os 512 primeiros do ladrilho; o conjunto é então os 512 primeiros da união dos
 *   candidatos. Os candidatos ficam em ordem crescente de grupo (ladrilhos em ordem, e dentro de cada um a publicação
 *   em ordem de posição), então o desempate por posição do radix da fusão é o desempate pelo menor grupo, e a
 *   publicação em ordem de posição é a ordem crescente de grupo. Os escores por grupo usam a mesma função da rota
 *   separada (qsa_indexador_escores), e a chave sai dos bits do mesmo F32. Só inteiros depois disso: os ids e a
 *   contagem não dependem do tamanho do ladrilho nem do CTA.
 *   Área dos candidatos: na linha m, o ladrilho l usa as palavras [1024·l, 1024·l + 1024) do banco de escores da
 *   linha (512 chaves e depois 512 grupos). Com l ≥ 2 ladrilhos na linha, 1024·l ≤ grupos(m) ≤ grupos_max sempre
 *   que GRUPOS_LADRILHO_SELECAO ≥ 2048, então os candidatos ficam dentro da linha. A rota não lê escores gravados
 *   por outro kernel: o banco de escores serve só de área de troca entre os dois lançamentos.
 *   O ladrilho tem GRUPOS_LADRILHO_SELECAO = 8192 grupos, e o executar_qsa_bloco usa esta rota acima de
 *   LIMIAR_LADRILHOS_SELECAO_QSA grupos; até ORCAMENTO_GRUPOS_QSA grupos a linha publica todos os tokens sem pontuar.
 *   A pontuação dos ladrilhos lê o IQ em float4 (candidata K1b), mantendo ids e contagem.
 */
#pragma once
#include "../dimensoes_modelo.h"
#include "../f3_qsahc/qsahc_device.h"
#include <cstdint>

namespace megakernel::prefill_recorrencias {

/** @llmdoc Orçamento de grupos do indexador derivado de dimensoes_modelo::* (2048 / 4 = 512 em Qwen3.8 e Qwen4). */
constexpr uint32_t ORCAMENTO_GRUPOS_QSA =
    dimensoes_modelo::INDEXADOR_ORCAMENTO / dimensoes_modelo::INDEXADOR_COMPRESSAO;
static_assert(ORCAMENTO_GRUPOS_QSA == uint32_t(f3_qsahc::GRUPOS_ORCAMENTO),
              "ORCAMENTO_GRUPOS_QSA must match f3_qsahc::GRUPOS_ORCAMENTO");

/**
 * @llmdoc Limiar de grupos acima do qual a seleção QSA aciona a rota em ladrilhos (0 B de escores na VRAM).
 *   Candidata K1a-2048 da Onda 2: 2048 grupos, que devolve à rota fundida aos pares os tetos de 513 até 2048 grupos
 *   (mesmos ids e contagem). O valor da release era ORCAMENTO_GRUPOS_QSA (512); o legado, 12288.
 */
constexpr uint32_t LIMIAR_LADRILHOS_SELECAO_QSA = 2048u;
static_assert(LIMIAR_LADRILHOS_SELECAO_QSA >= ORCAMENTO_GRUPOS_QSA,
              "LIMIAR_LADRILHOS_SELECAO_QSA must be >= ORCAMENTO_GRUPOS_QSA");
/** @llmdoc Grupos por ladrilho: chaves de 32 KiB na LDS. */
constexpr int GRUPOS_LADRILHO_SELECAO = 8192;

/** @llmdoc Rota efetiva de seleção do indexador QSA para uma contagem de grupos da janela. */
enum class RotaSelecaoQSA : uint32_t {
    ATALHO_DIRETO = 0,
    LADRILHO_UNICO = 1,
    MULTI_LADRILHOS = 2,
    FUNDIDA = 3,
    SEPARADA = 4,
};

/**
 * Decide a rota de seleção do indexador QSA para um teto de grupos (sem pontuação <= 512 e ladrilhos > limiar).
 * @param grupos teto de grupos completos da janela (contrato.grupos)
 * @param fundir verdadeiro quando a cadeia QSA está no caminho fundido sem observação
 * @param gruposMaxFundida teto de grupos do caminho fundido (GRUPOS_MAXIMOS_PONTUACAO_FUNDIDA)
 * @param atalho512 até ORCAMENTO_GRUPOS_QSA grupos, atalho direto (verdadeiro) ou rota separada
 * @param limiarLadrilhos teto de grupos acima do qual a seleção vai aos ladrilhos
 * @param forcada ladrilhos acima do orçamento e atalho até ele, qualquer que seja o limiar
 * @return RotaSelecaoQSA rota determinística escolhida para o despacho
 * @throws Não lança.
 * @llmdoc Com os valores de produção (atalho512 verdadeiro, forcada falso e o limiar LIMIAR_LADRILHOS_SELECAO_QSA de
 *   2048 grupos da candidata K1a-2048): <=512 vai para ATALHO_DIRETO (0 pontuação, 0 B de escores na VRAM),
 *   513..2048 vai para a rota fundida aos pares (ou SEPARADA fora dela), 2049..8192 vai para LADRILHO_UNICO
 *   (1 kernel, 0 B na VRAM) e >8192 vai para MULTI_LADRILHOS (2 kernels). Os três últimos parâmetros ficam com os
 *   valores de produção, que nenhum chamador muda, para o código gerado sair igual ao da integração.
 */
constexpr RotaSelecaoQSA escolher_rota_selecao_QSA(
    uint32_t grupos,
    bool fundir,
    uint32_t gruposMaxFundida,
    bool atalho512 = true,
    uint32_t limiarLadrilhos = LIMIAR_LADRILHOS_SELECAO_QSA,
    bool forcada = false) {
    const uint32_t limiarEfetivo = forcada ? ORCAMENTO_GRUPOS_QSA : limiarLadrilhos;
    if (grupos <= ORCAMENTO_GRUPOS_QSA) {
        return (atalho512 || forcada) ? RotaSelecaoQSA::ATALHO_DIRETO : RotaSelecaoQSA::SEPARADA;
    }
    if (grupos > limiarEfetivo) {
        return grupos <= uint32_t(GRUPOS_LADRILHO_SELECAO) ? RotaSelecaoQSA::LADRILHO_UNICO
                                                           : RotaSelecaoQSA::MULTI_LADRILHOS;
    }
    if (fundir && grupos <= gruposMaxFundida) return RotaSelecaoQSA::FUNDIDA;
    return RotaSelecaoQSA::SEPARADA;
}

/** @llmdoc Ladrilhos por linha aceitos pela fusão (32 × 8192 = 262144 grupos, o contexto de 1048576 tokens = 1M). */
constexpr int LADRILHOS_SELECAO_MAX = 32;
/** @llmdoc Candidatos que cada ladrilho entrega à fusão: o orçamento de 512 grupos. */
constexpr int CANDIDATOS_LADRILHO = f3_qsahc::GRUPOS_ORCAMENTO;
/** @llmdoc Palavras da área de um ladrilho no banco de escores: 512 chaves e 512 grupos. */
constexpr int PALAVRAS_CANDIDATOS_LADRILHO = 2 * CANDIDATOS_LADRILHO;
/** @llmdoc Candidatos máximos de uma linha na fusão: 16384 (lidos diretamente de area_candidatos_QSA no GL2, sem LDS de chaves). */
constexpr int CANDIDATOS_FUSAO_MAX = LADRILHOS_SELECAO_MAX * CANDIDATOS_LADRILHO;
/** @llmdoc Ondas dos dois CTAs da rota (1024 threads, como o qsa_selecionar). */
constexpr int ONDAS_SELECAO_LADRILHOS = 32;

static_assert(GRUPOS_LADRILHO_SELECAO >= 2 * PALAVRAS_CANDIDATOS_LADRILHO,
              "with 2 or more tiles in the row, the candidate areas fit in the row's own scores");
static_assert(GRUPOS_LADRILHO_SELECAO % 32 == 0, "tile multiple of one wave");
static_assert(CANDIDATOS_FUSAO_MAX >= 2 * CANDIDATOS_LADRILHO, "the fusion receives at least two tiles");
static_assert(LADRILHOS_SELECAO_MAX * GRUPOS_LADRILHO_SELECAO >= f3_qsahc::GRUPOS_CONTEXTO_MAX,
              "tile fusion ceiling must cover the entire GRUPOS_CONTEXTO_MAX");

/**
 * Acha a chave do k-ésimo maior e quantos iguais a ela entram, pelo radix de quatro passadas de 8 bits,
 * lendo cada chave pelo chamável `ler_chave(i)`.
 * @tparam ONDAS ondas do CTA (blockDim.x = 32·ONDAS, de 8 a 32)
 * @tparam LerChave chamável `uint32_t(int i)` que devolve a chave da posição `i` (LDS ou GL2)
 * @param ler_chave leitor de chave por índice `0..n-1`
 * @param n chaves válidas (n ≥ k)
 * @param k quantos escolher
 * @param area trabalho do radix na LDS
 * @param limiar saída: chave do k-ésimo maior
 * @param iguais_tomar saída: quantos iguais ao limiar entram (os de menor posição)
 * @return void
 * @throws Não lança; o chamador garante n ≥ k e a barreira uniforme no CTA.
 * @llmdoc Mesmas contas inteiras do radix de f3_qsahc::selecionar_QSA_linha. Aceitar um leitor genérico permite
 *   que `pontuar_selecionar_ladrilho_QSA_prefill` leia da LDS (`chaves[i]`) e que `fundir_ladrilhos_QSA_prefill`
 *   leia até 32 ladrilhos (16384 candidatos = 1M tokens) diretamente de `area_candidatos_QSA` no GL2 usando apenas
 *   1,17 KiB de LDS (`TrabalhoSelecaoQSA`) em vez de estourar o limite de 64 KiB de LDS da RDNA 3.5.
 */
template <int ONDAS, class LerChave>
__device__ __forceinline__ void limiar_radix_QSA_fn(LerChave ler_chave, int n, int k, f3_qsahc::TrabalhoSelecaoQSA& area,
                                                    uint32_t& limiar, int& iguais_tomar) {
    static_assert(ONDAS >= 8 && ONDAS <= 32, "the 256-bucket histogram is zeroed by 256 CTA threads");
    auto& [hist, trabalho, prefixo_s, mascara_s, restante_s] = area;
    const int t = threadIdx.x;
    if (t == 0) { prefixo_s = 0; mascara_s = 0; restante_s = k; }
    __syncthreads();
    for (int desloc = 24; desloc >= 0; desloc -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        const uint32_t prefixo = prefixo_s, mascara = mascara_s;
        for (int i = t; i < n; i += blockDim.x) {
            const uint32_t c = ler_chave(i);
            if ((c & mascara) == prefixo) atomicAdd(&hist[(c >> desloc) & 255], 1);
        }
        __syncthreads();
        if (t < 32) {
            int s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += hist[255 - 8 * t - j];
            const int inc = f3_qsahc::prefixo_wave32(s);
            const int exc = inc - s;
            const int alvo = restante_s;
            if (exc < alvo && alvo <= inc) {
                int acum = exc;
                for (int j = 0; j < 8; ++j) {
                    const int b = 255 - 8 * t - j;
                    if (acum + hist[b] >= alvo) {
                        prefixo_s = prefixo | (uint32_t(b) << desloc);
                        mascara_s = mascara | (255u << desloc);
                        restante_s = alvo - acum;
                        break;
                    }
                    acum += hist[b];
                }
            }
        }
        __syncthreads();
    }
    limiar = prefixo_s;
    iguais_tomar = restante_s;
}

/**
 * Sobrecarga de `limiar_radix_QSA_fn` para vetor contíguo de chaves na LDS.
 * @tparam ONDAS ondas do CTA (blockDim.x = 32·ONDAS, de 8 a 32)
 * @param chaves chaves na LDS
 * @param n chaves válidas (n ≥ k)
 * @param k quantos escolher
 * @param area trabalho do radix na LDS
 * @param limiar saída: chave do k-ésimo maior
 * @param iguais_tomar saída: quantos iguais ao limiar entram (os de menor posição)
 * @return void
 * @throws Não lança.
 */
template <int ONDAS>
__device__ __forceinline__ void limiar_radix_QSA(const uint32_t* chaves, int n, int k, f3_qsahc::TrabalhoSelecaoQSA& area,
                                                 uint32_t& limiar, int& iguais_tomar) {
    limiar_radix_QSA_fn<ONDAS>([chaves](int i) { return chaves[i]; }, n, k, area, limiar, iguais_tomar);
}

/**
 * Publica, em ordem de posição, as chaves acima do limiar e os primeiros iguais, lendo via `ler_chave(i)`.
 * @tparam ONDAS ondas do CTA (blockDim.x = 32·ONDAS)
 * @tparam LerChave chamável `uint32_t(int i)` que devolve a chave da posição `i`
 * @tparam Publicar função de device chamada como publicar(destino, posicao) para cada escolhido
 * @param ler_chave leitor de chave por índice `0..n-1`
 * @param n chaves válidas
 * @param limiar chave do k-ésimo maior (limiar_radix_QSA_fn)
 * @param iguais_tomar iguais ao limiar que entram (limiar_radix_QSA_fn)
 * @param area trabalho do radix na LDS (só o vetor trabalho é usado)
 * @param publicar recebe o índice de destino (0 .. escolhidos − 1, crescente com a posição) e a posição da chave
 * @return int escolhidos (o mesmo valor em todas as threads)
 * @throws Não lança.
 * @llmdoc As mesmas contas de f3_qsahc::selecionar_QSA_linha: cada thread anda um trecho contíguo de ⌈n/blockDim⌉
 *   posições, o prefixo dos iguais na ordem das posições decide quais iguais entram, e o prefixo dos marcados dá o
 *   destino de cada escolhido.
 */
template <int ONDAS, class LerChave, class Publicar>
__device__ __forceinline__ int publicar_escolhidos_QSA_fn(LerChave ler_chave, int n, uint32_t limiar, int iguais_tomar,
                                                          f3_qsahc::TrabalhoSelecaoQSA& area, Publicar publicar) {
    const int t = threadIdx.x;
    const int por_thread = (n + int(blockDim.x) - 1) / int(blockDim.x);
    const int ini = min(n, t * por_thread), fim = min(n, ini + por_thread);
    int iguais = 0;
    for (int i = ini; i < fim; ++i) iguais += ler_chave(i) == limiar;
    int total;
    const int rank_inicial = f3_qsahc::prefixo_bloco<ONDAS>(iguais, area.trabalho, total);
    int rank_igual = rank_inicial;
    int marcados = 0;
    for (int i = ini; i < fim; ++i) {
        const uint32_t c = ler_chave(i);
        marcados += c > limiar || (c == limiar && rank_igual++ < iguais_tomar);
    }
    int escolhidos;
    int destino = f3_qsahc::prefixo_bloco<ONDAS>(marcados, area.trabalho, escolhidos);
    rank_igual = rank_inicial;
    for (int i = ini; i < fim; ++i) {
        const uint32_t c = ler_chave(i);
        if (c > limiar || (c == limiar && rank_igual++ < iguais_tomar)) {
            publicar(destino, i);
            ++destino;
        }
    }
    return escolhidos;
}

/**
 * Sobrecarga de `publicar_escolhidos_QSA_fn` para vetor contíguo de chaves na LDS.
 * @tparam ONDAS ondas do CTA (blockDim.x = 32·ONDAS)
 * @tparam Publicar função de device chamada como publicar(destino, posicao) para cada escolhido
 * @param chaves chaves na LDS
 * @param n chaves válidas
 * @param limiar chave do k-ésimo maior (limiar_radix_QSA)
 * @param iguais_tomar iguais ao limiar que entram (limiar_radix_QSA)
 * @param area trabalho do radix na LDS (só o vetor trabalho é usado)
 * @param publicar recebe o índice de destino e a posição da chave
 * @return int escolhidos (o mesmo valor em todas as threads)
 * @throws Não lança.
 */
template <int ONDAS, class Publicar>
__device__ __forceinline__ int publicar_escolhidos_QSA(const uint32_t* chaves, int n, uint32_t limiar, int iguais_tomar,
                                                       f3_qsahc::TrabalhoSelecaoQSA& area, Publicar publicar) {
    return publicar_escolhidos_QSA_fn<ONDAS>([chaves](int i) { return chaves[i]; }, n, limiar, iguais_tomar, area,
                                             publicar);
}

/**
 * Área dos candidatos de um ladrilho na linha, dentro do banco de escores.
 * @param p parâmetros do indexador (escores e grupos_max)
 * @param linha linha da janela
 * @param ladrilho índice do ladrilho na linha
 * @return uint32_t* 512 chaves seguidas de 512 grupos
 * @throws Não lança; o executor confere que as áreas cabem na linha (conferir_ligacao_qsa).
 */
__device__ __forceinline__ uint32_t* area_candidatos_QSA(const f3_qsahc::ParamIndexador& p, int linha, int ladrilho) {
    return reinterpret_cast<uint32_t*>(p.escores + size_t(linha) * p.grupos_max) +
        size_t(ladrilho) * PALAVRAS_CANDIDATOS_LADRILHO;
}

/**
 * Pontua um ladrilho de grupos de uma linha e escolhe os seus 512 candidatos (ou a seleção final da linha).
 * @param p vista da janela com IQ, cache comprimido, comprimentos, escores (área de troca), IDs e contagens
 * @return void
 * @throws Não lança; o executor admite a grade e as áreas antes do lançamento.
 * @llmdoc Grade (⌈grupos_max/GRUPOS_LADRILHO_SELECAO⌉, linhas) × 1024; o CTA (l, m) cobre os grupos
 *   [l·L, min(l·L + L, grupos(m))) da linha m. Linha com até 512 grupos: o CTA l = 0 publica todos os tokens e a
 *   contagem, como a primitiva. Linha com um ladrilho só (grupos(m) ≤ L): o CTA l = 0 faz a seleção inteira e
 *   publica os ids, a cauda e a contagem; a fusão pula a linha. Linha com dois ou mais ladrilhos: cada CTA grava na
 *   sua área os 512 primeiros do ladrilho pela ordem da primitiva, em ordem crescente de grupo, ou todos os grupos
 *   quando o ladrilho (o último da linha) tem 512 ou menos. Todo desvio antes de uma barreira é uniforme no CTA.
 *   Candidata K1b: o IQ da LDS é declarado com aligned(16) e a pontuação usa
 *   f3_qsahc::calcular_escore_grupo_IQ_alinhado, as mesmas FMA na mesma ordem de calcular_escore_grupo (só a leitura
 *   do IQ vira ds_load_b128), então chaves, ids e contagem saem iguais (δ = 0).
 */
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_LADRILHOS, 1) void pontuar_selecionar_ladrilho_QSA_prefill(
    const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    __shared__ uint32_t chaves[GRUPOS_LADRILHO_SELECAO];
    __shared__ __attribute__((aligned(16))) float iq[CAB_IDX * DIM_IDX];
    __shared__ TrabalhoSelecaoQSA area;
    const int ladrilho = int(blockIdx.x), m = int(blockIdx.y), t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1;
    const int grupos = tamanho / COMPRESSAO, cauda = tamanho - grupos * COMPRESSAO;
    int* ids = p.ids + size_t(m) * TOKENS_MAX;
    if (grupos <= GRUPOS_ORCAMENTO) {
        if (ladrilho == 0) {
            for (int i = t; i < tamanho; i += blockDim.x) ids[i] = i;
            if (t == 0) p.contagem[m] = tamanho;
        }
        return;
    }
    const int inicio = ladrilho * GRUPOS_LADRILHO_SELECAO;
    if (inicio >= grupos) return;
    const int n = min(GRUPOS_LADRILHO_SELECAO, grupos - inicio);
    const bool unico = grupos <= GRUPOS_LADRILHO_SELECAO;
    for (int i = t; i < CAB_IDX * DIM_IDX; i += blockDim.x) iq[i] = p.iq[size_t(m) * CAB_IDX * DIM_IDX + i];
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x)
        chaves[i] = chave_escore(calcular_escore_grupo_IQ_alinhado(p, iq, m, inicio + i));
    if (!unico && n <= CANDIDATOS_LADRILHO) {
        // último ladrilho curto: todos os grupos são candidatos (cada thread relê só as chaves que ela gravou)
        uint32_t* destino = area_candidatos_QSA(p, m, ladrilho);
        for (int i = t; i < n; i += blockDim.x) {
            destino[i] = chaves[i];
            destino[CANDIDATOS_LADRILHO + i] = uint32_t(inicio + i);
        }
        return;
    }
    uint32_t limiar;
    int iguais_tomar;
    limiar_radix_QSA<ONDAS_SELECAO_LADRILHOS>(chaves, n, GRUPOS_ORCAMENTO, area, limiar, iguais_tomar);
    if (unico) {
        const int escolhidos = publicar_escolhidos_QSA<ONDAS_SELECAO_LADRILHOS>(chaves, n, limiar, iguais_tomar, area,
            [&](int destino, int i) {
#pragma unroll
                for (int j = 0; j < COMPRESSAO; ++j) ids[destino * COMPRESSAO + j] = i * COMPRESSAO + j;
            });
        for (int i = t; i < cauda; i += blockDim.x) ids[escolhidos * COMPRESSAO + i] = grupos * COMPRESSAO + i;
        if (t == 0) p.contagem[m] = escolhidos * COMPRESSAO + cauda;
        return;
    }
    uint32_t* candidatos = area_candidatos_QSA(p, m, ladrilho);
    publicar_escolhidos_QSA<ONDAS_SELECAO_LADRILHOS>(chaves, n, limiar, iguais_tomar, area, [&](int destino, int i) {
        candidatos[destino] = chaves[i];
        candidatos[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio + i);
    });
}

/**
 * Funde os candidatos dos ladrilhos de cada linha e publica a seleção final.
 * @param p vista da janela com comprimentos, escores (áreas dos candidatos), IDs e contagens
 * @return void
 * @throws Não lança; o executor admite no máximo LADRILHOS_SELECAO_MAX ladrilhos por linha (32 = 1M tokens).
 * @llmdoc Grade (linhas) × 1024, depois de pontuar_selecionar_ladrilho_QSA_prefill no mesmo stream. Linha com um
 *   ladrilho só (ou até 512 grupos) já saiu pronta e é pulada. Cada ladrilho `l < ladrilhos - 1` tem exatamente
 *   CANDIDATOS_LADRILHO (512) candidatos em `area_candidatos_QSA(p, m, l)[0..511]` e o último tem
 *   `min(512, grupos - (ladrilhos - 1) * 8192)`, logo o índice lógico `i ∈ [0, n)` mapeia diretamente para o ladrilho
 *   `i / 512` e deslocamento `i % 512` em ordem estritamente crescente de grupo, sem copiar chaves para a LDS
 *   (apenas 1,17 KiB de LDS de TrabalhoSelecaoQSA, cobrindo 1M tokens = 32 ladrilhos dentro do limite de LDS da RDNA 3.5).
 */
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_LADRILHOS, 1) void fundir_ladrilhos_QSA_prefill(
    const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    __shared__ TrabalhoSelecaoQSA area;
    const int m = int(blockIdx.x), t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1;
    const int grupos = tamanho / COMPRESSAO, cauda = tamanho - grupos * COMPRESSAO;
    if (grupos <= GRUPOS_LADRILHO_SELECAO) return;
    const int ladrilhos = (grupos + GRUPOS_LADRILHO_SELECAO - 1) / GRUPOS_LADRILHO_SELECAO;
    const int ult_quantos = min(CANDIDATOS_LADRILHO, grupos - (ladrilhos - 1) * GRUPOS_LADRILHO_SELECAO);
    const int n = (ladrilhos - 1) * CANDIDATOS_LADRILHO + ult_quantos;
    const uint32_t* const base_linha = reinterpret_cast<const uint32_t*>(p.escores + size_t(m) * p.grupos_max);
    const auto ler_chave = [base_linha](int i) {
        const int l_cand = i / CANDIDATOS_LADRILHO;
        const int off_cand = i % CANDIDATOS_LADRILHO;
        return base_linha[size_t(l_cand) * PALAVRAS_CANDIDATOS_LADRILHO + off_cand];
    };
    uint32_t limiar;
    int iguais_tomar;
    limiar_radix_QSA_fn<ONDAS_SELECAO_LADRILHOS>(ler_chave, n, GRUPOS_ORCAMENTO, area, limiar, iguais_tomar);
    int* ids = p.ids + size_t(m) * TOKENS_MAX;
    const int escolhidos = publicar_escolhidos_QSA_fn<ONDAS_SELECAO_LADRILHOS>(ler_chave, n, limiar, iguais_tomar, area,
        [&](int destino, int i) {
            const int l_cand = i / CANDIDATOS_LADRILHO;
            const int off_cand = i % CANDIDATOS_LADRILHO;
            const int grupo = int(base_linha[size_t(l_cand) * PALAVRAS_CANDIDATOS_LADRILHO + CANDIDATOS_LADRILHO + off_cand]);
#pragma unroll
            for (int j = 0; j < COMPRESSAO; ++j) ids[destino * COMPRESSAO + j] = grupo * COMPRESSAO + j;
        });
    for (int i = t; i < cauda; i += blockDim.x) ids[escolhidos * COMPRESSAO + i] = grupos * COMPRESSAO + i;
    if (t == 0) p.contagem[m] = escolhidos * COMPRESSAO + cauda;
}

/**
 * Preenche diretamente ids[0..tamanho-1] e contagem[m] na rota ATALHO_DIRETO (grupos <= ORCAMENTO_GRUPOS_QSA) sem LDS.
 * @param p parâmetros do indexador da janela (comprimentos, ids e contagem)
 * @return void
 * @throws Não lança; o executor admite a grade e as capacidades antes do lançamento.
 * @llmdoc Grade (linhas) × 256, 0 B de LDS e 16 ondas/SIMD (Onda 9B P9.4): substitui o lançamento de 1.024 threads e
 *   17,4 KiB de LDS de pontuar_selecionar_ladrilho_QSA_prefill nas 32 janelas do primeiro sub-bloco (384 lançamentos
 *   em 8k), alinhando o início da linha (passo TOKENS_MAX = 2051 ints = 8204 B, 8204 mod 16 = 12) por peeling escalar
 *   de 0..3 ints antes de gravar ids[i] = i em int4 alinhado a 16 B e contagem[m] = tamanho com δ = 0 bit a bit.
 */
static __global__ __launch_bounds__(256) void preencher_atalho_direto_QSA(const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    const int m = int(blockIdx.x);
    const int t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1;
    int* __restrict__ ids = p.ids + size_t(m) * TOKENS_MAX;
    const uintptr_t desalinhamento = reinterpret_cast<uintptr_t>(ids) & 15u;
    const int ate_16b = (desalinhamento == 0u) ? 0 : int((16u - desalinhamento) >> 2);
    const int prefixo = (tamanho < ate_16b) ? tamanho : ate_16b;
    if (t < prefixo) ids[t] = t;
    const int restante = tamanho - prefixo;
    const int quadras = restante >> 2;
    int4* __restrict__ ids4 = reinterpret_cast<int4*>(ids + prefixo);
    for (int q = t; q < quadras; q += 256) {
        const int b = prefixo + (q << 2);
        ids4[q] = make_int4(b, b + 1, b + 2, b + 3);
    }
    const int base_cauda = prefixo + (quadras << 2);
    if (base_cauda + t < tamanho) ids[base_cauda + t] = base_cauda + t;
    if (t == 0) p.contagem[m] = tamanho;
}

/**
 * Ladrilhos por linha da seleção para um teto de grupos.
 * @param grupos teto de grupos completos das linhas da janela (contrato.grupos)
 * @return uint32_t ⌈grupos/GRUPOS_LADRILHO_SELECAO⌉
 * @throws Não lança.
 */
inline uint32_t ladrilhos_selecao_QSA(uint32_t grupos) {
    return (grupos + uint32_t(GRUPOS_LADRILHO_SELECAO) - 1) / uint32_t(GRUPOS_LADRILHO_SELECAO);
}

} // namespace megakernel::prefill_recorrencias
