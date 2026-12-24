/**
 * Pontuação e seleção top-512 do indexador QSA do prefill.
 *
 * Responsabilidades:
 * - pontuar os grupos de tokens para LINHAS_BLOCO_PONTUACAO linhas vizinhas com uma leitura de cada chave comprimida
 *   (f3_qsahc::calcular_escores_grupo_QSA) e gravar as chaves inteiras no banco de escores;
 * - escolher em cada linha os 512 melhores grupos (chave decrescente, desempate pelo menor grupo), com as chaves em
 *   ladrilhos na LDS, e publicar os ids em ordem de posição, mais a cauda causal e a contagem;
 * - publicar todos os tokens, sem pontuar, na linha com até 512 grupos.
 *
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc Regra: com mais de 512 grupos completos, o conjunto escolhido são os 512 primeiros grupos na ordem total
 *   "chave_escore decrescente, índice crescente", publicados em ordem crescente de grupo, cada um como 4 tokens, e
 *   depois a cauda de tamanho − 4·grupos tokens; contagem = 4·512 + cauda. Por que os ladrilhos dão o mesmo conjunto:
 *   todo grupo do conjunto tem menos de 512 grupos da linha à frente dele nessa ordem, logo menos de 512 do seu
 *   ladrilho, e por isso está entre os 512 primeiros do ladrilho; o conjunto é então os 512 primeiros da união dos
 *   candidatos. Os candidatos ficam em ordem crescente de grupo (ladrilhos em ordem, e dentro de cada um a publicação
 *   em ordem de posição), então o desempate por posição do radix da fusão é o desempate pelo menor grupo. Os ids e a
 *   contagem não dependem do tamanho do ladrilho, das linhas por bloco nem das ondas.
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

/** @llmdoc Grupos que todas as linhas pontuam antes dos seguintes: 512 KiB de chaves comprimidas, que ficam no L2 de 2 MiB. */
constexpr uint32_t GRUPOS_FAIXA_PONTUACAO = 2048;
/** @llmdoc Linhas vizinhas que dividem cada leitura da chave comprimida; a janela com menos linhas usa blocos de uma. */
constexpr uint32_t LINHAS_BLOCO_PONTUACAO = 16;
/** @llmdoc Vias por grupo de trabalho da pontuação, uma por grupo de tokens. */
constexpr uint32_t VIAS_PONTUACAO = 256;
/** @llmdoc Grupos por ladrilho da seleção: 28 KiB de chaves na LDS, o que deixa quatro grupos de trabalho por WGP. */
constexpr int GRUPOS_LADRILHO_SELECAO = 7168;
/** @llmdoc Ondas por grupo de trabalho da seleção. */
constexpr int ONDAS_SELECAO_QSA = 16;
/** @llmdoc Candidatos que cada ladrilho entrega à fusão: o orçamento de 512 grupos. */
constexpr int CANDIDATOS_LADRILHO = f3_qsahc::GRUPOS_ORCAMENTO;
/** @llmdoc Palavras da área de um ladrilho no banco de escores: 512 chaves e 512 grupos. */
constexpr int PALAVRAS_CANDIDATOS_LADRILHO = 2 * CANDIDATOS_LADRILHO;

static_assert(GRUPOS_FAIXA_PONTUACAO % VIAS_PONTUACAO == 0, "a scoring band is a whole number of workgroups");
static_assert(GRUPOS_LADRILHO_SELECAO >= PALAVRAS_CANDIDATOS_LADRILHO,
              "the candidates of a tile only overwrite scores already copied to LDS");
static_assert(ONDAS_SELECAO_QSA >= 8 && ONDAS_SELECAO_QSA <= 32, "the 256-bucket histogram is zeroed by 256 threads");

/**
 * Pontua LINHAS linhas vizinhas contra 256 grupos de tokens e grava a chave inteira de cada par no banco de escores.
 * @tparam LINHAS linhas que dividem a leitura da chave comprimida
 * @param p vista da janela, com comprimentos crescentes e uma tabela de páginas só
 * @param linhas linhas da janela, pelo menos LINHAS
 * @return void
 * @throws Não lança; o executor admite a grade e passo_tabela = 0 antes do lançamento.
 * @llmdoc Grade (GRUPOS_FAIXA_PONTUACAO / 256, ⌈linhas/LINHAS⌉, ⌈grupos_max/GRUPOS_FAIXA_PONTUACAO⌉) × 256. O último bloco de
 *   linhas recua para caber em `linhas` e regrava as mesmas chaves nas repetidas. Os grupos entre o teto de uma linha e
 *   o da última do bloco também são gravados, dentro da própria linha do banco, e a seleção não os lê.
 */
template <int LINHAS>
static __global__ __launch_bounds__(VIAS_PONTUACAO, 1) void pontuar_linhas_QSA_prefill(const f3_qsahc::ParamIndexador p,
                                                                                      const uint32_t linhas) {
    using namespace f3_qsahc;
    const int primeira = min(int(blockIdx.y) * LINHAS, int(linhas) - LINHAS);
    const int grupo = int(blockIdx.z * GRUPOS_FAIXA_PONTUACAO + blockIdx.x * VIAS_PONTUACAO + threadIdx.x);
    if (grupo >= (p.comprimentos[primeira + LINHAS - 1] + 1) / COMPRESSAO) return;
    // O destino espera a conta em VGPR: os SGPR são todos do IQ, e um ponteiro parado neles obrigaria a reservar pilha
    uint32_t* destino = reinterpret_cast<uint32_t*>(p.escores) + size_t(primeira) * p.grupos_max + grupo;
    asm volatile("" : "+v"(destino));
    float escores[LINHAS];
    calcular_escores_grupo_QSA(enderecar_chave_comprimida(p.tabela, p.cache_comp, grupo),
                               enderecar_IQ_linha(p.iq, primeira), escores);
#pragma unroll
    for (int r = 0; r < LINHAS; ++r) destino[size_t(r) * p.grupos_max] = chave_escore(escores[r]);
}

/**
 * Escolhe as 512 maiores chaves de uma lista e as publica em ordem de posição.
 * @tparam Ler chamável `uint32_t(int i)` com a chave da posição i
 * @tparam Publicar chamável `void(int destino, int i)`, chamado uma vez por escolhida
 * @param ler leitor das chaves, na LDS ou no banco de escores
 * @param n chaves da lista, mais de 512
 * @param area trabalho do radix na LDS
 * @param publicar recebe o destino (crescente com a posição) e a posição da escolhida
 * @return int escolhidas, igual em todas as vias
 * @throws Não lança; o chamador entra com as chaves já visíveis ao grupo de trabalho.
 * @llmdoc Radix de quatro passadas de 8 bits até a chave da última escolhida; as iguais a ela entram pela menor posição.
 *   Cada via cuida de um trecho contíguo de posições, para o prefixo seguir a ordem dos índices.
 */
template <class Ler, class Publicar>
__device__ __forceinline__ int escolher_melhores_QSA(Ler ler, int n, f3_qsahc::TrabalhoSelecaoQSA& area, Publicar publicar) {
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    const int t = int(threadIdx.x);
    if (t == 0) f3_qsahc::iniciar_radix_QSA(area);
    __syncthreads();
    for (int desloc = 24; desloc >= 0; desloc -= 8) {
        if (t < 256) area.hist[t] = 0;
        __syncthreads();
        const uint32_t prefixo = area.prefixo, mascara = area.mascara;
        for (int i = t; i < n; i += VIAS) {
            const uint32_t c = ler(i);
            if ((c & mascara) == prefixo) atomicAdd(&area.hist[(c >> desloc) & 255], 1);
        }
        __syncthreads();
        if (t < 32) f3_qsahc::fechar_passada_radix_QSA(desloc, area);
        __syncthreads();
    }
    const uint32_t limiar = area.prefixo;
    const int tomar = area.restante;
    const int por_via = (n + VIAS - 1) / VIAS;
    const int ini = min(n, t * por_via), fim = min(n, ini + por_via);
    int iguais = 0, maiores = 0;
    for (int i = ini; i < fim; ++i) {
        const uint32_t c = ler(i);
        iguais += c == limiar;
        maiores += c > limiar;
    }
    int total;
    int rank = f3_qsahc::prefixo_bloco<ONDAS_SELECAO_QSA>(iguais, area.trabalho, total);
    int destino = f3_qsahc::prefixo_bloco<ONDAS_SELECAO_QSA>(maiores + max(0, min(iguais, tomar - rank)), area.trabalho, total);
    for (int i = ini; i < fim; ++i) {
        const uint32_t c = ler(i);
        if (c > limiar || (c == limiar && rank++ < tomar)) publicar(destino++, i);
    }
    return total;
}

/**
 * Escolhe os 512 melhores grupos de cada linha pelas chaves já gravadas e publica ids, cauda causal e contagem.
 * @param p vista da janela, com as chaves de pontuar_linhas_QSA_prefill no banco de escores
 * @return void
 * @throws Não lança; o executor admite a grade antes do lançamento.
 * @llmdoc Grade (linhas) × 512, um grupo de trabalho por linha. Cada ladrilho é copiado uma vez para a LDS. Linha com um
 *   ladrilho só publica direto. Com mais, os 512 melhores do ladrilho l (ou todos, no último com até 512) vão às
 *   palavras [1024·l, 1024·l + 1024) do banco da linha, já copiadas para a LDS, e a fusão os lê dali, o que atende
 *   qualquer número de ladrilhos. Só o último ladrilho pode ter menos de 512 candidatos, então o candidato i está no
 *   ladrilho i / 512, na posição i % 512.
 */
static __global__ __launch_bounds__(32 * ONDAS_SELECAO_QSA, 1) void selecionar_linha_QSA_prefill(
    const f3_qsahc::ParamIndexador p) {
    using namespace f3_qsahc;
    constexpr int VIAS = 32 * ONDAS_SELECAO_QSA;
    __shared__ TrabalhoSelecaoQSA area;
    __shared__ uint32_t chaves[GRUPOS_LADRILHO_SELECAO];
    const int m = int(blockIdx.x), t = int(threadIdx.x);
    const int tamanho = p.comprimentos[m] + 1, grupos = tamanho / COMPRESSAO, cauda = tamanho - grupos * COMPRESSAO;
    int* const ids = p.ids + size_t(m) * TOKENS_MAX;
    if (grupos <= GRUPOS_ORCAMENTO) {
        for (int i = t; i < tamanho; i += VIAS) ids[i] = i;
        if (t == 0) p.contagem[m] = tamanho;
        return;
    }
    const auto publicar_grupo = [ids](int destino, int grupo) {
#pragma unroll
        for (int j = 0; j < COMPRESSAO; ++j) ids[destino * COMPRESSAO + j] = grupo * COMPRESSAO + j;
    };
    uint32_t* const banco = reinterpret_cast<uint32_t*>(p.escores) + size_t(m) * p.grupos_max;
    const auto ler_ladrilho = [&](int i) { return chaves[i]; };
    int escolhidos = 0, candidatos = 0;
    for (int inicio = 0; inicio < grupos; inicio += GRUPOS_LADRILHO_SELECAO) {
        const int n = min(GRUPOS_LADRILHO_SELECAO, grupos - inicio);
        __syncthreads();
        for (int i = t; i < n; i += VIAS) chaves[i] = banco[inicio + i];
        __syncthreads();
        if (grupos <= GRUPOS_LADRILHO_SELECAO) {
            escolhidos = escolher_melhores_QSA(ler_ladrilho, n, area, publicar_grupo);
            break;
        }
        uint32_t* const area_ladrilho = banco + size_t(inicio / GRUPOS_LADRILHO_SELECAO) * PALAVRAS_CANDIDATOS_LADRILHO;
        const auto publicar_candidato = [&](int destino, int i) {
            area_ladrilho[destino] = chaves[i];
            area_ladrilho[CANDIDATOS_LADRILHO + destino] = uint32_t(inicio + i);
        };
        if (n > CANDIDATOS_LADRILHO) {
            candidatos += escolher_melhores_QSA(ler_ladrilho, n, area, publicar_candidato);
        } else {
            for (int i = t; i < n; i += VIAS) publicar_candidato(i, i);
            candidatos += n;
        }
    }
    if (candidatos) {
        __syncthreads();
        const auto palavra = [](int i) {
            return size_t(i / CANDIDATOS_LADRILHO) * PALAVRAS_CANDIDATOS_LADRILHO + i % CANDIDATOS_LADRILHO;
        };
        escolhidos = escolher_melhores_QSA([&](int i) { return banco[palavra(i)]; }, candidatos, area,
                                           [&](int destino, int i) {
                                               publicar_grupo(destino, int(banco[palavra(i) + CANDIDATOS_LADRILHO]));
                                           });
    }
    if (t < cauda) ids[escolhidos * COMPRESSAO + t] = grupos * COMPRESSAO + t;
    if (t == 0) p.contagem[m] = escolhidos * COMPRESSAO + cauda;
}

/**
 * Preenche diretamente ids[0..tamanho-1] e contagem[m] quando a janela tem até ORCAMENTO_GRUPOS_QSA grupos.
 * @param p parâmetros do indexador da janela (comprimentos, ids e contagem)
 * @return void
 * @throws Não lança; o executor admite a grade e as capacidades antes do lançamento.
 * @llmdoc Grade (linhas) × 256, sem LDS. O começo da linha não é múltiplo de 16 B (passo de TOKENS_MAX = 2051 ints), então
 *   os 0 a 3 primeiros ids saem um a um e o resto em int4 alinhado.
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

} // namespace megakernel::prefill_recorrencias
