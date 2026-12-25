/**
 * Cadeia QSA causal para projeções de um bloco externo grande no gfx1151.
 * Responsabilidades: reaproveitar primitivas numéricas existentes, limitar
 * temporários da seleção/atenção e publicar caches compatíveis com decode;
 * selecionar a preparação privada Q/K pela mesma decisão explícita do produtor F32;
 * agrupar oito ondas de preparação independentes por CTA;
 * pontuar e selecionar os grupos do indexador (selecao_QSA_ladrilhos.h).
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc O executor projeta M linhas de uma vez e chama esta cadeia antes do
 *   o_proj. Uma preparação global publica K/V/raw/comprimidas; por janela interna,
 *   o caminho padrão lança a seleção e a atenção fundida à combinação (uma
 *   vez por faixa de linhas de mesmo número de partes) e o caminho dos blocos com mais de
 *   PARTES_FUNDIDA partes (até 32 tokens) lança a atenção parcial e a combinação separadas.
 *   A preparação global e a atenção seguinte continuam separadas no mesmo stream.
 *   Não é um único lançamento de GPU.
 *   Mesmo stream e exclusividade dos caches são pré-condições. Sem alocações,
 *   sincronização do host ou alteração de potência.
 *   A atenção parcial do prefill é atender_QSA_parcial_prefill: mesma grade,
 *   mesma aritmética e mesmas parciais da f3_qsahc::qsa_atencao_onda, com as
 *   cargas de K, V e do endereço do próximo tile pedidas em lote; o decode
 *   continua na primitiva compartilhada. No caminho padrão o mesmo laço por onda
 *   (atender_QSA_onda_prefill) roda em atender_combinar_QSA_prefill, que entrega
 *   as parciais pela LDS e refaz ali a combinação da primitiva. Os dois kernels leem Q e o começo do laço
 *   da onda antes da barreira da cópia de Q; a fundida pede os gates da combinação logo depois do laço e, na
 *   combinação, sincroniza o CTA só pela LDS (sincronizar_CTA_LDS).
 *   O transporte de P entre softmax e PV é restrito à mesma onda: lê os bits FP32
 *   de prob[token / 2] da via cabeça + 16 * (token % 2), com índice uniforme
 *   em cada chamada readlane. Não usa LDS para P nem sincronização dessa troca;
 *   preserva as barreiras de Q e de publicação/combinação entre ondas.
 *   A preparação roda em CTAs de oito ondas, uma por par (item, linha), com o corpo numérico da primitiva. Com a
 *   representação privada Q/K, o CTA junta as oito linhas que dividem as linhas de cache da bijeção 8x8; na linear,
 *   segue a ordem plana (item mais rápido).
 */
#pragma once
#include "contrato_blocos.h"
#include "../f3_qsahc/qsahc_device.h"
#include "selecao_QSA_ladrilhos.h"
#include "../f4_moe_grande/ligacao.h"
#include "../dimensoes_modelo.h"
#include <string>
#include <type_traits>

namespace megakernel::prefill_recorrencias {

/**
 * Converte erro imediato de lançamento HIP em falha explícita.
 * @param erro retorno HIP
 * @param etapa nome da etapa
 * @return void
 * @throws std::runtime_error lançamento recusado
 * @llmdoc Não sincroniza e não certifica conclusão; o executor deve observar
 *   evento/stream antes de publicar controle ou reutilizar os temporários.
 */
inline void conferir_lancamento(hipError_t erro, const char* etapa) {
    if (erro != hipSuccess)
        throw std::runtime_error(std::string(etapa) + ": " + hipGetErrorString(erro));
}

/**
 * Confere a ligação entre as três estruturas das primitivas QSA.
 * @param contrato dimensões já admitidas pelo executor
 * @param preparar entradas, pesos, caches e Q/IQ globais
 * @param indexar temporários da janela de seleção
 * @param atender temporários da janela de atenção e saída global
 * @return void
 * @throws std::invalid_argument ponteiros nulos ou ligações incompatíveis
 * @llmdoc Tamanhos mínimos são os de ContratoBloco. Tabela única, comprimentos
 *   consecutivos e páginas físicas válidas são providos pelo executor; esta
 *   função não lê dados de device na CPU.
 */
inline void conferir_ligacao_qsa(const ContratoBloco& contrato,
                                 const f3_qsahc::ParamPreparar& preparar,
                                 const f3_qsahc::ParamIndexador& indexar,
                                 const f3_qsahc::ParamAtencao& atender) {
    if (!contrato.tokens || contrato.tokens > 32768 || !contrato.janela || contrato.janela > JANELA_MAXIMA_BLOCO ||
        !contrato.partes || contrato.partes > 256 || !contrato.tiles_por_parte ||
        uint64_t(contrato.partes) * contrato.tiles_por_parte * 16 < 2051 ||
        !contrato.grupos || contrato.grupos > uint32_t(f3_qsahc::GRUPOS_CONTEXTO_MAX) ||
        !preparar.entrada || !preparar.w_qnorm || !preparar.w_knorm ||
        !preparar.w_iqnorm || !preparar.w_iknorm || !preparar.frequencias ||
        !preparar.comprimentos || !preparar.tabela || !preparar.cache_k ||
        !preparar.cache_v || !preparar.cache_raw || !preparar.cache_comp ||
        !preparar.q || !preparar.iq || preparar.passo_tabela ||
        preparar.deslocamento_rope || indexar.passo_tabela || atender.passo_tabela ||
        indexar.iq != preparar.iq || indexar.cache_comp != preparar.cache_comp ||
        indexar.comprimentos != preparar.comprimentos || indexar.tabela != preparar.tabela ||
        indexar.grupos_max != int(contrato.grupos) || !indexar.escores ||
        !indexar.ids || !indexar.contagem || atender.q != preparar.q ||
        atender.cache_k != preparar.cache_k || atender.cache_v != preparar.cache_v ||
        atender.tabela != preparar.tabela || atender.ids != indexar.ids ||
        atender.contagem != indexar.contagem || !atender.parc_o || !atender.parc_ml ||
        atender.entrada != preparar.entrada || !atender.y ||
        atender.partes != int(contrato.partes) ||
        atender.tiles_por_parte != int(contrato.tiles_por_parte))
        throw std::invalid_argument("invalid causal binding of the large QSA");
    if ((preparar.escala_k == nullptr) != (preparar.escala_v == nullptr) ||
        atender.escala_k != preparar.escala_k || atender.escala_v != preparar.escala_v)
        throw std::invalid_argument("causal binding of the large QSA: inconsistent KV FP8 scales");
}

/** Ondas por CTA da atenção parcial do prefill: as mesmas da primitiva, uma parte por onda. */
constexpr int ONDAS_ATENCAO_PREFILL = f3_qsahc::ONDAS_ATENCAO;
/** Passos dc (16 dims) do K de um tile pedidos na fonte antes do QK: 16 = o tile inteiro. */
constexpr int LOTE_K_PREFILL = f3_qsahc::DIM / 16;

/**
 * Prende o lote de K: os LOTE_K_PRESO primeiros blocos têm de estar em VGPRs, todos de uma vez, antes de qualquer uso.
 * @param k os 16 blocos de 16 bytes do K do tile na lane, como f3_qsahc::v4u (um global_load_b128 e um operando
 *   "v" de 128 bits cada); os 4 primeiros são lidos e devolvidos sem mudança
 * @return void
 * @throws Nenhuma.
 * @llmdoc Um asm vazio (não volatile, sem memória) com os 4 blocos como operandos "+v": não emite instrução nem
 *   muda bits, mas é o único consumidor dos 4 valores carregados e o produtor dos que os WMMAs leem. Assim as 4
 *   cargas têm de sair antes dele e os WMMAs dc 0..3 depois, e o escalonador não pode afundar cada carga até o
 *   seu WMMA. Não prende VALU, LDS nem o resto do laço (diferente de um sched_barrier): só a dependência de dados.
 */
__device__ __forceinline__ void segurar_lote_K_QSA(f3_qsahc::v4u (&k)[LOTE_K_PREFILL]) {
    asm("" : "+v"(k[0]), "+v"(k[1]), "+v"(k[2]), "+v"(k[3]));
}
/**
 * Linhas de V de um tile pedidas de uma vez: 2 (8 VGPRs por lane), em 8 lotes por
 * tile. Só muda quando as linhas de V chegam: cada o[h][j] continua recebendo uma fmaf por token, na ordem t = 0..15.
 */
constexpr int LOTE_V_PREFILL = 2;
static_assert((f3_qsahc::DIM / 16) % LOTE_K_PREFILL == 0 && f3_qsahc::TILE % LOTE_V_PREFILL == 0,
              "K and V batches split the tile into whole parts");
/**
 * Passo, em elementos BF16, entre as linhas de Q na LDS da atenção do prefill: DIM + 8 (528 B). Com o passo de 512 B
 * as 16 linhas que o operando B do QK lê de uma vez (linha = lane % 16) caíam nos mesmos 4 bancos da LDS, um
 * conflito de 16 vias em cada ds_load_b128; com 16 B a mais por linha a linha r começa no banco 4r e as 16 linhas
 * ocupam 64 bancos distintos. Só o endereço muda: os mesmos bytes de Q chegam aos mesmos registradores.
 */
constexpr int PASSO_Q_LDS_PREFILL = f3_qsahc::DIM + 8;
/**
 * Cabeças Q por região de escalonamento do produto P·V. Sem a região o compilador casa FMAs de cabeças diferentes, não
 * consegue juntá-las e deixa parte fora do VOPD. Com quatro cabeças, as conversões de V do token seguinte também entram em pares.
 */
constexpr int CABECAS_REGIAO_QSA = 4;
static_assert(f3_qsahc::Q_POR_KV % CABECAS_REGIAO_QSA == 0 && f3_qsahc::Q_POR_KV >= 8,
              "whole scheduling regions, and the 8 elements of the next V converted along the heads");

/**
 * Converte um dos oito elementos BF16 de uma linha de V em FP32.
 * @param w 8 BF16
 * @param j elemento, constante depois do desenrolamento
 * @return valor FP32 exato, o mesmo de f3_qsahc::bf16x8_para_f32
 * @throws Nenhuma.
 */
__device__ __forceinline__ float converter_elemento_BF16_QSA(const uint4& w, int j) {
    const uint32_t dois = j < 2 ? w.x : j < 4 ? w.y : j < 6 ? w.z : w.w;
    return __uint_as_float(j % 2 ? dois & 0xffff0000u : dois << 16);
}
static_assert(PASSO_Q_LDS_PREFILL * 2 % 16 == 0, "Q rows in LDS aligned to 16 B (ds_load_b128)");

/**
 * Lê 16 bytes da lane indicada da wave32, palavra a palavra, pelo caminho da LDS.
 * @param indice lane de origem × 4 (índice em bytes do ds_bpermute_b32), o mesmo nas quatro palavras
 * @param valor 16 bytes da própria lane
 * @return os 16 bytes da lane (indice >> 2) & 31, bit a bit
 * @throws Nenhuma.
 * @llmdoc Quatro ds_bpermute_b32 sobre inteiros: só move bits (sem ponto flutuante), sem memória de LDS e sem
 *   instrução VALU; o resultado chega com lgkmcnt. Exige a wave inteira ativa (o laço de tiles é uniforme na onda).
 *   Monta o operando A do QK sem v_permlanex16, v_cndmask nem cópias.
 */
__device__ __forceinline__ uint4 buscar_lane_QSA(const int indice, const f3_qsahc::v4u valor) {
    return make_uint4(uint32_t(__builtin_amdgcn_ds_bpermute(indice, int(valor.x))),
                      uint32_t(__builtin_amdgcn_ds_bpermute(indice, int(valor.y))),
                      uint32_t(__builtin_amdgcn_ds_bpermute(indice, int(valor.z))),
                      uint32_t(__builtin_amdgcn_ds_bpermute(indice, int(valor.w))));
}

/** Byte da memória global (espaço de endereços 1 do AMDGPU), para a carga sair como global_load com saddr. */
using ByteGlobalQSA = const __attribute__((address_space(1))) char;
/** 16 bytes da memória global (espaço de endereços 1 do AMDGPU), como vetor nativo (cópia trivial em qualquer espaço). */
using BlocoGlobalQSA = const __attribute__((address_space(1))) f3_qsahc::v4u;
/** Vetor nativo de 2 dwords (8 bytes) para leitura coalescida trivial em address_space(1). */
using Vetor2U32QSA = uint32_t __attribute__((ext_vector_type(2)));
/** 8 bytes da memória global (espaço de endereços 1 do AMDGPU) para leitura coalescida de V em KV FP8. */
using BlocoGlobalU2QSA = const __attribute__((address_space(1))) Vetor2U32QSA;

/**
 * Prende em SGPR um ponteiro global uniforme na onda.
 * @param endereco ponteiro igual em todas as lanes
 * @return o mesmo ponteiro, opaco para o compilador
 * @throws Nenhuma.
 * @llmdoc asm vazio "+s" (sem instrução, bits iguais): o compilador não pode mais reassociar a soma da parte uniforme
 *   com o deslocamento da lane, e a carga sai como global_load com saddr (SGPR) + deslocamento de 32 bits em VGPR,
 *   sem as duas v_add_co de 64 bits por linha. O ponteiro já vem no espaço global: o asm não deixa o compilador
 *   inferir o espaço de endereços do resultado.
 */
__device__ __forceinline__ ByteGlobalQSA* prender_endereco_SGPR_QSA(ByteGlobalQSA* endereco) {
    asm("" : "+s"(endereco));
    return endereco;
}

/**
 * Refaz, dentro do tile, o deslocamento de 32 bits da lane nas linhas de V.
 * @param deslocamento lane·16, calculado uma vez por onda
 * @param base_tile base dos tokens do tile (só dependência: muda a cada tile)
 * @return o mesmo deslocamento, como valor novo do tile
 * @throws Nenhuma.
 * @llmdoc asm vazio (sem instrução, bits iguais) com a base do tile como entrada: o valor não pode sair do laço, e a
 *   extensão a 64 bits do deslocamento fica no bloco das cargas, onde a seleção de instruções enxerga
 *   SGPR + zext(VGPR de 32 bits) e emite global_load com saddr. Calculado fora do laço, o zext vinha de outro bloco e
 *   cada linha pagava duas v_add_co de 64 bits. Custa no máximo uma cópia por tile.
 */
__device__ __forceinline__ uint32_t renovar_deslocamento_QSA(uint32_t deslocamento, const int base_tile) {
    asm("" : "+v"(deslocamento) : "v"(base_tile));
    return deslocamento;
}

/**
 * Linhas M vizinhas que uma onda atende juntas no trecho denso (contexto de até ORCAMENTO tokens): as que cabem nas 16
 * colunas do WMMA. São 2 no Qwen4 (8 cabeças Q por cabeça KV) e 1 no Flash (12 cabeças).
 */
constexpr int LINHAS_DENSAS_QSA = f3_qsahc::TILE / f3_qsahc::Q_POR_KV;

/**
 * @llmdoc Começo do laço de tiles de uma onda, lido antes da barreira da cópia de Q.
 * @tparam LINHAS linhas M que a onda atende juntas
 */
template <int LINHAS>
struct InicioOndaQSA {
    int T[LINHAS];  ///< contagem de cada linha
    int maior;      ///< maior contagem da onda, que define os tiles
    int base;  ///< elemento de K/V do primeiro token do primeiro tile da parte (cobre até 262.143 páginas = 4,19M tokens); 0 se sem tile
};

/**
 * Posição no contexto da entrada i da lista de uma linha.
 * @tparam LINHAS 1 = lista gravada pela seleção; mais de 1 = trecho denso, em que a lista é 0, 1, 2...
 * @param ids lista da linha
 * @param i entrada
 * @param T entradas válidas; além delas vale a entrada 0
 * @return posição lógica do token
 * @throws Nenhuma.
 */
template <int LINHAS>
__device__ __forceinline__ int obter_posicao_QSA(const int* ids, int i, int T) {
    if constexpr (LINHAS > 1) return i < T ? i : 0;
    else return ids[i < T ? i : 0];
}

/**
 * Lê a contagem das linhas e a base do primeiro token da parte (contagem → ids → tabela).
 * @tparam LINHAS linhas M da onda (mais de 1 só no trecho denso)
 * @param p parâmetros da janela
 * @param parte parte da onda
 * @param g cabeça KV
 * @param m linhas de ativação locais da janela
 * @return contagem e base, com as mesmas expressões que o prólogo de atender_QSA_onda_prefill usava
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc contagem, ids e tabela são entradas da janela, escritas por kernels anteriores do fluxo: lê-las antes
 *   da barreira da cópia de Q dá os mesmos valores e tira três idas à memória em série de depois dela. Em `int`
 *   `(slot * 2 + g) * 256` suporta até 262.143 páginas físicas (4,19M tokens, > 4× o 4×262k) preservando 0 spill.
 */
template <int LINHAS>
__device__ __forceinline__ InicioOndaQSA<LINHAS> iniciar_onda_QSA_prefill(const f3_qsahc::ParamAtencao& p, int parte,
    int g, const int (&m)[LINHAS]) {
    using namespace f3_qsahc;
    const int lane = threadIdx.x & 31;
    const int linha = lane & 15;
    InicioOndaQSA<LINHAS> inicio{};
#pragma unroll
    for (int r = 0; r < LINHAS; ++r) inicio.T[r] = p.contagem[m[r]];
    // Com seleção, a contagem é o orçamento mais a cauda, que volta a zero a cada grupo completo: a maior pode ser a primeira
    inicio.maior = inicio.T[0];
#pragma unroll
    for (int r = 1; r < LINHAS; ++r) inicio.maior = max(inicio.maior, inicio.T[r]);
    const int T = inicio.maior;
    const int tiles = (T + TILE - 1) / TILE;
    const int tile_ini = parte * p.tiles_por_parte;
    const int tile_fim = parte < p.partes ? min(tiles, tile_ini + p.tiles_por_parte) : tile_ini;
    const int* tabela = p.tabela + m[0] * p.passo_tabela;
    const int* ids = p.ids + size_t(m[0]) * TOKENS_MAX;
    if (tile_ini < tile_fim)
        inicio.base = (slot_fisico(tabela, obter_posicao_QSA<LINHAS>(ids, tile_ini * TILE + linha, T)) * CAB_KV + g) * DIM;
    return inicio;
}

/**
 * Copia Q de (m, g) para a LDS [16][PASSO_Q_LDS_PREFILL] BF16 com os valores de f3_qsahc::qsa_atencao_copiar_q e
 * lê o começo do laço da onda.
 * @param p parâmetros da janela
 * @param q_lds destino em LDS, alinhado a 16 B; linhas com passo PASSO_Q_LDS_PREFILL, das quais só as DIM
 *   primeiras colunas são gravadas e lidas
 * @param parte parte da onda
 * @param g cabeça KV
 * @param m linhas de ativação locais da janela, cujas cabeças Q ocupam linhas seguidas da LDS
 * @return começo do laço de tiles da onda (iniciar_onda_QSA_prefill)
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Sem barreira: o chamador sincroniza depois. Grava na LDS os mesmos 512 pedaços de 16 B da primitiva
 *   (as 384 primeiras de Q, o resto zerado), cada um pela mesma thread; o pedaço i vai para a linha i / 32, coluna
 *   de 16 B i % 32 (destino_Q_LDS), com o passo de linha da LDS sem conflito de banco. Muda só a ordem: as até
 *   CARGAS_Q_ANTECIPADAS cargas de Q da thread saem antes da cadeia contagem → ids → tabela e antes das
 *   gravações na LDS (com blockDim ≥ 128 cobrem todas); CTAs menores copiam o resto no laço da primitiva.
 */
template <int LINHAS>
__device__ __forceinline__ InicioOndaQSA<LINHAS> copiar_q_iniciar_onda_QSA_prefill(const f3_qsahc::ParamAtencao& p,
    uint16_t (*q_lds)[PASSO_Q_LDS_PREFILL], int parte, int g, const int (&m)[LINHAS]) {
    using namespace f3_qsahc;
    constexpr int PEDACOS_M = Q_POR_KV * DIM / 8, PEDACOS_Q = LINHAS * PEDACOS_M;
    constexpr int PEDACOS_LDS = TILE * DIM / 8, CARGAS_Q_ANTECIPADAS = 3;
    constexpr int PEDACOS_LINHA = DIM / 8;
    /**
     * Lê o pedaço i de 16 B de Q das linhas da onda, uma linha M depois da outra.
     * @param i pedaço, 0..PEDACOS_Q−1
     * @return os 16 bytes
     * @throws Nenhuma.
     */
    const auto ler_pedaco_Q = [&](int i) {
        const int r = i / PEDACOS_M;
        int linha_m = m[0];
#pragma unroll
        for (int j = 1; j < LINHAS; ++j) linha_m = r == j ? m[j] : linha_m;
        return reinterpret_cast<const uint4*>(p.q + (size_t(linha_m) * CAB_Q + g * Q_POR_KV) * DIM)[i % PEDACOS_M];
    };
    /**
     * Endereço na LDS do pedaço i de 16 B de Q.
     * @param i pedaço, 0..PEDACOS_LDS−1, na ordem linha a linha da primitiva
     * @return ponteiro para a linha i / PEDACOS_LINHA, coluna de 16 B i % PEDACOS_LINHA
     * @throws Nenhuma.
     * @llmdoc Mesmo leiaute lógico [16][DIM] da primitiva, com o passo de linha PASSO_Q_LDS_PREFILL.
     */
    const auto destino_Q_LDS = [&](int i) {
        return reinterpret_cast<uint4*>(&q_lds[i / PEDACOS_LINHA][0]) + i % PEDACOS_LINHA;
    };
    const int primeiro = int(threadIdx.x), passo = int(blockDim.x);
    uint4 pedacos[CARGAS_Q_ANTECIPADAS];
#pragma unroll
    for (int j = 0; j < CARGAS_Q_ANTECIPADAS; ++j) {
        const int i = primeiro + j * passo;
        pedacos[j] = i < PEDACOS_Q ? ler_pedaco_Q(i) : make_uint4(0, 0, 0, 0);
    }
    const InicioOndaQSA<LINHAS> inicio = iniciar_onda_QSA_prefill<LINHAS>(p, parte, g, m);
#pragma unroll
    for (int j = 0; j < CARGAS_Q_ANTECIPADAS; ++j) {
        const int i = primeiro + j * passo;
        if (i < PEDACOS_LDS) *destino_Q_LDS(i) = pedacos[j];
    }
    for (int i = primeiro + CARGAS_Q_ANTECIPADAS * passo; i < PEDACOS_LDS; i += passo)
        *destino_Q_LDS(i) = i < PEDACOS_Q ? ler_pedaco_Q(i) : make_uint4(0, 0, 0, 0);
    return inicio;
}

/**
 * @llmdoc Contrato de bits do laço de tiles (atender_QSA_onda_prefill): refaz por onda exatamente a f3_qsahc::qsa_atencao_onda — mesmos tiles de 16 entradas
 *   de ids na mesma ordem (ids[0] nas entradas além da contagem), mesma cadeia de 16 WMMAs BF16 do QK com os
 *   mesmos operandos A (K do token, as duas metades da wave com a mesma linha) e B (Q em LDS, colunas sem cabeça zeradas),
 *   mesmo máximo/soma online por tile com as mesmas expressões, mesmo reescalonamento de O e mesmo PV em VALU
 *   (cada acumulador o[h][j] recebe uma fmaf por token, na ordem t = 0..15). O P que antes era
 *   p_lds[t][h] é prob[t / 2] da via h + 16 * (t % 2) da mesma onda, transportado por bits inteiros
 *   com readlane. Os laços t0, t e h são uniformes na onda; seu desenrolamento mantém cada índice de
 *   via igual nas 32 vias participantes. A máscara causal permanece no cálculo original de prob,
 *   inclusive nos tokens de cauda, sem suprimir FMA de probabilidade zero. Não há LDS de P nem
 *   troca entre ondas no laço: somente suas duas sincronizações locais deixam de existir.
 *   Dentro da linha t os acumuladores, independentes entre si, andam em regiões de CABECAS_REGIAO_QSA cabeças: as FMAs de
 *   uma cabeça casam em VOPD (v_dual_fmac_f32), e as conversões de V do token t + 1 entram nos pares que sobram.
 *   Com LINHAS linhas M por onda (só no trecho denso, em que elas atendem as mesmas posições), as cabeças da linha r ocupam
 *   as colunas r·Q_POR_KV em diante do WMMA: cada coluna tem as mesmas contas de uma onda só dela, com a máscara causal da
 *   própria linha. Se a maior contagem abre um tile a mais, na linha menor ele tem P = 0 e fator 1, ou é de uma parte que
 *   a combinação dela não lê.
 *   Muda só quando os bytes chegam: (1) cada metade da wave lê metade dos 32 B de K de cada passo dc, e as duas
 *   metades do operando A (as mesmas nas duas metades da wave) chegam por ds_bpermute_b32 das lanes l & 15 e
 *   (l & 15) + 16 (buscar_lane_QSA: sem VALU nem memória de LDS), e os
 *   LOTE_K_PREFILL passos saem antes dos WMMAs, os LOTE_K_PRESO primeiros presos num lote por segurar_lote_K_QSA
 *   (2 esperas para o K do tile);
 *   (2) as LOTE_V_PREFILL linhas de V do tile saem num lote logo depois do QK, com o endereço do token t lido da
 *   lane t por readlane (o mesmo valor que a primitiva publicava em LDS), preso em SGPR, e o deslocamento da lane de
 *   32 bits (carregar_linha_v: global_load com saddr); (3) o id e a página do token do próximo
 *   tile são pedidos durante o tile atual. A primitiva tinha uma cadeia de ~14 latências de memória por tile
 *   (id → página → K em 4 rodadas → V em 8 rodadas de 2); aqui ficam ~2. Sem barreira de CTA no laço.
 *   O operando B sai das linhas de Q com passo PASSO_Q_LDS_PREFILL (sem conflito de banco entre as 16 linhas).
 *   Os dois kernels do prefill (parciais globais e atenção fundida à combinação) chamam esta mesma função
 *   inline.
 */
/** @llmdoc Tokens da cauda causal: os de um grupo ainda incompleto do indexador. */
constexpr int TOKENS_CAUDA_QSA = f3_qsahc::TOKENS_MAX - f3_qsahc::ORCAMENTO;
/**
 * @llmdoc Última parte de uma linha com mais de ORCAMENTO tokens: um tile só, com até TOKENS_CAUDA_QSA tokens válidos. A onda da
 *   parte anterior calcula o tile e deixa na LDS o que a combinação precisa, em vez de prender uma onda do CTA para ele. Na
 *   LDS, e não em registradores, porque o valor teria de atravessar o laço de tiles inteiro.
 * @tparam KV_FP8 false = V em BF16; true = V já em FP32
 */
template <bool KV_FP8>
struct AreaCaudaQSA {
    std::conditional_t<KV_FP8, float4[2], uint4[1]> valores[TOKENS_CAUDA_QSA][32];  ///< V do token t, dims 8l..8l+7 na lane l
    float probabilidades[TOKENS_CAUDA_QSA][f3_qsahc::Q_POR_KV];  ///< P do token t na cabeça h
};
/** @llmdoc Destinos do tile da cauda na LDS do CTA: valores e probabilidades, e o estado do softmax da última parte. */
template <bool KV_FP8>
struct CaudaQSA {
    AreaCaudaQSA<KV_FP8>* area;
    float* maximos;
    float* denominadores;
};
/** @llmdoc Marca de que a onda só cuida da própria parte. */
struct SemCaudaQSA {};

/** @llmdoc Tupla contígua de 8 floats por lane (ATENCAO_DIM_CABECA / 32) para pareamento VOPD garantido no PV. */
using Vetor8FP32QSA = float __attribute__((ext_vector_type(8)));
static_assert(dimensoes_modelo::ATENCAO_DIM_CABECA / 32 == 8,
              "VOPD pairing requires ATENCAO_DIM_CABECA / 32 == 8 floats per lane");

/**
 * Soma P·V de uma sequência de tokens nos numeradores, com as FMAs em pares VOPD.
 * @tparam TOKENS tokens, na ordem em que cada acumulador os recebe
 * @tparam CABECAS cabeças que cada token alimenta
 * @param v_bf16 as LOTE_V_PREFILL primeiras linhas de V, já pedidas
 * @param ler_probabilidade chamável `float(int token, int cabeca)`: P em registrador escalar
 * @param carregar_linha chamável `uint4(int token)`: pede os 16 bytes de V da lane
 * @param acumular chamável `Vetor8FP32QSA&(int token, int cabeca)`: o acumulador da cabeça
 * @return void
 * @throws Nenhuma.
 * @llmdoc Cada acumulador recebe uma fmaf por token, na ordem dos tokens. Em cada região de CABECAS_REGIAO_QSA cabeças entram as
 *   leituras de P da região seguinte e, ao longo das 8 primeiras cabeças, a conversão do V do token seguinte; a linha de V que
 *   sai do lote dá lugar à próxima carga.
 */
template <int TOKENS, int CABECAS, class LerP, class CarregarV, class Acumular>
__device__ __forceinline__ void somar_valores_QSA(uint4 (&v_bf16)[LOTE_V_PREFILL], const LerP& ler_probabilidade,
                                                  const CarregarV& carregar_linha, const Acumular& acumular) {
    Vetor8FP32QSA vf;
#pragma unroll
    for (int j = 0; j < 8; ++j) vf[j] = converter_elemento_BF16_QSA(v_bf16[0], j);
    v_bf16[0] = carregar_linha(LOTE_V_PREFILL);
    float ph[CABECAS_REGIAO_QSA];
#pragma unroll
    for (int i = 0; i < CABECAS_REGIAO_QSA; ++i) ph[i] = ler_probabilidade(0, i);
#pragma unroll
    for (int tk = 0; tk < TOKENS; ++tk) {
        asm volatile("" : "+v"(vf));
        Vetor8FP32QSA vf_seguinte;
        const int seguinte = tk + 1, lote = seguinte % LOTE_V_PREFILL;
#pragma unroll
        for (int h0 = 0; h0 < CABECAS; h0 += CABECAS_REGIAO_QSA) {
            float ph_seguinte[CABECAS_REGIAO_QSA];
#pragma unroll
            for (int i = 0; i < CABECAS_REGIAO_QSA; ++i)
                ph_seguinte[i] = h0 + CABECAS_REGIAO_QSA < CABECAS ? ler_probabilidade(tk, h0 + CABECAS_REGIAO_QSA + i)
                                 : seguinte < TOKENS               ? ler_probabilidade(seguinte, i)
                                                                   : 0.0f;
#pragma unroll
            for (int h = h0; h < h0 + CABECAS_REGIAO_QSA; ++h) {
                Vetor8FP32QSA& soma = acumular(tk, h);
#pragma unroll
                for (int j = 0; j < 8; ++j) soma[j] = fmaf(ph[h - h0], vf[j], soma[j]);
                if (seguinte < TOKENS && h < 8) vf_seguinte[h] = converter_elemento_BF16_QSA(v_bf16[lote], h);
                if (seguinte + LOTE_V_PREFILL < TOKENS && h == 7) v_bf16[lote] = carregar_linha(seguinte + LOTE_V_PREFILL);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < CABECAS_REGIAO_QSA; ++i) ph[i] = ph_seguinte[i];
        }
        vf = vf_seguinte;
    }
}

/**
 * Softmax online de uma parte numa onda, sem gravar nada: o laço de tiles da atenção parcial do prefill.
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN com escala FP32 por token/cabeça
 * @tparam LINHAS linhas M da onda: 1, ou LINHAS_DENSAS_QSA no trecho denso
 * @tparam Cauda CaudaQSA ou SemCaudaQSA
 * @param p parâmetros da janela (os mesmos de f3_qsahc::qsa_atencao_parcial)
 * @param q_lds Q de (m, g) já copiado para a LDS (copiar_q_iniciar_onda_QSA_prefill, passo de linha
 *   PASSO_Q_LDS_PREFILL) e sincronizado pelo chamador
 * @param parte parte da onda; ≥ p.partes ou sem tile deixa O zerado, máximo −inf e denominador 0
 * @param g cabeça KV
 * @param m linhas de ativação locais da janela
 * @param inicio contagem das linhas e base do primeiro token da parte (iniciar_onda_QSA_prefill, mesma onda)
 * @param o saída: na lane l, numeradores das cabeças Q da onda, linha por linha, nas dims 8l..8l+7
 * @param maximo_corrido saída: máximo em log2 da cabeça l % 16 na lane l
 * @param denominador_corrido saída: denominador da cabeça l % 16 na lane l
 * @param cauda destinos do tile da última parte (CaudaQSA), que a onda da parte anterior também calcula; SemCaudaQSA = não há
 * @return void
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Quando `KV_FP8 == false`, preserva literalmente cada instrução e ordem do caminho BF16 (δ = 0). Quando
 *   `KV_FP8 == true`, lê K/V em `uint2` (metade dos bytes DRAM), desempacota K para BF16 exato no WMMA aplicando
 *   `k_esc` uma única vez pós-WMMA via `ds_bpermute` e desquantiza V em `float[8]` no PV mantendo `0 B/lane` de spill.
 */
template <bool KV_FP8, int LINHAS, class Cauda = SemCaudaQSA>
__device__ __forceinline__ void atender_QSA_onda_prefill(const f3_qsahc::ParamAtencao& p,
    const uint16_t (*q_lds)[PASSO_Q_LDS_PREFILL], int parte, int g, const int (&m)[LINHAS],
    const InicioOndaQSA<LINHAS>& inicio,
    Vetor8FP32QSA (&o)[LINHAS * f3_qsahc::Q_POR_KV],
    float& maximo_corrido,
    float& denominador_corrido, Cauda&& cauda = {}) {
    using namespace f3_qsahc;
    constexpr bool COM_CAUDA = !std::is_same_v<std::remove_cv_t<std::remove_reference_t<Cauda>>, SemCaudaQSA>;
    constexpr int CABECAS = LINHAS * Q_POR_KV;
    const int lane = threadIdx.x & 31;
    const int T = inicio.maior;
    int contagem_coluna = inicio.T[0];
#pragma unroll
    for (int r = 1; r < LINHAS; ++r) contagem_coluna = (lane & 15) / Q_POR_KV >= r ? inicio.T[r] : contagem_coluna;
    const int tiles = (T + TILE - 1) / TILE;
    const int tile_ini = parte * p.tiles_por_parte;
    // Com a cauda, a onda da penúltima parte segue até o único tile da última
    const int tile_cauda = COM_CAUDA && parte == p.partes - 2 ? tile_ini + p.tiles_por_parte : -1;
    const int tile_fim = parte < p.partes ? min(tiles, tile_ini + p.tiles_por_parte + (tile_cauda >= 0)) : tile_ini;
    const int* tabela = p.tabela + m[0] * p.passo_tabela;
    const int* ids = p.ids + size_t(m[0]) * TOKENS_MAX;
    constexpr float escala = 1.4426950408889634f / 16.0f;
    maximo_corrido = -INFINITY;
    denominador_corrido = 0.0f;
#pragma unroll
    for (int h = 0; h < CABECAS; ++h) {
        o[h] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const int linha = lane & 15, metade = lane >> 4;
    const uint4* linha_q = reinterpret_cast<const uint4*>(&q_lds[linha][0]);
    const int indice_primeira = linha << 2, indice_segunda = (linha + 16) << 2;
    const uint32_t deslocamento_v = uint32_t(lane) * uint32_t(KV_FP8 ? sizeof(uint2) : sizeof(uint4));
    const auto carregar_linha_v = [&](const int base_tile, const int t, const uint32_t deslocamento) {
        ByteGlobalQSA* fila = prender_endereco_SGPR_QSA(
            (ByteGlobalQSA*)(p.cache_v + __builtin_amdgcn_readlane(base_tile, t)));
        const f3_qsahc::v4u bloco = *(BlocoGlobalQSA*)(fila + renovar_deslocamento_QSA(deslocamento, base_tile));
        return make_uint4(bloco.x, bloco.y, bloco.z, bloco.w);
    };
    const auto carregar_linha_v_fp8 = [&](const int base_tile, const int t, const uint32_t deslocamento) {
        const uint8_t* const cache_v_u8 = reinterpret_cast<const uint8_t*>(p.cache_v);
        ByteGlobalQSA* fila = prender_endereco_SGPR_QSA(
            (ByteGlobalQSA*)(cache_v_u8 + __builtin_amdgcn_readlane(base_tile, t)));
        const Vetor2U32QSA bloco = *(BlocoGlobalU2QSA*)(fila + deslocamento);
        return make_uint2(bloco.x, bloco.y);
    };
    int base = inicio.base;
    for (int tile = tile_ini; tile < tile_fim; ++tile) {
        const bool tem_proximo = tile + 1 < tile_fim;
        const int i_proximo = (tile + 1) * TILE + linha;
        const int tok_proximo = tem_proximo ? obter_posicao_QSA<LINHAS>(ids, i_proximo, T) : 0;
        v8f s = {};
        float k_esc_lane = 1.0f;
        float v_esc_lane = 1.0f;
        if constexpr (KV_FP8) {
            const uint8_t* const cache_k_u8 = reinterpret_cast<const uint8_t*>(p.cache_k);
            const uint2* __restrict__ linha_k_fp8 = reinterpret_cast<const uint2*>(cache_k_u8 + base);
            const int idx_esc = base >> 8;
            k_esc_lane = p.escala_k[idx_esc];
            v_esc_lane = p.escala_v[idx_esc];
            // Processa em 8 rajadas de 2 passos dc (4 VGPRs vivos por rajada) para garantir 0 spill em Flash-Next e Qwen4.
#pragma unroll
            for (int d0 = 0; d0 < DIM / 16; d0 += 2) {
                uint2 kb0 = linha_k_fp8[2 * d0 + metade];
                uint2 kb1 = linha_k_fp8[2 * (d0 + 1) + metade];
                asm("" : "+v"(kb0), "+v"(kb1));
                const uint2 kb[2] = {kb0, kb1};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int dc = d0 + r;
                    const uint2 km0 = make_uint2(
                        uint32_t(__builtin_amdgcn_ds_bpermute(indice_primeira, int(kb[r].x))),
                        uint32_t(__builtin_amdgcn_ds_bpermute(indice_primeira, int(kb[r].y))));
                    const uint2 km1 = make_uint2(
                        uint32_t(__builtin_amdgcn_ds_bpermute(indice_segunda, int(kb[r].x))),
                        uint32_t(__builtin_amdgcn_ds_bpermute(indice_segunda, int(kb[r].y))));
                    union { uint4 u[2]; v16s v; } a, b;
                    a.u[0] = fp8x8_para_bf16x8(km0);
                    a.u[1] = fp8x8_para_bf16x8(km1);
                    b.u[0] = linha_q[2 * dc];
                    b.u[1] = linha_q[2 * dc + 1];
                    s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
                }
            }
        } else {
            const v4u* __restrict__ linha_k = reinterpret_cast<const v4u*>(p.cache_k + base);
            v4u k_metade[LOTE_K_PREFILL];
#pragma unroll
            for (int d = 0; d < LOTE_K_PREFILL; ++d) k_metade[d] = linha_k[2 * d + metade];
            segurar_lote_K_QSA(k_metade);
#pragma unroll
            for (int dc = 0; dc < DIM / 16; ++dc) {
                union { uint4 u[2]; v16s v; } a, b;
                a.u[0] = buscar_lane_QSA(indice_primeira, k_metade[dc]);
                a.u[1] = buscar_lane_QSA(indice_segunda, k_metade[dc]);
                b.u[0] = linha_q[2 * dc];
                b.u[1] = linha_q[2 * dc + 1];
                s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
            }
        }
        uint4 v_bf16[LOTE_V_PREFILL];
        uint2 v_fp8_0 = {}, v_fp8_1 = {};
        const uint32_t deslocamento_tile = renovar_deslocamento_QSA(deslocamento_v, base);
        if constexpr (KV_FP8) {
            v_fp8_0 = carregar_linha_v_fp8(base, 0, deslocamento_tile);
            v_fp8_1 = carregar_linha_v_fp8(base, 1, deslocamento_tile);
        } else {
#pragma unroll
            for (int t = 0; t < LOTE_V_PREFILL; ++t) v_bf16[t] = carregar_linha_v(base, t, deslocamento_tile);
        }
        const int base_proximo = tem_proximo ? (slot_fisico(tabela, tok_proximo) * CAB_KV + g) * DIM : 0;
        // O tile da cauda abre uma parte nova: o máximo recomeça e o denominador dela é só a soma do tile
        const float maximo_parte = tile == tile_cauda ? -INFINITY : maximo_corrido;
        float prob[8];
        float maximo_local = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const bool valido = tile * TILE + 2 * v + metade < contagem_coluna;
            if constexpr (KV_FP8) {
                const float k_esc_tok = __int_as_float(
                    __builtin_amdgcn_ds_bpermute((2 * v + metade) << 2, __float_as_int(k_esc_lane)));
                prob[v] = valido ? s[v] * (k_esc_tok * escala) : -INFINITY;
            } else {
                prob[v] = valido ? s[v] * escala : -INFINITY;
            }
            maximo_local = fmaxf(maximo_local, prob[v]);
        }
        maximo_local = fmaxf(maximo_local, outra_linha16(maximo_local));
        const float maximo_novo = fmaxf(maximo_parte, maximo_local);
        const float alfa = exp2f(maximo_parte - maximo_novo);
        float soma = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            prob[v] = exp2f(prob[v] - maximo_novo);
            soma += prob[v];
        }
        soma += outra_linha16(soma);
        if constexpr (COM_CAUDA) {
            if (tile == tile_cauda) {
#pragma unroll
                for (int t = 0; t < TOKENS_CAUDA_QSA; ++t) {
                    if constexpr (KV_FP8) {
                        const uint2 bits = t == 0 ? v_fp8_0 : t == 1 ? v_fp8_1 : carregar_linha_v_fp8(base, t, deslocamento_tile);
                        float x[8];
                        fp8x8_para_f32_escalado(bits, __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v_esc_lane), t)), x);
                        cauda.area->valores[t][lane][0] = make_float4(x[0], x[1], x[2], x[3]);
                        cauda.area->valores[t][lane][1] = make_float4(x[4], x[5], x[6], x[7]);
                    } else {
                        cauda.area->valores[t][lane][0] = t < LOTE_V_PREFILL ? v_bf16[t % LOTE_V_PREFILL]
                                                                             : carregar_linha_v(base, t, deslocamento_tile);
                    }
                }
                if (linha < CABECAS) {
                    cauda.area->probabilidades[metade][linha] = prob[0];
                    if (!metade) {
                        cauda.area->probabilidades[2][linha] = prob[1];
                        cauda.maximos[linha] = maximo_novo;
                        cauda.denominadores[linha] = soma;
                    }
                }
                break;
            }
        }
        denominador_corrido = denominador_corrido * alfa + soma;
        maximo_corrido = maximo_novo;
#pragma unroll
        for (int h = 0; h < CABECAS; ++h) {
            const float a_h = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(alfa), h));
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] *= a_h;
            asm volatile("" : "+v"(o[h]));
        }
        if constexpr (KV_FP8) {
#pragma unroll
            for (int tk = 0; tk < TILE; ++tk) {
                const float v_esc = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v_esc_lane), tk));
                float vf_escalar[8];
                fp8x8_para_f32_escalado((tk & 1) ? v_fp8_1 : v_fp8_0, v_esc, vf_escalar);
                if (tk + LOTE_V_PREFILL < TILE) {
                    const uint2 prox_v = carregar_linha_v_fp8(base, tk + LOTE_V_PREFILL, deslocamento_tile);
                    if (tk & 1) v_fp8_1 = prox_v;
                    else v_fp8_0 = prox_v;
                }
                Vetor8FP32QSA vf = {vf_escalar[0], vf_escalar[1], vf_escalar[2], vf_escalar[3],
                                    vf_escalar[4], vf_escalar[5], vf_escalar[6], vf_escalar[7]};
                asm volatile("" : "+v"(vf));
                const float prob_tk = prob[tk >> 1];
                const int baseViaProbabilidade = 16 * (tk & 1);
#pragma unroll
                for (int h = 0; h < CABECAS; ++h) {
                    const float ph = __int_as_float(__builtin_amdgcn_readlane(
                        __float_as_int(prob_tk), baseViaProbabilidade + h));
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        o[h][j] = fmaf(ph, vf[j], o[h][j]);
                        o[h][j + 1] = fmaf(ph, vf[j + 1], o[h][j + 1]);
                    }
                }
            }
        } else {
            /**
             * Lê a probabilidade de um token para uma cabeça da onda.
             * @param tk token do tile
             * @param h cabeça da onda
             * @return P em registrador escalar
             * @throws Nenhuma.
             */
            const auto ler_probabilidade = [&](int tk, int h) __attribute__((always_inline)) {
                return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(prob[tk / 2]), 16 * (tk % 2) + h));
            };
            somar_valores_QSA<TILE, CABECAS>(
                v_bf16, ler_probabilidade, [&](int tk) { return carregar_linha_v(base, tk, deslocamento_tile); },
                [&](int, int h) -> Vetor8FP32QSA& { return o[h]; });
        }
        base = base_proximo;
    }
}

/** Grupos de quatro tokens por parte cheia da atenção fundida. */
constexpr int GRUPOS_PARTE_QSA = f3_qsahc::GRUPOS_ORCAMENTO / 8;
/** Grupos de quatro tokens por tile. */
constexpr int GRUPOS_TILE_QSA = f3_qsahc::TILE / f3_qsahc::COMPRESSAO;
/**
 * Grupos por linha no anel de notas do par com seleção, 256 B de LDS cada um por onda. Quanto maior, menos vezes a linha adiantada
 * espera e um grupo comum é calculado de novo. Com 16, o CTA ocupa 42 KiB e cabem três por WGP.
 */
constexpr int GRUPOS_ANEL_QSA = 16;
/** @llmdoc Cauda das duas linhas do par, em registradores: só existe depois do laço de tiles, quando há registradores livres. */
struct CaudaParQSA {
    float prob[4];                        ///< tokens 2v + metade: v = 0, 1 da primeira linha e 2, 3 da segunda
    uint4 valores[2][TOKENS_CAUDA_QSA];   ///< V da lane em BF16, por linha e token
};

/** Passos de K em voo na consulta do par: os 16 de uma vez não cabem em registradores com 16 cabeças acumuladas. */
constexpr int LOTE_K_PAR_QSA = 8;

/** @llmdoc Um tile da consulta por chave do par: quatro grupos da união das duas listas, valores uniformes na onda. */
struct TileParQSA {
    int grupo[GRUPOS_TILE_QSA];     ///< grupo de quatro tokens
    int vaga[2][GRUPOS_TILE_QSA];   ///< vaga do grupo no anel de cada linha; negativa = a linha não o usa agora
    int feitos[2];                  ///< grupos de cada linha com nota depois deste tile
};

/**
 * Softmax online de uma parte cheia de duas linhas M vizinhas com listas próprias, numa onda.
 * @param p parâmetros da faixa (cache BF16)
 * @param q_lds Q das duas linhas na LDS, uma nas colunas 0..7 e a outra nas 8..15 do WMMA
 * @param notas anel desta onda na LDS: [vaga][lane], os dois tokens do grupo que a lane guarda
 * @param cauda saída: probabilidades e V do tile da cauda das duas linhas; só a onda da última parte cheia grava
 * @param maximos_cauda máximos da última parte, por cabeça da onda
 * @param denominadores_cauda denominadores da última parte, por cabeça da onda
 * @param parte parte cheia da onda
 * @param g cabeça KV
 * @param m as duas linhas, locais da janela
 * @param T contagem de cada linha, pelo menos ORCAMENTO
 * @param o saída: na lane l, numeradores das 16 cabeças da onda, linha por linha, nas dims 8l..8l+7
 * @param maximo_corrido saída: máximo em log2 da cabeça l % 16
 * @param denominador_corrido saída: denominador da cabeça l % 16
 * @return void
 * @throws Nenhuma; o executor só usa a rota com mais de ORCAMENTO tokens de contexto.
 * @llmdoc Linhas vizinhas repetem a maior parte dos grupos. A consulta por chave anda pela união das duas listas, quatro grupos por
 *   vez, com as 16 colunas do WMMA cheias, e guarda a nota de cada (token, cabeça) no anel da linha que usa o grupo. O softmax e
 *   o produto P·V do tile k andam quando as duas linhas têm as notas dos seus quatro grupos, com o tile k de cada lista.
 *   Contrato de bits: a nota de um token para uma cabeça é a mesma cadeia de 16 WMMAs, que não depende dos outros tokens do tile
 *   nem das outras colunas. Cada linha mantém os seus tiles, na ordem da lista, com as expressões de atender_QSA_onda_prefill.
 *   A linha adiantada em GRUPOS_ANEL_QSA grupos sobre o tile corrente espera; se o grupo adiado era comum, ele é calculado de
 *   novo para ela. Por isso nenhuma vaga é regravada antes de lida.
 */
__device__ __forceinline__ void atender_QSA_par_prefill(const f3_qsahc::ParamAtencao& p,
    const uint16_t (*q_lds)[PASSO_Q_LDS_PREFILL], float2 (*notas)[32], CaudaParQSA& cauda,
    float* maximos_cauda, float* denominadores_cauda, int parte, int g, const int (&m)[2], const int (&T)[2],
    Vetor8FP32QSA (&o)[2 * f3_qsahc::Q_POR_KV], float& maximo_corrido, float& denominador_corrido) {
    using namespace f3_qsahc;
    constexpr int CABECAS = 2 * Q_POR_KV, SEM_GRUPO = 0x7fffffff;
    constexpr float escala = 1.4426950408889634f / 16.0f;
    const int lane = threadIdx.x & 31, linha = lane & 15, metade = lane >> 4;
    const bool segunda = linha >= Q_POR_KV;  // a lane guarda uma cabeça da segunda linha M
    const uint4* linha_q = reinterpret_cast<const uint4*>(&q_lds[linha][0]);
    const int indice_primeira = linha << 2, indice_segunda = (linha + 16) << 2;
    const uint32_t deslocamento_v = uint32_t(lane) * uint32_t(sizeof(uint4));
    const int* const tabela = p.tabela;
    const int* const lista[2] = {p.ids + size_t(m[0]) * TOKENS_MAX, p.ids + size_t(m[1]) * TOKENS_MAX};
    maximo_corrido = -INFINITY;
    denominador_corrido = 0.0f;
#pragma unroll
    for (int h = 0; h < CABECAS; ++h) o[h] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int grupos[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            grupos[r][i] = lista[r][(parte * GRUPOS_PARTE_QSA + 32 * i + lane) * COMPRESSAO] / COMPRESSAO;
    int feitos[2] = {0, 0};
    /**
     * Escolhe os quatro grupos seguintes da união das listas.
     * @param tile saída, uniforme na onda
     * @return void
     * @throws Nenhuma.
     */
    const auto planejar = [&](TileParQSA& tile) __attribute__((always_inline)) {
        const int teto = min(GRUPOS_PARTE_QSA, (min(feitos[0], feitos[1]) & -GRUPOS_TILE_QSA) + GRUPOS_ANEL_QSA);
#pragma unroll
        for (int j = 0; j < GRUPOS_TILE_QSA; ++j) {
            int candidato[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int baixo = __builtin_amdgcn_readlane(grupos[r][0], feitos[r] & 31);
                const int alto = __builtin_amdgcn_readlane(grupos[r][1], feitos[r] & 31);
                candidato[r] = feitos[r] >= teto ? SEM_GRUPO : feitos[r] < 32 ? baixo : alto;
            }
            const int menor = min(candidato[0], candidato[1]);
            tile.grupo[j] = menor == SEM_GRUPO ? tile.grupo[0] : menor;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const bool leva = menor != SEM_GRUPO && candidato[r] == menor;
                tile.vaga[r][j] = leva ? feitos[r] % GRUPOS_ANEL_QSA : -1;
                feitos[r] += leva;
            }
        }
        tile.feitos[0] = feitos[0];
        tile.feitos[1] = feitos[1];
    };
    /** @param posicao posição lógica do token da lane @return elemento de K e V do token @throws Nenhuma. */
    const auto enderecar = [&](int posicao) { return (slot_fisico(tabela, posicao) * CAB_KV + g) * DIM; };
    /** @param tile tile planejado @return posição lógica do token da lane na consulta @throws Nenhuma. */
    const auto posicionar = [&](const TileParQSA& tile) {
        const int j = linha / COMPRESSAO;
        const int grupo = j == 0 ? tile.grupo[0] : j == 1 ? tile.grupo[1] : j == 2 ? tile.grupo[2] : tile.grupo[3];
        return grupo * COMPRESSAO + linha % COMPRESSAO;
    };
    /** @param base elemento de K do token da lane @return notas dos 16 tokens com as 16 cabeças @throws Nenhuma. */
    const auto consultar = [&](int base) __attribute__((always_inline)) {
        const v4u* __restrict__ linha_k = reinterpret_cast<const v4u*>(p.cache_k + base);
        v8f s = {};
        v4u k_metade[LOTE_K_PAR_QSA];
#pragma unroll
        for (int d = 0; d < LOTE_K_PAR_QSA; ++d) k_metade[d] = linha_k[2 * d + metade];
#pragma unroll
        for (int dc0 = 0; dc0 < DIM / 16; ++dc0) {
            const int dc = dc0 % LOTE_K_PAR_QSA;
            const v4u k_passo = k_metade[dc];
            if (dc0 + LOTE_K_PAR_QSA < DIM / 16) k_metade[dc] = linha_k[2 * (dc0 + LOTE_K_PAR_QSA) + metade];
            __builtin_amdgcn_sched_barrier(0);
            union { uint4 u[2]; v16s v; } a, b;
            a.u[0] = buscar_lane_QSA(indice_primeira, k_passo);
            a.u[1] = buscar_lane_QSA(indice_segunda, k_passo);
            b.u[0] = linha_q[2 * dc0];
            b.u[1] = linha_q[2 * dc0 + 1];
            s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, s);
        }
        return s;
    };
    /** @param base_tile bases dos tokens @param t lane do token @return 16 bytes de V da lane @throws Nenhuma. */
    const auto carregar_linha_v = [&](const int base_tile, const int t) __attribute__((always_inline)) {
        ByteGlobalQSA* fila = prender_endereco_SGPR_QSA((ByteGlobalQSA*)(p.cache_v + __builtin_amdgcn_readlane(base_tile, t)));
        const v4u bloco = *(BlocoGlobalQSA*)(fila + renovar_deslocamento_QSA(deslocamento_v, base_tile));
        return make_uint4(bloco.x, bloco.y, bloco.z, bloco.w);
    };
    /** @param k tile das listas @return base do token da lane: os 16 da primeira linha nas lanes 0..15, os da segunda nas demais @throws Nenhuma. */
    const auto enderecar_valores = [&](int k) {
        const int i = (parte * GRUPOS_PARTE_QSA * COMPRESSAO) + k * TILE + linha;
        return enderecar(metade ? lista[1][i] : lista[0][i]);
    };

    constexpr int TILES = GRUPOS_PARTE_QSA / GRUPOS_TILE_QSA;
    TileParQSA atual{}, proximo{};
    planejar(atual);
    int base = enderecar(posicionar(atual)), base_v = enderecar_valores(0), com_nota[2] = {0, 0};
    for (int k = 0; k < TILES; ++k) {
        while (min(com_nota[0], com_nota[1]) < (k + 1) * GRUPOS_TILE_QSA) {
            const bool tem_proximo = min(atual.feitos[0], atual.feitos[1]) < GRUPOS_PARTE_QSA;
            if (tem_proximo) planejar(proximo);
            const int base_proxima = tem_proximo ? enderecar(posicionar(proximo)) : 0;
            const v8f s = consultar(base);
#pragma unroll
            for (int j = 0; j < GRUPOS_TILE_QSA; ++j) {
                const int vaga = segunda ? atual.vaga[1][j] : atual.vaga[0][j];
                if (vaga >= 0) notas[vaga][lane] = make_float2(s[2 * j], s[2 * j + 1]);
            }
            com_nota[0] = atual.feitos[0];
            com_nota[1] = atual.feitos[1];
            atual = proximo;
            base = base_proxima;
        }
        float prob[8];
        float maximo_local = -INFINITY;
#pragma unroll
        for (int j = 0; j < GRUPOS_TILE_QSA; ++j) {
            const float2 nota = notas[(k * GRUPOS_TILE_QSA + j) % GRUPOS_ANEL_QSA][lane];
            prob[2 * j] = nota.x * escala;
            prob[2 * j + 1] = nota.y * escala;
            // O produto arredonda sozinho, como na primitiva: sem isto o compilador o funde com a subtração do máximo
            asm("" : "+v"(prob[2 * j]), "+v"(prob[2 * j + 1]));
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) maximo_local = fmaxf(maximo_local, prob[v]);
        uint4 v_bf16[LOTE_V_PREFILL];
#pragma unroll
        for (int t = 0; t < LOTE_V_PREFILL; ++t) v_bf16[t] = carregar_linha_v(base_v, t);
        const int base_v_proxima = k + 1 < TILES ? enderecar_valores(k + 1) : 0;
        maximo_local = fmaxf(maximo_local, outra_linha16(maximo_local));
        const float maximo_novo = fmaxf(maximo_corrido, maximo_local);
        const float alfa = exp2f(maximo_corrido - maximo_novo);
        float soma = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            prob[v] = exp2f(prob[v] - maximo_novo);
            soma += prob[v];
        }
        soma += outra_linha16(soma);
        denominador_corrido = denominador_corrido * alfa + soma;
        maximo_corrido = maximo_novo;
#pragma unroll
        for (int h = 0; h < CABECAS; ++h) {
            const float a_h = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(alfa), h));
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] *= a_h;
            asm volatile("" : "+v"(o[h]));
        }
        /** @param w token: 0..15 da primeira linha, 16..31 da segunda @param h cabeça da linha dele @return P em registrador escalar @throws Nenhuma. */
        const auto ler_probabilidade = [&](int w, int h) __attribute__((always_inline)) {
            const int t = w % TILE, r = w / TILE;
            return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(prob[t / 2]), 16 * (t % 2) + r * Q_POR_KV + h));
        };
        somar_valores_QSA<2 * TILE, Q_POR_KV>(
            v_bf16, ler_probabilidade, [&](int w) { return carregar_linha_v(base_v, w); },
            [&](int w, int h) -> Vetor8FP32QSA& { return o[w / TILE * Q_POR_KV + h]; });
        base_v = base_v_proxima;
    }
    if (parte != p.partes - 2 || max(T[0], T[1]) <= ORCAMENTO) return;
    // Cauda: os tokens 0..3 do tile são da primeira linha e os 4..7 da segunda; os demais e os que faltam têm P = 0
    const int r_token = linha / COMPRESSAO, t_token = linha % COMPRESSAO;
    const bool existe = r_token < 2 && t_token < (r_token == 1 ? T[1] : T[0]) - ORCAMENTO;
    const int base_cauda = enderecar(existe ? (r_token == 1 ? lista[1] : lista[0])[ORCAMENTO + t_token] : lista[0][0]);
    const v8f s = consultar(base_cauda);
    const int tokens_coluna = (segunda ? T[1] : T[0]) - ORCAMENTO;
    float (&prob)[4] = cauda.prob;
    float maximo = -INFINITY;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const bool valido = (v >= 2) == segunda && 2 * (v % 2) + metade < tokens_coluna;
        prob[v] = valido ? s[v] * escala : -INFINITY;
        maximo = fmaxf(maximo, prob[v]);
    }
    maximo = fmaxf(maximo, outra_linha16(maximo));
    float soma = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        prob[v] = exp2f(prob[v] - maximo);
        soma += prob[v];
    }
    soma += outra_linha16(soma);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TOKENS_CAUDA_QSA; ++t)
            cauda.valores[r][t] = carregar_linha_v(base_cauda, r * COMPRESSAO + t);
    if (!metade) {
        maximos_cauda[linha] = maximo;
        denominadores_cauda[linha] = soma;
    }
}

/**
 * Atenção parcial do prefill com parciais globais: uma onda por (parte, cabeça KV, linha M), grade
 * (⌈partes/4⌉, 2, M) × 128.
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in FP8 E4M3FN
 * @param p parâmetros da janela (os mesmos de f3_qsahc::qsa_atencao_parcial)
 * @return void
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Caminho de quatro etapas por janela, usado pelos blocos com mais de PARTES_FUNDIDA partes (até 32
 *   tokens), em que a parcial vai pela memória global até f3_qsahc::qsa_combinar.
 *   Laço de tiles em atender_QSA_onda_prefill<KV_FP8>; toda parte < p.partes grava, mesmo sem tile. A LDS contém somente Q com passo PASSO_Q_LDS_PREFILL;
 *   as probabilidades FP32 circulam entre vias da própria onda por readlane.
 */
template <bool KV_FP8 = false>
static __global__ __launch_bounds__(32 * ONDAS_ATENCAO_PREFILL)
    __attribute__((amdgpu_waves_per_eu(8, 8))) void atender_QSA_parcial_prefill(
    const f3_qsahc::ParamAtencao p) {
    using namespace f3_qsahc;
    __shared__ __attribute__((aligned(16))) uint16_t q_lds[TILE][PASSO_Q_LDS_PREFILL];
    const int lane = threadIdx.x & 31, onda = threadIdx.x >> 5;
    const int g = blockIdx.y, m = blockIdx.z;
    const int linha_m[1] = {m};
    const int parte = blockIdx.x * ONDAS_ATENCAO_PREFILL + onda;
    const InicioOndaQSA<1> inicio = copiar_q_iniciar_onda_QSA_prefill<1>(p, q_lds, parte, g, linha_m);
    __syncthreads();
    Vetor8FP32QSA o[Q_POR_KV];
    float maximo_corrido, denominador_corrido;
    atender_QSA_onda_prefill<KV_FP8, 1>(p, q_lds, parte, g, linha_m, inicio, o, maximo_corrido,
                                        denominador_corrido);
    if (parte < p.partes) {
        const size_t base_parte = (size_t(m) * CAB_KV + g) * p.partes + parte;
        float4* destino = reinterpret_cast<float4*>(p.parc_o + base_parte * Q_POR_KV * DIM);
#pragma unroll
        for (int h = 0; h < Q_POR_KV; ++h) {
            destino[(h * DIM + lane * 8) / 4] = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            destino[(h * DIM + lane * 8) / 4 + 1] = make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        }
        if (lane < Q_POR_KV) {
            p.parc_ml[(base_parte * Q_POR_KV + lane) * 2] = maximo_corrido;
            p.parc_ml[(base_parte * Q_POR_KV + lane) * 2 + 1] = denominador_corrido;
        }
    }
}

/** Partes cheias da atenção fundida, uma onda cada: 16 tiles de 16 tokens cobrem os 2.048 do orçamento. */
constexpr int PARTES_CHEIAS_FUNDIDA = 8;
/** Tiles por parte da atenção fundida. */
constexpr int TILES_PARTE_FUNDIDA = f3_qsahc::ORCAMENTO / (PARTES_CHEIAS_FUNDIDA * f3_qsahc::TILE);
/** p.partes da atenção fundida: as cheias e a da cauda causal, que tem um tile só. */
constexpr int PARTES_FUNDIDA = PARTES_CHEIAS_FUNDIDA + 1;
/** Cabeças Q do grupo combinadas por rodada da atenção fundida: 2 × 9 partes × 256 dims × 4 B = 18 KB de LDS. */
constexpr int CABECAS_RODADA_FUNDIDA = 2;
static_assert(f3_qsahc::Q_POR_KV % CABECAS_RODADA_FUNDIDA == 0, "whole rounds of Q heads");
/** Gates de cada rodada da combinação pedidos por thread logo depois do laço de tiles: cobrem CTAs de ≥ 8 ondas
 *  (2·256 saídas por rodada); CTAs de 4 ondas leem os demais na rodada. São 2 registradores por rodada. */
constexpr int GATES_ANTECIPADOS_FUNDIDA = 2;
static_assert(f3_qsahc::CAB_KV * f3_qsahc::Q_POR_KV == f3_qsahc::CAB_Q, "one CTA per KV head covers all the Q heads");

/**
 * Barreira do CTA que ordena só a LDS: as escritas e leituras de LDS de cada onda antes dela ficam visíveis/concluídas
 * para todas as ondas do CTA depois dela.
 * @return void
 * @throws Nenhuma.
 * @llmdoc Cerca de liberação de escopo workgroup só no espaço local (s_waitcnt lgkmcnt(0)), s_barrier e cerca de
 *   aquisição só local. Diferente do __syncthreads, não espera cargas globais pendentes (vmcnt) nem gravações globais
 *   (vscnt) e não invalida a L0: serve só onde as ondas trocam dados apenas pela LDS. Toda onda do CTA tem de
 *   chegar a ela (mesmas regras do __syncthreads).
 */
__device__ __forceinline__ void sincronizar_CTA_LDS() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/**
 * @llmdoc LDS reaproveitada da atenção fundida: Q durante os tiles, numeradores da rodada na combinação.
 * @tparam PARTES partes que o CTA combina; a área acompanha, e mais CTAs cabem no WGP
 */
template <int PARTES, bool PAR>
union AreaAtencaoFundidaQSA {
    /** @llmdoc Fase dos tiles: Q de (m, g) em BF16 com passo PASSO_Q_LDS_PREFILL.
     *  As probabilidades pertencem aos registradores de cada onda, sem área compartilhada. */
    struct {
        uint16_t q[f3_qsahc::TILE][PASSO_Q_LDS_PREFILL];
        /// Anel de notas de cada onda no par com seleção: [onda][vaga][lane]
        float2 notas[PAR ? 8 : 1][PAR ? GRUPOS_ANEL_QSA : 1][PAR ? 32 : 1];
    } atencao;
    /** @llmdoc Fase da combinação: O das partes ativas para as cabeças da rodada, [cabeça][parte][dim] FP32. */
    float numeradores[CABECAS_RODADA_FUNDIDA][PARTES][f3_qsahc::DIM];
};

/**
 * @llmdoc Ondas por SIMD da atenção fundida, mínimo e máximo do amdgpu_waves_per_eu: 10 ondas = até 144 VGPRs no Qwen4,
 *   e 9 = até 168 no Flash, que tem 12 cabeças Q por cabeça KV. Só o alocador e o escalonador mudam: mesmas operações.
 */
constexpr int ONDAS_SIMD_ATENCAO_FUNDIDA_QSA = f3_qsahc::Q_POR_KV > 8 ? 9 : 10;
/** @llmdoc Ondas por SIMD da mesma atenção com LINHAS_DENSAS_QSA linhas por onda: 7 ondas = até 212 VGPRs. */
constexpr int ONDAS_SIMD_ATENCAO_DENSA_QSA = 7;
/** @llmdoc Ondas por SIMD do par com seleção: a LDS só deixa três CTAs por WGP, então 6 ondas, com até 252 VGPRs. */
constexpr int ONDAS_SIMD_ATENCAO_PAR_QSA = 6;
/** @llmdoc Ondas por SIMD de uma instância da atenção fundida. */
template <int LINHAS, int PARTES>
constexpr int ONDAS_SIMD_QSA = LINHAS == 1 ? ONDAS_SIMD_ATENCAO_FUNDIDA_QSA
    : PARTES == PARTES_FUNDIDA ? ONDAS_SIMD_ATENCAO_PAR_QSA : ONDAS_SIMD_ATENCAO_DENSA_QSA;
/**
 * Atenção do prefill fundida à combinação: um CTA por (cabeça KV, LINHAS linhas M) com uma onda por parte cheia, grade
 * (2, ⌈linhas/LINHAS⌉) × 32·ondas; grava y (BF16, entrada do o_proj) sem parciais globais.
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in FP8 E4M3FN
 * @tparam LINHAS linhas M por onda: 1, ou LINHAS_DENSAS_QSA no trecho denso e, com K e V em BF16, também no trecho com seleção
 * @tparam PARTES partes combinadas: PARTES_CURTAS_FUNDIDA, PARTES_CHEIAS_FUNDIDA ou, com a cauda, PARTES_FUNDIDA
 * @param p parâmetros da faixa de linhas (q, entrada, y, ids e contagem já deslocados à primeira linha da faixa;
 *   parc_o/parc_ml não são lidos nem gravados)
 * @param linhas linhas M reais da faixa
 * @return void
 * @throws Nenhuma; HOST exige p.partes = PARTES_FUNDIDA, TILES_PARTE_FUNDIDA tiles por parte e PARTES ≥ partes ativas de
 *   toda linha da faixa (partes_atencao_fundida), com min(PARTES, PARTES_CHEIAS_FUNDIDA) ondas.
 * @llmdoc Contrato de bits: a onda q faz o laço de atender_QSA_onda_prefill da parte q (o mesmo código inline
 *   da cadeia de quatro etapas) e, em vez de gravar a parcial FP32 na memória global, entrega-a pela LDS sem
 *   conversão. A parte da cauda, de um tile só, é da onda da última parte cheia, que refaz os numeradores dela a cada rodada
 *   com o P e o V guardados na LDS. A combinação refaz literalmente f3_qsahc::qsa_combinar_cabeca<256> para as cabeças do grupo:
 *   ativas = min(partes, ⌈⌈T/16⌉/tiles_por_parte⌉); máximo global por fmaxf na ordem q = 0..ativas−1 a partir de
 *   −inf; peso exp2f(m_q − máximo); denominador = soma_wave32 de w·l na lane q (0·0 nas lanes ≥ ativas, o mesmo
 *   leiaute da onda virtual 0 da primitiva) somado a 0.0f e às 7 ondas virtuais nulas na ordem 0..7; numerador por
 *   fmaf na ordem q = 0..ativas−1 a partir de 0; y = bf16((num/den)·(1/(1+expf(−gate)))). Partes sem tile não
 *   entram, como na primitiva. Balanceio causal: o HOST separa as linhas em faixas de mesmo número de
 *   partes (partes_atencao_fundida) e, dentro da faixa, blockIdx.y = 0 é a última linha (maior contagem), então os
 *   CTAs mais longos despacham primeiro e a cauda do lançamento fica com as linhas curtas; o mapeamento não toca
 *   a aritmética. LDS: união de Q com passo PASSO_Q_LDS_PREFILL e dos numeradores de uma rodada (2 KB por parte), mais
 *   máximos, denominadores, pesos e a área da cauda: de 9 a 21 KB por CTA. VGPRs: os da atender_QSA_onda_prefill (o[], lotes
 *   de K e V); a combinação reaproveita o[] já vivo, com as rodadas desenroladas para o[] ficar em registradores.
 *   Ordem das cargas, sem mudar valores: Q e a cadeia contagem → ids → tabela saem antes da barreira da cópia
 *   (copiar_q_iniciar_onda_QSA_prefill), e os gates das rodadas (até GATES_ANTECIPADOS_FUNDIDA por thread e
 *   rodada) logo depois do laço de tiles, em vez de uma ida à memória por rodada entre as barreiras.
 *   Depois do laço de tiles as ondas só trocam dados pela LDS, então as barreiras da combinação são
 *   sincronizar_CTA_LDS: a última onda a terminar o laço não espera os próprios gates antes da barreira, e o fim de
 *   cada rodada não espera a gravação de y. Os laços sobre as partes (máximo global, numerador) leem as
 *   PARTES posições da LDS de uma vez e descartam por seleção os passos q ≥ ativas.
 */
template <bool KV_FP8, int LINHAS, int PARTES>
static __global__ __launch_bounds__(32 * (PARTES < PARTES_CHEIAS_FUNDIDA ? PARTES : PARTES_CHEIAS_FUNDIDA))
    __attribute__((amdgpu_waves_per_eu(ONDAS_SIMD_QSA<LINHAS, PARTES>, ONDAS_SIMD_QSA<LINHAS, PARTES>)))
    void atender_combinar_QSA_prefill(const f3_qsahc::ParamAtencao p, uint32_t linhas) {
    using namespace f3_qsahc;
    constexpr int CABECAS = LINHAS * Q_POR_KV;
    constexpr bool COM_CAUDA = PARTES == PARTES_FUNDIDA;
    constexpr bool PAR = COM_CAUDA && LINHAS > 1;  // duas linhas com listas próprias
    static_assert(!PAR || (!KV_FP8 && LINHAS == 2), "the selected pair reads BF16 caches");
    __shared__ __attribute__((aligned(16))) AreaAtencaoFundidaQSA<PARTES, PAR> area;
    __shared__ float maximos[PARTES][CABECAS];
    __shared__ float denominadores[PARTES][CABECAS];
    __shared__ float pesos[CABECAS][PARTES];
    __shared__ float denominadores_finais[CABECAS];
    const int lane = threadIdx.x & 31, onda = threadIdx.x >> 5, ondas = int(blockDim.x >> 5);
    const int g = blockIdx.x;
    const int primeira = max(0, int(linhas) - LINHAS * (1 + int(blockIdx.y)));
    int m[LINHAS];
#pragma unroll
    for (int r = 0; r < LINHAS; ++r) m[r] = min(primeira + r, int(linhas) - 1);
    const InicioOndaQSA<LINHAS> inicio = copiar_q_iniciar_onda_QSA_prefill<LINHAS>(p, area.atencao.q, onda, g, m);
    __syncthreads();
    Vetor8FP32QSA o[CABECAS];
    float maximo_corrido, denominador_corrido;
    __shared__ __attribute__((aligned(16))) std::conditional_t<COM_CAUDA && !PAR, AreaCaudaQSA<KV_FP8>, uint4> area_cauda;
    std::conditional_t<PAR, CaudaParQSA, SemCaudaQSA> cauda_par;
    if constexpr (PAR)
        atender_QSA_par_prefill(p, area.atencao.q, area.atencao.notas[onda], cauda_par, maximos[PARTES_CHEIAS_FUNDIDA],
                                denominadores[PARTES_CHEIAS_FUNDIDA], onda, g, m, inicio.T, o, maximo_corrido, denominador_corrido);
    else if constexpr (COM_CAUDA)
        atender_QSA_onda_prefill<KV_FP8, LINHAS>(
            p, area.atencao.q, onda, g, m, inicio, o, maximo_corrido, denominador_corrido,
            CaudaQSA<KV_FP8>{&area_cauda, maximos[PARTES_CHEIAS_FUNDIDA], denominadores[PARTES_CHEIAS_FUNDIDA]});
    else
        atender_QSA_onda_prefill<KV_FP8, LINHAS>(p, area.atencao.q, onda, g, m, inicio, o, maximo_corrido,
                                                 denominador_corrido);
    constexpr int RODADAS = CABECAS / CABECAS_RODADA_FUNDIDA, SAIDAS_RODADA = CABECAS_RODADA_FUNDIDA * DIM;
    float gates[RODADAS][GATES_ANTECIPADOS_FUNDIDA];
#pragma unroll
    for (int r = 0; r < RODADAS; ++r)
#pragma unroll
        for (int j = 0; j < GATES_ANTECIPADOS_FUNDIDA; ++j) {
            const int i = int(threadIdx.x) + j * int(blockDim.x);
            if (i < SAIDAS_RODADA) {
                const int c = i / DIM, d = i % DIM, hl = r * CABECAS_RODADA_FUNDIDA + c;
                gates[r][j] = p.entrada[size_t(m[r * CABECAS_RODADA_FUNDIDA / Q_POR_KV]) * LINHAS_ENTRADA +
                                        (g * Q_POR_KV + hl % Q_POR_KV) * 2 * DIM + DIM + d];
            }
        }
    int ativas_linha[LINHAS];
#pragma unroll
    for (int r = 0; r < LINHAS; ++r)
        ativas_linha[r] = min(p.partes, ((inicio.T[r] + TILE - 1) / TILE + p.tiles_por_parte - 1) / p.tiles_por_parte);
    if (onda < ativas_linha[LINHAS - 1] && lane < CABECAS) {
        maximos[onda][lane] = maximo_corrido;
        denominadores[onda][lane] = denominador_corrido;
    }
    // Só a onda da última parte cheia tem a cauda, e só na linha com mais de ORCAMENTO tokens
    const bool tem_cauda = COM_CAUDA && onda == PARTES_CHEIAS_FUNDIDA - 1 && inicio.maior > ORCAMENTO;
    sincronizar_CTA_LDS();
    for (int hl = onda; hl < CABECAS; hl += ondas) {
        int ativas = ativas_linha[0];
#pragma unroll
        for (int r = 1; r < LINHAS; ++r) ativas = hl / Q_POR_KV >= r ? ativas_linha[r] : ativas;
        float maximos_partes[PARTES];
#pragma unroll
        for (int q = 0; q < PARTES; ++q) maximos_partes[q] = maximos[q][hl];
        float maximo_global = -INFINITY;
#pragma unroll
        for (int q = 0; q < PARTES; ++q)
            maximo_global = q < ativas ? fmaxf(maximo_global, maximos_partes[q]) : maximo_global;
        const int parte_lane = lane < ativas ? lane : 0;
        const float peso = lane < ativas ? exp2f(maximos[parte_lane][hl] - maximo_global) : 0.0f;
        const float denominador_parte = lane < ativas ? denominadores[parte_lane][hl] : 0.0f;
        const float soma_onda0 = soma_wave32(peso * denominador_parte);
        if (lane < ativas) pesos[hl][lane] = peso;
        if (lane == 0) {
            // as ondas virtuais 1..7 da primitiva só têm lanes ≥ 32 > ativas: soma +0
            float denominador = 0.0f;
            denominador += soma_onda0;
#pragma unroll
            for (int i = 1; i < 8; ++i) denominador += 0.0f;
            denominadores_finais[hl] = denominador;
        }
    }
    sincronizar_CTA_LDS();
#pragma unroll
    for (int h0 = 0; h0 < CABECAS; h0 += CABECAS_RODADA_FUNDIDA) {
        const int linha_m = m[h0 / Q_POR_KV], ativas = ativas_linha[h0 / Q_POR_KV];
        const int cabeca = g * Q_POR_KV + h0 % Q_POR_KV;
        if (onda < ativas) {
#pragma unroll
            for (int c = 0; c < CABECAS_RODADA_FUNDIDA; ++c) {
                float4* destino = reinterpret_cast<float4*>(&area.numeradores[c][onda][lane * 8]);
                destino[0] = make_float4(o[h0 + c][0], o[h0 + c][1], o[h0 + c][2], o[h0 + c][3]);
                destino[1] = make_float4(o[h0 + c][4], o[h0 + c][5], o[h0 + c][6], o[h0 + c][7]);
            }
        }
        if constexpr (COM_CAUDA) {
            if (tem_cauda) {
#pragma unroll
                for (int c = 0; c < CABECAS_RODADA_FUNDIDA; ++c) {
                    float soma[8] = {};
#pragma unroll
                    for (int t = 0; t < TOKENS_CAUDA_QSA; ++t) {
                        float ph;
                        float x[8];
                        if constexpr (PAR) {
                            constexpr int TOKENS_METADE = 2;
                            const int r = h0 / Q_POR_KV;
                            ph = __int_as_float(__builtin_amdgcn_readlane(
                                __float_as_int(cauda_par.prob[r * TOKENS_METADE + t / 2]), 16 * (t % 2) + h0 + c));
                            bf16x8_para_f32(cauda_par.valores[r][t], x);
                        } else if constexpr (KV_FP8) {
                            ph = area_cauda.probabilidades[t][h0 + c];
                            const float4 a = area_cauda.valores[t][lane][0], b = area_cauda.valores[t][lane][1];
                            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
                            x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
                        } else {
                            ph = area_cauda.probabilidades[t][h0 + c];
                            bf16x8_para_f32(area_cauda.valores[t][lane][0], x);
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) soma[j] = fmaf(ph, x[j], soma[j]);
                    }
                    float4* destino = reinterpret_cast<float4*>(&area.numeradores[c][PARTES_CHEIAS_FUNDIDA][lane * 8]);
                    destino[0] = make_float4(soma[0], soma[1], soma[2], soma[3]);
                    destino[1] = make_float4(soma[4], soma[5], soma[6], soma[7]);
                }
            }
        }
        sincronizar_CTA_LDS();
        /**
         * Grava uma saída da rodada a partir do numerador já combinado.
         * @param i saída da rodada, c·DIM + d
         * @param num numerador combinado das partes ativas
         * @param den denominador final da cabeça (denominadores_finais)
         * @param gate gate de (m, h, d) lido da entrada
         * @return void
         * @throws Nenhuma.
         * @llmdoc A mesma expressão da primitiva para y.
         */
        const auto gravar = [&](int i, float num, float den, float gate) {
            const int c = i / DIM, d = i % DIM, h = cabeca + c;
            p.y[size_t(linha_m) * DIM_ATENCAO + h * DIM + d] = f32_para_bf16((num / den) * (1.0f / (1.0f + expf(-gate))));
        };
        /**
         * Combina e grava uma saída da rodada com as leituras de LDS em lote (saídas dos gates antecipados).
         * @param i saída da rodada, c·DIM + d
         * @param gate gate de (m, h, d) lido da entrada
         * @return void
         * @throws Nenhuma.
         * @llmdoc As mesmas expressões da primitiva para num e den. Os pesos e numeradores das
         *   PARTES posições e o denominador são lidos da LDS de uma vez (todas dentro dos arranjos) e
         *   a cadeia fmaf anda q = 0..ativas−1 a partir de 0, com os passos q ≥ ativas descartados por seleção: os
         *   mesmos fmaf, na mesma ordem, do laço `for q < ativas` da primitiva.
         */
        const auto publicar_em_lote = [&](int i, float gate) {
            const int c = i / DIM, d = i % DIM, hl = h0 + c;
            float pesos_partes[PARTES], numeradores_partes[PARTES];
#pragma unroll
            for (int q = 0; q < PARTES; ++q) {
                pesos_partes[q] = pesos[hl][q];
                numeradores_partes[q] = area.numeradores[c][q][d];
            }
            const float den = denominadores_finais[hl];
            float num = 0.0f;
#pragma unroll
            for (int q = 0; q < PARTES; ++q)
                num = q < ativas ? fmaf(pesos_partes[q], numeradores_partes[q], num) : num;
            gravar(i, num, den, gate);
        };
        /**
         * Combina e grava uma saída da rodada com o laço sobre as partes (saídas além dos gates antecipados, só em
         * CTAs de menos de 8 ondas).
         * @param i saída da rodada, c·DIM + d
         * @param gate gate de (m, h, d) lido da entrada
         * @return void
         * @throws Nenhuma.
         * @llmdoc As mesmas expressões da primitiva para num e den, no laço `for q < ativas` dela: código menor
         *   para o caminho frio, sem crescer o kernel.
         */
        const auto publicar = [&](int i, float gate) {
            const int c = i / DIM, d = i % DIM, hl = h0 + c;
            float num = 0.0f;
            for (int q = 0; q < ativas; ++q) num = fmaf(pesos[hl][q], area.numeradores[c][q][d], num);
            gravar(i, num, denominadores_finais[hl], gate);
        };
        // Os gates da rodada saem do vetor com índice constante, antes do laço: lidos dentro dele, o compilador junta as
        // leituras numa só de endereço variável e o vetor inteiro vai para a pilha (52 B por lane no ROCm 10.3 do Windows).
        float gates_rodada[GATES_ANTECIPADOS_FUNDIDA];
#pragma unroll
        for (int k = 0; k < GATES_ANTECIPADOS_FUNDIDA; ++k) gates_rodada[k] = gates[h0 / CABECAS_RODADA_FUNDIDA][k];
        // Laço não desenrolado: uma cópia de publicar_em_lote por rodada (o kernel fica menor que o da final-9).
#pragma nounroll
        for (int j = 0; j < GATES_ANTECIPADOS_FUNDIDA; ++j) {
            const int i = int(threadIdx.x) + j * int(blockDim.x);
            float gate = gates_rodada[0];
#pragma unroll
            for (int k = 1; k < GATES_ANTECIPADOS_FUNDIDA; ++k) gate = j == k ? gates_rodada[k] : gate;
            if (i < SAIDAS_RODADA) publicar_em_lote(i, gate);
        }
        for (int i = int(threadIdx.x) + GATES_ANTECIPADOS_FUNDIDA * int(blockDim.x); i < SAIDAS_RODADA;
             i += int(blockDim.x)) {
            const int c = i / DIM, d = i % DIM, h = cabeca + c;
            publicar(i, p.entrada[size_t(linha_m) * LINHAS_ENTRADA + h * 2 * DIM + DIM + d]);
        }
        sincronizar_CTA_LDS();
    }
}

/** Partes combinadas pelo CTA da primeira faixa da atenção fundida (contexto de até 1.024 tokens), uma onda cada. */
constexpr uint32_t PARTES_CURTAS_FUNDIDA = 4;

/**
 * Partes que o CTA da atenção fundida combina numa linha do bloco: 4, 8 ou 9.
 * @param contrato contrato do bloco (posição)
 * @param linha linha M do bloco, 0..tokens−1
 * @return PARTES_CURTAS_FUNDIDA até 1.024 tokens de contexto, PARTES_CHEIAS_FUNDIDA até ORCAMENTO, PARTES_FUNDIDA acima
 * @throws Nenhuma; contrato já admitido por conferir_ligacao_qsa.
 * @llmdoc A seleção escolhe no máximo posicao + linha + 1 tokens, então as partes ativas reais da linha (da contagem,
 *   lida só no device) nunca passam do valor devolvido. Não lê dados do device. Não decrescente em linha: o primeiro
 *   bloco tem as faixas 0–1023 e 1024–2047, e a partir do segundo há uma só.
 */
inline uint32_t partes_atencao_fundida(const ContratoBloco& contrato, uint32_t linha) {
    const uint64_t tamanho = uint64_t(contrato.posicao) + linha + 1;
    constexpr uint64_t CURTO = uint64_t(PARTES_CURTAS_FUNDIDA) * TILES_PARTE_FUNDIDA * f3_qsahc::TILE;
    return tamanho <= CURTO ? PARTES_CURTAS_FUNDIDA
         : tamanho <= uint64_t(f3_qsahc::ORCAMENTO) ? uint32_t(PARTES_CHEIAS_FUNDIDA) : uint32_t(PARTES_FUNDIDA);
}

/**
 * Lança a atenção fundida das linhas de uma janela, uma vez por faixa de mesmo número de partes.
 * @param contrato contrato do bloco (posição, partes e tiles_por_parte)
 * @param inicio primeira linha da janela no bloco
 * @param linhas linhas da janela
 * @param atencao parâmetros já deslocados à primeira linha da janela
 * @param fluxo stream exclusivo da cadeia
 * @return lançamentos feitos
 * @throws std::runtime_error lançamento recusado
 * @llmdoc A linha com até ORCAMENTO tokens atende todos eles, então linhas vizinhas dividem K, V e os WMMAs, LINHAS_DENSAS_QSA
 *   por onda. As demais têm lista própria: com K e V em BF16 e lugar para duas linhas nas colunas do WMMA, vão aos pares e
 *   dividem a consulta por chave (atender_QSA_par_prefill); no Flash e com K e V em FP8, vão uma por onda.
 */
inline uint32_t lancar_atencao_fundida_QSA(const ContratoBloco& contrato, uint32_t inicio, uint32_t linhas,
                                           const f3_qsahc::ParamAtencao& atencao, hipStream_t fluxo) {
    uint32_t lancamentos = 0;
    for (uint32_t primeira = 0; primeira < linhas; ++lancamentos) {
        const uint32_t partes = partes_atencao_fundida(contrato, inicio + primeira);
        uint32_t fim = primeira + 1;
        while (fim < linhas && partes_atencao_fundida(contrato, inicio + fim) == partes) ++fim;
        auto faixa = atencao;
        faixa.q += size_t(primeira) * dimensoes_modelo::ATENCAO_DIM;
        faixa.entrada += size_t(primeira) * dimensoes_modelo::ATENCAO_LINHAS_ENTRADA;
        faixa.y += size_t(primeira) * dimensoes_modelo::ATENCAO_DIM;
        faixa.ids += size_t(primeira) * f3_qsahc::TOKENS_MAX;
        faixa.contagem += primeira;
        const uint32_t quantas = fim - primeira;
        const auto lancar_partes = [&](auto kv_FP8, auto partes_CTA) {
            constexpr bool KV_FP8 = decltype(kv_FP8)::value;
            constexpr int PARTES = decltype(partes_CTA)::value;
            // Com lista própria, o par só existe com K e V em BF16
            constexpr int LINHAS = PARTES == PARTES_FUNDIDA && KV_FP8 ? 1 : LINHAS_DENSAS_QSA;
            constexpr int ONDAS = PARTES == PARTES_FUNDIDA ? PARTES_CHEIAS_FUNDIDA : PARTES;
            hipLaunchKernelGGL((atender_combinar_QSA_prefill<KV_FP8, LINHAS, PARTES>),
                               dim3(f3_qsahc::CAB_KV, (quantas + LINHAS - 1) / LINHAS), dim3(32 * ONDAS), 0, fluxo, faixa,
                               quantas);
        };
        const auto lancar = [&](auto kv_FP8) {
            if (partes == PARTES_CURTAS_FUNDIDA) lancar_partes(kv_FP8, std::integral_constant<int, PARTES_CURTAS_FUNDIDA>{});
            else if (partes == PARTES_CHEIAS_FUNDIDA) lancar_partes(kv_FP8, std::integral_constant<int, PARTES_CHEIAS_FUNDIDA>{});
            else lancar_partes(kv_FP8, std::integral_constant<int, PARTES_FUNDIDA>{});
        };
        if (faixa.escala_k != nullptr) lancar(std::true_type{});
        else lancar(std::false_type{});
        conferir_lancamento(hipGetLastError(), "QSA attend and combine range");
        primeira = fim;
    }
    return lancamentos;
}

/** Itens da preparação QSA por linha: CAB_Q Q, CAB_KV K, CAB_KV V, CAB_IDX IQ e o raw com a comprimida. */
constexpr int ITENS_PREPARACAO_QSA = f3_qsahc::CAB_Q + 2 * f3_qsahc::CAB_KV + f3_qsahc::CAB_IDX + 1;
static_assert(dimensoes_modelo::MODELO_ID != 1 || ITENS_PREPARACAO_QSA == 33,
              "33 items per line in Qwen3.8, like the grid (33, M) of the original preparation");
static_assert(dimensoes_modelo::MODELO_ID != 2 || ITENS_PREPARACAO_QSA == 25,
              "25 items per line in Qwen4 (16 Q + 2 K + 2 V + 4 IQ + 1 raw)");

/** Ondas (itens) por CTA da preparação QSA do prefill: uma por linha do grupo que divide as linhas de cache. */
constexpr int ONDAS_PREPARACAO_QSA_PREFILL = 8;
/**
 * @llmdoc RoPE da preparação agrupada com os 32 ângulos uma vez por onda.
 *   Vale só aqui: a onda inteira entra no corpo (item e linha uniformes), condição do ds_bpermute de normar_rope.
 */
constexpr bool ANGULOS_ROPE_POR_ONDA_QSA = true;

/**
 * Prepara QSA com oito ondas independentes por CTA, cada uma num item (item, linha) próprio.
 * @tparam PROJECAO_QSA_BLOCADA representação Q/K escolhida pelo executor em conjunto com o produtor da projeção.
 * @param parametros parâmetros da preparação de ITENS_PREPARACAO_QSA itens.
 * @param linhas linhas M do bloco (contrato.tokens).
 * @return void
 * @throws Não lança; o HOST lança CTAs de 32·ONDAS_PREPARACAO_QSA_PREFILL threads.
 * @llmdoc Mapeamento plano (projeção linear): a onda w do CTA b faz o item plano
 *   i = ONDAS·b + w, isto é, o item i % ITENS da linha i / ITENS (item mais rápido).
 *   Mapeamento por linha de cache (projeção privada, linhas múltiplo de 16): o CTA b faz o item b % ITENS e, com
 *   r = b / ITENS, g = r / 2 e s = r % 2, a onda w faz a linha 16·g + s + 2·w. Na bijeção 8x8 essas
 *   oito linhas leem, para o mesmo canal-base da via, os oito F32 vizinhos de cada
 *   segmento de 32 bytes (canalFisico = canal&~7 + (linha&15)/2); nos itens lineares (V, IQ, raw) o mapeamento só
 *   muda quem roda junto. Ambos são bijeções sobre os ITENS·M pares (item, linha). Cada par roda o
 *   corpo f3_qsahc::preparar_item_QSA_representacao numa onda inteira, com a via em
 *   threadIdx.x & 31; o corpo não tem barreira de CTA, LDS nem troca entre ondas, e os
 *   leitores de raw intra-bloco leem a projeção, não o cache que outra onda grava. O
 *   índice da onda passa por readfirstlane, para item e linha ficarem uniformes (SGPR) e
 *   os desvios por item continuarem escalares. Ondas fora do domínio não executam o corpo.
 */
template <bool PROJECAO_QSA_BLOCADA>
static __global__ __launch_bounds__(32 * ONDAS_PREPARACAO_QSA_PREFILL, 1) void preparar_QSA_ondas_prefill(
    const f3_qsahc::ParamPreparar parametros, uint32_t linhas) {
    const uint32_t onda = uint32_t(__builtin_amdgcn_readfirstlane(int(threadIdx.x >> 5)));
    if constexpr (PROJECAO_QSA_BLOCADA) {
        const uint32_t item = blockIdx.x % uint32_t(ITENS_PREPARACAO_QSA);
        const uint32_t resto = blockIdx.x / uint32_t(ITENS_PREPARACAO_QSA);
        const uint32_t linha = 16u * (resto >> 1) + (resto & 1u) + 2u * onda;
        if (linha < linhas)
            f3_qsahc::preparar_item_QSA_representacao<true, ANGULOS_ROPE_POR_ONDA_QSA>(parametros, int(item),
                                                                                      int(linha));
    } else {
        const uint32_t plano = blockIdx.x * uint32_t(ONDAS_PREPARACAO_QSA_PREFILL) + onda;
        if (plano < uint32_t(ITENS_PREPARACAO_QSA) * linhas)
            f3_qsahc::preparar_item_QSA_representacao<false, ANGULOS_ROPE_POR_ONDA_QSA>(
                parametros, int(plano % uint32_t(ITENS_PREPARACAO_QSA)), int(plano / uint32_t(ITENS_PREPARACAO_QSA)));
    }
}

/**
 * Enfileira a preparação QSA de ITENS_PREPARACAO_QSA itens por linha.
 * @param preparar parâmetros globais da preparação (cópia local ajustada com `tokens_bloco`).
 * @param linhas linhas M do bloco.
 * @param projecaoQSABlocada decisão conjunta do executor para a representação Q/K.
 * @param fluxo stream exclusivo da cadeia.
 * @param primeiroPos posição lógica da linha 0 do bloco (usada para dividir um prefixo de 1..3 linhas quando
 *   `linhas > 124` e `primeiroPos % 4 != 0`, garantindo ausência total de corrida no anel de 128 tokens de `cache_raw`).
 * @return void
 * @throws std::invalid_argument rota privada blocada com `primeiroPos` fora de múltiplo de 4 e `linhas > 124`.
 * @llmdoc Lança preparar_QSA_ondas_prefill em grade 1D ⌈ITENS·M/ONDAS⌉ com 32·ONDAS threads; na rota privada, M é
 *   arredondado a múltiplo de 16 (mapeamento por linha de cache). Quando `linhas > ANEL_RAW_TOKENS - COMPRESSAO` (124) e
 *   `(primeiroPos & 3) != 0` (ex.: sub-blocos 1+ do `draft_prefill_bloco` em `primeiroPos = 2047`),
 *   divide em um pré-lançamento de `k = 4 - (primeiroPos & 3)` linhas (que fecha o grupo incompleto anterior
 *   lendo o anel) seguido do bloco principal de `linhas - k` linhas alinhado a múltiplo de 4 (zero leituras do anel).
 */
inline void lancar_preparacao_QSA(f3_qsahc::ParamPreparar preparar, uint32_t linhas,
                                  bool projecaoQSABlocada, hipStream_t fluxo, int32_t primeiroPos = 0) {
    if (!linhas) return;
    if (linhas > uint32_t(f3_qsahc::ANEL_RAW_TOKENS - f3_qsahc::COMPRESSAO) &&
        (primeiroPos & (f3_qsahc::COMPRESSAO - 1)) != 0) {
        if (projecaoQSABlocada)
            throw std::invalid_argument("blocked QSA preparation requires an initial position multiple of 4");
        const uint32_t k = uint32_t(f3_qsahc::COMPRESSAO - (primeiroPos & (f3_qsahc::COMPRESSAO - 1)));
        lancar_preparacao_QSA(preparar, k, false, fluxo, primeiroPos);
        preparar.entrada += size_t(k) * size_t(f3_qsahc::LINHAS_ENTRADA);
        preparar.comprimentos += k;
        preparar.q += size_t(k) * size_t(f3_qsahc::DIM_ATENCAO);
        preparar.iq += size_t(k) * size_t(f3_qsahc::CAB_IDX) * size_t(f3_qsahc::DIM_IDX);
        linhas -= k;
        primeiroPos += int32_t(k);
    }
    preparar.tokens_bloco = int(linhas);
    constexpr uint32_t ONDAS = uint32_t(ONDAS_PREPARACAO_QSA_PREFILL);
    const uint32_t linhasGrade = projecaoQSABlocada ? (linhas + 15u) & ~15u : linhas;
    const uint32_t ctas = (uint32_t(ITENS_PREPARACAO_QSA) * linhasGrade + ONDAS - 1) / ONDAS;
    if (projecaoQSABlocada)
        hipLaunchKernelGGL((preparar_QSA_ondas_prefill<true>), dim3(ctas), dim3(32 * ONDAS), 0, fluxo, preparar, linhas);
    else
        hipLaunchKernelGGL((preparar_QSA_ondas_prefill<false>), dim3(ctas), dim3(32 * ONDAS), 0, fluxo, preparar, linhas);
}

/**
 * Enfileira QSA de todas as linhas, mantendo projeção e saída externas inteiras.
 * @param contrato dimensões e contagens exatas
 * @param preparar parâmetros globais da preparação
 * @param indexar parâmetros dos temporários reutilizáveis de uma janela
 * @param atender parâmetros da saída global e temporários de uma janela
 * @param fluxo stream exclusivo desta cadeia
 * @param projecaoQSABlocada mesma seleção explícita do produtor integral privado Q/K.
 * @return quantidade de kernels enfileirados
 * @throws std::invalid_argument ligação inválida antes de qualquer lançamento
 * @throws std::runtime_error erro imediato HIP; estado parcial não pode ser publicado
 * @llmdoc Causalidade: cada linha tem seu comprimento; a preparação da comprimida
 *   lê raw intra-bloco da projeção BF16 arredondada, não de gravação concorrente.
 *   Seleção só considera grupos completos dessa linha e sua cauda. Caminho padrão
 *   (partes = PARTES_FUNDIDA): por
 *   janela, seleção e atender_combinar_QSA_prefill por faixa de linhas de
 *   mesmo número de partes (uma faixa a partir do segundo bloco, duas no primeiro), que
 *   faz a atenção e a combinação no mesmo CTA sem parciais globais, com os bits da
 *   cadeia de quatro etapas. Caminho de quatro etapas (blocos de até 32 tokens, com mais
 *   partes): a atenção parcial (atender_QSA_parcial_prefill) grava as parciais na memória;
 *   a combinação chama a primitiva e exige parciais da janela inteira. Ao fim,
 *   caches K/V/raw/comprimidas são os consumidos pelo decode; o chamador avança
 *   o comprimento por M somente depois de confirmar conclusão. Não altera
 *   precisão nem política de seleção; paridade de execução ainda requer GPU.
 *   A janela (até JANELA_MAXIMA_BLOCO linhas) só agrupa linhas M independentes por
 *   lançamento: cada CTA lê e grava somente a sua linha, e a ordem dos tiles do
 *   softmax online fica em partes/tiles_por_parte, não na janela. Janela maior
 *   reduz lançamentos e fronteiras de stream por camada com os mesmos bits; o
 *   caminho padrão não usa parciais globais, então a janela pode ser o bloco.
 *   projecaoQSABlocada é decisão conjunta do executor, não inferida da janela:
 *   somente a preparação Q/K aplica a bijeção local 8x8 antes da norma/RoPE original,
 *   no mesmo lançamento inicial; a entrada compartilhada e os demais modos ficam lineares.
 *   O lançamento inicial passa por lancar_preparacao_QSA.
 *   Até ORCAMENTO_GRUPOS_QSA grupos a janela preenche os ids sem pontuar; acima, lança
 *   pontuar_linhas_QSA_prefill, que grava as chaves no banco de escores, e selecionar_linha_QSA_prefill.
 */
inline uint32_t executar_qsa_bloco(const ContratoBloco& contrato,
                                  f3_qsahc::ParamPreparar preparar,
                                  f3_qsahc::ParamIndexador indexar,
                                  f3_qsahc::ParamAtencao atender,
                                  hipStream_t fluxo, bool projecaoQSABlocada) {
    conferir_ligacao_qsa(contrato, preparar, indexar, atender);
    const bool fundir = contrato.partes == uint32_t(PARTES_FUNDIDA) &&
        contrato.tiles_por_parte == uint32_t(TILES_PARTE_FUNDIDA);
    if (!fundir && (contrato.parciais_o < size_t(contrato.janela) * 2 * contrato.partes * f3_qsahc::Q_POR_KV * f3_qsahc::DIM ||
                    contrato.parciais_ml < size_t(contrato.janela) * 2 * contrato.partes * f3_qsahc::Q_POR_KV * 2))
        throw std::invalid_argument("four-stage QSA chain without global window partials");
    lancar_preparacao_QSA(preparar, contrato.tokens, projecaoQSABlocada, fluxo, int32_t(contrato.posicao));
    conferir_lancamento(hipGetLastError(), "QSA prepare large block");
    uint32_t lancamentos = 1;
    for (uint32_t inicio = 0; inicio < contrato.tokens; inicio += contrato.janela) {
        const uint32_t restantes = contrato.tokens - inicio;
        const uint32_t linhas = restantes < contrato.janela ? restantes : contrato.janela;
        auto indice = indexar;
        indice.iq += size_t(inicio) * (dimensoes_modelo::INDEXADOR_CABECAS * dimensoes_modelo::INDEXADOR_DIM_CABECA);
        indice.comprimentos += inicio;
        if (contrato.grupos <= ORCAMENTO_GRUPOS_QSA) {
            hipLaunchKernelGGL(preencher_atalho_direto_QSA, dim3(linhas), dim3(256), 0, fluxo, indice);
            conferir_lancamento(hipGetLastError(), "QSA fill direct shortcut");
            ++lancamentos;
        } else {
            // Janela menor que um bloco de linhas: blocos de uma linha
            const auto pontuar = [&](auto largura) {
                constexpr uint32_t LINHAS = decltype(largura)::value;
                hipLaunchKernelGGL((pontuar_linhas_QSA_prefill<int(LINHAS)>),
                                   dim3(GRUPOS_FAIXA_PONTUACAO / VIAS_PONTUACAO, (linhas + LINHAS - 1) / LINHAS,
                                        (contrato.grupos + GRUPOS_FAIXA_PONTUACAO - 1) / GRUPOS_FAIXA_PONTUACAO),
                                   dim3(VIAS_PONTUACAO), 0, fluxo, indice, linhas);
            };
            if (linhas >= LINHAS_BLOCO_PONTUACAO) pontuar(std::integral_constant<uint32_t, LINHAS_BLOCO_PONTUACAO>{});
            else pontuar(std::integral_constant<uint32_t, 1u>{});
            conferir_lancamento(hipGetLastError(), "QSA score rows");
            hipLaunchKernelGGL(selecionar_linha_QSA_prefill, dim3(linhas), dim3(32 * ONDAS_SELECAO_QSA), 0, fluxo, indice);
            conferir_lancamento(hipGetLastError(), "QSA select groups");
            lancamentos += 2;
        }
        auto atencao = atender;
        atencao.q += size_t(inicio) * dimensoes_modelo::ATENCAO_DIM;
        atencao.entrada += size_t(inicio) * dimensoes_modelo::ATENCAO_LINHAS_ENTRADA;
        atencao.y += size_t(inicio) * dimensoes_modelo::ATENCAO_DIM;
        if (fundir) {
            lancamentos += lancar_atencao_fundida_QSA(contrato, inicio, linhas, atencao, fluxo);
            continue;
        }
        if (atencao.escala_k != nullptr) {
            hipLaunchKernelGGL((atender_QSA_parcial_prefill<true>),
                              dim3((contrato.partes + ONDAS_ATENCAO_PREFILL - 1) / ONDAS_ATENCAO_PREFILL,
                                   dimensoes_modelo::ATENCAO_CABECAS_KV, linhas),
                              dim3(32 * ONDAS_ATENCAO_PREFILL), 0, fluxo, atencao);
        } else {
            hipLaunchKernelGGL((atender_QSA_parcial_prefill<false>),
                              dim3((contrato.partes + ONDAS_ATENCAO_PREFILL - 1) / ONDAS_ATENCAO_PREFILL,
                                   dimensoes_modelo::ATENCAO_CABECAS_KV, linhas),
                              dim3(32 * ONDAS_ATENCAO_PREFILL), 0, fluxo, atencao);
        }
        conferir_lancamento(hipGetLastError(), "QSA attend window");
        hipLaunchKernelGGL(f3_qsahc::qsa_combinar, dim3(dimensoes_modelo::ATENCAO_CABECAS_Q, linhas), dim3(256),
                          0, fluxo, atencao);
        conferir_lancamento(hipGetLastError(), "QSA combine window");
        lancamentos += 2;
    }
    return lancamentos;
}

} // namespace megakernel::prefill_recorrencias
