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
 *   vez por faixa de linhas de mesmo teto de partes) e o caminho dos blocos com mais de
 *   PARTES_MAXIMAS_FUNDIDA partes (até 32 tokens) lança a atenção parcial e a combinação separadas.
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

/** @llmdoc Começo do laço de tiles de uma onda, lido antes da barreira da cópia de Q. */
struct InicioOndaQSA {
    int T;     ///< contagem da linha m
    int base;  ///< elemento de K/V do primeiro token do primeiro tile da parte (cobre até 262.143 páginas = 4,19M tokens); 0 se sem tile
};

/**
 * Lê a contagem da linha e a base do primeiro token da parte (contagem → ids → tabela).
 * @param p parâmetros da janela
 * @param parte parte da onda
 * @param g cabeça KV
 * @param m linha de ativação local da janela
 * @return contagem e base, com as mesmas expressões que o prólogo de atender_QSA_onda_prefill usava
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc contagem, ids e tabela são entradas da janela, escritas por kernels anteriores do fluxo: lê-las antes
 *   da barreira da cópia de Q dá os mesmos valores e tira três idas à memória em série de depois dela. Em `int`
 *   `(slot * 2 + g) * 256` suporta até 262.143 páginas físicas (4,19M tokens, > 4× o 4×262k) preservando 0 spill.
 */
__device__ __forceinline__ InicioOndaQSA iniciar_onda_QSA_prefill(const f3_qsahc::ParamAtencao& p, int parte,
    int g, int m) {
    using namespace f3_qsahc;
    const int lane = threadIdx.x & 31;
    const int linha = lane & 15;
    InicioOndaQSA inicio{p.contagem[m], 0};
    const int T = inicio.T;
    const int tiles = (T + TILE - 1) / TILE;
    const int tile_ini = parte * p.tiles_por_parte;
    const int tile_fim = parte < p.partes ? min(tiles, tile_ini + p.tiles_por_parte) : tile_ini;
    const int* tabela = p.tabela + m * p.passo_tabela;
    const int* ids = p.ids + size_t(m) * TOKENS_MAX;
    if (tile_ini < tile_fim) {
        const int i_tok = tile_ini * TILE + linha;
        inicio.base = (slot_fisico(tabela, ids[i_tok < T ? i_tok : 0]) * CAB_KV + g) * DIM;
    }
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
 * @param m linha de ativação local da janela
 * @return começo do laço de tiles da onda (iniciar_onda_QSA_prefill)
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Sem barreira: o chamador sincroniza depois. Grava na LDS os mesmos 512 pedaços de 16 B da primitiva
 *   (as 384 primeiras de Q, o resto zerado), cada um pela mesma thread; o pedaço i vai para a linha i / 32, coluna
 *   de 16 B i % 32 (destino_Q_LDS), com o passo de linha da LDS sem conflito de banco. Muda só a ordem: as até
 *   CARGAS_Q_ANTECIPADAS cargas de Q da thread saem antes da cadeia contagem → ids → tabela e antes das
 *   gravações na LDS (com blockDim ≥ 128 cobrem todas); CTAs menores copiam o resto no laço da primitiva.
 */
__device__ __forceinline__ InicioOndaQSA copiar_q_iniciar_onda_QSA_prefill(const f3_qsahc::ParamAtencao& p,
    uint16_t (*q_lds)[PASSO_Q_LDS_PREFILL], int parte, int g, int m) {
    using namespace f3_qsahc;
    constexpr int PEDACOS_Q = Q_POR_KV * DIM / 8, PEDACOS_LDS = TILE * DIM / 8, CARGAS_Q_ANTECIPADAS = 3;
    constexpr int PEDACOS_LINHA = DIM / 8;
    const uint4* origem = reinterpret_cast<const uint4*>(p.q + (size_t(m) * CAB_Q + g * Q_POR_KV) * DIM);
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
        pedacos[j] = i < PEDACOS_Q ? origem[i] : make_uint4(0, 0, 0, 0);
    }
    const InicioOndaQSA inicio = iniciar_onda_QSA_prefill(p, parte, g, m);
#pragma unroll
    for (int j = 0; j < CARGAS_Q_ANTECIPADAS; ++j) {
        const int i = primeiro + j * passo;
        if (i < PEDACOS_LDS) *destino_Q_LDS(i) = pedacos[j];
    }
    for (int i = primeiro + CARGAS_Q_ANTECIPADAS * passo; i < PEDACOS_LDS; i += passo)
        *destino_Q_LDS(i) = i < PEDACOS_Q ? origem[i] : make_uint4(0, 0, 0, 0);
    return inicio;
}

/**
 * Softmax online de uma parte numa onda, sem gravar nada: o laço de tiles da atenção parcial do prefill.
 * @param p parâmetros da janela (os mesmos de f3_qsahc::qsa_atencao_parcial)
 * @param q_lds Q de (m, g) já copiado para a LDS (copiar_q_iniciar_onda_QSA_prefill, passo de linha
 *   PASSO_Q_LDS_PREFILL) e sincronizado pelo chamador
 * @param parte parte da onda; ≥ p.partes ou sem tile deixa O zerado, máximo −inf e denominador 0
 * @param g cabeça KV
 * @param m linha de ativação local da janela
 * @param inicio contagem da linha e base do primeiro token da parte (iniciar_onda_QSA_prefill, mesma onda)
 * @param o saída: na lane l, numeradores das 12 cabeças Q do grupo nas dims 8l..8l+7
 * @param maximo_corrido saída: máximo em log2 da cabeça l % 16 na lane l
 * @param denominador_corrido saída: denominador da cabeça l % 16 na lane l
 * @return void
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Contrato de bits: refaz por onda exatamente a f3_qsahc::qsa_atencao_onda — mesmos tiles de 16 entradas
 *   de ids na mesma ordem (ids[0] nas entradas além da contagem), mesma cadeia de 16 WMMAs BF16 do QK com os
 *   mesmos operandos A (K do token, as duas metades da wave com a mesma linha) e B (Q em LDS, 4 colunas zeradas),
 *   mesmo máximo/soma online por tile com as mesmas expressões, mesmo reescalonamento de O e mesmo PV em VALU
 *   (cada acumulador o[h][j] recebe uma fmaf por token, na ordem t = 0..15). O P que antes era
 *   p_lds[t][h] é prob[t / 2] da via h + 16 * (t % 2) da mesma onda, transportado por bits inteiros
 *   com readlane. Os laços t0, t e h são uniformes na onda; seu desenrolamento mantém cada índice de
 *   via igual nas 32 vias participantes. A máscara causal permanece no cálculo original de prob,
 *   inclusive nos tokens de cauda, sem suprimir FMA de probabilidade zero. Não há LDS de P nem
 *   troca entre ondas no laço: somente suas duas sincronizações locais deixam de existir.
 *   Dentro da linha t os 96 acumuladores, independentes entre si, andam em quadras (h, j),
 *   (h+1, j+1), (h, j+1), (h+1, j):
 *   cada par vizinho tem P de cabeças vizinhas, V de dims vizinhas e destinos de paridade distinta, o que deixa as
 *   duas fmaf caberem numa instrução VOPD (v_dual_fmac_f32) pelas regras de banco do gfx11.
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
/** @llmdoc Tupla contígua de 8 floats por lane (ATENCAO_DIM_CABECA / 32) para pareamento VOPD garantido no PV. */
using Vetor8FP32QSA = float __attribute__((ext_vector_type(8)));
static_assert(dimensoes_modelo::ATENCAO_DIM_CABECA / 32 == 8,
              "VOPD pairing requires ATENCAO_DIM_CABECA / 32 == 8 floats per lane");

/**
 * Softmax online de uma parte numa onda, sem gravar nada: o laço de tiles da atenção parcial do prefill.
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in OCP FP8 E4M3FN com escala FP32 por token/cabeça
 * @param p parâmetros da janela (os mesmos de f3_qsahc::qsa_atencao_parcial)
 * @param q_lds Q de (m, g) já copiado para a LDS (copiar_q_iniciar_onda_QSA_prefill, passo de linha
 *   PASSO_Q_LDS_PREFILL) e sincronizado pelo chamador
 * @param parte parte da onda; ≥ p.partes ou sem tile deixa O zerado, máximo −inf e denominador 0
 * @param g cabeça KV
 * @param m linha de ativação local da janela
 * @param inicio contagem da linha e base do primeiro token da parte (iniciar_onda_QSA_prefill, mesma onda)
 * @param o saída: na lane l, numeradores das 12 cabeças Q do grupo nas dims 8l..8l+7
 * @param maximo_corrido saída: máximo em log2 da cabeça l % 16 na lane l
 * @param denominador_corrido saída: denominador da cabeça l % 16 na lane l
 * @return void
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Quando `KV_FP8 == false`, preserva literalmente cada instrução e ordem do caminho BF16 (δ = 0). Quando
 *   `KV_FP8 == true`, lê K/V em `uint2` (metade dos bytes DRAM), desempacota K para BF16 exato no WMMA aplicando
 *   `k_esc` uma única vez pós-WMMA via `ds_bpermute` e desquantiza V em `float[8]` no PV mantendo `0 B/lane` de spill.
 */
template <bool KV_FP8 = false>
__device__ __forceinline__ void atender_QSA_onda_prefill(const f3_qsahc::ParamAtencao& p,
    const uint16_t (*q_lds)[PASSO_Q_LDS_PREFILL], int parte, int g, int m,
    const InicioOndaQSA& inicio,
    Vetor8FP32QSA (&o)[f3_qsahc::Q_POR_KV],
    float& maximo_corrido,
    float& denominador_corrido) {
    using namespace f3_qsahc;
    const int lane = threadIdx.x & 31;
    const int T = inicio.T;
    const int tiles = (T + TILE - 1) / TILE;
    const int tile_ini = parte * p.tiles_por_parte;
    const int tile_fim = parte < p.partes ? min(tiles, tile_ini + p.tiles_por_parte) : tile_ini;
    const int* tabela = p.tabela + m * p.passo_tabela;
    const int* ids = p.ids + size_t(m) * TOKENS_MAX;
    constexpr float escala = 1.4426950408889634f / 16.0f;
    maximo_corrido = -INFINITY;
    denominador_corrido = 0.0f;
#pragma unroll
    for (int h = 0; h < Q_POR_KV; ++h) {
        o[h] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const int linha = lane & 15, metade = lane >> 4;
    const uint4* linha_q = reinterpret_cast<const uint4*>(&q_lds[linha][0]);
    const int indice_primeira = linha << 2, indice_segunda = (linha + 16) << 2;
    const uint32_t deslocamento_v = uint32_t(lane) * uint32_t(KV_FP8 ? sizeof(uint2) : sizeof(uint4));
    const auto carregar_linha_v = [&](const int base_tile, const int t, const uint32_t deslocamento) {
        ByteGlobalQSA* fila = prender_endereco_SGPR_QSA(
            (ByteGlobalQSA*)(p.cache_v + __builtin_amdgcn_readlane(base_tile, t)));
        const f3_qsahc::v4u bloco = *(BlocoGlobalQSA*)(fila + deslocamento);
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
        const int tok_proximo = tem_proximo ? ids[i_proximo < T ? i_proximo : 0] : 0;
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
        float prob[8];
        float maximo_local = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const bool valido = tile * TILE + 2 * v + metade < T;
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
        for (int h = 0; h < Q_POR_KV; ++h) {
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
                for (int h = 0; h < Q_POR_KV; ++h) {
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
#pragma unroll
            for (int tk = 0; tk < TILE; ++tk) {
                const int slot = tk & 1;
                float vf_escalar[8];
                bf16x8_para_f32(v_bf16[slot], vf_escalar);
                if (tk + LOTE_V_PREFILL < TILE) {
                    v_bf16[slot] = carregar_linha_v(base, tk + LOTE_V_PREFILL, deslocamento_tile);
                }
                Vetor8FP32QSA vf = {vf_escalar[0], vf_escalar[1], vf_escalar[2], vf_escalar[3],
                                    vf_escalar[4], vf_escalar[5], vf_escalar[6], vf_escalar[7]};
                asm volatile("" : "+v"(vf));
                const int indiceProbabilidade = tk / 2;
                const int baseViaProbabilidade = 16 * (tk % 2);
#pragma unroll
                for (int h = 0; h < Q_POR_KV; ++h) {
                    const float ph = __int_as_float(__builtin_amdgcn_readlane(
                        __float_as_int(prob[indiceProbabilidade]), baseViaProbabilidade + h));
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        o[h][j] = fmaf(ph, vf[j], o[h][j]);
                        o[h][j + 1] = fmaf(ph, vf[j + 1], o[h][j + 1]);
                    }
                }
            }
        }
        base = base_proximo;
    }
}

/**
 * Atenção parcial do prefill com parciais globais: uma onda por (parte, cabeça KV, linha M), grade
 * (⌈partes/4⌉, 2, M) × 128.
 * @tparam KV_FP8 false = padrão BF16 (δ = 0); true = modo opt-in FP8 E4M3FN
 * @param p parâmetros da janela (os mesmos de f3_qsahc::qsa_atencao_parcial)
 * @return void
 * @throws Nenhuma; pré-condições de ligação conferidas por conferir_ligacao_qsa no HOST.
 * @llmdoc Caminho de quatro etapas por janela, usado pelos blocos com mais de PARTES_MAXIMAS_FUNDIDA partes (até 32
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
    const int parte = blockIdx.x * ONDAS_ATENCAO_PREFILL + onda;
    const InicioOndaQSA inicio = copiar_q_iniciar_onda_QSA_prefill(p, q_lds, parte, g, m);
    __syncthreads();
    Vetor8FP32QSA o[Q_POR_KV];
    float maximo_corrido, denominador_corrido;
    atender_QSA_onda_prefill<KV_FP8>(p, q_lds, parte, g, m, inicio, o, maximo_corrido,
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

/** Maior p.partes da atenção fundida: uma onda por parte no CTA, até 12 ondas (384 threads). */
constexpr int PARTES_MAXIMAS_FUNDIDA = 12;
/** Cabeças Q do grupo combinadas por rodada da atenção fundida: 2 × 12 partes × 256 dims × 4 B = 24 KB de LDS. */
constexpr int CABECAS_RODADA_FUNDIDA = 2;
static_assert(f3_qsahc::Q_POR_KV % CABECAS_RODADA_FUNDIDA == 0, "whole rounds of Q heads");
/** Gates de cada rodada da combinação pedidos por thread logo depois do laço de tiles: cobrem CTAs de ≥ 8 ondas
 *  (2·256 saídas por rodada); CTAs de 4 ondas leem os demais na rodada. 6 rodadas × 2 = 12 registradores. */
constexpr int GATES_ANTECIPADOS_FUNDIDA = 2;
static_assert(f3_qsahc::CAB_KV * f3_qsahc::Q_POR_KV == f3_qsahc::CAB_Q, "two CTAs per row cover the 24 Q heads");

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

/** @llmdoc LDS reaproveitada da atenção fundida: Q durante os tiles, numeradores da rodada na combinação. */
union AreaAtencaoFundidaQSA {
    /** @llmdoc Fase dos tiles: Q de (m, g) em BF16 com passo PASSO_Q_LDS_PREFILL.
     *  As probabilidades pertencem aos registradores de cada onda, sem área compartilhada. */
    struct {
        uint16_t q[f3_qsahc::TILE][PASSO_Q_LDS_PREFILL];
    } atencao;
    /** @llmdoc Fase da combinação: O das partes ativas para as cabeças da rodada, [cabeça][parte][dim] FP32. */
    float numeradores[CABECAS_RODADA_FUNDIDA][PARTES_MAXIMAS_FUNDIDA][f3_qsahc::DIM];
};

/**
 * Atenção do prefill fundida à combinação: um CTA por (cabeça KV, linha M) com uma onda por parte, grade
 * (2, linhas) × 32·ondas; grava y (BF16, entrada do o_proj) sem parciais globais.
 * @param p parâmetros da faixa de linhas (q, entrada, y, ids e contagem já deslocados à primeira linha da faixa;
 *   parc_o/parc_ml não são lidos nem gravados)
 * @param linhas linhas M reais da faixa
 * @return void
 * @throws Nenhuma; HOST exige p.partes ≤ PARTES_MAXIMAS_FUNDIDA e ondas = blockDim/32 ≥ partes ativas de toda
 *   linha da faixa (teto de ondas_atencao_fundida), com ondas ≤ p.partes.
 * @llmdoc Contrato de bits: a onda q faz o laço de atender_QSA_onda_prefill da parte q (o mesmo código inline
 *   da cadeia de quatro etapas) e, em vez de gravar a parcial FP32 na memória global, entrega-a pela LDS sem
 *   conversão. A combinação refaz literalmente f3_qsahc::qsa_combinar_cabeca<256> para as 12 cabeças do grupo:
 *   ativas = min(partes, ⌈⌈T/16⌉/tiles_por_parte⌉); máximo global por fmaxf na ordem q = 0..ativas−1 a partir de
 *   −inf; peso exp2f(m_q − máximo); denominador = soma_wave32 de w·l na lane q (0·0 nas lanes ≥ ativas, o mesmo
 *   leiaute da onda virtual 0 da primitiva) somado a 0.0f e às 7 ondas virtuais nulas na ordem 0..7; numerador por
 *   fmaf na ordem q = 0..ativas−1 a partir de 0; y = bf16((num/den)·(1/(1+expf(−gate)))). Partes sem tile não
 *   entram, como na primitiva. Balanceio causal: o HOST separa as linhas em faixas de mesmo teto arredondado de
 *   partes (ondas_atencao_fundida: no máximo 3 ondas sem parte presas no CTA) e, dentro da faixa, blockIdx.y = 0 é a última linha (maior contagem), então os
 *   CTAs mais longos despacham primeiro e a cauda do lançamento fica com as linhas curtas; o mapeamento não toca
 *   a aritmética. LDS: união de Q com passo PASSO_Q_LDS_PREFILL e
 *   24 KB de numeradores, mais 1,2 KB de máximos,
 *   denominadores e pesos: ~25 KB por CTA. VGPRs: os da atender_QSA_onda_prefill (o[12][8], lotes de K e V);
 *   a combinação reaproveita o[] já vivo, com as 6 rodadas desenroladas para o[] ficar em registradores.
 *   Ordem das cargas, sem mudar valores: Q e a cadeia contagem → ids → tabela saem antes da barreira da cópia
 *   (copiar_q_iniciar_onda_QSA_prefill), e os gates das 6 rodadas (até GATES_ANTECIPADOS_FUNDIDA por thread e
 *   rodada) logo depois do laço de tiles, em vez de uma ida à memória por rodada entre as barreiras.
 *   Depois do laço de tiles as ondas só trocam dados pela LDS, então as barreiras da combinação são
 *   sincronizar_CTA_LDS: a última onda a terminar o laço não espera os próprios gates antes da barreira, e o fim de
 *   cada rodada não espera a gravação de y. Os laços sobre as partes (máximo global, numerador) leem as
 *   PARTES_MAXIMAS_FUNDIDA posições da LDS de uma vez e descartam por seleção os passos q ≥ ativas.
 */
/**
 * @llmdoc Ondas por SIMD da atenção fundida, mínimo e máximo do amdgpu_waves_per_eu:
 *   9 ondas = até 168 VGPRs. O CTA de 9 ondas reserva ⌈9/4⌉ = 3 ondas por SIMD, então 9 ondas por SIMD dão 3 CTAs
 *   por WGP, contra 2 com as 7 ondas (212 VGPRs) da base. Só o alocador e o escalonador mudam: mesmas operações.
 */
constexpr int ONDAS_SIMD_ATENCAO_FUNDIDA_QSA = 9;
#define LIMITES_ATENCAO_FUNDIDA_QSA __launch_bounds__(32 * PARTES_MAXIMAS_FUNDIDA) \
    __attribute__((amdgpu_waves_per_eu(ONDAS_SIMD_ATENCAO_FUNDIDA_QSA, ONDAS_SIMD_ATENCAO_FUNDIDA_QSA)))
template <bool KV_FP8 = false>
static __global__ LIMITES_ATENCAO_FUNDIDA_QSA void atender_combinar_QSA_prefill(
    const f3_qsahc::ParamAtencao p, uint32_t linhas) {
    using namespace f3_qsahc;
    __shared__ __attribute__((aligned(16))) AreaAtencaoFundidaQSA area;
    __shared__ float maximos[PARTES_MAXIMAS_FUNDIDA][Q_POR_KV];
    __shared__ float denominadores[PARTES_MAXIMAS_FUNDIDA][Q_POR_KV];
    __shared__ float pesos[Q_POR_KV][PARTES_MAXIMAS_FUNDIDA];
    __shared__ float denominadores_finais[Q_POR_KV];
    const int lane = threadIdx.x & 31, onda = threadIdx.x >> 5, ondas = int(blockDim.x >> 5);
    const int g = blockIdx.x;
    const int m = int(linhas) - 1 - int(blockIdx.y);
    const InicioOndaQSA inicio = copiar_q_iniciar_onda_QSA_prefill(p, area.atencao.q, onda, g, m);
    __syncthreads();
    Vetor8FP32QSA o[Q_POR_KV];
    float maximo_corrido, denominador_corrido;
    atender_QSA_onda_prefill<KV_FP8>(p, area.atencao.q, onda, g, m, inicio, o, maximo_corrido,
                                     denominador_corrido);
    constexpr int RODADAS = Q_POR_KV / CABECAS_RODADA_FUNDIDA, SAIDAS_RODADA = CABECAS_RODADA_FUNDIDA * DIM;
    float gates[RODADAS][GATES_ANTECIPADOS_FUNDIDA];
#pragma unroll
    for (int r = 0; r < RODADAS; ++r)
#pragma unroll
        for (int j = 0; j < GATES_ANTECIPADOS_FUNDIDA; ++j) {
            const int i = int(threadIdx.x) + j * int(blockDim.x);
            if (i < SAIDAS_RODADA) {
                const int c = i / DIM, d = i % DIM, h = g * Q_POR_KV + r * CABECAS_RODADA_FUNDIDA + c;
                gates[r][j] = p.entrada[size_t(m) * LINHAS_ENTRADA + h * 2 * DIM + DIM + d];
            }
        }
    const int tiles = (inicio.T + TILE - 1) / TILE;
    const int ativas = min(p.partes, (tiles + p.tiles_por_parte - 1) / p.tiles_por_parte);
    if (onda < ativas && lane < Q_POR_KV) {
        maximos[onda][lane] = maximo_corrido;
        denominadores[onda][lane] = denominador_corrido;
    }
    sincronizar_CTA_LDS();
    for (int hl = onda; hl < Q_POR_KV; hl += ondas) {
        float maximos_partes[PARTES_MAXIMAS_FUNDIDA];
#pragma unroll
        for (int q = 0; q < PARTES_MAXIMAS_FUNDIDA; ++q) maximos_partes[q] = maximos[q][hl];
        float maximo_global = -INFINITY;
#pragma unroll
        for (int q = 0; q < PARTES_MAXIMAS_FUNDIDA; ++q)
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
    for (int h0 = 0; h0 < Q_POR_KV; h0 += CABECAS_RODADA_FUNDIDA) {
        if (onda < ativas) {
#pragma unroll
            for (int c = 0; c < CABECAS_RODADA_FUNDIDA; ++c) {
                float4* destino = reinterpret_cast<float4*>(&area.numeradores[c][onda][lane * 8]);
                destino[0] = make_float4(o[h0 + c][0], o[h0 + c][1], o[h0 + c][2], o[h0 + c][3]);
                destino[1] = make_float4(o[h0 + c][4], o[h0 + c][5], o[h0 + c][6], o[h0 + c][7]);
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
            const int c = i / DIM, d = i % DIM, h = g * Q_POR_KV + h0 + c;
            p.y[size_t(m) * DIM_ATENCAO + h * DIM + d] = f32_para_bf16((num / den) * (1.0f / (1.0f + expf(-gate))));
        };
        /**
         * Combina e grava uma saída da rodada com as leituras de LDS em lote (saídas dos gates antecipados).
         * @param i saída da rodada, c·DIM + d
         * @param gate gate de (m, h, d) lido da entrada
         * @return void
         * @throws Nenhuma.
         * @llmdoc As mesmas expressões da primitiva para num e den. Os pesos e numeradores das
         *   PARTES_MAXIMAS_FUNDIDA posições e o denominador são lidos da LDS de uma vez (todas dentro dos arranjos) e
         *   a cadeia fmaf anda q = 0..ativas−1 a partir de 0, com os passos q ≥ ativas descartados por seleção: os
         *   mesmos fmaf, na mesma ordem, do laço `for q < ativas` da primitiva.
         */
        const auto publicar_em_lote = [&](int i, float gate) {
            const int c = i / DIM, d = i % DIM, hl = h0 + c;
            float pesos_partes[PARTES_MAXIMAS_FUNDIDA], numeradores_partes[PARTES_MAXIMAS_FUNDIDA];
#pragma unroll
            for (int q = 0; q < PARTES_MAXIMAS_FUNDIDA; ++q) {
                pesos_partes[q] = pesos[hl][q];
                numeradores_partes[q] = area.numeradores[c][q][d];
            }
            const float den = denominadores_finais[hl];
            float num = 0.0f;
#pragma unroll
            for (int q = 0; q < PARTES_MAXIMAS_FUNDIDA; ++q)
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
            const int c = i / DIM, d = i % DIM, h = g * Q_POR_KV + h0 + c;
            publicar(i, p.entrada[size_t(m) * LINHAS_ENTRADA + h * 2 * DIM + DIM + d]);
        }
        sincronizar_CTA_LDS();
    }
}

/** Granularidade das ondas por CTA da atenção fundida: faixas de linhas com 4, 8 ou 12 ondas (limitadas a partes). */
constexpr uint32_t GRANULO_ONDAS_FUNDIDA = 4;

/**
 * Ondas por CTA da atenção fundida para uma linha do bloco: teto das partes com tile dessa linha, arredondado.
 * @param contrato contrato do bloco (posição, partes e tiles_por_parte)
 * @param linha linha M do bloco, 0..tokens−1
 * @return min(partes, ⌈teto/GRANULO_ONDAS_FUNDIDA⌉·GRANULO_ONDAS_FUNDIDA), com
 *   teto = ⌈⌈min(posicao + linha + 1, TOKENS_MAX)/16⌉/tiles_por_parte⌉
 * @throws Nenhuma; contrato já admitido por conferir_ligacao_qsa.
 * @llmdoc A seleção escolhe no máximo tamanho = posicao + linha + 1 tokens e nunca mais que TOKENS_MAX, então as
 *   partes ativas reais da linha (da contagem, lida só no device) nunca passam do teto, que nunca passa de partes:
 *   o CTA sempre tem uma onda para cada parte ativa. Não lê dados do device. Não decrescente em linha. O
 *   arredondamento troca ondas ociosas presas no CTA por menos lançamentos: no primeiro bloco (posição 0, M 2048,
 *   partes 9) ficam 2 faixas (linhas 0–1023 com 4 ondas, 1024–2047 com 8); a partir do segundo, 1 faixa de 9.
 */
inline uint32_t ondas_atencao_fundida(const ContratoBloco& contrato, uint32_t linha) {
    const uint64_t tamanho = uint64_t(contrato.posicao) + linha + 1;
    const uint64_t limite = tamanho < uint64_t(f3_qsahc::TOKENS_MAX) ? tamanho : uint64_t(f3_qsahc::TOKENS_MAX);
    const uint64_t tiles = (limite + f3_qsahc::TILE - 1) / f3_qsahc::TILE;
    const uint64_t teto = (tiles + contrato.tiles_por_parte - 1) / contrato.tiles_por_parte;
    const uint64_t ondas = (teto + GRANULO_ONDAS_FUNDIDA - 1) / GRANULO_ONDAS_FUNDIDA * GRANULO_ONDAS_FUNDIDA;
    return uint32_t(ondas < contrato.partes ? ondas : contrato.partes);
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
 *   (partes ≤ PARTES_MAXIMAS_FUNDIDA): por
 *   janela, seleção e atender_combinar_QSA_prefill por faixa de linhas de
 *   mesmo teto de partes (uma faixa a partir do segundo bloco, duas no primeiro), que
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
    const bool fundir = contrato.partes <= uint32_t(PARTES_MAXIMAS_FUNDIDA);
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
            for (uint32_t primeira = 0; primeira < linhas;) {
                const uint32_t ondas = ondas_atencao_fundida(contrato, inicio + primeira);
                uint32_t fim = primeira + 1;
                while (fim < linhas && ondas_atencao_fundida(contrato, inicio + fim) == ondas) ++fim;
                auto faixa = atencao;
                faixa.q += size_t(primeira) * dimensoes_modelo::ATENCAO_DIM;
                faixa.entrada += size_t(primeira) * dimensoes_modelo::ATENCAO_LINHAS_ENTRADA;
                faixa.y += size_t(primeira) * dimensoes_modelo::ATENCAO_DIM;
                faixa.ids += size_t(primeira) * f3_qsahc::TOKENS_MAX;
                faixa.contagem += primeira;
                if (faixa.escala_k != nullptr) {
                    hipLaunchKernelGGL((atender_combinar_QSA_prefill<true>), dim3(f3_qsahc::CAB_KV, fim - primeira),
                                      dim3(32 * ondas), 0, fluxo, faixa, fim - primeira);
                } else {
                    hipLaunchKernelGGL((atender_combinar_QSA_prefill<false>), dim3(f3_qsahc::CAB_KV, fim - primeira),
                                      dim3(32 * ondas), 0, fluxo, faixa, fim - primeira);
                }
                conferir_lancamento(hipGetLastError(), "QSA attend and combine range");
                ++lancamentos;
                primeira = fim;
            }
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
