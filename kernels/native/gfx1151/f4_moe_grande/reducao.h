/**
 * Projeção de redução MXFP4 e soma ordenada do MoE em blocos grandes.
 *
 * Responsabilidades: aplicar os coeficientes de roteamento a cada linha compacta
 * e somar as dez parcelas por ID crescente, com o compartilhado por último.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc A soma nunca usa atomic de ponto flutuante. Especialistas pequenos
 *   conservam VALU (pares FP16 por desquantizar_grupo_bytes), os grandes usam WMMA
 *   com grupos K32 na ordem da F3, com as peças do pipeline da porta larga:
 *   em 1 e 2 ladrilhos, superetapas de dois pares (4 etapas K32 = 128 colunas,
 *   superetapa2_reducao_larga) com dois conjuntos de 4 buffers na LDS (conj_b em
 *   memoria + 4*PASSO_BUF) e uma barreira só de LDS a cada dois pares; em 3 e 4
 *   ladrilhos, superetapas de um par de etapas K32 (superetapa_reducao_larga) com
 *   dois pares de buffers e uma barreira por par; o token vai como operando A. O peso anda em pares de etapas, como na porta
 *   larga: no topo da etapa par a meia onda baixa pede o grupo par do par seguinte e
 *   a alta o ímpar; na etapa par cada meia onda tira os bytes altos FP16 só do grupo
 *   que pediu e recebe os da outra por ds_swizzle_b32, com as escalas difundidas; os
 *   códigos E8M0 do item inteiro saem decodificados do prólogo (preparar_escalas_reducao); os
 *   pares FP16 do grupo par saem de v_perm_b32 com seletor por meia onda e os bytes do
 *   grupo ímpar ficam vivos até a etapa ímpar, que forma os pares com seletor literal:
 *   os mesmos pares de f3moe::desquantizar_grupo. O primeiro WMMA de cada cadeia usa o
 *   acumulador zero embutido. O corpo
 *   WMMA é instanciado por número de ladrilhos (1..4). Todos os coeficientes de
 *   roteamento ficam prontos antes de qualquer gravação de parcela, preservando a
 *   antecipação necessária entre os ponteiros float* de coeficientes e parcelas.
 *   Na redução larga, cada via lê o token j*16+(lane&15) e o transporte inteiro
 *   pela fonte 2*c+(lane>>4) reconstrói os coeficientes de todos os componentes,
 *   com as 32 vias participantes e o mesmo endereço válido de retorno nas caudas.
 *   Com tabela_linhas num arranjo dedicado de LDS (disjunto de memoria), a etapa terminal da redução
 *   larga e o fim do laço VALU da redução pequena dispensam a barreira antes de esperar_vez_acumulador, cuja própria
 *   barreira cerca o fim das leituras de memoria e a publicação de bilhete/faixa antecipados.
 *   Em calcular_reducao, a thread 0 pede o bilhete do item seguinte logo depois de ler o do item
 *   corrente, com a resposta do atômico em voo durante o item; no epílogo, logo antes de esperar_vez_acumulador
 *   (após a barreira do prólogo do item), grava bilhete_lido e faixa_lida na LDS, ficando visíveis a todas as ondas
 *   pelas barreiras de esperar_vez_acumulador e liberar_vez_acumulador, sem barreira extra no fim da volta.
 *   O acumulador vem de Saidas::acumulador.
 */
#pragma once
#include "interface.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "porta_expansao.h"  // pipeline por etapa K32, pontos de ordem e barreira só de LDS compartilhados

namespace moe_grande {

/** Etapas K32 da redução larga (K = INTERMEDIARIO). */
constexpr uint32_t ETAPAS_REDUCAO = INTERMEDIARIO / COLUNAS_ETAPA;
/** uint4 da LDS de calcular_reducao: quatro buffers de etapa (20480 B) para superetapas em 1..4 ladrilhos (6 CTAs por WGP, como nos VGPR). */
constexpr uint32_t UINT4_LDS_REDUCAO = 4u * UINT4_BUFFER_ETAPA;
static_assert(8 * (INTERMEDIARIO / 8) <= UINT4_LDS_REDUCAO,
    "the reduction LDS must hold the eight rows of the small reduction");
static_assert(TOKENS_POR_FAIXA == 4 * 16, "wide range has one to four 16-token tiles");
static_assert(ETAPAS_REDUCAO >= 2 && ETAPAS_REDUCAO % 2 == 0,
    "the wide reduction ends with a complete pair of stages");
static_assert(ETAPAS_REDUCAO % 4 == 0,
    "2-stage supersteps in the reduction require ETAPAS_REDUCAO multiple of 4 (20 in Qwen3.8, 16 in Qwen4)");

/**
 * uint4 da reunião de um par de etapas (64 colunas) que cada thread grava nas superetapas da redução (1 a 4 ladrilhos).
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa (1 a 4)
 * @return teto de LADRILHOS*16*BLOCOS_PAR / TAMANHO_BLOCO_REDUCAO
 * @throws Não lança.
 * @llmdoc Com TAMANHO_BLOCO_REDUCAO = 256: em 1 ladrilho (128 posições) e 2 ladrilhos (256 posições), dá 1 uint4/thread
 *   (em 1 ladrilho as threads 128..255 têm ativos=false e descartam a carga de endereço válido); em 3 e 4 ladrilhos
 *   (384 e 512 posições), dá 2 uint4/thread.
 */
template <uint32_t LADRILHOS>
constexpr uint32_t lote_par_reducao() {
    return (LADRILHOS * 16 * BLOCOS_PAR + TAMANHO_BLOCO_REDUCAO - 1) / TAMANHO_BLOCO_REDUCAO;
}

/**
 * Prepara os endereços fixos da reunião de um par de etapas (64 colunas) para as superetapas da redução (1 a 4 ladrilhos).
 * @tparam LADRILHOS ladrilhos de 16 tokens (1 a 4)
 * @param f faixa
 * @param thread índice da thread na CTA
 * @return ReuniaoEtapa<lote_par_reducao<LADRILHOS>()>
 * @throws Não lança.
 * @llmdoc Uma única leitura de 128 B por linha de token (8 blocos de 16 B) alimenta o par par+ímpar na LDS.
 *   Os deslocamentos saem em bytes, como pedir_reuniao_reducao os usa.
 */
template <uint32_t LADRILHOS>
__device__ __forceinline__ ReuniaoEtapa<lote_par_reducao<LADRILHOS>()> preparar_reuniao_par_reducao(FaixaEspecialista f,
    uint32_t thread) {
    constexpr uint32_t LOTE = lote_par_reducao<LADRILHOS>();
    ReuniaoEtapa<LOTE> reuniao;
    #pragma unroll
    for(uint32_t r = 0; r < LOTE; ++r) {
        const uint32_t posicao = thread + r * TAMANHO_BLOCO_REDUCAO, linha = posicao / BLOCOS_PAR;
        reuniao.ativos[r] = linha < LADRILHOS * 16;
        reuniao.validos[r] = linha < f.quantidade;
        reuniao.deslocamentos[r] = ((f.primeira + (reuniao.validos[r] ? linha : 0u)) * PASSO_INTERMEDIARIO +
            (posicao % BLOCOS_PAR) * 8) * uint32_t(sizeof(uint16_t));
    }
    return reuniao;
}

static_assert(uint64_t(TOKENS_MAXIMOS) * PARCELAS * PASSO_INTERMEDIARIO * sizeof(uint16_t) < (1ull << 32),
    "the intermediate byte offset must fit in 32 bits");

/**
 * Emite as cargas do intermediário da reunião de um par de etapas.
 * @tparam LOTE uint4 por thread
 * @param intermediario FP16 permutado da porta/expansão
 * @param reuniao endereços fixos do par, com deslocamentos em bytes (preparar_reuniao_par_reducao)
 * @param inicio_k primeira coluna do par
 * @param brutos destino em registradores, consumido por gravar_reuniao_par_reducao
 * @return void
 * @throws Não lança.
 * @llmdoc Base escalar mais deslocamento de 32 bits: um VGPR por carga viva, e não dois. Posição inativa lê um
 *   endereço válido e não grava.
 */
template <uint32_t LOTE>
__device__ __forceinline__ void pedir_reuniao_reducao(const uint16_t* intermediario, const ReuniaoEtapa<LOTE>& reuniao,
    uint32_t inicio_k, uint4 (&brutos)[LOTE]) {
    #pragma unroll
    for(uint32_t r = 0; r < LOTE; ++r)
        brutos[r] = *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(intermediario) +
            (reuniao.deslocamentos[r] + inicio_k * uint32_t(sizeof(uint16_t))));
}

/**
 * Grava nos dois buffers de etapa (par e ímpar) a reunião de um par de etapas na redução (superetapa de 1 a 4 ladrilhos).
 * @tparam LADRILHOS ladrilhos de 16 tokens (1 a 4)
 * @param reuniao endereços fixos do par
 * @param brutos uint4 emitidos por pedir_reuniao_reducao
 * @param buffers base do par na LDS (par em 0, ímpar em uint4_buffer_superetapa<LADRILHOS>())
 * @param thread índice da thread na CTA
 * @return void
 * @throws Não lança.
 * @llmdoc Os blocos 0..3 vão ao buffer da etapa par e 4..7 ao da ímpar; usa <= 2*2*32*5 = 640 uint4 = 10240 B (cabe em UINT4_LDS_REDUCAO).
 */
template <uint32_t LADRILHOS>
__device__ __forceinline__ void gravar_reuniao_par_reducao(const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()>& reuniao,
    const uint4 (&brutos)[lote_par_reducao<LADRILHOS>()], uint4* buffers, uint32_t thread) {
    constexpr uint32_t LOTE = lote_par_reducao<LADRILHOS>();
    constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
    #pragma unroll
    for(uint32_t r = 0; r < LOTE; ++r) {
        const uint32_t posicao = thread + r * TAMANHO_BLOCO_REDUCAO, bloco = posicao % BLOCOS_PAR;
        if(reuniao.ativos[r]) {
            const uint4 valor = reuniao.validos[r] ? brutos[r] : make_uint4(0,0,0,0);
            buffers[(bloco / BLOCOS_ETAPA) * PASSO_BUF + (posicao / BLOCOS_PAR) * PASSO_LDS_ETAPA +
                    bloco % BLOCOS_ETAPA] = valor;
        }
    }
}

static_assert(TOKENS_POR_FAIXA <= TAMANHO_BLOCO, "one thread per range token waits its turn at the accumulator");

/**
 * Ponteiros do acumulador por token e do seu controle, dentro da área de parcelas.
 * @llmdoc acumulador [M][PASSO_ACUMULADOR] F32 no começo das parcelas (ou [M][OCULTO] na saída F32, com o lançador que termina na saída); contadores [M][BLOCOS_ACUMULADOR] logo depois do acumulador das parcelas; o
 *   bilhete de itens da redução é a palavra seguinte. Contadores e bilhete são zerados pela porta/expansão da mesma
 *   camada; o acumulador não precisa de zero, porque a ordem 0 grava 0.f + parcela sem ler.
 */
struct ControleAcumulador {
    float* acumulador;
    uint32_t passo;  ///< elementos F32 entre linhas: PASSO_ACUMULADOR nas parcelas, OCULTO na saída
    uint32_t* contadores;
    uint32_t* bilhete;
};

/**
 * Monta o controle do acumulador a partir da CSR pronta.
 * @param a CSR; deslocamentos[ESPECIALISTAS] vale 11*M (prefixar_grupos_preparar_faixas confere)
 * @param s área de parcelas
 * @return ponteiros do acumulador, dos contadores e do bilhete
 * @throws Não lança; exige CSR válida (latch de erro desligado).
 * @llmdoc M vem da CSR porque calcular_reducao não recebe a Entrada; é o mesmo e.tokens que a porta usou para
 *   zerar o controle (prefixar_grupos_preparar_faixas liga o latch se forem diferentes, e aí nenhum dos dois kernels roda).
 *   O acumulador é s.acumulador, que o lançador aponta para as parcelas
 *   ou para a saída F32; contadores e bilhete continuam nas parcelas, no mesmo deslocamento.
 */
__device__ __forceinline__ ControleAcumulador obter_controle_acumulador(const Agrupamento& a, const Saidas& s) {
    const uint32_t tokens = a.deslocamentos[ESPECIALISTAS] / PARCELAS;
    uint32_t* const contadores = reinterpret_cast<uint32_t*>(s.parcelas + deslocamento_contadores_acumulador(tokens));
    return {s.acumulador, s.acumulador == s.parcelas ? PASSO_ACUMULADOR : OCULTO, contadores, contadores + size_t(tokens) * BLOCOS_ACUMULADOR};
}

/** Bit da entrada da tabela de linhas que marca a parcela de ordem 0, que não tem soma anterior. */
constexpr uint32_t PRIMEIRA_PARCELA = 1u << 31;
static_assert(uint64_t(TOKENS_MAXIMOS) * PASSO_ACUMULADOR < (1ull << 30), "the row offset and its shift by 2 must fit in the table entry");

/**
 * Posição do token t da faixa na tabela de linhas da LDS.
 * @param t token da faixa, de 0 a TOKENS_POR_FAIXA-1
 * @return ladrilho*16 + (t&1)*8 + (t%16)/2
 * @throws Não lança.
 * @llmdoc O componente c do ladrilho j é do token j*16+2*c+(lane>>4): com esta ordem, os oito tokens que uma meia onda
 *   usa num ladrilho ficam seguidos e saem em duas cargas de 16 B.
 */
__host__ __device__ __forceinline__ constexpr uint32_t posicao_tabela_linhas(uint32_t t) {
    return (t & ~15u) + ((t & 1u) << 3) + ((t >> 1) & 7u);
}

/**
 * Lê da tabela as entradas dos oito tokens de uma meia onda num ladrilho.
 * @param tabela_linhas tabela da faixa
 * @param ladrilho ladrilho de 16 tokens
 * @param meia meia onda, 0 (tokens pares) ou 1 (tokens ímpares)
 * @param entradas recebe as entradas dos tokens ladrilho*16 + 2*c + meia
 * @return void
 * @throws Não lança.
 * @llmdoc Só emite as duas cargas; a espera cai no primeiro uso, depois das cargas dos outros ladrilhos.
 */
__device__ __forceinline__ void ler_tabela_linhas(const uint4* tabela_linhas, uint32_t ladrilho, uint32_t meia,
    uint32_t (&entradas)[8]) {
    const uint4 baixa = tabela_linhas[ladrilho * 4 + meia * 2], alta = tabela_linhas[ladrilho * 4 + meia * 2 + 1];
    entradas[0] = baixa.x; entradas[1] = baixa.y; entradas[2] = baixa.z; entradas[3] = baixa.w;
    entradas[4] = alta.x; entradas[5] = alta.y; entradas[6] = alta.z; entradas[7] = alta.w;
}

/**
 * Endereço do acumulado de um (token, canal), como base uniforme mais deslocamento de 32 bits.
 * @param controle ponteiros do acumulador
 * @param entrada entrada da tabela de linhas: token*passo, com PRIMEIRA_PARCELA descartado pelo deslocamento
 * @param linha canal de saída, de 0 a OCULTO-1
 * @return &acumulador[token*passo+linha]
 * @throws Não lança; exige token < M.
 * @llmdoc O deslocamento em bytes cabe em 32 bits (M*PASSO_ACUMULADOR*4) e a base vem do argumento do
 *   kernel (escalar): a carga e a gravação saem na forma base escalar + deslocamento de um VGPR, em vez de um
 *   endereço de 64 bits (dois VGPR) por acumulado, o que segura os VGPR do epílogo que lê todos os acumulados
 *   antes de gravar. Mesmo endereço, nenhuma operação FP.
 */
__device__ __forceinline__ float* celula_acumulador(const ControleAcumulador& controle, uint32_t entrada, uint32_t linha) {
    return reinterpret_cast<float*>(reinterpret_cast<char*>(controle.acumulador) +
                                    ((entrada << 2) + linha * uint32_t(sizeof(float))));
}

/**
 * Pede o acumulado anterior de um (token, canal).
 * @param controle ponteiros do acumulador
 * @param entrada entrada da tabela de linhas
 * @param linha canal de saída
 * @return bits do acumulado; na ordem 0, bits de um endereço válido qualquer, que acumular_parcela_down descarta
 * @throws Não lança; exige a vez do token (esperar_vez_acumulador).
 * @llmdoc Sem desvio: a ordem 0 e o token além da faixa leem a célula do começo do acumulador, sempre válida, e
 *   todas as cargas do item saem seguidas, com uma espera só.
 */
__device__ __forceinline__ uint32_t pedir_acumulado(const ControleAcumulador& controle, uint32_t entrada, uint32_t linha) {
    const uint32_t descarte = uint32_t(int32_t(entrada) >> 31);
    const uint32_t deslocamento = ((entrada << 2) + linha * uint32_t(sizeof(float))) & ~descarte;
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(controle.acumulador) + deslocamento);
}

/**
 * Vez da thread de um token da faixa no acumulador.
 * @llmdoc contador é o índice token*BLOCOS_ACUMULADOR+bloco; ordem é a posição k da linha compacta em
 *   linhas[token][0..10]. Só as threads 0..quantidade-1 têm vez válida.
 */
struct VezAcumulador {
    uint32_t contador;
    uint32_t ordem;
};

/**
 * Espera que cada token da faixa tenha somado, neste bloco de canais, todas as parcelas anteriores à desta faixa.
 * @param a CSR (tokens por linha compacta e mapa linhas)
 * @param controle contadores do acumulador
 * @param f faixa do item
 * @param bloco bloco de 64 canais do item
 * @param tabela_linhas LDS dedicada para a tabela de linhas da faixa (posicao_tabela_linhas), disjunta de memoria
 * @param thread threadIdx.x tomado no item, depois do laço K na redução larga (indice_thread_item)
 * @return vez da thread (válida só nas threads 0..quantidade-1)
 * @throws Não lança; exige que todo item de índice menor já tenha sido tomado por uma CTA em execução.
 * @llmdoc A thread t < quantidade acha a ordem k da linha primeira+t em linhas[token] (as onze linhas de um token
 *   são distintas) e gira, com s_sleep, até o contador (token, bloco) valer k: as parcelas 0..k-1 do token
 *   neste bloco já estão no acumulador. Progresso: a parcela k-1 é de especialista de ID menor, logo de faixa
 *   anterior, logo de item de índice menor, já tomado pelo bilhete por uma CTA residente cujas dependências também
 *   são de itens menores (indução no menor item inacabado). Depois da barreira, a cerca de aquisição de agente
 *   invalida o L0 e o L1 de cada onda antes de ler o acumulador gravado por outras CTAs.
 *   A porta anterior zerou o controle; a ordem 0 é a única que pode publicar o primeiro avanço.
 *   Ela dispensa somente a consulta ao contador e conserva a participação na barreira
 *   e a aquisição da onda, necessárias também pelas demais ordens. O endereço na tabela de linhas sai
 *   de thread, recalculado no item, e não de um registrador vivo desde a entrada do kernel. Todas as TOKENS_POR_FAIXA
 *   threads gravam a sua entrada: token*passo do acumulador, com PRIMEIRA_PARCELA na ordem 0 e também no token além da faixa, de
 *   modo que toda entrada da tabela leva pedir_acumulado a um endereço válido.
 */
__device__ __forceinline__ VezAcumulador esperar_vez_acumulador(const Agrupamento& a, const ControleAcumulador& controle,
    FaixaEspecialista f, uint32_t bloco, uint4* tabela_linhas, uint32_t thread) {
    VezAcumulador vez{0u, 0u};
    uint32_t entrada = PRIMEIRA_PARCELA;
    if(thread < f.quantidade) {
        const uint32_t linha = f.primeira + thread;
        const uint32_t entrada_csr = a.tokens[linha];
        const uint32_t token = extrair_token_csr(entrada_csr);
        const uint32_t ordem = extrair_ordem_csr(entrada_csr);
        vez = {token * BLOCOS_ACUMULADOR + bloco, ordem};
        if(ordem != 0u) {
            while(__hip_atomic_load(&controle.contadores[vez.contador], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != ordem)
                __builtin_amdgcn_s_sleep(1);
        }
        entrada = token * controle.passo | (ordem == 0u ? PRIMEIRA_PARCELA : 0u);
    }
    if(thread < TOKENS_POR_FAIXA) reinterpret_cast<uint32_t*>(tabela_linhas)[posicao_tabela_linhas(thread)] = entrada;
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return vez;
}

/**
 * Helper canônico de acumulação de uma parcela FP32 no acumulador.
 * @param controle ponteiros do acumulador
 * @param entrada entrada da tabela de linhas do token
 * @param canal canal de saída em [0, OCULTO)
 * @param anterior bits lidos por pedir_acumulado na vez da parcela
 * @param valor_parcela produto FP32 já ponderado pelo coeficiente de roteamento
 * @return void
 * @throws Não lança.
 * @llmdoc Soma ordenada sem contração FP32 (δ = 0): grava anterior + valor_parcela na célula do token e canal. Na
 *   ordem 0, os bits anteriores viram +0.0, e a sequência é 0.f + p0 + p1 + ..., da esquerda para a direita.
 */
__device__ __forceinline__ void acumular_parcela_down(const ControleAcumulador& controle, uint32_t entrada,
    uint32_t canal, uint32_t anterior, float valor_parcela) {
    #pragma clang fp contract(off)
    const uint32_t descarte = uint32_t(int32_t(entrada) >> 31);
    *celula_acumulador(controle, entrada, canal) = __uint_as_float(anterior & ~descarte) + valor_parcela;
}

/**
 * Publica as somas do item no acumulador e passa a vez à parcela seguinte de cada token.
 * @param controle contadores do acumulador
 * @param f faixa do item
 * @param vez vez da thread devolvida por esperar_vez_acumulador
 * @return void
 * @throws Não lança.
 * @llmdoc Cada onda espera as próprias gravações chegarem ao L2 (cerca de liberação de agente) antes da barreira;
 *   só então a thread de cada token grava ordem+1 no contador. A barreira também libera a tabela de linhas
 *   para o item seguinte.
 */
__device__ __forceinline__ void liberar_vez_acumulador(const ControleAcumulador& controle, FaixaEspecialista f,
    VezAcumulador vez) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if(threadIdx.x < f.quantidade)
        __hip_atomic_store(&controle.contadores[vez.contador], vez.ordem + 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
}

/**
 * Produto do coeficiente de roteamento pela projeção, a parcela F32 da base.
 * @param coeficiente coeficiente da linha compacta
 * @param valor projeção acumulada da linha no canal
 * @return coeficiente*valor arredondado em F32
 * @throws Não lança.
 * @llmdoc Sem contração: o produto não pode virar FMA com a soma no acumulador, porque a base grava o produto
 *   arredondado como parcela e só depois o soma.
 */
__device__ __forceinline__ float produto_parcela(float coeficiente, float valor) {
    #pragma clang fp contract(off)
    return coeficiente * valor;
}

/**
 * Projeção VALU de uma faixa inteira com até oito tokens.
 * @param a CSR e coeficientes
 * @param b bancos MXFP4
 * @param s intermediário e parcelas
 * @param f faixa
 * @param bloco_linhas bloco de 64 linhas
 * @param memoria LDS para oito linhas de intermediário
 * @param tabela_linhas LDS dedicada para a tabela de linhas da faixa (posicao_tabela_linhas), disjunta de memoria
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc O peso de cada grupo é desquantizado uma vez (desquantizar_grupo_bytes, 40
 *   VALU por grupo, mesmos pares da f3moe::desquantizar_grupo) e reaproveitado nos
 *   tokens. As quatro posições de verify mantêm a redução somar_grupo<4>. Os oito
 *   coeficientes da faixa são pedidos uma vez por item, antes dos dois ladrilhos
 *   (sem espera em série por token entre
 *   a carga e a gravação); token além da faixa lê o coeficiente da primeira linha
 *   (endereço válido) e não grava. Mesmo produto por parcela: bits iguais. Os produtos
 *   ficam em registrador e, com a tabela de linhas em LDS própria, cada um é somado
 *   ao acumulador do token na sua vez (esperar_vez_acumulador, acumular_parcela_down,
 *   liberar_vez_acumulador), com todas as cargas do acumulador antes das gravações.
 *   Os índices da thread saem de indice_thread_item no item (não ficam vivos desde a entrada do kernel através
 *   dos laços K da redução larga) e produtos/anteriores começam em zero no item: só são lidos onde foram
 *   gravados, então o zero nunca chega a uma soma, e nenhum valor indefinido atravessa o laço de itens.
 *   antecipar é chamada uma vez, logo antes de esperar_vez_acumulador (faixa antecipada).
 * @tparam Antecipar functor sem argumentos chamado antes da espera da vez
 * @param antecipar pedido antecipado do item seguinte
 */
template <typename Antecipar>
__device__ __forceinline__ void reducao_pequena(Agrupamento a, Bancos b, Saidas s, FaixaEspecialista f,
    uint32_t bloco_linhas, uint4* memoria, uint4* tabela_linhas, Antecipar antecipar) {
    using namespace f3moe;
    using GeometriaReducao = Geometria<INTERMEDIARIO, OCULTO, 4>;
    const uint4* origem = reinterpret_cast<const uint4*>(s.intermediario + size_t(f.primeira)*PASSO_INTERMEDIARIO);
    float coeficientes[8];
    #pragma unroll
    for(uint32_t j = 0; j < 8; ++j) coeficientes[j] = a.coeficientes[f.primeira + (j < f.quantidade ? j : 0u)];
    float produtos[2][8];
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho)
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j) produtos[ladrilho][j] = 0.f;
    const uint32_t thread = indice_thread_item();
    // A LDS fica sem folga; na memória, cada linha anterior acrescenta a folga de PASSO_INTERMEDIARIO.
    for(uint32_t i = thread; i < f.quantidade*(INTERMEDIARIO/8); i += TAMANHO_BLOCO_REDUCAO)
        memoria[i] = origem[i + i / (INTERMEDIARIO/8) * ((PASSO_INTERMEDIARIO - INTERMEDIARIO)/8)];
    __syncthreads();
    const uint32_t onda = thread/32, lane = thread%32, lado = lane%4;
    const uint8_t* pesos = b.reducao + size_t(f.especialista)*BYTES_PESO;
    const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_ESCALA));
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho) {
        const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + ladrilho*8 + lane/4;
        uint4 valores[GeometriaReducao::T];
        uint32_t expoentes[GeometriaReducao::T];
        #pragma unroll
        for(uint32_t q = 0; q < GeometriaReducao::T; ++q) {
            const uint32_t grupo = lado+4*q;
            valores[q] = carregar_peso(pesos+GeometriaReducao::desl_peso(linha,grupo));
        }
        const uint32_t w32_base = (exp_off_s >> 5) + (linha / 8u) * uint32_t(GeometriaReducao::T);
        mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE_GRANDE, int(GeometriaReducao::T)>(
            b.escala_reducao, w32_base, lane, expoentes);
        float acumulados[8];
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j) acumulados[j] = 0.f;
        #pragma unroll
        for(uint32_t q = 0; q < GeometriaReducao::T; ++q) {
            uint32_t pares[16];
            desquantizar_grupo_bytes(valores[q],pares);
            const float escala = escala_grupo(expoentes[q]);
            #pragma unroll
            for(uint32_t j = 0; j < 8; ++j)
                if(j < f.quantidade) acumulados[j] = fmaf(produto_grupo(pares,
                    memoria+j*(INTERMEDIARIO/8)+(lado+4*q)*4,0.f),escala,acumulados[j]);
        }
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j) {
            if(j < f.quantidade) {
                const float valor = somar_grupo<4>(acumulados[j]);
                produtos[ladrilho][j] = produto_parcela(coeficientes[j], valor);
            }
        }
    }
    const ControleAcumulador controle = obter_controle_acumulador(a, s);
    antecipar();
    const VezAcumulador vez = esperar_vez_acumulador(a, controle, f, bloco_linhas, tabela_linhas,
        thread);
    uint32_t entradas[2][8], anteriores[2][8];
    #pragma unroll
    for(uint32_t meia = 0; meia < 2; ++meia) ler_tabela_linhas(tabela_linhas, 0u, meia, entradas[meia]);
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho)
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j) anteriores[ladrilho][j] = 0u;
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho) {
        const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + ladrilho*8 + lane/4;
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j)
            if(lado == 0 && j < f.quantidade)
                anteriores[ladrilho][j] = pedir_acumulado(controle, entradas[j & 1u][j >> 1], linha);
    }
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho) {
        const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + ladrilho*8 + lane/4;
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j)
            if(lado == 0 && j < f.quantidade)
                acumular_parcela_down(controle, entradas[j & 1u][j >> 1], linha,
                    anteriores[ladrilho][j], produtos[ladrilho][j]);
    }
    liberar_vez_acumulador(controle, f, vez);
}

/** Peso de um grupo K32 da redução em voo entre etapas WMMA: um vetor de 1, a forma que bytes_grupo recebe. */
struct PesosEtapaReducao {
    uint4 brutos[1];
};

/**
 * Códigos E8M0 de todos os pares de etapas de um item na lane, um byte por par, do primeiro ao último.
 * @llmdoc A lane usa um grupo K32 por par (o par nas lanes 0..15, o ímpar nas 16..31): são ETAPAS_REDUCAO/2 códigos,
 *   em 2 VGPR no Qwen4 e 3 no Flash-Next.
 */
struct EscalasItemReducao {
    static constexpr uint32_t PALAVRAS = (ETAPAS_REDUCAO / 2 + 3) / 4;
    uint32_t palavras[PALAVRAS];
};

/**
 * Decodifica no prólogo os códigos E8M0 que a lane usa no item inteiro.
 * @param banco banco Delta-E8M0 da redução
 * @param inicio primeira escala do especialista no banco
 * @param linha canal de saída da lane
 * @param lane via da onda
 * @return códigos do item, um byte por par de etapas
 * @throws Não lança; exige banco e índices válidos.
 * @llmdoc Nos pesos do Qwen4, de 37% a 93% dos pedidos de uma onda têm alguma escala fora da base, e cada uma custaria
 *   três cargas em série dentro do laço K. Em lote, o item inteiro paga essas três idas uma vez, no prólogo.
 */
__device__ __forceinline__ EscalasItemReducao preparar_escalas_reducao(const uint8_t* banco, uint32_t inicio,
    uint32_t linha, uint32_t lane) {
    using GeometriaReducao = f3moe::Geometria<INTERMEDIARIO, OCULTO, 4>;
    constexpr uint32_t PARES = ETAPAS_REDUCAO / 2;
    uint32_t indices[PARES], codigos[PARES];
    #pragma unroll
    for(uint32_t p = 0; p < PARES; ++p) indices[p] = inicio + GeometriaReducao::desl_escala(linha, 2*p + lane/16);
    mxfp4_delta_e8m0::decodificar_escalas_lote_delta_e8m0<NUM_SB_MOE_GRANDE>(banco, indices, codigos);
    EscalasItemReducao escalas;
    #pragma unroll
    for(uint32_t w = 0; w < EscalasItemReducao::PALAVRAS; ++w) escalas.palavras[w] = 0u;
    #pragma unroll
    for(uint32_t p = 0; p < PARES; ++p) escalas.palavras[p/4] |= codigos[p] << (8*(p%4));
    return escalas;
}

/**
 * Tira o código E8M0 do par corrente e avança para o seguinte.
 * @param escalas códigos do item; sai deslocado de um byte
 * @return código E8M0 do par corrente
 * @throws Não lança; exige no máximo ETAPAS_REDUCAO/2 chamadas por item.
 * @llmdoc Os pares são consumidos em ordem crescente, então basta deslocar as palavras (v_alignbyte_b32).
 */
__device__ __forceinline__ uint32_t consumir_escala_reducao(EscalasItemReducao& escalas) {
    const uint32_t codigo = escalas.palavras[0] & 0xFFu;
    #pragma unroll
    for(uint32_t w = 0; w + 1 < EscalasItemReducao::PALAVRAS; ++w)
        escalas.palavras[w] = __builtin_amdgcn_alignbyte(escalas.palavras[w + 1], escalas.palavras[w], 1u);
    escalas.palavras[EscalasItemReducao::PALAVRAS - 1] >>= 8;
    return codigo;
}

/**
 * Emite a carga assíncrona do peso de um grupo K32 da redução.
 * @param pesos banco MXFP4 do especialista
 * @param linha canal de saída da lane
 * @param grupo grupo K32 da lane (2*par + lane/16 na redução larga)
 * @return PesosEtapaReducao carga emitida em voo
 * @throws Não lança; exige banco e índices válidos.
 * @llmdoc A espera cai no primeiro uso, fixar_peso.
 */
__device__ __forceinline__ PesosEtapaReducao pedir_pesos_reducao(const uint8_t* pesos, uint32_t linha, uint32_t grupo) {
    PesosEtapaReducao p;
    p.brutos[0] = f3moe::carregar_peso<false>(pesos + f3moe::Geometria<INTERMEDIARIO, OCULTO, 4>::desl_peso(linha, grupo));
    return p;
}

/**
 * WMMA de um grupo K32 da redução larga sobre todos os ladrilhos.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @param pares pares FP16 do grupo da etapa, iguais aos de f3moe::desquantizar_grupo, em todas as lanes
 * @param escala escala E8M0 do grupo da etapa no canal da lane
 * @param leitura buffer com o intermediário da etapa, já cercado por barreira
 * @param acumulados acumuladores por ladrilho
 * @param lane via da onda, tirada do índice tomado no item
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc O mesmo grupo_wmma_tokens por ladrilho da base, com os pontos de ordem dos acumuladores e o acumulador
 *   zero embutido no primeiro WMMA de cada cadeia.
 */
template <uint32_t LADRILHOS>
__device__ __forceinline__ void somar_grupo_reducao(const uint32_t (&pares)[16], float escala, const uint4* leitura,
    f3moe::real8 (&acumulados)[LADRILHOS], uint32_t lane) {
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        grupo_wmma_tokens(pares,leitura + (j*16+(lane&15))*PASSO_LDS_ETAPA,escala,acumulados[j]);
        fixar_acumulador(acumulados[j]);
    }
}

/**
 * Desquantiza os pesos da etapa par da redução, com a troca entre meias ondas por ds_swizzle_b32 e os pesos do
 * par seguinte pedidos na etapa par.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam ULTIMO_PAR verdadeiro no último par (não pede pesos futuros)
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do item, consumidos um par por vez
 * @param linha canal de saída da lane
 * @param etapa índice da etapa par
 * @param leitura buffer da etapa par na LDS
 * @param atuais pesos do par corrente (esperados aqui)
 * @param seguintes pesos do par seguinte (pedidos aqui fora do último par)
 * @param impar saída: bytes altos e código/escala do grupo ímpar para a etapa seguinte
 * @param acumulados acumuladores por ladrilho
 * @param lane via da onda, tirada do índice tomado no item
 * @return void
 * @throws Não lança.
 * @llmdoc Mesma troca entre meias ondas e mesma antecipação de pesos da porta larga (porta_expansao.h).
 */
template <uint32_t LADRILHOS, bool ULTIMO_PAR>
__device__ __forceinline__ void computar_etapa_par_reducao(const uint8_t* pesos, EscalasItemReducao& escalas,
    uint32_t linha, uint32_t etapa, const uint4* leitura, PesosEtapaReducao& atuais, PesosEtapaReducao& seguintes,
    BytesGrupo<1>& impar, f3moe::real8 (&acumulados)[LADRILHOS], uint32_t lane) {
    using namespace f3moe;
    if constexpr (!ULTIMO_PAR) {
        seguintes = pedir_pesos_reducao(pesos, linha, etapa + 2 + lane / 16);
        __builtin_amdgcn_sched_barrier(0);
    }
    uint32_t codigos[1] = {consumir_escala_reducao(escalas)};
    fixar_peso(atuais.brutos[0], codigos[0]);
    BytesGrupo<1> proprios = bytes_grupo(atuais.brutos, codigos);
    BytesGrupo<1> outros;
    trocar_meias_ondas_swizzle(proprios, outros);
    const float escala = escala_etapa_swizzle(proprios, outros, 0u, 0u);
    uint32_t pares[16];
    pares_etapa(outros, proprios, 0u, seletores_meia_onda(lane), pares);
    impar = bytes_grupo_impar(proprios, outros);
    impar.codigos[0] = outros.codigos[0];
    fixar_bytes_grupo(impar);
    somar_grupo_reducao<LADRILHOS>(pares, escala, leitura, acumulados, lane);
}

/**
 * Consome os bytes ímpares já preparados na etapa par e executa o WMMA da etapa ímpar da redução.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @param leitura buffer da etapa ímpar na LDS
 * @param impar bytes altos e código/escala do grupo ímpar
 * @param acumulados acumuladores por ladrilho
 * @param lane via da onda, tirada do índice tomado no item
 * @return void
 * @throws Não lança.
 * @llmdoc Mesmos pares FP16 e escala da etapa par; impar.codigos[0] já guarda os bits FP32 da escala.
 */
template <uint32_t LADRILHOS>
__device__ __forceinline__ void computar_etapa_impar_reducao(const uint4* leitura, const BytesGrupo<1>& impar,
    f3moe::real8 (&acumulados)[LADRILHOS], uint32_t lane) {
    using namespace f3moe;
    uint32_t pares[16];
    #pragma unroll
    for(uint32_t d = 0; d < 4; ++d) pares_dos_bytes(impar.pares[0][d], impar.impares[0][d], pares + 4 * d);
    const float escala = __uint_as_float(impar.codigos[0]);
    somar_grupo_reducao<LADRILHOS>(pares, escala, leitura, acumulados, lane);
}

/**
 * Superetapa de dois pares de etapas K32 (128 colunas) na redução larga de 1 ou 2 ladrilhos: 1 barreira LDS a cada 4 etapas.
 * @tparam LADRILHOS ladrilhos de 16 tokens (1 ou 2)
 * @tparam ULTIMA verdadeiro na última superetapa (sem carga nem gravação futura)
 * @param intermediario FP16 permutado da porta/expansão
 * @param reuniao endereços fixos da reunião de um par
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do item, consumidos um par por vez
 * @param linha canal de saída da lane
 * @param etapa índice da primeira etapa da superetapa (0, 4, ..., ETAPAS_REDUCAO - 4)
 * @param leitura conjunto de 4 buffers de etapa (par0, ímpar0, par1, ímpar1) já cercado
 * @param escrita outro conjunto de 4 buffers na LDS
 * @param pesos_a pesos do par0 (entrada) e do par0 da superetapa seguinte (saída se !ULTIMA)
 * @param pesos_b pesos do par1 da superetapa
 * @param impar bytes altos do grupo ímpar
 * @param acumulados acumuladores por ladrilho
 * @param thread índice da thread na CTA
 * @return void
 * @throws Não lança.
 * @llmdoc Aproveita os 20.480 B já reservados de LDS (UINT4_LDS_REDUCAO = 1280 uint4) para cortar 2× as barreiras
 *   LDS em LADRILHOS = 1 e 2 mantendo a mesma sequência de grupos K32 e δ = 0.
 */
template <uint32_t LADRILHOS, bool ULTIMA>
__device__ __forceinline__ void superetapa2_reducao_larga(const uint16_t* intermediario,
    const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()>& reuniao, const uint8_t* pesos, EscalasItemReducao& escalas,
    uint32_t linha, uint32_t etapa, const uint4* leitura, uint4* escrita, PesosEtapaReducao& pesos_a,
    PesosEtapaReducao& pesos_b, BytesGrupo<1>& impar, f3moe::real8 (&acumulados)[LADRILHOS], uint32_t thread) {
    static_assert(LADRILHOS == 1 || LADRILHOS == 2, "2-pair superstep only fits in LDS for 1 or 2 tiles");
    constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
    uint4 brutos_par0[lote_par_reducao<LADRILHOS>()];
    uint4 brutos_par1[lote_par_reducao<LADRILHOS>()];
    computar_etapa_par_reducao<LADRILHOS,false>(pesos,escalas,linha,etapa,leitura,pesos_a,pesos_b,impar,acumulados,thread % 32);
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_impar_reducao<LADRILHOS>(leitura + PASSO_BUF,impar,acumulados,thread % 32);
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_par_reducao<LADRILHOS,ULTIMA>(pesos,escalas,linha,etapa + 2,leitura + 2 * PASSO_BUF,
        pesos_b,pesos_a,impar,acumulados,thread % 32);
    if constexpr (!ULTIMA) {
        pedir_reuniao_reducao(intermediario, reuniao, (etapa + 4) * COLUNAS_ETAPA, brutos_par0);
        pedir_reuniao_reducao(intermediario, reuniao, (etapa + 6) * COLUNAS_ETAPA, brutos_par1);
    }
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_impar_reducao<LADRILHOS>(leitura + 3 * PASSO_BUF,impar,acumulados,thread % 32);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (!ULTIMA) {
        gravar_reuniao_par_reducao<LADRILHOS>(reuniao, brutos_par0, escrita, thread);
        gravar_reuniao_par_reducao<LADRILHOS>(reuniao, brutos_par1, escrita + 2 * PASSO_BUF, thread);
        barreira_lds();
    }
}

/**
 * Superetapa de um par de etapas K32 (64 colunas) na redução larga de 3 ou 4 ladrilhos: 1 barreira LDS por par .
 * @tparam LADRILHOS ladrilhos de 16 tokens (3 ou 4)
 * @tparam ULTIMA verdadeiro no último par (sem carga nem gravação futura)
 * @param intermediario FP16 permutado da porta/expansão
 * @param reuniao endereços fixos da reunião de um par
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do item, consumidos um par por vez
 * @param linha canal de saída da lane
 * @param etapa índice da etapa par (0, 2, ..., ETAPAS_REDUCAO - 2)
 * @param leitura par de buffers (par em 0, ímpar em PASSO_BUF) já cercado
 * @param escrita outro par de buffers na LDS
 * @param pesos_atuais pesos do par corrente
 * @param pesos_seguintes pesos do par seguinte
 * @param impar bytes altos do grupo ímpar
 * @param acumulados acumuladores por ladrilho
 * @param thread índice da thread na CTA
 * @return void
 * @throws Não lança.
 * @llmdoc Instanciada para LADRILHOS = 3 e 4 (LADRILHOS = 1 e 2 usam superetapa2_reducao_larga de 2 pares por barreira),
 *   mantendo 4*PASSO_BUF <= UINT4_LDS_REDUCAO (20480 B) e δ = 0.
 */
template <uint32_t LADRILHOS, bool ULTIMA>
__device__ __forceinline__ void superetapa_reducao_larga(const uint16_t* intermediario,
    const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()>& reuniao, const uint8_t* pesos, EscalasItemReducao& escalas,
    uint32_t linha, uint32_t etapa, const uint4* leitura, uint4* escrita, PesosEtapaReducao& pesos_atuais,
    PesosEtapaReducao& pesos_seguintes, BytesGrupo<1>& impar, f3moe::real8 (&acumulados)[LADRILHOS], uint32_t thread) {
    constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
    uint4 brutos_par[lote_par_reducao<LADRILHOS>()];
    computar_etapa_par_reducao<LADRILHOS,ULTIMA>(pesos,escalas,linha,etapa,leitura,pesos_atuais,
        pesos_seguintes,impar,acumulados,thread % 32);
    if constexpr (!ULTIMA) {
        pedir_reuniao_reducao(intermediario, reuniao, (etapa + 2) * COLUNAS_ETAPA, brutos_par);
    }
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_impar_reducao<LADRILHOS>(leitura + PASSO_BUF, impar, acumulados,thread % 32);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (!ULTIMA) {
        gravar_reuniao_par_reducao<LADRILHOS>(reuniao, brutos_par, escrita, thread);
        barreira_lds();
    }
}

/**
 * Projeção WMMA dos especialistas grandes, até 64 tokens por faixa.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, (quantidade+15)/16, de 1 a 4
 * @param a CSR e coeficientes
 * @param b bancos MXFP4
 * @param s intermediário e parcelas
 * @param f faixa
 * @param bloco_linhas bloco de 64 linhas
 * @param memoria LDS com UINT4_LDS_REDUCAO uint4 (dois pares de buffers de etapa)
 * @param tabela_linhas LDS dedicada para a tabela de linhas da faixa (posicao_tabela_linhas), disjunta de memoria
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc Cada peso alimenta até quatro ladrilhos de tokens; a soma FP32 por
 *   grupo K32 é a da sequência de grupo_wmma da F3, sem reduzir precisão.
 *   Prólogo e laço K:
 *   - Com LADRILHOS <= 2 (1 ou 2 ladrilhos): o prólogo carrega os 2 primeiros pares (etapas 0..3) em conj_a (conj_b
 *     fica em memoria + 4*PASSO_BUF, ocupando 1280 uint4 = 20480 B com L = 2) com o peso do par 0 em voo e uma
 *     barreira de LDS; o laço anda em superetapa2_reducao_larga (2 pares = 4 etapas K32 por barreira), alternando
 *     conj_a/conj_b conforme a paridade de ETAPAS_REDUCAO/4 (5 superetapas no Flash-Next, 4 no Qwen4), com a última
 *     superetapa fora do laço (ULTIMA = true) sem cargas/gravações futuras.
 *   - Com LADRILHOS >= 3 (3 ou 4 ladrilhos): o prólogo carrega o par 0 em par_a (par_b em memoria + 2*PASSO_BUF) com
 *     o peso do par 0 em voo e barreira de LDS; o laço anda em superetapa_reducao_larga (1 par por barreira) com o
 *     último par fora do laço (ULTIMA = true).
 *   Em ambos os caminhos, o peso do par seguinte sai no topo da etapa par e a última superetapa (ULTIMA = true)
 *   dispensa a barreira de LDS final porque tabela_linhas mora em LDS dedicada e esperar_vez_acumulador
 *   sincroniza todas as ondas antes do próximo item.
 *   Epílogo: o componente c do ladrilho j corresponde ao token j*16+2*c+(lane>>4),
 *   no canal da via. Cada via lê o coeficiente do token j*16+(lane&15), usando a
 *   primeira linha da faixa como retorno válido para um token além da quantidade.
 *   Todas as 32 vias transportam os bits uint32_t pela fonte 2*c+(lane>>4), sempre
 *   em 0..15: essa fonte leu exatamente o token do componente consumidor, inclusive
 *   seu retorno de cauda. Os bit_cast não fazem operação ou arredondamento FP.
 *   A tabela completa de LADRILHOS*8 coeficientes da via fica pronta antes da
 *   primeira gravação de parcela, sem intercalar cargas e gravações. Só o token
 *   válido publica o produto original pelo acumulador; cada meia onda grava 64 B
 *   contíguos da mesma linha. Ordem FP, produto e endereço de saída são preservados.
 *   Com tabela_linhas em LDS dedicada, após o laço K a faixa forma o mesmo produto sem contração
 *   (produto_parcela), espera diretamente a vez de cada token (esperar_vez_acumulador, cuja barreira sincroniza o fim
 *   das leituras de memoria), lê a tabela de linhas inteira, pede todos os acumulados anteriores de uma vez (sem volta
 *   à LDS por token), grava anterior + produto
 *   (acumular_parcela_down) na linha do token no acumulador e passa a vez (liberar_vez_acumulador).
 *   Índices da thread: o prólogo os tira de indice_thread_item no começo do item e o epílogo de outra chamada
 *   depois da etapa terminal, de modo que nada que só o epílogo lê fica vivo através do laço K. O teste
 *   j*16+2*c+(lane>>4) < quantidade vira 2*c+j*16 < quantidade-(lane>>4) (quantidade >= 1 e lane>>4 <= 1,
 *   sem volta por baixo), com a constante no literal da comparação; o teste j*16+(lane&15) < quantidade do
 *   coeficiente vira j*16 < quantidade-(lane&15) em inteiro com sinal. Mesmas comparações, mesmos endereços,
 *   mesmas operações de ponto flutuante na mesma ordem.
 *   antecipar é chamada uma vez no epílogo, depois das cargas dos coeficientes e logo antes de
 *   esperar_vez_acumulador (faixa antecipada): fora do laço K, sem registrador vivo através dele.
 * @tparam Antecipar functor sem argumentos chamado antes da espera da vez
 * @param antecipar pedido antecipado do item seguinte
 */
template <uint32_t LADRILHOS, typename Antecipar>
__device__ __forceinline__ void reducao_larga(Agrupamento a, Bancos b, Saidas s, FaixaEspecialista f,
    uint32_t bloco_linhas, uint4* memoria, uint4* tabela_linhas, Antecipar antecipar) {
    using namespace f3moe;
    static_assert(LADRILHOS >= 1 && LADRILHOS <= 4, "wide range has one to four tiles");
    const uint32_t thread = indice_thread_item();
    const uint32_t onda = thread/32, lane = thread%32;
    const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + (lane&15);
    const uint8_t* const pesos = b.reducao+size_t(f.especialista)*BYTES_PESO;
    const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_ESCALA));
    real8 acumulados[LADRILHOS];
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j)
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) acumulados[j][c] = 0.f;
    PesosEtapaReducao pesos_a, pesos_b;
    EscalasItemReducao escalas;
    BytesGrupo<1> impar;
    {  // laço K em superetapas; o bloco encerra a vida da reunião e dos buffers antes do epílogo
        constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
        const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()> reuniao_par = preparar_reuniao_par_reducao<LADRILHOS>(f, thread);
        if constexpr (LADRILHOS <= 2) {
            static_assert(ETAPAS_REDUCAO >= 8 && ETAPAS_REDUCAO % 4 == 0,
                "ETAPAS_REDUCAO must be a multiple of 4 >= 8 for a superstage of 2 pairs");
            static_assert(8 * PASSO_BUF <= UINT4_LDS_REDUCAO,
                "superstep double buffer of 2 pairs must fit in the reduction LDS");
            uint4* const conj_a = memoria;
            uint4* const conj_b = memoria + 4 * PASSO_BUF;
            {
                uint4 brutos0[lote_par_reducao<LADRILHOS>()];
                uint4 brutos1[lote_par_reducao<LADRILHOS>()];
                pedir_reuniao_reducao(s.intermediario, reuniao_par, 0, brutos0);
                pedir_reuniao_reducao(s.intermediario, reuniao_par, 2 * COLUNAS_ETAPA, brutos1);
                pesos_a = pedir_pesos_reducao(pesos, linha, lane / 16);
                escalas = preparar_escalas_reducao(b.escala_reducao, exp_off_s, linha, lane);
                gravar_reuniao_par_reducao<LADRILHOS>(reuniao_par, brutos0, conj_a, thread);
                gravar_reuniao_par_reducao<LADRILHOS>(reuniao_par, brutos1, conj_a + 2 * PASSO_BUF, thread);
            }
            barreira_lds();
            if constexpr ((ETAPAS_REDUCAO / 4) % 2 == 1) {
                #pragma unroll 1
                for(uint32_t etapa = 0; etapa + 4 < ETAPAS_REDUCAO; etapa += 8) {
                    superetapa2_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
                    superetapa2_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa + 4, conj_b, conj_a, pesos_a, pesos_b, impar, acumulados, thread);
                }
                superetapa2_reducao_larga<LADRILHOS,true>(s.intermediario, reuniao_par, pesos, escalas, linha,
                    ETAPAS_REDUCAO - 4, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
            } else {
                #pragma unroll 1
                for(uint32_t etapa = 0; etapa + 8 < ETAPAS_REDUCAO; etapa += 8) {
                    superetapa2_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
                    superetapa2_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa + 4, conj_b, conj_a, pesos_a, pesos_b, impar, acumulados, thread);
                }
                superetapa2_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                    ETAPAS_REDUCAO - 8, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
                superetapa2_reducao_larga<LADRILHOS,true>(s.intermediario, reuniao_par, pesos, escalas, linha,
                    ETAPAS_REDUCAO - 4, conj_b, conj_a, pesos_a, pesos_b, impar, acumulados, thread);
            }
        } else {
            static_assert(4 * PASSO_BUF <= UINT4_LDS_REDUCAO, "superstep double buffer must fit in the reduction LDS");
            uint4* const par_a = memoria;
            uint4* const par_b = memoria + 2 * PASSO_BUF;
            {
                uint4 brutos_par[lote_par_reducao<LADRILHOS>()];
                pedir_reuniao_reducao(s.intermediario, reuniao_par, 0, brutos_par);
                pesos_a = pedir_pesos_reducao(pesos, linha, lane / 16);
                escalas = preparar_escalas_reducao(b.escala_reducao, exp_off_s, linha, lane);
                gravar_reuniao_par_reducao<LADRILHOS>(reuniao_par, brutos_par, par_a, thread);
            }
            barreira_lds();
            #pragma unroll 1
            for(uint32_t etapa = 0; etapa + 4 < ETAPAS_REDUCAO; etapa += 4) {
                superetapa_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha, etapa,
                    par_a, par_b, pesos_a, pesos_b, impar, acumulados, thread);
                superetapa_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha, etapa + 2,
                    par_b, par_a, pesos_b, pesos_a, impar, acumulados, thread);
            }
            superetapa_reducao_larga<LADRILHOS,false>(s.intermediario, reuniao_par, pesos, escalas, linha, ETAPAS_REDUCAO - 4,
                par_a, par_b, pesos_a, pesos_b, impar, acumulados, thread);
            superetapa_reducao_larga<LADRILHOS,true>(s.intermediario, reuniao_par, pesos, escalas, linha, ETAPAS_REDUCAO - 2,
                par_b, par_a, pesos_b, pesos_a, impar, acumulados, thread);
        }
    }
    const uint32_t thread_epilogo = indice_thread_item();
    const uint32_t lane_epilogo = thread_epilogo % 32, meia_epilogo = lane_epilogo >> 4;
    const int32_t limite_lidos = int32_t(f.quantidade) - int32_t(lane_epilogo & 15);
    const uint32_t limite_componentes = f.quantidade - meia_epilogo;
    uint32_t bits_coef[LADRILHOS];
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        const uint32_t token_lido = j*16 + (lane_epilogo&15);
        bits_coef[j] = __builtin_bit_cast(uint32_t,
            a.coeficientes[f.primeira + (int32_t(j*16) < limite_lidos ? token_lido : 0u)]);
    }
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) {
            const uint32_t via_fonte = 2*c + meia_epilogo;
            const float coef = __builtin_bit_cast(float, __shfl(bits_coef[j], via_fonte, 32));
            acumulados[j][c] = produto_parcela(coef, acumulados[j][c]);
        }
    }
    const ControleAcumulador controle = obter_controle_acumulador(a, s);
    antecipar();
    const VezAcumulador vez = esperar_vez_acumulador(a, controle, f, bloco_linhas, tabela_linhas,
        thread_epilogo);
    uint32_t entradas[LADRILHOS][8], anteriores[LADRILHOS][8];
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) ler_tabela_linhas(tabela_linhas, j, meia_epilogo, entradas[j]);
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j)
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) anteriores[j][c] = pedir_acumulado(controle, entradas[j][c], linha);
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j)
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c)
            if(j + 1 < LADRILHOS || j*16 + 2*c < limite_componentes)
                acumular_parcela_down(controle, entradas[j][c], linha, anteriores[j][c], acumulados[j][c]);
    liberar_vez_acumulador(controle, f, vez);
}

/**
 * Um item da redução: faixa e bloco de CANAIS_ITEM_REDUCAO canais, no corpo pequeno ou largo.
 * @tparam Antecipar functor sem argumentos chamado antes da espera da vez
 * @param a CSR e coeficientes
 * @param b bancos MXFP4
 * @param s intermediário e acumulador
 * @param f faixa do item
 * @param bloco bloco de canais do item
 * @param memoria LDS com UINT4_LDS_REDUCAO uint4
 * @param tabela_linhas LDS dedicada para a tabela de linhas da faixa
 * @param antecipar pedido antecipado do item seguinte
 * @return void
 * @throws Não lança.
 * @llmdoc A faixa larga tem de 1 a 64 tokens (prefixar_grupos_preparar_faixas corta em TOKENS_POR_FAIXA), logo de 1 a
 *   4 ladrilhos: o último ramo é exatamente o caso de quatro.
 */
template <typename Antecipar>
__device__ __forceinline__ void executar_item_reducao(Agrupamento a, Bancos b, Saidas s, FaixaEspecialista f,
    uint32_t bloco, uint4* memoria, uint4* tabela_linhas, Antecipar antecipar) {
    const uint32_t ladrilhos = (f.quantidade+15)/16;
    if(f.pequeno) reducao_pequena(a,b,s,f,bloco,memoria,tabela_linhas,antecipar);
    else if(ladrilhos == 1) reducao_larga<1>(a,b,s,f,bloco,memoria,tabela_linhas,antecipar);
    else if(ladrilhos == 2) reducao_larga<2>(a,b,s,f,bloco,memoria,tabela_linhas,antecipar);
    else if(ladrilhos == 3) reducao_larga<3>(a,b,s,f,bloco,memoria,tabela_linhas,antecipar);
    else reducao_larga<4>(a,b,s,f,bloco,memoria,tabela_linhas,antecipar);
}

/**
 * Executa uma grade limitada sobre os blocos de saída de todas as faixas.
 * @param a CSR pronta
 * @param b bancos
 * @param s intermediário e acumulador
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc LDS de UINT4_LDS_REDUCAO uint4 para o intermediário mais tabela_linhas dedicada;
 *   cada parcela tem exatamente um escritor. As barreiras de esperar_vez_acumulador e
 *   liberar_vez_acumulador cercam todas as leituras de LDS do item antes da volta seguinte. Os itens são tomados em
 *   ordem crescente por um bilhete atômico (thread 0, transmitido pela LDS): todo item
 *   menor que um item tomado já foi tomado por uma CTA em execução, o que dá progresso à espera da vez no
 *   acumulador mesmo se nem todas as CTAs da grade estiverem residentes. Cada CTA tem no máximo um item futuro em
 *   mãos: bilhete_lido e faixa_lida são gravados pela thread 0 em antecipar_faixa (depois da barreira de prólogo do
 *   item corrente e antes das barreiras de esperar_vez_acumulador e liberar_vez_acumulador), sem barreira extra no fim
 *   da volta. A ordem das somas de cada parcela não depende de qual CTA faz o item.
 *   amdgpu_waves_per_eu(12) pede ao alocador pelo menos 12 ondas por SIMD (no máximo 120 VGPR no gfx1151, arquivo de
 *   1536 VGPR com grânulo de 24): com blocos de TAMANHO_BLOCO_REDUCAO threads, cabem 6 CTAs por WGP, o mesmo limite da LDS.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) __attribute__((amdgpu_waves_per_eu(12)))
void calcular_reducao(Agrupamento a, Bancos b, Saidas s) {
    if(*a.erro) return;
    __shared__ uint4 memoria[UINT4_LDS_REDUCAO];
    __shared__ uint4 tabela_linhas[TOKENS_POR_FAIXA / 4];
    const uint32_t itens = *a.numero_faixas * ITENS_POR_FAIXA_REDUCAO;
    __shared__ uint32_t bilhete_lido;
    __shared__ FaixaEspecialista faixa_lida;
    uint32_t* const bilhete = obter_controle_acumulador(a, s).bilhete;
    if(threadIdx.x == 0) {
        const uint32_t primeiro = __hip_atomic_fetch_add(bilhete, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        bilhete_lido = primeiro;
        if(primeiro < itens) faixa_lida = a.faixas[primeiro / ITENS_POR_FAIXA_REDUCAO];
    }
    __syncthreads();
    for(;;) {
        const uint32_t item = bilhete_lido;
        if(item >= itens) break;
        const FaixaEspecialista f = faixa_lida;
        uint32_t seguinte = 0u;
        if(threadIdx.x == 0)
            seguinte = __builtin_amdgcn_atomic_inc32(bilhete, 0xffffffffu, __ATOMIC_RELAXED, "agent");
        const auto antecipar_faixa = [&]() {
            if(threadIdx.x == 0) {
                bilhete_lido = seguinte;
                if(seguinte < itens) faixa_lida = a.faixas[seguinte / ITENS_POR_FAIXA_REDUCAO];
            }
        };
        executar_item_reducao(a, b, s, f, item % ITENS_POR_FAIXA_REDUCAO, memoria, tabela_linhas,
            antecipar_faixa);
    }
}

} // namespace moe_grande
