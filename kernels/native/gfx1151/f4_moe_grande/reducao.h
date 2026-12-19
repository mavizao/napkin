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
 *   Com tokens_lds e ordens_lds em arranjos dedicados de LDS (disjuntos de memoria), a etapa terminal da redução
 *   larga e o fim do laço VALU da redução pequena dispensam a barreira antes de esperar_vez_acumulador, cuja própria
 *   barreira cerca o fim das leituras de memoria e a publicação de bilhete/faixa antecipados.
 *   No down VOPD (calcular_reducao_VOPD), a thread 0 pede o bilhete do item seguinte logo depois de ler o do item
 *   corrente, com a resposta do atômico em voo durante o item; no epílogo, logo antes de esperar_vez_acumulador
 *   (após a barreira do prólogo do item), grava bilhete_lido e faixa_lida na LDS, ficando visíveis a todas as ondas
 *   pelas barreiras de esperar_vez_acumulador e liberar_vez_acumulador, sem barreira extra no fim da volta.
 *   O acumulador vem de Saidas::acumulador (candidata K12b); a cópia do acumulador para a saída não existe mais.
 */
#pragma once
#include "interface.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "porta_expansao.h"  // pipeline por etapa K32, pontos de ordem e barreira só de LDS compartilhados

namespace moe_grande {

/**
 * Antecipação vazia do epílogo do down: o padrão de reducao_pequena e reducao_larga.
 * @llmdoc Chamada antes de esperar_vez_acumulador; sem corpo, não gera instrução, e os chamadores que não passam
 *   antecipação ficam com o texto de antes.
 */
struct SemAntecipacaoFaixa {
    /**
     * Não faz nada.
     * @return void
     * @throws Não lança.
     * @llmdoc Corpo vazio: a instância padrão compila igual à base.
     */
    __device__ __forceinline__ void operator()() const {}
};
/** Etapas K32 da redução larga (K = INTERMEDIARIO). */
constexpr uint32_t ETAPAS_REDUCAO = INTERMEDIARIO / COLUNAS_ETAPA;
/** uint4 da LDS de calcular_reducao: quatro buffers de etapa (20480 B) para superetapas em 1..4 ladrilhos sem perder ocupação (6 CTAs/WGP >= 5). */
constexpr uint32_t UINT4_LDS_REDUCAO = 4u * UINT4_BUFFER_ETAPA;
static_assert(8 * (INTERMEDIARIO / 8) <= UINT4_LDS_REDUCAO,
    "a LDS da redução deve conter as oito linhas da redução pequena");
static_assert(TOKENS_POR_FAIXA == 4 * 16, "faixa larga tem de um a quatro ladrilhos de 16 tokens");
static_assert(ETAPAS_REDUCAO >= 2 && ETAPAS_REDUCAO % 2 == 0,
    "a redução larga termina com um par completo de etapas");
static_assert(ETAPAS_REDUCAO % 4 == 0,
    "superetapas de 2 etapas na redução exigem ETAPAS_REDUCAO múltiplo de 4 (20 no Qwen3.8, 16 no Qwen4)");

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
        reuniao.deslocamentos[r] = (f.primeira + (reuniao.validos[r] ? linha : 0u)) * INTERMEDIARIO +
            (posicao % BLOCOS_PAR) * 8;
    }
    return reuniao;
}

/**
 * Grava nos dois buffers de etapa (par e ímpar) a reunião de um par de etapas na redução (superetapa de 1 a 4 ladrilhos).
 * @tparam LADRILHOS ladrilhos de 16 tokens (1 a 4)
 * @param reuniao endereços fixos do par
 * @param brutos uint4 emitidos por pedir_reuniao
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

/** Bytes totais de LDS dedicada por CTA nos kernels de redução (memoria + tokens_lds + ordens_lds + bilhete/faixa). */
constexpr size_t BYTES_LDS_CTA_REDUCAO = UINT4_LDS_REDUCAO * sizeof(uint4) +
    2 * TOKENS_POR_FAIXA * sizeof(uint32_t) + sizeof(uint32_t) + sizeof(FaixaEspecialista);
static_assert(TOKENS_POR_FAIXA <= TAMANHO_BLOCO, "uma thread por token da faixa espera a vez no acumulador");
static_assert(5 * BYTES_LDS_CTA_REDUCAO <= 131072,
    "LDS dedicada da CTA comporta ao menos 5 CTAs por WGP (10 ondas/SIMD nos 128 KiB do WGP)");

/**
 * Ponteiros do acumulador por token e do seu controle, dentro da área de parcelas.
 * @llmdoc acumulador [M][OCULTO] F32 no começo das parcelas (ou na saída F32, com o lançador que termina na saída,
 *   candidata K12b); contadores [M][BLOCOS_ACUMULADOR] logo depois do acumulador das parcelas; o
 *   bilhete de itens da redução é a palavra seguinte. Contadores e bilhete são zerados pela porta/expansão da mesma
 *   camada; o acumulador não precisa de zero, porque a ordem 0 grava 0.f + parcela sem ler.
 */
struct ControleAcumulador {
    float* acumulador;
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
 *   O acumulador é s.acumulador (candidata K12b), que o lançador aponta para as parcelas
 *   ou para a saída F32; contadores e bilhete continuam nas parcelas, no mesmo deslocamento.
 */
__device__ __forceinline__ ControleAcumulador obter_controle_acumulador(const Agrupamento& a, const Saidas& s) {
    const uint32_t tokens = a.deslocamentos[ESPECIALISTAS] / PARCELAS;
    uint32_t* const contadores = reinterpret_cast<uint32_t*>(s.parcelas + deslocamento_contadores_acumulador(tokens));
    return {s.acumulador, contadores, contadores + size_t(tokens) * BLOCOS_ACUMULADOR};
}

/**
 * Endereço do acumulado de um (token, canal), como base uniforme mais deslocamento de 32 bits.
 * @param controle ponteiros do acumulador
 * @param token token da linha compacta
 * @param linha canal de saída, de 0 a OCULTO-1
 * @return &acumulador[token*OCULTO+linha]
 * @throws Não lança; exige token < M.
 * @llmdoc O deslocamento em bytes cabe em 32 bits (M*OCULTO*4 <= 32768*2560*4) e a base vem do argumento do
 *   kernel (escalar): a carga e a gravação saem na forma base escalar + deslocamento de um VGPR, em vez de um
 *   endereço de 64 bits (dois VGPR) por acumulado, o que segura os VGPR do epílogo que lê todos os acumulados
 *   antes de gravar. Mesmo endereço, nenhuma operação FP.
 */
__device__ __forceinline__ float* celula_acumulador(const ControleAcumulador& controle, uint32_t token, uint32_t linha) {
    return reinterpret_cast<float*>(reinterpret_cast<char*>(controle.acumulador) +
                                    (token * OCULTO + linha) * uint32_t(sizeof(float)));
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
 * @tparam ORDEM_ZERO_DIRETA Omite a leitura do contador da primeira parcela na variante VOPD.
 * @param a CSR (tokens por linha compacta e mapa linhas)
 * @param controle contadores do acumulador
 * @param f faixa do item
 * @param bloco bloco de 64 canais do item
 * @param tokens_lds LDS dedicada para os TOKENS_POR_FAIXA tokens da faixa (disjunta de memoria)
 * @param ordens_lds LDS dedicada para as TOKENS_POR_FAIXA ordens k da faixa (disjunta de memoria)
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
 *   A variante dispensa somente sua consulta ao contador e conserva a participação na barreira
 *   e a aquisição da onda, necessárias também pelas demais ordens. O endereço de tokens e ordens na LDS sai
 *   de thread, recalculado no item, e não de um registrador vivo desde a entrada do kernel.
 */
template <bool ORDEM_ZERO_DIRETA = false>
__device__ __forceinline__ VezAcumulador esperar_vez_acumulador(const Agrupamento& a, const ControleAcumulador& controle,
    FaixaEspecialista f, uint32_t bloco, uint32_t* tokens_lds, uint32_t* ordens_lds, uint32_t thread) {
    VezAcumulador vez{0u, 0u};
    if(thread < f.quantidade) {
        const uint32_t linha = f.primeira + thread;
        const uint32_t entrada_csr = a.tokens[linha];
        const uint32_t token = extrair_token_csr(entrada_csr);
        const uint32_t ordem = extrair_ordem_csr(entrada_csr);
        vez = {token * BLOCOS_ACUMULADOR + bloco, ordem};
        if(!ORDEM_ZERO_DIRETA || ordem != 0u) {
            while(__hip_atomic_load(&controle.contadores[vez.contador], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != ordem)
                __builtin_amdgcn_s_sleep(1);
        }
        tokens_lds[thread] = token;
        ordens_lds[thread] = ordem;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return vez;
}

/**
 * Helper canônico de acumulação de uma parcela FP32 no acumulador.
 * @param controle ponteiros do acumulador
 * @param token índice do token
 * @param canal canal de saída em [0, OCULTO)
 * @param ordem ordem da parcela (0..PARCELAS-1), não usada no corpo
 * @param anterior valor do acumulador lido antes, na vez da parcela
 * @param valor_parcela produto FP32 já ponderado pelo coeficiente de roteamento
 * @return void
 * @throws Não lança.
 * @llmdoc Soma ordenada sem contração FP32 (δ = 0): grava anterior + valor_parcela na célula do token e canal.
 */
__device__ __forceinline__ void acumular_parcela_down(const ControleAcumulador& controle, uint32_t token,
    uint32_t canal, uint32_t ordem, float anterior, float valor_parcela) {
    (void)ordem;
    {
        #pragma clang fp contract(off)
        *celula_acumulador(controle, token, canal) = anterior + valor_parcela;
    }
}

/**
 * Publica as somas do item no acumulador e passa a vez à parcela seguinte de cada token.
 * @param controle contadores do acumulador
 * @param f faixa do item
 * @param vez vez da thread devolvida por esperar_vez_acumulador
 * @return void
 * @throws Não lança.
 * @llmdoc Cada onda espera as próprias gravações chegarem ao L2 (cerca de liberação de agente) antes da barreira;
 *   só então a thread de cada token grava ordem+1 no contador. A barreira também libera a LDS de tokens e ordens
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
 * Um passo da soma de somar_parcelas: acumulado += parcela.
 * @param anterior acumulado das parcelas anteriores do token (0.f na primeira)
 * @param parcela parcela desta linha compacta
 * @return anterior + parcela em F32
 * @throws Não lança.
 * @llmdoc Sem contração com o produto; com anterior = 0.f na ordem 0, a sequência é exatamente a de
 *   somar_parcelas (0.f + p0 + p1 + ... + p10, da esquerda para a direita).
 */
__device__ __forceinline__ float somar_parcela_acumulada(float anterior, float parcela) {
    #pragma clang fp contract(off)
    return anterior + parcela;
}

/**
 * Projeção VALU de uma faixa inteira com até oito tokens.
 * @tparam ORDEM_ZERO_DIRETA Omite a consulta do contador somente na ordem 0.
 * @param a CSR e coeficientes
 * @param b bancos MXFP4
 * @param s intermediário e parcelas
 * @param f faixa
 * @param bloco_linhas bloco de 64 linhas
 * @param memoria LDS para oito linhas de intermediário
 * @param tokens_lds LDS dedicada para os TOKENS_POR_FAIXA tokens da faixa (disjunta de memoria)
 * @param ordens_lds LDS dedicada para as TOKENS_POR_FAIXA ordens da faixa (disjunta de memoria)
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc O peso de cada grupo é desquantizado uma vez (desquantizar_grupo_bytes, 40
 *   VALU por grupo, mesmos pares da f3moe::desquantizar_grupo) e reaproveitado nos
 *   tokens. As quatro posições de verify mantêm a redução somar_grupo<4>. Os oito
 *   coeficientes da faixa são pedidos uma vez por item, antes dos dois ladrilhos
 *   (antes eram relidos em cada ladrilho, com uma espera em série por token entre
 *   a carga e a gravação); token além da faixa lê o coeficiente da primeira linha
 *   (endereço válido) e não grava. Mesmo produto por parcela: bits iguais. Os produtos
 *   ficam em registrador e, com tokens_lds e ordens_lds em LDS própria, cada um é somado
 *   ao acumulador do token na sua vez (esperar_vez_acumulador, somar_parcela_acumulada,
 *   liberar_vez_acumulador), com todas as cargas do acumulador antes das gravações.
 *   Os índices da thread saem de indice_thread_item no item (não ficam vivos desde a entrada do kernel através
 *   dos laços K da redução larga) e produtos/anteriores começam em zero no item: só são lidos onde foram
 *   gravados, então o zero nunca chega a uma soma, e nenhum valor indefinido atravessa o laço de itens.
 *   antecipar é chamada uma vez, logo antes de esperar_vez_acumulador (faixa antecipada do down VOPD); o padrão
 *   SemAntecipacaoFaixa não gera instrução.
 * @tparam Antecipar functor sem argumentos chamado antes da espera da vez
 * @param antecipar pedido antecipado do item seguinte (padrão vazio)
 */
template <bool ORDEM_ZERO_DIRETA = false, bool DELTA_E8M0 = false, typename Antecipar = SemAntecipacaoFaixa>
__device__ __forceinline__ void reducao_pequena(Agrupamento a, Bancos b, Saidas s, FaixaEspecialista f,
    uint32_t bloco_linhas, uint4* memoria, uint32_t* tokens_lds, uint32_t* ordens_lds,
    Antecipar antecipar = Antecipar{}) {
    using namespace f3moe;
    using GeometriaReducao = Geometria<INTERMEDIARIO, OCULTO, 4>;
    const uint4* origem = reinterpret_cast<const uint4*>(s.intermediario + size_t(f.primeira)*INTERMEDIARIO);
    float coeficientes[8];
    #pragma unroll
    for(uint32_t j = 0; j < 8; ++j) coeficientes[j] = a.coeficientes[f.primeira + (j < f.quantidade ? j : 0u)];
    float produtos[2][8];
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho)
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j) produtos[ladrilho][j] = 0.f;
    const uint32_t thread = indice_thread_item();
    for(uint32_t i = thread; i < f.quantidade*(INTERMEDIARIO/8); i += TAMANHO_BLOCO_REDUCAO) memoria[i] = origem[i];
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
            valores[q] = carregar_peso(pesos+GeometriaReducao::template desl_peso<true>(linha,grupo));
            if constexpr (!DELTA_E8M0) {
                expoentes[q] = carregar_escala(
                    b.escala_reducao + exp_off_s + GeometriaReducao::template desl_escala<true>(linha,grupo));
            }
        }
        if constexpr (DELTA_E8M0) {
            const uint32_t w32_base = (exp_off_s >> 5) + (linha / 8u) * uint32_t(GeometriaReducao::T);
            mxfp4_delta_e8m0::ler_escalas_onda32_lote_delta_e8m0<NUM_SB_MOE_GRANDE, int(GeometriaReducao::T)>(
                b.escala_reducao, w32_base, lane, expoentes);
        }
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
    const VezAcumulador vez = esperar_vez_acumulador<ORDEM_ZERO_DIRETA>(a, controle, f, bloco_linhas, tokens_lds, ordens_lds,
        thread);
    float anteriores[2][8];
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho)
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j) anteriores[ladrilho][j] = 0.f;
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho) {
        const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + ladrilho*8 + lane/4;
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j)
            if(lado == 0 && j < f.quantidade)
                anteriores[ladrilho][j] = ordens_lds[j] == 0 ? 0.f :
                    *celula_acumulador(controle, tokens_lds[j], linha);
    }
    #pragma unroll
    for(uint32_t ladrilho = 0; ladrilho < 2; ++ladrilho) {
        const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + ladrilho*8 + lane/4;
        #pragma unroll
        for(uint32_t j = 0; j < 8; ++j)
            if(lado == 0 && j < f.quantidade)
                acumular_parcela_down(controle, tokens_lds[j], linha, ordens_lds[j],
                    anteriores[ladrilho][j], produtos[ladrilho][j]);
    }
    liberar_vez_acumulador(controle, f, vez);
}

/**
 * Peso e código E8M0 de um grupo K32 da redução, para o canal da lane.
 * @llmdoc Uma matriz (vetores de 1, a forma que bytes_grupo recebe). Pedidos por par de etapas: a lane guarda
 *   o grupo par (lanes 0..15) ou o ímpar (lanes 16..31) do par. Registradores em voo entre a etapa par que
 *   os pede (a do par anterior) e a etapa par seguinte, que os espera.
 */
/**
 * Peso e código E8M0 de um grupo K32 da redução em voo entre etapas WMMA (especializado para split-phase em Delta-E8M0).
 * @tparam EscalaT `const uint8_t*` no caminho bruto ou `FatiaEscalaDeltaE8M0MoE` no caminho comprimido
 * @llmdoc Uma matriz (vetores de 1). Em Delta-E8M0 mantém `hi` (`codigos[0]`) e `b0_pre[0]` em voo através do
 *   `__builtin_amdgcn_sched_barrier(0)` sem bloquear o prefetch de `carregar_peso<false>`.
 */
template <typename EscalaT = const uint8_t*>
struct PesosEtapaReducaoT {
    uint4 brutos[1];
    uint32_t codigos[1];
};

template <>
struct PesosEtapaReducaoT<FatiaEscalaDeltaE8M0MoE> {
    uint4 brutos[1];
    uint32_t codigos[1];
    uint32_t b0_pre[1];
    uint32_t desl_s;
};

using PesosEtapaReducao = PesosEtapaReducaoT<const uint8_t*>;

/**
 * Emite as cargas assíncronas de peso e escala de um grupo K32 da redução.
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do especialista
 * @param linha canal de saída da lane
 * @param grupo grupo K32 da lane (2*par + lane/16 na redução larga)
 * @return PesosEtapaReducaoT<EscalaT> cargas emitidas em voo
 * @throws Não lança; exige bancos e índices válidos.
 * @llmdoc Em Delta-E8M0 dispara apenas as cargas constantes de 32 bits (`hi` e `b0`) sem ALU dependente antes do
 *   `sched_barrier(0)`.
 */
template <typename EscalaT>
__device__ __forceinline__ PesosEtapaReducaoT<std::remove_cv_t<EscalaT>> pedir_pesos_reducao(const uint8_t* pesos, const EscalaT& escalas,
    uint32_t linha, uint32_t grupo) {
    using namespace f3moe;
    using GeometriaReducao = Geometria<INTERMEDIARIO, OCULTO, 4>;
    using EscSemCV = std::remove_cv_t<EscalaT>;
    const uint32_t desl_w = GeometriaReducao::template desl_peso<true>(linha, grupo);
    const uint32_t desl_s = GeometriaReducao::template desl_escala<true>(linha, grupo);
    if constexpr (std::is_same_v<EscSemCV, FatiaEscalaDeltaE8M0MoE>) {
        PesosEtapaReducaoT<EscSemCV> p;
        p.brutos[0] = carregar_peso<false>(pesos + desl_w);
        p.desl_s = desl_s;
        mxfp4_delta_e8m0::emitir_escala_fixo_delta_e8m0<NUM_SB_MOE_GRANDE>(
            escalas.banco, escalas.exp_off_s + desl_s, p.codigos[0], p.b0_pre[0]);
        return p;
    } else {
        return {{carregar_peso<false>(pesos + desl_w)},
                {carregar_escala_porta_opt<false>(escalas, desl_s)}};
    }
}

/** No-op para escalas E8M0 brutas na redução larga. */
__device__ __forceinline__ void resolver_pesos_reducao(PesosEtapaReducaoT<const uint8_t*>&,
                                                       const uint8_t*) noexcept {}

/** Conclui a decodificação O(1) da escala Delta-E8M0 pré-carregada na redução larga. */
__device__ __forceinline__ void resolver_pesos_reducao(PesosEtapaReducaoT<FatiaEscalaDeltaE8M0MoE>& atuais,
                                                       const FatiaEscalaDeltaE8M0MoE& escalas) noexcept {
    asm volatile("" : "+v"(atuais.codigos[0]), "+v"(atuais.b0_pre[0]));
    atuais.codigos[0] = mxfp4_delta_e8m0::finalizar_escala_fixo_delta_e8m0<NUM_SB_MOE_GRANDE>(
        escalas.banco, escalas.exp_off_s + atuais.desl_s, atuais.codigos[0], atuais.b0_pre[0]);
}

/**
 * WMMA de um grupo K32 da redução larga sobre todos os ladrilhos.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @param pares pares FP16 do grupo da etapa, iguais aos de f3moe::desquantizar_grupo, em todas as lanes
 * @param escala escala E8M0 do grupo da etapa no canal da lane
 * @param leitura buffer com o intermediário da etapa, já cercado por barreira
 * @param acumulados acumuladores por ladrilho
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc O mesmo grupo_wmma_tokens por ladrilho da base, com os pontos de ordem dos acumuladores e o acumulador
 *   zero embutido no primeiro WMMA de cada cadeia.
 * @tparam VOPD usa grupo_wmma_tokens_VOPD
 */
template <uint32_t LADRILHOS, bool VOPD = false>
__device__ __forceinline__ void somar_grupo_reducao(const uint32_t (&pares)[16], float escala, const uint4* leitura,
    f3moe::real8 (&acumulados)[LADRILHOS]) {
    const uint32_t lane = threadIdx.x % 32;
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        if constexpr (VOPD)
            grupo_wmma_tokens_VOPD<true>(pares,leitura + (j*16+(lane&15))*PASSO_LDS_ETAPA,escala,acumulados[j]);
        else
            grupo_wmma_tokens<true>(pares,leitura + (j*16+(lane&15))*PASSO_LDS_ETAPA,escala,acumulados[j]);
        fixar_acumulador(acumulados[j]);
    }
}

/**
 * Desquantiza os pesos da etapa par da redução, com a troca entre meias ondas por ds_swizzle_b32 e os pesos do
 * par seguinte pedidos na etapa par.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam VOPD usa grupo_wmma_tokens_VOPD
 * @tparam ULTIMO_PAR verdadeiro no último par (não pede pesos futuros)
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do especialista
 * @param linha canal de saída da lane
 * @param etapa índice da etapa par
 * @param leitura buffer da etapa par na LDS
 * @param atuais pesos do par corrente (esperados aqui)
 * @param seguintes pesos do par seguinte (pedidos aqui fora do último par)
 * @param impar saída: bytes altos e código/escala do grupo ímpar para a etapa seguinte
 * @param acumulados acumuladores por ladrilho
 * @return void
 * @throws Não lança.
 * @llmdoc Porta as otimizações A3.3.3 de porta_expansao.h para reducao.h preservando bits idênticos (δ = 0).
 */
template <uint32_t LADRILHOS, bool VOPD, bool ULTIMO_PAR, typename EscalaT>
__device__ __forceinline__ void computar_etapa_par_reducao(const uint8_t* pesos, const EscalaT& escalas,
    uint32_t linha, uint32_t etapa, const uint4* leitura, PesosEtapaReducaoT<std::remove_cv_t<EscalaT>>& atuais, PesosEtapaReducaoT<std::remove_cv_t<EscalaT>>& seguintes,
    BytesGrupo<1>& impar, f3moe::real8 (&acumulados)[LADRILHOS]) {
    using namespace f3moe;
    const uint32_t lane = threadIdx.x % 32;
    if constexpr (!ULTIMO_PAR) {
        seguintes = pedir_pesos_reducao(pesos, escalas, linha, etapa + 2 + lane / 16);
        __builtin_amdgcn_sched_barrier(0);
    }
    resolver_pesos_reducao(atuais, escalas);
    fixar_peso(atuais.brutos[0], atuais.codigos[0]);
    BytesGrupo<1> proprios = bytes_grupo(atuais.brutos, atuais.codigos);
    BytesGrupo<1> outros;
    trocar_meias_ondas_swizzle(proprios, outros);
    const float escala = escala_etapa_swizzle(proprios, outros, 0u, 0u);
    uint32_t pares[16];
    pares_etapa(outros, proprios, 0u, seletores_meia_onda(lane), pares);
    impar = bytes_grupo_impar(proprios, outros);
    impar.codigos[0] = outros.codigos[0];
    fixar_bytes_grupo(impar);
    somar_grupo_reducao<LADRILHOS, VOPD>(pares, escala, leitura, acumulados);
}

/**
 * Consome os bytes ímpares já preparados na etapa par e executa o WMMA da etapa ímpar da redução.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam VOPD usa grupo_wmma_tokens_VOPD
 * @param leitura buffer da etapa ímpar na LDS
 * @param impar bytes altos e código/escala do grupo ímpar
 * @param acumulados acumuladores por ladrilho
 * @return void
 * @throws Não lança.
 * @llmdoc Mesmos pares FP16 e escala da etapa par; impar.codigos[0] já guarda os bits FP32 da escala.
 */
template <uint32_t LADRILHOS, bool VOPD>
__device__ __forceinline__ void computar_etapa_impar_reducao(const uint4* leitura, const BytesGrupo<1>& impar,
    f3moe::real8 (&acumulados)[LADRILHOS]) {
    using namespace f3moe;
    uint32_t pares[16];
    #pragma unroll
    for(uint32_t d = 0; d < 4; ++d) pares_dos_bytes(impar.pares[0][d], impar.impares[0][d], pares + 4 * d);
    const float escala = __uint_as_float(impar.codigos[0]);
    somar_grupo_reducao<LADRILHOS, VOPD>(pares, escala, leitura, acumulados);
}

/**
 * Superetapa de dois pares de etapas K32 (128 colunas) na redução larga de 1 ou 2 ladrilhos: 1 barreira LDS a cada 4 etapas.
 * @tparam LADRILHOS ladrilhos de 16 tokens (1 ou 2)
 * @tparam VOPD usa grupo_wmma_tokens_VOPD
 * @tparam ULTIMA verdadeiro na última superetapa (sem carga nem gravação futura)
 * @param intermediario FP16 permutado da porta/expansão
 * @param reuniao endereços fixos da reunião de um par
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do especialista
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
template <uint32_t LADRILHOS, bool VOPD, bool ULTIMA = false, typename EscalaT>
__device__ __forceinline__ void superetapa2_reducao_larga(const uint16_t* intermediario,
    const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()>& reuniao, const uint8_t* pesos, const EscalaT& escalas,
    uint32_t linha, uint32_t etapa, const uint4* leitura, uint4* escrita, PesosEtapaReducaoT<std::remove_cv_t<EscalaT>>& pesos_a,
    PesosEtapaReducaoT<std::remove_cv_t<EscalaT>>& pesos_b, BytesGrupo<1>& impar, f3moe::real8 (&acumulados)[LADRILHOS], uint32_t thread) {
    static_assert(LADRILHOS == 1 || LADRILHOS == 2, "superetapa de 2 pares só cabe na LDS para 1 ou 2 ladrilhos");
    constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
    uint4 brutos_par0[lote_par_reducao<LADRILHOS>()];
    uint4 brutos_par1[lote_par_reducao<LADRILHOS>()];
    computar_etapa_par_reducao<LADRILHOS,VOPD,false>(pesos,escalas,linha,etapa,leitura,pesos_a,pesos_b,impar,acumulados);
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_impar_reducao<LADRILHOS,VOPD>(leitura + PASSO_BUF,impar,acumulados);
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_par_reducao<LADRILHOS,VOPD,ULTIMA>(pesos,escalas,linha,etapa + 2,leitura + 2 * PASSO_BUF,
        pesos_b,pesos_a,impar,acumulados);
    if constexpr (!ULTIMA) {
        pedir_reuniao(intermediario, reuniao, (etapa + 4) * COLUNAS_ETAPA, brutos_par0);
        pedir_reuniao(intermediario, reuniao, (etapa + 6) * COLUNAS_ETAPA, brutos_par1);
    }
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_impar_reducao<LADRILHOS,VOPD>(leitura + 3 * PASSO_BUF,impar,acumulados);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (!ULTIMA) {
        gravar_reuniao_par_reducao<LADRILHOS>(reuniao, brutos_par0, escrita, thread);
        gravar_reuniao_par_reducao<LADRILHOS>(reuniao, brutos_par1, escrita + 2 * PASSO_BUF, thread);
        barreira_lds();
    }
}

/**
 * Superetapa de um par de etapas K32 (64 colunas) na redução larga de 3 ou 4 ladrilhos: 1 barreira LDS por par (A3.3.3).
 * @tparam LADRILHOS ladrilhos de 16 tokens (3 ou 4)
 * @tparam VOPD usa grupo_wmma_tokens_VOPD
 * @tparam ULTIMA verdadeiro no último par (sem carga nem gravação futura)
 * @param intermediario FP16 permutado da porta/expansão
 * @param reuniao endereços fixos da reunião de um par
 * @param pesos banco MXFP4 do especialista
 * @param escalas códigos E8M0 do especialista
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
template <uint32_t LADRILHOS, bool VOPD, bool ULTIMA = false, typename EscalaT>
__device__ __forceinline__ void superetapa_reducao_larga(const uint16_t* intermediario,
    const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()>& reuniao, const uint8_t* pesos, const EscalaT& escalas,
    uint32_t linha, uint32_t etapa, const uint4* leitura, uint4* escrita, PesosEtapaReducaoT<std::remove_cv_t<EscalaT>>& pesos_atuais,
    PesosEtapaReducaoT<std::remove_cv_t<EscalaT>>& pesos_seguintes, BytesGrupo<1>& impar, f3moe::real8 (&acumulados)[LADRILHOS], uint32_t thread) {
    constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
    uint4 brutos_par[lote_par_reducao<LADRILHOS>()];
    computar_etapa_par_reducao<LADRILHOS,VOPD,ULTIMA>(pesos,escalas,linha,etapa,leitura,pesos_atuais,
        pesos_seguintes,impar,acumulados);
    if constexpr (!ULTIMA) {
        pedir_reuniao(intermediario, reuniao, (etapa + 2) * COLUNAS_ETAPA, brutos_par);
    }
    __builtin_amdgcn_sched_barrier(0);
    computar_etapa_impar_reducao<LADRILHOS,VOPD>(leitura + PASSO_BUF, impar, acumulados);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (!ULTIMA) {
        gravar_reuniao_par_reducao<LADRILHOS>(reuniao, brutos_par, escrita, thread);
        barreira_lds();
    }
}

/**
 * Projeção WMMA dos especialistas grandes, até 64 tokens por faixa.
 * @tparam ORDEM_ZERO_DIRETA Omite a consulta do contador somente na ordem 0.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, (quantidade+15)/16, de 1 a 4
 * @param a CSR e coeficientes
 * @param b bancos MXFP4
 * @param s intermediário e parcelas
 * @param f faixa
 * @param bloco_linhas bloco de 64 linhas
 * @param memoria LDS com UINT4_LDS_REDUCAO uint4 (dois pares de buffers de etapa)
 * @param tokens_lds LDS dedicada para os TOKENS_POR_FAIXA tokens da faixa (disjunta de memoria)
 * @param ordens_lds LDS dedicada para as TOKENS_POR_FAIXA ordens da faixa (disjunta de memoria)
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
 *   dispensa a barreira de LDS final porque tokens_lds e ordens_lds moram em LDS dedicada e esperar_vez_acumulador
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
 *   Com tokens_lds e ordens_lds em LDS dedicada, após o laço K a faixa forma o mesmo produto sem contração
 *   (produto_parcela), espera diretamente a vez de cada token (esperar_vez_acumulador, cuja barreira sincroniza o fim
 *   das leituras de memoria), lê todos os acumulados anteriores antes de qualquer gravação, grava anterior + produto
 *   (somar_parcela_acumulada) na linha do token no acumulador [M][OCULTO] e passa a vez (liberar_vez_acumulador).
 *   Índices da thread: o prólogo os tira de indice_thread_item no começo do item e o epílogo de outra chamada
 *   depois da etapa terminal, de modo que nada que só o epílogo lê fica vivo através do laço K. O teste
 *   j*16+2*c+(lane>>4) < quantidade vira 2*c+j*16 < quantidade-(lane>>4) (quantidade >= 1 e lane>>4 <= 1,
 *   sem volta por baixo), com a constante no literal da comparação; o teste j*16+(lane&15) < quantidade do
 *   coeficiente vira j*16 < quantidade-(lane&15) em inteiro com sinal. Mesmas comparações, mesmos endereços,
 *   mesmas operações de ponto flutuante na mesma ordem.
 *   antecipar é chamada uma vez no epílogo, depois das cargas dos coeficientes e logo antes de
 *   esperar_vez_acumulador (faixa antecipada do down VOPD): fora do laço K, sem registrador vivo através dele; o
 *   padrão SemAntecipacaoFaixa não gera instrução.
 * @tparam Antecipar functor sem argumentos chamado antes da espera da vez
 * @param antecipar pedido antecipado do item seguinte (padrão vazio)
 */
template <uint32_t LADRILHOS, bool VOPD = false, bool ORDEM_ZERO_DIRETA = false, bool DELTA_E8M0 = false,
    typename Antecipar = SemAntecipacaoFaixa>
__device__ __forceinline__ void reducao_larga(Agrupamento a, Bancos b, Saidas s, FaixaEspecialista f,
    uint32_t bloco_linhas, uint4* memoria, uint32_t* tokens_lds, uint32_t* ordens_lds,
    Antecipar antecipar = Antecipar{}) {
    using namespace f3moe;
    static_assert(LADRILHOS >= 1 && LADRILHOS <= 4, "faixa larga tem de um a quatro ladrilhos");
    const uint32_t thread = indice_thread_item();
    const uint32_t onda = thread/32, lane = thread%32;
    const uint32_t linha = bloco_linhas*CANAIS_ITEM_REDUCAO + onda*16 + (lane&15);
    const uint8_t* const pesos = b.reducao+size_t(f.especialista)*BYTES_PESO;
    const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_ESCALA));
    const auto escalas = [&]() {
        if constexpr (DELTA_E8M0) {
            return FatiaEscalaDeltaE8M0MoE{b.escala_reducao, exp_off_s};
        } else {
            return b.escala_reducao+size_t(f.especialista)*BYTES_ESCALA;
        }
    }();
    real8 acumulados[LADRILHOS];
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j)
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) acumulados[j][c] = 0.f;
    PesosEtapaReducaoT<std::remove_cv_t<decltype(escalas)>> pesos_a, pesos_b;
    BytesGrupo<1> impar;
    {  // laço K em superetapas; o bloco encerra a vida da reunião e dos buffers antes do epílogo
        constexpr uint32_t PASSO_BUF = uint4_buffer_superetapa<LADRILHOS>();
        const ReuniaoEtapa<lote_par_reducao<LADRILHOS>()> reuniao_par = preparar_reuniao_par_reducao<LADRILHOS>(f, thread);
        if constexpr (LADRILHOS <= 2) {
            static_assert(ETAPAS_REDUCAO >= 8 && ETAPAS_REDUCAO % 4 == 0,
                "ETAPAS_REDUCAO deve ser múltiplo de 4 >= 8 para superetapa de 2 pares");
            static_assert(8 * PASSO_BUF <= UINT4_LDS_REDUCAO,
                "duplo buffer de superetapa de 2 pares deve caber na LDS da redução");
            uint4* const conj_a = memoria;
            uint4* const conj_b = memoria + 4 * PASSO_BUF;
            {
                uint4 brutos0[lote_par_reducao<LADRILHOS>()];
                uint4 brutos1[lote_par_reducao<LADRILHOS>()];
                pedir_reuniao(s.intermediario, reuniao_par, 0, brutos0);
                pedir_reuniao(s.intermediario, reuniao_par, 2 * COLUNAS_ETAPA, brutos1);
                pesos_a = pedir_pesos_reducao(pesos, escalas, linha, lane / 16);
                gravar_reuniao_par_reducao<LADRILHOS>(reuniao_par, brutos0, conj_a, thread);
                gravar_reuniao_par_reducao<LADRILHOS>(reuniao_par, brutos1, conj_a + 2 * PASSO_BUF, thread);
            }
            barreira_lds();
            if constexpr ((ETAPAS_REDUCAO / 4) % 2 == 1) {
                #pragma unroll 1
                for(uint32_t etapa = 0; etapa + 4 < ETAPAS_REDUCAO; etapa += 8) {
                    superetapa2_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
                    superetapa2_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa + 4, conj_b, conj_a, pesos_a, pesos_b, impar, acumulados, thread);
                }
                superetapa2_reducao_larga<LADRILHOS,VOPD,true>(s.intermediario, reuniao_par, pesos, escalas, linha,
                    ETAPAS_REDUCAO - 4, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
            } else {
                #pragma unroll 1
                for(uint32_t etapa = 0; etapa + 8 < ETAPAS_REDUCAO; etapa += 8) {
                    superetapa2_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
                    superetapa2_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                        etapa + 4, conj_b, conj_a, pesos_a, pesos_b, impar, acumulados, thread);
                }
                superetapa2_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha,
                    ETAPAS_REDUCAO - 8, conj_a, conj_b, pesos_a, pesos_b, impar, acumulados, thread);
                superetapa2_reducao_larga<LADRILHOS,VOPD,true>(s.intermediario, reuniao_par, pesos, escalas, linha,
                    ETAPAS_REDUCAO - 4, conj_b, conj_a, pesos_a, pesos_b, impar, acumulados, thread);
            }
        } else {
            static_assert(4 * PASSO_BUF <= UINT4_LDS_REDUCAO, "duplo buffer de superetapa deve caber na LDS da redução");
            uint4* const par_a = memoria;
            uint4* const par_b = memoria + 2 * PASSO_BUF;
            {
                uint4 brutos_par[lote_par_reducao<LADRILHOS>()];
                pedir_reuniao(s.intermediario, reuniao_par, 0, brutos_par);
                pesos_a = pedir_pesos_reducao(pesos, escalas, linha, lane / 16);
                gravar_reuniao_par_reducao<LADRILHOS>(reuniao_par, brutos_par, par_a, thread);
            }
            barreira_lds();
            #pragma unroll 1
            for(uint32_t etapa = 0; etapa + 4 < ETAPAS_REDUCAO; etapa += 4) {
                superetapa_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha, etapa,
                    par_a, par_b, pesos_a, pesos_b, impar, acumulados, thread);
                superetapa_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha, etapa + 2,
                    par_b, par_a, pesos_b, pesos_a, impar, acumulados, thread);
            }
            superetapa_reducao_larga<LADRILHOS,VOPD,false>(s.intermediario, reuniao_par, pesos, escalas, linha, ETAPAS_REDUCAO - 4,
                par_a, par_b, pesos_a, pesos_b, impar, acumulados, thread);
            superetapa_reducao_larga<LADRILHOS,VOPD,true>(s.intermediario, reuniao_par, pesos, escalas, linha, ETAPAS_REDUCAO - 2,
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
    const VezAcumulador vez = esperar_vez_acumulador<ORDEM_ZERO_DIRETA>(a, controle, f, bloco_linhas, tokens_lds, ordens_lds,
        thread_epilogo);
    float anteriores[LADRILHOS][8];
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) {
            const uint32_t componente = j*16 + 2*c, token = componente + meia_epilogo;
            if(componente < limite_componentes)
                anteriores[j][c] = ordens_lds[token] == 0 ? 0.f :
                    *celula_acumulador(controle, tokens_lds[token], linha);
        }
    }
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) {
            const uint32_t componente = j*16 + 2*c, token = componente + meia_epilogo;
            if(componente < limite_componentes)
                acumular_parcela_down(controle, tokens_lds[token], linha, ordens_lds[token],
                    anteriores[j][c], acumulados[j][c]);
        }
    }
    liberar_vez_acumulador(controle, f, vez);
}

/**
 * Executa uma grade limitada sobre os blocos de saída de todas as faixas.
 * @param a CSR pronta
 * @param b bancos
 * @param s intermediário e parcelas
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc LDS de UINT4_LDS_REDUCAO uint4 para intermediário mais tokens_lds e ordens_lds dedicados;
 *   cada parcela tem exatamente um escritor. A faixa larga
 *   tem de 1 a 64 tokens (prefixar_grupos_preparar_faixas corta em TOKENS_POR_FAIXA), logo de 1 a
 *   4 ladrilhos: o último ramo é exatamente o caso de quatro. As barreiras de esperar_vez_acumulador e
 *   liberar_vez_acumulador cercam todas as leituras de LDS do item antes da volta seguinte. Os itens são tomados em
 *   ordem crescente por um bilhete atômico (thread 0, transmitido pela LDS) em vez do passo gridDim.x: todo item
 *   menor que um item tomado já foi tomado por uma CTA em execução, o que dá progresso à espera da vez no
 *   acumulador mesmo se nem todas as CTAs da grade estiverem residentes. A barreira de cada item separa a leitura
 *   do bilhete da gravação seguinte. A ordem das somas de cada parcela não depende de qual CTA faz o item.
 *   ATRIBUTOS_CALCULAR_REDUCAO pede ao alocador pelo menos 8 ondas por SIMD (no máximo 192 VGPR
 *   no gfx1151, arquivo de 1536 VGPR com grânulo de 24); o bloco tem TAMANHO_BLOCO_REDUCAO threads.
 */
#define ATRIBUTOS_CALCULAR_REDUCAO __attribute__((amdgpu_waves_per_eu(8)))
#define ATRIBUTOS_CALCULAR_REDUCAO_DELTA_E8M0 __attribute__((amdgpu_waves_per_eu(8)))

template <bool DELTA_E8M0>
__device__ __forceinline__ void executar_laco_reducao_base(Agrupamento a, Bancos b, Saidas s) {
    if(*a.erro) return;
    __shared__ uint4 memoria[UINT4_LDS_REDUCAO];
    __shared__ uint32_t tokens_lds[TOKENS_POR_FAIXA];
    __shared__ uint32_t ordens_lds[TOKENS_POR_FAIXA];
    const uint32_t itens = *a.numero_faixas * ITENS_POR_FAIXA_REDUCAO;
    __shared__ uint32_t bilhete_lido;
    uint32_t* const bilhete = obter_controle_acumulador(a, s).bilhete;
    for(;;) {
        if(threadIdx.x == 0)
            bilhete_lido = __hip_atomic_fetch_add(bilhete, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        const uint32_t item = bilhete_lido;
        if(item >= itens) break;
        const FaixaEspecialista f = a.faixas[item / ITENS_POR_FAIXA_REDUCAO];
        const uint32_t bloco = item % ITENS_POR_FAIXA_REDUCAO;
        const uint32_t ladrilhos = (f.quantidade+15)/16;
        if(f.pequeno) reducao_pequena<false,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds);
        else if(ladrilhos == 1) reducao_larga<1,false,false,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds);
        else if(ladrilhos == 2) reducao_larga<2,false,false,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds);
        else if(ladrilhos == 3) reducao_larga<3,false,false,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds);
        else reducao_larga<4,false,false,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds);
    }
}

static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) ATRIBUTOS_CALCULAR_REDUCAO
void calcular_reducao(Agrupamento a, Bancos b, Saidas s) {
    executar_laco_reducao_base<false>(a, b, s);
}

/** Variante Delta-E8M0 lossless de `calcular_reducao` (8 ondas/SIMD <= 192 VGPR, 0 B/lane spill). */
static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) ATRIBUTOS_CALCULAR_REDUCAO_DELTA_E8M0
void calcular_reducao_delta_e8m0(Agrupamento a, Bancos b, Saidas s) {
    executar_laco_reducao_base<true>(a, b, s);
}

/**
 * Um item do down VOPD: faixa e bloco de CANAIS_ITEM_REDUCAO canais, no corpo pequeno ou largo.
 * @tparam ORDEM_ZERO_DIRETA verdadeiro para omitir leitura do contador na ordem 0 (A3.3.2)
 * @tparam DELTA_E8M0 verdadeiro para decodificar `b.escala_reducao` em Delta-E8M0
 * @tparam Antecipar functor sem argumentos chamado antes da espera da vez
 * @param a CSR e coeficientes
 * @param b bancos MXFP4
 * @param s intermediário e acumulador
 * @param f faixa do item
 * @param bloco bloco de canais do item
 * @param memoria LDS com UINT4_LDS_REDUCAO uint4
 * @param tokens_lds LDS dedicada para os tokens da faixa
 * @param ordens_lds LDS dedicada para as ordens da faixa
 * @param antecipar pedido antecipado do item seguinte (padrão vazio)
 * @return void
 * @throws Não lança.
 * @llmdoc Unifica o despacho por item de calcular_reducao_VOPD e calcular_reducao_VOPD_primeira_parcela.
 */
template <bool ORDEM_ZERO_DIRETA = false, bool DELTA_E8M0 = false, typename Antecipar = SemAntecipacaoFaixa>
__device__ __forceinline__ void executar_item_reducao_VOPD(Agrupamento a, Bancos b, Saidas s, FaixaEspecialista f,
    uint32_t bloco, uint4* memoria, uint32_t* tokens_lds, uint32_t* ordens_lds, Antecipar antecipar = Antecipar{}) {
    const uint32_t ladrilhos = (f.quantidade+15)/16;
    if(f.pequeno) reducao_pequena<ORDEM_ZERO_DIRETA,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds,antecipar);
    else if(ladrilhos == 1) reducao_larga<1,true,ORDEM_ZERO_DIRETA,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds,antecipar);
    else if(ladrilhos == 2) reducao_larga<2,true,ORDEM_ZERO_DIRETA,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds,antecipar);
    else if(ladrilhos == 3) reducao_larga<3,true,ORDEM_ZERO_DIRETA,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds,antecipar);
    else reducao_larga<4,true,ORDEM_ZERO_DIRETA,DELTA_E8M0>(a,b,s,f,bloco,memoria,tokens_lds,ordens_lds,antecipar);
}

/**
 * Laço unificado de despacho VOPD com bilhete e faixa antecipados (A3.3.2).
 * @tparam ORDEM_ZERO_DIRETA verdadeiro em calcular_reducao_VOPD_primeira_parcela, falso em calcular_reducao_VOPD
 * @tparam DELTA_E8M0 verdadeiro para decodificar `b.escala_reducao` em Delta-E8M0
 * @param a CSR e latch de erro
 * @param b bancos MXFP4
 * @param s intermediário e acumulador
 * @return void
 * @throws Não lança.
 * @llmdoc Compartilhado pelos dois kernels VOPD para garantir bilhete e faixa antecipados também na variante de
 *   primeira parcela direta, respeitando o limite de 1 item futuro por CTA (prova de indução de progresso).
 *   A atualização de bilhete_lido e faixa_lida na thread 0 ocorre em antecipar_faixa (após a barreira de prólogo do
 *   item corrente e antes das barreiras de esperar_vez_acumulador e liberar_vez_acumulador), eliminando a barreira
 *   redundante ao final da volta.
 */
template <bool ORDEM_ZERO_DIRETA, bool DELTA_E8M0 = false>
__device__ __forceinline__ void executar_laco_reducao_VOPD(Agrupamento a, Bancos b, Saidas s) {
    if(*a.erro) return;
    __shared__ uint4 memoria[UINT4_LDS_REDUCAO];
    __shared__ uint32_t tokens_lds[TOKENS_POR_FAIXA];
    __shared__ uint32_t ordens_lds[TOKENS_POR_FAIXA];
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
        executar_item_reducao_VOPD<ORDEM_ZERO_DIRETA, DELTA_E8M0>(
            a, b, s, f, item % ITENS_POR_FAIXA_REDUCAO, memoria, tokens_lds, ordens_lds, antecipar_faixa);
    }
}

static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) ATRIBUTOS_CALCULAR_REDUCAO
void calcular_reducao_VOPD(Agrupamento a, Bancos b, Saidas s) {
    executar_laco_reducao_VOPD<false, false>(a, b, s);
}

/** Variante Delta-E8M0 lossless de `calcular_reducao_VOPD` (8 ondas/SIMD <= 192 VGPR, 0 B/lane spill). */
static __global__ __launch_bounds__(TAMANHO_BLOCO_REDUCAO) ATRIBUTOS_CALCULAR_REDUCAO_DELTA_E8M0
void calcular_reducao_VOPD_delta_e8m0(Agrupamento a, Bancos b, Saidas s) {
    executar_laco_reducao_VOPD<false, true>(a, b, s);
}

/**
 * Soma as onze parcelas de um (token, coluna) na ordem de referência.
 * @param linhas mapa token para linha compacta [M][PARCELAS]
 * @param parcelas parcelas F32 [linhas compactas][OCULTO]
 * @param token token do bloco
 * @param coluna coluna da saída, de 0 a OCULTO-1
 * @return soma F32 das parcelas, k = 0..PARCELAS-1 a partir de 0
 * @throws Não lança; exige mapa e parcelas completos no mesmo fluxo.
 * @llmdoc Fonte única da soma: combinar_parcelas e a combinação fundida do prefill
 *   (prefill_grande::combinar_parcelas_normar_HC) chamam esta função, então a
 *   expressão de ponto flutuante é a mesma nos dois kernels. As onze cargas vêm
 *   antes das somas no fonte: na combinação fundida, com dez colunas por thread,
 *   carga e soma intercaladas viravam uma ida à memória em série por parcela; em
 *   combinar_parcelas o código gerado é o mesmo de antes. Acumulação FP32
 *   sequencial, sem reassociação no fonte; exige compilação sem fast-math que
 *   reassocie somas.
 */
__device__ __forceinline__ float somar_parcelas(const uint32_t* linhas, const float* parcelas, uint32_t token,
                                                uint32_t coluna) {
    float parcela[PARCELAS];
    #pragma unroll
    for(uint32_t k = 0; k < PARCELAS; ++k)
        parcela[k] = parcelas[size_t(linhas[size_t(token)*PARCELAS+k])*OCULTO+coluna];
    float acumulado = 0.f;
    #pragma unroll
    for(uint32_t k = 0; k < PARCELAS; ++k)
        acumulado += parcela[k];
    return acumulado;
}

/**
 * Soma as onze parcelas do token na ordem de referência.
 * @param e quantidade de tokens
 * @param a mapa token para linha compacta
 * @param s parcelas e saída
 * @return void
 * @throws Não lança; exige descritores e memória admitidos pelo chamador.
 * @llmdoc A soma é a de somar_parcelas. Com o latch de erro ligado não grava a saída.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void combinar_parcelas(Entrada e, Agrupamento a, Saidas s) {
    if(*a.erro) return;
    const size_t elementos = size_t(e.tokens)*OCULTO;
    for(size_t i = size_t(blockIdx.x)*TAMANHO_BLOCO+threadIdx.x; i < elementos; i += size_t(gridDim.x)*TAMANHO_BLOCO) {
        const uint32_t token = uint32_t(i/OCULTO), coluna = uint32_t(i%OCULTO);
        s.saida[i] = somar_parcelas(a.linhas, s.parcelas, token, coluna);
    }
}
} // namespace moe_grande
