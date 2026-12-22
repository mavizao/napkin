/**
 * Porta/expansão MXFP4 para faixas MoE de até 64 tokens.
 *
 * Responsabilidades: reunir ativações BF16 pela CSR, aplicar VALU nos experts
 * pequenos e WMMA nos demais, gravando SiLU(porta)*expansão em FP16 permutado;
 * fornecer à redução as peças comuns do pipeline WMMA por etapa K32 (reunião
 * com endereços fixos, buffer duplo na LDS, barreira só de LDS e grupo WMMA
 * com o token como operando A).
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Reusa desquantização e operandos WMMA da F3. Kernel separado do
 *   persistente: a LDS de 20480 bytes não ocupa a arena compartilhada de F1.
 *   O caminho WMMA anda em etapas de um grupo K32 com dois buffers de 64 linhas
 *   na LDS (passo de 80 B por linha: as 16 linhas de cada ds_load_b128 caem em
 *   bancos distintos). Na etapa s saem primeiro as cargas da ativação e dos pesos
 *   da etapa s+1; o WMMA da etapa s roda com elas em voo; a ativação seguinte só
 *   é gravada no outro buffer depois do WMMA, e uma barreira só de LDS fecha a
 *   etapa sem drenar as cargas globais. O token é o operando A do WMMA e o peso o
 *   operando B: cada lane acumula um canal só, com uma escala E8M0 por grupo, e
 *   as gravações saem em 32 B contíguos por meia onda. O corpo WMMA é instanciado
 *   por número de ladrilhos (1..4). A CTA da porta tem oito ondas (256 threads)
 *   e cada item cobre 128 canais de saída, 16 por onda: a reunião da ativação é
 *   feita uma vez para os 128 canais, então a ativação da faixa é lida 5 vezes.
 *   A porta larga anda em pares de etapas K32: na etapa ímpar de cada par saem
 *   juntas as cargas do par seguinte inteiro, a ativação por linha inteira de
 *   128 B por token (8 lanes por linha) e o peso com a meia onda baixa no grupo
 *   par e a alta no ímpar (os 32 B seguidos da mesma linha do leiaute L8); a
 *   etapa par não pede nada e não tem barreira. Com 1 ou 2 ladrilhos a LDS
 *   cabe mais pares: a larga anda em superetapas de 4 ou 2 pares, com dois
 *   conjuntos de buffers de etapa de LADRILHOS*16 linhas, e uma só barreira
 *   publica a ativação de todos os pares da superetapa seguinte (cada par ainda
 *   pede a sua na própria etapa ímpar). Na etapa par cada meia onda tira
 *   os bytes altos FP16 só do grupo que pediu (6 VALU por palavra) e recebe, por
 *   v_permlanex16, os da outra meia onda e o código; os pares FP16 de cada etapa
 *   saem de v_perm_b32 com seletor por meia onda (4 por palavra), então o operando
 *   B de cada etapa é o mesmo de antes. Quatro buffers de etapa na LDS (dois
 *   pares), uma barreira por par. A redução continua com CTA de TAMANHO_BLOCO e
 *   usa as peças comuns com os parâmetros padrão; a troca dos bytes altos entre as
 *   meias ondas (BytesGrupo e funções vizinhas) é modelo sobre o número de
 *   matrizes, 2 na porta e 1 na redução larga. A porta pequena desquantiza o
 *   MXFP4 por desquantizar_grupo_bytes (10 VALU por palavra de 8 códigos, com
 *   v_perm_b32), anda com porta e expansão juntas no laço de grupos, pede os
 *   pesos do ladrilho numa leva só e lê da LDS a ativação de cada token uma vez
 *   para as duas matrizes, um token adiante. Na LDS da pequena o uint4 d de cada
 *   grupo g fica na posição g*4 + (d ^ ((g >> 1) & 3)): as 8 lanes distintas de
 *   cada ds_load_b128 (lados 0..7, a passo de 64 B) caem em bancos distintos, sem
 *   o conflito de 4 vias do leiaute direto. Larga e pequena dão os mesmos pares FP16 da
 *   f3moe::desquantizar_grupo (16 por palavra); a redução (larga pela troca entre
 *   meias ondas, pequena por desquantizar_grupo_bytes) também.
 *   A porta larga pede os pesos do par seguinte na etapa par, no topo dela, antes da espera
 *   dos do par corrente, e o primeiro WMMA de cada cadeia usa o acumulador zero como
 *   constante embutida (sem a tupla de 8 VGPR zerados).
 *   A porta (larga e pequena) reúne a ativação da cópia FP16 permutada que a cauda do
 *   roteador grava uma vez por token no fim da área de parcelas (ativacao_porta,
 *   bloco_ativacao_porta), sem converter BF16 para FP16 em cada item.
 *   A porta pequena de cinco a oito tokens anda numa passada só, por metades de K
 *   (porta_expansao_pequena_passada_unica), e pede e desquantiza o peso do item uma vez.
 *   A porta larga cruza as meias ondas pelo ds_swizzle_b32 (cruzamento da LDS, fora do VALU):
 *   os bytes altos vão de l para l ^ 16 e a escala sai do código na própria lane, difundida
 *   da lane do grupo par e da do ímpar.
 */
#pragma once
#include <type_traits>
#include "interface.h"
#include "../f3_moe/moe_w4a16_device.h"
#include "../modelos/propriedades_modelo.h"
#include "../mxfp4_delta_e8m0.h"

// F3-M2, propriedade do modelo (propriedades_modelo::MOE_M2_F3): a última etapa/superetapa da porta larga omite a
// barreira LDS redundante (coberta pela barreira_lds de fim de item do laço dinâmico em calcular_porta_expansao), e
// zerar_controle_acumulador grava em uint4 (exigindo alinhamento de 16 B em s.parcelas e s.saida). Nos modelos sem a
// propriedade, a última etapa mantém a barreira própria e as gravações são escalares.

namespace moe_grande {
/** Porta larga com os pesos pedidos na etapa par e o zero embutido no WMMA. */
constexpr bool PESOS_ETAPA_PAR_PORTA = true;
/** Tokens de uma faixa pequena tratados numa passada só por porta_expansao_pequena_passada_unica. */
constexpr uint32_t TOKENS_PASSADA_PEQUENA = 8;
/** Porta larga com a troca entre meias ondas pelo ds_swizzle_b32. */
constexpr bool TROCA_LDS_PORTA = true;
/** Colunas K de cada etapa do pipeline WMMA (um grupo K32). */
constexpr uint32_t COLUNAS_ETAPA = 32;
/** uint4 de dados por linha de token numa etapa. */
constexpr uint32_t BLOCOS_ETAPA = COLUNAS_ETAPA / 8;
/** uint4 por linha de token num buffer de etapa: 4 de dados mais 1 de folga (80 B). */
constexpr uint32_t PASSO_LDS_ETAPA = BLOCOS_ETAPA + 1;
/** uint4 de um buffer de etapa: 64 linhas com folga (5120 B). */
constexpr uint32_t UINT4_BUFFER_ETAPA = TOKENS_POR_FAIXA * PASSO_LDS_ETAPA;
/** Etapas K32 da porta larga (K = OCULTO). */
constexpr uint32_t ETAPAS_PORTA = OCULTO / COLUNAS_ETAPA;
/** Colunas K de um par de etapas da porta larga: uma linha de 128 B por token. */
constexpr uint32_t COLUNAS_PAR = 2 * COLUNAS_ETAPA;
/** uint4 de dados por linha de token num par de etapas. */
constexpr uint32_t BLOCOS_PAR = COLUNAS_PAR / 8;
/** Pares de etapas da porta larga. */
constexpr uint32_t PARES_PORTA = ETAPAS_PORTA / 2;
/** uint4 da LDS da porta/expansão: máximo entre os 4 buffers de etapa (20480 B) e as 4 linhas pequenas (suporta Qwen3.8 e Qwen4). */
constexpr uint32_t UINT4_LDS_PORTA = (4 * UINT4_BUFFER_ETAPA > 4 * (OCULTO / 8))
    ? (4 * UINT4_BUFFER_ETAPA)
    : (4 * (OCULTO / 8));
static_assert(4 * UINT4_BUFFER_ETAPA <= UINT4_LDS_PORTA && 4 * (OCULTO / 8) <= UINT4_LDS_PORTA,
    "the four wide gate stage buffers and the small gate rows must fit in the gate LDS");
static_assert(TOKENS_POR_FAIXA == 4 * 16, "wide range has one to four 16-token tiles");
static_assert(ETAPAS_PORTA % 4 == 0, "the wide gate loop advances two pairs of stages at a time");
/** Threads da CTA da porta/expansão: oito ondas wave32. */
constexpr uint32_t TAMANHO_BLOCO_PORTA = 256;
/** Canais de saída (linhas do intermediário) de um item da porta: 16 por onda. */
constexpr uint32_t LINHAS_ITEM_PORTA = TAMANHO_BLOCO_PORTA / 32 * 16;
/** Itens da porta por faixa: blocos de LINHAS_ITEM_PORTA canais. */
constexpr uint32_t ITENS_PORTA_POR_FAIXA = INTERMEDIARIO / LINHAS_ITEM_PORTA;
static_assert(TAMANHO_BLOCO_PORTA % 32 == 0 && INTERMEDIARIO % LINHAS_ITEM_PORTA == 0,
    "gate items in whole blocks of 16 channels per wave");

/**
 * uint4 da reunião de um par de etapas por thread na CTA da porta.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @return teto de LADRILHOS*16*BLOCOS_PAR / TAMANHO_BLOCO_PORTA
 * @llmdoc Um ou dois ladrilhos dão um uint4 por thread (as threads além das
 *   LADRILHOS*128 posições não gravam); três ou quatro, dois.
 */
template <uint32_t LADRILHOS>
constexpr uint32_t lote_porta() {
    return (LADRILHOS * 16 * BLOCOS_PAR + TAMANHO_BLOCO_PORTA - 1) / TAMANHO_BLOCO_PORTA;
}

/**
 * Pares de etapas publicados por barreira na porta larga.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @return 4 com um ladrilho, 2 com dois, 1 com três ou quatro
 * @llmdoc Com 1 ou 2 ladrilhos cada buffer de etapa ocupa só LADRILHOS*16 linhas e a LDS da porta
 *   cabe dois conjuntos de 2N buffers (superetapas, porta_expansao_larga). Com 3 ou 4 a larga
 *   continua com uma barreira por par e os buffers de 64 linhas.
 */
template <uint32_t LADRILHOS>
constexpr uint32_t pares_superetapa() {
    return LADRILHOS == 1 ? 4u : LADRILHOS == 2 ? 2u : 1u;
}

/**
 * uint4 de um buffer de etapa nas superetapas: só as linhas dos ladrilhos da faixa.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa
 * @return LADRILHOS*16*PASSO_LDS_ETAPA
 * @llmdoc Mesmo passo de 80 B por linha dos buffers de 64 linhas (sem conflito de banco no WMMA).
 */
template <uint32_t LADRILHOS>
constexpr uint32_t uint4_buffer_superetapa() {
    return LADRILHOS * 16 * PASSO_LDS_ETAPA;
}
static_assert(2 * 2 * pares_superetapa<1>() * uint4_buffer_superetapa<1>() <= UINT4_LDS_PORTA &&
              2 * 2 * pares_superetapa<2>() * uint4_buffer_superetapa<2>() <= UINT4_LDS_PORTA,
    "both superstep buffer sets must fit in the gate LDS");
static_assert(PARES_PORTA % (2 * pares_superetapa<1>()) == 0 && PARES_PORTA % (2 * pares_superetapa<2>()) == 0,
    "the superstep loop advances two supersteps at a time");

/**
 * Endereços da reunião de uma faixa, fixos em todas as etapas do item.
 * @tparam LOTE uint4 por thread em cada etapa
 * @llmdoc deslocamentos é o elemento da linha de origem mais a coluna q*8 da
 *   etapa (na porta, do par de etapas), sem a coluna inicial. validos marca linha dentro da faixa
 *   (grava o valor); fora dela a linha de origem é a primeira da faixa (endereço
 *   válido) e o valor gravado é zero. ativos marca posição dentro das
 *   LADRILHOS*16 linhas do buffer.
 */
template <uint32_t LOTE>
struct ReuniaoEtapa {
    uint32_t deslocamentos[LOTE];
    bool validos[LOTE];
    bool ativos[LOTE];
};

/**
 * Barreira de CTA que espera só a LDS.
 * @return void
 * @llmdoc s_waitcnt lgkmcnt(0) e s_barrier num asm com clobber de memória: as
 *   gravações e leituras de LDS da etapa terminam antes da barreira e o
 *   compilador não move acessos à memória através dela. Não espera vmcnt nem
 *   vscnt (o __syncthreads com cerca de workgroup em modo WGP emite a espera de
 *   gravações e pode drenar as cargas): as cargas globais da etapa seguinte e as
 *   gravações do epílogo anterior continuam em voo. Mesmo padrão de b_ativ_hc.h.
 */
__device__ __forceinline__ void barreira_lds() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/**
 * Índice da thread na CTA, opaco ao compilador no ponto da chamada.
 * @return threadIdx.x
 * @throws Não lança.
 * @llmdoc asm volatile vazio sobre o valor: nenhuma instrução emitida e nenhum bit mudado. Por ter efeito
 *   colateral, não sai do laço de itens nem atravessa os outros pontos de ordem; os índices derivados dele
 *   (linha, lado, posição da reunião, token do componente, endereços na LDS) são calculados onde são usados,
 *   no item, e não içados para a entrada do kernel. Usado pela redução (no controle do down, 72 VGPR vivos
 *   atravessavam o laço K de quatro ladrilhos sem serem lidos nele) e, por indice_thread_porta, pela porta.
 *   Só índices inteiros mudam de lugar; nenhuma operação de ponto flutuante muda.
 */
__device__ __forceinline__ uint32_t indice_thread_item() {
    uint32_t thread = threadIdx.x;
    asm volatile("" : "+v"(thread));
    return thread;
}

/**
 * Índice da thread na CTA da porta, opaco no ponto da chamada e limitado a TAMANHO_BLOCO_PORTA.
 * @param onda índice da onda na CTA (threadIdx.x / 32), uniforme na onda e por isso num SGPR
 * @return threadIdx.x
 * @throws Não lança.
 * @llmdoc Refaz threadIdx.x como onda * 32 + lane (mbcnt), sem manter o VGPR da entrada vivo pelo kernel inteiro.
 *   Opaco como indice_thread_item, seguido de __builtin_assume(thread < TAMANHO_BLOCO_PORTA): o asm tira do
 *   compilador o valor, e com ele a faixa que o threadIdx.x traz do __launch_bounds__; a suposição devolve só a
 *   faixa, sem instrução emitida. Assim os testes que o controle já resolvia em compilação (linha da reunião
 *   dentro dos LADRILHOS*16 do buffer na porta larga de 3 e 4 ladrilhos) continuam resolvidos, e os índices
 *   da thread continuam sendo refeitos no item. No controle, 22 VGPR definidos na entrada do kernel (índices
 *   da porta pequena e dos outros ladrilhos) atravessavam sem uso o laço WMMA de quatro ladrilhos, no pico de
 *   212 vivos, e 20 deles o laço de ladrilhos da porta pequena, no pico de 200.
 */
__device__ __forceinline__ uint32_t indice_thread_porta(uint32_t onda) {
    asm volatile("" : "+s"(onda));  // cada chamada refaz a soma, em vez de reaproveitar a primeira num VGPR vivo
    uint32_t thread = onda * 32u + __builtin_amdgcn_mbcnt_lo(~0u, 0u);
    asm volatile("" : "+v"(thread));
    __builtin_assume(thread < TAMANHO_BLOCO_PORTA);
    return thread;
}

/**
 * Converte oito BF16 ao leiaute FP16 usado pela F3.
 * @param v oito BF16 em uma carga de 16 bytes
 * @return quatro pares FP16 na ordem permutada
 * @llmdoc Arredondamento FP16 nativo, sem saturação; valores fora da faixa viram inf.
 */
__device__ __forceinline__ uint4 converter_bloco(uint4 v) {
    using f3moe::meio2;
    const meio2 a = {(_Float16)__uint_as_float(v.x << 16), (_Float16)__uint_as_float(v.z << 16)};
    const meio2 b = {(_Float16)__uint_as_float(v.x & 0xffff0000u), (_Float16)__uint_as_float(v.z & 0xffff0000u)};
    const meio2 c = {(_Float16)__uint_as_float(v.y << 16), (_Float16)__uint_as_float(v.w << 16)};
    const meio2 d = {(_Float16)__uint_as_float(v.y & 0xffff0000u), (_Float16)__uint_as_float(v.w & 0xffff0000u)};
    return make_uint4(__builtin_bit_cast(uint32_t,a), __builtin_bit_cast(uint32_t,b),
                      __builtin_bit_cast(uint32_t,c), __builtin_bit_cast(uint32_t,d));
}

/**
 * Origem da ativação que a porta/expansão reúne.
 * @param e entrada do MoE (x BF16 natural)
 * @param s saídas do MoE (área de parcelas)
 * @return a cópia FP16 permutada gravada pela cauda do roteador no fim da área de parcelas
 *   (deslocamento_ativacao_FP16)
 * @throws Não lança; exige a cópia gravada no mesmo stream antes da porta.
 * @llmdoc A cópia tem o mesmo índice de elemento da entrada (token*OCULTO + coluna) e cada uint4 dela é
 *   converter_bloco do uint4 de mesmo índice da entrada: a reunião pede os mesmos endereços relativos.
 */
__device__ __forceinline__ const uint16_t* ativacao_porta(const Entrada& e, const Saidas& s) {
    return reinterpret_cast<const uint16_t*>(reinterpret_cast<const unsigned char*>(s.parcelas) +
                                             deslocamento_ativacao_FP16(e.tokens));
}

/**
 * Valor FP16 permutado de um uint4 reunido pela porta.
 * @param v uint4 lido de ativacao_porta
 * @return v, que já vem convertido da cópia FP16
 * @throws Não lança.
 * @llmdoc A cópia foi gravada por converter_bloco do mesmo uint4 da entrada (fechar_tokens_roteador), e a entrada
 *   não muda entre a cauda do roteador e a porta.
 */
__device__ __forceinline__ uint4 bloco_ativacao_porta(uint4 v) {
    return v;
}

/**
 * Máscara da magnitude E2M1 em cada byte (0x0E0E0E0E), opaca ao compilador.
 * @return 0x0E0E0E0E
 * @llmdoc asm vazio não volátil sobre a constante, sem instrução emitida além do v_mov da constante
 *   (que o compilador pode tirar do laço, por ser puro). Sem ele a máscara constante se dobra em
 *   ~m = 0xF1F1F1F1 e a mistura (a & m) | (b & ~m) não vira v_bfi_b32.
 */
__device__ __forceinline__ uint32_t mascara_magnitude() {
    uint32_t mascara = 0x0E0E0E0Eu;
    asm("" : "+v"(mascara));
    return mascara;
}

/**
 * Bytes altos FP16 dos 8 códigos E2M1 de uma palavra MXFP4, separados em nibbles pares e ímpares.
 * @param w palavra de 32 bits com 8 códigos E2M1 (elemento 8d+j no nibble j)
 * @param magnitude 0x0E0E0E0E vindo de mascara_magnitude (opaca ao compilador)
 * @param pares saída: byte k = byte alto FP16 do nibble 2k (n0, n2, n4, n6)
 * @param impares saída: byte k = byte alto FP16 do nibble 2k+1 (n1, n3, n5, n7)
 * @return void
 * @llmdoc Os 6 VALU comuns de pares_fp16_palavra (um v_and do sinal, dois deslocamentos e um v_bfi para os
 *   pares, um deslocamento e um v_bfi para os ímpares). Os quatro pares FP16 da palavra saem dos bytes destas
 *   duas palavras por v_perm_b32: pares_fp16_palavra (seletor literal, porta e redução pequenas) e pares_etapa
 *   (seletor por meia onda, porta e redução largas).
 */
__device__ __forceinline__ void bytes_altos_palavra(uint32_t w, uint32_t magnitude, uint32_t& pares, uint32_t& impares) {
    const uint32_t sinais = w & 0x88888888u;
    pares = ((w << 1) & magnitude) | ((sinais << 4) & ~magnitude);
    impares = ((w >> 3) & magnitude) | (sinais & ~magnitude);
}

/**
 * Quatro pares FP16 de uma palavra a partir dos seus bytes altos (bytes_altos_palavra).
 * @param pares byte k = byte alto FP16 do nibble 2k
 * @param impares byte k = byte alto FP16 do nibble 2k+1
 * @param p saída: p[I] = bits do meio2 (baixo = elemento 8d+I, alto = elemento 8d+I+4), I = 0..3
 * @return void
 * @llmdoc 4 v_perm_b32 com seletor literal: cada um põe 0x00 nos bytes 0 e 2 e os bytes altos dos nibbles I e
 *   I+4 nos bytes 1 e 3. Usada por pares_fp16_palavra (porta e redução pequenas) e pela etapa ímpar da redução
 *   larga, sobre os bytes do grupo ímpar já em todas as lanes.
 */
__device__ __forceinline__ void pares_dos_bytes(uint32_t pares, uint32_t impares, uint32_t* p) {
    // seletor do v_perm_b32 (byte menos significativo primeiro): 0..3 = bytes de pares, 4..7 = de impares, 0x0C = zero
    p[0] = __builtin_amdgcn_perm(impares, pares, 0x020C000Cu);
    p[1] = __builtin_amdgcn_perm(impares, pares, 0x060C040Cu);
    p[2] = __builtin_amdgcn_perm(impares, pares, 0x030C010Cu);
    p[3] = __builtin_amdgcn_perm(impares, pares, 0x070C050Cu);
}

/**
 * Quatro pares FP16 (E2M1 × 2^−14) de uma palavra de 8 códigos MXFP4, pelos bytes altos.
 * @param w palavra de 32 bits com 8 códigos E2M1 (elemento 8d+j no nibble j)
 * @param magnitude 0x0E0E0E0E vindo de mascara_magnitude (opaca ao compilador)
 * @param p saída: p[I] = bits do meio2 (baixo = elemento 8d+I, alto = elemento 8d+I+4), I = 0..3
 * @return void
 * @llmdoc O FP16 de um código s e1 e0 m tem o byte baixo zero e o byte alto s·2^7 + (e1 e0 m)·2.
 *   pares guarda esse byte alto dos nibbles pares (n0, n2, n4, n6 nos bytes 0..3) e impares o dos
 *   ímpares (n1, n3, n5, n7): magnitude deslocada sob a máscara 0x0E de cada byte e sinal tirado de
 *   w & 0x88888888 (o bit 3 do nibble par vai ao bit 7 por <<4, e o carregado para o bit 3 do byte
 *   seguinte cai dentro da máscara; o bit 7 do nibble ímpar já está no lugar). As duas misturas
 *   (a & m) | (b & ~m) saem como v_bfi_b32 porque a máscara é opaca: com a constante o compilador
 *   emitia v_and + v_and_or. Cada par sai de um v_perm_b32 que põe 0x00 nos bytes 0 e 2 e os bytes
 *   altos dos nibbles I e I+4 nos bytes 1 e 3. São 10 VALU por palavra (6 comuns + 4 v_perm) contra
 *   16 do deslocamento e máscara por par de f3moe::par_fp16 (contadas no laço L4 da 765); os bits de
 *   cada par são os de (em & 0x0E000E00) | (s & 0x80008000), conferidos nas 2^32 palavras
 *   (testes/prova_pares.cpp). Fórmula da moe-prefill-r2 (r20); os v_perm saem de pares_dos_bytes.
 */
__device__ __forceinline__ void pares_fp16_palavra(uint32_t w, uint32_t magnitude, uint32_t* p) {
    uint32_t pares, impares;
    bytes_altos_palavra(w, magnitude, pares, impares);
    pares_dos_bytes(pares, impares, p);
}

/**
 * Desquantiza 16 B (um grupo K32) em 16 pares FP16, pelos bytes altos.
 * @param v 16 B do peso MXFP4
 * @param p saída: p[4d+I] = par (8d+I, 8d+I+4), o mesmo da f3moe::desquantizar_grupo
 * @return void
 * @llmdoc Mesmo contrato e mesmos bits da f3moe::desquantizar_grupo, com 40 VALU por grupo em vez de
 *   64 (pares_fp16_palavra). Usada pela porta pequena e pela redução pequena; as largas trocam os bytes
 *   altos entre as meias ondas (bytes_grupo, pares_etapa). O decode continua com a da f3moe.
 */
__device__ __forceinline__ void desquantizar_grupo_bytes(const uint4 v, uint32_t (&p)[16]) {
    const uint32_t magnitude = mascara_magnitude();
    pares_fp16_palavra(v.x, magnitude, p + 0);
    pares_fp16_palavra(v.y, magnitude, p + 4);
    pares_fp16_palavra(v.z, magnitude, p + 8);
    pares_fp16_palavra(v.w, magnitude, p + 12);
}

/**
 * Troca do uint4 dentro de um grupo K32 no leiaute da ativação da porta pequena na LDS.
 * @param grupo grupo K32 (64 B da linha do token)
 * @return valor de 0 a 3 que se aplica por XOR ao índice d (0..3) do uint4 do grupo
 * @llmdoc O uint4 d do grupo g fica na posição g*4 + (d ^ troca_grupo_pequena(g)). Na leitura
 *   da pequena a lane lê o grupo lado + 8q (lado = lane%8): com o leiaute direto os lados pares
 *   caem nos mesmos 4 bancos de 4 B (passo de 64 B = 16 bancos) e os ímpares nos mesmos outros 4,
 *   conflito de 4 vias em toda ds_load_b128. Com (g >> 1) & 3 = lado >> 1 os quatro lados pares
 *   (e os quatro ímpares) leem o pedaço d em posições 16 B diferentes: 32 bancos distintos por
 *   instrução (e nenhum repetido no modelo de 64 bancos). Só muda onde o valor fica, não o valor.
 */
__device__ __forceinline__ uint32_t troca_grupo_pequena(uint32_t grupo) {
    return (grupo >> 1) & 3u;
}

/**
 * Reúne uma fatia das ativações na LDS, LOTE uint4 por thread a cada passada.
 * Usada só pela porta pequena, com a CTA de TAMANHO_BLOCO_PORTA threads.
 * @tparam LOTE uint4 por thread cujas cargas saem juntas antes da primeira espera
 * @param ativacao origem da ativação (ativacao_porta: entrada BF16 ou cópia FP16 permutada)
 * @param a CSR
 * @param f faixa do especialista
 * @param inicio_token primeira posição na faixa
 * @param linhas quantidade de linhas da LDS, incluindo preenchimento
 * @param inicio_k primeira coluna natural
 * @param colunas largura da fatia
 * @param passo uint4 entre linhas consecutivas da LDS, no mínimo colunas/8
 * @param destino LDS de uint4, linha j a partir de j*passo, no leiaute trocado (troca_grupo_pequena)
 * @param thread threadIdx.x tomado no item (indice_thread_porta)
 * @return void
 * @llmdoc Somente linhas além da faixa recebem zero; token válido nunca usa fallback.
 *   Com passo maior que colunas/8 a folga do fim de cada linha não é escrita nem lida.
 *   O uint4 q da linha (grupo q/4 contado a partir de inicio_k, pedaço q%4) vai para a
 *   posição (q/4)*4 + (q%4 ^ troca_grupo_pequena(q/4)), a que ler_token_pequena lê.
 *   As LOTE leituras da CSR saem juntas, depois as LOTE cargas de ativação: duas
 *   latências globais por passada em vez de duas por uint4. Linha além da faixa
 *   lê a primeira linha da faixa (endereço válido) e grava zero; o valor gravado
 *   em cada posição é o mesmo da reunião elemento a elemento. O uint4 gravado sai de
 *   bloco_ativacao_porta: converter_bloco da entrada BF16 ou o uint4 da cópia FP16, que é o mesmo valor.
 */
template <uint32_t LOTE>
__device__ __forceinline__ void reunir_ativacao(const uint16_t* ativacao, Agrupamento a, FaixaEspecialista f,
    uint32_t inicio_token, uint32_t linhas, uint32_t inicio_k, uint32_t colunas, uint32_t passo, uint4* destino,
    uint32_t thread) {
    const uint32_t blocos = colunas / 8, total = linhas * blocos;
    for(uint32_t base = thread; base < total; base += LOTE * TAMANHO_BLOCO_PORTA) {
        uint32_t tokens[LOTE];
        bool validos[LOTE];
        #pragma unroll
        for(uint32_t r = 0; r < LOTE; ++r) {
            const uint32_t j = (base + r * TAMANHO_BLOCO_PORTA) / blocos;
            validos[r] = inicio_token + j < f.quantidade;
            tokens[r] = extrair_token_csr(a.tokens[f.primeira + (validos[r] ? inicio_token + j : 0u)]);
        }
        uint4 brutos[LOTE];
        #pragma unroll
        for(uint32_t r = 0; r < LOTE; ++r) {
            const uint32_t q = (base + r * TAMANHO_BLOCO_PORTA) % blocos;
            brutos[r] = *reinterpret_cast<const uint4*>(ativacao + size_t(tokens[r]) * OCULTO + inicio_k + q * 8);
        }
        #pragma unroll
        for(uint32_t r = 0; r < LOTE; ++r) {
            const uint32_t i = base + r * TAMANHO_BLOCO_PORTA, q = i % blocos, grupo = q / 4;
            if(i < total)
                destino[(i / blocos) * passo + grupo * 4 + ((q % 4) ^ troca_grupo_pequena(grupo))] =
                    validos[r] ? bloco_ativacao_porta(brutos[r]) : make_uint4(0,0,0,0);
        }
    }
}

/**
 * Endereços da reunião da porta larga, lidos da CSR uma vez por item.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @param a CSR
 * @param f faixa
 * @param thread threadIdx.x tomado no item (indice_thread_porta)
 * @return posições da entrada BF16 de cada uint4 que a thread reúne em todo par de etapas
 * @llmdoc A thread t reúne, em todo par, as posições t + r*TAMANHO_BLOCO_PORTA
 *   da linha de 128 B dos tokens (linha /BLOCOS_PAR, bloco %BLOCOS_PAR): oito
 *   lanes seguidas cobrem a linha inteira de um token, e cada instrução da onda
 *   pede 4 linhas inteiras. A linha de token e o bloco não mudam entre pares, só
 *   a coluna inicial. Por isso o índice da CSR sai uma vez por item, não uma vez
 *   por par. token*OCULTO cabe em 32 bits (32768*2560 elementos).
 */
template <uint32_t LADRILHOS>
__device__ __forceinline__ ReuniaoEtapa<lote_porta<LADRILHOS>()> preparar_reuniao_porta(Agrupamento a,
    FaixaEspecialista f, uint32_t thread) {
    constexpr uint32_t LOTE = lote_porta<LADRILHOS>();
    ReuniaoEtapa<LOTE> reuniao;
    #pragma unroll
    for(uint32_t r = 0; r < LOTE; ++r) {
        const uint32_t posicao = thread + r * TAMANHO_BLOCO_PORTA, linha = posicao / BLOCOS_PAR;
        reuniao.ativos[r] = linha < LADRILHOS * 16;
        reuniao.validos[r] = linha < f.quantidade;
        const uint32_t token = extrair_token_csr(a.tokens[f.primeira + (reuniao.validos[r] ? linha : 0u)]);
        reuniao.deslocamentos[r] = token * OCULTO + (posicao % BLOCOS_PAR) * 8;
    }
    return reuniao;
}

/**
 * Emite as cargas globais da reunião de uma etapa.
 * @tparam LOTE uint4 por thread
 * @param origem ativação de 16 bits (BF16 da entrada ou FP16 do intermediário)
 * @param reuniao endereços fixos do item
 * @param inicio_k primeira coluna da etapa
 * @param brutos destino em registradores, consumido por gravar_reuniao_par / gravar_reuniao_par_reducao
 * @return void
 * @llmdoc Só emite as cargas; quem espera é gravar_reuniao_par ou gravar_reuniao_par_reducao, depois do WMMA da
 *   etapa corrente. Posição inativa lê um endereço válido e não grava.
 */
template <uint32_t LOTE>
__device__ __forceinline__ void pedir_reuniao(const uint16_t* origem, const ReuniaoEtapa<LOTE>& reuniao,
    uint32_t inicio_k, uint4 (&brutos)[LOTE]) {
    #pragma unroll
    for(uint32_t r = 0; r < LOTE; ++r)
        brutos[r] = *reinterpret_cast<const uint4*>(origem + reuniao.deslocamentos[r] + inicio_k);
}

/**
 * Grava nos dois buffers de etapa de um par a reunião da porta já carregada.
 * @tparam LOTE uint4 por thread
 * @tparam PASSO_BUFFER uint4 entre o buffer da etapa par e o da ímpar (UINT4_BUFFER_ETAPA, ou
 *   uint4_buffer_superetapa nas superetapas de 1 e 2 ladrilhos)
 * @param reuniao endereços fixos do item (preparar_reuniao_porta)
 * @param brutos uint4 emitidos por pedir_reuniao para o par, da origem ativacao_porta (BF16 da entrada ou cópia FP16)
 * @param buffers primeiro buffer do par na LDS; o segundo começa PASSO_BUFFER depois
 * @param thread threadIdx.x tomado no item (indice_thread_porta)
 * @return void
 * @llmdoc Os blocos 0..3 da linha de 128 B do token vão para o buffer da etapa par
 *   e os blocos 4..7 para o da ímpar, na mesma linha j*PASSO_LDS_ETAPA e na mesma
 *   coluna %4: cada buffer de etapa fica igual ao que a reunião por etapa gravava
 *   (converter_bloco dos mesmos 8 BF16, zero fora da faixa). A folga não é escrita.
 *   O valor sai de bloco_ativacao_porta: o uint4 da cópia, já convertido uma vez por token pela cauda do
 *   roteador, sem a conversão repetida em cada item.
 */
template <uint32_t LOTE, uint32_t PASSO_BUFFER = UINT4_BUFFER_ETAPA>
__device__ __forceinline__ void gravar_reuniao_par(const ReuniaoEtapa<LOTE>& reuniao, const uint4 (&brutos)[LOTE],
    uint4* buffers, uint32_t thread) {
    static_assert(TAMANHO_BLOCO_PORTA % BLOCOS_PAR == 0, "each batch round starts at the same block of the token row");
    // Endereço da rodada 0; a rodada r soma r * TAMANHO_BLOCO_PORTA / BLOCOS_PAR linhas, deslocamento imediato do ds.
    const uint32_t bloco = thread % BLOCOS_PAR;
    uint4* const destino = buffers + (bloco / BLOCOS_ETAPA) * PASSO_BUFFER + (thread / BLOCOS_PAR) * PASSO_LDS_ETAPA +
                           bloco % BLOCOS_ETAPA;
    #pragma unroll
    for(uint32_t r = 0; r < LOTE; ++r) {
        if(reuniao.ativos[r]) {
            uint4 valor = make_uint4(0,0,0,0);
            if(reuniao.validos[r]) valor = bloco_ativacao_porta(brutos[r]);
            destino[r * (TAMANHO_BLOCO_PORTA / BLOCOS_PAR) * PASSO_LDS_ETAPA] = valor;
        }
    }
}

/**
 * WMMA F16 16x16x16 sobre o acumulador zero, com o zero como constante embutida.
 * @param a operando A (token)
 * @param b operando B (peso)
 * @return o produto A·B somado a +0.0 em cada elemento
 * @llmdoc Mesma instrução v_wmma_f32_16x16x16_f16 do __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 com C = {+0.0,…},
 *   mas com o src2 codificado como a constante 0 (+0.0 em F32), que o compilador não emite: sai a tupla de 8 VGPR
 *   zerados (e os v_mov que a refazem a cada etapa). Asm sem volatile (o escalonador pode movê-lo) e saída
 *   "=&v" (early clobber): o destino não se sobrepõe a A nem a B, como a instrução exige. A semântica de src2 = 0
 *   contra a tupla zerada é provada por bits no focal.
 */
__device__ __forceinline__ f3moe::real8 wmma_sobre_zero(const f3moe::meio16 a, const f3moe::meio16 b) {
    f3moe::real8 d;
    asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, 0" : "=&v"(d) : "v"(a), "v"(b));
    return d;
}

/**
 * Um grupo K32 de porta e de expansão sobre o mesmo ladrilho de 16 tokens.
 * @tparam ZERO_EMBUTIDO verdadeiro na porta larga de produção (PESOS_ETAPA_PAR_PORTA): o primeiro WMMA de cada
 *   cadeia por wmma_sobre_zero
 * @param pares_porta pares FP16 da porta do canal da lane (lane % 16)
 * @param pares_expansao pares FP16 da expansão do mesmo canal
 * @param xg LDS do token da lane (lane % 16), 4 blocos de 8 do grupo
 * @param escala_porta escala E8M0 do grupo no canal da lane, porta
 * @param escala_expansao escala E8M0 do grupo no canal da lane, expansão
 * @param acumulado_porta acumulador 16×16 da porta (linhas = tokens, colunas = canais)
 * @param acumulado_expansao acumulador 16×16 da expansão
 * @return void
 * @llmdoc Token no operando A e peso no operando B: cada elemento é a mesma soma
 *   dos mesmos 32 produtos FP16 exatos do f3moe::grupo_wmma, só com a matriz
 *   transposta. Par de WMMA num acumulador zerado e 8 FMAs com a escala; como a
 *   coluna do acumulador é o canal da lane, a escala é uma só por lane, sem a
 *   redistribuição DPP. Os dois ds_load_b128 pares do token saem uma vez e
 *   alimentam as duas matrizes; as duas cadeias WMMA ficam intercaladas. As FMAs
 *   da porta (i) e da expansão (i^1) saem intercaladas: os dois temporários WMMA
 *   caem no mesmo banco elemento a elemento, e com i^1 o par vira v_dual_fmac
 *   (mesmas FMAs independentes, bits iguais). Com ZERO_EMBUTIDO só o primeiro WMMA
 *   de cada cadeia troca o acumulador zerado em VGPR pela constante 0 (wmma_sobre_zero).
 */
template <bool ZERO_EMBUTIDO>
__device__ __forceinline__ void grupo_wmma_porta_expansao(const uint32_t (&pares_porta)[16],
    const uint32_t (&pares_expansao)[16], const uint4* xg, float escala_porta, float escala_expansao,
    f3moe::real8& acumulado_porta, f3moe::real8& acumulado_expansao) {
    using namespace f3moe;
    const meio16 inferior = operando_lds(xg), superior = operando_lds(xg + 2);
    real8 porta = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    real8 expansao = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (ZERO_EMBUTIDO) {
        porta = wmma_sobre_zero(inferior, operando(pares_porta, 0));
        expansao = wmma_sobre_zero(inferior, operando(pares_expansao, 0));
    } else {
        porta = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(inferior, operando(pares_porta, 0), porta);
        expansao = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(inferior, operando(pares_expansao, 0), expansao);
    }
    porta = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(superior, operando(pares_porta, 8), porta);
    expansao = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(superior, operando(pares_expansao, 8), expansao);
    #pragma unroll
    for(uint32_t i = 0; i < 8; ++i) {
        acumulado_porta[i] = fmaf(porta[i], escala_porta, acumulado_porta[i]);
        acumulado_expansao[i ^ 1u] = fmaf(expansao[i ^ 1u], escala_expansao, acumulado_expansao[i ^ 1u]);
    }
}

/**
 * Um grupo K32 de uma matriz sobre um ladrilho de 16 tokens, token no operando A.
 * @tparam ZERO_EMBUTIDO verdadeiro para usar wmma_sobre_zero no primeiro WMMA (A3.3.3)
 * @param pares pares FP16 do canal da lane (lane % 16)
 * @param xg LDS do token da lane (lane % 16), 4 blocos de 8 do grupo
 * @param escala escala E8M0 do grupo no canal da lane
 * @param acumulado acumulador 16×16 (linhas = tokens, colunas = canais)
 * @return void
 * @llmdoc Transposta do f3moe::grupo_wmma: mesmos dois WMMA sobre acumulador
 *   zerado com os mesmos produtos e as mesmas 8 FMAs de escala por elemento.
 */
template <bool ZERO_EMBUTIDO = false>
__device__ __forceinline__ void grupo_wmma_tokens(const uint32_t (&pares)[16], const uint4* xg, float escala,
    f3moe::real8& acumulado) {
    using namespace f3moe;
    real8 z;
    if constexpr (ZERO_EMBUTIDO) {
        z = wmma_sobre_zero(operando_lds(xg), operando(pares, 0));
    } else {
        z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(operando_lds(xg), operando(pares, 0), z);
    }
    z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(operando_lds(xg + 2), operando(pares, 8), z);
    #pragma unroll
    for(uint32_t i = 0; i < 8; ++i) acumulado[i] = fmaf(z[i], escala, acumulado[i]);
}

/** Aplica o mesmo produto WMMA com duas cópias da escala.
 * @tparam ZERO_EMBUTIDO verdadeiro para usar wmma_sobre_zero no primeiro WMMA (A3.3.3)
 * @param pares peso desquantizado da etapa.
 * @param xg ativação FP16 do ladrilho.
 * @param escala fator original do grupo.
 * @param acumulado oito componentes F32 atualizados na ordem original.
 * @return Nada.
 * @throws Não lança no dispositivo.
 * @llmdoc Expõe um par consecutivo ao alocador, sem prometer emissão VOPD. */
template <bool ZERO_EMBUTIDO = false>
__device__ __forceinline__ void grupo_wmma_tokens_VOPD(const uint32_t (&pares)[16], const uint4* xg, float escala,
    f3moe::real8& acumulado) {
    using namespace f3moe;
    using Escalas = float __attribute__((ext_vector_type(2)));
    Escalas escalas = {escala, escala};
    asm("" : "+v"(escalas));
    real8 z;
    if constexpr (ZERO_EMBUTIDO) {
        z = wmma_sobre_zero(operando_lds(xg), operando(pares, 0));
    } else {
        z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(operando_lds(xg), operando(pares, 0), z);
    }
    z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(operando_lds(xg + 2), operando(pares, 8), z);
    #pragma unroll
    for(uint32_t i = 0; i < 8; ++i) acumulado[i] = fmaf(z[i], escalas[i & 1u], acumulado[i]);
}

/**
 * Ponto de ordem: o acumulador fica pronto aqui, antes do ladrilho seguinte.
 * @param acumulado acumulador 16×16 do ladrilho recém-somado
 * @return void
 * @llmdoc asm volatile vazio que lê e reescreve os 8 valores, sem instrução emitida
 *   nem mudança de bits. Por ler o acumulador, obriga as 8 FMAs de escala a saírem
 *   antes dele; por ter efeito colateral, fica na cadeia de ordem junto com os
 *   ds_load do ladrilho seguinte, que não sobem acima dele. Assim só o operando do
 *   token e o acumulador zerado do ladrilho corrente ficam vivos (a sched_barrier
 *   não impede o SelectionDAG de juntar os ladrilhos).
 */
__device__ __forceinline__ void fixar_acumulador(f3moe::real8& acumulado) {
    float a0 = acumulado[0], a1 = acumulado[1], a2 = acumulado[2], a3 = acumulado[3];
    float a4 = acumulado[4], a5 = acumulado[5], a6 = acumulado[6], a7 = acumulado[7];
    asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
    acumulado[0] = a0; acumulado[1] = a1; acumulado[2] = a2; acumulado[3] = a3;
    acumulado[4] = a4; acumulado[5] = a5; acumulado[6] = a6; acumulado[7] = a7;
}

/**
 * Ponto de ordem: a desquantização do grupo começa aqui, não antes.
 * @param bruto 16 B de peso MXFP4 do grupo, já pedidos
 * @param codigo código E8M0 do grupo, já pedido
 * @return void
 * @llmdoc asm volatile vazio sobre o peso e o código, sem instrução emitida nem
 *   mudança de bits. É o primeiro uso dos registradores da carga: o s_waitcnt do
 *   peso cai aqui, depois de emitidas as cargas da etapa seguinte, e a
 *   desquantização não sobe acima das cargas.
 */
__device__ __forceinline__ void fixar_peso(uint4& bruto, uint32_t& codigo) {
    uint32_t x = bruto.x, y = bruto.y, z = bruto.z, w = bruto.w;
    asm volatile("" : "+v"(x), "+v"(y), "+v"(z), "+v"(w), "+v"(codigo));
    bruto = make_uint4(x, y, z, w);
}

/**
 * Peso e código E8M0 da porta e da expansão, para o canal da lane.
 * @llmdoc Índice 0 é a porta, 1 a expansão. Pedidos por par de etapas, a lane
 *   guarda o grupo par (lanes 0..15) ou o ímpar (lanes 16..31) do par;
 *   bytes_grupo tira deles os bytes altos do grupo da própria meia onda.
 *   Registradores em voo entre a etapa que os pede (a etapa ímpar, ou a etapa
 *   par anterior quando PESOS_PAR é verdadeiro) e a etapa par seguinte, que os espera.
 */
/** Total constante de super-blocos de 256 escalas em um banco de matriz MoE (`(EXPERTS + 1) * BYTES_ESCALA / 256`). */
inline constexpr uint32_t NUM_SB_MOE_GRANDE =
    (uint32_t(f3moe::N_EXPERTS + 1) * uint32_t(f3moe::BYTES_ESCALA)) / 256u;
static_assert((f3moe::BYTES_ESCALA % 256) == 0, "BYTES_ESCALA must be a multiple of 256 for Delta-E8M0");

/**
 * Descritor compacto em SGPRs (0 VGPRs) de uma fatia de especialista dentro de um banco Delta-E8M0 do MoE.
 * @llmdoc Preserva ocupação de 8 ondas/SIMD (<= 192 VGPR) nos corpos WMMA de `porta_expansao` e `reducao` sem
 *   materializar ponteiros derivados em VGPRs.
 */
struct FatiaEscalaDeltaE8M0MoE {
    const uint8_t* banco;  ///< ponteiro escalar (SGPR) do início do banco Delta-E8M0
    uint32_t exp_off_s;    ///< deslocamento uniforme do especialista (`expert * BYTES_ESCALA`)
};

/**
 * Peso e código E8M0 da porta e da expansão em voo entre etapas WMMA (especializado em duas fases para Delta-E8M0).
 * @tparam EscalaT `const uint8_t*` no caminho bruto ou `FatiaEscalaDeltaE8M0MoE` no caminho comprimido
 * @llmdoc No caminho bruto preserva 10 VGPRs (`brutos[2]` + `codigos[2]`). No caminho Delta-E8M0 mantém em voo as
 *   cargas assíncronas `hi` e `b0_pre` sem espera antes do `sched_barrier(0)`, liberando `b0_pre` em `resolver_pesos_porta`
 *   e combinando com `BytesGrupoImparPorta` (17 VGPRs) para respeitar `<= 192` VGPRs (`8` ondas/SIMD, `0` spill).
 */
template <typename EscalaT = const uint8_t*>
struct PesosEtapaPortaT {
    uint4 brutos[2];
    uint32_t codigos[2];
};

template <>
struct PesosEtapaPortaT<FatiaEscalaDeltaE8M0MoE> {
    uint4 brutos[2];
    uint32_t codigos[2];
    uint32_t b0_pre[2];
};

using PesosEtapaPorta = PesosEtapaPortaT<const uint8_t*>;

/**
 * Carrega um código E8M0 bruto a partir de ponteiro plano.
 * @tparam NT verdadeiro para carga não temporal (VALU), falso para carga normal (WMMA)
 * @param ptr início das escalas do especialista
 * @param desl deslocamento da escala dentro do especialista
 * @return uint32_t código E8M0 (`0..255`)
 * @llmdoc Delega diretamente a `f3moe::carregar_escala<NT>`.
 */
template <bool NT = false>
__device__ __forceinline__ uint32_t carregar_escala_porta_opt(const uint8_t* ptr, uint32_t desl) {
    return f3moe::carregar_escala<NT>(ptr + desl);
}

/**
 * Decodifica em O(1) um código E8M0 a partir de uma `FatiaEscalaDeltaE8M0MoE` com `NUM_SB_MOE_GRANDE` fixo.
 * @tparam NT ignorado (mantido por simetria com a sobrecarga bruta)
 * @param fatia descritor escalar do banco Delta-E8M0 e deslocamento do especialista
 * @param desl deslocamento da escala dentro do especialista
 * @return uint32_t código E8M0 exato (`δ = 0`)
 * @llmdoc Sobrecarga de fase única.
 */
template <bool NT = false>
__device__ __forceinline__ uint32_t carregar_escala_porta_opt(const FatiaEscalaDeltaE8M0MoE& fatia,
                                                              uint32_t desl) {
    return mxfp4_delta_e8m0::ler_escala_fixo_delta_e8m0<NUM_SB_MOE_GRANDE>(fatia.banco, fatia.exp_off_s + desl);
}

/**
 * Emite as cargas assíncronas de peso e escala de um grupo K32 da porta e da expansão sem `s_waitcnt`.
 * @tparam EscalaT `const uint8_t*` ou `FatiaEscalaDeltaE8M0MoE`
 * @param pesos bancos MXFP4 do especialista (porta, expansão)
 * @param escalas descritores de escala do especialista
 * @param linha canal da lane
 * @param grupo grupo K32 da lane
 * @return PesosEtapaPortaT<std::remove_cv_t<EscalaT>> cargas do par em voo
 * @llmdoc Em Delta-E8M0 emite apenas as duas cargas constantes de 32 bits (`hi` e `b0`), decodificando após o WMMA anterior.
 */
template <typename EscalaT>
__device__ __forceinline__ PesosEtapaPortaT<std::remove_cv_t<EscalaT>> pedir_pesos_porta(const uint8_t* const (&pesos)[2],
    const EscalaT (&escalas)[2], uint32_t linha, uint32_t grupo) {
    using namespace f3moe;
    using GeometriaPorta = Geometria<OCULTO, INTERMEDIARIO, 8>;
    using EscSemCV = std::remove_cv_t<EscalaT>;
    PesosEtapaPortaT<EscSemCV> pedidos;
    const uint32_t desl_w = GeometriaPorta::template desl_peso<true>(linha, grupo);
    const uint32_t desl_s = GeometriaPorta::template desl_escala<true>(linha, grupo);
    if constexpr (std::is_same_v<EscSemCV, FatiaEscalaDeltaE8M0MoE>) {
        #pragma unroll
        for(uint32_t matriz = 0; matriz < 2; ++matriz) {
            pedidos.brutos[matriz] = carregar_peso<false>(pesos[matriz] + desl_w);
            mxfp4_delta_e8m0::emitir_escala_fixo_delta_e8m0<NUM_SB_MOE_GRANDE>(
                escalas[matriz].banco, escalas[matriz].exp_off_s + desl_s,
                pedidos.codigos[matriz], pedidos.b0_pre[matriz]);
        }
    } else {
        #pragma unroll
        for(uint32_t matriz = 0; matriz < 2; ++matriz) {
            pedidos.brutos[matriz] = carregar_peso<false>(pesos[matriz] + desl_w);
            pedidos.codigos[matriz] = carregar_escala_porta_opt<false>(escalas[matriz], desl_s);
        }
    }
    return pedidos;
}

/** No-op para pesos E8M0 brutos (código já carregado em `atuais.codigos`). */
__device__ __forceinline__ void resolver_pesos_porta(PesosEtapaPortaT<const uint8_t*>&,
                                                     const uint8_t* const (&)[2],
                                                     uint32_t,
                                                     uint32_t) noexcept {}

/** Conclui a decodificação O(1) das escalas Delta-E8M0 pré-carregadas e encerra a vida útil de `b0_pre`. */
__device__ __forceinline__ void resolver_pesos_porta(PesosEtapaPortaT<FatiaEscalaDeltaE8M0MoE>& atuais,
                                                     const FatiaEscalaDeltaE8M0MoE (&escalas)[2],
                                                     uint32_t linha,
                                                     uint32_t grupo_atual) noexcept {
    using GeometriaPorta = f3moe::Geometria<OCULTO, INTERMEDIARIO, 8>;
    const uint32_t desl_s = GeometriaPorta::template desl_escala<true>(linha, grupo_atual);
    #pragma unroll
    for(uint32_t matriz = 0; matriz < 2; ++matriz) {
        uint32_t hi = atuais.codigos[matriz];
        uint32_t b0 = atuais.b0_pre[matriz];
        asm volatile("" : "+v"(hi), "+v"(b0));
        atuais.b0_pre[matriz] = 0u;
        atuais.codigos[matriz] = mxfp4_delta_e8m0::finalizar_escala_fixo_delta_e8m0<NUM_SB_MOE_GRANDE>(
            escalas[matriz].banco, escalas[matriz].exp_off_s + desl_s, hi, b0);
    }
}

/**
 * Valor da lane de mesmo índice na outra meia onda.
 * @param v palavra da lane
 * @return palavra da lane l ^ 16
 * @llmdoc v_permlanex16_b32 com a seleção identidade (mesmo idioma de
 *   f3_qsahc::outra_linha16): só move bits. O valor antigo do destino só fica
 *   numa lane cuja lane de origem esteja inativa; aqui a onda está inteira (CTA de
 *   256 threads, chamada fora de desvio), então ele nunca aparece e vai como
 *   __builtin_nondeterministic_value: sem isso o compilador copiava v para o
 *   destino antes de cada v_permlanex16 (18 v_mov por par de etapas no L4).
 */
__device__ __forceinline__ uint32_t outra_metade(uint32_t v) {
    return __builtin_amdgcn_permlanex16(__builtin_nondeterministic_value(v), v, 0x76543210u, 0xfedcba98u, false,
        false);
}

/**
 * Bytes altos FP16 do grupo K32 de uma meia onda, por matriz, com os códigos E8M0.
 * @tparam MATRIZES matrizes desquantizadas juntas: 2 na porta (0 porta, 1 expansão), 1 na redução
 * @llmdoc pares[m][d] e impares[m][d] são as duas palavras de bytes_altos_palavra da palavra d dos 16 B
 *   do canal lane%16 na matriz m. Na porta larga e na redução larga a meia onda baixa guarda o grupo par
 *   do par de etapas e a alta o ímpar (o grupo que cada uma pediu); a cópia da outra meia onda vem por
 *   outra_metade_bytes. Registradores vivos da etapa par até a etapa ímpar do mesmo par.
 */
template <uint32_t MATRIZES>
struct BytesGrupo {
    uint32_t pares[MATRIZES][4];
    uint32_t impares[MATRIZES][4];
    uint32_t codigos[MATRIZES];
};
/** Bytes altos da porta larga: porta e expansão. */
using BytesGrupoPorta = BytesGrupo<2>;

/**
 * Bytes altos do grupo ímpar da porta larga com as duas escalas/códigos empacotadas num único VGPR (17 VGPRs vs 18).
 * @llmdoc Com `TROCA_LDS`, `bits_escala` ocupa apenas os bits `23..30`, logo `(cod0 >> 16) | (cod1 & 0xFFFF0000u)`
 *   preserva ambos os expoentes FP32 sem perda; sem `TROCA_LDS`, empacota os dois códigos de 8 bits em 16+16 bits.
 */
struct BytesGrupoImparPorta {
    uint32_t pares[2][4];
    uint32_t impares[2][4];
    uint32_t codigos_par;
};

/**
 * Seletores de v_perm_b32 de uma lane: bytes 0 e 2 ou 1 e 3, da palavra própria ou da outra.
 * @llmdoc bytes02/bytes13 = 0x020C000C/0x030C010C (bytes de S1 nas posições 1 e 3 da saída, zero nas
 *   0 e 2) na meia onda baixa; a alta soma 0x04000400 e passa a ler os mesmos bytes de S0. Com S0 =
 *   palavra de uma meia onda e S1 = da outra, cada meia onda lê o grupo da etapa sem v_cndmask.
 */
struct SeletoresMeiaOnda {
    uint32_t bytes02;
    uint32_t bytes13;
};

/**
 * Seletores de v_perm_b32 de uma lane (meia onda baixa lê S1, alta lê S0).
 * @param lane índice da lane na onda, de 0 a 31
 * @return bytes02 e bytes13 da meia onda da lane
 * @llmdoc Depende só da lane (dois VGPR). Os seletores literais de pares_fp16_palavra são os da meia onda
 *   baixa: 0x020C000C (p[0], p[1]) e 0x030C010C (p[2], p[3]). Tanto a porta larga (indice_thread_porta) quanto
 *   a redução larga (computar_etapa_par_reducao) passam a lane explicitamente.
 */
__device__ __forceinline__ SeletoresMeiaOnda seletores_meia_onda(uint32_t lane) {
    const uint32_t outra = (lane / 16) * 0x04000400u;
    return {0x020C000Cu + outra, 0x030C010Cu + outra};
}

/**
 * Bytes altos do grupo que a própria meia onda pediu, por matriz.
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param brutos 16 B de peso de cada matriz, já esperados (grupo par nas lanes 0..15, ímpar nas 16..31)
 * @param codigos código E8M0 de cada matriz, no mesmo grupo
 * @return pares/impares das 4 palavras de cada matriz e os códigos E8M0 da lane
 * @llmdoc 6 VALU por palavra (bytes_altos_palavra), 24 por matriz e par de etapas: cada grupo é
 *   desquantizado uma vez, pela meia onda que o carregou, e não nas duas etapas por todas as lanes.
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ BytesGrupo<MATRIZES> bytes_grupo(const uint4 (&brutos)[MATRIZES],
    const uint32_t (&codigos)[MATRIZES]) {
    const uint32_t magnitude = mascara_magnitude();
    BytesGrupo<MATRIZES> bytes;
    #pragma unroll
    for(uint32_t matriz = 0; matriz < MATRIZES; ++matriz) {
        const uint32_t palavras[4] = {brutos[matriz].x, brutos[matriz].y, brutos[matriz].z, brutos[matriz].w};
        #pragma unroll
        for(uint32_t d = 0; d < 4; ++d)
            bytes_altos_palavra(palavras[d], magnitude, bytes.pares[matriz][d], bytes.impares[matriz][d]);
        bytes.codigos[matriz] = codigos[matriz];
    }
    return bytes;
}

/**
 * Bytes altos e códigos da lane de mesmo índice na outra meia onda.
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param bytes bytes altos do grupo da própria meia onda (bytes_grupo)
 * @return as 9*MATRIZES palavras da lane l ^ 16 (mesmo canal, outro grupo do par)
 * @llmdoc 9 v_permlanex16 por matriz (outra_metade), só movem bits.
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ BytesGrupo<MATRIZES> outra_metade_bytes(const BytesGrupo<MATRIZES>& bytes) {
    BytesGrupo<MATRIZES> outra;
    #pragma unroll
    for(uint32_t matriz = 0; matriz < MATRIZES; ++matriz) {
        #pragma unroll
        for(uint32_t d = 0; d < 4; ++d) {
            outra.pares[matriz][d] = outra_metade(bytes.pares[matriz][d]);
            outra.impares[matriz][d] = outra_metade(bytes.impares[matriz][d]);
        }
        outra.codigos[matriz] = outra_metade(bytes.codigos[matriz]);
    }
    return outra;
}

/**
 * Padrão de ds_swizzle_b32 no modo máscara: cada lane i lê a lane ((i & e) | ou) ^ xou.
 * @param e máscara E de 5 bits
 * @param ou máscara OU de 5 bits
 * @param xou máscara OU exclusivo de 5 bits
 * @return offset de 16 bits com o bit 15 zerado (modo máscara)
 * @throws Não lança.
 * @llmdoc offset[4:0] = e, offset[9:5] = ou, offset[14:10] = xou, sobre grupos de 32 lanes (a onda wave32 inteira).
 */
constexpr int padrao_swizzle(uint32_t e, uint32_t ou, uint32_t xou) {
    return int((xou & 31u) << 10 | (ou & 31u) << 5 | (e & 31u));
}
/** ds_swizzle_b32 da lane de mesmo índice na outra meia onda: j = i ^ 16 (offset 0x401F). */
constexpr int SWIZZLE_OUTRA_METADE = padrao_swizzle(31u, 0u, 16u);
/** ds_swizzle_b32 da lane de mesmo canal na meia onda baixa (grupo par do par de etapas): j = i & 15 (0x000F). */
constexpr int SWIZZLE_METADE_BAIXA = padrao_swizzle(15u, 0u, 0u);
/** ds_swizzle_b32 da lane de mesmo canal na meia onda alta (grupo ímpar do par de etapas): j = (i & 15) | 16 (0x020F). */
constexpr int SWIZZLE_METADE_ALTA = padrao_swizzle(15u, 16u, 0u);
static_assert(SWIZZLE_OUTRA_METADE == 0x401F && SWIZZLE_METADE_BAIXA == 0x000F && SWIZZLE_METADE_ALTA == 0x020F,
    "ds_swizzle_b32 patterns in mask mode");

/**
 * Palavra de outra lane da onda pelo cruzamento da LDS.
 * @tparam PADRAO offset do ds_swizzle_b32 no modo máscara (padrao_swizzle)
 * @param v palavra da lane
 * @return palavra da lane escolhida pelo padrão
 * @throws Não lança.
 * @llmdoc ds_swizzle_b32: roda no cruzamento da LDS, sem acessar a memória da LDS e sem instrução VALU; a espera
 *   é um lgkmcnt que o compilador põe no primeiro uso. Só move bits. Lane de origem inativa devolveria zero: a
 *   onda está inteira em todos os pontos de chamada (os mesmos em que outra_metade depende disso).
 */
template <int PADRAO>
__device__ __forceinline__ uint32_t palavra_swizzle(uint32_t v) {
    return uint32_t(__builtin_amdgcn_ds_swizzle(int(v), PADRAO));
}

/**
 * Bits F32 da escala E8M0 de um código, os mesmos de escala_grupo.
 * @param codigo código E8M0 do grupo
 * @return bits de 2^(codigo − 127 + 14), (codigo + 14) << 23
 * @throws Não lança.
 * @llmdoc Inteiro, para atravessar o ds_swizzle sem conversão; __uint_as_float devolve o mesmo float de
 *   f3moe::escala_grupo(codigo). Um v_lshl_add_u32.
 */
__device__ __forceinline__ uint32_t bits_escala(uint32_t codigo) {
    return __float_as_uint(f3moe::escala_grupo(codigo));
}

/**
 * Palavras de bytes altos (sem os códigos) de outra lane pelo cruzamento da LDS.
 * @tparam PADRAO offset do ds_swizzle_b32 (padrao_swizzle)
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param bytes bytes altos da própria lane (bytes_grupo)
 * @param destino recebe pares e impares da lane escolhida; os códigos do destino não são tocados
 * @return void
 * @throws Não lança.
 * @llmdoc 8*MATRIZES ds_swizzle_b32 (palavra_swizzle), nenhum VALU.
 */
template <int PADRAO, uint32_t MATRIZES>
__device__ __forceinline__ void mover_bytes_swizzle(const BytesGrupo<MATRIZES>& bytes, BytesGrupo<MATRIZES>& destino) {
    #pragma unroll
    for(uint32_t matriz = 0; matriz < MATRIZES; ++matriz) {
        #pragma unroll
        for(uint32_t d = 0; d < 4; ++d) {
            destino.pares[matriz][d] = palavra_swizzle<PADRAO>(bytes.pares[matriz][d]);
            destino.impares[matriz][d] = palavra_swizzle<PADRAO>(bytes.impares[matriz][d]);
        }
    }
}

/**
 * Troca entre as meias ondas pelo cruzamento da LDS, com as escalas das duas etapas do par.
 * @tparam MATRIZES matrizes do par (2 na porta)
 * @param proprios entra com os bytes altos e códigos da própria lane (bytes_grupo); sai com os mesmos bytes e,
 *   em codigos[m], os bits da escala do grupo par (etapa par) da matriz m no canal da lane
 * @param outros recebe os bytes altos da lane l ^ 16 e, em codigos[m], os bits da escala do grupo ímpar (etapa
 *   ímpar)
 * @return void
 * @throws Não lança.
 * @llmdoc Substitui outra_metade_bytes quando TROCA_LDS é verdadeiro: 8*MATRIZES ds_swizzle j = i ^ 16 para os bytes
 *   (os mesmos valores dos v_permlanex16, sem o v_mov do valor antigo) e, por matriz, um v_lshl_add (bits_escala
 *   do código próprio) e dois ds_swizzle que difundem esses bits da lane do grupo par (j = i & 15) e da lane do
 *   grupo ímpar (j = (i & 15) | 16). A lane do grupo de cada etapa é a que o pediu, então a escala da etapa é
 *   escala_grupo(codigo_etapa(...)) bit a bit, sem v_cndmask nem v_lshl_add por etapa (escala_etapa_swizzle).
 *   Os campos codigos passam a guardar bits de escala, lidos só por escala_etapa_swizzle.
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ void trocar_meias_ondas_swizzle(BytesGrupo<MATRIZES>& proprios, BytesGrupo<MATRIZES>& outros) {
    mover_bytes_swizzle<SWIZZLE_OUTRA_METADE>(proprios, outros);
    #pragma unroll
    for(uint32_t matriz = 0; matriz < MATRIZES; ++matriz) {
        const uint32_t escala = bits_escala(proprios.codigos[matriz]);
        proprios.codigos[matriz] = palavra_swizzle<SWIZZLE_METADE_BAIXA>(escala);
        outros.codigos[matriz] = palavra_swizzle<SWIZZLE_METADE_ALTA>(escala);
    }
}

/**
 * Escala de uma matriz na etapa, já difundida por trocar_meias_ondas_swizzle.
 * @tparam MATRIZES matrizes do par
 * @param proprios codigos[m] com os bits da escala da etapa par
 * @param outros codigos[m] com os bits da escala da etapa ímpar
 * @param matriz matriz (na porta 0 porta, 1 expansão)
 * @param impar 0 para a etapa par, 1 para a ímpar (constante em cada chamada)
 * @return a escala F32 da etapa, igual a escala_grupo(codigo_etapa(...))
 * @throws Não lança.
 * @llmdoc Sem instrução: a escolha por impar é resolvida em compilação e os bits já são os da escala.
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ float escala_etapa_swizzle(const BytesGrupo<MATRIZES>& proprios,
    const BytesGrupo<MATRIZES>& outros, uint32_t matriz, uint32_t impar) {
    return __uint_as_float(impar ? outros.codigos[matriz] : proprios.codigos[matriz]);
}

/**
 * Ponto de ordem sobre quatro palavras.
 * @param palavras palavras a prender
 * @return void
 * @llmdoc asm volatile vazio, sem instrução emitida nem mudança de bits.
 */
__device__ __forceinline__ void fixar_palavras(uint32_t (&palavras)[4]) {
    asm volatile("" : "+v"(palavras[0]), "+v"(palavras[1]), "+v"(palavras[2]), "+v"(palavras[3]));
}

/**
 * Ponto de ordem sobre os códigos E8M0 de um grupo.
 * @param codigos códigos das duas matrizes da porta
 * @return void
 * @llmdoc asm volatile vazio, sem instrução emitida nem mudança de bits (o mesmo asm da porta da r115).
 */
__device__ __forceinline__ void fixar_codigos(uint32_t (&codigos)[2]) {
    asm volatile("" : "+v"(codigos[0]), "+v"(codigos[1]));
}

/**
 * Ponto de ordem sobre o código E8M0 de um grupo.
 * @param codigos código da matriz da redução
 * @return void
 * @llmdoc asm volatile vazio, sem instrução emitida nem mudança de bits.
 */
__device__ __forceinline__ void fixar_codigos(uint32_t (&codigos)[1]) {
    asm volatile("" : "+v"(codigos[0]));
}

/**
 * Ponto de ordem: os bytes altos do par ficam prontos aqui, na etapa par.
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param bytes bytes altos e códigos (próprios ou da outra meia onda)
 * @return void
 * @llmdoc asm volatile vazio sobre as 9*MATRIZES palavras, sem instrução emitida nem mudança de bits.
 *   Obriga bytes_altos_palavra e os v_permlanex16 a saírem na etapa par, logo depois da espera do peso: o
 *   par carregado morre ali e só os bytes próprios e os da outra meia onda atravessam a etapa par; os
 *   v_perm de cada etapa ficam na própria etapa.
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ void fixar_bytes_grupo(BytesGrupo<MATRIZES>& bytes) {
    #pragma unroll
    for(uint32_t matriz = 0; matriz < MATRIZES; ++matriz) {
        fixar_palavras(bytes.pares[matriz]);
        fixar_palavras(bytes.impares[matriz]);
    }
    fixar_codigos(bytes.codigos);
}

/**
 * Pares FP16 de uma matriz numa etapa, pelos bytes das duas meias ondas.
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param s0 bytes lidos pela meia onda alta (S0 do v_perm_b32)
 * @param s1 bytes lidos pela meia onda baixa (S1 do v_perm_b32)
 * @param matriz matriz desquantizada (na porta 0 porta, 1 expansão; na redução 0)
 * @param seletores seletores da lane (seletores_meia_onda)
 * @param p saída: p[4d+I] = par (8d+I, 8d+I+4) do grupo da etapa, o mesmo de desquantizar_grupo_bytes
 * @return void
 * @llmdoc 16 v_perm_b32 com seletor em VGPR. p[4d+0]/p[4d+2] saem de pares (bytes 0,2 / 1,3) e
 *   p[4d+1]/p[4d+3] de impares, como os seletores literais de pares_fp16_palavra. Na etapa par
 *   (s0 = outra meia onda, s1 = própria) a baixa lê o próprio grupo par e a alta o grupo par da baixa;
 *   na ímpar (s0 = própria, s1 = outra) a baixa lê o grupo ímpar da alta e a alta o próprio: todas as
 *   lanes ficam com o grupo da etapa, bit a bit igual à replicação dos 16 B seguida da desquantização.
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ void pares_etapa(const BytesGrupo<MATRIZES>& s0, const BytesGrupo<MATRIZES>& s1,
    uint32_t matriz, SeletoresMeiaOnda seletores, uint32_t (&p)[16]) {
    #pragma unroll
    for(uint32_t d = 0; d < 4; ++d) {
        p[4 * d + 0] = __builtin_amdgcn_perm(s0.pares[matriz][d], s1.pares[matriz][d], seletores.bytes02);
        p[4 * d + 1] = __builtin_amdgcn_perm(s0.impares[matriz][d], s1.impares[matriz][d], seletores.bytes02);
        p[4 * d + 2] = __builtin_amdgcn_perm(s0.pares[matriz][d], s1.pares[matriz][d], seletores.bytes13);
        p[4 * d + 3] = __builtin_amdgcn_perm(s0.impares[matriz][d], s1.impares[matriz][d], seletores.bytes13);
    }
}

/**
 * Código E8M0 de uma matriz na etapa, em todas as lanes.
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param proprios bytes do grupo da própria meia onda
 * @param outros bytes da outra meia onda
 * @param matriz matriz (na porta 0 porta, 1 expansão; na redução 0)
 * @param impar 0 para a etapa par, 1 para a ímpar
 * @param lane índice da lane na onda, de 0 a 31
 * @return código do grupo da etapa para o canal lane%16
 * @llmdoc A meia onda que pediu o grupo da etapa usa o próprio código; a outra, o da lane l ^ 16
 *   (v_cndmask), como a replicação dos 16 B fazia. Usada na porta larga quando TROCA_LDS é falso, recebendo a lane
 *   tomada no item (indice_thread_porta).
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ uint32_t codigo_etapa(const BytesGrupo<MATRIZES>& proprios,
    const BytesGrupo<MATRIZES>& outros, uint32_t matriz, uint32_t impar, uint32_t lane) {
    const bool propria = lane / 16 == impar;
    return propria ? proprios.codigos[matriz] : outros.codigos[matriz];
}

/**
 * Bytes altos e códigos do grupo ímpar do par, em todas as lanes.
 * @tparam MATRIZES matrizes do par (2 na porta, 1 na redução)
 * @param proprios bytes do grupo da própria meia onda (grupo par nas lanes 0..15, ímpar nas 16..31)
 * @param outros bytes da outra meia onda (outra_metade_bytes)
 * @return na meia onda baixa os bytes recebidos da alta, na alta os próprios (9*MATRIZES v_cndmask)
 * @llmdoc Só seleciona palavras inteiras: cada lane fica com os bytes do grupo ímpar do seu canal. A porta larga e
 *   a redução larga chamam na etapa par, antes do WMMA: os bytes próprios e os da outra meia onda morrem ali e só
 *   estes 9*MATRIZES atravessam até a etapa ímpar, que forma os pares por pares_dos_bytes (seletor literal).
 */
template <uint32_t MATRIZES>
__device__ __forceinline__ BytesGrupo<MATRIZES> bytes_grupo_impar(const BytesGrupo<MATRIZES>& proprios,
    const BytesGrupo<MATRIZES>& outros) {
    const bool alta = (threadIdx.x % 32) / 16 != 0;
    BytesGrupo<MATRIZES> impar;
    #pragma unroll
    for(uint32_t matriz = 0; matriz < MATRIZES; ++matriz) {
        #pragma unroll
        for(uint32_t d = 0; d < 4; ++d) {
            impar.pares[matriz][d] = alta ? proprios.pares[matriz][d] : outros.pares[matriz][d];
            impar.impares[matriz][d] = alta ? proprios.impares[matriz][d] : outros.impares[matriz][d];
        }
        impar.codigos[matriz] = alta ? proprios.codigos[matriz] : outros.codigos[matriz];
    }
    return impar;
}

/**
 * Lê da LDS um grupo K32 da ativação de um token da porta pequena.
 * @param linha_token LDS da linha do token (memoria + j*(OCULTO/8))
 * @param grupo grupo K32 lido pela lane
 * @param destino os 4 uint4 do grupo em registradores, destino[d] = pedaço d do grupo
 * @return void
 * @llmdoc Os mesmos quatro ds_load_b128 que produto_grupo fazia sobre o ponteiro da LDS, no
 *   leiaute trocado de reunir_ativacao: o pedaço d sai da posição grupo*4 + (d ^ troca), então cada
 *   registrador recebe o mesmo valor da leitura direta. A troca depende só do lado da lane (endereço
 *   por lane, sem VALU por leitura). A soma continua em produto_grupo, sobre os registradores
 *   (mesmas operações, mesma ordem).
 */
__device__ __forceinline__ void ler_token_pequena(const uint4* linha_token, uint32_t grupo, uint4 (&destino)[4]) {
    const uint32_t troca = troca_grupo_pequena(grupo);
    #pragma unroll
    for(uint32_t d = 0; d < 4; ++d) destino[d] = linha_token[grupo * 4 + (d ^ troca)];
}

/**
 * Ponto de ordem: a quantidade de tokens da passada é redefinida em cada grupo da porta pequena.
 * @param quantidade tokens da passada (uniforme, em SGPR)
 * @return void
 * @llmdoc asm volatile vazio sobre um SGPR, sem instrução emitida nem mudança de valor. Sem ele o
 *   compilador tirava as guardas j < n do laço de grupos e juntava vários grupos num bloco só por
 *   quantidade, com todas as ativações e somas parciais vivas ao mesmo tempo (spill de 352 VGPR no
 *   filtro); com a quantidade opaca em cada grupo as guardas ficam no grupo.
 */
__device__ __forceinline__ void fixar_quantidade_pequena(uint32_t& quantidade) {
    asm volatile("" : "+s"(quantidade));
}

/**
 * Porta/expansão dos especialistas com até oito tokens, quatro por passada.
 * @param e ativação
 * @param a CSR
 * @param b bancos
 * @param s intermediário
 * @param f faixa inteira pequena
 * @param bloco_linhas bloco de LINHAS_ITEM_PORTA linhas de saída
 * @param memoria LDS para quatro ativações completas
 * @param onda_cta índice da onda na CTA, em SGPR (indice_thread_porta)
 * @return void
 * @llmdoc Cada cadeia segue os mesmos grupos e somar_grupo<8> do VALU original;
 *   o peso é desquantizado uma vez (desquantizar_grupo_bytes, mesmos pares da
 *   f3moe) para as quatro posições de verify. Cada onda
 *   cobre 16 canais do bloco, quatro por ladrilho. Porta e expansão andam juntas
 *   no laço de grupos (matriz desenrolada): os pesos e códigos dos T grupos das
 *   duas matrizes saem juntos por global_load no topo do ladrilho (uma ida à
 *   memória por ladrilho, contra uma por matriz com o flat_load do índice
 *   dinâmico). Em cada grupo a ativação de um token sai da LDS uma vez para as
 *   duas matrizes: o token 0 antes da desquantização das duas matrizes, e o token
 *   j+1 antes das somas do token j, para a latência da LDS ficar coberta. As
 *   linhas além de n também são lidas (memória da CTA sempre válida, sem gravação
 *   concorrente entre as barreiras da passada) e não são usadas. A ativação fica
 *   na LDS no leiaute trocado (troca_grupo_pequena), gravado por reunir_ativacao e
 *   lido por ler_token_pequena: leituras sem conflito de banco. Cada acumulador
 *   (matriz, token) recebe as mesmas fmaf de produto_grupo na mesma ordem
 *   crescente de grupo: bits iguais. Os índices da thread (onda, lane, lado e os
 *   endereços da reunião) saem de indice_thread_porta no item: são refeitos aqui e
 *   não ficam vivos desde a entrada do kernel através dos laços WMMA da porta larga.
 */
template <bool DELTA_E8M0 = false>
__device__ __forceinline__ void porta_expansao_pequena(Entrada e, Agrupamento a, Bancos b, Saidas s,
    FaixaEspecialista f, uint32_t bloco_linhas, uint4* memoria, uint32_t onda_cta) {
    using namespace f3moe;
    using GeometriaPorta = Geometria<OCULTO, INTERMEDIARIO, 8>;
    static_assert(BYTES_ESCALA % 256 == 0, "BYTES_ESCALA must be a multiple of 256 for Delta-E8M0 slicing");
    const uint32_t thread = indice_thread_porta(onda_cta);
    const uint32_t onda = thread / 32, lane = thread % 32, lado = lane % 8;
    static_assert(uint64_t(f3moe::N_EXPERTS + 1) * uint64_t(BYTES_PESO) <= 0xFFFFFFFFull,
        "expert weight offset fits in 32 bits");
    const uint32_t exp_off_w = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_PESO));
    const uint8_t* const pesos[2] = {b.porta + exp_off_w, b.expansao + exp_off_w};
    const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_ESCALA));
    const uint8_t* const escalas_brutas[2] = {b.escala_porta, b.escala_expansao};
    for(uint32_t j0 = 0; j0 < f.quantidade; j0 += 4) {
        const uint32_t n = min(4u, f.quantidade - j0);
        reunir_ativacao<1>(ativacao_porta(e,s),a,f,j0,n,0,OCULTO,OCULTO / 8,memoria,thread);
        barreira_lds();
        for(uint32_t ladrilho = 0; ladrilho < 4; ++ladrilho) {
            const uint32_t linha = bloco_linhas * LINHAS_ITEM_PORTA + onda * 16 + ladrilho * 4 + lane / 8;
            float acumulados[2][4];
            #pragma unroll
            for(uint32_t matriz = 0; matriz < 2; ++matriz)
                #pragma unroll
                for(uint32_t j = 0; j < 4; ++j) acumulados[matriz][j] = 0.f;
            uint4 valores[2][GeometriaPorta::T];
            uint32_t expoentes[2][GeometriaPorta::T];
            #pragma unroll
            for(uint32_t matriz = 0; matriz < 2; ++matriz) {
                const uint32_t w32_base = (exp_off_s >> 5) + (linha / 4u) * uint32_t(GeometriaPorta::T);
                #pragma unroll
                for(uint32_t q = 0; q < GeometriaPorta::T; ++q) {
                    const uint32_t grupo = lado + 8 * q;
                    valores[matriz][q] = carregar_peso(pesos[matriz] + GeometriaPorta::template desl_peso<true>(linha,grupo));
                    if constexpr (DELTA_E8M0) {
                        expoentes[matriz][q] = mxfp4_delta_e8m0::ler_escala_onda32_delta_e8m0<NUM_SB_MOE_GRANDE>(
                            escalas_brutas[matriz], w32_base + q, lane);
                    } else {
                        expoentes[matriz][q] = carregar_escala_porta_opt<true>(
                            escalas_brutas[matriz] + exp_off_s, GeometriaPorta::template desl_escala<true>(linha,grupo));
                    }
                }
            }
            #pragma unroll
            for(uint32_t q = 0; q < GeometriaPorta::T; ++q) {
                const uint32_t grupo_ativacao = lado + 8 * q;
                uint32_t tokens = n;
                fixar_quantidade_pequena(tokens);
                uint4 atual[4], seguinte[4];
                ler_token_pequena(memoria,grupo_ativacao,atual);
                __builtin_amdgcn_sched_barrier(0);
                uint32_t pares[2][16];
                float escala[2];
                #pragma unroll
                for(uint32_t matriz = 0; matriz < 2; ++matriz) {
                    desquantizar_grupo_bytes(valores[matriz][q],pares[matriz]);
                    escala[matriz] = escala_grupo(expoentes[matriz][q]);
                }
                #pragma unroll
                for(uint32_t j = 0; j < 4; ++j) {
                    if(j + 1 < 4) ler_token_pequena(memoria + (j + 1) * (OCULTO / 8),grupo_ativacao,seguinte);
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(uint32_t matriz = 0; matriz < 2; ++matriz)
                        if(j < tokens) acumulados[matriz][j] = fmaf(produto_grupo(pares[matriz],atual,0.f),
                            escala[matriz],acumulados[matriz][j]);
                    __builtin_amdgcn_sched_barrier(0);
                    if(j + 1 < 4)
                        #pragma unroll
                        for(uint32_t d = 0; d < 4; ++d) atual[d] = seguinte[d];
                }
            }
            #pragma unroll
            for(uint32_t j = 0; j < 4; ++j) {
                if(j < n) {
                    const float porta = somar_grupo<8>(acumulados[0][j]);
                    const float expansao = somar_grupo<8>(acumulados[1][j]);
                    if(lado == 0) reinterpret_cast<_Float16*>(s.intermediario)[
                        size_t(f.primeira + j0 + j) * INTERMEDIARIO + posicao_permutada(linha)] =
                            (_Float16)(porta / (1.f + expf(-porta)) * expansao);
                }
            }
        }
        if(j0 + 4 < f.quantidade) barreira_lds();
        else if constexpr (!propriedades_modelo::MOE_M2_F3) __syncthreads();
    }
}

/**
 * Porta/expansão dos especialistas pequenos com cinco a oito tokens numa passada só, por metades de K.
 * @param e entrada do MoE (a reunião lê a cópia FP16 por ativacao_porta)
 * @param a CSR
 * @param b bancos
 * @param s intermediário e a cópia FP16 no fim das parcelas
 * @param f faixa inteira pequena, com mais de TOKENS_PASSADA_PEQUENA/2 tokens
 * @param bloco_linhas bloco de LINHAS_ITEM_PORTA linhas de saída
 * @param memoria LDS para oito ativações de meia linha (os mesmos 20480 B da porta pequena)
 * @param onda_cta índice da onda na CTA, em SGPR (indice_thread_porta)
 * @return void
 * @throws Não lança; exige faixa pequena admitida pela CSR (quantidade de 5 a 8).
 * @llmdoc Só para quantidade > 4. A porta_expansao_pequena faz duas
 *   passadas de quatro tokens, e cada passada pede e desquantiza de novo os pesos dos quatro ladrilhos do item
 *   (o especialista pequeno tem uma faixa só, então o peso não tem outro leitor). Aqui cada ladrilho anda nas duas
 *   metades de K (grupos 0..39 e 40..79): em cada metade a CTA reúne as oito linhas de token dessa metade na LDS
 *   (8 × 1280 colunas, passo OCULTO/16 uint4, o mesmo leiaute trocado por grupo contado a partir do início da
 *   metade), pede os 5 grupos da metade das duas matrizes e desquantiza cada grupo uma vez para os oito tokens.
 *   Peso pedido e desquantizado uma vez por item em vez de duas, e metade dos uint4 de peso vivos por vez.
 *   Bits iguais por construção: a lane tem os grupos lado + 8q, q = 0..9, e cada acumulador (matriz, token) recebe
 *   as mesmas fmaf(produto_grupo(pares, ativação, 0), escala, acumulado) da porta_expansao_pequena, na mesma ordem
 *   crescente de q (0..4 na primeira metade, 5..9 na segunda), com os mesmos pares FP16 (desquantizar_grupo_bytes),
 *   a mesma escala, a mesma ativação convertida e o mesmo epílogo (somar_grupo<8>, SiLU e FP16) na mesma linha do
 *   intermediário. Linhas de token além de quantidade recebem zero e não são somadas. Barreira antes de cada
 *   reunião (salvo a primeira do item, coberta pela barreira de fim do item anterior) e no fim do item.
 *   A reunião lê de ativacao_porta(e,s), como a porta_expansao_pequena: a cópia FP16 tem o mesmo índice de elemento
 *   da entrada, então o deslocamento da metade de K (inicio_k) vale para as duas origens.
 */
template <bool DELTA_E8M0 = false>
__device__ __forceinline__ void porta_expansao_pequena_passada_unica(Entrada e, Agrupamento a, Bancos b, Saidas s,
    FaixaEspecialista f, uint32_t bloco_linhas, uint4* memoria, uint32_t onda_cta) {
    using namespace f3moe;
    using GeometriaPorta = Geometria<OCULTO, INTERMEDIARIO, 8>;
    constexpr uint32_t GRUPOS_METADE = GeometriaPorta::T / 2;
    constexpr uint32_t COLUNAS_METADE = OCULTO / 2;
    constexpr uint32_t PASSO_METADE = COLUNAS_METADE / 8;
    constexpr uint32_t LOTE_METADE = TOKENS_PASSADA_PEQUENA * PASSO_METADE / TAMANHO_BLOCO_PORTA;
    static_assert(GeometriaPorta::L == 8 && GeometriaPorta::T % 2 == 0 &&
                  GeometriaPorta::G / 2 == GeometriaPorta::L * GRUPOS_METADE,
        "each half of K has the side + 8q groups of five q values");
    static_assert(TOKENS_PASSADA_PEQUENA * PASSO_METADE == 4 * (OCULTO / 8),
        "eight token half-rows occupy the small gate LDS");
    static_assert(LOTE_METADE * TAMANHO_BLOCO_PORTA == TOKENS_PASSADA_PEQUENA * PASSO_METADE,
        "the gather of one half goes out in a single wave of LOTE_METADE uint4 per thread");
    const uint32_t thread = indice_thread_porta(onda_cta);
    const uint32_t onda = thread / 32, lane = thread % 32, lado = lane % 8;
    static_assert(uint64_t(f3moe::N_EXPERTS + 1) * uint64_t(BYTES_PESO) <= 0xFFFFFFFFull,
        "expert weight offset fits in 32 bits");
    const uint32_t exp_off_w = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_PESO));
    const uint8_t* const pesos[2] = {b.porta + exp_off_w, b.expansao + exp_off_w};
    const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_ESCALA));
    const uint8_t* const escalas_brutas[2] = {b.escala_porta, b.escala_expansao};
    // A3.4.2: agrupa pares de ladrilhos por metade de K, reduzindo reunir_ativacao de 8 para 4 chamadas (δ = 0)
    // sem estourar o degrau de 192 VGPR (acumulados[2][2][8] = 32 floats).
    for(uint32_t par_ladrilho = 0; par_ladrilho < 4; par_ladrilho += 2) {
        float acumulados[2][2][TOKENS_PASSADA_PEQUENA];
        #pragma unroll
        for(uint32_t dl = 0; dl < 2; ++dl)
            #pragma unroll
            for(uint32_t matriz = 0; matriz < 2; ++matriz)
                #pragma unroll
                for(uint32_t j = 0; j < TOKENS_PASSADA_PEQUENA; ++j) acumulados[dl][matriz][j] = 0.f;
        for(uint32_t metade = 0; metade < 2; ++metade) {
            if(par_ladrilho != 0 || metade != 0) barreira_lds();
            reunir_ativacao<LOTE_METADE>(ativacao_porta(e,s),a,f,0,TOKENS_PASSADA_PEQUENA,metade * COLUNAS_METADE,
                COLUNAS_METADE,PASSO_METADE,memoria,thread);
            barreira_lds();
            for(uint32_t dl = 0; dl < 2; ++dl) {
                const uint32_t linha = bloco_linhas * LINHAS_ITEM_PORTA + onda * 16 + (par_ladrilho + dl) * 4 + lane / 8;
                uint4 valores[2][GRUPOS_METADE];
                uint32_t expoentes[2][GRUPOS_METADE];
                #pragma unroll
                for(uint32_t matriz = 0; matriz < 2; ++matriz) {
                    const uint32_t w32_base = (exp_off_s >> 5) + (linha / 4u) * uint32_t(GeometriaPorta::T) +
                                              metade * GRUPOS_METADE;
                    #pragma unroll
                    for(uint32_t q = 0; q < GRUPOS_METADE; ++q) {
                        const uint32_t grupo = lado + 8 * (metade * GRUPOS_METADE + q);
                        valores[matriz][q] = carregar_peso(pesos[matriz] + GeometriaPorta::template desl_peso<true>(linha,grupo));
                        if constexpr (DELTA_E8M0) {
                            expoentes[matriz][q] = mxfp4_delta_e8m0::ler_escala_onda32_delta_e8m0<NUM_SB_MOE_GRANDE>(
                                escalas_brutas[matriz], w32_base + q, lane);
                        } else {
                            expoentes[matriz][q] = carregar_escala_porta_opt<true>(
                                escalas_brutas[matriz] + exp_off_s, GeometriaPorta::template desl_escala<true>(linha,grupo));
                        }
                    }
                }
                #pragma unroll
                for(uint32_t q = 0; q < GRUPOS_METADE; ++q) {
                    const uint32_t grupo_ativacao = lado + 8 * q;
                    uint32_t tokens = f.quantidade;
                    fixar_quantidade_pequena(tokens);
                    uint4 atual[4], seguinte[4];
                    ler_token_pequena(memoria,grupo_ativacao,atual);
                    __builtin_amdgcn_sched_barrier(0);
                    uint32_t pares[2][16];
                    float escala[2];
                    #pragma unroll
                    for(uint32_t matriz = 0; matriz < 2; ++matriz) {
                        desquantizar_grupo_bytes(valores[matriz][q],pares[matriz]);
                        escala[matriz] = escala_grupo(expoentes[matriz][q]);
                    }
                    #pragma unroll
                    for(uint32_t j = 0; j < TOKENS_PASSADA_PEQUENA; ++j) {
                        if(j + 1 < TOKENS_PASSADA_PEQUENA)
                            ler_token_pequena(memoria + (j + 1) * PASSO_METADE,grupo_ativacao,seguinte);
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for(uint32_t matriz = 0; matriz < 2; ++matriz)
                            if(j < tokens) acumulados[dl][matriz][j] = fmaf(produto_grupo(pares[matriz],atual,0.f),
                                escala[matriz],acumulados[dl][matriz][j]);
                        __builtin_amdgcn_sched_barrier(0);
                        if(j + 1 < TOKENS_PASSADA_PEQUENA)
                            #pragma unroll
                            for(uint32_t d = 0; d < 4; ++d) atual[d] = seguinte[d];
                    }
                }
            }
        }
        #pragma unroll
        for(uint32_t dl = 0; dl < 2; ++dl) {
            const uint32_t linha = bloco_linhas * LINHAS_ITEM_PORTA + onda * 16 + (par_ladrilho + dl) * 4 + lane / 8;
            #pragma unroll
            for(uint32_t j = 0; j < TOKENS_PASSADA_PEQUENA; ++j) {
                if(j < f.quantidade) {
                    const float porta = somar_grupo<8>(acumulados[dl][0][j]);
                    const float expansao = somar_grupo<8>(acumulados[dl][1][j]);
                    if(lado == 0) reinterpret_cast<_Float16*>(s.intermediario)[
                        size_t(f.primeira + j) * INTERMEDIARIO + posicao_permutada(linha)] =
                            (_Float16)(porta / (1.f + expf(-porta)) * expansao);
                }
            }
        }
    }
    if constexpr (!propriedades_modelo::MOE_M2_F3) __syncthreads();
}

/**
 * Pares FP16 e WMMA da etapa par da porta larga, colapsando proprios+outros em impar antes do WMMA (36 -> 18 VGPRs).
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam PESOS_PAR verdadeiro na produção (PESOS_ETAPA_PAR_PORTA): zero embutido no primeiro WMMA de cada cadeia
 * @tparam TROCA_LDS verdadeiro na produção (TROCA_LDS_PORTA): troca entre meias ondas por ds_swizzle_b32
 * @param proprios bytes altos e códigos da própria meia onda
 * @param outros bytes altos e códigos da outra meia onda
 * @param impar saída: bytes altos e códigos/escalas do grupo ímpar para a etapa ímpar
 * @param leitura buffer da etapa par na LDS, já cercado por barreira
 * @param acumulados_porta acumuladores da porta por ladrilho
 * @param acumulados_expansao acumuladores da expansão por ladrilho
 * @param lane índice da lane na onda, tomado no item (indice_thread_porta)
 * @return void
 * @throws Não lança.
 * @llmdoc Calcula os pares FP16 do grupo par (s0 = outros, s1 = proprios via pares_etapa) e colapsa proprios/outros
 *   no grupo ímpar (bytes_grupo_impar + fixar_bytes_grupo(impar)) antes do laço WMMA, cortando de 36 para 18 os
 *   registradores vivos através do WMMA da etapa par e até somar_etapa_impar_porta, preservando bits idênticos (δ = 0).
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false>
__device__ __forceinline__ void somar_etapa_par_porta(const BytesGrupoPorta& proprios, const BytesGrupoPorta& outros,
    BytesGrupoImparPorta& impar, const uint4* leitura, f3moe::real8 (&acumulados_porta)[LADRILHOS],
    f3moe::real8 (&acumulados_expansao)[LADRILHOS], uint32_t lane) {
    using namespace f3moe;
    const SeletoresMeiaOnda seletores = seletores_meia_onda(lane);
    uint32_t pares_porta[16], pares_expansao[16];
    pares_etapa(outros, proprios, 0u, seletores, pares_porta);
    pares_etapa(outros, proprios, 1u, seletores, pares_expansao);
    const float escala_porta = TROCA_LDS ? escala_etapa_swizzle(proprios, outros, 0u, 0u)
                                         : escala_grupo(codigo_etapa(proprios, outros, 0u, 0u, lane));
    const float escala_expansao = TROCA_LDS ? escala_etapa_swizzle(proprios, outros, 1u, 0u)
                                            : escala_grupo(codigo_etapa(proprios, outros, 1u, 0u, lane));
    const BytesGrupoPorta col = bytes_grupo_impar(proprios, outros);
    #pragma unroll
    for(uint32_t m = 0; m < 2; ++m) {
        #pragma unroll
        for(uint32_t d = 0; d < 4; ++d) {
            impar.pares[m][d] = col.pares[m][d];
            impar.impares[m][d] = col.impares[m][d];
        }
        fixar_palavras(impar.pares[m]);
        fixar_palavras(impar.impares[m]);
    }
    if constexpr (TROCA_LDS) {
        impar.codigos_par = (outros.codigos[0] >> 16) | (outros.codigos[1] & 0xFFFF0000u);
    } else {
        impar.codigos_par = (col.codigos[0] & 0xFFFFu) | (col.codigos[1] << 16);
    }
    asm volatile("" : "+v"(impar.codigos_par));
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        grupo_wmma_porta_expansao<PESOS_PAR>(pares_porta, pares_expansao, leitura + (lane&15)*PASSO_LDS_ETAPA + j*16*PASSO_LDS_ETAPA,
            escala_porta, escala_expansao, acumulados_porta[j], acumulados_expansao[j]);
        fixar_acumulador(acumulados_porta[j]);
        fixar_acumulador(acumulados_expansao[j]);
    }
}

/**
 * Pares FP16 (seletores literais) e WMMA da etapa ímpar da porta larga a partir dos bytes ímpares já colapsados.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam PESOS_PAR verdadeiro na produção (PESOS_ETAPA_PAR_PORTA): zero embutido no primeiro WMMA de cada cadeia
 * @tparam TROCA_LDS verdadeiro na produção (TROCA_LDS_PORTA): codigos_par já guarda os dois expoentes FP32 empacotados
 * @param impar bytes altos e escalas empacotadas do grupo ímpar preparados na etapa par (17 VGPRs)
 * @param leitura buffer da etapa ímpar na LDS, já cercado por barreira
 * @param acumulados_porta acumuladores da porta por ladrilho
 * @param acumulados_expansao acumuladores da expansão por ladrilho
 * @param lane índice da lane na onda, tomado no item (indice_thread_porta)
 * @return void
 * @throws Não lança.
 * @llmdoc Usa pares_dos_bytes (seletores literais de v_perm_b32, sem seletores_meia_onda em VGPR); mesmos bits e
 *   ordem FP32 da etapa ímpar original (δ = 0).
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false>
__device__ __forceinline__ void somar_etapa_impar_porta(const BytesGrupoImparPorta& impar, const uint4* leitura,
    f3moe::real8 (&acumulados_porta)[LADRILHOS], f3moe::real8 (&acumulados_expansao)[LADRILHOS], uint32_t lane) {
    using namespace f3moe;
    uint32_t pares_porta[16], pares_expansao[16];
    #pragma unroll
    for(uint32_t d = 0; d < 4; ++d) {
        pares_dos_bytes(impar.pares[0][d], impar.impares[0][d], pares_porta + 4 * d);
        pares_dos_bytes(impar.pares[1][d], impar.impares[1][d], pares_expansao + 4 * d);
    }
    const float escala_porta = TROCA_LDS ? __uint_as_float((impar.codigos_par & 0xFFFFu) << 16)
                                         : escala_grupo(impar.codigos_par & 0xFFFFu);
    const float escala_expansao = TROCA_LDS ? __uint_as_float(impar.codigos_par & 0xFFFF0000u)
                                            : escala_grupo(impar.codigos_par >> 16);
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        grupo_wmma_porta_expansao<PESOS_PAR>(pares_porta, pares_expansao, leitura + (lane&15)*PASSO_LDS_ETAPA + j*16*PASSO_LDS_ETAPA,
            escala_porta, escala_expansao, acumulados_porta[j], acumulados_expansao[j]);
        fixar_acumulador(acumulados_porta[j]);
        fixar_acumulador(acumulados_expansao[j]);
    }
}

/**
 * Etapa par (primeira do par) da porta larga: sem barreira; com PESOS_PAR, pede os pesos do par seguinte.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam PESOS_PAR verdadeiro na produção (PESOS_ETAPA_PAR_PORTA): os pesos do par seguinte saem aqui
 * @tparam TROCA_LDS verdadeiro na produção (TROCA_LDS_PORTA): troca entre meias ondas por ds_swizzle_b32
 * @tparam ULTIMA verdadeiro no último par (não emite cargas futuras de peso/escala)
 * @param pesos bancos MXFP4 do especialista (porta, expansão)
 * @param escalas códigos E8M0 do especialista (porta, expansão)
 * @param linha canal da lane
 * @param par_pesos par cujos pesos são pedidos com PESOS_PAR
 * @param seguintes recebe, com PESOS_PAR e !ULTIMA, os pesos pedidos
 * @param atuais pesos do par, esperados aqui
 * @param impar recebe os bytes altos e códigos/escalas do grupo ímpar colapsados para a etapa ímpar
 * @param leitura buffer da etapa par do par, gravado e cercado na etapa ímpar anterior
 * @param acumulados_porta acumuladores da porta por ladrilho
 * @param acumulados_expansao acumuladores da expansão por ladrilho
 * @param lane índice da lane na onda, tomado no item (indice_thread_porta)
 * @return void
 * @throws Não lança.
 * @llmdoc Colapsa proprios+outros em impar (18 VGPRs) antes do WMMA via somar_etapa_par_porta; mesmos bits e ordem FP32.
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false, bool ULTIMA = false, typename EscalaT>
__device__ __forceinline__ void etapa_porta_par(const uint8_t* const (&pesos)[2],
    const EscalaT (&escalas)[2], uint32_t linha, uint32_t par_pesos, PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& seguintes,
    PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& atuais, BytesGrupoImparPorta& impar, const uint4* leitura, f3moe::real8 (&acumulados_porta)[LADRILHOS],
    f3moe::real8 (&acumulados_expansao)[LADRILHOS], uint32_t lane) {
    if constexpr (PESOS_PAR && !ULTIMA) {
        seguintes = pedir_pesos_porta(pesos,escalas,linha,2 * par_pesos + lane / 16);
        __builtin_amdgcn_sched_barrier(0);
    }
    const uint32_t par_atual = ULTIMA ? (PARES_PORTA - 1u) : (par_pesos - 1u);
    resolver_pesos_porta(atuais, escalas, linha, 2 * par_atual + lane / 16);
    fixar_peso(atuais.brutos[0],atuais.codigos[0]);
    fixar_peso(atuais.brutos[1],atuais.codigos[1]);
    BytesGrupoPorta proprios = bytes_grupo(atuais.brutos,atuais.codigos);
    BytesGrupoPorta outros;
    if constexpr (TROCA_LDS) trocar_meias_ondas_swizzle(proprios,outros);
    else outros = outra_metade_bytes(proprios);
    somar_etapa_par_porta<LADRILHOS,PESOS_PAR,TROCA_LDS>(proprios,outros,impar,leitura,acumulados_porta,
        acumulados_expansao,lane);
}

/**
 * Pesos do par seguinte e WMMA da etapa ímpar da porta larga, sem gravação nem barreira.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam PESOS_PAR verdadeiro na produção (PESOS_ETAPA_PAR_PORTA): os pesos já saíram na etapa par
 * @tparam TROCA_LDS verdadeiro na produção (TROCA_LDS_PORTA): escala já difundida em impar.codigos
 * @tparam ULTIMA verdadeiro no último par (não pede pesos futuros)
 * @param pesos bancos MXFP4 do especialista (porta, expansão)
 * @param escalas códigos E8M0 do especialista (porta, expansão)
 * @param linha canal da lane
 * @param par_pesos par cujos pesos são pedidos quando !PESOS_PAR && !ULTIMA
 * @param leitura buffer da etapa ímpar do par corrente
 * @param impar bytes altos e códigos/escalas do grupo ímpar preparados na etapa par
 * @param seguintes recebe os pesos pedidos
 * @param acumulados_porta acumuladores da porta por ladrilho
 * @param acumulados_expansao acumuladores da expansão por ladrilho
 * @param lane índice da lane na onda, tomado no item (indice_thread_porta)
 * @return void
 * @throws Não lança.
 * @llmdoc Consome impar via somar_etapa_impar_porta com seletores literais (pares_dos_bytes).
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false, bool ULTIMA = false, typename EscalaT>
__device__ __forceinline__ void somar_impar_pedindo_pesos(const uint8_t* const (&pesos)[2],
    const EscalaT (&escalas)[2], uint32_t linha, uint32_t par_pesos, const uint4* leitura,
    const BytesGrupoImparPorta& impar, PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& seguintes,
    f3moe::real8 (&acumulados_porta)[LADRILHOS], f3moe::real8 (&acumulados_expansao)[LADRILHOS], uint32_t lane) {
    if constexpr (!PESOS_PAR && !ULTIMA) seguintes = pedir_pesos_porta(pesos,escalas,linha,2 * par_pesos + lane / 16);
    __builtin_amdgcn_sched_barrier(0);
    somar_etapa_impar_porta<LADRILHOS,PESOS_PAR,TROCA_LDS>(impar,leitura,acumulados_porta,acumulados_expansao,lane);
    __builtin_amdgcn_sched_barrier(0);
}

/**
 * Etapa ímpar (segunda do par) da porta larga: pede o par seguinte inteiro fora da última iteração.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, de 1 a 4
 * @tparam PESOS_PAR verdadeiro na produção (PESOS_ETAPA_PAR_PORTA)
 * @tparam TROCA_LDS verdadeiro na produção (TROCA_LDS_PORTA)
 * @tparam ULTIMA verdadeiro no último par (omite reunião e gravação na LDS)
 * @param x origem da ativação (ativacao_porta: cópia FP16 permutada)
 * @param reuniao endereços fixos da reunião do item (preparar_reuniao_porta)
 * @param pesos bancos MXFP4 do especialista (porta, expansão)
 * @param escalas códigos E8M0 do especialista (porta, expansão)
 * @param linha canal da lane
 * @param par par desta etapa
 * @param leitura buffer da etapa ímpar do par
 * @param escrita primeiro buffer do outro par, recebe a ativação do par seguinte
 * @param impar bytes altos e códigos/escalas do grupo ímpar preparados na etapa par
 * @param seguintes recebe os pesos pedidos do par seguinte
 * @param acumulados_porta acumuladores da porta por ladrilho
 * @param acumulados_expansao acumuladores da expansão por ladrilho
 * @param thread threadIdx.x tomado no item (indice_thread_porta)
 * @return void
 * @throws Não lança.
 * @llmdoc Com ULTIMA=true omite cargas de ativação e gravação na LDS sem consumidor; preserva barreira conforme MOE_M2_F3.
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false, bool ULTIMA = false, typename EscalaT>
__device__ __forceinline__ void etapa_porta_impar(const uint16_t* x, const ReuniaoEtapa<lote_porta<LADRILHOS>()>& reuniao,
    const uint8_t* const (&pesos)[2], const EscalaT (&escalas)[2], uint32_t linha, uint32_t par,
    const uint4* leitura, uint4* escrita, const BytesGrupoImparPorta& impar,
    PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& seguintes, f3moe::real8 (&acumulados_porta)[LADRILHOS],
    f3moe::real8 (&acumulados_expansao)[LADRILHOS], uint32_t thread) {
    const uint32_t seguinte = par + 1 < PARES_PORTA ? par + 1 : par;
    uint4 brutos_ativacao[lote_porta<LADRILHOS>()];
    if constexpr (!ULTIMA) pedir_reuniao(x,reuniao,seguinte * COLUNAS_PAR,brutos_ativacao);
    somar_impar_pedindo_pesos<LADRILHOS,PESOS_PAR,TROCA_LDS,ULTIMA>(pesos,escalas,linha,seguinte,leitura,impar,
        seguintes,acumulados_porta,acumulados_expansao,thread % 32);
    if constexpr (!ULTIMA) gravar_reuniao_par(reuniao,brutos_ativacao,escrita,thread);
    if constexpr (propriedades_modelo::MOE_M2_F3) {
        if constexpr (!ULTIMA) barreira_lds();
    } else {
        barreira_lds();
    }
}

/**
 * Superetapa da porta larga com 1 ou 2 ladrilhos: N pares e uma barreira.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, 1 ou 2
 * @tparam PESOS_PAR verdadeiro na produção (PESOS_ETAPA_PAR_PORTA)
 * @tparam TROCA_LDS verdadeiro na produção (TROCA_LDS_PORTA)
 * @tparam ULTIMA verdadeiro na última superetapa (omite cargas/gravações futuras sem consumidor)
 * @param x origem da ativação (ativacao_porta: cópia FP16 permutada)
 * @param reuniao endereços fixos da reunião do item (preparar_reuniao_porta)
 * @param pesos bancos MXFP4 do especialista (porta, expansão)
 * @param escalas códigos E8M0 do especialista (porta, expansão)
 * @param linha canal da lane
 * @param superetapa índice da superetapa (pares superetapa*N .. superetapa*N + N - 1)
 * @param leitura conjunto de 2N buffers de etapa com a ativação desta superetapa, já cercado
 * @param escrita o outro conjunto, recebe a ativação da superetapa seguinte
 * @param pesos_a pesos do primeiro par, pedidos antes; ao fim, os do primeiro par da superetapa seguinte
 * @param pesos_b registradores de peso dos pares de índice ímpar na superetapa
 * @param impar bytes altos e códigos/escalas do grupo ímpar (18 VGPRs, refeitos a cada par)
 * @param acumulados_porta acumuladores da porta por ladrilho
 * @param acumulados_expansao acumuladores da expansão por ladrilho
 * @param thread threadIdx.x tomado no item (indice_thread_porta)
 * @return void
 * @throws Não lança.
 * @llmdoc Usa BytesGrupoPorta único (impar, 18 VGPRs) e peeling ULTIMA=true sem emitir reuniões/pesos descartados.
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false, bool ULTIMA = false, typename EscalaT>
__device__ __forceinline__ void superetapa_porta(const uint16_t* x, const ReuniaoEtapa<lote_porta<LADRILHOS>()>& reuniao,
    const uint8_t* const (&pesos)[2], const EscalaT (&escalas)[2], uint32_t linha, uint32_t superetapa,
    const uint4* leitura, uint4* escrita, PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& pesos_a, PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& pesos_b,
    BytesGrupoImparPorta& impar, f3moe::real8 (&acumulados_porta)[LADRILHOS],
    f3moe::real8 (&acumulados_expansao)[LADRILHOS], uint32_t thread) {
    constexpr uint32_t N = pares_superetapa<LADRILHOS>(), PASSO = uint4_buffer_superetapa<LADRILHOS>();
    constexpr uint32_t LOTE = lote_porta<LADRILHOS>();
    static_assert(N % 2 == 0, "superstep with an even number of pairs (weights alternated by name)");
    const uint32_t lane = thread % 32;
    const uint32_t primeiro = superetapa * N;
    const uint32_t origem_ativacao = primeiro + N < PARES_PORTA ? primeiro + N : primeiro;
    uint4 brutos_ativacao[N][LOTE];
    #pragma unroll
    for(uint32_t i = 0; i < N; ++i) {
        const uint32_t par = primeiro + i;
        const uint32_t seguinte = par + 1 < PARES_PORTA ? par + 1 : par;
        const bool ultimoParDaSuperetapa = (i + 1 == N);
        PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& atuais = i % 2 == 0 ? pesos_a : pesos_b;
        PesosEtapaPortaT<std::remove_cv_t<EscalaT>>& seguintes = i % 2 == 0 ? pesos_b : pesos_a;
        if constexpr (ULTIMA) {
            if(ultimoParDaSuperetapa) {
                etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,true>(pesos,escalas,linha,seguinte,seguintes,atuais,impar,
                    leitura + 2 * i * PASSO,acumulados_porta,acumulados_expansao,lane);
                somar_impar_pedindo_pesos<LADRILHOS,PESOS_PAR,TROCA_LDS,true>(pesos,escalas,linha,seguinte,
                    leitura + (2 * i + 1) * PASSO,impar,seguintes,acumulados_porta,acumulados_expansao,lane);
            } else {
                etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha,seguinte,seguintes,atuais,impar,
                    leitura + 2 * i * PASSO,acumulados_porta,acumulados_expansao,lane);
                somar_impar_pedindo_pesos<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha,seguinte,
                    leitura + (2 * i + 1) * PASSO,impar,seguintes,acumulados_porta,acumulados_expansao,lane);
            }
        } else {
            etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha,seguinte,seguintes,atuais,impar,
                leitura + 2 * i * PASSO,acumulados_porta,acumulados_expansao,lane);
            if(ultimoParDaSuperetapa)
                #pragma unroll
                for(uint32_t k = 0; k < N; ++k)
                    pedir_reuniao(x,reuniao,(origem_ativacao + k) * COLUNAS_PAR,brutos_ativacao[k]);
            somar_impar_pedindo_pesos<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha,seguinte,
                leitura + (2 * i + 1) * PASSO,impar,seguintes,acumulados_porta,acumulados_expansao,lane);
        }
    }
    if constexpr (!ULTIMA) {
        #pragma unroll
        for(uint32_t i = 0; i < N; ++i)
            gravar_reuniao_par<LOTE,PASSO>(reuniao,brutos_ativacao[i],escrita + 2 * i * PASSO,thread);
    }
    if constexpr (propriedades_modelo::MOE_M2_F3) {
        if constexpr (!ULTIMA) barreira_lds();
    } else {
        barreira_lds();
    }
}

/**
 * Porta/expansão WMMA para faixas de especialistas grandes.
 * @tparam LADRILHOS ladrilhos de 16 tokens da faixa, (quantidade+15)/16, de 1 a 4
 * @tparam PESOS_PAR PESOS_ETAPA_PAR_PORTA na produção: pesos pedidos na etapa par e zero embutido no WMMA
 * @param e ativação
 * @param a CSR
 * @param b bancos
 * @param s intermediário
 * @param f faixa
 * @param bloco_linhas bloco de LINHAS_ITEM_PORTA linhas
 * @param memoria LDS, pelo menos 4*UINT4_BUFFER_ETAPA uint4
 * @param onda_cta índice da onda na CTA, em SGPR (indice_thread_porta)
 * @return void
 * @llmdoc Os ladrilhos de 16 tokens reaproveitam cada peso. Mantém a ordem
 *   crescente dos grupos K32 e o acumulador FP32 com escala por grupo da F3.
 *   Prólogo: endereços da reunião lidos da CSR uma vez, ativação do par 0 gravada
 *   nos buffers do par A com os pesos do par 0 em voo, barreira só de LDS. O laço
 *   anda de dois em dois pares (quatro etapas) com os pares de buffers A/B e os
 *   registradores de peso alternados por nome (sem cópia de registrador com carga
 *   pendente, que forçaria a espera). Com 1 ou 2 ladrilhos (pares_superetapa > 1)
 *   o prólogo grava a ativação dos N pares da primeira superetapa no conjunto A e
 *   o laço anda de duas em duas superetapas (superetapa_porta), conjuntos A/B
 *   alternados, uma barreira por superetapa. Com propriedades_modelo::MOE_M2_F3 e o laço dinâmico ligado,
 *   a última etapa/superetapa omite a barreira final e depende da barreira_lds de fim de item em
 *   calcular_porta_expansao (qualquer novo chamador deve cercar a LDS antes do item seguinte);
 *   sem essa combinação, a última etapa mantém a barreira própria. Epílogo: o elemento c do ladrilho j é o token j*16 + 2c +
 *   lane/16 no canal da lane; cada meia onda grava 16 canais seguidos de um token.
 *   Bits iguais. A onda w cobre os canais w*16..w*16+15 do bloco; a reunião de
 *   cada par é repartida pelas TAMANHO_BLOCO_PORTA threads (um ou dois uint4 por
 *   thread). Índices da thread: o prólogo os tira de indice_thread_porta no começo
 *   do item e o epílogo de outra chamada depois do laço, de modo que nada que só o
 *   epílogo lê (posição permutada do canal, meia onda dos tokens) fica vivo através
 *   do laço WMMA, e nada que só a porta pequena ou outro número de ladrilhos lê fica
 *   vivo desde a entrada do kernel. Mesmos endereços, mesmos testes de token e as
 *   mesmas operações de ponto flutuante na mesma ordem. Com PESOS_PAR o prólogo é o mesmo
 *   (pesos do par 0 em pesos_a) e cada etapa par pede os do par seguinte no nome alternado.
 *   A reunião lê de ativacao_porta(e,s) a cópia FP16 permutada que a cauda do roteador gravou (os mesmos uint4
 *   que a conversão daria).
 *   TROCA_LDS só segue para as etapas (troca entre meias ondas por ds_swizzle_b32).
 * @tparam TROCA_LDS TROCA_LDS_PORTA na produção
 */
template <uint32_t LADRILHOS, bool PESOS_PAR, bool TROCA_LDS = false, bool DELTA_E8M0 = false>
__device__ __forceinline__ void porta_expansao_larga(Entrada e, Agrupamento a, Bancos b, Saidas s,
    FaixaEspecialista f, uint32_t bloco_linhas, uint4* memoria, uint32_t onda_cta) {
    using namespace f3moe;
    static_assert(LADRILHOS >= 1 && LADRILHOS <= 4, "wide range has one to four tiles");
    const uint32_t thread = indice_thread_porta(onda_cta);
    const uint32_t onda = thread / 32, lane = thread % 32;
    const uint32_t linha = bloco_linhas * LINHAS_ITEM_PORTA + onda * 16 + (lane & 15);
    real8 acumulados_porta[LADRILHOS], acumulados_expansao[LADRILHOS];
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j)
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) acumulados_porta[j][c] = acumulados_expansao[j][c] = 0.f;
    static_assert(uint64_t(f3moe::N_EXPERTS + 1) * uint64_t(BYTES_PESO) <= 0xFFFFFFFFull,
        "expert weight offset fits in 32 bits");
    const uint32_t exp_off_w = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_PESO));
    const uint8_t* const pesos[2] = {b.porta + exp_off_w, b.expansao + exp_off_w};
    const uint32_t exp_off_s = __builtin_amdgcn_readfirstlane(uint32_t(f.especialista) * uint32_t(BYTES_ESCALA));
    const auto fatiar_esc = [&](const uint8_t* banco_esc) {
        if constexpr (DELTA_E8M0) {
            return FatiaEscalaDeltaE8M0MoE{banco_esc, exp_off_s};
        } else {
            return banco_esc + size_t(f.especialista) * BYTES_ESCALA;
        }
    };
    const auto escalas0 = fatiar_esc(b.escala_porta);
    const auto escalas1 = fatiar_esc(b.escala_expansao);
    const decltype(escalas0) escalas[2] = {escalas0, escalas1};
    const ReuniaoEtapa<lote_porta<LADRILHOS>()> reuniao = preparar_reuniao_porta<LADRILHOS>(a,f,thread);
    const uint16_t* const ativacao = ativacao_porta(e,s);
    PesosEtapaPortaT<std::remove_cv_t<decltype(escalas0)>> pesos_a, pesos_b;
    BytesGrupoImparPorta impar;
    constexpr uint32_t N = pares_superetapa<LADRILHOS>();
    if constexpr (N == 1) {
        static_assert(PARES_PORTA >= 2 && PARES_PORTA % 2 == 0, "PARES_PORTA must be even >= 2");
        uint4* const par_a = memoria;
        uint4* const par_b = memoria + 2 * UINT4_BUFFER_ETAPA;
        {
            uint4 brutos_ativacao[lote_porta<LADRILHOS>()];
            pedir_reuniao(ativacao,reuniao,0,brutos_ativacao);
            pesos_a = pedir_pesos_porta(pesos,escalas,linha,lane / 16);
            gravar_reuniao_par(reuniao,brutos_ativacao,par_a,thread);
        }
        barreira_lds();
        #pragma unroll 1
        for(uint32_t par = 0; par + 2 < PARES_PORTA; par += 2) {
            etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha,par + 1,pesos_b,pesos_a,impar,
                par_a,acumulados_porta,acumulados_expansao,lane);
            etapa_porta_impar<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(ativacao,reuniao,pesos,escalas,linha,par,
                par_a + UINT4_BUFFER_ETAPA,par_b,impar,pesos_b,acumulados_porta,acumulados_expansao,thread);
            etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha,par + 2,
                pesos_a,pesos_b,impar,par_b,acumulados_porta,acumulados_expansao,lane);
            etapa_porta_impar<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(ativacao,reuniao,pesos,escalas,linha,par + 1,
                par_b + UINT4_BUFFER_ETAPA,par_a,impar,pesos_a,acumulados_porta,acumulados_expansao,thread);
        }
        // Índices refeitos: os endereços dos pares desenrolados não atravessam vivos o laço WMMA.
        const uint32_t thread_fim = indice_thread_porta(onda_cta);
        const uint32_t lane_fim = thread_fim % 32;
        const uint32_t linha_fim = bloco_linhas * LINHAS_ITEM_PORTA + (thread_fim / 32) * 16 + (lane_fim & 15);
        constexpr uint32_t PAR_FIM = PARES_PORTA - 2;
        etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(pesos,escalas,linha_fim,PAR_FIM + 1,pesos_b,pesos_a,impar,
            par_a,acumulados_porta,acumulados_expansao,lane_fim);
        etapa_porta_impar<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(ativacao,reuniao,pesos,escalas,linha_fim,PAR_FIM,
            par_a + UINT4_BUFFER_ETAPA,par_b,impar,pesos_b,acumulados_porta,acumulados_expansao,thread_fim);
        etapa_porta_par<LADRILHOS,PESOS_PAR,TROCA_LDS,true>(pesos,escalas,linha_fim,PAR_FIM + 1,
            pesos_a,pesos_b,impar,par_b,acumulados_porta,acumulados_expansao,lane_fim);
        etapa_porta_impar<LADRILHOS,PESOS_PAR,TROCA_LDS,true>(ativacao,reuniao,pesos,escalas,linha_fim,PAR_FIM + 1,
            par_b + UINT4_BUFFER_ETAPA,par_a,impar,pesos_a,acumulados_porta,acumulados_expansao,thread_fim);
    } else {
        constexpr uint32_t PASSO = uint4_buffer_superetapa<LADRILHOS>(), LOTE = lote_porta<LADRILHOS>();
        constexpr uint32_t SUPERETAPAS = PARES_PORTA / N;
        static_assert(SUPERETAPAS >= 2 && SUPERETAPAS % 2 == 0, "PARES_PORTA/N must be even >= 2");
        uint4* const conjunto_a = memoria;
        uint4* const conjunto_b = memoria + 2 * N * PASSO;
        {
            uint4 brutos_ativacao[N][LOTE];
            #pragma unroll
            for(uint32_t i = 0; i < N; ++i) pedir_reuniao(ativacao,reuniao,i * COLUNAS_PAR,brutos_ativacao[i]);
            pesos_a = pedir_pesos_porta(pesos,escalas,linha,lane / 16);
            #pragma unroll
            for(uint32_t i = 0; i < N; ++i)
                gravar_reuniao_par<LOTE,PASSO>(reuniao,brutos_ativacao[i],conjunto_a + 2 * i * PASSO,thread);
        }
        barreira_lds();
        #pragma unroll 1
        for(uint32_t superetapa = 0; superetapa + 2 < SUPERETAPAS; superetapa += 2) {
            superetapa_porta<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(ativacao,reuniao,pesos,escalas,linha,superetapa,
                conjunto_a,conjunto_b,pesos_a,pesos_b,impar,acumulados_porta,acumulados_expansao,thread);
            superetapa_porta<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(ativacao,reuniao,pesos,escalas,linha,superetapa + 1,
                conjunto_b,conjunto_a,pesos_a,pesos_b,impar,acumulados_porta,acumulados_expansao,thread);
        }
        const uint32_t thread_fim = indice_thread_porta(onda_cta);
        const uint32_t linha_fim = bloco_linhas * LINHAS_ITEM_PORTA + (thread_fim / 32) * 16 + (thread_fim & 15);
        superetapa_porta<LADRILHOS,PESOS_PAR,TROCA_LDS,false>(ativacao,reuniao,pesos,escalas,linha_fim,SUPERETAPAS - 2,
            conjunto_a,conjunto_b,pesos_a,pesos_b,impar,acumulados_porta,acumulados_expansao,thread_fim);
        superetapa_porta<LADRILHOS,PESOS_PAR,TROCA_LDS,true>(ativacao,reuniao,pesos,escalas,linha_fim,SUPERETAPAS - 1,
            conjunto_b,conjunto_a,pesos_a,pesos_b,impar,acumulados_porta,acumulados_expansao,thread_fim);
    }
    const uint32_t thread_epilogo = indice_thread_porta(onda_cta);
    const uint32_t lane_epilogo = thread_epilogo % 32;
    const uint32_t posicao = posicao_permutada(bloco_linhas * LINHAS_ITEM_PORTA + (thread_epilogo / 32) * 16 +
        (lane_epilogo & 15));
    const uint32_t meia_onda = lane_epilogo >> 4;
    #pragma unroll
    for(uint32_t j = 0; j < LADRILHOS; ++j) {
        #pragma unroll
        for(uint32_t c = 0; c < 8; ++c) {
            const uint32_t token = j * 16 + 2 * c + meia_onda;
            if(token < f.quantidade) {
                const float porta = acumulados_porta[j][c], expansao = acumulados_expansao[j][c];
                reinterpret_cast<_Float16*>(s.intermediario)[size_t(f.primeira+token)*INTERMEDIARIO+posicao] =
                    (_Float16)(porta/(1.f+expf(-porta))*expansao);
            }
        }
    }
}

/**
 * Zera os contadores e o bilhete do acumulador da redução da mesma camada.
 * @param tokens quantidade de tokens do bloco
 * @param parcelas início da área de parcelas, onde ficam o acumulador e, depois dele, o controle
 * @param onda índice da onda na CTA (indice_thread_porta)
 * @return void
 * @throws Não lança; exige a área de parcelas dimensionada por orcar.
 * @llmdoc Grade inteira em passo gridDim.x*blockDim.x, antes do laço de itens. A área de parcelas pode ser reusada
 *   por outras fases entre camadas, então o zero é refeito em toda camada; o fim do kernel publica as gravações
 *   para a redução, que vem depois no mesmo stream. O índice da thread é opaco (indice_thread_porta): sem isso o
 *   ROCm 10.3 junta threadIdx.x e zero4 numa tupla de cinco VGPRs viva até o fim do kernel, que derrama.
 */
__device__ __forceinline__ void zerar_controle_acumulador(uint32_t tokens, float* parcelas, uint32_t onda) {
    const uint32_t thread = indice_thread_porta(onda);
    uint32_t* const controle = reinterpret_cast<uint32_t*>(parcelas + deslocamento_contadores_acumulador(tokens));
    // A palavra seguinte (bilhete_porta) é zerada pelo lançador antes da porta.
    const size_t palavras = size_t(tokens) * BLOCOS_ACUMULADOR + 1u;
    if constexpr (propriedades_modelo::MOE_M2_F3) {
        const size_t quadras = palavras / 4u;
        uint4* const controle_u4 = reinterpret_cast<uint4*>(controle);
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for(size_t i = size_t(blockIdx.x) * blockDim.x + thread; i < quadras; i += size_t(gridDim.x) * blockDim.x)
            controle_u4[i] = zero4;
        const size_t base_cauda = quadras * 4u;
        if(blockIdx.x == 0 && base_cauda + thread < palavras)
            controle[base_cauda + thread] = 0u;
    } else {
        for(size_t i = size_t(blockIdx.x) * blockDim.x + thread; i < palavras; i += size_t(gridDim.x) * blockDim.x)
            controle[i] = 0u;
    }
}

/**
 * Executa a grade limitada de porta/expansão sobre a lista de faixas.
 * @param e entrada
 * @param a CSR e erro
 * @param b bancos
 * @param s intermediário
 * @return void
 * @llmdoc Lista gerada na GPU; cada CTA anda com passo gridDim.x, sem fila ou
 *   espera entre CTAs. Exige bloco de TAMANHO_BLOCO_PORTA threads e execução
 *   posterior à dispersão; cada item é um bloco de LINHAS_ITEM_PORTA canais de
 *   uma faixa (ITENS_PORTA_POR_FAIXA itens por faixa). A faixa
 *   larga tem de 1 a 64 tokens (prefixar_grupos_preparar_faixas corta em TOKENS_POR_FAIXA), logo
 *   de 1 a 4 ladrilhos: o último ramo é exatamente o caso de quatro. A LDS de
 *   20480 B é a da porta pequena; a larga usa nela os quatro buffers de etapa
 *   (dois pares) com 3 ou 4 ladrilhos e dois conjuntos de 2N buffers de
 *   LADRILHOS*16 linhas com 1 ou 2 (superetapas). Com propriedades_modelo::MOE_M2_F3 e o laço dinâmico ligado,
 *   o próprio laço de itens executa barreira_lds ao fim de cada item (cobrindo a omissão da barreira
 *   final na última etapa/superetapa da porta larga); nos demais modos, o item termina na barreira
 *   interna. Zera antes o controle do acumulador da redução (zerar_controle_acumulador). Lê a ativação da
 *   cópia FP16 no fim das parcelas (ativacao_porta), disjunta do acumulador e do controle zerado aqui. A faixa
 *   pequena de cinco a oito tokens vai para porta_expansao_pequena_passada_unica. Os itens são tomados pelo
 *   bilhete dinâmico da porta (bilhete_porta). A larga recebe PESOS_ETAPA_PAR_PORTA e TROCA_LDS_PORTA.
 */
template <bool DELTA_E8M0>
__device__ __forceinline__ void executar_laco_porta_expansao(Entrada e, Agrupamento a, Bancos b, Saidas s) {
    if(*a.erro) return;
    const uint32_t onda = __builtin_amdgcn_readfirstlane(threadIdx.x / 32u);
    zerar_controle_acumulador(e.tokens, s.parcelas, onda);
    __shared__ uint4 memoria[UINT4_LDS_PORTA];
    const uint32_t itens = __builtin_amdgcn_readfirstlane(*a.numero_faixas * ITENS_PORTA_POR_FAIXA);
    __shared__ uint32_t bilhete_lido;
    __shared__ FaixaEspecialista faixa_lida;
    uint32_t* const bilhete_porta = reinterpret_cast<uint32_t*>(
        s.parcelas + deslocamento_contadores_acumulador(e.tokens)) + size_t(e.tokens) * BLOCOS_ACUMULADOR + 1u;
    if(threadIdx.x == 0) {
        const uint32_t primeiro = __hip_atomic_fetch_add(bilhete_porta, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        bilhete_lido = primeiro;
        if(primeiro < itens) faixa_lida = a.faixas[primeiro / ITENS_PORTA_POR_FAIXA];
    }
    __syncthreads();
    for(;;) {
        const uint32_t item = bilhete_lido;
        if(item >= itens) break;
        const FaixaEspecialista f = faixa_lida;
        uint32_t seguinte = 0u;
        if(threadIdx.x == 0)
            seguinte = __builtin_amdgcn_atomic_inc32(bilhete_porta, 0xffffffffu, __ATOMIC_RELAXED, "agent");
        const uint32_t bloco = item % ITENS_PORTA_POR_FAIXA;
        const uint32_t ladrilhos = (f.quantidade + 15) / 16;
        if(f.pequeno && 2 * f.quantidade > TOKENS_PASSADA_PEQUENA)
            porta_expansao_pequena_passada_unica<DELTA_E8M0>(e,a,b,s,f,bloco,memoria,onda);
        else if(f.pequeno) porta_expansao_pequena<DELTA_E8M0>(e,a,b,s,f,bloco,memoria,onda);
        else {
            // Bilhete em SGPR: no VGPR ele atravessaria o laço WMMA. Só a thread 0 (lane 0 da onda 0) usa o valor.
            seguinte = __builtin_amdgcn_readfirstlane(seguinte);
            if(ladrilhos == 1) porta_expansao_larga<1,PESOS_ETAPA_PAR_PORTA,TROCA_LDS_PORTA,DELTA_E8M0>(e,a,b,s,f,bloco,memoria,onda);
            else if(ladrilhos == 2) porta_expansao_larga<2,PESOS_ETAPA_PAR_PORTA,TROCA_LDS_PORTA,DELTA_E8M0>(e,a,b,s,f,bloco,memoria,onda);
            else if(ladrilhos == 3) porta_expansao_larga<3,PESOS_ETAPA_PAR_PORTA,TROCA_LDS_PORTA,DELTA_E8M0>(e,a,b,s,f,bloco,memoria,onda);
            else porta_expansao_larga<4,PESOS_ETAPA_PAR_PORTA,TROCA_LDS_PORTA,DELTA_E8M0>(e,a,b,s,f,bloco,memoria,onda);
        }
        if(threadIdx.x == 0) {
            bilhete_lido = seguinte;
            if(seguinte < itens) faixa_lida = a.faixas[seguinte / ITENS_PORTA_POR_FAIXA];
        }
        if constexpr (propriedades_modelo::MOE_M2_F3) barreira_lds();
        else __syncthreads();
    }
}

static __global__ __launch_bounds__(TAMANHO_BLOCO_PORTA) __attribute__((amdgpu_waves_per_eu(8)))
void calcular_porta_expansao(Entrada e, Agrupamento a, Bancos b, Saidas s) {
    executar_laco_porta_expansao<false>(e, a, b, s);
}

/** Variante Delta-E8M0 lossless de `calcular_porta_expansao` (8 ondas/SIMD <= 192 VGPR, 0 B/lane spill). */
static __global__ __launch_bounds__(TAMANHO_BLOCO_PORTA) __attribute__((amdgpu_waves_per_eu(8)))
void calcular_porta_expansao_delta_e8m0(Entrada e, Agrupamento a, Bancos b, Saidas s) {
    executar_laco_porta_expansao<true>(e, a, b, s);
}
} // namespace moe_grande
