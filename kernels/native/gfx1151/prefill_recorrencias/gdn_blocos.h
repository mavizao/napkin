/**
 * Recorrência GDN de uma projeção externa grande, separada das densas.
 * Responsabilidades: importar ReplaySSM aceito, percorrer os tokens do bloco num
 * lançamento sem repetir projeções e publicar checkpoint/conv compatíveis com decode;
 * ler a representação F32 linear ou blocada selecionada pelo produtor sem modificar as contas da recorrência.
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc recorrer_cabeca_colunas faz, elemento a elemento, as mesmas operações FP32 na mesma ordem da recorrência do
 *   decode, com as contrações já fixadas; muda só onde cada conta roda. Cada cabeça V tem uma via por coluna, e
 *   a via guarda em 128 VGPRs a coluna inteira do estado do primeiro ao último token do lançamento, o que equivale bit a
 *   bit a gravar e reler esses valores FP32. As quatro partes de k da coluna são quatro cadeias independentes da mesma via.
 *   q e k são iguais para todas as colunas: vão uma vez à memória global e voltam em SGPR pela memória escalar, de modo que
 *   cada par VOPD do núcleo (S·e^g, Sᵀk, S += k·erro, Sᵀq) varia só dois VGPRs por metade. A soma das quatro partes é local
 *   à via, sem DPP, LDS nem barreira por token.
 *   O grupo junta as cabeças V de uma cabeça K e leva quatro waves só de preparo: elas calculam, um lote de LOTE_GDN
 *   tokens adiantado, o que não depende do estado (conv, SiLU, normas de q e k, e^g, β e a sigmoide de s_v), nos ciclos
 *   em que as waves de colunas esperam, e q e k saem uma vez por cabeça K; num lote parcial o histórico da conv recua ao
 *   token n − 1. As escalas L2 saem no começo do lote, e a norma RMS da saída, que cruza as waves da cabeça, sai no lote
 *   seguinte, depois da única barreira do lote.
 *   As sigmoides tiram o quociente por um passo de Newton, e as escalas L2 pela sequência da divisão IEEE sem os passos de
 *   escala e correção, sob guarda uniforme por onda que manda a onda inteira à divisão IEEE fora da faixa em que os bits são
 *   os mesmos.
 *   A projeção é lida direto na ordem de produção qkv|z|b|a; a blocada mantém os canais e os floats no mesmo banco e só
 *   muda o endereço, pela bijeção do produtor, com inicio somado ao token local.
 *   O estado plano e dois históricos são temporários privados; o estado de produção só muda na exportação final: três
 *   kernels por camada (importação, recorrência, exportação), com a recorrência em dois lançamentos quando a projeção de
 *   saída se sobrepõe a ela.
 *   Nos blocos com m >= 256, projeção blocada, saída sobreposta e sem registros vivos, a primeira faixa lê
 *   checkpoint/anel diretamente e a segunda escreve o estado final nesses bancos. Nesse recorte as duas faixas rodam com
 *   CTAS_COMPACTADAS_GDN grupos (recorrer_gdn_bloco_extremos_compactados): os dos WGPs livres saem sem trabalho e os demais
 *   tomam as cabeças K por bilhete atômico, para que a segunda metade da entrada (durante a primeira faixa) e a primeira
 *   metade da saída (durante a segunda) ocupem os WGPs livres. A conta de cada cabeça não muda.
 */
#pragma once
#include "contrato_blocos.h"
#include "../f3_gdn/gdn_w8a16.h"
#include "../prefill_denso/gemm_denso.h"
#include "../dimensoes_modelo.h"
#include "../modelos/propriedades_modelo.h"
#include <string>

namespace megakernel::prefill_recorrencias {

/** @llmdoc Uma sequência/camada; comprimentos mínimos em elementos no contrato. */
struct BuffersGDN {
    const float* projecao;       ///< F32 lógico [M][16480], produção qkv|z|b|a; físico linear ou blocado conforme projecaoBlocada.
    f3_gdn::ParametrosGDN pesos;
    float* checkpoint;           ///< F32[48][4][128][32], produção
    float* anel_conv;            ///< F32[8][10240], produção (f3_gdn::indice_anel_conv)
    const float* registros_k;    ///< F32[16][capacidade][128]
    const float* registros_erro; ///< F32[48][4][capacidade][32]
    const float* decaimentos;    ///< F32[48][4][capacidade]
    float* estado_plano;         ///< F32[48][128][128], temporário privado
    float* historico_a;          ///< F32[10240][3], temporário privado
    float* historico_b;          ///< F32[10240][3], distinto de historico_a
    uint16_t* saida;             ///< BF16[M][6144], entrada do out_proj grande
    bool projecaoBlocada = false; ///< Decisão do executor compartilhada com o produtor; falso conserva o leitor linear.
};

/** Coluna do primeiro b na projeção de produção qkv|z|b|a. */
inline constexpr int LINHA_B_PRODUCAO = f3_gdn::LINHA_Z + f3_gdn::DV;
/** Coluna do primeiro a na projeção de produção qkv|z|b|a. */
inline constexpr int LINHA_A_PRODUCAO = LINHA_B_PRODUCAO + f3_gdn::CABECAS_V;
static_assert(LINHA_A_PRODUCAO + f3_gdn::CABECAS_V == f3_gdn::LINHAS_IN &&
              LINHA_B_PRODUCAO == f3_gdn::LINHA_A && LINHA_A_PRODUCAO == f3_gdn::LINHA_B,
              "production and primitive differ only by swapping slots a/b");
/** Elementos F32 do estado plano da camada (cabeças V × DIM_K × DIM_V), unsigned como o limite dos laços. */
inline constexpr uint32_t ESTADO_ELEMENTOS_GDN =
    uint32_t(dimensoes_modelo::GDN_CABECAS_V) * dimensoes_modelo::GDN_DIM_CABECA * dimensoes_modelo::GDN_DIM_CABECA;
/** Elementos F32 do histórico privado da conv (canais da conv × 3 valores), unsigned como o limite dos laços. */
inline constexpr uint32_t HISTORICO_ELEMENTOS_GDN = uint32_t(dimensoes_modelo::GDN_CANAIS_CONV) * 3;

/**
 * Importa checkpoint mais registros aceitos e histórico da conv.
 * @param buffers ponteiros da camada
 * @param controle faixa viva de registros e início do histórico
 * @param capacidade slots de registros
 * @return void
 * @throws Nenhuma exceção no device; lançamento conferido pelo executor.
 * @llmdoc Cada elemento reaplica S*=decai; S=fma(k,erro,S) na ordem dos
 *   registros, igual a executar_gdn_rec_colunas. Não publica estado de produção.
 */
static __global__ void importar_estado_gdn(BuffersGDN buffers, ControleGDN controle,
                                          uint32_t capacidade) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < ESTADO_ELEMENTOS_GDN) {
        const size_t h = i / (dimensoes_modelo::GDN_DIM_CABECA * dimensoes_modelo::GDN_DIM_CABECA),
                     k = (i / dimensoes_modelo::GDN_DIM_CABECA) % dimensoes_modelo::GDN_DIM_CABECA,
                     v = i % dimensoes_modelo::GDN_DIM_CABECA;
        const size_t grupo = h * 4 + v / 32;
        float estado = buffers.checkpoint[(grupo * dimensoes_modelo::GDN_DIM_CABECA + k) * 32 + v % 32];
        for (int32_t r = 0; r < controle.registros; ++r) {
            const size_t posicao = (uint32_t(controle.inicio) + uint32_t(r)) % capacidade;
            estado *= buffers.decaimentos[grupo * capacidade + posicao];
            estado = __builtin_fmaf(
                buffers.registros_k[((h / dimensoes_modelo::GDN_V_POR_QK) * capacidade + posicao) *
                                    dimensoes_modelo::GDN_DIM_CABECA + k],
                buffers.registros_erro[(grupo * capacidade + posicao) * 32 + v % 32], estado);
        }
        buffers.estado_plano[i] = estado;
    }
    if (i < HISTORICO_ELEMENTOS_GDN)
        buffers.historico_a[i] = buffers.anel_conv[f3_gdn::indice_anel_conv(int(i / 3), controle.historico + int(i % 3))];
}

/** Partes de k por coluna V, com 32 linhas cada; fixa a ordem das somas de Sᵀk e Sᵀq (P=4 da referência). */
inline constexpr int PARTES_GDN = 4;
/** Grupos da recorrência: um por cabeça K, com todas as cabeças V que usam o seu q e o seu k. */
inline constexpr int GRUPOS_GDN = f3_gdn::CABECAS_K;
/** Cabeças V de um grupo. */
inline constexpr int CABECAS_POR_GRUPO_GDN = f3_gdn::CABECAS_V / f3_gdn::CABECAS_K;
/** Threads de colunas de um grupo: uma por coluna de cada cabeça V. */
inline constexpr int THREADS_COLUNAS_GDN = CABECAS_POR_GRUPO_GDN * f3_gdn::DIM;
/**
 * Threads do grupo: as de colunas e, depois delas, DIM de preparo.
 * @llmdoc As waves de preparo calculam o lote seguinte enquanto as de colunas avançam o corrente: ocupam os ciclos em que
 *   estas esperam, e q e k são preparados uma vez por cabeça K.
 */
inline constexpr int THREADS_GDN = THREADS_COLUNAS_GDN + f3_gdn::DIM;
/** Waves de uma cabeça V e waves de preparo; cada uma é um grupo de 32 colunas (ou linhas de q e k) das normas. */
inline constexpr int ONDAS_GDN = f3_gdn::DIM / f3_gdn::ONDA;
/**
 * Tokens de um lote: o trabalho independente do estado é preparado um lote adiantado.
 * @llmdoc Uma barreira de bloco por lote. Os valores por token de um lote (escalas, portas, fatores RMS) ocupam LOTE_GDN
 *   lanes de uma wave, e somaV e a sua sigmoide ocupam uma tupla de LOTE_GDN VGPRs cada.
 */
inline constexpr int LOTE_GDN = 8;

/**
 * @llmdoc Grandezas uniformes por token de um lote, guardadas uma por lane (lane tt = token tt do lote) e tiradas por
 *   readlane em SGPR. Lanes ≥ LOTE_GDN e tokens além do lote levam valores que ninguém lê.
 */
struct EscalasLoteGDN {
    float escalaK;   ///< 1/√(Σk² + 1e-6) do token
    float escalaQ;   ///< (1/√128)/√(Σq² + 1e-6) do token
    float decai;     ///< e^g do token (portas[slot][token][0])
    float beta;      ///< β do token (portas[slot][token][1])
};

/**
 * Materializa um produto já arredondado antes de uma redução.
 * @param valor produto FP32
 * @return o mesmo valor, opaco para o compilador
 * @throws Não lança.
 * @llmdoc Na referência o quadrado passa por um select (parte == 0 ? x·x : 0)
 *   antes da borboleta, e o compilador não o funde na primeira soma da wave. Aqui
 *   o select some, e sem esta fixação a fusão em FMA mudaria os bits. O asm não é
 *   volatile: a saída usada já impede a fusão e a eliminação, e sem efeito colateral
 *   ele não fica ordenado contra as gravações na LDS, então as cadeias dos tokens
 *   do lote podem se intercalar no preparo.
 */
__device__ __forceinline__ float fixar_arredondado(float valor) {
    asm("" : "+v"(valor));
    return valor;
}

/**
 * Prende ao ponto de uso um valor lido da memória global um lote antes.
 * @param valor valor carregado (a ou b das portas)
 * @return o mesmo valor, opaco para o compilador a partir deste ponto
 * @throws Não lança.
 * @llmdoc Identidade (asm volatile sem instrução): os bits não mudam. Sem ela, o compilador adianta para logo
 *   depois do global_load uma conta barata sobre o valor (o −log2e·b da sigmoide de β), e o s_waitcnt vmcnt(0)
 *   que essa conta exige espera, antes dos tokens do lote corrente, todas as cargas do lote seguinte recém-pedidas.
 *   Presa aqui, a espera fica no preparo do lote seguinte, depois dos tokens.
 */
__device__ __forceinline__ float prender_carga_gdn(float valor) {
    asm volatile("" : "+v"(valor));
    return valor;
}

/** Bits do menor y que manda as sigmoides da onda à divisão IEEE: 2^126 (+inf e NaN também passam dele). */
inline constexpr uint32_t TETO_RECIPROCO_LOGISTICO_GDN = 0x7E800000u;
/** Bits do menor denominador da escala que dispensa a divisão IEEE: 2^−60. */
inline constexpr uint32_t PISO_QUOCIENTE_ESCALA_GDN = 0x21800000u;
/** Bits do menor denominador da escala que volta à divisão IEEE: 2^120 (+inf e NaN também passam dele). */
inline constexpr uint32_t TETO_QUOCIENTE_ESCALA_GDN = 0x7B800000u;

/**
 * 1/y por um passo de Newton sobre o v_rcp_f32 do gfx1151.
 * @param y denominador em [1, 2^126), finito
 * @return os mesmos bits de 1.f / y
 * @throws Não lança.
 * @llmdoc r1 = fma(fma(−y, r, 1), r, r). A igualdade com a divisão IEEE foi conferida na placa para todos os 1.056.964.608
 *   floats de [1, 2^126); fora desse intervalo ela não vale, e quem chama guarda a faixa. Depende do v_rcp_f32 desta placa.
 */
__device__ __forceinline__ float quociente_newton_unitario_gdn(float y) {
    const float r = __builtin_amdgcn_rcpf(y);
    return __builtin_fmaf(__builtin_fmaf(-y, r, 1.0f), r, r);
}

/**
 * numerador/d pela sequência de Newton que a divisão IEEE executa quando não há escala nem caso especial.
 * @param numerador 1 ou 1/√128
 * @param d denominador em [2^−60, 2^120), finito
 * @return os mesmos bits de numerador / d
 * @throws Não lança.
 * @llmdoc A divisão IEEE do compilador é v_div_scale(d), v_div_scale(numerador) [VCC], v_rcp, e0 = fma(−d, r, 1),
 *   r1 = fma(e0, r, r), m = n·r1, e1 = fma(−d, m, n), q = fma(e1, r1, m), e2 = fma(−d, q, n), v_div_fmas(e2, r1, q) e
 *   v_div_fixup. Sobram, sem escala, v_rcp e as mesmas contas na mesma ordem. Com o numerador ≥ 2^−4 e
 *   d nessa faixa, o V_DIV_SCALE_F32 não escala nenhum dos dois (expoente(n) − expoente(d) < 96, d normal,
 *   n/d ≥ 2^−124 normal, expoente(n) > 23) e o V_DIV_FIXUP_F32 devolve |q| (diferença de expoentes ≥ −124, d
 *   finito e não nulo), positivo como numerador e d.
 */
__device__ __forceinline__ float quociente_newton_gdn(float numerador, float d) {
    const float r = __builtin_amdgcn_rcpf(d);
    const float e0 = __builtin_fmaf(-d, r, 1.0f);
    const float r1 = __builtin_fmaf(e0, r, r);
    const float m = numerador * r1;
    const float e1 = __builtin_fmaf(-d, m, numerador);
    const float q = __builtin_fmaf(e1, r1, m);
    const float e2 = __builtin_fmaf(-d, q, numerador);
    return __builtin_fmaf(e2, r1, q);
}

/**
 * Recíprocos 1/(1 + __expf(−x)) de N sigmoides de uma lane, com uma guarda uniforme na onda.
 * @tparam N sigmoides da lane
 * @param x argumentos das sigmoides
 * @param inverso saída: os mesmos bits de f3_gdn::sigmoide(x[i])
 * @return void
 * @throws Não lança.
 * @llmdoc y = 1 + __expf(−x) é a expressão de f3_gdn::sigmoide. A guarda junta os bits de todos os y da lane por
 *   máximo sem sinal (NaN e +inf ficam acima do teto) e decide por ballot, uniforme na onda: todos em [1, 2^126)
 *   tomam quociente_newton_unitario_gdn; qualquer um fora leva a onda inteira à divisão IEEE 1.f / y.
 */
template <int N>
__device__ __forceinline__ void inverter_logisticas_gdn(const float (&x)[N], float (&inverso)[N]) {
    float y[N];
    uint32_t maior = 0u;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        y[i] = 1.f + __expf(-x[i]);
        const uint32_t bits = __float_as_uint(y[i]);
        maior = bits > maior ? bits : maior;
    }
    if (__builtin_amdgcn_ballot_w32(maior >= TETO_RECIPROCO_LOGISTICO_GDN) == 0u) {
#pragma unroll
        for (int i = 0; i < N; ++i) inverso[i] = quociente_newton_unitario_gdn(y[i]);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) inverso[i] = 1.f / y[i];
    }
}

/**
 * Quociente numerador/d da escala L2 de uma lane, com uma guarda uniforme na onda.
 * @param numerador 1 (k) ou 1/√128 (q)
 * @param d √(norma + 1e-6)
 * @return os mesmos bits de numerador / d
 * @throws Não lança.
 * @llmdoc A guarda é uma subtração sem sinal dos bits de d contra o piso (2^−60) e uma comparação contra a
 *   largura da faixa (até 2^120): zero, negativos, denormais, NaN e infinitos ficam fora. Decide por ballot.
 */
__device__ __forceinline__ float dividir_escala_gdn(float numerador, float d) {
    const uint32_t deslocado = __float_as_uint(d) - PISO_QUOCIENTE_ESCALA_GDN;
    if (__builtin_amdgcn_ballot_w32(deslocado >= TETO_QUOCIENTE_ESCALA_GDN - PISO_QUOCIENTE_ESCALA_GDN) == 0u)
        return quociente_newton_gdn(numerador, d);
    return numerador / d;
}

/**
 * Soma cada parcela com a da lane l ^ N.
 * @tparam N distância dentro da linha de 16 lanes: 1, 2, 4 ou 8
 * @param deslocada parcela lida da lane l ^ N
 * @param propria parcela da própria lane
 * @return deslocada[l ^ N] + propria[l]
 * @throws Não lança.
 * @llmdoc v_add_f32_dpp com o DPP no src0. Sem hazard de DPP no gfx11. Exige a wave inteira ativa.
 */
template <int N>
__device__ __forceinline__ float somar_vizinha_gdn(float deslocada, float propria) {
    float soma;
    asm("v_add_f32_dpp %0, %1, %2 row_xmask:%3 row_mask:0xf bank_mask:0xf" : "=v"(soma) : "v"(deslocada), "v"(propria), "i"(N));
    return soma;
}

/**
 * Faz de uma vez as somas de onda independentes dos tokens de um lote.
 * @param v parcelas da lane, uma por token
 * @return a soma de onda do token l % LOTE_GDN na lane l
 * @throws Não lança.
 * @llmdoc Os bits da borboleta de f3_gdn::somar_onda (row_xmask 1, 2, 4 e 8 dentro da linha de 16 lanes, v_permlanex16_b32
 *   entre as linhas). Nela, depois do passo N, as lanes l e l ^ N têm o mesmo valor; aqui, metade delas leva o de outro
 *   token: nos três primeiros passos, duas parciais viram uma, com a do token cujo bit N é o da lane. As parcelas de cada
 *   soma são as mesmas, e a soma IEEE é comutativa bit a bit.
 */
__device__ __forceinline__ float somar_ondas_gdn(const float (&v)[LOTE_GDN]) {
    static_assert(LOTE_GDN == 8, "interleaved wave sums come in eights");
    const bool bit0 = __builtin_amdgcn_inverse_ballot_w32(0xAAAAAAAAu), bit1 = __builtin_amdgcn_inverse_ballot_w32(0xCCCCCCCCu),
               bit2 = __builtin_amdgcn_inverse_ballot_w32(0xF0F0F0F0u);
    float dois[4], quatro[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) dois[j] = somar_vizinha_gdn<1>(bit0 ? v[2 * j] : v[2 * j + 1], bit0 ? v[2 * j + 1] : v[2 * j]);
#pragma unroll
    for (int j = 0; j < 2; ++j) quatro[j] = somar_vizinha_gdn<2>(bit1 ? dois[2 * j] : dois[2 * j + 1], bit1 ? dois[2 * j + 1] : dois[2 * j]);
    float soma = somar_vizinha_gdn<4>(bit2 ? quatro[0] : quatro[1], bit2 ? quatro[1] : quatro[0]);
    soma = somar_vizinha_gdn<8>(soma, soma);
    const int i = __float_as_int(soma);
    return soma + __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
}

/** Byte da memória global (espaço de endereços 1 do AMDGPU), para a carga sair como global_load com saddr. */
using ByteGlobalGDN = const __attribute__((address_space(1))) char;
/** Float da memória global (espaço de endereços 1 do AMDGPU). */
using FloatGlobalGDN = const __attribute__((address_space(1))) float;

/**
 * Prende em SGPR um ponteiro global uniforme no bloco.
 * @param endereco ponteiro igual em todas as lanes
 * @return o mesmo ponteiro, opaco para o compilador
 * @throws Não lança.
 * @llmdoc asm vazio "+s" (sem instrução, bits iguais): a soma da parte uniforme com o deslocamento da thread não pode
 *   ser reassociada num ponteiro de 64 bits em VGPR, e a carga sai como global_load com saddr. O ponteiro já vem no
 *   espaço global: o asm não deixa o compilador inferir o espaço de endereços do resultado.
 */
__device__ __forceinline__ ByteGlobalGDN* prender_endereco_SGPR_GDN(ByteGlobalGDN* endereco) {
    asm("" : "+s"(endereco));
    return endereco;
}

/**
 * Lê um float a um deslocamento em bytes de uma base global.
 * @param base base uniforme (prender_endereco_SGPR_GDN)
 * @param deslocamento deslocamento em bytes, de 32 bits
 * @return o float em base + deslocamento
 * @throws Não lança.
 * @llmdoc Só a forma do endereço (SGPR + zext do deslocamento) muda; os mesmos bytes.
 */
__device__ __forceinline__ float ler_global_GDN(ByteGlobalGDN* base, const uint32_t deslocamento) {
    return *(FloatGlobalGDN*)(base + deslocamento);
}

/**
 * Refaz, dentro do lote, um deslocamento de 32 bits da thread.
 * @param deslocamento deslocamento em bytes, calculado uma vez
 * @param t0 primeiro token do lote (só dependência: muda a cada lote)
 * @return o mesmo deslocamento, como valor novo do lote
 * @throws Não lança.
 * @llmdoc asm vazio (sem instrução, bits iguais) com t0 como entrada: o valor não pode sair do laço, e a extensão a 64
 *   bits fica no bloco das cargas, onde a seleção de instruções enxerga SGPR + zext(VGPR de 32 bits) e emite
 *   global_load com saddr. Custa no máximo uma cópia por lote.
 */
__device__ __forceinline__ uint32_t renovar_deslocamento_GDN(uint32_t deslocamento, const uint32_t t0) {
    asm("" : "+v"(deslocamento) : "s"(t0));
    return deslocamento;
}

/** Vetor de 8 floats que o compilador guarda numa tupla de 8 VGPRs consecutivos. */
using Tupla8GDN = float __attribute__((ext_vector_type(8)));
/** Vetor de 4 floats (quadra de VGPRs consecutivos), a forma das leituras b128 da projeção blocada. */
using Tupla4GDN = float __attribute__((ext_vector_type(4)));
/** Vetor de 32 floats que o compilador guarda numa tupla de 32 VGPRs consecutivos. */
using Tupla32GDN = float __attribute__((ext_vector_type(32)));
/** Float gravável da memória global (espaço de endereços 1 do AMDGPU). */
using FloatGravadoGDN = __attribute__((address_space(1))) float;
/** Meia palavra gravável da memória global (espaço de endereços 1 do AMDGPU). */
using MeioGravadoGDN = __attribute__((address_space(1))) uint16_t;

/**
 * Lotes de q e k guardados por cabeça K na memória global.
 * @llmdoc O lote L é gravado durante o lote L − 1 e lido pela memória escalar só durante o lote L; a ranhura é regravada
 *   durante o lote L + RANHURAS_QK_GDN − 1. Os caches escalar e GL1 são invalidados no começo do lançamento e no começo dos
 *   lotes múltiplos de RANHURAS_QK_GDN − 2: entre a última leitura de uma ranhura e a primeira leitura do conteúdo novo há
 *   sempre uma invalidação num lote inteiramente intermediário, separada das duas leituras por barreiras.
 */
inline constexpr uint32_t RANHURAS_QK_GDN = 8;
/** Floats de q e k de um token: q nos 128 primeiros, k nos 128 seguintes, cada um em [linha da parte][parte]. */
inline constexpr uint32_t FLOATS_QK_TOKEN_GDN = 2 * f3_gdn::DIM;
/** q e k dos lotes em voo, por cabeça K; os lançamentos que usam o banco têm bit de barreira e ficam no mesmo fluxo. */
alignas(8192) static __device__ float bancoQKGDN[GRUPOS_GDN][RANHURAS_QK_GDN][LOTE_GDN][FLOATS_QK_TOKEN_GDN];

/**
 * Rascunho de LDS de um grupo, em dois slots alternados por lote.
 * @llmdoc colunas: por cabeça e coluna V, a pré-ativação da conv de V ([0]) e a sua sigmoide ([1]) dos tokens do lote;
 *   normas: somas de wave de q² ([0]) e k² ([1]) por token e grupo de 32 linhas; portas: e^g e β por cabeça e token;
 *   normasSaida: somas de wave de o² por cabeça, token e grupo de 32 colunas. As três primeiras são gravadas pelo preparo
 *   um lote antes da leitura; a última, pelas waves de colunas, também um lote antes.
 */
struct alignas(16) LDSColunasGDN {
    float colunas[2][CABECAS_POR_GRUPO_GDN][f3_gdn::DIM][2][LOTE_GDN];
    float normas[2][LOTE_GDN][2][ONDAS_GDN];
    float portas[2][CABECAS_POR_GRUPO_GDN][LOTE_GDN][2];
    float normasSaida[2][CABECAS_POR_GRUPO_GDN][LOTE_GDN][ONDAS_GDN];
};
static_assert(sizeof(LDSColunasGDN) <= 64 * 1024, "a workgroup cannot ask for more than 64 KiB of LDS");

/**
 * Barreira de bloco do fim de um lote.
 * @tparam PREPARO verdadeiro nas waves que gravaram q e k na memória global
 * @return void
 * @throws Não lança.
 * @llmdoc Espera a LDS e, no preparo, também as gravações globais (vscnt) chegarem ao L2, de onde a memória escalar lê q e k.
 *   As cargas globais e a gravação da saída das waves de colunas continuam em voo: ninguém as lê durante o kernel.
 */
template <bool PREPARO>
__device__ __forceinline__ void sincronizar_colunas_gdn() {
    if constexpr (PREPARO) asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/**
 * Avança o estado de uma coluna por via pelos n tokens de um lote.
 * @param S estado da via: S[4·linha + parte] da linha `parte·32 + linha` de k, em v[128:255], atualizado no lugar
 * @param somaV entrada: pré-ativação da conv de V por token; saída: Sᵀq do token, sem a escala de q (tokens < n)
 * @param sigmoideV sigmoide de somaV por token
 * @param escalas escala_k, e^g e β do lote, um token por lane
 * @param qk banco de q e k do lote (bancoQKGDN), uniforme
 * @param n tokens do lote, de 1 a LOTE_GDN
 * @return void
 * @throws Não lança.
 * @llmdoc Por elemento e por cadeia, as operações da produção na mesma ordem: S·e^g; Sᵀk em cadeia de fma nas 32 linhas de
 *   cada parte e soma das quatro partes a partir de 0; a primeira linha é um produto no lugar da fma com 0, que só pode mudar o
 *   sinal de um zero, e a soma a partir de 0 o desfaz; erro = fma(s_v, sigmoide, −(Sᵀk·escala_k))·β·escala_k;
 *   S = fma(k, erro, S); Sᵀq como Sᵀk. As quatro partes são quatro cadeias independentes da mesma via, em pares VOPD com k e
 *   q em SGPR. A passada pelas linhas soma Sᵀq do token t e, já com o decaimento, Sᵀk do t+1. As atualizações, que não têm
 *   ordem entre linhas, começam pelo último bloco de k, que a passada deixou nos SGPR.
 *   q e k chegam por s_load em dois meios de 32 SGPR: um é consumido enquanto o outro carrega. A memória escalar pode
 *   responder fora de ordem, então toda espera é lgkmcnt(0). As macros do montador existem só dentro deste bloco.
 */
__device__ __forceinline__ void avancar_lote_colunas_gdn(Tupla32GDN (&S)[4], Tupla8GDN& somaV, const Tupla8GDN& sigmoideV,
                                                         const EscalasLoteGDN& escalas, const float* qk, uint32_t n) {
    static_assert(LOTE_GDN == 8 && f3_gdn::DIM == 128 && PARTES_GDN == 4, "fixed shape of the column recurrence");
    asm volatile(
        ".macro GDNC_ESPERA d\n"
        ".if \\d\n"
        "s_delay_alu instid0(VALU_DEP_\\d)\n"
        ".endif\n"
        ".endm\n"
        ".macro GDNC_M i\n"
        "v_dual_mul_f32 v[128+4*(\\i)], s86, v[128+4*(\\i)] :: v_dual_mul_f32 v[129+4*(\\i)], s86, v[129+4*(\\i)]\n"
        "v_dual_mul_f32 v[130+4*(\\i)], s86, v[130+4*(\\i)] :: v_dual_mul_f32 v[131+4*(\\i)], s86, v[131+4*(\\i)]\n"
        ".endm\n"
        ".macro GDNC_LINHA op, i, s, d, p0, p1, p2, p3\n"
        "GDNC_ESPERA \\d\n"
        "v_dual_\\op\\()_f32 v\\p0, s[\\s+4*((\\i)%%4)], v[128+4*(\\i)] :: v_dual_\\op\\()_f32 v\\p1, s[\\s+1+4*((\\i)%%4)], v[129+4*(\\i)]\n"
        "GDNC_ESPERA \\d\n"
        "v_dual_\\op\\()_f32 v\\p2, s[\\s+2+4*((\\i)%%4)], v[130+4*(\\i)] :: v_dual_\\op\\()_f32 v\\p3, s[\\s+3+4*((\\i)%%4)], v[131+4*(\\i)]\n"
        ".endm\n"
        ".macro GDNC_CK i, s, d\n"
        ".if \\i\n"
        "GDNC_LINHA fmac, \\i, \\s, \\d, 122, 123, 120, 121\n"
        ".else\n"
        "GDNC_LINHA mul, \\i, \\s, \\d, 122, 123, 120, 121\n"
        ".endif\n"
        ".endm\n"
        ".macro GDNC_CO i, s, d\n"
        ".if \\i\n"
        "GDNC_LINHA fmac, \\i, \\s, \\d, 127, 126, 125, 124\n"
        ".else\n"
        "GDNC_LINHA mul, \\i, \\s, \\d, 127, 126, 125, 124\n"
        ".endif\n"
        ".endm\n"
        ".macro GDNC_U c, s\n"
        ".irp l,0,1,2,3\n"
        "v_dual_fmac_f32 v[128+16*(\\c)+4*\\l], s[\\s+4*\\l], v118 :: v_dual_fmac_f32 v[129+16*(\\c)+4*\\l], s[\\s+1+4*\\l], v119\n"
        "v_dual_fmac_f32 v[130+16*(\\c)+4*\\l], s[\\s+2+4*\\l], v116 :: v_dual_fmac_f32 v[131+16*(\\c)+4*\\l], s[\\s+3+4*\\l], v117\n"
        ".endr\n"
        ".endm\n"
        ".macro GDNC_FASE1 c, s\n"
        "GDNC_M 4*(\\c)\n"
        "GDNC_M 4*(\\c)+1\n"
        "GDNC_CK 4*(\\c), \\s, 4\n"
        "GDNC_M 4*(\\c)+2\n"
        "GDNC_CK 4*(\\c)+1, \\s, 4\n"
        "GDNC_M 4*(\\c)+3\n"
        "GDNC_CK 4*(\\c)+2, \\s, 4\n"
        "GDNC_CK 4*(\\c)+3, \\s, 2\n"
        ".endm\n"
        ".macro GDNC_O c, s\n"
        ".irp l,0,1,2,3\n"
        "GDNC_CO 4*(\\c)+\\l, \\s, 2\n"
        ".endr\n"
        ".endm\n"
        ".macro GDNC_PASSADA c, q, k\n"
        "GDNC_CO 4*(\\c), \\q, 0\n"
        "GDNC_M 4*(\\c)\n"
        "GDNC_CO 4*(\\c)+1, \\q, 4\n"
        "GDNC_CK 4*(\\c), \\k, 4\n"
        "GDNC_M 4*(\\c)+1\n"
        "GDNC_CO 4*(\\c)+2, \\q, 0\n"
        "GDNC_CK 4*(\\c)+1, \\k, 4\n"
        "GDNC_M 4*(\\c)+2\n"
        "GDNC_CO 4*(\\c)+3, \\q, 0\n"
        "GDNC_CK 4*(\\c)+2, \\k, 4\n"
        "GDNC_M 4*(\\c)+3\n"
        "GDNC_CK 4*(\\c)+3, \\k, 2\n"
        ".endm\n"
        ".macro GDNC_Q s, c\n"
        "s_load_b512 s[\\s:\\s+15], %[qk], s85 offset:64*(\\c)\n"
        ".endm\n"
        ".macro GDNC_K s, c, seguinte\n"
        "s_load_b512 s[\\s:\\s+15], %[qk], s85 offset:1024*\\seguinte+512+64*(\\c)\n"
        ".endm\n"
        ".macro GDNC_SOMAR r, p0, p1, p2, p3\n"
        "v_add_f32_e32 v\\r, 0, v\\p0\n"
        ".irp p,\\p1,\\p2,\\p3\n"
        "GDNC_ESPERA 1\n"
        "v_add_f32_e32 v\\r, v\\r, v\\p\n"
        ".endr\n"
        ".endm\n"
        "s_mov_b32 s84, 0\n"
        "s_mov_b32 s85, 0\n"
        "v_readlane_b32 s86, %[vd], 0\n"
        "GDNC_K 20, 0, 0\n"
        "GDNC_K 36, 1, 0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 52, 2, 0\n"
        "GDNC_K 68, 3, 0\n"
        "GDNC_FASE1 0, 20\n"
        "GDNC_FASE1 1, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 20, 4, 0\n"
        "GDNC_K 36, 5, 0\n"
        "GDNC_FASE1 2, 52\n"
        "GDNC_FASE1 3, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 52, 6, 0\n"
        "GDNC_K 68, 7, 0\n"
        "GDNC_FASE1 4, 20\n"
        "GDNC_FASE1 5, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 20, 0, 0\n"
        "GDNC_K 36, 1, 0\n"
        "GDNC_FASE1 6, 52\n"
        "GDNC_FASE1 7, 68\n"
        "GDNC_ESPERA 1\n"
        "GDNC_SOMAR 112, 122, 123, 120, 121\n"
        ".p2align 6\n"
        "1:\n"
        "s_mov_b32 m0, s84\n"
        "v_readlane_b32 s87, %[vb], s84\n"
        "v_readlane_b32 s88, %[vk], s84\n"
        "s_xor_b32 s89, s88, 0x80000000\n"
        "v_movrels_b32_e32 v113, v96\n"
        "v_movrels_b32_e32 v114, v104\n"
        "v_mul_f32_e32 v112, s89, v112\n"
        "GDNC_ESPERA 1\n"
        "v_fmac_f32_e32 v112, v113, v114\n"
        "GDNC_ESPERA 1\n"
        "v_mul_f32_e32 v112, s87, v112\n"
        "GDNC_ESPERA 1\n"
        "v_mul_f32_e32 v116, s88, v112\n"
        "v_mul_f32_e32 v117, s88, v112\n"
        "v_mul_f32_e32 v118, s88, v112\n"
        "v_mul_f32_e32 v119, s88, v112\n"
        "GDNC_ESPERA 4\n"
        "GDNC_U 7, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 52, 2, 0\n"
        "GDNC_K 68, 3, 0\n"
        "GDNC_U 0, 20\n"
        "GDNC_U 1, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 20, 4, 0\n"
        "GDNC_K 36, 5, 0\n"
        "GDNC_U 2, 52\n"
        "GDNC_U 3, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "s_add_i32 s90, s84, 1\n"
        "s_cmp_eq_u32 s90, %[n]\n"
        "s_cbranch_scc1 2f\n"
        "GDNC_K 52, 6, 0\n"
        "GDNC_U 4, 20\n"
        "GDNC_U 5, 36\n"
        "v_readlane_b32 s86, %[vd], s90\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 20, 0\n"
        "GDNC_K 36, 0, 1\n"
        "GDNC_U 6, 52\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 52, 1\n"
        "GDNC_K 68, 1, 1\n"
        "GDNC_PASSADA 0, 20, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 20, 2\n"
        "GDNC_K 36, 2, 1\n"
        "GDNC_PASSADA 1, 52, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 52, 3\n"
        "GDNC_K 68, 3, 1\n"
        "GDNC_PASSADA 2, 20, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 20, 4\n"
        "GDNC_K 36, 4, 1\n"
        "GDNC_PASSADA 3, 52, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 52, 5\n"
        "GDNC_K 68, 5, 1\n"
        "GDNC_PASSADA 4, 20, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 20, 6\n"
        "GDNC_K 36, 6, 1\n"
        "GDNC_PASSADA 5, 52, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 52, 7\n"
        "GDNC_K 68, 7, 1\n"
        "GDNC_PASSADA 6, 20, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_K 20, 0, 1\n"
        "GDNC_K 36, 1, 1\n"
        "GDNC_PASSADA 7, 52, 68\n"
        "GDNC_ESPERA 1\n"
        "v_dual_add_f32 v112, 0, v122 :: v_dual_add_f32 v115, 0, v127\n"
        "GDNC_ESPERA 1\n"
        "v_dual_add_f32 v112, v112, v123 :: v_dual_add_f32 v115, v115, v126\n"
        "GDNC_ESPERA 1\n"
        "v_dual_add_f32 v112, v112, v120 :: v_dual_add_f32 v115, v115, v125\n"
        "GDNC_ESPERA 1\n"
        "v_dual_add_f32 v112, v112, v121 :: v_dual_add_f32 v115, v115, v124\n"
        "GDNC_ESPERA 1\n"
        "v_movreld_b32_e32 v96, v115\n"
        "s_mov_b32 s84, s90\n"
        "s_add_i32 s85, s85, 1024\n"
        "s_branch 1b\n"
        "2:\n"
        "GDNC_K 52, 6, 0\n"
        "GDNC_Q 68, 0\n"
        "GDNC_U 4, 20\n"
        "GDNC_U 5, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 20, 1\n"
        "GDNC_Q 36, 2\n"
        "GDNC_U 6, 52\n"
        "GDNC_O 0, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 52, 3\n"
        "GDNC_Q 68, 4\n"
        "GDNC_O 1, 20\n"
        "GDNC_O 2, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 20, 5\n"
        "GDNC_Q 36, 6\n"
        "GDNC_O 3, 52\n"
        "GDNC_O 4, 68\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_Q 52, 7\n"
        "GDNC_O 5, 20\n"
        "GDNC_O 6, 36\n"
        "s_waitcnt lgkmcnt(0)\n"
        "GDNC_O 7, 52\n"
        "GDNC_ESPERA 1\n"
        "GDNC_SOMAR 115, 127, 126, 125, 124\n"
        "GDNC_ESPERA 1\n"
        "v_movreld_b32_e32 v96, v115\n"
        ".purgem GDNC_ESPERA\n"
        ".purgem GDNC_M\n"
        ".purgem GDNC_LINHA\n"
        ".purgem GDNC_CK\n"
        ".purgem GDNC_CO\n"
        ".purgem GDNC_U\n"
        ".purgem GDNC_FASE1\n"
        ".purgem GDNC_O\n"
        ".purgem GDNC_PASSADA\n"
        ".purgem GDNC_Q\n"
        ".purgem GDNC_K\n"
        ".purgem GDNC_SOMAR\n"
        : "+{v[128:159]}"(S[0]), "+{v[160:191]}"(S[1]), "+{v[192:223]}"(S[2]), "+{v[224:255]}"(S[3]), "+{v[96:103]}"(somaV)
        : "{v[104:111]}"(sigmoideV), [vd] "v"(escalas.decai), [vb] "v"(escalas.beta), [vk] "v"(escalas.escalaK), [qk] "s"(qk),
          [n] "s"(n)
        : "memory", "scc", "m0", "v112", "v113", "v114", "v115", "v116", "v117", "v118", "v119", "v120", "v121", "v122",
          "v123", "v124", "v125", "v126", "v127", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29",
          "s30", "s31", "s32", "s33", "s34", "s35", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45",
          "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61",
          "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77",
          "s78", "s79", "s80", "s81", "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90");
}

/** Quadras cruas de um canal num lote: [p][e] é o token 2·e + p, na forma em que a projeção blocada chega. */
using CanalCruGDN = Tupla4GDN[2];

/**
 * Pede à memória global os valores crus de N canais num lote.
 * @tparam PROJECAO_BLOCADA lê a projeção pela bijeção do produtor
 * @tparam N canais por via
 * @param proj projeção F32[tokens][LINHAS_IN], base do bloco inteiro
 * @param primeiro primeiro token do lote no bloco inteiro
 * @param n tokens do lote
 * @param via deslocamento da via no canal, em canais
 * @param bases canal da via 0 de cada canal, uniformes
 * @param canais saída: quadras; os tokens ≥ n repetem o token n − 1
 * @return void
 * @throws Não lança.
 * @llmdoc O canal da via é a base uniforme mais a via, e o endereço sai de um SGPR e da via: a distância entre canais
 *   vizinhos é 16 floats na projeção blocada e um na linear. Lote cheio e alinhado a oito na projeção blocada: dois grupos
 *   de quatro floats por canal, um por paridade.
 */
template <bool PROJECAO_BLOCADA, int N>
__device__ __forceinline__ void pedir_canais_gdn(const float* __restrict__ proj, uint32_t primeiro, int n, int via,
                                                 const int (&bases)[N], CanalCruGDN (&canais)[N]) {
    const uint32_t deslocamento = renovar_deslocamento_GDN(uint32_t(via), primeiro) * (PROJECAO_BLOCADA ? 16u : 1u) * uint32_t(sizeof(float));
    if (PROJECAO_BLOCADA && n == LOTE_GDN && (primeiro & 7u) == 0) {
        using QuatroGlobais = const __attribute__((address_space(1))) Tupla4GDN;
#pragma unroll
        for (int f = 0; f < N; ++f)
#pragma unroll
            for (int paridade = 0; paridade < 2; ++paridade) {
                const size_t posicao = prefill_denso::posicao_projecao_GDN_blocada(
                    primeiro + uint32_t(paridade), uint32_t(bases[f]), uint32_t(f3_gdn::LINHAS_IN));
                canais[f][paridade] = *(QuatroGlobais*)(
                    prender_endereco_SGPR_GDN((ByteGlobalGDN*)(proj + posicao)) + deslocamento);
            }
        return;
    }
#pragma unroll
    for (int tt = 0; tt < LOTE_GDN; ++tt)
#pragma unroll
        for (int f = 0; f < N; ++f) {
            const uint32_t token = primeiro + uint32_t(tt < n ? tt : n - 1);
            const size_t posicao = PROJECAO_BLOCADA ?
                prefill_denso::posicao_projecao_GDN_blocada(token, uint32_t(bases[f]), uint32_t(f3_gdn::LINHAS_IN)) :
                size_t(token) * f3_gdn::LINHAS_IN + size_t(bases[f]);
            canais[f][tt & 1][tt >> 1] = ler_global_GDN(prender_endereco_SGPR_GDN((ByteGlobalGDN*)(proj + posicao)), deslocamento);
        }
}

/**
 * Tira das quadras os valores crus de um canal, no ponto de uso.
 * @param canal quadras de pedir_canais_gdn
 * @param s saída: valor cru por token
 * @return void
 * @throws Não lança.
 * @llmdoc O asm vazio prende a leitura a este ponto: copiar antes obrigaria a wave a esperar a memória antes dos tokens.
 */
__device__ __forceinline__ void tirar_canal_gdn(const CanalCruGDN& canal, float (&s)[LOTE_GDN]) {
#pragma unroll
    for (int paridade = 0; paridade < 2; ++paridade) {
        Tupla4GDN quadra = canal[paridade];
        asm volatile("" : "+v"(quadra));
#pragma unroll
        for (int e = 0; e < 4; ++e) s[2 * e + paridade] = quadra[e];
    }
}

/**
 * Tokens de um lote.
 * @param lote índice do lote
 * @param tokens tokens do lançamento
 * @return LOTE_GDN, ou o resto no último lote
 * @throws Não lança.
 * @llmdoc Só o último lote pode ser parcial.
 */
__device__ __forceinline__ int tokens_do_lote_gdn(uint32_t lote, uint32_t tokens) {
    const uint32_t restantes = tokens - lote * LOTE_GDN;
    return int(restantes < uint32_t(LOTE_GDN) ? restantes : uint32_t(LOTE_GDN));
}

/**
 * Prepara, lote a lote, tudo que não depende do estado nas cabeças de um grupo.
 * @tparam PROJECAO_BLOCADA lê a projeção pela bijeção do produtor
 * @tparam EXTREMOS_FUNDIDOS lê o histórico de produção na primeira faixa e escreve nele na segunda
 * @param buffers bancos da camada; lê projecao e os pesos
 * @param tokens tokens do lançamento
 * @param grupo cabeça K do grupo, uniforme
 * @param conv_ent histórico da conv de entrada [canal][3]
 * @param conv_sai histórico da conv de saída, distinto da entrada
 * @param lds rascunho do grupo
 * @param inicio primeiro token da faixa no bloco de projeção
 * @param inicioHistorico posição do histórico antigo no anel
 * @return void
 * @throws Não lança.
 * @llmdoc A via x cuida dos canais x de q, de k e do v de cada cabeça V: conv, SiLU, sigmoides e a sua parcela das normas,
 *   na wave x/32 e na lane x%32 da referência. q e k vão para bancoQKGDN na ordem em que os SGPR os leem. O lote L + 1 é
 *   preparado durante o lote L das waves de colunas, com as cargas do L + 2 já pedidas. No começo de cada lote estas waves
 *   trazem ao cache escalar as linhas de q e k dele, com destino nulo. Num lote parcial os históricos voltam ao token n − 1.
 */
template <bool PROJECAO_BLOCADA, bool EXTREMOS_FUNDIDOS>
__device__ __forceinline__ void preparar_grupo_gdn(const BuffersGDN& buffers, uint32_t tokens, int grupo,
    const float* __restrict__ conv_ent, float* __restrict__ conv_sai, LDSColunasGDN& lds, uint32_t inicio, uint32_t inicioHistorico) {
    using f3_gdn::DIM;
    using f3_gdn::ONDA;
    constexpr int HIST = f3_gdn::HIST;
    constexpr int CANAIS = 2 + CABECAS_POR_GRUPO_GDN;   // q, k e o v de cada cabeça
    const f3_gdn::ParametrosGDN& p = buffers.pesos;
    const float* __restrict__ const proj = buffers.projecao;
    const int x = int(threadIdx.x) - THREADS_COLUNAS_GDN;
    const int onda = int(__builtin_amdgcn_readfirstlane(x / ONDA));
    int bases[CANAIS];
#pragma unroll
    for (int c = 0; c < CANAIS; ++c)
        bases[c] = c < 2 ? c * f3_gdn::DK + grupo * DIM : 2 * f3_gdn::DK + (grupo * CABECAS_POR_GRUPO_GDN + c - 2) * DIM;
    float hist[CANAIS][HIST], wc[CANAIS][4];
#pragma unroll
    for (int c = 0; c < CANAIS; ++c) {
#pragma unroll
        for (int i = 0; i < HIST; ++i)
            hist[c][i] = EXTREMOS_FUNDIDOS && inicio == 0 ?
                buffers.anel_conv[f3_gdn::indice_anel_conv(bases[c] + x, int(inicioHistorico) + i)] : conv_ent[size_t(bases[c] + x) * HIST + i];
        const float4 w4 = *reinterpret_cast<const float4*>(p.conv + size_t(bases[c] + x) * 4);
        wc[c][0] = w4.x; wc[c][1] = w4.y; wc[c][2] = w4.z; wc[c][3] = w4.w;
    }
    // Portas: a lane via é o token via % LOTE_GDN da cabeça via / LOTE_GDN; a wave 0 faz e^g e a wave 1, β.
    static_assert(CABECAS_POR_GRUPO_GDN * LOTE_GDN <= ONDA, "the gates of a group must fit in one wave");
    const int cabecaPortas = x % ONDA / LOTE_GDN < CABECAS_POR_GRUPO_GDN ? x % ONDA / LOTE_GDN : CABECAS_POR_GRUPO_GDN - 1;
    const int hPortas = grupo * CABECAS_POR_GRUPO_GDN + cabecaPortas;
    const float decaimento_base = -__expf(p.alog[hPortas]);
    const float dtb = p.dtb[hPortas];

    /** Valores crus de um lote: os canais da via e a entrada da sua porta (a na wave 0, b na wave 1). */
    struct Carga {
        CanalCruGDN canais[CANAIS];
        float porta;
    };
    /**
     * Pede os valores crus de um lote.
     * @param c saída: cargas do lote
     * @param lote índice do lote
     * @return void
     * @throws Não lança.
     * @llmdoc Só pede; a espera fica no preparo do lote.
     */
    const auto pedir = [&](Carga& c, uint32_t lote) __attribute__((always_inline)) {
        const uint32_t primeiro = inicio + lote * LOTE_GDN;
        const int n = tokens_do_lote_gdn(lote, tokens);
        pedir_canais_gdn<PROJECAO_BLOCADA>(proj, primeiro, n, x, bases, c.canais);
        c.porta = 0.f;
        if (onda < 2) {
            const int tt = int(renovar_deslocamento_GDN(uint32_t(x), primeiro)) % LOTE_GDN;
            const uint32_t token = primeiro + uint32_t(tt < n ? tt : n - 1);
            const uint32_t canal = uint32_t((onda == 0 ? LINHA_A_PRODUCAO : LINHA_B_PRODUCAO) + hPortas);
            c.porta = proj[PROJECAO_BLOCADA ? prefill_denso::posicao_projecao_GDN_blocada(token, canal, uint32_t(f3_gdn::LINHAS_IN)) :
                                              size_t(token) * f3_gdn::LINHAS_IN + canal];
        }
    };
    /**
     * Calcula um lote e o entrega às waves de colunas.
     * @param c cargas do lote
     * @param lote índice do lote
     * @return void
     * @throws Não lança.
     * @llmdoc Slot lote & 1 da LDS e ranhura lote % RANHURAS_QK_GDN de bancoQKGDN.
     */
    const auto preparar = [&](const Carga& c, uint32_t lote) __attribute__((always_inline)) {
        const int slot = int(lote & 1);
        const int n = tokens_do_lote_gdn(lote, tokens);
        const int xLote = int(renovar_deslocamento_GDN(uint32_t(x), lote));
        const int via = xLote % ONDA;
        const uint32_t deslocamentoBanco = uint32_t(4 * via + onda) * uint32_t(sizeof(float));
        ByteGlobalGDN* const banco = prender_endereco_SGPR_GDN((ByteGlobalGDN*)&bancoQKGDN[grupo][lote % RANHURAS_QK_GDN][0][0]);
        /**
         * Convolui um canal pelos tokens do lote e anda o seu histórico.
         * @param f canal: 0 = q, 1 = k, 2 em diante = v de cada cabeça
         * @param s saída: pré-ativação por token
         * @return void
         * @throws Não lança.
         * @llmdoc s = h0·w0, depois fma de h1, h2 e do novo. Num lote parcial o histórico volta ao token n − 1.
         */
        const auto convoluir = [&](int f, float (&s)[LOTE_GDN]) __attribute__((always_inline)) {
            float fila[HIST + LOTE_GDN], bruto[LOTE_GDN];
            tirar_canal_gdn(c.canais[f], bruto);
#pragma unroll
            for (int i = 0; i < HIST + LOTE_GDN; ++i) fila[i] = i < HIST ? hist[f][i] : bruto[i - HIST];
#pragma unroll
            for (int tt = 0; tt < LOTE_GDN; ++tt) {
                s[tt] = fila[tt] * wc[f][0];
                s[tt] = __builtin_fmaf(fila[tt + 1], wc[f][1], s[tt]);
                s[tt] = __builtin_fmaf(fila[tt + 2], wc[f][2], s[tt]);
                s[tt] = __builtin_fmaf(fila[tt + 3], wc[f][3], s[tt]);
            }
#pragma unroll
            for (int i = 0; i < HIST; ++i) hist[f][i] = fila[LOTE_GDN + i];
            if (n < LOTE_GDN) {
#pragma unroll
                for (int m = 1; m < LOTE_GDN; ++m) {
                    if (n != m) continue;
#pragma unroll
                    for (int i = 0; i < HIST; ++i) hist[f][i] = fila[m + i];
                }
            }
        };
        float pre[2 * LOTE_GDN], inverso[2 * LOTE_GDN];
        convoluir(0, reinterpret_cast<float (&)[LOTE_GDN]>(pre[0]));
        convoluir(1, reinterpret_cast<float (&)[LOTE_GDN]>(pre[LOTE_GDN]));
        inverter_logisticas_gdn(pre, inverso);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            float quadrados[LOTE_GDN];
#pragma unroll
            for (int tt = 0; tt < LOTE_GDN; ++tt) {
                const float valor = pre[f * LOTE_GDN + tt] * inverso[f * LOTE_GDN + tt];
                *(FloatGravadoGDN*)(banco + deslocamentoBanco + (tt * FLOATS_QK_TOKEN_GDN + f * DIM) * sizeof(float)) = valor;
                quadrados[tt] = fixar_arredondado(valor * valor);
            }
            const float soma = somar_ondas_gdn(quadrados);
            if (via < LOTE_GDN) lds.normas[slot][via][f][onda] = soma;
        }
        if (onda < 2 && via < CABECAS_POR_GRUPO_GDN * LOTE_GDN && via % LOTE_GDN < n) {
            const float bruto = prender_carga_gdn(c.porta);
            lds.portas[slot][via / LOTE_GDN][via % LOTE_GDN][onda] =
                onda == 0 ? __expf(decaimento_base * f3_gdn::softplus(bruto + dtb)) : f3_gdn::sigmoide(bruto);
        }
#pragma unroll
        for (int v = 0; v < CABECAS_POR_GRUPO_GDN; ++v) {
            float soma[LOTE_GDN], sigmoide[LOTE_GDN];
            convoluir(2 + v, soma);
            inverter_logisticas_gdn(soma, sigmoide);
#pragma unroll
            for (int metade = 0; metade < 2; ++metade) {
                const int m = 4 * metade;
                *reinterpret_cast<Tupla4GDN*>(&lds.colunas[slot][v][xLote][0][m]) = Tupla4GDN{soma[m], soma[m + 1], soma[m + 2], soma[m + 3]};
                *reinterpret_cast<Tupla4GDN*>(&lds.colunas[slot][v][xLote][1][m]) =
                    Tupla4GDN{sigmoide[m], sigmoide[m + 1], sigmoide[m + 2], sigmoide[m + 3]};
            }
        }
    };

    const uint32_t lotes = (tokens + LOTE_GDN - 1) / LOTE_GDN;
    Carga seguinte;
    pedir(seguinte, 0);
    // O lançamento anterior pode ter deixado estas ranhuras nos caches; a primeira leitura só vem depois da barreira.
    asm volatile("s_dcache_inv\n\tbuffer_gl1_inv" ::: "memory");
#pragma unroll 1
    for (uint32_t lote = 0; lote <= lotes; ++lote) {
        // Aqui as waves de colunas estão no lote − 1, cujas linhas de q e k esta wave traz ao cache escalar.
        if (lote) {
            if (onda == 0 && (lote - 1) % (RANHURAS_QK_GDN - 2) == 0) asm volatile("s_dcache_inv\n\tbuffer_gl1_inv" ::: "memory");
            const float* const linhasOnda = &bancoQKGDN[grupo][(lote - 1) % RANHURAS_QK_GDN][0][16 * onda];
            asm volatile(".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
                         "s_load_b32 null, %0, 256*\\i\n.endr" :: "s"(linhasOnda) : "memory");
        }
        if (lote < lotes) {
            const Carga corrente = seguinte;
            if (lote + 1 < lotes) pedir(seguinte, lote + 1);
            preparar(corrente, lote);
        }
        sincronizar_colunas_gdn<true>();
    }
    const bool gravarProducao = EXTREMOS_FUNDIDOS && inicio != 0;
#pragma unroll
    for (int c = 0; c < CANAIS; ++c)
#pragma unroll
        for (int i = 0; i < HIST; ++i) {
            if (gravarProducao) buffers.anel_conv[f3_gdn::indice_anel_conv(bases[c] + x, int(inicioHistorico) + 3 + i)] = hist[c][i];
            else conv_sai[size_t(bases[c] + x) * HIST + i] = hist[c][i];
        }
}

/**
 * Recorrência delta de uma cabeça V para os tokens de um lançamento, com uma via por coluna V.
 * @tparam PROJECAO_BLOCADA lê a projeção pela bijeção do produtor
 * @tparam EXTREMOS_FUNDIDOS lê o estado de produção na primeira faixa e escreve nele na segunda
 * @param buffers bancos da camada
 * @param tokens tokens do lançamento
 * @param grupo cabeça K do grupo, uniforme
 * @param lds rascunho do grupo
 * @param inicio primeiro token da faixa no bloco
 * @return void
 * @throws Não lança.
 * @llmdoc A via cuida de uma coluna da sua cabeça: estado, saída e a sua parcela da norma, na wave e na lane da referência.
 *   Por lote: pede a porta de saída z do lote; tira da LDS o preparo do corrente e o fator RMS do anterior e grava a saída
 *   do anterior; avança os tokens; uma barreira. Os grupos das normas são somados de 0 na ordem dos grupos.
 */
template <bool PROJECAO_BLOCADA, bool EXTREMOS_FUNDIDOS>
__device__ __forceinline__ void recorrer_cabeca_colunas(const BuffersGDN& buffers, uint32_t tokens, int grupo, LDSColunasGDN& lds,
                                                        uint32_t inicio) {
    using f3_gdn::DIM;
    using f3_gdn::ONDA;
    constexpr float EPS_RMS = 1e-6f;
    const int cabeca = int(__builtin_amdgcn_readfirstlane(int(threadIdx.x) / DIM));
    const int x = int(threadIdx.x) % DIM;
    const int onda = int(__builtin_amdgcn_readfirstlane(x / ONDA));
    const int h = grupo * CABECAS_POR_GRUPO_GDN + cabeca;
    const bool lerCheckpoint = EXTREMOS_FUNDIDOS && inicio == 0;
    const float* estadoLido = lerCheckpoint ? buffers.checkpoint + (size_t(h) * 4 + onda) * DIM * 32 + x % ONDA :
                                              buffers.estado_plano + size_t(h) * DIM * DIM + x;
    const uint32_t passoLido = lerCheckpoint ? 32 : DIM;
    Tupla32GDN S[4];
#pragma unroll
    for (int linha = 0; linha < DIM; ++linha) {
        const int posicao = 4 * (linha % 32) + linha / 32;
        S[posicao / 32][posicao % 32] = estadoLido[size_t(linha) * passoLido];
    }
    const float normw = buffers.pesos.normw[x];
    const int baseZ[1] = {f3_gdn::LINHA_Z + h * DIM};
    uint16_t* const saida = buffers.saida + size_t(inicio) * f3_gdn::DV + h * DIM;

    CanalCruGDN z[1];
    float saidaO[LOTE_GDN];
    /**
     * Grava a saída BF16 de um lote já avançado.
     * @param lote índice do lote
     * @param n tokens do lote
     * @return void
     * @throws Não lança.
     * @llmdoc Cada lane calcula o fator RMS de um token, rsqrt(fma(0 + Σ_grupo Σo², 1/128, eps)), e o readlane o entrega às
     *   outras; saída = o·fator·w·sigmoide(z).
     */
    const auto publicar = [&](uint32_t lote, int n) __attribute__((always_inline)) {
        const int xLote = int(renovar_deslocamento_GDN(uint32_t(x), lote));
        float soma = 0.f, bruto[LOTE_GDN], sigmoideZ[LOTE_GDN];
#pragma unroll
        for (int g = 0; g < ONDAS_GDN; ++g) soma += lds.normasSaida[lote & 1][cabeca][xLote % LOTE_GDN][g];
        const int fatores = __float_as_int(rsqrtf(__builtin_fmaf(soma, 1.f / DIM, EPS_RMS)));
        tirar_canal_gdn(z[0], bruto);
        inverter_logisticas_gdn(bruto, sigmoideZ);
        const uint32_t deslocamento = uint32_t(xLote) * uint32_t(sizeof(uint16_t));
        ByteGlobalGDN* const linhaSaida = prender_endereco_SGPR_GDN((ByteGlobalGDN*)(saida + size_t(lote) * LOTE_GDN * f3_gdn::DV));
#pragma unroll
        for (int tt = 0; tt < LOTE_GDN; ++tt) {
            if (tt >= n) break;
            const float fator = __int_as_float(__builtin_amdgcn_readlane(fatores, tt));
            *(MeioGravadoGDN*)(linhaSaida + deslocamento + size_t(tt) * f3_gdn::DV * sizeof(uint16_t)) =
                f3_gdn::f32_para_bf16(saidaO[tt] * fator * normw * sigmoideZ[tt]);
        }
    };

    const uint32_t lotes = (tokens + LOTE_GDN - 1) / LOTE_GDN;
    // O preparo tem folga até a barreira: no mesmo SIMD, as waves de colunas emitem primeiro.
    asm volatile("s_setprio 3");
    asm volatile("s_dcache_inv\n\tbuffer_gl1_inv" ::: "memory");
    sincronizar_colunas_gdn<false>();
#pragma unroll 1
    for (uint32_t lote = 0; lote < lotes; ++lote) {
        const int slot = int(lote & 1);
        const int n = tokens_do_lote_gdn(lote, tokens);
        const int xLote = int(renovar_deslocamento_GDN(uint32_t(x), lote));
        // As leituras da LDS saem antes de qualquer conta, para não haver espera entre elas.
        const auto& coluna = lds.colunas[slot][cabeca][xLote];
        const Tupla4GDN soma0 = *reinterpret_cast<const Tupla4GDN*>(&coluna[0][0]), soma1 = *reinterpret_cast<const Tupla4GDN*>(&coluna[0][4]);
        const Tupla4GDN sig0 = *reinterpret_cast<const Tupla4GDN*>(&coluna[1][0]), sig1 = *reinterpret_cast<const Tupla4GDN*>(&coluna[1][4]);
        const int tokenEscala = xLote % LOTE_GDN;
        const int ehQ = (xLote / LOTE_GDN) % 2;
        float norma = 0.f;
#pragma unroll
        for (int g = 0; g < ONDAS_GDN; ++g) norma += lds.normas[slot][tokenEscala][1 - ehQ][g];
        EscalasLoteGDN e;
        e.decai = lds.portas[slot][cabeca][tokenEscala][0];
        e.beta = lds.portas[slot][cabeca][tokenEscala][1];
        e.escalaK = dividir_escala_gdn(ehQ ? 0.08838834764831845f : 1.f, sqrtf(norma + 1e-6f));   // 1/sqrt(128) em q
        e.escalaQ = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(e.escalaK), 0x160 + LOTE_GDN, 0xf, 0xf, false));
        if (lote) publicar(lote - 1, LOTE_GDN);
        pedir_canais_gdn<PROJECAO_BLOCADA>(buffers.projecao, inicio + lote * LOTE_GDN, n, x, baseZ, z);
        Tupla8GDN somaV = __builtin_shufflevector(soma0, soma1, 0, 1, 2, 3, 4, 5, 6, 7);
        const Tupla8GDN sigmoideV = __builtin_shufflevector(sig0, sig1, 0, 1, 2, 3, 4, 5, 6, 7);
        avancar_lote_colunas_gdn(S, somaV, sigmoideV, e, &bancoQKGDN[grupo][lote % RANHURAS_QK_GDN][0][0], uint32_t(n));
        float quadrados[LOTE_GDN];
#pragma unroll
        for (int tt = 0; tt < LOTE_GDN; ++tt) {
            saidaO[tt] = somaV[tt] * __int_as_float(__builtin_amdgcn_readlane(__float_as_int(e.escalaQ), tt));
            quadrados[tt] = fixar_arredondado(saidaO[tt] * saidaO[tt]);
        }
        const float soma = somar_ondas_gdn(quadrados);
        const int via = int(renovar_deslocamento_GDN(uint32_t(x), lote)) % ONDA;
        if (via < LOTE_GDN) lds.normasSaida[slot][cabeca][via][onda] = soma;
        sincronizar_colunas_gdn<false>();
    }
    if (lotes) publicar(lotes - 1, tokens_do_lote_gdn(lotes - 1, tokens));
    const bool gravarProducao = EXTREMOS_FUNDIDOS && inicio != 0;
    // Os endereços das gravações finais só nascem aqui, para não ocuparem registradores durante os lotes.
    const int xFinal = int(renovar_deslocamento_GDN(uint32_t(x), tokens));
    float* estadoGravado = gravarProducao ? buffers.checkpoint + (size_t(h) * 4 + onda) * DIM * 32 + xFinal % ONDA :
                                            buffers.estado_plano + size_t(h) * DIM * DIM + xFinal;
    const uint32_t passoGravado = gravarProducao ? 32 : DIM;
#pragma unroll
    for (int linha = 0; linha < DIM; ++linha) {
        const int posicao = 4 * (linha % 32) + linha / 32;
        estadoGravado[size_t(linha) * passoGravado] = S[posicao / 32][posicao % 32];
    }
}

/**
 * Corpo de um grupo: as waves de colunas de cada cabeça V e as de preparo da cabeça K.
 * @tparam PROJECAO_BLOCADA lê a projeção pela bijeção do produtor
 * @tparam EXTREMOS_FUNDIDOS lê os bancos de produção na primeira faixa e escreve neles na segunda
 * @param buffers bancos da camada
 * @param grupo cabeça K do grupo, uniforme
 * @param entrada histórico plano de entrada
 * @param saida histórico plano de saída, distinto da entrada
 * @param inicio primeiro token da faixa no bloco
 * @param tokens tokens da faixa
 * @param lds rascunho do grupo
 * @param inicioHistorico posição do histórico antigo no anel, usada nos extremos fundidos
 * @return void
 * @throws Não lança.
 * @llmdoc Os dois papéis passam pelas mesmas lotes + 1 barreiras: a primeira entrega o lote 0 e cada uma das outras encerra um
 *   lote das colunas e entrega o seguinte.
 */
template <bool PROJECAO_BLOCADA, bool EXTREMOS_FUNDIDOS>
__device__ __forceinline__ void recorrer_grupo_gdn(const BuffersGDN& buffers, int grupo, const float* __restrict__ entrada,
    float* __restrict__ saida, uint32_t inicio, uint32_t tokens, LDSColunasGDN& lds, uint32_t inicioHistorico = 0) {
    if (__builtin_amdgcn_readfirstlane(int(threadIdx.x)) < THREADS_COLUNAS_GDN)
        recorrer_cabeca_colunas<PROJECAO_BLOCADA, EXTREMOS_FUNDIDOS>(buffers, tokens, grupo, lds, inicio);
    else
        preparar_grupo_gdn<PROJECAO_BLOCADA, EXTREMOS_FUNDIDOS>(buffers, tokens, grupo, entrada, saida, lds, inicio, inicioHistorico);
}

/**
 * Executa a recorrência das cabeças de um grupo para uma faixa contígua de tokens do bloco.
 * @param buffers ponteiros da camada; lê projecao (produção) e grava saida
 * @param entrada histórico plano de entrada
 * @param saida histórico plano de saída, distinto da entrada
 * @param inicio primeira linha da faixa no bloco
 * @param tokens tokens da faixa (1 ou mais)
 * @return void
 * @throws Nenhuma exceção no device; lançamento conferido pelo executor.
 * @llmdoc Grade de GRUPOS_GDN grupos com THREADS_GDN threads.
 */
static __global__ void __launch_bounds__(THREADS_GDN)
recorrer_gdn_bloco(BuffersGDN buffers, const float* entrada, float* saida, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSColunasGDN rascunho;
    recorrer_grupo_gdn<false, false>(buffers, int(blockIdx.x), entrada, saida, inicio, tokens, rascunho);
}

/**
 * Executa a mesma recorrência para uma faixa da projeção F32 blocada do prefill integral.
 * @param buffers bancos originais; a projeção conserva a base completa do bloco.
 * @param entrada histórico plano de entrada.
 * @param saida histórico plano de saída.
 * @param inicio primeiro token da faixa, local do bloco completo de projeção.
 * @param tokens quantidade de tokens da faixa.
 * @return Nada.
 * @throws Nenhuma exceção no device; o executor confere o lançamento original.
 * @llmdoc Mesma grade, LDS, threads e programa FP do leitor linear. A especialização muda somente
 *   as cargas cruas: a bijeção recebe o token do bloco inteiro.
 */
static __global__ void __launch_bounds__(THREADS_GDN)
recorrer_gdn_bloco_blocado(BuffersGDN buffers, const float* entrada, float* saida, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSColunasGDN rascunho;
    recorrer_grupo_gdn<true, false>(buffers, int(blockIdx.x), entrada, saida, inicio, tokens, rascunho);
}

/** CTAs do lançamento compactado: 5/4 dos grupos, uma por WGP do gfx1151. */
inline constexpr uint32_t CTAS_COMPACTADAS_GDN = (uint32_t(GRUPOS_GDN) * 5u) / 4u;
/** WGP_ID (HW_ID1[13:10], dentro do SA) dos WGPs liberados: o último de cada um dos 4 SAs do gfx1151. */
inline constexpr uint32_t WGP_LIVRE_GDN = 4;
/** No máximo estas CTAs saem sem grupo, deixando exatamente GRUPOS_GDN tomadoras. */
inline constexpr uint32_t CTAS_LIVRES_GDN = CTAS_COMPACTADAS_GDN - uint32_t(GRUPOS_GDN);
/** Valor de grupo que manda a CTA sair sem trabalho. */
inline constexpr uint32_t SEM_GRUPO_GDN = 0xffffffffu;
static_assert(GRUPOS_GDN % 4 == 0, "the K heads must split into 4 SAs for the compacted recurrence");

/**
 * Bilhete das CTAs do lançamento compactado em andamento.
 * @llmdoc Palavra baixa: CTAs ocupadas que já chegaram; palavra alta: CTAs de WGP livre que já chegaram. Começa em
 *   zero (carga do módulo) e volta a zero pela última CTA de cada lançamento (a que vê todas as outras chegadas antes da sua),
 *   então não precisa de zeragem nem de base entre lançamentos. Só um lançamento compactado por vez lê e grava esta
 *   palavra: os dois do recorte têm bit de barreira e ficam no mesmo fluxo.
 */
static __device__ uint64_t bilheteCompactadoGDN = 0;

/**
 * Sorteia o grupo de uma CTA do lançamento compactado, uma vez por CTA (thread 0).
 * @param livre verdadeiro se a CTA está num WGP escolhido para ficar livre.
 * @return Grupo em [0, GRUPOS_GDN) ou SEM_GRUPO_GDN.
 * @throws Não lança.
 * @llmdoc Um atômico de agente de 64 bits por CTA: a ocupada soma 1 à palavra baixa e a livre soma 1 à alta. A
 *   ocupada com o = ocupadas anteriores pega o grupo o se o < G = GRUPOS_GDN. A livre com l = livres anteriores sai se
 *   l < F = CTAS_LIVRES_GDN; daí em diante, pega o grupo G − 1 − (l − F). Com O + L = G + F no fim do lançamento, as
 *   ocupadas cobrem [0, min(O, G)) e as livres excedentes cobrem [G − max(L − F, 0), G), que é [O, G) quando L > F:
 *   as duas faixas particionam [0, G), cada grupo com exatamente um dono, qualquer que seja a classe de cada CTA.
 *   Nenhuma CTA espera outra, então não há impasse com qualquer número de CTAs residentes ao mesmo tempo. A CTA
 *   que vê todas as outras chegadas antes da sua é a última e devolve o bilhete a zero.
 *   O atômico e a devolução vão em assembly sem volatile e sem efeito de memória declarado: o compilador trata
 *   chamada de assembly volatile (r2) e atômico em C++ (r1) como gravação em qualquer endereço, e com isso a análise
 *   de cargas não sobrescritas (noclobber) do AMDGPU deixava de valer para os pesos por cabeça, que trocavam s_load
 *   por global_load e mudavam o laço de lotes. Sem volatile, cada bloco só sobrevive porque o valor devolvido é
 *   usado: a soma decide o grupo, e a devolução devolve o valor antigo do bilhete, do qual a última CTA tira de
 *   novo o seu valor anterior (anterior = devolvido − incremento, igual porque todas as CTAs já chegaram e o lançamento
 *   seguinte, com bit de barreira, ainda não começou). Os dois blocos ficam dentro do ramo da thread 0 porque
 *   chamada de assembly não é especulável. Nada mais no kernel lê ou grava o bilhete, então esconder do compilador
 *   esse efeito não muda nenhuma outra leitura; o s_waitcnt vmcnt(0) dentro de cada bloco garante o valor devolvido
 *   antes do uso. Escopo: os atômicos globais do gfx11 operam no L2, comum a todo o agente.
 */
__device__ __forceinline__ uint32_t sortear_grupo_compactado_gdn(bool livre) {
    uint64_t anterior;
    const uint64_t incremento = livre ? (uint64_t(1) << 32) : uint64_t(1);
    asm("global_atomic_add_u64 %0, %1, %2, off glc\n\ts_waitcnt vmcnt(0)"
        : "=&v"(anterior) : "v"(&bilheteCompactadoGDN), "v"(incremento));
    if (uint32_t(anterior) + uint32_t(anterior >> 32) == CTAS_COMPACTADAS_GDN - 1) {
        uint64_t devolvido;
        asm("global_atomic_swap_b64 %0, %1, %2, off glc\n\ts_waitcnt vmcnt(0)"
            : "=&v"(devolvido) : "v"(&bilheteCompactadoGDN), "v"(uint64_t(0)));
        anterior = devolvido - incremento;
    }
    const uint32_t ocupadasAntes = uint32_t(anterior), livresAntes = uint32_t(anterior >> 32);
    if (!livre) return ocupadasAntes < uint32_t(GRUPOS_GDN) ? ocupadasAntes : SEM_GRUPO_GDN;
    if (livresAntes < CTAS_LIVRES_GDN) return SEM_GRUPO_GDN;
    return uint32_t(GRUPOS_GDN) - 1u - (livresAntes - CTAS_LIVRES_GDN);
}

/**
 * Corpo do lançamento compactado: sorteio do grupo e a mesma recorrência dos extremos sobrepostos.
 * @param buffers bancos de produção e temporários da camada.
 * @param inicioHistorico posição do histórico antigo no anel.
 * @param inicio primeira linha local: zero na primeira faixa, 1024 na segunda.
 * @param tokens linhas da faixa (1024).
 * @param lds rascunho da recorrência, reaproveitado no prólogo para entregar o grupo sorteado às ondas.
 * @return Nada.
 * @throws Nenhuma exceção no dispositivo.
 * @llmdoc A thread 0 lê HW_ID1 (WGP_ID nos bits 13:10; s_getreg em assembly sem volatile, pelo mesmo motivo do
 *   sorteio), decide se a CTA está num WGP livre, sorteia o grupo e o grava na primeira palavra do rascunho; uma barreira o entrega, readfirstlane o deixa uniforme (SGPR, como
 *   blockIdx.x nos kernels sem compactação) e outra barreira separa essa leitura da primeira gravação da recorrência na mesma
 *   palavra. Sem grupo, a CTA inteira sai. HW_ID1 só decide a classe da CTA, ou seja, só o tempo: a partição dos
 *   grupos é a de sortear_grupo_compactado_gdn para qualquer valor lido. A LDS é a dos kernels sem compactação.
 */
__device__ __forceinline__ void recorrer_compactado_gdn(const BuffersGDN& buffers, uint32_t inicioHistorico,
    uint32_t inicio, uint32_t tokens, LDSColunasGDN& lds) {
    uint32_t* const entrega = reinterpret_cast<uint32_t*>(&lds);
    if (threadIdx.x == 0) {
        uint32_t idHW;
        asm("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(idHW));
        const uint32_t grupo = sortear_grupo_compactado_gdn(((idHW >> 10) & 15u) == WGP_LIVRE_GDN);
        entrega[0] = grupo;
    }
    __syncthreads();
    const uint32_t grupo = __builtin_amdgcn_readfirstlane(entrega[0]);
    __syncthreads();
    if (grupo == SEM_GRUPO_GDN) return;
    const bool primeiraFaixa = inicio == 0;
    recorrer_grupo_gdn<true, true>(buffers, int(grupo), primeiraFaixa ? buffers.historico_a : buffers.historico_b,
        primeiraFaixa ? buffers.historico_b : buffers.historico_a, inicio, tokens, lds, inicioHistorico);
}

/**
 * Executa uma das duas faixas dos extremos sobrepostos com CTAS_COMPACTADAS_GDN CTAs e os grupos tomados por bilhete.
 * @param buffers bancos de produção e temporários da camada.
 * @param inicioHistorico posição do histórico antigo no anel.
 * @param inicio primeira linha local: zero na primeira faixa, 1024 na segunda.
 * @param tokens linhas da faixa (1024).
 * @return Nada.
 * @throws Nenhuma exceção no dispositivo; o executor confere o lançamento.
 * @llmdoc Grade CTAS_COMPACTADAS_GDN, com THREADS_GDN threads. Cada grupo roda recorrer_grupo_gdn<true, true>: a primeira faixa lê checkpoint/anel e grava o plano e
 *   historico_b; a segunda lê esses temporários e grava checkpoint/anel. Bilhete atômico só para escalonar dentro do kernel;
 *   o programa continua estático (mesmos lançamentos, na mesma ordem, com grade fixa).
 */
static __global__ void __launch_bounds__(THREADS_GDN)
recorrer_gdn_bloco_extremos_compactados(BuffersGDN buffers, uint32_t inicioHistorico, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSColunasGDN rascunho;
    recorrer_compactado_gdn(buffers, inicioHistorico, inicio, tokens, rascunho);
}

/**
 * Publica checkpoint e últimos três valores da conv após todos os tokens.
 * @param buffers ponteiros da camada
 * @param historico histórico final privado
 * @param controle controle que ainda delimita o estado anterior
 * @return void
 * @throws Nenhuma exceção no device; lançamento conferido pelo executor.
 * @llmdoc Escritas da conv em p+3+i, como modo 2 de produção. O controle fica
 *   sob responsabilidade do executor e só pode avançar após conclusão da GPU.
 */
static __global__ void exportar_estado_gdn(BuffersGDN buffers, const float* historico,
                                          ControleGDN controle) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < ESTADO_ELEMENTOS_GDN) {
        const size_t h = i / (dimensoes_modelo::GDN_DIM_CABECA * dimensoes_modelo::GDN_DIM_CABECA),
                     k = (i / dimensoes_modelo::GDN_DIM_CABECA) % dimensoes_modelo::GDN_DIM_CABECA,
                     v = i % dimensoes_modelo::GDN_DIM_CABECA;
        buffers.checkpoint[(((h * 4 + v / 32) * dimensoes_modelo::GDN_DIM_CABECA + k) * 32 + v % 32)] =
            buffers.estado_plano[i];
    }
    if (i < HISTORICO_ELEMENTOS_GDN)
        buffers.anel_conv[f3_gdn::indice_anel_conv(int(i / 3), controle.historico + 3 + int(i % 3))] = historico[i];
}

} // namespace megakernel::prefill_recorrencias
namespace megakernel::prefill_recorrencias {

/**
 * Propaga erro imediato do HIP sem sincronizar a execução.
 * @param erro retorno do lançamento
 * @return void
 * @throws std::runtime_error erro HIP
 * @llmdoc A conclusão assíncrona continua sob responsabilidade do executor.
 */
inline void conferir_lancamento_gdn(hipError_t erro) {
    if (erro != hipSuccess)
        throw std::runtime_error(std::string("GDN block: ") + hipGetErrorString(erro));
}

/**
 * Lançador HOST da primeira metade da projeção de saída, chamado entre as duas metades da recorrência.
 * @llmdoc lancar recebe o contexto do executor, a
 *   primeira linha e a quantidade de linhas; deve enfileirar no mesmo fluxo um GEMM sem bit de
 *   barreira (hipExtAnyOrderLaunch), para que ele rode junto com a segunda metade da recorrência.
 *   Com lancar nulo, executar_gdn_bloco segue a rota sem sobreposição.
 */
struct SobreposicaoSaidaGDN {
    void (*lancar)(void* contexto, uint32_t inicio, uint32_t tokens) = nullptr;  ///< enfileira as linhas já publicadas
    void* contexto = nullptr;                                                     ///< dono do executor, não possuído
    /// Enfileira, sem barreira, a segunda metade da entrada GDN; não nulo
    /// só quando o executor lançou apenas a primeira metade antes de executar_gdn_bloco.
    void (*lancarEntrada)(void* contexto, uint32_t inicio, uint32_t tokens) = nullptr;
    void* contextoEntrada = nullptr;                                              ///< dono do executor, não possuído
};

/**
 * Ponto de corte da recorrência e da projeção de saída sobrepostas.
 * @param tokens tokens do bloco.
 * @return primeira linha da segunda metade (múltipla de 128), ou 0 quando o bloco não admite a sobreposição.
 * @throws Não lança.
 * @llmdoc Admite qualquer bloco com tokens >= 256: a primeira metade `((tokens / 2) / 128) * 128` fica múltipla
 *   de 128 (ladrilho do GEMM de saída sobreposto): 1024 em M = 2048 e 896 em M = 1841 (segunda metade = 945).
 */
inline uint32_t metade_sobreposicao_saida_gdn(uint32_t tokens) {
    const uint32_t metade = ((tokens / 2u) / 128u) * 128u;
    return (tokens >= 256u && metade >= 128u && tokens - metade >= 128u) ? metade : 0u;
}

/**
 * Enfileira a recorrência inteira da camada após a projeção densa grande.
 * @param contrato forma externa e orçamento
 * @param buffers estados/temporários privados e projeção externa
 * @param controle controle somente dos registros aceitos
 * @param capacidade capacidade do anel ReplaySSM
 * @param fluxo stream exclusivo da camada
 * @return quantidade de kernels enfileirados
 * @throws std::invalid_argument ligação ou controle inválidos antes do primeiro kernel
 * @throws std::runtime_error erro HIP imediato; não publicar controle
 * @llmdoc O executor enfileira o out_proj grande depois desta função no mesmo
 *   stream e publica controle_gdn_final somente após conclusão. A
 *   recorrência é um lançamento para o bloco inteiro.
 *   Não toca pesos densos, não aloca e não sincroniza a CPU.
 *   Com sobreposicao.lancar não nulo (metade_sobreposicao_saida_gdn não nula), a recorrência vira
 *   dois lançamentos [0, H) e [H, tokens) e sobreposicao.lancar(0, H) é chamado logo depois do segundo,
 *   antes da exportação. O segundo lançamento tem bit de barreira, então só começa depois do primeiro
 *   terminar; o GEMM sem barreira só é processado depois do segundo começar (despacho em ordem), logo
 *   depois de as linhas [0, H) da saída estarem completas. A exportação com barreira espera os dois.
 *   Com sobreposicao.lancarEntrada não nulo (o executor já lançou só a
 *   primeira metade da entrada), o recorte dos extremos fundidos vira: faixa 0 compactada (barreira), segunda
 *   metade da entrada sem barreira, faixa 1 compactada (barreira, espera as duas anteriores) e a primeira metade da
 *   saída sem barreira. O recorte exige projeção blocada, saída sobreposta e nenhum registro vivo; fora dele, lancarEntrada não nulo é recusado por exceção antes de qualquer
 *   lançamento, para nenhuma metade da entrada ficar sem lançar.
 * @param sobreposicao lançador da primeira metade da projeção de saída e, no recorte compactado, da segunda metade
 *   da entrada.
 */
inline uint32_t executar_gdn_bloco(const ContratoBloco& contrato, BuffersGDN buffers,
                                  ControleGDN controle, uint32_t capacidade, hipStream_t fluxo,
                                  SobreposicaoSaidaGDN sobreposicao) {
    (void)controle_gdn_final(controle, capacidade);
    if (!contrato.tokens || contrato.tokens > 32768 || !contrato.janela || contrato.janela > JANELA_MAXIMA_BLOCO ||
        !buffers.projecao || !buffers.pesos.conv || !buffers.pesos.alog || !buffers.pesos.dtb ||
        !buffers.pesos.normw || !buffers.checkpoint || !buffers.anel_conv ||
        !buffers.registros_k || !buffers.registros_erro || !buffers.decaimentos ||
        !buffers.estado_plano || !buffers.historico_a || !buffers.historico_b ||
        buffers.historico_a == buffers.historico_b || !buffers.saida ||
        buffers.estado_plano == buffers.checkpoint)
        throw std::invalid_argument("invalid large GDN binding");
    const uint32_t metade = sobreposicao.lancar ? metade_sobreposicao_saida_gdn(contrato.tokens) : 0u;
    if (sobreposicao.lancar && !metade)
        throw std::invalid_argument("GDN output overlap requested outside the admitted shape");
    if (sobreposicao.lancarEntrada) {
        if (!metade || !buffers.projecaoBlocada || controle.registros != 0)
            throw std::invalid_argument("split GDN input outside the fused-ends cut");
        const uint32_t inicioHistorico = uint32_t(controle.historico);
        hipLaunchKernelGGL(recorrer_gdn_bloco_extremos_compactados, dim3(CTAS_COMPACTADAS_GDN), dim3(THREADS_GDN), 0,
                          fluxo, buffers, inicioHistorico, 0u, metade);
        conferir_lancamento_gdn(hipGetLastError());
        sobreposicao.lancarEntrada(sobreposicao.contextoEntrada, metade, contrato.tokens - metade);
        hipLaunchKernelGGL(recorrer_gdn_bloco_extremos_compactados, dim3(CTAS_COMPACTADAS_GDN), dim3(THREADS_GDN), 0,
                          fluxo, buffers, inicioHistorico, metade, contrato.tokens - metade);
        conferir_lancamento_gdn(hipGetLastError());
        sobreposicao.lancar(sobreposicao.contexto, 0, metade);
        return 4;
    }
    const dim3 grade_estado(
        (dimensoes_modelo::GDN_CABECAS_V * dimensoes_modelo::GDN_DIM_CABECA * dimensoes_modelo::GDN_DIM_CABECA + 255) / 256);
    hipLaunchKernelGGL(importar_estado_gdn, grade_estado, dim3(256), 0, fluxo,
                      buffers, controle, capacidade);
    conferir_lancamento_gdn(hipGetLastError());
    float* entrada = buffers.historico_a;
    float* saida = buffers.historico_b;
    uint32_t lancamentos = 1;
    for (uint32_t inicio = 0; inicio < contrato.tokens;) {
        const uint32_t fim = inicio < metade ? metade : contrato.tokens;
        if (buffers.projecaoBlocada)
            hipLaunchKernelGGL(recorrer_gdn_bloco_blocado, dim3(GRUPOS_GDN), dim3(THREADS_GDN), 0, fluxo,
                              buffers, entrada, saida, inicio, fim - inicio);
        else
            hipLaunchKernelGGL(recorrer_gdn_bloco, dim3(GRUPOS_GDN), dim3(THREADS_GDN), 0, fluxo,
                              buffers, entrada, saida, inicio, fim - inicio);
        conferir_lancamento_gdn(hipGetLastError());
        if (metade && inicio == metade) {
            sobreposicao.lancar(sobreposicao.contexto, 0, metade);
            ++lancamentos;
        }
        float* anterior = entrada;
        entrada = saida;
        saida = anterior;
        inicio = fim;
        ++lancamentos;
    }
    hipLaunchKernelGGL(exportar_estado_gdn, grade_estado, dim3(256), 0, fluxo,
                      buffers, entrada, controle);
    conferir_lancamento_gdn(hipGetLastError());
    return lancamentos + 1;
}

} // namespace megakernel::prefill_recorrencias
