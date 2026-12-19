/**
 * Recorrência GDN de uma projeção externa grande, separada das densas.
 * Responsabilidades: importar ReplaySSM aceito, percorrer os tokens do bloco num
 * lançamento sem repetir projeções e publicar checkpoint/conv compatíveis com decode;
 * ler a representação F32 blocada selecionada pelo produtor sem modificar as contas da recorrência;
 * reorganizar somente os leitores iniciais do estado no caminho blocado, reconstruindo os bits nas vias originais.
 * @package megakernel.native.gfx1151.prefill_recorrencias
 * @llmdoc recorrer_cabeca_lotes faz, elemento a elemento, as mesmas operações FP32
 *   na mesma ordem de f3_gdn::recorrencia_cabeca<T,4> (referência da bancada e das
 *   provas), com as contrações já fixadas na produção. Muda só onde cada conta
 *   roda: as 4 partes de k de uma coluna V ficam nas 4 lanes de uma quadra da mesma
 *   wave e somam por DPP na ordem das partes, sem LDS nem barreira por token; cada
 *   quadra leva COLUNAS_POR_VIA_GDN colunas, que dividem as leituras de q/k na LDS
 *   e o custo fixo por token; k fica em registradores entre Sᵀk e a atualização,
 *   lido uma vez por token. O núcleo VALU do token (S·e^g, Sᵀk, S += k·erro, Sᵀq) roda
 *   em pares VOPD (v_dual_*) sobre VGPRs fixos, uma linha das duas colunas por par: a
 *   mesma operação IEEE por elemento e a mesma ordem por cadeia, com metade das
 *   instruções emitidas. Conv,
 *   SiLU e normas de q/k, decaimento/β e a pré-ativação da conv v (tudo que não
 *   depende do estado) são calculados em paralelo por lote de LOTE_GDN tokens, um
 *   lote adiantado, sempre os LOTE_GDN tokens sem desvio por token (as cadeias dos
 *   tokens se intercalam; num lote parcial o histórico da conv recua ao token n − 1);
 *   no início de cada lote, cada wave calcula uma vez as escalas L2
 *   de q e k dos tokens do lote e lê e^g e β das portas (um token por lane, tirados
 *   por readlane em SGPR em cada token) e a sigmoide de s_v das suas próprias colunas
 *   (guardada ao lado de somaV no leiaute por quadra do slot, livre até o token a
 *   sobrescrever com a saída), em vez de cada lane repeti-las em todo token; a
 *   norma RMS da saída, que cruza as waves da cabeça, sai por
 *   lote depois da única barreira do lote, e é nela que Sᵀq recebe a escala_q do
 *   token (o token grava a soma de quadra sem escala). Os LOTE_GDN tokens de um lote
 *   rodam desenrolados (lane do readlane e endereços da LDS constantes, sem controle de
 *   laço), com um teste escalar de fim antes de cada token para o lote parcial do fim. A projeção é lida direto na ordem de
 *   produção qkv|z|b|a. Estado e históricos da conv ficam em registradores do
 *   primeiro ao último token do lançamento, o que equivale bit a bit a gravar e reler
 *   esses valores FP32. O estado plano e dois históricos são temporários privados;
 *   o estado de produção só muda na exportação final. Sem observação: três kernels
 *   por camada (importação, recorrência, exportação). Com a observação HOST opt-in,
 *   a recorrência é cortada nas fronteiras de janela do mapa de subetapas, que só
 *   notifica pontos predeterminados, sem instrumentar o corpo numérico.
 *   A projeção blocada mantém os canais lógicos qkv|z|b|a e todos os floats, no mesmo banco.
 *   Somente as cargas cruas usam a bijeção do produtor, com inicio somado ao token local
 *   antes do mapeamento; importação, conv, portas, estado, saída e exportação não mudam.
 *   No leitor blocado, somente q/k de lotes completos de oito tokens com início lógico
 *   múltiplo de oito são copiados em dois grupos privados de quatro F32 por paridade.
 *   V conserva todas as cargas escalares com o clamp original, inclusive nas threads
 *   que o descartam; q/k parcial ou desalinhado e a/b/z mantêm o caminho original.
 *   Nos extremos fundidos, o pedido de V de lotes completos é exclusivo das ondas
 *   que executam sua convolução.
 *   Somente no caminho blocado, a leitura inicial do estado distribui quatro partes entre
 *   grupos de oito vias com colunas consecutivas; a fonte 8*(via%4)+via/4 devolve por
 *   shuffle inteiro os mesmos bits à posição privada e à via originais antes do primeiro uso FP.
 *   S_global e os escritores finais permanecem originais. Essa carga ocorre uma vez por
 *   lançamento/faixa, sem garantir emissão agrupada, custo exclusivo ou ganho; o caminho linear não muda.
 *   Nos despachos elegíveis (qualquerPosicao ativo nos executores de produção para m >= 256 com GDN_F3, ou bloco
 *   M2048 sem ela; falso restringe à posição 4096) blocado e sobreposto sem registros vivos,
 *   a primeira faixa lê checkpoint/anel diretamente e a segunda faixa escreve o estado final nesses bancos.
 *   Entre as duas, o estado plano e o histórico privado mantêm os mesmos bits e a mesma fronteira de despacho.
 *   Nesse mesmo recorte as duas faixas rodam com 60 CTAs
 *   (recorrer_gdn_bloco_extremos_compactados): as CTAs dos WGPs livres saem sem cabeça e as demais tomam as 48
 *   cabeças por bilhete atômico, para que a segunda metade da entrada (durante a primeira faixa) e a primeira
 *   metade da saída (durante a segunda) ocupem os WGPs livres. A conta de cada cabeça não muda.
 *   As sigmoides de q/k, s_v e z e
 *   as escalas L2 tiram o quociente pela sequência de Newton da divisão IEEE sem os passos de escala e correção,
 *   sob guarda uniforme por onda que manda a onda inteira à divisão IEEE fora da faixa em que eles são identidade:
 *   os mesmos bits. O leitor calcula e^g e β das portas nos dois leiautes, com a sigmoide de β de f3_gdn::sigmoide.
 *   Nos extremos fundidos, a saída do lote anterior, as escalas L2 e as sigmoides
 *   de s_v do lote corrente saem num só trecho reto depois da barreira (fundir_pos_barreira_gdn), com uma guarda
 *   única para os quocientes; a saída do último lote sai depois do laço. As contas e os bits não mudam.
 *   Nos modelos com a propriedade propriedades_modelo::GDN_F3, as cargas de V dos extremos fundidos, a saída o, as
 *   somas e as sigmoides de s_v andam em pares float2, as portas a/b são lidas só pela onda das portas e o recorte
 *   dos extremos fundidos vale para toda metade sobreposta não nula; sem ela, as cargas e gravações são escalares e o
 *   recorte vale só em blocos de 2048 tokens. As contas são as mesmas nos dois casos.
 */
#pragma once
#include "contrato_blocos.h"
#include "../prefill_grande/observacao_subetapas_prefill.h"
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
    float* anel_conv;            ///< F32[10240][8], produção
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
              "produção e primitiva diferem só pela troca dos slots a/b");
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
        buffers.historico_a[i] = buffers.anel_conv[(i / 3) * 8 +
                                                ((uint32_t(controle.historico) + i % 3) & 7)];
}

/** Partes de k por coluna V; fixa a ordem das somas de Sᵀk e Sᵀq (P=4 da referência). */
inline constexpr int PARTES_GDN = 4;
/** Linhas k de estado por thread. */
inline constexpr int FATIA_GDN = f3_gdn::DIM / PARTES_GDN;
/**
 * Colunas V por lane: a quadra x/4 leva as colunas x/4 + c·METADE_COLUNAS_GDN.
 * @llmdoc Cada coluna conserva a sua cadeia de operações; as duas só dividem as
 *   leituras de q/k/portas da LDS e as escalas do token, que são os mesmos bits.
 */
inline constexpr int COLUNAS_POR_VIA_GDN = 2;
/** Distância entre as colunas de uma lane (metade da cabeça). */
inline constexpr int METADE_COLUNAS_GDN = f3_gdn::DIM / COLUNAS_POR_VIA_GDN;
/** Threads do bloco de uma cabeça V: COLUNAS_POR_VIA_GDN colunas e uma parte de k por thread. */
inline constexpr int THREADS_GDN = f3_gdn::DIM * PARTES_GDN / COLUNAS_POR_VIA_GDN;
/** Waves do bloco de uma cabeça V. */
inline constexpr int ONDAS_GDN = THREADS_GDN / f3_gdn::ONDA;
/** Grupos de 32 colunas consecutivas cujas somas de wave formam as normas (as 4 waves de norma da referência). */
inline constexpr int GRUPOS_NORMA_GDN = f3_gdn::DIM / f3_gdn::ONDA;
/**
 * Tokens de um lote: o trabalho independente do estado é preparado um lote adiantado.
 * @llmdoc Uma barreira de bloco por lote. Com 8, a LDS do bloco (dois slots) cabe
 *   três vezes num WGP, mantendo as 48 cabeças numa só rodada. As escalas L2 dos
 *   LOTE_GDN tokens, de k e de q, ocupam 2·LOTE_GDN lanes da wave.
 */
inline constexpr int LOTE_GDN = 8;
/** Colunas V de uma wave: as COLUNAS_POR_VIA_GDN colunas de cada uma das suas quadras. */
inline constexpr int COLUNAS_POR_ONDA_GDN = COLUNAS_POR_VIA_GDN * (f3_gdn::ONDA / PARTES_GDN);
/**
 * Sigmoides de s_v que cada lane calcula no início de um lote.
 * @llmdoc As COLUNAS_POR_ONDA_GDN colunas da wave × LOTE_GDN tokens, repartidas
 *   igualmente pelas lanes: o índice e = via + ONDA·r (r < este valor) é a coluna
 *   e % COLUNAS_POR_ONDA_GDN do token e / COLUNAS_POR_ONDA_GDN.
 */
inline constexpr int SIGMOIDES_POR_VIA_GDN = COLUNAS_POR_ONDA_GDN * LOTE_GDN / f3_gdn::ONDA;
/** Floats por linha de parte de q/k na LDS: 4 de folga desalinham os bancos das 4 partes lidas pela mesma wave. */
inline constexpr int PASSO_FATIA_GDN = FATIA_GDN + 4;
/** Waves que gravam a saída de um token do lote. */
inline constexpr int ONDAS_SAIDA_POR_TOKEN_GDN = ONDAS_GDN / LOTE_GDN;
/** Colunas de saída gravadas por uma wave. */
inline constexpr int COLUNAS_SAIDA_POR_ONDA_GDN = f3_gdn::DIM / ONDAS_SAIDA_POR_TOKEN_GDN;
/** Colunas de saída gravadas por uma lane. */
inline constexpr int SAIDAS_POR_VIA_GDN = COLUNAS_SAIDA_POR_ONDA_GDN / f3_gdn::ONDA;
/**
 * Primeira thread do preparo de decaimento/β (uma por token do lote).
 * @llmdoc As threads [0, DIM) fazem a conv de q e a da coluna v de mesmo índice;
 *   as [DIM, 2·DIM) a conv de k, e as LOTE_GDN primeiras delas também as portas.
 */
inline constexpr int PRIMEIRA_THREAD_PORTAS_GDN = f3_gdn::DIM;
/**
 * Waves por SIMD exigidas do compilador para a recorrência.
 * @llmdoc Com 8 waves por bloco em modo WGP (2 por SIMD), 6 waves por SIMD
 *   cabem 3 blocos por WGP: 60 vagas nos 20 WGPs do gfx1151, e as 48 cabeças rodam
 *   numa só rodada. O teto do alocador fica em 240 VGPRs: no gfx1151 em wave32 o
 *   banco tem 1536 VGPRs por SIMD com granularidade 24, então 1536/6 = 256 arredonda
 *   para baixo a 240 (256 VGPRs alocam 264 e dão ocupação 5). Por isso o mapa fixo do
 *   núcleo VOPD termina em v239.
 */
inline constexpr int ONDAS_POR_SIMD_GDN = 6;
static_assert(THREADS_GDN % f3_gdn::ONDA == 0 && ONDAS_GDN % LOTE_GDN == 0 &&
              COLUNAS_SAIDA_POR_ONDA_GDN % f3_gdn::ONDA == 0 && PASSO_FATIA_GDN % 4 == 0 &&
              THREADS_GDN == 2 * f3_gdn::DIM &&
              PRIMEIRA_THREAD_PORTAS_GDN + LOTE_GDN <= THREADS_GDN &&
              2 * LOTE_GDN <= f3_gdn::ONDA &&
              SIGMOIDES_POR_VIA_GDN * f3_gdn::ONDA == COLUNAS_POR_ONDA_GDN * LOTE_GDN,
              "papéis do bloco GDN não cobrem a forma");

/**
 * Rascunho de LDS da recorrência de uma cabeça no prefill, em dois slots alternados por lote.
 * @llmdoc qk: q e k da cabeça K após conv e SiLU (antes da normalização L2), por
 *   token, tipo e parte; normas: somas de wave de q² e k² por grupo (2·grupo + tipo,
 *   como na referência); portas: decaimento e β da cabeça V; quadraV: por token e
 *   quadra j, as quatro grandezas das colunas j e j + METADE_COLUNAS_GDN que a quadra
 *   lê de uma vez (ds_load_b128): [c] = somaV (pré-ativação da conv v) da coluna c e
 *   [2 + c] = primeiro a sigmoide de s_v (gravada no início do lote pela wave dona da
 *   coluna) e, a partir do token que a consome, a saída Sᵀq somada na quadra, ainda sem
 *   a escala_q (aplicada na norma RMS do lote). Mesmo tamanho das antigas áreas somaV + o. Alinhado a 16 bytes para as
 *   leituras de quatro floats.
 */
struct alignas(16) LDSRecorrenciaGDN {
    float qk[2][LOTE_GDN][2][PARTES_GDN][PASSO_FATIA_GDN];
    float normas[2][LOTE_GDN][2 * GRUPOS_NORMA_GDN];
    float portas[2][LOTE_GDN][2];
    float quadraV[2][LOTE_GDN][METADE_COLUNAS_GDN][2 * COLUNAS_POR_VIA_GDN];
};
static_assert(3 * sizeof(LDSRecorrenciaGDN) <= 128 * 1024, "três blocos GDN por WGP exigem a LDS dentro de 128 KiB");

/**
 * @llmdoc Valores crus da projeção de um lote lidos por uma thread (pedir_lote). bruto/brutoV/z fora
 *   do papel dela ou além de n levam valores de linhas válidas que ninguém lê; a/b são lidos por todas as
 *   threads (as que não calculam portas leem os do primeiro token do lote e não os usam).
 */
struct CargaLoteGDN {
    float bruto[LOTE_GDN];          ///< canal q ou k da thread, um por token do lote
    float brutoV[LOTE_GDN];         ///< canal v da thread (threads de q), um por token do lote
    float a;                        ///< entrada do decaimento do token da thread de portas
    float b;                        ///< entrada do β do token da thread de portas
    float z[SAIDAS_POR_VIA_GDN];    ///< porta da saída das colunas que a lane grava
};

/**
 * @llmdoc Grandezas uniformes por token de um lote, guardadas uma por lane (lane tt = token tt do lote) e tiradas por
 *   readlane em SGPR: escalaK, decai e beta em cada token, escalaQ uma vez por lote, para o token que a onda publica.
 *   Lanes ≥ LOTE_GDN e tokens além do lote levam valores que ninguém lê.
 */
struct EscalasLoteGDN {
    float escalaK;   ///< 1/√(Σk² + 1e-6) do token
    float escalaQ;   ///< (1/√128)/√(Σq² + 1e-6) do token
    float decai;     ///< e^g do token (portas[slot][token][0])
    float beta;      ///< β do token (portas[slot][token][1])
};

/**
 * Barreira de bloco que ordena só a LDS.
 * @return void
 * @throws Não lança.
 * @llmdoc s_waitcnt lgkmcnt(0) + s_barrier, como b_ativ_hc.h: as cargas globais
 *   do lote seguinte continuam em voo, ao contrário do __syncthreads, que drena
 *   vmcnt e invalida o GL0. A recorrência não lê dado global escrito por outra wave
 *   durante o kernel, então só a LDS precisa de ordem.
 */
__device__ __forceinline__ void sincronizar_lds_gdn() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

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
 *   Presa aqui, a espera fica no preparar_lote, depois dos tokens.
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
 * 1/y pela sequência de Newton que a divisão IEEE 1.f/y executa quando não há escala nem caso especial.
 * @param y denominador em [1, 2^126), finito
 * @return os mesmos bits de 1.f / y
 * @throws Não lança.
 * @llmdoc A divisão IEEE do compilador é v_div_scale(y), v_div_scale(1) [VCC], v_rcp, e0 = fma(−d, r, 1),
 *   r1 = fma(e0, r, r), m = n·r1, e1 = fma(−d, m, n), q = fma(e1, r1, m), e2 = fma(−d, q, n),
 *   v_div_fmas(e2, r1, q) e v_div_fixup(·, y, 1). Com y em [1, 2^126) finito e n = 1, nenhum ramo do
 *   V_DIV_SCALE_F32 dispara (y ≠ 0, expoente(1) − expoente(y) < 96, y normal, 1/y normal, expoente(1) > 23):
 *   d = y, n = 1 e VCC = 0, logo m = r1 exato e v_div_fmas é a fma; o V_DIV_FIXUP_F32 não acha NaN, zero,
 *   infinito, underflow (expoente(1) − expoente(y) ≥ −125) nem expoente 255 e devolve |q|, que já é positivo.
 *   Sobram v_rcp e cinco FMA sobre os mesmos valores, na mesma ordem.
 */
__device__ __forceinline__ float quociente_newton_unitario_gdn(float y) {
    const float r = __builtin_amdgcn_rcpf(y);
    const float e0 = __builtin_fmaf(-y, r, 1.0f);
    const float r1 = __builtin_fmaf(e0, r, r);
    const float e1 = __builtin_fmaf(-y, r1, 1.0f);
    const float q = __builtin_fmaf(e1, r1, r1);
    const float e2 = __builtin_fmaf(-y, q, 1.0f);
    return __builtin_fmaf(e2, r1, q);
}

/**
 * numerador/d pela sequência de Newton que a divisão IEEE executa quando não há escala nem caso especial.
 * @param numerador 1 ou 1/√128
 * @param d denominador em [2^−60, 2^120), finito
 * @return os mesmos bits de numerador / d
 * @throws Não lança.
 * @llmdoc Mesma sequência de quociente_newton_unitario_gdn, mantendo m = numerador·r1. Com o numerador ≥ 2^−4 e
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
 * @return verdadeiro quando a onda tomou o ramo IEEE
 * @throws Não lança.
 * @llmdoc y = 1 + __expf(−x) é a expressão de f3_gdn::sigmoide. A guarda junta os bits de todos os y da lane por
 *   máximo sem sinal (NaN e +inf ficam acima do teto) e decide por ballot, uniforme na onda: todos em [1, 2^126)
 *   tomam quociente_newton_unitario_gdn; qualquer um fora leva a onda inteira à divisão IEEE 1.f / y.
 */
template <int N>
__device__ __forceinline__ bool inverter_logisticas_gdn(const float (&x)[N], float (&inverso)[N]) {
    float y[N];
    uint32_t maior = 0u;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        y[i] = 1.f + __expf(-x[i]);
        const uint32_t bits = __float_as_uint(y[i]);
        maior = bits > maior ? bits : maior;
    }
    const bool IEEE = __builtin_amdgcn_ballot_w32(maior >= TETO_RECIPROCO_LOGISTICO_GDN) != 0u;
    if (!IEEE) {
#pragma unroll
        for (int i = 0; i < N; ++i) inverso[i] = quociente_newton_unitario_gdn(y[i]);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) inverso[i] = 1.f / y[i];
    }
    return IEEE;
}

/**
 * Quociente numerador/d da escala L2 de uma lane, com uma guarda uniforme na onda.
 * @param numerador 1 (k) ou 1/√128 (q)
 * @param d √(norma + 1e-6)
 * @param IEEE saída: verdadeiro quando a onda tomou o ramo IEEE
 * @return os mesmos bits de numerador / d
 * @throws Não lança.
 * @llmdoc A guarda é uma subtração sem sinal dos bits de d contra o piso (2^−60) e uma comparação contra a
 *   largura da faixa (até 2^120): zero, negativos, denormais, NaN e infinitos ficam fora. Decide por ballot.
 */
__device__ __forceinline__ float dividir_escala_gdn(float numerador, float d, bool& IEEE) {
    const uint32_t deslocado = __float_as_uint(d) - PISO_QUOCIENTE_ESCALA_GDN;
    IEEE = __builtin_amdgcn_ballot_w32(deslocado >= TETO_QUOCIENTE_ESCALA_GDN - PISO_QUOCIENTE_ESCALA_GDN) != 0u;
    if (!IEEE) {
        const float quociente = quociente_newton_gdn(numerador, d);
        return quociente;
    }
    return numerador / d;
}

/**
 * Soma as parcelas das 4 partes de uma coluna, guardadas nas 4 lanes da quadra.
 * @param parcial parcela da parte desta lane (lane % 4 = parte)
 * @return 0 + p0 + p1 + p2 + p3, igual nas 4 lanes da quadra
 * @throws Não lança.
 * @llmdoc DPP quad_perm de difusão ([0,0,0,0], [1,1,1,1], [2,2,2,2], [3,3,3,3])
 *   fundido no próprio v_add_f32 (quatro v_add_f32_dpp, sem v_mov_dpp): cada lane
 *   soma as 4 parcelas a partir de 0 na ordem das partes, a mesma soma que a forma
 *   por partes fazia lendo parcial_kv/parcial_o da LDS. O DPP só vale no src0, então
 *   cada passo é p_i + soma em vez de soma + p_i: a soma IEEE é comutativa bit a
 *   bit (inclusive ±0, denormais e infinitos), e o primeiro passo continua somando
 *   o +0 de um registrador (0 + (−0) = +0, como na forma anterior). Sem dependência
 *   de dados com espera no gfx11 (sem hazard de DPP). Exige a wave inteira ativa.
 */
__device__ __forceinline__ float somar_quadra(float parcial) {
    float soma;
    asm("v_add_f32_dpp %0, %1, %2 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf"
        : "=v"(soma) : "v"(parcial), "v"(0.f));
    asm("v_add_f32_dpp %0, %1, %2 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf"
        : "=v"(soma) : "v"(parcial), "v"(soma));
    asm("v_add_f32_dpp %0, %1, %2 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf"
        : "=v"(soma) : "v"(parcial), "v"(soma));
    asm("v_add_f32_dpp %0, %1, %2 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf"
        : "=v"(soma) : "v"(parcial), "v"(soma));
    return soma;
}

/**
 * Soma de um valor por todas as 32 lanes da wave, com o DPP de cada passo dentro da linha fundido na soma.
 * @param v parcela da lane
 * @return a soma, igual em todas as lanes (os mesmos bits de f3_gdn::somar_onda)
 * @throws Não lança.
 * @llmdoc A mesma borboleta de f3_gdn::somar_onda: passos row_xmask 1, 2, 4 e 8 dentro da linha de 16 lanes e
 *   v_permlanex16_b32 entre as duas linhas, com as mesmas parcelas na mesma ordem. Cada passo dentro da linha é um
 *   v_add_f32_dpp com o DPP no src0 (v da lane l ^ N) e o src1 = v da própria lane, em vez de v_mov_b32_dpp +
 *   v_add_f32 (o compilador não funde o DPP do __builtin_amdgcn_mov_dpp na soma). A soma vira dpp(v) + v em vez de
 *   v + dpp(v): a soma IEEE é comutativa bit a bit (±0, denormais e infinitos inclusive), como no somar_quadra. O passo
 *   16 fica o de f3_gdn::somar_onda (v + permlanex16(v)). Sem hazard de DPP no gfx11. Exige a wave inteira ativa.
 */
__device__ __forceinline__ float somar_onda_gdn(float v) {
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(v));
    const int i = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
    return v;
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
/** Vetor de 4 floats (quadra de VGPRs consecutivos), a forma das leituras b128 de q e k. */
using Tupla4GDN = float __attribute__((ext_vector_type(4)));
/** Par de floats em VGPRs consecutivos, a forma da gravação b64 da saída das duas colunas da quadra. */
using Tupla2GDN = float __attribute__((ext_vector_type(2)));
/** Tuplas de 8 VGPRs que guardam o estado das duas colunas da lane (4 linhas por tupla). */
inline constexpr int BLOCOS_S_GDN = FATIA_GDN / 4;

/**
 * Posição, na tupla do bloco de 4 linhas, do estado de uma coluna numa linha.
 * @param coluna 0 (coluna j) ou 1 (coluna j + METADE_COLUNAS_GDN)
 * @param r linha dentro do bloco (0 a 3)
 * @return índice 0 a 7 na Tupla8GDN
 * @throws Não lança.
 * @llmdoc Coluna 0 na posição (r+1)%4, coluna 1 em 4+(r+2)%4. Com as tuplas em VGPRs de base
 *   múltipla de 4, a linha i da coluna 0 cai no banco (i+1)%4 e a da coluna 1 no banco (i+2)%4,
 *   e k/q da linha i (quadras b128 de base múltipla de 4) no banco i%4: é o mapa que deixa
 *   todos os pares VOPD das duas fases dentro das regras de banco do gfx11.
 */
__device__ __forceinline__ constexpr int posicao_s_gdn(int coluna, int r) {
    return coluna == 0 ? (r + 1) % 4 : 4 + (r + 2) % 4;
}

/**
 * Fase 1 do token em VOPD: S ← S·e^g nas duas colunas e as cadeias Sᵀk das duas colunas.
 * @param blocoS estado da lane nas tuplas fixas v[112:175], atualizado no lugar
 * @param k4 os 32 k da parte, em quadras fixas v[176:207]
 * @param decai e^g do token, uniforme (SGPR)
 * @param kv0 saída: 0 + Σ_i S0_i·k_i em cadeia de fma, na ordem das linhas (coluna j)
 * @param kv1 saída: a mesma cadeia da coluna j + METADE_COLUNAS_GDN
 * @return void
 * @throws Não lança.
 * @llmdoc Mesmas operações FP32, na mesma ordem por elemento e por cadeia, do laço
 *   S[c][i] *= decai; kv[c] = fma(S[c][i], k[i], kv[c]) da forma escalar: cada v_dual_mul_f32 /
 *   v_dual_fmac_f32 é a mesma operação IEEE do v_mul_f32 / v_fmac_f32 (mesmo modo de
 *   arredondamento e denormais), e a troca dos multiplicandos entre X e Y não muda bits.
 *   Cada par junta a mesma linha das duas colunas, então as duas cadeias andam juntas. A
 *   primeira fma de cada cadeia é v_dual_fmaak_f32 com literal 0: fma(S, k, +0), a mesma
 *   operação do fmac sobre o acumulador +0, sem o par que zerava v108/v109. e^g entra como
 *   src0 escalar (SGPR) nas duas metades do v_dual_mul, sem cópia em VGPR. Registradores
 *   fixos com restrição de operando: o compilador põe e lê os valores neles; s_delay_alu pela
 *   dependência mais próxima, como o compilador faria. O mapa termina em v239: com 240 VGPRs
 *   o kernel mantém a ocupação 6 (granularidade 24 no gfx1151). Texto gerado e conferido por
 *   gerar_asm_vopd.py da frente gdn-recorrencia-r10.
 */
__device__ __forceinline__ void avancar_fase1_gdn(Tupla8GDN (&blocoS)[BLOCOS_S_GDN], const Tupla4GDN (&k4)[FATIA_GDN / 4],
                                                   float decai, float& kv0, float& kv1) {
    asm(
        "v_dual_mul_f32 v113, %18, v113 :: v_dual_mul_f32 v118, %18, v118\n"
        "v_dual_mul_f32 v114, %18, v114 :: v_dual_mul_f32 v119, %18, v119\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmaak_f32 v108, v113, v176, 0 :: v_dual_fmaak_f32 v109, v176, v118, 0\n"
        "v_dual_mul_f32 v115, %18, v115 :: v_dual_mul_f32 v116, %18, v116\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v114, v177 :: v_dual_fmac_f32 v109, v177, v119\n"
        "v_dual_mul_f32 v112, %18, v112 :: v_dual_mul_f32 v117, %18, v117\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v115, v178 :: v_dual_fmac_f32 v109, v178, v116\n"
        "v_dual_mul_f32 v121, %18, v121 :: v_dual_mul_f32 v126, %18, v126\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v112, v179 :: v_dual_fmac_f32 v109, v179, v117\n"
        "v_dual_mul_f32 v122, %18, v122 :: v_dual_mul_f32 v127, %18, v127\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v121, v180 :: v_dual_fmac_f32 v109, v180, v126\n"
        "v_dual_mul_f32 v123, %18, v123 :: v_dual_mul_f32 v124, %18, v124\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v122, v181 :: v_dual_fmac_f32 v109, v181, v127\n"
        "v_dual_mul_f32 v120, %18, v120 :: v_dual_mul_f32 v125, %18, v125\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v123, v182 :: v_dual_fmac_f32 v109, v182, v124\n"
        "v_dual_mul_f32 v129, %18, v129 :: v_dual_mul_f32 v134, %18, v134\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v120, v183 :: v_dual_fmac_f32 v109, v183, v125\n"
        "v_dual_mul_f32 v130, %18, v130 :: v_dual_mul_f32 v135, %18, v135\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v129, v184 :: v_dual_fmac_f32 v109, v184, v134\n"
        "v_dual_mul_f32 v131, %18, v131 :: v_dual_mul_f32 v132, %18, v132\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v130, v185 :: v_dual_fmac_f32 v109, v185, v135\n"
        "v_dual_mul_f32 v128, %18, v128 :: v_dual_mul_f32 v133, %18, v133\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v131, v186 :: v_dual_fmac_f32 v109, v186, v132\n"
        "v_dual_mul_f32 v137, %18, v137 :: v_dual_mul_f32 v142, %18, v142\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v128, v187 :: v_dual_fmac_f32 v109, v187, v133\n"
        "v_dual_mul_f32 v138, %18, v138 :: v_dual_mul_f32 v143, %18, v143\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v137, v188 :: v_dual_fmac_f32 v109, v188, v142\n"
        "v_dual_mul_f32 v139, %18, v139 :: v_dual_mul_f32 v140, %18, v140\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v138, v189 :: v_dual_fmac_f32 v109, v189, v143\n"
        "v_dual_mul_f32 v136, %18, v136 :: v_dual_mul_f32 v141, %18, v141\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v139, v190 :: v_dual_fmac_f32 v109, v190, v140\n"
        "v_dual_mul_f32 v145, %18, v145 :: v_dual_mul_f32 v150, %18, v150\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v136, v191 :: v_dual_fmac_f32 v109, v191, v141\n"
        "v_dual_mul_f32 v146, %18, v146 :: v_dual_mul_f32 v151, %18, v151\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v145, v192 :: v_dual_fmac_f32 v109, v192, v150\n"
        "v_dual_mul_f32 v147, %18, v147 :: v_dual_mul_f32 v148, %18, v148\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v146, v193 :: v_dual_fmac_f32 v109, v193, v151\n"
        "v_dual_mul_f32 v144, %18, v144 :: v_dual_mul_f32 v149, %18, v149\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v147, v194 :: v_dual_fmac_f32 v109, v194, v148\n"
        "v_dual_mul_f32 v153, %18, v153 :: v_dual_mul_f32 v158, %18, v158\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v144, v195 :: v_dual_fmac_f32 v109, v195, v149\n"
        "v_dual_mul_f32 v154, %18, v154 :: v_dual_mul_f32 v159, %18, v159\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v153, v196 :: v_dual_fmac_f32 v109, v196, v158\n"
        "v_dual_mul_f32 v155, %18, v155 :: v_dual_mul_f32 v156, %18, v156\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v154, v197 :: v_dual_fmac_f32 v109, v197, v159\n"
        "v_dual_mul_f32 v152, %18, v152 :: v_dual_mul_f32 v157, %18, v157\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v155, v198 :: v_dual_fmac_f32 v109, v198, v156\n"
        "v_dual_mul_f32 v161, %18, v161 :: v_dual_mul_f32 v166, %18, v166\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v152, v199 :: v_dual_fmac_f32 v109, v199, v157\n"
        "v_dual_mul_f32 v162, %18, v162 :: v_dual_mul_f32 v167, %18, v167\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v161, v200 :: v_dual_fmac_f32 v109, v200, v166\n"
        "v_dual_mul_f32 v163, %18, v163 :: v_dual_mul_f32 v164, %18, v164\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v162, v201 :: v_dual_fmac_f32 v109, v201, v167\n"
        "v_dual_mul_f32 v160, %18, v160 :: v_dual_mul_f32 v165, %18, v165\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v163, v202 :: v_dual_fmac_f32 v109, v202, v164\n"
        "v_dual_mul_f32 v169, %18, v169 :: v_dual_mul_f32 v174, %18, v174\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v160, v203 :: v_dual_fmac_f32 v109, v203, v165\n"
        "v_dual_mul_f32 v170, %18, v170 :: v_dual_mul_f32 v175, %18, v175\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v169, v204 :: v_dual_fmac_f32 v109, v204, v174\n"
        "v_dual_mul_f32 v171, %18, v171 :: v_dual_mul_f32 v172, %18, v172\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v170, v205 :: v_dual_fmac_f32 v109, v205, v175\n"
        "v_dual_mul_f32 v168, %18, v168 :: v_dual_mul_f32 v173, %18, v173\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v108, v171, v206 :: v_dual_fmac_f32 v109, v206, v172\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_dual_fmac_f32 v108, v168, v207 :: v_dual_fmac_f32 v109, v207, v173\n"
        : "+{v[112:119]}"(blocoS[0]), "+{v[120:127]}"(blocoS[1]), "+{v[128:135]}"(blocoS[2]),
          "+{v[136:143]}"(blocoS[3]), "+{v[144:151]}"(blocoS[4]), "+{v[152:159]}"(blocoS[5]),
          "+{v[160:167]}"(blocoS[6]), "+{v[168:175]}"(blocoS[7]),
          "={v108}"(kv0), "={v109}"(kv1)
        : "{v[176:179]}"(k4[0]), "{v[180:183]}"(k4[1]), "{v[184:187]}"(k4[2]),
          "{v[188:191]}"(k4[3]), "{v[192:195]}"(k4[4]), "{v[196:199]}"(k4[5]),
          "{v[200:203]}"(k4[6]), "{v[204:207]}"(k4[7]),
          "s"(decai));
}

/**
 * Erro das duas colunas da lane em VOPD, depois das somas de quadra de Sᵀk.
 * @param kv0 Sᵀk da coluna j já somado na quadra; usado como acumulador e destruído
 * @param kv1 o mesmo da coluna j + METADE_COLUNAS_GDN
 * @param quadra somaV e sigmoide de s_v das duas colunas ([0..1] somaV, [2..3] sigmoide) do leiaute por quadra
 * @param negEscalaK −escala_k do token (SGPR)
 * @param beta β do token (SGPR)
 * @param escalaK escala_k do token (SGPR)
 * @param erro0 saída: fma(somaV, sigmoide, −(kv·escala_k))·β·escala_k da coluna j
 * @param erro1 saída: o mesmo da outra coluna
 * @return void
 * @throws Não lança.
 * @llmdoc As quatro operações da forma escalar, na mesma ordem, uma por par: kv·(−escala_k) (= −(kv·escala_k)
 *   bit a bit: o sinal do produto é o xor dos sinais), fmac com somaV·sigmoide (a fma de somaV, sigmoide e o
 *   acumulador), ·β e ·escala_k. erro0 em v104 e erro1 em v107 (paridades distintas, exigência do VOPD para o último
 *   par), onde a fase 2 os lê. Texto gerado e conferido por gerar_asm_vopd.py da frente gdn-recorrencia-r10.
 */
__device__ __forceinline__ void calcular_erro_gdn(float kv0, float kv1, const Tupla4GDN& quadra, float negEscalaK,
                                                  float beta, float escalaK, float& erro0, float& erro1) {
    asm(
        "v_dual_mul_f32 v96, %5, v96 :: v_dual_mul_f32 v97, %5, v97\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_dual_fmac_f32 v96, v100, v102 :: v_dual_fmac_f32 v97, v101, v103\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_dual_mul_f32 v96, %6, v96 :: v_dual_mul_f32 v97, %6, v97\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_dual_mul_f32 v104, %7, v96 :: v_dual_mul_f32 v107, %7, v97\n"
        : "={v104}"(erro0), "={v107}"(erro1), "+{v96}"(kv0), "+{v97}"(kv1)
        : "{v[100:103]}"(quadra), "s"(negEscalaK), "s"(beta), "s"(escalaK));
}

/**
 * Fase 2 do token em VOPD: S ← fma(k, erro, S) nas duas colunas e as cadeias Sᵀq das duas colunas.
 * @param blocoS estado da lane nas tuplas fixas v[112:175], atualizado no lugar
 * @param k4 os 32 k da parte, nas mesmas quadras fixas da fase 1
 * @param q4 os 32 q da parte, em quadras fixas v[208:239]
 * @param erro0 erro·β·escala_k da coluna j
 * @param erro1 o mesmo da coluna j + METADE_COLUNAS_GDN
 * @param o0 saída: 0 + Σ_i S0_i·q_i (S já atualizado) em cadeia de fma, na ordem das linhas
 * @param o1 saída: a mesma cadeia da outra coluna
 * @return void
 * @throws Não lança.
 * @llmdoc Mesmas operações e ordem do laço S[c][i] = fma(k[i], erro[c], S[c][i]);
 *   o[c] = fma(S[c][i], q[i], o[c]) da forma escalar. A atualização da coluna 1 vai duas linhas à
 *   frente da coluna 0 no par (as duas leem k de bancos distintos); as duas primeiras da
 *   coluna 1 e as duas últimas da coluna 0 formam pares próprios. Cada linha de S é
 *   atualizada antes de a cadeia Sᵀq lê-la, e cada elemento recebe uma única atualização,
 *   então a ordem por elemento e por cadeia é a da forma escalar. A primeira fma de Sᵀq é
 *   v_dual_fmaak_f32 com literal 0 (fma(S, q, +0)), sem o par que zerava v110/v111; erro1
 *   chega em v107 (banco 3), e os pares que o leem continuam dentro das regras de banco.
 */
__device__ __forceinline__ void avancar_fase2_gdn(Tupla8GDN (&blocoS)[BLOCOS_S_GDN], const Tupla4GDN (&k4)[FATIA_GDN / 4],
                                                   const Tupla4GDN (&q4)[FATIA_GDN / 4], float erro0, float erro1,
                                                   float& o0, float& o1) {
    asm(
        "v_dual_fmac_f32 v118, v176, v107 :: v_dual_fmac_f32 v119, v107, v177\n"
        "v_dual_fmac_f32 v113, v176, v104 :: v_dual_fmac_f32 v116, v178, v107\n"
        "v_dual_fmac_f32 v114, v177, v104 :: v_dual_fmac_f32 v117, v179, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmaak_f32 v110, v113, v208, 0 :: v_dual_fmaak_f32 v111, v208, v118, 0\n"
        "v_dual_fmac_f32 v115, v178, v104 :: v_dual_fmac_f32 v126, v180, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v114, v209 :: v_dual_fmac_f32 v111, v209, v119\n"
        "v_dual_fmac_f32 v112, v179, v104 :: v_dual_fmac_f32 v127, v181, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v115, v210 :: v_dual_fmac_f32 v111, v210, v116\n"
        "v_dual_fmac_f32 v121, v180, v104 :: v_dual_fmac_f32 v124, v182, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v112, v211 :: v_dual_fmac_f32 v111, v211, v117\n"
        "v_dual_fmac_f32 v122, v181, v104 :: v_dual_fmac_f32 v125, v183, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v121, v212 :: v_dual_fmac_f32 v111, v212, v126\n"
        "v_dual_fmac_f32 v123, v182, v104 :: v_dual_fmac_f32 v134, v184, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v122, v213 :: v_dual_fmac_f32 v111, v213, v127\n"
        "v_dual_fmac_f32 v120, v183, v104 :: v_dual_fmac_f32 v135, v185, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v123, v214 :: v_dual_fmac_f32 v111, v214, v124\n"
        "v_dual_fmac_f32 v129, v184, v104 :: v_dual_fmac_f32 v132, v186, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v120, v215 :: v_dual_fmac_f32 v111, v215, v125\n"
        "v_dual_fmac_f32 v130, v185, v104 :: v_dual_fmac_f32 v133, v187, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v129, v216 :: v_dual_fmac_f32 v111, v216, v134\n"
        "v_dual_fmac_f32 v131, v186, v104 :: v_dual_fmac_f32 v142, v188, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v130, v217 :: v_dual_fmac_f32 v111, v217, v135\n"
        "v_dual_fmac_f32 v128, v187, v104 :: v_dual_fmac_f32 v143, v189, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v131, v218 :: v_dual_fmac_f32 v111, v218, v132\n"
        "v_dual_fmac_f32 v137, v188, v104 :: v_dual_fmac_f32 v140, v190, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v128, v219 :: v_dual_fmac_f32 v111, v219, v133\n"
        "v_dual_fmac_f32 v138, v189, v104 :: v_dual_fmac_f32 v141, v191, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v137, v220 :: v_dual_fmac_f32 v111, v220, v142\n"
        "v_dual_fmac_f32 v139, v190, v104 :: v_dual_fmac_f32 v150, v192, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v138, v221 :: v_dual_fmac_f32 v111, v221, v143\n"
        "v_dual_fmac_f32 v136, v191, v104 :: v_dual_fmac_f32 v151, v193, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v139, v222 :: v_dual_fmac_f32 v111, v222, v140\n"
        "v_dual_fmac_f32 v145, v192, v104 :: v_dual_fmac_f32 v148, v194, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v136, v223 :: v_dual_fmac_f32 v111, v223, v141\n"
        "v_dual_fmac_f32 v146, v193, v104 :: v_dual_fmac_f32 v149, v195, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v145, v224 :: v_dual_fmac_f32 v111, v224, v150\n"
        "v_dual_fmac_f32 v147, v194, v104 :: v_dual_fmac_f32 v158, v196, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v146, v225 :: v_dual_fmac_f32 v111, v225, v151\n"
        "v_dual_fmac_f32 v144, v195, v104 :: v_dual_fmac_f32 v159, v197, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v147, v226 :: v_dual_fmac_f32 v111, v226, v148\n"
        "v_dual_fmac_f32 v153, v196, v104 :: v_dual_fmac_f32 v156, v198, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v144, v227 :: v_dual_fmac_f32 v111, v227, v149\n"
        "v_dual_fmac_f32 v154, v197, v104 :: v_dual_fmac_f32 v157, v199, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v153, v228 :: v_dual_fmac_f32 v111, v228, v158\n"
        "v_dual_fmac_f32 v155, v198, v104 :: v_dual_fmac_f32 v166, v200, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v154, v229 :: v_dual_fmac_f32 v111, v229, v159\n"
        "v_dual_fmac_f32 v152, v199, v104 :: v_dual_fmac_f32 v167, v201, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v155, v230 :: v_dual_fmac_f32 v111, v230, v156\n"
        "v_dual_fmac_f32 v161, v200, v104 :: v_dual_fmac_f32 v164, v202, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v152, v231 :: v_dual_fmac_f32 v111, v231, v157\n"
        "v_dual_fmac_f32 v162, v201, v104 :: v_dual_fmac_f32 v165, v203, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v161, v232 :: v_dual_fmac_f32 v111, v232, v166\n"
        "v_dual_fmac_f32 v163, v202, v104 :: v_dual_fmac_f32 v174, v204, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v162, v233 :: v_dual_fmac_f32 v111, v233, v167\n"
        "v_dual_fmac_f32 v160, v203, v104 :: v_dual_fmac_f32 v175, v205, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v163, v234 :: v_dual_fmac_f32 v111, v234, v164\n"
        "v_dual_fmac_f32 v169, v204, v104 :: v_dual_fmac_f32 v172, v206, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v160, v235 :: v_dual_fmac_f32 v111, v235, v165\n"
        "v_dual_fmac_f32 v170, v205, v104 :: v_dual_fmac_f32 v173, v207, v107\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v169, v236 :: v_dual_fmac_f32 v111, v236, v174\n"
        "v_dual_fmac_f32 v171, v206, v104 :: v_dual_fmac_f32 v168, v104, v207\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_fmac_f32 v110, v170, v237 :: v_dual_fmac_f32 v111, v237, v175\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_dual_fmac_f32 v110, v171, v238 :: v_dual_fmac_f32 v111, v238, v172\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_dual_fmac_f32 v110, v168, v239 :: v_dual_fmac_f32 v111, v239, v173\n"
        : "+{v[112:119]}"(blocoS[0]), "+{v[120:127]}"(blocoS[1]), "+{v[128:135]}"(blocoS[2]),
          "+{v[136:143]}"(blocoS[3]), "+{v[144:151]}"(blocoS[4]), "+{v[152:159]}"(blocoS[5]),
          "+{v[160:167]}"(blocoS[6]), "+{v[168:175]}"(blocoS[7]),
          "={v110}"(o0), "={v111}"(o1)
        : "{v[176:179]}"(k4[0]), "{v[180:183]}"(k4[1]), "{v[184:187]}"(k4[2]),
          "{v[188:191]}"(k4[3]), "{v[192:195]}"(k4[4]), "{v[196:199]}"(k4[5]),
          "{v[200:203]}"(k4[6]), "{v[204:207]}"(k4[7]),
          "{v[208:211]}"(q4[0]), "{v[212:215]}"(q4[1]), "{v[216:219]}"(q4[2]),
          "{v[220:223]}"(q4[3]), "{v[224:227]}"(q4[4]), "{v[228:231]}"(q4[5]),
          "{v[232:235]}"(q4[6]), "{v[236:239]}"(q4[7]),
          "{v104}"(erro0), "{v107}"(erro1));
}

/**
 * Recorrência delta de uma cabeça V para os tokens de um lançamento, com a aritmética de recorrencia_cabeca<T,4>.
 * @tparam PROJECAO_BLOCADA lê a bijeção da projeção e reconstrói o estado inicial por transporte inteiro, sem mudar contas.
 * @tparam EXTREMOS_FUNDIDOS lê os bancos de produção na primeira faixa e escreve neles na segunda.
 * @param proj projeção F32[tokens][16480] lógica na ordem de produção qkv|z|b|a.
 * @param inicioProjecao token inicial da faixa no bloco completo, somente na representação blocada.
 * @param tokens tokens do lançamento, em sequência (1 ou mais)
 * @param h cabeça V (0 a 47)
 * @param p pesos fixos da camada
 * @param conv_ent histórico da conv de entrada [10240][3]
 * @param conv_sai histórico da conv de saída [10240][3], distinto da entrada
 * @param estado estado F32[48][128][128], lido e regravado no lugar
 * @param y saída BF16[tokens][6144] do lançamento
 * @param eps eps da norma RMS
 * @param lds rascunho de LDS do bloco
 * @param checkpoint estado de produção [48][4][128][32] usado somente nos extremos fundidos.
 * @param anelConv histórico de produção [10240][8] usado somente nos extremos fundidos.
 * @param inicioHistorico posição do histórico antigo no anel de produção.
 * @return void
 * @throws Não lança.
 * @llmdoc Thread x: lane de cálculo das colunas V j = x/4 e j + METADE_COLUNAS_GDN
 *   nas linhas k da parte x%4 (2×32 FP32 do estado em oito tuplas de VGPRs fixos,
 *   v[112:175], no mapa de posicao_s_gdn; o núcleo de cada token é avancar_fase1_gdn e
 *   avancar_fase2_gdn, em VOPD). Mesmas operações FP32
 *   por elemento, na mesma ordem da produção, cada coluna com a sua cadeia: conv por
 *   fma a partir do produto do mais antigo; q = s·sigmoid(s); normas L2 pela
 *   borboleta da wave sobre 32 colunas consecutivas e soma dos 4 grupos a partir de
 *   0; S ← S·e^g; Sᵀk como cadeia de fma das 32 linhas da parte e soma das partes a
 *   partir de 0 (somar_quadra); erro = fma(s_v, sigmoid(s_v), −(Sᵀk·escala_k))·β·escala_k;
 *   S ← fma(k, erro, S); o = Sᵀq do mesmo modo, ·escala_q (no publicar_lote, sobre a
 *   soma de quadra que o token gravou); RMS por borboleta de o² nos
 *   mesmos grupos de 32 colunas e fma(soma, 1/128, eps). escala_k, β, e^g e os
 *   32 k/q da parte são lidos uma vez por token e servem às duas colunas (mesmos
 *   bits que a leitura por coluna). As escalas L2 (1/√(Σk²+1e-6) e
 *   (1/√128)/√(Σq²+1e-6), somas a partir de 0 na ordem dos grupos) saem uma vez por
 *   lote, uma por lane (calcular_escalas_lote, que também lê e^g e β do lote, um token
 *   por lane; cada token os tira por readlane em SGPR), e a sigmoide de s_v sai uma vez por
 *   coluna e token, na wave dona da coluna (calcular_sigmoides_v_lote): mesmas
 *   operações sobre as mesmas entradas, logo os mesmos bits que o cálculo por token
 *   e por lane. Preparo de um lote (papel = x/128): o papel 0
 *   faz conv/SiLU/soma de wave de q da linha x%128 e a conv da coluna v x%128; o
 *   papel 1 a de k da linha x%128 (mesma lane e grupo da referência) e, nas
 *   LOTE_GDN primeiras threads, o decaimento/β de um token; cada canal guarda o seu
 *   histórico em registradores. Por lote: cargas cruas do lote seguinte pedidas
 *   antes dos tokens do atual; escalas e sigmoides de s_v do atual; tokens do atual
 *   sem barreira (desenrolados, com saída antecipada no lote parcial); preparo do seguinte
 *   no outro slot; uma barreira; saída do atual
 *   (uma wave por token, com as 4 borboletas da norma e as 128 colunas). Cada área
 *   de LDS de um slot só é regravada por outra wave depois da barreira que sucede a
 *   última leitura dela; a metade [2..3] do quadraV do slot passa de sigmoide a saída dentro
 *   da mesma wave, na ordem de programa (a LDS atende as instruções de uma wave em ordem). Só a cabeça
 *   h ≡ 0 (mod 3) grava o histórico q/k da cabeça K.
 *   No prólogo blocado, a via v lê a parte v/8 e a coluna local v%8 da mesma wave.
 *   A fonte s=8*(v%4)+v/4 satisfaz s/8=v%4 e s%8=v/4: seu endereço é o antigo
 *   endereço da via receptora. Todas as 32 fontes estão definidas e convergentes; os bits
 *   retornam a blocoS[b][posicao_s_gdn(c,r)] antes das contas. S_global, participantes FP,
 *   alinhamento escalar e participantes FP são preservados, sem LDS ou barreira nova. Nos extremos fundidos,
 *   o passo em k é 32 no checkpoint e 128 no plano; as duas colunas estão a 64 elementos no plano e a dois
 *   grupos inteiros no checkpoint. O histórico usa as posições +0..+2 do anel na primeira faixa e +3..+5
 *   na escrita da segunda. Nenhuma seleção de banco entra no laço de tokens.
 */
template <bool PROJECAO_BLOCADA = false, bool EXTREMOS_FUNDIDOS = false>
__device__ __forceinline__ void recorrer_cabeca_lotes(const float* __restrict__ proj, uint32_t tokens, int h,
    const f3_gdn::ParametrosGDN& p, const float* __restrict__ conv_ent, float* __restrict__ conv_sai,
    float* __restrict__ estado, uint16_t* __restrict__ y, float eps, LDSRecorrenciaGDN& lds,
    uint32_t inicioProjecao = 0, float* checkpoint = nullptr, float* anelConv = nullptr, uint32_t inicioHistorico = 0) {
    static_assert(!EXTREMOS_FUNDIDOS || PROJECAO_BLOCADA, "extremos fundidos requerem projeção blocada");
    using f3_gdn::DIM;
    using f3_gdn::ONDA;
    constexpr int C = COLUNAS_POR_VIA_GDN;
    const int x = int(threadIdx.x);
    const int parte = x % PARTES_GDN;
    const int j = x / PARTES_GDN;
    const int onda = x / ONDA;
    const int via = x % ONDA;
    const bool primeiraVia = via == 0;
    const int kh = h / (f3_gdn::CABECAS_V / f3_gdn::CABECAS_K);
    const int papel = x / DIM;
    const int linha = x % DIM;
    const bool convoluiV = papel == 0;
    const int canal = papel == 0 ? kh * DIM + linha : f3_gdn::DK + kh * DIM + linha;
    const int canalV = 2 * f3_gdn::DK + h * DIM + linha;
    const int tokenPortas = x - PRIMEIRA_THREAD_PORTAS_GDN;
    const bool calculaPortas = tokenPortas >= 0 && tokenPortas < LOTE_GDN;
    const int tokenSaida = onda / ONDAS_SAIDA_POR_TOKEN_GDN;
    const int primeiraColunaSaida = (onda % ONDAS_SAIDA_POR_TOKEN_GDN) * COLUNAS_SAIDA_POR_ONDA_GDN + via;

    /**
     * Obtém os três valores crus que precedem a faixa deste canal.
     * @param canalHistorico canal q, k ou v no leiaute de produção.
     * @param i deslocamento de 0 a 2 dentro do histórico.
     * @return Palavra F32 original, sem operações em ponto flutuante.
     * @throws Não lança.
     * @llmdoc Sem registros vivos, a primeira faixa lê a mesma posição do anel que a importação copiaria.
     */
    const auto ler_historico = [&](int canalHistorico, int i) __attribute__((always_inline)) {
        if constexpr (EXTREMOS_FUNDIDOS) {
            if (inicioProjecao == 0)
                return anelConv[size_t(canalHistorico) * 8 + ((inicioHistorico + uint32_t(i)) & 7u)];
        }
        return conv_ent[size_t(canalHistorico) * f3_gdn::HIST + i];
    };
    float hist[f3_gdn::HIST], wc[4], histV[f3_gdn::HIST]{}, wcV[4]{};
    {
        if constexpr (EXTREMOS_FUNDIDOS) {
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) hist[i] = ler_historico(canal, i);
        } else {
            const float* hc = conv_ent + size_t(canal) * f3_gdn::HIST;
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) hist[i] = hc[i];
        }
        const float4 w4 = *reinterpret_cast<const float4*>(p.conv + size_t(canal) * 4);
        wc[0] = w4.x; wc[1] = w4.y; wc[2] = w4.z; wc[3] = w4.w;
    }
    if (convoluiV) {
        if constexpr (EXTREMOS_FUNDIDOS) {
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) histV[i] = ler_historico(canalV, i);
        } else {
            const float* hc = conv_ent + size_t(canalV) * f3_gdn::HIST;
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) histV[i] = hc[i];
        }
        const float4 w4 = *reinterpret_cast<const float4*>(p.conv + size_t(canalV) * 4);
        wcV[0] = w4.x; wcV[1] = w4.y; wcV[2] = w4.z; wcV[3] = w4.w;
    }
    float* S_global = estado + (size_t(h) * DIM + parte * FATIA_GDN) * DIM + j;
    Tupla8GDN blocoS[BLOCOS_S_GDN];
    if constexpr (PROJECAO_BLOCADA) {
        const int parteLeitura = via / 8;
        const int colunaLeitura = onda * 8 + via % 8;
        const int viaOrigemEstado = 8 * (via % 4) + via / 4;
        const bool lerCheckpoint = EXTREMOS_FUNDIDOS && inicioProjecao == 0;
        const int passoLinha = lerCheckpoint ? 32 : DIM;
        const int passoColuna = lerCheckpoint ? 2 * DIM * 32 : METADE_COLUNAS_GDN;
        const float* estadoLeitura = lerCheckpoint ?
            checkpoint + ((size_t(h) * 4 + colunaLeitura / 32) * DIM + parteLeitura * FATIA_GDN) * 32 + colunaLeitura % 32 :
            estado + (size_t(h) * DIM + parteLeitura * FATIA_GDN) * DIM + colunaLeitura;
#pragma unroll
        for (int b = 0; b < BLOCOS_S_GDN; ++b)
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const uint32_t bitsEstado = __builtin_bit_cast(uint32_t,
                        estadoLeitura[(4 * b + r) * passoLinha + c * passoColuna]);
                    const uint32_t bitsOriginais = __shfl(bitsEstado, viaOrigemEstado, ONDA);
                    blocoS[b][posicao_s_gdn(c, r)] = __builtin_bit_cast(float, bitsOriginais);
                }
    } else {
#pragma unroll
    for (int b = 0; b < BLOCOS_S_GDN; ++b)
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < C; ++c)
                blocoS[b][posicao_s_gdn(c, r)] = S_global[(4 * b + r) * DIM + c * METADE_COLUNAS_GDN];
    }
    const float decaimento_base = -__expf(p.alog[h]);
    const float dtb = p.dtb[h];
    float normwSaida[SAIDAS_POR_VIA_GDN];
#pragma unroll
    for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) normwSaida[m] = p.normw[primeiraColunaSaida + m * ONDA];

    /**
     * Avança uma conv curta da thread num token.
     * @param hs histórico do canal (três valores), andado no lugar
     * @param w pesos da conv do canal
     * @param novo valor cru do token
     * @return pré-ativação s da conv
     * @throws Não lança.
     * @llmdoc s = h0·w0, depois fma de h1, h2 e do novo; o histórico anda uma posição.
     */
    const auto convoluir = [](float (&hs)[f3_gdn::HIST], const float (&w)[4], float novo)
        __attribute__((always_inline)) {
        float s = hs[0] * w[0];
        s = __builtin_fmaf(hs[1], w[1], s);
        s = __builtin_fmaf(hs[2], w[2], s);
        s = __builtin_fmaf(novo, w[3], s);
        hs[0] = hs[1];
        hs[1] = hs[2];
        hs[2] = novo;
        return s;
    };
    /** Bytes de uma linha da projeção. */
    constexpr uint32_t BYTES_LINHA_GDN = uint32_t(f3_gdn::LINHAS_IN * sizeof(float));
    /** Deslocamentos em bytes, dentro da linha do token, dos canais que esta thread lê (32 bits, fixos no bloco). */
    const uint32_t deslocamentoCanal = uint32_t(canal) * uint32_t(sizeof(float));
    const uint32_t deslocamentoCanalV = uint32_t(canalV) * uint32_t(sizeof(float));
    const uint32_t deslocamentoZ = uint32_t(f3_gdn::LINHA_Z + h * DIM + primeiraColunaSaida) * uint32_t(sizeof(float));
    const uint32_t deslocamentoA = uint32_t(LINHA_A_PRODUCAO + h) * uint32_t(sizeof(float));
    const uint32_t deslocamentoB = uint32_t(LINHA_B_PRODUCAO + h) * uint32_t(sizeof(float));
    /**
     * Pede à memória global os valores crus de um lote que esta thread consome.
     * @param t0 primeiro token do lote no lançamento
     * @param n tokens do lote (1 a LOTE_GDN)
     * @return cargas do lote: bruto/brutoV/z dos tokens tt < n (z do token tokenSaida < n); os tokens tt ≥ n de um
     *   lote parcial levam os valores da linha do token n − 1 (e z, se tokenSaida ≥ n), que ninguém lê; brutoV das
     *   threads que não convoluem v leva o canal v da sua linha, que ninguém lê; a/b valem para a thread de portas
     *   do token tokenPortas < n
     * @llmdoc Cópia de bits da ordem de produção; chamada antes dos tokens do lote anterior para as cargas correrem
     *   sob eles. Na representação blocada, os mesmos tokens/canais são lidos pela bijeção do produtor;
     *   inicioProjecao é somado ao token já limitado antes do mapeamento. Na representação linear,
     *   toda carga é incondicional e sai com saddr: a linha do token tt é min(tt, n − 1) (uniforme; endereço
     *   sempre dentro da projeção, sem desvio por token nem zeragem) presa em SGPR, e o canal é um deslocamento de 32
     *   bits refeito por lote (renovar_deslocamento_GDN). Para tt < n os mesmos endereços de antes. Os valores de
     *   tt ≥ n só alimentam posições de LDS de tokens que ninguém lê (qk/normas/somaV/sigmoides de tt ≥ n), e o
     *   histórico do lote parcial continua recuado pelos valores crus de tt < n (recuar_historico lê brutos[n − 3..
     *   n − 1]). a/b são lidos por TODAS as threads, na linha tokenPortas (thread de portas viva) ou na linha 0 do
     *   lote (as demais; valor descartado).
     *   Somente com n=8 e (inicioProjecao+t0)%8=0, duas cópias privadas de quatro F32
     *   por paridade substituem as cargas q/k em bruto. Para T=inicioProjecao+t0,
     *   T%16 em {0,8}, p em {0,1} e e em {0,1,2,3}, o mapa satisfaz
     *   F(T+2e+p,canal)=F(T+p,canal)+e sem cruzar o grupo. A soma precede o mapa.
     *   Todas as cargas brutoV continuam escalares e limitadas a n−1, sem mudar
     *   participantes ou valores descartados na E4. Nos
     *   extremos, só as ondas que convoluem V pedem esse operando em lotes completos e
     *   alinhados; as demais recebem um valor sem consumidor. q/k e a/b/z não mudam.
     * @throws Não lança.
     */
    const auto pedir_lote = [&](uint32_t t0, int n) __attribute__((always_inline)) {
        CargaLoteGDN c;
        if constexpr (PROJECAO_BLOCADA) {
            /**
             * Lê o mesmo canal do token lógico pela bijeção do produtor.
             * @param token token dentro da faixa corrente, depois do clamp original.
             * @param canalLer canal lógico original.
             * @return Os mesmos bits F32 publicados para o elemento lógico.
             * @throws Não lança.
             * @llmdoc inicioProjecao é local do bloco de projeção, não a posição do contexto.
             *   Soma-se antes do mapeamento; não há deslocamento linear da base.
             */
            const auto ler_canal = [&](uint32_t token, uint32_t canalLer) __attribute__((always_inline)) {
                return proj[prefill_denso::posicao_projecao_GDN_blocada(
                    inicioProjecao + token, canalLer, uint32_t(f3_gdn::LINHAS_IN))];
            };
            if (n == LOTE_GDN && ((inicioProjecao + t0) & 7u) == 0) {
#pragma unroll
                for (int paridade = 0; paridade < 2; ++paridade) {
                    float brutosParidade[4];
                    const uint32_t primeiroToken = inicioProjecao + t0 + uint32_t(paridade);
                    const size_t posicaoCanal = prefill_denso::posicao_projecao_GDN_blocada(
                        primeiroToken, uint32_t(canal), uint32_t(f3_gdn::LINHAS_IN));
                    __builtin_memcpy(brutosParidade, proj + posicaoCanal, sizeof(brutosParidade));
#pragma unroll
                    for (int elemento = 0; elemento < 4; ++elemento)
                        c.bruto[2 * elemento + paridade] = brutosParidade[elemento];
                }
                if constexpr (EXTREMOS_FUNDIDOS) {
                    static_assert(DIM % ONDA == 0);
                    // As vias da onda têm o mesmo papel; só ondas de q fazem a conv de V.
                    const bool ondaConvoluiV = int(__builtin_amdgcn_readfirstlane(x)) < DIM;
                    if (ondaConvoluiV) {
                        if constexpr (propriedades_modelo::GDN_F3) {
#pragma unroll
                            for (int paridade = 0; paridade < 2; ++paridade) {
                                float brutosVParidade[4];
                                const uint32_t primeiroToken = inicioProjecao + t0 + uint32_t(paridade);
                                const size_t posicaoCanalV = prefill_denso::posicao_projecao_GDN_blocada(
                                    primeiroToken, uint32_t(canalV), uint32_t(f3_gdn::LINHAS_IN));
                                __builtin_memcpy(brutosVParidade, proj + posicaoCanalV, sizeof(brutosVParidade));
#pragma unroll
                                for (int elemento = 0; elemento < 4; ++elemento)
                                    c.brutoV[2 * elemento + paridade] = brutosVParidade[elemento];
                            }
                        } else {
#pragma unroll
                            for (int tt = 0; tt < LOTE_GDN; ++tt)
                                c.brutoV[tt] = ler_canal(t0 + uint32_t(tt), uint32_t(canalV));
                        }
                    } else {
#pragma unroll
                        for (int tt = 0; tt < LOTE_GDN; ++tt)
                            c.brutoV[tt] = 0.0f;
                    }
                } else
                {
#pragma unroll
                    for (int tt = 0; tt < LOTE_GDN; ++tt) {
                        const uint32_t token = t0 + uint32_t(tt < n ? tt : n - 1);
                        c.brutoV[tt] = ler_canal(token, uint32_t(canalV));
                    }
                }
            } else {
#pragma unroll
                for (int tt = 0; tt < LOTE_GDN; ++tt) {
                    const uint32_t token = t0 + uint32_t(tt < n ? tt : n - 1);
                    c.bruto[tt] = ler_canal(token, uint32_t(canal));
                    c.brutoV[tt] = ler_canal(token, uint32_t(canalV));
                }
            }
            if constexpr (propriedades_modelo::GDN_F3) {
                if (__builtin_amdgcn_readfirstlane(onda) == PRIMEIRA_THREAD_PORTAS_GDN / ONDA) {
                    const int linhaPortas = calculaPortas && tokenPortas < n ? tokenPortas : 0;
                    c.a = ler_canal(t0 + uint32_t(linhaPortas), uint32_t(LINHA_A_PRODUCAO + h));
                    c.b = ler_canal(t0 + uint32_t(linhaPortas), uint32_t(LINHA_B_PRODUCAO + h));
                } else {
                    c.a = 0.0f;
                    c.b = 0.0f;
                }
            } else {
                const int linhaPortas = calculaPortas && tokenPortas < n ? tokenPortas : 0;
                c.a = ler_canal(t0 + uint32_t(linhaPortas), uint32_t(LINHA_A_PRODUCAO + h));
                c.b = ler_canal(t0 + uint32_t(linhaPortas), uint32_t(LINHA_B_PRODUCAO + h));
            }
            const uint32_t tokenZ = t0 + uint32_t(tokenSaida < n ? tokenSaida : n - 1);
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m)
                c.z[m] = ler_canal(tokenZ, uint32_t(f3_gdn::LINHA_Z + h * DIM + primeiraColunaSaida + m * ONDA));
            return c;
        }
        const uint32_t dCanal = renovar_deslocamento_GDN(deslocamentoCanal, t0);
        const uint32_t dCanalV = renovar_deslocamento_GDN(deslocamentoCanalV, t0);
        /**
         * Localiza uma linha válida na projeção linear do lote.
         * @param tt posição lógica do token no lote.
         * @return Base global uniforme da linha limitada a n−1.
         * @throws Não lança.
         * @llmdoc Conserva a carga substituta para tokens descartados e a base presa em SGPR.
         */
        const auto linha_token = [&](int tt) __attribute__((always_inline)) {
            return prender_endereco_SGPR_GDN(
                (ByteGlobalGDN*)(proj) + size_t(t0 + uint32_t(tt < n ? tt : n - 1)) * BYTES_LINHA_GDN);
        };
#pragma unroll
        for (int tt = 0; tt < LOTE_GDN; ++tt) {
            ByteGlobalGDN* fila = linha_token(tt);
            c.bruto[tt] = ler_global_GDN(fila, dCanal);
            c.brutoV[tt] = ler_global_GDN(fila, dCanalV);
        }
        ByteGlobalGDN* linha0 = linha_token(0);
        const int linhaPortas = calculaPortas && tokenPortas < n ? tokenPortas : 0;
        const uint32_t dPortas = renovar_deslocamento_GDN(uint32_t(linhaPortas) * BYTES_LINHA_GDN, t0);
        c.a = ler_global_GDN(linha0, dPortas + deslocamentoA);
        c.b = ler_global_GDN(linha0, dPortas + deslocamentoB);
        const uint32_t dZ = renovar_deslocamento_GDN(
            uint32_t(tokenSaida < n ? tokenSaida : n - 1) * BYTES_LINHA_GDN + deslocamentoZ, t0);
#pragma unroll
        for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m)
            c.z[m] = ler_global_GDN(linha0, dZ + uint32_t(m * ONDA) * uint32_t(sizeof(float)));
        return c;
    };
    /**
     * Calcula e publica no slot dado tudo do lote que não depende do estado.
     * @param c cargas cruas do lote
     * @param slot slot de LDS do lote
     * @param n tokens do lote (1 a LOTE_GDN), uniforme no bloco
     * @return void
     * @throws Não lança.
     * @llmdoc Papéis 0/1: q ou k = s·sigmoid(s) e soma de wave de q² ou k²
     *   (fixar_arredondado + somar_onda_gdn, lane = linha % 32 como na referência);
     *   papel 0 também a pré-ativação s da conv v; portas (papel 1):
     *   e^(−e^A_log·softplus(a+dt_bias)) e sigmoid(b). Tokens em ordem, cada canal
     *   com o seu histórico. Os LOTE_GDN tokens são calculados sempre, sem desvio por
     *   token, e a primeira lane grava as normas depois do último: as cadeias
     *   independentes dos tokens (conv, sigmoide IEEE, quadrado, borboleta) ficam num só
     *   bloco básico e o compilador as intercala em vez de pagar a latência de cada uma
     *   em série. Num lote parcial (só o último de um lançamento) os tokens tt ≥ n
     *   convoluem o zero da carga e gravam qk/normas/somaV de tokens que ninguém lê
     *   (o laço de tokens, as escalas usadas, as sigmoides usadas e a saída só tocam
     *   tt < n), e o histórico volta aos três valores crus que terminam no token n − 1
     *   (fila histórico inicial + cargas, sem índice dinâmico). Para tt < n, mesmas
     *   operações sobre as mesmas entradas e cada posição lida gravada uma vez antes da
     *   barreira: os mesmos bits.
     */
    const auto preparar_lote = [&](const CargaLoteGDN& c, int slot, int n) __attribute__((always_inline)) {
        /**
         * Volta um histórico de conv aos três valores crus que terminam no token n − 1 do lote.
         * @param hs histórico já andado LOTE_GDN posições
         * @param inicial histórico antes do lote
         * @param brutos valores crus do lote
         * @return void
         * @throws Não lança.
         * @llmdoc Só para n < LOTE_GDN (uniforme no bloco). A fila é inicial[0..2], brutos[0..7]; o histórico
         *   certo é fila[n], fila[n+1], fila[n+2]. Índices constantes por n: sem scratch.
         */
        const auto recuar_historico = [&](float (&hs)[f3_gdn::HIST], const float (&inicial)[f3_gdn::HIST],
                                          const float (&brutos)[LOTE_GDN]) __attribute__((always_inline)) {
#pragma unroll
            for (int m = 1; m < LOTE_GDN; ++m) {
                if (n != m) continue;
#pragma unroll
                for (int i = 0; i < f3_gdn::HIST; ++i)
                    hs[i] = m + i < f3_gdn::HIST ? inicial[m + i] : brutos[m + i - f3_gdn::HIST];
            }
        };
        float histInicial[f3_gdn::HIST];
#pragma unroll
        for (int i = 0; i < f3_gdn::HIST; ++i) histInicial[i] = hist[i];
        float somaOnda[LOTE_GDN];
        float preAtivacao[LOTE_GDN], inversoSigmoide[LOTE_GDN];
#pragma unroll
        for (int tt = 0; tt < LOTE_GDN; ++tt) preAtivacao[tt] = convoluir(hist, wc, c.bruto[tt]);
        inverter_logisticas_gdn(preAtivacao, inversoSigmoide);
#pragma unroll
        for (int tt = 0; tt < LOTE_GDN; ++tt) {
            const float valor = preAtivacao[tt] * inversoSigmoide[tt];
            lds.qk[slot][tt][papel][linha / FATIA_GDN][linha % FATIA_GDN] = valor;
            somaOnda[tt] = somar_onda_gdn(fixar_arredondado(valor * valor));
        }
        if (primeiraVia) {
#pragma unroll
            for (int tt = 0; tt < LOTE_GDN; ++tt) lds.normas[slot][tt][2 * (linha / ONDA) + papel] = somaOnda[tt];
        }
        if (n < LOTE_GDN) recuar_historico(hist, histInicial, c.bruto);
        if (convoluiV) {
            float histVInicial[f3_gdn::HIST];
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) histVInicial[i] = histV[i];
#pragma unroll
            for (int tt = 0; tt < LOTE_GDN; ++tt)
                lds.quadraV[slot][tt][linha % METADE_COLUNAS_GDN][linha / METADE_COLUNAS_GDN] =
                    convoluir(histV, wcV, c.brutoV[tt]);
            if (n < LOTE_GDN) recuar_historico(histV, histVInicial, c.brutoV);
        } else if (calculaPortas && tokenPortas < n) {
            {
                const float g = decaimento_base * f3_gdn::softplus(prender_carga_gdn(c.a) + dtb);
                lds.portas[slot][tokenPortas][0] = __expf(g);
                lds.portas[slot][tokenPortas][1] = f3_gdn::sigmoide(prender_carga_gdn(c.b));
            }
        }
    };
    /**
     * Calcula numa wave as escalas L2 de k e de q de todos os tokens de um lote e lê e^g e β do lote, um token por lane.
     * @param slot slot de LDS do lote, com as normas e as portas já publicadas antes da última barreira
     * @return EscalasLoteGDN com, na lane l < LOTE_GDN, os valores do token l; nas outras lanes e nos tokens além do
     *   lote, valores que ninguém lê
     * @throws Não lança.
     * @llmdoc Norma = 0 + Σ_grupo normas[grupo] na ordem dos grupos, + 1e-6, √ e a
     *   divisão (1 para k, 1/√128 para q): as mesmas operações correntamente
     *   arredondadas da forma por token; só muda a lane que as faz. Cada lane calcula uma escala (lane l: token
     *   l % LOTE_GDN, k se (l / LOTE_GDN) % 2 = 0, senão q) e a de q chega às lanes 0..LOTE_GDN−1 por um DPP
     *   row_xmask:8 (cópia de bits da lane l ^ 8). e^g e β são cópias de bits das portas. Cada token as tira por
     *   readlane com a mesma lane tt, em SGPR, sem LDS nem conta de lane por token.
     */
    const auto calcular_escalas_lote = [&](int slot) __attribute__((always_inline)) {
        const int tokenEscala = via % LOTE_GDN;
        const int ehQ = (via / LOTE_GDN) % 2;
        float norma = 0.f;
#pragma unroll
        for (int i = 0; i < GRUPOS_NORMA_GDN; ++i) norma += lds.normas[slot][tokenEscala][2 * i + 1 - ehQ];
        const float numerador = ehQ ? 0.08838834764831845f : 1.f;   // 1/sqrt(128) da referência em q
        EscalasLoteGDN e;
        bool escalaIEEE;
        e.escalaK = dividir_escala_gdn(numerador, sqrtf(norma + 1e-6f), escalaIEEE);
        (void)escalaIEEE;
        e.escalaQ = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(e.escalaK), 0x160 + LOTE_GDN, 0xf, 0xf, false));
        e.decai = lds.portas[slot][tokenEscala][0];
        e.beta = lds.portas[slot][tokenEscala][1];
        return e;
    };
    /**
     * Grava ao lado de somaV, no leiaute por quadra do slot, a sigmoide de s_v das colunas desta wave, para os
     * LOTE_GDN tokens do lote.
     * @param slot slot de LDS do lote, com somaV já publicada antes da última barreira
     * @return void
     * @throws Não lança.
     * @llmdoc Sem desvio entre as sigmoides da lane, que se intercalam: o preparo grava somaV
     *   dos LOTE_GDN tokens mesmo num lote parcial, e as sigmoides de tokens tt ≥ n caem em
     *   quadraV[slot][tt], que ninguém lê. O índice e = via + ONDA·r é a coluna local e % COLUNAS_POR_ONDA_GDN do
     *   token e / COLUNAS_POR_ONDA_GDN; a coluna local cl é a coluna c = cl / (ONDA/PARTES_GDN) da quadra
     *   j = onda·(ONDA/PARTES_GDN) + cl % (ONDA/PARTES_GDN), ou seja, a coluna V j + c·METADE_COLUNAS_GDN:
     *   exatamente as colunas das quadras desta wave. Então cada quadraV[slot][t][j][2 + c] só é tocado por uma
     *   wave no lote: gravado aqui, lido no token t e depois sobrescrito pela saída do mesmo token. A posição
     *   ficou livre na barreira anterior (a última leitura, publicar_lote de dois lotes atrás, a precede). O asm
     *   com clobber de memória impede o compilador de levar as leituras dos tokens para antes destas gravações;
     *   a LDS mantém a ordem da wave.
     */
    const auto calcular_sigmoides_v_lote = [&](int slot) __attribute__((always_inline)) {
        constexpr int QUADRAS = ONDA / PARTES_GDN;
        float somasV[SIGMOIDES_POR_VIA_GDN], inversos[SIGMOIDES_POR_VIA_GDN];
#pragma unroll
        for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) {
            const int e = via + ONDA * r;
            const int cl = e % COLUNAS_POR_ONDA_GDN;
            somasV[r] = lds.quadraV[slot][e / COLUNAS_POR_ONDA_GDN][onda * QUADRAS + cl % QUADRAS][cl / QUADRAS];
        }
        inverter_logisticas_gdn(somasV, inversos);
#pragma unroll
        for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) {
            const int e = via + ONDA * r;
            const int cl = e % COLUNAS_POR_ONDA_GDN;
            lds.quadraV[slot][e / COLUNAS_POR_ONDA_GDN][onda * QUADRAS + cl % QUADRAS][C + cl / QUADRAS] = inversos[r];
        }
        asm volatile("" ::: "memory");
    };
    /**
     * Avança o estado das colunas/parte da thread num token já preparado.
     * @param slot slot de LDS do lote
     * @param tt token dentro do lote
     * @param e resultado de calcular_escalas_lote do lote
     * @return void
     * @throws Não lança.
     * @llmdoc Sem barreira: Sᵀk e Sᵀq das 4 partes somam na quadra por DPP. escala_k, e^g e β vêm por readlane da
     *   lane tt (SGPR); −escala_k é a negação de bits. somaV e a sigmoide das duas colunas chegam numa leitura b128
     *   do quadraV, pedida antes das de k e q: um asm volatile com clobber de memória (sem instrução) prende essa
     *   ordem, e a espera pelos k cobre a quadra, sem espera própria antes do erro. Os 32 k da parte são lidos uma
     *   vez e ficam em registradores até a atualização; cada coluna tem a sua cadeia de fma, na ordem das linhas.
     *   As 4 lanes da quadra gravam, sem desvio, a mesma soma de quadra Sᵀq das duas colunas (as somas de quadra
     *   são as mesmas operações nas 4 lanes) no mesmo endereço, uma gravação b64 por cima da sigmoide de s_v que o
     *   token acabou de ler; a escala_q é aplicada no publicar_lote. Com tt constante (tokens do lote desenrolados),
     *   a lane do readlane e os deslocamentos da LDS saem como imediatos.
     */
    const auto avancar_token = [&](int slot, int tt, const EscalasLoteGDN& e) __attribute__((always_inline)) {
        const float escala_k = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(e.escalaK), tt));
        const float decai = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(e.decai), tt));
        const float beta = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(e.beta), tt));
        const Tupla4GDN quadra = *reinterpret_cast<const Tupla4GDN*>(lds.quadraV[slot][tt][j]);
        asm volatile("" ::: "memory");
        const Tupla4GDN* kf = reinterpret_cast<const Tupla4GDN*>(lds.qk[slot][tt][1][parte]);
        const Tupla4GDN* qf = reinterpret_cast<const Tupla4GDN*>(lds.qk[slot][tt][0][parte]);
        Tupla4GDN k4[FATIA_GDN / 4], q4[FATIA_GDN / 4];
#pragma unroll
        for (int i = 0; i < FATIA_GDN / 4; ++i) {
            k4[i] = kf[i];
            q4[i] = qf[i];
        }
        float kv[C];
        avancar_fase1_gdn(blocoS, k4, decai, kv[0], kv[1]);
#pragma unroll
        for (int c = 0; c < C; ++c) kv[c] = somar_quadra(kv[c]);
        float erro_k[C], o[C];
        calcular_erro_gdn(kv[0], kv[1], quadra, -escala_k, beta, escala_k, erro_k[0], erro_k[1]);
        avancar_fase2_gdn(blocoS, k4, q4, erro_k[0], erro_k[1], o[0], o[1]);
#pragma unroll
        for (int c = 0; c < C; ++c) o[c] = somar_quadra(o[c]);
        Tupla2GDN saida;
        saida[0] = o[0];
        saida[1] = o[1];
        *reinterpret_cast<Tupla2GDN*>(&lds.quadraV[slot][tt][j][C]) = saida;
    };
    /**
     * Grava a saída BF16 das colunas desta lane para o token da wave no lote.
     * @param slot slot de LDS do lote
     * @param t0 primeiro token do lote no lançamento
     * @param n tokens do lote, uniforme no bloco
     * @param z portas z das colunas da lane, pedidas com o lote
     * @param escalaQ escala_q do token tokenSaida (SGPR, tirada por readlane das escalas do lote)
     * @return void
     * @throws Não lança.
     * @llmdoc o = Sᵀq·escala_q, com Sᵀq a soma de quadra que o token gravou em
     *   quadraV[slot][t][col % METADE_COLUNAS_GDN][C + col / METADE_COLUNAS_GDN]: o mesmo produto que o token fazia
     *   antes de gravar, agora uma vez por lote e onda. soma = 0 + Σ_grupo somar_onda_gdn(o²) dos 4 grupos de 32 colunas
     *   em ordem; saída = o·rsqrt(fma(soma, 1/128, eps))·w·sigmoid(z). Wave inteira ou nenhuma lane.
     */
    const auto publicar_lote = [&](int slot, uint32_t t0, int n, const float (&z)[SAIDAS_POR_VIA_GDN], float escalaQ)
        __attribute__((always_inline)) {
        if (tokenSaida >= n) return;
        /**
         * Lê a soma de quadra de uma coluna e aplica a escala original de q.
         * @param coluna coluna lógica da cabeça V.
         * @return Produto F32 na mesma ordem do publicador.
         * @throws Não lança.
         * @llmdoc Mantém o slot, o token da wave e o endereço original da LDS.
         */
        const auto saida_o = [&](int coluna) __attribute__((always_inline)) {
            return lds.quadraV[slot][tokenSaida][coluna % METADE_COLUNAS_GDN][C + coluna / METADE_COLUNAS_GDN] *
                   escalaQ;
        };
        float soma = 0.f;
#pragma unroll
        for (int i = 0; i < GRUPOS_NORMA_GDN; ++i) {
            const float oi = saida_o(i * ONDA + via);
            soma += somar_onda_gdn(fixar_arredondado(oi * oi));
        }
        const float fator = rsqrtf(__builtin_fmaf(soma, 1.f / DIM, eps));
        float sigmoidesZ[SAIDAS_POR_VIA_GDN];
        inverter_logisticas_gdn(z, sigmoidesZ);
#pragma unroll
        for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) {
            const int coluna = primeiraColunaSaida + m * ONDA;
            const float saida = saida_o(coluna) * fator * normwSaida[m] * sigmoidesZ[m];
            y[size_t(t0 + uint32_t(tokenSaida)) * f3_gdn::DV + h * DIM + coluna] = f3_gdn::f32_para_bf16(saida);
        }
    };
    /**
     * Tokens de um lote.
     * @param lote índice do lote no lançamento
     * @return min(LOTE_GDN, tokens restantes)
     * @throws Não lança.
     * @llmdoc Uniforme no bloco; só o último lote do lançamento pode ser parcial.
     */
    const auto tokens_do_lote = [&](uint32_t lote) __attribute__((always_inline)) {
        const uint32_t restantes = tokens - lote * LOTE_GDN;
        return int(restantes < uint32_t(LOTE_GDN) ? restantes : uint32_t(LOTE_GDN));
    };
    /**
     * Saída de um lote, escalas L2 e sigmoides de s_v de outro, num só trecho reto depois da barreira.
     * @param slotSaida slot de LDS do lote publicado (o anterior), com as somas de quadra Sᵀq de todas as ondas
     * @param t0Saida primeiro token do lote publicado no lançamento
     * @param nSaida tokens do lote publicado; 0 não grava nada (primeiro lote do laço)
     * @param z portas z das colunas da lane no lote publicado
     * @param escalaQ escala_q do token tokenSaida do lote publicado (SGPR)
     * @param slot slot de LDS do lote corrente, com normas, portas e somaV publicadas antes da última barreira
     * @return EscalasLoteGDN do lote corrente, como calcular_escalas_lote
     * @throws Não lança.
     * @llmdoc As contas de publicar_lote, calcular_escalas_lote e calcular_sigmoides_v_lote, cada uma com as mesmas
     *   operações FP32 sobre as mesmas entradas e na mesma ordem por cadeia. Muda só onde elas ficam no programa:
     *   (1) todas as leituras da LDS (Sᵀq do lote publicado, normas e portas, somaV) antes de qualquer gravação do
     *   trecho; (2) as contas sem desvio entre as três partes, num bloco reto, para o escalonador intercalar as cadeias
     *   independentes; (3) uma guarda uniforme única para os nove quocientes (4 sigmoides de z, 4 de s_v e a escala): a
     *   onda toma a sequência de Newton se todos os y estão em [1, 2^126) e o denominador da escala em [2^−60, 2^120);
     *   senão toma a divisão IEEE nos nove. Dentro das faixas a sequência de Newton dá os bits da divisão IEEE
     *   (quociente_newton_unitario_gdn e quociente_newton_gdn), então a decisão conjunta devolve os bits que as três
     *   guardas separadas devolveriam. (4) As gravações: sigmoides de s_v no quadraV do slot corrente (posições [2..3],
     *   que só esta onda toca neste lote) e a saída BF16 só se tokenSaida < nSaida. Com nSaida = 0 as leituras e as
     *   contas da saída tocam valores que ninguém grava. O slot publicado é o outro slot: as gravações deste trecho
     *   (slot corrente) e as do preparo seguinte (posições [0..1] e áreas qk/normas/portas) não tocam as posições
     *   [2..3] lidas aqui antes da barreira que as libera. O asm com clobber de memória no fim impede o compilador de
     *   levar as leituras dos tokens para antes das gravações das sigmoides.
     */
    const auto fundir_pos_barreira_gdn = [&](int slotSaida, uint32_t t0Saida, int nSaida,
                                             const float (&z)[SAIDAS_POR_VIA_GDN], float escalaQ, int slot)
        __attribute__((always_inline)) {
        constexpr int QUADRAS = ONDA / PARTES_GDN;
        // Com GDN_F3 a saída o sai de dois pares float2 e serve à norma e à saída (oNorma); sem ela, oNorma e oSaida
        // são lidos elemento a elemento. O vetor que o modelo não usa não gera código.
        float oNorma[GRUPOS_NORMA_GDN], oSaida[SAIDAS_POR_VIA_GDN];
        if constexpr (propriedades_modelo::GDN_F3) {
            static_assert(ONDAS_SAIDA_POR_TOKEN_GDN == 1 && GRUPOS_NORMA_GDN == 4 && SAIDAS_POR_VIA_GDN == 4,
                          "otimização G2 assume 1 onda por token de saída (4 colunas por via)");
            static_assert(SIGMOIDES_POR_VIA_GDN == 4 && C == 2, "otimização G2 assume 4 sigmoides por via e C == 2");
            float2 parO0, parO1;
            __builtin_memcpy(&parO0, &lds.quadraV[slotSaida][tokenSaida][via][C], sizeof(float2));
            __builtin_memcpy(&parO1, &lds.quadraV[slotSaida][tokenSaida][via + ONDA][C], sizeof(float2));
            oNorma[0] = parO0.x * escalaQ;
            oNorma[1] = parO1.x * escalaQ;
            oNorma[2] = parO0.y * escalaQ;
            oNorma[3] = parO1.y * escalaQ;
        } else {
            const auto saida_o = [&](int coluna) __attribute__((always_inline)) {
                return lds.quadraV[slotSaida][tokenSaida][coluna % METADE_COLUNAS_GDN][C + coluna / METADE_COLUNAS_GDN] *
                       escalaQ;
            };
#pragma unroll
            for (int i = 0; i < GRUPOS_NORMA_GDN; ++i) oNorma[i] = saida_o(i * ONDA + via);
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) oSaida[m] = saida_o(primeiraColunaSaida + m * ONDA);
        }
        const int tokenEscala = via % LOTE_GDN;
        const int ehQ = (via / LOTE_GDN) % 2;
        float norma = 0.f;
#pragma unroll
        for (int i = 0; i < GRUPOS_NORMA_GDN; ++i) norma += lds.normas[slot][tokenEscala][2 * i + 1 - ehQ];
        EscalasLoteGDN e;
        e.decai = lds.portas[slot][tokenEscala][0];
        e.beta = lds.portas[slot][tokenEscala][1];
        float somasV[SIGMOIDES_POR_VIA_GDN];
        if constexpr (propriedades_modelo::GDN_F3) {
#pragma unroll
            for (int r = 0; r < SIGMOIDES_POR_VIA_GDN / 2; ++r) {
                const int idx = via + ONDA * r;
                const int tV = idx / QUADRAS;
                const int qV = onda * QUADRAS + idx % QUADRAS;
                float2 sv;
                __builtin_memcpy(&sv, &lds.quadraV[slot][tV][qV][0], sizeof(float2));
                somasV[2 * r] = sv.x;
                somasV[2 * r + 1] = sv.y;
            }
        } else {
#pragma unroll
            for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) {
                const int indice = via + ONDA * r;
                const int cl = indice % COLUNAS_POR_ONDA_GDN;
                somasV[r] = lds.quadraV[slot][indice / COLUNAS_POR_ONDA_GDN][onda * QUADRAS + cl % QUADRAS][cl / QUADRAS];
            }
        }
        float soma = 0.f;
#pragma unroll
        for (int i = 0; i < GRUPOS_NORMA_GDN; ++i) soma += somar_onda_gdn(fixar_arredondado(oNorma[i] * oNorma[i]));
        const float fator = rsqrtf(__builtin_fmaf(soma, 1.f / DIM, eps));
        float yZ[SAIDAS_POR_VIA_GDN], yV[SIGMOIDES_POR_VIA_GDN];
        uint32_t maior = 0u;
#pragma unroll
        for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) {
            yZ[m] = 1.f + __expf(-z[m]);
            const uint32_t bits = __float_as_uint(yZ[m]);
            maior = bits > maior ? bits : maior;
        }
#pragma unroll
        for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) {
            yV[r] = 1.f + __expf(-somasV[r]);
            const uint32_t bits = __float_as_uint(yV[r]);
            maior = bits > maior ? bits : maior;
        }
        const float numerador = ehQ ? 0.08838834764831845f : 1.f;   // 1/sqrt(128) da referência em q
        const float denominador = sqrtf(norma + 1e-6f);
        const uint32_t deslocado = __float_as_uint(denominador) - PISO_QUOCIENTE_ESCALA_GDN;
        const bool foraDaFaixa = maior >= TETO_RECIPROCO_LOGISTICO_GDN ||
                                 deslocado >= TETO_QUOCIENTE_ESCALA_GDN - PISO_QUOCIENTE_ESCALA_GDN;
        float inversoZ[SAIDAS_POR_VIA_GDN], inversoV[SIGMOIDES_POR_VIA_GDN];
        if (__builtin_amdgcn_ballot_w32(foraDaFaixa) == 0u) {
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) inversoZ[m] = quociente_newton_unitario_gdn(yZ[m]);
#pragma unroll
            for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) inversoV[r] = quociente_newton_unitario_gdn(yV[r]);
            e.escalaK = quociente_newton_gdn(numerador, denominador);
        } else {
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) inversoZ[m] = 1.f / yZ[m];
#pragma unroll
            for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) inversoV[r] = 1.f / yV[r];
            e.escalaK = numerador / denominador;
        }
        e.escalaQ = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(e.escalaK), 0x160 + LOTE_GDN, 0xf, 0xf, false));
        if constexpr (propriedades_modelo::GDN_F3) {
#pragma unroll
            for (int r = 0; r < SIGMOIDES_POR_VIA_GDN / 2; ++r) {
                const int idx = via + ONDA * r;
                const int tV = idx / QUADRAS;
                const int qV = onda * QUADRAS + idx % QUADRAS;
                const float2 iv = make_float2(inversoV[2 * r], inversoV[2 * r + 1]);
                __builtin_memcpy(&lds.quadraV[slot][tV][qV][C], &iv, sizeof(float2));
            }
        } else {
#pragma unroll
            for (int r = 0; r < SIGMOIDES_POR_VIA_GDN; ++r) {
                const int indice = via + ONDA * r;
                const int cl = indice % COLUNAS_POR_ONDA_GDN;
                lds.quadraV[slot][indice / COLUNAS_POR_ONDA_GDN][onda * QUADRAS + cl % QUADRAS][C + cl / QUADRAS] =
                    inversoV[r];
            }
        }
        if (tokenSaida < nSaida) {
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) {
                const int coluna = primeiraColunaSaida + m * ONDA;
                const float saida = (propriedades_modelo::GDN_F3 ? oNorma[m] : oSaida[m]) * fator * normwSaida[m] *
                                    inversoZ[m];
                y[size_t(t0Saida + uint32_t(tokenSaida)) * f3_gdn::DV + h * DIM + coluna] = f3_gdn::f32_para_bf16(saida);
            }
        }
        asm volatile("" ::: "memory");
        return e;
    };

    const uint32_t lotes = (tokens + LOTE_GDN - 1) / LOTE_GDN;
    float zSaida[SAIDAS_POR_VIA_GDN];
    {
        const int n = tokens_do_lote(0);
        const CargaLoteGDN primeira = pedir_lote(0, n);
        preparar_lote(primeira, 0, n);
#pragma unroll
        for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) zSaida[m] = primeira.z[m];
    }
    sincronizar_lds_gdn();
    if constexpr (EXTREMOS_FUNDIDOS) {
        // O lote L publica a saída do lote L − 1 no trecho fundido; o último lote publica depois do laço. Antes do
        // primeiro lote não há saída: nSaida = 0, e z/escala_q da saída só alimentam contas que ninguém grava.
        float zPublicar[SAIDAS_POR_VIA_GDN];
#pragma unroll
        for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) zPublicar[m] = 0.f;
        float escalaQPublicar = 0.f;
#pragma unroll 1
        for (uint32_t lote = 0; lote < lotes; ++lote) {
            const int slot = int(lote & 1);
            const uint32_t t0 = lote * LOTE_GDN;
            const int n = tokens_do_lote(lote);
            const bool haProximo = lote + 1 < lotes;
            const int nProximo = haProximo ? tokens_do_lote(lote + 1) : 0;
            CargaLoteGDN proxima;   // só lida com haProximo
            if (haProximo) proxima = pedir_lote(t0 + LOTE_GDN, nProximo);
            // Só o último lote pode ser parcial: o anterior a qualquer lote tem LOTE_GDN tokens.
            const EscalasLoteGDN escalas = fundir_pos_barreira_gdn(slot ^ 1, t0 - LOTE_GDN, lote ? LOTE_GDN : 0,
                                                                   zPublicar, escalaQPublicar, slot);
            escalaQPublicar =
                __int_as_float(__builtin_amdgcn_readlane(__float_as_int(escalas.escalaQ), tokenSaida));
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) zPublicar[m] = zSaida[m];
#pragma unroll
            for (int tt = 0; tt < LOTE_GDN; ++tt) {
                if (tt >= n) break;
                avancar_token(slot, tt, escalas);
            }
            if (haProximo) preparar_lote(proxima, slot ^ 1, nProximo);
            sincronizar_lds_gdn();
            if (haProximo) {
#pragma unroll
                for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) zSaida[m] = proxima.z[m];
            }
        }
        if (lotes > 0) {
            const uint32_t ultimo = lotes - 1;
            publicar_lote(int(ultimo & 1), ultimo * LOTE_GDN, tokens_do_lote(ultimo), zPublicar, escalaQPublicar);
        }
    } else
    {
#pragma unroll 1
    for (uint32_t lote = 0; lote < lotes; ++lote) {
        const int slot = int(lote & 1);
        const uint32_t t0 = lote * LOTE_GDN;
        const int n = tokens_do_lote(lote);
        const bool haProximo = lote + 1 < lotes;
        const int nProximo = haProximo ? tokens_do_lote(lote + 1) : 0;
        CargaLoteGDN proxima;   // só lida com haProximo
        if (haProximo) proxima = pedir_lote(t0 + LOTE_GDN, nProximo);
        const EscalasLoteGDN escalas = calcular_escalas_lote(slot);
        const float escalaQSaida =
            __int_as_float(__builtin_amdgcn_readlane(__float_as_int(escalas.escalaQ), tokenSaida));
        calcular_sigmoides_v_lote(slot);
#pragma unroll
        for (int tt = 0; tt < LOTE_GDN; ++tt) {
            if (tt >= n) break;
            avancar_token(slot, tt, escalas);
        }
        if (haProximo) preparar_lote(proxima, slot ^ 1, nProximo);
        sincronizar_lds_gdn();
        publicar_lote(slot, t0, n, zSaida, escalaQSaida);
        if (haProximo) {
#pragma unroll
            for (int m = 0; m < SAIDAS_POR_VIA_GDN; ++m) zSaida[m] = proxima.z[m];
        }
    }
    }
    const bool gravarCheckpoint = EXTREMOS_FUNDIDOS && inicioProjecao != 0;
    const int passoLinhaSaida = gravarCheckpoint ? 32 : DIM;
    const int passoColunaSaida = gravarCheckpoint ? 2 * DIM * 32 : METADE_COLUNAS_GDN;
    float* estadoSaida = gravarCheckpoint ?
        checkpoint + ((size_t(h) * 4 + j / 32) * DIM + parte * FATIA_GDN) * 32 + j % 32 : S_global;
#pragma unroll
    for (int b = 0; b < BLOCOS_S_GDN; ++b)
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < C; ++c)
                estadoSaida[(4 * b + r) * passoLinhaSaida + c * passoColunaSaida] = blocoS[b][posicao_s_gdn(c, r)];
    /**
     * Publica o histórico de uma coluna V ou de um canal q/k no final da faixa.
     * @param canalHistorico canal de produção que pertence a esta via.
     * @param i deslocamento de 0 a 2 dentro do histórico.
     * @param valor Palavra F32 crua, sem conversão.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc A primeira faixa publica no histórico privado; só a segunda escreve as posições +3..+5 do anel.
     */
    const auto gravar_historico = [&](int canalHistorico, int i, float valor) __attribute__((always_inline)) {
        if constexpr (EXTREMOS_FUNDIDOS) {
            if (gravarCheckpoint) {
                anelConv[size_t(canalHistorico) * 8 + ((inicioHistorico + 3u + uint32_t(i)) & 7u)] = valor;
                return;
            }
        }
        conv_sai[size_t(canalHistorico) * f3_gdn::HIST + i] = valor;
    };
    if constexpr (EXTREMOS_FUNDIDOS) {
        if (convoluiV) {
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) gravar_historico(canalV, i, histV[i]);
        }
        if (h % (f3_gdn::CABECAS_V / f3_gdn::CABECAS_K)) return;
#pragma unroll
        for (int i = 0; i < f3_gdn::HIST; ++i) gravar_historico(canal, i, hist[i]);
    } else {
        if (convoluiV) {
            float* hc = conv_sai + size_t(canalV) * f3_gdn::HIST;
#pragma unroll
            for (int i = 0; i < f3_gdn::HIST; ++i) hc[i] = histV[i];
        }
        if (h % (f3_gdn::CABECAS_V / f3_gdn::CABECAS_K)) return;
        float* hc = conv_sai + size_t(canal) * f3_gdn::HIST;
#pragma unroll
        for (int i = 0; i < f3_gdn::HIST; ++i) hc[i] = hist[i];
    }
}

/**
 * Executa a recorrência de uma cabeça para uma faixa contígua de tokens do bloco.
 * @param buffers ponteiros da camada; lê projecao (produção) e grava saida
 * @param entrada histórico plano de entrada
 * @param saida histórico plano de saída, distinto da entrada
 * @param inicio primeira linha da faixa no bloco
 * @param tokens tokens da faixa (1 ou mais)
 * @return void
 * @throws Nenhuma exceção no device; lançamento conferido pelo executor.
 * @llmdoc Grid 48 cabeças, THREADS_GDN threads, ONDAS_POR_SIMD_GDN waves por SIMD
 *   exigidas do alocador. As cabeças irmãs não leem histórico já atualizado.
 */
static __global__ void __launch_bounds__(THREADS_GDN, ONDAS_POR_SIMD_GDN)
recorrer_gdn_bloco(BuffersGDN buffers, const float* entrada, float* saida, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSRecorrenciaGDN rascunho;
    recorrer_cabeca_lotes(buffers.projecao + size_t(inicio) * f3_gdn::LINHAS_IN, tokens, int(blockIdx.x),
                          buffers.pesos, entrada, saida, buffers.estado_plano,
                          buffers.saida + size_t(inicio) * f3_gdn::DV, 1e-6f, rascunho);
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
 *   as cargas cruas e recebe inicio separadamente, antes da bijeção, sem somar inicio*LINHAS_IN à base.
 */
static __global__ void __launch_bounds__(THREADS_GDN, ONDAS_POR_SIMD_GDN)
recorrer_gdn_bloco_blocado(BuffersGDN buffers, const float* entrada, float* saida, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSRecorrenciaGDN rascunho;
    recorrer_cabeca_lotes<true>(buffers.projecao, tokens, int(blockIdx.x),
                               buffers.pesos, entrada, saida, buffers.estado_plano,
                               buffers.saida + size_t(inicio) * f3_gdn::DV, 1e-6f, rascunho, inicio);
}

/**
 * Executa uma das duas faixas com a origem ou o destino de estado direto na produção.
 * @param buffers bancos de produção e temporários da camada.
 * @param inicioHistorico posição do histórico antigo no anel.
 * @param inicio primeira linha local: zero na primeira faixa, 1024 na segunda.
 * @param tokens linhas da faixa (1024).
 * @return Nada.
 * @throws Nenhuma exceção no dispositivo; o executor confere o lançamento.
 * @llmdoc A primeira faixa lê checkpoint/anel e grava o plano e historico_b. A segunda lê esses
 *   temporários e grava checkpoint/anel. Os dois despachos usam a mesma instância do kernel.
 */
static __global__ void __launch_bounds__(THREADS_GDN, ONDAS_POR_SIMD_GDN)
recorrer_gdn_bloco_extremos_sobrepostos(BuffersGDN buffers, uint32_t inicioHistorico, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSRecorrenciaGDN rascunho;
    const bool primeiraFaixa = inicio == 0;
    recorrer_cabeca_lotes<true, true>(buffers.projecao, tokens, int(blockIdx.x), buffers.pesos,
        primeiraFaixa ? buffers.historico_a : buffers.historico_b,
        primeiraFaixa ? buffers.historico_b : buffers.historico_a,
        buffers.estado_plano, buffers.saida + size_t(inicio) * f3_gdn::DV, 1e-6f, rascunho, inicio,
        buffers.checkpoint, buffers.anel_conv, inicioHistorico);
}

/** CTAs do lançamento compactado: 5/4 das cabeças V (60 no Qwen3.8, 40 no Qwen4; R6 parametrizado). */
inline constexpr uint32_t CTAS_COMPACTADAS_GDN = (uint32_t(dimensoes_modelo::GDN_CABECAS_V) * 5u) / 4u;
/** WGP_ID (HW_ID1[13:10], dentro do SA) dos WGPs liberados: o último de cada um dos 4 SAs do gfx1151. */
inline constexpr uint32_t WGP_LIVRE_GDN = 4;
/** No máximo estas CTAs saem sem cabeça (12 no Qwen3.8, 8 no Qwen4), deixando exatamente CABECAS_V tomadoras. */
inline constexpr uint32_t CTAS_LIVRES_GDN = CTAS_COMPACTADAS_GDN - uint32_t(dimensoes_modelo::GDN_CABECAS_V);
/** Valor de cabeça que manda a CTA sair sem trabalho. */
inline constexpr uint32_t SEM_CABECA_GDN = 0xffffffffu;
static_assert(uint32_t(dimensoes_modelo::GDN_CABECAS_V) % 4u == 0u,
              "GDN_CABECAS_V precisa dividir em 4 SAs para a recorrência compactada");
static_assert(CTAS_COMPACTADAS_GDN - CTAS_LIVRES_GDN == uint32_t(f3_gdn::CABECAS_V),
              "as CTAs que podem sair sem cabeça deixam exatamente uma tomadora por cabeça no pior caso");

/**
 * Bilhete das CTAs do lançamento compactado em andamento.
 * @llmdoc Palavra baixa: CTAs ocupadas que já chegaram; palavra alta: CTAs de WGP livre que já chegaram. Começa em
 *   zero (carga do módulo) e volta a zero pela última CTA de cada lançamento (a que vê 59 chegadas antes da sua),
 *   então não precisa de zeragem nem de base entre lançamentos. Só um lançamento compactado por vez lê e grava esta
 *   palavra: os dois do recorte têm bit de barreira e ficam no mesmo fluxo.
 */
static __device__ uint64_t bilheteCompactadoGDN = 0;

/**
 * Sorteia a cabeça de uma CTA do lançamento compactado, uma vez por CTA (thread 0).
 * @param livre verdadeiro se a CTA está num WGP escolhido para ficar livre.
 * @return Cabeça V em [0, 48) ou SEM_CABECA_GDN.
 * @throws Não lança.
 * @llmdoc Um atômico de agente de 64 bits por CTA: a ocupada soma 1 à palavra baixa e a livre soma 1 à alta. A
 *   ocupada com o = ocupadas anteriores pega a cabeça o se o < 48. A livre com l = livres anteriores sai se l < 12;
 *   a partir da 13ª, pega a cabeça 47 − (l − 12). Com O + L = 60 no fim do lançamento, as ocupadas cobrem
 *   [0, min(O, 48)) e as livres excedentes cobrem [48 − max(L − 12, 0), 48), que é [60 − L, 48) quando L > 12:
 *   as duas faixas particionam [0, 48), cada cabeça com exatamente um dono, qualquer que seja a classe de cada CTA.
 *   Nenhuma CTA espera outra, então não há impasse com qualquer número de CTAs residentes ao mesmo tempo. A CTA
 *   que vê 59 chegadas antes da sua é a última e devolve o bilhete a zero.
 *   O atômico e a devolução vão em assembly sem volatile e sem efeito de memória declarado: o compilador trata
 *   chamada de assembly volatile (r2) e atômico em C++ (r1) como gravação em qualquer endereço, e com isso a análise
 *   de cargas não sobrescritas (noclobber) do AMDGPU deixava de valer para os pesos por cabeça, que trocavam s_load
 *   por global_load e mudavam o laço de lotes. Sem volatile, cada bloco só sobrevive porque o valor devolvido é
 *   usado: a soma decide a cabeça, e a devolução devolve o valor antigo do bilhete, do qual a última CTA tira de
 *   novo o seu valor anterior (anterior = devolvido − incremento, igual porque as 60 CTAs já chegaram e o lançamento
 *   seguinte, com bit de barreira, ainda não começou). Os dois blocos ficam dentro do ramo da thread 0 porque
 *   chamada de assembly não é especulável. Nada mais no kernel lê ou grava o bilhete, então esconder do compilador
 *   esse efeito não muda nenhuma outra leitura; o s_waitcnt vmcnt(0) dentro de cada bloco garante o valor devolvido
 *   antes do uso. Escopo: os atômicos globais do gfx11 operam no L2, comum a todo o agente.
 */
__device__ __forceinline__ uint32_t sortear_cabeca_compactada_gdn(bool livre) {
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
    if (!livre) return ocupadasAntes < uint32_t(f3_gdn::CABECAS_V) ? ocupadasAntes : SEM_CABECA_GDN;
    if (livresAntes < CTAS_LIVRES_GDN) return SEM_CABECA_GDN;
    return uint32_t(f3_gdn::CABECAS_V) - 1u - (livresAntes - CTAS_LIVRES_GDN);
}

/**
 * Corpo do lançamento compactado: sorteio da cabeça e a mesma recorrência dos extremos sobrepostos.
 * @param buffers bancos de produção e temporários da camada.
 * @param inicioHistorico posição do histórico antigo no anel.
 * @param inicio primeira linha local: zero na primeira faixa, 1024 na segunda.
 * @param tokens linhas da faixa (1024).
 * @param lds rascunho da recorrência, reaproveitado no prólogo para entregar a cabeça às ondas.
 * @return Nada.
 * @throws Nenhuma exceção no dispositivo.
 * @llmdoc A thread 0 lê HW_ID1 (WGP_ID nos bits 13:10; s_getreg em assembly sem volatile, pelo mesmo motivo do
 *   sorteio), decide se a CTA está num WGP livre, sorteia a cabeça e a
 *   grava na primeira palavra do rascunho; uma barreira a entrega, readfirstlane a deixa uniforme (SGPR, como
 *   blockIdx.x no kernel do A) e outra barreira separa essa leitura da primeira gravação da recorrência na mesma
 *   palavra. Sem cabeça, a CTA inteira sai. HW_ID1 só decide a classe da CTA, ou seja, só o tempo: a partição das
 *   cabeças é a de sortear_cabeca_compactada_gdn para qualquer valor lido. A LDS declarada é a do A.
 */
__device__ __forceinline__ void recorrer_compactado_gdn(const BuffersGDN& buffers, uint32_t inicioHistorico,
    uint32_t inicio, uint32_t tokens, LDSRecorrenciaGDN& lds) {
    uint32_t* const entrega = reinterpret_cast<uint32_t*>(&lds);
    if (threadIdx.x == 0) {
        uint32_t idHW;
        asm("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(idHW));
        const uint32_t cabeca = sortear_cabeca_compactada_gdn(((idHW >> 10) & 15u) == WGP_LIVRE_GDN);
        entrega[0] = cabeca;
    }
    __syncthreads();
    const uint32_t cabeca = __builtin_amdgcn_readfirstlane(entrega[0]);
    __syncthreads();
    if (cabeca == SEM_CABECA_GDN) return;
    const bool primeiraFaixa = inicio == 0;
    recorrer_cabeca_lotes<true, true>(buffers.projecao, tokens, int(cabeca), buffers.pesos,
        primeiraFaixa ? buffers.historico_a : buffers.historico_b,
        primeiraFaixa ? buffers.historico_b : buffers.historico_a,
        buffers.estado_plano, buffers.saida + size_t(inicio) * f3_gdn::DV, 1e-6f, lds, inicio,
        buffers.checkpoint, buffers.anel_conv, inicioHistorico);
}

/**
 * Executa uma das duas faixas dos extremos sobrepostos com 60 CTAs e as cabeças tomadas por bilhete.
 * @param buffers bancos de produção e temporários da camada.
 * @param inicioHistorico posição do histórico antigo no anel.
 * @param inicio primeira linha local: zero na primeira faixa, 1024 na segunda.
 * @param tokens linhas da faixa (1024).
 * @return Nada.
 * @throws Nenhuma exceção no dispositivo; o executor confere o lançamento.
 * @llmdoc Grade CTAS_COMPACTADAS_GDN, THREADS_GDN threads, ONDAS_POR_SIMD_GDN ondas por SIMD e a LDS do A. Cada
 *   cabeça roda recorrer_cabeca_lotes<true, true> com os mesmos argumentos do kernel dos extremos sobrepostos;
 *   só a origem do índice muda (bilhete em vez de blockIdx.x). Bilhete atômico só para escalonar dentro do kernel;
 *   o programa continua estático (mesmos lançamentos, na mesma ordem, com grade fixa).
 */
static __global__ void __launch_bounds__(THREADS_GDN, ONDAS_POR_SIMD_GDN)
recorrer_gdn_bloco_extremos_compactados(BuffersGDN buffers, uint32_t inicioHistorico, uint32_t inicio, uint32_t tokens) {
    __shared__ LDSRecorrenciaGDN rascunho;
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
        buffers.anel_conv[(i / 3) * 8 + ((uint32_t(controle.historico) + 3 + i % 3) & 7)] = historico[i];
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
        throw std::runtime_error(std::string("GDN bloco: ") + hipGetErrorString(erro));
}

/**
 * Janela do mapa de subetapas que tem marcas próprias de empacotamento e recorrência.
 * @param janela índice local da janela
 * @return verdadeiro para as janelas 0, 15 e 31
 * @throws Não lança.
 * @llmdoc As mesmas três janelas de FRONTEIRAS_SUBETAPAS_PREFILL.
 */
inline bool janela_marcada_gdn(int32_t janela) {
    return janela == 0 || janela == 15 || janela == 31;
}

/**
 * Primeira janela depois de `janela` antes da qual o mapa de subetapas tem uma marca.
 * @param janela índice local da janela corrente
 * @return início do próximo trecho observado, ou -1 se não há mais cortes
 * @throws Não lança.
 * @llmdoc Cortes antes das janelas 1, 15, 16, 31 e 32: os trechos ficam 0, 1–14,
 *   15, 16–30, 31 e o resto, os intervalos do mapa.
 */
inline int32_t proximo_corte_gdn(int32_t janela) {
    return janela < 1 ? 1 : janela < 15 ? 15 : janela < 16 ? 16 : janela < 31 ? 31 : janela < 32 ? 32 : -1;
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
 *   de 128 (ladrilho do GEMM de saída sobreposto) e de 64 (janela do corte observado da recorrência), preservando
 *   1024 em M = 2048 e habilitando 896 em caudas como M = 1841 (segunda metade = 945). Bits iguais (δ = 0).
 */
inline uint32_t metade_sobreposicao_saida_gdn(uint32_t tokens) {
    const uint32_t metade = ((tokens / 2u) / 128u) * 128u;
    return (tokens >= 256u && metade >= 128u && tokens - metade >= 128u) ? metade : 0u;
}

/**
 * Forma de bloco que o recorte dos extremos fundidos aceita, a mesma no executor e na recorrência.
 * @param tokens tokens do bloco.
 * @return true quando o bloco admite o recorte fundido (e, com ele, a entrada GDN dividida).
 * @throws Não lança.
 * @llmdoc Nos modelos com propriedades_modelo::GDN_F3 (Flash-Next) vale qualquer bloco com
 *   metade_sobreposicao_saida_gdn não nula, inclusive a cauda M = 1841 (60a58d0d0); sem ela (Qwen4) só o bloco de
 *   2048 tokens, como na produção Qwen4. O executor (dividirEntradaGDN) e executar_gdn_bloco (recorteFundido) usam
 *   esta regra, para o executor nunca dividir a entrada de um bloco que a recorrência recusa (a K2b dividia a cauda
 *   no Qwen4 e o motor saía com código 2: "entrada GDN dividida fora do recorte dos extremos fundidos", 10/12/2026
 *   04:50).
 */
inline bool forma_recorte_fundido_gdn(uint32_t tokens) {
    return propriedades_modelo::GDN_F3 ? metade_sobreposicao_saida_gdn(tokens) != 0u : tokens == 2048u;
}

/**
 * Enfileira a recorrência inteira da camada após a projeção densa grande.
 * @param contrato forma externa e orçamento
 * @param buffers estados/temporários privados e projeção externa
 * @param controle controle somente dos registros aceitos
 * @param capacidade capacidade do anel ReplaySSM
 * @param fluxo stream exclusivo da camada
 * @param observacao vista HOST não possuidora das subfronteiras, vazia no default
 * @return quantidade de kernels enfileirados
 * @throws std::invalid_argument ligação ou controle inválidos antes do primeiro kernel
 * @throws std::runtime_error erro HIP imediato; não publicar controle
 * @llmdoc O executor enfileira o out_proj grande depois desta função no mesmo
 *   stream e publica controle_gdn_final somente após conclusão. Sem observação, a
 *   recorrência é um lançamento para o bloco inteiro. Com observação, ela é cortada
 *   nas janelas (de contrato.janela tokens) do mapa de subetapas, com as mesmas
 *   marcas e argumentos; "GDN_empacotamento_concluido" fica logo antes da
 *   recorrência da janela, sem kernel entre as duas. O corte só troca o histórico
 *   plano de lado e regrava/relê o estado F32 entre lançamentos: bits iguais.
 *   Não toca pesos densos, não aloca e não sincroniza a CPU.
 *   Com sobreposicao.lancar não nulo (só sem
 *   observação, na projeção blocada e com metade_sobreposicao_saida_gdn não nula), a recorrência vira
 *   dois lançamentos [0, H) e [H, tokens) e sobreposicao.lancar(0, H) é chamado logo depois do segundo,
 *   antes da exportação. O segundo lançamento tem bit de barreira, então só começa depois do primeiro
 *   terminar; o GEMM sem barreira só é processado depois do segundo começar (despacho em ordem), logo
 *   depois de as linhas [0, H) da saída estarem completas. Na rota normal, a exportação com barreira espera os dois.
 *   No recorte com extremos fundidos, só a segunda faixa publica o estado e o K64 da segunda faixa assume
 *   a mesma espera pelos dois despachos anteriores. O primeiro K64 conserva o callback e não toca o estado.
 *   Com sobreposicao.lancarEntrada não nulo (o executor já lançou só a
 *   primeira metade da entrada), o recorte dos extremos fundidos vira: faixa 0 compactada (barreira), segunda
 *   metade da entrada sem barreira, faixa 1 compactada (barreira, espera as duas anteriores) e a primeira metade da
 *   saída sem barreira. Fora desse recorte, lancarEntrada não nulo é recusado por exceção antes de qualquer
 *   lançamento, para nenhuma metade da entrada ficar sem lançar.
 * @param sobreposicao lançador da primeira metade da projeção de saída e, no recorte compactado, da segunda metade
 *   da entrada.
 * @param extremosFundidos autoriza os extremos diretos na camada elegível, sem alterar os demais chamadores.
 * @param qualquerPosicao habilita o recorte dos extremos fundidos em qualquer posição (sempre true nos executores de
 *   produção para m >= 256 com GDN_F3, ou M2048 sem ela); falso restringe à posição 4096 em testes focais.
 */
inline uint32_t executar_gdn_bloco(const ContratoBloco& contrato, BuffersGDN buffers,
                                  ControleGDN controle, uint32_t capacidade, hipStream_t fluxo,
                                  prefill_grande::ObservacaoSubetapasPrefill observacao = {}
                                  , SobreposicaoSaidaGDN sobreposicao = {}, bool extremosFundidos = false,
                                  bool qualquerPosicao = false
                                  ) {
    (void)controle_gdn_final(controle, capacidade);
    if (!contrato.tokens || contrato.tokens > 32768 || !contrato.janela || contrato.janela > JANELA_MAXIMA_BLOCO ||
        !buffers.projecao || !buffers.pesos.conv || !buffers.pesos.alog || !buffers.pesos.dtb ||
        !buffers.pesos.normw || !buffers.checkpoint || !buffers.anel_conv ||
        !buffers.registros_k || !buffers.registros_erro || !buffers.decaimentos ||
        !buffers.estado_plano || !buffers.historico_a || !buffers.historico_b ||
        buffers.historico_a == buffers.historico_b || !buffers.saida ||
        buffers.estado_plano == buffers.checkpoint)
        throw std::invalid_argument("ligação da GDN grande inválida");
    // Forma do recorte dos extremos fundidos: a mesma regra do executor (forma_recorte_fundido_gdn).
    const uint32_t metadeSobreposta = metade_sobreposicao_saida_gdn(contrato.tokens);
    const bool recorteFundido = extremosFundidos && sobreposicao.lancar && !observacao.notificar &&
        buffers.projecaoBlocada && (contrato.posicao == 4096 || qualquerPosicao) &&
        forma_recorte_fundido_gdn(contrato.tokens) && controle.registros == 0;
    if (sobreposicao.lancarEntrada) {
        if (!recorteFundido)
            throw std::invalid_argument("entrada GDN dividida fora do recorte dos extremos fundidos");
        const uint32_t metadeFundida = metadeSobreposta;
        const uint32_t inicioHistorico = uint32_t(controle.historico);
        hipLaunchKernelGGL(recorrer_gdn_bloco_extremos_compactados, dim3(CTAS_COMPACTADAS_GDN), dim3(THREADS_GDN), 0,
                          fluxo, buffers, inicioHistorico, 0u, metadeFundida);
        conferir_lancamento_gdn(hipGetLastError());
        sobreposicao.lancarEntrada(sobreposicao.contextoEntrada, metadeFundida, contrato.tokens - metadeFundida);
        hipLaunchKernelGGL(recorrer_gdn_bloco_extremos_compactados, dim3(CTAS_COMPACTADAS_GDN), dim3(THREADS_GDN), 0,
                          fluxo, buffers, inicioHistorico, metadeFundida, contrato.tokens - metadeFundida);
        conferir_lancamento_gdn(hipGetLastError());
        sobreposicao.lancar(sobreposicao.contexto, 0, metadeFundida);
        return 4;
    }
    if (recorteFundido) {
        const uint32_t metadeFundida = metadeSobreposta;
        const uint32_t inicioHistorico = uint32_t(controle.historico);
        hipLaunchKernelGGL(recorrer_gdn_bloco_extremos_sobrepostos, dim3(f3_gdn::CABECAS_V), dim3(THREADS_GDN), 0, fluxo,
                          buffers, inicioHistorico, 0u, metadeFundida);
        conferir_lancamento_gdn(hipGetLastError());
        hipLaunchKernelGGL(recorrer_gdn_bloco_extremos_sobrepostos, dim3(f3_gdn::CABECAS_V), dim3(THREADS_GDN), 0, fluxo,
                          buffers, inicioHistorico, metadeFundida, contrato.tokens - metadeFundida);
        conferir_lancamento_gdn(hipGetLastError());
        sobreposicao.lancar(sobreposicao.contexto, 0, metadeFundida);
        return 3;
    }
    const dim3 grade_estado(
        (dimensoes_modelo::GDN_CABECAS_V * dimensoes_modelo::GDN_DIM_CABECA * dimensoes_modelo::GDN_DIM_CABECA + 255) / 256);
    hipLaunchKernelGGL(importar_estado_gdn, grade_estado, dim3(256), 0, fluxo,
                      buffers, controle, capacidade);
    conferir_lancamento_gdn(hipGetLastError());
    observacao.marcar("GDN_importacao_concluida");
    const bool observada = observacao.notificar != nullptr;
    float* entrada = buffers.historico_a;
    float* saida = buffers.historico_b;
    uint32_t lancamentos = 1;
    const uint32_t metade = sobreposicao.lancar && !observada ?
        metade_sobreposicao_saida_gdn(contrato.tokens) : 0u;
    if (sobreposicao.lancar && !metade)
        throw std::invalid_argument("sobreposição da saída GDN pedida fora da forma admitida sem observação");
    for (uint32_t inicio = 0; inicio < contrato.tokens;) {
        const int32_t janela = int32_t(inicio / contrato.janela);
        uint32_t fim = contrato.tokens;
        if (metade && inicio < metade) fim = metade;
        if (observada) {
            const int32_t corte = proximo_corte_gdn(janela);
            if (corte >= 0 && uint64_t(corte) * contrato.janela < fim) fim = uint32_t(corte) * contrato.janela;
            if (janela == 15) observacao.marcar("GDN_inicio_janela15", janela);
            if (janela == 31) observacao.marcar("GDN_inicio_janela31", janela);
            if (janela_marcada_gdn(janela)) observacao.marcar("GDN_empacotamento_concluido", janela);
        }
        if (buffers.projecaoBlocada)
            hipLaunchKernelGGL(recorrer_gdn_bloco_blocado, dim3(f3_gdn::CABECAS_V), dim3(THREADS_GDN), 0, fluxo,
                              buffers, entrada, saida, inicio, fim - inicio);
        else
            hipLaunchKernelGGL(recorrer_gdn_bloco, dim3(f3_gdn::CABECAS_V), dim3(THREADS_GDN), 0, fluxo,
                              buffers, entrada, saida, inicio, fim - inicio);
        conferir_lancamento_gdn(hipGetLastError());
        if (observada && janela_marcada_gdn(janela)) observacao.marcar("GDN_recorrencia_concluida", janela);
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
