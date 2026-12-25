/**
 * Ligação HIP do MoE em bloco grande, independente do runtime integrado.
 *
 * Responsabilidades: enfileirar projeção/top-k, CSR, porta/expansão, redução e
 * combinação no mesmo stream, inteiras ou em etapas para o plug NPU E3; expor a conferência explícita do erro GPU;
 * enfileirar a CSR por segmentos de tokens do MoE de N linhas do executor M8B (com e sem combinação); acumular direto
 * na saída nos lançadores que terminam nela e conferir o acumulador escolhido antes da redução.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Não aloca memória e não sincroniza implicitamente: o chamador deve concluir antes de
 *   consumir/publicar a saída.
 *   A projeção do roteador do prefill varre os tokens em macro-blocos residentes no MALL (projetar_roteador), reparte
 *   pesos e ativações pela LDS da CTA e absorve o gate do especialista compartilhado e a cópia FP16 permutada
 *   (projetar_compartilhado_copia_prefill); a cauda
 *   (fechar_roteador_onda) executa candidato::cauda com uma onda por token só sobre os logits.
 */
#pragma once
#include <algorithm>
#include <string>
#include "../dimensoes_modelo.h"
#include "interface.h"
#include "roteamento.h"
#include "porta_expansao.h"
#include "reducao.h"
#include "../f3_moe/roteador_f3.h"

namespace moe_grande {
static_assert(PASSO_TRABALHO_ROTEADOR == candidato::BYTES_TRABALHO &&
              DESLOCAMENTO_LOGITS_ROTEADOR == candidato::BYTES_CONTADOR &&
              TOKENS_POR_LADRILHO_ROTEADOR == candidato::M_MAXIMO &&
              ROTEADOS == ::roteador::EXPERTS && OCULTO == ::roteador::OCULTO,
              "View and budget must follow the F3 router work");

/**
 * Converte falha HIP em exceção explícita.
 * @param erro resultado da operação HIP
 * @return void
 * @throws std::runtime_error em qualquer código diferente de hipSuccess
 * @llmdoc Não limpa nem ignora erro de lançamento.
 */
inline void exigir_HIP(hipError_t erro) {
    if(erro != hipSuccess) throw std::runtime_error(std::string("Large MoE: ")+hipGetErrorString(erro));
}

/**
 * Confere endereço e alinhamento da entrada do contrato.
 * @param ponteiro endereço host do ponteiro device, sem desreferência
 * @param alinhamento alinhamento mínimo em bytes, potência de dois
 * @return void
 * @throws std::invalid_argument se o endereço for nulo ou desalinhado
 * @llmdoc O tamanho real da alocação é responsabilidade do executor segundo orcar.
 */
inline void exigir_ponteiro(const void* ponteiro, size_t alinhamento) {
    if(!ponteiro || (reinterpret_cast<uintptr_t>(ponteiro)&(alinhamento-1)))
        throw std::invalid_argument("Large MoE: null or misaligned pointer");
}

/**
 * Produz a interface existente do roteador para um ladrilho de 64 tokens.
 * @param r descritor do roteador
 * @param ladrilho índice do ladrilho
 * @return interface para escores e cauda da F3
 * @llmdoc Áreas de trabalho distintas para todos os ladrilhos; contador não é usado.
 */
__device__ __forceinline__ ::roteador::EntradaRoteador entrada_ladrilho(Roteador r, uint32_t ladrilho) {
    return {r.x+size_t(ladrilho)*64*OCULTO, r.matriz,
            r.indices+size_t(ladrilho)*64*ESCOLHAS, r.pesos+size_t(ladrilho)*64*ESCOLHAS,
            static_cast<unsigned char*>(r.trabalho)+size_t(ladrilho)*candidato::BYTES_TRABALHO};
}

/** Linhas de W_gate por onda na projeção do prefill. */
constexpr uint32_t LINHAS_ONDA_PREFILL = 8;
/** Tokens por onda na projeção do prefill: cada desempacote de peso serve a todos eles. */
constexpr uint32_t TOKENS_ONDA_PREFILL = 8;
/** Acumuladores FP32 por lane (um por par linha × token da onda). */
constexpr uint32_t ACUMULADORES_PREFILL = LINHAS_ONDA_PREFILL * TOKENS_ONDA_PREFILL;
/** Ondas da CTA no eixo das linhas; as outras ondas repartem os tokens. */
constexpr uint32_t ONDAS_LINHAS_PREFILL = 2;
/** Ondas da CTA no eixo dos tokens. */
constexpr uint32_t ONDAS_TOKENS_PREFILL = 2;
/** Ondas da CTA da projeção. */
constexpr uint32_t ONDAS_ROTEADOR_PREFILL = ONDAS_LINHAS_PREFILL * ONDAS_TOKENS_PREFILL;
/** Threads da CTA da projeção. */
constexpr uint32_t TAMANHO_BLOCO_ROTEADOR = 32 * ONDAS_ROTEADOR_PREFILL;
/** Linhas de W_gate por CTA (grupo de linhas). */
constexpr uint32_t LINHAS_BLOCO_PREFILL = ONDAS_LINHAS_PREFILL * LINHAS_ONDA_PREFILL;
/** Tokens por CTA (grupo de tokens, dentro de um ladrilho de 64). */
constexpr uint32_t TOKENS_BLOCO_PREFILL = ONDAS_TOKENS_PREFILL * TOKENS_ONDA_PREFILL;
/** Grupos de linhas de W_gate. */
constexpr uint32_t GRUPOS_LINHAS_PREFILL = ROTEADOS / LINHAS_BLOCO_PREFILL;
/** Grupos de tokens de um macro-bloco (2.048 tokens, <= 10,5 MB de h residentes nos 32 MB do MALL). */
constexpr uint32_t MACRO_GRUPOS_TOKENS_PREFILL = 2048 / TOKENS_BLOCO_PREFILL;
/** Grupos de linhas de uma faixa da grade: a faixa de W (128 linhas, até 640 KB) fica no L2 enquanto os tokens passam. */
constexpr uint32_t GRUPOS_FAIXA_PREFILL = 128 / LINHAS_BLOCO_PREFILL;
/** Cargas b128 por lane numa linha de BF16 (32 lanes × 8 elementos). */
constexpr uint32_t CARGAS_LINHA_PREFILL = OCULTO / (32 * 8);
/** Bytes de uma linha de W_gate ou de um token de h (BF16). */
constexpr uint32_t BYTES_LINHA_PREFILL = OCULTO * 2;
/** Ondas por SIMD pedidas ao alocador na projeção (teto de 1536/8 = 192 VGPRs). */
constexpr uint32_t ONDAS_SIMD_ROTEADOR_PREFILL = 8;
/** Linhas de W_gate e tokens de h na LDS da CTA. */
constexpr uint32_t ENTRADAS_LDS_PREFILL = LINHAS_BLOCO_PREFILL + TOKENS_BLOCO_PREFILL;
/** Entradas da LDS que cada onda traz da memória global. */
constexpr uint32_t ENTRADAS_ONDA_PREFILL = ENTRADAS_LDS_PREFILL / ONDAS_ROTEADOR_PREFILL;
static_assert(64 % TOKENS_BLOCO_PREFILL == 0 && ROTEADOS % LINHAS_BLOCO_PREFILL == 0 &&
              GRUPOS_LINHAS_PREFILL % GRUPOS_FAIXA_PREFILL == 0 && ENTRADAS_LDS_PREFILL % ONDAS_ROTEADOR_PREFILL == 0 &&
              ACUMULADORES_PREFILL == 64 && OCULTO % (32 * 8) == 0 && CARGAS_LINHA_PREFILL >= 1,
              "prefill projection: waves of 8x8, whole 64-token tile in groups, whole ranges and whole rows per wave");

/** Uma carga b128 de cada entrada da CTA, com as metades b64 separadas: [metade][entrada][lane]. */
using LDSRoteadorPrefill = uint2[2][ENTRADAS_LDS_PREFILL][32];
/** Bloco de 32 registradores vizinhos em FP32. */
typedef float Registradores32F __attribute__((ext_vector_type(32)));
/** Bloco de 16 registradores vizinhos em FP32. */
typedef float Registradores16F __attribute__((ext_vector_type(16)));
/** Bloco de 32 registradores vizinhos de palavras BF16. */
typedef uint32_t Registradores32U __attribute__((ext_vector_type(32)));

/**
 * CTAs da grade 1D do projetar_roteador (projeção de W_gate + gate compartilhado e cópia FP16).
 * @param tokens tokens do bloco
 * @return (GRUPOS_LINHAS_PREFILL + 1) por grupo de TOKENS_BLOCO_PREFILL tokens
 * @throws Não lança.
 * @llmdoc Cada grupo de tokens recebe GRUPOS_LINHAS_PREFILL CTAs de W_gate e 1 CTA de gate compartilhado + cópia FP16.
 */
__host__ __device__ constexpr uint32_t blocos_projecao_prefill(uint32_t tokens) {
    return (tokens + TOKENS_BLOCO_PREFILL - 1) / TOKENS_BLOCO_PREFILL * (GRUPOS_LINHAS_PREFILL + 1);
}

// Texto da soma de 8 × 8 em VOPD. Registradores fixos: acumuladores [linha][token] em v64..v127, metades b64 em v128..v159
// e v160..v191 (linha ou token k em 2k e 2k + 1), elemento estendido em v46..v61 (8 pesos e 8 valores de h).
// O par de fmaf perde ciclos quando um banco (índice módulo 4) tem três leituras: a base 46 deixa o h de cada par em
// bancos diferentes dos acumuladores dele.
// MK395_ROTEADOR_PARES: linhas J e J + 1 com todos os tokens do elemento.
#define MK395_ROTEADOR_PARES(J)                                                                    \
    ".irp t,0,2,4,6\n"                                                                             \
    "v_dual_fmac_f32 v[64+8*" J "+\\t], v[46+" J "], v[54+\\t] :: v_dual_fmac_f32 v[73+8*" J "+\\t], v[47+" J "], v[55+\\t]\n" \
    "v_dual_fmac_f32 v[72+8*" J "+\\t], v[47+" J "], v[54+\\t] :: v_dual_fmac_f32 v[65+8*" J "+\\t], v[46+" J "], v[55+\\t]\n" \
    ".endr\n"
// MK395_ROTEADOR_ELEMENTO: as 16 extensões BF16 → FP32 (OP) da palavra que começa em S e as 64 fmaf do elemento.
#define MK395_ROTEADOR_ELEMENTO(OP, S)                                                             \
    ".irp k,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n" OP ", v[" S "+2*\\k]\n.endr\n"                 \
    MK395_ROTEADOR_PARES("0") MK395_ROTEADOR_PARES("2") MK395_ROTEADOR_PARES("4") MK395_ROTEADOR_PARES("6")
// MK395_ROTEADOR_PALAVRA: elemento da parte baixa e depois o da parte alta (máscara em %7) da palavra em S.
#define MK395_ROTEADOR_PALAVRA(S)                                                                  \
    MK395_ROTEADOR_ELEMENTO("v_lshlrev_b32_e32 v[46+\\k], 16", S)                                   \
    MK395_ROTEADOR_ELEMENTO("v_and_b32_e32 v[46+\\k], %7", S)

/**
 * Acumula uma carga b128 (8 elementos) de 8 linhas de W_gate e 8 tokens de h nos 64 logits da onda.
 * @param s0 acumuladores das linhas 0..3, [linha][token], atualizados
 * @param s1 acumuladores das linhas 4..7, atualizados
 * @param baixa metade b64 dos elementos 0..3: 8 linhas de peso e depois 8 tokens, duas palavras cada
 * @param alta metade b64 dos elementos 4..7, no mesmo arranjo
 * @return void
 * @throws Não lança.
 * @llmdoc 256 pares VOPD de fmaf e 128 extensões, com os registradores escolhidos à mão: o compilador deixa metade das
 *   fmaf sem par e põe três operandos no mesmo banco. Por acumulador entram os elementos 0..7 em ordem, uma
 *   fmaf(peso, h, s) por elemento: a mesma sequência de candidato::acumular_b128, logo os mesmos bits.
 */
__device__ __forceinline__ void acumular_carga_prefill(Registradores32F& s0, Registradores32F& s1,
                                                       const Registradores32U& baixa, const Registradores32U& alta) {
    Registradores16F estendidos;
    asm(MK395_ROTEADOR_PALAVRA("128") MK395_ROTEADOR_PALAVRA("129")
        MK395_ROTEADOR_PALAVRA("160") MK395_ROTEADOR_PALAVRA("161")
        : "={v[64:95]}"(s0), "={v[96:127]}"(s1), "=&{v[46:61]}"(estendidos)
        : "0"(s0), "1"(s1), "{v[128:159]}"(baixa), "{v[160:191]}"(alta), "s"(0xffff0000u));
}
#undef MK395_ROTEADOR_PALAVRA
#undef MK395_ROTEADOR_ELEMENTO
#undef MK395_ROTEADOR_PARES

/**
 * Um passo da soma transposta: o par de lanes l, l ^ D junta grupos de D lanes em grupos de 2D.
 * @tparam D distância do par (1, 2, 4, 8, 16, na ordem de f3moe::somar_grupo)
 * @tparam N acumuladores válidos em v antes do passo (64/32/16/8/4)
 * @param v somas parciais da lane; depois do passo, v[0..N/2) válidos
 * @param lane lane da onda
 * @return void
 * @throws Não lança.
 * @llmdoc A lane com o bit D apagado fica com v[q] e a com o bit aceso com v[q + N/2]; cada uma manda à parceira a
 *   metade que não fica. O nó novo é sempre (parcial do grupo de lanes mais baixo) + (parcial do grupo mais alto),
 *   o mesmo nó, com o mesmo operando à esquerda, que somar_grupo<32> forma na lane 0. A troca é a própria
 *   f3moe::trocar_xor<D> (DPP row_xmask ou v_permlanex16).
 */
template <uint32_t D, uint32_t N>
__device__ __forceinline__ void somar_transposto_passo(float (&v)[ACUMULADORES_PREFILL], uint32_t lane) {
    const bool alto = (lane & D) != 0;
#pragma unroll
    for (uint32_t q = 0; q < N / 2; ++q) {
        const float baixo = v[q], cima = v[q + N / 2];
        const float recebido = f3moe::trocar_xor<D>(alto ? baixo : cima);
        const float primeiro = alto ? recebido : baixo, segundo = alto ? cima : recebido;
        v[q] = primeiro + segundo;
    }
}

/**
 * Escores de LINHAS_BLOCO_PREFILL linhas × TOKENS_BLOCO_PREFILL tokens de uma CTA, 8 × 8 por onda.
 * @param e entrada do ladrilho (h BF16 [m][OCULTO], W_gate, trabalho com logits)
 * @param m tokens do ladrilho (1..64)
 * @param t0 primeiro token da CTA no ladrilho (< m)
 * @param r0 primeira linha de W_gate da CTA
 * @param lds carga b128 corrente de todas as entradas da CTA
 * @return void
 * @throws Não lança.
 * @llmdoc Cada linha de W_gate e cada token de h é lido da memória global por uma onda só e chega às outras pela LDS:
 *   metade das leituras que as ondas fariam sozinhas. Na volta c, a onda pede a carga c + 1, passa a barreira (a carga
 *   c está na LDS), copia a sua parte para os registradores, passa a segunda barreira (ninguém mais lê a LDS), soma a
 *   carga c e grava a c + 1 por cima. Com um conjunto só na LDS cabem oito ondas por SIMD.
 *   Por (linha, token) o acumulador começa em 0 e recebe os elementos 8c..8c + 7 da lane em ordem
 *   (acumular_carga_prefill); depois a soma entre lanes forma os mesmos nós de f3moe::somar_grupo<32>
 *   (somar_transposto_passo, D = 1..16), e a lane l fica com os logits k = 2·inverso5(l) + {0, 1}, k = linha·8 + token:
 *   a mesma sequência de operações FP32 de candidato, logo os mesmos bits. Tokens além de m leem o token m − 1
 *   (endereço válido) e não gravam.
 */
__device__ __forceinline__ void escores_prefill(const ::roteador::EntradaRoteador& e, uint32_t m, uint32_t t0, uint32_t r0,
                                                LDSRoteadorPrefill& lds) {
    const uint32_t lane = threadIdx.x % 32, onda = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    const uint32_t minhas = onda * ENTRADAS_ONDA_PREFILL;
    const unsigned char* bases[ENTRADAS_ONDA_PREFILL];
#pragma unroll
    for (uint32_t i = 0; i < ENTRADAS_ONDA_PREFILL; ++i) {
        const uint32_t k = minhas + i;
        bases[i] = k < LINHAS_BLOCO_PREFILL
            ? reinterpret_cast<const unsigned char*>(e.w_gate) + size_t(r0 + k) * BYTES_LINHA_PREFILL
            : reinterpret_cast<const unsigned char*>(e.h) +
                  size_t(min(t0 + k - LINHAS_BLOCO_PREFILL, m - 1)) * BYTES_LINHA_PREFILL;
    }
    uint4 cargas[ENTRADAS_ONDA_PREFILL];
    const auto pedir = [&](uint32_t c) __attribute__((always_inline)) {
#pragma unroll
        for (uint32_t i = 0; i < ENTRADAS_ONDA_PREFILL; ++i)
            cargas[i] = *reinterpret_cast<const uint4*>(bases[i] + (16 * lane + 512 * c));
    };
    const auto repartir = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (uint32_t i = 0; i < ENTRADAS_ONDA_PREFILL; ++i) {
            lds[0][minhas + i][lane] = make_uint2(cargas[i].x, cargas[i].y);
            lds[1][minhas + i][lane] = make_uint2(cargas[i].z, cargas[i].w);
        }
    };
    const uint32_t linhaOnda = onda % ONDAS_LINHAS_PREFILL * LINHAS_ONDA_PREFILL;
    const uint32_t tokenOnda = onda / ONDAS_LINHAS_PREFILL * TOKENS_ONDA_PREFILL;
    const auto metade = [&](uint32_t parte) __attribute__((always_inline)) {
        Registradores32U r;
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint2 peso = lds[parte][linhaOnda + k][lane];
            const uint2 h = lds[parte][LINHAS_BLOCO_PREFILL + tokenOnda + k][lane];
            r[2 * k] = peso.x, r[2 * k + 1] = peso.y, r[16 + 2 * k] = h.x, r[17 + 2 * k] = h.y;
        }
        return r;
    };
    Registradores32F s0, s1;
#pragma unroll
    for (uint32_t i = 0; i < 32; ++i) s0[i] = s1[i] = 0.f;
    pedir(0);
    repartir();
#pragma unroll 1
    for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) {
        if (c + 1 < CARGAS_LINHA_PREFILL) pedir(c + 1);
        barreira_lds();
        const Registradores32U baixa = metade(0), alta = metade(1);
        barreira_lds();
        acumular_carga_prefill(s0, s1, baixa, alta);
        if (c + 1 < CARGAS_LINHA_PREFILL) repartir();
    }
    if (t0 + tokenOnda >= m) return;
    float v[ACUMULADORES_PREFILL];
#pragma unroll
    for (uint32_t i = 0; i < ACUMULADORES_PREFILL; ++i) v[i] = i < 32 ? s0[i] : s1[i - 32];
    somar_transposto_passo<1, 64>(v, lane);
    somar_transposto_passo<2, 32>(v, lane);
    somar_transposto_passo<4, 16>(v, lane);
    somar_transposto_passo<8, 8>(v, lane);
    somar_transposto_passo<16, 4>(v, lane);
    float* lg = candidato::logits(e);
    const uint32_t base = 2 * (__builtin_bitreverse32(lane) >> 27);
#pragma unroll
    for (uint32_t q = 0; q < 2; ++q) {
        const uint32_t k = base + q, linha = k / TOKENS_ONDA_PREFILL, token = t0 + tokenOnda + k % TOKENS_ONDA_PREFILL;
        if (token < m) lg[size_t(token) * ROTEADOS + r0 + linhaOnda + linha] = v[q];
    }
}

/**
 * Início da cópia FP16 permutada da entrada, gravada para a porta de expansão MoE.
 * @param r descritor do roteador
 * @return r.trabalho − bytes_ativacao_FP16(r.tokens): o fim da área de parcelas
 * @throws Não lança; exige a área de parcelas reservada imediatamente antes do trabalho do roteador.
 * @llmdoc ligar_MoE reserva parcelas e logo depois o trabalho do roteador e confere no HOST que o fim das parcelas
 *   é o começo do trabalho (o tamanho das parcelas, PARCELAS*M*OCULTO*4, é múltiplo do alinhamento do cursor).
 *   Assim este endereço é o mesmo de ativacao_porta (parcelas + deslocamento_ativacao_FP16), sem campo novo nos
 *   descritores dos kernels.
 */
__device__ __forceinline__ uint16_t* copia_ativacao_FP16(const Roteador& r) {
    return reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(r.trabalho) - bytes_ativacao_FP16(r.tokens));
}

/**
 * Calcula a sigmoid do especialista compartilhado e grava a cópia FP16 permutada dos tokens de um grupo.
 * @param r descritor do roteador
 * @param token0 índice global do primeiro token do grupo (< r.tokens, múltiplo de TOKENS_BLOCO_PREFILL)
 * @param m tokens válidos do grupo (1..TOKENS_BLOCO_PREFILL)
 * @return void
 * @throws Não lança.
 * @llmdoc A linha de r.matriz_compartilhada é carregada uma vez nos registradores da onda e reutilizada nos tokens
 *   dela (j = onda, onda + ONDAS_ROTEADOR_PREFILL, ...). Por token, a cadeia de CARGAS_LINHA_PREFILL cargas b128,
 *   candidato::acumular_b128, converter_bloco, f3moe::somar_grupo<32> e 1/(1+expf(-acumulado)) é idêntica (δ = 0).
 */
__device__ __forceinline__ void projetar_compartilhado_copia_prefill(const Roteador& r, uint32_t token0, uint32_t m) {
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint4* __restrict__ const pesos = reinterpret_cast<const uint4*>(r.matriz_compartilhada);
    const uint16_t* __restrict__ const base_x = r.x;
    uint16_t* __restrict__ const base_copia = copia_ativacao_FP16(r);
    float* __restrict__ const base_comp = r.compartilhado;
    uint4 pesos_reg[CARGAS_LINHA_PREFILL];
#pragma unroll
    for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) pesos_reg[c] = pesos[c * 32 + lane];
    for (uint32_t j = onda; j < m; j += ONDAS_ROTEADOR_PREFILL) {
        const uint4* __restrict__ const x = reinterpret_cast<const uint4*>(base_x + size_t(token0 + j) * OCULTO);
        uint4* __restrict__ const copia = reinterpret_cast<uint4*>(base_copia + size_t(token0 + j) * PASSO_ATIVACAO_FP16);
        uint4 blocos[CARGAS_LINHA_PREFILL];
#pragma unroll
        for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) blocos[c] = x[c * 32 + lane];
        float acumulado = 0.f;
#pragma unroll
        for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) {
            candidato::acumular_b128(pesos_reg[c], blocos[c], acumulado);
            copia[c * 32 + lane] = converter_bloco(blocos[c]);
        }
        acumulado = f3moe::somar_grupo<32>(acumulado);
        if (lane == 0) base_comp[token0 + j] = 1.f / (1.f + expf(-acumulado));
    }
}

/**
 * Projeta todos os ladrilhos de tokens em macro-blocos de 2.048 tokens, com o gate compartilhado e a cópia FP16.
 * @param r roteador com trabalho reservado
 * @return void
 * @throws Não lança.
 * @llmdoc Grade blocos_projecao_prefill(tokens). Dentro de cada macro-bloco (h residente no MALL), varrem-se faixas de
 *   GRUPOS_FAIXA_PREFILL grupos de linhas de W_gate, que ficam no L2 enquanto os tokens passam. Na primeira faixa, cada
 *   grupo de tokens começa pela CTA de projetar_compartilhado_copia_prefill, que só usa a memória: ela corre ao lado das
 *   projeções, que só usam a conta, e deixa o h do grupo no L2 para elas. Mesma cadeia FP32 por logit (escores_prefill)
 *   e por gate compartilhado (δ = 0).
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_ROTEADOR, ONDAS_SIMD_ROTEADOR_PREFILL) void projetar_roteador(Roteador r) {
    __shared__ LDSRoteadorPrefill lds;
    constexpr uint32_t CTAS_MACRO = MACRO_GRUPOS_TOKENS_PREFILL * (GRUPOS_LINHAS_PREFILL + 1);
    constexpr uint32_t CTAS_PRIMEIRA = GRUPOS_FAIXA_PREFILL + 1;  // por grupo de tokens: a cópia e a primeira faixa
    const uint32_t primeiroGrupo = blockIdx.x / CTAS_MACRO * MACRO_GRUPOS_TOKENS_PREFILL, indice = blockIdx.x % CTAS_MACRO;
    const uint32_t grupos = min(MACRO_GRUPOS_TOKENS_PREFILL,
                                (r.tokens + TOKENS_BLOCO_PREFILL - 1) / TOKENS_BLOCO_PREFILL - primeiroGrupo);
    uint32_t grupoTokens = primeiroGrupo + indice / CTAS_PRIMEIRA, grupoLinhas = indice % CTAS_PRIMEIRA - 1;
    if (indice >= grupos * CTAS_PRIMEIRA) {
        const uint32_t resto = indice - grupos * CTAS_PRIMEIRA, porFaixa = grupos * GRUPOS_FAIXA_PREFILL;
        grupoTokens = primeiroGrupo + resto % porFaixa / GRUPOS_FAIXA_PREFILL;
        grupoLinhas = (1 + resto / porFaixa) * GRUPOS_FAIXA_PREFILL + resto % GRUPOS_FAIXA_PREFILL;
    } else if (indice % CTAS_PRIMEIRA == 0) {
        const uint32_t token0 = grupoTokens * TOKENS_BLOCO_PREFILL;
        projetar_compartilhado_copia_prefill(r, token0, min(TOKENS_BLOCO_PREFILL, r.tokens - token0));
        return;
    }
    const uint32_t token0 = grupoTokens * TOKENS_BLOCO_PREFILL, ladrilho = token0 / 64;
    escores_prefill(entrada_ladrilho(r, ladrilho), min(64u, r.tokens - ladrilho * 64), token0 % 64,
                    grupoLinhas * LINHAS_BLOCO_PREFILL, lds);
}

/** Tokens por CTA da cauda por onda: um por onda; divide 64, então o grupo nunca cruza ladrilhos. */
constexpr uint32_t TOKENS_GRUPO_CAUDA = TAMANHO_BLOCO / 32;
static_assert(TOKENS_GRUPO_CAUDA == candidato::ONDAS && 64 % TOKENS_GRUPO_CAUDA == 0,
              "per-wave tail: one token per CTA wave, whole groups inside the tile");

/**
 * Interface F3 de um grupo de tokens que começa no token global `token0`, dentro de um ladrilho.
 * @param r descritor do roteador
 * @param token0 primeiro token do grupo (múltiplo de TOKENS_GRUPO_CAUDA)
 * @return entrada cujo token 0 é `token0`: logits(e) aponta para a linha do token na área do seu ladrilho
 * @llmdoc Só aritmética de ponteiros sobre entrada_ladrilho: trabalho avança mm0 linhas de logits, de modo que
 *   candidato::logits (trabalho + BYTES_CONTADOR) cai na linha mm0 do ladrilho. O contador do ladrilho não é lido
 *   nem gravado pela cauda. h, ids e pesos avançam mm0 tokens.
 */
__device__ __forceinline__ ::roteador::EntradaRoteador entrada_grupo_cauda(const Roteador& r, uint32_t token0) {
    const uint32_t ladrilho = token0 / 64, mm0 = token0 % 64;
    const auto e = entrada_ladrilho(r,ladrilho);
    return {e.h+size_t(mm0)*OCULTO, e.w_gate, e.ids+size_t(mm0)*ESCOLHAS, e.pesos+size_t(mm0)*ESCOLHAS,
            static_cast<unsigned char*>(e.trabalho)+size_t(mm0)*ROTEADOS*sizeof(float)};
}

/**
 * Fecha top-k e renormalização dos logits com uma onda por token (sem reler h).
 * @param r roteador com escores completos
 * @return void
 * @llmdoc Grade (tokens + 3) / 4: a CTA g trata os tokens 4g..4g + 3, a onda w o token 4g + w em candidato::cauda;
 *   o gate compartilhado e a cópia FP16 já foram gravados por projetar_roteador.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void fechar_roteador_onda(Roteador r) {
    const uint32_t token0 = blockIdx.x*TOKENS_GRUPO_CAUDA;
    const uint32_t m = min(TOKENS_GRUPO_CAUDA,r.tokens-token0);
    candidato::cauda(entrada_grupo_cauda(r,token0),m);
}

/**
 * Enfileira roteamento de todos os tokens, sem bloquear o host.
 * @param r matrizes BF16, saídas e trabalho
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em descritor incompleto ou capacidade insuficiente
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc O chamador usa indices/pesos/compartilhado resultantes na Entrada de
 *   enfileirar; pode reutilizar trabalho entre camadas depois da cauda.
 */

inline void enfileirar_roteador(Roteador r, hipStream_t fluxo) {
    const Orcamento o = orcar(r.tokens);
    exigir_ponteiro(r.x,16); exigir_ponteiro(r.matriz,16); exigir_ponteiro(r.matriz_compartilhada,16);
    exigir_ponteiro(r.indices,4); exigir_ponteiro(r.pesos,4); exigir_ponteiro(r.compartilhado,4);
    exigir_ponteiro(r.trabalho,16);
    if(r.bytes_trabalho < o.trabalho_roteador) throw std::invalid_argument("Large MoE: insufficient router work");
    hipLaunchKernelGGL(projetar_roteador,dim3(blocos_projecao_prefill(r.tokens)),dim3(TAMANHO_BLOCO_ROTEADOR),0,fluxo,r);
    exigir_HIP(hipGetLastError());
    const uint32_t grupos = (r.tokens+TOKENS_GRUPO_CAUDA-1)/TOKENS_GRUPO_CAUDA;
    hipLaunchKernelGGL(fechar_roteador_onda,dim3(grupos),dim3(TAMANHO_BLOCO),0,fluxo,r);
    exigir_HIP(hipGetLastError());
}

/**
 * Inicializa o latch antes de uma sequência inteira de camadas.
 * @param a controle com palavra de erro alocada
 * @param fluxo stream único da sequência
 * @return void
 * @throws std::invalid_argument se o ponteiro do latch não estiver alinhado
 * @throws std::runtime_error em falha HIP
 * @llmdoc Chamar uma vez antes da primeira camada, nunca entre camadas sem
 *   concluir a sequência anterior; falhas permanecem visíveis até concluir.
 */
inline void iniciar(Agrupamento a, hipStream_t fluxo) {
    exigir_ponteiro(a.erro,4);
    exigir_HIP(hipMemsetAsync(a.erro,0,sizeof(uint32_t),fluxo));
}

/**
 * Confere entradas e áreas do agrupamento CSR.
 * @param e entradas de top-k
 * @param a buffers do agrupamento dimensionados por orcar
 * @return Dimensoes dimensões do bloco
 * @throws std::invalid_argument em ponteiro ou capacidade de faixas fora do contrato
 * @llmdoc Só metadados host; não desreferencia ponteiros device.
 */
inline Dimensoes exigir_agrupamento(const Entrada& e, const Agrupamento& a) {
    const Dimensoes d = dimensionar(e.tokens);
    if(a.capacidade_faixas < d.capacidade_faixas)
        throw std::invalid_argument("Large MoE: invalid grid or range capacity");
    exigir_ponteiro(e.x,16); exigir_ponteiro(e.indices,4); exigir_ponteiro(e.pesos,4); exigir_ponteiro(e.compartilhado,4);
    exigir_ponteiro(a.contagens,4); exigir_ponteiro(a.prefixos,4); exigir_ponteiro(a.totais,4);
    exigir_ponteiro(a.deslocamentos,4); exigir_ponteiro(a.tokens,4); exigir_ponteiro(a.coeficientes,4);
    exigir_ponteiro(a.linhas,4); exigir_ponteiro(a.faixas,4); exigir_ponteiro(a.numero_faixas,4); exigir_ponteiro(a.erro,4);
    return d;
}

/**
 * Confere bancos e saídas aritméticas.
 * @param b bancos da camada
 * @param s saídas dimensionadas por orcar
 * @return void
 * @throws std::invalid_argument em ponteiro fora do contrato
 * @llmdoc Cobre porta/expansão e redução.
 */
inline void exigir_aritmetica(const Bancos& b, const Saidas& s) {
    exigir_ponteiro(b.porta,16); exigir_ponteiro(b.escala_porta,16); exigir_ponteiro(b.expansao,16);
    exigir_ponteiro(b.escala_expansao,16); exigir_ponteiro(b.reducao,16); exigir_ponteiro(b.escala_reducao,16);
    exigir_ponteiro(s.intermediario,16); exigir_ponteiro(s.parcelas,16); exigir_ponteiro(s.saida,16);
}

/**
 * Confere o acumulador da redução escolhido pelo lançador.
 * @param e entradas do bloco (quantidade de tokens)
 * @param a CSR lida pela redução
 * @param s saídas; acumulador tem de ser parcelas ou saida
 * @return void
 * @throws std::invalid_argument acumulador nulo, desalinhado, fora das duas áreas admitidas ou, na saída, sobreposto
 *   a uma área que a redução lê ou grava
 * @llmdoc Com o acumulador na saída, a redução grava a saída enquanto lê o intermediário, a CSR e o controle nas
 *   parcelas. Por isso a saída F32 [M][OCULTO] tem de ser
 *   disjunta de cada uma dessas áreas, nos tamanhos de orcar(M) (a lista de faixas pela capacidade da CSR). O
 *   acumulador nas parcelas é disjunto do controle e da cópia FP16 por construção (interface.h).
 */
inline void exigir_acumulador_reducao(const Entrada& e, const Agrupamento& a, const Saidas& s) {
    exigir_ponteiro(s.acumulador, 4);
    if(s.acumulador == s.parcelas) return;
    if(s.acumulador != s.saida)
        throw std::invalid_argument("Large MoE: reduction accumulator outside the partials and the output");
    const Orcamento o = orcar(e.tokens);
    const uintptr_t inicio = reinterpret_cast<uintptr_t>(s.saida), fim = inicio + o.saida;
    const struct { const void* ponteiro; size_t bytes; } lidas[] = {
        {s.intermediario, o.intermediario}, {s.parcelas, o.parcelas}, {a.deslocamentos, o.deslocamentos},
        {a.tokens, o.tokens}, {a.coeficientes, o.coeficientes}, {a.linhas, o.linhas},
        {a.faixas, size_t(a.capacidade_faixas) * sizeof(FaixaEspecialista)}, {a.numero_faixas, o.numero_faixas},
        {a.erro, o.erro}};
    for(const auto& area : lidas) {
        const uintptr_t outro = reinterpret_cast<uintptr_t>(area.ponteiro);
        if(inicio < outro + area.bytes && outro < fim)
            throw std::invalid_argument("Large MoE: accumulator in the output overlaps a reduction area");
    }
}

/**
 * Enfileira somente a CSR: contagem, prefixos, faixas e dispersão.
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos dimensionados por orcar
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc Produtor da CSR consumida pela aritmética GPU ou pelo owner NPU E3.
 *   Três kernels: contagem, prefixos com faixas (prefixar_grupos_preparar_faixas) e dispersão.
 */
inline void enfileirar_agrupamento(Entrada e, Agrupamento a, hipStream_t fluxo) {
    const Dimensoes d = exigir_agrupamento(e,a);
    hipLaunchKernelGGL(contar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a); exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(prefixar_grupos_preparar_faixas,dim3(1),dim3(TAMANHO_BLOCO_FAIXAS),0,fluxo,e,a); exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(dispersar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a); exigir_HIP(hipGetLastError());
}

/**
 * Enfileira a CSR com as faixas calculadas por segmento de tokens (MoE de N linhas do executor M8B).
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos, com faixas de capacidade capacidade_faixas_segmentos(e.tokens, tokensSegmento)
 * @param fluxo stream único do executor
 * @param tokensSegmento tokens de cada segmento (2048 no executor M8B), múltiplo de TOKENS_POR_GRUPO
 * @return void
 * @throws std::invalid_argument segmento fora do contrato, capacidade de faixas menor que capacidade_faixas_segmentos
 *   ou ponteiro fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc Mesma sequência de enfileirar_agrupamento (contagem, prefixos+faixas, dispersão), com
 *   prefixar_grupos_preparar_faixas_segmentos no lugar de prefixar_grupos_preparar_faixas. Contagem e dispersão são
 *   os kernels de produção, sem mudança.
 */
inline void enfileirar_agrupamento_segmentos(Entrada e, Agrupamento a, hipStream_t fluxo, uint32_t tokensSegmento) {
    const Dimensoes d = exigir_agrupamento(e,a);
    if(a.capacidade_faixas < capacidade_faixas_segmentos(e.tokens, tokensSegmento))
        throw std::invalid_argument("Large MoE: range capacity smaller than the segmented CSR's");
    if((e.tokens - 1) / tokensSegmento >= SEGMENTOS_MAXIMOS)
        throw std::invalid_argument("Large MoE: too many CSR segments");
    hipLaunchKernelGGL(contar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a); exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(prefixar_grupos_preparar_faixas_segmentos,dim3(1),dim3(TAMANHO_BLOCO_FAIXAS),0,fluxo,e,a,
        tokensSegmento / TOKENS_POR_GRUPO);
    exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(dispersar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a); exigir_HIP(hipGetLastError());
}

/** CUs por WGP do gfx1151 em modo WGP (o runtime HIP relata os WGPs como multiprocessadores). */
constexpr uint32_t CUS_POR_WGP = 2;
/** WGPs do produto (Radeon 8060S: 40 CUs). */
constexpr uint32_t WGPS = 40 / CUS_POR_WGP;
/** SIMD32 por WGP (dois por CU). */
constexpr uint32_t SIMDS_POR_WGP = 4;
/** Teto de ondas residentes por SIMD no RDNA3.5. */
constexpr uint32_t ONDAS_MAXIMAS_POR_SIMD = 16;
/** VGPRs por lane no arquivo de um SIMD em wave32 (tabela do alvo). */
constexpr uint32_t VGPRS_POR_SIMD = 1536;
/** Grânulo de alocação de VGPR em wave32 (tabela do alvo). */
constexpr uint32_t GRANULO_VGPR = 24;
/** VGPRs arquiteturais máximos por onda. */
constexpr uint32_t VGPRS_MAXIMOS_POR_ONDA = 256;
/** LDS de um WGP em modo WGP: 64 KiB por CU. */
constexpr uint32_t BYTES_LDS_POR_WGP = CUS_POR_WGP * 64 * 1024;
static_assert(TAMANHO_BLOCO % 32 == 0 && TAMANHO_BLOCO_REDUCAO % 32 == 0 && TAMANHO_BLOCO_PORTA % 32 == 0 &&
    TAMANHO_BLOCO_PORTA / 32 <= SIMDS_POR_WGP * ONDAS_MAXIMAS_POR_SIMD &&
    TAMANHO_BLOCO_REDUCAO / 32 <= SIMDS_POR_WGP * ONDAS_MAXIMAS_POR_SIMD, "CTA of whole wave32 waves");

/**
 * CTAs de um kernel que cabem ao mesmo tempo num WGP.
 * @param VGPRs VGPRs por lane do código objeto carregado
 * @param bytesLDS LDS estática por CTA do código objeto carregado
 * @param ondasPorCTA ondas wave32 da CTA do lançamento
 * @return mínimo entre o limite de VGPR e o de LDS, não nulo
 * @throws std::runtime_error se os recursos estiverem fora do alvo ou nenhuma CTA couber
 * @llmdoc Dedução pelas regras do alvo, sem medição: VGPRs arredondados ao
 *   grânulo dão as ondas por SIMD (teto 16); as ondas dos quatro SIMDs do WGP
 *   divididas pelas ondas da CTA dão o limite por VGPR; a LDS do WGP dividida
 *   pela LDS da CTA dá o limite por LDS. Supõe as ondas de cada CTA repartidas
 *   pelos SIMDs do WGP.
 */
inline uint32_t blocos_residentes_por_WGP(uint32_t VGPRs, uint32_t bytesLDS, uint32_t ondasPorCTA) {
    if(VGPRs == 0 || VGPRs > VGPRS_MAXIMOS_POR_ONDA || bytesLDS > BYTES_LDS_POR_WGP || ondasPorCTA == 0)
        throw std::runtime_error("Large MoE: kernel resources outside the gfx1151 target");
    const uint32_t alocados = (VGPRs + GRANULO_VGPR - 1) / GRANULO_VGPR * GRANULO_VGPR;
    const uint32_t ondasPorSIMD = std::min(ONDAS_MAXIMAS_POR_SIMD, VGPRS_POR_SIMD / alocados);
    const uint32_t porVGPR = SIMDS_POR_WGP * ondasPorSIMD / ondasPorCTA;
    const uint32_t porLDS = bytesLDS ? BYTES_LDS_POR_WGP / bytesLDS : porVGPR;
    const uint32_t blocos = std::min(porVGPR, porLDS);
    if(blocos == 0) throw std::runtime_error("Large MoE: no resident CTA per WGP");
    return blocos;
}

/**
 * Grade residente de um kernel, a partir dos atributos do código objeto carregado.
 * @param kernel ponteiro do kernel HIP
 * @param threads threads da CTA com que o kernel é lançado
 * @return WGPS vezes as CTAs residentes por WGP
 * @throws std::runtime_error em falha HIP ou recursos fora do alvo
 * @llmdoc hipFuncGetAttributes só lê os metadados do código objeto (VGPRs e LDS
 *   estática); não lança, não sincroniza e não consulta ocupação do runtime.
 */
template <typename Kernel>
inline uint32_t grade_residente(Kernel kernel, uint32_t threads) {
    hipFuncAttributes atributos{};
    exigir_HIP(hipFuncGetAttributes(&atributos, reinterpret_cast<const void*>(kernel)));
    if(atributos.numRegs <= 0 || atributos.maxThreadsPerBlock < int(threads))
        throw std::runtime_error("Large MoE: kernel attributes outside the contract");
    return WGPS * blocos_residentes_por_WGP(uint32_t(atributos.numRegs), uint32_t(atributos.sharedSizeBytes),
        threads / 32);
}

/**
 * Grades próprias da porta/expansão e da redução.
 * @llmdoc Cada kernel recebe exatamente as CTAs que cabem residentes ao mesmo
 *   tempo: nenhuma CTA espera outra terminar para começar, e cada uma anda com
 *   passo gridDim.x na sua lista de itens.
 */
struct GradeAritmetica {
    uint32_t portaExpansao;
    uint32_t reducao;
};

/**
 * Grades da aritmética, calculadas uma vez por processo.
 * @return grade residente de cada kernel
 * @throws std::runtime_error em falha HIP ou recursos fora do alvo
 * @llmdoc Inicialização estática local: os atributos são lidos na primeira
 *   chamada e reaproveitados; falha na leitura relança e tenta de novo na chamada
 *   seguinte. O código objeto já foi carregado pela reserva do prefill grande.
 *   A porta tem CTA de TAMANHO_BLOCO_PORTA threads; a redução, de TAMANHO_BLOCO_REDUCAO.
 */
inline GradeAritmetica obter_grade_aritmetica() {
    static const GradeAritmetica grade{grade_residente(calcular_porta_expansao,TAMANHO_BLOCO_PORTA),
                                       grade_residente(calcular_reducao,TAMANHO_BLOCO_REDUCAO)};
    return grade;
}

/**
 * Aponta o bilhete e a lista de faixas da porta para o trecho livre das parcelas.
 * @param tokens tokens do bloco
 * @param s saídas com as parcelas reservadas
 * @param a agrupamento, com a capacidade de faixas; recebe bilhete_porta e faixas_porta
 * @return void
 * @throws std::invalid_argument se a lista não couber antes da cópia FP16 da entrada
 * @llmdoc Os dois são gravados pela CSR (dispersar_rotas e prefixar_grupos_preparar_faixas) e lidos só pela porta.
 */
inline void ligar_controle_porta(uint32_t tokens, const Saidas& s, Agrupamento& a) {
    const size_t lista = deslocamento_faixas_porta(tokens);
    if(lista * sizeof(float) + size_t(a.capacidade_faixas) * sizeof(FaixaEspecialista) > deslocamento_ativacao_FP16(tokens))
        throw std::invalid_argument("Large MoE: gate range list overlaps the FP16 copy of the input");
    a.bilhete_porta = reinterpret_cast<uint32_t*>(
        s.parcelas + deslocamento_contadores_acumulador(tokens)) + size_t(tokens) * BLOCOS_ACUMULADOR + 1u;
    a.faixas_porta = reinterpret_cast<FaixaEspecialista*>(s.parcelas + lista);
}

/**
 * Enfileira porta/expansão e redução GPU sobre a CSR já enfileirada.
 * @param e entradas do bloco
 * @param a CSR produzida por enfileirar_agrupamento
 * @param b bancos imutáveis da camada
 * @param s saídas intermediario/parcelas
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em ponteiro fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Porta e redução calculam K completo numa CTA por item, sem mudar a ordem das somas. A porta recebe a lista
 *   de faixas própria (faixas_porta); a redução, a lista por especialista crescente.
 *   Confere antes de lançar o acumulador que o lançador escolheu (exigir_acumulador_reducao).
 */
inline void enfileirar_aritmetica(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo) {
    const GradeAritmetica grade = obter_grade_aritmetica();
    exigir_aritmetica(b,s);
    exigir_acumulador_reducao(e,a,s);
    exigir_ponteiro(a.bilhete_porta,4);
    exigir_ponteiro(a.faixas_porta,16);
    Agrupamento porta = a;
    porta.faixas = a.faixas_porta;
    hipLaunchKernelGGL(calcular_porta_expansao,dim3(grade.portaExpansao),dim3(TAMANHO_BLOCO_PORTA),0,fluxo,e,porta,b,s);
    exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(calcular_reducao,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
    exigir_HIP(hipGetLastError());
}

/**
 * Enfileira CSR e aritmética do bloco, deixando as onze parcelas por token prontas e sem somá-las.
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos dimensionados por orcar
 * @param b bancos imutáveis da camada, com escalas admitidas pela F3
 * @param s saídas dimensionadas por orcar
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Mesmas validações e mesmos lançamentos de enfileirar, menos a soma das
 *   parcelas: quem chama soma as parcelas no mesmo stream antes de outro operador
 *   reusar a arena do MoE (o prefill grande as soma na combinação HC fundida,
 *   prefill_grande::enfileirar_combinacao_residuo_adiado_normar_HC).
 *   Usa o s.acumulador recebido: o dono da arena (ligar_MoE e
 *   ligar_MoE_segmentos do prefill grande) o aponta para as parcelas, que a combinação fundida lê; só enfileirar e
 *   enfileirar_segmentos o trocam pela saída na própria cópia de s.
 */
inline void enfileirar_sem_combinacao(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo) {
    (void)exigir_agrupamento(e,a);
    exigir_aritmetica(b,s);
    (void)obter_grade_aritmetica();
    ligar_controle_porta(e.tokens,s,a);
    enfileirar_agrupamento(e,a,fluxo);
    enfileirar_aritmetica(e,a,b,s,fluxo);
}

/**
 * Enfileira CSR e aritmética do bloco, com a soma das parcelas em s.saida.
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos dimensionados por orcar
 * @param b bancos imutáveis da camada, com escalas admitidas pela F3
 * @param s saídas dimensionadas por orcar
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Não aceita sobreposição de buffers. Chamar iniciar antes da primeira
 *   camada e concluir depois da última; este lançamento não limpa falhas anteriores.
 *   Erro de dado impede kernels seguintes de escrever saída. Valida tudo, inclusive
 *   as grades residentes da aritmética, antes do primeiro lançamento. A soma das parcelas sai da própria redução,
 *   que acumula direto em s.saida (acumulador apontado para a saída nesta cópia local de s).
 */
inline void enfileirar(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo) {
    s.acumulador = s.saida;
    enfileirar_sem_combinacao(e,a,b,s,fluxo);
}

/**
 * Enfileira a CSR por segmentos e a aritmética de produção, sem somar as parcelas (MoE de N linhas do executor M8B).
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos, com faixas de capacidade capacidade_faixas_segmentos(e.tokens, tokensSegmento)
 * @param b bancos imutáveis da camada
 * @param s saídas dimensionadas por orcar
 * @param fluxo stream único do executor
 * @param tokensSegmento tokens de cada segmento (2048 no executor M8B)
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade/segmento fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Igual a enfileirar_sem_combinacao, só com enfileirar_agrupamento_segmentos no lugar de
 *   enfileirar_agrupamento: porta/expansão e redução são os kernels de produção, que só leem da faixa o bit pequeno,
 *   a quantidade, a primeira linha e o especialista.
 */
inline void enfileirar_sem_combinacao_segmentos(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo,
    uint32_t tokensSegmento) {
    (void)exigir_agrupamento(e,a);
    exigir_aritmetica(b,s);
    (void)obter_grade_aritmetica();
    ligar_controle_porta(e.tokens,s,a);
    enfileirar_agrupamento_segmentos(e,a,fluxo,tokensSegmento);
    enfileirar_aritmetica(e,a,b,s,fluxo);
}

/**
 * Enfileira a CSR por segmentos e a aritmética com o acumulador na saída (camada anterior à PLE no M8B).
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos, com faixas de capacidade capacidade_faixas_segmentos(e.tokens, tokensSegmento)
 * @param b bancos imutáveis da camada
 * @param s saídas dimensionadas por orcar, com a saída F32 [M][OCULTO]
 * @param fluxo stream único do executor
 * @param tokensSegmento tokens de cada segmento (2048 no executor M8B)
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade/segmento fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Igual a enfileirar (redução no acumulador), só com a CSR por segmentos:
 *   a camada 0 do prefill não funde a combinação e precisa da saída F32 do MoE para a combinação HC simples ou para a
 *   combinação dentro da PLE.
 */
inline void enfileirar_segmentos(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo,
    uint32_t tokensSegmento) {
    s.acumulador = s.saida;
    enfileirar_sem_combinacao_segmentos(e,a,b,s,fluxo,tokensSegmento);
}

/**
 * Confere o erro de dados e encerra explicitamente o bloco antes de publicar saída.
 * @param a controle do agrupamento enfileirado
 * @param fluxo stream do mesmo bloco
 * @return void
 * @throws std::runtime_error em erro HIP ou código de dado não nulo
 * @llmdoc Ponto de sincronização explícito após a última camada. O latch é
 *   persistente entre chamadas de enfileirar e somente iniciar pode limpá-lo.
 */
inline void concluir(Agrupamento a, hipStream_t fluxo) {
    uint32_t erro = 0;
    exigir_HIP(hipMemcpyAsync(&erro,a.erro,sizeof(uint32_t),hipMemcpyDeviceToHost,fluxo));
    exigir_HIP(hipStreamSynchronize(fluxo));
    if(erro) throw std::runtime_error("Large MoE: invalid data, code "+std::to_string(erro));
}
} // namespace moe_grande
