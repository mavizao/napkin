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
 *   A projeção do roteador do prefill varre os tokens em macro-blocos residentes no MALL (projetar_roteador) e absorve
 *   o gate do especialista compartilhado e a cópia FP16 permutada (projetar_compartilhado_copia_prefill); a cauda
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
/** Ondas da CTA no eixo das linhas; as outras ondas repartem os tokens (2 × 2 com 128 threads). */
constexpr uint32_t ONDAS_LINHAS_PREFILL = 2;
/** Ondas da CTA no eixo dos tokens. */
constexpr uint32_t ONDAS_TOKENS_PREFILL = TAMANHO_BLOCO / 32 / ONDAS_LINHAS_PREFILL;
/** Linhas de W_gate por CTA (grupo de linhas). */
constexpr uint32_t LINHAS_BLOCO_PREFILL = ONDAS_LINHAS_PREFILL * LINHAS_ONDA_PREFILL;
/** Tokens por CTA (grupo de tokens, dentro de um ladrilho de 64). */
constexpr uint32_t TOKENS_BLOCO_PREFILL = ONDAS_TOKENS_PREFILL * TOKENS_ONDA_PREFILL;
/** Grupos de linhas de W_gate. */
constexpr uint32_t GRUPOS_LINHAS_PREFILL = ROTEADOS / LINHAS_BLOCO_PREFILL;
/** Grupos de linhas de W_gate mais 1 grupo extra por bloco de 16 tokens para gate compartilhado + cópia FP16. */
constexpr uint32_t GRUPOS_LINHAS_TOTAIS_PREFILL = GRUPOS_LINHAS_PREFILL + 1;
/** Grupos de tokens por ladrilho de 64 tokens. */
constexpr uint32_t GRUPOS_TOKENS_LADRILHO_PREFILL = 64 / TOKENS_BLOCO_PREFILL;
/** Grupos de tokens de um macro-bloco (128 × 16 = 2.048 tokens, <= 10,5 MB de h residentes nos 32 MB do MALL). */
constexpr uint32_t MACRO_GRUPOS_TOKENS_PREFILL = 128;
/** Grupos de linhas de uma faixa da grade: a faixa de W (128 linhas, 640 KB) fica no L2 enquanto os tokens passam. */
constexpr uint32_t GRUPOS_FAIXA_PREFILL = 8;
/** Palavras de 32 bits (2 BF16) por metade de carga b128: a posição c é lida em duas metades b64. */
constexpr uint32_t PALAVRAS_METADE_PREFILL = 2;
/** Cargas b128 por lane numa linha de 2560 BF16 (10 × 32 lanes × 8 elementos). */
constexpr uint32_t CARGAS_LINHA_PREFILL = OCULTO / (32 * 8);
/** Bytes de uma linha de W_gate ou de um token de h (BF16). */
constexpr uint32_t BYTES_LINHA_PREFILL = OCULTO * 2;
/** Ondas por SIMD pedidas ao alocador na projeção (teto de 1536/8 = 192 VGPRs), a ocupação da base final-10. */
constexpr uint32_t ONDAS_SIMD_ROTEADOR_PREFILL = 8;
static_assert(TAMANHO_BLOCO / 32 == ONDAS_LINHAS_PREFILL * ONDAS_TOKENS_PREFILL && 64 % TOKENS_BLOCO_PREFILL == 0 &&
              MACRO_GRUPOS_TOKENS_PREFILL % GRUPOS_TOKENS_LADRILHO_PREFILL == 0 &&
              ROTEADOS % LINHAS_BLOCO_PREFILL == 0 && GRUPOS_LINHAS_PREFILL % GRUPOS_FAIXA_PREFILL == 0 &&
              ACUMULADORES_PREFILL == 64 && OCULTO % (32 * 8) == 0 && CARGAS_LINHA_PREFILL >= 1,
              "prefill projection: 2x2 waves of 8x8, whole 64-token tile in groups and macro-blocks, whole ranges");

/**
 * Grupos de tokens de 16 de todos os ladrilhos (o último ladrilho também conta 4 grupos).
 * @param tokens tokens do bloco
 * @return ladrilhos × GRUPOS_TOKENS_LADRILHO_PREFILL
 * @llmdoc Grupos além de m no último ladrilho existem na grade e saem sem trabalho.
 */
__host__ __device__ constexpr uint32_t grupos_tokens_prefill(uint32_t tokens) {
    return (tokens + 63) / 64 * GRUPOS_TOKENS_LADRILHO_PREFILL;
}

/**
 * CTAs da grade 1D do projetar_roteador (projeção de W_gate + gate compartilhado e cópia FP16).
 * @param tokens tokens do bloco
 * @return GRUPOS_LINHAS_TOTAIS_PREFILL × grupos_tokens_prefill(tokens)
 * @llmdoc Usado pelo enfileirar_roteador; cada grupo de 16 tokens recebe GRUPOS_LINHAS_PREFILL CTAs de W_gate e 1 CTA
 *   de gate compartilhado + cópia FP16 dentro do mesmo macro-bloco de 2.048 tokens.
 */
__host__ __device__ constexpr uint32_t blocos_projecao_prefill(uint32_t tokens) {
    return GRUPOS_LINHAS_TOTAIS_PREFILL * grupos_tokens_prefill(tokens);
}

/**
 * Elemento i (0..3) de uma metade b64 de carga b128 de BF16, estendido a FP32.
 * @param v metade (palavras x, y = elementos 4p..4p+3 da carga)
 * @param i posição na metade, constante depois do desenrolar
 * @return o mesmo operando FP32 de candidato::acumular_b128 (lo << 16 nos pares, hi & 0xffff0000 nos ímpares)
 * @llmdoc A extensão BF16 → FP32 é exata; só muda quantas vezes cada carga é estendida.
 */
__device__ __forceinline__ float elemento_metade(const uint2& v, uint32_t i) {
    const uint32_t palavra = (i >> 1) == 0 ? v.x : v.y;
    return __uint_as_float((i & 1u) ? (palavra & 0xffff0000u) : (palavra << 16));
}

/**
 * Cargas de uma metade da posição c: as 8 linhas de peso e os 8 tokens de h da onda.
 * @llmdoc Um dos dois jogos de registradores do laço de c em escores_prefill.
 */
struct MetadeRoteadorPrefill {
    uint2 peso[LINHAS_ONDA_PREFILL];
    uint2 h[TOKENS_ONDA_PREFILL];
};

/**
 * Inícios (uniformes na onda) das 8 linhas de W_gate e dos 8 tokens de h da onda.
 * @llmdoc Base uniforme + deslocamento de 32 bits da lane: as cargas saem na forma global_load v, v_desl, s[base].
 */
struct BasesRoteadorPrefill {
    const unsigned char* peso[LINHAS_ONDA_PREFILL];
    const unsigned char* h[TOKENS_ONDA_PREFILL];
};

/**
 * Carga b64 da global como leitura atômica relaxada de escopo de onda.
 * @param base início uniforme da linha ou do token
 * @param deslocamento bytes a partir da base (por lane), múltiplo de 16
 * @param parte 0 ou 8: metade do b128 (constante depois do desenrolar)
 * @return as duas palavras (x no endereço menor)
 * @llmdoc No gfx11 a leitura relaxada de escopo de onda é o mesmo global_load_b64, sem bits de cache. Ser atômica
 *   impede o InstCombine de juntar a carga do fim da volta com a do prólogo num load depois do phi (o que trazia o
 *   pedido da metade seguinte para o topo da volta, colado à espera vmcnt(0)). A parte entra como deslocamento à
 *   parte do ponteiro (imediato da instrução), não somada ao deslocamento de 32 bits da lane.
 */
__device__ __forceinline__ uint2 carregar_b64_prefill(const unsigned char* base, uint32_t deslocamento, uint32_t parte) {
    const unsigned char* endereco = base + deslocamento;
    const unsigned long long v = __hip_atomic_load(reinterpret_cast<const unsigned long long*>(endereco + parte),
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WAVEFRONT);
    return make_uint2(uint32_t(v), uint32_t(v >> 32));
}

/**
 * Pede as cargas b64 da metade `metade` (0..19) da linha: elementos 4·metade..4·metade+3 de cada lane.
 * @param destino jogo que recebe as cargas
 * @param bases inícios uniformes das linhas e dos tokens da onda
 * @param deslocamentoLane 16 × lane
 * @param metade índice da metade na linha: posição c = metade / 2, parte = metade % 2
 * @return void
 * @llmdoc Só cargas, sem espera: o consumo fica para depois da outra metade. O b64 da lane na metade (c, p) começa
 *   no byte 16·(32c + lane) + 8p da linha, o mesmo b128 de candidato::escores lido em duas vezes.
 */
__device__ __forceinline__ void pedir_metade_prefill(MetadeRoteadorPrefill& destino, const BasesRoteadorPrefill& bases,
                                                     uint32_t deslocamentoLane, uint32_t metade) {
    const uint32_t deslocamento = deslocamentoLane + (metade >> 1) * 512, parte = (metade & 1u) * 8;
#pragma unroll
    for (uint32_t j = 0; j < LINHAS_ONDA_PREFILL; ++j)
        destino.peso[j] = carregar_b64_prefill(bases.peso[j], deslocamento, parte);
#pragma unroll
    for (uint32_t t = 0; t < TOKENS_ONDA_PREFILL; ++t)
        destino.h[t] = carregar_b64_prefill(bases.h[t], deslocamento, parte);
}

/** Valores estendidos por elemento da metade: as 8 linhas de peso e depois os 8 tokens de h. */
constexpr uint32_t VALORES_ELEMENTO_VAZAO = LINHAS_ONDA_PREFILL + TOKENS_ONDA_PREFILL;
/** Elementos (BF16) de cada lane numa metade b64. */
constexpr uint32_t ELEMENTOS_METADE_VAZAO = 2 * PALAVRAS_METADE_PREFILL;
/** Grupos de ordem no fonte por elemento: cada grupo junta 2 quadras (8 fmaf) e 2 extensões do elemento seguinte. */
constexpr uint32_t GRUPOS_ELEMENTO_VAZAO = 8;

/**
 * Valor v (0..15) do elemento i da metade, estendido a FP32: v < 8 é a linha de peso v, v ≥ 8 é o token v − 8.
 * @param cargas jogo da metade
 * @param i elemento na metade (0..3), constante depois do desenrolar
 * @param v índice do valor, constante depois do desenrolar
 * @return o mesmo operando FP32 de elemento_metade
 * @llmdoc Só reorganiza qual extensão sai em qual ponto do escalonamento; a extensão é a de elemento_metade.
 */
__device__ __forceinline__ float valor_elemento_vazao(const MetadeRoteadorPrefill& cargas, uint32_t i, uint32_t v) {
    return v < LINHAS_ONDA_PREFILL ? elemento_metade(cargas.peso[v], i)
                                   : elemento_metade(cargas.h[v - LINHAS_ONDA_PREFILL], i);
}

/**
 * Acumula uma metade nos 64 logits da onda, com a extensão do elemento seguinte intercalada às fmaf do atual.
 * @param s acumuladores [linha][token], atualizados
 * @param cargas jogo da metade
 * @return void
 * @llmdoc Os elementos i = 0..3 da metade entram em ordem; em cada um, as 16 quadras (2 linhas × 2 tokens, em ordem
 *   cruzada: fmaf vizinhas não dividem peso nem x; s[j][t] = fmaf(peso_j[i], h_t[i], s[j][t])) saem na mesma
 *   região de escalonamento que as 16 extensões (v_lshlrev/v_and) do elemento i + 1, com uma barreira só no fim do
 *   elemento (barreira por grupo de 8 fmaf deixa poucas parelhas sem conflito de banco e as fmaf saem simples). As extensões só existem no
 *   slot Y do VOPD; ao lado das fmaf, saem como
 *   v_dual_fmac :: v_dual_lshlrev/and em vez de instruções simples. Por acumulador, os elementos 8c+4p+i entram em
 *   ordem crescente de i, uma fmaf por elemento, e a metade p = 0 antes da 1: a mesma sequência de fmaf de
 *   candidato::acumular_b128. Os valores vivos são os de 2 elementos. Os 64 acumuladores são independentes entre si.
 */
__device__ __forceinline__ void acumular_metade_vazao(float (&s)[LINHAS_ONDA_PREFILL][TOKENS_ONDA_PREFILL],
                                                      const MetadeRoteadorPrefill& cargas) {
    float atual[VALORES_ELEMENTO_VAZAO];
#pragma unroll
    for (uint32_t v = 0; v < VALORES_ELEMENTO_VAZAO; ++v) atual[v] = valor_elemento_vazao(cargas, 0, v);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (uint32_t i = 0; i < ELEMENTOS_METADE_VAZAO; ++i) {
        float seguinte[VALORES_ELEMENTO_VAZAO];
        const float* peso = atual;
        const float* x = atual + LINHAS_ONDA_PREFILL;
#pragma unroll
        for (uint32_t g = 0; g < GRUPOS_ELEMENTO_VAZAO; ++g) {
            if (i + 1 < ELEMENTOS_METADE_VAZAO) {
                seguinte[2 * g] = valor_elemento_vazao(cargas, i + 1, 2 * g);
                seguinte[2 * g + 1] = valor_elemento_vazao(cargas, i + 1, 2 * g + 1);
            }
#pragma unroll
            for (uint32_t k = 2 * g; k < 2 * g + 2; ++k) {
                // quadra k na ordem cruzada: t em passos de 2 por fora, j em passos de 2 por dentro
                const uint32_t t = 2 * (k / (LINHAS_ONDA_PREFILL / 2)), j = 2 * (k % (LINHAS_ONDA_PREFILL / 2));
                s[j][t] = fmaf(peso[j], x[t], s[j][t]);
                s[j + 1][t + 1] = fmaf(peso[j + 1], x[t + 1], s[j + 1][t + 1]);
                s[j + 1][t] = fmaf(peso[j + 1], x[t], s[j + 1][t]);
                s[j][t + 1] = fmaf(peso[j], x[t + 1], s[j][t + 1]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        if (i + 1 < ELEMENTOS_METADE_VAZAO) {
#pragma unroll
            for (uint32_t v = 0; v < VALORES_ELEMENTO_VAZAO; ++v) atual[v] = seguinte[v];
        }
    }
}

/**
 * Um passo da soma transposta: o par de lanes l, l ^ D junta grupos de D lanes em grupos de 2D.
 * @tparam D distância do par (1, 2, 4, 8, 16, na ordem de f3moe::somar_grupo)
 * @tparam N acumuladores válidos em v antes do passo (64/32/16/8/4)
 * @param v somas parciais da lane; depois do passo, v[0..N/2) válidos
 * @param lane lane da onda
 * @return void
 * @llmdoc A lane com o bit D apagado fica com v[q] e a com o bit aceso com v[q + N/2]; cada uma manda à parceira a
 *   metade que não fica. O nó novo é sempre (parcial do grupo de lanes mais baixo) + (parcial do grupo mais alto),
 *   o mesmo nó, com o mesmo operando à esquerda, que somar_grupo<32> forma na lane 0. A troca é a própria
 *   f3moe::trocar_xor<D> (DPP row_xmask ou v_permlanex16). Molde: a soma transposta da r58 (moe-resto-r1).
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
 * Escores de 8 linhas × 8 tokens de uma onda, com reúso de h e do peso.
 * @param e entrada do ladrilho (h BF16 [m][2560], W_gate, trabalho com logits)
 * @param m tokens do ladrilho (1..64)
 * @param t0 primeiro token da onda no ladrilho (< m)
 * @param r0 primeira linha de W_gate da onda
 * @return void
 * @llmdoc As 20 metades da linha (posição c = metade / 2) andam em dois jogos de registradores: a metade seguinte é pedida
 *   antes de acumular a atual (laço c = 0..8; a posição 9 fica fora dele e só pede a metade 19, sem reler nada).
 *   Por (linha, token) o acumulador começa em 0, recebe c = 0..9 em ordem e, em cada c,
 *   fmaf(peso, x, s) nos elementos 8c..8c+7 da lane na ordem de acumular_b128; depois a soma entre lanes forma os
 *   mesmos nós de f3moe::somar_grupo<32> (somar_transposto_passo, D = 1..16), e a lane l fica com os logits
 *   k = 2·inverso5(l) + {0, 1}, k = linha·8 + token: a mesma sequência de operações FP32 da F3, logo os mesmos bits.
 *   Tokens além de m leem o token m − 1 (endereço válido) e não gravam. Sem LDS e sem barreira. O acumulador de cada
 *   metade é acumular_metade_vazao.
 */
__device__ __forceinline__ void escores_prefill(const ::roteador::EntradaRoteador& e, uint32_t m, uint32_t t0,
                                                uint32_t r0) {
    const uint32_t lane = threadIdx.x % 32, deslocamentoLane = 16 * lane;
    float* lg = candidato::logits(e);
    BasesRoteadorPrefill bases;
#pragma unroll
    for (uint32_t j = 0; j < LINHAS_ONDA_PREFILL; ++j)
        // o min (sempre r0 + j, pois r0 ≤ ROTEADOS − 8) impede o compilador de juntar as 8 linhas numa base só com
        // deslocamentos constantes de 5 120 B, fora do alcance do imediato, o que montava endereços de 64 bits em VGPR
        bases.peso[j] = reinterpret_cast<const unsigned char*>(e.w_gate) +
                        size_t(min(r0 + j, ROTEADOS - 1)) * BYTES_LINHA_PREFILL;
#pragma unroll
    for (uint32_t t = 0; t < TOKENS_ONDA_PREFILL; ++t)
        bases.h[t] = reinterpret_cast<const unsigned char*>(e.h) + size_t(min(t0 + t, m - 1)) * BYTES_LINHA_PREFILL;
    float s[LINHAS_ONDA_PREFILL][TOKENS_ONDA_PREFILL];
#pragma unroll
    for (uint32_t j = 0; j < LINHAS_ONDA_PREFILL; ++j)
#pragma unroll
        for (uint32_t t = 0; t < TOKENS_ONDA_PREFILL; ++t) s[j][t] = 0.f;
    MetadeRoteadorPrefill primeira, segunda;
    pedir_metade_prefill(primeira, bases, deslocamentoLane, 0);
#pragma unroll 1
    for (uint32_t c = 0; c + 1 < CARGAS_LINHA_PREFILL; ++c) {
        pedir_metade_prefill(segunda, bases, deslocamentoLane, 2 * c + 1);
        // barreira de escalonamento: o pedido fica antes das fmaf da outra metade (o escalonador o descia até a
        // espera para poupar registradores)
        __builtin_amdgcn_sched_barrier(0);
        acumular_metade_vazao(s,primeira);
        pedir_metade_prefill(primeira, bases, deslocamentoLane, 2 * c + 2);
        __builtin_amdgcn_sched_barrier(0);
        acumular_metade_vazao(s,segunda);
    }
    // última posição (c = 9) fora do laço: só a metade 19 a pedir, sem reler nenhuma metade
    pedir_metade_prefill(segunda, bases, deslocamentoLane, 2 * CARGAS_LINHA_PREFILL - 1);
    __builtin_amdgcn_sched_barrier(0);
    acumular_metade_vazao(s,primeira);
    __builtin_amdgcn_sched_barrier(0);
    acumular_metade_vazao(s,segunda);
    float v[ACUMULADORES_PREFILL];
#pragma unroll
    for (uint32_t i = 0; i < ACUMULADORES_PREFILL; ++i) v[i] = s[i / TOKENS_ONDA_PREFILL][i % TOKENS_ONDA_PREFILL];
    somar_transposto_passo<1, 64>(v, lane);
    somar_transposto_passo<2, 32>(v, lane);
    somar_transposto_passo<4, 16>(v, lane);
    somar_transposto_passo<8, 8>(v, lane);
    somar_transposto_passo<16, 4>(v, lane);
    const uint32_t base = 2 * (__builtin_bitreverse32(lane) >> 27);
#pragma unroll
    for (uint32_t q = 0; q < 2; ++q) {
        const uint32_t k = base + q, linha = k / TOKENS_ONDA_PREFILL, token = t0 + k % TOKENS_ONDA_PREFILL;
        if (token < m) lg[size_t(token) * ROTEADOS + r0 + linha] = v[q];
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
 * Calcula a sigmoid do especialista compartilhado e grava a cópia FP16 permutada para até 16 tokens de um grupo.
 * @param r descritor do roteador
 * @param token0 índice global do primeiro token do grupo (< r.tokens, múltiplo de TOKENS_BLOCO_PREFILL)
 * @param m tokens válidos do grupo (1..TOKENS_BLOCO_PREFILL)
 * @return void
 * @llmdoc Executado pelo grupo de linha extra de projetar_roteador enquanto o macro-bloco de 2.048 tokens de h está
 *   quente no MALL. A linha de r.matriz_compartilhada é carregada uma vez nos registradores da onda e reutilizada nos
 *   até 4 tokens atribuídos à onda (j = onda, onda + 4, ...). Por token, a cadeia de CARGAS_LINHA_PREFILL cargas b128,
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
    for (uint32_t j = onda; j < m; j += TAMANHO_BLOCO / 32) {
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
 * Projeta todos os ladrilhos de tokens em macro-blocos de 2.048 tokens, absorvendo gate compartilhado e cópia FP16.
 * @param r roteador com trabalho reservado
 * @return void
 * @llmdoc Grade blocos_projecao_prefill(tokens). Os grupos de 16 tokens são particionados em macro-blocos de até
 *   MACRO_GRUPOS_TOKENS_PREFILL (2.048 tokens, <= 10,5 MB de h residentes nos 32 MB do MALL). Dentro de cada
 *   macro-bloco, varrem-se primeiro as faixas de GRUPOS_FAIXA_PREFILL grupos de linhas de W_gate (128 linhas no L2
 *   enquanto os tokens do macro-bloco passam) e, em seguida, 1 CTA por grupo de 16 tokens que executa
 *   projetar_compartilhado_copia_prefill reutilizando h quente no MALL. Mesma cadeia FP32 por logit (escores_prefill)
 *   e por gate compartilhado (δ = 0), eliminando 3 releituras DRAM de h nas faixas de W_gate e a 5ª leitura na cauda.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO, ONDAS_SIMD_ROTEADOR_PREFILL) void projetar_roteador(Roteador r) {
    const uint32_t totalGruposTokens = grupos_tokens_prefill(r.tokens);
    const uint32_t ctasMacroCheio = MACRO_GRUPOS_TOKENS_PREFILL * GRUPOS_LINHAS_TOTAIS_PREFILL;
    const uint32_t macro = blockIdx.x / ctasMacroCheio;
    const uint32_t idxNoMacro = blockIdx.x % ctasMacroCheio;
    const uint32_t gtBase = macro * MACRO_GRUPOS_TOKENS_PREFILL;
    const uint32_t gtMacro = min(MACRO_GRUPOS_TOKENS_PREFILL, totalGruposTokens - gtBase);
    const uint32_t ctasProjecaoMacro = gtMacro * GRUPOS_LINHAS_PREFILL;
    if (idxNoMacro >= ctasProjecaoMacro) {
        const uint32_t grupoTokens = gtBase + (idxNoMacro - ctasProjecaoMacro);
        const uint32_t token0 = grupoTokens * TOKENS_BLOCO_PREFILL;
        if (token0 >= r.tokens) return;
        const uint32_t mGrupo = min(TOKENS_BLOCO_PREFILL, r.tokens - token0);
        projetar_compartilhado_copia_prefill(r, token0, mGrupo);
        return;
    }
    const uint32_t porFaixa = GRUPOS_FAIXA_PREFILL * gtMacro;
    const uint32_t faixa = idxNoMacro / porFaixa, resto = idxNoMacro % porFaixa;
    const uint32_t grupoTokens = gtBase + resto / GRUPOS_FAIXA_PREFILL;
    const uint32_t grupoLinhas = faixa * GRUPOS_FAIXA_PREFILL + resto % GRUPOS_FAIXA_PREFILL;
    const uint32_t ladrilho = grupoTokens / GRUPOS_TOKENS_LADRILHO_PREFILL;
    const uint32_t m = min(64u, r.tokens - ladrilho * 64);
    const uint32_t onda = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    const uint32_t t0 = grupoTokens % GRUPOS_TOKENS_LADRILHO_PREFILL * TOKENS_BLOCO_PREFILL +
                        onda / ONDAS_LINHAS_PREFILL * TOKENS_ONDA_PREFILL;
    if (t0 >= m) return;
    const uint32_t r0 = grupoLinhas * LINHAS_BLOCO_PREFILL + onda % ONDAS_LINHAS_PREFILL * LINHAS_ONDA_PREFILL;
    escores_prefill(entrada_ladrilho(r, ladrilho), m, t0, r0);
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
    hipLaunchKernelGGL(projetar_roteador,dim3(blocos_projecao_prefill(r.tokens)),dim3(TAMANHO_BLOCO),0,fluxo,r);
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
 * Enfileira porta/expansão e redução GPU sobre a CSR já enfileirada.
 * @param e entradas do bloco
 * @param a CSR produzida por enfileirar_agrupamento
 * @param b bancos imutáveis da camada
 * @param s saídas intermediario/parcelas
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em ponteiro fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Porta e redução calculam K completo numa CTA por item, sem mudar a ordem das somas.
 *   Confere antes de lançar o acumulador que o lançador escolheu (exigir_acumulador_reducao).
 */
inline void enfileirar_aritmetica(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo) {
    const GradeAritmetica grade = obter_grade_aritmetica();
    exigir_aritmetica(b,s);
    exigir_acumulador_reducao(e,a,s);
    exigir_ponteiro(a.bilhete_porta,4);
    hipLaunchKernelGGL(calcular_porta_expansao,dim3(grade.portaExpansao),dim3(TAMANHO_BLOCO_PORTA),0,fluxo,e,a,b,s);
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
    a.bilhete_porta = reinterpret_cast<uint32_t*>(
        s.parcelas + deslocamento_contadores_acumulador(e.tokens)) + size_t(e.tokens) * BLOCOS_ACUMULADOR + 1u;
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
    a.bilhete_porta = reinterpret_cast<uint32_t*>(
        s.parcelas + deslocamento_contadores_acumulador(e.tokens)) + size_t(e.tokens) * BLOCOS_ACUMULADOR + 1u;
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
