/**
 * Projeção de descida do HC no prefill (N = HC_LINHAS_BAIXO, K = HC_LARGURA, peso INT8), em ladrilhos próprios.
 *
 * Responsabilidades:
 * - escolher a divisão do bloco pelo número de tokens;
 * - calcular um ladrilho de tokens por todas as linhas de peso, com K inteiro ou uma das oito partes de K por CTA;
 * - calcular K inteiro por CTA com a sobra de tokens repartida entre as 20 CTAs;
 * - somar as partes na ordem p0+p1+...+p7 e publicar silu BF16 e inject FP32.
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc Usa as primitivas de gemm_denso.h (conversão dos pesos, esperas, barreira da LDS e epílogo por canal) e é
 *   lançado por lancar_HC_baixo_proprio. Todas as formas dão os mesmos bits de gemm_denso_blocos em HC_BAIXO: mesmos WMMA
 *   K16 em ordem crescente dentro de cada parte de K, mesma soma das partes em FP32 e mesmo epílogo por elemento.
 */
#pragma once
#include <type_traits>
#include "gemm_denso.h"

namespace megakernel::prefill_denso {

/** Partes de K somadas em separado; a ordem p0+p1+...+p7 é a da primitiva de produção. */
inline constexpr int PARTES_HC_BAIXO = 8;
/** Fragmentos de 16 linhas de peso que existem de fato (N arredondado a 16). */
inline constexpr int FRAGMENTOS_HC_BAIXO = (dimensoes_modelo::HC_LINHAS_BAIXO + 15) / 16;
/** Tokens do ladrilho com K inteiro: 20 ladrilhos, um por WGP, cobrem 1.920 tokens. */
inline constexpr int LINHAS_HC_BAIXO_INTEIRO = 96;
/** Colunas de ondas das CTAs com K inteiro. */
inline constexpr int COLUNAS_ONDA_HC_BAIXO_INTEIRO = 8;
/** Colunas de ondas do ladrilho com uma parte de K por CTA. */
inline constexpr int COLUNAS_ONDA_HC_BAIXO_PARTES = 6;
/** Ondas por SIMD do ladrilho com K inteiro: uma CTA de 24 ondas por WGP. */
inline constexpr int ONDAS_SIMD_HC_BAIXO_INTEIRO = 6;
/** Ondas por SIMD do ladrilho em partes: teto de 120 VGPR com 128 tokens, para duas CTAs por WGP. */
constexpr int ondas_SIMD_HC_baixo_partes(int linhas) { return linhas == 128 ? 12 : 1; }
/** CTAs do lançamento repartido: uma por WGP da placa. */
inline constexpr int CTAS_HC_BAIXO_REPARTIDO = 20;
/** Filas de 16 tokens da CTA repartida: até seis fixas e uma que atende a sobra, ou sete fixas. */
inline constexpr int FILAS_HC_BAIXO_REPARTIDO = 7;
/** Ondas da CTA repartida: quatro pares de filas por oito colunas. */
inline constexpr int ONDAS_HC_BAIXO_REPARTIDO = (FILAS_HC_BAIXO_REPARTIDO + 1) / 2 * COLUNAS_ONDA_HC_BAIXO_INTEIRO;
/** Maior bloco de um lançamento repartido: as sete filas das vinte CTAs cheias. */
inline constexpr int MAIOR_HC_BAIXO_REPARTIDO = 16 * FILAS_HC_BAIXO_REPARTIDO * CTAS_HC_BAIXO_REPARTIDO;
static_assert(CTAS_HC_BAIXO_REPARTIDO <= CONTADORES_HC_BAIXO, "one counter per leftover fragment");

/** Formas de dividir um bloco do HC baixo entre as CTAs. */
enum class FormaHCBaixo { PARTES_64, PARTES_128, INTEIRO, REPARTIDO };

/**
 * Escolhe a forma do HC baixo para um bloco.
 * @param m tokens do bloco, acima de 96 e até MAIOR_HC_BAIXO_REPARTIDO.
 * @return a forma mais rápida medida para o tamanho.
 * @throws Não lança.
 * @llmdoc Uma parte de K por CTA até duas filas de 16 tokens por WGP. De 1.601 a 1.920 tokens, o ladrilho inteiro de 96
 *   ocupa de 17 a 20 WGPs com 24 ondas por CTA. Nos demais, a CTA repartida, de 32 ondas, divide a sobra entre os 20.
 */
constexpr FormaHCBaixo forma_HC_baixo(int m) {
    if (m < 128) return FormaHCBaixo::PARTES_64;
    if (m < 2 * 16 * CTAS_HC_BAIXO_REPARTIDO) return FormaHCBaixo::PARTES_128;
    if (m > 5 * 16 * CTAS_HC_BAIXO_REPARTIDO && m <= LINHAS_HC_BAIXO_INTEIRO * CTAS_HC_BAIXO_REPARTIDO)
        return FormaHCBaixo::INTEIRO;
    return FormaHCBaixo::REPARTIDO;
}

/**
 * Diz se o HC baixo do modelo compilado usa os ladrilhos próprios deste arquivo.
 * @return verdadeiro com 17 fragmentos de peso (260 linhas), a forma que estes ladrilhos repartem.
 * @throws Não lança.
 * @llmdoc Fonte única da condição do lançador; os outros modelos seguem em gemm_denso_blocos.
 */
constexpr bool HC_baixo_proprio() { return FRAGMENTOS_HC_BAIXO == 17; }

/**
 * WMMA de uma onda do HC baixo sobre os dois estágios da LDS.
 * @tparam FN maior número de fragmentos de 16 linhas de peso da onda.
 * @tparam PLANO_A bytes entre dois pedaços de 16 bytes da mesma linha de A.
 * @tparam PLANO_B o mesmo para B.
 * @llmdoc Um plano da LDS guarda o mesmo pedaço de 16 bytes de todas as linhas, então cada operando sai de um só registrador
 *   de endereço mais deslocamentos constantes. Cada passo tem K32: quatro planos por estágio e dois subpassos K16. A onda
 *   cobre até FM filas de 16 tokens. Ordem por acumulador: subpassos K16 crescentes.
 */
template <int FN, int PLANO_A, int PLANO_B>
struct OndaHCBaixo {
    static constexpr int FM = 2, C = 4, SUB = 2, INICIO_B = 2 * C * PLANO_A;
    // Máscaras de classe de instrução do __builtin_amdgcn_sched_group_barrier (contrato do LLVM AMDGPU).
    static constexpr int WMMA_GRUPO = 0x008, LEITURA_LDS_GRUPO = 0x100;
    const char* lds;
    int linhaA, linhaB;
    Real8 acc[FM][FN];
    Curto16 fragmentosA[2][FM], fragmentosB[2];

    /** @llmdoc Junta os dois pedaços de um operando. @param inicio endereço do primeiro @param plano distância ao segundo @return operando */
    static __device__ __forceinline__ Curto16 juntar(const char* inicio, int plano) {
        return __builtin_bit_cast(Curto16, __builtin_shufflevector(*reinterpret_cast<const Palavra4*>(inicio),
            *reinterpret_cast<const Palavra4*>(inicio + plano), 0, 1, 2, 3, 4, 5, 6, 7));
    }
    /** @llmdoc Fragmento de 16 tokens. @param estagio zero ou um @param f fila da onda @param sub subpasso K16 @return operando A */
    __device__ __forceinline__ Curto16 lerA(int estagio, int f, int sub) const {
        return juntar(lds + (estagio * C + 2 * sub) * PLANO_A + f * 256 + linhaA, PLANO_A);
    }
    /** @llmdoc Fragmento de 16 linhas de peso. @param estagio zero ou um @param t fragmento @param sub subpasso K16 @return operando B */
    __device__ __forceinline__ Curto16 lerB(int estagio, int t, int sub) const {
        return juntar(lds + INICIO_B + (estagio * C + 2 * sub) * PLANO_B + t * 256 + linhaB, PLANO_B);
    }
    /** @llmdoc Pede à LDS os operandos do primeiro par do passo. @tparam G filas da onda @param estagio zero ou um @return Nada */
    template <int G>
    __device__ __forceinline__ void abrir(int estagio) {
        #pragma unroll
        for (int f = 0; f < G; ++f) fragmentosA[0][f] = lerA(estagio, f, 0);
        fragmentosB[0] = lerB(estagio, 0, 0);
        __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2 * (G + 1), 0);
    }
    /**
     * Acumula os WMMA de um passo já aberto, com os operandos do par seguinte pedidos um par à frente.
     * @tparam G filas da onda.
     * @tparam F fragmentos de peso da onda.
     * @tparam ADIAR verdadeiro para deixar o último par, com os operandos já lidos, para `concluir`.
     * @param estagio zero ou um.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Na virada de subpasso, o segundo fragmento de A só é pedido depois do primeiro WMMA, nos registradores que
     *   ele libera. O segundo laço impõe ao escalonador as leituras do par seguinte antes dos WMMA do par corrente.
     */
    template <int G, int F, bool ADIAR>
    __device__ __forceinline__ void acumular(int estagio) {
        constexpr int PARES = SUB * F, AGORA = ADIAR ? PARES - 1 : PARES;
        #pragma unroll
        for (int par = 0; par < AGORA; ++par) {
            const int sub = par / F, t = par % F, subSeguinte = (par + 1) / F, tSeguinte = (par + 1) % F;
            const bool vira = par + 1 < PARES && tSeguinte == 0;
            if (vira) fragmentosA[subSeguinte & 1][0] = lerA(estagio, 0, subSeguinte);
            if (par + 1 < PARES) fragmentosB[(par + 1) & 1] = lerB(estagio, tSeguinte, subSeguinte);
            #pragma unroll
            for (int f = 0; f < G; ++f) {
                acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fragmentosA[sub & 1][f], fragmentosB[par & 1],
                                                                       acc[f][t]);
                if (vira && f + 1 < G) fragmentosA[subSeguinte & 1][f + 1] = lerA(estagio, f + 1, subSeguinte);
            }
        }
        #pragma unroll
        for (int par = 0; par < AGORA; ++par) {
            if (par + 1 < PARES && (par + 1) % F == 0) {
                __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 4, 0);
                #pragma unroll
                for (int f = 0; f < G; ++f) {
                    __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, 1, 0);
                    if (f + 1 < G) __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2, 0);
                }
                continue;
            }
            if (par + 1 < PARES) __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2, 0);
            __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, G, 0);
        }
    }
    /** @llmdoc Faz os WMMA do último par do passo anterior, com os operandos já em registradores. @tparam G filas da onda @tparam F fragmentos de peso da onda @return Nada */
    template <int G, int F>
    __device__ __forceinline__ void concluir() {
        #pragma unroll
        for (int f = 0; f < G; ++f)
            acc[f][F - 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fragmentosA[(SUB - 1) & 1][f],
                                                                       fragmentosB[(SUB * F - 1) & 1], acc[f][F - 1]);
        __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, G, 0);
    }
};

/**
 * Calcula um ladrilho do HC baixo: K inteiro numa CTA só, ou uma parte de K por CTA.
 * @tparam MT tokens do ladrilho, múltiplo de 32.
 * @tparam WN colunas de ondas; os fragmentos de 16 linhas de peso se repartem entre elas com diferença de no máximo um.
 * @tparam INTEIRO verdadeiro para percorrer as oito partes de K na mesma CTA, sem parciais em memória.
 * @tparam ADIAR verdadeiro para deixar o último par de WMMA de cada passo para depois da barreira.
 * @param p bancos do lançamento.
 * @return Nada.
 * @throws Não lança; o host valida a forma e reserva parciais e contadores.
 * @llmdoc Grade: a parte de K anda por fora e o ladrilho por dentro. Cada onda cobre 32 tokens. A LDS tem dois estágios de
 *   A e de B: entre duas barreiras, o passo s é lido de um estágio e o passo s+1 é gravado no outro. As ondas que gravam A
 *   são contadas do fim do bloco e as que gravam B do começo.
 *   O índice da onda fica em SGPR: os desvios por onda são escalares e não prendem registradores dos dois lados.
 *   ADIAR: os operandos do último par do passo já estão em registradores antes da barreira, e os WMMA dele rodam depois
 *   dela, enquanto chegam as primeiras leituras do passo seguinte. O SIMD não fica parado na troca de estágio. A ordem dos
 *   WMMA em cada acumulador é a mesma. Sem ADIAR, a gravação do passo seguinte vem depois dos WMMA do passo.
 *   K inteiro: na virada de cada parte, total recebe o acumulador e ele volta a zero. total começa em -0, neutro exato
 *   da soma, então total = p0+p1+...+p7 com os mesmos bits da soma em memória.
 *   Uma parte por CTA, ladrilho de 128: as partes se encadeiam num prefixo por ladrilho. O estado tem as partes gravadas
 *   (bits 0 a 7) e a parte que o prefixo parado aguarda (bits 8 a 11). Quem chega na sua vez soma direto do registrador;
 *   quem chega antes grava a sua parte e sai; quem tem o prefixo segue somando enquanto a próxima parte estiver pronta.
 *   Ladrilho de 64: a CTA que fecha relê as oito partes, um fragmento por vez.
 */
template <int MT, int WN, bool INTEIRO, bool ADIAR>
__device__ __forceinline__ void calcular_HC_baixo(const ParametrosDensos& p) {
    constexpr int KT = 32, C = KT / 8, FM = 2, S = PARTES_HC_BAIXO, JOGOS = 2;
    constexpr int WM = MT / 32, THREADS = 32 * WM * WN;
    constexpr int LINHAS_B = 16 * FRAGMENTOS_HC_BAIXO, FN_MENOR = FRAGMENTOS_HC_BAIXO / WN;
    constexpr int FN = (FRAGMENTOS_HC_BAIXO + WN - 1) / WN;
    constexpr int PARTE_K = dimensoes_modelo::HC_LARGURA / S, PASSOS_PARTE = PARTE_K / KT;
    constexpr int PASSOS = INTEIRO ? S * PASSOS_PARTE : PASSOS_PARTE;
    constexpr int PEDACOS_A = MT * C, UNIDADES_B = LINHAS_B * KT / 16;
    constexpr int BPT = (UNIDADES_B + THREADS - 1) / THREADS, CARGAS = 1 + BPT;
    constexpr int PLANO_A = MT * 16 + 32, PLANO_B = LINHAS_B * 16 + 32, INICIO_B = 2 * C * PLANO_A;
    constexpr int BYTES_LDS = 2 * C * (PLANO_A + PLANO_B);
    static_assert(PEDACOS_A <= THREADS && PEDACOS_A % 32 == 0 && UNIDADES_B % 32 == 0, "whole waves per operand");
    static_assert(PARTE_K % 128 == 0 && PASSOS_PARTE % JOGOS == 0 && FN_MENOR >= 2, "tile shape of the low HC");
    __shared__ __attribute__((aligned(16))) char lds[BYTES_LDS + 16];
    const int tid = int(threadIdx.x), onda = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int colunaLane = lane & 15, metade = lane >> 4, wm = onda % WM, wn = onda / WM;
    const int primeiroFragmento = wn * FRAGMENTOS_HC_BAIXO / WN;
    const bool larga = FN == FN_MENOR || (wn + 1) * FRAGMENTOS_HC_BAIXO / WN - primeiroFragmento == FN;
    const int bloco = int(blockIdx.x), ladrilhos = (p.m + MT - 1) / MT;
    const int ladrilho = bloco % ladrilhos, trecho = bloco / ladrilhos;
    const int m0 = (p.linhasInvertidas ? ladrilhos - 1 - ladrilho : ladrilho) * MT;
    const bool ativa = m0 + wm * 32 < p.m;
    const uint32_t passoLinhaB = uint32_t(leiaute_densas::passo_linha_int8(uint64_t(p.k)));
#if defined(__HIP_DEVICE_COMPILE__)
    // V# RDNA3: buffer linear com stride 0, formato 32_UINT, canais identidade e limite bruto em bytes.
    constexpr uint32_t CAMPOS_RECURSO = (20u << 12) | 0xfacu | (3u << 28);
    __amdgpu_buffer_rsrc_t recursoA = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(p.x), 0,
        uint32_t(p.m) * uint32_t(dimensoes_modelo::PASSO_NORMADO * sizeof(uint16_t)), CAMPOS_RECURSO);
    __amdgpu_buffer_rsrc_t recursoB = __builtin_amdgcn_make_buffer_rsrc(const_cast<int8_t*>(p.peso), 0,
        uint32_t(p.n) * passoLinhaB, CAMPOS_RECURSO);
#endif
    const bool gravaA = onda >= (THREADS - PEDACOS_A) / 32;
    const int qA = gravaA ? tid - (THREADS - PEDACOS_A) : 0;
    const uint32_t deslocamentoA = (uint32_t(menor_denso(m0 + qA / C, p.m - 1)) * uint32_t(dimensoes_modelo::PASSO_NORMADO) +
                                    uint32_t(qA % C) * 8u) * uint32_t(sizeof(uint16_t));
    const int destinoA = (qA % C) * PLANO_A + (qA / C) * 16;
    bool gravaB[BPT];
    uint32_t deslocamentosB[BPT];
    int destinosB[BPT];
    #pragma unroll
    for (int u = 0; u < BPT; ++u) {
        gravaB[u] = onda + u * (THREADS / 32) < UNIDADES_B / 32;
        const int qB = gravaB[u] ? tid + u * THREADS : 0;
        deslocamentosB[u] = uint32_t(menor_denso(qB / 2, p.n - 1)) * passoLinhaB + uint32_t(qB % 2) * 16u;
        destinosB[u] = 2 * (qB % 2) * PLANO_B + (qB / 2) * 16;
    }
    Palavra4 jogosA[JOGOS], jogosB[JOGOS][BPT];
    /**
     * Pede A e B de um passo num jogo de registradores.
     * @param jogo índice do jogo.
     * @param passo passo de K da CTA.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Toda thread pede; a que não grava relê o endereço da primeira. O pedido se antecipa JOGOS passos.
     */
    auto pedir = [&](int jogo, int passo) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t k = uint32_t((INTEIRO ? 0 : trecho * PARTE_K) + passo * KT);
        jogosA[jogo] = __builtin_bit_cast(Palavra4,
            __builtin_amdgcn_raw_buffer_load_b128(recursoA, deslocamentoA, k * uint32_t(sizeof(uint16_t)), 0));
        #pragma unroll
        for (int u = 0; u < BPT; ++u)
            jogosB[jogo][u] = __builtin_bit_cast(Palavra4,
                __builtin_amdgcn_raw_buffer_load_b128(recursoB, deslocamentosB[u], k, 0));
#endif
    };
    /**
     * Converte e grava um jogo num estágio da LDS.
     * @param jogo índice do jogo.
     * @param estagio zero ou um.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc A vai como veio; B passa de INT8 a BF16 exato.
     */
    auto gravar = [&](int jogo, int estagio) {
        char* baseB = lds + INICIO_B + estagio * C * PLANO_B;
        if (gravaA) *reinterpret_cast<Palavra4*>(lds + estagio * C * PLANO_A + destinoA) = jogosA[jogo];
        #pragma unroll
        for (int u = 0; u < BPT; ++u) {
            if (!gravaB[u]) continue;
            Palavra4 baixo, alto;
            converter_peso_denso_magico(jogosB[jogo][u], baixo, alto);
            *reinterpret_cast<Palavra4*>(baseB + destinosB[u]) = baixo;
            *reinterpret_cast<Palavra4*>(baseB + destinosB[u] + PLANO_B) = alto;
        }
    };
    OndaHCBaixo<FN, PLANO_A, PLANO_B> calculo;
    calculo.lds = lds;
    calculo.linhaA = (wm * 32 + colunaLane) * 16;
    calculo.linhaB = (primeiroFragmento * 16 + colunaLane) * 16;
    auto& acc = calculo.acc;
    Real8 total[INTEIRO ? FM : 1][INTEIRO ? FN : 1];
    #pragma unroll
    for (int f = 0; f < FM; ++f)
        #pragma unroll
        for (int t = 0; t < FN; ++t) {
            acc[f][t] = Real8{};
            if constexpr (INTEIRO) total[f][t] = Real8{-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f};
        }
    /** @llmdoc Chama a ação com a quantidade constante de fragmentos da onda, se ela tem tokens. @param acao função da constante @return Nada */
    auto porLargura = [&](auto acao) {
        if (!ativa) return;
        if (larga) acao(std::integral_constant<int, FN>{});
        else acao(std::integral_constant<int, FN_MENOR>{});
    };
    /** @llmdoc Faz o último par adiado do passo anterior. @return Nada */
    auto concluir = [&]() {
        porLargura([&](auto largura) { calculo.template concluir<FM, decltype(largura)::value>(); });
    };
    /**
     * Percorre um período entre barreiras: lê o passo do estágio dele e grava o passo seguinte no outro estágio.
     * @param passo passo de K da CTA.
     * @param paridade paridade constante do passo, que escolhe o estágio e o jogo.
     * @param pendente se o último par do passo anterior espera por `concluir`.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc A gravação emite com prioridade 2, porque é ela que libera a barreira do bloco. No fim de K o pedido
     *   repete o último passo, sem desvio: uma junção faria o compilador esperar por todas as cargas em voo.
     */
    auto periodo = [&](int passo, int paridade, bool pendente) {
        const auto publicar = [&]() {
            esperar_jogo_anterior_denso<(JOGOS - 1) * CARGAS>();
            __builtin_amdgcn_s_setprio(2);
            if (passo + 1 < PASSOS) gravar(paridade ^ 1, paridade ^ 1);
            __builtin_amdgcn_s_setprio(0);
            pedir(paridade ^ 1, menor_denso(passo + 1 + JOGOS, PASSOS - 1));
        };
        if constexpr (ADIAR) {
            porLargura([&](auto largura) {
                calculo.template abrir<FM>(paridade);
                if (pendente) calculo.template concluir<FM, decltype(largura)::value>();
            });
            publicar();
            porLargura([&](auto largura) { calculo.template acumular<FM, decltype(largura)::value, true>(paridade); });
        } else {
            porLargura([&](auto largura) {
                calculo.template abrir<FM>(paridade);
                calculo.template acumular<FM, decltype(largura)::value, false>(paridade);
            });
            publicar();
        }
    };
    /** @llmdoc Fecha uma parte de K no ladrilho inteiro: soma o acumulador ao total e o zera. @return Nada */
    auto virarParte = [&]() {
        if constexpr (INTEIRO)
            #pragma unroll
            for (int f = 0; f < FM; ++f)
                #pragma unroll
                for (int t = 0; t < FN; ++t) {
                    total[f][t] = total[f][t] + acc[f][t];
                    acc[f][t] = Real8{};
                }
    };
    #pragma unroll
    for (int j = 0; j < JOGOS; ++j) pedir(j, j);
    esperar_jogo_anterior_denso<(JOGOS - 1) * CARGAS>();
    gravar(0, 0);
    pedir(0, JOGOS);
    sincronizar_lds_denso();
    for (int passo = 0; passo < PASSOS; passo += JOGOS) {
        const bool comeca = passo % PASSOS_PARTE == 0;
        if (INTEIRO && passo > 0 && comeca) {
            if constexpr (ADIAR) concluir();
            virarParte();
        }
        #pragma unroll
        for (int j = 0; j < JOGOS; ++j) {
            periodo(passo + j, j, j > 0 || !comeca);
            sincronizar_lds_denso();
        }
    }
    if constexpr (ADIAR) concluir();
    /** @llmdoc Publica os canais da onda, fragmento a fragmento. @param somaDe função de (f, t) que devolve a soma FP32 sem escala @return Nada */
    auto publicarSomas = [&](auto somaDe) {
        #pragma unroll
        for (int t = 0; t < FN; ++t) {
            const int n = (primeiroFragmento + t) * 16 + colunaLane;
            if (n >= p.n || (t >= FN_MENOR && !larga)) break;
            const float escala = p.escala[n];
            #pragma unroll
            for (int f = 0; f < FM; ++f) {
                const Real8 soma = somaDe(f, t);
                #pragma unroll
                for (int v = 0; v < 8; ++v)
                    publicar_denso<ModoSaidaDensa::HC_BAIXO>(p, m0 + wm * 32 + f * 16 + 2 * v + metade, n, soma[v] * escala);
            }
        }
    };
    if constexpr (INTEIRO) {
        virarParte();
        publicarSomas([&](int f, int t) { return total[f][t]; });
        return;
    } else {
        uint32_t* estado = p.contadores + ladrilho;
        int* aviso = reinterpret_cast<int*>(lds + BYTES_LDS);
        /** @llmdoc Quatro FP32 de uma vaga (uma parte, ou o prefixo na vaga 0). @param vaga índice @param f tokens @param t canais @param h metade @return ponteiro alinhado */
        auto vagaDe = [&](int vaga, int f, int t, int h) {
            return reinterpret_cast<Real4*>(p.parciais + (size_t(ladrilho) * S + size_t(vaga)) * THREADS * (FM * FN * 8)) +
                   ((f * FN + t) * 2 + h) * THREADS + tid;
        };
        /** @llmdoc Lê os oito FP32 de um fragmento de uma vaga. @param vaga índice @param f tokens @param t canais @return valores */
        auto lerVaga = [&](int vaga, int f, int t) {
            return Real8(__builtin_shufflevector(*vagaDe(vaga, f, t, 0), *vagaDe(vaga, f, t, 1), 0, 1, 2, 3, 4, 5, 6, 7));
        };
        /** @llmdoc Percorre os fragmentos que a onda calcula. @param acao função de (f, t) @return Nada */
        auto cadaFragmento = [&](auto acao) {
            #pragma unroll
            for (int f = 0; f < FM; ++f)
                #pragma unroll
                for (int t = 0; t < FN_MENOR; ++t) acao(f, t);
            if (larga)
                #pragma unroll
                for (int f = 0; f < FM; ++f)
                    #pragma unroll
                    for (int t = FN_MENOR; t < FN; ++t) acao(f, t);
        };
        /** @llmdoc Grava os acumuladores numa vaga e os libera ao agente. @param vaga índice @return Nada */
        auto guardar = [&](int vaga) {
            cadaFragmento([&](int f, int t) {
                *vagaDe(vaga, f, t, 0) = acc[f][t].lo;
                *vagaDe(vaga, f, t, 1) = acc[f][t].hi;
            });
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        };
        /** @llmdoc A thread 0 decide e todas leem a decisão. @param decisao função que devolve bool @return a decisão, igual no bloco */
        auto decidir = [&](auto decisao) {
            sincronizar_lds_denso();
            if (tid == 0) *aviso = decisao();
            sincronizar_lds_denso();
            return __builtin_amdgcn_readfirstlane(*aviso) != 0;
        };
        if constexpr (MT == 64) {
            guardar(trecho);
            const bool fecha = decidir([&]() {
                const uint32_t antes = __hip_atomic_fetch_or(estado, 1u << trecho, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const bool ultima = (antes | (1u << trecho)) == (1u << S) - 1u;
                if (ultima) __hip_atomic_store(estado, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                return ultima;
            });
            if (!fecha) return;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            publicarSomas([&](int f, int t) {
                // A cerca de compilação impede juntar as leituras de dois fragmentos, que dobrariam os VGPR vivos.
                asm volatile("" ::: "memory");
                Real8 partes[S];
                #pragma unroll
                for (int parte = 0; parte < S; ++parte) partes[parte] = lerVaga(parte, f, t);
                #pragma unroll
                for (int parte = 1; parte < S; ++parte) partes[0] = partes[0] + partes[parte];
                return partes[0];
            });
        } else {
            /** @llmdoc Soma uma vaga ao acumulador, com a vaga à esquerda. @param vaga índice @return Nada */
            auto juntarVaga = [&](int vaga) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                cadaFragmento([&](int f, int t) { acc[f][t] = lerVaga(vaga, f, t) + acc[f][t]; });
            };
            bool dona = decidir([&]() {
                return int(__hip_atomic_load(estado, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >> 8) == trecho;
            });
            if (!dona) {
                guardar(trecho);
                dona = decidir([&]() {
                    return int(__hip_atomic_fetch_or(estado, 1u << trecho, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT) >> 8) == trecho;
                });
                if (!dona) return;
            }
            if (trecho > 0) juntarVaga(0);
            int proxima = trecho + 1, aguardada = trecho;
            while (proxima < S) {
                bool pronta = decidir([&]() {
                    return ((__hip_atomic_load(estado, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >> proxima) & 1u) != 0;
                });
                if (!pronta) {
                    guardar(0);
                    pronta = decidir([&]() {
                        return ((__hip_atomic_fetch_add(estado, uint32_t(proxima - aguardada) << 8, __ATOMIC_ACQ_REL,
                                                        __HIP_MEMORY_SCOPE_AGENT) >> proxima) & 1u) != 0;
                    });
                    if (!pronta) return;
                    aguardada = proxima;
                }
                juntarVaga(proxima);
                ++proxima;
            }
            if (tid == 0) __hip_atomic_store(estado, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            publicarSomas([&](int f, int t) { return acc[f][t]; });
        }
    }
}

/**
 * Calcula o HC baixo com K inteiro por CTA e a sobra de tokens repartida por parte de K.
 * @tparam JOGOS passos de K pedidos adiante, par.
 * @param p bancos do lançamento, com parciais e contadores zerados; grupoM traz as filas fixas por CTA.
 * @return Nada.
 * @throws Não lança; o host valida a forma e reserva parciais e contadores.
 * @llmdoc O bloco tem F fragmentos de 16 tokens. Cada CTA c, uma por WGP, tem Q filas fixas, com os fragmentos de c*Q a
 *   c*Q+Q-1, e percorre K inteiro com elas. A fila Q atende os E = F - 20*Q fragmentos que sobram: na parte k de K, a CTA c
 *   pega o fragmento r = (c - k*E) mod 20 da sobra, se r < E. São 8*E tarefas em rodízio, então as CTAs diferem em no máximo
 *   uma, e o peso da parte k já está na LDS para as filas fixas.
 *   Filas fixas: na virada de cada parte, total recebe o acumulador e ele volta a zero. total começa em -0, neutro exato da
 *   soma, então total = p0+p1+...+p7 com os mesmos bits da soma em memória. Sobra: cada onda grava o parcial da parte e
 *   conta a entrega num campo de quatro bits por coluna de ondas; quem chega em oitavo relê as oito partes no fim de K, soma
 *   na mesma ordem, publica e devolve o campo a zero.
 *   Cada onda cobre duas filas por dois ou três fragmentos de peso. A coluna de ondas gira com o par de filas, para as
 *   colunas largas caírem em SIMDs diferentes. Cada onda faz uma carga por passo: 17 levam B e 14 levam A. LDS em dois
 *   estágios e último par de WMMA adiado, como em calcular_HC_baixo.
 */
template <int JOGOS>
__device__ __forceinline__ void calcular_HC_baixo_repartido(const ParametrosDensos& p) {
    constexpr int KT = 32, C = KT / 8, FM = 2, S = PARTES_HC_BAIXO, WN = COLUNAS_ONDA_HC_BAIXO_INTEIRO;
    constexpr int CTAS = CTAS_HC_BAIXO_REPARTIDO, FILAS = FILAS_HC_BAIXO_REPARTIDO, ONDAS = ONDAS_HC_BAIXO_REPARTIDO;
    constexpr int LINHAS_B = 16 * FRAGMENTOS_HC_BAIXO, FN_MENOR = FRAGMENTOS_HC_BAIXO / WN, FN = FN_MENOR + 1;
    constexpr int PARTE_K = dimensoes_modelo::HC_LARGURA / S, PASSOS_PARTE = PARTE_K / KT, PASSOS = S * PASSOS_PARTE;
    constexpr int ONDAS_B = LINHAS_B * KT / 16 / 32, ONDAS_A = FILAS * 16 * C / 32;
    constexpr int PLANO_A = FILAS * 256 + 32, PLANO_B = LINHAS_B * 16 + 32, INICIO_B = 2 * C * PLANO_A;
    static_assert(ONDAS_A + ONDAS_B <= ONDAS, "one load per wave and step");
    static_assert(FRAGMENTOS_HC_BAIXO % WN == 1 && FN_MENOR >= 2, "one wide wave column");
    static_assert(PASSOS_PARTE % JOGOS == 0 && JOGOS % 2 == 0, "prefetch distance");
    __shared__ __attribute__((aligned(16))) char lds[2 * C * (PLANO_A + PLANO_B)];
    const int tid = int(threadIdx.x), onda = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int colunaLane = lane & 15, metade = lane >> 4;
    const int par = onda / WN, wn = (onda + par) % WN, primeiroFragmento = wn * FRAGMENTOS_HC_BAIXO / WN;
    const bool larga = wn == WN - 1;
    const int cta = int(blockIdx.x), fragmentos = (p.m + 15) / 16;
    const int fixos = p.grupoM, sobra = fragmentos > CTAS * fixos ? fragmentos - CTAS * fixos : 0;
    const int fixosNaOnda = fixos - 2 * par < 0 ? 0 : fixos - 2 * par > FM ? FM : fixos - 2 * par;
    const bool temSobra = sobra > 0 && fixos / 2 == par;
    /** @llmdoc Fragmento da sobra que a CTA atende numa parte de K. @param parte parte de K @return índice, válido se menor que sobra */
    const auto sobraDaParte = [&](int parte) { return (cta + parte * (CTAS - sobra)) % CTAS; };
    const uint32_t passoLinhaB = uint32_t(leiaute_densas::passo_linha_int8(uint64_t(p.k)));
    constexpr uint32_t BYTES_TOKEN = uint32_t(dimensoes_modelo::PASSO_NORMADO * sizeof(uint16_t));

    const int papel = ONDAS - 1 - onda, papelA = papel - ONDAS_B;
    const bool levaB = papel < ONDAS_B, levaA = !levaB && papelA < ONDAS_A;
    const int filaA = papelA / 2, linhaCarga = levaB ? papel * 16 + lane / 2 : (papelA % 2) * 8 + lane / C;
    const int pedaco = levaB ? lane % 2 : lane % C;
    const uint32_t deslocamento = levaB ?
        uint32_t(menor_denso(linhaCarga, p.n - 1)) * passoLinhaB + uint32_t(pedaco) * 16u :
        uint32_t(linhaCarga) * BYTES_TOKEN + uint32_t(pedaco) * 16u;
    const int destino = levaB ? INICIO_B + 2 * pedaco * PLANO_B + linhaCarga * 16 :
                                pedaco * PLANO_A + (filaA * 16 + linhaCarga) * 16;
#if defined(__HIP_DEVICE_COMPILE__)
    // V# RDNA3: buffer linear com stride 0, formato 32_UINT, canais identidade e limite bruto em bytes. A carga além do
    // limite devolve zero sem ir à memória: é o caso das linhas depois do último token e das filas sem fragmento.
    constexpr uint32_t CAMPOS_RECURSO = (20u << 12) | 0xfacu | (3u << 28);
    const uint32_t bytesBanco = levaB ? uint32_t(p.n) * passoLinhaB : uint32_t(p.m) * BYTES_TOKEN;
    void* banco = levaB ? static_cast<void*>(const_cast<int8_t*>(p.peso)) : static_cast<void*>(const_cast<uint16_t*>(p.x));
    __amdgpu_buffer_rsrc_t recurso = __builtin_amdgcn_make_buffer_rsrc(banco, 0, bytesBanco, CAMPOS_RECURSO);
#endif
    Palavra4 jogos[JOGOS];
    /**
     * Pede o pedaço da thread de um passo num jogo de registradores.
     * @param jogo índice do jogo.
     * @param passo passo de K.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc O fragmento da fila da sobra sai da parte de K do passo pedido, não da do passo em conta.
     */
    auto pedir = [&](int jogo, int passo) {
#if defined(__HIP_DEVICE_COMPILE__)
        const int daSobra = sobraDaParte(passo / PASSOS_PARTE);
        const int fragmento = filaA < fixos ? cta * fixos + filaA :
                              filaA == fixos && daSobra < sobra ? CTAS * fixos + daSobra : -1;
        const uint32_t k = uint32_t(passo * KT);
        const uint32_t origem = levaB ? k : levaA && fragmento >= 0 ?
            uint32_t(fragmento * 16) * BYTES_TOKEN + k * uint32_t(sizeof(uint16_t)) : bytesBanco;
        jogos[jogo] = __builtin_bit_cast(Palavra4, __builtin_amdgcn_raw_buffer_load_b128(recurso, deslocamento, origem, 0));
#endif
    };
    /** @llmdoc Grava um jogo num estágio da LDS; B passa de INT8 a BF16 exato. @param jogo índice do jogo @param estagio zero ou um @return Nada */
    auto gravar = [&](int jogo, int estagio) {
        if (levaB) {
            Palavra4 baixo, alto;
            converter_peso_denso_magico(jogos[jogo], baixo, alto);
            char* alvo = lds + estagio * C * PLANO_B + destino;
            *reinterpret_cast<Palavra4*>(alvo) = baixo;
            *reinterpret_cast<Palavra4*>(alvo + PLANO_B) = alto;
        } else if (levaA) {
            *reinterpret_cast<Palavra4*>(lds + estagio * C * PLANO_A + destino) = jogos[jogo];
        }
    };
    OndaHCBaixo<FN, PLANO_A, PLANO_B> calculo;
    calculo.lds = lds;
    calculo.linhaA = (par * 32 + colunaLane) * 16;
    calculo.linhaB = (primeiroFragmento * 16 + colunaLane) * 16;
    auto& acc = calculo.acc;
    Real8 total[FM][FN];
    #pragma unroll
    for (int f = 0; f < FM; ++f)
        #pragma unroll
        for (int t = 0; t < FN; ++t) {
            acc[f][t] = Real8{};
            total[f][t] = Real8{-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f};
        }
    int filasNaParte = 0;
    /** @llmdoc Chama a ação com as quantidades constantes de filas e de fragmentos de peso da onda. @param acao função das duas constantes @return Nada */
    auto porForma = [&](auto acao) {
        const auto comFilas = [&](auto filas) {
            if (larga) acao(filas, std::integral_constant<int, FN>{});
            else acao(filas, std::integral_constant<int, FN_MENOR>{});
        };
        if (filasNaParte == 2) comFilas(std::integral_constant<int, 2>{});
        else if (filasNaParte == 1) comFilas(std::integral_constant<int, 1>{});
    };
    /** @llmdoc Endereço de quatro FP32 do parcial de um fragmento da sobra. @param r fragmento da sobra @param parte parte de K @param t fragmento de peso @param h metade @return ponteiro alinhado */
    auto vagaDe = [&](int r, int parte, int t, int h) {
        return reinterpret_cast<Real4*>(p.parciais) + ((((size_t(r) * S + size_t(parte)) * WN + wn) * FN + t) * 2 + h) * 32 + lane;
    };
    uint32_t chegada = 0;
    int contada = -1, fechaPartes = 0;
    /** @llmdoc Lê a resposta da última contagem e marca a parte que esta onda deve fechar. @return Nada */
    auto lerChegada = [&]() {
        if (contada < 0) return;
        const uint32_t antes = uint32_t(__builtin_amdgcn_readfirstlane(int(chegada)));
        if (((antes >> (4 * wn)) & 15u) == uint32_t(S - 1)) fechaPartes |= 1 << contada;
        contada = -1;
    };
    /**
     * Conta a entrega do parcial de uma parte de K gravado antes.
     * @param parte parte de K entregue.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Sai uma parte depois da gravação, que já terminou: a cerca não espera. A resposta é lida na virada seguinte.
     */
    auto contarEntrega = [&](int parte) {
        if (!temSobra) return;
        lerChegada();
        const int r = sobraDaParte(parte);
        if (r >= sobra) return;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (lane == 0)
            chegada = __hip_atomic_fetch_add(p.contadores + r, 1u << (4 * wn), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        contada = parte;
    };
    /**
     * Fecha uma parte de K: faz o último par adiado, grava o parcial da sobra e soma os acumuladores ao total.
     * @param parte parte de K que acabou.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc O total da fila da sobra não é usado. Antes, conta a entrega da parte anterior.
     */
    auto fecharParte = [&](int parte) {
        if (parte > 0) contarEntrega(parte - 1);
        porForma([&](auto filas, auto largura) {
            calculo.template concluir<decltype(filas)::value, decltype(largura)::value>();
        });
        if (filasNaParte > fixosNaOnda) {
            const int r = sobraDaParte(parte);
            #pragma unroll
            for (int f = 0; f < FM; ++f)
                if (f == fixosNaOnda)
                    #pragma unroll
                    for (int t = 0; t < FN; ++t)
                        if (t < FN_MENOR || larga) {
                            *vagaDe(r, parte, t, 0) = acc[f][t].lo;
                            *vagaDe(r, parte, t, 1) = acc[f][t].hi;
                        }
        }
        #pragma unroll
        for (int f = 0; f < FM; ++f)
            #pragma unroll
            for (int t = 0; t < FN; ++t) {
                total[f][t] = total[f][t] + acc[f][t];
                acc[f][t] = Real8{};
            }
    };
    #pragma unroll
    for (int j = 0; j < JOGOS; ++j) pedir(j, j);
    esperar_jogo_anterior_denso<JOGOS - 1>();
    gravar(0, 0);
    pedir(0, JOGOS);
    sincronizar_lds_denso();
    for (int passo = 0; passo < PASSOS; passo += JOGOS) {
        const bool comeca = passo % PASSOS_PARTE == 0;
        if (comeca) {
            const int parte = passo / PASSOS_PARTE;
            if (passo > 0) fecharParte(parte - 1);
            filasNaParte = fixosNaOnda + (temSobra && sobraDaParte(parte) < sobra ? 1 : 0);
        }
        #pragma unroll
        for (int j = 0; j < JOGOS; ++j) {
            const int estagio = j & 1, seguinte = (j + 1) % JOGOS;
            porForma([&](auto filas, auto largura) {
                calculo.template abrir<decltype(filas)::value>(estagio);
                if (j > 0 || !comeca) calculo.template concluir<decltype(filas)::value, decltype(largura)::value>();
            });
            esperar_jogo_anterior_denso<JOGOS - 1>();
            __builtin_amdgcn_s_setprio(2);
            if (passo + j + 1 < PASSOS) gravar(seguinte, estagio ^ 1);
            __builtin_amdgcn_s_setprio(0);
            pedir(seguinte, menor_denso(passo + j + 1 + JOGOS, PASSOS - 1));
            porForma([&](auto filas, auto largura) {
                calculo.template acumular<decltype(filas)::value, decltype(largura)::value, true>(estagio);
            });
            sincronizar_lds_denso();
        }
    }
    fecharParte(S - 1);
    contarEntrega(S - 1);
    /**
     * Publica um fragmento de 16 tokens por todos os canais da onda.
     * @param fragmento fragmento de tokens do bloco.
     * @param somaDe função de t que devolve a soma FP32 sem escala.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc O epílogo por elemento é o de publicar_denso.
     */
    auto publicarFragmento = [&](int fragmento, auto somaDe) {
        #pragma unroll
        for (int t = 0; t < FN; ++t) {
            const int n = (primeiroFragmento + t) * 16 + colunaLane;
            if (n >= p.n || (t >= FN_MENOR && !larga)) break;
            const Real8 soma = somaDe(t);
            const float escala = p.escala[n];
            #pragma unroll
            for (int v = 0; v < 8; ++v)
                publicar_denso<ModoSaidaDensa::HC_BAIXO>(p, fragmento * 16 + 2 * v + metade, n, soma[v] * escala);
        }
    };
    #pragma unroll
    for (int f = 0; f < FM; ++f)
        if (f < fixosNaOnda) publicarFragmento(cta * fixos + 2 * par + f, [&](int t) { return total[f][t]; });
    lerChegada();
    for (; fechaPartes; fechaPartes &= fechaPartes - 1) {
        const int r = sobraDaParte(__builtin_ctz(fechaPartes));
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        publicarFragmento(CTAS * fixos + r, [&](int t) {
            Real8 partes[S];
            #pragma unroll
            for (int k = 0; k < S; ++k)
                partes[k] = __builtin_shufflevector(*vagaDe(r, k, t, 0), *vagaDe(r, k, t, 1), 0, 1, 2, 3, 4, 5, 6, 7);
            #pragma unroll
            for (int k = 1; k < S; ++k) partes[0] = partes[0] + partes[k];
            return partes[0];
        });
        if (lane == 0) __hip_atomic_fetch_sub(p.contadores + r, uint32_t(S) << (4 * wn), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

/**
 * HC baixo com K inteiro por CTA, no ladrilho de 96 tokens.
 * @tparam MT tokens do ladrilho.
 * @param p bancos do lançamento; parciais e contadores não são usados.
 * @return Nada.
 * @throws Não lança; o host valida a forma.
 * @llmdoc Grade de ceil(m / MT) CTAs de 24 ondas. Sem parciais em memória nem CTA de fecho.
 */
template <int MT>
__global__ void __launch_bounds__(MT * COLUNAS_ONDA_HC_BAIXO_INTEIRO, ONDAS_SIMD_HC_BAIXO_INTEIRO)
gemm_denso_blocos_HC_baixo_inteiro(const ParametrosDensos p) {
    calcular_HC_baixo<MT, COLUNAS_ONDA_HC_BAIXO_INTEIRO, true, true>(p);
}

/**
 * HC baixo com K inteiro por CTA e a sobra repartida.
 * @tparam JOGOS passos de K pedidos adiante.
 * @param p bancos do lançamento, com parciais e contadores zerados; grupoM traz as filas fixas por CTA.
 * @return Nada.
 * @throws Não lança; o host valida a forma e reserva parciais e contadores.
 * @llmdoc Grade de até CTAS_HC_BAIXO_REPARTIDO CTAs, uma por WGP, para até MAIOR_HC_BAIXO_REPARTIDO tokens.
 */
template <int JOGOS>
__global__ void __launch_bounds__(32 * ONDAS_HC_BAIXO_REPARTIDO, ONDAS_HC_BAIXO_REPARTIDO / 4)
gemm_denso_blocos_HC_baixo_repartido(const ParametrosDensos p) {
    calcular_HC_baixo_repartido<JOGOS>(p);
}

/**
 * HC baixo com uma parte de K por CTA, para blocos menores.
 * @tparam MT tokens do ladrilho, 64 ou 128.
 * @param p bancos do lançamento, com parciais e contadores zerados.
 * @return Nada.
 * @throws Não lança; o host valida a forma e reserva parciais e contadores.
 * @llmdoc Grade de 8 * ceil(m / MT) CTAs.
 */
template <int MT>
__global__ void __launch_bounds__(MT * COLUNAS_ONDA_HC_BAIXO_PARTES, ondas_SIMD_HC_baixo_partes(MT))
gemm_denso_blocos_HC_baixo_partes(const ParametrosDensos p) {
    calcular_HC_baixo<MT, COLUNAS_ONDA_HC_BAIXO_PARTES, false, MT == 64>(p);
}

}  // namespace megakernel::prefill_denso
