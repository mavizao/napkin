/**
 * GEMMs W8A16 de produção em blocos para o prefill Windows 395.
 *
 * Responsabilidades:
 * - reaproveitar fragmentos de pesos/ativações entre tokens e colunas via WMMA BF16;
 * - ordenar a grade densa por grupos de linhas de M quando o plano pede grupoM>1;
 * - publicar os epílogos densos, HC baixo e HC cima;
 * - fechar split-K S8 com parciais FP32 e contador inteiro, na ordem da referência,
 *   somando fragmento a fragmento no epílogo para não derramar VGPR;
 * - publicar a projeção GDN selecionada em blocos físicos de dezesseis tokens, no mesmo banco;
 * - transpor somente os espaços privados Q/K da projeção QSA, mantendo as demais parcelas lineares;
 * - reconstruir os bits do normado HC cima por pares de canais e transporte inteiro XOR1 entre vias;
 * - percorrer, quando o lançamento pede (linhasInvertidas), as linhas de ladrilho do HC baixo ou do HC cima do
 *   último token para o primeiro, sem mudar a aritmética.
 * - nas duas projeções de entrada (GDN e QSA blocadas), pedir A e B por origem uniforme em SGPR mais
 *   deslocamento de 32 bits por thread, sem soma de ponteiro de 64 bits na VALU a cada carga do laço K.
 * - no HC cima 128x128, guardar B num banco único da LDS (24 KiB por CTA em vez de 32 KiB) e pedir os
 *   fragmentos da LDS um par à frente, com teto de 144 VGPR pelo __launch_bounds__, para caberem 5 CTAs por WGP
 *   em vez de 4; para o corpo caber no teto sem derrame, pedir A e B por origem uniforme, trocar os fragmentos de
 *   A um a um na virada de subpasso, derivar os destinos da LDS de uma base por thread e recalcular os índices do
 *   epílogo depois do laço K.
 * - desquantizar os pesos INT8 das instâncias N256 e da saída K=6144 pelo número mágico F32
 *   (converter_peso_denso_magico), com os mesmos bits BF16 da conversão por v_cvt_f32_i32.
 * - na instância F32 128x256x64/S1 (segunda metade da saída GDN e o_proj QSA M2048), repetir o laço da entrada GDN
 *   N256 com o epílogo F32 linear.
 * - na instância F32_QSA_BLOCADA 128x256x64/S1 (entrada QSA M2048), repetir o laço da entrada GDN N256, com o
 *   epílogo blocado QSA de sempre.
 * - na instância HC_CIMA 128x256x64/S1 (HC cima M2048), repetir o laço da entrada GDN N256 aberto por inteiro, pedir
 *   o normado em duas metades durante os dois últimos passos de K e trocar as palavras entre vias vizinhas por DPP;
 * - calcular as sigmoides do HC cima sem as guardas de faixa nem a divisão genérica (sigmoide_exata).
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc LDS dupla em
 *   XOR, FM2, FN3/4, WMMA com A=ativação e B=peso. HC cima usa quarteto na lane e
 *   cadeia FMA da mistura.
 *   No HC cima, todas as vias copiam pares de canais BF16 dos ramos escolhidos pela
 *   paridade da via e trocam palavras inteiras por XOR1, sem LDS de usuário ou barreira adicional.
 *   Os quatro ramos originais dos oito tokens de cada fragmento são reconstruídos antes
 *   das sigmoides e gravações, com alinhamento de dois bytes e o mesmo token limitado.
 *   Nas saídas F32 sem split-K, as escalas dos FN fragmentos de canais saem no prólogo.
 *   O máximo de threads declarado é arredondado a múltiplo de 4 ondas (limite_threads_denso).
 *   O HC baixo e as saídas F32 S1 pedem as cargas globais com dois passos de
 *   antecedência, em dois jogos de registradores, e sincronizam o passo com uma barreira que ordena só a LDS.
 *   O HC cima segue com um passo de antecedência e __syncthreads, salvo a instância 128x256x64 (HC cima N256),
 *   que usa o laço da entrada GDN N256, aberto por inteiro porque o K do HC cima é fixo no modelo.
 *   No K64 com essa pré-carga, os fragmentos de LDS do par (subpasso, fragmento B) seguinte são pedidos antes dos
 *   WMMA do par corrente, em dois jogos de registradores. O HC cima 128x128 faz o mesmo no K32 e guarda B num
 *   banco único da LDS, reciclado por uma barreira só de LDS entre os WMMA e a gravação do passo seguinte, pede A e
 *   B por origem uniforme e, na virada de subpasso, troca os fragmentos de A um a um, atrás de cada WMMA.
 *   F32_GDN_BLOCADA conserva a cadeia FP e publica os produtos escalares privados por
 *   cópias de bits em [token/16][canal][paridade][token_local/2]. O leitor usa a mesma
 *   bijeção no banco original, sem ampliar alinhamento, capacidade ou participação.
 *   F32_QSA_BLOCADA transpõe os índices de oito tokens da mesma paridade e oito
 *   dimensões somente nos espaços Q/K; mantém os produtos antes das guardas lógicas,
 *   a norma/RoPE do leitor e as posições lineares de gates, V, IQ e raw.
 *   As instâncias F32_GDN_BLOCADA e F32_QSA_BLOCADA da cauda (64x128) carregam por origem uniforme (base SGPR mais
 *   deslocamento de 32 bits por thread); as instâncias N256 carregam por descritores de buffer (CARGA_BUFFER_GDN).
 *   Nas instâncias N256 a última volta do laço não tem os dois pedidos repetidos do último passo K64, a espera por
 *   eles nem a barreira final sem gravação, com desvios escalares uniformes dentro do mesmo laço (o corpo não é
 *   duplicado). Mesmos bytes na LDS, mesmos WMMA na mesma ordem por acumulador e mesmo epílogo.
 */
#pragma once
#include <type_traits>
#include <hip/hip_runtime.h>
#include "contrato_denso.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_denso {

typedef uint32_t Palavra4 __attribute__((ext_vector_type(4)));
typedef uint32_t Palavra2 __attribute__((ext_vector_type(2)));
typedef _Float16 Meio2 __attribute__((ext_vector_type(2)));
typedef short Curto16 __attribute__((ext_vector_type(16)));
typedef float Real8 __attribute__((ext_vector_type(8)));
typedef float Real4 __attribute__((ext_vector_type(4)));


/**
 * Localiza um elemento lógico na representação blocada da projeção F32 GDN.
 * @param token token local do bloco completo de projeção, já acrescido do início da faixa.
 * @param canal canal lógico de produção qkv, z, b ou a.
 * @param canais quantidade lógica de canais do banco.
 * @return Posição em elementos F32 no mesmo banco, sem padding.
 * @throws Não lança; o executor seleciona somente o bloco integral M2048/N16480.
 * @llmdoc Bijeção [token/16][canal][token%2][(token%16)/2]; os oito valores privados
 *   de cada via WMMA ocupam posições consecutivas. Produtor e consumidor usam esta mesma função.
 */
__device__ __forceinline__ size_t posicao_projecao_GDN_blocada(uint32_t token, uint32_t canal, uint32_t canais) {
    return (size_t(token / 16) * canais + canal) * 16 + (token & 1u) * 8 + ((token & 15u) / 2);
}

/** @llmdoc Canais de Q com a porta de saída intercalada por cabeça no começo da projeção QSA (dimensoes_modelo). */
inline constexpr uint32_t QSA_LINHAS_Q_PORTA = uint32_t(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA);
/** @llmdoc Canais de uma cabeça Q com a sua porta (Q e porta, uma dimensão de cabeça cada) na projeção QSA. */
inline constexpr uint32_t QSA_PASSO_CABECA_Q_PORTA = uint32_t(2 * dimensoes_modelo::ATENCAO_DIM_CABECA);
/** @llmdoc Dimensão de cabeça da atenção completa: os primeiros canais de cada passo de cabeça são o Q. */
inline constexpr uint32_t QSA_DIM_CABECA = uint32_t(dimensoes_modelo::ATENCAO_DIM_CABECA);
/** @llmdoc Primeiro canal de V na projeção QSA, fim dos segmentos K. */
inline constexpr uint32_t QSA_DESLOCAMENTO_V = uint32_t(dimensoes_modelo::ATENCAO_DESLOCAMENTO_V);
/** @llmdoc Canais da projeção QSA integral (passo de linha da saída F32 blocada). */
inline constexpr uint32_t QSA_LINHAS_ENTRADA = uint32_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA);

/**
 * Reconhece os canais privados Q/K da projeção QSA de 13952 canais.
 * @param canal canal lógico da projeção integral.
 * @return Verdadeiro somente nos 24 segmentos Q e nos dois segmentos K.
 * @throws Não lança; a forma integral é selecionada pelo executor.
 * @llmdoc Gates intercalados por cabeça, V, IQ e raw permanecem lineares.
 */
__device__ __forceinline__ bool canal_QK_projecao_QSA(uint32_t canal) {
    return canal < QSA_LINHAS_Q_PORTA ? (canal % QSA_PASSO_CABECA_Q_PORTA) < QSA_DIM_CABECA : canal < QSA_DESLOCAMENTO_V;
}

/**
 * Localiza um elemento lógico na representação privada Q/K da projeção QSA.
 * @param token token lógico local do bloco integral M2048 ou M1856.
 * @param canal canal lógico entre 0 e 13951.
 * @return Posição F32 no mesmo banco de passo 13952, sem padding.
 * @throws Não lança; produtor e leitor recebem a mesma seleção explícita.
 * @llmdoc Em cada segmento Q/K, troca u e e de token=16b+s+2u e canal=a+8c+e.
 *   A transformação é involutiva, preserva segmento/paridade e mantém os demais
 *   canais na identidade. Não amplia alinhamento, capacidade ou alias.
 */
__device__ __forceinline__ size_t posicao_projecao_QSA_blocada(uint32_t token, uint32_t canal) {
    if (!canal_QK_projecao_QSA(canal)) return size_t(token) * QSA_LINHAS_ENTRADA + canal;
    const uint32_t tokenFisico = (token & ~15u) + (token & 1u) + 2u * (canal & 7u);
    const uint32_t canalFisico = (canal & ~7u) + ((token & 15u) / 2u);
    return size_t(tokenFisico) * QSA_LINHAS_ENTRADA + canalFisico;
}

/**
 * Limita um índice de carga à última linha válida do banco.
 * @param a índice solicitado.
 * @param b índice máximo.
 * @return Menor valor.
 * @throws Não lança.
 * @llmdoc Linhas replicadas fora do ladrilho não são publicadas no epílogo.
 */
__device__ __forceinline__ int menor_denso(int a, int b) { return a < b ? a : b; }

/**
 * Localiza um pedaço de 16 bytes na LDS com permutação XOR.
 * @tparam KT colunas do passo, 32 ou 64.
 * @param linha linha local de A ou B.
 * @param pedaco pedaço de oito BF16 na linha.
 * @return Deslocamento em elementos BF16.
 * @throws Não lança.
 * @llmdoc Mapa sem folga.
 */
template <int KT>
__device__ __forceinline__ int deslocamento_denso(int linha, int pedaco) {
    constexpr int C = KT / 8;
    constexpr int LINHAS_POR_FAIXA = C >= 8 ? 1 : 8 / C;
    constexpr int DISTINTOS = C >= 8 ? 8 : C;
    return linha * KT + ((pedaco ^ ((linha / LINHAS_POR_FAIXA) % DISTINTOS)) << 3);
}

/**
 * Converte dezesseis INT8 em BF16 empacotados sem arredondamento.
 * @param peso dezesseis bytes de peso.
 * @param baixo elementos 0..7 em quatro palavras.
 * @param alto elementos 8..15 em quatro palavras.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc Inteiros INT8 cabem exatamente no BF16; a junção é por v_perm.
 */
__device__ __forceinline__ void converter_peso_denso(Palavra4 peso, Palavra4& baixo, Palavra4& alto) {
    uint32_t dados[8];
    #pragma unroll
    for (int e = 0; e < 16; e += 2) {
        const uint32_t palavra = peso[e >> 2];
        const uint32_t primeiro = __builtin_bit_cast(uint32_t, float(int32_t(palavra << (24 - 8 * (e & 3))) >> 24));
        const uint32_t segundo = __builtin_bit_cast(uint32_t, float(int32_t(palavra << (24 - 8 * ((e + 1) & 3))) >> 24));
        dados[e >> 1] = __builtin_amdgcn_perm(segundo, primeiro, 0x07060302u);
    }
    baixo = Palavra4{dados[0], dados[1], dados[2], dados[3]};
    alto = Palavra4{dados[4], dados[5], dados[6], dados[7]};
}

/**
 * Converte dezesseis INT8 em BF16 empacotados pelo número mágico F32, sem arredondamento.
 * @param peso dezesseis bytes de peso.
 * @param baixo elementos 0..7 em quatro palavras.
 * @param alto elementos 8..15 em quatro palavras.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc Mesma saída de converter_peso_denso, bit a bit. O xor 0x80808080 leva cada byte x (com sinal) a
 *   u = x + 128 sem sinal; o v_perm monta 0x4B0000uu, o F32 2^23 + u (exato); subtrair 8388736 (2^23 + 128, exato)
 *   dá o F32 exato de x, inclusive +0 para x = 0 (diferença de iguais em arredondamento ao mais próximo), que é o
 *   valor de float(int32_t(x)) da conversão original. O empacotamento toma a mesma metade alta de cada F32 com o
 *   mesmo seletor 0x07060302, na mesma ordem de elementos. Por peso: um quarto de xor, um v_perm, uma subtração
 *   (que o alocador pode parear em VOPD) e meio v_perm de empacotamento, contra extensão de sinal, conversão e
 *   meio v_perm.
 */
__device__ __forceinline__ void converter_peso_denso_magico(Palavra4 peso, Palavra4& baixo, Palavra4& alto) {
    constexpr uint32_t EXPOENTE_MAGICO = 0x4B000000u;
    constexpr float DESLOCAMENTO_MAGICO = 8388736.0f;
    uint32_t dados[8];
    #pragma unroll
    for (int e = 0; e < 16; e += 2) {
        const uint32_t deslocada = peso[e >> 2] ^ 0x80808080u;
        const uint32_t seletorPrimeiro = 0x070C0C00u | uint32_t(e & 3);
        const uint32_t seletorSegundo = 0x070C0C00u | uint32_t((e + 1) & 3);
        const float primeiroReal = __builtin_bit_cast(float,
            __builtin_amdgcn_perm(EXPOENTE_MAGICO, deslocada, seletorPrimeiro)) - DESLOCAMENTO_MAGICO;
        const float segundoReal = __builtin_bit_cast(float,
            __builtin_amdgcn_perm(EXPOENTE_MAGICO, deslocada, seletorSegundo)) - DESLOCAMENTO_MAGICO;
        dados[e >> 1] = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, segundoReal),
                                              __builtin_bit_cast(uint32_t, primeiroReal), 0x07060302u);
    }
    baixo = Palavra4{dados[0], dados[1], dados[2], dados[3]};
    alto = Palavra4{dados[4], dados[5], dados[6], dados[7]};
}

/**
 * Converte os pesos com a forma escolhida para a instância.
 * @tparam MAGICA verdadeiro para converter_peso_denso_magico, falso para converter_peso_denso.
 * @param peso dezesseis bytes de peso.
 * @param baixo elementos 0..7 em quatro palavras.
 * @param alto elementos 8..15 em quatro palavras.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc As duas formas dão os mesmos bits; a escolha é só de instruções. O kernel pede o número mágico
 *   (DESQUANT_MAGICA_GDN) nas instâncias N256, na gemm_denso_blocos<128,128,64,4,1,F32> (saída K=6144: out_proj GDN
 *   e o_proj QSA) e no HC_BAIXO, sempre com PESO_MXFP4 falso; as demais usam converter_peso_denso.
 */
template <bool MAGICA>
__device__ __forceinline__ void converter_peso_denso_escolhido(Palavra4 peso, Palavra4& baixo, Palavra4& alto) {
    if constexpr (MAGICA) converter_peso_denso_magico(peso, baixo, alto);
    else converter_peso_denso(peso, baixo, alto);
}

/**
 * Converte uma palavra de oito nibbles E2M1 em quatro palavras BF16 lineares com escala E8M0 corrigida.
 * @param palavra palavra de 32 bits com oito códigos E2M1 (elemento j no nibble j, j = 0..7).
 * @param escala escala do grupo já corrigida por 2^14: __uint_as_float((uint32_t(e8m0) + 14u) << 23).
 * @param saida quatro palavras BF16 empacotadas em ordem linear (0,1), (2,3), (4,5), (6,7).
 * @return Nada.
 * @throws Não lança.
 * @llmdoc Extrai os bytes altos FP16 (E2M1 × 2^−14) dos nibbles pares (0,2,4,6) e ímpares (1,3,5,7) por
 *   v_bfi_b32, monta os quatro pares FP16 lineares (0,1), (2,3), (4,5), (6,7) por v_perm_b32, promove cada
 *   metade a FP32 multiplicando por escala (potência exata de 2) e empacota a metade alta BF16 com seletor
 *   0x07060302. Como E2M1 tem no máximo 1 bit de mantissa normalizada e escala tem mantissa zero, os 16 bits
 *   baixos do FP32 são sempre zero e a conversão BF16 é 100% exata.
 */
__device__ __forceinline__ void converter_mxfp4_palavra_bf16(uint32_t palavra, float escala, uint32_t (&saida)[4],
                                                             uint32_t magnitude = 0x0E0E0E0Eu) {
    const uint32_t sinais = palavra & 0x88888888u;
    const uint32_t pares = ((palavra << 1) & magnitude) | ((sinais << 4) & ~magnitude);
    const uint32_t impares = ((palavra >> 3) & magnitude) | (sinais & ~magnitude);
    constexpr uint32_t SELETORES[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
    #pragma unroll
    for (int indice = 0; indice < 4; ++indice) {
        const uint32_t par = __builtin_amdgcn_perm(impares, pares, SELETORES[indice]);
        const Meio2 parMeio = __builtin_bit_cast(Meio2, par);
        const float baixo = float(parMeio[0]) * escala;
        const float alto = float(parMeio[1]) * escala;
        saida[indice] = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, alto),
                                              __builtin_bit_cast(uint32_t, baixo), 0x07060302u);
    }
}

/**
 * Converte FP32 em BF16 RNE, com NaN canônico.
 * @param valor FP32.
 * @return Bits BF16.
 * @throws Não lança.
 * @llmdoc A mesma conversão inteira das primitivas de produção.
 */
__device__ __forceinline__ uint16_t arredondar_denso(float valor) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, valor);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/**
 * Lê um fragmento WMMA de dezesseis BF16 da LDS.
 * @tparam KT colunas do passo.
 * @param base início do estágio A ou B.
 * @param linha linha local do fragmento.
 * @param subpasso subpasso de dezesseis colunas.
 * @return Operando BF16 wave32.
 * @throws Não lança.
 * @llmdoc Dois pedaços de 16 bytes respeitam a permutação XOR.
 */
template <int KT>
__device__ __forceinline__ Curto16 fragmento_denso(const uint16_t* base, int linha, int subpasso) {
    const Palavra4 primeiro = *reinterpret_cast<const Palavra4*>(base + deslocamento_denso<KT>(linha, 2 * subpasso));
    const Palavra4 segundo = *reinterpret_cast<const Palavra4*>(base + deslocamento_denso<KT>(linha, 2 * subpasso + 1));
    return __builtin_bit_cast(Curto16, __builtin_shufflevector(primeiro, segundo, 0, 1, 2, 3, 4, 5, 6, 7));
}

/**
 * Lê a palavra da via vizinha (via XOR 1) da mesma onda, por DPP.
 * @param palavra palavra de 32 bits da via.
 * @return a palavra da via `via ^ 1`.
 * @throws Não lança.
 * @llmdoc DPP row_xmask:1 (controle 0x161, todas as linhas e bancos, bound_ctrl falso), a forma de trocar_xor em
 *   f3_moe/moe_w4a16_device.h para D < 16: v_mov_b32_dpp sem LDS nem espera lgkmcnt. Com todas as vias da onda
 *   ativas, devolve o mesmo valor que __shfl_xor(palavra, 1, 32) (ds_bpermute_b32): só move bits, nenhuma conta.
 *   Usado só no epílogo do HC cima N256 com o normado antecipado, onde todas as vias passam pela troca.
 */
__device__ __forceinline__ uint32_t palavra_via_vizinha_HC_cima(uint32_t palavra) {
    return uint32_t(__builtin_amdgcn_mov_dpp(int(palavra), 0x161, 0xf, 0xf, false));
}

/**
 * Calcula 1 / (1 + exp(-valor)) com os bits de `1.0f / (1.0f + __builtin_expf(-valor))` na faixa das portas do HC.
 * @param valor argumento F32 da sigmoide.
 * @return sigmoide F32; os limites da igualdade estão em @llmdoc.
 * @throws Não lança.
 * @llmdoc A exponencial é a mesma redução do LLVM (produto por log2(e) em duas partes, resto somado antes de
 *   v_exp_f32, ldexp pelo inteiro), sem as duas guardas de faixa: abaixo da faixa a exponencial some na soma com 1 e
 *   acima dela o ldexp já dá infinito. O divisor é sempre pelo menos 1, então o recíproco dispensa v_div_scale,
 *   v_div_fmas e v_div_fixup: v_rcp_f32 mais um passo de Newton com FMA, e v_div_fixup_f32 só leva o divisor infinito a zero.
 *   Conferida em todos os F32 de módulo até 2,9e9: igual, salvo entre -88,73 e -87,3365, onde devolve zero no lugar de
 *   um subnormal menor que 1,2e-38. A contração fica desligada para o compilador não fundir as subtrações.
 */
__device__ __forceinline__ float sigmoide_exata(float valor) {
    #pragma clang fp contract(off)
    const float x = -valor;
    const float produto = x * 0x1.715476p+0f;
    const float resto = __builtin_fmaf(x, 0x1.4ae0bep-26f, __builtin_fmaf(x, 0x1.715476p+0f, -produto));
    const float inteiro = __builtin_rintf(produto);
    const float fracao = produto - inteiro;
    const float exponencial = __builtin_ldexpf(__builtin_amdgcn_exp2f(fracao + resto), int(inteiro));
    const float divisor = 1.0f + exponencial;
    const float inicial = __builtin_amdgcn_rcpf(divisor);
    return __builtin_amdgcn_div_fixupf(__builtin_fmaf(__builtin_fmaf(-divisor, inicial, 1.0f), inicial, inicial), divisor, 1.0f);
}

/**
 * Publica uma saída densa ou um canal do HC baixo.
 * @tparam MODO epílogo, exceto HC cima que fecha quarteto no kernel.
 * @param p bancos e forma.
 * @param m token.
 * @param n canal.
 * @param valor acumulador já multiplicado pela escala do canal.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc HC baixo: silu(valor/4) BF16 nas 320 primeiras linhas; demais quatro
 *   linhas publicam inject FP32. N320 não acessa o ponteiro do inject.
 */
template <ModoSaidaDensa MODO>
__device__ __forceinline__ void publicar_denso(const ParametrosDensos& p, int m, int n, float valor) {
    if (m >= p.m || n >= p.n) return;
    if constexpr (MODO == ModoSaidaDensa::F32) p.saidaF32[size_t(m) * p.passoSaidaF32 + n] = valor;
    else {
        static_assert(MODO == ModoSaidaDensa::HC_BAIXO, "HC up requires per-quartet epilogue");
        if (n < dimensoes_modelo::HC_POSTO) {
            const float entrada = valor * 0.25f;
            p.saidaBF16[size_t(m) * dimensoes_modelo::HC_POSTO + n] =
                arredondar_denso(entrada / (1.0f + __builtin_expf(-entrada)));
        } else p.saidaF32[size_t(m) * dimensoes_modelo::HC_RAMOS + n - dimensoes_modelo::HC_POSTO] = valor;
    }
}

/**
 * Máximo de threads por bloco declarado ao compilador para um bloco de `threads` threads.
 * @param threads threads lançadas por bloco (múltiplo de 32).
 * @return `threads` arredondado para cima ao múltiplo de 128 (quatro ondas, uma por SIMD do WGP).
 * @throws Não lança.
 * @llmdoc O compilador limita as ondas por SIMD pela LDS supondo as ondas do bloco espalhadas por igual nos 4 SIMDs
 *   (2 blocos de 14 ondas e 51 200 B → 7) e infla o descritor até essa ocupação (NumVGPRsForWavesPerEU 193 →
 *   200 VGPR alocados, com 162 usados). Com 200 VGPR cabem 7 ondas por SIMD, e dois blocos de 14 ondas só caberiam
 *   repartidos em 7/7/7/7; na captura 882 o HC baixo 64x336 rodou com 1 bloco por WGP (3,2–3,7 ondas por SIMD). Com
 *   o máximo declarado em 16 ondas (512) a conta do compilador dá 8 e o descritor fica em 169 (176 alocados): cabem
 *   8 ondas por SIMD, qualquer que seja a repartição 4/4/3/3 dos dois blocos. O lançamento continua com o número
 *   real de threads; o texto do kernel não muda; só blocos que não são múltiplos de 4 ondas (o HC baixo 64x336)
 *   mudam de descritor.
 */
constexpr int limite_threads_denso(int threads) { return (threads + 127) / 128 * 128; }

/**
 * Diz se a instância de gemm_denso_blocos guarda B num banco único da LDS (HC cima 128x128).
 * @param linhas tokens do ladrilho (MT).
 * @param colunas linhas de peso do ladrilho (NT).
 * @param modo epílogo da instância.
 * @return verdadeiro só no HC cima com ladrilho de 128 tokens e 128 linhas de peso (o bloco M2048 com K320).
 * @throws Não lança.
 * @llmdoc Fonte única da condição BANCO_UNICO_HC_CIMA do kernel e do teto de ocupação de ondas_minimas_denso.
 *   A instância 64x128 da cauda M1856 fica de fora, e a 128x256 do HC cima N256 também: ela tem B num banco
 *   único pelo laço da entrada GDN N256 (REUSO_ATIVACAO_GDN), não por este caminho K32.
 */
constexpr bool banco_unico_HC_cima_denso(int linhas, int colunas, ModoSaidaDensa modo) {
    return modo == ModoSaidaDensa::HC_CIMA && linhas == 128 && colunas == 128;
}

/**
 * Diz se a instância de gemm_denso_blocos é o HC cima no ladrilho 128x256x64/S1 (HC cima N256).
 * @param linhas tokens do ladrilho (MT).
 * @param colunas linhas de peso do ladrilho (NT).
 * @param passoK colunas por passo (KT).
 * @param modo epílogo da instância.
 * @return verdadeiro só no HC cima 128x256 com passo K64.
 * @throws Não lança.
 * @llmdoc Fonte única da condição HC_CIMA_N256 do kernel e do teto de ocupação de ondas_minimas_denso. FN 4 e S1
 *   são os únicos valores que o quarteto aceita (static_assert do kernel), e o lançador só instancia PROPRIO falso.
 */
constexpr bool HC_cima_N256_denso(int linhas, int colunas, int passoK, ModoSaidaDensa modo) {
    return modo == ModoSaidaDensa::HC_CIMA && linhas == 128 && colunas == 256 && passoK == 64;
}

/**
 * Diz se a instância de gemm_denso_blocos usa o ladrilho largo 128x256x64 (2 CTAs de 64 KiB LDS e 16 ondas por WGP).
 * @param linhas tokens do ladrilho (MT).
 * @param colunas linhas de peso do ladrilho (NT).
 * @param passoK colunas por passo (KT).
 * @param modo epílogo da instância.
 * @return verdadeiro nas instâncias 128x256 com passo K64 (HC_CIMA, F32, F32_GDN_BLOCADA e F32_QSA_BLOCADA).
 * @throws Não lança.
 * @llmdoc Garante o piso de 8 ondas/SIMD (<= 192 VGPR, 2 CTAs/WGP) em ondas_minimas_denso para todas as variantes N256
 *   K64 (INT8 e PESO_MXFP4), impedindo queda silenciosa para 1 CTA/WGP sob FRAGMENTOS_ANTECIPADOS.
 */
constexpr bool ladrilho_N256_K64_denso(int linhas, int colunas, int passoK, ModoSaidaDensa modo) {
    return linhas == 128 && colunas == 256 && passoK == 64 &&
           (modo == ModoSaidaDensa::HC_CIMA || modo == ModoSaidaDensa::F32 ||
            modo == ModoSaidaDensa::F32_GDN_BLOCADA || modo == ModoSaidaDensa::F32_QSA_BLOCADA);
}

/**
 * Mínimo de ondas por SIMD declarado ao compilador para uma instância de gemm_denso_blocos.
 * @param linhas tokens do ladrilho (MT).
 * @param colunas linhas de peso do ladrilho (NT).
 * @param passoK colunas por passo (KT).
 * @param modo epílogo da instância.
 * @return 10 no HC cima 128x128 com B em banco único; 8 em todas as instâncias 128x256x64; 1 nas demais.
 * @throws Não lança.
 * @llmdoc Segundo argumento do __launch_bounds__, que o HIP repassa a amdgpu_waves_per_eu (mínimo de ondas por
 *   SIMD), como ONDAS_SIMD_ROTEADOR_PREFILL em ligacao.h. No gfx1151 (wave32, 1536 VGPR por SIMD, grânulo 24) o
 *   pedido de 10 ondas limita a alocação a 1536 / 10 = 153, alinhado para baixo ao grânulo: 144 VGPR. Com 144
 *   cabem 10 ondas por SIMD e 4 × 10 / 8 = 5 CTAs de 256 threads (8 ondas) por WGP, o mesmo que a LDS de 24 KiB
 *   permite (131072 / 24576 = 5); sem o teto o banco único ficava com 147 VGPR (168 alocados, 9 ondas, 4 CTAs).
 *   Em todas as instâncias 128x256x64 (HC_CIMA, F32, F32_GDN_BLOCADA e F32_QSA_BLOCADA, tanto INT8 quanto PESO_MXFP4,
 *   16 ondas por CTA), 8 ondas por SIMD fixam o teto de 192 VGPR e preservam 2 CTAs por WGP (131072 / 65536 = 2):
 *   com FRAGMENTOS_ANTECIPADOS e A_POR_FRAGMENTO, as variantes N256 compilam em 176 VGPR (PESO_MXFP4) e 188–189 VGPR
 *   (INT8), com 0 B/lane de spill; HC_CIMA_N256, com o normado pedido durante o laço, também cabe no teto.
 */
constexpr int ondas_minimas_denso(int linhas, int colunas, int passoK, ModoSaidaDensa modo) {
    return banco_unico_HC_cima_denso(linhas, colunas, modo) ? 10 :
           ladrilho_N256_K64_denso(linhas, colunas, passoK, modo) ? 8 : 1;
}

/**
 * Barreira do bloco que ordena só a LDS.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc Cerca de liberação e de aquisição de grupo de trabalho restritas ao espaço "local" em volta do s_barrier.
 *   O __syncthreads cerca todos os espaços e, no modo WGP do gfx1151, espera vmcnt(0) antes da barreira: nenhuma
 *   carga global atravessa o passo. Aqui só as gravações e leituras da LDS são ordenadas (lgkmcnt(0)); as cargas
 *   globais em voo vão para registradores privados e não são lidas por outra thread, então podem atravessar.
 */
__device__ __forceinline__ void sincronizar_lds_denso() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/**
 * Espera as cargas globais da onda até restarem no máximo EM_VOO pendentes.
 * @tparam EM_VOO cargas que podem continuar em voo (as do passo recém-pedido), de 0 a 63.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc s_waitcnt vmcnt(EM_VOO) incondicional (lgkmcnt e expcnt no máximo, sem espera), no formato do gfx11
 *   (vmcnt nos bits 15:10, lgkmcnt nos 9:4, expcnt nos 2:0). Na pré-carga de distância 2 cada onda pede sempre
 *   EM_VOO cargas por passo, em ordem, então esta espera deixa pronto o jogo pedido no passo anterior antes dos
 *   desvios de `gravar`; sem ela o compilador vê o jogo ainda pendente no caminho que pula a gravação e espera
 *   vmcnt(0) na junção. É só desempenho: as esperas que o compilador põe por dependência de registrador continuam.
 */
template <int EM_VOO>
__device__ __forceinline__ void esperar_jogo_anterior_denso() {
    static_assert(EM_VOO >= 0 && EM_VOO <= 63, "gfx11 vmcnt has 6 bits");
    __builtin_amdgcn_s_waitcnt((EM_VOO << 10) | (0x3f << 4) | 0x7);
}

/**
 * Muda a prioridade de emissão da onda no árbitro do SIMD, no HC baixo, nas instâncias N256 e nas 64x128 com passo K32.
 * @tparam ATIVA verdadeiro nessas instâncias; nas demais o corpo é vazio.
 * @tparam PRIORIDADE 2 na gravação da LDS do passo seguinte, 0 (a de sempre) depois da barreira.
 * @return Nada.
 * @throws Não lança.
 * @llmdoc s_setprio (prioridade de usuário, 0 a 3, somada à do lançamento; empate pela idade da onda). Na 957 a
 *   conversão INT8→BF16 e o ds_store do passo s+1, que liberam a barreira do CTA, esperavam na fila de emissão atrás
 *   dos WMMA das outras ondas do SIMD (81, 51, 45… tiques por instrução, contra ~3 sem disputa). Com prioridade 2 da
 *   espera até a barreira, a gravação passa à frente dos WMMA de quem ainda está no meio do passo, em particular os
 *   do outro CTA residente. Nas instâncias N256, com duas CTAs de 16 ondas por WGP, a gravação disputa a emissão do
 *   mesmo jeito. Só escalonamento: nenhum valor, registrador, espera ou ordem de memória muda.
 */
template <bool ATIVA, int PRIORIDADE>
__device__ __forceinline__ void priorizar_gravacao_denso() {
    static_assert(PRIORIDADE >= 0 && PRIORIDADE <= 3, "s_setprio accepts 0 to 3");
    if constexpr (ATIVA) __builtin_amdgcn_s_setprio(PRIORIDADE);
}

/**
 * Calcula um ladrilho de GEMM com peso INT8 e ativação BF16.
 * @tparam MT tokens do ladrilho, múltiplo de 32.
 * @tparam NT canais do ladrilho, múltiplo de 16*FN.
 * @tparam KT colunas por passo, 32 ou 64.
 * @tparam FN fragmentos de canais por wave, três no HC baixo e quatro nas demais formas.
 * @tparam S partes de K, oito no HC baixo e uma nas demais formas.
 * @tparam MODO epílogo contratado.
 * @tparam PROPRIO usa o parcial do último bloco em registrador, sem reordenar a soma.
 * @tparam PESO_MXFP4 verdadeiro para pesos densos MXFP4 [N,K/2] + escala E8M0 [N,K/32] (padrão falso = INT8).
 * @param p bancos do lançamento.
 * @return Nada.
 * @throws Não lança; o host valida a forma e reserva scratch antes do lançamento.
 * @llmdoc Grade linear por ladrilho, com as S partes vizinhas. Em F32 com
 *   p.grupoM>1, ladrilhos vizinhos percorrem primeiro as grupoM linhas de M da mesma
 *   coluna de N (bijeção; o último grupo pode ter menos linhas): as CTAs residentes
 *   dividem a mesma fatia de peso, que deixa de ser relida da DRAM a cada linha de M.
 *   No K32, os grupos ímpares percorrem as colunas de N em ordem inversa (serpentina): a
 *   primeira coluna de um grupo é a última do anterior, cujo peso foi lido por último.
 *   Só muda qual CTA calcula cada ladrilho; a soma de cada elemento é a mesma. S8 divide as
 *   iterações de K128 nas mesmas fronteiras da primitiva U4; a soma é p0+p1+...+p7.
 *   Contadores são privados do lançamento, zerados antes no mesmo stream.
 *   O CTA que fecha soma as S partes por fragmento (f,t), logo antes do epílogo
 *   desse fragmento: cada elemento continua p0+p1+...+p7 em FP32, mas só um
 *   fragmento de parciais (S*8 FP32) fica vivo por vez, separado do próximo pelos
 *   desvios do epílogo. Somar os FM*FN fragmentos de uma vez punha S*FM*FN*8
 *   cargas FP32 num único bloco básico, o alvo de VGPR das instâncias HC baixo
 *   32x336 e 64x336 que o relatório de recursos mostrava com derrame em scratch.
 *   HC cima: para cada fragmento f, todas as 32 vias copiam os dois canais vizinhos
 *   dos ramos 2*h+(lane&1), h em 0..1. As vias XOR1 têm o mesmo token limitado,
 *   o mesmo canal par e metades distintas de cada par BF16. Uma troca inteira XOR1
 *   fornece os ramos da outra paridade; extrair a metade lane&1 recompõe exatamente
 *   bitsNormado[v][r]. As cópias usam memcpy para não ampliar o alinhamento de dois bytes.
 *   O par de canais fica no ramo original, inclusive 2558/2559. Todas as vias participam
 *   fora da guarda de publicação, inclusive nas linhas limitadas da cauda. Os oito tokens
 *   são reconstruídos antes das sigmoides e da primeira gravação de saidaBF16 desse f.
 *   NORMADO e ENTRADA_DENSA são bancos disjuntos, vivos nas fases MISTURADOR_*.
 *   A extensão dos BF16, as sigmoides, a cadeia fmaf(r0..r3) e o arredondamento mantêm
 *   seus operandos e sua ordem; o transporte não exige LDS, barreira ou etapa adicional.
 *   F32/BF16 com S1: as FN escalas de canal da lane são pedidas no prólogo, junto das
 *   cargas do primeiro passo, e ficam em registrador durante o laço de K. Como escala e
 *   saidaF32 são float*, o compilador não podia subir a escala do fragmento t+1 acima
 *   das gravações do fragmento t, o que dava uma espera de memória por fragmento no
 *   epílogo. O índice de canal, o valor (banco imutável, disjunto da saída), o produto
 *   total[v] * escala e a ordem das gravações são os mesmos, então os bits não mudam.
 *   HC baixo (S8) mantém o carregamento de escalas no epílogo; HC cima usa o transporte
 *   inteiro descrito acima, sem mudar suas operações FP ou o carregamento das escalas.
 *   HC baixo (PRECARGA_DUPLA): na 905 a espera da carga de A logo depois dos WMMA era de ~2 200
 *   tiques por passo, mesmo com a carga pedida antes deles, porque o __syncthreads do fim do passo esperava vmcnt(0)
 *   e nada podia ficar em voo por mais de um passo. Agora o passo s pede o passo s+2 num dos dois jogos (laço
 *   desenrolado em pares, para os jogos terem registradores fixos), espera vmcnt(APT+BPT) para o jogo do passo
 *   s+1 ficar pronto, grava-o na LDS e sincroniza só a LDS (sincronizar_lds_denso). No HC baixo, da espera até a
 *   barreira a onda emite com prioridade 2 (priorizar_gravacao_denso) e volta a 0 depois. Toda meia volta pede um jogo
 *   inteiro, sem desvio por usaA/usaB e repetindo o último passo perto do fim do trecho: sem isso o compilador perde
 *   a conta das cargas nas junções e volta a esperar vmcnt(0). A LDS de cada estágio recebe os mesmos bytes, os
 *   WMMA leem os mesmos operandos na mesma ordem e o split-K não muda, então os bits não mudam.
 *   F32/BF16 S1 (K32 e K64) usam a mesma PRECARGA_DUPLA: no ISA do texto anterior a barreira do laço também vinha
 *   depois de vmcnt(0). As escalas antecipadas saem entre o jogo do passo 0 e o do passo 1, com os mesmos índices.
 *   O HC cima 128x128 fica no texto anterior: com o 2º jogo ele passava de 191 para 207 VGPR e caía de 8 para 7 ondas.
 *   O HC cima 128x256x64 (HC_CIMA_N256) usa a pré-carga dupla do laço da entrada GDN N256.
 *   K64 com PRECARGA_DUPLA (saídas K64 INT8 128x128 e as instâncias N256 F32, F32_GDN_BLOCADA e F32_QSA_BLOCADA em
 *   INT8 e PESO_MXFP4, e o HC_CIMA_N256), FRAGMENTOS_ANTECIPADOS: no ISA anterior os 4 fragmentos B de
 *   cada subpasso passavam pelos mesmos 8 VGPR, cada um lido, esperado com lgkmcnt(0) e consumido por 2 WMMA antes
 *   do próximo ser pedido (lgkm 28,6% do laço na 956). Agora os operandos do par seguinte saem antes dos WMMA do par
 *   corrente (com A_POR_FRAGMENTO nas instâncias N256, inclusive PESO_MXFP4); só a primeira leitura de cada estágio,
 *   logo depois da barreira, fica sem WMMA na frente.
 *   F32_GDN_BLOCADA usa a mesma grade, escalas e pré-carga de F32. Cada grupo de quatro
 *   produtos escalares é copiado sem conversão para posições consecutivas da bijeção compartilhada.
 *   No M2048 selecionado todas as linhas desses grupos são válidas; n<nEfetivo preserva a cauda de canais (e omite
 *   [inicioAB, p.n) quando PESO_MXFP4 && p.pesoAB != nullptr, preenchidas em paralelo por sobrescrever_portas_ab_denso_w8a16).
 *   A cópia não exige alinhamento maior nem tipo vetorial no destino e não promete instrução física vetorial.
 *   F32_QSA_BLOCADA conserva o caminho F32 S1 integral: somente Q/K usam a bijeção
 *   local 8x8. Os oito produtos de cada via são avaliados antes das mesmas exclusões
 *   de M, inclusive no ladrilho incompleto M1856. Os demais canais usam o epílogo
 *   F32 linear literal. Nenhum participante FP, banco ou sincronização é acrescentado.
 *   HC baixo e HC cima leem p.linhasInvertidas: verdadeiro troca a linha de ladrilho L
 *   por linhas-1-L (bijeção sobre a grade). No HC baixo as S partes do ladrilho continuam com o mesmo
 *   índice `ladrilho` de parciais e contadores e o mesmo m0, então a soma p0+...+p7 e o CTA que fecha
 *   não mudam de regra; no HC cima cada elemento continua com um único escritor. Só a ordem temporal
 *   em que os tokens são lidos e gravados muda.
 *   ORIGEM_UNIFORME (F32_GDN_BLOCADA, F32_QSA_BLOCADA, PESO_MXFP4
 *   e HC_BAIXO): em vez de
 *   ponteiros de 64 bits por thread somados ao passo na VALU a cada carga, cada thread guarda o deslocamento
 *   em bytes de cada pedaço (linha limitada * k + pedaço) em 32 bits, e o passo entra na origem uniforme
 *   (p.x ou p.peso + kInicial + passo*KT), calculada na SALU. A forma base SGPR + deslocamento VGPR de 32 bits
 *   é a que o compilador emite como carga global com saddr, sem v_add_co por carga. Cabe em 32 bits: o
 *   planejador limita m a 32768 e as formas F32 a k 2560/6144 (A: < 32768*6144*2 B; B: < 16480*6144 B).
 *   Endereço final, linha limitada, bytes lidos, quantidade e ordem das cargas e a espera vmcnt(APT+BPT) são
 *   os mesmos, então LDS, WMMA e epílogo recebem os mesmos operandos e os bits não mudam.
 *   CARGA_BUFFER_GDN dá ao compilador dois descritores uniformes fixos por lançamento. A instrução
 *   MUBUF soma o deslocamento por via ao deslocamento uniforme em bytes do passo, deixando a
 *   dependência das cargas visível ao escalonador e à inserção de esperas do LLVM.
 *   Na etapa dupla K64, quatro subpassos K16 mantêm o mesmo acumulador
 *   entre si, na ordem k crescente, sem dividir K em parciais. Cada estágio recebe
 *   os bytes de dois K32. A próxima publicação ocorre no outro estágio; as duas
 *   barreiras do laço desenrolado passam a cobrir K128. Na etapa dupla 128x128 conserva-se o laço de
 *   subpassos simples; nas instâncias N256 (HC_CIMA, F32, F32_GDN_BLOCADA e F32_QSA_BLOCADA, INT8 e PESO_MXFP4) usa-se
 *   FRAGMENTOS_ANTECIPADOS com A_POR_FRAGMENTO sob o teto de 8 ondas/SIMD (<= 192 VGPR).
 *   Na instância N256, cada painel A alimenta quatro grupos N. A tem dois
 *   estágios; B tem um banco e só é sobrescrito após a barreira de reciclagem.
 *   ULTIMA_VOLTA_SEM_RECARGA (todas as instâncias N256): sem ela a última volta do laço pediria duas vezes o
 *   último passo (menor_denso(passo + 2|3, passos - 1)), esperaria vmcnt(APT+BPT) por uma dessas cargas
 *   repetidas, pularia a gravação e ainda passaria por uma barreira, e o epílogo esperaria vmcnt(0) pela outra.
 *   `pedeProximo` (passo + 2 < passos, escalar) guarda os dois pedidos da volta; sem eles a
 *   espera antes de gravarSegundo passa a vmcnt(0), porque o jogo do passo seguinte é o único em voo, e a espera,
 *   a gravação do estágio 0 e a barreira do fim da volta saem. O corpo do laço é o mesmo para todas as voltas
 *   (sem par final fora do laço). Como a escolha da espera fecha a junção com o segundo jogo já pronto nos dois
 *   caminhos, a inserção de esperas do LLVM não precisa de vmcnt(0) por dependência. Cada estágio recebe os
 *   mesmos bytes, os WMMA de cada acumulador seguem a mesma ordem em K e o epílogo S1 não lê a LDS, então os
 *   bits não mudam.
 *   BANCO_UNICO_HC_CIMA (HC cima 128x128, a instância do bloco M2048 com K320): no texto anterior a LDS tinha dois
 *   estágios de A e dois de B (32 KiB), e o laço pedia à LDS os 12 fragmentos dos dois subpassos de uma vez (96 VGPR
 *   de operandos, 191 VGPR no kernel): VGPR e LDS limitavam a 4 CTAs por WGP. Agora B ocupa um banco só (24 KiB por
 *   CTA, 5 CTAs por WGP pela LDS), como na N256: depois dos WMMA do passo, uma barreira só de LDS
 *   (sincronizar_lds_denso) garante que todas as ondas leram o banco antes de `gravar` publicar o B do passo
 *   seguinte, e o __syncthreads de sempre fecha o passo. Os fragmentos saem pelo escalonador de fragmentos
 *   antecipados (`calcular`), um par à frente, em dois jogos de registradores. A LDS de cada passo recebe os mesmos
 *   bytes, cada WMMA lê os mesmos operandos e cada acumulador recebe os mesmos WMMA na mesma ordem em K; o epílogo
 *   do quarteto não lê a LDS. Os bits não mudam. A instância 64x128 da cauda M1856 fica no texto anterior.
 *   Só o banco único não bastava: os fragmentos antecipados levaram o kernel a 147 VGPR (168 alocados, 9 ondas por
 *   SIMD, 4 CTAs por WGP). O __launch_bounds__ pede então 10 ondas por SIMD nessa instância (ondas_minimas_denso),
 *   o que limita a alocação a 144 VGPR e alinha o limite de VGPR ao da LDS, 5 CTAs por WGP; as demais instâncias
 *   continuam com o atributo anterior. Com o teto e o corpo anterior, o pico de 147 vivos derramava 1 VGPR (um
 *   endereço de gravação da LDS, relido da scratch a cada volta do laço K); quatro cortes de vivos, todos só desta
 *   instância, o levam abaixo do teto sem tocar o ponto flutuante:
 *   (1) cargas globais por origem uniforme, como ORIGEM_UNIFORME: base do passo em SGPR mais deslocamentosA/B de
 *   32 bits, em vez de três ponteiros de 64 bits vivos por todo o laço (mesmo endereço, carga a carga);
 *   (2) na virada de subpasso, o fragmento f+1 de A do subpasso seguinte só é pedido depois do WMMA f do par
 *   corrente, nos registradores que esse WMMA libera (o fragmento f do subpasso atual não é mais lido): o pico de
 *   operandos cai de 6 para 5 fragmentos;
 *   (3) o epílogo do quarteto relê o índice da thread por um asm volatile vazio e recalcula onda, via, wm, wn,
 *   colunaLane e metade depois do laço, em vez de os manter vivos desde o prólogo;
 *   (4) `gravar` deriva o 2º destino de A (deslocamento imediato) e o 2º de B (XOR 8) dos primeiros, e só
 *   destinosA[0] e destinosB0 ficam vivos no laço.
 *   Os mesmos bytes chegam à LDS, cada WMMA lê os mesmos operandos na mesma ordem por acumulador e o epílogo faz
 *   as mesmas contas; só mudam registradores, forma de endereço e ordem de emissão das leituras da LDS.
 *   SAIDA_F32_N256 (gemm_denso_blocos<128,256,64,4,1,F32>, para a segunda metade da saída GDN e para o o_proj QSA
 *   M2048; uma instância só serve aos dois usos):
 *   entra em ETAPA_DUPLA_GDN e, por NT 256, em REUSO_ATIVACAO_GDN, CARGA_BUFFER_GDN e
 *   ULTIMA_VOLTA_SEM_RECARGA; laço, LDS (A em dois estágios, B num banco), pré-carga e cargas são os da entrada N256.
 *   ORIGEM_UNIFORME continua só nas instâncias blocadas e a carga por buffer a substitui. O epílogo é o F32 linear das
 *   demais saídas (publicar_denso com a escala antecipada). Cada acumulador recebe os WMMA dos subpassos K16 na ordem
 *   k crescente, como na 128x128x64 F32, e cada elemento sai como total * escala: bits iguais.
 *   ENTRADA_QSA_N256 (gemm_denso_blocos<128,256,64,4,1,F32_QSA_BLOCADA>, para a entrada QSA M2048): entra em ETAPA_DUPLA_GDN e, por NT 256, em REUSO_ATIVACAO_GDN, CARGA_BUFFER_GDN,
 *   ULTIMA_VOLTA_SEM_RECARGA e DESQUANT_MAGICA_GDN; laço, LDS (A em dois estágios, B num banco), pré-carga, cargas e
 *   conversão dos pesos são os da entrada GDN N256. A carga por buffer substitui ORIGEM_UNIFORME, como na GDN. O
 *   epílogo é o blocado QSA (canal_QK_projecao_QSA e posicao_projecao_QSA_blocada nos canais Q/K, publicar_denso F32
 *   nos demais) com a escala antecipada. Cada acumulador recebe os WMMA dos subpassos K16 na ordem k crescente, como
 *   na 128x128x32, e cada elemento sai como total * escala na mesma posição: bits iguais. Na última coluna de
 *   ladrilhos (canais 13824..13951) as ondas com n0 + wn·64 ≥ p.n não calculam (ativa falso), passam pelas mesmas
 *   barreiras e o epílogo não grava canal ≥ p.n; as cargas de B dessas linhas são limitadas ao canal p.n − 1.
 *   PAR ADIADO (ENTRADA_QSA_N256): os dois últimos WMMA de cada passo saem no começo do passo seguinte, com os
 *   operandos já em registradores, enquanto chegam as primeiras leituras da LDS. A onda chega antes à barreira que
 *   libera a gravação. Cada acumulador recebe os mesmos WMMA na mesma ordem em K: bits iguais.
 *   BLOCOS_DEFASADOS (todas as N256, menos a entrada QSA, e as F32 64x128 com passo K32): cada WGP tem dois blocos
 *   nas N256 e até cinco nas 64x128. Com a mesma prioridade eles andam juntos, chegam juntos ao epílogo e deixam as
 *   SIMD paradas enquanto a saída é gravada. Parte dos blocos roda os WMMA com prioridade 1 e se adianta, e a
 *   gravação de uns corre junto com os WMMA dos outros. Só escalonamento: nenhum valor, registrador vetorial, espera ou ordem de memória muda.
 *   HC_CIMA_N256 (gemm_denso_blocos<128,256,64,4,1,HC_CIMA>, para o HC cima M2048): entra em ETAPA_DUPLA_GDN, PRECARGA_DUPLA e, por NT 256, em REUSO_ATIVACAO_GDN, CARGA_BUFFER_GDN,
 *   ULTIMA_VOLTA_SEM_RECARGA e DESQUANT_MAGICA_GDN; laço, LDS (A em dois estágios, B num banco), pré-carga, cargas e
 *   conversão dos pesos são os da entrada GDN N256, e BANCO_UNICO_HC_CIMA (o caminho K32 do 128x128) fica falso. As
 *   linhas de peso continuam na permutação do quarteto (linhaPeso, que já alimenta deslocamentosB na carga por
 *   buffer): a linha local l de B é a linha de peso n0 + 4·(16·(l/64) + l%16) + (l/16)%4, então a onda wn lê, no
 *   fragmento t, as linhas 4·d + t com d = n0/4 + 16·wn + via%16, as mesmas que a 128x128 lê para o mesmo canal d. Com
 *   K320 há 5 passos K64: as voltas 0 e 2 calculam os passos 0 a 3 (a volta 2 ainda pede o passo 4 e repete o pedido
 *   dele no segundo jogo, valor nunca gravado) e o fecho ímpar depois do laço calcula o passo 4, depois da gravação e
 *   da barreira da volta 2. Cada acumulador recebe os WMMA dos subpassos K16 na ordem k crescente, de k = 0 a 304,
 *   como nos dez passos K32 da 128x128; o epílogo do quarteto (escalas 4·d + r, normado, sigmoides, cadeia fmaf e
 *   arredondamento) é o mesmo texto sobre os mesmos acumuladores e não lê a LDS: bits iguais. As 40 colunas de
 *   ladrilhos de N10240 são inteiras, então todas as ondas estão ativas.
 *   NORMADO_ANTECIPADO (HC_CIMA_N256): o normado e as escalas do epílogo são pedidos durante o laço de K, um
 *   fragmento de 16 tokens antes de cada um dos dois últimos estágios (pedirNormado), depois das cargas de A e B desses
 *   estágios. A leitura do normado corre junto com os WMMA, e as duas metades evitam que as cargas pequenas da outra
 *   CTA do WGP esperem atrás de uma rajada de 32. O laço sai aberto por inteiro (K = HC_POSTO), e por isso a inserção de
 *   esperas do LLVM conta cada carga com exatidão, sem os s_waitcnt explícitos. A troca XOR1 sai por DPP
 *   (palavra_via_vizinha_HC_cima) e um v_perm põe o canal da via na metade alta. Carga e gravação usam descritores com
 *   limite no último token: além dele a carga devolve zero e a gravação é descartada, no lugar da guarda m < p.m. O HOST
 *   exige normado e saidaBF16 disjuntos, então antecipar as cargas não muda nenhum valor lido. As contas são as de
 *   sempre, na mesma ordem, com sigmoide_exata no lugar da divisão sobre a exponencial.
 */
template <int MT, int NT, int KT, int FN, int S, ModoSaidaDensa MODO, bool PROPRIO = false, bool PESO_MXFP4 = false>
__global__ void __launch_bounds__(limite_threads_denso(32 * (MT / 32) * (NT / (16 * FN))),
                                  ondas_minimas_denso(MT, NT, KT, MODO))
gemm_denso_blocos(const ParametrosDensos p) {
    constexpr int FM = 2, WM = MT / 32, WN = NT / (16 * FN), THREADS = 32 * WM * WN;
    constexpr int C = KT / 8, SUB = KT / 16;
    constexpr int PEDACOS_A = MT * C, UNIDADES_B = NT * KT / 16;
    constexpr int APT = (PEDACOS_A + THREADS - 1) / THREADS;
    constexpr int BPT = (UNIDADES_B + THREADS - 1) / THREADS;
    constexpr int GRUPOS_LINHA_MXFP4 = KT / 32;
    constexpr int GRUPOS_B_MXFP4 = NT * GRUPOS_LINHA_MXFP4;
    constexpr bool MEIA_FATIA_MXFP4 = PESO_MXFP4 && (GRUPOS_B_MXFP4 * 2 == THREADS);
    constexpr int UNIDADES_B_MXFP4 = MEIA_FATIA_MXFP4 ? THREADS : GRUPOS_B_MXFP4;
    constexpr int BPT_MXFP4 = PESO_MXFP4 ? (UNIDADES_B_MXFP4 / THREADS) : 1;
    constexpr int CARGAS_EM_VOO = PESO_MXFP4 ? (APT + 2 * BPT_MXFP4) : (APT + BPT);
    constexpr int N_B_INT8 = PESO_MXFP4 ? 1 : BPT;
    constexpr bool QUARTETO = MODO == ModoSaidaDensa::HC_CIMA;
    constexpr bool PROJECAO_BLOCADA = MODO == ModoSaidaDensa::F32_GDN_BLOCADA;
    constexpr bool PROJECAO_QSA_BLOCADA = MODO == ModoSaidaDensa::F32_QSA_BLOCADA;
    static_assert(!PESO_MXFP4 || (S == 1 && !QUARTETO &&
        (MODO == ModoSaidaDensa::F32 || PROJECAO_BLOCADA)),
        "PESO_MXFP4 supports only F32 and F32_GDN_BLOCADA modes with S1");
    static_assert(!PESO_MXFP4 || MEIA_FATIA_MXFP4 || (GRUPOS_B_MXFP4 % THREADS == 0),
        "PESO_MXFP4 requires exact division of K32 groups or half-slices per thread");
    // A instância F32 N256 serve à segunda metade da saída GDN e ao o_proj QSA M2048 e usa o laço da entrada N256.
    constexpr bool SAIDA_F32_N256 = MODO == ModoSaidaDensa::F32 && MT == 128 && NT == 256 && KT == 64 && FN == 4 &&
        S == 1 && !PROPRIO;
    // A instância QSA blocada N256 serve à entrada QSA M2048 e usa o laço da GDN N256.
    constexpr bool ENTRADA_QSA_N256 = PROJECAO_QSA_BLOCADA && MT == 128 && NT == 256 && KT == 64 && FN == 4 &&
        S == 1 && !PROPRIO;
    // A instância HC cima N256 serve ao HC cima M2048 e usa o laço da entrada N256.
    constexpr bool HC_CIMA_N256 = HC_cima_N256_denso(MT, NT, KT, MODO) && FN == 4 && S == 1 && !PROPRIO;
    constexpr bool ETAPA_DUPLA_GDN = (PROJECAO_BLOCADA && MT == 128 && NT == 256 &&
        KT == 64 && FN == 4 && S == 1 && !PROPRIO) || SAIDA_F32_N256 || ENTRADA_QSA_N256 || HC_CIMA_N256;
    static_assert(!(PROJECAO_BLOCADA || PROJECAO_QSA_BLOCADA) || ETAPA_DUPLA_GDN || (MT == 64 && KT == 32 && S == 1),
        "blocked projections use the 128x256x64 tile and the 64x128x32 tail");
    constexpr bool REUSO_ATIVACAO_GDN = ETAPA_DUPLA_GDN;
    constexpr bool ULTIMA_VOLTA_SEM_RECARGA = REUSO_ATIVACAO_GDN;
    // Peças finas e caudas F32: ladrilho 64x128 com passo K32, até cinco blocos por WGP.
    constexpr bool PECA_FINA_K32 = MT == 64 && KT == 32 && S == 1 && MODO != ModoSaidaDensa::HC_CIMA;
    constexpr bool GRAVACAO_PRIORITARIA = REUSO_ATIVACAO_GDN || MODO == ModoSaidaDensa::HC_BAIXO || PECA_FINA_K32;
    // Os blocos residentes de um WGP andam em prioridades diferentes, para não gravarem a saída ao mesmo tempo.
    constexpr bool BLOCOS_DEFASADOS = (REUSO_ATIVACAO_GDN && !ENTRADA_QSA_N256) || PECA_FINA_K32;
    constexpr bool BANCO_UNICO_HC_CIMA = banco_unico_HC_cima_denso(MT, NT, MODO);
    constexpr bool DESQUANT_MAGICA_GDN = !PESO_MXFP4 &&
        ((!PROPRIO && S == 1 && (REUSO_ATIVACAO_GDN ||
          (MODO == ModoSaidaDensa::F32 && MT == 128 && NT == 128 && KT == 64 && FN == 4))) ||
         MODO == ModoSaidaDensa::HC_BAIXO);
    constexpr bool B_BANCO_UNICO = REUSO_ATIVACAO_GDN || BANCO_UNICO_HC_CIMA;
    constexpr int BANCOS_B = B_BANCO_UNICO ? 1 : 2;
    constexpr int LDS_MEIOS = (2 * MT + BANCOS_B * NT) * KT;
    static_assert(!REUSO_ATIVACAO_GDN || (THREADS == 512 && PEDACOS_A == 2 * THREADS &&
        UNIDADES_B == 2 * THREADS && LDS_MEIOS * sizeof(uint16_t) == 65536),
        "N256 requires two A chunks, two B units per thread and 64 KiB of LDS");
    constexpr bool SAIDA_F32 = MODO == ModoSaidaDensa::F32 || PROJECAO_BLOCADA || PROJECAO_QSA_BLOCADA;
    static_assert(MT % 32 == 0 && NT % (16 * FN) == 0, "whole tiles of waves");
    static_assert(KT == 32 || KT == 64, "instantiated K step");
    static_assert(LDS_MEIOS * 2 <= 65536 && THREADS <= 1024, "maximum resources per block");
    static_assert(S == 1 || S == 4 || S == 8, "production split-K or Trilha B (S4)");
    static_assert(!QUARTETO || (FN == 4 && S == 1), "quartet uses four fragments and whole K");
    __shared__ __attribute__((aligned(16))) uint16_t lds[LDS_MEIOS];
    const int tid = int(threadIdx.x), onda = tid >> 5, lane = tid & 31;
    const int colunaLane = lane & 15, metade = lane >> 4;
    const int wm = onda % WM, wn = onda / WM;
    const int nEfetivo = (PESO_MXFP4 && p.pesoAB != nullptr) ? p.inicioAB : p.n;
    const int colunasGrade = (nEfetivo + NT - 1) / NT;
    const int bloco = int(blockIdx.x), ladrilho = bloco / S, trecho = bloco % S;
    int linhaGrade = ladrilho / colunasGrade, colunaGrade = ladrilho % colunasGrade;
    if constexpr (SAIDA_F32) {
        if (p.grupoM > 1) {
            const int linhasGrade = (p.m + MT - 1) / MT, porGrupo = p.grupoM * colunasGrade;
            const int grupo = ladrilho / porGrupo, primeiraLinha = grupo * p.grupoM;
            const int linhasNoGrupo = menor_denso(linhasGrade - primeiraLinha, p.grupoM);
            const int local = ladrilho - grupo * porGrupo;
            linhaGrade = primeiraLinha + local % linhasNoGrupo;
            colunaGrade = local / linhasNoGrupo;
            if constexpr (KT == 32 || ETAPA_DUPLA_GDN)
                if (grupo & 1) colunaGrade = colunasGrade - 1 - colunaGrade;
        }
    }
    if constexpr (MODO == ModoSaidaDensa::HC_BAIXO || MODO == ModoSaidaDensa::HC_CIMA) {
        if (p.linhasInvertidas) linhaGrade = (p.m + MT - 1) / MT - 1 - linhaGrade;
    }
    const int m0 = linhaGrade * MT;
    const int n0 = colunaGrade * NT;
    int kInicial = 0, passos = p.k / KT;
    if constexpr (S > 1) {
        const int iteracoes = p.k / 128;
        const int primeira = trecho * iteracoes / S, ultima = (trecho + 1) * iteracoes / S;
        kInicial = primeira * 128;
        passos = (ultima - primeira) * (128 / KT);
    }
    [[maybe_unused]] const size_t passoLinhaB = leiaute_densas::passo_linha_int8(uint64_t(p.k));
    [[maybe_unused]] const size_t passoLadrilhoB = leiaute_densas::passo_ladrilho_mxfp4(uint64_t(p.k));
    constexpr bool ORIGEM_UNIFORME = PROJECAO_BLOCADA || PROJECAO_QSA_BLOCADA || PESO_MXFP4 ||
        MODO == ModoSaidaDensa::HC_BAIXO;
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr bool CARGA_BUFFER_GDN = ETAPA_DUPLA_GDN;
    [[maybe_unused]] __amdgpu_buffer_rsrc_t recursoA, recursoB, recursoE, recursoNormado, recursoSaida;
    if constexpr (CARGA_BUFFER_GDN) {
        // V# RDNA3: buffer linear com stride 0, formato 32_UINT, seleção de canais identidade e limite bruto em bytes.
        constexpr uint32_t FORMATO_U32 = 20u << 12, CANAIS_IDENTIDADE = 0xfacu, LIMITE_BRUTO = 3u << 28;
        constexpr uint32_t CAMPOS_RECURSO = FORMATO_U32 | CANAIS_IDENTIDADE | LIMITE_BRUTO;
        recursoA = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(p.x), 0,
            uint32_t(p.m) * uint32_t(p.passoX) * uint32_t(sizeof(uint16_t)), CAMPOS_RECURSO);
        if constexpr (PESO_MXFP4) {
            recursoB = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.pesoMXFP4), 0,
                uint32_t((nEfetivo + 15) >> 4) * uint32_t(passoLadrilhoB), CAMPOS_RECURSO);
            recursoE = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.escalaE8M0), 0,
                uint32_t(nEfetivo) * uint32_t(p.k >> 5), CAMPOS_RECURSO);
        } else {
            recursoB = __builtin_amdgcn_make_buffer_rsrc(const_cast<int8_t*>(p.peso), 0,
                uint32_t(p.n) * uint32_t(passoLinhaB), CAMPOS_RECURSO);
        }
        if constexpr (HC_CIMA_N256) {
            // Os limites terminam no último token: a carga além dele devolve zero e a gravação além dele é descartada.
            recursoNormado = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(p.normado), 0,
                uint32_t(p.m) * uint32_t(dimensoes_modelo::PASSO_NORMADO * sizeof(uint16_t)), CAMPOS_RECURSO);
            recursoSaida = __builtin_amdgcn_make_buffer_rsrc(p.saidaBF16, 0,
                uint32_t(p.m) * uint32_t(p.passoSaidaBF16) * uint32_t(sizeof(uint16_t)), CAMPOS_RECURSO);
        }
    }
#else
    constexpr bool CARGA_BUFFER_GDN = false;
#endif
    // O HC baixo lê o banco normado; nas outras projeções o passo das linhas de x vem do lançamento.
    const int passoX = MODO == ModoSaidaDensa::HC_BAIXO ? dimensoes_modelo::PASSO_NORMADO : p.passoX;
    const uint16_t* fontesA[APT];
    [[maybe_unused]] const int8_t* fontesB[N_B_INT8];
    [[maybe_unused]] uint32_t deslocamentosA[APT], deslocamentosB[N_B_INT8];
    int destinosA[APT];
    [[maybe_unused]] int destinosB0[N_B_INT8], destinosB1[N_B_INT8];
    bool usaA[APT];
    [[maybe_unused]] bool usaB[N_B_INT8];
    [[maybe_unused]] const uint8_t* fontesBMX[BPT_MXFP4];
    [[maybe_unused]] const uint8_t* fontesEMX[BPT_MXFP4];
    [[maybe_unused]] uint32_t deslocamentosBMX[BPT_MXFP4], deslocamentosEMX[BPT_MXFP4];
    [[maybe_unused]] int destinosBMX[BPT_MXFP4];
    #pragma unroll
    for (int u = 0; u < APT; ++u) {
        const int q = tid + u * THREADS;
        usaA[u] = HC_CIMA_N256 || q < PEDACOS_A;
        const int indice = usaA[u] ? q : 0, linha = indice / C, pedaco = indice % C;
        fontesA[u] = p.x + size_t(menor_denso(m0 + linha, p.m - 1)) * passoX + kInicial + pedaco * 8;
        if constexpr (ORIGEM_UNIFORME || CARGA_BUFFER_GDN || BANCO_UNICO_HC_CIMA)
            deslocamentosA[u] = (uint32_t(menor_denso(m0 + linha, p.m - 1)) * uint32_t(passoX) +
                                 uint32_t(pedaco * 8)) * uint32_t(sizeof(uint16_t));
        destinosA[u] = deslocamento_denso<KT>(linha, pedaco);
    }
    if constexpr (PESO_MXFP4) {
        const size_t gruposK = size_t(p.k >> 5);
        #pragma unroll
        for (int u = 0; u < BPT_MXFP4; ++u) {
            const int q = tid + u * THREADS;
            if constexpr (MEIA_FATIA_MXFP4) {
                const int metadeGrupo = q & 1;
                const int l16Local = (q >> 1) & 15;
                const int tileLocal = q >> 5;
                const int linha = tileLocal * 16 + l16Local;
                const int linhaLimitada = menor_denso(n0 + linha, nEfetivo - 1);
                const size_t tileAbs = size_t(linhaLimitada >> 4);
                const size_t l16Abs = size_t(linhaLimitada & 15);
                const size_t baseE0 = tileAbs * gruposK * 16u + l16Abs;
                const size_t baseEIni = (tileAbs * gruposK + size_t(kInicial >> 5)) * 16u + l16Abs;
                const size_t baseB0 = tileAbs * passoLadrilhoB + l16Abs * 16u;
                fontesBMX[u] = p.pesoMXFP4 + baseB0 + size_t(kInicial >> 5) * 256u + size_t(metadeGrupo * 8);
                fontesEMX[u] = p.escalaE8M0 + baseEIni;
                if constexpr (ORIGEM_UNIFORME || CARGA_BUFFER_GDN) {
                    deslocamentosBMX[u] = uint32_t(baseB0 + size_t(metadeGrupo * 8));
                    deslocamentosEMX[u] = uint32_t(baseE0);
                }
                destinosBMX[u] = deslocamento_denso<KT>(linha, 2 * metadeGrupo);
            } else {
                const int l16Local = q & 15;
                const int grupo = (q >> 4) % GRUPOS_LINHA_MXFP4;
                const int tileLocal = q / (16 * GRUPOS_LINHA_MXFP4);
                const int linha = tileLocal * 16 + l16Local;
                const int linhaLimitada = menor_denso(n0 + linha, nEfetivo - 1);
                const size_t tileAbs = size_t(linhaLimitada >> 4);
                const size_t l16Abs = size_t(linhaLimitada & 15);
                const size_t baseE0 = (tileAbs * gruposK + size_t(grupo)) * 16u + l16Abs;
                const size_t baseEIni = (tileAbs * gruposK + size_t(kInicial >> 5) + size_t(grupo)) * 16u + l16Abs;
                const size_t baseB0 = tileAbs * passoLadrilhoB + (size_t(grupo) * 16u + l16Abs) * 16u;
                fontesBMX[u] = p.pesoMXFP4 + baseB0 + size_t(kInicial >> 5) * 256u;
                fontesEMX[u] = p.escalaE8M0 + baseEIni;
                if constexpr (ORIGEM_UNIFORME || CARGA_BUFFER_GDN) {
                    deslocamentosBMX[u] = uint32_t(baseB0);
                    deslocamentosEMX[u] = uint32_t(baseE0);
                }
                destinosBMX[u] = deslocamento_denso<KT>(linha, 4 * grupo);
            }
        }
    } else {
        #pragma unroll
        for (int u = 0; u < BPT; ++u) {
            const int q = tid + u * THREADS;
            usaB[u] = HC_CIMA_N256 || q < UNIDADES_B;
            const int indice = usaB[u] ? q : 0, linha = indice / (C / 2), par = indice % (C / 2);
            const int linhaPeso = QUARTETO ? 4 * ((linha >> 6) * 16 + (linha & 15)) + ((linha >> 4) & 3) : linha;
            fontesB[u] = p.peso + size_t(menor_denso(n0 + linhaPeso, p.n - 1)) * passoLinhaB + kInicial + par * 16;
            if constexpr (ORIGEM_UNIFORME || CARGA_BUFFER_GDN || BANCO_UNICO_HC_CIMA)
                deslocamentosB[u] = uint32_t(menor_denso(n0 + linhaPeso, p.n - 1)) * uint32_t(passoLinhaB) + uint32_t(par * 16);
            destinosB0[u] = deslocamento_denso<KT>(linha, 2 * par);
            destinosB1[u] = deslocamento_denso<KT>(linha, 2 * par + 1);
        }
    }
    using CargaBMXFP4 = std::conditional_t<MEIA_FATIA_MXFP4, Palavra2, Palavra4>;
    Palavra4 registrosA[APT];
    [[maybe_unused]] Palavra4 registrosB[N_B_INT8];
    [[maybe_unused]] CargaBMXFP4 registrosBMX[BPT_MXFP4], segundoBMX[BPT_MXFP4];
    [[maybe_unused]] uint8_t registrosEMX[BPT_MXFP4], segundoEMX[BPT_MXFP4];
    /**
     * Solicita os pedaços globais do passo seguinte em registradores.
     * @param passo índice relativo ao trecho de K.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc A requisição precede os WMMA do estágio corrente.
     *   No HC cima 128x128 (BANCO_UNICO_HC_CIMA), o endereço é a origem uniforme do passo (banco + kInicial +
     *   passo*KT, na SALU) mais deslocamentosA/B em bytes, a forma de ORIGEM_UNIFORME: é o mesmo endereço de
     *   fontesA/B[u] + passo*KT, carga a carga, com as mesmas guardas usaA/usaB e na mesma ordem. Cabe em 32 bits
     *   pelos mesmos limites do planejador (m até 32768; no HC cima k = 320 e n = 10240).
     */
    auto carregar = [&](int passo) {
        if constexpr (!PESO_MXFP4) {
            if constexpr (BANCO_UNICO_HC_CIMA) {
                const char* origemA = reinterpret_cast<const char*>(p.x + kInicial + passo * KT);
                const char* origemB = reinterpret_cast<const char*>(p.peso + kInicial + passo * KT);
                #pragma unroll
                for (int u = 0; u < APT; ++u)
                    if (usaA[u]) registrosA[u] = *reinterpret_cast<const Palavra4*>(origemA + deslocamentosA[u]);
                #pragma unroll
                for (int u = 0; u < BPT; ++u)
                    if (usaB[u]) registrosB[u] = *reinterpret_cast<const Palavra4*>(origemB + deslocamentosB[u]);
                return;
            }
            #pragma unroll
            for (int u = 0; u < APT; ++u)
                if (usaA[u]) registrosA[u] = *reinterpret_cast<const Palavra4*>(fontesA[u] + passo * KT);
            #pragma unroll
            for (int u = 0; u < BPT; ++u)
                if (usaB[u]) registrosB[u] = *reinterpret_cast<const Palavra4*>(fontesB[u] + passo * KT);
        }
    };
    /**
     * Publica os pedaços carregados no estágio livre da LDS.
     * @param estagio zero ou um.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc A vem em BF16 e B é convertido de INT8 para BF16 exato.
     *   No HC cima 128x128 (BANCO_UNICO_HC_CIMA) só destinosA[0] e destinosB0 ficam vivos no laço: o pedaço u de A
     *   cai THREADS/C linhas abaixo do pedaço 0 da mesma thread, com o mesmo pedaço e a mesma faixa XOR (THREADS/C é
     *   múltiplo de 8 linhas, o período da permutação no K32), então destinosA[u] = destinosA[0] + u*(THREADS/C)*KT,
     *   deslocamento imediato do ds_store; e destinosB1 = destinosB0 ^ 8, porque os pedaços 2*par e 2*par+1 só
     *   diferem no bit 0 do pedaço permutado. Mesmos endereços, mesmos bytes e mesma ordem das gravações. Na r2, o
     *   valor derramado era justamente um endereço destas gravações, relido da scratch a cada volta do laço K.
     */
    auto gravar = [&](int estagio) {
        uint16_t* baseA = lds + estagio * MT * KT;
        uint16_t* baseB = lds + 2 * MT * KT + (B_BANCO_UNICO ? 0 : estagio * NT * KT);
        if constexpr (PESO_MXFP4) {
            #pragma unroll
            for (int u = 0; u < APT; ++u)
                if (usaA[u]) *reinterpret_cast<Palavra4*>(baseA + destinosA[u]) = registrosA[u];
            #pragma unroll
            for (int u = 0; u < BPT_MXFP4; ++u) {
                const float esc = __uint_as_float((uint32_t(registrosEMX[u]) + 14u) << 23);
                uint32_t mascMag = 0x0E0E0E0Eu;
                asm("" : "+v"(mascMag));
                if constexpr (MEIA_FATIA_MXFP4) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        uint32_t palavras[4];
                        converter_mxfp4_palavra_bf16(registrosBMX[u][q], esc, palavras, mascMag);
                        *reinterpret_cast<Palavra4*>(baseB + (destinosBMX[u] ^ (q << 3))) =
                            Palavra4{palavras[0], palavras[1], palavras[2], palavras[3]};
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t palavras[4];
                        converter_mxfp4_palavra_bf16(registrosBMX[u][q], esc, palavras, mascMag);
                        *reinterpret_cast<Palavra4*>(baseB + (destinosBMX[u] ^ (q << 3))) =
                            Palavra4{palavras[0], palavras[1], palavras[2], palavras[3]};
                    }
                }
            }
        } else if constexpr (BANCO_UNICO_HC_CIMA) {
            static_assert(KT == 32 && THREADS % C == 0 && (THREADS / C) % 8 == 0,
                "derived destinations require the 8-row period of the K32 permutation");
            #pragma unroll
            for (int u = 0; u < APT; ++u)
                if (usaA[u])
                    *reinterpret_cast<Palavra4*>(baseA + destinosA[0] + u * (THREADS / C) * KT) = registrosA[u];
            #pragma unroll
            for (int u = 0; u < BPT; ++u) {
                if (!usaB[u]) continue;
                Palavra4 baixo, alto;
                converter_peso_denso(registrosB[u], baixo, alto);
                *reinterpret_cast<Palavra4*>(baseB + destinosB0[u]) = baixo;
                *reinterpret_cast<Palavra4*>(baseB + (destinosB0[u] ^ 8)) = alto;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < APT; ++u)
                if (usaA[u]) *reinterpret_cast<Palavra4*>(baseA + destinosA[u]) = registrosA[u];
            #pragma unroll
            for (int u = 0; u < BPT; ++u) {
                if (!usaB[u]) continue;
                Palavra4 baixo, alto;
                converter_peso_denso_escolhido<DESQUANT_MAGICA_GDN>(registrosB[u], baixo, alto);
                *reinterpret_cast<Palavra4*>(baseB + destinosB0[u]) = baixo;
                *reinterpret_cast<Palavra4*>(baseB + destinosB1[u]) = alto;
            }
        }
    };
    Real8 acc[FM][FN];
    #pragma unroll
    for (int f = 0; f < FM; ++f)
        #pragma unroll
        for (int t = 0; t < FN; ++t) acc[f][t] = Real8{};
    const bool ativa = m0 + wm * 32 < p.m && n0 + wn * 16 * FN < nEfetivo;
    constexpr bool ESCALAS_ANTECIPADAS = !PESO_MXFP4 && S == 1 && SAIDA_F32;
    [[maybe_unused]] float escalasAntecipadas[ESCALAS_ANTECIPADAS ? FN : 1];
    constexpr bool PRECARGA_DUPLA = MODO == ModoSaidaDensa::HC_BAIXO || (S == 1 && SAIDA_F32) || HC_CIMA_N256;
    static_assert(!ETAPA_DUPLA_GDN || PRECARGA_DUPLA, "the double GDN input stage only exists in the double preload loop");
    static_assert(!ORIGEM_UNIFORME || PRECARGA_DUPLA, "uniform origin only in the double preload loop");
    static_assert(!PESO_MXFP4 || PRECARGA_DUPLA, "MXFP4 weight only exists in the double preload loop");
    static_assert(!CARGA_BUFFER_GDN ||
        (PRECARGA_DUPLA && APT == 2 && BPT == KT / 32),
        "the GDN per-buffer load requires the chunks of the respective tile");
    Palavra4 segundoA[APT];
    [[maybe_unused]] Palavra4 segundoB[N_B_INT8];
    /**
     * Solicita os pedaços globais de um passo num jogo de registradores, sem desvio (pré-carga de distância 2).
     * @param jogoA registradores dos pedaços de A.
     * @param jogoB registradores das unidades de B.
     * @param passo índice relativo ao trecho de K.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Mesmas fontes de `carregar`, mas toda thread pede: a que não tem pedaço (usaA/usaB falso) lê o endereço
     *   do índice 0, já calculado, válido e da mesma linha da thread 0, e o valor nunca vai à LDS (`gravar` e
     *   `gravarSegundo` continuam guardados). Sem os desvios, as cargas ficam em linha reta e a contagem vmcnt das
     *   esperas não cai para 0 nas junções. Usado só com PRECARGA_DUPLA.
     *   Com ORIGEM_UNIFORME o endereço é origem uniforme do passo (banco + kInicial + passo*KT, SALU) mais
     *   deslocamentosA/B em bytes; é o mesmo endereço de fontesA/B[u] + passo*KT, carga a carga e na mesma ordem.
     *   Com CARGA_BUFFER_GDN a base do banco fica no descritor, deslocamentosA/B ficam no voffset e apenas
     *   kInicial + passo*KT, em bytes do operando, muda no soffset. No último passo, a última carga de uma
     *   linha começa 16 bytes antes do fim, inclusive na réplica da cauda de canais; nenhuma leitura sai do banco.
     *   São dois pedaços A e duas unidades B por K64.
     *   A política de cache e a conversão das unidades B não mudam.
     */
    auto carregarJogo = [&](Palavra4 (&jogoA)[APT], Palavra4 (&jogoB)[N_B_INT8], int passo) {
        if constexpr (!PESO_MXFP4) {
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (CARGA_BUFFER_GDN) {
                const uint32_t passoB = uint32_t(kInicial + passo * KT);
                const uint32_t passoA = passoB * uint32_t(sizeof(uint16_t));
                #pragma unroll
                for (int u = 0; u < APT; ++u)
                    jogoA[u] = __builtin_bit_cast(Palavra4, __builtin_amdgcn_raw_buffer_load_b128(
                        recursoA, deslocamentosA[u], passoA, 0));
                #pragma unroll
                for (int u = 0; u < BPT; ++u)
                    jogoB[u] = __builtin_bit_cast(Palavra4, __builtin_amdgcn_raw_buffer_load_b128(
                        recursoB, deslocamentosB[u], passoB, 0));
                return;
            }
#endif
            if constexpr (ORIGEM_UNIFORME) {
                const char* origemA = reinterpret_cast<const char*>(p.x + kInicial + passo * KT);
                const char* origemB = reinterpret_cast<const char*>(p.peso + kInicial + passo * KT);
                #pragma unroll
                for (int u = 0; u < APT; ++u) jogoA[u] = *reinterpret_cast<const Palavra4*>(origemA + deslocamentosA[u]);
                #pragma unroll
                for (int u = 0; u < BPT; ++u) jogoB[u] = *reinterpret_cast<const Palavra4*>(origemB + deslocamentosB[u]);
                return;
            }
            #pragma unroll
            for (int u = 0; u < APT; ++u) jogoA[u] = *reinterpret_cast<const Palavra4*>(fontesA[u] + passo * KT);
            #pragma unroll
            for (int u = 0; u < BPT; ++u) jogoB[u] = *reinterpret_cast<const Palavra4*>(fontesB[u] + passo * KT);
        }
    };
    /**
     * Solicita os pedaços globais de A e grupos/meias-fatias MXFP4 + escalas E8M0 de um passo (distância 2).
     * @param jogoA registradores dos pedaços de A.
     * @param jogoBMX registradores dos pesos MXFP4 (16 B ou 8 B na meia-fatia).
     * @param jogoEMX registradores das escalas E8M0 (1 B por unidade).
     * @param passo índice relativo ao trecho de K.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Emite exatamente APT + 2 * BPT_MXFP4 cargas VMEM em linha reta (sem desvios), preservando
     *   a contagem vmcnt(CARGAS_EM_VOO) nas esperas do laço de pré-carga dupla.
     */
    auto carregarJogoMXFP4 = [&](Palavra4 (&jogoA)[APT], CargaBMXFP4 (&jogoBMX)[BPT_MXFP4],
                                 uint8_t (&jogoEMX)[BPT_MXFP4], int passo) {
        if constexpr (PESO_MXFP4) {
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (CARGA_BUFFER_GDN) {
                const uint32_t kPasso = uint32_t(kInicial + passo * KT);
                const uint32_t passoA = kPasso * uint32_t(sizeof(uint16_t));
                const uint32_t passoB = kPasso * 8u;
                const uint32_t passoE = kPasso >> 1;
                #pragma unroll
                for (int u = 0; u < APT; ++u)
                    jogoA[u] = __builtin_bit_cast(Palavra4, __builtin_amdgcn_raw_buffer_load_b128(
                        recursoA, deslocamentosA[u], passoA, 0));
                #pragma unroll
                for (int u = 0; u < BPT_MXFP4; ++u) {
                    if constexpr (MEIA_FATIA_MXFP4)
                        jogoBMX[u] = __builtin_bit_cast(Palavra2, __builtin_amdgcn_raw_buffer_load_b64(
                            recursoB, deslocamentosBMX[u], passoB, 0));
                    else
                        jogoBMX[u] = __builtin_bit_cast(Palavra4, __builtin_amdgcn_raw_buffer_load_b128(
                            recursoB, deslocamentosBMX[u], passoB, 0));
                    jogoEMX[u] = __builtin_amdgcn_raw_buffer_load_b8(recursoE, deslocamentosEMX[u], passoE, 0);
                }
                return;
            }
#endif
            if constexpr (ORIGEM_UNIFORME) {
                const char* origemA = reinterpret_cast<const char*>(p.x + kInicial + passo * KT);
                const uint8_t* origemB = p.pesoMXFP4 + size_t(kInicial + passo * KT) * 8u;
                const uint8_t* origemE = p.escalaE8M0 + size_t(kInicial + passo * KT) / 2u;
                #pragma unroll
                for (int u = 0; u < APT; ++u) jogoA[u] = *reinterpret_cast<const Palavra4*>(origemA + deslocamentosA[u]);
                #pragma unroll
                for (int u = 0; u < BPT_MXFP4; ++u) {
                    jogoBMX[u] = *reinterpret_cast<const CargaBMXFP4*>(origemB + deslocamentosBMX[u]);
                    jogoEMX[u] = origemE[deslocamentosEMX[u]];
                }
                return;
            }
            #pragma unroll
            for (int u = 0; u < APT; ++u) jogoA[u] = *reinterpret_cast<const Palavra4*>(fontesA[u] + passo * KT);
            #pragma unroll
            for (int u = 0; u < BPT_MXFP4; ++u) {
                jogoBMX[u] = *reinterpret_cast<const CargaBMXFP4*>(fontesBMX[u] + size_t(passo) * size_t(KT) * 8u);
                jogoEMX[u] = *(fontesEMX[u] + size_t(passo) * size_t(KT >> 1));
            }
        }
    };
    /**
     * Publica o segundo jogo de registradores no estágio livre da LDS (pré-carga de distância 2).
     * @param estagio zero ou um.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Mesmos destinos, conversão e guardas de `gravar`; só a origem muda. Usado só com PRECARGA_DUPLA.
     */
    auto gravarSegundo = [&](int estagio) {
        uint16_t* baseA = lds + estagio * MT * KT;
        uint16_t* baseB = lds + 2 * MT * KT + (B_BANCO_UNICO ? 0 : estagio * NT * KT);
        if constexpr (PESO_MXFP4) {
            #pragma unroll
            for (int u = 0; u < APT; ++u)
                if (usaA[u]) *reinterpret_cast<Palavra4*>(baseA + destinosA[u]) = segundoA[u];
            #pragma unroll
            for (int u = 0; u < BPT_MXFP4; ++u) {
                const float esc = __uint_as_float((uint32_t(segundoEMX[u]) + 14u) << 23);
                uint32_t mascMag = 0x0E0E0E0Eu;
                asm("" : "+v"(mascMag));
                if constexpr (MEIA_FATIA_MXFP4) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        uint32_t palavras[4];
                        converter_mxfp4_palavra_bf16(segundoBMX[u][q], esc, palavras, mascMag);
                        *reinterpret_cast<Palavra4*>(baseB + (destinosBMX[u] ^ (q << 3))) =
                            Palavra4{palavras[0], palavras[1], palavras[2], palavras[3]};
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t palavras[4];
                        converter_mxfp4_palavra_bf16(segundoBMX[u][q], esc, palavras, mascMag);
                        *reinterpret_cast<Palavra4*>(baseB + (destinosBMX[u] ^ (q << 3))) =
                            Palavra4{palavras[0], palavras[1], palavras[2], palavras[3]};
                    }
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < APT; ++u)
                if (usaA[u]) *reinterpret_cast<Palavra4*>(baseA + destinosA[u]) = segundoA[u];
            #pragma unroll
            for (int u = 0; u < BPT; ++u) {
                if (!usaB[u]) continue;
                Palavra4 baixo, alto;
                converter_peso_denso_escolhido<DESQUANT_MAGICA_GDN>(segundoB[u], baixo, alto);
                *reinterpret_cast<Palavra4*>(baseB + destinosB0[u]) = baixo;
                *reinterpret_cast<Palavra4*>(baseB + destinosB1[u]) = alto;
            }
        }
    };
    constexpr bool FRAGMENTOS_ANTECIPADOS = (PRECARGA_DUPLA && KT == 64 && !ETAPA_DUPLA_GDN && !PESO_MXFP4) ||
        REUSO_ATIVACAO_GDN || BANCO_UNICO_HC_CIMA || MODO == ModoSaidaDensa::HC_BAIXO;
    /**
     * Acumula os WMMA de um estágio da LDS.
     * @param estagio zero ou um.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc SUB subpassos de 16 colunas; em cada um, FM fragmentos de A e FN de B, na ordem de sempre.
     *   A entrada QSA N256 não passa por aqui: tem bloco próprio, com `calcularAdiando`.
     *   Com FRAGMENTOS_ANTECIPADOS (K64 128x128 INT8 com PRECARGA_DUPLA sem etapa dupla, as demais instâncias N256
     *   REUSO_ATIVACAO_GDN em INT8 e PESO_MXFP4, o HC cima 128x128 em K32 com B em banco único
     *   ou o HC_BAIXO), os SUB*FN pares (subpasso, fragmento B) viram uma
     *   sequência em que os operandos do par seguinte são pedidos à LDS antes dos FM WMMA do par corrente: dois jogos
     *   de A (alternam por subpasso) e dois de B (alternam por par). Os endereços, os operandos de cada WMMA e a
     *   ordem dos WMMA em cada acumulador são os mesmos do texto anterior, então os bits não mudam.
     *   A_POR_FRAGMENTO (o HC cima 128x128, as instâncias N256 REUSO_ATIVACAO_GDN
     *   exceto HC_CIMA_N256 e o HC_BAIXO): no par que vira o subpasso, só o
     *   fragmento 0 de A do subpasso seguinte (com o B do par seguinte) sai antes do 1º WMMA; o fragmento f+1 sai
     *   logo depois do WMMA f, que é a última leitura do fragmento f do subpasso atual, e pode ocupar os
     *   registradores dele. No ISA da r1 do HC cima a virada tinha seis fragmentos vivos (A atual, B atual, A
     *   seguinte, B seguinte: 48 VGPR) e era o pico do kernel; agora são cinco (40 VGPR), mantendo todas as N256 em
     *   <= 189 VGPR (INT8) e 176 VGPR (PESO_MXFP4). Mesmos endereços e operandos; só a ordem de emissão das leituras muda.
     */
    auto calcular = [&](int estagio) {
        if (ativa) {
            const uint16_t* baseA = lds + estagio * MT * KT;
            const uint16_t* baseB = lds + 2 * MT * KT + (B_BANCO_UNICO ? 0 : estagio * NT * KT);
            if constexpr (FRAGMENTOS_ANTECIPADOS) {
                constexpr int PARES = SUB * FN;
                constexpr bool A_POR_FRAGMENTO = BANCO_UNICO_HC_CIMA || REUSO_ATIVACAO_GDN ||
                    MODO == ModoSaidaDensa::HC_BAIXO;
                // Máscaras de classe de instrução do __builtin_amdgcn_sched_group_barrier (contrato do LLVM AMDGPU).
                constexpr int WMMA_GRUPO = 0x008, LEITURA_LDS_GRUPO = 0x100;
                Curto16 jogosA[2][FM], jogosB[2];
                #pragma unroll
                for (int f = 0; f < FM; ++f)
                    jogosA[0][f] = fragmento_denso<KT>(baseA, wm * 32 + f * 16 + colunaLane, 0);
                jogosB[0] = fragmento_denso<KT>(baseB, wn * 16 * FN + colunaLane, 0);
                #pragma unroll
                for (int par = 0; par < PARES; ++par) {
                    const int sub = par / FN, t = par % FN;
                    const int subSeguinte = (par + 1) / FN, tSeguinte = (par + 1) % FN;
                    const bool viraSubpasso = par + 1 < PARES && tSeguinte == 0;
                    if (par + 1 < PARES) {
                        if (tSeguinte == 0) {
                            #pragma unroll
                            for (int f = 0; f < (A_POR_FRAGMENTO ? 1 : FM); ++f)
                                jogosA[subSeguinte & 1][f] =
                                    fragmento_denso<KT>(baseA, wm * 32 + f * 16 + colunaLane, subSeguinte);
                        }
                        jogosB[(par + 1) & 1] =
                            fragmento_denso<KT>(baseB, wn * 16 * FN + tSeguinte * 16 + colunaLane, subSeguinte);
                    }
                    #pragma unroll
                    for (int f = 0; f < FM; ++f) {
                        acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(jogosA[sub & 1][f], jogosB[par & 1],
                            acc[f][t]);
                        if constexpr (A_POR_FRAGMENTO) {
                            if (viraSubpasso && f + 1 < FM)
                                jogosA[subSeguinte & 1][f + 1] =
                                    fragmento_denso<KT>(baseA, wm * 32 + (f + 1) * 16 + colunaLane, subSeguinte);
                        }
                    }
                }
                // Ordem imposta ao escalonador (sem ela o compilador volta a passar os 4 B pelos mesmos 8 VGPR): as
                // 2*(FM+1) leituras do 1º par e, para cada par, as leituras do par seguinte antes dos seus FM WMMA.
                // Com A_POR_FRAGMENTO, na virada de subpasso: 4 leituras (A 0 e B do par seguinte) e, a cada WMMA, as
                // 2 leituras do próximo fragmento de A logo atrás dele.
                __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2 * (FM + 1), 0);
                #pragma unroll
                for (int par = 0; par < PARES; ++par) {
                    if (par + 1 < PARES && (par + 1) % FN == 0) {
                        if constexpr (A_POR_FRAGMENTO) {
                            __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 4, 0);
                            #pragma unroll
                            for (int f = 0; f < FM; ++f) {
                                __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, 1, 0);
                                if (f + 1 < FM) __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2, 0);
                            }
                            continue;
                        }
                        __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2 * (FM + 1), 0);
                    } else if (par + 1 < PARES)
                        __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2, 0);
                    __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, FM, 0);
                }
                return;
            }
            #pragma unroll
            for (int sub = 0; sub < SUB; ++sub) {
                Curto16 operandosA[FM];
                #pragma unroll
                for (int f = 0; f < FM; ++f)
                    operandosA[f] = fragmento_denso<KT>(baseA, wm * 32 + f * 16 + colunaLane, sub);
                #pragma unroll
                for (int t = 0; t < FN; ++t) {
                    const Curto16 operandoB = fragmento_denso<KT>(baseB, wn * 16 * FN + t * 16 + colunaLane, sub);
                    #pragma unroll
                    for (int f = 0; f < FM; ++f)
                        acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(operandosA[f], operandoB, acc[f][t]);
                }
                if constexpr (PESO_MXFP4) __builtin_amdgcn_sched_barrier(0);
            }
        }
    };
    // Cada fila de 20 blocos seguidos ocupa uma vaga em cada um dos 20 WGPs. O valor só escolhe a prioridade.
    [[maybe_unused]] const bool adiantado = (blockIdx.x / uint32_t(VAGAS_N256_DENSO / 2)) & 1;
    /**
     * Devolve a onda à prioridade do bloco dela depois de uma gravação na LDS.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Prioridade 0; com BLOCOS_DEFASADOS, 1 nos blocos adiantados. A gravação na LDS e o epílogo usam 2, então
     *   nenhuma das duas metades atrasa a barreira da outra.
     */
    auto retomarPrioridade = [&]() {
        priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 0>();
        if constexpr (BLOCOS_DEFASADOS)
            if (adiantado) __builtin_amdgcn_s_setprio(1);
    };
    if constexpr (BLOCOS_DEFASADOS) retomarPrioridade();
    // Cargas do epílogo do HC cima N256: 32 palavras de normado e um vetor com as quatro escalas.
    [[maybe_unused]] uint32_t palavrasNormado[HC_CIMA_N256 ? FM : 1][8][2];
    [[maybe_unused]] Real4 escalasQuarteto;
    /**
     * Pede em registradores uma metade do normado do epílogo do HC cima N256 e, na primeira, também as escalas.
     * @param f fragmento de 16 tokens, zero ou um.
     * @return Nada.
     * @throws Não lança.
     * @llmdoc Cada via lê dois canais vizinhos dos ramos da sua paridade, para os 16 tokens dela. O deslocamento por via é
     *   um só; token e par de ramos entram pelo deslocamento uniforme do descritor.
     */
    auto pedirNormado = [&](int f) {
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (HC_CIMA_N256) {
            const int d = (n0 >> 2) + wn * 16 + colunaLane;
            if (f == 0) escalasQuarteto = *reinterpret_cast<const Real4*>(p.escala + 4 * d);
            const uint32_t porVia = (uint32_t(m0 + wm * 32 + metade) * uint32_t(dimensoes_modelo::PASSO_NORMADO) +
                uint32_t((lane & 1) * dimensoes_modelo::OCULTO + (d & ~1))) * uint32_t(sizeof(uint16_t));
            #pragma unroll
            for (int v = 0; v < 8; ++v)
                #pragma unroll
                for (int g = 0; g < 2; ++g)
                    palavrasNormado[f][v][g] = __builtin_amdgcn_raw_buffer_load_b32(recursoNormado, porVia,
                        uint32_t((f * 16 + 2 * v) * dimensoes_modelo::PASSO_NORMADO + 2 * g * dimensoes_modelo::OCULTO) *
                            uint32_t(sizeof(uint16_t)), 0);
        }
#endif
    };
    if constexpr (HC_CIMA_N256) {
        // Bloco próprio, com a contagem de passos do modelo: aberto por inteiro, dá ao LLVM a conta exata de cada carga.
        constexpr int PASSOS = int(dimensoes_modelo::HC_POSTO) / KT;
        static_assert(PASSOS >= 2, "HC up N256 needs at least one pair of K steps");
        carregarJogo(registrosA, registrosB, 0);
        carregarJogo(segundoA, segundoB, 1);
        gravar(0);
        sincronizar_lds_denso();
        #pragma unroll
        for (int passo = 0; passo + 1 < PASSOS; passo += 2) {
            const bool haSeguinte = passo + 2 < PASSOS, ultimaVolta = passo + 3 >= PASSOS;
            if (haSeguinte) carregarJogo(registrosA, registrosB, passo + 2);
            if (ultimaVolta) pedirNormado(0);
            calcular(0);
            sincronizar_lds_denso();
            priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 2>();
            gravarSegundo(1);
            sincronizar_lds_denso();
            retomarPrioridade();
            if (passo + 3 < PASSOS) carregarJogo(segundoA, segundoB, passo + 3);
            if (ultimaVolta) pedirNormado(1);
            calcular(1);
            if (haSeguinte) {
                sincronizar_lds_denso();
                priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 2>();
                gravar(0);
                sincronizar_lds_denso();
                retomarPrioridade();
            }
        }
        if constexpr (PASSOS % 2 != 0) calcular(0);
    } else if constexpr (ENTRADA_QSA_N256) {
        // Bloco próprio: o último par de WMMA de cada passo fica em registradores e sai no começo do passo seguinte.
        constexpr int PARES = SUB * FN;
        // Máscaras de classe de instrução do __builtin_amdgcn_sched_group_barrier (contrato do LLVM AMDGPU).
        constexpr int WMMA_GRUPO = 0x008, LEITURA_LDS_GRUPO = 0x100;
        static_assert(FM == 2 && SUB % 2 == 0 && PARES % 2 == 0, "the deferred pair always sits in operand set 1");
        Curto16 operandosA[2][FM], operandosB[2];
        operandosA[1][0] = operandosA[1][1] = Curto16{};
        operandosB[1] = Curto16{};
        /**
         * Calcula um dos dois WMMA do último par do passo anterior, com os operandos já em registradores.
         * @param f fragmento de 16 tokens, zero ou um.
         * @return Nada.
         * @throws Não lança.
         * @llmdoc Não lê a LDS, então pode sair depois da barreira que libera o banco. No primeiro passo os operandos são
         *   zero e o acumulador, também zero, não muda.
         */
        auto concluirPar = [&](int f) {
            acc[f][FN - 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(operandosA[1][f], operandosB[1], acc[f][FN - 1]);
        };
        /**
         * Acumula um estágio da LDS, menos o último par, e conclui o par que o passo anterior deixou.
         * @param estagio zero ou um.
         * @return Nada.
         * @throws Não lança.
         * @llmdoc Mesmos endereços, operandos e ordem por acumulador de `calcular`. O par adiado sai entre as primeiras
         *   leituras da LDS deste passo, que sem ele ficariam sem WMMA na frente, e a barreira do fim do passo chega dois
         *   WMMA mais cedo. O asm vazio impede que a leitura do fragmento 1 de A suba acima do WMMA que libera os
         *   registradores dela.
         */
        auto calcularAdiando = [&](int estagio) {
            if (!ativa) return;
            const uint16_t* baseA = lds + estagio * MT * KT;
            const uint16_t* baseB = lds + 2 * MT * KT;
            const auto lerA = [&](int f, int sub) {
                return fragmento_denso<KT>(baseA, wm * 32 + f * 16 + colunaLane, sub);
            };
            const auto lerB = [&](int t, int sub) {
                return fragmento_denso<KT>(baseB, wn * 16 * FN + t * 16 + colunaLane, sub);
            };
            operandosA[0][0] = lerA(0, 0);
            operandosB[0] = lerB(0, 0);
            concluirPar(0);
            asm volatile("" ::: "memory");
            operandosA[0][1] = lerA(1, 0);
            concluirPar(1);
            #pragma unroll
            for (int par = 0; par + 1 < PARES; ++par) {
                const int sub = par / FN, t = par % FN, subSeguinte = (par + 1) / FN, tSeguinte = (par + 1) % FN;
                if (tSeguinte == 0) operandosA[subSeguinte & 1][0] = lerA(0, subSeguinte);
                operandosB[(par + 1) & 1] = lerB(tSeguinte, subSeguinte);
                #pragma unroll
                for (int f = 0; f < FM; ++f) {
                    acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(operandosA[sub & 1][f], operandosB[par & 1],
                        acc[f][t]);
                    if (tSeguinte == 0 && f == 0) operandosA[subSeguinte & 1][1] = lerA(1, subSeguinte);
                }
            }
            // Ordem imposta ao escalonador. Na abertura (par -1, o adiado) e em cada virada de subpasso: 4 leituras (A 0 e
            // B), um WMMA, as 2 leituras de A 1 e o outro WMMA. Nos demais pares: 2 leituras (B seguinte) e os FM WMMA.
            #pragma unroll
            for (int par = -1; par + 1 < PARES; ++par) {
                if ((par + 1) % FN == 0) {
                    __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 4, 0);
                    __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, 1, 0);
                    __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2, 0);
                    __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, 1, 0);
                } else {
                    __builtin_amdgcn_sched_group_barrier(LEITURA_LDS_GRUPO, 2, 0);
                    __builtin_amdgcn_sched_group_barrier(WMMA_GRUPO, FM, 0);
                }
            }
        };
        carregarJogo(registrosA, registrosB, 0);
        #pragma unroll
        for (int t = 0; t < FN; ++t)
            escalasAntecipadas[t] = p.escala[menor_denso(n0 + wn * 16 * FN + t * 16 + colunaLane, p.n - 1)];
        carregarJogo(segundoA, segundoB, passos > 1 ? 1 : 0);
        esperar_jogo_anterior_denso<CARGAS_EM_VOO>();
        gravar(0);
        sincronizar_lds_denso();
        int passo = 0;
        for (; passo + 1 < passos; passo += 2) {
            // Condição uniforme (passo e passos escalares): falsa só na última volta, que não pede nem grava nada novo.
            const bool pedeProximo = passo + 2 < passos;
            if (pedeProximo) carregarJogo(registrosA, registrosB, passo + 2);
            calcularAdiando(0);
            sincronizar_lds_denso();
            priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 2>();
            if (pedeProximo) esperar_jogo_anterior_denso<CARGAS_EM_VOO>();
            else esperar_jogo_anterior_denso<0>();
            gravarSegundo(1);
            sincronizar_lds_denso();
            priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 0>();
            if (pedeProximo) carregarJogo(segundoA, segundoB, menor_denso(passo + 3, passos - 1));
            calcularAdiando(1);
            if (pedeProximo) {
                sincronizar_lds_denso();
                priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 2>();
                esperar_jogo_anterior_denso<CARGAS_EM_VOO>();
                gravar(0);
                sincronizar_lds_denso();
                priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 0>();
            }
        }
        if (passo < passos) calcularAdiando(0);
        if (ativa) {
            #pragma unroll
            for (int f = 0; f < FM; ++f) concluirPar(f);
        }
    } else if constexpr (PRECARGA_DUPLA) {
        // Toda meia volta pede um jogo inteiro, sem desvio: perto do fim do trecho o pedido repete o último passo
        // (endereço válido, valor nunca gravado), e a espera vmcnt(CARGAS_EM_VOO) deixa pronto o jogo anterior.
        // Com ULTIMA_VOLTA_SEM_RECARGA a última volta não pede nada e espera vmcnt(0) pelo jogo em voo.
        if constexpr (PESO_MXFP4) carregarJogoMXFP4(registrosA, registrosBMX, registrosEMX, 0);
        else carregarJogo(registrosA, registrosB, 0);
        if constexpr (ESCALAS_ANTECIPADAS) {
            #pragma unroll
            for (int t = 0; t < FN; ++t)
                escalasAntecipadas[t] = p.escala[menor_denso(n0 + wn * 16 * FN + t * 16 + colunaLane, p.n - 1)];
        }
        if constexpr (PESO_MXFP4) carregarJogoMXFP4(segundoA, segundoBMX, segundoEMX, passos > 1 ? 1 : 0);
        else carregarJogo(segundoA, segundoB, passos > 1 ? 1 : 0);
        esperar_jogo_anterior_denso<CARGAS_EM_VOO>();
        gravar(0);
        sincronizar_lds_denso();
        int passo = 0;
        for (; passo + 1 < passos; passo += 2) {
            // Condição uniforme (passo e passos escalares): falsa só na última volta com ULTIMA_VOLTA_SEM_RECARGA.
            const bool pedeProximo = !ULTIMA_VOLTA_SEM_RECARGA || passo + 2 < passos;
            if (pedeProximo) {
                if constexpr (PESO_MXFP4)
                    carregarJogoMXFP4(registrosA, registrosBMX, registrosEMX, menor_denso(passo + 2, passos - 1));
                else
                    carregarJogo(registrosA, registrosB, menor_denso(passo + 2, passos - 1));
            }
            calcular(0);
            if constexpr (REUSO_ATIVACAO_GDN) sincronizar_lds_denso();
            priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 2>();
            if (pedeProximo) esperar_jogo_anterior_denso<CARGAS_EM_VOO>();
            else esperar_jogo_anterior_denso<0>();
            gravarSegundo(1);
            sincronizar_lds_denso();
            retomarPrioridade();
            if (pedeProximo) {
                if constexpr (PESO_MXFP4)
                    carregarJogoMXFP4(segundoA, segundoBMX, segundoEMX, menor_denso(passo + 3, passos - 1));
                else
                    carregarJogo(segundoA, segundoB, menor_denso(passo + 3, passos - 1));
            }
            calcular(1);
            if constexpr (REUSO_ATIVACAO_GDN) {
                // Condição uniforme: sem nova gravação não há reciclagem.
                if (passo + 2 < passos) sincronizar_lds_denso();
            }
            if (pedeProximo) {
                priorizar_gravacao_denso<GRAVACAO_PRIORITARIA, 2>();
                esperar_jogo_anterior_denso<CARGAS_EM_VOO>();
                if (passo + 2 < passos) gravar(0);
                sincronizar_lds_denso();
                retomarPrioridade();
            }
        }
        if (passo < passos) {
            calcular(0);
            sincronizar_lds_denso();
        }
    } else if constexpr (!PESO_MXFP4) {
        carregar(0);
        gravar(0);
        __syncthreads();
        for (int passo = 0; passo < passos; ++passo) {
            const int estagio = passo & 1;
            if (passo + 1 < passos) carregar(passo + 1);
            if constexpr (BANCO_UNICO_HC_CIMA) {
                calcular(estagio);
                // Reciclagem do banco único de B (condição uniforme): ninguém grava o B do passo seguinte antes de
                // todas as ondas terminarem de ler o do passo atual.
                if (passo + 1 < passos) sincronizar_lds_denso();
            } else if (ativa) {
                const uint16_t* baseA = lds + estagio * MT * KT;
                const uint16_t* baseB = lds + 2 * MT * KT + (B_BANCO_UNICO ? 0 : estagio * NT * KT);
                #pragma unroll
                for (int sub = 0; sub < SUB; ++sub) {
                    Curto16 operandosA[FM];
                    #pragma unroll
                    for (int f = 0; f < FM; ++f)
                        operandosA[f] = fragmento_denso<KT>(baseA, wm * 32 + f * 16 + colunaLane, sub);
                    #pragma unroll
                    for (int t = 0; t < FN; ++t) {
                        const Curto16 operandoB = fragmento_denso<KT>(baseB, wn * 16 * FN + t * 16 + colunaLane, sub);
                        #pragma unroll
                        for (int f = 0; f < FM; ++f)
                            acc[f][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(operandosA[f], operandoB, acc[f][t]);
                    }
                }
            }
            if (passo + 1 < passos) gravar(estagio ^ 1);
            __syncthreads();
        }
    }
    // O epílogo passa à frente dos WMMA do outro bloco do WGP: quem termina antes libera a vaga antes.
    if constexpr (BLOCOS_DEFASADOS) __builtin_amdgcn_s_setprio(2);
    constexpr int POR_THREAD = FM * FN * 8;
    /**
     * Localiza quatro acumuladores contíguos do parcial de uma thread.
     * @param parte trecho de K.
     * @param f fragmento de tokens.
     * @param t fragmento de canais.
     * @param metadeVetor primeira ou segunda metade do acumulador.
     * @return Ponteiro de quatro FP32 alinhados.
     * @throws Não lança.
     * @llmdoc Cada parcial ocupa MT*NT FP32. Só é
     *   chamado com S>1, quando p.parciais foi reservado e validado pelo host.
     */
    auto endereco = [&](int parte, int f, int t, int metadeVetor) {
        return reinterpret_cast<Real4*>(p.parciais + (size_t(ladrilho) * S + size_t(parte)) * THREADS * POR_THREAD) +
               ((f * FN + t) * 2 + metadeVetor) * THREADS + tid;
    };
    if constexpr (S > 1) {
        #pragma unroll
        for (int f = 0; f < FM; ++f)
            #pragma unroll
            for (int t = 0; t < FN; ++t)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    *endereco(trecho, f, t, j) = Real4{acc[f][t][4 * j], acc[f][t][4 * j + 1],
                                                     acc[f][t][4 * j + 2], acc[f][t][4 * j + 3]};
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        int* sinal = reinterpret_cast<int*>(lds);
        if (tid == 0) {
            const unsigned anterior = __hip_atomic_fetch_add(&p.contadores[ladrilho], 1u,
                                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sinal[0] = anterior == unsigned(S - 1);
            if (anterior == unsigned(S - 1))
                __hip_atomic_store(&p.contadores[ladrilho], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        const bool fecha = sinal[0] != 0;
        __syncthreads();
        if (!fecha) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    if constexpr (QUARTETO) {
        if constexpr (HC_CIMA_N256) {
            const int d = (n0 >> 2) + wn * 16 + colunaLane;
            // Seletores do v_perm: levam à metade alta o canal desta via, tirado da própria palavra ou da vizinha.
            const bool viaImpar = lane & 1;
            const uint32_t seletorPar = viaImpar ? 0x07060c0cu : 0x01000c0cu;
            const uint32_t seletorImpar = viaImpar ? 0x03020c0cu : 0x05040c0cu;
            [[maybe_unused]] const uint32_t porVia = (uint32_t(m0 + wm * 32 + metade) * uint32_t(p.passoSaidaBF16) +
                uint32_t(d)) * uint32_t(sizeof(uint16_t));
            #pragma unroll
            for (int f = 0; f < FM; ++f)
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    float soma = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint32_t propria = palavrasNormado[f][v][r >> 1];
                        const float valor = __builtin_bit_cast(float, __builtin_amdgcn_perm(
                            palavra_via_vizinha_HC_cima(propria), propria, (r & 1) ? seletorImpar : seletorPar));
                        soma = __builtin_fmaf(valor, sigmoide_exata(acc[f][r][v] * escalasQuarteto[r]), soma);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_raw_buffer_store_b16(arredondar_denso(soma * 0.25f), recursoSaida, porVia,
                        uint32_t((f * 16 + 2 * v) * p.passoSaidaBF16) * uint32_t(sizeof(uint16_t)), 0);
#endif
                }
            return;
        }
        // Invariantes por item no HC cima 128x128: o índice da thread passa por um asm volatile vazio depois do laço K
        // e onda, via, wm, wn, colunaLane e metade saem dele aqui, com as mesmas expressões do prólogo, em vez de
        // ficarem vivos por todo o laço (no ISA da r1, três VGPR atravessavam o laço sem uso só para este epílogo).
        // Nas demais instâncias do quarteto não há asm e as expressões coincidem com as do prólogo.
        int tidQuarteto = tid;
        if constexpr (BANCO_UNICO_HC_CIMA) asm volatile("" : "+v"(tidQuarteto));
        const int ondaQuarteto = tidQuarteto >> 5, laneQuarteto = tidQuarteto & 31;
        const int colunaLaneQuarteto = laneQuarteto & 15, metadeQuarteto = laneQuarteto >> 4;
        const int wmQuarteto = ondaQuarteto % WM, wnQuarteto = ondaQuarteto / WM;
        const int d = (n0 >> 2) + wnQuarteto * 16 + colunaLaneQuarteto;
        float escalas[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) escalas[r] = p.escala[4 * d + r];
        #pragma unroll
        for (int f = 0; f < FM; ++f) {
            uint16_t bitsNormado[8][4];
            const int paridadeVia = laneQuarteto & 1;
            const int canalPar = d & ~1;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint16_t* normado = p.normado +
                    size_t(menor_denso(m0 + wmQuarteto * 32 + f * 16 + 2 * v + metadeQuarteto, p.m - 1)) *
                    dimensoes_modelo::PASSO_NORMADO +
                    canalPar;
                #pragma unroll
                for (int grupoRamos = 0; grupoRamos < 2; ++grupoRamos) {
                    uint16_t parCanais[2];
                    __builtin_memcpy(parCanais, normado + (2 * grupoRamos + paridadeVia) * dimensoes_modelo::OCULTO,
                                     sizeof(parCanais));
                    const uint32_t palavraPropria = uint32_t(parCanais[0]) | (uint32_t(parCanais[1]) << 16);
                    const uint32_t palavraVizinha = __shfl_xor(palavraPropria, 1, 32);
                    const uint32_t palavraPar = paridadeVia == 0 ? palavraPropria : palavraVizinha;
                    const uint32_t palavraImpar = paridadeVia == 0 ? palavraVizinha : palavraPropria;
                    bitsNormado[v][2 * grupoRamos] = uint16_t((palavraPar >> (16 * paridadeVia)) & 0xffffu);
                    bitsNormado[v][2 * grupoRamos + 1] = uint16_t((palavraImpar >> (16 * paridadeVia)) & 0xffffu);
                }
            }
            float sigmoides[4][8];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float valor = acc[f][r][v] * escalas[r];
                    sigmoides[r][v] = sigmoide_exata(valor);
                }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int m = m0 + wmQuarteto * 32 + f * 16 + 2 * v + metadeQuarteto;
                float valores[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    valores[r] = __builtin_bit_cast(float, uint32_t(bitsNormado[v][r]) << 16);
                float soma = __builtin_fmaf(valores[0], sigmoides[0][v], 0.0f);
                #pragma unroll
                for (int r = 1; r < 4; ++r) soma = __builtin_fmaf(valores[r], sigmoides[r][v], soma);
                if (m < p.m) p.saidaBF16[size_t(m) * size_t(p.passoSaidaBF16) + d] = arredondar_denso(soma * 0.25f);
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < FN; ++t) {
            const int n = n0 + wn * 16 * FN + t * 16 + colunaLane;
            float escala;
            if constexpr (PESO_MXFP4) escala = 1.0f;
            else if constexpr (ESCALAS_ANTECIPADAS) escala = escalasAntecipadas[t];
            else escala = p.escala[menor_denso(n, p.n - 1)];
            #pragma unroll
            for (int f = 0; f < FM; ++f) {
                Real8 total = acc[f][t];
                if constexpr (S > 1) {
                    #pragma unroll
                    for (int parte = 0; parte < S; ++parte) {
                        Real8 valor;
                        if (PROPRIO && parte == trecho) valor = acc[f][t];
                        else {
                            const Real4 baixo = *endereco(parte, f, t, 0), alto = *endereco(parte, f, t, 1);
                            valor = Real8{baixo[0], baixo[1], baixo[2], baixo[3], alto[0], alto[1], alto[2], alto[3]};
                        }
                        total = parte == 0 ? valor : total + valor;
                    }
                }
                if constexpr (PROJECAO_BLOCADA) {
                    #pragma unroll
                    for (int grupo = 0; grupo < 2; ++grupo) {
                        float produtos[4];
                        #pragma unroll
                        for (int elemento = 0; elemento < 4; ++elemento)
                            produtos[elemento] = PESO_MXFP4 ? total[grupo * 4 + elemento]
                                                            : (total[grupo * 4 + elemento] * escala);
                        const int primeiroToken = m0 + wm * 32 + f * 16 + grupo * 8 + metade;
                        // No bloco M2048 selecionado, as quatro guardas de linha são iguais e verdadeiras.
                        if (primeiroToken < p.m && primeiroToken + 6 < p.m && n < nEfetivo) {
                            float* destino = p.saidaF32 + posicao_projecao_GDN_blocada(
                                uint32_t(primeiroToken), uint32_t(n), uint32_t(p.n));
                            __builtin_memcpy(destino, produtos, sizeof(produtos));
                        } else if (primeiroToken < p.m && n < nEfetivo) {
                            // Borda de cauda não múltipla de 16 (ex.: M=1841): grava só os tokens válidos na mesma bijeção.
                            #pragma unroll
                            for (int elemento = 0; elemento < 4; ++elemento) {
                                const int tokValido = primeiroToken + 2 * elemento;
                                if (tokValido < p.m) {
                                    p.saidaF32[posicao_projecao_GDN_blocada(
                                        uint32_t(tokValido), uint32_t(n), uint32_t(p.n))] = produtos[elemento];
                                }
                            }
                        }
                    }
                } else if constexpr (PROJECAO_QSA_BLOCADA) {
                    if (canal_QK_projecao_QSA(uint32_t(n))) {
                        float produtos[8];
                        #pragma unroll
                        for (int v = 0; v < 8; ++v) produtos[v] = total[v] * escala;
                        const int primeiroToken = m0 + wm * 32 + f * 16 + metade;
                        if (primeiroToken < p.m && primeiroToken + 14 < p.m && n < p.n) {
                            float* destino = p.saidaF32 + posicao_projecao_QSA_blocada(
                                uint32_t(primeiroToken), uint32_t(n));
                            __builtin_memcpy(destino, produtos, sizeof(produtos));
                        } else if (primeiroToken < p.m && n < p.n) {
                            #pragma unroll
                            for (int v = 0; v < 8; ++v) {
                                const int tokValido = primeiroToken + 2 * v;
                                if (tokValido < p.m) {
                                    p.saidaF32[posicao_projecao_QSA_blocada(
                                        uint32_t(tokValido), uint32_t(n))] = produtos[v];
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int v = 0; v < 8; ++v)
                            publicar_denso<ModoSaidaDensa::F32>(p,
                                m0 + wm * 32 + f * 16 + 2 * v + metade, n, total[v] * escala);
                    }
                } else {
                    if (n < nEfetivo) {
                        #pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            publicar_denso<MODO>(p, m0 + wm * 32 + f * 16 + 2 * v + metade, n,
                                PESO_MXFP4 ? total[v] : (total[v] * escala));
                        }
                    }
                }
            }
        }
    }
}

}  // namespace megakernel::prefill_denso
