/**
 * Interface congelada da bancada do roteador top-10 de 512 experts do MoE (PORTE-395, gfx1151, wave32).
 *
 * Responsabilidades:
 * - fixar as dimensões, os tipos e o leiaute das entradas e saídas do roteador;
 * - fixar o contrato numérico que a bancada confere (seção "Contrato numérico");
 * - declarar o que o arquivo do competidor (roteador_candidato.h) tem de definir, e o __global__ da bancada que o
 *   chama.
 *
 * O que o competidor implementa (em roteador_candidato.h, namespace `candidato`, e só lá):
 *
 *     constexpr uint32_t BLOCO;                       // threads por bloco: múltiplo de 32, de 32 a 1024
 *     constexpr uint32_t blocos(uint32_t m);          // blocos do lançamento para M = m (1 ou 4), de 1 a 4096
 *     constexpr uint64_t BYTES_TRABALHO;              // área global própria (0 = nenhuma), até 64 MiB
 *     template<uint32_t M> __device__ void rotear(const roteador::EntradaRoteador& e);
 *
 * A bancada lança, para M = 1 e M = 4 (um lançamento por grupo de M vetores):
 *
 *     template<uint32_t M> __global__ __launch_bounds__(candidato::BLOCO)
 *     void bancada_rotear(roteador::EntradaRoteador e, roteador::Cronometro* cronometro);
 *     // grade = candidato::blocos(M), bloco = candidato::BLOCO, sem LDS dinâmica, stream padrão
 *
 * e cada bloco faz: carimbo REALTIME de início (thread 0) → candidato::rotear<M>(e) → __threadfence() de todas as
 * threads → __syncthreads() → carimbo de fim e contagem do bloco (thread 0). O tempo medido é do primeiro início ao
 * último fim, entre todos os blocos. Antes de cada lançamento a bancada zera a área de trabalho (BYTES_TRABALHO
 * bytes), pré-preenche ids e pesos com a sentinela e, nas rodadas de tempo, descarta as caches (L2 e Infinity Cache).
 *
 * Regras do lançamento:
 * - `rotear` é chamado por todas as threads de todos os blocos; pode usar __shared__ estática, __syncthreads, atômicos
 *   e a área de trabalho. Toda thread tem de retornar de `rotear` (a bancada sincroniza o bloco depois);
 * - espera ativa entre blocos (um bloco esperando outro) só é segura se todos os blocos estiverem residentes ao mesmo
 *   tempo; a falha de residência no gfx1151 é silenciosa (o kernel não roda e o contexto morre). O padrão "último
 *   bloco que termina faz a etapa final" (contador atômico na área de trabalho) não depende de residência;
 * - a área de trabalho chega zerada a cada lançamento; o que o candidato deixar nela é descartado;
 * - o arquivo do candidato só pode incluir este cabeçalho e cabeçalhos do HIP/C++; nada de native/ nem de outros
 *   arquivos do worktree.
 *
 * Contrato numérico (fonte: modelo/referencia.py, Referencia.moe, ramo porte395-ref):
 *
 *     logits = F.linear(x, router)                          # FP32: h e W convertidos de BF16, acumulação FP32
 *     prob   = logits.float().softmax(-1)                   # softmax sobre os 512
 *     ids    = torch.argsort(prob, -1, descending=True, stable=True)[:, :10]
 *     pesos  = prob.gather(1, ids); pesos = pesos / pesos.sum(-1, keepdim=True)
 *
 * - score_e = soma em FP32 de h[k] * W[e][k], k = 0..2559. Cada produto BF16×BF16 é exato em FP32 (FMA ou
 *   multiplicação seguida de soma dão o mesmo). A ordem e a árvore da soma são livres; a soma é FP32 IEEE com
 *   arredondamento ao mais próximo (sem acumulação em BF16/FP16, sem produto truncado, sem flush de denormais
 *   que mude resultado). O score não é arredondado a BF16;
 * - ordem de saída: ids[m][0..9] em score decrescente. Score igual (comparação IEEE: -0 == +0) desempata pelo
 *   MENOR índice de expert. É exatamente a ordem do argsort estável da referência, porque a softmax é monotônica
 *   e os dados garantem que scores distintos dão probabilidades distintas;
 * - pesos[m][s] = exp(score_{ids[s]} - score_max) / soma_{t<10} exp(score_{ids[t]} - score_max), em FP32
 *   (é a renormalização da referência: o denominador da softmax completa se cancela). Qualquer forma algébrica
 *   equivalente vale (exp2 com log2(e), recíproco, etc.), dentro da tolerância abaixo;
 * - não existe NaN nem infinito nas entradas da bancada; o vetor nulo existe (todos os scores 0: ids 0..9 e pesos
 *   0,1).
 *
 * Critério da bancada (eliminatório):
 * - índices: iguais ao ouro em 100% dos 1000 vetores, nas duas formas (M = 1 e M = 4). Os dados garantem que
 *   qualquer ordem de soma FP32 dá os mesmos índices: os vetores densos são aceitos só se a diferença entre posições
 *   consecutivas 0..10 supera a cota rigorosa gama_2560 * soma|h*W| dos dois lados, e os adversariais (empates
 *   exatos, 1 ulp BF16, 1 ulp FP32) têm no máximo 2 coordenadas não nulas, onde fl(t_a + t_b) não depende da ordem;
 * - pesos: |p - ouro| / max(|ouro|, PISO_PESO) <= TOLERANCIA_PESO em todas as posições. O ouro é a referência FP32;
 *   a tolerância é 5e-5 porque a soma sequencial FP32 dos 2560 termos (a pior ordem plausível, nos dois sentidos)
 *   chega a 2,16e-5 contra o ouro nos dados (meta.json); o gerador exige que ela passe com folga 2. Arredondar o
 *   score a BF16 (a semântica do p5_rotear do CDNA) reprova: muda os índices de 58 vetores e o erro de peso tem
 *   mediana 3e-3 e máximo 5,8e-2;
 * - prova de execução: a sentinela (0x7FA5A5A5 em ids e pesos) tem de sumir de todas as posições e o contador da
 *   bancada tem de ver todos os blocos.
 *
 * @package PORTE-395/bench/roteador
 * @llmdoc Arquivo congelado: o competidor não o edita. A bancada (bancada_roteador.hip) inclui este cabeçalho e
 *     depois roteador_candidato.h; os static_assert de conferir_candidato<M>() barram declarações fora do contrato.
 */
#pragma once
#include <cstdint>

namespace roteador {

constexpr uint32_t OCULTO = uint32_t(dimensoes_modelo::OCULTO);     ///< dimensão do hidden (colunas de W_gate)
constexpr uint32_t EXPERTS = uint32_t(dimensoes_modelo::EXPERTS);   ///< experts roteados (linhas de W_gate)
constexpr uint32_t TOPK = uint32_t(dimensoes_modelo::TOPK);         ///< experts escolhidos por token
constexpr float TOLERANCIA_PESO = 5e-5f;   ///< erro relativo máximo dos pesos contra o ouro
constexpr float PISO_PESO = 1e-6f;         ///< denominador mínimo do erro relativo dos pesos
constexpr uint32_t SENTINELA_BITS = 0x7FA5A5A5u;   ///< pré-preenchimento de ids e pesos (NaN FP32 em pesos)
constexpr uint64_t BYTES_TRABALHO_MAXIMO = 64ull << 20;   ///< teto da área de trabalho do candidato

/**
 * Entradas e saídas de um lançamento (M vetores consecutivos).
 *
 * @llmdoc Todos os ponteiros são de memória global do device, alinhados a 256 B na base. h e w_gate são bits BF16
 *     (uint16_t; valor = bits << 16 reinterpretado como float), em linhas: h[m * OCULTO + k] e
 *     w_gate[e * OCULTO + k]. Saídas em linhas de TOPK: ids[m * TOPK + s] e pesos[m * TOPK + s].
 */
struct EntradaRoteador {
    const uint16_t* h;        ///< BF16 [M][2560]
    const uint16_t* w_gate;   ///< BF16 [512][2560], linha e = expert e
    int32_t* ids;             ///< saída int32 [M][10], score decrescente, empate pelo menor índice
    float* pesos;             ///< saída FP32 [M][10], na ordem de ids
    void* trabalho;           ///< área global de candidato::BYTES_TRABALHO bytes, zerada antes de cada lançamento
};

/**
 * Carimbos da bancada para um lançamento (escritos só pelo __global__ da bancada).
 *
 * @llmdoc inicio = menor REALTIME de início entre os blocos (pré-preenchido com UINT64_MAX), fim = maior REALTIME
 *     de fim, blocos = quantos blocos terminaram. REALTIME = __builtin_readsteadycounter(), 100 MHz.
 */
struct Cronometro {
    unsigned long long inicio;
    unsigned long long fim;
    unsigned int blocos;
    unsigned int reservado;
};

}  // namespace roteador
