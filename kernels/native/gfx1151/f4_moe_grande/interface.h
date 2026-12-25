/**
 * Contratos do MoE W4A16 em blocos grandes do gfx1151.
 *
 * Responsabilidades: descrever o agrupamento estável, os bancos e as áreas
 * fornecidas pelo executor; dimensionar apenas armazenamento, sem alocar ou executar;
 * contratar o empacotamento de ordem e token na CSR, o acumulador F32 por token da redução com os bilhetes da
 * redução e da porta, a lista de faixas própria da porta, a cópia FP16 permutada da entrada para a porta e a capacidade de faixas da CSR por
 * segmentos de tokens que o MoE de N linhas do executor de prefill M8B usa;
 * declarar em Saidas o acumulador da redução, que os lançadores apontam para a saída F32 quando a camada termina nela.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Independente de ConfigRuntime e de TabelaSlots (limitada a 64 tokens).
 *   Os ponteiros representam memória de device. O executor é dono dos buffers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "../dimensoes_modelo.h"

namespace moe_grande {
constexpr uint32_t OCULTO = dimensoes_modelo::OCULTO;
constexpr uint32_t INTERMEDIARIO = dimensoes_modelo::MOE_INTERMEDIARIO;
constexpr uint32_t ESPECIALISTAS = dimensoes_modelo::MOE_LINHAS_ROTEADOR;
constexpr uint32_t ROTEADOS = dimensoes_modelo::EXPERTS;
constexpr uint32_t ESCOLHAS = dimensoes_modelo::TOPK;
constexpr uint32_t PARCELAS = dimensoes_modelo::MOE_PARCELAS;
constexpr uint32_t TOKENS_MAXIMOS = 32768;
constexpr uint32_t TOKENS_POR_GRUPO = 128;
constexpr uint32_t TOKENS_POR_FAIXA = 64;
constexpr uint32_t TAMANHO_BLOCO = 128;
/** Largura de canais por item da redução MoE: 128. */
constexpr uint32_t CANAIS_ITEM_REDUCAO = 128u;
/** Threads por CTA da redução MoE: 256 (8 ondas). */
constexpr uint32_t TAMANHO_BLOCO_REDUCAO = 256u;
/** Itens de redução por faixa: OCULTO / CANAIS_ITEM_REDUCAO (40/20 Qwen3.8, 32/16 Qwen4). */
constexpr uint32_t ITENS_POR_FAIXA_REDUCAO = OCULTO / CANAIS_ITEM_REDUCAO;
static_assert(OCULTO % CANAIS_ITEM_REDUCAO == 0, "OCULTO must be a multiple of CANAIS_ITEM_REDUCAO");

/** @llmdoc Empacotamento de ordem (4 bits altos [31:28]) + token_id (28 bits baixos [27:0]) na CSR. */
constexpr uint32_t ORDEM_CSR_DESLOCAMENTO = 28u;
constexpr uint32_t MASCARA_TOKEN_CSR = (1u << ORDEM_CSR_DESLOCAMENTO) - 1u;
constexpr uint32_t MASCARA_ORDEM_CSR = 0xFu;
static_assert(PARCELAS <= 16u, "CSR order requires 4 bits (<= 16 terms)");
static_assert(TOKENS_MAXIMOS <= (1u << ORDEM_CSR_DESLOCAMENTO), "token_id exceeds 28 bits in the CSR");


/**
 * Empacota token_id (28 bits) e ordem da parcela (4 bits) na entrada uint32_t da CSR.
 * @param token índice do token no bloco (< 2^28)
 * @param ordem ordem da parcela do especialista no token (0..PARCELAS-1)
 * @return uint32_t entrada empacotada
 * @throws Não lança.
 * @llmdoc Zero bytes extras na VRAM e zero cargas extras: elimina a busca linear em reducao.h mantendo δ = 0.
 */
__host__ __device__ __forceinline__ constexpr uint32_t empacotar_entrada_csr(uint32_t token, uint32_t ordem) {
    return (ordem << ORDEM_CSR_DESLOCAMENTO) | (token & MASCARA_TOKEN_CSR);
}

/**
 * Extrai o token_id de 28 bits de uma entrada da CSR.
 * @param entrada palavra lida de Agrupamento::tokens[linha]
 * @return uint32_t token_id original sem os 4 bits altos de ordem
 * @throws Não lança.
 * @llmdoc Obrigatório em todo leitor de Agrupamento::tokens[], que guarda a ordem nos 4 bits altos.
 */
__host__ __device__ __forceinline__ constexpr uint32_t extrair_token_csr(uint32_t entrada) {
    return entrada & MASCARA_TOKEN_CSR;
}

/**
 * Extrai a ordem (0..PARCELAS-1) dos 4 bits altos de uma entrada da CSR.
 * @param entrada palavra lida de Agrupamento::tokens[linha]
 * @return uint32_t ordem do especialista no token
 * @throws Não lança.
 * @llmdoc Vale para toda entrada gravada por empacotar_entrada_csr.
 */
__host__ __device__ __forceinline__ constexpr uint32_t extrair_ordem_csr(uint32_t entrada) {
    return (entrada >> ORDEM_CSR_DESLOCAMENTO) & MASCARA_ORDEM_CSR;
}
constexpr uint32_t TOKENS_POR_LADRILHO_ROTEADOR = 64;
constexpr size_t DESLOCAMENTO_LOGITS_ROTEADOR = 128;
constexpr size_t PASSO_TRABALHO_ROTEADOR = DESLOCAMENTO_LOGITS_ROTEADOR +
    size_t(TOKENS_POR_LADRILHO_ROTEADOR) * ROTEADOS * sizeof(float);

/**
 * Blocos de canais da saída: um contador por token e bloco (ITENS_POR_FAIXA_REDUCAO).
 * @llmdoc A redução soma cada parcela num acumulador F32 por token [M][PASSO_ACUMULADOR], no começo da área de parcelas, na
 *   ordem do contrato (contador por token e bloco de canais), e a combinação lê só o acumulador.
 */
constexpr uint32_t BLOCOS_ACUMULADOR = ITENS_POR_FAIXA_REDUCAO;

/**
 * Elementos F32 entre linhas do acumulador guardado nas parcelas: OCULTO mais 256 B de folga.
 * @llmdoc Um item da redução lê e grava os mesmos canais de até 64 tokens. Com linhas de 8 KiB, todos esses endereços
 *   caem nos mesmos canais de memória; a folga os espalha. Na saída F32, natural para os outros operadores, as linhas
 *   continuam com OCULTO elementos (obter_controle_acumulador escolhe o passo).
 */
constexpr uint32_t PASSO_ACUMULADOR = OCULTO + 64u;

/**
 * Deslocamento, em palavras de 4 bytes a partir do início da área de parcelas, dos contadores do acumulador.
 * @param tokens quantidade de tokens do bloco
 * @return M*PASSO_ACUMULADOR: os contadores ficam logo depois do acumulador [M][PASSO_ACUMULADOR]
 * @throws Não lança.
 * @llmdoc constexpr para valer no HOST e na GPU. A área de parcelas tem 11*M*OCULTO palavras, muito mais que o
 *   acumulador mais os contadores.
 */
constexpr size_t deslocamento_contadores_acumulador(uint32_t tokens) {
    return size_t(tokens) * PASSO_ACUMULADOR;
}

/** Faixas de especialistas de até oito tokens que fecham a lista da porta: 80 itens curtos, um por CTA da grade dela. */
constexpr uint32_t FAIXAS_CURTAS_NO_FIM = 20;

/**
 * Deslocamento, em palavras de 4 bytes a partir do início da área de parcelas, da lista de faixas da porta.
 * @param tokens quantidade de tokens do bloco
 * @return primeira palavra múltipla de 4 depois dos contadores e dos bilhetes da redução e da porta
 * @throws Não lança.
 * @llmdoc A lista tem a mesma capacidade de Agrupamento::faixas. Vive entre a CSR e o fim da porta, no trecho livre das
 *   parcelas antes da cópia FP16 (conferido por ligar_controle_porta).
 */
constexpr size_t deslocamento_faixas_porta(uint32_t tokens) {
    return (deslocamento_contadores_acumulador(tokens) + size_t(tokens) * BLOCOS_ACUMULADOR + 2u + 3u) / 4u * 4u;
}

/**
 * Elementos FP16 entre linhas de token da cópia da entrada do MoE: OCULTO mais 256 B de folga.
 * @llmdoc Linhas de 4 ou 5 KiB começam sempre nos mesmos canais de memória, e a porta lê a mesma coluna de até 64
 *   tokens por vez. Com a folga, linhas vizinhas começam em canais diferentes.
 */
constexpr uint32_t PASSO_ATIVACAO_FP16 = OCULTO + 128u;

/**
 * Elementos FP16 entre linhas do intermediário: INTERMEDIARIO mais 128 B de folga, pelo mesmo motivo.
 * @llmdoc A linha continua alinhada a 128 B, a linha de cache da L2.
 */
constexpr uint32_t PASSO_INTERMEDIARIO = INTERMEDIARIO + 64u;

/**
 * Bytes da cópia FP16 permutada da entrada do MoE.
 * @param tokens quantidade de tokens do bloco
 * @return M*PASSO_ATIVACAO_FP16*2
 * @throws Não lança.
 * @llmdoc constexpr para valer no HOST e na GPU. A cauda do roteador grava, uma vez por token, a cópia FP16
 *   permutada da entrada BF16 (converter_bloco de cada uint4) no fim da área de parcelas, e a porta/expansão (larga
 *   e pequena) lê a cópia sem converter.
 */
constexpr size_t bytes_ativacao_FP16(uint32_t tokens) {
    return size_t(tokens) * PASSO_ATIVACAO_FP16 * sizeof(uint16_t);
}

/**
 * Deslocamento, em bytes a partir do início da área de parcelas, da cópia FP16 permutada da entrada.
 * @param tokens quantidade de tokens do bloco
 * @return PARCELAS*M*OCULTO*4 − bytes_ativacao_FP16(M): a cópia ocupa o fim da área de parcelas
 * @throws Não lança.
 * @llmdoc A área de parcelas tem PARCELAS*M*OCULTO palavras F32 (dimensionar). A redução só usa o começo
 *   (acumulador [M][PASSO_ACUMULADOR] e controle), longe do fim. Entre a cauda do roteador (que grava a cópia) e a
 *   porta (que a lê) só rodam os kernels da CSR, que não tocam as parcelas. O valor é múltiplo de 256 B.
 */
constexpr size_t deslocamento_ativacao_FP16(uint32_t tokens) {
    return size_t(tokens) * PARCELAS * OCULTO * sizeof(float) - bytes_ativacao_FP16(tokens);
}
static_assert(deslocamento_ativacao_FP16(1) % 256 == 0,
    "the FP16 copy of the input starts aligned to 256 B for every M");

/**
 * Faixa contígua de um especialista na CSR.
 * @llmdoc pequeno indica que o especialista inteiro tem até oito tokens: uma
 *   cauda curta de especialista grande continua WMMA, preservando sua aritmética.
 */
struct FaixaEspecialista {
    uint32_t especialista;
    uint32_t primeira;
    uint32_t quantidade;
    uint32_t pequeno;
};

/**
 * Entradas do agrupamento.
 * @llmdoc x é BF16 natural; indices/pesos seguem a ordem do top-k; compartilhado contém
 *   sigmoid(logit), não o logit. IDs por token são distintos em [0,512).
 */
struct Entrada {
    const uint16_t* x;
    const int32_t* indices;
    const float* pesos;
    const float* compartilhado;
    uint32_t tokens;
};

/**
 * Projeção e top-k antes do agrupamento, em ladrilhos independentes de 64 tokens.
 * @llmdoc matriz tem BF16[512][2560]; matriz_compartilhada tem BF16[2560].
 *   trabalho contém ceil(M/64) áreas do roteador F3, com 131200 bytes cada.
 *   Os resultados são as entradas indices/pesos/compartilhado de Entrada.
 */
struct Roteador {
    const uint16_t* x;
    const uint16_t* matriz;
    const uint16_t* matriz_compartilhada;
    int32_t* indices;
    float* pesos;
    float* compartilhado;
    void* trabalho;
    size_t bytes_trabalho;
    uint32_t tokens;
};

/**
 * Área de agrupamento e controle.
 * @llmdoc contagens e prefixos têm [ceil(M/128)][513]; totais[513];
 *   deslocamentos[514]; tokens/coeficientes[11M]; linhas[M][11]; faixas têm
 *   capacidade capacidade_faixas; numero_faixas e erro têm uma palavra cada.
 *   O executor zera erro antes da sequência. Nenhuma etapa reinicializa erro.
 */
struct Agrupamento {
    uint32_t* contagens;
    uint32_t* prefixos;
    uint32_t* totais;
    uint32_t* deslocamentos;
    uint32_t* tokens;
    float* coeficientes;
    uint32_t* linhas;
    FaixaEspecialista* faixas;
    uint32_t* numero_faixas;
    uint32_t* erro;
    uint32_t capacidade_faixas;
    uint32_t* bilhete_porta = nullptr;  ///< bilhete dinâmico da porta, zerado em dispersar_rotas; o lançador o preenche
    FaixaEspecialista* faixas_porta = nullptr;  ///< as mesmas faixas na ordem da porta; o lançador o preenche
};

/**
 * Matrizes de especialistas no leiaute ladrilho F3.
 * @llmdoc Cada ponteiro tem 513 matrizes, gate/up com L8 e down com L4.
 *   As escalas são bancos comprimidos Delta-E8M0, com os tamanhos reais em `bytes_escala_*_delta`.
 */
struct Bancos {
    const uint8_t* porta;
    const uint8_t* escala_porta;
    const uint8_t* expansao;
    const uint8_t* escala_expansao;
    const uint8_t* reducao;
    const uint8_t* escala_reducao;
    uint32_t bytes_escala_porta_delta = 0;
    uint32_t bytes_escala_expansao_delta = 0;
    uint32_t bytes_escala_reducao_delta = 0;
};

/**
 * Áreas aritméticas.
 * @llmdoc intermediario é FP16 permutado [11M][640], com PASSO_INTERMEDIARIO entre linhas; parcelas é F32 [11M][2560];
 *   saida é F32 natural [M][2560]. BF16 de saída pertence ao próximo operador.
 *   acumulador é o acumulador F32 da redução, [M][PASSO_ACUMULADOR] nas parcelas e [M][OCULTO] na saída: os lançadores de ligacao.h o escolhem
 *   (parcelas ou saida) antes de lançar a redução e recusam lançar com ele nulo. Os lançadores que terminavam na
 *   cópia do acumulador (enfileirar e enfileirar_segmentos) passam a saída, sem cópia do acumulador depois; os
 *   contadores e o bilhete continuam nas parcelas. Os lançadores sem combinação (a combinação fundida do prefill lê o
 *   acumulador nas parcelas) continuam com o acumulador no começo das parcelas. Mesmas somas, na mesma ordem,
 *   gravadas noutro endereço: bits iguais por construção.
 */
struct Saidas {
    uint16_t* intermediario;
    float* parcelas;
    float* saida;
    float* acumulador = nullptr;
};

/**
 * Dimensões de armazenamento, não medição de memória residente.
 * @llmdoc Todos os tamanhos de vetores são contagens de elementos, não bytes.
 */
struct Dimensoes {
    uint32_t grupos;
    uint32_t capacidade_faixas;
    size_t celulas_contagem;
    size_t linhas_compactas;
    size_t elementos_intermediarios;
    size_t elementos_parcelas;
    size_t elementos_saida;
};

/**
 * Dimensiona os buffers do bloco.
 * @param tokens quantidade efetiva, de 1 a 32768
 * @return dimensões exatas ou limite superior da lista de faixas
 * @throws std::invalid_argument se tokens estiver fora do contrato
 * @llmdoc O limite de faixas é ceil(11M/64)+512: soma dos arredondamentos
 *   de até 513 especialistas. Não aloca, não estima desempenho nem residência.
 */
inline Dimensoes dimensionar(uint32_t tokens) {
    if(tokens == 0 || tokens > TOKENS_MAXIMOS)
        throw std::invalid_argument("Large MoE: token count outside 1..32768");
    const size_t linhas = size_t(tokens) * PARCELAS;
    const uint32_t grupos = (tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
    return {grupos, uint32_t((linhas + TOKENS_POR_FAIXA - 1) / TOKENS_POR_FAIXA + ESPECIALISTAS - 1),
            size_t(grupos) * ESPECIALISTAS, linhas, linhas * PASSO_INTERMEDIARIO,
            linhas * OCULTO, size_t(tokens) * OCULTO};
}

/**
 * Limite superior das faixas da CSR por segmentos (prefixar_grupos_preparar_faixas_segmentos).
 * @param tokens tokens do bloco, de 1 a 32768
 * @param tokensSegmento tokens de cada segmento, múltiplo de TOKENS_POR_GRUPO e não nulo
 * @return capacidade de dimensionar(tokens) mais ESPECIALISTAS*(segmentos − 1)
 * @throws std::invalid_argument tokens fora do contrato ou segmento que não seja múltiplo de TOKENS_POR_GRUPO
 * @llmdoc Cada especialista vira no máximo um pedaço por segmento com tokens (corrida larga ou faixa pequena), e
 *   ceil(a/64) + ceil(b/64) <= ceil((a+b)/64) + 1: cada corte acrescenta no máximo uma faixa às ceil(q/64) de
 *   prefixar_grupos_preparar_faixas, e há no máximo segmentos − 1 cortes por especialista. Não aloca nem executa.
 */
inline uint32_t capacidade_faixas_segmentos(uint32_t tokens, uint32_t tokensSegmento) {
    if(tokensSegmento == 0 || tokensSegmento % TOKENS_POR_GRUPO)
        throw std::invalid_argument("Large MoE: CSR segment not a multiple of 128 tokens");
    const uint32_t segmentos = (tokens + tokensSegmento - 1) / tokensSegmento;
    return dimensionar(tokens).capacidade_faixas + ESPECIALISTAS * (segmentos - 1);
}

/**
 * Bytes de cada buffer de um bloco, excluindo bancos de pesos residentes.
 * @llmdoc total soma todos os campos de dados, sem padding entre alocações.
 *   Somente intermediario/parcelas e agrupamento são temporários do MoE;
 *   x, indices, pesos, compartilhado e saida podem pertencer ao executor.
 */
struct Orcamento {
    size_t x, indices, pesos, compartilhado;
    size_t contagens, prefixos, totais, deslocamentos;
    size_t tokens, coeficientes, linhas, faixas, numero_faixas, erro;
    size_t intermediario, parcelas, saida, trabalho_roteador, total;
};

/**
 * Calcula os bytes individuais exigidos pelo contrato.
 * @param tokens quantidade efetiva de tokens
 * @return orçamento, sem alocações ou execução
 * @throws std::invalid_argument se tokens não cumprir dimensionar
 * @llmdoc Cabeçalho C++ puro; estados são reutilizáveis entre camadas no mesmo
 *   stream, sem multiplicar estas áreas pelo número de camadas.
 */
inline Orcamento orcar(uint32_t tokens) {
    const Dimensoes d = dimensionar(tokens);
    Orcamento o{};
    o.x = size_t(tokens) * OCULTO * sizeof(uint16_t);
    o.indices = size_t(tokens) * ESCOLHAS * sizeof(int32_t);
    o.pesos = size_t(tokens) * ESCOLHAS * sizeof(float);
    o.compartilhado = size_t(tokens) * sizeof(float);
    o.contagens = d.celulas_contagem * sizeof(uint32_t);
    o.prefixos = o.contagens;
    o.totais = ESPECIALISTAS * sizeof(uint32_t);
    o.deslocamentos = (ESPECIALISTAS + 1) * sizeof(uint32_t);
    o.tokens = d.linhas_compactas * sizeof(uint32_t);
    o.coeficientes = d.linhas_compactas * sizeof(float);
    o.linhas = d.linhas_compactas * sizeof(uint32_t);
    o.faixas = size_t(d.capacidade_faixas) * sizeof(FaixaEspecialista);
    o.numero_faixas = sizeof(uint32_t);
    o.erro = sizeof(uint32_t);
    o.intermediario = d.elementos_intermediarios * sizeof(uint16_t);
    o.parcelas = d.elementos_parcelas * sizeof(float);
    o.saida = d.elementos_saida * sizeof(float);
    o.trabalho_roteador = size_t((tokens + TOKENS_POR_LADRILHO_ROTEADOR - 1) /
        TOKENS_POR_LADRILHO_ROTEADOR) * PASSO_TRABALHO_ROTEADOR;
    o.total = o.x + o.indices + o.pesos + o.compartilhado + o.contagens + o.prefixos +
              o.totais + o.deslocamentos + o.tokens + o.coeficientes + o.linhas +
              o.faixas + o.numero_faixas + o.erro + o.intermediario + o.parcelas + o.saida + o.trabalho_roteador;
    return o;
}
} // namespace moe_grande
