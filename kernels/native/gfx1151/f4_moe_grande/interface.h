/**
 * Contratos do MoE W4A16 em blocos grandes e verificação M4 do gfx1151.
 *
 * Responsabilidades: descrever o agrupamento estável, os bancos e as áreas
 * fornecidas pelo executor; dimensionar apenas armazenamento, sem alocar ou executar;
 * descrever testemunhos independentes de IDs repetidos e pesos inválidos;
 * contratar vistas e resumos GPU pós-cauda de entrada BF16 e logits F32;
 * descrever o bracket opt-in HC_MoE3, com identidade de chamada e reserva independente;
 * contratar fronteiras da norma fundida por ramo e peso compartilhado por chamada;
 * contratar entrada por cabeça e escala compartilhada antes da projeção de saída QSA3;
 * representar publicação local por CTA/cabeça/token sem afirmar conclusão global.
 * Fontes da combinação acrescenta pares crus, classes e LDS por cabeça/token,
 * somente no modo independente M2048/partes9/tilesPorParte16, sem alterar prefixos históricos.
 * Produtores507 contrata quatro fronteiras, fontesKV compartilhadas e capacidades
 * físicas explícitas em bancos próprios, sem alterar primitivas ou prefixo499.
 * HC da atenção516 acrescenta identidade própria, tail por token e controle externo,
 * conservando os onze intervalos e todos os leiautes507.
 * PublicaçãoHCbaixo535 usa5024bytes no mesmo banco de controle, transporte separado
 * e releitura do mesmo elemento, preservando o prefixo5016bytes e os transportes516.
 * Uma máscara independente comprova sentinelas GPU no controle disjunto antesHIPmemset.
 * Contrata o empacotamento de ordem e token na CSR, o acumulador F32 por token da redução com os bilhetes da
 * redução e da porta, a cópia FP16 permutada da entrada para a porta e a capacidade de faixas da CSR por
 * segmentos de tokens que o MoE de N linhas do executor de prefill M8B usa.
 * Declara o acumulador da redução em Saidas (candidata K12b), que os lançadores põem na saída F32 quando a camada
 * terminava na cópia do acumulador.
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
static_assert(OCULTO % CANAIS_ITEM_REDUCAO == 0, "OCULTO precisa ser múltiplo de CANAIS_ITEM_REDUCAO");

/** @llmdoc Empacotamento de ordem (4 bits altos [31:28]) + token_id (28 bits baixos [27:0]) na CSR (A3.3.1). */
constexpr uint32_t ORDEM_CSR_DESLOCAMENTO = 28u;
constexpr uint32_t MASCARA_TOKEN_CSR = (1u << ORDEM_CSR_DESLOCAMENTO) - 1u;
constexpr uint32_t MASCARA_ORDEM_CSR = 0xFu;
static_assert(PARCELAS <= 16u, "ordem da CSR exige 4 bits (<= 16 parcelas)");
static_assert(TOKENS_MAXIMOS <= (1u << ORDEM_CSR_DESLOCAMENTO), "token_id excede 28 bits na CSR");

#ifdef __HIPCC__
#define MK395_MOE_CSR_HD __host__ __device__ __forceinline__
#else
#define MK395_MOE_CSR_HD inline
#endif

/**
 * Empacota token_id (28 bits) e ordem da parcela (4 bits) na entrada uint32_t da CSR (A3.3.1).
 * @param token índice do token no bloco (< 2^28)
 * @param ordem ordem da parcela do especialista no token (0..PARCELAS-1)
 * @return uint32_t entrada empacotada
 * @throws Não lança.
 * @llmdoc Zero bytes extras na VRAM e zero cargas extras: elimina a busca linear em reducao.h mantendo δ = 0.
 */
MK395_MOE_CSR_HD constexpr uint32_t empacotar_entrada_csr(uint32_t token, uint32_t ordem) {
    return (ordem << ORDEM_CSR_DESLOCAMENTO) | (token & MASCARA_TOKEN_CSR);
}

/**
 * Extrai o token_id de 28 bits de uma entrada da CSR (A3.3.1).
 * @param entrada palavra lida de Agrupamento::tokens[linha]
 * @return uint32_t token_id original sem os 4 bits altos de ordem
 * @throws Não lança.
 * @llmdoc Obrigatório em todo leitor de Agrupamento::tokens[], que guarda a ordem nos 4 bits altos.
 */
MK395_MOE_CSR_HD constexpr uint32_t extrair_token_csr(uint32_t entrada) {
    return entrada & MASCARA_TOKEN_CSR;
}

/**
 * Extrai a ordem (0..PARCELAS-1) dos 4 bits altos de uma entrada da CSR (A3.3.1).
 * @param entrada palavra lida de Agrupamento::tokens[linha]
 * @return uint32_t ordem do especialista no token
 * @throws Não lança.
 * @llmdoc Vale para toda entrada gravada por empacotar_entrada_csr.
 */
MK395_MOE_CSR_HD constexpr uint32_t extrair_ordem_csr(uint32_t entrada) {
    return (entrada >> ORDEM_CSR_DESLOCAMENTO) & MASCARA_ORDEM_CSR;
}
#undef MK395_MOE_CSR_HD
constexpr uint32_t TOKENS_POR_LADRILHO_ROTEADOR = 64;
constexpr size_t DESLOCAMENTO_LOGITS_ROTEADOR = 128;
constexpr size_t PASSO_TRABALHO_ROTEADOR = DESLOCAMENTO_LOGITS_ROTEADOR +
    size_t(TOKENS_POR_LADRILHO_ROTEADOR) * ROTEADOS * sizeof(float);

/**
 * Blocos de canais da saída: um contador por token e bloco (ITENS_POR_FAIXA_REDUCAO).
 * @llmdoc A redução soma cada parcela num acumulador F32 por token [M][OCULTO], no começo da área de parcelas, na
 *   ordem do contrato (contador por token e bloco de canais), e a combinação lê só o acumulador.
 */
constexpr uint32_t BLOCOS_ACUMULADOR = ITENS_POR_FAIXA_REDUCAO;

/**
 * Deslocamento, em palavras de 4 bytes a partir do início da área de parcelas, dos contadores do acumulador.
 * @param tokens quantidade de tokens do bloco
 * @return M*OCULTO: os contadores ficam logo depois do acumulador [M][OCULTO]
 * @throws Não lança.
 * @llmdoc constexpr para valer no HOST e na GPU. A área de parcelas tem 11*M*OCULTO palavras, muito mais que o
 *   acumulador mais os contadores.
 */
constexpr size_t deslocamento_contadores_acumulador(uint32_t tokens) {
    return size_t(tokens) * OCULTO;
}

/**
 * Palavras de controle do acumulador: um contador por token e bloco de canais, o bilhete da redução e o bilhete
 * dinâmico da porta.
 * @param tokens quantidade de tokens do bloco
 * @return M*BLOCOS_ACUMULADOR + 2
 * @throws Não lança.
 * @llmdoc Os bilhetes ficam nas últimas palavras; tudo é zerado pela porta/expansão antes da redução da mesma camada.
 */
constexpr size_t palavras_controle_acumulador(uint32_t tokens) {
    return size_t(tokens) * BLOCOS_ACUMULADOR + 2u;
}

/**
 * Bytes da cópia FP16 permutada da entrada do MoE.
 * @param tokens quantidade de tokens do bloco
 * @return M*OCULTO*2, o mesmo tamanho da entrada BF16
 * @throws Não lança.
 * @llmdoc constexpr para valer no HOST e na GPU. A cauda do roteador grava, uma vez por token, a cópia FP16
 *   permutada da entrada BF16 (converter_bloco de cada uint4) no fim da área de parcelas, e a porta/expansão (larga
 *   e pequena) lê a cópia sem converter.
 */
constexpr size_t bytes_ativacao_FP16(uint32_t tokens) {
    return size_t(tokens) * OCULTO * sizeof(uint16_t);
}

/**
 * Deslocamento, em bytes a partir do início da área de parcelas, da cópia FP16 permutada da entrada.
 * @param tokens quantidade de tokens do bloco
 * @return PARCELAS*M*OCULTO*4 − M*OCULTO*2: a cópia ocupa o fim da área de parcelas
 * @throws Não lança.
 * @llmdoc A área de parcelas tem PARCELAS*M*OCULTO palavras F32 (dimensionar). A redução só usa o começo
 *   (acumulador [M][OCULTO] e controle), longe do fim. Entre a cauda do roteador (que grava a cópia) e a
 *   porta (que a lê) só rodam os kernels da CSR, que não tocam as parcelas. O valor é múltiplo de 256 B.
 */
constexpr size_t deslocamento_ativacao_FP16(uint32_t tokens) {
    return size_t(tokens) * PARCELAS * OCULTO * sizeof(float) - bytes_ativacao_FP16(tokens);
}
static_assert((size_t(PARCELAS) * OCULTO * sizeof(float) - OCULTO * sizeof(uint16_t)) % 256 == 0,
    "a cópia FP16 da entrada começa alinhada a 256 B para todo M");
static_assert(OCULTO * sizeof(float) + palavras_controle_acumulador(1) * sizeof(uint32_t) <=
              size_t(PARCELAS) * OCULTO * sizeof(float) - OCULTO * sizeof(uint16_t),
    "por token, acumulador e controle da redução ficam antes da cópia FP16 da entrada");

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

/** Vista emprestada da fronteira posterior à cauda e anterior ao reúso do scratch.
 * @llmdoc Nula por padrão. O executor transmite capacidades reais dos bancos e a
 *   identidade camada/tokens/entrada; o HOST confere antes da CSR sem ler GPU.
 *   Trabalho contém ladrilhos de PASSO_TRABALHO_ROTEADOR bytes, com logits após
 *   DESLOCAMENTO_LOGITS_ROTEADOR. A vista não possui nem prolonga alocações. */
struct VistaFronteiraRoteadorMOE {
    const uint16_t* entrada = nullptr;
    const unsigned char* trabalho = nullptr;
    size_t bytesEntrada = 0, bytesTrabalho = 0;
    uint32_t tokens = 0, camada = 0;
};

/** Resumo de não finitos calculado pela GPU para um vetor do testemunho.
 * @llmdoc Presente0 significa ausente, nunca vetor finito. Com presente1,
 *   primeiroIndice igual a elementos significa nenhum não finito; bits ficam0.
 *   Bits da entrada são BF16 crus nos16bits baixos; logits conservam32bits F32.
 *   O índice mínimo refere-se apenas ao vetor relido na fronteira contratada,
 *   não à ordem física de produção nem aos operandos usados pela aritmética. */
struct ResumoNaoFinitosMOE {
    uint32_t presente, elementos, naoFinitos, primeiroIndice, primeirosBits;
};

/** Registro limitado do primeiro escritor GPU de uma classe de erro de roteamento.
 * @llmdoc Estado0 vazio,1 reivindicado,2 preenchido; o HOST só lê após a cerca
 *   existente. Slot10 representa a porta compartilhada; slotAnterior10 significa
 *   ausência de duplicata no slot escolhido. O slot ofensivo pertence à classe
 *   selecionada; bits preserva todos os erros do token observado, não todo o latch.
 *   Pesos/porta são bits F32 crus, sem recomputação numérica no HOST. CAS não
 *   identifica menor token universal, primeiro produtor físico ou causa a montante. */
struct RegistroRoteamentoInvalidoMOE {
    uint32_t estado, camada, token, slot, bits, bitsSlot, slotAnterior;
    int32_t id;
    uint32_t pesoBits, portaBits, bitsPorta;
    int32_t ids[ESCOLHAS];
    uint32_t pesosBits[ESCOLHAS];
    ResumoNaoFinitosMOE entradaBF16, logitsF32;
};

/** Controle diagnóstico opcional, em banco próprio alinhado antes do Engram.
 * @llmdoc A palavra erro continua na primeira posição. Cada classe reivindica
 *   seu próprio registro por CAS, inclusive quando os dois bits vêm do mesmo token.
 *   Não ocupa padding não contratado do banco legado de4bytes nem altera pesos,
 *   estados ou scratch. A reserva, zeragem e D2H opt-in podem perturbar a execução. */
struct ControleDiagnosticoMOE {
    uint32_t erro;
    RegistroRoteamentoInvalidoMOE primeiroIDRepetido;
    RegistroRoteamentoInvalidoMOE primeiroPesoInvalido;
};
static_assert(sizeof(ControleDiagnosticoMOE) == sizeof(uint32_t) +
    2 * sizeof(RegistroRoteamentoInvalidoMOE), "controle diagnóstico MoE deve preservar os dois payloads completos");

/** Identidade inteira da chamada observada, privada do executor durante o bloco.
 * @llmdoc Chamada é monotônica no dono HOST, nunca reutilizada após falha. Requisição,
 * posição e contexto são os do pedido real; camada3 e tokens limitam a associação.
 * Não representa identidade de despacho físico ou operandos em registradores. */
struct IdentidadeHCMOE {
    uint64_t chamada = 0, requisicao = 0;
    int64_t posicao = 0, contextoAnterior = 0, contextoUltimo = 0;
    uint32_t tokens = 0, camada = 0;
};

/** Resumos de um token antes e depois de HC_CIMA, sem guardar ativações completas.
 * @llmdoc Estado0 ausente,1 somente fronteira anterior,2 payload completo após X.
 * A fronteira anterior sobrescreve o registro inteiro da chamada sem memset da
 * tabela. O publicador posterior exige a mesma identidade e token antes de estado2.
 * Os três vetores são BF16 crus; não certificam operandos dentro de HC_CIMA. */
struct RegistroHCMOE {
    IdentidadeHCMOE identidade{};
    uint32_t token = 0, estado = 0;
    ResumoNaoFinitosMOE normadoBF16{}, baixoBF16{}, entradaBF16{};
};

/** Controle dos modos HC explícitos, preservado como prefixo no modo norma.
 * @llmdoc Rotas conserva o leiaute histórico no início. Os payloads HC são copiados
 * pelo vencedorCAS existente antes de publicar estado2 do testemunho de rota.
 * Não amplia sizeof do controle primeira_rota nem exige HC fora desses modos. */
struct ControleDiagnosticoHCMOE {
    ControleDiagnosticoMOE rotas;
    RegistroHCMOE primeiroIDRepetido, primeiroPesoInvalido;
};
static_assert(offsetof(ControleDiagnosticoHCMOE, rotas) == 0,
    "latch e controle histórico devem começar no mesmo endereço");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(IdentidadeHCMOE) == 48 && sizeof(RegistroHCMOE) == 120 &&
    sizeof(ControleDiagnosticoHCMOE) == 576, "leiaute HC deve ter volume diagnóstico explícito");
constexpr uint32_t TOKENS_MAXIMOS_HC_MOE = 2048;
constexpr uint32_t CAMADA_HC_MOE = 3;

/** Fronteiras por token da norma fundida HC_MoE3, nos modos norma/projeção explícitos.
 * @llmdoc Estado1 certifica apenas payload anterior; estado2 exige também o posterior.
 * Resíduos e normado têm quatro ramos de2560. Inject tem quatro escalares F32,
 * um por ramo; saídaQSA F32[2560] é compartilhada entre ramos e resumida uma vez.
 * Nenhum destes resumos representa registradores originalmente consumidos. */
struct RegistroNormaHCMOE {
    IdentidadeHCMOE identidade{};
    uint32_t token = 0, estado = 0;
    ResumoNaoFinitosMOE residuoAntesF32[dimensoes_modelo::HC_RAMOS]{}, saidaQSAF32{},
        injecaoAntesF32[dimensoes_modelo::HC_RAMOS]{};
    ResumoNaoFinitosMOE residuoDepoisF32[dimensoes_modelo::HC_RAMOS]{}, normadoDepoisBF16[dimensoes_modelo::HC_RAMOS]{};
};

/** Peso F32[4,2560] da norma, resumido uma vez antes da norma por chamada.
 * @llmdoc Estado2 publica os quatro ramos com identidade integral. Não depende
 * do token escolhido no CAS e não duplica a varredura do peso por token. */
struct RegistroPesoNormaHCMOE {
    IdentidadeHCMOE identidade{};
    uint32_t estado = 0;
    ResumoNaoFinitosMOE ramosF32[dimensoes_modelo::HC_RAMOS]{};
};

/** Payload da norma associado ao mesmo vencedorCAS do roteamento e do HC.
 * @llmdoc Conserva o token observado e o peso compartilhado com identidades
 * próprias conferidas. A cópia não cria nova observação temporal do peso. */
struct TestemunhoNormaHCMOE {
    RegistroNormaHCMOE token{};
    RegistroPesoNormaHCMOE peso{};
};

/** Controle da norma, preservado como prefixo no modo projeção QSA.
 * @llmdoc O modo norma amplia a zeragem/D2H a este sizeof, e projeção usa controle
 * próprio maior. As tabelas ficam fora do controle, sem memset por chamada. */
struct ControleDiagnosticoNormaHCMOE {
    ControleDiagnosticoHCMOE HC;
    TestemunhoNormaHCMOE primeiroIDRepetido, primeiroPesoInvalido;
};
static_assert(offsetof(ControleDiagnosticoNormaHCMOE, HC) == 0,
    "prefixo HC deve começar no endereço inicial");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(RegistroNormaHCMOE) == 400 &&
    sizeof(RegistroPesoNormaHCMOE) == 136 &&
    sizeof(TestemunhoNormaHCMOE) == 536 && sizeof(ControleDiagnosticoNormaHCMOE) == 1648,
    "leiautes da norma devem declarar o volume lógico completo");

constexpr uint32_t CABECAS_PROJECAO_QSA_MOE = dimensoes_modelo::ATENCAO_CABECAS_Q;
constexpr uint32_t ELEMENTOS_CABECA_PROJECAO_QSA_MOE = dimensoes_modelo::ATENCAO_DIM_CABECA;
/** @llmdoc Vetores de ELEMENTOS_CABECA_PROJECAO_QSA_MOE elementos na linha de um token da projeção de entrada da QSA,
 *  sem o indexador: Q e porta de cada cabeça Q, K e V de cada cabeça KV, na ordem de
 *  deslocamento_vetor_produtores_QSA (roteamento.h). */
constexpr uint32_t VETORES_PROJECAO_ENTRADA_QSA_MOE =
    2 * dimensoes_modelo::ATENCAO_CABECAS_Q + 2 * dimensoes_modelo::ATENCAO_CABECAS_KV;

/** Entrada BF16 por cabeça após toda a QSA3, anterior à projeção de saída.
 * @llmdoc Estado2 publica todas as24cabeças com identidade/token. Estado0 não
 * significa entrada finita. A fronteira não separa produção QSA de sobrescrita
 * por janelas posteriores e não certifica os operandos originais do GEMM. */
struct RegistroProjecaoQSAHCMOE {
    IdentidadeHCMOE identidade{};
    uint32_t token = 0, estado = 0;
    ResumoNaoFinitosMOE cabecasBF16[CABECAS_PROJECAO_QSA_MOE]{};
};

/** Escala F32[2560] observada uma vez por chamada antes da projeção QSA3.
 * @llmdoc Estado2 publica resumo e identidade próprios. Copiar para os dois
 * vencedoresCAS não cria duas observações; finitude não certifica integridade. */
struct RegistroEscalaProjecaoQSAHCMOE {
    IdentidadeHCMOE identidade{};
    uint32_t estado = 0;
    ResumoNaoFinitosMOE escalaF32{};
};

/** Entrada e escala da projeção associadas ao vencedor histórico da mesma classe.
 * @llmdoc Ambos conservam identidade completa; entrada tem também o token real.
 * PesoINT8 não recebe resumoNF, pois todos os seus padrões representam inteiros. */
struct TestemunhoProjecaoQSAHCMOE {
    RegistroProjecaoQSAHCMOE token{};
    RegistroEscalaProjecaoQSAHCMOE escala{};
};

/** Controle da projeção QSA, também prefixo do modo de publicação local.
 * @llmdoc O modo projeção usa este sizeof; publicação local tem controle próprio
 * maior. Mantém norma/HC/rota no início e os mesmos CAS sem padding dos antigos. */
struct ControleDiagnosticoProjecaoQSAHCMOE {
    ControleDiagnosticoNormaHCMOE norma;
    TestemunhoProjecaoQSAHCMOE primeiroIDRepetido, primeiroPesoInvalido;
};
static_assert(offsetof(ControleDiagnosticoProjecaoQSAHCMOE, norma) == 0,
    "prefixo norma deve começar no endereço inicial");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(RegistroProjecaoQSAHCMOE) == 536 &&
    sizeof(RegistroEscalaProjecaoQSAHCMOE) == 72 &&
    sizeof(TestemunhoProjecaoQSAHCMOE) == 608 && sizeof(ControleDiagnosticoProjecaoQSAHCMOE) == 2864,
    "leiautes da projeção QSA devem declarar o volume diagnóstico integral");

constexpr uint32_t TOKENS_JANELA_PUBLICACAO_QSA_MOE = 64;

/** Publicação BF16 local de uma CTA, após a primitiva da própria cabeça/token.
 * @llmdoc Estado2 publica identidade, janela e resumo completo de256BF16. Não
 * certifica conclusão de outras CTAs ou do kernel. Cada cabeça tem escritor e
 * estado próprios; nenhuma CTA anuncia completude das outras23. */
struct RegistroPublicacaoLocalQSAHCMOE {
    IdentidadeHCMOE identidade{};
    uint32_t tokenGlobal = 0, tokenLocal = 0, inicioJanela = 0, janela = 0;
    uint32_t linhasJanela = 0, cabeca = 0, estado = 0;
    ResumoNaoFinitosMOE publicacaoBF16{};
};

/** As24publicações locais do mesmo token escolhido pelo CAS histórico.
 * @llmdoc Cada cabeça conserva identidade/estado independentes e índice local
 * de dimensão. A cópia posterior não relê fontes mortas nem muda o vencedor. */
struct TestemunhoPublicacaoLocalQSAHCMOE {
    RegistroPublicacaoLocalQSAHCMOE cabecas[CABECAS_PROJECAO_QSA_MOE]{};
};

/** Controle exclusivo do modo publicacao_local_QSA_HC_camada3.
 * @llmdoc Prefixo projeção/norma/HC/rotas permanece no endereço inicial. Somente
 * este modo amplia memset/D2H ao sizeof completo, sem usar padding dos anteriores. */
struct ControleDiagnosticoPublicacaoLocalQSAHCMOE {
    ControleDiagnosticoProjecaoQSAHCMOE projecao;
    TestemunhoPublicacaoLocalQSAHCMOE primeiroIDRepetido, primeiroPesoInvalido;
};
static_assert(offsetof(ControleDiagnosticoPublicacaoLocalQSAHCMOE, projecao) == 0 &&
    sizeof(RegistroPublicacaoLocalQSAHCMOE) == 96,
    "publicação local QSA deve preservar prefixo");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(TestemunhoPublicacaoLocalQSAHCMOE) == 2304 &&
    sizeof(ControleDiagnosticoPublicacaoLocalQSAHCMOE) == 7472,
    "publicação local QSA deve declarar seu volume diagnóstico completo");

constexpr uint32_t PARTES_FONTES_COMBINAR_QSA_MOE = 9;

/** Classes inteiras independentes, sem inferência de causa aritmética.
 * @llmdoc Zero inclui os dois sinais; negativo finito exclui zero e não finitos.
 * Menos infinito de máximo ativo é degenerado, não sentinela de parte inativa. */
enum ClasseFonteF32QSA : uint32_t {
    FONTE_FINITA_QSA = 0, FONTE_NAN_QSA = 1, FONTE_INFINITO_POSITIVO_QSA = 2,
    FONTE_INFINITO_NEGATIVO_QSA = 4, FONTE_ZERO_QSA = 8, FONTE_NEGATIVA_FINITA_QSA = 16
};

/** Resumo de256F32 por bits, sem redução de ponto flutuante.
 * @llmdoc Presente0 é ausência. Primeiro índice igual a elementos e bits0
 * significam nenhuma classe NF somente quando presente1. Gate infinito não
 * implica automaticamente saída inválida. Não certifica cargas originais. */
struct ResumoClassesF32QSAHCMOE {
    uint32_t presente = 0, elementos = 0, quantidadeNaN = 0;
    uint32_t infinitosPositivos = 0, infinitosNegativos = 0, primeiroIndice = 0, primeirosBits = 0;
};

/** Uma parte ativa observada antes e seu peso LDS observado depois.
 * @llmdoc Máximo/denominador conservam bits crus e classes GPU. Numeradores
 * têm256dimensões. Peso é cópia LDS, não recálculo ou certificação de registrador. */
struct RegistroParteFontesQSAHCMOE {
    uint32_t maximoBits = 0, denominadorBits = 0, classeMaximo = 0, classeDenominador = 0;
    ResumoClassesF32QSAHCMOE numeradoresF32{};
    uint32_t pesoLDSBits = 0;
};

/** Bracket próprio de uma cabeça/token, com estados anterior/posterior distintos.
 * @llmdoc Estado0 ausente,1 em preenchimento,2 completo,3 contrato inválido;
 * erroContrato diferente de0 nunca significa vetor finito. Publicação carrega identidade integral e
 * metadados locais. Só partesAtivas têm fonte observada; demais slots zerados
 * são ausentes. ParcelasLDS são as oito somas de wave, nunca denfinal refeito. */
struct RegistroFontesCombinarQSAHCMOE {
    RegistroPublicacaoLocalQSAHCMOE publicacao{};
    uint32_t estadoAnterior = 0, estadoPosterior = 0;
    int32_t contagem = 0;
    uint32_t tiles = 0, partesAtivas = 0, partes = 0, tilesPorParte = 0, erroContrato = 0;
    ResumoClassesF32QSAHCMOE gateF32{};
    RegistroParteFontesQSAHCMOE fontes[PARTES_FONTES_COMBINAR_QSA_MOE]{};
    uint32_t parcelasLDSBits[8]{};
};

/** Vinte e quatro brackets associados ao mesmo vencedorCAS histórico.
 * @llmdoc Cada cabeça mantém seus próprios estados e identidade, sem polling. */
struct TestemunhoFontesCombinarQSAHCMOE {
    RegistroFontesCombinarQSAHCMOE cabecas[CABECAS_PROJECAO_QSA_MOE]{};
};

/** Controle exclusivo do modo fontes_combinar_QSA_HC_camada3, prefixo completo.
 * @llmdoc Conserva publicação/tardio/projeção/norma/HC/rotas. Somente o novo
 * modo amplia reserva, memset e D2H; nenhum controle histórico muda de tamanho. */
struct ControleDiagnosticoFontesCombinarQSAHCMOE {
    ControleDiagnosticoPublicacaoLocalQSAHCMOE publicacao;
    TestemunhoFontesCombinarQSAHCMOE primeiroIDRepetido, primeiroPesoInvalido;
    uint32_t errosContrato = 0;  ///< bits diagnósticos independentes do latch MoE, conferidos após a cerca
};
static_assert(sizeof(ResumoClassesF32QSAHCMOE) == 28 && sizeof(RegistroParteFontesQSAHCMOE) == 48 &&
    sizeof(RegistroFontesCombinarQSAHCMOE) == 624 &&
    offsetof(ControleDiagnosticoFontesCombinarQSAHCMOE, publicacao) == 0,
    "fontes da combinação QSA devem preservar o prefixo");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(TestemunhoFontesCombinarQSAHCMOE) == 14976 &&
    offsetof(RegistroFontesCombinarQSAHCMOE, estadoAnterior) == 96 &&
    offsetof(RegistroFontesCombinarQSAHCMOE, estadoPosterior) == 100 &&
    offsetof(RegistroFontesCombinarQSAHCMOE, gateF32) == 128 &&
    offsetof(RegistroFontesCombinarQSAHCMOE, fontes) == 156 &&
    offsetof(RegistroFontesCombinarQSAHCMOE, parcelasLDSBits) == 588 &&
    offsetof(ControleDiagnosticoFontesCombinarQSAHCMOE, primeiroIDRepetido) == 7472 &&
    offsetof(ControleDiagnosticoFontesCombinarQSAHCMOE, primeiroPesoInvalido) == 22448 &&
    offsetof(ControleDiagnosticoFontesCombinarQSAHCMOE, errosContrato) == 37424 &&
    sizeof(ControleDiagnosticoFontesCombinarQSAHCMOE) == 37432,
    "fontes da combinação QSA devem declarar todos os bytes e preservar o prefixo");

/** P0/P1 de um token da projeção de entrada, sem ativações integrais.
 * @llmdoc Estados próprios0ausente/1em preenchimento/2completo/3inválido;
 * vetores0..23Q,24..47gate,48..49K,50..51V, cada um com256F32. */
struct RegistroProjecaoEntradaQSA {
    IdentidadeHCMOE identidade{};
    uint32_t token = 0, estadoP0 = 0, estadoP1 = 0, erroContrato = 0;
    ResumoNaoFinitosMOE entradaBF16{};
    ResumoClassesF32QSAHCMOE vetores[VETORES_PROJECAO_ENTRADA_QSA_MOE]{};
};
/** Associação dos IDs efetivamente lidos a uma parte, sem reconstruir IDs.
 * @llmdoc Intervalo exclusivo fim; padding referencia ID0 efetivo conferido.
 * Estado3 conserva primeiro índice/valor ofensivo, não certifica finitude. */
struct RegistroIDsParteQSA {
    uint32_t estado = 0, inicio = 0, fim = 0, conferidos = 0, padding = 0;
    uint32_t primeiroIndice = 0;
    int32_t primeiroID = 0;
    uint32_t erroContrato = 0;
};
/** A0 por token com Q preparado e associação às fontes compartilhadas.
 * @llmdoc Índice do banco identifica token; janela/local derivam dele por64.
 * EstadosQ/IDs independentes; fontes K/V são uma observação após preparação. */
struct RegistroEntradaParcialQSA {
    IdentidadeHCMOE identidade{};
    uint32_t token = 0, estadoQ = 0, estadoIDs = 0, erroContrato = 0;
    int32_t contagem = 0;
    ResumoNaoFinitosMOE QBF16[CABECAS_PROJECAO_QSA_MOE]{};
    RegistroIDsParteQSA partes[9]{};
};
/** Publicação observada de uma cabeça/parte da parcial.
 * @llmdoc Estado0 significa parte inativa/ausente; pares são bits crus. */
struct RegistroCabecaParteQSA {
    uint32_t maximoBits = 0, denominadorBits = 0;
    ResumoClassesF32QSAHCMOE numeradoresF32{};
    uint32_t estado = 0;
};
/** A1 por token, após kernel parcial e antes da combinação.
 * @llmdoc A grade numérica original não muda; partes inativas não são lidas. */
struct RegistroSaidaParcialQSA {
    IdentidadeHCMOE identidade{};
    uint32_t token = 0, estado = 0, erroContrato = 0;
    RegistroCabecaParteQSA cabecas[CABECAS_PROJECAO_QSA_MOE][9]{};
};
/** Fonte lógica compartilhada, mapa físico validado antes das leituras.
 * @llmdoc Índice da tabela é posição lógica; resumos0K0,1K1,2V0,3V1.
 * Estado3 preserva página crua sem acessar cache inválido. */
struct RegistroFonteKVQSA {
    uint32_t estado = 0;
    int32_t pagina = 0;
    uint64_t slot = 0;
    uint32_t erroContrato = 0;
    ResumoNaoFinitosMOE vetores[2 * dimensoes_modelo::ATENCAO_CABECAS_KV]{};
};
/** Fontes K/V observadas uma vez depois da preparação global.
 * @llmdoc Identidade compartilhada não equivale à carga original da parcial;
 * não exclui transientes ou outros escritores nas janelas posteriores. */
struct RegistroFontesKVQSA {
    IdentidadeHCMOE identidade{};
    uint32_t estado = 0, erroContrato = 0;
    RegistroFonteKVQSA fontes[2048]{};
};
/** Escalas de Q/gate/K/V compartilhadas, observadas em P0.
 * @llmdoc Mesmos52intervalos da projeção; não certifica integridade dos pesos. */
struct RegistroEscalasEntradaQSA {
    IdentidadeHCMOE identidade{};
    uint32_t estado = 0;
    ResumoClassesF32QSAHCMOE vetores[VETORES_PROJECAO_ENTRADA_QSA_MOE]{};
};
/** Quatro fronteiras do mesmo token escolhido pelo CAS histórico.
 * @llmdoc Não cria CAS nem duplica a observação de fontes/escala compartilhadas. */
struct TestemunhoProdutoresQSA {
    RegistroProjecaoEntradaQSA projecao{};
    RegistroEntradaParcialQSA entrada{};
    RegistroSaidaParcialQSA saida{};
};
/** Controle507 com prefixo499 intacto e bancos compartilhados próprios.
 * @llmdoc Fora p0/M2048 as novas fontes permanecem ausentes após memset do
 * controle; tabelas antigas não são lidas pelo CAS. Erro507 não altera latchMoE. */
struct ControleDiagnosticoProdutoresQSA {
    ControleDiagnosticoFontesCombinarQSAHCMOE fontes;
    TestemunhoProdutoresQSA primeiroIDRepetido, primeiroPesoInvalido;
    RegistroEscalasEntradaQSA escalas{};
    RegistroFontesKVQSA KV{};
    uint32_t escopo = 0, errosContrato = 0;
};
static_assert(offsetof(ControleDiagnosticoProdutoresQSA,fontes) == 0,
    "prefixo fontes deve começar no endereço inicial");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(RegistroProjecaoEntradaQSA) == 1544 && offsetof(RegistroProjecaoEntradaQSA,vetores) == 84 &&
    sizeof(RegistroIDsParteQSA) == 32 && sizeof(RegistroEntradaParcialQSA) == 840 &&
    offsetof(RegistroEntradaParcialQSA,QBF16) == 68 && offsetof(RegistroEntradaParcialQSA,partes) == 548 &&
    sizeof(RegistroCabecaParteQSA) == 40 && sizeof(RegistroSaidaParcialQSA) == 8704 &&
    offsetof(RegistroSaidaParcialQSA,cabecas) == 60 && sizeof(RegistroFonteKVQSA) == 104 &&
    offsetof(RegistroFonteKVQSA,vetores) == 20 && sizeof(RegistroFontesKVQSA) == 213048 &&
    sizeof(RegistroEscalasEntradaQSA) == 1512 && sizeof(TestemunhoProdutoresQSA) == 11088 &&
    offsetof(ControleDiagnosticoProdutoresQSA,primeiroIDRepetido) == 37432 &&
    offsetof(ControleDiagnosticoProdutoresQSA,primeiroPesoInvalido) == 48520 &&
    offsetof(ControleDiagnosticoProdutoresQSA,escalas) == 59608 &&
    offsetof(ControleDiagnosticoProdutoresQSA,KV) == 61120 &&
    offsetof(ControleDiagnosticoProdutoresQSA,escopo) == 274168 &&
    offsetof(ControleDiagnosticoProdutoresQSA,errosContrato) == 274172 &&
    offsetof(RegistroProjecaoEntradaQSA,entradaBF16) == 64 &&
    offsetof(RegistroFontesKVQSA,fontes) == 56 && offsetof(RegistroEscalasEntradaQSA,vetores) == 52 &&
    offsetof(TestemunhoProdutoresQSA,entrada) == 1544 && offsetof(TestemunhoProdutoresQSA,saida) == 2384 &&
    sizeof(ControleDiagnosticoProdutoresQSA) == 274176,"leiaute507 explícito com prefixo499 preservado");
/** Identidade da atenção, distinta dos snapshots históricos do HC_MoE.
 * @llmdoc Origem1/versão516 acompanham todos os campos da mesma chamada507;
 * igualdade não compara padding nem certifica operandos originalmente usados. */
struct IdentidadeHCAtencao {
    IdentidadeHCMOE chamada{};
    uint32_t origem = 0, versao = 0;
};
/** Fontes simultaneamente vivas antes de HC_CIMA da atenção3.
 * @llmdoc Um escritor por token; estado2 é completude, nunca finitude.
 * P0 permanece em seu registro507 separado, sem alterar o stride1544. */
struct RegistroHCAtencao {
    IdentidadeHCAtencao identidade{};
    uint32_t token = 0, estado = 0, erroContrato = 0, reservado = 0;
    ResumoNaoFinitosMOE residuoF32[dimensoes_modelo::HC_RAMOS]{}, normadoBF16[dimensoes_modelo::HC_RAMOS]{}, baixoBF16{},
        injecaoF32[dimensoes_modelo::HC_RAMOS]{};
};
/** Pesos da norma e escalas do HC da atenção, observados uma vez por chamada.
 * @llmdoc EscalaCima percorre10240 canais fisicamente intercalados; não duplica
 * observações por classe nem confunde estes pesos com a norma do HC_MoE. */
struct RegistroPesosHCAtencao {
    IdentidadeHCAtencao identidade{};
    uint32_t estado = 0, erroContrato = 0;
    ResumoNaoFinitosMOE pesoNormaF32[dimensoes_modelo::HC_RAMOS]{}, escalaBaixoF32{}, escalaInjecaoF32{}, escalaCimaF32{};
};
/** Controle516 independente, com prefixo507 binariamente intacto.
 * @llmdoc Os dois payloads são copiados pelos mesmos CAS históricos. O destino
 * HOST é externo e estável; este tipo nunca é incorporado ao ReciboConclusaoMOE. */
struct ControleDiagnosticoHCAtencao {
    ControleDiagnosticoProdutoresQSA produtores;
    RegistroPesosHCAtencao pesosAtencao{};
    RegistroHCAtencao primeiroIDRepetido{}, primeiroPesoInvalido{};
};
constexpr size_t DESLOCAMENTO_TABELA_HC_ATENCAO = 2048 * sizeof(RegistroProjecaoEntradaQSA);
constexpr size_t BYTES_TABELA_HC_ATENCAO = 2048 * sizeof(RegistroHCAtencao);
constexpr size_t BYTES_FAIXA_P0_HC_ATENCAO = DESLOCAMENTO_TABELA_HC_ATENCAO + BYTES_TABELA_HC_ATENCAO;
constexpr size_t BYTES_CONTROLE_HC_ATENCAO_RESERVADOS = ((sizeof(ControleDiagnosticoHCAtencao) + 255) / 256) * 256;
constexpr size_t BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO_RESERVADOS =
    ((sizeof(ControleDiagnosticoHCAtencao) + 5280 + 255) / 256) * 256;
static_assert(sizeof(IdentidadeHCAtencao)==56 && alignof(IdentidadeHCAtencao)==8 &&
    offsetof(IdentidadeHCAtencao,origem)==48 && offsetof(IdentidadeHCAtencao,versao)==52 &&
    sizeof(RegistroHCAtencao)==336 && alignof(RegistroHCAtencao)==8 &&
    offsetof(ControleDiagnosticoHCAtencao,produtores)==0 &&
    DESLOCAMENTO_TABELA_HC_ATENCAO==2048*sizeof(RegistroProjecaoEntradaQSA) &&
    BYTES_TABELA_HC_ATENCAO==2048*sizeof(RegistroHCAtencao) &&
    BYTES_FAIXA_P0_HC_ATENCAO==DESLOCAMENTO_TABELA_HC_ATENCAO+BYTES_TABELA_HC_ATENCAO,
    "leiaute516 e tail explícitos sem alterar prefixo507");
static_assert(dimensoes_modelo::MODELO_ID != 1 || offsetof(ControleDiagnosticoHCAtencao,pesosAtencao)==274176 &&
    offsetof(ControleDiagnosticoHCAtencao,primeiroIDRepetido)==274384 &&
    offsetof(ControleDiagnosticoHCAtencao,primeiroPesoInvalido)==274720 &&
    sizeof(ControleDiagnosticoHCAtencao)==275056,
    "leiaute516 Qwen3.8 preservado");
/** Testemunho dos registradores usados pelo publicadorHCbaixo da atenção3.
 * @llmdoc Estado0ausente/1reivindicado/2preenchido; CAS seleciona primeiroNaN
 * observado, independente dosCASde rota e sem ordenar produtores físicos.
 * Máscara marca presença de finalizadoras no epílogo, nunca quietude. A releitura
 * 0ausente/2válida/3contrato inválido ocorre no kernel516 do mesmo stream, após
 * conferir identidade, base, endereço calculado e capacidade real. Origem1 e
 * versão535 pertencem ao tipo/emissão, sem ampliar a identidadeHCMOE48bytes.
 * Entrada registra chegada de CTAs por ladrilho, não finalização. Finalizadores e
 * contadores são snapshots GPU antesHC_CIMA, inclusive sem testemunhoNaN; não
 * certificam quietude geral nem finitude. O prefixo144bytes permanece intacto.
 * Anteriores e sinais têm escritor único por CTA; partesObservadas agrega os oito
 * trechos por ladrilho. ContadoresFinais são os64valores crus do resumoGPU, não
 * reconstruções HOST. Anterior fora0..7 é evidência preservada, não erro de emissão.
 * ContadoresAposZeragem registra os64valores no kernel535 apósHIPmemset e ANTES
 * do atomic_store0 explícito, seguido da máscara de presença. Valoresaltos são
 * evidência preservada da rotaHIP, não negativo automático do candidato535.
 * Somente publicação535 amplia atenção3/M2048 para p0 e p2048; identidades e
 * snapshots pertencem ao bloco atual, sem ampliar produtores507/P0 históricos.
 * MascaraSentinelas associa um bit por sentinela inteira gravada/relida pela GPU
 * no alvoDISJUNTO anteriores[0..63] antesHIPmemset dos contadoresREAIS. Cada bit é
 * definido por ORsucesso/ANDfalha, sem depender da zeragemHIP do registro.
 * O GEMM sobrescreve anteriores[bloco] por um escritor único em cada uma512CTAs
 * antes de retornar, inclusive CTAs não finalizadoras. A máscara não certifica
 * sentinelas nos contadores reais nem identifica outros escritores. */
struct RegistroPublicacaoHCAtencao {
    IdentidadeHCMOE identidade{};
    uint32_t estado = 0, token = 0, canal = 0, bloco = 0, parteK = 0, fio = 0, via = 0;
    uint32_t antesSILUF32Bits = 0, resultadoF32Bits = 0, publicarBF16Bits = 0;
    uint32_t acumuladorF32Bits = 0, escalaF32Bits = 0;
    uint64_t endereco = 0, baseSaida = 0, mascaraLadrilhos = 0;
    uint32_t estadoReleitura = 0, releituraBF16Bits = 0;
    uint64_t mascaraEntrada = 0;
    uint32_t finalizadoresObservados = 0, contadoresNaoZerados = 0;
    uint32_t anteriores[512]{}, sinais[512]{};
    uint32_t partesObservadas[64]{}, contadoresFinais[64]{};
    uint32_t contadoresAposZeragem[64]{};
    uint64_t mascaraAposZeragem = 0;
    uint64_t mascaraSentinelas = 0;
};
constexpr uint32_t BASE_SENTINELA_CONTADORES_HC = 0xa5c30000u;
constexpr size_t DESLOCAMENTO_PUBLICACAO_HC_ATENCAO = sizeof(ControleDiagnosticoHCAtencao);
constexpr size_t BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO =
    DESLOCAMENTO_PUBLICACAO_HC_ATENCAO + sizeof(RegistroPublicacaoHCAtencao);
static_assert(sizeof(RegistroPublicacaoHCAtencao)==5024 && alignof(RegistroPublicacaoHCAtencao)==8 &&
    BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO<=BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO_RESERVADOS,
    "publicaçãoHCbaixo amplia somente o mesmo banco pré-Engram, com prefixo5016 intacto");
static_assert(dimensoes_modelo::MODELO_ID != 1 ||
    DESLOCAMENTO_PUBLICACAO_HC_ATENCAO==275056 && BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO==280080,
    "leiaute535 Qwen3.8 preservado");
/** Capacidades físicas dos vínculos reais, não inferidas do contexto lógico.
 * @llmdoc O HOST resolve tipos/bytes/endereço do manifesto antes da cadeia;
 * executor confere correspondência com os ponteiros numéricos de camada3. */
struct CapacidadesFisicasProdutoresQSA {
    const uint16_t* cacheK = nullptr;
    const uint16_t* cacheV = nullptr;
    const int32_t* tabela = nullptr;
    uint64_t bytesCacheK = 0, bytesCacheV = 0, bytesTabela = 0;
};
/** Capacidades da arena real admitidas antes dos diagnósticos507.
 * @llmdoc Bytes são das reservas/cursor efetivos, não fallback de forma lógica. */
struct CapacidadesArenaProdutoresQSA {
    uint64_t entrada = 0, escala = 0, projecao = 0, Q = 0;
    uint64_t IDs = 0, contagens = 0, parciaisO = 0, parciaisML = 0;
};

/** Vínculos readonly reais da norma/escalas do HC da atenção3.
 * @llmdoc Resolvidos pelos nomes/tipos/bytes do manifesto; capacidades não são
 * preenchidas com mínimos lógicos. Executor confere os mesmos ponteiros numéricos. */
struct CapacidadesPesosHCAtencao {
    const float* norma = nullptr;
    const float* escalaBaixo = nullptr;
    const float* escalaCima = nullptr;
    uint64_t bytesNorma = 0, bytesEscalaBaixo = 0, bytesEscalaCima = 0;
};

/** Reserva pré-Engram e identidade da chamada; nula fora dos modos HC explícitos.
 * @llmdoc Registros cobre todos os tokens até capacidade, fora da arena por fases.
 * Controle e tabela têm capacidades reais e são disjuntos. Identidade deve ser
 * renovada antes de qualquer submissão; os kernels não confiam em dados antigos.
 * Os modos norma/projeção preenchem tabela da norma, peso compartilhado e controleNorma;
 * somente projeção/publicação local preenchem sua tabela por token e escala compartilhada.
 * Publicação local também preenche tabela por cabeça/token. Todos os testemunhos
 * usam a mesma identidade e os mesmos vencedoresCAS. */
struct VistaHCMOE {
    RegistroHCMOE* registros = nullptr;
    ControleDiagnosticoHCMOE* controle = nullptr;
    size_t bytesRegistros = 0, bytesControle = 0;
    uint32_t capacidade = 0;
    IdentidadeHCMOE identidade{};
    RegistroNormaHCMOE* registrosNorma = nullptr;
    RegistroPesoNormaHCMOE* pesoNorma = nullptr;
    ControleDiagnosticoNormaHCMOE* controleNorma = nullptr;
    size_t bytesRegistrosNorma = 0, bytesPesoNorma = 0;
    RegistroProjecaoQSAHCMOE* registrosProjecaoQSA = nullptr;
    RegistroEscalaProjecaoQSAHCMOE* escalaProjecaoQSA = nullptr;
    ControleDiagnosticoProjecaoQSAHCMOE* controleProjecaoQSA = nullptr;
    size_t bytesRegistrosProjecaoQSA = 0, bytesEscalaProjecaoQSA = 0;
    RegistroPublicacaoLocalQSAHCMOE* registrosPublicacaoLocalQSA = nullptr;
    ControleDiagnosticoPublicacaoLocalQSAHCMOE* controlePublicacaoLocalQSA = nullptr;
    size_t bytesRegistrosPublicacaoLocalQSA = 0;
    RegistroFontesCombinarQSAHCMOE* registrosFontesCombinarQSA = nullptr;
    ControleDiagnosticoFontesCombinarQSAHCMOE* controleFontesCombinarQSA = nullptr;
    size_t bytesRegistrosFontesCombinarQSA = 0;
    ControleDiagnosticoProdutoresQSA* controleProdutoresQSA = nullptr;
    RegistroProjecaoEntradaQSA* registrosProjecaoEntradaQSA = nullptr;
    RegistroEntradaParcialQSA* registrosEntradaParcialQSA = nullptr;
    RegistroSaidaParcialQSA* registrosSaidaParcialQSA = nullptr;
    size_t bytesProjecaoEntradaQSA = 0, bytesEntradaParcialQSA = 0, bytesSaidaParcialQSA = 0;
    CapacidadesFisicasProdutoresQSA capacidadesFisicasQSA{};
    ControleDiagnosticoHCAtencao* controleHCAtencao = nullptr;
    RegistroHCAtencao* registrosHCAtencao = nullptr;  ///< subintervalo da faixaP0, nunca uma12ªalocação
    size_t bytesRegistrosHCAtencao = 0;
    CapacidadesPesosHCAtencao capacidadesPesosHCAtencao{};
    RegistroPublicacaoHCAtencao* publicacaoHCAtencao = nullptr;  ///< somente no opt-in535, dentro da reserva do controle
};
static_assert(sizeof(CapacidadesPesosHCAtencao)==48 && sizeof(VistaHCMOE)==400,
    "vista535 mantém8B emprestados sem ampliar payloads516/507");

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
    ControleDiagnosticoMOE* diagnostico = nullptr;
    uint32_t camadaDiagnostico = 0;  ///< identidade transmitida ao kernel, não inferida pelo HOST
    VistaFronteiraRoteadorMOE fronteiraRoteador{};  ///< ausente nas chamadas legadas sem snapshot contratado
    VistaHCMOE fronteiraHC{};  ///< reserva e identidade explícitas somente nos modos HC/norma
    uint32_t* bilhete_porta = nullptr;  ///< bilhete dinâmico da porta zerado em dispersar_rotas (evita hipMemsetAsync por camada)
};

/**
 * Matrizes de especialistas no leiaute ladrilho F3.
 * @llmdoc Cada ponteiro tem 513 matrizes, gate/up com L8 e down com L4.
 *   Pesos têm 819200 bytes por especialista; escalas E8M0, 51200 bytes (ou bancos comprimidos Delta-E8M0 quando
 *   `escala_delta_e8m0 == true`, com os respectivos tamanhos reais em `bytes_escala_*_delta`).
 */
struct Bancos {
    const uint8_t* porta;
    const uint8_t* escala_porta;
    const uint8_t* expansao;
    const uint8_t* escala_expansao;
    const uint8_t* reducao;
    const uint8_t* escala_reducao;
    bool escala_delta_e8m0 = false;
    uint32_t bytes_escala_porta_delta = 0;
    uint32_t bytes_escala_expansao_delta = 0;
    uint32_t bytes_escala_reducao_delta = 0;
};

/**
 * Áreas aritméticas.
 * @llmdoc intermediario é FP16 permutado [11M][640]; parcelas é F32 [11M][2560];
 *   saida é F32 natural [M][2560]. BF16 de saída pertence ao próximo operador.
 *   acumulador é o acumulador F32 [M][2560] da redução (candidata K12b): os lançadores de ligacao.h o escolhem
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
        throw std::invalid_argument("MoE grande: quantidade de tokens fora de 1..32768");
    const size_t linhas = size_t(tokens) * PARCELAS;
    const uint32_t grupos = (tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
    return {grupos, uint32_t((linhas + TOKENS_POR_FAIXA - 1) / TOKENS_POR_FAIXA + ESPECIALISTAS - 1),
            size_t(grupos) * ESPECIALISTAS, linhas, linhas * INTERMEDIARIO,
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
        throw std::invalid_argument("MoE grande: segmento da CSR fora de múltiplos de 128 tokens");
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
