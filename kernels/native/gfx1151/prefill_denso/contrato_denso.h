/**
 * Contratos e planejamento dos GEMMs densos/HC de bloco grande do porte Windows 395.
 *
 * Responsabilidades:
 * - fixar os formatos INT8 por canal, ativações BF16 e epílogos de produção;
 * - selecionar variantes sem ablações e dimensionar grade, parciais e contadores;
 * - escolher a ordem da grade (grupoM) que lê da DRAM uma vez os pesos maiores que o MALL;
 * - recusar formas inválidas antes de qualquer lançamento ou alocação GPU;
 * - transportar os campos do testemunho535, que o lançador recusa por exceção desde
 *   que o HC baixo deixou a geometria 32x336 observada por ele;
 * - transportar seleção explícita da zeragem GPU do HC baixo da atenção3/M2048;
 * - distinguir as representações privadas F32 de GDN e QSA sem mudar os modos lineares;
 * - transportar o campo linhasInvertidas, com que o HC baixo do misturador HC do MoE e o HC baixo do misturador HC
 *   da atenção percorrem as linhas de ladrilho do último token para o primeiro;
 * - separar a última linha incompleta de ladrilhos de 128 tokens (resto de 1 a 64 tokens, como a cauda M1856) para
 *   ladrilhos de 64 tokens num segundo lançamento;
 * - escolher o ladrilho de 128 tokens do HC baixo no lugar do de 64 quando o bloco tem pelo menos 128 tokens, com
 *   as mesmas partes S8;
 * - admitir as projeções blocadas e o ladrilho N256 em todo bloco de m >= 256 múltiplo de 256;
 * - dizer quantas linhas de uma faixa da entrada GDN blocada vão ao ladrilho de 128 tokens, também nos blocos
 *   diferentes de 2048 linhas (candidata K2b, linhas_principais_entrada_GDN_faixa).
 *
 * @package megakernel.native.gfx1151.prefill_denso
 * @llmdoc Cabeçalho C++ puro para o executor F2: não inclui HIP, carregador de pesos,
 *   infraestrutura de bancada nem referência numérica. Os bancos pertencem ao chamador.
 *   F32_GDN_BLOCADA identifica somente uma representação privada do prefill integral:
 *   o lançador reutiliza o contrato F32, e produtor e leitor preservam o banco sem padding.
 *   F32_QSA_BLOCADA identifica somente a transposição local de Q/K no prefill QSA
 *   integral M2048/M1856/N13952/K2560; gates, V, IQ e raw conservam posições lineares.
 *   A ordem invertida das linhas do HC baixo (HC_MoE e HC_atencao) só muda qual CTA calcula cada ladrilho:
 *   operandos, ordem FP, split-K e escritores por elemento são os mesmos. Ela existe porque a combinação fundida
 *   grava o normado em ordem crescente de token e o HC cima o relê em ordem crescente; com 41,9 MB de normado
 *   contra 32 MB de MALL, o HC baixo invertido começa pelo que a combinação acabou de gravar e termina onde o HC
 *   cima começa. O HC cima e o misturador final seguem em ordem crescente.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "../dimensoes_modelo.h"
#include "../f4_moe_grande/interface.h"

namespace megakernel::prefill_denso {

/** Epílogos da cadeia densa; valores próprios, distintos do enum da bancada.
 * @llmdoc Os modos existentes conservam sua numeração; os dois modos privados alteram somente transporte. */
enum class ModoSaidaDensa : uint32_t { F32, BF16, HC_BAIXO, HC_CIMA, F32_GDN_BLOCADA, F32_QSA_BLOCADA };

/** Dados de um lançamento; todos os ponteiros referem-se a bancos distintos da GPU. */
struct ParametrosDensos {
    const int8_t* peso = nullptr;       ///< INT8 [N][K], com alinhamento de 16 bytes.
    const float* escala = nullptr;      ///< F32 [N], imutável durante a execução.
    const uint16_t* x = nullptr;        ///< BF16 [M][K], com alinhamento de 16 bytes.
    int m = 0, n = 0, k = 0;
    float* saidaF32 = nullptr;          ///< F32 [M][N] ou logits do HC baixo [M][4].
    uint16_t* saidaBF16 = nullptr;      ///< BF16 [M][N], HC baixo [M][320] ou cima [M][2560].
    const uint16_t* normado = nullptr;  ///< HC cima: BF16 [M][4][2560], ordem de ramo original.
    float* parciais = nullptr;          ///< F32 [ladrilho][S][threads * FM * FN * 8].
    uint32_t* contadores = nullptr;     ///< Um por ladrilho M,N; zerados pelo lançador.
    int passoSaidaF32 = 0;              ///< Preenchido pelo lançador: Ntotal ou passoY da faixa.
    int grupoM = 1;                     ///< Preenchido pelo lançador: linhas de ladrilho por grupo da grade (PlanoDenso::grupoM).
    moe_grande::RegistroPublicacaoHCAtencao* publicacaoHCAtencao = nullptr;  ///< opt-in535: recusado pelo lançador
    moe_grande::IdentidadeHCMOE identidadePublicacao{};                      ///< opt-in535: recusado pelo lançador
    uint64_t bytesSaidaPublicacao = 0;   ///< opt-in535: recusado pelo lançador
    bool inicializarContadoresHC = false;  ///< seleção do chamador, independente do diagnóstico; os executores nunca a ligam (contadores_HC_atencao_sem_reinicio)
    bool linhasInvertidas = false;  ///< HC baixo/cima: linha de ladrilho percorrida do último token ao primeiro (HC baixo do HC_MoE e do HC_atencao)
    const uint8_t* pesoMXFP4 = nullptr;   ///< U8_MXFP4_DENSA ladrilhado N16×K32 [N/16][K/32][16][16 B], alinhado a 16 B (nulo no INT8).
    const uint8_t* escalaE8M0 = nullptr;  ///< E8M0_DENSA ladrilhada N16×K32 [N/16][K/32][16 B], imutável durante a execução (nulo no INT8).
    const int8_t* pesoAB = nullptr;       ///< INT8 [linhasAB][K] para portas GDN b|a em modo sem_ab (nulo nos demais).
    const float* escalaAB = nullptr;      ///< F32 [linhasAB] das portas GDN b|a em modo sem_ab (nulo nos demais).
    int inicioAB = 0;                     ///< Primeira coluna de saída (GDN_LINHA_PORTAS) sobrescrita por pesoAB.
    int linhasAB = 0;                     ///< Quantidade de colunas (2 * GDN_CABECAS_V) sobrescritas por pesoAB.
};

/** Plano sem ponteiros, consumível pelo orçamento do executor antes de reservar bancos. */
struct PlanoDenso {
    ModoSaidaDensa modo;
    int m, n, k;
    int linhasLadrilho, colunasLadrilho, passoK, fragmentosN, partesK, unidadeK, grupoM;
    uint32_t threads, ladrilhos, blocos;
    uint64_t bytesParciais, bytesContadores;
};

/**
 * Reconhece as projeções densas W8A16 dos bancos atuais de produção para o modelo compilado.
 *
 * @param n linhas de peso.
 * @param k colunas de peso.
 * @return Verdadeiro para GDN, QSA e PLE; HC tem validação própria por epílogo.
 * @throws Não lança.
 * @llmdoc Formas derivadas integralmente de dimensoes_modelo::* (compatível com Qwen3.8 e Qwen4),
 *   sem peso pré-transformado adicional.
 */
inline bool forma_densa_existente(int n, int k) {
    return ((n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) ||
             n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) ||
             n == int(dimensoes_modelo::HC_LARGURA)) &&
            k == int(dimensoes_modelo::OCULTO)) ||
           (n == int(dimensoes_modelo::OCULTO) &&
            (k == int(dimensoes_modelo::SAIDA_MISTURADOR) ||
             k == int(dimensoes_modelo::GDN_DIM_V) ||
             k == int(dimensoes_modelo::ATENCAO_DIM) ||
             k == int(dimensoes_modelo::OCULTO)));
}

/**
 * Informa se m é elegível às projeções blocadas e ao ladrilho N256.
 * @param m tokens do bloco.
 * @return Verdadeiro para m == 2048 e para todo m >= 256 múltiplo de 256.
 * @throws Não lança.
 * @llmdoc Admite projecaoGDNBlocada, projecaoQSABlocada e saidaQSAN256 (A3.1). Todos os ladrilhos envolvidos têm
 *   altura BM = 128, logo todo m múltiplo de 256 fecha em número inteiro par de linhas de ladrilho sem cauda
 *   parcial, preservando δ = 0.
 */
constexpr bool bloco_m_elegivel_mod256(int m) {
    return m == 2048 || (m >= 256 && (m % 256 == 0));
}

/** Linhas de ladrilho de 128 tokens percorridas por coluna de peso antes da próxima coluna.
 * @llmdoc Com 80 CTAs residentes (quatro por WGP), oito linhas dão dez colunas de peso
 *   por rodada: cada fatia de peso é dividida por oito CTAs e cada fatia de ativação
 *   por dez no L2. Faltas no L2 por camada do in_proj GDN M2048 [E]: ativação
 *   1,35 GB*8/80 + peso 42 MB*16/8 = 219 MB (16 linhas: 312 MB; ordem natural: ~690 MB,
 *   675 MB de peso vindo da DRAM). O grupo de ativação ocupa 8*128*K*2 bytes (5,2 MB
 *   com K2560) e fica no MALL de 32 MB enquanto as colunas passam. */
constexpr int GRUPO_M_DENSO = 8;

/** Bytes de peso INT8 a partir dos quais a grade agrupa linhas de M por coluna de N.
 * @llmdoc Abaixo disso (out_proj 15,7 MB, densa 2560x2560 6,5 MB) o peso inteiro
 *   permanece no MALL entre linhas de M e a ordem natural relê a ativação menos vezes. */
constexpr uint64_t LIMIAR_PESO_GRUPO_M_DENSO = 20ull << 20;

/**
 * Escolhe as linhas de token do ladrilho do HC baixo para um bloco.
 * @param m tokens do bloco.
 * @return 128 quando m >= 128; 64 em blocos menores que 128 tokens.
 * @throws Não lança; o planejador valida m antes.
 * @llmdoc O ladrilho de onda continua 32x48 (FM2, FN3), as fronteiras S8 de K128, a ordem dos
 *   WMMA em K e a soma p0+...+p7 também; só muda quantas ondas dividem o mesmo peso convertido
 *   na LDS (14 no 64x336, 28 no 128x336). Com m >= 128 (inclusive caudas como M = 1841), 128x336
 *   corta pela metade as leituras e conversões do peso INT8 324x10240 preservando δ = 0.
 *   No M2048 o lançador separa a última linha de ladrilho (tokens 1920..2047) num lançamento 64x336
 *   (lancar_densa); as duas instâncias mantêm o ladrilho de onda, as fronteiras S8 e a soma p0+...+p7.
 */
constexpr int linhas_ladrilho_HC_baixo(int m) {
    return m >= 128 ? 128 : 64;
}

/**
 * Planeja um GEMM de bloco, inclusive seus bancos temporários exatos.
 *
 * @param modo epílogo requerido pelo consumidor.
 * @param m tokens do bloco, de 1 a 32768.
 * @param n linhas de peso.
 * @param k dimensão reduzida.
 * @return Plano para as variantes instanciadas em lancador_denso.h.
 * @throws std::invalid_argument Forma, epílogo ou quantidade de tokens inválidos.
 * @llmdoc HC baixo conserva S8/U4 da primitiva de produção, com o ladrilho de tokens de
 *   linhas_ladrilho_HC_baixo (128x336 com m >= 128, 64x336 abaixo) e a mesma ordem FP32 por
 *   elemento (p0+...+p7). HC cima usa quarteto na lane, 128x128x32, S1 e grupoM1.
 *   F32/BF16 usam K32, exceto K=6144 (out_proj GDN e o_proj QSA), que usa K64: o
 *   K32 desses dois rodou 3,2–3,8 ms por camada contra 2,4–3,0 ms com K64 no RGP do
 *   prefill (capturas 611 × 599), apesar das oito ondas por SIMD. A cadeia de WMMA de
 *   cada acumulador percorre K de 16 em 16 na mesma ordem com qualquer passo, então
 *   os bits publicados são os mesmos nos dois passos.
 *   Peso acima de LIMIAR_PESO_GRUPO_M_DENSO (in_proj GDN 42 MB, QSA 35,7 MB, chave
 *   PLE 26,2 MB) recebe grupoM8: as CTAs residentes dividem poucas colunas de peso
 *   e o peso sai da DRAM uma vez por grupo de oito linhas, em vez de uma vez por linha de M.
 *   Não há seleção adaptativa por tempo nem inferência de ganho pelo planejamento.
 *   No HC baixo M2048 o ladrilho 128x336 dá 896 threads, 16 ladrilhos e 128 blocos;
 *   bytesParciais sai da mesma fórmula abaixo e bytesContadores reserva 17 contadores (15 usados pelo principal
 *   128x336 e 2 usados pela última linha dividida em dois ladrilhos 64x336, disjuntos sem barreira intermediária).
 */
inline PlanoDenso planejar_densa(ModoSaidaDensa modo, int m, int n, int k) {
    if (m < 1 || m > 32768) throw std::invalid_argument("bloco denso fora de 1..32768 tokens");
    PlanoDenso p{modo, m, n, k, 128, 128, 32, 4, 1, 128, 1, 0, 0, 0, 0, 0};
    switch (modo) {
    case ModoSaidaDensa::F32:
    case ModoSaidaDensa::BF16:
        if (!forma_densa_existente(n, k)) throw std::invalid_argument("forma densa sem contrato de produção");
        if (k == int(dimensoes_modelo::SAIDA_MISTURADOR) || k == int(dimensoes_modelo::GDN_DIM_V) ||
            k == int(dimensoes_modelo::ATENCAO_DIM)) p.passoK = 64;
        if (uint64_t(n) * uint64_t(k) > LIMIAR_PESO_GRUPO_M_DENSO) p.grupoM = GRUPO_M_DENSO;
        break;
    case ModoSaidaDensa::HC_BAIXO:
        if ((n != int(dimensoes_modelo::HC_LINHAS_BAIXO) && n != int(dimensoes_modelo::HC_POSTO)) ||
            k != int(dimensoes_modelo::HC_LARGURA))
            throw std::invalid_argument("HC baixo exige N = HC_LINHAS_BAIXO ou HC_POSTO e K = HC_LARGURA");
        p.linhasLadrilho = linhas_ladrilho_HC_baixo(m);
        p.colunasLadrilho = ((int(dimensoes_modelo::HC_LINHAS_BAIXO) + 47) / 48) * 48;
        p.fragmentosN = 3;
        p.partesK = 8;
        break;
    case ModoSaidaDensa::HC_CIMA:
        if (n != int(dimensoes_modelo::HC_LARGURA) || k != int(dimensoes_modelo::HC_POSTO))
            throw std::invalid_argument("HC cima exige N = HC_LARGURA e K = HC_POSTO");
        break;
    default: throw std::invalid_argument("epílogo denso desconhecido");
    }
    const uint64_t linhas = uint64_t((m + p.linhasLadrilho - 1) / p.linhasLadrilho);
    const uint64_t colunas = uint64_t((n + p.colunasLadrilho - 1) / p.colunasLadrilho);
    p.threads = uint32_t(32 * (p.linhasLadrilho / 32) * (p.colunasLadrilho / (16 * p.fragmentosN)));
    p.ladrilhos = uint32_t(linhas * colunas);
    p.blocos = p.ladrilhos * uint32_t(p.partesK);
    if (p.partesK > 1) {
        const uint64_t valoresPorThread = uint64_t(2 * p.fragmentosN * 8);
        p.bytesParciais = uint64_t(p.ladrilhos) * uint64_t(p.partesK) * p.threads * valoresPorThread * sizeof(float);
        const uint64_t contadoresExtrasHC = (modo == ModoSaidaDensa::HC_BAIXO && m == 2048) ? 1ull : 0ull;
        p.bytesContadores = (uint64_t(p.ladrilhos) + contadoresExtrasHC) * sizeof(uint32_t);
    }
    return p;
}

/**
 * Planeja uma faixa de canais de uma projeção FP32 sem alterar o formato dos bancos.
 * @param m tokens do bloco.
 * @param n canais totais do banco de peso e de saída.
 * @param k colunas da ativação.
 * @param inicioN primeiro canal produzido pela GPU.
 * @param quantidadeN canais produzidos pela GPU, pelo menos um.
 * @return Plano da faixa; não requer área temporária.
 * @throws std::invalid_argument Forma ou intervalo inválidos.
 * @llmdoc A saída conserva passo Ntotal; o lançador desloca peso, escala e saída
 *   para inicioN. Uma faixa vazia deve ser omitida pelo orquestrador, não lançada.
 */
inline PlanoDenso planejar_faixa_densa(int m, int n, int k, int inicioN, int quantidadeN) {
    PlanoDenso p = planejar_densa(ModoSaidaDensa::F32, m, n, k);
    if (inicioN < 0 || quantidadeN < 1 || inicioN > n || quantidadeN > n - inicioN)
        throw std::invalid_argument("faixa densa fora dos canais do banco");
    p.n = quantidadeN;
    const uint32_t linhas = uint32_t((m + p.linhasLadrilho - 1) / p.linhasLadrilho);
    const uint32_t colunas = uint32_t((quantidadeN + p.colunasLadrilho - 1) / p.colunasLadrilho);
    p.ladrilhos = linhas * colunas;
    p.blocos = p.ladrilhos;
    return p;
}

/** Tokens do ladrilho da cauda separada do lançamento principal de 128 tokens.
 * @llmdoc Metade do ladrilho de 128: o resto M1856 = 14*128 + 64 enche exatamente uma linha. */
constexpr int LINHAS_CAUDA_DENSA = 64;

/**
 * Decide quantos tokens o lançamento principal de 128 tokens cobre quando a cauda é separada.
 * @param modo epílogo pedido ao lançador, inclusive as representações blocadas.
 * @param m tokens do bloco.
 * @return m quando a cauda fica no lançamento único; senão o maior múltiplo de 128 abaixo de m.
 * @throws Não lança.
 * @llmdoc Só separa em F32, BF16, HC cima e nas blocadas GDN/QSA,
 *   com pelo menos uma linha completa e resto de 1 a 64 tokens. O HC baixo usa ladrilho de 128 em m >= 128 (com a
 *   última linha 64x336 no M2048) e de 64 abaixo disso.
 *   O principal termina num múltiplo de 128, portanto de 16: nenhum grupo de 16 tokens das
 *   bijeções blocadas atravessa a fronteira, e as guardas da cauda valem sobre os mesmos grupos.
 */
inline int linhas_principais_cauda_densa(ModoSaidaDensa modo, int m) {
    const bool modoAdmitido = modo == ModoSaidaDensa::F32 || modo == ModoSaidaDensa::BF16 ||
        modo == ModoSaidaDensa::HC_CIMA || modo == ModoSaidaDensa::F32_GDN_BLOCADA ||
        modo == ModoSaidaDensa::F32_QSA_BLOCADA;
    const int resto = m % 128;
    if (modoAdmitido && m > 128 && resto >= 1 && resto <= LINHAS_CAUDA_DENSA) return m - resto;
    return m;
}

/**
 * Confere uma faixa de linhas da entrada GDN blocada e diz quantas dela vão ao ladrilho de 128 tokens (candidata K2b).
 * @param linhasBloco linhas do bloco inteiro (m da entrada GDN), de 256 a 2048.
 * @param inicioM primeira linha da faixa, múltipla de 128.
 * @param quantidadeM linhas da faixa, pelo menos 128; múltipla de 128, salvo se a faixa termina no fim do bloco.
 * @return linhas da faixa cobertas pelo lançamento principal; o resto (1 a 64 linhas) vai à cauda 64x128.
 * @throws std::invalid_argument bloco ou faixa fora desse contrato.
 * @llmdoc Mesma regra de lancar_densa sobre o bloco inteiro (linhas_principais_cauda_densa no modo F32_GDN_BLOCADA),
 *   aplicada à faixa. Como inicioM é múltiplo de 128, a faixa tem o mesmo resto módulo 128 que o bloco quando termina
 *   no fim dele, e com quantidadeM >= 128 o principal da faixa termina na mesma linha global que o da rota inteira:
 *   cada linha cai no mesmo ladrilho (mesma instância, mesmas fronteiras de 128 e de 16 da bijeção blocada).
 *   Candidata K2b: os executores (executor_prefill.h e executor_prefill_M8B.h) dividem a entrada GDN blocada em
 *   qualquer bloco do recorte dos extremos fundidos (m >= 256, como a cauda M = 1841 do 8k), com a primeira metade de
 *   metade_sobreposicao_saida_gdn(m) linhas (896 no M1841, não m/2), e lancar_densa_entrada_GDN_linhas aceita a
 *   última faixa do bloco com quantidade não múltipla de 128, lançando a cauda de 1 a 64 linhas no ladrilho 64x128 da
 *   rota inteira, sem barreira. Antes a divisão só valia em M2048.
 */
inline int linhas_principais_entrada_GDN_faixa(int linhasBloco, int inicioM, int quantidadeM) {
    const bool terminaNoFim = inicioM >= 0 && quantidadeM >= 0 && inicioM + quantidadeM == linhasBloco;
    if (linhasBloco < 256 || linhasBloco > 2048 || inicioM < 0 || quantidadeM < 128 || inicioM % 128 ||
        (quantidadeM % 128 && !terminaNoFim) || inicioM > linhasBloco - quantidadeM)
        throw std::invalid_argument("faixa de linhas da entrada GDN fora do contrato");
    return linhas_principais_cauda_densa(ModoSaidaDensa::F32_GDN_BLOCADA, quantidadeM);
}

/**
 * Planeja o lançamento da cauda com ladrilho de 64 tokens e as demais dimensões do principal.
 * @param modo epílogo de contrato (F32 para as blocadas), validado por planejar_densa.
 * @param linhas tokens da cauda, de 1 a 64.
 * @param n linhas de peso.
 * @param k dimensão reduzida.
 * @return Plano com ladrilho 64x128, quatro ondas, grupoM1 e uma linha de ladrilhos.
 * @throws std::invalid_argument Forma sem contrato ou cauda fora de 1..64 tokens.
 * @llmdoc Conserva passoK, fragmentosN, partesK e as escalas do principal; não pede scratch.
 */
inline PlanoDenso planejar_cauda_densa(ModoSaidaDensa modo, int linhas, int n, int k) {
    if (linhas < 1 || linhas > LINHAS_CAUDA_DENSA) throw std::invalid_argument("cauda densa fora de 1..64 tokens");
    PlanoDenso p = planejar_densa(modo, linhas, n, k);
    if (p.partesK != 1 || p.colunasLadrilho != 128 || p.fragmentosN != 4)
        throw std::invalid_argument("cauda densa só substitui ladrilhos 128x128 S1");
    p.linhasLadrilho = LINHAS_CAUDA_DENSA;
    p.grupoM = 1;
    p.threads = uint32_t(32 * (p.linhasLadrilho / 32) * (p.colunasLadrilho / (16 * p.fragmentosN)));
    p.ladrilhos = uint32_t((n + p.colunasLadrilho - 1) / p.colunasLadrilho);
    p.blocos = p.ladrilhos;
    return p;
}

/**
 * Confere presença, alinhamento e capacidades dos bancos de um lançamento.
 *
 * @param dados parâmetros a lançar (INT8 por canal ou MXFP4 denso com escala E8M0).
 * @param modo epílogo contratado.
 * @param capacidadeParciais bytes reservados para dados.parciais.
 * @param capacidadeContadores bytes reservados para dados.contadores.
 * @return Plano validado, sem ler memória apontada pelos bancos.
 * @throws std::invalid_argument Ponteiro, alinhamento, forma MXFP4 ou capacidade inválidos.
 * @llmdoc O executor valida a extensão dos demais bancos no seu próprio manifesto;
 *   esta fronteira impede scratch insuficiente e bancos obrigatórios ausentes.
 *   Quando dados.pesoMXFP4 não é nulo, exige escalaE8M0 não nula, alinhamento de 16 B em pesoMXFP4 e x,
 *   n múltiplo de 16, k múltiplo de 32, S == 1 e modo F32 (incluindo F32_GDN_BLOCADA validado sob o contrato F32);
 *   quando dados.pesoAB também está presente, exige inicioAB > 0 múltiplo de 16, linhasAB > 0,
 *   inicioAB + linhasAB == n e k múltiplo de 256.
 */
inline PlanoDenso validar_densa(const ParametrosDensos& dados, ModoSaidaDensa modo,
                               uint64_t capacidadeParciais, uint64_t capacidadeContadores) {
    const PlanoDenso p = planejar_densa(modo, dados.m, dados.n, dados.k);
    if (dados.pesoMXFP4) {
        if (!dados.escalaE8M0 || !dados.x ||
            ((reinterpret_cast<uintptr_t>(dados.pesoMXFP4) | reinterpret_cast<uintptr_t>(dados.x)) & 15u) ||
            (dados.n % 16 != 0) || (dados.k % 32 != 0) || p.partesK != 1 ||
            (modo != ModoSaidaDensa::F32 && modo != ModoSaidaDensa::F32_GDN_BLOCADA))
            throw std::invalid_argument("entrada densa MXFP4 ausente, desalinhada ou fora do contrato S1/F32/N16");
        if (dados.pesoAB) {
            if (!dados.escalaAB || (reinterpret_cast<uintptr_t>(dados.pesoAB) & 15u) ||
                (reinterpret_cast<uintptr_t>(dados.escalaAB) & 3u) || dados.linhasAB <= 0 ||
                dados.inicioAB <= 0 || (dados.inicioAB % 16 != 0) ||
                dados.inicioAB + dados.linhasAB != dados.n || (dados.k % 256 != 0))
                throw std::invalid_argument("cauda INT8 de portas b/a inválida no lançamento MXFP4");
        } else if (dados.escalaAB) {
            throw std::invalid_argument("escalaAB sem pesoAB no lançamento MXFP4");
        }
    } else {
        if (dados.escalaE8M0 || dados.pesoAB || dados.escalaAB || !dados.peso || !dados.escala || !dados.x ||
            ((reinterpret_cast<uintptr_t>(dados.peso) | reinterpret_cast<uintptr_t>(dados.x)) & 15u) ||
            (reinterpret_cast<uintptr_t>(dados.escala) & 3u))
            throw std::invalid_argument("entrada densa ausente ou desalinhada");
    }
    if ((modo == ModoSaidaDensa::F32 || (modo == ModoSaidaDensa::HC_BAIXO && dados.n == int(dimensoes_modelo::HC_LINHAS_BAIXO))) &&
        (!dados.saidaF32 || (reinterpret_cast<uintptr_t>(dados.saidaF32) & 3u)))
        throw std::invalid_argument("saída F32 densa ausente ou desalinhada");
    if (modo != ModoSaidaDensa::F32 &&
        (!dados.saidaBF16 || (reinterpret_cast<uintptr_t>(dados.saidaBF16) & 1u)))
        throw std::invalid_argument("saída BF16 densa ausente ou desalinhada");
    if (modo == ModoSaidaDensa::HC_CIMA &&
        (!dados.normado || (reinterpret_cast<uintptr_t>(dados.normado) & 1u)))
        throw std::invalid_argument("normado do HC cima ausente ou desalinhado");
    if (p.bytesParciais && (!dados.parciais || (reinterpret_cast<uintptr_t>(dados.parciais) & 15u) ||
        capacidadeParciais < p.bytesParciais || !dados.contadores ||
        (reinterpret_cast<uintptr_t>(dados.contadores) & 3u) || capacidadeContadores < p.bytesContadores))
        throw std::invalid_argument("área temporária densa ausente, desalinhada ou insuficiente");
    return p;
}

/** Cabeça do prompt: trabalho M1, independentemente da quantidade de tokens do bloco. */
struct PlanoCabecaPrompt {
    int tokens;
    uint32_t blocos;
    uint64_t bytesParciais, bytesContador, bytesSaida;
};

/**
 * Dimensiona a cabeça somente da última posição válida de um prompt.
 * @param tokens tokens do bloco, de 1 a 32768.
 * @param blocos blocos escolhidos pelo chamador para o GEMV de vocabulário.
 * @return Trabalho de argmax M1: oito bytes por bloco e um contador de quatro bytes.
 * @throws std::invalid_argument Quantidade de tokens ou de blocos inválida.
 * @llmdoc O núcleo existente usa K2560 e V248320; não reserva logits M*V nem
 *   multiplica a cabeça pelo número de posições do prefill.
 */
inline PlanoCabecaPrompt planejar_cabeca_prompt(int tokens, uint32_t blocos) {
    if (tokens < 1 || tokens > 32768 || blocos < 1 || blocos > 4096)
        throw std::invalid_argument("forma da cabeça final do prompt inválida");
    return PlanoCabecaPrompt{tokens, blocos, uint64_t(blocos) * 8, 4, 8};
}

}  // namespace megakernel::prefill_denso
