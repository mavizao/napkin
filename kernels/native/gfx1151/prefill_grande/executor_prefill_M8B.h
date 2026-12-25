/**
 * Executor HIP do prefill M8B: laço invertido (camada por fora, sub-bloco de 2048 por dentro) com o MoE de N linhas.
 *
 * Responsabilidades:
 * - rodar, por camada, os passos dos K sub-blocos (combinação da camada anterior + corpo da camada até o HC do MoE,
 *   que grava a fatia do sub-bloco na entrada do MoE de N linhas) e depois um único MoE de N linhas;
 * - reproduzir em cada sub-bloco, com a posição e as linhas dele, todos os recortes de fusão da produção (entrada
 *   normada, combinação dentro da PLE, reúso da projeção aos pares, resíduo da atenção adiado e resíduo da entrada em
 *   ramo único; e, para m >= 256, projeção blocada, entrada GDN dividida, extremos GDN e o_proj QSA N256);
 * - rodar o MoE de N linhas com a CSR por segmentos de 2048 tokens (na camada 0, acumulando
 *   direto na saída); nos modelos com a
 *   propriedade propriedades_modelo::MOE_M8C, blocos acima de 4096 tokens usam a CSR única;
 * - publicar o Engram de cada sub-bloco na ordem da produção (logo antes da PLE do sub-bloco) e somar os recibos;
 * - avançar o controle GDN de cada camada uma vez por sub-bloco, e outra na guarda do prefixo dentro do último, e
 *   devolver o resíduo final de N linhas;
 * - deixar no banco do prefixo os estados de cada camada na guarda perto do fim do prompt e, na linha que passa pela última
 *   fronteira de 2048 dele, também os do começo do último sub-bloco;
 * - dividir a entrada GDN também no sub-bloco da cauda (por exemplo M1841), pelo corte
 *   metade_sobreposicao_saida_gdn(m);
 * - passar a entrada multimodal da requisição (ConfiguracaoPrefill::multimodal) à entrada de cada sub-bloco e à
 *   preparação QSA, com a chamada inteira dentro do prompt.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Incluído no fim de executor_prefill.h. Só encadeia kernels que já existem, mais a CSR por
 *   segmentos (prefixar_grupos_preparar_faixas_segmentos). Recusa MoE cedido à NPU; até 2048
 *   tokens delega a executar_prefill_grande. Os bancos persistentes de N linhas fazem o papel dos bancos de 2048 da
 *   produção, fatia por sub-bloco (linha 2048·k), sem mudar o aliasing: RESIDUO_A e RESIDUO_B fazem o mesmo
 *   ping-pong por fatia; os fatores da atenção adiada ficam no começo da fatia de RESIDUO_B e a saída da atenção na
 *   fatia de SAIDA_MOE até a combinação no passo do mesmo sub-bloco da camada seguinte. Um único stream, como a
 *   produção; nenhum sincronismo novo além dos encontros HOST do Engram (um por sub-bloco) e da cerca final.
 */
#pragma once
#include <cstdio>
#include <vector>
#include "memoria_M8B.h"
#include "../dimensoes_modelo.h"
#include "../modelos/propriedades_modelo.h"

namespace megakernel::prefill_grande {

/**
 * Liga os bancos do MoE de N linhas à área MoE do plano M8B, com a lista de faixas da CSR por segmentos.
 * @param n tokens do MoE (N do executor M8B)
 * @param cursor cursor da área MoE inteira (frente e parcelas contíguas)
 * @param entrada ENTRADA_MOE BF16 [N][2560]
 * @param saida SAIDA_MOE F32 [N][2560] (só a camada 0 grava, pela própria redução)
 * @param erro ERRO_MOE, vivo durante toda a chamada
 * @return TrabalhoMoE descritores de roteador, agrupamento e aritmética
 * @throws std::runtime_error capacidade insuficiente ou trabalho do roteador fora do fim das parcelas
 * @throws std::invalid_argument N fora do contrato do MoE
 * @llmdoc As reservas seguem a ordem de ligar_MoE com o orçamento de orcar_MoE_M8B (a única diferença é a lista de
 *   faixas, com capacidade_faixas_segmentos(N, 2048) faixas).
 *   O acumulador da redução começa nas parcelas, como em ligar_MoE.
 */
inline TrabalhoMoE ligar_MoE_segmentos(uint32_t n, CursorTemporarios& cursor, uint16_t* entrada, float* saida,
                                       uint32_t* erro) {
    const auto o = orcar_MoE_M8B(n);
    TrabalhoMoE trabalho;
    auto& r = trabalho.roteador;
    auto& a = trabalho.agrupamento;
    r.x = entrada;
    r.indices = cursor.reservar<int32_t>(o.indices / 4);
    r.pesos = cursor.reservar<float>(o.pesos / 4);
    r.compartilhado = cursor.reservar<float>(o.compartilhado / 4);
    a.contagens = cursor.reservar<uint32_t>(o.contagens / 4);
    a.prefixos = cursor.reservar<uint32_t>(o.prefixos / 4);
    a.totais = cursor.reservar<uint32_t>(o.totais / 4);
    a.deslocamentos = cursor.reservar<uint32_t>(o.deslocamentos / 4);
    a.tokens = cursor.reservar<uint32_t>(o.tokens / 4);
    a.coeficientes = cursor.reservar<float>(o.coeficientes / 4);
    a.linhas = cursor.reservar<uint32_t>(o.linhas / 4);
    a.faixas = cursor.reservar<moe_grande::FaixaEspecialista>(o.faixas / sizeof(moe_grande::FaixaEspecialista));
    a.numero_faixas = cursor.reservar<uint32_t>(1);
    a.erro = erro;
    a.capacidade_faixas = moe_grande::capacidade_faixas_segmentos(n, LINHAS_SUBBLOCO_M8B);
    trabalho.saidas.intermediario = cursor.reservar<uint16_t>(o.intermediario / 2);
    trabalho.saidas.parcelas = cursor.reservar<float>(o.parcelas / 4);
    trabalho.saidas.saida = saida;
    trabalho.saidas.acumulador = trabalho.saidas.parcelas;
    r.trabalho = cursor.reservar<uint8_t>(o.trabalho_roteador);
    r.bytes_trabalho = o.trabalho_roteador;
    r.tokens = n;
    if (reinterpret_cast<unsigned char*>(trabalho.saidas.parcelas) + o.parcelas != static_cast<unsigned char*>(r.trabalho) ||
        moe_grande::deslocamento_ativacao_FP16(n) + moe_grande::bytes_ativacao_FP16(n) != o.parcelas)
        throw std::runtime_error("MoE M8B: FP16 copy of the input requires the router work right after the partials");
    return trabalho;
}

/**
 * Continua a recorrência GDN de um sub-bloco da linha da guarda do prefixo até o fim dele.
 * @param buffers estados e temporários da camada, com a projeção do sub-bloco inteiro
 * @param controle controle publicado na guarda, sem registros vivos
 * @param capacidade capacidade do anel ReplaySSM
 * @param inicio linha da guarda no sub-bloco
 * @param tokens linhas da guarda até o fim
 * @param fluxo stream da chamada
 * @return void
 * @throws std::invalid_argument faixa vazia ou controle inválido
 * @throws std::runtime_error erro HIP imediato
 * @llmdoc A mesma importação, recorrência e exportação de executar_gdn_bloco sem sobreposição. O estado publicado na
 *   guarda já foi copiado para o banco do prefixo pelos lançamentos anteriores do fluxo.
 */
inline void continuar_gdn_depois_da_guarda(const prefill_recorrencias::BuffersGDN& buffers,
    prefill_recorrencias::ControleGDN controle, uint32_t capacidade, uint32_t inicio, uint32_t tokens, hipStream_t fluxo) {
    namespace pr = prefill_recorrencias;
    (void)pr::controle_gdn_final(controle, capacidade);
    if (!inicio || !tokens) throw std::invalid_argument("GDN after the prefix guard without rows");
    const dim3 gradeEstado((pr::ESTADO_ELEMENTOS_GDN + 255) / 256);
    hipLaunchKernelGGL(pr::importar_estado_gdn, gradeEstado, dim3(256), 0, fluxo, buffers, controle, capacidade);
    pr::conferir_lancamento_gdn(hipGetLastError());
    if (buffers.projecaoBlocada)
        hipLaunchKernelGGL(pr::recorrer_gdn_bloco_blocado, dim3(pr::GRUPOS_GDN), dim3(pr::THREADS_GDN), 0, fluxo,
                          buffers, buffers.historico_a, buffers.historico_b, inicio, tokens);
    else
        hipLaunchKernelGGL(pr::recorrer_gdn_bloco, dim3(pr::GRUPOS_GDN), dim3(pr::THREADS_GDN), 0, fluxo,
                          buffers, buffers.historico_a, buffers.historico_b, inicio, tokens);
    pr::conferir_lancamento_gdn(hipGetLastError());
    hipLaunchKernelGGL(pr::exportar_estado_gdn, gradeEstado, dim3(256), 0, fluxo, buffers, buffers.historico_b, controle);
    pr::conferir_lancamento_gdn(hipGetLastError());
}

/** @llmdoc Linhas a partir das quais a combinação e o HC da atenção saem em duas faixas. */
constexpr uint32_t LINHAS_MINIMAS_COMBINACAO_CORTADA = 1024;

/**
 * Executa um prefixo de mais de 2048 tokens com o laço invertido e o MoE de N linhas.
 * @param pedido N tokens do M8B (quantidade = N = particionar_prefill_M8B(N).tokens), posição e contexto da chamada
 * @param configuracao configurar_bloco_prefill_grande(N, ...) com o preparo Engram do sub-bloco 0
 * @param modelo pesos e estados vinculados, com os controles GDN de entrada (antes do sub-bloco 0)
 * @param auxiliar antecipador da sessão
 * @param tabela tabela PLE do checkpoint
 * @param quente dono exclusivo do nível quente Engram
 * @param arena endereço da arena privada admitida
 * @param bytesArena bytes reservados (o maior entre os planos de hoje e bytes_arena_prefill_M8B)
 * @param ciclo vida da sessão, resíduo pendente e causas de falha
 * @return ResultadoPrefill com residuoHC de N linhas, cabeça da linha N − 1, controles depois dos K sub-blocos,
 *   subblocos = publicacoes_GDN_M8B
 * @throws std::invalid_argument configuração incompleta, tokens fora da partição ou descritor inválido
 * @throws std::runtime_error entrada, capacidade, hash, publicação ou operação HIP inválida
 * @throws std::logic_error zeragem adiada não executada
 * @llmdoc Até 2048 tokens chama executar_prefill_grande (caminho de hoje, sem diferença). Passo (L, k): na camada 0,
 *   iniciar_bloco da NPU (só sub-blocos de 2048 com plug) e a entrada (normada no recorte); nas demais, a combinação
 *   da camada L − 1 do sub-bloco k (simples antes da PLE fora do recorte, nenhuma no recorte porque vai dentro da
 *   PLE, fundida ou com o resíduo adiado nas outras); na camada 1, a publicação Engram e a PLE; depois o corpo da
 *   produção até o HC do MoE. Depois dos K passos, o roteador e o MoE de N linhas. Depois da camada 47, a
 *   combinação fundida (com a norma final) de cada sub-bloco e o mixer final, a cabeça e os logits só no
 *   último. O hash do sub-bloco 1 é submetido logo no começo; depois de enfileirar o
 *   passo (1, k), o hash de k + 1 é consumido, as linhas de k + 1 começam e o hash de k + 2 é submetido. Qualquer
 *   erro depois do início da GPU é terminal para a sessão, como na produção.
 *   Com linhasAteGuarda, a guarda do prefixo cai no último sub-bloco, que roda inteiro: só a recorrência GDN para nela,
 *   publica o estado, deixa a cópia no banco e continua (continuar_gdn_depois_da_guarda). O histórico da PLE é
 *   publicado duas vezes: até a guarda, para a cópia, e até o fim.
 */
__attribute__((noinline)) inline ResultadoPrefill executar_prefill_M8B(const soma_cpu::PedidoAntecipacaoNgram& pedido,
    const ConfiguracaoPrefill& configuracao, const ModeloPrefill& modelo, soma_cpu::AntecipacaoNgram& auxiliar,
    const engram::TabelaPLE& tabela, engram::NivelQuente& quente, uint64_t arena, uint64_t bytesArena,
    CicloPrefill& ciclo) {
    if (pedido.quantidade <= LINHAS_SUBBLOCO_M8B && !configuracao.linhasAteGuarda)
        return executar_prefill_grande(pedido, configuracao, modelo, tabela, quente, arena, bytesArena, ciclo);
    bool antecipacaoAssumida = false;
    try {
    if (ciclo.invalidada || ciclo.residuoPendente || ciclo.controlesPendentes)
        throw std::runtime_error("invalid prefill session or result not yet consumed/published");
    ciclo.erroOriginal = nullptr; ciclo.erroLimpeza = nullptr; ciclo.erroAntecipacao = nullptr;
    host_win::conferir_pedido_prefill(pedido, configuracao.capacidadeTokens);
    if (!configuracao.engramAntecipado)
        throw std::invalid_argument("M8B prefill without the Engram preparation of the first sub-block");
    const ParticaoPrefillM8B particao = configuracao.linhasAteGuarda
        ? particionar_na_guarda_M8B(pedido.quantidade, configuracao.linhasAteGuarda)
        : particionar_prefill_M8B(pedido.quantidade);
    if (particao.tokens != pedido.quantidade)
        throw std::invalid_argument("M8B executor: tokens outside the partition (the 1 to 64 tail stays outside M8B)");
    const uint32_t n = particao.tokens;
    const uint32_t subblocos = particao.subblocos;
    if (bool(configuracao.guardarCamada) != bool(configuracao.linhasAteGuarda))
        throw std::invalid_argument("M8B prefix guard without its copy function");
    const uint32_t linhasAntesGuarda = linhas_antes_da_guarda_M8B(particao);
    if (configuracao.guardarInicioUltimo && (!linhasAntesGuarda || subblocos < 2))
        throw std::invalid_argument("M8B boundary guard without the guard near the end of the prompt");
    // Entrada multimodal: a chamada inteira dentro do prompt da requisição (cada sub-bloco a reconfere em com_multimodal).
    const bool usaMultimodal = chamada_usa_multimodal(configuracao.multimodal, pedido.posicao, n);
    const auto plano = planejar_memoria_M8B(particao, configuracao.capacidadeTokens, configuracao.janela,
        configuracao.partesAtencao, configuracao.tilesPorParte, configuracao.blocosCabeca);
    conferir_arena_M8B(plano, arena, bytesArena);
    conferir_modelo(modelo, configuracao, arena, bytesArena);
    conferir_externo(quente.linhas_gpu(), multiplicar_bytes(quente.capacidade(), dimensoes_modelo::ENGRAM_LARGURA), 16, arena, bytesArena);
    const auto fluxo = configuracao.fluxo;
    // Zeragem adiada: só no fluxo nulo, antes da GDN/QSA da camada 0.
    if (configuracao.zeragemAdiada && *configuracao.zeragemAdiada && fluxo != nullptr)
        throw std::invalid_argument("deferred opening zeroing requires the null stream of the large prefill");
    if (!configuracao.tokensFixados || n > configuracao.capacidadeTokensFixados)
        throw std::invalid_argument("M8B prefix larger than the pinned prefill token area");
    const auto ponteiro = [&](BancoM8B banco) { return endereco_M8B(plano, arena, banco); };
    const auto faixa = [&](BancoM8B banco) {
        const auto& f = plano.bancos[uint32_t(banco)];
        return std::make_pair(somar_bytes(arena, f.deslocamento), f.bytes);
    };
    auto* residuoA = reinterpret_cast<float*>(ponteiro(BancoM8B::RESIDUO_A));
    auto* residuoB = reinterpret_cast<float*>(ponteiro(BancoM8B::RESIDUO_B));
    auto* saidaN = reinterpret_cast<float*>(ponteiro(BancoM8B::SAIDA_MOE));
    auto* injecaoN = reinterpret_cast<float*>(ponteiro(BancoM8B::HC_INJECAO));
    auto* entradaMoEN = reinterpret_cast<uint16_t*>(ponteiro(BancoM8B::ENTRADA_MOE));
    auto* tokensN = reinterpret_cast<int64_t*>(ponteiro(BancoM8B::TOKENS));
    auto* comprimentosN = reinterpret_cast<int32_t*>(ponteiro(BancoM8B::COMPRIMENTOS));
    auto* idsN = reinterpret_cast<int64_t*>(ponteiro(BancoM8B::ENGRAM_IDS));
    auto* slotsN = reinterpret_cast<int32_t*>(ponteiro(BancoM8B::ENGRAM_SLOTS));
    auto* erro = reinterpret_cast<uint32_t*>(ponteiro(BancoM8B::ERRO_MOE));
    auto* normado = reinterpret_cast<uint16_t*>(ponteiro(BancoM8B::NORMADO));
    auto* entrada = reinterpret_cast<uint16_t*>(ponteiro(BancoM8B::ENTRADA_DENSA));
    auto* baixo = reinterpret_cast<uint16_t*>(ponteiro(BancoM8B::HC_BAIXO));
    auto* projecao = reinterpret_cast<float*>(ponteiro(BancoM8B::PROJECAO));
    auto* atencao = reinterpret_cast<uint16_t*>(ponteiro(BancoM8B::ATENCAO));
    const auto temporariosHC = faixa(BancoM8B::TEMP_HC);
    const auto temporariosRecorrencias = faixa(BancoM8B::TEMP_RECORRENCIAS);
    const auto temporariosPLE = faixa(BancoM8B::TEMP_PLE);
    const auto temporariosCabeca = faixa(BancoM8B::TEMP_SAIDA);
    const auto areaMoE = std::make_pair(faixa(BancoM8B::MOE_FRENTE).first,
        somar_bytes(plano.bancos[uint32_t(BancoM8B::MOE_FRENTE)].bytes, plano.bancos[uint32_t(BancoM8B::MOE_PARCELAS)].bytes));
    /** Primeira linha do sub-bloco k nos bancos persistentes de N linhas. */
    const auto linha = [&](uint32_t k) { return uint64_t(inicio_subbloco_M8B(particao, k)); };
    const auto linhas = [&](uint32_t k) { return linhas_subbloco_M8B(particao, k); };
    const auto posicao = [&](uint32_t k) { return uint32_t(pedido.posicao) + inicio_subbloco_M8B(particao, k); };
    const uint32_t df2TailLen = configuracao.tapsDFlash2Prefill
                                    ? std::min<uint32_t>(n, uint32_t(dflash2::JANELA_SWA_DF2))
                                    : 0u;
    const uint64_t df2RowIni = uint64_t(n - df2TailLen);
    // A produção só passa o plug NPU aos blocos de 2048 linhas.
    const auto entrada_cedida = [&](uint32_t camada, uint32_t k) {
        return configuracao.npu && linhas(k) == LINHAS_SUBBLOCO_M8B &&
               configuracao.npu->usa_NPU(camada);
    };
    if (configuracao.npu) {
        uint32_t subblocosCheios = 0u;
        for (uint32_t k = 0; k < subblocos; ++k)
            if (linhas(k) == LINHAS_SUBBLOCO_M8B) ++subblocosCheios;
        for (uint32_t c = 0; c < dimensoes_modelo::CAMADAS; ++c) {
            const auto& cam = modelo.camadas[c];
            const char* tipo = cam.QSA ? "QSA" : "GDN";
            if (configuracao.npu->usa_NPU(c) && cam.entrada.pesoMXFP4)
                throw std::invalid_argument(std::string("E3 NPU M8B handoff incompatible with input ") + tipo +
                                            " MXFP4 in layer " + std::to_string(c));
        }
        if (subblocosCheios > 0u) {
            configuracao.npu->iniciar_chamada_M8B(pedido.requisicao, subblocosCheios, int64_t(pedido.posicao));
        }
    }
    /**
     * Enfileira a projeção de entrada F32, cedida à NPU ou integral (densa_entrada_F32 de executar_prefill_grande).
     * @param camada índice da camada
     * @param cede cessão à NPU decidida para o sub-bloco
     * @param dados bancos e forma originais
     * @param projecaoGDNBlocada representação blocada da entrada GDN
     * @param projecaoQSABlocada representação blocada da entrada QSA
     * @param aposSubmissao zeragem adiada, executada uma única vez depois de submeter a projeção
     * @return Nada.
     * @throws std::invalid_argument contrato da projeção
     * @throws std::runtime_error falha dos lançadores ou da ação HOST
     * @llmdoc Mesma precedência da cessão e mesma ação depois da submissão.
     */
    const auto densa_entrada_F32 = [&](uint32_t camada, bool cede, const prefill_denso::ParametrosDensos& dados,
                                       bool projecaoGDNBlocada, bool projecaoQSABlocada,
                                       std::function<void()>* aposSubmissao) {
        if (cede) {
            if (dados.pesoMXFP4 || !dados.peso)
                throw std::invalid_argument("NPU E3 M8B requires INT8 dense projection on layer " + std::to_string(camada));
            configuracao.npu->executar_densa(camada, dados, fluxo, aposSubmissao);
            return;
        }
        prefill_denso::lancar_densa(dados, projecaoQSABlocada ?
            prefill_denso::ModoSaidaDensa::F32_QSA_BLOCADA : projecaoGDNBlocada ?
            prefill_denso::ModoSaidaDensa::F32_GDN_BLOCADA : prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
        if (aposSubmissao && *aposSubmissao) std::exchange(*aposSubmissao, nullptr)();
    };
    std::vector<soma_cpu::PedidoAntecipacaoNgram> pedidos(subblocos);
    for (uint32_t k = 0; k < subblocos; ++k) {
        auto& sub = pedidos[k];
        sub.requisicao = pedido.requisicao;
        sub.posicao = int64_t(posicao(k));
        sub.quantidade = linhas(k);
        sub.tokens.assign(pedido.tokens.begin() + int64_t(linha(k)), pedido.tokens.begin() + int64_t(linha(k) + linhas(k)));
        sub.contexto = k ? host_win::contexto_apos_prefill(pedidos[k - 1]) : pedido.contexto;
    }
    ResultadoPrefill resultado{};
    resultado.subblocos = publicacoes_GDN_M8B(particao);
    /**
     * Consome o hash do sub-bloco k, começa a leitura das linhas, submete o hash de k + 1 e vincula os destinos.
     * @param k sub-bloco
     * @return host_win::PreparoEngramPrefillGrande preparo vinculado à fatia k da tabela do passo
     * @throws std::runtime_error identidade, capacidade ou hash inválido
     * @llmdoc O preparo antecipado pelo dono vale só para k = 0. O hash de k + 1 entra logo depois do consumo do de
     *   k (o auxiliar só segura um pedido), para correr enquanto a GPU trabalha.
     */
    const auto preparar_engram = [&](uint32_t k) {
        auto preparo = k == 0 ? std::move(*configuracao.engramAntecipado) :
            host_win::iniciar_linhas_engram_prefill(auxiliar, pedidos[k], configuracao.capacidadeTokens, tabela, quente);
        antecipacaoAssumida = false;
        if (k + 1 < subblocos) {
            host_win::antecipar_engram_prefill(auxiliar, pedidos[k + 1], configuracao.capacidadeTokens);
            antecipacaoAssumida = true;
        }
        host_win::vincular_destinos_engram_prefill(preparo, pedidos[k], idsN + linha(k) * engram::CABECAS,
            uint64_t(linhas(k)) * engram::CABECAS * 8, slotsN + linha(k) * engram::CABECAS,
            uint64_t(linhas(k)) * engram::CABECAS * 4);
        return preparo;
    };
    auto preparoEngram = preparar_engram(0);
    ciclo.invalidada = true;
    std::copy_n(pedido.tokens.data(), n, configuracao.tokensFixados);
    moe_grande::exigir_HIP(hipMemcpyAsync(tokensN, configuracao.tokensFixados, uint64_t(n) * 8, hipMemcpyHostToDevice, fluxo));
    moe_grande::Agrupamento controleFalha{}; controleFalha.erro = erro;
    moe_grande::iniciar(controleFalha, fluxo);
    // A camada que começa pela PLE (a mesma constante de executar_prefill_grande).
    constexpr uint32_t CAMADA_PLE = 1;
    static_assert(CAMADA_PLE != 0, "the combination inside the PLE is that of the layer before the PLE");
    std::array<prefill_recorrencias::ControleGDN, dimensoes_modelo::CAMADAS> controles{};
    for (uint32_t indice = 0; indice < modelo.camadas.size(); ++indice) controles[indice] = modelo.camadas[indice].controleGDN;
    // MoE de N linhas da camada anterior: as combinações dos passos seguintes leem o acumulador dele.
    TrabalhoMoE trabalhoMoE{};
    prefill_denso::ParametrosDensos saidaSobreposta{};
    ContextoSaidaGDNSobreposta contextoSaidaGDN{};
    prefill_denso::ParametrosDensos entradaDividida{};
    ContextoSaidaGDNSobreposta contextoEntradaGDN{};
    /** Copia para o banco os estados de uma camada depois de um sub-bloco inteiro. */
    const auto guardar_camada_inteira = [&](uint32_t indice, PontoGuarda ponto) {
        if (indice == CAMADA_PLE) (*configuracao.guardarCamada)(indice, EstadosGuarda::PLE, ponto);
        (*configuracao.guardarCamada)(indice, EstadosGuarda::RECORRENCIA, ponto);
    };
    /**
     * Enfileira a combinação fundida, com o resíduo da atenção adiado, do MoE de N linhas para o sub-bloco k.
     * @param k sub-bloco
     * @param proximaNorma peso da norma seguinte (HCAtencao da camada seguinte ou a finalHC)
     * @param final verdadeiro depois da última camada (o mixer seguinte é o final)
     * @param linhasMisturador linhas do mixer seguinte
     * @param inicio primeira linha da faixa, contada no sub-bloco
     * @param m linhas da faixa
     * @return uint32_t* contadores zerados do HC baixo do mixer seguinte
     * @throws std::runtime_error contrato, arena ou disjunção inválidos
     * @throws std::invalid_argument forma densa inválida
     * @llmdoc O acumulador e o mapa de linhas do sub-bloco começam na linha 2048·k da área MoE; o resíduo combinado
     *   vai no lugar para a fatia k de RESIDUO_A, com os fatores da atenção no começo da fatia k de RESIDUO_B.
     *   Com inicio, todos os bancos avançam pelas linhas anteriores da fatia, e o NORMADO pelas do sub-bloco.
     */
    const auto combinar_MoE = [&](uint32_t k, const float* proximaNorma, bool final, uint32_t linhasMisturador,
                                  uint32_t inicio, uint32_t m) {
        const uint64_t primeira = linha(k) + inicio;
        float* const a = residuoA + primeira * dimensoes_modelo::HC_LARGURA;
        float* const fatores = residuoB + linha(k) * dimensoes_modelo::HC_LARGURA + uint64_t(inicio) * dimensoes_modelo::HC_RAMOS;
        const CapacidadesHC capacidades{uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4,
            uint64_t(m) * dimensoes_modelo::OCULTO * 4, uint64_t(m) * dimensoes_modelo::HC_RAMOS * 4,
            uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, dimensoes_modelo::HC_LARGURA * 4,
            uint64_t(m) * dimensoes_modelo::PASSO_NORMADO * 2};
        moe_grande::Agrupamento agrupamento = trabalhoMoE.agrupamento;
        agrupamento.linhas += primeira * moe_grande::PARCELAS;
        moe_grande::Saidas saidas = trabalhoMoE.saidas;
        saidas.parcelas += primeira * moe_grande::PASSO_ACUMULADOR;
        return enfileirar_combinacao_adiada_antes_misturador({a, saidaN + primeira * dimensoes_modelo::OCULTO,
            injecaoN + primeira * dimensoes_modelo::HC_RAMOS, a, proximaNorma,
            normado + uint64_t(inicio) * dimensoes_modelo::PASSO_NORMADO}, fatores, m, capacidades, agrupamento, saidas,
            final, temporariosHC, fluxo, linhasMisturador);
    };
    /**
     * Enfileira o passo (camada, k): combinação da camada anterior do sub-bloco k e corpo da camada até o HC do MoE.
     * @param indice camada
     * @param k sub-bloco
     * @return void
     * @throws std::invalid_argument descritor inválido
     * @throws std::runtime_error capacidade, publicação Engram ou operação HIP inválida
     * @throws std::logic_error zeragem adiada não executada ou entrada GDN dividida sem a saída sobreposta
     * @llmdoc Corpo de executar_prefill_grande no plano por fases, com m, posição, contrato, cessões e
     *   controle GDN do sub-bloco e as fatias k dos bancos persistentes no lugar dos bancos de 2048 linhas. Nas camadas
     *   depois da PLE, a combinação e o HC da atenção saem em duas faixas de linhas: a da segunda, limitada pela banda, vai
     *   na frente do GEMM da entrada da primeira, sem barreira entre os dois, e esconde parte do próprio tempo.
     */
    const auto passo = [&](uint32_t indice, uint32_t k) {
        const auto& camada = modelo.camadas[indice];
        const uint32_t m = linhas(k);
        // Linha da guarda do prefixo dentro deste sub-bloco (0 = nenhuma) e linhas da primeira recorrência GDN.
        const uint32_t guarda = k + 1 == subblocos ? linhasAntesGuarda : 0u;
        const uint32_t linhasGDN = guarda ? guarda : m;
        const uint32_t posicaoK = posicao(k);
        float* const a = residuoA + linha(k) * dimensoes_modelo::HC_LARGURA;
        float* const b = residuoB + linha(k) * dimensoes_modelo::HC_LARGURA;
        float* const saida = saidaN + linha(k) * dimensoes_modelo::OCULTO;
        float* const injecao = injecaoN + linha(k) * dimensoes_modelo::HC_RAMOS;
        uint16_t* const entradaMoE = entradaMoEN + linha(k) * dimensoes_modelo::OCULTO;
        int32_t* const comprimentos = comprimentosN + linha(k);
        const CapacidadesHC capacidades{uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4,
            uint64_t(m) * dimensoes_modelo::OCULTO * 4, uint64_t(m) * dimensoes_modelo::HC_RAMOS * 4,
            uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, dimensoes_modelo::HC_LARGURA * 4,
            uint64_t(m) * dimensoes_modelo::PASSO_NORMADO * 2};
        const auto contrato = prefill_recorrencias::montar_contrato_bloco(m, posicaoK, configuracao.capacidadeTokens,
            configuracao.janela, configuracao.partesAtencao, configuracao.tilesPorParte);
        // A NPU lê linhas seguidas.
        const bool cedeEntrada = entrada_cedida(indice, k);
        const int passoEntrada = cedeEntrada ? dimensoes_modelo::OCULTO : dimensoes_modelo::PASSO_ENTRADA_DENSA;
        // Linhas da primeira faixa da combinação e do HC da atenção; m quando eles saem inteiros. As capturas do DFlash2 leem
        // o bloco inteiro logo depois deles, e a entrada cedida à NPU não se divide.
        const uint32_t metadeAtencao = prefill_recorrencias::metade_sobreposicao_saida_gdn(camada.QSA ? m : linhasGDN);
        const bool cortarCombinacao = indice > CAMADA_PLE && m >= LINHAS_MINIMAS_COMBINACAO_CORTADA && metadeAtencao &&
            !df2TailLen && !cedeEntrada && (camada.QSA || controles[indice].registros == 0);
        const uint32_t faixaHC = cortarCombinacao ? metadeAtencao : m;
        const uint32_t* contadoresAtencao = nullptr;
        if (indice == 0) {
            const EntradaPrefill dadosEntrada = com_multimodal({tokensN + linha(k), modelo.embedding,
                modelo.escalaEmbedding, a, comprimentos, m, int32_t(posicaoK)}, configuracao.multimodal,
                int32_t(posicaoK));
            const auto reserva = reservar_contadores_HC_baixo(m, false, temporariosHC);
            enfileirar_entrada_normada(dadosEntrada, uint64_t(m) * 8,
                uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO,
                uint64_t(dimensoes_modelo::VOCABULARIO) * 4,
                uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, uint64_t(m) * 4,
                f3_qsahc::ParamHCNorma{a, nullptr, nullptr, nullptr, camada.HCAtencao.norma, normado},
                capacidades, reserva.contadores, uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo,
                true);
            contadoresAtencao = reserva.contadores;
        } else if (indice != CAMADA_PLE) {
            contadoresAtencao = combinar_MoE(k, camada.HCAtencao.norma, false, faixaHC, 0, faixaHC);
            if constexpr (dflash2::TAP_MODO_HC_MEAN_DF2) {
                if (df2TailLen > 0u) {
                    const int tapIdx = dflash2::indice_tap_camada(int(indice) - 1);
                    if (tapIdx >= 0) {
                        const uint64_t subIni = linha(k);
                        const uint64_t subFim = subIni + uint64_t(m);
                        const uint64_t ovIni = std::max<uint64_t>(subIni, df2RowIni);
                        const uint64_t ovFim = std::min<uint64_t>(subFim, uint64_t(n));
                        if (ovIni < ovFim) {
                            const uint32_t ovLen = uint32_t(ovFim - ovIni);
                            hipLaunchKernelGGL(
                                dflash2::dflash2_capturar_tap_hc_mean_bf16, dim3(ovLen), dim3(256), 0, fluxo,
                                a + size_t(ovIni - subIni) * size_t(dimensoes_modelo::HC_LARGURA),
                                configuracao.tapsDFlash2Prefill +
                                    size_t(ovIni - df2RowIni) * size_t(dflash2::DIM_CONTEXTO_DF2),
                                tapIdx, int(ovLen));
                            moe_grande::exigir_HIP(hipGetLastError());
                        }
                    }
                }
            }
        }
        if (indice == CAMADA_PLE) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
            host_win::publicar_engram_prefill(preparoEngram, pedidos[k], quente, ciclo.invalidada, fluxo);
            CursorTemporarios cursor(temporariosPLE.first, temporariosPLE.second);
            TemporariosPLE trabalho{cursor.reservar<uint16_t>(uint64_t(m) * dimensoes_modelo::OCULTO),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::HC_LARGURA),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::HC_LARGURA),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::OCULTO),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::HC_LARGURA)};
            // A combinação da camada 0 vai dentro da PLE: b tem o x' dela e a recebe o resíduo combinado, que a PLE fecha no lugar.
            const CombinacaoAntesPLE combinacao{b, saida, injecao, a};
            enfileirar_PLE({m, slotsN + linha(k) * engram::CABECAS, quente.linhas_gpu(), tabela.escala(), a, a,
                           modelo.historicoPLE}, modelo.PLE, trabalho, temporariosPLE.second, fluxo, &combinacao);
            if (guarda) {
                const auto publicar_historico = [&](uint32_t tokens) {
                    hipLaunchKernelGGL(publicar_historico_PLE, dim3((dimensoes_modelo::HC_LARGURA + 255) / 256), dim3(256),
                                       0, fluxo, trabalho.chave, modelo.historicoPLE, tokens);
                    conferir_lancamento_PLE("publish PLE history at the prefix guard");
                };
                publicar_historico(guarda);
                (*configuracao.guardarCamada)(indice, EstadosGuarda::PLE, PontoGuarda::FIM);
                publicar_historico(m);
            }
        }
        if (!contadoresAtencao)
            contadoresAtencao = enfileirar_norma_antes_misturador<false>(
                {a, nullptr, nullptr, nullptr, camada.HCAtencao.norma, normado}, m, capacidades, false,
                temporariosHC, fluxo);
        enfileirar_misturador(camada.HCAtencao, faixaHC, normado, baixo, injecao, entrada, temporariosHC.first,
            temporariosHC.second, false, fluxo, contadoresAtencao, true, passoEntrada);
        if constexpr (!dflash2::TAP_MODO_HC_MEAN_DF2) {
            if (df2TailLen > 0u) {
                const int tapIdx = dflash2::indice_tap_camada(int(indice));
                if (tapIdx >= 0) {
                    const uint64_t subIni = linha(k);
                    const uint64_t subFim = subIni + uint64_t(m);
                    const uint64_t ovIni = std::max<uint64_t>(subIni, df2RowIni);
                    const uint64_t ovFim = std::min<uint64_t>(subFim, uint64_t(n));
                    if (ovIni < ovFim) {
                        const uint32_t ovLen = uint32_t(ovFim - ovIni);
                        hipLaunchKernelGGL(
                            dflash2::dflash2_capturar_tap_mix_bf16, dim3(ovLen), dim3(256), 0, fluxo,
                            entrada + size_t(ovIni - subIni) * size_t(passoEntrada),
                            configuracao.tapsDFlash2Prefill +
                                size_t(ovIni - df2RowIni) * size_t(dflash2::DIM_CONTEXTO_DF2),
                            tapIdx, int(ovLen), passoEntrada);
                        moe_grande::exigir_HIP(hipGetLastError());
                    }
                }
            }
        }
        prefill_denso::ParametrosDensos densa{};
        densa.peso = camada.entrada.peso; densa.escala = camada.entrada.escala; densa.x = entrada;
        densa.passoX = passoEntrada;
        densa.pesoMXFP4 = camada.entrada.pesoMXFP4; densa.escalaE8M0 = camada.entrada.escalaE8M0;
        if (camada.entrada.pesoAB) {
            densa.pesoAB = camada.entrada.pesoAB;
            densa.escalaAB = camada.entrada.escalaAB;
            densa.inicioAB = int(dimensoes_modelo::GDN_LINHA_PORTAS);
            densa.linhasAB = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
        }
        densa.m = int(m);
        densa.n = camada.QSA ? int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) : int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        densa.k = dimensoes_modelo::OCULTO; densa.saidaF32 = projecao;
        const bool projecaoGDNBlocada = !camada.QSA &&
            densa.m >= 256 &&
            densa.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
            densa.k == int(dimensoes_modelo::OCULTO) && !cedeEntrada;
        const bool projecaoQSABlocada = camada.QSA && !camada.entrada.pesoMXFP4 &&
            densa.m >= 256 &&
            densa.n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) &&
            densa.k == int(dimensoes_modelo::OCULTO) && !cedeEntrada;
        if (!projecaoGDNBlocada && !projecaoQSABlocada && densa.m >= 256 && !cedeEntrada) {
            static bool avisoFormaEntradaM8BEmitido = false;
            if (!avisoFormaEntradaM8BEmitido) {
                avisoFormaEntradaM8BEmitido = true;
                std::fprintf(stderr, "prefill_grande M8B warning R5: input projection not blocked m=%d n=%d k=%d\n",
                             densa.m, densa.n, densa.k);
            }
        }
        // Só a primeira metade de M da entrada sai agora, no corte da recorrência (896 no M1841); a segunda vai com a
        // faixa 0 compactada.
        const bool dividirEntradaGDN = projecaoGDNBlocada &&
            prefill_recorrencias::metade_sobreposicao_saida_gdn(linhasGDN) != 0u && controles[indice].registros == 0;
        const int metadeEntradaGDN = int(prefill_recorrencias::metade_sobreposicao_saida_gdn(linhasGDN));
        std::function<void()>* zeragem = indice == 0 && k == 0 ? configuracao.zeragemAdiada : nullptr;
        if (cortarCombinacao) {
            // A combinação só toca as linhas da segunda faixa; o GEMM lê e grava as da primeira.
            const uint32_t resto = m - faixaHC;
            const uint32_t* contadoresResto = combinar_MoE(k, camada.HCAtencao.norma, false, resto, faixaHC, resto);
            if (camada.QSA) prefill_denso::lancar_densa_primeiras_linhas_entrada_QSA(densa, int(faixaHC), fluxo);
            else prefill_denso::lancar_densa_entrada_GDN_linhas(densa, 0, int(faixaHC), true, fluxo);
            enfileirar_misturador(camada.HCAtencao, resto, normado + uint64_t(faixaHC) * dimensoes_modelo::PASSO_NORMADO,
                baixo + uint64_t(faixaHC) * dimensoes_modelo::HC_POSTO, injecao + uint64_t(faixaHC) * dimensoes_modelo::HC_RAMOS,
                entrada + uint64_t(faixaHC) * uint64_t(passoEntrada), temporariosHC.first, temporariosHC.second, false, fluxo,
                contadoresResto, true, passoEntrada);
            if (camada.QSA) {
                prefill_denso::ParametrosDensos segunda = densa;
                segunda.x += size_t(faixaHC) * size_t(passoEntrada);
                segunda.saidaF32 += size_t(faixaHC) * size_t(densa.n);
                segunda.m = int(resto);
                densa_entrada_F32(indice, false, segunda, false, projecaoQSABlocada, nullptr);
            } else {
                entradaDividida = densa;
            }
        } else if (dividirEntradaGDN) {
            entradaDividida = densa;
            prefill_denso::lancar_densa_entrada_GDN_linhas(entradaDividida, 0, metadeEntradaGDN, false, fluxo);
            if (zeragem && *zeragem) std::exchange(*zeragem, nullptr)();
        } else {
            densa_entrada_F32(indice, cedeEntrada, densa, projecaoGDNBlocada, projecaoQSABlocada, zeragem);
        }
        if (zeragem && *zeragem) throw std::logic_error("deferred opening zeroing was not executed in layer 0");
        CursorTemporarios cursor(temporariosRecorrencias.first, temporariosRecorrencias.second);
        uint32_t metadeSaidaGDN = 0;
        if (camada.QSA) {
            auto preparar = camada.prepararQSA;
            preparar.entrada = projecao; preparar.comprimentos = comprimentos;
            preparar.q = cursor.reservar<uint16_t>(contrato.q);
            preparar.iq = cursor.reservar<float>(contrato.iq);
            preparar.passo_tabela = 0; preparar.deslocamento_rope = 0;
            preparar.rope_por_slot = usaMultimodal ? configuracao.multimodal->ropePorSlot : nullptr;
            f3_qsahc::ParamIndexador indexar{preparar.iq, preparar.cache_comp, comprimentos, preparar.tabela, 0,
                cursor.reservar<float>(contrato.escores), int(contrato.grupos), cursor.reservar<int>(contrato.ids),
                cursor.reservar<int>(contrato.contagens)};
            f3_qsahc::ParamAtencao atender{preparar.q, preparar.cache_k, preparar.cache_v, preparar.tabela, 0,
                indexar.ids, indexar.contagem, int(contrato.tiles_por_parte), int(contrato.partes),
                cursor.reservar<float>(contrato.parciais_o), cursor.reservar<float>(contrato.parciais_ml),
                projecao, atencao, preparar.escala_k, preparar.escala_v};
            (void)prefill_recorrencias::executar_qsa_bloco(contrato, preparar, indexar, atender, fluxo, projecaoQSABlocada);
        } else {
            auto GDN = camada.GDN;
            GDN.projecao = projecao; GDN.saida = atencao;
            GDN.projecaoBlocada = projecaoGDNBlocada;
            GDN.estado_plano = cursor.reservar<float>(contrato.estado_gdn);
            GDN.historico_a = cursor.reservar<float>(contrato.historico_gdn);
            GDN.historico_b = cursor.reservar<float>(contrato.historico_gdn);
            metadeSaidaGDN = prefill_recorrencias::metade_sobreposicao_saida_gdn(linhasGDN);
            saidaSobreposta = densa;
            saidaSobreposta.peso = camada.saida.peso; saidaSobreposta.escala = camada.saida.escala;
            saidaSobreposta.pesoMXFP4 = camada.saida.pesoMXFP4; saidaSobreposta.escalaE8M0 = camada.saida.escalaE8M0;
            saidaSobreposta.pesoAB = nullptr; saidaSobreposta.escalaAB = nullptr;
            saidaSobreposta.inicioAB = 0; saidaSobreposta.linhasAB = 0;
            saidaSobreposta.x = atencao; saidaSobreposta.passoX = 0; saidaSobreposta.n = dimensoes_modelo::OCULTO;
            saidaSobreposta.k = dimensoes_modelo::GDN_DIM_V;
            saidaSobreposta.saidaF32 = saida;
            prefill_recorrencias::SobreposicaoSaidaGDN sobreposicao{};
            if (metadeSaidaGDN) {
                sobreposicao.lancar = &lancar_primeira_metade_saida_GDN;
                sobreposicao.contexto = &contextoSaidaGDN;
                contextoSaidaGDN = {&saidaSobreposta, fluxo};
            }
            if (dividirEntradaGDN) {
                if (!metadeSaidaGDN)
                    throw std::logic_error("split GDN input without the overlapping output of the same layer");
                sobreposicao.lancarEntrada = &lancar_segunda_metade_entrada_GDN;
                sobreposicao.contextoEntrada = &contextoEntradaGDN;
                contextoEntradaGDN = {&entradaDividida, fluxo};
            }
            auto contratoGDN = contrato;
            contratoGDN.tokens = linhasGDN;
            (void)prefill_recorrencias::executar_gdn_bloco(contratoGDN, GDN, controles[indice], camada.capacidadeRegistros,
                fluxo, sobreposicao);
            controles[indice] = prefill_recorrencias::controle_gdn_final(controles[indice], camada.capacidadeRegistros);
            if (guarda) {
                (*configuracao.guardarCamada)(indice, EstadosGuarda::RECORRENCIA, PontoGuarda::FIM);
                continuar_gdn_depois_da_guarda(GDN, controles[indice], camada.capacidadeRegistros, guarda, m - guarda, fluxo);
                controles[indice] = prefill_recorrencias::controle_gdn_final(controles[indice], camada.capacidadeRegistros);
            }
        }
        densa.peso = camada.saida.peso; densa.escala = camada.saida.escala; densa.x = atencao;
        densa.passoX = 0;
        densa.pesoMXFP4 = camada.saida.pesoMXFP4; densa.escalaE8M0 = camada.saida.escalaE8M0;
        densa.pesoAB = nullptr; densa.escalaAB = nullptr; densa.inicioAB = 0; densa.linhasAB = 0;
        densa.n = dimensoes_modelo::OCULTO; densa.k = dimensoes_modelo::SAIDA_MISTURADOR; densa.saidaF32 = saida;
        const bool saidaQSAN256 = camada.QSA &&
            prefill_denso::bloco_m_elegivel_mod256(densa.m) &&
            densa.n == int(dimensoes_modelo::OCULTO) &&
            densa.k == int(dimensoes_modelo::SAIDA_MISTURADOR) &&
            densa.n % 256 == 0;
        if (saidaQSAN256)
            prefill_denso::lancar_densa_saida_QSA_N256(densa, fluxo);
        else if (metadeSaidaGDN) {
            const uint32_t restoM = m - metadeSaidaGDN;
            if (restoM % 128u == 0u) {
                prefill_denso::lancar_densa_saida_GDN_linhas(densa, int(metadeSaidaGDN), int(restoM),
                                                             false, fluxo);
            } else {
                prefill_denso::ParametrosDensos segunda = densa;
                segunda.x += size_t(metadeSaidaGDN) * size_t(densa.k);
                segunda.saidaF32 += size_t(metadeSaidaGDN) * size_t(densa.n);
                segunda.m = int(restoM);
                prefill_denso::lancar_densa(segunda, prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
            }
        } else
            prefill_denso::lancar_densa(densa, prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
        // Resíduo da atenção adiado: onde a combinação desta camada é a fundida (todas menos a anterior à PLE).
        const bool adiarResiduoAtencao = indice + 1 != CAMADA_PLE;
        const uint32_t* contadoresMoE = adiarResiduoAtencao ?
            enfileirar_norma_adiando_residuo_antes_misturador({a, saida, injecao, nullptr, camada.HCMoE.norma,
                normado}, b, m, capacidades, temporariosHC, fluxo) :
            enfileirar_norma_antes_misturador<true>({a, saida, injecao, b, camada.HCMoE.norma, normado}, m,
                capacidades, false, temporariosHC, fluxo, std::nullopt, indice == 0);
        enfileirar_misturador(camada.HCMoE, m, normado, baixo, injecao, entradaMoE, temporariosHC.first,
            temporariosHC.second, false, fluxo, contadoresMoE, true);
    };
    for (uint32_t indice = 0; indice < modelo.camadas.size(); ++indice) {
        const auto& camada = modelo.camadas[indice];
        for (uint32_t k = 0; k < subblocos; ++k) {
            passo(indice, k);
            // Os estados da camada estão no começo do último sub-bloco: a fronteira de 2048 ou a própria guarda.
            if (configuracao.guardarCamada && k + 2 == subblocos && (configuracao.guardarInicioUltimo || !linhasAntesGuarda))
                guardar_camada_inteira(indice, configuracao.guardarInicioUltimo ? PontoGuarda::FRONTEIRA : PontoGuarda::FIM);
            if (indice == CAMADA_PLE && k + 1 < subblocos) preparoEngram = preparar_engram(k + 1);
        }
        CursorTemporarios cursorMoE(areaMoE.first, areaMoE.second);
        trabalhoMoE = ligar_MoE_segmentos(n, cursorMoE, entradaMoEN, saidaN, erro);
        trabalhoMoE.roteador.matriz = camada.roteador;
        trabalhoMoE.roteador.matriz_compartilhada = camada.portaCompartilhada;
        moe_grande::enfileirar_roteador(trabalhoMoE.roteador, fluxo);
        const moe_grande::Entrada entradaMoE{entradaMoEN, trabalhoMoE.roteador.indices, trabalhoMoE.roteador.pesos,
                                             trabalhoMoE.roteador.compartilhado, n};
        // MOE_M8C (propriedade do modelo): unifica a CSR só em blocos > 4096 (8k), onde 4 segmentos viram 1. Na linha que
        // leva a cauda do prompt junto, só os blocos cheios contam, e a cauda fica num segmento dela: as mesmas rotas por
        // especialista das duas linhas separadas.
        const uint32_t linhasCheias = configuracao.guardarInicioUltimo ? uint32_t(linha(subblocos - 1)) : n;
        const bool usarM8C = propriedades_modelo::MOE_M8C && linhasCheias > 4096u;
        const uint32_t linhasSegmento = usarM8C ? linhasCheias : LINHAS_SUBBLOCO_M8B;
        if (usarM8C && linhasCheias == n) {
            if (indice + 1 == CAMADA_PLE)
                moe_grande::enfileirar(entradaMoE, trabalhoMoE.agrupamento, camada.especialistas,
                    trabalhoMoE.saidas, fluxo);
            else
                moe_grande::enfileirar_sem_combinacao(entradaMoE, trabalhoMoE.agrupamento, camada.especialistas,
                    trabalhoMoE.saidas, fluxo);
        } else {
            if (indice + 1 == CAMADA_PLE)
                moe_grande::enfileirar_segmentos(entradaMoE, trabalhoMoE.agrupamento, camada.especialistas,
                    trabalhoMoE.saidas, fluxo, linhasSegmento);
            else
                moe_grande::enfileirar_sem_combinacao_segmentos(entradaMoE, trabalhoMoE.agrupamento, camada.especialistas,
                    trabalhoMoE.saidas, fluxo, linhasSegmento);
        }
    }
    const uint32_t ultimo = subblocos - 1;
    const uint32_t* contadoresFinal = nullptr;
    for (uint32_t k = 0; k < subblocos; ++k) {
        const auto janela = planejar_janela_misturador_final(linhas(k));
        contadoresFinal = combinar_MoE(k, modelo.finalHC.norma, true, janela.linhas, 0, linhas(k));
    }
    if (!configuracao.pularCabeca) {
        const uint32_t m = linhas(ultimo);
        const JanelaMisturadorFinal janelaFinal = planejar_janela_misturador_final(m);
        enfileirar_misturador(modelo.finalHC, janelaFinal.linhas,
                             normado + uint64_t(janelaFinal.inicio) * dimensoes_modelo::PASSO_NORMADO,
                             baixo + uint64_t(janelaFinal.inicio) * dimensoes_modelo::HC_POSTO, nullptr,
                             entrada + uint64_t(janelaFinal.inicio) * dimensoes_modelo::OCULTO,
                             temporariosHC.first, temporariosHC.second, true, fluxo, contadoresFinal);
        CursorTemporarios cursorCabeca(temporariosCabeca.first, temporariosCabeca.second);
        const auto planoCabeca = prefill_denso::planejar_cabeca_prompt(int(m), configuracao.blocosCabeca);
        auto* parciais = cursorCabeca.reservar<f3s::ResultadoCabeca>(configuracao.blocosCabeca);
        auto* contador = cursorCabeca.reservar<uint32_t>(1);
        auto* cabeca = cursorCabeca.reservar<f3s::ResultadoCabeca>(1);
        // Com `top_p` ou `top_k`, o token sai dos logits do vocabulário inteiro; sem eles, a cabeça já sorteou.
        const bool cortes = megakernel::amostragem::tem_cortes_sorteio(configuracao.amostragem, uint32_t(dimensoes_modelo::VOCABULARIO));
        float* const dstLogits = configuracao.logitsUltimaLinha;
        if (cortes && !dstLogits) throw std::runtime_error("M8B prefill sampling requires a logits scratch buffer");
        prefill_denso::lancar_cabeca_prompt(int(m), configuracao.blocosCabeca, modelo.cabeca.peso,
            modelo.cabeca.escala, entrada, parciais, planoCabeca.bytesParciais, contador, cabeca, fluxo,
            megakernel::amostragem::sorteio_da_linha(configuracao.amostragem, 0u), dstLogits);
        if (cortes) {
            megakernel::amostragem::amostrar_vocab_unico_m16<<<dim3(1u), dim3(256u), 0, fluxo>>>(
                dstLogits, uint32_t(dimensoes_modelo::VOCABULARIO), configuracao.amostragem,
                reinterpret_cast<int32_t*>(&cabeca->id));
            moe_grande::exigir_HIP(hipGetLastError());
        }
        moe_grande::exigir_HIP(hipMemcpyAsync(&resultado.cabeca, cabeca, sizeof(resultado.cabeca),
                                              hipMemcpyDeviceToHost, fluxo));
    } else {
        resultado.cabeca = {INT32_MIN, UINT32_MAX};
        resultado.cabecaPulada = true;
    }
    moe_grande::concluir(controleFalha, fluxo);
    for (uint32_t indice = 0; indice < modelo.camadas.size(); ++indice)
        if (!modelo.camadas[indice].QSA) resultado.controles[indice] = controles[indice];
    resultado.contextoFinal = host_win::contexto_apos_prefill(pedido);
    resultado.residuoHC = residuoA;
    ciclo.residuoPendente = residuoA;
    ciclo.controlesPendentes = true;
    ciclo.invalidada = false;
    return resultado;
    } catch (...) {
        ciclo.erroOriginal = std::current_exception();
        if (configuracao.npu && configuracao.npu->capacidades_retidas()) ciclo.invalidada = true;
        if (antecipacaoAssumida) {
            try {
                ciclo.erroAntecipacao = auxiliar.cancelar_e_drenar();
            } catch (...) {
                ciclo.erroLimpeza = std::current_exception();
                ciclo.invalidada = true;
            }
        }
        std::rethrow_exception(ciclo.erroOriginal);
    }
}

}  // namespace megakernel::prefill_grande
