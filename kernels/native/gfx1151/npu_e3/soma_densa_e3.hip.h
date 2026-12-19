/**
 * Soma real GPU/NPU de uma projeção densa sob a sessão E3 persistente.
 * Responsabilidades: cobrir bancos externos por leases, preparar A/B com
 * padding de linhas em zero, lançar a faixa F3 no fluxo 1, executar o programa
 * da menor forma declarada e consumir C, publicando por evento.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Não altera interface F3, peso INT8, acúmulo ou K128. A capacidade
 *   privada NORMAL é conferida antes de qualquer uso. Preparo e consumo têm
 *   prova HIP explícita; um wait2 mais COMPLETED e FROM_DEVICE precedem o consumo.
 *   A espera final impede reescrever BOs enquanto o consumidor anterior usa C.
 *   Observações HOST opt-in propagam contexto ao trabalhador e delimitam preparo,
 *   submissão da faixa GPU e consumo, sem atribuir tempos device ou criar cercas.
 *   A sonda GPU independente registra preparo comprovado e início/fim da faixa
 *   complementar em handles já reservados. Não consulta tempos no corpo e não
 *   promete neutralidade da submissão ou duração isolada NPU/DMA.
 *   A primeira entrada densa empresta ainda o par ligado ao GEMM; G0/G1
 *   mantêm os registros externos e falha não apaga o usuário do fluxo 1.
 *   A faixa complementar é enviada ao runtime logo após o lançamento, antes da
 *   espera do lote do fluxo 0, para correr durante a NPU.
 *   O modo do preparo de B (ModoPreparoBE3, opção HOST prefill_preparo_B, guardado
 *   pelo controle da sessão) só reordena: ANTECIPADO enfileira o preparo de B antes
 *   da espera de entrada; ANTECIPADO_FAIXA_APOS_X também faz a faixa complementar
 *   esperar o preparo de X. NORMAL (opção ausente) é a rota anterior.
 */
#pragma once
#include "montador_moe_e3.hip.h"
#include "../prefill_denso/lancador_denso.h"

namespace cadeia_NPU_E3 {

/** Executa o corpo denso dentro do escopo capturado da sessão.
 * @param dados bancos completos F3; descritores não são donos
 * @param canais_GPU canais iniciais produzidos pela GPU
 * @param programa vista do programa da forma escolhida
 * @param erros palavra U32 exclusiva E3 coberta por lease
 * @param grafo controle da sessão
 * @return void
 * @throws std::exception contrato, HIP/XRT ou quantização inválida
 * @llmdoc Aceita 1<=M<=forma.linhas: linhas [M,forma.linhas) entram como zero
 *   no preparo de A e o consumo grava só M linhas. Erro de quantização é
 *   lançado depois de gravar os dois fluxos (sem usuário sem evento). Sucesso
 *   comprova o consumo de C e a faixa GPU antes de devolver o corpo.
 *   Com obter_modo_preparo_B() diferente de NORMAL, preparar_B_W8_E3 (mesmos
 *   argumentos) entra no fluxo 0 antes de aguardar_entrada: lê só pesos e
 *   escreve o BO B, livre desde o consumo comprovado do comando anterior
 *   (validar_reuso_denso). Em ANTECIPADO_FAIXA_APOS_X a faixa GPU do fluxo 1
 *   espera X e B no fluxo 0. A espera do lote continua cobrindo memset, X e B
 *   antes do DMA. */
inline void executar_corpo_soma_densa_E3(
    const megakernel::prefill_denso::ParametrosDensos &dados, int canais_GPU,
    ProgramaEmprestado &programa, unsigned *erros, ControleSessaoE3 &grafo,
    uint32_t camada = 0u, uint32_t operador = 0u) {
  (void)grafo.obter_admissao_normal();
  programa.validar();
  if (&grafo != &programa.grafo) throw std::logic_error("soma E3 com sessões diferentes");
  const auto &forma = programa.forma;
  const int canais_NPU = dados.n - canais_GPU;
  if (canais_GPU <= 0 || canais_GPU >= dados.n || !erros || dados.m <= 0 || dados.m > forma.linhas ||
      dados.k != forma.reducao || canais_NPU > forma.colunas)
    throw std::invalid_argument("divisão ou forma da soma E3 inválida");
  megakernel::prefill_denso::planejar_faixa_densa(dados.m, dados.n, dados.k, 0, canais_GPU);
  megakernel::prefill_denso::validar_densa(dados, megakernel::prefill_denso::ModoSaidaDensa::F32, 0, 0);
  validar_consumo(forma, programa.C_GPU, dados.m, canais_NPU, canais_GPU, dados.n);
  grafo.exigir_lease(dados.x, size_t(dados.m) * dados.k * sizeof(uint16_t));
  grafo.exigir_lease(dados.peso, size_t(dados.n) * dados.k * sizeof(int8_t));
  grafo.exigir_lease(dados.escala, size_t(dados.n) * sizeof(float));
  grafo.exigir_lease(dados.saidaF32, size_t(dados.m) * dados.n * sizeof(float));
  grafo.exigir_lease(erros, sizeof(unsigned));
  const auto fluxo_NPU = grafo.obter_fluxo(0), fluxo_GPU = grafo.obter_fluxo(1);
  const ModoPreparoBE3 modo_preparo_B = grafo.obter_modo_preparo_B();
  // A4.1 / Onda 4C: confere ponteiro de pesos B por (camada, operador) e decide se precisa preparar/sincronizar B.
  auto &controle_B = grafo.obter_controle_B_unico();
  const bool precisa_preparar_B = controle_B.verificar_bloco(camada, operador, dados.peso, canais_GPU, canais_NPU, dados.k);
  const size_t bytes_B = static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9;
  const bool B_antecipado = precisa_preparar_B && (modo_preparo_B != ModoPreparoBE3::NORMAL);
  if (B_antecipado) {
    // B só lê pesos imutáveis: antes da espera de entrada, corre junto do pipeline anterior.
    observacaoHOST::MedicaoHOSTPrefill medicaoB("E3_preparo_B_antecipado_submissao");
    grafo.iniciar_GPU(0);
    hipLaunchKernelGGL(preparar_B_W8_E3, dim3(256), dim3(256), 0, fluxo_NPU,
        dados.peso, canais_GPU, canais_NPU, programa.B_GPU, forma);
    verificar_orquestracao_HIP(hipGetLastError());
    megakernel::prefill_denso::enviar_fluxo_sem_espera(fluxo_NPU);
    medicaoB.concluir();
  }
  observacaoHOST::MedicaoHOSTPrefill medicaoPreparo("E3_preparo_A_B_submissao");
  grafo.aguardar_entrada(true);
  grafo.iniciar_GPU(0);
  verificar_orquestracao_HIP(hipMemsetAsync(erros, 0, sizeof(unsigned), fluxo_NPU));
  hipLaunchKernelGGL(preparar_X_x1BF16_E3, dim3(256), dim3(256), 0, fluxo_NPU,
      dados.x, static_cast<size_t>(dados.k), dados.m, programa.A_GPU, erros, forma);
  if (precisa_preparar_B && !B_antecipado) {
    hipLaunchKernelGGL(preparar_B_W8_E3, dim3(256), dim3(256), 0, fluxo_NPU,
        dados.peso, canais_GPU, canais_NPU, programa.B_GPU, forma);
  }
  verificar_orquestracao_HIP(hipGetLastError());
  if (modo_preparo_B == ModoPreparoBE3::ANTECIPADO_FAIXA_APOS_X) grafo.ordenar_fluxo1_apos_fluxo0();
  medicaoPreparo.concluir();
  grafo.iniciar_GPU(1);
  auto *par_ligado = grafo.emprestar_par_ligado_sonda_GPU(fluxo_GPU);
  observacaoHOST::medir_HOST_prefill("E3_faixa_GPU_submissao", [&] {
    grafo.registrar_marco_sonda_GPU(MarcoSondaGPUE3::INICIO_FAIXA_GPU, 1);
    megakernel::prefill_denso::lancar_densa_faixa(dados, 0, canais_GPU, dados.k, dados.n, fluxo_GPU, par_ligado);
    grafo.registrar_marco_sonda_GPU(MarcoSondaGPUE3::FIM_FAIXA_GPU, 1);
    megakernel::prefill_denso::enviar_fluxo_sem_espera(fluxo_GPU);
  });
  const unsigned erro = observacaoHOST::medir_HOST_prefill("E3_preparo_espera_lote", [&] {
    return grafo.esperar_lote(erros);
  });
  if (erro) {
    grafo.gravar_fluxos();
    throw std::runtime_error("quantização X da soma E3 recusada, erro=" + std::to_string(erro));
  }
  grafo.registrar_marco_sonda_GPU(MarcoSondaGPUE3::PREPARO_COMPROVADO);
  // A4.1: pula bo_B.sync quando B já foi sincronizado na montagem (ou no 1º bloco em modo único).
  programa.submeter(!precisa_preparar_B);
  if (precisa_preparar_B) {
    if (controle_B.habilitado()) {
      controle_B.registrar_montagem_unica(camada, operador, dados.peso, canais_GPU, canais_NPU, dados.k, bytes_B);
    } else {
      controle_B.registrar_bloco_legado(bytes_B);
    }
  }
  programa.aguardar_saida();
  observacaoHOST::MedicaoHOSTPrefill medicaoConsumo("E3_consumo_e_prova_HIP");
  grafo.iniciar_GPU(0, true);
  hipLaunchKernelGGL(consumir_Y_escalado_E3, dim3(256), dim3(256), 0, fluxo_NPU,
      programa.C_GPU, dados.escala + canais_GPU, dados.saidaF32,
      static_cast<size_t>(dados.n), canais_GPU, dados.m, canais_NPU, forma.colunas);
  verificar_orquestracao_HIP(hipGetLastError());
  grafo.gravar_fluxos();
  grafo.concluir_consumo_denso();
  medicaoConsumo.concluir();
}

/** Gera os leases exatos da soma densa a partir das alocações com dono.
 * @param alocacoes donos fortes da arena e dos bancos densos
 * @param dados descritores F3 (X, peso, escala, saidaF32)
 * @param erros palavra U32 exclusiva E3
 * @return std::vector<LeaseRegiaoE3> 5 leases nas faixas exigidas pela execução
 * @throws std::invalid_argument dimensão, faixa, dono ou alias inválido
 * @llmdoc Não aloca nem toca o dispositivo; não altera ParametrosDensos. */
inline std::vector<LeaseRegiaoE3> montar_leases_densa_E3(const std::vector<DonoAlocacaoE3> &alocacoes,
    const megakernel::prefill_denso::ParametrosDensos &dados, unsigned *erros) {
  if (dados.m <= 0 || dados.n <= 0 || dados.k <= 0)
    throw std::invalid_argument("dimensões da soma densa E3 inválidas");
  const std::vector<RegiaoUsoE3> regioes{
      {dados.x, size_t(dados.m) * dados.k * sizeof(uint16_t), false},
      {dados.peso, size_t(dados.n) * dados.k * sizeof(int8_t), false},
      {dados.escala, size_t(dados.n) * sizeof(float), false},
      {dados.saidaF32, size_t(dados.m) * dados.n * sizeof(float), true},
      {erros, sizeof(unsigned), true}};
  std::vector<LeaseRegiaoE3> leases;
  leases.reserve(regioes.size());
  for (const auto &regiao : regioes) leases.push_back(arrendar_regiao_E3(alocacoes, regiao.ponteiro, regiao.bytes));
  recusar_alias_escrita_E3(regioes);
  return leases;
}

/** Executa a soma densa com a entrada já gravada (corpo das duas variantes).
 * @param sessao sessão montada
 * @param dados descritores F3
 * @param canais_GPU divisão de canais
 * @param erros palavra exclusiva E3
 * @param leases capacidades fortes
 * @return EstadoOperacaoE3 resultado da operação
 * @llmdoc Não toca o fluxo do pipeline. */
inline EstadoOperacaoE3 operar_soma_densa_E3(SessaoE3 &sessao,
    megakernel::prefill_denso::ParametrosDensos dados, int canais_GPU,
    unsigned *erros, std::vector<LeaseRegiaoE3> leases,
    uint32_t camada = 0u, uint32_t operador = 0u) noexcept {
  return sessao.operar_densa(camada, operador, dados.m, dados.k, dados.n - canais_GPU, dados.n, std::move(leases),
      [dados, canais_GPU, erros, camada, operador](ProgramaEmprestado &programa, ControleSessaoE3 &grafo) {
        executar_corpo_soma_densa_E3(dados, canais_GPU, programa, erros, grafo, camada, operador);
      });
}

/** Soma densa no fio despachante (variante síncrona).
 * @param sessao sessão montada
 * @param fluxo_pipeline stream do pipeline (entrada e publicação por evento)
 * @param dados descritores F3 enfileirados antes no fluxo_pipeline
 * @param canais_GPU divisão de canais
 * @param erros palavra exclusiva E3
 * @param leases capacidades fortes
 * @param camada índice da camada (0..CAMADAS-1)
 * @param operador 0 = DENSA_ENTRADA, 1 = DENSA_SAIDA
 * @return EstadoOperacaoE3 QUIESCENTE com publicação encadeada, ou falha
 * @llmdoc Falha invalida a admissão; drenar/fechar conforme o contrato. */
inline EstadoOperacaoE3 executar_soma_densa_E3(SessaoE3 &sessao, hipStream_t fluxo_pipeline,
    megakernel::prefill_denso::ParametrosDensos dados, int canais_GPU,
    unsigned *erros, std::vector<LeaseRegiaoE3> leases,
    uint32_t camada = 0u, uint32_t operador = 0u) noexcept {
  if (!sessao.gravar_entrada(fluxo_pipeline)) return sessao.obter_estado();
  const auto estado = operar_soma_densa_E3(sessao, dados, canais_GPU, erros, std::move(leases), camada, operador);
  return estado == EstadoOperacaoE3::QUIESCENTE ? sessao.encadear_publicacao(fluxo_pipeline) : estado;
}

/** Entrega a soma densa ao trabalhador dedicado (variante assíncrona).
 * @param sessao sessão montada com trabalhador iniciado
 * @param fluxo_pipeline stream produtor (entrada gravada neste fio)
 * @param dados descritores F3
 * @param canais_GPU divisão de canais
 * @param erros palavra exclusiva E3
 * @param leases capacidades fortes
 * @param camada índice da camada (0..CAMADAS-1)
 * @param operador 0 = DENSA_ENTRADA, 1 = DENSA_SAIDA
 * @return EstadoOperacaoE3 SUBMETENDO se aceita
 * @throws std::logic_error trabalhador ausente ou ocupado
 * @llmdoc Concluir com sessao.aguardar_operacao(fluxo_pipeline). */
inline EstadoOperacaoE3 submeter_soma_densa_E3(SessaoE3 &sessao, hipStream_t fluxo_pipeline,
    megakernel::prefill_denso::ParametrosDensos dados, int canais_GPU,
    unsigned *erros, std::vector<LeaseRegiaoE3> leases,
    uint32_t camada = 0u, uint32_t operador = 0u) {
  auto cedidos = std::make_shared<std::vector<LeaseRegiaoE3>>(std::move(leases));
  auto* telemetriaHOST = observacaoHOST::telemetriaHOSTPrefillAtual;
  const auto comandoHOST = observacaoHOST::comandoHOSTPrefillAtual;
  return sessao.submeter_operacao(fluxo_pipeline, [&sessao, dados, canais_GPU, erros, cedidos,
                                                 telemetriaHOST, comandoHOST, camada, operador]() noexcept {
    observacaoHOST::ContextoHOSTPrefill contextoHOST(telemetriaHOST, comandoHOST);
    return operar_soma_densa_E3(sessao, dados, canais_GPU, erros, std::move(*cedidos), camada, operador);
  });
}
} // namespace cadeia_NPU_E3
