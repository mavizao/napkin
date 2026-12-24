/**
 * Soma real GPU/NPU da entrada GDN da camada 0 sob a sessão E3 persistente.
 * Responsabilidades: cobrir bancos externos por leases, preparar A, lançar a faixa F3 no fluxo 1, executar o programa e
 * consumir C, publicando por evento.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Não altera interface F3, peso INT8, acúmulo ou K128. A capacidade privada é conferida antes de qualquer uso.
 *   Preparo e consumo têm prova HIP explícita; um wait2 mais COMPLETED e FROM_DEVICE precedem o consumo. A espera final
 *   impede reescrever BOs enquanto o consumidor anterior usa C. A faixa complementar é enviada ao runtime logo após o
 *   lançamento, antes da espera do lote do fluxo 0, para correr durante a NPU. B já vem preparado da montagem.
 */
#pragma once
#include "montador_e3.hip.h"
#include "../prefill_denso/lancador_denso.h"

namespace cadeia_NPU_E3 {

/** Confere que o descritor F3 é o da entrada GDN com pesos INT8.
 * @param dados bancos completos F3
 * @return void
 * @throws std::invalid_argument forma diferente de [2048][N][K] ou descritor inválido
 * @llmdoc Chamado antes dos leases, no fio despachante. */
inline void exigir_dados_entrada_E3(const megakernel::prefill_denso::ParametrosDensos &dados) {
  if (dados.m != LINHAS_BLOCO_E3 || dados.n != N_TOTAL_ENTRADA_E3 || dados.k != K_ENTRADA_E3)
    throw std::invalid_argument("dense projection incompatible with the E3 operator");
  megakernel::prefill_denso::validar_densa(dados, megakernel::prefill_denso::ModoSaidaDensa::F32, 0, 0);
}

/** Executa o corpo denso dentro do escopo capturado da sessão.
 * @param dados bancos completos F3; descritores não são donos
 * @param programa vista do programa da sessão
 * @param erros palavra U32 exclusiva E3 coberta por lease
 * @param grafo controle da sessão
 * @return void
 * @throws std::exception contrato, HIP/XRT ou quantização inválida
 * @llmdoc Erro de quantização é lançado depois de gravar os dois fluxos (sem usuário sem evento). Sucesso comprova o
 *   consumo de C e a faixa GPU antes de devolver o corpo. A faixa GPU do fluxo 1 espera o preparo de X no fluxo 0. */
inline void executar_corpo_soma_densa_E3(
    const megakernel::prefill_denso::ParametrosDensos &dados,
    ProgramaEmprestado &programa, unsigned *erros, ControleSessaoE3 &grafo) {
  (void)grafo.obter_admissao_normal();
  programa.validar();
  if (&grafo != &programa.grafo) throw std::logic_error("E3 sum with different sessions");
  const float *escalas = dados.escala + N_FAIXA_GPU_E3;
  validar_consumo(programa.C_GPU, escalas, dados.saidaF32);
  grafo.exigir_lease(dados.x, size_t(dados.m) * dados.k * sizeof(uint16_t));
  grafo.exigir_lease(dados.peso, size_t(dados.n) * leiaute_densas::passo_linha_int8(uint64_t(dados.k)));
  grafo.exigir_lease(dados.escala, size_t(dados.n) * sizeof(float));
  grafo.exigir_lease(dados.saidaF32, size_t(dados.m) * dados.n * sizeof(float));
  grafo.exigir_lease(erros, sizeof(unsigned));
  const auto fluxo_NPU = grafo.obter_fluxo(0), fluxo_GPU = grafo.obter_fluxo(1);
  grafo.obter_controle_B_unico().conferir(dados.peso);
  grafo.aguardar_entrada();
  grafo.iniciar_GPU(0);
  verificar_orquestracao_HIP(hipMemsetAsync(erros, 0, sizeof(unsigned), fluxo_NPU));
  hipLaunchKernelGGL(preparar_X_x1BF16_E3, dim3(256), dim3(256), 0, fluxo_NPU,
      dados.x, programa.A_GPU, erros, programa.forma);
  verificar_orquestracao_HIP(hipGetLastError());
  grafo.ordenar_fluxo1_apos_fluxo0();
  grafo.iniciar_GPU(1);
  megakernel::prefill_denso::lancar_densa_faixa_INT8(dados, N_FAIXA_GPU_E3, fluxo_GPU);
  megakernel::prefill_denso::enviar_fluxo_sem_espera(fluxo_GPU);
  const unsigned erro = grafo.esperar_lote(erros);
  if (erro) {
    grafo.gravar_fluxos();
    throw std::runtime_error("E3 sum X quantization rejected, error=" + std::to_string(erro));
  }
  programa.submeter();
  programa.aguardar_saida();
  grafo.iniciar_GPU(0, true);
  hipLaunchKernelGGL(consumir_Y_escalado_E3, dim3(256), dim3(256), 0, fluxo_NPU,
      programa.C_GPU, escalas, dados.saidaF32);
  verificar_orquestracao_HIP(hipGetLastError());
  grafo.gravar_fluxos();
  grafo.concluir_consumo_denso();
}

/** Gera os leases exatos da soma densa a partir das alocações com dono.
 * @param alocacoes donos fortes da arena e dos bancos densos
 * @param dados descritores F3 (X, peso, escala, saidaF32) já conferidos por exigir_dados_entrada_E3
 * @param erros palavra U32 exclusiva E3
 * @return std::vector<LeaseRegiaoE3> 5 leases nas faixas exigidas pela execução
 * @throws std::invalid_argument faixa, dono ou alias inválido
 * @llmdoc Não aloca nem toca o dispositivo; não altera ParametrosDensos. */
inline std::vector<LeaseRegiaoE3> montar_leases_densa_E3(const std::vector<DonoAlocacaoE3> &alocacoes,
    const megakernel::prefill_denso::ParametrosDensos &dados, unsigned *erros) {
  const std::vector<RegiaoUsoE3> regioes{
      {dados.x, size_t(dados.m) * dados.k * sizeof(uint16_t), false},
      {dados.peso, size_t(dados.n) * leiaute_densas::passo_linha_int8(uint64_t(dados.k)), false},
      {dados.escala, size_t(dados.n) * sizeof(float), false},
      {dados.saidaF32, size_t(dados.m) * dados.n * sizeof(float), true},
      {erros, sizeof(unsigned), true}};
  std::vector<LeaseRegiaoE3> leases;
  leases.reserve(regioes.size());
  for (const auto &regiao : regioes) leases.push_back(arrendar_regiao_E3(alocacoes, regiao.ponteiro, regiao.bytes));
  recusar_alias_escrita_E3(regioes);
  return leases;
}

/** Entrega a soma densa ao trabalhador dedicado.
 * @param sessao sessão montada com trabalhador iniciado
 * @param fluxo_pipeline stream produtor (entrada gravada neste fio)
 * @param dados descritores F3
 * @param erros palavra exclusiva E3
 * @param leases capacidades fortes
 * @return EstadoOperacaoE3 SUBMETENDO se aceita
 * @throws std::logic_error trabalhador ausente ou ocupado
 * @llmdoc Concluir com sessao.aguardar_operacao(fluxo_pipeline). */
inline EstadoOperacaoE3 submeter_soma_densa_E3(SessaoE3 &sessao, hipStream_t fluxo_pipeline,
    const megakernel::prefill_denso::ParametrosDensos &dados, unsigned *erros, std::vector<LeaseRegiaoE3> leases) {
  auto cedidos = std::make_shared<std::vector<LeaseRegiaoE3>>(std::move(leases));
  return sessao.entregar_trabalhador(fluxo_pipeline, [&sessao, dados, erros, cedidos]() noexcept {
    return sessao.operar_densa(std::move(*cedidos), [&](ProgramaEmprestado &programa, ControleSessaoE3 &grafo) {
      executar_corpo_soma_densa_E3(dados, programa, erros, grafo);
    });
  });
}
} // namespace cadeia_NPU_E3
