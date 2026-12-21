/**
 * Orquestração de especialistas MoE pela cadeia E3 em lotes encadeados.
 * Responsabilidades: reunir X da CSR, preparar A/B na GPU, executar programas
 * XRT de porta/expansão/redução e devolver HFP16 e parcelasF32 a F4, com uma
 * espera host↔GPU por especialista e runs NPU de instâncias distintas em voo.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Bancada somente: acumulação BF16/k128 e quantização de ativações
 *   ainda não têm aceite MoE. Não altera agrupamento nem redução final F4.
 *   Invariante de coerência: todo run NPU é submetido depois de uma espera do
 *   fluxo 0 posterior a todo consumidor GPU anterior do C da mesma instância e
 *   a todo preparo do seu A/B; todos os preparos/consumos usam o fluxo 0.
 */
#pragma once
#include "moe_cadeia_e3.hip.h"
#include "programa_e3.hip.h"
#include "../dimensoes_modelo.h"
#include <string>
#include <vector>

namespace cadeia_NPU_E3 {

/** Memórias da operação MoE fornecidas pelo executor.
 * @llmdoc Todas são GPU: reunido possui capacidade_reunido BF16 (>= linhas da
 *   maior forma usada *2560), H possui11M*640 FP16 permutados, Ys possui
 *   11M*2560 FP32; erros aponta a palavra U32 exclusiva E3 (zerada pela
 *   própria operação). latch_produtor é opcional (nulo = ausente): palavra de
 *   erro do produtor da CSR, lida na primeira espera e exigida zero. */
struct TrabalhoMoE {
  const uint16_t *X;
  const uint32_t *tokens;
  const float *coeficientes;
  uint16_t *reunido;
  _Float16 *H;
  float *Ys;
  unsigned *erros;
  const uint32_t *latch_produtor;
  size_t M;
  size_t capacidade_reunido;
};

/** Um especialista ativo já planejado, com as vistas da sua forma.
 * @llmdoc Planejado inteiro depois da primeira espera e antes de qualquer
 *   lançamento, para que erro de contrato nunca deixe trabalho sem evento. */
struct EspecialistaE3 {
  unsigned indice;
  size_t inicio;
  size_t quantidade;
  ProgramaEmprestado porta, expansao, reducao;
};

/** Valida contrato e leases de um especialista antes de qualquer lançamento.
 * @param e especialista planejado
 * @param bancos bancos F3 canônicos
 * @param trabalho memórias da operação
 * @return void
 * @throws std::invalid_argument contrato, forma, sobreposição ou lease inválido
 * @llmdoc Mesmas condições do contrato anterior por especialista. */
inline void validar_especialista_MoE_E3(const EspecialistaE3 &e, const f3moe::BancoExperts &bancos,
    const TrabalhoMoE &trabalho) {
  auto &grafo = e.porta.grafo;
  if (&grafo != &e.expansao.grafo || &grafo != &e.reducao.grafo)
    throw std::logic_error("E3 MoE programs from different sessions");
  e.porta.validar(); e.expansao.validar(); e.reducao.validar();
  const auto &forma = e.porta.forma;
  if (e.indice > dimensoes_modelo::MOE_INDICE_COMPARTILHADO || !e.quantidade || trabalho.M == 0 ||
      trabalho.M > 32768 ||
      e.inicio > trabalho.M * dimensoes_modelo::MOE_PARCELAS ||
      e.quantidade > trabalho.M * dimensoes_modelo::MOE_PARCELAS - e.inicio ||
      e.porta.forma.reducao != dimensoes_modelo::OCULTO || e.expansao.forma.reducao != dimensoes_modelo::OCULTO ||
      e.reducao.forma.reducao != dimensoes_modelo::MOE_INTERMEDIARIO ||
      forma.colunas < dimensoes_modelo::MOE_INTERMEDIARIO ||
      e.expansao.forma.colunas < dimensoes_modelo::MOE_INTERMEDIARIO ||
      e.reducao.forma.colunas < dimensoes_modelo::OCULTO || forma.linhas != e.expansao.forma.linhas ||
      forma.linhas != e.reducao.forma.linhas || forma.colunas != e.expansao.forma.colunas ||
      e.quantidade > static_cast<size_t>(forma.linhas) ||
      trabalho.capacidade_reunido < static_cast<size_t>(forma.linhas) * dimensoes_modelo::OCULTO ||
      !trabalho.X || !trabalho.tokens || !trabalho.coeficientes || !trabalho.reunido ||
      !trabalho.H || !trabalho.Ys || !trabalho.erros ||
      !bancos.gate_w || !bancos.up_w || !bancos.down_w ||
      !bancos.gate_s || !bancos.up_s || !bancos.down_s ||
      e.porta.C_GPU == e.expansao.C_GPU ||
      static_cast<void *>(e.porta.A_GPU) == static_cast<void *>(e.expansao.C_GPU) ||
      static_cast<void *>(e.porta.B_GPU) == static_cast<void *>(e.expansao.C_GPU) ||
      static_cast<void *>(e.expansao.A_GPU) == static_cast<void *>(e.porta.C_GPU) ||
      static_cast<void *>(e.expansao.B_GPU) == static_cast<void *>(e.porta.C_GPU))
    throw std::invalid_argument("invalid E3 MoE contract or overlapping gate/expansion C");
  grafo.exigir_lease(trabalho.X, trabalho.M * dimensoes_modelo::OCULTO * sizeof(uint16_t));
  grafo.exigir_lease(trabalho.tokens, trabalho.M * dimensoes_modelo::MOE_PARCELAS * sizeof(uint32_t));
  grafo.exigir_lease(trabalho.coeficientes, trabalho.M * dimensoes_modelo::MOE_PARCELAS * sizeof(float));
  grafo.exigir_lease(trabalho.reunido, static_cast<size_t>(forma.linhas) * dimensoes_modelo::OCULTO * sizeof(uint16_t));
  grafo.exigir_lease(trabalho.H,
      trabalho.M * dimensoes_modelo::MOE_PARCELAS * dimensoes_modelo::MOE_INTERMEDIARIO * sizeof(_Float16));
  grafo.exigir_lease(trabalho.Ys, trabalho.M * dimensoes_modelo::MOE_PARCELAS * dimensoes_modelo::OCULTO * sizeof(float));
  grafo.exigir_lease(trabalho.erros, sizeof(unsigned));
  grafo.exigir_lease(bancos.gate_w, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_PESO);
  grafo.exigir_lease(bancos.up_w, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_PESO);
  grafo.exigir_lease(bancos.down_w, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_PESO);
  grafo.exigir_lease(bancos.gate_s, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_ESCALA);
  grafo.exigir_lease(bancos.up_s, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_ESCALA);
  grafo.exigir_lease(bancos.down_s, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_ESCALA);
}

/** Enfileira X reunido e A/B de porta e expansão de um especialista (sem espera).
 * @param e especialista validado
 * @param bancos bancos F3
 * @param trabalho memórias da operação
 * @return void
 * @throws std::runtime_error erro HIP de lançamento
 * @llmdoc Escreve reunido e A/B de porta/expansão; os runs anteriores dessas
 *   instâncias já foram aguardados pelo host. */
inline void enfileirar_entrada_especialista_E3(const EspecialistaE3 &e, const f3moe::BancoExperts &bancos,
    const TrabalhoMoE &trabalho) {
  auto &grafo = e.porta.grafo;
  const auto fluxo = grafo.obter_fluxo(0);
  const size_t base_peso = static_cast<size_t>(e.indice) * f3moe::BYTES_PESO;
  const size_t base_escala = static_cast<size_t>(e.indice) * f3moe::BYTES_ESCALA;
  grafo.iniciar_GPU(0);
  hipLaunchKernelGGL(reunir_X_CSR, dim3(256), dim3(256), 0, fluxo,
      trabalho.X, trabalho.tokens, e.inicio, e.quantidade, trabalho.M, size_t(dimensoes_modelo::OCULTO),
      static_cast<size_t>(e.porta.forma.linhas), trabalho.reunido, trabalho.erros);
  hipLaunchKernelGGL(preparar_X_x1BF16_E3, dim3(256), dim3(256), 0, fluxo,
      trabalho.reunido, size_t(dimensoes_modelo::OCULTO), e.porta.forma.linhas, e.porta.A_GPU, trabalho.erros,
      e.porta.forma);
  hipLaunchKernelGGL((preparar_B_MXFP4_E3<dimensoes_modelo::OCULTO, dimensoes_modelo::MOE_INTERMEDIARIO, 8>),
      dim3(256), dim3(256), 0, fluxo,
      bancos.gate_w + base_peso, bancos.gate_s + base_escala, e.porta.B_GPU,
      e.porta.forma.colunas, e.porta.forma.colunas_unidade, trabalho.erros);
  hipLaunchKernelGGL(preparar_X_x1BF16_E3, dim3(256), dim3(256), 0, fluxo,
      trabalho.reunido, size_t(dimensoes_modelo::OCULTO), e.expansao.forma.linhas, e.expansao.A_GPU, trabalho.erros,
      e.expansao.forma);
  hipLaunchKernelGGL((preparar_B_MXFP4_E3<dimensoes_modelo::OCULTO, dimensoes_modelo::MOE_INTERMEDIARIO, 8>),
      dim3(256), dim3(256), 0, fluxo,
      bancos.up_w + base_peso, bancos.up_s + base_escala, e.expansao.B_GPU,
      e.expansao.forma.colunas, e.expansao.forma.colunas_unidade, trabalho.erros);
  verificar_orquestracao_HIP(hipGetLastError());
}

/** Enfileira consumo de porta/expansão em H e o preparo da redução (sem espera).
 * @param e especialista cujos runs de porta/expansão já foram aguardados
 * @param bancos bancos F3
 * @param trabalho memórias da operação
 * @return void
 * @throws std::runtime_error erro HIP de lançamento
 * @llmdoc Escreve H (faixa do especialista) e A/B da redução. */
inline void enfileirar_meio_especialista_E3(const EspecialistaE3 &e, const f3moe::BancoExperts &bancos,
    const TrabalhoMoE &trabalho) {
  auto &grafo = e.porta.grafo;
  const auto fluxo = grafo.obter_fluxo(0);
  const size_t base_peso = static_cast<size_t>(e.indice) * f3moe::BYTES_PESO;
  const size_t base_escala = static_cast<size_t>(e.indice) * f3moe::BYTES_ESCALA;
  grafo.iniciar_GPU(0, true);
  hipLaunchKernelGGL(consumir_gate_up_MoE, dim3(256), dim3(256), 0, fluxo,
      e.porta.C_GPU, e.expansao.C_GPU, trabalho.H, e.inicio, e.quantidade, e.porta.forma.colunas);
  hipLaunchKernelGGL(preparar_H_FP16_E3, dim3(256), dim3(256), 0, fluxo,
      trabalho.H, e.inicio, e.quantidade, e.reducao.A_GPU, trabalho.erros, e.reducao.forma);
  hipLaunchKernelGGL((preparar_B_MXFP4_E3<dimensoes_modelo::MOE_INTERMEDIARIO, dimensoes_modelo::OCULTO, 4>),
      dim3(256), dim3(256), 0, fluxo,
      bancos.down_w + base_peso, bancos.down_s + base_escala, e.reducao.B_GPU,
      e.reducao.forma.colunas, e.reducao.forma.colunas_unidade, trabalho.erros);
  verificar_orquestracao_HIP(hipGetLastError());
}

/** Enfileira o consumo da redução em Ys com coeficientes (sem espera).
 * @param e especialista cujo run de redução já foi aguardado
 * @param trabalho memórias da operação
 * @return void
 * @throws std::runtime_error erro HIP de lançamento
 * @llmdoc Coberto pela próxima espera do fluxo 0 ou pela publicação. */
inline void enfileirar_saida_especialista_E3(const EspecialistaE3 &e, const TrabalhoMoE &trabalho) {
  auto &grafo = e.reducao.grafo;
  grafo.iniciar_GPU(0, true);
  hipLaunchKernelGGL(consumir_down_MoE, dim3(256), dim3(256), 0, grafo.obter_fluxo(0),
      e.reducao.C_GPU, trabalho.coeficientes, trabalho.Ys, e.inicio, e.quantidade, e.reducao.forma.colunas);
  verificar_orquestracao_HIP(hipGetLastError());
}

/** Exige palavra de erro zero após a espera de um lote.
 * @param erro valor lido pela espera
 * @param lote rótulo do lote
 * @return void
 * @throws std::runtime_error erro de preparo
 * @llmdoc Lançada só depois da espera: nenhum usuário fica sem prova. */
inline void exigir_lote_sem_erro_E3(unsigned erro, const char *lote) {
  if (erro) throw std::runtime_error(std::string("E3 MoE preparation rejected in batch ") + lote + ", error=" + std::to_string(erro));
}

/** Executa todos os especialistas planejados em lotes encadeados.
 * @param especialistas lista planejada e validada, na ordem canônica
 * @param bancos bancos F3
 * @param trabalho memórias da operação
 * @return void
 * @throws std::exception HIP, XRT ou erro de preparo
 * @llmdoc Esperas host↔GPU: 1 antes do primeiro par porta/expansão + 1 por
 *   especialista (cobre consumo de redução anterior, meio do atual e entrada do
 *   próximo). Runs: até três em voo (redução i, porta/expansão i+1), cada um
 *   aguardado uma vez. Último consumo de redução fica para a publicação. */
inline void executar_lotes_MoE_E3(const std::vector<EspecialistaE3> &especialistas,
    const f3moe::BancoExperts &bancos, const TrabalhoMoE &trabalho) {
  recusar_execucao_por_lifetime_E3();
  if (especialistas.empty()) return;
  auto &grafo = especialistas.front().porta.grafo;
  enfileirar_entrada_especialista_E3(especialistas[0], bancos, trabalho);
  exigir_lote_sem_erro_E3(grafo.esperar_lote(trabalho.erros), "initial input");
  auto porta0 = especialistas[0].porta, expansao0 = especialistas[0].expansao;
  porta0.submeter(); expansao0.submeter();
  porta0.aguardar_saida(); expansao0.aguardar_saida();
  for (size_t i = 0; i < especialistas.size(); ++i) {
    const bool proximo = i + 1 < especialistas.size();
    if (i) enfileirar_saida_especialista_E3(especialistas[i - 1], trabalho);
    enfileirar_meio_especialista_E3(especialistas[i], bancos, trabalho);
    if (proximo) enfileirar_entrada_especialista_E3(especialistas[i + 1], bancos, trabalho);
    exigir_lote_sem_erro_E3(grafo.esperar_lote(trabalho.erros), "especialista");
    auto reducao = especialistas[i].reducao;
    reducao.submeter();
    if (proximo) {
      auto porta = especialistas[i + 1].porta, expansao = especialistas[i + 1].expansao;
      porta.submeter(); expansao.submeter();
      reducao.aguardar_saida();
      porta.aguardar_saida(); expansao.aguardar_saida();
    } else {
      reducao.aguardar_saida();
    }
  }
  enfileirar_saida_especialista_E3(especialistas.back(), trabalho);
}
} // namespace cadeia_NPU_E3
