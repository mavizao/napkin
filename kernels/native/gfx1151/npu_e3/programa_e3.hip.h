/**
 * Controle da sessão NPU E3 persistente e vistas internas de programas.
 * Responsabilidades: admitir operações por lease e evento, reter leases até a
 * prova, possuir fluxos/eventos/palavras host e registrar cada usuário GPU/XRT.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc A entrada GDN camada0 exige capacidade privada com donos reais e plano
 *   finito, que começa sem comando e soma de 1 a 128 por requisição, no cabeçalho dela, devolvendo-os se a requisição for
 *   recusada antes do primeiro bloco. Reuso exige COMPLETED, FROM_DEVICE e prova do consumidor HIP anterior.
 *   INDETERMINADO retém o owner; erro ou timeout nunca se convertem em fence.
 */
#pragma once
#include "cadeia_e3.hip.h"
#include "../dimensoes_modelo.h"
#include "../prefill_denso/lancador_denso.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace megakernel::prefill_grande::npu { class CoordenadorPrefillE3; }

namespace cadeia_NPU_E3 {

/** Confere o resultado de uma chamada HIP.
 * @param codigo resultado HIP
 * @return void
 * @throws std::runtime_error erro HIP
 * @llmdoc Não cancela nem confirma usuários em caso de erro. */
inline void verificar_orquestracao_HIP(hipError_t codigo) {
  if (codigo != hipSuccess) throw std::runtime_error(hipGetErrorString(codigo));
}

/** Estados do grafo, separados do enum ERT e da origem do timeout. */
enum class EstadoOperacaoE3 {
  VAZIO, MONTAGEM, PREPARO_GPU, PUBLICACAO_XRT, SUBMETENDO,
  NPU_EM_VOO, PUBLICACAO_C, CONSUMO_GPU, QUIESCENTE,
  QUIESCENTE_COM_FALHA, INDETERMINADO, LIBERANDO,
  FALHA_LIBERACAO
};

/** Lease de uma faixa de uma alocação realmente possuída pelo executor.
 * @llmdoc O shared_ptr deve possuir a alocação, não ser um alias com deleter
 *   vazio. Os usuários anteriores do pipeline ficam ordenados pelo evento de
 *   entrada; o cedente não enfileira novos usuários das faixas cedidas antes do
 *   evento de publicação. Manter a alocação viva sozinho não é cerca. */
class LeaseRegiaoE3 {
  std::shared_ptr<const void> dono;
  uintptr_t inicio = 0;
  size_t bytes = 0;
public:
  /** Vincula a faixa ao dono forte da alocação.
   * @param proprietario capacidade que libera a alocação somente no último lease
   * @param endereco início da faixa GPU ou host pertencente à capacidade
   * @param tamanho capacidade em bytes
   * @throws std::invalid_argument dono ou faixa inválidos
   * @llmdoc A associação faixa/alocação é contrato do alocador do pipeline;
   *   não é descobrível a partir de um ponteiro GPU cru. */
  LeaseRegiaoE3(std::shared_ptr<const void> proprietario, const void *endereco, size_t tamanho)
      : dono(std::move(proprietario)), inicio(reinterpret_cast<uintptr_t>(endereco)), bytes(tamanho) {
    if (!dono || !inicio || !bytes || bytes > UINTPTR_MAX - inicio)
      throw std::invalid_argument("E3 lease without valid owner/range");
  }
  LeaseRegiaoE3(const LeaseRegiaoE3 &) = delete;
  LeaseRegiaoE3 &operator=(const LeaseRegiaoE3 &) = delete;
  /** Transfere a capacidade de uma faixa sem copiar a cessão exclusiva.
   * @param outro capacidade cedida
   * @return LeaseRegiaoE3 capacidade recebida
   * @llmdoc O dono da memória continua forte no destino. */
  LeaseRegiaoE3(LeaseRegiaoE3 &&outro) noexcept = default;
  /** Transfere uma faixa para o recipiente de leases da operação.
   * @param outro capacidade cedida
   * @return LeaseRegiaoE3& capacidade recebida
   * @llmdoc Só pode substituir lease antes de qualquer usuário do recipiente. */
  LeaseRegiaoE3 &operator=(LeaseRegiaoE3 &&outro) noexcept = default;

  /** Confere que um uso está integralmente coberto pela faixa.
   * @param endereco primeiro byte usado
   * @param tamanho tamanho do uso
   * @return bool cobertura integral
   * @llmdoc Não aceita apenas igualdade do primeiro ponteiro com tamanho maior. */
  bool cobre(const void *endereco, size_t tamanho) const noexcept {
    const auto valor = reinterpret_cast<uintptr_t>(endereco);
    return dono && tamanho && valor >= inicio && valor - inicio <= bytes && tamanho <= bytes - (valor - inicio);
  }
};

/** Alocação inteira do executor com seu dono forte.
 * @llmdoc dono libera a memória somente no último shared_ptr; alias com deleter
 *   vazio é proibido. inicio/bytes descrevem a alocação INTEIRA, não um uso. */
struct DonoAlocacaoE3 {
  std::shared_ptr<const void> dono;
  const void *inicio = nullptr;
  size_t bytes = 0;
};

/** @llmdoc Blocos M2048 máximos de um prompt único na entrada: 128 × 2048 = 262144 tokens de contexto. */
inline constexpr uint32_t BLOCOS_ENTRADA_E3_MAX = 128;
/** Capacidade privada da entrada GDN, com donos integrais e contagem finita.
 * @llmdoc Só o coordenador emite após conferir política, artefatos v2 e faixas
 *   reais. Não existe construtor público, flag de força nem autorização global.
 *   A contagem começa em zero e muda só por ampliar_sessao e
 *   recolher_sessao, chamadas pelo coordenador entre prompts, com o trabalhador
 *   sem operação pendente; o contador é atômico porque o trabalhador o lê. */
class AdmissaoNormalEntradaE3 final {
  std::vector<DonoAlocacaoE3> alocacoes;
  std::atomic<uint32_t> comandos{0};
  friend class ::megakernel::prefill_grande::npu::CoordenadorPrefillE3;
  /** Emite a capacidade da sessão aberta, sem comando admitido até o primeiro cabeçalho.
   * @param donos alocações reais do mesmo HOST, pesos e arena
   * @return AdmissaoNormalEntradaE3 capacidade com zero comandos, ampliável por requisição
   * @throws std::invalid_argument dono ausente ou sem faixa integral
   * @llmdoc Construtor privado exclusivo do coordenador. As guardas por operação
   *   (ordinal, COMPLETED/FROM_DEVICE, consumidor HIP e join) continuam iguais. */
  explicit AdmissaoNormalEntradaE3(std::vector<DonoAlocacaoE3> donos) : alocacoes(std::move(donos)) {
    if(alocacoes.empty()) throw std::invalid_argument("E3 session admission without real owners");
    for(const auto& alocacao:alocacoes)
      if(!alocacao.dono || !alocacao.inicio || !alocacao.bytes)
        throw std::invalid_argument("E3 session admission without full owner/range");
  }
  /** Acrescenta à capacidade os comandos do prefixo de uma nova requisição da sessão aberta.
   * @param quantidade blocos M2048 do prefixo da requisição, de1 a BLOCOS_ENTRADA_E3_MAX
   * @return void
   * @throws std::invalid_argument quantidade fora de1..BLOCOS_ENTRADA_E3_MAX ou estouro do contador
   * @llmdoc O coordenador só chama com todos os comandos anteriores consumidos e
   *   antes do primeiro bloco da requisição; o contador nunca reinicia. O teto por requisição é o do prompt
   *   único (128 comandos, contexto de 262144 tokens). */
  void ampliar_sessao(uint32_t quantidade) {
    const uint32_t atual=comandos.load();
    if(quantidade<1 || quantidade>BLOCOS_ENTRADA_E3_MAX || atual>UINT32_MAX-quantidade)
      throw std::invalid_argument("E3 session expansion outside1..128 commands or with overflow");
    comandos.store(atual+quantidade);
  }
  /** Devolve os comandos de uma requisição da sessão aberta recusada antes do primeiro bloco.
   * @param quantidade os mesmos blocos M2048 somados por ampliar_sessao no cabeçalho dela, de1 a
   *   BLOCOS_ENTRADA_E3_MAX
   * @return void
   * @throws std::invalid_argument quantidade fora de1..BLOCOS_ENTRADA_E3_MAX ou maior que a capacidade atual
   * @llmdoc O coordenador só chama sem nenhum comando da requisição submetido (identidade igual aos
   *   consumidos anteriores); a capacidade volta exatamente ao valor de antes do cabeçalho. */
  void recolher_sessao(uint32_t quantidade) {
    const uint32_t atual=comandos.load();
    if(quantidade<1 || quantidade>BLOCOS_ENTRADA_E3_MAX || quantidade>atual)
      throw std::invalid_argument("E3 session collection outside 1..128 commands or above capacity");
    comandos.store(atual-quantidade);
  }
public:
  /** Consulta o limite de comandos da capacidade privada.
   * @return uint32_t quantidade exata declarada antes dos recursos (na sessão aberta, o total acumulado)
   * @llmdoc Não renova nem amplia a capacidade durante a requisição. Na sessão
   *   aberta devolve o total acumulado até o cabeçalho da requisição atual. */
  uint32_t obter_comandos_previstos() const noexcept { return comandos.load(); }
  AdmissaoNormalEntradaE3(const AdmissaoNormalEntradaE3 &) = delete;
  AdmissaoNormalEntradaE3 &operator=(const AdmissaoNormalEntradaE3 &) = delete;
};

/** Mantém a recusa padrão, exceto para a capacidade privada qualificada.
 * @param admissao capacidade do plano GDN M2048, ou nulo no caminho bloqueado
 * @return void
 * @throws std::logic_error rota não qualificada
 * @llmdoc O ponteiro não concede autoridade a outras formas. */
inline void exigir_admissao_normal_E3(const AdmissaoNormalEntradaE3 *admissao) {
  if (!admissao)
    throw std::logic_error("E3 blocked: route without private GDN admission layer0 M2048 and finite plan; "
                           "no resource was admitted");
}

/** Gera lease de uma faixa contida integralmente em exatamente uma alocação.
 * @param alocacoes alocações com dono declaradas pelo pipeline
 * @param ponteiro primeiro byte da faixa
 * @param bytes tamanho da faixa
 * @return LeaseRegiaoE3 lease com o dono da alocação que contém a faixa
 * @throws std::invalid_argument faixa/alocação inválida, ausente ou ambígua
 * @llmdoc Não descobre dono por ponteiro cru: só aceita o que o pipeline
 *   declarou. Duas alocações declaradas contendo a mesma faixa são recusadas. */
inline LeaseRegiaoE3 arrendar_regiao_E3(const std::vector<DonoAlocacaoE3> &alocacoes,
    const void *ponteiro, size_t bytes) {
  const auto valor = reinterpret_cast<uintptr_t>(ponteiro);
  if (!valor || !bytes || bytes > UINTPTR_MAX - valor)
    throw std::invalid_argument("E3 range null, empty or overflowing");
  const DonoAlocacaoE3 *encontrada = nullptr;
  for (const auto &alocacao : alocacoes) {
    const auto inicio = reinterpret_cast<uintptr_t>(alocacao.inicio);
    if (!alocacao.dono || !inicio || !alocacao.bytes || alocacao.bytes > UINTPTR_MAX - inicio)
      throw std::invalid_argument("E3 allocation declared without valid owner/range");
    if (valor >= inicio && valor - inicio <= alocacao.bytes && bytes <= alocacao.bytes - (valor - inicio)) {
      if (encontrada) throw std::invalid_argument("E3 range contained in two declared allocations");
      encontrada = &alocacao;
    }
  }
  if (!encontrada) throw std::invalid_argument("E3 range outside every owned allocation");
  return LeaseRegiaoE3(encontrada->dono, ponteiro, bytes);
}

/** Instantâneo de diagnóstico da última operação (ou montagem) após seu retorno.
 * @llmdoc Cópia host; não é observável de quiescência nem autoriza liberação. */
struct ResultadoOperacaoE3 {
  EstadoOperacaoE3 estado = EstadoOperacaoE3::VAZIO;
  std::exception_ptr falha;
  std::exception_ptr falha_diagnostico;
  std::string origem;
  uint64_t identidade_comando = 0;
  ert_cmd_state estado_ERT = ERT_CMD_STATE_NEW;
  uint64_t comandos_previstos = 0;
  uint64_t comandos_consumidos = 0;
  uint64_t sincronizacoes_B = 0;  ///< quantidade real de syncs TO_DEVICE do BO B na sessão
};

/** Desfecho do término explícito da sessão.
 * @llmdoc Só DESTRUIDA permite ao pipeline liberar as alocações cedidas. Os
 *   outros dois retêm a sessão viva com todos os leases ainda não comprovados. */
enum class DesfechoFechamentoE3 { DESTRUIDA, RETIDA_COM_USUARIO, FALHA_LIBERACAO };

/** Destinos host fixados (pinned) das cópias que entram nas esperas da sessão.
 * @llmdoc Alocados por hipHostMalloc na montagem: cópia D2H para memória
 *   paginável seria uma espera escondida, por isso é proibida aqui. */
struct PalavrasHostE3 {
  unsigned erro;
};

/** Controle da sessão persistente: admissão, leases por operação, fluxos e esperas.
 * @llmdoc Montagem uma vez; cada operação cede leases, entra por evento do fluxo
 *   do pipeline e publica por evento ao mesmo fluxo. A densa comprova também
 *   o consumidor HIP antes do retorno para autorizar reuso finito dos BOs.
 *   Fluxo com trabalho "enfileirado" (sem evento posterior) é usuário não
 *   comprovado; "publicado" tem evento gravado depois do último uso e é
 *   comprovado pela próxima espera do fluxo 0. Leases de operações publicadas
 *   ficam retidos até essa prova. Toda falha invalida a admissão; falha não
 *   fatal é drenada por chamada explícita (drenar). Não possui destrutor público.
 *   Fio despachante: gravar_entrada/encadear_publicacao/obter_*; todo o resto
 *   roda no escopo (despachante ou trabalhador dedicado, nunca os dois). */
class ControleSessaoE3 {
  struct Fluxo {
    hipStream_t identificador = nullptr;
    hipEvent_t evento = nullptr;
    uint64_t geracao = 0;
    uint64_t gravada = 0;
    uint64_t comprovada = 0;
  };
  /** Leases de uma operação encerrada, retidos até a prova das gerações dos dois fluxos.
   * @llmdoc Soltos só quando comprovada[0]>=geracao0 e comprovada[1]>=geracao1, */
  struct LoteRetidoE3 {
    std::vector<LeaseRegiaoE3> leases;
    uint64_t geracao0;
    uint64_t geracao1;
  };
  std::shared_ptr<const AdmissaoNormalEntradaE3> admissao_normal;
  std::array<Fluxo, 2> fluxos;
  hipEvent_t evento_entrada = nullptr;
  uint64_t geracao1_unida = 0;
  uint64_t geracao1_coberta_por_evento0 = 0;
  PalavrasHostE3 *palavras = nullptr;
  std::vector<LeaseRegiaoE3> leases_operacao;
  std::vector<LoteRetidoE3> leases_aguardando;
  std::vector<xrt::run *> runs_em_voo;
  bool escopo = false;
  bool admissao = false;
  bool montada = false;
  bool entrada_gravada = false;
  bool publicacao_pronta = false;
  bool transferencia_pendente = false;
  bool start_pendente = false;
  bool prova_falhou = false;
  uint64_t identidade_comando = 0;
  uint64_t comando_sincronizado = 0;  ///< ordinal cujo FROM_DEVICE terminou sem erro
  uint64_t comandos_consumidos = 0;  ///< ordinal cujo consumidor HIP foi comprovado
  std::exception_ptr falha;
  std::exception_ptr falha_diagnostico;
  std::string origem;
  ert_cmd_state estado_ERT = ERT_CMD_STATE_NEW;
  std::atomic_flag controle = ATOMIC_FLAG_INIT;
  std::atomic<EstadoOperacaoE3> estado{EstadoOperacaoE3::VAZIO};
  ControladorBUnicoE3 controle_B_unico;  ///< preparo e sincronização únicos de B
  static constexpr uint32_t prazo_controle_E3_ms = 20000;

  /** Fluxo com trabalho enfileirado depois do último evento gravado.
   * @param indice fluxo
   * @return bool usuário sem evento posterior
   * @llmdoc Geração incrementada ANTES de cada API que enfileira. */
  bool enfileirado(size_t indice) const noexcept { return fluxos[indice].geracao > fluxos[indice].gravada; }

  /** Fluxo com evento gravado ainda não comprovado por espera.
   * @param indice fluxo
   * @return bool publicação sem prova
   * @llmdoc O fluxo 1 só é comprovado pela espera de um evento do fluxo 0
   *   gravado depois da união que cobre a sua geração. */
  bool publicado(size_t indice) const noexcept { return fluxos[indice].gravada > fluxos[indice].comprovada; }

  /** Marca trabalho novo num fluxo antes da API que o enfileira.
   * @param indice fluxo
   * @return void
   * @llmdoc No fluxo 1, invalida automaticamente a união anterior: a geração
   *   nova fica acima de geracao1_unida até a próxima união. */
  void marcar(size_t indice) noexcept { ++fluxos[indice].geracao; }

  /** Indica usuário não comprovado que impede classificar a falha como liberável.
   * @return bool existe NPU/transferência/fluxo sem evento posterior ao último uso
   * @llmdoc Fluxo 1 gravado e não unido ao fluxo 0 também conta como pendente,
   *   para manter o invariante de que a prova do fluxo 0 cobre o fluxo 1. */
  bool usuario_pendente() const noexcept {
    if (!runs_em_voo.empty() || transferencia_pendente || start_pendente) return true;
    if (enfileirado(0) || enfileirado(1)) return true;
    return publicado(1) && fluxos[1].gravada > geracao1_unida;
  }

  /** Grava o evento do fluxo depois do último uso enfileirado.
   * @param indice fluxo proprietário
   * @return void
   * @throws std::runtime_error erro HIP, mantendo a geração não gravada
   * @llmdoc Gravar não é prova. No fluxo 0, registra qual geração do fluxo 1
   *   (já unida) o evento cobre. */
  void gravar(size_t indice) {
    auto &fluxo = fluxos[indice];
    verificar_orquestracao_HIP(hipEventRecord(fluxo.evento, fluxo.identificador));
    fluxo.gravada = fluxo.geracao;
    if (indice == 0) geracao1_coberta_por_evento0 = geracao1_unida;
  }

  /** Une ao fluxo 0, por evento, todo trabalho do fluxo 1 ainda não unido.
   * @return void
   * @throws std::runtime_error erro HIP
   * @llmdoc Sempre que o fluxo 1 tiver geração acima da última união, grava o
   *   seu evento e enfileira hipStreamWaitEvent no fluxo 0 (sem espera no host). */
  void unir_fluxo1() {
    if (enfileirado(1)) gravar(1);
    if (fluxos[1].gravada <= geracao1_unida) return;
    marcar(0);
    verificar_orquestracao_HIP(hipStreamWaitEvent(fluxos[0].identificador, fluxos[1].evento, 0));
    geracao1_unida = fluxos[1].gravada;
  }

  /** Solta os lotes de leases cujas gerações estão comprovadas nos dois fluxos.
   * @return void
   * @llmdoc Lote com qualquer geração não comprovada permanece retido. A
   *   compactação não aloca: falha de memória não destrói leases pendentes. */
  void soltar_lotes_comprovados() {
    leases_aguardando.erase(std::remove_if(leases_aguardando.begin(), leases_aguardando.end(),
        [this](const LoteRetidoE3 &lote) noexcept {
          return lote.geracao0 <= fluxos[0].comprovada && lote.geracao1 <= fluxos[1].comprovada;
        }), leases_aguardando.end());
  }

  /** Espera o evento do fluxo 0 e declara comprovado só o que ele cobre.
   * @return void
   * @throws std::runtime_error erro HIP; erro da própria espera é fatal
   * @llmdoc Espera normal de prova host↔GPU da sessão.
   *   Fluxo 1 é declarado comprovado até a geração unida antes da gravação
   *   do evento esperado, nunca além. */
  void esperar_fluxo0() {
    if (!enfileirado(0) && !publicado(0)) return;
    verificar_orquestracao_HIP(hipGetLastError());
    if (enfileirado(0)) gravar(0);
    const uint64_t geracao0 = fluxos[0].gravada, geracao1 = geracao1_coberta_por_evento0;
    hipError_t codigo;
    try { codigo = hipEventSynchronize(fluxos[0].evento); }
    catch (...) { prova_falhou = true; throw; }
    if (codigo != hipSuccess) { prova_falhou = true; verificar_orquestracao_HIP(codigo); }
    if (fluxos[0].comprovada < geracao0) fluxos[0].comprovada = geracao0;
    if (fluxos[1].comprovada < geracao1) fluxos[1].comprovada = geracao1;
    soltar_lotes_comprovados();
  }

  /** Espera um run com wait2, classificando toda exceção da espera como fatal.
   * @param comando run em voo
   * @return bool true se retornou no_timeout; false se timeout HOST
   * @throws std::exception qualquer exceção da própria espera (fatal)
   * @llmdoc Timeout HOST não é término: o run segue em voo. */
  bool esperar_run(xrt::run &comando) {
    std::cv_status retorno;
    try { retorno = comando.wait2(std::chrono::milliseconds(prazo_controle_E3_ms)); }
    catch (...) { prova_falhou = true; throw; }
    if (retorno == std::cv_status::timeout) { origem = "TIMEOUT_HOST"; return false; }
    return true;
  }

  /** Exige ERT_CMD_STATE_COMPLETED depois de um wait2 que retornou no_timeout.
   * @param comando run aguardado
   * @return void
   * @throws std::runtime_error estado diferente de COMPLETED ou falha ao consultá-lo
   * @llmdoc no_timeout sozinho não é término: ERROR/ABORT/TIMEOUT/NORESPONSE ou
   *   qualquer outro estado não têm contrato versionado de fence do driver, então
   *   são falha fatal (dono retido). O estado lido fica em estado_ERT. */
  void exigir_run_concluido(xrt::run &comando) {
    ert_cmd_state lido;
    try { lido = comando.state(); }
    catch (...) { prova_falhou = true; throw; }
    estado_ERT = lido;
    if (lido != ERT_CMD_STATE_COMPLETED) {
      prova_falhou = true;
      throw std::runtime_error("E3 run returned from wait2 without COMPLETED (ERT=" +
                               std::to_string(static_cast<int>(lido)) + "); owner retained");
    }
  }

protected:
  /** Constrói somente estado host e conserva a capacidade privada.
   * @param permissao capacidade qualificada
   * @return ControleSessaoE3 controlador sem recursos
   * @llmdoc Aquisição acontece dentro do escopo de montagem do owner concreto. */
  explicit ControleSessaoE3(std::shared_ptr<const AdmissaoNormalEntradaE3> permissao)
      : admissao_normal(std::move(permissao)) {}
  /** Destrói somente após fechamento explícito do owner concreto.
   * @return void
   * @llmdoc Protegido, nunca chamado ao retornar erro de uma operação. */
  ~ControleSessaoE3() = default;

  /** Executa montagem ou operação sob o controle serial exclusivo.
   * @param montagem true para a montagem única da sessão
   * @param leases capacidades da operação (vazio na montagem)
   * @param corpo etapa sem owners locais de dispositivo
   * @return EstadoOperacaoE3 estado resultante da sessão
   * @llmdoc Operação só com sessão montada, QUIESCENTE, entrada gravada e
   *   publicação anterior encadeada. Sucesso move os leases para a fila
   *   aguardando prova e deixa a publicação pronta para encadear. Qualquer
   *   falha invalida a admissão: QUIESCENTE_COM_FALHA (sem usuário pendente,
   *   só fechar) ou INDETERMINADO (reter; drenar se não for fatal). */
  template<class Corpo> EstadoOperacaoE3 executar_escopo(bool montagem,
      std::vector<LeaseRegiaoE3> leases, Corpo &&corpo) noexcept {
    if (controle.test_and_set(std::memory_order_acquire)) return estado.load();
    const auto atual = estado.load();
    const bool admitida = montagem ? (atual == EstadoOperacaoE3::VAZIO && !montada)
        : (montada && atual == EstadoOperacaoE3::QUIESCENTE && entrada_gravada && !publicacao_pronta);
    if (escopo || !admitida || montagem != leases.empty()) {
      devolver_controle();
      return atual;
    }
    escopo = true;
    admissao = true;
    falha = nullptr;
    falha_diagnostico = nullptr;
    estado = EstadoOperacaoE3::MONTAGEM;
    leases_operacao = std::move(leases);
    try {
      // Reserva antes de qualquer usuário: a retenção posterior não pode alocar.
      if (!montagem) leases_aguardando.reserve(leases_aguardando.size() + 1);
      corpo();
      if (usuario_pendente()) throw std::logic_error("E3 stage returned with unproven user");
      if (montagem) montada = true;
      else publicacao_pronta = true;
      estado = EstadoOperacaoE3::QUIESCENTE;
    } catch (const xrt::run::command_error &erro) {
      capturar_falha();
      try { estado_ERT = erro.get_command_state(); }
      catch (...) { falha_diagnostico = std::current_exception(); }
    } catch (...) {
      capturar_falha();
    }
    if (estado != EstadoOperacaoE3::INDETERMINADO && !leases_operacao.empty()) {
      if (publicado(0) || publicado(1))
        leases_aguardando.push_back({std::move(leases_operacao), fluxos[0].gravada, fluxos[1].gravada});
      leases_operacao.clear();
    }
    admissao = false;
    escopo = false;
    const auto resultado = estado.load();
    devolver_controle();
    return resultado;
  }

  /** Cria fluxos, eventos e palavras host fixadas, armazenando cada aquisição.
   * @return void
   * @throws std::exception falha HIP; aquisições parciais ficam no controle
   * @llmdoc Chamado uma vez dentro do escopo de montagem. */
  void montar_controle() {
    (void)obter_admissao_normal();
    exigir_escopo();
    for (auto &fluxo : fluxos) {
      if (!fluxo.identificador) verificar_orquestracao_HIP(hipStreamCreateWithFlags(&fluxo.identificador, hipStreamNonBlocking));
      if (!fluxo.evento) verificar_orquestracao_HIP(hipEventCreateWithFlags(&fluxo.evento, hipEventDisableTiming));
    }
    if (!evento_entrada) verificar_orquestracao_HIP(hipEventCreateWithFlags(&evento_entrada, hipEventDisableTiming));
    if (!palavras) {
      void *memoria = nullptr;
      verificar_orquestracao_HIP(hipHostMalloc(&memoria, sizeof(PalavrasHostE3), hipHostMallocDefault));
      palavras = static_cast<PalavrasHostE3 *>(memoria);
    }
  }

  /** Inicia fechamento somente sem escopo, sem usuário pendente e fora de INDETERMINADO.
   * @return bool permissão de liberar recursos
   * @llmdoc Publicação ainda não comprovada é esperada aqui pelo caminho normal
   *   (evento já gravado); erro nessa espera classifica INDETERMINADO. */
  bool iniciar_fechamento() noexcept {
    if (controle.test_and_set(std::memory_order_acquire)) return false;
    admissao = false;
    const auto atual = estado.load();
    if (escopo || obter_falha_fatal() || usuario_pendente() ||
        (atual != EstadoOperacaoE3::VAZIO && atual != EstadoOperacaoE3::QUIESCENTE &&
         atual != EstadoOperacaoE3::QUIESCENTE_COM_FALHA && atual != EstadoOperacaoE3::FALHA_LIBERACAO)) {
      devolver_controle();
      return false;
    }
    try {
      unir_fluxo1();
      esperar_fluxo0();
      if (usuario_pendente() || publicado(0) || publicado(1))
        throw std::logic_error("E3 close without proving both streams");
    } catch (...) {
      if (!falha) falha = std::current_exception();
      else if (!falha_diagnostico) falha_diagnostico = std::current_exception();
      estado = EstadoOperacaoE3::INDETERMINADO;
      devolver_controle();
      return false;
    }
    estado = EstadoOperacaoE3::LIBERANDO;
    return true;
  }

  /** Devolve o controle serial.
   * @return void
   * @llmdoc Não libera recursos nem reabre admissão. Não espera em laço. */
  void devolver_controle() noexcept { controle.clear(std::memory_order_release); }

  /** Comprova trabalho GPU enfileirado no fluxo 0 durante a montagem única.
   * @return void
   * @throws std::exception erro HIP
   * @llmdoc Atualiza gerações comprovadas para manter usuario_pendente()==false ao fim de montar(). */
  void comprovar_fluxo0_montagem() {
    exigir_escopo();
    esperar_fluxo0();
  }

  /** Libera eventos, fluxos e palavras host já comprovados; solta leases por último.
   * @return void
   * @throws std::exception falha HIP, conservando identificadores ainda ativos
   * @llmdoc O owner chama depois de runs/desregistros/BOs/bases/device. */
  void finalizar_fechamento() {
    if (evento_entrada) {
      verificar_orquestracao_HIP(hipEventDestroy(evento_entrada));
      evento_entrada = nullptr;
    }
    for (auto &fluxo : fluxos) {
      if (fluxo.evento) {
        verificar_orquestracao_HIP(hipEventDestroy(fluxo.evento));
        fluxo.evento = nullptr;
      }
      if (fluxo.identificador) {
        verificar_orquestracao_HIP(hipStreamDestroy(fluxo.identificador));
        fluxo.identificador = nullptr;
      }
    }
    if (palavras) {
      verificar_orquestracao_HIP(hipHostFree(palavras));
      palavras = nullptr;
    }
    leases_aguardando.clear();
    leases_operacao.clear();
    montada = false;
    entrada_gravada = false;
    publicacao_pronta = false;
    identidade_comando = 0;
    comando_sincronizado = comandos_consumidos = 0;
    controle_B_unico.reiniciar();
    estado = EstadoOperacaoE3::VAZIO;
  }

  /** Registra falha de fechamento sem descartar os pais restantes.
   * @return void
   * @llmdoc Chamado apenas em catch; preserva a primeira falha e registra a
   *   falha nova do fechamento no diagnóstico secundário. */
  void registrar_falha_fechamento() noexcept {
    if (!falha) falha = std::current_exception();
    else if (!falha_diagnostico) falha_diagnostico = std::current_exception();
    estado = EstadoOperacaoE3::FALHA_LIBERACAO;
  }

public:
  ControleSessaoE3(const ControleSessaoE3 &) = delete;
  ControleSessaoE3 &operator=(const ControleSessaoE3 &) = delete;

  /** Obtém a capacidade privada da própria sessão para aquisições descendentes.
   * @return const AdmissaoNormalEntradaE3* capacidade forte conservada no controle
   * @throws std::logic_error caminho não qualificado
   * @llmdoc Nenhum estado global; herda a vida dos donos reais do primeiro caso. */
  const AdmissaoNormalEntradaE3 *obter_admissao_normal() const {
    exigir_admissao_normal_E3(admissao_normal.get());
    return admissao_normal.get();
  }

  /** Registra a exceção ativa e classifica apenas por provas dos nossos usuários.
   * @return void
   * @llmdoc Erro após prova é liberável somente sem fatalidade. Exceção de
   *   espera é sempre INDETERMINADO, mesmo com eventos já gravados/unidos. */
  void capturar_falha() noexcept {
    if (!falha) falha = std::current_exception();
    admissao = false;
    if (estado == EstadoOperacaoE3::FALHA_LIBERACAO) return;
    estado = (obter_falha_fatal() || usuario_pendente())
        ? EstadoOperacaoE3::INDETERMINADO : EstadoOperacaoE3::QUIESCENTE_COM_FALHA;
  }

  /** Verifica autoridade exclusiva do corpo capturado antes de qualquer uso.
   * @return void
   * @throws std::logic_error admissão fechada
   * @llmdoc Não há produtor concorrente autorizado pelos métodos desta sessão. */
  void exigir_escopo() const {
    if (!escopo || !admissao) throw std::logic_error("E3 outside the exclusive owner scope");
  }

  /** Exige lease da operação corrente cobrindo todos os bytes de uma região.
   * @param ponteiro região usada
   * @param bytes tamanho do uso
   * @return void
   * @throws std::invalid_argument região sem dono forte
   * @llmdoc Leases de operações anteriores não autorizam a operação corrente. */
  void exigir_lease(const void *ponteiro, size_t bytes) const {
    exigir_escopo();
    for (const auto &lease : leases_operacao) if (lease.cobre(ponteiro, bytes)) return;
    throw std::invalid_argument("E3 external pointer without full lease");
  }

  /** Obtém um fluxo da sessão.
   * @param indice zero ou um
   * @return hipStream_t fluxo exclusivo
   * @throws std::logic_error fluxo ausente ou fora do escopo
   * @llmdoc O pipeline nunca lança por este identificador. */
  hipStream_t obter_fluxo(size_t indice) const {
    exigir_escopo();
    if (indice >= fluxos.size() || !fluxos[indice].identificador) throw std::logic_error("E3 stream not assembled");
    return fluxos[indice].identificador;
  }

  /** Grava o evento do produtor no fluxo do pipeline, na thread despachante.
   * @param fluxo_pipeline stream produtor do pipeline
   * @return bool true se gravado; false com falha registrada e admissão invalidada
   * @llmdoc Chamar logo depois da última escrita real do produtor e antes de
   *   enfileirar qualquer outra coisa nesse fluxo. Não espera no host. Só com
   *   sessão QUIESCENTE e sem operação/publicação pendente. */
  bool gravar_entrada(hipStream_t fluxo_pipeline) noexcept {
    if (controle.test_and_set(std::memory_order_acquire)) return false;
    bool gravada = false;
    try {
      if (!montada || estado.load() != EstadoOperacaoE3::QUIESCENTE || escopo || entrada_gravada || publicacao_pronta)
        throw std::logic_error("E3 input outside a quiescent and free session");
      if (fluxo_pipeline == fluxos[0].identificador || fluxo_pipeline == fluxos[1].identificador)
        throw std::invalid_argument("pipeline stream cannot be the E3 stream");
      verificar_orquestracao_HIP(hipEventRecord(evento_entrada, fluxo_pipeline));
      entrada_gravada = gravada = true;
    } catch (...) {
      if (!falha) falha = std::current_exception();
      if (estado.load() == EstadoOperacaoE3::QUIESCENTE)
        estado = obter_falha_fatal() ? EstadoOperacaoE3::INDETERMINADO : EstadoOperacaoE3::QUIESCENTE_COM_FALHA;
    }
    devolver_controle();
    return gravada;
  }

  /** Encadeia a publicação da última operação no fluxo do pipeline.
   * @param fluxo_pipeline stream consumidor, na thread despachante
   * @return EstadoOperacaoE3 QUIESCENTE se encadeada; QUIESCENTE_COM_FALHA se não
   * @llmdoc Sem espera no host: o pipeline consome saídas e reusa regiões
   *   cedidas depois deste evento na sua ordem de fluxo. Falha invalida a
   *   admissão; os usos E3 já estão gravados e os leases retidos até a prova. */
  EstadoOperacaoE3 encadear_publicacao(hipStream_t fluxo_pipeline) noexcept {
    if (controle.test_and_set(std::memory_order_acquire)) return estado.load();
    try {
      if (estado.load() != EstadoOperacaoE3::QUIESCENTE || escopo || !publicacao_pronta)
        throw std::logic_error("E3 publication without a completed operation to chain");
      verificar_orquestracao_HIP(hipStreamWaitEvent(fluxo_pipeline, fluxos[0].evento, 0));
      publicacao_pronta = false;
    } catch (...) {
      if (!falha) falha = std::current_exception();
      estado = EstadoOperacaoE3::QUIESCENTE_COM_FALHA;
    }
    const auto resultado = estado.load();
    devolver_controle();
    return resultado;
  }

  /** Drena, pelo caminho normal, os usuários de uma falha não fatal.
   * @return EstadoOperacaoE3 QUIESCENTE_COM_FALHA se comprovado; INDETERMINADO se não
   * @llmdoc Chamada explícita do coordenador (nunca em catch, nunca em laço
   *   interno): wait2 de cada run em voo (no_timeout E COMPLETED), gravação do
   *   fluxo sem evento e uma espera do fluxo 0. Fatal (start parcial, sync XRT
   *   que lançou, erro ERT, estado diferente de COMPLETED ou erro na própria
   *   espera) não é drenado: reter o dono. Timeout HOST pode ser drenado por
   *   nova chamada explícita. */
  EstadoOperacaoE3 drenar() noexcept {
    if (controle.test_and_set(std::memory_order_acquire)) return estado.load();
    if (escopo || estado.load() != EstadoOperacaoE3::INDETERMINADO || obter_falha_fatal()) {
      const auto atual = estado.load();
      devolver_controle();
      return atual;
    }
    try {
      while (!runs_em_voo.empty()) {
        origem = "wait2_XRT_dreno";
        if (!esperar_run(*runs_em_voo.back())) {
          devolver_controle();
          return estado.load();
        }
        exigir_run_concluido(*runs_em_voo.back());
        runs_em_voo.pop_back();
      }
      unir_fluxo1();
      esperar_fluxo0();
      if (usuario_pendente() || publicado(0) || publicado(1))
        throw std::logic_error("E3 drain without proving both streams");
      leases_operacao.clear();
      estado = EstadoOperacaoE3::QUIESCENTE_COM_FALHA;
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
    }
    const auto resultado = estado.load();
    devolver_controle();
    return resultado;
  }

  /** Consome a entrada gravada: os dois fluxos E3 esperam o produtor na GPU.
   * @return void
   * @throws std::exception entrada ausente ou erro HIP
   * @llmdoc Sem espera no host. O cedente não enfileira usos das regiões
   *   cedidas até encadear a publicação. */
  void aguardar_entrada() {
    exigir_escopo();
    if (!entrada_gravada) throw std::logic_error("E3 operation without recorded input event");
    entrada_gravada = false;
    for (size_t indice = 0; indice < fluxos.size(); ++indice) {
      marcar(indice);
      verificar_orquestracao_HIP(hipStreamWaitEvent(fluxos[indice].identificador, evento_entrada, 0));
    }
  }

  /** Controlador do preparo único de B da sessão. @return ControladorBUnicoE3& @llmdoc Vive com o controle. */
  ControladorBUnicoE3 &obter_controle_B_unico() noexcept { return controle_B_unico; }

  /** Sincronizações TO_DEVICE de B desde a montagem. @return uint64_t @llmdoc Só leitura. */
  uint64_t obter_sincronizacoes_B() const noexcept { return controle_B_unico.sincronizacoes(); }

  /** Faz o fluxo 1 esperar, na GPU, todo o trabalho já enfileirado no fluxo 0.
   * @return void
   * @throws std::logic_error fora do escopo ou sem trabalho enfileirado no fluxo 0
   * @throws std::runtime_error erro HIP
   * @llmdoc Sem espera no host. Grava o evento do fluxo 0 (gravar não é prova) e
   *   enfileira hipStreamWaitEvent no fluxo 1. A união posterior do fluxo 1 ao
   *   fluxo 0 e as provas de consumo seguem inalteradas. */
  void ordenar_fluxo1_apos_fluxo0() {
    exigir_escopo();
    if (!enfileirado(0)) throw std::logic_error("fluxo1 order after fluxo0 without work enqueued on stream 0");
    gravar(0);
    marcar(1);
    verificar_orquestracao_HIP(hipStreamWaitEvent(fluxos[1].identificador, fluxos[0].evento, 0));
  }

  /** Marca possível uso GPU antes do primeiro lançamento/cópia/memset.
   * @param indice fluxo proprietário
   * @param consumo distingue consumo de preparo no diagnóstico
   * @return void
   * @throws std::logic_error fluxo inválido
   * @llmdoc Uma falha de lançamento não apaga comandos anteriores do fluxo. */
  void iniciar_GPU(size_t indice, bool consumo = false) {
    obter_fluxo(indice);
    marcar(indice);
    estado = consumo ? EstadoOperacaoE3::CONSUMO_GPU : EstadoOperacaoE3::PREPARO_GPU;
  }

  /** Espera o lote do fluxo 0 junto com a cópia da palavra de erro.
   * @param erros palavra GPU coberta por lease
   * @return unsigned valor da palavra após o lote
   * @throws std::exception erro HIP ou lease ausente
   * @llmdoc Uma espera por lote: a cópia do erro entra antes do evento, sem
   *   segunda sincronização. */
  unsigned esperar_lote(const unsigned *erros) {
    exigir_lease(erros, sizeof(unsigned));
    iniciar_GPU(0, true);
    verificar_orquestracao_HIP(hipMemcpyAsync(&palavras->erro, erros, sizeof(unsigned), hipMemcpyDeviceToHost,
                                              fluxos[0].identificador));
    esperar_fluxo0();
    return palavras->erro;
  }

  /** Grava os eventos dos dois fluxos sem publicar ao pipeline.
   * @return void
   * @throws std::runtime_error erro HIP
   * @llmdoc Usado antes de propagar falha funcional: deixa todo uso coberto
   *   por evento gravado, provável pela próxima espera ou pelo fechamento. */
  void gravar_fluxos() {
    unir_fluxo1();
    if (enfileirado(0)) gravar(0);
  }

  /** Confere o reuso antes de qualquer escrita de preparo nos BOs densos.
   * @return void
   * @throws std::logic_error plano esgotado ou comando/consumidor anterior pendente
   * @llmdoc Chamado dentro do escopo, antes dos kernels que reescrevem A/B/C.
   *   O evento de entrada atual ainda não foi consumido; não autoriza reuso sozinho. */
  void validar_reuso_denso() const {
    exigir_escopo();
    const auto previstos = obter_admissao_normal()->obter_comandos_previstos();
    if (identidade_comando >= previstos || identidade_comando != comandos_consumidos ||
        comando_sincronizado != comandos_consumidos || usuario_pendente() || publicado(0) || publicado(1))
      throw std::logic_error("E3 dense reuse without available plan and proven prior consumption");
  }

  /** Comprova o consumidor HIP do C antes de permitir outra operação.
   * @return void
   * @throws std::exception prova XRT/FROM_DEVICE ausente ou falha na espera HIP
   * @llmdoc Uma espera do evento após consumir_Y e união da faixa GPU. Erro da
   *   própria espera marca fatal; leases e BOs seguem no mesmo owner retido. */
  void concluir_consumo_denso() {
    exigir_escopo();
    if (!identidade_comando || comando_sincronizado != identidade_comando ||
        estado_ERT != ERT_CMD_STATE_COMPLETED || !runs_em_voo.empty() ||
        transferencia_pendente || start_pendente || comandos_consumidos + 1 != identidade_comando)
      throw std::logic_error("E3 dense consumption without COMPLETED/FROM_DEVICE of the expected command");
    unir_fluxo1();
    esperar_fluxo0();
    if (usuario_pendente() || publicado(0) || publicado(1))
      throw std::logic_error("E3 dense consumption still has an unproven HIP user");
    comandos_consumidos = identidade_comando;
  }

  /** Executa transferência XRT sob latch anterior à chamada.
   * @param banco BO retido pela sessão
   * @param sentido direção XRT
   * @param bytes bytes úteis
   * @return void
   * @throws std::exception falha XRT, sem presumir rollback
   * @llmdoc Instruções e A/B/C seguem o mesmo acompanhamento. */
  void sincronizar(xrt::bo &banco, xclBOSyncDirection sentido, size_t bytes) {
    (void)obter_admissao_normal();
    exigir_escopo();
    origem = "sync_XRT";
    if (sentido == XCL_BO_SYNC_BO_FROM_DEVICE && (!identidade_comando ||
        estado_ERT != ERT_CMD_STATE_COMPLETED || !runs_em_voo.empty() || start_pendente))
      throw std::logic_error("Dense FROM_DEVICE E3 before COMPLETED");
    estado = sentido == XCL_BO_SYNC_BO_FROM_DEVICE ? EstadoOperacaoE3::PUBLICACAO_C : EstadoOperacaoE3::PUBLICACAO_XRT;
    transferencia_pendente = true;
    banco.sync(sentido, bytes, 0);
    transferencia_pendente = false;
    if (sentido == XCL_BO_SYNC_BO_FROM_DEVICE) comando_sincronizado = identidade_comando;
  }

  /** Submete um run com latch anterior ao start.
   * @param comando run retido pela sessão
   * @return void
   * @throws std::exception start parcial
   * @llmdoc Um comando por bloco do plano finito; o anterior deve ter consumo
   *   comprovado. Reserva de usuários antecede start, sem alocação após submissão. */
  void submeter_NPU(xrt::run &comando) {
    const auto previstos = obter_admissao_normal()->obter_comandos_previstos();
    exigir_escopo();
    if (identidade_comando >= previstos || identidade_comando != comandos_consumidos ||
        comando_sincronizado != comandos_consumidos || !runs_em_voo.empty())
      throw std::logic_error("E3 start outside the finite count or before completing the previous command");
    // @llmdoc Reserva antes do latch/start: registrar o usuário submetido não pode alocar.
    runs_em_voo.reserve(runs_em_voo.size() + 1);
    if (transferencia_pendente) throw std::logic_error("E3 start with pending transfer");
    for (const auto *run : runs_em_voo) if (run == &comando) throw std::logic_error("E3 run already in flight");
    ++identidade_comando;
    estado_ERT = ERT_CMD_STATE_NEW;
    origem = "start_XRT";
    estado = EstadoOperacaoE3::SUBMETENDO;
    start_pendente = true;
    comando.start();
    runs_em_voo.push_back(&comando);
    start_pendente = false;
    estado = EstadoOperacaoE3::NPU_EM_VOO;
  }

  /** Espera um run submetido, sem confundir timeout HOST com ERT.
   * @param comando run submetido por submeter_NPU
   * @return void
   * @throws std::exception timeout HOST ou erro ERT
   * @llmdoc Só wait2=no_timeout E estado ERT_CMD_STATE_COMPLETED limpam o
   *   usuário NPU; qualquer outro estado é fatal (exigir_run_concluido). */
  void aguardar_NPU(xrt::run &comando) {
    exigir_escopo();
    size_t posicao = 0;
    while (posicao < runs_em_voo.size() && runs_em_voo[posicao] != &comando) ++posicao;
    if (posicao == runs_em_voo.size()) throw std::logic_error("E3 wait without a submitted run");
    origem = "wait2_XRT";
    if (!esperar_run(comando))
      throw std::runtime_error("E3 HOST timeout does not prove termination; admission invalidated, drainable");
    exigir_run_concluido(comando);
    runs_em_voo.erase(runs_em_voo.begin() + static_cast<std::ptrdiff_t>(posicao));
  }

  /** Consulta estado sem chamar driver.
   * @return EstadoOperacaoE3 estado lógico da sessão
   * @llmdoc Não é observável novo de quiescência. */
  EstadoOperacaoE3 obter_estado() const noexcept { return estado; }
  /** Indica se a montagem única terminou com sucesso.
   * @return bool sessão aceita operações
   * @llmdoc Falha de montagem deixa false; só fechar é permitido. */
  bool obter_montada() const noexcept { return montada; }
  /** Indica falha que o caminho normal não drena.
   * @return bool start parcial, sync XRT que lançou, erro ERT ou erro de espera
   * @llmdoc Dono e leases permanecem retidos. */
  bool obter_falha_fatal() const noexcept { return transferencia_pendente || start_pendente || prova_falhou; }
  /** Copia todo o diagnóstico da última operação ou montagem.
   * @return ResultadoOperacaoE3 estado, falhas, origem, ordinal e ERT
   * @llmdoc Chamar após o retorno da operação, nunca durante um escopo. */
  ResultadoOperacaoE3 obter_resultado() const {
    return {estado.load(), falha, falha_diagnostico, origem, identidade_comando, estado_ERT,
        admissao_normal ? admissao_normal->obter_comandos_previstos() : 0, comandos_consumidos,
        controle_B_unico.sincronizacoes()};
  }
};

/** Vista interna cujo owner detém run, BOs, base e todos os usuários externos.
 * @llmdoc Só opera dentro do escopo capturado da mesma sessão. */
struct ProgramaEmprestado {
  Forma forma;
  xrt::run &comando;
  xrt::bo &A, &C;
  uint8_t *A_GPU;
  uint16_t *C_GPU;
  ControleSessaoE3 &grafo;

  /** Confere forma, capacidade e autoridade da sessão proprietária.
   * @return void
   * @throws std::exception contrato ou capacidade inválidos
   * @llmdoc A vista nunca é entregue a produtores externos. */
  void validar() const {
    grafo.exigir_escopo();
    validar_forma(forma);
    const size_t bytes_A = static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9;
    const size_t bytes_C = static_cast<size_t>(forma.linhas) * forma.colunas * 2;
    if (!A_GPU || !C_GPU || A.size() < bytes_A || C.size() < bytes_C)
      throw std::invalid_argument("insufficient resources for E3 program");
  }

  /** Publica A e submete o run; o preparo GPU já foi comprovado pela espera do lote.
   * @return void
   * @throws std::exception erro XRT capturado pelo escopo
   * @llmdoc Não espera; aguardar_saida conclui. B já foi preparado e sincronizado na montagem. */
  void submeter() {
    (void)grafo.obter_admissao_normal();
    grafo.sincronizar(A, XCL_BO_SYNC_BO_TO_DEVICE, static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9);
    grafo.submeter_NPU(comando);
  }

  /** Espera o run e publica C para o consumidor GPU.
   * @return void
   * @throws std::exception timeout/erro XRT
   * @llmdoc Falha preserva a sessão sem unwind dos recursos. */
  void aguardar_saida() {
    grafo.aguardar_NPU(comando);
    grafo.sincronizar(C, XCL_BO_SYNC_BO_FROM_DEVICE, static_cast<size_t>(forma.linhas) * forma.colunas * 2);
  }
};
} // namespace cadeia_NPU_E3
