/**
 * Sessão persistente da cadeia NPU E3: montagem única e operações por lease.
 * Responsabilidades: carregar artefato, xclbin, contexto, instruções e BOs da
 * forma da entrada GDN UMA vez; executar operações densas sob leases
 * e eventos próprios; fechar explicitamente somente após quiescência comprovada;
 * exigir modo Turbo confirmado pelo xrt-smi no Windows antes dos recursos E3.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Admite somente assinaturas exatas ABI6/ABI8; slots extras ABI8 são
 *   aliases de A no mesmo grupo de memória (a versão dos metadados não é exigida).
 *   Não há cache externo, callback run& nem troca de forma com fechamento
 *   no meio da sessão. A capacidade tem destrutor privado; só a entrada GDN da
 *   camada 0 recebe capacidade, com contagem finita. Cada bloco comprova o
 *   consumo HIP antes do próximo.
 */
#pragma once
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "../dimensoes_modelo.h"
#include "energia_maxima_e3.hip.h"
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <array>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>

namespace cadeia_NPU_E3 {

/** Nome do contrato .e3 da entrada GDN.
 * @return std::string "densa_M2048_K<K>_N<faixa NPU>.e3"
 * @llmdoc O gerador (tools/npu_e3/gerar_densa_e3.py) grava a forma com este nome. */
inline std::string nome_metadados_entrada_E3() {
  return "densa_M" + std::to_string(LINHAS_BLOCO_E3) + "_K" + std::to_string(K_ENTRADA_E3) +
         "_N" + std::to_string(N_FAIXA_NPU_E3) + ".e3";
}

/** Confere a forma declarada no artefato contra a entrada GDN do modelo compilado.
 * @param forma forma declarada nos metadados
 * @return void
 * @throws ErroIntegracao dimensões esperadas e obtidas
 * @llmdoc O ladrilho (linhas_C, linhas_A, colunas_unidade) vem do artefato e é conferido por validar_forma. */
inline void exigir_forma_entrada_E3(const Forma &forma) {
  if (forma.linhas == LINHAS_BLOCO_E3 && forma.reducao == K_ENTRADA_E3 && forma.colunas == N_FAIXA_NPU_E3) return;
  throw ErroIntegracao("mismatch between E3 xclbin and dimensoes_modelo (model_id=" +
                       std::to_string(dimensoes_modelo::MODELO_ID) + "): expected=" + nome_metadados_entrada_E3() +
                       ", obtained=(M=" + std::to_string(forma.linhas) + ",K=" + std::to_string(forma.reducao) +
                       ",N=" + std::to_string(forma.colunas) + ")");
}

/** Bytes dos três BOs (A, B e C, arredondados a 64 KiB) de uma forma.
 * @param forma forma validada
 * @return size_t bytes reservados
 * @llmdoc Mesmo arredondamento de BufferCompartilhado::montar. */
inline size_t bytes_BO_E3(const Forma &forma) {
  const auto arredondar = [](size_t bytes) { return (bytes + 65535) / 65536 * 65536; };
  return arredondar(static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9) +
         arredondar(static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9) +
         arredondar(static_cast<size_t>(forma.linhas) * forma.colunas * 2);
}

/** Região usada pela operação, com indicação de escrita para conferir aliases.
 * @llmdoc Auxiliar host da montagem de leases; não é exposto a kernels. */
struct RegiaoUsoE3 {
  const void *ponteiro;
  size_t bytes;
  bool escrita;
};

/** Recusa sobreposição de região escrita com qualquer outra região.
 * @param regioes regiões declaradas da operação
 * @return void
 * @throws std::invalid_argument alias de escrita
 * @llmdoc Leitura/leitura pode coincidir; escrita nunca. */
inline void recusar_alias_escrita_E3(const std::vector<RegiaoUsoE3> &regioes) {
  for (size_t i = 0; i < regioes.size(); ++i)
    for (size_t j = i + 1; j < regioes.size(); ++j) {
      if (!regioes[i].escrita && !regioes[j].escrita) continue;
      const auto a = reinterpret_cast<uintptr_t>(regioes[i].ponteiro);
      const auto b = reinterpret_cast<uintptr_t>(regioes[j].ponteiro);
      if (a < b + regioes[j].bytes && b < a + regioes[i].bytes)
        throw std::invalid_argument("E3 written region overlaps another region of the operation");
    }
}

/** Descrição literal de um argumento da ABI E3 publicada pelo SDK.
 * @llmdoc Strings são contratos externos; não normalizar nomes ou tipos. */
struct ArgumentoAssinaturaE3 {
  const char *nome;
  const char *tipo;
  uint64_t bytes;
  uint64_t deslocamento;
};

/** Prefixo ABI6 e extensão ABI8 do kernel MLIR_AIE.
 * @llmdoc Índice é a posição; ABI6 termina em bo2 e ABI8 termina em bo4.
 *   Qualificador/endereço host não são expostos pela API pública xclbin::arg. */
inline constexpr std::array<ArgumentoAssinaturaE3, 8> ARGUMENTOS_ASSINATURA_E3{{
    {"opcode", "uint64_t", 8, 0x00}, {"instr", "char *", 8, 0x08},
    {"ninstr", "uint32_t", 4, 0x10}, {"bo0", "void*", 8, 0x14},
    {"bo1", "void*", 8, 0x1c}, {"bo2", "void*", 8, 0x24},
    {"bo3", "void*", 8, 0x2c}, {"bo4", "void*", 8, 0x34}}};

/** Confere assinatura inteira usando o carregador de metadados XRT.
 * @param kernel único kernel extraído do xclbin carregado dos bytes lidos do disco (sem conferência de bytes)
 * @return size_t quantidade exata: 6 ou 8
 * @throws std::invalid_argument kernel, ordem, nome, tipo, tamanho ou offset divergente
 * @llmdoc Sem parser XML próprio. Não admite argumentos desconhecidos nem
 *   contagem genérica >=6. Esta conferência não atesta o uso dos slots extras. */
inline size_t validar_assinatura_programa_E3(const xrt::xclbin::kernel &kernel) {
  const auto quantidade = kernel.get_num_args();
  if (kernel.get_name() != "MLIR_AIE" || kernel.get_type() != xrt::xclbin::kernel::kernel_type::dpu ||
      (quantidade != 6 && quantidade != 8))
    throw std::invalid_argument("incompatible E3 kernel or argument count");
  const auto argumentos = kernel.get_args();
  if (argumentos.size() != quantidade) throw std::invalid_argument("E3 metadata with incomplete arguments");
  for (size_t indice = 0; indice < quantidade; ++indice) {
    const auto &recebido = argumentos[indice];
    const auto &esperado = ARGUMENTOS_ASSINATURA_E3[indice];
    if (recebido.get_index() != indice || recebido.get_name() != esperado.nome ||
        recebido.get_host_type() != esperado.tipo || recebido.get_size() != esperado.bytes ||
        recebido.get_offset() != esperado.deslocamento)
      throw std::invalid_argument("E3 signature mismatch in argument " + std::to_string(indice));
  }
  return quantidade;
}

/** Sessão concreta, exclusiva e serial, com montagem única.
 * @llmdoc Todos os objetos de dispositivo são membros (diretos ou descendentes)
 *   antes da primeira API. Só destruir_vazia alcança o destrutor privado. O
 *   coordenador mantém a capacidade durante toda a sessão de prefill. */
class SessaoE3 final : public ControleSessaoE3 {
  /** Base estática privada: não pode escapar para outro cache/owner.
   * @llmdoc Dispositivo pai pertence ao owner exterior e morre por último. */
  struct ProgramaCarregado {
    ArtefatoE3 artefato;
    std::unique_ptr<xrt::xclbin> binario;
    std::unique_ptr<xrt::hw_context> contexto;
    std::unique_ptr<xrt::kernel> kernel;
    std::unique_ptr<xrt::bo> instrucoes;
    size_t quantidade_argumentos = 0;

    /** Guarda os bytes lidos do artefato, sem criar objetos de dispositivo.
     * @param lido artefato cujo conteúdo será carregado literalmente
     * @return ProgramaCarregado base host
     * @llmdoc A base entra no owner antes de montar. Os bytes vêm de carregar_artefato_E3 sem conferência. */
    explicit ProgramaCarregado(ArtefatoE3 lido) : artefato(std::move(lido)) {}

    /** Monta base sob latch de transferências do mesmo grafo.
     * @param dispositivo pai pertencente ao owner exterior
     * @param grafo controlador de usuários
     * @return void
     * @throws std::exception contrato ou falha XRT
     * @llmdoc Confere ABI6/8 antes de registrar. ABI8 exige grupo idêntico para o
     *   alias A/bo3/bo4 antes de adquirir qualquer BO (sem ele o mesmo BO não pode
     *   ser passado nos três argumentos); a versão dos metadados não é exigida.
     *   Inclui instruções no protocolo; erro de sync não desfaz a base nem concede
     *   liberação. */
    void montar(xrt::device &dispositivo, ControleSessaoE3 &grafo) {
      (void)grafo.obter_admissao_normal();
      grafo.exigir_escopo();
      if (artefato.instrucoes.empty() || artefato.instrucoes.size() % 4 ||
          artefato.instrucoes.size() / 4 > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("invalid E3 instruction size");
      binario = std::make_unique<xrt::xclbin>(std::string_view(
          reinterpret_cast<const char *>(artefato.binario.data()), artefato.binario.size()));
      const auto kernels = binario->get_kernels();
      if (kernels.size() != 1) throw std::invalid_argument("E3 xclbin requires a single kernel");
      quantidade_argumentos = validar_assinatura_programa_E3(kernels[0]);
      dispositivo.register_xclbin(*binario);
      contexto = std::make_unique<xrt::hw_context>(dispositivo, binario->get_uuid());
      kernel = std::make_unique<xrt::kernel>(*contexto, kernels[0].get_name());
      if (quantidade_argumentos == 8) {
        const int grupo_A = kernel->group_id(3);
        if (grupo_A < 0 || kernel->group_id(6) != grupo_A || kernel->group_id(7) != grupo_A)
          throw std::invalid_argument("extra E3 ABI8 slots without a group compatible with A alias");
      }
      instrucoes = std::make_unique<xrt::bo>(dispositivo, artefato.instrucoes.size(),
          XCL_BO_FLAGS_CACHEABLE, kernel->group_id(1));
      std::memcpy(instrucoes->map<void *>(), artefato.instrucoes.data(), artefato.instrucoes.size());
      grafo.sincronizar(*instrucoes, XCL_BO_SYNC_BO_TO_DEVICE, instrucoes->size());
    }

    /** Libera a base depois de eliminar todos os runs e BOs dependentes.
     * @return void
     * @llmdoc Chamado exclusivamente pelo fechamento ordenado do owner. */
    void fechar() {
      instrucoes.reset(); kernel.reset(); contexto.reset(); binario.reset();
    }
  };

  /** Programa da entrada GDN: base, BOs A, B e C e o run.
   * @llmdoc Montado uma vez; fechado só no fechamento da sessão. */
  struct ProgramaDensoE3 {
    std::unique_ptr<ProgramaCarregado> base;
    BufferCompartilhado A, B, C;
    std::unique_ptr<xrt::run> comando;

    /** Monta os recursos do programa já armazenado no owner, com a base já montada.
     * @param dispositivo pai estável
     * @param grafo controle que conserva a capacidade privada NORMAL
     * @return void
     * @throws std::exception falha HIP/XRT
     * @llmdoc Aquisição parcial mantém A/B/C e registro parcial no grafo. Os BOs
     *   saem da forma declarada nos metadados do artefato. ABI8 vincula bo3/bo4 ao
     *   MESMO BO A já possuído, com group_id igual verificado antes dos BOs. Não
     *   cria BO/registro/transferência nem amplia o orçamento. A fica
     *   vivo até reset de todos os runs; fechar_buffers conserva unregister. */
    void montar(xrt::device &dispositivo, ControleSessaoE3 &grafo) {
      const auto *admissao = grafo.obter_admissao_normal();
      const auto &f = base->artefato.forma;
      A.montar(dispositivo, base->kernel->group_id(3), static_cast<size_t>(f.linhas) * f.reducao / 8 * 9, admissao);
      B.montar(dispositivo, base->kernel->group_id(4), static_cast<size_t>(f.colunas) * f.reducao / 8 * 9, admissao);
      C.montar(dispositivo, base->kernel->group_id(5), static_cast<size_t>(f.linhas) * f.colunas * 2, admissao);
      comando = std::make_unique<xrt::run>(*base->kernel);
      comando->set_arg(0, uint64_t{3}); comando->set_arg(1, *base->instrucoes);
      comando->set_arg(2, static_cast<uint32_t>(base->artefato.instrucoes.size() / 4));
      comando->set_arg(3, *A.buffer); comando->set_arg(4, *B.buffer); comando->set_arg(5, *C.buffer);
      if (base->quantidade_argumentos == 8) {
        comando->set_arg(6, *A.buffer); comando->set_arg(7, *A.buffer);
      }
    }

    /** Cria vista apenas para o corpo síncrono sob escopo capturado.
     * @param grafo owner de todos os usuários
     * @return ProgramaEmprestado vista interna, nunca lease independente
     * @llmdoc O owner não expõe este método a chamadores do pipeline. */
    ProgramaEmprestado emprestar(ControleSessaoE3 &grafo) {
      grafo.exigir_escopo();
      return {base->artefato.forma, *comando, *A.buffer, *C.buffer,
          static_cast<uint8_t *>(A.GPU), static_cast<uint16_t *>(C.GPU), grafo};
    }

    /** Fecha o run, depois os BOs e por último a base.
     * @return void
     * @throws std::exception erro de desregistro HIP
     * @llmdoc Falha conserva o restante na sessão. */
    void fechar() {
      comando.reset();
      C.fechar(); B.fechar(); A.fechar();
      if (base) { base->fechar(); base.reset(); }
    }
  };

  std::filesystem::path diretorio;  ///< pasta dos artefatos .e3
  const int8_t *peso_B;             ///< banco INT8 [N][K] da entrada GDN da camada 0
  int dispositivo_HIP = -1;
  std::thread trabalhador;
  std::mutex mutex_trabalhador;
  std::condition_variable sinal_trabalhador;
  std::function<EstadoOperacaoE3()> tarefa;
  bool tarefa_pronta = false;
  bool tarefa_ocupada = false;
  bool tarefa_concluida = false;
  bool parar_trabalhador = false;
  EstadoOperacaoE3 resultado_tarefa = EstadoOperacaoE3::VAZIO;
  std::unique_ptr<xrt::device> dispositivo;
  ProgramaDensoE3 denso;

  /** Cria somente controle host, sem dispositivo.
   * @param pasta diretório dos artefatos .e3
   * @param peso banco INT8 da entrada GDN da camada 0, já na GPU
   * @param permissao capacidade privada qualificada com os donos reais
   * @return SessaoE3 sessão vazia
   * @llmdoc Nenhum objeto HIP/XRT nem lease adquirido neste construtor. */
  SessaoE3(std::filesystem::path pasta, const int8_t *peso, std::shared_ptr<const AdmissaoNormalEntradaE3> permissao)
      : ControleSessaoE3(std::move(permissao)), diretorio(std::move(pasta)), peso_B(peso) {}

  /** Destrói apenas depois de fechar e comprovar sessão vazia.
   * @return void
   * @llmdoc Privado: timeout/exceção de operação não destrói a sessão. */
  ~SessaoE3() = default;

  /** Fixa no fio corrente o dispositivo HIP registrado na montagem.
   * @return void
   * @throws std::runtime_error erro HIP
   * @llmdoc Necessário no trabalhador dedicado; inócuo no despachante. */
  void fixar_dispositivo_HIP() {
    verificar_orquestracao_HIP(hipSetDevice(dispositivo_HIP));
  }

  /** Laço do trabalhador dedicado: espera tarefa por variável de condição.
   * @return void
   * @llmdoc Sem espera ativa. Sai só com parar e sem tarefa. A tarefa é uma
   *   operação noexcept completa (escopo capturado). */
  void laco_trabalhador() noexcept {
    std::unique_lock<std::mutex> trava(mutex_trabalhador);
    for (;;) {
      sinal_trabalhador.wait(trava, [this] { return tarefa_pronta || parar_trabalhador; });
      if (!tarefa_pronta) return;
      auto atual = std::move(tarefa);
      tarefa_pronta = false;
      trava.unlock();
      const auto estado_tarefa = atual();
      trava.lock();
      resultado_tarefa = estado_tarefa;
      tarefa_concluida = true;
      sinal_trabalhador.notify_all();
    }
  }

public:
  /** Entrega uma operação ao trabalhador depois de gravar a entrada no despachante.
   * @param fluxo_pipeline stream produtor do pipeline
   * @param operacao chamada noexcept completa
   * @return EstadoOperacaoE3 SUBMETENDO se aceita; senão o estado com a falha
   * @throws std::logic_error trabalhador ausente ou ocupado
   * @llmdoc Uma operação por vez; a próxima só depois de aguardar_operacao. */
  EstadoOperacaoE3 entregar_trabalhador(hipStream_t fluxo_pipeline, std::function<EstadoOperacaoE3()> operacao) {
    std::lock_guard<std::mutex> trava(mutex_trabalhador);
    if (!trabalhador.joinable() || tarefa_pronta || tarefa_ocupada)
      throw std::logic_error("E3 worker missing or with operation not awaited");
    if (!gravar_entrada(fluxo_pipeline)) return obter_estado();
    tarefa = std::move(operacao);
    tarefa_pronta = tarefa_ocupada = true;
    tarefa_concluida = false;
    sinal_trabalhador.notify_all();
    return EstadoOperacaoE3::SUBMETENDO;
  }

  /** Cria capacidade manual.
   * @param pasta diretório dos artefatos .e3
   * @param peso banco INT8 da entrada GDN da camada 0, já na GPU
   * @param permissao capacidade privada do coordenador
   * @return SessaoE3* capacidade exclusiva para montar/operar/fechar/destruir_vazia
   * @throws std::logic_error ausência de admissão
   * @llmdoc O ladrilho que dimensiona o preparo é o declarado no artefato, lido em montar. */
  static SessaoE3 *criar(std::filesystem::path pasta, const int8_t *peso,
      std::shared_ptr<const AdmissaoNormalEntradaE3> permissao) {
    exigir_admissao_normal_E3(permissao.get());
    return new SessaoE3(std::move(pasta), peso, std::move(permissao));
  }

  /** Monta UMA vez device, artefato, xclbin, contexto, instruções, BOs e o preparo de B.
   * @return EstadoOperacaoE3 QUIESCENTE se montada; falha conserva o parcial
   * @throws Nenhuma exceção propagada; executar_escopo registra a falha da montagem
   * @llmdoc O artefato é lido antes do dispositivo. Configura e confirma Turbo pelo
   *   BDF do owner antes de montar_controle, contexto, BOs ou run; erro do requisito
   *   impede a montagem.
   *   Não restaura o modo ao fechar. Aquisições parciais ficam na sessão;
   *   só fechar as libera. */
  EstadoOperacaoE3 montar() noexcept {
    return executar_escopo(true, {}, [&] {
      (void)obter_admissao_normal();
      auto artefato = carregar_artefato_E3(diretorio / nome_metadados_entrada_E3());
      exigir_forma_entrada_E3(artefato.forma);
      verificar_orquestracao_HIP(hipGetDevice(&dispositivo_HIP));
      dispositivo = std::make_unique<xrt::device>(0);
      exigir_energia_maxima_E3(*dispositivo);
      montar_controle();
      denso.base = std::make_unique<ProgramaCarregado>(std::move(artefato));
      denso.base->montar(*dispositivo, *this);
      denso.montar(*dispositivo, *this);
      const auto &forma = denso.base->artefato.forma;
      const size_t bytes_B = static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9;
      iniciar_GPU(0);
      hipLaunchKernelGGL(preparar_B_W8_E3, dim3(256), dim3(256), 0, obter_fluxo(0),
          peso_B, static_cast<uint8_t *>(denso.B.GPU), forma);
      verificar_orquestracao_HIP(hipGetLastError());
      comprovar_fluxo0_montagem();
      sincronizar(*denso.B.buffer, XCL_BO_SYNC_BO_TO_DEVICE, bytes_B);
      obter_controle_B_unico().registrar(peso_B, bytes_B);
    });
  }

  /** Executa a operação densa com entrada já gravada.
   * @param leases capacidades fortes das regiões
   * @param corpo recebe a vista do programa e o controle; aguarda a entrada e grava os fluxos
   * @return EstadoOperacaoE3 resultado da operação
   * @llmdoc Roda no trabalhador, que fixa o dispositivo HIP da montagem. */
  template<class Corpo> EstadoOperacaoE3 operar_densa(std::vector<LeaseRegiaoE3> leases, Corpo &&corpo) noexcept {
    return executar_escopo(false, std::move(leases), [&] {
      (void)obter_admissao_normal();
      fixar_dispositivo_HIP();
      validar_reuso_denso();
      auto programa = denso.emprestar(*this);
      corpo(programa, static_cast<ControleSessaoE3 &>(*this));
    });
  }

  /** Inicia o trabalhador dedicado, somente sem trabalhador anterior vivo.
   * @return void
   * @throws std::exception sessão não montada, trabalhador já ativo ou falha de thread
   * @llmdoc Thread nunca destacada: encerrar_trabalhador faz join antes de fechar. */
  void iniciar_trabalhador() {
    (void)obter_admissao_normal();
    std::lock_guard<std::mutex> trava(mutex_trabalhador);
    if (!obter_montada() || trabalhador.joinable()) throw std::logic_error("E3 worker without mounted session or already active");
    parar_trabalhador = false;
    trabalhador = std::thread([this] { laco_trabalhador(); });
  }

  /** Indica se o trabalhador persistente está ativo e ocioso (sem tarefa pendente).
   * @return bool true quando pronto para o próximo bloco sem recriar thread */
  bool trabalhador_ocioso() const noexcept {
    std::lock_guard<std::mutex> trava(const_cast<std::mutex &>(mutex_trabalhador));
    return trabalhador.joinable() && !tarefa_pronta && !tarefa_ocupada;
  }

  /** Espera (variável de condição) a operação entregue e encadeia a publicação.
   * @param fluxo_pipeline stream consumidor, no fio despachante
   * @return EstadoOperacaoE3 resultado; QUIESCENTE só com publicação encadeada
   * @throws std::logic_error nenhuma operação entregue
   * @llmdoc Única espera do despachante por operação nesta variante; vem
   *   antes de enfileirar dependentes, porque o evento de publicação só existe
   *   depois do último consumo (sem interop GPU→host antecipada). */
  EstadoOperacaoE3 aguardar_operacao(hipStream_t fluxo_pipeline) {
    EstadoOperacaoE3 estado_tarefa;
    {
      std::unique_lock<std::mutex> trava(mutex_trabalhador);
      if (!tarefa_ocupada) throw std::logic_error("no E3 operation delivered to the worker");
      sinal_trabalhador.wait(trava, [this] { return tarefa_concluida; });
      tarefa_ocupada = tarefa_concluida = false;
      estado_tarefa = resultado_tarefa;
    }
    return estado_tarefa == EstadoOperacaoE3::QUIESCENTE ? encadear_publicacao(fluxo_pipeline) : estado_tarefa;
  }

  /** Encerra o trabalhador ocioso com join.
   * @return bool false se houver operação não aguardada ou se join falhar
   * @llmdoc O join ocorre com o trabalhador já ocioso; não é fence de dispositivo.
   *   Exceção da API join retém a thread e o owner, sem terminate/saída do processo. */
  bool encerrar_trabalhador() noexcept {
    {
      std::lock_guard<std::mutex> trava(mutex_trabalhador);
      if (!trabalhador.joinable()) return true;
      if (tarefa_pronta || tarefa_ocupada) return false;
      parar_trabalhador = true;
      sinal_trabalhador.notify_all();
    }
    try { trabalhador.join(); }
    catch (...) { return false; }
    return true;
  }

  /** Fecha admissão e libera a sessão se todos os usuários forem comprovados.
   * @return bool true somente quando a sessão está vazia
   * @llmdoc Publicação ainda não comprovada é esperada (evento já gravado).
   *   INDETERMINADO não passa. Falha de unregister mantém pais; leases por último. */
  bool fechar() noexcept {
    if (trabalhador.joinable() || !iniciar_fechamento()) return false;
    try {
      denso.fechar();
      dispositivo.reset();
      finalizar_fechamento();
      devolver_controle();
      return true;
    } catch (...) {
      registrar_falha_fechamento();
      devolver_controle();
      return false;
    }
  }

  /** Destrói a capacidade somente após fechamento integral confirmado.
   * @return bool false se ainda houver estado ou recursos
   * @llmdoc Único acesso ao destrutor privado; não existe deleter de fallback. */
  bool destruir_vazia() noexcept {
    if (obter_estado() != EstadoOperacaoE3::VAZIO || dispositivo || denso.base || trabalhador.joinable()) return false;
    delete this;
    return true;
  }
};

/** Término da sessão: desfecho e diagnóstico capturado antes do fechamento.
 * @llmdoc Em DESTRUIDA, resultado é copiado antes de fechar (a sessão deixa
 *   de existir). Em retenção, é atualizado após fechar para incluir falhas novas. */
struct TerminoSessaoE3 {
  DesfechoFechamentoE3 desfecho;
  ResultadoOperacaoE3 resultado;
  EstadoOperacaoE3 estado_final;
};

/** Fecha e destrói a sessão somente se todos os usuários estiverem comprovados.
 * @param sessao capacidade manual; zerada apenas quando destruída
 * @return TerminoSessaoE3 desfecho, diagnóstico e estado final
 * @throws std::invalid_argument capacidade nula
 * @llmdoc INDETERMINADO devolve RETIDA_COM_USUARIO sem tocar recursos; o
 *   coordenador mantém o ponteiro e os donos externos vivos. FALHA_LIBERACAO
 *   conserva o restante; nova chamada explícita é permitida. */
inline TerminoSessaoE3 encerrar_sessao_E3(SessaoE3 *&sessao) {
  if (!sessao) throw std::invalid_argument("E3 termination without capacity");
  TerminoSessaoE3 termino{DesfechoFechamentoE3::RETIDA_COM_USUARIO, sessao->obter_resultado(),
      sessao->obter_estado()};
  if (sessao->fechar() && sessao->destruir_vazia()) {
    sessao = nullptr;
    termino.desfecho = DesfechoFechamentoE3::DESTRUIDA;
    termino.estado_final = EstadoOperacaoE3::VAZIO;
    return termino;
  }
  termino.resultado = sessao->obter_resultado();
  termino.estado_final = sessao->obter_estado();
  if (termino.estado_final == EstadoOperacaoE3::FALHA_LIBERACAO)
    termino.desfecho = DesfechoFechamentoE3::FALHA_LIBERACAO;
  return termino;
}

/** Situação explícita de uma sessão retida pelo dono persistente do HOST.
 * @llmdoc INDETERMINADO_FATAL é impedimento real (sem dreno, sem término). */
enum class SituacaoRetencaoE3 { INDETERMINADO_FATAL, INDETERMINADO_DRENAVEL, QUIESCENTE_COM_FALHA, FALHA_LIBERACAO };

/** Classifica a situação de uma sessão que não pôde ser destruída.
 * @param sessao sessão viva
 * @return SituacaoRetencaoE3 situação
 * @throws std::logic_error sessão em estado que não exige retenção
 * @llmdoc Só INDETERMINADO, QUIESCENTE_COM_FALHA e FALHA_LIBERACAO são retíveis. */
inline SituacaoRetencaoE3 classificar_retencao_E3(const SessaoE3 &sessao) {
  switch (sessao.obter_estado()) {
    case EstadoOperacaoE3::INDETERMINADO:
      return sessao.obter_falha_fatal() ? SituacaoRetencaoE3::INDETERMINADO_FATAL : SituacaoRetencaoE3::INDETERMINADO_DRENAVEL;
    case EstadoOperacaoE3::QUIESCENTE_COM_FALHA: return SituacaoRetencaoE3::QUIESCENTE_COM_FALHA;
    case EstadoOperacaoE3::FALHA_LIBERACAO: return SituacaoRetencaoE3::FALHA_LIBERACAO;
    default: throw std::logic_error("E3 session in this state is not retained: close via the normal path");
  }
}

/** Dono forte e persistente do HOST para sessões E3 que não terminaram.
 * @llmdoc Vive do primeiro uso até o fim do processo (alocado uma vez e nunca
 *   destruído: nenhum destrutor estático solta sessão). O fim do processo NÃO
 *   é fence: sessão fatal aqui é impedimento real e visível (quantidade_fatal,
 *   quantidade). Sem espera ativa, sem kill/reset, sem timeout escalado. */
class RegistroRetencaoE3 {
  mutable std::mutex mutex;
  std::vector<SessaoE3 *> sessoes;

  /** Constrói o registro vazio.
   * @return RegistroRetencaoE3 registro sem sessões
   * @llmdoc Só registro_retencao_E3 constrói. */
  RegistroRetencaoE3() = default;
  friend RegistroRetencaoE3 &registro_retencao_E3();

public:
  RegistroRetencaoE3(const RegistroRetencaoE3 &) = delete;
  RegistroRetencaoE3 &operator=(const RegistroRetencaoE3 &) = delete;

  /** Transfere a sessão retida para o registro, invalidando o ponteiro do coordenador.
   * @param sessao capacidade; zerada na transferência
   * @return void
   * @throws std::logic_error nula, trabalhador com operação não aguardada ou estado não retível
   * @llmdoc A admissão já está invalidada pela falha; o trabalhador ocioso é
   *   encerrado com join antes da transferência. Leases e alocações ficam vivos. */
  void reter(SessaoE3 *&sessao) {
    if (!sessao) throw std::logic_error("E3 retention without capacity");
    classificar_retencao_E3(*sessao);
    if (!sessao->encerrar_trabalhador())
      throw std::logic_error("E3 retention with operation not awaited in the worker");
    std::lock_guard<std::mutex> trava(mutex);
    sessoes.push_back(sessao);
    sessao = nullptr;
  }

  /** Quantidade de sessões retidas.
   * @return size_t sessões vivas no registro
   * @llmdoc Não chama driver. */
  size_t quantidade() const {
    std::lock_guard<std::mutex> trava(mutex);
    return sessoes.size();
  }

  /** Quantidade de sessões em INDETERMINADO fatal.
   * @return size_t impedimentos reais vivos
   * @llmdoc O host não pode relatar sucesso com valor diferente de zero. */
  size_t quantidade_fatal() const {
    std::lock_guard<std::mutex> trava(mutex);
    size_t total = 0;
    for (const auto *sessao : sessoes)
      total += classificar_retencao_E3(*sessao) == SituacaoRetencaoE3::INDETERMINADO_FATAL;
    return total;
  }
};

/** Dono persistente do HOST, criado no primeiro uso e nunca destruído.
 * @return RegistroRetencaoE3& registro do processo
 * @llmdoc Alocação intencionalmente sem destrutor: nenhuma sessão retida é
 *   solta por teardown estático. */
inline RegistroRetencaoE3 &registro_retencao_E3() {
  static RegistroRetencaoE3 *const registro = new RegistroRetencaoE3();
  return *registro;
}

} // namespace cadeia_NPU_E3
