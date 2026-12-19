/**
 * Controle da sessão NPU E3 persistente e vistas internas de programas.
 * Responsabilidades: admitir operações por lease e evento, reter leases até a
 * prova, possuir fluxos/eventos/palavras host e registrar cada usuário GPU/XRT.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc A entrada GDN camada0 exige capacidade privada com donos reais e plano
 *   finito de1..COMANDOS_ENTRADA_E3_MAX (128) comandos M2048 por prompt; lote explícito de até quatro
 *   prompts conserva um limite global máximo64; a sessão aberta (FRENTE-SESSAO) começa
 *   sem comando e soma de1 a128 por requisição, no cabeçalho dela, devolvendo-os se a
 *   requisição for recusada antes do primeiro bloco. Reuso exige COMPLETED, FROM_DEVICE e prova
 *   do consumidor HIP anterior; multibloco é intervenção ainda não qualificada.
 *   INDETERMINADO retém o owner; erro ou timeout nunca se convertem em fence.
 *   Envelopes HOST opt-in registram as APIs existentes sem novas esperas; não
 *   são tempos device NPU, DMA isolada ou computação ativa GPU.
 *   A sonda GPU de base opt-in reserva nove eventos exclusivos na montagem e preserva
 *   o comando1 até consulta normal, sem mudar eventos DisableTiming de prova.
 *   Registro recusado ou falha antes de comprovar a origem retém o owner;
 *   consultas não acrescentam cerca e não pertencem a catch/destrutores.
 *   Falhas da coleta identificam API, retorno HIP, marcos e fluxos; valores só
 *   são interpretados após sucesso, com representação hexadecimal exata.
 *   Dois eventos adicionais exclusivos acompanham diretamente o primeiro GEMM
 *   complementar opt-in. A vista não possui recursos; o mesmo owner conserva
 *   tentativa, aceite e identidade, e só libera handles no fechamento normal.
 *   Os dois caminhos usam o mesmo runtime HIP, não relógios independentes.
 *   G0/G1 e K0/K1 são coletados separadamente da decomposição das marcas;
 *   a primeira falha é preservada sem impedir o diagnóstico do outro par.
 *   Somente a sonda de base acrescenta nove kernels de uma thread que escrevem
 *   wall_clock64() em memória mapeada explicitamente coerente, reservada antes
 *   do Engram. Tags/sentinelas e provas normais precedem a leitura HOST;
 *   ticks brutos e taxa WallClockRate não dependem de hipEventElapsedTime.
 *   Os lançamentos podem alterar submissão; não certificam NPU/DMA/CPU ativa.
 *   A variante diagnóstica comprova somente o evento posterior a P3 antes de
 *   wait2, no comando1 opt-in. Essa espera pode mudar progresso/submissão;
 *   não substitui provas normais nem mede a duração física das chamadas XRT.
 *   MEGAKERNEL_E3_SONDA_GPU_RETORNO_WAIT2=1 exige a sonda comando1 existente e
 *   reserva uma décima marca, RETORNO_WAIT2, sem novas esperas. Ausente ou0
 *   mantém exatamente nove marcas; outro valor é erro antes da montagem.
 *   A marca extra é enfileirada após no_timeout bruto, dentro da lambda XRT,
 *   antes do retorno ao wrapper e da consulta COMPLETED; não prova fence NPU.
 *   Sua execução precoce limita causalmente o trecho posterior ao retorno;
 *   execução tardia não separa retorno tardio de publicação/execução represada.
 *   MEGAKERNEL_E3_OBSERVADOR_GPU_RETORNO=1 exige a sonda de base e exclui a
 *   variante RETORNO_WAIT2. Reserva antes do Engram um observador finito em
 *   stream próprio, com atomic_ref de sistema32 nos dois lados e evento final
 *   próprio. Prontidão release/acquire é espera adicional antes de wait2, após
 *   P3 comprovado; publicação bruta HOST não chama HIP nem enfileira trabalho.
 *   Orçamento lógico2011376ticks deriva de2×1005688ticks medidos na439 e exige
 *   WallClockRate100000kHz. Não garante deadline físico nem neutralidade;
 *   último zero, observação tardia e expiração não provam retorno HOST tardio.
 *   Uso do observador é retido separadamente das duas gerações E3; expiração
 *   não é fence. Resultados só após provas normais, evento próprio e join.
 *   A ordem do preparo de B da soma densa (ModoPreparoBE3) vem só da opção HOST
 *   prefill_preparo_B, pela configuração da sessão; a antiga variável
 *   MEGAKERNEL_E3_PREPARO_B_ANTECIPADO, se definida, recusa a montagem.
 */
#pragma once
#include "cadeia_e3.hip.h"
#include "../dimensoes_modelo.h"
#include "../prefill_grande/telemetria_HOST_prefill.h"
#include "../prefill_denso/lancador_denso.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cuda/atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace megakernel::prefill_grande::npu { class CoordenadorPrefillE3; }

namespace cadeia_NPU_E3 {

namespace observacaoHOST = ::megakernel::prefill_grande;

/** Recusa rotas sem capacidade privada da entrada GDN com plano finito.
 * @return não retorna
 * @throws std::logic_error rota não qualificada
 * @llmdoc Nenhum lease, callback ou resultado de parser remove esta guarda. */
[[noreturn]] inline void recusar_execucao_por_lifetime_E3() {
  throw std::logic_error("E3 bloqueado: rota sem admissão privada GDN camada0 M2048 e plano finito; nenhum recurso foi admitido");
}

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

/** Ordem do preparo de B da soma densa E3, escolhida pela opção HOST prefill_preparo_B.
 * @llmdoc Candidata 1131 gdn0-npu-sobreposicao. NORMAL (padrão, opção ausente):
 *   rota anterior, B depois da espera de entrada. ANTECIPADO (=antecipado):
 *   preparar_B_W8_E3 entra no fluxo 0 antes da espera de entrada.
 *   ANTECIPADO_FAIXA_APOS_X (=antecipado_faixa_apos_X): igual a ANTECIPADO e a
 *   faixa GPU complementar do fluxo 1 espera o preparo de X no fluxo 0. Mesmos
 *   kernels, argumentos e bytes; só muda a ordem entre fluxos. */
enum class ModoPreparoBE3 : uint32_t { NORMAL = 0, ANTECIPADO = 1, ANTECIPADO_FAIXA_APOS_X = 2 };

/** @llmdoc Índices0..8 preservados; índice9 existe somente no diagnóstico extra opt-in. */
enum class MarcoSondaGPUE3 : size_t {
  ORIGEM, PREPARO_COMPROVADO, A_PUBLICADO, B_PUBLICADO, COMANDO_SUBMETIDO,
  COMANDO_CONCLUIDO, C_PUBLICADO, INICIO_FAIXA_GPU, FIM_FAIXA_GPU,
  RETORNO_WAIT2 = 9, TOTAL
};

/** Registro escrito pela GPU e lido pelo HOST somente depois das provas normais.
 * @llmdoc Tag independente distingue uma marca escrita da sentinela de montagem;
 *   instante é contador bruto wall_clock64, não tempo HIP normalizado pelo HOST. */
struct MarcaNativaSondaGPU {
  uint64_t instante;
  uint64_t identidade;
};

/** Escreve uma única marca do comando1 com identidade distinta no RGP.
 * @tparam Marco índice estático da marca, de ORIGEM a RETORNO_WAIT2
 * @param destino registros mapeados coerentes efetivamente reservados pelo controle E3
 * @return void
 * @throws nenhuma Não contém operações HOST ou tratamento de erro.
 * @llmdoc Lançamento exato1CTA/1thread; não toca tensores, flags ou eventos de
 *   prova. Usa o relógio device já empregado no395, não s_memrealtime direto
 *   indisponível no gfx11; o SDK o liga a __builtin_readsteadycounter. */
template<MarcoSondaGPUE3 Marco>
__global__ void gravar_instante_sonda_GPU(MarcaNativaSondaGPU *destino) {
  constexpr size_t indice = size_t(Marco);
  static_assert(indice < size_t(MarcoSondaGPUE3::TOTAL));
  destino[indice].instante = uint64_t(wall_clock64());
  destino[indice].identidade = indice + 1;
}

/** Desfecho bruto da espera, publicado uma única vez pelo HOST.
 * @llmdoc Zero é ausência de publicação; os demais valores não provam fence XRT. */
enum class DesfechoBrutoObservadorE3 : uint32_t {
  NAO_PUBLICADO = 0, SEM_TIMEOUT = 1, TIMEOUT = 2, EXCECAO = 3
};

/** Motivo de saída do kernel diagnóstico, independente da conclusão NPU.
 * @llmdoc Orçamento esgotado limita polling lógico, não certifica deadline físico. */
enum class SaidaObservadorE3 : uint32_t { NAO_ESCRITA, RETORNO_OBSERVADO, ORCAMENTO_ESGOTADO };

/** @llmdoc Orçamento diagnóstico lógico derivado exclusivamente dos ticks medidos439. */
inline constexpr uint64_t orcamento_observador_E3_ticks = 2011376;

/** Canal coerente do observador, com palavras atômicas32 em linhas separadas.
 * @llmdoc Placement new HOST antecede qualquer uso. Somente atomic_ref de
 *   sistema acessa prontidao/desfecho durante concorrência. Início é publicado
 *   pelo release de prontidão; demais resultados só são lidos após evento
 *   próprio e provas normais/join. Não contém BO, tensor ou flag de produção. */
struct alignas(64) RegistroObservadorE3 {
  alignas(64) uint32_t prontidao = 0;
  alignas(64) uint32_t desfecho = uint32_t(DesfechoBrutoObservadorE3::NAO_PUBLICADO);
  alignas(64) uint64_t inicio = UINT64_MAX;
  uint64_t ultimo_zero = UINT64_MAX;
  uint64_t observacao = UINT64_MAX;
  uint64_t ultima_amostra = UINT64_MAX;
  uint64_t fim = UINT64_MAX;
  uint64_t identidade = 1;
  uint32_t valor_final = 0;
  SaidaObservadorE3 saida = SaidaObservadorE3::NAO_ESCRITA;
};

/** Referência atômica compartilhada com contrato idêntico no HOST e na GPU.
 * @llmdoc Somente loads/stores32 naturalmente alinhados; nenhum RMW novo. */
using ReferenciaAtomicaObservadorE3 = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
static_assert(ReferenciaAtomicaObservadorE3::required_alignment <= alignof(RegistroObservadorE3));
static_assert(ReferenciaAtomicaObservadorE3::is_always_lock_free);

/** Observa uma publicação HOST sem enqueue posterior, em um CTA de uma thread.
 * @param registro bloco mapeado coerente próprio, com lifetime iniciado no HOST
 * @return void
 * @throws nenhuma Não executa operações HOST nem tratamento de erro.
 * @llmdoc Orçamento lógico2×1005688ticks P3/P4 medidos na439, somente domínio
 *   wall_clock64 a100000kHz validado na montagem. Não há cadência artificial.
 *   Cada carga acquire/system precede textualmente a amostra de contador;
 *   ordenação efetiva exige inspeção ISA posterior. Prontidão prova início,
 *   não residência contínua. Expiração e último zero não provam retorno tardio
 *   nem fence; preempção/carga pendente podem ultrapassar o prazo físico. */
__global__ void observar_retorno_HOST_E3(RegistroObservadorE3 *registro) {
  ReferenciaAtomicaObservadorE3 prontidao(registro->prontidao);
  ReferenciaAtomicaObservadorE3 desfecho(registro->desfecho);
  const uint64_t inicio = uint64_t(wall_clock64());
  registro->inicio = inicio;
  prontidao.store(1u, cuda::memory_order_release);
  uint64_t ultimo_zero = UINT64_MAX, observacao = UINT64_MAX;
  uint32_t valor_final;
  uint64_t ultima_amostra;
  SaidaObservadorE3 saida;
  for (;;) {
    const uint32_t valor = desfecho.load(cuda::memory_order_acquire);
    const uint64_t instante = uint64_t(wall_clock64());
    ultima_amostra = instante;
    valor_final = valor;
    if (valor == uint32_t(DesfechoBrutoObservadorE3::NAO_PUBLICADO)) ultimo_zero = instante;
    if (instante - inicio >= orcamento_observador_E3_ticks) {
      saida = SaidaObservadorE3::ORCAMENTO_ESGOTADO;
      break;
    }
    if (valor != uint32_t(DesfechoBrutoObservadorE3::NAO_PUBLICADO)) {
      observacao = instante;
      saida = SaidaObservadorE3::RETORNO_OBSERVADO;
      break;
    }
  }
  registro->ultimo_zero = ultimo_zero;
  registro->ultima_amostra = ultima_amostra;
  registro->observacao = observacao;
  registro->valor_final = valor_final;
  registro->saida = saida;
  registro->fim = uint64_t(wall_clock64());
}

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
      throw std::invalid_argument("lease E3 sem dono/faixa válida");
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
/** @llmdoc Comandos E3 máximos de um prompt único multi-camada (128 blocos × 2 operadores × CAMADAS). */
inline constexpr uint32_t COMANDOS_ENTRADA_E3_MAX = BLOCOS_ENTRADA_E3_MAX * 2u * uint32_t(dimensoes_modelo::CAMADAS);

/** Marca do construtor da capacidade de sessão aberta (plano desconhecido antes de montar).
 * @llmdoc Só seleciona o construtor privado; não concede capacidade sozinha. */
struct SessaoAbertaEntradaE3 {
  explicit SessaoAbertaEntradaE3() = default;
};

/** Capacidade privada da entrada GDN, com donos integrais e contagem finita.
 * @llmdoc Só o coordenador emite após conferir política, artefatos v2 e faixas
 *   reais. Não existe construtor público, flag de força nem autorização global.
 *   Na sessão aberta a contagem começa em zero e muda só por ampliar_sessao e
 *   recolher_sessao, chamadas pelo coordenador entre prompts, com o trabalhador
 *   sem operação pendente; o contador é atômico porque o trabalhador o lê. */
class AdmissaoNormalEntradaE3 final {
  std::vector<DonoAlocacaoE3> alocacoes;
  std::atomic<uint32_t> comandos;
  bool sessaoAberta = false;  ///< verdadeiro só na capacidade ampliável por requisição
  friend class ::megakernel::prefill_grande::npu::CoordenadorPrefillE3;
  /** Conserva os donos reais e o limite antes da montagem de qualquer recurso.
   * @param donos alocações reais declaradas pelo HOST
   * @param quantidade contagem exata do prefixo:1..COMANDOS_ENTRADA_E3_MAX blocos M2048
   * @return AdmissaoNormalEntradaE3 capacidade limitada à entrada GDN
   * @throws std::invalid_argument dono, faixa ou contagem inválidos
   * @llmdoc Multibloco é intervenção explícita, não qualificação extrapolada. */
  explicit AdmissaoNormalEntradaE3(std::vector<DonoAlocacaoE3> donos, uint32_t quantidade)
      : alocacoes(std::move(donos)), comandos(quantidade) {
    if (quantidade < 1 || quantidade > COMANDOS_ENTRADA_E3_MAX)
      throw std::invalid_argument("admissão E3 sem plano finito reconhecido");
    if (alocacoes.empty()) throw std::invalid_argument("admissão NORMAL E3 sem donos reais");
    for (const auto &alocacao : alocacoes)
      if (!alocacao.dono || !alocacao.inicio || !alocacao.bytes)
        throw std::invalid_argument("admissão NORMAL E3 sem dono/faixa integral");
  }
  /** Emite capacidade específica do lote inteiro sem renovação durante a execução.
   * @param donos alocações reais do mesmo HOST, pesos e arena
   * @param totais prompts imutáveis de1..4 requisições, cada um sem cauda
   * @return AdmissaoNormalEntradaE3 capacidade global, no máximo64 comandos
   * @throws std::invalid_argument lote, total ou dono inválidos
   * @llmdoc Construtor privado exclusivo do coordenador. A guarda de lifetime,
   *   ordinal, COMPLETED/FROM_DEVICE e consumidor continua ativa por operação. */
  explicit AdmissaoNormalEntradaE3(std::vector<DonoAlocacaoE3> donos, const std::vector<uint32_t>& totais,
                                   uint32_t operacoes_por_bloco = 1u)
      : alocacoes(std::move(donos)), comandos(0) {
    if(totais.empty() || totais.size()>4 || !operacoes_por_bloco)
      throw std::invalid_argument("admissão do lote E3 exige1..4 requisições e >=1 operação por bloco");
    uint32_t soma=0;
    for(const auto total:totais) {
      if(total<2048 || total>32768 || total%2048)
        throw std::invalid_argument("admissão do lote E3 com prompt fora do contrato M2048");
      soma+=(total/2048)*operacoes_por_bloco;
    }
    comandos.store(soma);
    if(alocacoes.empty()) throw std::invalid_argument("admissão lote E3 sem donos reais");
    for(const auto& alocacao:alocacoes)
      if(!alocacao.dono || !alocacao.inicio || !alocacao.bytes)
        throw std::invalid_argument("admissão lote E3 sem dono/faixa integral");
  }
  /** Emite a capacidade da sessão aberta, sem comando admitido até o primeiro cabeçalho.
   * @param donos alocações reais do mesmo HOST, pesos e arena
   * @param marca seleção explícita do construtor de sessão aberta
   * @return AdmissaoNormalEntradaE3 capacidade com zero comandos, ampliável por requisição
   * @throws std::invalid_argument dono ausente ou sem faixa integral
   * @llmdoc Construtor privado exclusivo do coordenador. As guardas por operação
   *   (ordinal, COMPLETED/FROM_DEVICE, consumidor HIP e join) continuam iguais. */
  AdmissaoNormalEntradaE3(std::vector<DonoAlocacaoE3> donos, SessaoAbertaEntradaE3 marca)
      : alocacoes(std::move(donos)), comandos(0), sessaoAberta(true) {
    (void)marca;
    if(alocacoes.empty()) throw std::invalid_argument("admissão da sessão E3 sem donos reais");
    for(const auto& alocacao:alocacoes)
      if(!alocacao.dono || !alocacao.inicio || !alocacao.bytes)
        throw std::invalid_argument("admissão da sessão E3 sem dono/faixa integral");
  }
  /** Acrescenta à capacidade os comandos do prefixo de uma nova requisição da sessão aberta.
   * @param quantidade blocos M2048 do prefixo da requisição, de1 a COMANDOS_ENTRADA_E3_MAX
   * @return void
   * @throws std::logic_error capacidade que não é de sessão aberta
   * @throws std::invalid_argument quantidade fora de1..COMANDOS_ENTRADA_E3_MAX ou estouro do contador
   * @llmdoc O coordenador só chama com todos os comandos anteriores consumidos e
   *   antes do primeiro bloco da requisição; o contador nunca reinicia. O teto por requisição é o do prompt
   *   único (128 comandos, contexto de 262144 tokens). */
  void ampliar_sessao(uint32_t quantidade) {
    if(!sessaoAberta) throw std::logic_error("ampliação de capacidade E3 fora da sessão aberta");
    const uint32_t atual=comandos.load();
    if(quantidade<1 || quantidade>COMANDOS_ENTRADA_E3_MAX || atual>UINT32_MAX-quantidade)
      throw std::invalid_argument("ampliação da sessão E3 fora de1..128 comandos ou com estouro");
    comandos.store(atual+quantidade);
  }
  /** Devolve os comandos de uma requisição da sessão aberta recusada antes do primeiro bloco.
   * @param quantidade os mesmos blocos M2048 somados por ampliar_sessao no cabeçalho dela, de1 a
   *   COMANDOS_ENTRADA_E3_MAX
   * @return void
   * @throws std::logic_error capacidade que não é de sessão aberta
   * @throws std::invalid_argument quantidade fora de1..COMANDOS_ENTRADA_E3_MAX ou maior que a capacidade atual
   * @llmdoc O coordenador só chama sem nenhum comando da requisição submetido (identidade igual aos
   *   consumidos anteriores); a capacidade volta exatamente ao valor de antes do cabeçalho. */
  void recolher_sessao(uint32_t quantidade) {
    if(!sessaoAberta) throw std::logic_error("recolhimento de capacidade E3 fora da sessão aberta");
    const uint32_t atual=comandos.load();
    if(quantidade<1 || quantidade>COMANDOS_ENTRADA_E3_MAX || quantidade>atual)
      throw std::invalid_argument("recolhimento da sessão E3 fora de1..128 comandos ou acima da capacidade");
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
 * @llmdoc O ponteiro não concede autoridade a outras formas ou ao MoE. */
inline void exigir_admissao_normal_E3(const AdmissaoNormalEntradaE3 *admissao) {
  if (!admissao) recusar_execucao_por_lifetime_E3();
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
    throw std::invalid_argument("faixa E3 nula, vazia ou com overflow");
  const DonoAlocacaoE3 *encontrada = nullptr;
  for (const auto &alocacao : alocacoes) {
    const auto inicio = reinterpret_cast<uintptr_t>(alocacao.inicio);
    if (!alocacao.dono || !inicio || !alocacao.bytes || alocacao.bytes > UINTPTR_MAX - inicio)
      throw std::invalid_argument("alocação E3 declarada sem dono/faixa válida");
    if (valor >= inicio && valor - inicio <= alocacao.bytes && bytes <= alocacao.bytes - (valor - inicio)) {
      if (encontrada) throw std::invalid_argument("faixa E3 contida em duas alocações declaradas");
      encontrada = &alocacao;
    }
  }
  if (!encontrada) throw std::invalid_argument("faixa E3 fora de toda alocação com dono");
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
  uint64_t sincronizacoes_B = 0;  ///< A4.1: quantidade real de syncs TO_DEVICE do BO B na sessão
};

/** Desfecho do término explícito da sessão.
 * @llmdoc Só DESTRUIDA permite ao pipeline liberar as alocações cedidas. Os
 *   outros dois retêm a sessão viva com todos os leases ainda não comprovados. */
enum class DesfechoFechamentoE3 { DESTRUIDA, RETIDA_COM_USUARIO, FALHA_LIBERACAO };

/** Destinos host fixados (pinned) das cópias que entram nas esperas da sessão.
 * @llmdoc Alocados por hipHostMalloc na montagem: cópia D2H para memória
 *   paginável seria uma espera escondida, por isso é proibida aqui. */
struct PalavrasHostE3 {
  uint32_t deslocamentos[dimensoes_modelo::MOE_LINHAS_ROTEADOR + 1];
  uint32_t latch_produtor;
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
   * @llmdoc Soltos só quando comprovada[0]>=geracao0 e comprovada[1]>=geracao1,
   *   e sem usuário do observador próprio pendente fora dessas gerações. */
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
  uint64_t esperas_GPU = 0;
  uint64_t esperas_NPU = 0;
  std::exception_ptr falha;
  std::exception_ptr falha_diagnostico;
  std::string origem;
  ert_cmd_state estado_ERT = ERT_CMD_STATE_NEW;
  std::atomic_flag controle = ATOMIC_FLAG_INIT;
  std::atomic<EstadoOperacaoE3> estado{EstadoOperacaoE3::VAZIO};
  const bool sonda_GPU_primeiro_comando;
  const bool sonda_GPU_retorno_wait2;
  const bool observador_GPU_retorno;
  const ModoPreparoBE3 modo_preparo_B;  ///< opção HOST prefill_preparo_B; NORMAL é a rota anterior
  const bool espera_lote_assincrona;    ///< A4.4: sincronização não-bloqueante via evento HIP no stream do prefill
  ControladorBUnicoE3 controle_B_unico; ///< A4.1: preparo e sync únicos de B da camada 0 + contador sincronizacoes_B
  DiagnosticoNPUE3 diagnostico_NPU;     ///< A4.4: telemetria diagnóstica fora do caminho quente (desligada por padrão)
  static constexpr uint32_t prazo_controle_E3_ms = 20000;
  hipStream_t fluxo_observador_GPU = nullptr;
  hipEvent_t evento_observador_GPU = nullptr;
  RegistroObservadorE3 *observador_HOST = nullptr, *observador_GPU = nullptr;
  bool observador_submetido = false, observador_evento_gravado = false;
  bool observador_inicio_comprovado = false, observador_comprovado = false;
  bool observador_publicado = false;
  std::array<hipEvent_t, size_t(MarcoSondaGPUE3::TOTAL)> eventos_sonda_GPU{};
  std::array<bool, size_t(MarcoSondaGPUE3::TOTAL)> marcas_sonda_GPU{};
  bool sonda_GPU_armada = false, sonda_GPU_comprovada = false, sonda_GPU_coletada = false;
  bool sonda_GPU_origem_pendente = false;
  bool sonda_GPU_P3_comprovada_antes_wait2 = false;
  uint64_t identidade_sonda_GPU = 0;
  ::megakernel::prefill_denso::DiagnosticoLancamentoDenso par_ligado_sonda_GPU;
  MarcaNativaSondaGPU *marcas_nativas_HOST = nullptr;
  MarcaNativaSondaGPU *marcas_nativas_GPU = nullptr;
  int dispositivo_marcas_nativas_GPU = -1, frequencia_marcas_nativas_kHz = 0;

  /** Lê a intervenção extra sem habilitar implicitamente a sonda de base.
   * @param sonda_primeiro_comando opt-in existente já fornecido pelo proprietário
   * @return bool true somente com valor literal1 e dependência explícita
   * @throws std::invalid_argument valor diferente de0/1 ou sonda de base desligada
   * @llmdoc Consulta ambiente uma vez na construção, antes de recursos/usuários.
   *   Ausência ou0 não aloca nem acrescenta chamadas HIP no caminho quente. */
  static bool ler_sonda_GPU_retorno_wait2(bool sonda_primeiro_comando) {
    const char *valor = std::getenv("MEGAKERNEL_E3_SONDA_GPU_RETORNO_WAIT2");
    if (!valor || (valor[0] == '0' && valor[1] == '\0')) return false;
    if (valor[0] != '1' || valor[1] != '\0')
      throw std::invalid_argument("MEGAKERNEL_E3_SONDA_GPU_RETORNO_WAIT2 exige0 ou1");
    if (!sonda_primeiro_comando)
      throw std::invalid_argument("sonda GPU RETORNO_WAIT2 exige sondaGPUPrimeiroComando explícita");
    return true;
  }

  /** Lê a variante sem enqueue posterior e recusa combinações ambíguas.
   * @param sonda_primeiro_comando dependência explícita da sonda de base
   * @param retorno_wait2 variante que enfileira a marca9
   * @return bool true somente com literal1 e dependências satisfeitas
   * @throws std::invalid_argument valor inválido, base ausente ou variantes juntas
   * @llmdoc Ausente/0 não reserva recursos nem consulta o dispositivo. */
  static bool ler_observador_GPU_retorno(bool sonda_primeiro_comando, bool retorno_wait2) {
    const char *valor = std::getenv("MEGAKERNEL_E3_OBSERVADOR_GPU_RETORNO");
    if (!valor || (valor[0] == '0' && valor[1] == '\0')) return false;
    if (valor[0] != '1' || valor[1] != '\0')
      throw std::invalid_argument("MEGAKERNEL_E3_OBSERVADOR_GPU_RETORNO exige0 ou1");
    if (!sonda_primeiro_comando || retorno_wait2)
      throw std::invalid_argument("observador GPU exige sonda-base e RETORNO_WAIT2 desligada");
    return true;
  }

  /** Confere o modo do preparo de B recebido da configuração e recusa o seletor antigo.
   * @param modo valor de ConfiguracaoSessaoE3::modoPreparoB, vindo da opção HOST prefill_preparo_B
   * @return ModoPreparoBE3 o próprio modo, já validado
   * @throws std::invalid_argument variável de ambiente MEGAKERNEL_E3_PREPARO_B_ANTECIPADO
   *   definida (com qualquer valor) ou modo fora de NORMAL, ANTECIPADO e ANTECIPADO_FAIXA_APOS_X
   * @llmdoc Candidata 1131 gdn0-npu-sobreposicao. O seletor é só a opção HOST, para A/B
   *   no residente único, cujo ambiente é fixo desde o nascimento. A variável antiga não
   *   é lida como fallback: se estiver definida, a montagem falha antes de qualquer
   *   recurso, para não existir seletor fantasma. NORMAL conserva a rota anterior sem
   *   chamada HIP nova. */
  static ModoPreparoBE3 validar_modo_preparo_B(ModoPreparoBE3 modo) {
    if (std::getenv("MEGAKERNEL_E3_PREPARO_B_ANTECIPADO"))
      throw std::invalid_argument("MEGAKERNEL_E3_PREPARO_B_ANTECIPADO foi substituída pela opção HOST "
                                  "prefill_preparo_B=antecipado|antecipado_faixa_apos_X; remova a variável");
    if (modo != ModoPreparoBE3::NORMAL && modo != ModoPreparoBE3::ANTECIPADO &&
        modo != ModoPreparoBE3::ANTECIPADO_FAIXA_APOS_X)
      throw std::invalid_argument("modo de preparo de B E3 desconhecido");
    return modo;
  }

  /** Reserva o canal, stream e evento próprios sem submeter usuários.
   * @return void
   * @throws std::exception taxa/domínio incompatível, alinhamento ou aquisição HIP
   * @llmdoc Montagem antes do Engram; defaultoff não executa chamadas HIP.
   *   Aquisições parciais ficam no owner, liberáveis só pelo fechamento normal
   *   sem usos. Memória coerente não implica sincronização sem atomic_ref. */
  void montar_observador_GPU() {
    if (!observador_GPU_retorno) return;
    if (frequencia_marcas_nativas_kHz != 100000 || dispositivo_marcas_nativas_GPU < 0)
      throw std::runtime_error("observador GPU exige domínio wall_clock64 do dispositivo E3 a100000kHz");
    verificar_orquestracao_HIP(hipStreamCreateWithFlags(&fluxo_observador_GPU, hipStreamNonBlocking));
    verificar_orquestracao_HIP(hipEventCreateWithFlags(&evento_observador_GPU, hipEventDisableTiming));
    void *memoria = nullptr;
    verificar_orquestracao_HIP(hipHostMalloc(&memoria, sizeof(RegistroObservadorE3),
        hipHostMallocMapped | hipHostMallocCoherent));
    observador_HOST = static_cast<RegistroObservadorE3 *>(memoria);
    if (reinterpret_cast<uintptr_t>(memoria) % alignof(RegistroObservadorE3))
      throw std::runtime_error("memória HOST do observador GPU sem alinhamento exigido");
    ::new (memoria) RegistroObservadorE3{};
    void *alias = nullptr;
    verificar_orquestracao_HIP(hipHostGetDevicePointer(&alias, memoria, 0));
    if (!alias || reinterpret_cast<uintptr_t>(alias) % alignof(RegistroObservadorE3))
      throw std::runtime_error("alias GPU do observador ausente ou desalinhado");
    observador_GPU = static_cast<RegistroObservadorE3 *>(alias);
  }

  /** Submete o observador e comprova prontidão antes da espera XRT do comando1.
   * @return void
   * @throws std::exception contexto inválido, erro HIP ou prazo de controle esgotado
   * @llmdoc P3 já comprovado; nenhuma dependência de E3_0 para o observador.
   *   Ready release/system e acquire/system HOST comprovam início, não atividade
   *   contínua. A espera adicional cede a CPU por yield; steady_clock serve só
   *   ao controle20s existente, nunca captura ou mede duração CPU. Timeout marca
   *   fatal e retém todos os donos, mesmo se o orçamento GPU já tiver expirado. */
  void iniciar_observador_GPU_antes_wait2() {
    if (!observador_GPU_retorno || sonda_GPU_comprovada) return;
    exigir_escopo();
    if (!sonda_GPU_P3_comprovada_antes_wait2 || identidade_comando != 1 ||
        observador_submetido || !observador_HOST || !observador_GPU ||
        !fluxo_observador_GPU || !evento_observador_GPU || runs_em_voo.size() != 1 ||
        transferencia_pendente || start_pendente || estado.load() != EstadoOperacaoE3::NPU_EM_VOO)
      throw std::logic_error("observador GPU fora do comando1 com P3 comprovado");
    origem = "observador_GPU_prontidao_antes_wait2";
    try {
      int dispositivo = -1, frequencia = 0;
      verificar_orquestracao_HIP(hipGetDevice(&dispositivo));
      verificar_orquestracao_HIP(hipDeviceGetAttribute(&frequencia,
          hipDeviceAttributeWallClockRate, dispositivo));
      if (dispositivo != dispositivo_marcas_nativas_GPU || frequencia != 100000)
        throw std::runtime_error("domínio/taxa do observador GPU divergiu da montagem E3");
      if (std::fprintf(stderr, "sonda_NPU_GPU_observador modo=preparo commandID=1 fluxo=observador_proprio dispositivo=%d frequencia_kHz=%d orcamento_ticks=%llu origem_orcamento=2x1005688ticks_P3_P4_medido439 espera_prontidao_adicional=1 prazo_controle_ms=%u controle_HOST_nao_e_medicao=sim blocos=1 tamanho_bloco=1 consequencia=ocupa_recursos_GPU_e_acessa_memoria_compartilhada submissao_e_progresso_podem_mudar=sim neutralidade=nao_comprovada prazo_fisico=nao_garantido expiracao_nao_e_fence=sim\n",
          dispositivo, frequencia, (unsigned long long)orcamento_observador_E3_ticks,
          prazo_controle_E3_ms) < 0 || std::fflush(stderr))
        throw std::runtime_error("falha ao publicar preparo do observador GPU");
      observador_submetido = true;
      void *argumentos[] = {&observador_GPU};
      verificar_orquestracao_HIP(hipLaunchKernel(reinterpret_cast<const void *>(observar_retorno_HOST_E3),
          dim3(1), dim3(1), argumentos, 0, fluxo_observador_GPU));
      verificar_orquestracao_HIP(hipEventRecord(evento_observador_GPU, fluxo_observador_GPU));
      observador_evento_gravado = true;
      ++esperas_GPU;
      const auto limite_controle = std::chrono::steady_clock::now() + std::chrono::milliseconds(prazo_controle_E3_ms);
      ReferenciaAtomicaObservadorE3 prontidao(observador_HOST->prontidao);
      while (prontidao.load(cuda::memory_order_acquire) != 1u) {
        if (std::chrono::steady_clock::now() >= limite_controle)
          throw std::runtime_error("timeout de prontidão do observador GPU não comprova fence; owner retido");
        std::this_thread::yield();
      }
      observador_inicio_comprovado = true;
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
      prova_falhou = true;
      throw;
    }
  }

  /** Publica o desfecho bruto imediatamente na fronteira de retorno/erro XRT.
   * @param desfecho valor inequívoco SEM_TIMEOUT, TIMEOUT ou EXCECAO
   * @return void
   * @throws nenhuma Usa somente store atômico lock-free e estado HOST privado.
   * @llmdoc Chamador validou canal iniciado e publicação única. Nenhuma API HIP,
   *   enqueue, espera, clock HOST, alocação ou consulta COMPLETED nesta fronteira. */
  void publicar_desfecho_observador(DesfechoBrutoObservadorE3 desfecho) noexcept {
    ReferenciaAtomicaObservadorE3 referencia(observador_HOST->desfecho);
    referencia.store(uint32_t(desfecho), cuda::memory_order_release);
    observador_publicado = true;
  }

  /** Comprova o evento próprio depois do consumo HIP normal do comando1.
   * @return void
   * @throws std::exception evento ausente, publicação ausente ou espera HIP recusada
   * @llmdoc Só o evento posterior ao kernel comprova este usuário independente.
   *   Timeout/expiração GPU não entram como prova. Falha conserva owner e leases;
   *   sucesso não substitui COMPLETED, FROM_DEVICE, fluxo0/1 ou join do worker. */
  void comprovar_observador_GPU_normal() {
    if (!observador_GPU_retorno || observador_comprovado) return;
    try {
      if (!observador_submetido || !observador_evento_gravado || !observador_inicio_comprovado || !observador_publicado)
        throw std::logic_error("observador GPU sem início/publicação/evento próprios");
      ++esperas_GPU;
      verificar_orquestracao_HIP(hipEventSynchronize(evento_observador_GPU));
      observador_comprovado = true;
      soltar_lotes_comprovados();
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
      prova_falhou = true;
      throw;
    }
  }

  /** Publica resultados somente depois de todas as provas normais e do join.
   * @return void
   * @throws std::exception resultado ausente, inválido ou saída recusada
   * @llmdoc Chamador exige plano consumido, QUIESCENTE e join. Não consulta HIP
   *   nem inventa duração HOST/NPU/DMA. Último zero, observação tardia e expiração
   *   não provam retorno tardio; amostra após load exige inspeção ISA posterior. */
  void coletar_observador_GPU_normal() {
    if (!observador_GPU_retorno) return;
    if (!observador_submetido || !observador_comprovado || !observador_inicio_comprovado || !observador_publicado)
      throw std::logic_error("coleta do observador GPU sem comprovação independente");
    const auto &registro = *observador_HOST;
    ReferenciaAtomicaObservadorE3 desfecho(observador_HOST->desfecho);
    const uint32_t publicado = desfecho.load(cuda::memory_order_acquire);
    if (registro.identidade != 1 || registro.inicio == UINT64_MAX || registro.fim == UINT64_MAX ||
        registro.ultima_amostra == UINT64_MAX || registro.ultima_amostra < registro.inicio ||
        registro.ultima_amostra > registro.fim ||
        (registro.ultimo_zero != UINT64_MAX &&
         (registro.ultimo_zero < registro.inicio || registro.ultimo_zero > registro.ultima_amostra)) ||
        (registro.valor_final != uint32_t(DesfechoBrutoObservadorE3::NAO_PUBLICADO) && registro.valor_final != publicado) ||
        registro.fim < registro.inicio || publicado != uint32_t(DesfechoBrutoObservadorE3::SEM_TIMEOUT) ||
        (registro.saida != SaidaObservadorE3::RETORNO_OBSERVADO && registro.saida != SaidaObservadorE3::ORCAMENTO_ESGOTADO) ||
        (registro.saida == SaidaObservadorE3::RETORNO_OBSERVADO &&
         (registro.observacao == UINT64_MAX || registro.observacao != registro.ultima_amostra || registro.valor_final != publicado ||
          registro.observacao < registro.inicio || registro.observacao > registro.fim ||
          registro.observacao - registro.inicio >= orcamento_observador_E3_ticks)) ||
        (registro.saida == SaidaObservadorE3::ORCAMENTO_ESGOTADO &&
         (registro.observacao != UINT64_MAX ||
          registro.ultima_amostra - registro.inicio < orcamento_observador_E3_ticks)))
      throw std::runtime_error("resultado do observador GPU ausente ou incoerente");
    if (std::fprintf(stderr, "sonda_NPU_GPU_observador modo=resultado commandID=1 fluxo=observador_proprio inicio_ticks=%llu ultimo_zero_ticks=%llu observacao_ticks=%llu ultima_amostra_ticks=%llu fim_ticks=%llu desfecho_HOST=%u valor_final_GPU=%u saida=%s orcamento_ticks=%llu frequencia_kHz=100000 dominio=wall_clock64 inicio_antes_wait2=comprovado pronto_nao_prova_residencia=sim evento_proprio=comprovado provas_XRT_FROM_DEVICE_HIP_join=normais retorno_publicado_sem_novo_enqueue=sim ultimo_zero_tardio_expiracao_nao_provam_retorno_tardio=sim nao_e_fence_NPU=sim neutralidade=nao_comprovada prazo_fisico=nao_garantido ordenacao_load_contador_ISA=pendente\n",
        (unsigned long long)registro.inicio, (unsigned long long)registro.ultimo_zero,
        (unsigned long long)registro.observacao, (unsigned long long)registro.ultima_amostra,
        (unsigned long long)registro.fim,
        publicado, registro.valor_final,
        registro.saida == SaidaObservadorE3::RETORNO_OBSERVADO ? "retorno_observado" : "orcamento_esgotado",
        (unsigned long long)orcamento_observador_E3_ticks) < 0 || std::fflush(stderr))
      throw std::runtime_error("falha ao publicar resultado do observador GPU");
  }

  /** Consulta a quantidade efetiva de recursos da variante escolhida.
   * @return size_t nove marcas históricas ou dez com RETORNO_WAIT2
   * @throws nenhuma Não lança.
   * @llmdoc Capacidade fixa não implica reserva/registro da décima marca desligada. */
  size_t quantidade_marcas_sonda_GPU() const noexcept {
    return sonda_GPU_retorno_wait2 ? size_t(MarcoSondaGPUE3::TOTAL)
        : size_t(MarcoSondaGPUE3::RETORNO_WAIT2);
  }

  /** Reserva as marcas efetivas e o par ligado antes de qualquer usuário GPU da sessão.
   * @return void
   * @throws std::exception criação HIP recusada, preservando eventual falha de liberação
   * @llmdoc A montagem ainda não submeteu trabalho. Em falha parcial destrói
   *   apenas handles adquiridos; destruição recusada conserva o handle no owner
   *   e a falha secundária, sem liberar pais ou inventar prova de conclusão.
   *   Aquisições do par ligado permanecem no owner até fechamento normal,
   *   inclusive em falha parcial; não há limpeza local dos handles emprestados.
   *   A memória das marcas nativas exige Mapped|Coherent explicitamente: não
   *   há tentativa com flags mais fracas, memset GPU ou sincronização adicional. */
  void montar_sonda_GPU() {
    if (!sonda_GPU_primeiro_comando) return;
    try {
      for (size_t indice = 0; indice < quantidade_marcas_sonda_GPU(); ++indice)
        verificar_orquestracao_HIP(hipEventCreate(&eventos_sonda_GPU[indice]));
    } catch (...) {
      const auto original = std::current_exception();
      for (auto &evento : eventos_sonda_GPU) if (evento) {
        const auto retorno = hipEventDestroy(evento);
        if (retorno == hipSuccess) evento = nullptr;
        else if (!falha_diagnostico)
          falha_diagnostico = std::make_exception_ptr(std::runtime_error(
              std::string("liberação parcial da sonda GPU E3: ") + hipGetErrorString(retorno)));
      }
      std::rethrow_exception(original);
    }
    auto &par = par_ligado_sonda_GPU;
    if (par.inicio || par.fim || par.preparado)
      throw std::logic_error("par ligado da sonda GPU E3 já reservado");
    verificar_orquestracao_HIP(hipEventCreate(&par.inicio));
    verificar_orquestracao_HIP(hipEventCreate(&par.fim));
    if (par.inicio == par.fim)
      throw std::logic_error("par ligado da sonda GPU E3 com handles iguais");
    for (const auto evento : eventos_sonda_GPU)
      if (evento == par.inicio || evento == par.fim)
        throw std::logic_error("par ligado da sonda GPU E3 reutiliza uma das marcas");
    if (evento_entrada == par.inicio || evento_entrada == par.fim)
      throw std::logic_error("par ligado da sonda GPU E3 reutiliza prova de entrada");
    for (const auto &fluxo : fluxos)
      if (fluxo.evento == par.inicio || fluxo.evento == par.fim)
        throw std::logic_error("par ligado da sonda GPU E3 reutiliza prova de fluxo");
    verificar_orquestracao_HIP(hipGetDevice(&dispositivo_marcas_nativas_GPU));
    verificar_orquestracao_HIP(hipDeviceGetAttribute(&frequencia_marcas_nativas_kHz,
        hipDeviceAttributeWallClockRate, dispositivo_marcas_nativas_GPU));
    if (frequencia_marcas_nativas_kHz <= 0)
      throw std::runtime_error("taxa wall_clock64 da sonda GPU E3 não positiva");
    void *memoria = nullptr;
    verificar_orquestracao_HIP(hipHostMalloc(&memoria,
        sizeof(MarcaNativaSondaGPU) * quantidade_marcas_sonda_GPU(), hipHostMallocMapped | hipHostMallocCoherent));
    marcas_nativas_HOST = static_cast<MarcaNativaSondaGPU *>(memoria);
    for (size_t indice = 0; indice < quantidade_marcas_sonda_GPU(); ++indice)
      marcas_nativas_HOST[indice] = {UINT64_MAX, UINT64_MAX};
    void *alias_GPU = nullptr;
    verificar_orquestracao_HIP(hipHostGetDevicePointer(&alias_GPU, marcas_nativas_HOST, 0));
    if (!alias_GPU) throw std::runtime_error("alias device das marcas nativas GPU E3 nulo");
    marcas_nativas_GPU = static_cast<MarcaNativaSondaGPU *>(alias_GPU);
    par.preparado = true;
    montar_observador_GPU();
  }

  /** Publica os contadores device somente após o caminho normal comprovar todos os usos.
   * @param nomes nomes das marcas, na ordem do enum e com capacidade máxima
   * @param fluxos_marcos nomes dos streams originais de cada marca
   * @return void
   * @throws std::exception registros ausentes, sentinela, tag ou escrita recusados
   * @llmdoc Chamador já exige join, plano consumido, origem e gerações comprovadas.
   *   Lê memória explicitamente coerente, sem cópia/sync/query novos. Publica
   *   ticks mesmo antes da validação HIP posterior; não os converte em duração
   *   de CPU/NPU/DMA nem certifica equivalência entre domínios RGP e wall_clock64. */
  void coletar_marcas_nativas_GPU_normal(
      const std::array<const char *, size_t(MarcoSondaGPUE3::TOTAL)> &nomes,
      const std::array<const char *, size_t(MarcoSondaGPUE3::TOTAL)> &fluxos_marcos) {
    if (!marcas_nativas_HOST || !marcas_nativas_GPU || frequencia_marcas_nativas_kHz <= 0)
      throw std::logic_error("sonda GPU E3 sem memória/taxa nativas reservadas");
    if (!sonda_GPU_P3_comprovada_antes_wait2)
      throw std::logic_error("sonda GPU E3 sem comprovar P3 antes de wait2");
    if (std::fprintf(stderr, "sonda_NPU_GPU_intervencao commandID=%llu modo=P3_comprovado_antes_wait2 evento_pos_kernel_P3=concluido esperas_adicionais=1 sem_sincronizacao_global=sim nao_equivale_fence_NPU=sim submissao_pode_mudar=sim\n",
        (unsigned long long)identidade_sonda_GPU) < 0)
      throw std::runtime_error("falha ao publicar intervenção P3 da sonda GPU E3");
    bool completas = true;
    for (size_t indice = 0; indice < quantidade_marcas_sonda_GPU(); ++indice) {
      const volatile auto &origem_marca = marcas_nativas_HOST[indice];
      const uint64_t instante = origem_marca.instante, identidade = origem_marca.identidade;
      const bool escrita = instante != UINT64_MAX && identidade == indice + 1;
      completas = completas && escrita;
      if (std::fprintf(stderr, "sonda_NPU_GPU_nativa commandID=%llu marco=%s indice=%zu fluxo=%s contador=%llu identidade=%llu escrita=%d frequencia_kHz=%d dispositivo=%d origem=wall_clock64 kernel=gravar_instante_sonda_GPU sem_hipEventElapsedTime=sim nao_equivale_fence=sim\n",
          (unsigned long long)identidade_sonda_GPU, nomes[indice], indice, fluxos_marcos[indice],
          (unsigned long long)instante, (unsigned long long)identidade, int(escrita),
          frequencia_marcas_nativas_kHz, dispositivo_marcas_nativas_GPU) < 0)
        throw std::runtime_error("falha ao publicar marca nativa GPU E3");
    }
    if (std::fprintf(stderr, "sonda_NPU_GPU_nativa resumo=1 marcas=%zu todas_escritas=%d memoria=Mapped_Coherent lancamentos_adicionais=%zu submissao_pode_mudar=sim qualificacao_temporal_RGP=pendente escopo=GPU_nao_NPU_ativa_nao_DMA_isolada_nao_CPU\n",
        quantidade_marcas_sonda_GPU(), int(completas), quantidade_marcas_sonda_GPU()) < 0 || std::fflush(stderr))
      throw std::runtime_error("falha ao publicar resumo das marcas nativas GPU E3");
    if (!completas) throw std::runtime_error("marcas nativas GPU E3 incompletas ou com identidade divergente");
    if (sonda_GPU_retorno_wait2) {
      const uint64_t P3 = marcas_nativas_HOST[size_t(MarcoSondaGPUE3::COMANDO_SUBMETIDO)].instante;
      const uint64_t retorno_wait2 = marcas_nativas_HOST[size_t(MarcoSondaGPUE3::RETORNO_WAIT2)].instante;
      const uint64_t P4 = marcas_nativas_HOST[size_t(MarcoSondaGPUE3::COMANDO_CONCLUIDO)].instante;
      if (retorno_wait2 < P3 || P4 < retorno_wait2)
        throw std::runtime_error("ordem nativa GPU inválida em P3/RETORNO_WAIT2/P4");
      if (std::fprintf(stderr, "sonda_NPU_GPU_retorno_wait2 commandID=%llu indice=9 fluxo=E3_0 retorno_bruto=no_timeout registro=antes_wrapper_e_validacao_COMPLETED esperas_adicionais=0 P3_retorno_ticks=%llu retorno_P4_ticks=%llu qualificacao_temporal_RGP=pendente nao_equivale_fence_NPU=sim atraso_publicacao_versus_execucao=nao_separado\n",
          (unsigned long long)identidade_sonda_GPU, (unsigned long long)(retorno_wait2 - P3),
          (unsigned long long)(P4 - retorno_wait2)) < 0)
        throw std::runtime_error("falha ao publicar diagnóstico RETORNO_WAIT2 da sonda GPU E3");
    }
  }

  /** Registra uma marca exclusiva, sem aguardar a GPU ou consultar relógio HOST.
   * @param marco identidade estática da marca
   * @param fluxo stream original que receberá o registro
   * @return void
   * @throws std::exception registro HIP ou identidade recusados
   * @llmdoc Não regrava handles. Falha conserva o primeiro diagnóstico e torna
   *   a prova fatal, pois um registro recusado não comprova usuários anteriores.
   *   A marca device precede o evento HIP. Fluxos E3 têm sua geração incrementada
   *   antes do launch; ORIGEM pertence ao pipeline e fica coberta pelo latch de
   *   origem e pelo evento de entrada posterior. Ambos podem alterar submissão. */
  void registrar_evento_sonda_GPU(MarcoSondaGPUE3 marco, hipStream_t fluxo) {
    const size_t indice = size_t(marco);
    try {
      if (indice >= quantidade_marcas_sonda_GPU() || !eventos_sonda_GPU[indice] || marcas_sonda_GPU[indice])
        throw std::logic_error("marca da sonda GPU E3 ausente ou repetida");
      if (!marcas_nativas_GPU) throw std::logic_error("sonda GPU E3 sem destino das marcas nativas");
      const std::array<const void *, size_t(MarcoSondaGPUE3::TOTAL)> funcoes{{
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::ORIGEM>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::PREPARO_COMPROVADO>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::A_PUBLICADO>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::B_PUBLICADO>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::COMANDO_SUBMETIDO>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::COMANDO_CONCLUIDO>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::C_PUBLICADO>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::INICIO_FAIXA_GPU>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::FIM_FAIXA_GPU>),
          reinterpret_cast<const void *>(gravar_instante_sonda_GPU<MarcoSondaGPUE3::RETORNO_WAIT2>)}};
      if (fluxo == fluxos[0].identificador) marcar(0);
      else if (fluxo == fluxos[1].identificador) marcar(1);
      else if (marco != MarcoSondaGPUE3::ORIGEM || !sonda_GPU_origem_pendente)
        throw std::logic_error("marca nativa GPU E3 fora dos fluxos próprios/origem retida");
      void *argumentos[] = {&marcas_nativas_GPU};
      verificar_orquestracao_HIP(hipLaunchKernel(funcoes[indice], dim3(1), dim3(1), argumentos, 0, fluxo));
      verificar_orquestracao_HIP(hipEventRecord(eventos_sonda_GPU[indice], fluxo));
      marcas_sonda_GPU[indice] = true;
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
      prova_falhou = true;
      throw;
    }
  }

  /** Comprova somente P3 antes da espera XRT na variante diagnóstica do comando1.
   * @return void
   * @throws std::exception marca ausente, uso repetido ou espera HIP recusada
   * @llmdoc Não muda gerações comprovadas, ERT, runs ou leases. O evento é
   *   exclusivo, gravado depois do kernel P3 no fluxo E3_0. Falha da espera
   *   é fatal e mantém o run/owner retidos. Não usa relógio HOST, espera global
   *   ou novo kernel; defaultoff retorna sem consultar/sincronizar. O sucesso
   *   exclui só P3 represado durante wait2 e não prova término da NPU. */
  void comprovar_P3_sonda_GPU_antes_wait2() {
    if (!sonda_GPU_primeiro_comando || sonda_GPU_comprovada) return;
    exigir_escopo();
    const size_t indice = size_t(MarcoSondaGPUE3::COMANDO_SUBMETIDO);
    if (!sonda_GPU_armada || identidade_comando != 1 ||
        !marcas_sonda_GPU[indice] || !eventos_sonda_GPU[indice] ||
        sonda_GPU_P3_comprovada_antes_wait2 || runs_em_voo.size() != 1 ||
        transferencia_pendente || start_pendente || estado.load() != EstadoOperacaoE3::NPU_EM_VOO)
      throw std::logic_error("prova P3 da sonda GPU E3 fora do primeiro run submetido");
    origem = "sonda_GPU_P3_antes_wait2";
    ++esperas_GPU;
    try {
      verificar_orquestracao_HIP(hipEventSynchronize(eventos_sonda_GPU[indice]));
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
      prova_falhou = true;
      throw;
    }
    sonda_GPU_P3_comprovada_antes_wait2 = true;
  }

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
   *   para manter o invariante de que a prova do fluxo 0 cobre o fluxo 1.
   *   Observador tem prova própria e nunca é coberto por essas gerações. */
  bool usuario_pendente() const noexcept {
    if (observador_submetido && !observador_comprovado) return true;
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
    if (observador_submetido && !observador_comprovado) return;
    leases_aguardando.erase(std::remove_if(leases_aguardando.begin(), leases_aguardando.end(),
        [this](const LoteRetidoE3 &lote) noexcept {
          return lote.geracao0 <= fluxos[0].comprovada && lote.geracao1 <= fluxos[1].comprovada;
        }), leases_aguardando.end());
  }

  /** Espera o evento do fluxo 0 e declara comprovado só o que ele cobre.
   * @return void
   * @throws std::runtime_error erro HIP; erro da própria espera é fatal
   * @llmdoc Espera normal de prova host↔GPU da sessão. A sonda diagnóstica
   *   possui uma espera exclusiva de P3, sem promover gerações de prova.
   *   Fluxo 1 é declarado comprovado até a geração unida antes da gravação
   *   do evento esperado, nunca além. */
  void esperar_fluxo0() {
    if (!enfileirado(0) && !publicado(0)) return;
    verificar_orquestracao_HIP(hipGetLastError());
    if (enfileirado(0)) gravar(0);
    ++esperas_GPU;
    const uint64_t geracao0 = fluxos[0].gravada, geracao1 = geracao1_coberta_por_evento0;
    hipError_t codigo;
    try { codigo = observacaoHOST::medir_HOST_prefill("E3_espera_HIP_existente", [&] {
      return hipEventSynchronize(fluxos[0].evento);
    }); }
    catch (...) { prova_falhou = true; throw; }
    if (codigo != hipSuccess) { prova_falhou = true; verificar_orquestracao_HIP(codigo); }
    if (fluxos[0].comprovada < geracao0) fluxos[0].comprovada = geracao0;
    if (fluxos[1].comprovada < geracao1) fluxos[1].comprovada = geracao1;
    soltar_lotes_comprovados();
  }

  /** Registra o retorno bruto no_timeout exclusivamente no comando1 da variante extra.
   * @param comando run ainda retido que acaba de retornar da espera normal
   * @return void
   * @throws std::exception dependência/identidade recusada ou falha de registro HIP
   * @llmdoc Chamado dentro da lambda wait2, antes do wrapper e de state(). Exige
   *   P3 já comprovado e não remove run, lease ou estado ERT; não espera na GPU.
   *   O catch de esperar_run conserva a fatalidade também para falha diagnóstica. */
  void registrar_retorno_wait2_sonda_GPU(xrt::run &comando) {
    exigir_escopo();
    if (!sonda_GPU_retorno_wait2 || !sonda_GPU_primeiro_comando ||
        !sonda_GPU_armada || sonda_GPU_comprovada || !sonda_GPU_origem_pendente ||
        identidade_comando != 1 || !sonda_GPU_P3_comprovada_antes_wait2 ||
        runs_em_voo.size() != 1 || runs_em_voo.front() != &comando ||
        transferencia_pendente || start_pendente || estado.load() != EstadoOperacaoE3::NPU_EM_VOO)
      throw std::logic_error("marca RETORNO_WAIT2 fora do comando1 opt-in com P3 comprovado");
    registrar_marco_sonda_GPU(MarcoSondaGPUE3::RETORNO_WAIT2);
  }

  /** Espera um run com wait2, classificando toda exceção da espera como fatal.
   * @param comando run em voo
   * @param registrar_retorno_wait2 contexto explícito do comando1 normal; false no dreno
   * @param observar_retorno contexto explícito do observador próprio; false no dreno
   * @return bool true se retornou no_timeout; false se timeout HOST
   * @throws std::exception qualquer exceção da própria espera ou marca extra (fatal)
   * @llmdoc Timeout HOST não é término: o run segue em voo; observador não
   *   comprovado exige retenção conservadora, sem dreno. A marca9 não aloca,
   *   não espera e só registra depois de no_timeout bruto.
   *   Observador publica SEM_TIMEOUT/TIMEOUT/EXCECAO na fronteira bruta, sem HIP;
   *   dreno não regrava sua publicação única e erro de wrapper não a sobrescreve. */
  bool esperar_run(xrt::run &comando, bool registrar_retorno_wait2 = false, bool observar_retorno = false) {
    ++esperas_NPU;
    std::cv_status retorno;
    try {
      if (observar_retorno && (!observador_GPU_retorno || !observador_inicio_comprovado || observador_publicado))
        throw std::logic_error("publicação do observador fora da espera bruta única");
      /** Preserva a fronteira bruta antes de retornar ao wrapper diagnóstico.
       * @return std::cv_status desfecho bruto da espera XRT
       * @throws std::exception erro XRT ou falha da marca9 quando habilitada
       * @llmdoc Capturas pertencem ao escopo serial; observador publica por
       *   store release/system tanto no retorno quanto no catch da própria XRT. */
      retorno = observacaoHOST::medir_HOST_prefill("E3_wait2_HOST", [&] {
        const auto inicio_wait2 = diagnostico_NPU.ativo()
            ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::cv_status retorno_bruto;
        try { retorno_bruto = comando.wait2(std::chrono::milliseconds(prazo_controle_E3_ms)); }
        catch (...) {
          if (observar_retorno) publicar_desfecho_observador(DesfechoBrutoObservadorE3::EXCECAO);
          throw;
        }
        if (diagnostico_NPU.ativo()) {
          const double ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - inicio_wait2).count();
          diagnostico_NPU.registrar_wait2_ms(ms);
        }
        if (observar_retorno)
          publicar_desfecho_observador(retorno_bruto == std::cv_status::no_timeout
              ? DesfechoBrutoObservadorE3::SEM_TIMEOUT : DesfechoBrutoObservadorE3::TIMEOUT);
        if (registrar_retorno_wait2 && retorno_bruto == std::cv_status::no_timeout)
          registrar_retorno_wait2_sonda_GPU(comando);
        return retorno_bruto;
      });
    } catch (...) { prova_falhou = true; throw; }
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
      throw std::runtime_error("run E3 retornou de wait2 sem COMPLETED (ERT=" +
                               std::to_string(static_cast<int>(lido)) + "); dono retido");
    }
  }

protected:
  /** Constrói somente estado host e conserva a capacidade privada, se houver.
   * @param permissao capacidade qualificada ou nula para o caminho bloqueado
   * @param sondaGPUPrimeiroComando reserva diagnóstico GPU opt-in do comando1
   * @param modoPreparoB ordem do preparo de B da soma densa (opção HOST prefill_preparo_B)
   * @param pesosBUnico preparo e sincronização únicos de B da camada 0 (verdadeiro por padrão)
   * @param esperaLoteAssincrona sincronização não bloqueante por evento HIP no stream do prefill (verdadeiro por padrão)
   * @param diagnostico telemetria diagnóstica da NPU fora do caminho quente (falso por padrão)
   * @return ControleSessaoE3 controlador sem recursos
   * @throws std::invalid_argument flag inválida, dependência ausente, variantes incompatíveis,
   *   modo de preparo inválido ou variável antiga MEGAKERNEL_E3_PREPARO_B_ANTECIPADO definida
   * @llmdoc Aquisição acontece dentro do escopo de montagem do owner concreto.
   *   As intervenções diagnósticas leem ambiente uma vez e nunca habilitam a sonda
   *   de base; o modo de preparo vem só da configuração. */
  explicit ControleSessaoE3(std::shared_ptr<const AdmissaoNormalEntradaE3> permissao = {},
      bool sondaGPUPrimeiroComando = false, ModoPreparoBE3 modoPreparoB = ModoPreparoBE3::NORMAL,
      bool pesosBUnico = true,
      bool esperaLoteAssincrona = true, bool diagnostico = false)
      : admissao_normal(std::move(permissao)), sonda_GPU_primeiro_comando(sondaGPUPrimeiroComando),
        sonda_GPU_retorno_wait2(ler_sonda_GPU_retorno_wait2(sondaGPUPrimeiroComando)),
        observador_GPU_retorno(ler_observador_GPU_retorno(sondaGPUPrimeiroComando, sonda_GPU_retorno_wait2)),
        modo_preparo_B(validar_modo_preparo_B(modoPreparoB)),
        espera_lote_assincrona(esperaLoteAssincrona),
        controle_B_unico(pesosBUnico),
        diagnostico_NPU(diagnostico) {}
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
      if (usuario_pendente()) throw std::logic_error("etapa E3 retornou com usuário não comprovado");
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
    montar_sonda_GPU();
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
    if (escopo || obter_falha_fatal() || sonda_GPU_origem_pendente || usuario_pendente() ||
        (atual != EstadoOperacaoE3::VAZIO && atual != EstadoOperacaoE3::QUIESCENTE &&
         atual != EstadoOperacaoE3::QUIESCENTE_COM_FALHA && atual != EstadoOperacaoE3::FALHA_LIBERACAO)) {
      devolver_controle();
      return false;
    }
    try {
      unir_fluxo1();
      esperar_fluxo0();
      if (usuario_pendente() || publicado(0) || publicado(1))
        throw std::logic_error("fechamento E3 sem comprovar os dois fluxos");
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

  /** Comprova trabalho GPU enfileirado no fluxo 0 durante a montagem única (A4.1).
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
   * @llmdoc O owner chama depois de runs/desregistros/BOs/bases/device. Observador
   *   submetido sem prova própria é recusado já em iniciar_fechamento, antes de
   *   liberar qualquer BO; a guarda local adicional não substitui aquela prova.
   *   Liberação do armazenamento encerra lifetime do registro trivial. */
  void finalizar_fechamento() {
    if (observador_submetido && !observador_comprovado)
      throw std::logic_error("fechamento do observador GPU sem evento próprio comprovado");
    if (observador_HOST) {
      verificar_orquestracao_HIP(hipHostFree(observador_HOST));
      observador_HOST = nullptr;
      observador_GPU = nullptr;
    }
    if (evento_observador_GPU) {
      verificar_orquestracao_HIP(hipEventDestroy(evento_observador_GPU));
      evento_observador_GPU = nullptr;
    }
    if (fluxo_observador_GPU) {
      verificar_orquestracao_HIP(hipStreamDestroy(fluxo_observador_GPU));
      fluxo_observador_GPU = nullptr;
    }
    if (marcas_nativas_HOST) {
      verificar_orquestracao_HIP(hipHostFree(marcas_nativas_HOST));
      marcas_nativas_HOST = nullptr;
      marcas_nativas_GPU = nullptr;
    }
    for (auto *evento : {&par_ligado_sonda_GPU.inicio, &par_ligado_sonda_GPU.fim}) if (*evento) {
      verificar_orquestracao_HIP(hipEventDestroy(*evento));
      *evento = nullptr;
    }
    for (auto &evento : eventos_sonda_GPU) if (evento) {
      verificar_orquestracao_HIP(hipEventDestroy(evento));
      evento = nullptr;
    }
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
    if (sonda_GPU_origem_pendente) prova_falhou = true;
    if (estado == EstadoOperacaoE3::FALHA_LIBERACAO) return;
    estado = (obter_falha_fatal() || usuario_pendente())
        ? EstadoOperacaoE3::INDETERMINADO : EstadoOperacaoE3::QUIESCENTE_COM_FALHA;
  }

  /** Verifica autoridade exclusiva do corpo capturado antes de qualquer uso.
   * @return void
   * @throws std::logic_error admissão fechada
   * @llmdoc Não há produtor concorrente autorizado pelos métodos desta sessão. */
  void exigir_escopo() const {
    if (!escopo || !admissao) throw std::logic_error("E3 fora do escopo proprietário exclusivo");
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
    throw std::invalid_argument("ponteiro externo E3 sem lease integral");
  }

  /** Obtém um fluxo da sessão.
   * @param indice zero ou um
   * @return hipStream_t fluxo exclusivo
   * @throws std::logic_error fluxo ausente ou fora do escopo
   * @llmdoc O pipeline nunca lança por este identificador. */
  hipStream_t obter_fluxo(size_t indice = 0) const {
    exigir_escopo();
    if (indice >= fluxos.size() || !fluxos[indice].identificador) throw std::logic_error("fluxo E3 não montado");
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
        throw std::logic_error("entrada E3 fora de sessão quiescente e livre");
      if (fluxo_pipeline == fluxos[0].identificador || fluxo_pipeline == fluxos[1].identificador)
        throw std::invalid_argument("fluxo do pipeline não pode ser fluxo E3");
      if (sonda_GPU_primeiro_comando && !sonda_GPU_armada && !identidade_comando) {
        sonda_GPU_armada = true;
        sonda_GPU_origem_pendente = true;
        registrar_evento_sonda_GPU(MarcoSondaGPUE3::ORIGEM, fluxo_pipeline);
      }
      verificar_orquestracao_HIP(hipEventRecord(evento_entrada, fluxo_pipeline));
      entrada_gravada = gravada = true;
    } catch (...) {
      if (!falha) falha = std::current_exception();
      if (sonda_GPU_origem_pendente) prova_falhou = true;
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
        throw std::logic_error("publicação E3 sem operação concluída a encadear");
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
   *   espera) não é drenado: reter o dono. Observador submetido sem sua prova
   *   normal também bloqueia dreno, inclusive após timeout HOST. Sem observador
   *   pendente, timeout HOST pode ser drenado por nova chamada explícita. */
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
        throw std::logic_error("dreno E3 sem comprovar os dois fluxos");
      leases_operacao.clear();
      estado = EstadoOperacaoE3::QUIESCENTE_COM_FALHA;
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
    }
    const auto resultado = estado.load();
    devolver_controle();
    return resultado;
  }

  /** Consome a entrada gravada: os fluxos E3 esperam o produtor na GPU.
   * @param usar_fluxo1 a operação também usa o fluxo 1
   * @return void
   * @throws std::exception entrada ausente ou erro HIP
   * @llmdoc Sem espera no host. O cedente não enfileira usos das regiões
   *   cedidas até encadear a publicação. */
  void aguardar_entrada(bool usar_fluxo1) {
    exigir_escopo();
    if (!entrada_gravada) throw std::logic_error("operação E3 sem evento de entrada gravado");
    entrada_gravada = false;
    marcar(0);
    verificar_orquestracao_HIP(hipStreamWaitEvent(fluxos[0].identificador, evento_entrada, 0));
    if (usar_fluxo1) {
      marcar(1);
      verificar_orquestracao_HIP(hipStreamWaitEvent(fluxos[1].identificador, evento_entrada, 0));
    }
  }

  /** Informa a ordem de preparo selecionada para a soma densa.
   * @return ModoPreparoBE3 NORMAL, ANTECIPADO ou ANTECIPADO_FAIXA_APOS_X
   * @llmdoc Valor imutável recebido na construção e conferido por validar_modo_preparo_B. */
  ModoPreparoBE3 obter_modo_preparo_B() const noexcept { return modo_preparo_B; }

  /** Informa se o modo de preparo/sync único de B (A4.1) está ativo. @return bool */
  bool obter_pesos_B_unico() const noexcept { return controle_B_unico.habilitado(); }

  /** Acesso ao controlador de preparo único de B da sessão (A4.1). @return ControladorBUnicoE3& */
  ControladorBUnicoE3 &obter_controle_B_unico() noexcept { return controle_B_unico; }

  /** Acesso somente leitura ao controlador de preparo único de B (A4.1). @return const ControladorBUnicoE3& */
  const ControladorBUnicoE3 &obter_controle_B_unico() const noexcept { return controle_B_unico; }

  /** Quantidade real de sincronizações TO_DEVICE de B desde a montagem (A4.1). @return uint64_t */
  uint64_t obter_sincronizacoes_B() const noexcept { return controle_B_unico.sincronizacoes_B(); }

  /** Informa se a sincronização assíncrona via evento HIP (A4.4) está ativa. @return bool */
  bool obter_espera_lote_assincrona() const noexcept { return espera_lote_assincrona; }

  /** Retorna o evento HIP de publicação da sessão E3 para espera assíncrona (A4.4).
   * @return hipEvent_t evento do fluxo 0 (nulo se não montado)
   * @llmdoc Permite ao stream do prefill usar hipStreamWaitEvent sem travar a thread do lote. */
  hipEvent_t obter_evento_publicacao() const noexcept { return fluxos[0].evento; }

  /** Acesso à telemetria diagnóstica fora do caminho quente (A4.4). @return DiagnosticoNPUE3& */
  DiagnosticoNPUE3 &obter_diagnostico() noexcept { return diagnostico_NPU; }

  /** Acesso somente leitura à telemetria diagnóstica (A4.4). @return const DiagnosticoNPUE3& */
  const DiagnosticoNPUE3 &obter_diagnostico() const noexcept { return diagnostico_NPU; }

  /** Faz o fluxo 1 esperar, na GPU, todo o trabalho já enfileirado no fluxo 0.
   * @return void
   * @throws std::logic_error fora do escopo ou sem trabalho enfileirado no fluxo 0
   * @throws std::runtime_error erro HIP
   * @llmdoc Sem espera no host. Grava o evento do fluxo 0 (gravar não é prova) e
   *   enfileira hipStreamWaitEvent no fluxo 1. A união posterior do fluxo 1 ao
   *   fluxo 0 e as provas de consumo seguem inalteradas. Usado só por ANTECIPADO_FAIXA_APOS_X. */
  void ordenar_fluxo1_apos_fluxo0() {
    exigir_escopo();
    if (!enfileirado(0)) throw std::logic_error("ordem fluxo1 após fluxo0 sem trabalho enfileirado no fluxo 0");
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
  void iniciar_GPU(size_t indice = 0, bool consumo = false) {
    obter_fluxo(indice);
    marcar(indice);
    estado = consumo ? EstadoOperacaoE3::CONSUMO_GPU : EstadoOperacaoE3::PREPARO_GPU;
  }

  /** Enfileira cópia D2H para as palavras host fixadas no fluxo 0.
   * @param destino campo de PalavrasHostE3
   * @param origem região GPU coberta por lease
   * @param bytes tamanho
   * @return void
   * @throws std::exception lease ausente ou erro HIP
   * @llmdoc Valor válido somente depois da próxima espera do fluxo 0. */
  void copiar_para_host(void *destino, const void *origem, size_t bytes) {
    exigir_lease(origem, bytes);
    iniciar_GPU(0, true);
    verificar_orquestracao_HIP(observacaoHOST::medir_HOST_prefill("E3_palavra_D2H_submissao", [&] {
      return hipMemcpyAsync(destino, origem, bytes, hipMemcpyDeviceToHost, fluxos[0].identificador);
    }, bytes, "HIP_D2H_assincrono"));
  }

  /** Espera o lote do fluxo 0 junto com a cópia da palavra de erro.
   * @param erros palavra GPU coberta por lease
   * @return unsigned valor da palavra após o lote
   * @throws std::exception erro HIP ou lease ausente
   * @llmdoc Uma espera por lote: a cópia do erro entra antes do evento, sem
   *   segunda sincronização. */
  unsigned esperar_lote(const unsigned *erros) {
    const auto inicio = diagnostico_NPU.ativo()
        ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    copiar_para_host(&palavras->erro, erros, sizeof(unsigned));
    esperar_fluxo0();
    if (diagnostico_NPU.ativo()) {
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - inicio).count();
      diagnostico_NPU.registrar_preparo_espera_lote_ms(ms);
    }
    return palavras->erro;
  }

  /** Registra uma fronteira no stream E3 original apenas durante o comando1.
   * @param marco marca exclusiva, diferente da origem do pipeline
   * @param indice_fluxo zero para publicação/preparo, um para a faixa complementar
   * @return void
   * @throws std::exception contrato ou registro HIP recusados
   * @llmdoc As marcas nativas precedentes incrementam gerações antes de launch;
   *   o evento final já existente cobre as marcas dos dois streams. Não cria
   *   dependência entre streams além das provas originais; falha retém o owner. */
  void registrar_marco_sonda_GPU(MarcoSondaGPUE3 marco, size_t indice_fluxo = 0) {
    if (!sonda_GPU_primeiro_comando || sonda_GPU_comprovada) return;
    exigir_escopo();
    if (!sonda_GPU_armada || marco == MarcoSondaGPUE3::ORIGEM)
      throw std::logic_error("fronteira da sonda GPU E3 sem origem válida");
    registrar_evento_sonda_GPU(marco, obter_fluxo(indice_fluxo));
  }

  /** Empresta o par ligado exclusivamente à primeira entrada densa admitida.
   * @param fluxo stream E3_1 já marcado como possível usuário
   * @return DiagnosticoLancamentoDenso* vista sem posse, ou nula sem sonda/ após comando comprovado
   * @throws std::logic_error preparo, admissão, stream ou uso único inválidos
   * @llmdoc Aqui submeter_NPU ainda não incrementou o ordinal. A seleção usa
   *   sonda armada não comprovada e plano ainda não usado, nunca ordinal==1.
   *   Nenhum handle recebe registro externo, limpeza local ou nova cerca. */
  ::megakernel::prefill_denso::DiagnosticoLancamentoDenso *emprestar_par_ligado_sonda_GPU(hipStream_t fluxo) {
    if (!sonda_GPU_primeiro_comando || sonda_GPU_comprovada) return nullptr;
    exigir_escopo();
    auto &par = par_ligado_sonda_GPU;
    if (!sonda_GPU_armada || !sonda_GPU_origem_pendente || !par.preparado ||
        par.emprestado || par.tentativa || par.retornou || par.aceita ||
        identidade_comando || comandos_consumidos || comando_sincronizado ||
        !obter_admissao_normal()->obter_comandos_previstos() || fluxo != obter_fluxo(1))
      throw std::logic_error("empréstimo do par ligado E3 fora da primeira entrada densa");
    par.fluxo = fluxo;
    par.emprestado = true;
    return &par;
  }

  /** Consulta e publica as marcas preservadas somente no término normal do plano.
   * @return void
   * @throws std::exception prova, identidade, consulta, intervalo ou escrita recusados
   * @llmdoc Não sincroniza nem consulta relógio HOST. O owner exige join antes
   *   desta chamada; as provas HIP do consumo e o plano inteiro precisam estar
   *   concluídos. Primeiro publica contadores nativos/tag/taxa, independentemente
   *   da validade numérica dos eventos. Os números API posteriores vêm de
   *   hipEventElapsedTime, inclusive posições relativas à origem comum.
   *   Envelopes não isolam DMA, NPU ativa ou duração CPU.
   *   Marcas podem mudar submissão; lotes represados deixam a separação inconclusiva.
   *   Exceções de consulta identificam operação, índice, par, fase, fluxos e retorno
   *   HIP. Saída numérica só é lida após sucesso; valores rejeitados e posições já
   *   obtidas conservam representação hexadecimal exata e classificação, sem
   *   corrigir sinais, substituir intervalos ou acrescentar consultas/esperas.
   *   Cada par G0/G1 e K0/K1 recebe uma consulta por evento e um ElapsedTime
   *   entre si, em escopos diagnósticos separados. Falhar um deles não impede
   *   coletar o outro ou a decomposição; a primeira exceção é propagada ao fim.
   *   A decomposição só é publicada integralmente válida, e só pares válidos
   *   são comparados. K0/K1 nunca é consultado contra O/G0/G1. O recibo fixa
   *   stream, função, símbolo, forma e commandID efetivo; zero publicado não
   *   certifica validade física. */
  void coletar_sonda_GPU_normal() {
    if (!sonda_GPU_primeiro_comando) return;
    if (sonda_GPU_coletada) throw std::logic_error("sonda GPU E3 já coletada");
    if (escopo || estado.load() != EstadoOperacaoE3::QUIESCENTE || falha || falha_diagnostico ||
        !sonda_GPU_comprovada || sonda_GPU_origem_pendente || identidade_sonda_GPU != 1 ||
        comandos_consumidos != obter_admissao_normal()->obter_comandos_previstos() ||
        entrada_gravada || publicacao_pronta || usuario_pendente() || publicado(0) || publicado(1))
      throw std::logic_error("sonda GPU E3 sem término normal, plano inteiro e provas HIP do comando1");
    const size_t efetivas = size_t(std::count(marcas_sonda_GPU.begin(),
        marcas_sonda_GPU.begin() + quantidade_marcas_sonda_GPU(), true));
    if (efetivas != quantidade_marcas_sonda_GPU())
      throw std::logic_error("sonda GPU E3 sem todas as marcas efetivas da variante");
    const auto &par_ligado = par_ligado_sonda_GPU;
    if (!par_ligado.preparado || !par_ligado.emprestado || !par_ligado.tentativa ||
        !par_ligado.retornou || !par_ligado.aceita || par_ligado.retorno != hipSuccess ||
        par_ligado.identidadeComando != identidade_sonda_GPU || !par_ligado.funcao ||
        !par_ligado.simbolo || par_ligado.fluxo != fluxos[1].identificador)
      throw std::logic_error("sonda GPU E3 sem identidade e aceite do par ligado");
    const std::array<const char *, size_t(MarcoSondaGPUE3::TOTAL)> nomes{{
        "O", "P0", "P1", "P2", "P3", "P4", "P5", "G0", "G1", "RETORNO_WAIT2"}};
    const std::array<const char *, 6> fases{{"A_publicacao_dispositivo", "B_publicacao_dispositivo", "submissao_comando",
        "espera_conclusao_ERT", "C_publicacao_HOST", "faixa_GPU_complementar"}};
    const std::array<std::array<size_t, 2>, 6> pares{{{{1, 2}}, {{2, 3}}, {{3, 4}}, {{4, 5}}, {{5, 6}}, {{7, 8}}}};
    const std::array<const char *, size_t(MarcoSondaGPUE3::TOTAL)> fluxos_marcos{{"pipeline", "E3_0", "E3_0", "E3_0", "E3_0",
        "E3_0", "E3_0", "E3_1", "E3_1", "E3_0"}};
    std::array<float, size_t(MarcoSondaGPUE3::TOTAL)> posicoes;
    std::array<float, 6> intervalos;
    size_t quantidade_posicoes_obtidas = 0;
    /** Descreve somente um valor devolvido por consulta HIP bem-sucedida.
     * @param valor saída original da API, sem correção numérica
     * @return std::string valor em milissegundos hexadecimal e classificação
     * @throws std::exception formatação recusada ou alocação falhou
     * @llmdoc A promoção float para double preserva o valor para %a; zero de
     *   qualquer sinal continua válido, sem normalização ou tolerância. */
    const auto descrever_valor = [](float valor) -> std::string {
      const char *classificacao = std::isnan(valor) ? "NaN" :
          std::isinf(valor) ? (std::signbit(valor) ? "infinito_negativo" : "infinito_positivo") :
          valor == 0.0f ? "zero" : valor < 0.0f ? "finito_negativo" : "finito_positivo";
      char texto[128];
      const int escritos = std::snprintf(texto, sizeof(texto), "valor_GPU_ms=%a classificacao=%s",
          double(valor), classificacao);
      if (escritos < 0 || size_t(escritos) >= sizeof(texto))
        throw std::runtime_error("falha ao representar valor nativo da sonda GPU E3");
      return std::string(texto, size_t(escritos));
    };
    /** Identifica a consulta recusada e as posições cuja API já retornou sucesso.
     * @param operacao nome da API HIP consultada
     * @param indice índice da consulta no respectivo laço, base zero
     * @param inicio índice do marco inicial ou do marco consultado
     * @param fim índice do marco final ou do mesmo marco consultado
     * @param fase posição, consulta de marco ou fase do intervalo
     * @param retorno código HIP efetivamente recebido
     * @return std::string contexto sem ler saídas de APIs que falharam
     * @throws std::exception formatação recusada ou alocação falhou
     * @llmdoc Nomes de fluxos indicam os locais estáticos de registro. Posições
     *   obtidas não são intervalos substitutos nem prova de validade numérica. */
    const auto montar_diagnostico = [&](const char *operacao, size_t indice, size_t inicio,
        size_t fim, const char *fase, hipError_t retorno) -> std::string {
      std::string texto = "operacao=" + std::string(operacao) + " indice=" + std::to_string(indice) +
          " inicio=" + nomes[inicio] + " fim=" + nomes[fim] + " fase=" + fase +
          " fluxo_inicial=" + fluxos_marcos[inicio] + " fluxo_final=" + fluxos_marcos[fim] +
          " retorno_HIP=" + std::to_string(static_cast<int>(retorno)) +
          " nome_HIP=" + hipGetErrorName(retorno) + " posicoes_desde_O_obtidas={";
      for (size_t posicao = 0; posicao < quantidade_posicoes_obtidas; ++posicao) {
        if (posicao) texto += ";";
        texto += std::string(nomes[posicao]) + ":" + descrever_valor(posicoes[posicao]);
      }
      return texto + "}";
    };
    try {
      coletar_observador_GPU_normal();
      coletar_marcas_nativas_GPU_normal(nomes, fluxos_marcos);
      if (std::fprintf(stderr, "sonda_NPU_GPU_ligada commandID=%llu preparado=%d tentativa=%d retornou=%d aceita=%d retorno_HIP=%d nome_HIP=%s G0=%p G1=%p K0=%p K1=%p fluxo=E3_1 stream=%p kernel=%p simbolo=\"%s\" grade_blocos=%u,1,1 bloco_threads=%u,1,1 M=%d N=%d K=%d Ntotal=%d inicioN=%d quantidadeN=%d passoX=%d passoY=%d flags=0 shared_bytes=0 handles_distintos=sim relogio_independente=nao par_nao_e_fence=sim\n",
          (unsigned long long)par_ligado.identidadeComando, int(par_ligado.preparado), int(par_ligado.tentativa),
          int(par_ligado.retornou), int(par_ligado.aceita), int(par_ligado.retorno), hipGetErrorName(par_ligado.retorno),
          reinterpret_cast<void*>(eventos_sonda_GPU[size_t(MarcoSondaGPUE3::INICIO_FAIXA_GPU)]),
          reinterpret_cast<void*>(eventos_sonda_GPU[size_t(MarcoSondaGPUE3::FIM_FAIXA_GPU)]),
          reinterpret_cast<void*>(par_ligado.inicio), reinterpret_cast<void*>(par_ligado.fim),
          reinterpret_cast<void*>(par_ligado.fluxo), par_ligado.funcao, par_ligado.simbolo,
          par_ligado.blocos, par_ligado.tamanhoBloco, par_ligado.m, par_ligado.n, par_ligado.k,
          par_ligado.canaisTotais, par_ligado.inicioN, par_ligado.n, par_ligado.passoX, par_ligado.passoY) < 0)
        throw std::runtime_error("falha ao publicar identidade do par ligado GPU E3");
      std::exception_ptr primeira_falha;
      /** Conserva a primeira exceção e relata separadamente cada coleta recusada.
       * @param coleta identidade do recorte diagnóstico
       * @return void
       * @throws nenhuma Não propaga as exceções capturadas.
       * @llmdoc Chamado somente em catch; não altera provas de consumo ou recursos. */
      const auto preservar_falha = [&](const char *coleta) {
        const auto atual = std::current_exception();
        if (!primeira_falha) primeira_falha = atual;
        try { std::rethrow_exception(atual); }
        catch (const std::exception &erro) {
          std::fprintf(stderr, "sonda_NPU_GPU coleta=%s valido=0 erro=\"%s\"\n", coleta, erro.what());
        } catch (...) {
          std::fprintf(stderr, "sonda_NPU_GPU coleta=%s valido=0 erro=excecao_nao_padrao\n", coleta);
        }
      };
      /** Coleta um par exclusivo sem depender da validade da decomposição completa.
       * @param inicio evento inicial já coberto pela prova normal de consumo
       * @param fim evento final já coberto pela mesma prova
       * @param nome_inicio identidade publicada do evento inicial
       * @param nome_fim identidade publicada do evento final
       * @return float intervalo finito não negativo em milissegundos
       * @throws std::exception consulta, valor ou saída diagnóstica recusados
       * @llmdoc Uma Query por evento e um ElapsedTime por par. Falha de Query
       *   mantém a retenção fatal existente; saída de API recusada nunca é lida.
       *   Valores inclusive negativos/NaN/infinito são descritos após hipSuccess,
       *   antes da rejeição. Não normaliza sinais nem acrescenta sincronização. */
      const auto coletar_par = [&](hipEvent_t inicio, hipEvent_t fim,
          const char *nome_inicio, const char *nome_fim) -> float {
        const std::array<hipEvent_t, 2> eventos{{inicio, fim}};
        const std::array<const char *, 2> nomes_par{{nome_inicio, nome_fim}};
        for (size_t indice = 0; indice < eventos.size(); ++indice) {
          const auto retorno = hipEventQuery(eventos[indice]);
          if (retorno != hipSuccess) {
            prova_falhou = true;
            estado = EstadoOperacaoE3::INDETERMINADO;
          }
          if (std::fprintf(stderr, "sonda_NPU_GPU_par commandID=%llu operacao=hipEventQuery inicio=%s fim=%s marco=%s retorno_HIP=%d nome_HIP=%s saida_numerica=nao_aplicavel\n",
              (unsigned long long)identidade_sonda_GPU, nome_inicio, nome_fim, nomes_par[indice],
              int(retorno), hipGetErrorName(retorno)) < 0)
            throw std::runtime_error("falha ao publicar consulta do par GPU E3");
          if (retorno != hipSuccess)
            throw std::runtime_error("consulta do par GPU E3 recusada: marco=" + std::string(nomes_par[indice]) +
                " retorno_HIP=" + std::to_string(int(retorno)) + " nome_HIP=" + hipGetErrorName(retorno));
        }
        float intervalo;
        const auto retorno = hipEventElapsedTime(&intervalo, inicio, fim);
        const std::string valor = retorno == hipSuccess ? descrever_valor(intervalo) :
            "saida_numerica=nao_interpretada classificacao=nao_disponivel";
        const bool valido = retorno == hipSuccess && std::isfinite(intervalo) && intervalo >= 0.0f;
        if (std::fprintf(stderr, "sonda_NPU_GPU_par commandID=%llu operacao=hipEventElapsedTime inicio=%s fim=%s retorno_HIP=%d nome_HIP=%s %s valido=%d relogio_independente=nao par_nao_e_fence=sim\n",
            (unsigned long long)identidade_sonda_GPU, nome_inicio, nome_fim, int(retorno),
            hipGetErrorName(retorno), valor.c_str(), int(valido)) < 0)
          throw std::runtime_error("falha ao publicar intervalo do par GPU E3");
        if (!valido)
          throw std::runtime_error("intervalo do par GPU E3 recusado: inicio=" + std::string(nome_inicio) +
              " fim=" + nome_fim + " retorno_HIP=" + std::to_string(int(retorno)) + " " + valor);
        return intervalo;
      };
      float intervalo_ligado;
      bool registro_valido = false, ligado_valido = false;
      try {
        intervalos[5] = coletar_par(eventos_sonda_GPU[7], eventos_sonda_GPU[8], "G0", "G1");
        registro_valido = true;
      } catch (...) { preservar_falha("G0_G1"); }
      try {
        intervalo_ligado = coletar_par(par_ligado.inicio, par_ligado.fim, "K0", "K1");
        ligado_valido = true;
      } catch (...) { preservar_falha("K0_K1"); }
      try {
        for (size_t indice = 0; indice < quantidade_marcas_sonda_GPU(); ++indice) {
          if (indice == size_t(MarcoSondaGPUE3::INICIO_FAIXA_GPU) ||
              indice == size_t(MarcoSondaGPUE3::FIM_FAIXA_GPU)) continue;
          const auto retorno = hipEventQuery(eventos_sonda_GPU[indice]);
          if (retorno != hipSuccess) {
            prova_falhou = true;
            estado = EstadoOperacaoE3::INDETERMINADO;
            throw std::runtime_error("consulta GPU recusada na sonda E3 " +
                montar_diagnostico("hipEventQuery", indice, indice, indice, "consulta_marco", retorno));
          }
        }
        if (!registro_valido)
          throw std::runtime_error("decomposição GPU E3 sem par G0/G1 válido");
        for (size_t indice = 0; indice < quantidade_marcas_sonda_GPU(); ++indice) {
          const auto retorno = hipEventElapsedTime(&posicoes[indice], eventos_sonda_GPU[0], eventos_sonda_GPU[indice]);
          if (retorno != hipSuccess)
            throw std::runtime_error("consulta de posição GPU recusada na sonda E3 " +
                montar_diagnostico("hipEventElapsedTime", indice, 0, indice, "posicao_desde_O", retorno) +
                " saida_numerica=nao_interpretada");
          quantidade_posicoes_obtidas = indice + 1;
          if (!std::isfinite(posicoes[indice]) || posicoes[indice] < 0.0f)
            throw std::runtime_error("posição GPU inválida na sonda E3 " +
                montar_diagnostico("hipEventElapsedTime", indice, 0, indice, "posicao_desde_O", retorno) +
                " " + descrever_valor(posicoes[indice]));
        }
        for (size_t indice = 0; indice < pares.size() - 1; ++indice) {
          const auto retorno = hipEventElapsedTime(&intervalos[indice],
              eventos_sonda_GPU[pares[indice][0]], eventos_sonda_GPU[pares[indice][1]]);
          if (retorno != hipSuccess)
            throw std::runtime_error("consulta de intervalo GPU recusada na sonda E3 " +
                montar_diagnostico("hipEventElapsedTime", indice, pares[indice][0], pares[indice][1], fases[indice], retorno) +
                " saida_numerica=nao_interpretada");
          if (!std::isfinite(intervalos[indice]) || intervalos[indice] < 0.0f)
            throw std::runtime_error("intervalo GPU inválido na sonda E3 " +
                montar_diagnostico("hipEventElapsedTime", indice, pares[indice][0], pares[indice][1], fases[indice], retorno) +
                " " + descrever_valor(intervalos[indice]));
        }
      } catch (...) { preservar_falha(sonda_GPU_retorno_wait2 ? "dez_marcas" : "nove_marcas"); }
      if (primeira_falha) std::rethrow_exception(primeira_falha);
      if (!registro_valido || !ligado_valido)
        throw std::logic_error("comparação GPU E3 sem os dois pares válidos");
      if (std::fprintf(stderr, "sonda_NPU_GPU_ligada commandID=%llu inicio=K0 fim=K1 intervalo_GPU_ms=%.9g intervalo_GPU_ms_hex=%a Dligado_us=%.9g Dregistro_us=%.9g Dregistro_ms_hex=%a zero_nao_certifica_validade_fisica=sim\n",
          (unsigned long long)par_ligado.identidadeComando, double(intervalo_ligado), double(intervalo_ligado),
          1000.0 * double(intervalo_ligado), 1000.0 * double(intervalos[5]), double(intervalos[5])) < 0)
        throw std::runtime_error("falha ao publicar intervalo ligado GPU E3");
      for (size_t indice = 0; indice < quantidade_marcas_sonda_GPU(); ++indice)
        if (std::fprintf(stderr, "sonda_NPU_GPU commandID=%llu marco=%s desde_O_GPU_ms=%.6f\n",
            (unsigned long long)identidade_sonda_GPU, nomes[indice], double(posicoes[indice])) < 0)
          throw std::runtime_error("falha ao publicar marca da sonda GPU E3");
      for (size_t indice = 0; indice < pares.size(); ++indice)
        if (std::fprintf(stderr, "sonda_NPU_GPU commandID=%llu fase=%s inicio=%s fim=%s intervalo_GPU_ms=%.6f escopo=envelope_GPU_observavel_nao_DMA_isolada_nao_NPU_ativa_nao_duracao_CPU\n",
            (unsigned long long)identidade_sonda_GPU, fases[indice], nomes[pares[indice][0]],
            nomes[pares[indice][1]], double(intervalos[indice])) < 0)
          throw std::runtime_error("falha ao publicar intervalo da sonda GPU E3");
      if (std::fprintf(stderr, "sonda_NPU_GPU resumo=1 modo=primeiro_comando commandID=%llu marcas_esperadas=%zu marcas_efetivas=%zu valido=1 consumo_HIP=comprovado trabalhador=join plano=consumido registros_podem_alterar_submissao=sim zero_GPU_valido=se_API_sucesso marcas_agrupadas_ou_represadas=atribuicao_XRT_inconclusiva correspondencia_CmdBarrier=nao_estabelecida\n",
          (unsigned long long)identidade_sonda_GPU, quantidade_marcas_sonda_GPU(), efetivas) < 0 || std::fflush(stderr))
        throw std::runtime_error("falha ao publicar recibo da sonda GPU E3");
      sonda_GPU_coletada = true;
    } catch (...) {
      if (!falha_diagnostico) falha_diagnostico = std::current_exception();
      std::fprintf(stderr, "sonda_NPU_GPU resumo=1 modo=primeiro_comando commandID=%llu marcas_esperadas=%zu marcas_efetivas=%zu valido=0 intervalos=nao_publicaveis falha=consulta_intervalo_ou_saida\n",
          (unsigned long long)identidade_sonda_GPU, quantidade_marcas_sonda_GPU(), efetivas);
      throw;
    }
  }

  /** Acesso às palavras host fixadas (destino de cópias e leitura após espera).
   * @return PalavrasHostE3& destinos fixados
   * @throws std::logic_error fora do escopo
   * @llmdoc Escritas só pela GPU via copiar_para_host; não ler antes da espera. */
  PalavrasHostE3 &obter_palavras() {
    exigir_escopo();
    return *palavras;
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
      throw std::logic_error("reuso denso E3 sem plano disponível e consumo anterior comprovado");
  }

  /** Comprova o consumidor HIP do C antes de permitir outra operação.
   * @return void
   * @throws std::exception prova XRT/FROM_DEVICE ausente ou falha na espera HIP
   * @llmdoc Uma espera do evento após consumir_Y e união da faixa GPU. Erro da
   *   própria espera marca fatal; leases e BOs seguem no mesmo owner retido.
   *   Variante observador comprova adicionalmente seu evento próprio antes de
   *   soltar leases ou admitir reuso; não cria dependência no stream E3_0. */
  void concluir_consumo_denso() {
    exigir_escopo();
    if (!identidade_comando || comando_sincronizado != identidade_comando ||
        estado_ERT != ERT_CMD_STATE_COMPLETED || !runs_em_voo.empty() ||
        transferencia_pendente || start_pendente || comandos_consumidos + 1 != identidade_comando)
      throw std::logic_error("consumo denso E3 sem COMPLETED/FROM_DEVICE do comando esperado");
    unir_fluxo1();
    esperar_fluxo0();
    comprovar_observador_GPU_normal();
    if (usuario_pendente() || publicado(0) || publicado(1))
      throw std::logic_error("consumo denso E3 ainda possui usuário HIP não comprovado");
    comandos_consumidos = identidade_comando;
    if (sonda_GPU_primeiro_comando && identidade_comando == 1) {
      identidade_sonda_GPU = identidade_comando;
      sonda_GPU_comprovada = true;
      sonda_GPU_origem_pendente = false;
    }
  }

  /** Executa transferência XRT sob latch anterior à chamada.
   * @param banco BO retido pela sessão
   * @param sentido direção XRT
   * @param bytes bytes úteis; zero significa BO inteiro
   * @return void
   * @throws std::exception falha XRT, sem presumir rollback
   * @llmdoc Instruções e A/B/C seguem o mesmo acompanhamento. */
  void sincronizar(xrt::bo &banco, xclBOSyncDirection sentido, size_t bytes = 0) {
    (void)obter_admissao_normal();
    exigir_escopo();
    origem = "sync_XRT";
    if (sentido == XCL_BO_SYNC_BO_FROM_DEVICE && (!identidade_comando ||
        estado_ERT != ERT_CMD_STATE_COMPLETED || !runs_em_voo.empty() || start_pendente))
      throw std::logic_error("FROM_DEVICE denso E3 antes de COMPLETED");
    estado = sentido == XCL_BO_SYNC_BO_FROM_DEVICE ? EstadoOperacaoE3::PUBLICACAO_C : EstadoOperacaoE3::PUBLICACAO_XRT;
    transferencia_pendente = true;
    observacaoHOST::medir_HOST_prefill("E3_sync_BO_HOST", [&] {
      banco.sync(sentido, bytes ? bytes : banco.size(), 0);
    }, bytes ? bytes : banco.size(),
       sentido == XCL_BO_SYNC_BO_FROM_DEVICE ? "XRT_FROM_DEVICE" : "XRT_TO_DEVICE");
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
      throw std::logic_error("start E3 fora da contagem finita ou antes de concluir o comando anterior");
    // @llmdoc Reserva antes do latch/start: registrar o usuário submetido não pode alocar.
    runs_em_voo.reserve(runs_em_voo.size() + 1);
    if (transferencia_pendente) throw std::logic_error("start E3 com transferência pendente");
    for (const auto *run : runs_em_voo) if (run == &comando) throw std::logic_error("run E3 já em voo");
    if (sonda_GPU_primeiro_comando && !sonda_GPU_comprovada) {
      const auto &par = par_ligado_sonda_GPU;
      if (!sonda_GPU_armada || !par.emprestado || !par.tentativa || !par.retornou ||
          !par.aceita || par.retorno != hipSuccess || par.identidadeComando || identidade_comando)
        throw std::logic_error("primeiro comando NPU E3 sem lançamento ligado aceito e único");
    }
    ++identidade_comando;
    if (sonda_GPU_primeiro_comando && !sonda_GPU_comprovada)
      par_ligado_sonda_GPU.identidadeComando = identidade_comando;
    estado_ERT = ERT_CMD_STATE_NEW;
    origem = "start_XRT";
    estado = EstadoOperacaoE3::SUBMETENDO;
    start_pendente = true;
    const auto inicio_start = diagnostico_NPU.ativo()
        ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    observacaoHOST::medir_HOST_prefill("E3_start_HOST", [&] { comando.start(); });
    if (diagnostico_NPU.ativo()) {
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - inicio_start).count();
      diagnostico_NPU.registrar_start_ms(ms);
    }
    runs_em_voo.push_back(&comando);
    start_pendente = false;
    estado = EstadoOperacaoE3::NPU_EM_VOO;
    registrar_marco_sonda_GPU(MarcoSondaGPUE3::COMANDO_SUBMETIDO);
  }

  /** Espera um run submetido, sem confundir timeout HOST com ERT.
   * @param comando run submetido por submeter_NPU
   * @return void
   * @throws std::exception timeout HOST ou erro ERT
   * @llmdoc Só wait2=no_timeout E estado ERT_CMD_STATE_COMPLETED limpam o
   *   usuário NPU; qualquer outro estado é fatal (exigir_run_concluido).
   *   Somente a sonda comando1 comprova primeiro o evento posterior a P3,
   *   sem promover essa prova HIP a conclusão XRT ou consumo dos buffers. */
  void aguardar_NPU(xrt::run &comando) {
    exigir_escopo();
    size_t posicao = 0;
    while (posicao < runs_em_voo.size() && runs_em_voo[posicao] != &comando) ++posicao;
    if (posicao == runs_em_voo.size()) throw std::logic_error("espera E3 sem run submetido");
    comprovar_P3_sonda_GPU_antes_wait2();
    iniciar_observador_GPU_antes_wait2();
    origem = "wait2_XRT";
    if (!esperar_run(comando, sonda_GPU_retorno_wait2 && !sonda_GPU_comprovada && identidade_comando == 1,
        observador_GPU_retorno && !sonda_GPU_comprovada && identidade_comando == 1))
      throw std::runtime_error(observador_GPU_retorno && observador_submetido && !observador_comprovado
          ? "timeout HOST E3 não comprova término; observador não comprovado, dono retido sem dreno"
          : "timeout HOST E3 não comprova término; admissão invalidada, drenável");
    exigir_run_concluido(comando);
    runs_em_voo.erase(runs_em_voo.begin() + static_cast<std::ptrdiff_t>(posicao));
    registrar_marco_sonda_GPU(MarcoSondaGPUE3::COMANDO_CONCLUIDO);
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
   * @return bool start parcial, sync XRT que lançou, erro ERT, erro de espera ou observador não comprovado
   * @llmdoc Falha com observador submetido fora da prova normal é fail-closed:
   *   dreno não inventa sua conclusão, e dono/leases permanecem retidos. */
  bool obter_falha_fatal() const noexcept {
    return transferencia_pendente || start_pendente || prova_falhou ||
        (observador_submetido && !observador_comprovado);
  }
  /** Contadores de esperas host↔GPU e host↔NPU desde a montagem.
   * @return std::pair<uint64_t,uint64_t> (EventSynchronize, wait2)
   * @llmdoc Contagem real das chamadas, não estimativa de custo. */
  std::pair<uint64_t, uint64_t> obter_esperas() const noexcept { return {esperas_GPU, esperas_NPU}; }
  /** Copia todo o diagnóstico da última operação ou montagem.
   * @return ResultadoOperacaoE3 estado, falhas, origem, ordinal e ERT
   * @llmdoc Chamar após o retorno da operação, nunca durante um escopo. */
  ResultadoOperacaoE3 obter_resultado() const {
    return {estado.load(), falha, falha_diagnostico, origem, identidade_comando, estado_ERT,
        admissao_normal ? admissao_normal->obter_comandos_previstos() : 0, comandos_consumidos,
        controle_B_unico.sincronizacoes_B()};
  }
};

/** Vista interna cujo owner detém run, BOs, base e todos os usuários externos.
 * @llmdoc Só opera dentro do escopo capturado da mesma sessão. */
struct ProgramaEmprestado {
  Forma forma;
  xrt::run &comando;
  xrt::bo &A, &B, &C;
  uint8_t *A_GPU, *B_GPU;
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
    const size_t bytes_B = static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9;
    const size_t bytes_C = static_cast<size_t>(forma.linhas) * forma.colunas * 2;
    if (!A_GPU || !B_GPU || !C_GPU || A.size() < bytes_A || B.size() < bytes_B ||
        C.size() < bytes_C || reinterpret_cast<uintptr_t>(C_GPU) % 4)
      throw std::invalid_argument("recursos insuficientes para programa E3");
  }

  /** Publica A/B e submete o run; o preparo GPU já foi comprovado pela espera do lote.
   * @param pular_sync_B quando true (A4.1: B já preparado e sincronizado na montagem), pula sync de B
   * @return void
   * @throws std::exception erro XRT capturado pelo escopo
   * @llmdoc Não espera; aguardar_saida conclui. Em modo A4.1 ativo com B pronto, zero bytes de B
   *   são re-sincronizados por bloco. */
  void submeter(bool pular_sync_B = false) {
    (void)grafo.obter_admissao_normal();
    observacaoHOST::medir_HOST_prefill("E3_publicacao_A", [&] {
      grafo.sincronizar(A, XCL_BO_SYNC_BO_TO_DEVICE, static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9);
    }, static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9, "XRT_TO_DEVICE");
    grafo.registrar_marco_sonda_GPU(MarcoSondaGPUE3::A_PUBLICADO);
    if (!pular_sync_B) {
      const size_t bytes_B = static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9;
      observacaoHOST::medir_HOST_prefill("E3_publicacao_B", [&] {
        grafo.sincronizar(B, XCL_BO_SYNC_BO_TO_DEVICE, bytes_B);
      }, bytes_B, "XRT_TO_DEVICE");
    }
    grafo.registrar_marco_sonda_GPU(MarcoSondaGPUE3::B_PUBLICADO);
    grafo.submeter_NPU(comando);
  }

  /** Espera o run e publica C para o consumidor GPU.
   * @return void
   * @throws std::exception timeout/erro XRT
   * @llmdoc Falha preserva a sessão sem unwind dos recursos. */
  void aguardar_saida() {
    grafo.aguardar_NPU(comando);
    observacaoHOST::medir_HOST_prefill("E3_publicacao_C", [&] {
      grafo.sincronizar(C, XCL_BO_SYNC_BO_FROM_DEVICE, static_cast<size_t>(forma.linhas) * forma.colunas * 2);
    }, static_cast<size_t>(forma.linhas) * forma.colunas * 2, "XRT_FROM_DEVICE");
    grafo.registrar_marco_sonda_GPU(MarcoSondaGPUE3::C_PUBLICADO);
  }
};
} // namespace cadeia_NPU_E3
