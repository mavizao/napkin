/**
 * Sessão persistente da cadeia NPU E3: montagem única e operações por lease.
 * Responsabilidades: carregar artefatos, xclbin, contexto, instruções e BOs de
 * todas as formas declaradas UMA vez; executar operações MoE/densas sob leases
 * e eventos próprios; fechar explicitamente somente após quiescência comprovada;
 * exigir modo Turbo confirmado pelo xrt-smi no Windows antes dos recursos E3.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Admite somente assinaturas exatas ABI6/ABI8; slots extras ABI8 são
 *   aliases de A no mesmo grupo de memória (a versão dos metadados não é exigida).
 *   Não há cache externo, callback run& nem troca de forma com fechamento
 *   no meio da sessão. A capacidade tem destrutor privado. O caminho padrão
 *   continua recusado; só a entrada GDN camada0 recebe capacidade privada com
 *   contagem finita. Cada bloco comprova consumo HIP e encerra o trabalhador antes
 *   do próximo; multibloco ainda exige prova operacional e numérica própria.
 *   A sonda GPU opcional é reservada na montagem do controle e consultada só
 *   no término normal com trabalhador já encerrado, antes de liberar recursos.
 *   O modo do preparo de B da soma densa (ModoPreparoBE3) chega pela configuração,
 *   vindo da opção HOST prefill_preparo_B; NORMAL é o padrão.
 */
#pragma once
#include "metadados_e3.hip.h"
#include "recursos_e3.hip.h"
#include "orquestracao_moe_e3.hip.h"
#include "../dimensoes_modelo.h"
#if defined(_WIN32)
#include "energia_maxima_e3.hip.h"
#endif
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

/** Forma física MoE de uma quantidade de linhas declarada (A4.5: paramétrica via dimensoes_modelo::*).
 * @param linhas linhas físicas, múltiplo de 256 em [256, 32768]
 * @param reducao K = dimensoes_modelo::OCULTO (porta/expansão) ou dimensoes_modelo::MOE_INTERMEDIARIO (redução)
 * @return Forma {linhas, K, ceil(saida/1024)*1024, 64, 16, 128}
 * @throws std::invalid_argument linhas ou projeção inválidas
 * @llmdoc Não escolhe forma por ganho estimado; deriva colunas exclusivamente de dimensoes_modelo::*. */
inline Forma forma_MoE_E3(int linhas, int reducao) {
  if (linhas <= 0 || linhas > 32768 || linhas % 256 ||
      (reducao != dimensoes_modelo::OCULTO && reducao != dimensoes_modelo::MOE_INTERMEDIARIO))
    throw std::invalid_argument("linhas ou projeção MoE E3 fora do contrato");
  const int saida_util = (reducao == dimensoes_modelo::OCULTO)
      ? dimensoes_modelo::MOE_INTERMEDIARIO : dimensoes_modelo::OCULTO;
  const int colunas = ((saida_util + 1023) / 1024) * 1024;
  const Forma forma{linhas, reducao, colunas, 64, 16, 128};
  validar_forma(forma);
  return forma;
}

/** Obtém o nome do contrato da forma física MoE.
 * @param forma forma validada
 * @return std::string arquivo de metadados
 * @llmdoc O arquivo é lido por carregar_artefato_E3 antes dos recursos; os bytes dos binários não são conferidos. */
inline std::string nome_metadados_MoE(const Forma &forma) {
  return "moe_M" + std::to_string(forma.linhas) + "_K" + std::to_string(forma.reducao) +
         "_N" + std::to_string(forma.colunas) + ".e3";
}

/** Confere o conjunto de linhas MoE declarado pela receita.
 * @param linhas formas declaradas, estritamente crescentes
 * @return void
 * @throws std::invalid_argument conjunto fora do contrato
 * @llmdoc Conjunto vazio significa sessão sem MoE. */
inline void validar_linhas_MoE_E3(const std::vector<int> &linhas) {
  for (size_t i = 0; i < linhas.size(); ++i) {
    forma_MoE_E3(linhas[i], dimensoes_modelo::OCULTO);
    if (i && linhas[i] <= linhas[i - 1]) throw std::invalid_argument("linhas MoE E3 não estritamente crescentes");
  }
}

/** Conjunto MoE padrão: potências de dois de 256 até cobrir Mmax.
 * @param Mmax maior M de bloco da sessão,1..32768
 * @return std::vector<int> {256, 512, ..., menor potência >= Mmax}
 * @throws std::invalid_argument Mmax fora do contrato
 * @llmdoc Default declarado: BOs de 1,08 GiB e 16 bases para Mmax=32768
 *   (todas as 128 formas M256 custariam 33,9 GiB); padding de linhas até 2x,
 *   zerado no reunido. Outro conjunto é escolha explícita da receita. */
inline std::vector<int> linhas_MoE_padrao_E3(size_t Mmax) {
  if (!Mmax || Mmax > 32768) throw std::invalid_argument("Mmax MoE E3 fora do contrato");
  std::vector<int> linhas{256};
  while (static_cast<size_t>(linhas.back()) < Mmax) linhas.push_back(linhas.back() * 2);
  return linhas;
}

/** Menor forma MoE declarada que comporta um especialista.
 * @param linhas formas declaradas, crescentes
 * @param quantidade tokens do especialista
 * @return int linhas físicas escolhidas
 * @throws std::invalid_argument nenhuma forma declarada comporta a quantidade
 * @llmdoc Padding de linhas é zerado por reunir_X_CSR; não há fallback GPU. */
inline int linhas_MoE_E3(const std::vector<int> &linhas, size_t quantidade) {
  for (const int candidata : linhas)
    if (quantidade && static_cast<size_t>(candidata) >= quantidade) return candidata;
  throw std::invalid_argument("nenhuma forma MoE E3 declarada comporta " + std::to_string(quantidade) + " linhas");
}

/** Elementos BF16 que o pipeline reserva para o X reunido.
 * @param linhas formas MoE declaradas (vazio: sessão sem MoE)
 * @param Mmax maior M de bloco da sessão
 * @return size_t linhas_MoE_E3(linhas,Mmax)*2560, ou zero sem MoE
 * @throws std::invalid_argument nenhuma forma comporta Mmax
 * @llmdoc O shared512 tem M linhas: a forma escolhida para Mmax é a maior usada. */
inline size_t capacidade_reunido_MoE_E3(const std::vector<int> &linhas, size_t Mmax) {
  if (linhas.empty()) return 0;
  return static_cast<size_t>(linhas_MoE_E3(linhas, Mmax)) * dimensoes_modelo::OCULTO;
}

/** Deslocamento em bytes da palavra de erro E3 dentro das áreas extras.
 * @param linhas formas MoE declaradas
 * @param Mmax maior M de bloco da sessão
 * @return size_t alinhar256(capacidade_reunido_MoE_E3*2); reunido fica no deslocamento 0
 * @throws std::invalid_argument nenhuma forma comporta Mmax
 * @llmdoc A mesma palavra serve MoE e densa (operações seriais na sessão). */
inline size_t deslocamento_erro_extras_E3(const std::vector<int> &linhas, size_t Mmax) {
  return (capacidade_reunido_MoE_E3(linhas, Mmax) * sizeof(uint16_t) + 255) / 256 * 256;
}

/** Bytes de arena extra que E3 exige além do orçamento F2.
 * @param linhas formas MoE declaradas
 * @param Mmax maior M de bloco da sessão
 * @return size_t reunido + palavra de erro, cada um alinhado a256
 * @throws std::invalid_argument nenhuma forma comporta Mmax
 * @llmdoc A palavra de erro E3 é distinta do latch F2 Agrupamento::erro. */
inline size_t bytes_extras_MoE_E3(const std::vector<int> &linhas, size_t Mmax) {
  return deslocamento_erro_extras_E3(linhas, Mmax) + 256;
}

/** Seleciona a menor forma física densa que comporta o bloco e a faixa NPU (A4.5: paramétrica).
 * @param M linhas do bloco, 1..32768
 * @param reducao K da projeção: dimensoes_modelo::OCULTO (entradas) ou dimensoes_modelo::SAIDA_MISTURADOR (saída)
 * @param canais_NPU canais do complemento NPU, > 0
 * @return Forma validada para o modelo compilado (Qwen3.8 ou Qwen4)
 * @throws std::invalid_argument dimensão fora do contrato ou K sem forma medida
 * @llmdoc Deriva todos os K de dimensoes_modelo::*, mantendo exatamente os ladrilhos medidos. */
inline Forma selecionar_forma_densa_E3(int M, int reducao, int canais_NPU) {
  if (M <= 0 || M > 32768 || canais_NPU <= 0)
    throw std::invalid_argument("dimensão da densa E3 fora do contrato");
  Forma forma{};
  if (reducao == dimensoes_modelo::OCULTO)
    forma = {(M + 255) / 256 * 256, reducao, (canais_NPU + 1023) / 1024 * 1024, 64, 16, 128, 0};
  else if (reducao == dimensoes_modelo::SAIDA_MISTURADOR)
    forma = {(M + 1023) / 1024 * 1024, reducao, (canais_NPU + 511) / 512 * 512, 256, 32, 64, 1};
  else
    throw std::invalid_argument("K da densa E3 sem forma medida: " + std::to_string(reducao));
  validar_forma(forma);
  return forma;
}

/** Obtém o nome do contrato .e3 de uma forma densa.
 * @param forma forma validada
 * @return std::string "densa_M<linhas>_K<reducao>_N<colunas>.e3"
 * @throws std::invalid_argument forma inválida
 * @llmdoc O gerador deve gravar a forma densa com este nome. O ladrilho e o
 *   passos_L2 da forma pedida são função de K (selecionar_forma_densa_E3), mas não
 *   são comparados com os do .e3: vale a forma declarada no artefato. */
inline std::string nome_metadados_densa_E3(const Forma &forma) {
  validar_forma(forma);
  return "densa_M" + std::to_string(forma.linhas) + "_K" + std::to_string(forma.reducao) +
         "_N" + std::to_string(forma.colunas) + ".e3";
}

/** Projeção densa do prefill cedível ao E3.
 * @llmdoc N e K fixos do modelo; a divisão GPU/NPU (canais_GPU) vem da receita. */
struct ProjecaoDensaE3 {
  const char *nome;
  int N;
  int K;
};

/** As três projeções densas do prefill, na ordem usada pela receita.
 * @llmdoc entrada GDN N16480/K2560, entrada QSA N13952/K2560, saída N2560/K6144. */
inline constexpr std::array<ProjecaoDensaE3, 3> PROJECOES_DENSAS_E3{{
    {"entrada_GDN", dimensoes_modelo::GDN_LINHAS_ENTRADA, dimensoes_modelo::OCULTO},
    {"entrada_QSA", dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, dimensoes_modelo::OCULTO},
    {"saida", dimensoes_modelo::OCULTO, dimensoes_modelo::SAIDA_MISTURADOR}}};

/** Formas densas das três projeções para um M de bloco e divisões da receita.
 * @param M linhas do bloco (candidatos de prova: 256 e 2048)
 * @param canais_GPU canais GPU por projeção, 0 < canais_GPU < N
 * @return std::array<Forma,3> formas para declarar na sessão e gerar na F11
 * @throws std::invalid_argument divisão ou M fora do contrato
 * @llmdoc Paramétrico; não gera artefato nem escolhe divisão. */
inline std::array<Forma, 3> formas_densas_E3(int M, const std::array<int, 3> &canais_GPU) {
  std::array<Forma, 3> formas{};
  for (size_t i = 0; i < formas.size(); ++i) {
    const auto &p = PROJECOES_DENSAS_E3[i];
    if (canais_GPU[i] <= 0 || canais_GPU[i] >= p.N)
      throw std::invalid_argument(std::string("divisão densa E3 inválida em ") + p.nome);
    formas[i] = selecionar_forma_densa_E3(M, p.K, p.N - canais_GPU[i]);
  }
  return formas;
}

/** Bytes de BO (A, B, C arredondados a64KiB) de uma instância.
 * @param forma forma validada
 * @return size_t bytes reservados pelos três BOs
 * @llmdoc Mesmo arredondamento de BufferCompartilhado::montar. */
inline size_t bytes_BO_instancia_E3(const Forma &forma) {
  const auto arredondar = [](size_t bytes) { return (bytes + 65535) / 65536 * 65536; };
  return arredondar(static_cast<size_t>(forma.linhas) * forma.reducao / 8 * 9) +
         arredondar(static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9) +
         arredondar(static_cast<size_t>(forma.linhas) * forma.colunas * 2);
}

/** Bytes de um único BO B adicional (arredondado a 64 KiB) para banco multi-camada na mesma forma (Onda 4C).
 * @param forma forma validada
 * @return size_t bytes reservados pelo BO B adicional
 */
inline size_t bytes_BO_peso_B_E3(const Forma &forma) {
  const auto arredondar = [](size_t bytes) { return (bytes + 65535) / 65536 * 65536; };
  return arredondar(static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9);
}

/** Configuração estática da sessão vinda da receita.
 * @llmdoc Tudo é montado uma vez: cada linha MoE monta 2 bases (porta/expansão
 *   e redução) e 3 instâncias; cada forma densa monta 1 base, 1 instância padrão (A, B0, C)
 *   e 1 BO B + run adicional por (camada, operador) extra em pesosBMontagemLista (Onda 4C). */
struct ConfiguracaoSessaoE3 {
  std::filesystem::path diretorio;
  std::vector<int> linhas_MoE;
  std::vector<Forma> formas_densas;
  size_t orcamento_bytes_BO = 0;
  bool sondaGPUPrimeiroComando = false;  ///< diagnóstico GPU exclusivo, sem perfis HOST
  ModoPreparoBE3 modoPreparoB = ModoPreparoBE3::NORMAL;  ///< opção HOST prefill_preparo_B; NORMAL é a rota anterior
  bool pesosBUnico = true;                               ///< A4.1: preparo e sync únicos dos pesos B imutáveis
  PesosBImutaveisE3 pesosBMontagem{};                    ///< A4.1: banco único legado da camada 0 (opcional)
  std::vector<PesosBImutaveisE3> pesosBMontagemLista;    ///< Onda 4C: lista multi-camada/operador de pesos B imutáveis
  bool esperaLoteAssincrona = true;                      ///< A4.4: sincronização não-bloqueante por evento HIP
  bool diagnostico = false;                              ///< A4.4: telemetria diagnóstica fora do caminho quente
};

/** Bytes de BO de toda a sessão declarada (incluindo BOs B adicionais do banco multi-camada).
 * @param configuracao configuração da receita
 * @return size_t soma dos BOs de todas as instâncias e slots B adicionais
 * @throws std::invalid_argument forma inválida
 * @llmdoc Conferido contra orcamento_bytes_BO antes de qualquer recurso. */
inline size_t bytes_BO_sessao_E3(const ConfiguracaoSessaoE3 &configuracao) {
  validar_linhas_MoE_E3(configuracao.linhas_MoE);
  size_t total = 0;
  for (const int linhas : configuracao.linhas_MoE)
    total += 2 * bytes_BO_instancia_E3(forma_MoE_E3(linhas, dimensoes_modelo::OCULTO)) +
             bytes_BO_instancia_E3(forma_MoE_E3(linhas, dimensoes_modelo::MOE_INTERMEDIARIO));
  for (const auto &forma : configuracao.formas_densas) { validar_forma(forma); total += bytes_BO_instancia_E3(forma); }
  if (configuracao.pesosBUnico && !configuracao.pesosBMontagemLista.empty()) {
    std::vector<size_t> usados_por_forma(configuracao.formas_densas.size(), 0);
    for (const auto &pb : configuracao.pesosBMontagemLista) {
      if (!pb.peso) continue;
      size_t escolhida = configuracao.formas_densas.size();
      for (size_t i = 0; i < configuracao.formas_densas.size(); ++i) {
        const auto &f = configuracao.formas_densas[i];
        if (f.reducao != pb.k || f.linhas < LINHAS_BLOCO_E3 || f.colunas < pb.canais_NPU) continue;
        if (escolhida == configuracao.formas_densas.size() ||
            f.linhas < configuracao.formas_densas[escolhida].linhas ||
            (f.linhas == configuracao.formas_densas[escolhida].linhas &&
             f.colunas < configuracao.formas_densas[escolhida].colunas)) {
          escolhida = i;
        }
      }
      if (escolhida < configuracao.formas_densas.size()) {
        if (usados_por_forma[escolhida] > 0) total += bytes_BO_peso_B_E3(configuracao.formas_densas[escolhida]);
        ++usados_por_forma[escolhida];
      }
    }
  }
  return total;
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
        throw std::invalid_argument("região escrita E3 sobreposta a outra região da operação");
    }
}

/** Gera os leases exatos de uma CSR MoE a partir das alocações com dono.
 * @param alocacoes donos fortes da arena prefill e dos bancos de pesos
 * @param CSR deslocamentos U32[514]
 * @param pesos bancos F3 de 513 matrizes
 * @param areas X/tokens/coef/reunido/H/Ys/erros e latch opcional
 * @return std::vector<LeaseRegiaoE3> 14 leases (15 com latch_produtor)
 * @throws std::invalid_argument dimensão, faixa, dono ou alias inválido
 * @llmdoc Não aloca nem toca o dispositivo. capacidade_reunido é conferida
 *   contra a forma escolhida no planejamento da operação. */
inline std::vector<LeaseRegiaoE3> montar_leases_MoE_E3(const std::vector<DonoAlocacaoE3> &alocacoes,
    const uint32_t *CSR, const f3moe::BancoExperts &pesos, const TrabalhoMoE &areas) {
  if (!areas.M || areas.M > 32768 || !areas.capacidade_reunido)
    throw std::invalid_argument("M ou capacidade do reunido E3 fora do contrato");
  const size_t M = areas.M;
  std::vector<RegiaoUsoE3> regioes{
      {CSR, (dimensoes_modelo::MOE_LINHAS_ROTEADOR + 1) * sizeof(uint32_t), false},
      {areas.erros, sizeof(unsigned), true},
      {areas.X, M * dimensoes_modelo::OCULTO * sizeof(uint16_t), false},
      {areas.tokens, M * dimensoes_modelo::MOE_PARCELAS * sizeof(uint32_t), false},
      {areas.coeficientes, M * dimensoes_modelo::MOE_PARCELAS * sizeof(float), false},
      {areas.reunido, areas.capacidade_reunido * sizeof(uint16_t), true},
      {areas.H, M * dimensoes_modelo::MOE_PARCELAS * dimensoes_modelo::MOE_INTERMEDIARIO * sizeof(_Float16), true},
      {areas.Ys, M * dimensoes_modelo::MOE_PARCELAS * dimensoes_modelo::OCULTO * sizeof(float), true},
      {pesos.gate_w, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_PESO, false},
      {pesos.up_w, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_PESO, false},
      {pesos.down_w, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_PESO, false},
      {pesos.gate_s, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_ESCALA, false},
      {pesos.up_s, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_ESCALA, false},
      {pesos.down_s, size_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) * f3moe::BYTES_ESCALA, false}};
  if (areas.latch_produtor) regioes.push_back({areas.latch_produtor, sizeof(uint32_t), false});
  std::vector<LeaseRegiaoE3> leases;
  leases.reserve(regioes.size());
  for (const auto &regiao : regioes) leases.push_back(arrendar_regiao_E3(alocacoes, regiao.ponteiro, regiao.bytes));
  recusar_alias_escrita_E3(regioes);
  return leases;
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
    throw std::invalid_argument("kernel ou quantidade de argumentos E3 incompatível");
  const auto argumentos = kernel.get_args();
  if (argumentos.size() != quantidade) throw std::invalid_argument("metadados E3 com argumentos incompletos");
  for (size_t indice = 0; indice < quantidade; ++indice) {
    const auto &recebido = argumentos[indice];
    const auto &esperado = ARGUMENTOS_ASSINATURA_E3[indice];
    if (recebido.get_index() != indice || recebido.get_name() != esperado.nome ||
        recebido.get_host_type() != esperado.tipo || recebido.get_size() != esperado.bytes ||
        recebido.get_offset() != esperado.deslocamento)
      throw std::invalid_argument("assinatura E3 divergente no argumento " + std::to_string(indice));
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
        throw std::invalid_argument("tamanho de instruções E3 inválido");
      binario = std::make_unique<xrt::xclbin>(std::string_view(
          reinterpret_cast<const char *>(artefato.binario.data()), artefato.binario.size()));
      const auto kernels = binario->get_kernels();
      if (kernels.size() != 1) throw std::invalid_argument("xclbin E3 exige kernel único");
      quantidade_argumentos = validar_assinatura_programa_E3(kernels[0]);
      dispositivo.register_xclbin(*binario);
      contexto = std::make_unique<xrt::hw_context>(dispositivo, binario->get_uuid());
      kernel = std::make_unique<xrt::kernel>(*contexto, kernels[0].get_name());
      if (quantidade_argumentos == 8) {
        const int grupo_A = kernel->group_id(3);
        if (grupo_A < 0 || kernel->group_id(6) != grupo_A || kernel->group_id(7) != grupo_A)
          throw std::invalid_argument("slots extras ABI8 E3 sem grupo compatível com alias de A");
      }
      instrucoes = std::make_unique<xrt::bo>(dispositivo, artefato.instrucoes.size(),
          XCL_BO_FLAGS_CACHEABLE, kernel->group_id(1));
      std::memcpy(instrucoes->map<void *>(), artefato.instrucoes.data(), artefato.instrucoes.size());
      grafo.sincronizar(*instrucoes, XCL_BO_SYNC_BO_TO_DEVICE);
    }

    /** Libera a base depois de eliminar todos os runs e BOs dependentes.
     * @return void
     * @llmdoc Chamado exclusivamente pelo fechamento ordenado do owner. */
    void fechar() {
      instrucoes.reset(); kernel.reset(); contexto.reset(); binario.reset();
    }
  };

  /** Instância privada: sua base é um índice estável dentro do trio/owner.
   * @llmdoc Não tem callback de retenção nem destrutor de desregistro. */
  struct InstanciaProgramaE3 {
    BufferCompartilhado A, B, C;
    std::unique_ptr<xrt::run> comando;

    /** Monta recursos da instância já armazenada no owner.
     * @param dispositivo pai estável
     * @param base base conservada no mesmo owner
     * @param grafo controle que conserva a capacidade privada NORMAL
     * @return void
     * @throws std::exception falha HIP/XRT
     * @llmdoc Aquisição parcial mantém A/B/C e registro parcial no grafo. Os BOs
     *   saem da forma declarada nos metadados do artefato. ABI8 vincula bo3/bo4 ao
     *   MESMO BO A já possuído, com group_id igual verificado antes dos BOs. Não
     *   cria BO/registro/transferência nem amplia o orçamento. A fica
     *   vivo até reset de todos os runs; fechar_buffers conserva unregister. */
    void montar(xrt::device &dispositivo, ProgramaCarregado &base, ControleSessaoE3 &grafo) {
      const auto *admissao = grafo.obter_admissao_normal();
      const auto &f = base.artefato.forma;
      A.montar(dispositivo, base.kernel->group_id(3), static_cast<size_t>(f.linhas) * f.reducao / 8 * 9, admissao);
      B.montar(dispositivo, base.kernel->group_id(4), static_cast<size_t>(f.colunas) * f.reducao / 8 * 9, admissao);
      C.montar(dispositivo, base.kernel->group_id(5), static_cast<size_t>(f.linhas) * f.colunas * 2, admissao);
      comando = std::make_unique<xrt::run>(*base.kernel);
      comando->set_arg(0, uint64_t{3}); comando->set_arg(1, *base.instrucoes);
      comando->set_arg(2, static_cast<uint32_t>(base.artefato.instrucoes.size() / 4));
      comando->set_arg(3, *A.buffer); comando->set_arg(4, *B.buffer); comando->set_arg(5, *C.buffer);
      if (base.quantidade_argumentos == 8) {
        comando->set_arg(6, *A.buffer); comando->set_arg(7, *A.buffer);
      }
    }

    /** Cria vista apenas para o corpo síncrono sob escopo capturado.
     * @param base base estática desta instância
     * @param grafo owner de todos os usuários
     * @return ProgramaEmprestado vista interna, nunca lease independente
     * @llmdoc O owner não expõe este método a chamadores do pipeline. */
    ProgramaEmprestado emprestar(ProgramaCarregado &base, ControleSessaoE3 &grafo) {
      grafo.exigir_escopo();
      return {base.artefato.forma, *comando, *A.buffer, *B.buffer, *C.buffer,
          static_cast<uint8_t *>(A.GPU), static_cast<uint8_t *>(B.GPU),
          static_cast<uint16_t *>(C.GPU), grafo};
    }

    /** Remove os BOs apenas após a destruição de todos os runs do trio.
     * @return void
     * @throws std::exception unregister falhou; pai e registro permanecem
     * @llmdoc O owner interrompe fechamento na primeira falha. */
    void fechar_buffers() { C.fechar(); B.fechar(); A.fechar(); }
  };

  /** Trio privado de uma forma MoE: gate/up compartilham base, A/B/C/run distintos.
   * @llmdoc Montado uma vez na sessão; fechado só no fechamento da sessão. */
  struct TrioMoE_E3 {
    std::unique_ptr<ProgramaCarregado> porta_expansao, base_reducao;
    InstanciaProgramaE3 porta, expansao, reducao;

    /** Fecha dependentes antes dos pais, sem qualquer API de dreno implícito.
     * @return void
     * @throws std::exception erro de desregistro HIP
     * @llmdoc Falha conserva o trio parcial no owner; não executa sua destruição. */
    void fechar() {
      porta.comando.reset(); expansao.comando.reset(); reducao.comando.reset();
      reducao.fechar_buffers(); expansao.fechar_buffers(); porta.fechar_buffers();
      if (base_reducao) { base_reducao->fechar(); base_reducao.reset(); }
      if (porta_expansao) { porta_expansao->fechar(); porta_expansao.reset(); }
    }
  };

  /** Slot de peso B residente adicional (camada, operador) compartilhando A e C da mesma forma (Onda 4C). */
  struct SlotPesoBE3 {
    uint32_t camada = 0;
    uint32_t operador = 0;
    BufferCompartilhado B;
    std::unique_ptr<xrt::run> comando;
  };

  /** Programa denso de uma forma declarada: base, instância padrão (A, B0, C) e slots B multi-camada (Onda 4C).
   * @llmdoc Montado uma vez; fechado só no fechamento da sessão. */
  struct ProgramaDensoE3 {
    std::unique_ptr<ProgramaCarregado> base;
    InstanciaProgramaE3 instancia;
    bool slot_padrao_ocupado = false;
    uint32_t camada_padrao = 0;
    uint32_t operador_padrao = 0;
    std::vector<std::unique_ptr<SlotPesoBE3>> slots_B;

    /** Reserva ou localiza um slot de B imutável para (camada, operador), montando BO B + run se necessário.
     * @param dispositivo pai estável
     * @param grafo controle de admissão e escopo
     * @param camada índice da camada
     * @param operador 0 = entrada, 1 = saída
     * @return std::pair<BufferCompartilhado*, xrt::run*> ponteiros do BO B e do run vinculados
     */
    std::pair<BufferCompartilhado *, xrt::run *> reservar_slot_B(xrt::device &dispositivo, ControleSessaoE3 &grafo,
                                                                 uint32_t camada, uint32_t operador) {
      if (!slot_padrao_ocupado) {
        slot_padrao_ocupado = true;
        camada_padrao = camada;
        operador_padrao = operador;
        return {&instancia.B, instancia.comando.get()};
      }
      if (camada_padrao == camada && operador_padrao == operador) {
        return {&instancia.B, instancia.comando.get()};
      }
      for (auto &slot : slots_B) {
        if (slot->camada == camada && slot->operador == operador) return {&slot->B, slot->comando.get()};
      }
      const auto *admissao = grafo.obter_admissao_normal();
      const auto &f = base->artefato.forma;
      slots_B.push_back(std::make_unique<SlotPesoBE3>());
      auto &novo = *slots_B.back();
      novo.camada = camada;
      novo.operador = operador;
      novo.B.montar(dispositivo, base->kernel->group_id(4), static_cast<size_t>(f.colunas) * f.reducao / 8 * 9,
                    admissao);
      novo.comando = std::make_unique<xrt::run>(*base->kernel);
      novo.comando->set_arg(0, uint64_t{3});
      novo.comando->set_arg(1, *base->instrucoes);
      novo.comando->set_arg(2, static_cast<uint32_t>(base->artefato.instrucoes.size() / 4));
      novo.comando->set_arg(3, *instancia.A.buffer);
      novo.comando->set_arg(4, *novo.B.buffer);
      novo.comando->set_arg(5, *instancia.C.buffer);
      if (base->quantidade_argumentos == 8) {
        novo.comando->set_arg(6, *instancia.A.buffer);
        novo.comando->set_arg(7, *instancia.A.buffer);
      }
      return {&novo.B, novo.comando.get()};
    }

    /** Empresta vista de execução usando o slot B pré-vinculado a (camada, operador) ou a instância padrão.
     * @param grafo controle de escopo
     * @param camada índice da camada
     * @param operador 0 = entrada, 1 = saída
     * @param pesos_B_unico quando true, fixa (camada, operador) no slot padrão ao emprestá-lo pela primeira vez,
     *   impedindo que uma segunda chave compartilhe silenciosamente o mesmo BO B
     * @return ProgramaEmprestado vista vinculada ao BO B correto
     * @throws ErroIntegracao quando pesos_B_unico=true e não há slot B livre ou correspondente para (camada, operador)
     */
    ProgramaEmprestado emprestar_para(ControleSessaoE3 &grafo, uint32_t camada, uint32_t operador,
                                      bool pesos_B_unico = true) {
      grafo.exigir_escopo();
      if (!pesos_B_unico) {
        return instancia.emprestar(*base, grafo);
      }
      if (slot_padrao_ocupado && camada_padrao == camada && operador_padrao == operador) {
        return instancia.emprestar(*base, grafo);
      }
      for (auto &slot : slots_B) {
        if (slot->camada == camada && slot->operador == operador) {
          return {base->artefato.forma, *slot->comando, *instancia.A.buffer, *slot->B.buffer, *instancia.C.buffer,
                  static_cast<uint8_t *>(instancia.A.GPU), static_cast<uint8_t *>(slot->B.GPU),
                  static_cast<uint16_t *>(instancia.C.GPU), grafo};
        }
      }
      if (!slot_padrao_ocupado) {
        slot_padrao_ocupado = true;
        camada_padrao = camada;
        operador_padrao = operador;
        return instancia.emprestar(*base, grafo);
      }
      throw ErroIntegracao("slot de peso B E3 ausente para camada=" + std::to_string(camada) +
                           " operador=" + std::to_string(operador));
    }

    /** Fecha todos os runs dependentes, depois BOs B adicionais, BOs da instância padrão e base, nesta ordem.
     * @return void
     * @throws std::exception erro de desregistro HIP
     * @llmdoc Falha conserva o restante na sessão. */
    void fechar() {
      for (auto &slot : slots_B) slot->comando.reset();
      instancia.comando.reset();
      for (auto it = slots_B.rbegin(); it != slots_B.rend(); ++it) (*it)->B.fechar();
      slots_B.clear();
      instancia.fechar_buffers();
      if (base) { base->fechar(); base.reset(); }
    }
  };

  ConfiguracaoSessaoE3 configuracao;
  int dispositivo_HIP = -1;
  std::thread trabalhador;
  std::mutex mutex_trabalhador;
  std::condition_variable sinal_trabalhador;
  std::function<EstadoOperacaoE3()> tarefa;
  bool tarefa_pronta = false;
  bool tarefa_ocupada = false;
  bool tarefa_concluida = false;
  bool parar_trabalhador = false;
  uint64_t criacoes_trabalhador = 0;  ///< A4.2: contador de threads criadas (1 na sessão persistente)
  EstadoOperacaoE3 resultado_tarefa = EstadoOperacaoE3::VAZIO;
  std::unique_ptr<xrt::device> dispositivo;
  std::vector<std::unique_ptr<TrioMoE_E3>> trios;
  std::vector<std::unique_ptr<ProgramaDensoE3>> densos;

  /** Cria somente controle host, validando configuração e orçamento sem dispositivo.
   * @param config configuração da receita
   * @param permissao capacidade privada qualificada com os donos reais
   * @return SessaoE3 sessão vazia
   * @throws std::exception forma, orçamento ou modo de preparo de B inválidos,
   *   ou variável antiga MEGAKERNEL_E3_PREPARO_B_ANTECIPADO definida
   * @llmdoc Nenhum objeto HIP/XRT nem lease adquirido neste construtor. */
  explicit SessaoE3(ConfiguracaoSessaoE3 config, std::shared_ptr<const AdmissaoNormalEntradaE3> permissao)
      : ControleSessaoE3(std::move(permissao), config.sondaGPUPrimeiroComando, config.modoPreparoB,
                         config.pesosBUnico, config.esperaLoteAssincrona, config.diagnostico),
        configuracao(std::move(config)) {
    if (configuracao.linhas_MoE.empty() && configuracao.formas_densas.empty())
      throw std::invalid_argument("sessão E3 sem formas declaradas");
    if (bytes_BO_sessao_E3(configuracao) > configuracao.orcamento_bytes_BO)
      throw std::invalid_argument("BOs das formas E3 declaradas excedem o orçamento da sessão");
  }

  /** Destrói apenas depois de fechar e comprovar sessão vazia.
   * @return void
   * @llmdoc Privado: timeout/exceção de operação não destrói a sessão. */
  ~SessaoE3() = default;

  /** Índice da menor forma densa declarada que comporta a operação.
   * @param M linhas do bloco
   * @param reducao K da projeção
   * @param canais_NPU canais do complemento NPU
   * @return size_t índice em densos
   * @throws std::invalid_argument nenhuma forma comporta
   * @llmdoc Desempate pela menor quantidade de colunas. */
  size_t selecionar_densa(int M, int reducao, int canais_NPU) const {
    size_t escolhida = densos.size();
    for (size_t i = 0; i < configuracao.formas_densas.size(); ++i) {
      const auto &f = configuracao.formas_densas[i];
      if (f.reducao != reducao || f.linhas < M || f.colunas < canais_NPU) continue;
      if (escolhida == densos.size()) { escolhida = i; continue; }
      const auto &atual = configuracao.formas_densas[escolhida];
      if (f.linhas < atual.linhas || (f.linhas == atual.linhas && f.colunas < atual.colunas)) escolhida = i;
    }
    if (escolhida == densos.size() || M <= 0 || canais_NPU <= 0)
      throw std::invalid_argument("nenhuma forma densa E3 declarada comporta M=" + std::to_string(M) +
                                  " K=" + std::to_string(reducao) + " canais=" + std::to_string(canais_NPU));
    return escolhida;
  }

  /** Corpo da operação MoE dentro do escopo capturado.
   * @param CSR deslocamentos U32[514]
   * @param pesos bancos F3
   * @param areas memórias da operação
   * @return void
   * @throws std::exception contrato, HIP/XRT ou dados inválidos
   * @llmdoc Primeira espera cobre: produtor do pipeline (por evento), cópia da
   *   CSR e do latch, zeragem do erro E3 e publicações anteriores da sessão.
   *   Planejamento completo antes de qualquer lançamento de especialista. */
  void executar_CSR_corpo(const uint32_t *CSR, const f3moe::BancoExperts &pesos, const TrabalhoMoE &areas) {
    recusar_execucao_por_lifetime_E3();
    fixar_dispositivo_HIP();
    if (trios.empty()) throw std::logic_error("sessão E3 sem formas MoE declaradas");
    if (!CSR || !areas.erros || !areas.M || areas.M > 32768)
      throw std::invalid_argument("CSR/estado MoE ausente ou dimensão inválida");
    exigir_lease(CSR, (dimensoes_modelo::MOE_LINHAS_ROTEADOR + 1) * sizeof(uint32_t));
    exigir_lease(areas.erros, sizeof(unsigned));
    if (areas.latch_produtor) exigir_lease(areas.latch_produtor, sizeof(uint32_t));
    aguardar_entrada(false);
    auto &palavras = obter_palavras();
    copiar_para_host(palavras.deslocamentos, CSR, sizeof(palavras.deslocamentos));
    if (areas.latch_produtor) copiar_para_host(&palavras.latch_produtor, areas.latch_produtor, sizeof(uint32_t));
    iniciar_GPU(0);
    verificar_orquestracao_HIP(hipMemsetAsync(areas.erros, 0, sizeof(unsigned), obter_fluxo(0)));
    if (esperar_lote(areas.erros)) throw std::logic_error("palavra de erro E3 não zerada");
    if (areas.latch_produtor && palavras.latch_produtor)
      throw std::runtime_error("produtor da CSR sinalizou erro " + std::to_string(palavras.latch_produtor));
    const auto &d = palavras.deslocamentos;
    if (d[0] != 0 || d[dimensoes_modelo::MOE_LINHAS_ROTEADOR] != areas.M * dimensoes_modelo::MOE_PARCELAS ||
        d[dimensoes_modelo::MOE_LINHAS_ROTEADOR] - d[dimensoes_modelo::MOE_INDICE_COMPARTILHADO] != areas.M)
      throw std::invalid_argument("CSR MoE não corresponde a11M/shared512");
    std::vector<EspecialistaE3> especialistas;
    for (unsigned e = 0; e < dimensoes_modelo::MOE_LINHAS_ROTEADOR; ++e) {
      if (d[e] > d[e + 1] || d[e + 1] - d[e] > areas.M)
        throw std::invalid_argument("CSR MoE não monotônica ou expert maior que M");
      const size_t quantidade = d[e + 1] - d[e];
      if (!quantidade) continue;
      const int linhas = linhas_MoE_E3(configuracao.linhas_MoE, quantidade);
      size_t indice = 0;
      while (configuracao.linhas_MoE[indice] != linhas) ++indice;
      auto &trio = *trios[indice];
      especialistas.push_back({e, d[e], quantidade,
          trio.porta.emprestar(*trio.porta_expansao, *this),
          trio.expansao.emprestar(*trio.porta_expansao, *this),
          trio.reducao.emprestar(*trio.base_reducao, *this)});
      validar_especialista_MoE_E3(especialistas.back(), pesos, areas);
    }
    executar_lotes_MoE_E3(especialistas, pesos, areas);
    gravar_fluxos();
  }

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

  /** Entrega uma operação ao trabalhador depois de gravar a entrada no despachante.
   * @param fluxo_pipeline stream produtor do pipeline
   * @param operacao chamada noexcept completa
   * @return EstadoOperacaoE3 SUBMETENDO se aceita; senão o estado com a falha
   * @throws std::logic_error trabalhador ausente ou ocupado
   * @llmdoc Uma operação por vez; a próxima só depois de aguardar_operacao. */
  EstadoOperacaoE3 entregar_trabalhador(hipStream_t fluxo_pipeline, std::function<EstadoOperacaoE3()> operacao) {
    std::lock_guard<std::mutex> trava(mutex_trabalhador);
    if (!trabalhador.joinable() || tarefa_pronta || tarefa_ocupada)
      throw std::logic_error("trabalhador E3 ausente ou com operação não aguardada");
    if (!gravar_entrada(fluxo_pipeline)) return obter_estado();
    tarefa = std::move(operacao);
    tarefa_pronta = tarefa_ocupada = true;
    tarefa_concluida = false;
    sinal_trabalhador.notify_all();
    return EstadoOperacaoE3::SUBMETENDO;
  }

public:
  /** Cria capacidade manual.
   * @param config configuração da receita
   * @param permissao capacidade privada do coordenador qualificado, nula por padrão
   * @return SessaoE3* capacidade exclusiva para montar/operar/fechar/destruir_vazia
   * @throws std::logic_error ausência de admissão
   * @throws std::invalid_argument configuração sem exatamente as duas formas densas da entrada GDN
   * @llmdoc A forma pedida não é comparada com ladrilho nem geometria fixos: a forma que dimensiona os BOs e o
   *   preparo é a declarada em cada artefato, que passa por validar_forma e pela fatia de K na leitura
   *   (carregar_artefato_E3) e pela geometria do modelo (validar_xclbin_geometria_entrada_E3) na operação densa. */
  static SessaoE3 *criar(ConfiguracaoSessaoE3 config,
      std::shared_ptr<const AdmissaoNormalEntradaE3> permissao = {}) {
    exigir_admissao_normal_E3(permissao.get());
    if (!config.linhas_MoE.empty() || config.formas_densas.empty())
      throw std::invalid_argument("sessão E3 densa exige ao menos uma forma densa declarada e nenhum MoE");
    return new SessaoE3(std::move(config), std::move(permissao));
  }

  /** Monta UMA vez device, artefatos, xclbins, contextos, instruções e BOs.
   * @return EstadoOperacaoE3 QUIESCENTE se montada; falha conserva o parcial
   * @throws Nenhuma exceção propagada; executar_escopo registra a falha da montagem
   * @llmdoc Artefatos são lidos antes do dispositivo, e os BOs das formas que eles
   *   declaram têm de caber em orcamento_bytes_BO (estouro é erro). No Windows,
   *   configura e confirma Turbo pelo BDF do owner antes de montar_controle,
   *   contextos, BOs ou runs; erro do requisito impede a montagem sem fallback.
   *   Não restaura o modo ao fechar. Aquisições parciais ficam na sessão;
   *   só fechar as libera. */
  EstadoOperacaoE3 montar() noexcept {
    return executar_escopo(true, {}, [&] {
      (void)obter_admissao_normal();
      std::vector<std::pair<ArtefatoE3, ArtefatoE3>> artefatos_MoE;
      for (const int linhas : configuracao.linhas_MoE) {
        const auto porta = forma_MoE_E3(linhas, dimensoes_modelo::OCULTO),
                   reducao = forma_MoE_E3(linhas, dimensoes_modelo::MOE_INTERMEDIARIO);
        artefatos_MoE.emplace_back(
            carregar_artefato_E3(configuracao.diretorio / nome_metadados_MoE(porta)),
            carregar_artefato_E3(configuracao.diretorio / nome_metadados_MoE(reducao)));
      }
      std::vector<ArtefatoE3> artefatos_densos;
      for (const auto &forma : configuracao.formas_densas)
        artefatos_densos.push_back(carregar_artefato_E3(configuracao.diretorio / nome_metadados_densa_E3(forma)));
      // Os BOs saem da forma declarada em cada artefato (+ BOs B extras multi-camada); a soma tem de caber no orçamento.
      size_t bytes_artefatos = 0;
      for (const auto &[porta, reducao] : artefatos_MoE)
        bytes_artefatos += 2 * bytes_BO_instancia_E3(porta.forma) + bytes_BO_instancia_E3(reducao.forma);
      for (const auto &artefato : artefatos_densos) bytes_artefatos += bytes_BO_instancia_E3(artefato.forma);
      if (configuracao.pesosBUnico && !configuracao.pesosBMontagemLista.empty()) {
        std::vector<size_t> usados_por_forma(artefatos_densos.size(), 0);
        for (const auto &pb : configuracao.pesosBMontagemLista) {
          if (!pb.peso) continue;
          size_t escolhida = artefatos_densos.size();
          for (size_t i = 0; i < artefatos_densos.size(); ++i) {
            const auto &f = artefatos_densos[i].forma;
            if (f.reducao != pb.k || f.linhas < LINHAS_BLOCO_E3 || f.colunas < pb.canais_NPU) continue;
            if (escolhida == artefatos_densos.size() ||
                f.linhas < artefatos_densos[escolhida].forma.linhas ||
                (f.linhas == artefatos_densos[escolhida].forma.linhas &&
                 f.colunas < artefatos_densos[escolhida].forma.colunas)) {
              escolhida = i;
            }
          }
          if (escolhida < artefatos_densos.size()) {
            if (usados_por_forma[escolhida] > 0) bytes_artefatos += bytes_BO_peso_B_E3(artefatos_densos[escolhida].forma);
            ++usados_por_forma[escolhida];
          }
        }
      }
      if (bytes_artefatos > configuracao.orcamento_bytes_BO)
        throw std::invalid_argument("BOs dos artefatos E3 (" + std::to_string(bytes_artefatos) +
                                    " bytes) não cabem no orçamento reservado (" +
                                    std::to_string(configuracao.orcamento_bytes_BO) + " bytes)");
      verificar_orquestracao_HIP(hipGetDevice(&dispositivo_HIP));
      dispositivo = std::make_unique<xrt::device>(0);
#if defined(_WIN32)
      exigir_energia_maxima_E3(*dispositivo);
#endif
      montar_controle();
      for (auto &par : artefatos_MoE) {
        trios.push_back(std::make_unique<TrioMoE_E3>());
        auto &trio = *trios.back();
        trio.porta_expansao = std::make_unique<ProgramaCarregado>(std::move(par.first));
        trio.porta_expansao->montar(*dispositivo, *this);
        trio.base_reducao = std::make_unique<ProgramaCarregado>(std::move(par.second));
        trio.base_reducao->montar(*dispositivo, *this);
        trio.porta.montar(*dispositivo, *trio.porta_expansao, *this);
        trio.expansao.montar(*dispositivo, *trio.porta_expansao, *this);
        trio.reducao.montar(*dispositivo, *trio.base_reducao, *this);
      }
      for (auto &artefato : artefatos_densos) {
        densos.push_back(std::make_unique<ProgramaDensoE3>());
        auto &denso = *densos.back();
        denso.base = std::make_unique<ProgramaCarregado>(std::move(artefato));
        denso.base->montar(*dispositivo, *this);
        denso.instancia.montar(*dispositivo, *denso.base, *this);
      }
      // A4.1 / Onda 4C: prepara e sincroniza 1 única vez todos os pesos imutáveis B declarados na montagem.
      if (configuracao.pesosBUnico) {
        std::vector<PesosBImutaveisE3> lista_B = configuracao.pesosBMontagemLista;
        if (lista_B.empty() && configuracao.pesosBMontagem.peso != nullptr) {
          lista_B.push_back(configuracao.pesosBMontagem);
        }
        size_t total_bytes_B = 0;
        for (const auto &pb : lista_B) {
          if (pb.peso == nullptr) continue;
          validar_geometria_densa_modelo_E3(LINHAS_BLOCO_E3, pb.k, pb.canais_GPU, pb.canais_NPU);
          auto &denso = *densos[selecionar_densa(LINHAS_BLOCO_E3, pb.k, pb.canais_NPU)];
          const auto &forma = denso.base->artefato.forma;
          const size_t bytes_B = static_cast<size_t>(forma.colunas) * forma.reducao / 8 * 9;
          auto [buf_B, run_B] = denso.reservar_slot_B(*dispositivo, *this, pb.camada, pb.operador);
          (void)run_B;
          iniciar_GPU(0);
          hipLaunchKernelGGL(preparar_B_W8_E3, dim3(256), dim3(256), 0, obter_fluxo(0),
              pb.peso, pb.canais_GPU, pb.canais_NPU, static_cast<uint8_t *>(buf_B->GPU), forma);
          verificar_orquestracao_HIP(hipGetLastError());
          comprovar_fluxo0_montagem();
          sincronizar(*buf_B->buffer, XCL_BO_SYNC_BO_TO_DEVICE, bytes_B);
          obter_controle_B_unico().registrar_montagem_unica(
              pb.camada, pb.operador, pb.peso, pb.canais_GPU, pb.canais_NPU, pb.k, bytes_B, lista_B.size() == 1);
          total_bytes_B += bytes_B;
        }
        if (lista_B.size() > 1) {
          std::fprintf(stderr, "serve NPU_E3 preparo_B=montagem_unica entradas=%zu bytes=%zu\n",
                       obter_controle_B_unico().quantidade_entradas(), total_bytes_B);
          std::fflush(stderr);
        }
      }
    });
  }

  /** Executa uma CSR inteira no fio despachante (variante síncrona).
   * @param fluxo_pipeline stream do pipeline: entrada e publicação por evento
   * @param CSR CSR GPU enfileirada antes no fluxo_pipeline
   * @param pesos descritores dos bancos F3
   * @param areas descritores de X/tokens/coef/H/Ys/reunido/erro/latch
   * @param leases capacidades fortes de TODAS as regiões
   * @return EstadoOperacaoE3 QUIESCENTE (publicação encadeada), QUIESCENTE_COM_FALHA ou INDETERMINADO
   * @llmdoc O despachante bloqueia nas esperas da operação (tabela no contrato).
   *   Leases ficam retidos até a próxima espera da sessão ou o fechamento. */
  EstadoOperacaoE3 executar_CSR(hipStream_t fluxo_pipeline, const uint32_t *CSR,
      const f3moe::BancoExperts &pesos, const TrabalhoMoE &areas,
      std::vector<LeaseRegiaoE3> leases) noexcept {
    if (!gravar_entrada(fluxo_pipeline)) return obter_estado();
    const auto estado_operacao = operar_CSR(CSR, pesos, areas, std::move(leases));
    return estado_operacao == EstadoOperacaoE3::QUIESCENTE ? encadear_publicacao(fluxo_pipeline) : estado_operacao;
  }

  /** Executa uma CSR já com entrada gravada, sem tocar o fluxo do pipeline.
   * @param CSR CSR GPU
   * @param pesos bancos F3
   * @param areas memórias da operação
   * @param leases capacidades fortes
   * @return EstadoOperacaoE3 resultado da operação
   * @llmdoc Corpo comum das variantes síncrona e com trabalhador. */
  EstadoOperacaoE3 operar_CSR(const uint32_t *CSR, const f3moe::BancoExperts &pesos,
      const TrabalhoMoE &areas, std::vector<LeaseRegiaoE3> leases) noexcept {
    return executar_escopo(false, std::move(leases), [&] { executar_CSR_corpo(CSR, pesos, areas); });
  }

  /** Executa uma operação densa (camada, operador) com entrada já gravada, na menor forma declarada (Onda 4C).
   * @param camada índice da camada (0..CAMADAS-1)
   * @param operador 0 = DENSA_ENTRADA, 1 = DENSA_SAIDA
   * @param M linhas do bloco
   * @param reducao K da projeção (OCULTO ou SAIDA_MISTURADOR)
   * @param canais_NPU canais do complemento NPU
   * @param n_total total de canais N da projeção
   * @param leases capacidades fortes das regiões
   * @param corpo recebe a vista do programa e o controle; aguarda a entrada e grava os fluxos
   * @return EstadoOperacaoE3 resultado da operação
   */
  template<class Corpo> EstadoOperacaoE3 operar_densa(uint32_t camada, uint32_t operador, int M, int reducao,
      int canais_NPU, int n_total, std::vector<LeaseRegiaoE3> leases, Corpo &&corpo) noexcept {
    return executar_escopo(false, std::move(leases), [&] {
      (void)obter_admissao_normal();
      if (M != LINHAS_BLOCO_E3) {
        throw ErroIntegracao("operação densa E3 exige M=" + std::to_string(LINHAS_BLOCO_E3) +
                             ", obtido=" + std::to_string(M));
      }
      validar_geometria_densa_modelo_E3(M, reducao, n_total - canais_NPU, canais_NPU);
      fixar_dispositivo_HIP();
      validar_reuso_denso();
      auto &denso = *densos[selecionar_densa(M, reducao, canais_NPU)];
      const auto &f = denso.base->artefato.forma;
      validar_xclbin_geometria_densa_E3({f.linhas, f.reducao, f.colunas, f.linhas_C,
                                         f.linhas_A, f.colunas_unidade, f.passos_L2},
                                        M, reducao, canais_NPU, n_total);
      auto programa = denso.emprestar_para(*this, camada, operador, configuracao.pesosBUnico);
      corpo(programa, static_cast<ControleSessaoE3 &>(*this));
    });
  }

  /** Sobrecarga compatível para camada 0, entrada GDN. */
  template<class Corpo> EstadoOperacaoE3 operar_densa(int M, int reducao, int canais_NPU,
      std::vector<LeaseRegiaoE3> leases, Corpo &&corpo) noexcept {
    return operar_densa(0u, 0u, M, reducao, canais_NPU, N_TOTAL_GDN_ENTRADA_E3, std::move(leases),
                        std::forward<Corpo>(corpo));
  }

  /** Inicia o trabalhador dedicado, somente sem trabalhador anterior vivo.
   * @return void
   * @throws std::exception sessão não montada, trabalhador já ativo ou falha de thread
   * @llmdoc Thread nunca destacada: encerrar_trabalhador faz join antes de fechar. */
  void iniciar_trabalhador() {
    (void)obter_admissao_normal();
    std::lock_guard<std::mutex> trava(mutex_trabalhador);
    if (!obter_montada() || trabalhador.joinable()) throw std::logic_error("trabalhador E3 sem sessão montada ou já ativo");
    parar_trabalhador = false;
    trabalhador = std::thread([this] { laco_trabalhador(); });
    ++criacoes_trabalhador;
  }

  /** Indica se o trabalhador persistente está ativo e ocioso (sem tarefa pendente) (A4.2).
   * @return bool true quando pronto para o próximo bloco sem recriar thread */
  bool trabalhador_ocioso() const noexcept {
    std::lock_guard<std::mutex> trava(const_cast<std::mutex &>(mutex_trabalhador));
    return trabalhador.joinable() && !tarefa_pronta && !tarefa_ocupada;
  }

  /** Indica se a operação entregue ao trabalhador já concluiu, sem bloquear (A4.4).
   * @return bool true se concluída e pronta para aguardar_operacao imediato */
  bool operacao_concluida_sem_bloqueio() const noexcept {
    std::lock_guard<std::mutex> trava(const_cast<std::mutex &>(mutex_trabalhador));
    return !tarefa_ocupada || tarefa_concluida;
  }

  /** Quantidade total de std::thread criadas na sessão (1 no modo persistente A4.2). @return uint64_t */
  uint64_t obter_criacoes_trabalhador() const noexcept {
    std::lock_guard<std::mutex> trava(const_cast<std::mutex &>(mutex_trabalhador));
    return criacoes_trabalhador;
  }

  /** Entrega uma CSR ao trabalhador; o despachante não bloqueia nas esperas dela.
   * @param fluxo_pipeline stream produtor (entrada gravada agora, neste fio)
   * @param CSR CSR GPU
   * @param pesos bancos F3 (copiados)
   * @param areas memórias (copiadas)
   * @param leases capacidades fortes
   * @return EstadoOperacaoE3 SUBMETENDO se aceita; senão o estado com a falha
   * @throws std::logic_error trabalhador ausente ou ocupado
   * @llmdoc Até aguardar_operacao, o despachante não enfileira nada que use as
   *   regiões cedidas nem dependa das saídas. */
  EstadoOperacaoE3 submeter_CSR(hipStream_t fluxo_pipeline, const uint32_t *CSR,
      const f3moe::BancoExperts &pesos, const TrabalhoMoE &areas, std::vector<LeaseRegiaoE3> leases) {
    auto cedidos = std::make_shared<std::vector<LeaseRegiaoE3>>(std::move(leases));
    return entregar_trabalhador(fluxo_pipeline, [this, CSR, pesos, areas, cedidos]() noexcept {
      return operar_CSR(CSR, pesos, areas, std::move(*cedidos));
    });
  }

  /** Entrega uma operação densa genérica ao trabalhador.
   * @param fluxo_pipeline stream produtor
   * @param operacao chamada que invoca operar_densa (montada por soma_densa_e3)
   * @return EstadoOperacaoE3 SUBMETENDO se aceita
   * @throws std::logic_error trabalhador ausente ou ocupado
   * @llmdoc Mesmo protocolo de submeter_CSR. */
  EstadoOperacaoE3 submeter_operacao(hipStream_t fluxo_pipeline, std::function<EstadoOperacaoE3()> operacao) {
    return entregar_trabalhador(fluxo_pipeline, std::move(operacao));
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
      if (!tarefa_ocupada) throw std::logic_error("nenhuma operação E3 entregue ao trabalhador");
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

  /** Consulta os eventos da sonda somente com trabalhador já encerrado.
   * @return void
   * @throws std::logic_error trabalhador ainda vivo ou provas normais ausentes
   * @throws std::exception consulta ou publicação diagnóstica recusada
   * @llmdoc Não faz join, sincronização ou recuperação; exige o join executado
   *   pelo coordenador no caminho normal antes de delegar ao controle existente. */
  void coletar_sonda_GPU_normal() {
    if (trabalhador.joinable()) throw std::logic_error("sonda GPU E3 antes do join normal");
    ControleSessaoE3::coletar_sonda_GPU_normal();
  }

  /** Fecha admissão e libera a sessão se todos os usuários forem comprovados.
   * @return bool true somente quando a sessão está vazia
   * @llmdoc Publicação ainda não comprovada é esperada (evento já gravado).
   *   INDETERMINADO não passa. Falha de unregister mantém pais; leases por último. */
  bool fechar() noexcept {
    if (trabalhador.joinable() || !iniciar_fechamento()) return false;
    try {
      while (!trios.empty()) { trios.back()->fechar(); trios.pop_back(); }
      while (!densos.empty()) { densos.back()->fechar(); densos.pop_back(); }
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
    if (obter_estado() != EstadoOperacaoE3::VAZIO || dispositivo || !trios.empty() || !densos.empty() ||
        trabalhador.joinable())
      return false;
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
  if (!sessao) throw std::invalid_argument("término E3 sem capacidade");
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

/** Instantâneo de uma sessão retida.
 * @llmdoc Para diagnóstico e visibilidade; não transfere posse. */
struct InformacaoRetencaoE3 {
  uint64_t identificador;
  SituacaoRetencaoE3 situacao;
  ResultadoOperacaoE3 resultado;
};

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
    default: throw std::logic_error("sessão E3 neste estado não é retida: encerrar pelo caminho normal");
  }
}

/** Dono forte e persistente do HOST para sessões E3 que não terminaram.
 * @llmdoc Vive do primeiro uso até o fim do processo (alocado uma vez e nunca
 *   destruído: nenhum destrutor estático solta sessão). O fim do processo NÃO
 *   é fence: sessão fatal aqui é impedimento real e visível (quantidade_fatal,
 *   listar). Sem espera ativa, sem kill/reset, sem timeout escalado. */
class RegistroRetencaoE3 {
  struct Entrada {
    uint64_t identificador;
    SessaoE3 *sessao;
  };
  mutable std::mutex mutex;
  std::vector<Entrada> entradas;
  uint64_t proximo = 1;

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
   * @return uint64_t identificador da retenção
   * @throws std::logic_error nula, trabalhador com operação não aguardada ou estado não retível
   * @llmdoc A admissão já está invalidada pela falha; o trabalhador ocioso é
   *   encerrado com join antes da transferência. Leases e alocações ficam vivos. */
  uint64_t reter(SessaoE3 *&sessao) {
    if (!sessao) throw std::logic_error("retenção E3 sem capacidade");
    classificar_retencao_E3(*sessao);
    if (!sessao->encerrar_trabalhador())
      throw std::logic_error("retenção E3 com operação não aguardada no trabalhador");
    std::lock_guard<std::mutex> trava(mutex);
    entradas.push_back({proximo, sessao});
    sessao = nullptr;
    return proximo++;
  }

  /** Lista as sessões retidas com situação explícita.
   * @return std::vector<InformacaoRetencaoE3> instantâneos
   * @llmdoc Não chama driver. */
  std::vector<InformacaoRetencaoE3> listar() const {
    std::lock_guard<std::mutex> trava(mutex);
    std::vector<InformacaoRetencaoE3> lista;
    for (const auto &entrada : entradas)
      lista.push_back({entrada.identificador, classificar_retencao_E3(*entrada.sessao), entrada.sessao->obter_resultado()});
    return lista;
  }

  /** Quantidade de sessões em INDETERMINADO fatal.
   * @return size_t impedimentos reais vivos
   * @llmdoc O host não pode relatar sucesso com valor diferente de zero. */
  size_t quantidade_fatal() const {
    std::lock_guard<std::mutex> trava(mutex);
    size_t total = 0;
    for (const auto &entrada : entradas)
      total += classificar_retencao_E3(*entrada.sessao) == SituacaoRetencaoE3::INDETERMINADO_FATAL;
    return total;
  }

  /** Nova tentativa explícita de encerramento de uma sessão retida.
   * @param identificador retenção
   * @return TerminoSessaoE3 DESTRUIDA remove do registro; senão continua retida
   * @throws std::invalid_argument identificador desconhecido
   * @llmdoc Fatal: nenhuma ação. Drenável: drenar() (wait2 com o mesmo limite
   *   de sempre) e, se comprovado, fechar. FALHA_LIBERACAO e QUIESCENTE_COM_FALHA:
   *   fechar de novo. Uma chamada, uma tentativa; sem laço. */
  TerminoSessaoE3 tentar_encerrar(uint64_t identificador) {
    std::lock_guard<std::mutex> trava(mutex);
    size_t posicao = 0;
    while (posicao < entradas.size() && entradas[posicao].identificador != identificador) ++posicao;
    if (posicao == entradas.size()) throw std::invalid_argument("retenção E3 desconhecida");
    SessaoE3 *&sessao = entradas[posicao].sessao;
    const auto situacao = classificar_retencao_E3(*sessao);
    if (situacao == SituacaoRetencaoE3::INDETERMINADO_FATAL)
      return {DesfechoFechamentoE3::RETIDA_COM_USUARIO, sessao->obter_resultado(), sessao->obter_estado()};
    if (situacao == SituacaoRetencaoE3::INDETERMINADO_DRENAVEL &&
        sessao->drenar() != EstadoOperacaoE3::QUIESCENTE_COM_FALHA)
      return {DesfechoFechamentoE3::RETIDA_COM_USUARIO, sessao->obter_resultado(), sessao->obter_estado()};
    auto termino = encerrar_sessao_E3(sessao);
    if (termino.desfecho == DesfechoFechamentoE3::DESTRUIDA)
      entradas.erase(entradas.begin() + static_cast<std::ptrdiff_t>(posicao));
    return termino;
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

/** Handle movível de uma sessão retida, com situação explícita.
 * @llmdoc Não possui a sessão (o registro possui); movê-lo ou destruí-lo não
 *   muda a retenção. Vazio depois de um encerramento DESTRUIDA. */
class SessaoRetidaE3 {
  uint64_t identificador = 0;
public:
  /** Cria handle de uma retenção registrada.
   * @param id identificador devolvido por RegistroRetencaoE3::reter
   * @return SessaoRetidaE3 handle
   * @llmdoc Uso interno de extrair_sessao_retida_E3. */
  explicit SessaoRetidaE3(uint64_t id) noexcept : identificador(id) {}
  SessaoRetidaE3(const SessaoRetidaE3 &) = delete;
  SessaoRetidaE3 &operator=(const SessaoRetidaE3 &) = delete;
  /** Transfere o handle.
   * @param outro handle cedido (fica vazio)
   * @return SessaoRetidaE3 handle recebido
   * @llmdoc Não toca a sessão. */
  SessaoRetidaE3(SessaoRetidaE3 &&outro) noexcept : identificador(std::exchange(outro.identificador, 0)) {}
  /** Atribui por movimento.
   * @param outro handle cedido
   * @return SessaoRetidaE3& este handle
   * @throws std::logic_error este handle ainda refere uma retenção
   * @llmdoc Recusa sobrescrever retenção viva, para ela não ficar sem handle. */
  SessaoRetidaE3 &operator=(SessaoRetidaE3 &&outro) {
    if (identificador) throw std::logic_error("handle E3 ainda refere retenção viva");
    identificador = std::exchange(outro.identificador, 0);
    return *this;
  }

  /** Identificador da retenção no registro.
   * @return uint64_t zero se vazio
   * @llmdoc Consulta pura. */
  uint64_t obter_identificador() const noexcept { return identificador; }

  /** Situação atual da sessão retida.
   * @return InformacaoRetencaoE3 situação e diagnóstico
   * @throws std::logic_error handle vazio ou retenção ausente
   * @llmdoc Não chama driver. */
  InformacaoRetencaoE3 consultar() const {
    if (!identificador) throw std::logic_error("handle E3 vazio");
    for (auto &informacao : registro_retencao_E3().listar())
      if (informacao.identificador == identificador) return informacao;
    throw std::logic_error("retenção E3 ausente do registro");
  }

  /** Nova tentativa explícita de encerramento.
   * @return TerminoSessaoE3 desfecho; DESTRUIDA esvazia o handle
   * @throws std::logic_error handle vazio
   * @llmdoc Delegada ao registro; fatal não muda. */
  TerminoSessaoE3 tentar_encerrar() {
    if (!identificador) throw std::logic_error("handle E3 vazio");
    auto termino = registro_retencao_E3().tentar_encerrar(identificador);
    if (termino.desfecho == DesfechoFechamentoE3::DESTRUIDA) identificador = 0;
    return termino;
  }
};

/** Transfere uma sessão que não terminou para o dono persistente do HOST.
 * @param sessao capacidade do coordenador; zerada
 * @return SessaoRetidaE3 handle movível com situação explícita
 * @throws std::logic_error nula, trabalhador ocupado ou estado não retível
 * @llmdoc Usar quando encerrar_sessao_E3 não devolve DESTRUIDA. Retenção não é
 *   sucesso: INDETERMINADO fatal continua impedimento real e visível. */
inline SessaoRetidaE3 extrair_sessao_retida_E3(SessaoE3 *&sessao) {
  return SessaoRetidaE3(registro_retencao_E3().reter(sessao));
}
} // namespace cadeia_NPU_E3
