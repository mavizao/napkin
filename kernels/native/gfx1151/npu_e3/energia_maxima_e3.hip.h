/**
 * Exigência de modo Turbo da NPU no HOST Windows antes da montagem E3.
 * Responsabilidades: executar o xrt-smi oficial sem shell ou elevação; conferir
 * o modo informado pelo dispositivo; recolher o filho e seus canais antes de
 * retornar, inclusive nas falhas de comando e de leitura.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Configura sempre e exige leitura de confirmação Turbo, sem opção de desligamento,
 *   repetição, prazo, encerramento forçado ou restauração automática. O modo é
 *   do dispositivo identificado pelo BDF do owner XRT, validado antes de compor
 *   argumentos; não é QoS de contexto, garantia de clocks ou bloqueio de D3.
 *   A saída combinada é limitada em memória, mas drenada integralmente antes
 *   do retorno. O filho usa o diretório oficial AMD como diretório de trabalho,
 *   entrada NUL somente leitura e --batch, sem prompt interativo ou --force.
 *   Nenhuma operação deste arquivo estabelece fence HIP ou XRT.
 */
#pragma once
#if defined(_WIN32)
#pragma push_macro("NOMINMAX")
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma pop_macro("NOMINMAX")
#include <xrt/xrt_device.h>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cadeia_NPU_E3 {

/** Dono exclusivo de um recurso Win32 do condutor de energia.
 * @llmdoc Só fecha o recurso: não encerra processos nem representa fence. */
class DonoRecursoEnergiaE3 final {
  HANDLE recurso_ = nullptr;
public:
  /** Assume um recurso já aberto ou um estado vazio.
   * @param recurso recurso cuja propriedade é transferida
   * @return DonoRecursoEnergiaE3 dono exclusivo
   * @llmdoc Não chama o sistema operacional. */
  explicit DonoRecursoEnergiaE3(HANDLE recurso = nullptr) noexcept : recurso_(recurso) {}
  DonoRecursoEnergiaE3(const DonoRecursoEnergiaE3&) = delete;
  DonoRecursoEnergiaE3& operator=(const DonoRecursoEnergiaE3&) = delete;

  /** Fecha o recurso possuído.
   * @return void
   * @llmdoc O processo filho já foi recolhido pelo condutor antes deste fechamento. */
  ~DonoRecursoEnergiaE3() { fechar(); }

  /** Consulta o recurso sem transferir propriedade.
   * @return HANDLE recurso atual
   * @llmdoc Não cria herança nem duplica o recurso. */
  HANDLE obter() const noexcept { return recurso_; }

  /** Fecha uma vez e esvazia o dono.
   * @return void
   * @llmdoc Aceita o estado vazio e INVALID_HANDLE_VALUE. */
  void fechar() noexcept {
    if (recurso_ && recurso_ != INVALID_HANDLE_VALUE) CloseHandle(recurso_);
    recurso_ = nullptr;
  }
};

/** Falha explícita com a operação e o código original do Windows.
 * @param operacao chamada que falhou
 * @param codigo código capturado imediatamente após a falha
 * @return std::runtime_error diagnóstico sem consultar novamente GetLastError
 * @throws std::bad_alloc memória insuficiente para o diagnóstico
 * @llmdoc Não repete a operação nem altera privilégios. */
inline std::runtime_error erro_energia_E3(const char* operacao, DWORD codigo) {
  return std::runtime_error(std::string("energia NPU E3: ") + operacao +
      " falhou; erro_Win32=" + std::to_string(codigo));
}

/** Lista Win32 que restringe os recursos herdados pelo filho.
 * @llmdoc Usa a lista explícita do STARTUPINFOEX, nunca herança irrestrita. */
class ListaRecursosHerdadosEnergiaE3 final {
  LPPROC_THREAD_ATTRIBUTE_LIST lista_ = nullptr;
public:
  /** Prepara a herança somente do pipe de saída e da entrada NUL.
   * @param recursos dois recursos herdáveis pertencentes ao condutor
   * @return ListaRecursosHerdadosEnergiaE3 lista inicializada
   * @throws std::runtime_error dimensionamento, alocação ou lista recusados
   * @llmdoc Todos os recursos parciais são liberados antes de lançar exceção. */
  explicit ListaRecursosHerdadosEnergiaE3(std::array<HANDLE, 2>& recursos) {
    SIZE_T bytes = 0;
    const BOOL dimensionada = InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    const DWORD erro = GetLastError();
    if (dimensionada || erro != ERROR_INSUFFICIENT_BUFFER || !bytes)
      throw erro_energia_E3("dimensionar lista de recursos", erro);
    lista_ = static_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(HeapAlloc(GetProcessHeap(), 0, bytes));
    if (!lista_) throw std::runtime_error("energia NPU E3: memória insuficiente para lista de recursos");
    if (!InitializeProcThreadAttributeList(lista_, 1, 0, &bytes)) {
      const DWORD codigo = GetLastError();
      HeapFree(GetProcessHeap(), 0, lista_);
      lista_ = nullptr;
      throw erro_energia_E3("inicializar lista de recursos", codigo);
    }
    if (!UpdateProcThreadAttribute(lista_, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        recursos.data(), sizeof(recursos), nullptr, nullptr)) {
      const DWORD codigo = GetLastError();
      DeleteProcThreadAttributeList(lista_);
      HeapFree(GetProcessHeap(), 0, lista_);
      lista_ = nullptr;
      throw erro_energia_E3("restringir recursos do filho", codigo);
    }
  }
  ListaRecursosHerdadosEnergiaE3(const ListaRecursosHerdadosEnergiaE3&) = delete;
  ListaRecursosHerdadosEnergiaE3& operator=(const ListaRecursosHerdadosEnergiaE3&) = delete;

  /** Libera a lista depois da criação do filho.
   * @return void
   * @llmdoc A lista não é dona dos recursos declarados. */
  ~ListaRecursosHerdadosEnergiaE3() {
    DeleteProcThreadAttributeList(lista_);
    HeapFree(GetProcessHeap(), 0, lista_);
  }

  /** Consulta a lista para o STARTUPINFOEX.
   * @return LPPROC_THREAD_ATTRIBUTE_LIST lista válida durante este escopo
   * @llmdoc Não transfere propriedade. */
  LPPROC_THREAD_ATTRIBUTE_LIST obter() const noexcept { return lista_; }
};

/** Executa uma chamada fixa do xrt-smi oficial e recolhe o processo.
 * @param argumentos argumentos fixos, sem entrada do usuário ou shell
 * @return std::string saída combinada de stdout e stderr, até 64 KiB
 * @throws std::runtime_error abertura, execução, leitura, recolhimento ou comando recusados
 * @throws std::bad_alloc memória insuficiente antes de criar ou depois de recolher o filho
 * @llmdoc Não aloca memória C++ entre CreateProcessW e o recolhimento. Drena até
 *   EOF mesmo se ultrapassar o limite; erro de leitura fecha o pipe antes da
 *   espera. Não usa timeout, retry, kill, arquivos temporários ou elevação. */
inline std::string executar_controle_energia_E3(const wchar_t* argumentos) {
  std::array<wchar_t, 32768> diretorio{};
  const UINT quantidade = GetSystemDirectoryW(diretorio.data(), DWORD(diretorio.size()));
  if (!quantidade) throw erro_energia_E3("GetSystemDirectoryW", GetLastError());
  if (quantidade >= diretorio.size())
    throw std::runtime_error("energia NPU E3: diretório do sistema excede a capacidade");
  const std::wstring diretorioAMD = std::wstring(diretorio.data()) + L"\\AMD";
  const std::wstring executavel = diretorioAMD + L"\\xrt-smi.exe";
  const std::wstring comando = L"\"" + executavel + L"\" " + argumentos;
  std::vector<wchar_t> linha(comando.begin(), comando.end());
  linha.push_back(L'\0');
  SECURITY_ATTRIBUTES seguranca{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE leituraBruta = nullptr, escritaBruta = nullptr;
  if (!CreatePipe(&leituraBruta, &escritaBruta, &seguranca, 0))
    throw erro_energia_E3("CreatePipe", GetLastError());
  DonoRecursoEnergiaE3 leitura(leituraBruta), escrita(escritaBruta);
  if (!SetHandleInformation(leitura.obter(), HANDLE_FLAG_INHERIT, 0))
    throw erro_energia_E3("SetHandleInformation", GetLastError());
  DonoRecursoEnergiaE3 entrada(CreateFileW(L"NUL", GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE, &seguranca, OPEN_EXISTING, 0, nullptr));
  if (entrada.obter() == INVALID_HANDLE_VALUE)
    throw erro_energia_E3("abrir entrada NUL", GetLastError());
  std::array<HANDLE, 2> herdados{escrita.obter(), entrada.obter()};
  ListaRecursosHerdadosEnergiaE3 atributos(herdados);
  STARTUPINFOEXW inicio{};
  inicio.StartupInfo.cb = sizeof(inicio);
  inicio.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  inicio.StartupInfo.hStdInput = entrada.obter();
  inicio.StartupInfo.hStdOutput = escrita.obter();
  inicio.StartupInfo.hStdError = escrita.obter();
  inicio.lpAttributeList = atributos.obter();
  PROCESS_INFORMATION processo{};
  std::array<char, 65536> capturada{};
  std::array<char, 4096> trecho{};
  size_t utilizados = 0;
  bool excedeu = false;
  DWORD erroLeitura = ERROR_SUCCESS;
  if (!CreateProcessW(executavel.c_str(), linha.data(), nullptr, nullptr, TRUE,
      EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW, nullptr, diretorioAMD.c_str(),
      &inicio.StartupInfo, &processo))
    throw erro_energia_E3("CreateProcessW xrt-smi", GetLastError());
  DonoRecursoEnergiaE3 filho(processo.hProcess), fio(processo.hThread);
  escrita.fechar();
  entrada.fechar();
  for (;;) {
    DWORD recebidos = 0;
    if (!ReadFile(leitura.obter(), trecho.data(), DWORD(trecho.size()), &recebidos, nullptr)) {
      const DWORD codigo = GetLastError();
      if (codigo != ERROR_BROKEN_PIPE) erroLeitura = codigo;
      break;
    }
    if (!recebidos) continue;
    const size_t disponiveis = capturada.size() - utilizados;
    const size_t copiar = recebidos < disponiveis ? size_t(recebidos) : disponiveis;
    for (size_t i = 0; i < copiar; ++i) capturada[utilizados + i] = trecho[i];
    utilizados += copiar;
    if (copiar != recebidos) excedeu = true;
  }
  leitura.fechar();
  const DWORD espera = WaitForSingleObject(filho.obter(), INFINITE);
  const DWORD erroEspera = espera == WAIT_FAILED ? GetLastError() : ERROR_SUCCESS;
  DWORD codigoFilho = 0;
  const BOOL consultado = espera == WAIT_OBJECT_0 && GetExitCodeProcess(filho.obter(), &codigoFilho);
  const DWORD erroConsulta = consultado ? ERROR_SUCCESS : GetLastError();
  if (espera != WAIT_OBJECT_0) throw erro_energia_E3("recolher xrt-smi", erroEspera);
  if (!consultado) throw erro_energia_E3("GetExitCodeProcess", erroConsulta);
  if (erroLeitura != ERROR_SUCCESS) throw erro_energia_E3("ler saída do xrt-smi", erroLeitura);
  if (excedeu) throw std::runtime_error("energia NPU E3: saída do xrt-smi excede 64 KiB; filho recolhido");
  std::string saida(capturada.data(), utilizados);
  if (codigoFilho != 0)
    throw std::runtime_error("energia NPU E3: xrt-smi retornou código=" +
        std::to_string(codigoFilho) + "; saída=" + saida);
  return saida;
}

/** Remove somente espaços ASCII das bordas de um campo do relatório.
 * @param campo linha, chave ou valor extraído do CLI
 * @return std::string_view campo sem espaços nas extremidades
 * @llmdoc Preserva conteúdo interno e caixa; não fabrica valor ausente. */
inline std::string_view aparar_campo_energia_E3(std::string_view campo) noexcept {
  const auto inicio = campo.find_first_not_of(" \t\r\n");
  if (inicio == std::string_view::npos) return {};
  return campo.substr(inicio, campo.find_last_not_of(" \t\r\n") - inicio + 1);
}

/** Exige uma única declaração Power Mode cujo valor real seja Turbo.
 * @param saida relatório original do xrt-smi
 * @return void
 * @throws std::runtime_error campo ausente, duplicado ou diferente de Turbo
 * @llmdoc Não usa o código de saída como confirmação do modo e não aceita
 *   correspondência parcial, modo presumido ou normalização que esconda divergência. */
inline void conferir_Turbo_energia_E3(std::string_view saida) {
  size_t campos = 0;
  bool confirmado = false;
  for (size_t inicio = 0; inicio < saida.size();) {
    const size_t fim = saida.find('\n', inicio);
    const auto linha = saida.substr(inicio, fim == std::string_view::npos ? fim : fim - inicio);
    const size_t separador = linha.find(':');
    if (separador != std::string_view::npos &&
        aparar_campo_energia_E3(linha.substr(0, separador)) == "Power Mode") {
      ++campos;
      confirmado = aparar_campo_energia_E3(linha.substr(separador + 1)) == "Turbo";
    }
    if (fim == std::string_view::npos) break;
    inicio = fim + 1;
  }
  if (campos != 1 || !confirmado)
    throw std::runtime_error("energia NPU E3: leitura de confirmação exige único Power Mode: Turbo; saída=" +
        std::string(saida));
}

/** Confere o BDF PCI completo antes de usá-lo como argumento do CLI.
 * @param BDF identificador informado pelo próprio dispositivo XRT
 * @return void
 * @throws std::invalid_argument BDF fora de dddd:bb:dd.f ou com caracteres inválidos
 * @llmdoc Exige domínio de quatro hexadecimais, barramento e dispositivo de dois,
 *   função de um; não converte identificador ausente nem usa dispositivo padrão. */
inline void validar_BDF_energia_E3(std::string_view BDF) {
  if (BDF.size() != 12 || BDF[4] != ':' || BDF[7] != ':' || BDF[10] != '.')
    throw std::invalid_argument("energia NPU E3: BDF exige formato dddd:bb:dd.f; recebido=" + std::string(BDF));
  for (size_t i = 0; i < BDF.size(); ++i) {
    if (i == 4 || i == 7 || i == 10) continue;
    const char caractere = BDF[i];
    if (!((caractere >= '0' && caractere <= '9') ||
          (caractere >= 'a' && caractere <= 'f') || (caractere >= 'A' && caractere <= 'F')))
      throw std::invalid_argument("energia NPU E3: BDF contém caractere inválido");
  }
  if (BDF[11] > '7' || BDF[8] > '1')
    throw std::invalid_argument("energia NPU E3: dispositivo ou função PCI fora da faixa do BDF");
}

/** Configura e confirma Turbo antes de adquirir contextos, BOs ou runs E3.
 * @param dispositivo owner XRT já aberto, o mesmo que montará os programas E3
 * @return void
 * @throws std::exception BDF, CLI, leitura de confirmação ou publicação do recibo recusados
 * @llmdoc Chamado em toda montagem Windows, sem cache ou opt-in. Não restaura
 *   default ao fechar a sessão. O modo confirmado não promete anti-idle nem
 *   clocks máximos; limites térmicos e de energia continuam sob o driver. */
inline void exigir_energia_maxima_E3(xrt::device& dispositivo) {
  const std::string BDF = dispositivo.get_info<xrt::info::device::bdf>();
  validar_BDF_energia_E3(BDF);
  const std::wstring alvo(BDF.begin(), BDF.end());
  const std::wstring configurar = L"configure --batch -d " + alvo + L" --pmode turbo";
  const std::wstring consultar = L"examine --batch -d " + alvo + L" --report platform";
  (void)executar_controle_energia_E3(configurar.c_str());
  const auto saida = executar_controle_energia_E3(consultar.c_str());
  conferir_Turbo_energia_E3(saida);
  if (std::fwrite(saida.data(), 1, saida.size(), stderr) != saida.size() ||
      std::fprintf(stderr, "\nRESULTADO NPU E3 energia modo_confirmado=turbo BDF=%s origem=xrt-smi escopo=dispositivo restauracao_automatica=nao clocks_maximos_nao_garantidos=sim anti_idle_nao_garantido=sim\n", BDF.c_str()) < 0 ||
      std::fflush(stderr))
    throw std::runtime_error("energia NPU E3: recibo de confirmação Turbo não publicável");
}

} // namespace cadeia_NPU_E3
#endif
