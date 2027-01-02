/**
 * As operações do XRT que o prefill E3 usa, no Linux, direto sobre o driver `amdxdna` do kernel.
 * Responsabilidades: abrir `/dev/accel/accel0`; ler do `.xclbin` a partição, o PDI e a assinatura do kernel; criar o
 *   contexto, os buffers e os comandos; esperar o término; tirar do cache da CPU o que a NPU vai ler e escrever.
 * @package megakernel.gfx1151.NPU.E3
 * @llmdoc Mesmos nomes e mesma semântica do XRT nas chamadas usadas, para o motor ter uma fonte só; o que o motor não
 *   chama não existe aqui. Não depende de biblioteca: só da interface do kernel (`drm/amdxdna_accel.h`; o buffer em
 *   memória do processo exige a 6.18), declarada abaixo porque nem toda distribuição instala esse cabeçalho. A NPU não enxerga o cache da CPU:
 *   `bo::sync` descarrega a faixa nos dois sentidos, e a primeira submissão de cada buffer o descarrega inteiro, para
 *   que uma linha suja da montagem não caia depois sobre o que a NPU gravou.
 */
#pragma once
#if defined(_WIN32)
#error "xrt_linux.h is the Linux replacement of the XRT headers"
#endif
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>
#include <vector>

/** Estados do comando no cabeçalho do pacote, os mesmos do XRT. */
enum ert_cmd_state {
  ERT_CMD_STATE_NEW = 1, ERT_CMD_STATE_QUEUED = 2, ERT_CMD_STATE_RUNNING = 3, ERT_CMD_STATE_COMPLETED = 4,
  ERT_CMD_STATE_ERROR = 5, ERT_CMD_STATE_ABORT = 6, ERT_CMD_STATE_SUBMITTED = 7, ERT_CMD_STATE_TIMEOUT = 8,
  ERT_CMD_STATE_NORESPONSE = 9,
};
enum xclBOSyncDirection { XCL_BO_SYNC_BO_TO_DEVICE = 0, XCL_BO_SYNC_BO_FROM_DEVICE = 1 };
inline constexpr uint32_t XCL_BO_FLAGS_CACHEABLE = 1u << 24;

namespace xrt {

namespace amdxdna {

struct CriarContexto { uint64_t ext, ext_flags, qos; uint32_t umq_bo, log_bo, max_opc, nucleos, mem, porta, handle, syncobj; };
struct DestruirContexto { uint32_t handle, pad; };
struct ConfigurarContexto { uint32_t handle, parametro; uint64_t valor; uint32_t bytes, pad; };
struct ConfigurarCU { uint16_t quantidade, pad[3]; uint32_t bo; uint8_t funcao, pad_cu[3]; };
struct CriarBO { uint64_t flags, vaddr, bytes; uint32_t tipo, handle; };
struct ConsultarBO { uint64_t ext, ext_flags; uint32_t handle, pad; uint64_t mapa, vaddr, endereco_NPU; };
struct Executar { uint64_t ext, ext_flags; uint32_t contexto, tipo; uint64_t comandos, argumentos; uint32_t n_comandos, n_argumentos; uint64_t seq; };
struct Estado { uint32_t parametro, bytes; uint64_t endereco; };
struct FecharGEM { uint32_t handle, pad; };
struct EsperarLinhaTempo { uint64_t handles, pontos; int64_t prazo; uint32_t quantidade, flags, primeiro, pad; };
static_assert(sizeof(CriarContexto) == 56 && sizeof(ConfigurarContexto) == 24 && sizeof(ConfigurarCU) == 16 &&
              sizeof(CriarBO) == 32 && sizeof(ConsultarBO) == 48 && sizeof(Executar) == 56 && sizeof(Estado) == 16 &&
              sizeof(EsperarLinhaTempo) == 40, "amdxdna kernel interface layout");

inline constexpr unsigned long CRIAR_CONTEXTO = _IOWR('d', 0x40, CriarContexto);
inline constexpr unsigned long DESTRUIR_CONTEXTO = _IOWR('d', 0x41, DestruirContexto);
inline constexpr unsigned long CONFIGURAR_CONTEXTO = _IOWR('d', 0x42, ConfigurarContexto);
inline constexpr unsigned long CRIAR_BO = _IOWR('d', 0x43, CriarBO);
inline constexpr unsigned long CONSULTAR_BO = _IOWR('d', 0x44, ConsultarBO);
inline constexpr unsigned long EXECUTAR = _IOWR('d', 0x46, Executar);
inline constexpr unsigned long GRAVAR_ESTADO = _IOWR('d', 0x48, Estado);
inline constexpr unsigned long FECHAR_GEM = _IOW('d', 0x09, FecharGEM);
inline constexpr unsigned long ESPERAR_LINHA_TEMPO = _IOWR('d', 0xCA, EsperarLinhaTempo);
enum TipoBO : uint32_t { COMPARTILHADO = 1, HEAP = 2, DISPOSITIVO = 3, COMANDO = 4 };
inline constexpr size_t BYTES_HEAP = size_t{64} << 20;  ///< heap de instruções e PDI, no tamanho e alinhamento que o driver exige

/** Repete o ioctl interrompido por sinal e falha com o nome da operação.
 * @param fd dispositivo @param pedido código @param dados estrutura @param nome operação para a mensagem
 * @throws std::system_error recusa do driver */
inline void chamar(int fd, unsigned long pedido, void *dados, const char *nome) {
  int r;
  do { r = ::ioctl(fd, pedido, dados); } while (r < 0 && (errno == EINTR || errno == EAGAIN));
  if (r < 0) throw std::system_error(errno, std::generic_category(), std::string("NPU driver: ") + nome);
}

/** Descarrega do cache da CPU as linhas da faixa e espera a descarga. */
inline void descarregar_cache(const void *inicio, size_t bytes) {
#if !defined(__HIP_DEVICE_COMPILE__)
  auto p = reinterpret_cast<uintptr_t>(inicio) & ~uintptr_t{63};
  const auto fim = reinterpret_cast<uintptr_t>(inicio) + bytes;
  __asm__ volatile("mfence" ::: "memory");
  for (; p < fim; p += 64) __asm__ volatile("clflushopt %0" : "+m"(*reinterpret_cast<volatile char *>(p)));
  __asm__ volatile("mfence" ::: "memory");
#else
  (void)inicio; (void)bytes;
#endif
}

/** Descritor do dispositivo e heap de instruções, vivos enquanto houver buffer, contexto ou comando. */
struct Dispositivo {
  int fd = -1;
  void *reserva = MAP_FAILED;  ///< faixa de endereços de onde sai o mapa do heap alinhado a 64 MiB
  uint32_t heap = 0;

  Dispositivo() = default;
  Dispositivo(const Dispositivo &) = delete;
  Dispositivo &operator=(const Dispositivo &) = delete;
  ~Dispositivo() {
    if (reserva != MAP_FAILED) ::munmap(reserva, 2 * BYTES_HEAP);
    if (heap) soltar(heap);
    if (fd >= 0) ::close(fd);
  }

  void soltar(uint32_t handle) noexcept {
    FecharGEM f{handle, 0};
    (void)::ioctl(fd, FECHAR_GEM, &f);
  }

  /** @param memoria memória do processo que vira o buffer; nulo deixa o driver alocar */
  ConsultarBO criar(TipoBO tipo, size_t bytes, const char *nome, void *memoria = nullptr) {
    // amdxdna_drm_va_tbl com uma entrada; dmabuf_fd -1 = memória do processo.
    struct { int32_t dmabuf_fd; uint32_t entradas; uint64_t vaddr, bytes; } tabela{
        -1, 1, reinterpret_cast<uint64_t>(memoria), bytes};
    CriarBO c{0, memoria ? reinterpret_cast<uint64_t>(&tabela) : 0, bytes, tipo, 0};
    chamar(fd, CRIAR_BO, &c, nome);
    ConsultarBO i{};
    i.handle = c.handle;
    try { chamar(fd, CONSULTAR_BO, &i, nome); } catch (...) { soltar(c.handle); throw; }
    return i;
  }

  void abrir(unsigned indice) {
    const std::string caminho = "/dev/accel/accel" + std::to_string(indice);
    fd = ::open(caminho.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "NPU: open " + caminho);
    const auto info = criar(HEAP, BYTES_HEAP, "create the instruction heap");
    heap = info.handle;
    reserva = ::mmap(nullptr, 2 * BYTES_HEAP, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (reserva == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "NPU: reserve the heap address");
    void *alvo = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(reserva) + BYTES_HEAP - 1) & ~uintptr_t{BYTES_HEAP - 1});
    if (::mmap(alvo, BYTES_HEAP, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, static_cast<off_t>(info.mapa)) == MAP_FAILED)
      throw std::system_error(errno, std::generic_category(), "NPU: map the instruction heap");
  }
};

/** Um buffer do driver com o mapa da CPU. */
struct Buffer {
  std::shared_ptr<Dispositivo> dono;
  TipoBO tipo;
  uint32_t handle = 0;
  void *host = nullptr;
  size_t bytes = 0;
  uint64_t endereco = 0;  ///< endereço que a NPU usa: o do heap no de dispositivo, o do processo nos demais
  bool submetido = false;

  Buffer(std::shared_ptr<Dispositivo> d, TipoBO t, size_t pedidos) : dono(std::move(d)), tipo(t), bytes(pedidos) {
    if (!pedidos) throw std::invalid_argument("NPU: empty buffer");
    const size_t capacidade = (pedidos + 4095) & ~size_t{4095};
    // O COMPARTILHADO é registrado na GPU (hipHostRegister), que recusa o mapa do driver (get_user_pages -14):
    // ele nasce de memória do processo, entregue à NPU. Privada: a NPU percorre as tabelas de páginas do processo (SVA)
    // sem tratar faltas, e o kernel nunca desmapeia uma página anônima fixada; uma compartilhada (shmem) sai do mapa a
    // cada tentativa de compactação, e o DMA da NPU falha (IO_PAGE_FAULT).
    if (tipo == COMPARTILHADO) {
      host = ::mmap(nullptr, capacidade, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
      if (host == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "NPU: allocate a buffer");
      try { handle = dono->criar(tipo, capacidade, "create a buffer", host).handle; }
      catch (...) { ::munmap(host, capacidade); throw; }
      endereco = reinterpret_cast<uint64_t>(host);
      return;
    }
    const auto info = dono->criar(tipo, capacidade, "create a buffer");
    handle = info.handle;
    if (tipo == DISPOSITIVO) {
      host = reinterpret_cast<void *>(info.vaddr);
      endereco = info.endereco_NPU;
      return;
    }
    host = ::mmap(nullptr, capacidade, PROT_READ | PROT_WRITE, MAP_SHARED, dono->fd, static_cast<off_t>(info.mapa));
    if (host == MAP_FAILED) {
      const int erro = errno;
      dono->soltar(handle);
      throw std::system_error(erro, std::generic_category(), "NPU: map a buffer");
    }
    endereco = reinterpret_cast<uint64_t>(host);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    dono->soltar(handle);
    if (tipo != DISPOSITIVO) ::munmap(host, (bytes + 4095) & ~size_t{4095});
  }
};

/** Lê um inteiro do arquivo conferindo o limite. */
template<class T> T ler(std::string_view dados, size_t posicao) {
  if (posicao > dados.size() || dados.size() - posicao < sizeof(T)) throw std::runtime_error("NPU: truncated xclbin");
  T valor;
  std::memcpy(&valor, dados.data() + posicao, sizeof(T));
  return valor;
}
inline std::string_view recortar(std::string_view dados, uint64_t posicao, uint64_t bytes) {
  if (posicao > dados.size() || dados.size() - posicao < bytes) throw std::runtime_error("NPU: truncated xclbin");
  return dados.substr(posicao, bytes);
}

} // namespace amdxdna

/** Identidade de um `.xclbin`. */
using uuid = std::array<uint8_t, 16>;

/** Conteúdo de um `.xclbin`: a assinatura do kernel, a partição e o PDI. */
class xclbin {
public:
  /** Argumento do kernel como declarado no XML embutido. */
  class arg {
  public:
    size_t indice = 0, bytes = 0, deslocamento = 0;
    std::string nome, tipo;
    size_t get_index() const { return indice; }
    std::string get_name() const { return nome; }
    std::string get_host_type() const { return tipo; }
    size_t get_size() const { return bytes; }
    size_t get_offset() const { return deslocamento; }
  };
  /** Kernel declarado no `.xclbin`. */
  class kernel {
  public:
    enum class kernel_type : uint8_t { none, pl, ps, dpu };
    std::string nome;
    kernel_type tipo = kernel_type::none;
    std::vector<arg> argumentos;
    std::string get_name() const { return nome; }
    kernel_type get_type() const { return tipo; }
    size_t get_num_args() const { return argumentos.size(); }
    std::vector<arg> get_args() const { return argumentos; }
  };

  /** @param conteudo bytes do arquivo @throws std::runtime_error arquivo que não é `.xclbin` ou sem as seções da NPU */
  explicit xclbin(std::string_view conteudo) : dados_(std::make_shared<std::string>(conteudo)) {
    using namespace amdxdna;
    const std::string_view d = *dados_;
    if (d.substr(0, 7) != "xclbin2") throw std::runtime_error("NPU: not an xclbin2 file");
    std::memcpy(identidade_.data(), recortar(d, 0x1A0, 16).data(), 16);
    const std::string_view particao = secao(d, 32);
    max_opc_ = ler<uint32_t>(particao, 8);
    colunas_ = ler<uint16_t>(particao, 32);
    if (ler<uint32_t>(particao, 120) != 1) throw std::runtime_error("NPU: the xclbin must have one PDI");
    const uint32_t pdi = ler<uint32_t>(particao, 124);
    pdi_ = recortar(particao, ler<uint32_t>(particao, pdi + 20), ler<uint32_t>(particao, pdi + 16));
    ler_kernels(secao(d, 2));
  }

  uuid get_uuid() const { return identidade_; }
  std::vector<kernel> get_kernels() const { return kernels_; }
  uint32_t max_opc() const { return max_opc_; }
  uint32_t colunas() const { return colunas_; }
  std::string_view pdi() const { return pdi_; }

private:
  std::shared_ptr<std::string> dados_;  ///< compartilhado entre cópias: `pdi_` aponta para dentro dele
  uuid identidade_{};
  uint32_t max_opc_ = 0, colunas_ = 0;
  std::string_view pdi_;
  std::vector<kernel> kernels_;

  static std::string_view secao(std::string_view d, uint32_t tipo) {
    using namespace amdxdna;
    const uint32_t quantidade = ler<uint32_t>(d, 0x1C0);
    for (uint32_t i = 0; i < quantidade; ++i) {
      const size_t base = 0x1C8 + size_t{40} * i;
      if (ler<uint32_t>(d, base) == tipo) return recortar(d, ler<uint64_t>(d, base + 24), ler<uint64_t>(d, base + 32));
    }
    throw std::runtime_error("NPU: the xclbin has no section " + std::to_string(tipo));
  }

  /** Valor de um atributo dentro de uma marca XML. */
  static std::string atributo(std::string_view marca, const std::string &nome) {
    const std::string chave = " " + nome + "=\"";
    const size_t i = marca.find(chave);
    if (i == std::string_view::npos) throw std::runtime_error("NPU: xclbin metadata without " + nome);
    const size_t ini = i + chave.size(), fim = marca.find('"', ini);
    if (fim == std::string_view::npos) throw std::runtime_error("NPU: malformed xclbin metadata");
    return std::string(marca.substr(ini, fim - ini));
  }

  void ler_kernels(std::string_view xml) {
    for (size_t i = xml.find("<kernel "); i != std::string_view::npos; i = xml.find("<kernel ", i + 1)) {
      const size_t fim = xml.find("</kernel>", i);
      if (fim == std::string_view::npos) throw std::runtime_error("NPU: malformed xclbin metadata");
      const std::string_view corpo = xml.substr(i, fim - i);
      kernel k;
      const std::string_view marca = corpo.substr(0, corpo.find('>'));
      k.nome = atributo(marca, "name");
      if (atributo(marca, "type") == "dpu") k.tipo = kernel::kernel_type::dpu;
      for (size_t a = corpo.find("<arg "); a != std::string_view::npos; a = corpo.find("<arg ", a + 1)) {
        const std::string_view m = corpo.substr(a, corpo.find("/>", a) - a);
        k.argumentos.push_back({std::stoul(atributo(m, "id"), nullptr, 0), std::stoul(atributo(m, "size"), nullptr, 0),
                                std::stoul(atributo(m, "offset"), nullptr, 0), atributo(m, "name"), atributo(m, "type")});
      }
      kernels_.push_back(std::move(k));
    }
  }
};

/** A NPU aberta. */
class device {
public:
  explicit device(unsigned indice) : interno_(std::make_shared<amdxdna::Dispositivo>()) { interno_->abrir(indice); }
  uuid register_xclbin(const xclbin &binario) {
    binarios_.insert_or_assign(binario.get_uuid(), binario);
    return binario.get_uuid();
  }
  const xclbin &registrado(const uuid &identidade) const { return binarios_.at(identidade); }
  const std::shared_ptr<amdxdna::Dispositivo> &interno() const { return interno_; }

  /** Pede o modo turbo ao driver.
   * @return int zero, ou o errno da recusa (EACCES e EPERM sem privilégio de administrador) */
  int pedir_turbo() const {
    uint64_t modo = 4;  // POWER_MODE_TURBO no primeiro byte
    amdxdna::Estado e{0, sizeof(modo), reinterpret_cast<uint64_t>(&modo)};
    return ::ioctl(interno_->fd, amdxdna::GRAVAR_ESTADO, &e) < 0 ? errno : 0;
  }

private:
  std::shared_ptr<amdxdna::Dispositivo> interno_;
  std::map<uuid, xclbin> binarios_;
};

/** Grupo de memória do argumento de instruções; os demais argumentos ficam no grupo zero. */
inline constexpr int GRUPO_INSTRUCOES = 1;

/** Buffer da NPU. O grupo de instruções sai do heap do dispositivo; os demais são memória comum, com cache na CPU. */
class bo {
public:
  enum class flags : uint32_t { normal = 0, cacheable = XCL_BO_FLAGS_CACHEABLE, host_only = 1u << 29 };
  bo(const device &d, size_t bytes, flags, int grupo) : bo(d, bytes, grupo) {}
  bo(const device &d, size_t bytes, uint32_t, int grupo) : bo(d, bytes, grupo) {}
  template<class T> T map() { return reinterpret_cast<T>(interno_->host); }
  size_t size() const { return interno_->bytes; }
  void sync(xclBOSyncDirection, size_t bytes, size_t deslocamento) {
    if (deslocamento > size() || size() - deslocamento < bytes) throw std::out_of_range("NPU: sync beyond the buffer");
    amdxdna::descarregar_cache(static_cast<const char *>(interno_->host) + deslocamento, bytes);
  }
  const std::shared_ptr<amdxdna::Buffer> &interno() const { return interno_; }

private:
  bo(const device &d, size_t bytes, int grupo)
      : interno_(std::make_shared<amdxdna::Buffer>(d.interno(),
            grupo == GRUPO_INSTRUCOES ? amdxdna::DISPOSITIVO : amdxdna::COMPARTILHADO, bytes)) {}
  std::shared_ptr<amdxdna::Buffer> interno_;
};

/** Contexto da NPU com o programa do `.xclbin` já configurado. */
class hw_context {
public:
  struct Interno {
    std::shared_ptr<amdxdna::Dispositivo> dispositivo;
    std::unique_ptr<amdxdna::Buffer> pdi;
    uint32_t handle = 0, syncobj = 0;
    std::vector<xclbin::kernel> kernels;
    ~Interno() {
      amdxdna::DestruirContexto d{handle, 0};
      if (handle) (void)::ioctl(dispositivo->fd, amdxdna::DESTRUIR_CONTEXTO, &d);
    }
  };

  using cfg_param_type = std::map<std::string, uint32_t>;
  hw_context(const device &d, const uuid &identidade, const cfg_param_type &parametros = {})
      : interno_(std::make_shared<Interno>()) {
    using namespace amdxdna;
    const xclbin &b = d.registrado(identidade);
    interno_->dispositivo = d.interno();
    interno_->kernels = b.get_kernels();
    const int fd = d.interno()->fd;
    std::array<uint32_t, 6> qos{};  // amdxdna_qos_info: gops, fps, largura de banda, latência, tempo de quadro e prioridade
    for (const auto &[nome, valor] : parametros) {
      if (nome != "gops") throw std::invalid_argument("NPU: unsupported QoS parameter " + nome);
      qos[0] = valor;
    }
    CriarContexto c{};
    c.qos = reinterpret_cast<uint64_t>(qos.data());
    c.max_opc = b.max_opc();
    c.nucleos = b.colunas() * 4u;  // quatro fileiras de núcleos na XDNA 2
    chamar(fd, CRIAR_CONTEXTO, &c, "create a context");
    interno_->handle = c.handle;
    interno_->syncobj = c.syncobj;
    interno_->pdi = std::make_unique<Buffer>(d.interno(), DISPOSITIVO, b.pdi().size());
    std::memcpy(interno_->pdi->host, b.pdi().data(), b.pdi().size());
    descarregar_cache(interno_->pdi->host, b.pdi().size());
    ConfigurarCU cu{};
    cu.quantidade = 1;
    cu.bo = interno_->pdi->handle;
    ConfigurarContexto p{c.handle, 0, reinterpret_cast<uint64_t>(&cu), sizeof(cu), 0};
    chamar(fd, CONFIGURAR_CONTEXTO, &p, "configure the program");
  }
  const std::shared_ptr<Interno> &interno() const { return interno_; }

private:
  std::shared_ptr<Interno> interno_;
};

/** Kernel aberto num contexto. */
class kernel {
public:
  kernel(const hw_context &contexto, const std::string &nome) : contexto_(contexto.interno()) {
    for (const auto &k : contexto_->kernels)
      if (k.get_name() == nome) { argumentos_ = k.get_args(); return; }
    throw std::invalid_argument("NPU: the xclbin has no kernel " + nome);
  }
  int group_id(int argumento) const { return argumento == 1 ? GRUPO_INSTRUCOES : 0; }
  const std::shared_ptr<hw_context::Interno> &contexto() const { return contexto_; }
  const std::vector<xclbin::arg> &argumentos() const { return argumentos_; }

private:
  std::shared_ptr<hw_context::Interno> contexto_;
  std::vector<xclbin::arg> argumentos_;
};

/** Uma execução do kernel: argumentos, submissão e espera. */
class run {
public:
  /** Comando que terminou sem COMPLETED. */
  class command_error : public std::runtime_error {
  public:
    command_error(ert_cmd_state estado, const std::string &mensagem) : std::runtime_error(mensagem), estado_(estado) {}
    ert_cmd_state get_command_state() const { return estado_; }
  private:
    ert_cmd_state estado_;
  };

  explicit run(const kernel &k)
      : contexto_(k.contexto()), argumentos_(k.argumentos()), buffers_(argumentos_.size()),
        pacote_(contexto_->dispositivo, amdxdna::COMANDO, 4096) {
    for (const auto &a : argumentos_) bytes_argumentos_ = std::max(bytes_argumentos_, a.deslocamento + a.bytes);
    bytes_argumentos_ = (bytes_argumentos_ + 3) & ~size_t{3};
    std::memset(pacote_.host, 0, 4096);
    cabecalho() = ERT_CMD_STATE_NEW;
  }

  void set_arg(int indice, uint64_t valor) { gravar(indice, &valor, sizeof(valor)); }
  void set_arg(int indice, uint32_t valor) { gravar(indice, &valor, sizeof(valor)); }
  void set_arg(int indice, const bo &buffer) {
    gravar(indice, &buffer.interno()->endereco, sizeof(uint64_t));
    buffers_.at(static_cast<size_t>(indice)) = buffer.interno();
  }

  /** Submete o comando ao driver. @throws std::system_error recusa do driver */
  void start() {
    std::vector<uint32_t> handles;
    for (const auto &b : buffers_) {
      if (!b) continue;
      if (!b->submetido) {
        amdxdna::descarregar_cache(b->host, b->bytes);
        b->submetido = true;
      }
      // O driver trava cada buffer do comando e recusa o mesmo buffer repetido.
      if (std::find(handles.begin(), handles.end(), b->handle) == handles.end()) handles.push_back(b->handle);
    }
    palavras()[1] = 1;  // máscara da CU 0
    const uint32_t palavras_carga = 1u + static_cast<uint32_t>(bytes_argumentos_ / 4);
    __atomic_store_n(&cabecalho(), uint32_t(ERT_CMD_STATE_NEW) | (palavras_carga << 12), __ATOMIC_RELEASE);
    amdxdna::Executar e{};
    e.contexto = contexto_->handle;
    e.comandos = pacote_.handle;
    e.argumentos = reinterpret_cast<uint64_t>(handles.data());
    e.n_comandos = 1;
    e.n_argumentos = static_cast<uint32_t>(handles.size());
    amdxdna::chamar(contexto_->dispositivo->fd, amdxdna::EXECUTAR, &e, "submit a command");
    seq_ = e.seq;
  }

  ert_cmd_state state() const {
    return static_cast<ert_cmd_state>(__atomic_load_n(static_cast<const uint32_t *>(pacote_.host), __ATOMIC_ACQUIRE) & 15u);
  }

  /** Espera o término.
   * @param prazo tempo máximo
   * @return std::cv_status timeout quando o comando segue em voo
   * @throws command_error comando terminado sem COMPLETED @throws std::system_error falha da espera */
  std::cv_status wait2(const std::chrono::milliseconds &prazo) const {
    timespec agora{};
    ::clock_gettime(CLOCK_MONOTONIC, &agora);
    const int64_t limite = int64_t(agora.tv_sec) * 1000000000 + agora.tv_nsec + prazo.count() * 1000000;
    amdxdna::EsperarLinhaTempo e{reinterpret_cast<uint64_t>(&contexto_->syncobj), reinterpret_cast<uint64_t>(&seq_), limite, 1,
                                 3u, 0, 0};  // esperar todos, inclusive o que ainda não foi submetido
    int r;
    do { r = ::ioctl(contexto_->dispositivo->fd, amdxdna::ESPERAR_LINHA_TEMPO, &e); } while (r < 0 && (errno == EINTR || errno == EAGAIN));
    if (r < 0) {
      if (errno == ETIME) return std::cv_status::timeout;
      throw std::system_error(errno, std::generic_category(), "NPU driver: wait for a command");
    }
    const auto estado = state();
    if (estado != ERT_CMD_STATE_COMPLETED)
      throw command_error(estado, "NPU: command ended in state " + std::to_string(int(estado)));
    return std::cv_status::no_timeout;
  }

private:
  std::shared_ptr<hw_context::Interno> contexto_;
  std::vector<xclbin::arg> argumentos_;
  std::vector<std::shared_ptr<amdxdna::Buffer>> buffers_;
  amdxdna::Buffer pacote_;
  size_t bytes_argumentos_ = 0;
  uint64_t seq_ = 0;

  uint32_t *palavras() { return static_cast<uint32_t *>(pacote_.host); }
  uint32_t &cabecalho() { return palavras()[0]; }
  void gravar(int indice, const void *valor, size_t bytes) {
    const auto &a = argumentos_.at(static_cast<size_t>(indice));
    if (a.bytes != bytes) throw std::invalid_argument("NPU: argument " + std::to_string(indice) + " with the wrong size");
    std::memcpy(static_cast<char *>(pacote_.host) + 8 + a.deslocamento, valor, bytes);
  }
};

} // namespace xrt
