/**
 * Observações HOST limitadas do prefill instrumentado, sem chamadas de dispositivo.
 * Responsabilidades: conservar identidade por bloco, transportar o contexto ao
 * trabalhador E3, conservar erro Win32 opcional e publicar envelopes somente após
 * a conclusão normal comprovada.
 * @package megakernel.prefill_grande
 * @llmdoc Paredes monotônicas medem chamadas HOST, não GPU ativa, DMA isolada ou
 *   duração device NPU. Não sincroniza, não aloca no registro e não imprime no
 *   caminho quente. Envelopes aninhados ou concorrentes não são parcelas somáveis.
 */
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace megakernel::prefill_grande {

/** @llmdoc Uma chamada observada; nomes e sentidos são literais de vida estática. */
struct RegistroHOSTPrefill {
    const char* fase = nullptr;
    const char* sentido = "nao_aplicavel";
    uint64_t inicio = 0, fim = 0, bytes = 0, comando = 0;
    int64_t retorno = 0;
    bool retornou = false, retornoPresente = false;
    uint32_t erroWin32 = 0;  ///< Código nativo capturado imediatamente após falha, sem interpretação.
    bool erroWin32Presente = false;  ///< Ausente em sucesso ou chamada que não consultou GetLastError.
};

/** @llmdoc Dono serial por chamada do executor; índices atômicos separam escritas do HOST e trabalhador. */
class TelemetriaHOSTPrefill final {
public:
    /** @llmdoc Registros por chamada de executar. No M8B a chamada é a linha inteira: com o argv de produção,
     *   R(N) = 12 + 20·⌊N/2048⌋ + 8·⌈N/2048⌉, e R(32768) = 460 cabe em 512. Acima disso o excesso é descartado e
     *   marcado (valido=0), sem derrubar a troca. */
    static constexpr size_t CAPACIDADE = 512;
private:
    std::array<RegistroHOSTPrefill, CAPACIDADE> registros_{};
    std::atomic<size_t> quantidade_{0};
    uint64_t requisicao_ = 0, bloco_ = 0;
    int64_t posicao_ = 0;
    uint32_t linhas_ = 0;
public:
    /** Reinicia somente antes da submissão do próximo bloco serial.
     * @param requisicao identidade real
     * @param posicao posição absoluta
     * @param linhas quantidade real
     * @return void
     * @llmdoc O proprietário reutiliza apenas depois do recibo MoE e join E3 normais.
     */
    void iniciar(uint64_t requisicao, int64_t posicao, uint32_t linhas) noexcept {
        requisicao_ = requisicao; posicao_ = posicao; linhas_ = linhas; ++bloco_;
        quantidade_.store(0, std::memory_order_relaxed);
    }
    /** Reserva uma posição exclusiva sem alocar nem esperar.
     * @param fase literal da fase
     * @param bytes bytes lógicos da chamada, zero quando não aplicável
     * @param sentido contrato do transporte
     * @param comando ordinal E3, zero fora de uma operação E3
     * @return registro exclusivo ou nulo com excesso contabilizado
     * @llmdoc Excesso marca a exportação como inválida (valido=0, descartados=N), nunca escreve fora do array.
     */
    RegistroHOSTPrefill* reservar(const char* fase, uint64_t bytes, const char* sentido, uint64_t comando) noexcept {
        const size_t indice = quantidade_.fetch_add(1, std::memory_order_relaxed);
        if (indice >= CAPACIDADE) return nullptr;
        auto& registro = registros_[indice];
        registro = {}; registro.fase = fase; registro.bytes = bytes;
        registro.sentido = sentido; registro.comando = comando;
        return &registro;
    }
    /** @llmdoc Rótulo `conclusao=` do caminho normal: retorno nativo com recibo MoE e join E3. */
    static constexpr const char* CONCLUSAO_NORMAL = "retorno_normal_MOE_e_join_E3";
    /** @llmdoc FALHA-E3-DPU: rótulo `conclusao=` da exportação feita no catch do executor, antes de qualquer retenção. */
    static constexpr const char* CONCLUSAO_EXCECAO = "excecao_sem_cerca";

    /** Publica os registros do bloco, sem interpretar device.
     * @param conclusao rótulo do resumo: CONCLUSAO_NORMAL no caminho cercado, CONCLUSAO_EXCECAO no catch do executor
     * @return void
     * @throws std::runtime_error só quando o canal stderr recusa a escrita (fprintf negativo ou fflush com erro)
     * @llmdoc Chamado pelo wrapper após retorno nativo com recibo MoE e join E3;
     *   não estabelece cerca. Nenhum retorno numérico de API vira sucesso implícito.
     *   Capacidade excedida ou registro incompleto não derrubam a troca: o resumo sai com valido=0 e as contagens
     *   descartados (reservas acima da capacidade, sem linha própria) e incompletos (fase ausente, chamada sem
     *   retorno ou fim antes do início). registros= continua sendo o total reservado na chamada.
     *   FALHA-E3-DPU: com CONCLUSAO_EXCECAO a exportação sai no catch do executor, sem cerca: a chamada que devolveu o
     *   erro aparece com chamada_retornou=1 e o código em retorno=; os envelopes abertos durante o desenrolar saem com
     *   chamada_retornou=0 e fim no instante do desenrolar (MedicaoHOSTPrefill). Só leitura do vetor do executor; nenhuma
     *   chamada HIP. Um registro que o trabalhador E3 ainda estivesse escrevendo pode sair com valores parciais.
     */
    void exportar(const char* conclusao = CONCLUSAO_NORMAL) const {
        const size_t quantidade = quantidade_.load(std::memory_order_relaxed);
        const size_t publicados = quantidade < CAPACIDADE ? quantidade : CAPACIDADE;
        const size_t descartados = quantidade - publicados;
        size_t incompletos = 0;
        bool canalFalhou = false;
        for (size_t indice = 0; indice < publicados; ++indice) {
            const auto& r = registros_[indice];
            if (!(r.fase && r.retornou && r.fim >= r.inicio)) ++incompletos;
            if (std::fprintf(stderr, "perfil_HOST_E3 fase=%s requisicao=%llu bloco=%llu p=%lld M=%u indice=%zu commandID=%llu inicio_HOST_ns=%llu fim_HOST_ns=%llu parede_HOST_ns=%llu bytes_logicos=%llu sentido=%s chamada_retornou=%u retorno_presente=%u retorno=%lld erro_Win32_presente=%u erro_Win32=%u escopo=parede_HOST_nao_GPU_ativa_nao_DMA_isolada_nao_NPU_device envelopes=aninhados_ou_concorrentes_nao_somar\n",
                r.fase ? r.fase : "absent", (unsigned long long)requisicao_, (unsigned long long)bloco_,
                (long long)posicao_, linhas_, indice, (unsigned long long)r.comando,
                (unsigned long long)r.inicio, (unsigned long long)r.fim,
                (unsigned long long)(r.fim >= r.inicio ? r.fim - r.inicio : 0),
                (unsigned long long)r.bytes, r.sentido, unsigned(r.retornou), unsigned(r.retornoPresente),
                (long long)r.retorno, unsigned(r.erroWin32Presente), unsigned(r.erroWin32)) < 0) canalFalhou = true;
        }
        const bool valida = !descartados && !incompletos;
        if (std::fprintf(stderr, "perfil_HOST_E3 resumo=1 requisicao=%llu bloco=%llu p=%lld M=%u registros=%zu capacidade=%zu publicados=%zu descartados=%zu incompletos=%zu valido=%u conclusao=%s cobertura=HOST_ligacao_Engram_E3_copias_logits ausentes=GPU_ativa_DMA_isolada_NPU_device\n",
            (unsigned long long)requisicao_, (unsigned long long)bloco_, (long long)posicao_, linhas_,
            quantidade, CAPACIDADE, publicados, descartados, incompletos, unsigned(valida), conclusao) < 0)
            canalFalhou = true;
        if (std::fflush(stderr)) canalFalhou = true;
        if (canalFalhou) throw std::runtime_error("HOST prefill telemetry: stderr channel rejected the write");
    }
};

/** @llmdoc Contexto por fio; o trabalhador recebe o ponteiro explicitamente na submissão existente. */
inline thread_local TelemetriaHOSTPrefill* telemetriaHOSTPrefillAtual = nullptr;
/** @llmdoc Ordinal do comando real no fio E3, sem atribuir comando à antecipação CPU. */
inline thread_local uint64_t comandoHOSTPrefillAtual = 0;

/** @llmdoc Instala/restaura o contexto sem adquirir recursos ou alterar cercas. */
class ContextoHOSTPrefill final {
    TelemetriaHOSTPrefill* anterior_;
    uint64_t comandoAnterior_;
public:
    /** Instala o contexto no fio corrente.
     * @param atual dono vivo até a conclusão normal ou retenção fatal existente
     * @param comando ordinal E3 real ou zero no despachante
     * @return contexto lexical
     * @llmdoc Ponteiro nulo preserva o caminho desligado sem ler relógios.
     */
    explicit ContextoHOSTPrefill(TelemetriaHOSTPrefill* atual, uint64_t comando = 0) noexcept
        : anterior_(telemetriaHOSTPrefillAtual), comandoAnterior_(comandoHOSTPrefillAtual) {
        telemetriaHOSTPrefillAtual = atual; comandoHOSTPrefillAtual = comando;
    }
    /** Restaura o contexto do chamador.
     * @return void
     * @llmdoc Não exporta em unwind nem usa saída do processo como fence.
     */
    ~ContextoHOSTPrefill() {
        telemetriaHOSTPrefillAtual = anterior_; comandoHOSTPrefillAtual = comandoAnterior_;
    }
    ContextoHOSTPrefill(const ContextoHOSTPrefill&) = delete;
    ContextoHOSTPrefill& operator=(const ContextoHOSTPrefill&) = delete;
};

/** @llmdoc Envelope sem throw; chamada que lançou conserva retornou=false. */
class MedicaoHOSTPrefill final {
    RegistroHOSTPrefill* registro_ = nullptr;
    /** Obtém instante monotônico HOST, sem converter relógios de dispositivo.
     * @return uint64_t nanossegundos do relógio HOST
     * @llmdoc Não fornece correlação temporal com HIP, XRT ou o auxiliar CPU.
     */
    static uint64_t agora() noexcept {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }
public:
    /** Abre envelope somente com o opt-in instalado.
     * @param fase literal estático
     * @param bytes quantidade lógica da chamada
     * @param sentido contrato do transporte
     * @return envelope lexical
     * @llmdoc Não aloca nem imprime; índice exclusivo permite HOST e trabalhador concorrentes.
     */
    explicit MedicaoHOSTPrefill(const char* fase, uint64_t bytes = 0,
                               const char* sentido = "nao_aplicavel") noexcept {
        if (telemetriaHOSTPrefillAtual) {
            registro_ = telemetriaHOSTPrefillAtual->reservar(fase, bytes, sentido, comandoHOSTPrefillAtual);
            if (registro_) registro_->inicio = agora();
        }
    }
    /** Fecha chamada que retornou normalmente.
     * @return void
     * @llmdoc Retorno normal não aprova código HIP/ERT; o contrato original o valida.
     */
    void concluir() noexcept {
        if (registro_) { registro_->fim = agora(); registro_->retornou = true; }
    }
    /** Conserva o retorno nativo sem reinterpretar códigos ou estados.
     * @param retorno valor integral ou enum retornado pela chamada
     * @return void
     * @llmdoc Campo retorno_presente distingue void de código zero real.
     */
    void registrar_retorno(int64_t retorno) noexcept {
        if (registro_) { registro_->retorno = retorno; registro_->retornoPresente = true; }
    }
    /** Conserva o erro Win32 opcional já capturado pelo chamador.
     * @param erro código devolvido por GetLastError imediatamente após a falha nativa
     * @return void
     * @throws Não lança.
     * @llmdoc Não consulta APIs, não interpreta o código nem transforma falha consultiva
     *   em exceção. Presença distingue ausência de consulta de um código zero real.
     */
    void registrar_erro_Win32(uint32_t erro) noexcept {
        if (registro_) { registro_->erroWin32 = erro; registro_->erroWin32Presente = true; }
    }
    /** Fecha envelope incompleto durante unwind sem publicar dados.
     * @return void
     * @llmdoc Só o wrapper no caminho normal exporta; falha conserva sua causa original.
     */
    ~MedicaoHOSTPrefill() {
        if (registro_ && !registro_->fim) registro_->fim = agora();
    }
    MedicaoHOSTPrefill(const MedicaoHOSTPrefill&) = delete;
    MedicaoHOSTPrefill& operator=(const MedicaoHOSTPrefill&) = delete;
};

/** Mede uma chamada existente uma única vez, preservando retorno e exceções.
 * @tparam Chamada tipo do callable síncrono
 * @param fase literal estático
 * @param chamada operação original
 * @param bytes bytes lógicos efetivamente solicitados
 * @param sentido contrato do transporte
 * @return retorno original, inclusive void
 * @throws exceção original da operação
 * @llmdoc Sem contexto, chama diretamente sem relógio. Não muda ordem, stream,
 *   fences ou aritmética; retorna códigos para as mesmas validações originais.
 */
template<class Chamada>
auto medir_HOST_prefill(const char* fase, Chamada&& chamada, uint64_t bytes = 0,
                       const char* sentido = "nao_aplicavel") -> std::invoke_result_t<Chamada> {
    if (!telemetriaHOSTPrefillAtual) return std::forward<Chamada>(chamada)();
    MedicaoHOSTPrefill medicao(fase, bytes, sentido);
    if constexpr (std::is_void_v<std::invoke_result_t<Chamada>>) {
        std::forward<Chamada>(chamada)(); medicao.concluir();
    } else {
        auto retorno = std::forward<Chamada>(chamada)();
        if constexpr (std::is_integral_v<decltype(retorno)> || std::is_enum_v<decltype(retorno)>)
            medicao.registrar_retorno(static_cast<int64_t>(retorno));
        medicao.concluir();
        return retorno;
    }
}
}  // namespace megakernel::prefill_grande
