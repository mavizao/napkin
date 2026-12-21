/**
 * Antecipação limitada dos IDs n-gram de um bloco conhecido de prefill (Windows e POSIX/Linux).
 *
 * Responsabilidades:
 * - reutilizar engram::ids_ngram, sem duplicar o hash do modelo;
 * - manter somente um pedido, no chamador ou em worker com afinidade explícita;
 * - limitar tokens por fatia, prazo e intervalo ocioso entre fatias;
 * - conferir a identidade completa antes de entregar IDs ao consumidor síncrono;
 * - registrar parede, tempo de CPU e ciclos/ns da thread sem inferir potência ou tempo de GPU.
 * @package megakernel.native.gfx1151.soma_cpu
 * @llmdoc Consumido pelo prefill grande F2. Os modos serial no chamador e worker
 *   antecipado reutilizam o mesmo cálculo. Nunca acessa HIP, o diretório LRU, os
 *   shards ou o nível quente no auxiliar. O consumidor continua dono exclusivo da
 *   resolução e da publicação, com a GPU parada. Não especula decode.
 */
#pragma once
#if !defined(_WIN32)
#include <pthread.h>
#include <sched.h>
#include <time.h>
#endif
#include "../engram/engram_sincrono.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

namespace megakernel::soma_cpu {

constexpr uint32_t MAXIMO_TOKENS_ANTECIPACAO=32768;

/** @llmdoc Escolha explícita; serial não cria thread nem muda a afinidade do chamador. */
enum class ModoCalculoNgram { SERIAL_CHAMADOR, WORKER_ANTECIPADO };

/** Orçamento explícito; não altera plano, prioridade, driver ou configuração global. */
struct OrcamentoAntecipacaoNgram {
    uint32_t processador_logico=0;
    uint32_t tokens_por_fatia=0;
    std::chrono::nanoseconds prazo_total{};       ///< 0 = sem limite fatal (recomendado sob carga de desktop)
    std::chrono::nanoseconds pausa_entre_fatias{};
    bool fixar_afinidade=false;                   ///< falso = escalonador livre do SO (evita starvation em core único)
};

/** Identidade completa do futuro bloco; todo o conteúdo precisa ser conhecido. */
struct PedidoAntecipacaoNgram {
    uint64_t requisicao=0;
    int64_t posicao=0;
    uint32_t quantidade=0;
    std::vector<int64_t> tokens;
    std::array<int64_t,2> contexto{};
};

/**
 * Contadores exclusivos da CPU, não atribuíveis a outros domínios.
 * @llmdoc Instantes são steady_clock em ns, comparáveis somente no mesmo processo;
 *   início/fim delimitam a execução, incluindo pausas e contadores, não uma soma
 *   de trabalho útil. Espera inclui adquirir o mutex. Pronto indica o estado sob
 *   esse mutex, não a ausência de custo. Não provam overlap com GPU nem ganho.
 */
struct TelemetriaAntecipacaoNgram {
    uint64_t preparo_dono_ns=0;
    uint64_t fila_ns=0;
    uint64_t calculo_parede_ns=0;
    uint64_t pausas_parede_ns=0;
    uint64_t total_parede_ns=0;
    uint64_t CPU_100ns=0;
    uint64_t ciclos_CPU=0;
    uint32_t fatias=0;
    uint32_t tokens_calculados=0;
    ModoCalculoNgram modo=ModoCalculoNgram::WORKER_ANTECIPADO;
    uint64_t envio_instante_ns=0;
    uint64_t inicio_calculo_instante_ns=0;
    uint64_t fim_calculo_instante_ns=0;
    uint64_t entrada_consumo_instante_ns=0;
    uint64_t espera_consumo_ns=0;
    bool pronto_ao_consumir=false;
};

/** Pacote limitado a 32768 × 16 IDs; slots e estado mutável não fazem parte dele. */
struct ResultadoAntecipacaoNgram {
    PedidoAntecipacaoNgram pedido;
    std::vector<int64_t> ids;
    TelemetriaAntecipacaoNgram telemetria;
};

/** Recibo explícito da drenagem; erro do worker não substitui a exceção do chamador. */
struct DrenagemAntecipacaoNgram {
    bool havia_pedido=false;
    bool resultado_descartado=false;
    std::exception_ptr erro_pedido;
};

/** Uma única antecipação em voo; métodos de controle chamados pelo mesmo dono. */
class AntecipacaoNgram {
    using Relogio=std::chrono::steady_clock;
    engram::ConstantesPLE constantes_;
    int64_t EOS_;
    OrcamentoAntecipacaoNgram orcamento_;
    ModoCalculoNgram modo_;
    std::mutex mutex_;
    std::condition_variable sinal_;
    std::thread fio_;
    bool iniciou_=false, ocupado_=false, pronto_=false, expirou_=false;
    uint32_t concluidos_worker_=0;
    std::atomic<bool> parar_{false}, cancelar_{false};
    std::unique_ptr<ResultadoAntecipacaoNgram> pacote_;
    std::exception_ptr erro_inicio_, erro_pedido_;
    Relogio::time_point enviado_;

    /**
     * Converte um intervalo monotônico sem atribuir trabalho à GPU.
     * @param intervalo diferença entre dois instantes
     * @return uint64_t nanossegundos de parede
     * @llmdoc Chamado apenas com intervalos não negativos do mesmo relógio.
     */
    static uint64_t nanossegundos(Relogio::duration intervalo) {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(intervalo).count());
    }

#if defined(_WIN32)
    /**
     * Lê o contador inteiro do FILETIME.
     * @param tempo valor devolvido pelo Windows
     * @return uint64_t unidades de 100 ns
     * @llmdoc Os nomes FILETIME e seus campos pertencem ao contrato do Windows.
     */
    static uint64_t inteiro_tempo(const FILETIME& tempo) {
        return (uint64_t(tempo.dwHighDateTime)<<32)|tempo.dwLowDateTime;
    }
#endif

    /**
     * Lê tempo de CPU e ciclos (Windows) ou nanossegundos de CPU (POSIX) da thread atual.
     * @param CPU_100ns saída, soma de tempo de usuário e de kernel em unidades de 100 ns
     * @param ciclos saída, ciclos contabilizados pelo Windows ou ns de CPU no POSIX
     * @return void
     * @throws std::runtime_error se qualquer contador falhar
     * @llmdoc Não estima GHz, energia ou potência a partir destes contadores.
     */
    static void ler_contadores(uint64_t& CPU_100ns,uint64_t& ciclos) {
#if defined(_WIN32)
        FILETIME criacao{},fim{},kernel{},usuario{};
        ULONG64 contagem=0;
        if(!GetThreadTimes(GetCurrentThread(),&criacao,&fim,&kernel,&usuario) ||
           !QueryThreadCycleTime(GetCurrentThread(),&contagem))
            throw std::runtime_error("n-gram lookahead: thread counters unavailable");
        CPU_100ns=inteiro_tempo(kernel)+inteiro_tempo(usuario);
        ciclos=uint64_t(contagem);
#else
        timespec ts{};
        if(::clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)!=0)
            throw std::runtime_error("n-gram lookahead: clock_gettime(CLOCK_THREAD_CPUTIME_ID) unavailable");
        const uint64_t ns=uint64_t(ts.tv_sec)*1000000000ull+uint64_t(ts.tv_nsec);
        CPU_100ns=ns/100ull;
        ciclos=ns;
#endif
    }

    /**
     * Confere forma e posição antes de enfileirar.
     * @param pedido futuro bloco conhecido
     * @return void
     * @throws std::runtime_error para quantidade, posição ou tokens inválidos
     * @llmdoc B1 somente. A identidade inclui os dois tokens anteriores ao bloco.
     */
    static void validar_pedido(const PedidoAntecipacaoNgram& pedido) {
        if(!pedido.quantidade || pedido.quantidade>MAXIMO_TOKENS_ANTECIPACAO ||
           pedido.tokens.size()!=pedido.quantidade || pedido.posicao<0 ||
           pedido.posicao>std::numeric_limits<int64_t>::max()-pedido.quantidade)
            throw std::runtime_error("n-gram lookahead: invalid shape or position");
        if(pedido.contexto[0]<0 || pedido.contexto[1]<0)
            throw std::runtime_error("n-gram lookahead: negative context");
        for(uint32_t j=0;j<pedido.quantidade;++j)
            if(pedido.tokens[j]<0) throw std::runtime_error("n-gram lookahead: negative token");
    }

    /**
     * Confere cancelamento explícito e informa se o orçamento cooperativo expirou.
     * @return bool verdadeiro se o orçamento de tempo expirou (sinalizando fallback inline no chamador)
     * @throws std::runtime_error apenas se o pedido foi explicitamente cancelado
     * @llmdoc Nunca lança exceção fatal por timeout de relógio: se `prazo_total > 0` vencer sob carga de desktop,
     *   o worker devolve o progresso parcial e `obter()` completa os tokens restantes inline com `δ = 0`.
     */
    bool prazo_excedido_ou_cancelado() const {
        if(parar_.load() || cancelar_.load())
            throw std::runtime_error("n-gram lookahead: request cancelled");
        if(orcamento_.prazo_total.count()>0 && Relogio::now()-enviado_>=orcamento_.prazo_total)
            return true;
        return false;
    }

    /**
     * Calcula um trecho de IDs preservando o contexto exato de 2 tokens em qualquer ponto de corte.
     * @param pedido bloco de entrada
     * @param ids vetor de saída já dimensionado (`quantidade * CABECAS`)
     * @param inicio primeiro token a calcular
     * @param quantidade quantidade de tokens da fatia
     * @return void
     * @llmdoc Compartilhado pelo worker e pelo fallback inline em `obter()`, garantindo bits idênticos (`δ = 0`).
     */
    void calcular_fatia_inline(const PedidoAntecipacaoNgram& pedido,std::vector<int64_t>& ids,
                               uint32_t inicio,uint32_t quantidade) const {
        const std::array<int32_t,2> inicios{0,int32_t(quantidade)};
        const std::array<int64_t,2> contexto{
            inicio>=2 ? pedido.tokens[inicio-2] : inicio==1 ? pedido.contexto[1] : pedido.contexto[0],
            inicio ? pedido.tokens[inicio-1] : pedido.contexto[1]};
        engram::ids_ngram(constantes_,pedido.tokens.data()+inicio,quantidade,inicios.data(),1,
                         contexto.data(),EOS_,ids.data()+size_t(inicio)*engram::CABECAS);
    }

    /**
     * Calcula somente IDs, preservando o contexto exato a cada recorte e cedendo ao fallback inline se o prazo vencer.
     * @param resultado pacote privado da thread auxiliar
     * @return void
     * @throws std::runtime_error para cancelamento explícito ou falha do hash
     * @llmdoc A fatia reutiliza o hash original com o contexto derivado do próprio
     *   pedido, inclusive EOS. Não lê tabelas grandes nem altera o LRU.
     */
    void calcular(ResultadoAntecipacaoNgram& resultado) {
        auto& medicao=resultado.telemetria;
        medicao.fila_ns=nanossegundos(Relogio::now()-enviado_);
        medicao.inicio_calculo_instante_ns=nanossegundos(Relogio::now().time_since_epoch());
        uint64_t CPU_inicio=0,ciclos_inicio=0;
        ler_contadores(CPU_inicio,ciclos_inicio);
        const auto& pedido=resultado.pedido;
        uint32_t inicio=0;
        bool expirou=false;
        for(;inicio<pedido.quantidade;) {
            if(prazo_excedido_ou_cancelado()) { expirou=true; break; }
            const uint32_t quantidade=std::min(orcamento_.tokens_por_fatia,pedido.quantidade-inicio);
            const auto antes=Relogio::now();
            calcular_fatia_inline(pedido,resultado.ids,inicio,quantidade);
            medicao.calculo_parede_ns+=nanossegundos(Relogio::now()-antes);
            ++medicao.fatias;medicao.tokens_calculados+=quantidade;
            inicio+=quantidade;
            if(inicio<pedido.quantidade && prazo_excedido_ou_cancelado()) { expirou=true; break; }
            if(inicio<pedido.quantidade && orcamento_.pausa_entre_fatias.count()) {
                const auto antes_pausa=Relogio::now();
                std::unique_lock<std::mutex> guarda(mutex_);
                const auto ate=orcamento_.prazo_total.count()>0
                    ? std::min(antes_pausa+orcamento_.pausa_entre_fatias,enviado_+orcamento_.prazo_total)
                    : (antes_pausa+orcamento_.pausa_entre_fatias);
                sinal_.wait_until(guarda,ate,[this] {
                    return parar_.load() || cancelar_.load();
                });
                medicao.pausas_parede_ns+=nanossegundos(Relogio::now()-antes_pausa);
            }
        }
        medicao.fim_calculo_instante_ns=nanossegundos(Relogio::now().time_since_epoch());
        uint64_t CPU_fim=0,ciclos_fim=0;
        ler_contadores(CPU_fim,ciclos_fim);
        medicao.CPU_100ns=CPU_fim-CPU_inicio;medicao.ciclos_CPU=ciclos_fim-ciclos_inicio;
        medicao.total_parede_ns=nanossegundos(Relogio::now()-enviado_);
        concluidos_worker_=inicio;
        expirou_=expirou;
    }

    /**
     * Executa a thread worker com afinidade best-effort (sem falhar por máscara de CPU sob carga de desktop).
     * @return void
     * @llmdoc Se `fixar_afinidade` for falso (padrão) ou o SO recusar o core pedido, a thread roda livre no
     *   escalonador do SO sem derrubar o prefill. Entre pedidos dorme em condition_variable.
     */
    void executar() noexcept {
        if(orcamento_.fixar_afinidade) {
#if defined(_WIN32)
            DWORD_PTR mascara_processo=0,mascara_sistema=0;
            if(orcamento_.processador_logico<sizeof(DWORD_PTR)*8 &&
               GetProcessAffinityMask(GetCurrentProcess(),&mascara_processo,&mascara_sistema)) {
                const DWORD_PTR mascara=DWORD_PTR(1)<<orcamento_.processador_logico;
                if(mascara_processo&mascara) (void)SetThreadAffinityMask(GetCurrentThread(),mascara);
            }
#else
            cpu_set_t mascara_processo{};
            CPU_ZERO(&mascara_processo);
            if(orcamento_.processador_logico<CPU_SETSIZE &&
               ::sched_getaffinity(0,sizeof(mascara_processo),&mascara_processo)==0 &&
               CPU_ISSET(int(orcamento_.processador_logico),&mascara_processo)) {
                cpu_set_t mascara{};
                CPU_ZERO(&mascara);
                CPU_SET(int(orcamento_.processador_logico),&mascara);
                (void)::pthread_setaffinity_np(::pthread_self(),sizeof(mascara),&mascara);
            }
#endif
        }
        std::unique_lock<std::mutex> guarda(mutex_);
        iniciou_=true;sinal_.notify_all();
        while(!parar_.load()) {
            sinal_.wait(guarda,[this] { return parar_.load() || (ocupado_ && !pronto_); });
            if(parar_.load()) break;
            guarda.unlock();
            std::exception_ptr erro;
            try { calcular(*pacote_); } catch(...) { erro=std::current_exception(); }
            guarda.lock();erro_pedido_=erro;pronto_=true;sinal_.notify_all();
        }
    }

public:
    /**
     * Conserva a construção existente do worker para consumidores já integrados.
     * @param constantes constantes imutáveis do hash canônico
     * @param EOS token que interrompe o n-grama
     * @param orcamento afinidade e limites explícitos
     * @throws std::runtime_error contrato inválido ou afinidade recusada
     * @throws std::system_error criação ou sincronização da thread recusada
     * @llmdoc Compatibilidade de fonte; a bancada comparativa deve usar o modo explícito.
     */
    AntecipacaoNgram(const engram::ConstantesPLE& constantes,int64_t EOS,
                    const OrcamentoAntecipacaoNgram& orcamento)
        :AntecipacaoNgram(constantes,EOS,orcamento,ModoCalculoNgram::WORKER_ANTECIPADO) {}

    /**
     * Seleciona cálculo no chamador ou worker, sem trocar hash ou limites.
     * @param constantes cópia das constantes imutáveis da tabela já aberta
     * @param EOS token que interrompe o n-grama
     * @param orcamento tamanho da fatia, prazo e pausa; afinidade exclusiva do worker
     * @param modo estratégia explícita de execução do mesmo pedido
     * @throws std::runtime_error contrato inválido, modo desconhecido ou afinidade recusada
     * @throws std::system_error se a thread não puder ser criada
     * @llmdoc Serial calcula em submeter, sem thread extra nem alteração da afinidade
     *   do chamador. Mantém um pacote, erro retirado por obter, prazo cooperativo e
     *   drenagem. Não existe fallback de worker para serial.
     */
    AntecipacaoNgram(const engram::ConstantesPLE& constantes,int64_t EOS,
                    const OrcamentoAntecipacaoNgram& orcamento,ModoCalculoNgram modo)
        :constantes_(constantes),EOS_(EOS),orcamento_(orcamento),modo_(modo) {
        if(modo!=ModoCalculoNgram::SERIAL_CHAMADOR && modo!=ModoCalculoNgram::WORKER_ANTECIPADO)
            throw std::runtime_error("n-gram lookahead: unknown mode");
        if(EOS<0 || !orcamento.tokens_por_fatia || orcamento.tokens_por_fatia>engram::TOKENS_PASSO_MAX ||
           orcamento.prazo_total.count()<0 || orcamento.pausa_entre_fatias.count()<0 ||
           (orcamento.prazo_total.count()>0 && orcamento.pausa_entre_fatias>orcamento.prazo_total))
            throw std::runtime_error("n-gram lookahead: invalid budget");
        for(uint32_t c=0;c<engram::CABECAS;++c)
            if(constantes.tamanhos[c]<=0 || constantes.deslocamentos[c]<0 ||
               constantes.deslocamentos[c]>std::numeric_limits<int64_t>::max()-constantes.tamanhos[c])
                throw std::runtime_error("n-gram lookahead: invalid constants");
        if(modo_==ModoCalculoNgram::SERIAL_CHAMADOR) return;
        try {
            fio_=std::thread(&AntecipacaoNgram::executar,this);
            std::unique_lock<std::mutex> guarda(mutex_);
            sinal_.wait(guarda,[this] { return iniciou_; });
        } catch(...) {
            if(fio_.joinable()) fio_.join();
            modo_=ModoCalculoNgram::SERIAL_CHAMADOR;
        }
    }

    /**
     * Cancela e junta a única thread, sem operação de GPU.
     * @llmdoc Não aborta processo nem benchmark. O hash indivisível termina antes
     *   do join; o prazo não é um mecanismo de interrupção do sistema operacional.
     */
    ~AntecipacaoNgram() {
        parar_.store(true);sinal_.notify_all();
        if(fio_.joinable()) fio_.join();
    }
    AntecipacaoNgram(const AntecipacaoNgram&)=delete;
    AntecipacaoNgram& operator=(const AntecipacaoNgram&)=delete;

    /**
     * Submete um bloco conhecido, calculando inline somente no modo serial.
     * @param pedido identidade e tokens completos
     * @return void
     * @throws std::runtime_error se já há trabalho/resultado ou a forma é inválida
     * @throws std::bad_alloc se o único pacote não puder ser alocado
     * @llmdoc Não há fila ilimitada ou substituição silenciosa. O próximo pedido
     *   só é aceito depois de retirar o resultado ou sua falha. A admissão aloca e
     *   copia no dono: preparo_dono_ns registra esse custo antes da fila; não está
     *   incluído no prazo cooperativo nem em total_parede_ns da thread auxiliar.
     */
    void submeter(const PedidoAntecipacaoNgram& pedido) {
        const auto inicio_preparo=Relogio::now();
        validar_pedido(pedido);
        std::unique_lock<std::mutex> guarda(mutex_);
        if(ocupado_) throw std::runtime_error("n-gram lookahead: single packet still busy");
        auto pacote=std::make_unique<ResultadoAntecipacaoNgram>();pacote->pedido=pedido;
        pacote->ids.resize(size_t(pedido.quantidade)*engram::CABECAS);
        pacote_=std::move(pacote);erro_pedido_=nullptr;cancelar_.store(false);
        ocupado_=true;pronto_=false;enviado_=Relogio::now();
        pacote_->telemetria.preparo_dono_ns=nanossegundos(enviado_-inicio_preparo);
        pacote_->telemetria.modo=modo_;
        pacote_->telemetria.envio_instante_ns=nanossegundos(enviado_.time_since_epoch());
        if(modo_==ModoCalculoNgram::SERIAL_CHAMADOR) {
            guarda.unlock();
            std::exception_ptr erro;
            try { calcular(*pacote_); } catch(...) { erro=std::current_exception(); }
            guarda.lock();erro_pedido_=erro;pronto_=true;
        }
        sinal_.notify_all();
    }

    /**
     * Solicita cancelamento cooperativo do pedido atual.
     * @return void
     * @throws std::runtime_error se não há pedido
     * @llmdoc O dono ainda retira a falha por obter; não reutiliza o pacote vivo.
     */
    void cancelar() {
        std::lock_guard<std::mutex> guarda(mutex_);
        if(!ocupado_) throw std::runtime_error("n-gram lookahead: cancellation without request");
        cancelar_.store(true);sinal_.notify_all();
    }

    /**
     * Cancela e libera o pacote atual sem depender da identidade de entrada.
     * @return DrenagemAntecipacaoNgram recibo com descarte ou erro original do worker
     * @throws std::system_error se o mutex ou a espera do sistema falharem
     * @llmdoc Idempotente: ocioso retorna havia_pedido=false, sem erro nem descarte.
     *   A espera libera o mutex, deixando o worker terminar e publicar pronto_.
     *   Não relança erro_pedido: o handler do chamador registra o recibo e preserva
     *   sua própria exceção. Falhas da sincronização ainda exigem tratamento separado.
     *   Depois do retorno normal não resta pacote, erro ou cancelamento pendente.
     */
    [[nodiscard]] DrenagemAntecipacaoNgram cancelar_e_drenar() {
        std::unique_lock<std::mutex> guarda(mutex_);
        DrenagemAntecipacaoNgram recibo;
        if(!ocupado_) return recibo;
        recibo.havia_pedido=true;
        cancelar_.store(true);sinal_.notify_all();
        sinal_.wait(guarda,[this] { return pronto_; });
        recibo.erro_pedido=erro_pedido_;
        recibo.resultado_descartado=!erro_pedido_;
        pacote_.reset();erro_pedido_=nullptr;
        ocupado_=false;pronto_=false;cancelar_.store(false);
        return recibo;
    }

    /**
     * Retira IDs apenas para a identidade exata que será consumida.
     * @param esperado bloco corrente validado pelo integrador
     * @return std::unique_ptr<ResultadoAntecipacaoNgram> pacote exclusivo do dono
     * @throws std::runtime_error se não há pedido, a identidade diverge ou houve cancelamento/prazo
     * @llmdoc Espera passiva, limitada pelo orçamento cooperativo do pedido.
     *   Divergência libera o pacote e falha explicitamente, nunca retorna IDs velhos.
     */
    std::unique_ptr<ResultadoAntecipacaoNgram> obter(const PedidoAntecipacaoNgram& esperado) {
        validar_pedido(esperado);
        const auto entrada_consumo=Relogio::now();
        std::unique_lock<std::mutex> guarda(mutex_);
        if(!ocupado_) throw std::runtime_error("n-gram lookahead: consumption without request");
        const bool pronto_ao_consumir=pronto_;
        sinal_.wait(guarda,[this] { return pronto_; });
        const auto fim_espera=Relogio::now();
        auto resultado=std::move(pacote_);auto erro=erro_pedido_;
        const bool expirou=expirou_;
        const uint32_t concluidos=concluidos_worker_;
        ocupado_=false;pronto_=false;expirou_=false;concluidos_worker_=0;erro_pedido_=nullptr;
        guarda.unlock();
        if(erro) std::rethrow_exception(erro);
        if(cancelar_.load()) throw std::runtime_error("n-gram lookahead: request cancelled");
        const auto& pedido=resultado->pedido;
        if(pedido.requisicao!=esperado.requisicao || pedido.posicao!=esperado.posicao ||
           pedido.quantidade!=esperado.quantidade || pedido.contexto!=esperado.contexto ||
           !std::equal(pedido.tokens.begin(),pedido.tokens.begin()+pedido.quantidade,esperado.tokens.begin()))
            throw std::runtime_error("n-gram lookahead: block identity mismatch");
        if(expirou && concluidos<pedido.quantidade) {
            // Fallback inline seguro: completa os tokens restantes no chamador com os mesmos bits (δ = 0).
            const auto antes_fb=Relogio::now();
            calcular_fatia_inline(pedido,resultado->ids,concluidos,pedido.quantidade-concluidos);
            resultado->telemetria.calculo_parede_ns+=nanossegundos(Relogio::now()-antes_fb);
            resultado->telemetria.tokens_calculados=pedido.quantidade;
            ++resultado->telemetria.fatias;
        }
        resultado->telemetria.entrada_consumo_instante_ns=nanossegundos(entrada_consumo.time_since_epoch());
        resultado->telemetria.espera_consumo_ns=nanossegundos(fim_espera-entrada_consumo);
        resultado->telemetria.pronto_ao_consumir=pronto_ao_consumir;
        return resultado;
    }
};

}  // namespace megakernel::soma_cpu
