/**
 * Antecipação limitada dos IDs n-gram de um bloco conhecido de prefill no Windows.
 *
 * Responsabilidades:
 * - reutilizar engram::ids_ngram, sem duplicar o hash do modelo;
 * - manter somente um pedido, no chamador ou em worker com afinidade explícita;
 * - limitar tokens por fatia, prazo e intervalo ocioso entre fatias;
 * - conferir a identidade completa antes de entregar IDs ao consumidor síncrono;
 * - registrar parede, tempo de CPU e ciclos da thread sem inferir potência ou tempo de GPU.
 * @package megakernel.native.gfx1151.soma_cpu
 * @llmdoc Consumido pelo prefill grande F2. Os modos serial no chamador e worker
 *   antecipado reutilizam o mesmo cálculo. Nunca acessa HIP, o diretório LRU, os
 *   shards ou o nível quente no auxiliar. O consumidor continua dono exclusivo da
 *   resolução e da publicação, com a GPU parada. Não especula decode.
 */
#pragma once
#if !defined(_WIN32)
#error "antecipacao_ngram exige Windows nativo"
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
    std::chrono::nanoseconds prazo_total{};
    std::chrono::nanoseconds pausa_entre_fatias{};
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
    bool iniciou_=false, ocupado_=false, pronto_=false;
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

    /**
     * Lê o contador inteiro do FILETIME.
     * @param tempo valor devolvido pelo Windows
     * @return uint64_t unidades de 100 ns
     * @llmdoc Os nomes FILETIME e seus campos pertencem ao contrato do Windows.
     */
    static uint64_t inteiro_tempo(const FILETIME& tempo) {
        return (uint64_t(tempo.dwHighDateTime)<<32)|tempo.dwLowDateTime;
    }

    /**
     * Lê tempo de CPU e ciclos da thread atual.
     * @param CPU_100ns saída, soma de tempo de usuário e de kernel
     * @param ciclos saída, ciclos contabilizados pelo Windows
     * @return void
     * @throws std::runtime_error se qualquer contador falhar
     * @llmdoc Não estima GHz, energia ou potência a partir destes contadores.
     */
    static void ler_contadores(uint64_t& CPU_100ns,uint64_t& ciclos) {
        FILETIME criacao{},fim{},kernel{},usuario{};
        ULONG64 contagem=0;
        if(!GetThreadTimes(GetCurrentThread(),&criacao,&fim,&kernel,&usuario) ||
           !QueryThreadCycleTime(GetCurrentThread(),&contagem))
            throw std::runtime_error("antecipação n-gram: contadores da thread indisponíveis");
        CPU_100ns=inteiro_tempo(kernel)+inteiro_tempo(usuario);
        ciclos=uint64_t(contagem);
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
            throw std::runtime_error("antecipação n-gram: forma ou posição inválida");
        if(pedido.contexto[0]<0 || pedido.contexto[1]<0)
            throw std::runtime_error("antecipação n-gram: contexto negativo");
        for(uint32_t j=0;j<pedido.quantidade;++j)
            if(pedido.tokens[j]<0) throw std::runtime_error("antecipação n-gram: token negativo");
    }

    /**
     * Confere cancelamento e prazo entre fatias de trabalho.
     * @return void
     * @throws std::runtime_error se o pedido foi cancelado ou expirou
     * @llmdoc O prazo é cooperativo: uma chamada indivisível a ids_ngram pode passar
     *   do limite; isso é detectado antes de publicar, nunca declarado preempção dura.
     */
    void conferir_orcamento() const {
        if(parar_.load() || cancelar_.load())
            throw std::runtime_error("antecipação n-gram: pedido cancelado");
        if(Relogio::now()-enviado_>=orcamento_.prazo_total)
            throw std::runtime_error("antecipação n-gram: prazo total excedido");
    }

    /**
     * Calcula somente IDs, preservando o contexto exato a cada recorte.
     * @param resultado pacote privado da thread auxiliar
     * @return void
     * @throws std::runtime_error para prazo, cancelamento ou falha do hash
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
        for(uint32_t inicio=0;inicio<pedido.quantidade;) {
            conferir_orcamento();
            const uint32_t quantidade=std::min(orcamento_.tokens_por_fatia,pedido.quantidade-inicio);
            const std::array<int32_t,2> inicios{0,int32_t(quantidade)};
            const std::array<int64_t,2> contexto{
                inicio>=2 ? pedido.tokens[inicio-2] : inicio==1 ? pedido.contexto[1] : pedido.contexto[0],
                inicio ? pedido.tokens[inicio-1] : pedido.contexto[1]};
            const auto antes=Relogio::now();
            engram::ids_ngram(constantes_,pedido.tokens.data()+inicio,quantidade,inicios.data(),1,
                             contexto.data(),EOS_,resultado.ids.data()+size_t(inicio)*engram::CABECAS);
            medicao.calculo_parede_ns+=nanossegundos(Relogio::now()-antes);
            ++medicao.fatias;medicao.tokens_calculados+=quantidade;
            inicio+=quantidade;
            conferir_orcamento();
            if(inicio<pedido.quantidade && orcamento_.pausa_entre_fatias.count()) {
                const auto antes_pausa=Relogio::now();
                std::unique_lock<std::mutex> guarda(mutex_);
                sinal_.wait_until(guarda,std::min(antes_pausa+orcamento_.pausa_entre_fatias,
                                                 enviado_+orcamento_.prazo_total),[this] {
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
        conferir_orcamento();
    }

    /**
     * Executa a thread limitada, propagando todas as falhas ao dono.
     * @return void
     * @llmdoc A afinidade recusa processador fora da máscara do processo; não há
     *   fallback. Entre pedidos a thread dorme em condition_variable.
     */
    void executar() noexcept {
        try {
            DWORD_PTR mascara_processo=0,mascara_sistema=0;
            if(orcamento_.processador_logico>=sizeof(DWORD_PTR)*8 ||
               !GetProcessAffinityMask(GetCurrentProcess(),&mascara_processo,&mascara_sistema))
                throw std::runtime_error("antecipação n-gram: afinidade indisponível");
            const DWORD_PTR mascara=DWORD_PTR(1)<<orcamento_.processador_logico;
            if(!(mascara_processo&mascara) || !SetThreadAffinityMask(GetCurrentThread(),mascara))
                throw std::runtime_error("antecipação n-gram: afinidade recusada");
        } catch(...) { erro_inicio_=std::current_exception(); }
        std::unique_lock<std::mutex> guarda(mutex_);
        iniciou_=true;sinal_.notify_all();
        if(erro_inicio_) return;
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
            throw std::runtime_error("antecipação n-gram: modo desconhecido");
        if(EOS<0 || !orcamento.tokens_por_fatia || orcamento.tokens_por_fatia>engram::TOKENS_PASSO_MAX ||
           orcamento.prazo_total.count()<=0 || orcamento.pausa_entre_fatias.count()<0 ||
           orcamento.prazo_total>std::chrono::seconds(1) ||
           orcamento.pausa_entre_fatias>orcamento.prazo_total)
            throw std::runtime_error("antecipação n-gram: orçamento inválido (prazo máximo 1 s)");
        for(uint32_t c=0;c<engram::CABECAS;++c)
            if(constantes.tamanhos[c]<=0 || constantes.deslocamentos[c]<0 ||
               constantes.deslocamentos[c]>std::numeric_limits<int64_t>::max()-constantes.tamanhos[c])
                throw std::runtime_error("antecipação n-gram: constantes inválidas");
        if(modo_==ModoCalculoNgram::SERIAL_CHAMADOR) return;
        fio_=std::thread(&AntecipacaoNgram::executar,this);
        std::unique_lock<std::mutex> guarda(mutex_);
        sinal_.wait(guarda,[this] { return iniciou_; });
        if(erro_inicio_) { guarda.unlock();fio_.join();std::rethrow_exception(erro_inicio_); }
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
        if(ocupado_) throw std::runtime_error("antecipação n-gram: único pacote ainda ocupado");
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
        if(!ocupado_) throw std::runtime_error("antecipação n-gram: cancelamento sem pedido");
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
        if(!ocupado_) throw std::runtime_error("antecipação n-gram: consumo sem pedido");
        const bool pronto_ao_consumir=pronto_;
        sinal_.wait(guarda,[this] { return pronto_; });
        const auto fim_espera=Relogio::now();
        auto resultado=std::move(pacote_);auto erro=erro_pedido_;
        ocupado_=false;pronto_=false;erro_pedido_=nullptr;
        if(erro) std::rethrow_exception(erro);
        if(cancelar_.load()) throw std::runtime_error("antecipação n-gram: pedido cancelado");
        const auto& pedido=resultado->pedido;
        if(pedido.requisicao!=esperado.requisicao || pedido.posicao!=esperado.posicao ||
           pedido.quantidade!=esperado.quantidade || pedido.contexto!=esperado.contexto ||
           !std::equal(pedido.tokens.begin(),pedido.tokens.begin()+pedido.quantidade,esperado.tokens.begin()))
            throw std::runtime_error("antecipação n-gram: identidade do bloco divergente");
        resultado->telemetria.entrada_consumo_instante_ns=nanossegundos(entrada_consumo.time_since_epoch());
        resultado->telemetria.espera_consumo_ns=nanossegundos(fim_espera-entrada_consumo);
        resultado->telemetria.pronto_ao_consumir=pronto_ao_consumir;
        return resultado;
    }
};

}  // namespace megakernel::soma_cpu
