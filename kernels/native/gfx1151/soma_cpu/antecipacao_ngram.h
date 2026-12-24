/**
 * Antecipação dos IDs n-gram de um bloco conhecido de prefill, numa thread da CPU.
 *
 * Responsabilidades:
 * - reutilizar engram::ids_ngram, sem duplicar o hash do modelo;
 * - manter somente um pedido em curso;
 * - conferir a identidade completa antes de entregar os IDs ao consumidor.
 * @package megakernel.native.gfx1151.soma_cpu
 * @llmdoc Consumido pelo prefill grande. A thread nunca acessa HIP, o diretório LRU, os shards ou o nível quente: o
 *   consumidor continua dono exclusivo da resolução e da publicação. Não especula decode.
 */
#pragma once
#include "../engram/engram_sincrono.h"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

namespace megakernel::soma_cpu {

constexpr uint32_t MAXIMO_TOKENS_ANTECIPACAO=32768;

/** Identidade completa do futuro bloco; todo o conteúdo precisa ser conhecido. */
struct PedidoAntecipacaoNgram {
    uint64_t requisicao=0;
    int64_t posicao=0;
    uint32_t quantidade=0;
    std::vector<int64_t> tokens;
    std::array<int64_t,2> contexto{};
};

/** Pacote de até 32768 × 16 IDs; slots e estado mutável não fazem parte dele. */
struct ResultadoAntecipacaoNgram {
    PedidoAntecipacaoNgram pedido;
    std::vector<int64_t> ids;
};

/** Uma única antecipação em voo; os métodos de controle são chamados pelo mesmo dono. */
class AntecipacaoNgram {
    engram::ConstantesPLE constantes_;
    int64_t EOS_;
    std::mutex mutex_;
    std::condition_variable sinal_;
    bool ocupado_=false, pronto_=false;
    std::atomic<bool> parar_{false}, cancelar_{false};
    std::unique_ptr<ResultadoAntecipacaoNgram> pacote_;
    std::exception_ptr erro_pedido_;
    std::thread fio_;

    /**
     * Confere forma e posição antes de enfileirar.
     * @param pedido futuro bloco conhecido
     * @return void
     * @throws std::runtime_error para quantidade, posição ou tokens inválidos
     * @llmdoc A identidade inclui os dois tokens anteriores ao bloco.
     */
    static void validar_pedido(const PedidoAntecipacaoNgram& pedido) {
        if(!pedido.quantidade || pedido.quantidade>MAXIMO_TOKENS_ANTECIPACAO ||
           pedido.tokens.size()!=pedido.quantidade || pedido.posicao<0 ||
           pedido.posicao>std::numeric_limits<int64_t>::max()-pedido.quantidade)
            throw std::runtime_error("n-gram lookahead: invalid shape or position");
        if(pedido.contexto[0]<0 || pedido.contexto[1]<0)
            throw std::runtime_error("n-gram lookahead: negative context");
        for(const int64_t token:pedido.tokens)
            if(token<0) throw std::runtime_error("n-gram lookahead: negative token");
    }

    /**
     * Calcula os IDs do bloco em fatias de TOKENS_PASSO_MAX tokens, com o contexto exato de cada recorte.
     * @param resultado pacote privado da thread
     * @return void
     * @throws std::runtime_error para pedido cancelado ou falha do hash
     */
    void calcular(ResultadoAntecipacaoNgram& resultado) const {
        const auto& pedido=resultado.pedido;
        for(uint32_t inicio=0;inicio<pedido.quantidade;) {
            if(parar_.load() || cancelar_.load()) throw std::runtime_error("n-gram lookahead: request cancelled");
            const uint32_t quantidade=std::min(engram::TOKENS_PASSO_MAX,pedido.quantidade-inicio);
            const std::array<int32_t,2> inicios{0,int32_t(quantidade)};
            const std::array<int64_t,2> contexto{
                inicio>=2 ? pedido.tokens[inicio-2] : inicio==1 ? pedido.contexto[1] : pedido.contexto[0],
                inicio ? pedido.tokens[inicio-1] : pedido.contexto[1]};
            engram::ids_ngram(constantes_,pedido.tokens.data()+inicio,quantidade,inicios.data(),1,
                             contexto.data(),EOS_,resultado.ids.data()+size_t(inicio)*engram::CABECAS);
            inicio+=quantidade;
        }
    }

    /**
     * Laço da thread: dorme até haver pedido, calcula e avisa o dono.
     * @return void
     * @llmdoc A falha do cálculo fica em erro_pedido_, retirada pelo dono.
     */
    void executar() noexcept {
        std::unique_lock<std::mutex> guarda(mutex_);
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
     * Confere as constantes do hash e cria a thread.
     * @param constantes cópia das constantes imutáveis da tabela já aberta
     * @param EOS token que interrompe o n-grama
     * @throws std::runtime_error contrato inválido
     * @throws std::system_error se a thread não puder ser criada
     */
    AntecipacaoNgram(const engram::ConstantesPLE& constantes,int64_t EOS):constantes_(constantes),EOS_(EOS) {
        if(EOS<0) throw std::runtime_error("n-gram lookahead: negative EOS");
        for(uint32_t c=0;c<engram::CABECAS;++c)
            if(constantes.tamanhos[c]<=0 || constantes.deslocamentos[c]<0 ||
               constantes.deslocamentos[c]>std::numeric_limits<int64_t>::max()-constantes.tamanhos[c])
                throw std::runtime_error("n-gram lookahead: invalid constants");
        fio_=std::thread(&AntecipacaoNgram::executar,this);
    }

    /**
     * Cancela e junta a thread.
     * @llmdoc A fatia em curso termina antes do join.
     */
    ~AntecipacaoNgram() {
        {
            std::lock_guard<std::mutex> guarda(mutex_);
            parar_.store(true);
        }
        sinal_.notify_all();
        if(fio_.joinable()) fio_.join();
    }
    AntecipacaoNgram(const AntecipacaoNgram&)=delete;
    AntecipacaoNgram& operator=(const AntecipacaoNgram&)=delete;

    /**
     * Entrega um bloco conhecido à thread.
     * @param pedido identidade e tokens completos
     * @return void
     * @throws std::runtime_error se já há trabalho ou resultado, ou a forma é inválida
     * @throws std::bad_alloc se o pacote não puder ser alocado
     * @llmdoc O próximo pedido só é aceito depois de retirar o resultado ou a falha deste.
     */
    void submeter(const PedidoAntecipacaoNgram& pedido) {
        validar_pedido(pedido);
        std::lock_guard<std::mutex> guarda(mutex_);
        if(ocupado_) throw std::runtime_error("n-gram lookahead: single packet still busy");
        auto pacote=std::make_unique<ResultadoAntecipacaoNgram>();pacote->pedido=pedido;
        pacote->ids.resize(size_t(pedido.quantidade)*engram::CABECAS);
        pacote_=std::move(pacote);erro_pedido_=nullptr;cancelar_.store(false);
        ocupado_=true;pronto_=false;
        sinal_.notify_all();
    }

    /**
     * Cancela o pedido em curso e descarta o pacote, sem depender da identidade dele.
     * @return std::exception_ptr falha da thread nesse pedido, ou nulo
     * @throws std::system_error se o mutex ou a espera do sistema falharem
     * @llmdoc Sem pedido não faz nada. Não relança: o chamador registra a falha e preserva a própria exceção.
     */
    [[nodiscard]] std::exception_ptr cancelar_e_drenar() {
        std::unique_lock<std::mutex> guarda(mutex_);
        if(!ocupado_) return nullptr;
        cancelar_.store(true);
        sinal_.wait(guarda,[this] { return pronto_; });
        pacote_.reset();
        ocupado_=false;pronto_=false;cancelar_.store(false);
        return std::exchange(erro_pedido_,nullptr);
    }

    /**
     * Espera e retira os IDs, só para a identidade exata que será consumida.
     * @param esperado bloco corrente validado pelo integrador
     * @return std::unique_ptr<ResultadoAntecipacaoNgram> pacote exclusivo do dono
     * @throws std::runtime_error se não há pedido, a identidade diverge ou o cálculo falhou
     * @llmdoc Divergência libera o pacote e falha explicitamente, nunca devolve IDs velhos.
     */
    std::unique_ptr<ResultadoAntecipacaoNgram> obter(const PedidoAntecipacaoNgram& esperado) {
        validar_pedido(esperado);
        std::unique_lock<std::mutex> guarda(mutex_);
        if(!ocupado_) throw std::runtime_error("n-gram lookahead: consumption without request");
        sinal_.wait(guarda,[this] { return pronto_; });
        auto resultado=std::move(pacote_);
        const auto erro=std::exchange(erro_pedido_,nullptr);
        ocupado_=false;pronto_=false;
        guarda.unlock();
        if(erro) std::rethrow_exception(erro);
        const auto& pedido=resultado->pedido;
        if(pedido.requisicao!=esperado.requisicao || pedido.posicao!=esperado.posicao ||
           pedido.quantidade!=esperado.quantidade || pedido.contexto!=esperado.contexto || pedido.tokens!=esperado.tokens)
            throw std::runtime_error("n-gram lookahead: block identity mismatch");
        return resultado;
    }
};

}  // namespace megakernel::soma_cpu
