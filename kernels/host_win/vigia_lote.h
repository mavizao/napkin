/**
 * Espera do HOST pelo fim de um lote da GPU: dorme até perto do fim previsto e vigia só o trecho final.
 *
 * Responsabilidades:
 * - prever o fim de um lote pelas durações dos últimos lotes com o mesmo trabalho (PrevisaoEspera);
 * - medir quanto o sistema atrasa ao acordar uma thread, e descontar esse atraso da hora de acordar;
 * - dormir até um instante com o temporizador fino do sistema (Soneca).
 *
 * @package megakernel.host_win
 * @llmdoc Só HOST, sem HIP: a marca que a GPU grava e a espera ficam no LoteDecodeMTPHIP (mk395_host.cpp). Os limites da
 *   vigia saem todos do que foi medido na execução. As definições de Soneca só existem na passada de HOST: nada dos
 *   cabeçalhos do Windows entra no objeto de código da GPU.
 */
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>

namespace megakernel::host_win {

/** Últimas medidas de uma grandeza, em microssegundos. */
class JanelaMedidas {
public:
    static constexpr size_t TAMANHO=8;
    /** @param us medida nova @return void @llmdoc Com a janela cheia, substitui a mais antiga. */
    void anotar(double us) noexcept { valores_[proxima_]=us;proxima_=(proxima_+1)%TAMANHO;if(total_<TAMANHO) ++total_; }
    /** @return bool a janela já tem todas as medidas */
    bool cheia() const noexcept { return total_==TAMANHO; }
    /** @return double menor medida; só com a janela cheia */
    double menor() const noexcept { return *std::min_element(valores_.begin(),valores_.end()); }
    /** @return double maior medida; só com a janela cheia */
    double maior() const noexcept { return *std::max_element(valores_.begin(),valores_.end()); }

private:
    std::array<double,TAMANHO> valores_{};
    size_t proxima_=0,total_=0;
};

/**
 * Previsão da espera por um lote, por tipo de trabalho.
 * @llmdoc O tipo é a assinatura do que foi lançado: o verify de uma vaga e o de quatro têm previsões separadas. O tempo é
 *   contado da abertura do lote.
 */
class PrevisaoEspera {
public:
    /** Trecho em que o HOST vigia a marca, contado da abertura do lote. */
    struct Trecho { double inicio_us=0,fim_us=0; };
    /**
     * Calcula o trecho da vigia para um trabalho.
     * @param trabalho assinatura do trabalho
     * @return std::optional<Trecho> trecho, ou vazio enquanto não há medidas bastantes do trabalho e do atraso
     * @llmdoc Começa no menor tempo recente menos o maior atraso recente do despertar, e termina no maior tempo recente
     *   mais esse atraso: um lote fora do comum volta à cerca, em vez de gastar CPU.
     */
    std::optional<Trecho> prever(uint64_t trabalho) const {
        const auto it=duracoes_.find(trabalho);
        if(it==duracoes_.end() || !it->second.cheia() || !atrasos_.cheia()) return std::nullopt;
        return Trecho{it->second.menor()-atrasos_.maior(),it->second.maior()+atrasos_.maior()};
    }
    /** @param trabalho assinatura @param us duração vista @return void */
    void anotar_duracao(uint64_t trabalho,double us) { duracoes_[trabalho].anotar(us); }
    /** @param us atraso do despertar em relação à hora pedida @return void */
    void anotar_atraso(double us) noexcept { atrasos_.anotar(us); }

private:
    std::map<uint64_t,JanelaMedidas> duracoes_;
    JanelaMedidas atrasos_;
};

/** Sono da thread até um instante, pelo temporizador fino do sistema. */
class Soneca {
public:
    using Relogio=std::chrono::steady_clock;
    /** @throws std::runtime_error temporizador recusado pelo Windows */
    Soneca();
    /** Fecha o temporizador. */
    ~Soneca();
    Soneca(const Soneca&)=delete;
    Soneca& operator=(const Soneca&)=delete;
    /**
     * Dorme até o instante pedido.
     * @param quando instante; um instante passado volta na hora
     * @return double microssegundos entre o instante pedido e o despertar
     * @throws std::runtime_error espera recusada pelo Windows
     */
    double dormir_ate(Relogio::time_point quando);

private:
    void* temporizador_=nullptr;  ///< HANDLE no Windows; sem uso no Linux
};

}  // namespace megakernel::host_win

#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#include <stdexcept>
#include <string>
#else
#include <thread>
#endif

namespace megakernel::host_win {

inline Soneca::Soneca() {
#if defined(_WIN32)
    temporizador_=CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,TIMER_ALL_ACCESS);
    if(!temporizador_) throw std::runtime_error("high-resolution timer refused (error "+std::to_string(GetLastError())+")");
#endif
}
inline Soneca::~Soneca() {
#if defined(_WIN32)
    if(temporizador_) CloseHandle(temporizador_);
#endif
}
inline double Soneca::dormir_ate(Relogio::time_point quando) {
#if defined(_WIN32)
    const auto falta=std::chrono::duration_cast<std::chrono::nanoseconds>(quando-Relogio::now()).count()/100;
    if(falta>0) {
        LARGE_INTEGER prazo;
        prazo.QuadPart=-LONGLONG(falta);  // negativo = relativo, em unidades de 100 ns
        if(!SetWaitableTimer(temporizador_,&prazo,0,nullptr,nullptr,FALSE) ||
           WaitForSingleObject(temporizador_,INFINITE)!=WAIT_OBJECT_0)
            throw std::runtime_error("high-resolution timer wait failed (error "+std::to_string(GetLastError())+")");
    }
#else
    std::this_thread::sleep_until(quando);
#endif
    return std::chrono::duration<double,std::micro>(Relogio::now()-quando).count();
}

}  // namespace megakernel::host_win
#endif
