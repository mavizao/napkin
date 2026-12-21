/**
 * Dono forte e fronteira de término do HOST para o prefill E3.
 * Responsabilidades: conservar coordenador/contexto desde antes da montagem;
 * publicar impedimento persistente; impedir retorno cooperativo enquanto houver
 * capacidade viva; permitir nova tentativa explícita, serializada e sem espera ativa;
 * oferecer a mesma espera com prazo (encerrar_e_aguardar_com_prazo), que devolve vazio sem soltar nada.
 * @package megakernel.gfx1151.NPU.E3.prefill
 * @llmdoc Não é fence do SO nem recuperação universal. Fatal indeterminado mantém
 *   o HOST impedido, sem prazo de liberação, dentro desta classe; o HOST da DLL de lote limita a espera a 20 s
 *   (encerrar_e_aguardar_com_prazo, chamado por encerrar_E3_com_prazo em host_win/fronteira_prefill_E3.h) e, com o
 *   impedimento de pé, encerra o processo com o código 70. Um processo encerrado externamente
 *   pode ter memória liberada pelo SO: esta classe não torna isso seguro. O registro
 *   imortal do provider não substitui esta fronteira. Nenhuma thread é criada aqui.
 *   A coleta GPU opt-in só é encaminhada explicitamente pelo término normal,
 *   com o coordenador ainda possuído, antes de qualquer destruição. O recibo de
 *   retenção distingue falha de liberação de usuário pendente antes de bloquear.
 */
#pragma once
#include "adaptador_prefill_e3.hip.h"
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <optional>

namespace megakernel::prefill_grande::npu {

/** Resultado persistente do HOST, independente da existência de exceção.
 * @llmdoc diagnostico_incompleto também impede término: falha de consulta não
 *   equivale a lista vazia. Houve impedimento continua registrado após liberação. */
struct ResultadoHOSTPrefillE3 {
    bool impedimento = false;
    bool houve_impedimento = false;
    bool diagnostico_incompleto = false;
    size_t capacidades_retidas = 0;
    size_t fatais = 0;
    std::exception_ptr falha;
    std::optional<e3::TerminoSessaoE3> ultimo_termino;  ///< cópia do retorno antes de o handle ficar vazio
};

/** Dono da sessão HIP e do coordenador, inclusive retenção não transferível.
 * @llmdoc A thread principal conserva esta instância durante o serve e o catch.
 *   encerrar_e_aguardar mantém o processo vivo em variável de condição, sem
 *   laço de dreno, polling ou timeout elevado; encerrar_e_aguardar_com_prazo é a mesma espera limitada, que devolve
 *   a decisão ao chamador sem soltar nada. Tentar novamente exige chamada
 *   explícita a tentar_encerrar_retidas por um condutor HOST; não há tal condutor
 *   automático nesta proposta. Não se promete recuperação do fatal. A coleta GPU
 *   opt-in é chamada explicitamente pelo HOST normal antes de encerrar; não faz
 *   parte de destrutores, tentativas de recuperação ou esperas do dono. */
class DonoHOSTPrefillE3 final {
    mutable std::mutex mutex_;
    std::condition_variable sinal_;
    std::shared_ptr<CoordenadorPrefillE3> plug_;
    std::shared_ptr<void> contexto_;
    ResultadoHOSTPrefillE3 resultado_;

    /** Atualiza o estado somente sob a trava do HOST.
     * @return void
     * @llmdoc Capacidade local conta mesmo fora do registro F7. Falha de consulta
     *   conserva donos e impede término, sem interpretar exceção vazia como sucesso. */
    void atualizar() noexcept {
        resultado_.capacidades_retidas = plug_ && plug_->possui_sessao() ? 1 : 0;
        resultado_.fatais = 0;
        resultado_.diagnostico_incompleto = false;
        if (plug_) {
            const auto termino = plug_->obter_ultimo_termino();
            if (termino) {
                resultado_.ultimo_termino = termino;
                if (!resultado_.falha) resultado_.falha = termino->resultado.falha;
            }
        }
        try {
            const auto& registro = e3::registro_retencao_E3();
            const auto retidas = registro.listar();
            resultado_.capacidades_retidas = std::max(resultado_.capacidades_retidas, retidas.size());
            resultado_.fatais = registro.quantidade_fatal();
        } catch (...) {
            resultado_.diagnostico_incompleto = true;
            resultado_.falha = std::current_exception();
        }
        resultado_.impedimento = resultado_.capacidades_retidas || resultado_.fatais ||
            resultado_.diagnostico_incompleto;
        resultado_.houve_impedimento = resultado_.houve_impedimento || resultado_.impedimento;
    }

public:
    /** Constrói o controle HOST antes de adquirir qualquer recurso E3.
     * @return DonoHOSTPrefillE3 controle sem capacidade
     * @llmdoc Não consulta HIP, XRT ou arquivos. */
    DonoHOSTPrefillE3() = default;
    DonoHOSTPrefillE3(const DonoHOSTPrefillE3&) = delete;
    DonoHOSTPrefillE3& operator=(const DonoHOSTPrefillE3&) = delete;

    /** Impede destruição cooperativa do próprio dono enquanto houver capacidade.
     * @return void
     * @llmdoc Última fronteira caso o chamador omita o fechamento explícito. Mesma
     *   espera sem prazo, sem polling e sem liberação por retorno do main. Pressupõe
     *   as garantias normais de mutex/variável de condição da biblioteca C++. */
    ~DonoHOSTPrefillE3() { (void)encerrar_e_aguardar(); }

    /** Assume donos REAIS antes de montar qualquer recurso E3.
     * @param plug coordenador forte da sessão, ainda não montada
     * @param contexto dono real da sessão HIP, com deleter mk_destruir
     * @return void
     * @throws std::logic_error registro repetido ou donos ausentes
     * @llmdoc Os shared_ptr já existem: nenhuma cópia de banco/arena é fabricada.
     *   Falha posterior de montar não destrói o coordenador durante stack unwinding. */
    void assumir(std::shared_ptr<CoordenadorPrefillE3> plug, std::shared_ptr<void> contexto) {
        std::lock_guard<std::mutex> trava(mutex_);
        if (plug_ || !plug || !contexto) throw std::logic_error("repeated E3 HOST owner or without real owners");
        plug_ = std::move(plug);
        contexto_ = std::move(contexto);
    }

    /** Consulta o resultado HOST persistente.
     * @return ResultadoHOSTPrefillE3 estado explícito e primeira falha disponível
     * @llmdoc Não chama driver nem conclui capacidades. */
    ResultadoHOSTPrefillE3 obter_resultado() const {
        std::lock_guard<std::mutex> trava(mutex_);
        return resultado_;
    }

    /** Encaminha coleta GPU somente quando o chamador confirmou término normal.
     * @return void
     * @throws std::exception plano, provas, consulta ou saída diagnóstica recusados
     * @llmdoc Mantém coordenador/contexto fortes durante a coleta. Não chama
     *   encerrar, não estabelece fence e não é invocado por catch ou destrutor. */
    void coletar_sonda_GPU_normal() {
        std::lock_guard<std::mutex> trava(mutex_);
        if (plug_) plug_->coletar_sonda_GPU_normal();
    }

    /** Tenta reencerrar uma vez, somente pelo protocolo de prova do provider.
     * @return ResultadoHOSTPrefillE3 estado posterior, que pode continuar impedido
     * @llmdoc Fatal não recebe dreno; retenção drenável usa drenar com limite habitual;
     *   quiescente com falha/liberação pode fechar de novo. Nenhum reuso ou delete
     *   de ocupado. Se houver tarefa não aguardada, o coordenador continua forte. */
    ResultadoHOSTPrefillE3 tentar_encerrar_retidas() {
        std::lock_guard<std::mutex> trava(mutex_);
        try {
            if (plug_ && plug_->capacidades_retidas()) resultado_.ultimo_termino = plug_->tentar_encerrar_retida();
        } catch (...) { resultado_.falha = std::current_exception(); }
        atualizar();
        sinal_.notify_all();
        return resultado_;
    }

    /** Retém fatalmente o HOST antes de desenrolar uma cadeia HIP sem cerca normal.
     * @param contexto dono real da sessão HIP, adquirido antes do prefill
     * @return void não retorna cooperativamente
     * @llmdoc Reusa mutex/variável de condição deste dono, conservando também plug
     *   e contexto quando ainda não há run XRT. Não chama encerrar, drena, libera,
     *   sincroniza GPU ou usa saída do SO como fence. Não existe condutor de
     *   recuperação desta pendência indeterminada. Pressupõe a sincronização C++
     *   normal, como encerrar_e_aguardar; não promete recuperação universal. */
    void reter_prefill_pendente(std::shared_ptr<void> contexto) {
        std::unique_lock<std::mutex> trava(mutex_);
        if (!contexto_) contexto_ = std::move(contexto);
        std::fprintf(stderr, "RESULTADO HOST prefill impedimento=HIP_sem_cerca_normal processo_retido=sim donos_preservados=sim saida_SO_nao_e_fence=sim\n");
        std::fflush(stderr);
        sinal_.wait(trava, [] { return false; });
    }

    /** Fecha normalmente e barra EOF/fim/catch enquanto o HOST estiver impedido.
     * @return ResultadoHOSTPrefillE3 somente sem capacidades retidas/fatais
     * @llmdoc Conserva plug, arena, pesos e contexto durante toda a espera. Não
     *   retorna rc3/4 nem imprime FIM ok. A variável de condição só acorda para
     *   resultado liberado por tentativa explícita; acordar não é prova. Sem
     *   condutor de recuperação, impedimento fatal é bloqueio sem prazo real.
     *   Relata o desfecho retido antes de bloquear, inclusive FALHA_LIBERACAO;
     *   esse recibo não libera nem propaga erro enquanto restar impedimento.
     *   O contrato normal de sincronização C++ é pressuposto, não fence de hardware. */
    ResultadoHOSTPrefillE3 encerrar_e_aguardar() {
        std::unique_lock<std::mutex> trava(mutex_);
        if (fechar_e_relatar_impedimento()) sinal_.wait(trava, [this] { return !resultado_.impedimento; });
        plug_.reset();
        contexto_.reset();
        return resultado_;
    }

    /** O mesmo fechamento do encerrar_e_aguardar, com a espera do impedimento limitada a um prazo.
     * @param prazo limite da espera pelo fim do impedimento (a espera que já existe, não uma pausa nova)
     * @return std::optional<ResultadoHOSTPrefillE3> o resultado, sem impedimento, como no encerrar_e_aguardar; vazio
     *   quando o prazo esgotou com o impedimento de pé (plug e contexto continuam possuídos, nada foi solto)
     * @llmdoc Sem impedimento não espera nada: o caminho normal não ganha pausa. Com ele, o relato
     *   `RESULTADO HOST E3 impedimento ...` sai como antes e a variável de condição espera até o prazo; o vazio devolve a
     *   decisão a quem chamou (a FronteiraLotePrefill encerra o processo com código próprio), sem liberar nem fingir
     *   sucesso. Pedido do usuário de 04/12/2026 15:12 (NPU-TODAS-VAGAS-COMPOSTA-20261204). */
    std::optional<ResultadoHOSTPrefillE3> encerrar_e_aguardar_com_prazo(std::chrono::milliseconds prazo) {
        std::unique_lock<std::mutex> trava(mutex_);
        if (fechar_e_relatar_impedimento() &&
            !sinal_.wait_for(trava, prazo, [this] { return !resultado_.impedimento; }))
            return std::nullopt;
        plug_.reset();
        contexto_.reset();
        return resultado_;
    }

private:
    /** Fecha o plug, atualiza o resultado e relata o impedimento, sob a trava já tomada pelo chamador.
     * @return bool true com o HOST impedido (o chamador espera), false sem impedimento
     * @llmdoc O trecho comum de encerrar_e_aguardar e encerrar_e_aguardar_com_prazo: as mesmas linhas de antes, na
     *   mesma ordem; não espera nem solta nada. */
    bool fechar_e_relatar_impedimento() {
        if (plug_) (void)plug_->encerrar();
        atualizar();
        if (!resultado_.impedimento) return false;
        const char* desfecho = resultado_.diagnostico_incompleto ? "NAO_CONFIRMADO" :
            resultado_.ultimo_termino &&
            resultado_.ultimo_termino->desfecho == e3::DesfechoFechamentoE3::FALHA_LIBERACAO
            ? "FALHA_LIBERACAO" : "RETIDA_COM_USUARIO";
        std::fprintf(stderr, "RESULTADO HOST E3 blocked fechamento=%s capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u processo_retido=sim saida_SO_nao_e_fence=sim\n",
            desfecho, resultado_.capacidades_retidas, resultado_.fatais, unsigned(resultado_.diagnostico_incompleto));
        if (resultado_.falha) {
            try { std::rethrow_exception(resultado_.falha); }
            catch (const std::exception& erro) {
                std::fprintf(stderr, "RESULTADO HOST E3 etapa=fechamento_retido erro=\"%s\"\n", erro.what());
            } catch (...) {
                std::fprintf(stderr, "RESULTADO HOST E3 etapa=fechamento_retido erro=excecao_nao_padrao\n");
            }
        }
        std::fflush(stderr);
        return true;
    }
};
} // namespace megakernel::prefill_grande::npu
