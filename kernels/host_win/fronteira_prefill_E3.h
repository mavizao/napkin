/**
 * Fronteira do prefill E3 com prazo: espera o dono HOST da NPU antes de o desenrolar destruir os recursos do serve e,
 * se o dono continuar impedido no fim do prazo, encerra o processo com código próprio e a causa original.
 *
 * Responsabilidades:
 * - guardar a primeira exceção que desenrola o serve (registrar_falha), para o relato do prazo esgotado;
 * - fechar o dono E3 com a espera limitada (encerrar_E3_com_prazo, sobre encerrar_e_aguardar_com_prazo do dono) e, com
 *   o prazo esgotado, publicar `FALHA-FRONTEIRA-E3 origem=<ponto>` com o carimbo de parede e a exceção original e
 *   encerrar o processo com CODIGO_SAIDA_PRAZO_FRONTEIRA_E3, sem rodar destrutor nenhum; serve ao destrutor da
 *   fronteira e às esperas explícitas do HOST (concluir_E3_HOST, catch do main, montagem do prefill_lote);
 * - descrever uma exceção guardada para as linhas de falha do HOST (descrever_falha_HOST).
 *
 * @package megakernel.host_win
 * @llmdoc Pedido do usuário de 04/12/2026 15:12 (NPU-TODAS-VAGAS-COMPOSTA-20261204): o destrutor antigo da
 *   FronteiraLotePrefill (mk395_host.cpp) esperava sem prazo em DonoHOSTPrefillE3::encerrar_e_aguardar, e na falha de
 *   01/12 a exceção original nunca chegou ao stderr (P2, leitura de 02/12 da frente F12). O prazo só limita essa espera
 *   que já existia: sem impedimento o dono não espera nada. É um modelo sobre o dono para a prova de CPU
 *   (prova_fronteira_prefill_E3_cpu.cpp) exercitar o mesmo código com um dono de brinquedo; a DLL o instancia com
 *   prefill_grande::npu::DonoHOSTPrefillE3 (mk395_host.cpp). A saída do processo é injetável só para a prova; a DLL usa
 *   std::_Exit.
 */
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include "carimbo_parede_HOST.h"

namespace megakernel::host_win {

/**
 * Texto de uma exceção guardada, para as linhas de falha do HOST.
 * @param falha exceção guardada (nula quando nenhuma foi registrada)
 * @return std::string what() da exceção, `excecao_nao_padrao` para tipo fora de std::exception ou `nao_registrada`
 *   para ponteiro nulo
 * @throws std::bad_alloc sem memória para a string
 * @llmdoc Só relança e captura a própria exceção guardada; não chama HIP nem o driver.
 */
inline std::string descrever_falha_HOST(std::exception_ptr falha) {
    if(!falha) return "nao_registrada";
    try { std::rethrow_exception(falha); }
    catch(const std::exception& erro) { return erro.what(); }
    catch(...) { return "excecao_nao_padrao"; }
}

/** Prazo da espera da fronteira pelo dono E3 impedido.
 * @llmdoc O mesmo valor do prazo de controle do wait2 do E3 (prazo_controle_E3_ms, programa_e3.hip.h). O impedimento
 *   só se desfaz por DonoHOSTPrefillE3::tentar_encerrar_retidas, que nenhum condutor do HOST chama: depois de publicado,
 *   esperar mais não muda o desfecho, só atrasa o relato e a recuperação. */
inline constexpr std::chrono::milliseconds PRAZO_FRONTEIRA_E3{20000};

/** Código de saída do processo quando o prazo da fronteira esgota com o dono E3 impedido.
 * @llmdoc 70 (EX_SOFTWARE do sysexits), fora dos códigos do executar_motor (0, 1 e 2): o residente sai com ele, e a
 *   recuperação pela PRODUCAO-UNIFICADA-20261202 começa por esse sinal (LEIA-ME da NPU-TODAS-VAGAS-COMPOSTA-20261204,
 *   seção da recuperação). */
inline constexpr int CODIGO_SAIDA_PRAZO_FRONTEIRA_E3 = 70;

/** Saída do processo usada no prazo esgotado: std::_Exit na DLL, um registrador na prova de CPU. */
using SaidaPrazoE3 = void (*)(int);

/**
 * Fecha o dono E3 com a espera limitada a PRAZO_FRONTEIRA_E3 e, com o prazo esgotado, publica a falha e sai.
 * @tparam Dono DonoHOSTPrefillE3 na DLL; o dono de brinquedo da prova de CPU
 * @param dono dono HOST da NPU
 * @param origem ponto que esperava (`fronteira`, `concluir_E3_HOST`, `catch_main`, `montagem_prefill_lote`)
 * @param falhaOriginal exceção que levou a este fechamento, nula no fim normal
 * @param sair saída do processo
 * @return o resultado do dono (vazio só quando a saída de prova retornou)
 * @throws as do próprio fechamento do dono (plug->encerrar), como no encerrar_e_aguardar
 * @llmdoc Um ponto só para toda espera explícita do dono E3 no HOST (pedido do usuário de 04/12/2026 15:12 e achado
 *   A2 do review: a espera do fim normal é a mesma do destrutor). Sem impedimento não espera nada. Com ele de pé no fim
 *   do prazo, a linha `FALHA-FRONTEIRA-E3 origem=<origem> ...` sai com stdout e stderr descarregados e a saída recebe
 *   CODIGO_SAIDA_PRAZO_FRONTEIRA_E3; falha ao montar a linha não impede a saída.
 */
template<class Dono>
auto encerrar_E3_com_prazo(Dono& dono,const char* origem,const std::exception_ptr& falhaOriginal,SaidaPrazoE3 sair)
    -> decltype(dono.encerrar_e_aguardar_com_prazo(PRAZO_FRONTEIRA_E3)) {
    auto resultado = dono.encerrar_e_aguardar_com_prazo(PRAZO_FRONTEIRA_E3);
    if(resultado) return resultado;
    try {
        std::fprintf(stderr,"FALHA-FRONTEIRA-E3 origem=%s prazo_ms=%lld %s dono_E3=impedido codigo_saida=%d destrutores=nao_rodados saida_SO_nao_e_fence=sim falha_original=\"%s\"\n",
                     origem,(long long)PRAZO_FRONTEIRA_E3.count(),carimbo_parede_HOST().c_str(),
                     CODIGO_SAIDA_PRAZO_FRONTEIRA_E3,descrever_falha_HOST(falhaOriginal).c_str());
    } catch(...) {}
    std::fflush(stdout);
    std::fflush(stderr);
    sair(CODIGO_SAIDA_PRAZO_FRONTEIRA_E3);
    return resultado;
}

/**
 * Fronteira local declarada depois dos recursos do lote ou da invocação textual.
 * @tparam Dono DonoHOSTPrefillE3 na DLL; um dono de brinquedo com encerrar_e_aguardar_com_prazo na prova de CPU
 * @llmdoc Em exceção, espera o dono E3 ANTES de destruir executor/auxiliar/arena/eventos, conservando todo o grafo
 *   enquanto houver usuário E3 indeterminado. Sem impedimento a espera não acontece; com o impedimento de pé no fim do
 *   prazo, publica `FALHA-FRONTEIRA-E3` com a exceção original registrada e encerra o processo por std::_Exit com
 *   CODIGO_SAIDA_PRAZO_FRONTEIRA_E3: nenhum destrutor roda e nada do grafo é liberado dentro do processo enquanto a NPU
 *   ou a GPU podem usá-lo. A saída do SO não é cerca; ela só torna a falha explícita para a recuperação pela unificada.
 *   Não faz retry.
 */
template<class Dono>
class FronteiraLotePrefillT {
public:
    /**
     * Vincula o lote ou texto explícito ao dono HOST já existente.
     * @param dono dono real, nulo fora dessas rotas (a fronteira não faz nada)
     * @param sair saída do processo; std::_Exit na DLL, um registrador na prova de CPU
     * @llmdoc Nenhuma cópia de pesos, banco ou capacidade é criada.
     */
    explicit FronteiraLotePrefillT(Dono* dono,SaidaPrazoE3 sair = &std::_Exit) : dono_(dono),sair_(sair) {}
    FronteiraLotePrefillT(const FronteiraLotePrefillT&) = delete;
    FronteiraLotePrefillT& operator=(const FronteiraLotePrefillT&) = delete;

    /**
     * Guarda a exceção que vai desenrolar até esta fronteira, para o relato do prazo esgotado.
     * @param falha exceção capturada no catch do serve (std::current_exception)
     * @return void
     * @llmdoc Fica a primeira registrada; as seguintes são ignoradas. Não espera nem libera nada.
     */
    void registrar_falha(std::exception_ptr falha) noexcept { if(!falhaOriginal_) falhaOriginal_ = std::move(falha); }

    /**
     * Impede o desenrolar dos recursos antes da prova de liberação, com prazo.
     * @return void; com o prazo esgotado e o dono impedido, chama a saída (na DLL não retorna)
     * @llmdoc encerrar_E3_com_prazo com origem `fronteira`: o mesmo fechamento e o mesmo relato do impedimento de
     *   antes, só com a espera limitada, e a linha `FALHA-FRONTEIRA-E3` antes da saída.
     */
    ~FronteiraLotePrefillT() {
        if(dono_) (void)encerrar_E3_com_prazo(*dono_,"fronteira",falhaOriginal_,sair_);
    }

private:
    Dono* dono_;                        ///< dono HOST da NPU, nulo fora das rotas com fronteira
    SaidaPrazoE3 sair_;                 ///< saída do processo no prazo esgotado
    std::exception_ptr falhaOriginal_;  ///< a primeira exceção que desenrolou o serve, nula sem falha
};

}  // namespace megakernel::host_win
