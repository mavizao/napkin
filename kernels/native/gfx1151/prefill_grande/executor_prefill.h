/**
 * Executor HIP do prefill grande por camada no Windows Ryzen 395.
 *
 * Responsabilidades:
 * - consumir F9 e publicar Engram inteiro por seu proprietário síncrono;
 * - encadear embedding, PLE, HC, densas F3, recorrências F5 e MoE F4 reais;
 * - fundir a soma das parcelas MoE, a combinação HC e a norma HC seguinte num kernel (exceto antes da PLE);
 * - restringir, opt-in, o mixer final ao ladrilho de linhas que contém a última linha, único consumido pela cabeça;
 * - reutilizar bancos temporários somente entre fases ordenadas do mesmo stream;
 * - preservar controleFalha MoE até a conclusão e devolver controles ainda não publicados;
 * - observar reserva ou registros de eventos sem coleta temporal, com pendência forte e recibo real;
 * - medir52recortes amostrados com53eventos na cadeia e433prévios, sem atribuição física isolada;
 * - observar envelopes HOST opt-in sem alterar chamadas, streams ou cercas existentes;
 * - amostrar subetapas GDN0/QSA3 com o mesmo orçamento433/53 e31subfronteiras separadas;
 * - exportar testemunhos MoE independentes por classe somente após a cerca HIP existente;
 * - transmitir a vista viva do roteador e exportar resumos GPU pós-cauda sem certificar operandos originais;
 * - bracketar HC_MoE3 com dois kernels opt-in e tabela pré-Engram fora da arena reutilizada;
 * - observar a norma fundida HC_MoE3 com duas fronteiras adicionais nos modos norma/projeção;
 * - resumir entrada por cabeça e escala antes da projeção QSA3 somente nos modos projeção/local;
 * - observar publicação local por cabeça/token sem alterar a primitiva QSA ou contar lançamentos extras;
 * - admitir e exportar fontes/LDS com estados próprios no modo independente da combinação QSA;
 * - admitir capacidades físicas507 antes da cadeia e observar P0/P1 sem alterar GEMM;
 * - emitir A0/A1 e fontesKV compartilhadas dos mesmosCAS, ausentes fora p0;
 * - representar ausência de recibo na falha externa sem temporário integral na pilha;
 * - observar HC da atenção3 antesHC_CIMA com destinoHOST externo retido e origem própria;
 * - transportar testemunho535 pequeno do publicador e releitura do mesmo elemento pela mesma cerca;
 * - não selecionar nunca a zeragem GPU dos contadores do HC baixo da atenção, porque o produtor anterior do stream já
 *   os zera (candidata K13a; contadores_HC_atencao_sem_reinicio, comum ao executor M8B);
 * - selecionar conjuntamente produtor e leitor das representações F32 privadas de GDN e QSA integrais;
 * - por opção, copiar os tokens do bloco de uma área HOST fixada, sem espera do HOST pelo fluxo;
 * - por opção, executar a zeragem da abertura adiada pelo laço depois da frente da camada 0 (embedding, norma e HC)
 *   e da submissão da entrada densa dessa camada, antes de qualquer leitor dos estados zerados;
 * - marcar o HC baixo do misturador do HC_MoE e o do HC_atencao para a ordem invertida de linhas;
 * - nos blocos com M >= 16 (bloco das fusões) sem perfil nem diagnóstico, gravar a norma HC da atenção da camada 0 na
 *   própria expansão do embedding, sem o lançamento da norma nem a releitura do resíduo; nesse caso, gravar o resíduo
 *   só no ramo 0 quando a norma combinada aos pares da camada 0 é a única leitora dele (candidata K13b);
 * - começar o acumulador da redução MoE nas parcelas (ligar_MoE, candidata K12b);
 * - nos blocos com M >= 16 sem perfil nem diagnóstico, adiar o resíduo da atenção para a combinação MoE fundida das
 *   camadas 1 a 47 (a norma da atenção deixa de gravar x' em RESIDUO_B) e fazer a combinação HC da camada 0 dentro da
 *   PLE da camada 1;
 * - nas camadas GDN do recorte dos extremos fundidos (M >= 256 com projeção GDN blocada e sem perfil nem diagnóstico),
 *   lançar só a primeira metade de M da entrada antes da recorrência e entregar a segunda metade a executar_gdn_bloco,
 *   que a enfileira sem barreira junto com a primeira faixa compactada, também em blocos diferentes de 2048 linhas,
 *   com a primeira metade de metade_sobreposicao_saida_gdn(m) (candidata K2b);
 * - omitir norma_final, HC_final e lm_head nos blocos intermediários do prompt quando ConfiguracaoPrefill::pularCabeca
 *   está ativo (sem perfil nem despejo de logits), marcando ResultadoPrefill::cabecaPulada com sentinela explícita;
 * - lançar as duas metades da saída GDN sobreposta (a primeira sem barreira junto à recorrência e a segunda com
 *   barreira após a exportação do estado) no ladrilho 128x256 (ladrilhoN256 = true);
 * - lançar o o_proj das camadas QSA M2048 não cedidas no ladrilho 128x256;
 * - com a entrada multimodal da requisição (ConfiguracaoPrefill::multimodal) e o bloco dentro do prompt, expandir o
 *   vetor de imagem no lugar do lookup nas linhas marcadas e girar a QSA pelas posições T, H e W de cada slot;
 * - devolver no ResultadoPrefill quantas vezes o controle GDN avançou e incluir o executor M8B
 *   (executor_prefill_M8B.h), que reusa os passos deste arquivo no laço invertido.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Programa externo estático de48camadas: não há escalonador de tarefas,
 *   fallback ou retorno ao host entre janelas de recorrência. Não é um único
 *   lançamento GPU. Pesos e estados são emprestados do binder da sessão; este
 *   arquivo não cria sessões, não carrega checkpoints e não aprova paridade.
 *   Após qualquer falha iniciada a cadeia, o chamador deve invalidar a sessão:
 *   estados device podem ter sido alterados, nunca se repete cegamente o bloco.
 *   A representação GDN blocada só alcança GDN após a camada0, M2048/N16480/K2560 não cedida à NPU.
 *   A representação QSA privada só alcança Q/K de M2048/M1856/N13952/K2560 integral
 *   não cedida à NPU e sem diagnósticos opt-in; gates, V, IQ e raw permanecem lineares.
 *   A mesma decisão local escolhe o epílogo e o leitor; projeção, capacidade, stream e estágios são os existentes.
 *   No bloco das fusões (M >= 16 sem perfil nem diagnóstico), os extremos GDN cobrem os despachos com projeção blocada (M >= 256), sobreposição de saída e sem ReplaySSM;
 *   o down VOPD cobre os despachos GPU com combinação HC fundida e acumulador ordenado, somente nas faixas WMMA.
 *   Nenhuma dessas fusões muda a cessão dos operadores à NPU ou a rota quando há observação ativa.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include "orcamento_prefill.h"
#include "telemetria_HOST_prefill.h"
#include "observacao_subetapas_prefill.h"
#include "memoria_por_fases.h"
#include "entrada_prefill.h"
#include "auxiliares_prefill.h"
#include "entrada_norma_fundida.h"
#include "ple_prefill.h"
#include "logits_prefill.h"
#include "../prefill_denso/cabeca_prompt.h"
#include "../f4_moe_grande/ligacao.h"
#include "../npu_e3_prefill/plug_prefill_e3.h"
#include "../prefill_recorrencias/gdn_blocos.h"
#include "../dflash2/kernels_dflash2.h"
#include "../mxfp4_delta_e8m0.h"
#include "../prefill_recorrencias/qsa_blocos.h"
#include "../../../host_win/prefill_grande.h"
#include "../dimensoes_modelo.h"


namespace megakernel::prefill_grande {


/** @llmdoc Pesos de um mixer HC; o final usa downN320 sem logits de injeção. */
struct PesosHC {
    const float* norma;
    const int8_t* baixo;
    const float* escalaBaixo;
    const int8_t* cima;
    const float* escalaCima;
};

/** @llmdoc Uma projeção canônica INT8[N,K]+F32[N] ou MXFP4[N,K/2]+E8M0[N,K/32] (+ cauda b|a INT8 opcional no modo sem_ab). */
struct PesosProjecao {
    const int8_t* peso = nullptr;
    const float* escala = nullptr;
    const uint8_t* pesoMXFP4 = nullptr;
    const uint8_t* escalaE8M0 = nullptr;
    const int8_t* pesoAB = nullptr;
    const float* escalaAB = nullptr;
};

/** @llmdoc Pesos e estados já vinculados pelo integrador, nunca alocados ou copiados aqui. */
struct CamadaPrefill {
    bool QSA;
    PesosHC HCAtencao;
    PesosHC HCMoE;
    PesosProjecao entrada;
    PesosProjecao saida;
    prefill_recorrencias::BuffersGDN GDN;
    prefill_recorrencias::ControleGDN controleGDN;
    uint32_t capacidadeRegistros;
    f3_qsahc::ParamPreparar prepararQSA;
    const uint16_t* roteador;
    const uint16_t* portaCompartilhada;
    moe_grande::Bancos especialistas;
};

/** @llmdoc Modelo B1 das48camadas; caches/estados devem ser os mesmos vínculos do decode. */
struct ModeloPrefill {
    const int8_t* embedding;
    const float* escalaEmbedding;
    std::array<CamadaPrefill, dimensoes_modelo::CAMADAS> camadas;
    PesosPLE PLE;
    uint16_t* historicoPLE;
    PesosHC finalHC;
    PesosProjecao cabeca;
};

/**
 * Dono opt-in dos eventos de grandes etapas da rota externa, nunca do modelo.
 * @llmdoc Cria todos os eventos antes de dimensionar Engram. Marcas adjacentes
 *   delimitam intervalos do mesmo stream, incluindo lacunas de submissão HOST,
 *   transferências e cessões NPU; não são tempo de computação ativa. Não soma
 *   classes nem substitui contadores físicos. Falha diagnóstica é retida até o
 *   fechamento normal da sessão, sem interromper a cadeia ou suas provas.
 *   A faixa prévia concentra os registros antes da antecipação sob guarda HOST;
 *   não mede etapas e conserva a pendência até o recibo normal MoE.
 *   Etapas amostradas preserva486handles temporizados, separa433prévios de53na
 *   cadeia e coleta52recortes; suas flags descrevem escopo, não custo NPU isolado.
 *   Subetapas amostradas é modo exclusivo separado:49intervalos internos GDN0/
 *   QSA3/HC/MoE e3agregados, com31subfronteiras além das485visitas externas.
 *   Conserva os mesmos486TIMED/433prévios/53reais; não prova GPU ativa.
 */
class PerfilEtapasPrefill final {
    static constexpr size_t INTERVALOS = 1 + 1 + dimensoes_modelo::CAMADAS * 10 + 3;
    static constexpr size_t INTERVALOS_AMOSTRADOS = 52;
    static constexpr size_t EVENTOS_PREVIOS_AMOSTRADOS = INTERVALOS - INTERVALOS_AMOSTRADOS;
    struct Etapa {
        const char* nome = nullptr;
        int32_t camada = -1;
        bool NPU = false;
        bool transferencia = false;
    };
    std::array<hipEvent_t, INTERVALOS + 1> eventos_{};
    std::array<Etapa, INTERVALOS> etapas_{};
    size_t marcas_ = 0, etapasVisitadas_ = 0;
    Etapa ultimaEtapa_{};
    uint64_t requisicao_ = 0, bloco_ = 0, blocosConcluidos_ = 0;
    int64_t posicao_ = 0;
    uint32_t linhas_ = 0;
    hipStream_t fluxo_ = nullptr;
    hipError_t erro_ = hipSuccess;
    bool pendente_ = false, falhou_ = false, fechada_ = false;
    const bool somenteReserva_;  ///< conserva handles e recibo, sem registros ou coleta temporal
    const bool somenteRegistros_;  ///< registra cada fronteira sem preencher a tabela ou coletar tempos
    const bool eventosSemTemporizacao_;  ///< altera somente a aquisição dos eventos adicionais, nunca os globais
    const bool somenteFaixaPrevia_;  ///< concentra registros antes da antecipação, sem marcas HIP na cadeia
    const bool etapasAmostradas_;  ///< conserva433registros prévios e mede52recortes com53eventos temporizados
    const bool subetapasAmostradas_;  ///< mapa exclusivo GDN0/QSA3, sem alterar o modo de grandes recortes
    size_t subfronteirasVisitadas_ = 0;  ///<31visitas internas/finais, independentes das485externas
    size_t tentativasAmostradas_ = 0, sucessosAmostrados_ = 0;
    bool finalAmostrado_ = false;
    size_t tentativasFaixaPrevia_ = 0, sucessosFaixaPrevia_ = 0;
    bool faixaPreviaIniciada_ = false, fronteiraFinalVisitada_ = false;
    size_t tentativasRegistros_ = 0, sucessosRegistros_ = 0;
    bool tentativaFinal_ = false;
    Etapa primeiraFronteiraErro_{};
    int64_t indicePrimeiroErro_ = -1;
    void* donoHOST_;
    void (*reterDono_)(void*);
    /**
     * Registra uma fronteira diagnóstica sem tabela de etapas ou coleta temporal.
     * @param indice ordinal do handle exclusivo desta fronteira no bloco
     * @param final verdadeiro somente para o evento final anterior à cerca existente
     * @return void
     * @llmdoc Cada chamada válida tenta seu próprio handle uma vez, inclusive após
     *   erro anterior; não repete a chamada falha. Conserva o primeiro erro/fronteira
     *   e invalida a observação, sem throw, nova fence ou alteração do cálculo.
     */
    void registrar_evento_sem_coleta(size_t indice, bool final) noexcept {
        const bool fronteiraValida = final ?
            indice == INTERVALOS && etapasVisitadas_ == INTERVALOS && !tentativaFinal_ :
            indice < INTERVALOS && !tentativaFinal_;
        hipError_t retorno = hipErrorInvalidValue;
        if (fronteiraValida) {
            pendente_ = true;
            ++tentativasRegistros_;
            if (final) tentativaFinal_ = true;
            retorno = hipEventRecord(eventos_[indice], fluxo_);
            if (retorno == hipSuccess) {
                ++sucessosRegistros_;
                if (final) fechada_ = true;
                else ++marcas_;
            }
        }
        if (retorno != hipSuccess) {
            falhou_ = true;
            if (erro_ == hipSuccess) {
                erro_ = retorno;
                primeiraFronteiraErro_ = ultimaEtapa_;
                indicePrimeiroErro_ = int64_t(indice);
            }
        }
    }
    /**
     * Publica o recibo dos registros, sem consultar eventos ou interpretar tempos.
     * @param observacaoValida verdadeiro somente após cálculo e registros completos cercados
     * @return void
     * @llmdoc Contadores representam retornos da API, não conclusão device. Só a
     *   cerca normal do mesmo fluxo limpa pendência; falha mantém validade zero.
     *   Índice -1 e fronteira ausente significam que nenhum erro foi registrado.
     *   A variante sem temporização declara sua flag e recursos opacos não
     *   equiparados aos eventos temporizados, sem inferir igualdade de consumo.
     */
    void registrar_observacao_registros(bool observacaoValida) noexcept {
        if (std::fprintf(stderr, "perfil_prefill modo=%s bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p observacao_valida=%u cerca_HIP_comprovada=%u pendente_HIP=%u etapas_HOST_visitadas=%zu tentativas_registros=%zu sucessos_registros=%zu registros_fronteiras=%zu tentativa_evento_final=%u evento_final_gravado=%u erro_HIP_eventos=%d indice_primeiro_erro=%lld fronteira_primeiro_erro=%s camada_primeiro_erro=%d tempos=nao_coletados cobertura_temporal=ausente%s\n",
            eventosSemTemporizacao_ ? "registros_sem_temporizacao" : "registros",
            (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
            reinterpret_cast<void*>(fluxo_), unsigned(observacaoValida), unsigned(!pendente_), unsigned(pendente_),
            etapasVisitadas_, tentativasRegistros_, sucessosRegistros_, marcas_, unsigned(tentativaFinal_),
            unsigned(fechada_), int(erro_), (long long)indicePrimeiroErro_,
            primeiraFronteiraErro_.nome ? primeiraFronteiraErro_.nome : "ausente", primeiraFronteiraErro_.camada,
            eventosSemTemporizacao_ ? " temporizacao_eventos=desabilitada flags_eventos=hipEventDisableTiming recursos_driver=opacos_nao_equiparados" : "") < 0)
            falhou_ = true;
        if (std::fflush(stderr)) falhou_ = true;
    }
    /**
     * Publica registros prévios sem atribuí-los às fronteiras do cálculo.
     * @param observacaoValida verdadeiro somente com faixa completa, visitas reais e recibo MoE
     * @return void
     * @llmdoc A cerca Engram existente é posterior à faixa; não limpa pendência
     *   deste dono. Somente o recibo normal MoE comprova sua conclusão aqui. Não
     *   consulta HIP, não declara evento final de cadeia e não interpreta tempos.
     */
    void registrar_observacao_faixa_previa(bool observacaoValida) noexcept {
        if (std::fprintf(stderr, "perfil_prefill modo=registros_faixa_previa bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p observacao_valida=%u faixa_previa_iniciada=%u tentativas_faixa_previa=%zu sucessos_faixa_previa=%zu etapas_HOST_visitadas=%zu fronteira_final_HOST_visitada=%u registros_intercalados=0 evento_final_cadeia_gravado=0 cerca_HIP_comprovada=%u pendente_HIP=%u erro_HIP_eventos=%d indice_primeiro_erro=%lld fronteira_primeiro_erro=%s camada_primeiro_erro=%d posicionamento=antes_programas_relogio_HOST_e_antecipacao_Engram cerca_Engram=existente_posterior_nao_libera_pendencia conclusao_exigida=recibo_MOE tempos=nao_coletados cobertura_temporal=ausente temporizacao_eventos=desabilitada flags_eventos=hipEventDisableTiming recursos_driver=opacos_nao_equiparados\n",
            (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
            reinterpret_cast<void*>(fluxo_), unsigned(observacaoValida), unsigned(faixaPreviaIniciada_),
            tentativasFaixaPrevia_, sucessosFaixaPrevia_, etapasVisitadas_, unsigned(fronteiraFinalVisitada_),
            unsigned(!pendente_), unsigned(pendente_), int(erro_), (long long)indicePrimeiroErro_,
            primeiraFronteiraErro_.nome ? primeiraFronteiraErro_.nome : "ausente", primeiraFronteiraErro_.camada) < 0)
            falhou_ = true;
        if (std::fflush(stderr)) falhou_ = true;
    }
    /**
     * Registra uma das53fronteiras temporizadas em handle exclusivo.
     * @param final verdadeiro somente na fronteira final anterior à cerca MoE
     * @return void
     * @llmdoc Os433handles prévios nunca entram nos intervalos. Cada tentativa
     *   consome seu ordinal, inclusive em erro, sem retry ou throw. Metadados
     *   dos52recortes acumulam cessões NPU e transferências das etapas visitadas.
     */
    void registrar_amostra(bool final) noexcept {
        const size_t indice = tentativasAmostradas_;
        const bool valida = faixaPreviaIniciada_ && !finalAmostrado_ &&
            (final ? indice == INTERVALOS_AMOSTRADOS && etapasVisitadas_ == INTERVALOS :
                     indice < INTERVALOS_AMOSTRADOS);
        hipError_t retorno = hipErrorInvalidValue;
        if (valida) {
            ++tentativasAmostradas_;
            if (final) finalAmostrado_ = true;
            else {
                const char* nome = ultimaEtapa_.camada >= 0 && std::strcmp(ultimaEtapa_.nome, "PLE") ?
                    "recorte_camada" :
                    !std::strcmp(ultimaEtapa_.nome, "entrada_embedding") ? "recorte_embedding" :
                    !std::strcmp(ultimaEtapa_.nome, "PLE") ? "recorte_PLE" :
                    !std::strcmp(ultimaEtapa_.nome, "norma_final") ? "recorte_norma_e_HC_finais" :
                    "recorte_cabeca_argmax_logits_e_copia";
                etapas_[indice] = {nome, ultimaEtapa_.camada, ultimaEtapa_.NPU, ultimaEtapa_.transferencia};
            }
            retorno = hipEventRecord(eventos_[EVENTOS_PREVIOS_AMOSTRADOS + indice], fluxo_);
            if (retorno == hipSuccess) ++sucessosAmostrados_;
        }
        if (retorno != hipSuccess) {
            falhou_ = true;
            if (erro_ == hipSuccess) {
                erro_ = retorno; primeiraFronteiraErro_ = ultimaEtapa_;
                indicePrimeiroErro_ = int64_t(EVENTOS_PREVIOS_AMOSTRADOS + indice);
            }
        }
    }
    /**
     * Publica contagens e cobertura exclusiva dos52recortes amostrados.
     * @param valida verdadeiro somente após todos os tempos válidos e cerca normal
     * @param intervalosValidos quantidade de intervalos efetivamente exportados sem erro
     * @return void
     * @llmdoc Não aprova logits ou desempenho de produção. Erro de API e pendência
     *   permanecem explícitos; nenhuma das485visitas HOST é apresentada como tempo.
     */
    void registrar_resumo_amostrado(bool valida, size_t intervalosValidos) noexcept {
        if (std::fprintf(stderr, "perfil_prefill modo=etapas_amostradas resumo_amostrado=1 bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p observacao_valida=%u etapas_HOST_visitadas=%zu tentativas_faixa_previa=%zu sucessos_faixa_previa=%zu tentativas_cadeia=%zu sucessos_cadeia=%zu evento_final_cadeia_gravado=%u intervalos_esperados=52 intervalos_validos=%zu cobertura=recortes_amostrados_52 cerca_HIP_comprovada=%u pendente_HIP=%u erro_HIP_eventos=%d indice_primeiro_erro=%lld fronteira_primeiro_erro=%s camada_primeiro_erro=%d temporizacao_eventos=habilitada recursos_driver=opacos_nao_equiparados numerica_logits=exige_confronto_pertinente\n",
            (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
            reinterpret_cast<void*>(fluxo_), unsigned(valida), etapasVisitadas_, tentativasFaixaPrevia_,
            sucessosFaixaPrevia_, tentativasAmostradas_, sucessosAmostrados_,
            unsigned(finalAmostrado_ && sucessosAmostrados_ == INTERVALOS_AMOSTRADOS + 1), intervalosValidos,
            unsigned(!pendente_), unsigned(pendente_), int(erro_), (long long)indicePrimeiroErro_,
            primeiraFronteiraErro_.nome ? primeiraFronteiraErro_.nome : "ausente", primeiraFronteiraErro_.camada) < 0)
            falhou_ = true;
        if (std::fflush(stderr)) falhou_ = true;
    }
    /**
     * Coleta somente os52intervalos da cadeia depois do recibo normal MoE.
     * @return void
     * @llmdoc A consulta não é fence nova; só ocorre após pendência limpa,433prévios,
     *   53registros da cadeia e485visitas. Tempos HIP incluem lacunas HOST, NPU e
     *   transferências conhecidas no recorte, nunca duração isolada desses agentes.
     */
    void exportar_amostras() noexcept {
        bool valida = !falhou_ && !pendente_ && erro_ == hipSuccess && faixaPreviaIniciada_ &&
            tentativasFaixaPrevia_ == EVENTOS_PREVIOS_AMOSTRADOS &&
            sucessosFaixaPrevia_ == EVENTOS_PREVIOS_AMOSTRADOS &&
            tentativasAmostradas_ == INTERVALOS_AMOSTRADOS + 1 &&
            sucessosAmostrados_ == INTERVALOS_AMOSTRADOS + 1 && finalAmostrado_ &&
            etapasVisitadas_ == INTERVALOS && blocosConcluidos_ + 1 == bloco_;
        size_t intervalosValidos = 0;
        if (valida) {
            erro_ = hipEventQuery(eventos_.back());
            valida = erro_ == hipSuccess;
            if (!valida) {
                primeiraFronteiraErro_ = {"consulta_evento_final_amostrado", -1, false, false};
                indicePrimeiroErro_ = int64_t(eventos_.size() - 1);
            }
        }
        if (valida) for (size_t indice = 0; indice < INTERVALOS_AMOSTRADOS; ++indice) {
            float intervalo = 0.0f;
            const auto retorno = hipEventElapsedTime(&intervalo,
                eventos_[EVENTOS_PREVIOS_AMOSTRADOS + indice],
                eventos_[EVENTOS_PREVIOS_AMOSTRADOS + indice + 1]);
            const auto& etapa = etapas_[indice];
            const bool intervaloValido = retorno == hipSuccess && std::isfinite(intervalo) && intervalo >= 0.0f;
            if (!intervaloValido) {
                falhou_ = true;
                if (erro_ == hipSuccess) {
                    erro_ = retorno == hipSuccess ? hipErrorInvalidValue : retorno;
                    primeiraFronteiraErro_ = etapa;
                    indicePrimeiroErro_ = int64_t(EVENTOS_PREVIOS_AMOSTRADOS + indice);
                }
                std::fprintf(stderr, "perfil_prefill modo=etapas_amostradas bloco=%llu requisicao=%llu p=%lld M=%u indice_intervalo=%zu intervalos_esperados=52 camada=%d etapa=%s valido=0 erro_HIP=%d intervalo_GPU_ms=ausente cobertura=recortes_amostrados_52\n",
                    (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
                    indice, etapa.camada, etapa.nome, int(erro_));
                continue;
            }
            ++intervalosValidos;
            if (std::fprintf(stderr, "perfil_prefill modo=etapas_amostradas bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p indice_intervalo=%zu intervalos_esperados=52 camada=%d etapa=%s valido=1 intervalo_GPU_ms=%.6f NPU_no_intervalo=%u transferencia_explicita=%u cobertura=recortes_amostrados_52 escopo=intervalo_stream_com_lacunas_HOST_NPU_transferencias_nao_computacao_ativa\n",
                (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
                reinterpret_cast<void*>(fluxo_), indice, etapa.camada, etapa.nome, double(intervalo),
                unsigned(etapa.NPU), unsigned(etapa.transferencia)) < 0) falhou_ = true;
        }
        valida = valida && !falhou_ && intervalosValidos == INTERVALOS_AMOSTRADOS;
        if (valida) ++blocosConcluidos_;
        else falhou_ = true;
        registrar_resumo_amostrado(valida, intervalosValidos);
    }
    /**
     * Registra uma fronteira do mapa finito sem tocar as visitas externas.
     * @param ponto identidade literal da fronteira realmente alcançada
     * @param camada identidade da fronteira, distinta da cobertura agregada
     * @param janela janela local ou -1 quando ausente
     * @param final verdadeiro somente no fechamento anterior à cerca normal
     * @return void
     * @throws Nenhuma; erros ficam retidos sem interromper o cálculo.
     * @llmdoc Exige sequência, camada e janela predeterminadas. Cada ponto usa
     *   handle exclusivo433..485; não consulta tempos nem acrescenta espera.
     */
    void registrar_subetapa(const char* ponto, int32_t camada, int32_t janela = -1, bool final = false) noexcept {
        const size_t indice = tentativasAmostradas_;
        bool valida = faixaPreviaIniciada_ && !finalAmostrado_ && indice < FRONTEIRAS_SUBETAPAS_PREFILL.size();
        if (valida) {
            const auto& esperada = FRONTEIRAS_SUBETAPAS_PREFILL[indice];
            int32_t janelaEsperada = -1;
            if (indice == 7 || indice == 8 || (indice >= 32 && indice <= 35)) janelaEsperada = 0;
            else if (indice >= 9 && indice <= 11) janelaEsperada = 15;
            else if ((indice >= 12 && indice <= 14) || (indice >= 37 && indice <= 40)) janelaEsperada = 31;
            else if (indice == 36) janelaEsperada = 16;
            valida = !std::strcmp(ponto, esperada.ponto) && camada == esperada.camada && janela == janelaEsperada &&
                (final ? indice == INTERVALOS_AMOSTRADOS && etapasVisitadas_ == INTERVALOS : indice < INTERVALOS_AMOSTRADOS);
        }
        hipError_t retorno = hipErrorInvalidValue;
        if (valida) {
            ++tentativasAmostradas_;
            if (final) finalAmostrado_ = true;
            else {
                const auto& fronteira = FRONTEIRAS_SUBETAPAS_PREFILL[indice];
                etapas_[indice] = {fronteira.etapa, fronteira.agregado ? -1 : fronteira.camada, false, false};
            }
            retorno = hipEventRecord(eventos_[EVENTOS_PREVIOS_AMOSTRADOS + indice], fluxo_);
            if (retorno == hipSuccess) ++sucessosAmostrados_;
        }
        if (retorno != hipSuccess) {
            falhou_ = true;
            if (erro_ == hipSuccess) {
                erro_ = retorno;
                primeiraFronteiraErro_ = {ponto, camada, false, false};
                indicePrimeiroErro_ = int64_t(EVENTOS_PREVIOS_AMOSTRADOS + indice);
            }
        }
    }
    /**
     * Encaminha a vista emprestada dos helpers para o dono vivo.
     * @param dono ponteiro não possuído para este perfil
     * @param ponto fronteira alcançada pelo helper
     * @param camada camada selecionada pelo executor
     * @param janela janela local ou -1
     * @return void
     * @throws Nenhuma; o perfil retém falhas até seu fechamento normal.
     * @llmdoc Conta somente as31subfronteiras, sem alterar485visitas externas.
     */
    static void receber_subfronteira(void* dono, const char* ponto, int32_t camada, int32_t janela) noexcept {
        auto* perfil = static_cast<PerfilEtapasPrefill*>(dono);
        ++perfil->subfronteirasVisitadas_;
        perfil->registrar_subetapa(ponto, camada, janela);
    }
    /**
     * Publica recibo exclusivo do mapa de subetapas.
     * @param valida verdadeiro somente com coleta completa e recibo normal
     * @param intervalosValidos intervalos exportados sem erro
     * @return void
     * @throws Nenhuma; falha de saída invalida a observação.
     * @llmdoc Não aprova numericamente logits nem atribui computação ativa.
     */
    void registrar_resumo_subetapas(bool valida, size_t intervalosValidos) noexcept {
        if (std::fprintf(stderr, "perfil_prefill modo=subetapas_amostradas_HOST_E3 plano=GDN0_QSA3_53 resumo_amostrado=1 bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p observacao_valida=%u etapas_HOST_visitadas=%zu subfronteiras_HOST_visitadas=%zu tentativas_faixa_previa=%zu sucessos_faixa_previa=%zu tentativas_cadeia=%zu sucessos_cadeia=%zu evento_final_cadeia_gravado=%u intervalos_esperados=52 intervalos_validos=%zu internos_esperados=49 agregados_esperados=3 cobertura=subetapas_GDN0_QSA3_49_internos_3_agregados cerca_HIP_comprovada=%u pendente_HIP=%u erro_HIP_eventos=%d indice_primeiro_erro=%lld fronteira_primeiro_erro=%s camada_primeiro_erro=%d temporizacao_eventos=habilitada numerica_logits=exige_confronto_211 NPU_device_ms=ausente DMA_isolada_ms=ausente\n",
            (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
            reinterpret_cast<void*>(fluxo_), unsigned(valida), etapasVisitadas_, subfronteirasVisitadas_,
            tentativasFaixaPrevia_, sucessosFaixaPrevia_, tentativasAmostradas_, sucessosAmostrados_,
            unsigned(finalAmostrado_ && sucessosAmostrados_ == INTERVALOS_AMOSTRADOS + 1), intervalosValidos,
            unsigned(!pendente_), unsigned(pendente_), int(erro_), (long long)indicePrimeiroErro_,
            primeiraFronteiraErro_.nome ? primeiraFronteiraErro_.nome : "ausente", primeiraFronteiraErro_.camada) < 0)
            falhou_ = true;
        if (std::fflush(stderr)) falhou_ = true;
    }
    /**
     * Coleta52pares adjacentes HIP após o recibo normal, sem reprocessar HOST.
     * @return void
     * @throws Nenhuma; erro ou ausência invalida a observação explicitamente.
     * @llmdoc Exporta49intervalos internos e3agregados, com metadados do mapa
     *   estático. Lacunas de submissão continuam incluídas. NPU/DMA isoladas
     *   permanecem ausentes; nenhum tempo é obtido por diferença entre capturas.
     */
    void exportar_subetapas() noexcept {
        bool valida = !falhou_ && !pendente_ && erro_ == hipSuccess && faixaPreviaIniciada_ &&
            tentativasFaixaPrevia_ == EVENTOS_PREVIOS_AMOSTRADOS && sucessosFaixaPrevia_ == EVENTOS_PREVIOS_AMOSTRADOS &&
            tentativasAmostradas_ == 53 && sucessosAmostrados_ == 53 && finalAmostrado_ &&
            etapasVisitadas_ == INTERVALOS && subfronteirasVisitadas_ == 31 && blocosConcluidos_ + 1 == bloco_;
        size_t intervalosValidos = 0;
        if (valida) {
            erro_ = hipEventQuery(eventos_.back());
            valida = erro_ == hipSuccess;
            if (!valida) {
                primeiraFronteiraErro_ = {"consulta_evento_final_subetapas", -1, false, false};
                indicePrimeiroErro_ = 485;
            }
        }
        if (valida) for (size_t indice = 0; indice < INTERVALOS_AMOSTRADOS; ++indice) {
            float intervalo = 0.0f;
            const auto retorno = hipEventElapsedTime(&intervalo, eventos_[433 + indice], eventos_[434 + indice]);
            const bool intervaloValido = retorno == hipSuccess && std::isfinite(intervalo) && intervalo >= 0.0f;
            const auto& fronteira = FRONTEIRAS_SUBETAPAS_PREFILL[indice];
            const auto& etapa = etapas_[indice];
            char duracao[64] = "ausente";
            if (intervaloValido) {
                ++intervalosValidos;
                std::snprintf(duracao, sizeof duracao, "%.6f", double(intervalo));
            } else {
                falhou_ = true;
                if (erro_ == hipSuccess) {
                    erro_ = retorno == hipSuccess ? hipErrorInvalidValue : retorno;
                    primeiraFronteiraErro_ = etapa;
                    indicePrimeiroErro_ = int64_t(433 + indice);
                }
            }
            if (std::fprintf(stderr, "perfil_prefill modo=subetapas_amostradas_HOST_E3 plano=GDN0_QSA3_53 bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p indice_intervalo=%zu evento_inicial=%zu evento_final=%zu handle_inicial=%zu handle_final=%zu intervalos_esperados=52 camada=%d etapa=%s primeira_janela=%d ultima_janela=%d primeira_linha=%d ultima_linha=%d kernels=%d agregado=%u valido=%u erro_HIP=%d intervalo_GPU_ms=%s NPU_no_intervalo=%u transferencia_explicita=%u cobertura=subetapas_GDN0_QSA3_49_internos_3_agregados escopo=intervalo_stream_HIP_nao_computacao_ativa NPU_device_ms=ausente DMA_isolada_ms=ausente\n",
                (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
                reinterpret_cast<void*>(fluxo_), indice, indice, indice + 1, 433 + indice, 434 + indice,
                etapa.camada, fronteira.etapa, fronteira.primeiraJanela, fronteira.ultimaJanela,
                fronteira.primeiraJanela < 0 ? -1 : fronteira.primeiraJanela * 64,
                fronteira.ultimaJanela < 0 ? -1 : (fronteira.ultimaJanela + 1) * 64 - 1,
                fronteira.kernels, unsigned(fronteira.agregado), unsigned(intervaloValido),
                int(intervaloValido ? hipSuccess : erro_), duracao, unsigned(etapa.NPU), unsigned(etapa.transferencia)) < 0)
                falhou_ = true;
        }
        valida = valida && !falhou_ && intervalosValidos == INTERVALOS_AMOSTRADOS;
        if (valida) ++blocosConcluidos_;
        else falhou_ = true;
        registrar_resumo_subetapas(valida, intervalosValidos);
    }
public:
    /**
     * Adquire os descritores reais antes do orçamento do nível quente.
     * @param donoHOST dono externo que vive antes do try e durante os catches
     * @param reterDono fronteira fatal existente do HOST, sem retorno com pendência
     * @param somenteReserva verdadeiro conserva aquisição sem registrar/coletar eventos de etapas
     * @param somenteRegistros verdadeiro registra fronteiras sem tabela de etapas ou coleta temporal
     * @param eventosSemTemporizacao desabilita temporização na aquisição para registros intercalados ou prévios
     * @param somenteFaixaPrevia concentra os registros antes da antecipação sob a guarda HOST
     * @param etapasAmostradas mede52recortes com53handles temporizados na cadeia e433prévios
     * @param subetapasAmostradas seleciona mapa exclusivo GDN0/QSA3 com o mesmo orçamento
     * @return dono com capacidade exata para as 48 camadas e fases globais
     * @throws std::runtime_error criação recusada, dono ausente ou modos diagnósticos incompatíveis
     * @llmdoc Não atribui bytes fictícios ao driver; a memória opaca será observada
     *   pela consulta HIP real do dono HOST, depois da aquisição. Registros e reserva
     *   são modos exclusivos; ambos preservam as 486 aquisições pré-Engram.
     *   A variante sem temporização muda somente a flag dos eventos adicionais;
     *   não equipara seus recursos internos aos temporizados nem altera os globais.
     */
    PerfilEtapasPrefill(void* donoHOST, void (*reterDono)(void*), bool somenteReserva = false,
                        bool somenteRegistros = false, bool eventosSemTemporizacao = false,
                        bool somenteFaixaPrevia = false, bool etapasAmostradas = false,
                        bool subetapasAmostradas = false)
        : somenteReserva_(somenteReserva), somenteRegistros_(somenteRegistros),
          eventosSemTemporizacao_(eventosSemTemporizacao), somenteFaixaPrevia_(somenteFaixaPrevia),
          etapasAmostradas_(etapasAmostradas), subetapasAmostradas_(subetapasAmostradas),
          donoHOST_(donoHOST), reterDono_(reterDono) {
        if (subetapasAmostradas_ && (etapasAmostradas_ || somenteReserva_ || somenteRegistros_ || eventosSemTemporizacao_ || somenteFaixaPrevia_))
            throw std::runtime_error("perfil prefill: subetapas amostradas exigem modo exclusivo temporizado");
        if (etapasAmostradas_ && (somenteReserva_ || somenteRegistros_ || eventosSemTemporizacao_ || somenteFaixaPrevia_))
            throw std::runtime_error("perfil prefill: etapas amostradas exigem modo exclusivo temporizado");
        if (somenteFaixaPrevia_ && (somenteReserva_ || somenteRegistros_ || !eventosSemTemporizacao_))
            throw std::runtime_error("perfil prefill: faixa prévia exige modo exclusivo sem temporização");
        if (eventosSemTemporizacao_ && !somenteRegistros_ && !somenteFaixaPrevia_)
            throw std::runtime_error("perfil prefill: eventos sem temporização exigem modo de registros");
        if (somenteReserva_ && somenteRegistros_)
            throw std::runtime_error("perfil prefill: reserva e registros são modos exclusivos");
        if (!donoHOST_ || !reterDono_)
            throw std::runtime_error("perfil prefill exige dono HOST forte e fronteira fatal");
        for (auto& evento : eventos_) {
            const auto erro = eventosSemTemporizacao_ ?
                hipEventCreateWithFlags(&evento, hipEventDisableTiming) : hipEventCreate(&evento);
            if (erro != hipSuccess) {
                for (auto criado : eventos_) if (criado) (void)hipEventDestroy(criado);
                moe_grande::exigir_HIP(erro);
            }
        }
    }
    /**
     * Barra desenrolamento do grafo de donos se faltou a cerca normal.
     * @return void somente sem eventos pendentes
     * @llmdoc Encaminha ao gate fatal do HOST externo, preservando sessão e pais
     *   antes de qualquer liberação. Não consulta hardware nem cria outra fence.
     */
    void reter_se_pendente() { if (pendente_) reterDono_(donoHOST_); }
    /**
     * Libera somente descritores sem consumidor pendente.
     * @return void
     * @llmdoc Em erro sem cerca normal bloqueia no gate HOST antes de liberar
     *   handles; não sincroniza nem usa término do processo como prova de conclusão.
     */
    ~PerfilEtapasPrefill() {
        reter_se_pendente();
        for (auto evento : eventos_) if (evento) {
            const auto erro = hipEventDestroy(evento);
            if (erro != hipSuccess)
                std::fprintf(stderr, "perfil_prefill liberar_evento_erro=%d\n", int(erro));
        }
    }
    PerfilEtapasPrefill(const PerfilEtapasPrefill&) = delete;
    PerfilEtapasPrefill& operator=(const PerfilEtapasPrefill&) = delete;
    /**
     * Arma a identidade do bloco antes de qualquer registro HIP.
     * @param requisicao identidade externa real
     * @param posicao primeira posição absoluta p
     * @param linhas M real do bloco
     * @param fluxo stream da cadeia externa
     * @return void
     * @throws std::runtime_error tentativa de reutilizar eventos ainda pendentes
     * @llmdoc Só admite reuso após concluir() receber a cerca normal já existente.
     *   Arma pendência antes da antecipação assíncrona e de qualquer registro HIP,
     *   também no modo reserva. O chamador instala a guarda lexical antes de submeter.
     */
    void iniciar(uint64_t requisicao, int64_t posicao, uint32_t linhas, hipStream_t fluxo) {
        if (pendente_) throw std::runtime_error("perfil prefill ainda pendente; reuso recusado");
        if (subetapasAmostradas_ && (linhas != 2048 || (posicao != 0 && posicao != 2048)))
            throw std::runtime_error("subetapas prefill exigem os dois blocosM2048 do recorte4k");
        subfronteirasVisitadas_ = 0;
        requisicao_ = requisicao; posicao_ = posicao; linhas_ = linhas; fluxo_ = fluxo;
        marcas_ = 0; etapasVisitadas_ = 0; ultimaEtapa_ = {};
        erro_ = hipSuccess; fechada_ = false; ++bloco_;
        if (somenteRegistros_ || somenteFaixaPrevia_ || etapasAmostradas_ || subetapasAmostradas_) {
            tentativasRegistros_ = 0; sucessosRegistros_ = 0; tentativaFinal_ = false;
            primeiraFronteiraErro_ = {}; indicePrimeiroErro_ = -1;
        }
        if (somenteFaixaPrevia_ || etapasAmostradas_ || subetapasAmostradas_) {
            tentativasFaixaPrevia_ = 0; sucessosFaixaPrevia_ = 0;
            faixaPreviaIniciada_ = false; fronteiraFinalVisitada_ = false;
            tentativasAmostradas_ = 0; sucessosAmostrados_ = 0; finalAmostrado_ = false;
        }
        pendente_ = true;
    }
    /**
     * Registra a faixa prévia antes da antecipação e dos kernels do bloco.
     * @return void
     * @llmdoc O wrapper chama dentro do try após instalar a guarda lexical e antes
     *   de preparar programas, iniciar relógio HOST ou submeter o hash Engram. Não
     *   espera eventos nem limpa pendência: preserva as cercas Engram/MoE existentes.
     *   Erro é retido, sem throw ou retry; contadores não simulam visitas de etapas.
     *   Em etapas amostradas, registra somente433handles prévios; os53restantes
     *   pertencem às fronteiras reais e são os únicos usados na coleta temporal.
     *   Nos outros modos não chama HIP nem modifica os contadores.
     */
    void registrar_faixa_previa() noexcept {
        if (!somenteFaixaPrevia_ && !etapasAmostradas_ && !subetapasAmostradas_) return;
        ultimaEtapa_ = {"faixa_previa", -1, false, false};
        if (!pendente_ || !bloco_ || faixaPreviaIniciada_ || etapasVisitadas_) {
            falhou_ = true;
            if (erro_ == hipSuccess) {
                erro_ = hipErrorInvalidValue;
                primeiraFronteiraErro_ = ultimaEtapa_;
                indicePrimeiroErro_ = -1;
            }
            return;
        }
        faixaPreviaIniciada_ = true;
        const size_t quantidade = (etapasAmostradas_ || subetapasAmostradas_) ? EVENTOS_PREVIOS_AMOSTRADOS : eventos_.size();
        for (size_t indice = 0; indice < quantidade; ++indice) {
            ++tentativasFaixaPrevia_;
            const auto retorno = hipEventRecord(eventos_[indice], fluxo_);
            if (retorno == hipSuccess) ++sucessosFaixaPrevia_;
            else {
                falhou_ = true;
                if (erro_ == hipSuccess) {
                    erro_ = retorno;
                    primeiraFronteiraErro_ = ultimaEtapa_;
                    indicePrimeiroErro_ = int64_t(indice);
                }
            }
        }
    }
    /**
     * Obtém uma vista não possuidora somente para as duas camadas amostradas.
     * @param camada índice real da camada que receberá o helper
     * @return ObservacaoSubetapasPrefill vazia fora do modo/mapa explícitos
     * @throws Nenhuma; não consulta HIP ou aloca recursos.
     * @llmdoc O executor mantém este dono vivo até a conclusão normal. A vista
     *   não atravessa threads nem entra em parâmetros dos kernels numéricos.
     */
    ObservacaoSubetapasPrefill observar_subetapas(int32_t camada) noexcept {
        if (!subetapasAmostradas_ || (camada != 0 && camada != 3)) return {};
        return {this, receber_subfronteira, camada};
    }
    /**
     * Marca a fronteira anterior à etapa no mesmo stream.
     * @param nome tag PT da etapa realmente enfileirada
     * @param camada índice0..47 ou -1 para etapa global
     * @param NPU cessão real que pode incluir espera HOST e transporte
     * @param transferencia intervalo contém cópia explícita conhecida
     * @return void
     * @llmdoc Arma pendência antes da API. Qualquer falha fica explícita no recibo
     *   após a cerca, sem throw que desfaça buffers em uso ou relaxe o cálculo.
     *   Em reserva, conserva só a última fronteira HOST visitada, sem registrar evento.
     *   Em registros, usa o ordinal HOST para tentar um handle distinto sem preencher
     *   etapas_; erro anterior não suprime os registros das fronteiras seguintes.
     *   Em faixa prévia, visita somente a fronteira HOST, sem registro intercalado.
     *   Em amostradas, seleciona embedding/PLE/48camadas/norma final/cabeça;
     *   as demais visitas só acumulam escopo NPU/transferências do recorte aberto.
     */
    void marcar(const char* nome, int32_t camada, bool NPU = false, bool transferencia = false) noexcept {
        ultimaEtapa_ = {nome, camada, NPU, transferencia}; ++etapasVisitadas_;
        if (somenteReserva_ || somenteFaixaPrevia_) return;
        if (subetapasAmostradas_) {
            if (!std::strcmp(nome, "entrada_embedding") || camada == 0 || camada == 3)
                registrar_subetapa(nome, camada);
            if (tentativasAmostradas_ && tentativasAmostradas_ <= INTERVALOS_AMOSTRADOS) {
                auto& etapa = etapas_[tentativasAmostradas_ - 1];
                etapa.NPU = etapa.NPU || NPU;
                etapa.transferencia = etapa.transferencia || transferencia;
            }
            return;
        }
        if (etapasAmostradas_) {
            if (!std::strcmp(nome, "entrada_embedding") || !std::strcmp(nome, "PLE") ||
                !std::strcmp(nome, "norma_atencao") || !std::strcmp(nome, "norma_final") ||
                !std::strcmp(nome, "saida_cabeca_argmax_logits_opcionais"))
                registrar_amostra(false);
            if (tentativasAmostradas_ && tentativasAmostradas_ <= INTERVALOS_AMOSTRADOS) {
                auto& etapa = etapas_[tentativasAmostradas_ - 1];
                etapa.NPU = etapa.NPU || NPU;
                etapa.transferencia = etapa.transferencia || transferencia;
            }
            return;
        }
        if (somenteRegistros_) {
            registrar_evento_sem_coleta(etapasVisitadas_ - 1, false);
            return;
        }
        if (erro_ != hipSuccess) return;
        if (marcas_ >= INTERVALOS || fechada_) { erro_ = hipErrorInvalidValue; falhou_ = true; return; }
        etapas_[marcas_] = {nome, camada, NPU, transferencia};
        pendente_ = true;
        erro_ = hipEventRecord(eventos_[marcas_], fluxo_);
        if (erro_ != hipSuccess) { falhou_ = true; return; }
        ++marcas_;
    }
    /**
     * Fecha a última etapa antes da cerca normal de controleFalha.
     * @return void
     * @llmdoc Não acrescenta sincronização. A cópia do argmax permanece no intervalo de saída, explicitamente declarada
     *   no recibo. Em reserva,
     *   visita a fronteira HOST sem gravar evento final ou declarar intervalo.
     *   Em registros, tenta o handle485 após as 485 fronteiras, mesmo com erro
     *   anterior; sucesso do evento final não apaga o primeiro erro da observação.
     *   Em faixa prévia, registra somente a visita HOST final, sem gravar evento
     *   ou atribuir ao último handle prévio o significado de fechamento do cálculo.
     *   Em amostradas, tenta o53ºevento da cadeia após52fronteiras selecionadas;
     *   não consulta tempos antes do recibo normal MoE.
     */
    void fechar() noexcept {
        ultimaEtapa_ = {"cerca_final_e_validacao_MOE", -1, false, true};
        if (subetapasAmostradas_) { registrar_subetapa(ultimaEtapa_.nome, -1, -1, true); return; }
        if (etapasAmostradas_) { registrar_amostra(true); return; }
        if (somenteFaixaPrevia_) { fronteiraFinalVisitada_ = true; return; }
        if (somenteReserva_) return;
        if (somenteRegistros_) {
            registrar_evento_sem_coleta(INTERVALOS, true);
            return;
        }
        if (erro_ != hipSuccess) return;
        pendente_ = true;
        erro_ = hipEventRecord(eventos_[marcas_], fluxo_);
        fechada_ = erro_ == hipSuccess;
        if (erro_ != hipSuccess) falhou_ = true;
    }
    /**
     * Consome somente o recibo concreto da cerca HIP do mesmo fluxo.
     * @param recibo retorno da conclusão existente, independente da validação do latch
     * @return void
     * @llmdoc Cerca hipSuccess cobre os eventos anteriores mesmo se o latch depois
     *   lançar erro semântico. Não conclui capacidades XRT/NPU ou outro owner.
     *   Recibo ausente, falho ou de outro fluxo nunca limpa pendência.
     */
    void concluir(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (recibo.cercaConcluida && recibo.retornoHIP == hipSuccess && recibo.fluxo == fluxo_)
            pendente_ = false;
        else falhou_ = true;
    }
    /** Formata somente o resumo inteiro produzido na GPU para uma fonte da norma.
     * @param fonte nome da fonte, ramo e tipo reais
     * @param resumo payload cru relido após a cerca existente
     * @return void
     * @throws Nenhuma; falha de impressão invalida o diagnóstico.
     * @llmdoc Presença ausente não é contagem zero. Campos presentes são crus;
     * a validade da associação é declarada pela linha externa, sem calcular floats.
     */
    void registrar_resumo_norma(const char* fonte, const moe_grande::ResumoNaoFinitosMOE& resumo) noexcept {
        char elementos[32] = "ausente", quantidade[32] = "ausente";
        char primeiroIndice[32] = "ausente", primeirosBits[32] = "ausente";
        if (resumo.presente == 1) {
            std::snprintf(elementos,sizeof elementos,"%u",resumo.elementos);
            std::snprintf(quantidade,sizeof quantidade,"%u",resumo.naoFinitos);
            if (resumo.naoFinitos) {
                std::snprintf(primeiroIndice,sizeof primeiroIndice,"%u",resumo.primeiroIndice);
                std::snprintf(primeirosBits,sizeof primeirosBits,"%08x",resumo.primeirosBits);
            }
        }
        if (std::fprintf(stderr," %s_presente=%u %s_elementos=%s %s_nao_finitos=%s %s_primeiro_indice=%s %s_primeiros_bits=%s",
            fonte,resumo.presente,fonte,elementos,fonte,quantidade,fonte,primeiroIndice,fonte,primeirosBits) < 0) falhou_ = true;
    }

    /** Formata classes GPU por inteiros, sem tratar ausência como finitude.
     * @param fonte nome contratual do vetor F32
     * @param resumo classes e primeiro padrão cru calculados pela GPU
     * @return void
     * @throws Nenhuma; falha de impressão invalida o diagnóstico.
     * @llmdoc Não converte bits para float nem infere sigmoid, overflow ou causa. */
    void registrar_classes_fontes_QSA(const char* fonte, const moe_grande::ResumoClassesF32QSAHCMOE& resumo) noexcept {
        if (resumo.presente != 1) {
            if (std::fprintf(stderr," %s_presente=%u %s_resumo=ausente",fonte,resumo.presente,fonte) < 0) falhou_ = true;
            return;
        }
        if (std::fprintf(stderr," %s_presente=1 %s_elementos=%u %s_NaN=%u %s_inf_positivo=%u %s_inf_negativo=%u %s_primeiro_indice=%u %s_primeiros_bits=%08x",
            fonte,fonte,resumo.elementos,fonte,resumo.quantidadeNaN,fonte,resumo.infinitosPositivos,
            fonte,resumo.infinitosNegativos,fonte,resumo.primeiroIndice,fonte,resumo.primeirosBits) < 0) falhou_ = true;
    }

    /** Emite identidade atual507 sem consultar GPU ou dados fora da cerca.
     * @param prefixo família literal da linha
     * @param recibo identidade armada e recibo real do fluxo
     * @param escopo verdadeiro somente para p0/M2048/camada3
     * @param cercado cercaHIP já comprovada
     * @return void
     * @throws Nenhuma; erro de impressão invalida a observação.
     * @llmdoc Contextos são inteiros do pedido atual, nunca herdados de p0. */
    void registrar_identidade_produtores_QSA(const char* prefixo, const moe_grande::ReciboConclusaoMOE& recibo,
        bool escopo, bool cercado) noexcept {
        const auto& id=recibo.identidadeHC;
        if (std::fprintf(stderr,"%s modo=produtores_QSA_HC_camada3 bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u camada=%u contexto_anterior=%lld contexto_ultimo=%lld escopo=%u erros_contrato=%u cerca_HIP_comprovada=%u",
            prefixo,(unsigned long long)bloco_,(unsigned long long)id.chamada,(unsigned long long)id.requisicao,
            (long long)id.posicao,id.tokens,id.camada,(long long)id.contextoAnterior,(long long)id.contextoUltimo,
            unsigned(escopo),cercado ? recibo.diagnosticoProdutoresQSA.errosContrato : 0u,unsigned(cercado))<0) falhou_=true;
    }
    /** Emite todos os campos crus do resumoBF16 existente, inclusive ausência.
     * @param fonte nome literal do vetor
     * @param resumo payload GPU ou registro vazio explícito
     * @return void
     * @throws Nenhuma; erro de saída invalida a observação.
     * @llmdoc Presente0 é ausência; primeiroIndice=elementos/bits0 indica finito
     * apenas com presente1. Não converte bits nem recalcula valores. */
    void registrar_BF16_produtores_QSA(const char* fonte, const moe_grande::ResumoNaoFinitosMOE& resumo) noexcept {
        if (std::fprintf(stderr," %s_presente=%u %s_elementos=%u %s_nao_finitos=%u %s_primeiro_indice=%u %s_primeiros_bits=%08x",
            fonte,resumo.presente,fonte,resumo.elementos,fonte,resumo.naoFinitos,fonte,resumo.primeiroIndice,fonte,resumo.primeirosBits)<0) falhou_=true;
    }
    /** Exporta três linhas516 somente com leituraHOST protegida após a cerca.
     * @param recibo metadados e prefixo507 já copiados no destino histórico
     * @param dono destinoheap externo estável, nulo nos modos históricos
     * @return void
     * @throws Nenhuma; falhas de impressão/completude invalidam o perfil.
     * @llmdoc Fontes ausentes não são finitas. O fluxo tem16hex sem0x, inclusive
     * streamdefaultzero válido. SnapshotATENCAO não certifica cargas originais. */
    void registrar_HC_atencao(const moe_grande::ReciboConclusaoMOE& recibo,
        moe_grande::DonoHOSTHCAtencao* dono) noexcept {
        if (!dono) return;
        const auto& id=recibo.identidadeHC;
        const bool escopo=id.chamada && id.requisicao==requisicao_ && id.posicao==posicao_ &&
            id.tokens==linhas_ && id.posicao==0 && id.tokens==2048 && id.camada==3;
        const bool cercado=dono->estado && dono->chamada==id.chamada && dono->fluxo==fluxo_ &&
            recibo.fluxo==fluxo_ && recibo.cercaConcluida && recibo.retornoHIP==hipSuccess &&
            dono->cercaComprovada && !dono->pendenteFonte && dono->estadoD2H==2 && !dono->leitores;
        std::optional<moe_grande::LeituraHCAtencao> leitura;
        if (cercado) leitura.emplace(*dono);
        char fluxo[32]="ausente";
        if (dono->estado) std::snprintf(fluxo,sizeof fluxo,"%016llx",
            (unsigned long long)reinterpret_cast<uintptr_t>(dono->fluxo));
        /** Imprime identidade atual sem tocar payloadGPU ou inferir stream ausente.
         * @param tipo família compartilhado ou token
         * @return void
         * @throws Nenhuma; erro de saída é retido.
         * @llmdoc Certificação de fluxo exige a mesma cerca real do executor. */
        const auto cabecalho=[&](const char* tipo) {
            if (std::fprintf(stderr,"prefill_HC_atencao modo=HC_atencao_produtores_QSA_camada3 tipo=%s bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u camada=3 contexto_anterior=%lld contexto_ultimo=%lld origem=1 versao=516 escopo=%u fluxo=%s fluxo_conferido=%u cerca_HIP_comprovada=%u estado_D2H=%u retorno_HIP_D2H=%u",
                tipo,(unsigned long long)bloco_,(unsigned long long)id.chamada,(unsigned long long)id.requisicao,
                (long long)id.posicao,id.tokens,(long long)id.contextoAnterior,(long long)id.contextoUltimo,
                unsigned(escopo),fluxo,unsigned(cercado),unsigned(cercado),dono->estadoD2H,dono->retornoHIPD2H)<0) falhou_=true;
        };
        static constinit const moe_grande::RegistroPesosHCAtencao pesosAusentes{};
        static constinit const moe_grande::RegistroHCAtencao tokenAusente{};
        static constinit const moe_grande::RegistroProjecaoEntradaQSA projecaoAusente{};
        static constinit const moe_grande::RegistroRoteamentoInvalidoMOE rotaAusente{};
        const auto& pesos=escopo && cercado ? dono->dados.pesosAtencao : pesosAusentes;
        const bool pesosValidos=escopo && cercado && moe_grande::conferir_pesos_HC_atencao(pesos,id);
        cabecalho("compartilhado");
        if (std::fprintf(stderr," estado=%u valido=%u",pesos.estado,unsigned(pesosValidos))<0) falhou_=true;
        for (uint32_t ramo=0;ramo<dimensoes_modelo::HC_RAMOS;++ramo) {
            char nome[64]; std::snprintf(nome,sizeof nome,"peso_norma_r%u_F32",ramo);
            registrar_BF16_produtores_QSA(nome,pesos.pesoNormaF32[ramo]);
        }
        registrar_BF16_produtores_QSA("escala_baixo_F32",pesos.escalaBaixoF32);
        registrar_BF16_produtores_QSA("escala_injecao_F32",pesos.escalaInjecaoF32);
        registrar_BF16_produtores_QSA("escala_cima_F32",pesos.escalaCimaF32);
        if (std::fprintf(stderr,"\n")<0) falhou_=true;
        const uint32_t classes[]{moe_grande::ID_REPETIDO,moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO","PESO_INVALIDO"};
        for (uint32_t classe=0;classe<2;++classe) {
            const auto& rota=cercado ? (classe ? recibo.diagnostico.primeiroPesoInvalido : recibo.diagnostico.primeiroIDRepetido) : rotaAusente;
            const auto& token=escopo && cercado ? (classe ? dono->dados.primeiroPesoInvalido : dono->dados.primeiroIDRepetido) : tokenAusente;
            const auto& projecao=escopo && cercado ? (classe ? recibo.diagnosticoProdutoresQSA.primeiroPesoInvalido.projecao : recibo.diagnosticoProdutoresQSA.primeiroIDRepetido.projecao) : projecaoAusente;
            const bool exigido=cercado && (recibo.erroDados & classes[classe]);
            const bool identidade=escopo && cercado && token.token==rota.token &&
                moe_grande::mesma_identidade_HC_atencao(token.identidade,id) &&
                moe_grande::mesma_identidade_HC(projecao.identidade,id) && projecao.token==rota.token;
            const bool valido=pesosValidos && exigido && recibo.diagnosticoConferido &&
                !(recibo.bitsTestemunhosIncompletos & classes[classe]) &&
                moe_grande::conferir_token_HC_atencao(token,projecao,rota,id);
            if (escopo && (!pesosValidos || (exigido && !valido))) falhou_=true;
            cabecalho("token");
            if (std::fprintf(stderr," classe=%s exigido=%u token=%u estado_rota=%u estado_P0=%u identidade_conferida=%u estado=%u valido=%u",
                nomes[classe],unsigned(exigido),rota.token,rota.estado,projecao.estadoP0,unsigned(identidade),token.estado,unsigned(valido))<0) falhou_=true;
            for (uint32_t ramo=0;ramo<dimensoes_modelo::HC_RAMOS;++ramo) {
                char nome[64]; std::snprintf(nome,sizeof nome,"residuo_r%u_F32",ramo);
                registrar_BF16_produtores_QSA(nome,token.residuoF32[ramo]);
                std::snprintf(nome,sizeof nome,"normado_r%u_BF16",ramo);
                registrar_BF16_produtores_QSA(nome,token.normadoBF16[ramo]);
                std::snprintf(nome,sizeof nome,"injecao_r%u_F32",ramo);
                registrar_BF16_produtores_QSA(nome,token.injecaoF32[ramo]);
            }
            registrar_BF16_produtores_QSA("baixo_BF16",token.baixoBF16);
            registrar_BF16_produtores_QSA("P0_entrada_BF16",projecao.entradaBF16);
            if (std::fprintf(stderr,"\n")<0) falhou_=true;
        }
        if (std::fflush(stderr)) falhou_=true;
    }

    /** Exporta um testemunho535 e sua releitura do mesmo endereço antesHCcima.
     * @param recibo identidade real e cerca normal da mesma cadeia
     * @param dono destino5024bytes separado, nulo fora do novo opt-in
     * @return void
     * @throws Nenhuma; falha de impressão ou completude invalida o diagnóstico.
     * @llmdoc Nunca lê D2H inconclusiva. Ausência não significa finitude, máscara
     * não é quietude e CASnão identifica vencedor de rota ou primeiro produtor.
     * BitsF32 são os registradores capturados, sem recomputaçãoHOST. Percurso535
     * completo exige entrada integral,64finalizadores e64contadores zerados no
     * snapshotGPU, sem certificar quietude geral. Campos de percurso são emitidos
     * também com estadoNaN0; em escopo, ausência exige percurso completo. Fora
     * do escopo mantém ausência cercada somente com payload e percurso zerados.
     * Emite64linhas inteiras dos retornos/sinais crus por ladrilho, sem rejeitar
     * anterior fora0..7. Arrays ficam zerados na emissão foraescopo ou semcerca;
     * emescopo, ausênciaNaN não exige arrays zerados nem certifica finitude.
     * Snapshot535 exige máscara integral para completude, não valoreszero; os
     * valorescrus apósHIPmemset são salvos ANTES do store0 explícito535. Valores
     * altos preservam evidência da rotaHIP, não negativo automático do candidato.
     * Publicação535 admite somente os blocos p0/p2048 deM2048, com identidade
     * real independente por bloco; a emissão516/P0 histórica conserva escopo p0.
     * Qualificação535 exige também64sentinelas gravadas/relidas no controleDISJUNTO
     * anteriores[0..63] antesHIPmemset, nunca nos contadores reais. A máscara
     * independente não exige snapshotzero nem identifica autoria de outro conteúdo.
     * BaseSentinela|índice pertence ao alvoDISJUNTO; apos_zeragem é dos contadores reais. */
    void registrar_HC_baixo_publicacao(const moe_grande::ReciboConclusaoMOE& recibo,
        moe_grande::DonoHOSTPublicacaoHCAtencao* dono) noexcept {
        if (!dono) return;
        auto& pai=*dono->donoAtencao;
        const auto& id=recibo.identidadeHC;
        const bool escopo=id.chamada && id.requisicao==requisicao_ && id.posicao==posicao_ &&
            id.tokens==linhas_ && (id.posicao==0 || id.posicao==2048) && id.tokens==2048 && id.camada==3;
        const bool cercado=pai.estado && pai.chamada==id.chamada && pai.fluxo==fluxo_ &&
            dono->chamada==id.chamada && dono->fluxo==fluxo_ && dono->estadoD2H==2 &&
            !dono->retornoHIPD2H && recibo.fluxo==fluxo_ && recibo.cercaConcluida &&
            recibo.retornoHIP==hipSuccess && pai.cercaComprovada && !pai.pendenteFonte &&
            pai.estadoD2H==2 && !pai.leitores;
        std::optional<moe_grande::LeituraHCAtencao> leitura;
        if (cercado) leitura.emplace(pai);
        static constinit const moe_grande::RegistroPublicacaoHCAtencao ausente{};
        const auto& registro=cercado ? dono->dados : ausente;
        const bool percursoCompleto=escopo && cercado && sizeof(registro)==5024 &&
            registro.mascaraSentinelas==UINT64_MAX && registro.mascaraAposZeragem==UINT64_MAX &&
            registro.mascaraEntrada==UINT64_MAX && registro.mascaraLadrilhos==UINT64_MAX &&
            registro.finalizadoresObservados==64 && !registro.contadoresNaoZerados;
        const bool valido=percursoCompleto && moe_grande::conferir_registro_publicacao_HC(registro,id) &&
            registro.estadoReleitura==2 && registro.releituraBF16Bits<=0xffffu;
        const bool vazio=!registro.estado && moe_grande::mesma_identidade_HC(registro.identidade,ausente.identidade) &&
            !registro.token && !registro.canal && !registro.bloco && !registro.parteK && !registro.fio && !registro.via &&
            !registro.antesSILUF32Bits && !registro.resultadoF32Bits && !registro.publicarBF16Bits &&
            !registro.acumuladorF32Bits && !registro.escalaF32Bits && !registro.endereco && !registro.baseSaida &&
            !registro.estadoReleitura && !registro.releituraBF16Bits;
        bool zeragemAusente=!registro.mascaraAposZeragem && !registro.mascaraSentinelas;
        if (!escopo) for (uint32_t indice=0;indice<64;++indice)
            zeragemAusente=zeragemAusente && !registro.contadoresAposZeragem[indice];
        const bool ausenciaConferida=cercado && vazio && (escopo ? percursoCompleto :
            !registro.mascaraEntrada && !registro.mascaraLadrilhos &&
            !registro.finalizadoresObservados && !registro.contadoresNaoZerados && zeragemAusente);
        if (!valido && !ausenciaConferida) falhou_=true;
        char fluxo[32]="ausente";
        if (pai.estado) std::snprintf(fluxo,sizeof fluxo,"%016llx",
            (unsigned long long)reinterpret_cast<uintptr_t>(dono->fluxo));
        if (std::fprintf(stderr,"prefill_HC_baixo_publicacao modo=HC_baixo_publicacao_camada3 bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u camada=%u contexto_anterior=%lld contexto_ultimo=%lld origem=1 versao=535 zeragem_explicita=sim escopo=%u fluxo=%s fluxo_conferido=%u cerca_HIP_comprovada=%u estado_D2H=%u retorno_HIP_D2H=%u estado=%u valido=%u ausencia_conferida=%u token=%u canal=%u bloco_GPU=%u parte_K=%u thread=%u lane=%u endereco=%016llx base_saida=%016llx mascara_tiles=%016llx mascara_entrada=%016llx finalizadores_observados=%u contadores_nao_zerados=%u mascara_apos_zeragem=%016llx mascara_sentinelas=%016llx sentinela_base=%08x acc_F32_bits=%08x escala_F32_bits=%08x antes_SiLU_F32_bits=%08x resultado_F32_bits=%08x publicar_BF16_bits=%04x releitura_estado=%u releitura_BF16_bits=%04x alvo_sentinelas=controle_anteriores\n",
            (unsigned long long)bloco_,(unsigned long long)id.chamada,(unsigned long long)id.requisicao,
            (long long)id.posicao,id.tokens,id.camada,(long long)id.contextoAnterior,(long long)id.contextoUltimo,
            unsigned(escopo),fluxo,unsigned(cercado),unsigned(cercado),dono->estadoD2H,dono->retornoHIPD2H,
            registro.estado,unsigned(valido),unsigned(ausenciaConferida),registro.token,registro.canal,
            registro.bloco,registro.parteK,registro.fio,registro.via,
            (unsigned long long)registro.endereco,(unsigned long long)registro.baseSaida,
            (unsigned long long)registro.mascaraLadrilhos,(unsigned long long)registro.mascaraEntrada,
            registro.finalizadoresObservados,registro.contadoresNaoZerados,
            (unsigned long long)(escopo && cercado ? registro.mascaraAposZeragem : 0u),
            (unsigned long long)(escopo && cercado ? registro.mascaraSentinelas : 0u),
            moe_grande::BASE_SENTINELA_CONTADORES_HC,registro.acumuladorF32Bits,registro.escalaF32Bits,
            registro.antesSILUF32Bits,registro.resultadoF32Bits,registro.publicarBF16Bits,
            registro.estadoReleitura,registro.releituraBF16Bits)<0) falhou_=true;
        const auto& contadores=escopo && cercado ? registro : ausente;
        for (uint32_t ladrilho=0;ladrilho<64;++ladrilho) {
            const uint32_t primeiraParte=ladrilho*8;
            if (std::fprintf(stderr,"prefill_HC_baixo_contadores modo=HC_baixo_publicacao_camada3 origem=1 versao=535 bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u camada=%u contexto_anterior=%lld contexto_ultimo=%lld escopo=%u fluxo=%s fluxo_conferido=%u cerca_HIP_comprovada=%u estado_D2H=%u retorno_HIP_D2H=%u tile=%u partes_observadas=%02x contador_final=%08x apos_zeragem=%08x anterior0=%08x anterior1=%08x anterior2=%08x anterior3=%08x anterior4=%08x anterior5=%08x anterior6=%08x anterior7=%08x sinal0=%u sinal1=%u sinal2=%u sinal3=%u sinal4=%u sinal5=%u sinal6=%u sinal7=%u\n",
                (unsigned long long)bloco_,(unsigned long long)id.chamada,(unsigned long long)id.requisicao,
                (long long)id.posicao,id.tokens,id.camada,(long long)id.contextoAnterior,(long long)id.contextoUltimo,
                unsigned(escopo && cercado),fluxo,unsigned(cercado),unsigned(cercado),dono->estadoD2H,dono->retornoHIPD2H,
                ladrilho,contadores.partesObservadas[ladrilho],contadores.contadoresFinais[ladrilho],
                contadores.contadoresAposZeragem[ladrilho],
                contadores.anteriores[primeiraParte],contadores.anteriores[primeiraParte+1],
                contadores.anteriores[primeiraParte+2],contadores.anteriores[primeiraParte+3],
                contadores.anteriores[primeiraParte+4],contadores.anteriores[primeiraParte+5],
                contadores.anteriores[primeiraParte+6],contadores.anteriores[primeiraParte+7],
                contadores.sinais[primeiraParte],contadores.sinais[primeiraParte+1],
                contadores.sinais[primeiraParte+2],contadores.sinais[primeiraParte+3],
                contadores.sinais[primeiraParte+4],contadores.sinais[primeiraParte+5],
                contadores.sinais[primeiraParte+6],contadores.sinais[primeiraParte+7])<0) falhou_=true;
        }
        if (std::fflush(stderr)) falhou_=true;
    }

    /** Exporta507 após cerca existente, associando os mesmosCAS históricos.
     * @param recibo destino protegido da D2H única do modo produtores
     * @return void
     * @throws Nenhuma; erro diagnóstico não substitui latchMoE.
     * @llmdoc KV/escala saem uma vez por chamada; foraescopo não lê novas tabelas
     * nem exige estado2. A1/499 só compara campos inteiros, sem refazer aritmética.
     * Ausência de classe/registro/cerca é inconclusiva, nunca finitude. */
    void registrar_produtores_QSA(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (!recibo.produtoresQSASolicitados) return;
        const bool cercado=recibo.cercaConcluida && recibo.retornoHIP==hipSuccess && recibo.fluxo==fluxo_;
        const auto& identidade=recibo.identidadeHC;
        const bool identidadeAtual=identidade.chamada && identidade.requisicao==requisicao_ && identidade.posicao==posicao_ && identidade.tokens==linhas_;
        const bool escopo=identidadeAtual && identidade.posicao==0 && identidade.tokens==2048 && identidade.camada==3;
        if (!cercado) {
            registrar_identidade_produtores_QSA("prefill_produtores_QSA",recibo,false,false);
            if (std::fprintf(stderr," diagnostico=inconclusivo motivo=sem_cerca_HIP estados=ausentes fontes=ausentes\n")<0) falhou_=true;
            if (std::fflush(stderr)) falhou_=true;
            return;
        }
        const auto& controle=recibo.diagnosticoProdutoresQSA;
        if (escopo) {
            for (uint32_t vetor=0;vetor<(2*dimensoes_modelo::ATENCAO_CABECAS_Q+2*dimensoes_modelo::ATENCAO_CABECAS_KV);++vetor) {
                registrar_identidade_produtores_QSA("prefill_produtores_QSA_escala",recibo,true,true);
                if (std::fprintf(stderr," vetor=%u estado=%u identidade_conferida=%u",vetor,controle.escalas.estado,
                    unsigned(moe_grande::mesma_identidade_HC(controle.escalas.identidade,identidade)))<0) falhou_=true;
                registrar_classes_fontes_QSA("escala_F32",controle.escalas.vetores[vetor]);
                if (std::fprintf(stderr,"\n")<0) falhou_=true;
            }
            const char* nomesKV[]{"K0_BF16","K1_BF16","V0_BF16","V1_BF16"};
            for (uint32_t posicao=0;posicao<2048;++posicao) {
                const auto& fonte=controle.KV.fontes[posicao];
                registrar_identidade_produtores_QSA("prefill_produtores_QSA_KV",recibo,true,true);
                if (std::fprintf(stderr," posicao=%u estado=%u estado_fontes_KV=%u pagina=%d slot=%llu erro_contrato=%u identidade_conferida=%u",
                    posicao,fonte.estado,controle.KV.estado,fonte.pagina,(unsigned long long)fonte.slot,fonte.erroContrato,
                    unsigned(moe_grande::mesma_identidade_HC(controle.KV.identidade,identidade)))<0) falhou_=true;
                for (uint32_t vetor=0;vetor<4;++vetor) registrar_BF16_produtores_QSA(nomesKV[vetor],fonte.vetores[vetor]);
                if (std::fprintf(stderr," fonte=compartilhada_apos_preparacao cargas_originais=nao_certificadas transientes_outros_escritores=nao_excluidos\n")<0) falhou_=true;
            }
        }
        const uint32_t classes[]{moe_grande::ID_REPETIDO,moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO","PESO_INVALIDO"};
        const moe_grande::RegistroRoteamentoInvalidoMOE* rotas[]{&recibo.diagnostico.primeiroIDRepetido,&recibo.diagnostico.primeiroPesoInvalido};
        const moe_grande::TestemunhoProdutoresQSA* produtores[]{&controle.primeiroIDRepetido,&controle.primeiroPesoInvalido};
        const moe_grande::TestemunhoFontesCombinarQSAHCMOE* fontes499[]{&controle.fontes.primeiroIDRepetido,&controle.fontes.primeiroPesoInvalido};
        const moe_grande::TestemunhoProdutoresQSA ausente{};
        for (uint32_t classe=0;classe<2;++classe) {
            const auto& rota=*rotas[classe];
            const bool exigido=(recibo.erroDados & classes[classe])!=0;
            if (!exigido || rota.estado!=2) {
                registrar_identidade_produtores_QSA("prefill_produtores_QSA",recibo,escopo,true);
                if (std::fprintf(stderr," classe=%s exigido=%u registro=ausente estado_rota=%u valido=0 diagnostico=inconclusivo motivo=%s\n",
                    nomes[classe],unsigned(exigido),rota.estado,exigido ? "testemunho_rota_ausente" : "classe_nao_reproduzida")<0) falhou_=true;
                continue;
            }
            const auto& produtor=escopo ? *produtores[classe] : ausente;
            const bool valido=escopo && recibo.diagnosticoConferido && !(recibo.bitsTestemunhosIncompletos & classes[classe]) &&
                !(recibo.bitsFontesCombinarQSAIncompletos & classes[classe]) &&
                !(recibo.bitsProdutoresQSAIncompletos & classes[classe]) &&
                moe_grande::conferir_testemunho_produtores_QSA(produtor,controle,rota,identidade);
            if (escopo && !valido) falhou_=true;
            for (uint32_t cabeca=0;cabeca<dimensoes_modelo::ATENCAO_CABECAS_Q;++cabeca) {
                const uint32_t grupo=cabeca/dimensoes_modelo::ATENCAO_Q_POR_KV;
                registrar_identidade_produtores_QSA("prefill_produtores_QSA",recibo,escopo,true);
                if (std::fprintf(stderr," classe=%s exigido=1 cabeca=%u grupo=%u token=%u janela=%u token_local=%u valido=%u diagnostico=%s motivo=%s estado_P0=%u estado_P1=%u estado_A0_Q=%u estado_A0_IDs=%u estado_A1=%u estado_escala=%u estado_fontes_KV=%u erro_contrato=%u contagem=%d identidade_P0P1_conferida=%u identidade_A0_conferida=%u identidade_A1_conferida=%u",
                    nomes[classe],cabeca,grupo,rota.token,rota.token/64,rota.token%64,unsigned(valido),valido ? "conferido" : "inconclusivo",
                    !escopo ? "fora_escopo" : rota.camada!=3 ? "vencedor_fora_camada3" : valido ? "mesmos_CAS_quatro_fronteiras" : "payload_incompleto_ou_invalido",
                    produtor.projecao.estadoP0,produtor.projecao.estadoP1,produtor.entrada.estadoQ,produtor.entrada.estadoIDs,produtor.saida.estado,
                    escopo ? controle.escalas.estado : 0u,escopo ? controle.KV.estado : 0u,
                    produtor.projecao.erroContrato | produtor.entrada.erroContrato | produtor.saida.erroContrato,produtor.entrada.contagem,
                    unsigned(escopo && moe_grande::mesma_identidade_HC(produtor.projecao.identidade,identidade)),
                    unsigned(escopo && moe_grande::mesma_identidade_HC(produtor.entrada.identidade,identidade)),
                    unsigned(escopo && moe_grande::mesma_identidade_HC(produtor.saida.identidade,identidade)))<0) falhou_=true;
                registrar_BF16_produtores_QSA("P0_entrada_BF16",produtor.projecao.entradaBF16);
                registrar_BF16_produtores_QSA("A0_Q_BF16",produtor.entrada.QBF16[cabeca]);
                registrar_classes_fontes_QSA("P1_Q_F32",produtor.projecao.vetores[cabeca]);
                registrar_classes_fontes_QSA("P1_gate_F32",produtor.projecao.vetores[dimensoes_modelo::ATENCAO_CABECAS_Q+cabeca]);
                registrar_classes_fontes_QSA("P1_K_F32",produtor.projecao.vetores[(2*dimensoes_modelo::ATENCAO_CABECAS_Q)+grupo]);
                registrar_classes_fontes_QSA("P1_V_F32",
                    produtor.projecao.vetores[(2*dimensoes_modelo::ATENCAO_CABECAS_Q+dimensoes_modelo::ATENCAO_CABECAS_KV)+grupo]);
                for (uint32_t parte=0;parte<9;++parte) {
                    const auto& IDs=produtor.entrada.partes[parte];
                    const auto& parcial=produtor.saida.cabecas[cabeca][parte];
                    const auto& fonte=fontes499[classe]->cabecas[cabeca].fontes[parte];
                    const bool comparavel=escopo && parcial.estado==2 &&
                        fontes499[classe]->cabecas[cabeca].estadoAnterior==2 &&
                        moe_grande::mesma_publicacao_local_QSA(fontes499[classe]->cabecas[cabeca].publicacao,identidade,rota.token,cabeca);
                    const bool concorda=comparavel && parcial.maximoBits==fonte.maximoBits && parcial.denominadorBits==fonte.denominadorBits &&
                        !std::memcmp(&parcial.numeradoresF32,&fonte.numeradoresF32,sizeof(parcial.numeradoresF32));
                    if (std::fprintf(stderr," parte%u_estado_IDs=%u parte%u_inicio=%u parte%u_fim=%u parte%u_conferidos=%u parte%u_padding=%u parte%u_primeiro_indice=%u parte%u_primeiro_ID=%d parte%u_erro_contrato=%u parte%u_estado_A1=%u parte%u_maximo_bits=%08x parte%u_denominador_bits=%08x parte%u_comparacao_499_presente=%u parte%u_concorda_499=%u",
                        parte,IDs.estado,parte,IDs.inicio,parte,IDs.fim,parte,IDs.conferidos,parte,IDs.padding,parte,IDs.primeiroIndice,
                        parte,IDs.primeiroID,parte,IDs.erroContrato,parte,parcial.estado,parte,parcial.maximoBits,parte,parcial.denominadorBits,
                        parte,unsigned(comparavel),parte,unsigned(concorda))<0) falhou_=true;
                    char nome[64]; std::snprintf(nome,sizeof nome,"parte%u_numeradores_F32",parte);
                    registrar_classes_fontes_QSA(nome,parcial.numeradoresF32);
                }
                if (std::fprintf(stderr," operandos_originais=nao_certificados primeira_operacao=nao_identificada neutralidade=nao_declarada custo_temporal=nao_medido\n")<0) falhou_=true;
            }
        }
        if (std::fflush(stderr)) falhou_=true;
    }

    /** Exporta fontes anteriores e LDS posterior dos mesmos vencedoresCAS.
     * @param recibo destino protegido da D2H exclusiva, após a cerca existente
     * @return void
     * @throws Nenhuma; erro de impressão ou contrato invalida a observação.
     * @llmdoc Todas24cabeças mantêm estados/identidades próprios. Bits crus e
     * contagens são produzidos pela GPU; HOST confere só metadados. Ausente,
     * inválido ou sem cerca é inconclusivo. Não recalcula denfinal ou certifica
     * cargas originais, transientes, primeira operação ou conclusão global. */
    void registrar_fontes_combinar_QSA(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (!recibo.fontesCombinarQSASolicitadas) return;
        const char* modo=recibo.produtoresQSASolicitados ? "produtores_QSA_HC_camada3" : "fontes_combinar_QSA_HC_camada3";
        const bool cercado = recibo.cercaConcluida && recibo.retornoHIP == hipSuccess && recibo.fluxo == fluxo_;
        if (!cercado) {
            falhou_ = true;
            if (std::fprintf(stderr,"prefill_fontes_combinar_QSA modo=%s diagnostico=inconclusivo motivo=sem_cerca_HIP payload_integral24=0 estados=ausentes fontes=ausentes\n",modo) < 0) falhou_ = true;
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        const auto& identidade = recibo.identidadeHC;
        const bool identidadeValida = identidade.chamada && identidade.requisicao == requisicao_ &&
            identidade.posicao == posicao_ && identidade.tokens == linhas_ && identidade.camada == moe_grande::CAMADA_HC_MOE;
        const uint32_t classes[]{moe_grande::ID_REPETIDO,moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO","PESO_INVALIDO"};
        const moe_grande::TestemunhoFontesCombinarQSAHCMOE* fontes[]{&recibo.diagnosticoFontesCombinarQSA.primeiroIDRepetido,
            &recibo.diagnosticoFontesCombinarQSA.primeiroPesoInvalido};
        const moe_grande::TestemunhoPublicacaoLocalQSAHCMOE* locais[]{&recibo.diagnosticoPublicacaoLocalQSA.primeiroIDRepetido,
            &recibo.diagnosticoPublicacaoLocalQSA.primeiroPesoInvalido};
        const moe_grande::TestemunhoProjecaoQSAHCMOE* projecoes[]{&recibo.diagnosticoProjecaoQSA.primeiroIDRepetido,
            &recibo.diagnosticoProjecaoQSA.primeiroPesoInvalido};
        const moe_grande::TestemunhoNormaHCMOE* normas[]{&recibo.diagnosticoNorma.primeiroIDRepetido,&recibo.diagnosticoNorma.primeiroPesoInvalido};
        const moe_grande::RegistroHCMOE* registrosHC[]{&recibo.diagnosticoHC.primeiroIDRepetido,&recibo.diagnosticoHC.primeiroPesoInvalido};
        const moe_grande::RegistroRoteamentoInvalidoMOE* rotas[]{&recibo.diagnostico.primeiroIDRepetido,&recibo.diagnostico.primeiroPesoInvalido};
        if (recibo.diagnosticoFontesCombinarQSA.errosContrato) falhou_ = true;
        for (uint32_t indice = 0; indice < 2; ++indice) {
            const auto& rota = *rotas[indice];
            const bool exigido = (recibo.erroDados & classes[indice]) != 0;
            const bool integral = identidadeValida && exigido && recibo.diagnosticoConferido &&
                !recibo.diagnosticoFontesCombinarQSA.errosContrato &&
                !(recibo.bitsFontesCombinarQSAIncompletos & classes[indice]) &&
                !(recibo.bitsTestemunhosIncompletos & classes[indice]) && !(recibo.bitsHCIncompletos & classes[indice]) &&
                !(recibo.bitsNormaIncompletos & classes[indice]) && !(recibo.bitsProjecaoQSAIncompletos & classes[indice]) &&
                !(recibo.bitsPublicacaoLocalQSAIncompletos & classes[indice]) &&
                moe_grande::conferir_testemunho_fontes_combinar_QSA(*fontes[indice],*locais[indice],*projecoes[indice],
                    *normas[indice],*registrosHC[indice],rota,identidade);
            if (exigido && !integral) falhou_ = true;
            for (uint32_t cabeca = 0; cabeca < moe_grande::CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
                const auto& registro = fontes[indice]->cabecas[cabeca];
                const auto& local = registro.publicacao;
                const auto& id = local.identidade;
                if (std::fprintf(stderr,"prefill_fontes_combinar_QSA modo=%s classe=%s bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u contexto_anterior=%lld contexto_ultimo=%lld camada_alvo=3 cabeca_esperada=%u valido=%u diagnostico=%s payload_integral24=%u exigido=%u camada_vencedor=%u token_vencedor=%u estado_anterior=%u estado_posterior=%u erro_contrato=%u erros_contrato_chamada=%u contagem=%d contagem_I32_bits=%08x tiles=%u partes_ativas=%u partes=%u tilesPorParte=%u token_global=%u token_local=%u inicio_janela=%u janela=%u linhas_janela=%u cabeca_payload=%u identidade_conferida=%u identidade_chamada=%llu identidade_requisicao=%llu identidade_p=%lld identidade_M=%u identidade_camada=%u identidade_contexto_anterior=%lld identidade_contexto_ultimo=%lld",
                    modo,nomes[indice],(unsigned long long)bloco_,(unsigned long long)identidade.chamada,
                    (unsigned long long)identidade.requisicao,(long long)identidade.posicao,identidade.tokens,
                    (long long)identidade.contextoAnterior,(long long)identidade.contextoUltimo,cabeca,unsigned(integral),
                    integral ? "conferido" : "inconclusivo",unsigned(integral),unsigned(exigido),rota.camada,rota.token,
                    registro.estadoAnterior,registro.estadoPosterior,registro.erroContrato,recibo.diagnosticoFontesCombinarQSA.errosContrato,
                    registro.contagem,uint32_t(registro.contagem),registro.tiles,registro.partesAtivas,registro.partes,registro.tilesPorParte,
                    local.tokenGlobal,local.tokenLocal,local.inicioJanela,local.janela,local.linhasJanela,local.cabeca,
                    unsigned(moe_grande::mesma_identidade_HC(id,identidade)),(unsigned long long)id.chamada,
                    (unsigned long long)id.requisicao,(long long)id.posicao,id.tokens,id.camada,
                    (long long)id.contextoAnterior,(long long)id.contextoUltimo) < 0) falhou_ = true;
                registrar_classes_fontes_QSA("gate_F32",registro.gateF32);
                if (registro.estadoAnterior == 2 && registro.partesAtivas <= moe_grande::PARTES_FONTES_COMBINAR_QSA_MOE) {
                    for (uint32_t parte = 0; parte < registro.partesAtivas; ++parte) {
                        const auto& fonte = registro.fontes[parte];
                        if (std::fprintf(stderr," parte%u_maximo_F32_bits=%08x parte%u_classe_maximo=%u parte%u_denominador_F32_bits=%08x parte%u_classe_denominador=%u",
                            parte,fonte.maximoBits,parte,fonte.classeMaximo,parte,fonte.denominadorBits,parte,fonte.classeDenominador) < 0) falhou_ = true;
                        char nome[64]; std::snprintf(nome,sizeof nome,"parte%u_numeradores_F32",parte);
                        registrar_classes_fontes_QSA(nome,fonte.numeradoresF32);
                        if (registro.estadoPosterior == 2 && std::fprintf(stderr," parte%u_peso_LDS_F32_bits=%08x",parte,fonte.pesoLDSBits) < 0) falhou_ = true;
                    }
                } else if (std::fprintf(stderr," fontes_ativas=ausentes_ou_incompletas") < 0) falhou_ = true;
                if (registro.estadoPosterior == 2) {
                    for (uint32_t onda = 0; onda < 8; ++onda)
                        if (std::fprintf(stderr," parcela%u_LDS_F32_bits=%08x",onda,registro.parcelasLDSBits[onda]) < 0) falhou_ = true;
                } else if (std::fprintf(stderr," pesos_parcelas_LDS=ausentes_ou_incompletos") < 0) falhou_ = true;
                registrar_resumo_norma("publicacao_local_BF16",local.publicacaoBF16);
                registrar_resumo_norma("leitura_tardia_BF16",projecoes[indice]->token.cabecasBF16[cabeca]);
                if (std::fprintf(stderr," cerca_HIP_comprovada=1 partes_inativas_lidas=nao denfinal_recalculado=nao classes=0_finita_1_NaN_2_infpositivo_4_infnegativo_8_zero_16_negativafinita gate_infinito_causa_automatica=nao maximo_menos_infinito_ativo=degenerado_nao_sentinela_inativa denzero_negativo_NF=classes_distintas_sem_causa_automatica overflow=nao_excluido operandos_originais=nao_certificados registradores_transientes_outros_escritores=nao_excluidos primeira_operacao=nao_identificada conclusao_global_combinacao=nao_certificada perturbacao_possivel=sim neutralidade=nao_declarada\n") < 0) falhou_ = true;
            }
        }
        if (std::fflush(stderr)) falhou_ = true;
    }

    /** Exporta publicação local e leitura tardia por cabeça do mesmo vencedorCAS.
     * @param recibo controle local completo relido pela D2H/cerca existentes
     * @return void
     * @throws Nenhuma; falha de impressão ou associação invalida o diagnóstico.
     * @llmdoc Só inteiros após cerca HIP. Todas24cabeças precisam estar associadas
     * para payload integral; campos crus presentes continuam visíveis em inconclusão.
     * Não classifica causa, confronta floats ou certifica conclusão global da combinação.
     */
    void registrar_publicacao_local_QSA(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (!recibo.publicacaoLocalQSASolicitada) return;
        const char* modo = recibo.produtoresQSASolicitados ? "produtores_QSA_HC_camada3" : recibo.fontesCombinarQSASolicitadas ? "fontes_combinar_QSA_HC_camada3" : "publicacao_local_QSA_HC_camada3";
        const auto& identidade = recibo.identidadeHC;
        if (!recibo.cercaConcluida || recibo.retornoHIP != hipSuccess || recibo.fluxo != fluxo_) {
            falhou_ = true;
            if (std::fprintf(stderr,"prefill_publicacao_local_QSA modo=%s diagnostico=inconclusivo motivo=sem_cerca_HIP chamada=%llu requisicao=%llu p=%lld M=%u payload_integral24=0 estados=ausentes resumos=ausentes\n",
                modo,(unsigned long long)identidade.chamada,(unsigned long long)identidade.requisicao,
                (long long)identidade.posicao,identidade.tokens) < 0) falhou_ = true;
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        const bool identidadeValida = identidade.chamada && identidade.requisicao == requisicao_ &&
            identidade.posicao == posicao_ && identidade.tokens == linhas_ && identidade.camada == moe_grande::CAMADA_HC_MOE;
        const uint32_t classes[]{moe_grande::ID_REPETIDO,moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO","PESO_INVALIDO"};
        const moe_grande::TestemunhoPublicacaoLocalQSAHCMOE* publicacoes[]{&recibo.diagnosticoPublicacaoLocalQSA.primeiroIDRepetido,
            &recibo.diagnosticoPublicacaoLocalQSA.primeiroPesoInvalido};
        const moe_grande::TestemunhoProjecaoQSAHCMOE* projecoes[]{&recibo.diagnosticoProjecaoQSA.primeiroIDRepetido,
            &recibo.diagnosticoProjecaoQSA.primeiroPesoInvalido};
        const moe_grande::TestemunhoNormaHCMOE* normas[]{&recibo.diagnosticoNorma.primeiroIDRepetido,&recibo.diagnosticoNorma.primeiroPesoInvalido};
        const moe_grande::RegistroHCMOE* registrosHC[]{&recibo.diagnosticoHC.primeiroIDRepetido,&recibo.diagnosticoHC.primeiroPesoInvalido};
        const moe_grande::RegistroRoteamentoInvalidoMOE* rotas[]{&recibo.diagnostico.primeiroIDRepetido,&recibo.diagnostico.primeiroPesoInvalido};
        for (uint32_t indice = 0; indice < 2; ++indice) {
            const auto& rota = *rotas[indice];
            const bool exigido = (recibo.erroDados & classes[indice]) != 0;
            const bool integral = identidadeValida && exigido && recibo.diagnosticoConferido &&
                !(recibo.bitsTestemunhosIncompletos & classes[indice]) && !(recibo.bitsHCIncompletos & classes[indice]) &&
                !(recibo.bitsNormaIncompletos & classes[indice]) && !(recibo.bitsProjecaoQSAIncompletos & classes[indice]) &&
                !(recibo.bitsPublicacaoLocalQSAIncompletos & classes[indice]) &&
                moe_grande::conferir_testemunho_publicacao_local_QSA(*publicacoes[indice],*projecoes[indice],
                    *normas[indice],*registrosHC[indice],rota,identidade);
            const char* motivo = !identidadeValida ? "identidade_HOST_divergente" : !exigido ? "nao_reproducao_classe" :
                rota.camada != moe_grande::CAMADA_HC_MOE ? "vencedor_fora_camada3" : !integral ?
                "payload_incompleto_ou_divergente" : "mesmo_vencedor_local_tardio_norma_HC_rota";
            if (exigido && !integral) falhou_ = true;
            for (uint32_t cabeca = 0; cabeca < moe_grande::CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
                const auto& local = publicacoes[indice]->cabecas[cabeca];
                const auto& id = local.identidade;
                const bool cabecaAssociada = moe_grande::mesma_publicacao_local_QSA(local,identidade,rota.token,cabeca) &&
                    moe_grande::conferir_resumo_nao_finitos(local.publicacaoBF16,moe_grande::ELEMENTOS_CABECA_PROJECAO_QSA_MOE,true);
                if (std::fprintf(stderr,"prefill_publicacao_local_QSA modo=%s classe=%s bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u contexto_anterior=%lld contexto_ultimo=%lld camada_alvo=3 cabeca_esperada=%u valido=%u diagnostico=%s motivo=%s payload_integral24=%u cabeca_associada=%u camada_vencedor=%u token_vencedor=%u estado_local=%u token_global_local=%u token_janela_local=%u inicio_janela=%u janela=%u linhas_janela=%u cabeca_payload=%u identidade_local_conferida=%u identidade_local_chamada=%llu identidade_local_requisicao=%llu identidade_local_p=%lld identidade_local_M=%u identidade_local_camada=%u identidade_local_contexto_anterior=%lld identidade_local_contexto_ultimo=%lld",
                    modo,nomes[indice],(unsigned long long)bloco_,(unsigned long long)identidade.chamada,
                    (unsigned long long)identidade.requisicao,(long long)identidade.posicao,identidade.tokens,
                    (long long)identidade.contextoAnterior,(long long)identidade.contextoUltimo,cabeca,unsigned(integral),
                    integral ? "conferido" : "inconclusivo",motivo,unsigned(integral),unsigned(cabecaAssociada),
                    rota.camada,rota.token,local.estado,local.tokenGlobal,local.tokenLocal,local.inicioJanela,local.janela,
                    local.linhasJanela,local.cabeca,unsigned(moe_grande::mesma_identidade_HC(id,identidade)),
                    (unsigned long long)id.chamada,(unsigned long long)id.requisicao,(long long)id.posicao,
                    id.tokens,id.camada,(long long)id.contextoAnterior,(long long)id.contextoUltimo) < 0) falhou_ = true;
                registrar_resumo_norma("publicacao_local_BF16",local.publicacaoBF16);
                registrar_resumo_norma("leitura_tardia_BF16",projecoes[indice]->token.cabecasBF16[cabeca]);
                if (std::fprintf(stderr," cerca_HIP_comprovada=1 fronteira_local=apos_primitiva_e_barreira_da_propria_CTA fronteira_tardia=apos_toda_QSA3_antes_projecao_saida conclusao_global_combinacao=nao_certificada outras_CTAs_janelas_transientes=nao_excluidos indice=local_cabeca_0a255 classificacao_causal=nao_realizada operandos_originais=nao_certificados perturbacao_possivel=sim\n") < 0) falhou_ = true;
            }
        }
        if (std::fflush(stderr)) falhou_ = true;
    }

    /** Exporta entrada por cabeça e escala da projeção associadas aos mesmos CAS.
     * @param recibo D2H própria do modo projecao_QSA_HC_camada3
     * @return void
     * @throws Nenhuma; falha de impressão ou associação invalida o diagnóstico.
     * @llmdoc Só metadados inteiros após cerca HIP. As24cabeças são a entrada
     * combinada com o gate antes do GEMM; escala é uma observação por chamada. Não interpreta
     * causa, certifica registradores ou confunde finitude com integridade do pesoINT8.
     */
    void registrar_projecao_QSA(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (!recibo.projecaoQSASolicitada) return;
        const char* modo = recibo.produtoresQSASolicitados ? "produtores_QSA_HC_camada3" : recibo.fontesCombinarQSASolicitadas ? "fontes_combinar_QSA_HC_camada3" :
            recibo.publicacaoLocalQSASolicitada ? "publicacao_local_QSA_HC_camada3" : "projecao_QSA_HC_camada3";
        const auto& identidade = recibo.identidadeHC;
        if (!recibo.cercaConcluida || recibo.retornoHIP != hipSuccess || recibo.fluxo != fluxo_) {
            falhou_ = true;
            if (std::fprintf(stderr,"prefill_projecao_QSA modo=%s diagnostico=inconclusivo motivo=sem_cerca_HIP chamada=%llu requisicao=%llu p=%lld M=%u payload_completo=0 estados=ausentes resumos=ausentes\n",
                modo,(unsigned long long)identidade.chamada,(unsigned long long)identidade.requisicao,
                (long long)identidade.posicao,identidade.tokens) < 0) falhou_ = true;
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        const bool identidadeValida = identidade.chamada && identidade.requisicao == requisicao_ &&
            identidade.posicao == posicao_ && identidade.tokens == linhas_ && identidade.camada == moe_grande::CAMADA_HC_MOE;
        const uint32_t classes[]{moe_grande::ID_REPETIDO,moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO","PESO_INVALIDO"};
        const moe_grande::TestemunhoProjecaoQSAHCMOE* projecoes[]{&recibo.diagnosticoProjecaoQSA.primeiroIDRepetido,
            &recibo.diagnosticoProjecaoQSA.primeiroPesoInvalido};
        const moe_grande::TestemunhoNormaHCMOE* normas[]{&recibo.diagnosticoNorma.primeiroIDRepetido,
            &recibo.diagnosticoNorma.primeiroPesoInvalido};
        const moe_grande::RegistroHCMOE* registrosHC[]{&recibo.diagnosticoHC.primeiroIDRepetido,&recibo.diagnosticoHC.primeiroPesoInvalido};
        const moe_grande::RegistroRoteamentoInvalidoMOE* rotas[]{&recibo.diagnostico.primeiroIDRepetido,
            &recibo.diagnostico.primeiroPesoInvalido};
        for (uint32_t indice = 0; indice < 2; ++indice) {
            const auto& projecao = *projecoes[indice];
            const auto& rota = *rotas[indice];
            const bool exigido = (recibo.erroDados & classes[indice]) != 0;
            const bool valido = identidadeValida && exigido && recibo.diagnosticoConferido &&
                !(recibo.bitsTestemunhosIncompletos & classes[indice]) && !(recibo.bitsHCIncompletos & classes[indice]) &&
                !(recibo.bitsNormaIncompletos & classes[indice]) && !(recibo.bitsProjecaoQSAIncompletos & classes[indice]) &&
                moe_grande::conferir_testemunho_projecao_QSA(projecao,*normas[indice],*registrosHC[indice],rota,identidade);
            const char* motivo = !identidadeValida ? "identidade_HOST_divergente" : !exigido ? "nao_reproducao_classe" :
                rota.camada != moe_grande::CAMADA_HC_MOE ? "vencedor_fora_camada3" :
                !valido ? "payload_incompleto_ou_divergente" : "associado_ao_mesmo_vencedor_norma_HC_rota";
            if (exigido && !valido) falhou_ = true;
            if (std::fprintf(stderr,"prefill_projecao_QSA modo=%s classe=%s bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u contexto_anterior=%lld contexto_ultimo=%lld camada_alvo=3 valido=%u diagnostico=%s motivo=%s estado_token=%u estado_escala=%u camada_vencedor=%u token_vencedor=%u token_payload=%u",
                modo,nomes[indice],(unsigned long long)bloco_,(unsigned long long)identidade.chamada,
                (unsigned long long)identidade.requisicao,(long long)identidade.posicao,identidade.tokens,
                (long long)identidade.contextoAnterior,(long long)identidade.contextoUltimo,unsigned(valido),
                valido ? "conferido" : "inconclusivo",motivo,projecao.token.estado,projecao.escala.estado,
                rota.camada,rota.token,projecao.token.token) < 0) falhou_ = true;
            const moe_grande::IdentidadeHCMOE* identidades[]{&projecao.token.identidade,&projecao.escala.identidade};
            const char* fontesIdentidade[]{"token","escala"};
            for (uint32_t item = 0; item < 2; ++item) {
                const auto& id = *identidades[item];
                const char* fonte = fontesIdentidade[item];
                if (std::fprintf(stderr," identidade_%s_conferida=%u identidade_%s_chamada=%llu identidade_%s_requisicao=%llu identidade_%s_p=%lld identidade_%s_M=%u identidade_%s_camada=%u identidade_%s_contexto_anterior=%lld identidade_%s_contexto_ultimo=%lld",
                    fonte,unsigned(moe_grande::mesma_identidade_HC(id,identidade)),fonte,(unsigned long long)id.chamada,
                    fonte,(unsigned long long)id.requisicao,fonte,(long long)id.posicao,fonte,id.tokens,fonte,id.camada,
                    fonte,(long long)id.contextoAnterior,fonte,(long long)id.contextoUltimo) < 0) falhou_ = true;
            }
            for (uint32_t cabeca = 0; cabeca < moe_grande::CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
                char fonte[96];
                std::snprintf(fonte,sizeof fonte,"entrada_QSA_cabeca%u_BF16",cabeca);
                registrar_resumo_norma(fonte,projecao.token.cabecasBF16[cabeca]);
            }
            registrar_resumo_norma("escala_projecao_QSA_compartilhada_F32",projecao.escala.escalaF32);
            if (std::fprintf(stderr," payload_completo=%u cerca_HIP_comprovada=1 fronteira=apos_toda_QSA3_antes_projecao_saida entrada=BF16_M_24_256_combinada_com_gate escala=F32_2560_uma_observacao_por_chamada saida_posterior=fronteira_norma_preservada peso_INT8_resumo_NF=nao_aplicavel integridade_peso=nao_certificada producao_QSA_versus_sobrescrita_janelas=nao_separados conferencia_metadados=HOST_apos_cerca operandos_originais=nao_certificados corrupcao_transitoria=nao_excluida perturbacao_possivel=sim\n",unsigned(valido)) < 0) falhou_ = true;
        }
        if (std::fflush(stderr)) falhou_ = true;
    }

    /** Exporta as fronteiras da norma ligadas aos mesmos vencedores HC e rota.
     * @param recibo destino protegido da D2H ampliada do modo norma_HC_camada3
     * @return void
     * @throws Nenhuma; diagnóstico inconclusivo não substitui o erro original.
     * @llmdoc Só confere identidades e metadados inteiros após a cerca do fluxo.
     * SaídaQSA é uma fonte comum entre ramos; peso é uma observação compartilhada
     * por chamada. Não interpreta causas, compara floats ou certifica registradores.
     */
    void registrar_norma(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (!recibo.normaSolicitada) return;
        const char* modo = recibo.produtoresQSASolicitados ? "produtores_QSA_HC_camada3" : recibo.fontesCombinarQSASolicitadas ? "fontes_combinar_QSA_HC_camada3" :
            recibo.publicacaoLocalQSASolicitada ? "publicacao_local_QSA_HC_camada3" :
            recibo.projecaoQSASolicitada ? "projecao_QSA_HC_camada3" : "norma_HC_camada3";
        const auto& identidade = recibo.identidadeHC;
        if (!recibo.cercaConcluida || recibo.retornoHIP != hipSuccess || recibo.fluxo != fluxo_) {
            falhou_ = true;
            if (std::fprintf(stderr,"prefill_norma modo=%s diagnostico=inconclusivo motivo=sem_cerca_HIP chamada=%llu requisicao=%llu p=%lld M=%u payload_completo=0 estados=ausentes resumos=ausentes\n",
                modo,(unsigned long long)identidade.chamada,(unsigned long long)identidade.requisicao,
                (long long)identidade.posicao,identidade.tokens) < 0) falhou_ = true;
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        const bool identidadeValida = identidade.chamada && identidade.requisicao == requisicao_ &&
            identidade.posicao == posicao_ && identidade.tokens == linhas_ && identidade.camada == moe_grande::CAMADA_HC_MOE;
        const uint32_t classes[]{moe_grande::ID_REPETIDO,moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO","PESO_INVALIDO"};
        const moe_grande::TestemunhoNormaHCMOE* normas[]{&recibo.diagnosticoNorma.primeiroIDRepetido,
            &recibo.diagnosticoNorma.primeiroPesoInvalido};
        const moe_grande::RegistroHCMOE* registrosHC[]{&recibo.diagnosticoHC.primeiroIDRepetido,&recibo.diagnosticoHC.primeiroPesoInvalido};
        const moe_grande::RegistroRoteamentoInvalidoMOE* rotas[]{&recibo.diagnostico.primeiroIDRepetido,
            &recibo.diagnostico.primeiroPesoInvalido};
        for (uint32_t indice = 0; indice < 2; ++indice) {
            const auto& norma = *normas[indice];
            const auto& rota = *rotas[indice];
            const bool exigido = (recibo.erroDados & classes[indice]) != 0;
            const bool valido = identidadeValida && exigido && recibo.diagnosticoConferido &&
                !(recibo.bitsTestemunhosIncompletos & classes[indice]) &&
                !(recibo.bitsHCIncompletos & classes[indice]) && !(recibo.bitsNormaIncompletos & classes[indice]) &&
                moe_grande::conferir_testemunho_norma(norma,*registrosHC[indice],rota,identidade);
            const char* motivo = !identidadeValida ? "identidade_HOST_divergente" : !exigido ? "nao_reproducao_classe" :
                rota.camada != moe_grande::CAMADA_HC_MOE ? "vencedor_fora_camada3" :
                !valido ? "payload_incompleto_ou_divergente" : "associado_ao_mesmo_vencedor_HC_rota";
            if (exigido && !valido) falhou_ = true;
            if (std::fprintf(stderr,"prefill_norma modo=%s classe=%s bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u contexto_anterior=%lld contexto_ultimo=%lld camada_alvo=3 valido=%u diagnostico=%s motivo=%s estado_token=%u estado_peso=%u camada_vencedor=%u token_vencedor=%u token_payload=%u",
                modo,nomes[indice],(unsigned long long)bloco_,(unsigned long long)identidade.chamada,
                (unsigned long long)identidade.requisicao,(long long)identidade.posicao,identidade.tokens,
                (long long)identidade.contextoAnterior,(long long)identidade.contextoUltimo,unsigned(valido),
                valido ? "conferido" : "inconclusivo",motivo,norma.token.estado,norma.peso.estado,
                rota.camada,rota.token,norma.token.token) < 0) falhou_ = true;
            const moe_grande::IdentidadeHCMOE* identidades[]{&norma.token.identidade,&norma.peso.identidade};
            const char* fontesIdentidade[]{"token","peso"};
            for (uint32_t item = 0; item < 2; ++item) {
                const auto& id = *identidades[item];
                const char* fonte = fontesIdentidade[item];
                if (std::fprintf(stderr," identidade_%s_conferida=%u identidade_%s_chamada=%llu identidade_%s_requisicao=%llu identidade_%s_p=%lld identidade_%s_M=%u identidade_%s_camada=%u identidade_%s_contexto_anterior=%lld identidade_%s_contexto_ultimo=%lld",
                    fonte,unsigned(moe_grande::mesma_identidade_HC(id,identidade)),fonte,(unsigned long long)id.chamada,
                    fonte,(unsigned long long)id.requisicao,fonte,(long long)id.posicao,fonte,id.tokens,fonte,id.camada,
                    fonte,(long long)id.contextoAnterior,fonte,(long long)id.contextoUltimo) < 0) falhou_ = true;
            }
            registrar_resumo_norma("saida_QSA_compartilhada_F32",norma.token.saidaQSAF32);
            for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo) {
                const moe_grande::ResumoNaoFinitosMOE* resumos[]{&norma.token.residuoAntesF32[ramo],
                    &norma.token.injecaoAntesF32[ramo],&norma.token.residuoDepoisF32[ramo],
                    &norma.token.normadoDepoisBF16[ramo],&norma.peso.ramosF32[ramo]};
                const char* fontes[]{"residuo_antes","injecao_atencao_antes","residuo_depois","normado_depois","peso_norma_compartilhado"};
                for (uint32_t vetor = 0; vetor < 5; ++vetor) {
                    char fonte[96];
                    std::snprintf(fonte,sizeof fonte,"%s_r%u_%s",fontes[vetor],ramo,vetor == 3 ? "BF16" : "F32");
                    registrar_resumo_norma(fonte,*resumos[vetor]);
                }
            }
            if (std::fprintf(stderr," payload_completo=%u cerca_HIP_comprovada=1 fronteira_antes=antes_norma_fundida_HC_MoE3 fronteira_depois=apos_norma_antes_troca_AB_e_HC_BAIXO saida_QSA=compartilhada_entre_ramos peso_norma=uma_observacao_por_chamada conferencia_metadados=HOST_apos_cerca operandos_originais=nao_certificados corrupcao_transitoria=nao_excluida perturbacao_possivel=sim\n",unsigned(valido)) < 0) falhou_ = true;
        }
        if (std::fflush(stderr)) falhou_ = true;
    }

    /** Exporta o bracket HC associado aos mesmos dois vencedores após a cerca normal.
     * @param recibo controle ampliado e identidade da chamada protegidos pelo executor
     * @return void
     * @throws Nenhuma; falha diagnóstica não substitui a exceção original do produto.
     * @llmdoc Ausência de cerca, classe não reproduzida, camada diferente ou payload
     * incompleto são inconclusivos. Preserva campos crus quando presentes, mas
     * validade exige associação inteira conferida; não classifica a causa física.
     */
    void registrar_HC(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        if (!recibo.HCSolicitado) return;
        const char* modo = recibo.produtoresQSASolicitados ? "produtores_QSA_HC_camada3" : recibo.fontesCombinarQSASolicitadas ? "fontes_combinar_QSA_HC_camada3" :
            recibo.publicacaoLocalQSASolicitada ? "publicacao_local_QSA_HC_camada3" :
            recibo.projecaoQSASolicitada ? "projecao_QSA_HC_camada3" :
            recibo.normaSolicitada ? "norma_HC_camada3" : "HC_camada3";
        const auto& identidade = recibo.identidadeHC;
        const bool cercado = recibo.cercaConcluida && recibo.retornoHIP == hipSuccess && recibo.fluxo == fluxo_;
        if (!cercado) {
            falhou_ = true;
            if (std::fprintf(stderr, "prefill_HC modo=%s diagnostico=inconclusivo motivo=sem_cerca_HIP chamada=%llu requisicao=%llu p=%lld M=%u payload_completo=0 estado=ausente resumos=ausentes\n",
                modo, (unsigned long long)identidade.chamada, (unsigned long long)identidade.requisicao,
                (long long)identidade.posicao, identidade.tokens) < 0) falhou_ = true;
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        const bool identidadeValida = identidade.chamada && identidade.requisicao == requisicao_ &&
            identidade.posicao == posicao_ && identidade.tokens == linhas_ && identidade.camada == moe_grande::CAMADA_HC_MOE;
        const uint32_t classes[]{moe_grande::ID_REPETIDO, moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO", "PESO_INVALIDO"};
        const moe_grande::RegistroHCMOE* registros[]{&recibo.diagnosticoHC.primeiroIDRepetido,
            &recibo.diagnosticoHC.primeiroPesoInvalido};
        const moe_grande::RegistroRoteamentoInvalidoMOE* rotas[]{&recibo.diagnostico.primeiroIDRepetido,
            &recibo.diagnostico.primeiroPesoInvalido};
        for (uint32_t indice = 0; indice < 2; ++indice) {
            const bool exigido = cercado && (recibo.erroDados & classes[indice]);
            const auto& HC = *registros[indice];
            const auto& rota = *rotas[indice];
            const bool valido = cercado && identidadeValida && exigido && recibo.diagnosticoConferido &&
                !(recibo.bitsTestemunhosIncompletos & classes[indice]) &&
                !(recibo.bitsHCIncompletos & classes[indice]) &&
                moe_grande::conferir_testemunho_HC(HC, rota, identidade);
            const char* motivo = !identidadeValida ? "identidade_HOST_divergente" :
                !exigido ? "nao_reproducao_classe" : rota.camada != moe_grande::CAMADA_HC_MOE ?
                "vencedor_fora_camada3" : !valido ? "payload_incompleto_ou_divergente" : "associado_ao_vencedor";
            if (exigido && !valido) falhou_ = true;
            if (std::fprintf(stderr, "prefill_HC modo=%s classe=%s bloco=%llu chamada=%llu requisicao=%llu p=%lld M=%u contexto_anterior=%lld contexto_ultimo=%lld camada_alvo=3 valido=%u diagnostico=%s motivo=%s estado=%u camada_vencedor=%u token_vencedor=%u token_payload=%u identidade_payload_chamada=%llu identidade_payload_requisicao=%llu identidade_payload_p=%lld identidade_payload_M=%u identidade_payload_camada=%u identidade_payload_contexto_anterior=%lld identidade_payload_contexto_ultimo=%lld",
                modo, nomes[indice], (unsigned long long)bloco_, (unsigned long long)identidade.chamada,
                (unsigned long long)identidade.requisicao, (long long)identidade.posicao, identidade.tokens,
                (long long)identidade.contextoAnterior, (long long)identidade.contextoUltimo, unsigned(valido),
                valido ? "conferido" : "inconclusivo", motivo, HC.estado,
                rota.camada, rota.token, HC.token,
                (unsigned long long)HC.identidade.chamada, (unsigned long long)HC.identidade.requisicao,
                (long long)HC.identidade.posicao, HC.identidade.tokens, HC.identidade.camada,
                (long long)HC.identidade.contextoAnterior, (long long)HC.identidade.contextoUltimo) < 0) falhou_ = true;
            const moe_grande::ResumoNaoFinitosMOE* resumos[]{&HC.normadoBF16, &HC.baixoBF16, &HC.entradaBF16};
            const char* vetores[]{"normado_antes_BF16", "baixo_antes_BF16", "X_depois_BF16"};
            for (uint32_t vetor = 0; vetor < 3; ++vetor) {
                const auto& resumo = *resumos[vetor];
                char elementos[32] = "ausente", quantidade[32] = "ausente";
                char primeiroIndice[32] = "ausente", primeirosBits[32] = "ausente";
                if (cercado && resumo.presente == 1) {
                    std::snprintf(elementos, sizeof elementos, "%u", resumo.elementos);
                    std::snprintf(quantidade, sizeof quantidade, "%u", resumo.naoFinitos);
                    if (resumo.naoFinitos) {
                        std::snprintf(primeiroIndice, sizeof primeiroIndice, "%u", resumo.primeiroIndice);
                        std::snprintf(primeirosBits, sizeof primeirosBits, "%08x", resumo.primeirosBits);
                    }
                }
                if (std::fprintf(stderr, " %s_presente=%u %s_elementos=%s %s_nao_finitos=%s %s_primeiro_indice=%s %s_primeiros_bits=%s",
                    vetores[vetor], resumo.presente, vetores[vetor], elementos, vetores[vetor], quantidade,
                    vetores[vetor], primeiroIndice, vetores[vetor], primeirosBits) < 0) falhou_ = true;
            }
            if (std::fprintf(stderr, " payload_completo=%u cerca_HIP_comprovada=%u fronteira_antes=apos_HC_BAIXO_antes_HC_CIMA fronteira_depois=apos_HC_CIMA_antes_roteador operandos_originais=nao_certificados corrupcao_transitoria=nao_excluida perturbacao_possivel=sim\n",
                unsigned(valido), unsigned(cercado)) < 0) falhou_ = true;
        }
        if (std::fflush(stderr)) falhou_ = true;
    }

    /**
     * Exporta os primeiros escritores de ID repetido e peso inválido após a cerca real.
     * @param recibo controle limitado relido pela mesma D2H da conclusão
     * @return void
     * @throws Nenhuma; falha diagnóstica fica explícita sem substituir a causa original.
     * @llmdoc Imprime IDs e bits F32 crus, sem revalidar pesos na CPU. Cada classe
     *   declara presença exigida pelo latch e sua conferência após hipSuccess.
     *   Ausência/inconsistência publica inconclusão e invalida a observação, nunca
     *   limpa pendência. CAS não prova menor token, primeiro produtor físico ou
     *   causa a montante. Os resumos GPU de entrada/logits são releituras pós-cauda,
     *   não operandos certificados da aritmética; finitude não exclui corrupção
     *   transitória anterior. Ausência fica explícita, nunca contagem zero implícita.
     *   O diagnóstico opt-in pode perturbar a própria execução.
     */
    void registrar_roteamento(const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        registrar_produtores_QSA(recibo);
        registrar_fontes_combinar_QSA(recibo);
        registrar_publicacao_local_QSA(recibo);
        registrar_projecao_QSA(recibo);
        registrar_norma(recibo);
        registrar_HC(recibo);
        if (!recibo.diagnosticoSolicitado) return;
        if (!recibo.cercaConcluida || recibo.retornoHIP != hipSuccess || recibo.fluxo != fluxo_) {
            falhou_ = true;
            std::fprintf(stderr, "prefill_roteamento diagnostico=inconclusivo motivo=ausente_sem_cerca_HIP_valida bloco=%llu p=%lld M=%u\n",
                (unsigned long long)bloco_, (long long)posicao_, linhas_);
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        const bool completo = recibo.diagnosticoConferido && !recibo.bitsTestemunhosIncompletos;
        if (!completo) falhou_ = true;
        if (std::fprintf(stderr, "prefill_roteamento diagnostico=%s bloco=%llu requisicao=%llu p=%lld M=%u conferido_apos_cerca_HIP=%u bits_acumulados=%u classes_incompletas=%u testemunhos_independentes=2 menor_token_universal=nao primeiro_produtor_fisico=nao causa_a_montante=nao perturbacao_possivel=sim\n",
            completo ? "conferido" : "inconclusivo", (unsigned long long)bloco_,
            (unsigned long long)requisicao_, (long long)posicao_, linhas_, unsigned(recibo.diagnosticoConferido),
            recibo.erroDados, recibo.bitsTestemunhosIncompletos) < 0) falhou_ = true;
        const uint32_t classes[]{moe_grande::ID_REPETIDO, moe_grande::PESO_INVALIDO};
        const char* nomes[]{"ID_REPETIDO", "PESO_INVALIDO"};
        const moe_grande::RegistroRoteamentoInvalidoMOE* registros[]{
            &recibo.diagnostico.primeiroIDRepetido, &recibo.diagnostico.primeiroPesoInvalido};
        for (uint32_t indice = 0; indice < 2; ++indice) {
            const auto& registro = *registros[indice];
            const bool exigido = (recibo.erroDados & classes[indice]) != 0;
            const bool valido = recibo.diagnosticoConferido && !(recibo.bitsTestemunhosIncompletos & classes[indice]);
            if (!valido) falhou_ = true;
            if (registro.estado != 2) {
                if (std::fprintf(stderr, "prefill_roteamento classe=%s bloco=%llu p=%lld M=%u registro=ausente estado=%u exigido=%u bits_acumulados=%u valido=%u diagnostico=%s entrada_BF16_presente=%u logits_F32_presente=%u snapshot_payload_completo=0\n",
                    nomes[indice], (unsigned long long)bloco_, (long long)posicao_, linhas_, registro.estado,
                    unsigned(exigido), recibo.erroDados, unsigned(valido), valido ? "classe_ausente_no_latch" : "inconclusivo",
                    registro.entradaBF16.presente, registro.logitsF32.presente) < 0)
                    falhou_ = true;
                continue;
            }
            if (std::fprintf(stderr, "prefill_roteamento classe=%s primeiro_escritor_observado=sim menor_token_universal=nao bloco=%llu requisicao=%llu p=%lld M=%u camada=%u token=%u slot=%u slot_anterior=%u id=%d peso_F32_bits=%08x porta_F32_bits=%08x bits_porta=%u bits_slot=%u bits_token=%u bits_acumulados=%u exigido=%u valido=%u diagnostico=%s ids=",
                nomes[indice], (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
                registro.camada, registro.token, registro.slot, registro.slotAnterior, registro.id,
                registro.pesoBits, registro.portaBits, registro.bitsPorta, registro.bitsSlot, registro.bits, recibo.erroDados,
                unsigned(exigido), unsigned(valido), valido ? "testemunho_conferido" : "inconclusivo") < 0) falhou_ = true;
            for (uint32_t k = 0; k < moe_grande::ESCOLHAS; ++k)
                if (std::fprintf(stderr, "%s%d", k ? "," : "", registro.ids[k]) < 0) falhou_ = true;
            if (std::fprintf(stderr, " pesos_F32_bits=") < 0) falhou_ = true;
            for (uint32_t k = 0; k < moe_grande::ESCOLHAS; ++k)
                if (std::fprintf(stderr, "%s%08x", k ? "," : "", registro.pesosBits[k]) < 0) falhou_ = true;
            if (std::fprintf(stderr, " validacao_predicados=GPU conferencia_metadados=HOST_apos_cerca") < 0) falhou_ = true;
            const moe_grande::ResumoNaoFinitosMOE* resumos[]{&registro.entradaBF16, &registro.logitsF32};
            const char* vetores[]{"entrada_BF16", "logits_F32"};
            for (uint32_t vetor = 0; vetor < 2; ++vetor) {
                const auto& resumo = *resumos[vetor];
                char elementos[32] = "ausente", quantidade[32] = "ausente";
                char primeiroIndice[32] = "ausente", primeirosBits[32] = "ausente";
                if (resumo.presente == 1) {
                    std::snprintf(elementos, sizeof elementos, "%u", resumo.elementos);
                    std::snprintf(quantidade, sizeof quantidade, "%u", resumo.naoFinitos);
                    if (resumo.naoFinitos) {
                        std::snprintf(primeiroIndice, sizeof primeiroIndice, "%u", resumo.primeiroIndice);
                        std::snprintf(primeirosBits, sizeof primeirosBits, "%08x", resumo.primeirosBits);
                    }
                }
                if (std::fprintf(stderr, " %s_presente=%u %s_elementos=%s %s_nao_finitos=%s %s_primeiro_indice=%s %s_primeiros_bits=%s",
                    vetores[vetor], resumo.presente, vetores[vetor], elementos, vetores[vetor], quantidade,
                    vetores[vetor], primeiroIndice, vetores[vetor], primeirosBits) < 0) falhou_ = true;
            }
            if (std::fprintf(stderr, " snapshot_payload_completo=1 snapshot_fronteira=apos_cauda_em_contar_rotas_antes_reuso operandos_originais=nao_certificados corrupcao_transitoria_anterior=nao_excluida perturbacao_possivel=sim\n") < 0)
                falhou_ = true;
        }
        if (std::fflush(stderr)) falhou_ = true;
    }
    /**
     * Publica a causa original antes da retenção e de qualquer destrutor pai.
     * @param erro exceção capturada pelo catch interno que ainda conserva os donos
     * @param recibo última API real da conclusão ou ausência explícita
     * @return void
     * @llmdoc Só formata estado HOST já registrado; não chama HIP ou recupera o
     *   processo atual. A fase indica a última fronteira visitada, não prova qual
     *   instrução device falhou. Ausência de retorno/latch nunca vira zero medido.
     *   Em registros, publica também tentativas, sucessos e o primeiro erro/fronteira
     *   com validade zero, inclusive quando a falha semântica impede exportar().
     */
    void registrar_falha(const std::exception_ptr& erro, const moe_grande::ReciboConclusaoMOE& recibo) noexcept {
        falhou_ = true;
        char retornoHIP[32] = "ausente", erroDados[32] = "ausente";
        if (recibo.API) std::snprintf(retornoHIP, sizeof retornoHIP, "%d", int(recibo.retornoHIP));
        if (recibo.cercaConcluida) std::snprintf(erroDados, sizeof erroDados, "%u", recibo.erroDados);
        std::fprintf(stderr, "perfil_prefill falha_original bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p fase=%s camada=%d etapas_visitadas=%zu marcas_gravadas=%zu esperadas=%zu erro_HIP_eventos=%d evento_final_gravado=%u API_conclusao=%s retorno_HIP_conclusao=%s cerca_HIP_comprovada=%u erro_dados_MOE=%s pendente_HIP=%u\n",
            (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
            reinterpret_cast<void*>(fluxo_), ultimaEtapa_.nome ? ultimaEtapa_.nome : "antes_primeira_marca",
            ultimaEtapa_.camada, etapasVisitadas_, marcas_, INTERVALOS, int(erro_), unsigned(fechada_),
            recibo.API ? recibo.API : "ausente", retornoHIP, unsigned(recibo.cercaConcluida), erroDados, unsigned(pendente_));
        if (subetapasAmostradas_) registrar_resumo_subetapas(false, 0);
        else if (etapasAmostradas_) registrar_resumo_amostrado(false, 0);
        else if (somenteFaixaPrevia_) registrar_observacao_faixa_previa(false);
        else if (somenteRegistros_) registrar_observacao_registros(false);
        try {
            if (erro) std::rethrow_exception(erro);
            std::fprintf(stderr, "perfil_prefill excecao_original=ausente\n");
        } catch (const std::exception& causa) {
            std::fprintf(stderr, "perfil_prefill excecao_original=%s\n", causa.what());
        } catch (...) {
            std::fprintf(stderr, "perfil_prefill excecao_original=nao_padrao\n");
        }
        std::fflush(stderr);
    }
    /**
     * Publica falha anterior à conclusão nativa antes da retenção dos pais.
     * @param erro exceção original ainda ativa no escopo HOST do pedido
     * @return void somente sem pendência
     * @throws Propaga a fronteira de retenção do dono HOST se houver pendência.
     * @llmdoc O wrapper não possui recibo da cerca; sua ausência fica explícita.
     *   Falha já cercada não é registrada novamente nem substitui a causa nativa.
     *   O recibo ausente é constante e tem armazenamento estático, sem construir
     *   um payload integral na pilha do caminho de exceção ou fazer consulta HIP.
     */
    void registrar_e_reter_falha_pendente(const std::exception_ptr& erro) {
        if (!pendente_) return;
        static constinit const moe_grande::ReciboConclusaoMOE reciboAusente{};
        registrar_falha(erro, reciboAusente);
        reter_se_pendente();
    }
    /**
     * Exporta os intervalos reais após controles e parede HOST publicados.
     * @return void
     * @llmdoc Não reprocessa trace nem calcula métricas físicas na CPU. Usa somente
     *   hipEventElapsedTime após a cerca normal. Ausência/erro não produz zero fake;
     *   falhas ficam retidas para validar() após todas as provas normais.
     *   Em reserva, publica somente a observação HOST após a mesma cerca, sem
     *   Query/ElapsedTime e sem apresentar ausência de tempos como cobertura válida.
     *   Em registros, exige 486 retornos hipSuccess e a cerca existente, publica
     *   somente o recibo de API e não lê a tabela etapas_ ou consulta eventos.
     *   Em faixa prévia, exige 486 sucessos prévios, 485 visitas HOST e a fronteira
     *   final visitada sem registros intercalados, após o mesmo recibo normal MoE.
     *   Em amostradas, exporta52recortes e recibo433/53, nunca485intervalos;
     *   nenhum registro prévio participa de Query/ElapsedTime.
     */
    void exportar() noexcept {
        if (subetapasAmostradas_) { exportar_subetapas(); return; }
        if (etapasAmostradas_) { exportar_amostras(); return; }
        if (somenteFaixaPrevia_) {
            const bool observacaoValida = !falhou_ && !pendente_ && erro_ == hipSuccess &&
                faixaPreviaIniciada_ && tentativasFaixaPrevia_ == INTERVALOS + 1 &&
                sucessosFaixaPrevia_ == INTERVALOS + 1 && etapasVisitadas_ == INTERVALOS &&
                fronteiraFinalVisitada_ && !marcas_ && !fechada_ && !tentativaFinal_ &&
                !tentativasRegistros_ && !sucessosRegistros_ && blocosConcluidos_ + 1 == bloco_;
            if (observacaoValida) ++blocosConcluidos_;
            else falhou_ = true;
            registrar_observacao_faixa_previa(observacaoValida);
            return;
        }
        if (somenteRegistros_) {
            const bool observacaoValida = !falhou_ && !pendente_ && erro_ == hipSuccess && fechada_ &&
                tentativaFinal_ && tentativasRegistros_ == INTERVALOS + 1 &&
                sucessosRegistros_ == INTERVALOS + 1 && marcas_ == INTERVALOS &&
                etapasVisitadas_ == INTERVALOS && blocosConcluidos_ + 1 == bloco_;
            if (observacaoValida) ++blocosConcluidos_;
            else falhou_ = true;
            registrar_observacao_registros(observacaoValida);
            return;
        }
        if (somenteReserva_) {
            const bool observacaoValida = !pendente_ && erro_ == hipSuccess && !marcas_ && !fechada_ &&
                etapasVisitadas_ == INTERVALOS && blocosConcluidos_ + 1 == bloco_;
            if (observacaoValida) ++blocosConcluidos_;
            else falhou_ = true;
            if (std::fprintf(stderr, "perfil_prefill modo=reserva bloco=%llu requisicao=%llu p=%lld M=%u observacao_valida=%u pendente_HIP=%u etapas_HOST_visitadas=%zu registros_eventos=%zu evento_final_gravado=%u tempos=nao_coletados cobertura_temporal=ausente\n",
                (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
                unsigned(observacaoValida), unsigned(pendente_), etapasVisitadas_, marcas_, unsigned(fechada_)) < 0)
                falhou_ = true;
            if (std::fflush(stderr)) falhou_ = true;
            return;
        }
        if (pendente_ || !fechada_ || marcas_ != INTERVALOS) falhou_ = true;
        if (erro_ == hipSuccess && !pendente_ && fechada_)
            erro_ = hipEventQuery(eventos_[marcas_]);
        if (erro_ != hipSuccess || pendente_ || !fechada_ || marcas_ != INTERVALOS) {
            falhou_ = true;
            std::fprintf(stderr, "perfil_prefill bloco=%llu requisicao=%llu p=%lld M=%u valido=0 erro_HIP=%d marcas=%zu esperadas=%zu cobertura=ausente_ou_incompleta intervalo_ms=ausente\n",
                (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_, int(erro_), marcas_, INTERVALOS);
            return;
        }
        ++blocosConcluidos_;
        for (size_t indice = 0; indice < marcas_; ++indice) {
            float intervalo = 0.0f;
            const auto erro = hipEventElapsedTime(&intervalo, eventos_[indice], eventos_[indice + 1]);
            const auto& etapa = etapas_[indice];
            if (erro != hipSuccess || !std::isfinite(intervalo) || intervalo < 0.0f) {
                falhou_ = true;
                std::fprintf(stderr, "perfil_prefill bloco=%llu p=%lld M=%u camada=%d etapa=%s valido=0 erro_HIP=%d intervalo_ms=ausente\n",
                    (unsigned long long)bloco_, (long long)posicao_, linhas_, etapa.camada, etapa.nome, int(erro));
                continue;
            }
            if (std::fprintf(stderr, "perfil_prefill bloco=%llu requisicao=%llu p=%lld M=%u fluxo=%p camada=%d etapa=%s valido=1 intervalo_GPU_ms=%.6f NPU_no_intervalo=%u transferencia_explicita=%u escopo=intervalo_stream_com_lacunas_HOST_nao_computacao_ativa\n",
                (unsigned long long)bloco_, (unsigned long long)requisicao_, (long long)posicao_, linhas_,
                reinterpret_cast<void*>(fluxo_), etapa.camada, etapa.nome, double(intervalo), unsigned(etapa.NPU), unsigned(etapa.transferencia)) < 0)
                falhou_ = true;
        }
        if (std::fflush(stderr)) falhou_ = true;
    }
    /**
     * Confere a coleta no fechamento normal, depois das provas do modelo.
     * @return void
     * @throws std::runtime_error coleta falhou, não foi consumida ou não cobriu bloco
     * @llmdoc Não autoriza retry nem sucesso silencioso; erro original da cadeia
     *   tem precedência, pois o fechamento só chega aqui após as provas normais.
     *   Em reserva, exige uma observação por bloco cercado, não intervalos temporais.
     *   Em registros, exige recibo completo dos 486 registros por bloco cercado;
     *   aprovação diagnóstica não declara cobertura temporal. Em faixa prévia,
     *   exige uma observação completa por bloco, sem evento final de cadeia.
     *   Em amostradas, exige52intervalos válidos por bloco e recibo433/53completo;
     *   a aprovação numérica dos logits pertence ao confronto da mesma captura.
     */
    void validar() const {
        if (falhou_ || pendente_ || !blocosConcluidos_ || blocosConcluidos_ != bloco_)
            throw std::runtime_error("perfil prefill inválido ou ausente; cálculo/provas não relaxados");
    }
    /**
     * Confere a coleta no fechamento de uma troca recusada na primeira linha.
     * @return void
     * @throws std::runtime_error coleta falhou, ficou pendente ou algum bloco chegou a ser iniciado
     * @llmdoc A recusa limpa não executa nenhum bloco: o perfil válido é o vazio (nenhum bloco iniciado nem
     *   concluído, sem pendência nem falha). Não substitui o validar do término normal.
     */
    void validar_sem_bloco() const {
        if (falhou_ || pendente_ || bloco_ || blocosConcluidos_)
            throw std::runtime_error("perfil prefill de troca recusada com bloco iniciado, pendência ou falha");
    }
};

/** @llmdoc Escolhas explícitas herdadas da referência/receita, sem grade inferida do hardware. */
struct ConfiguracaoPrefill {
    uint32_t capacidadeTokens;
    uint32_t janela;
    uint32_t partesAtencao;
    uint32_t tilesPorParte;
    uint32_t blocosMoE;
    uint32_t blocosCabeca;
    bool antecipacaoSubmetida;
    hipStream_t fluxo;
    float* logitsDiagnostico = nullptr;  ///< banco opt-in F32[248320], externo à arena reutilizada
    hipEvent_t inicioMedicao = nullptr;  ///< eventos já reservados antes do Engram
    hipEvent_t fimMedicao = nullptr;
    npu::PlugPrefillE3* npu = nullptr;  ///< não possuído; nulo mantém a rota GPU declarada
    PerfilEtapasPrefill* perfil = nullptr;  ///< dono forte no HOST; nulo não registra eventos de etapas
    moe_grande::ControleDiagnosticoMOE* diagnosticoRota = nullptr;  ///< banco real opt-in reservado antes do Engram
    moe_grande::VistaHCMOE diagnosticoHC{};  ///< modos HC/norma explícitos; vazio no default/primeira_rota
    moe_grande::DonoHOSTHCAtencao* donoHCAtencao = nullptr;  ///< HOSTheap emprestado, nunca parâmetroGPU
    moe_grande::DonoHOSTPublicacaoHCAtencao* donoPublicacaoHCAtencao = nullptr;  ///< destino5024bytes subordinado516
    /// Preparo Engram deste bloco já iniciado pelo dono (hash consumido, linhas em leitura); o executor o move.
    /// Nulo inicia aqui. Exclusivo com antecipacaoSubmetida.
    host_win::PreparoEngramPrefillGrande* engramAntecipado = nullptr;
    /// Área HOST fixada (hipHostMalloc), reservada antes do Engram, de onde sai a cópia H2D dos tokens.
    int64_t* tokensFixados = nullptr;
    uint32_t capacidadeTokensFixados = 0;  ///< tokens que cabem em tokensFixados
    /// Zeragem da abertura adiada pelo laço: executada uma única vez na camada 0 após a entrada densa.
    std::function<void()>* zeragemAdiada = nullptr;
    /// Total de páginas físicas do pool compartilhado QSA (0 = capacidadeTokens / 16 por vaga).
    uint32_t paginasPoolQSA = 0;
    /// Verdadeiro quando o modo opt-in `kv_cache=fp8` (OCP FP8 E4M3FN) está ativo no pool KV da QSA.
    bool kvCacheFp8 = false;
    /// Entrada multimodal da requisição (vetores de imagem e M-RoPE por slot), do dono HOST da vaga; nulo = texto puro.
    /// O executor a usa só quando o bloco inteiro está dentro do prompt (chamada_usa_multimodal): o embedding das
    /// linhas de imagem vem do vetor e a preparação QSA gira pelas posições T, H e W do slot.
    const EntradaMultimodalPrefill* multimodal = nullptr;
    /// Buffer opt-in BF16 `[<= 2048, 5*H]` para capturar os 5 taps HC da cauda do prefill para o DFlash2 (nullptr = desligado).
    uint16_t* tapsDFlash2Prefill = nullptr;
    /// Verdadeiro em blocos intermediários do prompt cujos logits/argmax não serão consumidos pelo chamador (Onda 9B P9.1).
    bool pularCabeca = false;
};

/**
 * Indica se algum diagnóstico opt-in do MoE ou do HC está ligado no bloco.
 * @param configuracao configuração do bloco
 * @return bool verdadeiro com qualquer controle de rota, HC, norma, projeção/publicação/fontes/produtores QSA ou HC
 *   da atenção
 * @throws Não lança.
 * @llmdoc Com diagnóstico ligado o executor conserva o caminho de antes (combinar_parcelas, combinar_HC_prefill e a
 *   norma seguinte separados): os modos diagnósticos foram contratados sobre essa sequência de kernels.
 */
inline bool diagnostico_MoE_HC_ligado(const ConfiguracaoPrefill& configuracao) noexcept {
    const auto& vista = configuracao.diagnosticoHC;
    return configuracao.diagnosticoRota || vista.controle || vista.controleNorma || vista.controleProjecaoQSA ||
        vista.controlePublicacaoLocalQSA || vista.controleFontesCombinarQSA || vista.controleProdutoresQSA ||
        vista.controleHCAtencao || vista.publicacaoHCAtencao;
}

/** @llmdoc Resultado device concluído; controles/contexto só podem ser comprometidos pelo dono depois do retorno. */
struct ResultadoPrefill {
    f3s::ResultadoCabeca cabeca;
    float* residuoHC;
    std::array<prefill_recorrencias::ControleGDN, dimensoes_modelo::CAMADAS> controles;
    host_win::EngramPrefillGrande engram;
    /// Quantas vezes controle_gdn_final foi aplicado aos controles de entrada: 1 neste executor, K no executor M8B.
    uint32_t subblocos = 1;
    /// Verdadeiro quando norma_final, HC_final e lm_head foram omitidos por pularCabeca (cabeca contém sentinela).
    bool cabecaPulada = false;
};

/** @llmdoc Estado de vida obrigatório do executor; erros de limpeza não substituem a causa original. */
struct CicloPrefill {
    bool invalidada = false;
    bool controlesPendentes = false;
    float* residuoPendente = nullptr;
    std::exception_ptr erroOriginal;
    std::exception_ptr erroLimpeza;
    std::exception_ptr erroAntecipacao;
};

/** @llmdoc Cursor de uma fase: não possui memória e não a compartilha com execução concorrente. */
class CursorTemporarios {
    uint64_t base_;
    uint64_t capacidade_;
    uint64_t usados_ = 0;
public:
    /**
     * Liga uma arena já reservada para uma única fase.
     * @param base endereço device alinhado
     * @param capacidade bytes disponíveis na fase
     * @return cursor vazio
     * @throws std::runtime_error arena nula ou desalinhada
     * @llmdoc A fase seguinte pode reutilizar os mesmos bytes somente no mesmo stream.
     */
    CursorTemporarios(uint64_t base, uint64_t capacidade) : base_(base), capacidade_(capacidade) {
        if (!base || base % 256) throw std::runtime_error("arena temporária ausente ou desalinhada");
        (void)somar_bytes(base, capacidade);
    }

    /**
     * Reserva um banco tipado com início alinhado a256bytes.
     * @tparam T tipo de armazenamento
     * @param elementos quantidade de elementos
     * @return T* endereço device do intervalo, sem desreferência no host
     * @throws std::runtime_error overflow ou capacidade insuficiente
     * @llmdoc Mesma regra de alinhamento de somar_bancos do orçamento composto.
     */
    template <class T>
    T* reservar(uint64_t elementos) {
        const uint64_t bytes = multiplicar_bytes(elementos, sizeof(T));
        const uint64_t reservados = alinhar_bytes(bytes);
        if (usados_ > capacidade_ || reservados > capacidade_ - usados_)
            throw std::runtime_error("bancos temporários excedem a arena prefill");
        auto* ponteiro = reinterpret_cast<T*>(somar_bytes(base_, usados_));
        usados_ = somar_bytes(usados_, reservados);
        return ponteiro;
    }
};

/** @llmdoc Áreas MoE de uma fase; erro fica no banco comum, não na arena da fase. */
struct TrabalhoMoE {
    moe_grande::Roteador roteador{};
    moe_grande::Agrupamento agrupamento{};
    moe_grande::Saidas saidas{};
};

/**
 * Liga os bancos MoE a uma fase da arena.
 * @param m tokens externos
 * @param cursor cursor exclusivo da fase
 * @param entrada ativação BF16[M,2560] comum
 * @param saida saída F32[M,2560] comum
 * @param erro controleFalha exclusivo vivo durante todo o bloco
 * @param diagnostico controle opt-in já reservado, sem nova alocação
 * @param camada identidade transmitida ao kernel contar_rotas
 * @param bytesEntrada capacidade real do banco comum de entrada, obrigatória no diagnóstico
 * @return TrabalhoMoE descritores reais de roteador/agrupamento/aritmética
 * @throws std::runtime_error capacidade insuficiente
 * @llmdoc A ordem das reservas é a mesma de bytes_temporarios_MoE. A vista
 *   diagnóstica usa o trabalho realmente reservado e a capacidade do banco comum.
 *   Projeção e cauda terminam antes da CSR no mesmo stream; a cauda só lê logits,
 *   contar_rotas os resume antes de outro operador/camada reutilizar a arena.
 *   Confere que o trabalho do roteador começa no fim
 *   das parcelas, onde a cauda grava e a porta lê a cópia FP16 da entrada.
 *   O acumulador da redução começa nas parcelas, onde a combinação fundida o lê; moe_grande::enfileirar o troca pela
 *   saída só na própria cópia (candidata K12b).
 */
inline TrabalhoMoE ligar_MoE(uint32_t m, CursorTemporarios& cursor, uint16_t* entrada,
                            float* saida, uint32_t* erro, moe_grande::ControleDiagnosticoMOE* diagnostico = nullptr,
                            uint32_t camada = 0, uint64_t bytesEntrada = 0) {
    const auto o = moe_grande::orcar(m);
    TrabalhoMoE trabalho;
    auto& r = trabalho.roteador;
    auto& a = trabalho.agrupamento;
    r.x = entrada;
    r.indices = cursor.reservar<int32_t>(o.indices / 4);
    r.pesos = cursor.reservar<float>(o.pesos / 4);
    r.compartilhado = cursor.reservar<float>(o.compartilhado / 4);
    a.contagens = cursor.reservar<uint32_t>(o.contagens / 4);
    a.prefixos = cursor.reservar<uint32_t>(o.prefixos / 4);
    a.totais = cursor.reservar<uint32_t>(o.totais / 4);
    a.deslocamentos = cursor.reservar<uint32_t>(o.deslocamentos / 4);
    a.tokens = cursor.reservar<uint32_t>(o.tokens / 4);
    a.coeficientes = cursor.reservar<float>(o.coeficientes / 4);
    a.linhas = cursor.reservar<uint32_t>(o.linhas / 4);
    a.faixas = cursor.reservar<moe_grande::FaixaEspecialista>(o.faixas / sizeof(moe_grande::FaixaEspecialista));
    a.numero_faixas = cursor.reservar<uint32_t>(1);
    a.erro = erro;
    a.diagnostico = diagnostico; a.camadaDiagnostico = camada;
    a.capacidade_faixas = moe_grande::dimensionar(m).capacidade_faixas;
    trabalho.saidas.intermediario = cursor.reservar<uint16_t>(o.intermediario / 2);
    trabalho.saidas.parcelas = cursor.reservar<float>(o.parcelas / 4);
    trabalho.saidas.saida = saida;
    trabalho.saidas.acumulador = trabalho.saidas.parcelas;
    r.trabalho = cursor.reservar<uint8_t>(o.trabalho_roteador);
    r.bytes_trabalho = o.trabalho_roteador;
    r.tokens = m;
    // A cauda do roteador grava a cópia FP16 da entrada em r.trabalho − bytes_ativacao_FP16 e a porta a lê em
    // parcelas + deslocamento_ativacao_FP16: os dois endereços só coincidem com as parcelas logo antes do trabalho.
    if (reinterpret_cast<unsigned char*>(trabalho.saidas.parcelas) + o.parcelas != static_cast<unsigned char*>(r.trabalho) ||
        moe_grande::deslocamento_ativacao_FP16(m) + moe_grande::bytes_ativacao_FP16(m) != o.parcelas)
        throw std::runtime_error("MoE: cópia FP16 da entrada exige o trabalho do roteador logo depois das parcelas");
    if (diagnostico) {
        if (bytesEntrada < o.x || bytesEntrada > SIZE_MAX)
            throw std::runtime_error("snapshot MoE exige capacidade real da entrada BF16");
        a.fronteiraRoteador = {r.x, static_cast<const unsigned char*>(r.trabalho),
            size_t(bytesEntrada), r.bytes_trabalho, m, camada};
    }
    return trabalho;
}

/** @llmdoc Plano e áreas split-K (parciais e contadores) do HC baixo de um mixer, na arena TEMP_HC da fase. */
struct TemporariosHCBaixo {
    prefill_denso::PlanoDenso plano{};
    float* parciais = nullptr;
    uint32_t* contadores = nullptr;
};

/**
 * Reserva as áreas split-K do HC baixo de um mixer, na ordem fixa parciais → contadores.
 * @param m tokens externos
 * @param final verdadeiro no mixer final (down N320, sem injeção)
 * @param baseTemporarios arena temporária da classe HC
 * @param bytesTemporarios capacidade da arena
 * @return TemporariosHCBaixo plano e ponteiros device, sem desreferência no HOST
 * @throws std::runtime_error arena ausente, desalinhada ou insuficiente
 * @throws std::invalid_argument forma densa inválida
 * @llmdoc Única fonte dos endereços: a norma que precede o mixer zera exatamente estes contadores, e o
 *   enfileirar_misturador recalcula pelos mesmos argumentos e confere que são os mesmos.
 */
inline TemporariosHCBaixo reservar_temporarios_HC_baixo(uint32_t m, bool final, uint64_t baseTemporarios,
                                                         uint64_t bytesTemporarios) {
    TemporariosHCBaixo reserva;
    reserva.plano = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_BAIXO, int(m),
        final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO), dimensoes_modelo::HC_LARGURA);
    CursorTemporarios cursor(baseTemporarios, bytesTemporarios);
    reserva.parciais = cursor.reservar<float>(reserva.plano.bytesParciais / 4);
    reserva.contadores = cursor.reservar<uint32_t>(reserva.plano.bytesContadores / 4);
    return reserva;
}

/**
 * Reserva as áreas split-K do HC baixo de um mixer e exige contadores inteiros, para quem os zera antes dele.
 * @param m tokens externos
 * @param final verdadeiro no mixer final
 * @param temporariosHC arena TEMP_HC (base, bytes) do mixer
 * @return TemporariosHCBaixo plano e ponteiros device
 * @throws std::runtime_error arena inválida ou contadores ausentes/não inteiros
 * @throws std::invalid_argument forma densa inválida
 * @llmdoc Comum à norma que precede o mixer e à combinação fundida que a substitui: as duas zeram exatamente os
 *   contadores de reservar_temporarios_HC_baixo(m, final, ...).
 */
inline TemporariosHCBaixo reservar_contadores_HC_baixo(uint32_t m, bool final,
                                                        std::pair<uint64_t, uint64_t> temporariosHC) {
    const auto reserva = reservar_temporarios_HC_baixo(m, final, temporariosHC.first, temporariosHC.second);
    if (!reserva.plano.bytesContadores || reserva.plano.bytesContadores % sizeof(uint32_t))
        throw std::runtime_error("HC baixo sem contadores split-K inteiros");
    return reserva;
}

/** Linhas produzidas pelo mixer final: primeira linha e quantidade, a partir da primeira linha do bloco. */
struct JanelaMisturadorFinal {
    uint32_t inicio;
    uint32_t linhas;
};

/**
 * Escolhe as linhas que o mixer final produz.
 * @param m tokens do bloco, de 1 a 32768
 * @param ultimoLadrilho verdadeiro no opt-in prefill_misturador_final=ultimo_ladrilho
 * @return JanelaMisturadorFinal {0, m} no padrão; no opt-in, do início do ladrilho de linhas que contém a linha m − 1
 *   até o fim do bloco
 * @throws std::invalid_argument m fora de 1..32768 ou ladrilhos de linha dos dois GEMM sem alinhamento comum
 * @llmdoc O passo é o maior ladrilho de linhas dos planos HC baixo (64) e HC cima (128), exigido múltiplo do
 *   outro. Com início múltiplo do passo, cada ladrilho do mixer restrito cobre as mesmas linhas, nas mesmas
 *   posições, que o ladrilho correspondente do mixer inteiro, e as linhas além do bloco repetem a mesma última
 *   linha (menor_denso(·, p.m − 1)); por isso os acumuladores WMMA, as partes split-K e a soma p0+…+p7 da linha
 *   m − 1 são as do caminho inteiro. Só a cabeça e os logits opcionais leem o mixer final, e só a linha m − 1.
 */
inline JanelaMisturadorFinal planejar_janela_misturador_final(uint32_t m, bool ultimoLadrilho) {
    const auto baixo = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_BAIXO, int(m),
        dimensoes_modelo::HC_POSTO, dimensoes_modelo::HC_LARGURA);
    const auto cima = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_CIMA, int(m),
        dimensoes_modelo::HC_LARGURA, dimensoes_modelo::HC_POSTO);
    if (!ultimoLadrilho) return {0, m};
    const int passo = baixo.linhasLadrilho > cima.linhasLadrilho ? baixo.linhasLadrilho : cima.linhasLadrilho;
    if (baixo.linhasLadrilho < 1 || cima.linhasLadrilho < 1 || passo % baixo.linhasLadrilho || passo % cima.linhasLadrilho)
        throw std::invalid_argument("ladrilhos de linha do mixer final sem alinhamento comum");
    const uint32_t inicio = (m - 1) / uint32_t(passo) * uint32_t(passo);
    return {inicio, m - inicio};
}

/**
 * Resolve quantas linhas o mixer seguinte produz, para reservar os contadores do HC baixo dele.
 * @param m tokens do bloco
 * @param linhasMisturador linhas do mixer seguinte; vazio quando ele produz as m linhas
 * @return uint32_t linhas do mixer seguinte, de 1 a m
 * @throws std::invalid_argument quantidade explícita fora de 1..m
 * @llmdoc Só o mixer final pode ser restrito (planejar_janela_misturador_final); a norma ou a combinação que o
 *   precede roda nas m linhas e zera os contadores do plano das linhas restritas.
 */
inline uint32_t linhas_do_misturador_seguinte(uint32_t m, std::optional<uint32_t> linhasMisturador) {
    if (!linhasMisturador) return m;
    if (!*linhasMisturador || *linhasMisturador > m)
        throw std::invalid_argument("linhas do mixer seguinte fora de 1..M");
    return *linhasMisturador;
}

/**
 * Enfileira a norma HC que precede um mixer, zerando nela os contadores split-K do HC baixo desse mixer.
 * @tparam COMBINAR aplica a combinação residual antes da norma
 * @param norma ponteiros da primitiva HC
 * @param m tokens externos
 * @param capacidades capacidades reais dos spans
 * @param final verdadeiro se o mixer seguinte é o final
 * @param temporariosHC arena TEMP_HC (base, bytes) do mixer seguinte
 * @param fluxo stream ordenado
 * @param linhasMisturador linhas do mixer seguinte (janela do mixer final); vazio quando ele produz as m linhas
 * @param reusarProjecaoAosPares verdadeiro apenas para a norma combinada do recorte alvo
 * @param residuoRamoUnico repassado a enfileirar_norma (norma combinada da camada 0 depois da expansão normada em
 *   ramo único, candidata K13b)
 * @return uint32_t* contadores zerados, a repassar ao enfileirar_misturador seguinte
 * @throws std::runtime_error contrato da norma, arena ou disjunção inválidos
 * @throws std::invalid_argument forma densa inválida ou linhasMisturador fora de 1..m
 * @throws std::logic_error residuoRamoUnico recusado por enfileirar_norma
 * @llmdoc Substitui o hipMemsetAsync do lancar_densa. No runtime HIP do Windows (PAL, sem envio direto) esse memset
 *   fecha a submissão e a fila só envia a seguinte depois de a GPU terminar a norma: nas filas das capturas 760/763
 *   (hc-baixo-prefill-r3) cada HC baixo começa ~0,44 ms depois do fim da norma, 95 vezes por bloco.
 *   A norma sempre roda nas m linhas; linhasMisturador só escolhe o plano dos contadores zerados.
 */
template <bool COMBINAR>
inline uint32_t* enfileirar_norma_antes_misturador(const f3_qsahc::ParamHCNorma& norma, uint32_t m,
    const CapacidadesHC& capacidades, bool final, std::pair<uint64_t, uint64_t> temporariosHC, hipStream_t fluxo,
    std::optional<uint32_t> linhasMisturador = std::nullopt, bool reusarProjecaoAosPares = false,
    bool residuoRamoUnico = false) {
    const auto reserva = reservar_contadores_HC_baixo(linhas_do_misturador_seguinte(m, linhasMisturador), final,
                                                      temporariosHC);
    enfileirar_norma<COMBINAR>(norma, m, capacidades, reserva.contadores,
                               uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo, reusarProjecaoAosPares,
                               residuoRamoUnico);
    return reserva.contadores;
}

/**
 * Enfileira a combinação fundida depois do MoE GPU de uma camada, zerando os contadores do HC baixo do mixer seguinte.
 * @param norma x (resíduo atual), inject, x_saida (resíduo novo), w_norma da norma seguinte e normado
 * @param m tokens externos
 * @param capacidades capacidades reais dos spans HC
 * @param agrupamento agrupamento MoE da camada (mapa linhas e latch de erro)
 * @param saidas saídas MoE da camada (parcelas completas da redução)
 * @param final verdadeiro se o mixer seguinte é o final
 * @param temporariosHC arena TEMP_HC (base, bytes) do mixer seguinte
 * @param fluxo stream ordenado
 * @param linhasMisturador linhas do mixer seguinte (janela do mixer final); vazio quando ele produz as m linhas
 * @return uint32_t* contadores zerados, a repassar ao enfileirar_misturador seguinte
 * @throws std::runtime_error contrato, arena ou disjunção inválidos
 * @throws std::invalid_argument forma densa inválida ou linhasMisturador fora de 1..m
 * @llmdoc Ocupa o lugar de combinar_parcelas (do moe_grande::enfileirar), combinar_HC_prefill e da
 *   enfileirar_norma_antes_misturador<false> da camada seguinte; os contadores são os mesmos que essa norma
 *   reservaria (reservar_contadores_HC_baixo com o mesmo final e as mesmas linhas do mixer seguinte). A
 *   combinação e a norma sempre rodam nas m linhas; linhasMisturador só escolhe o plano dos contadores zerados.
 */
inline uint32_t* enfileirar_combinacao_fundida_antes_misturador(const f3_qsahc::ParamHCNorma& norma, uint32_t m,
    const CapacidadesHC& capacidades, const moe_grande::Agrupamento& agrupamento, const moe_grande::Saidas& saidas,
    bool final, std::pair<uint64_t, uint64_t> temporariosHC, hipStream_t fluxo,
    std::optional<uint32_t> linhasMisturador = std::nullopt) {
    const auto reserva = reservar_contadores_HC_baixo(linhas_do_misturador_seguinte(m, linhasMisturador), final,
                                                      temporariosHC);
    enfileirar_combinacao_parcelas_normar_HC(norma, m, capacidades, agrupamento.linhas, saidas.parcelas,
        agrupamento.erro, reserva.contadores, uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo);
    return reserva.contadores;
}

/**
 * Enfileira a norma da combinação da atenção que adia o resíduo, zerando os contadores do HC baixo do mixer MoE.
 * @param norma x (resíduo antes da atenção), y_bloco (saída da atenção), inject, w_norma e normado; x_saida nulo
 * @param fatoresAtencao destino F32 [M][4] dos fatores da injeção da atenção
 * @param m tokens externos
 * @param capacidades capacidades reais dos spans HC
 * @param temporariosHC arena TEMP_HC (base, bytes) do mixer seguinte
 * @param fluxo stream ordenado
 * @return uint32_t* contadores zerados, a repassar ao enfileirar_misturador do HC MoE
 * @throws std::runtime_error contrato, arena ou disjunção inválidos
 * @throws std::invalid_argument forma densa inválida
 * @llmdoc Os mesmos contadores de enfileirar_norma_antes_misturador<true> com final falso e as m linhas.
 */
inline uint32_t* enfileirar_norma_adiando_residuo_antes_misturador(const f3_qsahc::ParamHCNorma& norma,
    float* fatoresAtencao, uint32_t m, const CapacidadesHC& capacidades, std::pair<uint64_t, uint64_t> temporariosHC,
    hipStream_t fluxo) {
    const auto reserva = reservar_contadores_HC_baixo(m, false, temporariosHC);
    enfileirar_norma_adiando_residuo(norma, fatoresAtencao, m, capacidades, reserva.contadores,
                                     uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo);
    return reserva.contadores;
}

/**
 * Enfileira a combinação fundida com o resíduo da atenção adiado, zerando os contadores do HC baixo seguinte.
 * @param norma x (= x_saida, resíduo antes da atenção), y_bloco (saída da atenção), inject do MoE, w_norma da norma
 *   seguinte e normado
 * @param fatoresAtencao fatores gravados pela norma adiada da mesma camada
 * @param m tokens externos
 * @param capacidades capacidades reais dos spans HC
 * @param agrupamento agrupamento MoE da camada (latch de erro)
 * @param saidas saídas MoE da camada (acumulador no começo das parcelas)
 * @param final verdadeiro se o mixer seguinte é o final
 * @param temporariosHC arena TEMP_HC (base, bytes) do mixer seguinte
 * @param fluxo stream ordenado
 * @param linhasMisturador linhas do mixer seguinte (janela do mixer final); vazio quando ele produz as m linhas
 * @return uint32_t* contadores zerados, a repassar ao enfileirar_misturador seguinte
 * @throws std::runtime_error contrato, arena ou disjunção inválidos
 * @throws std::invalid_argument forma densa inválida ou linhasMisturador fora de 1..m
 * @llmdoc Mesmos contadores de enfileirar_combinacao_fundida_antes_misturador; a combinação e a norma rodam nas m
 *   linhas.
 */
inline uint32_t* enfileirar_combinacao_adiada_antes_misturador(const f3_qsahc::ParamHCNorma& norma,
    const float* fatoresAtencao, uint32_t m, const CapacidadesHC& capacidades,
    const moe_grande::Agrupamento& agrupamento, const moe_grande::Saidas& saidas, bool final,
    std::pair<uint64_t, uint64_t> temporariosHC, hipStream_t fluxo, std::optional<uint32_t> linhasMisturador) {
    const auto reserva = reservar_contadores_HC_baixo(linhas_do_misturador_seguinte(m, linhasMisturador), final,
                                                      temporariosHC);
    enfileirar_combinacao_residuo_adiado_normar_HC(norma, fatoresAtencao, m, capacidades, saidas.parcelas,
        agrupamento.erro, reserva.contadores, uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo);
    return reserva.contadores;
}

/**
 * Seleção da inicialização GPU dos contadores do HC baixo da atenção (candidata K13a da Onda 2): nunca.
 * @param contadoresZerados contadores do HC baixo que o produtor anterior do stream já zerou
 * @return bool sempre falso
 * @throws std::logic_error contadores nulos (sem produtor que os zere)
 * @llmdoc Usada pelos dois executores (executar_prefill_grande e executar_prefill_M8B) no lugar da seleção
 *   atenção 3/M2048/p0 ou p2048. O store 0 de inicializar_contadores_HC repetia a zeragem da norma, da expansão
 *   normada ou da combinação fundida, que enfileirar_misturador exige iguais aos contadores do HC baixo. Contadores
 *   nulos (a zeragem ficaria com o hipMemsetAsync do lançador) não acontecem nos dois executores e são recusados,
 *   para a candidata nunca valer sem o produtor que justifica tirar o store. Sem a seleção, os blocos da atenção 3 em
 *   M2048 nas posições 0 e 2048 passam também à divisão 128x336 + 64x336 que todo outro HC baixo M2048 já usa, com a
 *   mesma cadeia por elemento. Bits iguais por construção.
 */
inline bool contadores_HC_atencao_sem_reinicio(const uint32_t* contadoresZerados) {
    if (!contadoresZerados)
        throw std::logic_error("HC baixo da atenção sem contadores zerados pelo produtor (K13a)");
    return false;
}

/**
 * Enfileira baixoDenso e cimaDenso reais de um mixer sobre a norma já pronta.
 * @param pesos pesos readonly do mixer
 * @param m tokens externos
 * @param normado BF16[M,10240]
 * @param baixo BF16[M,320]
 * @param injecao F32[M,4], dispensado no mixer final
 * @param entrada saída BF16[M,2560] da mistura
 * @param baseTemporarios arena temporária da classe
 * @param bytesTemporarios capacidade da arena
 * @param final se verdadeiro, downN320 sem injeção
 * @param fluxo stream ordenado
 * @param observacao vista HOST emprestada para a fronteira baixo/cima, vazia no default
 * @param diagnosticoHC reserva e identidade somente do HC_MoE3, nula nos demais mixers
 * @param bytesFontesHC capacidades reais de normado/baixo/entrada quando o bracket está ativo
 * @param diagnosticoAtencao vista516 própria da atenção, separada do bracketHC_MoE
 * @param residuoAtencao resíduo ainda vivo, admitido antes da cadeia516
 * @param inicializarContadoresHC seleção explícita do chamador; os dois executores passam
 *   contadores_HC_atencao_sem_reinicio, sempre falsa
 * @param contadoresZeradosPelaNorma contadores que a norma anterior do stream já zerou
 *   (enfileirar_norma_antes_misturador); nulo mantém o hipMemsetAsync do lançador
 * @param misturadorMoE verdadeiro só no HC_MoE: inverte a ordem das linhas de ladrilho do HC baixo desse mixer
 * @param baixoAtencaoInvertido verdadeiro só no HC_atencao: o HC baixo desse mixer percorre as linhas de ladrilho do
 *   último token ao primeiro, como o do HC_MoE
 * @return void
 * @throws std::runtime_error arena insuficiente
 * @throws std::invalid_argument contrato denso ou bracket inválido, ou contadores zerados diferentes dos do HC baixo
 * @llmdoc Scratch vem do planejador F3; contadores são zerados pela norma anterior (contadoresZeradosPelaNorma)
 *   ou, sem ela, pelo lançador.
 *   Os modos HC explícitos acrescentam duas varreduras GPU do mixer, sem mudar
 *   os argumentos numéricos das densas. Fora deles não lança essas observações
 *   nem exige capacidades novas; o modo norma observa sua outra fronteira fora daqui.
 *   A vista516 própria acrescenta somente uma observação conjunta antesHC_CIMA
 *   da atenção3; fontes são pré-admitidas antes dos eventos prévios noHOST.
 *   Publicação535 admite os64contadores realmente reservados pelo mesmo plano
 *   antes da zeragem/lançamento e os transmite ao resumo516 existente.
 *   A seleção inicializarContadoresHC é falsa por padrão neste helper e independe
 *   do diagnóstico: o callsite da atenção passa contadores_HC_atencao_sem_reinicio,
 *   que nunca a ativa. Ativa, o lançador inicializa os64contadores entre a zeragem e o GEMM;535 mantém
 *   snapshotantesstore0 quando ativo. Não cria bancos, barreiras ou cercas nem
 *   usa os snapshots como quietude geral.
 *   Candidata 1131 hc-moe: no HC_MoE, o HC baixo lê o normado em ordem crescente de token e o HC cima o relê
 *   no epílogo; o normado M2048 (42 MB) passa do MALL de 32 MB. Inverter o HC baixo faz o HC cima começar
 *   pelos tokens que o HC baixo tocou por último (hipótese de reuso no MALL, não medida).
 *   Com baixoAtencaoInvertido, o HC baixo do HC_atencao segue a mesma ordem invertida do HC_MoE; o HC cima
 *   continua crescente nos dois.
 */
inline void enfileirar_misturador(const PesosHC& pesos, uint32_t m, uint16_t* normado, uint16_t* baixo,
    float* injecao, uint16_t* entrada, uint64_t baseTemporarios, uint64_t bytesTemporarios,
    bool final, hipStream_t fluxo, ObservacaoSubetapasPrefill observacao = {},
    const moe_grande::VistaHCMOE* diagnosticoHC = nullptr, std::array<uint64_t,3> bytesFontesHC = {},
    const moe_grande::VistaHCMOE* diagnosticoAtencao = nullptr, const float* residuoAtencao = nullptr,
    bool inicializarContadoresHC = false, const uint32_t* contadoresZeradosPelaNorma = nullptr,
    bool misturadorMoE = false, bool baixoAtencaoInvertido = false) {
    if (diagnosticoHC) {
        if (!diagnosticoHC->controle || bytesTemporarios > SIZE_MAX ||
            bytesFontesHC[0] > SIZE_MAX || bytesFontesHC[1] > SIZE_MAX || bytesFontesHC[2] > SIZE_MAX)
            throw std::invalid_argument("bracket HC sem controle ou capacidade representável");
        moe_grande::conferir_vista_HC(*diagnosticoHC, &diagnosticoHC->controle->rotas, m);
        moe_grande::exigir_ponteiro(normado,16); moe_grande::exigir_ponteiro(baixo,16);
        moe_grande::exigir_ponteiro(entrada,16);
        if (final || bytesFontesHC[0] < uint64_t(m) * dimensoes_modelo::HC_LARGURA * 2 ||
            bytesFontesHC[1] < uint64_t(m) * dimensoes_modelo::HC_POSTO * 2 ||
            bytesFontesHC[2] < uint64_t(m) * dimensoes_modelo::OCULTO * 2)
            throw std::invalid_argument("bracket HC exige fontes inteiras do mixer não final");
        moe_grande::conferir_disjuncao_HC(*diagnosticoHC, normado, size_t(bytesFontesHC[0]));
        moe_grande::conferir_disjuncao_HC(*diagnosticoHC, baixo, size_t(bytesFontesHC[1]));
        moe_grande::conferir_disjuncao_HC(*diagnosticoHC, entrada, size_t(bytesFontesHC[2]));
        moe_grande::conferir_disjuncao_HC(*diagnosticoHC, reinterpret_cast<const void*>(baseTemporarios), size_t(bytesTemporarios));
    }
    const int n = final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO);
    const auto reserva = reservar_temporarios_HC_baixo(m, final, baseTemporarios, bytesTemporarios);
    const auto& plano = reserva.plano;
    if (contadoresZeradosPelaNorma && contadoresZeradosPelaNorma != reserva.contadores)
        throw std::invalid_argument("norma zerou contadores diferentes dos do HC baixo deste mixer");
    prefill_denso::ParametrosDensos baixoDenso{};
    baixoDenso.peso = pesos.baixo; baixoDenso.escala = pesos.escalaBaixo; baixoDenso.x = normado;
    baixoDenso.m = int(m); baixoDenso.n = n; baixoDenso.k = dimensoes_modelo::HC_LARGURA; baixoDenso.saidaF32 = injecao; baixoDenso.saidaBF16 = baixo;
    baixoDenso.parciais = reserva.parciais;
    baixoDenso.contadores = reserva.contadores;
    baixoDenso.inicializarContadoresHC = inicializarContadoresHC;
    baixoDenso.linhasInvertidas = misturadorMoE || baixoAtencaoInvertido;
    if (diagnosticoAtencao && diagnosticoAtencao->publicacaoHCAtencao) {
        if (final || !diagnosticoAtencao->controle || !moe_grande::no_escopo_HC_atencao(*diagnosticoAtencao) || m!=2048 ||
            bytesFontesHC[1]<uint64_t(m)*dimensoes_modelo::HC_POSTO*2 || plano.ladrilhos!=64 || plano.bytesContadores!=256 ||
            bytesTemporarios>SIZE_MAX)
            throw std::invalid_argument("publicadorHCbaixo535 sem capacidade física do banco admitido");
        moe_grande::conferir_vista_HC(*diagnosticoAtencao,&diagnosticoAtencao->controle->rotas,m);
        moe_grande::exigir_ponteiro(baixoDenso.contadores,4);
        const uintptr_t baseContadores=reinterpret_cast<uintptr_t>(baixoDenso.contadores);
        if (baseContadores<baseTemporarios || baseContadores-baseTemporarios>bytesTemporarios ||
            plano.bytesContadores>bytesTemporarios-(baseContadores-baseTemporarios) ||
            plano.bytesContadores>UINTPTR_MAX-baseContadores)
            throw std::invalid_argument("contadoresHCbaixo535 fora do intervalo real do cursor");
        moe_grande::conferir_disjuncao_HC(*diagnosticoAtencao,baixoDenso.contadores,size_t(plano.bytesContadores));
        moe_grande::conferir_disjuncao_HC(*diagnosticoAtencao,reinterpret_cast<const void*>(baseTemporarios),size_t(bytesTemporarios));
        baixoDenso.publicacaoHCAtencao=diagnosticoAtencao->publicacaoHCAtencao;
        baixoDenso.identidadePublicacao=diagnosticoAtencao->identidade;
        baixoDenso.bytesSaidaPublicacao=bytesFontesHC[1];
    }
    prefill_denso::lancar_densa(baixoDenso, prefill_denso::ModoSaidaDensa::HC_BAIXO,
                               plano.bytesParciais, plano.bytesContadores, fluxo, contadoresZeradosPelaNorma != nullptr);
    if (diagnosticoHC) {
        hipLaunchKernelGGL(moe_grande::resumir_antes_HC_CIMA,
            dim3((m + 127) / 128), dim3(128), 0, fluxo, *diagnosticoHC, normado, baixo);
        moe_grande::exigir_HIP(hipGetLastError());
    }
    if (diagnosticoAtencao) {
        hipLaunchKernelGGL(moe_grande::resumir_antes_HC_CIMA_atencao,dim3(16),dim3(128),0,fluxo,
            *diagnosticoAtencao,residuoAtencao,normado,baixo,injecao,pesos.norma,pesos.escalaBaixo,pesos.escalaCima,
            bytesFontesHC[1],baixoDenso.contadores,plano.bytesContadores);
        moe_grande::exigir_HIP(hipGetLastError());
    }
    observacao.marcar("HC_cima");
    prefill_denso::ParametrosDensos cimaDenso{};
    cimaDenso.peso = pesos.cima; cimaDenso.escala = pesos.escalaCima; cimaDenso.x = baixo;
    cimaDenso.m = int(m); cimaDenso.n = dimensoes_modelo::HC_LARGURA; cimaDenso.k = dimensoes_modelo::HC_POSTO;
    cimaDenso.saidaBF16 = entrada; cimaDenso.normado = normado;
    prefill_denso::lancar_densa(cimaDenso, prefill_denso::ModoSaidaDensa::HC_CIMA, 0, 0, fluxo);
    if (diagnosticoHC) {
        hipLaunchKernelGGL(moe_grande::resumir_depois_HC_CIMA,
            dim3((m + 127) / 128), dim3(128), 0, fluxo, *diagnosticoHC, entrada);
        moe_grande::exigir_HIP(hipGetLastError());
    }
}

/**
 * Exige um banco externo válido e disjunto da arena privada.
 * @param ponteiro endereço emprestado do binder
 * @param bytes extensão exigida pelo operador
 * @param alinhamento alinhamento mínimo
 * @param arena início da arena privada
 * @param bytesArena extensão privada
 * @return void
 * @throws std::runtime_error ponteiro, alinhamento, overflow ou alias inválido
 * @llmdoc Não prova a alocação física; o binder conserva a responsabilidade
 *   pela identidade nome/tipo/forma e propriedade do banco emprestado.
 */
inline void conferir_externo(const void* ponteiro, uint64_t bytes, uint64_t alinhamento,
                             uint64_t arena, uint64_t bytesArena) {
    const uint64_t inicio = reinterpret_cast<uintptr_t>(ponteiro);
    if (!inicio || inicio % alinhamento)
        throw std::runtime_error("banco externo prefill ausente ou desalinhado");
    const uint64_t fim = somar_bytes(inicio, bytes);
    const uint64_t fimArena = somar_bytes(arena, bytesArena);
    if (inicio < fimArena && arena < fim)
        throw std::runtime_error("banco externo prefill sobrepõe a arena privada");
}

/**
 * Confere todos os bancos fixos antes de qualquer lançamento da cadeia.
 * @param modelo pesos e estados do binder
 * @param configuracao capacidades e opções explícitas
 * @param arena endereço da arena privada
 * @param bytesArena tamanho da arena privada
 * @return void
 * @throws std::runtime_error banco ausente, alias com arena ou configuração inválida
 * @throws std::invalid_argument controle GDN inválido
 * @llmdoc Validação de metadados, não auditoria de pesos ou conteúdo de estados.
 *   Tabelas de páginas e correspondência com decode continuam no binder.
 *   Fontes499/produtores507 exigem disjunção da arena inteira antes do primeiro
 *   lançamento;507 também confere os ponteiros físicos da camada3 e suas tabelas.
 */
inline void conferir_modelo(const ModeloPrefill& modelo, const ConfiguracaoPrefill& configuracao,
                           uint64_t arena, uint64_t bytesArena) {
    if (configuracao.diagnosticoRota) {
        if (!configuracao.perfil) throw std::runtime_error("diagnóstico de roteamento exige a guarda do perfil prefill");
        conferir_externo(configuracao.diagnosticoRota, sizeof(moe_grande::ControleDiagnosticoMOE), 256, arena, bytesArena);
    }
    moe_grande::conferir_vista_HC(configuracao.diagnosticoHC, configuracao.diagnosticoRota,
        configuracao.diagnosticoHC.identidade.tokens);
    if (configuracao.diagnosticoHC.controle) {
        moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC,reinterpret_cast<const void*>(arena),size_t(bytesArena));
        if (configuracao.diagnosticoHC.controleProdutoresQSA) {
            conferir_externo(configuracao.diagnosticoHC.registrosProjecaoEntradaQSA,configuracao.diagnosticoHC.bytesProjecaoEntradaQSA,256,arena,bytesArena);
            conferir_externo(configuracao.diagnosticoHC.registrosEntradaParcialQSA,configuracao.diagnosticoHC.bytesEntradaParcialQSA,256,arena,bytesArena);
            conferir_externo(configuracao.diagnosticoHC.registrosSaidaParcialQSA,configuracao.diagnosticoHC.bytesSaidaParcialQSA,256,arena,bytesArena);
            const auto& fisicas=configuracao.diagnosticoHC.capacidadesFisicasQSA;
            const auto& QSA=modelo.camadas[3].prepararQSA;
            if (fisicas.cacheK!=QSA.cache_k || fisicas.cacheV!=QSA.cache_v || fisicas.tabela!=QSA.tabela)
                throw std::invalid_argument("capacidades físicas507 não correspondem aos vínculos numéricos de camada3");
            conferir_externo(fisicas.cacheK,fisicas.bytesCacheK,16,arena,bytesArena);
            conferir_externo(fisicas.cacheV,fisicas.bytesCacheV,16,arena,bytesArena);
            conferir_externo(fisicas.tabela,fisicas.bytesTabela,4,arena,bytesArena);
        }
        conferir_externo(configuracao.diagnosticoHC.controle, configuracao.diagnosticoHC.bytesControle, 256, arena, bytesArena);
        conferir_externo(configuracao.diagnosticoHC.registros, configuracao.diagnosticoHC.bytesRegistros, 256, arena, bytesArena);
        if (configuracao.diagnosticoHC.controleFontesCombinarQSA) {
            if (configuracao.diagnosticoHC.identidade.tokens != 2048 || configuracao.janela != 64 ||
                configuracao.partesAtencao != moe_grande::PARTES_FONTES_COMBINAR_QSA_MOE || configuracao.tilesPorParte != 16)
                throw std::invalid_argument("fontes da combinação QSA exigem M2048/janela64/partes9/tilesPorParte16");
            conferir_externo(configuracao.diagnosticoHC.registrosFontesCombinarQSA,
                configuracao.diagnosticoHC.bytesRegistrosFontesCombinarQSA,256,arena,bytesArena);
        }
        if (configuracao.diagnosticoHC.controlePublicacaoLocalQSA) {
            if (configuracao.janela != moe_grande::TOKENS_JANELA_PUBLICACAO_QSA_MOE)
                throw std::invalid_argument("publicação local QSA exige janela64 explícita");
            conferir_externo(configuracao.diagnosticoHC.registrosPublicacaoLocalQSA,
                configuracao.diagnosticoHC.bytesRegistrosPublicacaoLocalQSA,256,arena,bytesArena);
        }
        if (configuracao.diagnosticoHC.controleProjecaoQSA) {
            conferir_externo(configuracao.diagnosticoHC.registrosProjecaoQSA, configuracao.diagnosticoHC.bytesRegistrosProjecaoQSA, 256, arena, bytesArena);
            conferir_externo(configuracao.diagnosticoHC.escalaProjecaoQSA, configuracao.diagnosticoHC.bytesEscalaProjecaoQSA, 256, arena, bytesArena);
        }
        if (configuracao.diagnosticoHC.controleNorma) {
            conferir_externo(configuracao.diagnosticoHC.registrosNorma, configuracao.diagnosticoHC.bytesRegistrosNorma, 256, arena, bytesArena);
            conferir_externo(configuracao.diagnosticoHC.pesoNorma, configuracao.diagnosticoHC.bytesPesoNorma, 256, arena, bytesArena);
        }
    }
    const auto banco = [&](const void* ponteiro, uint64_t bytes, uint64_t alinhamento) {
        conferir_externo(ponteiro, bytes, alinhamento, arena, bytesArena);
        if (bytes > SIZE_MAX) throw std::runtime_error("banco do modelo excede capacidade representável");
        moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC, ponteiro, size_t(bytes));
    };
    const auto HC = [&](const PesosHC& pesos, bool final) {
        banco(pesos.norma, dimensoes_modelo::HC_LARGURA * 4, 4);
        banco(pesos.baixo, uint64_t(final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO)) *
            dimensoes_modelo::HC_LARGURA, 16);
        banco(pesos.escalaBaixo,
            uint64_t(final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO)) * 4, 4);
        banco(pesos.cima, uint64_t(dimensoes_modelo::HC_LARGURA) * dimensoes_modelo::HC_POSTO, 16);
        banco(pesos.escalaCima, dimensoes_modelo::HC_LARGURA * 4, 4);
    };
    banco(modelo.embedding, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO, 16);
    banco(modelo.escalaEmbedding, uint64_t(dimensoes_modelo::VOCABULARIO) * 4, 4);
    for (uint32_t i = 0; i < modelo.camadas.size(); ++i) {
        const auto& camada = modelo.camadas[i];
        if (camada.QSA != ((i + 1) % dimensoes_modelo::INTERVALO_ATENCAO == 0))
            throw std::runtime_error("tipo de camada difere do modelo395");
        HC(camada.HCAtencao, false); HC(camada.HCMoE, false);
        const uint64_t n = camada.QSA ? int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) :
            int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        if (camada.entrada.pesoMXFP4) {
            if (!camada.QSA && i == 0)
                throw std::runtime_error("entrada GDN MXFP4 densa só é admitida a partir de L01");
            banco(camada.entrada.pesoMXFP4, n * (dimensoes_modelo::OCULTO / 2), 16);
            banco(camada.entrada.escalaE8M0, n * (dimensoes_modelo::OCULTO / 32), 1);
            if (camada.entrada.pesoAB) {
                if (camada.QSA)
                    throw std::runtime_error("cauda b/a na entrada não se aplica a camadas QSA");
                const uint64_t nAB = 2u * uint64_t(dimensoes_modelo::GDN_CABECAS_V);
                banco(camada.entrada.pesoAB, nAB * dimensoes_modelo::OCULTO, 16);
                banco(camada.entrada.escalaAB, nAB * 4, 4);
            } else if (camada.entrada.escalaAB) {
                throw std::runtime_error("escalaAB na entrada sem pesoAB");
            }
        } else {
            if (camada.entrada.escalaE8M0 || camada.entrada.pesoAB || camada.entrada.escalaAB)
                throw std::runtime_error("escala E8M0 ou cauda b/a na entrada sem peso MXFP4");
            banco(camada.entrada.peso, n * dimensoes_modelo::OCULTO, 16);
            banco(camada.entrada.escala, n * 4, 4);
        }
        if (camada.saida.pesoMXFP4) {
            banco(camada.saida.pesoMXFP4, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::SAIDA_MISTURADOR / 2), 16);
            banco(camada.saida.escalaE8M0, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::SAIDA_MISTURADOR / 32), 1);
        } else {
            if (camada.saida.escalaE8M0)
                throw std::runtime_error("escala E8M0 na saída sem peso MXFP4");
            banco(camada.saida.peso, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::SAIDA_MISTURADOR, 16);
            banco(camada.saida.escala, dimensoes_modelo::OCULTO * 4, 4);
        }
        banco(camada.roteador, uint64_t(dimensoes_modelo::EXPERTS) * dimensoes_modelo::OCULTO * 2, 16);
        banco(camada.portaCompartilhada, dimensoes_modelo::OCULTO * 2, 16);
        for (const auto* peso : {camada.especialistas.porta, camada.especialistas.expansao, camada.especialistas.reducao})
            banco(peso, uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
                (dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 2), 16);
        if (camada.especialistas.escala_delta_e8m0) {
            constexpr uint64_t BYTES_BRUTOS_MOE =
                uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
                (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);
            constexpr uint32_t NUM_SB_MOE_ESPERADO =
                mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE));
            constexpr uint64_t MIN_BYTES_DELTA_MOE =
                mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(NUM_SB_MOE_ESPERADO, 0u);
            if (camada.especialistas.bytes_escala_porta_delta < MIN_BYTES_DELTA_MOE ||
                camada.especialistas.bytes_escala_expansao_delta < MIN_BYTES_DELTA_MOE ||
                camada.especialistas.bytes_escala_reducao_delta < MIN_BYTES_DELTA_MOE)
                throw std::runtime_error("bancos MoE Delta-E8M0 abaixo do tamanho mínimo para NUM_SB_MOE_GRANDE");
            banco(camada.especialistas.escala_porta, camada.especialistas.bytes_escala_porta_delta, 16);
            banco(camada.especialistas.escala_expansao, camada.especialistas.bytes_escala_expansao_delta, 16);
            banco(camada.especialistas.escala_reducao, camada.especialistas.bytes_escala_reducao_delta, 16);
        } else {
            for (const auto* escala : {camada.especialistas.escala_porta, camada.especialistas.escala_expansao,
                                       camada.especialistas.escala_reducao})
                banco(escala, uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
                    (dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 32), 1);
        }
        if (camada.QSA) {
            const auto& QSA = camada.prepararQSA;
            banco(QSA.w_qnorm, dimensoes_modelo::ATENCAO_DIM_CABECA * 4, 4);
            banco(QSA.w_knorm, dimensoes_modelo::ATENCAO_DIM_CABECA * 4, 4);
            banco(QSA.w_iqnorm, dimensoes_modelo::INDEXADOR_DIM_CABECA * 4, 4);
            banco(QSA.w_iknorm, dimensoes_modelo::INDEXADOR_DIM_CABECA * 4, 4);
            banco(QSA.frequencias, 32 * 4, 4);
            const uint64_t paginasTabela = (uint64_t(configuracao.capacidadeTokens) + 15) / 16;
            const uint64_t paginasKV = configuracao.paginasPoolQSA ? uint64_t(configuracao.paginasPoolQSA) : paginasTabela;
            const uint64_t bytesBancoKV = configuracao.kvCacheFp8
                ? f3_qsahc::kv_fp8_bytes_totais_banco(uint32_t(paginasKV))
                : (paginasKV * 16 * dimensoes_modelo::ATENCAO_DIM_KV * 2);
            banco(QSA.tabela, paginasTabela * 4, 4);
            banco(QSA.cache_k, bytesBancoKV, 16);
            banco(QSA.cache_v, bytesBancoKV, 16);
            if (configuracao.kvCacheFp8) {
                if (!QSA.escala_k || !QSA.escala_v)
                    throw std::invalid_argument("modelo prefill KV FP8 sem ponteiros de escala K/V");
            } else if (QSA.escala_k || QSA.escala_v) {
                throw std::invalid_argument("modelo prefill BF16 com ponteiros de escala FP8 inesperados");
            }
            banco(QSA.cache_raw, dimensoes_modelo::QSA_ANEL_RAW_BYTES, 16);
            banco(QSA.cache_comp, paginasKV * 4 * dimensoes_modelo::INDEXADOR_DIM_CABECA * 2, 16);
        } else {
            (void)prefill_recorrencias::controle_gdn_final(camada.controleGDN, camada.capacidadeRegistros);
            const auto& GDN = camada.GDN;
            banco(GDN.checkpoint,
                uint64_t(dimensoes_modelo::GDN_CABECAS_V) * 4 * dimensoes_modelo::GDN_DIM_CABECA * 32 * 4, 16);
            banco(GDN.anel_conv, uint64_t(dimensoes_modelo::GDN_CANAIS_CONV) * 8 * 4, 16);
            banco(GDN.registros_k, uint64_t(dimensoes_modelo::GDN_CABECAS_QK) * camada.capacidadeRegistros *
                dimensoes_modelo::GDN_DIM_CABECA * 4, 16);
            banco(GDN.registros_erro, uint64_t(dimensoes_modelo::GDN_CABECAS_V) * 4 * camada.capacidadeRegistros * 32 * 4, 16);
            banco(GDN.decaimentos, uint64_t(dimensoes_modelo::GDN_CABECAS_V) * 4 * camada.capacidadeRegistros * 4, 4);
            banco(GDN.pesos.conv, uint64_t(dimensoes_modelo::GDN_CANAIS_CONV) * 4 * 4, 16);
            banco(GDN.pesos.alog, dimensoes_modelo::GDN_CABECAS_V * 4, 4);
            banco(GDN.pesos.dtb, dimensoes_modelo::GDN_CABECAS_V * 4, 4);
            banco(GDN.pesos.normw, dimensoes_modelo::GDN_DIM_CABECA * 4, 4);
        }
    }
    banco(modelo.PLE.chave, uint64_t(dimensoes_modelo::HC_LARGURA) * dimensoes_modelo::PLE_DIM, 16);
    banco(modelo.PLE.escalaChave, dimensoes_modelo::HC_LARGURA * 4, 4);
    banco(modelo.PLE.valor, uint64_t(dimensoes_modelo::OCULTO) * dimensoes_modelo::PLE_DIM, 16);
    banco(modelo.PLE.escalaValor, dimensoes_modelo::OCULTO * 4, 4);
    banco(modelo.PLE.normaChave, dimensoes_modelo::HC_LARGURA * 2, 8);
    banco(modelo.PLE.normaConsulta, dimensoes_modelo::HC_LARGURA * 2, 8);
    banco(modelo.PLE.normaConvolucao, dimensoes_modelo::HC_LARGURA * 2, 8);
    banco(modelo.PLE.convolucao, dimensoes_modelo::HC_LARGURA * 4 * 2, 8);
    banco(modelo.historicoPLE, dimensoes_modelo::HC_LARGURA * 9 * 2, 2);
    HC(modelo.finalHC, true);
    banco(modelo.cabeca.peso, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO, 16);
    banco(modelo.cabeca.escala, uint64_t(dimensoes_modelo::VOCABULARIO) * 4, 4);
    if (configuracao.logitsDiagnostico)
        banco(configuracao.logitsDiagnostico, uint64_t(dimensoes_modelo::VOCABULARIO) * 4, 4);
}

/** Admite fontes516 pelas capacidades reais do plano antes de qualquerenqueue.
 * @param configuracao vista física já resolvida pelo binderHOST
 * @param plano mesmos bancos/vidas que serão usados na execução
 * @param arena baseGPU da arena admitida
 * @return void
 * @throws std::invalid_argument fonte curta, desalinhada, overflow ou sobreposição
 * @llmdoc Pode ser chamado na pré-admissãoHOST antes dos eventos prévios; não lê
 * device, cria recursosHIP ou inventa tamanho de banco a partir de mínimo lógico. */
inline void conferir_fontes_HC_atencao(const ConfiguracaoPrefill& configuracao,
    const PlanoMemoriaPrefill& plano, uint64_t arena) {
    const auto& vista=configuracao.diagnosticoHC;
    if (!vista.controleHCAtencao) return;
    moe_grande::conferir_vista_HC(vista,configuracao.diagnosticoRota,vista.identidade.tokens);
    const auto& pesos=vista.capacidadesPesosHCAtencao;
    const BancoPrefill bancos[]{BancoPrefill::RESIDUO_A,BancoPrefill::NORMADO,BancoPrefill::HC_BAIXO,
        BancoPrefill::HC_INJECAO,BancoPrefill::ENTRADA_DENSA};
    const void* fontes[]{reinterpret_cast<const void*>(endereco_banco(plano,arena,bancos[0])),
        reinterpret_cast<const void*>(endereco_banco(plano,arena,bancos[1])),
        reinterpret_cast<const void*>(endereco_banco(plano,arena,bancos[2])),
        reinterpret_cast<const void*>(endereco_banco(plano,arena,bancos[3])),
        reinterpret_cast<const void*>(endereco_banco(plano,arena,bancos[4])),pesos.norma,pesos.escalaBaixo,pesos.escalaCima};
    const uint64_t bytes[]{plano.bancos[uint32_t(bancos[0])].bytes,plano.bancos[uint32_t(bancos[1])].bytes,
        plano.bancos[uint32_t(bancos[2])].bytes,plano.bancos[uint32_t(bancos[3])].bytes,plano.bancos[uint32_t(bancos[4])].bytes,
        pesos.bytesNorma,pesos.bytesEscalaBaixo,pesos.bytesEscalaCima};
    const uint64_t m=vista.identidade.tokens;
    const uint64_t minimos[]{m*dimensoes_modelo::HC_LARGURA*4,m*dimensoes_modelo::HC_LARGURA*2,
        m*dimensoes_modelo::HC_POSTO*2,m*dimensoes_modelo::HC_RAMOS*4,m*dimensoes_modelo::OCULTO*2,
        dimensoes_modelo::HC_LARGURA*4,dimensoes_modelo::HC_LINHAS_BAIXO*4,dimensoes_modelo::HC_LARGURA*4};
    for (uint32_t indice=0;indice<8;++indice) {
        moe_grande::exigir_ponteiro(fontes[indice],indice<5 ? 16 : 4);
        if (bytes[indice]<minimos[indice] || bytes[indice]>SIZE_MAX)
            throw std::invalid_argument("fonteHCatenção516 sem capacidade física integral");
        moe_grande::conferir_disjuncao_HC(vista,fontes[indice],size_t(bytes[indice]));
    }
}

/** @llmdoc Parâmetros da saída GDN do bloco inteiro e fluxo, emprestados pelo executor à recorrência durante a
 *   chamada de executar_gdn_bloco. */
struct ContextoSaidaGDNSobreposta {
    const prefill_denso::ParametrosDensos* densa = nullptr;  ///< out_proj GDN M inteiro, N2560, K6144
    hipStream_t fluxo = nullptr;                              ///< fluxo da camada
};

/**
 * Enfileira, sem bit de barreira, a projeção de saída GDN das linhas já publicadas pela recorrência.
 * @param contexto ContextoSaidaGDNSobreposta do executor.
 * @param inicio primeira linha da faixa.
 * @param tokens linhas da faixa.
 * @return void
 * @throws std::invalid_argument faixa fora do contrato do lançador.
 * @throws std::runtime_error falha HIP no lançamento.
 * @llmdoc Chamado por executar_gdn_bloco logo depois de enfileirar a segunda metade da recorrência (com
 *   barreira). Lança no ladrilho 128x256 (ladrilhoN256 = true, 64 KiB LDS, 8 ondas/SIMD), rodando junto com a
 *   recorrência nos WGPs disponíveis e preenchendo 2 CTAs/WGP conforme ela drena; a metade seguinte da saída é
 *   enfileirada pelo executor com barreira, depois da exportação do estado.
 */
inline void lancar_primeira_metade_saida_GDN(void* contexto, uint32_t inicio, uint32_t tokens) {
    const auto& saida = *static_cast<const ContextoSaidaGDNSobreposta*>(contexto);
    prefill_denso::lancar_densa_saida_GDN_linhas(*saida.densa, int(inicio), int(tokens), true, saida.fluxo, true);
}

/**
 * Enfileira, sem bit de barreira, a segunda metade de M da entrada GDN blocada.
 * @param contexto ContextoSaidaGDNSobreposta do executor com os parâmetros da entrada do bloco inteiro.
 * @param inicio primeira linha da faixa.
 * @param tokens linhas da faixa.
 * @return void
 * @throws std::invalid_argument faixa fora do contrato do lançador.
 * @throws std::runtime_error falha HIP no lançamento.
 * @llmdoc Chamado por executar_gdn_bloco logo depois da primeira faixa
 *   compactada (com barreira); o GEMM roda nos WGPs que ela deixa livres. A segunda faixa, com barreira, espera os
 *   dois. Reaproveita o contexto da saída sobreposta (parâmetros densos e fluxo emprestados).
 */
inline void lancar_segunda_metade_entrada_GDN(void* contexto, uint32_t inicio, uint32_t tokens) {
    const auto& entrada = *static_cast<const ContextoSaidaGDNSobreposta*>(contexto);
    prefill_denso::lancar_densa_entrada_GDN_linhas(*entrada.densa, int(inicio), int(tokens), true, entrada.fluxo);
}

/**
 * Executa um bloco completo após a vinculação de pesos/estados pelo integrador.
 * @param pedido identidade e todos os tokens conhecidos
 * @param configuracao contexto físico, referência da atenção, grades e stream
 * @param modelo pesos e estados compartilhados com decode, já admitidos pelo binder
 * @param auxiliar antecipador F9 construído com as constantes reais da tabela
 * @param tabela tabela PLE do checkpoint
 * @param quente dono exclusivo do cache Engram
 * @param arena endereço da arena privada admitida
 * @param bytesArena bytes efetivamente reservados
 * @param ciclo vida da sessão, resíduo pendente e causas de falha
 * @return ResultadoPrefill resultado greedy, hidden HC e recibos de estado não comprometidos
 * @throws std::runtime_error entrada, capacidade, hash, publicação ou operação HIP inválida
 * @throws std::invalid_argument descritor de operador inválido
 * @llmdoc O dono valida aliases/readonly/páginas e identidade dos estados por
 *   nome/tipo/elementos antes desta chamada. Qualquer erro depois do início da
 *   GPU é terminal para esta sessão. Não há captura automática, alteração de
 *   potência ou draftprefill implícito; F6 deve consumir residuoHC antes de reusar
 *   a arena. Sem plug E3, os encontros CPU/device ocorrem na publicação Engram e no fim.
 *   O hash é consumido antes do primeiro lançamento; a leitura das linhas das faltas
 *   corre numa thread auxiliar enquanto a camada 0 é enfileirada (ou já começou no
 *   dono, configuracao.engramAntecipado, durante o draft-prefill do bloco anterior:
 *   o preparo é movido para cá e conferido contra o pedido), e a publicação
 *   (cerca do device, LRU, gravação) fica imediatamente antes da PLE da camada 1,
 *   único consumidor do nível quente e da tabela do passo. Antes de bloquear nessa
 *   publicação o fluxo é enviado sem espera (enviar_fluxo_sem_espera): sem isso o
 *   runtime HIP do Windows retém a cauda da camada 0 (MoE incluída) no lote de
 *   comandos até a cerca do efetivar e a GPU fica parada durante toda a leitura
 *   das linhas. O envio não muda kernels, argumentos, fluxo nem ordem. O evento de
 *   início fica antes da camada 0, então o intervalo GPU inclui a espera dessa publicação.
 *   Com configuracao.publicacaoEngramNoFluxo a publicação usa NivelQuente::efetivar_no_fluxo: sem a cerca do
 *   device, o LRU corre no HOST enquanto a camada 0 ainda roda e a gravação entra neste fluxo antes da PLE; o
 *   bloco anterior terminou no hipStreamSynchronize do concluir, então nenhum leitor do nível quente está em voo.
 *   Com cessão explícita, cada operação E3 também encontra o HOST pelo trabalhador.
 *   Conserva uma fronteira HOST não inline entre o binder e o corpo de48camadas;
 *   isso não muda os lançamentos, o stream, os estados ou a aritmética device.
 *   norma_HC_camada3 é intervenção diagnóstica separada: duas fronteiras da norma
 *   mais as duas HC, sem alterar os argumentos numéricos ou acrescentar cercas.
 *   projecao_QSA_HC_camada3 conserva essas quatro e observa entrada/escala da
 *   projeção QSA3 em mais um kernel, cinco totais, sem observação por janela.
 *   Independente desses modos, só o HC baixo da atenção3 com M2048 e posição0
 *   ou2048 recebe a inicialização GPU explícita dos contadores no mesmo fluxo.
 *   Os demais mixers, camadas e formas conservam o caminho anterior.
 *   Depois do MoE GPU da camada i (i + 1 ≠ CAMADA_PLE, plano por fases, sem diagnóstico de MoE/HC), a soma das
 *   parcelas, a combinação HC e a norma HCAtencao da camada i + 1 (ou a finalHC depois da última) saem de um kernel
 *   só (combinar_parcelas_normar_HC), que também zera os contadores do HC baixo seguinte; a norma do começo da
 *   camada seguinte (ou a final) não roda. Mesma aritmética, sem a saída F32 do MoE e sem reler o resíduo novo.
 *   A combinação da camada 0 (antes da PLE), a de MoE cedido à NPU e as com diagnóstico seguem separadas. As marcas
 *   de perfil ficam nos mesmos pontos HOST; o trabalho da norma fundida cai no recorte combinacao_MoE.
 *   Com configuracao.misturadorFinalUltimoLadrilho (opt-in) o mixer final só produz o ladrilho de linhas que
 *   contém a última linha (planejar_janela_misturador_final), com ponteiros deslocados para o início dele; a
 *   combinação fundida da última camada (ou a norma final) segue nas m linhas e zera os contadores desse plano.
 *   As linhas anteriores da ENTRADA_DENSA ficam com a saída do HC_MoE da camada 47, que ninguém lê depois.
 *   A entrada QSA GPU integral M2048/M1856/N13952/K2560 sem diagnóstico MoE/HC seleciona
 *   conjuntamente a transposição privada Q/K no produtor e na preparação. Cessão NPU,
 *   P1 e demais formas permanecem lineares; gates, V, IQ, raw e caches são canônicos.
 *   A GDN blocada M2048 sem observação, sem cessão da
 *   saída e no plano por fases divide recorrência e saída em metades de token: recorrência [0, H), recorrência
 *   [H, M), saída [0, H) sem barreira (junto com a segunda metade), exportação e saída [H, M) com barreira.
 */
__attribute__((noinline)) inline ResultadoPrefill executar_prefill_grande(const soma_cpu::PedidoAntecipacaoNgram& pedido,
    const ConfiguracaoPrefill& configuracao, const ModeloPrefill& modelo, soma_cpu::AntecipacaoNgram& auxiliar,
    const engram::TabelaPLE& tabela, engram::NivelQuente& quente, uint64_t arena, uint64_t bytesArena,
    CicloPrefill& ciclo) {
    bool antecipacaoAssumida = configuracao.antecipacaoSubmetida;
    try {
    if (ciclo.invalidada || ciclo.residuoPendente || ciclo.controlesPendentes)
        throw std::runtime_error("sessão prefill inválida ou resultado ainda não consumido/publicado");
    ciclo.erroOriginal = nullptr; ciclo.erroLimpeza = nullptr; ciclo.erroAntecipacao = nullptr;
    host_win::conferir_pedido_prefill(pedido, configuracao.capacidadeTokens);
    if (!configuracao.blocosMoE) throw std::runtime_error("prefill exige grade MoE explícita");
    const uint32_t m = pedido.quantidade;
    if (configuracao.diagnosticoHC.controle) {
        const auto& idHC = configuracao.diagnosticoHC.identidade;
        if (idHC.tokens != m || idHC.requisicao != pedido.requisicao || idHC.posicao != pedido.posicao ||
            idHC.contextoAnterior != pedido.contexto[0] || idHC.contextoUltimo != pedido.contexto[1])
            throw std::runtime_error("identidade HC difere do pedido real do executor");
    }
    const auto contrato = prefill_recorrencias::montar_contrato_bloco(m, uint32_t(pedido.posicao),
        configuracao.capacidadeTokens, configuracao.janela, configuracao.partesAtencao, configuracao.tilesPorParte);
    std::unique_ptr<PlanoMemoriaPorFases> planoFases;
    const auto plano = planejar_memoria_executor(contrato, configuracao.capacidadeTokens,
                                                configuracao.blocosCabeca, planoFases);
    if (planoFases) conferir_arena_por_fases(*planoFases, arena, bytesArena);
    else conferir_arena(plano, arena, bytesArena);
    conferir_modelo(modelo, configuracao, arena, bytesArena);
    if (bool(configuracao.inicioMedicao) != bool(configuracao.fimMedicao))
        throw std::runtime_error("medição prefill exige o par de eventos já reservado");
    conferir_externo(quente.linhas_gpu(), multiplicar_bytes(quente.capacidade(), dimensoes_modelo::ENGRAM_LARGURA), 16, arena, bytesArena);
    moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC, quente.linhas_gpu(),
        size_t(multiplicar_bytes(quente.capacidade(), dimensoes_modelo::ENGRAM_LARGURA)));
    const auto ponteiro = [&](BancoPrefill banco) { return endereco_banco(plano, arena, banco); };
    auto* tokens = reinterpret_cast<int64_t*>(ponteiro(BancoPrefill::TOKENS));
    auto* comprimentos = reinterpret_cast<int32_t*>(ponteiro(BancoPrefill::COMPRIMENTOS));
    auto* ids = reinterpret_cast<int64_t*>(ponteiro(BancoPrefill::ENGRAM_IDS));
    auto* slots = reinterpret_cast<int32_t*>(ponteiro(BancoPrefill::ENGRAM_SLOTS));
    auto* erro = configuracao.diagnosticoRota ? &configuracao.diagnosticoRota->erro :
        reinterpret_cast<uint32_t*>(ponteiro(BancoPrefill::ERRO_MOE));
    float* atual = reinterpret_cast<float*>(ponteiro(BancoPrefill::RESIDUO_A));
    float* outro = reinterpret_cast<float*>(ponteiro(BancoPrefill::RESIDUO_B));
    auto* normado = reinterpret_cast<uint16_t*>(ponteiro(BancoPrefill::NORMADO));
    auto* entrada = reinterpret_cast<uint16_t*>(ponteiro(BancoPrefill::ENTRADA_DENSA));
    auto* baixo = reinterpret_cast<uint16_t*>(ponteiro(BancoPrefill::HC_BAIXO));
    auto* injecao = reinterpret_cast<float*>(ponteiro(BancoPrefill::HC_INJECAO));
    auto* projecao = reinterpret_cast<float*>(ponteiro(BancoPrefill::PROJECAO));
    auto* atencao = reinterpret_cast<uint16_t*>(ponteiro(BancoPrefill::ATENCAO));
    auto* saida = reinterpret_cast<float*>(ponteiro(BancoPrefill::SAIDA_MOE));
    const auto bancoTemporario = [&](ClasseTemporariaPrefill classe) {
        const auto faixa = temporario_prefill(plano, planoFases.get(), classe);
        return std::make_pair(somar_bytes(arena, faixa.deslocamento), faixa.bytes);
    };
    const auto temporariosHC = bancoTemporario(ClasseTemporariaPrefill::HC);
    const auto temporariosMoE = bancoTemporario(ClasseTemporariaPrefill::MOE);
    const auto temporariosRecorrencias = bancoTemporario(ClasseTemporariaPrefill::RECORRENCIAS);
    const auto temporariosPLE = bancoTemporario(ClasseTemporariaPrefill::PLE);
    const auto temporariosCabeca = bancoTemporario(ClasseTemporariaPrefill::SAIDA);
    moe_grande::CapacidadesArenaProdutoresQSA capacidadesProdutores{};
    if (configuracao.diagnosticoHC.controleProdutoresQSA) {
        CursorTemporarios admissao(temporariosRecorrencias.first,temporariosRecorrencias.second);
        (void)admissao.reservar<uint16_t>(contrato.q);
        (void)admissao.reservar<float>(contrato.iq);
        (void)admissao.reservar<float>(contrato.escores);
        (void)admissao.reservar<int32_t>(contrato.ids);
        (void)admissao.reservar<int32_t>(contrato.contagens);
        (void)admissao.reservar<float>(contrato.parciais_o);
        (void)admissao.reservar<float>(contrato.parciais_ml);
        capacidadesProdutores={plano.bancos[uint32_t(BancoPrefill::ENTRADA_DENSA)].bytes,13952ull*sizeof(float),
            plano.bancos[uint32_t(BancoPrefill::PROJECAO)].bytes,multiplicar_bytes(contrato.q,sizeof(uint16_t)),
            multiplicar_bytes(contrato.ids,sizeof(int32_t)),multiplicar_bytes(contrato.contagens,sizeof(int32_t)),
            multiplicar_bytes(contrato.parciais_o,sizeof(float)),multiplicar_bytes(contrato.parciais_ml,sizeof(float))};
        moe_grande::conferir_capacidades_produtores_QSA(configuracao.diagnosticoHC,capacidadesProdutores);
    }
    if (bool(configuracao.diagnosticoHC.publicacaoHCAtencao)!=bool(configuracao.donoPublicacaoHCAtencao) ||
        (configuracao.donoPublicacaoHCAtencao &&
            (configuracao.donoPublicacaoHCAtencao->donoAtencao!=configuracao.donoHCAtencao ||
             configuracao.donoPublicacaoHCAtencao->chamada!=configuracao.diagnosticoHC.identidade.chamada ||
             configuracao.donoPublicacaoHCAtencao->fluxo!=configuracao.fluxo)))
        throw std::invalid_argument("publicaçãoHCbaixo535 sem destino da mesma chamada516");
    if (bool(configuracao.diagnosticoHC.controleHCAtencao)!=bool(configuracao.donoHCAtencao))
        throw std::invalid_argument("HCatenção516 exige ownerHOST externo e vista completa");
    if (configuracao.donoHCAtencao) {
        const auto& vista=configuracao.diagnosticoHC;
        const auto& proprietario=*configuracao.donoHCAtencao;
        const auto& pesos=modelo.camadas[3].HCAtencao;
        const auto& fisicas=vista.capacidadesPesosHCAtencao;
        if (!proprietario.pendenteFonte || proprietario.leitores || proprietario.chamada!=vista.identidade.chamada ||
            proprietario.fluxo!=configuracao.fluxo || fisicas.norma!=pesos.norma ||
            fisicas.escalaBaixo!=pesos.escalaBaixo || fisicas.escalaCima!=pesos.escalaCima)
            throw std::invalid_argument("HCatenção516 sem fontes físicas e owner da mesma chamada");
        conferir_fontes_HC_atencao(configuracao,plano,arena);
    }
    const auto fluxo = configuracao.fluxo;
    const auto cedido = [&](npu::OperadorPrefillE3 operador, uint32_t camada) {
        return configuracao.npu && configuracao.npu->usa_NPU(operador, camada);
    };
    if (configuracao.npu) {
        for (uint32_t c = 0; c < dimensoes_modelo::CAMADAS; ++c) {
            const auto& cam = modelo.camadas[c];
            const char* tipo = cam.QSA ? "QSA" : "GDN";
            if (cedido(npu::OperadorPrefillE3::DENSA_ENTRADA, c) && cam.entrada.pesoMXFP4)
                throw std::invalid_argument(std::string("cessão NPU E3 incompatível com entrada ") + tipo +
                                            " MXFP4 na camada " + std::to_string(c));
            if (cedido(npu::OperadorPrefillE3::DENSA_SAIDA, c) && cam.saida.pesoMXFP4)
                throw std::invalid_argument(std::string("cessão NPU E3 incompatível com saída ") + tipo +
                                            " MXFP4 na camada " + std::to_string(c));
            if (cedido(npu::OperadorPrefillE3::MOE, c) && cam.especialistas.escala_delta_e8m0)
                throw std::invalid_argument("cessão NPU E3 de MoE incompatível com escalas Delta-E8M0 na camada " +
                                            std::to_string(c));
        }
    }
    /**
     * Enfileira a mesma projeção F32, cedida ou integral, com a representação definida pelo consumidor.
     * @param operador operador já selecionado pelo programa externo.
     * @param camada índice da camada.
     * @param dados bancos e forma originais.
     * @param projecaoGDNBlocada decisão local conjunta da entrada GDN integral e do seu leitor.
     * @param projecaoQSABlocada decisão local conjunta da entrada QSA integral e da preparação Q/K.
     * @param aposSubmissao ação HOST opcional (zeragem adiada) executada uma única vez depois de submeter a projeção.
     * @return Nada.
     * @throws std::invalid_argument Violação do contrato original da projeção.
     * @throws std::runtime_error Falha propagada pelos lançadores originais ou pela ação HOST.
     * @llmdoc A cessão NPU conserva precedência. Somente a representação explicitamente selecionada
     *   usa o novo modo; as demais chamadas mantêm F32 linear e os caminhos anteriores. Na cessão, a ação vai ao
     *   plug, que a executa entre a submissão E3 e a espera; no caminho GPU, roda depois de lancar_densa.
     */
    const auto densa_F32 = [&](npu::OperadorPrefillE3 operador, uint32_t camada,
                               const prefill_denso::ParametrosDensos& dados, bool projecaoGDNBlocada = false,
                               bool projecaoQSABlocada = false, std::function<void()>* aposSubmissao = nullptr) {
        if (cedido(operador, camada)) {
            if (dados.pesoMXFP4 || !dados.peso)
                throw std::invalid_argument("NPU E3 exige projeção densa INT8 na camada " + std::to_string(camada));
            configuracao.npu->executar_densa(operador, camada, dados, fluxo, aposSubmissao);
            return;
        }
        prefill_denso::lancar_densa(dados, projecaoQSABlocada ?
            prefill_denso::ModoSaidaDensa::F32_QSA_BLOCADA : projecaoGDNBlocada ?
            prefill_denso::ModoSaidaDensa::F32_GDN_BLOCADA : prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
        if (aposSubmissao && *aposSubmissao) std::exchange(*aposSubmissao, nullptr)();
    };
    // Opt-in prefill_zeragem=apos_entrada_camada0: a zeragem adiada só é equivalente no fluxo nulo, onde fica em
    // ordem FIFO antes da GDN/QSA da camada 0, primeira leitora dos estados.
    if (configuracao.zeragemAdiada && *configuracao.zeragemAdiada && fluxo != nullptr)
        throw std::invalid_argument("zeragem de abertura adiada exige o fluxo nulo do prefill grande");
    if (configuracao.antecipacaoSubmetida && configuracao.engramAntecipado)
        throw std::invalid_argument("prefill com hash submetido e preparo Engram antecipado ao mesmo tempo");
    if (!configuracao.antecipacaoSubmetida && !configuracao.engramAntecipado) {
        host_win::antecipar_engram_prefill(auxiliar, pedido, configuracao.capacidadeTokens);
        antecipacaoAssumida = true;
    }
    ResultadoPrefill resultado{};
    moe_grande::ReciboConclusaoMOE reciboConclusao{};
    reciboConclusao.diagnosticoSolicitado = configuracao.diagnosticoRota != nullptr;
    reciboConclusao.HCSolicitado = configuracao.diagnosticoHC.controle != nullptr;
    reciboConclusao.normaSolicitada = configuracao.diagnosticoHC.controleNorma != nullptr;
    reciboConclusao.projecaoQSASolicitada = configuracao.diagnosticoHC.controleProjecaoQSA != nullptr;
    reciboConclusao.produtoresQSASolicitados = configuracao.diagnosticoHC.controleProdutoresQSA != nullptr;
    reciboConclusao.fontesCombinarQSASolicitadas = configuracao.diagnosticoHC.controleFontesCombinarQSA != nullptr;
    reciboConclusao.publicacaoLocalQSASolicitada = configuracao.diagnosticoHC.controlePublicacaoLocalQSA != nullptr;
    reciboConclusao.identidadeHC = configuracao.diagnosticoHC.identidade;
    /**
     * Retém os pais antes de destruir resultado, pedido ou planos em erro.
     * @param perfil dono não possuído, conservado no HOST externo
     * @return void somente após cerca normal ou antes de qualquer marca
     * @llmdoc O deleter não destrói o perfil; é fronteira lexical sem alocação.
     *   Fica depois de resultado/recibo e antes da primeira marca, protegendo
     *   os destinos HOST de argmax e latch. O catch interno publica a causa antes
     *   desta retenção, sem destruir esses destinos ou os donos externos.
     */
    const auto reterPerfilPendente = [](PerfilEtapasPrefill* perfil) {
        perfil->reter_se_pendente();
    };
    const std::unique_ptr<PerfilEtapasPrefill, decltype(reterPerfilPendente)>
        fronteiraPerfil(configuracao.perfil, reterPerfilPendente);
    /** Retém destino516 antes de destruir recibo, pedido ou donos pais.
     * @param dono ownerheap externo emprestado
     * @return void somente sem pendência/leitor
     * @throws Nenhuma no protocolo de retençãofatal.
     * @llmdoc Deleter não libera nem reconstrói o owner. */
    const auto reterAtencaoPendente=[](moe_grande::DonoHOSTHCAtencao* dono) { dono->reter_se_pendente(); };
    const std::unique_ptr<moe_grande::DonoHOSTHCAtencao,decltype(reterAtencaoPendente)>
        fronteiraAtencao(configuracao.donoHCAtencao,reterAtencaoPendente);
    try {
    // A leitura das linhas Engram (fase 1 do resolver) corre numa thread auxiliar enquanto a camada 0, que não lê
    // nível quente nem tabela do passo, é enfileirada e enviada à GPU; a publicação fica imediatamente antes da PLE
    // (camada 1). Com preparo antecipado pelo dono, a leitura já corre desde o draft-prefill do bloco anterior.
    auto preparoEngram = medir_HOST_prefill("Engram_hash_e_inicio_linhas", [&] {
        return configuracao.engramAntecipado ? std::move(*configuracao.engramAntecipado) :
            host_win::iniciar_linhas_engram_prefill(auxiliar, pedido, configuracao.capacidadeTokens, tabela, quente);
    });
    antecipacaoAssumida = false;
    host_win::vincular_destinos_engram_prefill(preparoEngram, pedido, ids, uint64_t(m) * 16 * 8,
                                               slots, uint64_t(m) * 16 * 4);
    ciclo.invalidada = true;
    if (configuracao.inicioMedicao) moe_grande::exigir_HIP(hipEventRecord(configuracao.inicioMedicao, fluxo));
    if (configuracao.perfil) configuracao.perfil->marcar("entrada_embedding", -1, false, true);
    // Opt-in prefill_tokens=fixados: a origem paginável obriga o runtime a esperar o fluxo esvaziar; a área fixada
    // torna a cópia assíncrona. A área só é reescrita aqui, e o bloco anterior terminou na cerca do seu executar.
    const int64_t* origemTokens = pedido.tokens.data();
    if (configuracao.tokensFixados) {
        if (m > configuracao.capacidadeTokensFixados)
            throw std::invalid_argument("bloco maior que a área fixada de tokens do prefill");
        std::copy_n(pedido.tokens.data(), m, configuracao.tokensFixados);
        origemTokens = configuracao.tokensFixados;
    }
    moe_grande::exigir_HIP(medir_HOST_prefill("tokens_H2D_submissao", [&] {
        return hipMemcpyAsync(tokens, origemTokens, uint64_t(m) * 8, hipMemcpyHostToDevice, fluxo);
    }, uint64_t(m) * 8, configuracao.tokensFixados ? "HIP_H2D_assincrono_fixado" : "HIP_H2D_assincrono"));
    moe_grande::Agrupamento controleFalha{}; controleFalha.erro = erro;
    controleFalha.diagnostico = configuracao.diagnosticoRota;
    controleFalha.fronteiraHC = configuracao.diagnosticoHC;
    moe_grande::iniciar(controleFalha, fluxo);
    // Recortes de fusão sempre ligados em todo bloco com M >= 16 (cobrindo caudas 8k como M = 106 ou M = 117).
    const bool blocoFusoes = m >= 16;
    // Entrada multimodal: só com o bloco inteiro dentro do prompt da requisição (fora dele, texto puro e posição = slot).
    const EntradaPrefill dadosEntrada = com_multimodal({tokens, modelo.embedding, modelo.escalaEmbedding, atual,
        comprimentos, m, int32_t(pedido.posicao)}, configuracao.multimodal, int32_t(pedido.posicao));
    const int* const ropePorSlot = dadosEntrada.origemPorSlot ? configuracao.multimodal->ropePorSlot : nullptr;
    // Bloco das fusões sem perfil nem diagnóstico MoE/HC: a expansão do embedding grava também a norma HC da
    // atenção da camada 0 (entrada_norma_fundida.h), enfileirada logo abaixo, antes de qualquer outro lançamento.
    const bool entradaNormada = planoFases && blocoFusoes && !configuracao.perfil &&
        !diagnostico_MoE_HC_ligado(configuracao);
    // K13b: a expansão normada grava o resíduo só no ramo 0 quando a norma combinada da camada 0 é a aos pares
    // (mesmos termos de reusarProjecaoAosPares na camada 0, implicados por entradaNormada, mais a saída não cedida).
    const bool entradaRamoUnico = entradaNormada && !cedido(npu::OperadorPrefillE3::DENSA_SAIDA, 0);
    if (!entradaNormada)
        enfileirar_entrada(dadosEntrada, uint64_t(m) * 8,
            uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO,
            uint64_t(dimensoes_modelo::VOCABULARIO) * 4,
            uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, uint64_t(m) * 4, fluxo);
    const CapacidadesHC capacidades{uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4,
        uint64_t(m) * dimensoes_modelo::OCULTO * 4, uint64_t(m) * dimensoes_modelo::HC_RAMOS * 4,
        uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, dimensoes_modelo::HC_LARGURA * 4,
        uint64_t(m) * dimensoes_modelo::HC_LARGURA * 2};
    // A camada que começa pela PLE: a combinação logo antes dela não se funde com a norma seguinte.
    constexpr uint32_t CAMADA_PLE = 1;
    // A combinação fundida só existe no plano por fases (TEMP_MOE, NORMADO e TEMP_HC vivos em COMBINAR_MOE) e sem
    // diagnóstico de MoE/HC.
    const bool combinacaoFundidaPermitida = planoFases && !diagnostico_MoE_HC_ligado(configuracao);
    static_assert(CAMADA_PLE != 0, "a combinação dentro da PLE é a da camada anterior à PLE");
    // A combinação HC da camada CAMADA_PLE − 1 vai para dentro da PLE: o plano por fases mantém x' (RESIDUO_B), y
    // (SAIDA_MOE) e os logits (HC_INJECAO) vivos em PLE e põe o scratch PLE depois de RESIDUO_B.
    const bool combinacaoNaPLE = planoFases && blocoFusoes && !configuracao.perfil &&
        !diagnostico_MoE_HC_ligado(configuracao);
    // Contadores do HC baixo já zerados pela combinação fundida da camada anterior: a norma desta camada (ou a
    // final) já foi gravada por ela e não roda. Nulo quando a norma roda.
    const uint32_t* contadoresDaCombinacaoFundida = nullptr;
    static_assert(CAMADA_PLE != 0, "a norma da camada 0 só se funde à entrada quando a PLE não a precede");
    // Na entrada normada, a norma da camada 0 já foi gravada pela expansão, que zerou os mesmos contadores que essa
    // norma zeraria (mesmo m, mixer não final, mesma arena TEMP_HC); o laço os recebe como os da combinação fundida.
    if (entradaNormada) {
        const auto reserva = reservar_contadores_HC_baixo(m, false, temporariosHC);
        enfileirar_entrada_normada(dadosEntrada, uint64_t(m) * 8,
            uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO,
            uint64_t(dimensoes_modelo::VOCABULARIO) * 4,
            uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, uint64_t(m) * 4,
            f3_qsahc::ParamHCNorma{atual, nullptr, nullptr, nullptr, modelo.camadas[0].HCAtencao.norma, normado, nullptr},
            capacidades, reserva.contadores, uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo,
            entradaRamoUnico);
        contadoresDaCombinacaoFundida = reserva.contadores;
    }
    // Primeira linha da segunda metade da saída GDN sobreposta na camada corrente; 0 = rota inteira.
    uint32_t metadeSaidaGDN = 0;
    prefill_denso::ParametrosDensos saidaSobreposta{};
    ContextoSaidaGDNSobreposta contextoSaidaGDN{};
    // Entrada GDN do bloco inteiro cuja segunda metade de M executar_gdn_bloco enfileira junto com a faixa 0.
    prefill_denso::ParametrosDensos entradaDividida{};
    ContextoSaidaGDNSobreposta contextoEntradaGDN{};
    // Mixer final sempre no último ladrilho (a única linha lida pela cabeça).
    const JanelaMisturadorFinal janelaFinal = planejar_janela_misturador_final(m, true);
    const uint32_t df2TailLen = configuracao.tapsDFlash2Prefill
                                    ? std::min<uint32_t>(m, uint32_t(dflash2::JANELA_SWA_DF2))
                                    : 0u;
    const uint32_t df2RowIni = m - df2TailLen;
    for (uint32_t indice = 0; indice < modelo.camadas.size(); ++indice) {
        const auto& camada = modelo.camadas[indice];
        const auto observacao = configuracao.perfil ? configuracao.perfil->observar_subetapas(int32_t(indice)) : ObservacaoSubetapasPrefill{};
        if (indice == CAMADA_PLE) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
            resultado.engram = medir_HOST_prefill("publicacao_Engram_antes_PLE", [&] {
                return host_win::publicar_engram_prefill(preparoEngram, pedido, quente, ciclo.invalidada,
                    true, fluxo);
            });
            if (configuracao.perfil) configuracao.perfil->marcar("PLE", int32_t(indice));
            CursorTemporarios cursor(temporariosPLE.first, temporariosPLE.second);
            TemporariosPLE trabalho{cursor.reservar<uint16_t>(uint64_t(m) * dimensoes_modelo::OCULTO),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::HC_LARGURA),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::HC_LARGURA),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::OCULTO),
                cursor.reservar<float>(uint64_t(m) * dimensoes_modelo::HC_LARGURA)};
            // Na combinação dentro da PLE, outro é o RESIDUO_B com o x' da camada anterior e atual recebe o resíduo
            // combinado, que a PLE fecha no lugar.
            const CombinacaoAntesPLE combinacao{outro, saida, injecao, atual};
            enfileirar_PLE({m, slots, quente.linhas_gpu(), tabela.escala(), atual,
                           planoFases ? atual : outro, modelo.historicoPLE},
                           modelo.PLE, trabalho, temporariosPLE.second, fluxo,
                           combinacaoNaPLE ? &combinacao : nullptr);
            if (!planoFases) std::swap(atual, outro);
        }
        f3_qsahc::ParamHCNorma norma{atual, nullptr, nullptr, nullptr, camada.HCAtencao.norma, normado, nullptr};
        if (configuracao.perfil) configuracao.perfil->marcar("norma_atencao", int32_t(indice));
        const uint32_t* contadoresAtencao = contadoresDaCombinacaoFundida ? contadoresDaCombinacaoFundida :
            enfileirar_norma_antes_misturador<false>(norma, m, capacidades, false, temporariosHC, fluxo);
        contadoresDaCombinacaoFundida = nullptr;
        if (configuracao.perfil) configuracao.perfil->marcar("HC_atencao", int32_t(indice));
        const auto* observacaoAtencao=configuracao.diagnosticoHC.controleHCAtencao && indice==3 &&
            (pedido.posicao==0 || (configuracao.diagnosticoHC.publicacaoHCAtencao && pedido.posicao==2048)) ?
            &configuracao.diagnosticoHC : nullptr;
        enfileirar_misturador(camada.HCAtencao, m, normado, baixo, injecao, entrada, temporariosHC.first,
            temporariosHC.second, false, fluxo, observacao, nullptr,
            {plano.bancos[uint32_t(BancoPrefill::NORMADO)].bytes,
             plano.bancos[uint32_t(BancoPrefill::HC_BAIXO)].bytes,
             plano.bancos[uint32_t(BancoPrefill::ENTRADA_DENSA)].bytes}, observacaoAtencao,
            observacaoAtencao ? atual : nullptr,
            contadores_HC_atencao_sem_reinicio(contadoresAtencao), contadoresAtencao,
            false, true);
        if constexpr (!dflash2::TAP_MODO_HC_MEAN_DF2) {
            if (df2TailLen > 0u) {
                const int tapIdx = dflash2::indice_tap_camada(int(indice));
                if (tapIdx >= 0) {
                    hipLaunchKernelGGL(dflash2::dflash2_capturar_tap_mix_bf16, dim3(df2TailLen), dim3(256), 0, fluxo,
                                       entrada + size_t(df2RowIni) * size_t(dimensoes_modelo::OCULTO),
                                       configuracao.tapsDFlash2Prefill, tapIdx, int(df2TailLen));
                    moe_grande::exigir_HIP(hipGetLastError());
                }
            }
        }
        prefill_denso::ParametrosDensos densa{};
        densa.peso = camada.entrada.peso; densa.escala = camada.entrada.escala;
        densa.pesoMXFP4 = camada.entrada.pesoMXFP4; densa.escalaE8M0 = camada.entrada.escalaE8M0;
        if (camada.entrada.pesoAB) {
            densa.pesoAB = camada.entrada.pesoAB;
            densa.escalaAB = camada.entrada.escalaAB;
            densa.inicioAB = int(dimensoes_modelo::GDN_LINHA_PORTAS);
            densa.linhasAB = 2 * int(dimensoes_modelo::GDN_CABECAS_V);
        }
        densa.x = entrada;
        densa.m = int(m);
        densa.n = camada.QSA ? int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) : int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        densa.k = dimensoes_modelo::OCULTO; densa.saidaF32 = projecao;
        const bool projecaoGDNBlocada = !camada.QSA &&
            densa.m >= 256 &&
            densa.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
            densa.k == int(dimensoes_modelo::OCULTO) &&
            !cedido(npu::OperadorPrefillE3::DENSA_ENTRADA, indice);
        const bool projecaoQSABlocada = camada.QSA && !camada.entrada.pesoMXFP4 &&
            densa.m >= 256 &&
            densa.n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) &&
            densa.k == int(dimensoes_modelo::OCULTO) && !diagnostico_MoE_HC_ligado(configuracao) &&
            !cedido(npu::OperadorPrefillE3::DENSA_ENTRADA, indice);
        if (!projecaoGDNBlocada && !projecaoQSABlocada && densa.m >= 256 &&
            !cedido(npu::OperadorPrefillE3::DENSA_ENTRADA, indice)) {
            static bool avisoFormaEntradaEmitido = false;
            if (!avisoFormaEntradaEmitido) {
                avisoFormaEntradaEmitido = true;
                std::fprintf(stderr, "prefill_grande aviso R5: projecao entrada nao blocada m=%d n=%d k=%d\n",
                             densa.m, densa.n, densa.k);
            }
        }
        if (configuracao.perfil) configuracao.perfil->marcar("densa_entrada", int32_t(indice), cedido(npu::OperadorPrefillE3::DENSA_ENTRADA, indice), cedido(npu::OperadorPrefillE3::DENSA_ENTRADA, indice));
        const bool observarProdutores = configuracao.diagnosticoHC.controleProdutoresQSA && indice==3 && pedido.posicao==0;
        if (observarProdutores) {
            hipLaunchKernelGGL(moe_grande::resumir_P0_produtores_QSA,dim3((m+127)/128),dim3(128),0,fluxo,
                configuracao.diagnosticoHC,entrada,camada.entrada.escala);
            moe_grande::exigir_HIP(hipGetLastError());
        }
        // Mesmos termos do recorte dos extremos fundidos de executar_gdn_bloco (saída sobreposta ligada, projeção GDN
        // blocada com m >= 256, sem perfil nem diagnóstico e bloco das fusões sem registros vivos): só a primeira
        // metade de M da entrada sai agora; a segunda vai com a faixa 0 compactada. executar_gdn_bloco recusa a
        // divisão fora desse recorte.
        // Candidata K2b: também nos blocos diferentes de 2048 linhas (projecaoGDNBlocada já exige m >= 256), com a
        // primeira metade no corte da recorrência, e não em m/2, onde a recorrência aceita a forma
        // (forma_recorte_fundido_gdn: qualquer bloco com propriedades_modelo::GDN_F3, só M2048 sem ela).
        const bool dividirEntradaGDN = projecaoGDNBlocada && planoFases && observacao.notificar == nullptr &&
            !cedido(npu::OperadorPrefillE3::DENSA_SAIDA, indice) &&
            !(configuracao.diagnosticoHC.controleProjecaoQSA && indice == moe_grande::CAMADA_HC_MOE) &&
            !configuracao.perfil && !diagnostico_MoE_HC_ligado(configuracao) && blocoFusoes &&
            prefill_recorrencias::forma_recorte_fundido_gdn(uint32_t(m)) && camada.controleGDN.registros == 0;
        const int metadeEntradaGDN = int(prefill_recorrencias::metade_sobreposicao_saida_gdn(m));
        if (dividirEntradaGDN) {
            entradaDividida = densa;
            prefill_denso::lancar_densa_entrada_GDN_linhas(entradaDividida, 0, metadeEntradaGDN, false, fluxo);
            if (indice == 0 && configuracao.zeragemAdiada && *configuracao.zeragemAdiada)
                std::exchange(*configuracao.zeragemAdiada, nullptr)();
        } else
        densa_F32(npu::OperadorPrefillE3::DENSA_ENTRADA, indice, densa, projecaoGDNBlocada, projecaoQSABlocada,
                  indice == 0 ? configuracao.zeragemAdiada : nullptr);
        if (indice == 0 && configuracao.zeragemAdiada && *configuracao.zeragemAdiada)
            throw std::logic_error("zeragem de abertura adiada não foi executada na camada 0");
        if (observarProdutores) {
            hipLaunchKernelGGL(moe_grande::resumir_P1_produtores_QSA,dim3((m+127)/128),dim3(128),0,fluxo,
                configuracao.diagnosticoHC,projecao);
            moe_grande::exigir_HIP(hipGetLastError());
        }
        if (configuracao.perfil) configuracao.perfil->marcar(camada.QSA ? "QSA" : "GDN", int32_t(indice));
        CursorTemporarios cursor(temporariosRecorrencias.first, temporariosRecorrencias.second);
        if (camada.QSA) {
            auto preparar = camada.prepararQSA;
            preparar.entrada = projecao; preparar.comprimentos = comprimentos;
            preparar.q = cursor.reservar<uint16_t>(contrato.q);
            preparar.iq = cursor.reservar<float>(contrato.iq);
            preparar.passo_tabela = 0; preparar.deslocamento_rope = 0; preparar.carimbos = nullptr;
            preparar.rope_por_slot = ropePorSlot;
            f3_qsahc::ParamIndexador indexar{preparar.iq, preparar.cache_comp, comprimentos, preparar.tabela, 0,
                cursor.reservar<float>(contrato.escores), int(contrato.grupos), cursor.reservar<int>(contrato.ids),
                cursor.reservar<int>(contrato.contagens), nullptr};
            f3_qsahc::ParamAtencao atender{preparar.q, preparar.cache_k, preparar.cache_v, preparar.tabela, 0,
                indexar.ids, indexar.contagem, int(contrato.tiles_por_parte), int(contrato.partes),
                cursor.reservar<float>(contrato.parciais_o), cursor.reservar<float>(contrato.parciais_ml),
                projecao, atencao, nullptr, preparar.escala_k, preparar.escala_v};
            const bool observarLocalQSA = configuracao.diagnosticoHC.controlePublicacaoLocalQSA && indice == moe_grande::CAMADA_HC_MOE;
            const auto bytesSaidaQSA = plano.bancos[uint32_t(BancoPrefill::ATENCAO)].bytes;
            if (observarLocalQSA && (bytesSaidaQSA > SIZE_MAX || bytesSaidaQSA < multiplicar_bytes(contrato.saida,sizeof(uint16_t))))
                throw std::invalid_argument("publicação local QSA exige capacidade real da saída BF16");
            (void)prefill_recorrencias::executar_qsa_bloco(contrato, preparar, indexar, atender, fluxo, observacao,
                observarLocalQSA ? configuracao.diagnosticoHC : moe_grande::VistaHCMOE{},
                observarLocalQSA ? size_t(bytesSaidaQSA) : 0,
                observarLocalQSA && configuracao.diagnosticoHC.controleProdutoresQSA ? capacidadesProdutores : moe_grande::CapacidadesArenaProdutoresQSA{},
                projecaoQSABlocada);
        } else {
            auto GDN = camada.GDN;
            GDN.projecao = projecao; GDN.saida = atencao;
            GDN.projecaoBlocada = projecaoGDNBlocada;
            GDN.estado_plano = cursor.reservar<float>(contrato.estado_gdn);
            GDN.historico_a = cursor.reservar<float>(contrato.historico_gdn);
            GDN.historico_b = cursor.reservar<float>(contrato.historico_gdn);
            // SAIDA_MOE só é disjunta de PROJECAO e TEMP_RECORRENCIAS no plano por fases.
            metadeSaidaGDN = planoFases && observacao.notificar == nullptr &&
                !cedido(npu::OperadorPrefillE3::DENSA_SAIDA, indice) &&
                !(configuracao.diagnosticoHC.controleProjecaoQSA && indice == moe_grande::CAMADA_HC_MOE) ?
                prefill_recorrencias::metade_sobreposicao_saida_gdn(m) : 0u;
            saidaSobreposta = densa;
            saidaSobreposta.peso = camada.saida.peso; saidaSobreposta.escala = camada.saida.escala;
            saidaSobreposta.pesoMXFP4 = camada.saida.pesoMXFP4; saidaSobreposta.escalaE8M0 = camada.saida.escalaE8M0;
            saidaSobreposta.pesoAB = nullptr; saidaSobreposta.escalaAB = nullptr;
            saidaSobreposta.inicioAB = 0; saidaSobreposta.linhasAB = 0;
            saidaSobreposta.x = atencao; saidaSobreposta.n = dimensoes_modelo::OCULTO;
            saidaSobreposta.k = dimensoes_modelo::GDN_DIM_V;
            saidaSobreposta.saidaF32 = saida;
            prefill_recorrencias::SobreposicaoSaidaGDN sobreposicao{};
            if (metadeSaidaGDN) {
                sobreposicao.lancar = &lancar_primeira_metade_saida_GDN;
                sobreposicao.contexto = &contextoSaidaGDN;
                contextoSaidaGDN = {&saidaSobreposta, fluxo};
            }
            if (dividirEntradaGDN) {
                if (!metadeSaidaGDN)
                    throw std::logic_error("entrada GDN dividida sem a saída sobreposta da mesma camada");
                sobreposicao.lancarEntrada = &lancar_segunda_metade_entrada_GDN;
                sobreposicao.contextoEntrada = &contextoEntradaGDN;
                contextoEntradaGDN = {&entradaDividida, fluxo};
            }
            const bool extremosFundidos = !configuracao.perfil && !diagnostico_MoE_HC_ligado(configuracao);
            (void)prefill_recorrencias::executar_gdn_bloco(contrato, GDN, camada.controleGDN,
                camada.capacidadeRegistros, fluxo, observacao, sobreposicao, extremosFundidos,
                true);
            resultado.controles[indice] = prefill_recorrencias::controle_gdn_final(camada.controleGDN, camada.capacidadeRegistros);
        }
        densa.peso = camada.saida.peso; densa.escala = camada.saida.escala;
        densa.pesoMXFP4 = camada.saida.pesoMXFP4; densa.escalaE8M0 = camada.saida.escalaE8M0;
        densa.pesoAB = nullptr; densa.escalaAB = nullptr; densa.inicioAB = 0; densa.linhasAB = 0;
        densa.x = atencao;
        densa.n = dimensoes_modelo::OCULTO; densa.k = dimensoes_modelo::SAIDA_MISTURADOR; densa.saidaF32 = saida;
        if (configuracao.perfil) configuracao.perfil->marcar("densa_saida", int32_t(indice), cedido(npu::OperadorPrefillE3::DENSA_SAIDA, indice), cedido(npu::OperadorPrefillE3::DENSA_SAIDA, indice));
        if (configuracao.diagnosticoHC.controleProjecaoQSA && indice == moe_grande::CAMADA_HC_MOE) {
            static_assert(moe_grande::CABECAS_PROJECAO_QSA_MOE == f3_qsahc::CAB_Q &&
                moe_grande::ELEMENTOS_CABECA_PROJECAO_QSA_MOE == f3_qsahc::DIM &&
                moe_grande::CABECAS_PROJECAO_QSA_MOE * moe_grande::ELEMENTOS_CABECA_PROJECAO_QSA_MOE == f3_qsahc::DIM_ATENCAO,
                "fronteira da projeção deve acompanhar as cabeças e dimensões reais da QSA");
            const auto bytesEntradaProjecao = plano.bancos[uint32_t(BancoPrefill::ATENCAO)].bytes;
            const auto bytesExigidos = multiplicar_bytes(m, uint64_t(f3_qsahc::DIM_ATENCAO) * sizeof(uint16_t));
            if (!camada.QSA || densa.x != atencao || densa.m != int(m) || densa.n != int(moe_grande::OCULTO) ||
                densa.k != f3_qsahc::DIM_ATENCAO || bytesEntradaProjecao < bytesExigidos || bytesEntradaProjecao > SIZE_MAX)
                throw std::invalid_argument("fronteira da projeção QSA sem forma ou capacidade real");
            moe_grande::exigir_ponteiro(densa.x,16); moe_grande::exigir_ponteiro(densa.escala,4);
            moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC,densa.x,size_t(bytesEntradaProjecao));
            moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC,densa.escala,size_t(moe_grande::OCULTO) * sizeof(float));
            hipLaunchKernelGGL(moe_grande::resumir_antes_projecao_QSA_HC,
                dim3((m + 127) / 128), dim3(128), 0, fluxo, configuracao.diagnosticoHC, densa.x, densa.escala);
            moe_grande::exigir_HIP(hipGetLastError());
        }
        // o_proj QSA não cedido: ladrilho 128x256 para todo m elegível (A3.1).
        const bool saidaQSAN256 = camada.QSA &&
            prefill_denso::bloco_m_elegivel_mod256(densa.m) &&
            densa.n == int(dimensoes_modelo::OCULTO) &&
            densa.k == int(dimensoes_modelo::SAIDA_MISTURADOR) &&
            (densa.n % 256 == 0) &&
            !cedido(npu::OperadorPrefillE3::DENSA_SAIDA, indice);
        if (saidaQSAN256)
            prefill_denso::lancar_densa_saida_QSA_N256(densa, fluxo);
        else if (metadeSaidaGDN) {
            const uint32_t restoM = m - metadeSaidaGDN;
            if (restoM % 128u == 0u) {
                prefill_denso::lancar_densa_saida_GDN_linhas(densa, int(metadeSaidaGDN), int(restoM),
                                                             false, fluxo, true);
            } else {
                prefill_denso::ParametrosDensos segunda = densa;
                segunda.x += size_t(metadeSaidaGDN) * size_t(densa.k);
                segunda.saidaF32 += size_t(metadeSaidaGDN) * size_t(densa.n);
                segunda.m = int(restoM);
                densa_F32(npu::OperadorPrefillE3::DENSA_SAIDA, indice, segunda);
            }
        } else
            densa_F32(npu::OperadorPrefillE3::DENSA_SAIDA, indice, densa);
        metadeSaidaGDN = 0;
        norma = {atual, saida, injecao, outro, camada.HCMoE.norma, normado, nullptr};
        if (configuracao.perfil) configuracao.perfil->marcar("norma_combinacao_atencao", int32_t(indice));
        const bool observarNorma = configuracao.diagnosticoHC.controleNorma && indice == moe_grande::CAMADA_HC_MOE;
        if (observarNorma) {
            conferir_norma<true>(norma, m, capacidades);
            moe_grande::exigir_ponteiro(norma.x,16); moe_grande::exigir_ponteiro(norma.y_bloco,16);
            moe_grande::exigir_ponteiro(norma.inject,16); moe_grande::exigir_ponteiro(norma.w_norma,4);
            moe_grande::exigir_ponteiro(norma.x_saida,16); moe_grande::exigir_ponteiro(norma.normado,16);
            hipLaunchKernelGGL(moe_grande::resumir_antes_norma_HC,
                dim3((m + 127) / 128), dim3(128), 0, fluxo, configuracao.diagnosticoHC,
                norma.x, norma.y_bloco, norma.inject, norma.w_norma);
            moe_grande::exigir_HIP(hipGetLastError());
        }
        const bool reusarProjecaoAosPares = blocoFusoes && !configuracao.perfil &&
            !diagnostico_MoE_HC_ligado(configuracao) && observacao.notificar == nullptr &&
            !cedido(npu::OperadorPrefillE3::DENSA_SAIDA, indice);
        // Resíduo da atenção adiado: só onde a combinação desta camada será a fundida (mesmos termos de
        // fundirCombinacao). x' não é gravado; os fatores da injeção da atenção vão para o começo de RESIDUO_B
        // (outro), que nesta rota fica sem uso até a combinação, e a saída da atenção fica em SAIDA_MOE, que o MoE
        // sem combinação não grava.
        const bool adiarResiduoAtencao = reusarProjecaoAosPares && combinacaoFundidaPermitida &&
            !cedido(npu::OperadorPrefillE3::MOE, indice) && indice + 1 != CAMADA_PLE;
        float* const fatoresAtencao = outro;
        const uint32_t* contadoresMoE = adiarResiduoAtencao ?
            enfileirar_norma_adiando_residuo_antes_misturador({atual, saida, injecao, nullptr, camada.HCMoE.norma,
                normado, nullptr}, fatoresAtencao, m, capacidades, temporariosHC, fluxo) :
            enfileirar_norma_antes_misturador<true>(norma, m, capacidades, false, temporariosHC, fluxo, std::nullopt,
                // A norma combinada da camada 0 é a única leitora do resíduo da entrada em ramo único (K13b).
                reusarProjecaoAosPares, indice == 0 && entradaRamoUnico);
        if (observarNorma) {
            hipLaunchKernelGGL(moe_grande::resumir_depois_norma_HC,
                dim3((m + 127) / 128), dim3(128), 0, fluxo, configuracao.diagnosticoHC,
                norma.x_saida, norma.normado);
            moe_grande::exigir_HIP(hipGetLastError());
        }
        std::swap(atual, outro);
        if (configuracao.perfil) configuracao.perfil->marcar("HC_MoE", int32_t(indice));
        const auto* observacaoHC = configuracao.diagnosticoHC.controle && indice == moe_grande::CAMADA_HC_MOE ?
            &configuracao.diagnosticoHC : nullptr;
        enfileirar_misturador(camada.HCMoE, m, normado, baixo, injecao, entrada, temporariosHC.first,
            temporariosHC.second, false, fluxo, observacao, observacaoHC,
            {plano.bancos[uint32_t(BancoPrefill::NORMADO)].bytes,
             plano.bancos[uint32_t(BancoPrefill::HC_BAIXO)].bytes,
             plano.bancos[uint32_t(BancoPrefill::ENTRADA_DENSA)].bytes}, nullptr, nullptr, false, contadoresMoE, true);
        CursorTemporarios cursorMoE(temporariosMoE.first, temporariosMoE.second);
        auto trabalho = ligar_MoE(m, cursorMoE, entrada, saida, erro, configuracao.diagnosticoRota, indice,
            plano.bancos[uint32_t(BancoPrefill::ENTRADA_DENSA)].bytes);
        trabalho.agrupamento.fronteiraHC = configuracao.diagnosticoHC;
        trabalho.roteador.matriz = camada.roteador;
        trabalho.roteador.matriz_compartilhada = camada.portaCompartilhada;
        if (configuracao.perfil) configuracao.perfil->marcar("roteador_MoE", int32_t(indice));
        moe_grande::enfileirar_roteador(trabalho.roteador, fluxo);
        const moe_grande::Entrada entradaMoE{entrada, trabalho.roteador.indices, trabalho.roteador.pesos,
                                             trabalho.roteador.compartilhado, m};
        if (configuracao.perfil) configuracao.perfil->marcar("MoE", int32_t(indice), cedido(npu::OperadorPrefillE3::MOE, indice), cedido(npu::OperadorPrefillE3::MOE, indice));
        const bool MoENaNPU = cedido(npu::OperadorPrefillE3::MOE, indice);
        const bool fundirCombinacao = combinacaoFundidaPermitida && !MoENaNPU && indice + 1 != CAMADA_PLE;
        if (MoENaNPU)
            configuracao.npu->executar_MoE(indice, entradaMoE, trabalho.agrupamento, camada.especialistas,
                                           trabalho.saidas, fluxo, configuracao.blocosMoE);
        else if (fundirCombinacao) {
            const bool reducaoVOPD = blocoFusoes && !configuracao.perfil && !observacao.notificar;
            moe_grande::enfileirar_sem_combinacao(entradaMoE, trabalho.agrupamento, camada.especialistas,
                                                  trabalho.saidas, fluxo, configuracao.blocosMoE, observacao, reducaoVOPD,
                                                  reducaoVOPD);
        } else {
            // Camada anterior à PLE: o mesmo recorte do down VOPD das camadas fundidas, sem a ordem zero direta.
            const bool reducaoVOPD = indice + 1 == CAMADA_PLE && blocoFusoes &&
                !configuracao.perfil && !observacao.notificar;
            moe_grande::enfileirar(entradaMoE, trabalho.agrupamento, camada.especialistas,
                                   trabalho.saidas, fluxo, configuracao.blocosMoE, observacao, reducaoVOPD);
        }
        if (configuracao.perfil) configuracao.perfil->marcar("combinacao_MoE", int32_t(indice));
        if (fundirCombinacao) {
            const bool ultima = indice + 1 == modelo.camadas.size();
            const float* proximaNorma = ultima ? modelo.finalHC.norma : modelo.camadas[indice + 1].HCAtencao.norma;
            if (adiarResiduoAtencao) {
                // Depois da troca, outro é o RESIDUO_A com o x de antes da atenção, regravado no lugar com o resíduo
                // novo, e atual é o RESIDUO_B com os fatores da atenção.
                norma = {outro, saida, injecao, outro, proximaNorma, normado, nullptr};
                contadoresDaCombinacaoFundida = enfileirar_combinacao_adiada_antes_misturador(norma, fatoresAtencao, m,
                    capacidades, trabalho.agrupamento, trabalho.saidas, ultima, temporariosHC, fluxo,
                    ultima ? janelaFinal.linhas : m);
            } else
            {
                norma = {atual, nullptr, injecao, outro, proximaNorma, normado, nullptr};
                contadoresDaCombinacaoFundida = enfileirar_combinacao_fundida_antes_misturador(norma, m, capacidades,
                    trabalho.agrupamento, trabalho.saidas, ultima, temporariosHC, fluxo,
                    ultima ? janelaFinal.linhas : m);
            }
        } else {
            if (adiarResiduoAtencao)
                throw std::logic_error("resíduo da atenção adiado sem a combinação fundida da mesma camada");
            if (!(combinacaoNaPLE && indice + 1 == CAMADA_PLE))
            {
                norma = {atual, saida, injecao, outro, nullptr, nullptr, nullptr};
                enfileirar_combinacao(norma, m, capacidades, fluxo);
            }
        }
        std::swap(atual, outro);
        if constexpr (dflash2::TAP_MODO_HC_MEAN_DF2) {
            if (df2TailLen > 0u) {
                const int tapIdx = dflash2::indice_tap_camada(int(indice));
                if (tapIdx >= 0) {
                    hipLaunchKernelGGL(dflash2::dflash2_capturar_tap_hc_mean_bf16, dim3(df2TailLen), dim3(256), 0,
                                       fluxo, atual + size_t(df2RowIni) * size_t(dimensoes_modelo::HC_LARGURA),
                                       configuracao.tapsDFlash2Prefill, tapIdx, int(df2TailLen));
                    moe_grande::exigir_HIP(hipGetLastError());
                }
            }
        }
        observacao.marcar("fim_camada");
    }
    if (!configuracao.pularCabeca || configuracao.logitsDiagnostico || configuracao.perfil) {
        f3_qsahc::ParamHCNorma normaFinal{atual, nullptr, nullptr, nullptr, modelo.finalHC.norma, normado, nullptr};
        if (configuracao.perfil) configuracao.perfil->marcar("norma_final", -1);
        const uint32_t* contadoresFinal = contadoresDaCombinacaoFundida ? contadoresDaCombinacaoFundida :
            enfileirar_norma_antes_misturador<false>(normaFinal, m, capacidades, true, temporariosHC, fluxo,
                                                     janelaFinal.linhas);
        if (configuracao.perfil) configuracao.perfil->marcar("HC_final", -1);
        enfileirar_misturador(modelo.finalHC, janelaFinal.linhas,
                             normado + uint64_t(janelaFinal.inicio) * dimensoes_modelo::HC_LARGURA,
                             baixo + uint64_t(janelaFinal.inicio) * dimensoes_modelo::HC_POSTO, nullptr,
                             entrada + uint64_t(janelaFinal.inicio) * dimensoes_modelo::OCULTO,
                             temporariosHC.first, temporariosHC.second, true, fluxo, {}, nullptr, {}, nullptr, nullptr,
                             false, contadoresFinal);
        if (configuracao.perfil) configuracao.perfil->marcar("saida_cabeca_argmax_logits_opcionais", -1, false, true);
        CursorTemporarios cursorCabeca(temporariosCabeca.first, temporariosCabeca.second);
        const auto planoCabeca = prefill_denso::planejar_cabeca_prompt(int(m), configuracao.blocosCabeca);
        auto* parciais = cursorCabeca.reservar<f3s::ResultadoCabeca>(configuracao.blocosCabeca);
        auto* contador = cursorCabeca.reservar<uint32_t>(1);
        auto* cabeca = cursorCabeca.reservar<f3s::ResultadoCabeca>(1);
        prefill_denso::lancar_cabeca_prompt(int(m), configuracao.blocosCabeca, modelo.cabeca.peso,
            modelo.cabeca.escala, entrada, parciais, planoCabeca.bytesParciais, contador, cabeca, fluxo);
        if (configuracao.logitsDiagnostico) {
            materializar_logits_prefill<<<configuracao.blocosCabeca, f3s::CAB_BLOCO, 0, fluxo>>>(
                reinterpret_cast<const uint8_t*>(modelo.cabeca.peso), modelo.cabeca.escala,
                entrada + uint64_t(m - 1) * dimensoes_modelo::OCULTO, configuracao.logitsDiagnostico);
            moe_grande::exigir_HIP(hipGetLastError());
        }
        moe_grande::exigir_HIP(medir_HOST_prefill("argmax_D2H_submissao", [&] {
            return hipMemcpyAsync(&resultado.cabeca, cabeca, sizeof(resultado.cabeca), hipMemcpyDeviceToHost, fluxo);
        }, sizeof(resultado.cabeca), "HIP_D2H_assincrono"));
    } else {
        resultado.cabeca = {INT32_MIN, UINT32_MAX};
        resultado.cabecaPulada = true;
    }
    if (configuracao.fimMedicao) moe_grande::exigir_HIP(hipEventRecord(configuracao.fimMedicao, fluxo));
    if (configuracao.perfil) configuracao.perfil->fechar();
    moe_grande::concluir(controleFalha, fluxo, configuracao.perfil ? &reciboConclusao : nullptr,
        configuracao.donoHCAtencao,configuracao.donoPublicacaoHCAtencao);
    if (configuracao.perfil) {
        configuracao.perfil->concluir(reciboConclusao);
        configuracao.perfil->registrar_HC_atencao(reciboConclusao,configuracao.donoHCAtencao);
        configuracao.perfil->registrar_HC_baixo_publicacao(reciboConclusao,configuracao.donoPublicacaoHCAtencao);
        configuracao.perfil->registrar_roteamento(reciboConclusao);
    }
    resultado.residuoHC = atual;
    ciclo.residuoPendente = atual;
    ciclo.controlesPendentes = true;
    ciclo.invalidada = false;
    return resultado;
    } catch (...) {
        if (configuracao.perfil) {
            ciclo.erroOriginal = std::current_exception();
            ciclo.invalidada = true;
            if (reciboConclusao.cercaConcluida) configuracao.perfil->concluir(reciboConclusao);
            configuracao.perfil->registrar_HC_atencao(reciboConclusao,configuracao.donoHCAtencao);
            configuracao.perfil->registrar_HC_baixo_publicacao(reciboConclusao,configuracao.donoPublicacaoHCAtencao);
            configuracao.perfil->registrar_roteamento(reciboConclusao);
            configuracao.perfil->registrar_falha(ciclo.erroOriginal, reciboConclusao);
            if (configuracao.donoHCAtencao) configuracao.donoHCAtencao->reter_se_pendente();
            configuracao.perfil->reter_se_pendente();
        }
        throw;
    }
    } catch (...) {
        ciclo.erroOriginal = std::current_exception();
        if (configuracao.npu && configuracao.npu->capacidades_retidas()) ciclo.invalidada = true;
        if (antecipacaoAssumida) {
            try {
                const auto drenagem = auxiliar.cancelar_e_drenar();
                ciclo.erroAntecipacao = drenagem.erro_pedido;
            } catch (...) {
                ciclo.erroLimpeza = std::current_exception();
                ciclo.invalidada = true;
            }
        }
        std::rethrow_exception(ciclo.erroOriginal);
    }
}

/**
 * Libera a arena somente depois do consumidor do resíduo terminar.
 * @param ciclo estado da sessão que produziu o resíduo
 * @param residuo endereço devolvido pelo último bloco concluído
 * @return void
 * @throws std::runtime_error sessão inválida ou recibo incorreto
 * @llmdoc O dono chama após a conclusão do draft, não após apenas enfileirá-lo.
 *   Não sincroniza implicitamente nem autoriza descartar um consumidor pendente.
 */
inline void liberar_residuo_prefill(CicloPrefill& ciclo, const float* residuo) {
    if (ciclo.invalidada || ciclo.controlesPendentes || !residuo || ciclo.residuoPendente != residuo)
        throw std::runtime_error("liberação de resíduo prefill sem recibo válido");
    ciclo.residuoPendente = nullptr;
}

}  // namespace megakernel::prefill_grande

#include "executor_prefill_M8B.h"
