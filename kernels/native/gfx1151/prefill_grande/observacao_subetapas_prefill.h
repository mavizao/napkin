/**
 * Contrato HOST não possuidor da amostragem interna GDN0/QSA3 do prefill.
 * Responsabilidades: fixar as53fronteiras, identificar cobertura e transportar
 * somente callbacks síncronos de observação aos helpers existentes.
 * @package megakernel.prefill_grande
 * @llmdoc Não inclui HIP, não possui recursos, não aloca e não altera aritmética.
 *   As52linhas de intervalo são49internas e3agregadas. Janelas são locais ao
 *   blocoM2048/janela64; -1 declara metadado ausente, nunca duração zero. Na GDN0
 *   os intervalos de empacotamento não têm kernel (0): a recorrência lê a projeção
 *   de produção e cada trecho de janelas é um lançamento. A CSR do MoE conta três
 *   kernels, com prefixos e faixas fundidos; a combinação das parcelas da camada 0 não tem kernel (0), porque a
 *   redução já grava a saída (candidata K12b).
 */
#pragma once
#include <array>
#include <cstdint>
#include "../f4_moe_grande/interface.h"

namespace megakernel::prefill_grande {

/** @llmdoc Kernels do intervalo MOE_CSR: três, com prefixos e faixas fundidos (candidata 1131). */
inline constexpr int32_t KERNELS_MOE_CSR = 3;

/** @llmdoc Fronteira inicial e descrição do intervalo até a próxima fronteira. */
struct FronteiraSubetapasPrefill {
    const char* ponto;
    int32_t camada;
    const char* etapa;
    int32_t primeiraJanela;
    int32_t ultimaJanela;
    int32_t kernels;
    bool agregado;
};

/** @llmdoc Mapa finito:0entrada,1..25GDN0,26..51QSA3,52fim. Sem seleção por tempos. */
inline constexpr std::array<FronteiraSubetapasPrefill,53> FRONTEIRAS_SUBETAPAS_PREFILL{{
    {"entrada_embedding",-1,"agregado_entrada_embedding",-1,-1,-1,true},
    {"norma_atencao",0,"norma_atencao",-1,-1,-1,false},
    {"HC_atencao",0,"HC_atencao_baixo",-1,-1,-1,false},
    {"HC_cima",0,"HC_atencao_cima",-1,-1,-1,false},
    {"densa_entrada",0,"densa_entrada_E3_mista",-1,-1,-1,false},
    {"GDN",0,"GDN_importacao",-1,-1,1,false},
    {"GDN_importacao_concluida",0,"GDN_empacotamento_janela0",0,0,0,false},
    {"GDN_empacotamento_concluido",0,"GDN_recorrencia_janela0",0,0,1,false},
    {"GDN_recorrencia_concluida",0,"GDN_janelas1a14",1,14,1,false},
    {"GDN_inicio_janela15",0,"GDN_empacotamento_janela15",15,15,0,false},
    {"GDN_empacotamento_concluido",0,"GDN_recorrencia_janela15",15,15,1,false},
    {"GDN_recorrencia_concluida",0,"GDN_janelas16a30",16,30,1,false},
    {"GDN_inicio_janela31",0,"GDN_empacotamento_janela31",31,31,0,false},
    {"GDN_empacotamento_concluido",0,"GDN_recorrencia_janela31",31,31,1,false},
    {"GDN_recorrencia_concluida",0,"GDN_exportacao",-1,-1,1,false},
    {"densa_saida",0,"densa_saida",-1,-1,-1,false},
    {"norma_combinacao_atencao",0,"norma_combinacao_atencao",-1,-1,-1,false},
    {"HC_MoE",0,"HC_MOE_baixo",-1,-1,-1,false},
    {"HC_cima",0,"HC_MOE_cima",-1,-1,-1,false},
    {"roteador_MoE",0,"roteador_MOE",-1,-1,2,false},
    {"MoE",0,"MOE_CSR",-1,-1,KERNELS_MOE_CSR,false},
    {"MOE_CSR_concluida",0,"MOE_porta_expansao",-1,-1,1,false},
    {"MOE_porta_expansao_concluida",0,"MOE_reducao",-1,-1,1,false},
    // A redução da camada 0 (moe_grande::enfileirar) já grava a saída: nenhum kernel de combinação (K12b).
    {"MOE_reducao_concluida",0,"MOE_combinacao_parcelas",-1,-1,0,false},
    {"combinacao_MoE",0,"combinacao_residual_MOE",-1,-1,-1,false},
    {"fim_camada",0,"agregado_PLE_camadas1a2",-1,-1,-1,true},
    {"norma_atencao",3,"norma_atencao",-1,-1,-1,false},
    {"HC_atencao",3,"HC_atencao_baixo",-1,-1,-1,false},
    {"HC_cima",3,"HC_atencao_cima",-1,-1,-1,false},
    {"densa_entrada",3,"densa_entrada",-1,-1,-1,false},
    {"QSA",3,"QSA_preparacao",-1,-1,1,false},
    {"QSA_preparacao_concluida",3,"QSA_escores_janela0",0,0,1,false},
    {"QSA_escores_concluidos",3,"QSA_selecao_janela0",0,0,1,false},
    {"QSA_selecao_concluida",3,"QSA_atencao_parcial_janela0",0,0,1,false},
    {"QSA_atencao_parcial_concluida",3,"QSA_combinacao_janela0",0,0,1,false},
    {"QSA_combinacao_concluida",3,"QSA_janelas1a15",1,15,60,false},
    {"QSA_inicio_janela16",3,"QSA_janelas16a30",16,30,60,false},
    {"QSA_inicio_janela31",3,"QSA_escores_janela31",31,31,1,false},
    {"QSA_escores_concluidos",3,"QSA_selecao_janela31",31,31,1,false},
    {"QSA_selecao_concluida",3,"QSA_atencao_parcial_janela31",31,31,1,false},
    {"QSA_atencao_parcial_concluida",3,"QSA_combinacao_janela31",31,31,1,false},
    {"densa_saida",3,"densa_saida",-1,-1,-1,false},
    {"norma_combinacao_atencao",3,"norma_combinacao_atencao",-1,-1,-1,false},
    {"HC_MoE",3,"HC_MOE_baixo",-1,-1,-1,false},
    {"HC_cima",3,"HC_MOE_cima",-1,-1,-1,false},
    {"roteador_MoE",3,"roteador_MOE",-1,-1,2,false},
    {"MoE",3,"MOE_CSR",-1,-1,KERNELS_MOE_CSR,false},
    {"MOE_CSR_concluida",3,"MOE_porta_expansao",-1,-1,1,false},
    {"MOE_porta_expansao_concluida",3,"MOE_reducao",-1,-1,1,false},
    {"MOE_reducao_concluida",3,"MOE_combinacao_parcelas",-1,-1,1,false},
    {"combinacao_MoE",3,"combinacao_residual_MOE",-1,-1,-1,false},
    {"fim_camada",3,"agregado_camadas4a47_e_saida_final",-1,-1,-1,true},
    {"cerca_final_e_validacao_MOE",-1,"fim_sem_intervalo",-1,-1,-1,true}
}};

/** @llmdoc Vista HOST emprestada; callback vazio desliga a observação sem recursos. */
struct ObservacaoSubetapasPrefill {
    void* dono = nullptr;
    void (*notificar)(void*, const char*, int32_t, int32_t) noexcept = nullptr;
    int32_t camada = -1;
    /**
     * Notifica uma subfronteira real ao dono ainda vivo do perfil.
     * @param ponto nome literal PT do ponto após ou antes do lançamento indicado
     * @param janela índice local da janela ou -1 quando não se aplica
     * @return void
     * @throws Nenhuma; o dono retém erros até o fechamento normal.
     * @llmdoc Não possui o dono, não espera e não lê dados device. O callback
     *   registra somente o evento já reservado; ausência não produz dado temporal.
     */
    void marcar(const char* ponto, int32_t janela = -1) const noexcept {
        if (notificar) notificar(dono, ponto, camada, janela);
    }
};

} // namespace megakernel::prefill_grande
