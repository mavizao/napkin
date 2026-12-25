/**
 * Executor HIP do prefill grande por camada no Windows Ryzen 395.
 *
 * Responsabilidades:
 * - consumir o preparo Engram do dono e publicar as linhas do bloco inteiro antes da PLE;
 * - encadear embedding, PLE, HC, densas, recorrências e MoE reais num único stream;
 * - fundir a soma das parcelas MoE, a combinação HC e a norma HC seguinte num kernel (exceto antes da PLE);
 * - restringir o mixer final ao ladrilho de linhas que contém a última linha, único consumido pela cabeça;
 * - reutilizar bancos temporários somente entre fases ordenadas do mesmo stream;
 * - preservar controleFalha MoE até a conclusão e devolver controles ainda não publicados;
 * - selecionar conjuntamente produtor e leitor das representações F32 privadas de GDN e QSA integrais;
 * - copiar os tokens do bloco de uma área HOST fixada, sem espera do HOST pelo fluxo;
 * - executar a zeragem da abertura adiada pelo laço depois da frente da camada 0 (embedding, norma e HC)
 *   e da submissão da entrada densa dessa camada, antes de qualquer leitor dos estados zerados;
 * - marcar o HC baixo do misturador do HC_MoE e o do HC_atencao para a ordem invertida de linhas;
 * - no plano por fases, gravar a norma HC da atenção da camada 0 na própria expansão do embedding, com o resíduo só no
 *   ramo 0 quando a norma combinada aos pares da camada 0 é a única leitora dele;
 * - começar o acumulador da redução MoE nas parcelas (ligar_MoE);
 * - no plano por fases, adiar o resíduo da atenção para a combinação MoE fundida das camadas 1 a 47 (a norma da
 *   atenção não grava x' em RESIDUO_B) e fazer a combinação HC da camada 0 dentro da PLE da camada 1;
 * - nas camadas GDN com projeção blocada (M >= 256), lançar só a primeira metade de M da entrada antes da recorrência
 *   e entregar a segunda metade a executar_gdn_bloco, que a enfileira sem barreira junto com a primeira faixa
 *   compactada, com a primeira metade de metade_sobreposicao_saida_gdn(m);
 * - omitir norma_final, HC_final e lm_head nos blocos intermediários do prompt quando ConfiguracaoPrefill::pularCabeca
 *   está ativo, marcando ResultadoPrefill::cabecaPulada com sentinela explícita;
 * - lançar as duas metades da saída GDN sobreposta (a primeira sem barreira junto à recorrência e a segunda com
 *   barreira após a exportação do estado) nas peças de lancar_saida_dividida (128x256, 128x128 e 64x128);
 * - lançar o o_proj das camadas QSA não cedidas nas mesmas peças;
 * - com a entrada multimodal da requisição (ConfiguracaoPrefill::multimodal) e o bloco dentro do prompt, expandir o
 *   vetor de imagem no lugar do lookup nas linhas marcadas e girar a QSA pelas posições T, H e W de cada slot;
 * - devolver no ResultadoPrefill quantas vezes o controle GDN avançou e incluir o executor M8B
 *   (executor_prefill_M8B.h), que reusa os passos deste arquivo no laço invertido.
 *
 * @package megakernel.prefill_grande
 * @llmdoc Programa externo estático de 48 camadas: não há escalonador de tarefas nem retorno ao host entre janelas de
 *   recorrência. Não é um único lançamento GPU. Pesos e estados são emprestados do binder da sessão; este arquivo não
 *   cria sessões e não carrega checkpoints.
 *   Após qualquer falha iniciada a cadeia, o chamador deve invalidar a sessão:
 *   estados device podem ter sido alterados, nunca se repete cegamente o bloco.
 *   Blocos com 65 tokens ou mais usam o plano de memória por fases, com todas as fusões; os menores usam o plano
 *   simples, com a entrada, a norma e a combinação da camada separadas. O bloco de um token é a linha `passo`: cauda do
 *   prompt com menos de 16 tokens, geração com log-probabilidades e transição M1 do decode.
 *   A representação GDN blocada só alcança GDN com M >= 256 não cedida à NPU, e a QSA privada só alcança Q/K integral
 *   INT8 com M >= 256 não cedida à NPU; gates, V, IQ e raw permanecem lineares.
 *   A mesma decisão local escolhe o epílogo e o leitor; projeção, capacidade, stream e estágios são os existentes.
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
#include "memoria_por_fases.h"
#include "entrada_prefill.h"
#include "auxiliares_prefill.h"
#include "entrada_norma_fundida.h"
#include "ple_prefill.h"
#include "../prefill_denso/cabeca_prompt.h"
#include "../f4_moe_grande/ligacao.h"
#include "../npu_e3_prefill/plug_prefill_e3.h"
#include "../prefill_recorrencias/gdn_blocos.h"
#include "../dflash2/captura_taps_dflash2.h"
#include "../mxfp4_delta_e8m0.h"
#include "../prefill_recorrencias/qsa_blocos.h"
#include "../../../host_win/prefill_grande.h"
#include "../amostragem_espalhada_m16.h"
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

/** @llmdoc Ponto da chamada M8B em que o prefixo é guardado: começo do último sub-bloco ou perto do fim do prompt. */
enum class PontoGuarda : uint32_t { FRONTEIRA, FIM };
/** @llmdoc Estados de uma camada que a guarda copia: o histórico da PLE para na guarda antes da recorrência GDN. */
enum class EstadosGuarda : uint32_t { PLE, RECORRENCIA };

/** @llmdoc Escolhas explícitas do dono para um bloco, sem grade inferida do hardware. */
struct ConfiguracaoPrefill {
    uint32_t capacidadeTokens;
    uint32_t janela;
    uint32_t partesAtencao;
    uint32_t tilesPorParte;
    uint32_t blocosCabeca;
    hipStream_t fluxo = nullptr;
    npu::PlugPrefillE3* npu = nullptr;  ///< não possuído; nulo mantém a rota GPU declarada
    /// Preparo Engram deste bloco já iniciado pelo dono (hash consumido, linhas em leitura); o executor o move.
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
    /// Verdadeiro em blocos intermediários do prompt cujos logits/argmax não serão consumidos pelo chamador.
    bool pularCabeca = false;
    /// Parâmetros de amostragem estocástica (`inv_temp == 0` = greedy determinístico).
    megakernel::amostragem::ParamAmostragemDev amostragem{};
    /// Banco `F32[VOCABULARIO]` que recebe os logits da última linha com `top_p`, `top_k` ou logprobs; nulo nos demais.
    float* logitsUltimaLinha = nullptr;
    /// Guarda do prefixo perto do fim de uma chamada M8B: linhas antes dela, no último sub-bloco (0 = chamada sem guarda).
    uint32_t linhasAteGuarda = 0;
    /// Guarda também o prefixo no começo do último sub-bloco, a fronteira de 2048 do prompt; só com linhasAteGuarda.
    bool guardarInicioUltimo = false;
    /// Enfileira, no fluxo da chamada, a cópia dos estados vivos de uma camada para o banco de um dos dois pontos.
    const std::function<void(uint32_t, EstadosGuarda, PontoGuarda)>* guardarCamada = nullptr;
};

/** @llmdoc Resultado device concluído; controles/contexto só podem ser comprometidos pelo dono depois do retorno. */
struct ResultadoPrefill {
    f3s::ResultadoCabeca cabeca;
    float* residuoHC;
    std::array<prefill_recorrencias::ControleGDN, dimensoes_modelo::CAMADAS> controles;
    std::array<int64_t, 2> contextoFinal{};  ///< dois últimos tokens do bloco, ainda não comprometidos
    /// Quantas vezes controle_gdn_final foi aplicado aos controles de entrada: 1 neste executor, publicacoes_GDN_M8B no M8B.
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
        if (!base || base % 256) throw std::runtime_error("temporary arena missing or misaligned");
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
            throw std::runtime_error("temporary banks exceed the prefill arena");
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
 * @return TrabalhoMoE descritores reais de roteador/agrupamento/aritmética
 * @throws std::runtime_error capacidade insuficiente
 * @llmdoc A ordem das reservas é a mesma de bytes_temporarios_MoE. Confere que o trabalho do roteador começa no fim
 *   das parcelas, onde a cauda grava e a porta lê a cópia FP16 da entrada.
 *   O acumulador da redução começa nas parcelas, onde a combinação fundida o lê; moe_grande::enfileirar o troca pela
 *   saída só na própria cópia.
 */
inline TrabalhoMoE ligar_MoE(uint32_t m, CursorTemporarios& cursor, uint16_t* entrada,
                            float* saida, uint32_t* erro) {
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
        throw std::runtime_error("MoE: FP16 copy of the input requires the router work right after the partials");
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
        throw std::runtime_error("HC down without full split-K counters");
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
 * @return JanelaMisturadorFinal do início do ladrilho de linhas que contém a linha m − 1 até o fim do bloco; o bloco
 *   inteiro quando ele cabe num ladrilho
 * @throws std::invalid_argument m fora de 1..32768 ou ladrilhos de linha dos dois GEMM sem alinhamento comum
 * @llmdoc O passo é o maior ladrilho de linhas dos planos HC baixo (64) e HC cima (128), exigido múltiplo do
 *   outro. Com início múltiplo do passo, cada ladrilho do mixer restrito cobre as mesmas linhas, nas mesmas
 *   posições, que o ladrilho correspondente do mixer inteiro, e as linhas além do bloco repetem a mesma última
 *   linha (menor_denso(·, p.m − 1)); por isso os acumuladores WMMA, as partes split-K e a soma p0+…+p7 da linha
 *   m − 1 são as do bloco inteiro. Só a cabeça e os logits opcionais leem o mixer final, e só a linha m − 1.
 */
inline JanelaMisturadorFinal planejar_janela_misturador_final(uint32_t m) {
    const auto baixo = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_BAIXO, int(m),
        dimensoes_modelo::HC_POSTO, dimensoes_modelo::HC_LARGURA);
    const auto cima = prefill_denso::planejar_densa(prefill_denso::ModoSaidaDensa::HC_CIMA, int(m),
        dimensoes_modelo::HC_LARGURA, dimensoes_modelo::HC_POSTO);
    const int passo = baixo.linhasLadrilho > cima.linhasLadrilho ? baixo.linhasLadrilho : cima.linhasLadrilho;
    if (int(m) <= passo) return {0, m};
    if (baixo.linhasLadrilho < 1 || cima.linhasLadrilho < 1 || passo % baixo.linhasLadrilho || passo % cima.linhasLadrilho)
        throw std::invalid_argument("final mixer row tiles without common alignment");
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
        throw std::invalid_argument("next mixer rows outside 1..M");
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
 * @param residuoRamoUnico repassado a enfileirar_norma (norma combinada da camada 0 depois da expansão normada em
 *   ramo único)
 * @return uint32_t* contadores zerados, a repassar ao enfileirar_misturador seguinte
 * @throws std::runtime_error contrato da norma, arena ou disjunção inválidos
 * @throws std::invalid_argument forma densa inválida ou linhasMisturador fora de 1..m
 * @throws std::logic_error residuoRamoUnico recusado por enfileirar_norma
 * @llmdoc Um memset separado custaria caro: no runtime HIP do Windows (PAL, sem envio direto) ele fecha a submissão e a
 *   fila só envia a seguinte depois de a GPU terminar a norma, cerca de 0,44 ms por HC baixo, 95 vezes por bloco.
 *   A norma sempre roda nas m linhas; linhasMisturador só escolhe o plano dos contadores zerados.
 */
template <bool COMBINAR>
inline uint32_t* enfileirar_norma_antes_misturador(const f3_qsahc::ParamHCNorma& norma, uint32_t m,
    const CapacidadesHC& capacidades, bool final, std::pair<uint64_t, uint64_t> temporariosHC, hipStream_t fluxo,
    std::optional<uint32_t> linhasMisturador = std::nullopt, bool residuoRamoUnico = false) {
    const auto reserva = reservar_contadores_HC_baixo(linhas_do_misturador_seguinte(m, linhasMisturador), final,
                                                      temporariosHC);
    enfileirar_norma<COMBINAR>(norma, m, capacidades, reserva.contadores,
                               uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo, residuoRamoUnico);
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
 * @llmdoc Ocupa o lugar de combinar_HC_prefill e da norma da camada seguinte, com os contadores que
 *   essa norma reservaria. A combinação e a norma rodam nas m linhas; linhasMisturador só escolhe o plano dos contadores.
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
 * Enfileira baixoDenso e cimaDenso reais de um mixer sobre a norma já pronta.
 * @param pesos pesos readonly do mixer
 * @param m tokens externos
 * @param normado BF16[M,PASSO_NORMADO]
 * @param baixo BF16[M,320]
 * @param injecao F32[M,4], dispensado no mixer final
 * @param entrada saída BF16[M,passoEntrada] da mistura
 * @param baseTemporarios arena temporária da classe
 * @param bytesTemporarios capacidade da arena
 * @param final se verdadeiro, downN320 sem injeção
 * @param fluxo stream ordenado
 * @param contadoresZerados contadores split-K do HC baixo deste mixer, já zerados pelo kernel anterior do stream (norma
 *   HC, expansão normada, combinação fundida ou soma do prólogo do draft)
 * @param linhasInvertidas o HC baixo percorre as linhas de ladrilho do último token ao primeiro (HC_atencao e HC_MoE)
 * @param passoEntrada elementos BF16 entre linhas de entrada
 * @return void
 * @throws std::runtime_error arena insuficiente
 * @throws std::invalid_argument contrato denso inválido, ou contadores zerados diferentes dos do HC baixo
 * @llmdoc Scratch vem do planejador denso. O HC baixo lê o normado em ordem crescente de token e o HC cima o relê
 *   no epílogo; o normado M2048 (42 MB) passa do MALL de 32 MB. Inverter o HC baixo faz o HC cima começar pelos
 *   tokens que o HC baixo tocou por último; o HC cima continua crescente.
 */
inline void enfileirar_misturador(const PesosHC& pesos, uint32_t m, uint16_t* normado, uint16_t* baixo,
    float* injecao, uint16_t* entrada, uint64_t baseTemporarios, uint64_t bytesTemporarios,
    bool final, hipStream_t fluxo, const uint32_t* contadoresZerados, bool linhasInvertidas = false,
    int passoEntrada = dimensoes_modelo::OCULTO) {
    const int n = final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO);
    const auto reserva = reservar_temporarios_HC_baixo(m, final, baseTemporarios, bytesTemporarios);
    const auto& plano = reserva.plano;
    if (!contadoresZerados || contadoresZerados != reserva.contadores)
        throw std::invalid_argument("HC low counters of this mixer were not zeroed by the previous kernel");
    prefill_denso::ParametrosDensos baixoDenso{};
    baixoDenso.peso = pesos.baixo; baixoDenso.escala = pesos.escalaBaixo; baixoDenso.x = normado;
    baixoDenso.m = int(m); baixoDenso.n = n; baixoDenso.k = dimensoes_modelo::HC_LARGURA; baixoDenso.saidaF32 = injecao; baixoDenso.saidaBF16 = baixo;
    baixoDenso.parciais = reserva.parciais;
    baixoDenso.contadores = reserva.contadores;
    baixoDenso.linhasInvertidas = linhasInvertidas;
    prefill_denso::lancar_densa(baixoDenso, prefill_denso::ModoSaidaDensa::HC_BAIXO,
                               plano.bytesParciais, plano.bytesContadores, fluxo);
    prefill_denso::ParametrosDensos cimaDenso{};
    cimaDenso.peso = pesos.cima; cimaDenso.escala = pesos.escalaCima; cimaDenso.x = baixo;
    cimaDenso.m = int(m); cimaDenso.n = dimensoes_modelo::HC_LARGURA; cimaDenso.k = dimensoes_modelo::HC_POSTO;
    cimaDenso.saidaBF16 = entrada; cimaDenso.passoSaidaBF16 = passoEntrada; cimaDenso.normado = normado;
    prefill_denso::lancar_densa(cimaDenso, prefill_denso::ModoSaidaDensa::HC_CIMA, 0, 0, fluxo);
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
        throw std::runtime_error("prefill external bank missing or misaligned");
    const uint64_t fim = somar_bytes(inicio, bytes);
    const uint64_t fimArena = somar_bytes(arena, bytesArena);
    if (inicio < fimArena && arena < fim)
        throw std::runtime_error("prefill external bank overlaps the private arena");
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
 */
inline void conferir_modelo(const ModeloPrefill& modelo, const ConfiguracaoPrefill& configuracao,
                           uint64_t arena, uint64_t bytesArena) {
    const auto banco = [&](const void* ponteiro, uint64_t bytes, uint64_t alinhamento) {
        conferir_externo(ponteiro, bytes, alinhamento, arena, bytesArena);
    };
    const auto HC = [&](const PesosHC& pesos, bool final) {
        banco(pesos.norma, dimensoes_modelo::HC_LARGURA * 4, 4);
        banco(pesos.baixo, uint64_t(final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO)) *
            leiaute_densas::passo_linha_int8(dimensoes_modelo::HC_LARGURA), 16);
        banco(pesos.escalaBaixo,
            uint64_t(final ? int(dimensoes_modelo::HC_POSTO) : int(dimensoes_modelo::HC_LINHAS_BAIXO)) * 4, 4);
        banco(pesos.cima, uint64_t(dimensoes_modelo::HC_LARGURA) *
            leiaute_densas::passo_linha_int8(dimensoes_modelo::HC_POSTO), 16);
        banco(pesos.escalaCima, dimensoes_modelo::HC_LARGURA * 4, 4);
    };
    banco(modelo.embedding, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO, 16);
    banco(modelo.escalaEmbedding, uint64_t(dimensoes_modelo::VOCABULARIO) * 4, 4);
    for (uint32_t i = 0; i < modelo.camadas.size(); ++i) {
        const auto& camada = modelo.camadas[i];
        if (camada.QSA != ((i + 1) % dimensoes_modelo::INTERVALO_ATENCAO == 0))
            throw std::runtime_error("layer type differs from modelo395");
        HC(camada.HCAtencao, false); HC(camada.HCMoE, false);
        const uint64_t n = camada.QSA ? int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) :
            int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        if (camada.entrada.pesoMXFP4) {
            if (!camada.QSA && i == 0)
                throw std::runtime_error("dense MXFP4 GDN input is only supported from L01 onward");
            banco(camada.entrada.pesoMXFP4, n / 16 * leiaute_densas::passo_ladrilho_mxfp4(dimensoes_modelo::OCULTO), 16);
            banco(camada.entrada.escalaE8M0, n * (dimensoes_modelo::OCULTO / 32), 1);
            if (camada.entrada.pesoAB) {
                if (camada.QSA)
                    throw std::runtime_error("b/a tail at the input does not apply to QSA layers");
                const uint64_t nAB = 2u * uint64_t(dimensoes_modelo::GDN_CABECAS_V);
                banco(camada.entrada.pesoAB, nAB * leiaute_densas::passo_linha_int8(dimensoes_modelo::OCULTO), 16);
                banco(camada.entrada.escalaAB, nAB * 4, 4);
            } else if (camada.entrada.escalaAB) {
                throw std::runtime_error("escalaAB in input without pesoAB");
            }
        } else {
            if (camada.entrada.escalaE8M0 || camada.entrada.pesoAB || camada.entrada.escalaAB)
                throw std::runtime_error("E8M0 scale or b/a tail in input without MXFP4 weight");
            banco(camada.entrada.peso, n * leiaute_densas::passo_linha_int8(dimensoes_modelo::OCULTO), 16);
            banco(camada.entrada.escala, n * 4, 4);
        }
        if (camada.saida.pesoMXFP4) {
            banco(camada.saida.pesoMXFP4, uint64_t(dimensoes_modelo::OCULTO / 16) *
                leiaute_densas::passo_ladrilho_mxfp4(dimensoes_modelo::SAIDA_MISTURADOR), 16);
            banco(camada.saida.escalaE8M0, uint64_t(dimensoes_modelo::OCULTO) * (dimensoes_modelo::SAIDA_MISTURADOR / 32), 1);
        } else {
            if (camada.saida.escalaE8M0)
                throw std::runtime_error("E8M0 scale in output without MXFP4 weight");
            banco(camada.saida.peso, uint64_t(dimensoes_modelo::OCULTO) *
                leiaute_densas::passo_linha_int8(dimensoes_modelo::SAIDA_MISTURADOR), 16);
            banco(camada.saida.escala, dimensoes_modelo::OCULTO * 4, 4);
        }
        banco(camada.roteador, uint64_t(dimensoes_modelo::EXPERTS) * dimensoes_modelo::OCULTO * 2, 16);
        banco(camada.portaCompartilhada, dimensoes_modelo::OCULTO * 2, 16);
        for (const auto* peso : {camada.especialistas.porta, camada.especialistas.expansao, camada.especialistas.reducao})
            banco(peso, uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
                (dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 2), 16);
        constexpr uint64_t BYTES_BRUTOS_MOE =
            uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
            (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);
        constexpr uint64_t MIN_BYTES_DELTA_MOE = mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(
            mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE)), 0u);
        if (camada.especialistas.bytes_escala_porta_delta < MIN_BYTES_DELTA_MOE ||
            camada.especialistas.bytes_escala_expansao_delta < MIN_BYTES_DELTA_MOE ||
            camada.especialistas.bytes_escala_reducao_delta < MIN_BYTES_DELTA_MOE)
            throw std::runtime_error("MoE Delta-E8M0 banks below the minimum size for NUM_SB_MOE_GRANDE");
        banco(camada.especialistas.escala_porta, camada.especialistas.bytes_escala_porta_delta, 16);
        banco(camada.especialistas.escala_expansao, camada.especialistas.bytes_escala_expansao_delta, 16);
        banco(camada.especialistas.escala_reducao, camada.especialistas.bytes_escala_reducao_delta, 16);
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
                    throw std::invalid_argument("KV FP8 prefill model without K/V scale pointers");
            } else if (QSA.escala_k || QSA.escala_v) {
                throw std::invalid_argument("BF16 prefill model with unexpected FP8 scale pointers");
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
    banco(modelo.PLE.chave, uint64_t(dimensoes_modelo::HC_LARGURA) *
        leiaute_densas::passo_linha_int8(dimensoes_modelo::PLE_DIM), 16);
    banco(modelo.PLE.escalaChave, dimensoes_modelo::HC_LARGURA * 4, 4);
    banco(modelo.PLE.valor, uint64_t(dimensoes_modelo::OCULTO) *
        leiaute_densas::passo_linha_int8(dimensoes_modelo::PLE_DIM), 16);
    banco(modelo.PLE.escalaValor, dimensoes_modelo::OCULTO * 4, 4);
    banco(modelo.PLE.normaChave, dimensoes_modelo::HC_LARGURA * 2, 8);
    banco(modelo.PLE.normaConsulta, dimensoes_modelo::HC_LARGURA * 2, 8);
    banco(modelo.PLE.normaConvolucao, dimensoes_modelo::HC_LARGURA * 2, 8);
    banco(modelo.PLE.convolucao, dimensoes_modelo::HC_LARGURA * 4 * 2, 8);
    banco(modelo.historicoPLE, dimensoes_modelo::HC_LARGURA * 9 * 2, 2);
    HC(modelo.finalHC, true);
    banco(modelo.cabeca.peso, uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO, 16);
    banco(modelo.cabeca.escala, uint64_t(dimensoes_modelo::VOCABULARIO) * 4, 4);
    if (configuracao.logitsUltimaLinha)
        banco(configuracao.logitsUltimaLinha, uint64_t(dimensoes_modelo::VOCABULARIO) * 4, 4);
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
 *   barreira). A faixa sai nas peças de lancar_saida_dividida (ladrilhos 128x256, 128x128 e 64x128), que rodam junto com a
 *   recorrência nos WGPs disponíveis e ocupam os outros conforme ela drena; a metade seguinte da saída é
 *   enfileirada pelo executor com barreira, depois da exportação do estado.
 */
inline void lancar_primeira_metade_saida_GDN(void* contexto, uint32_t inicio, uint32_t tokens) {
    const auto& saida = *static_cast<const ContextoSaidaGDNSobreposta*>(contexto);
    prefill_denso::lancar_densa_saida_GDN_linhas(*saida.densa, int(inicio), int(tokens), true, saida.fluxo);
}

/**
 * Enfileira, sem bit de barreira, a segunda metade de M da entrada GDN blocada.
 * @param contexto ContextoSaidaGDNSobreposta do executor com os parâmetros da entrada do bloco inteiro.
 * @param inicio primeira linha da faixa, que vai até o fim do bloco.
 * @return void
 * @throws std::invalid_argument faixa fora do contrato do lançador.
 * @throws std::runtime_error falha HIP no lançamento.
 * @llmdoc Chamado por executar_gdn_bloco logo depois da primeira faixa
 *   compactada (com barreira); o GEMM roda nos WGPs que ela deixa livres. A segunda faixa, com barreira, espera os
 *   dois. Reaproveita o contexto da saída sobreposta (parâmetros densos e fluxo emprestados). Com a guarda do prefixo
 *   no meio do sub-bloco, a recorrência pede só as linhas até ela, e a entrada leva também as de depois.
 */
inline void lancar_segunda_metade_entrada_GDN(void* contexto, uint32_t inicio, uint32_t) {
    const auto& entrada = *static_cast<const ContextoSaidaGDNSobreposta*>(contexto);
    prefill_denso::lancar_densa_entrada_GDN_linhas(*entrada.densa, int(inicio), entrada.densa->m - int(inicio), true,
                                                   entrada.fluxo);
}

/**
 * Executa um bloco completo após a vinculação de pesos/estados pelo integrador.
 * @param pedido identidade e todos os tokens conhecidos
 * @param configuracao contexto físico, referência da atenção, grades e stream
 * @param modelo pesos e estados compartilhados com decode, já admitidos pelo binder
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
 *   O dono já consumiu o hash e começou a leitura das linhas das faltas (configuracao.engramAntecipado), que
 *   corre enquanto a camada 0 é enfileirada; o preparo é movido para cá e conferido contra o pedido, e a publicação
 *   (LRU no HOST e gravação no fluxo, NivelQuente::efetivar_no_fluxo) fica imediatamente antes da PLE da camada 1,
 *   único consumidor do nível quente e da tabela do passo. Antes de bloquear nessa
 *   publicação o fluxo é enviado sem espera (enviar_fluxo_sem_espera): sem isso o
 *   runtime HIP do Windows retém a cauda da camada 0 (MoE incluída) no lote de
 *   comandos até a cerca do efetivar e a GPU fica parada durante toda a leitura
 *   das linhas. O envio não muda kernels, argumentos, fluxo nem ordem. O evento de
 *   início fica antes da camada 0, então o intervalo GPU inclui a espera dessa publicação.
 *   A publicação não tem cerca do device: o LRU corre enquanto a camada 0 ainda roda, e o
 *   bloco anterior terminou no hipStreamSynchronize do concluir, então nenhum leitor do nível quente está em voo.
 *   Com cessão explícita, cada operação E3 também encontra o HOST pelo trabalhador.
 *   Conserva uma fronteira HOST não inline entre o binder e o corpo de 48 camadas;
 *   isso não muda os lançamentos, o stream, os estados ou a aritmética device.
 *   Depois do MoE GPU da camada i (i + 1 ≠ CAMADA_PLE, plano por fases), a soma das
 *   parcelas, a combinação HC e a norma HCAtencao da camada i + 1 (ou a finalHC depois da última) saem de um kernel
 *   só (combinar_residuo_adiado_normar_HC), que também zera os contadores do HC baixo seguinte; a norma do começo da
 *   camada seguinte (ou a final) não roda. Mesma aritmética, sem a saída F32 do MoE e sem reler o resíduo novo.
 *   O mixer final só produz o ladrilho de linhas que contém a última linha (planejar_janela_misturador_final), com
 *   ponteiros deslocados para o início dele; a combinação fundida da última camada (ou a norma final) segue nas m
 *   linhas e zera os contadores desse plano.
 *   As linhas anteriores da ENTRADA_DENSA ficam com a saída do HC_MoE da camada 47, que ninguém lê depois.
 *   A entrada QSA GPU integral INT8 com M >= 256 seleciona
 *   conjuntamente a transposição privada Q/K no produtor e na preparação. Cessão NPU,
 *   P1 e demais formas permanecem lineares; gates, V, IQ, raw e caches são canônicos.
 *   A GDN blocada sem cessão da saída e no plano por fases divide recorrência e saída em metades de token: recorrência [0, H), recorrência
 *   [H, M), saída [0, H) sem barreira (junto com a segunda metade), exportação e saída [H, M) com barreira.
 */
__attribute__((noinline)) inline ResultadoPrefill executar_prefill_grande(const soma_cpu::PedidoAntecipacaoNgram& pedido,
    const ConfiguracaoPrefill& configuracao, const ModeloPrefill& modelo, const engram::TabelaPLE& tabela, engram::NivelQuente& quente,
    uint64_t arena, uint64_t bytesArena, CicloPrefill& ciclo) {
    try {
    if (ciclo.invalidada || ciclo.residuoPendente || ciclo.controlesPendentes)
        throw std::runtime_error("invalid prefill session or result not yet consumed/published");
    ciclo.erroOriginal = nullptr; ciclo.erroLimpeza = nullptr; ciclo.erroAntecipacao = nullptr;
    host_win::conferir_pedido_prefill(pedido, configuracao.capacidadeTokens);
    if (!configuracao.engramAntecipado) throw std::invalid_argument("prefill without the Engram preparation of the block");
    const uint32_t m = pedido.quantidade;
    if (!configuracao.tokensFixados || m > configuracao.capacidadeTokensFixados)
        throw std::invalid_argument("block larger than the pinned prefill token area");
    const auto contrato = prefill_recorrencias::montar_contrato_bloco(m, uint32_t(pedido.posicao),
        configuracao.capacidadeTokens, configuracao.janela, configuracao.partesAtencao, configuracao.tilesPorParte);
    std::unique_ptr<PlanoMemoriaPorFases> planoFases;
    const auto plano = planejar_memoria_executor(contrato, configuracao.capacidadeTokens,
                                                configuracao.blocosCabeca, planoFases);
    if (planoFases) conferir_arena_por_fases(*planoFases, arena, bytesArena);
    else conferir_arena(plano, arena, bytesArena);
    conferir_modelo(modelo, configuracao, arena, bytesArena);
    conferir_externo(quente.linhas_gpu(), multiplicar_bytes(quente.capacidade(), dimensoes_modelo::ENGRAM_LARGURA), 16, arena, bytesArena);
    const auto ponteiro = [&](BancoPrefill banco) { return endereco_banco(plano, arena, banco); };
    auto* tokens = reinterpret_cast<int64_t*>(ponteiro(BancoPrefill::TOKENS));
    auto* comprimentos = reinterpret_cast<int32_t*>(ponteiro(BancoPrefill::COMPRIMENTOS));
    auto* ids = reinterpret_cast<int64_t*>(ponteiro(BancoPrefill::ENGRAM_IDS));
    auto* slots = reinterpret_cast<int32_t*>(ponteiro(BancoPrefill::ENGRAM_SLOTS));
    auto* erro = reinterpret_cast<uint32_t*>(ponteiro(BancoPrefill::ERRO_MOE));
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
    const auto fluxo = configuracao.fluxo;
    const auto entrada_cedida = [&](uint32_t camada) {
        return configuracao.npu && configuracao.npu->usa_NPU(camada);
    };
    if (configuracao.npu) {
        for (uint32_t c = 0; c < dimensoes_modelo::CAMADAS; ++c) {
            const auto& cam = modelo.camadas[c];
            const char* tipo = cam.QSA ? "QSA" : "GDN";
            if (entrada_cedida(c) && cam.entrada.pesoMXFP4)
                throw std::invalid_argument(std::string("E3 NPU handoff incompatible with input ") + tipo +
                                            " MXFP4 in layer " + std::to_string(c));
        }
    }
    /**
     * Enfileira a projeção de entrada F32, cedida à NPU ou integral, com a representação definida pelo consumidor.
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
    const auto densa_entrada_F32 = [&](uint32_t camada, const prefill_denso::ParametrosDensos& dados,
                                       bool projecaoGDNBlocada, bool projecaoQSABlocada,
                                       std::function<void()>* aposSubmissao) {
        if (entrada_cedida(camada)) {
            if (dados.pesoMXFP4 || !dados.peso)
                throw std::invalid_argument("NPU E3 requires INT8 dense projection on layer " + std::to_string(camada));
            configuracao.npu->executar_densa(camada, dados, fluxo, aposSubmissao);
            return;
        }
        prefill_denso::lancar_densa(dados, projecaoQSABlocada ?
            prefill_denso::ModoSaidaDensa::F32_QSA_BLOCADA : projecaoGDNBlocada ?
            prefill_denso::ModoSaidaDensa::F32_GDN_BLOCADA : prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
        if (aposSubmissao && *aposSubmissao) std::exchange(*aposSubmissao, nullptr)();
    };
    // A zeragem adiada só é equivalente no fluxo nulo, onde fica em
    // ordem FIFO antes da GDN/QSA da camada 0, primeira leitora dos estados.
    if (configuracao.zeragemAdiada && *configuracao.zeragemAdiada && fluxo != nullptr)
        throw std::invalid_argument("deferred opening zeroing requires the null stream of the large prefill");
    ResultadoPrefill resultado{};
    // A leitura das linhas Engram (fase 1 do resolver) corre numa thread auxiliar enquanto a camada 0, que não lê
    // nível quente nem tabela do passo, é enfileirada e enviada à GPU; a publicação fica imediatamente antes da PLE
    // (camada 1).
    auto preparoEngram = std::move(*configuracao.engramAntecipado);
    host_win::vincular_destinos_engram_prefill(preparoEngram, pedido, ids, uint64_t(m) * 16 * 8,
                                               slots, uint64_t(m) * 16 * 4);
    ciclo.invalidada = true;
    // Uma origem paginável obrigaria o runtime a esperar o fluxo esvaziar; a área fixada torna a cópia assíncrona. A área
    // só é reescrita aqui, e o bloco anterior terminou na cerca do seu executar.
    std::copy_n(pedido.tokens.data(), m, configuracao.tokensFixados);
    moe_grande::exigir_HIP(hipMemcpyAsync(tokens, configuracao.tokensFixados, uint64_t(m) * 8, hipMemcpyHostToDevice, fluxo));
    moe_grande::Agrupamento controleFalha{}; controleFalha.erro = erro;
    moe_grande::iniciar(controleFalha, fluxo);
    // Entrada multimodal: só com o bloco inteiro dentro do prompt da requisição (fora dele, texto puro e posição = slot).
    const EntradaPrefill dadosEntrada = com_multimodal({tokens, modelo.embedding, modelo.escalaEmbedding, atual,
        comprimentos, m, int32_t(pedido.posicao)}, configuracao.multimodal, int32_t(pedido.posicao));
    const int* const ropePorSlot = dadosEntrada.origemPorSlot ? configuracao.multimodal->ropePorSlot : nullptr;
    // O plano por fases (M > 64) mantém vivos os bancos de que as fusões precisam: a expansão do embedding grava também
    // a norma HC da atenção da camada 0 (entrada_norma_fundida.h), a combinação do MoE se funde com a norma seguinte e a
    // combinação da camada anterior à PLE vai para dentro dela. O plano simples (M até 64) roda tudo separado.
    const bool porFases = bool(planoFases);
    // Sem o plano por fases, a expansão comum grava os quatro ramos do resíduo; a normada grava só o ramo 0.
    if (!porFases)
        enfileirar_entrada(dadosEntrada, uint64_t(m) * 8,
            uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO,
            uint64_t(dimensoes_modelo::VOCABULARIO) * 4,
            uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, uint64_t(m) * 4, fluxo);
    const CapacidadesHC capacidades{uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4,
        uint64_t(m) * dimensoes_modelo::OCULTO * 4, uint64_t(m) * dimensoes_modelo::HC_RAMOS * 4,
        uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, dimensoes_modelo::HC_LARGURA * 4,
        uint64_t(m) * dimensoes_modelo::PASSO_NORMADO * 2};
    // A camada que começa pela PLE: a combinação logo antes dela não se funde com a norma seguinte.
    constexpr uint32_t CAMADA_PLE = 1;
    static_assert(CAMADA_PLE != 0, "the combination inside the PLE is that of the layer before the PLE");
    // Contadores do HC baixo já zerados pela combinação fundida da camada anterior: a norma desta camada (ou a
    // final) já foi gravada por ela e não roda. Nulo quando a norma roda.
    const uint32_t* contadoresDaCombinacaoFundida = nullptr;
    // Na entrada normada, a norma da camada 0 já foi gravada pela expansão, que zerou os mesmos contadores que essa
    // norma zeraria (mesmo m, mixer não final, mesma arena TEMP_HC); o laço os recebe como os da combinação fundida.
    if (porFases) {
        const auto reserva = reservar_contadores_HC_baixo(m, false, temporariosHC);
        enfileirar_entrada_normada(dadosEntrada, uint64_t(m) * 8,
            uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO,
            uint64_t(dimensoes_modelo::VOCABULARIO) * 4,
            uint64_t(m) * dimensoes_modelo::HC_LARGURA * 4, uint64_t(m) * 4,
            f3_qsahc::ParamHCNorma{atual, nullptr, nullptr, nullptr, modelo.camadas[0].HCAtencao.norma, normado},
            capacidades, reserva.contadores, uint32_t(reserva.plano.bytesContadores / sizeof(uint32_t)), fluxo,
            true);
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
    const JanelaMisturadorFinal janelaFinal = planejar_janela_misturador_final(m);
    const uint32_t df2TailLen = configuracao.tapsDFlash2Prefill
                                    ? std::min<uint32_t>(m, uint32_t(dflash2::JANELA_SWA_DF2))
                                    : 0u;
    const uint32_t df2RowIni = m - df2TailLen;
    for (uint32_t indice = 0; indice < modelo.camadas.size(); ++indice) {
        const auto& camada = modelo.camadas[indice];
        if (indice == CAMADA_PLE) {
            prefill_denso::enviar_fluxo_sem_espera(fluxo);
            host_win::publicar_engram_prefill(preparoEngram, pedido, quente, ciclo.invalidada, fluxo);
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
                           porFases ? atual : outro, modelo.historicoPLE},
                           modelo.PLE, trabalho, temporariosPLE.second, fluxo,
                           porFases ? &combinacao : nullptr);
            if (!porFases) std::swap(atual, outro);
        }
        f3_qsahc::ParamHCNorma norma{atual, nullptr, nullptr, nullptr, camada.HCAtencao.norma, normado};
        const uint32_t* contadoresAtencao = contadoresDaCombinacaoFundida ? contadoresDaCombinacaoFundida :
            enfileirar_norma_antes_misturador<false>(norma, m, capacidades, false, temporariosHC, fluxo);
        contadoresDaCombinacaoFundida = nullptr;
        // Só o plano por fases reserva a folga; a NPU lê linhas seguidas.
        const int passoEntrada = porFases && !entrada_cedida(indice) ? dimensoes_modelo::PASSO_ENTRADA_DENSA :
                                                                       dimensoes_modelo::OCULTO;
        enfileirar_misturador(camada.HCAtencao, m, normado, baixo, injecao, entrada, temporariosHC.first,
            temporariosHC.second, false, fluxo, contadoresAtencao, true, passoEntrada);
        if constexpr (!dflash2::TAP_MODO_HC_MEAN_DF2) {
            if (df2TailLen > 0u) {
                const int tapIdx = dflash2::indice_tap_camada(int(indice));
                if (tapIdx >= 0) {
                    hipLaunchKernelGGL(dflash2::dflash2_capturar_tap_mix_bf16, dim3(df2TailLen), dim3(256), 0, fluxo,
                                       entrada + size_t(df2RowIni) * size_t(passoEntrada),
                                       configuracao.tapsDFlash2Prefill, tapIdx, int(df2TailLen), passoEntrada);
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
        densa.x = entrada; densa.passoX = passoEntrada;
        densa.m = int(m);
        densa.n = camada.QSA ? int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) : int(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        densa.k = dimensoes_modelo::OCULTO; densa.saidaF32 = projecao;
        const bool projecaoGDNBlocada = !camada.QSA &&
            densa.m >= 256 &&
            densa.n == int(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
            densa.k == int(dimensoes_modelo::OCULTO) &&
            !entrada_cedida(indice);
        const bool projecaoQSABlocada = camada.QSA && !camada.entrada.pesoMXFP4 &&
            densa.m >= 256 &&
            densa.n == int(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) &&
            densa.k == int(dimensoes_modelo::OCULTO) &&
            !entrada_cedida(indice);
        if (!projecaoGDNBlocada && !projecaoQSABlocada && densa.m >= 256 &&
            !entrada_cedida(indice)) {
            static bool avisoFormaEntradaEmitido = false;
            if (!avisoFormaEntradaEmitido) {
                avisoFormaEntradaEmitido = true;
                std::fprintf(stderr, "prefill_grande warning R5: input projection not blocked m=%d n=%d k=%d\n",
                             densa.m, densa.n, densa.k);
            }
        }
        // Mesmos termos do recorte dos extremos fundidos de executar_gdn_bloco (saída sobreposta ligada, projeção GDN
        // blocada e nenhum registro vivo): só a primeira metade de M da entrada sai agora, no corte da recorrência; a
        // segunda vai com a faixa 0 compactada. executar_gdn_bloco recusa a divisão fora desse recorte.
        const bool dividirEntradaGDN = projecaoGDNBlocada && porFases &&
            prefill_recorrencias::metade_sobreposicao_saida_gdn(m) != 0u && camada.controleGDN.registros == 0;
        const int metadeEntradaGDN = int(prefill_recorrencias::metade_sobreposicao_saida_gdn(m));
        if (dividirEntradaGDN) {
            entradaDividida = densa;
            prefill_denso::lancar_densa_entrada_GDN_linhas(entradaDividida, 0, metadeEntradaGDN, false, fluxo);
            if (indice == 0 && configuracao.zeragemAdiada && *configuracao.zeragemAdiada)
                std::exchange(*configuracao.zeragemAdiada, nullptr)();
        } else {
            densa_entrada_F32(indice, densa, projecaoGDNBlocada, projecaoQSABlocada,
                              indice == 0 ? configuracao.zeragemAdiada : nullptr);
        }
        if (indice == 0 && configuracao.zeragemAdiada && *configuracao.zeragemAdiada)
            throw std::logic_error("deferred opening zeroing was not executed in layer 0");
        CursorTemporarios cursor(temporariosRecorrencias.first, temporariosRecorrencias.second);
        if (camada.QSA) {
            auto preparar = camada.prepararQSA;
            preparar.entrada = projecao; preparar.comprimentos = comprimentos;
            preparar.q = cursor.reservar<uint16_t>(contrato.q);
            preparar.iq = cursor.reservar<float>(contrato.iq);
            preparar.passo_tabela = 0; preparar.deslocamento_rope = 0;
            preparar.rope_por_slot = ropePorSlot;
            f3_qsahc::ParamIndexador indexar{preparar.iq, preparar.cache_comp, comprimentos, preparar.tabela, 0,
                cursor.reservar<float>(contrato.escores), int(contrato.grupos), cursor.reservar<int>(contrato.ids),
                cursor.reservar<int>(contrato.contagens)};
            f3_qsahc::ParamAtencao atender{preparar.q, preparar.cache_k, preparar.cache_v, preparar.tabela, 0,
                indexar.ids, indexar.contagem, int(contrato.tiles_por_parte), int(contrato.partes),
                cursor.reservar<float>(contrato.parciais_o), cursor.reservar<float>(contrato.parciais_ml),
                projecao, atencao, preparar.escala_k, preparar.escala_v};
            (void)prefill_recorrencias::executar_qsa_bloco(contrato, preparar, indexar, atender, fluxo, projecaoQSABlocada);
        } else {
            auto GDN = camada.GDN;
            GDN.projecao = projecao; GDN.saida = atencao;
            GDN.projecaoBlocada = projecaoGDNBlocada;
            GDN.estado_plano = cursor.reservar<float>(contrato.estado_gdn);
            GDN.historico_a = cursor.reservar<float>(contrato.historico_gdn);
            GDN.historico_b = cursor.reservar<float>(contrato.historico_gdn);
            // SAIDA_MOE só é disjunta de PROJECAO e TEMP_RECORRENCIAS no plano por fases.
            metadeSaidaGDN = porFases ?
                prefill_recorrencias::metade_sobreposicao_saida_gdn(m) : 0u;
            saidaSobreposta = densa;
            saidaSobreposta.peso = camada.saida.peso; saidaSobreposta.escala = camada.saida.escala;
            saidaSobreposta.pesoMXFP4 = camada.saida.pesoMXFP4; saidaSobreposta.escalaE8M0 = camada.saida.escalaE8M0;
            saidaSobreposta.pesoAB = nullptr; saidaSobreposta.escalaAB = nullptr;
            saidaSobreposta.inicioAB = 0; saidaSobreposta.linhasAB = 0;
            saidaSobreposta.x = atencao; saidaSobreposta.passoX = 0; saidaSobreposta.n = dimensoes_modelo::OCULTO;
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
                    throw std::logic_error("split GDN input without the overlapping output of the same layer");
                sobreposicao.lancarEntrada = &lancar_segunda_metade_entrada_GDN;
                sobreposicao.contextoEntrada = &contextoEntradaGDN;
                contextoEntradaGDN = {&entradaDividida, fluxo};
            }
            (void)prefill_recorrencias::executar_gdn_bloco(contrato, GDN, camada.controleGDN,
                camada.capacidadeRegistros, fluxo, sobreposicao);
            resultado.controles[indice] = prefill_recorrencias::controle_gdn_final(camada.controleGDN, camada.capacidadeRegistros);
        }
        densa.peso = camada.saida.peso; densa.escala = camada.saida.escala;
        densa.pesoMXFP4 = camada.saida.pesoMXFP4; densa.escalaE8M0 = camada.saida.escalaE8M0;
        densa.pesoAB = nullptr; densa.escalaAB = nullptr; densa.inicioAB = 0; densa.linhasAB = 0;
        densa.x = atencao; densa.passoX = 0;
        densa.n = dimensoes_modelo::OCULTO; densa.k = dimensoes_modelo::SAIDA_MISTURADOR; densa.saidaF32 = saida;
        // o_proj QSA: todo m elegível sai nas peças de lancar_saida_dividida (ladrilhos 128x256, 128x128 e 64x128).
        const bool saidaQSAN256 = camada.QSA &&
            prefill_denso::bloco_m_elegivel_mod256(densa.m) &&
            densa.n == int(dimensoes_modelo::OCULTO) &&
            densa.k == int(dimensoes_modelo::SAIDA_MISTURADOR) &&
            densa.n % 256 == 0;
        if (saidaQSAN256)
            prefill_denso::lancar_densa_saida_QSA_N256(densa, fluxo);
        else if (metadeSaidaGDN) {
            const uint32_t restoM = m - metadeSaidaGDN;
            if (restoM % 128u == 0u) {
                prefill_denso::lancar_densa_saida_GDN_linhas(densa, int(metadeSaidaGDN), int(restoM),
                                                             false, fluxo);
            } else {
                prefill_denso::ParametrosDensos segunda = densa;
                segunda.x += size_t(metadeSaidaGDN) * size_t(densa.k);
                segunda.saidaF32 += size_t(metadeSaidaGDN) * size_t(densa.n);
                segunda.m = int(restoM);
                prefill_denso::lancar_densa(segunda, prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
            }
        } else
            prefill_denso::lancar_densa(densa, prefill_denso::ModoSaidaDensa::F32, 0, 0, fluxo);
        metadeSaidaGDN = 0;
        norma = {atual, saida, injecao, outro, camada.HCMoE.norma, normado};
        // A combinação desta camada se funde com a norma da seguinte: plano por fases, menos na camada anterior à PLE.
        const bool fundirCombinacao = porFases && indice + 1 != CAMADA_PLE;
        // Com ela, o resíduo da atenção é adiado: x' não é gravado; os fatores da injeção da atenção vão para o começo de RESIDUO_B
        // (outro), que nesta rota fica sem uso até a combinação, e a saída da atenção fica em SAIDA_MOE, que o MoE
        // sem combinação não grava.
        float* const fatoresAtencao = outro;
        const uint32_t* contadoresMoE = fundirCombinacao ?
            enfileirar_norma_adiando_residuo_antes_misturador({atual, saida, injecao, nullptr, camada.HCMoE.norma,
                normado}, fatoresAtencao, m, capacidades, temporariosHC, fluxo) :
            enfileirar_norma_antes_misturador<true>(norma, m, capacidades, false, temporariosHC, fluxo, std::nullopt,
                // A norma combinada da camada 0 é a única leitora do resíduo da entrada em ramo único.
                indice == 0 && porFases);
        std::swap(atual, outro);
        enfileirar_misturador(camada.HCMoE, m, normado, baixo, injecao, entrada, temporariosHC.first,
            temporariosHC.second, false, fluxo, contadoresMoE, true);
        CursorTemporarios cursorMoE(temporariosMoE.first, temporariosMoE.second);
        auto trabalho = ligar_MoE(m, cursorMoE, entrada, saida, erro);
        trabalho.roteador.matriz = camada.roteador;
        trabalho.roteador.matriz_compartilhada = camada.portaCompartilhada;
        moe_grande::enfileirar_roteador(trabalho.roteador, fluxo);
        const moe_grande::Entrada entradaMoE{entrada, trabalho.roteador.indices, trabalho.roteador.pesos,
                                             trabalho.roteador.compartilhado, m};
        if (fundirCombinacao)
            moe_grande::enfileirar_sem_combinacao(entradaMoE, trabalho.agrupamento, camada.especialistas,
                                                  trabalho.saidas, fluxo);
        else
            moe_grande::enfileirar(entradaMoE, trabalho.agrupamento, camada.especialistas,
                                   trabalho.saidas, fluxo);
        if (fundirCombinacao) {
            const bool ultima = indice + 1 == modelo.camadas.size();
            const float* proximaNorma = ultima ? modelo.finalHC.norma : modelo.camadas[indice + 1].HCAtencao.norma;
            // Depois da troca, outro é o RESIDUO_A com o x de antes da atenção, regravado no lugar com o resíduo
            // novo, e atual é o RESIDUO_B com os fatores da atenção.
            norma = {outro, saida, injecao, outro, proximaNorma, normado};
            contadoresDaCombinacaoFundida = enfileirar_combinacao_adiada_antes_misturador(norma, fatoresAtencao, m,
                capacidades, trabalho.agrupamento, trabalho.saidas, ultima, temporariosHC, fluxo,
                ultima ? janelaFinal.linhas : m);
        } else if (!porFases) {
            norma = {atual, saida, injecao, outro, nullptr, nullptr};
            enfileirar_combinacao(norma, m, capacidades, fluxo);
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
    }
    if (!configuracao.pularCabeca) {
        f3_qsahc::ParamHCNorma normaFinal{atual, nullptr, nullptr, nullptr, modelo.finalHC.norma, normado};
        const uint32_t* contadoresFinal = contadoresDaCombinacaoFundida ? contadoresDaCombinacaoFundida :
            enfileirar_norma_antes_misturador<false>(normaFinal, m, capacidades, true, temporariosHC, fluxo,
                                                     janelaFinal.linhas);
        enfileirar_misturador(modelo.finalHC, janelaFinal.linhas,
                             normado + uint64_t(janelaFinal.inicio) * dimensoes_modelo::PASSO_NORMADO,
                             baixo + uint64_t(janelaFinal.inicio) * dimensoes_modelo::HC_POSTO, nullptr,
                             entrada + uint64_t(janelaFinal.inicio) * dimensoes_modelo::OCULTO,
                             temporariosHC.first, temporariosHC.second, true, fluxo, contadoresFinal);
        CursorTemporarios cursorCabeca(temporariosCabeca.first, temporariosCabeca.second);
        const auto planoCabeca = prefill_denso::planejar_cabeca_prompt(int(m), configuracao.blocosCabeca);
        auto* parciais = cursorCabeca.reservar<f3s::ResultadoCabeca>(configuracao.blocosCabeca);
        auto* contador = cursorCabeca.reservar<uint32_t>(1);
        auto* cabeca = cursorCabeca.reservar<f3s::ResultadoCabeca>(1);
        // Com `top_p` ou `top_k`, o token sai dos logits do vocabulário inteiro; sem eles, a cabeça já sorteou.
        const bool cortes = megakernel::amostragem::tem_cortes_sorteio(configuracao.amostragem, uint32_t(dimensoes_modelo::VOCABULARIO));
        float* const dstLogits = configuracao.logitsUltimaLinha;
        if (cortes && !dstLogits) throw std::runtime_error("prefill sampling requires a logits scratch buffer");
        prefill_denso::lancar_cabeca_prompt(int(m), configuracao.blocosCabeca, modelo.cabeca.peso,
            modelo.cabeca.escala, entrada, parciais, planoCabeca.bytesParciais, contador, cabeca, fluxo,
            megakernel::amostragem::sorteio_da_linha(configuracao.amostragem, 0u), dstLogits);
        if (cortes) {
            megakernel::amostragem::amostrar_vocab_unico_m16<<<dim3(1u), dim3(256u), 0, fluxo>>>(
                dstLogits, uint32_t(dimensoes_modelo::VOCABULARIO), configuracao.amostragem,
                reinterpret_cast<int32_t*>(&cabeca->id));
            moe_grande::exigir_HIP(hipGetLastError());
        }
        moe_grande::exigir_HIP(hipMemcpyAsync(&resultado.cabeca, cabeca, sizeof(resultado.cabeca),
                                              hipMemcpyDeviceToHost, fluxo));
    } else {
        resultado.cabeca = {INT32_MIN, UINT32_MAX};
        resultado.cabecaPulada = true;
    }
    moe_grande::concluir(controleFalha, fluxo);
    resultado.contextoFinal = host_win::contexto_apos_prefill(pedido);
    resultado.residuoHC = atual;
    ciclo.residuoPendente = atual;
    ciclo.controlesPendentes = true;
    ciclo.invalidada = false;
    return resultado;
    } catch (...) {
        ciclo.erroOriginal = std::current_exception();
        if (configuracao.npu && configuracao.npu->capacidades_retidas()) ciclo.invalidada = true;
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
        throw std::runtime_error("prefill residue release without valid receipt");
    ciclo.residuoPendente = nullptr;
}

}  // namespace megakernel::prefill_grande

#include "executor_prefill_M8B.h"
