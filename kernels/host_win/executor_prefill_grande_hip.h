/**
 * Dono de integração HIP do prefill grande com a sessão real do serve.
 *
 * Responsabilidades:
 * - usar arena, logits e eventos previamente reservados antes do Engram;
 * - ligar pesos e os277 estados existentes sem criar estados substitutos;
 * - por opção, fazer essa ligação uma vez na carga e só refazer os controles GDN em cada bloco;
 * - publicar controles/contexto após sucesso e reter HC para o consumidor draft;
 * - começar o Engram (hash e leitura das linhas) do bloco seguinte antes do draft-prefill pendente;
 * - oferecer despejos explícitos de logits e estados com dtype e bytes reais;
 * - reter destinos HOST antes da antecipação assíncrona, com ou sem marcas de etapas;
 * - exportar telemetria HOST opt-in somente após retorno cercado e join E3, sem medir device;
 * - renovar a identidade do bracket HC_camada3 a cada chamada, sem alocar após Engram;
 * - resolver capacidades físicas K/V e tabela QSA507 pelos vínculos únicos do manifesto;
 * - pré-admitir fontes516 antes dos eventos prévios e emprestar ownerHOST estável sem payload na pilha;
 * - emprestar destino535 pequeno protegido pelo mesmo owner516 e pela mesma cerca;
 * - carimbar a abertura de cada bloco (chegada da linha, início/fim da parede no HOST e, pelo relógio de parede da
 *   GPU calibrado contra o HOST, quando a GPU chega ao início e ao fim do intervalo medido) e, no primeiro bloco da
 *   requisição, enviar à GPU sem espera o carimbo da chegada e a zeragem da abertura;
 * - por opção (candidata 1131 abertura-bloco1, tudo desligado por padrão): copiar os tokens de uma área HOST fixada
 *   reservada antes do Engram; executar na camada 0 a zeragem da abertura que o laço adiou; copiar o resíduo do
 *   estacionamento sem cerca do HOST; começar as linhas Engram do bloco sem antecipação antes da ligação.
 * - manter o misturador final restrito ao último ladrilho e as fusões de bloco/sub-bloco (M >= 16) sempre ativos, e
 *   omitir norma_final/HC_final/lm_head nos blocos intermediários (pularCabeca = true) devolvendo argmax = -1;
 * - por opção diagnóstica (despejo_residuo_prefill), gravar o resíduo final de cada chamada para a prova de bits;
 * - com `logprobs` na requisição, ler os logits da última linha e montar o campo das log-probabilidades da resposta;
 * - com prefill_M8B=sim, aceitar uma linha com o prefixo inteiro do prefill grande (ou, com
 *   prefill_pedaco_M8B, um pedaço dele na posição seguinte do mesmo KV), dizer ao laço onde ela se divide (parte
 *   M8B e resto legado), conferir a sequência NPU dos sub-blocos, antecipar o Engram do sub-bloco 0 do pedaço
 *   seguinte e chamar o executor M8B.
 *
 * @package megakernel.host_win
 * @llmdoc O objeto não aloca buffers device nem possui a sessão. O dono mantém
 *   Plano, manifestos, endereços, Engram e reservas vivos. Despejos são opt-in e
 *   recusam sobrescrita; sem eles, e sem `logprobs` na requisição, não há transporte de logits/estados ao HOST.
 *   Com plug E3, cada bloco é vinculado à requisição e ao plano finito de posições
 *   antes de submeter a antecipação Engram; resíduo pendente impede novo bloco.
 *   O fim do lote confere ausência de resíduo sem fechar a sessão NPU intermediária.
 *   Bloco parcial (M≠2048, cauda do prompt) não pertence ao plano NPU: corre só
 *   na GPU pela mesma rota externa, sem vínculo, validação ou cessão do plug.
 *   Na tomada funcional do lote, somente o último bloco de cada prompt materializa
 *   logits no banco pré-Engram; blocos intermediários não executam esse diagnóstico.
 *   A faixa prévia opt-in registra seus eventos sob a guarda HOST, antes dos
 *   programas, relógio HOST e antecipação, sem cerca nova ou marca intercalada.
 */
#pragma once
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <map>
#include <optional>
#include <utility>
#include "carimbo_parede_HOST.h"
#include "logprobs_host.h"
#include "marca_sequencia.h"
#include "modo_serve.h"
#include "ligacao_prefill_grande.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/prefill_grande/telemetria_HOST_prefill.h"
#include "../native/gfx1151/prefill_grande/memoria_M8B.h"

namespace megakernel::host_win {

/**
 * Grava o relógio de parede da GPU num destino HOST fixado e mapeado.
 * @param destino palavra U64 exclusiva deste carimbo, em memória HOST coerente
 * @return void
 * @llmdoc Uma thread de um bloco. Não lê nem escreve banco do modelo, então não muda bits. Como todo kernel do fluxo
 *   nulo, só roda depois das cópias enfileiradas antes dele no mesmo fluxo: o valor diz quando a GPU chegou ali.
 */
__global__ void carimbar_relogio_GPU(unsigned long long* destino) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *destino = static_cast<unsigned long long>(wall_clock64());
        __threadfence_system();
    }
}

/** Índices dos carimbos GPU na memória HOST mapeada do executor. @llmdoc Calibração usa 3 posições seguidas. */
enum IndiceCarimboGPU : uint32_t { CARIMBO_GPU_LINHA = 0, CARIMBO_GPU_PAREDE = 1, CARIMBO_GPU_CALIBRACAO = 2 };
/** @llmdoc Rodadas da calibração GPU→HOST por bloco; vale a de menor janela. */
constexpr uint32_t RODADAS_CALIBRACAO_CARIMBO = 3;
/** @llmdoc Palavras U64 que a reserva fixa para os carimbos GPU (linha, parede e as rodadas da calibração). */
constexpr uint32_t PALAVRAS_CARIMBO_GPU = CARIMBO_GPU_CALIBRACAO + RODADAS_CALIBRACAO_CARIMBO;

/**
 * Lê o relógio monotônico do HOST em nanossegundos.
 * @return uint64_t ns do steady_clock (a mesma base dos registros perfil_HOST_E3)
 * @llmdoc Só instrumentação; não converte relógios de dispositivo.
 */
inline uint64_t instante_HOST_ns() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

/**
 * Define a partição de atenção já usada pelo emissor estático395.
 * @param linhas quantidade real de tokens externos
 * @param contexto capacidade física do cache
 * @param blocosMoE grade explicitamente escolhida na receita
 * @param blocosCabeca grade explicitamente escolhida na receita
 * @return ConfiguracaoPrefill sem antecipação previamente submetida
 * @throws std::runtime_error forma fora do contrato
 * @llmdoc tp=2/4/8/16 conforme emissor_w8a16_395::tiles_por_parte; partes=ceil(129/tp).
 *   Janela QSA de produção (JANELA_QSA_PRODUCAO); a arena é dimensionada por ela,
 *   que cobre a janela menor dos modos instrumentados.
 */
inline prefill_grande::ConfiguracaoPrefill configurar_bloco_prefill_grande(
    uint32_t linhas, uint32_t contexto, uint32_t blocosMoE, uint32_t blocosCabeca) {
    prefill_grande::conferir_quantidade_prefill(linhas);
    const uint32_t tiles = linhas <= 4 ? 2 : linhas <= 16 ? 4 : linhas <= 32 ? 8 : 16;
    return {contexto, prefill_recorrencias::JANELA_QSA_PRODUCAO, (129 + tiles - 1) / tiles, tiles,
        blocosMoE, blocosCabeca, false, nullptr, nullptr};
}

/**
 * Calcula o maior plano necessário às classes de forma admitidas pela reserva.
 * @param maximo maior bloco permitido pelo protocolo
 * @param contexto capacidade física do cache
 * @param blocosCabeca grade explícita da cabeça
 * @return uint64_t bytes alinhados da arena composta
 * @throws std::runtime_error capacidade inválida ou overflow
 * @llmdoc Até64 mantém os limites das quatro famílias antigos. Acima64 enumera
 *   todas as caudas e memoiza só essa conta inteira por receita na mesma thread,
 *   evitando assumir monotonicidade do novo empacotamento ou repetir na construção.
 *   Usa a última posição possível para cobrir QSA, não fator de overhead físico.
 */
inline uint64_t bytes_arena_prefill_grande(uint32_t maximo, uint32_t contexto, uint32_t blocosCabeca) {
    prefill_grande::conferir_quantidade_prefill(maximo);
    if (maximo > contexto) throw std::runtime_error("prefill larger than the reserved context");
    if(maximo>64) {
        // @llmdoc Maior capacidade exata de TODAS as caudas, não hipótese de monotonicidade do empacotador.
        struct ContaAnterior { uint32_t maximo,contexto,grade;uint64_t bytes;bool pronta; };
        static thread_local ContaAnterior anterior{};
        if(anterior.pronta && anterior.maximo==maximo && anterior.contexto==contexto && anterior.grade==blocosCabeca)
            return anterior.bytes;
        uint64_t maior=0;
        for(uint32_t M=1;M<=maximo;++M) {
            const auto c=configurar_bloco_prefill_grande(M,contexto,1,blocosCabeca);
            const auto contrato=prefill_recorrencias::montar_contrato_bloco(M,contexto-M,contexto,
                c.janela,c.partesAtencao,c.tilesPorParte);
            std::unique_ptr<prefill_grande::PlanoMemoriaPorFases> fases;
            const auto plano=prefill_grande::planejar_memoria_executor(contrato,contexto,blocosCabeca,fases);
            maior=std::max(maior,plano.bytes);
        }
        anterior={maximo,contexto,blocosCabeca,maior,true};
        return maior;
    }
    uint64_t bytes = 0;
    for (const uint32_t limite : {1u, 4u, 16u, 32u, 64u, maximo}) {
        const uint32_t m = std::min(limite, maximo);
        const auto c = configurar_bloco_prefill_grande(m, contexto, 1, blocosCabeca);
        const auto contrato = prefill_recorrencias::montar_contrato_bloco(m, contexto - m, contexto,
            c.janela, c.partesAtencao, c.tilesPorParte);
        const auto plano = prefill_grande::planejar_memoria(m,
            prefill_grande::planejar_temporarios(contrato, blocosCabeca));
        bytes = std::max(bytes, plano.bytes);
    }
    return bytes;
}

/**
 * Calcula a arena que serve ao mesmo tempo os blocos legados e o executor M8B (prefill_M8B=sim).
 * @param maximoGrande maior bloco legado (prefill_grande, até 2048)
 * @param maximoM8B maior prefixo do prefill grande aceito numa linha
 * @param contexto capacidade física do cache
 * @param blocosCabeca grade explícita da cabeça
 * @return uint64_t bytes da maior das duas arenas
 * @throws std::runtime_error bloco legado acima de 2048, prefixo além do contexto ou as das contas nativas
 * @llmdoc Seção 5 do contrato M8B: max(bytes_arena_prefill_grande(legado), bytes_arena_prefill_M8B(prefixo)). As duas
 *   rotas nunca rodam ao mesmo tempo, então a mesma arena serve às duas.
 */
inline uint64_t bytes_arena_prefill_com_M8B(uint32_t maximoGrande, uint32_t maximoM8B, uint32_t contexto,
                                            uint32_t blocosCabeca) {
    if (maximoGrande > 2048 || maximoM8B > contexto)
        throw std::runtime_error("M8B arena requires a legacy block up to 2048 and a prefix within the context");
    return std::max(bytes_arena_prefill_grande(maximoGrande, contexto, blocosCabeca),
                    prefill_grande::bytes_arena_prefill_M8B(maximoM8B, contexto, blocosCabeca));
}

/** @llmdoc Dono HOST do ciclo; todas as alocações device continuam pertencendo à sessão. */
class ExecutorPrefillGrandeHIP final : public ExecutorPrefillGrandeServe {
    const Plano& plano_;
    const std::vector<Ligacao>& ligacoes_;
    const std::vector<uint64_t>& enderecos_;
    const engram::TabelaPLE& tabela_;
    engram::NivelQuente& quente_;
    uint64_t arena_, bytesArena_;
    uint32_t maximo_, contexto_, blocosMoE_, blocosCabeca_;
    float* logits_;
    hipEvent_t inicio_, fim_;
    std::shared_ptr<prefill_grande::PerfilEtapasPrefill> perfil_;  ///< mesmo dono forte do HOST, reservado antes do Engram
    moe_grande::ControleDiagnosticoMOE* diagnosticoRota_;  ///< banco próprio da sessão, nunca padding da arena
    moe_grande::VistaHCMOE reservaHC_{};  ///< somente bancos pré-Engram; identidade armada por chamada
    moe_grande::DonoHOSTHCAtencao* donoHCAtencao_ = nullptr;  ///< Host externo possui heap, inclusive nos catches
    moe_grande::DonoHOSTPublicacaoHCAtencao* donoPublicacaoHCAtencao_ = nullptr;  ///< destino5024bytes do Host externo
    uint64_t chamadasHC_ = 0;  ///< ordinal monotônico deste dono, sem wrap ou reuso após falha
    prefill_grande::npu::PlugPrefillE3* plugE3_ = nullptr;  ///< não possuído; nulo mantém GPU declarado
    soma_cpu::AntecipacaoNgram auxiliar_;
    /** @llmdoc Identidade do próximo bloco da requisição, fixada pelo último bloco concluído. */
    struct BlocoSeguintePrefill {
        uint64_t requisicao = 0;
        int32_t posicao = 0;
        std::array<int64_t, 2> contexto{};  ///< contexto n-gram publicado pelo bloco concluído
    };
    std::optional<BlocoSeguintePrefill> seguinte_;  ///< vazio antes do primeiro bloco ou depois de falha
    /// Preparo Engram do próximo bloco, começado antes do draft-prefill pendente; o executar seguinte o consome.
    std::unique_ptr<PreparoEngramPrefillGrande> engramAntecipado_;
    /// Ligação estática preparada na carga e reaproveitada entre blocos.
    bool ligacaoReaproveitada_ = false;
    CacheLigacaoPrefillGrande cacheLigacao_;  ///< ligação guardada; só usada com ligacaoReaproveitada_
    prefill_grande::CicloPrefill ciclo_{};
    prefill_grande::ResultadoPrefill resultado_{};
    uint32_t linhas_ = 0;
    std::string diretorio_;
    std::vector<const Ligacao*> estadosDespejo_;
    bool despejarLogits_ = false;
    bool logitsLoteSeletivos_ = false;  ///< opt-in funcional: materializar somente posição final declarada
    const bool observarHOST_;
    prefill_grande::TelemetriaHOSTPrefill telemetriaHOST_;
    int32_t de_ = 0, ate_ = -1;
    /** @llmdoc Carimbos da abertura do bloco: só instrumentação de HOST e um kernel de uma thread fora dos bancos. */
    unsigned long long* carimbosHOST_ = nullptr;         ///< vista HOST das palavras GPU; nulo desliga os carimbos
    unsigned long long* carimbosDispositivo_ = nullptr;  ///< vista de dispositivo das mesmas palavras
    hipEvent_t eventoCarimbo_ = nullptr;  ///< marcador temporizado logo depois do carimbo GPU da parede
    double nsPorTiqueGPU_ = 0.0;          ///< ns por tique do relógio de parede da GPU (wall_clock64)
    uint64_t chegadaLinhaNs_ = 0;         ///< HOST: instante em que o condutor de texto leu a linha `bloco` corrente
    bool linhaCarimbadaGPU_ = false;      ///< carimbo GPU da chegada lançado e enviado (primeiro bloco da requisição)
    /** @llmdoc Recursos da abertura do bloco 1 (área fixada de tokens, zeragem adiada e entrada multimodal). */
    int64_t* tokensFixados_ = nullptr;        ///< área HOST fixada da reserva, não possuída
    uint32_t capacidadeTokensFixados_ = 0;    ///< tokens que cabem em tokensFixados_
    uint32_t paginasPoolQSA_ = 0;             ///< total de páginas físicas do pool compartilhado QSA (0 = por vaga)
    bool kvCacheFp8_ = false;                 ///< verdadeiro quando `kv_cache=fp8` (OCP FP8 E4M3FN) está ativo no pool KV
    const float* yarnFreqDev_ = nullptr;      ///< 32 floats RoPE YaRN na GPU (nullptr = nativo δ = 0)
    float yarnMscale_ = 1.0f;                 ///< fator atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
    std::function<void()> zeragemAgendada_;   ///< zeragem da abertura adiada para depois da entrada da camada 0
    const prefill_grande::EntradaMultimodalPrefill* multimodal_ = nullptr;  ///< requisição aberta; nulo = texto puro
    std::string diretorioResiduo_;            ///< despejo_residuo_prefill=<dir>: vazio desliga o despejo do resíduo final
    uint32_t maximoM8B_ = 0;                  ///< maior prefixo M8B aceito numa linha; 0 = só bloco base 2048
    uint16_t* tapsDFlash2Prefill_ = nullptr;  ///< buffer BF16 [<=2048, 5*H] para semear SWA-2048 do DFlash2 (nullptr = desligado)
    const OverlayDeltaE8M0Prefill* deltaE8M0_ = nullptr;  ///< overlay opcional de bancos comprimidos Delta-E8M0 da sessão
    megakernel::amostragem::ConfigAmostragemReq amostragem_{};  ///< amostragem ativa da vaga (`temperatura == 0` = greedy)
    float* logitsAmostragem_ = nullptr;  ///< scratch F32[VOCABULARIO] alocado sob demanda no primeiro pedido `T > 0` ou com logprobs
    std::string campoLogprobs_;          ///< campo ` logprobs=...` da última chamada com cabeça (vazio sem o pedido)

    /**
     * Grava o resíduo final do bloco recém-concluído (despejo_residuo_prefill).
     * @param requisicao identidade do bloco
     * @param posicao primeira posição do bloco
     * @return void
     * @throws std::runtime_error destino existente, leitura HIP ou escrita recusada
     * @llmdoc Só com a opção ligada. Roda depois do retorno cercado do executor (a GPU já parou no D2H do argmax) e
     *   antes de qualquer draft: lê por hipMemcpy D2H as linhas·10240 F32 de resultado_.residuoHC, contíguas, para
     *   <dir>/requisicao-NNNN/residuo-p<posicao>-n<linhas>.f32 e publica a linha despejo_residuo_prefill no stderr.
     *   Não muda bancos, ordem nem bits; desligada, não faz nada.
     */
    void despejar_residuo(uint64_t requisicao, int32_t posicao) {
        if (diretorioResiduo_.empty()) return;
        char nome[64];
        std::snprintf(nome, sizeof nome, "requisicao-%04llu", (unsigned long long)requisicao);
        const auto destino = std::filesystem::path(diretorioResiduo_) / nome;
        std::filesystem::create_directories(destino);
        const uint64_t bytes = uint64_t(linhas_) * dimensoes_modelo::HC_LARGURA * sizeof(float);
        gravar_banco(destino / ("residuo-p" + std::to_string(posicao) + "-n" + std::to_string(linhas_) + ".f32"),
                     reinterpret_cast<uint64_t>(resultado_.residuoHC), bytes);
        if (std::fprintf(stderr, "despejo_residuo_prefill request=%llu position=%d rows=%u bytes=%llu\n",
                         (unsigned long long)requisicao, posicao, linhas_, (unsigned long long)bytes) < 0)
            throw std::runtime_error("despejo_residuo_prefill line cannot be published");
    }

    /**
     * Enfileira um carimbo GPU no fluxo nulo.
     * @param indice posição em carimbosDispositivo_
     * @return void
     * @throws std::runtime_error lançamento recusado
     * @llmdoc Zera a palavra no HOST antes (0 = não rodou). Não cria cerca nem envia o lote.
     */
    void lancar_carimbo_GPU(uint32_t indice) {
        carimbosHOST_[indice] = 0;
        hipLaunchKernelGGL(carimbar_relogio_GPU, dim3(1), dim3(1), 0, nullptr, carimbosDispositivo_ + indice);
        moe_grande::exigir_HIP(hipGetLastError());
    }

    /**
     * Calibra o relógio de parede da GPU contra o HOST com a GPU parada no fim do bloco.
     * @param deslocamentoNs recebe HOST_ns − tique·nsPorTique no meio da melhor janela
     * @param meiaJanelaNs recebe a meia largura da melhor janela (incerteza da conversão)
     * @return void
     * @throws std::runtime_error HIP recusado ou carimbo não gravado
     * @llmdoc RODADAS_CALIBRACAO_CARIMBO vezes: instante HOST, carimbo, hipStreamSynchronize do fluxo nulo, instante
     *   HOST; vale a menor janela. Roda depois da cerca do bloco (GPU parada), fora da parede medida.
     */
    void calibrar_carimbos(double& deslocamentoNs, uint64_t& meiaJanelaNs) {
        meiaJanelaNs = UINT64_MAX;
        for (uint32_t rodada = 0; rodada < RODADAS_CALIBRACAO_CARIMBO; ++rodada) {
            const uint32_t indice = CARIMBO_GPU_CALIBRACAO + rodada;
            const uint64_t antes = instante_HOST_ns();
            lancar_carimbo_GPU(indice);
            moe_grande::exigir_HIP(hipStreamSynchronize(nullptr));
            const uint64_t depois = instante_HOST_ns();
            const unsigned long long tique = carimbosHOST_[indice];
            if (!tique) throw std::runtime_error("calibration GPU stamp not written after the fence");
            const uint64_t meia = (depois - antes) / 2;
            if (meia < meiaJanelaNs) {
                meiaJanelaNs = meia;
                deslocamentoNs = double(antes + meia) - double(tique) * nsPorTiqueGPU_;
            }
        }
    }

    /**
     * Publica os carimbos da abertura do bloco já concluído.
     * @param requisicao identidade do bloco
     * @param posicao primeira posição do bloco
     * @param inicioParedeNs instante HOST do início da parede do bloco
     * @param fimParedeNs instante HOST do fim da parede do bloco
     * @param carimboParedeNs instante HOST em que o carimbo GPU da parede foi enfileirado
     * @param intervaloGPU intervalo_GPU_ms do bloco (inicio_ → fim_)
     * @return void
     * @throws std::runtime_error HIP recusado, carimbo ausente ou escrita recusada
     * @llmdoc frente = GPU no início do intervalo − início da parede; cauda = fim da parede − GPU no fim do
     *   intervalo; a soma é parede − intervalo_GPU por construção, e a calibração decide só a partição. despertar =
     *   GPU no carimbo da chegada − chegada (só no primeiro bloco). Tempos GPU convertidos ao relógio HOST pela
     *   calibração do próprio bloco; o deslocamento impresso deve repetir-se entre os blocos.
     */
    void publicar_carimbos(uint64_t requisicao, int32_t posicao, uint64_t inicioParedeNs, uint64_t fimParedeNs,
                           uint64_t carimboParedeNs, float intervaloGPU) {
        float paredeAteInicio = 0.0f, paredeAteFim = 0.0f;
        moe_grande::exigir_HIP(hipEventElapsedTime(&paredeAteInicio, eventoCarimbo_, inicio_));
        moe_grande::exigir_HIP(hipEventElapsedTime(&paredeAteFim, eventoCarimbo_, fim_));
        const unsigned long long tiqueParede = carimbosHOST_[CARIMBO_GPU_PAREDE];
        const unsigned long long tiqueLinha = linhaCarimbadaGPU_ ? carimbosHOST_[CARIMBO_GPU_LINHA] : 0ull;
        if (!tiqueParede || (linhaCarimbadaGPU_ && !tiqueLinha))
            throw std::runtime_error("opening GPU stamp not written after the block fence");
        double deslocamento = 0.0;
        uint64_t meiaJanela = 0;
        calibrar_carimbos(deslocamento, meiaJanela);
        const auto emHOST = [&](unsigned long long tique) { return double(tique) * nsPorTiqueGPU_ + deslocamento; };
        const double GPUParede = emHOST(tiqueParede);
        const double GPUInicio = GPUParede + double(paredeAteInicio) * 1e6;
        const double GPUFim = GPUParede + double(paredeAteFim) * 1e6;
        const double frente = (GPUInicio - double(inicioParedeNs)) / 1e6;
        const double cauda = (double(fimParedeNs) - GPUFim) / 1e6;
        char linha[96] = "ausente", despertar[48] = "ausente";
        if (linhaCarimbadaGPU_) {
            std::snprintf(linha, sizeof linha, "%.0f", emHOST(tiqueLinha));
            std::snprintf(despertar, sizeof despertar, "%.6f", (emHOST(tiqueLinha) - double(chegadaLinhaNs_)) / 1e6);
        }
        if (std::fprintf(stderr, "stamps_opening request=%llu position=%d arrival_row_HOST_ns=%llu stamp_parede_HOST_ns=%llu start_parede_HOST_ns=%llu end_parede_HOST_ns=%llu GPU_row_HOST_ns=%s GPU_parede_HOST_ns=%.0f GPU_start_HOST_ns=%.0f GPU_end_HOST_ns=%.0f GPU_wall_to_start_ms=%.6f GPU_wall_to_end_ms=%.6f interval_GPU_ms=%.6f front_ms=%.6f tail_ms=%.6f wakeup_ms=%s calibration_half_window_ns=%llu calibration_offset_ns=%.0f send_early=%u scope=clock_wall_GPU_calibrated_no_end_of_block\n",
                (unsigned long long)requisicao, posicao, (unsigned long long)chegadaLinhaNs_,
                (unsigned long long)carimboParedeNs, (unsigned long long)inicioParedeNs, (unsigned long long)fimParedeNs,
                linha, GPUParede, GPUInicio, GPUFim, double(paredeAteInicio), double(paredeAteFim), double(intervaloGPU),
                frente, cauda, despertar, (unsigned long long)meiaJanela, deslocamento, linhaCarimbadaGPU_ ? 1u : 0u) < 0)
            throw std::runtime_error("opening stamps cannot be published");
        linhaCarimbadaGPU_ = false;
    }

    /**
     * Grava somente bytes relidos do banco device indicado.
     * @param arquivo destino novo
     * @param endereco banco real já concluído
     * @param bytes extensão lógica
     * @return void
     * @throws std::runtime_error destino existente, leitura HIP ou escrita recusada
     * @llmdoc Não transforma dtype nem compara números no HOST.
     */
    static void gravar_banco(const std::filesystem::path& arquivo, uint64_t endereco, uint64_t bytes) {
        if (!endereco || !bytes || std::filesystem::exists(arquivo))
            throw std::runtime_error("prefill dump missing or destination already exists: " + arquivo.string());
        std::vector<char> dados(size_t(bytes), char(0));
        moe_grande::exigir_HIP(prefill_grande::medir_HOST_prefill("despejo_D2H_sincrono", [&] {
            return hipMemcpy(dados.data(), reinterpret_cast<const void*>(endereco), size_t(bytes), hipMemcpyDeviceToHost);
        }, bytes, "HIP_D2H"));
        std::ofstream saida(arquivo, std::ios::binary);
        prefill_grande::medir_HOST_prefill("despejo_escrita_arquivo", [&] {
            saida.write(dados.data(), std::streamsize(dados.size()));
        }, bytes, "HOST_arquivo");
        if (!saida) throw std::runtime_error("failed to write prefill dump: " + arquivo.string());
    }

    /**
     * Preserva saídas reais da última posição e controles publicados.
     * @param requisicao identidade da requisição, base zero
     * @param posicao posição final concluída
     * @param controles estado HOST já publicado
     * @return void
     * @throws std::runtime_error leitura ou arquivo incompatível
     * @llmdoc Logits são F32[248320], independentemente do dtype do MKG1. Estados
     *   mantêm o dtype/shape do manifesto. Metadados declaram essa diferença.
     */
    void despejar(uint64_t requisicao, int32_t posicao, const ControlesGDN& controles) {
        if (diretorio_.empty() || posicao < de_ || (ate_ >= 0 && posicao > ate_)) return;
        char nome[64];
        std::snprintf(nome, sizeof nome, "requisicao-%04llu", (unsigned long long)requisicao);
        const auto destino = std::filesystem::path(diretorio_) / nome;
        std::filesystem::create_directories(destino);
        const auto prefixo = "p" + std::to_string(posicao) + ".";
        const auto metadados = destino / (prefixo + "prefill_grande.tsv");
        if (std::filesystem::exists(metadados)) throw std::runtime_error("prefill metadata already exists");
        std::ofstream manifesto(metadados);
        manifesto << "nome\ttipo\telementos\tbytes\n";
        if (despejarLogits_) {
            gravar_banco(destino / (prefixo + "global.logits.bin"), reinterpret_cast<uint64_t>(logits_),
                         uint64_t(dimensoes_modelo::VOCABULARIO) * 4);
            manifesto << "global.logits\tF32\t248320\t993280\n";
        }
        for (const auto* estado : estadosDespejo_) {
            gravar_banco(destino / (prefixo + estado->nome + ".bin"), enderecos_.at(estado->buffer), estado->bytes);
            manifesto << estado->nome << '\t' << estado->tipo << '\t' << estado->elementos << '\t' << estado->bytes << '\n';
        }
        for (const auto& camada : controles.camadas) {
            if (camada.estado.size() != 1) throw std::runtime_error("diagnostic control outside B1");
            const auto& e = camada.estado.front();
            manifesto << "controle:" << ligacoes_.at(camada.buffer).nome << "\tHOST_I32\t"
                      << e[0] << ',' << e[1] << ',' << e[2] << "\t12\n";
        }
        if (!manifesto) throw std::runtime_error("failed to write prefill metadata");
    }

    /**
     * FALHA-E3-DPU: publica no stderr a causa de um bloco que lançou, antes de qualquer retenção.
     * @param requisicao identidade da requisição do bloco (contador do laço da vaga no lote justaposto)
     * @param posicao posição inicial do bloco
     * @param tokens tokens da chamada (a linha M8B inteira na rota M8B)
     * @param falha exceção capturada no catch do executar
     * @return void
     * @throws Nenhuma: toda falha da própria publicação é engolida, para não substituir a causa que vai ser relançada
     * @llmdoc Uma linha `FALHA-PREFILL-HOST` com o carimbo de parede, a vaga (` seq=<s>` de marca_sequencia_stderr,
     *   só na thread de uma vaga do lote justaposto; vazio no B1) e o what() da causa e, com observarHOST_, os
     *   registros perfil_HOST_E3 do bloco até a falha (exportar com CONCLUSAO_EXCECAO). Chamada como primeira coisa do
     *   catch: as retenções seguintes (donoHCAtencao_, perfil_ e, mais acima, o DonoHOSTPrefillE3) podem bloquear sem
     *   prazo, e a FronteiraLotePrefill espera até o prazo dela e encerra o processo; sem isto a causa original não
     *   chega ao stderr do bloco (na troca de 01/12 só saiu o erro do fechamento E3). No lote a requisição é o contador de cada vaga e se repete entre vagas; a vaga desfaz a
     *   ambiguidade. Não chama HIP, não sincroniza, não libera nada e não muda a ordem do desenrolar.
     */
    void relatar_falha_bloco(uint64_t requisicao, int32_t posicao, size_t tokens, std::exception_ptr falha) const noexcept {
        try {
            std::string causa = "excecao_nao_padrao";
            try { if (falha) std::rethrow_exception(falha); }
            catch (const std::exception& erro) { causa = erro.what(); }
            catch (...) {}
            std::fprintf(stderr, "FALHA-PREFILL-HOST requisicao=%llu posicao=%d tokens=%zu %s perfil_HOST=%s erro=\"%s\"%s\n",
                (unsigned long long)requisicao, posicao, tokens, carimbo_parede_HOST().c_str(),
                observarHOST_ ? "exportado_abaixo" : "desligado", causa.c_str(), marca_sequencia_stderr());
            std::fflush(stderr);
            if (observarHOST_) telemetriaHOST_.exportar(prefill_grande::TelemetriaHOSTPrefill::CONCLUSAO_EXCECAO);
        } catch (...) {}
    }

public:
    /**
     * Liga somente recursos previamente reservados e o auxiliar CPU real.
     * @param plano pesos carregados e vivos
     * @param ligacoes manifesto alvo M1
     * @param enderecos endereços reais do mesmo manifesto
     * @param tabela tabela PLE aberta
     * @param quente cache Engram exclusivo
     * @param arena banco previamente reservado
     * @param bytesArena capacidade real
     * @param maximo maior bloco da receita
     * @param contexto capacidade física
     * @param blocosMoE grade explícita
     * @param blocosCabeca grade explícita
     * @param logits banco diagnóstico opcional previamente reservado
     * @param inicio evento de início previamente criado
     * @param fim evento de fim previamente criado
     * @param EOS token de contexto inicial da PLE
     * @param processadorCPU processador lógico explícito do worker
     * @param modoCPU serial no chamador ou worker antecipado, sem trocar hash/limites
     * @param perfil dono forte opcional dos eventos de etapas, já reservado antes do Engram
     * @param diagnosticoRota controle opcional de primeiro roteamento inválido, banco próprio pré-Engram
     * @param observarHOST opt-in de paredes HOST e chamadas E3, sem mudar eventos ou fences
     * @param reservaHC bancos próprios pré-Engram do modo HC_camada3, vazios no padrão
     * @param donoHCAtencao ownerHOST516 pertencente ao Host externo, nunca reconstruído aqui
     * @param donoPublicacaoHCAtencao destino5024bytes535 do mesmo pai516, nulo nos modos anteriores
     * @return executor pronto sem executar a cadeia
     * @throws std::runtime_error reserva, configuração ou inicialização do worker recusada
     * @llmdoc Não aloca estados, pesos, arena ou logits depois de dimensionar o Engram.
     */
    ExecutorPrefillGrandeHIP(const Plano& plano, const std::vector<Ligacao>& ligacoes,
        const std::vector<uint64_t>& enderecos, const engram::TabelaPLE& tabela, engram::NivelQuente& quente,
        uint64_t arena, uint64_t bytesArena, uint32_t maximo, uint32_t contexto,
        uint32_t blocosMoE, uint32_t blocosCabeca, float* logits, hipEvent_t inicio, hipEvent_t fim,
        int64_t EOS, uint32_t processadorCPU,
        soma_cpu::ModoCalculoNgram modoCPU = soma_cpu::ModoCalculoNgram::WORKER_ANTECIPADO,
        std::shared_ptr<prefill_grande::PerfilEtapasPrefill> perfil = nullptr,
        moe_grande::ControleDiagnosticoMOE* diagnosticoRota = nullptr, bool observarHOST = false,
        moe_grande::VistaHCMOE reservaHC = {}, moe_grande::DonoHOSTHCAtencao* donoHCAtencao = nullptr,
        moe_grande::DonoHOSTPublicacaoHCAtencao* donoPublicacaoHCAtencao = nullptr)
        : plano_(plano), ligacoes_(ligacoes), enderecos_(enderecos), tabela_(tabela), quente_(quente),
          arena_(arena), bytesArena_(bytesArena), maximo_(maximo), contexto_(contexto),
          blocosMoE_(blocosMoE), blocosCabeca_(blocosCabeca), logits_(logits), inicio_(inicio), fim_(fim),
          perfil_(std::move(perfil)), diagnosticoRota_(diagnosticoRota), reservaHC_(reservaHC), donoHCAtencao_(donoHCAtencao),
          donoPublicacaoHCAtencao_(donoPublicacaoHCAtencao),
          auxiliar_(tabela.constantes(), EOS, {processadorCPU, 64, std::chrono::nanoseconds(0), std::chrono::nanoseconds(0), false}, modoCPU),
          observarHOST_(observarHOST) {
        if (!arena || arena % 256 || bytesArena < bytes_arena_prefill_grande(maximo, contexto, blocosCabeca) ||
            !blocosMoE || !inicio || !fim)
            throw std::runtime_error("incomplete real reservation of the large prefill");
        if (bool(reservaHC_.publicacaoHCAtencao)!=bool(donoPublicacaoHCAtencao_) ||
            (donoPublicacaoHCAtencao_ && donoPublicacaoHCAtencao_->donoAtencao!=donoHCAtencao_))
            throw std::runtime_error("executor535 without destino5024bytes subordinate to the same pai516");
        if (bool(reservaHC_.controleHCAtencao)!=bool(donoHCAtencao_))
            throw std::runtime_error("executor516 without a matching external ownerHOST");
        if (!reservaHC_.controle) moe_grande::conferir_vista_HC(reservaHC_,diagnosticoRota_,0);
        else if (!perfil_ || maximo_ != moe_grande::TOKENS_MAXIMOS_HC_MOE ||
            diagnosticoRota_ != &reservaHC_.controle->rotas)
            throw std::runtime_error("HC reservation requires its own control, a strong profile and capacidade2048");
    }

    /** Retém os pais antes de destruir membros do executor comHIPpendente.
     * @return void somente sem fonte/leitor516 pendente
     * @throws Nenhuma; gatefatal conserva o Host externo e todos os pais.
     * @llmdoc Não libera o owner emprestado, chamaHIP ou presume fence doSO. */
    ~ExecutorPrefillGrandeHIP() override {
        if (logitsAmostragem_) {
            (void)hipFree(logitsAmostragem_);
            logitsAmostragem_ = nullptr;
        }
        if (donoHCAtencao_) donoHCAtencao_->reter_se_pendente();
    }

    /** @copydoc ExecutorPrefillGrandeServe::definir_amostragem */
    void definir_amostragem(const megakernel::amostragem::ConfigAmostragemReq& cfg) noexcept override {
        campoLogprobs_.clear();
        amostragem_ = cfg;
    }

    /** @copydoc ExecutorPrefillGrandeServe::campo_logprobs */
    const std::string& campo_logprobs() const noexcept override { return campoLogprobs_; }

    /**
     * Registra o plug E3 antes do primeiro bloco externo.
     * @param plug ponteiro não possuído cuja vida é maior que a deste executor
     * @return void
     * @throws std::runtime_error tentativa de substituir plug registrado
     * @llmdoc O dono HOST conserva coordenador/contexto; nulo declara o caminho GPU.
     */
    void registrar_plug_E3(prefill_grande::npu::PlugPrefillE3* plug) {
        if(plugE3_) throw std::runtime_error("prefill E3 plug already registered");
        plugE3_=plug;
    }

    /**
     * Liga os carimbos da abertura com recursos reservados antes do Engram.
     * @param evento marcador temporizado próprio, já criado
     * @param carimbosHOST vista HOST de PALAVRAS_CARIMBO_GPU palavras U64 fixadas, mapeadas e coerentes
     * @param carimbosDispositivo vista de dispositivo das mesmas palavras
     * @param nsPorTiqueGPU ns por tique do relógio de parede da GPU (1e6 / hipDeviceAttributeWallClockRate)
     * @return void
     * @throws std::runtime_error recurso ausente, frequência inválida, carimbos já ligados ou linha não publicável
     * @llmdoc Sem esta chamada os carimbos ficam desligados: o lote e o serve MTP só a fazem com prefill_carimbos_gpu
     *   ou perfil_prefill ligado, e o serve M1 simples nunca. Não aloca nada. Publica no stderr a linha
     *   `serve carimbos_abertura ligados=sim` com o custo por bloco (a reserva só declara os recursos).
     */
    void configurar_carimbos(hipEvent_t evento, unsigned long long* carimbosHOST,
                             unsigned long long* carimbosDispositivo, double nsPorTiqueGPU) {
        if (carimbosHOST_ || !evento || !carimbosHOST || !carimbosDispositivo || !(nsPorTiqueGPU > 0.0))
            throw std::runtime_error("opening stamps without reserved resources or already bound");
        eventoCarimbo_ = evento; carimbosHOST_ = carimbosHOST; carimbosDispositivo_ = carimbosDispositivo;
        nsPorTiqueGPU_ = nsPorTiqueGPU;
        if (std::fprintf(stderr, "serve stamps_opening on=yes kernels_per_block=1+%u (first bloco +1) send_without_wait_first_block=2\n",
                         RODADAS_CALIBRACAO_CARIMBO) < 0)
            throw std::runtime_error("opening stamps line cannot be published");
    }

    /**
     * Carimba a chegada de uma linha `bloco` lida pelo condutor de texto.
     * @param primeiroBloco linha do primeiro bloco da requisição (GPU ociosa desde a requisição anterior)
     * @return void
     * @throws std::runtime_error lançamento ou envio recusado
     * @llmdoc Sempre guarda o instante HOST. No primeiro bloco também enfileira o carimbo GPU da chegada no fluxo
     *   nulo e o envia sem espera (enviar_fluxo_sem_espera): a GPU começa a sair do ocioso enquanto o HOST abre a
     *   requisição. Nos blocos seguintes não lança nada (a GPU ainda pode ter trabalho do bloco anterior). Sem
     *   carimbos ligados não faz nada.
     */
    void carimbar_chegada_linha(bool primeiroBloco) {
        if (!carimbosHOST_) return;
        chegadaLinhaNs_ = instante_HOST_ns();
        linhaCarimbadaGPU_ = false;
        if (!primeiroBloco) return;
        lancar_carimbo_GPU(CARIMBO_GPU_LINHA);
        prefill_denso::enviar_fluxo_sem_espera(nullptr);
        linhaCarimbadaGPU_ = true;
    }

    /**
     * Liga a cópia dos tokens a partir de uma área HOST fixada.
     * @param area palavras I64 fixadas por hipHostMalloc antes do Engram, possuídas pelo dono da reserva
     * @param capacidade tokens que cabem na área, pelo menos a capacidade do executor
     * @return void
     * @throws std::runtime_error área ausente, pequena demais ou já ligada
     * @llmdoc Não aloca. O executar repassa a área a ConfiguracaoPrefill::tokensFixados; o nativo copia o pedido
     *   para ela e faz o H2D dela, sem a espera do fluxo que a origem paginável impõe.
     */
    void configurar_tokens_fixados(int64_t* area, uint32_t capacidade) {
        if (tokensFixados_ || !area || capacidade < this->capacidade())
            throw std::runtime_error("pinned token area missing, smaller than the reservation or already bound");
        tokensFixados_ = area; capacidadeTokensFixados_ = capacidade;
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::agendar_zeragem_abertura
     * @param zeragem função do laço que enfileira a zeragem dos estados da requisição no fluxo nulo
     * @return void
     * @throws std::runtime_error função vazia ou outra zeragem ainda agendada
     * @llmdoc Guarda a função para o próximo executar, que a passa ao nativo pela ConfiguracaoPrefill::zeragemAdiada.
     */
    void agendar_zeragem_abertura(std::function<void()> zeragem) override {
        if (!zeragem || zeragemAgendada_)
            throw std::runtime_error("opening zeroing empty or already scheduled in the large prefill");
        zeragemAgendada_ = std::move(zeragem);
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::definir_multimodal
     * @llmdoc Só guarda o ponteiro; o executar o confere contra a chamada (chamada_usa_multimodal) antes de qualquer
     *   trabalho e o passa ao nativo pela ConfiguracaoPrefill::multimodal.
     */
    void definir_multimodal(const prefill_grande::EntradaMultimodalPrefill* multimodal) override {
        multimodal_ = multimodal;
    }

    /**
     * Registra o buffer device BF16 `[<= 2048, 5*H]` para capturar os 5 taps HC da cauda do prefill para o DFlash2.
     *
     * @param taps_prefill_dev ponteiro device alocado pelo `ExecutorDFlash2HIP` (`nullptr` desliga)
     * @return void
     * @llmdoc Zero custo quando `nullptr`; ativo apenas na vaga 0 quando `dflash2_pesos` é fornecido.
     */
    void configurar_taps_dflash2(uint16_t* taps_prefill_dev) noexcept {
        tapsDFlash2Prefill_ = taps_prefill_dev;
    }

    /**
     * Vincula o overlay opcional de escalas comprimidas Delta-E8M0 (e atualiza o cache de ligação se já preparado).
     *
     * @param overlay ponteiro estável da sessão (`nullptr` desativa)
     * @return void
     * @llmdoc Chamado na inicialização da sessão quando `mxfp4_delta_e8m0=sim`. Se `ligacaoReaproveitada_` já estiver
     *   ativa, aplica imediatamente o overlay ao modelo cacheado e atualiza a chave `cacheLigacao_.deltaE8M0`.
     */
    void configurar_delta_e8m0(const OverlayDeltaE8M0Prefill* overlay) {
        deltaE8M0_ = overlay;
        if (ligacaoReaproveitada_ && cacheLigacao_.valida && overlay) {
            aplicar_overlay_delta_e8m0_prefill(cacheLigacao_.ligacao.modelo, *overlay);
            cacheLigacao_.deltaE8M0 = overlay;
        } else if (ligacaoReaproveitada_) {
            cacheLigacao_.valida = false;
        }
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::copiar_residuo_sem_espera
     * @param destino banco GPU próprio do chamador, fora da arena
     * @param bytes linhas·10240·4 do resíduo cedido
     * @return void
     * @throws std::runtime_error resíduo ausente, tamanho divergente, destino na arena ou HIP recusado
     * @llmdoc Mesma cópia D2D de copiar_residuo no fluxo nulo, sem hipStreamSynchronize. A ordem FIFO do fluxo nulo
     *   põe a cópia antes de toda escrita do bloco seguinte na arena (os fluxos E3 só começam depois do evento de
     *   entrada, gravado depois dela no fluxo nulo), e o leitor do banco, o draft estacionado, só roda depois da
     *   cerca do executar seguinte.
     */
    void copiar_residuo_sem_espera(uint64_t destino, uint64_t bytes) override {
        if (!destino || !linhas_ || !ciclo_.residuoPendente ||
            bytes != uint64_t(linhas_) * dimensoes_modelo::HC_LARGURA * sizeof(float))
            throw std::runtime_error("prefill residual copy without a handed-over residual or with a mismatched size");
        if (destino < arena_ + bytesArena_ && arena_ < destino + bytes)
            throw std::runtime_error("copied residual bank overlaps the prefill arena");
        moe_grande::exigir_HIP(hipMemcpyAsync(reinterpret_cast<void*>(destino), resultado_.residuoHC, size_t(bytes),
                                              hipMemcpyDeviceToDevice, nullptr));
    }

    /**
     * Configura o total de páginas físicas e o formato (BF16/FP8) do pool compartilhado QSA (Fases 3/4).
     * @param totalPaginas quantidade de páginas físicas no pool compartilhado (0 = legado por vaga)
     * @param kvFp8 verdadeiro quando o modo opt-in `kv_cache=fp8` (OCP FP8 E4M3FN) está ativo
     * @return void
     * @throws std::invalid_argument se `kvFp8` for verdadeiro com `totalPaginas == 0`
     * @throws std::runtime_error se chamado após `preparar_ligacao_reaproveitada` ou com a sessão ocupada/invalidada
     * @llmdoc Chamado na subida de `servir_lote_justaposto` antes de `preparar_ligacao_reaproveitada`.
     */
    void configurar_pool_paginas_qsa(uint32_t totalPaginas, bool kvFp8 = false) {
        if (kvFp8 && totalPaginas == 0u)
            throw std::invalid_argument("configurar_pool_paginas_qsa: kv_cache=fp8 requires totalPaginas > 0");
        if (ligacaoReaproveitada_ || ciclo_.invalidada || ciclo_.controlesPendentes || ciclo_.residuoPendente)
            throw std::runtime_error("configurar_pool_paginas_qsa must be called before preparar_ligacao_reaproveitada");
        paginasPoolQSA_ = totalPaginas;
        kvCacheFp8_ = kvFp8;
    }

    /**
     * Configura frequências e fator de atenção YaRN opt-in nas camadas QSA do prefill grande.
     * @param freqDev ponteiro GPU para 32 floats YaRN (`nullptr` mantém frequências nativas)
     * @param mscale fator `mscale` em cos/sin rotacionados (`1.0f` mantém caminho nativo `δ = 0`)
     * @return void
     */
    void configurar_yarn(const float* freqDev, float mscale) noexcept {
        yarnFreqDev_ = freqDev;
        yarnMscale_ = mscale;
        if (ligacaoReaproveitada_ && cacheLigacao_.valida) {
            aplicar_yarn_prefill(cacheLigacao_.ligacao.modelo, yarnFreqDev_, yarnMscale_);
        }
    }

    /**
     * Liga a ligação reaproveitada (prefill_ligacao=reaproveitada) e já faz a ligação estática, fora do TTFT.
     * @param controles controles com a forma dos da sessão (mesmos buffers `.gdn.controle` e o CAP do programa);
     *   seus valores não são guardados, porque cada bloco refaz os controles a partir dos controles vivos
     * @param paginas tabela de páginas que o laço passará aos blocos (identidade do contexto máximo)
     * @return void
     * @throws std::runtime_error opção já ligada, sessão do prefill ocupada ou os de ligar_com_cache_prefill_grande
     * @llmdoc Chamada na carga, antes do pronto e antes do primeiro bloco: a ligação completa (pesos, 277 estados,
     *   isolamento, inventário e conferência contra a arena), que media 4,2 a 11,5 ms por bloco na fase
     *   ligacao_admissao da tomada 1131, sai das fronteiras entre blocos. Nenhuma API HIP, leitura de dispositivo
     *   ou lançamento. Cada executar passa o cache a executar_prefill_ligado, que reaproveita a ligação se Plano,
     *   formas, capacidade, páginas e arena forem os mesmos, e religa por inteiro se não forem. Sem esta chamada o
     *   executor liga cada bloco por inteiro, como antes. A linha `prefill_grande ligacao=reaproveitada` registra
     *   a parede da preparação.
     */
    void preparar_ligacao_reaproveitada(ControlesGDN& controles, const std::vector<int32_t>& paginas) {
        if (ligacaoReaproveitada_ || ciclo_.invalidada || ciclo_.controlesPendentes || ciclo_.residuoPendente)
            throw std::runtime_error("reused binding already bound or prefill session busy");
        const std::vector<ProgramaPrefillCompartilhado> programas{{ligacoes_, enderecos_, controles}};
        const auto inicio = std::chrono::steady_clock::now();
        LigacaoPrefillGrande ligacao;
        if (ligar_com_cache_prefill_grande(ligacao, cacheLigacao_, plano_, programas, contexto_, paginas,
                                           arena_, bytesArena_, deltaE8M0_, paginasPoolQSA_, kvCacheFp8_))
            throw std::runtime_error("reused binding prepared over an already filled cache");
        ligacaoReaproveitada_ = true;
        std::fprintf(stderr, "prefill_grande binding=reused prepared=yes states=%zu pages=%zu wall_ms=%.6f\n",
            ligacao.estados.size(), paginas.size(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - inicio).count());
    }

    /**
     * Liga a rota M8B: linhas maiores que o bloco legado vão ao executar_prefill_M8B.
     * @param maximoM8B maior prefixo do prefill grande aceito numa linha, acima do bloco legado
     * @return void
     * @throws std::runtime_error rota já ligada, bloco legado diferente de 2048, prefixo fora do contexto, arena
     *   menor que a do contrato M8B ou diagnóstico que o M8B recusa já configurado
     * @llmdoc Chamada na carga, antes do primeiro bloco e antes de configurar_tokens_fixados (a área fixada passa a
     *   precisar de capacidade() tokens). Perfil, diagnóstico de rota e controles HC ficam no executor de hoje: o
     *   contrato M8B os recusa, e aqui a recusa vem antes de qualquer bloco.
     */
    void configurar_M8B(uint32_t maximoM8B) {
        if (maximoM8B_ || maximo_ != 2048 || maximoM8B <= maximo_ || maximoM8B > contexto_ || tokensFixados_ ||
            bytesArena_ < bytes_arena_prefill_com_M8B(maximo_, maximoM8B, contexto_, blocosCabeca_))
            throw std::runtime_error("M8B route repeated, without a legacy 2048 block, outside the context or with a smaller arena");
        if (perfil_ || diagnosticoRota_ || reservaHC_.controle || donoHCAtencao_ || donoPublicacaoHCAtencao_)
            throw std::runtime_error("M8B route does not accept profiling, route diagnostics or HC controls");
        maximoM8B_ = maximoM8B;
        std::fprintf(stderr, "prefill_grande M8B on max=%u block_legacy=%u arena_bytes=%llu\n",
                     maximoM8B_, maximo_, (unsigned long long)bytesArena_);
    }

    /**
     * Confere uma linha acima do bloco legado: a parte M8B e o resto que vai ao bloco legado.
     * @param linhas tokens da linha (prefixo do prefill grande) ou da chamada M8B
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::runtime_error linha acima do prefixo reservado, fora do contexto ou com partição inválida
     * @throws std::exception sequência de sub-blocos fora do plano NPU declarado
     * @llmdoc particionar_prefill_M8B decide a partição (seção 2 do contrato). Com parte M8B acima de 2048, o plug
     *   confere de uma vez os sub-blocos de 2048 que o executor nativo vai ceder; com parte de 2048 (prefixo de 2049
     *   a 2112), ela é um bloco legado e passa pela validação de hoje. O resto, até 64 tokens, nunca usa a NPU.
     */
    void validar_linha_M8B(uint32_t linhas, int64_t posicao) const {
        if (linhas > maximoM8B_ || posicao < 0 || posicao >= contexto_ || int64_t(linhas) > int64_t(contexto_) - posicao)
            throw std::runtime_error("prefill M8B: line above the reserved prefix or the context");
        const auto particao = prefill_grande::particionar_prefill_M8B(linhas);
        if (particao.tokens + particao.resto != linhas || particao.tokens < 2048 || particao.resto > maximo_ ||
            particao.subblocos != (particao.tokens + 2047) / 2048)
            throw std::runtime_error("prefill M8B: prefix partition outside the contract");
        if (particao.tokens == 2048) validar_forma(2048, posicao);
        else if (plugE3_) plugE3_->validar_sequencia_M8B(particao.tokens / 2048, posicao);
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::capacidade
     * @return uint32_t bloco legado ou, com a rota M8B, o maior prefixo aceito numa linha
     * @llmdoc Capacidade já reservada.
     */
    uint32_t capacidade() const noexcept override {
        if (maximoM8B_) return maximoM8B_;
        return maximo_;
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::linhas_primeira_chamada
     * @param linhas tokens da linha já validada
     * @return uint32_t tokens da primeira chamada de executar; o resto da linha vai na chamada seguinte
     * @llmdoc Sem a rota M8B, a linha inteira é uma chamada. Com ela, uma linha acima do bloco legado começa pela
     *   parte M8B de particionar_prefill_M8B.
     */
    uint32_t linhas_primeira_chamada(uint32_t linhas) const override {
        if (maximoM8B_ && linhas > maximo_) return prefill_grande::particionar_prefill_M8B(linhas).tokens;
        return linhas;
    }

    /**
     * Confere o bloco real antes da abertura ou avanço da requisição no laço.
     * @param linhas M real do protocolo
     * @param posicao primeira posição absoluta
     * @return void
     * @throws std::runtime_error forma ou contexto fora da reserva
     * @throws std::exception forma não admitida pelo plug NPU declarado
     * @llmdoc Só metadados; sem plug conserva as formas GPU existentes. Não
     *   prepara Engram, não aloca BOs e não altera controles ou estado do ciclo.
     *   Com a rota M8B, linhas acima do bloco legado vão a validar_linha_M8B.
     */
    void validar_forma(uint32_t linhas, int64_t posicao) const override {
        if (maximoM8B_ && linhas > maximo_) {
            validar_linha_M8B(linhas, posicao);
            return;
        }
        if (!linhas || linhas > maximo_ || posicao < 0 || posicao >= contexto_ ||
            int64_t(linhas) > int64_t(contexto_) - posicao)
            throw std::runtime_error("large prefill: shape outside the reservation or the context");
        if (usa_NPU(linhas)) plugE3_->validar_forma(linhas, posicao);
    }

    /**
     * Diz se o bloco pertence ao plano NPU declarado.
     * @param linhas M real do bloco
     * @return bool verdadeiro só com plug registrado e bloco M2048
     * @llmdoc O plano E3 cobre apenas blocos M2048 do prefixo; a cauda parcial
     *   segue a rota externa só na GPU.
     */
    bool usa_NPU(uint32_t linhas) const noexcept { return plugE3_ && linhas == 2048; }

    /**
     * Configura a seleção diagnóstica sem tocar a GPU.
     * @param diretorio base exclusiva desta rota
     * @param lista nomes ou padrões do manifesto, inclusive global.logits
     * @param de posição inicial
     * @param ate posição final, negativo sem teto adicional
     * @return void
     * @throws std::runtime_error seleção incompatível ou destino ocupado
     * @llmdoc Recusa temporários por camada que esta rota reutiliza; não apresenta
     *   memória sobrescrita como snapshot de uma camada anterior.
     */
    void configurar_despejo(const std::string& diretorio, const std::string& lista, int32_t de, int32_t ate) {
        if (std::filesystem::exists(diretorio)) throw std::runtime_error("prefill diagnostic destination already exists");
        diretorio_ = diretorio; de_ = de; ate_ = ate;
        size_t inicio = 0;
        while (inicio <= lista.size()) {
            const size_t fim = std::min(lista.find(',', inicio), lista.size());
            const auto item = lista.substr(inicio, fim - inicio); inicio = fim + 1;
            if (item.empty()) continue;
            const auto asterisco = item.find('*');
            const auto antes = item.substr(0, asterisco);
            const auto depois = asterisco == std::string::npos ? std::string() : item.substr(asterisco + 1);
            bool achou = false;
            for (const auto& l : ligacoes_) {
                const bool casa = asterisco == std::string::npos ? l.nome == item :
                    l.nome.size() >= antes.size() + depois.size() && l.nome.compare(0, antes.size(), antes) == 0 && termina_com(l.nome, depois);
                if (!casa || l.categoria == "peso") continue;
                if (l.nome == "global.logits") { despejarLogits_ = true; achou = true; }
                else if (l.categoria == "estado") {
                    if (std::find(estadosDespejo_.begin(), estadosDespejo_.end(), &l) == estadosDespejo_.end()) estadosDespejo_.push_back(&l);
                    achou = true;
                } else throw std::runtime_error("large prefill does not retain this temporary for dumping: " + l.nome);
            }
            if (!achou) throw std::runtime_error("no prefill diagnostic bank matches " + item);
        }
        if (despejarLogits_ && !logits_) throw std::runtime_error("logits bank not reserved before Engram");
        std::filesystem::create_directories(diretorio_);
    }

    /**
     * Liga o despejo do resíduo final de cada chamada do prefill grande (despejo_residuo_prefill=<dir>).
     * @param diretorio raiz nova, exclusiva da rodada
     * @return void
     * @throws std::runtime_error diretório vazio, já existente ou opção já ligada
     * @llmdoc Diagnóstico da prova de bits: cada executar grava o resíduo das suas linhas (bloco da B3, M8B ou resto).
     *   Não aloca memória de dispositivo; desligado por padrão.
     */
    void configurar_despejo_residuo(const std::string& diretorio) {
        if (diretorio.empty() || !diretorioResiduo_.empty() || std::filesystem::exists(diretorio))
            throw std::runtime_error("despejo_residuo_prefill empty, repeated or with an existing destination");
        std::filesystem::create_directories(diretorio);
        diretorioResiduo_ = diretorio;
    }

    /** Seleciona o último bloco do caso funcional sem alocar ou mudar sua rota.
     * @param tokensPrompt total congelado do caso ativo
     * @return void
     * @throws std::runtime_error seleção/reserva ausente, total inválido ou resíduo pendente
     * @llmdoc Reusa banco F32[248320] reservado antes do Engram e diretório porreq.
     *   Não materializa logits dos blocos intermediários nem altera o padrão sem dumps. */
    void selecionar_logits_finais_lote(uint32_t tokensPrompt) {
        if(!despejarLogits_ || !logits_ || diretorio_.empty() || !estadosDespejo_.empty() ||
           ciclo_.invalidada || ciclo_.residuoPendente || ciclo_.controlesPendentes ||
           (tokensPrompt!=4096 && tokensPrompt!=8192 && tokensPrompt!=16384 && tokensPrompt!=32768))
            throw std::runtime_error("batch logits selection without a valid reservation/shape or an available cycle");
        de_=ate_=int32_t(tokensPrompt)-1;
        logitsLoteSeletivos_=true;
    }

    /**
     * Começa o Engram do próximo bloco da requisição antes do draft-prefill pendente do bloco anterior.
     * @param tokens tokens completos do próximo bloco, já conferidos pelo condutor
     * @param posicao primeira posição absoluta do próximo bloco
     * @return void
     * @throws std::runtime_error sem bloco anterior concluído, ciclo inválido, antecipação já pendente,
     *   posição fora da ordem, forma fora da reserva, hash ou leitura recusados
     * @llmdoc Submete o hash ao auxiliar F9, consome-o e dispara a leitura das
     *   linhas das faltas (iniciar_linhas_engram_prefill) numa thread auxiliar, sem
     *   GPU e sem tocar a arena: o resíduo do bloco anterior continua cedido ao
     *   draft-prefill, que não lê o nível quente. A identidade (requisição, posição,
     *   contexto n-gram) é a publicada pelo último bloco concluído; o executar
     *   seguinte confere tokens e identidade e recusa outro bloco. A leitura das
     *   linhas (prefetch e cópia em fatias paralelas, TabelaPLE::ler_linhas) começa
     *   antes do estacionamento (ou do draft-prefill, sem banco livre) do bloco
     *   anterior e corre junto da camada 0, em vez de começar só no executar.
     *   O diretório do nível quente não muda até o efetivar do próximo
     *   bloco, então faltas, slots e bytes publicados são os mesmos. Falha drena o
     *   auxiliar e invalida a sessão, sem repetição.
     *   Rota M8B em pedaços (linha acima do bloco legado, até capacidade()): antecipa só o sub-bloco 0 (os 2048
     *   primeiros tokens), o mesmo pedido Engram que o executar monta para a chamada M8B (seção 6 do contrato M8B);
     *   os sub-blocos seguintes continuam preparados pelo executor nativo. Linha de 2049 a 2112 tokens começa por
     *   uma chamada legada de 2048, e o pedido antecipado é o mesmo.
     */
    void antecipar_engram_bloco_seguinte(const std::vector<int64_t>& tokens, int32_t posicao) {
        if (!seguinte_ || engramAntecipado_ || ciclo_.invalidada)
            throw std::runtime_error("Engram prefetch without a completed previous block or already pending");
        if (tokens.empty() || tokens.size() > capacidade() || posicao != seguinte_->posicao)
            throw std::runtime_error("Engram prefetch outside the reservation or the large prefill order");
        validar_forma(uint32_t(tokens.size()), posicao);
        const size_t linhasPedido = tokens.size() > maximo_ ? size_t(2048) : tokens.size();
        const soma_cpu::PedidoAntecipacaoNgram pedido{seguinte_->requisicao, posicao, uint32_t(linhasPedido),
                                                      std::vector<int64_t>(tokens.begin(), tokens.begin() + linhasPedido),
                                                      seguinte_->contexto};
        antecipar_engram_prefill(auxiliar_, pedido, contexto_);
        try {
            engramAntecipado_ = std::make_unique<PreparoEngramPrefillGrande>(
                iniciar_linhas_engram_prefill(auxiliar_, pedido, contexto_, tabela_, quente_));
        } catch (...) {
            ciclo_.erroOriginal = std::current_exception();
            drenar_antecipacao_na_falha(auxiliar_, ciclo_);
            ciclo_.invalidada = true;
            std::rethrow_exception(ciclo_.erroOriginal);
        }
    }

    /**
     * Executa um bloco admitido, sem repetição automática.
     * @copydoc ExecutorPrefillGrandeServe::executar
     * @param requisicao identidade externa real do bloco
     * @param tokens sequência completa de tokens do pedido
     * @param posicao primeira posição absoluta
     * @param controles controles compartilhados com o decode
     * @param paginas tabela física de páginas QSA
     * @param contexto contexto causal atualizado somente após sucesso
     * @param proxima posição posterior publicada somente após sucesso
     * @return ResultadoBlocoPrefillGrandeServe argmax, resíduo retido e linhas reais
     * @throws std::exception admissão, antecipação, HIP, latch ou publicação recusados
     * @llmdoc A guarda lexical antecede qualquer registro da faixa prévia. Essa
     *   faixa fica dentro do try e antes de programas, relógio HOST e antecipação
     *   Engram; os outros modos não registram nada nessa chamada. As cercas e a
     *   retenção dos destinos HOST permanecem as mesmas até o recibo normal MoE.
     *   Com perfil (todo modo instrumentado, inclusive HC_camada3) a janela QSA volta
     *   a JANELA_QSA_INSTRUMENTADA, a dos mapas de subetapas e das observações; sem
     *   perfil vale JANELA_QSA_PRODUCAO. A janela não muda bits da saída.
     *   Produtores QSA resolve K/V BF16 de estado e tabela I32 de entrada pelos
     *   nomes únicos e bytes reais do manifesto, sem inferir capacidade do contexto.
     *   A validação é somente de metadados; não lê tabelas diagnósticas fora p0.
     *   Um preparo de antecipar_engram_bloco_seguinte é assumido no início (falha
     *   o descarta esperando a thread de linhas) e substitui a submissão do hash;
     *   o executor nativo o confere contra este pedido. O sucesso fixa a identidade
     *   do bloco seguinte para a próxima antecipação. Com carimbos ligados, um carimbo
     *   GPU e um marcador antecedem o relógio HOST (no primeiro bloco, com envio sem
     *   espera do lote já enfileirado) e, depois da linha `prefill_grande rota`, a
     *   linha `carimbos_abertura` decompõe parede − intervalo_GPU em frente e cauda.
     *   Opções desligadas por padrão: com área fixada, os tokens saem dela; com o início antecipado das linhas
     *   Engram, o bloco sem antecipação começa a leitura antes da ligação; com zeragem agendada pelo laço, a função
     *   vai ao nativo e precisa ter sido consumida na camada 0, senão o retorno normal vira logic_error.
     *   Rota M8B (chamada acima do bloco legado, só com o seletor e configurar_M8B): a chamada tem de ser a parte M8B
     *   inteira da partição; o HOST não chama iniciar_bloco, passa o plug ao nativo (que vincula cada sub-bloco de
     *   2048) e escreve a linha `prefill_grande M8B` com os sub-blocos. As linhas de tempo saem uma vez por chamada.
     *   FALHA-E3-DPU: no catch, antes de qualquer retenção (que pode não voltar), relatar_falha_bloco publica a causa
     *   com o carimbo de parede e, com a observação HOST ligada, os registros perfil_HOST_E3 do bloco até a falha.
     *   O lote justaposto da B4 usa este mesmo executar (um executor por vaga, observação HOST ligada).
     */
    ResultadoBlocoPrefillGrandeServe executar(uint64_t requisicao, const std::vector<int64_t>& tokens,
        int32_t posicao, ControlesGDN& controles, const std::vector<int32_t>& paginas,
        std::array<int64_t, 2>& contexto, int32_t& proxima, bool pularCabeca = false) override {
        const std::unique_ptr<PreparoEngramPrefillGrande> antecipado = std::move(engramAntecipado_);
        seguinte_.reset();
        if (tokens.empty() || tokens.size() > capacidade() || posicao != proxima)
            throw std::runtime_error("block outside the reservation or the large prefill order");
        validar_forma(uint32_t(tokens.size()), posicao);
        (void)prefill_grande::chamada_usa_multimodal(multimodal_, posicao, tokens.size());
        // Rota M8B: chamada acima do bloco legado, exatamente a parte M8B da partição (o resto vem noutra chamada).
        const bool M8B = tokens.size() > maximo_;
        if (M8B && linhas_primeira_chamada(uint32_t(tokens.size())) != tokens.size())
            throw std::runtime_error("M8B call with a remainder: the loop must split the line before executing");
        const bool comNPU = usa_NPU(uint32_t(tokens.size()));
        if (comNPU || (M8B && plugE3_)) {
            if (ciclo_.invalidada || ciclo_.residuoPendente)
                throw std::runtime_error("E3 block with an invalid cycle or a previous residual still handed over");
            // No M8B o executor nativo vincula cada sub-bloco de 2048 ao plug antes da camada 0 dele.
            if (comNPU) plugE3_->iniciar_bloco(requisicao, uint32_t(tokens.size()), posicao);
        }
        soma_cpu::PedidoAntecipacaoNgram pedido{requisicao, posicao, uint32_t(tokens.size()), tokens, contexto};
        auto configuracao = configurar_bloco_prefill_grande(pedido.quantidade, contexto_, blocosMoE_, blocosCabeca_);
        if (perfil_) configuracao.janela = prefill_recorrencias::JANELA_QSA_INSTRUMENTADA;
        const int64_t posicaoFinal=int64_t(posicao)+int64_t(tokens.size())-1;
        const bool materializarLogits=despejarLogits_ && (!logitsLoteSeletivos_ || posicaoFinal==de_);
        configuracao.logitsDiagnostico = materializarLogits ? logits_ : nullptr;
        configuracao.pularCabeca = pularCabeca && !materializarLogits;
        campoLogprobs_.clear();
        const bool pedirLogprobs = !configuracao.pularCabeca && amostragem_.logprobs > 0u;
        if (!configuracao.pularCabeca && (amostragem_.ativa() || pedirLogprobs)) {
            if (!logits_ && !logitsAmostragem_) {
                const size_t bytesLogits = size_t(dimensoes_modelo::VOCABULARIO) * sizeof(float);
                if (hipMalloc(reinterpret_cast<void**>(&logitsAmostragem_), bytesLogits) != hipSuccess || !logitsAmostragem_) {
                    logitsAmostragem_ = nullptr;
                    throw std::runtime_error("ExecutorPrefillGrandeHIP: hipMalloc failed for sampling logits buffer");
                }
            }
            configuracao.amostragem = megakernel::amostragem::montar_param_amostragem(amostragem_, uint64_t(posicaoFinal));
            configuracao.logitsAmostragem = logits_ ? logits_ : logitsAmostragem_;
            // Logprobs: o banco opcional dos logits da última linha é gravado mesmo no greedy e lido depois da cerca.
            if (pedirLogprobs) configuracao.logitsDiagnostico = configuracao.logitsAmostragem;
        }
        configuracao.inicioMedicao = inicio_; configuracao.fimMedicao = fim_;
        configuracao.npu = (comNPU || M8B) ? plugE3_ : nullptr;
        configuracao.perfil = perfil_.get();
        configuracao.diagnosticoRota = diagnosticoRota_;
        configuracao.donoHCAtencao = donoHCAtencao_;
        configuracao.donoPublicacaoHCAtencao = donoPublicacaoHCAtencao_;
        configuracao.multimodal = multimodal_;
        configuracao.paginasPoolQSA = paginasPoolQSA_;
        configuracao.kvCacheFp8 = kvCacheFp8_;
        if (reservaHC_.controle) {
            if (chamadasHC_ == UINT64_MAX || ciclo_.invalidada || ciclo_.residuoPendente || ciclo_.controlesPendentes)
                throw std::runtime_error("HC identity exhausted or previous cycle still unavailable");
            configuracao.diagnosticoHC = reservaHC_;
            configuracao.diagnosticoHC.identidade = {++chamadasHC_, requisicao, posicao,
                contexto[0], contexto[1], pedido.quantidade, moe_grande::CAMADA_HC_MOE};
            if (configuracao.diagnosticoHC.controleProdutoresQSA) {
                /** Resolve um vínculo único com capacidade física representável.
                 * @param nome identidade exata do manifesto alvo
                 * @param categoria categoria exigida de estado ou entrada
                 * @param tipo código contratado BF16 ou I32
                 * @param largura bytes por elemento do tipo contratado
                 * @return const Ligacao& vínculo validado, com endereço existente alinhado256
                 * @throws std::runtime_error nome ausente/repetido, tipo/categoria, bytes ou endereço inválidos
                 * @llmdoc Não usa contexto lógico nem fallback. Valida a multiplicação
                 *   larga antes de comparar bytes e a extensão antes de publicar ponteiros.
                 */
                const auto resolverCapacidadeQSA = [&](const char* nome, const char* categoria,
                    uint32_t tipo, uint64_t largura) -> const Ligacao& {
                    const Ligacao* encontrada = nullptr;
                    for (const auto& ligacao : ligacoes_) if (ligacao.nome == nome) {
                        if (encontrada) throw std::runtime_error(std::string("repeated QSA producers binding: ") + nome);
                        encontrada = &ligacao;
                    }
                    if (!encontrada) throw std::runtime_error(std::string("missing QSA producers binding: ") + nome);
                    const auto& ligacao = *encontrada;
                    if (ligacao.categoria != categoria || ligacao.tipo != tipo || !ligacao.elementos ||
                        ligacao.elementos > UINT64_MAX / largura || ligacao.bytes != ligacao.elementos * largura ||
                        !ligacao.bytes || ligacao.bytes > SIZE_MAX || ligacao.buffer >= enderecos_.size())
                        throw std::runtime_error(std::string("incompatible QSA producers physical capacity: ") + nome);
                    const uint64_t endereco = enderecos_[ligacao.buffer];
                    if (!endereco || endereco % 256 || ligacao.bytes > UINT64_MAX - endereco)
                        throw std::runtime_error(std::string("invalid QSA producers physical address: ") + nome);
                    return ligacao;
                };
                const auto& cacheK = resolverCapacidadeQSA("L03.self_attn.w8a16.k_cache", "estado", 2, sizeof(uint16_t));
                const auto& cacheV = resolverCapacidadeQSA("L03.self_attn.w8a16.v_cache", "estado", 2, sizeof(uint16_t));
                const auto& tabela = resolverCapacidadeQSA("global.qsa.tabela", "entrada", 4, sizeof(int32_t));
                configuracao.diagnosticoHC.capacidadesFisicasQSA = {
                    reinterpret_cast<const uint16_t*>(enderecos_[cacheK.buffer]),
                    reinterpret_cast<const uint16_t*>(enderecos_[cacheV.buffer]),
                    reinterpret_cast<const int32_t*>(enderecos_[tabela.buffer]),
                    cacheK.bytes, cacheV.bytes, tabela.bytes};
                if (configuracao.diagnosticoHC.controleHCAtencao) {
                    const auto& norma=resolverCapacidadeQSA("L03.hc_attn.norma_hc","peso",1,sizeof(float));
                    const auto& baixo=resolverCapacidadeQSA("L03.hc_attn.hc_down.escala","peso",1,sizeof(float));
                    const auto& cima=resolverCapacidadeQSA("L03.hc_attn.hc_up.escala","peso",1,sizeof(float));
                    if (norma.elementos!=dimensoes_modelo::HC_LARGURA || baixo.elementos!=dimensoes_modelo::HC_LINHAS_BAIXO ||
                        cima.elementos!=dimensoes_modelo::HC_LARGURA)
                        throw std::runtime_error("physical HC-attention 516 sources with a mismatched shape");
                    configuracao.diagnosticoHC.capacidadesPesosHCAtencao={
                        reinterpret_cast<const float*>(enderecos_[norma.buffer]),
                        reinterpret_cast<const float*>(enderecos_[baixo.buffer]),
                        reinterpret_cast<const float*>(enderecos_[cima.buffer]),norma.bytes,baixo.bytes,cima.bytes};
                }
            }
            moe_grande::conferir_vista_HC(configuracao.diagnosticoHC, diagnosticoRota_, pedido.quantidade);
            for (const auto& ligacao : ligacoes_) {
                if (ligacao.bytes > SIZE_MAX) throw std::runtime_error("binding exceeds the capacity representable in the HC bracket");
                moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC,
                    reinterpret_cast<const void*>(enderecos_.at(ligacao.buffer)), size_t(ligacao.bytes));
            }
        }
        if (donoHCAtencao_) {
            const auto contrato=prefill_recorrencias::montar_contrato_bloco(pedido.quantidade,uint32_t(posicao),
                contexto_,configuracao.janela,configuracao.partesAtencao,configuracao.tilesPorParte);
            std::unique_ptr<prefill_grande::PlanoMemoriaPorFases> fases;
            const auto plano=prefill_grande::planejar_memoria_executor(contrato,contexto_,blocosCabeca_,fases);
            if (fases) prefill_grande::conferir_arena_por_fases(*fases,arena_,bytesArena_);
            else prefill_grande::conferir_arena(plano,arena_,bytesArena_);
            moe_grande::conferir_disjuncao_HC(configuracao.diagnosticoHC,
                reinterpret_cast<const void*>(arena_),size_t(bytesArena_));
            if (configuracao.diagnosticoHC.identidade.tokens!=2048 || configuracao.janela!=64 ||
                configuracao.partesAtencao!=9 || configuracao.tilesPorParte!=16)
                throw std::runtime_error("pre-admission 516 outside the contracted shape");
            prefill_grande::conferir_fontes_HC_atencao(configuracao,plano,arena_);
            moe_grande::conferir_capacidades_produtores_QSA(configuracao.diagnosticoHC,
                {plano.bancos[uint32_t(prefill_grande::BancoPrefill::ENTRADA_DENSA)].bytes,
                 uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)*sizeof(float),
                 plano.bancos[uint32_t(prefill_grande::BancoPrefill::PROJECAO)].bytes,
                 prefill_grande::multiplicar_bytes(contrato.q,sizeof(uint16_t)),
                 prefill_grande::multiplicar_bytes(contrato.ids,sizeof(int32_t)),
                 prefill_grande::multiplicar_bytes(contrato.contagens,sizeof(int32_t)),
                 prefill_grande::multiplicar_bytes(contrato.parciais_o,sizeof(float)),
                 prefill_grande::multiplicar_bytes(contrato.parciais_ml,sizeof(float))});
        }
        if (perfil_) perfil_->iniciar(requisicao, posicao, pedido.quantidade, configuracao.fluxo);
        /**
         * Retém o pedido e os pais antes de desenrolar uma submissão sem cerca.
         * @param perfil dono não possuído, conservado pelo executor e pelo HOST
         * @return void somente sem pendência de conclusão
         * @llmdoc A guarda nasce depois do pedido e antes da antecipação assíncrona.
         *   Não destrói o perfil nem acrescenta cerca; vale também sem marcas HIP.
         */
        const auto reterPerfilPendente = [](prefill_grande::PerfilEtapasPrefill* perfil) {
            perfil->reter_se_pendente();
        };
        const std::unique_ptr<prefill_grande::PerfilEtapasPrefill, decltype(reterPerfilPendente)>
            fronteiraPerfil(perfil_.get(), reterPerfilPendente);
        /** Conserva o destino516 antes de destruir pedido ou pais em exceção.
         * @param dono ownerHOST externo e estável
         * @return void somente sem fonte/leitor pendente
         * @throws Nenhuma; callbackfatal não retorna com pendência.
         * @llmdoc Deleter não possui nem libera o owner. */
        const auto reterAtencao=[](moe_grande::DonoHOSTHCAtencao* dono) { dono->reter_se_pendente(); };
        const std::unique_ptr<moe_grande::DonoHOSTHCAtencao,decltype(reterAtencao)>
            fronteiraAtencao(donoHCAtencao_,reterAtencao);
        try {
        // FALHA-E3-DPU: a telemetria do bloco nasce antes dos iniciar dos donos HC (só metadados HOST, noexcept), para
        // uma falha deles sair no relatar_falha_bloco com a requisição e o bloco deste bloco, e não com os do anterior.
        if (observarHOST_) telemetriaHOST_.iniciar(requisicao, posicao, pedido.quantidade);
        if (donoHCAtencao_) donoHCAtencao_->iniciar(configuracao.diagnosticoHC.identidade,configuracao.fluxo);
        if (donoPublicacaoHCAtencao_) donoPublicacaoHCAtencao_->iniciar();
        prefill_grande::ContextoHOSTPrefill contextoMedicao(observarHOST_ ? &telemetriaHOST_ : nullptr);
        prefill_grande::medir_HOST_prefill("faixa_previa", [&] {
            if (perfil_) perfil_->registrar_faixa_previa();
        });
        const std::vector<ProgramaPrefillCompartilhado> programas{{ligacoes_, enderecos_, controles}};
        uint64_t carimboParedeNs = 0;
        if (carimbosHOST_) {
            // Carimbo GPU e marcador logo antes da parede; no primeiro bloco o lote (zeragem da abertura incluída)
            // vai à GPU agora, sem espera, em vez de só no primeiro envio do executor nativo.
            carimboParedeNs = instante_HOST_ns();
            lancar_carimbo_GPU(CARIMBO_GPU_PAREDE);
            moe_grande::exigir_HIP(hipEventRecord(eventoCarimbo_, nullptr));
            if (posicao == 0) prefill_denso::enviar_fluxo_sem_espera(nullptr);
        }
        const auto inicioHOST = std::chrono::steady_clock::now();
        LigacaoPrefillGrande ligacao;
        // Pedido do Engram preparado aqui: o bloco inteiro ou, no M8B, só o sub-bloco 0 (seção 6 do contrato: o nativo
        // prepara os sub-blocos seguintes na ordem da produção, com os mesmos slots e o mesmo LRU do nível quente).
        std::optional<soma_cpu::PedidoAntecipacaoNgram> subbloco0;
        if (M8B)
            subbloco0 = soma_cpu::PedidoAntecipacaoNgram{requisicao, posicao, 2048,
                std::vector<int64_t>(tokens.begin(), tokens.begin() + 2048), contexto};
        const soma_cpu::PedidoAntecipacaoNgram& pedidoEngram = subbloco0 ? *subbloco0 : pedido;
        if (!antecipado) {
            prefill_grande::medir_HOST_prefill("submissao_antecipacao", [&] {
                antecipar_engram_prefill(auxiliar_,pedidoEngram,contexto_);
            });
        }
        // Sem antecipação, as linhas Engram começam já antes da ligação e o nativo recebe o preparo pronto.
        std::unique_ptr<PreparoEngramPrefillGrande> inicioLocal;
        if (!antecipado) {
            try {
                inicioLocal = prefill_grande::medir_HOST_prefill("Engram_inicio_linhas_antes_ligacao", [&] {
                    return std::make_unique<PreparoEngramPrefillGrande>(
                        iniciar_linhas_engram_prefill(auxiliar_, pedidoEngram, contexto_, tabela_, quente_));
                });
            } catch (...) {
                ciclo_.erroOriginal = std::current_exception();
                drenar_antecipacao_na_falha(auxiliar_, ciclo_);
                ciclo_.invalidada = true;
                std::rethrow_exception(ciclo_.erroOriginal);
            }
        }
        PreparoEngramPrefillGrande* const preparo = antecipado ? antecipado.get() : inicioLocal.get();
        configuracao.antecipacaoSubmetida=!preparo;
        configuracao.engramAntecipado=preparo;
        configuracao.tokensFixados=tokensFixados_;
        configuracao.capacidadeTokensFixados=capacidadeTokensFixados_;
        configuracao.tapsDFlash2Prefill=tapsDFlash2Prefill_;
        // Opt-in prefill_zeragem=apos_entrada_camada0: o nativo executa esta função uma vez na camada 0; ela
        // enfileira a zeragem adiada e envia o lote sem espera, como o carimbo fazia com a zeragem no início.
        std::function<void()> zeragemBloco;
        if (zeragemAgendada_) {
            zeragemBloco = [zeragem = std::exchange(zeragemAgendada_, nullptr)] {
                zeragem();
                prefill_denso::enviar_fluxo_sem_espera(nullptr);
            };
            configuracao.zeragemAdiada = &zeragemBloco;
        }
        resultado_ = prefill_grande::medir_HOST_prefill("ligacao_e_execucao_nativa", [&] {
            return executar_prefill_ligado(plano_, programas, paginas, pedido, configuracao, auxiliar_,
                tabela_, quente_, arena_, bytesArena_, ciclo_, ligacao,
                ligacaoReaproveitada_ ? &cacheLigacao_ : nullptr, M8B, deltaE8M0_,
                yarnFreqDev_, yarnMscale_);
        });
        if (zeragemBloco)
            throw std::logic_error("deferred opening zeroing was not consumed by the native executor");
        // Falha antes de publicar os controles, para nada deste bloco entrar no prefixo guardado.
        if (!resultado_.cabecaPulada && (resultado_.cabeca.chave >= 0x7f800000 ||
                                         resultado_.cabeca.chave <= int32_t(0x807fffffu)))
            throw std::runtime_error("large prefill: non-finite logits at position " +
                                     std::to_string(posicao + int32_t(pedido.quantidade) - 1));
        uint64_t posterior = uint64_t(proxima);
        prefill_grande::medir_HOST_prefill("publicacao_controles", [&] {
            publicar_controles_prefill(ligacao, programas, pedido, resultado_, ciclo_, contexto, posterior);
        });
        if (pedirLogprobs) {
            std::vector<float> logitsHOST(static_cast<size_t>(dimensoes_modelo::VOCABULARIO));
            moe_grande::exigir_HIP(hipMemcpy(logitsHOST.data(), configuracao.logitsDiagnostico,
                                             logitsHOST.size() * sizeof(float), hipMemcpyDeviceToHost));
            campoLogprobs_ = montar_campo_logprobs(logitsHOST.data(), logitsHOST.size(),
                                                   int32_t(resultado_.cabeca.id), amostragem_.logprobs);
        }
        proxima = int32_t(posterior); linhas_ = pedido.quantidade;
        seguinte_ = BlocoSeguintePrefill{requisicao, proxima, contexto};
        float intervaloGPU = 0.0f;
        moe_grande::exigir_HIP(hipEventElapsedTime(&intervaloGPU, inicio_, fim_));
        const auto fimHOST = std::chrono::steady_clock::now();
        const double parede = std::chrono::duration<double, std::milli>(fimHOST - inicioHOST).count();
        const int32_t argmaxRetorno = resultado_.cabecaPulada ? -1 : int32_t(resultado_.cabeca.id);
        const int32_t chaveArgmaxLog = resultado_.cabecaPulada ? 0 : resultado_.cabeca.chave;
        std::fprintf(stderr, "prefill_grande route=static_external request=%llu position=%d tokens=%u argmax=%d wall_ms=%.6f interval_GPU_ms=%.6f ids=%zu CPU_hash_ns=%llu CPU_total_ns=%llu engram_rows=%s key_argmax=%d head_skipped=%s multimodal=%s\n",
            (unsigned long long)requisicao, posicao, linhas_, argmaxRetorno, parede, double(intervaloGPU),
            resultado_.engram.passo.ids.size(), (unsigned long long)resultado_.engram.telemetria.calculo_parede_ns,
            (unsigned long long)resultado_.engram.telemetria.total_parede_ns,
            antecipado ? "early" : inicioLocal ? "before_binding" : "in_block", chaveArgmaxLog,
            resultado_.cabecaPulada ? "yes" : "no",
            prefill_grande::chamada_usa_multimodal(multimodal_, posicao, linhas_) ? "yes" : "no");
        if (M8B) std::fprintf(stderr, "prefill_grande M8B position=%d tokens=%u subblocks=%u\n",
                              posicao, linhas_, (linhas_ + 2047) / 2048);
        std::fprintf(stderr, "prefill_grande engram_publication=stream mixer_final=last_tile fusions=all_blocks position=%d\n", posicao);
        const auto& CPU = resultado_.engram.telemetria;
        std::fprintf(stderr,"prefill_CPU modo=%s setup_owner_ns=%llu queue_ns=%llu send_ns=%llu start_compute_ns=%llu end_compute_ns=%llu input_consumption_ns=%llu wait_consumption_ns=%llu ready_on_consume=%u scope=CPU_without_proof_overlap_GPU\n",
            CPU.modo==soma_cpu::ModoCalculoNgram::SERIAL_CHAMADOR ? "serial" : "antecipado",
            (unsigned long long)CPU.preparo_dono_ns,(unsigned long long)CPU.fila_ns,
            (unsigned long long)CPU.envio_instante_ns,(unsigned long long)CPU.inicio_calculo_instante_ns,
            (unsigned long long)CPU.fim_calculo_instante_ns,(unsigned long long)CPU.entrada_consumo_instante_ns,
            (unsigned long long)CPU.espera_consumo_ns,CPU.pronto_ao_consumir?1u:0u);
        if (carimbosHOST_) {
            const auto emNs = [](std::chrono::steady_clock::time_point instante) {
                return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(instante.time_since_epoch()).count());
            };
            publicar_carimbos(requisicao, posicao, emNs(inicioHOST), emNs(fimHOST), carimboParedeNs, intervaloGPU);
        }
        prefill_grande::medir_HOST_prefill("despejo_bloco", [&] { despejar(requisicao, proxima - 1, controles); });
        despejar_residuo(requisicao, posicao);
        prefill_grande::medir_HOST_prefill("exportacao_intervalos_HIP", [&] { if (perfil_) perfil_->exportar(); });
        if (observarHOST_) telemetriaHOST_.exportar();
        return {argmaxRetorno, reinterpret_cast<uint64_t>(resultado_.residuoHC), linhas_};
        } catch (...) {
            relatar_falha_bloco(requisicao, posicao, tokens.size(), std::current_exception());
            if (donoHCAtencao_) donoHCAtencao_->reter_se_pendente();
            if (perfil_) perfil_->registrar_e_reter_falha_pendente(std::current_exception());
            throw;
        }
    }

    /** @copydoc ExecutorPrefillGrandeServe::ler_ultimo_hidden @llmdoc Somente transporte da última linha verdadeira. */
    void ler_ultimo_hidden(float* destino, uint64_t elementos) override {
        if (!linhas_) throw std::runtime_error("last prefill hidden unavailable");
        ler_linha_hidden(linhas_ - 1, destino, elementos);
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::ler_linha_hidden
     * @param linha linha do resíduo cedido, base zero dentro da chamada
     * @param destino banco HOST com 10240 floats
     * @param elementos capacidade em floats
     * @return void
     * @throws std::runtime_error resíduo ausente, linha fora da chamada, capacidade ou leitura recusada
     * @llmdoc hipMemcpy D2H síncrono de uma linha de resultado_.residuoHC; o executar já voltou cercado.
     */
    void ler_linha_hidden(uint32_t linha, float* destino, uint64_t elementos) override {
        if (!destino || elementos != dimensoes_modelo::HC_LARGURA || linha >= linhas_ || !ciclo_.residuoPendente)
            throw std::runtime_error("prefill hidden line unavailable");
        moe_grande::exigir_HIP(hipMemcpy(destino, resultado_.residuoHC + uint64_t(linha) * dimensoes_modelo::HC_LARGURA,
                                      size_t(elementos * 4), hipMemcpyDeviceToHost));
    }

    /**
     * @copydoc ExecutorPrefillGrandeServe::copiar_residuo
     * @param destino banco GPU próprio do chamador, fora da arena
     * @param bytes linhas·10240·4 do resíduo cedido
     * @return void
     * @throws std::runtime_error resíduo ausente, tamanho divergente, destino na arena ou HIP recusado
     * @llmdoc Uma cópia D2D no stream nulo e a espera dele: o alvo já concluiu (executar só volta com o device
     *   concluído) e o bloco seguinte só reusa a arena depois desta volta. Recusa destino que encoste na arena.
     */
    void copiar_residuo(uint64_t destino, uint64_t bytes) override {
        copiar_residuo_sem_espera(destino, bytes);
        moe_grande::exigir_HIP(hipStreamSynchronize(nullptr));
    }

    /** Confere a fronteira fim existente antes de permitir outro prompt no lote.
     * @return void
     * @throws std::runtime_error ciclo inválido, HC ainda cedido ou Engram antecipado sem bloco que o consuma
     * @llmdoc Não limpa um usuário por contador nem zera memória. A execução
     *   síncrona e liberar_residuo anteriores devem já ter encerrado os consumidores. */
    void conferir_fim_lote() const {
        if(ciclo_.invalidada || ciclo_.residuoPendente || ciclo_.controlesPendentes || linhas_ || engramAntecipado_)
            throw std::runtime_error("batch end with an invalid cycle, a residual still handed over or a pending Engram prefetch");
    }

    /** @copydoc ExecutorPrefillGrandeServe::liberar_residuo @llmdoc Reuso somente depois do consumidor concluído. */
    void liberar_residuo() override {
        prefill_grande::liberar_residuo_prefill(ciclo_, resultado_.residuoHC);
        linhas_ = 0;
    }
};

}  // namespace megakernel::host_win
