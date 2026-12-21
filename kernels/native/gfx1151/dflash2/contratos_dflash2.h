/**
 * Contratos de geometria, pesos MXFP4, captura contínua dos 5 taps HC, anel SWA-2048 e histerese
 * adaptativa DFlash2 ↔ MTP3 para o motor nativo NAPKIN (`gfx1151`).
 *
 * Responsabilidades:
 * - derivar em tempo de compilação a geometria exata do DFlash2 a partir de `dimensoes_modelo::MODELO_ID`
 *   (Qwen3.8-Flash-Next e Qwen4-35B-A3B), sem macros de otimização;
 * - definir o descritor de matriz densa MXFP4 ladrilhada `N16×K32` compatível com `densa_w4a16_wmma_lote_m16`;
 * - definir os contratos de captura contínua dos 5 taps HC (`hc_mean` no Flash-Next em `{5,15,25,35,45}` e
 *   `hc_mix` no Qwen4 em `{20,24,28,32,36}`) durante verify T=4 (MTP3) e verify T=8 (DFlash2);
 * - fornecer `ControladorHistereseDFlash2` com corte `AL_MIN`, janela mínima `4`, sonda inicial de `1` passo
 *   (`comprometidos <= 2`), saída imediata em `2` passos seguidos `<= 2`, backoff exponencial `16 → 32 → 64 → 96`
 *   e controle exato de rewind do anel SWA-2048.
 *
 * @package megakernel.native.gfx1151.dflash2
 * @llmdoc Sem dependência de HIP no cabeçalho de contratos para permitir validação determinística pura em CPU.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "../dimensoes_modelo.h"
#include "../modelos/propriedades_modelo.h"

namespace megakernel::dflash2 {

/** Número de camadas do rascunho paralelo DFlash2. */
inline constexpr int CAMADAS_DF2 = 5;
/** Número de taps capturados do modelo alvo. */
inline constexpr int NUM_TAPS_DF2 = 5;
/** Largura do bloco de verificação T = 8 (1 âncora + 7 máscaras). */
inline constexpr int BLOCO_T_DF2 = 8;
/** Número de tokens propostos por passo DFlash2 (T - 1). */
inline constexpr int GAMMA_DF2 = BLOCO_T_DF2 - 1;
/** Janela deslizante efetiva SWA-2048 do cache KV do proponente. */
inline constexpr int JANELA_SWA_DF2 = 2048;
/** Capacidade física do anel SWA (2048 + 64 de folga para rewind seguro sem sobrescrever a borda). */
inline constexpr int ANEL_SWA_DF2 = 2112;
/** Tamanho do kernel da convolução dinâmica causal agrupada. */
inline constexpr int CONV_K_DF2 = 2;
/** Canais por grupo da convolução dinâmica causal agrupada. */
inline constexpr int CONV_GRUPO_DF2 = 16;
/** Dimensão de cabeça de atenção do DFlash2. */
inline constexpr int HEAD_DIM_DF2 = 128;
/** Posto do CandidateSelector (rank = 256). */
inline constexpr int SELETOR_RANK_DF2 = 256;
/** Número de candidatos Top-K avaliados pelo CandidateSelector. */
inline constexpr int SELETOR_TOPK_DF2 = 16;
/** ID físico da linha de máscara `<|MASK|>` em `embed_tokens` (Flash-Next e Qwen4). */
inline constexpr int32_t MASK_TOKEN_ID_DF2 = 248077;
/** Épsilon padrão do RMSNorm do DFlash2 (`1e-6`). */
inline constexpr float RMS_EPS_DF2 = 1.0e-6f;

/** Verdadeiro quando compilado para Qwen3.8-Flash-Next (MODELO_ID == 1). */
inline constexpr bool MODELO_FLASH_NEXT = propriedades_modelo::FLASH_NEXT;
/** Dimensão oculta H do proponente (2560 no Flash-Next, 2048 no Qwen4). */
inline constexpr int OCULTO_DF2 = int(dimensoes_modelo::OCULTO);
/** Largura da concatenação dos 5 taps do alvo (`5 * H`). */
inline constexpr int DIM_CONTEXTO_DF2 = NUM_TAPS_DF2 * OCULTO_DF2;
/** Dimensão intermediária da MLP SwiGLU densa do proponente. */
inline constexpr int INTERMEDIARIA_DF2 = MODELO_FLASH_NEXT ? 7680 : 6144;
/** Número de cabeças Q da atenção GQA do proponente. */
inline constexpr int CABECAS_Q_DF2 = MODELO_FLASH_NEXT ? 32 : 16;
/** Número de cabeças KV da atenção GQA do proponente. */
inline constexpr int CABECAS_KV_DF2 = MODELO_FLASH_NEXT ? 8 : 2;
/** Razão GQA (`CABECAS_Q / CABECAS_KV`). */
inline constexpr int RAZAO_GQA_DF2 = CABECAS_Q_DF2 / CABECAS_KV_DF2;
/** Largura total de Q (`CABECAS_Q * 128`). */
inline constexpr int DIM_Q_DF2 = CABECAS_Q_DF2 * HEAD_DIM_DF2;
/** Largura total de K ou V (`CABECAS_KV * 128`). */
inline constexpr int DIM_KV_DF2 = CABECAS_KV_DF2 * HEAD_DIM_DF2;
/** Largura fundida QKV (`DIM_Q + 2 * DIM_KV`). */
inline constexpr int DIM_QKV_DF2 = DIM_Q_DF2 + 2 * DIM_KV_DF2;
/** Largura fundida KV de contexto (`2 * DIM_KV`). */
inline constexpr int DIM_KV_CTX_DF2 = 2 * DIM_KV_DF2;
/** Número de grupos de canais da convolução dinâmica (`H / 16`). */
inline constexpr int CONV_GRUPOS_DF2 = OCULTO_DF2 / CONV_GRUPO_DF2;
/** Largura de saída da projeção dinâmica da convolução (`2 * 2 * H / 16`: 640 no Flash, 512 no Qwen4). */
inline constexpr int CONV_PROJ_N_DF2 = 2 * CONV_K_DF2 * CONV_GRUPOS_DF2;
/** Modo causal dentro do bloco T=8 (`false` no Flash-Next, `true` no Qwen4). */
inline constexpr bool BLOCO_CAUSAL_DF2 = !MODELO_FLASH_NEXT;
/** Base RoPE NeoX do proponente (`10_000` no Flash-Next, `10_000_000` no Qwen4). */
inline constexpr float ROPE_THETA_DF2 = MODELO_FLASH_NEXT ? 10000.0f : 10000000.0f;
/** Passo log2 da frequência RoPE (`-log2(theta) / (head_dim / 2)`). */
inline constexpr float ROPE_PASSO_LOG2_DF2 = MODELO_FLASH_NEXT ? -0.207621652f : -0.363337891f;
/** Modo de captura dos 5 taps: `true` = média FP32 dos 4 ramos HC pós-MoE (Flash-Next); `false` = `hc_mix` (Qwen4). */
inline constexpr bool TAP_MODO_HC_MEAN_DF2 = MODELO_FLASH_NEXT;

/** Índices zero-based das 5 camadas alvo onde os taps são capturados. */
inline constexpr std::array<int, NUM_TAPS_DF2> CAMADAS_TAP_DF2 =
    MODELO_FLASH_NEXT ? std::array<int, NUM_TAPS_DF2>{5, 15, 25, 35, 45}
                      : std::array<int, NUM_TAPS_DF2>{20, 24, 28, 32, 36};

static_assert(OCULTO_DF2 % 256 == 0, "OCULTO_DF2 must be a multiple of 256 for MXFP4 N16xK32");
static_assert(INTERMEDIARIA_DF2 % 256 == 0, "INTERMEDIARIA_DF2 must be a multiple of 256");
static_assert(CONV_PROJ_N_DF2 % 16 == 0, "CONV_PROJ_N_DF2 must be a multiple of 16 for MXFP4 N16xK32");
static_assert(DIM_KV_CTX_DF2 % 16 == 0 && DIM_QKV_DF2 % 16 == 0, "QKV/KV projections must be multiples of 16");

/**
 * Retorna o índice do tap [0..4] associado à camada `c` do modelo alvo, ou `-1` se a camada não é capturada.
 *
 * @param camada índice zero-based da camada do modelo alvo
 * @return int índice de tap em [0..4] ou -1
 * @llmdoc Usado em `if constexpr` ou checagem direta no loop de captura de grafo (zero custo em tempo de execução).
 */
constexpr int indice_tap_camada(int camada) noexcept {
    for (int i = 0; i < NUM_TAPS_DF2; ++i) {
        if (CAMADAS_TAP_DF2[size_t(i)] == camada) return i;
    }
    return -1;
}

/**
 * Matriz densa quantizada em MXFP4 W4A16 no leiaute ladrilhado `N16×K32` do NAPKIN.
 *
 * @llmdoc Compatível bit a bit com `densa_w4a16_wmma_lote_m16`:
 *   - `dados_u4`: `[N/16][K/32][16][16 B]` (2 nibbles E2M1 por byte, ordem linear)
 *   - `escalas_e8m0`: `[N/16][K/32][16 B]` (expoente E8M0 em `0..240`, compensado em `f3moe::escala_grupo`)
 */
struct MatrizMXFP4DFlash2 {
    const uint8_t* dados_u4 = nullptr;
    const uint8_t* escalas_e8m0 = nullptr;
    int32_t linhas_n = 0;
    int32_t colunas_k = 0;
};

/**
 * Pesos residentes na GPU de uma camada do proponente DFlash2 (corpo MXFP4 + normas/bases BF16).
 *
 * @llmdoc `kv_ctx_mxfp4` compartilha o mesmo empacotamento da fatia `[K; V]` de `qkv_mxfp4` (sem duplicar pesos).
 */
struct PesosCamadaDFlash2GPU {
    const uint16_t* input_layernorm = nullptr;       ///< BF16 [H]
    const uint16_t* post_attn_layernorm = nullptr;   ///< BF16 [H]
    const uint16_t* attn_conv_base = nullptr;        ///< BF16 [2, 2, H] (pre = [0], pos = [1])
    MatrizMXFP4DFlash2 attn_conv_proj{};             ///< MXFP4 [CONV_PROJ_N, H]
    const uint16_t* mlp_conv_base = nullptr;         ///< BF16 [2, 2, H] (pre = [0], pos = [1])
    MatrizMXFP4DFlash2 mlp_conv_proj{};              ///< MXFP4 [CONV_PROJ_N, H]
    MatrizMXFP4DFlash2 qkv_mxfp4{};                  ///< MXFP4 [DIM_QKV, H] = concat(Q, K, V)
    MatrizMXFP4DFlash2 kv_ctx_mxfp4{};               ///< MXFP4 [2*DIM_KV, H] = concat(K, V) (aponta para fatia de qkv)
    MatrizMXFP4DFlash2 o_mxfp4{};                    ///< MXFP4 [H, DIM_Q]
    const uint16_t* q_norm = nullptr;                ///< BF16 [128]
    const uint16_t* k_norm = nullptr;                ///< BF16 [128]
    MatrizMXFP4DFlash2 gate_mxfp4{};                 ///< MXFP4 [I, H]
    MatrizMXFP4DFlash2 up_mxfp4{};                   ///< MXFP4 [I, H]
    MatrizMXFP4DFlash2 down_mxfp4{};                 ///< MXFP4 [H, I]
};

/**
 * Conjunto completo de pesos residentes do proponente DFlash2 + referências compartilhadas ao alvo.
 *
 * @llmdoc Não duplica `embed_tokens` nem `lm_head`: referencia os bancos já residentes do modelo alvo e da
 *   cabeça podada do draft (`CabecaDraftHIP` / `BancoVagasDraftM16`).
 */
struct PesosDFlash2GPU {
    MatrizMXFP4DFlash2 fc_mxfp4{};                   ///< MXFP4 [H, 5*H]
    const uint16_t* hidden_norm = nullptr;           ///< BF16 [H]
    const uint16_t* norm_final = nullptr;            ///< BF16 [H]
    MatrizMXFP4DFlash2 seletor_h_proj_mxfp4{};       ///< MXFP4 [256, H]
    const uint16_t* seletor_pred_codebook = nullptr; ///< BF16 [VOCAB, 256]
    const uint16_t* seletor_succ_codebook = nullptr; ///< BF16 [VOCAB, 256]
    PesosCamadaDFlash2GPU camadas[CAMADAS_DF2]{};

    // Referências somente-leitura aos bancos residentes do alvo/cabeça podada:
    const int8_t* embed_peso_int8 = nullptr;         ///< INT8 [VOCAB, H] do alvo
    const float* embed_escala_f32 = nullptr;         ///< F32 [VOCAB] do alvo
    const int8_t* cabeca_peso_int8 = nullptr;        ///< INT8 [N_cabeca, H] (podada ou cheia, fallback sem MXFP4)
    const float* cabeca_escala_f32 = nullptr;        ///< F32 [N_cabeca]
    const int32_t* cabeca_mapa_ids = nullptr;        ///< I32 [N_cabeca] (nullptr quando cabeça cheia)
    int32_t cabeca_linhas = 0;                       ///< N_cabeca INT8
    // Base comum MXFP4 65.536 linhas compartilhada com BaseCabecaDraftMXFP4HIP + cauda privada INT8 do prompt:
    const uint8_t* cabeca_peso_mxfp4 = nullptr;      ///< U8_MXFP4_DENSA [N_mx/16][H/32][16][16 B]
    const uint8_t* cabeca_escala_e8m0 = nullptr;     ///< E8M0_DENSA [N_mx/16][H/32][16 B]
    const int32_t* cabeca_mapa_mxfp4 = nullptr;      ///< I32 [N_mx]
    int32_t cabeca_linhas_mxfp4 = 0;                 ///< N_mx (ex.: 65536)
    const int8_t* cauda_peso_int8 = nullptr;         ///< INT8 [N_cauda, H] (cauda privada guiada pelo prompt)
    const float* cauda_escala_f32 = nullptr;         ///< F32 [N_cauda]
    const int32_t* cauda_mapa_ids = nullptr;         ///< I32 [N_cauda]
    int32_t cauda_linhas = 0;                        ///< N_cauda (ex.: 4224 quando draft_selecao_texto=sim)
};

/**
 * Ponteiros de controle em memória de dispositivo para execução 100% capturável em HIP Graph.
 *
 * @llmdoc Atualizados por um único H2D compacto de 32 bytes antes do `hipGraphLaunch`, permitindo variar
 *   `pos_ctx`, `n_acc`, `pos_bloco`, `pos_ctx_validos` e `ancora` (inclusive após rewind SWA-2048) sem recapturar.
 */
struct ControlePassoDFlash2Dev {
    int32_t pos_ctx = 0;          ///< Posição absoluta do primeiro token aceito a injetar no anel SWA
    int32_t n_acc = 0;            ///< Quantidade de tokens aceitos cujos 5 taps estão em `taps_brutos` (0..8)
    int32_t pos_bloco = 0;        ///< Posição absoluta da âncora do bloco T=8 a propor
    int32_t pos_ctx_validos = 0;  ///< Comprimento lógico válido já presente no anel SWA (após injeção/rewind)
    int32_t ancora_id = 0;        ///< Token ID da âncora (posição 0 do bloco T=8)
    int32_t cabeca_linhas = 0;    ///< Linhas ativas da cabeça (permite variar entre podada/cheia)
    int32_t pos_ctx_base = 0;     ///< Menor posição absoluta contígua válida no anel SWA-2048 (evita ler slots vazios)
    int32_t cauda_linhas = 0;     ///< Linhas ativas da cauda privada INT8 do prompt (`0` quando ausente/desligada)
};

/**
 * Estado da máquina reativa `DFlash2 ↔ MTP3` guiada por streak de alta confiança.
 *
 * @llmdoc Política calibrada pelos tempos reais medidos na LPDDR5X do Ryzen AI Max+ 395 (85 W):
 *   - `MTP3_AGUARDANDO` (inicial): executa MTP3 (`T=4`) sem passos cegos de abertura nem sondas em prosa;
 *     os 5 taps HC são acumulados de forma preguiçosa (cópia D2D leve) e descarregados em lote único ao ativar.
 *   - `DFLASH2_ATIVO`: ativado por `ativar_por_streak()` na sonda de abertura quando `streakAlta >= 1` (após `1`
 *     passo MTP3 `3/3`, com corte em `1` passo se `comprometidos <= 2`) e nas reentradas seguintes quando
 *     `streakAlta >= 2` (substituindo o draft neural `T=8` de ~12,8 ms pelo DFlash2 MXFP4 de ~3,5 ms). Permanece
 *     ativo enquanto `AL >= al_min` (4,30) sobre a janela deslizante (`janela_min = 4`), saindo na sonda de abertura
 *     se o 1º passo tiver `comprometidos <= 2`, após `baixos_saida = 2` passos seguidos `<= 2` ou quando `AL < al_min`
 *     ao completar `janela_min`, com backoff exponencial `16 → 32 → 64 → 96`.
 *   - Rewind SWA-2048: `recuar_swa(nova_pos)` atualiza o cursor lógico em O(1) dentro de `JANELA_SWA_DF2`.
 */
enum class ModoEspeculacaoDF2 : int32_t {
    MTP3_AGUARDANDO = 0,
    DFLASH2_ATIVO = 1,
};

/** Configuração imutável da política reativa `DFlash2 ↔ MTP3`. */
struct ConfigHistereseDFlash2 {
    float al_min = 4.30f;          ///< Corte físico de breakeven na LPDDR5X do 395 (`passo_T8 / passo_T4 ≈ 1,39×`)
    int32_t janela_min = 4;        ///< Mínimo de passos em `DFLASH2_ATIVO` antes de avaliar `AL < al_min`
    int32_t baixos_saida = 2;      ///< Passos consecutivos com `comprometidos <= 2` para saída imediata
    int32_t cooldown_base = 16;    ///< Passos MTP3 mínimos de espera após rebaixamento (backoff exponencial 16→32→64→96)
    int32_t cooldown_max = 96;     ///< Teto de passos MTP3 de espera após rebaixamentos consecutivos em prosa/texto livre
};

/**
 * Controlador determinístico da política reativa `DFlash2 ↔ MTP3` e do cursor do anel SWA-2048.
 *
 * @llmdoc Livre de estado GPU; exercitável diretamente em testes CPU e pelo `LacoMTP`.
 */
class ControladorHistereseDFlash2 {
public:
    /**
     * Inicializa o controlador com a política informada.
     *
     * @param cfg parâmetros da política reativa
     * @llmdoc Começa em `MTP3_AGUARDANDO` (zero passos cegos em prosa).
     */
    explicit ControladorHistereseDFlash2(ConfigHistereseDFlash2 cfg = {}) : cfg_(cfg) {
        resetar_requisicao();
    }

    /**
     * Encerra a requisição corrente voltando a `MTP3_AGUARDANDO` sem apagar a janela válida do anel SWA-2048.
     *
     * @return void
     * @llmdoc Preserva `[pos_ctx_base_, pos_ctx_valido_)` para que `retomar_prefixo(G)` na mesma vaga reaproveite em
     *   O(1) o KV SWA-2048 do prefixo guardado; uma abertura com base 0 chama `resetar_requisicao()`.
     */
    void encerrar_requisicao() noexcept {
        modo_ = ModoEspeculacaoDF2::MTP3_AGUARDANDO;
        passos_janela_ = 0;
        tokens_janela_ = 0;
        baixos_seguidos_ = 0;
        cooldown_restante_ = 0;
        nivel_backoff_ = 0;
        sonda_abertura_pendente_ = true;
        em_sonda_abertura_ = false;
    }

    /**
     * Reinicia o estado de uma nova requisição/turno sem perder a configuração.
     *
     * @return void
     * @llmdoc Recomeça em `MTP3_AGUARDANDO` com anel SWA zerado e sonda inicial de abertura habilitada.
     */
    void resetar_requisicao() noexcept {
        encerrar_requisicao();
        pos_ctx_valido_ = 0;
        pos_ctx_base_ = 0;
        total_passos_df2_ = 0;
        total_passos_mtp3_ = 0;
        total_ativacoes_ = 0;
        total_rebaixamentos_ = 0;
        total_rewinds_ = 0;
    }

    /**
     * Indica se o controlador está fora de cooldown e apto a ativar `DFLASH2_ATIVO` por streak.
     *
     * @return bool true quando ainda não está ativo e `cooldown_restante_ == 0`
     * @llmdoc Permite ao executor pular `descarregar_taps_pendentes()` enquanto o backoff estiver vigente.
     */
    bool pode_ativar_por_streak() const noexcept {
        return modo_ != ModoEspeculacaoDF2::DFLASH2_ATIVO && cooldown_restante_ <= 0;
    }

    /**
     * Indica se o controlador pode ativar `DFLASH2_ATIVO` no passo corrente: na abertura da requisição
     * (`sonda_abertura_pendente_ == true`) basta `1` passo MTP3 com `3/3` (`streak_alta >= 1`, evitando passo cego
     * em prosa e evitando bloqueio de cooldown na escolha do esquema inicial); nas reentradas posteriores exige
     * `streak_alta >= 2`.
     *
     * @param streak_alta contagem de passos MTP3 consecutivos com aceitação máxima (`3/3`)
     * @return bool true quando fora de cooldown e autorizado pelo limiar de streak vigente
     * @llmdoc `ativar_por_streak()` consome `sonda_abertura_pendente_` e a sonda de 1 passo (`falha_sonda_inicial`
     *   em `registrar_passo_dflash2`) julga a permanência imediata.
     */
    bool pode_ativar_passo(int32_t streak_alta) const noexcept {
        return pode_ativar_por_streak() && (sonda_abertura_pendente_ ? (streak_alta >= 1) : (streak_alta >= 2));
    }

    /**
     * Ativa `DFLASH2_ATIVO` na sonda de abertura pós-prefill ou reativamente quando o MTP3 entra em zona de alta
     * previsibilidade (`streakAlta >= 2`) e o período de cooldown pós-rebaixamento já expirou.
     *
     * @return void
     * @llmdoc Consome `sonda_abertura_pendente_` e reinicia a janela deslizante de avaliação de `AL`.
     */
    void ativar_por_streak() noexcept {
        if (pode_ativar_por_streak()) {
            modo_ = ModoEspeculacaoDF2::DFLASH2_ATIVO;
            passos_janela_ = 0;
            tokens_janela_ = 0;
            baixos_seguidos_ = 0;
            em_sonda_abertura_ = sonda_abertura_pendente_;
            sonda_abertura_pendente_ = false;
            ++total_ativacoes_;
        }
    }

    /**
     * Informa se o próximo passo deve propor via DFlash2 (`T=8`) ou MTP3 (`T=4`).
     *
     * @return bool true quando em `DFLASH2_ATIVO`
     * @llmdoc O chamador ainda exige contexto aquecido no anel SWA-2048 e admissão `T=8`.
     */
    bool usar_dflash2() const noexcept {
        return modo_ == ModoEspeculacaoDF2::DFLASH2_ATIVO;
    }

    /**
     * Informa se a captura contínua dos 5 taps HC está ligada (acumulada de forma lazy em `MTP3_AGUARDANDO`).
     *
     * @return bool sempre true quando o controlador está ativo
     */
    bool capturar_taps_continuo() const noexcept { return true; }

    /**
     * Sai de `DFLASH2_ATIVO` para `MTP3_AGUARDANDO` sem consumir nível de backoff nem apagar o anel SWA-2048.
     *
     * @return void
     * @llmdoc Usado quando a vaga roda temporariamente em lote `B2..B4` (capturando os taps de forma lazy).
     */
    void sair_ativo_sem_penalidade() noexcept {
        if (modo_ == ModoEspeculacaoDF2::DFLASH2_ATIVO) {
            modo_ = ModoEspeculacaoDF2::MTP3_AGUARDANDO;
            passos_janela_ = 0;
            tokens_janela_ = 0;
            baixos_seguidos_ = 0;
            em_sonda_abertura_ = false;
        }
    }

    /**
     * Registra uma lacuna de contexto sem captura dos 5 taps até `nova_pos`, saindo de `DFLASH2_ATIVO`.
     *
     * @param nova_pos posição absoluta após o trecho sem taps
     * @return void
     * @llmdoc Impede que `DFLASH2_ATIVO` proponha sobre um anel SWA defasado ou com buracos intermediários.
     */
    void notificar_lacuna_contexto(int32_t nova_pos) noexcept {
        sair_ativo_sem_penalidade();
        const int32_t p = std::max<int32_t>(0, nova_pos);
        pos_ctx_base_ = p;
        pos_ctx_valido_ = p;
    }

    /**
     * Registra a injeção de `n_tokens` comprometidos a partir de `pos_inicio` no anel SWA-2048.
     *
     * @param pos_inicio posição absoluta do primeiro token injetado
     * @param n_tokens quantidade de tokens comprometidos injetados
     * @return void
     * @llmdoc Atualiza a janela lógica válida `[pos_ctx_base_, pos_ctx_valido_)` respeitando o teto `JANELA_SWA_DF2`.
     */
    void registrar_injecao_ctx(int32_t pos_inicio, int32_t n_tokens) noexcept {
        if (n_tokens <= 0) return;
        const int32_t novo_fim = pos_inicio + n_tokens;
        if (pos_inicio > pos_ctx_valido_) {
            pos_ctx_base_ = pos_inicio;
        }
        pos_ctx_valido_ = novo_fim;
        const int32_t piso_swa = std::max(0, pos_ctx_valido_ - JANELA_SWA_DF2);
        if (pos_ctx_base_ < piso_swa) pos_ctx_base_ = piso_swa;
    }

    /**
     * Aplica rewind exato no anel SWA-2048 para a posição `nova_pos` (multi-turn / truncamento de prefixo).
     *
     * @param nova_pos posição absoluta válida após o rewind
     * @return bool true se o histórico anterior ainda reside intacto no anel SWA-2048; false se exigiu reset total
     * @llmdoc Se `nova_pos >= pos_ctx_base_` e `nova_pos <= pos_ctx_valido_`, o rewind é O(1) sem recomputar K/V.
     */
    bool recuar_swa(int32_t nova_pos) noexcept {
        ++total_rewinds_;
        encerrar_requisicao();
        if (nova_pos <= 0) {
            pos_ctx_base_ = 0;
            pos_ctx_valido_ = 0;
            return true;
        }
        if (nova_pos >= pos_ctx_base_ && nova_pos <= pos_ctx_valido_) {
            pos_ctx_valido_ = nova_pos;
            return true;
        }
        pos_ctx_base_ = nova_pos;
        pos_ctx_valido_ = nova_pos;
        return false;
    }

    /**
     * Registra o desfecho de um passo DFlash2 (`T=8`) com `tokens_comprometidos` (`1..8`) e decide manutenção/saída.
     *
     * @param tokens_comprometidos quantidade de tokens aceitos + bônus neste passo (`1..8`)
     * @return ModoEspeculacaoDF2 estado resultante (`DFLASH2_ATIVO` ou `MTP3_AGUARDANDO`)
     * @llmdoc Sai imediatamente na sonda de abertura (`em_sonda_abertura_`) se o 1º passo comprometer `<= 2` tokens,
     *   nas demais janelas se houver `baixos_saida` (2) passos seguidos `<= 2`, ou se `AL < al_min` após `janela_min`
     *   (4) passos; acima de `al_min`, permanece em `DFLASH2_ATIVO` com janela deslizante.
     */
    ModoEspeculacaoDF2 registrar_passo_dflash2(int32_t tokens_comprometidos) noexcept {
        ++total_passos_df2_;
        ++passos_janela_;
        tokens_janela_ += tokens_comprometidos;
        baixos_seguidos_ = (tokens_comprometidos <= 2) ? (baixos_seguidos_ + 1) : 0;

        if (modo_ == ModoEspeculacaoDF2::DFLASH2_ATIVO) {
            const bool falha_sonda_inicial = (em_sonda_abertura_ && passos_janela_ == 1 && tokens_comprometidos <= 2);
            em_sonda_abertura_ = false;
            const bool queda_brusca = baixos_seguidos_ >= cfg_.baixos_saida;
            const bool janela_cheia = passos_janela_ >= cfg_.janela_min;
            const float al = float(tokens_janela_) / float(passos_janela_);
            if (falha_sonda_inicial || queda_brusca || (janela_cheia && al < cfg_.al_min)) {
                modo_ = ModoEspeculacaoDF2::MTP3_AGUARDANDO;
                passos_janela_ = 0;
                tokens_janela_ = 0;
                baixos_seguidos_ = 0;
                const int32_t desloc = std::min<int32_t>(nivel_backoff_, 4);
                cooldown_restante_ = std::min<int32_t>(cfg_.cooldown_max, cfg_.cooldown_base << desloc);
                ++nivel_backoff_;
                ++total_rebaixamentos_;
            } else {
                if (janela_cheia) nivel_backoff_ = 0;
                if (passos_janela_ >= cfg_.janela_min * 2) {
                    passos_janela_ = cfg_.janela_min;
                    tokens_janela_ = int32_t(std::lround(al * float(cfg_.janela_min)));
                }
            }
        }
        return modo_;
    }

    /**
     * Contabiliza um passo executado via MTP3 (`T=4`) em `MTP3_AGUARDANDO` e avança o cooldown de backoff.
     *
     * @return ModoEspeculacaoDF2 estado atual (sem sondas cegas)
     */
    ModoEspeculacaoDF2 registrar_passo_mtp3() noexcept {
        ++total_passos_mtp3_;
        if (cooldown_restante_ > 0) --cooldown_restante_;
        return modo_;
    }

    ModoEspeculacaoDF2 modo() const noexcept { return modo_; }
    int32_t pos_ctx_valido() const noexcept { return pos_ctx_valido_; }
    int32_t pos_ctx_base() const noexcept { return pos_ctx_base_; }
    uint64_t total_passos_df2() const noexcept { return total_passos_df2_; }
    uint64_t total_passos_mtp3() const noexcept { return total_passos_mtp3_; }
    uint64_t total_ativacoes() const noexcept { return total_ativacoes_; }
    uint64_t total_rebaixamentos() const noexcept { return total_rebaixamentos_; }
    uint64_t total_rewinds() const noexcept { return total_rewinds_; }
    const ConfigHistereseDFlash2& config() const noexcept { return cfg_; }

private:
    ConfigHistereseDFlash2 cfg_{};
    ModoEspeculacaoDF2 modo_ = ModoEspeculacaoDF2::MTP3_AGUARDANDO;
    int32_t passos_janela_ = 0;
    int32_t tokens_janela_ = 0;
    int32_t baixos_seguidos_ = 0;
    int32_t cooldown_restante_ = 0;
    int32_t nivel_backoff_ = 0;
    int32_t pos_ctx_valido_ = 0;
    int32_t pos_ctx_base_ = 0;
    uint64_t total_passos_df2_ = 0;
    uint64_t total_passos_mtp3_ = 0;
    uint64_t total_ativacoes_ = 0;
    uint64_t total_rebaixamentos_ = 0;
    uint64_t total_rewinds_ = 0;
    bool sonda_abertura_pendente_ = true;
    bool em_sonda_abertura_ = false;
};

}  // namespace megakernel::dflash2
