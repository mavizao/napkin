/**
 * Leiaute de memória e descritores de vagas do executor dedicado de verify em lote (M = 4·V, V ∈ {1, 2, 3, 4}).
 *
 * Responsabilidades:
 * - definir as dimensões derivadas do contrato do verify MTP fora do persistente.hsaco;
 * - fatiar os bancos temporários do verify M = 4·V inteiramente dentro da ArenaM8B já residente (0 B de VRAM extra);
 * - reunir os ponteiros de entrada, estado persistente e saída de cada vaga ativa do lote.
 *
 * @package megakernel.native.gfx1151.lote_real_m16
 * @llmdoc Todos os ponteiros da ArenaVerifyM16 são alinhados a 256 bytes e conferidos contra a capacidade total da
 *   ArenaM8B na criação do executor. A arena só é ocupada durante o passo de verify (o prefill grande nunca roda
 *   concorrentemente no mesmo stream nulo).
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "../dimensoes_modelo.h"
#if !defined(PROVA_VERIFY_M16_CPU_STUBS)
#include "../f3_moe/moe_w4a16_device.h"
#include "../f3_qsahc/qsahc_device.h"
#endif

namespace megakernel::lote_real_m16 {

/** Tokens verificados por vaga em um passo MTP-3 (âncora + 3 propostas). */
inline constexpr int TOKENS_POR_VAGA = 4;
/** Máximo de vagas suportadas pelo executor dedicado. */
inline constexpr int VAGAS_MAXIMAS = 4;
/** Máximo de linhas simultâneas (4 vagas × 4 tokens). */
inline constexpr int LINHAS_MAXIMAS = TOKENS_POR_VAGA * VAGAS_MAXIMAS;
/** Quantidade de camadas GDN no modelo. */
inline constexpr int CAMADAS_GDN = dimensoes_modelo::CAMADAS_GDN;
/** Quantidade de camadas QSA no modelo. */
inline constexpr int CAMADAS_QSA = dimensoes_modelo::CAMADAS_ATENCAO;
/** Partes da atenção parcial QSA (idêntico ao verify-m4: 65 × 2 × 16 = 2080 >= 2051). */
inline constexpr int QSA_PARTES_VERIFY = 65;
/** Tiles de 16 tokens por parte da atenção QSA. */
inline constexpr int QSA_TILES_POR_PARTE_VERIFY = 2;
/** Quantidade de faixas P4 da cabeça lm_head (40 × 832 + 280 × 768 = 248320). */
inline constexpr int CABECA_FAIXAS_P4 = 320;
/** Comprimento do anel da conv curta da GDN. */
inline constexpr int GDN_ANEL = 8;
/** Elementos por token e grupo na saída parcial da GDN (32 valores + soma de quadrados). */
inline constexpr int GDN_PARCIAL_GRUPO = 33;
/** Deslocamentos do in_proj da GDN na ordem de produção (qkv | z | b | a). */
inline constexpr int GDN_LINHA_Z = dimensoes_modelo::GDN_CANAIS_CONV;
inline constexpr int GDN_LINHA_B = dimensoes_modelo::GDN_LINHA_PORTAS;
inline constexpr int GDN_LINHA_A = dimensoes_modelo::GDN_LINHA_PORTAS + dimensoes_modelo::GDN_CABECAS_V;
inline constexpr int GDN_LINHAS_ENTRADA = dimensoes_modelo::GDN_LINHAS_ENTRADA;
/** Camada que contém o bloco PLE/Engram. */
inline constexpr int CAMADA_PLE = 1;
/** Janela histórica BF16 da convolução PLE. */
inline constexpr int PLE_JANELA_HIST = 9;
/** Alinhamento em bytes de cada sub-região fatiada na ArenaM8B. */
inline constexpr uint64_t ALINHAMENTO_ARENA = 256u;

/**
 * Converte índice global de camada (0..47) no índice compacto da tabela GDN (0..35) ou QSA (0..11).
 *
 * @param camada índice da camada no modelo (0..47)
 * @return int índice compacto (0..11 para camadas QSA, 0..35 para camadas GDN)
 * @llmdoc As camadas QSA são 3, 7, 11, ..., 47 (camada % 4 == 3); as demais são GDN.
 */
constexpr bool camada_e_QSA(int camada) { return (camada & 3) == 3; }

/**
 * Índice compacto de uma camada QSA (0..11).
 *
 * @param camada índice global da camada (deve satisfazer camada_e_QSA)
 * @return int índice 0..11
 */
constexpr int indice_QSA_camada(int camada) { return camada >> 2; }

/**
 * Índice compacto de uma camada GDN (0..35).
 *
 * @param camada índice global da camada (não QSA)
 * @return int índice 0..35
 */
constexpr int indice_GDN_camada(int camada) { return camada - (camada >> 2); }

/**
 * Ponteiros de entrada, estado persistente e saída de uma vaga no verify-m4.
 *
 * @llmdoc Todos os endereços apontam diretamente aos bancos já alocados da vaga na sessão HIP; nenhum buffer novo é
 *   criado. Os vetores indexados por camada seguem a ordem compacta (indice_GDN_camada e indice_QSA_camada).
 */
struct PonteirosVagaVerifyM16 {
    const int32_t* token_entrada;       ///< global.token_entrada I32 [>=4]
    const int32_t* engram_slots;        ///< global.engram.slots I32 [64] (4 tokens × 16 cabeças)
    const uint16_t* ple_conv_estado;    ///< L01.ple.ple_conv_state BF16 [10240][9] (somente leitura no verify)
    float* ple_conv_entrada;            ///< L01.ple.conv.entrada F32 [4][10240] (gravado para o publicador)
    const int32_t* qsa_comprimentos;    ///< global.qsa.comprimentos I32 [4]
    const int32_t* qsa_tabela;          ///< global.qsa.tabela I32 [paginas]
    const int32_t* gdn_controle[CAMADAS_GDN];  ///< L<LL>.gdn.controle I32 [4]
    float* gdn_anel[CAMADAS_GDN];       ///< L<LL>.linear_attn.rec.anel F32 [10240][8]
    float* gdn_kreg[CAMADAS_GDN];       ///< L<LL>.linear_attn.rec.registros_k F32 [16][CAP][128]
    float* gdn_ckpt[CAMADAS_GDN];       ///< L<LL>.linear_attn.rec.checkpoint F32 [48][4][128][32]
    float* gdn_erro[CAMADAS_GDN];       ///< L<LL>.linear_attn.rec.erro F32 [48][4][CAP][32]
    float* gdn_decai[CAMADAS_GDN];      ///< L<LL>.linear_attn.rec.decaimento F32 [48][4][CAP]
    uint16_t* qsa_k_cache[CAMADAS_QSA]; ///< L<LL>.self_attn.w8a16.k_cache (BF16 ou FP8 E4M3FN)
    uint16_t* qsa_v_cache[CAMADAS_QSA]; ///< L<LL>.self_attn.w8a16.v_cache (BF16 ou FP8 E4M3FN)
    float* qsa_k_escala[CAMADAS_QSA];   ///< escalas FP32 de k_cache em kv_cache=fp8 (nulo em BF16)
    float* qsa_v_escala[CAMADAS_QSA];   ///< escalas FP32 de v_cache em kv_cache=fp8 (nulo em BF16)
    uint16_t* qsa_raw_cache[CAMADAS_QSA];  ///< L<LL>.self_attn.w8a16.raw_key_cache BF16
    uint16_t* qsa_comp_cache[CAMADAS_QSA]; ///< L<LL>.self_attn.w8a16.compressed_key_cache BF16
    float* hyper_input_saida;           ///< global.hyper_connection_mixer.hyper_input F32 [4][10240]
    int32_t* argmax;                    ///< global.argmax I32 [4]
    int32_t* mtp_tokens;                ///< mtp.tokens I32 [4]
    int32_t* mtp_num_bonus;             ///< mtp.num_bonus I32 [1]
    int32_t* mtp_proximo_token;         ///< mtp.proximo_token I32 [1]
};

/**
 * Conjunto fixo de V vagas e parâmetros compartilhados do passo verify em lote.
 *
 * @tparam V número de vagas do conjunto (1, 2, 3 ou 4)
 * @llmdoc Passado por valor aos kernels capturados no hipGraph_t: os ponteiros das vagas são imutáveis após a carga.
 */
template <int V>
struct BancoVagasVerifyM16 {
    static_assert(V >= 1 && V <= VAGAS_MAXIMAS, "V must be between 1 and 4");
    PonteirosVagaVerifyM16 vagas[V];
    const uint8_t* nivel_quente;        ///< global.engram.nivel_quente FP8 [S][160]
    float escala_engram;                ///< valor escalar global.engram.escala
    int32_t cap_gdn;                    ///< CAP do anel de registros ReplaySSM da GDN
    int32_t grupos_max_qsa;             ///< teto de grupos do indexador QSA (contexto / 4)
    float mscale_yarn = 1.0f;           ///< fator atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
};

/**
 * Item compacto de trabalho do MoE híbrido (Frente D), ordenado maiores primeiro (WMMA >=9 -> VALU 5..8 -> VALU 1..4).
 *
 * @llmdoc Elimina blocos ociosos e barreiras entre slots pequenos e grandes dentro de um único lançamento por fase.
 */
struct ItemTrabalhoMoE {
    uint16_t slot;   ///< índice na TabelaSlots
    uint8_t tipo;    ///< 0 = VALU n<=4 (4 faixas em V=1), 1 = VALU 5..8, 2 = WMMA n>=9, 3 = VALU n>=9 (modo δ=0 puro), 4 = VALU n<=4 (2 faixas em V>=2)
    uint8_t faixa;   ///< sub-faixa de ladrilhos/linhas (ou metade de 8 tokens no tipo 3)
};

/**
 * Fila compacta de itens do MoE construída no final de moe_roteador_topk_fundido_lote_m16 (9 KiB na ArenaM8B).
 *
 * @llmdoc Dimensionada acima do pior caso teórico de M = 16 (até 18 slots >= 9 e 161 slots totais).
 */
struct ListaTrabalhoMoE {
    uint32_t n_gu;
    uint32_t n_down;
    ItemTrabalhoMoE gu[768];
    ItemTrabalhoMoE down[1536];
};

/**
 * Ponteiros dos buffers temporários fatiados dentro da ArenaM8B (0 B VRAM adicional).
 *
 * @llmdoc Todas as regiões são mutuamente disjuntas dentro do bloco contínuo [base, base + bytes_usados), com
 *   alinhamento de 256 bytes, suficientes para o teto M = 16 (V = 4).
 */
struct ArenaVerifyM16 {
    float* residuo_a;           ///< F32 [16][10240]
    float* residuo_b;           ///< F32 [16][10240]
    uint16_t* hc_norm;          ///< BF16 [16][10240]
    uint16_t* hc_silu;          ///< BF16 [16][320]
    float* hc_inject;           ///< F32 [16][4]
    uint16_t* hc_mix;           ///< BF16 [16][2560]
    float* bloco_saida;         ///< F32 [16][2560]

    float* gdn_qkvzba;          ///< F32 [16][16480]
    float* gdn_qk;              ///< F32 [4][16][4][256]
    float* gdn_parcial;         ///< F32 [4][48][4][4][33]
    uint16_t* gdn_norm_saida;   ///< BF16 [16][6144]

    float* qsa_entrada;         ///< F32 [16][13952]
    uint16_t* qsa_q;            ///< BF16 [16][6144]
    float* qsa_iq;              ///< F32 [16][512]
    float* qsa_escores;         ///< F32 [16][65536] (suporta contexto até 262144)
    int32_t* qsa_ids;           ///< I32 [16][2051]
    int32_t* qsa_contagem;      ///< I32 [16]
    float* qsa_parc_o;          ///< F32 [16][2][65][12][256]
    float* qsa_parc_ml;         ///< F32 [16][2][65][12][2]
    uint16_t* qsa_y;            ///< BF16 [16][6144]

    uint16_t* ple_emb;          ///< BF16 [16][2560]
    float* ple_key;             ///< F32 [16][10240]
    float* ple_val;             ///< F32 [16][2560]
    float* ple_key_norm;        ///< F32 [16][10240]
    float* ple_query_norm;      ///< F32 [16][10240]
    float* ple_gated;           ///< F32 [16][10240]

    float* moe_logits;          ///< F32 [16][513] (512 roteados + 1 shared_gate)
    int32_t* moe_ids;           ///< I32 [16][10]
    float* moe_pesos;           ///< F32 [16][10]
    f3moe::TabelaSlots* moe_tabela;  ///< TabelaSlots unificada para os M = 4·V tokens
    ListaTrabalhoMoE* moe_lista;     ///< Fila compacta ordenada de itens do MoE híbrido (Frente D)
    uint4* moe_x_fp16;               ///< FP16 [16][2560/8] permutado (convertido 1× no roteador, 0 LDS em n <= 4)
    _Float16* moe_h;            ///< FP16 [16*11][640] permutado
    float* moe_y_slot;          ///< F32 [16*11][2560]

    uint32_t* cabeca_x_f16;     ///< U32 [16][1280] (ativação F16 permutada para f3s::calcular_unidade_int8)
    float* argmax_val;          ///< F32 [16][320]
    int64_t* argmax_idx;        ///< I64 [16][320]

    uint64_t bytes_usados;      ///< total efetivo reservado dentro da ArenaM8B
};

/**
 * Alinha uma contagem de bytes para cima no múltiplo de ALINHAMENTO_ARENA.
 *
 * @param bytes tamanho lógico em bytes
 * @return uint64_t tamanho alinhado a 256 bytes
 */
constexpr uint64_t alinhar_arena_m16(uint64_t bytes) {
    return (bytes + (ALINHAMENTO_ARENA - 1u)) & ~(ALINHAMENTO_ARENA - 1u);
}

/**
 * Calcula e fatia todos os sub-buffers da ArenaVerifyM16 sobre um bloco base já alocado.
 *
 * @param base endereço base de dispositivo (alinhado a 256 bytes) da ArenaM8B
 * @param capacidade_bytes tamanho disponível em bytes na ArenaM8B
 * @return ArenaVerifyM16 ponteiros validados e contagem exata de bytes usados
 * @throws std::runtime_error base nula, desalinhada ou capacidade insuficiente
 * @llmdoc Não aloca nem zera memória de GPU; apenas calcula deslocamentos determinísticos e verifica limites.
 */
inline ArenaVerifyM16 fatiar_arena_verify_m16(uint64_t base, uint64_t capacidade_bytes) {
    if (!base || (base & (ALINHAMENTO_ARENA - 1u)) != 0u)
        throw std::runtime_error("verify M16: ArenaM8B base null or misaligned to 256 B");
    ArenaVerifyM16 a{};
    uint64_t desl = 0;
    auto reservar = [&](uint64_t elementos, uint64_t tam_elem) -> uint64_t {
        const uint64_t bytes = alinhar_arena_m16(elementos * tam_elem);
        if (bytes > capacidade_bytes || desl > capacidade_bytes - bytes)
            throw std::runtime_error("verify M16: ArenaM8B insufficient for batch slicing");
        const uint64_t end = base + desl;
        desl += bytes;
        return end;
    };
    constexpr uint64_t M = uint64_t(LINHAS_MAXIMAS);
    constexpr uint64_t H = uint64_t(dimensoes_modelo::OCULTO);
    constexpr uint64_t HC_W = uint64_t(dimensoes_modelo::HC_LARGURA);
    constexpr uint64_t LOW = uint64_t(dimensoes_modelo::HC_POSTO);
    constexpr uint64_t HC_R = uint64_t(dimensoes_modelo::HC_RAMOS);

    a.residuo_a = reinterpret_cast<float*>(reservar(M * HC_W, sizeof(float)));
    a.residuo_b = reinterpret_cast<float*>(reservar(M * HC_W, sizeof(float)));
    a.hc_norm = reinterpret_cast<uint16_t*>(reservar(M * HC_W, sizeof(uint16_t)));
    a.hc_silu = reinterpret_cast<uint16_t*>(reservar(M * LOW, sizeof(uint16_t)));
    a.hc_inject = reinterpret_cast<float*>(reservar(M * HC_R, sizeof(float)));
    a.hc_mix = reinterpret_cast<uint16_t*>(reservar(M * H, sizeof(uint16_t)));
    a.bloco_saida = reinterpret_cast<float*>(reservar(M * H, sizeof(float)));

    a.gdn_qkvzba = reinterpret_cast<float*>(reservar(M * uint64_t(GDN_LINHAS_ENTRADA), sizeof(float)));
    a.gdn_qk = reinterpret_cast<float*>(reservar(uint64_t(VAGAS_MAXIMAS) * dimensoes_modelo::GDN_CABECAS_QK * TOKENS_POR_VAGA * 256u, sizeof(float)));
    a.gdn_parcial = reinterpret_cast<float*>(reservar(uint64_t(VAGAS_MAXIMAS) * dimensoes_modelo::GDN_CABECAS_V * 4u * TOKENS_POR_VAGA * GDN_PARCIAL_GRUPO, sizeof(float)));
    a.gdn_norm_saida = reinterpret_cast<uint16_t*>(reservar(M * uint64_t(dimensoes_modelo::GDN_DIM_V), sizeof(uint16_t)));

    a.qsa_entrada = reinterpret_cast<float*>(reservar(M * uint64_t(f3_qsahc::LINHAS_ENTRADA), sizeof(float)));
    a.qsa_q = reinterpret_cast<uint16_t*>(reservar(M * uint64_t(f3_qsahc::DIM_ATENCAO), sizeof(uint16_t)));
    a.qsa_iq = reinterpret_cast<float*>(reservar(M * uint64_t(f3_qsahc::CAB_IDX * f3_qsahc::DIM_IDX), sizeof(float)));
    a.qsa_escores = reinterpret_cast<float*>(reservar(M * uint64_t(f3_qsahc::GRUPOS_CONTEXTO_MAX), sizeof(float)));
    a.qsa_ids = reinterpret_cast<int32_t*>(reservar(M * uint64_t(f3_qsahc::TOKENS_MAX), sizeof(int32_t)));
    a.qsa_contagem = reinterpret_cast<int32_t*>(reservar(M, sizeof(int32_t)));
    a.qsa_parc_o = reinterpret_cast<float*>(reservar(M * uint64_t(f3_qsahc::CAB_KV) * QSA_PARTES_VERIFY * f3_qsahc::Q_POR_KV * f3_qsahc::DIM, sizeof(float)));
    a.qsa_parc_ml = reinterpret_cast<float*>(reservar(M * uint64_t(f3_qsahc::CAB_KV) * QSA_PARTES_VERIFY * f3_qsahc::Q_POR_KV * 2u, sizeof(float)));
    a.qsa_y = reinterpret_cast<uint16_t*>(reservar(M * uint64_t(f3_qsahc::DIM_ATENCAO), sizeof(uint16_t)));

    a.ple_emb = reinterpret_cast<uint16_t*>(reservar(M * H, sizeof(uint16_t)));
    a.ple_key = reinterpret_cast<float*>(reservar(M * HC_W, sizeof(float)));
    a.ple_val = reinterpret_cast<float*>(reservar(M * H, sizeof(float)));
    a.ple_key_norm = reinterpret_cast<float*>(reservar(M * HC_W, sizeof(float)));
    a.ple_query_norm = reinterpret_cast<float*>(reservar(M * HC_W, sizeof(float)));
    a.ple_gated = reinterpret_cast<float*>(reservar(M * HC_W, sizeof(float)));

    a.moe_logits = reinterpret_cast<float*>(reservar(M * uint64_t(f3moe::LINHAS_ROUTER), sizeof(float)));
    a.moe_ids = reinterpret_cast<int32_t*>(reservar(M * uint64_t(f3moe::TOPK), sizeof(int32_t)));
    a.moe_pesos = reinterpret_cast<float*>(reservar(M * uint64_t(f3moe::TOPK), sizeof(float)));
    a.moe_tabela = reinterpret_cast<f3moe::TabelaSlots*>(reservar(1u, sizeof(f3moe::TabelaSlots)));
    a.moe_lista = reinterpret_cast<ListaTrabalhoMoE*>(reservar(1u, sizeof(ListaTrabalhoMoE)));
    a.moe_x_fp16 = reinterpret_cast<uint4*>(reservar(M * (H / 8u), sizeof(uint4)));
    a.moe_h = reinterpret_cast<_Float16*>(reservar(M * uint64_t(f3moe::LINHAS_TOKEN) * uint64_t(f3moe::INTER), sizeof(_Float16)));
    a.moe_y_slot = reinterpret_cast<float*>(reservar(M * uint64_t(f3moe::LINHAS_TOKEN) * H, sizeof(float)));

    a.cabeca_x_f16 = reinterpret_cast<uint32_t*>(reservar(M * (H / 2u), sizeof(uint32_t)));
    a.argmax_val = reinterpret_cast<float*>(reservar(M * uint64_t(CABECA_FAIXAS_P4), sizeof(float)));
    a.argmax_idx = reinterpret_cast<int64_t*>(reservar(M * uint64_t(CABECA_FAIXAS_P4), sizeof(int64_t)));

    a.bytes_usados = desl;
    return a;
}

}  // namespace megakernel::lote_real_m16
