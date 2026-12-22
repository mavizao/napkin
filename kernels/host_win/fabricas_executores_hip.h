/**
 * Fronteira de fábricas C++ sem kernels HIP para desacoplar os executores Qwen em múltiplas unidades de tradução `.hip`.
 *
 * Responsabilidades:
 * - declarar os contratos opacos de construção dos executores dedicados (`ExecutorVerifyLoteHIP<1..4>`,
 *   `ExecutorDraftLoteHIP<1..4, 0..3>`, `ExecutorRedraftAvulsoHIP<1..3>`, `ExecutorPublicarLoteHIP<1..4>`,
 *   `ExecutorAdaptativoB1HIP`, `ExecutorDFlash2HIP` e `TorreVisaoServeHIP`);
 * - permitir que `mk395_host.cpp` + `servir_lote_justaposto.h` construam todos os executores sem incluir os cabeçalhos
 *   de kernels HIP do decode/draft/DFlash2/visão, habilitando compilação paralela das 9 TUs no `napkin/build.py`.
 *
 * @package megakernel.host_win
 * @llmdoc Zero sobrecarga no caminho quente (as fábricas rodam apenas na subida da troca) e zero dependência de
 *   `-fgpu-rdc`: cada unidade `.hip` em `kernels/host_win/tu/` encapsula integralmente seus próprios kernels.
 */
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "estado_vaga_qwen_hip.h"
#include "modo_serve.h"

namespace megakernel::engram {
class TabelaPLE;
class NivelQuente;
}  // namespace megakernel::engram

namespace megakernel::host_win {

struct Plano;
struct PesosModeloVerifyM16;
struct PesosModeloDraftM16;
class BancoDeltaE8M0SessaoHIP;

/** Retorno unificado das fábricas de executores que implementam `ExecutorServe`. */
struct ResultadoFabricaExecutor {
    std::unique_ptr<ExecutorServe> executor;
    std::function<void()> capturar;
    std::function<std::pair<uint64_t, double>()> resumo;
    std::function<void(uint16_t*)> configurar_taps_dflash2;
    uint64_t bytes_arena = 0;
};

/** Parâmetros para construir `ExecutorVerifyLoteHIP<V>` na sua TU dedicada. */
struct ParamVerifyLoteFabrica {
    void* sessao = nullptr;
    const std::vector<Ligacao>* ls_f4 = nullptr;
    const std::vector<Ligacao>* ls_conj = nullptr;
    const std::vector<uint64_t>* end_conj = nullptr;
    std::vector<const std::vector<uint64_t>*> ends_vagas;
    const PesosModeloVerifyM16* pesos = nullptr;
    const uint8_t* nivel_quente = nullptr;
    float escala_engram = 0.0f;
    int32_t cap_gdn = 0;
    int32_t grupos_max_qsa = 0;
    float mscale_yarn = 1.0f;
    uint32_t paginas_pool_fp8 = 0;
    uint64_t arena_base = 0;
    uint64_t arena_bytes = 0;
    bool usar_wmma = false;
    ExecutorServe* fallback_engram = nullptr;
};

/** Parâmetros para construir `ExecutorDraftLoteHIP<V, R>` na sua TU dedicada. */
struct ParamDraftLoteFabrica {
    void* sessao = nullptr;
    int32_t R = 0;
    const std::vector<Ligacao>* ls_forma = nullptr;
    const std::vector<Ligacao>* ls_conj = nullptr;
    const std::vector<uint64_t>* end_conj = nullptr;
    std::vector<const std::vector<uint64_t>*> ends_vagas;
    std::vector<bool> dedupar_vagas;
    const PesosModeloDraftM16* pesos = nullptr;
    const uint8_t* base_comum_peso = nullptr;
    const float* base_comum_escala = nullptr;
    const int32_t* base_comum_mapa = nullptr;
    int32_t grupos_max_qsa = 0;
    float mscale_yarn = 1.0f;
    uint32_t paginas_pool_fp8 = 0;
    uint64_t arena_base = 0;
    uint64_t arena_bytes = 0;
};

/** Parâmetros para construir `ExecutorRedraftAvulsoHIP<R>` na sua TU dedicada. */
struct ParamRedraftAvulsoFabrica {
    void* sessao = nullptr;
    int32_t R = 1;
    const std::vector<Ligacao>* ls_forma = nullptr;
    const std::vector<uint64_t>* end_forma = nullptr;
    const PesosModeloDraftM16* pesos = nullptr;
    int32_t grupos_max_qsa = 0;
    float mscale_yarn = 1.0f;
    uint32_t paginas_pool_fp8 = 0;
    uint64_t arena_base = 0;
    uint64_t arena_bytes = 0;
};

/** Parâmetros para construir `ExecutorPublicarLoteHIP<V>` na sua TU dedicada. */
struct ParamPublicarLoteFabrica {
    void* sessao = nullptr;
    const std::vector<Ligacao>* ls_fp = nullptr;
    const std::vector<Ligacao>* ls_conj = nullptr;
    const std::vector<uint64_t>* end_conj = nullptr;
    std::vector<const std::vector<uint64_t>*> ends_vagas;
};

/** Retorno da fábrica de `ExecutorAdaptativoB1HIP`. */
struct ResultadoFabricaAdaptativoB1 {
    std::unique_ptr<ExecutorAdaptativoB1Serve> executor;
    std::function<void()> capturar;
    std::function<void(uint16_t*)> configurar_taps_dflash2;
};

/** Parâmetros para construir `ExecutorAdaptativoB1HIP` na sua TU dedicada. */
struct ParamAdaptativoB1Fabrica {
    const PesosModeloVerifyM16* pesos_v = nullptr;
    const PesosModeloDraftM16* pesos_d = nullptr;
    const std::vector<Ligacao>* ls_f4 = nullptr;
    const std::vector<uint64_t>* end_f4 = nullptr;
    const std::vector<Ligacao>* ls_fd3 = nullptr;
    const std::vector<uint64_t>* end_fd3 = nullptr;
    bool dedupar_base = false;
    const uint8_t* base_comum_peso = nullptr;
    const float* base_comum_escala = nullptr;
    const int32_t* base_comum_mapa = nullptr;
    const engram::TabelaPLE* tabela_engram = nullptr;
    engram::NivelQuente* quente_engram = nullptr;
    const uint8_t* nivel_quente_dev = nullptr;
    float escala_engram = 0.0f;
    int64_t eos = 0;
    int32_t cap_gdn = 0;
    int32_t grupos_max_qsa = 0;
    float mscale_yarn = 1.0f;
    uint32_t paginas_pool_fp8 = 0;
    uint64_t arena_base = 0;
    uint64_t arena_bytes = 0;
};

/** Retorno da fábrica de `ExecutorDFlash2HIP`. */
struct ResultadoFabricaDFlash2 {
    std::unique_ptr<ExecutorDFlash2Serve> executor;
    uint16_t* taps_brutos = nullptr;
    uint16_t* taps_prefill = nullptr;
    uint64_t bytes_pesos_gpu = 0;
    int32_t cab_linhas = 0;
    int32_t mx_linhas = 0;
    int32_t cauda_linhas = 0;
};

/** Parâmetros para construir `ExecutorDFlash2HIP` na sua TU dedicada. */
struct ParamDFlash2Fabrica {
    std::filesystem::path dir_checkpoint;
    const PesosModeloVerifyM16* pesos_v = nullptr;
    const PesosModeloDraftM16* pesos_d = nullptr;
    const std::vector<Ligacao>* ls_fd3 = nullptr;
    const std::vector<uint64_t>* end_fd3 = nullptr;
    bool dedupar_base = false;
    const uint8_t* base_comum_peso = nullptr;
    const float* base_comum_escala = nullptr;
    const int32_t* base_comum_mapa = nullptr;
    uint32_t paginas_pool_fp8 = 0;
    float al_min = 4.30f;
};

/**
 * Resolve e prepara os pesos compartilhados de verify M16 (incluindo YaRN e overlay Delta-E8M0 quando ativos).
 *
 * @param ls ligações da forma F4
 * @param end endereços GPU da vaga 0
 * @param plano plano de pesos residentes
 * @param yarn_freq_dev frequências YaRN na GPU (ou nullptr)
 * @param banco_delta_e8m0 pool Delta-E8M0 da sessão (ou nullptr)
 * @return std::shared_ptr<PesosModeloVerifyM16> descritor compartilhado de pesos do verify
 * @throws std::runtime_error banco ausente ou erro HIP
 */
std::shared_ptr<PesosModeloVerifyM16> criar_pesos_verify_m16_hip(
    const std::vector<Ligacao>& ls,
    const std::vector<uint64_t>& end,
    const Plano* plano,
    const float* yarn_freq_dev,
    const std::function<const uint8_t*(const uint8_t*, const char*)>& mapear_delta_e8m0);

/**
 * Resolve e prepara os pesos compartilhados do draft M16 (incluindo cabeça base MXFP4 e YaRN).
 *
 * @param ls ligações da forma Fd3
 * @param end endereços GPU da vaga 0
 * @param plano plano de pesos residentes
 * @param base_peso peso INT8 da base comum da cabeça podada
 * @param base_escala escala FP32 da base comum
 * @param base_mapa mapa de IDs da base comum
 * @param elementos_mapa_podada total de linhas do mapa da cabeça podada
 * @param yarn_freq_dev frequências YaRN na GPU (ou nullptr)
 * @return std::shared_ptr<PesosModeloDraftM16> descritor compartilhado de pesos do draft
 * @throws std::runtime_error banco ausente ou erro HIP
 */
std::shared_ptr<PesosModeloDraftM16> criar_pesos_draft_m16_hip(
    const std::vector<Ligacao>& ls,
    const std::vector<uint64_t>& end,
    const Plano* plano,
    const uint8_t* base_peso,
    const float* base_escala,
    const int32_t* base_mapa,
    uint64_t elementos_mapa_podada,
    const float* yarn_freq_dev);

/** Constrói `ExecutorVerifyLoteHIP<1>` em `tu/tu_verify_v1_v2.hip`. */
ResultadoFabricaExecutor criar_verify_lote_v1_hip(const ParamVerifyLoteFabrica& p);
/** Constrói `ExecutorVerifyLoteHIP<2>` em `tu/tu_verify_v1_v2.hip`. */
ResultadoFabricaExecutor criar_verify_lote_v2_hip(const ParamVerifyLoteFabrica& p);
/** Constrói `ExecutorVerifyLoteHIP<3>` em `tu/tu_verify_v3_v4.hip`. */
ResultadoFabricaExecutor criar_verify_lote_v3_hip(const ParamVerifyLoteFabrica& p);
/** Constrói `ExecutorVerifyLoteHIP<4>` em `tu/tu_verify_v3_v4.hip`. */
ResultadoFabricaExecutor criar_verify_lote_v4_hip(const ParamVerifyLoteFabrica& p);

/** Constrói `ExecutorDraftLoteHIP<1, R>` em `tu/tu_draft_v1.hip`. */
ResultadoFabricaExecutor criar_draft_lote_v1_hip(const ParamDraftLoteFabrica& p);
/** Constrói `ExecutorDraftLoteHIP<2, R>` em `tu/tu_draft_v2.hip`. */
ResultadoFabricaExecutor criar_draft_lote_v2_hip(const ParamDraftLoteFabrica& p);
/** Constrói `ExecutorDraftLoteHIP<3, R>` em `tu/tu_draft_v3.hip`. */
ResultadoFabricaExecutor criar_draft_lote_v3_hip(const ParamDraftLoteFabrica& p);
/** Constrói `ExecutorDraftLoteHIP<4, R>` em `tu/tu_draft_v4.hip`. */
ResultadoFabricaExecutor criar_draft_lote_v4_hip(const ParamDraftLoteFabrica& p);

/** Constrói `ExecutorRedraftAvulsoHIP<R>` (`R ∈ 1..3`) em `tu/tu_draft_v1.hip`. */
ResultadoFabricaExecutor criar_redraft_avulso_hip(const ParamRedraftAvulsoFabrica& p);

/** Constrói `ExecutorPublicarLoteHIP<1>` em `tu/tu_draft_v1.hip`. */
ResultadoFabricaExecutor criar_publicar_lote_v1_hip(const ParamPublicarLoteFabrica& p);
/** Constrói `ExecutorPublicarLoteHIP<2>` em `tu/tu_draft_v2.hip`. */
ResultadoFabricaExecutor criar_publicar_lote_v2_hip(const ParamPublicarLoteFabrica& p);
/** Constrói `ExecutorPublicarLoteHIP<3>` em `tu/tu_draft_v3.hip`. */
ResultadoFabricaExecutor criar_publicar_lote_v3_hip(const ParamPublicarLoteFabrica& p);
/** Constrói `ExecutorPublicarLoteHIP<4>` em `tu/tu_draft_v4.hip`. */
ResultadoFabricaExecutor criar_publicar_lote_v4_hip(const ParamPublicarLoteFabrica& p);

/** Constrói `ExecutorAdaptativoB1HIP` em `tu/tu_adaptativo_dflash2.hip`. */
ResultadoFabricaAdaptativoB1 criar_adaptativo_b1_hip(const ParamAdaptativoB1Fabrica& p);

/** Constrói `ExecutorDFlash2HIP` em `tu/tu_adaptativo_dflash2.hip`. */
ResultadoFabricaDFlash2 criar_dflash2_hip(const ParamDFlash2Fabrica& p);

/** Retorno da fábrica de `TorreVisaoServeHIP` com o validador de grades para a linha `imagem`. */
struct ResultadoFabricaTorreVisao {
    std::unique_ptr<TorreVisaoServe> torre;
    std::function<std::string(const std::vector<std::array<uint32_t, 3>>&)> motivo_recusa;
};

/** Consulta se a base MXFP4 da cabeça podada do draft está ativa (`tu/tu_draft_v1.hip`). */
bool cabeca_draft_mxfp4_ativa_hip();
/** Retorna a quantidade alvo de linhas da base MXFP4 da cabeça podada (`tu/tu_draft_v1.hip`). */
int32_t cabeca_draft_mxfp4_linhas_alvo_hip(int32_t total_base);
/** Seleciona os índices da base MXFP4 da cabeça podada (`tu/tu_draft_v1.hip`). */
std::vector<int32_t> selecionar_indices_base_cabeca_mxfp4_hip(const std::vector<int32_t>& ids_base, int32_t n_base);

/** Constrói `TorreVisaoServeHIP` em `tu/tu_visao_qwen.hip`. */
ResultadoFabricaTorreVisao criar_torre_visao_serve_hip(
    const std::filesystem::path& shard, uint32_t linhas_max);

}  // namespace megakernel::host_win
