/**
 * Unidade de tradução HIP dedicada ao draft e à publicação em lote com `V = 4`.
 *
 * Responsabilidades:
 * - compilar em paralelo os kernels `ExecutorDraftLoteHIP<4, 0>` e `ExecutorPublicarLoteHIP<4>`;
 * - implementar `criar_draft_lote_v4_hip` e `criar_publicar_lote_v4_hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen. O re-draft fundido só
 *   existe com uma vaga; com várias, ele vai avulso (`ExecutorRedraftAvulsoHIP`).
 */
#define MK395_MOTOR_DLL 1
#include "fabricas_draft_lote.h"

namespace megakernel::host_win {

ResultadoFabricaExecutor criar_draft_lote_v4_hip(const ParamDraftLoteFabrica& p) { return fabricar_draft_lote<4>(p); }

ResultadoFabricaExecutor criar_publicar_lote_v4_hip(const ParamPublicarLoteFabrica& p) {
    return fabricar_publicar_lote<4>(p);
}

}  // namespace megakernel::host_win
