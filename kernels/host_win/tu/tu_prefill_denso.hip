/**
 * Unidade de tradução HIP dedicada aos GEMMs densos/HC de bloco do prefill (`gemm_denso.h` / `lancador_denso.h`).
 *
 * Responsabilidades:
 * - compilar em paralelo os 30 kernels WMMA `gemm_denso_blocos` e os 5 lançadores públicos de `prefill_denso`,
 *   tirando o maior gargalo de tempo de compilação de `mk395_motor_hip.hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen.
 */
#define MK395_MOTOR_DLL 1
#define MK395_DEFINIR_LANCADOR_DENSO 1
#include "../../native/gfx1151/prefill_denso/lancador_denso.h"
