/**
 * Unidade de tradução HIP dedicada à torre de visão Qwen (`TorreVisaoServeHIP`).
 *
 * Responsabilidades:
 * - compilar em paralelo os kernels da torre de visão (`torre_visao_device.h` / `torre_visao_hip.h`);
 * - implementar `criar_torre_visao_serve_hip`.
 *
 * @package megakernel.host_win.tu
 * @llmdoc Compilada como objeto independente (`-c`) em `napkin/build.py` para os modelos Qwen.
 */
#define MK395_MOTOR_DLL 1
#include "../fabricas_executores_hip.h"
#include "../torre_visao_serve_hip.h"

namespace megakernel::host_win {

ResultadoFabricaTorreVisao criar_torre_visao_serve_hip(
    const std::filesystem::path& shard, uint32_t linhas_max) {
    auto ptr = std::make_unique<TorreVisaoServeHIP>(shard, linhas_max);
    auto* raw = ptr.get();
    ResultadoFabricaTorreVisao r{};
    r.motivo_recusa = [raw](const std::vector<std::array<uint32_t, 3>>& grades) {
        return raw->motivo_recusa(grades);
    };
    r.torre = std::move(ptr);
    return r;
}

}  // namespace megakernel::host_win
