// MOTOR-RESIDENTE (opção 1 da motor-residente-r1): o que o residente dos pesos (residente_pesos.exe) e o motor
// trocável (mk395_motor.dll, o mk395_host compilado como DLL) precisam concordar sobre os bancos de peso.
// Responsabilidades:
//   1. índices dos bancos de peso do plano, na ordem de alocação do serve;
//   2. trazer a ABI da troca (interface_motor.h).
// @package megakernel.host_win
// @llmdoc Só C++ padrão + o plano de leiaute_pesos.h/carregador_pesos.h; nenhuma chamada HIP aqui. A interface só vale
//   no residente e na DLL do motor, que saem da mesma receita e do mesmo commit.
#pragma once
#include <cstdint>
#include <vector>
#include "carregador_pesos.h"
#include "interface_motor.h"

namespace megakernel::host_win {

/**
 * Índices dos bancos de peso do plano, na ordem de alocação do serve.
 *
 * @param p plano montado
 * @return std::vector<uint32_t> índices em Plano::bancos com classe "peso"
 * @llmdoc É o mesmo filtro do serve no mk395_host (bancos=completo: só a classe peso), e o residente aloca os bancos
 *   nesta ordem; o motor os adota na ordem do seu do_plano, sem conferir uma lista contra a outra.
 */
inline std::vector<uint32_t> indices_bancos_peso(const Plano& p) {
    std::vector<uint32_t> r;
    for(uint32_t i=0;i<p.bancos.size();++i) if(p.bancos[i].classe=="peso") r.push_back(i);
    return r;
}

}  // namespace megakernel::host_win
