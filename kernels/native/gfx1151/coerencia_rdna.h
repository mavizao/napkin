// PORTE-395 F4 (gfx1151, RDNA 3.5, wave32): equivalentes RDNA dos sítios de hardware que o kernel persistente herdou
// do CDNA (gfx942). Responsabilidades:
//   - identidade do CTA: o gfx11 não tem HW_REG_XCC_ID (um L2 só, sem XCD) nem HW_REG_HW_ID; o equivalente é o
//     HW_REG_HW_ID1 (WAVE_ID[4:0], SIMD_ID[9:8], WGP_ID[13:10], SA_ID[16], SE_ID[20:18]). O "XCC" passa a ser
//     sempre 0; em WGP mode (padrão do gfx1151) o workgroup ocupa um WGP e as waves dele podem estar nos dois CUs do
//     WGP;
//   - espera de contadores: no gfx11 o s_waitcnt tem outra codificação (expcnt[2:0], lgkmcnt[9:4], vmcnt[15:10]) e o
//     vmcnt não conta mais as gravações, que têm o contador próprio vscnt (s_waitcnt_vscnt). O 0x0F70 do gfx9
//     ("vmcnt(0)") vira 0x03F7, e toda espera que no gfx9 incluía as gravações (s_waitcnt 0, "vmcnt(0)" depois de
//     stores) ganha o s_waitcnt_vscnt null, 0;
//   - coerência (LLVM AMDGPUUsage, Memory Model GFX10-GFX11; sequências conferidas no hipcc -S da stack em
//     docs/PLATAFORMA-395.md §4.5): o L2 é único e é o ponto de coerência do agente. Release de agente = esperar
//     vmcnt/vscnt em 0 (o L0 é write-through, não há buffer_wbl2); acquire de agente = buffer_gl1_inv +
//     buffer_gl0_inv depois da carga. sc0/sc1/nt do CDNA viram glc/dlc/slc (tabela da §4.5): load com glc ignora o
//     L0, dlc o L1 do array, slc marca streaming no L2.
// O que é conta (MFMA, FP8, DPP de 64 lanes) não está aqui: é da F3 (stubs em stubs_f3.h).
// @package megakernel.native.gfx1151
// @llmdoc Header do alvo gfx1151 (o diretório native/gfx1151 só compila para ele). Incluído no início do
//   persistente.hip, antes de qualquer corpo ou do despacho; as funções são __device__ e não geram código no host.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

// Código de s_waitcnt (simm16 do gfx11) que espera só as cargas (vmcnt = 0; expcnt = 7 e lgkmcnt = 63 sem espera).
// Equivale ao 0x0F70 do gfx9 para as cargas; as gravações ficam para o s_waitcnt_vscnt.
#define MK_RDNA_WAITCNT_VMCNT0 0x03F7
// Espera tudo o que o s_waitcnt 0 do gfx9 esperava: cargas, exportações, LDS/escalar e as gravações (vscnt).
#define MK_RDNA_ASM_ESPERA_TUDO "s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0"
// Espera só as gravações (equivalente, para stores, ao "s_waitcnt vmcnt(0)" do gfx9).
#define MK_RDNA_ASM_ESPERA_GRAVACOES "s_waitcnt_vscnt null, 0x0"

namespace megakernel::rdna {
// Sem XCD no gfx1151: todo CTA está no "XCC" 0 (um L2 só).
inline constexpr uint32_t XCC_UNICO=0;
// Lanes por wave no gfx1151 (wave32). O despacho do modo CADEIA foi escrito para duas waves de 64 no bloco de 128:
// no gfx1151 o papel "wave 0" (threads 0..63, poll das bandeiras) são as waves 0 e 1, com o erro agregado na LDS, e o
// papel "wave 1" das tabelas (PONTEIROS, PAR-ANTECIPADO, PAR-JUNTO) é só a wave 2 (threads 64..95), com 2 itens por
// lane (k = l e l + 32) para as 64 entradas; a wave 3 (96..127) só entra na pré-carga e nas barreiras.
inline constexpr uint32_t ONDA=32;
inline constexpr uint32_t ITENS_POR_LANE=64/ONDA;

/**
 * HW_REG_HW_ID1 da wave (identidade física: wave, SIMD, WGP, SA, SE).
 *
 * @return uint32_t valor cru do registrador (layout no cabeçalho do arquivo)
 * @llmdoc Substitui o HW_REG_HW_ID do gfx9 nos registros de calibração e no diagnóstico de bordas; quem lê o
 *   registro no host decodifica pelos campos do gfx11, não pelos do gfx9.
 */
__device__ __forceinline__ uint32_t hw_id1() {
    uint32_t v;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(v));
    return v;
}

/**
 * Espera todos os contadores, inclusive o das gravações (equivalente ao s_waitcnt 0 do gfx9).
 *
 * @return void
 * @llmdoc Usado onde o CDNA usava __builtin_amdgcn_s_waitcnt(0) ou "s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)": no
 *   gfx11 esses não esperam as gravações. Com as gravações confirmadas no L2 (ponto de coerência do agente), a
 *   espera é também a metade release de agente da wave (não há writeback de L2 a fazer).
 */
__device__ __forceinline__ void esperar_tudo() {
    asm volatile(MK_RDNA_ASM_ESPERA_TUDO ::: "memory");
}
}  // namespace megakernel::rdna
