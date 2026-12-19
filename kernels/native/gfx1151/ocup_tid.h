// OCUPACAO (docs/P2-CANDIDATOS.md, seção OCUPACAO): threadIdx opaco ao laço persistente.
// Sob teto de registradores, o compilador içava para fora do laço do despacho os índices derivados do
// threadIdx de todos os corpos inline e os mantinha vivos (spill); o reload de scratch dentro de um corpo com anel
// drena o vmcnt. Aqui threadIdx.x = workitem_id + um zero lido da LDS: o laço do despacho tem chamadas que podem
// escrever memória, então a carga não sai do laço e os derivados são recalculados por corpo (dentro do corpo, sem
// chamadas, o LICM ainda os sobe até o início do corpo). Só índices: mesma aritmética, mesmos bits.
#pragma once
#include <hip/hip_runtime.h>
__shared__ uint32_t mk_ocup_zero;
struct MkOcupTid { uint32_t x, y, z; };
__device__ __forceinline__ MkOcupTid mk_ocup_tid() {
    const uint32_t z = mk_ocup_zero;
    return MkOcupTid{__builtin_amdgcn_workitem_id_x() + z, __builtin_amdgcn_workitem_id_y() + z,
                     __builtin_amdgcn_workitem_id_z() + z};
}
// Zero opaco: a instrução escreve zero em todos os lançamentos (não depende de relógio/estado),
// mas o compilador não conhece o valor da saída do asm e não dobra a leitura da LDS no laço.
#define MK_OCUP_TID_INICIAR() do { if (__builtin_amdgcn_workitem_id_x() == 0) { \
    uint32_t zero; asm volatile("v_mov_b32 %0, 0" : "=v"(zero) :: "memory"); mk_ocup_zero = zero; \
} __syncthreads(); } while (0)
#define MK_OCUP_AUX_INICIAR() MK_OCUP_TID_INICIAR()
#define threadIdx mk_ocup_tid()
