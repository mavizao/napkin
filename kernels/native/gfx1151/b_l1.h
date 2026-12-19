// B-L1 (docs/P2-CANDIDATOS.md, seção B-L1): invalidação seletiva do vL1D no
// modo cadeia da calibração (B-EXP). Sem `buffer_inv sc1` no acquire da cadeia:
//   - dado DINÂMICO (escrito durante o passo: temporário/estado; vínculo imutavel==0) é lido por load sc1 (escopo agent,
//     não acerta no vL1D). Seguro por padrão: o build põe sc1 em TODA load global/flat sem escopo
//     (runtime/isa_b_l1_mi300.py), então qualquer load não classificada fica sc1;
//   - dado ESTÁTICO (peso/entrada: vínculo imutavel==1, que o grafo e os validadores device recusam como destino de
//     escrita) é lido pelo acessor `ld_est` = load atômica relaxada de escopo WORKGROUP = `global_load ... sc0`, que
//     acerta no vL1D (workgroup num CU só, sem tgsplit). Convenção verificável no ISA: as ops de memória só com sc0
//     só podem aparecer nas funções listadas em
//     isa_b_l1_mi300.LOADS_ESTATICAS, cujos validadores exigem imutavel==1 no vínculo do peso;
//   - store LOCAL (`st_local`, escopo workgroup = `global_store ... sc0`, sem write-through no L2): só a fatia GSU
//     intra-XCD da cadeia (parciais lidos apenas pela soma, no mesmo XCD), quando o HOST marcou a entrada como local e
//     o modo tem o bit 128. Fora disso (outras entradas) b_l1_local == 0 e a store é a de produção (sc1 por patch).
// Uso: corpos HC (gemm_hc_gsu_r72.h, anel_gemm_f2.h, hc_up_misturar_fusao.h, hc_residual_rapido_r72.h) e a cadeia
// (despacho_r57.h).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include <cstdint>
// 1 só durante o corpo de uma entrada da cadeia marcada como produtora local (thread 0 grava antes da barreira que
// precede o corpo; 0 nas demais entradas).
__shared__ uint32_t b_l1_local;
namespace megakernel::b_l1 {
// Peso (estático, imutavel==1): load de 8 bytes cacheável no vL1D (global_load_dwordx2 ... sc0).
template<class T> __device__ __attribute__((always_inline)) inline T ld_est(const void* p) {
    static_assert(sizeof(T)==8,"ld_est: 8 bytes");
    const uint64_t v=__hip_atomic_load((const __attribute__((address_space(1))) uint64_t*)(p),
                                       __ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
    return __builtin_bit_cast(T,v);
}
// Store local (fatia GSU intra-XCD): global_store_dword ... sc0 (fica no L2 do XCD; mesmo valor).
__device__ __attribute__((always_inline)) inline void st_local(float* p,float v) {
    __hip_atomic_store((__attribute__((address_space(1))) uint32_t*)(p),__builtin_bit_cast(uint32_t,v),
                       __ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
}
}  // namespace megakernel::b_l1
