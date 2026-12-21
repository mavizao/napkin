// F2-ANEL: anel de cargas em voo para corpos latência-limitados (uma ida à memória por passo MFMA/VALU).
// Corpos com o anel, pelo bit que os identifica na F2-ANEL:
//   1 GSU_FATIA CORPO 2 (r72_lsu4_duas_cadeias -> f2_gsu_duas_cadeias_anel; anel_gemm_f2.h, gemm_hc_gsu_r72.h)
//   2 GEMM_HC_BF16 up N10240/K320 M3-8 CORPO 2 (r67_lsu4_cauda -> r67_lsu4_cauda_k320_anel; anel_gemm_f2.h)
//   4 GDN_ATUALIZAR MACDECAY T4 CORPO 9 (executar_gdn_atualizar_rapido -> ..._anel, corpos_r67.h)
//   8 MOE_PROJECOES CORPO 40 M>1 (r78_lsu4_duas_cadeias -> r78_lsu4_duas_cadeias_anel; anel_gemm_f2.h,
//     moe_composto_device.h)
// Técnica do anel R92 (moe_composto_device.h) e da máscara R68 (operacoes.h): o passo t+D-1 é emitido antes
// de consumir o passo t (D-1 passos em voo), laço desenrolado (papel fixo de cada buffer, sem mover registrador
// com carga pendente, sem aresta de volta para a inserção de s_waitcnt), cargas sem desvio em volta (linha/coluna
// fora da faixa lê um endereço válido e a máscara zera o operando NO CONSUMO — os mesmos bits {} do corpo de
// produção) e acesso global explícito (global_load: uma carga flat conta também em lgkmcnt e a espera de um
// ds_read/s_load esperaria o anel). A sequência de MFMA/VALU por acumulador é a do corpo de produção, na mesma
// ordem: só muda QUANDO cada operando é carregado (D-R60-1: bits idênticos exigem a prova A/B GPU).
// Sem dependências além de dimensoes_modelo.h (só constantes): o anel e os mapas de índice compilam também no host
// (tests/test_anel_cargas_f2.py).
//
// Responsabilidades:
//   - o anel genérico de P passos e D buffers (f2::anel);
//   - os mapas passo -> índice dos corpos com o anel (GSU, up do HC, projeções do MoE, MACDECAY da GDN);
//   - os acessos globais explícitos do device (f2::ld, f2::st e as variantes com deslocamento uniforme).
//
// @package megakernel.native.gfx1151
// @llmdoc O K do MoE (MOE_K) vem de dimensoes_modelo.h e o número de passos sai dele (blocos de 512, sem cauda;
//     static_assert de divisão exata). O K do up (UP_K = 320) fica literal: up_k é um bloco principal de 256 mais a
//     cauda K16 (16 + 4 passos), e UP_K é a guarda que manda a forma ao corpo com o anel (gemm_bf16_vetorial_r67.h,
//     b_corpo_hc.h e despacho_r57.h); com outro posto do HC a forma não casa e o corpo de produção atende.
#pragma once
#include <cstdint>
#include "dimensoes_modelo.h"
#if defined(__HIPCC__)
#define F2_HD __host__ __device__
#else
#define F2_HD
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define F2_AI __device__ __attribute__((always_inline)) inline
#define F2_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#else
#define F2_AI inline
#define F2_SCHED_BARRIER() ((void)0)
#endif
namespace megakernel::f2 {
// Anel de P passos e D buffers (D>=1; D=1 = carga e consumo do mesmo passo em sequência, sem cargas em voo).
// carregar(x,t) emite as cargas do passo t; consumir(x,t) consome o passo t. O sched_barrier impede o
// escalonador de antecipar as cargas dos passos seguintes (pressão de VGPR) ou de afundar o consumo.
template<uint32_t P,uint32_t D,class Buf,class Carregar,class Consumir>
F2_AI void anel(Carregar carregar,Consumir consumir) {
    static_assert(D>=1 && P>=1,"F2 ring requires D>=1 and P>=1");
    Buf x[D];
    #pragma unroll
    for(uint32_t t=0;t+1<D && t<P;++t)carregar(x[t],t);
    #pragma unroll
    for(uint32_t t=0;t<P;++t) {
        if(t+D-1<P)carregar(x[(t+D-1)%D],t+D-1);
        consumir(x[t%D],t);
        F2_SCHED_BARRIER();
    }
}
// ---- mapas passo -> índices (os mesmos laços dos corpos de produção, linearizados) ----
// GSU (r72_lsu4_duas_cadeias): passo t = (bloco t/PASSOS da fatia, step t%PASSOS); offset K do lane-group 0.
template<uint32_t PASSOS>
F2_HD constexpr uint32_t gsu_offset(uint32_t t) {
    return (t/PASSOS)*(PASSOS*64u)+32u*((t%PASSOS)/2u)+4u*((t%PASSOS)%2u);
}
// Up K320/bloco256 LSU4 (r67_lsu4_cauda): 20 passos com carga — 16 principais (step t/4, split t%4;
// k = 64*split + 32*(step/2) + 4*(step%2) + 8*(lane/16)) e 4 de cauda (it = t-16, split 0;
// k = 256 + 16*it + 4*(lane/16)); as cadeias 1..3 da cauda têm k >= 320 (operandos {} no corpo de produção).
inline constexpr uint32_t UP_K=320,UP_PASSOS=20,UP_PRINCIPAIS=16;
F2_HD constexpr uint32_t up_split(uint32_t t) { return t<UP_PRINCIPAIS ? t%4u : 0u; }
F2_HD constexpr uint32_t up_k(uint32_t t,uint32_t grupo) {
    return t<UP_PRINCIPAIS ? 64u*(t%4u)+32u*((t/4u)/2u)+4u*((t/4u)%2u)+8u*grupo : 256u+16u*(t-UP_PRINCIPAIS)+4u*grupo;
}
// MoE projeções (r78_lsu4_duas_cadeias, K2560 = 5 blocos 512, sem cauda): passo t = (bloco t/8, step t%8).
inline constexpr uint32_t MOE_K=dimensoes_modelo::OCULTO,MOE_PASSOS=(MOE_K/512u)*8u;
static_assert(MOE_K%512u==0,"MoE projections with the ring: K in blocks of 512, no tail");
F2_HD constexpr uint32_t moe_offset(uint32_t t) { return gsu_offset<8>(t); }
// GDN MACDECAY T4 (executar_gdn_atualizar_rapido): 64 passos, os 32 da predição (kk = t) e os 32 da saída MAC
// (kk = t-32); cada passo lê as linhas r, r+32, r+64, r+96 da coluna (r = bitrev5(kk)).
inline constexpr uint32_t GDN_PASSOS=64,GDN_FOLHAS=32;
F2_HD constexpr uint32_t gdn_linha(uint32_t t,uint32_t m) {
    const uint32_t kk=t%GDN_FOLHAS;
    uint32_t r=0;
    for(uint32_t b=0;b<5;++b)r|=((kk>>b)&1u)<<(4u-b);
    return r+32u*m;
}
}  // namespace megakernel::f2
#if defined(__HIP_DEVICE_COMPILE__)
namespace megakernel::f2 {
// Acesso global explícito (address_space 1): global_load/global_store em vez de flat.
template<class T> F2_AI T ld(const void* p) { return *(const __attribute__((address_space(1))) T*)(p); }
template<class T> F2_AI void st(void* p,T v) { *(__attribute__((address_space(1))) T*)(p)=v; }
// Ponteiro uniforme na tarefa em SGPR (readfirstlane): as cargas/escritas viram global_* v_off, s[base] (endereço
// = base escalar + deslocamento de 32 bits por lane), sem pares de VGPR de 64 bits por endereço.
F2_AI uint64_t uniforme(const void* p) {
    const uint64_t v=reinterpret_cast<uint64_t>(p);
    return uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(v)))))|
           (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(v>>32)))))<<32);
}
template<class T> F2_AI T ld_off(uint64_t base,uint32_t off) {
    return *(const __attribute__((address_space(1))) T*)(base+uint64_t(off));
}
template<class T> F2_AI void st_off(uint64_t base,uint32_t off,T v) {
    *(__attribute__((address_space(1))) T*)(base+uint64_t(off))=v;
}
}  // namespace megakernel::f2
#endif
