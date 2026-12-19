// SC1-PESOS: acessor da carga de PESO readonly (vínculo imutavel==1). Neste alvo ld<WP> é a derreferência comum
// para qualquer WP: a load não leva marca, e o B-L1 (runtime/isa_b_l1_mi300.py) põe `sc1` nela como em toda load
// global/flat sem escopo.
#pragma once
#if defined(__HIP_DEVICE_COMPILE__)
namespace megakernel::sc1_pesos {
template<bool WP,class T> __device__ __attribute__((always_inline)) inline T ld(const T* p) {
    return *p;
}
template<bool WP,class T> __device__ __attribute__((always_inline)) inline T ld(const __attribute__((address_space(1))) T* p) {
    return *p;
}
}  // namespace megakernel::sc1_pesos
#endif
