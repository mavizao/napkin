// FLAT-GLOBAL (só o módulo GPU): ponteiros de dados vindos de inteiros (vínculos, slots do
// PROF-TAREFA, endereços do ConfigRuntime) passam a nascer no espaço global (addrspace 1). O InferAddressSpaces do
// LLVM propaga isso a todos os usos dentro da função: o compilador emite global_load/global_store (só vmcnt) em vez de
// flat_load/flat_store (vmcnt + lgkmcnt, drenados a cada uso). Os buffers vinculados são sempre memória global do
// dispositivo (nunca LDS nem scratch), então o endereço e os bytes acessados são os mesmos: bits iguais por construção.
// Mecanismo central: reinterpret_cast<T*>(inteiro) vira inttoptr em addrspace(1) + addrspacecast para o genérico;
// qualquer outro reinterpret_cast (ponteiro -> ponteiro, referências) fica exatamente como era.
#pragma once
#include <cstdint>
#include <type_traits>
namespace mk_flat_global {
template<class To, class From> __host__ __device__ __forceinline__ To rc(From&& x) {
    using F = std::remove_cv_t<std::remove_reference_t<From>>;
    if constexpr (std::is_pointer_v<To> && std::is_integral_v<F> && sizeof(F) == 8) {
#if defined(__HIP_DEVICE_COMPILE__)
        using P = std::remove_pointer_t<To>;
        return (To)(__attribute__((address_space(1))) P*)(x);
#else
        return reinterpret_cast<To>(x);
#endif
    } else {
        return reinterpret_cast<To>(static_cast<From&&>(x));
    }
}
}  // namespace mk_flat_global
#define reinterpret_cast ::mk_flat_global::rc
