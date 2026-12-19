// Extensão experimental readonly da VinculoGPU24; não altera o MKG1.
#pragma once
#include <cstdint>
#include "runtime_hip.h"
#if defined(__HIP__)
#include "quantizacao_gguf.h"
#endif
#if defined(__HIP__)
#define MK_GGUF_HD __host__ __device__
#else
#define MK_GGUF_HD
#endif
namespace megakernel::gguf_vinculos {
constexpr uint32_t PREFIXO=0x100;
MK_GGUF_HD constexpr bool tipo(uint32_t dtype) {
    switch(dtype) {case PREFIXO+0:case PREFIXO+8:case PREFIXO+14:
        case PREFIXO+20:case PREFIXO+21:case PREFIXO+23:case PREFIXO+30:return true;}
    return false;
}
MK_GGUF_HD constexpr uint32_t valores_bloco(uint32_t dtype) {
    switch(dtype) {case PREFIXO+0:case PREFIXO+30:return 1;
        case PREFIXO+8:case PREFIXO+20:return 32;
        case PREFIXO+14:case PREFIXO+21:case PREFIXO+23:return 256;}
    return 0;
}
MK_GGUF_HD constexpr uint32_t bytes_bloco(uint32_t dtype) {
    switch(dtype) {case PREFIXO+0:return 4;case PREFIXO+8:return 34;
        case PREFIXO+14:return 210;case PREFIXO+20:return 18;
        case PREFIXO+21:return 110;case PREFIXO+23:return 136;
        case PREFIXO+30:return 2;}
    return 0;
}
MK_GGUF_HD constexpr uint32_t alinhamento(uint32_t dtype) {
    return tipo(dtype) ? (dtype==PREFIXO ? 4u:2u):0u;
}
// Zero recusa forma vazia, bloco parcial, tipo desconhecido e overflow.
MK_GGUF_HD constexpr uint64_t bytes(uint32_t dtype,uint64_t elementos) {
    const auto q=valores_bloco(dtype),b=bytes_bloco(dtype);
    return q && elementos && elementos%q==0 && elementos/q<=UINT64_MAX/b ? elementos/q*b:0;
}
MK_GGUF_HD constexpr bool valido(const VinculoGPU& v) {
    const auto a=alinhamento(v.dtype);const auto n=bytes(v.dtype,v.elementos);
    return a && n && v.imutavel==1 && v.endereco && v.endereco%a==0 && n<=UINT64_MAX-v.endereco;
}
#if defined(__HIP__)
__device__ __forceinline__ float carregar(const VinculoGPU& v,uint64_t i) {
    return gguf::valor(reinterpret_cast<const uint8_t*>(v.endereco),v.dtype-PREFIXO,i);
}
#endif
}

#undef MK_GGUF_HD
