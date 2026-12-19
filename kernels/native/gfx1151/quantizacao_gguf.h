// Desquantização experimental isolada; não integra dispatcher/bancos da fase C.
// Formatos/tabelas reutilizados deliberadamente do GGML MIT, pin99b95488.
// Licença e fontes originais: referencias/ggml-quantizacao-gguf/.
#pragma once
#include <cstdint>
#include <cstddef>
namespace megakernel::gguf {
struct PedidoGGUF {
    uint64_t entrada, saida, elementos;
    uint32_t tipo, reservado;
};
static_assert(sizeof(PedidoGGUF)==32);
}

#if defined(__HIP__)
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "../../referencias/ggml-quantizacao-gguf/ggml__src__ggml-common.h"

namespace megakernel::gguf {
static_assert(sizeof(block_iq4_xs)==136 && offsetof(block_iq4_xs,qs)==8);
static_assert(sizeof(block_iq4_nl)==18 && sizeof(block_iq3_s)==110);
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q6_K)==210);

__device__ __forceinline__ float iq4_xs(const block_iq4_xs& x,uint32_t j) {
    const uint32_t grupo=j/32;
    const int escala=((x.scales_l[grupo/2]>>(4*(grupo%2)))&15) |
                     (((x.scales_h>>(2*grupo))&3)<<4);
    const float d=__half2float(x.d)*(escala-32);
    const uint8_t q=x.qs[16*grupo+j%16];
    return d*kvalues_iq4nl[(j%32<16)?(q&15):(q>>4)];
}

__device__ __forceinline__ float iq4_nl(const block_iq4_nl& x,uint32_t j) {
    const uint8_t q=x.qs[j%16];
    return __half2float(x.d)*kvalues_iq4nl[j<16?(q&15):(q>>4)];
}

__device__ __forceinline__ float iq3_s(const block_iq3_s& x,uint32_t j) {
    const uint32_t grupo=j/32,l=(j%32)/8,j8=j%8;
    const uint32_t qual=j8/4;
    const uint32_t indice=x.qs[8*grupo+2*l+qual] |
                         ((uint32_t(x.qh[grupo])<<(8-2*l-qual))&256);
    const uint32_t valor=(iq3s_grid[indice]>>(8*(j8%4)))&255;
    const float d=__half2float(x.d)*(1+2*((x.scales[grupo/2]>>(4*(grupo%2)))&15));
    return (d*valor)*(x.signs[4*grupo+l]&(1u<<j8)?-1.f:1.f);
}

__device__ __forceinline__ float q6_k(const block_q6_K& x,uint32_t j) {
    const uint32_t metade=j/128,grupo=(j%128)/32,l=j%32;
    const uint8_t baixo=x.ql[64*metade+l+32*(grupo%2)];
    const int q=((grupo<2?(baixo&15):(baixo>>4)) |
                 (((x.qh[32*metade+l]>>(2*grupo))&3)<<4))-32;
    return (__half2float(x.d)*x.scales[8*metade+l/16+2*grupo])*q;
}

__device__ __forceinline__ float valor(const uint8_t* raw,uint32_t tipo,uint64_t i) {
    switch(tipo) {
        case 0:return reinterpret_cast<const float*>(raw)[i];
        case 30:return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(raw)[i])<<16);
        case 8:{const auto& b=reinterpret_cast<const block_q8_0*>(raw)[i/32];return b.qs[i%32]*__half2float(b.d);}
        case 14:return q6_k(reinterpret_cast<const block_q6_K*>(raw)[i/256],i%256);
        case 20:return iq4_nl(reinterpret_cast<const block_iq4_nl*>(raw)[i/32],i%32);
        case 21:return iq3_s(reinterpret_cast<const block_iq3_s*>(raw)[i/256],i%256);
        case 23:return iq4_xs(reinterpret_cast<const block_iq4_xs*>(raw)[i/256],i%256);
        default:return 0.f; // Admissão HOST recusa tipos fora do contrato.
    }
}
}
#endif
