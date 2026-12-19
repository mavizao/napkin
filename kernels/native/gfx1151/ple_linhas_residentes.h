// Protocolo readonly de linhas PLE residentes; IDs globais nao sao slots.
#pragma once
#include <cstdint>
#include <cstddef>
#include "runtime_hip.h"
#if defined(__HIP__)
#define MK_PLE_HD __host__ __device__
#else
#define MK_PLE_HD
#endif
namespace megakernel::ple_linhas {
constexpr uint32_t PREFIXO=0x20000, MAGIC=0x31524c50, SCHEMA=1, MAX_SLOTS=128;
struct Header {
    uint32_t magic,schema;
    uint64_t linhas_logicas,slots;
    uint32_t colunas,reservado;
};
static_assert(sizeof(Header)==32 && offsetof(Header,linhas_logicas)==8 && offsetof(Header,colunas)==24);
MK_PLE_HD constexpr bool tipo(uint32_t dtype) {return (dtype&0xffff0000u)==PREFIXO && (dtype&0xffffu);}
MK_PLE_HD constexpr uint32_t effectivecolumns(uint32_t dtype) {return tipo(dtype)?dtype&0xffffu:0;}
MK_PLE_HD constexpr uint64_t slots(const VinculoGPU& v) {
    const auto cols=effectivecolumns(v.dtype);
    return cols && v.elementos && v.elementos%cols==0 && v.elementos/cols<=MAX_SLOTS ? v.elementos/cols:0;
}
MK_PLE_HD constexpr uint64_t bytes(const VinculoGPU& v) {
    const auto n=slots(v);return n ? sizeof(Header)+n*8+v.elementos*4:0;
}
MK_PLE_HD constexpr bool valido(const VinculoGPU& v) {
    const auto n=bytes(v);return n && v.imutavel==1 && v.endereco && v.endereco%8==0 && n<=UINT64_MAX-v.endereco;
}
MK_PLE_HD constexpr bool conferir_header(const Header& h,const VinculoGPU& v) {
    return valido(v) && h.magic==MAGIC && h.schema==SCHEMA && !h.reservado &&
        h.linhas_logicas && h.linhas_logicas<=INT64_MAX && h.slots==slots(v) && h.colunas==effectivecolumns(v.dtype);
}
MK_PLE_HD inline const int64_t* ids(const Header* h) {return reinterpret_cast<const int64_t*>(h+1);}
MK_PLE_HD inline const float* rows(const Header* h) {return reinterpret_cast<const float*>(ids(h)+h->slots);}
MK_PLE_HD inline uint64_t slot(const Header* h,int64_t id) {
    if(id<0 || uint64_t(id)>=h->linhas_logicas)return UINT64_MAX;
    for(uint64_t i=0;i<h->slots;++i)if(ids(h)[i]==id)return i;
    return UINT64_MAX;
}
MK_PLE_HD inline bool conferir_conteudo(const Header* h,const VinculoGPU& v) {
    if(!h || !conferir_header(*h,v))return false;
    uint64_t ativos=0;
    for(uint64_t i=0;i<h->slots;++i) {
        const auto id=ids(h)[i];
        if(id==-1) {
            // Padding exige +0 literal, inclusive recusando -0/NaN.
            const auto* bits=reinterpret_cast<const uint32_t*>(rows(h)+i*h->colunas);
            for(uint32_t col=0;col<h->colunas;++col)if(bits[col])return false;
        } else {
            if(id<0 || uint64_t(id)>=h->linhas_logicas)return false;
            for(uint64_t j=0;j<i;++j)if(ids(h)[j]==id)return false;
            ++ativos;
        }
    }
    return ativos!=0;
}
}
#undef MK_PLE_HD
