// PROF-TAREFA (P2-CANDIDATOS §16): custo fixo DENTRO das tarefas pequenas do caminho crítico (fatia/soma GSU do
// HC down, up+misturar, combine+norma e a densa BF16 da GDN). Só muda de onde vêm os ponteiros: mesmos endereços,
// mesmas cargas de dados, mesmas contas na mesma ordem (bits idênticos).
//
// Bit 1 (DESCRITOR_RESOLVIDO). ISA do pacote (llvm-objdump do persistente): os corpos recebem c e t por referência
// (VGPR) e resolvem cada ponteiro em três idas dependentes, todas flat (contam também em lgkmcnt, então cada espera
// de parâmetro na LDS espera também essas cargas): t.acessos_inicio -> acessos[a].buffer/inicio -> vinculos[b].endereco
// -> 1ª carga de dado. Com o bit, o HOST grava na cópia GPU de cada TarefaGPU (reservados[0..11]; o MKG1 e o GrafoHost
// continuam com zeros e com a conferência de reservados nulos) o endereço do vínculo e o início dos acessos 0..2:
//   reservados[4k+0..1] = vinculos[acessos[acessos_inicio+k].buffer].endereco, reservados[4k+2..3] = inicio(acesso k).
// Acesso k >= acessos_quantidade (ou buffer >= nbuffers) fica com zeros. A linha de 128 B do descritor já está no
// vL1D do CU (a admissão leu parametros_inicio/quantidade dela na 1ª ida), então o corpo troca as idas ao L2/MALL de
// acessos e vínculos por uma carga global (só vmcnt) que acerta o L1, emitida junto com as demais.
// Contrato: os validadores dos corpos que leem os slots (memo da prevalidação ou admissão) conferem, na GPU, que os
// slots são iguais ao que acessos/vínculos dão (endereço e início, zeros além de acessos_quantidade). No gfx1151 são
// contrato_gemm_gdn_densa (densa BF16 da GDN) e os validadores HC que passam por MK_PT_CONFERE (combine+norma,
// up+misturar e fatia/soma GSU), em operacoes.h. Divergência é DESCRITOR_INVALIDO, como qualquer descritor fora do contrato. Os vínculos de um child não mudam depois da captura
// (descritores do frame iguais aos de origem, FORA-2).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e o contrato estão no comentário de abertura acima.
#pragma once
#include <cstdint>
#include "runtime_hip.h"

namespace megakernel::prof_tarefa {
inline constexpr uint32_t DESCRITOR_RESOLVIDO=1;
// Bit 32 (P5-DESPACHO, L1): despacho direto das demais classes do caminho crítico (GDN densa in_proj/out_proj, conv,
// MoE) na cabeça de executar(); dessas classes, no gfx1151 só a densa BF16 da GDN lê os ponteiros dos acessos 0..2
// dos slots do bit 1 (exige 1|2|4; os corpos W8A16 e W4A16 usam acessos e vínculos). Mesma seleção de corpo, mesmos endereços:
// bits idênticos por construção.
inline constexpr uint32_t DESPACHO_GERAL=32;
inline constexpr uint32_t ACESSOS=3;  // acessos 0..2 (endereço + início de 64 bits cada) nos 48 B de reservados

// HOST: preenche os slots da cópia GPU de t (acessos = vetor inteiro do grafo; v = vínculos do child).
inline void resolver(TarefaGPU& t,const AcessoGPU* acessos,uint64_t nacessos,const VinculoGPU* v,uint32_t nb) {
    for(uint32_t i=0;i<12;++i)t.reservados[i]=0;
    for(uint32_t k=0;k<ACESSOS && k<t.acessos_quantidade;++k) {
        const uint64_t ai=uint64_t(t.acessos_inicio)+k;
        if(ai>=nacessos)break;
        const AcessoGPU& a=acessos[ai];
        if(a.buffer>=nb)continue;
        const uint64_t e=v[a.buffer].endereco;
        t.reservados[4*k+0]=uint32_t(e);t.reservados[4*k+1]=uint32_t(e>>32);
        t.reservados[4*k+2]=a.inicio_lo;t.reservados[4*k+3]=a.inicio_hi;
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
// Carga global (addrspace 1: só vmcnt, em ordem) dos slots da linha do descritor.
__device__ __forceinline__ const __attribute__((address_space(1))) uint32_t* slots(const TarefaGPU& t) {
    return (const __attribute__((address_space(1))) uint32_t*)t.reservados;
}
__device__ __forceinline__ uint64_t base(const TarefaGPU& t,uint32_t k) {
    const auto* r=slots(t);
    return uint64_t(r[4*k])|(uint64_t(r[4*k+1])<<32);
}
__device__ __forceinline__ uint64_t inicio(const TarefaGPU& t,uint32_t k) {
    const auto* r=slots(t);
    return uint64_t(r[4*k+2])|(uint64_t(r[4*k+3])<<32);
}
// Ponteiro tipado do acesso k (base + início em elementos de T): o mesmo de gdn_bf16.
template<class T> __device__ __forceinline__ T* ptr_inicio(const TarefaGPU& t,uint32_t k) {
    const auto* r=slots(t);
    const uint64_t b=uint64_t(r[4*k])|(uint64_t(r[4*k+1])<<32),i=uint64_t(r[4*k+2])|(uint64_t(r[4*k+3])<<32);
    return reinterpret_cast<T*>(b)+i;
}
// Validador: slots iguais a acessos/vínculos (os corpos só usam k < acessos_quantidade, k < ACESSOS).
__device__ inline bool confere(const ConfigRuntime& c,const TarefaGPU& t) {
    for(uint32_t k=0;k<ACESSOS;++k) {
        uint64_t e=0,i=0;
        if(k<t.acessos_quantidade) {
            const AcessoGPU& a=c.acessos[t.acessos_inicio+k];
            if(a.buffer<c.nbuffers) { e=c.vinculos[a.buffer].endereco;i=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32); }
        }
        if(base(t,k)!=e || inicio(t,k)!=i)return false;
    }
    return true;
}
#else
// Admissão HOST (mesmos validadores compilados no CPU, sobre o GrafoHost com reservados nulos): os slots só existem na
// cópia GPU, conferidos pelo validador na GPU.
template<class C> inline bool confere(const C&,const TarefaGPU&) { return true; }
#endif
}  // namespace megakernel::prof_tarefa

