// R72: corpos rápidos dos residuais HC BF16.
//   HC_ATIVAR (scaled_silu), HC_MISTURAR (mix_gated_mean) e HC_INJETAR (combine_inject), HC4, todos os
//   vínculos BF16 (forma do composto U2). Mesmas expressões F32 por elemento dos corpos de produção
//   (operacoes.h), escritas com os mesmos operadores na mesma ordem:
//     ativar:   x=bf16(down)/HC; x=arredondar_bf16(x); y=x*(1/(1+exp2((0-x)*log2e)))
//     misturar: soma=0; soma+=normed_h*sigmoid_triton(gate_h) (h=0..3); y=soma/hc
//     injetar:  gate_h=2*sigmoid_triton(arredondar_bf16(raw_h/hc)); y_h=hyper_h+bloco*gate_h
//   e a mesma publicação (arredondar_bf16, sem canonizar NaN, como gravar_hc).
// Mudam só: ponteiros/dtype resolvidos uma vez por tarefa (sem o despacho por elemento de
// ler_float/carregar), quatro elementos contíguos por thread com cargas/gravações de 8 bytes e, no
// injetar, os quatro gates calculados uma vez por thread (mesma função pura dos mesmos bits de raw).
// Fora da forma (dtype, HC, alinhamento de 8 bytes, quantidade) devolve false e o corpo de produção atende.
#pragma once
#include "b_l1.h"  // B-L1: acessor estático (peso, sc0) e store local
namespace megakernel::operadores {
using Bf16x4R72 = uint16_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ const uint16_t* r72_bf16_ler(const ConfigRuntime& c,const AcessoGPU& a,bool& ok) {
    const auto b=c.vinculos[a.buffer];
    const uint64_t p=b.endereco+2*inicio(a);
    ok=ok && b.dtype==uint32_t(TipoDado::BF16) && !(p&7u);
    return reinterpret_cast<const uint16_t*>(p);
}
__device__ __forceinline__ uint16_t* r72_bf16_gravar(const ConfigRuntime& c,const AcessoGPU& a,bool& ok) {
    return const_cast<uint16_t*>(r72_bf16_ler(c,a,ok));
}
__device__ __forceinline__ float r72_f32(uint16_t x) { return __uint_as_float(uint32_t(x)<<16); }
__device__ __forceinline__ uint16_t r72_pub(float x) { return uint16_t(__float_as_uint(arredondar_bf16(x))>>16); }

__device__ bool hc_residual_rapido(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    const auto op=static_cast<Opcode>(t.opcode);
    bool ok=blockDim.x==128;
    if(op==Opcode::HC_ATIVAR) {
        const uint64_t n=tamanho(a[0]);
        if(t.acessos_quantidade!=2 || n%4 || n>4*128)return false;
        const uint16_t* x=r72_bf16_ler(c,a[0],ok);
        uint16_t* y=r72_bf16_gravar(c,a[1],ok);
        if(!ok)return false;
        const float divisor=float(parametro(c,t,Parametro::HC));
        const uint64_t i=4*uint64_t(threadIdx.x);
        if(i<n) {
            const Bf16x4R72 v=*reinterpret_cast<const Bf16x4R72*>(x+i);
            Bf16x4R72 o;
            #pragma unroll
            for(uint32_t e=0;e<4;++e) {
                float xv=r72_f32(v[e])/divisor;
                xv=arredondar_bf16(xv);
                const float expoente=(0.0f-xv)*0x1.715476p+0f;
                const float gate=1.0f/(1.0f+exp2f(expoente));
                o[e]=r72_pub(xv*gate);
            }
            *reinterpret_cast<Bf16x4R72*>(y+i)=o;
        }
        return true;
    }
    if(op==Opcode::HC_MISTURAR) {
        const uint32_t hc=parametro(c,t,Parametro::HC);
        if(hc!=4 || t.acessos_quantidade!=9 || t.quantidade!=512)return false;
        uint16_t* y=r72_bf16_gravar(c,a[0],ok);
        const uint16_t* nx[4];const uint16_t* gx[4];
        for(uint32_t h=0;h<4;++h) {nx[h]=r72_bf16_ler(c,a[1+2*h],ok);gx[h]=r72_bf16_ler(c,a[2+2*h],ok);}
        if(!ok)return false;
        const uint32_t i=4*threadIdx.x;
        Bf16x4R72 nv[4],gv[4];
        #pragma unroll
        for(uint32_t h=0;h<4;++h) {
            nv[h]=*reinterpret_cast<const Bf16x4R72*>(nx[h]+i);
            gv[h]=*reinterpret_cast<const Bf16x4R72*>(gx[h]+i);
        }
        Bf16x4R72 o;
        #pragma unroll
        for(uint32_t e=0;e<4;++e) {
            float soma=0;
            for (uint32_t h=0;h<hc;++h) soma+=r72_f32(nv[h][e])*sigmoid_triton(r72_f32(gv[h][e]));
            o[e]=r72_pub(soma/hc);
        }
        *reinterpret_cast<Bf16x4R72*>(y+i)=o;
        return true;
    }
    if(op==Opcode::HC_INJETAR) {
        const uint32_t hc=parametro(c,t,Parametro::HC);
        if(hc!=4 || t.acessos_quantidade!=10 || t.quantidade!=512)return false;
        const uint16_t* bx=r72_bf16_ler(c,a[0],ok);
        const auto rb=c.vinculos[a[1].buffer];
        ok=ok && rb.dtype==uint32_t(TipoDado::BF16);
        const uint16_t* raw=reinterpret_cast<const uint16_t*>(rb.endereco)+inicio(a[1]);
        const uint16_t* hx[4];uint16_t* ox[4];
        for(uint32_t h=0;h<4;++h) {hx[h]=r72_bf16_ler(c,a[2+2*h],ok);ox[h]=r72_bf16_gravar(c,a[3+2*h],ok);}
        if(!ok)return false;
        float gate[4];
        #pragma unroll
        for(uint32_t h=0;h<4;++h) {
            float r=r72_f32(raw[h])/hc;
            r=arredondar_bf16(r);
            gate[h]=2.0f*sigmoid_triton(r);
        }
        const uint32_t i=4*threadIdx.x;
        const Bf16x4R72 yv=*reinterpret_cast<const Bf16x4R72*>(bx+i);
        #pragma unroll
        for(uint32_t h=0;h<4;++h) {
            const Bf16x4R72 xv=*reinterpret_cast<const Bf16x4R72*>(hx[h]+i);
            Bf16x4R72 o;
            #pragma unroll
            for(uint32_t e=0;e<4;++e) {
                const float y=r72_f32(yv[e]);
                o[e]=r72_pub(r72_f32(xv[e])+y*gate[h]);
            }
            *reinterpret_cast<Bf16x4R72*>(ox[h]+i)=o;
        }
        return true;
    }
    return false;
#else
    (void)c;(void)t;return false;
#endif
}
// R72: norma Gemma HC BF16 (árvore Triton de produção, q=2560, CTA128 emulando 256 lanes virtuais) com cargas
// empacotadas: cada lane virtual v lê os 8 BF16 contíguos 8v..8v+7 e 2048+8v..+7 (16 bytes cada); os
// quadrados entram na MESMA ordem j=0..15 (fora de 2560 vale 0 e soma +0 como antes), mesmo DPP row_shr
// 8,4,2,1, mesmas somas da thread 0, mesma divisão/rsq e o affine/publicação com cargas de 8 bytes.
// Exige x/w/y BF16 e alinhamento de 16 bytes; senão devolve false e o corpo de produção atende.
using Bf16x8R72 = uint16_t __attribute__((ext_vector_type(8)));
// LDS FOLHA: X' do combine fundido em [0,5120); somas/inversa da norma depois dele.
inline constexpr uint32_t R72_NORMA_LDS=5120;
// Núcleo da árvore (x pode estar na memória global ou na LDS: endereço genérico; 16 bytes alinhados).
// B-L1 (EST): w pelo acessor estático; só o combine_norma (validador exige imutavel==1 no w).
// `combine` não é lido neste alvo.
template<bool EST=false>
__device__ __forceinline__ void hc_norma_arvore_r72(const uint16_t* x,const uint16_t* w,uint16_t* y,bool combine=false) {
    MK_LDS_FOLHA(float,linhas_gemma,R72_NORMA_LDS,16);
    (void)combine;
    MK_LDS_FOLHA_VAR(float,inversa_gemma,R72_NORMA_LDS+64);
    for (uint32_t metade=0;metade<2;++metade) {
        const uint32_t v=threadIdx.x+128*metade;
        const Bf16x8R72 g0=*reinterpret_cast<const Bf16x8R72*>(x+8*v);
        Bf16x8R72 g1={};
        if(8*v+2048<2560)g1=*reinterpret_cast<const Bf16x8R72*>(x+8*v+2048);
        float parcial=0.0f;
        #pragma unroll
        for (uint32_t j=0;j<16;++j) {
            const uint32_t i=8*v+(j%8)+(j/8)*2048;
            const float xv=i<2560 ? r72_f32(j<8 ? g0[j%8] : g1[j%8]) : 0.0f;
            const float quadrado=__fmul_rn(xv,xv);
            parcial=j==0 ? quadrado : __fadd_rn(parcial,quadrado);
        }
        for (uint32_t d=8;d;d/=2) {
            const float anterior=__shfl_up(parcial,d,16);
            if ((threadIdx.x%16)>=d) parcial=__fadd_rn(parcial,anterior);
        }
        if ((threadIdx.x%16)==15)
            linhas_gemma[metade*8+threadIdx.x/16]=parcial;
    }
    __syncthreads();
    if (!threadIdx.x) {
        float waves[4];
        for (uint32_t q=0;q<4;++q) {
            const uint32_t b=4*q;
            waves[q]=__fadd_rn(
                __fadd_rn(linhas_gemma[b+3],linhas_gemma[b+2]),
                __fadd_rn(linhas_gemma[b+1],linhas_gemma[b]));
        }
        const float total=__fadd_rn(__fadd_rn(waves[0],waves[2]),
                                   __fadd_rn(waves[1],waves[3]));
        const float media=__fdiv_rn(total,2560.0f);
        const float eps=__uint_as_float(0x358637bdu);
        inversa_gemma=__builtin_amdgcn_rsqf(__fadd_rn(eps,media));
    }
    __syncthreads();
    const float inv=inversa_gemma;
    for (uint32_t i=4*threadIdx.x;i<2560;i+=4*blockDim.x) {
        const Bf16x4R72 xv=*reinterpret_cast<const Bf16x4R72*>(x+i);
        const Bf16x4R72 wv=EST ? b_l1::ld_est<Bf16x4R72>(w+i) : *reinterpret_cast<const Bf16x4R72*>(w+i);
        Bf16x4R72 o;
        #pragma unroll
        for(uint32_t e=0;e<4;++e) {
            const float affine=__fadd_rn(r72_f32(wv[e]),1.0f);
            const float normalizado=__fmul_rn(r72_f32(xv[e]),inv);
            const float valor=__fmul_rn(normalizado,affine);
            o[e]=r72_pub(valor);
        }
        *reinterpret_cast<Bf16x4R72*>(y+i)=o;
    }
    __syncthreads();  // LDS FOLHA reutilizável pela próxima tarefa da CTA
}
__device__ bool hc_norma_rapida(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    if(blockDim.x!=128 || t.quantidade!=2560)return false;
    const auto xb=c.vinculos[a[0].buffer],wb=c.vinculos[a[1].buffer],yb=c.vinculos[a[2].buffer];
    if(xb.dtype!=uint32_t(TipoDado::BF16) || wb.dtype!=uint32_t(TipoDado::BF16) || yb.dtype!=uint32_t(TipoDado::BF16))
        return false;
    const uint16_t* x=reinterpret_cast<const uint16_t*>(xb.endereco)+inicio(a[0]);
    const uint16_t* w=reinterpret_cast<const uint16_t*>(wb.endereco)+inicio(a[1]);
    uint16_t* y=reinterpret_cast<uint16_t*>(yb.endereco)+inicio(a[2]);
    if((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(w)|reinterpret_cast<uintptr_t>(y))&15u)return false;
    hc_norma_arvore_r72(x,w,y);
    return true;
#else
    (void)c;(void)t;return false;
#endif
}
// R72: combine_inject da linha `requisicao`, grupo h=`cabeca`, nas 2560 posições, seguido da norma Gemma HC desse
// grupo (a norma do módulo seguinte), numa tarefa (HC_INJETAR, CORPO 1). O X' é publicado (BF16, gravar_hc) e
// guardado em LDS com os MESMOS bits; a norma lê esses bits (como leria o X' publicado) e publica o normed.
// Acessos: bloco(row,2560) raw(row,4) hyper(row,h,2560) X'(row,h,2560) w_norma(h,2560) normed(row,h,2560).
__device__ bool validar_combine_norma(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::HC_INJETAR) || parametro(c,t,Parametro::CORPO)!=1 || parametro(c,t,Parametro::HC)!=4 ||
       parametro(c,t,Parametro::GEMMA)!=1 || parametro(c,t,Parametro::EPS_BITS)!=0x358637bdu ||
       t.acessos_quantidade!=6 || t.quantidade!=2560 || t.inicio || t.requisicao<0 || t.cabeca<0 || t.cabeca>=4)
        return false;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t row=uint64_t(t.requisicao),h=uint64_t(t.cabeca),base=(row*4+h)*2560;
    const uint32_t modos[6]={1,1,1,2,1,2};
    const uint64_t ini[6]={row*2560,row*4,base,base,h*2560,base},qt[6]={2560,4,2560,2560,2560,2560};
    for(uint32_t i=0;i<6;++i) {
        if(a[i].buffer>=c.nbuffers || a[i].modo!=modos[i] || inicio(a[i])!=ini[i] || tamanho(a[i])!=qt[i])return false;
        const auto b=c.vinculos[a[i].buffer];
        if(!b.endereco || b.dtype!=uint32_t(TipoDado::BF16) || b.endereco%16 || ini[i]+qt[i]>b.elementos ||
           (modos[i]==2 && b.imutavel) || b.imutavel>1)return false;
        for(uint32_t j=0;j<i;++j)if(a[j].buffer==a[i].buffer)return false;
    }
    return c.vinculos[a[4].buffer].imutavel==1 && c.vinculos[a[4].buffer].elementos==10240 &&
        c.vinculos[a[3].buffer].elementos==c.vinculos[a[2].buffer].elementos &&
        c.vinculos[a[5].buffer].elementos==c.vinculos[a[2].buffer].elementos;
}
__device__ void executar_combine_norma(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    MK_MARCA_CORPO(0);  // PROF-TAREFA (só perfil-salto 3): entrada do corpo
    const auto* a=c.acessos+t.acessos_inicio;
    const auto p=[&](uint32_t i){return reinterpret_cast<uint16_t*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    // PROF-TAREFA bit 1: acessos 0..2 (bloco, raw, hyper: a cadeia até o gate e as 1as cargas) dos slots do descritor.
    namespace pt=::megakernel::prof_tarefa;
    const auto q=[&](uint32_t i){return reinterpret_cast<uint16_t*>(pt::base(t,i))+pt::inicio(t,i);};
    const uint16_t* bloco=q(0);
    const uint16_t* raw=q(1);
    const uint16_t* hyper=q(2);
    uint16_t* xs=p(3);
    const uint32_t hc=parametro(c,t,Parametro::HC);
    // Gate do ramo h: mesma expressão do HC_INJETAR BF16 de produção.
    float r=r72_f32(raw[t.cabeca])/hc;
    r=arredondar_bf16(r);
    const float gate=2.0f*sigmoid_triton(r);
    MK_MARCA_CORPO_ESPERA(1);  // PROF-TAREFA: ponteiros, parâmetros e gate prontos
    MK_LDS_FOLHA(uint16_t,xl,0,2560);
    for(uint32_t i=4*threadIdx.x;i<2560;i+=4*blockDim.x) {
        const Bf16x4R72 yv=*reinterpret_cast<const Bf16x4R72*>(bloco+i);
        const Bf16x4R72 hv=*reinterpret_cast<const Bf16x4R72*>(hyper+i);
        Bf16x4R72 o;
        #pragma unroll
        for(uint32_t e=0;e<4;++e) {
            const float y=r72_f32(yv[e]);
            o[e]=r72_pub(r72_f32(hv[e])+y*gate);
        }
        *reinterpret_cast<Bf16x4R72*>(xs+i)=o;
        *reinterpret_cast<Bf16x4R72*>(xl+i)=o;
    }
    __syncthreads();
    MK_MARCA_CORPO(2);  // PROF-TAREFA: combine publicado (as duas waves)
    hc_norma_arvore_r72<true>(xl,p(4),p(5),true);  // C5: ordem do _hc_combine_norm_kernel (no gfx942 não lido)
    MK_MARCA_CORPO(3);  // PROF-TAREFA: norma emitida
#else
    (void)c;(void)t;
#endif
}
}  // namespace megakernel::operadores
