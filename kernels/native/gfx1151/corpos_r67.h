// Incluído por operacoes.h fora de namespace, logo antes de executar().
// R67: corpos mais rápidos para GDN_ATUALIZAR MACDECAY T4 (CORPO 9) e GEMM HC BF16
// (CORPO 2), com a MESMA sequência de operações F32 por elemento dos corpos de
// produção (bits iguais por construção):
//   GDN_ATUALIZAR rápido: sem `volatile` (cada `volatile float x=a*b` vira
//     mul_f32_isolado, o mesmo produto F32 sem contração — R38), ponteiros F32
//     resolvidos uma vez (sem recarregar o vínculo/dtype a cada elemento) e a
//     atualização do estado fundida na contração de saída MAC: cada linha i é
//     atualizada uma única vez (fmaf(k_i,erro,s_i*decay)) e o valor gravado é o
//     mesmo que a MAC lia de volta da memória. Duas passadas pelo estado em vez
//     de três; predição, erro, MAC e árvores idênticas ao corpo de produção
//     (árvore de predição, saída MAC e decay por exp2, DK=DV=128).
//   GEMM HC rápido: cargas de 4 BF16 contíguos (8 bytes) em vez de quatro
//     cargas de 2 bytes (mesmos valores nos mesmos lanes/registradores das MFMA)
//     e, nas formas GSU (down N320/K10240 GSU6 e inject N4/K10240 GSU13), as
//     fatias GSU repartidas entre as duas waves da CTA: a wave 0 acumula o
//     prefixo p0+...+p(h-1), a wave 1 publica p(h)..p(G-1) em LDS (região
//     FOLHA) e a wave 0 continua a mesma soma sequencial. A ordem da soma das
//     fatias e das cadeias LSU é a mesma de gemm_bf16_tile_lsu4_gsu_original.
// Fora das formas/alinhamentos admitidos cai no corpo de produção literal.
// @package megakernel.native.gfx1151
// @llmdoc R67: corpos rápidos do GDN_ATUALIZAR MACDECAY T4 e do GEMM HC BF16; as cabeças e os canais da GDN vêm de
//     dimensoes_modelo.h, e a dimensão de cabeça 128 (guarda da forma e laços de 4 cadeias de 32 linhas) e as formas
//     do HC (seleção por N e K, bloco e fatias GSU por forma) ficam literais, presas às dimensões atuais.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"
namespace megakernel::operadores {
// Forma do MACDECAY T4 do composto (contrato CORPO 9 com 8 acessos F32 ja validado).
__device__ __forceinline__ bool gdn_atualizar_rapido_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    return t.acessos_quantidade==8 && parametro(c,t,Parametro::TAMANHO)==4 &&
        parametro(c,t,Parametro::DIM_K)==128 && parametro(c,t,Parametro::DIM_V)==128;
}
}  // namespace megakernel::operadores
#include "anel_cargas_f2.h"
namespace megakernel::operadores {
#define MK_F2_ANEL_D_GDN 12  // 4 VGPR por passo; 12 sem CSR/spill na função
// F2-ANEL bit 4: executar_gdn_atualizar_rapido com blockDim 128 (uma coluna j por thread) e as mesmas expressões
// por elemento, em 64 passos de anel (f2::gdn_linha): passos 0..31 = predição da folha kk, 32..63 = UPDATE + saída
// MAC da folha kk; cada passo lê as linhas r, r+32, r+64, r+96 da coluna (a predição usa r+primeiro_k e
// r+segundo_k, i.e. troca r/r+32 nas colunas locais 24..63). k e q do token vão para a LDS FOLHA (mesmos F32);
// as cargas da saída MAC leem o estado ainda não atualizado (cada linha pertence a uma única folha; o anel só
// antecipa linhas de folhas seguintes). Predição, erro, UPDATE, MAC e árvores idênticos ao corpo R67.
struct F2GdnBuf { float s[4]; };
__device__ __attribute__((noinline)) void executar_gdn_atualizar_rapido_anel(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto f32=[&](uint32_t i){return reinterpret_cast<float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    // Mesmas expressões do corpo de produção (decay por exp2).
    const float decay=exp2f(ler_float(c,a[3],0)*0x1.715476p+0f),beta=ler_float(c,a[4],0);
    constexpr uint32_t dv=128;
    const uint32_t j=threadIdx.x;
    MK_LDS_FOLHA(float,kv,0,128);
    MK_LDS_FOLHA(float,qv,512,128);
    __syncthreads();
    kv[j]=f2::ld<float>(f32(1)+j);
    qv[j]=f2::ld<float>(f32(0)+j);
    const float vj=f2::ld<float>(f32(2)+j);
    __syncthreads();
    // Estado: base uniforme (SGPR) + deslocamento de 32 bits da coluna (j*4 + linha*512 < 64 KiB).
    const uint64_t sb=f2::uniforme(f32(5));
    const uint32_t cj=4u*j;
    const bool troca=(j%64)>=24;  // primeiro_k = 32: a linha r+32 entra primeiro na predição
    ArvoreFluxo<5> arvore_pred,arvore_saida;
    float erro=0.0f;
    f2::anel<f2::GDN_PASSOS,MK_F2_ANEL_D_GDN,F2GdnBuf>(
        [&](F2GdnBuf& x,uint32_t p) __attribute__((always_inline)) {
            // Deslocamento opaco por passo: sem ele o compilador reaproveita as cargas da predição na saída MAC
            // (mesmos endereços, sem escrita entre elas) e mantém as 128 linhas vivas (spill), desfazendo o anel.
            uint32_t o=cj;
            asm volatile("" : "+v"(o));
            #pragma unroll
            for(uint32_t m=0;m<4;++m)x.s[m]=f2::ld_off<float>(sb,o+4u*dv*f2::gdn_linha(p,m));
        },
        [&](const F2GdnBuf& x,uint32_t p) __attribute__((always_inline)) {
            const uint32_t kk=p%f2::GDN_FOLHAS,r=f2::gdn_linha(p,0);
            if(p<f2::GDN_FOLHAS) {
                // Predição: MUL r+primeiro_k / FMA r+segundo_k, depois r+64, r+96.
                const float s_fi=troca ? x.s[1] : x.s[0],s_se=troca ? x.s[0] : x.s[1];
                const float k_fi=troca ? kv[r+32] : kv[r],k_se=troca ? kv[r] : kv[r+32];
                float decaido=mul_f32_isolado(s_fi,decay);
                const float primeiro=mul_f32_isolado(decaido,k_fi);
                decaido=mul_f32_isolado(s_se,decay);
                float parcial=fmaf(decaido,k_se,primeiro);
                #pragma unroll
                for(uint32_t m=2;m<4;++m) {
                    decaido=mul_f32_isolado(x.s[m],decay);
                    parcial=fmaf(decaido,kv[r+32*m],parcial);
                }
                // Folha opaca: o vetorizador SLP não emparelha folhas de passos distantes (v_pk_*), o que puxava as
                // cargas dos passos seguintes para antes do consumo e estourava os VGPRs. Mesmo valor F32.
                asm volatile("" : "+v"(parcial));
                arvore_pred.empurrar(kk,parcial);
                if(p+1==f2::GDN_FOLHAS)erro=(vj-arvore_pred.total)*beta;
            } else {
                // UPDATE fundido na saída MAC (MUL inicial + três FMA), estado gravado uma vez (deslocamento opaco:
                // escrita global_store v_off, s[base], sem endereço de 64 bits por linha).
                float parcial=0.0f;
                uint32_t o=cj;
                asm volatile("" : "+v"(o));
                #pragma unroll
                for(uint32_t m=0;m<4;++m) {
                    const uint32_t i=r+32*m;
                    const float decaido=mul_f32_isolado(x.s[m],decay);
                    const float novo=fmaf(kv[i],erro,decaido);
                    f2::st_off<float>(sb,o+4u*dv*i,novo);
                    parcial=m ? fmaf(novo,qv[i],parcial) : mul_f32_isolado(novo,qv[i]);
                }
                asm volatile("" : "+v"(parcial));
                arvore_saida.empurrar(kk,parcial);
            }
        });
    f2::st<float>(f32(6)+j,arvore_saida.total);
    f2::st<float>(f32(7)+j,erro);
}
// Com o anel: o corpo R67 abaixo (literal) fica numa função noinline própria (blockDim != 128) e
// executar_gdn_atualizar_rapido só despacha.
__device__ __attribute__((noinline)) void executar_gdn_atualizar_rapido_r67(const ConfigRuntime& c,const TarefaGPU& t);
__device__ void executar_gdn_atualizar_rapido(const ConfigRuntime& c,const TarefaGPU& t) {
    if(blockDim.x==128) executar_gdn_atualizar_rapido_anel(c,t);
    else executar_gdn_atualizar_rapido_r67(c,t);
}
#define F2_GDN_RAPIDO_R67 __attribute__((noinline)) void executar_gdn_atualizar_rapido_r67
__device__ F2_GDN_RAPIDO_R67(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto f32=[&](uint32_t i){return reinterpret_cast<float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    // Mesmas expressões do corpo de produção (decay por exp2).
    const float decay=exp2f(ler_float(c,a[3],0)*0x1.715476p+0f),beta=ler_float(c,a[4],0);
    const float* __restrict__ q=f32(0);
    const float* __restrict__ k=f32(1);
    const float* __restrict__ v=f32(2);
    float* __restrict__ s=f32(5);
    float* __restrict__ y=f32(6);
    float* __restrict__ u=f32(7);
    constexpr uint32_t dv=128;
    for(uint32_t j=threadIdx.x;j<dv;j+=blockDim.x) {
        float* __restrict__ col=s+j;
        // Predição: ReplaySSM T4/BV64, colunas locais 0..23 MUL r/FMA r+32,
        // 24..63 MUL r+32/FMA r; depois r+64/r+96; árvore bitreversa de 32 folhas.
        const uint32_t primeiro_k=(j%64)<24 ? 0u : 32u,segundo_k=32u-primeiro_k;
        ArvoreFluxo<5> arvore_pred;
        for(uint32_t kk=0;kk<32;++kk) {
            const uint32_t r=indice_bitreverso<5>(kk);
            float decaido=mul_f32_isolado(col[uint64_t(r+primeiro_k)*dv],decay);
            const float primeiro=mul_f32_isolado(decaido,k[r+primeiro_k]);
            decaido=mul_f32_isolado(col[uint64_t(r+segundo_k)*dv],decay);
            float parcial=fmaf(decaido,k[r+segundo_k],primeiro);
            for(uint32_t i=r+64;i<128;i+=32) {
                decaido=mul_f32_isolado(col[uint64_t(i)*dv],decay);
                parcial=fmaf(decaido,k[i],parcial);
            }
            arvore_pred.empurrar(kk,parcial);
        }
        const float erro=(v[j]-arvore_pred.total)*beta;
        // UPDATE (decaido=s*decay materializado; novo=fma(k,erro,decaido)) fundido na saída MAC
        // (MUL inicial + três FMA por cadeia r, r+32, r+64, r+96 sobre o estado já atualizado).
        ArvoreFluxo<5> arvore_saida;
        for(uint32_t kk=0;kk<32;++kk) {
            const uint32_t r=indice_bitreverso<5>(kk);
            float parcial=0.0f;
            #pragma unroll
            for(uint32_t m=0;m<4;++m) {
                const uint32_t i=r+32*m;
                const float decaido=mul_f32_isolado(col[uint64_t(i)*dv],decay);
                const float novo=fmaf(k[i],erro,decaido);
                col[uint64_t(i)*dv]=novo;
                parcial=m ? fmaf(novo,q[i],parcial) : mul_f32_isolado(novo,q[i]);
            }
            arvore_saida.empurrar(kk,parcial);
        }
        y[j]=arvore_saida.total;
        u[j]=erro;
    }
}
#undef F2_GDN_RAPIDO_R67
}  // namespace megakernel::operadores

namespace megakernel::operadores {
// R67: os 4 tokens T4 de um (request, head) numa tarefa, estado em registradores. A CTA de 128 threads
// cobre 32 colunas por vez (4 grupos em sequência); 4 lanes consecutivas por coluna, a lane q4 dona das
// folhas k em [8*q4, 8*q4+8) da árvore bitreversa de 32 folhas (linhas r, r+32, r+64, r+96 de cada folha
// r = bitrev5(k): 32 floats). Por token, as mesmas operações do MACDECAY de produção:
//  - predição: folha k = MUL/MUL/FMA/FMA na ordem primeiro_k/segundo_k da coluna, depois r+64, r+96;
//    subárvore de 8 folhas na ordem do ArvoreFluxo<5> e o topo ((S0+S1)+(S2+S3)) por shuffle (soma F32
//    comutativa: a+b == b+a em bits);
//  - erro = (v - pred) * beta;
//  - UPDATE novo = fma(k_i, erro, s_i*decay) e saída MAC (MUL inicial + FMA r+32, r+64, r+96) sobre o
//    estado já atualizado, mesma árvore;
//  - o estado do token seguinte é o valor F32 que as tarefas encadeadas gravavam e reliam da memória.
// O estado final é gravado uma vez; y/u de cada token nas faixas do token.
__device__ __forceinline__ float r67_somar_quarteto(float s) {
    const float par=somar_f32_isolado(s,__shfl_xor(s,1,64));     // (S0+S1) | (S2+S3)
    return somar_f32_isolado(par,__shfl_xor(par,2,64));           // (S0+S1)+(S2+S3)
}
__device__ void executar_gdn_atualizar_t4_fundido(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto f32=[&](uint32_t i){return reinterpret_cast<float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    constexpr uint32_t dv=128,Q=dimensoes_modelo::GDN_CANAIS_CONV,T=4;
    const uint32_t h=uint32_t(t.cabeca),kh=h/dimensoes_modelo::GDN_V_POR_QK;
    const float* __restrict__ prep=f32(0);
    const float* __restrict__ gb=f32(1);
    float* __restrict__ s=f32(2);
    const uint32_t q4=threadIdx.x%4,cl=threadIdx.x/4;
    MK_LDS_FOLHA(float,kv,0,128);
    MK_LDS_FOLHA(float,qv,512,128);
    #pragma unroll 1
    for(uint32_t grupo=0;grupo<4;++grupo) {
        const uint32_t j=grupo*32+cl;
        const uint32_t primeiro_k=(j%64)<24 ? 0u : 32u;
        const uint32_t fi=primeiro_k/32,se=1u-fi;
        // Endereços recalculados a cada uso (base opaca): sem 32 ponteiros de 64 bits vivos entre os tokens.
        float st[8][4];
        const auto linha_base=[&](uint32_t l) {
            uint32_t b=8*q4+l;
            asm volatile("" : "+v"(b));
            return indice_bitreverso<5>(b);
        };
        float* __restrict__ sj=s+j;
        #pragma unroll
        for(uint32_t l=0;l<8;++l) {
            const uint32_t r=linha_base(l);
            #pragma unroll
            for(uint32_t m=0;m<4;++m)st[l][m]=sj[(r+32*m)*dv];
        }
        #pragma unroll 1
        for(uint32_t tok=0;tok<T;++tok) {
            // k/q do token na LDS (mesmos valores F32; evita 64 cargas globais vivas por lane).
            __syncthreads();
            kv[threadIdx.x]=prep[uint64_t(tok)*Q+dimensoes_modelo::GDN_DIM_QK+kh*128+threadIdx.x];
            qv[threadIdx.x]=prep[uint64_t(tok)*Q+kh*128+threadIdx.x];
            __syncthreads();
            const float* __restrict__ vv=prep+uint64_t(tok)*Q+(2*dimensoes_modelo::GDN_DIM_QK)+h*128;
            // Mesmas expressões do corpo de produção (decay por exp2): g e beta do gb da linha.
            const float decay=exp2f(gb[tok*(2*dimensoes_modelo::GDN_CABECAS_V)+h]*0x1.715476p+0f),
                beta=gb[tok*(2*dimensoes_modelo::GDN_CABECAS_V)+dimensoes_modelo::GDN_CABECAS_V+h];
            ArvoreFluxo<3> arvore_pred;
            #pragma unroll
            for(uint32_t l=0;l<8;++l) {
                const uint32_t r=linha_base(l);
                const float s_fi=fi ? st[l][1] : st[l][0],s_se=fi ? st[l][0] : st[l][1];
                float decaido=mul_f32_isolado(s_fi,decay);
                const float primeiro=mul_f32_isolado(decaido,kv[r+primeiro_k]);
                decaido=mul_f32_isolado(s_se,decay);
                float parcial=fmaf(decaido,kv[r+32*se],primeiro);
                #pragma unroll
                for(uint32_t m=2;m<4;++m) {
                    decaido=mul_f32_isolado(st[l][m],decay);
                    parcial=fmaf(decaido,kv[r+32*m],parcial);
                }
                arvore_pred.empurrar(l,parcial);
            }
            const float pred=r67_somar_quarteto(arvore_pred.total);
            const float erro=(vv[j]-pred)*beta;
            ArvoreFluxo<3> arvore_saida;
            #pragma unroll
            for(uint32_t l=0;l<8;++l) {
                const uint32_t r=linha_base(l);
                float parcial=0.0f;
                #pragma unroll
                for(uint32_t m=0;m<4;++m) {
                    const float decaido=mul_f32_isolado(st[l][m],decay);
                    const float novo=fmaf(kv[r+32*m],erro,decaido);
                    st[l][m]=novo;
                    parcial=m ? fmaf(novo,qv[r+32*m],parcial) : mul_f32_isolado(novo,qv[r+32*m]);
                }
                arvore_saida.empurrar(l,parcial);
            }
            const float y=r67_somar_quarteto(arvore_saida.total);
            if(q4==0) {f32(3+tok)[j]=y;f32(7+tok)[j]=erro;}
        }
        #pragma unroll
        for(uint32_t l=0;l<8;++l) {
            const uint32_t r=linha_base(l);
            #pragma unroll
            for(uint32_t m=0;m<4;++m)sj[(r+32*m)*dv]=st[l][m];
        }
    }
}
}  // namespace megakernel::operadores

namespace megakernel::operadores {
/**
 * Stub de compatibilidade: no gfx1151 o caminho BF16 MFMA foi substituído pelos corpos W8A16 nativos.
 * @param c configuração do runtime
 * @param t tarefa
 * @return void
 * @llmdoc Nunca chamado no gfx1151; dispara __builtin_trap caso alcançado.
 */
__device__ void executar_gemm_hc_bf16_rapido(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
}  // namespace megakernel::operadores
