// R69b: atencao QSA de decode repartida como o
// Original (_qsa_sparse_paged_gqa_kernel + _mla_decode_fwd_reduce_kernel):
//  CORPO 32  uma tarefa por (linha, cabeca KV, particao split-KV) com as 12 cabecas Q
//            do grupo GQA nas colunas da MFMA (antes: uma tarefa por (linha, cabeca Q)
//            percorria as ~33 particoes em serie e relia o mesmo K/V para cada cabeca);
//  CORPO 33  uma tarefa redutora por (linha, cabeca Q): o mesmo reducer do CORPO 28.
// Aritmetica por elemento identica ao CORPO 28 com a configuracao Original:
//  - QK: a mesma cadeia MFMA K16 em ordem de canal (seed entre fatias); cada coluna da
//    MFMA e uma soma independente, entao pôr as 12 cabecas no N nao muda o valor de
//    nenhuma cabeca; mesma quantizacao BF16 de q*scale*log2e;
//  - softmax online por bloco BN: maximo serial por cabeca, exp2 Original, soma do
//    denominador na ordem MFMA transposta, fmaf(den,alpha,soma), probabilidade BF16;
//  - PV: a mesma MFMA K=BN com seed volatile(acc*alpha) por cabeca;
//  - reducer 64/32/16 segmentos copiado do CORPO 28 (fator, den_classe, FMA).
// Parciais/maximos/denominadores ficam em buffers temporarios da lista (escritor unico
// por faixa, leitor por dependencia direta), nao no workspace por CTA.
// Incluido por qsa_composto_device.h dentro de megakernel::qsa_composto.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "constantes_producao.h"  // valores de produção do alvo (D-MI300-29)
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
enum CorpoU4Split : uint32_t { ATENCAO_SPLIT=32,ATENCAO_REDUZIR=33 };
// Particao do Original (mesma conta do CORPO 28).
__device__ inline void qsa_split_particao(uint32_t n,uint32_t splits,uint32_t bn,uint32_t& part,uint32_t& ativos) {
    part=((n+splits*bn-1)/(splits*bn))*bn;ativos=(n+part-1)/part;
}
__device__ inline bool familia_split(uint64_t splits,uint64_t bn) {
    return (splits==64 && (bn==32 || bn==64)) || ((splits==16 || splits==32) && bn==32);
}
// CORPO 32. Acessos: q (12 cabecas do grupo), k_cache, v_cache, ids I32, tabela, requests,
// parciais F32 [12][256], maximos F32 [12], denominadores F32 [12].
__device__ inline bool contrato_split(const ConfigRuntime& c,const TarefaGPU& t,uint32_t& S) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=p(c,t,Parametro::M),row=t.inicio,w=p(c,t,Parametro::SELECIONADOS),
        splits=p(c,t,Parametro::QSA_KV_SPLITS),bn=p(c,t,Parametro::QSA_BLOCK_N),pp=p(c,t,Parametro::K_INICIO);
    const int32_t kh=t.cabeca;uint64_t rr=0,cols=0;
    if(t.opcode!=uint32_t(Opcode::QSA_ATENDER) || !m || m>32 || row>=m || kh<0 || kh>1 || t.acessos_quantidade!=9 ||
       p(c,t,Parametro::HEADS_Q)!=24 || p(c,t,Parametro::HEADS_KV)!=2 || p(c,t,Parametro::DIM)!=256 ||
       p(c,t,Parametro::PAGINA)!=16 || w!=2051 || !familia_split(splits,bn) ||
       uint32_t(p(c,t,Parametro::EPS_BITS))!=0x3d800000u)return false;
    uint32_t part=0,ativos=0;qsa_split_particao(uint32_t(w),uint32_t(splits),uint32_t(bn),part,ativos);
    S=ativos;
    const uint64_t blocos=(uint64_t(row)*2+uint64_t(kh))*ativos+pp;
    return pp<ativos &&
        span(c,a[0],1,TipoDado::BF16,12*256) && inicio(a[0])==(row*24+uint64_t(kh)*12)*256 && elems(c,a[0])==m*6144 &&
        pool(c,a[1],1,16*512) && pool(c,a[2],1,16*512,elems(c,a[1])) &&
        span(c,a[3],1,TipoDado::I32,w) && inicio(a[3])==row*w && elems(c,a[3])==m*w &&
        controles(c,t,a[4],a[5],m,rr,cols) &&
        span(c,a[6],2,TipoDado::F32,12*256) && inicio(a[6])==blocos*12*256 && elems(c,a[6])==m*2*ativos*12*256 &&
        span(c,a[7],2,TipoDado::F32,12) && inicio(a[7])==blocos*12 && elems(c,a[7])==m*2*ativos*12 &&
        span(c,a[8],2,TipoDado::F32,12) && inicio(a[8])==blocos*12 && elems(c,a[8])==m*2*ativos*12 &&
        !((base(c,a[1])|base(c,a[2]))&15u) && elems(c,a[1])/256<=0x7fffffffu && distintos(a,9);
}
// CORPO 33. Acessos: parciais F32 [S][12][256] do grupo, maximos [S][12], denominadores
// [S][12], tabela, requests, saida BF16 [256] (+ status I32 da linha na cabeca 0).
// P3-QSA (gate fundido no redutor): com 2 acessos a mais (h>0) ou 3 (h==0) o redutor da cabeça h também publica
// gated[row, h*256+j] = qsa_gate_bf16(attn_bf16, gate_bf16) -- a mesma conta por elemento do CORPO 29 (gate da
// linha, que deixa de existir na lista) -- e, na cabeça 0, o status do gate da linha (0, como o CORPO 29).
// Acessos extras: gate BF16 [256] (leitura), gated BF16 [256] na mesma posição da saída da atenção, status I32 [1].
// Só com o redutor rápido (R82).
__device__ inline bool reduzir_gate_p3(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* a,uint64_t m,
                                       uint64_t row,int32_t h) {
    const uint32_t nb=h?6u:7u;
    if(t.acessos_quantidade==nb)return true;  // redutor de antes
    if(t.acessos_quantidade!=nb+2+(h?0u:1u))return false;
    if(!span(c,a[nb],1,TipoDado::BF16,256) || !span(c,a[nb+1],2,TipoDado::BF16,256) ||
       inicio(a[nb+1])!=inicio(a[5]) || elems(c,a[nb+1])!=m*6144 || !distintos(a,nb+2))return false;
    return h || (span(c,a[nb+2],2,TipoDado::I32,1) && inicio(a[nb+2])==row && elems(c,a[nb+2])==m &&
                 distintos(a,nb+3));
}
__device__ inline bool contrato_reduzir(const ConfigRuntime& c,const TarefaGPU& t,uint32_t& S) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=p(c,t,Parametro::M),row=t.inicio,w=p(c,t,Parametro::SELECIONADOS),
        splits=p(c,t,Parametro::QSA_KV_SPLITS),bn=p(c,t,Parametro::QSA_BLOCK_N);
    const int32_t h=t.cabeca;uint64_t rr=0,cols=0;
    if(t.opcode!=uint32_t(Opcode::QSA_ATENDER) || !m || m>32 || row>=m || h<0 || h>=24 ||
       (t.acessos_quantidade!=(h?6u:7u) && t.acessos_quantidade!=(h?8u:10u)) ||
       p(c,t,Parametro::HEADS_Q)!=24 || p(c,t,Parametro::HEADS_KV)!=2 ||
       p(c,t,Parametro::DIM)!=256 || p(c,t,Parametro::PAGINA)!=16 || w!=2051 || !familia_split(splits,bn))return false;
    uint32_t part=0,ativos=0;qsa_split_particao(uint32_t(w),uint32_t(splits),uint32_t(bn),part,ativos);
    S=ativos;
    const uint64_t g0=(uint64_t(row)*2+uint64_t(h/12))*ativos;
    return ativos<=33 &&  // QSA_PARTES_MAX (workspace do CORPO 28)
        span(c,a[0],1,TipoDado::F32,ativos*12*256) && inicio(a[0])==g0*12*256 && elems(c,a[0])==m*2*ativos*12*256 &&
        span(c,a[1],1,TipoDado::F32,ativos*12) && inicio(a[1])==g0*12 && elems(c,a[1])==m*2*ativos*12 &&
        span(c,a[2],1,TipoDado::F32,ativos*12) && inicio(a[2])==g0*12 && elems(c,a[2])==m*2*ativos*12 &&
        controles(c,t,a[3],a[4],m,rr,cols) &&
        span(c,a[5],2,TipoDado::BF16,256) && inicio(a[5])==(row*24+uint64_t(h))*256 && elems(c,a[5])==m*6144 &&
        (h || (span(c,a[6],2,TipoDado::I32,1) && inicio(a[6])==row && elems(c,a[6])==m)) && distintos(a,h?6u:7u)
        && reduzir_gate_p3(c,t,a,m,row,h)
        ;
}
// Linha ativa (mesmo teste do caller qsa_operacao_corpo op3): request da linha dentro da tabela.
__device__ inline bool linha_ativa(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& req,int64_t& r) {
    r=reinterpret_cast<const int32_t*>(base(c,req))[t.inicio];
    return r>=0 && uint64_t(r)<p(c,t,Parametro::PARTES);
}
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
typedef uint32_t SplitU32x4 __attribute__((ext_vector_type(4)));
// Porte gfx950 (FICHAS-GFX950-GDN-QSA-ROTEADOR §3.9/§3.10; Triton 3.9 sem contração FMA). No gfx942 as três funções
// abaixo são as expressões literais de antes (mesmo código).
//  - publicação BF16 por v_cvt_pk_bf16_f32 (a instrução do Triton gfx950; RNE, NaN por construção);
//  - denominador online running_sum*alpha + soma com MUL e ADD separados (gfx942: fmaf contraído);
//  - soma dentro da lane dos 8 exp do grupo g (BLOCK_N 32: p0..3 = posições 4g+0..3 do tile 0, p4..7 = 16+4g+0..3 do
//    tile 1) na árvore ((p0+p2)+(p4+p6))+((p1+p3)+(p5+p7)) (gfx942: soma serial na ordem do layout MFMA transposto).
// (Macros, não funções: no gfx942 o texto expandido é o literal de antes e o binário fica idêntico.)
#define qsa_split_bf16(x) uint16_t(__float_as_uint(arredondar_bf16(x))>>16)
#define qsa_split_den(den,alfa,soma) fmaf(den,alfa,soma)
// Layout LDS FOLHA (bytes), por fase:
//  QK:  chaves [0,2048) (2 waves x 16 x 32 BF16) | query [2048,2816) (12 x 32 BF16) | linha [2816,3072)
//       | somas [4096,4096+12*bn*4) (escores, depois exp F32)
//  exp: prob BF16 [0,12*bn*2) (sobre as chaves mortas)
//  PV:  V da wave w em [3072+w*2048, ...) (16 canais x bn BF16; somas mortas depois do denominador)
/**
 * Stub de compatibilidade: no gfx1151 a atenção split QSA roda em f3_qsahc/qsahc_device.h (sem MFMA CDNA).
 * @param c configuração do runtime
 * @param t tarefa
 * @return void
 * @llmdoc Nunca chamado no gfx1151; dispara __builtin_trap caso alcançado.
 */
__device__ __attribute__((noinline)) void executar_atencao_split(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
#define QSD_RED (((MK_QSA_SPLIT_DIRETO)>>2)&1)
/**
 * Stub de compatibilidade para atenção split rápida (CDNA MFMA removida no gfx1151).
 * @param c configuração do runtime
 * @param t tarefa
 * @return void
 * @llmdoc Nunca chamado no gfx1151; dispara __builtin_trap caso alcançado.
 */
__device__ __forceinline__ void executar_atencao_split_rapida(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// R82: CORPO 33 com a mesma aritmetica por elemento do redutor abaixo, sem o laco serial da thread 0 nem
// cargas dependentes no laco das cadeias:
//  - maximo das particoes por borboleta fmaxf na wave 0 (fmaxf e exato e nao ha NaN: os maximos publicados
//    partem de -1e20; so o sinal de um maximo zero poderia diferir e ele so entra em exp2(+-0)=1, v_exp_f32);
//  - fator_part[q] e somas[q] por lane q (mesma expressao por elemento); den_classe / arvore 64 na thread 0
//    como antes;
//  - cadeias: as mesmas quatro cadeias por canal na mesma ordem de FMA, com as parciais de quatro particoes
//    consecutivas (uma por cadeia) carregadas juntas antes das FMA (particao >= ativos vale +0 como em
//    parcial_qsa).
// ESP-QSA2 bit 4 (REDUTOR): endereço/início dos acessos do CORPO 33 rápido da tabela do poll (ponteiros_lds.h),
// instâncias TAB=true/false como no split (mesmos endereços, mesmas cargas e contas).
#define QSR_B(k) (TAB ? MK_PV_E(k) : base(c,a[k]))
#define QSR_I(k) (TAB ? MK_PV_I(k) : inicio(a[k]))
template<bool TAB> __device__ __attribute__((noinline)) void executar_atencao_reduzir_rapido_pv(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    MK_LDS_FOLHA(float,max_part,528,64);MK_LDS_FOLHA(float,den_part,784,64);
    MK_LDS_FOLHA(float,fator_part,1040,64);MK_LDS_FOLHA(float,somas,1296,64);
    MK_LDS_FOLHA(float,den_classe,7312,2);MK_LDS_FOLHA(float,controle,512,4);
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t h=uint32_t(t.cabeca),hl=h%12;
    auto* out=reinterpret_cast<uint16_t*>(QSR_B(5))+QSR_I(5);
    // P3-QSA: gate fundido (contrato reduzir_gate_p3): gate lido no início (2 elementos por lane, j=tid+128k).
    const uint32_t nb=h?6u:7u;
    const bool fundido=t.acessos_quantidade>nb;
    uint16_t* gout=fundido ? reinterpret_cast<uint16_t*>(QSR_B(nb+1))+QSR_I(nb+1) : nullptr;
    float gval[2]={0.0f,0.0f};
    if(fundido) {
        const auto* gin=reinterpret_cast<const uint16_t*>(QSR_B(nb))+QSR_I(nb);
        for(uint32_t k=0;k<2;++k) {
            const uint32_t j=threadIdx.x+k*blockDim.x;
            if(j<256)gval[k]=__uint_as_float(uint32_t(gin[j])<<16);
        }
        if(!h && !threadIdx.x)(reinterpret_cast<int32_t*>(QSR_B(nb+2))+QSR_I(nb+2))[0]=0;
    }
    int64_t req=0;
    bool ativo;
    if(TAB) {  // linha_ativa com o endereço da tabela (mesmo teste)
        req=reinterpret_cast<const int32_t*>(MK_PV_E(4))[t.inicio];
        ativo=req>=0 && uint64_t(req)<p(c,t,Parametro::PARTES);
    } else ativo=linha_ativa(c,t,a[4],req);
    if(!h && !threadIdx.x)(reinterpret_cast<int32_t*>(QSR_B(6))+QSR_I(6))[0]=ativo ? 0:1;
    if(!ativo) {
        for(uint32_t j=threadIdx.x;j<256;j+=blockDim.x) {
            out[j]=0;
            if(fundido)gout[j]=uint16_t(__float_as_uint(operadores::qsa_gate_bf16(0.0f,gval[j/blockDim.x]))>>16);
        }
        return;
    }
    const uint32_t n=uint32_t(p(c,t,Parametro::SELECIONADOS)),splits=uint32_t(p(c,t,Parametro::QSA_KV_SPLITS)),
        bn=uint32_t(p(c,t,Parametro::QSA_BLOCK_N));
    uint32_t part=0,ativos=0;qsa_split_particao(n,splits,bn,part,ativos);
    const float* pmax=reinterpret_cast<const float*>(QSR_B(1))+QSR_I(1);
    const float* pden=reinterpret_cast<const float*>(QSR_B(2))+QSR_I(2);
    MK_MARCA_CORPO_ESPERA(0);  // CONTA-PASSO (só perfil-salto 3): entrada (linha ativa, parâmetros, gate)
    // RED-CARGAS (§158 #4): com 128 threads e S = splits em {16, 32, 64}, as S parciais de cada canal j (j = tid e
    // tid+128) saem todas em voo no início (antes do máximo das partições), em vez de lotes de 8 com espera; o mesmo
    // carga() (0 se q >= ativos). O denominador por classe (S 16/32) e a árvore 64 (S 64) vão para as lanes da wave 0
    // (antes: thread 0, ~60 passos de LDS): mesmas folhas fmaf(den[p], fator[p], somas[par]), mesma árvore
    // estridada esquerda+direita (somar_f32_isolado; = ArvoreFluxo das folhas bitreversas), mesmos pares e fmaf da
    // árvore 64 e a mesma soma (s0+s16)+(s32+s48). As cadeias por canal: mesmas FMA, mesma ordem nas 4 cadeias e o
    // mesmo total. Bits por construção; outras formas seguem o caminho abaixo.
    if(blockDim.x==128 && (splits==16 || splits==32 || splits==64)) {
        const float* pb=reinterpret_cast<const float*>(QSR_B(0))+QSR_I(0)+hl*256;
        const auto carga=[&](uint32_t q,uint32_t j)->float {
            return q<ativos && q<operadores::QSA_PARTES_MAX ? pb[uint64_t(q)*12*256+j]:0.0f; };
        const auto cadeias=[&](const float* v,uint32_t S)->float {
            float acc_part[4];
#pragma unroll
            for(uint32_t r=0;r<4;++r) {
                float primeiro=v[r+4]*fator_part[r+4];
                asm volatile("" : "+v"(primeiro));  // produto materializado (volatile do legado)
                acc_part[r]=__builtin_fmaf(fator_part[r],v[r],primeiro);
            }
#pragma unroll
            for(uint32_t q0=8;q0<64;q0+=8) {
                if(q0<S) {
#pragma unroll
                    for(uint32_t r=0;r<4;++r)acc_part[r]=__builtin_fmaf(fator_part[q0+r],v[q0+r],acc_part[r]);
                    if(q0+4<S)
#pragma unroll
                        for(uint32_t r=0;r<4;++r)acc_part[r]=__builtin_fmaf(fator_part[q0+4+r],v[q0+4+r],acc_part[r]);
                }
            }
            return (acc_part[0]+acc_part[2])+(acc_part[1]+acc_part[3]);
        };
        float vp[2][32];
        if(splits<=32) {
#pragma unroll
            for(uint32_t k=0;k<2;++k)
#pragma unroll
                for(uint32_t q=0;q<32;++q)vp[k][q]=q<splits ? carga(q,threadIdx.x+128*k):0.0f;
        }
        if(threadIdx.x<64) {
            const uint32_t q=threadIdx.x;
            const float mp=q<ativos ? pmax[q*12+hl]:-INFINITY,dp=q<ativos ? pden[q*12+hl]:0;
            max_part[q]=mp;den_part[q]=dp;
            float m=mp;
#pragma unroll
            for(uint32_t d=32;d;d>>=1)m=fmaxf(m,__shfl_xor(m,int(d),64));
            const float f=q<ativos ? qsa_exp2_original(mp-m):0;
            float s=dp*f;
            asm volatile("" : "+v"(s));  // somas[q] materializado (no legado: gravado na LDS e relido)
            fator_part[q]=f;somas[q]=s;
            if(splits==64) {
                const float dp8=__shfl_down(dp,8u,64),f8=__shfl_down(f,8u,64);
                if((q%16)<8)s=__builtin_fmaf(dp8,f8,s);
#pragma unroll
                for(uint32_t d=4;d;d>>=1) {
                    const float o=__shfl_down(s,d,64);
                    if((q%16)<d)s=s+o;
                }
                const float s16=__shfl(s,16,64),s32=__shfl(s,32,64),s48=__shfl(s,48,64);
                if(!q)controle[1]=(s+s16)+(s32+s48);
            } else {
                const uint32_t metade=splits/2,cl=q/metade,k=q%metade,proprio=k+cl*metade,par=k+(1-cl)*metade;
                const float dpp=__shfl(dp,int(proprio),64),fp=__shfl(f,int(proprio),64),sp=__shfl(s,int(par),64);
                float x=__builtin_fmaf(dpp,fp,sp);
                for(uint32_t d=metade/2;d;d>>=1) {
                    const float o=__shfl_down(x,d,64);
                    if(k<d)x=operadores::somar_f32_isolado(x,o);
                }
                if(q<splits && !k)den_classe[cl]=x;
                if(!q)controle[1]=0.0f;
            }
        }
        __syncthreads();
        MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): máximo/denominador (wave 0)
#pragma unroll
        for(uint32_t k=0;k<2;++k) {
            const uint32_t j=threadIdx.x+128*k;
            float total;
            if(splits<=32)total=cadeias(vp[k],splits);
            else {
                float v64[64];
#pragma unroll
                for(uint32_t q=0;q<64;++q)v64[q]=carga(q,j);
                total=cadeias(v64,64);
            }
            const float d=splits==64 ? controle[1] : den_classe[((j/4)&(splits/2)) ? 1:0];
            const float valor=d>0 ? total/d:0;
            const uint16_t ob=uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
            out[j]=ob;
            if(fundido)gout[j]=uint16_t(__float_as_uint(
                operadores::qsa_gate_bf16(__uint_as_float(uint32_t(ob)<<16),gval[k]))>>16);
        }
        MK_MARCA_CORPO(3);  // CONTA-PASSO (só perfil-salto 3): cadeias das parciais + gate emitidos
        return;
    }
    if(threadIdx.x<64) {
        const uint32_t q=threadIdx.x;
        const float mp=q<ativos ? pmax[q*12+hl]:-INFINITY,dp=q<ativos ? pden[q*12+hl]:0;
        max_part[q]=mp;den_part[q]=dp;
        float m=mp;
#pragma unroll
        for(uint32_t d=32;d;d>>=1)m=fmaxf(m,__shfl_xor(m,int(d),64));
        const float f=q<ativos ? qsa_exp2_original(mp-m):0;
        fator_part[q]=f;somas[q]=dp*f;
    }
    __syncthreads();
    MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): máximo/denominador das partições
    if(!threadIdx.x) {
        if(splits==32 || splits==16)
            for(uint32_t classe=0;classe<2;++classe)
                den_classe[classe]=splits==32
                    ? operadores::qsa_den_classe<4>(den_part,fator_part,somas,classe)
                    : operadores::qsa_den_classe<3>(den_part,fator_part,somas,classe);
        const uint32_t linhas_den=splits==64 ? 64:0;
        const bool den_fma64=splits==64;
        for(uint32_t r=0;r<linhas_den;r+=16)
            for(uint32_t d=8;d;d>>=1)
                for(uint32_t j=0;j<d;++j)
                    somas[r+j]=den_fma64 && d==8
                        ? __builtin_fmaf(den_part[r+j+8],fator_part[r+j+8],somas[r+j])
                        : somas[r+j]+somas[r+j+d];
        controle[1]=splits<=32 ? 0.0f : (somas[0]+somas[16])+(somas[32]+somas[48]);
    }
    __syncthreads();
    MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): denominador por classe (thread 0)
    const float* pb=reinterpret_cast<const float*>(QSR_B(0))+QSR_I(0)+hl*256;
    for(uint32_t j=threadIdx.x;j<256;j+=blockDim.x) {
        auto carga=[&](uint32_t q)->float { return q<ativos && q<operadores::QSA_PARTES_MAX ? pb[uint64_t(q)*12*256+j]:0.0f; };
        float v0[4],v1[4];
#pragma unroll
        for(uint32_t r=0;r<4;++r) { v0[r]=carga(r);v1[r]=carga(r+4); }
        float acc_part[4];
#pragma unroll
        for(uint32_t r=0;r<4;++r) {
            float primeiro=v1[r]*fator_part[r+4];
            asm volatile("" : "+v"(primeiro));  // produto materializado (volatile do legado)
            acc_part[r]=__builtin_fmaf(fator_part[r],v0[r],primeiro);
        }
        for(uint32_t q0=8;q0<splits;q0+=8) {
            float w0[4],w1[4];
#pragma unroll
            for(uint32_t r=0;r<4;++r) { w0[r]=carga(q0+r);w1[r]=q0+4<splits ? carga(q0+4+r):0.0f; }
#pragma unroll
            for(uint32_t r=0;r<4;++r)acc_part[r]=__builtin_fmaf(fator_part[q0+r],w0[r],acc_part[r]);
            if(q0+4<splits)
#pragma unroll
                for(uint32_t r=0;r<4;++r)acc_part[r]=__builtin_fmaf(fator_part[q0+4+r],w1[r],acc_part[r]);
        }
        const float total=(acc_part[0]+acc_part[2])+(acc_part[1]+acc_part[3]);
        const float d=splits==64 ? controle[1] : den_classe[((j/4)&(splits/2)) ? 1:0];
        const float valor=d>0 ? total/d:0;
        const uint16_t ob=uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
        out[j]=ob;
        if(fundido)gout[j]=uint16_t(__float_as_uint(
            operadores::qsa_gate_bf16(__uint_as_float(uint32_t(ob)<<16),gval[j/blockDim.x]))>>16);
    }
    MK_MARCA_CORPO(3);  // CONTA-PASSO (só perfil-salto 3): cadeias das parciais + gate emitidos
}
__device__ __forceinline__ void executar_atencao_reduzir_rapido(const ConfigRuntime& c,const TarefaGPU& t) {
    if(::megakernel::ponteiros_lds::corrente(t)) executar_atencao_reduzir_rapido_pv<true>(c,t);
    else executar_atencao_reduzir_rapido_pv<false>(c,t);
}
// CORPO 33: reducer do CORPO 28 sobre as parciais das S tarefas do grupo.
__device__ __attribute__((noinline)) void executar_atencao_reduzir(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_LDS_FOLHA(float,max_part,528,64);MK_LDS_FOLHA(float,den_part,784,64);
    MK_LDS_FOLHA(float,fator_part,1040,64);MK_LDS_FOLHA(float,somas,1296,64);
    MK_LDS_FOLHA(float,den_classe,7312,2);MK_LDS_FOLHA(float,controle,512,4);
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t h=uint32_t(t.cabeca),hl=h%12,row=t.inicio;
    auto* out=reinterpret_cast<uint16_t*>(base(c,a[5]))+inicio(a[5]);
    int64_t req=0;
    const bool ativo=linha_ativa(c,t,a[4],req);
    if(!h && !threadIdx.x)(reinterpret_cast<int32_t*>(base(c,a[6]))+inicio(a[6]))[0]=ativo ? 0:1;
    if(!ativo) {
        for(uint32_t j=threadIdx.x;j<256;j+=blockDim.x)out[j]=0;
        return;
    }
    (void)row;
    const uint32_t n=uint32_t(p(c,t,Parametro::SELECIONADOS)),splits=uint32_t(p(c,t,Parametro::QSA_KV_SPLITS)),
        bn=uint32_t(p(c,t,Parametro::QSA_BLOCK_N));
    uint32_t part=0,ativos=0;qsa_split_particao(n,splits,bn,part,ativos);
    const float* pmax=reinterpret_cast<const float*>(base(c,a[1]))+inicio(a[1]);
    const float* pden=reinterpret_cast<const float*>(base(c,a[2]))+inicio(a[2]);
    if(threadIdx.x<64) {
        const uint32_t q=threadIdx.x;
        max_part[q]=q<ativos ? pmax[q*12+hl]:-INFINITY;
        den_part[q]=q<ativos ? pden[q*12+hl]:0;
    }
    __syncthreads();
    const operadores::ParciaisQSA parciais{const_cast<float*>(reinterpret_cast<const float*>(base(c,a[0])))+inicio(a[0])+hl*256,
        12*256,0};
    if(!threadIdx.x) {
        float m=-INFINITY;
        for(uint32_t q=0;q<ativos;++q)m=fmaxf(m,max_part[q]);
        for(uint32_t q=0;q<64;++q) {
            fator_part[q]=q<ativos ? qsa_exp2_original(max_part[q]-m):0;
            somas[q]=den_part[q]*fator_part[q];
        }
        if(splits==32 || splits==16)
            for(uint32_t classe=0;classe<2;++classe)
                den_classe[classe]=splits==32
                    ? operadores::qsa_den_classe<4>(den_part,fator_part,somas,classe)
                    : operadores::qsa_den_classe<3>(den_part,fator_part,somas,classe);
        const uint32_t linhas_den=splits==64 ? 64:0;
        const bool den_fma64=splits==64;
        for(uint32_t r=0;r<linhas_den;r+=16)
            for(uint32_t d=8;d;d>>=1)
                for(uint32_t j=0;j<d;++j)
                    somas[r+j]=den_fma64 && d==8
                        ? __builtin_fmaf(den_part[r+j+8],fator_part[r+j+8],somas[r+j])
                        : somas[r+j]+somas[r+j+d];
        controle[1]=splits<=32 ? 0.0f : (somas[0]+somas[16])+(somas[32]+somas[48]);
    }
    __syncthreads();
    for(uint32_t j=threadIdx.x;j<256;j+=blockDim.x) {
        float acc_part[4];
        for(uint32_t r=0;r<4;++r) {
            volatile float primeiro=operadores::parcial_qsa(parciais,ativos,r+4,j)*fator_part[r+4];
            float x=__builtin_fmaf(fator_part[r],operadores::parcial_qsa(parciais,ativos,r,j),primeiro);
            for(uint32_t q=r+8;q<splits;q+=4)
                x=__builtin_fmaf(fator_part[q],operadores::parcial_qsa(parciais,ativos,q,j),x);
            acc_part[r]=x;
        }
        const float total=(acc_part[0]+acc_part[2])+(acc_part[1]+acc_part[3]);
        const float d=splits==64 ? controle[1] : den_classe[((j/4)&(splits/2)) ? 1:0];
        const float valor=d>0 ? total/d:0;
        out[j]=uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
    }
}
#endif
