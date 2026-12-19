#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
// G1 (R73, só desempenho, sobre os corpos R73): conv GDN e
// GDN_PREPARAR fundidos por cabeça (docs/entregas/DIAGNOSTICO-ASTRA-PARALELISMO-2026-10-09/
// 16-FUSOES-MOE-GDN.md, G1). Incluído por operacoes.h dentro de megakernel::operadores, depois de
// corpos_r73.h (reutiliza r73_i32, r73_conv_escritor e a mesma guarda de slots distintos).
//
// CORPO 6, ENTRADA_ISOLADA=2 (QK): tarefa (request r, cabeça K kh). Wave 0 = canais Q kh*128..,
// wave 1 = canais K 2048+kh*128..; cada lane tem os canais 2*lane e 2*lane+1 da cabeça, os mesmos
// do l2norm do GDN_PREPARAR. Por canal: o corpo conv R73 literal (produtos BF16, soma tap0..3,
// SiLU exp2, RNE, publicação da janela no slot de saída) e a foto conv.saida BF16; depois, por
// token, a norma L2 literal do GDN_PREPARAR (DPP row_shr/bcast, sqrt, divisão T4 ou recíproco+MUL
// T1, escala de Q) sobre o MESMO BF16 que o GDN_PREPARAR leria de conv.saida.
// CORPO 6, ENTRADA_ISOLADA=3 (V+gates): tarefa (request r, par de cabeças V vp). Wave w = cabeça
// 2vp+w (canais 4096+(2vp+w)*128..); conv R73 literal, foto conv.saida e cópia BF16->F32 em
// prepared; gates g/beta das cabeças 2vp, 2vp+1 de cada token com as expressões literais.
// Guarda e controles comuns (mesmos predicados de contrato_conv_gdn_r73).
//
// Responsabilidades:
//   - contrato do CORPO 6 com ENTRADA_ISOLADA 2 e 3 (contrato_conv_prep_g1, g1_controles, g1_faixa);
//   - conv R73 de um canal (g1_conv_canal, g1_conv_ler, g1_conv_canal_op) e o corpo fundido executar_conv_prep_g1.
// @package megakernel.native.gfx1151
// @llmdoc O corpo é preso às formas atuais (uma cabeça de 128 canais por wave em 64 lanes × 2 canais, blockDim 128,
//   pares de cabeças V por tarefa, a escala 1/√128 literal do Q e o kernel da conv de 4 taps); por isso a guarda e o
//   corpo leem as dimensões da GDN como literais, e uma forma diferente cai no caminho de antes.
__device__ bool g1_controles(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* ctl,uint64_t B,uint64_t T,
        uint64_t slots) {
    const uint64_t r=uint64_t(t.requisicao);
    if(!gdn_span(c,ctl[0],1,TipoDado::I32,B) || inicio(ctl[0]) || !gdn_span(c,ctl[1],1,TipoDado::I32,B) ||
       inicio(ctl[1]) || !gdn_span(c,ctl[2],1,TipoDado::I32,1) || inicio(ctl[2])!=r ||
       !gdn_span(c,ctl[3],1,TipoDado::I32,B+1) || inicio(ctl[3]))return false;
    const int32_t* si=r73_i32(c,ctl[0]);const int32_t* so=r73_i32(c,ctl[1]);const int32_t* cu=r73_i32(c,ctl[3]);
    for(uint32_t s=0;s<B;++s)
        if(si[s]<-1 || so[s]<-1 || si[s]>=int64_t(slots) || so[s]>=int64_t(slots))return false;
    if(si[r]<0 || so[r]<0)return true;
    const int32_t b0=cu[r],b1=cu[r+1];
    if(b0!=int32_t(r*T) || b1<b0 || b1-b0>int32_t(T))return false;
    if(b1==b0)return true;
    for(uint32_t s=0;s<B;++s)
        if(s!=r && r73_conv_escritor(si,so,cu,s) && (so[s]==so[r] || so[s]==si[r] || si[s]==so[r]))return false;
    return true;
}
// Faixa de canais [c0,c0+n) de UM request: x (T linhas), pool virtual, y (T linhas).
__device__ bool g1_faixa(const ConfigRuntime& c,const AcessoGPU* x,const AcessoGPU& pool,const AcessoGPU* y,
        uint64_t r,uint64_t T,uint64_t c0,uint64_t n,uint64_t ld,uint64_t C,uint64_t L,uint64_t slots) {
    for(uint32_t j=0;j<T;++j)
        if(!gdn_span(c,x[j],1,TipoDado::BF16,n) || x[j].buffer!=x[0].buffer || inicio(x[j])!=(r*T+j)*ld+c0 ||
           !gdn_span(c,y[j],2,TipoDado::BF16,n) || y[j].buffer!=y[0].buffer || inicio(y[j])!=(r*T+j)*C+c0)return false;
    return gdn_span(c,pool,3,TipoDado::BF16,n*L) && inicio(pool)==(r*C+c0)*L &&
        c.vinculos[pool.buffer].elementos==slots*C*L;
}
// Acessos QK (6T+7): 0..T xq | T..2T xk | 2T peso | 2T+1 pool q | 2T+2 pool k | 2T+3..3T+3 yq |
// 3T+3..4T+3 yk | 4T+3..5T+3 prep q | 5T+3..6T+3 prep k | 6T+3..6T+7 controles (si, so, aceites[r], cu).
// Acessos V (7T+8): 0..T x | T peso | T+1 pool | T+2..2T+2 y | 2T+2..3T+2 prep v |
// 3T+2..4T+2 gb g | 4T+2..5T+2 gb beta | 5T+2..6T+2 a (qkvz) | 6T+2..7T+2 b (qkvz) | 7T+2 A_log |
// 7T+3 dt_bias | 7T+4..7T+8 controles.
__device__ bool contrato_conv_prep_g1(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t fase=parametro(c,t,Parametro::ENTRADA_ISOLADA),C=parametro(c,t,Parametro::CANAIS),
        L=parametro(c,t,Parametro::TAMANHO),T=parametro(c,t,Parametro::CONTEXTO),ld=parametro(c,t,Parametro::DIM),
        slots=parametro(c,t,Parametro::LOTE_BUFFER),layout=parametro(c,t,Parametro::GRUPOS),
        B=parametro(c,t,Parametro::PARTES),Q=10240;
    if(t.opcode!=uint32_t(Opcode::CONVOLUCAO) || (fase!=2 && fase!=3) || C!=10240 ||
       parametro(c,t,Parametro::KERNEL)!=4 || parametro(c,t,Parametro::DILATACAO)!=1 ||
       (T!=1 && T!=4) || (L!=3 && L!=6) || T+2>L || ld<16480 || layout>1 || !slots || slots>65536 ||
       !B || B>8 || B>slots || t.requisicao<0 || uint64_t(t.requisicao)>=B || blockDim.x!=128 ||
       t.acessos_quantidade!=(fase==2 ? 6*T+7 : 7*T+8))return false;
    const uint64_t r=uint64_t(t.requisicao);
    if(fase==2) {
        const uint64_t kh=t.cabeca;
        if(t.cabeca<0 || kh>=16 || t.inicio!=kh*128 || t.quantidade!=128)return false;
        if(!g1_faixa(c,a,a[2*T+1],a+2*T+3,r,T,kh*128,128,ld,C,L,slots) ||
           !g1_faixa(c,a+T,a[2*T+2],a+3*T+3,r,T,2048+kh*128,128,ld,C,L,slots) ||
           a[3*T+3].buffer!=a[2*T+3].buffer || a[2*T+2].buffer!=a[2*T+1].buffer || a[T].buffer!=a[0].buffer ||
           !gdn_span(c,a[2*T],1,TipoDado::BF16,C*4) || !c.vinculos[a[2*T].buffer].imutavel)return false;
        for(uint32_t j=0;j<T;++j)
            if(!gdn_span(c,a[4*T+3+j],2,TipoDado::F32,128) || a[4*T+3+j].buffer!=a[4*T+3].buffer ||
               inicio(a[4*T+3+j])!=(r*T+j)*Q+kh*128 ||
               !gdn_span(c,a[5*T+3+j],2,TipoDado::F32,128) || a[5*T+3+j].buffer!=a[4*T+3].buffer ||
               inicio(a[5*T+3+j])!=(r*T+j)*Q+2048+kh*128)return false;
        return g1_controles(c,t,a+6*T+3,B,T,slots);
    }
    const uint64_t vp=t.cabeca,c0=4096+vp*256;
    if(t.cabeca<0 || vp>=24 || t.inicio!=c0 || t.quantidade!=256)return false;
    if(!g1_faixa(c,a,a[T+1],a+T+2,r,T,c0,256,ld,C,L,slots) ||
       !gdn_span(c,a[T],1,TipoDado::BF16,C*4) || !c.vinculos[a[T].buffer].imutavel)return false;
    for(uint32_t j=0;j<T;++j) {
        const uint64_t row=r*T+j;
        if(!gdn_span(c,a[2*T+2+j],2,TipoDado::F32,256) || a[2*T+2+j].buffer!=a[2*T+2].buffer ||
           inicio(a[2*T+2+j])!=row*Q+c0 ||
           !gdn_span(c,a[3*T+2+j],2,TipoDado::F32,2) || a[3*T+2+j].buffer!=a[3*T+2].buffer ||
           inicio(a[3*T+2+j])!=row*96+2*vp ||
           !gdn_span(c,a[4*T+2+j],2,TipoDado::F32,2) || a[4*T+2+j].buffer!=a[3*T+2].buffer ||
           inicio(a[4*T+2+j])!=row*96+48+2*vp ||
           !gdn_span(c,a[5*T+2+j],1,TipoDado::BF16,2) || a[5*T+2+j].buffer!=a[0].buffer ||
           inicio(a[5*T+2+j])!=row*ld+16384+48+2*vp ||
           !gdn_span(c,a[6*T+2+j],1,TipoDado::BF16,2) || a[6*T+2+j].buffer!=a[0].buffer ||
           inicio(a[6*T+2+j])!=row*ld+16384+2*vp)return false;
    }
    if(!gdn_span(c,a[7*T+2],1,TipoDado::BF16,48) || inicio(a[7*T+2]) || !c.vinculos[a[7*T+2].buffer].imutavel ||
       !gdn_span(c,a[7*T+3],1,TipoDado::BF16,48) || inicio(a[7*T+3]) || !c.vinculos[a[7*T+3].buffer].imutavel)
        return false;
    return g1_controles(c,t,a+7*T+4,B,T,slots);
}
// Conv R73 literal de UM canal (mesmas expressões de executar_conv_gdn_r73); devolve os BF16 de y.
__device__ __forceinline__ void g1_conv_canal(const uint16_t* x,const uint16_t* w,uint16_t* pool,uint16_t* y,
        uint32_t ch,int32_t si,int32_t so,int32_t n,uint32_t off,uint32_t T,uint32_t C,uint32_t L,uint32_t ld,
        uint32_t layout,uint16_t yv[4]) {
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    auto idx=[&](int32_t s,uint32_t ch,uint32_t col){
        return layout ? uint64_t(s)*C*L+uint64_t(col)*C+ch : (uint64_t(s)*C+ch)*L+col;};
    if(n<=0) { for(uint32_t j=0;j<T;++j){y[uint64_t(j)*C+ch]=0;yv[j]=0;} return; }
    float h[3];uint16_t hist[2];
    for(uint32_t i=0;i<3;++i)h[i]=bf(pool[idx(si,ch,off+i)]);
    for(uint32_t i=0;i<2;++i)hist[i]=pool[idx(si,ch,off+1+i)];
    for(uint32_t j=0;j<T;++j) {
        if(int32_t(j)>=n) { y[uint64_t(j)*C+ch]=0;yv[j]=0;continue; }
        const float xj=bf(x[uint64_t(j)*ld+ch]);
        float soma=0;
        for(uint32_t tap=0;tap<4;++tap)
            soma+=arredondar_bf16((tap<3?h[tap]:xj)*bf(w[uint64_t(ch)*4+tap]));
        const float expoente=(0.0f-soma)*0x1.715476p+0f;
        yv[j]=gdn_rne(soma/(1.0f+exp2f(expoente)));
        y[uint64_t(j)*C+ch]=yv[j];
        h[0]=h[1];h[1]=h[2];h[2]=xj;
    }
    pool[idx(so,ch,0)]=hist[0];pool[idx(so,ch,1)]=hist[1];
    for(int32_t j=0;j<n;++j)pool[idx(so,ch,2+j)]=x[uint64_t(j)*ld+ch];
}
// GDN-CORPO bit 8: operandos de UM canal (x dos T tokens, taps do peso e histórico do pool no slot de entrada) lidos
// antes de qualquer gravação, com as mesmas guardas de g1_conv_canal (nada com n<=0; x só para j<n).
struct G1ConvOp { uint16_t x[4],w[4],hp[3]; };
__device__ __forceinline__ void g1_conv_ler(const uint16_t* x,const uint16_t* w,const uint16_t* pool,uint32_t ch,
        int32_t si,int32_t n,uint32_t off,uint32_t T,uint32_t C,uint32_t L,uint32_t ld,uint32_t layout,G1ConvOp& o) {
    auto idx=[&](int32_t s,uint32_t ch,uint32_t col){
        return layout ? uint64_t(s)*C*L+uint64_t(col)*C+ch : (uint64_t(s)*C+ch)*L+col;};
    if(n<=0)return;
    #pragma unroll
    for(uint32_t i=0;i<3;++i)o.hp[i]=pool[idx(si,ch,off+i)];
    #pragma unroll
    for(uint32_t tap=0;tap<4;++tap)o.w[tap]=w[uint64_t(ch)*4+tap];
    #pragma unroll
    for(uint32_t j=0;j<4;++j)if(j<T && int32_t(j)<n)o.x[j]=x[uint64_t(j)*ld+ch];
}
// O MESMO texto de g1_conv_canal com as leituras trocadas pelos valores de g1_conv_ler (h[i]=bf(hp[i]),
// hist[i]=hp[1+i], x[j]=o.x[j], w[tap]=o.w[tap]); gravações na mesma ordem.
__device__ __forceinline__ void g1_conv_canal_op(const G1ConvOp& o,uint16_t* pool,uint16_t* y,
        uint32_t ch,int32_t so,int32_t n,uint32_t T,uint32_t C,uint32_t L,uint32_t layout,uint16_t yv[4]) {
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    auto idx=[&](int32_t s,uint32_t ch,uint32_t col){
        return layout ? uint64_t(s)*C*L+uint64_t(col)*C+ch : (uint64_t(s)*C+ch)*L+col;};
    if(n<=0) { for(uint32_t j=0;j<T;++j){y[uint64_t(j)*C+ch]=0;yv[j]=0;} return; }
    float h[3];uint16_t hist[2];
    for(uint32_t i=0;i<3;++i)h[i]=bf(o.hp[i]);
    for(uint32_t i=0;i<2;++i)hist[i]=o.hp[1+i];
    #pragma unroll
    for(uint32_t j=0;j<4;++j) {
        if(j>=T)break;
        if(int32_t(j)>=n) { y[uint64_t(j)*C+ch]=0;yv[j]=0;continue; }
        const float xj=bf(o.x[j]);
        float soma=0;
        for(uint32_t tap=0;tap<4;++tap)
            soma+=arredondar_bf16((tap<3?h[tap]:xj)*bf(o.w[tap]));
        const float expoente=(0.0f-soma)*0x1.715476p+0f;
        yv[j]=gdn_rne(soma/(1.0f+exp2f(expoente)));
        y[uint64_t(j)*C+ch]=yv[j];
        h[0]=h[1];h[1]=h[2];h[2]=xj;
    }
    pool[idx(so,ch,0)]=hist[0];pool[idx(so,ch,1)]=hist[1];
    #pragma unroll
    for(uint32_t j=0;j<4;++j)if(int32_t(j)<n)pool[idx(so,ch,2+j)]=o.x[j];
}
MK_PV_GDN_FUNC(executar_conv_prep_g1) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t fase=parametro(c,t,Parametro::ENTRADA_ISOLADA),C=parametro(c,t,Parametro::CANAIS),
        L=parametro(c,t,Parametro::TAMANHO),T=parametro(c,t,Parametro::CONTEXTO),ld=parametro(c,t,Parametro::DIM),
        layout=parametro(c,t,Parametro::GRUPOS),Q=10240;
    const uint32_t r=uint32_t(t.requisicao),lane=threadIdx.x%64,wave=threadIdx.x/64;
    const AcessoGPU* ctl=a+(fase==2 ? 6*T+3 : 7*T+4);
    const int32_t si=MK_PV_GDN_R73(ctl,0)[r],so=MK_PV_GDN_R73(ctl,1)[r];
    const int32_t* cu=MK_PV_GDN_R73(ctl,3);
    const int32_t n=si<0 || so<0 ? 0 : cu[r+1]-cu[r];
    int32_t ac=MK_PV_GDN_R73(ctl,2)[0]-1;ac=ac<0?0:ac>3?3:ac;
    const uint32_t off=uint32_t(ac)+3<=L ? uint32_t(ac) : L-3;
    MK_MARCA_CORPO_DEP(0,n);  // CONTA-PASSO (só perfil-salto 3): controle (slots, cu_seqlens, aceitos)
    const uint16_t* x=reinterpret_cast<const uint16_t*>(MK_PV_GDN_END(0))+uint64_t(r)*T*ld;
    const uint16_t* w=MK_PV_GDN_BF16(fase==2 ? 2*T : T);
    uint16_t* pool=reinterpret_cast<uint16_t*>(MK_PV_GDN_END(fase==2 ? 2*T+1 : T+1));
    uint16_t* y=reinterpret_cast<uint16_t*>(MK_PV_GDN_END(fase==2 ? 2*T+3 : T+2))+uint64_t(r)*T*C;
    float* qkv=reinterpret_cast<float*>(MK_PV_GDN_END(fase==2 ? 4*T+3 : 2*T+2))+uint64_t(r)*T*Q;
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    if(fase==2) {
        // GDN_PREPARAR (fast path dk=128 BF16): h=kh (Q) na wave 0, h=16+kh (K) na wave 1; j0=h*128+lane*2.
        const uint32_t hk=16,h=wave ? hk+uint32_t(t.cabeca) : uint32_t(t.cabeca),j0=h*128+lane*2;
        uint16_t yv[2][4];
        for(uint32_t i=0;i<2;++i)g1_conv_canal(x,w,pool,y,j0+i,si,so,n,off,T,C,L,ld,layout,yv[i]);
        MK_MARCA_CORPO_DEP(1,uint32_t(yv[1][0]));  // CONTA-PASSO (só perfil-salto 3): conv dos 2 canais (cargas x/w/pool)
        const bool l2norm_t1=T==1;  // TAMANHO do GDN_PREPARAR = T do passo
        for(uint32_t j=0;j<T;++j) {
            float x0=bf(yv[0][j]),x1=bf(yv[1][j]);
            // CONV-VOL (§129): sem `volatile` (era ida à memória privada sc0 sc1 por token); mul_f32_isolado
            // (contract off, R38) mantém o produto F32 sem contração com a soma: mesmos bits por construção.
            const float p0=mul_f32_isolado(x0,x0),p1=mul_f32_isolado(x1,x1);
            float soma=p0+p1;
            soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),280,15,15,true));
            soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),276,15,15,true));
            soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),274,15,15,true));
            soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),273,15,15,true));
            soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),322,10,15,true));
            soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),323,15,15,true));
            float divisor=__builtin_amdgcn_sqrtf(__shfl(soma,63,64)+1e-6f);
            for(uint32_t i=0;i<2;++i) {
                float normalizado;
                if(l2norm_t1) {
                    const float reciproco=__fdiv_rn(1.0f,divisor);
                    normalizado=mul_f32_isolado(i?x1:x0,reciproco);
                } else normalizado=__fdiv_rn(i?x1:x0,divisor);
                qkv[uint64_t(j)*Q+j0+i]=h<hk ? mul_f32_isolado(normalizado,0x1.6a09e6p-4f) : normalizado;
            }
        }
        MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): l2norm + gravação
        return;
    }
    // V: cópia BF16->F32 (ler_float de conv.saida) e gates das cabeças 2vp, 2vp+1.
    const uint32_t vp=uint32_t(t.cabeca),c0=4096+vp*256,ch0=c0+wave*128+lane*2;
    uint16_t yv[2][4];
    // GDN-MIUDOS (§158 #6), CONV-V-GATES: os operandos dos gates (qz[hv+h], qz[h], dt_bias[h], A_log[h]; entradas
    // imutáveis da tarefa) carregados antes da conv V, em vez de uma ida depois dela; mesmas expressões abaixo.
    uint16_t gq_a=0,gq_b=0,gdt=0,galog=0;
    if(threadIdx.x<2*T) {
        const uint32_t j=threadIdx.x/2,hv=48,h=2*vp+threadIdx.x%2,row=r*T+j;
        const uint16_t* qz=reinterpret_cast<const uint16_t*>(MK_PV_GDN_END(0))+uint64_t(row)*ld+16384;
        gq_a=qz[hv+h];gq_b=qz[h];
        gdt=reinterpret_cast<const uint16_t*>(MK_PV_GDN_END(7*T+3))[h];
        galog=reinterpret_cast<const uint16_t*>(MK_PV_GDN_END(7*T+2))[h];
    }
    G1ConvOp op[2]={};
    #pragma unroll
    for(uint32_t i=0;i<2;++i)g1_conv_ler(x,w,pool,ch0+i,si,n,off,T,C,L,ld,layout,op[i]);  // canais distintos
    #pragma unroll
    for(uint32_t i=0;i<2;++i)g1_conv_canal_op(op[i],pool,y,ch0+i,so,n,T,C,L,layout,yv[i]);
    MK_MARCA_CORPO_DEP(1,uint32_t(yv[1][0]));  // CONTA-PASSO (só perfil-salto 3): conv dos 2 canais (cargas x/w/pool)
    for(uint32_t j=0;j<T;++j)for(uint32_t i=0;i<2;++i)qkv[uint64_t(j)*Q+ch0+i]=bf(yv[i][j]);
    if(threadIdx.x<2*T) {
        const uint32_t j=threadIdx.x/2,hv=48,h=2*vp+threadIdx.x%2,row=r*T+j;
        float* gb=reinterpret_cast<float*>(MK_PV_GDN_END(3*T+2))+uint64_t(row)*96;
        float v=bf(gq_a)+bf(gdt);
        float alog=bf(galog);
        float sp;
        if (v>20.0f) sp=v;
        else {
            float base2=__builtin_amdgcn_logf(1.0f+exp2f(v*0x1.715476p+0f));
            const float hi=__builtin_bit_cast(float,0x3f317217u);
            const float lo=__builtin_bit_cast(float,0x3377d1cfu);
            const float produto=mul_f32_isolado(base2,hi);  // CONV-VOL (§129): sem `volatile`
            float resto=fmaf(base2,hi,-produto);
            resto=fmaf(base2,lo,resto);
            sp=fmaf(base2,hi,resto);
        }
        gb[h]=(0.0f-exp2f(alog*0x1.715476p+0f))*sp;
        float beta=sigmoid_triton(bf(gq_b));
        gb[hv+h]=arredondar_bf16(beta);
    }
    MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): cópia V + gates
}
MK_PV_GDN_DESP(executar_conv_prep_g1)  // PONTEIROS bit 2 (§202)
