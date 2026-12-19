#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395 F4: a cópia do CORPO 12 usa global_load/store_b128 sem bits de cache e espera as gravações pelo
//   vscnt (coerencia_rdna.h); o resto é o do gfx942. Canais da conv, cabeças, dimensão de cabeça e estado por cabeça
//   da GDN vêm de dimensoes_modelo.h; o kernel da conv (4 taps) e a cópia do flush em voltas de 8 × 16 B seguem presos
//   às formas atuais.
// R73 (só desempenho): cópias/estado GDN por request
// repartidos entre CTAs sem mudar a sequência de operações de nenhum elemento.
// Incluído por operacoes.h DENTRO de namespace megakernel::operadores, depois
// dos corpos 6/10 originais (reutiliza gdn_span/gdn_i32/gdn_bf16/gdn_rne).
//
//  - CORPO 6 com ENTRADA_ISOLADA=1: conv1d K4 de um request numa FAIXA de canais
//    [inicio, inicio+quantidade). Por canal é o corpo executar_conv_gdn_pool
//    (mesmos produtos BF16, soma tap0..tap3, SiLU exp2, RNE e publicação da
//    janela no slot de saída), só que cada tarefa cobre uma faixa.
//  - CORPO 10 com ENTRADA_ISOLADA=1: publisher GDN de um (request, head): zeros
//    nas linhas >= n, records k/u/g, flush do checkpoint do head e saída BF16,
//    com os mesmos casts e as mesmas condições de retorno do publisher inteiro.
//  - CORPO 12: cópia S_h->estado em 16 bytes por lane (bits copiados).
//
// Dependência entre requests (R56 #6b): o slot vivo não é conhecido no HOST. As
// variantes declaram o acesso ao pool numa coordenada VIRTUAL por request
// (request r ocupa a faixa do "slot r"; slots>=B), disjunta entre requests e
// sobreposta a todo acesso real de pool inteiro (que segue declarado inteiro).
// Isso só é válido se os slots vivos dos requests escritores forem distintos:
// cada tarefa confere isso no device (como validar_publicacao_ple_caller) e,
// se dois requests escritores compartilham slot, a tarefa é recusada
// (DESCRITOR_INVALIDO), nunca executada com a ordem trocada.
__device__ inline const int32_t* r73_i32(const ConfigRuntime& c,const AcessoGPU& a) {
    return reinterpret_cast<const int32_t*>(c.vinculos[a.buffer].endereco)+inicio(a);
}
// Requests que tocam o pool conv: slot de entrada e de saída válidos e n>0
// (PAD e n=0 não leem nem gravam o pool no corpo 6).
__device__ inline bool r73_conv_escritor(const int32_t* si,const int32_t* so,const int32_t* cu,uint32_t s) {
    return si[s]>=0 && so[s]>=0 && cu[s+1]-cu[s]>0;
}
__device__ bool contrato_conv_gdn_r73(const ConfigRuntime& c,const TarefaGPU& t) {
    // Acessos (2T+6): 0..T x (linha r*T+j, canais da faixa) | T peso | T+1 pool (faixa virtual) |
    // T+2..2T+2 y (linha, faixa) | 2T+2 slot_in (B) | 2T+3 slot_out (B) | 2T+4 aceites[r] | 2T+5 cu (B+1).
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t C=parametro(c,t,Parametro::CANAIS),L=parametro(c,t,Parametro::TAMANHO),
        T=parametro(c,t,Parametro::CONTEXTO),ld=parametro(c,t,Parametro::DIM),
        slots=parametro(c,t,Parametro::LOTE_BUFFER),layout=parametro(c,t,Parametro::GRUPOS),
        B=parametro(c,t,Parametro::PARTES);
    if(t.opcode!=uint32_t(Opcode::CONVOLUCAO) || parametro(c,t,Parametro::ENTRADA_ISOLADA)!=1 ||
       C!=dimensoes_modelo::GDN_CANAIS_CONV ||
       parametro(c,t,Parametro::KERNEL)!=4 || parametro(c,t,Parametro::DILATACAO)!=1 ||
       (T!=1 && T!=4) || (L!=3 && L!=6) || T+2>L || ld<C || layout>1 || !slots || slots>65536 ||
       !B || B>8 || B>slots || t.requisicao<0 || uint64_t(t.requisicao)>=B || t.acessos_quantidade!=2*T+6 ||
       !t.quantidade || t.inicio%64 || uint64_t(t.inicio)+t.quantidade>C)return false;
    const uint64_t r=uint64_t(t.requisicao),c0=t.inicio,n=t.quantidade;
    for(uint32_t j=0;j<T;++j)
        if(!gdn_span(c,a[j],1,TipoDado::BF16,n) || a[j].buffer!=a[0].buffer || inicio(a[j])!=(r*T+j)*ld+c0 ||
           !gdn_span(c,a[T+2+j],2,TipoDado::BF16,n) || a[T+2+j].buffer!=a[T+2].buffer ||
           inicio(a[T+2+j])!=(r*T+j)*C+c0)return false;
    if(!gdn_span(c,a[T],1,TipoDado::BF16,C*4) || !c.vinculos[a[T].buffer].imutavel ||
       // Pool: faixa virtual do request r (canais c0..c0+n do "slot r"); o binding é o pool inteiro.
       !gdn_span(c,a[T+1],3,TipoDado::BF16,n*L) || inicio(a[T+1])!=(r*C+c0)*L ||
       c.vinculos[a[T+1].buffer].elementos!=slots*C*L ||
       !gdn_span(c,a[2*T+2],1,TipoDado::I32,B) || inicio(a[2*T+2]) || !gdn_span(c,a[2*T+3],1,TipoDado::I32,B) ||
       inicio(a[2*T+3]) || !gdn_span(c,a[2*T+4],1,TipoDado::I32,1) || inicio(a[2*T+4])!=r ||
       !gdn_span(c,a[2*T+5],1,TipoDado::I32,B+1) || inicio(a[2*T+5]))return false;
    const int32_t* si=r73_i32(c,a[2*T+2]);const int32_t* so=r73_i32(c,a[2*T+3]);const int32_t* cu=r73_i32(c,a[2*T+5]);
    for(uint32_t s=0;s<B;++s)
        if(si[s]<-1 || so[s]<-1 || si[s]>=int64_t(slots) || so[s]>=int64_t(slots))return false;
    if(si[r]<0 || so[r]<0)return true;  // PAD: saída zero, pool intocado
    const int32_t b0=cu[r],b1=cu[r+1];
    if(b0!=int32_t(r*T) || b1<b0 || b1-b0>int32_t(T))return false;
    if(b1==b0)return true;  // n=0: saída zero, pool intocado
    // Guarda: nenhum outro request escritor lê ou grava os slots deste.
    for(uint32_t s=0;s<B;++s)
        if(s!=r && r73_conv_escritor(si,so,cu,s) && (so[s]==so[r] || so[s]==si[r] || si[s]==so[r]))return false;
    return true;
}
__device__ void executar_conv_gdn_r73(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t C=parametro(c,t,Parametro::CANAIS),L=parametro(c,t,Parametro::TAMANHO),
        T=parametro(c,t,Parametro::CONTEXTO),ld=parametro(c,t,Parametro::DIM),
        layout=parametro(c,t,Parametro::GRUPOS);
    const uint32_t r=uint32_t(t.requisicao),c0=t.inicio,c1=t.inicio+t.quantidade;
    const int32_t si=r73_i32(c,a[2*T+2])[r],so=r73_i32(c,a[2*T+3])[r];
    const int32_t* cu=r73_i32(c,a[2*T+5]);
    const int32_t n=si<0 || so<0 ? 0 : cu[r+1]-cu[r];
    int32_t ac=r73_i32(c,a[2*T+4])[0]-1;ac=ac<0?0:ac>3?3:ac;
    const uint32_t off=uint32_t(ac)+3<=L ? uint32_t(ac) : L-3;
    // Mesmos índices do corpo inteiro: x a partir da linha r*T (passo ld), w inteiro, y a partir da linha r*T.
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+uint64_t(r)*T*ld;
    const uint16_t* w=gdn_bf16(c,a[T]);
    uint16_t* pool=reinterpret_cast<uint16_t*>(c.vinculos[a[T+1].buffer].endereco);  // faixa virtual: base real
    uint16_t* y=reinterpret_cast<uint16_t*>(c.vinculos[a[T+2].buffer].endereco)+uint64_t(r)*T*C;
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    auto idx=[&](int32_t s,uint32_t ch,uint32_t col){
        return layout ? uint64_t(s)*C*L+uint64_t(col)*C+ch : (uint64_t(s)*C+ch)*L+col;};
    for(uint32_t ch=c0+threadIdx.x;ch<c1;ch+=blockDim.x) {
        if(n<=0) { for(uint32_t j=0;j<T;++j)y[uint64_t(j)*C+ch]=0;continue; }
        float h[3];uint16_t hist[2];
        for(uint32_t i=0;i<3;++i)h[i]=bf(pool[idx(si,ch,off+i)]);
        for(uint32_t i=0;i<2;++i)hist[i]=pool[idx(si,ch,off+1+i)];
        for(uint32_t j=0;j<T;++j) {
            if(int32_t(j)>=n) { y[uint64_t(j)*C+ch]=0;continue; }
            const float xj=bf(x[uint64_t(j)*ld+ch]);
            float soma=0;
            for(uint32_t tap=0;tap<4;++tap)
                soma+=arredondar_bf16((tap<3?h[tap]:xj)*bf(w[uint64_t(ch)*4+tap]));
            const float expoente=(0.0f-soma)*0x1.715476p+0f;
            y[uint64_t(j)*C+ch]=gdn_rne(soma/(1.0f+exp2f(expoente)));
            h[0]=h[1];h[1]=h[2];h[2]=xj;
        }
        pool[idx(so,ch,0)]=hist[0];pool[idx(so,ch,1)]=hist[1];
        for(int32_t j=0;j<n;++j)pool[idx(so,ch,2+j)]=x[uint64_t(j)*ld+ch];
    }
}
// Publisher por (request, head). Acessos (10+3T):
//  0 prepared F32 (linhas do request) | 1 gb F32 | 2..2+T u F32 (linha, head)
//  2+T inicial F32 do head | 3+T..3+2T y F32 (linha, head) | 3+2T..3+3T saída BF16 (linha, head)
//  3+3T ckpt | 4+3T buf_k | 5+3T buf_u | 6+3T buf_g (faixas virtuais do (r,h)) |
//  7+3T write_pos (pool inteiro) | 8+3T slot_idx (B) | 9+3T cu_seqlens (B+1).
// Escritor = slot válido, cu[s]==s*T, 0<n<=T, 0<=h<=cap e base+n<=cap (as mesmas
// condições do publisher inteiro para chegar aos stores de pool).
__device__ inline bool r73_pub_escritor(const int32_t* slot,const int32_t* cu,const int32_t* wp,uint32_t s,
        uint32_t T,uint32_t tmax,uint32_t cap,uint64_t slots) {
    const int64_t sl=slot[s];const int32_t b0=cu[s],b1=cu[s+1];
    if(sl<0 || sl>=int64_t(slots) || b0!=int32_t(s*T) || b1<=b0 || b1-b0>int32_t(T))return false;
    const int32_t h=wp[sl];
    if(h<0 || uint32_t(h)>cap)return false;
    const uint32_t base=uint32_t(h)+2*tmax>cap ? 0 : uint32_t(h);
    return base+uint32_t(b1-b0)<=cap;
}
__device__ bool contrato_publicar_gdn_r73(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        B=parametro(c,t,Parametro::PARTES);
    if(t.opcode!=uint32_t(Opcode::PUBLICAR_ESTADO) || parametro(c,t,Parametro::ENTRADA_ISOLADA)!=1 ||
       (T!=1 && T!=4) || tmax<T || tmax>4 || cap<2*tmax || cap>256 || !slots || slots>65536 || !B || B>8 ||
       B>slots || t.requisicao<0 || uint64_t(t.requisicao)>=B || t.cabeca<0 ||
       t.cabeca>=dimensoes_modelo::GDN_CABECAS_V || t.acessos_quantidade!=10+3*T)return false;
    const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca),
        HD=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA,
        S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
        RH=r*dimensoes_modelo::GDN_CABECAS_V+h;
    const auto ck=c.vinculos[a[3+3*T].buffer].dtype;
    if(!gdn_span(c,a[0],1,TipoDado::F32,T*dimensoes_modelo::GDN_CANAIS_CONV) ||
       inicio(a[0])!=r*T*dimensoes_modelo::GDN_CANAIS_CONV ||
       !gdn_span(c,a[1],1,TipoDado::F32,T*(2*dimensoes_modelo::GDN_CABECAS_V)) ||
       inicio(a[1])!=r*T*(2*dimensoes_modelo::GDN_CABECAS_V) ||
       !gdn_span(c,a[2+T],1,TipoDado::F32,dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[2+T])!=RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA ||
       !gdn_span(c,a[3+3*T],3,ck==uint32_t(TipoDado::BF16)?TipoDado::BF16:TipoDado::F32,
                 dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[3+3*T])!=RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA ||
       c.vinculos[a[3+3*T].buffer].elementos!=slots*S ||
       !gdn_span(c,a[4+3*T],3,TipoDado::BF16,cap*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[4+3*T])!=RH*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       c.vinculos[a[4+3*T].buffer].elementos!=slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       !gdn_span(c,a[5+3*T],3,TipoDado::BF16,cap*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[5+3*T])!=RH*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       c.vinculos[a[5+3*T].buffer].elementos!=slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       !gdn_span(c,a[6+3*T],3,TipoDado::F32,cap) || inicio(a[6+3*T])!=RH*cap ||
       c.vinculos[a[6+3*T].buffer].elementos!=slots*dimensoes_modelo::GDN_CABECAS_V*cap ||
       !gdn_span(c,a[7+3*T],1,TipoDado::I32,slots) || inicio(a[7+3*T]) ||
       !gdn_span(c,a[8+3*T],1,TipoDado::I32,B) || inicio(a[8+3*T]) ||
       !gdn_span(c,a[9+3*T],1,TipoDado::I32,B+1) || inicio(a[9+3*T]))return false;
    for(uint32_t j=0;j<T;++j) {
        const uint64_t lh=((r*T+j)*dimensoes_modelo::GDN_CABECAS_V+h)*dimensoes_modelo::GDN_DIM_CABECA;
        if(!gdn_span(c,a[2+j],1,TipoDado::F32,dimensoes_modelo::GDN_DIM_CABECA) || a[2+j].buffer!=a[2].buffer ||
           inicio(a[2+j])!=lh ||
           !gdn_span(c,a[3+T+j],1,TipoDado::F32,dimensoes_modelo::GDN_DIM_CABECA) || a[3+T+j].buffer!=a[3+T].buffer ||
           inicio(a[3+T+j])!=lh ||
           !gdn_span(c,a[3+2*T+j],2,TipoDado::BF16,dimensoes_modelo::GDN_DIM_CABECA) ||
           a[3+2*T+j].buffer!=a[3+2*T].buffer || inicio(a[3+2*T+j])!=lh)return false;
    }
    (void)HD;
    const int32_t* slot=r73_i32(c,a[8+3*T]);const int32_t* cu=r73_i32(c,a[9+3*T]);const int32_t* wp=r73_i32(c,a[7+3*T]);
    if(!r73_pub_escritor(slot,cu,wp,uint32_t(r),uint32_t(T),uint32_t(tmax),uint32_t(cap),slots))return true;
    for(uint32_t s=0;s<B;++s)
        if(s!=r && r73_pub_escritor(slot,cu,wp,s,uint32_t(T),uint32_t(tmax),uint32_t(cap),slots) && slot[s]==slot[r])
            return false;
    return true;
}
__device__ void executar_publicar_gdn_r73(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        HD=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA,
        S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
        Q=dimensoes_modelo::GDN_CANAIS_CONV;
    const uint32_t r=uint32_t(t.requisicao),hv=uint32_t(t.cabeca),kh=hv/dimensoes_modelo::GDN_V_POR_QK;
    // Mesmas condições e mesma ordem de decisão do publisher inteiro; a única
    // diferença é que zero/valor de cada elemento da saída é gravado uma vez.
    const int64_t slot=r73_i32(c,a[8+3*T])[r];
    const int32_t* cu=r73_i32(c,a[9+3*T]);
    const int32_t begin=cu[r],fim=cu[r+1];
    bool ok=!(slot<0 || slot>=int64_t(slots) || begin!=int32_t(r*T) || fim<begin || fim-begin>int32_t(T));
    const uint32_t n=ok ? uint32_t(fim-begin) : 0;
    ok=ok && n;
    int32_t h=0;
    if(ok) { h=r73_i32(c,a[7+3*T])[slot];ok=!(h<0 || uint32_t(h)>cap); }
    const bool flush=ok && uint32_t(h)+2*tmax>cap;
    const uint32_t base=flush?0:uint32_t(h);
    ok=ok && base+n<=cap;
    uint16_t* out=reinterpret_cast<uint16_t*>(c.vinculos[a[3+2*T].buffer].endereco);
    const float* ynat=reinterpret_cast<const float*>(c.vinculos[a[3+T].buffer].endereco);
    for(uint32_t i=threadIdx.x;i<T*dimensoes_modelo::GDN_DIM_CABECA;i+=blockDim.x) {
        const uint32_t row=i/dimensoes_modelo::GDN_DIM_CABECA,v=i%dimensoes_modelo::GDN_DIM_CABECA;
        const uint64_t o=(uint64_t(r)*T+row)*HD+hv*dimensoes_modelo::GDN_DIM_CABECA+v;
        out[o]=ok && row<n ? gdn_rne(ynat[o]) : 0;
    }
    if(!ok)return;
    const float* prepared=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+uint64_t(r)*T*Q;
    const float* gb=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+
        uint64_t(r)*T*(2*dimensoes_modelo::GDN_CABECAS_V);
    const float* u=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)+uint64_t(r)*T*HD;
    const float* inicial=reinterpret_cast<const float*>(c.vinculos[a[2+T].buffer].endereco)+uint64_t(r)*S+
        hv*uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA);
    if(flush) {
        if(c.vinculos[a[3+3*T].buffer].dtype==uint32_t(TipoDado::BF16)) {
            uint16_t* ck=reinterpret_cast<uint16_t*>(c.vinculos[a[3+3*T].buffer].endereco)+uint64_t(slot)*S+
                hv*uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA);
            // E-CORPOS (cond): 4 F32 por carga de 16 B, a mesma gdn_rne por elemento, 8 B gravados por lane.
            if(!(reinterpret_cast<uint64_t>(inicial)%16) && !(reinterpret_cast<uint64_t>(ck)%8) &&
               !(uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA/4)%(8*blockDim.x))) {
                const float4* x4=reinterpret_cast<const float4*>(inicial);uint2* y2=reinterpret_cast<uint2*>(ck);
                for(uint32_t i=threadIdx.x;i<uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA/4);
                    i+=8*blockDim.x) {
                    float4 w[8];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)w[k]=x4[i+k*blockDim.x];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)y2[i+k*blockDim.x]=make_uint2(uint32_t(gdn_rne(w[k].x))|(uint32_t(gdn_rne(w[k].y))<<16),
                                                                         uint32_t(gdn_rne(w[k].z))|(uint32_t(gdn_rne(w[k].w))<<16));
                }
            } else
            for(uint32_t i=threadIdx.x;i<(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA);i+=blockDim.x)
                ck[i]=gdn_rne(inicial[i]);
        } else {
            float* ck=reinterpret_cast<float*>(c.vinculos[a[3+3*T].buffer].endereco)+uint64_t(slot)*S+
                hv*uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA);
            // E-CORPOS (cond): cópia do flush em 16 B por lane, 8 cargas antes das gravações, sem condição
            // (16384 F32 = 4096 uint4, múltiplo de 8*blockDim). Mesmos bytes.
            if(!((reinterpret_cast<uint64_t>(inicial)|reinterpret_cast<uint64_t>(ck))%16) &&
               !(uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA/4)%(8*blockDim.x))) {
                const uint4* x4=reinterpret_cast<const uint4*>(inicial);uint4* y4=reinterpret_cast<uint4*>(ck);
                for(uint32_t i=threadIdx.x;i<uint32_t(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA/4);
                    i+=8*blockDim.x) {
                    uint4 w[8];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)w[k]=x4[i+k*blockDim.x];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)y4[i+k*blockDim.x]=w[k];
                }
            } else
            for(uint32_t i=threadIdx.x;i<(dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA);i+=blockDim.x)
                ck[i]=inicial[i];
        }
    }
    uint16_t* bk=reinterpret_cast<uint16_t*>(c.vinculos[a[4+3*T].buffer].endereco);
    uint16_t* bu=reinterpret_cast<uint16_t*>(c.vinculos[a[5+3*T].buffer].endereco);
    float* bg=reinterpret_cast<float*>(c.vinculos[a[6+3*T].buffer].endereco);
    for(uint32_t i=threadIdx.x;i<n*dimensoes_modelo::GDN_DIM_CABECA;i+=blockDim.x) {
        const uint32_t row=i/dimensoes_modelo::GDN_DIM_CABECA,v=i%dimensoes_modelo::GDN_DIM_CABECA;
        const uint64_t pos=base+row,
            dst=((uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+hv)*cap+pos)*dimensoes_modelo::GDN_DIM_CABECA+v;
        bu[dst]=gdn_rne(u[uint64_t(row)*HD+hv*dimensoes_modelo::GDN_DIM_CABECA+v]);
        bk[dst]=gdn_rne(prepared[uint64_t(row)*Q+dimensoes_modelo::GDN_CABECAS_QK*dimensoes_modelo::GDN_DIM_CABECA+
                                 kh*dimensoes_modelo::GDN_DIM_CABECA+v]);
        if(!v)bg[(uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+hv)*cap+pos]=
            gb[uint64_t(row)*(2*dimensoes_modelo::GDN_CABECAS_V)+hv];
    }
}
// CORPO 12: S_h -> estado (128x128 F32) em 16 bytes por lane, todos os loads
// de uma volta antes dos stores (origem e destino são buffers distintos).
__device__ void executar_copiar_estado_r73(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    float* y=reinterpret_cast<float*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
    const uint32_t n=t.quantidade;
    if((reinterpret_cast<uint64_t>(x)|reinterpret_cast<uint64_t>(y))%16 || n%4) {
        for(uint32_t i=threadIdx.x;i<n;i+=blockDim.x)y[i]=x[i];
        return;
    }
    const uint4* x4=reinterpret_cast<const uint4*>(x);uint4* y4=reinterpret_cast<uint4*>(y);
    const uint32_t n4=n/4,passo=blockDim.x;
    // E-CORPOS: com voltas cheias (n4 múltiplo de 8*passo), as 8 cargas de 16 B da volta saem sem condição (sem
    // desvio por carga, que serializava cada carga com a espera seguinte) e todas antes das gravações. Origem e
    // destino são buffers distintos (contrato HOST do CORPO 12). Mesmos bytes copiados.
    if(n4%(8*passo)==0) {
        // Bit 3: cargas/gravações globais (não flat) com sc1, como as flat sc1 que o compilador emite. Flat conta
        // também no lgkmcnt e o compilador drena vmcnt(0) lgkmcnt(0) a cada uso; aqui uma espera vmcnt por volta.
        // Microbench (evidencias/e-corpos/bench): 64 KB em 6,4 us (flat) contra 3,0 us (global sc1), 96 blocos.
        // PORTE-395 F4 (gfx1151): o sc1 era o bit que o compilador do gfx942 punha nas cargas/gravações comuns; no gfx11
        // a carga/gravação comum não leva bit (glc/slc/dlc ficam para os acessos com escopo: a coerência entre CTAs é a
        // da cerca pós-corpo e do acquire da consumidora). global_*_b128 = dwordx4. A espera das cargas é vmcnt; a das
        // gravações, no fim, é vscnt (o vmcnt do gfx11 não conta stores).
        for(uint32_t i=threadIdx.x;i<n4;i+=8*passo) {
            uint32_t __attribute__((ext_vector_type(4))) v[8];
            #pragma unroll
            for(uint32_t k=0;k<8;++k)asm volatile("global_load_b128 %0, %1, off":"=v"(v[k]):"v"(x4+i+k*passo):"memory");
            asm volatile("s_waitcnt vmcnt(0)":::"memory");
            #pragma unroll
            for(uint32_t k=0;k<8;++k)asm volatile("global_store_b128 %0, %1, off"::"v"(y4+i+k*passo),"v"(v[k]):"memory");
        }
        asm volatile(MK_RDNA_ASM_ESPERA_GRAVACOES:::"memory");
        return;
        for(uint32_t i=threadIdx.x;i<n4;i+=8*passo) {
            uint4 v[8];
            #pragma unroll
            for(uint32_t k=0;k<8;++k)v[k]=x4[i+k*passo];
            #pragma unroll
            for(uint32_t k=0;k<8;++k)y4[i+k*passo]=v[k];
        }
        return;
    }
    for(uint32_t i=threadIdx.x;i<n4;i+=8*passo) {
        uint4 v[8];
        #pragma unroll
        for(uint32_t k=0;k<8;++k)v[k]=i+k*passo<n4 ? x4[i+k*passo] : uint4{};
        #pragma unroll
        for(uint32_t k=0;k<8;++k)if(i+k*passo<n4)y4[i+k*passo]=v[k];
    }
}
