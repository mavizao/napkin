// G2 (R84, só desempenho): GDN_ATUALIZAR T4 fundido (R67) + saída BF16
// mascarada do publisher + GDN_GATE (árvore Triton R54) numa tarefa por (request, head V).
// Incluído por operacoes.h DENTRO de namespace megakernel::operadores, depois de corpos_r73.h
// (reutiliza gdn_span/gdn_i32/gdn_bf16/gdn_rne/r73_i32, ArvoreFluxo, mul_f32_isolado e
// rne_bf16_triton).
//
// Sem a fusão, por camada GDN T4:  update(r,h) -> publicar(r,h) [core BF16 + records/ckpt]
// -> norm(row,h) x4 -> out_proj.  Com G2:  update+core+norma(r,h) -> out_proj, e o publisher
// (r,h) vira ramo só de estado (records/checkpoint), predecessor de FIM, sem escrever core.
//
// Bits por construção:
//  - fase 1 = texto do executar_gdn_atualizar_t4_fundido (corpos_r67.h), com um store LDS a
//    mais do mesmo y F32 que vai para recorrencia.y (y/u/estado continuam materializados);
//  - máscara = as mesmas condições e a mesma ordem de decisão do executar_publicar_gdn_r73
//    (slot, cu_seqlens, write_pos, flush, base+n<=cap); core = gdn_rne(y) ou 0 por linha,
//    gravado em core_attn_out como antes (writer único: o publisher G2 não o escreve);
//  - norma = texto do GDN_GATE BF16 CORPO 11 na árvore Triton R54 (operacoes.h): lane l de
//    uma wave64 com os elementos 2l/2l+1, DPP row_shr 8/4/2/1 + row_bcast, (R0+R1)+(R2+R3),
//    *1/128 + eps, v_rsq, casts RNE e sigmoid exp2; x = BF16 de core (o mesmo valor que o
//    corpo 11 lia da memória), z e peso BF16 lidos da mesma faixa. A wave w faz os tokens
//    w e w+2 (a árvore é por wave, então a wave 1 reproduz a da wave 0).
//  A comunicação entre as fatias V (4 grupos de 32 colunas da fase 1) é explícita: y de todas
//  as 128 colunas de cada token em LDS (região FOLHA 1024..3071, depois de k/q) e uma
//  barreira de CTA antes da norma, que só começa depois do último store do estado.
// @package megakernel.native.gfx1151
// @llmdoc G2 da GDN (R84): contrato e corpo do GDN_ATUALIZAR T4 fundido com a máscara do publisher e o GDN_GATE, e
//     o publisher G2 só de estado; larguras, cabeças e o estado por cabeça do publisher vêm de dimensoes_modelo.h. O
//     contrato e o corpo fundido ficam com a dimensão de cabeça 128 literal (guarda DIM_K/DIM_V, spans e
//     deslocamentos), presos a 128 threads por cabeça (4 grupos de 32 colunas, norma em 64 lanes × 2, 1/128 literal).
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"
// Acessos do corpo fundido (27): 0 prep F32 (4 linhas) | 1 gb F32 | 2 estado F32 (LER_GRAVAR) |
//  3..6 y F32 (linha, head) | 7..10 u F32 | 11..14 core BF16 | 15..18 z BF16 (qkvzba, coluna
//  10240+h*128) | 19 peso da norma BF16 (128, readonly) | 20..23 norm.saida BF16 |
//  24 write_pos I32 (pool inteiro) | 25 slot_idx[r] | 26 cu_seqlens[r..r+1].
constexpr uint32_t G2_ACESSOS=27,G2_QZBA=dimensoes_modelo::GDN_LINHAS_ENTRADA,G2_C=dimensoes_modelo::GDN_CANAIS_CONV,
    G2_HD=dimensoes_modelo::GDN_DIM_V;
// Elementos do estado de uma cabeça V (DIM_K × DIM_V), passo do estado inicial e do checkpoint por cabeça.
constexpr uint32_t G2_ESTADO_CABECA=dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA;
__device__ bool contrato_gdn_g2(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER);
    if(t.opcode!=uint32_t(Opcode::GDN_ATUALIZAR) || t.acessos_quantidade!=G2_ACESSOS ||
       parametro(c,t,Parametro::ENTRADA_ISOLADA)!=2 || parametro(c,t,Parametro::TAMANHO)!=4 ||
       parametro(c,t,Parametro::PARTES)!=4 || parametro(c,t,Parametro::DIM_K)!=128 ||
       parametro(c,t,Parametro::DIM_V)!=128 || parametro(c,t,Parametro::EPS_BITS,0x358637bdu)!=0x358637bdu ||
       cap<8 || cap>256 || !slots || slots>65536 || t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V ||
       t.requisicao<0 ||
       t.requisicao>=8 || blockDim.x!=128)return false;
    const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca);
    if(!gdn_span(c,a[0],1,TipoDado::F32,4*dimensoes_modelo::GDN_CANAIS_CONV) ||
       inicio(a[0])!=r*4*dimensoes_modelo::GDN_CANAIS_CONV ||
       !gdn_span(c,a[1],1,TipoDado::F32,4*(2*dimensoes_modelo::GDN_CABECAS_V)) ||
       inicio(a[1])!=r*4*(2*dimensoes_modelo::GDN_CABECAS_V) ||
       !gdn_span(c,a[2],3,TipoDado::F32,128*128) || inicio(a[2])!=(r*dimensoes_modelo::GDN_CABECAS_V+h)*128*128 ||
       !gdn_span(c,a[19],1,TipoDado::BF16,128) || inicio(a[19]) || !c.vinculos[a[19].buffer].imutavel ||
       !gdn_span(c,a[24],1,TipoDado::I32,slots) || inicio(a[24]) ||
       !gdn_span(c,a[25],1,TipoDado::I32,1) || inicio(a[25])!=r ||
       !gdn_span(c,a[26],1,TipoDado::I32,2) || inicio(a[26])!=r)return false;
    for(uint32_t i=24;i<27;++i)if(!c.vinculos[a[i].buffer].imutavel)return false;
    for(uint32_t j=0;j<4;++j) {
        const uint64_t row=r*4+j,lh=(row*dimensoes_modelo::GDN_CABECAS_V+h)*128;
        if(!gdn_span(c,a[3+j],2,TipoDado::F32,128) || a[3+j].buffer!=a[3].buffer || inicio(a[3+j])!=lh ||
           !gdn_span(c,a[7+j],2,TipoDado::F32,128) || a[7+j].buffer!=a[7].buffer || inicio(a[7+j])!=lh ||
           !gdn_span(c,a[11+j],2,TipoDado::BF16,128) || a[11+j].buffer!=a[11].buffer || inicio(a[11+j])!=lh ||
           !gdn_span(c,a[15+j],1,TipoDado::BF16,128) || a[15+j].buffer!=a[15].buffer ||
           inicio(a[15+j])!=row*G2_QZBA+G2_C+h*128 ||
           !gdn_span(c,a[20+j],2,TipoDado::BF16,128) || a[20+j].buffer!=a[20].buffer ||
           inicio(a[20+j])!=row*G2_HD+h*128)return false;
    }
    return true;
}
__device__ __forceinline__ float g2_somar_quarteto(float s) {
    // Mesmo texto de r67_somar_quarteto (corpos_r67.h): (S0+S1)+(S2+S3) por shuffle.
    const float par=somar_f32_isolado(s,__shfl_xor(s,1,64));     // (S0+S1) | (S2+S3)
    return somar_f32_isolado(par,__shfl_xor(par,2,64));           // (S0+S1)+(S2+S3)
}
__device__ void executar_gdn_g2(const ConfigRuntime& c,const TarefaGPU& t) {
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
    MK_LDS_FOLHA(float,ys,1024,T*128);  // G2: y F32 das 128 colunas de cada token (fatias V -> norma)
    // ---- Fase 1: texto do executar_gdn_atualizar_t4_fundido (R67) + store LDS de y.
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
            const float pred=g2_somar_quarteto(arvore_pred.total);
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
            const float y=g2_somar_quarteto(arvore_saida.total);
            if(q4==0) {f32(3+tok)[j]=y;f32(7+tok)[j]=erro;ys[tok*128+j]=y;}
        }
        #pragma unroll
        for(uint32_t l=0;l<8;++l) {
            const uint32_t r=linha_base(l);
            #pragma unroll
            for(uint32_t m=0;m<4;++m)sj[(r+32*m)*dv]=st[l][m];
        }
    }
    // ---- Fase 2: máscara do publisher R73 (mesmas condições, mesma ordem de decisão).
    const uint32_t req=uint32_t(t.requisicao);
    const uint32_t cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),tmax=T;
    const int64_t slot=gdn_i32(c,a[25],0);
    const int32_t begin=gdn_i32(c,a[26],0),fim=gdn_i32(c,a[26],1);
    bool ok=!(slot<0 || slot>=int64_t(slots) || begin!=int32_t(req*T) || fim<begin || fim-begin>int32_t(T));
    const uint32_t n=ok ? uint32_t(fim-begin) : 0;
    ok=ok && n;
    int32_t hw=0;
    if(ok) { hw=r73_i32(c,a[24])[slot];ok=!(hw<0 || uint32_t(hw)>cap); }
    const bool flush=ok && uint32_t(hw)+2*tmax>cap;
    const uint32_t base=flush?0:uint32_t(hw);
    ok=ok && base+n<=cap;
    __syncthreads();  // ys completo (as 4 fatias V de 32 colunas de cada token)
    // ---- Fase 3: core BF16 + GDN_GATE BF16 (texto do corpo 11 Triton, operacoes.h), wave w: tokens w, w+2.
    const uint32_t l=threadIdx.x%64,w=threadIdx.x/64;
    const uint16_t* wn=gdn_bf16(c,a[19]);
    const auto bf=[](uint16_t v){return __uint_as_float(uint32_t(v)<<16);};
    #pragma unroll 1
    for(uint32_t passo=0;passo<2;++passo) {
        const uint32_t tok=2*passo+w;
        const bool valida=ok && tok<n;
        uint16_t* core=gdn_bf16(c,a[11+tok]);
        const uint16_t c0=valida ? gdn_rne(ys[tok*128+2*l]) : uint16_t(0),
            c1=valida ? gdn_rne(ys[tok*128+2*l+1]) : uint16_t(0);
        core[2*l]=c0;core[2*l+1]=c1;
        const uint16_t* z=gdn_bf16(c,a[15+tok]);
        const float x0=bf(c0),x1=bf(c1);
        float parcial=__fadd_rn(__fmul_rn(x0,x0),__fmul_rn(x1,x1));
        for (uint32_t d=8;d;d/=2) {
            const float anterior=__shfl_up(parcial,d,16);
            if ((l%16)>=d) parcial=__fadd_rn(anterior,parcial);
        }
        const float r0=__shfl(parcial,15,64),r1=__shfl(parcial,31,64);
        const float r2=__shfl(parcial,47,64),r3=__shfl(parcial,63,64);
        const float total=__fadd_rn(__fadd_rn(r0,r1),__fadd_rn(r2,r3));
        const float inversa=__builtin_amdgcn_rsqf(
            __fadd_rn(__fmul_rn(total,0.0078125f),__uint_as_float(0x358637bdu)));
        uint16_t* yn=gdn_bf16(c,a[20+tok]);
        for (uint32_t jj=0;jj<2;++jj) {
            const uint32_t i=2*l+jj;
            const float normalizado=rne_bf16_triton(__fmul_rn(inversa,jj ? x1 : x0));
            const float affine=rne_bf16_triton(__fmul_rn(normalizado,bf(wn[i])));
            const float e=exp2f(__fmul_rn(__fsub_rn(0.0f,bf(z[i])),0x1.715476p+0f));
            const float valor=__fmul_rn(__fdiv_rn(1.0f,__fadd_rn(e,1.0f)),affine);
            yn[i]=valor!=valor ? uint16_t(0x7fffu) : uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
        }
    }
}
// Publisher G2 só de estado, por (request, head) (CORPO 10, ENTRADA_ISOLADA=2). Acessos (10+T):
//  0 prepared F32 (linhas do request) | 1 gb F32 | 2..2+T u F32 (linha, head) | 2+T inicial F32 do head |
//  3+T ckpt | 4+T buf_k | 5+T buf_u | 6+T buf_g (faixas virtuais do (r,h)) | 7+T write_pos (pool inteiro) |
//  8+T slot_idx (B) | 9+T cu_seqlens (B+1). É o publisher R73 sem y/core (a saída vem do corpo G2).
__device__ bool contrato_publicar_gdn_g2(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        B=parametro(c,t,Parametro::PARTES);
    if(t.opcode!=uint32_t(Opcode::PUBLICAR_ESTADO) || parametro(c,t,Parametro::ENTRADA_ISOLADA)!=2 ||
       T!=4 || tmax!=4 || cap<2*tmax || cap>256 || !slots || slots>65536 || !B || B>8 ||
       B>slots || t.requisicao<0 || uint64_t(t.requisicao)>=B || t.cabeca<0 ||
       t.cabeca>=dimensoes_modelo::GDN_CABECAS_V ||
       t.acessos_quantidade!=10+T)return false;
    const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca),
        S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
        RH=r*dimensoes_modelo::GDN_CABECAS_V+h;
    const auto ck=c.vinculos[a[3+T].buffer].dtype;
    if(!gdn_span(c,a[0],1,TipoDado::F32,T*dimensoes_modelo::GDN_CANAIS_CONV) ||
       inicio(a[0])!=r*T*dimensoes_modelo::GDN_CANAIS_CONV ||
       !gdn_span(c,a[1],1,TipoDado::F32,T*(2*dimensoes_modelo::GDN_CABECAS_V)) ||
       inicio(a[1])!=r*T*(2*dimensoes_modelo::GDN_CABECAS_V) ||
       !gdn_span(c,a[2+T],1,TipoDado::F32,dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[2+T])!=RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA ||
       !gdn_span(c,a[3+T],3,ck==uint32_t(TipoDado::BF16)?TipoDado::BF16:TipoDado::F32,
                 dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[3+T])!=RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA ||
       c.vinculos[a[3+T].buffer].elementos!=slots*S ||
       !gdn_span(c,a[4+T],3,TipoDado::BF16,cap*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[4+T])!=RH*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       c.vinculos[a[4+T].buffer].elementos!=slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       !gdn_span(c,a[5+T],3,TipoDado::BF16,cap*dimensoes_modelo::GDN_DIM_CABECA) ||
       inicio(a[5+T])!=RH*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       c.vinculos[a[5+T].buffer].elementos!=slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA ||
       !gdn_span(c,a[6+T],3,TipoDado::F32,cap) || inicio(a[6+T])!=RH*cap ||
       c.vinculos[a[6+T].buffer].elementos!=slots*dimensoes_modelo::GDN_CABECAS_V*cap ||
       !gdn_span(c,a[7+T],1,TipoDado::I32,slots) || inicio(a[7+T]) ||
       !gdn_span(c,a[8+T],1,TipoDado::I32,B) || inicio(a[8+T]) ||
       !gdn_span(c,a[9+T],1,TipoDado::I32,B+1) || inicio(a[9+T]))return false;
    for(uint32_t j=0;j<T;++j)
        if(!gdn_span(c,a[2+j],1,TipoDado::F32,dimensoes_modelo::GDN_DIM_CABECA) || a[2+j].buffer!=a[2].buffer ||
           inicio(a[2+j])!=((r*T+j)*dimensoes_modelo::GDN_CABECAS_V+h)*dimensoes_modelo::GDN_DIM_CABECA)return false;
    const int32_t* slot=r73_i32(c,a[8+T]);const int32_t* cu=r73_i32(c,a[9+T]);const int32_t* wp=r73_i32(c,a[7+T]);
    if(!r73_pub_escritor(slot,cu,wp,uint32_t(r),uint32_t(T),uint32_t(tmax),uint32_t(cap),slots))return true;
    for(uint32_t s=0;s<B;++s)
        if(s!=r && r73_pub_escritor(slot,cu,wp,s,uint32_t(T),uint32_t(tmax),uint32_t(cap),slots) && slot[s]==slot[r])
            return false;
    return true;
}
__device__ void executar_publicar_gdn_g2(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        HD=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA,
        S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
        Q=dimensoes_modelo::GDN_CANAIS_CONV;
    const uint32_t r=uint32_t(t.requisicao),hv=uint32_t(t.cabeca),kh=hv/dimensoes_modelo::GDN_V_POR_QK;
    // Mesmas condições e mesma ordem de decisão do executar_publicar_gdn_r73, sem a saída.
    const int64_t slot=r73_i32(c,a[8+T])[r];
    const int32_t* cu=r73_i32(c,a[9+T]);
    const int32_t begin=cu[r],fim=cu[r+1];
    bool ok=!(slot<0 || slot>=int64_t(slots) || begin!=int32_t(r*T) || fim<begin || fim-begin>int32_t(T));
    const uint32_t n=ok ? uint32_t(fim-begin) : 0;
    ok=ok && n;
    int32_t h=0;
    if(ok) { h=r73_i32(c,a[7+T])[slot];ok=!(h<0 || uint32_t(h)>cap); }
    const bool flush=ok && uint32_t(h)+2*tmax>cap;
    const uint32_t base=flush?0:uint32_t(h);
    ok=ok && base+n<=cap;
    if(!ok)return;
    const float* prepared=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+uint64_t(r)*T*Q;
    const float* gb=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+
        uint64_t(r)*T*(2*dimensoes_modelo::GDN_CABECAS_V);
    const float* u=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)+uint64_t(r)*T*HD;
    const float* inicial=reinterpret_cast<const float*>(c.vinculos[a[2+T].buffer].endereco)+uint64_t(r)*S+
        hv*G2_ESTADO_CABECA;
    if(flush) {
        if(c.vinculos[a[3+T].buffer].dtype==uint32_t(TipoDado::BF16)) {
            uint16_t* ck=reinterpret_cast<uint16_t*>(c.vinculos[a[3+T].buffer].endereco)+uint64_t(slot)*S+
                hv*G2_ESTADO_CABECA;
            // E-CORPOS (cond): 4 F32 por carga de 16 B, a mesma gdn_rne por elemento, 8 B gravados por lane.
            if(!(reinterpret_cast<uint64_t>(inicial)%16) && !(reinterpret_cast<uint64_t>(ck)%8) &&
               !((G2_ESTADO_CABECA/4u)%(8*blockDim.x))) {
                const float4* x4=reinterpret_cast<const float4*>(inicial);uint2* y2=reinterpret_cast<uint2*>(ck);
                for(uint32_t i=threadIdx.x;i<(G2_ESTADO_CABECA/4u);i+=8*blockDim.x) {
                    float4 w[8];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)w[k]=x4[i+k*blockDim.x];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)y2[i+k*blockDim.x]=make_uint2(uint32_t(gdn_rne(w[k].x))|(uint32_t(gdn_rne(w[k].y))<<16),
                                                                         uint32_t(gdn_rne(w[k].z))|(uint32_t(gdn_rne(w[k].w))<<16));
                }
            } else
            for(uint32_t i=threadIdx.x;i<dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA;
                i+=blockDim.x)ck[i]=gdn_rne(inicial[i]);
        } else {
            float* ck=reinterpret_cast<float*>(c.vinculos[a[3+T].buffer].endereco)+uint64_t(slot)*S+hv*G2_ESTADO_CABECA;
            // E-CORPOS (cond): cópia do flush em 16 B por lane, 8 cargas antes das gravações, sem condição
            // (16384 F32 = 4096 uint4, múltiplo de 8*blockDim). Mesmos bytes.
            if(!((reinterpret_cast<uint64_t>(inicial)|reinterpret_cast<uint64_t>(ck))%16) &&
               !((G2_ESTADO_CABECA/4u)%(8*blockDim.x))) {
                const uint4* x4=reinterpret_cast<const uint4*>(inicial);uint4* y4=reinterpret_cast<uint4*>(ck);
                for(uint32_t i=threadIdx.x;i<(G2_ESTADO_CABECA/4u);i+=8*blockDim.x) {
                    uint4 w[8];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)w[k]=x4[i+k*blockDim.x];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k)y4[i+k*blockDim.x]=w[k];
                }
            } else
            for(uint32_t i=threadIdx.x;i<dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA;
                i+=blockDim.x)ck[i]=inicial[i];
        }
    }
    uint16_t* bk=reinterpret_cast<uint16_t*>(c.vinculos[a[4+T].buffer].endereco);
    uint16_t* bu=reinterpret_cast<uint16_t*>(c.vinculos[a[5+T].buffer].endereco);
    float* bg=reinterpret_cast<float*>(c.vinculos[a[6+T].buffer].endereco);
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
