// P2-DEQUEUE: partes de descritor e de valor vivo dos validadores que antes rodavam inteiros na validação antes do corpo (classe
// VIVA), para a prevalidação gravar a marca PARCIAL e a validação antes do corpo rodar só a leitura de valor vivo. Incluído por
// native/validacao_r77b.h.
//
// Medição que motiva (perfil-salto 2 do P1-VALIDACAO, branch p1-validacao 3b6d4d1a): validador VIVA na validação antes do corpo
// 10–15 µs por tarefa mesmo com o descritor na LDS (QSA 9,8 µs; conv/publisher GDN R73/G1/G2 14,5 µs) contra
// ~0,3 µs nas classes prevalidadas (MoE/HC).
//
// Regra de equivalência (D-R32-1, nenhum bound relaxado): para cada contrato X dividido aqui,
//   X(c,t) == p2_X_descritor(c,t) && p2_X_vivo(c,t)
// com p2_X_descritor = o texto de X até a primeira leitura de valor vivo, seguido de `return true;`, e p2_X_vivo =
// a releitura dos parâmetros que a parte viva usa seguida do texto restante de X, literal. A igualdade textual com
// os contratos originais é conferida em tests/test_p2_dequeue.py;
// mudar um contrato original obriga a regenerar esta cópia (o teste falha até lá). A parte de descritor só lê
// descritores/metadados imutáveis no child (gravados pelo host antes do lançamento) e blockDim; a viva só roda depois dela
// (marca PARCIAL), então os spans já conferidos garantem os loads, como no contrato inteiro.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"
namespace megakernel::operadores {
// contrato_conv_gdn_r73 (corpos_r73.h)
__device__ bool p2_conv_gdn_r73_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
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
    return true;
}
__device__ bool p2_conv_gdn_r73_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        B=parametro(c,t,Parametro::PARTES),r=uint64_t(t.requisicao);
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
// contrato_publicar_gdn_r73 (corpos_r73.h)
__device__ bool p2_publicar_gdn_r73_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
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
    return true;
}
__device__ bool p2_publicar_gdn_r73_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        B=parametro(c,t,Parametro::PARTES),r=uint64_t(t.requisicao);
    const int32_t* slot=r73_i32(c,a[8+3*T]);const int32_t* cu=r73_i32(c,a[9+3*T]);const int32_t* wp=r73_i32(c,a[7+3*T]);
    if(!r73_pub_escritor(slot,cu,wp,uint32_t(r),uint32_t(T),uint32_t(tmax),uint32_t(cap),slots))return true;
    for(uint32_t s=0;s<B;++s)
        if(s!=r && r73_pub_escritor(slot,cu,wp,s,uint32_t(T),uint32_t(tmax),uint32_t(cap),slots) && slot[s]==slot[r])
            return false;
    return true;
}
// g1_controles e contrato_conv_prep_g1 (corpos_g1_r73.h): a guarda de controles é a última checagem dos
// dois ramos; os spans dos controles ficam no descritor e os valores no vivo.
__device__ bool p2_g1_controles_descritor(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* ctl,uint64_t B,uint64_t T,
        uint64_t slots) {
    const uint64_t r=uint64_t(t.requisicao);
    if(!gdn_span(c,ctl[0],1,TipoDado::I32,B) || inicio(ctl[0]) || !gdn_span(c,ctl[1],1,TipoDado::I32,B) ||
       inicio(ctl[1]) || !gdn_span(c,ctl[2],1,TipoDado::I32,1) || inicio(ctl[2])!=r ||
       !gdn_span(c,ctl[3],1,TipoDado::I32,B+1) || inicio(ctl[3]))return false;
    return true;
}
__device__ bool p2_g1_controles_vivo(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* ctl,uint64_t B,uint64_t T,
        uint64_t slots) {
    const uint64_t r=uint64_t(t.requisicao);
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
__device__ bool p2_conv_prep_g1_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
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
        return p2_g1_controles_descritor(c,t,a+6*T+3,B,T,slots);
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
    return p2_g1_controles_descritor(c,t,a+7*T+4,B,T,slots);
}
__device__ bool p2_conv_prep_g1_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t fase=parametro(c,t,Parametro::ENTRADA_ISOLADA),T=parametro(c,t,Parametro::CONTEXTO),
        slots=parametro(c,t,Parametro::LOTE_BUFFER),B=parametro(c,t,Parametro::PARTES);
    return p2_g1_controles_vivo(c,t,c.acessos+t.acessos_inicio+(fase==2 ? 6*T+3 : 7*T+4),B,T,slots);
}
// contrato_publicar_gdn_g2 (corpos_g2_r84.h)
__device__ bool p2_publicar_gdn_g2_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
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
    return true;
}
__device__ bool p2_publicar_gdn_g2_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        B=parametro(c,t,Parametro::PARTES),r=uint64_t(t.requisicao);
    const int32_t* slot=r73_i32(c,a[8+T]);const int32_t* cu=r73_i32(c,a[9+T]);const int32_t* wp=r73_i32(c,a[7+T]);
    if(!r73_pub_escritor(slot,cu,wp,uint32_t(r),uint32_t(T),uint32_t(tmax),uint32_t(cap),slots))return true;
    for(uint32_t s=0;s<B;++s)
        if(s!=r && r73_pub_escritor(slot,cu,wp,s,uint32_t(T),uint32_t(tmax),uint32_t(cap),slots) && slot[s]==slot[r])
            return false;
    return true;
}
// contrato_embedding_u6 / contrato_selecionar_u6 / contrato_ids_draft_u6 (saida_composta.h)
__device__ bool p2_embedding_u6_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.acessos_quantidade==4)return embedding_int8_descritor(c,t);  // PORTE-395 DEVICE-SERVE: INT8 por linha
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),h=parametro(c,t,Parametro::HIDDEN),
        hc=parametro(c,t,Parametro::HC),vocab=parametro(c,t,Parametro::VOCAB);
    if(t.opcode!=uint32_t(Opcode::EMBEDDING) || t.acessos_quantidade!=3 || h!=U6_HIDDEN ||
       (hc!=1 && hc!=dimensoes_modelo::HC_RAMOS) || vocab!=U6_VOCAB || !m || m>32 || t.requisicao<0 || uint64_t(t.requisicao)>=m)return false;
    const uint64_t r=uint64_t(t.requisicao);
    if(!u6_inteiro(c,a[0],1,1) || !gdn_span(c,a[1],1,TipoDado::BF16,vocab*h) || inicio(a[1]) ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=vocab*h ||
       !gdn_span(c,a[2],2,TipoDado::BF16,hc*h) || inicio(a[2])!=r*hc*h ||
       c.vinculos[a[2].buffer].elementos!=m*hc*h || a[2].buffer==a[1].buffer)return false;
    return true;
}
__device__ bool p2_embedding_u6_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t vocab=parametro(c,t,Parametro::VOCAB);
    const int64_t id=u6_ler_inteiro(c,a[0],0);
    return id>=0 && uint64_t(id)<vocab;
}
__device__ bool p2_selecionar_u6_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    if(selecionar_draft_a16_forma(c,t))return contrato_selecionar_draft_a16_descritor(c,t);  // PORTE-395 DRAFT-M4: F32
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::TAMANHO),w=parametro(c,t,Parametro::DIM);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || t.acessos_quantidade!=3 || T<2 || T>4 || w!=U6_HIDDEN*dimensoes_modelo::HC_RAMOS ||
       t.requisicao<0 || t.requisicao>=8)return false;
    const uint64_t b=uint64_t(t.requisicao);
    if(!gdn_span(c,a[0],1,TipoDado::BF16,T*w) || inicio(a[0])!=b*T*w || !gdn_span(c,a[1],1,TipoDado::I32,1) ||
       inicio(a[1])!=b || !gdn_span(c,a[2],2,TipoDado::BF16,w) || inicio(a[2])!=b*w || a[0].buffer==a[2].buffer)
        return false;
    return true;
}
__device__ bool p2_selecionar_u6_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::TAMANHO);
    const int32_t nb=u6_aceite(c,a[1]);
    return nb>=0 && uint64_t(nb)<T;
}
__device__ bool p2_ids_draft_u6_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),T=parametro(c,t,Parametro::TAMANHO);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || t.acessos_quantidade!=4 || T<2 || T>4 || !m || m>32 || m%T ||
       t.requisicao<0 || uint64_t(t.requisicao)>=m/T)return false;
    const uint64_t b=uint64_t(t.requisicao);
    if(!u6_inteiro(c,a[0],1,T) || inicio(a[0])!=b*T+1 || c.vinculos[a[0].buffer].elementos<m+1 ||
       !gdn_span(c,a[1],1,TipoDado::I32,1) || inicio(a[1])!=b || !gdn_span(c,a[2],1,TipoDado::I32,1) ||
       inicio(a[2])!=b || !gdn_span(c,a[3],2,TipoDado::I32,T) || inicio(a[3])!=b*T ||
       c.vinculos[a[3].buffer].elementos!=m)return false;
    return true;
}
__device__ bool p2_ids_draft_u6_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::TAMANHO);
    const int32_t nb=u6_aceite(c,a[1]);
    return nb>=0 && uint64_t(nb)<T;
}

}  // namespace megakernel::operadores
namespace megakernel::qsa_composto {
// QSA: validar(c,t) == validar_descritor(c,t) && validar_vivo(c,t), sem texto de contrato novo. Só têm parte viva
//   CORPO 28 com split64 (qsa_parciais_cta_admitida lê blockIdx: depende do CTA que admite a tarefa) e
//   CORPO 31 U4b (calcular_draft_metadados lê num_bonus/requests reais/coluna da tabela produzidos na lista).
// Os demais CORPOS só leem descritores/metadados dos vínculos e blockDim: classe DESCRITOR. Todos os contratos são
// puros (sem escrita nem sinalização), então a ordem entre as duas partes não muda a decisão.
__device__ inline bool validar_tem_parte_viva(const ConfigRuntime& c,const TarefaGPU& t) {
    switch(parametro(c,t,Parametro::CORPO)) {
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
    case ATENCAO: return true;
#endif
    case DRAFT_METADADOS: return true;
    default: return false;
    }
}
__device__ __attribute__((noinline)) bool validar_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    if(blockDim.x!=128)return false;
    switch(parametro(c,t,Parametro::CORPO)) {
    case ATENCAO: { atom::EntradaQSAOperacao e;uint64_t bloco=0;return montar_atencao(c,t,e,bloco); }
    case DRAFT_METADADOS: return contrato_draft_metadados(c,t);
    default: return validar(c,t);
    }
}
__device__ bool validar_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    switch(parametro(c,t,Parametro::CORPO)) {
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
    case ATENCAO: return operadores::qsa_parciais_cta_admitida();
#endif
    case DRAFT_METADADOS: { DraftMetadadosU4b r;return calcular_draft_metadados(c,t,r); }
    default: return true;
    }
}
}  // namespace megakernel::qsa_composto
