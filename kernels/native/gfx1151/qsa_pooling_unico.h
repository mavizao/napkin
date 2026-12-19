// ALARGA-POOL / POOLING-UNICO (lista --cadeia-qsa-pooling-unico):
// a cadeia do índice comprimido de uma camada QSA numa tarefa só (CORPO 35 com 19+M acessos), em vez de
//   store.raw (CORPO 25, 1 CTA) -> M x pooling_preparado (CORPO 35, 1 CTA por linha) -> store.comprimido (CORPO 25).
//
// Medição (§127/§128, t1c0 M=4): CACHE_INDICE 7-9 µs x 24 e POOLING 26-28 µs x 12 no caminho crítico, mais duas
// fronteiras de estágio por camada. Os corpos são de latência (descritores na thread 0, ~12 idas em série, 6 barreiras);
// o trabalho é ínfimo (M x 128 canais). Aqui as M linhas correm juntas, um grupo de 32 lanes por linha (4 canais por
// lane, os mesmos 4 canais que a lane l < 32 soma na norma op7 de referência), com os descritores resolvidos em paralelo
// (uma lane por acesso) e uma barreira só. As linhas M > 4 repetem o grupo (r = grupo, grupo+4, ...).
//
// Mesmo resultado observável (D-R32-1), expressão por expressão das referências:
//  - store.raw (store_linhas_r82, 1 tensor de 128): status_raw[r] = slot válido ? 0:1 (0 <= slot < páginas*16); a linha
//    grava os bits de index_qk[r, 512:640] em raw[slot] só se nenhuma linha posterior tem o mesmo slot (última vence);
//  - pooling (pooling_direto_p5): o valor do token de física f é o de raw[f*16 + tok%16] DEPOIS do store.raw. Esse
//    endereço só foi gravado nesta tarefa se é o slot de alguma linha q (então o valor é index_qk[q', 512:640] da última
//    linha q' com esse slot, exatamente os bits que o store gravou); senão é o conteúdo anterior do pool. Lê-se direto da
//    origem: sem reler o que a própria tarefa gravou, e os endereços lidos do pool nunca são os gravados aqui;
//    soma F32 em ordem de k só dos válidos, BF16 RNE(soma/4); first[r*3+j] = ativo ? pos-3+deslocamento : 0;
//    status_pooling[r] = ativo ? 0:1; linha inativa: pooled = 0;
//  - norma op7 (norma_op7_p3): s = MUL do 1º quadrado + três FMAC no gfx950 (gfx942 mantém sua expressão),
//    borboleta xor 1..16; no gfx950 FTZ F32 só durante a norma, v_rcp+FMA(+eps)+v_rsq e BF16 RNE do hardware.
//    gfx942 mantém rsqrtf e publicação truncada (bits>>16); status_norma[r]=0;
//  - RoPE pooled (qsa_rope_corpo, uma cabeça, rotary 64): as 3 posições da linha são first[r*3+...] = o mesmo valor F
//    (o pooling grava o mesmo em j=0..2), válido se 0 <= F < CONTEXTO; canal j<64: freq=j%32, primeiro/segundo =
//    pooled_norm[freq]/[freq+32] (o par vem da lane l^8 do grupo), cos/sin BF16 RNE, produtos isolados (R38; mesmo
//    valor do `volatile`), soma BF16 RNE; canais j>=64 ou linha inválida: cópia de bits; status_rope[r]=válido?0:1;
//  - store.comprimido (store_linhas_r82, PAGINA 4): status_comp[r] = slot comprimido válido ? 0:1; a última linha válida
//    de cada slot grava os bits de pooled_rope[r] em comp[slot].
// Todos os intermediários (pooled, primeiras posições, pooled_norm, pooled_rope e os 6 status) continuam publicados.
//
// Seleção pela forma: o CORPO 35 da linha (pooling_preparado) tem 15 acessos; este, 19+M >= 20. validar/executar não
// ganham caso novo (o despacho inlinado no laço persistente não muda); contrato_pooling_preparado e pooling_preparado_tarefa
// desviam para cá.
// Acessos (19+M; contrato em contrato_pooling_unico e no HOST qsa_composto_host::pooling_unico):
//  [0] raw_key_cache LER_GRAVAR (estado)  [1] slot_mapping  [2] status raw  [3] block_tables  [4] token_to_req
//  [5] logical_positions  [6] compressed_slot_mapping  [7] pooled  [8] primeiras posições  [9] status pooling
//  [10] peso k_layernorm  [11] pooled_norm  [12] status norma  [13] cos  [14] sin  [15] pooled_rope  [16] status RoPE
//  [17] compressed_key_cache LER_GRAVAR (estado)  [18] status comprimido  [19..19+M-1] index_qk[r, 512:640].
// Os dois pools continuam estados inteiros com um writer só (esta tarefa): sem os 4 escritores que recusaram o CI-B.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
namespace megakernel::qsa_composto {
enum AcessoPU : uint32_t { PU_RAW=0,PU_SLOTS=1,PU_ST_RAW=2,PU_TABELA=3,PU_REQ=4,PU_POS=5,PU_CSLOTS=6,PU_POOLED=7,
    PU_FIRST=8,PU_ST_POOL=9,PU_W=10,PU_PKN=11,PU_ST_NORMA=12,PU_COS=13,PU_SIN=14,PU_PKR=15,PU_ST_ROPE=16,PU_COMP=17,
    PU_ST_COMP=18,PU_IDX=19 };
__device__ __attribute__((noinline)) bool contrato_pooling_unico(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t m=p(c,t,Parametro::M);
    const uint64_t cap=p(c,t,Parametro::CONTEXTO),sec=p(c,t,Parametro::GRUPOS),inter=p(c,t,Parametro::ENTRADA_ISOLADA);
    if(t.opcode!=uint32_t(Opcode::QSA_COMPRIMIR) || !m || m>32 || t.acessos_quantidade!=PU_IDX+m ||
       p(c,t,Parametro::PAGINA)!=16 || p(c,t,Parametro::ROPE_DESLOCAMENTO)>1 || p(c,t,Parametro::DIM)!=128 ||
       p(c,t,Parametro::HEADS_Q)!=1 || p(c,t,Parametro::HEADS_KV) || p(c,t,Parametro::K_QUANTIDADE)>1 ||
       p(c,t,Parametro::EPS_BITS,0x358637bdu)!=0x358637bdu || p(c,t,Parametro::GEMMA)!=1 ||
       p(c,t,Parametro::ROTARY)!=64 || !cap || cap>1048576 || inter>1 || sec>>24 ||
       (sec&255)+((sec>>8)&255)+((sec>>16)&255)!=32 || !distintos(a,PU_IDX))return false;
    uint64_t rr=0,cols=0,passo=0;
    const uint32_t tab=dtype(c,a[PU_COS]);
    if(tab!=uint32_t(TipoDado::F32) && tab!=uint32_t(TipoDado::BF16))return false;
    const TipoDado td=tab==uint32_t(TipoDado::F32) ? TipoDado::F32:TipoDado::BF16;
    if(!pool(c,a[PU_RAW],3,16*128) || !inteiro(c,a[PU_SLOTS],1,TipoDado::I64,m) || !ctl(c,a[PU_SLOTS]) ||
       !inteiro(c,a[PU_ST_RAW],2,TipoDado::I32,m) || !controles(c,t,a[PU_TABELA],a[PU_REQ],m,rr,cols) ||
       !inteiro(c,a[PU_POS],1,TipoDado::I64,m) || !ctl(c,a[PU_POS]) ||
       !inteiro(c,a[PU_CSLOTS],1,TipoDado::I64,m) || !ctl(c,a[PU_CSLOTS]) ||
       !inteiro(c,a[PU_POOLED],2,TipoDado::BF16,m*128) || !inteiro(c,a[PU_FIRST],2,TipoDado::I64,m*3) ||
       !inteiro(c,a[PU_ST_POOL],2,TipoDado::I32,m) ||
       !inteiro(c,a[PU_W],1,TipoDado::BF16,128) || !ro(c,a[PU_W]) ||
       !inteiro(c,a[PU_PKN],2,TipoDado::BF16,m*128) || !inteiro(c,a[PU_ST_NORMA],2,TipoDado::I32,m) ||
       !inteiro(c,a[PU_COS],1,td,cap*32) || !ro(c,a[PU_COS]) || !inteiro(c,a[PU_SIN],1,td,cap*32) || !ro(c,a[PU_SIN]) ||
       !inteiro(c,a[PU_PKR],2,TipoDado::BF16,m*128) || !inteiro(c,a[PU_ST_ROPE],2,TipoDado::I32,m) ||
       !pool(c,a[PU_COMP],3,4*128) || !inteiro(c,a[PU_ST_COMP],2,TipoDado::I32,m) ||
       !linhas(c,a+PU_IDX,uint32_t(m),128,128,passo))return false;
    for(uint32_t i=0;i<PU_IDX;++i)if(a[i].buffer==a[PU_IDX].buffer)return false;
    return true;
}
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
// 4 BF16 contíguos (8 B) de/para endereço global; al8 uniforme (todas as bases e passos alinhados a 8 B).
__device__ __forceinline__ uint2 pu_ler4(uint64_t ender,bool al8) {
    if(al8)return *reinterpret_cast<const uint2*>(ender);
    const auto* x=reinterpret_cast<const uint16_t*>(ender);
    return make_uint2(uint32_t(x[0])|(uint32_t(x[1])<<16),uint32_t(x[2])|(uint32_t(x[3])<<16));
}
__device__ __forceinline__ void pu_gravar4(uint64_t ender,uint2 v,bool al8) {
    if(al8) { *reinterpret_cast<uint2*>(ender)=v;return; }
    auto* y=reinterpret_cast<uint16_t*>(ender);
    y[0]=uint16_t(v.x);y[1]=uint16_t(v.x>>16);y[2]=uint16_t(v.y);y[3]=uint16_t(v.y>>16);
}
__device__ __forceinline__ uint32_t pu_bf16(uint2 v,uint32_t i) { return ((i<2 ? v.x:v.y)>>(16*(i&1)))&0xffffu; }
__device__ __forceinline__ float pu_f32(uint2 v,uint32_t i) { return __uint_as_float(pu_bf16(v,i)<<16); }
__device__ __forceinline__ uint2 pu_juntar(const uint32_t (&b)[4]) {
    return make_uint2((b[0]&0xffffu)|(b[1]<<16),(b[2]&0xffffu)|(b[3]<<16));
}
// Cargas de uma linha que não dependem dos slots em LDS: controles, tabela, peso, cos/sin e a origem do store.raw.
struct PreCargaPU {
    int64_t pos,cslot,first,fisica[4];
    bool ativo,rope_valido;
    uint2 propria,wv;
    float co[4],si[4];
};
__device__ __forceinline__ void pu_precarregar(const uint64_t* ender,uint32_t r,uint32_t l,uint64_t rr,uint64_t cols,
        uint64_t cap,int64_t deslocamento,bool cos_f32,bool al8,PreCargaPU& f) {
    const uint64_t canal=4*l;
    const int64_t req=int64_t(reinterpret_cast<const int32_t*>(ender[PU_REQ])[r]);
    f.pos=reinterpret_cast<const int64_t*>(ender[PU_POS])[r];
    f.cslot=reinterpret_cast<const int64_t*>(ender[PU_CSLOTS])[r];
    f.ativo=req>=0 && uint64_t(req)<rr && f.pos>=3 && f.cslot>=0;
    f.propria=pu_ler4(ender[PU_IDX+r]+canal*2,al8);
    f.wv=pu_ler4(ender[PU_W]+canal*2,al8);
    const int32_t* tabela=reinterpret_cast<const int32_t*>(ender[PU_TABELA])+(f.ativo ? uint64_t(req)*cols : 0);
#pragma unroll
    for(uint32_t k=0;k<4;++k) {
        const int64_t token=f.pos-3+int64_t(k);
        f.fisica[k]=-1;
        if(f.ativo && token>=0 && uint64_t(token)/16<cols)f.fisica[k]=int64_t(tabela[uint64_t(token)/16]);
    }
    f.first=f.ativo ? f.pos-3+deslocamento : 0;
    f.rope_valido=f.first>=0 && uint64_t(f.first)<cap;
#pragma unroll
    for(uint32_t i=0;i<4;++i) { f.co[i]=0;f.si[i]=0; }
    if(f.rope_valido && l<16) {
#pragma unroll
        for(uint32_t i=0;i<4;++i) {
            const uint64_t idx=uint64_t(f.first)*32+(canal+i)%32;
            if(cos_f32) {
                f.co[i]=reinterpret_cast<const float*>(ender[PU_COS])[idx];
                f.si[i]=reinterpret_cast<const float*>(ender[PU_SIN])[idx];
            } else {
                f.co[i]=__uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(ender[PU_COS])[idx])<<16);
                f.si[i]=__uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(ender[PU_SIN])[idx])<<16);
            }
        }
    }
}
// Resto da linha r (depois da barreira dos slots): valores dos tokens, store.raw, pooling, norma, RoPE, store.comprimido.
__device__ __forceinline__ void pu_linha(const uint64_t* ender,const int64_t* slot_r,const int64_t* slot_c,uint32_t m,
        uint32_t r,uint32_t l,uint64_t paginas_r,uint64_t limite_c,float eps,uint32_t quantidade,bool al8,
        const PreCargaPU& f) {
    constexpr uint32_t RATIO=4;
    const uint64_t canal=4*l,limite_r=paginas_r*16;
    // Valores dos tokens: raw depois do store.raw desta tarefa, lido da origem (ver o cabeçalho).
    uint2 tok[RATIO];bool valido[RATIO];
#pragma unroll
    for(uint32_t k=0;k<RATIO;++k) {
        const int64_t token=f.pos+1-int64_t(RATIO)+int64_t(k);
        valido[k]=f.fisica[k]>=0 && uint64_t(f.fisica[k])<paginas_r;
        tok[k]=make_uint2(0,0);
        if(valido[k]) {
            const int64_t s=int64_t(uint64_t(f.fisica[k])*16+uint64_t(token)%16);
            int32_t q=-1;
            for(uint32_t u=0;u<m;++u)if(slot_r[u]==s)q=int32_t(u);
            tok[k]=pu_ler4(q>=0 ? ender[PU_IDX+q]+canal*2 : ender[PU_RAW]+(uint64_t(s)*128+canal)*2,al8);
        }
    }
    {   // store.raw da linha r: a última linha válida de cada slot grava.
        const int64_t s=slot_r[r];
        bool grava=s>=0 && uint64_t(s)<limite_r;
        if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_RAW])[r]=grava ? 0:1;
        for(uint32_t u=r+1;u<m;++u)if(slot_r[u]==s)grava=false;
        if(grava)pu_gravar4(ender[PU_RAW]+(uint64_t(s)*128+canal)*2,f.propria,al8);
    }
    // Pooling.
    uint32_t pb[4];
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        float v[RATIO];
#pragma unroll
        for(uint32_t k=0;k<RATIO;++k)v[k]=valido[k] ? pu_f32(tok[k],i) : 0.0f;
        float soma=0;
#pragma unroll
        for(uint32_t k=0;k<RATIO;++k)
            if(valido[k])soma+=v[k];
        pb[i]=f.ativo ? __float_as_uint(operadores::arredondar_bf16(soma/RATIO))>>16 : 0u;
    }
    const uint2 pooled=pu_juntar(pb);
    pu_gravar4(ender[PU_POOLED]+(uint64_t(r)*128+canal)*2,pooled,al8);
    if(l<3)reinterpret_cast<int64_t*>(ender[PU_FIRST])[r*3+l]=f.first;
    if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_POOL])[r]=f.ativo ? 0:1;
    // Norma op7. Só esta fase usa FTZ F32; o pooling/RoPE Triton preserva denormais.
    float s=0;
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        const float x=pu_f32(pooled,i);
        s+=operadores::mul_f32_isolado(x,x);
    }
    for(uint32_t d=1;d<=16;d*=2)s+=__shfl_xor(s,d,32);
    const float zero=0.0f;
    const float rinv=rsqrtf(((s+zero)+(zero+zero))/quantidade+eps);
    uint32_t nb[4];
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        const float valor=(pu_f32(pooled,i)*rinv)*(1.0f+pu_f32(f.wv,i));
        nb[i]=__float_as_uint(valor)>>16;
    }
    const uint2 pkn=pu_juntar(nb);
    pu_gravar4(ender[PU_PKN]+(uint64_t(r)*128+canal)*2,pkn,al8);
    if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_NORMA])[r]=0;
    // RoPE (rotary 64): o par de freq está na lane l^8 do grupo.
    const uint2 par=make_uint2(__shfl_xor(pkn.x,8,32),__shfl_xor(pkn.y,8,32));
    uint32_t rb[4];
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        rb[i]=pu_bf16(pkn,i);
        if(f.rope_valido && l<16) {
            const bool baixo=l<8;  // j = canal+i < 32
            const float primeiro=baixo ? pu_f32(pkn,i) : pu_f32(par,i);
            const float segundo=baixo ? pu_f32(par,i) : pu_f32(pkn,i);
            const float cb=operadores::arredondar_bf16(f.co[i]),sb=operadores::arredondar_bf16(f.si[i]);
            const float x=baixo ? primeiro:segundo,y=baixo ? -segundo:primeiro;
            const float xc=operadores::mul_f32_isolado(x,cb),ys=operadores::mul_f32_isolado(y,sb);
            const float valor=operadores::arredondar_bf16(operadores::arredondar_bf16(xc)+operadores::arredondar_bf16(ys));
            rb[i]=__float_as_uint(valor)>>16;
        }
    }
    const uint2 pkr=pu_juntar(rb);
    pu_gravar4(ender[PU_PKR]+(uint64_t(r)*128+canal)*2,pkr,al8);
    if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_ROPE])[r]=f.rope_valido ? 0:1;
    {   // store.comprimido da linha r.
        bool grava=f.cslot>=0 && uint64_t(f.cslot)<limite_c;
        if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_COMP])[r]=grava ? 0:1;
        for(uint32_t u=r+1;u<m;++u)if(slot_c[u]==f.cslot)grava=false;
        if(grava)pu_gravar4(ender[PU_COMP]+(uint64_t(f.cslot)*128+canal)*2,pkr,al8);
    }
}
// L25 (Lote 2 gfx942): o gfx942 não tem classes de forma; o lote entra no core base (todas as formas; em execução só o
// t4c0, M16, passa por ele: o pooling único é só do target e o t1c0 tem M4). O core_b2alt (POOL-PAR
// para M <= 8) só serve o target M8 e nunca chegaria ao lote: fica com o texto de antes.
// RESGATE-CLASSE item 1 (QSA-POOLING-SELETOR §3, lote 8f44fde8 de qsa-ps3-diag): J = 4 linhas do pooling único por
// grupo em voo juntas, só no kernel da classe de forma 16 (t4c0, B4; escolha por classe, D-MI350-9 — sem flag). No
// kernel de todas as formas e no da classe 8 o texto é o de antes (no relatório o t1c0 piorou +0,047 ms sem executar o
// caminho novo, efeito de ISA no kernel compartilhado).
#define MK_QSA_POOLING_LOTE 4
// QSA-ATT bit 1 (POOL-PAR; ATT da §196/QSA-ATT: no target M8 o 2º lote de linhas r = g+4 pagava de novo a cadeia
// req/pos -> tabela -> token -> stores em série depois do 1º). Aqui as duas linhas de cada grupo (g e g+4) fazem a
// pré-carga juntas antes da barreira dos slots, e as cargas dos tokens das duas saem antes de qualquer store. Mesmo
// texto por linha (pu_linha dividido em tokens + resto, expressão por expressão); o reordenamento é seguro porque as
// cargas de uma linha nunca leem o que as stores de outra gravam (cabeçalho: endereço gravado aqui vem do index_qk) e
// a pré-carga só lê controles/tabela/peso/cos/sin/index_qk, que esta tarefa não grava. Bits iguais por construção.
struct TokPU { uint2 tok[4];bool valido[4]; };
__device__ __forceinline__ void pu_tokens(const uint64_t* ender,const int64_t* slot_r,uint32_t m,uint32_t l,
        uint64_t paginas_r,bool al8,const PreCargaPU& f,TokPU& k4) {
    constexpr uint32_t RATIO=4;
    const uint64_t canal=4*l;
#pragma unroll
    for(uint32_t k=0;k<RATIO;++k) {
        const int64_t token=f.pos+1-int64_t(RATIO)+int64_t(k);
        k4.valido[k]=f.fisica[k]>=0 && uint64_t(f.fisica[k])<paginas_r;
        k4.tok[k]=make_uint2(0,0);
        if(k4.valido[k]) {
            const int64_t s=int64_t(uint64_t(f.fisica[k])*16+uint64_t(token)%16);
            int32_t q=-1;
            for(uint32_t u=0;u<m;++u)if(slot_r[u]==s)q=int32_t(u);
            k4.tok[k]=pu_ler4(q>=0 ? ender[PU_IDX+q]+canal*2 : ender[PU_RAW]+(uint64_t(s)*128+canal)*2,al8);
        }
    }
}
__device__ __forceinline__ void pu_resto(const uint64_t* ender,const int64_t* slot_r,const int64_t* slot_c,uint32_t m,
        uint32_t r,uint32_t l,uint64_t paginas_r,uint64_t limite_c,float eps,uint32_t quantidade,bool al8,
        const PreCargaPU& f,const TokPU& k4) {
    constexpr uint32_t RATIO=4;
    const uint64_t canal=4*l,limite_r=paginas_r*16;
    {   // store.raw da linha r: a última linha válida de cada slot grava.
        const int64_t s=slot_r[r];
        bool grava=s>=0 && uint64_t(s)<limite_r;
        if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_RAW])[r]=grava ? 0:1;
        for(uint32_t u=r+1;u<m;++u)if(slot_r[u]==s)grava=false;
        if(grava)pu_gravar4(ender[PU_RAW]+(uint64_t(s)*128+canal)*2,f.propria,al8);
    }
    uint32_t pb[4];
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        float v[RATIO];
#pragma unroll
        for(uint32_t k=0;k<RATIO;++k)v[k]=k4.valido[k] ? pu_f32(k4.tok[k],i) : 0.0f;
        float soma=0;
#pragma unroll
        for(uint32_t k=0;k<RATIO;++k)
            if(k4.valido[k])soma+=v[k];
        pb[i]=f.ativo ? __float_as_uint(operadores::arredondar_bf16(soma/RATIO))>>16 : 0u;
    }
    const uint2 pooled=pu_juntar(pb);
    pu_gravar4(ender[PU_POOLED]+(uint64_t(r)*128+canal)*2,pooled,al8);
    if(l<3)reinterpret_cast<int64_t*>(ender[PU_FIRST])[r*3+l]=f.first;
    if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_POOL])[r]=f.ativo ? 0:1;
    float s=0;
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        const float x=pu_f32(pooled,i);
        s+=operadores::mul_f32_isolado(x,x);
    }
    for(uint32_t d=1;d<=16;d*=2)s+=__shfl_xor(s,d,32);
    const float zero=0.0f;
    const float rinv=rsqrtf(((s+zero)+(zero+zero))/quantidade+eps);
    uint32_t nb[4];
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        const float valor=(pu_f32(pooled,i)*rinv)*(1.0f+pu_f32(f.wv,i));
        nb[i]=__float_as_uint(valor)>>16;
    }
    const uint2 pkn=pu_juntar(nb);
    pu_gravar4(ender[PU_PKN]+(uint64_t(r)*128+canal)*2,pkn,al8);
    if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_NORMA])[r]=0;
    const uint2 par=make_uint2(__shfl_xor(pkn.x,8,32),__shfl_xor(pkn.y,8,32));
    uint32_t rb[4];
#pragma unroll
    for(uint32_t i=0;i<4;++i) {
        rb[i]=pu_bf16(pkn,i);
        if(f.rope_valido && l<16) {
            const bool baixo=l<8;
            const float primeiro=baixo ? pu_f32(pkn,i) : pu_f32(par,i);
            const float segundo=baixo ? pu_f32(par,i) : pu_f32(pkn,i);
            const float cb=operadores::arredondar_bf16(f.co[i]),sb=operadores::arredondar_bf16(f.si[i]);
            const float x=baixo ? primeiro:segundo,y=baixo ? -segundo:primeiro;
            const float xc=operadores::mul_f32_isolado(x,cb),ys=operadores::mul_f32_isolado(y,sb);
            const float valor=operadores::arredondar_bf16(operadores::arredondar_bf16(xc)+operadores::arredondar_bf16(ys));
            rb[i]=__float_as_uint(valor)>>16;
        }
    }
    const uint2 pkr=pu_juntar(rb);
    pu_gravar4(ender[PU_PKR]+(uint64_t(r)*128+canal)*2,pkr,al8);
    if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_ROPE])[r]=f.rope_valido ? 0:1;
    {
        bool grava=f.cslot>=0 && uint64_t(f.cslot)<limite_c;
        if(!l)reinterpret_cast<int32_t*>(ender[PU_ST_COMP])[r]=grava ? 0:1;
        for(uint32_t u=r+1;u<m;++u)if(slot_c[u]==f.cslot)grava=false;
        if(grava)pu_gravar4(ender[PU_COMP]+(uint64_t(f.cslot)*128+canal)*2,pkr,al8);
    }
}
__device__ __attribute__((noinline)) void pooling_unico_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_LDS_FOLHA(uint64_t,ender,0,PU_IDX+32);   // endereço de cada acesso (base + início)
    MK_LDS_FOLHA(int64_t,slot_r,512,32);         // slot_mapping
    MK_LDS_FOLHA(int64_t,slot_c,768,32);         // compressed_slot_mapping
    MK_LDS_FOLHA(uint64_t,meta,1024,10);
    const uint32_t tid=threadIdx.x,n=t.acessos_quantidade,m=n-PU_IDX;
    // Descritores: uma lane por acesso (cargas acesso -> vínculo de todas as lanes em voo juntas).
    if(tid<n) {
        const AcessoGPU a=c.acessos[t.acessos_inicio+tid];const VinculoGPU v=c.vinculos[a.buffer];
        ender[tid]=v.endereco+(tid>=PU_IDX ? inicio(a)*2:0);  // fora das linhas do index_qk o contrato fixa início 0
        if(tid==PU_RAW)meta[0]=v.elementos;
        if(tid==PU_COMP)meta[1]=v.elementos;
        if(tid==PU_COS)meta[2]=v.dtype;
    }
    if(tid==64) {
        meta[3]=p(c,t,Parametro::PARTES);meta[4]=p(c,t,Parametro::TAMANHO);meta[5]=p(c,t,Parametro::ROPE_DESLOCAMENTO);
        meta[6]=p(c,t,Parametro::EPS_BITS,0x358637bdu);meta[7]=p(c,t,Parametro::CONTEXTO);meta[8]=p(c,t,Parametro::DIM);
    }
    __syncthreads();
    bool al8=true;  // bases dos BF16 (pools, linhas, peso, saídas) e status alinhados a 8 B
    for(uint32_t i=0;i<n;++i)
        if(i!=PU_FIRST && i!=PU_TABELA && i!=PU_REQ && i!=PU_POS && i!=PU_SLOTS && i!=PU_CSLOTS && i!=PU_COS && i!=PU_SIN)
            al8=al8 && !(ender[i]&7u);
    const uint64_t paginas_r=meta[0]/(16*128),limite_c=meta[1]/(4*128)*4;
    const bool cos_f32=meta[2]==uint32_t(TipoDado::F32);
    const uint64_t rr=meta[3],cols=meta[4],cap=meta[7];
    const int64_t deslocamento=int64_t(meta[5]);
    const float eps=__uint_as_float(uint32_t(meta[6]));
    const uint32_t quantidade=uint32_t(meta[8]);
    if(tid<m) {
        slot_r[tid]=reinterpret_cast<const int64_t*>(ender[PU_SLOTS])[tid];
        slot_c[tid]=reinterpret_cast<const int64_t*>(ender[PU_CSLOTS])[tid];
    }
    const uint32_t g=tid/32,l=tid%32;
    // QSA-POOLING-SELETOR (MK_QSA_POOLING_LOTE=J; só gfx950, classe de forma 16): com M > 4 (t2c0 M8, t4c0 M16) o grupo g fazia as linhas
    // g, g+4, ... em série, cada uma pagando a cadeia req/pos -> tabela -> tokens -> stores. Aqui J linhas do grupo
    // correm juntas, generalizando o POOL-PAR: pré-cargas das J (as da 1ª volta em voo durante a barreira dos slots),
    // depois as cargas dos tokens das J e só então o resto (stores) de cada uma, na ordem de r. Mesmo texto por linha
    // (pu_tokens + pu_resto = pu_linha); as cargas de uma linha nunca leem o que as stores de outra gravam (cabeçalho:
    // o endereço gravado vem do index_qk) e as pré-cargas só leem o que esta tarefa não grava. Bits iguais por construção.
    if(blockDim.x==128 && m>4) {
        constexpr uint32_t J=MK_QSA_POOLING_LOTE;
        PreCargaPU f[J];
#pragma unroll
        for(uint32_t j=0;j<J;++j)if(g+4*j<m)pu_precarregar(ender,g+4*j,l,rr,cols,cap,deslocamento,cos_f32,al8,f[j]);
        __syncthreads();
        for(uint32_t r0=g;r0<m;r0+=4*J) {
            if(r0!=g) {
#pragma unroll
                for(uint32_t j=0;j<J;++j)
                    if(r0+4*j<m)pu_precarregar(ender,r0+4*j,l,rr,cols,cap,deslocamento,cos_f32,al8,f[j]);
            }
            TokPU k[J];
#pragma unroll
            for(uint32_t j=0;j<J;++j)if(r0+4*j<m)pu_tokens(ender,slot_r,m,l,paginas_r,al8,f[j],k[j]);
#pragma unroll
            for(uint32_t j=0;j<J;++j)
                if(r0+4*j<m)pu_resto(ender,slot_r,slot_c,m,r0+4*j,l,paginas_r,limite_c,eps,quantidade,al8,f[j],k[j]);
        }
        return;
    }
    PreCargaPU f;
    if(g<m)pu_precarregar(ender,g,l,rr,cols,cap,deslocamento,cos_f32,al8,f);  // em voo durante a barreira dos slots
    __syncthreads();
    for(uint32_t r=g;r<m;r+=4) {
        if(r!=g)pu_precarregar(ender,r,l,rr,cols,cap,deslocamento,cos_f32,al8,f);
        pu_linha(ender,slot_r,slot_c,m,r,l,paginas_r,limite_c,eps,quantidade,al8,f);
    }
}
#endif  // !MK_QSA_COMPOSTO_CONTRATOS_CPU
}  // namespace megakernel::qsa_composto
