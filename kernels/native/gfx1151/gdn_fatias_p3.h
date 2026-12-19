// PROF-GDN (P3, só desempenho): o corpo G2 (R84, corpos_g2_r84.h) dividido em duas
// etapas da lista, para cortar o tempo do GDN_ATUALIZAR no caminho crítico de cada camada GDN T4.
//
// G2 = uma tarefa por (request, head V) com 4 grupos de 32 colunas V em série (fase 1), depois a máscara do
// publisher (fase 2) e o GDN_GATE (fase 3). Os grupos são independentes: cada coluna j do estado S[k][j] só
// depende dela mesma (pred e y somam em k, por coluna). Aqui:
//  - FATIA (CORPO 9, GDN_ATUALIZAR, ENTRADA_ISOLADA=3): uma tarefa por (request, head, grupo g de 32 colunas)
//    com o texto da fase 1 do G2 para esse grupo (mesmas expressões, mesma ordem por elemento). Grava y/u das
//    32 colunas e o estado dessas colunas;
//  - GATE (CORPO 11, GDN_GATE, ENTRADA_ISOLADA=2): uma tarefa por (request, head) com as fases 2 e 3 do G2,
//    lendo y F32 de recorrencia.y (o mesmo valor F32 que o G2 guardava na LDS `ys`).
// Bits por construção: y/u/estado/core/norm.saida saem das mesmas expressões F32/BF16 do G2.
//
// Declaração do estado da fatia: o grupo g toca as colunas 32g..32g+31 de todas as 128 linhas k do head
// (faixa com passo 128, não contígua). O acesso declara a faixa VIRTUAL [head + 4096g, +4096) do head; as 4
// faixas particionam o head como as colunas reais, e todo outro acesso ao estado (COPIAR inicial->estado)
// cobre o head inteiro. As dependências RAW/WAR/WAW derivadas das faixas virtuais são as mesmas das reais
// (mesmo padrão das faixas virtuais por request do R73). O contrato confere head, grupo e o buffer inteiro do
// head antes do corpo usar a base real do head.
//
// ESTADO-MORTO (P2 §158 #7/§162/§166, D-P5-21; lista --cadeia-gdn-estado-morto, só no B2):
// o core aceita os dois modos do acesso 0 e decide pelo modo DECLARADO no descritor. LER_GRAVAR = como antes
// (recorrencia.estado lido e gravado). LER = a mesma faixa virtual do head em reconstruir.inicial (os PUBLICAR leem
// `inicial` em paralelo: a FATIA não pode gravá-lo) e o estado final, que nenhum consumidor lê, não é gravado; o
// COPIAR inicial->estado sai da lista.
// Mesmas cargas (os mesmos valores que o COPIAR copiava), mesmas expressões: y/u por construção iguais.
//
// Incluído por operacoes.h DENTRO de namespace megakernel::operadores, depois de corpos_g2_r84.h
// (reutiliza gdn_span/gdn_i32/gdn_bf16/gdn_rne/r73_i32, ArvoreFluxo, mul_f32_isolado, g2_somar_quarteto e
// rne_bf16_triton).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"
// FATIA (29 acessos; dependência por cabeça: só as faixas de prep/gb que o grupo lê, então a fatia depende só das
//  duas tarefas conv do head e não das 40 do request): 0 estado F32 (LER_GRAVAR, faixa virtual do grupo) |
//  1..4 y F32 (linha, head, 32 colunas do grupo) | 5..8 u F32 (idem) | por token t (9+5t ..): q F32 da cabeça K
//  kh (128) | k F32 (128) | v F32 (32 colunas do grupo) | g F32 (1) | beta F32 (1).
constexpr uint32_t FATIA_ACESSOS=29,FATIA_ENTRADA=3,FATIA_Q=dimensoes_modelo::GDN_CANAIS_CONV;
constexpr uint32_t FATIA_DIM_V=dimensoes_modelo::GDN_DIM_V;  // passo por token de y/u e de core
// GDN-MIUDOS (§158 #6): o quarteto (S0+S1)+(S2+S3) do g2_somar_quarteto com DPP quad_perm no lugar de __shfl_xor
// (ds_bpermute): quad_perm [1,0,3,2] = lane^1 e [2,3,0,1] = lane^2 nos 64 lanes; mesmas somas isoladas, mesma ordem.
__device__ __forceinline__ float fatia_somar_quarteto(float s) {
    const float par=somar_f32_isolado(s,__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(s),0xB1,0xF,0xF,false)));
    return somar_f32_isolado(par,__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(par),0x4E,0xF,0xF,false)));
}
#define MK_FATIA_QUARTETO fatia_somar_quarteto
constexpr uint32_t FATIA_MODO_ESTADO=3;
constexpr uint32_t FATIA_MODO_MORTO=1;  // ESTADO-MORTO: S lido de reconstruir.inicial, sem gravação
__device__ bool contrato_gdn_fatia(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    if(t.opcode!=uint32_t(Opcode::GDN_ATUALIZAR) || t.acessos_quantidade!=FATIA_ACESSOS ||
       parametro(c,t,Parametro::ENTRADA_ISOLADA)!=FATIA_ENTRADA || parametro(c,t,Parametro::TAMANHO)!=4 ||
       parametro(c,t,Parametro::PARTES)!=4 || parametro(c,t,Parametro::DIM_K)!=128 ||
       parametro(c,t,Parametro::DIM_V)!=128 || t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V || t.requisicao<0 ||
       t.requisicao>=8 || t.inicio%32 || t.inicio>=128 || t.quantidade!=32 || blockDim.x!=128)return false;
    const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca),kh=h/dimensoes_modelo::GDN_V_POR_QK,
        g0=uint64_t(t.inicio),cab=(r*dimensoes_modelo::GDN_CABECAS_V+h)*128*128;
    if(!(gdn_span(c,a[0],FATIA_MODO_ESTADO,TipoDado::F32,4096) || gdn_span(c,a[0],FATIA_MODO_MORTO,TipoDado::F32,4096)) ||
       inicio(a[0])!=cab+g0*128 ||
       c.vinculos[a[0].buffer].elementos<cab+128*128)return false;
    for(uint32_t j=0;j<4;++j) {
        const uint64_t row=r*4+j,lh=(row*dimensoes_modelo::GDN_CABECAS_V+h)*128+g0,pq=row*FATIA_Q;
        const AcessoGPU* x=a+9+5*j;
        if(!gdn_span(c,a[1+j],2,TipoDado::F32,32) || a[1+j].buffer!=a[1].buffer || inicio(a[1+j])!=lh ||
           !gdn_span(c,a[5+j],2,TipoDado::F32,32) || a[5+j].buffer!=a[5].buffer || inicio(a[5+j])!=lh ||
           !gdn_span(c,x[0],1,TipoDado::F32,128) || x[0].buffer!=a[9].buffer || inicio(x[0])!=pq+kh*128 ||
           !gdn_span(c,x[1],1,TipoDado::F32,128) || x[1].buffer!=a[9].buffer ||
           inicio(x[1])!=pq+dimensoes_modelo::GDN_DIM_QK+kh*128 ||
           !gdn_span(c,x[2],1,TipoDado::F32,32) || x[2].buffer!=a[9].buffer ||
           inicio(x[2])!=pq+(2*dimensoes_modelo::GDN_DIM_QK)+h*128+g0 ||
           !gdn_span(c,x[3],1,TipoDado::F32,1) || x[3].buffer!=a[12].buffer ||
           inicio(x[3])!=row*(2*dimensoes_modelo::GDN_CABECAS_V)+h ||
           !gdn_span(c,x[4],1,TipoDado::F32,1) || x[4].buffer!=a[12].buffer ||
           inicio(x[4])!=row*(2*dimensoes_modelo::GDN_CABECAS_V)+dimensoes_modelo::GDN_CABECAS_V+h)return false;
    }
    return a[1].buffer!=a[5].buffer && a[1].buffer!=a[0].buffer && a[5].buffer!=a[0].buffer;
}
MK_PV_GDN_FUNC(executar_gdn_fatia) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto f32=[&](uint32_t i){return reinterpret_cast<float*>(MK_PV_GDN_END(i))+MK_PV_GDN_INI(i);};
    constexpr uint32_t dv=128,T=4;
    const uint32_t grupo=uint32_t(t.inicio)/32u;
    // Base REAL do head (contrato: inicio(a[0]) = head + 4096*grupo).
    float* __restrict__ s=f32(0)-uint64_t(grupo)*4096u;
    const uint32_t q4=threadIdx.x%4,cl=threadIdx.x/4;
    MK_LDS_FOLHA(float,kv,0,128);
    MK_LDS_FOLHA(float,qv,512,128);
    // ---- Texto da fase 1 do executar_gdn_g2 (corpos_g2_r84.h) para UM grupo; operandos pelas faixas do head.
    {
        const uint32_t j=grupo*32+cl;
        const uint32_t primeiro_k=(j%64)<24 ? 0u : 32u;
        const uint32_t fi=primeiro_k/32,se=1u-fi;
        float st[8][4];
        const auto linha_base=[&](uint32_t l) {
            uint32_t b=8*q4+l;
            asm volatile("" : "+v"(b));
            return indice_bitreverso<5>(b);
        };
        float* __restrict__ sj=s+j;
        // GDN-PTR (§129): saídas y/u resolvidas uma vez (acessos -> vínculos) em vez de a cada token; o contrato fixa
        // a[1+t] e a[5+t] no mesmo buffer de a[1]/a[5] com início lh(t)=lh(0)+t*48*128. Mesmos endereços e valores.
        float* __restrict__ ys_out=f32(1);
        float* __restrict__ us_out=f32(5);
        // GDN-CORPO bit 4: os operandos dos 4 tokens (k, q da cabeça K; v da coluna; g; beta) são lidos de uma vez,
        // junto com o estado, em vez de duas idas dependentes por token. Mesmos valores (todos são entradas da
        // tarefa, prontas na admissão), mesmas expressões e mesma ordem por elemento: bits por construção.
        MK_LDS_FOLHA(float,kv4,0,4*128);
        MK_LDS_FOLHA(float,qv4,2048,4*128);
        MK_LDS_FOLHA(float,vv4,4096,4*32);
        MK_LDS_FOLHA(float,gb4,4608,2*4);
        float kr[T],qr[T],vr[T],gr[T],br[T];  // índices constantes (laço desenrolado): registradores
        #pragma unroll
        for(uint32_t tok=0;tok<T;++tok) {
            kr[tok]=f32(10+5*tok)[threadIdx.x];qr[tok]=f32(9+5*tok)[threadIdx.x];
            vr[tok]=f32(11+5*tok)[cl];gr[tok]=f32(12+5*tok)[0];br[tok]=f32(13+5*tok)[0];
        }
        #pragma unroll
        for(uint32_t l=0;l<8;++l) {
            const uint32_t r=linha_base(l);
            #pragma unroll
            for(uint32_t m=0;m<4;++m)st[l][m]=sj[(r+32*m)*dv];
        }
        __syncthreads();  // LDS da tarefa anterior da CTA já consumida (como o __syncthreads do início do token 0)
        #pragma unroll
        for(uint32_t tok=0;tok<T;++tok) {
            kv4[tok*128+threadIdx.x]=kr[tok];qv4[tok*128+threadIdx.x]=qr[tok];
            if(q4==0)vv4[tok*32+cl]=vr[tok];
            if(threadIdx.x==0) {gb4[tok]=gr[tok];gb4[4+tok]=br[tok];}
        }
        __syncthreads();
        MK_MARCA_CORPO_DEP(0,st[7][3]);  // CONTA-PASSO (só perfil-salto 3): estado do grupo carregado
    #pragma unroll
        for(uint32_t tok=0;tok<T;++tok) {
            const float* __restrict__ kv=kv4+tok*128;
            const float* __restrict__ qv=qv4+tok*128;
            const float decay=exp2f(gb4[tok]*0x1.715476p+0f),beta=gb4[4+tok];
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
            const float pred=MK_FATIA_QUARTETO(arvore_pred.total);
            const float erro=(vv4[tok*32+cl]-pred)*beta;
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
            const float y=MK_FATIA_QUARTETO(arvore_saida.total);
            if(q4==0) {ys_out[tok*FATIA_DIM_V+cl]=y;us_out[tok*FATIA_DIM_V+cl]=erro;}
        }
        MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): recorrência dos 4 tokens
        if(a[0].modo==FATIA_MODO_ESTADO)  // modo declarado (uniforme na tarefa); LER = estado morto, sem gravação
        {
        #pragma unroll
        for(uint32_t l=0;l<8;++l) {
            const uint32_t r=linha_base(l);
            #pragma unroll
            for(uint32_t m=0;m<4;++m)sj[(r+32*m)*dv]=st[l][m];
        }
        }
        MK_MARCA_CORPO(2);  // CONTA-PASSO (só perfil-salto 3): estado gravado (emitido)
    }
    __syncthreads();  // LDS kv/qv reutilizável pela próxima tarefa da CTA
}
MK_PV_GDN_DESP(executar_gdn_fatia)  // PONTEIROS bit 2 (§202)
// GATE (20 acessos): 0..3 y F32 (linha, head, 128) | 4..7 core BF16 | 8..11 z BF16 (qkvzba, coluna 10240+h*128) |
//  12 peso da norma BF16 (128, readonly) | 13..16 norm.saida BF16 | 17 write_pos I32 (pool inteiro) |
//  18 slot_idx[r] | 19 cu_seqlens[r..r+1]. Parâmetros como o G2 (CONTEXTO, LOTE_BUFFER, EPS_BITS, TAMANHO=4).
constexpr uint32_t GATE_P3_ACESSOS=20,GATE_P3_ENTRADA=2;
__device__ bool contrato_gdn_gate_p3(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER);
    if(t.opcode!=uint32_t(Opcode::GDN_GATE) || t.acessos_quantidade!=GATE_P3_ACESSOS ||
       parametro(c,t,Parametro::ENTRADA_ISOLADA)!=GATE_P3_ENTRADA || parametro(c,t,Parametro::TAMANHO)!=4 ||
       parametro(c,t,Parametro::GEMMA) || parametro(c,t,Parametro::EPS_BITS,0x358637bdu)!=0x358637bdu ||
       cap<8 || cap>256 || !slots || slots>65536 || t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V ||
       t.requisicao<0 ||
       t.requisicao>=8 || t.quantidade!=128 || blockDim.x!=128)return false;
    const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca);
    if(!gdn_span(c,a[12],1,TipoDado::BF16,128) || inicio(a[12]) || !c.vinculos[a[12].buffer].imutavel ||
       !gdn_span(c,a[17],1,TipoDado::I32,slots) || inicio(a[17]) ||
       !gdn_span(c,a[18],1,TipoDado::I32,1) || inicio(a[18])!=r ||
       !gdn_span(c,a[19],1,TipoDado::I32,2) || inicio(a[19])!=r)return false;
    for(uint32_t i=17;i<20;++i)if(!c.vinculos[a[i].buffer].imutavel)return false;
    for(uint32_t j=0;j<4;++j) {
        const uint64_t row=r*4+j,lh=(row*dimensoes_modelo::GDN_CABECAS_V+h)*128;
        if(!gdn_span(c,a[j],1,TipoDado::F32,128) || a[j].buffer!=a[0].buffer || inicio(a[j])!=lh ||
           !gdn_span(c,a[4+j],2,TipoDado::BF16,128) || a[4+j].buffer!=a[4].buffer || inicio(a[4+j])!=lh ||
           !gdn_span(c,a[8+j],1,TipoDado::BF16,128) || a[8+j].buffer!=a[8].buffer ||
           inicio(a[8+j])!=row*G2_QZBA+G2_C+h*128 ||
           !gdn_span(c,a[13+j],2,TipoDado::BF16,128) || a[13+j].buffer!=a[13].buffer ||
           inicio(a[13+j])!=row*G2_HD+h*128)return false;
    }
    return a[4].buffer!=a[13].buffer && a[4].buffer!=a[8].buffer && a[13].buffer!=a[8].buffer;
}
// GDN-MIUDOS (§158 #6), GATE-PRELÚDIO: o texto de executar_gdn_gate_p3 com (1) os ponteiros e as cargas de dados
// (ys, z, peso da norma) emitidos antes da cadeia de controle (slot -> write_pos), que só decide `ok` e não é
// operando das cargas (todas dentro dos spans validados, entradas da tarefa); (2) DPP row_shr:d (linhas de 16
// lanes) no lugar de __shfl_up(·,d,16): os lanes l%16 >= d recebem o mesmo l-d e os demais não usam o valor;
// (3) readlane no lugar de __shfl(·,15/31/47/63,64) (wave inteira ativa). Mesmas expressões e ordem: bits iguais.
template<uint32_t D> __device__ __forceinline__ float gate_dpp_row_shr(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v),__float_as_int(v),0x110+D,0xF,0xF,false));
}
// E3-GDN (GATE-PONTEIROS, 24/10/2026): o GATE entra na tabela de ponteiros do poll (PONTEIROS bit 2, §202), como a
// FATIA e a CONV G1: endereço do vínculo e início de cada acesso vêm da LDS (preenchida pela wave 1 durante o poll),
// e a cadeia acessos -> vínculos -> dado sai do início do corpo. Mesmos endereços (gdn_i32/gdn_bf16/r73_i32 são
// endereco + inicio do acesso), mesmas cargas, mesmas contas: bits por construção. Sem o bit: o texto de antes.
MK_PV_GDN_FUNC(executar_gdn_gate_p3_miudos) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto f32=[&](uint32_t i){return reinterpret_cast<const float*>(MK_PV_GDN_END(i))+MK_PV_GDN_INI(i);};
    const auto i32=[&](uint32_t i){return reinterpret_cast<const int32_t*>(MK_PV_GDN_END(i))+MK_PV_GDN_INI(i);};
    constexpr uint32_t T=4;
    const uint32_t l=threadIdx.x%64,w=threadIdx.x/64;
    const auto bf=[](uint16_t v){return __uint_as_float(uint32_t(v)<<16);};
    const float* __restrict__ ys_in=f32(0);
    uint16_t* __restrict__ core_out=MK_PV_GDN_BF16(4);
    const uint16_t* __restrict__ z_in=MK_PV_GDN_BF16(8);
    uint16_t* __restrict__ yn_out=MK_PV_GDN_BF16(13);
    const uint16_t* __restrict__ wn=MK_PV_GDN_BF16(12);
    float ysr[2][2];uint16_t zr[2][2],wr[2];
    #pragma unroll
    for(uint32_t passo=0;passo<2;++passo) {
        const uint32_t tok=2*passo+w;
        #pragma unroll
        for(uint32_t jj=0;jj<2;++jj) {
            ysr[passo][jj]=ys_in[tok*FATIA_DIM_V+2*l+jj];
            zr[passo][jj]=z_in[tok*G2_QZBA+2*l+jj];
        }
    }
    #pragma unroll
    for(uint32_t jj=0;jj<2;++jj)wr[jj]=wn[2*l+jj];
    // ---- Fase 2 do executar_gdn_g2: máscara do publisher R73 (mesmas condições, mesma ordem de decisão).
    const uint32_t req=uint32_t(t.requisicao);
    const uint32_t cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),tmax=T;
    const int64_t slot=i32(18)[0];
    const int32_t begin=i32(19)[0],fim=i32(19)[1];
    bool ok=!(slot<0 || slot>=int64_t(slots) || begin!=int32_t(req*T) || fim<begin || fim-begin>int32_t(T));
    const uint32_t n=ok ? uint32_t(fim-begin) : 0;
    ok=ok && n;
    int32_t hw=0;
    if(ok) { hw=i32(17)[slot];ok=!(hw<0 || uint32_t(hw)>cap); }
    const bool flush=ok && uint32_t(hw)+2*tmax>cap;
    const uint32_t base=flush?0:uint32_t(hw);
    ok=ok && base+n<=cap;
    MK_MARCA_CORPO_DEP(0,hw);  // CONTA-PASSO (só perfil-salto 3): controle (slot, cu_seqlens, write_pos)
    #pragma unroll
    for(uint32_t passo=0;passo<2;++passo) {
        const uint32_t tok=2*passo+w;
        const bool valida=ok && tok<n;
        uint16_t* core=core_out+tok*FATIA_DIM_V;
        const uint16_t c0=valida ? gdn_rne(ysr[passo][0]) : uint16_t(0),
            c1=valida ? gdn_rne(ysr[passo][1]) : uint16_t(0);
        core[2*l]=c0;core[2*l+1]=c1;
        const float x0=bf(c0),x1=bf(c1);
        float parcial=__fadd_rn(__fmul_rn(x0,x0),__fmul_rn(x1,x1));
        {const float anterior=gate_dpp_row_shr<8>(parcial);if((l%16)>=8)parcial=__fadd_rn(anterior,parcial);}
        {const float anterior=gate_dpp_row_shr<4>(parcial);if((l%16)>=4)parcial=__fadd_rn(anterior,parcial);}
        {const float anterior=gate_dpp_row_shr<2>(parcial);if((l%16)>=2)parcial=__fadd_rn(anterior,parcial);}
        {const float anterior=gate_dpp_row_shr<1>(parcial);if((l%16)>=1)parcial=__fadd_rn(anterior,parcial);}
        const float r0=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial),15)),
            r1=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial),31));
        const float r2=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial),47)),
            r3=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(parcial),63));
        const float total=__fadd_rn(__fadd_rn(r0,r1),__fadd_rn(r2,r3));
        const float inversa=__builtin_amdgcn_rsqf(
            __fadd_rn(__fmul_rn(total,0.0078125f),__uint_as_float(0x358637bdu)));
        uint16_t* yn=yn_out+tok*G2_HD;
        #pragma unroll
        for (uint32_t jj=0;jj<2;++jj) {
            const uint32_t i=2*l+jj;
            const float normalizado=rne_bf16_triton(__fmul_rn(inversa,jj ? x1 : x0));
            const float affine=rne_bf16_triton(__fmul_rn(normalizado,bf(wr[jj])));
            const float e=exp2f(__fmul_rn(__fsub_rn(0.0f,bf(zr[passo][jj])),0x1.715476p+0f));
            const float valor=__fmul_rn(__fdiv_rn(1.0f,__fadd_rn(e,1.0f)),affine);
            yn[i]=valor!=valor ? uint16_t(0x7fffu) : uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
        }
    }
    MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): core + norma + gate emitidos
}
MK_PV_GDN_DESP(executar_gdn_gate_p3_miudos)  // PONTEIROS bit 2 (§202)
__device__ void executar_gdn_gate_p3(const ConfigRuntime& c,const TarefaGPU& t) {
    if(blockDim.x==128) {executar_gdn_gate_p3_miudos(c,t);return;}
    const auto* a=c.acessos+t.acessos_inicio;
    const auto f32=[&](uint32_t i){return reinterpret_cast<const float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    constexpr uint32_t T=4;
    // ---- Fase 2 do executar_gdn_g2: máscara do publisher R73 (mesmas condições, mesma ordem de decisão).
    const uint32_t req=uint32_t(t.requisicao);
    const uint32_t cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),tmax=T;
    const int64_t slot=gdn_i32(c,a[18],0);
    const int32_t begin=gdn_i32(c,a[19],0),fim=gdn_i32(c,a[19],1);
    bool ok=!(slot<0 || slot>=int64_t(slots) || begin!=int32_t(req*T) || fim<begin || fim-begin>int32_t(T));
    const uint32_t n=ok ? uint32_t(fim-begin) : 0;
    ok=ok && n;
    int32_t hw=0;
    if(ok) { hw=r73_i32(c,a[17])[slot];ok=!(hw<0 || uint32_t(hw)>cap); }
    const bool flush=ok && uint32_t(hw)+2*tmax>cap;
    const uint32_t base=flush?0:uint32_t(hw);
    ok=ok && base+n<=cap;
    MK_MARCA_CORPO_DEP(0,hw);  // CONTA-PASSO (só perfil-salto 3): controle (slot, cu_seqlens, write_pos)
    // ---- Fase 3 do executar_gdn_g2: core BF16 + GDN_GATE BF16, wave w: tokens w, w+2; y de recorrencia.y.
    const uint32_t l=threadIdx.x%64,w=threadIdx.x/64;
    const auto bf=[](uint16_t v){return __uint_as_float(uint32_t(v)<<16);};
    // GDN-PTR (§129): ponteiros resolvidos uma vez (acessos -> vínculos) e as entradas dos 2 passos (ys, z, wn)
    // carregadas antes de qualquer store, em vez de reler o descritor e esperar o ack do store a cada passo. O
    // contrato fixa a[t], a[4+t], a[8+t], a[13+t] no buffer de a[0]/a[4]/a[8]/a[13] com início linear em t
    // (passos 48*128, 48*128, G2_QZBA, G2_HD) e os buffers F32 (y) e BF16 (core/z/yn) distintos entre si; as cargas
    // ficam dentro dos spans validados e os valores só são usados como antes (ys só se o token é válido).
    const float* __restrict__ ys_in=f32(0);
    uint16_t* __restrict__ core_out=gdn_bf16(c,a[4]);
    const uint16_t* __restrict__ z_in=gdn_bf16(c,a[8]);
    uint16_t* __restrict__ yn_out=gdn_bf16(c,a[13]);
    const uint16_t* __restrict__ wn=gdn_bf16(c,a[12]);
    float ysr[2][2];uint16_t zr[2][2],wr[2];
    #pragma unroll
    for(uint32_t passo=0;passo<2;++passo) {
        const uint32_t tok=2*passo+w;
        #pragma unroll
        for(uint32_t jj=0;jj<2;++jj) {
            ysr[passo][jj]=ys_in[tok*FATIA_DIM_V+2*l+jj];
            zr[passo][jj]=z_in[tok*G2_QZBA+2*l+jj];
        }
    }
    #pragma unroll
    for(uint32_t jj=0;jj<2;++jj)wr[jj]=wn[2*l+jj];
    #pragma unroll
    for(uint32_t passo=0;passo<2;++passo) {
        const uint32_t tok=2*passo+w;
        const bool valida=ok && tok<n;
        uint16_t* core=core_out+tok*FATIA_DIM_V;
        const uint16_t c0=valida ? gdn_rne(ysr[passo][0]) : uint16_t(0),
            c1=valida ? gdn_rne(ysr[passo][1]) : uint16_t(0);
        core[2*l]=c0;core[2*l+1]=c1;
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
        uint16_t* yn=yn_out+tok*G2_HD;
        #pragma unroll
        for (uint32_t jj=0;jj<2;++jj) {
            const uint32_t i=2*l+jj;
            const float normalizado=rne_bf16_triton(__fmul_rn(inversa,jj ? x1 : x0));
            const float affine=rne_bf16_triton(__fmul_rn(normalizado,bf(wr[jj])));
            const float e=exp2f(__fmul_rn(__fsub_rn(0.0f,bf(zr[passo][jj])),0x1.715476p+0f));
            const float valor=__fmul_rn(__fdiv_rn(1.0f,__fadd_rn(e,1.0f)),affine);
            yn[i]=valor!=valor ? uint16_t(0x7fffu) : uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
        }
    }
    MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): core + norma + gate emitidos
}
