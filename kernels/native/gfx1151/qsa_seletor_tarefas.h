// R69c: score do indexer QSA repartido
// na lista como o Original (_qsa_paged_mqa_logits_kernel com blocos de grupos por linha).
//  CORPO 34  uma tarefa por (linha, faixa de K_QUANTIDADE grupos comprimidos): o mesmo score por grupo do
//            CORPO 27 (qsa_pontuar_paralelo: 16 lanes por grupo, borboleta xor 8,4,2,1, soma das 4 heads em
//            ordem, /sqrt(di)); escreve so os grupos da sua faixa;
//  CORPO 27  com ENTRADA_ISOLADA=1 le os scores ja publicados (acesso LER) e faz so selecao + expansao.
// A faixa so e escrita quando o CORPO 27 legado rodaria o score: linha valida, sem erro 1/2/3 (inclusive a
// varredura de paginas da linha inteira) e grupos > budget/ratio; grupos alem de `grupos` nunca sao escritos.
// Incluido por qsa_composto_device.h dentro de megakernel::qsa_composto.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
enum CorpoU4Seletor : uint32_t { SELETOR_SCORE=34 };
// CORPO 34. Acessos: query indexer [512], pool comprimido, tabela, requests, posicoes logicas, seq_lens,
// scores F32 da faixa [K_INICIO, K_INICIO+n) da linha.
// P3-QSA (score intercalado): 6+R acessos, R<=P3_SCORE_FAIXAS_MAX faixas de K_QUANTIDADE grupos da mesma linha de
// scores em passo constante (inicio(a[6+r]) = row*gcap + K_INICIO + r*passo, passo = inicio(a[7]) - inicio(a[6]),
// múltiplo de K_QUANTIDADE), cada uma com n_r = min(K_QUANTIDADE, gcap - início). Com R=1 é o contrato de antes.
// Com a faixa curta (64 grupos) e o passo NT*64, as NT tarefas da linha dividem qualquer contexto por igual (16k:
// uma faixa de 64 grupos por tarefa, antes 8 tarefas de 512 grupos e 56 vazias). Mesmo score por grupo.
constexpr uint32_t P3_SCORE_FAIXAS_MAX=8,P3_SCORE_INTERCALADO_MAX=512;
__device__ inline bool contrato_score_tile(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=p(c,t,Parametro::M),row=t.inicio,pagina=p(c,t,Parametro::PAGINA),
        largura=p(c,t,Parametro::SELECIONADOS),gcap=p(c,t,Parametro::GRUPOS),k0=p(c,t,Parametro::K_INICIO),
        tg=p(c,t,Parametro::K_QUANTIDADE);
    uint64_t rr=0,cols=0;
    const uint32_t na=t.acessos_quantidade;
    if(t.opcode!=uint32_t(Opcode::QSA_SELECIONAR) || !m || m>32 || row>=m || na<7 || na>6+P3_SCORE_FAIXAS_MAX ||
       pagina!=4 || !largura || largura>2051 || !gcap || gcap>32768 || !tg || tg>4096 || k0%tg || k0>=gcap ||
       p(c,t,Parametro::BUDGET)!=2048 || p(c,t,Parametro::COMPRESSAO)!=4)return false;
    if(na>7) {  // faixas intercaladas: corpo P3 (CTA de 128, faixa <= P3_SCORE_INTERCALADO_MAX)
        if(blockDim.x!=128 || tg>P3_SCORE_INTERCALADO_MAX ||
           a[7].buffer!=a[6].buffer || inicio(a[7])<=inicio(a[6]))return false;
        const uint64_t passo=inicio(a[7])-inicio(a[6]);
        if(passo%tg)return false;
        for(uint32_t r=1;r<na-6;++r) {
            const uint64_t ini=k0+r*passo;
            if(ini>=gcap || a[6+r].buffer!=a[6].buffer || inicio(a[6+r])!=row*gcap+ini ||
               !span(c,a[6+r],2,TipoDado::F32,gcap-ini<tg ? gcap-ini:tg))return false;
        }
    }
    const uint64_t n=gcap-k0<tg ? gcap-k0:tg;
    return span(c,a[0],1,TipoDado::BF16,512) && inicio(a[0])==row*512 && elems(c,a[0])==m*512 &&
        pool(c,a[1],1,pagina*128) && !(base(c,a[1])&15u) && controles(c,t,a[2],a[3],m,rr,cols) &&
        inteiro(c,a[4],1,TipoDado::I64,m) && ctl(c,a[4]) && inteiro(c,a[5],1,TipoDado::I32,rr) && ctl(c,a[5]) &&
        span(c,a[6],2,TipoDado::F32,n) && inicio(a[6])==row*gcap+k0 && elems(c,a[6])==m*gcap && distintos(a,7);
}
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
// P3-QSA: o score da faixa (operadores::qsa_pontuar_paralelo com hi=4, di=128, ratio=4, pagina 16) sem as duas
// cargas em série por volta: as páginas físicas da faixa (tabela[(k0+i)/4]) vão para a LDS numa carga por lane, e
// cada sub-grupo de 16 lanes põe P3_SCORE_U chaves em voo (antes 4, cada uma depois da sua página). Mesmo grupo por
// (sub-grupo, volta), mesma aritmética por elemento (produto da 1a dimensão, __fadd_rn das 8, borboleta xor 8,4,2,1
// por somar_f32_isolado, fmaxf por head em ordem, /sqrtf(128)) e mesma escrita scores[row*gcap+k0+i]. A varredura
// (erro 3) já garantiu as páginas da linha dentro do pool. Devolve false (caminho anterior) fora da forma.
constexpr uint32_t P3_SCORE_PAGINAS=160,P3_SCORE_U=8;
__device__ __attribute__((noinline)) bool executar_score_faixa_p3(const ConfigRuntime& c,const AcessoGPU* a,
        uint32_t row,uint32_t k0,uint32_t cnt,uint32_t pagina,uint32_t ratio,const int32_t* tabela,float* saida) {
    const uint32_t primeira=k0/ratio,np=(k0+cnt-1)/ratio-primeira+1;
    // Uniforme no CTA (parâmetros da tarefa e endereço do pool).
    if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || ratio!=4 || pagina!=4 || np>P3_SCORE_PAGINAS ||
       (base(c,a[1])&15u))return false;
    MK_LDS_FOLHA(int32_t,pag,0,P3_SCORE_PAGINAS);
    for(uint32_t q=threadIdx.x;q<np;q+=blockDim.x)pag[q]=tabela[primeira+q];
    const uint32_t l=threadIdx.x%16,sg=threadIdx.x/16;
    const auto* qb=reinterpret_cast<const uint16_t*>(base(c,a[0]))+uint64_t(row)*512;
    float qv[4][8];
#pragma unroll
    for(uint32_t h=0;h<4;++h)
#pragma unroll
        for(uint32_t k=0;k<8;++k)qv[h][k]=__uint_as_float(uint32_t(qb[h*128+l*8+k])<<16);
    const auto* kb=reinterpret_cast<const uint16_t*>(base(c,a[1]));
    __syncthreads();  // páginas da faixa na LDS
    for(uint32_t i0=0;i0<cnt;i0+=8*P3_SCORE_U) {
        operadores::QsaU32x4 kv[P3_SCORE_U];
#pragma unroll
        for(uint32_t u=0;u<P3_SCORE_U;++u) {
            const uint32_t i=i0+u*8+sg;
            kv[u]=operadores::QsaU32x4{0,0,0,0};
            if(i<cnt) {
                // qsa_fisico(tabela,(k0+i)*4,16)/4 = pagina*4 + (k0+i)%4
                const uint32_t g=k0+i;
                const uint64_t fisico=uint64_t(pag[g/ratio-primeira])*ratio+g%ratio;
                kv[u]=*reinterpret_cast<const operadores::QsaU32x4*>(kb+fisico*128+l*8);
            }
        }
#pragma unroll
        for(uint32_t u=0;u<P3_SCORE_U;++u) {
            const uint32_t i=i0+u*8+sg;
            float k8[8];
#pragma unroll
            for(uint32_t w=0;w<4;++w) { k8[2*w]=operadores::qsa_bf16_lo(kv[u][w]);k8[2*w+1]=operadores::qsa_bf16_hi(kv[u][w]); }
            float score=0;
#pragma unroll
            for(uint32_t h=0;h<4;++h) {
                float s=operadores::qsa_dot8_original(qv[h],k8);
#pragma unroll
                for(uint32_t d=8;d;d>>=1)s=operadores::somar_f32_isolado(s,__shfl_xor(s,d,16));
                score+=fmaxf(0.0f,s);
            }
            score/=sqrtf(float(128));
            if(i<cnt && !l)saida[i]=score;
        }
    }
    return true;
}
// P3-QSA (score intercalado): as faixas ativas da tarefa (início < g) num só passe: as páginas de todas as faixas
// vão para a LDS juntas e os grupos (faixa r, índice i) são percorridos em ordem plana f = r*tg + i pelos 8
// sub-grupos, P3_SCORE_U por volta (16k com G=32768: uma faixa de 64 grupos por tarefa, uma volta). Mesmo score por
// grupo que executar_score_faixa_p3; escreve scores[row*gcap + ini_r + i]. false: forma fora da LDS (o chamador
// segue faixa a faixa).
// ESP-QSA2 bit 16 (opt-in MK_QSA_SPLIT_DIRETO&16): score (CORPO 34) com endereço/início dos
// acessos da tabela do poll (ponteiros_lds.h): sem a cadeia acessos -> vínculos e sem a carga de inicio(a[6+r]) por
// grupo no laço do intercalado; instâncias TAB=true/false (mesmos endereços, mesmas cargas de dados e contas).
// L7 (ESP-QSA2 no gfx942): sem a trava CDNA4; o score é o mesmo nos dois alvos.
#define QSC_PV 1
#define QSC_B(k) (TAB ? MK_PV_E(k) : base(c,a[k]))
#define QSC_I(k) (TAB ? MK_PV_I(k) : inicio(a[k]))
#define QSC_ELEMS(k) (TAB ? c.vinculos[MK_PV_B(k)].elementos : elems(c,a[k]))
#define QSC_TPL template<bool TAB>
#define QSC_TARG <TAB>
QSC_TPL __device__ __attribute__((noinline)) bool executar_score_intercalado_p3(const ConfigRuntime& c,const AcessoGPU* a,
        uint32_t na,uint32_t row,uint32_t gcap,uint32_t g,uint32_t tg,uint32_t pagina,uint32_t ratio,
        const int32_t* tabela) {
    // Faixas ativas: as primeiras R (início crescente; a primeira com início >= g encerra, como no laço por faixa).
    uint32_t R=0;
    while(R<na-6 && uint32_t(QSC_I(6+R)-uint64_t(row)*gcap)<g)++R;
    const uint32_t ppr=(tg+ratio-1)/ratio+1;  // páginas por faixa (cobre início não alinhado)
    if(blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || ratio!=4 || pagina!=4 || R*ppr>P3_SCORE_PAGINAS ||
       (QSC_B(1)&15u))return false;
    MK_LDS_FOLHA(int32_t,pag,0,P3_SCORE_PAGINAS);
    for(uint32_t q=threadIdx.x;q<R*ppr;q+=blockDim.x) {
        const uint32_t r=q/ppr,k=q%ppr,ini=uint32_t(QSC_I(6+r)-uint64_t(row)*gcap),
            cnt=g-ini<tg ? g-ini:tg,prim=ini/ratio,np=(ini+cnt-1)/ratio-prim+1;
        if(k<np)pag[q]=tabela[prim+k];
    }
    const uint32_t l=threadIdx.x%16,sg=threadIdx.x/16;
    const auto* qb=reinterpret_cast<const uint16_t*>(QSC_B(0))+uint64_t(row)*512;
    float qv[4][8];
#pragma unroll
    for(uint32_t h=0;h<4;++h)
#pragma unroll
        for(uint32_t k=0;k<8;++k)qv[h][k]=__uint_as_float(uint32_t(qb[h*128+l*8+k])<<16);
    const auto* kb=reinterpret_cast<const uint16_t*>(QSC_B(1));
    float* linha=reinterpret_cast<float*>(QSC_B(6))+uint64_t(row)*gcap;
    __syncthreads();  // páginas na LDS
    const uint32_t total=R*tg;
    for(uint32_t f0=0;f0<total;f0+=8*P3_SCORE_U) {
        operadores::QsaU32x4 kv[P3_SCORE_U];
        uint32_t gg[P3_SCORE_U];
#pragma unroll
        for(uint32_t u=0;u<P3_SCORE_U;++u) {
            const uint32_t f=f0+u*8+sg;
            kv[u]=operadores::QsaU32x4{0,0,0,0};
            gg[u]=0xffffffffu;
            if(f<total) {
                const uint32_t r=f/tg,i=f%tg,ini=uint32_t(QSC_I(6+r)-uint64_t(row)*gcap);
                if(ini+i<g) {
                    // qsa_fisico(tabela,(ini+i)*4,16)/4 = pagina*4 + (ini+i)%4
                    const uint32_t gr=ini+i;
                    const uint64_t fisico=uint64_t(pag[r*ppr+gr/ratio-ini/ratio])*ratio+gr%ratio;
                    kv[u]=*reinterpret_cast<const operadores::QsaU32x4*>(kb+fisico*128+l*8);
                    gg[u]=gr;
                }
            }
        }
#pragma unroll
        for(uint32_t u=0;u<P3_SCORE_U;++u) {
            float k8[8];
#pragma unroll
            for(uint32_t w=0;w<4;++w) { k8[2*w]=operadores::qsa_bf16_lo(kv[u][w]);k8[2*w+1]=operadores::qsa_bf16_hi(kv[u][w]); }
            float score=0;
#pragma unroll
            for(uint32_t h=0;h<4;++h) {
                float s=operadores::qsa_dot8_original(qv[h],k8);
#pragma unroll
                for(uint32_t d=8;d;d>>=1)s=operadores::somar_f32_isolado(s,__shfl_xor(s,d,16));
                score+=fmaxf(0.0f,s);
            }
            score/=sqrtf(float(128));
            if(gg[u]!=0xffffffffu && !l)linha[gg[u]]=score;
        }
    }
    return true;
}
template<bool TAB> __device__ __attribute__((noinline)) void executar_score_tile_pv(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_F(4,1);  // DESPACHO-DIRETO (só medição): entrada do handler QSA
    const auto* a=c.acessos+t.acessos_inicio;
    // Regiao EXTERNA (nenhum caller vivo): bindings locais do score e controle da tarefa.
    MK_LDS_EXTERNA(VinculoGPU,v,0,4);MK_LDS_EXTERNA(AcessoGPU,aa,96,4);
    MK_LDS_EXTERNA_VAR(TarefaGPU,tt,224);MK_LDS_EXTERNA_VAR(ConfigRuntime,cc,352);
    MK_LDS_EXTERNA_VAR(uint32_t,grupos,464);MK_LDS_EXTERNA_VAR(uint32_t,rodar,468);
    MK_LDS_EXTERNA_VAR(uint32_t,ruim,472);MK_LDS_EXTERNA_VAR(int32_t,req_l,476);
    const uint32_t row=t.inicio,ratio=4,pagina=uint32_t(p(c,t,Parametro::PAGINA)),
        largura=uint32_t(p(c,t,Parametro::SELECIONADOS)),gcap=uint32_t(p(c,t,Parametro::GRUPOS)),
        budget=uint32_t(p(c,t,Parametro::BUDGET)),k0=uint32_t(p(c,t,Parametro::K_INICIO)),
        tg=uint32_t(p(c,t,Parametro::K_QUANTIDADE));
    const uint64_t rr=p(c,t,Parametro::PARTES),cols=p(c,t,Parametro::TAMANHO),paginas=QSC_ELEMS(1)/(pagina*128);
    if(!threadIdx.x) {
        // Mesmas condicoes do caller qsa_score_select_corpo antes de executar o score.
        rodar=0;ruim=0;grupos=0;
        const int32_t req=reinterpret_cast<const int32_t*>(QSC_B(3))[row];
        const int64_t pos=reinterpret_cast<const int64_t*>(QSC_B(4))[row];
        req_l=req;
        if(req>=0 && uint64_t(req)<rr && pos>=0) {
            const int32_t len=reinterpret_cast<const int32_t*>(QSC_B(5))[req];
            const uint64_t n=len>0 ? (uint64_t(pos)+1<uint64_t(len) ? uint64_t(pos)+1:uint64_t(len)) : 0;
            if(!(n>131072 || (n+ratio-1)/ratio>cols*pagina)) {
                const uint32_t total=uint32_t(n),g=total/ratio;
                const uint32_t sel=(g<budget/ratio ? g:budget/ratio)*ratio+total%ratio;
                grupos=g;
                rodar=!(g>gcap || sel>largura) && g>budget/ratio && k0<g;
            }
        }
    }
    __syncthreads();
    MK_MARCA_CORPO(0);  // CONTA-PASSO (só perfil-salto 3): controle da linha (thread 0: req, pos, comprimento)
    if(!rodar)return;
    // P3-QSA: mesma varredura (erro 3) com as cargas da lane juntas (native/qsa_latencia_p3.h).
    if(__syncthreads_or(operadores::p3_paginas_ruins(reinterpret_cast<const int32_t*>(QSC_B(2))+
            uint64_t(req_l)*cols,(grupos+pagina-1)/pagina,paginas)))return;
    {
        const int32_t* tabela=reinterpret_cast<const int32_t*>(QSC_B(2))+uint64_t(req_l)*cols;
        const uint32_t g=grupos;
        if(t.acessos_quantidade>7) {
            // Faixas intercaladas (contrato acima): cada faixa com grupos < g, na ordem de r; as de início >= g
            // não são escritas (como as faixas vazias de antes).
            if(executar_score_intercalado_p3 QSC_TARG(c,a,t.acessos_quantidade,row,gcap,g,tg,pagina,ratio,tabela))return;
            for(uint32_t r=0;r<t.acessos_quantidade-6;++r) {
                const uint32_t ini=uint32_t(QSC_I(6+r)-uint64_t(row)*gcap);
                if(ini>=g)break;
                __syncthreads();  // LDS das páginas da faixa anterior consumida
                executar_score_faixa_p3(c,a,row,ini,g-ini<tg ? g-ini:tg,pagina,ratio,tabela,
                                        reinterpret_cast<float*>(QSC_B(6))+QSC_I(6+r));
            }
            return;
        }
        if(executar_score_faixa_p3(c,a,row,k0,g-k0<tg ? g-k0:tg,pagina,ratio,tabela,
                                   reinterpret_cast<float*>(QSC_B(6))+QSC_I(6)))return;
    }
    __syncthreads();  // recusa uniforme: o caminho anterior abaixo monta a config na EXTERNA
    if(!threadIdx.x) {
        const uint32_t cnt=grupos-k0<tg ? grupos-k0:tg;
        v[0]={QSC_B(0)+uint64_t(row)*512*2,512,uint32_t(TipoDado::BF16),1};
        v[1]={QSC_B(1),paginas*pagina*128,uint32_t(TipoDado::BF16),1};
        v[2]={QSC_B(2)+uint64_t(req_l)*cols*4,cols,uint32_t(TipoDado::I32),1};
        v[3]={QSC_B(6)+(QSC_I(6)-k0)*4,gcap,uint32_t(TipoDado::F32),0};  // linha de scores; faixa via aa[3]
        aa[0]={0,1,0,0,512,0,0,0};aa[1]={1,1,0,0,0,0,0,0};aa[2]={2,1,0,0,uint32_t(cols),0,0,0};
        aa[3]={3,2,k0,0,cnt,0,0,0};
        tt={};tt.opcode=uint32_t(Opcode::QSA_PONTUAR);tt.inicio=k0;tt.quantidade=cnt;
        cc=ConfigRuntime{};cc.vinculos=v;cc.acessos=aa;cc.nbuffers=4;
    }
    __syncthreads();
    // Mesma forma do caller (heads 4, D128, ratio 4, pagina comprimida 4*ratio); dtype/alinhamento admitidos.
    operadores::qsa_pontuar_paralelo(cc,tt,aa,4,128,ratio,pagina*ratio);
}
__device__ __forceinline__ void executar_score_tile(const ConfigRuntime& c,const TarefaGPU& t) {
    if(::megakernel::ponteiros_lds::corrente(t)) executar_score_tile_pv<true>(c,t);
    else executar_score_tile_pv<false>(c,t);
}
#endif
