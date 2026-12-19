// U6: saida do target e controle MTP greedy na lista composta (CORPO 60..69).
// Incluido por operacoes.h depois do bloco GDN composto (reutiliza gdn_span,
// gdn_i32, gdn_bf16, gdn_rne) e de saida_modelo.h (executar_saida).
//
// Regras (DEF-A4): cada corpo e pedido por Parametro::CORPO com contrato de
// forma/bindings relocaveis (ids vindos dos acessos, nunca de c.nbuffers nem
// das posicoes 0..2); corpo pedido sem contrato e DESCRITOR_INVALIDO, nunca o
// generico. Faixa reservada desta frente: 60..69 (U3b 13-19, U4 20-39, U5 40-59).
//
//  60 EMBEDDING      ids I32/I64 -> linha BF16 do peso, repetida HC vezes (copia de bits).
//  61 GEMM           lm_head BF16 248320x2560, mesmas cadeias MFMA do HEAD aprovado
//                    (LSU2 M1-8/12/16, pack8 M20-32), publicacao BF16 RNE (Tensor.copy_ fundido).
//  62 ARGMAX_PARCIAL logits BF16, tile 256, ordem do topk_select AITER (NaN vence, tie menor id).
//  63 ARGMAX         reducao final dos parciais, saida I32 ou I64, diagnostico nao-finito por linha.
//  64 COPIAR         verificacao MTP greedy: aceites/tokens/bonus por request (I32).
//  65 COPIAR         selecao do hidden HC na posicao aceita (draft FIRST), copia de bits BF16 ou, no a16
//                    (PORTE-395 DRAFT-M4), do residuo HC F32.
//  66 SOMAR          fusao draft: fc_hidden(M,4,2560)+fc_embedding(M,1,2560), F32 -> BF16 RNE.
// Corpos sem matematica nova (60, 62, 63, 64, 65) sao copias/selecoes de bits;
// 61 e 66 usam a mesma cadeia/arredondamento ja aprovados nos owners separados.
// CABECA-PODADA-DRAFT (gfx1151): 61 nas PARTES faixas 448/384 da cópia compacta de N linhas (u6_podada_faixa, N na
// tabela u6_podada_partes) e 63 com PARTES parciais; a conta por linha é a do P4 W8A16 (saida_w8a16.h).
//
// @package megakernel.native.gfx1151
// @llmdoc Contratos e corpos U6 do device; o espelho HOST de cada contrato fica em saida_composta_host.h e o
//   despacho dos corpos em saida_despacho_corpos.inc (mesma escolha por CORPO, opcode e forma).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395 F4: no gfx1151 o P4 tem MK_P4_FAIXAS_POR_CTA faixas por CTA do grid base (faixas_p4.h), para a
//   escala/cota da faixa caber na FOLHA da LDS da união; as MFMA dos corpos são stubs da F3 (stubs_f3.h).
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "faixas_p4.h"  // PORTE-395 F4: faixas do P4 no gfx1151
#include "dimensoes_modelo.h"
constexpr uint64_t U6_VOCAB=dimensoes_modelo::VOCABULARIO,U6_HIDDEN=dimensoes_modelo::OCULTO,U6_TILE_ARGMAX=256;
// Publicação BF16 dos logits/FC: c10 RNE com NaN canônico (gdn_rne).
#define U6_RNE(x) gdn_rne(x)
__device__ bool u6_m_admitido(uint64_t m) {
    // Dominio do HEAD composto: TOKENS_HC_U2 (M=B*T, B1-8, T1/T4).
    return (m>=1 && m<=8) || m==12 || m==16 || m==20 || m==24 || m==28 || m==32;
}
__device__ bool u6_inteiro(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,uint64_t n) {
    return gdn_span(c,a,modo,TipoDado::I32,n) || gdn_span(c,a,modo,TipoDado::I64,n);
}
__device__ int64_t u6_ler_inteiro(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i) {
    const auto b=c.vinculos[a.buffer];
    return b.dtype==uint32_t(TipoDado::I64) ? reinterpret_cast<const int64_t*>(b.endereco)[inicio(a)+i]
                                            : int64_t(reinterpret_cast<const int32_t*>(b.endereco)[inicio(a)+i]);
}
__device__ void u6_gravar_inteiro(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i,int64_t v) {
    const auto b=c.vinculos[a.buffer];
    if(b.dtype==uint32_t(TipoDado::I64)) reinterpret_cast<int64_t*>(b.endereco)[inicio(a)+i]=v;
    else reinterpret_cast<int32_t*>(b.endereco)[inicio(a)+i]=int32_t(v);
}
/**
 * Descritor da forma INT8 por linha do CORPO 60 (embedding do regime a16), sem a conferência do id.
 *
 * @param c configuração do runtime
 * @param t tarefa (uma por linha r = requisicao)
 * @return bool forma e bindings conferem
 * @llmdoc PORTE-395 DEVICE-SERVE. Acessos (4): a0 id I32/I64 (LER, 1); a1 peso INT8 por linha (binding FP8 = largura
 *   1) readonly VOCAB·H inteiro, alinhado a 16 B; a2 escala F32 readonly [VOCAB] inteira; a3 resíduo HC F32
 *   (r·HC·H, HC·H) num binding M·HC·H alinhado a 16 B. A forma BF16 (3 acessos) segue em contrato_embedding_u6. O id
 *   é conferido antes do corpo (p2_embedding_u6_vivo) ou em contrato_embedding_u6. M admite 1..64: cada tarefa
 *   continua independente, com uma única linha; o embedding BF16 permanece limitado a 32.
 */
__device__ bool embedding_int8_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),h=parametro(c,t,Parametro::HIDDEN),
        hc=parametro(c,t,Parametro::HC),vocab=parametro(c,t,Parametro::VOCAB);
    if(t.opcode!=uint32_t(Opcode::EMBEDDING) || t.acessos_quantidade!=4 || h!=U6_HIDDEN ||
       (hc!=1 && hc!=dimensoes_modelo::HC_RAMOS) || vocab!=U6_VOCAB || !m || m>64 || t.requisicao<0 || uint64_t(t.requisicao)>=m)return false;
    const uint64_t r=uint64_t(t.requisicao);
    if(!u6_inteiro(c,a[0],1,1) ||
       !gdn_span(c,a[1],1,TipoDado::FP8,vocab*h) || inicio(a[1]) || c.vinculos[a[1].buffer].imutavel!=1 ||
       c.vinculos[a[1].buffer].elementos!=vocab*h || (c.vinculos[a[1].buffer].endereco&15u) ||
       !gdn_span(c,a[2],1,TipoDado::F32,vocab) || inicio(a[2]) || c.vinculos[a[2].buffer].imutavel!=1 ||
       c.vinculos[a[2].buffer].elementos!=vocab ||
       !gdn_span(c,a[3],2,TipoDado::F32,hc*h) || inicio(a[3])!=r*hc*h ||
       c.vinculos[a[3].buffer].elementos!=m*hc*h || (c.vinculos[a[3].buffer].endereco&15u))return false;
    const auto y=c.vinculos[a[3].buffer];
    const uint64_t yb=y.elementos*4;
    for(uint32_t i=0;i<3;++i) {  // sem alias físico entre o resíduo e id/peso/escala (bindings relocáveis)
        const auto b=c.vinculos[a[i].buffer];
        const uint64_t bb=b.elementos*(i==1 ? 1 : (b.dtype==uint32_t(TipoDado::I64) ? 8 : 4));
        if(a[i].buffer==a[3].buffer || (y.endereco<b.endereco+bb && b.endereco<y.endereco+yb))return false;
    }
    return true;
}
/**
 * Embedding INT8 por linha (regime a16): x[r][k][d] = BF16 RNE(q[id][d]·s[id]) em FP32, nos HC ramos.
 *
 * @param c configuração do runtime
 * @param t tarefa (embedding_int8_descritor; id já conferido)
 * @return void
 * @llmdoc A conta é a da referência F5 a16: desquantizar_int8_por_canal (q.float() × escala, um produto FP32 RN, sem
 *   FMA possível) seguido do arredondar_bf16 da ReferenciaA16.embedding (RNE do PyTorch = gdn_rne nos finitos), e a
 *   linha repetida nos HC ramos do resíduo F32 [M][HC][H] (expand do decode). Bits exatos, não só tolerância. Cada
 *   thread lê 4 bytes do peso por vez (char4) e grava float4: 640 grupos, 5 por thread com blockDim 128.
 */
__device__ __noinline__ void executar_embedding_int8(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t h=uint32_t(U6_HIDDEN),hc=uint32_t(parametro(c,t,Parametro::HC));
    const uint64_t id=uint64_t(u6_ler_inteiro(c,a[0],0));
    const char4* w=reinterpret_cast<const char4*>(reinterpret_cast<const int8_t*>(c.vinculos[a[1].buffer].endereco)+
                                                  id*h);
    const float s=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)[id];
    float4* y=reinterpret_cast<float4*>(saida_float(c,a[3]));
    auto valor=[s](signed char q){return __uint_as_float(uint32_t(gdn_rne(__fmul_rn(float(q),s)))<<16);};
    #pragma unroll 1
    for(uint32_t g=threadIdx.x;g<h/4;g+=blockDim.x) {
        const char4 q=w[g];
        const float4 v=make_float4(valor(q.x),valor(q.y),valor(q.z),valor(q.w));
        for(uint32_t k=0;k<hc;++k)y[k*(h/4)+g]=v;
    }
}
// CORPO 60 (EMBEDDING): uma tarefa por linha r. a0 id (I32/I64, LER r..r+1),
// a1 peso BF16 readonly VOCABxH inteiro, a2 saida BF16 (r*HC*H, HC*H).
// O id e validado antes do corpo (o produtor ja concluiu): fora de [0,VOCAB) e
// DESCRITOR_INVALIDO, como o F.embedding Original recusaria.
// PORTE-395 DEVICE-SERVE: com 4 acessos é a forma INT8 por linha (embedding_int8_descritor).
__device__ bool contrato_embedding_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),h=parametro(c,t,Parametro::HIDDEN),
        hc=parametro(c,t,Parametro::HC),vocab=parametro(c,t,Parametro::VOCAB);
    if(t.acessos_quantidade==4) {
        if(!embedding_int8_descritor(c,t))return false;
        const int64_t id=u6_ler_inteiro(c,a[0],0);
        return id>=0 && uint64_t(id)<vocab;
    }
    if(t.opcode!=uint32_t(Opcode::EMBEDDING) || t.acessos_quantidade!=3 || h!=U6_HIDDEN ||
       (hc!=1 && hc!=dimensoes_modelo::HC_RAMOS) || vocab!=U6_VOCAB || !m || m>32 || t.requisicao<0 || uint64_t(t.requisicao)>=m)return false;
    const uint64_t r=uint64_t(t.requisicao);
    if(!u6_inteiro(c,a[0],1,1) || !gdn_span(c,a[1],1,TipoDado::BF16,vocab*h) || inicio(a[1]) ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=vocab*h ||
       !gdn_span(c,a[2],2,TipoDado::BF16,hc*h) || inicio(a[2])!=r*hc*h ||
       c.vinculos[a[2].buffer].elementos!=m*hc*h || a[2].buffer==a[1].buffer)return false;
    const int64_t id=u6_ler_inteiro(c,a[0],0);
    return id>=0 && uint64_t(id)<vocab;
}
__device__ void executar_embedding_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.acessos_quantidade==4) {executar_embedding_int8(c,t);return;}  // PORTE-395 DEVICE-SERVE: INT8 por linha
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t h=U6_HIDDEN,hc=parametro(c,t,Parametro::HC);
    const uint64_t id=uint64_t(u6_ler_inteiro(c,a[0],0));
    const auto* w=reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+id*h;
    uint16_t* y=gdn_bf16(c,a[2]);
    // F.embedding + Tensor.repeat(1,HC): copia de bits, sem conversao.
    // P3-CAMADA0 (opt-in --p3c0-embedding): a linha (2560 BF16 = 320 grupos de 16 bytes) é lida uma vez, com todas
    // as cargas em voo antes das HC cópias de 16 bytes (antes: carga e escrita de 2 bytes em série por elemento).
    // Mesmos bits (cópia). Base da linha id*5120 e saída r*HC*5120 bytes: múltiplos de 16 sobre bindings alinhados.
    if((reinterpret_cast<uint64_t>(w)|reinterpret_cast<uint64_t>(y))%16==0) {
        constexpr uint32_t GRUPOS=U6_HIDDEN*2/16,POR_THREAD=(GRUPOS+63)/64;
        uint4 v[POR_THREAD];
#pragma unroll
        for(uint32_t j=0;j<POR_THREAD;++j) {
            const uint32_t g=threadIdx.x+j*blockDim.x;
            if(g<GRUPOS)v[j]=reinterpret_cast<const uint4*>(w)[g];
        }
        for(uint64_t k=0;k<hc;++k) {
#pragma unroll
            for(uint32_t j=0;j<POR_THREAD;++j) {
                const uint32_t g=threadIdx.x+j*blockDim.x;
                if(g<GRUPOS)reinterpret_cast<uint4*>(y+k*h)[g]=v[j];
            }
        }
        if(blockDim.x>=64)return;
    }
    for(uint64_t i=threadIdx.x;i<hc*h;i+=blockDim.x)y[i]=w[i%h];
}
// CORPO 61 (GEMM lm_head): uma tarefa por tile de 16 colunas cobrindo as M
// linhas (mesma estrutura do grafo_saida aprovado). a0 x BF16 Mx2560 inteiro,
// a1 peso BF16 readonly (span do tile col*K..+16K; base = binding), a2..a2+M-1
// logits BF16 linha r em r*N+col. Cadeias por M identicas ao HEAD aprovado.
__device__ bool contrato_head_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    if(t.opcode!=uint32_t(Opcode::GEMM) || n!=U6_VOCAB || k!=U6_HIDDEN || !u6_m_admitido(m) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || t.quantidade!=16 || t.inicio%16 ||
       t.inicio>n-16 || t.acessos_quantidade!=2+m || blockDim.x<64)return false;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       !gdn_span(c,a[1],1,TipoDado::BF16,16*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k)return false;
    for(uint64_t r=0;r<m;++r) {
        const auto o=a[2+r];
        if(o.buffer!=a[2].buffer || !gdn_span(c,o,2,TipoDado::BF16,16) || inicio(o)!=r*n+t.inicio)return false;
    }
    const auto y=c.vinculos[a[2].buffer],x=c.vinculos[a[0].buffer],w=c.vinculos[a[1].buffer];
    if(y.elementos!=m*n || a[2].buffer==a[0].buffer || a[2].buffer==a[1].buffer)return false;
    // Sem alias fisico entre logits e x/peso (bindings relocaveis podem colidir).
    const uint64_t yb=y.elementos*2;
    return !(y.endereco<x.endereco+x.elementos*2 && x.endereco<y.endereco+yb) &&
           !(y.endereco<w.endereco+w.elementos*2 && w.endereco<y.endereco+yb);
}
__device__ void executar_head_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
#include "argmax_chave.h"  // u6_chave/u6_melhor (ordem do topk_select Original; harness C2 modo 8)
// CORPO 62 (ARGMAX_PARCIAL): mesmos acessos do Decode.argmax (3 por linha:
// logits BF16 LER r*N+inicio, valor F32 GRAVAR 1, indice I64 GRAVAR 1). Publica
// o valor F32 lido (largura exata do BF16) do vencedor do tile pela chave acima.
__device__ bool contrato_argmax_parcial_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N);
    if(t.opcode!=uint32_t(Opcode::ARGMAX_PARCIAL) || !u6_m_admitido(m) || n!=U6_VOCAB ||
       t.inicio%U6_TILE_ARGMAX || t.inicio>=n || t.quantidade!=(n-t.inicio<U6_TILE_ARGMAX?n-t.inicio:U6_TILE_ARGMAX) ||
       t.acessos_quantidade!=3*m)return false;
    const uint64_t partes=(n+U6_TILE_ARGMAX-1)/U6_TILE_ARGMAX,tile=t.inicio/U6_TILE_ARGMAX;
    for(uint64_t r=0;r<m;++r) {
        if(a[3*r].buffer!=a[0].buffer || a[3*r+1].buffer!=a[1].buffer || a[3*r+2].buffer!=a[2].buffer ||
           !gdn_span(c,a[3*r],1,TipoDado::BF16,t.quantidade) || inicio(a[3*r])!=r*n+t.inicio ||
           !gdn_span(c,a[3*r+1],2,TipoDado::F32,1) || inicio(a[3*r+1])!=r*partes+tile ||
           !gdn_span(c,a[3*r+2],2,TipoDado::I64,1) || inicio(a[3*r+2])!=r*partes+tile)return false;
    }
    return c.vinculos[a[0].buffer].elementos==m*n && c.vinculos[a[1].buffer].elementos==m*partes &&
        c.vinculos[a[2].buffer].elementos==m*partes;
}
__device__ void executar_argmax_parcial_u6(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M)),lane=threadIdx.x%32,wave=threadIdx.x/32;
    for(uint32_t r=wave;r<m;r+=blockDim.x/32) {
        int32_t chave=INT32_MIN;uint32_t indice=UINT32_MAX;float valor=-INFINITY;
        for(uint32_t j=lane;j<t.quantidade;j+=32) {
            const float x=ler_float(c,a[3*r],j);const int32_t k=u6_chave(x);
            if(u6_melhor(k,t.inicio+j,chave,indice)){chave=k;indice=t.inicio+j;valor=x;}
        }
        for(uint32_t d=16;d;d/=2) {
            const int32_t ok=__shfl_down(chave,d,32);const uint32_t oi=__shfl_down(indice,d,32);
            const float ov=__shfl_down(valor,d,32);
            if(lane+d<32 && u6_melhor(ok,oi,chave,indice)){chave=ok;indice=oi;valor=ov;}
        }
        if(!lane) {
            saida_float(c,a[3*r+1])[0]=valor;
            reinterpret_cast<int64_t*>(c.vinculos[a[3*r+2].buffer].endereco)[inicio(a[3*r+2])]=indice;
        }
    }
#else
    (void)c;(void)t;
#endif
}
// CORPO 63 (ARGMAX final): a0 valores F32 (M*PARTES), a1 indices I64 (M*PARTES),
// a2 greedy I32 ou I64 (M, em k*M), a3 diagnostico I32 (M): classe do valor
// vencedor (0 finito, 1 NaN, 2 +inf, 3 -inf). O diagnostico e so contador: o
// greedy publicado e o do Original em todos os casos, sem abortar o forward.
// P4-CABECA-DRAFT: unidades de 64 colunas repartidas por MK_ALVO_GRID_BASE.
// gfx942: 232 x 448 + 376 x 384 (layout original, 608 faixas); gfx950: 296 x 512 + 216 x 448
// (512 faixas). O argmax compara (chave, -id), ordem total independente da partição.
// gfx1151 (PORTE-395 F4): 40 x 8 = 320 faixas, 40 x 832 + 280 x 768 (faixas_p4.h: a faixa de 6272 colunas do grid
// 40 não cabe na FOLHA da LDS da união).
constexpr uint64_t U6_P4_PARTES=MK_ALVO_GRID_BASE*MK_P4_FAIXAS_POR_CTA,U6_P4_UNIDADES=U6_VOCAB/64,
                   U6_P4_Q=U6_P4_UNIDADES/U6_P4_PARTES,
                   U6_P4_R=U6_P4_UNIDADES%U6_P4_PARTES,U6_P4_LARGA=64*(U6_P4_Q+1),U6_P4_ESTREITA=64*U6_P4_Q,
                   U6_P4_CORTE=U6_P4_R*U6_P4_LARGA;
static_assert(U6_VOCAB%64==0 && U6_P4_PARTES==320 && U6_P4_LARGA==832 && U6_P4_ESTREITA==768 &&
              U6_P4_LARGA!=U6_P4_ESTREITA && U6_P4_ESTREITA!=U6_TILE_ARGMAX &&
              U6_P4_CORTE+(U6_P4_PARTES-U6_P4_R)*U6_P4_ESTREITA==U6_VOCAB,
              "P4-CABECA-DRAFT: faixas contíguas do alvo e distintas do tile de 256");
// Faixa P4 de (inicio, quantidade): devolve o índice da faixa ou false fora do layout.
__device__ bool u6_p4_faixa(uint64_t inicio,uint64_t quantidade,uint64_t& tile) {
    if(inicio<U6_P4_CORTE) {
        if(quantidade!=U6_P4_LARGA || inicio%U6_P4_LARGA)return false;
        tile=inicio/U6_P4_LARGA;return true;
    }
    const uint64_t d=inicio-U6_P4_CORTE;
    if(quantidade!=U6_P4_ESTREITA || d%U6_P4_ESTREITA)return false;
    tile=U6_P4_R+d/U6_P4_ESTREITA;
    return tile<U6_P4_PARTES;
}
// CABECA-PODADA-DRAFT (gfx1151): cabeça do draft numa cópia compacta de N linhas da lm_head (mapa I32 local -> ID
// original, crescente dentro de cada faixa), em PARTES faixas de 64·k colunas com k = 7 nas R primeiras e 6 nas
// demais (448/384 colunas: a carga por tarefa é a mesma em todo N). O CORPO 61 dessas faixas escreve no índice
// parcial o ID original (mapa[local]); o ARGMAX final lê PARTES parciais. Formas admitidas (N, PARTES):
// (32768, 80) V2 e PHP, (36992, 91) V2 + cauda guiada pelo texto de 4224 linhas a partir da coluna 32768 (borda de
// faixa), (49152, 120) e (65536, 160) V2 estendida, (69760, 171) V2 estendida de 65536 + cauda guiada pelo texto de
// 4224 linhas a partir da coluna 65536 (borda de faixa). Larguras distintas das do P4 (832/768) e do tile de 256: a
// forma da tarefa escolhe o contrato sem ler parâmetro.
constexpr uint64_t U6_PODADA_LARGA=448,U6_PODADA_ESTREITA=384;
/**
 * PARTES da cabeça podada de N colunas (tabela fechada das formas admitidas).
 *
 * @param n colunas da cópia compacta (Parametro::N da tarefa)
 * @return uint64_t PARTES, ou 0 se N não é forma da cabeça podada
 * @llmdoc Espelho HOST em saida_composta_host.h (podada_partes); o static_assert abaixo prende o leiaute 448/384.
 *   constexpr sem anotação: no HIP-Clang vale no device e no host (static_assert), e no harness CPU é C++ puro.
 */
constexpr uint64_t u6_podada_partes(uint64_t n) {
    return n==32768 ? 80 : n==36992 ? 91 : n==49152 ? 120 : n==65536 ? 160 : n==69760 ? 171 : 0;
}
/**
 * Faixas largas (448 colunas) da cabeça podada de N colunas: R = N/64 − 6·PARTES.
 *
 * @param n colunas (forma admitida)
 * @return uint64_t R
 */
constexpr uint64_t u6_podada_largas(uint64_t n) { return n/64-6*u6_podada_partes(n); }
/**
 * Confere em compilação o leiaute de uma forma: 0 < R < PARTES e R·448 + (PARTES − R)·384 = N.
 *
 * @param n colunas
 * @return bool
 */
constexpr bool u6_podada_leiaute(uint64_t n) {
    return u6_podada_partes(n) && n%64==0 && u6_podada_largas(n)<u6_podada_partes(n) &&
           u6_podada_largas(n)*U6_PODADA_LARGA+(u6_podada_partes(n)-u6_podada_largas(n))*U6_PODADA_ESTREITA==n;
}
static_assert(u6_podada_leiaute(32768) && u6_podada_leiaute(36992) && u6_podada_leiaute(49152) &&
              u6_podada_leiaute(65536) && u6_podada_leiaute(69760) && u6_podada_largas(32768)==32 &&
              u6_podada_largas(36992)==32 && (32768-u6_podada_largas(36992)*U6_PODADA_LARGA)%U6_PODADA_ESTREITA==0 &&
              u6_podada_largas(69760)==64 && (65536-u6_podada_largas(69760)*U6_PODADA_LARGA)%U6_PODADA_ESTREITA==0 &&
              U6_PODADA_LARGA!=U6_P4_LARGA && U6_PODADA_LARGA!=U6_P4_ESTREITA && U6_PODADA_ESTREITA!=U6_P4_LARGA &&
              U6_PODADA_ESTREITA!=U6_P4_ESTREITA && U6_PODADA_LARGA!=U6_TILE_ARGMAX && U6_PODADA_ESTREITA!=U6_TILE_ARGMAX,
              "CABECA-PODADA-DRAFT: faixas 448/384 contíguas, a 36992 com borda em 32768 e a 69760 com borda em 65536, "
              "larguras distintas do P4 e do tile");
/**
 * Faixa da cabeça podada de (inicio, quantidade), no espaço compacto de N colunas.
 *
 * @param n colunas da cópia compacta (forma admitida por u6_podada_partes)
 * @param inicio primeira coluna compacta
 * @param quantidade colunas
 * @param tile recebe o índice da faixa (0..PARTES−1)
 * @return bool false fora do leiaute R x 448 + (PARTES − R) x 384 ou N fora da tabela
 * @llmdoc Espelho de u6_p4_faixa para a cópia compacta; saida_composta_host.h tem o espelho HOST.
 */
__device__ bool u6_podada_faixa(uint64_t n,uint64_t inicio,uint64_t quantidade,uint64_t& tile) {
    const uint64_t partes=u6_podada_partes(n),r=u6_podada_largas(n),corte=r*U6_PODADA_LARGA;
    if(!partes)return false;
    if(inicio<corte) {
        if(quantidade!=U6_PODADA_LARGA || inicio%U6_PODADA_LARGA)return false;
        tile=inicio/U6_PODADA_LARGA;return true;
    }
    const uint64_t d=inicio-corte;
    if(quantidade!=U6_PODADA_ESTREITA || d%U6_PODADA_ESTREITA)return false;
    tile=r+d/U6_PODADA_ESTREITA;
    return tile<partes;
}
#define U6_VR_FORMA(q) false
__device__ bool contrato_argmax_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),partes=parametro(c,t,Parametro::PARTES);
    return t.opcode==uint32_t(Opcode::ARGMAX) && t.acessos_quantidade==4 && u6_m_admitido(m) &&
        ((n==U6_VOCAB && (partes==(n+U6_TILE_ARGMAX-1)/U6_TILE_ARGMAX || partes==U6_P4_PARTES)) ||  // P4: grid de 608/512 faixas
         (u6_podada_partes(n) && partes==u6_podada_partes(n) && m==1)) &&  // CABECA-PODADA-DRAFT: parciais já com o ID original
        gdn_span(c,a[0],1,TipoDado::F32,m*partes) && !inicio(a[0]) &&
        gdn_span(c,a[1],1,TipoDado::I64,m*partes) && !inicio(a[1]) && u6_inteiro(c,a[2],2,m) && inicio(a[2])%m==0 &&
        c.vinculos[a[2].buffer].elementos%m==0 &&  // linha k de draft_token_ids [passos,B]
        gdn_span(c,a[3],2,TipoDado::I32,m) && !inicio(a[3]) && c.vinculos[a[3].buffer].elementos==m &&
        a[3].buffer!=a[2].buffer;
}
__device__ uint32_t u6_classe(float x) {
    return isnan(x) ? 1u : x==INFINITY ? 2u : x==-INFINITY ? 3u : 0u;
}
__device__ void executar_argmax_u6(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M)),partes=uint32_t(parametro(c,t,Parametro::PARTES));
    const uint32_t lane=threadIdx.x%32,wave=threadIdx.x/32;
    const auto* ids=reinterpret_cast<const int64_t*>(c.vinculos[a[1].buffer].endereco);
    for(uint32_t r=wave;r<m;r+=blockDim.x/32) {
        int32_t chave=INT32_MIN;uint32_t indice=UINT32_MAX;float valor=-INFINITY;
        for(uint32_t j=lane;j<partes;j+=32) {
            const float x=ler_float(c,a[0],uint64_t(r)*partes+j);
            const uint32_t id=uint32_t(ids[uint64_t(r)*partes+j]);const int32_t k=u6_chave(x);
            if(u6_melhor(k,id,chave,indice)){chave=k;indice=id;valor=x;}
        }
        for(uint32_t d=16;d;d/=2) {
            const int32_t ok=__shfl_down(chave,d,32);const uint32_t oi=__shfl_down(indice,d,32);
            const float ov=__shfl_down(valor,d,32);
            if(lane+d<32 && u6_melhor(ok,oi,chave,indice)){chave=ok;indice=oi;valor=ov;}
        }
        if(!lane) {
            u6_gravar_inteiro(c,a[2],r,int64_t(indice));
            reinterpret_cast<int32_t*>(c.vinculos[a[3].buffer].endereco)[r]=int32_t(u6_classe(valor));
        }
    }
#else
    (void)c;(void)t;
#endif
}
// F2-HEAD-RAPIDO: CORPO 61 em faixas de 256 colunas (= tile do CORPO 62), todas as
// M<=16 linhas (cadeia LSU2), com o argmax parcial fundido. Seleção pela FORMA da tarefa (quantidade 256);
// a de 16 colunas continua no corpo literal acima. Mesma conta por elemento de gemm_bf16_tile_head_lsu2:
// acc0 = k em [kb,kb+64) e acc1 = [kb+64,kb+128) de cada bloco K128, MFMA 16x16x16 BF16 na ordem kb->passo
// dentro da cadeia, passo s com k = kb+64c+32(s/2)+4(s%2)+8(lane/16)+e, soma F32 acc0+acc1 e publicação
// gdn_rne; e a mesma chave/desempate do CORPO 62 (u6_chave/u6_melhor, ordem total: qualquer árvore dá o
// mesmo vencedor). Muda só quem executa e como carrega:
//  - uma carga de 8 BF16 contíguos (16 bytes) por cadeia e meio bloco h: os passos 2h e 2h+1 recebem as
//    metades baixa/alta (os mesmos valores nos mesmos registradores das MFMA);
//  - 16 subtiles de 16 colunas nas duas waves (wave w: w, w+2, ...), dois por vez com a carga de x
//    compartilhada; o peso de cada coluna é lido uma vez por passo;
//  - argmax por linha: nas lanes, entre as 16 colunas (shfl) e entre as waves (LDS FOLHA), gravando o mesmo
//    (valor F32 do BF16 publicado, coluna) que o CORPO 62 gravaria para o tile.
// Acessos: a0 x BF16 Mx2560 inteiro, a1 peso readonly (span da faixa), e por linha r: a[2+3r] logits BF16
// (r*N+inicio, 256), a[3+3r] valor F32 (r*PARTES+tile, 1), a[4+3r] indice I64 (r*PARTES+tile, 1).
// Fora do alinhamento de 16 bytes cai, subtile a subtile, na cadeia literal gemm_bf16_tile_head_lsu2.
constexpr uint64_t U6_FAIXA_HEAD=256;
static_assert(U6_FAIXA_HEAD==U6_TILE_ARGMAX && U6_VOCAB%U6_FAIXA_HEAD==0 && U6_HIDDEN%128==0,
              "Faixa do HEAD = tile do argmax parcial, sem cauda");
__device__ bool u6_m_faixa(uint64_t m) {return (m>=1 && m<=8) || m==12 || m==16;}  // LSU2, um bloco de 16 linhas
__device__ bool contrato_head_faixa_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    // Só a faixa de 256 colunas: o despacho (saida_despacho_corpos.inc e validar_saida_composta) manda as faixas P4
    // (832/768 colunas) para a cabeça W8A16 (saida_w8a16.h) antes de chegar aqui, e U6_VR_FORMA é falso no gfx1151.
    const uint64_t largura=U6_FAIXA_HEAD,partes=n/U6_FAIXA_HEAD,tile=t.inicio/U6_FAIXA_HEAD;
    if(t.opcode!=uint32_t(Opcode::GEMM) || n!=U6_VOCAB || k!=U6_HIDDEN || !u6_m_faixa(m) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || t.quantidade!=U6_FAIXA_HEAD || t.inicio%U6_FAIXA_HEAD ||
       t.inicio>n-largura || t.acessos_quantidade!=2+3*m || blockDim.x!=128)return false;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       !gdn_span(c,a[1],1,TipoDado::BF16,largura*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k)return false;
    for(uint64_t r=0;r<m;++r) {
        const auto *o=a+2+3*r;
        if(o[0].buffer!=a[2].buffer || o[1].buffer!=a[3].buffer || o[2].buffer!=a[4].buffer ||
           !gdn_span(c,o[0],2,TipoDado::BF16,largura) || inicio(o[0])!=r*n+t.inicio ||
           !gdn_span(c,o[1],2,TipoDado::F32,1) || inicio(o[1])!=r*partes+tile ||
           !gdn_span(c,o[2],2,TipoDado::I64,1) || inicio(o[2])!=r*partes+tile)return false;
    }
    const auto y=c.vinculos[a[2].buffer],x=c.vinculos[a[0].buffer],w=c.vinculos[a[1].buffer];
    if(y.elementos!=m*n || c.vinculos[a[3].buffer].elementos!=m*partes || c.vinculos[a[4].buffer].elementos!=m*partes)
        return false;
    const uint32_t ids[5]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer};
    for(uint32_t i=0;i<5;++i)for(uint32_t j=i+1;j<5;++j)if(ids[i]==ids[j])return false;
    // Sem alias físico entre logits e x/peso (bindings relocáveis podem colidir), como no corpo literal.
    const uint64_t yb=y.elementos*2;
    return !(y.endereco<x.endereco+x.elementos*2 && x.endereco<y.endereco+yb) &&
           !(y.endereco<w.endereco+w.elementos*2 && w.endereco<y.endereco+yb);
}
__device__ __noinline__ void executar_head_faixa_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// P4-CABECA-DRAFT: ARGMAX final CORPO 63 com a CTA inteira por linha. O literal acima
// usa 32 lanes por linha (uma por linha com M<=4), e cada lane percorre ~PARTES/32 parciais com uma carga por volta;
// aqui as 128 threads leem até 8 parciais cada com as cargas emitidas juntas, reduzem na wave (shfl; no gfx1151 as 4
// waves de 32, PORTE-395 INTEG) e entre as
// waves (LDS FOLHA). Mesma chave/desempate u6_melhor (ordem total): mesmo vencedor, mesmo valor, mesma classe.
__device__ __noinline__ void executar_argmax_u6_p4(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M)),partes=uint32_t(parametro(c,t,Parametro::PARTES));
    const uint32_t tid=threadIdx.x,nt=blockDim.x,lane=tid%32,wave=tid/32;  // PORTE-395 INTEG: waves de 32
    const auto* val=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco);  // contrato: F32, início 0
    const auto* ids=reinterpret_cast<const int64_t*>(c.vinculos[a[1].buffer].endereco);
    MK_LDS_FOLHA(int32_t,lds_chave,0,16);
    MK_LDS_FOLHA(uint32_t,lds_indice,64,16);
    MK_LDS_FOLHA(float,lds_valor,128,16);
    constexpr uint32_t R=8;
    for(uint32_t r=0;r<m;++r) {
        int32_t chave=INT32_MIN;uint32_t indice=UINT32_MAX;float valor=-INFINITY;
        for(uint32_t j0=0;j0<partes;j0+=R*nt) {
            float x[R];uint32_t id[R];
            #pragma unroll
            for(uint32_t i=0;i<R;++i) {
                const uint32_t j=j0+tid+i*nt;
                x[i]=j<partes ? val[uint64_t(r)*partes+j] : -INFINITY;
                id[i]=j<partes ? uint32_t(ids[uint64_t(r)*partes+j]) : UINT32_MAX;
            }
            #pragma unroll
            for(uint32_t i=0;i<R;++i) {
                if(j0+tid+i*nt>=partes)continue;
                const int32_t k=u6_chave(x[i]);
                if(u6_melhor(k,id[i],chave,indice)){chave=k;indice=id[i];valor=x[i];}
            }
        }
        for(uint32_t d=16;d;d/=2) {
            const int32_t ok=__shfl_down(chave,d,32);const uint32_t oi=__shfl_down(indice,d,32);
            const float ov=__shfl_down(valor,d,32);
            if(lane+d<32 && u6_melhor(ok,oi,chave,indice)){chave=ok;indice=oi;valor=ov;}
        }
        if(!lane){lds_chave[wave]=chave;lds_indice[wave]=indice;lds_valor[wave]=valor;}
        __syncthreads();
        if(!tid) {
            for(uint32_t w=1;w<nt/32;++w)
                if(u6_melhor(lds_chave[w],lds_indice[w],chave,indice)){chave=lds_chave[w];indice=lds_indice[w];valor=lds_valor[w];}
            u6_gravar_inteiro(c,a[2],r,int64_t(indice));
            reinterpret_cast<int32_t*>(c.vinculos[a[3].buffer].endereco)[r]=int32_t(u6_classe(valor));
        }
        __syncthreads();  // LDS FOLHA reutilizável pela linha seguinte e pela próxima tarefa da CTA
    }
#else
    (void)c;(void)t;
#endif
}
#include "saida_w8a16.h"  // PORTE-395 INTEG: CORPO 61 faixa P4 e CORPO 68 W8A16 (primitivas da F3-saída)
// CABECA-PODA (P2 §158 #1/§164; só a cabeça do draft): o mesmo id da cabeça BF16 lendo uma
// cópia int8 da lm_head (runtime/cabeca_poda_mi300.py: q8 empacotado, escala FP32 e cota FP32 por linha). Três
// tarefas novas selecionadas por CORPO + opcode, antes do ARGMAX final P4 (PARTES = grid do alvo):
//  - CORPO 61 + GEMM_PARCIAL (faixa P4 448/384): Â = escala·(MFMA BF16 de int8·h), cota B = (cota·N + 2^-20|Â| +
//    2^-100)(1+2^-16) com N = sqrt(Σh² + 2^-100)(1+2^-10) ≥ ‖h‖ (N = +inf se não finito ou > 2^60: todos os tiles
//    ficam); grava por linha o maior Â−B da faixa (inferior parcial) e, por tile de 16 colunas, o maior Â+B;
//  - CORPO 63 + SOMAR_PARCIAIS (1 tarefa): Lmax = max dos inferiores; lista determinística (ordem crescente) dos
//    tiles com chave(rne(sup)) >= chave(rne(Lmax)) em alguma linha (só sai tile estritamente abaixo: empates BF16 ficam);
//  - CORPO 61 + ARGMAX_PARCIAL (PARTES tarefas, slot = início): refaz os tiles da lista (wave w do slot s: entradas
//    2s+w, +2*PARTES, ...) com a MESMA cadeia por elemento da faixa (kb -> passo -> cadeia, MFMA 16x16x16 BF16, soma
//    acc0+acc1, gdn_rne) e grava o (valor, id) parcial do slot com a chave u6_chave/u6_melhor; slot sem tile grava
//    (-inf, UINT32_MAX), que perde de qualquer coluna. O ARGMAX final escolhe o mesmo vencedor: id idêntico.
// Argumento completo da cota: docstring de runtime/cabeca_poda_mi300.py. Dados vivos (contagem/ids da lista) são
// conferidos no corpo: fora de faixa é DESCRITOR_INVALIDO (falhar + latch), nunca saída silenciosa.
constexpr uint64_t U6_PODA_TILES=U6_VOCAB/16,U6_PODA_JANELAS=U6_HIDDEN/128,U6_PODA_BYTES_TILE=16*U6_HIDDEN,
                   U6_PODA_SLOTS=U6_P4_PARTES,U6_PODA_BLOCO=124;
static_assert(U6_PODA_TILES==dimensoes_modelo::VOCABULARIO/16 && U6_HIDDEN%128==0 && U6_PODA_TILES%4==0 && U6_PODA_BLOCO%4==0 &&
              U6_PODA_BLOCO*128>=U6_PODA_TILES,"CABECA-PODA: tiles, janelas K128 e blocos por thread coerentes");
// O superior por tile e a lista usam os tiles reais: u6_poda_rt é a identidade.
constexpr uint64_t U6_PODA_TSUP=U6_PODA_TILES;
__device__ __forceinline__ uint32_t u6_poda_vt(uint32_t tl){return tl;}
__device__ __forceinline__ uint32_t u6_poda_rt(uint32_t vt){return vt;}
__device__ __forceinline__ bool u6_poda_alinhado(const ConfigRuntime& c,uint32_t b) {
    return !(c.vinculos[b].endereco&15u);
}
// CORPO 61 + GEMM_PARCIAL (faixa de poda): caminho legado substituído pela cabeça W8A16 nativa no gfx1151.
__device__ __forceinline__ bool u6_poda_faixa(uint64_t inicio,uint64_t quantidade,uint64_t& tile) {
    return u6_p4_faixa(inicio,quantidade,tile);
}
__device__ bool contrato_poda_faixa_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    uint64_t tile=0;
    if(t.opcode!=uint32_t(Opcode::GEMM_PARCIAL) || n!=U6_VOCAB || k!=U6_HIDDEN || !u6_m_faixa(m) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || !u6_poda_faixa(t.inicio,t.quantidade,tile) ||
       t.acessos_quantidade!=4+2*m || blockDim.x!=128)return false;
    const uint64_t L=t.quantidade;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       !gdn_span(c,a[1],1,TipoDado::FP8,L*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k ||
       !gdn_span(c,a[2],1,TipoDado::F32,L) || inicio(a[2])!=t.inicio || c.vinculos[a[2].buffer].imutavel!=1 ||
       c.vinculos[a[2].buffer].elementos!=n || !gdn_span(c,a[3],1,TipoDado::F32,L) || inicio(a[3])!=t.inicio ||
       c.vinculos[a[3].buffer].imutavel!=1 || c.vinculos[a[3].buffer].elementos!=n ||
       !u6_poda_alinhado(c,a[0].buffer) || !u6_poda_alinhado(c,a[1].buffer))return false;
    for(uint64_t r=0;r<m;++r) {
        const auto *o=a+4+2*r;
        if(o[0].buffer!=a[4].buffer || o[1].buffer!=a[5].buffer ||
           !gdn_span(c,o[0],2,TipoDado::F32,1) || inicio(o[0])!=r*U6_PODA_SLOTS+tile ||
           !gdn_span(c,o[1],2,TipoDado::F32,L/16) || inicio(o[1])!=r*U6_PODA_TSUP+u6_poda_vt(uint32_t(t.inicio/16)))return false;
    }
    if(c.vinculos[a[4].buffer].elementos!=m*U6_PODA_SLOTS || c.vinculos[a[5].buffer].elementos!=m*U6_PODA_TSUP)
        return false;
    const uint32_t ids[6]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer,a[5].buffer};
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j)if(ids[i]==ids[j])return false;
    return true;
}
__device__ __noinline__ void executar_poda_faixa_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// CORPO 63 + SOMAR_PARCIAIS (uma tarefa): a0 inferiores F32 (M*PODA_SLOTS), a1 superiores por tile F32 (M*PODA_TSUP),
// a2 lista I32 (1 + 15520: contagem e tiles em ordem crescente).
__device__ bool contrato_poda_lista_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M);
    return t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS) && t.acessos_quantidade==3 && u6_m_faixa(m) &&
        parametro(c,t,Parametro::N)==U6_VOCAB && parametro(c,t,Parametro::PARTES)==U6_PODA_SLOTS && blockDim.x==128 &&
        gdn_span(c,a[0],1,TipoDado::F32,m*U6_PODA_SLOTS) && !inicio(a[0]) &&
        c.vinculos[a[0].buffer].elementos==m*U6_PODA_SLOTS &&
        gdn_span(c,a[1],1,TipoDado::F32,m*U6_PODA_TSUP) && !inicio(a[1]) &&
        c.vinculos[a[1].buffer].elementos==m*U6_PODA_TSUP && u6_poda_alinhado(c,a[1].buffer) &&
        gdn_span(c,a[2],2,TipoDado::I32,1+U6_PODA_TSUP) && !inicio(a[2]) &&
        c.vinculos[a[2].buffer].elementos==1+U6_PODA_TSUP &&
        a[0].buffer!=a[1].buffer && a[2].buffer!=a[0].buffer && a[2].buffer!=a[1].buffer;
}
__device__ __forceinline__ int32_t u6_poda_chave(float x) {
    // A mesma publicação BF16 dos logits (U6_RNE): monótona, então rne(sup) < rne(Lmax) estrito exclui o tile.
    return u6_chave(__uint_as_float(uint32_t(U6_RNE(x))<<16));
}
__device__ __noinline__ void executar_poda_lista_u6(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M)),tid=threadIdx.x,lane=tid%64,wave=tid/64;
    const float* inf=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco);
    const float* sup=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco);
    int32_t* lista=reinterpret_cast<int32_t*>(c.vinculos[a[2].buffer].endereco);
    MK_LDS_FOLHA(float,lds_lmax,0,32);
    MK_LDS_FOLHA(int32_t,lds_limiar,128,16);
    MK_LDS_FOLHA(uint32_t,lds_conta,192,2);
    for(uint32_t r=0;r<m;++r) {
        float v=-INFINITY;
        for(uint32_t j=tid;j<U6_PODA_SLOTS;j+=128)v=fmaxf(v,inf[uint64_t(r)*U6_PODA_SLOTS+j]);
        for(uint32_t d=32;d;d/=2)v=fmaxf(v,__shfl_xor(v,d,64));
        if(!lane)lds_lmax[2*r+wave]=v;
    }
    __syncthreads();
    if(tid<m)lds_limiar[tid]=u6_poda_chave(fmaxf(lds_lmax[2*tid],lds_lmax[2*tid+1]));
    __syncthreads();
    const uint32_t t0=tid*uint32_t(U6_PODA_BLOCO),t1=t0<U6_PODA_TSUP ? min(t0+uint32_t(U6_PODA_BLOCO),uint32_t(U6_PODA_TSUP)) : t0;
    uint32_t bits[4]={0,0,0,0};
    for(uint32_t r=0;r<m;++r) {
        const int32_t lim=lds_limiar[r];
        const float* sr=sup+uint64_t(r)*U6_PODA_TSUP;
        float4 v[U6_PODA_BLOCO/4];
        #pragma unroll
        for(uint32_t i=0;i<U6_PODA_BLOCO/4;++i)
            if(t0+4*i<t1)v[i]=*reinterpret_cast<const float4*>(sr+t0+4*i);
        #pragma unroll
        for(uint32_t i=0;i<U6_PODA_BLOCO/4;++i)
            if(t0+4*i<t1) {
                const float e[4]={v[i].x,v[i].y,v[i].z,v[i].w};
                #pragma unroll
                for(uint32_t k=0;k<4;++k)
                    if(u6_poda_chave(e[k])>=lim)bits[(4*i+k)/32]|=1u<<((4*i+k)%32);
            }
    }
    const uint32_t conta=__popc(bits[0])+__popc(bits[1])+__popc(bits[2])+__popc(bits[3]);
    uint32_t pre=conta;  // prefixo inclusivo na wave
    for(uint32_t d=1;d<64;d*=2){const uint32_t o=__shfl_up(pre,d,64);if(lane>=d)pre+=o;}
    if(lane==63)lds_conta[wave]=pre;
    __syncthreads();
    uint32_t pos=pre-conta+(wave ? lds_conta[0] : 0u);
    #pragma unroll
    for(uint32_t b=0;b<4;++b) {
        uint32_t x=bits[b];
        while(x) {
            const uint32_t i=__ffs(x)-1;x&=x-1;
            lista[1+pos++]=int32_t(u6_poda_rt(t0+32*b+i));
        }
    }
    if(!tid)lista[0]=int32_t(lds_conta[0]+lds_conta[1]);
    __syncthreads();  // LDS FOLHA reutilizável pela próxima tarefa da CTA
#else
    (void)c;(void)t;
#endif
}
// CORPO 61 + ARGMAX_PARCIAL (slot = início, 0..607): a0 x BF16 MxK; a1 lm_head BF16 readonly inteira; a2 lista I32
// (1 + PODA_TSUP); por linha r: a[3+2r] valor F32 (r*PODA_SLOTS+slot) e a[4+2r] índice I64 (r*PODA_SLOTS+slot).
__device__ bool contrato_poda_refazer_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    if(t.opcode!=uint32_t(Opcode::ARGMAX_PARCIAL) || n!=U6_VOCAB || k!=U6_HIDDEN || !u6_m_faixa(m) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || parametro(c,t,Parametro::PARTES)!=U6_PODA_SLOTS ||
       t.inicio>=U6_PODA_SLOTS || t.quantidade!=1 || t.acessos_quantidade!=3+2*m || blockDim.x!=128)return false;
    const uint64_t slot=t.inicio;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       !gdn_span(c,a[1],1,TipoDado::BF16,n*k) || inicio(a[1]) || c.vinculos[a[1].buffer].imutavel!=1 ||
       c.vinculos[a[1].buffer].elementos!=n*k || !u6_poda_alinhado(c,a[0].buffer) || !u6_poda_alinhado(c,a[1].buffer) ||
       !gdn_span(c,a[2],1,TipoDado::I32,1+U6_PODA_TSUP) || inicio(a[2]) ||
       c.vinculos[a[2].buffer].elementos!=1+U6_PODA_TSUP)return false;
    for(uint64_t r=0;r<m;++r) {
        const auto *o=a+3+2*r;
        if(o[0].buffer!=a[3].buffer || o[1].buffer!=a[4].buffer ||
           !gdn_span(c,o[0],2,TipoDado::F32,1) || inicio(o[0])!=r*U6_PODA_SLOTS+slot ||
           !gdn_span(c,o[1],2,TipoDado::I64,1) || inicio(o[1])!=r*U6_PODA_SLOTS+slot)return false;
    }
    if(c.vinculos[a[3].buffer].elementos!=m*U6_PODA_SLOTS || c.vinculos[a[4].buffer].elementos!=m*U6_PODA_SLOTS)
        return false;
    const uint32_t ids[5]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer};
    for(uint32_t i=0;i<5;++i)for(uint32_t j=i+1;j<5;++j)if(ids[i]==ids[j])return false;
    return true;
}
__device__ __noinline__ void executar_poda_refazer_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// PODA-2 (P2 PODA-2; sobre a CABECA-PODA, só a cabeça do draft): mesma lista de níveis e o mesmo
// id da §164, com três mudanças de quem carrega e de quem faz, nenhuma de conta:
//  - faixa int8 (CORPO 61 + GEMM_PARCIAL): com M <= 3, x vai uma vez para a arena LDS (sai das cargas globais por
//    janela) e os pares da wave viram um fluxo: 20 janelas desenroladas por par, anel de 5 janelas que atravessa o par
//    (cargas sem desvio; no último par, o próprio par de novo, valor descartado) e sched_barrier por janela. Mesma
//    cadeia por elemento (acc[s][cad], janela -> passo), mesma soma acc0+acc1, mesma N (lane, ordem j->h->cad->i) e
//    mesmo epílogo: inferior e superior idênticos aos da §164. Grava também o maior superior da faixa por linha
//    (poda.supfaixa [M, PODA_SLOTS]);
//  - lista (CORPO 63 + SOMAR_PARCIAIS): Lmax como na §164, com as cargas de inferiores e supfaixa numa ida; só abre
//    os superiores por tile das faixas cujo supfaixa passa o limiar (a chave é monótona: max das chaves = chave do
//    max), com os blocos (faixa aberta, linha, 4 tiles) espalhados pelas 128 threads e os bits por OR na LDS. Mesma
//    lista, na mesma ordem crescente;
//  - refazer (CORPO 61 + ARGMAX_PARCIAL): o j-ésimo tile da lista vai para o slot j (j, j+PODA_SLOTS, ...), e as duas waves
//    do slot dividem o tile pelas cadeias (wave w = acc[w], a cadeia inteira dela na ordem de sempre); a wave 0 soma
//    acc0 + acc1 (a mesma adição F32) e publica. 20 janelas desenroladas, anel de 5, sem desvio. Mesmos valores BF16
//    e o mesmo (chave, id) por tile: o ARGMAX final escolhe o mesmo vencedor.
// Latch e erros: os mesmos contratos de descritor (com os acessos novos) e a mesma recusa da lista fora de faixa.
constexpr uint32_t U6_PODA2_M_LDS=3,U6_PODA2_ANEL=(U6_PODA_JANELAS%5==0 ? 5u : 4u),U6_PODA2_FAIXAS_POR_THREAD=5;
static_assert(U6_PODA2_M_LDS*U6_HIDDEN*2<=MK_LDS_COMPART_BYTES,"PODA-2: x de até 3 linhas na arena LDS");
static_assert(U6_PODA_JANELAS%U6_PODA2_ANEL==0 && U6_PODA2_FAIXAS_POR_THREAD*128>=U6_PODA_SLOTS,
              "PODA-2: anel divide as 20 janelas; 128 threads cobrem as faixas do alvo");
// Geometria da faixa P4 f (início em colunas e largura), calculada por P4_R/P4_Q.
__device__ __forceinline__ void u6_poda2_faixa_geo(uint32_t f,uint32_t& col,uint32_t& larg) {
    if(f<uint32_t(U6_P4_R)){col=f*uint32_t(U6_P4_LARGA);larg=uint32_t(U6_P4_LARGA);}
    else {col=uint32_t(U6_P4_CORTE)+(f-uint32_t(U6_P4_R))*uint32_t(U6_P4_ESTREITA);larg=uint32_t(U6_P4_ESTREITA);}
}
// Blocos de 4 tiles por (faixa, linha): ceil(larga/64).
constexpr uint32_t U6_PODA2_BLOCOS=uint32_t((U6_P4_LARGA+63)/64);
// CORPO 61 + GEMM_PARCIAL (PODA-2): caminho legado substituído pela cabeça W8A16 nativa no gfx1151.
__device__ bool contrato_poda2_faixa_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    uint64_t tile=0;
    if(t.opcode!=uint32_t(Opcode::GEMM_PARCIAL) || n!=U6_VOCAB || k!=U6_HIDDEN || !u6_m_faixa(m) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || !u6_poda_faixa(t.inicio,t.quantidade,tile) ||
       t.acessos_quantidade!=4+3*m || blockDim.x!=128)return false;
    const uint64_t L=t.quantidade;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       !gdn_span(c,a[1],1,TipoDado::FP8,L*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k ||
       !gdn_span(c,a[2],1,TipoDado::F32,L) || inicio(a[2])!=t.inicio || c.vinculos[a[2].buffer].imutavel!=1 ||
       c.vinculos[a[2].buffer].elementos!=n || !gdn_span(c,a[3],1,TipoDado::F32,L) || inicio(a[3])!=t.inicio ||
       c.vinculos[a[3].buffer].imutavel!=1 || c.vinculos[a[3].buffer].elementos!=n ||
       !u6_poda_alinhado(c,a[0].buffer) || !u6_poda_alinhado(c,a[1].buffer))return false;
    for(uint64_t r=0;r<m;++r) {
        const auto *o=a+4+3*r;
        if(o[0].buffer!=a[4].buffer || o[1].buffer!=a[5].buffer || o[2].buffer!=a[6].buffer ||
           !gdn_span(c,o[0],2,TipoDado::F32,1) || inicio(o[0])!=r*U6_PODA_SLOTS+tile ||
           !gdn_span(c,o[1],2,TipoDado::F32,L/16) || inicio(o[1])!=r*U6_PODA_TSUP+u6_poda_vt(uint32_t(t.inicio/16)) ||
           !gdn_span(c,o[2],2,TipoDado::F32,1) || inicio(o[2])!=r*U6_PODA_SLOTS+tile)return false;
    }
    if(c.vinculos[a[4].buffer].elementos!=m*U6_PODA_SLOTS || c.vinculos[a[5].buffer].elementos!=m*U6_PODA_TSUP ||
       c.vinculos[a[6].buffer].elementos!=m*U6_PODA_SLOTS)return false;
    const uint32_t ids[7]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer,a[5].buffer,a[6].buffer};
    for(uint32_t i=0;i<7;++i)for(uint32_t j=i+1;j<7;++j)if(ids[i]==ids[j])return false;
    return true;
}
__device__ __noinline__ void executar_poda2_faixa_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// CORPO 63 + SOMAR_PARCIAIS (PODA-2): a0 inferiores F32 (M*PODA_SLOTS), a1 supfaixa F32 (M*PODA_SLOTS), a2 superiores por tile F32
// (M*15520), a3 lista I32 (1 + 15520).
__device__ bool contrato_poda2_lista_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M);
    return t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS) && t.acessos_quantidade==4 && u6_m_faixa(m) && m<=8 &&
        parametro(c,t,Parametro::N)==U6_VOCAB && parametro(c,t,Parametro::PARTES)==U6_PODA_SLOTS && blockDim.x==128 &&
        gdn_span(c,a[0],1,TipoDado::F32,m*U6_PODA_SLOTS) && !inicio(a[0]) &&
        c.vinculos[a[0].buffer].elementos==m*U6_PODA_SLOTS &&
        gdn_span(c,a[1],1,TipoDado::F32,m*U6_PODA_SLOTS) && !inicio(a[1]) &&
        c.vinculos[a[1].buffer].elementos==m*U6_PODA_SLOTS &&
        gdn_span(c,a[2],1,TipoDado::F32,m*U6_PODA_TSUP) && !inicio(a[2]) &&
        c.vinculos[a[2].buffer].elementos==m*U6_PODA_TSUP && u6_poda_alinhado(c,a[2].buffer) &&
        gdn_span(c,a[3],2,TipoDado::I32,1+U6_PODA_TSUP) && !inicio(a[3]) &&
        c.vinculos[a[3].buffer].elementos==1+U6_PODA_TSUP &&
        a[0].buffer!=a[1].buffer && a[0].buffer!=a[2].buffer && a[0].buffer!=a[3].buffer &&
        a[1].buffer!=a[2].buffer && a[1].buffer!=a[3].buffer && a[2].buffer!=a[3].buffer;
}
#if defined(__HIP_DEVICE_COMPILE__)
// Corpo da lista com R linhas de carga (R >= m; linha >= m relê m-1, descartada).
template<uint32_t R> __device__ __forceinline__ void u6_poda2_lista_corpo(const float* inf,const float* supf,
                                                                          const float* sup,int32_t* lista,uint32_t m) {
    constexpr uint32_t F=U6_PODA2_FAIXAS_POR_THREAD,U=4;
    const uint32_t tid=threadIdx.x,lane=tid%64,wave=tid/64;
    MK_LDS_FOLHA(float,lds_lmax,0,16);
    MK_LDS_FOLHA(int32_t,lds_limiar,128,8);
    MK_LDS_FOLHA(uint32_t,lds_conta,192,2);
    MK_LDS_FOLHA(uint32_t,lds_nab,200,2);
    MK_LDS_FOLHA(uint16_t,lds_abertas,256,U6_PODA_SLOTS);
    MK_LDS_FOLHA(uint32_t,lds_bits,1536,U6_PODA_SLOTS);
    // 1) Uma ida: inferiores (faixas tid + 128 i) e supfaixa (faixas 5 tid + i) das R linhas.
    const uint32_t f0=tid*F;
    float vi[R][F],vs[R][F];
    #pragma unroll
    for(uint32_t r=0;r<R;++r) {
        const uint64_t base=uint64_t(r<m ? r : m-1)*U6_PODA_SLOTS;
        #pragma unroll
        for(uint32_t i=0;i<F;++i) {
            const uint32_t j=tid+128*i,f=f0+i;
            vi[r][i]=inf[base+(j<U6_PODA_SLOTS ? j : 0)];
            vs[r][i]=supf[base+(f<U6_PODA_SLOTS ? f : 0)];
        }
    }
    #pragma unroll
    for(uint32_t i=0;i<F;++i)if(f0+i<U6_PODA_SLOTS)lds_bits[f0+i]=0;
    #pragma unroll
    for(uint32_t r=0;r<R;++r) {
        float v=-INFINITY;
        #pragma unroll
        for(uint32_t i=0;i<F;++i)if(tid+128*i<U6_PODA_SLOTS)v=fmaxf(v,vi[r][i]);
        for(uint32_t d=32;d;d/=2)v=fmaxf(v,__shfl_xor(v,d,64));
        if(!lane && r<m)lds_lmax[2*r+wave]=v;
    }
    __syncthreads();
    if(tid<m)lds_limiar[tid]=u6_poda_chave(fmaxf(lds_lmax[2*tid],lds_lmax[2*tid+1]));
    __syncthreads();
    // 2) Faixas abertas (chave monótona: max das chaves = chave do max), compactadas em ordem na LDS.
    uint32_t abre=0;
    #pragma unroll
    for(uint32_t i=0;i<F;++i) {
        bool a=false;
        #pragma unroll
        for(uint32_t r=0;r<R;++r)a|=r<m && u6_poda_chave(vs[r][i])>=lds_limiar[r];
        if(a && f0+i<U6_PODA_SLOTS)abre|=1u<<i;
    }
    const uint32_t na=__popc(abre);
    uint32_t pa=na;
    for(uint32_t d=1;d<64;d*=2){const uint32_t o=__shfl_up(pa,d,64);if(lane>=d)pa+=o;}
    if(lane==63)lds_nab[wave]=pa;
    __syncthreads();
    uint32_t qa=pa-na+(wave ? lds_nab[0] : 0u);
    for(uint32_t xb=abre;xb;xb&=xb-1)lds_abertas[qa++]=uint16_t(f0+__ffs(xb)-1);
    const uint32_t nab=lds_nab[0]+lds_nab[1];
    __syncthreads();
    // 3) Superiores das faixas abertas, (faixa, linha, bloco de 4 tiles) espalhados pelas 128 threads, U cargas de
    //    16 B em voo por thread; os bits vão para a LDS por OR (comutativo: mesma máscara em qualquer ordem).
    const uint32_t blocos=U6_PODA2_BLOCOS*m,total=nab*blocos;
    for(uint32_t c0=tid;c0<total;c0+=128*U) {
        float4 v[U];uint32_t fa[U],t0[U],nt[U],k[U],r[U];
        #pragma unroll
        for(uint32_t u=0;u<U;++u) {
            const uint32_t cc=c0+128*u,cv=cc<total ? cc : 0;
            fa[u]=lds_abertas[cv/blocos];r[u]=(cv%blocos)/U6_PODA2_BLOCOS;k[u]=cv%U6_PODA2_BLOCOS;
            uint32_t col=0,larg=0;
            u6_poda2_faixa_geo(fa[u],col,larg);
            t0[u]=col/16;nt[u]=larg/16;
            v[u]=reinterpret_cast<const float4*>(sup+uint64_t(r[u])*U6_PODA_TSUP+u6_poda_vt(t0[u]))[4*k[u]<nt[u] ? k[u] : 0];
        }
        #pragma unroll
        for(uint32_t u=0;u<U;++u) {
            if(c0+128*u>=total)continue;
            const float e[4]={v[u].x,v[u].y,v[u].z,v[u].w};
            const int32_t lim=lds_limiar[r[u]];
            uint32_t b=0;
            #pragma unroll
            for(uint32_t q=0;q<4;++q)if(4*k[u]+q<nt[u] && u6_poda_chave(e[q])>=lim)b|=1u<<(4*k[u]+q);
            if(b)atomicOr(&lds_bits[fa[u]],b);
        }
    }
    __syncthreads();
    // 4) Lista em ordem crescente: faixas 5 tid + i da thread, prefixo nas 128 threads.
    uint32_t bits[F],conta=0;
    #pragma unroll
    for(uint32_t i=0;i<F;++i){bits[i]=(abre>>i)&1u ? lds_bits[f0+i] : 0u;conta+=__popc(bits[i]);}
    uint32_t pre=conta;  // prefixo inclusivo na wave
    for(uint32_t d=1;d<64;d*=2){const uint32_t o=__shfl_up(pre,d,64);if(lane>=d)pre+=o;}
    if(lane==63)lds_conta[wave]=pre;
    __syncthreads();
    uint32_t pos=pre-conta+(wave ? lds_conta[0] : 0u);
    #pragma unroll
    for(uint32_t i=0;i<F;++i) {
        uint32_t xb=bits[i];
        if(!xb)continue;
        uint32_t col=0,larg=0;
        u6_poda2_faixa_geo(f0+i,col,larg);
        while(xb) {
            const uint32_t kk=__ffs(xb)-1;xb&=xb-1;
            lista[1+pos++]=int32_t(col/16+kk);
        }
    }
    if(!tid)lista[0]=int32_t(lds_conta[0]+lds_conta[1]);
    __syncthreads();  // LDS FOLHA reutilizável pela próxima tarefa da CTA
}
#endif
__device__ __noinline__ void executar_poda2_lista_u6(const ConfigRuntime& c,const TarefaGPU& t) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    const float* inf=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco);
    const float* supf=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco);
    const float* sup=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    int32_t* lista=reinterpret_cast<int32_t*>(c.vinculos[a[3].buffer].endereco);
    if(m<=2)u6_poda2_lista_corpo<2>(inf,supf,sup,lista,m);  // B1/B2: duas linhas de carga
    else u6_poda2_lista_corpo<8>(inf,supf,sup,lista,m);
#else
    (void)c;(void)t;
#endif
}
__device__ __noinline__ void executar_poda2_refazer_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// CORPO 64 (COPIAR, verificacao MTP greedy por request b): porta literal de
// rejection_greedy_sample_kernel (rejection_sampler.py, RELAXED_TOP_N=1) com
// num_spec_steps=T-1, mais o gather next_token=out[b,num_bonus] do ModelRunner.
// a0 ids da verificacao (I32/I64, b*T..+T: ancora+drafts), a1 greedy target
// (I32/I64, b*T..+T: T-1 alvos + bonus), a2 tokens I32 (b*T..+T, -1 apos a
// rejeicao), a3 num_bonus I32 (b), a4 proximo token I32 (b).
__device__ bool contrato_verificar_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),T=parametro(c,t,Parametro::TAMANHO);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || t.acessos_quantidade!=5 || T<2 || T>4 || !m || m>32 || m%T ||
       t.requisicao<0 || uint64_t(t.requisicao)>=m/T)return false;
    const uint64_t b=uint64_t(t.requisicao);
    return u6_inteiro(c,a[0],1,T) && inicio(a[0])==b*T && u6_inteiro(c,a[1],1,T) && inicio(a[1])==b*T &&
        gdn_span(c,a[2],2,TipoDado::I32,T) && inicio(a[2])==b*T && c.vinculos[a[2].buffer].elementos==m &&
        gdn_span(c,a[3],2,TipoDado::I32,1) && inicio(a[3])==b && c.vinculos[a[3].buffer].elementos==m/T &&
        gdn_span(c,a[4],2,TipoDado::I32,1) && inicio(a[4])==b && c.vinculos[a[4].buffer].elementos==m/T &&
        a[2].buffer!=a[3].buffer && a[2].buffer!=a[4].buffer && a[3].buffer!=a[4].buffer;
}
__device__ void executar_verificar_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    if(threadIdx.x)return;  // num_warps=1 e programa por request no Original
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t T=uint32_t(parametro(c,t,Parametro::TAMANHO));
    int32_t* out=reinterpret_cast<int32_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    bool rejeitado=false;int32_t bonus_idx=-1;
    for(uint32_t pos=0;pos+1<T;++pos) {
        int32_t alvo=-1;
        if(!rejeitado) {
            const int32_t draft=int32_t(u6_ler_inteiro(c,a[0],pos+1));
            alvo=int32_t(u6_ler_inteiro(c,a[1],pos));  // tl.cast(.., tl.int32)
            if(draft!=alvo)rejeitado=true;
            ++bonus_idx;
        }
        out[pos]=alvo;
    }
    int32_t bonus=-1;
    if(!rejeitado){bonus=int32_t(u6_ler_inteiro(c,a[1],T-1));++bonus_idx;}
    out[T-1]=bonus;
    reinterpret_cast<int32_t*>(c.vinculos[a[3].buffer].endereco)[inicio(a[3])]=bonus_idx;
    reinterpret_cast<int32_t*>(c.vinculos[a[4].buffer].endereco)[inicio(a[4])]=out[bonus_idx];
}
__device__ int32_t u6_aceite(const ConfigRuntime& c,const AcessoGPU& a) {
    return reinterpret_cast<const int32_t*>(c.vinculos[a.buffer].endereco)[inicio(a)];
}
// CORPO 65 (COPIAR): hidden HC do draft na ancora b*T+num_bonus[b] (index_select
// do EagleProposer depois da passada 0). a0 origem BF16 (b*T*W, T*W), a1
// num_bonus I32 (b), a2 destino BF16 (b*W, W). Copia de bits.
__device__ bool contrato_selecionar_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::TAMANHO),w=parametro(c,t,Parametro::DIM);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || t.acessos_quantidade!=3 || T<2 || T>4 || w!=U6_HIDDEN*dimensoes_modelo::HC_RAMOS ||
       t.requisicao<0 || t.requisicao>=8)return false;
    const uint64_t b=uint64_t(t.requisicao);
    if(!gdn_span(c,a[0],1,TipoDado::BF16,T*w) || inicio(a[0])!=b*T*w || !gdn_span(c,a[1],1,TipoDado::I32,1) ||
       inicio(a[1])!=b || !gdn_span(c,a[2],2,TipoDado::BF16,w) || inicio(a[2])!=b*w || a[0].buffer==a[2].buffer)
        return false;
    const int32_t nb=u6_aceite(c,a[1]);
    return nb>=0 && uint64_t(nb)<T;
}
// ANCORA-VETORIAL (P2 §109): a mesma cópia de bits em blocos de 16 B por lane, com as cargas
// de cada volta emitidas antes das gravações (n = w/8 = 1280 blocos; 10 por lane com 128 threads). O laço literal fazia
// ~80 cargas dependentes de 2 B por lane (~25 µs no CP do draft FIRST). __noinline__: os vetores da volta não aumentam
// o quadro do despacho dos outros corpos. Devolve false (laço literal) com endereço desalinhado.
__device__ __noinline__ bool ancora_copiar16(const uint16_t* x,uint16_t* y,uint32_t n) {
    if((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(y))&15u)return false;
    const uint4* xv=reinterpret_cast<const uint4*>(x);uint4* yv=reinterpret_cast<uint4*>(y);
    constexpr uint32_t R=10;const uint32_t nt=blockDim.x;
    for(uint32_t j0=threadIdx.x;j0<n;j0+=R*nt) {
        uint4 v[R];
        #pragma unroll
        for(uint32_t i=0;i<R;++i)if(j0+i*nt<n)v[i]=xv[j0+i*nt];
        #pragma unroll
        for(uint32_t i=0;i<R;++i)if(j0+i*nt<n)yv[j0+i*nt]=v[i];
    }
    return true;
}
// ANCORA-VETORIAL: a mesma soma F32 de dois BF16 (contrato: a0/a1/a2 BF16) com publicação gdn_rne, em blocos de 8
// elementos (16 B) por lane e cargas antes das contas; h % 8 == 0, então o bloco de a1 é contíguo. Mesma conta por
// elemento (bf16 -> f32 exato, uma soma, o mesmo RNE). __noinline__ como acima; desalinhado: false (laço literal).
__device__ __noinline__ bool ancora_fundir16(const uint16_t* x0,const uint16_t* x1,uint16_t* y,uint32_t n,uint32_t nh) {
    if((reinterpret_cast<uintptr_t>(x0)|reinterpret_cast<uintptr_t>(x1)|reinterpret_cast<uintptr_t>(y))&15u)return false;
    const uint4* av=reinterpret_cast<const uint4*>(x0);const uint4* bv=reinterpret_cast<const uint4*>(x1);
    uint4* yv=reinterpret_cast<uint4*>(y);
    constexpr uint32_t R=5;const uint32_t nt=blockDim.x;
    const auto bf=[](uint32_t p,uint32_t alto){return __uint_as_float(alto ? (p&0xffff0000u) : (p<<16));};
    for(uint32_t j0=threadIdx.x;j0<n;j0+=R*nt) {
        uint4 va[R],vb[R];
        #pragma unroll
        for(uint32_t i=0;i<R;++i)if(j0+i*nt<n){va[i]=av[j0+i*nt];vb[i]=bv[(j0+i*nt)%nh];}
        #pragma unroll
        for(uint32_t i=0;i<R;++i) {
            if(j0+i*nt>=n)continue;
            const uint32_t pa[4]={va[i].x,va[i].y,va[i].z,va[i].w},pb[4]={vb[i].x,vb[i].y,vb[i].z,vb[i].w};
            uint32_t o[4];
            #pragma unroll
            for(uint32_t k=0;k<4;++k)
                o[k]=uint32_t(gdn_rne(bf(pa[k],0)+bf(pb[k],0)))|(uint32_t(gdn_rne(bf(pa[k],1)+bf(pb[k],1)))<<16);
            yv[j0+i*nt]=make_uint4(o[0],o[1],o[2],o[3]);
        }
    }
    return true;
}
__device__ void executar_selecionar_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t w=U6_HIDDEN*dimensoes_modelo::HC_RAMOS,nb=uint64_t(u6_aceite(c,a[1]));
    const uint16_t* x=gdn_bf16(c,a[0])+nb*w;uint16_t* y=gdn_bf16(c,a[2]);
    if(ancora_copiar16(x,y,uint32_t(w/8)))return;
    for(uint64_t i=threadIdx.x;i<w;i+=blockDim.x)y[i]=x[i];
}
// CORPO 66 (SOMAR): fusao do prologue MTP h.view(n,4,H)+emb[:,None] por linha.
// a0 fc_hidden BF16 (r*4H, 4H), a1 fc_embedding BF16 (r*H, H), a2 X0 draft BF16
// (r*4H, 4H). Soma F32 dos dois BF16 e publicacao RNE (owner draft_hc_soma).
__device__ bool contrato_fundir_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t h=U6_HIDDEN;
    if(t.opcode!=uint32_t(Opcode::SOMAR) || t.acessos_quantidade!=3 || t.requisicao<0 ||
       parametro(c,t,Parametro::HC)!=dimensoes_modelo::HC_RAMOS || parametro(c,t,Parametro::HIDDEN)!=h)return false;
    const uint64_t r=uint64_t(t.requisicao);
    return gdn_span(c,a[0],1,TipoDado::BF16,dimensoes_modelo::HC_RAMOS*h) &&
        inicio(a[0])==r*dimensoes_modelo::HC_RAMOS*h &&
        gdn_span(c,a[1],1,TipoDado::BF16,h) && inicio(a[1])==r*h &&
        gdn_span(c,a[2],2,TipoDado::BF16,dimensoes_modelo::HC_RAMOS*h) &&
        inicio(a[2])==r*dimensoes_modelo::HC_RAMOS*h &&
        a[2].buffer!=a[0].buffer && a[2].buffer!=a[1].buffer;
}
__device__ void executar_fundir_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t h=U6_HIDDEN;
    uint16_t* y=gdn_bf16(c,a[2]);
    if(ancora_fundir16(gdn_bf16(c,a[0]),gdn_bf16(c,a[1]),y,uint32_t(dimensoes_modelo::HC_RAMOS*h/8),uint32_t(h/8)))return;
    for(uint64_t i=threadIdx.x;i<dimensoes_modelo::HC_RAMOS*h;i+=blockDim.x)y[i]=gdn_rne(ler_float(c,a[0],i)+ler_float(c,a[1],i%h));
}
// CORPO 67 (COPIAR): ids da passada 0 do draft por request b: input_ids[1:N+1]
// com scatter de next_token na ancora (eagle_proposer.py:650). a0 ids da
// verificacao (I32/I64, b*T+1..+T; binding com M+1 elementos), a1 num_bonus I32
// (b), a2 proximo token I32 (b), a3 ids draft I32 (b*T..+T).
__device__ bool contrato_ids_draft_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),T=parametro(c,t,Parametro::TAMANHO);
    if(t.opcode!=uint32_t(Opcode::COPIAR) || t.acessos_quantidade!=4 || T<2 || T>4 || !m || m>32 || m%T ||
       t.requisicao<0 || uint64_t(t.requisicao)>=m/T)return false;
    const uint64_t b=uint64_t(t.requisicao);
    if(!u6_inteiro(c,a[0],1,T) || inicio(a[0])!=b*T+1 || c.vinculos[a[0].buffer].elementos<m+1 ||
       !gdn_span(c,a[1],1,TipoDado::I32,1) || inicio(a[1])!=b || !gdn_span(c,a[2],1,TipoDado::I32,1) ||
       inicio(a[2])!=b || !gdn_span(c,a[3],2,TipoDado::I32,T) || inicio(a[3])!=b*T ||
       c.vinculos[a[3].buffer].elementos!=m)return false;
    const int32_t nb=u6_aceite(c,a[1]);
    return nb>=0 && uint64_t(nb)<T;
}
__device__ void executar_ids_draft_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    if(threadIdx.x)return;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t T=uint32_t(parametro(c,t,Parametro::TAMANHO));const int32_t nb=u6_aceite(c,a[1]);
    int32_t* y=reinterpret_cast<int32_t*>(c.vinculos[a[3].buffer].endereco)+inicio(a[3]);
    for(uint32_t i=0;i<T;++i)y[i]=int32_t(i)==nb ? u6_aceite(c,a[2]) : int32_t(u6_ler_inteiro(c,a[0],i));
}
// R81: CORPO 66 (soma do prólogo) com cargas de 8 BF16 (16 bytes): y[i] = RNE(float(h[i]) + float(e[i%H])),
// a mesma expressão por elemento de executar_fundir_u6; cada thread cobre 8 elementos contíguos.
__device__ void executar_fundir_u6(const ConfigRuntime& c,const TarefaGPU& t);
__device__ void executar_fundir_r81(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t h=U6_HIDDEN;
    const uint16_t* fh=gdn_bf16(c,a[0]);const uint16_t* fe=gdn_bf16(c,a[1]);uint16_t* y=gdn_bf16(c,a[2]);
    if(((reinterpret_cast<uintptr_t>(fh)|reinterpret_cast<uintptr_t>(fe)|reinterpret_cast<uintptr_t>(y))&15u)) {
        executar_fundir_u6(c,t);
        return;
    }
    for(uint64_t i0=8*uint64_t(threadIdx.x);i0<dimensoes_modelo::HC_RAMOS*h;i0+=8*uint64_t(blockDim.x)) {
        const uint4 vh=*reinterpret_cast<const uint4*>(fh+i0),ve=*reinterpret_cast<const uint4*>(fe+i0%h);
        const uint32_t ph[4]={vh.x,vh.y,vh.z,vh.w},pe[4]={ve.x,ve.y,ve.z,ve.w};
        uint32_t out[4];
        #pragma unroll
        for(uint32_t q=0;q<4;++q) {
            const uint16_t lo=gdn_rne(__uint_as_float(ph[q]<<16)+__uint_as_float(pe[q]<<16));
            const uint16_t hi=gdn_rne(__uint_as_float(ph[q]&0xffff0000u)+__uint_as_float(pe[q]&0xffff0000u));
            out[q]=uint32_t(lo)|(uint32_t(hi)<<16);
        }
        *reinterpret_cast<uint4*>(y+i0)=make_uint4(out[0],out[1],out[2],out[3]);
    }
}
// CORPO 69 (NORMA): pre_fc_norm_embedding (2560) / pre_fc_norm_hidden (10240,
// um grupo sobre o feixe 4H inteiro). Contrato proprio; corpo NORMA generico
// existente (Gemma 1+w, publicacao BF16), o mesmo do draft FC/norma aprovado.
__device__ bool contrato_norma_draft_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t q=t.quantidade;
    if(t.opcode!=uint32_t(Opcode::NORMA) || t.acessos_quantidade!=3 || (q!=U6_HIDDEN && q!=4*U6_HIDDEN) ||
       parametro(c,t,Parametro::GEMMA)!=1 || parametro(c,t,Parametro::EPS_BITS)!=0x358637bdu ||
       parametro(c,t,Parametro::GRUPOS,1)!=1 || t.flags || blockDim.x!=128)return false;
    const auto w=c.vinculos[a[1].buffer];
    return gdn_span(c,a[0],1,TipoDado::BF16,q) && inicio(a[0])%q==0 && a[1].buffer<c.nbuffers && a[1].modo==1 &&
        !inicio(a[1]) && tamanho(a[1])==q && w.elementos==q && w.imutavel==1 && w.endereco &&
        (w.dtype==uint32_t(TipoDado::BF16) || w.dtype==uint32_t(TipoDado::F32)) &&
        gdn_span(c,a[2],2,TipoDado::BF16,q) && inicio(a[2])==inicio(a[0]) && a[2].buffer!=a[0].buffer;
}
/**
 * Arredondamento F32 -> BF16 RNE compatível com o cast do draft (NaN -> 0x7FFF).
 *
 * @param v valor F32 de entrada
 * @return uint16_t bits BF16 arredondados
 * @llmdoc Helper local em saida_composta.h para a norma Gemma do draft BF16.
 */
__device__ inline uint16_t bf16_triton_rne(float v) {
    if(v!=v)return 0x7fffu;
    const uint32_t u=__float_as_uint(v);
    return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);
}

/**
 * Norma Gemma RMSNorm do draft BF16 com redução em árvore por blocos de 16 lanes.
 *
 * @param x ativação BF16 de entrada
 * @param w peso Gemma (BF16 ou F32)
 * @param w_f32 verdadeiro quando o peso está em F32
 * @param y saída BF16 normalizada
 * @param n largura da linha (2560 ou 10240)
 * @param eps épsilon numérico da norma
 * @param lds buffer compartilhado de 17 floats
 * @llmdoc 128 threads emulam 256 lanes em duas metades, preservando a ordem exata da redução.
 */
__device__ inline void norma_gemma_triton_draft(const uint16_t* x,const void* w,bool w_f32,uint16_t* y,
                                                uint32_t n,float eps,float* lds) {
    const uint32_t bloco=n<=4096u ? 4096u : 16384u,por_lane=bloco/256u;
    for(uint32_t metade=0;metade<2;++metade) {
        const uint32_t v=threadIdx.x+128u*metade;
        float parcial=0.0f;
        for(uint32_t j=0;j<por_lane;++j) {
            const uint32_t i=8u*v+(j%8u)+(j/8u)*2048u;
            const float xv=i<n ? __uint_as_float(uint32_t(x[i])<<16) : 0.0f;
            const float q=__fmul_rn(xv,xv);
            parcial=j==0 ? q : __fadd_rn(parcial,q);
        }
        for(uint32_t d=8;d;d/=2) {
            const float anterior=__shfl_up(parcial,d,16);
            if((threadIdx.x%16u)>=d)parcial=__fadd_rn(parcial,anterior);
        }
        if((threadIdx.x%16u)==15u)lds[metade*8u+threadIdx.x/16u]=parcial;
    }
    __syncthreads();
    if(!threadIdx.x) {
        float ondas[4];
        for(uint32_t o=0;o<4;++o)
            ondas[o]=__fadd_rn(__fadd_rn(lds[4*o+3],lds[4*o+2]),__fadd_rn(lds[4*o+1],lds[4*o]));
        const float total=__fadd_rn(__fadd_rn(ondas[0],ondas[2]),__fadd_rn(ondas[1],ondas[3]));
        lds[16]=__builtin_amdgcn_rsqf(__fadd_rn(eps,__fdiv_rn(total,float(n))));
    }
    __syncthreads();
    const float inv=lds[16];
    for(uint32_t i=threadIdx.x;i<n;i+=blockDim.x) {
        const float wv=w_f32 ? reinterpret_cast<const float*>(w)[i]
                             : __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(w)[i])<<16);
        const float xv=__uint_as_float(uint32_t(x[i])<<16);
        y[i]=bf16_triton_rne(__fmul_rn(__fadd_rn(wv,1.0f),__fmul_rn(inv,xv)));
    }
    __syncthreads();  // lds reutilizável pela próxima tarefa da CTA
}

__device__ void executar_norma_draft_u6(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    MK_LDS_CORPO_F32(lds_norma_u6,0,17);
    const auto w=c.vinculos[a[1].buffer];
    norma_gemma_triton_draft(reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]),
        reinterpret_cast<const void*>(w.endereco),w.dtype==uint32_t(TipoDado::F32),gdn_bf16(c,a[2]),
        uint32_t(t.quantidade),__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS,0x358637bdu))),lds_norma_u6);
}
// R81: CORPO 69 com a árvore de norma_gemma_triton_draft (fc_draft_arvore.h) e cargas de 8 BF16: a lane
// virtual v soma x*x de i = 8v+(j%8)+(j/8)*2048 na ordem j (o bloco j/8 é contíguo, 16 bytes; n%8==0, então
// o bloco está todo dentro ou todo fora da máscara i<n); mesma redução DPP/LDS e mesma publicação por elemento,
// agora em blocos de 8 elementos contíguos por thread.
__device__ void executar_norma_draft_r81(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto w=c.vinculos[a[1].buffer];
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    uint16_t* y=gdn_bf16(c,a[2]);
    const uint32_t n=uint32_t(t.quantidade);
    const bool w_f32=w.dtype==uint32_t(TipoDado::F32);
    if(((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(y)|uintptr_t(w.endereco))&15u) || n%8u) {
        executar_norma_draft_u6(c,t);
        return;
    }
    MK_LDS_CORPO_F32(lds,0,17);
    const float eps=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS,0x358637bdu)));
    const uint32_t bloco=n<=4096u ? 4096u : 16384u,blocos8=bloco/256u/8u;
    for(uint32_t metade=0;metade<2;++metade) {
        const uint32_t v=threadIdx.x+128u*metade;
        float parcial=0.0f;
        for(uint32_t jb=0;jb<blocos8;++jb) {
            const uint32_t base=8u*v+jb*2048u;
            uint4 q4=make_uint4(0,0,0,0);
            if(base<n)q4=*reinterpret_cast<const uint4*>(x+base);
            const uint32_t pq[4]={q4.x,q4.y,q4.z,q4.w};
            #pragma unroll
            for(uint32_t e=0;e<8;++e) {
                const float xv=__uint_as_float(e%2u ? (pq[e/2]&0xffff0000u) : (pq[e/2]<<16));
                const float q=__fmul_rn(xv,xv);
                parcial=(jb==0 && e==0) ? q : __fadd_rn(parcial,q);
            }
        }
        for(uint32_t d=8;d;d/=2) {
            const float anterior=__shfl_up(parcial,d,16);
            if((threadIdx.x%16u)>=d)parcial=__fadd_rn(parcial,anterior);
        }
        if((threadIdx.x%16u)==15u)lds[metade*8u+threadIdx.x/16u]=parcial;
    }
    __syncthreads();
    if(!threadIdx.x) {
        float ondas[4];
        for(uint32_t o=0;o<4;++o)
            ondas[o]=__fadd_rn(__fadd_rn(lds[4*o+3],lds[4*o+2]),__fadd_rn(lds[4*o+1],lds[4*o]));
        const float total=__fadd_rn(__fadd_rn(ondas[0],ondas[2]),__fadd_rn(ondas[1],ondas[3]));
        lds[16]=__builtin_amdgcn_rsqf(__fadd_rn(eps,__fdiv_rn(total,float(n))));
    }
    __syncthreads();
    const float inv=lds[16];
    for(uint32_t i0=8u*threadIdx.x;i0<n;i0+=8u*blockDim.x) {
        const uint4 xq=*reinterpret_cast<const uint4*>(x+i0);
        const uint32_t px[4]={xq.x,xq.y,xq.z,xq.w};
        float wv[8];
        if(w_f32) {
            const float4 w0=*reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w.endereco)+i0),
                w1=*reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w.endereco)+i0+4);
            wv[0]=w0.x;wv[1]=w0.y;wv[2]=w0.z;wv[3]=w0.w;wv[4]=w1.x;wv[5]=w1.y;wv[6]=w1.z;wv[7]=w1.w;
        } else {
            const uint4 wq=*reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w.endereco)+i0);
            const uint32_t pw[4]={wq.x,wq.y,wq.z,wq.w};
            #pragma unroll
            for(uint32_t e=0;e<8;++e)wv[e]=__uint_as_float(e%2u ? (pw[e/2]&0xffff0000u) : (pw[e/2]<<16));
        }
        uint32_t out[4];
        #pragma unroll
        for(uint32_t q=0;q<4;++q) {
            const float x0=__uint_as_float(px[q]<<16),x1=__uint_as_float(px[q]&0xffff0000u);
            const uint16_t lo=bf16_triton_rne(__fmul_rn(__fadd_rn(wv[2*q],1.0f),__fmul_rn(inv,x0)));
            const uint16_t hi=bf16_triton_rne(__fmul_rn(__fadd_rn(wv[2*q+1],1.0f),__fmul_rn(inv,x1)));
            out[q]=uint32_t(lo)|(uint32_t(hi)<<16);
        }
        *reinterpret_cast<uint4*>(y+i0)=make_uint4(out[0],out[1],out[2],out[3]);
    }
    __syncthreads();  // lds reutilizável pela próxima tarefa da CTA
}
// ===== Prólogo do draft do MTP no regime a16 (PORTE-395 DRAFT-MTP, docs/PORTE-GFX1151-STUBS.md §9.draft) =====
// A forma a16 do CORPO 69 (norma) e do CORPO 66 (soma) sai do dtype F32 da entrada a0; as formas BF16 de antes
// seguem com os mesmos bits. As contas são as de draft_mtp/draft_a16_device.h (::draft_a16), que a prova isolada
// chama nos seus kernels. Os contratos usam só constantes do core (o harness de CPU dos predicados de device,
// runtime/harness_admissao_395.py, compila os contratos sem as primitivas); os corpos conferem a igualdade.
constexpr uint64_t DRAFT_A16_H=U6_HIDDEN,DRAFT_A16_RAMOS=dimensoes_modelo::HC_RAMOS,DRAFT_A16_LARGURA=DRAFT_A16_RAMOS*DRAFT_A16_H;

/**
 * Seletor da norma do draft a16: NORMA CORPO 69 com a entrada a0 num binding F32.
 *
 * @param c configuração do runtime
 * @param t tarefa (CORPO 69)
 * @return bool forma a16 pedida
 * @llmdoc A forma BF16 (contrato_norma_draft_u6) exige a0 BF16, então as duas não se sobrepõem.
 */
__device__ bool norma_draft_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::NORMA) && t.acessos_quantidade==3 &&
        ple_a16_tipo(c,c.acessos[t.acessos_inicio])==uint32_t(TipoDado::F32);
}

/**
 * Contrato da norma do draft a16 (pre_fc_norm_embedding 2560 / pre_fc_norm_hidden 10240).
 *
 * @param c configuração do runtime
 * @param t tarefa (norma_draft_a16_forma verdadeira; quantidade = largura da linha)
 * @return bool forma aceita
 * @llmdoc Uma linha por tarefa: a0 entrada F32 (r·q, q) alinhada a 16 B (a linha do embedding INT8 com HC = 1, ou o
 *   resíduo HC F32 [M][4][2560] do alvo ou do draft anterior); a1 peso Gemma BF16 (alinhado a 8 B) ou F32 (16 B)
 *   readonly [q] inteiro; a2 saída BF16 RNE (mesmo início de a0, alinhada a 8 B) num binding próprio, que é a entrada
 *   BF16 do FC W8A16 (CORPO 68). Gemma, eps 1e-6 (EPS_BITS), GRUPOS 1, sem flags, blockDim 128.
 */
__device__ bool contrato_norma_draft_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t q=t.quantidade;
    if((q!=DRAFT_A16_H && q!=DRAFT_A16_LARGURA) || t.flags || blockDim.x!=128 ||
       parametro(c,t,Parametro::GEMMA)!=1 || parametro(c,t,Parametro::EPS_BITS)!=PLE_A16_EPS_BITS ||
       parametro(c,t,Parametro::GRUPOS,1)!=1 || a[1].buffer>=c.nbuffers)return false;
    const auto w=c.vinculos[a[1].buffer];
    const bool w_f32=w.dtype==uint32_t(TipoDado::F32);
    if(!w_f32 && w.dtype!=uint32_t(TipoDado::BF16))return false;
    return ple_a16_faixa(c,a[0],1,TipoDado::F32,q,16) && inicio(a[0])%q==0 &&
        ple_a16_faixa(c,a[1],1,TipoDado(w.dtype),q,w_f32 ? 16 : 8) && !inicio(a[1]) && w.elementos==q && w.imutavel==1 &&
        ple_a16_faixa(c,a[2],2,TipoDado::BF16,q,8) && inicio(a[2])==inicio(a[0]) && a[2].buffer!=a[0].buffer &&
        a[2].buffer!=a[1].buffer;
}

/**
 * Norma do draft a16 de uma linha: y = RNE_BF16((x · 1/√(Σx²/q + eps)) · (1 + w)).
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_norma_draft_a16 aceito)
 * @return void
 * @llmdoc draft_a16::norma_linha<q> com os 4 parciais na FOLHA. Fora de linha: os corpos do core ficam abaixo dos
 *   VGPR que a ABI não manda salvar.
 */
__device__ __noinline__ void executar_norma_draft_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const auto w=c.vinculos[a[1].buffer];
    uint16_t* y=reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    const bool w_f32=w.dtype==uint32_t(TipoDado::F32);
    static_assert(DRAFT_A16_H==::draft_a16::OCULTO && DRAFT_A16_LARGURA==::draft_a16::LARGURA_HIDDEN &&
                  PLE_A16_EPS_BITS==::draft_a16::EPS_BITS && ::draft_a16::THREADS==128,
                  "contrato da norma do draft a16 com as constantes da primitiva");
    MK_LDS_FOLHA(float,parciais,0,4);
    if(t.quantidade==::draft_a16::OCULTO)
        ::draft_a16::norma_linha<::draft_a16::OCULTO>(x,reinterpret_cast<const void*>(w.endereco),w_f32,y,parciais);
    else ::draft_a16::norma_linha<::draft_a16::LARGURA_HIDDEN>(x,reinterpret_cast<const void*>(w.endereco),w_f32,y,
                                                               parciais);
}

/**
 * Seletor da soma do prólogo a16: SOMAR CORPO 66 com o fc_hidden a0 num binding F32.
 *
 * @param c configuração do runtime
 * @param t tarefa (CORPO 66)
 * @return bool forma a16 pedida
 * @llmdoc A forma BF16 (contrato_fundir_u6) exige a0 BF16.
 */
__device__ bool soma_draft_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::SOMAR) && t.acessos_quantidade==3 &&
        ple_a16_tipo(c,c.acessos[t.acessos_inicio])==uint32_t(TipoDado::F32);
}

/**
 * Contrato da soma do prólogo a16 (X0 = fc_hidden + fc_embedding por ramo, F32).
 *
 * @param c configuração do runtime
 * @param t tarefa (soma_draft_a16_forma verdadeira; requisicao = linha r)
 * @return bool forma aceita
 * @llmdoc a0 fc_hidden F32 (r·4H, 4H), a1 fc_embedding F32 (r·H, H), a2 X0 F32 (r·4H, 4H) num binding próprio, que é
 *   o resíduo F32 da camada 48 (NORMA CORPO 1 do HC W8A16); os três alinhados a 16 B. HC 4, HIDDEN 2560, blockDim
 *   128 (somar_linha anda os 2560 grupos de 4 com passo 128).
 */
__device__ bool contrato_soma_draft_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t h=DRAFT_A16_H,w=DRAFT_A16_LARGURA;
    if(t.requisicao<0 || blockDim.x!=128 || parametro(c,t,Parametro::HC)!=DRAFT_A16_RAMOS ||
       parametro(c,t,Parametro::HIDDEN)!=h)
        return false;
    const uint64_t r=uint64_t(t.requisicao);
    return ple_a16_faixa(c,a[0],1,TipoDado::F32,w,16) && inicio(a[0])==r*w &&
        ple_a16_faixa(c,a[1],1,TipoDado::F32,h,16) && inicio(a[1])==r*h &&
        ple_a16_faixa(c,a[2],2,TipoDado::F32,w,16) && inicio(a[2])==r*w &&
        a[2].buffer!=a[0].buffer && a[2].buffer!=a[1].buffer;
}

/**
 * Soma do prólogo a16 de uma linha (draft_a16::somar_linha).
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_soma_draft_a16 aceito)
 * @return void
 * @llmdoc Fora de linha, sem LDS.
 */
__device__ __noinline__ void executar_soma_draft_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const auto base=[&](uint32_t i){ return reinterpret_cast<float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]); };
    static_assert(DRAFT_A16_H==::draft_a16::OCULTO && DRAFT_A16_LARGURA==::draft_a16::LARGURA_HIDDEN &&
                  DRAFT_A16_RAMOS==::draft_a16::RAMOS,"contrato da soma do draft a16 com as constantes da primitiva");
    ::draft_a16::somar_linha(base(0),base(1),base(2));
}

// ===== Seleção do hidden do aceito no regime a16 (PORTE-395 DRAFT-M4) =====
// O resíduo HC do alvo no a16 é F32 [M][4][2560] (valores BF16, saída do hc_combine), e é ele que a norma 69 de
// 10240 do draft lê. A forma F32 do CORPO 65 copia a linha aceita desse resíduo: os bits do index_select da F5.

/**
 * Seletor da seleção do hidden a16: COPIAR CORPO 65 com a origem a0 num binding F32.
 *
 * @param c configuração do runtime
 * @param t tarefa (CORPO 65)
 * @return bool forma a16 pedida
 * @llmdoc A forma BF16 (contrato_selecionar_u6) exige a0 BF16, então as duas não se sobrepõem.
 */
__device__ bool selecionar_draft_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::COPIAR) && t.acessos_quantidade==3 &&
        ple_a16_tipo(c,c.acessos[t.acessos_inicio])==uint32_t(TipoDado::F32);
}

/**
 * Parte de descritor do contrato da seleção do hidden a16 (classe DESCRITOR_E_VIVA, como a forma BF16).
 *
 * @param c configuração do runtime
 * @param t tarefa (selecionar_draft_a16_forma verdadeira; requisicao = b)
 * @return bool descritor aceito
 * @llmdoc a0 resíduo F32 do alvo (b·T·W, T·W), a1 num_bonus I32 (b), a2 destino F32 (b·W, W) num binding próprio,
 *   W = 4 × 2560 e T = TAMANHO de 2 a 4, b < 8; a0 e a2 alinhados a 16 B (a cópia é por blocos de 16 B). Só
 *   metadados: o valor de num_bonus é a parte viva (p2_selecionar_u6_vivo, a mesma da forma BF16).
 */
__device__ bool contrato_selecionar_draft_a16_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::TAMANHO),w=parametro(c,t,Parametro::DIM);
    if(T<2 || T>4 || w!=DRAFT_A16_LARGURA || t.requisicao<0 || t.requisicao>=8)return false;
    const uint64_t b=uint64_t(t.requisicao);
    return ple_a16_faixa(c,a[0],1,TipoDado::F32,T*w,16) && inicio(a[0])==b*T*w &&
        gdn_span(c,a[1],1,TipoDado::I32,1) && inicio(a[1])==b &&
        ple_a16_faixa(c,a[2],2,TipoDado::F32,w,16) && inicio(a[2])==b*w && a[0].buffer!=a[2].buffer;
}

/**
 * Contrato da seleção do hidden a16: descritor e num_bonus em [0, T).
 *
 * @param c configuração do runtime
 * @param t tarefa (selecionar_draft_a16_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Lê o num_bonus gravado pela verificação (CORPO 64), como contrato_selecionar_u6.
 */
__device__ bool contrato_selecionar_draft_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(!contrato_selecionar_draft_a16_descritor(c,t))return false;
    const int32_t nb=u6_aceite(c,c.acessos[t.acessos_inicio+1]);
    return nb>=0 && uint64_t(nb)<parametro(c,t,Parametro::TAMANHO);
}

/**
 * Seleção do hidden a16: destino = linha num_bonus do resíduo F32 da requisição, cópia de bits.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_selecionar_draft_a16 aceito)
 * @return void
 * @llmdoc A cópia de 16 B por lane de ancora_copiar16 (W·4 / 16 = 2560 blocos); o contrato garante o alinhamento
 *   de 16 B de a0 e a2, e a linha tem W·4 bytes (múltiplo de 16), então ancora_copiar16 sempre aceita os ponteiros.
 */
__device__ __noinline__ void executar_selecionar_draft_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t w=DRAFT_A16_LARGURA,nb=uint64_t(u6_aceite(c,a[1]));
    const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0])+nb*w;
    float* y=reinterpret_cast<float*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    static_assert(DRAFT_A16_LARGURA*sizeof(float)%16==0,"linha do resíduo a16 em blocos de 16 B");
    ancora_copiar16(reinterpret_cast<const uint16_t*>(x),reinterpret_cast<uint16_t*>(y),uint32_t(w*sizeof(float)/16));
}
__device__ bool validar_saida_composta(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo) {
    switch(corpo) {
    case 60: return contrato_embedding_u6(c,t);
    case 61:
        if(t.opcode==uint32_t(Opcode::GEMM_PARCIAL))return contrato_poda2_faixa_u6(c,t);     // PODA-2 nível 1
        if(t.opcode==uint32_t(Opcode::ARGMAX_PARCIAL))return contrato_poda_refazer_u6(c,t);  // nível 2 (acessos da §164)
        if(t.quantidade==U6_P4_LARGA || t.quantidade==U6_P4_ESTREITA ||
           t.quantidade==U6_PODADA_LARGA || t.quantidade==U6_PODADA_ESTREITA)
            return contrato_head_faixa_w8a16(c,t);  // PORTE-395 INTEG: faixa P4 W8A16 (F3-saída) e cabeça podada
        return t.quantidade==U6_FAIXA_HEAD || U6_VR_FORMA(t.quantidade)
                    ? contrato_head_faixa_u6(c,t) : contrato_head_u6(c,t);  // P4-CABECA-DRAFT
    case 62: return contrato_argmax_parcial_u6(c,t);
    case 63: return t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS) ? contrato_poda2_lista_u6(c,t) : contrato_argmax_u6(c,t);
    case 64: return contrato_verificar_u6(c,t);
    case 65: return selecionar_draft_a16_forma(c,t) ? contrato_selecionar_draft_a16(c,t) : contrato_selecionar_u6(c,t);  // DRAFT-M4 a16
    case 66: return soma_draft_a16_forma(c,t) ? contrato_soma_draft_a16(c,t) : contrato_fundir_u6(c,t);  // DRAFT-MTP a16
    case 67: return contrato_ids_draft_u6(c,t);
    case 68: return contrato_fc_draft_w8a16(c,t);  // PORTE-395 INTEG: FC do MTP W8A16 (F3-saída)
    case 69: return norma_draft_a16_forma(c,t) ? contrato_norma_draft_a16(c,t) : contrato_norma_draft_u6(c,t);  // DRAFT-MTP a16
    default: return false;
    }
}
// F2-HEAD-RAPIDO: o despacho U6 continua inlinado (a chamada noinline da faixa mudava a decisão
// do inliner no entrypoint `persistente`: 1 845 spills VGPR); a faixa fica numa função própria.
__device__ __attribute__((always_inline)) inline bool executar_saida_composta(const ConfigRuntime&,const TarefaGPU&,uint64_t);
__device__ bool executar_saida_composta(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo) {
#define MK_SAI_NI
#include "saida_despacho_corpos.inc"
#undef MK_SAI_NI
}
