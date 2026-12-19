// PORTE-395 INTEG (gfx1151): recorrência da GDN (conv1d curta + regra delta + norma RMS e porta) como tarefas do kernel
// persistente, com a conta da primitiva da F3-GDN (f3_gdn::recorrencia_cabeca<T, 4>) repartida pelo CTA de 128 threads,
// sobre o estado ReplaySSM exato do 395.
//
// Responsabilidades:
// - três formas de tarefa, todas com ENTRADA_ISOLADA 7: CONV-QK (CONVOLUCAO CORPO 6, uma por requisição b e cabeça K),
//   COLUNAS (GDN_ATUALIZAR CORPO 9, uma por requisição, cabeça V h e grupo c de 32 colunas V) e PORTA (GDN_GATE
//   CORPO 11, uma por requisição e cabeça V);
// - fonte de dados no core: saída FP32 do in_proj W8A16 (a do regime a16 da F5) na ordem de produção qkv|z|b|a (a
//   primitiva lê FP32 qkv|z|a|b; a ordem é só o índice da coluna), histórico da conv num anel por canal e estado
//   ReplaySSM exato (checkpoint FP32 + registros FP32 por token num anel);
// - rollback do MTP sem cópia de estado: os registros e as entradas da conv dos tokens rejeitados ficam fora da faixa
//   válida que o host passa no controle do passo seguinte.
//
// Repartição (por que não recorrencia_cabeca direto): a primitiva pede um bloco de 128·P threads com P ≥ 2; o CTA do
// core tem 128. Com P = 1 o estado (128 VGPRs) e a conta passam de 144 VGPRs, e a função fora de linha salva os VGPRs
// callee-saved em scratch (248 VGPRs e 324 B/lane medidos; o kernel ia a 644 B de scratch). A partição de P = 4 já é
// por grupos de 32 colunas: as waves (parte, 32 colunas) de um grupo só se falam por Sᵀk e Sᵀq, e a norma RMS é a
// soma, em ordem, das somas de wave de cada grupo. Aqui cada grupo é uma tarefa (as 4 waves = as 4 partes de k), a
// conv de q/k é uma tarefa por cabeça K (a mesma conta que cada thread da primitiva repete) e a porta soma as 4 somas
// de wave na ordem da primitiva. Cada valor sai da mesma sequência de operações FP32 de recorrencia_cabeca<T, 4>
// (somar zeros nas waves vazias da primitiva não muda a soma): bits iguais, conferidos na GPU por
// integ/prova_integ_gdn.hip.
//
// Estado ReplaySSM exato (docs/PORTE-GFX1151-STUBS.md §9.gdnrec): checkpoint FP32 por (b, h, c) [128 linhas][32 colunas]
// e um anel de CAP registros de token: k bruto da conv por cabeça K [128], erro por coluna [32] e o fator de
// decaimento. Reaplicar um registro é S ← S·decai e S ← fma(k, erro, S), as duas operações que a primitiva faz no
// token que o gravou, com os mesmos floats: o estado reconstruído é bit a bit o estado plano da primitiva.
//
// Controle do passo, I32 [B][4] escrito pelo host: {ini, w, modo, p}. Registros válidos nas posições (ini + r) mod CAP,
// r < w. Modo 0: os T registros novos vão para (ini + w + t) mod CAP (exige T ≤ 4 e w + T ≤ CAP). Modo 1: igual, mas
// os w registros são dobrados no checkpoint antes dos tokens (o host passa a ini + w, w = aceitos). Modo 2 (prefill):
// grava o estado final no checkpoint, sem registros (o host zera w). Histórico da conv no anel de 8 valores por canal,
// posições (p + i) mod 8, i < 3; nos modos 0/1 as T entradas novas vão para (p + 3 + t) mod 8 (o host passa a
// p + aceitos), no modo 2 os 3 valores finais vão para (p + 3 + i) mod 8 (o host passa a p + 3). Nenhuma escrita cai na
// faixa que outra tarefa do mesmo passo lê.
//
// Caminho curto (T ≤ 4: o verify do MTP e o decode M1): cada tarefa é uma cadeia curta de idas à memória, e o nível das
// COLUNAS (192 tarefas em 80 CTAs, 3 rodadas por camada) fica no caminho crítico. Com T ≤ 4 as COLUNAS e a PORTA pedem
// tudo o que vão ler antes da primeira espera, por endereços sempre válidos (token u & (T − 1), registro r < w ou 0) e
// sem carga condicional; as COLUNAS publicam na LDS, antes do laço, os registros, q, k, as somas de wave dos quadrados
// e as entradas v/a/b dos tokens (a wave u carrega as do token u), e o laço fica com 2 barreiras só de LDS por token.
// As contas e a ordem de cada soma são as do caminho T > 4 (modo 2 do prefill), que segue o texto de sempre.
// Contenção de registradores (ISA): executar_decode e executar chamam estes corpos direto, e o backend aloca o
// chamador pela máscara de registradores que cada corpo destrói (IPRA). Cada corpo destrói exatamente os registradores
// do chamador que o caminho T > 4 dele destrói: o caminho curto é escrito para caber neles (sem vetor indexado em tempo
// de execução, sem máscara de carga viva) e GDN_REC_DESTROI completa a máscara com os que ele não usa; assim os
// chamadores não mudam. A CONV-QK fica sem caminho curto: com as entradas dos 4 tokens em voo, a alocação dela sai da
// máscara. Se um corpo mudar, a lista dele tem de ser refeita pela ISA (scripts/registros_funcao.py da
// verify-gdnrec-r2).
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por operacoes.h depois de gdn_densa_w8a16.h, dentro de megakernel::operadores; as funções auxiliares
//   da primitiva (::f3_gdn) entram no topo do persistente.hip, fora de namespace. Leiautes no contrato de cada forma.
#pragma once
#include "dimensoes_modelo.h"

/** ENTRADA_ISOLADA das três formas. */
inline constexpr uint64_t GDN_REC_ENTRADA=7;
/** Classes da forma (gdn_rec_forma). */
inline constexpr uint32_t GDN_REC_CONV=1,GDN_REC_COLUNAS=2,GDN_REC_PORTA=3;
/** Valores por canal no anel da conv: 3 de histórico + até 4 entradas novas (MTP) + 1. */
inline constexpr int GDN_REC_ANEL=8;
/** Maior T com registros (o passo do MTP). */
inline constexpr int GDN_REC_T_REGISTROS=4;
/** Maior anel de registros por (b, h). */
inline constexpr int GDN_REC_CAP_MAX=16;
/** Floats por token e grupo na saída parcial: 32 valores de o e a soma de wave de o². */
inline constexpr int GDN_REC_PARCIAL=33;
/** Linhas do in_proj na ordem de produção: qkv 10240 | z 6144 | b 48 | a 48. */
inline constexpr int GDN_REC_LINHA_Z=dimensoes_modelo::GDN_CANAIS_CONV,GDN_REC_LINHA_B=dimensoes_modelo::GDN_LINHA_PORTAS,
                     GDN_REC_LINHA_A=dimensoes_modelo::GDN_LINHA_PORTAS+dimensoes_modelo::GDN_CABECAS_V,
                     GDN_REC_LINHAS=dimensoes_modelo::GDN_LINHAS_ENTRADA;
/** Acessos das formas CONV-QK e COLUNAS; a PORTA tem 3 + T. */
inline constexpr uint32_t GDN_REC_CONV_ACESSOS=7,GDN_REC_COLUNAS_ACESSOS=12;

/**
 * Classe da recorrência W8A16 pela forma (opcode, CORPO, ENTRADA_ISOLADA 7 e contagem de acessos).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return 0 (outra forma) ou GDN_REC_CONV / GDN_REC_COLUNAS / GDN_REC_PORTA
 * @llmdoc Testada antes das outras formas dos CORPOS 6, 9 e 11 (que escolhem por ENTRADA_ISOLADA ≥ 2 ou por contagem
 *   de acessos).
 */
__device__ inline uint32_t gdn_rec_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    if(parametro(c,t,Parametro::ENTRADA_ISOLADA)!=GDN_REC_ENTRADA)return 0;
    const uint64_t corpo=parametro(c,t,Parametro::CORPO);
    if(t.opcode==uint32_t(Opcode::CONVOLUCAO) && corpo==6 && t.acessos_quantidade==GDN_REC_CONV_ACESSOS)return GDN_REC_CONV;
    if(t.opcode==uint32_t(Opcode::GDN_ATUALIZAR) && corpo==9 && t.acessos_quantidade==GDN_REC_COLUNAS_ACESSOS)
        return GDN_REC_COLUNAS;
    if(t.opcode==uint32_t(Opcode::GDN_GATE) && corpo==11 &&
       t.acessos_quantidade==3u+uint32_t(parametro(c,t,Parametro::TAMANHO)))return GDN_REC_PORTA;
    return 0;
}

/**
 * Parâmetros comuns das três formas.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param T saída: tokens por requisição
 * @param B saída: requisições
 * @return bool T ∈ {1, 4, 16, 32, 64}, M = B·T ≤ 64, 0 ≤ requisicao < B, blockDim 128
 * @llmdoc O mesmo T e B em todas as tarefas da camada.
 */
__device__ inline bool gdn_rec_parametros(const ConfigRuntime& c,const TarefaGPU& t,uint64_t& T,uint64_t& B) {
    T=parametro(c,t,Parametro::TAMANHO); B=parametro(c,t,Parametro::PARTES);
    const uint64_t M=parametro(c,t,Parametro::M);
    return (T==1 || T==4 || T==16 || T==32 || T==64) && B && M==B*T && M<=64 && t.requisicao>=0 &&
           uint64_t(t.requisicao)<B && blockDim.x==128u;
}

/**
 * Binding readonly F32 inteiro de n elementos, lido desde o início.
 *
 * @param c configuração @param a acesso @param n elementos
 * @return bool
 * @llmdoc Pesos fixos da camada (conv, A_log, dt_bias, norma).
 */
__device__ inline bool gdn_rec_peso(const ConfigRuntime& c,const AcessoGPU& a,uint64_t n) {
    return gdn_span(c,a,1,TipoDado::F32,n) && !inicio(a) && c.vinculos[a.buffer].imutavel &&
           c.vinculos[a.buffer].elementos==n && !(c.vinculos[a.buffer].endereco&15u);
}

/**
 * Contrato das três formas.
 *
 * @param c configuração do runtime
 * @param t tarefa (requisicao = b; cabeca = cabeça K na CONV-QK e cabeça V nas outras; inicio = 32·c nas COLUNAS)
 * @param classe gdn_rec_forma
 * @return bool forma, parâmetros e bindings conferem
 * @llmdoc Parâmetros: M = B·T, TAMANHO T, PARTES B, CONTEXTO CAP (1..16; CONV-QK e COLUNAS), EPS_BITS (PORTA).
 *   Leiautes (elementos): in_proj F32 [M][16480]; controle I32 [B][4]; anel da conv F32 [B][10240][8]; registros de k
 *   F32 [B][16][CAP][128]; qk F32 [B][16][T][256] (q | k da cabeça K por token); checkpoint F32 [B][48][4][128][32];
 *   registros de erro F32 [B][48][4][CAP][32]; decaimentos F32 [B][48][4][CAP]; parcial F32 [B][48][4][T][33];
 *   saída BF16 [M][6144].
 *   CONV-QK (b, kh): a0 in_proj LER (linhas da requisição), a1 peso da conv [10240][4], a2 controle LER (b·4, 4),
 *   a3/a4 anel dos canais q/k da cabeça LER_GRAVAR, a5 registros de k da cabeça LER_GRAVAR, a6 qk da cabeça GRAVAR.
 *   COLUNAS (b, h, c): a0 in_proj LER, a1 peso da conv, a2 A_log, a3 dt_bias, a4 controle LER, a5 anel dos 32 canais
 *   v do grupo LER_GRAVAR, a6 qk da cabeça K h/3 LER, a7 registros de k da cabeça K LER, a8 checkpoint do grupo,
 *   a9 registros de erro do grupo, a10 decaimentos do grupo (LER_GRAVAR), a11 parcial do grupo GRAVAR.
 *   PORTA (b, h): a0 parcial dos 4 grupos LER, a1 in_proj LER (z), a2 peso da norma [128], a[3+t] saída GRAVAR (linha
 *   b·T + t, colunas h·128..h·128+127, mesmo buffer).
 */
__device__ bool contrato_gdn_rec(const ConfigRuntime& c,const TarefaGPU& t,uint32_t classe) {
    const auto* a=c.acessos+t.acessos_inicio;
    uint64_t T,B;
    if(!classe || !gdn_rec_parametros(c,t,T,B))return false;
    const uint64_t b=uint64_t(t.requisicao),M=B*T,cap=parametro(c,t,Parametro::CONTEXTO);
    auto el=[&](uint32_t i){return c.vinculos[a[i].buffer].elementos;};
    auto proj=[&](uint32_t i){return gdn_span(c,a[i],1,TipoDado::F32,T*GDN_REC_LINHAS) &&
                                     inicio(a[i])==b*T*GDN_REC_LINHAS && el(i)==M*GDN_REC_LINHAS;};
    auto ctl=[&](uint32_t i){return gdn_span(c,a[i],1,TipoDado::I32,4) && inicio(a[i])==b*4 && el(i)==B*4;};
    auto distintos=[&](uint32_t de,uint32_t ate){  // buffers de a[de..ate] distintos entre si e dos anteriores
        for(uint32_t i=de;i<=ate;++i)for(uint32_t k=0;k<i;++k)if(a[i].buffer==a[k].buffer)return false;
        return true;};
    if(classe==GDN_REC_PORTA) {
        if(t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V)return false;
        const uint64_t rh=b*dimensoes_modelo::GDN_CABECAS_V+uint64_t(t.cabeca),q=4*T*GDN_REC_PARCIAL;
        if(!gdn_span(c,a[0],1,TipoDado::F32,q) || inicio(a[0])!=rh*q || el(0)!=B*dimensoes_modelo::GDN_CABECAS_V*q ||
           !proj(1) || !gdn_rec_peso(c,a[2],128))return false;
        for(uint64_t r=0;r<T;++r) {
            const auto o=a[3+r];
            if(o.buffer!=a[3].buffer || !gdn_span(c,o,2,TipoDado::BF16,128) ||
               inicio(o)!=(b*T+r)*dimensoes_modelo::GDN_DIM_V+uint64_t(t.cabeca)*128)return false;
        }
        return el(3)==M*dimensoes_modelo::GDN_DIM_V && distintos(3,3);
    }
    if(!cap || cap>uint64_t(GDN_REC_CAP_MAX))return false;
    if(classe==GDN_REC_CONV) {
        if(t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_QK)return false;
        const uint64_t kh=uint64_t(t.cabeca),rk=b*dimensoes_modelo::GDN_CABECAS_QK+kh,an=128*GDN_REC_ANEL;
        return proj(0) && gdn_rec_peso(c,a[1],dimensoes_modelo::GDN_CANAIS_CONV*4) && ctl(2) &&
               gdn_span(c,a[3],3,TipoDado::F32,an) &&
               inicio(a[3])==(b*dimensoes_modelo::GDN_CANAIS_CONV+kh*128)*GDN_REC_ANEL &&
               el(3)==B*dimensoes_modelo::GDN_CANAIS_CONV*GDN_REC_ANEL && a[4].buffer==a[3].buffer &&
               gdn_span(c,a[4],3,TipoDado::F32,an) &&
               inicio(a[4])==(b*dimensoes_modelo::GDN_CANAIS_CONV+dimensoes_modelo::GDN_DIM_QK+kh*128)*GDN_REC_ANEL &&
               gdn_span(c,a[5],3,TipoDado::F32,cap*128) && inicio(a[5])==rk*cap*128 &&
               el(5)==B*dimensoes_modelo::GDN_CABECAS_QK*cap*128 &&
               gdn_span(c,a[6],2,TipoDado::F32,T*256) && inicio(a[6])==rk*T*256 &&
               el(6)==B*dimensoes_modelo::GDN_CABECAS_QK*T*256 &&
               distintos(5,6) && a[3].buffer!=a[0].buffer && a[3].buffer!=a[1].buffer && a[3].buffer!=a[2].buffer;
    }
    // COLUNAS
    if(t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V || t.inicio%32 || t.inicio>=128 || t.quantidade!=32 ||
       parametro(c,t,Parametro::HEADS_V)!=dimensoes_modelo::GDN_CABECAS_V)return false;
    const uint64_t h=uint64_t(t.cabeca),g=t.inicio/32,
        rk=b*dimensoes_modelo::GDN_CABECAS_QK+h/dimensoes_modelo::GDN_V_POR_QK,
        rg=(b*dimensoes_modelo::GDN_CABECAS_V+h)*4+g;
    return proj(0) && gdn_rec_peso(c,a[1],dimensoes_modelo::GDN_CANAIS_CONV*4) &&
           gdn_rec_peso(c,a[2],dimensoes_modelo::GDN_CABECAS_V) && gdn_rec_peso(c,a[3],dimensoes_modelo::GDN_CABECAS_V) &&
           ctl(4) &&
           gdn_span(c,a[5],3,TipoDado::F32,32*GDN_REC_ANEL) &&
           inicio(a[5])==(b*dimensoes_modelo::GDN_CANAIS_CONV+(2*dimensoes_modelo::GDN_DIM_QK)+h*128+g*32)*GDN_REC_ANEL &&
           el(5)==B*dimensoes_modelo::GDN_CANAIS_CONV*GDN_REC_ANEL &&
           gdn_span(c,a[6],1,TipoDado::F32,T*256) && inicio(a[6])==rk*T*256 &&
           el(6)==B*dimensoes_modelo::GDN_CABECAS_QK*T*256 &&
           gdn_span(c,a[7],1,TipoDado::F32,cap*128) && inicio(a[7])==rk*cap*128 &&
           el(7)==B*dimensoes_modelo::GDN_CABECAS_QK*cap*128 &&
           gdn_span(c,a[8],3,TipoDado::F32,128*32) && inicio(a[8])==rg*128*32 &&
           el(8)==B*dimensoes_modelo::GDN_CABECAS_V*4*128*32 &&
           gdn_span(c,a[9],3,TipoDado::F32,cap*32) && inicio(a[9])==rg*cap*32 &&
           el(9)==B*dimensoes_modelo::GDN_CABECAS_V*4*cap*32 &&
           gdn_span(c,a[10],3,TipoDado::F32,cap) && inicio(a[10])==rg*cap &&
           el(10)==B*dimensoes_modelo::GDN_CABECAS_V*4*cap &&
           gdn_span(c,a[11],2,TipoDado::F32,T*GDN_REC_PARCIAL) && inicio(a[11])==rg*T*GDN_REC_PARCIAL &&
           el(11)==B*dimensoes_modelo::GDN_CABECAS_V*4*T*GDN_REC_PARCIAL && distintos(8,11) && a[5].buffer!=a[0].buffer &&
           a[5].buffer!=a[4].buffer && a[5].buffer!=a[6].buffer && a[5].buffer!=a[7].buffer;
}

/** Controle do passo de uma requisição (ver o cabeçalho do arquivo). */
struct GdnRecControle { int ini, w, modo, p; };

/**
 * Lê e confere o controle do passo.
 *
 * @param c configuração do runtime
 * @param a acesso do controle
 * @param T tokens do passo
 * @param cap anel de registros
 * @param r saída
 * @return bool controle válido; inválido grava DESCRITOR_INVALIDO (thread 0) e a tarefa não faz nada
 * @llmdoc Dado dinâmico (escrito pelo host a cada passo): conferido em cada tarefa, nunca um passo em silêncio.
 */
__device__ inline bool gdn_rec_controle(const ConfigRuntime& c,const AcessoGPU& a,int T,int cap,GdnRecControle& r) {
    const int32_t* v=reinterpret_cast<const int32_t*>(c.vinculos[a.buffer].endereco)+inicio(a);
    r={v[0],v[1],v[2],v[3]};
    const bool ok=r.ini>=0 && r.ini<cap && r.w>=0 && r.w<=cap && r.modo>=0 && r.modo<=2 && r.p>=0 &&
                  r.p<GDN_REC_ANEL && (r.modo==2 || (T<=GDN_REC_T_REGISTROS && r.w+T<=cap));
    if(!ok && !threadIdx.x)atomicCAS(&c.controle->erro,0u,uint32_t(ErroRuntime::DESCRITOR_INVALIDO));
    return ok;
}

/**
 * Quadrado sem contração com a soma seguinte.
 *
 * @param x valor
 * @return x·x arredondado em FP32
 * @llmdoc Na primitiva o quadrado passa por um select (parte == 0 ? x·x : 0) antes da primeira soma da borboleta, e o
 *   compilador não o funde num FMA; aqui todas as threads contribuem, sem o select, e o x·x seguido da soma viraria
 *   FMA (outro arredondamento). O pragma tira a contração só desta multiplicação.
 */
__device__ __forceinline__ float gdn_rec_quadrado(float x) {
    #pragma clang fp contract(off)
    return x*x;
}

/**
 * Conv curta de um canal num token: a expressão de recorrencia_cabeca, com o histórico avançado.
 *
 * @param hist histórico (mais antigo primeiro), avançado no lugar
 * @param wc os 4 pesos do canal
 * @param novo entrada do token
 * @return s·sigmoid(s)
 * @llmdoc Mesma ordem: hist0·w0, fma(hist1, w1), fma(hist2, w2), fma(novo, w3).
 */
__device__ __forceinline__ float gdn_rec_conv(float (&hist)[3],const float (&wc)[4],float novo) {
    float s=hist[0]*wc[0];
    s=__builtin_fmaf(hist[1],wc[1],s);
    s=__builtin_fmaf(hist[2],wc[2],s);
    s=__builtin_fmaf(novo,wc[3],s);
    hist[0]=hist[1]; hist[1]=hist[2]; hist[2]=novo;
    return s*::f3_gdn::sigmoide(s);
}

/**
 * Carrega o histórico de um canal do anel e os 4 pesos da conv.
 *
 * @param anel anel do canal [8]
 * @param p início do histórico
 * @param peso pesos da conv do canal [4]
 * @param hist saída (3 valores)
 * @param wc saída (4 pesos)
 * @return void
 * @llmdoc Posições (p + i) mod 8.
 */
__device__ __forceinline__ void gdn_rec_hist(const float* anel,int p,const float* peso,float (&hist)[3],float (&wc)[4]) {
    #pragma unroll
    for(int i=0;i<3;++i)hist[i]=anel[(p+i)&(GDN_REC_ANEL-1)];
    const float4 w4=*reinterpret_cast<const float4*>(peso);
    wc[0]=w4.x; wc[1]=w4.y; wc[2]=w4.z; wc[3]=w4.w;
}

/**
 * Grava o anel de um canal no fim do passo.
 *
 * @param anel anel do canal [8]
 * @param ctl controle do passo
 * @param hist histórico final
 * @param proj in_proj da requisição (linha do token 0) @param canal coluna do canal
 * @param T tokens do passo
 * @return void
 * @llmdoc Modos 0/1: as T entradas em (p + 3 + t) mod 8; modo 2: os 3 finais em (p + 3 + i) mod 8. As posições
 *   (p + i), i < 3, que as outras tarefas do passo leem, não são tocadas.
 */
__device__ __forceinline__ void gdn_rec_gravar_anel(float* anel,const GdnRecControle& ctl,const float (&hist)[3],
                                                   const float* proj,int canal,int T) {
    if(ctl.modo==2) {
        #pragma unroll
        for(int i=0;i<3;++i)anel[(ctl.p+3+i)&(GDN_REC_ANEL-1)]=hist[i];
    } else {
        for(int u=0;u<T;++u)
            anel[(ctl.p+3+u)&(GDN_REC_ANEL-1)]=proj[size_t(u)*GDN_REC_LINHAS+canal];
    }
}

/**
 * Token cujas entradas a posição u (0..3) do caminho curto carrega.
 *
 * @param u posição (0 ≤ u < GDN_REC_T_REGISTROS)
 * @param T tokens do passo (1 ≤ T ≤ GDN_REC_T_REGISTROS)
 * @return int u & (T − 1): u com T = 4, 0 com T = 1; sempre < T
 * @llmdoc Endereço sempre válido sem carga condicional (máscara de exec viva custa SGPR). As posições u ≥ T só repetem
 *   um token válido e nunca chegam a uma saída.
 */
__device__ __forceinline__ int gdn_rec_token(int u,int T) {
    return u&(T-1);
}

/**
 * Posição (ini + r) mod CAP no anel de registros, sem divisão.
 *
 * @param ini início dos registros válidos (0 ≤ ini < cap)
 * @param r índice (0 ≤ r < cap)
 * @param cap CAP
 * @return int a mesma posição de (ini + r) % cap
 * @llmdoc Só vale com ini e r em [0, cap): gdn_rec_controle garante ini e w ≤ cap, e o chamador passa r < w ou 0.
 */
__device__ __forceinline__ int gdn_rec_posicao(int ini,int r,int cap) {
    const int s=ini+r;
    return s>=cap ? s-cap : s;
}

/**
 * Barreira do CTA que espera só a LDS (s_waitcnt lgkmcnt(0) + s_barrier).
 *
 * @return void
 * @llmdoc O padrão de b_ativ_hc.h e prefill_recorrencias/gdn_blocos.h: as waves da tarefa só se falam pela LDS, então
 *   não é preciso esperar as gravações globais (o __syncthreads do gfx11 em modo WGP espera o vscnt) nem drenar as
 *   cargas em voo. O clobber de memória impede o compilador de mover acessos através dela. A publicação da tarefa
 *   (despacho_r57.h) continua esperando as gravações antes de soltar a bandeira.
 */
__device__ __forceinline__ void gdn_rec_barreira_lds() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/**
 * Declara destruídos registradores do chamador que o corpo não usa (ver "Contenção de registradores" no cabeçalho).
 *
 * @param ... nomes de registrador ("s28", "v196", …)
 * @return void
 * @llmdoc asm vazio, sem instrução: só completa a máscara de registradores que a IPRA dá ao chamador, para ela sair
 *   igual à do caminho T > 4 do corpo. Só registradores salvos pelo chamador (s0–s29, v0–v39, v48–v55, …); um
 *   salvo pelo chamado viraria salvamento em pilha. A prova de CPU troca a macro por nada.
 */
#ifndef GDN_REC_DESTROI
#define GDN_REC_DESTROI(...) asm volatile("" ::: __VA_ARGS__)
#endif

/**
 * CONV-QK: conv curta dos canais q e k de uma cabeça K para os T tokens, saída FP32 e registros de k.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_rec, classe GDN_REC_CONV)
 * @return void
 * @llmdoc Thread j = linha j da cabeça K: os canais q (kh·128 + j) e k (2048 + kh·128 + j), a mesma conta que cada
 *   thread (j, parte) de recorrencia_cabeca faz. Nos modos 0/1 o k bruto vai para o anel de registros da cabeça K.
 */
static __device__ __noinline__ void executar_gdn_rec_conv(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const int T=int(parametro(c,t,Parametro::TAMANHO)),cap=int(parametro(c,t,Parametro::CONTEXTO));
    GdnRecControle ctl;
    if(!gdn_rec_controle(c,a[2],T,cap,ctl))return;
    auto f32=[&](uint32_t i){return reinterpret_cast<float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    const float* proj=f32(0);
    const float* peso=f32(1);
    const int j=int(threadIdx.x),kh=t.cabeca;
    const int canal[2]={kh*128+j,dimensoes_modelo::GDN_DIM_QK+kh*128+j};
    float* anel[2]={f32(3)+j*GDN_REC_ANEL,f32(4)+j*GDN_REC_ANEL};
    float* kreg=f32(5);
    float* qk=f32(6);
    float hist[2][3],wc[2][4];
    #pragma unroll
    for(int q=0;q<2;++q)gdn_rec_hist(anel[q],ctl.p,peso+size_t(canal[q])*4,hist[q],wc[q]);
    #pragma unroll 1
    for(int u=0;u<T;++u) {
        float v[2];
        #pragma unroll
        for(int q=0;q<2;++q)
            v[q]=gdn_rec_conv(hist[q],wc[q],proj[size_t(u)*GDN_REC_LINHAS+canal[q]]);
        qk[u*256+j]=v[0];
        qk[u*256+128+j]=v[1];
        if(ctl.modo!=2)kreg[((ctl.ini+ctl.w+u)%cap)*128+j]=v[1];
    }
    #pragma unroll
    for(int q=0;q<2;++q)gdn_rec_gravar_anel(anel[q],ctl,hist[q],proj,canal[q],T);
}

/**
 * Rascunho de LDS da tarefa COLUNAS.
 *
 * @llmdoc q, k e red servem o laço genérico (T > 4). Os campos *_tok servem o caminho curto (T ≤ 4), gravados uma vez
 *   antes do laço: q e k crus, as somas de wave dos quadrados (2 por wave, na ordem de somar_bloco2) e as entradas v
 *   (canal da lane), a e b do token u, que a wave u carrega. a e b são uniformes, mas vão uma cópia por lane: lidos por
 *   lane, ficam em VGPR e não somam SGPR ao laço (ver "Contenção de registradores" no cabeçalho). Total 18 144 B,
 *   dentro da arena de 18 432 B (static_assert).
 */
struct GdnRecLDS {
    float q[128];
    float k[128];
    float parcial_kv[4][32];
    float parcial_o[4][32];
    float red[8];
    float k_reg[GDN_REC_CAP_MAX][128];
    float erro_reg[GDN_REC_CAP_MAX][32];
    float decai_reg[GDN_REC_CAP_MAX];
    float q_tok[GDN_REC_T_REGISTROS][128];
    float k_tok[GDN_REC_T_REGISTROS][128];
    float red_tok[GDN_REC_T_REGISTROS][8];
    float v_tok[GDN_REC_T_REGISTROS][32];
    float a_tok[GDN_REC_T_REGISTROS][32];
    float b_tok[GDN_REC_T_REGISTROS][32];
};

/**
 * COLUNAS: regra delta de 32 colunas V de uma cabeça para os T tokens (as 4 waves = as 4 partes de k de P = 4).
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_rec, classe GDN_REC_COLUNAS)
 * @return void
 * @llmdoc Thread (parte = wave, l = lane): coluna j = 32·g + l, linhas k [32·parte, 32·parte + 32), como a thread
 *   (j, parte) de recorrencia_cabeca<T, 4>. q/k da cabeça K vêm da CONV-QK (thread tid publica q[tid], k[tid] e soma os
 *   quadrados: a mesma distribuição por wave da primitiva). Estado = checkpoint + w registros reaplicados (os k pela
 *   LDS). Saída: o·escala_q de cada coluna e a soma de wave de o² (a da wave g da primitiva) na parcial; a norma RMS e
 *   a porta ficam para a PORTA. LDS-UNICA: GdnRecLDS no início da arena; barreira no fim.
 *   Caminho curto (T ≤ 4): registros (16 k, 4 erros e 1 decaimento por thread, posição r < w ou 0), entradas v/a/b do
 *   token da wave, q/k dos 4 tokens, A_log/dt_bias e o checkpoint pedidos antes da primeira espera; tudo o que o laço
 *   lê vai para a LDS antes de uma barreira só de LDS, e o laço dos tokens fica com as 2 barreiras de Sᵀk e Sᵀq (só de
 *   LDS). As entradas v dos modos 0/1 vão para o anel antes do laço (a wave u grava a do token u).
 */
static __device__ __noinline__ void executar_gdn_rec_colunas(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3_gdn;
    const auto* a=c.acessos+t.acessos_inicio;
    const int T=int(parametro(c,t,Parametro::TAMANHO)),cap=int(parametro(c,t,Parametro::CONTEXTO));
    GdnRecControle ctl;
    if(!gdn_rec_controle(c,a[4],T,cap,ctl))return;
    auto f32=[&](uint32_t i){return reinterpret_cast<float*>(c.vinculos[a[i].buffer].endereco)+inicio(a[i]);};
    const float* proj=f32(0);
    const int h=t.cabeca,g=int(t.inicio/32);
    const int tid=int(threadIdx.x),l=tid&31,parte=tid>>5,j=32*g+l;
    auto& lds=*reinterpret_cast<GdnRecLDS*>(mk_lds_compart);
    static_assert(sizeof(GdnRecLDS)<=MK_LDS_COMPART_BYTES,"arena");
    const float* qk=f32(6);
    const float* kreg=f32(7);
    float* ckpt=f32(8)+size_t(parte*32)*32+l;
    float* ereg=f32(9);
    float* dreg=f32(10);
    float* parcial=f32(11);
    const int canal_v=2*DK+h*DIM+j;
    float hist[3],wc[4];
    float* anel=f32(5)+l*GDN_REC_ANEL;
    gdn_rec_hist(anel,ctl.p,f32(1)+size_t(canal_v)*4,hist,wc);
    const bool curto=T<=GDN_REC_T_REGISTROS;
    float S[32];
    float a_log=0.f,dtb_curto=0.f;
    if(curto) {
        // ordem das idas à memória: registros (16 k, 4 erros e 1 decaimento por thread; posição r < w, ou 0), as
        // entradas v/a/b do token da wave, q e k dos 4 tokens, A_log/dt_bias e por último o checkpoint, tudo antes da
        // primeira espera (a espera dos registros não inclui o checkpoint, que chega durante a gravação na LDS)
        float k_reg[GDN_REC_CAP_MAX],erro_reg[4];
        #pragma unroll
        for(int r=0;r<GDN_REC_CAP_MAX;++r)
            k_reg[r]=kreg[gdn_rec_posicao(ctl.ini,r<ctl.w ? r : 0,cap)*128+tid];
        #pragma unroll
        for(int m=0;m<4;++m) {
            const int i=tid+128*m,r=i>>5;
            erro_reg[m]=ereg[gdn_rec_posicao(ctl.ini,r<ctl.w ? r : 0,cap)*32+(i&31)];
        }
        const float decai_reg=dreg[gdn_rec_posicao(ctl.ini,tid<ctl.w ? tid : 0,cap)];
        const float* pw=proj+size_t(gdn_rec_token(parte,T))*GDN_REC_LINHAS;
        const float v_ent=pw[canal_v],a_ent=pw[GDN_REC_LINHA_A+h],b_ent=pw[GDN_REC_LINHA_B+h];
        float q_tok[GDN_REC_T_REGISTROS],k_tok[GDN_REC_T_REGISTROS];
        #pragma unroll
        for(int u=0;u<GDN_REC_T_REGISTROS;++u) {
            q_tok[u]=qk[gdn_rec_token(u,T)*256+tid];
            k_tok[u]=qk[gdn_rec_token(u,T)*256+128+tid];
        }
        a_log=f32(2)[h];
        dtb_curto=f32(3)[h];
        #pragma unroll
        for(int i=0;i<32;++i)S[i]=ckpt[i*32];
        // as linhas r ≥ w recebem a cópia da posição 0 e nunca são lidas (o laço de reaplicação vai até w)
        #pragma unroll
        for(int r=0;r<GDN_REC_CAP_MAX;++r)lds.k_reg[r][tid]=k_reg[r];
        #pragma unroll
        for(int m=0;m<4;++m) {
            const int i=tid+128*m;
            lds.erro_reg[i>>5][i&31]=erro_reg[m];
        }
        if(tid<GDN_REC_CAP_MAX)lds.decai_reg[tid]=decai_reg;
        lds.v_tok[parte][l]=v_ent;
        lds.a_tok[parte][l]=a_ent;
        lds.b_tok[parte][l]=b_ent;
        // q, k e as somas de wave de q² e k² de cada token (a 1ª metade de somar_bloco2<128>, na mesma ordem)
        #pragma unroll
        for(int u=0;u<GDN_REC_T_REGISTROS;++u) {
            lds.q_tok[u][tid]=q_tok[u];
            lds.k_tok[u][tid]=k_tok[u];
            const float sq=somar_onda(gdn_rec_quadrado(q_tok[u]));
            const float sk=somar_onda(gdn_rec_quadrado(k_tok[u]));
            if(!l)lds.red_tok[u][2*parte]=sq,lds.red_tok[u][2*parte+1]=sk;
        }
        // modos 0/1: a entrada v do token da wave vai já para o anel (as posições (p + 3 + u) mod 8 não são as
        // (p + i) mod 8, i < 3, que gdn_rec_hist leu)
        if(ctl.modo!=2 && parte<T)anel[(ctl.p+3+parte)&(GDN_REC_ANEL-1)]=v_ent;
        gdn_rec_barreira_lds();
    } else {
        #pragma unroll
        for(int i=0;i<32;++i)S[i]=ckpt[i*32];
        // registros para a LDS, todas as cargas em voo antes de uma barreira só (com a carga dentro do laço de
        // reaplicação cada registro esperava a latência da memória)
        for(int i=tid;i<ctl.w*128;i+=128)lds.k_reg[i>>7][i&127]=kreg[((ctl.ini+(i>>7))%cap)*128+(i&127)];
        for(int i=tid;i<ctl.w*32;i+=128)lds.erro_reg[i>>5][i&31]=ereg[((ctl.ini+(i>>5))%cap)*32+(i&31)];
        if(tid<ctl.w)lds.decai_reg[tid]=dreg[(ctl.ini+tid)%cap];
        __syncthreads();
    }
    #pragma unroll 1
    for(int r=0;r<ctl.w;++r) {
        const float decai=lds.decai_reg[r],erro=lds.erro_reg[r][l];
        const float* k=lds.k_reg[r]+parte*32;
        #pragma unroll
        for(int i=0;i<32;++i) {
            S[i]*=decai;
            S[i]=__builtin_fmaf(k[i],erro,S[i]);
        }
    }
    if(ctl.modo==1) {
        #pragma unroll
        for(int i=0;i<32;++i)ckpt[i*32]=S[i];
    }
    if(curto) {
        const float decaimento_base=-__expf(a_log);
        #pragma unroll 1
        for(int u=0;u<T;++u) {
            const float v=gdn_rec_conv(hist,wc,lds.v_tok[u][l]);
            float2 n2={0.f,0.f};
            #pragma unroll
            for(int i=0;i<4;++i)n2.x+=lds.red_tok[u][2*i],n2.y+=lds.red_tok[u][2*i+1];
            const float escala_q=0.08838834764831845f/sqrtf(n2.x+1e-6f);   // 1/sqrt(128) da referência
            const float escala_k=1.f/sqrtf(n2.y+1e-6f);
            const float gg=decaimento_base*softplus(lds.a_tok[u][l]+dtb_curto);
            const float beta=sigmoide(lds.b_tok[u][l]);
            const float decai=__expf(gg);
            const float* kf=lds.k_tok[u]+parte*32;
            const float* qf=lds.q_tok[u]+parte*32;
            float kv=0.f;
            #pragma unroll
            for(int i=0;i<32;++i) {
                S[i]*=decai;
                kv=__builtin_fmaf(S[i],kf[i],kv);
            }
            lds.parcial_kv[parte][l]=kv;
            gdn_rec_barreira_lds();
            kv=0.f;
            #pragma unroll
            for(int i=0;i<4;++i)kv+=lds.parcial_kv[i][l];
            const float erro_k=(v-kv*escala_k)*beta*escala_k;
            if(ctl.modo!=2 && !parte) {
                const int pos=(ctl.ini+ctl.w+u)%cap;
                ereg[pos*32+l]=erro_k;
                if(!l)dreg[pos]=decai;
            }
            float o=0.f;
            #pragma unroll
            for(int i=0;i<32;++i) {
                S[i]=__builtin_fmaf(kf[i],erro_k,S[i]);
                o=__builtin_fmaf(S[i],qf[i],o);
            }
            lds.parcial_o[parte][l]=o;
            gdn_rec_barreira_lds();
            o=0.f;
            #pragma unroll
            for(int i=0;i<4;++i)o+=lds.parcial_o[i][l];
            o*=escala_q;
            if(!parte) {
                const float s=somar_onda(gdn_rec_quadrado(o));
                parcial[u*GDN_REC_PARCIAL+l]=o;
                if(!l)parcial[u*GDN_REC_PARCIAL+32]=s;
            }
        }
    } else {  // T > 4 (modo 2 do prefill): o laço genérico, com q e k por token e as 4 barreiras
    const float decaimento_base=-__expf(f32(2)[h]);
    const float dtb=f32(3)[h];
    #pragma unroll 1
    for(int u=0;u<T;++u) {
        const float* pr=proj+size_t(u)*GDN_REC_LINHAS;
        const float v=gdn_rec_conv(hist,wc,pr[canal_v]);
        const float qv=qk[u*256+tid],kv0=qk[u*256+128+tid];
        lds.q[tid]=qv, lds.k[tid]=kv0;
        const float2 n2=somar_bloco2<128>(float2{gdn_rec_quadrado(qv),gdn_rec_quadrado(kv0)},lds.red);
        const float escala_q=0.08838834764831845f/sqrtf(n2.x+1e-6f);   // 1/sqrt(128) da referência
        const float escala_k=1.f/sqrtf(n2.y+1e-6f);
        const float gg=decaimento_base*softplus(pr[GDN_REC_LINHA_A+h]+dtb);
        const float beta=sigmoide(pr[GDN_REC_LINHA_B+h]);
        const float decai=__expf(gg);
        const float* kf=lds.k+parte*32;
        const float* qf=lds.q+parte*32;
        float kv=0.f;
        #pragma unroll
        for(int i=0;i<32;++i) {
            S[i]*=decai;
            kv=__builtin_fmaf(S[i],kf[i],kv);
        }
        lds.parcial_kv[parte][l]=kv;
        __syncthreads();
        kv=0.f;
        #pragma unroll
        for(int i=0;i<4;++i)kv+=lds.parcial_kv[i][l];
        const float erro_k=(v-kv*escala_k)*beta*escala_k;
        if(ctl.modo!=2 && !parte) {
            const int pos=(ctl.ini+ctl.w+u)%cap;
            ereg[pos*32+l]=erro_k;
            if(!l)dreg[pos]=decai;
        }
        float o=0.f;
        #pragma unroll
        for(int i=0;i<32;++i) {
            S[i]=__builtin_fmaf(kf[i],erro_k,S[i]);
            o=__builtin_fmaf(S[i],qf[i],o);
        }
        lds.parcial_o[parte][l]=o;
        __syncthreads();
        o=0.f;
        #pragma unroll
        for(int i=0;i<4;++i)o+=lds.parcial_o[i][l];
        o*=escala_q;
        if(!parte) {
            const float s=somar_onda(gdn_rec_quadrado(o));
            parcial[u*GDN_REC_PARCIAL+l]=o;
            if(!l)parcial[u*GDN_REC_PARCIAL+32]=s;
        }
    }
    }
    if(ctl.modo==2) {
        #pragma unroll
        for(int i=0;i<32;++i)ckpt[i*32]=S[i];
    }
    // no caminho curto dos modos 0/1 as entradas já foram para o anel antes do laço
    if(!parte && (!curto || ctl.modo==2))gdn_rec_gravar_anel(anel,ctl,hist,proj,canal_v,T);
    __syncthreads();
}

/**
 * PORTA: norma RMS por cabeça e porta sigmoid(z) dos T tokens, saída BF16 (entrada do out_proj).
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_rec, classe GDN_REC_PORTA)
 * @return void
 * @llmdoc Thread j = coluna V: média = (((0 + s0) + s1) + s2) + s3 das somas de wave dos 4 grupos (a ordem de
 *   somar_bloco2 da primitiva, cujas 12 waves restantes somam zero), vezes 1/128; saída = o·rsqrt(média + eps)·w·sigmoid(z)
 *   com o RNE da primitiva. Com T ≤ 4 as leituras dos 4 tokens (somas de wave, o e z) são pedidas de uma vez, uma
 *   soma por lane, e a média de cada token sai de 4 __shfl na mesma ordem.
 */
static __device__ __noinline__ void executar_gdn_rec_porta(const ConfigRuntime& c,const TarefaGPU& t) {
    using namespace ::f3_gdn;
    const auto* a=c.acessos+t.acessos_inicio;
    const int T=int(parametro(c,t,Parametro::TAMANHO)),b=t.requisicao,h=t.cabeca;
    const float eps=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS)));
    const float* parcial=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const float* proj=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
    const int j=int(threadIdx.x),g=j>>5,l=j&31;
    const float normw=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)[j];
    uint16_t* y=reinterpret_cast<uint16_t*>(c.vinculos[a[3].buffer].endereco)+size_t(b)*T*dimensoes_modelo::GDN_DIM_V+
        h*DIM+j;
    if(T<=GDN_REC_T_REGISTROS) {
        // as 4·4 somas de wave: a lane l carrega a do grupo l & 3 no token (l >> 2) & 3 (gdn_rec_token), e cada lane
        // monta a média de cada token com 4 __shfl na ordem q = 0..3 (os mesmos floats, a mesma ordem de soma)
        const float soma=parcial[((l&3)*T+gdn_rec_token((l>>2)&3,T))*GDN_REC_PARCIAL+32];
        float o_tok[GDN_REC_T_REGISTROS],z_tok[GDN_REC_T_REGISTROS];
        #pragma unroll
        for(int u=0;u<GDN_REC_T_REGISTROS;++u) {
            const int ut=gdn_rec_token(u,T);
            o_tok[u]=parcial[(g*T+ut)*GDN_REC_PARCIAL+l];
            z_tok[u]=proj[size_t(ut)*GDN_REC_LINHAS+GDN_REC_LINHA_Z+h*DIM+j];
        }
        // laço não desenrolado (como o da base): o token u está sempre na posição 0 (deslocamento por índice
        // constante, os vetores ficam em VGPR)
        #pragma unroll 1
        for(int u=0;u<T;++u) {
            float media=0.f;
            #pragma unroll
            for(int q=0;q<4;++q)media+=__shfl(soma,4*u+q,32);
            media*=1.f/DIM;
            const float saida=o_tok[0]*rsqrtf(media+eps)*normw*sigmoide(z_tok[0]);
            y[size_t(u)*dimensoes_modelo::GDN_DIM_V]=f32_para_bf16(saida);
            #pragma unroll
            for(int z=0;z+1<GDN_REC_T_REGISTROS;++z)o_tok[z]=o_tok[z+1],z_tok[z]=z_tok[z+1];
        }
        GDN_REC_DESTROI("v32");
        return;
    }
    #pragma unroll 1
    for(int u=0;u<T;++u) {
        float media=0.f;
        #pragma unroll
        for(int q=0;q<4;++q)media+=parcial[(q*T+u)*GDN_REC_PARCIAL+32];
        media*=1.f/DIM;
        const float o=parcial[(g*T+u)*GDN_REC_PARCIAL+l];
        const float z=proj[size_t(u)*GDN_REC_LINHAS+GDN_REC_LINHA_Z+h*DIM+j];
        const float saida=o*rsqrtf(media+eps)*normw*sigmoide(z);
        y[size_t(u)*dimensoes_modelo::GDN_DIM_V]=f32_para_bf16(saida);
    }
}

/**
 * Despacho das três formas.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param classe gdn_rec_forma (≠ 0)
 * @return void
 * @llmdoc Contrato já conferido por validar_tarefa.
 */
__device__ inline void executar_gdn_rec(const ConfigRuntime& c,const TarefaGPU& t,uint32_t classe) {
    if(classe==GDN_REC_CONV)executar_gdn_rec_conv(c,t);
    else if(classe==GDN_REC_COLUNAS)executar_gdn_rec_colunas(c,t);
    else executar_gdn_rec_porta(c,t);
}
