// U3-GDN: admissão HOST da camada GDN de decode na lista composta do bloco HC U2, e (ple_composto) os contratos
// HOST dos corpos 13..19 da PLE U3b. Cada tarefa precisa de contrato explícito (opcode+CORPO); não há caminho genérico.
//
// Responsabilidades:
// - espelhar no host, predicado a predicado, os validadores do device (validar_gdn_composto, validar_ple_composto,
//   validar_ple_caller e os contratos nomeados em cada função): forma da tarefa, spans, dtypes, modos e readonly;
// - bindings: pesos readonly; controles vivos I32 readonly; estados (pool conv, checkpoint, records, S_h, estado de
//   trabalho, pools PLE ngram/conv) mutáveis e declarados em Papel para a regra de versões;
// - dependências sobre faixas mutáveis: ativações com writer único por faixa e RAW por dependência direta (regra U2);
//   estados com versões ordenadas: todo par de acessos sobrepostos em que um escreve (RAW/WAR/WAW) exige dependência
//   DIRETA do posterior para o anterior (ids topológicos). O slot vivo não é conhecido no HOST, então acessos
//   indiretos por slot declaram o pool inteiro (ou a faixa VIRTUAL do request) e serializam requests;
// - o que o device lê na admissão (starts, ids, slots, escalas) fica fora do host: só a GPU os confere.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por norma_hc_atom.h dentro do namespace anônimo, depois de hc_composto (reutiliza contratos HC,
//   exigir, parametro_host e spans). Os despachos por (opcode, CORPO) ficam em admissao_composta.h; desde o
//   ESPELHOS2 o PLE_HASH caller sem CORPO (lista da A4.3 e do Engram) também cai em ple_composto::literal. Inclui
//   saida_composta_host.h (U6) no fim. Compilável em CPU pura (tests/test_espelho_ple_moe_w8_395.cpp e
//   runtime/harness_admissao_395.py) com calços de exigir/parametro_host/spans.
#pragma once
#include "dimensoes_modelo.h"
namespace gdn_composto {
/**
 * Início (em elementos) de um acesso.
 *
 * @param a acesso
 * @return uint64_t início de 64 bits
 * @llmdoc Atalho de inicio_acesso_hc.
 */
inline uint64_t ini(const AcessoGPU& a) { return inicio_acesso_hc(a); }
/**
 * Quantidade (em elementos) de um acesso.
 *
 * @param a acesso
 * @return uint64_t quantidade de 64 bits
 * @llmdoc Atalho de quantidade_acesso_hc.
 */
inline uint64_t qtd(const AcessoGPU& a) { return quantidade_acesso_hc(a); }
/**
 * Confere um acesso contra o binding: modo, dtype, endereço válido, quantidade exata e faixa dentro do buffer.
 *
 * @param v bindings da sessão
 * @param a acesso
 * @param modo modo esperado (1 ler, 2 gravar, 3 ler-gravar)
 * @param dtype dtype esperado (TipoDado)
 * @param n quantidade exata esperada
 * @param erro mensagem da recusa
 * @return void
 * @throws std::runtime_error pelo exigir quando qualquer predicado falha
 * @llmdoc Gravação (modo&2) em buffer imutável é recusada; imutavel só admite 0 ou 1.
 */
inline void span(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,
    uint64_t n,const char* erro) {
    exigir(a.buffer<v.size(),erro);
    const auto b=v[a.buffer];
    exigir(a.modo==modo && b.dtype==dtype && b.endereco && qtd(a)==n && ini(a)<=b.elementos &&
        n<=b.elementos-ini(a) && b.imutavel<=1 && (!(modo&2) || !b.imutavel),erro);
}
/**
 * Exige que o buffer do acesso seja readonly (imutavel==1).
 *
 * @param v bindings da sessão
 * @param a acesso
 * @param erro mensagem da recusa
 * @return void
 * @throws std::runtime_error se o buffer não for imutável
 * @llmdoc Usado para pesos e controles vivos I32.
 */
inline void readonly(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* erro) {
    exigir(v[a.buffer].imutavel==1,erro);
}
// Papel de cada acesso para a regra de dependencias: 0 ativacao, 1 estado.
/**
 * Papel de cada acesso para a regra de dependências: 0 ativação, 1 estado.
 *
 * @llmdoc estados guarda pares (índice do acesso, buffer) declarados pelos contratos; admissao_composta.h os usa
 *   para marcar eh_estado e exigir versões ordenadas.
 */
struct Papel { std::vector<std::pair<uint32_t,uint32_t>> estados; };  // (indice acesso, buffer)
/**
 * Declara o acesso i como estado versionado.
 *
 * @param p papel acumulado da tarefa
 * @param a acessos da tarefa
 * @param i índice do acesso
 * @return void
 * @llmdoc Só registra; a conferência de versões é do laço de admissão.
 */
inline void estado(Papel& p,const AcessoGPU* a,uint32_t i) { p.estados.push_back({i,a[i].buffer}); }
// Contratos HOST espelhando os predicados device validar_gdn_composto.
// U3b (D-R32-1): densas GDN BF16 como o Original servido (qkvzba 16480x2560 com
// ba dentro, out 2560x6144); espelha contrato_gemm_gdn_densa (corpo lane16).
/**
 * GEMM densa GDN U3b (D-R32-1): qkvzba 16480x2560 (ba dentro) e out 2560x6144, BF16, tiles de 16 ou 32 colunas.
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (x, w, m linhas de saída)
 * @return void
 * @throws std::runtime_error forma, ordem, spans ou linhas divergentes
 * @llmdoc Espelha contrato_gemm_gdn_densa (corpo lane16). Tile de 32 (P1, --gdn-densa-larga) só no qkvzba M4-16 em
 *   ordem hipBLASLt com x/w alinhados a 16 B; ENTRADA_ISOLADA=1 (R45) só nas formas fechadas de
 *   gdn_densa_ordem_fechada.
 */
inline void gemm_densa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),k=parametro_host(g,t,Parametro::K);
    exigir(((n==16480 && k==2560) || (n==2560 && k==6144)) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && m>=1 && m<=32 &&
        t.inicio%16==0 && t.inicio<n && (t.quantidade==16 || t.quantidade==32) && t.inicio+t.quantidade<=n &&
        t.acessos_quantidade==2+m,
        "GEMM densa GDN U3 forma/tile divergente");
    // P1 (--gdn-densa-larga): qkvzba M4-16 na ordem hipBLASLt em tarefas de 32 colunas, x/w alinhados a 16 B;
    // espelha contrato_gemm_gdn_densa (operacoes.h, quantidade 32).
    const uint64_t q=t.quantidade;
    exigir(q==16 || (parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==1 && n==16480 && m<=16 &&
                     !((v[a[0].buffer].endereco|v[a[1].buffer].endereco)&15u)),
        "GEMM densa GDN U3 larga (32 colunas) fora de qkvzba M4-16 ordem hipBLASLt/alinhamento 16 B");
    // R45: ENTRADA_ISOLADA=1 = ordem hipBLASLt Original, só nas formas fechadas
    // (espelha gdn_densa_ordem_fechada de operacoes.h e runtime.gdn_composto_u3_mi300).
    const uint64_t ordem=parametro_host(g,t,Parametro::ENTRADA_ISOLADA);
    const bool fechada=(n==2560 && ((m>=1 && m<=8) || m%4==0)) || (n==16480 && m>=4 && m%4==0);
    exigir(ordem==0 || (ordem==1 && fechada),"GEMM densa GDN U3 ordem Original fora das formas fechadas");
    span(v,a[0],1,2,m*k,"Entrada GEMM densa GDN U3 divergente");
    span(v,a[1],1,2,q*k,"Peso GEMM densa GDN U3 divergente");
    readonly(v,a[1],"Peso GEMM densa GDN U3 deve ser readonly");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==m*k && ini(a[1])==uint64_t(t.inicio)*k &&
        v[a[1].buffer].elementos==n*k && v[a[2].buffer].elementos==m*n,"Spans GEMM densa GDN U3 divergentes");
    for(uint32_t r=0;r<m;++r) {
        span(v,a[2+r],2,2,q,"Saida GEMM densa GDN U3 divergente");
        exigir(a[2+r].buffer==a[2].buffer && ini(a[2+r])==uint64_t(r)*n+t.inicio,"Linha GEMM densa GDN U3 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
/**
 * Conv causal GDN (CORPO 6) nas três formas: G1 conv+preparação por cabeça (ENTRADA_ISOLADA 2 = QK, 3 = V/gates),
 * R73 conv de um request numa faixa de canais (1) e U3 conv do request inteiro (0).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos conforme a forma
 * @param p papel (pool conv declarado estado)
 * @return void
 * @throws std::runtime_error forma, spans, faixa virtual do pool, linhas ou controles divergentes
 * @llmdoc Mesma seleção do case 6 de validar_gdn_composto: ENTRADA_ISOLADA >= 2 vai ao G1 (só 2 e 3 passam), 1 ao R73
 *   e 0 ao U3. Espelha contrato_conv_prep_g1, contrato_conv_gdn_r73 e o contrato U3 de validar_gdn_composto. Nas formas
 *   por request o pool é declarado na faixa VIRTUAL ((r*C+c0)*L, n*L), disjunta entre requests; o device recusa
 *   slots vivos compartilhados entre escritores.
 */
inline void conv(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t C=parametro_host(g,t,Parametro::CANAIS),L=parametro_host(g,t,Parametro::TAMANHO),
        T=parametro_host(g,t,Parametro::CONTEXTO),ld=parametro_host(g,t,Parametro::DIM),
        slots=parametro_host(g,t,Parametro::LOTE_BUFFER),layout=parametro_host(g,t,Parametro::GRUPOS);
    if(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)>=2) {
        // G1: conv + GDN_PREPARAR por cabeça (QK=2: cabeça K; V=3: par de cabeças V e gates); pools nas
        // faixas virtuais do request (guarda de slots distintos no device); espelha contrato_conv_prep_g1, que
        // validar_gdn_composto chama para toda ENTRADA_ISOLADA >= 2 e que recusa fase fora de 2 e 3.
        const uint64_t fase=parametro_host(g,t,Parametro::ENTRADA_ISOLADA),B=parametro_host(g,t,Parametro::PARTES),
            r=uint64_t(t.requisicao),Q=10240;
        exigir((fase==2 || fase==3) && C==10240 && parametro_host(g,t,Parametro::KERNEL)==4 && parametro_host(g,t,Parametro::DILATACAO)==1 &&
            (T==1 || T==4) && (L==3 || L==6) && T+2<=L && ld>=16480 && layout<=1 && slots>=1 && slots<=65536 &&
            B>=1 && B<=8 && B<=slots && t.requisicao>=0 && r<B &&
            t.acessos_quantidade==(fase==2 ? 6*T+7 : 7*T+8),"Conv+preparacao GDN G1 forma divergente");
        auto faixa=[&](const AcessoGPU* x,const AcessoGPU& pool,const AcessoGPU* y,uint64_t c0,uint64_t n) {
            for(uint32_t j=0;j<T;++j) {
                span(v,x[j],1,2,n,"Entrada conv GDN G1 divergente");span(v,y[j],2,2,n,"Saida conv GDN G1 divergente");
                exigir(x[j].buffer==x[0].buffer && ini(x[j])==(r*T+j)*ld+c0 && y[j].buffer==y[0].buffer &&
                    ini(y[j])==(r*T+j)*C+c0,"Linha conv GDN G1 divergente");
            }
            span(v,pool,3,2,n*L,"Pool conv GDN G1 divergente");
            exigir(ini(pool)==(r*C+c0)*L && v[pool.buffer].elementos==slots*C*L,"Faixa virtual do pool conv GDN G1 divergente");
        };
        auto controles=[&](const AcessoGPU* ctl) {
            const uint64_t nc[]={B,B,1,B+1},ic[]={0,0,r,0};
            for(uint32_t i=0;i<4;++i) {
                span(v,ctl[i],1,4,nc[i],"Controle conv GDN G1 divergente");
                exigir(ini(ctl[i])==ic[i],"Controle conv GDN G1 fora do lugar");
                readonly(v,ctl[i],"Controles vivos conv GDN G1 devem ser readonly");
            }
        };
        if(fase==2) {
            const uint64_t kh=uint64_t(t.cabeca);
            exigir(t.cabeca>=0 && kh<16 && t.inicio==kh*128 && t.quantidade==128,"Cabeca QK G1 divergente");
            faixa(a,a[2*T+1],a+2*T+3,kh*128,128);faixa(a+T,a[2*T+2],a+3*T+3,2048+kh*128,128);
            exigir(a[T].buffer==a[0].buffer && a[2*T+2].buffer==a[2*T+1].buffer && a[3*T+3].buffer==a[2*T+3].buffer,
                "Buffers QK G1 divergentes");
            span(v,a[2*T],1,2,C*4,"Peso conv GDN G1 divergente");readonly(v,a[2*T],"Peso conv GDN G1 deve ser readonly");
            for(uint32_t j=0;j<T;++j) {
                span(v,a[4*T+3+j],2,1,128,"Prepared Q G1 divergente");span(v,a[5*T+3+j],2,1,128,"Prepared K G1 divergente");
                exigir(a[4*T+3+j].buffer==a[4*T+3].buffer && a[5*T+3+j].buffer==a[4*T+3].buffer &&
                    ini(a[4*T+3+j])==(r*T+j)*Q+kh*128 && ini(a[5*T+3+j])==(r*T+j)*Q+2048+kh*128,"Linha prepared QK G1 divergente");
            }
            controles(a+6*T+3);
            const AcessoGPU d[]={a[0],a[2*T],a[2*T+1],a[2*T+3],a[4*T+3]};
            hc_composto::conferir_spans_distintos(v,d,5);
            estado(p,a,2*T+1);estado(p,a,2*T+2);
        } else {
            const uint64_t vp=uint64_t(t.cabeca),c0=4096+vp*256;
            exigir(t.cabeca>=0 && vp<24 && t.inicio==c0 && t.quantidade==256,"Par de cabecas V G1 divergente");
            faixa(a,a[T+1],a+T+2,c0,256);
            span(v,a[T],1,2,C*4,"Peso conv GDN G1 divergente");readonly(v,a[T],"Peso conv GDN G1 deve ser readonly");
            for(uint32_t j=0;j<T;++j) {
                const uint64_t row=r*T+j;
                span(v,a[2*T+2+j],2,1,256,"Prepared V G1 divergente");
                span(v,a[3*T+2+j],2,1,2,"gb G1 divergente");span(v,a[4*T+2+j],2,1,2,"beta G1 divergente");
                span(v,a[5*T+2+j],1,2,2,"a G1 divergente");span(v,a[6*T+2+j],1,2,2,"b G1 divergente");
                exigir(a[2*T+2+j].buffer==a[2*T+2].buffer && ini(a[2*T+2+j])==row*Q+c0 &&
                    a[3*T+2+j].buffer==a[3*T+2].buffer && ini(a[3*T+2+j])==row*96+2*vp &&
                    a[4*T+2+j].buffer==a[3*T+2].buffer && ini(a[4*T+2+j])==row*96+48+2*vp &&
                    a[5*T+2+j].buffer==a[0].buffer && ini(a[5*T+2+j])==row*ld+16384+48+2*vp &&
                    a[6*T+2+j].buffer==a[0].buffer && ini(a[6*T+2+j])==row*ld+16384+2*vp,"Linha V/gates G1 divergente");
            }
            for(uint32_t i=7*T+2;i<7*T+4;++i) {
                span(v,a[i],1,2,48,"A_log/dt_bias G1 divergente");readonly(v,a[i],"A_log/dt_bias G1 readonly");
                exigir(!ini(a[i]),"A_log/dt_bias G1 inteiros");
            }
            controles(a+7*T+4);
            const AcessoGPU d[]={a[0],a[T],a[T+1],a[T+2],a[2*T+2],a[3*T+2]};
            hc_composto::conferir_spans_distintos(v,d,6);
            estado(p,a,T+1);
        }
        return;
    }
    if(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==1) {
        // R73: conv de um request numa faixa de canais; o pool é declarado na faixa VIRTUAL do
        // request ((r*C+c0)*L, n*L), disjunta entre requests (o device recusa slots vivos
        // compartilhados entre requests escritores); x/y só das colunas da faixa por linha.
        // Espelha contrato_conv_gdn_r73 (acessos 2T+6).
        const uint64_t B=parametro_host(g,t,Parametro::PARTES),r=uint64_t(t.requisicao),c0=t.inicio,n=t.quantidade;
        exigir(C==dimensoes_modelo::GDN_CANAIS_CONV && parametro_host(g,t,Parametro::KERNEL)==4 &&
            parametro_host(g,t,Parametro::DILATACAO)==1 &&
            (T==1 || T==4) && (L==3 || L==6) && T+2<=L && ld>=C && layout<=1 && slots>=1 && slots<=65536 &&
            B>=1 && B<=8 && B<=slots && t.requisicao>=0 && r<B && t.acessos_quantidade==2*T+6 && n>=1 && c0%64==0 &&
            c0+n<=C,"Conv GDN R73 forma divergente");
        for(uint32_t j=0;j<T;++j) {
            span(v,a[j],1,2,n,"Entrada conv GDN R73 divergente");
            span(v,a[T+2+j],2,2,n,"Saida conv GDN R73 divergente");
            exigir(a[j].buffer==a[0].buffer && ini(a[j])==(r*T+j)*ld+c0 && a[T+2+j].buffer==a[T+2].buffer &&
                ini(a[T+2+j])==(r*T+j)*C+c0,"Linha conv GDN R73 divergente");
        }
        span(v,a[T],1,2,C*4,"Peso conv GDN R73 divergente");readonly(v,a[T],"Peso conv GDN R73 deve ser readonly");
        span(v,a[T+1],3,2,n*L,"Pool conv GDN R73 divergente");
        exigir(ini(a[T+1])==(r*C+c0)*L && v[a[T+1].buffer].elementos==slots*C*L,
            "Faixa virtual do pool conv GDN R73 divergente");
        const uint64_t nc[]={B,B,1,B+1},ic[]={0,0,r,0};
        for(uint32_t i=0;i<4;++i) {
            span(v,a[2*T+2+i],1,4,nc[i],"Controle conv GDN R73 divergente");
            exigir(ini(a[2*T+2+i])==ic[i],"Controle conv GDN R73 fora do lugar");
            readonly(v,a[2*T+2+i],"Controles vivos conv GDN R73 devem ser readonly");
        }
        const AcessoGPU distintos[]={a[0],a[T],a[T+1],a[T+2]};
        hc_composto::conferir_spans_distintos(v,distintos,4);
        estado(p,a,T+1);
        return;
    }
    exigir(t.acessos_quantidade==8 && C==dimensoes_modelo::GDN_CANAIS_CONV && parametro_host(g,t,Parametro::KERNEL)==4 &&
        parametro_host(g,t,Parametro::DILATACAO)==1 && (T==1 || T==4) && (L==3 || L==6) && T+2<=L &&
        ld>=C && layout<=1 && slots>=1 && slots<=65536 && t.quantidade==C && t.requisicao>=0 && t.requisicao<8,
        "Conv GDN U3 forma divergente");
    span(v,a[0],1,2,(T-1)*ld+C,"Entrada conv GDN U3 divergente");
    span(v,a[1],1,2,C*4,"Peso conv GDN U3 divergente");readonly(v,a[1],"Peso conv GDN U3 deve ser readonly");
    span(v,a[2],3,2,slots*C*L,"Pool conv GDN U3 divergente");
    exigir(!ini(a[2]) && v[a[2].buffer].elementos==slots*C*L,"Pool conv GDN U3 exige slots completos");
    span(v,a[3],2,2,T*C,"Saida conv GDN U3 divergente");
    for(uint32_t i=4;i<8;++i) {
        span(v,a[i],1,4,i==7?2:1,"Controle conv GDN U3 divergente");
        readonly(v,a[i],"Controles vivos conv GDN U3 devem ser readonly");
    }
    hc_composto::conferir_spans_distintos(v,a,4);
    estado(p,a,2);
}
/**
 * GDN_PREPARAR U3 (CORPO 7): prepared F32 (10240) e gb (96) a partir de conv.saida, a, b, A_log e dt_bias.
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (7)
 * @return void
 * @throws std::runtime_error forma ou spans divergentes
 * @llmdoc HEADS_K 16, HEADS_V 48, DIM 128; A_log/dt_bias readonly e inteiros.
 */
inline void preparar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(t.acessos_quantidade==7 && parametro_host(g,t,Parametro::HEADS_K)==dimensoes_modelo::GDN_CABECAS_QK &&
        (parametro_host(g,t,Parametro::TAMANHO)==1 || parametro_host(g,t,Parametro::TAMANHO)==4) &&
        parametro_host(g,t,Parametro::HEADS_V)==dimensoes_modelo::GDN_CABECAS_V && parametro_host(g,t,Parametro::DIM_K)==128 &&
        parametro_host(g,t,Parametro::DIM_V)==128,"GDN_PREPARAR U3 forma divergente");
    const uint64_t n[]={dimensoes_modelo::GDN_CANAIS_CONV,dimensoes_modelo::GDN_CABECAS_V,dimensoes_modelo::GDN_CABECAS_V,
        dimensoes_modelo::GDN_CABECAS_V,dimensoes_modelo::GDN_CABECAS_V,dimensoes_modelo::GDN_CANAIS_CONV,
        2*dimensoes_modelo::GDN_CABECAS_V};
    for(uint32_t i=0;i<7;++i)span(v,a[i],i<5?1:2,i<5?2:1,n[i],"Span GDN_PREPARAR U3 divergente");
    readonly(v,a[3],"A_log GDN U3 deve ser readonly");readonly(v,a[4],"dt_bias GDN U3 deve ser readonly");
    exigir(!ini(a[3]) && !ini(a[4]),"Pesos GDN_PREPARAR U3 inteiros");
}
/**
 * GDN_RECONSTRUIR U3 (CORPO 8) nas fases 0 (records), 1 (resumo) e 2 (checkpoint F32/BF16).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (9, 6 ou 5 conforme a fase)
 * @param p papel (records/checkpoint/estado de trabalho declarados estado)
 * @return void
 * @throws std::runtime_error forma, contagem ou spans divergentes
 * @llmdoc write_pos e slot readonly; bh potência de 2 em [16,256] com bh >= cap-janela.
 */
inline void reconstruir(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t cap=parametro_host(g,t,Parametro::CONTEXTO),bh=parametro_host(g,t,Parametro::GRUPOS),
        slots=parametro_host(g,t,Parametro::LOTE_BUFFER),janela=parametro_host(g,t,Parametro::TAMANHO),
        fase=parametro_host(g,t,Parametro::ENTRADA_ISOLADA,UINT64_MAX);
    exigir(slots>=1 && slots<=65536 && janela>=1 && janela<=4 && cap>=2*janela && cap<=256 && bh>=16 &&
        bh<=256 && !(bh&(bh-1)) && bh>=cap-janela && fase<=2 && t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V,
        "GDN_RECONSTRUIR U3 forma divergente");
    const uint32_t count=fase==0?9:fase==1?6:5;
    exigir(t.acessos_quantidade==count,"GDN_RECONSTRUIR U3 acessos divergentes");
    if(fase==0) {
        const uint64_t n[]={slots*dimensoes_modelo::GDN_CABECAS_V*cap*128,slots*dimensoes_modelo::GDN_CABECAS_V*cap*128,
            slots*dimensoes_modelo::GDN_CABECAS_V*cap,slots,1,128*bh,128*bh,128*bh,1};
        const uint32_t d[]={2,2,1,4,4,2,2,2,1};
        for(uint32_t i=0;i<9;++i)span(v,a[i],i<5?1:2,d[i],n[i],"Span RECONSTRUIR fase0 U3 divergente");
        readonly(v,a[3],"write_pos RECONSTRUIR U3 readonly");readonly(v,a[4],"slot RECONSTRUIR U3 readonly");
        for(uint32_t i=0;i<3;++i)estado(p,a,i);  // records: versao lida antes da publicacao
    } else if(fase==1) {
        const uint64_t n[]={slots,1,128*bh,128*bh,128*bh,2048};
        const uint32_t d[]={4,4,2,2,2,1};
        for(uint32_t i=0;i<6;++i)span(v,a[i],i<5?1:2,d[i],n[i],"Span RECONSTRUIR fase1 U3 divergente");
        readonly(v,a[0],"write_pos RECONSTRUIR U3 readonly");readonly(v,a[1],"slot RECONSTRUIR U3 readonly");
        estado(p,a,5);
    } else {
        const uint32_t ck=v[a[0].buffer].dtype;
        exigir(ck==1 || ck==2,"Checkpoint RECONSTRUIR U3 F32/BF16");
        const uint64_t n[]={slots*dimensoes_modelo::GDN_CABECAS_V*128*128,slots,1,1,128*128};
        const uint32_t d[]={ck,4,4,1,1};
        for(uint32_t i=0;i<5;++i)span(v,a[i],i==4?3:1,d[i],n[i],"Span RECONSTRUIR fase2 U3 divergente");
        readonly(v,a[1],"write_pos RECONSTRUIR U3 readonly");readonly(v,a[2],"slot RECONSTRUIR U3 readonly");
        estado(p,a,0);estado(p,a,4);
    }
}
/**
 * GDN_ATUALIZAR U3 (CORPO 9) selecionado pela forma: T1 tiled records (15 acessos), FATIA do G2 (29, PROF-GDN),
 * G2 R84 (27), T4 fundido R67 (11) e MACDECAY T4 (8).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos conforme a forma
 * @param p papel (S_h, pools e estado declarados estado)
 * @return void
 * @throws std::runtime_error forma, spans, faixas ou buffers divergentes
 * @llmdoc Espelha validar_gdn_t1_records, contrato_gdn_fatia, contrato_gdn_g2 e os contratos de
 *   validar_gdn_composto. T1 só pelo corpo T1 tiled; MACDECAY exige TAMANHO=4.
 */
inline void atualizar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    if(t.acessos_quantidade==15) {
        // U3b: T1 tiled records (ReplaySSM T1_TILED) selecionado pela forma; espelha
        // validar_gdn_t1_records: q/k/v/g/beta, S_h diagnostico, y/u, checkpoint F32,
        // records CAP16, write_pos/slot/cu readonly. Lidos do pool como versoes de estado.
        const uint64_t slots=parametro_host(g,t,Parametro::LOTE_BUFFER);
        exigir(parametro_host(g,t,Parametro::DIM_K)==128 && parametro_host(g,t,Parametro::DIM_V)==128 &&
            parametro_host(g,t,Parametro::CONTEXTO)==16 && parametro_host(g,t,Parametro::TAMANHO)==1 &&
            slots>=1 && slots<=65536 && t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V && t.requisicao>=0 &&
            t.requisicao<8,
            "GDN_ATUALIZAR T1 U3 forma divergente");
        const uint64_t n[]={128,128,128,1,1,128*128,128,128,slots*dimensoes_modelo::GDN_CABECAS_V*128*128,
            slots*dimensoes_modelo::GDN_CABECAS_V*16*128,slots*dimensoes_modelo::GDN_CABECAS_V*16*128,
            slots*dimensoes_modelo::GDN_CABECAS_V*16,slots,1,2};
        const uint32_t d[]={1,1,1,1,1,1,1,1,1,2,2,1,4,4,4};
        for(uint32_t i=0;i<15;++i)
            span(v,a[i],i==5?3:(i==6 || i==7)?2:1,d[i],n[i],"Span GDN_ATUALIZAR T1 U3 divergente");
        for(uint32_t i=8;i<12;++i)exigir(!ini(a[i]),"Pools T1 U3 inteiros");
        for(uint32_t i=12;i<15;++i)readonly(v,a[i],"Controles T1 U3 readonly");
        estado(p,a,5);for(uint32_t i=8;i<12;++i)estado(p,a,i);
        return;
    }
    if(t.acessos_quantidade==29 && parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==3) {
        // PROF-GDN: FATIA do G2 por (request, head, grupo de 32 colunas V) com as faixas de prep/gb do head;
        // espelha contrato_gdn_fatia (gdn_fatias_p3.h). Estado na faixa VIRTUAL [head + 4096 grupo, +4096) do head.
        const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca),kh=h/dimensoes_modelo::GDN_V_POR_QK,
            g0=uint64_t(t.inicio),cab=(r*dimensoes_modelo::GDN_CABECAS_V+h)*128*128;
        exigir(parametro_host(g,t,Parametro::TAMANHO)==4 && parametro_host(g,t,Parametro::PARTES)==4 &&
            parametro_host(g,t,Parametro::DIM_K)==128 && parametro_host(g,t,Parametro::DIM_V)==128 &&
            t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V && t.requisicao>=0 && t.requisicao<8 &&
            t.inicio%32==0 && t.inicio<128 &&
            t.quantidade==32,"GDN_ATUALIZAR FATIA forma divergente");
        // ESTADO-MORTO: LER_GRAVAR (recorrencia.estado, como antes) ou LER (reconstruir.inicial, sem gravação)
        span(v,a[0],a[0].modo==1 ? 1u : 3u,1,4096,"Span estado FATIA divergente");
        exigir(ini(a[0])==cab+g0*128 && v[a[0].buffer].elementos>=cab+128*128,"Faixa estado FATIA divergente");
        for(uint32_t j=0;j<4;++j) {
            const uint64_t row=r*4+j,lh=(row*dimensoes_modelo::GDN_CABECAS_V+h)*128+g0,
                pq=row*dimensoes_modelo::GDN_CANAIS_CONV;
            const AcessoGPU* x=a+9+5*j;
            span(v,a[1+j],2,1,32,"Span y FATIA divergente");span(v,a[5+j],2,1,32,"Span u FATIA divergente");
            span(v,x[0],1,1,128,"Span q FATIA divergente");span(v,x[1],1,1,128,"Span k FATIA divergente");
            span(v,x[2],1,1,32,"Span v FATIA divergente");
            span(v,x[3],1,1,1,"Span g FATIA divergente");span(v,x[4],1,1,1,"Span beta FATIA divergente");
            exigir(a[1+j].buffer==a[1].buffer && a[5+j].buffer==a[5].buffer && ini(a[1+j])==lh && ini(a[5+j])==lh &&
                x[0].buffer==a[9].buffer && x[1].buffer==a[9].buffer && x[2].buffer==a[9].buffer &&
                x[3].buffer==a[12].buffer && x[4].buffer==a[12].buffer &&
                ini(x[0])==pq+kh*128 && ini(x[1])==pq+dimensoes_modelo::GDN_DIM_QK+kh*128 &&
                ini(x[2])==pq+(2*dimensoes_modelo::GDN_DIM_QK)+h*128+g0 &&
                ini(x[3])==row*(2*dimensoes_modelo::GDN_CABECAS_V)+h &&
                ini(x[4])==row*(2*dimensoes_modelo::GDN_CABECAS_V)+dimensoes_modelo::GDN_CABECAS_V+h,
                "Linha FATIA divergente");
        }
        exigir(a[1].buffer!=a[5].buffer && a[1].buffer!=a[0].buffer && a[5].buffer!=a[0].buffer,
            "Buffers FATIA distintos");
        estado(p,a,0);
        return;
    }
    if(t.acessos_quantidade==27) {
        // G2 (R84): T4 fundido + saida BF16 mascarada + GDN_GATE por (request, head); espelha contrato_gdn_g2
        // (corpos_g2_r84.h). Controles readonly: write_pos inteiro, slot_idx[r] e cu_seqlens[r..r+1].
        const uint64_t cap=parametro_host(g,t,Parametro::CONTEXTO),slots=parametro_host(g,t,Parametro::LOTE_BUFFER),
            r=uint64_t(t.requisicao),h=uint64_t(t.cabeca);
        exigir(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==2 && parametro_host(g,t,Parametro::TAMANHO)==4 &&
            parametro_host(g,t,Parametro::PARTES)==4 && parametro_host(g,t,Parametro::DIM_K)==128 &&
            parametro_host(g,t,Parametro::DIM_V)==128 &&
            parametro_host(g,t,Parametro::EPS_BITS,0x358637bdu)==0x358637bdu && cap>=8 && cap<=256 &&
            slots>=1 && slots<=65536 && t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V && t.requisicao>=0 &&
            t.requisicao<8,
            "GDN_ATUALIZAR G2 forma divergente");
        span(v,a[0],1,1,4*dimensoes_modelo::GDN_CANAIS_CONV,"Span prep G2 divergente");
        span(v,a[1],1,1,4*(2*dimensoes_modelo::GDN_CABECAS_V),"Span gb G2 divergente");
        span(v,a[2],3,1,128*128,"Span estado G2 divergente");
        exigir(ini(a[0])==r*4*dimensoes_modelo::GDN_CANAIS_CONV && ini(a[1])==r*4*(2*dimensoes_modelo::GDN_CABECAS_V) &&
            ini(a[2])==(r*dimensoes_modelo::GDN_CABECAS_V+h)*128*128,"Faixas prep/gb/estado G2 divergentes");
        for(uint32_t j=0;j<4;++j) {
            const uint64_t row=r*4+j,lh=(row*dimensoes_modelo::GDN_CABECAS_V+h)*128;
            span(v,a[3+j],2,1,128,"Span y G2 divergente");span(v,a[7+j],2,1,128,"Span u G2 divergente");
            span(v,a[11+j],2,2,128,"Span core G2 divergente");span(v,a[15+j],1,2,128,"Span z G2 divergente");
            span(v,a[20+j],2,2,128,"Span norm.saida G2 divergente");
            exigir(a[3+j].buffer==a[3].buffer && a[7+j].buffer==a[7].buffer && a[11+j].buffer==a[11].buffer &&
                a[15+j].buffer==a[15].buffer && a[20+j].buffer==a[20].buffer && ini(a[3+j])==lh && ini(a[7+j])==lh &&
                ini(a[11+j])==lh &&
                ini(a[15+j])==row*dimensoes_modelo::GDN_LINHAS_ENTRADA+dimensoes_modelo::GDN_CANAIS_CONV+h*128 &&
                ini(a[20+j])==row*dimensoes_modelo::GDN_DIM_V+h*128,
                "Linha G2 divergente");
        }
        span(v,a[19],1,2,128,"Peso da norma G2 divergente");
        readonly(v,a[19],"Peso da norma G2 readonly");exigir(!ini(a[19]),"Peso da norma G2 inteiro");
        const uint64_t nc[]={slots,1,2},ic[]={0,r,r};
        for(uint32_t i=0;i<3;++i) {
            span(v,a[24+i],1,4,nc[i],"Controle G2 divergente");
            exigir(ini(a[24+i])==ic[i],"Controle G2 fora do lugar");
            readonly(v,a[24+i],"Controles G2 readonly");
        }
        const AcessoGPU d[]={a[0],a[2],a[3],a[7],a[11],a[15],a[19],a[20]};
        hc_composto::conferir_spans_distintos(v,d,8);
        estado(p,a,2);
        return;
    }
    if(t.acessos_quantidade==11) {
        // R67: T4 fundido por (request, head): prep/gb das 4 linhas, estado LER_GRAVAR, y/u por token
        // (espelha o contrato device em validar_gdn_composto).
        exigir(parametro_host(g,t,Parametro::TAMANHO)==4 && parametro_host(g,t,Parametro::PARTES)==4 &&
            parametro_host(g,t,Parametro::DIM_K)==128 && parametro_host(g,t,Parametro::DIM_V)==128 &&
            t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V && t.requisicao>=0,
            "GDN_ATUALIZAR T4 fundido U3 forma divergente");
        span(v,a[0],1,1,4*dimensoes_modelo::GDN_CANAIS_CONV,"Span prep T4 fundido divergente");
        span(v,a[1],1,1,4*(2*dimensoes_modelo::GDN_CABECAS_V),"Span gb T4 fundido divergente");
        span(v,a[2],3,1,128*128,"Span estado T4 fundido divergente");
        for(uint32_t i=3;i<11;++i)span(v,a[i],2,1,128,"Span y/u T4 fundido divergente");
        estado(p,a,2);
        return;
    }
    // MACDECAY T4 exige TAMANHO=4 explicito; T1 so pelo corpo T1 tiled (15 acessos).
    exigir(parametro_host(g,t,Parametro::TAMANHO)==4,"GDN_ATUALIZAR MACDECAY U3 so em T4; T1 exige o corpo T1 tiled");
    exigir(t.acessos_quantidade==8 && parametro_host(g,t,Parametro::DIM_K)==128 &&
        parametro_host(g,t,Parametro::DIM_V)==128 && t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V,
        "GDN_ATUALIZAR U3 forma divergente");
    const uint64_t n[]={128,128,128,1,1,128*128,128,128};
    for(uint32_t i=0;i<8;++i)span(v,a[i],i<5?1:i==5?3:2,1,n[i],"Span GDN_ATUALIZAR U3 divergente");
    estado(p,a,5);
}
/**
 * PUBLICAR_ESTADO GDN U3 (CORPO 10): publisher G2 (ENTRADA_ISOLADA 2, só estado), R73 por (request, head) (1) e U3
 * do request inteiro (0).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos conforme a forma
 * @param p papel (pools e inicial declarados estado)
 * @return void
 * @throws std::runtime_error forma, spans, faixas virtuais ou controles divergentes
 * @llmdoc Espelha contrato_publicar_gdn_g2, contrato_publicar_gdn_r73 e o contrato U3. Checkpoint F32 ou BF16;
 *   controles write_pos/slot/cu inteiros readonly.
 */
inline void publicar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t T=parametro_host(g,t,Parametro::M),tmax=parametro_host(g,t,Parametro::TAMANHO),
        cap=parametro_host(g,t,Parametro::CONTEXTO),slots=parametro_host(g,t,Parametro::LOTE_BUFFER),
        req=parametro_host(g,t,Parametro::PARTES);
    if(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==2) {
        // G2 (R84): publisher R73 so de estado (sem y/core: a saida vem do corpo G2); espelha
        // contrato_publicar_gdn_g2. Pools nas faixas VIRTUAIS do (r,h), controles inteiros readonly.
        exigir(T==4 && tmax==4 && cap>=2*tmax && cap<=256 && slots>=1 && slots<=65536 && req>=1 && req<=8 &&
            req<=slots && t.requisicao>=0 && uint64_t(t.requisicao)<req && t.cabeca>=0 &&
            t.cabeca<dimensoes_modelo::GDN_CABECAS_V &&
            t.acessos_quantidade==10+T,"Publicacao GDN G2 forma divergente");
        const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca),RH=r*dimensoes_modelo::GDN_CABECAS_V+h,
            S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA;
        const uint32_t ck=v[a[3+T].buffer].dtype;
        exigir(ck==1 || ck==2,"Checkpoint publicacao GDN G2 F32/BF16");
        span(v,a[0],1,1,T*dimensoes_modelo::GDN_CANAIS_CONV,"Prepared publicacao GDN G2 divergente");
        span(v,a[1],1,1,T*(2*dimensoes_modelo::GDN_CABECAS_V),"gb publicacao GDN G2 divergente");
        span(v,a[2+T],1,1,dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
            "Inicial publicacao GDN G2 divergente");
        exigir(ini(a[0])==r*T*dimensoes_modelo::GDN_CANAIS_CONV && ini(a[1])==r*T*(2*dimensoes_modelo::GDN_CABECAS_V) &&
            ini(a[2+T])==RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
            "Faixas publicacao GDN G2 divergentes");
        for(uint32_t j=0;j<T;++j) {
            span(v,a[2+j],1,1,dimensoes_modelo::GDN_DIM_CABECA,"u publicacao GDN G2 divergente");
            exigir(a[2+j].buffer==a[2].buffer &&
                ini(a[2+j])==((r*T+j)*dimensoes_modelo::GDN_CABECAS_V+h)*dimensoes_modelo::GDN_DIM_CABECA,
                "Linha publicacao GDN G2 divergente");
        }
        const uint64_t np[]={dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
                cap*dimensoes_modelo::GDN_DIM_CABECA,cap*dimensoes_modelo::GDN_DIM_CABECA,cap},
            ip[]={RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
                RH*cap*dimensoes_modelo::GDN_DIM_CABECA,RH*cap*dimensoes_modelo::GDN_DIM_CABECA,RH*cap},
            tot[]={slots*S,slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA,
                slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA,
                slots*dimensoes_modelo::GDN_CABECAS_V*cap};
        const uint32_t dp[]={ck,2,2,1};
        for(uint32_t i=0;i<4;++i) {
            span(v,a[3+T+i],3,dp[i],np[i],"Pool publicacao GDN G2 divergente");
            exigir(ini(a[3+T+i])==ip[i] && v[a[3+T+i].buffer].elementos==tot[i],
                "Faixa virtual de pool da publicacao GDN G2 divergente");
            estado(p,a,3+T+i);
        }
        const uint64_t nc[]={slots,req,req+1};
        for(uint32_t i=0;i<3;++i) {
            span(v,a[7+T+i],1,4,nc[i],"Controle publicacao GDN G2 divergente");
            exigir(!ini(a[7+T+i]),"Controle publicacao GDN G2 inteiro");
            readonly(v,a[7+T+i],"Controles publicacao GDN G2 readonly");
        }
        estado(p,a,2+T);
        return;
    }
    if(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==1) {
        // R73: publisher de um (request, head); pools declarados nas faixas VIRTUAIS do (r,h),
        // disjuntas entre requests (o device recusa slot vivo compartilhado entre escritores);
        // espelha contrato_publicar_gdn_r73.
        exigir((T==1 || T==4) && tmax>=T && tmax<=4 && cap>=2*tmax && cap<=256 && slots>=1 && slots<=65536 &&
            req>=1 && req<=8 && req<=slots && t.requisicao>=0 && uint64_t(t.requisicao)<req && t.cabeca>=0 &&
            t.cabeca<dimensoes_modelo::GDN_CABECAS_V && t.acessos_quantidade==10+3*T,"Publicacao GDN R73 forma divergente");
        const uint64_t r=uint64_t(t.requisicao),h=uint64_t(t.cabeca),RH=r*dimensoes_modelo::GDN_CABECAS_V+h,
            S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA;
        const uint32_t ck=v[a[3+3*T].buffer].dtype;
        exigir(ck==1 || ck==2,"Checkpoint publicacao GDN R73 F32/BF16");
        span(v,a[0],1,1,T*dimensoes_modelo::GDN_CANAIS_CONV,"Prepared publicacao GDN R73 divergente");
        span(v,a[1],1,1,T*(2*dimensoes_modelo::GDN_CABECAS_V),"gb publicacao GDN R73 divergente");
        span(v,a[2+T],1,1,dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
            "Inicial publicacao GDN R73 divergente");
        exigir(ini(a[0])==r*T*dimensoes_modelo::GDN_CANAIS_CONV && ini(a[1])==r*T*(2*dimensoes_modelo::GDN_CABECAS_V) &&
            ini(a[2+T])==RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
            "Faixas publicacao GDN R73 divergentes");
        for(uint32_t j=0;j<T;++j) {
            const uint64_t lh=((r*T+j)*dimensoes_modelo::GDN_CABECAS_V+h)*dimensoes_modelo::GDN_DIM_CABECA;
            span(v,a[2+j],1,1,dimensoes_modelo::GDN_DIM_CABECA,"u publicacao GDN R73 divergente");
            span(v,a[3+T+j],1,1,dimensoes_modelo::GDN_DIM_CABECA,"y publicacao GDN R73 divergente");
            span(v,a[3+2*T+j],2,2,dimensoes_modelo::GDN_DIM_CABECA,"Saida publicacao GDN R73 divergente");
            exigir(a[2+j].buffer==a[2].buffer && a[3+T+j].buffer==a[3+T].buffer &&
                a[3+2*T+j].buffer==a[3+2*T].buffer && ini(a[2+j])==lh && ini(a[3+T+j])==lh && ini(a[3+2*T+j])==lh,
                "Linha publicacao GDN R73 divergente");
        }
        const uint64_t np[]={dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
                cap*dimensoes_modelo::GDN_DIM_CABECA,cap*dimensoes_modelo::GDN_DIM_CABECA,cap},
            ip[]={RH*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA,
                RH*cap*dimensoes_modelo::GDN_DIM_CABECA,RH*cap*dimensoes_modelo::GDN_DIM_CABECA,RH*cap},
            tot[]={slots*S,slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA,
                slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA,
                slots*dimensoes_modelo::GDN_CABECAS_V*cap};
        const uint32_t dp[]={ck,2,2,1};
        for(uint32_t i=0;i<4;++i) {
            span(v,a[3+3*T+i],3,dp[i],np[i],"Pool publicacao GDN R73 divergente");
            exigir(ini(a[3+3*T+i])==ip[i] && v[a[3+3*T+i].buffer].elementos==tot[i],
                "Faixa virtual de pool da publicacao GDN R73 divergente");
            estado(p,a,3+3*T+i);
        }
        const uint64_t nc[]={slots,req,req+1};
        for(uint32_t i=0;i<3;++i) {
            span(v,a[7+3*T+i],1,4,nc[i],"Controle publicacao GDN R73 divergente");
            exigir(!ini(a[7+3*T+i]),"Controle publicacao GDN R73 inteiro");
            readonly(v,a[7+3*T+i],"Controles publicacao GDN R73 readonly");
        }
        estado(p,a,2+T);
        return;
    }
    exigir(t.acessos_quantidade==13 && (T==1 || T==4) && tmax>=T && tmax<=4 && cap>=2*tmax && cap<=256 &&
        slots>=1 && slots<=65536 && req>=1 && req<=8 && t.requisicao>=0 && uint64_t(t.requisicao)<req,
        "Publicacao GDN U3 forma divergente");
    const uint64_t HD=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA,
        S=dimensoes_modelo::GDN_CABECAS_V*dimensoes_modelo::GDN_DIM_CABECA*dimensoes_modelo::GDN_DIM_CABECA;
    const uint32_t ck=v[a[6].buffer].dtype;
    exigir(ck==1 || ck==2,"Checkpoint publicacao GDN U3 F32/BF16");
    const uint64_t n[]={T*dimensoes_modelo::GDN_CANAIS_CONV,T*(2*dimensoes_modelo::GDN_CABECAS_V),T*HD,S,T*HD,T*HD,
        slots*S,slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA,
        slots*dimensoes_modelo::GDN_CABECAS_V*cap*dimensoes_modelo::GDN_DIM_CABECA,
        slots*dimensoes_modelo::GDN_CABECAS_V*cap,slots,1,2};
    const uint32_t d[]={1,1,1,1,1,2,ck,2,2,1,4,4,4},m[]={1,1,1,1,1,2,3,3,3,3,1,1,1};
    for(uint32_t i=0;i<13;++i)span(v,a[i],m[i],d[i],n[i],"Span publicacao GDN U3 divergente");
    for(uint32_t i=6;i<11;++i)exigir(!ini(a[i]),"Pools publicacao GDN U3 inteiros");
    for(uint32_t i=10;i<13;++i)readonly(v,a[i],"Controles publicacao GDN U3 readonly");
    for(uint32_t i=6;i<10;++i)estado(p,a,i);
    estado(p,a,3);
}
/**
 * GDN_GATE U3 (CORPO 11): gated RMSNorm por linha (4 acessos) ou GATE do G2 por (request, head) (20, PROF-GDN).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos conforme a forma
 * @return void
 * @throws std::runtime_error forma, spans, linhas ou controles divergentes
 * @llmdoc Espelha contrato_gdn_gate_p3; EPS_BITS fixo (0x358637bd), sem GEMMA; peso readonly inteiro.
 */
inline void gate(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    if(t.acessos_quantidade==20) {
        // PROF-GDN: GATE do G2 por (request, head): máscara do publisher + core BF16 + GDN_GATE lendo y F32;
        // espelha contrato_gdn_gate_p3 (gdn_fatias_p3.h).
        const uint64_t cap=parametro_host(g,t,Parametro::CONTEXTO),slots=parametro_host(g,t,Parametro::LOTE_BUFFER),
            r=uint64_t(t.requisicao),h=uint64_t(t.cabeca);
        exigir(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==2 && parametro_host(g,t,Parametro::TAMANHO)==4 &&
            !parametro_host(g,t,Parametro::GEMMA) &&
            parametro_host(g,t,Parametro::EPS_BITS,0x358637bdu)==0x358637bdu && cap>=8 && cap<=256 &&
            slots>=1 && slots<=65536 && t.cabeca>=0 && t.cabeca<dimensoes_modelo::GDN_CABECAS_V && t.requisicao>=0 &&
            t.requisicao<8 &&
            t.quantidade==128,"GDN_GATE P3 forma divergente");
        for(uint32_t j=0;j<4;++j) {
            const uint64_t row=r*4+j,lh=(row*dimensoes_modelo::GDN_CABECAS_V+h)*128;
            span(v,a[j],1,1,128,"Span y GATE P3 divergente");span(v,a[4+j],2,2,128,"Span core GATE P3 divergente");
            span(v,a[8+j],1,2,128,"Span z GATE P3 divergente");span(v,a[13+j],2,2,128,"Span norm.saida GATE P3 divergente");
            exigir(a[j].buffer==a[0].buffer && a[4+j].buffer==a[4].buffer && a[8+j].buffer==a[8].buffer &&
                a[13+j].buffer==a[13].buffer && ini(a[j])==lh && ini(a[4+j])==lh &&
                ini(a[8+j])==row*dimensoes_modelo::GDN_LINHAS_ENTRADA+dimensoes_modelo::GDN_CANAIS_CONV+h*128 &&
                ini(a[13+j])==row*dimensoes_modelo::GDN_DIM_V+h*128,"Linha GATE P3 divergente");
        }
        span(v,a[12],1,2,128,"Peso da norma GATE P3 divergente");
        readonly(v,a[12],"Peso da norma GATE P3 readonly");exigir(!ini(a[12]),"Peso da norma GATE P3 inteiro");
        const uint64_t nc[]={slots,1,2},ic[]={0,r,r};
        for(uint32_t i=0;i<3;++i) {
            span(v,a[17+i],1,4,nc[i],"Controle GATE P3 divergente");
            exigir(ini(a[17+i])==ic[i],"Controle GATE P3 fora do lugar");
            readonly(v,a[17+i],"Controles GATE P3 readonly");
        }
        exigir(a[4].buffer!=a[13].buffer && a[4].buffer!=a[8].buffer && a[13].buffer!=a[8].buffer,
            "Buffers GATE P3 distintos");
        return;
    }
    exigir(t.acessos_quantidade==4 && t.quantidade==128 && !parametro_host(g,t,Parametro::GEMMA) &&
        parametro_host(g,t,Parametro::EPS_BITS,0x358637bdu)==0x358637bdu,"Gated RMSNorm GDN U3 divergente");
    for(uint32_t i=0;i<4;++i)span(v,a[i],i==3?2:1,2,128,"Span gated RMSNorm GDN U3 divergente");
    readonly(v,a[2],"Peso gated RMSNorm GDN U3 readonly");
    exigir(!ini(a[2]),"Peso gated RMSNorm GDN U3 inteiro");
}
/**
 * Cópia de estado GDN U3 (128x128 F32) entre buffers distintos.
 *
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (origem, destino)
 * @param p papel (ambos declarados estado)
 * @return void
 * @throws std::runtime_error forma, spans ou buffers iguais
 * @llmdoc Os dois lados entram na regra de versões.
 */
inline void copiar_estado(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    exigir(t.acessos_quantidade==2 && t.quantidade==128*128,"Copia de estado GDN U3 divergente");
    span(v,a[0],1,1,128*128,"Origem copia estado GDN U3 divergente");
    span(v,a[1],2,1,128*128,"Destino copia estado GDN U3 divergente");
    exigir(a[0].buffer!=a[1].buffer,"Copia estado GDN U3 exige buffers distintos");
    estado(p,a,0);estado(p,a,1);
}
// Faixa do composto U3 (GDN 3..12, PLE 13..19); U4/U5/U6 usam 20..69 com
// admissoes proprias e nao sao capturadas por este predicado.
/**
 * Faixa do composto U3 (GDN 3..12, PLE 13..19).
 *
 * @llmdoc U4/U5/U6 usam 20..69 com admissões próprias e não são capturados por corpo_u3.
 */
constexpr uint64_t CORPO_U3_PRIMEIRO=3,CORPO_U3_ULTIMO=19;
/**
 * Diz se o CORPO está na faixa U3/U3b.
 *
 * @param corpo valor do parâmetro CORPO
 * @return bool true em [3,19]
 * @llmdoc Predicado de lista_u3.
 */
inline bool corpo_u3(uint64_t corpo) { return corpo>=CORPO_U3_PRIMEIRO && corpo<=CORPO_U3_ULTIMO; }
/**
 * Diz se a lista tem alguma tarefa da faixa U3/U3b.
 *
 * @param g grafo do host
 * @return bool true se alguma tarefa tem CORPO em [3,19]
 * @llmdoc Varre todas as tarefas.
 */
inline bool lista_u3(const GrafoHost& g) {
    for(const auto& t:g.tarefas)if(corpo_u3(parametro_host(g,t,Parametro::CORPO)))return true;
    return false;
}
}  // namespace gdn_composto

// U3b-PLE: contratos HOST dos corpos 13..19 (espelham validar_ple_composto e os
// validadores existentes do caller PLE). Pools ngram (I64) e conv (BF16) sao
// estados versionados como o pool conv GDN; controles do caller sao I32 readonly.
namespace ple_composto {
using namespace gdn_composto;
/**
 * Exige buffer readonly (imutavel==1).
 *
 * @param v bindings da sessão
 * @param a acesso
 * @param e mensagem da recusa
 * @return void
 * @throws std::runtime_error se o buffer não for imutável
 * @llmdoc Mesmo contrato de gdn_composto::readonly.
 */
inline void ro(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* e) {
    exigir(v[a.buffer].imutavel==1,e);
}
/**
 * Snapshot PLE U3 (COPIAR, 3 acessos): copia as linhas dos slots lidos do pool (I64 ou BF16) para a saída.
 *
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (pool, slots I32, saída)
 * @param p papel (pool declarado estado)
 * @return void
 * @throws std::runtime_error forma ou spans divergentes
 * @llmdoc Pool inteiro e múltiplo da linha; req em [1,8]; slots readonly.
 */
inline void snapshot(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    exigir(t.opcode==uint32_t(Opcode::COPIAR) && t.acessos_quantidade==3,"Snapshot PLE U3 exige COPIAR com 3 acessos");
    const uint32_t dt=v[a[0].buffer].dtype;
    const uint64_t req=qtd(a[1]),linha=req?qtd(a[2])/req:0;
    exigir((dt==5 || dt==2) && req>=1 && req<=8 && linha && linha*req==qtd(a[2]) && qtd(a[0])%linha==0,
        "Snapshot PLE U3 forma divergente");
    span(v,a[0],1,dt,qtd(a[0]),"Pool snapshot PLE U3 divergente");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==qtd(a[0]),"Pool snapshot PLE U3 inteiro");
    span(v,a[1],1,4,req,"Slots snapshot PLE U3 divergentes");ro(v,a[1],"Slots snapshot PLE U3 readonly");
    span(v,a[2],2,dt,req*linha,"Saida snapshot PLE U3 divergente");
    estado(p,a,0);
}
/**
 * Publisher PLE U3 (PUBLICAR_ESTADO): fase 1 ngram (I64, 1 canal, width 2) ou fase 2 conv (BF16, 10240 canais,
 * width 9), pool inteiro ou, no PACOTE-PLE, faixa VIRTUAL canal-major [c0*S*cap, +n*S*cap).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (entrada, snapshot, pool, starts, 4 controles, contexto ngram na fase 1)
 * @param p papel (pool declarado estado)
 * @return void
 * @throws std::runtime_error forma, spans, faixa do pool ou controles divergentes
 * @llmdoc Espelha validar_publicacao_ple_caller; M em {1,4} com req=1 ou {req, 4*req}; cap em {width, width+3}.
 */
inline void publicar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t fase=parametro_host(g,t,Parametro::ENTRADA_ISOLADA),m=parametro_host(g,t,Parametro::M),
        req=parametro_host(g,t,Parametro::PARTES),cap=parametro_host(g,t,Parametro::CONTEXTO),
        write=parametro_host(g,t,Parametro::K_QUANTIDADE),ch=fase==1?1:10240,width=fase==1?2:9;
    exigir(t.opcode==uint32_t(Opcode::PUBLICAR_ESTADO) && (fase==1 || fase==2) &&
        t.acessos_quantidade==(fase==1?9u:8u) && req>=1 && req<=8 &&
        (req==1 ? (m==1 || m==4) : (m==req || m==4*req)) && (cap==width || cap==width+3) &&
        (write==width || write==cap),"Publisher PLE U3 forma divergente");
    const uint32_t dt=fase==1?5:2;
    span(v,a[0],1,dt,m*ch,"Entrada publisher PLE U3 divergente");
    span(v,a[1],1,dt,req*ch*cap,"Snapshot publisher PLE U3 divergente");
    if(fase==2 && t.quantidade) {
        // PACOTE-PLE: publicação conv por faixa de canais [inicio, +quantidade); o pool declara a faixa VIRTUAL
        // canal-major [c0*S*cap, +n*S*cap) (espelha validar_publicacao_ple_caller).
        const uint64_t el=v[a[2].buffer].elementos,c0=uint64_t(t.inicio),n=t.quantidade;
        exigir(c0%64==0 && c0+n<=ch && el && el%(ch*cap)==0,"Faixa publisher PLE U3 divergente");
        const uint64_t S=el/(ch*cap);
        span(v,a[2],3,dt,n*S*cap,"Pool publisher PLE U3 divergente");
        exigir(ini(a[2])==c0*S*cap,"Faixa virtual de pool publisher PLE U3 divergente");
    } else
    {
    span(v,a[2],3,dt,qtd(a[2]),"Pool publisher PLE U3 divergente");
    exigir(!ini(a[2]) && v[a[2].buffer].elementos==qtd(a[2]) && qtd(a[2]) && qtd(a[2])%(ch*cap)==0,
        "Pool publisher PLE U3 exige slots completos");
    }
    span(v,a[3],1,4,req+1,"Starts publisher PLE U3 divergentes");
    for(uint32_t i=3;i<8;++i) {
        if(i>3)span(v,a[i],1,4,req,"Controle publisher PLE U3 divergente");
        ro(v,a[i],"Controles publisher PLE U3 readonly");
    }
    if(fase==1)span(v,a[8],2,5,req*2,"Contexto ngram PLE U3 divergente");
    estado(p,a,2);
}
/**
 * Corpos literais da PLE U3 (ENTRADA_ISOLADA=1): PLE_HASH caller, PLE_GATHER e PLE_GATE.
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos conforme o opcode
 * @return void
 * @throws std::runtime_error forma ou spans divergentes
 * @llmdoc Espelha validar_ple_caller (device, operacoes_ple.h) para HASH/GATHER e o contrato do gate. Usado
 *   também sem CORPO desde o ESPELHOS2 (admissao_composta.h). Os valores lidos pelo device na admissão (starts,
 *   sizes/offsets, ids, escala) ficam fora do host. O HASH admite M até 64 com PARTES=1 (prefill); com várias
 *   requisições preserva M em {PARTES, 4*PARTES}. O gather legado de quatro acessos mantém M até 32.
 */
inline void literal(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==1,"Corpo literal PLE U3 exige ENTRADA_ISOLADA=1");
    if(t.opcode==uint32_t(Opcode::PLE_HASH)) {
        const uint64_t req=parametro_host(g,t,Parametro::PARTES);
        exigir(t.acessos_quantidade==7 && m>=1 && m<=64 && req>=1 && req<=8 &&
            parametro_host(g,t,Parametro::NGRAM)==3 && parametro_host(g,t,Parametro::HEADS_NGRAM)==8,
            "Hash PLE U3 forma divergente");
        // HASH-HOST: espelha validar_ple_caller (req>1 ⇒ M ∈ {req, 4*req}: um ou quatro tokens por requisição). O
        // limite de 4 tokens por requisição nos starts é dado lido pelo device e fica fora do host.
        exigir(req==1 || m==req || m==4*req,"Hash PLE U3 M fora de {PARTES, 4*PARTES} com PARTES>1");
        const uint64_t n[]={m,req*2,req+1,3,16,16,m*16};
        for(uint32_t i=0;i<7;++i)span(v,a[i],i==6?2:1,i==2?4:5,n[i],"Span hash PLE U3 divergente");
        for(uint32_t i=2;i<6;++i)ro(v,a[i],"Starts/constantes hash PLE U3 readonly");
    } else if(t.opcode==uint32_t(Opcode::PLE_GATHER)) {
        exigir(t.acessos_quantidade==4 && m>=1 && m<=32,"Gather PLE U3 forma divergente");
        span(v,a[0],1,5,m*16,"IDs gather PLE U3 divergentes");
        span(v,a[1],1,3,qtd(a[1]),"Tabela PLE U3 divergente");
        exigir(!ini(a[1]) && v[a[1].buffer].elementos==51200245760ull,"Tabela PLE U3 inteira (320001536x160 FP8)");
        ro(v,a[1],"Tabela PLE U3 readonly");
        span(v,a[2],1,1,1,"Escala PLE U3 divergente");ro(v,a[2],"Escala PLE U3 readonly");
        span(v,a[3],2,1,m*2560,"Saida gather PLE U3 divergente");
    } else {
        const bool pub_bf16=false;
        exigir(t.opcode==uint32_t(Opcode::PLE_GATE) && (t.acessos_quantidade==4 || pub_bf16) &&
            parametro_host(g,t,Parametro::HC)==4 && parametro_host(g,t,Parametro::HIDDEN)==2560,
            "Gate PLE U3 forma divergente");
        const uint64_t b=qtd(a[0])/10240;
        exigir(b>=1 && b<=32 && qtd(a[0])==b*10240,"Gate PLE U3 linhas divergentes");
        span(v,a[0],1,2,b*10240,"Key gate PLE U3 divergente");span(v,a[1],1,2,b*10240,"Query gate PLE U3 divergente");
        span(v,a[2],1,2,b*2560,"Value gate PLE U3 divergente");span(v,a[3],2,1,b*10240,"Saida gate PLE U3 divergente");
        if(pub_bf16) {
            span(v,a[4],2,2,b*10240,"Publicacao BF16 gate PLE U3 divergente");
            exigir(a[4].buffer!=a[3].buffer,"Publicacao BF16 gate PLE U3 sobre a saida F32");
        }
    }
}
/**
 * Publicação BF16 da PLE U3: COPIAR F32→BF16 (2 acessos) ou SOMAR BF16 (3 acessos).
 *
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos
 * @return void
 * @throws std::runtime_error forma ou spans divergentes
 * @llmdoc n em [1, 32*10240].
 */
inline void bf16(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t n=t.quantidade;
    exigir(n>=1 && n<=32ull*10240,"Publicacao BF16 PLE U3 tamanho divergente");
    if(t.opcode==uint32_t(Opcode::COPIAR)) {
        exigir(t.acessos_quantidade==2,"Publicacao BF16 PLE U3 exige 2 acessos");
        span(v,a[0],1,1,n,"Origem F32 PLE U3 divergente");span(v,a[1],2,2,n,"Destino BF16 PLE U3 divergente");
    } else {
        exigir(t.opcode==uint32_t(Opcode::SOMAR) && t.acessos_quantidade==3,"Soma BF16 PLE U3 exige SOMAR 3 acessos");
        for(uint32_t i=0;i<3;++i)span(v,a[i],i==2?2:1,2,n,"Span soma BF16 PLE U3 divergente");
    }
}
/**
 * GEMM PLE U3 (key 10240x2560 ou value 2560x2560), BF16, tiles de 16 colunas por bloco de 16 linhas (cabeca).
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (x, w, rows linhas de saída)
 * @return void
 * @throws std::runtime_error forma, ordem, spans ou linhas divergentes
 * @llmdoc ENTRADA_ISOLADA=1 (R46) só nas formas fechadas de ple_key_ordem_fechada (n=10240, m<=8 ou m%4==0).
 */
inline void gemm(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),k=parametro_host(g,t,Parametro::K);
    exigir(((n==10240 && k==2560) || (n==2560 && k==2560)) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && m>=1 && m<=32 && t.cabeca>=0 &&
        uint64_t(t.cabeca)<(m+15)/16 && t.inicio%16==0 && t.inicio<n && t.quantidade==16,
        "GEMM PLE U3 forma/tile divergente");
    // R46: ENTRADA_ISOLADA=1 = ordem hipBLASLt Original do key, só nas formas fechadas
    // (espelha ple_key_ordem_fechada de operacoes.h e runtime.gdn_composto_u3_mi300).
    const uint64_t ordem=parametro_host(g,t,Parametro::ENTRADA_ISOLADA);
    const bool fechada=n==10240 && ((m>=1 && m<=8) || m%4==0);
    exigir(ordem==0 || (ordem==1 && fechada),"GEMM PLE U3 ordem Original fora das formas fechadas");
    const uint32_t rows=uint32_t(std::min<uint64_t>(16,m-uint64_t(t.cabeca)*16));
    exigir(t.acessos_quantidade==2+rows,"GEMM PLE U3 acessos divergentes");
    span(v,a[0],1,2,m*k,"Entrada GEMM PLE U3 divergente");span(v,a[1],1,2,n*k,"Peso GEMM PLE U3 divergente");
    ro(v,a[1],"Peso GEMM PLE U3 readonly");
    exigir(!ini(a[0]) && !ini(a[1]) && v[a[0].buffer].elementos==m*k && v[a[1].buffer].elementos==n*k &&
        v[a[2].buffer].elementos==m*n,"Spans GEMM PLE U3 divergentes");
    for(uint32_t r=0;r<rows;++r) {
        span(v,a[2+r],2,2,16,"Saida GEMM PLE U3 divergente");
        exigir(a[2+r].buffer==a[2].buffer && ini(a[2+r])==(uint64_t(t.cabeca)*16+r)*n+t.inicio,"Linha GEMM PLE U3 divergente");
    }
    hc_composto::conferir_spans_distintos(v,a,3);
}
/**
 * Conv PLE U3 (CONVOLUCAO, dilatação 3) de um request numa faixa de canais, pool inteiro de slots.
 *
 * @param g grafo do host
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos (entrada, peso, pool, 5 controles, q linhas de saída)
 * @param p papel (pool declarado estado)
 * @return void
 * @throws std::runtime_error forma, spans, controles ou linhas divergentes
 * @llmdoc L 9 ou 12 (12 obrigatório com ACEITES_BUFFER); controles indexados pelo request.
 */
inline void conv(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t C=parametro_host(g,t,Parametro::CANAIS),q=parametro_host(g,t,Parametro::CONTEXTO),
        L=parametro_host(g,t,Parametro::TAMANHO),slots=parametro_host(g,t,Parametro::LOTE_BUFFER),
        spec=parametro_host(g,t,Parametro::ACEITES_BUFFER),reqs=parametro_host(g,t,Parametro::PARTES);
    exigir(t.opcode==uint32_t(Opcode::CONVOLUCAO) && C==10240 && parametro_host(g,t,Parametro::KERNEL)==4 &&
        parametro_host(g,t,Parametro::DILATACAO)==3 && (q==1 || q==4) && (L==9 || L==12) && spec<=1 &&
        (!spec || L==12) && slots>=1 && slots<=65536 && reqs>=1 && reqs<=8 && t.requisicao>=0 &&
        uint64_t(t.requisicao)<reqs && t.quantidade>=1 && t.inicio%64==0 && uint64_t(t.inicio)+t.quantidade<=C &&
        t.acessos_quantidade==8+q,"Conv PLE U3 forma divergente");
    const uint64_t r=uint64_t(t.requisicao);
    span(v,a[0],1,2,q*C,"Entrada conv PLE U3 divergente");exigir(ini(a[0])==r*q*C,"Linhas conv PLE U3 divergentes");
    span(v,a[1],1,2,C*4,"Peso conv PLE U3 divergente");ro(v,a[1],"Peso conv PLE U3 readonly");
    span(v,a[2],1,2,slots*C*L,"Pool conv PLE U3 divergente");
    exigir(!ini(a[2]) && v[a[2].buffer].elementos==slots*C*L,"Pool conv PLE U3 exige slots completos");
    for(uint32_t i=3;i<8;++i) {
        span(v,a[i],1,4,i==3?2:1,"Controle conv PLE U3 divergente");
        exigir(ini(a[i])==r,"Controle conv PLE U3 fora do request");ro(v,a[i],"Controles conv PLE U3 readonly");
    }
    for(uint32_t j=0;j<q;++j) {
        span(v,a[8+j],2,2,t.quantidade,"Saida conv PLE U3 divergente");
        exigir(a[8+j].buffer==a[8].buffer && ini(a[8+j])==(r*q+j)*C+t.inicio,"Linha conv PLE U3 divergente");
    }
    estado(p,a,2);
}
}  // namespace ple_composto
// U6 (CORPO 60..69): contratos HOST da saida/MTP (saida_composta::tarefa),
// usados pelo despacho unico de admissao_composta.h.
#include "saida_composta_host.h"
// R33: o laco de admissao (antes admitir_u3_composto) virou admitir_composto em
// admissao_composta.h, com despacho por faixa de CORPO para U2/U3/U3b/U4/U5/U6.
