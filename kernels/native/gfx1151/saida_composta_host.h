// U6: admissao HOST das tarefas CORPO 60..69 na lista composta (espelho dos
// predicados device de saida_composta.h). Incluido por gdn_composto.h depois do
// namespace gdn_composto e chamado por admitir_u3_composto (ponto de merge unico).
// Todos os acessos U6 sao ativacoes (writer unico, RAW direto) ou entradas/pesos
// readonly: U6 nao declara estado versionado. Valores dependentes de dados (ids,
// num_bonus) sao conferidos na validação antes do corpo, depois do produtor.
//
// Responsabilidades:
// - conferir no host a forma, os dtypes e os spans de cada CORPO 60..69 (embedding, lm_head literal, faixa e P4
//   W8A16, poda, argmax, controles MTP, fusão, FC e norma do draft), com a mesma regra do contrato de device;
// - derivar os ramos das hyper-connections de dimensoes_modelo.h; VOCAB e H ficam literais, como U6_VOCAB e
//   U6_HIDDEN no device, porque os corpos admitidos (lm_head, P4, poda, norma do draft) são presos à forma de hoje.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395 F4: o P4 do gfx1151 tem 320 faixas (faixas_p4.h), igual ao device.
#pragma once
#include "alvo_gpu.h"  // MK_ALVO_GRID_BASE igual ao device
#include "faixas_p4.h"  // PORTE-395 F4: faixas do P4 no gfx1151
#include "dimensoes_modelo.h"
namespace saida_composta {
constexpr uint64_t VOCAB=dimensoes_modelo::VOCABULARIO,H=dimensoes_modelo::OCULTO,TILE=256,PARTES=(VOCAB+TILE-1)/TILE;
using gdn_composto::ini;using gdn_composto::qtd;using gdn_composto::span;using gdn_composto::readonly;
inline bool m_admitido(uint64_t m) {return (m>=1 && m<=8) || m==12 || m==16 || m==20 || m==24 || m==28 || m==32;}
inline void inteiro(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint64_t n,const char* erro) {
    exigir(a.buffer<v.size() && (v[a.buffer].dtype==4 || v[a.buffer].dtype==5),erro);
    span(v,a,modo,v[a.buffer].dtype,n,erro);
}
/**
 * Espelho HOST de embedding_int8_descritor (saida_composta.h): CORPO 60 INT8 por linha do regime a16, 4 acessos.
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (uma por linha r = requisicao)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error qualquer campo fora do descritor de device
 * @llmdoc PORTE-395 DEVICE-SERVE. a0 id I32/I64 (LER, 1); a1 peso INT8 (binding FP8 = 3) readonly VOCAB·H inteiro,
 *   alinhado a 16 B; a2 escala F32 readonly [VOCAB] inteira; a3 resíduo HC F32 (r·HC·H, HC·H) num binding M·HC·H
 *   alinhado a 16 B, sem alias (mesmo buffer ou faixa física) com id, peso e escala. O valor do id fica no device.
 *   M admite 1..64 só nesta forma INT8 por linha; a forma BF16 mantém seu teto de 32.
 */
inline void embedding_int8(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),hc=parametro_host(g,t,Parametro::HC);
    exigir(t.opcode==uint32_t(Opcode::EMBEDDING) && t.acessos_quantidade==4 && m>=1 && m<=64 && (hc==1 || hc==dimensoes_modelo::HC_RAMOS) &&
        parametro_host(g,t,Parametro::HIDDEN)==H && parametro_host(g,t,Parametro::VOCAB)==VOCAB &&
        t.requisicao>=0 && uint64_t(t.requisicao)<m,"Embedding INT8 U6 forma divergente");
    const uint64_t r=uint64_t(t.requisicao);
    inteiro(v,a[0],1,1,"Id embedding INT8 U6 divergente");
    span(v,a[1],1,3,VOCAB*H,"Peso INT8 embedding U6 divergente");readonly(v,a[1],"Peso INT8 embedding U6 deve ser readonly");
    span(v,a[2],1,1,VOCAB,"Escala embedding INT8 U6 divergente");readonly(v,a[2],"Escala embedding INT8 U6 deve ser readonly");
    span(v,a[3],2,1,hc*H,"Residuo F32 embedding INT8 U6 divergente");
    exigir(!ini(a[1]) && v[a[1].buffer].elementos==VOCAB*H && !(v[a[1].buffer].endereco&15u) &&
        !ini(a[2]) && v[a[2].buffer].elementos==VOCAB && ini(a[3])==r*hc*H &&
        v[a[3].buffer].elementos==m*hc*H && !(v[a[3].buffer].endereco&15u),"Spans embedding INT8 U6 divergentes");
    const VinculoGPU y=v[a[3].buffer];
    const uint64_t yb=y.elementos*4;
    for(uint32_t i=0;i<3;++i) {
        const VinculoGPU b=v[a[i].buffer];
        const uint64_t bb=b.elementos*(i==1 ? 1 : (b.dtype==5 ? 8 : 4));
        exigir(a[i].buffer!=a[3].buffer && !(y.endereco<b.endereco+bb && b.endereco<y.endereco+yb),
            "Residuo embedding INT8 U6 com alias de id/peso/escala");
    }
}
/**
 * Contrato HOST do CORPO 60: 4 acessos = INT8 por linha (embedding_int8), 3 acessos = peso BF16 com saída BF16.
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (uma por linha r = requisicao)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error forma fora de contrato_embedding_u6 do device
 * @llmdoc Mesma regra de reconhecimento do device (acessos_quantidade == 4 decide a forma INT8).
 */
inline void embedding(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    if(t.acessos_quantidade==4) {embedding_int8(g,v,t,a);return;}
    const uint64_t m=parametro_host(g,t,Parametro::M),hc=parametro_host(g,t,Parametro::HC);
    exigir(t.opcode==uint32_t(Opcode::EMBEDDING) && t.acessos_quantidade==3 && m>=1 && m<=32 && (hc==1 || hc==dimensoes_modelo::HC_RAMOS) &&
        parametro_host(g,t,Parametro::HIDDEN)==H && parametro_host(g,t,Parametro::VOCAB)==VOCAB &&
        t.requisicao>=0 && uint64_t(t.requisicao)<m,"Embedding U6 forma divergente");
    const uint64_t r=uint64_t(t.requisicao);
    inteiro(v,a[0],1,1,"Id embedding U6 divergente");
    span(v,a[1],1,2,VOCAB*H,"Peso embedding U6 divergente");readonly(v,a[1],"Peso embedding U6 deve ser readonly");
    span(v,a[2],2,2,hc*H,"Saida embedding U6 divergente");
    exigir(!ini(a[1]) && v[a[1].buffer].elementos==VOCAB*H && ini(a[2])==r*hc*H &&
        v[a[2].buffer].elementos==m*hc*H,"Spans embedding U6 divergentes");
}
inline void head(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::GEMM) && parametro_host(g,t,Parametro::N)==VOCAB &&
        parametro_host(g,t,Parametro::K)==H && m_admitido(m) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && t.quantidade==16 && t.inicio%16==0 &&
        t.inicio<=VOCAB-16 && t.acessos_quantidade==2+m,"lm_head U6 forma/tile divergente");
    span(v,a[0],1,2,m*H,"Entrada lm_head U6 divergente");
    span(v,a[1],1,2,16*H,"Peso lm_head U6 divergente");readonly(v,a[1],"Peso lm_head U6 deve ser readonly");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==m*H && ini(a[1])==uint64_t(t.inicio)*H &&
        v[a[1].buffer].elementos==VOCAB*H,"Spans lm_head U6 divergentes");
    for(uint64_t r=0;r<m;++r) {
        span(v,a[2+r],2,2,16,"Logits lm_head U6 divergentes");
        exigir(a[2+r].buffer==a[2].buffer && ini(a[2+r])==r*VOCAB+t.inicio,"Linha lm_head U6 divergente");
    }
    exigir(v[a[2].buffer].elementos==m*VOCAB,"Logits lm_head U6 exigem M x VOCAB");
}
// F2-HEAD-RAPIDO: CORPO 61 em faixa de 256 colunas (= tile do argmax parcial), M<=16 (LSU2), com o argmax parcial
// fundido: por linha r, logits (r*VOCAB+inicio, 256), valor F32 e indice I64 em r*PARTES+tile.
// P4-CABECA-DRAFT: faixas casadas com o grid base do alvo, 608/512 CTAs (2/MP).
// gfx1151 (PORTE-395 F4): MK_P4_FAIXAS_POR_CTA faixas por CTA do grid base, 320 = 40 x 832 + 280 x 768 (faixas_p4.h).
constexpr uint64_t P4_PARTES=MK_ALVO_GRID_BASE*MK_P4_FAIXAS_POR_CTA,P4_Q=VOCAB/64/P4_PARTES,P4_R=VOCAB/64%P4_PARTES,
                   P4_LARGA=64*(P4_Q+1),P4_ESTREITA=64*P4_Q,P4_CORTE=P4_R*P4_LARGA;
static_assert(VOCAB%64==0 && P4_PARTES==320 && P4_LARGA==832 && P4_ESTREITA==768 && P4_LARGA!=P4_ESTREITA &&
              P4_ESTREITA!=TILE && P4_CORTE+(P4_PARTES-P4_R)*P4_ESTREITA==VOCAB,
              "P4-CABECA-DRAFT: faixas contíguas do alvo e distintas do tile de 256");
#define U6_HOST_ERRO_PODA_FAIXA "Poda faixa U6 exige inferiores M x 320 e superiores M x 15520"
#define U6_HOST_ERRO_PODA_REFAZER "Refazer poda U6 exige parciais M x 320"
#define U6_HOST_ERRO_PODA2_FAIXA "Poda-2 faixa U6 exige inferiores e supfaixa M x 320 e superiores M x 15520"
inline bool p4_faixa(uint64_t inicio,uint64_t quantidade,uint64_t& tile) {
    if(inicio<P4_CORTE) {
        if(quantidade!=P4_LARGA || inicio%P4_LARGA)return false;
        tile=inicio/P4_LARGA;return true;
    }
    const uint64_t d=inicio-P4_CORTE;
    if(quantidade!=P4_ESTREITA || d%P4_ESTREITA)return false;
    tile=P4_R+d/P4_ESTREITA;
    return tile<P4_PARTES;
}
// CABECA-PODADA-DRAFT: espelho de U6_PODADA_*, u6_podada_partes e u6_podada_faixa (saida_composta.h), cópia compacta
// de N linhas em faixas 448/384: (32768, 80), (36992, 91), (49152, 120), (65536, 160), (69760, 171).
constexpr uint64_t PODADA_LARGA=448,PODADA_ESTREITA=384;
/**
 * PARTES da cabeça podada de N colunas (espelho de u6_podada_partes).
 *
 * @param n colunas da cópia compacta
 * @return uint64_t PARTES, ou 0 fora da tabela
 * @llmdoc Mesma tabela fechada do device.
 */
constexpr uint64_t podada_partes(uint64_t n) {
    return n==32768 ? 80 : n==36992 ? 91 : n==49152 ? 120 : n==65536 ? 160 : n==69760 ? 171 : 0;
}
static_assert(podada_partes(32768)==80 && podada_partes(36992)==91 && podada_partes(49152)==120 &&
              podada_partes(65536)==160 && podada_partes(69760)==171 && 32768/64-6*80==32 && 36992/64-6*91==32 &&
              49152/64-6*120==48 && 65536/64-6*160==64 && 69760/64-6*171==64,
              "CABECA-PODADA-DRAFT: R x 448 + (PARTES - R) x 384 nas cinco formas");
/**
 * Faixa da cabeça podada no espaço compacto (espelho de u6_podada_faixa).
 *
 * @param n colunas da cópia compacta
 * @param inicio primeira coluna compacta
 * @param quantidade colunas
 * @param tile recebe a faixa 0..PARTES−1
 * @return bool false fora do leiaute ou N fora da tabela
 * @llmdoc Mesmas contas do device, sem ler parâmetro.
 */
inline bool podada_faixa(uint64_t n,uint64_t inicio,uint64_t quantidade,uint64_t& tile) {
    const uint64_t partes=podada_partes(n),r=n/64-6*partes,corte=r*PODADA_LARGA;
    if(!partes)return false;
    if(inicio<corte) {
        if(quantidade!=PODADA_LARGA || inicio%PODADA_LARGA)return false;
        tile=inicio/PODADA_LARGA;return true;
    }
    const uint64_t d=inicio-corte;
    if(quantidade!=PODADA_ESTREITA || d%PODADA_ESTREITA)return false;
    tile=r+d/PODADA_ESTREITA;
    return tile<partes;
}
#define VR_FORMA(q) false
/**
 * Espelho HOST de contrato_head_faixa_u6 (saida_composta.h) na faixa de 256 colunas (F2-HEAD-RAPIDO, peso BF16).
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (inicio múltiplo de 256, quantidade = 256)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc PORTE-395: no gfx1151 as larguras P4 (832/768) vão para head_faixa_w8a16 antes daqui (tarefa, CORPO 61),
 *   como validar_saida_composta no device; por isso esta forma só vê a faixa de 256 e o tile = inicio / 256.
 */
inline void head_faixa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    const uint64_t L=TILE,P=PARTES;
    exigir(t.opcode==uint32_t(Opcode::GEMM) && parametro_host(g,t,Parametro::N)==VOCAB &&
        parametro_host(g,t,Parametro::K)==H && ((m>=1 && m<=8) || m==12 || m==16) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && t.quantidade==L && t.inicio%L==0 &&
        t.inicio<=VOCAB-L && t.acessos_quantidade==2+3*m,"lm_head faixa U6 (F2) forma/tile divergente");
    span(v,a[0],1,2,m*H,"Entrada lm_head faixa U6 divergente");
    span(v,a[1],1,2,L*H,"Peso lm_head faixa U6 divergente");readonly(v,a[1],"Peso lm_head faixa U6 deve ser readonly");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==m*H && ini(a[1])==uint64_t(t.inicio)*H &&
        v[a[1].buffer].elementos==VOCAB*H,"Spans lm_head faixa U6 divergentes");
    const uint64_t tile=t.inicio/L;
    for(uint64_t r=0;r<m;++r) {
        const AcessoGPU* o=a+2+3*r;
        span(v,o[0],2,2,L,"Logits lm_head faixa U6 divergentes");
        span(v,o[1],2,1,1,"Maximo parcial lm_head faixa U6 divergente");
        span(v,o[2],2,5,1,"Indice parcial lm_head faixa U6 divergente");
        exigir(o[0].buffer==a[2].buffer && o[1].buffer==a[3].buffer && o[2].buffer==a[4].buffer &&
            ini(o[0])==r*VOCAB+t.inicio && ini(o[1])==r*P+tile && ini(o[2])==r*P+tile,
            "Linha lm_head faixa U6 divergente");
    }
    exigir(v[a[2].buffer].elementos==m*VOCAB && v[a[3].buffer].elementos==m*P &&
        v[a[4].buffer].elementos==m*P,"lm_head faixa U6 exige logits M x VOCAB e parciais M x PARTES");
    const uint32_t ids[5]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer};
    for(uint32_t i=0;i<5;++i)for(uint32_t j=i+1;j<5;++j)exigir(ids[i]!=ids[j],"lm_head faixa U6 com buffers repetidos");
}
/**
 * Espelho HOST de um bloco B1 de contrato_head_faixa_w8a16 (saida_w8a16.h): CORPO 61 W8A16.
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (inicio/quantidade = faixa P4 ou da cabeça podada)
 * @param a início do bloco de acessos da vaga
 * @param nacessos acessos do bloco (3 + 3M + podada)
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc Compartilhado entre tarefa B1 e cada bloco da forma por vagas (head_faixa_w8a16).
 */
inline void head_faixa_w8a16_bloco(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,
                                   const AcessoGPU* a,uint32_t nacessos) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N);
    const bool podada=podada_partes(n)!=0;
    uint64_t faixa=0;
    exigir(t.opcode==uint32_t(Opcode::GEMM) && (n==VOCAB || podada) &&
        parametro_host(g,t,Parametro::K)==H && (m==1 || m==2 || m==4) && (!podada || m==1) &&
        !parametro_host(g,t,Parametro::FP8) &&
        (podada ? podada_faixa(n,t.inicio,t.quantidade,faixa) : p4_faixa(t.inicio,t.quantidade,faixa)) &&
        nacessos==3+3*m+(podada ? 1 : 0),
        "lm_head faixa P4 W8A16 U6 forma divergente");
    const uint64_t L=t.quantidade,P=podada ? podada_partes(n) : P4_PARTES;
    if(podada) {
        const AcessoGPU& mp=a[3+3*m];
        span(v,mp,1,4,n,"Mapa da cabeça podada W8A16 U6 divergente");
        readonly(v,mp,"Mapa da cabeça podada W8A16 U6 deve ser readonly");
        exigir(!ini(mp) && v[mp.buffer].elementos==n,"Mapa da cabeça podada W8A16 U6 exige I32 [N] inteiro");
        for(uint32_t i=0;i<6;++i)exigir(a[i].buffer!=mp.buffer,"Mapa da cabeça podada W8A16 U6 com buffer repetido");
    }
    exigir(a[3].buffer<v.size() && (v[a[3].buffer].dtype==2 || v[a[3].buffer].dtype==1),
        "Logits lm_head faixa P4 W8A16 U6 exigem BF16 ou F32");
    const uint32_t dty=v[a[3].buffer].dtype;
    span(v,a[0],1,2,m*H,"Entrada lm_head faixa P4 W8A16 U6 divergente");
    span(v,a[1],1,3,L*H,"Peso INT8 lm_head faixa P4 W8A16 U6 divergente");
    readonly(v,a[1],"Peso INT8 lm_head faixa P4 W8A16 U6 deve ser readonly");
    span(v,a[2],1,1,L,"Escala lm_head faixa P4 W8A16 U6 divergente");
    readonly(v,a[2],"Escala lm_head faixa P4 W8A16 U6 deve ser readonly");
    exigir(ini(a[0])%H==0 && ini(a[1])==uint64_t(t.inicio)*H && v[a[1].buffer].elementos==n*H &&
        !(v[a[1].buffer].endereco&15u) && ini(a[2])==t.inicio && v[a[2].buffer].elementos==n,
        "Spans lm_head faixa P4 W8A16 U6 divergentes");
    for(uint64_t r=0;r<m;++r) {
        const AcessoGPU* o=a+3+3*r;
        exigir(o[0].buffer==a[3].buffer && o[1].buffer==a[4].buffer && o[2].buffer==a[5].buffer,
            "Linha lm_head faixa P4 W8A16 U6 fora dos buffers da linha 0");
        span(v,o[0],2,dty,L,"Logits lm_head faixa P4 W8A16 U6 divergentes");
        span(v,o[1],2,1,1,"Maximo parcial lm_head faixa P4 W8A16 U6 divergente");
        span(v,o[2],2,5,1,"Indice parcial lm_head faixa P4 W8A16 U6 divergente");
        exigir(ini(o[0])==r*n+t.inicio && ini(o[1])==r*P+faixa && ini(o[2])==r*P+faixa,
            "Linha lm_head faixa P4 W8A16 U6 divergente");
    }
    const VinculoGPU y=v[a[3].buffer],x=v[a[0].buffer],w=v[a[1].buffer];
    exigir(y.elementos==m*n && v[a[4].buffer].elementos==m*P && v[a[5].buffer].elementos==m*P,
        "lm_head faixa P4 W8A16 U6 exige logits M x N e parciais M x PARTES");
    const uint32_t ids[6]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer,a[5].buffer};
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j)exigir(ids[i]!=ids[j],"lm_head faixa P4 W8A16 U6 com buffers repetidos");
    const uint64_t yb=y.elementos*(dty==1 ? 4 : 2);
    exigir(!(y.endereco<x.endereco+x.elementos*2 && x.endereco<y.endereco+yb) &&
        !(y.endereco<w.endereco+w.elementos && w.endereco<y.endereco+yb),"Logits lm_head faixa P4 W8A16 U6 com alias de x/peso");
}
/**
 * Espelho HOST de contrato_head_faixa_w8a16 (saida_w8a16.h): CORPO 61 na faixa P4 com peso INT8 por canal (B1 ou
 * forma por vagas B7.2/B7.4).
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (inicio/quantidade = faixa P4 de 832/768 ou podada de 448/384 colunas)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc PORTE-395 DEVICE-SERVE + F7 B7.2/B7.4. Aceita tarefa B1 comum ou forma por vagas (V = 2, 3 ou 4 blocos
 *   consecutivos de 15 acessos no lm_head M=4 ou 7 acessos na base comum da cabeça podada M=1).
 */
inline void head_faixa_w8a16(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N);
    const bool podada=podada_partes(n)!=0;
    uint32_t partes=0;
    if(!podada && m==4u && (t.acessos_quantidade==30u || t.acessos_quantidade==45u || t.acessos_quantidade==60u))
        partes=t.acessos_quantidade/15u;
    else if(podada && m==1u && (t.acessos_quantidade==14u || t.acessos_quantidade==21u || t.acessos_quantidade==28u))
        partes=t.acessos_quantidade/7u;
    if(!partes) {
        head_faixa_w8a16_bloco(g,v,t,a,t.acessos_quantidade);
        return;
    }
    const uint32_t bloco=podada ? 7u : 15u;
    if(podada) {
        uint64_t faixa=0;
        const uint64_t comuns=(podada_partes(n)/40u)*40u;
        exigir(podada_faixa(n,t.inicio,t.quantidade,faixa) && faixa<comuns,
               "cabeça podada por vagas fora da base comum");
    }
    for(uint32_t p=0;p<partes;++p) {
        const AcessoGPU* ap=a+p*bloco;
        head_faixa_w8a16_bloco(g,v,t,ap,bloco);
        if(p>0u) {
            exigir(ap[1].buffer==a[1].buffer && ap[2].buffer==a[2].buffer &&
                   v[ap[3].buffer].dtype==v[a[3].buffer].dtype,
                   "forma por vagas CORPO 61 exige peso, escala e dtype comuns");
            if(podada) exigir(ap[6].buffer==a[6].buffer,"forma por vagas podada exige mapa comum");
            for(uint32_t u=0;u<p;++u) {
                const AcessoGPU* au=a+u*bloco;
                exigir(ap[3].buffer!=au[3].buffer && ap[4].buffer!=au[4].buffer && ap[5].buffer!=au[5].buffer,
                       "forma por vagas CORPO 61 com saídas repetidas entre vagas");
            }
        }
    }
}
// CABECA-PODA (espelho de contrato_poda_*_u6, native/saida_composta.h): níveis da cabeça do draft com a cópia int8.
constexpr uint64_t PODA_TILES=VOCAB/16,PODA_SLOTS=P4_PARTES;
// Espelho de u6_poda_vt (native/saida_composta.h): tile virtual do superior = tile real.
constexpr uint64_t PODA_TSUP=PODA_TILES;
inline uint64_t poda_vt(uint64_t tl){return tl;}
inline void exigir_distintos(const AcessoGPU* a,const uint32_t* idx,uint32_t n,const char* erro) {
    for(uint32_t i=0;i<n;++i)for(uint32_t j=i+1;j<n;++j)exigir(a[idx[i]].buffer!=a[idx[j]].buffer,erro);
}
// Espelho de u6_poda_faixa: faixas da poda = faixas P4.
inline bool poda_faixa_idx(uint64_t inicio,uint64_t quantidade,uint64_t& tile) {
    return p4_faixa(inicio,quantidade,tile);
}
inline void poda_faixa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    uint64_t tile=0;
    exigir(t.opcode==uint32_t(Opcode::GEMM_PARCIAL) && parametro_host(g,t,Parametro::N)==VOCAB &&
        parametro_host(g,t,Parametro::K)==H && ((m>=1 && m<=8) || m==12 || m==16) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && poda_faixa_idx(t.inicio,t.quantidade,tile) &&
        t.acessos_quantidade==4+2*m,"Poda faixa U6 forma divergente");
    const uint64_t L=t.quantidade;
    span(v,a[0],1,2,m*H,"Entrada poda faixa U6 divergente");
    span(v,a[1],1,3,L*H,"q8 poda faixa U6 divergente");readonly(v,a[1],"q8 poda U6 deve ser readonly");
    span(v,a[2],1,1,L,"Escala poda faixa U6 divergente");readonly(v,a[2],"Escala poda U6 deve ser readonly");
    span(v,a[3],1,1,L,"Cota poda faixa U6 divergente");readonly(v,a[3],"Cota poda U6 deve ser readonly");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==m*H && ini(a[1])==uint64_t(t.inicio)*H &&
        v[a[1].buffer].elementos==VOCAB*H && ini(a[2])==t.inicio && v[a[2].buffer].elementos==VOCAB &&
        ini(a[3])==t.inicio && v[a[3].buffer].elementos==VOCAB,"Spans poda faixa U6 divergentes");
    for(uint64_t r=0;r<m;++r) {
        const AcessoGPU* o=a+4+2*r;
        span(v,o[0],2,1,1,"Inferior poda U6 divergente");span(v,o[1],2,1,L/16,"Superior poda U6 divergente");
        exigir(o[0].buffer==a[4].buffer && o[1].buffer==a[5].buffer && ini(o[0])==r*PODA_SLOTS+tile &&
            ini(o[1])==r*PODA_TSUP+poda_vt(t.inicio/16),"Linha poda faixa U6 divergente");
    }
    exigir(v[a[4].buffer].elementos==m*PODA_SLOTS && v[a[5].buffer].elementos==m*PODA_TSUP,
        U6_HOST_ERRO_PODA_FAIXA);
    const uint32_t idx[6]={0,1,2,3,4,5};
    exigir_distintos(a,idx,6,"Poda faixa U6 com buffers repetidos");
}
inline void poda_lista(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS) && t.acessos_quantidade==3 && ((m>=1 && m<=8) || m==12 || m==16) &&
        parametro_host(g,t,Parametro::N)==VOCAB && parametro_host(g,t,Parametro::PARTES)==PODA_SLOTS,
        "Lista poda U6 forma divergente");
    span(v,a[0],1,1,m*PODA_SLOTS,"Inferiores lista poda U6 divergentes");
    span(v,a[1],1,1,m*PODA_TSUP,"Superiores lista poda U6 divergentes");
    span(v,a[2],2,4,1+PODA_TSUP,"Lista poda U6 divergente");
    exigir(!ini(a[0]) && !ini(a[1]) && !ini(a[2]) && v[a[0].buffer].elementos==m*PODA_SLOTS &&
        v[a[1].buffer].elementos==m*PODA_TSUP && v[a[2].buffer].elementos==1+PODA_TSUP,"Spans lista poda U6 divergentes");
    const uint32_t idx[3]={0,1,2};
    exigir_distintos(a,idx,3,"Lista poda U6 com buffers repetidos");
}
inline void poda_refazer(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::ARGMAX_PARCIAL) && parametro_host(g,t,Parametro::N)==VOCAB &&
        parametro_host(g,t,Parametro::K)==H && ((m>=1 && m<=8) || m==12 || m==16) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && parametro_host(g,t,Parametro::PARTES)==PODA_SLOTS &&
        t.inicio<PODA_SLOTS && t.quantidade==1 && t.acessos_quantidade==3+2*m,"Refazer poda U6 forma divergente");
    span(v,a[0],1,2,m*H,"Entrada refazer poda U6 divergente");
    span(v,a[1],1,2,VOCAB*H,"Peso refazer poda U6 divergente");readonly(v,a[1],"Peso refazer poda U6 deve ser readonly");
    span(v,a[2],1,4,1+PODA_TSUP,"Lista refazer poda U6 divergente");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==m*H && !ini(a[1]) && v[a[1].buffer].elementos==VOCAB*H &&
        !ini(a[2]) && v[a[2].buffer].elementos==1+PODA_TSUP,"Spans refazer poda U6 divergentes");
    for(uint64_t r=0;r<m;++r) {
        const AcessoGPU* o=a+3+2*r;
        span(v,o[0],2,1,1,"Valor refazer poda U6 divergente");span(v,o[1],2,5,1,"Indice refazer poda U6 divergente");
        exigir(o[0].buffer==a[3].buffer && o[1].buffer==a[4].buffer && ini(o[0])==r*PODA_SLOTS+t.inicio &&
            ini(o[1])==r*PODA_SLOTS+t.inicio,"Linha refazer poda U6 divergente");
    }
    exigir(v[a[3].buffer].elementos==m*PODA_SLOTS && v[a[4].buffer].elementos==m*PODA_SLOTS,
        U6_HOST_ERRO_PODA_REFAZER);
    const uint32_t idx[5]={0,1,2,3,4};
    exigir_distintos(a,idx,5,"Refazer poda U6 com buffers repetidos");
}
// PODA-2 (espelho de contrato_poda2_*_u6): faixa com o supfaixa [M, PARTES] por linha (stride 3) e lista que o lê.
inline void poda2_faixa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    uint64_t tile=0;
    exigir(t.opcode==uint32_t(Opcode::GEMM_PARCIAL) && parametro_host(g,t,Parametro::N)==VOCAB &&
        parametro_host(g,t,Parametro::K)==H && ((m>=1 && m<=8) || m==12 || m==16) && !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && poda_faixa_idx(t.inicio,t.quantidade,tile) &&
        t.acessos_quantidade==4+3*m,"Poda-2 faixa U6 forma divergente");
    const uint64_t L=t.quantidade;
    span(v,a[0],1,2,m*H,"Entrada poda faixa U6 divergente");
    span(v,a[1],1,3,L*H,"q8 poda faixa U6 divergente");readonly(v,a[1],"q8 poda U6 deve ser readonly");
    span(v,a[2],1,1,L,"Escala poda faixa U6 divergente");readonly(v,a[2],"Escala poda U6 deve ser readonly");
    span(v,a[3],1,1,L,"Cota poda faixa U6 divergente");readonly(v,a[3],"Cota poda U6 deve ser readonly");
    exigir(!ini(a[0]) && v[a[0].buffer].elementos==m*H && ini(a[1])==uint64_t(t.inicio)*H &&
        v[a[1].buffer].elementos==VOCAB*H && ini(a[2])==t.inicio && v[a[2].buffer].elementos==VOCAB &&
        ini(a[3])==t.inicio && v[a[3].buffer].elementos==VOCAB,"Spans poda faixa U6 divergentes");
    for(uint64_t r=0;r<m;++r) {
        const AcessoGPU* o=a+4+3*r;
        span(v,o[0],2,1,1,"Inferior poda U6 divergente");span(v,o[1],2,1,L/16,"Superior poda U6 divergente");
        span(v,o[2],2,1,1,"Supfaixa poda-2 U6 divergente");
        exigir(o[0].buffer==a[4].buffer && o[1].buffer==a[5].buffer && o[2].buffer==a[6].buffer &&
            ini(o[0])==r*PODA_SLOTS+tile && ini(o[1])==r*PODA_TSUP+poda_vt(t.inicio/16) && ini(o[2])==r*PODA_SLOTS+tile,
            "Linha poda-2 faixa U6 divergente");
    }
    exigir(v[a[4].buffer].elementos==m*PODA_SLOTS && v[a[5].buffer].elementos==m*PODA_TSUP &&
        v[a[6].buffer].elementos==m*PODA_SLOTS,U6_HOST_ERRO_PODA2_FAIXA);
    const uint32_t idx[7]={0,1,2,3,4,5,6};
    exigir_distintos(a,idx,7,"Poda-2 faixa U6 com buffers repetidos");
}
inline void poda2_lista(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS) && t.acessos_quantidade==4 && m>=1 && m<=8 &&
        parametro_host(g,t,Parametro::N)==VOCAB && parametro_host(g,t,Parametro::PARTES)==PODA_SLOTS,
        "Lista poda-2 U6 forma divergente (M 1..8)");
    span(v,a[0],1,1,m*PODA_SLOTS,"Inferiores lista poda U6 divergentes");
    span(v,a[1],1,1,m*PODA_SLOTS,"Supfaixa lista poda-2 U6 divergente");
    span(v,a[2],1,1,m*PODA_TSUP,"Superiores lista poda U6 divergentes");
    span(v,a[3],2,4,1+PODA_TSUP,"Lista poda U6 divergente");
    exigir(!ini(a[0]) && !ini(a[1]) && !ini(a[2]) && !ini(a[3]) && v[a[0].buffer].elementos==m*PODA_SLOTS &&
        v[a[1].buffer].elementos==m*PODA_SLOTS && v[a[2].buffer].elementos==m*PODA_TSUP &&
        v[a[3].buffer].elementos==1+PODA_TSUP,"Spans lista poda-2 U6 divergentes");
    const uint32_t idx[4]={0,1,2,3};
    exigir_distintos(a,idx,4,"Lista poda-2 U6 com buffers repetidos");
}
inline void argmax_parcial(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(t.opcode==uint32_t(Opcode::ARGMAX_PARCIAL) && m_admitido(m) && parametro_host(g,t,Parametro::N)==VOCAB &&
        t.inicio%TILE==0 && t.inicio<VOCAB && t.quantidade==std::min<uint64_t>(TILE,VOCAB-t.inicio) &&
        t.acessos_quantidade==3*m,"Argmax parcial U6 forma divergente");
    const uint64_t tile=t.inicio/TILE;
    for(uint64_t r=0;r<m;++r) {
        span(v,a[3*r],1,2,t.quantidade,"Logits argmax U6 divergentes");
        span(v,a[3*r+1],2,1,1,"Maximo parcial U6 divergente");
        span(v,a[3*r+2],2,5,1,"Indice parcial U6 divergente");
        exigir(a[3*r].buffer==a[0].buffer && a[3*r+1].buffer==a[1].buffer && a[3*r+2].buffer==a[2].buffer &&
            ini(a[3*r])==r*VOCAB+t.inicio && ini(a[3*r+1])==r*PARTES+tile && ini(a[3*r+2])==r*PARTES+tile,
            "Linha argmax parcial U6 divergente");
    }
}
inline void argmax(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M);
    const uint64_t n=parametro_host(g,t,Parametro::N),p=parametro_host(g,t,Parametro::PARTES);
    exigir(t.opcode==uint32_t(Opcode::ARGMAX) && t.acessos_quantidade==4 && m_admitido(m) &&
        ((n==VOCAB && (p==PARTES || p==P4_PARTES)) || (podada_partes(n) && p==podada_partes(n) && m==1)),
        "Argmax final U6 forma divergente");
    const uint64_t partes=parametro_host(g,t,Parametro::PARTES);
    span(v,a[0],1,1,m*partes,"Maximos argmax U6 divergentes");span(v,a[1],1,5,m*partes,"Indices argmax U6 divergentes");
    inteiro(v,a[2],2,m,"Greedy U6 divergente");
    exigir(!ini(a[0]) && !ini(a[1]) && ini(a[2])%m==0 && v[a[2].buffer].elementos%m==0,"Spans argmax U6 divergentes");
    span(v,a[3],2,4,m,"Diagnostico argmax U6 divergente");
    exigir(!ini(a[3]) && v[a[3].buffer].elementos==m && a[3].buffer!=a[2].buffer,"Diagnostico argmax U6 exige I32 M proprio");
}
/**
 * Espelho HOST de contrato_selecionar_u6 / contrato_selecionar_draft_a16_descritor (saida_composta.h): CORPO 65.
 *
 * @param v bindings da sessão
 * @param t tarefa (COPIAR, 3 acessos; requisicao = b)
 * @param a acessos da tarefa
 * @param T tokens por requisição (TAMANHO, já conferido de 2 a 4)
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc PORTE-395 DRAFT-M4. O dtype da origem a0 decide a forma, como selecionar_draft_a16_forma no device: F32 =
 *   resíduo HC do alvo no a16 (origem e destino F32, alinhados a 16 B, binding de destino próprio); BF16 = a forma
 *   do MI300 (origem e destino BF16). a1 num_bonus I32 (b) nas duas; o valor fica no device (parte viva).
 */
inline void selecao_hidden(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t T) {
    const uint64_t w=dimensoes_modelo::HC_RAMOS*H,b=uint64_t(t.requisicao);
    exigir(a[0].buffer<v.size(),"Origem selecao hidden U6 divergente");
    const bool f32=v[a[0].buffer].dtype==1;
    const uint32_t dt=f32 ? 1 : 2;
    span(v,a[0],1,dt,T*w,"Origem selecao hidden U6 divergente");span(v,a[1],1,4,1,"num_bonus selecao U6 divergente");
    span(v,a[2],2,dt,w,"Destino selecao hidden U6 divergente");
    exigir(ini(a[0])==b*T*w && ini(a[1])==b && ini(a[2])==b*w,"Spans selecao hidden U6 divergentes");
    if(f32)
        exigir(a[0].buffer!=a[2].buffer && !(v[a[0].buffer].endereco&15u) && !(v[a[2].buffer].endereco&15u),
            "Selecao hidden a16 U6 exige origem e destino F32 em buffers distintos alinhados a 16 B");
}
/**
 * Espelho HOST dos controles MTP U6 (CORPOS 64, 65 e 67 de saida_composta.h).
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (COPIAR)
 * @param a acessos da tarefa
 * @param corpo 64 (verificação), 65 (seleção do hidden) ou 67 (ids do draft)
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc Os valores (num_bonus, ids) ficam no device; aqui só forma, dtypes e spans.
 */
inline void controle_mtp(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo) {
    const uint64_t T=parametro_host(g,t,Parametro::TAMANHO);
    exigir(t.opcode==uint32_t(Opcode::COPIAR) && T>=2 && T<=4 && t.requisicao>=0 && t.requisicao<8,
        "Controle MTP U6 forma divergente");
    const uint64_t b=uint64_t(t.requisicao);
    if(corpo==65) {
        exigir(t.acessos_quantidade==3 && parametro_host(g,t,Parametro::DIM)==dimensoes_modelo::HC_RAMOS*H,"Selecao hidden U6 forma divergente");
        selecao_hidden(v,t,a,T);
        return;
    }
    const uint64_t m=parametro_host(g,t,Parametro::M);
    exigir(m>=T && m<=32 && m%T==0 && b<m/T,"Controle MTP U6 M divergente");
    if(corpo==64) {
        exigir(t.acessos_quantidade==5,"Verificacao MTP U6 acessos divergentes");
        inteiro(v,a[0],1,T,"Ids verificacao U6 divergentes");inteiro(v,a[1],1,T,"Greedy verificacao U6 divergente");
        span(v,a[2],2,4,T,"Tokens verificacao U6 divergentes");span(v,a[3],2,4,1,"num_bonus U6 divergente");
        span(v,a[4],2,4,1,"Proximo token U6 divergente");
        exigir(ini(a[0])==b*T && ini(a[1])==b*T && ini(a[2])==b*T && ini(a[3])==b && ini(a[4])==b &&
            v[a[2].buffer].elementos==m && v[a[3].buffer].elementos==m/T && v[a[4].buffer].elementos==m/T,
            "Spans verificacao MTP U6 divergentes");
    } else {
        exigir(t.acessos_quantidade==4,"Ids draft U6 acessos divergentes");
        inteiro(v,a[0],1,T,"Ids origem draft U6 divergentes");
        span(v,a[1],1,4,1,"num_bonus ids draft U6 divergente");span(v,a[2],1,4,1,"Proximo token ids draft U6 divergente");
        span(v,a[3],2,4,T,"Ids draft U6 divergentes");
        exigir(ini(a[0])==b*T+1 && v[a[0].buffer].elementos>=m+1 && ini(a[1])==b && ini(a[2])==b &&
            ini(a[3])==b*T && v[a[3].buffer].elementos==m,"Spans ids draft U6 divergentes");
    }
}
inline void fundir(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(t.opcode==uint32_t(Opcode::SOMAR) && t.acessos_quantidade==3 && t.requisicao>=0 &&
        parametro_host(g,t,Parametro::HC)==dimensoes_modelo::HC_RAMOS && parametro_host(g,t,Parametro::HIDDEN)==H,
        "Fusao draft U6 forma divergente");
    const uint64_t r=uint64_t(t.requisicao);
    span(v,a[0],1,2,dimensoes_modelo::HC_RAMOS*H,"fc_hidden fusao U6 divergente");
    span(v,a[1],1,2,H,"fc_embedding fusao U6 divergente");
    span(v,a[2],2,2,dimensoes_modelo::HC_RAMOS*H,"Saida fusao U6 divergente");
    exigir(ini(a[0])==r*dimensoes_modelo::HC_RAMOS*H && ini(a[1])==r*H && ini(a[2])==r*dimensoes_modelo::HC_RAMOS*H,
        "Spans fusao U6 divergentes");
}
/**
 * Espelho HOST de contrato_fc_draft_w8a16 (saida_w8a16.h): CORPO 68, FC do MTP (2560 x 2560) com peso INT8 por canal
 * (forma B1 com 3 + M acessos ou forma por vagas B7.4b com V = 2..4 blocos de 4 acessos em M = 1 ou 7 em M = 4).
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (inicio = primeira coluna, múltiplo de 16; quantidade múltiplo de 16 até 256)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc PORTE-395 DRAFT-HOST + B7.4b. Cada bloco de 3 + M acessos segue o contrato B1; na forma por vagas todos os
 *   blocos compartilham peso (a1), escala (a2) e dtype de saída, com bindings de saída (a3) disjuntos entre vagas.
 */
inline void fc_draft_w8a16(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),q=t.quantidade;
    const uint32_t bloco=uint32_t(3u+m);
    uint32_t partes=1u;
    if((m==1 || m==4) && (t.acessos_quantidade==2u*bloco || t.acessos_quantidade==3u*bloco ||
                          t.acessos_quantidade==4u*bloco))
        partes=t.acessos_quantidade/bloco;
    exigir(t.opcode==uint32_t(Opcode::GEMM) && parametro_host(g,t,Parametro::N)==H && parametro_host(g,t,Parametro::K)==H &&
        m>=1 && m<=32 && !parametro_host(g,t,Parametro::FP8) && q && q%16==0 && q<=256 && t.inicio%16==0 &&
        uint64_t(t.inicio)+q<=H && t.acessos_quantidade==partes*bloco,"FC draft W8A16 U6 forma/tile divergente");
    for(uint32_t p=0;p<partes;++p) {
        const AcessoGPU* ab=a+p*bloco;
        span(v,ab[0],1,2,m*H,"Entrada FC draft W8A16 U6 divergente");
        const uint64_t ex=v[ab[0].buffer].elementos;
        exigir(ini(ab[0])%H==0 && ex%H==0,"Entrada FC draft W8A16 U6 fora da linha");
        span(v,ab[1],1,3,q*H,"Peso INT8 FC draft W8A16 U6 divergente");
        readonly(v,ab[1],"Peso INT8 FC draft W8A16 U6 deve ser readonly");
        exigir(ini(ab[1])==uint64_t(t.inicio)*H && v[ab[1].buffer].elementos==H*H && !(v[ab[1].buffer].endereco&15u),
            "Span do peso INT8 FC draft W8A16 U6 divergente");
        span(v,ab[2],1,1,q,"Escala FC draft W8A16 U6 divergente");
        readonly(v,ab[2],"Escala FC draft W8A16 U6 deve ser readonly");
        exigir(ini(ab[2])==uint64_t(t.inicio) && v[ab[2].buffer].elementos==H,"Span da escala FC draft W8A16 U6 divergente");
        exigir(ab[3].buffer<v.size() && (v[ab[3].buffer].dtype==2 || v[ab[3].buffer].dtype==1),
            "Saida FC draft W8A16 U6 exige BF16 ou F32");
        const uint32_t dty=v[ab[3].buffer].dtype;
        const uint64_t row0=ini(ab[0])/H;
        for(uint64_t r=0;r<m;++r) {
            exigir(ab[3+r].buffer==ab[3].buffer,"Linha FC draft W8A16 U6 fora do buffer da linha 0");
            span(v,ab[3+r],2,dty,q,"Saida FC draft W8A16 U6 divergente");
            exigir(ini(ab[3+r])==(row0+r)*H+uint64_t(t.inicio),"Linha FC draft W8A16 U6 divergente");
        }
        exigir(v[ab[3].buffer].elementos==ex/H*H && ab[3].buffer!=ab[0].buffer && ab[3].buffer!=ab[1].buffer &&
            ab[3].buffer!=ab[2].buffer,"Saida FC draft W8A16 U6 exige (linhas de x) x 2560 em binding proprio");
        if(p>0) {
            exigir(ab[1].buffer==a[1].buffer && ab[2].buffer==a[2].buffer && dty==v[a[3].buffer].dtype,
                "FC draft W8A16 por vagas exige mesmo peso, escala e dtype de saida");
            for(uint32_t j=0;j<p;++j) {
                const AcessoGPU* aj=a+j*bloco;
                exigir(ab[3].buffer!=aj[3].buffer && ab[3].buffer!=aj[0].buffer && aj[3].buffer!=ab[0].buffer,
                    "FC draft W8A16 por vagas exige saidas disjuntas entre vagas");
            }
        }
    }
}
/**
 * Espelho HOST de ple_a16_faixa (operacoes_ple.h): span do acesso com o primeiro elemento alinhado.
 *
 * @param v bindings da sessão
 * @param a acesso
 * @param modo 1 ler, 2 gravar
 * @param dtype código do tipo do binding (1 F32, 2 BF16)
 * @param n elementos exigidos
 * @param alinhamento bytes do alinhamento do primeiro elemento
 * @param erro mensagem da recusa
 * @return void
 * @throws std::runtime_error span fora do binding ou início desalinhado
 * @llmdoc Largura do elemento como ple_a16_largura (BF16 2 B, F32 4 B); os endereços dos bindings são conferidos pela
 *   admissão com o mesmo alinhamento que o device exige.
 */
inline void faixa_a16(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,uint64_t n,
                      uint32_t alinhamento,const char* erro) {
    span(v,a,modo,dtype,n,erro);
    exigir((v[a.buffer].endereco+ini(a)*(dtype==2 ? 2 : 4))%alinhamento==0,erro);
}
/**
 * Espelho HOST de norma_draft_a16_forma / soma_draft_a16_forma: 3 acessos com a0 num binding F32.
 *
 * @param v bindings da sessão
 * @param t tarefa
 * @param a acessos da tarefa
 * @return bool forma a16 pedida
 * @llmdoc O opcode fica com o contrato de cada forma; aqui só o seletor pelo dtype, como ple_a16_tipo no device.
 */
inline bool forma_a16(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    return t.acessos_quantidade==3 && a[0].buffer<v.size() && v[a[0].buffer].dtype==1;
}
/**
 * Espelho HOST de contrato_soma_draft_a16 (saida_composta.h): SOMAR CORPO 66 do prólogo a16 (X0 = fc_hidden +
 * fc_embedding por ramo, F32).
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (requisicao = linha r)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc PORTE-395 DRAFT-HOST. a0 fc_hidden F32 (r·4H, 4H), a1 fc_embedding F32 (r·H, H), a2 X0 F32 (r·4H, 4H)
 *   num binding próprio; os três alinhados a 16 B. HC 4, HIDDEN 2560.
 */
inline void soma_draft_a16(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(t.opcode==uint32_t(Opcode::SOMAR) && t.acessos_quantidade==3 && t.requisicao>=0 &&
        parametro_host(g,t,Parametro::HC)==dimensoes_modelo::HC_RAMOS && parametro_host(g,t,Parametro::HIDDEN)==H,
        "Soma draft a16 U6 forma divergente");
    const uint64_t r=uint64_t(t.requisicao);
    faixa_a16(v,a[0],1,1,dimensoes_modelo::HC_RAMOS*H,16,"fc_hidden soma draft a16 U6 divergente");
    faixa_a16(v,a[1],1,1,H,16,"fc_embedding soma draft a16 U6 divergente");
    faixa_a16(v,a[2],2,1,dimensoes_modelo::HC_RAMOS*H,16,"X0 soma draft a16 U6 divergente");
    exigir(ini(a[0])==r*dimensoes_modelo::HC_RAMOS*H && ini(a[1])==r*H && ini(a[2])==r*dimensoes_modelo::HC_RAMOS*H,
        "Spans soma draft a16 U6 divergentes");
    exigir(a[2].buffer!=a[0].buffer && a[2].buffer!=a[1].buffer,"X0 soma draft a16 U6 exige binding proprio");
}
/**
 * Espelho HOST de contrato_norma_draft_a16 (saida_composta.h): NORMA CORPO 69 do draft a16 (pre_fc_norm_embedding
 * 2560 / pre_fc_norm_hidden 10240) com entrada F32 e saída BF16 RNE.
 *
 * @param g grafo (parâmetros)
 * @param v bindings da sessão
 * @param t tarefa (quantidade = largura da linha)
 * @param a acessos da tarefa
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato de device
 * @llmdoc PORTE-395 DRAFT-HOST. a0 entrada F32 (r·q, q) alinhada a 16 B; a1 peso Gemma BF16 (8 B) ou F32 (16 B)
 *   readonly [q] inteiro; a2 saída BF16 (mesmo início de a0, 8 B) num binding próprio. Gemma, eps 1e-6, GRUPOS 1,
 *   sem flags; blockDim fica no device.
 */
inline void norma_draft_a16(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t q=t.quantidade;
    exigir(t.opcode==uint32_t(Opcode::NORMA) && t.acessos_quantidade==3 && (q==H || q==dimensoes_modelo::HC_RAMOS*H) && !t.flags &&
        parametro_host(g,t,Parametro::GEMMA)==1 && parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu &&
        parametro_host(g,t,Parametro::GRUPOS,1)==1,"Norma draft a16 U6 forma divergente");
    exigir(a[1].buffer<v.size() && (v[a[1].buffer].dtype==1 || v[a[1].buffer].dtype==2),"Peso norma draft a16 U6 divergente");
    const uint32_t wd=v[a[1].buffer].dtype;
    faixa_a16(v,a[0],1,1,q,16,"Entrada norma draft a16 U6 divergente");
    faixa_a16(v,a[1],1,wd,q,wd==1 ? 16 : 8,"Peso norma draft a16 U6 divergente");
    readonly(v,a[1],"Peso norma draft a16 U6 deve ser readonly");
    faixa_a16(v,a[2],2,2,q,8,"Saida norma draft a16 U6 divergente");
    exigir(ini(a[0])%q==0 && !ini(a[1]) && v[a[1].buffer].elementos==q && ini(a[2])==ini(a[0]),
        "Spans norma draft a16 U6 divergentes");
    exigir(a[2].buffer!=a[0].buffer && a[2].buffer!=a[1].buffer,"Saida norma draft a16 U6 exige binding proprio");
}
inline void norma_draft(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t q=t.quantidade;
    exigir(t.opcode==uint32_t(Opcode::NORMA) && t.acessos_quantidade==3 && (q==H || q==4*H) && !t.flags &&
        parametro_host(g,t,Parametro::GEMMA)==1 && parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu &&
        parametro_host(g,t,Parametro::GRUPOS,1)==1,"Norma draft U6 forma divergente");
    span(v,a[0],1,2,q,"Entrada norma draft U6 divergente");
    exigir(a[1].buffer<v.size() && (v[a[1].buffer].dtype==1 || v[a[1].buffer].dtype==2),"Peso norma draft U6 divergente");
    span(v,a[1],1,v[a[1].buffer].dtype,q,"Peso norma draft U6 divergente");readonly(v,a[1],"Peso norma draft U6 deve ser readonly");
    span(v,a[2],2,2,q,"Saida norma draft U6 divergente");
    exigir(ini(a[0])%q==0 && !ini(a[1]) && v[a[1].buffer].elementos==q && ini(a[2])==ini(a[0]),"Spans norma draft U6 divergentes");
}
// Ponto de merge com U3b/U4/U5: admitir_u3_composto chama esta funcao para a
// faixa 60..69 e nenhuma outra.
inline void tarefa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo) {
    switch(corpo) {
    case 60: embedding(g,v,t,a);break;
    case 61:
             if(t.opcode==uint32_t(Opcode::GEMM_PARCIAL)){poda2_faixa(g,v,t,a);break;}
             if(t.opcode==uint32_t(Opcode::ARGMAX_PARCIAL)){poda_refazer(g,v,t,a);break;}
             if(t.quantidade==P4_LARGA || t.quantidade==P4_ESTREITA ||
                t.quantidade==PODADA_LARGA || t.quantidade==PODADA_ESTREITA){head_faixa_w8a16(g,v,t,a);break;}  // como o device
             if(t.quantidade==TILE || VR_FORMA(t.quantidade))
                 head_faixa(g,v,t,a);
             else head(g,v,t,a);
             break;  // P4-CABECA-DRAFT
    case 62: argmax_parcial(g,v,t,a);break;
    case 63: if(t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS))poda2_lista(g,v,t,a); else argmax(g,v,t,a);break;
    case 64: case 65: case 67: controle_mtp(g,v,t,a,corpo);break;
    case 66: if(forma_a16(v,t,a))soma_draft_a16(g,v,t,a); else fundir(g,v,t,a);break;  // DRAFT-MTP a16, como o device
    case 68: fc_draft_w8a16(g,v,t,a);break;  // só W8A16 (saída BF16 ou F32), como o device
    case 69: if(forma_a16(v,t,a))norma_draft_a16(g,v,t,a); else norma_draft(g,v,t,a);break;  // DRAFT-MTP a16
    default: exigir(false,"Tarefa U6 sem contrato explicito (opcode/CORPO)");
    }
}
}  // namespace saida_composta
#undef U6_HOST_ERRO_PODA_FAIXA
#undef U6_HOST_ERRO_PODA_REFAZER
#undef U6_HOST_ERRO_PODA2_FAIXA
