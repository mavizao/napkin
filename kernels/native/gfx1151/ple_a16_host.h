// PORTE-395 ESPELHOS2 (gfx1151): espelho HOST das formas da PLE no regime a16 (§9.serve, "A4.2 e A4.3") e do gather
// sobre o nível quente do Engram (§9.serve, "Engram síncrono"), os contratos de device do bloco "PLE no regime a16" e
// do gather Engram de operacoes_ple.h.
//
// Responsabilidades:
// - reconhecer cada forma pela mesma regra do seletor de device: ple_gate_a16_forma, ple_residual_a16_forma,
//   norma_ple_a16_forma, conv_ple_a16_forma e ple_gather_engram_forma;
// - conferir no host, com exigir (exceção com mensagem), cada campo que o contrato de device confere:
//   contrato_ple_gate_a16, contrato_ple_residual_a16, contrato_norma_ple_a16, contrato_conv_ple_a16 e a parte de
//   descritor de contrato_ple_gather_engram. As faixas seguem a regra de ple_a16_faixa: modo, tipo, quantidade exata,
//   faixa dentro do vínculo, gravação só em vínculo mutável e o endereço do primeiro elemento alinhado;
// - devolver à admissão os buffers de estado: o histórico BF16 da conv e da publicação do prefixo MTP.
//   A conv M pode ler o histórico sem publicar (modo 1); PUBLICAR_ESTADO a16 publica 1+num_bonus tokens.
//
// O que fica no device: blockDim (múltiplo de 32 no gate; 128 na norma) e, no gather Engram, os valores lidos na
// admissão (ids do hash iguais aos do host, id < 320.001.446, slot < S, escala BF16 finita e positiva). Nenhuma das
// formas tem grupo cooperativo: cada tarefa grava a sua faixa (uma linha, uma requisição ou uma faixa de canais).
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por admissao_composta.h, que despacha estas formas antes dos contratos antigos da PLE (ple_composto
//   de gdn_composto.h) nos CORPOS 15, 16 e 18 e, na faixa HC, nas tarefas sem CORPO (sem_corpo). Só HOST e só C++
//   padrão: usa exigir, parametro_host, inicio_acesso_hc e
//   quantidade_acesso_hc do contexto que o inclui, e o teste tests/test_espelho_ple_moe_w8_395.cpp o compila sobre um
//   calço mínimo. As constantes repetem as de operacoes_ple.h (PLE_A16_*, PLE_ENGRAM_*), que é de device.
#pragma once
#include "dimensoes_modelo.h"
namespace ple_a16 {

/** Códigos de TipoDado do vínculo (grafo_abi.h). */
constexpr uint32_t F32=1,BF16=2,FP8=3,I32=4,I64=5;
/** Constantes de operacoes_ple.h (PLE_A16_* e PLE_ENGRAM_*). */
constexpr uint64_t H=dimensoes_modelo::OCULTO,HC=dimensoes_modelo::HC_RAMOS,B_MAX=64,KERNEL=4,DILATACAO=3,JANELA=9;
constexpr uint64_t EPS_BITS=0x358637bdu;  // 1e-6f
constexpr uint64_t ENGRAM_LARGURA=dimensoes_modelo::ENGRAM_LARGURA,ENGRAM_CABECAS=dimensoes_modelo::ENGRAM_CABECAS,ENGRAM_M_MAX=64,ENGRAM_S_MAX=0x7fffffffull;

/**
 * Bytes por elemento de um tipo de vínculo.
 *
 * @param dt TipoDado
 * @return uint64_t 8 (I64), 2 (BF16), 1 (FP8) ou 4 (F32, I32)
 * @llmdoc Espelho de ple_a16_largura.
 */
inline uint64_t largura(uint32_t dt) { return dt==I64 ? 8 : dt==BF16 ? 2 : dt==FP8 ? 1 : 4; }

/**
 * Espelho HOST de ple_a16_faixa: acesso no modo e no tipo pedidos, com n elementos dentro do vínculo, gravação só em
 * vínculo mutável e o endereço do primeiro elemento alinhado.
 *
 * @param v vínculos da sessão
 * @param a acesso
 * @param modo 1 ler, 2 gravar, 3 atualizar
 * @param dt tipo exigido
 * @param n elementos exigidos (> 0)
 * @param alinhamento bytes do alinhamento do primeiro elemento
 * @param erro mensagem da recusa
 * @return void
 * @throws std::runtime_error faixa divergente
 * @llmdoc O início é livre (o device só confere que ele cabe no vínculo); o alinhamento é o de endereco + início·largura.
 */
inline void faixa(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dt,uint64_t n,
    uint64_t alinhamento,const char* erro) {
    exigir(a.buffer<v.size() && a.modo==modo && n,erro);
    const auto& b=v[a.buffer];
    const uint64_t i=inicio_acesso_hc(a);
    exigir(b.endereco && b.dtype==dt && i<=b.elementos && quantidade_acesso_hc(a)==n && n<=b.elementos-i &&
        (!(modo&2) || !b.imutavel) && (b.endereco+i*largura(dt))%alinhamento==0,erro);
}

/**
 * Vínculo readonly.
 *
 * @param v vínculos @param a acesso @param erro mensagem
 * @return void
 * @throws std::runtime_error vínculo mutável
 */
inline void readonly(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* erro) {
    exigir(v[a.buffer].imutavel!=0,erro);
}

/**
 * Tipo do vínculo do acesso k (0 se o acesso ou o buffer não existe).
 *
 * @param v vínculos @param t tarefa @param a acessos @param k índice do acesso
 * @return uint32_t TipoDado
 * @llmdoc Espelho de ple_a16_tipo, usado só pelos seletores.
 */
inline uint32_t tipo(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint32_t k) {
    return k<t.acessos_quantidade && a[k].buffer<v.size() ? v[a[k].buffer].dtype : 0u;
}

/**
 * Seletor do PLE_GATE a16.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return bool forma a16 pedida
 * @llmdoc Espelho de ple_gate_a16_forma: PLE_GATE, 4 acessos, ENTRADA_ISOLADA 0, HIDDEN 2560, HC 4 e key, query e
 *   value em F32.
 */
inline bool gate_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    if(t.opcode!=uint32_t(Opcode::PLE_GATE) || t.acessos_quantidade!=4 || parametro_host(g,t,Parametro::ENTRADA_ISOLADA) ||
       parametro_host(g,t,Parametro::HIDDEN)!=H || parametro_host(g,t,Parametro::HC)!=HC)return false;
    for(uint32_t i=0;i<3;++i)if(tipo(v,t,a,i)!=F32)return false;
    return true;
}

/**
 * Contrato do PLE_GATE a16.
 *
 * @param v vínculos @param a acessos (gate_forma verdadeira)
 * @return void
 * @throws std::runtime_error qualquer campo fora de contrato_ple_gate_a16
 * @llmdoc a0 key normada F32 [B][4][2560], a1 query normada F32 [B][4][2560], a2 value F32 [B][2560], a3 gated F32
 *   [B][4][2560] (gravar); 1 ≤ B ≤ 64 pela quantidade de a0; as quatro faixas alinhadas a 16 B.
 */
inline void gate(const std::vector<VinculoGPU>& v,const AcessoGPU* a) {
    const uint64_t linha=HC*H,n=quantidade_acesso_hc(a[0]),b=n/linha;
    exigir(b && b<=B_MAX && n==b*linha,"PLE_GATE a16 exige key com B*4*2560 elementos, 1 <= B <= 64");
    faixa(v,a[0],1,F32,b*linha,16,"PLE_GATE a16: key F32 [B][4][2560] alinhada a 16 B");
    faixa(v,a[1],1,F32,b*linha,16,"PLE_GATE a16: query F32 [B][4][2560] alinhada a 16 B");
    faixa(v,a[2],1,F32,b*H,16,"PLE_GATE a16: value F32 [B][2560] alinhado a 16 B");
    faixa(v,a[3],2,F32,b*linha,16,"PLE_GATE a16: gated F32 [B][4][2560] (gravar) alinhado a 16 B");
}

/**
 * Seletor do PLE_RESIDUAL a16: PLE_RESIDUAL com CORPO 16.
 *
 * @param g grafo @param t tarefa
 * @return bool forma a16 pedida
 * @llmdoc Espelho de ple_residual_a16_forma: o tipo não distingue a forma (a saída é F32 nas duas), o sinal é o CORPO.
 */
inline bool residual_forma(const GrafoHost& g,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::PLE_RESIDUAL) && parametro_host(g,t,Parametro::CORPO)==16;
}

/**
 * Contrato do PLE_RESIDUAL a16 (CORPO 16).
 *
 * @param v vínculos @param t tarefa @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora de contrato_ple_residual_a16
 * @llmdoc a0 x F32, a1 gated F32, a2 conv F32 e a3 saída F32 (gravar), todos de n elementos; n múltiplo de 4, até
 *   64·4·2560; faixas alinhadas a 16 B.
 */
inline void residual(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(t.acessos_quantidade==4,"PLE_RESIDUAL a16 (CORPO 16) exige 4 acessos");
    const uint64_t n=quantidade_acesso_hc(a[0]);
    exigir(n && n%4==0 && n<=B_MAX*HC*H,"PLE_RESIDUAL a16 exige n multiplo de 4 ate 64*4*2560");
    faixa(v,a[0],1,F32,n,16,"PLE_RESIDUAL a16: x F32 alinhado a 16 B");
    faixa(v,a[1],1,F32,n,16,"PLE_RESIDUAL a16: gated F32 alinhado a 16 B");
    faixa(v,a[2],1,F32,n,16,"PLE_RESIDUAL a16: conv F32 alinhada a 16 B");
    faixa(v,a[3],2,F32,n,16,"PLE_RESIDUAL a16: saida F32 (gravar) alinhada a 16 B");
}

/**
 * Seletor da norma PLE a16: NORMA CORPO 18 com entrada e saída F32.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return bool forma a16 pedida
 * @llmdoc Espelho de norma_ple_a16_forma; testado antes da norma CORPO 18 BF16 (árvore HC).
 */
inline bool norma_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    return t.opcode==uint32_t(Opcode::NORMA) && t.acessos_quantidade==3 && parametro_host(g,t,Parametro::CORPO)==18 &&
        tipo(v,t,a,0)==F32 && tipo(v,t,a,2)==F32;
}

/**
 * Contrato da norma PLE a16 (norm_key, norm_query, norm_conv).
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora de contrato_norma_ple_a16
 * @llmdoc Uma linha de 2560 por tarefa: a0 entrada F32 alinhada a 16 B, a1 peso BF16 readonly alinhado a 8 B (a
 *   linha do ramo no peso [4][2560]), a2 saída F32 (gravar) alinhada a 16 B; quantidade 2560, GEMMA 1, EPS_BITS de
 *   1e-6 e sem flags.
 */
inline void norma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    exigir(!t.flags && t.quantidade==H && parametro_host(g,t,Parametro::GEMMA)==1 &&
        parametro_host(g,t,Parametro::EPS_BITS)==EPS_BITS,
        "Norma PLE a16 (CORPO 18 F32) exige quantidade 2560, GEMMA 1, EPS_BITS de 1e-6 e sem flags");
    faixa(v,a[0],1,F32,H,16,"Norma PLE a16: entrada F32 [2560] alinhada a 16 B");
    faixa(v,a[1],1,BF16,H,8,"Norma PLE a16: peso BF16 [2560] alinhado a 8 B");
    readonly(v,a[1],"Norma PLE a16: peso readonly");
    faixa(v,a[2],2,F32,H,16,"Norma PLE a16: saida F32 [2560] (gravar) alinhada a 16 B");
}

/**
 * Seletor da conv PLE a16: CONVOLUCAO sem CORPO e sem ENTRADA_ISOLADA, entrada F32 e histórico BF16.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return bool forma a16 pedida
 * @llmdoc Espelho de conv_ple_a16_forma.
 */
inline bool conv_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    return t.opcode==uint32_t(Opcode::CONVOLUCAO) && t.acessos_quantidade==4 && !parametro_host(g,t,Parametro::CORPO) &&
        !parametro_host(g,t,Parametro::ENTRADA_ISOLADA) && tipo(v,t,a,0)==F32 && tipo(v,t,a,2)==BF16;
}

/**
 * Contrato da conv PLE a16 (kernel 4, dilatação 3, histórico de 9).
 *
 * @param g grafo @param v vínculos @param t tarefa (quantidade = n canais) @param a acessos
 * @param estados buffers de estado (o histórico é acrescentado)
 * @return void
 * @throws std::runtime_error qualquer campo fora de contrato_conv_ple_a16
 * @llmdoc a0 x F32 [n] alinhado a 4 B, a1 peso BF16 readonly [n][4] alinhado a 8 B, a2 histórico BF16 [n][9]
 *   (atualizar, modo 3, estado entre passos), a3 saída F32 [n] (gravar) alinhada a 4 B.
 */
inline void conv(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    std::vector<uint32_t>& estados) {
    const uint64_t n=t.quantidade;
    exigir(n && parametro_host(g,t,Parametro::KERNEL)==KERNEL && parametro_host(g,t,Parametro::DILATACAO)==DILATACAO,
        "Conv PLE a16 exige quantidade > 0, KERNEL 4 e DILATACAO 3");
    faixa(v,a[0],1,F32,n,4,"Conv PLE a16: x F32 [n]");
    faixa(v,a[1],1,BF16,n*KERNEL,8,"Conv PLE a16: peso BF16 [n][4] alinhado a 8 B");
    readonly(v,a[1],"Conv PLE a16: peso readonly");
    faixa(v,a[2],3,BF16,n*JANELA,2,"Conv PLE a16: historico BF16 [n][9] (atualizar)");
    faixa(v,a[3],2,F32,n,4,"Conv PLE a16: saida F32 [n] (gravar)");
    estados.push_back(a[2].buffer);
}

/**
 * Seletor da conv PLE a16 de M tokens consecutivos.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return bool forma pedida
 * @llmdoc Espelho de conv_ple_a16_m_forma: M=TAMANHO em 2..4, 2M+2 acessos, sem CORPO/ENTRADA_ISOLADA.
 */
inline bool conv_m_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::TAMANHO);
    return t.opcode==uint32_t(Opcode::CONVOLUCAO) && m>=2 && m<=4 && t.acessos_quantidade==2*m+2 &&
        !parametro_host(g,t,Parametro::CORPO) && !parametro_host(g,t,Parametro::ENTRADA_ISOLADA) &&
        tipo(v,t,a,0)==F32 && tipo(v,t,a,m+1)==BF16;
}

/**
 * Contrato da conv PLE a16 de M tokens, com publicação especulativa ou histórico preservado.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos @param estados buffers de estado
 * @return void
 * @throws std::runtime_error forma, faixas, modo, tipo ou alinhamento divergentes
 * @llmdoc Espelha contrato_conv_ple_a16_m: M entradas/saídas F32 em stride10240, peso BF16 readonly, histórico
 *   BF16 [n][9] modo1 ou3. Modo1 não altera histórico; o publisher posterior aplica num_bonus+1 tokens.
 */
inline void conv_m(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    std::vector<uint32_t>& estados) {
    const uint64_t n=t.quantidade,m=parametro_host(g,t,Parametro::TAMANHO),canais=H*HC;
    exigir(conv_m_forma(g,v,t,a) && n && n<=canais && parametro_host(g,t,Parametro::CANAIS)==canais &&
        parametro_host(g,t,Parametro::KERNEL)==KERNEL && parametro_host(g,t,Parametro::DILATACAO)==DILATACAO,
        "Conv PLE a16 M: parametros divergentes");
    faixa(v,a[m],1,BF16,n*KERNEL,8,"Conv PLE a16 M: peso BF16 [n][4]");
    readonly(v,a[m],"Conv PLE a16 M: peso readonly");
    exigir(a[m+1].modo==1 || a[m+1].modo==3,"Conv PLE a16 M: historico modo 1 ou 3");
    faixa(v,a[m+1],a[m+1].modo,BF16,n*JANELA,2,"Conv PLE a16 M: historico BF16 [n][9]");
    exigir(a[m+2].buffer!=a[0].buffer,"Conv PLE a16 M: entrada e saida em buffers distintos");
    for(uint64_t j=0;j<m;++j) {
        faixa(v,a[j],1,F32,n,4,"Conv PLE a16 M: entrada F32 [n]");
        faixa(v,a[m+2+j],2,F32,n,4,"Conv PLE a16 M: saida F32 [n]");
        exigir(a[j].buffer==a[0].buffer && inicio_acesso_hc(a[j])==inicio_acesso_hc(a[0])+j*canais &&
            a[m+2+j].buffer==a[m+2].buffer && inicio_acesso_hc(a[m+2+j])==inicio_acesso_hc(a[m+2])+j*canais,
            "Conv PLE a16 M: linhas fora do stride CANAIS");
    }
    estados.push_back(a[m+1].buffer);
}

/**
 * Seletor da publicação a16 do prefixo MTP.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return bool forma pedida
 * @llmdoc Espelho de publicar_ple_a16_forma; o contrato inteiro vivo continua no dequeue do device.
 */
inline bool publicar_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::TAMANHO);
    return t.opcode==uint32_t(Opcode::PUBLICAR_ESTADO) && m>=2 && m<=4 && t.acessos_quantidade==m+2 &&
        !parametro_host(g,t,Parametro::CORPO) && !parametro_host(g,t,Parametro::ENTRADA_ISOLADA) &&
        tipo(v,t,a,0)==F32 && tipo(v,t,a,m)==BF16;
}

/**
 * Disjunção física de dois acessos cujas faixas já foram validadas.
 *
 * @param v vínculos @param a primeiro acesso @param b segundo acesso
 * @return bool intervalos de bytes disjuntos
 * @llmdoc Espelha ple_a16_disjuntos: ids distintos não bastam para permitir alias físico de estado e entrada.
 */
inline bool disjuntos(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const AcessoGPU& b) {
    const uint64_t la=largura(v[a.buffer].dtype),lb=largura(v[b.buffer].dtype);
    const uint64_t pa=v[a.buffer].endereco+inicio_acesso_hc(a)*la,pb=v[b.buffer].endereco+inicio_acesso_hc(b)*lb;
    return pa<=pb ? pb-pa>=quantidade_acesso_hc(a)*la : pa-pb>=quantidade_acesso_hc(b)*lb;
}

/**
 * Admissão HOST da publicação a16 do histórico do prefixo aceito.
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos @param estados buffers de estado
 * @return void
 * @throws std::runtime_error descritor divergente, alias ou estado readonly
 * @llmdoc M linhas x F32, histórico BF16 [n][9] modo3 e num_bonus I32 [1]. O valor num_bonus em 0..M-1 é
 *   produzido no programa e conferido pelo device; p=1+num_bonus inclui a âncora. O histórico deve ser o pré-verificação.
 */
inline void publicar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    std::vector<uint32_t>& estados) {
    const uint64_t n=t.quantidade,m=parametro_host(g,t,Parametro::TAMANHO),canais=H*HC;
    exigir(publicar_forma(g,v,t,a) && n && n<=canais && parametro_host(g,t,Parametro::CANAIS)==canais &&
        parametro_host(g,t,Parametro::KERNEL)==KERNEL && parametro_host(g,t,Parametro::DILATACAO)==DILATACAO,
        "Publicar PLE a16: parametros divergentes");
    faixa(v,a[m],3,BF16,n*JANELA,2,"Publicar PLE a16: historico BF16 [n][9] mutavel");
    faixa(v,a[m+1],1,I32,1,4,"Publicar PLE a16: num_bonus I32 [1]");
    exigir(disjuntos(v,a[m],a[m+1]),"Publicar PLE a16: historico sobrepoe num_bonus");
    for(uint64_t j=0;j<m;++j) {
        faixa(v,a[j],1,F32,n,4,"Publicar PLE a16: entrada F32 [n]");
        exigir(a[j].buffer==a[0].buffer && inicio_acesso_hc(a[j])==inicio_acesso_hc(a[0])+j*canais,
            "Publicar PLE a16: linhas fora do stride CANAIS");
        exigir(disjuntos(v,a[j],a[m]),"Publicar PLE a16: historico sobrepoe entrada");
    }
    estados.push_back(a[m].buffer);
}

/**
 * Seletor do gather Engram: PLE_GATHER do caller (ENTRADA_ISOLADA 1) com 6 acessos.
 *
 * @param g grafo @param t tarefa
 * @return bool forma pedida
 * @llmdoc Espelho de ple_gather_engram_forma; o caller de 4 acessos (tabela inteira) segue o contrato antigo.
 */
inline bool gather_engram_forma(const GrafoHost& g,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::PLE_GATHER) && t.acessos_quantidade==6 &&
        parametro_host(g,t,Parametro::ENTRADA_ISOLADA)==1;
}

/**
 * Contrato do gather Engram (parte de descritor).
 *
 * @param g grafo @param v vínculos @param t tarefa @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo de descritor fora de contrato_ple_gather_engram
 * @llmdoc M = m tokens (1..64), n = 16·m. a0 ids do hash I64 [n] alinhados a 8 B; a1 ids do host I64 [n] readonly; a2
 *   slots I32 [n] readonly; a3 nível quente FP8 inteiro (início 0, quantidade = elementos = S·160, 1 ≤ S < 2³¹)
 *   readonly alinhado a 16 B; a4 escala F32 [1] readonly; a5 emb BF16 [m·2560] (gravar) alinhado a 16 B. Os valores
 *   (ids iguais e no intervalo, slot < S, escala BF16 finita e positiva) o device confere na admissão da tarefa.
 */
inline void gather_engram(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=m*ENGRAM_CABECAS;
    exigir(m && m<=ENGRAM_M_MAX && a[3].buffer<v.size(),"Gather Engram exige M 1-64");
    const auto& q=v[a[3].buffer];
    const uint64_t s=q.elementos/ENGRAM_LARGURA;
    faixa(v,a[0],1,I64,n,8,"Gather Engram: ids do hash I64 [16*M]");
    faixa(v,a[1],1,I64,n,8,"Gather Engram: ids do host I64 [16*M]");
    readonly(v,a[1],"Gather Engram: ids do host readonly");
    faixa(v,a[2],1,I32,n,4,"Gather Engram: slots I32 [16*M]");
    readonly(v,a[2],"Gather Engram: slots readonly");
    faixa(v,a[3],1,FP8,q.elementos,16,"Gather Engram: nivel quente FP8 inteiro alinhado a 16 B");
    exigir(!inicio_acesso_hc(a[3]) && s && q.elementos%ENGRAM_LARGURA==0 && s<=ENGRAM_S_MAX,
        "Gather Engram: nivel quente desde o inicio, com S*160 elementos e 1 <= S < 2^31");
    readonly(v,a[3],"Gather Engram: nivel quente readonly");
    faixa(v,a[4],1,F32,1,4,"Gather Engram: escala F32 [1]");
    readonly(v,a[4],"Gather Engram: escala readonly");
    faixa(v,a[5],2,BF16,m*H,16,"Gather Engram: emb BF16 [M*2560] (gravar) alinhado a 16 B");
}

/**
 * Formas a16 da PLE sem CORPO (faixa HC): gate a16, conv a16 e gather Engram; devolve se tratou.
 *
 * @param g grafo @param v vínculos @param t tarefa (CORPO 0) @param a acessos
 * @param estados buffers de estado (o histórico da conv é acrescentado)
 * @return bool true = forma a16 (contrato aplicado); false = outra forma
 * @throws std::runtime_error forma a16 com contrato divergente
 * @llmdoc No device essas tarefas não têm contrato de faixa: caem no validar_tarefa genérico, onde o gather Engram e a
 *   conv a16 e a publicação do prefixo vêm antes do laço que recusa gravação BF16; o gate a16 vem no validar_ple. O PLE_HASH caller sem CORPO
 *   (mesmo contrato do CORPO 15) é despachado por admissao_composta.h.
 */
inline bool sem_corpo(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    std::vector<uint32_t>& estados) {
    if(conv_forma(g,v,t,a)) {conv(g,v,t,a,estados);return true;}
    if(conv_m_forma(g,v,t,a)) {conv_m(g,v,t,a,estados);return true;}
    if(publicar_forma(g,v,t,a)) {publicar(g,v,t,a,estados);return true;}
    if(gather_engram_forma(g,t)) {gather_engram(g,v,t,a);return true;}
    if(gate_forma(g,v,t,a)) {gate(v,a);return true;}
    return false;
}

}  // namespace ple_a16
