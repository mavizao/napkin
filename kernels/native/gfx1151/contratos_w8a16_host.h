// PORTE-395 INTEG-F6 (gfx1151): espelho HOST dos contratos de device das três subfrentes da rodada 2 da INTEG — a
// recorrência da GDN com estado ReplaySSM exato (gdnrec), o MoE W4A16 MXFP4 (moe) e a cadeia QSA + HC W8A16 (qsahc) —,
// da densa GDN W8A16 (CORPO 4, §8) de que a recorrência depende e do MoE W8A16 INT8 por canal dos experts do MTP
// (CORPOS 43/45 com escala F32, §9.moe-w8).
//
// Responsabilidades:
// - reconhecer cada forma nova pela mesma regra do device, antes dos contratos antigos do mesmo (opcode, CORPO):
//   gdn_rec_forma (gdn_recorrencia_w8a16.h), gdn_densa_w8a16_forma (gdn_densa_w8a16.h), moe_w8a16_forma
//   (moe_w8a16.h), moe_w4a16_forma (moe_w4a16.h), QSAHC_CORPO_QSA e qsahc_hc_forma (qsahc_w8a16.h);
// - conferir no host, com exigir (exceção com mensagem), cada campo, parâmetro, dtype, modo, span, readonly,
//   alinhamento e alias que o contrato de device confere: contrato_gdn_rec, contrato_gdn_densa_w8a16,
//   contrato_moe_w8a16, contrato_moe_w4a16, qh_contrato_gemv/preparar/pontuar/selecionar/atender/combinar/hc_norma;
// - espelhar a forma por vagas do lote (LOTE-PESOS-P2) da densa GDN e dos GEMV da QSA e do HC com M = 4: V = 2 ou 4
//   blocos de acessos B1, um por vaga, cada um com o contrato do B1, peso e escala iguais entre blocos e saídas de
//   vagas diferentes separadas (partes_por_vagas, conferir_blocos_por_vagas, gdn_densa, gemv);
// - declarar à admissão única (admissao_composta.h) os buffers de estado de cada forma (modo LER_GRAVAR) e os grupos
//   cooperativos: tarefas da mesma classe que declaram o mesmo span de gravação conservador (o binding inteiro ou a
//   linha inteira) e gravam, no device, posições disjuntas pela partição de itens (inicio/quantidade). A admissão
//   aceita a sobreposição só entre membros do mesmo grupo e confere que os itens dos membros são disjuntos e cobrem
//   o total do grupo; grupos da mesma classe no mesmo buffer ordenados por aresta direta (as passadas do draft a16)
//   são instâncias distintas (derivar_instancias).
//
// O que o host não pode conferir e fica no device: blockDim 128 (o host fino lança sempre 128), o controle do passo
// da recorrência (valor escrito pelo host a cada passo, conferido em cada tarefa) e os valores de ids, tabela e
// comprimentos. Leiautes e partições recomendadas: docs/PORTE-GFX1151-STUBS.md §8, §9.gdnrec, §9.moe e §9.qsahc.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por norma_hc_atom.h dentro do namespace anônimo, depois de moe_composto.h e antes de
//   admissao_composta.h (reutiliza exigir, parametro_host, inicio_acesso_hc e quantidade_acesso_hc). Só HOST: nada
//   aqui entra no persistente.hsaco. As constantes repetem as da F3 (f3_qsahc/qsahc_device.h, f3_moe/
//   moe_w4a16_device.h, f3_moe/moe_w8a16_device.h, f3_moe/roteador_f3.h) porque esses cabeçalhos são de device; o
//   teste de CPU (tests/test_emissor_w8a16_395.py) confere as constantes contra o texto desses cabeçalhos. As
//   dimensões do modelo (hidden, cabeças, experts, top-k, intermediário, ramos e posto das HC, linhas das entradas da
//   GDN e da atenção) vêm de dimensoes_modelo.h; MOE_TAB_I32 e MOE_TRAB_F32 seguem literais (leiaute de TabelaSlots e
//   da área do roteador com 512 experts, top-k 10 e M 64), e também os contratos de gdn_densa_bloco e gdn_rec, cujos
//   corpos são presos às formas (N, K) da densa e à cabeça de 128 canais da recorrência.
#pragma once
#include "dimensoes_modelo.h"
namespace contratos_w8a16 {

/** Códigos de TipoDado do binding (grafo_abi.h). */
constexpr uint32_t F32=1,BF16=2,FP8=3,I32=4,I64=5;
/** Modos de acesso. */
constexpr uint32_t LER=1,GRAVAR=2,LER_GRAVAR=3;

/** gdnrec: constantes de gdn_recorrencia_w8a16.h. */
constexpr uint64_t REC_ENTRADA=7,REC_ANEL=8,REC_T_REGISTROS=4,REC_CAP_MAX=16,REC_PARCIAL=33,
    REC_LINHAS=dimensoes_modelo::GDN_LINHAS_ENTRADA;
constexpr uint32_t REC_CONV=1,REC_COLUNAS=2,REC_PORTA=3;

/** moe: constantes de f3_moe/moe_w4a16_device.h, f3_moe/roteador_f3.h e moe_w4a16.h. */
constexpr uint64_t MOE_OCULTO=dimensoes_modelo::OCULTO,MOE_INTER=dimensoes_modelo::MOE_INTERMEDIARIO,
    MOE_EXPERTS=dimensoes_modelo::EXPERTS,MOE_TOPK=dimensoes_modelo::TOPK,MOE_LINHAS_TOKEN=dimensoes_modelo::MOE_PARCELAS,
    MOE_M_MAX=64;
constexpr uint64_t MOE_BYTES_PESO=dimensoes_modelo::MOE_INTERMEDIARIO*dimensoes_modelo::OCULTO/2,
    MOE_BYTES_ESCALA=dimensoes_modelo::MOE_INTERMEDIARIO*dimensoes_modelo::OCULTO/32,
    MOE_TAB_I32=4+(MOE_EXPERTS+1)*84+MOE_M_MAX+MOE_M_MAX*MOE_LINHAS_TOKEN,
    MOE_TRAB_F32=64+MOE_M_MAX*MOE_EXPERTS;
constexpr uint64_t MOE_BLOCOS_ROTEADOR=MOE_EXPERTS/8,MOE_TPW_MAX=40;
constexpr uint64_t MOE_BANCO_W=(MOE_EXPERTS+1)*MOE_BYTES_PESO,MOE_BANCO_S=(MOE_EXPERTS+1)*MOE_BYTES_ESCALA;
/** moe-w8: constantes de moe_w8a16.h e f3_moe/moe_w8a16_device.h (W8_M_MAX, ONDAS = 4). */
constexpr uint64_t MOE_W8_M_MAX=8,MOE_ONDAS=4;
constexpr uint64_t MOE_W8_BANCO_W=(MOE_EXPERTS+1)*MOE_INTER*MOE_OCULTO,MOE_W8_ESC_GATE_UP=(MOE_EXPERTS+1)*MOE_INTER,
    MOE_W8_ESC_DOWN=(MOE_EXPERTS+1)*MOE_OCULTO;
constexpr uint64_t MOE_W8_TPW_MAX_GATE_UP=MOE_INTER/MOE_ONDAS,MOE_W8_TPW_MAX_DOWN=MOE_OCULTO/MOE_ONDAS;

/** qsahc: constantes de f3_qsahc/qsahc_device.h e qsahc_w8a16.h. */
constexpr uint64_t QH_CORPO_QSA=37,QH_HIDDEN=dimensoes_modelo::OCULTO,QH_HC=dimensoes_modelo::HC_RAMOS,
    QH_LOWRANK=dimensoes_modelo::HC_POSTO,QH_CAB_Q=dimensoes_modelo::ATENCAO_CABECAS_Q,
    QH_CAB_KV=dimensoes_modelo::ATENCAO_CABECAS_KV,QH_DIM=dimensoes_modelo::ATENCAO_DIM_CABECA;
constexpr uint64_t QH_Q_POR_KV=dimensoes_modelo::ATENCAO_Q_POR_KV,QH_CAB_IDX=dimensoes_modelo::INDEXADOR_CABECAS,
    QH_DIM_IDX=dimensoes_modelo::INDEXADOR_DIM_CABECA,QH_COMPRESSAO=4,QH_ROTARY=64,QH_PAGINA=16;
constexpr uint64_t QH_LINHAS_ENTRADA=dimensoes_modelo::ATENCAO_LINHAS_ENTRADA,QH_DIM_ATENCAO=dimensoes_modelo::ATENCAO_DIM,
    QH_TOKENS_MAX=2051,QH_GRUPOS_MAX=65536,QH_TILE=16;
/** @llmdoc QH_GRUPOS_MAX espelha GRUPOS_CONTEXTO_MAX (contexto de 262144 tokens): o hsaco do contexto 262144 seleciona
 *   acima de 12288 grupos em janelas (executar_qsahc_selecionar_janelas); o hsaco anterior recusa no device. */
constexpr uint64_t QH_LINHAS_HC_BAIXO=QH_LOWRANK+QH_HC,QH_LINHAS_HC_CIMA=QH_HC*QH_HIDDEN;
constexpr uint64_t QH_Q=QH_CAB_Q*QH_DIM,QH_IQ=QH_CAB_IDX*QH_DIM_IDX,QH_RESIDUO=QH_HC*QH_HIDDEN;
constexpr uint64_t QH_PAG_KV=QH_PAGINA*QH_CAB_KV*QH_DIM,QH_PAG_RAW=QH_PAGINA*QH_DIM_IDX,
    QH_PAG_COMP=(QH_PAGINA/QH_COMPRESSAO)*QH_DIM_IDX,
    QH_ANEL_RAW_ELEMENTOS=dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS;
/** Itens da preparação por linha: 24 Q, 2 K, 2 V, 4 IQ, raw + compressão. */
constexpr uint64_t QH_ITENS=QH_CAB_Q+2*QH_CAB_KV+QH_CAB_IDX+1;

/**
 * Membro de um grupo cooperativo: uma tarefa que declara uma gravação (ou leitura-gravação de estado) sobreposta à
 * das outras tarefas da mesma classe e grava, no device, só os itens [item_ini, item_fim) do total.
 *
 * @llmdoc chave = (opcode << 8) | CORPO da classe; o grupo é (chave, buffer, instancia). Preenchido pelos contratos
 *   deste arquivo (sem a instância) e conferido em admissao_composta.h (conferir_grupos, que deriva a instância, e a
 *   isenção de sobreposição entre membros). O MKG1 não carrega grupo nem instância: os dois vêm da tarefa e das
 *   dependências diretas, como grafo.descritores.MembroGrupo do gerador (lá a instância é explícita).
 */
struct MembroGrupo { uint32_t tarefa, buffer; uint64_t chave, item_ini, item_fim, total, instancia=0; };

/**
 * Saída dos contratos deste arquivo para a admissão.
 *
 * @llmdoc estados: buffers de estado versionado (LER_GRAVAR que persiste entre passos ou área de trabalho do
 *   roteador); grupos: membros cooperativos.
 */
struct Papel { std::vector<uint32_t> estados; std::vector<MembroGrupo> grupos; };

/**
 * Espelho HOST de gdn_span/qh_span/u5_span: acesso no modo e dtype pedidos, com início e quantidade exatos.
 *
 * @param v bindings da sessão
 * @param a acesso
 * @param modo LER, GRAVAR ou LER_GRAVAR
 * @param dtype TipoDado do binding
 * @param ini início em elementos
 * @param n quantidade em elementos (> 0)
 * @param elementos elementos exatos do binding (0 = não conferir)
 * @param erro mensagem da recusa
 * @return void
 * @throws std::runtime_error forma divergente; acesso gravado num binding readonly
 * @llmdoc Mesma regra do device: endereço não nulo, span dentro do binding e gravação só em binding mutável.
 */
inline void span(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,uint64_t ini,
    uint64_t n,uint64_t elementos,const char* erro) {
    exigir(a.buffer<v.size(),erro);
    const auto& b=v[a.buffer];
    const uint64_t i=inicio_acesso_hc(a),q=quantidade_acesso_hc(a);
    exigir(a.modo==modo && b.dtype==dtype && b.endereco && i==ini && q==n && n && ini<=b.elementos &&
        n<=b.elementos-ini && (!elementos || b.elementos==elementos) && (!(modo&2) || !b.imutavel),erro);
}

/**
 * Acesso ao binding inteiro (início 0, quantidade = elementos do binding).
 *
 * @param v bindings @param a acesso @param modo modo @param dtype tipo @param erro mensagem
 * @return void
 * @throws std::runtime_error forma divergente
 * @llmdoc Espelho de qh_inteiro.
 */
inline void inteiro(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint32_t modo,uint32_t dtype,const char* erro) {
    exigir(a.buffer<v.size(),erro);
    span(v,a,modo,dtype,0,v[a.buffer].elementos,0,erro);
}

/**
 * Binding readonly.
 *
 * @param v bindings @param a acesso @param erro mensagem
 * @return void
 * @throws std::runtime_error binding mutável
 */
inline void readonly(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* erro) {
    exigir(v[a.buffer].imutavel==1,erro);
}

/**
 * Base do binding alinhada a 16 B (cargas b128 dos corpos).
 *
 * @param v bindings @param a acesso @param erro mensagem
 * @return void
 * @throws std::runtime_error endereço não múltiplo de 16
 */
inline void alinhado(const std::vector<VinculoGPU>& v,const AcessoGPU& a,const char* erro) {
    exigir(!(v[a.buffer].endereco&15u),erro);
}

/**
 * Dtype do binding do acesso k da tarefa (0 se o acesso ou o buffer não existe).
 *
 * @param v bindings @param t tarefa @param a acessos da tarefa @param k índice do acesso
 * @return uint32_t TipoDado
 * @llmdoc Usado só no reconhecimento das formas, como mw_dtype do device.
 */
inline uint32_t dtype(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint32_t k) {
    return k<t.acessos_quantidade && a[k].buffer<v.size() ? v[a[k].buffer].dtype : 0u;
}

/**
 * Registra a tarefa como membro de um grupo cooperativo no buffer do acesso.
 *
 * @param p papel da tarefa @param t tarefa @param a acesso cooperativo @param ini primeiro item @param fim fim dos
 *   itens @param total itens do grupo
 * @return void
 * @llmdoc chave = (opcode << 8) | CORPO; uma entrada por (tarefa, buffer).
 */
inline void membro(Papel& p,const GrafoHost& g,const TarefaGPU& t,const AcessoGPU& a,uint64_t ini,uint64_t fim,
    uint64_t total) {
    const uint64_t chave=(uint64_t(t.opcode)<<8)|parametro_host(g,t,Parametro::CORPO);
    for(const auto& m:p.grupos)if(m.buffer==a.buffer)return;
    p.grupos.push_back({t.id,a.buffer,chave,ini,fim,total});
}

// ---------------------------------------------------------------------------------------------------------------
// GDN: densa W8A16 (CORPO 4, §8) e recorrência (CORPOS 6, 9 e 11 com ENTRADA_ISOLADA 7, §9.gdnrec)
// ---------------------------------------------------------------------------------------------------------------

/**
 * Partes da forma por vagas (LOTE-PESOS-P2 / B7.3) de um GEMV W8A16 com blocos de `bloco` acessos: M = 4 e acessos =
 * V · bloco, V ∈ {2, 3, 4}.
 *
 * @param g grafo @param t tarefa @param bloco acessos de um bloco B1 com M = 4 (7; 8 no up do HC)
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 em qualquer outra forma
 * @llmdoc Espelho de gdn_densa_w8a16_partes e qh_gemv_partes do device: os acessos são V blocos iguais aos da tarefa
 *   B1 de cada vaga, na ordem das vagas, sobre a mesma faixa do peso. A tarefa B1 tem um bloco só e nunca casa aqui.
 */
inline uint32_t partes_por_vagas(const GrafoHost& g,const TarefaGPU& t,uint32_t bloco) {
    if(t.opcode!=uint32_t(Opcode::GEMM) ||
       (t.acessos_quantidade!=2u*bloco && t.acessos_quantidade!=3u*bloco && t.acessos_quantidade!=4u*bloco) ||
       parametro_host(g,t,Parametro::M)!=4u)return 0;
    return t.acessos_quantidade/bloco;
}

/**
 * Confere as regras entre os blocos da forma por vagas: peso e escala iguais aos do bloco da primeira vaga e saída de
 * cada vaga separada da entrada e da saída das outras.
 *
 * @param v bindings @param a acessos da tarefa @param partes V @param bloco acessos por bloco
 * @param saida índice, no bloco, do primeiro acesso de saída (3; 4 no up) @param normado índice do normado no bloco
 *   (3 no up; UINT32_MAX sem normado)
 * @return void
 * @throws std::runtime_error peso ou escala divergentes entre blocos, ou saída de uma vaga no buffer ou na memória da
 *   entrada, do normado ou da saída de outra vaga
 * @llmdoc Espelho do laço entre blocos de contrato_gdn_densa_w8a16 e qh_contrato_gemv do device. O contrato de cada
 *   bloco (o do B1) já conferiu o resto. Bytes por elemento pelo dtype, como gdn_vinculos_cruzam do device.
 */
inline void conferir_blocos_por_vagas(const std::vector<VinculoGPU>& v,const AcessoGPU* a,uint32_t partes,uint32_t bloco,
                                      uint32_t saida,uint32_t normado) {
    const auto bytes=[&](uint32_t b) {
        const uint32_t d=v[b].dtype;
        return v[b].elementos*(d==FP8 ? 1u : d==BF16 ? 2u : d==I64 ? 8u : 4u);
    };
    const auto cruzam=[&](uint32_t x,uint32_t y) {
        return v[x].endereco<v[y].endereco+bytes(y) && v[y].endereco<v[x].endereco+bytes(x);
    };
    for(uint32_t p=0;p<partes;++p) {
        const AcessoGPU* b=a+p*bloco;
        for(uint32_t i=1;i<=2;++i)
            exigir(b[i].buffer==a[i].buffer && inicio_acesso_hc(b[i])==inicio_acesso_hc(a[i]) &&
                   quantidade_acesso_hc(b[i])==quantidade_acesso_hc(a[i]),
                   "W8A16 por vagas: peso e escala iguais em todas as vagas");
        for(uint32_t u=0;u<partes;++u) {
            if(u==p)continue;
            const AcessoGPU* o=a+u*bloco;
            const uint32_t s=b[saida].buffer;
            exigir(s!=o[saida].buffer && s!=o[0].buffer && !cruzam(s,o[saida].buffer) && !cruzam(s,o[0].buffer) &&
                   (normado==UINT32_MAX || (s!=o[normado].buffer && !cruzam(s,o[normado].buffer))),
                   "W8A16 por vagas: saida de uma vaga separada da entrada e da saida das outras");
        }
    }
}

/**
 * Forma da densa GDN W8A16: GEMM com 3 + M acessos (ou a forma por vagas, V blocos de 3 + M com M = 4) e o peso (a1)
 * num binding FP8 de 1 byte.
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos
 * @return bool a tarefa pede a densa W8A16
 * @llmdoc Espelho de gdn_densa_w8a16_forma; testada antes de gemm_densa (BF16) no CORPO 4.
 */
inline bool gdn_densa_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    return t.opcode==uint32_t(Opcode::GEMM) &&
           (t.acessos_quantidade==3u+uint32_t(parametro_host(g,t,Parametro::M)) || partes_por_vagas(g,t,7u)) &&
           dtype(v,t,a,1)==FP8;
}

/**
 * Contrato da densa GDN W8A16 (in_proj 16480 × 2560, out_proj 2560 × 6144 e key 10240 × 2560 / value 2560 × 2560 da
 * PLE, todos com saída BF16 ou F32).
 *
 * @param g grafo @param v bindings @param t tarefa (inicio = primeira coluna, múltiplo de 16; quantidade múltiplo de
 *   16 até 256) @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato_gdn_densa_w8a16 do device
 * @llmdoc a0 x BF16 M·K inteiro alinhado; a1 peso FP8 readonly (início·K, q·K) de N·K alinhado; a2 escala F32 readonly
 *   (início, q) de N; a[3+r] saída BF16 ou F32 (r·N + início, q) no mesmo buffer M·N, sem alias com x, peso ou
 *   escala. O F32 é a entrada FP32 da recorrência (in_proj), a saída de bloco lida pelo combine do HC (out_proj, A1) e o
 *   key/value da PLE no a16 (A4.1), como no contrato_gdn_densa_w8a16 do device. `a` é o primeiro acesso do bloco: os
 *   acessos da tarefa B1 ou o bloco de uma vaga da forma por vagas (gdn_densa). As formas da PLE só estão certas
 *   porque PLE_DIM == OCULTO nos modelos suportados; o static_assert do começo prende essa igualdade na compilação.
 */
inline void gdn_densa_bloco(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    static_assert(dimensoes_modelo::PLE_DIM==dimensoes_modelo::OCULTO,
        "PLE_DIM != OCULTO: as formas da key e do value da PLE abaixo usam K = OCULTO e N = PLE_DIM; generalizar para "
        "(HC_LARGURA, PLE_DIM) e (OCULTO, PLE_DIM) aqui, em contrato_gdn_densa_w8a16_bloco (gdn_densa_w8a16.h) e no "
        "despacho do corpo do in_proj por K == OCULTO (gdn_densa_w8a16.h)");
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),k=parametro_host(g,t,Parametro::K),
        q=t.quantidade,c0=t.inicio;
    exigir(((n==uint64_t(dimensoes_modelo::GDN_LINHAS_ENTRADA) && k==uint64_t(dimensoes_modelo::OCULTO)) ||
            (n==uint64_t(dimensoes_modelo::OCULTO) && k==uint64_t(dimensoes_modelo::GDN_DIM_V)) ||
            (n==uint64_t(dimensoes_modelo::HC_LARGURA) && k==uint64_t(dimensoes_modelo::OCULTO)) ||
            (n==uint64_t(dimensoes_modelo::PLE_DIM) && k==uint64_t(dimensoes_modelo::OCULTO))) &&
        !parametro_host(g,t,Parametro::FP8) &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && ((m>=1 && m<=4) || m==16 || m==32 || m==64) &&
        c0%16==0 && q && q%16==0 && q<=256 && c0+q<=n,
        "Densa GDN W8A16: forma fora do modelo, M 1-4/16/32/64 e colunas multiplas de 16 ate 256");
    span(v,a[0],LER,BF16,0,m*k,m*k,"Densa GDN W8A16: x BF16 M*K inteiro");
    alinhado(v,a[0],"Densa GDN W8A16: x alinhado a 16 B");
    span(v,a[1],LER,FP8,c0*k,q*k,n*k,"Densa GDN W8A16: peso INT8 com o span das colunas");
    readonly(v,a[1],"Densa GDN W8A16: peso readonly");
    alinhado(v,a[1],"Densa GDN W8A16: peso alinhado a 16 B");
    span(v,a[2],LER,F32,c0,q,n,"Densa GDN W8A16: escala F32 [N] com o span");
    readonly(v,a[2],"Densa GDN W8A16: escala readonly");
    exigir(a[3].buffer<v.size(),"Densa GDN W8A16: saida fora dos bindings");
    const uint32_t dts=v[a[3].buffer].dtype;
    exigir(dts==BF16 || dts==F32,"Densa GDN W8A16: saida BF16 ou F32");
    for(uint64_t r=0;r<m;++r) {
        exigir(a[3+r].buffer==a[3].buffer,"Densa GDN W8A16: saidas no mesmo buffer");
        span(v,a[3+r],GRAVAR,dts,r*n+c0,q,m*n,"Densa GDN W8A16: saida (r*N + inicio, q) de M*N");
    }
    exigir(a[3].buffer!=a[0].buffer && a[3].buffer!=a[1].buffer && a[3].buffer!=a[2].buffer,
        "Densa GDN W8A16: saida sem alias com x/peso/escala");
    const auto y=v[a[3].buffer],x=v[a[0].buffer],w=v[a[1].buffer];
    const uint64_t yb=y.elementos*(dts==F32 ? 4 : 2);
    exigir(!(y.endereco<x.endereco+x.elementos*2 && x.endereco<y.endereco+yb) &&
        !(y.endereco<w.endereco+w.elementos && w.endereco<y.endereco+yb),"Densa GDN W8A16: alias fisico da saida");
}

/**
 * Contrato da densa GDN W8A16: a tarefa B1 ou a forma por vagas (LOTE-PESOS-P2).
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato_gdn_densa_w8a16 do device
 * @llmdoc Espelho de contrato_gdn_densa_w8a16: B1 = gdn_densa_bloco sobre os acessos da tarefa; forma por vagas =
 *   gdn_densa_bloco em cada bloco de 7, o dtype da saída de todo bloco igual ao do primeiro e as regras entre blocos de
 *   conferir_blocos_por_vagas.
 */
inline void gdn_densa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint32_t partes=partes_por_vagas(g,t,7u);
    if(!partes) {gdn_densa_bloco(g,v,t,a);return;}
    for(uint32_t p=0;p<partes;++p) {
        gdn_densa_bloco(g,v,t,a+p*7u);
        exigir(v[a[p*7u+3].buffer].dtype==v[a[3].buffer].dtype,"Densa GDN W8A16 por vagas: saidas do mesmo dtype");
    }
    conferir_blocos_por_vagas(v,a,partes,7u,3u,UINT32_MAX);
}

/**
 * Classe da recorrência W8A16 pela forma.
 *
 * @param g grafo @param t tarefa
 * @return uint32_t 0 (outra forma), REC_CONV, REC_COLUNAS ou REC_PORTA
 * @llmdoc Espelho de gdn_rec_forma: ENTRADA_ISOLADA 7 e (CONVOLUCAO 6, 7 acessos), (GDN_ATUALIZAR 9, 12 acessos) ou
 *   (GDN_GATE 11, 3 + T acessos). Testada antes de gdn_composto::conv/atualizar/gate.
 */
inline uint32_t gdn_rec_forma(const GrafoHost& g,const TarefaGPU& t) {
    if(parametro_host(g,t,Parametro::ENTRADA_ISOLADA)!=REC_ENTRADA)return 0;
    const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
    if(t.opcode==uint32_t(Opcode::CONVOLUCAO) && corpo==6 && t.acessos_quantidade==7)return REC_CONV;
    if(t.opcode==uint32_t(Opcode::GDN_ATUALIZAR) && corpo==9 && t.acessos_quantidade==12)return REC_COLUNAS;
    if(t.opcode==uint32_t(Opcode::GDN_GATE) && corpo==11 &&
       t.acessos_quantidade==3u+uint32_t(parametro_host(g,t,Parametro::TAMANHO)))return REC_PORTA;
    return 0;
}

/**
 * Binding readonly F32 inteiro de n elementos, lido desde o início e alinhado a 16 B.
 *
 * @param v bindings @param a acesso @param n elementos @param erro mensagem
 * @return void
 * @throws std::runtime_error forma divergente
 * @llmdoc Espelho de gdn_rec_peso (conv, A_log, dt_bias e norma).
 */
inline void gdn_rec_peso(const std::vector<VinculoGPU>& v,const AcessoGPU& a,uint64_t n,const char* erro) {
    span(v,a,LER,F32,0,n,n,erro);
    readonly(v,a,erro);
    alinhado(v,a,erro);
}

/**
 * Contrato das três formas da recorrência (CONV-QK, COLUNAS, PORTA).
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos @param classe gdn_rec_forma @param p papel (estados)
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato_gdn_rec do device
 * @llmdoc Parâmetros M = B·T, TAMANHO T ∈ {1, 4, 16, 32, 64}, PARTES B, CONTEXTO CAP 1..16 (CONV-QK e COLUNAS),
 *   HEADS_V 48 (COLUNAS), EPS_BITS (PORTA); requisicao = b < B. Estados: anel, registros de k, checkpoint, erro e
 *   decaimento (LER_GRAVAR, persistem entre passos). Acessos na ordem de §9.gdnrec "Contrato para F6".
 */
inline void gdn_rec(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    uint32_t classe,Papel& p) {
    const uint64_t T=parametro_host(g,t,Parametro::TAMANHO),B=parametro_host(g,t,Parametro::PARTES),
        M=parametro_host(g,t,Parametro::M),cap=parametro_host(g,t,Parametro::CONTEXTO);
    exigir((T==1 || T==4 || T==16 || T==32 || T==64) && B && M==B*T && M<=64 && t.requisicao>=0 &&
        uint64_t(t.requisicao)<B,"Recorrencia GDN W8A16 exige T 1/4/16/32/64, M = B*T <= 64 e requisicao < B");
    const uint64_t b=uint64_t(t.requisicao);
    auto proj=[&](uint32_t i){
        span(v,a[i],LER,F32,b*T*REC_LINHAS,T*REC_LINHAS,M*REC_LINHAS,
            "Recorrencia GDN W8A16: in_proj F32 [M][16480] nas linhas da requisicao");};
    auto ctl=[&](uint32_t i){span(v,a[i],LER,I32,b*4,4,B*4,"Recorrencia GDN W8A16: controle I32 [B][4] (b*4, 4)");};
    auto distintos=[&](uint32_t de,uint32_t ate){
        for(uint32_t i=de;i<=ate;++i)for(uint32_t k=0;k<i;++k)
            exigir(a[i].buffer!=a[k].buffer,"Recorrencia GDN W8A16: buffers de saida/estado distintos");};
    constexpr uint64_t HV=dimensoes_modelo::GDN_CABECAS_V,HK=dimensoes_modelo::GDN_CABECAS_QK,
        DIM_CAB=dimensoes_modelo::GDN_DIM_CABECA,DIM_QK=dimensoes_modelo::GDN_DIM_QK,
        DIM_V=dimensoes_modelo::GDN_DIM_V,CANAIS=dimensoes_modelo::GDN_CANAIS_CONV,
        V_POR_QK=dimensoes_modelo::GDN_V_POR_QK;
    if(classe==REC_PORTA) {
        exigir(t.cabeca>=0 && uint64_t(t.cabeca)<HV && parametro_host(g,t,Parametro::EPS_BITS)==0x358637bdu,
            "PORTA GDN W8A16 exige cabeca V < HV e EPS_BITS de 1e-6");
        const uint64_t rh=b*HV+uint64_t(t.cabeca),q=4*T*REC_PARCIAL;
        span(v,a[0],LER,F32,rh*q,q,B*HV*q,"PORTA GDN W8A16: parcial dos 4 grupos");
        proj(1);
        gdn_rec_peso(v,a[2],DIM_CAB,"PORTA GDN W8A16: peso da norma F32 [128] readonly");
        for(uint64_t r=0;r<T;++r) {
            exigir(a[3+r].buffer==a[3].buffer,"PORTA GDN W8A16: saidas no mesmo buffer");
            span(v,a[3+r],GRAVAR,BF16,(b*T+r)*DIM_V+uint64_t(t.cabeca)*DIM_CAB,DIM_CAB,M*DIM_V,
                "PORTA GDN W8A16: saida BF16 [M][GDN_DIM_V]");
        }
        distintos(3,3);
        return;
    }
    exigir(cap && cap<=REC_CAP_MAX && (T>REC_T_REGISTROS || cap>=2*T),
        "Recorrencia GDN W8A16 exige CONTEXTO (CAP) em [2T, 16] (prefill T > 4: 1..16)");
    if(classe==REC_CONV) {
        exigir(t.cabeca>=0 && uint64_t(t.cabeca)<HK,"CONV-QK GDN W8A16 exige cabeca K < HK");
        const uint64_t kh=uint64_t(t.cabeca),rk=b*HK+kh,an=DIM_CAB*REC_ANEL;
        proj(0);
        gdn_rec_peso(v,a[1],CANAIS*4,"CONV-QK GDN W8A16: peso da conv F32 [CANAIS*4] readonly");
        ctl(2);
        span(v,a[3],LER_GRAVAR,F32,(b*CANAIS+kh*DIM_CAB)*REC_ANEL,an,B*CANAIS*REC_ANEL,"CONV-QK GDN W8A16: anel dos canais q");
        exigir(a[4].buffer==a[3].buffer,"CONV-QK GDN W8A16: anel q/k no mesmo buffer");
        span(v,a[4],LER_GRAVAR,F32,(b*CANAIS+DIM_QK+kh*DIM_CAB)*REC_ANEL,an,0,"CONV-QK GDN W8A16: anel dos canais k");
        span(v,a[5],LER_GRAVAR,F32,rk*cap*DIM_CAB,cap*DIM_CAB,B*HK*cap*DIM_CAB,"CONV-QK GDN W8A16: registros de k");
        span(v,a[6],GRAVAR,F32,rk*T*(2*DIM_CAB),T*(2*DIM_CAB),B*HK*T*(2*DIM_CAB),"CONV-QK GDN W8A16: qk F32 [B][HK][T][256]");
        distintos(5,6);
        exigir(a[3].buffer!=a[0].buffer && a[3].buffer!=a[1].buffer && a[3].buffer!=a[2].buffer,
            "CONV-QK GDN W8A16: anel sem alias");
        p.estados.insert(p.estados.end(),{a[3].buffer,a[5].buffer});
        return;
    }
    exigir(t.cabeca>=0 && uint64_t(t.cabeca)<HV && t.inicio%32==0 && t.inicio<DIM_CAB && t.quantidade==32 &&
        parametro_host(g,t,Parametro::HEADS_V)==HV,
        "COLUNAS GDN W8A16 exige cabeca V < HV, inicio = 32*g < 128, quantidade 32 e HEADS_V = HV");
    const uint64_t h=uint64_t(t.cabeca),gr=t.inicio/32,rk=b*HK+h/V_POR_QK,rg=(b*HV+h)*4+gr;
    proj(0);
    gdn_rec_peso(v,a[1],CANAIS*4,"COLUNAS GDN W8A16: peso da conv readonly");
    gdn_rec_peso(v,a[2],HV,"COLUNAS GDN W8A16: A_log F32 [HV] readonly");
    gdn_rec_peso(v,a[3],HV,"COLUNAS GDN W8A16: dt_bias F32 [HV] readonly");
    ctl(4);
    span(v,a[5],LER_GRAVAR,F32,(b*CANAIS+2*DIM_QK+h*DIM_CAB+gr*32)*REC_ANEL,32*REC_ANEL,B*CANAIS*REC_ANEL,
        "COLUNAS GDN W8A16: anel dos 32 canais v do grupo");
    span(v,a[6],LER,F32,rk*T*(2*DIM_CAB),T*(2*DIM_CAB),B*HK*T*(2*DIM_CAB),"COLUNAS GDN W8A16: qk da cabeca K h/V_POR_QK");
    span(v,a[7],LER,F32,rk*cap*DIM_CAB,cap*DIM_CAB,B*HK*cap*DIM_CAB,"COLUNAS GDN W8A16: registros de k da cabeca K");
    span(v,a[8],LER_GRAVAR,F32,rg*DIM_CAB*32,DIM_CAB*32,B*HV*4*DIM_CAB*32,"COLUNAS GDN W8A16: checkpoint do grupo");
    span(v,a[9],LER_GRAVAR,F32,rg*cap*32,cap*32,B*HV*4*cap*32,"COLUNAS GDN W8A16: registros de erro do grupo");
    span(v,a[10],LER_GRAVAR,F32,rg*cap,cap,B*HV*4*cap,"COLUNAS GDN W8A16: decaimentos do grupo");
    span(v,a[11],GRAVAR,F32,rg*T*REC_PARCIAL,T*REC_PARCIAL,B*HV*4*T*REC_PARCIAL,"COLUNAS GDN W8A16: parcial do grupo");
    distintos(8,11);
    exigir(a[5].buffer!=a[0].buffer && a[5].buffer!=a[4].buffer && a[5].buffer!=a[6].buffer &&
        a[5].buffer!=a[7].buffer,"COLUNAS GDN W8A16: anel sem alias");
    p.estados.insert(p.estados.end(),{a[5].buffer,a[7].buffer,a[8].buffer,a[9].buffer,a[10].buffer});
}

// ---------------------------------------------------------------------------------------------------------------
// MoE W4A16 MXFP4 (CORPOS 40, 43, 45 e 46, §9.moe)
// ---------------------------------------------------------------------------------------------------------------

/**
 * Forma W4A16 da tarefa MoE.
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos @param corpo CORPO
 * @return bool a tarefa é do MoE W4A16 do gfx1151
 * @llmdoc Espelho de moe_w4a16_forma: 40 MOE_ROTEAR 7 acessos e tabela I32 no a6; 43 GEMM 7 acessos, tabela I32 no a1
 *   e escala FP8 no a3; 45 GEMM 5 acessos, tabela I32 no a0 e escala FP8 no a3; 46 MOE_REDUZIR 3 acessos, tabela
 *   I32 no a0. Testada antes de moe_composto::contrato.
 */
inline bool moe_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo) {
    const uint32_t o=t.opcode,n=t.acessos_quantidade;
    const bool m4=parametro_host(g,t,Parametro::M)==4;
    switch(corpo) {
    case 40: return o==uint32_t(Opcode::MOE_ROTEAR) &&
        (n==7 || (m4 && (n==14 || n==21 || n==28))) && dtype(v,t,a,6)==I32;
    case 43: return o==uint32_t(Opcode::GEMM) &&
        (n==7 || (m4 && (n==14 || n==21 || n==28))) && dtype(v,t,a,1)==I32 && dtype(v,t,a,3)==FP8;
    case 45: return o==uint32_t(Opcode::GEMM) &&
        (n==5 || (m4 && (n==10 || n==15 || n==20))) && dtype(v,t,a,0)==I32 && dtype(v,t,a,3)==FP8;
    case 46: return o==uint32_t(Opcode::MOE_REDUZIR) &&
        (n==3 || (m4 && (n==6 || n==9 || n==12))) && dtype(v,t,a,0)==I32;
    default: return false;
    }
}

/**
 * Banco MXFP4 de uma matriz (peso e escala), inteiros e readonly.
 *
 * @param v bindings @param w acesso do peso @param s acesso da escala @param erro mensagem
 * @return void
 * @throws std::runtime_error forma divergente
 * @llmdoc Espelho de mw_banco: 513 blocos de 819.200 B (peso, alinhado) e de 51.200 B (escala).
 */
inline void moe_banco(const std::vector<VinculoGPU>& v,const AcessoGPU& w,const AcessoGPU& s,const char* erro) {
    span(v,w,LER,FP8,0,MOE_BANCO_W,MOE_BANCO_W,erro);
    readonly(v,w,erro);
    alinhado(v,w,erro);
    span(v,s,LER,FP8,0,MOE_BANCO_S,MOE_BANCO_S,erro);
    readonly(v,s,erro);
}

/**
 * Contrato das tarefas MoE W4A16.
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos @param corpo CORPO @param p papel
 * @return void
 * @throws std::runtime_error qualquer campo fora do contrato_moe_w4a16 do device; PARTES, SLOT ou FP8 presentes
 * @llmdoc Grupos cooperativos: ROTEADOR (itens = blocos, total = blocos(M)) em TRAB (estado), IDS, PESOS e TAB;
 *   GATE_UP (itens = p, total P) em H; DOWN (itens = p, total P) em YS. COMBINAR grava spans disjuntos de Y.
 */
inline void moe(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo,
    Papel& p) {
    const uint64_t m=parametro_host(g,t,Parametro::M),H=MOE_OCULTO,I=MOE_INTER,K=MOE_TOPK,linhas=m*MOE_LINHAS_TOKEN;
    exigir(m>=1 && m<=MOE_M_MAX,"MoE W4A16 exige M 1-64");
    exigir(parametro_host(g,t,Parametro::PARTES,UINT64_MAX)==UINT64_MAX &&
        parametro_host(g,t,Parametro::SLOT,UINT64_MAX)==UINT64_MAX && parametro_host(g,t,Parametro::FP8,UINT64_MAX)==UINT64_MAX,
        "MoE W4A16 nao leva PARTES, SLOT nem FP8");
    const uint64_t tpw=parametro_host(g,t,Parametro::TAMANHO);
    switch(corpo) {
    case 40: {
        const uint32_t partes=(m==4 && (t.acessos_quantidade==14 || t.acessos_quantidade==21 || t.acessos_quantidade==28))
            ? (t.acessos_quantidade/7u) : 1u;
        exigir(t.inicio<MOE_BLOCOS_ROTEADOR && t.quantidade==MOE_BLOCOS_ROTEADOR && t.acessos_quantidade==partes*7u,
            "ROTEADOR MoE W4A16 exige inicio = bloco < blocos(M), quantidade = blocos(M) e 7*V acessos");
        for(uint32_t v0=0;v0<partes;++v0) {
            const AcessoGPU* av=a+v0*7u;
            span(v,av[0],LER,BF16,0,m*H,0,"ROTEADOR MoE W4A16: x BF16 [M*2560]");
            alinhado(v,av[0],"ROTEADOR MoE W4A16: x alinhado");
            span(v,av[1],LER,BF16,0,MOE_EXPERTS*H,MOE_EXPERTS*H,"ROTEADOR MoE W4A16: router BF16 [512*2560]");
            readonly(v,av[1],"ROTEADOR MoE W4A16: router readonly");
            alinhado(v,av[1],"ROTEADOR MoE W4A16: router alinhado");
            span(v,av[2],LER,BF16,0,H,H,"ROTEADOR MoE W4A16: shared_expert_gate BF16 [2560]");
            readonly(v,av[2],"ROTEADOR MoE W4A16: shared_expert_gate readonly");
            alinhado(v,av[2],"ROTEADOR MoE W4A16: shared_expert_gate alinhado");
            span(v,av[3],LER_GRAVAR,F32,0,MOE_TRAB_F32,MOE_TRAB_F32,"ROTEADOR MoE W4A16: trabalho F32 inteiro (modo 3)");
            alinhado(v,av[3],"ROTEADOR MoE W4A16: trabalho alinhado");
            span(v,av[4],GRAVAR,I32,0,m*K,0,"ROTEADOR MoE W4A16: ids I32 [M*10]");
            span(v,av[5],GRAVAR,F32,0,m*K,0,"ROTEADOR MoE W4A16: pesos F32 [M*10]");
            span(v,av[6],GRAVAR,I32,0,MOE_TAB_I32,MOE_TAB_I32,"ROTEADOR MoE W4A16: tabela I32 inteira");
            alinhado(v,av[6],"ROTEADOR MoE W4A16: tabela alinhada");
            if(v0>0) {
                exigir(av[1].buffer==a[1].buffer && av[2].buffer==a[2].buffer,
                    "ROTEADOR MoE W4A16 por vagas exige mesmo router e shared_expert_gate");
                for(uint32_t j=0;j<v0;++j) {
                    const AcessoGPU* aj=a+j*7u;
                    exigir(av[3].buffer!=aj[3].buffer && av[4].buffer!=aj[4].buffer &&
                           av[5].buffer!=aj[5].buffer && av[6].buffer!=aj[6].buffer,
                           "ROTEADOR MoE W4A16 por vagas exige trabalho/ids/pesos/tabela disjuntos");
                }
            }
            p.estados.push_back(av[3].buffer);
            for(uint32_t i: {3u,4u,5u,6u})membro(p,g,t,av[i],t.inicio,t.inicio+1,t.quantidade);
        }
        return;
    }
    case 43: {
        const uint32_t partes=(m==4 && (t.acessos_quantidade==14 || t.acessos_quantidade==21 || t.acessos_quantidade==28))
            ? (t.acessos_quantidade/7u) : 1u;
        exigir(t.quantidade>=1 && t.inicio<t.quantidade && tpw>=1 && tpw<=MOE_TPW_MAX && t.acessos_quantidade==partes*7u,
            "GATE_UP MoE W4A16 exige inicio = p < quantidade = P, TAMANHO 1-40 e 7*V acessos");
        for(uint32_t v0=0;v0<partes;++v0) {
            const AcessoGPU* av=a+v0*7u;
            span(v,av[0],LER,BF16,0,m*H,0,"GATE_UP MoE W4A16: x BF16 [M*2560]");
            alinhado(v,av[0],"GATE_UP MoE W4A16: x alinhado");
            span(v,av[1],LER,I32,0,MOE_TAB_I32,MOE_TAB_I32,"GATE_UP MoE W4A16: tabela I32 inteira");
            alinhado(v,av[1],"GATE_UP MoE W4A16: tabela alinhada");
            moe_banco(v,av[2],av[3],"GATE_UP MoE W4A16: banco do gate");
            moe_banco(v,av[4],av[5],"GATE_UP MoE W4A16: banco do up");
            span(v,av[6],GRAVAR,BF16,0,linhas*I,0,"GATE_UP MoE W4A16: h BF16 [M*11*640]");
            alinhado(v,av[6],"GATE_UP MoE W4A16: h alinhado");
            if(v0>0) {
                exigir(av[2].buffer==a[2].buffer && av[3].buffer==a[3].buffer &&
                       av[4].buffer==a[4].buffer && av[5].buffer==a[5].buffer,
                       "GATE_UP MoE W4A16 por vagas exige mesmo banco gate/up");
                for(uint32_t j=0;j<v0;++j) {
                    const AcessoGPU* aj=a+j*7u;
                    exigir(av[1].buffer!=aj[1].buffer && av[6].buffer!=aj[6].buffer,
                           "GATE_UP MoE W4A16 por vagas exige tabela e h disjuntos");
                }
            }
            membro(p,g,t,av[6],t.inicio,t.inicio+1,t.quantidade);
        }
        return;
    }
    case 45: {
        const uint32_t partes=(m==4 && (t.acessos_quantidade==10 || t.acessos_quantidade==15 || t.acessos_quantidade==20))
            ? (t.acessos_quantidade/5u) : 1u;
        exigir(t.quantidade>=1 && t.inicio<t.quantidade && tpw>=1 && tpw<=MOE_TPW_MAX && t.acessos_quantidade==partes*5u,
            "DOWN MoE W4A16 exige inicio = p < quantidade = P, TAMANHO 1-40 e 5*V acessos");
        for(uint32_t v0=0;v0<partes;++v0) {
            const AcessoGPU* av=a+v0*5u;
            span(v,av[0],LER,I32,0,MOE_TAB_I32,MOE_TAB_I32,"DOWN MoE W4A16: tabela I32 inteira");
            alinhado(v,av[0],"DOWN MoE W4A16: tabela alinhada");
            span(v,av[1],LER,BF16,0,linhas*I,0,"DOWN MoE W4A16: h BF16 [M*11*640]");
            alinhado(v,av[1],"DOWN MoE W4A16: h alinhado");
            moe_banco(v,av[2],av[3],"DOWN MoE W4A16: banco do down");
            span(v,av[4],GRAVAR,F32,0,linhas*H,0,"DOWN MoE W4A16: y_slot F32 [M*11*2560]");
            if(v0>0) {
                exigir(av[2].buffer==a[2].buffer && av[3].buffer==a[3].buffer,
                       "DOWN MoE W4A16 por vagas exige mesmo banco down");
                for(uint32_t j=0;j<v0;++j) {
                    const AcessoGPU* aj=a+j*5u;
                    exigir(av[0].buffer!=aj[0].buffer && av[1].buffer!=aj[1].buffer && av[4].buffer!=aj[4].buffer,
                           "DOWN MoE W4A16 por vagas exige tabela, h e y_slot disjuntos");
                }
            }
            membro(p,g,t,av[4],t.inicio,t.inicio+1,t.quantidade);
        }
        return;
    }
    case 46: {
        const uint32_t partes=(m==4 && (t.acessos_quantidade==6 || t.acessos_quantidade==9 || t.acessos_quantidade==12))
            ? (t.acessos_quantidade/3u) : 1u;
        exigir(t.cabeca>=0 && uint64_t(t.cabeca)<m && t.quantidade>=1 && uint64_t(t.inicio)+t.quantidade<=H &&
               t.acessos_quantidade==partes*3u,
            "COMBINAR MoE W4A16 exige cabeca = token < M, inicio + quantidade <= 2560 e 3*V acessos");
        for(uint32_t v0=0;v0<partes;++v0) {
            const AcessoGPU* av=a+v0*3u;
            span(v,av[0],LER,I32,0,MOE_TAB_I32,MOE_TAB_I32,"COMBINAR MoE W4A16: tabela I32 inteira");
            alinhado(v,av[0],"COMBINAR MoE W4A16: tabela alinhada");
            span(v,av[1],LER,F32,0,linhas*H,0,"COMBINAR MoE W4A16: y_slot F32 [M*11*2560]");
            span(v,av[2],GRAVAR,F32,uint64_t(t.cabeca)*H+t.inicio,t.quantidade,m*H,
                "COMBINAR MoE W4A16: y F32 (token*2560 + inicio, quantidade) de [M*2560]");
            if(v0>0) {
                for(uint32_t j=0;j<v0;++j) {
                    const AcessoGPU* aj=a+j*3u;
                    exigir(av[1].buffer!=aj[1].buffer && av[2].buffer!=aj[2].buffer,
                           "COMBINAR MoE W4A16 por vagas exige y_slot e y disjuntos");
                }
            }
        }
        return;
    }
    default: exigir(false,"MoE W4A16 sem contrato para o CORPO");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MoE W8A16 INT8 por canal dos experts do MTP (CORPOS 43 e 45, §9.moe-w8); ROTEADOR e COMBINAR são os da W4A16
// ---------------------------------------------------------------------------------------------------------------

/**
 * Forma W8A16 da tarefa MoE (só GATE_UP e DOWN).
 *
 * @param v bindings @param t tarefa @param a acessos @param corpo CORPO
 * @return bool a tarefa é do MoE W8A16 do gfx1151
 * @llmdoc Espelho de moe_w8a16_forma: 43 GEMM com 7 acessos, tabela I32 no a1 e escala F32 no a3; 45 GEMM com 5
 *   acessos, tabela I32 no a0 e escala F32 no a3 (a W4A16 tem FP8 no a3). Testada antes de moe_forma.
 */
inline bool moe_w8_forma(const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,uint64_t corpo) {
    if(t.opcode!=uint32_t(Opcode::GEMM))return false;
    const uint32_t n=t.acessos_quantidade;
    switch(corpo) {
    case 43: return n==7 && dtype(v,t,a,1)==I32 && dtype(v,t,a,3)==F32;
    case 45: return n==5 && dtype(v,t,a,0)==I32 && dtype(v,t,a,3)==F32;
    default: return false;
    }
}

/**
 * Banco INT8 por canal de uma matriz: peso FP8 (byte) 513·640·2560 e escala F32 por linha, inteiros e readonly.
 *
 * @param v bindings @param w acesso do peso @param s acesso da escala @param ns elementos da escala
 * @param erro mensagem
 * @return void
 * @throws std::runtime_error forma divergente
 * @llmdoc Espelho de mw8_banco: o peso alinhado a 16 B (cargas b128); a escala alinhada pelo dtype.
 */
inline void moe_w8_banco(const std::vector<VinculoGPU>& v,const AcessoGPU& w,const AcessoGPU& s,uint64_t ns,
    const char* erro) {
    span(v,w,LER,FP8,0,MOE_W8_BANCO_W,MOE_W8_BANCO_W,erro);
    readonly(v,w,erro);
    alinhado(v,w,erro);
    span(v,s,LER,F32,0,ns,ns,erro);
    readonly(v,s,erro);
}

/**
 * Contrato das tarefas MoE W8A16 (GATE_UP 43 e DOWN 45).
 *
 * @param g grafo @param v bindings @param t tarefa (inicio = p < quantidade = P) @param a acessos @param corpo CORPO
 * @param p papel (grupos)
 * @return void
 * @throws std::runtime_error qualquer campo fora de contrato_moe_w8a16
 * @llmdoc M 1..8 (só o caminho VALU); TAMANHO = linhas por wave num item, 1..160 no gate+up e 1..640 no down.
 *   43: a0 x BF16 [M·2560] alinhado, a1 tabela I32 inteira alinhada, a2/a3 gate INT8/escala F32 [513·640], a4/a5 up
 *   INT8/escala F32, a6 h BF16 [M·11·640] (gravar) alinhado; 45: a0 tabela, a1 h BF16 alinhado, a2/a3 down INT8/escala
 *   F32 [513·2560], a4 y_slot F32 [M·11·2560] (gravar). Grupos cooperativos como na W4A16: GATE_UP em H e DOWN em
 *   YS (itens = p, total P). O blockDim 128 fica no device.
 */
inline void moe_w8(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,
    uint64_t corpo,Papel& p) {
    const uint64_t m=parametro_host(g,t,Parametro::M),H=MOE_OCULTO,I=MOE_INTER,linhas=m*MOE_LINHAS_TOKEN,
        tpw=parametro_host(g,t,Parametro::TAMANHO);
    exigir(m>=1 && m<=MOE_W8_M_MAX && t.quantidade>=1 && t.inicio<t.quantidade && tpw>=1,
        "MoE W8A16 exige M 1-8, inicio = p < quantidade = P e TAMANHO >= 1");
    if(corpo==43) {
        exigir(tpw<=MOE_W8_TPW_MAX_GATE_UP,"GATE_UP MoE W8A16 exige TAMANHO 1-160");
        span(v,a[0],LER,BF16,0,m*H,0,"GATE_UP MoE W8A16: x BF16 [M*2560]");
        alinhado(v,a[0],"GATE_UP MoE W8A16: x alinhado");
        span(v,a[1],LER,I32,0,MOE_TAB_I32,MOE_TAB_I32,"GATE_UP MoE W8A16: tabela I32 inteira");
        alinhado(v,a[1],"GATE_UP MoE W8A16: tabela alinhada");
        moe_w8_banco(v,a[2],a[3],MOE_W8_ESC_GATE_UP,"GATE_UP MoE W8A16: banco INT8 do gate com escala F32 [513*640]");
        moe_w8_banco(v,a[4],a[5],MOE_W8_ESC_GATE_UP,"GATE_UP MoE W8A16: banco INT8 do up com escala F32 [513*640]");
        span(v,a[6],GRAVAR,BF16,0,linhas*I,0,"GATE_UP MoE W8A16: h BF16 [M*11*640]");
        alinhado(v,a[6],"GATE_UP MoE W8A16: h alinhado");
        membro(p,g,t,a[6],t.inicio,t.inicio+1,t.quantidade);
        return;
    }
    exigir(tpw<=MOE_W8_TPW_MAX_DOWN,"DOWN MoE W8A16 exige TAMANHO 1-640");
    span(v,a[0],LER,I32,0,MOE_TAB_I32,MOE_TAB_I32,"DOWN MoE W8A16: tabela I32 inteira");
    alinhado(v,a[0],"DOWN MoE W8A16: tabela alinhada");
    span(v,a[1],LER,BF16,0,linhas*I,0,"DOWN MoE W8A16: h BF16 [M*11*640]");
    alinhado(v,a[1],"DOWN MoE W8A16: h alinhado");
    moe_w8_banco(v,a[2],a[3],MOE_W8_ESC_DOWN,"DOWN MoE W8A16: banco INT8 do down com escala F32 [513*2560]");
    span(v,a[4],GRAVAR,F32,0,linhas*H,0,"DOWN MoE W8A16: y_slot F32 [M*11*2560]");
    membro(p,g,t,a[4],t.inicio,t.inicio+1,t.quantidade);
}

// ---------------------------------------------------------------------------------------------------------------
// QSA (CORPO 37) e HC (GEMM CORPO 2 com peso FP8; NORMA CORPO 1 com resíduo F32) W8A16 da F3 (§9.qsahc)
// ---------------------------------------------------------------------------------------------------------------

/** Classe do GEMV W8A16 pela forma (N, K): espelho de QhGemv (HC_FINAL = down do mixer final, sem inject). */
enum class Gemv : int { NENHUM=-1, QSA_ENTRADA=0, QSA_SAIDA=1, HC_BAIXO=2, HC_CIMA=3, HC_FINAL=4 };

/**
 * Classe do GEMV pela forma.
 *
 * @param n linhas de peso @param k entrada
 * @return Gemv (NENHUM fora das 5 formas)
 * @llmdoc 13952 × 2560 entrada QSA, 2560 × 6144 o_proj, 324 × 10240 down+inject, 320 × 10240 down do mixer final
 *   (final_hc e mtp.final_hc), 10240 × 320 up+mistura.
 */
inline Gemv gemv_classe(uint64_t n,uint64_t k) {
    if(n==QH_LINHAS_ENTRADA && k==QH_HIDDEN)return Gemv::QSA_ENTRADA;
    if(n==QH_HIDDEN && k==QH_DIM_ATENCAO)return Gemv::QSA_SAIDA;
    if(n==QH_LINHAS_HC_BAIXO && k==QH_LINHAS_HC_CIMA)return Gemv::HC_BAIXO;
    if(n==QH_LOWRANK && k==QH_LINHAS_HC_CIMA)return Gemv::HC_FINAL;
    if(n==QH_LINHAS_HC_CIMA && k==QH_LOWRANK)return Gemv::HC_CIMA;
    return Gemv::NENHUM;
}

/**
 * Forma HC W8A16 da F3: GEMM CORPO 2 com o peso (a1) FP8, ou NORMA CORPO 1 (3 ou 6 acessos) com o resíduo (a0) F32.
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos
 * @return bool a tarefa é do HC da F3
 * @llmdoc Espelho de qsahc_hc_forma; testada antes dos contratos HC BF16 (o HC BF16 nunca tem peso FP8 nem resíduo
 *   F32).
 */
inline bool hc_forma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
    if(corpo==2 && t.opcode==uint32_t(Opcode::GEMM) && t.acessos_quantidade>=3)return dtype(v,t,a,1)==FP8;
    if(corpo==1 && t.opcode==uint32_t(Opcode::NORMA) && (t.acessos_quantidade==3 || t.acessos_quantidade==6))
        return dtype(v,t,a,0)==F32;
    return false;
}

/**
 * Contrato do GEMV W8A16 (entrada QSA, o_proj, down+inject, down do mixer final, up+mistura).
 *
 * @param g grafo @param v bindings @param t tarefa (inicio/quantidade = linhas de peso, múltiplos de 4) @param a acessos
 * @param cls classe da forma
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_gemv
 * @llmdoc a0 x BF16 M·K inteiro alinhado; a1 peso FP8 readonly (início·K, q·K) de N·K alinhado; a2 escala F32 readonly
 *   (início, q) de N; saídas por linha r conforme a classe (o down do mixer final grava o silu BF16
 *   (r·320 + início, q) em todas as tarefas, como as linhas < 320 do down+inject); a saída não compartilha buffer com
 *   x, peso, escala (nem com o normado no up). `a` é o primeiro acesso do bloco e `nacessos` a contagem dele: os
 *   acessos da tarefa B1 ou o bloco de uma vaga da forma por vagas (gemv).
 */
inline void gemv_bloco(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Gemv cls,
                       uint32_t nacessos) {
    const uint64_t m=parametro_host(g,t,Parametro::M),n=parametro_host(g,t,Parametro::N),k=parametro_host(g,t,Parametro::K),
        ini=t.inicio,q=t.quantidade;
    const bool cima=cls==Gemv::HC_CIMA;
    exigir(cls!=Gemv::NENHUM && t.opcode==uint32_t(Opcode::GEMM) && !parametro_host(g,t,Parametro::FP8) && m && m<=64 &&
        q && ini%4==0 && q%4==0 && ini+q<=n && nacessos==(cima ? 4 : 3)+m,
        "GEMV W8A16 exige M 1-64, linhas multiplas de 4 dentro de N e 3 + M (up: 4 + M) acessos");
    exigir(cls!=Gemv::HC_BAIXO || ini+q<=QH_LOWRANK || (ini==QH_LOWRANK && q==QH_HC),
        "GEMV W8A16 down: linhas < 320 (silu) ou a tarefa do inject (inicio 320, quantidade 4)");
    span(v,a[0],LER,BF16,0,m*k,m*k,"GEMV W8A16: x BF16 [M][K] inteiro");
    alinhado(v,a[0],"GEMV W8A16: x alinhado a 16 B");
    span(v,a[1],LER,FP8,ini*k,q*k,n*k,"GEMV W8A16: peso INT8 (inicio*K, q*K) de N*K");
    readonly(v,a[1],"GEMV W8A16: peso readonly");
    alinhado(v,a[1],"GEMV W8A16: peso alinhado a 16 B");
    span(v,a[2],LER,F32,ini,q,n,"GEMV W8A16: escala F32 (inicio, q) de N");
    readonly(v,a[2],"GEMV W8A16: escala readonly");
    const uint32_t s0=cima ? 4u : 3u;
    if(cima)span(v,a[3],LER,BF16,0,m*QH_RESIDUO,m*QH_RESIDUO,"GEMV W8A16 up: normado BF16 [M][10240] inteiro");
    for(uint64_t r=0;r<m;++r) {
        const auto& o=a[s0+r];
        exigir(o.buffer==a[s0].buffer,"GEMV W8A16: saidas no mesmo buffer");
        if(cima)span(v,o,GRAVAR,BF16,r*QH_HIDDEN+ini/QH_HC,q/QH_HC,m*QH_HIDDEN,
            "GEMV W8A16 up: misturado BF16 (r*2560 + inicio/4, q/4)");
        else if((cls==Gemv::HC_BAIXO && ini<QH_LOWRANK) || cls==Gemv::HC_FINAL)
            span(v,o,GRAVAR,BF16,r*QH_LOWRANK+ini,q,m*QH_LOWRANK,"GEMV W8A16 down: silu BF16 (r*320 + inicio, q)");
        else if(cls==Gemv::HC_BAIXO)span(v,o,GRAVAR,F32,r*QH_HC,QH_HC,m*QH_HC,"GEMV W8A16 inject: logits F32 (r*4, 4)");
        else span(v,o,GRAVAR,F32,r*n+ini,q,m*n,"GEMV W8A16: saida F32 (r*N + inicio, q) de [M][N]");
    }
    const uint32_t s=a[s0].buffer;
    exigir(s!=a[0].buffer && s!=a[1].buffer && s!=a[2].buffer && (!cima || s!=a[3].buffer),
        "GEMV W8A16: saida sem buffer comum com x/peso/escala");
}

/**
 * Contrato do GEMV W8A16: a tarefa B1 ou a forma por vagas (LOTE-PESOS-P2).
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos @param cls classe da forma
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_gemv
 * @llmdoc Espelho de qh_contrato_gemv do device: B1 = gemv_bloco sobre os acessos da tarefa; forma por vagas (M = 4,
 *   V blocos de 7, ou de 8 no up) = gemv_bloco em cada bloco e as regras entre blocos de conferir_blocos_por_vagas
 *   (no up, o normado também fica separado da saída das outras vagas).
 */
inline void gemv(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Gemv cls) {
    const bool cima=cls==Gemv::HC_CIMA;
    const uint32_t bloco=cima ? 8u : 7u;
    const uint32_t partes=partes_por_vagas(g,t,bloco);
    if(!partes) {gemv_bloco(g,v,t,a,cls,t.acessos_quantidade);return;}
    for(uint32_t p=0;p<partes;++p)gemv_bloco(g,v,t,a+p*bloco,cls,bloco);
    conferir_blocos_por_vagas(v,a,partes,bloco,cima ? 4u : 3u,cima ? 3u : UINT32_MAX);
}

/**
 * Contrato da preparação QSA (QSA_PREPARAR, CORPO 37).
 *
 * @param g grafo @param v bindings @param t tarefa (itens i = linha·33 + item) @param a acessos @param p papel
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_preparar
 * @llmdoc Estados: caches K, V, raw e comprimidas (modo 3, inteiros). Grupo cooperativo (itens, total M·33) nos 4
 *   caches, no Q e no IQ: o span declarado é conservador (os caches inteiros; as linhas r0..r1) e as tarefas gravam
 *   só os seus itens. ROPE_DESLOCAMENTO: ausente ou 0 no alvo, 1 no draft do MTP (§9.draft).
 */
inline void qsa_preparar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=parametro_host(g,t,Parametro::M),it=t.inicio,nit=t.quantidade;
    exigir(t.acessos_quantidade==14 && m && m<=64 && nit && it+nit<=m*QH_ITENS,
        "QSA_PREPARAR W8A16 exige 14 acessos, M 1-64 e itens dentro de M*33");
    exigir(parametro_host(g,t,Parametro::ROPE_DESLOCAMENTO)<=1,
        "QSA_PREPARAR W8A16: ROPE_DESLOCAMENTO 0 (alvo) ou 1 (draft do MTP)");
    const uint64_t r0=it/QH_ITENS,q=(it+nit-1)/QH_ITENS-r0+1;
    exigir(a[8].buffer<v.size(),"QSA_PREPARAR W8A16: cache K fora dos bindings");
    const uint64_t pag=v[a[8].buffer].elementos/QH_PAG_KV;
    exigir(pag>0,"QSA_PREPARAR W8A16: cache K sem pagina");
    span(v,a[0],LER,F32,0,m*QH_LINHAS_ENTRADA,m*QH_LINHAS_ENTRADA,"QSA_PREPARAR W8A16: entrada F32 [M][13952]");
    span(v,a[1],LER,F32,0,QH_DIM,QH_DIM,"QSA_PREPARAR W8A16: q_norm F32 [256]");
    span(v,a[2],LER,F32,0,QH_DIM,QH_DIM,"QSA_PREPARAR W8A16: k_norm F32 [256]");
    span(v,a[3],LER,F32,0,QH_DIM_IDX,QH_DIM_IDX,"QSA_PREPARAR W8A16: iq_norm F32 [128]");
    span(v,a[4],LER,F32,0,QH_DIM_IDX,QH_DIM_IDX,"QSA_PREPARAR W8A16: ik_norm F32 [128]");
    span(v,a[5],LER,F32,0,QH_ROTARY/2,QH_ROTARY/2,"QSA_PREPARAR W8A16: frequencias F32 [32]");
    span(v,a[6],LER,I32,0,m,m,"QSA_PREPARAR W8A16: comprimentos I32 [M]");
    inteiro(v,a[7],LER,I32,"QSA_PREPARAR W8A16: tabela I32 inteira");
    span(v,a[8],LER_GRAVAR,BF16,0,pag*QH_PAG_KV,pag*QH_PAG_KV,"QSA_PREPARAR W8A16: cache K BF16 inteiro");
    span(v,a[9],LER_GRAVAR,BF16,0,pag*QH_PAG_KV,pag*QH_PAG_KV,"QSA_PREPARAR W8A16: cache V BF16 inteiro");
    {
        exigir(a[10].buffer<v.size(),"QSA_PREPARAR W8A16: cache raw fora dos bindings");
        const auto& bRaw=v[a[10].buffer];
        const uint64_t iRaw=inicio_acesso_hc(a[10]),qRaw=quantidade_acesso_hc(a[10]);
        exigir(a[10].modo==LER_GRAVAR && bRaw.dtype==BF16 && bRaw.endereco && !bRaw.imutavel &&
               iRaw==0 && qRaw==pag*QH_PAG_RAW &&
               (bRaw.elementos==pag*QH_PAG_RAW || bRaw.elementos==QH_ANEL_RAW_ELEMENTOS),
               "QSA_PREPARAR W8A16: cache raw BF16 inteiro ou anel 128 tokens");
    }
    span(v,a[11],LER_GRAVAR,BF16,0,pag*QH_PAG_COMP,pag*QH_PAG_COMP,"QSA_PREPARAR W8A16: comprimidas BF16 inteiras");
    span(v,a[12],GRAVAR,BF16,r0*QH_Q,q*QH_Q,m*QH_Q,"QSA_PREPARAR W8A16: Q BF16 das linhas r0..r1");
    span(v,a[13],GRAVAR,F32,r0*QH_IQ,q*QH_IQ,m*QH_IQ,"QSA_PREPARAR W8A16: IQ F32 das linhas r0..r1");
    for(uint32_t i=8;i<12;++i) {p.estados.push_back(a[i].buffer);membro(p,g,t,a[i],it,it+nit,m*QH_ITENS);}
    membro(p,g,t,a[12],it,it+nit,m*QH_ITENS);
    membro(p,g,t,a[13],it,it+nit,m*QH_ITENS);
}

/**
 * Contrato da pontuação do indexer (QSA_PONTUAR, CORPO 37).
 *
 * @param g grafo @param v bindings @param t tarefa (requisicao = linha; inicio/quantidade = grupos) @param a acessos
 * @param p papel
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_pontuar
 * @llmdoc Lê as comprimidas (estado da preparação). Parâmetros M, GRUPOS ≤ QH_GRUPOS_MAX (65536), TAMANHO.
 */
inline void qsa_pontuar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=parametro_host(g,t,Parametro::M),G=parametro_host(g,t,Parametro::GRUPOS),ini=t.inicio,q=t.quantidade;
    exigir(t.acessos_quantidade==5 && m && m<=64 && t.requisicao>=0 && uint64_t(t.requisicao)<m && G && G<=QH_GRUPOS_MAX &&
        q && ini+q<=G,"QSA_PONTUAR W8A16 exige 5 acessos, linha < M, GRUPOS 1-65536 e grupos dentro de G");
    const uint64_t r=uint64_t(t.requisicao);
    span(v,a[0],LER,F32,0,m*QH_IQ,m*QH_IQ,"QSA_PONTUAR W8A16: IQ F32 [M][512] inteiro");
    inteiro(v,a[1],LER,BF16,"QSA_PONTUAR W8A16: comprimidas BF16 inteiras");
    span(v,a[2],LER,I32,0,m,m,"QSA_PONTUAR W8A16: comprimentos I32 [M]");
    inteiro(v,a[3],LER,I32,"QSA_PONTUAR W8A16: tabela I32 inteira");
    span(v,a[4],GRAVAR,F32,r*G+ini,q,m*G,"QSA_PONTUAR W8A16: escores F32 (r*G + inicio, q) de [M][G]");
    p.estados.push_back(a[1].buffer);
}

/**
 * Contrato da seleção do indexer (QSA_SELECIONAR, CORPO 37).
 *
 * @param g grafo @param v bindings @param t tarefa (inicio = linha, quantidade 1) @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_selecionar
 */
inline void qsa_selecionar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),G=parametro_host(g,t,Parametro::GRUPOS),r=t.inicio;
    exigir(t.acessos_quantidade==4 && m && m<=64 && r<m && t.quantidade==1 && G && G<=QH_GRUPOS_MAX,
        "QSA_SELECIONAR W8A16 exige 4 acessos, inicio = linha < M, quantidade 1 e GRUPOS 1-65536");
    span(v,a[0],LER,F32,r*G,G,m*G,"QSA_SELECIONAR W8A16: escores F32 (r*G, G)");
    span(v,a[1],LER,I32,0,m,m,"QSA_SELECIONAR W8A16: comprimentos I32 [M]");
    span(v,a[2],GRAVAR,I32,r*QH_TOKENS_MAX,QH_TOKENS_MAX,m*QH_TOKENS_MAX,"QSA_SELECIONAR W8A16: ids I32 (r*2051, 2051)");
    span(v,a[3],GRAVAR,I32,r,1,m,"QSA_SELECIONAR W8A16: contagem I32 (r, 1)");
}

/**
 * Contrato da atenção parcial em bloco de linhas (QSA_ATENDER, CORPO 37).
 *
 * @param g grafo @param v bindings @param t tarefa (cabeca = KV; inicio/quantidade = linhas; K_INICIO/K_QUANTIDADE =
 *   partes) @param a acessos @param p papel
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_atender; tp diferente do da primitiva para o M
 * @llmdoc Os parciais O e ml são declarados inteiros (gravar) e cada tarefa grava só o retângulo (cabeça, partes
 *   [K_INICIO, +K_QUANTIDADE), linhas [inicio, +quantidade)): grupo cooperativo com o item (cabeça, parte, linha)
 *   linearizado como (cabeça·P + parte)·M + linha, uma faixa por parte; o total 2·P·M obriga as tarefas a cobrir
 *   todas as partes de cada (linha, cabeça). Lê os caches K/V (estado da preparação). O tp (QSA_BLOCK_N) tem de ser
 *   o da primitiva: 2 com M ≤ 4, 4 com M ≤ 16, 8 com M ≤ 32, 16 acima.
 */
inline void qsa_atender(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t m=parametro_host(g,t,Parametro::M),P=parametro_host(g,t,Parametro::PARTES),
        tp=parametro_host(g,t,Parametro::QSA_BLOCK_N),p0=parametro_host(g,t,Parametro::K_INICIO),
        np=parametro_host(g,t,Parametro::K_QUANTIDADE),ini=t.inicio,q=t.quantidade;
    const uint64_t O=QH_Q_POR_KV*QH_DIM;
    exigir(t.acessos_quantidade==8 && m && m<=64 && q && ini+q<=m && t.cabeca>=0 && uint64_t(t.cabeca)<QH_CAB_KV && P &&
        P<=256 && tp && P*tp*QH_TILE>=QH_TOKENS_MAX && np && p0+np<=P,
        "QSA_ATENDER W8A16 exige 8 acessos, linhas dentro de M, cabeca KV < 2, P <= 256 com P*tp*16 >= 2051 e partes dentro de P");
    exigir(tp==(m<=4 ? 2u : m<=16 ? 4u : m<=32 ? 8u : 16u),"QSA_ATENDER W8A16: QSA_BLOCK_N tem de ser o da primitiva para o M");
    span(v,a[0],LER,BF16,0,m*QH_Q,m*QH_Q,"QSA_ATENDER W8A16: Q BF16 [M][6144] inteiro");
    inteiro(v,a[1],LER,BF16,"QSA_ATENDER W8A16: cache K inteiro");
    inteiro(v,a[2],LER,BF16,"QSA_ATENDER W8A16: cache V inteiro");
    exigir(v[a[1].buffer].elementos==v[a[2].buffer].elementos,"QSA_ATENDER W8A16: caches K e V do mesmo tamanho");
    inteiro(v,a[3],LER,I32,"QSA_ATENDER W8A16: tabela I32 inteira");
    span(v,a[4],LER,I32,0,m*QH_TOKENS_MAX,m*QH_TOKENS_MAX,"QSA_ATENDER W8A16: ids I32 [M][2051]");
    span(v,a[5],LER,I32,0,m,m,"QSA_ATENDER W8A16: contagem I32 [M]");
    span(v,a[6],GRAVAR,F32,0,m*QH_CAB_KV*P*O,m*QH_CAB_KV*P*O,"QSA_ATENDER W8A16: parciais O F32 inteiros");
    span(v,a[7],GRAVAR,F32,0,m*QH_CAB_KV*P*QH_Q_POR_KV*2,m*QH_CAB_KV*P*QH_Q_POR_KV*2,
        "QSA_ATENDER W8A16: maximos/denominadores F32 inteiros");
    p.estados.insert(p.estados.end(),{a[1].buffer,a[2].buffer});
    // Itens: (cabeça, parte, linha) linearizados como (cabeça·P + parte)·M + linha. A tarefa cobre o retângulo
    // partes [p0, p0+np) × linhas [ini, ini+q); registra-se uma faixa por parte (a admissão confere a disjunção).
    for(uint64_t pp=p0;pp<p0+np;++pp) {
        const uint64_t base=(uint64_t(t.cabeca)*P+pp)*m;
        for(uint32_t i: {6u,7u})
            p.grupos.push_back({t.id,a[i].buffer,(uint64_t(t.opcode)<<8)|QH_CORPO_QSA,base+ini,base+ini+q,QH_CAB_KV*P*m});
    }
}

/**
 * Contrato da combinação das parciais com o gate (SOMAR_PARCIAIS, CORPO 37).
 *
 * @param g grafo @param v bindings @param t tarefa (pares i = linha·24 + cabeça Q) @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_combinar
 */
inline void qsa_combinar(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),P=parametro_host(g,t,Parametro::PARTES),
        tp=parametro_host(g,t,Parametro::QSA_BLOCK_N),ini=t.inicio,q=t.quantidade,O=QH_Q_POR_KV*QH_DIM;
    exigir(t.acessos_quantidade==5 && m && m<=64 && P && P<=256 && tp && P*tp*QH_TILE>=QH_TOKENS_MAX && q &&
        ini+q<=m*QH_CAB_Q,"SOMAR_PARCIAIS W8A16 exige 5 acessos, P <= 256 com P*tp*16 >= 2051 e pares dentro de M*24");
    span(v,a[0],LER,F32,0,m*QH_CAB_KV*P*O,m*QH_CAB_KV*P*O,"SOMAR_PARCIAIS W8A16: parciais O F32 inteiros");
    span(v,a[1],LER,F32,0,m*QH_CAB_KV*P*QH_Q_POR_KV*2,m*QH_CAB_KV*P*QH_Q_POR_KV*2,"SOMAR_PARCIAIS W8A16: ml F32 inteiros");
    span(v,a[2],LER,I32,0,m,m,"SOMAR_PARCIAIS W8A16: contagem I32 [M]");
    span(v,a[3],LER,F32,0,m*QH_LINHAS_ENTRADA,m*QH_LINHAS_ENTRADA,"SOMAR_PARCIAIS W8A16: entrada F32 (gate) inteira");
    span(v,a[4],GRAVAR,BF16,ini*QH_DIM,q*QH_DIM,m*QH_Q,"SOMAR_PARCIAIS W8A16: y BF16 (inicio*256, q*256) de [M][6144]");
}

/**
 * Contrato das normas HC da F3 (NORMA CORPO 1 com resíduo F32): norma (3 acessos) ou combine + norma (6).
 *
 * @param g grafo @param v bindings @param t tarefa (pares i = linha·4 + ramo) @param a acessos
 * @return void
 * @throws std::runtime_error qualquer campo fora de qh_contrato_hc_norma
 */
inline void hc_norma(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    const uint64_t m=parametro_host(g,t,Parametro::M),ini=t.inicio,q=t.quantidade,H=QH_HIDDEN,R=m*QH_RESIDUO;
    exigir(t.opcode==uint32_t(Opcode::NORMA) && m && m<=64 && q && ini+q<=m*QH_HC,
        "Norma HC W8A16 exige M 1-64 e pares (linha*4 + ramo) dentro de M*4");
    span(v,a[0],LER,F32,ini*H,q*H,R,"Norma HC W8A16: residuo F32 (inicio*2560, q*2560) de [M][10240]");
    if(t.acessos_quantidade==3) {
        span(v,a[1],LER,F32,0,QH_RESIDUO,QH_RESIDUO,"Norma HC W8A16: peso da norma F32 [10240]");
        span(v,a[2],GRAVAR,BF16,ini*H,q*H,R,"Norma HC W8A16: normado BF16 (span) de [M][10240]");
        return;
    }
    exigir(t.acessos_quantidade==6,"Norma HC W8A16 exige 3 ou 6 acessos");
    span(v,a[1],LER,F32,0,m*H,m*H,"Combine HC W8A16: saida do bloco F32 [M][2560] inteira");
    span(v,a[2],LER,F32,0,m*QH_HC,m*QH_HC,"Combine HC W8A16: inject F32 [M][4] inteiro");
    span(v,a[3],GRAVAR,F32,ini*H,q*H,R,"Combine HC W8A16: residuo novo F32 (span)");
    exigir(a[3].buffer!=a[0].buffer,"Combine HC W8A16: residuo novo noutro buffer");
    span(v,a[4],LER,F32,0,QH_RESIDUO,QH_RESIDUO,"Combine HC W8A16: peso da norma F32 [10240]");
    span(v,a[5],GRAVAR,BF16,ini*H,q*H,R,"Combine HC W8A16: normado BF16 (span)");
}

/**
 * Contrato das tarefas QSA da F3 (CORPO 37), pelo opcode.
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos @param p papel
 * @return void
 * @throws std::runtime_error opcode sem contrato no CORPO 37 ou contrato divergente
 * @llmdoc Espelho de qsahc_qsa_validar: GEMM (entrada ou o_proj), QSA_PREPARAR, QSA_PONTUAR, QSA_SELECIONAR,
 *   QSA_ATENDER e SOMAR_PARCIAIS.
 */
inline void qsa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    switch(static_cast<Opcode>(t.opcode)) {
    case Opcode::GEMM: {
        const Gemv cls=gemv_classe(parametro_host(g,t,Parametro::N),parametro_host(g,t,Parametro::K));
        exigir(cls==Gemv::QSA_ENTRADA || cls==Gemv::QSA_SAIDA,"GEMM QSA W8A16 (CORPO 37) exige 13952x2560 ou 2560x6144");
        gemv(g,v,t,a,cls);
        return;
    }
    case Opcode::QSA_PREPARAR: qsa_preparar(g,v,t,a,p); return;
    case Opcode::QSA_PONTUAR: qsa_pontuar(g,v,t,a,p); return;
    case Opcode::QSA_SELECIONAR: qsa_selecionar(g,v,t,a); return;
    case Opcode::QSA_ATENDER: qsa_atender(g,v,t,a,p); return;
    case Opcode::SOMAR_PARCIAIS: qsa_combinar(g,v,t,a); return;
    default: exigir(false,"QSA W8A16 (CORPO 37) sem contrato para o opcode");
    }
}

/**
 * Contrato das tarefas HC da F3 (hc_forma verdadeira).
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos
 * @return void
 * @throws std::runtime_error forma (N, K) fora dos dois down e do up ou contrato divergente
 * @llmdoc Espelho de qsahc_hc_validar.
 */
inline void hc(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a) {
    if(t.opcode==uint32_t(Opcode::GEMM)) {
        const Gemv cls=gemv_classe(parametro_host(g,t,Parametro::N),parametro_host(g,t,Parametro::K));
        exigir(cls==Gemv::HC_BAIXO || cls==Gemv::HC_FINAL || cls==Gemv::HC_CIMA,
            "GEMM HC W8A16 (CORPO 2) exige 324x10240, 320x10240 ou 10240x320");
        gemv(g,v,t,a,cls);
        return;
    }
    hc_norma(g,v,t,a);
}

/**
 * Índice dos grupos cooperativos conferidos por conferir_grupos.
 *
 * @llmdoc indice: ((tarefa << 32) | buffer, grupo), ordenado para busca binária; grupo = índice do
 *   (chave, buffer, instancia).
 */
struct Grupos {
    std::vector<std::pair<uint64_t,uint64_t>> indice;  // ((tarefa << 32) | buffer, grupo)
    /**
     * Grupo do par (tarefa, buffer).
     *
     * @param tarefa id da tarefa @param buffer buffer
     * @return uint64_t índice do grupo, ou UINT64_MAX se o par não é membro
     */
    uint64_t de(uint32_t tarefa,uint32_t buffer) const {
        const uint64_t k=(uint64_t(tarefa)<<32)|buffer;
        auto it=std::lower_bound(indice.begin(),indice.end(),std::make_pair(k,uint64_t(0)));
        return it!=indice.end() && it->first==k ? it->second : UINT64_MAX;
    }
};
/**
 * Deriva a instância de cada membro: o nível pela dependência direta entre membros da mesma (chave, buffer).
 *
 * @param g grafo (dependências diretas das tarefas)
 * @param membros membros de todos os grupos da lista, reordenados aqui por (buffer, chave, tarefa)
 * @return void (preenche MembroGrupo::instancia)
 * @llmdoc instancia = 0 sem dependência direta de outro membro da mesma (chave, buffer); senão 1 + a maior
 *   instância dos membros de que a tarefa depende diretamente. Membros da mesma instância não dependem diretamente
 *   uns dos outros, então só os itens disjuntos os separam no device; membros de instâncias distintas são versões
 *   ordenadas pela aresta direta (as passadas do draft a16 sobre o KV do MTP e o TRAB do roteador, STUBS §9.draft).
 *   É a partição de grafo.descritores.MembroGrupo.instancia (grafo.validacao._grupos confere a igualdade). Um membro
 *   ordenado só por caminho indireto fica na instância do anterior e a sobreposição é recusada (conservador).
 */
inline void derivar_instancias(const GrafoHost& g,std::vector<MembroGrupo>& membros) {
    std::sort(membros.begin(),membros.end(),[](const MembroGrupo& x,const MembroGrupo& y){
        if(x.buffer!=y.buffer)return x.buffer<y.buffer;
        if(x.chave!=y.chave)return x.chave<y.chave;
        return x.tarefa<y.tarefa;});
    for(size_t i=0;i<membros.size();) {
        size_t j=i;
        while(j<membros.size() && membros[j].buffer==membros[i].buffer && membros[j].chave==membros[i].chave)++j;
        for(size_t k=i;k<j;++k) {
            exigir(membros[k].tarefa<g.tarefas.size(),"Membro de grupo cooperativo W8A16 fora da lista de tarefas");
            const auto& t=g.tarefas[membros[k].tarefa];
            uint64_t nivel=0;
            for(uint32_t d=0;d<t.deps_quantidade;++d) {
                const uint32_t dep=g.deps[t.deps_inicio+d];
                auto it=std::lower_bound(membros.begin()+i,membros.begin()+k,dep,
                    [](const MembroGrupo& m,uint32_t x){return m.tarefa<x;});
                if(it!=membros.begin()+k && it->tarefa==dep)nivel=std::max(nivel,it->instancia+1);
            }
            membros[k].instancia=nivel;
        }
        i=j;
    }
}

/**
 * Confere os grupos cooperativos da lista: em cada (chave, buffer, instancia), as faixas de itens dos membros são
 * disjuntas e cobrem [0, total) exatamente, e todos os membros concordam no total.
 *
 * @param g grafo (dependências diretas, para derivar_instancias)
 * @param membros membros de todos os grupos da lista
 * @return Grupos: (tarefa, buffer) → índice do grupo (chave, buffer, instancia)
 * @throws std::runtime_error itens sobrepostos na mesma instância (como um TAB compartilhado entre camadas sem aresta
 *   direta entre elas), lacuna (item sem tarefa) ou tarefa em dois grupos do mesmo buffer
 * @llmdoc A admissão usa o índice para isentar a sobreposição de spans só entre membros do mesmo grupo; membros de
 *   instâncias distintas seguem a regra comum (estado: aresta direta em todo conflito; ativação: writer único). O
 *   device não tem a noção de grupo (só os predicados por tarefa, que fixam os itens gravados em
 *   inicio/quantidade): a separação é segura porque a aresta direta que define a instância ordena as versões.
 */
inline Grupos conferir_grupos(const GrafoHost& g,std::vector<MembroGrupo> membros) {
    derivar_instancias(g,membros);
    std::sort(membros.begin(),membros.end(),[](const MembroGrupo& x,const MembroGrupo& y){
        if(x.buffer!=y.buffer)return x.buffer<y.buffer;
        if(x.chave!=y.chave)return x.chave<y.chave;
        if(x.instancia!=y.instancia)return x.instancia<y.instancia;
        return x.item_ini<y.item_ini;});
    Grupos r;
    uint64_t id=0;
    for(size_t i=0;i<membros.size();) {
        size_t j=i;uint64_t cursor=0;
        for(;j<membros.size() && membros[j].buffer==membros[i].buffer && membros[j].chave==membros[i].chave &&
                membros[j].instancia==membros[i].instancia;++j) {
            const auto& x=membros[j];
            exigir(x.total==membros[i].total,"Grupo cooperativo W8A16 com totais divergentes");
            exigir(x.item_ini==cursor,x.item_ini<cursor ?
                "Grupo cooperativo W8A16 com itens sobrepostos (buffer de grupo compartilhado sem dependencia direta?)" :
                "Grupo cooperativo W8A16 com lacuna de itens");
            exigir(x.item_fim>x.item_ini,"Grupo cooperativo W8A16 com faixa vazia");
            cursor=x.item_fim;
            r.indice.push_back({(uint64_t(x.tarefa)<<32)|x.buffer,id});
        }
        exigir(cursor==membros[i].total,"Grupo cooperativo W8A16 nao cobre todos os itens");
        ++id;i=j;
    }
    std::sort(r.indice.begin(),r.indice.end());
    r.indice.erase(std::unique(r.indice.begin(),r.indice.end()),r.indice.end());
    for(size_t k=1;k<r.indice.size();++k)
        exigir(r.indice[k].first!=r.indice[k-1].first,"Tarefa W8A16 em dois grupos cooperativos do mesmo buffer");
    return r;
}

/**
 * Contrato W8A16 da tarefa, se ela tiver uma forma nova; devolve se tratou.
 *
 * @param g grafo @param v bindings @param t tarefa @param a acessos @param p papel (estados e grupos)
 * @return bool true = forma W8A16 (contrato aplicado); false = outra forma, segue o contrato antigo da faixa
 * @throws std::runtime_error forma W8A16 com contrato divergente
 * @llmdoc Ordem do device: recorrência e densa W8A16 antes dos corpos GDN; MoE W8A16 (43/45 com escala F32) antes da
 *   W4A16 e as duas antes do U5; CORPO 37 na faixa QSA; HC W8A16 antes do HC BF16.
 */
inline bool tarefa(const GrafoHost& g,const std::vector<VinculoGPU>& v,const TarefaGPU& t,const AcessoGPU* a,Papel& p) {
    const uint64_t corpo=parametro_host(g,t,Parametro::CORPO);
    if(corpo==4 && gdn_densa_forma(g,v,t,a)) {gdn_densa(g,v,t,a);return true;}
    if(const uint32_t c=gdn_rec_forma(g,t)) {gdn_rec(g,v,t,a,c,p);return true;}
    if(corpo>=40 && corpo<60 && moe_w8_forma(v,t,a,corpo)) {moe_w8(g,v,t,a,corpo,p);return true;}
    if(corpo>=40 && corpo<60 && moe_forma(g,v,t,a,corpo)) {moe(g,v,t,a,corpo,p);return true;}
    if(corpo==QH_CORPO_QSA) {qsa(g,v,t,a,p);return true;}
    if((corpo==1 || corpo==2) && hc_forma(g,v,t,a)) {hc(g,v,t,a);return true;}
    return false;
}

}  // namespace contratos_w8a16
