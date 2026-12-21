// PORTE-395 INTEG (gfx1151): corpos W8A16 da saída no kernel persistente, ligados às primitivas da F3-saída
// (f3_saida/w8a16_device.h), sem mudar a conta delas.
//
// Responsabilidades:
// - CORPO 61 GEMM na faixa P4 (40 x 832 + 280 x 768 colunas, faixas_p4.h): lm_head INT8 por canal [V][K] com escala
//   FP32 por linha, M = 1, 2 ou 4 linhas de ativação (decode e MTP) por VALU (unidade_int8 + reduzir_borboleta da F3, as
//   mesmas unidades de 2 linhas do cabeca_int8_topk), argmax da faixa fundido e logits publicados em BF16 RNE (serve) ou F32 (conferência do KLD, pelo dtype do
//   binding de logits); o prefill
//   em blocos chama a mesma tarefa com M = 1 apontando a última linha do bloco (a0 com início r0·K); a cabeça podada
//   do draft (CABECA-PODADA-DRAFT) usa o mesmo corpo com M = 1 numa cópia compacta de N linhas (N da tabela
//   u6_podada_partes, faixas 448/384 de u6_podada_faixa) e um 7º acesso, o mapa I32 local -> ID original (crescente
//   dentro de cada faixa) aplicado ao índice parcial;
// - CORPO 63 ARGMAX final do P4 em wave32 (as 4 waves do CTA de 128, redução entre lanes por __shfl_down de largura
//   32 e entre waves pela LDS FOLHA);
// - CORPO 68 GEMM do FC do MTP (2560 x 2560) INT8 por canal: grupos de até 4 linhas de ativação pela mesma unidade
//   INT8, publicação BF16 RNE ou F32 pelo dtype do binding de saída (F32 = regime a16 do draft, §9.draft).
//
// Contrato numérico (o da F3-saída): peso INT8 -> F16 exato, ativação BF16 -> F16 na LDS, v_dot2_f32_f16 com
// acumulador FP32 e a escala da linha depois do produto escalar. O argmax usa a chave u6_chave do valor FP32 (antes
// do RNE), como o cabeca_int8_topk; o (valor, id) da faixa é o FP32 do vencedor, e o ARGMAX final pela ordem total
// u6_melhor dá o mesmo id da primitiva isolada.
//
// Leiaute do peso INT8: o ABI não tem dtype I8; o binding do peso usa TipoDado::FP8 só como largura de 1 byte (o
// mesmo uso da CABECA-PODA, MAPA §0). A escala é um binding F32 [N] readonly à parte.
//
// LDS: as M linhas de ativação F16 (5.120 B cada) ficam 3 na arena LDS-UNICA (mk_lds_compart, 18.432 B) e a 4ª na
// FOLHA (7.320 B); o rascunho da redução do argmax vem depois dela na FOLHA. Nada novo na união: o core continua com
// a LDS de antes.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por saida_composta.h depois das faixas P4 e do argmax_chave.h, dentro de megakernel::operadores;
//   as primitivas (::f3s) entram no topo do persistente.hip, fora de namespace. O lm_head em lote real (M = 8, 12 ou
//   16 e forma por vagas, B7.2) e a cabeça podada do draft em lote real (M = 3 e forma por vagas, B7.4) são
//   propriedades do modelo (propriedades_modelo::LOTE_REAL_LMHEAD e LOTE_REAL_DRAFT, ligadas no Qwen3.8-Flash-Next e
//   desligadas no Qwen4-35B-A3B): os corpos ficam declarados como templates sem condicional e o reconhecimento das
//   formas, os contratos e o despacho testam a propriedade com `if constexpr`. Só o persistente inclui este arquivo.
#pragma once
// Já incluído no escopo global pelo persistente.hip antes deste arquivo (que entra dentro de megakernel::operadores):
// aqui o #pragma once o torna nulo, e os usos vão qualificados por ::propriedades_modelo.
#include "modelos/propriedades_modelo.h"
constexpr uint32_t U6W_K=uint32_t(U6_HIDDEN),U6W_LINHA_LDS=U6W_K*2,U6W_RED_DESL=U6W_LINHA_LDS;
static_assert(3*U6W_LINHA_LDS<=MK_LDS_COMPART_BYTES && U6W_RED_DESL+128*12<=LDS_FOLHA_BYTES,
              "W8A16: 3 rows in the arena, the 4th and the reduction scratch in FOLHA");

/**
 * Número de faixas da base comum imutável da cabeça podada de N colunas, derivado sem literais novos.
 *
 * @param n colunas da cabeça podada (forma admitida por u6_podada_partes)
 * @return uint64_t faixas pertencentes à base comum (ex.: 160 para 69760 e 65536; 80 para 36992 e 32768)
 * @llmdoc B7.4: toda forma podada tem base comum múltipla de MK_ALVO_GRID_BASE (40) faixas e eventual cauda privada
 *   menor que MK_ALVO_GRID_BASE (11 faixas estreitas = 4224 linhas). Só é chamada quando
 *   propriedades_modelo::LOTE_REAL_DRAFT vale.
 */
constexpr uint64_t u6w_podada_faixas_comuns(uint64_t n) {
    return (u6_podada_partes(n) / uint64_t(MK_ALVO_GRID_BASE)) * uint64_t(MK_ALVO_GRID_BASE);
}

/**
 * Ponteiros de LDS das M linhas de ativação F16 (par F16 por palavra).
 *
 * @param xs saída: linha m (m < 3 na arena LDS-UNICA, m = 3 no início da FOLHA)
 * @return void
 * @llmdoc Endereços fixos de __shared__: o compilador mantém as leituras em ds_load.
 */
template<int M>
__device__ __forceinline__ void u6w_linhas_lds(uint32_t* (&xs)[M]) {
    static_assert(M>=1 && M<=4,"W8A16: up to 4 activation rows in LDS");
    #pragma unroll
    for(int m=0;m<M;++m)
        xs[m]=m<3 ? reinterpret_cast<uint32_t*>(mk_lds_compart)+m*(U6W_K/2) : reinterpret_cast<uint32_t*>(lds_folha());
}

/**
 * Partes da forma por vagas do CORPO 61 W8A16 (B7.2 lm_head M=4 por vaga; B7.4 cabeça podada M=1 por vaga).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t número de vagas V (2, 3 ou 4) quando a tarefa é forma por vagas; 0 nas tarefas B1 comuns
 * @llmdoc Na forma por vagas os acessos são V blocos B1 consecutivos (15 acessos/vaga no lm_head M=4; 7 acessos/vaga
 *   na cabeça podada M=1), compartilhando peso, escala (e mapa na podada) com zero mudança de TSV nem buffer extra.
 *   A forma do lm_head só é reconhecida com propriedades_modelo::LOTE_REAL_LMHEAD e a da podada só com
 *   LOTE_REAL_DRAFT (as duas ligadas no Qwen3.8-Flash-Next); no Qwen4 devolve sempre 0.
 */
__device__ inline uint32_t head_faixa_w8a16_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::GEMM))return 0u;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N);
    const bool podada=u6_podada_partes(n)!=0;
    if constexpr(::propriedades_modelo::LOTE_REAL_LMHEAD) {
        if(!podada && m==4u && (t.acessos_quantidade==30u || t.acessos_quantidade==45u || t.acessos_quantidade==60u))
            return t.acessos_quantidade/15u;
    }
    if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
        if(podada && m==1u && (t.acessos_quantidade==14u || t.acessos_quantidade==21u || t.acessos_quantidade==28u))
            return t.acessos_quantidade/7u;
    }
    return 0u;
}

/**
 * Contrato de um bloco B1 de acessos do CORPO 61 GEMM na faixa P4 com lm_head INT8 por canal (ou cabeça podada).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio/quantidade = faixa P4 ou faixa da cabeça podada)
 * @param a início do bloco de acessos da vaga
 * @param nacessos quantidade de acessos deste bloco (3 + 3M + podada)
 * @return bool forma e bindings conferem
 * @llmdoc Compartilhado entre a tarefa B1 única e cada vaga da forma por vagas (head_faixa_w8a16_partes). Com
 *   propriedades_modelo::LOTE_REAL_LMHEAD ou LOTE_REAL_DRAFT (Qwen3.8-Flash-Next) admite também M = 8, 12 ou 16 no
 *   lm_head e M até 4 na base comum da cabeça podada; sem as duas (Qwen4) só M = 1, 2 ou 4, e a podada só com M = 1.
 */
__device__ bool contrato_head_faixa_w8a16_bloco(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* a,
                                                uint32_t nacessos) {
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    const bool podada=u6_podada_partes(n)!=0;
    uint64_t faixa=0;
    if constexpr(::propriedades_modelo::LOTE_REAL_LMHEAD || ::propriedades_modelo::LOTE_REAL_DRAFT) {
        const bool m_base=(m==1 || m==2 || m==4);
        const bool m_lmhead_lote=::propriedades_modelo::LOTE_REAL_LMHEAD && !podada && (m==8 || m==12 || m==16);
        const bool m_podada_lote=::propriedades_modelo::LOTE_REAL_DRAFT && podada && (m>=1 && m<=4);
        const bool m_ok=podada ? (m==1 || m_podada_lote) : (m_base || m_lmhead_lote);
        if(t.opcode!=uint32_t(Opcode::GEMM) || (n!=U6_VOCAB && !podada) || k!=U6_HIDDEN || !m_ok ||
           parametro(c,t,Parametro::FP8) || gemm_expert(c,t) ||
           !(podada ? u6_podada_faixa(n,t.inicio,t.quantidade,faixa) : u6_p4_faixa(t.inicio,t.quantidade,faixa)) ||
           nacessos!=3+3*m+(podada ? 1 : 0) || blockDim.x!=128)return false;
        if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
            if(podada && m>1 && faixa>=u6w_podada_faixas_comuns(n))return false;
        }
    } else {
        if(t.opcode!=uint32_t(Opcode::GEMM) || (n!=U6_VOCAB && !podada) || k!=U6_HIDDEN || (m!=1 && m!=2 && m!=4) ||
           (podada && m!=1) || parametro(c,t,Parametro::FP8) || gemm_expert(c,t) ||
           !(podada ? u6_podada_faixa(n,t.inicio,t.quantidade,faixa) : u6_p4_faixa(t.inicio,t.quantidade,faixa)) ||
           nacessos!=3+3*m+(podada ? 1 : 0) || blockDim.x!=128)return false;
    }
    const uint64_t L=t.quantidade,P=podada ? u6_podada_partes(n) : U6_P4_PARTES;
    if(podada) {
        const auto& mp=a[3+3*m];
        if(mp.buffer>=c.nbuffers || !gdn_span(c,mp,1,TipoDado::I32,n) || inicio(mp) ||
           c.vinculos[mp.buffer].elementos!=n || c.vinculos[mp.buffer].imutavel!=1)return false;
        for(uint32_t i=0;i<uint32_t(3+3*m);++i)if(a[i].buffer==mp.buffer)return false;
    }
    if(a[3].buffer>=c.nbuffers)return false;
    const uint32_t dty=c.vinculos[a[3].buffer].dtype;
    if(dty!=uint32_t(TipoDado::BF16) && dty!=uint32_t(TipoDado::F32))return false;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0])%k ||
       !gdn_span(c,a[1],1,TipoDado::FP8,L*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k ||
       (c.vinculos[a[1].buffer].endereco&15u) ||
       !gdn_span(c,a[2],1,TipoDado::F32,L) || inicio(a[2])!=t.inicio ||
       c.vinculos[a[2].buffer].imutavel!=1 || c.vinculos[a[2].buffer].elementos!=n)return false;
    // Sem LOTE_REAL_DRAFT o operador condicional reduz-se à constante false (o ramo morto não é emitido).
    const bool parciais_por_vaga=::propriedades_modelo::LOTE_REAL_DRAFT ? (podada && m>1 && a[4].buffer!=a[7].buffer)
                                                                         : false;
    for(uint64_t r=0;r<m;++r) {
        const auto* o=a+3+3*r;
        if(o[0].buffer!=a[3].buffer || !gdn_span(c,o[0],2,TipoDado(dty),L) || inicio(o[0])!=r*n+t.inicio)return false;
        if(parciais_por_vaga) {
            if(!gdn_span(c,o[1],2,TipoDado::F32,1) || inicio(o[1])!=faixa || c.vinculos[o[1].buffer].elementos!=P ||
               !gdn_span(c,o[2],2,TipoDado::I64,1) || inicio(o[2])!=faixa || c.vinculos[o[2].buffer].elementos!=P ||
               o[1].buffer==o[2].buffer || o[1].buffer==a[3].buffer || o[2].buffer==a[3].buffer)return false;
            for(uint64_t u=0;u<r;++u) {
                const auto* ou=a+3+3*u;
                if(o[1].buffer==ou[1].buffer || o[2].buffer==ou[2].buffer)return false;
            }
        } else {
            if(o[1].buffer!=a[4].buffer || o[2].buffer!=a[5].buffer ||
               !gdn_span(c,o[1],2,TipoDado::F32,1) || inicio(o[1])!=r*P+faixa ||
               !gdn_span(c,o[2],2,TipoDado::I64,1) || inicio(o[2])!=r*P+faixa)return false;
        }
    }
    const auto y=c.vinculos[a[3].buffer],x=c.vinculos[a[0].buffer],w=c.vinculos[a[1].buffer];
    if(y.elementos!=m*n)return false;
    if(!parciais_por_vaga && (c.vinculos[a[4].buffer].elementos!=m*P || c.vinculos[a[5].buffer].elementos!=m*P))return false;
    const uint32_t ids[6]={a[0].buffer,a[1].buffer,a[2].buffer,a[3].buffer,a[4].buffer,a[5].buffer};
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j)if(ids[i]==ids[j])return false;
    const uint64_t yb=y.elementos*(dty==uint32_t(TipoDado::F32) ? 4 : 2);
    return !(y.endereco<x.endereco+x.elementos*2 && x.endereco<y.endereco+yb) &&
           !(y.endereco<w.endereco+w.elementos && w.endereco<y.endereco+yb);
}

/**
 * Contrato do CORPO 61 GEMM na faixa P4 com lm_head INT8 por canal (B1 ou forma por vagas B7.2/B7.4).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio/quantidade = faixa P4 de colunas do vocabulário ou da cabeça podada)
 * @return bool forma e bindings conferem
 * @llmdoc Aceita a tarefa B1 comum (3 + 3M + podada acessos) e a forma por vagas (V = 2, 3 ou 4 blocos B1 com peso,
 *   escala e, na podada, mapa comuns e saídas disjuntas entre vagas). A forma por vagas só aparece quando a
 *   propriedade do modelo correspondente vale (head_faixa_w8a16_partes); a podada por vagas também exige, com
 *   propriedades_modelo::LOTE_REAL_DRAFT, que a faixa esteja na base comum.
 */
__device__ bool contrato_head_faixa_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t partes=head_faixa_w8a16_partes(c,t);
    if(!partes)return contrato_head_faixa_w8a16_bloco(c,t,a,t.acessos_quantidade);
    const uint64_t n=parametro(c,t,Parametro::N);
    const bool podada=u6_podada_partes(n)!=0;
    const uint32_t bloco=podada ? 7u : 15u;
    if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
        if(podada) {
            uint64_t faixa=0;
            if(!u6_podada_faixa(n,t.inicio,t.quantidade,faixa) || faixa>=u6w_podada_faixas_comuns(n))return false;
        }
    }
    for(uint32_t v=0;v<partes;++v) {
        const auto* av=a+v*bloco;
        if(!contrato_head_faixa_w8a16_bloco(c,t,av,bloco))return false;
        if(v>0u) {
            if(av[1].buffer!=a[1].buffer || av[2].buffer!=a[2].buffer ||
               c.vinculos[av[3].buffer].dtype!=c.vinculos[a[3].buffer].dtype)return false;
            if(podada && av[6].buffer!=a[6].buffer)return false;
            for(uint32_t u=0;u<v;++u) {
                const auto* au=a+u*bloco;
                if(av[3].buffer==au[3].buffer || av[4].buffer==au[4].buffer || av[5].buffer==au[5].buffer)return false;
            }
        }
    }
    return true;
}

/**
 * Faixa P4 do lm_head INT8 para M linhas: logits (BF16 RNE ou F32) e o (valor, id) vencedor da faixa por linha.
 *
 * @tparam S tipo dos logits (uint16_t = BF16 RNE do serve, float = F32 da conferência)
 * @tparam M linhas de ativação
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16)
 * @return void
 * @llmdoc Wave w anda as unidades de 2 linhas u = w, w + 4, ... da faixa (416 ou 384 unidades) com
 *   unidade_int8_linhas<2560, 2, M> e reduzir_borboleta<2M> (as mesmas unidades, linha par, do cabeca_int8_topk:
 *   FP32 bit a bit igual). Redução do argmax: cada lane guarda o melhor (chave, id, valor) da sua linha m; as 128
 *   lanes vão para a FOLHA e a thread m junta as da linha m. Barreira no fim: a LDS fica livre para a próxima tarefa.
 *   Na cabeça podada (7 acessos) o índice parcial gravado é mapa[local]; os logits usam o índice m·V + coluna com V
 *   do alvo, igual à coluna compacta porque o contrato fixa M = 1 (m = 0).
 */
template<class S,int M>
__device__ __noinline__ void executar_head_faixa_w8a16_m(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    // Com LOTE_REAL_DRAFT o passo dos logits é o N da tarefa (a podada em lote real usa M > 1); sem ele, o vocabulário.
    const uint32_t n=::propriedades_modelo::LOTE_REAL_DRAFT ? uint32_t(parametro(c,t,Parametro::N))
                                                            : uint32_t(U6_VOCAB);
    const uint32_t lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint16_t* x=gdn_bf16(c,a[0]);
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    uint32_t* xs[M];
    u6w_linhas_lds<M>(xs);
    ::f3s::carregar_ativacao_linhas<M,U6W_K,16>(x,xs,nullptr,nullptr,nullptr);
    constexpr int V=2*M;
    const int idx=::f3s::indice_borboleta<V>(int(lane));
    const uint32_t r=uint32_t(idx/M),mm=uint32_t(idx-int(r)*M);
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V-1))==0;
    int32_t chave=INT32_MIN;uint32_t indice=UINT32_MAX;float valor=-INFINITY;
    const uint32_t unidades=t.quantidade/2;
    #pragma unroll 1
    for(uint32_t u=onda;u<unidades;u+=blockDim.x/32) {
        const uint32_t base=t.inicio+2*u;
        float acc[V];
        ::f3s::unidade_int8_linhas<U6W_K,2,M>(w+uint64_t(base)*U6W_K,xs,int(lane),acc);
        ::f3s::reduzir_borboleta<V>(acc,int(lane));
        const uint32_t col=base+r;
        const float v=acc[0]*esc[col];
        if(escreve)gdn_densa_publicar(y,uint64_t(mm)*n+col,v);
        const int32_t kv=u6_chave(v);
        if(u6_melhor(kv,col,chave,indice)){chave=kv;indice=col;valor=v;}
    }
    unsigned char* folha=lds_folha();
    int32_t* lc=reinterpret_cast<int32_t*>(folha+U6W_RED_DESL);
    uint32_t* li=reinterpret_cast<uint32_t*>(lc+128);
    float* lv=reinterpret_cast<float*>(li+128);
    lc[threadIdx.x]=chave;li[threadIdx.x]=indice;lv[threadIdx.x]=valor;
    __syncthreads();
    if(threadIdx.x<uint32_t(M)) {
        int32_t bc=INT32_MIN;uint32_t bi=UINT32_MAX;float bv=-INFINITY;
        for(uint32_t i=0;i<blockDim.x;++i) {
            const int ii=::f3s::indice_borboleta<V>(int(i&31u));
            if(uint32_t(ii-(ii/M)*M)!=threadIdx.x)continue;
            if(u6_melhor(lc[i],li[i],bc,bi)){bc=lc[i];bi=li[i];bv=lv[i];}
        }
        const uint32_t row=threadIdx.x;
        saida_float(c,a[4+3*row])[0]=bv;
        // Cabeça podada (contrato: M = 1 e o mapa I32 [N], crescente dentro da faixa, como último acesso): o parcial
        // leva o ID original.
        const bool podada=t.acessos_quantidade==uint32_t(3+3*M+1);
        const int64_t id=podada && bi<c.vinculos[a[3+3*M].buffer].elementos
            ? int64_t(reinterpret_cast<const int32_t*>(c.vinculos[a[3+3*M].buffer].endereco)[bi]) : int64_t(bi);
        reinterpret_cast<int64_t*>(c.vinculos[a[5+3*row].buffer].endereco)[inicio(a[5+3*row])]=id;
    }
    __syncthreads();  // arena e FOLHA livres para a próxima tarefa da CTA
}

/**
 * Faixa da base comum da cabeça podada para M = 3 (J3): carrega as 3 linhas de ativação na arena LDS e reutiliza a
 * unidade INT8 de 4 linhas (xs[3] = xs[0], descartando a 4ª linha), lendo os pesos da base comum 1x.
 *
 * @tparam S tipo dos logits (uint16_t = BF16 RNE, float = F32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16, M = 3, cabeça podada na base comum)
 * @return void
 * @llmdoc B7.4: preserva exatamente a aritmética FP32 por (linha, token) da unidade_int8_linhas e o remapeamento pelo
 *   mapa I32 [N] para os 3 tokens; 0 scratch.
 */
template<class S>
__device__ __noinline__ void executar_head_faixa_w8a16_m3(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(parametro(c,t,Parametro::N));
    const uint32_t lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint16_t* x=gdn_bf16(c,a[0]);
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    uint32_t* xs3[3];
    u6w_linhas_lds<3>(xs3);
    ::f3s::carregar_ativacao_linhas<3,U6W_K,16>(x,xs3,nullptr,nullptr,nullptr);
    const uint32_t* const xs4[4]={xs3[0],xs3[1],xs3[2],xs3[0]};
    constexpr int M_PAD=4,V=2*M_PAD;
    const int idx=::f3s::indice_borboleta<V>(int(lane));
    const uint32_t r=uint32_t(idx/M_PAD),mm=uint32_t(idx-int(r)*M_PAD);
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V-1))==0 && mm<3u;
    int32_t chave=INT32_MIN;uint32_t indice=UINT32_MAX;float valor=-INFINITY;
    const uint32_t unidades=t.quantidade/2;
    #pragma unroll 1
    for(uint32_t u=onda;u<unidades;u+=blockDim.x/32) {
        const uint32_t base=t.inicio+2*u;
        float acc[V];
        ::f3s::unidade_int8_linhas<U6W_K,2,M_PAD>(w+uint64_t(base)*U6W_K,xs4,int(lane),acc);
        ::f3s::reduzir_borboleta<V>(acc,int(lane));
        const uint32_t col=base+r;
        const float v=acc[0]*esc[col];
        if(escreve)gdn_densa_publicar(y,uint64_t(mm)*n+col,v);
        if(mm<3u) {
            const int32_t kv=u6_chave(v);
            if(u6_melhor(kv,col,chave,indice)){chave=kv;indice=col;valor=v;}
        }
    }
    unsigned char* folha=lds_folha();
    int32_t* lc=reinterpret_cast<int32_t*>(folha+U6W_RED_DESL);
    uint32_t* li=reinterpret_cast<uint32_t*>(lc+128);
    float* lv=reinterpret_cast<float*>(li+128);
    lc[threadIdx.x]=chave;li[threadIdx.x]=indice;lv[threadIdx.x]=valor;
    __syncthreads();
    if(threadIdx.x<3u) {
        int32_t bc=INT32_MIN;uint32_t bi=UINT32_MAX;float bv=-INFINITY;
        for(uint32_t i=0;i<blockDim.x;++i) {
            const int ii=::f3s::indice_borboleta<V>(int(i&31u));
            if(uint32_t(ii-(ii/M_PAD)*M_PAD)!=threadIdx.x)continue;
            if(u6_melhor(lc[i],li[i],bc,bi)){bc=lc[i];bi=li[i];bv=lv[i];}
        }
        const uint32_t row=threadIdx.x;
        saida_float(c,a[4+3*row])[0]=bv;
        const bool podada=t.acessos_quantidade==uint32_t(3+3*3+1);
        const int64_t id=podada && bi<c.vinculos[a[3+3*3].buffer].elementos
            ? int64_t(reinterpret_cast<const int32_t*>(c.vinculos[a[3+3*3].buffer].endereco)[bi]) : int64_t(bi);
        reinterpret_cast<int64_t*>(c.vinculos[a[5+3*row].buffer].endereco)[inicio(a[5+3*row])]=id;
    }
    __syncthreads();
}

/**
 * Faixa da base comum da cabeça podada na forma por vagas (V = 2, 3 ou 4 vagas, M = 1 por vaga, bloco de 7 acessos).
 *
 * @tparam S tipo dos logits (uint16_t = BF16 RNE, float = F32)
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16, forma por vagas podada)
 * @return void
 * @llmdoc B7.4 forma por vagas: lê os pesos da base comum da cabeça podada 1x para todas as V vagas com a mesma
 *   unidade_int8_linhas do B1 (δ = 0 bit-a-bit exato), escrevendo logits e parciais diretamente nos buffers privados
 *   de cada vaga sem alterar o manifesto TSV.
 */
template<class S,int V>
__device__ __noinline__ void executar_head_faixa_w8a16_podada_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    static_assert(V>=2 && V<=4,"B7.4 pruned per slots: V must be 2, 3 or 4");
    constexpr uint32_t BLOCO=7u;
    constexpr int M_PAD=(V==2) ? 2 : 4;
    constexpr int V_BORB=2*M_PAD;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint16_t* x_vagas[V];
    S* y_vagas[V];
    #pragma unroll
    for(int v=0;v<V;++v) {
        x_vagas[v]=gdn_bf16(c,a[v*BLOCO]);
        y_vagas[v]=reinterpret_cast<S*>(c.vinculos[a[v*BLOCO+3u].buffer].endereco);
    }
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    uint32_t* xs[V];
    u6w_linhas_lds<V>(xs);
    ::f3s::carregar_ativacao_linhas_vagas<V,U6W_K,16>(x_vagas,xs);
    const uint32_t* xs_pad[M_PAD];
    #pragma unroll
    for(int m=0;m<M_PAD;++m)xs_pad[m]=m<V ? xs[m] : xs[0];
    const int idx=::f3s::indice_borboleta<V_BORB>(int(lane));
    const uint32_t r=uint32_t(idx/M_PAD),mm=uint32_t(idx-int(r)*M_PAD);
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V_BORB-1))==0 && mm<uint32_t(V);
    int32_t chave=INT32_MIN;uint32_t indice=UINT32_MAX;float valor=-INFINITY;
    const uint32_t unidades=t.quantidade/2;
    #pragma unroll 1
    for(uint32_t u=onda;u<unidades;u+=blockDim.x/32) {
        const uint32_t base=t.inicio+2*u;
        float acc[V_BORB];
        ::f3s::unidade_int8_linhas<U6W_K,2,M_PAD>(w+uint64_t(base)*U6W_K,xs_pad,int(lane),acc);
        ::f3s::reduzir_borboleta<V_BORB>(acc,int(lane));
        const uint32_t col=base+r;
        const float v=acc[0]*esc[col];
        if(escreve)gdn_densa_publicar(y_vagas[mm],col,v);
        if(mm<uint32_t(V)) {
            const int32_t kv=u6_chave(v);
            if(u6_melhor(kv,col,chave,indice)){chave=kv;indice=col;valor=v;}
        }
    }
    unsigned char* folha=lds_folha();
    int32_t* lc=reinterpret_cast<int32_t*>(folha+U6W_RED_DESL);
    uint32_t* li=reinterpret_cast<uint32_t*>(lc+128);
    float* lv=reinterpret_cast<float*>(li+128);
    lc[threadIdx.x]=chave;li[threadIdx.x]=indice;lv[threadIdx.x]=valor;
    __syncthreads();
    if(threadIdx.x<uint32_t(V)) {
        int32_t bc=INT32_MIN;uint32_t bi=UINT32_MAX;float bv=-INFINITY;
        for(uint32_t i=0;i<blockDim.x;++i) {
            const int ii=::f3s::indice_borboleta<V_BORB>(int(i&31u));
            if(uint32_t(ii-(ii/M_PAD)*M_PAD)!=threadIdx.x)continue;
            if(u6_melhor(lc[i],li[i],bc,bi)){bc=lc[i];bi=li[i];bv=lv[i];}
        }
        const uint32_t vaga=threadIdx.x;
        const auto* av=a+vaga*BLOCO;
        saida_float(c,av[4])[0]=bv;
        const int64_t id=bi<c.vinculos[a[6].buffer].elementos
            ? int64_t(reinterpret_cast<const int32_t*>(c.vinculos[a[6].buffer].endereco)[bi]) : int64_t(bi);
        reinterpret_cast<int64_t*>(c.vinculos[av[5].buffer].endereco)[inicio(av[5])]=id;
    }
    __syncthreads();
}

/**
 * Faixa P4 do lm_head INT8 em lote real (M = 8, 12 ou 16): streaming de x em F16 (KT = 256 ou 128 em buffer duplo na
 * arena LDS <= 18.432 B), leitura única dos pesos W8A16 por bloco de 64 linhas, acumulação estritamente FP32 via WMMA
 * 16x16x16 F16 e preservação integral da ordem total u6_chave/u6_melhor (incluindo NaN/+Inf/-Inf) para C63.
 *
 * @tparam S tipo dos logits (uint16_t = BF16 RNE, float = F32)
 * @tparam M linhas de ativação (8, 12 ou 16)
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16, !podada)
 * @return void
 * @llmdoc B7.2: cada wave calcula 16 linhas x M tokens (8 VGPRs de acumulador FP32 por thread, 0 spill/0 scratch);
 *   cada lane guarda um único token mm = lane & 15, reduzindo argmax entre meias-waves por v_permlanex16 e entre as
 *   4 waves pela FOLHA (768 B).
 */
template<class S,int M>
__device__ __noinline__ void executar_head_faixa_w8a16_lote(const ConfigRuntime& c,const TarefaGPU& t) {
    static_assert(M==8 || M==12 || M==16,"B7.2 lm_head real batch: M must be 8, 12 or 16");
    constexpr int KT=(U6W_K%256u==0u) ? 256 : 128;
    constexpr int PASSO_U4=KT/8+1;
    constexpr int PASSOS_K=int(U6W_K)/KT;
    static_assert(int(U6W_K)%KT==0 && 2*16*PASSO_U4*16<=int(MK_LDS_COMPART_BYTES),
                  "B7.2 lm_head: double buffer KT x 16 F16 fits in the LDS-UNICA arena");
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_VOCAB);
    const uint32_t lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint32_t mm=lane&15u,metade=lane>>4;
    const uint16_t* x=gdn_bf16(c,a[0]);
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    uint4 (*buf)[16][PASSO_U4]=reinterpret_cast<uint4 (*)[16][PASSO_U4]>(mk_lds_compart);

    int32_t chave=INT32_MIN;
    uint32_t indice=UINT32_MAX;
    float valor=-INFINITY;

    const uint32_t fim=t.inicio+t.quantidade;
    #pragma unroll 1
    for(uint32_t base=t.inicio;base<fim;base+=64u) {
        const uint32_t r_base=base+onda*16u;
        const bool bloco_ativo=r_base<fim;
        const uint32_t r_w=bloco_ativo ? (r_base+(lane&15u)) : 0u;
        const uint32_t r_esc=bloco_ativo ? (r_base+(((lane&15u)+metade)&15u)) : 0u;
        const uint8_t* w_linha=w+uint64_t(r_w)*U6W_K;
        ::f3s::real8 acc={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

        ::f3s::carregar_fatia_bf16_para_f16_lds<KT,PASSO_U4>(x,M,int(U6W_K),0,buf[0]);
        __syncthreads();
        #pragma unroll 1
        for(int step=0;step<PASSOS_K;++step) {
            if(step+1<PASSOS_K)
                ::f3s::carregar_fatia_bf16_para_f16_lds<KT,PASSO_U4>(x,M,int(U6W_K),(step+1)*KT,buf[(step+1)&1]);
            if(bloco_ativo)
                ::f3s::wmma_f16_fatia_w8a16<KT,PASSO_U4>(w_linha,step*KT,buf[step&1],int(lane),acc);
            __syncthreads();
        }
        if(bloco_ativo) {
            float e8[8];
            ::f3s::escalas_wmma_linhas(esc[r_esc],e8);
            if(mm<uint32_t(M)) {
                #pragma unroll
                for(uint32_t i=0;i<8u;++i) {
                    const uint32_t col=r_base+2u*i+metade;
                    if(col<fim) {
                        const float v=acc[i]*e8[i];
                        gdn_densa_publicar(y,uint64_t(mm)*n+col,v);
                        const int32_t kv=u6_chave(v);
                        if(u6_melhor(kv,col,chave,indice)){chave=kv;indice=col;valor=v;}
                    }
                }
            }
        }
    }

    // Redução entre as duas meias-waves (linhas pares vs ímpares do mesmo token mm = lane & 15)
    {
        const int32_t ok=int32_t(::f3s::trocar_meia_u32(uint32_t(chave)));
        const uint32_t oi=::f3s::trocar_meia_u32(indice);
        const float ov=__uint_as_float(::f3s::trocar_meia_u32(__float_as_uint(valor)));
        if(u6_melhor(ok,oi,chave,indice)){chave=ok;indice=oi;valor=ov;}
    }

    unsigned char* folha=lds_folha();
    int32_t* lc=reinterpret_cast<int32_t*>(folha);
    uint32_t* li=reinterpret_cast<uint32_t*>(lc+4*16);
    float* lv=reinterpret_cast<float*>(li+4*16);
    if(metade==0u && mm<uint32_t(M)) {
        lc[onda*16u+mm]=chave;
        li[onda*16u+mm]=indice;
        lv[onda*16u+mm]=valor;
    }
    __syncthreads();
    if(threadIdx.x<uint32_t(M)) {
        const uint32_t row=threadIdx.x;
        int32_t bc=lc[row];
        uint32_t bi=li[row];
        float bv=lv[row];
        #pragma unroll
        for(uint32_t w_i=1u;w_i<4u;++w_i) {
            const uint32_t idx_w=w_i*16u+row;
            if(u6_melhor(lc[idx_w],li[idx_w],bc,bi)){bc=lc[idx_w];bi=li[idx_w];bv=lv[idx_w];}
        }
        saida_float(c,a[4+3*row])[0]=bv;
        reinterpret_cast<int64_t*>(c.vinculos[a[5+3*row].buffer].endereco)[inicio(a[5+3*row])]=int64_t(bi);
    }
    __syncthreads();
}

/**
 * Faixa P4 do lm_head INT8 na forma por vagas (V = 2, 3 ou 4 vagas x M = 4 linhas = 8, 12 ou 16 linhas totais).
 *
 * @tparam S tipo dos logits (uint16_t = BF16 RNE, float = F32)
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16, forma por vagas lm_head)
 * @return void
 * @llmdoc B7.2 forma por vagas: lê o peso global.lm_head.peso 1x para todas as V vagas (economia de 1,91 GB/passo no
 *   B4 verify) usando WMMA 16x16x16 F16 com acumulação FP32 e streaming em buffer duplo na LDS, publicando logits e
 *   parciais diretamente nos buffers privados de cada vaga (zero mudança de TSV nem buffer extra).
 */
template<class S,int V>
__device__ __noinline__ void executar_head_faixa_w8a16_lote_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    static_assert(V>=2 && V<=4,"B7.2 lm_head per slots: V must be 2, 3 or 4");
    constexpr int M_TOT=4*V;
    constexpr uint32_t BLOCO=15u;
    constexpr int KT=(U6W_K%256u==0u) ? 256 : 128;
    constexpr int PASSO_U4=KT/8+1;
    constexpr int PASSOS_K=int(U6W_K)/KT;
    static_assert(int(U6W_K)%KT==0 && 2*16*PASSO_U4*16<=int(MK_LDS_COMPART_BYTES),
                  "B7.2 lm_head per slots: double buffer KT x 16 F16 fits in the LDS-UNICA arena");
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_VOCAB);
    const uint32_t lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint32_t mm=lane&15u,metade=lane>>4;
    const uint16_t* x_vagas[V];
    S* y_vagas[V];
    #pragma unroll
    for(int v=0;v<V;++v) {
        x_vagas[v]=gdn_bf16(c,a[v*BLOCO]);
        y_vagas[v]=reinterpret_cast<S*>(c.vinculos[a[v*BLOCO+3u].buffer].endereco);
    }
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    uint4 (*buf)[16][PASSO_U4]=reinterpret_cast<uint4 (*)[16][PASSO_U4]>(mk_lds_compart);

    int32_t chave=INT32_MIN;
    uint32_t indice=UINT32_MAX;
    float valor=-INFINITY;

    const uint32_t fim=t.inicio+t.quantidade;
    #pragma unroll 1
    for(uint32_t base=t.inicio;base<fim;base+=64u) {
        const uint32_t r_base=base+onda*16u;
        const bool bloco_ativo=r_base<fim;
        const uint32_t r_w=bloco_ativo ? (r_base+(lane&15u)) : 0u;
        const uint32_t r_esc=bloco_ativo ? (r_base+(((lane&15u)+metade)&15u)) : 0u;
        const uint8_t* w_linha=w+uint64_t(r_w)*U6W_K;
        ::f3s::real8 acc={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

        ::f3s::carregar_fatia_bf16_vagas_para_f16_lds<KT,PASSO_U4,V>(x_vagas,int(U6W_K),0,buf[0]);
        __syncthreads();
        #pragma unroll 1
        for(int step=0;step<PASSOS_K;++step) {
            if(step+1<PASSOS_K)
                ::f3s::carregar_fatia_bf16_vagas_para_f16_lds<KT,PASSO_U4,V>(
                    x_vagas,int(U6W_K),(step+1)*KT,buf[(step+1)&1]);
            if(bloco_ativo)
                ::f3s::wmma_f16_fatia_w8a16<KT,PASSO_U4>(w_linha,step*KT,buf[step&1],int(lane),acc);
            __syncthreads();
        }
        if(bloco_ativo) {
            float e8[8];
            ::f3s::escalas_wmma_linhas(esc[r_esc],e8);
            if(mm<uint32_t(M_TOT)) {
                S* const y_dst=y_vagas[mm>>2];
                const uint64_t linha_base=uint64_t(mm&3u)*n;
                #pragma unroll
                for(uint32_t i=0;i<8u;++i) {
                    const uint32_t col=r_base+2u*i+metade;
                    if(col<fim) {
                        const float v=acc[i]*e8[i];
                        gdn_densa_publicar(y_dst,linha_base+col,v);
                        const int32_t kv=u6_chave(v);
                        if(u6_melhor(kv,col,chave,indice)){chave=kv;indice=col;valor=v;}
                    }
                }
            }
        }
    }

    {
        const int32_t ok=int32_t(::f3s::trocar_meia_u32(uint32_t(chave)));
        const uint32_t oi=::f3s::trocar_meia_u32(indice);
        const float ov=__uint_as_float(::f3s::trocar_meia_u32(__float_as_uint(valor)));
        if(u6_melhor(ok,oi,chave,indice)){chave=ok;indice=oi;valor=ov;}
    }

    unsigned char* folha=lds_folha();
    int32_t* lc=reinterpret_cast<int32_t*>(folha);
    uint32_t* li=reinterpret_cast<uint32_t*>(lc+4*16);
    float* lv=reinterpret_cast<float*>(li+4*16);
    if(metade==0u && mm<uint32_t(M_TOT)) {
        lc[onda*16u+mm]=chave;
        li[onda*16u+mm]=indice;
        lv[onda*16u+mm]=valor;
    }
    __syncthreads();
    if(threadIdx.x<uint32_t(M_TOT)) {
        const uint32_t row=threadIdx.x;
        int32_t bc=lc[row];
        uint32_t bi=li[row];
        float bv=lv[row];
        #pragma unroll
        for(uint32_t w_i=1u;w_i<4u;++w_i) {
            const uint32_t idx_w=w_i*16u+row;
            if(u6_melhor(lc[idx_w],li[idx_w],bc,bi)){bc=lc[idx_w];bi=li[idx_w];bv=lv[idx_w];}
        }
        const uint32_t v=row>>2,r=row&3u;
        const auto* av=a+v*BLOCO;
        saida_float(c,av[4+3*r])[0]=bv;
        reinterpret_cast<int64_t*>(c.vinculos[av[5+3*r].buffer].endereco)[inicio(av[5+3*r])]=int64_t(bi);
    }
    __syncthreads();
}

/**
 * Despacho do CORPO 61 na faixa P4 W8A16 pelo M e pela forma por vagas da tarefa, com logits do tipo S.
 *
 * @tparam S tipo dos logits (uint16_t = BF16 RNE, float = F32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16)
 * @return void
 * @llmdoc M = 1, 2 e 4 instanciados (contrato); com propriedades_modelo::LOTE_REAL_LMHEAD (B7.2) acrescenta M = 8, 12,
 *   16 e forma por vagas (V = 2, 3, 4); com propriedades_modelo::LOTE_REAL_DRAFT (B7.4) acrescenta M = 3 e forma por
 *   vagas da cabeça podada (V = 2, 3, 4). As duas valem no Qwen3.8-Flash-Next e nenhuma no Qwen4, que fica só com o
 *   switch de M = 1, 2 e 4 (os templates de lote real não são instanciados). Se uma valesse sem a outra, os M dela
 *   cairiam no corpo de M = 4, o mesmo destino do default.
 */
template<class S>
__device__ void executar_head_faixa_w8a16_s(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t partes=head_faixa_w8a16_partes(c,t);
    if(partes) {
        const bool podada=u6_podada_partes(parametro(c,t,Parametro::N))!=0;
        if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
            if(podada) {
                if(partes==2u){executar_head_faixa_w8a16_podada_vagas<S,2>(c,t);return;}
                if(partes==3u){executar_head_faixa_w8a16_podada_vagas<S,3>(c,t);return;}
                executar_head_faixa_w8a16_podada_vagas<S,4>(c,t);return;
            }
        }
        if constexpr(::propriedades_modelo::LOTE_REAL_LMHEAD) {
            if(!podada) {
                if(partes==2u){executar_head_faixa_w8a16_lote_vagas<S,2>(c,t);return;}
                if(partes==3u){executar_head_faixa_w8a16_lote_vagas<S,3>(c,t);return;}
                executar_head_faixa_w8a16_lote_vagas<S,4>(c,t);return;
            }
        }
    }
    if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT || ::propriedades_modelo::LOTE_REAL_LMHEAD) {
        switch(parametro(c,t,Parametro::M)) {
        case 1: executar_head_faixa_w8a16_m<S,1>(c,t);return;
        case 2: executar_head_faixa_w8a16_m<S,2>(c,t);return;
        case 3:
            if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {executar_head_faixa_w8a16_m3<S>(c,t);return;}
            else {executar_head_faixa_w8a16_m<S,4>(c,t);return;}
        case 8:
            if constexpr(::propriedades_modelo::LOTE_REAL_LMHEAD) {executar_head_faixa_w8a16_lote<S,8>(c,t);return;}
            else {executar_head_faixa_w8a16_m<S,4>(c,t);return;}
        case 12:
            if constexpr(::propriedades_modelo::LOTE_REAL_LMHEAD) {executar_head_faixa_w8a16_lote<S,12>(c,t);return;}
            else {executar_head_faixa_w8a16_m<S,4>(c,t);return;}
        case 16:
            if constexpr(::propriedades_modelo::LOTE_REAL_LMHEAD) {executar_head_faixa_w8a16_lote<S,16>(c,t);return;}
            else {executar_head_faixa_w8a16_m<S,4>(c,t);return;}
        default: executar_head_faixa_w8a16_m<S,4>(c,t);return;
        }
    } else {
        switch(parametro(c,t,Parametro::M)) {
        case 1: executar_head_faixa_w8a16_m<S,1>(c,t);return;
        case 2: executar_head_faixa_w8a16_m<S,2>(c,t);return;
        default: executar_head_faixa_w8a16_m<S,4>(c,t);return;
        }
    }
}
/**
 * Despacho do CORPO 61 na faixa P4 W8A16 pelo dtype do binding dos logits (a3) e pelo M.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_head_faixa_w8a16)
 * @return void
 * @llmdoc BF16 = serve; F32 = modo de conferência (o binding de logits F32 é escolha do programa, sem flag nova).
 */
__device__ void executar_head_faixa_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(c.vinculos[c.acessos[t.acessos_inicio+3].buffer].dtype==uint32_t(TipoDado::F32))
        executar_head_faixa_w8a16_s<float>(c,t);
    else executar_head_faixa_w8a16_s<uint16_t>(c,t);
}

/**
 * Partes da forma por vagas do CORPO 68 (FC do MTP, B7.4b): GEMM com M = 1 (bloco = 4) ou M = 4 (bloco = 7) e
 * acessos = V * bloco (V = 2, 3 ou 4).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 na forma B1
 * @llmdoc B7.4b: permite ler fc_embedding (M = 1) e fc_hidden (M = 4) 1x para V vagas com 0 cópia e 0 VRAM extra.
 *   Só reconhece a forma quando propriedades_modelo::LOTE_REAL_DRAFT vale (Qwen3.8-Flash-Next); no Qwen4 devolve 0.
 */
__device__ inline uint32_t fc_draft_w8a16_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
        const uint64_t m=parametro(c,t,Parametro::M);
        if(t.opcode!=uint32_t(Opcode::GEMM) || (m!=1 && m!=4))return 0u;
        const uint32_t bloco=uint32_t(3u+m);
        if(t.acessos_quantidade==2u*bloco || t.acessos_quantidade==3u*bloco || t.acessos_quantidade==4u*bloco)
            return t.acessos_quantidade/bloco;
    } else {
        (void)c;(void)t;
    }
    return 0u;
}

/**
 * Contrato de um bloco de acessos do CORPO 68 (FC do MTP, 2560 x 2560) com peso INT8 por canal.
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio = primeira coluna, múltiplo de 16; quantidade múltiplo de 16 até 256)
 * @param a ponteiro para o primeiro acesso do bloco (3 + M acessos)
 * @param nacessos acessos do bloco
 * @return bool forma e bindings conferem
 * @llmdoc Acessos (3 + M): a0 x BF16 M·K na linha r0 (início r0·K), a1 peso INT8 (binding FP8 = largura 1) readonly
 *   K·K com o span das colunas, a2 escala F32 readonly [K] com o span, a[3+r] saída BF16 ou F32 ((r0 + r)·K + início,
 *   quantidade).
 */
__device__ bool contrato_fc_draft_w8a16_bloco(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* a,
                                              uint32_t nacessos) {
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    const uint64_t q=t.quantidade;
    if(t.opcode!=uint32_t(Opcode::GEMM) || n!=U6_HIDDEN || k!=U6_HIDDEN || !m || m>32 || parametro(c,t,Parametro::FP8) ||
       gemm_expert(c,t) || !q || q%16 || q>256 || t.inicio%16 || t.inicio+q>n || nacessos!=3+m ||
       blockDim.x!=128)return false;
    const uint64_t ex=c.vinculos[a[0].buffer].elementos;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0])%k || ex%k ||
       !gdn_span(c,a[1],1,TipoDado::FP8,q*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k ||
       (c.vinculos[a[1].buffer].endereco&15u) ||
       !gdn_span(c,a[2],1,TipoDado::F32,q) || inicio(a[2])!=t.inicio ||
       c.vinculos[a[2].buffer].imutavel!=1 || c.vinculos[a[2].buffer].elementos!=n)return false;
    const uint64_t row0=inicio(a[0])/k;
    if(a[3].buffer>=c.nbuffers)return false;
    const uint32_t dty=c.vinculos[a[3].buffer].dtype;
    if(dty!=uint32_t(TipoDado::BF16) && dty!=uint32_t(TipoDado::F32))return false;
    for(uint64_t r=0;r<m;++r) {
        const auto o=a[3+r];
        if(o.buffer!=a[3].buffer || !gdn_span(c,o,2,TipoDado(dty),q) || inicio(o)!=(row0+r)*n+t.inicio)return false;
    }
    return c.vinculos[a[3].buffer].elementos==ex/k*n && a[3].buffer!=a[0].buffer && a[3].buffer!=a[1].buffer &&
        a[3].buffer!=a[2].buffer;
}

/**
 * Contrato do CORPO 68 (FC do MTP, 2560 x 2560) com peso INT8 por canal (forma B1 ou forma por vagas B7.4b).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio = primeira coluna, múltiplo de 16; quantidade múltiplo de 16 até 256)
 * @return bool forma e bindings conferem
 * @llmdoc Forma B1: 1 bloco de 3 + M acessos. Forma por vagas (V = 2, 3, 4; M = 1 ou M = 4): V blocos compartilhando
 *   peso (a1), escala (a2) e dtype de saída, com bindings de saída disjuntos entre vagas.
 */
__device__ bool contrato_fc_draft_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t partes=fc_draft_w8a16_partes(c,t);
    if(!partes)return contrato_fc_draft_w8a16_bloco(c,t,a,t.acessos_quantidade);
    const uint32_t bloco=t.acessos_quantidade/partes;
    for(uint32_t p=0;p<partes;++p) {
        const auto* ab=a+p*bloco;
        if(!contrato_fc_draft_w8a16_bloco(c,t,ab,bloco))return false;
        if(p>0) {
            if(ab[1].buffer!=a[1].buffer || ab[2].buffer!=a[2].buffer ||
               c.vinculos[ab[3].buffer].dtype!=c.vinculos[a[3].buffer].dtype)return false;
            for(uint32_t j=0;j<p;++j) {
                const auto* aj=a+j*bloco;
                if(ab[3].buffer==aj[3].buffer || ab[3].buffer==aj[0].buffer || aj[3].buffer==ab[0].buffer)
                    return false;
            }
        }
    }
    return true;
}

/**
 * Um grupo de M (1, 2 ou 4) linhas de ativação do FC do MTP: y = escala · Σ q·x nas colunas da tarefa, publicado em
 * BF16 RNE ou em F32.
 *
 * @tparam S tipo da saída (uint16_t = BF16 RNE, float = F32 do regime a16)
 * @tparam M linhas do grupo
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16)
 * @param g0 primeira linha do grupo (relativa a r0)
 * @return void
 * @llmdoc Mesmas unidades de 2 linhas do gemv_w8a16<2560, 2, M> da F3-saída; barreira no início (o grupo anterior
 *   ainda pode estar lendo a LDS) e no fim. O F32 é o valor da primitiva (gdn_densa_publicar sem RNE).
 */
template<class S,int M>
__device__ __noinline__ void executar_fc_draft_w8a16_m(const ConfigRuntime& c,const TarefaGPU& t,uint32_t g0) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_HIDDEN),lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint64_t row0=inicio(a[0])/U6W_K+g0;
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+row0*U6W_K;
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    __syncthreads();
    uint32_t* xs[M];
    u6w_linhas_lds<M>(xs);
    ::f3s::carregar_ativacao_linhas<M,U6W_K,16>(x,xs,nullptr,nullptr,nullptr);
    constexpr int V=2*M;
    const int idx=::f3s::indice_borboleta<V>(int(lane));
    const uint32_t r=uint32_t(idx/M),mm=uint32_t(idx-int(r)*M);
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V-1))==0;
    #pragma unroll 1
    for(uint32_t u=onda;u<t.quantidade/2;u+=blockDim.x/32) {
        const uint32_t base=t.inicio+2*u;
        float acc[V];
        ::f3s::unidade_int8_linhas<U6W_K,2,M>(w+uint64_t(base)*U6W_K,xs,int(lane),acc);
        ::f3s::reduzir_borboleta<V>(acc,int(lane));
        const uint32_t col=base+r;
        if(escreve)gdn_densa_publicar(y,(row0+mm)*n+col,acc[0]*esc[col]);
    }
    __syncthreads();
}


/**
 * Um grupo grande de M (8 ou 16) linhas de ativação do FC do MTP sem LDS: lê cada linha de peso INT8 uma única vez
 * (RU = 1) e reutiliza os pesos desquantizados nos M tokens com ativação BF16 vinda de L0/GL1/L2.
 *
 * @tparam S tipo da saída (uint16_t = BF16 RNE, float = F32 do regime a16)
 * @tparam M linhas do grupo (8 ou 16; V = M ≤ 32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16)
 * @param g0 primeira linha do grupo (relativa a row0)
 * @return void
 * @llmdoc A2.4: elimina releituras 4× de fc_hidden em M = 16 (4 tokens × 4 ramos HC) e 2× em M = 8, com 0 B de LDS e
 *   0 barreiras. Mesmas fatias de K, mesma conversão BF16 -> F16 RNE, mesma redução borboleta (δ = 0).
 */
template<class S,int M>
__device__ __noinline__ void executar_fc_draft_w8a16_sem_lds(const ConfigRuntime& c,const TarefaGPU& t,uint32_t g0) {
    static_assert(U6W_K % 512 == 0, "A2.4 FC draft without LDS (RU=1) requires OCULTO multiple of 512");
    static_assert(M == 8 || M == 16, "A2.4 FC draft without LDS supports M = 8 or M = 16");
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_HIDDEN),lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint64_t row0=inicio(a[0])/U6W_K+g0;
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+row0*U6W_K;
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    constexpr int V=M;
    const uint32_t mm=uint32_t(::f3s::indice_borboleta<V>(int(lane)));
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V-1))==0;
    #pragma unroll 1
    for(uint32_t u=onda;u<t.quantidade;u+=blockDim.x/32) {
        const uint32_t col=t.inicio+u;
        float acc[V];
        ::f3s::unidade_int8_global_bf16<U6W_K,1,M>(w+uint64_t(col)*U6W_K,x,int(lane),acc);
        ::f3s::reduzir_borboleta<V>(acc,int(lane));
        if(escreve)gdn_densa_publicar(y,(row0+mm)*n+col,acc[0]*esc[col]);
    }
}

/**
 * FC do MTP para M = 3 (fc_embedding em J3): carrega as 3 linhas na arena LDS e usa unidade_int8_linhas<2, 4>
 * descartando a 4ª linha, lendo o peso INT8 1 única vez com 0 scratch.
 *
 * @tparam S tipo da saída (uint16_t = BF16 RNE, float = F32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16)
 * @param g0 primeira linha do grupo (relativa a row0)
 * @return void
 * @llmdoc B7.4: elimina releitura 2x de fc_embedding em M = 3 (antes 2 + 1).
 */
template<class S>
__device__ __noinline__ void executar_fc_draft_w8a16_m3(const ConfigRuntime& c,const TarefaGPU& t,uint32_t g0) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_HIDDEN),lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint64_t row0=inicio(a[0])/U6W_K+g0;
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+row0*U6W_K;
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    __syncthreads();
    uint32_t* xs3[3];
    u6w_linhas_lds<3>(xs3);
    ::f3s::carregar_ativacao_linhas<3,U6W_K,16>(x,xs3,nullptr,nullptr,nullptr);
    const uint32_t* const xs4[4]={xs3[0],xs3[1],xs3[2],xs3[0]};
    constexpr int M_PAD=4,V=2*M_PAD;
    const int idx=::f3s::indice_borboleta<V>(int(lane));
    const uint32_t r=uint32_t(idx/M_PAD),mm=uint32_t(idx-int(r)*M_PAD);
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V-1))==0 && mm<3u;
    #pragma unroll 1
    for(uint32_t u=onda;u<t.quantidade/2;u+=blockDim.x/32) {
        const uint32_t base=t.inicio+2*u;
        float acc[V];
        ::f3s::unidade_int8_linhas<U6W_K,2,M_PAD>(w+uint64_t(base)*U6W_K,xs4,int(lane),acc);
        ::f3s::reduzir_borboleta<V>(acc,int(lane));
        const uint32_t col=base+r;
        if(escreve)gdn_densa_publicar(y,(row0+mm)*n+col,acc[0]*esc[col]);
    }
    __syncthreads();
}

/**
 * FC do MTP na forma por vagas para M = 1 (fc_embedding em J2/J3/J4): carrega V linhas de ativação (1 por vaga) na
 * arena LDS e lê o peso INT8 uma única vez com unidade_int8_linhas (δ = 0 exato).
 *
 * @tparam S tipo da saída (uint16_t = BF16 RNE, float = F32)
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16, M = 1, 4*V acessos)
 * @return void
 * @llmdoc B7.4b: elimina 2x/3x/4x leituras repetidas de fc_embedding nos passos de draft com 0 cópia e δ = 0.
 */
template<class S,int V>
__device__ __noinline__ void executar_fc_draft_w8a16_m1_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    static_assert(V>=2 && V<=4,"B7.4b fc_draft m1 per slots: V must be 2, 3 or 4");
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_HIDDEN),lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    const uint16_t* x_vagas[V];
    S* y_vagas[V];
    uint64_t row0_vagas[V];
    #pragma unroll
    for(int v=0;v<V;++v) {
        const auto* ab=a+v*4;
        row0_vagas[v]=inicio(ab[0])/U6W_K;
        x_vagas[v]=reinterpret_cast<const uint16_t*>(c.vinculos[ab[0].buffer].endereco)+row0_vagas[v]*U6W_K;
        y_vagas[v]=reinterpret_cast<S*>(c.vinculos[ab[3].buffer].endereco);
    }
    __syncthreads();
    uint32_t* xs[V];
    u6w_linhas_lds<V>(xs);
    ::f3s::carregar_ativacao_linhas_vagas<V,U6W_K,16>(x_vagas,xs);
    constexpr int M_PAD=(V==2) ? 2 : 4;
    const uint32_t* xs_pad[M_PAD];
    #pragma unroll
    for(int v=0;v<M_PAD;++v) xs_pad[v]=xs[v<V ? v : 0];
    constexpr int V_RED=2*M_PAD;
    const int idx=::f3s::indice_borboleta<V_RED>(int(lane));
    const uint32_t r=uint32_t(idx/M_PAD),mm=uint32_t(idx-int(r)*M_PAD);
    const bool escreve=(lane&uint32_t(::f3s::ONDA/V_RED-1))==0 && mm<uint32_t(V);
    #pragma unroll 1
    for(uint32_t u=onda;u<t.quantidade/2;u+=blockDim.x/32) {
        const uint32_t base=t.inicio+2*u;
        float acc[V_RED];
        ::f3s::unidade_int8_linhas<U6W_K,2,M_PAD>(w+uint64_t(base)*U6W_K,xs_pad,int(lane),acc);
        ::f3s::reduzir_borboleta<V_RED>(acc,int(lane));
        const uint32_t col=base+r;
        if(escreve)gdn_densa_publicar(y_vagas[mm],row0_vagas[mm]*n+col,acc[0]*esc[col]);
    }
    __syncthreads();
}

/**
 * FC do MTP na forma por vagas para M = 4 (fc_hidden em J2/J3/J4): lê o peso INT8 uma única vez para 4*V linhas
 * direto da memória global (0 B LDS, 0 barreiras, δ = 0 exato).
 *
 * @tparam S tipo da saída (uint16_t = BF16 RNE, float = F32)
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16, M = 4, 7*V acessos)
 * @return void
 * @llmdoc B7.4b: elimina 2x/3x/4x leituras repetidas de fc_hidden nos passos de draft com unidade_int8_global_bf16_vagas
 *   (mesma ordem de soma FP32 / F16 RNE do caminho B1, δ = 0).
 */
template<class S,int V>
__device__ __noinline__ void executar_fc_draft_w8a16_m4_vagas(const ConfigRuntime& c,const TarefaGPU& t) {
    static_assert(V>=2 && V<=4,"B7.4b fc_draft m4 per slots: V must be 2, 3 or 4");
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t n=uint32_t(U6_HIDDEN),lane=threadIdx.x&31u,onda=threadIdx.x>>5;
    const uint8_t* w=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    const uint16_t* x_vagas[V];
    S* y_vagas[V];
    uint64_t row0_vagas[V];
    #pragma unroll
    for(int v=0;v<V;++v) {
        const auto* ab=a+v*7;
        row0_vagas[v]=inicio(ab[0])/U6W_K;
        x_vagas[v]=reinterpret_cast<const uint16_t*>(c.vinculos[ab[0].buffer].endereco)+row0_vagas[v]*U6W_K;
        y_vagas[v]=reinterpret_cast<S*>(c.vinculos[ab[3].buffer].endereco);
    }
    constexpr int M_PAD=(V==2) ? 8 : 16;
    const uint32_t mm=uint32_t(::f3s::indice_borboleta<M_PAD>(int(lane)));
    const uint32_t v_idx=mm>>2,dm=mm&3u;
    const bool escreve=(lane&uint32_t(::f3s::ONDA/M_PAD-1))==0 && v_idx<uint32_t(V);
    #pragma unroll 1
    for(uint32_t u=onda;u<t.quantidade;u+=blockDim.x/32) {
        const uint32_t col=t.inicio+u;
        float acc[M_PAD];
        ::f3s::unidade_int8_global_bf16_vagas<U6W_K,V,4,M_PAD>(w+uint64_t(col)*U6W_K,x_vagas,int(lane),acc);
        ::f3s::reduzir_borboleta<M_PAD>(acc,int(lane));
        if(escreve)gdn_densa_publicar(y_vagas[v_idx],(row0_vagas[v_idx]+dm)*n+col,acc[0]*esc[col]);
    }
}

/**
 * CORPO 68 W8A16 com saída do tipo S: forma por vagas (B7.4b, M = 1 e M = 4, δ = 0) ou M = 16/8 sem LDS (δ = 0),
 * resto em grupos de 4/3/2/1.
 *
 * @tparam S tipo da saída (uint16_t = BF16 RNE, float = F32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16)
 * @return void
 * @llmdoc A2.4: M = 16 e M = 8 passam 1× pelo peso sem LDS (δ = 0, mantém B1 draft-prefill bit-exato). B7.4b: na forma
 *   por vagas (V = 2, 3, 4), M = 1 usa executar_fc_draft_w8a16_m1_vagas e M = 4 usa executar_fc_draft_w8a16_m4_vagas
 *   (ambos δ = 0); a forma por vagas e o grupo de 3 linhas só existem com propriedades_modelo::LOTE_REAL_DRAFT
 *   (Qwen3.8-Flash-Next); no Qwen4 o `if constexpr` os descarta e os templates não são instanciados.
 */
template<class S>
__device__ void executar_fc_draft_w8a16_s(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
        const uint32_t partes=fc_draft_w8a16_partes(c,t);
        if(partes) {
            if(m==1u) {
                switch(partes) {
                case 2u: executar_fc_draft_w8a16_m1_vagas<S,2>(c,t);return;
                case 3u: executar_fc_draft_w8a16_m1_vagas<S,3>(c,t);return;
                default: executar_fc_draft_w8a16_m1_vagas<S,4>(c,t);return;
                }
            }
            switch(partes) {
            case 2u: executar_fc_draft_w8a16_m4_vagas<S,2>(c,t);return;
            case 3u: executar_fc_draft_w8a16_m4_vagas<S,3>(c,t);return;
            default: executar_fc_draft_w8a16_m4_vagas<S,4>(c,t);return;
            }
        }
    }
    uint32_t g0=0;
    if constexpr(U6W_K % 512 == 0) {
        for(;g0+16<=m;g0+=16) executar_fc_draft_w8a16_sem_lds<S,16>(c,t,g0);
        if(g0+8<=m) { executar_fc_draft_w8a16_sem_lds<S,8>(c,t,g0); g0+=8; }
    }
    for(;g0+4<=m;g0+=4) executar_fc_draft_w8a16_m<S,4>(c,t,g0);
    if constexpr(::propriedades_modelo::LOTE_REAL_DRAFT) {
        if(g0+3<=m) { executar_fc_draft_w8a16_m3<S>(c,t,g0); g0+=3; }
    }
    if(g0+2<=m) { executar_fc_draft_w8a16_m<S,2>(c,t,g0); g0+=2; }
    if(g0<m) executar_fc_draft_w8a16_m<S,1>(c,t,g0);
}

/**
 * CORPO 68 W8A16: despacho pelo dtype do binding de saída (a3).
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_fc_draft_w8a16)
 * @return void
 * @llmdoc BF16 = forma de antes; F32 = regime a16 do draft (§9.draft), sem parâmetro novo.
 */
__device__ void executar_fc_draft_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(c.vinculos[c.acessos[t.acessos_inicio+3].buffer].dtype==uint32_t(TipoDado::F32))
        executar_fc_draft_w8a16_s<float>(c,t);
    else executar_fc_draft_w8a16_s<uint16_t>(c,t);
}
