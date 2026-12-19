// PORTE-395 INTEG (gfx1151): CORPO 4 (densas da GDN: in_proj qkvzba 16480 x 2560 e out_proj 2560 x 6144) com peso
// INT8 por canal, ligado às primitivas da F3-GDN (f3_gdn/gdn_w8a16.h) sem mudar a conta delas. No regime a16 a mesma
// tarefa também faz os GEMV da PLE com K = 2560 (key 10240 x 2560 e value 2560 x 2560, saída F32): a conta é a do
// in_proj, com o N do parâmetro.
//
// Responsabilidades:
// - contrato da tarefa W8A16 (faixa de colunas de saída, todas as M linhas) e a forma que a distingue da BF16
//   (3 + M acessos com o peso num binding de 1 byte);
// - M = 1..3 (decode): gemv_w8a16_onda_escrita, R linhas por wave e G pedaços de 512 B em voo pelas escolhas de
//   produção do bench da F3-GDN (M = 1: in R1 G5, out R1 G4; M = 2, 3: in R2 G1, out R1 G6);
// - M = 4 (verify do MTP): executar_gdn_densa_w8a16_anel, a mesma conta por linha em anel de cargas (peso, ativação
//   e escala de D passos de 512 B em voo, R = 4 linhas por wave), sem a espera serial da ativação lida da memória
//   global que prendia a pré-carga do peso (ver o @llmdoc da função);
// - forma por vagas do lote (LOTE-PESOS-P2, só M = 4): uma tarefa com V = 2 ou 4 blocos de acessos B1, um por vaga,
//   sobre a mesma faixa do peso; cada onda (V = 4) ou par de ondas (V = 2) roda o mesmo corpo do anel sobre os
//   ponteiros da sua vaga (gdn_densa_w8a16_partes, contrato_gdn_densa_w8a16, executar_gdn_densa_w8a16_anel_partes);
// - M = 16, 32, 64 (prefill em blocos de M tokens): gemm_w8a16_wmma_direta_escrita (a mesma conta WMMA da F3-GDN com
//   o operando A lido da memória global, sem LDS nem barreira: com 4 waves por CTA a barreira por fatia do caminho
//   por LDS dominava), 16 linhas por wave, K inteiro na tarefa. Volta de K de 32 e blocos de até 32 tokens, salvo
//   M = 64 (in_proj e out_proj): um bloco de 64 tokens com volta de 16, respeitando o teto de VGPR do core e lendo
//   o peso uma vez. A carga não temporal não deixa a releitura no L2; o A/B exige varredura antes de cada launch
//   (execucoes/PORTE-395/GDN-INPROJ64/ e A-GDN-OUTPROJ64/);
// - publicação pelo dtype do binding de saída: BF16 RNE (gdn_rne) do valor FP32 com a escala da linha, como a saída
//   das densas BF16 de antes, ou o próprio FP32. No regime a16 da F5 as saídas dos GEMV dentro do bloco ficam FP32:
//   o in_proj qkvzba (a recorrência da F3-GDN lê FP32) e o out_proj (o combine + norma do HC, CORPO 1, lê a saída do
//   bloco em F32; o arredondamento BF16 do a16 é o do hc_combine, não o do out_proj).
//
// Ativação: com M·K·2 B ≤ arena (in_proj M ≤ 3, out_proj M = 1) ela vai para a arena LDS-UNICA, como no bench; acima
// disso a wave lê a ativação direto da memória global (mesmos valores, outro caminho de carga).
//
// Leiaute do peso INT8: o ABI não tem I8; o binding do peso usa TipoDado::FP8 só como largura de 1 byte (MAPA §0). A
// escala é um binding F32 [N] readonly.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por operacoes.h depois dos auxiliares gdn_span/gdn_bf16/gdn_rne, dentro de megakernel::operadores;
//   as primitivas (::f3_gdn) entram no topo do persistente.hip, fora de namespace.
#pragma once


/**
 * Partes da forma por vagas da densa W8A16 (LOTE-PESOS-P2 / B7.3): GEMM com M = 4 e acessos = V · (3 + M), V ∈ {2, 3, 4}.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 em qualquer outra forma
 * @llmdoc Forma por vagas: uma tarefa do lote justaposto que cobre a mesma faixa de colunas do peso para V vagas. Os
 *   acessos são V blocos de 3 + M, cada um igual aos acessos da tarefa B1 da vaga (x, peso, escala e as M saídas), na
 *   ordem das vagas do programa; o peso e a escala são os mesmos em todos os blocos (o contrato confere). Só existe com
 *   M = 4 (verify do MTP nos programas J2, J3 e J4). A tarefa B1 tem 3 + M acessos e nunca casa aqui.
 */
__device__ inline uint32_t gdn_densa_w8a16_partes(const ConfigRuntime& c,const TarefaGPU& t) {
    constexpr uint32_t BLOCO=3u+4u;
    if(t.opcode!=uint32_t(Opcode::GEMM) ||
       (t.acessos_quantidade!=2u*BLOCO && t.acessos_quantidade!=3u*BLOCO && t.acessos_quantidade!=4u*BLOCO) ||
       parametro(c,t,Parametro::M)!=4u)return 0;
    return t.acessos_quantidade/BLOCO;
}

/**
 * Forma W8A16 da tarefa CORPO 4: GEMM com 3 + M acessos (ou a forma por vagas, gdn_densa_w8a16_partes) e peso num
 * binding de 1 byte.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool a tarefa pede a densa W8A16
 * @llmdoc Testada antes da densa BF16 (2 + M acessos). Na forma por vagas o a1 testado é o peso do bloco da primeira
 *   vaga.
 */
__device__ inline bool gdn_densa_w8a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::GEMM) ||
       (t.acessos_quantidade!=3u+uint32_t(parametro(c,t,Parametro::M)) && !gdn_densa_w8a16_partes(c,t)))return false;
    const auto& w=c.acessos[t.acessos_inicio+1];
    return w.buffer<c.nbuffers && c.vinculos[w.buffer].dtype==uint32_t(TipoDado::FP8);
}

/**
 * M admitido pela densa W8A16.
 *
 * @param m linhas de ativação
 * @return bool 1..4 (VALU) ou 16, 32, 64 (WMMA)
 * @llmdoc As primitivas da F3-GDN só existem nessas formas.
 */
__device__ inline bool gdn_densa_w8a16_m(uint64_t m) {
    return (m>=1 && m<=4) || m==16 || m==32 || m==64;
}

/**
 * Contrato de um bloco de acessos da densa GDN W8A16 (CORPO 4): a tarefa B1 inteira ou o bloco de uma vaga da forma
 * por vagas.
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio = primeira coluna de saída, múltiplo de 16; quantidade múltiplo de 16 até 256)
 * @param a primeiro acesso do bloco
 * @param nacessos acessos do bloco (tem de ser 3 + M)
 * @return bool forma e bindings conferem
 * @llmdoc Formas N × K: 16480 × 2560 (in_proj), 2560 × 6144 (out_proj), 10240 × 2560 e 2560 × 2560 (key e value da
 *   PLE). Acessos (3 + M): a0 x BF16 M·K inteiro (início 0), a1 peso INT8 (binding FP8) readonly N·K com o span das
 *   colunas e alinhado a 16 B, a2 escala F32 readonly [N] com o span, a[3+r] saída BF16 ou F32 (in_proj e out_proj)
 *   (r·N + início, quantidade), todas no mesmo buffer M·N. Sem alias físico entre a saída e x/peso. blockDim 128. É o
 *   corpo do contrato B1 de antes, com o bloco e a contagem vindos de quem chama (contrato_gdn_densa_w8a16). As formas
 *   da PLE só estão certas porque PLE_DIM == OCULTO nos modelos suportados; o static_assert do começo prende essa
 *   igualdade na compilação.
 */
__device__ bool contrato_gdn_densa_w8a16_bloco(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* a,
                                               uint32_t nacessos) {
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    const uint64_t q=t.quantidade;
    static_assert(dimensoes_modelo::PLE_DIM==dimensoes_modelo::OCULTO,
        "PLE_DIM != OCULTO: as formas da key e do value da PLE abaixo usam K = OCULTO e N = PLE_DIM, e o despacho do "
        "corpo do in_proj escolhe por K == OCULTO; generalizar para (HC_LARGURA, PLE_DIM) e (OCULTO, PLE_DIM) aqui, em "
        "gdn_densa_bloco (contratos_w8a16_host.h) e nos despachos por K deste arquivo");
    // PLE no a16 (DEVICE-SERVE A4): key HC_LARGURA x OCULTO e value PLE_DIM x OCULTO andam pelo caminho do in_proj
    if(t.opcode!=uint32_t(Opcode::GEMM) ||
       !((n==uint64_t(dimensoes_modelo::GDN_LINHAS_ENTRADA) && k==uint64_t(dimensoes_modelo::OCULTO)) ||
         (n==uint64_t(dimensoes_modelo::OCULTO) && k==uint64_t(dimensoes_modelo::GDN_DIM_V)) ||
         (n==uint64_t(dimensoes_modelo::HC_LARGURA) && k==uint64_t(dimensoes_modelo::OCULTO)) ||
         (n==uint64_t(dimensoes_modelo::PLE_DIM) && k==uint64_t(dimensoes_modelo::OCULTO))) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || !gdn_densa_w8a16_m(m) || t.inicio%16 || !q || q%16 ||
       q>256 || t.inicio+q>n || nacessos!=3+m || blockDim.x!=128u)return false;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       (c.vinculos[a[0].buffer].endereco&15u) ||
       !gdn_span(c,a[1],1,TipoDado::FP8,q*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       c.vinculos[a[1].buffer].imutavel!=1 || c.vinculos[a[1].buffer].elementos!=n*k ||
       (c.vinculos[a[1].buffer].endereco&15u) ||
       !gdn_span(c,a[2],1,TipoDado::F32,q) || inicio(a[2])!=t.inicio ||
       c.vinculos[a[2].buffer].imutavel!=1 || c.vinculos[a[2].buffer].elementos!=n)return false;
    if(a[3].buffer>=c.nbuffers)return false;
    const uint32_t dts=c.vinculos[a[3].buffer].dtype;
    // F32: entrada FP32 da recorrência (in_proj) e saída de bloco F32 lida pelo combine do HC (out_proj)
    if(dts!=uint32_t(TipoDado::BF16) && dts!=uint32_t(TipoDado::F32))return false;
    for(uint64_t r=0;r<m;++r) {
        const auto o=a[3+r];
        if(o.buffer!=a[3].buffer || !gdn_span(c,o,2,TipoDado(dts),q) || inicio(o)!=r*n+t.inicio)return false;
    }
    const auto y=c.vinculos[a[3].buffer],x=c.vinculos[a[0].buffer],w=c.vinculos[a[1].buffer];
    if(y.elementos!=m*n || a[3].buffer==a[0].buffer || a[3].buffer==a[1].buffer || a[3].buffer==a[2].buffer)
        return false;
    const uint64_t yb=y.elementos*(dts==uint32_t(TipoDado::F32) ? 4 : 2);
    return !(y.endereco<x.endereco+x.elementos*2 && x.endereco<y.endereco+yb) &&
           !(y.endereco<w.endereco+w.elementos && w.endereco<y.endereco+yb);
}

/**
 * Intervalos de memória [início, fim) de dois bindings se cruzam.
 *
 * @param c configuração do runtime
 * @param b1 primeiro binding
 * @param b2 segundo binding
 * @return bool os bytes dos dois bindings se sobrepõem
 * @llmdoc Bytes por elemento pelo dtype (F32 e I32 4, BF16 2, FP8 1, I64 8). Usado só pelos contratos da forma por
 *   vagas, para a saída de uma vaga não cruzar a entrada nem a saída de outra.
 */
__device__ inline bool gdn_vinculos_cruzam(const ConfigRuntime& c,uint32_t b1,uint32_t b2) {
    auto bytes=[](const VinculoGPU& v) {
        const uint32_t d=v.dtype;
        return v.elementos*(d==uint32_t(TipoDado::FP8) ? 1u : d==uint32_t(TipoDado::BF16) ? 2u :
                            d==uint32_t(TipoDado::I64) ? 8u : 4u);
    };
    const auto& x=c.vinculos[b1];
    const auto& y=c.vinculos[b2];
    return x.endereco<y.endereco+bytes(y) && y.endereco<x.endereco+bytes(x);
}

/**
 * Contrato da densa GDN W8A16 (CORPO 4): a tarefa B1 (3 + M acessos) ou a forma por vagas (gdn_densa_w8a16_partes).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma e bindings conferem
 * @llmdoc B1: contrato_gdn_densa_w8a16_bloco sobre os acessos da tarefa, como antes. Forma por vagas (LOTE-PESOS-P2):
 *   cada um dos V blocos passa pelo mesmo contrato do bloco, com o dtype da saída igual ao do bloco da primeira vaga
 *   (o executor escolhe a instância por ele); o peso (a1) e a escala (a2) de todo bloco são o mesmo
 *   binding, com o mesmo início e quantidade, do bloco da primeira vaga; a saída de cada vaga não é o buffer nem cruza a
 *   memória da entrada (x) ou da saída de outra vaga. A conta por (linha, m) é a do B1 em todos os blocos
 *   (executar_gdn_densa_w8a16_anel_partes).
 */
__device__ bool contrato_gdn_densa_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t partes=gdn_densa_w8a16_partes(c,t);
    if(!partes)return contrato_gdn_densa_w8a16_bloco(c,t,a,t.acessos_quantidade);
    constexpr uint32_t BLOCO=3u+4u;
    for(uint32_t v=0;v<partes;++v) {
        const AcessoGPU* b=a+v*BLOCO;
        if(!contrato_gdn_densa_w8a16_bloco(c,t,b,BLOCO) ||
           c.vinculos[b[3].buffer].dtype!=c.vinculos[a[3].buffer].dtype)return false;
        for(uint32_t i=1;i<=2;++i)
            if(b[i].buffer!=a[i].buffer || b[i].inicio_lo!=a[i].inicio_lo || b[i].inicio_hi!=a[i].inicio_hi ||
               b[i].quantidade_lo!=a[i].quantidade_lo || b[i].quantidade_hi!=a[i].quantidade_hi)return false;
    }
    // Cruzamento entre vagas só depois de todos os blocos aceitos: os índices de buffer de todo bloco já estão abaixo
    // de nbuffers quando c.vinculos é indexado por eles.
    for(uint32_t v=0;v<partes;++v) {
        const AcessoGPU* b=a+v*BLOCO;
        for(uint32_t u=0;u<partes;++u) {
            if(u==v)continue;
            const AcessoGPU* o=a+u*BLOCO;
            if(b[3].buffer==o[3].buffer || b[3].buffer==o[0].buffer || gdn_vinculos_cruzam(c,b[3].buffer,o[3].buffer) ||
               gdn_vinculos_cruzam(c,b[3].buffer,o[0].buffer))return false;
        }
    }
    return true;
}

/**
 * Publica um valor FP32 (já com a escala da linha) na saída BF16 (RNE) ou F32.
 *
 * @param y saída
 * @param i índice
 * @param v valor
 * @return void
 * @llmdoc O F32 é o próprio valor da primitiva; o BF16 é o gdn_rne de sempre.
 */
__device__ __forceinline__ void gdn_densa_publicar(uint16_t* y,size_t i,float v) { y[i]=gdn_rne(v); }
/** @param y saída F32 @param i índice @param v valor @return void @llmdoc Sem arredondamento. */
__device__ __forceinline__ void gdn_densa_publicar(float* y,size_t i,float v) { y[i]=v; }

/**
 * Densa W8A16 em VALU para M = 1..4: cada wave anda blocos de R linhas da faixa com passo 4R.
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @tparam M linhas de ativação
 * @tparam K largura da entrada
 * @tparam R linhas por wave
 * @tparam G pedaços de 512 B em voo por linha
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16)
 * @return void
 * @llmdoc Ativação na arena LDS-UNICA (f3_gdn::carregar_ativacao, barreira no fim) quando cabe, senão lida da memória
 *   global. Barreira no fim: a arena fica livre para a próxima tarefa da CTA.
 */
template<class S,int M,int K,int R,int G>
__device__ __noinline__ void executar_gdn_densa_w8a16_valu(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const int N=int(parametro(c,t,Parametro::N));
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco);
    const int8_t* w=reinterpret_cast<const int8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    const int onda=int(threadIdx.x>>5),lim=int(t.inicio+t.quantidade);
    auto escrever=[&](int m,int n,float v){gdn_densa_publicar(y,size_t(m)*N+n,v);};
    constexpr bool NA_LDS=uint64_t(M)*K*2<=MK_LDS_COMPART_BYTES;
    if constexpr (NA_LDS) {
        uint16_t* xl=reinterpret_cast<uint16_t*>(mk_lds_compart);
        ::f3_gdn::carregar_ativacao<M,128>(x,K,xl);
        #pragma unroll 1
        for(int n0=int(t.inicio)+onda*R;n0<lim;n0+=4*R)
            ::f3_gdn::gemv_w8a16_onda_escrita<M,R,K,G>(w,esc,xl,n0,lim,escrever);
        __syncthreads();
    } else {
        #pragma unroll 1
        for(int n0=int(t.inicio)+onda*R;n0<lim;n0+=4*R)
            ::f3_gdn::gemv_w8a16_onda_escrita<M,R,K,G>(w,esc,x,n0,lim,escrever);
    }
}

/**
 * Cargas de um passo do anel da densa W8A16 M = 4: o pedaço de 512 B de K das R linhas do bloco, as M ativações do
 * mesmo pedaço e a escala da linha (lane % R) do bloco.
 *
 * @tparam M linhas de ativação
 * @tparam R linhas por wave
 * @llmdoc Um passo = (bloco de R linhas, pedaço p de 512 B). A escala vem no passo para o epílogo do bloco não esperar
 *   uma carga emitida depois das cargas em voo (o vmcnt do gfx11 conta em ordem).
 */
template<int M,int R>
struct GdnDensaAnelPasso {
    ::f3_gdn::v4i32 w[R];     // 16 INT8 do pedaço, linha r
    ::f3_gdn::v4i32 x[M][2];  // 16 BF16 do pedaço, ativação m (duas cargas de 16 B)
    float esc;                // escala da linha l0 + lane % R do bloco
};

/**
 * Densa W8A16 em VALU para M = 4 em anel de cargas: cada wave anda blocos de R linhas da faixa com passo 4R e, em cada
 * bloco, os K/512 pedaços de K; o passo s (bloco s / P, pedaço s % P) tem as suas cargas emitidas D − 1 passos antes.
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @tparam M linhas de ativação
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam R linhas por wave
 * @tparam D passos no anel (D − 1 em voo durante o consumo)
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16)
 * @return void
 * @llmdoc Causa (ISA do executar_gdn_densa_w8a16_valu<S, 4, 2560, 2, 1> e <S, 4, 6144, 1, 6>): com M = 4 a ativação
 *   não cabe na arena e vem da memória global, e o compilador emitia as 2·M cargas de 16 B da ativação de cada pedaço
 *   duas a duas com s_waitcnt vmcnt(0) entre elas (4 idas por pedaço no in_proj, 24 por volta de 6 pedaços no
 *   out_proj), com a carga do peso do pedaço seguinte só depois do consumo: uma ida à DRAM exposta por pedaço e a
 *   ativação relida por bloco de R = 2 (in) e R = 1 (out) linhas, 4 a 8 vezes os bytes do peso em tráfego de cache.
 *   Aqui as cargas de cada passo (R pesos não temporais, 2·M ativações e a escala) saem juntas, D − 1 passos antes do
 *   consumo, num laço desenrolado de D em D (papel fixo de cada buffer, como o f2::anel), e o R = 4 relê a ativação
 *   uma vez a cada 4 linhas. Como o vmcnt conta em ordem, ativação e peso ficam no mesmo anel (a espera pela ativação
 *   do passo s não prende cargas mais novas). Passos além do último (o laço anda de D em D) carregam o último passo
 *   de novo e não gravam: o bloco deles começa em linha ≥ lim. Cercas de agendamento: cada passo do prólogo sai
 *   inteiro antes do seguinte e, no laço, as cargas do passo s + D − 1 saem antes da conta do passo s. Sem elas (ISA
 *   do <float, 4, 2560, 4, 3>, hsaco HSACO-COMBINADO-r1) o prólogo emitia as 16 cargas de ativação dos dois passos
 *   antes de 6 dos 8 pesos e a conta subia acima das cargas novas: o topo de cada volta (D passos) esperava
 *   s_waitcnt vmcnt(2), com quase nada mais em voo, antes de pedir o passo seguinte.
 *   Bits iguais ao gemv_w8a16_onda_escrita<4, R', K, G> (qualquer R', G): cada acumulador (m, linha) começa em +0 e
 *   recebe as mesmas fmaf(peso, ativação, acc) na mesma ordem (pedaço crescente, elemento j crescente; a conversão do
 *   INT8 e do BF16 é a mesma expressão), depois a mesma somar_onda e o produto pela escala da linha; só mudam a ordem
 *   entre acumuladores diferentes e QUANDO cada operando chega. Sem LDS nem barreira (como o caminho global de antes).
 *   LOTE-PESOS-P2: o corpo fica em gdn_densa_w8a16_anel_corpo, chamado por esta função (B1: primeira linha
 *   início + onda·R, passo 4R) e por executar_gdn_densa_w8a16_anel_partes (uma vaga por onda).
 */
template<class S,int M,int K,int R,int D>
__device__ __noinline__ void executar_gdn_densa_w8a16_anel(const ConfigRuntime& c,const TarefaGPU& t);

/**
 * Ponteiro de 64 bits uniforme (readfirstlane das duas metades).
 *
 * @param e endereço (o mesmo em todas as lanes)
 * @return o mesmo endereço, em SGPR
 * @llmdoc Os argumentos (c, t) de um corpo noinline chegam em VGPR; refeito uniforme, o endereço volta a SGPR. É o
 *   `uniforme` que o executar_gdn_densa_w8a16_anel tinha como lambda local, agora usado também pela forma por vagas.
 */
__device__ __forceinline__ uint64_t gdn_uniforme64(uint64_t e) {
    return uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(e))))|
           (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(e>>32))))<<32);
}

/**
 * Ondas por vaga, vaga e posição da wave dentro da vaga na forma por vagas do lote (LOTE-PESOS-P2).
 *
 * @param partes V = 2 ou 4
 * @param por_vaga recebe as ondas por vaga (4 / V: 1 ou 2), uniforme
 * @param vaga recebe a vaga da wave (onda / por_vaga), uniforme
 * @param sub recebe a posição da wave dentro da vaga (onda % por_vaga), uniforme
 * @return void
 * @llmdoc Vaga → onda: V = 4, a onda w calcula a vaga w; V = 2, as ondas 0 e 1 calculam a vaga 0 e as ondas 2 e 3 a
 *   vaga 1. Usada pela densa da GDN e pelos GEMV da QSA e do HC (qsahc_w8a16.h, incluído depois deste arquivo).
 */
__device__ __forceinline__ void onda_da_vaga_lote(uint32_t partes,int& por_vaga,int& vaga,int& sub) {
    const int onda=__builtin_amdgcn_readfirstlane(int(threadIdx.x>>5));
    por_vaga=__builtin_amdgcn_readfirstlane(int(4u/partes));
    vaga=onda/por_vaga;
    sub=onda-vaga*por_vaga;
}

/**
 * Corpo do anel da densa W8A16 M = 4 de uma wave: os blocos de R linhas l_onda, l_onda + passo, ... abaixo de lim e,
 * em cada bloco, os K/512 pedaços de K, com as cargas D − 1 passos à frente do consumo.
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @tparam M linhas de ativação
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam R linhas por wave
 * @tparam D passos no anel
 * @tparam NT carga não temporal do peso (verdadeiro no B1; falso na forma por vagas, que deixa o peso no cache)
 * @param x ativação BF16 [M][K] (uniforme)
 * @param w peso INT8 [N][K] (uniforme)
 * @param esc escala F32 [N] (uniforme)
 * @param y saída [M][N] (uniforme)
 * @param N linhas do peso (passo da saída)
 * @param lane lane da wave
 * @param lim fim (exclusivo) das linhas da tarefa
 * @param l_onda primeira linha do bloco 0 da wave
 * @param passo distância entre blocos seguidos da wave (4R no B1; R ou 2R na forma por vagas)
 * @return void
 * @llmdoc O texto é o do executar_gdn_densa_w8a16_anel de antes da LOTE-PESOS-P2, com 4·R trocado por `passo` nos
 *   três lugares em que aparecia (contagem dos blocos e l0 em carregar e consumir). A cadeia de cada (m, linha) —
 *   acc[m][r] = +0 no pedaço 0, fmaf(peso, ativação, acc) com j = 0..15 e pedaço crescente, somar_onda e o produto pela
 *   escala da linha — não usa l_onda nem passo: eles só escolhem QUAIS linhas a wave percorre.
 */
template<class S,int M,int K,int R,int D,bool NT = true>
__device__ __forceinline__ void gdn_densa_w8a16_anel_corpo(const uint16_t* x,const int8_t* w,const float* esc,S* y,int N,
                                                          int lane,int lim,int l_onda,int passo) {
    static_assert(K%512==0 && D>=2 && R>=1 && (R&(R-1))==0 && R<=32,"anel W8A16: K múltiplo de 512, D ≥ 2, R potência de 2");
    constexpr int P=K/512;
    using V4=::f3_gdn::v4i32;
    using Passo=GdnDensaAnelPasso<M,R>;
    const int blocos=l_onda<lim ? (lim-l_onda+passo-1)/passo : 0;
    const int passos=blocos*P;
    if(!passos)return;
    // Cargas do passo s (s ≥ passos repete o último: endereço válido, nada gravado).
    auto carregar=[&](Passo& q,int s) __attribute__((always_inline)) {
        const int sc=s<passos ? s : passos-1;
        const int b=sc/P,p=sc-b*P,l0=l_onda+passo*b;
        #pragma unroll
        for(int r=0;r<R;++r) {
            const int n=min(l0+r,lim-1);
            q.w[r]=::f3_gdn::carregar_peso<NT>(reinterpret_cast<const V4*>(w+size_t(n)*K)+p*32+lane);
        }
        #pragma unroll
        for(int m=0;m<M;++m) {
            const uint16_t* px=x+size_t(m)*K+size_t(p*32+lane)*16;
            q.x[m][0]=::megakernel::f2::ld<V4>(px);
            q.x[m][1]=::megakernel::f2::ld<V4>(px+8);
        }
        q.esc=::megakernel::f2::ld<float>(esc+min(l0+(lane&(R-1)),lim-1));
    };
    float acc[M][R];
    // Consumo do passo s: as fmaf do pedaço p do bloco b na ordem da primitiva; no último pedaço, o epílogo do bloco.
    auto consumir=[&](const Passo& q,int s) __attribute__((always_inline)) {
        const int b=s/P,p=s-b*P,l0=l_onda+passo*b;
        if(p==0) {
            #pragma unroll
            for(int m=0;m<M;++m)
                #pragma unroll
                for(int r=0;r<R;++r)acc[m][r]=0.f;
        }
        #pragma unroll
        for(int j=0;j<16;++j) {
            float xf[M];
            #pragma unroll
            for(int m=0;m<M;++m) {
                const uint32_t d=uint32_t(q.x[m][j>>3][(j>>1)&3]);
                xf[m]=(j&1) ? __uint_as_float(d&0xFFFF0000u) : __uint_as_float(d<<16);
            }
            #pragma unroll
            for(int r=0;r<R;++r) {
                const float wf=float(int32_t(uint32_t(q.w[r][j>>2])<<(24-8*(j&3)))>>24);
                #pragma unroll
                for(int m=0;m<M;++m)acc[m][r]=__builtin_fmaf(wf,xf[m],acc[m][r]);
            }
        }
        if(p==P-1) {
            #pragma unroll
            for(int r=0;r<R;++r) {
                const int n=l0+r;
                const float e=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(q.esc),r));  // escala[n]
                #pragma unroll
                for(int m=0;m<M;++m) {
                    const float v=::f3_gdn::somar_onda(acc[m][r]);
                    if(lane==0 && n<lim)gdn_densa_publicar(y,size_t(m)*N+n,v*e);
                }
            }
        }
    };
    Passo q[D];
    // Ordem de emissão fixa por passo (prólogo e laço): sem a cerca, o prólogo saía com as ativações dos passos 0 e 1
    // antes dos pesos, e a junção prólogo/volta do laço herdava um s_waitcnt vmcnt(2) no topo de cada volta.
    #pragma unroll
    for(int d=0;d+1<D;++d) {
        carregar(q[d],d);
        __builtin_amdgcn_sched_barrier(0);
    }
    #pragma unroll 1
    for(int s0=0;s0<passos;s0+=D) {
        #pragma unroll
        for(int d=0;d<D;++d) {
            carregar(q[(d+D-1)%D],s0+d+D-1);
            // as cargas do passo s + D − 1 saem antes da primeira espera do passo s (nada da conta sobe acima delas)
            __builtin_amdgcn_sched_barrier(0);
            consumir(q[d],s0+d);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

/**
 * Definição do anel B1 declarado acima (documentação completa na declaração): ponteiros da tarefa, primeira linha
 * início + onda·R e passo 4R entre os blocos da wave.
 *
 * @tparam S tipo da saída @tparam M linhas de ativação @tparam K largura da entrada @tparam R linhas por wave
 * @tparam D passos no anel
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16, forma B1)
 * @return void
 * @llmdoc As mesmas expressões, na mesma ordem, que a função tinha antes de o corpo ir para
 *   gdn_densa_w8a16_anel_corpo.
 */
template<class S,int M,int K,int R,int D>
__device__ __noinline__ void executar_gdn_densa_w8a16_anel(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const int N=__builtin_amdgcn_readfirstlane(int(parametro(c,t,Parametro::N)));
    const uint16_t* x=reinterpret_cast<const uint16_t*>(gdn_uniforme64(c.vinculos[a[0].buffer].endereco));
    const int8_t* w=reinterpret_cast<const int8_t*>(gdn_uniforme64(c.vinculos[a[1].buffer].endereco));
    const float* esc=reinterpret_cast<const float*>(gdn_uniforme64(c.vinculos[a[2].buffer].endereco));
    S* y=reinterpret_cast<S*>(gdn_uniforme64(c.vinculos[a[3].buffer].endereco));
    const int lane=int(threadIdx.x&31u);
    const int onda=__builtin_amdgcn_readfirstlane(int(threadIdx.x>>5));
    const int lim=__builtin_amdgcn_readfirstlane(int(t.inicio+t.quantidade));
    const int l_onda=__builtin_amdgcn_readfirstlane(int(t.inicio))+onda*R;  // primeira linha do bloco 0 da wave
    gdn_densa_w8a16_anel_corpo<S,M,K,R,D>(x,w,esc,y,N,lane,lim,l_onda,4*R);
}

/**
 * Densa W8A16 M = 4 em anel na forma por vagas (LOTE-PESOS-P2): as ondas da CTA repartidas entre as V vagas da tarefa,
 * cada uma com o corpo do anel do B1 sobre os ponteiros da sua vaga.
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @tparam M linhas de ativação (4)
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam R linhas por wave
 * @tparam D passos no anel
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16 na forma por vagas)
 * @param partes V = 2 ou 4 (gdn_densa_w8a16_partes)
 * @return void
 * @llmdoc Vaga → onda: com V = 4 a onda w calcula a vaga w (bloco de acessos w) e percorre todas as linhas da faixa
 *   (primeira linha início, passo R); com V = 2 as ondas 2v e 2v + 1 calculam a vaga v com as linhas início + (w % 2)·R,
 *   passo 2R. Ponteiros por vaga: x = a[v·(3 + M)], y = a[v·(3 + M) + 3]; peso e escala do bloco da vaga, que o contrato
 *   exige iguais aos do bloco 0. A conta de cada (linha, m) é a do B1 (gdn_densa_w8a16_anel_corpo); as V ondas pedem o
 *   mesmo pedaço de peso no mesmo WGP, porque a tarefa inteira roda numa CTA. O peso sai por carga comum (não
 *   temporal desligada), para que as V ondas o reaproveitem no cache.
 */
template<class S,int M,int K,int R,int D>
__device__ __noinline__ void executar_gdn_densa_w8a16_anel_partes(const ConfigRuntime& c,const TarefaGPU& t,
                                                                  uint32_t partes) {
    int por_vaga,vaga,sub;
    onda_da_vaga_lote(partes,por_vaga,vaga,sub);
    if(vaga>=int(partes))return;
    const auto* a=c.acessos+t.acessos_inicio+uint32_t(vaga)*uint32_t(3+M);
    const int N=__builtin_amdgcn_readfirstlane(int(parametro(c,t,Parametro::N)));
    const uint16_t* x=reinterpret_cast<const uint16_t*>(gdn_uniforme64(c.vinculos[a[0].buffer].endereco));
    const int8_t* w=reinterpret_cast<const int8_t*>(gdn_uniforme64(c.vinculos[a[1].buffer].endereco));
    const float* esc=reinterpret_cast<const float*>(gdn_uniforme64(c.vinculos[a[2].buffer].endereco));
    S* y=reinterpret_cast<S*>(gdn_uniforme64(c.vinculos[a[3].buffer].endereco));
    const int lane=int(threadIdx.x&31u);
    const int lim=__builtin_amdgcn_readfirstlane(int(t.inicio+t.quantidade));
    const int l_onda=__builtin_amdgcn_readfirstlane(int(t.inicio))+sub*R;
    gdn_densa_w8a16_anel_corpo<S,M,K,R,D,false>(x,w,esc,y,N,lane,lim,l_onda,por_vaga*R);
}

/**
 * Densa W8A16 por WMMA para M = 16, 32, 64, sem LDS nem barreira (gemm_w8a16_wmma_direta_escrita): blocos de MB
 * tokens; em cada bloco, cada wave anda blocos de 16 linhas do peso com passo 64 (as 4 waves do CTA).
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @tparam M linhas de ativação
 * @tparam MB tokens por passada (o teto de VGPR do core)
 * @tparam K largura da entrada
 * @tparam KC colunas de K por volta da esteira
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16)
 * @return void
 * @llmdoc O operando A vem da memória global (as 4 waves leem a mesma ativação, em geral do L0/L2). Com M > MB o
 *   peso da tarefa (≤ 256 linhas) é relido por bloco de tokens; a conta por elemento é a mesma (a ordem das WMMA
 *   sobre K não depende de MB nem de KC). A/B medido contra o caminho por LDS (esteira com barreira por fatia): ver
 *   execucoes/PORTE-395/INTEG/registro.tsv.
 */
template<class S,int M,int MB,int K,int KC>
__device__ __noinline__ void executar_gdn_densa_w8a16_wmma(const ConfigRuntime& c,const TarefaGPU& t) {
    static_assert(M%MB==0,"blocos inteiros de tokens");
    const auto* a=c.acessos+t.acessos_inicio;
    const int N=int(parametro(c,t,Parametro::N));
    const uint16_t* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco);
    const int8_t* w=reinterpret_cast<const int8_t*>(c.vinculos[a[1].buffer].endereco);
    const float* esc=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco);
    S* y=reinterpret_cast<S*>(c.vinculos[a[3].buffer].endereco);
    const int onda=int(threadIdx.x>>5),lim=int(t.inicio+t.quantidade);
    #pragma unroll 1
    for(int b=int(t.inicio)+16*onda;b<lim;b+=64) {
        #pragma unroll 1
        for(int m0=0;m0<M;m0+=MB) {  // os blocos de tokens relêem logo as mesmas 16 linhas (40 a 96 KB: L0/L2)
            auto escrever=[&](int m,int n,float v){gdn_densa_publicar(y,size_t(m0+m)*N+n,v);};
            ::f3_gdn::gemm_w8a16_wmma_direta_escrita<MB,K,KC,1>(w,esc,x+size_t(m0)*K,b,lim,escrever);
        }
    }
}

/**
 * in_proj (K = 2560) W8A16 pelo M, com a saída do tipo S.
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16)
 * @param m linhas de ativação
 * @return void
 * @llmdoc Escolhas de R/G/NTIL/KC no cabeçalho do arquivo. Também atende key e value da PLE (N = 10240 e 2560): o
 *   N vem do parâmetro, as escolhas são as do in_proj.
 */
template<class S>
__device__ void executar_gdn_densa_w8a16_in(const ConfigRuntime& c,const TarefaGPU& t,uint32_t m) {
    constexpr int K=dimensoes_modelo::OCULTO;
    constexpr int G1=((K/512)%5==0) ? 5 : 4;
    switch(m) {
    case 1: executar_gdn_densa_w8a16_valu<S,1,K,1,G1>(c,t);return;
    case 2: executar_gdn_densa_w8a16_valu<S,2,K,2,1>(c,t);return;
    case 3: executar_gdn_densa_w8a16_valu<S,3,K,2,1>(c,t);return;
    case 4: executar_gdn_densa_w8a16_anel<S,4,K,4,3>(c,t);return;
    case 16: executar_gdn_densa_w8a16_wmma<S,16,16,K,32>(c,t);return;
    case 32: executar_gdn_densa_w8a16_wmma<S,32,32,K,32>(c,t);return;
    default: executar_gdn_densa_w8a16_wmma<S,64,64,K,16>(c,t);return;
    }
}
/**
 * out_proj (K = GDN_DIM_V) W8A16 pelo M, com a saída do tipo S.
 *
 * @tparam S tipo da saída (uint16_t = BF16, float = F32)
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16)
 * @param m linhas de ativação
 * @return void
 * @llmdoc Escolhas de R/G/KC no cabeçalho do arquivo, as mesmas nos dois tipos de saída (a conta não muda).
 */
template<class S>
__device__ void executar_gdn_densa_w8a16_out(const ConfigRuntime& c,const TarefaGPU& t,uint32_t m) {
    constexpr int K=dimensoes_modelo::GDN_DIM_V;
    constexpr int G23=((K/512)%6==0) ? 6 : 4;
    switch(m) {
    case 1: executar_gdn_densa_w8a16_valu<S,1,K,1,4>(c,t);return;
    case 2: executar_gdn_densa_w8a16_valu<S,2,K,1,G23>(c,t);return;
    case 3: executar_gdn_densa_w8a16_valu<S,3,K,1,G23>(c,t);return;
    case 4: executar_gdn_densa_w8a16_anel<S,4,K,4,3>(c,t);return;
    case 16: executar_gdn_densa_w8a16_wmma<S,16,16,K,32>(c,t);return;
    case 32: executar_gdn_densa_w8a16_wmma<S,32,32,K,32>(c,t);return;
    default: executar_gdn_densa_w8a16_wmma<S,64,64,K,16>(c,t);return;
    }
}
/**
 * Despacho da forma por vagas da densa GDN W8A16 (LOTE-PESOS-P2 / B7.3) pelo K e pelo dtype da saída.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16 na forma por vagas)
 * @param partes V = 2, 3 ou 4
 * @return void
 * @llmdoc Mantém o corpo em anel de cargas (R = 4, D = 3, 4 chamadas) para V = 2, 3 e 4 (δ = 0), preservando a pilha
 *   do persistente em 548 B e o paralelismo de leituras de peso por wave.
 */
__device__ __noinline__ void executar_gdn_densa_w8a16_partes(const ConfigRuntime& c,const TarefaGPU& t,uint32_t partes) {
    const bool f32=c.vinculos[c.acessos[t.acessos_inicio+3].buffer].dtype==uint32_t(TipoDado::F32);
    if(parametro(c,t,Parametro::K)==uint64_t(dimensoes_modelo::OCULTO)) {
        if(f32) executar_gdn_densa_w8a16_anel_partes<float,4,dimensoes_modelo::OCULTO,4,3>(c,t,partes);
        else executar_gdn_densa_w8a16_anel_partes<uint16_t,4,dimensoes_modelo::OCULTO,4,3>(c,t,partes);
        return;
    }
    if(f32) executar_gdn_densa_w8a16_anel_partes<float,4,dimensoes_modelo::GDN_DIM_V,4,3>(c,t,partes);
    else executar_gdn_densa_w8a16_anel_partes<uint16_t,4,dimensoes_modelo::GDN_DIM_V,4,3>(c,t,partes);
}

/**
 * Despacho da densa GDN W8A16 pela forma (in_proj K = 2560 ou out_proj K = 6144), pelo M e pelo dtype da saída.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_gdn_densa_w8a16)
 * @return void
 * @llmdoc As duas formas publicam BF16 ou F32 pelo dtype do binding de saída (a3). A forma por vagas (LOTE-PESOS-P2,
 *   contrato já aceito: acessos ≠ 3 + M só nela, com M = 4) vai antes a executar_gdn_densa_w8a16_partes.
 */

__device__ void executar_gdn_densa_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    if(t.acessos_quantidade!=3u+m) { executar_gdn_densa_w8a16_partes(c,t,t.acessos_quantidade/(3u+m)); return; }
    const bool f32=c.vinculos[c.acessos[t.acessos_inicio+3].buffer].dtype==uint32_t(TipoDado::F32);
    if(parametro(c,t,Parametro::K)==uint64_t(dimensoes_modelo::OCULTO)) {
        if(f32) executar_gdn_densa_w8a16_in<float>(c,t,m);
        else executar_gdn_densa_w8a16_in<uint16_t>(c,t,m);
        return;
    }
    if(f32) executar_gdn_densa_w8a16_out<float>(c,t,m);
    else executar_gdn_densa_w8a16_out<uint16_t>(c,t,m);
}
