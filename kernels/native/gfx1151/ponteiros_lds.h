// PONTEIROS (P2-CANDIDATOS §202; P5-ATT-2 da §30, alvo #3 da ATT-TAREFA §196): tira do
// início dos corpos do caminho crítico as cadeias de ponteiro dependentes  t.acessos_inicio -> acessos[k].buffer/inicio
// -> vinculos[buffer].endereco -> 1º dado. Os descritores (acessos e vínculos) são imutáveis no lançamento (o HOST os
// grava antes; preparar_vinculo só reescreve `elementos`, que aqui não é lido), então podem ser lidos ANTES da acquire
// dos pais: a wave 1, ociosa enquanto a wave 0 faz o poll das bandeiras (calib_cadeia_esperar), carrega, uma lane por
// acesso, o endereço do vínculo e o início de cada acesso da tarefa corrente e os deixa na LDS. Nenhum dado produzido
// por pai é lido antes da acquire: só endereços. A barreira do fim do poll publica a tabela para a wave 0.
//
// Tabela COMPLETA ou vazia: n = acessos_quantidade se todos os acessos cabem (<= PTR_N) e têm buffer < nbuffers; senão
// n = 0. Os corpos escolhidos são duplicados por template<bool TAB>: o despachante (wrapper com o nome de antes) chama
// a instância TAB=true só se t é a tarefa da tabela (&t == mk_ptr_t, comparação de endereço, sem carga) e n != 0; a
// instância TAB=true lê endereço/início do acesso k direto da tabela (k < acessos_quantidade pelo contrato do corpo,
// já conferido pelo validador); a TAB=false é o texto de antes. Mesmos endereços, mesmas cargas de dados, mesmas
// contas: bits idênticos por construção. Nos kernels sem a tabela do poll (corpo isolado, callers QSA do ATOM), a
// tabela é zerada no início (mk_ptr_t nulo) e os corpos seguem o texto de antes.
//
// Bits (só o módulo GPU):
//   2 GDN  — FATIA/ATUALIZAR (executar_gdn_fatia) e CONV G1 (executar_conv_prep_g1);
//   4 DENSA — ponteiros x/w/saída da densa direta (slots do PROF-TAREFA na linha do descritor -> tabela).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395 F4: no gfx1151 (wave32) o preencher é de uma wave com 2 acessos por lane (ver a função).
#pragma once
#include <cstdint>
#include "runtime_hip.h"

#if defined(__HIP_DEVICE_COMPILE__)
namespace megakernel::ponteiros_lds {
inline constexpr uint32_t PTR_N=64;           // acessos 0..63 da tarefa (uma lane da wave 1 por acesso)
__shared__ const TarefaGPU* mk_ptr_t;         // &c.tarefas[tarefa] da tabela (nulo = sem tabela)
__shared__ uint32_t mk_ptr_n;                 // acessos na tabela (0 = vazia)
__shared__ uint64_t mk_ptr_e[PTR_N];          // vinculos[acessos[acessos_inicio+k].buffer].endereco
__shared__ uint64_t mk_ptr_i[PTR_N];          // inicio(acessos[acessos_inicio+k])
__shared__ uint32_t mk_ptr_b[PTR_N];          // acessos[acessos_inicio+k].buffer

// Thread 0, antes de qualquer corpo/validador do kernel (LDS não inicializada); seguida de barreira.
__device__ __forceinline__ void zerar() { mk_ptr_n=0; mk_ptr_t=nullptr; }

/**
 * Tabela PONTEIROS da tarefa t, preenchida por uma wave durante o poll dos pais (só descritores imutáveis).
 *
 * @param c configuração do lançamento
 * @param t tarefa corrente
 * @param l índice da thread no papel "wave 1" do despacho (threadIdx - 64, 0..63)
 * @return void
 * @llmdoc PORTE-395 F4 (gfx1151, wave32): o papel é de UMA wave (l < 32, a wave 2 do bloco) com os acessos k = l e
 *   l + 32, para o ballot do "algum ruim" e a gravação final da lane 0 continuarem numa wave só; l >= 32 sai.
 */
__device__ __forceinline__ void preencher(const ConfigRuntime& c,const TarefaGPU& t,uint32_t l) {
    constexpr uint32_t ONDA=32,ITENS=PTR_N/ONDA;
    if(l>=ONDA) return;
    const uint32_t ai=__builtin_amdgcn_readfirstlane(t.acessos_inicio);
    const uint32_t aq=__builtin_amdgcn_readfirstlane(t.acessos_quantidade);
    // PAR-SATURADO (AUDITORIA-FLAT-SC1 §4 #6): acessos e vínculos (do frame, depois da barreira de residência) por
    // ponteiro global, sem flat (que conta também no lgkmcnt e junta a espera com o ds_write da tabela).
    typedef const __attribute__((address_space(1))) AcessoGPU* GA;
    typedef const __attribute__((address_space(1))) uint64_t* GE;
    const uint32_t nb=c.nbuffers; const auto* const vin=c.vinculos;
    bool ruim_lane=false;
    #pragma unroll
    for(uint32_t s=0;s<ITENS;++s) {
        const uint32_t k=l+ONDA*s;
        const bool dentro=k<aq && k<PTR_N;
        uint32_t b=0;uint64_t ini=0,e=0;
        if(dentro) {
            const GA a=(GA)(c.acessos+(uint64_t(ai)+k));
            b=a->buffer;ini=uint64_t(a->inicio_lo)|(uint64_t(a->inicio_hi)<<32);
        }
        const bool ruim=dentro && b>=nb;
        if(dentro && !ruim) e=*(GE)&vin[b].endereco;
        ruim_lane|=ruim;
        if(dentro) { mk_ptr_e[k]=e;mk_ptr_i[k]=ini;mk_ptr_b[k]=b; }
    }
    const bool algum_ruim=__builtin_amdgcn_ballot_w32(ruim_lane)!=0;
    if(l==0) { mk_ptr_n=algum_ruim || aq>PTR_N ? 0u : aq;mk_ptr_t=&t; }
}
// t é a tarefa da tabela completa (sem carga global: endereço de t e duas leituras da LDS).
__device__ __forceinline__ bool corrente(const TarefaGPU& t) { return &t==mk_ptr_t && mk_ptr_n!=0; }

}  // namespace megakernel::ponteiros_lds
#endif

// Cabeçalho do corpo duplicado e despachante (wrapper com o nome e a assinatura de antes). Na instância TAB=true os
// ponteiros vêm da tabela; TAB é constante do template, então o ramo morto some. As instâncias são fora de linha e o
// despachante em linha: a escolha acontece antes da entrada, sem que t.acessos_inicio/c.acessos (só usados pela
// instância TAB=false) subam para antes do desvio e o atrasem. Sem o bit: o texto de antes.
#define MK_PV_E(k) (::megakernel::ponteiros_lds::mk_ptr_e[k])
#define MK_PV_I(k) (::megakernel::ponteiros_lds::mk_ptr_i[k])
#define MK_PV_B(k) (::megakernel::ponteiros_lds::mk_ptr_b[k])
#if defined(__HIP_DEVICE_COMPILE__)
#define MK_PV_GDN_FUNC(nome) template<bool TAB> __device__ __attribute__((noinline)) void nome##_pv(const ConfigRuntime& c,const TarefaGPU& t)
#define MK_PV_GDN_DESP(nome) __device__ __forceinline__ void nome(const ConfigRuntime& c,const TarefaGPU& t) { \
    if(::megakernel::ponteiros_lds::corrente(t)) nome##_pv<true>(c,t); else nome##_pv<false>(c,t); }
#define MK_PV_GDN_END(k) (TAB ? MK_PV_E(k) : c.vinculos[a[k].buffer].endereco)
#define MK_PV_GDN_INI(k) (TAB ? MK_PV_I(k) : inicio(a[k]))
#define MK_PV_GDN_BF16(k) (TAB ? reinterpret_cast<uint16_t*>(MK_PV_E(k))+MK_PV_I(k) : gdn_bf16(c,a[k]))
// r73_i32(c,ctl[j]) com ctl = a + deslocamento: o índice do acesso é a diferença de ponteiros (sem carga).
#define MK_PV_GDN_R73(ctl,j) (TAB ? reinterpret_cast<const int32_t*>(MK_PV_E(uint32_t((ctl)-a)+(j)))+MK_PV_I(uint32_t((ctl)-a)+(j)) \
                                  : r73_i32(c,ctl[j]))
#else
#define MK_PV_GDN_FUNC(nome) __device__ void nome(const ConfigRuntime& c,const TarefaGPU& t)
#define MK_PV_GDN_DESP(nome)
#define MK_PV_GDN_END(k) c.vinculos[a[k].buffer].endereco
#define MK_PV_GDN_INI(k) inicio(a[k])
#define MK_PV_GDN_BF16(k) gdn_bf16(c,a[k])
#define MK_PV_GDN_R73(ctl,j) r73_i32(c,ctl[j])
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define MK_PV_DENSA_FUNC(nome) template<bool TAB> __device__ __attribute__((noinline)) void nome##_pv(const ConfigRuntime& c,const TarefaGPU& t)
#define MK_PV_DENSA_DESP(nome) __device__ __forceinline__ void nome(const ConfigRuntime& c,const TarefaGPU& t) { \
    if(::megakernel::ponteiros_lds::corrente(t)) nome##_pv<true>(c,t); else nome##_pv<false>(c,t); }
#define MK_PV_DENSA_BASE(k) (TAB ? MK_PV_E(k) : pt::base(t,k))
#define MK_PV_DENSA_PTI(T_,k) (TAB ? reinterpret_cast<T_*>(MK_PV_E(k))+MK_PV_I(k) : pt::ptr_inicio<T_>(t,k))
#else
#define MK_PV_DENSA_FUNC(nome) __device__ void nome(const ConfigRuntime& c,const TarefaGPU& t)
#define MK_PV_DENSA_DESP(nome)
#define MK_PV_DENSA_BASE(k) pt::base(t,k)
#define MK_PV_DENSA_PTI(T_,k) pt::ptr_inicio<T_>(t,k)
#endif
