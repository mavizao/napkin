// Operadores de dispositivo; o laço do programa estático e os atomics pertencem a persistente.hip/despacho_r57.h.
//
// Responsabilidades:
// - validar_tarefa: contrato de cada tarefa na admissão (faixas de CORPO, formas próprias e o laço genérico de
//   acessos), DESCRITOR_INVALIDO quando não vale;
// - executar: despacho de cada tarefa admitida para o corpo da sua forma (GDN, PLE, QSA, MoE, saída e HC);
// - auxiliares comuns dos corpos (carga por tipo, FP8, arredondamento BF16, LDS da união).
// @package megakernel.native.gfx1151
// @llmdoc Incluído por persistente.hip. As formas do PORTE-395 (INTEG, DEVICE-SERVE, ENGRAM-SERVE) têm seletor e
//   contrato próprios, chamados aqui antes do laço genérico quando gravam um tipo que ele recusa (BF16).
#pragma once
#include "constantes_producao.h"  // valores de produção do alvo (D-MI300-29)
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "dimensoes_modelo.h"  // dimensões do modelo servido (hidden, cabeças, experts, HC, vocabulário)
// U2: o CORE composto publica BF16 nos residuais HC como o CORE r2 (MK_HC_RESIDUAL_BF16).
// U3-GDN: camada GDN de decode na lista composta do bloco HC (CORPO 3..12).
// U5-MoE: camada MoE na lista composta (CORPO 40..59); exige U3 (HC+GDN).
// R54: normas PLE norm_key/norm_conv na árvore HC e GDN_GATE na árvore Triton (D-R32-1).
// U3b: no composto o UPDATE T1 tiled records e escolhido pela FORMA da tarefa
// (CORPO 9 com 15 acessos, TAMANHO=1, CAP16) e o MACDECAY T4 pelas demais; os
// perfis globais T1 (que trocam o corpo de todas as tarefas) continuam recusados.
// U3b-PLE: PLE da camada 1 no composto U3 (CORPO 13..19).
// U3b (recursos do child unico): so o binario composto muda a alocacao de
// LDS/scratch e o desenrolamento dos lacos volatile; valores, ordem das somas e
// arredondamentos sao os mesmos. Os demais binarios conservam o texto anterior.
// Area LDS compartilhada entre corpos de tarefa (uma tarefa por vez por CTA).
#define MK_LDS_CORPO_F32(nome,deslocamento,n) float* nome=lds_corpo_f32()+(deslocamento)
// R35 (opt-in --lds-uniao-composta, so no composto completo): LDS em uniao por
// fases. O scheduler executa uma tarefa por vez por CTA e separa tarefas com
// __threadfence+__syncthreads; logo os arrays __shared__ de corpos distintos
// nunca coexistem. Duas regioes:
//  - EXTERNA: copias ABI dos callers QSA (qsa_*_corpo), vivas enquanto o
//    caller chama executar()/executar_qsa();
//  - FOLHA: corpos que nao chamam outro corpo com LDS (area U3b, atencao QSA,
//    pooling QSA, radix QSA). Corpos folha de opcodes distintos se sobrepoem.
// Valores, ordem das somas e arredondamentos sao os mesmos; muda so o endereco
// LDS de cada array. Sem o opt-in o texto anterior e mantido (#else literal).
// R35: o staging K em fatias usa o seed da MFMA (so na configuracao Original).
#define MK_LDS_REGIAO_(regiao,limite,tipo,nome,desl,n) \
    static_assert((desl)%alignof(tipo)==0 && (desl)+sizeof(tipo)*(n)<=(limite),"LDS union: outside the region"); \
    tipo (&nome)[n]=*reinterpret_cast<tipo(*)[n]>(::megakernel::operadores::regiao()+(desl))
#define MK_LDS_REGIAO_VAR_(regiao,limite,tipo,nome,desl) \
    static_assert((desl)%alignof(tipo)==0 && (desl)+sizeof(tipo)<=(limite),"LDS union: outside the region"); \
    tipo& nome=*reinterpret_cast<tipo*>(::megakernel::operadores::regiao()+(desl))
#define MK_LDS_FOLHA(tipo,nome,desl,n) MK_LDS_REGIAO_(lds_folha,::megakernel::operadores::LDS_FOLHA_BYTES,tipo,nome,desl,n)
#define MK_LDS_FOLHA_VAR(tipo,nome,desl) MK_LDS_REGIAO_VAR_(lds_folha,::megakernel::operadores::LDS_FOLHA_BYTES,tipo,nome,desl)
#define MK_LDS_EXTERNA(tipo,nome,desl,n) MK_LDS_REGIAO_(lds_externa,::megakernel::operadores::LDS_EXTERNA_BYTES,tipo,nome,desl,n)
#define MK_LDS_EXTERNA_VAR(tipo,nome,desl) MK_LDS_REGIAO_VAR_(lds_externa,::megakernel::operadores::LDS_EXTERNA_BYTES,tipo,nome,desl)
#include "anel_cargas_f2.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include "runtime_hip.h"
#include "vinculo_gguf.h"
#include "dpp_red.h"  // DPP-RED (P2 §184)
// PARAM-FALLBACK (AUD-A, §132 item 2; só DIAGNÓSTICO, nunca produção): falhar() de persistente.hip, declarado aqui para
// que a busca linear de parametro() aborte o child na 1ª entrada, com a tarefa no latch.
// CABECA-PODA (§164): o refazer da cabeça do draft recusa lista fora de faixa (dado vivo) com DESCRITOR_INVALIDO.
namespace { __device__ __noinline__ void falhar(const megakernel::ConfigRuntime&, megakernel::ErroRuntime, uint32_t); }
// PAR-SATURADO (RESGATE-CLASSE item 2; PAR-ANTECIPADO.md §8–§9): no gfx950 só no kernel da classe de forma 16 (t4c0,
// B4), escolha por classe sem flag (D-MI350-9). mk_par_carregar em lotes de 16 cargas incondicionais por ponteiro global
// (TarefaGPU e c.parametros na mesma ida) e PONTEIROS da wave 1 por ponteiro global. Demais classes do gfx950: o texto
// de antes. L25 (Lote 2 gfx942): o gfx942 não tem classes de forma; o item entra nos dois módulos (core e core_b2alt),
// em todas as formas, e o A/B 7 formas decide (restrição por classe só se o B4 ganhar e outra forma perder).
#include "ponteiros_lds.h"  // PONTEIROS (§202): ponteiros do corpo resolvidos no poll
#include "prof_tarefa.h"  // PROF-TAREFA: descritor resolvido (slots na cópia GPU da tarefa)

// P2-DRAFT (só medição, MK_PERFIL_SALTO=3): até 4 marcas de tempo dentro do corpo (thread 0), gravadas no registro do
// perfil no lugar do detalhe da admissão (despacho_r57.h). Sem o nível 3 a macro some (ISA de produção igual).
#if defined(MK_PERFIL_TAREFAS) && defined(MK_PERFIL_SALTO) && MK_PERFIL_SALTO>=3 && defined(__HIP_DEVICE_COMPILE__)
namespace megakernel::operadores { __shared__ uint64_t mk_pf_corpo_marcas[4]; }
#define MK_MARCA_CORPO(i) do { if (!threadIdx.x) ::megakernel::operadores::mk_pf_corpo_marcas[i]=uint64_t(wall_clock64()); } while (0)
// PROF-TAREFA (só medição): marca depois de esperar todas as cargas em voo da wave (fim da cadeia de descritores).
#define MK_MARCA_CORPO_ESPERA(i) do { __builtin_amdgcn_s_waitcnt(0); MK_MARCA_CORPO(i); } while (0)
// P4-PIPELINE (só perfil-salto 3): marca depois que o valor v (acumulador do corpo) está pronto; o asm vazio com v
// como entrada impede que a leitura do relógio suba para antes das cargas/MFMA que produzem v.
#define MK_MARCA_CORPO_DEP(i,v) do { asm volatile("" :: "v"(v)); MK_MARCA_CORPO(i); } while (0)
#if MK_PERFIL_SALTO>=4
// Nível 4: as 4 marcas vão para dentro do radix do seletor (MK_MARCA_RADIX); as do corpo do seletor somem.
#define MK_MARCA_RADIX(i) MK_MARCA_CORPO(i)
#define MK_MARCA_SELETOR(i) do {} while (0)
#endif
#else
#define MK_MARCA_CORPO(i) do {} while (0)
#define MK_MARCA_CORPO_ESPERA(i) do {} while (0)
#define MK_MARCA_CORPO_DEP(i,v) do {} while (0)
#endif
#if !defined(MK_MARCA_RADIX)
#define MK_MARCA_RADIX(i) do {} while (0)
#define MK_MARCA_SELETOR(i) MK_MARCA_CORPO(i)
#endif
// Marcas de relógio do despacho (DESPACHO-GFX950/DESPACHO-DIRETO, só medição): vazias no core de produção.
#define MK_DD_F_ESPERA(modo,i) do {} while (0)
#define MK_DD_F_TODAS(modo,i) do {} while (0)
#define MK_DD_F_VAZIA(modo,i) do {} while (0)
#define MK_DD_MARCA(i) do {} while (0)
#define MK_DD_F(modo,i) do {} while (0)
// DESCRITOR-COMPACTO (só medição): modo 5 = marcas do laço do modo 1 ([0] laço, [2] antes da chamada do corpo) e,
// dentro dos corpos MoE do gfx950, [3] com os ponteiros dos acessos prontos (fim da cadeia t -> acessos -> vínculos) e
// [1] com o dado dependente do descritor pronto (id/catálogo do expert). MK_DD5(i,v): grava depois de v pronto.
#define MK_DD5(i,v) do {} while (0)
#define MK_DD_CHAMAR(chamada) do { MK_DD_MARCA(1); MK_DD_F_VAZIA(1,2); MK_DD_F_VAZIA(2,2); chamada; MK_DD_MARCA(2); } while (0)
namespace megakernel::operadores {
__device__ uint64_t unir(uint32_t lo, uint32_t hi) { return uint64_t(lo) | (uint64_t(hi) << 32); }
__device__ uint64_t inicio(const AcessoGPU& a) { return unir(a.inicio_lo, a.inicio_hi); }
__device__ uint64_t tamanho(const AcessoGPU& a) { return unir(a.quantidade_lo, a.quantidade_hi); }
}  // namespace megakernel::operadores
#include "parametros_lds.h"
namespace megakernel::operadores {
// F2: tabela direta da tarefa corrente (preenchida na espera da entrada do programa estático; ver parametros_lds.h).
__shared__ const TarefaGPU* mk_par_tarefa;
__shared__ uint64_t mk_par_presente;
__shared__ uint64_t mk_par_valor[parametros_lds::IDS];
__device__ __noinline__ void mk_par_carregar(const ConfigRuntime& c,const TarefaGPU& t) {
    uint64_t presente=0;
    // PAR-SATURADO (AUDITORIA-FLAT-SC1 §4 #3): a mesma regra de parametros_lds::preencher (ordem da lista, primeiro id
    // vence, id >= IDS para e desliga), com as cargas de um lote de 16 incondicionais (índice limitado a n-1) e por
    // ponteiro global: uma espera por lote em vez de uma por parâmetro. TarefaGPU e lista são do
    // frame (escritas pelo HOST antes do lançamento); só a forma das cargas muda.
    bool ok=true;
    {
        typedef const __attribute__((address_space(1))) TarefaGPU* GT;
        typedef const __attribute__((address_space(1))) ParametroGPU* GP;
        const GT gt=(GT)&t;
        const ParametroGPU* const par=c.parametros;  // junto com a TarefaGPU (independentes): uma espera
        const uint32_t pi=gt->parametros_inicio, n=gt->parametros_quantidade;
        asm volatile("" :: "v"(pi),"v"(n),"v"(par));
        const GP lista=(GP)(par+pi);
        constexpr uint32_t L=16;
        for(uint32_t b=0;b<n && ok;b+=L) {
            uint32_t id[L],lo[L],hi[L];
            #pragma unroll
            for(uint32_t k=0;k<L;++k) {
                const uint32_t i=b+k<n ? b+k : n-1u;
                id[k]=lista[i].id; lo[k]=lista[i].valor_lo; hi[k]=lista[i].valor_hi;
            }
            #pragma unroll
            for(uint32_t k=0;k<L;++k) {
                if(!ok || b+k>=n) continue;
                if(id[k]>=parametros_lds::IDS) { ok=false; continue; }
                if(!((presente>>id[k])&1u)) {
                    mk_par_valor[id[k]]=uint64_t(lo[k])|(uint64_t(hi[k])<<32);
                    presente|=uint64_t(1)<<id[k];
                }
            }
        }
    }
    mk_par_presente=presente;
    mk_par_tarefa=ok ? &t : nullptr;
}
__device__ uint64_t parametro(const ConfigRuntime& c, const TarefaGPU& t, Parametro id, uint64_t padrao=0) {
    if (&t==mk_par_tarefa) return parametros_lds::consultar(mk_par_valor,mk_par_presente,uint32_t(id),padrao);
    for (uint32_t i=0; i<t.parametros_quantidade; ++i) {
        const auto p = c.parametros[t.parametros_inicio+i];
        if (p.id == static_cast<uint32_t>(id)) return unir(p.valor_lo, p.valor_hi);
    }
    return padrao;
}
// PROF-TAREFA bit 4 (parâmetros em lote): N parametro() da tarefa corrente com UMA leitura de mk_par_tarefa e de
// mk_par_presente e as N leituras de valor juntas (cada parametro() inlinado relê os dois e espera a LDS antes do
// próximo). Mesmos valores: com &t == mk_par_tarefa é a consulta de parametro(); senão, o próprio parametro().
template<uint32_t N>
__device__ __forceinline__ void parametros_lote(const ConfigRuntime& c,const TarefaGPU& t,const Parametro (&ids)[N],
                                                uint64_t (&v)[N]) {
    if (&t==mk_par_tarefa) {
        const uint64_t presente=mk_par_presente;
        #pragma unroll
        for (uint32_t k=0;k<N;++k) v[k]=parametros_lds::consultar(mk_par_valor,presente,uint32_t(ids[k]),0);
    } else {
        #pragma unroll
        for (uint32_t k=0;k<N;++k) v[k]=parametro(c,t,ids[k]);
    }
}
// PROF-TAREFA bit 16 (CORPO em linha no despacho): o laço R57 e executar() leem CORPO 2-3 vezes por tarefa, cada vez
// uma chamada real a parametro() e outra a faixa_corpo() (s_swappc, longe no código). Aqui a consulta da tabela F2 da
// tarefa corrente fica em linha (mesmo valor; fora da tabela, o próprio parametro()).
__device__ __forceinline__ uint64_t corpo_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    if (&t==mk_par_tarefa) return parametros_lds::consultar(mk_par_valor,mk_par_presente,uint32_t(Parametro::CORPO),0);
    return parametro(c,t,Parametro::CORPO);
}
#define MK_PT_CORPO(c,t) ::megakernel::operadores::corpo_tarefa(c,t)
__device__ float carregar(const VinculoGPU& b, uint64_t i) {
    if (gguf_vinculos::tipo(b.dtype)) return gguf_vinculos::carregar(b,i);
    if (b.dtype == uint32_t(TipoDado::F32)) return reinterpret_cast<const float*>(b.endereco)[i];
    uint32_t bits = uint32_t(reinterpret_cast<const uint16_t*>(b.endereco)[i]) << 16;
    return __uint_as_float(bits);
}
__device__ float fp8(uint8_t v) {
    int e=(v >> 3)&15, m=v&7;
    float x = e == 0 ? m*0.001953125f : (1.0f+m*0.125f)*ldexpf(1.0f, e-7);
    if (e == 15 && m == 7) x = __uint_as_float(0x7fc00000u);
    return v&128 ? -x : x;
}
__device__ float arredondar_bf16(float x) {
    uint32_t bits=__float_as_uint(x);
    bits += 0x7fffu + ((bits >> 16)&1u);
    return __uint_as_float(bits & 0xffff0000u);
}
// R54: truncf F32->BF16 do Triton (RNE; NaN -> 0x7FFF0000 como o select do LLIR).
__device__ __forceinline__ float rne_bf16_triton(float x) {
    return x!=x ? __uint_as_float(0x7fff0000u) : arredondar_bf16(x);
}
// R38 (scratch): produto/soma F32 materializados sem contracao FMA e sem
// memoria volatile. O pragma tira o flag `contract` destas instrucoes; o
// resultado e o mesmo de gravar/ler o valor F32 numa area volatile.
__device__ __forceinline__ float mul_f32_isolado(float x,float y) {
#pragma clang fp contract(off)
    return x*y;
}
__device__ __forceinline__ float somar_f32_isolado(float x,float y) {
#pragma clang fp contract(off)
    return x+y;
}
// R38: arvore estridada de 2^L folhas (distancias 2^(L-1)..1, sempre
// esquerda+direita: p[i]=p[i]+p[i+d]) acumulada em fluxo. A folha k do fluxo
// e o indice bitreverso_L(k): os irmaos de cada nivel chegam em sequencia, a
// esquerda primeiro, e cada soma pendente fica num registrador (indice
// estatico apos o unroll). Mesmas somas, mesmos operandos e mesma ordem de
// cada soma da arvore em memoria; sem area privada de 2^L floats.
template<uint32_t L>
__device__ __forceinline__ uint32_t indice_bitreverso(uint32_t k) {
    return __builtin_bitreverse32(k)>>(32u-L);
}
template<uint32_t L>
struct ArvoreFluxo {
    float pendente[L];
    float total;
    __device__ __forceinline__ void empurrar(uint32_t k,float v) {
#pragma unroll
        for(uint32_t nivel=0;nivel<L;++nivel) {
            if(!((k>>nivel)&1u)) { pendente[nivel]=v; return; }
            v=somar_f32_isolado(pendente[nivel],v);
        }
        total=v;
    }
};
__device__ bool tipo_float(const VinculoGPU& b) {
    return b.dtype == uint32_t(TipoDado::F32) || b.dtype == uint32_t(TipoDado::BF16) || gguf_vinculos::valido(b);
}
__device__ float sigmoid(float x) {
    // Forma estavel para entradas negativas extremas.
    if (x >= 0) return 1.0f/(1.0f+expf(-x));
    float e=expf(x); return e/(1.0f+e);
}
__device__ float sigmoid_triton(float x) {
    // tl.sigmoid Original (triton/language/standard.py:49) = 1/(1+exp(-x));
    // tl.exp baixa no gfx942 para exp2(x*log2e). Mesma forma literal já usada
    // em HC_ATIVAR BF16 e GDN_GATE BF16; sem ramo estável por sinal.
    return 1.0f/(1.0f+exp2f((0.0f-x)*0x1.715476p+0f));
}
__device__ float ler_float(const ConfigRuntime& c, const AcessoGPU& a, uint64_t i) {
    return carregar(c.vinculos[a.buffer],inicio(a)+i);
}
__device__ float* saida_float(const ConfigRuntime& c, const AcessoGPU& a) {
    return reinterpret_cast<float*>(c.vinculos[a.buffer].endereco)+inicio(a);
}
// Somente o CORE HC optado publica BF16; F32 legado conserva a matemática.
__device__ void gravar_hc(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i,float x) {
    if(c.vinculos[a.buffer].dtype==uint32_t(TipoDado::BF16)) {
        reinterpret_cast<uint16_t*>(c.vinculos[a.buffer].endereco)[inicio(a)+i]=
            uint16_t(__float_as_uint(arredondar_bf16(x))>>16);
        return;
    }
    saida_float(c,a)[i]=x;
}
__device__ bool faixa_float(const ConfigRuntime& c, const AcessoGPU& a, uint32_t modo, uint64_t n) {
    return a.modo == modo && tamanho(a) == n && n && tipo_float(c.vinculos[a.buffer]);
}
__device__ bool gemm_expert(const ConfigRuntime& c, const TarefaGPU& t) {
    return parametro(c,t,Parametro::SLOT,UINT64_MAX)!=UINT64_MAX;
}
__device__ VinculoGPU resolver_expert(const ConfigRuntime& c, const AcessoGPU& peso, int64_t expert) {
    auto b=c.vinculos[peso.buffer];
    b.endereco=c.enderecos_experts && expert>=0 && expert<dimensoes_modelo::EXPERTS ?
        c.enderecos_experts[uint64_t(peso.buffer)*dimensoes_modelo::EXPERTS+expert] : 0;
    return b;
}
// U3b (recursos LDS): uma area para corpos com vidas disjuntas. O scheduler
// separa tarefas com __threadfence+__syncthreads; reconstrucao GDN (fase 0) e
// MOE_ROTEAR usam a mesma area em vez de arrays proprios (-5120 B de LDS).
// R35: tamanhos em bytes. EXTERNA = maior caller QSA (qsa_projecao_corpo: tile
// 1024 + v 72 + a 576 + p 36 + t 128, com alinhamentos = 1856). FOLHA = maior
// corpo folha: atencao QSA split64 com staging K em fatias de 64 (7320 B, com den_classe R31);
// cobre a area U3b (768 floats), o pooling (2064) e o radix (1064).
inline constexpr uint32_t LDS_EXTERNA_BYTES=1856;
inline constexpr uint32_t LDS_FOLHA_BYTES=7320;
static_assert(LDS_FOLHA_BYTES>=768*sizeof(float),"FOLHA covers area U3b");
__device__ inline unsigned char* lds_uniao() {
    __shared__ __attribute__((aligned(16))) unsigned char area_uniao[LDS_EXTERNA_BYTES+LDS_FOLHA_BYTES];
    return area_uniao;
}
__device__ inline unsigned char* lds_externa() { return lds_uniao(); }
__device__ inline unsigned char* lds_folha() { return lds_uniao()+LDS_EXTERNA_BYTES; }
__device__ inline float* lds_corpo_f32() {
    return reinterpret_cast<float*>(lds_folha());
}
} // namespace megakernel::operadores

// Os módulos usam somente os helpers acima; namespaces não ficam aninhados.
#include "operacoes_ple.h"
#include "operacoes_qsa.h"
#include "operacoes_moe.h"
#include "saida_modelo.h"
// U5-MoE: faixa CORPO 40..59; no gfx1151 só as formas W8A16 e W4A16 têm contrato e corpo (validar_moe_composto).
#include "moe_composto_device.h"

#include "faixas_corpo.h"
#if !defined(MK_QSA_COMPOSTO_CONTRATOS_CPU)
// U4 (R32/R33): corpos 20..39 definidos em qsa_composto_device.h, incluido no fim
// de persistente.hip (precisa dos corpos qsa_*_corpo definidos lá). Wrappers
// noinline: o scheduler nao herda a pressao de registradores dos corpos QSA.
namespace megakernel::qsa_composto {
__device__ __attribute__((noinline)) bool validar(const ConfigRuntime& c,const TarefaGPU& t);
__device__ __attribute__((noinline)) void executar(const ConfigRuntime& c,const TarefaGPU& t);
}
#endif
namespace megakernel::operadores {
// ABI T1 com prefixo comprometido real. Nunca deduz records de S_h.
// U3b: tambem compilado no composto, selecionado por forma (CORPO 9, 15 acessos).
// Parte de descritor (formas, limites, spans).
__device__ bool validar_gdn_t1_records_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t slots=parametro(c,t,Parametro::LOTE_BUFFER);
    if(t.acessos_quantidade!=15 || !slots || slots>65536 ||
       parametro(c,t,Parametro::DIM_K)!=128 || parametro(c,t,Parametro::DIM_V)!=128 ||
       parametro(c,t,Parametro::CONTEXTO)!=16 || parametro(c,t,Parametro::TAMANHO)!=1 ||
       t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V || t.requisicao<0 || t.requisicao>=8) return false;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t n[]={128,128,128,1,1,128*128,128,128,
        slots*dimensoes_modelo::GDN_CABECAS_V*128*128,slots*dimensoes_modelo::GDN_CABECAS_V*16*128,
        slots*dimensoes_modelo::GDN_CABECAS_V*16*128,slots*dimensoes_modelo::GDN_CABECAS_V*16,slots,1,2};
    const TipoDado tipos[]={TipoDado::F32,TipoDado::F32,TipoDado::F32,TipoDado::F32,
        TipoDado::F32,TipoDado::F32,TipoDado::F32,TipoDado::F32,TipoDado::F32,
        TipoDado::BF16,TipoDado::BF16,TipoDado::F32,TipoDado::I32,TipoDado::I32,TipoDado::I32};
    for(uint32_t i=0;i<15;++i) {
        const uint32_t modo=i==5?3:(i==6 || i==7)?2:1;
        if(a[i].buffer>=c.nbuffers || a[i].modo!=modo || tamanho(a[i])!=n[i])return false;
        const auto b=c.vinculos[a[i].buffer];
        if(!b.endereco || b.dtype!=uint32_t(tipos[i]) || inicio(a[i])>b.elementos ||
           tamanho(a[i])>b.elementos-inicio(a[i]) || ((modo&2)&&b.imutavel))return false;
    }
    return true;
}
// Parte de valor vivo (slot, cu_seqlens e write_pos da lista), só depois da parte de descritor.
__device__ bool validar_gdn_t1_records_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t slots=parametro(c,t,Parametro::LOTE_BUFFER);
    const auto* a=c.acessos+t.acessos_inicio;
    const int32_t slot=reinterpret_cast<const int32_t*>(c.vinculos[a[13].buffer].endereco)[inicio(a[13])];
    const auto cu=reinterpret_cast<const int32_t*>(c.vinculos[a[14].buffer].endereco)+inicio(a[14]);
    if(cu[0]<0 || cu[1]<cu[0] || cu[1]>8 || cu[1]-cu[0]>1)return false;
    if(slot < -1 || (slot>=0 && uint64_t(slot)>=slots))return false;
    if(cu[0]==cu[1])return true; // Segmento vazio nao le write_pos, mesmo slot valido.
    if(cu[0]!=t.requisicao)return false;
    if(slot==-1)return true;
    const int32_t h=reinterpret_cast<const int32_t*>(c.vinculos[a[12].buffer].endereco)[inicio(a[12])+slot];
    return h>=0 && h<=15;
}
__device__ bool validar_gdn_t1_records(const ConfigRuntime& c,const TarefaGPU& t) {
    return validar_gdn_t1_records_descritor(c,t) && validar_gdn_t1_records_vivo(c,t);
}

__device__ void executar_gdn_t1_records(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t tid=threadIdx.x;
    const int32_t slot=reinterpret_cast<const int32_t*>(c.vinculos[a[13].buffer].endereco)[inicio(a[13])];
    const auto cu=reinterpret_cast<const int32_t*>(c.vinculos[a[14].buffer].endereco)+inicio(a[14]);
    if(slot<0 || cu[0]==cu[1]) {
        for(uint32_t j=tid;j<128;j+=blockDim.x) {
            saida_float(c,a[6])[j]=0.0f;saida_float(c,a[7])[j]=0.0f;
        }
        return; // PAD: nenhum acesso ao cursor/pool ou store no estado.
    }
    const uint32_t h=reinterpret_cast<const int32_t*>(c.vinculos[a[12].buffer].endereco)[inicio(a[12])+slot];
    const uint64_t sh=uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+uint32_t(t.cabeca);
    // U3b: mesma area LDS dos demais corpos (uma tarefa por vez por CTA).
    float* prefixo=lds_corpo_f32();float* temporario=prefixo+16;float* somas=prefixo+32;
    float* pesos=prefixo+48;float* ck=prefixo+64;float* cq=prefixo+80;float& decay_checkpoint=prefixo[96];
    if(tid<16) {
        const float g=tid<h?ler_float(c,a[11],sh*16+tid):0.0f;
        prefixo[tid]=g;somas[tid]=g;
    }
    __syncthreads();
    for(uint32_t passo=1;passo<16;passo*=2) {
        if(tid<16)temporario[tid]=tid>=passo?prefixo[tid]+prefixo[tid-passo]:prefixo[tid];
        __syncthreads();
        if(tid<16)prefixo[tid]=temporario[tid];
        __syncthreads();
    }
    for(uint32_t passo=8;passo;passo/=2) {
        if(tid<passo)somas[tid]=somas[tid]+somas[tid+passo];
        __syncthreads();
    }
    if(tid<16) {
        volatile float diferenca=somas[0]-prefixo[tid];
        pesos[tid]=exp2f(diferenca*0x1.715476p+0f);
    }
    if(!tid)decay_checkpoint=exp2f(somas[0]*0x1.715476p+0f);
    __syncthreads();
    const float decay=exp2f(ler_float(c,a[3],0)*0x1.715476p+0f);
    const float beta=ler_float(c,a[4],0);
    // AE2WCQ: Kw F32; oito K contiguos por lane logica, arvore16.
    // Cada record e calculado uma vez e compartilhado por todas as colunas V.
    if(tid<16) {
        if(tid<h) {
            volatile float pk[16],pq[16];
            for(uint32_t r=0;r<16;++r) {
                uint32_t i=8*r+1;
                volatile float kw=ler_float(c,a[9],sh*2048+tid*128+i)*pesos[tid];
                volatile float xk=decay*ler_float(c,a[1],i),xq=decay*ler_float(c,a[0],i);
                volatile float inicial_k=kw*xk,inicial_q=kw*xq;
                float sk=inicial_k,sq=inicial_q;
                i=8*r;
                kw=ler_float(c,a[9],sh*2048+tid*128+i)*pesos[tid];
                xk=decay*ler_float(c,a[1],i);xq=decay*ler_float(c,a[0],i);
                sk=fmaf(kw,xk,sk);sq=fmaf(kw,xq,sq);
                for(uint32_t e=2;e<8;++e) {
                    i=8*r+e;kw=ler_float(c,a[9],sh*2048+tid*128+i)*pesos[tid];
                    xk=decay*ler_float(c,a[1],i);xq=decay*ler_float(c,a[0],i);
                    sk=fmaf(kw,xk,sk);sq=fmaf(kw,xq,sq);
                }
                pk[r]=sk;pq[r]=sq;
            }
            for(uint32_t passo=8;passo;passo/=2)
                for(uint32_t r=0;r<passo;++r) {
                    pk[r]=pk[r]+pk[r+passo];pq[r]=pq[r]+pq[r+passo];
                }
            ck[tid]=pk[0]+0.0f;cq[tid]=pq[0]+0.0f;
        } else {ck[tid]=0.0f;cq[tid]=0.0f;}
    }
    __syncthreads();
    const uint32_t lane=tid%64;
    volatile float kq0=ler_float(c,a[1],2*lane)*ler_float(c,a[0],2*lane);
    volatile float kq1=ler_float(c,a[1],2*lane+1)*ler_float(c,a[0],2*lane+1);
    float kq=kq0+kq1;
    kq+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,kq),280,15,15,true));
    kq+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,kq),276,15,15,true));
    kq+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,kq),274,15,15,true));
    kq+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,kq),273,15,15,true));
    kq+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,kq),322,10,15,true));
    kq+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,kq),323,15,15,true));
    kq=__shfl(kq,63,64)+0.0f;
    for(uint32_t j=tid;j<128;j+=blockDim.x) {
        volatile float sk[4],sq[4];
        for(uint32_t r=0;r<4;++r) {
            uint32_t i=r+4;
            volatile float xk=decay*ler_float(c,a[1],i),xq=decay*ler_float(c,a[0],i);
            volatile float dxk=decay_checkpoint*xk,dxq=decay_checkpoint*xq;
            volatile float primeiro_k=ler_float(c,a[8],sh*16384+i*128+j)*dxk;
            volatile float primeiro_q=ler_float(c,a[8],sh*16384+i*128+j)*dxq;
            float pk=primeiro_k,pq=primeiro_q;
            i=r;xk=decay*ler_float(c,a[1],i);xq=decay*ler_float(c,a[0],i);
            dxk=decay_checkpoint*xk;dxq=decay_checkpoint*xq;
            pk=fmaf(ler_float(c,a[8],sh*16384+i*128+j),dxk,pk);
            pq=fmaf(ler_float(c,a[8],sh*16384+i*128+j),dxq,pq);
            for(i=r+8;i<128;i+=4) {
                xk=decay*ler_float(c,a[1],i);xq=decay*ler_float(c,a[0],i);
                dxk=decay_checkpoint*xk;dxq=decay_checkpoint*xq;
                pk=fmaf(ler_float(c,a[8],sh*16384+i*128+j),dxk,pk);
                pq=fmaf(ler_float(c,a[8],sh*16384+i*128+j),dxq,pq);
            }
            sk[r]=pk;sq[r]=pq;
        }
        volatile float sk02=sk[0]+sk[2],sk13=sk[1]+sk[3];
        volatile float sq02=sq[0]+sq[2],sq13=sq[1]+sq[3];
        volatile float sk_base=(sk02+sk13)+0.0f,sq_base=(sq02+sq13)+0.0f;
        // Records: dois produtos materializados por lane; XOR grupos4/2/1.
        volatile float rk[8],rq[8];
        for(uint32_t r=0;r<8;++r) {
            const uint32_t j0=2*r,j1=j0+1;
            const float u0=j0<h?ler_float(c,a[10],sh*2048+j0*128+j):0.0f;
            const float u1=j1<h?ler_float(c,a[10],sh*2048+j1*128+j):0.0f;
            volatile float k0=ck[j0]*u0,k1=ck[j1]*u1,q0=cq[j0]*u0,q1=cq[j1]*u1;
            rk[r]=k0+k1;rq[r]=q0+q1;
        }
        for(uint32_t passo=4;passo;passo/=2)
            for(uint32_t r=0;r<passo;++r) {rk[r]=rk[r]+rk[r+passo];rq[r]=rq[r]+rq[r+passo];}
        volatile float pred=sk_base+rk[0],base=sq_base+rq[0];
        volatile float residuo=ler_float(c,a[2],j)-pred;
        const float u=beta*residuo;
        saida_float(c,a[6])[j]=fmaf(u,kq,base);saida_float(c,a[7])[j]=u;
        // Somente diagnostico: S_h recebido nao participa da saida T1.
        auto estado=saida_float(c,a[5]);
        for(uint32_t i=0;i<128;++i) {
            volatile float decaido=estado[i*128+j]*decay;
            estado[i*128+j]=fmaf(ler_float(c,a[1],i),u,decaido);
        }
    }
}
// Extensão33: buffers committed readonly, destinos privados. Não executa
// normalize/beta/recorrência nem commit. GEMM usa a primitiva MFMA existente.
// Parte de descritor (formas, limites, spans).
__device__ bool validar_reconstrucao_gdn_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    uint64_t cap=parametro(c,t,Parametro::CONTEXTO),bh=parametro(c,t,Parametro::GRUPOS),
        slots=parametro(c,t,Parametro::LOTE_BUFFER),janela=parametro(c,t,Parametro::TAMANHO),
        fase=parametro(c,t,Parametro::ENTRADA_ISOLADA);
    if (!slots || slots>65536 || janela<1 || janela>4 || cap<2*janela ||
        cap>256 || bh<16 || bh>256 || (bh&(bh-1)) || bh<cap-janela ||
        (bh>16 && bh/2>=cap-janela) || t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V || fase>2)
        return false;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t count=fase==0 ? 9 : fase==1 ? 6 : 5;
    if (t.acessos_quantidade!=count) return false;
    // R38 (scratch): contrato por fase/indice (fase0: 9 acessos, fase1: 6,
    // fase2: 5) calculado sem tabela privada (antes ext[9]/dt[9]/mode[9]).
    const auto esperado=[fase,cap,bh,slots](uint32_t i,uint64_t& ext,uint32_t& dt,uint32_t& mode) {
        if (fase==0) {
            if(i<2) { ext=slots*dimensoes_modelo::GDN_CABECAS_V*cap*128;dt=2; }
            else if(i==2) { ext=slots*dimensoes_modelo::GDN_CABECAS_V*cap;dt=1; }
            else if(i==3) { ext=slots;dt=4; }
            else if(i==4) { ext=1;dt=4; }
            else if(i<8) { ext=128*bh;dt=2; }
            else { ext=1;dt=1; }
            mode=i<5 ? 1 : 2;
        } else if(fase==1) {
            if(i==0) { ext=slots;dt=4; }
            else if(i==1) { ext=1;dt=4; }
            else if(i<5) { ext=128*bh;dt=2; }
            else { ext=2048;dt=1; }
            mode=i<5 ? 1 : 2;
        } else {
            if(i==0) { ext=slots*dimensoes_modelo::GDN_CABECAS_V*128*128;dt=0; }
            else if(i==1) { ext=slots;dt=4; }
            else if(i==2) { ext=1;dt=4; }
            else if(i==3) { ext=1;dt=1; }
            else { ext=128*128;dt=1; }
            mode=i==4 ? 3 : 1;
        }
    };
    if (fase==0) {
        if(t.inicio || t.quantidade!=128*bh) return false;
    } else if(fase==1) {
        if(t.inicio>=128 || t.inicio%16 || t.quantidade!=2048) return false;
    } else {
        if(t.inicio || t.quantidade!=128*128) return false;
    }
    for(uint32_t i=0;i<count;++i) {
        uint64_t ext_i;uint32_t dt_i,mode_i;
        esperado(i,ext_i,dt_i,mode_i);
        if(a[i].buffer>=c.nbuffers || a[i].modo!=mode_i)return false;
        const auto b=c.vinculos[a[i].buffer];
        if(!b.endereco || inicio(a[i])>b.elementos || tamanho(a[i])!=ext_i ||
            tamanho(a[i])>b.elementos-inicio(a[i]) || ((mode_i&2)&&b.imutavel)) return false;
        if(dt_i ? b.dtype!=dt_i : (b.dtype!=1 && b.dtype!=2))return false;
    }
    return true;
}
// Parte de valor vivo (slot/write_pos da lista), só depois da parte de descritor.
__device__ bool validar_reconstrucao_gdn_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        janela=parametro(c,t,Parametro::TAMANHO),fase=parametro(c,t,Parametro::ENTRADA_ISOLADA);
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t wi=fase==0 ? 3 : 1-uint32_t(fase==1), si=fase==0 ? 4 : 1+uint32_t(fase==2);
    int32_t slot=reinterpret_cast<const int32_t*>(c.vinculos[a[si].buffer].endereco)[inicio(a[si])];
    if(slot==-1)return true; // PAD nunca lê write_pos[-1] nem toca scratch.
    if(slot<0 || uint64_t(slot)>=slots)return false;
    int32_t h=reinterpret_cast<const int32_t*>(c.vinculos[a[wi].buffer].endereco)[inicio(a[wi])+slot];
    // Original replayssm.py:529-537 clampeia o sentinel prefill (h=max(h,0))
    // para lotes dummy de captura; h<0 vale como 0 records. h>cap-janela segue recusado.
    return h<0 || uint64_t(h)<=cap-janela;
}
__device__ bool validar_reconstrucao_gdn(const ConfigRuntime& c,const TarefaGPU& t) {
    return validar_reconstrucao_gdn_descritor(c,t) && validar_reconstrucao_gdn_vivo(c,t);
}

__device__ void executar_reconstrucao_gdn(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t fase=parametro(c,t,Parametro::ENTRADA_ISOLADA),
        cap=parametro(c,t,Parametro::CONTEXTO),bh=parametro(c,t,Parametro::GRUPOS),head=t.cabeca,
        wi=fase==0 ? 3 : 1-uint32_t(fase==1),si=fase==0 ? 4 : 1+uint32_t(fase==2);
    int32_t slot=reinterpret_cast<const int32_t*>(c.vinculos[a[si].buffer].endereco)[inicio(a[si])];
    if(slot<0)return;
    const int32_t h_cursor=reinterpret_cast<const int32_t*>(c.vinculos[a[wi].buffer].endereco)[inicio(a[wi])+slot];
    // replayssm.py:537: h=tl.maximum(h,0); sentinel -1 reconstrói com zero records.
    const int32_t h=h_cursor<0 ? 0 : h_cursor;
    if(fase==0) {
        MK_LDS_CORPO_F32(prefixo,0,256);MK_LDS_CORPO_F32(somas,256,256);MK_LDS_CORPO_F32(scan_temp,512,256);
        const uint32_t tid=threadIdx.x;
        for(uint32_t i=tid;i<bh;i+=blockDim.x) {
            float g=i<uint32_t(h) ? ler_float(c,a[2],uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V*cap+head*cap+i) : 0.0f;
            prefixo[i]=g;somas[i]=g;
        }
        __syncthreads();
        // Prefixo inclusivo F32; zeros mascarados cobrem a mesma BH original.
        for(uint32_t step=1;step<bh;step*=2) {
            for(uint32_t i=tid;i<bh;i+=blockDim.x)
                scan_temp[i]=i>=step ? prefixo[i]+prefixo[i-step] : prefixo[i];
            __syncthreads();
            for(uint32_t i=tid;i<bh;i+=blockDim.x)prefixo[i]=scan_temp[i];
            __syncthreads();
        }
        // C total é redução independente, não simplesmente prefixo[h-1].
        for(uint32_t step=bh/2;step;step/=2) {
            if(tid<step)somas[tid]=somas[tid]+somas[tid+step];
            __syncthreads();
        }
        const float total=somas[0];
        if(!tid) {
            // tl.exp do ReplaySSM (replayssm.py:337-338,:863) baixa para
            // exp2(x*log2e); mesma forma do decay do UPDATE.
            saida_float(c,a[8])[0]=exp2f(total*0x1.715476p+0f);
        }
        auto hi=reinterpret_cast<uint16_t*>(c.vinculos[a[5].buffer].endereco)+inicio(a[5]);
        auto lo=reinterpret_cast<uint16_t*>(c.vinculos[a[6].buffer].endereco)+inicio(a[6]);
        auto u=reinterpret_cast<uint16_t*>(c.vinculos[a[7].buffer].endereco)+inicio(a[7]);
        // PROF-GDN (opt-in): mesmo laço abaixo com BH16/128 threads e records BF16. O elemento i = tid + 128k
        // (k = 0..15) tem record = tid%16 (fixo na thread) e dim = tid/16 + 8k: o peso é o mesmo valor F32 em
        // todas as k (mesma expressão, uma vez) e as 32 cargas BF16 de k/u saem juntas, em vez de uma cadeia
        // carga -> conta -> store por elemento. Mesmas expressões por elemento; u = bits BF16 crus (= ur>>16).
        if(bh==16 && blockDim.x==128 && c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16) &&
           c.vinculos[a[1].buffer].dtype==uint32_t(TipoDado::BF16)) {
            const uint32_t record=tid%16u;
            const bool vivo=record<uint32_t(h);
            const uint16_t* kb=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
            const uint16_t* ub=reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
            const uint64_t at0=(uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+head)*cap*128+uint64_t(record)*128+tid/16u;
            float peso=0;
            if(vivo) {
                volatile float diferenca=total-prefixo[record];
                peso=exp2f(diferenca*0x1.715476p+0f);
            }
            uint16_t kr[16],ur16[16];
            #pragma unroll
            for(uint32_t k=0;k<16;++k) {
                kr[k]=vivo ? kb[at0+8u*k] : uint16_t(0);
                ur16[k]=vivo ? ub[at0+8u*k] : uint16_t(0);
            }
            #pragma unroll
            for(uint32_t k=0;k<16;++k) {
                const uint32_t i=tid+128u*k;
                const float chave=vivo ? __uint_as_float(uint32_t(kr[k])<<16) : 0.0f;
                const float kw=chave*peso;
                const float upper=arredondar_bf16(kw);
                hi[i]=uint16_t(__float_as_uint(upper)>>16);
                lo[i]=uint16_t(__float_as_uint(arredondar_bf16(fmaf(chave,peso,-upper)))>>16);
                u[i]=ur16[k];
            }
            return;
        }
        for(uint32_t i=tid;i<128*bh;i+=blockDim.x) {
            const uint32_t dim=i/bh,record=i%bh;
            float kw=0,ur=0,chave=0,peso=0;
            if(record<uint32_t(h)) {
                uint64_t at=(uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+head)*cap*128+uint64_t(record)*128+dim;
                // replayssm.py:337: b_kt*exp(b_ctot1-b_c1); volatile fixa a
                // subtração F32 antes do exp2, como no ramo T1.
                volatile float diferenca=total-prefixo[record];
                peso=exp2f(diferenca*0x1.715476p+0f);
                chave=ler_float(c,a[0],at);
                kw=chave*peso;
                ur=ler_float(c,a[1],at);
            }
            const float upper=arredondar_bf16(kw);
            hi[i]=uint16_t(__float_as_uint(upper)>>16);
            // replayssm.py:385 (_replay_dot): o LLVM do Original contrai o
            // produto b_kw=b_kt*peso na subtração do resíduo: lo=bf16(fma(k,peso,-hi)),
            // não bf16(round(k*peso)-hi). Prova R38 (cache 7PEX, tl.dot hi/lo).
            lo[i]=uint16_t(__float_as_uint(arredondar_bf16(fmaf(chave,peso,-upper)))>>16);
            u[i]=uint16_t(__float_as_uint(ur)>>16); // U raw BF16, não v/beta.
        }
    } else if(fase==1) {
        (void)a;(void)bh;
        __builtin_trap();
    } else {
        const float decay=ler_float(c,a[3],0);float* out=saida_float(c,a[4]);
        // PROF-GDN (opt-in): checkpoint F32 e destino alinhados a 16 B: 8 float4 de cada em voo por thread, em vez
        // de uma carga dependente por elemento. Mesma conta por elemento: base = RNE(ckpt*decay) materializado
        // (__fmul_rn, sem FMA, como o volatile) e out = RNE(base + out).
        if(blockDim.x==128 && c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::F32)) {
            const float* ck=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0])+
                (uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+head)*128*128;
            if(!((reinterpret_cast<uintptr_t>(ck)|reinterpret_cast<uintptr_t>(out))&15u)) {
                const float4* c4=reinterpret_cast<const float4*>(ck);float4* o4=reinterpret_cast<float4*>(out);
                #pragma unroll 1
                for(uint32_t rodada=0;rodada<4;++rodada) {
                    float4 x[8],y[8];
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k) {
                        const uint32_t j=threadIdx.x+128u*(8u*rodada+k);
                        x[k]=c4[j];y[k]=o4[j];
                    }
                    #pragma unroll
                    for(uint32_t k=0;k<8;++k) {
                        float4 r;
                        r.x=__fadd_rn(__fmul_rn(x[k].x,decay),y[k].x);r.y=__fadd_rn(__fmul_rn(x[k].y,decay),y[k].y);
                        r.z=__fadd_rn(__fmul_rn(x[k].z,decay),y[k].z);r.w=__fadd_rn(__fmul_rn(x[k].w,decay),y[k].w);
                        o4[threadIdx.x+128u*(8u*rodada+k)]=r;
                    }
                }
                return;
            }
        }
        for(uint32_t i=threadIdx.x;i<128*128;i+=blockDim.x) {
            // Ordem Source: dot_hi+dot_lo já combinado; checkpoint*decay+dot.
            // Cache T1 AE2WCQ e T4 7PEX: v_mul checkpoint*decay materializado,
            // depois v_add ao dot. volatile impede o FMA contraído (R38).
            volatile float base=ler_float(c,a[0],(uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+head)*128*128+i)*decay;
            out[i]=base+out[i];
        }
    }
}
__device__ bool implementado(Opcode op) {
    if(op==Opcode::GDN_RECONSTRUIR)return true;
    return op == Opcode::COPIAR || op == Opcode::SOMAR || op == Opcode::GEMM || op == Opcode::FIM ||
        op == Opcode::NORMA || op == Opcode::HC_ATIVAR || op == Opcode::HC_MISTURAR ||
        op == Opcode::HC_INJETAR || op == Opcode::MLP_ATIVAR || op == Opcode::CONVOLUCAO ||
        op == Opcode::GDN_PREPARAR || op == Opcode::GDN_ATUALIZAR || op == Opcode::GDN_GATE ||
        op == Opcode::GEMM_PARCIAL || op == Opcode::SOMAR_PARCIAIS ||
        implementado_ple(op) || implementado_qsa(op) || implementado_moe(op) || implementado_saida(op);
}
// Contrato local HC: os ids podem ser relocados em uma agenda maior.
// Input e leitura local, W readonly e y mutavel; HOST verifica o produtor de x.
// Ativacao mutavel requer o opt-in composto; o contrato isolado segue readonly.
// Os tres spans nao se sobrepoem; a matematica abaixo e a mesma.
// DEF-A4: o corpo e pedido pelo descritor (Parametro::CORPO), nunca por
// c.nbuffers ou pela posicao dos bindings; o pedido sem contrato e recusado em
// validar_tarefa (DESCRITOR_INVALIDO), nunca atendido em silencio.
// R54: as normas norm_key/norm_conv do PLE (CORPO 18) chamam no
// Original o mesmo _gemma_rmsnorm_kernel (Qwen4ExpGroupedRMSNorm, grupo 2560, peso 10240)
// que a norma HC; o CORPO 18 usa esta árvore (mesmo contrato HOST de forma).
__device__ bool selecionar_norma_hc_bf16_tree(const ConfigRuntime& c,const TarefaGPU& t,uint32_t threads) {
    const uint64_t corpo_arvore=parametro(c,t,Parametro::CORPO);
    if(t.opcode!=uint32_t(Opcode::NORMA) || threads!=128 || t.quantidade!=2560 ||
       t.acessos_quantidade!=3 || !(corpo_arvore==1
       || corpo_arvore==18
       ) ||
       parametro(c,t,Parametro::GEMMA)!=1 ||
       parametro(c,t,Parametro::EPS_BITS)!=0x358637bdu)return false;
    const auto* a=c.acessos+t.acessos_inicio;
    for(uint32_t i=0;i<3;++i) {
        if(a[i].buffer>=c.nbuffers || a[i].modo!=(i==2?2u:1u) || tamanho(a[i])!=2560)return false;
        const auto b=c.vinculos[a[i].buffer];
        if(b.dtype!=uint32_t(TipoDado::BF16) || b.imutavel>1 ||
           (i==1 && !b.imutavel) || (i==2 && b.imutavel) ||
           !b.endereco || b.endereco%2 || b.elementos>UINT64_MAX/2 ||
           b.endereco>UINT64_MAX-b.elementos*2 || inicio(a[i])>b.elementos ||
           tamanho(a[i])>b.elementos-inicio(a[i]))return false;
        for(uint32_t j=0;j<i;++j) {
            const auto anterior=c.vinculos[a[j].buffer];
            if(b.endereco<anterior.endereco+anterior.elementos*2 &&
               anterior.endereco<b.endereco+b.elementos*2)return false;
        }
    }
    const auto x=c.vinculos[a[0].buffer],w=c.vinculos[a[1].buffer],y=c.vinculos[a[2].buffer];
    return x.elementos>=10240u && x.elementos<=32u*10240u && x.elementos%10240u==0 &&
        (x.elementos<=8u*10240u || x.elementos%(4u*10240u)==0) &&
        w.elementos==10240u && y.elementos==x.elementos &&
        inicio(a[0])%2560u==0 && inicio(a[2])==inicio(a[0]) &&
        inicio(a[1])==(inicio(a[0])/2560u%4u)*2560u;
}
// U2 (DEF-A4): GEMM HC down/up/inject com a árvore literal r2 no
// dispatcher principal, pedido por Parametro::CORPO==2. Bindings relocaveis:
// os ids vem dos acessos, nunca de c.nbuffers nem das posicoes 0..2. Saida F32
// (literal r2) ou BF16 RNE (publicacao Tensor.copy_ do caller fundida).
__device__ bool selecionar_gemm_hc_bf16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::GEMM) || parametro(c,t,Parametro::CORPO)!=2)return false;
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    if(!((n==320 && k==10240) || (n==10240 && k==320) || (n==4 && k==10240)) ||
       gemm_expert(c,t) || parametro(c,t,Parametro::FP8))return false;
    if(!m || m>32 || t.cabeca<0 || uint32_t(t.cabeca)>=(m+15)/16 ||
       t.inicio>=n || t.inicio%16 || t.quantidade!=(n-t.inicio<16?n-t.inicio:16))return false;
    const uint32_t rows=uint32_t(m-uint32_t(t.cabeca)*16)<16 ?
        uint32_t(m-uint32_t(t.cabeca)*16):16;
    if(t.acessos_quantidade!=2+rows)return false;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t elementos[]={m*k,n*k,m*n};
    for(uint32_t i=0;i<3;++i) {
        if(a[i].buffer>=c.nbuffers)return false;
        const auto b=c.vinculos[a[i].buffer];
        const uint32_t dt=b.dtype;
        if(i<2 ? dt!=uint32_t(TipoDado::BF16) :
           (dt!=uint32_t(TipoDado::F32) && dt!=uint32_t(TipoDado::BF16)))return false;
        const uint64_t largura=dt==uint32_t(TipoDado::F32)?4:2;
        if(!b.endereco || b.endereco%largura || b.elementos!=elementos[i] ||
           (i==1 && b.imutavel!=1) || (i==2 && b.imutavel) || b.imutavel>1 ||
           b.endereco>UINT64_MAX-b.elementos*largura)return false;
        for(uint32_t j=0;j<i;++j) {
            const auto o=c.vinculos[a[j].buffer];
            if(a[j].buffer==a[i].buffer || (b.endereco<o.endereco+o.elementos*2 &&
               o.endereco<b.endereco+b.elementos*largura))return false;
        }
    }
    for(uint32_t i=0;i<2;++i)
        if(a[i].modo!=1 || inicio(a[i]) || tamanho(a[i])!=elementos[i])return false;
    for(uint32_t r=0;r<rows;++r) {
        const auto out=a[2+r];
        if(out.buffer!=a[2].buffer || out.modo!=2 || tamanho(out)!=t.quantidade ||
           inicio(out)!=(uint64_t(t.cabeca)*16+r)*n+t.inicio)return false;
    }
    return true;
}
__device__ void executar_gemm_hc_bf16(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// No gfx1151, HC GEMM usa os corpos W8A16 nativos (qsahc_w8a16.h); os corpos BF16 legados são recusados.
__device__ inline bool validar_gemm_hc_gsu(const ConfigRuntime&,const TarefaGPU&) { return false; }
__device__ inline bool validar_gemm_hc_up32(const ConfigRuntime&,const TarefaGPU&) { return false; }
__device__ inline bool validar_hc_up_misturar(const ConfigRuntime&,const TarefaGPU&) { return false; }
__device__ void executar_gemm_hc_gsu(const ConfigRuntime& c,const TarefaGPU& t) { (void)c;(void)t;__builtin_trap(); }
__device__ void executar_gemm_hc_up32(const ConfigRuntime& c,const TarefaGPU& t) { (void)c;(void)t;__builtin_trap(); }
__device__ void executar_hc_up_misturar(const ConfigRuntime& c,const TarefaGPU& t) { (void)c;(void)t;__builtin_trap(); }
// Residuais HC BF16 (ativar/misturar/injetar) com ponteiros resolvidos e cargas de 8 bytes.
} // namespace megakernel::operadores
#include "hc_residual_rapido_r72.h"
namespace megakernel::operadores {
// U3-GDN (DEF-A4): a camada GDN de decode no mesma lista do bloco HC U2. Cada
// corpo e pedido por Parametro::CORPO (3..12) com contrato de forma/bindings
// relocaveis; corpo pedido sem contrato e DESCRITOR_INVALIDO (nunca o generico).
// Corpos 7/8/9/11/12 reutilizam os corpos numericos existentes sem mudar a
// matematica; 3/4/5/6/10 sao corpos novos descritos em cada funcao.
__device__ bool gdn_span(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,TipoDado dt,uint64_t n) {
    if(a.buffer>=c.nbuffers || a.modo!=modo)return false;
    const auto b=c.vinculos[a.buffer];
    return b.endereco && b.dtype==uint32_t(dt) && inicio(a)<=b.elementos && tamanho(a)==n &&
        n<=b.elementos-inicio(a) && (!(modo&2) || !b.imutavel);
}
__device__ int32_t gdn_i32(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i) {
    return reinterpret_cast<const int32_t*>(c.vinculos[a.buffer].endereco)[inicio(a)+i];
}
__device__ uint16_t* gdn_bf16(const ConfigRuntime& c,const AcessoGPU& a) {
    return reinterpret_cast<uint16_t*>(c.vinculos[a.buffer].endereco)+inicio(a);
}
__device__ uint16_t gdn_rne(float x) {
    // Mesmo arredondamento do executar_gemm_hc_bf16 (c10 RNE, NaN canonico).
    return isnan(x) ? uint16_t(0x7fc0) : uint16_t(__float_as_uint(arredondar_bf16(x))>>16);
}
// U3b (D-R32-1, imitar o Original servido): o checkpoint mantem linear_attn em
// BF16 (modules_to_not_convert) e o Original roda in_proj_qkvzba BF16 [16480,2560]
// e out_proj BF16 [2560,6144]. Os corpos PTPC 3/4 e o ba separado 5 foram
// retirados do composto. X15 reutiliza CORPO 3/5 só no gfx950 para FLA/gates;
// no gfx942 continuam sem contrato (DESCRITOR_INVALIDO).
// R45 (D-R32-1): ENTRADA_ISOLADA=1 e o opt-in da ordem hipBLASLt Original
// (mi350::gemm_bf16_tile_gdn_densa_original, fc_draft_arvore.h): MFMA 16x16x16
// por tile de 16 linhas (uma wave64 por tile), LSU/GSU/DepthU por forma; so nas
// formas com ordem fechada (gdn_densa_ordem_fechada), senao o contrato recusa.
// ENTRADA_ISOLADA=0 (ausente) mantem o corpo lane16 abaixo.
// CORPO 4 (GEMM): densa GDN BF16 com o corpo lane16 literal do GEMM generico que
// serve qkvzba/out_bf16 na familia densas de producao (core-densas-norma-gdn:
// 16 lanes por saida, fmaf em j=lane::16, arvore __shfl_down 8/4/2/1), mesma
// forma de tarefa do grafo_densas_norma_gdn BF16 (todas as M linhas, 16 colunas)
// e publicacao y.copy_(acumulador F32) do caller fundida em BF16 RNE.
// Formas com a ordem hipBLASLt Original fechada (espelhos: gdn_composto.h gemm_densa,
// runtime.gdn_composto_u3_mi300.densa_ordem_fechada).
__device__ inline bool gdn_densa_ordem_fechada(uint64_t m,uint64_t n,uint64_t k) {
    if(n==2560 && k==6144)return (m>=1 && m<=8) || (m<=32 && m%4==0);
    return n==16480 && k==2560 && m>=4 && m<=32 && m%4==0;
}
#include "gdn_densa_w8a16.h"  // PORTE-395 INTEG: CORPO 4 W8A16 (primitivas da F3-GDN)
#include "gdn_recorrencia_w8a16.h"  // PORTE-395 INTEG: recorrência da F3-GDN (CORPOS 6/9/11) com ReplaySSM exato
#include "qsahc_w8a16.h"  // PORTE-395 INTEG: cadeia QSA (CORPO 37) e HC W8A16 (primitivas da F3-QSA/HC)
__device__ bool contrato_gemm_gdn_densa(const ConfigRuntime& c,const TarefaGPU& t) {
    // P1 (--gdn-densa-larga): também a tarefa larga de 32 colunas (qkvzba M4-16, ordem hipBLASLt, corpo R68,
    // blockDim 128, x/w alinhados a 16 B; native/gdn_densa_larga_p1.h).
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    const uint64_t q=t.quantidade;
    if(t.opcode!=uint32_t(Opcode::GEMM) || !((n==16480 && k==2560) || (n==2560 && k==6144)) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || !m || m>32 || t.inicio%16 || t.inicio+q>n ||
       (q!=16 && q!=32) ||
       t.acessos_quantidade!=2+m)return false;
    const uint64_t ordem=parametro(c,t,Parametro::ENTRADA_ISOLADA);
    if(ordem>1 || (ordem==1 && !gdn_densa_ordem_fechada(m,n,k)))return false;
    if(!::megakernel::prof_tarefa::confere(c,t))return false;  // PROF-TAREFA bit 32: x/w/saída dos slots
    const auto* a=c.acessos+t.acessos_inicio;
    if(q==32 && (ordem!=1 || n!=16480 || m>16 || blockDim.x!=128u ||
                 ((c.vinculos[a[0].buffer].endereco|c.vinculos[a[1].buffer].endereco)&15u)))return false;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) || c.vinculos[a[0].buffer].elementos!=m*k ||
       !gdn_span(c,a[1],1,TipoDado::BF16,q*k) || inicio(a[1])!=uint64_t(t.inicio)*k ||
       !c.vinculos[a[1].buffer].imutavel || c.vinculos[a[1].buffer].elementos!=n*k ||
       c.vinculos[a[2].buffer].elementos!=m*n)return false;
    for(uint32_t r=0;r<m;++r)
        if(a[2+r].buffer!=a[2].buffer || !gdn_span(c,a[2+r],2,TipoDado::BF16,q) ||
           inicio(a[2+r])!=uint64_t(r)*n+t.inicio)return false;
    return true;
}
__device__ void executar_gemm_gdn_densa(const ConfigRuntime& c,const TarefaGPU& t) {
    MK_DD_MARCA(3);
    MK_MARCA_CORPO(0);
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=parametro(c,t,Parametro::M),k=parametro(c,t,Parametro::K),
        lane=threadIdx.x%16,grupo=threadIdx.x/16;
    const auto x=c.vinculos[a[0].buffer];const auto w=c.vinculos[a[1].buffer];
#if defined(__HIP_DEVICE_COMPILE__)
    if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) {
        __builtin_trap();
    }
#endif
    for(uint32_t i=grupo;i<m*t.quantidade;i+=blockDim.x/16) {
        const uint32_t r=i/t.quantidade,coluna=t.inicio+i%t.quantidade;
        float acum=0;
        for(uint32_t j=lane;j<k;j+=16)
            acum=fmaf(carregar(x,inicio(a[0])+uint64_t(r)*k+j),carregar(w,uint64_t(coluna)*k+j),acum);
        for(uint32_t passo=8;passo;passo/=2)acum+=__shfl_down(acum,passo,16);
        if(!lane)gdn_bf16(c,a[2+r])[i%t.quantidade]=gdn_rne(acum);
    }
}
#if defined(__HIP_DEVICE_COMPILE__)
MK_PV_DENSA_FUNC(executar_gdn_densa_direta) {
    MK_MARCA_CORPO(0);
    executar_gemm_gdn_densa(c,t);
}
MK_PV_DENSA_DESP(executar_gdn_densa_direta)
#endif
// CORPO 6 (CONVOLUCAO): conv1d causal K4 por request lendo a janela do pool
// BF16 [slot,C,L] pelo slot/aceites vivos (offset=clamp(aceites-1,0,3)),
// produto BF16 literal + SiLU exp2 do opt-in ENTRADA_ISOLADA=1, saida BF16 RNE
// (fronteira .to(bf16) do caller) e publicacao da janela no slot de saida com a
// mesma mascara do publisher conv (colunas < n+2). PAD (slot<0) ou n=0: saida
// zero e pool intocado.
// Parte de descritor (formas, limites, spans; só metadados imutáveis no child).
__device__ bool contrato_conv_gdn_pool_descritor(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t C=parametro(c,t,Parametro::CANAIS),L=parametro(c,t,Parametro::TAMANHO),
        T=parametro(c,t,Parametro::CONTEXTO),ld=parametro(c,t,Parametro::DIM),
        slots=parametro(c,t,Parametro::LOTE_BUFFER),layout=parametro(c,t,Parametro::GRUPOS);
    if(t.opcode!=uint32_t(Opcode::CONVOLUCAO) || t.acessos_quantidade!=8 || C!=dimensoes_modelo::GDN_CANAIS_CONV ||
       parametro(c,t,Parametro::KERNEL)!=4 || parametro(c,t,Parametro::DILATACAO)!=1 ||
       (T!=1 && T!=4) || (L!=3 && L!=6) || T+2>L || ld<C || layout>1 || !slots || slots>65536 ||
       t.quantidade!=C || t.requisicao<0 || t.requisicao>=8)return false;
    if(!gdn_span(c,a[0],1,TipoDado::BF16,(T-1)*ld+C) || !gdn_span(c,a[1],1,TipoDado::BF16,C*4) ||
       !c.vinculos[a[1].buffer].imutavel || !gdn_span(c,a[2],3,TipoDado::BF16,slots*C*L) || inicio(a[2]) ||
       !gdn_span(c,a[3],2,TipoDado::BF16,T*C) || !gdn_span(c,a[4],1,TipoDado::I32,1) ||
       !gdn_span(c,a[5],1,TipoDado::I32,1) || !gdn_span(c,a[6],1,TipoDado::I32,1) ||
       !gdn_span(c,a[7],1,TipoDado::I32,2))return false;
    return true;
}
// Parte de valor vivo (slots/cursores produzidos na lista), só depois da parte de descritor (os spans
// garantem os loads). contrato_conv_gdn_pool = descritor && vivo, a mesma expressão de antes.
__device__ bool contrato_conv_gdn_pool_vivo(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER);
    const int32_t si=gdn_i32(c,a[4],0),so=gdn_i32(c,a[5],0),b0=gdn_i32(c,a[7],0),b1=gdn_i32(c,a[7],1);
    if(si<-1 || so<-1 || si>=int64_t(slots) || so>=int64_t(slots))return false;
    if(si<0 || so<0)return true;  // PAD
    return b0==int32_t(t.requisicao*T) && b1>=b0 && b1-b0<=int32_t(T);
}
__device__ bool contrato_conv_gdn_pool(const ConfigRuntime& c,const TarefaGPU& t) {
    return contrato_conv_gdn_pool_descritor(c,t) && contrato_conv_gdn_pool_vivo(c,t);
}
__device__ void executar_conv_gdn_pool(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t C=parametro(c,t,Parametro::CANAIS),L=parametro(c,t,Parametro::TAMANHO),
        T=parametro(c,t,Parametro::CONTEXTO),ld=parametro(c,t,Parametro::DIM),
        layout=parametro(c,t,Parametro::GRUPOS);
    const int32_t si=gdn_i32(c,a[4],0),so=gdn_i32(c,a[5],0);
    const int32_t n=si<0 || so<0 ? 0 : gdn_i32(c,a[7],1)-gdn_i32(c,a[7],0);
    int32_t ac=gdn_i32(c,a[6],0)-1;ac=ac<0?0:ac>3?3:ac;
    const uint32_t off=uint32_t(ac)+3<=L ? uint32_t(ac) : L-3;
    const uint16_t* x=gdn_bf16(c,a[0]);const uint16_t* w=gdn_bf16(c,a[1]);
    uint16_t* pool=gdn_bf16(c,a[2]);uint16_t* y=gdn_bf16(c,a[3]);
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    auto idx=[&](int32_t s,uint32_t ch,uint32_t col){
        return layout ? uint64_t(s)*C*L+uint64_t(col)*C+ch : (uint64_t(s)*C+ch)*L+col;};
    for(uint32_t ch=threadIdx.x;ch<C;ch+=blockDim.x) {
        if(n<=0) { for(uint32_t j=0;j<T;++j)y[uint64_t(j)*C+ch]=0;continue; }
        float h[3];uint16_t hist[2];
        for(uint32_t i=0;i<3;++i)h[i]=bf(pool[idx(si,ch,off+i)]);
        for(uint32_t i=0;i<2;++i)hist[i]=pool[idx(si,ch,off+1+i)];
        for(uint32_t j=0;j<T;++j) {
            if(int32_t(j)>=n) { y[uint64_t(j)*C+ch]=0;continue; }
            const float xj=bf(x[uint64_t(j)*ld+ch]);
            float soma=0;
            for(uint32_t tap=0;tap<4;++tap)
                soma+=arredondar_bf16((tap<3?h[tap]:xj)*bf(w[uint64_t(ch)*4+tap]));
            const float expoente=(0.0f-soma)*0x1.715476p+0f;
            y[uint64_t(j)*C+ch]=gdn_rne(soma/(1.0f+exp2f(expoente)));
            h[0]=h[1];h[1]=h[2];h[2]=xj;
        }
        // Publicacao: colunas 0,1 = janela antiga [off+1,off+2]; 2..n+1 = tokens.
        pool[idx(so,ch,0)]=hist[0];pool[idx(so,ch,1)]=hist[1];
        for(int32_t j=0;j<n;++j)pool[idx(so,ch,2+j)]=x[uint64_t(j)*ld+ch];
    }
}
// CORPO 10 (PUBLICAR_ESTADO): porta literal do publisher Triton
// (kernel de publicação do estado ReplaySSM) para um request inteiro
// (48 heads): zera a saida, flush do checkpoint com S_h pre-forward quando
// h+2*T_MAX>CAP, records k/u/g em base+row e saida BF16. Nao avanca write_pos.
__device__ bool contrato_publicar_gdn(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        req=parametro(c,t,Parametro::PARTES);
    if(t.opcode!=uint32_t(Opcode::PUBLICAR_ESTADO) || t.acessos_quantidade!=13 || (T!=1 && T!=4) ||
       tmax<T || tmax>4 || cap<2*tmax || cap>256 || !slots || slots>65536 || !req || req>8 ||
       t.requisicao<0 || uint64_t(t.requisicao)>=req)return false;
    const uint64_t HD=dimensoes_modelo::GDN_CABECAS_V*128,S=dimensoes_modelo::GDN_CABECAS_V*128*128;
    const auto ck=c.vinculos[a[6].buffer].dtype;
    if(!gdn_span(c,a[0],1,TipoDado::F32,T*dimensoes_modelo::GDN_CANAIS_CONV) ||
       !gdn_span(c,a[1],1,TipoDado::F32,T*(2*dimensoes_modelo::GDN_CABECAS_V)) ||
       !gdn_span(c,a[2],1,TipoDado::F32,T*HD) || !gdn_span(c,a[3],1,TipoDado::F32,S) ||
       !gdn_span(c,a[4],1,TipoDado::F32,T*HD) || !gdn_span(c,a[5],2,TipoDado::BF16,T*HD) ||
       !gdn_span(c,a[6],3,ck==uint32_t(TipoDado::BF16)?TipoDado::BF16:TipoDado::F32,slots*S) ||
       !gdn_span(c,a[7],3,TipoDado::BF16,slots*dimensoes_modelo::GDN_CABECAS_V*cap*128) ||
       !gdn_span(c,a[8],3,TipoDado::BF16,slots*dimensoes_modelo::GDN_CABECAS_V*cap*128) ||
       !gdn_span(c,a[9],3,TipoDado::F32,slots*dimensoes_modelo::GDN_CABECAS_V*cap) || !gdn_span(c,a[10],1,TipoDado::I32,slots) ||
       !gdn_span(c,a[11],1,TipoDado::I32,1) || !gdn_span(c,a[12],1,TipoDado::I32,2))return false;
    for(uint32_t i=6;i<11;++i)if(inicio(a[i]))return false;
    return true;
}
__device__ void executar_publicar_gdn(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t T=parametro(c,t,Parametro::M),tmax=parametro(c,t,Parametro::TAMANHO),
        cap=parametro(c,t,Parametro::CONTEXTO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        HD=dimensoes_modelo::GDN_CABECAS_V*128,S=dimensoes_modelo::GDN_CABECAS_V*128*128,
        Q=dimensoes_modelo::GDN_CANAIS_CONV;
    uint16_t* out=gdn_bf16(c,a[5]);
    for(uint32_t i=threadIdx.x;i<T*HD;i+=blockDim.x)out[i]=0;
    const int64_t slot=gdn_i32(c,a[11],0);
    const int32_t begin=gdn_i32(c,a[12],0),fim=gdn_i32(c,a[12],1);
    if(slot<0 || slot>=int64_t(slots) || begin!=int32_t(t.requisicao*T) || fim<begin || fim-begin>int32_t(T))return;
    const uint32_t n=uint32_t(fim-begin);
    if(!n)return;
    const int32_t h=reinterpret_cast<const int32_t*>(c.vinculos[a[10].buffer].endereco)[slot];
    if(h<0 || uint32_t(h)>cap)return;
    const bool flush=uint32_t(h)+2*tmax>cap;
    const uint32_t base=flush?0:uint32_t(h);
    if(base+n>cap)return;
    const float* prepared=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const float* gb=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
    const float* u=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    const float* inicial=reinterpret_cast<const float*>(c.vinculos[a[3].buffer].endereco)+inicio(a[3]);
    const float* ynat=reinterpret_cast<const float*>(c.vinculos[a[4].buffer].endereco)+inicio(a[4]);
    __syncthreads();  // zeros antes das linhas validas (ordem do publisher Triton)
    if(flush) {
        if(c.vinculos[a[6].buffer].dtype==uint32_t(TipoDado::BF16)) {
            uint16_t* ck=gdn_bf16(c,a[6])+uint64_t(slot)*S;
            for(uint32_t i=threadIdx.x;i<S;i+=blockDim.x)ck[i]=gdn_rne(inicial[i]);
        } else {
            float* ck=saida_float(c,a[6])+uint64_t(slot)*S;
            for(uint32_t i=threadIdx.x;i<S;i+=blockDim.x)ck[i]=inicial[i];
        }
    }
    uint16_t* bk=gdn_bf16(c,a[7]);uint16_t* bu=gdn_bf16(c,a[8]);float* bg=saida_float(c,a[9]);
    for(uint32_t row=0;row<n;++row) {
        const uint64_t pos=base+row;
        for(uint32_t i=threadIdx.x;i<HD;i+=blockDim.x) {
            const uint32_t hv=i/128,v=i%128;
            bu[((uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+hv)*cap+pos)*128+v]=gdn_rne(u[uint64_t(row)*HD+i]);
            out[uint64_t(row)*HD+i]=gdn_rne(ynat[uint64_t(row)*HD+i]);
            const uint32_t kh=hv/dimensoes_modelo::GDN_V_POR_QK;
            bk[((uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+hv)*cap+pos)*128+v]=
                gdn_rne(prepared[uint64_t(row)*Q+dimensoes_modelo::GDN_CABECAS_QK*128+kh*128+v]);
            if(!v)bg[(uint64_t(slot)*dimensoes_modelo::GDN_CABECAS_V+hv)*cap+pos]=
                gb[uint64_t(row)*(2*dimensoes_modelo::GDN_CABECAS_V)+hv];
        }
    }
}
// R73: conv por faixa de canais, publisher por (request, head) e copia S_h larga.
#include "corpos_r73.h"
// G1: conv + GDN_PREPARAR fundidos por cabeca (CORPO 6, ENTRADA_ISOLADA 2/3).
#include "corpos_g1_r73.h"
// G2 (R84): update T4 + saida BF16 mascarada + GDN_GATE por (request, head) e publisher so de estado.
#include "corpos_g2_r84.h"
// PROF-GDN (P3): G2 em FATIA por (request, head, grupo V) + GATE por (request, head).
#include "gdn_fatias_p3.h"
// Despacho de validacao: 0 = corpo sem contrato (recusa), 1 = contrato proprio
// completo, 2 = contrato de forma aceito; segue a validacao do corpo existente.
// U3b-PLE: PLE da camada 1 na lista composta (ATOM: PLE(layer1) -> HC(attn)).
// Corpos 14/15/18 reutilizam os corpos Native do caller PLE sem mudar a
// matematica (publishers ENTRADA_ISOLADA 1/2, hash/gather/gate literais, NORMA
// Gemma BF16 generica); 13/16/17/19 sao corpos novos, descritos em cada funcao.
__device__ uint32_t largura_ple(uint32_t dtype) {
    return dtype==uint32_t(TipoDado::I64) ? 8 : dtype==uint32_t(TipoDado::BF16) ? 2 : 0;
}
// CORPO 13 (COPIAR): snapshot compacto do pool pelo slot vivo, como
// pool.index_select(0,state_indices_in.clamp(min=0)) do caller (antes do
// commit). Copia bit a bit; slot >= slots e DESCRITOR_INVALIDO.
__device__ bool contrato_snapshot_ple(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    if(t.opcode!=uint32_t(Opcode::COPIAR) || t.acessos_quantidade!=3)return false;
    const uint32_t dt=c.vinculos[a[0].buffer].dtype,w=largura_ple(dt);
    const uint64_t req=tamanho(a[1]),linha=req?tamanho(a[2])/req:0;
    if(!w || !req || req>8 || !linha || linha*req!=tamanho(a[2]) || tamanho(a[0])%linha ||
       !gdn_span(c,a[0],1,TipoDado(dt),tamanho(a[0])) || !gdn_span(c,a[1],1,TipoDado::I32,req) ||
       !gdn_span(c,a[2],2,TipoDado(dt),req*linha) || inicio(a[0]) || !c.vinculos[a[1].buffer].imutavel)return false;
    const uint64_t slots=tamanho(a[0])/linha;
    for(uint64_t r=0;r<req;++r)if(gdn_i32(c,a[1],r)>=0 && uint64_t(gdn_i32(c,a[1],r))>=slots)return false;
    return true;
}
__device__ void executar_snapshot_ple(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t w=largura_ple(c.vinculos[a[0].buffer].dtype)/2;  // palavras de 16 bits
    const uint64_t req=tamanho(a[1]),linha=tamanho(a[2])/req*w;
    const auto* pool=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco);
    auto* out=reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2])*w;
    // PLE-SERIAL: a mesma cópia bit a bit em grupos de 16 bytes, todas as linhas num só espaço de índices e
    // 4 cargas em voo por thread antes das gravações. Só com origem e destino disjuntos e alinhados; senão, o laço abaixo.
    {
        const uint64_t pool_b=reinterpret_cast<uint64_t>(pool),out_b=reinterpret_cast<uint64_t>(out),
            pool_n=tamanho(a[0])*w*2,out_n=req*linha*2;
        if(linha%8==0 && ((pool_b|out_b)%16)==0 && (out_b+out_n<=pool_b || pool_b+pool_n<=out_b)) {
            const uint64_t g=linha/8,total=req*g,passo=blockDim.x;
            const auto* src=reinterpret_cast<const uint4*>(pool);auto* dst=reinterpret_cast<uint4*>(out);
            uint64_t base_r[8];  // contrato_snapshot_ple: req <= 8; índices constantes (registradores, sem scratch)
#pragma unroll
            for(uint32_t r=0;r<8;++r){const int32_t s=r<req?gdn_i32(c,a[1],r):0;base_r[r]=uint64_t(s<0?0:s)*g;}
            const auto origem=[&](uint64_t k) {
                const uint64_t r=k/g;uint64_t b=base_r[0];
#pragma unroll
                for(uint32_t j=1;j<8;++j)if(r==j)b=base_r[j];
                return b+(k-r*g);
            };
            uint64_t k=threadIdx.x;
            for(;k+3*passo<total;k+=4*passo) {
                const uint4 v0=src[origem(k)],v1=src[origem(k+passo)],v2=src[origem(k+2*passo)],v3=src[origem(k+3*passo)];
                dst[k]=v0;dst[k+passo]=v1;dst[k+2*passo]=v2;dst[k+3*passo]=v3;
            }
            for(;k<total;k+=passo)dst[k]=src[origem(k)];
            return;
        }
    }
    for(uint64_t r=0;r<req;++r) {
        const int32_t s=gdn_i32(c,a[1],r);
        const uint64_t base=uint64_t(s<0?0:s)*linha;
        for(uint64_t i=threadIdx.x;i<linha;i+=blockDim.x)out[r*linha+i]=pool[base+i];
    }
}
// CORPO 16: publicacao BF16 RNE (c10 round_to_nearest_even, NaN 0x7fc0).
// COPIAR F32->BF16 = Tensor.copy_ do caller (gather/gate em F32 privado);
// SOMAR BF16+BF16->BF16 = soma Torch BF16 (opmath F32) = SOMAR F32 privado do
// caller seguido do copy_ BF16 (os operandos BF16 sao exatos em F32).
// PORTE-395 DEVICE-SERVE A4.2: PLE_RESIDUAL com CORPO 16 = residual a16 da PLE, RNE_BF16(x + (gated + conv)) num
// binding F32 (contrato_ple_residual_a16/executar_ple_residual_a16 em operacoes_ple.h).
__device__ bool contrato_bf16_ple(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode==uint32_t(Opcode::PLE_RESIDUAL))return contrato_ple_residual_a16(c,t);
    const auto* a=c.acessos+t.acessos_inicio;const uint64_t n=t.quantidade;
    if(!n || n>32ull*10240)return false;
    if(t.opcode==uint32_t(Opcode::COPIAR))
        return t.acessos_quantidade==2 && gdn_span(c,a[0],1,TipoDado::F32,n) && gdn_span(c,a[1],2,TipoDado::BF16,n);
    return t.opcode==uint32_t(Opcode::SOMAR) && t.acessos_quantidade==3 && gdn_span(c,a[0],1,TipoDado::BF16,n) &&
        gdn_span(c,a[1],1,TipoDado::BF16,n) && gdn_span(c,a[2],2,TipoDado::BF16,n);
}
__device__ void executar_bf16_ple(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode==uint32_t(Opcode::PLE_RESIDUAL)) { executar_ple_residual_a16(c,t); return; }  // PORTE-395 A4.2
    const auto* a=c.acessos+t.acessos_inicio;
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    if(t.opcode==uint32_t(Opcode::COPIAR)) {
        const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
        uint16_t* y=gdn_bf16(c,a[1]);
        if(t.quantidade%8==0 && ((reinterpret_cast<uint64_t>(x)|reinterpret_cast<uint64_t>(y))%16)==0) {
            for(uint64_t i=threadIdx.x;i<t.quantidade/8;i+=blockDim.x) {
                const float4 v0=reinterpret_cast<const float4*>(x)[2*i],v1=reinterpret_cast<const float4*>(x)[2*i+1];
                const float f[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
                uint4 vy;uint16_t* py=reinterpret_cast<uint16_t*>(&vy);
#pragma unroll
                for(uint32_t k=0;k<8;++k)py[k]=gdn_rne(f[k]);
                reinterpret_cast<uint4*>(y)[i]=vy;
            }
            return;
        }
        for(uint64_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x)y[i]=gdn_rne(x[i]);
        return;
    }
    const uint16_t* x=gdn_bf16(c,a[0]);const uint16_t* z=gdn_bf16(c,a[1]);uint16_t* y=gdn_bf16(c,a[2]);
    // P3-CAMADA0 (--p3c0-ple-cp): mesma soma por elemento, em grupos de 8 BF16 (16 bytes) com as cargas em voo.
    if(t.quantidade%8==0 && ((reinterpret_cast<uint64_t>(x)|reinterpret_cast<uint64_t>(z)|
                              reinterpret_cast<uint64_t>(y))%16)==0) {
        const uint64_t g=t.quantidade/8;
        for(uint64_t i=threadIdx.x;i<g;i+=blockDim.x) {
            const uint4 vx=reinterpret_cast<const uint4*>(x)[i],vz=reinterpret_cast<const uint4*>(z)[i];
            const uint16_t* px=reinterpret_cast<const uint16_t*>(&vx);const uint16_t* pz=reinterpret_cast<const uint16_t*>(&vz);
            uint4 vy;uint16_t* py=reinterpret_cast<uint16_t*>(&vy);
#pragma unroll
            for(uint32_t k=0;k<8;++k)py[k]=gdn_rne(__fadd_rn(bf(px[k]),bf(pz[k])));
            reinterpret_cast<uint4*>(y)[i]=vy;
        }
        return;
    }
    for(uint64_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x)y[i]=gdn_rne(__fadd_rn(bf(x[i]),bf(z[i])));
}
// CORPO 17 (GEMM): projecoes PLE key 10240x2560 e value 2560x2560 BF16 com
// as mesmas arvores dos binarios do caller (key: pack8/LSU2 formas completas
// do CORE ple-key-pack8; value: arvore hipBLASLt LSU4 K128 do CORE projecoes,
// fc_draft_arvore.h) e a publicacao y.copy_(F32) fundida em BF16 RNE.
// R46 (D-R32-1): ENTRADA_ISOLADA=1 e o opt-in da ordem hipBLASLt Original do key
// (GSU3; mi350::gemm_bf16_tile_ple_key_gsu3_original, fc_draft_arvore.h) nas formas
// rastreadas; M28/32 seguem o pack8 82741 (ja Original). Fora delas o contrato recusa.
// Espelhos: gdn_composto.h gemm (PLE), runtime.gdn_composto_u3_mi300.ple_key_ordem_fechada.
__device__ inline bool ple_key_ordem_fechada(uint64_t m,uint64_t n,uint64_t k) {
    return n==10240 && k==2560 && ((m>=1 && m<=8) || (m<=32 && m%4==0));
}
__device__ bool contrato_gemm_ple(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N),k=parametro(c,t,Parametro::K);
    if(t.opcode!=uint32_t(Opcode::GEMM) || !((n==10240 && k==2560) || (n==2560 && k==2560)) ||
       parametro(c,t,Parametro::FP8) || gemm_expert(c,t) || !m || m>32 || t.cabeca<0 ||
       uint64_t(t.cabeca)>=(m+15)/16 || t.inicio%16 || t.inicio>=n || t.quantidade!=16)return false;
    const uint64_t ordem=parametro(c,t,Parametro::ENTRADA_ISOLADA);
    if(ordem>1 || (ordem==1 && !ple_key_ordem_fechada(m,n,k)))return false;
    const uint32_t rows=uint32_t(m-uint64_t(t.cabeca)*16<16 ? m-uint64_t(t.cabeca)*16:16);
    const auto* a=c.acessos+t.acessos_inicio;
    if(t.acessos_quantidade!=2+rows || !gdn_span(c,a[0],1,TipoDado::BF16,m*k) || inicio(a[0]) ||
       !gdn_span(c,a[1],1,TipoDado::BF16,n*k) || inicio(a[1]) || !c.vinculos[a[1].buffer].imutavel ||
       c.vinculos[a[0].buffer].elementos!=m*k || c.vinculos[a[1].buffer].elementos!=n*k ||
       c.vinculos[a[2].buffer].elementos!=m*n)return false;
    for(uint32_t r=0;r<rows;++r)
        if(a[2+r].buffer!=a[2].buffer || !gdn_span(c,a[2+r],2,TipoDado::BF16,16) ||
           inicio(a[2+r])!=(uint64_t(t.cabeca)*16+r)*n+t.inicio)return false;
    return true;
}
__device__ void executar_gemm_ple(const ConfigRuntime& c,const TarefaGPU& t) {
    (void)c;(void)t;
    __builtin_trap();
}
// CORPO 19 (CONVOLUCAO): conv PLE K4/D3 de um request e de uma faixa de canais
// lendo a janela do pool BF16 [slot,10240,L] diretamente (semantica do _conv
// Triton: offset=aceites-1 em MTP, has&src>=0, PAD/dst<0 e tokens fora do
// request zerados) com a aritmetica do Native ENTRADA_ISOLADA=2 do caller
// (__fadd_rn(soma,__fmul_rn(v,w)) em ordem de tap, BF16 antes do SiLU exp2,
// publicacao BF16 RNE = copy_). Layout estatico: request nao vazio comeca em r*q.
__device__ bool contrato_conv_ple_pool(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t C=parametro(c,t,Parametro::CANAIS),q=parametro(c,t,Parametro::CONTEXTO),
        L=parametro(c,t,Parametro::TAMANHO),slots=parametro(c,t,Parametro::LOTE_BUFFER),
        spec=parametro(c,t,Parametro::ACEITES_BUFFER),reqs=parametro(c,t,Parametro::PARTES);
    const uint64_t c0=t.inicio,n=t.quantidade;
    if(t.opcode!=uint32_t(Opcode::CONVOLUCAO) || C!=10240 || parametro(c,t,Parametro::KERNEL)!=4 ||
       parametro(c,t,Parametro::DILATACAO)!=3 || (q!=1 && q!=4) || (L!=9 && L!=12) || spec>1 ||
       (spec && L!=12) || !slots || slots>65536 || !reqs || reqs>8 || t.requisicao<0 ||
       uint64_t(t.requisicao)>=reqs || !n || c0%64 || c0+n>C || t.acessos_quantidade!=8+q)return false;
    const uint64_t r=uint64_t(t.requisicao);
    if(!gdn_span(c,a[0],1,TipoDado::BF16,q*C) || inicio(a[0])!=r*q*C ||
       !gdn_span(c,a[1],1,TipoDado::BF16,C*4) || inicio(a[1]) || !c.vinculos[a[1].buffer].imutavel ||
       !gdn_span(c,a[2],1,TipoDado::BF16,slots*C*L) || inicio(a[2]))return false;
    for(uint32_t i=3;i<8;++i)
        if(!gdn_span(c,a[i],1,TipoDado::I32,i==3?2:1) || inicio(a[i])!=r || !c.vinculos[a[i].buffer].imutavel)return false;
    for(uint32_t j=0;j<q;++j)
        if(a[8+j].buffer!=a[8].buffer || !gdn_span(c,a[8+j],2,TipoDado::BF16,n) ||
           inicio(a[8+j])!=(r*q+j)*C+c0)return false;
    const int32_t b0=gdn_i32(c,a[3],0),b1=gdn_i32(c,a[3],1),src=gdn_i32(c,a[4],0),dst=gdn_i32(c,a[5],0),
        has=gdn_i32(c,a[6],0),acc=gdn_i32(c,a[7],0);
    if(b0<0 || b1<b0 || src<-1 || dst<-1 || src>=int64_t(slots) || dst>=int64_t(slots) || (has!=0 && has!=1))return false;
    if(b1==b0)return true;                                   // request vazio: saida zero
    if(b0!=int32_t(r*q) || b1-b0>int32_t(q))return false;     // layout estatico de decode
    if(dst>=0 && has && src>=0 && spec && (acc<1 || uint64_t(acc-1)+9>L))return false;
    return true;
}
__device__ void executar_conv_ple_pool(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t C=10240,q=parametro(c,t,Parametro::CONTEXTO),L=parametro(c,t,Parametro::TAMANHO);
    const bool spec=parametro(c,t,Parametro::ACEITES_BUFFER)!=0;
    const int32_t b0=gdn_i32(c,a[3],0),b1=gdn_i32(c,a[3],1),src=gdn_i32(c,a[4],0),dst=gdn_i32(c,a[5],0);
    const bool has=gdn_i32(c,a[6],0)!=0 && src>=0;
    const uint32_t off=spec ? uint32_t(gdn_i32(c,a[7],0)-1) : 0;
    const int32_t ntok=dst<0 ? 0 : b1-b0;
    const uint16_t* x=gdn_bf16(c,a[0]);const uint16_t* w=gdn_bf16(c,a[1]);
    const uint16_t* pool=reinterpret_cast<const uint16_t*>(c.vinculos[a[2].buffer].endereco);
    auto bf=[](uint16_t v){return __builtin_bit_cast(float,uint32_t(v)<<16);};
    // P3-CAMADA0 (--p3c0-ple-cp): mesma conta por (canal, token) e mesma ordem de taps; os ponteiros de saída
    // saem do laço e as cargas de cada canal (4 pesos, q entradas, janela de 9 do pool) ficam em registradores
    // antes das contas, para várias cargas em voo por thread.
    if(q<=4) {
        uint16_t* ys[4];
        for(uint32_t j=0;j<q;++j)ys[j]=gdn_bf16(c,a[8+j]);
        MK_MARCA_CORPO_ESPERA(0);  // CONTA-PASSO (só perfil-salto 3): controle (cu_seqlens, slots, aceitos) e ponteiros
        for(uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            const uint32_t ch=t.inicio+i;
            float wv[4],xv[4],pv[9];
#pragma unroll
            for(uint32_t tap=0;tap<4;++tap)wv[tap]=bf(w[uint64_t(ch)*4+tap]);
#pragma unroll
            for(uint32_t j=0;j<4;++j)xv[j]=j<q && int32_t(j)<ntok ? bf(x[uint64_t(j)*C+ch]) : 0.0f;
#pragma unroll
            for(uint32_t k=0;k<9;++k)pv[k]=has && ntok>0 ? bf(pool[(uint64_t(src)*C+ch)*L+off+k]) : 0.0f;
            for(uint32_t j=0;j<q;++j) {
                if(int32_t(j)>=ntok) { ys[j][i]=0;continue; }
                float soma=0;
#pragma unroll
                for(uint32_t tap=0;tap<4;++tap) {
                    const int32_t local=int32_t(j)-int32_t(3-tap)*3;
                    const float valor=local>=0 ? xv[local] : pv[9+local];
                    soma=__fadd_rn(soma,__fmul_rn(valor,wv[tap]));
                }
                soma=arredondar_bf16(soma);
                ys[j][i]=gdn_rne(soma*sigmoid_triton(soma));
            }
        }
        MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): conv + SiLU dos canais emitidos
        return;
    }
    for(uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
        const uint32_t ch=t.inicio+i;
        for(uint32_t j=0;j<q;++j) {
            uint16_t* y=gdn_bf16(c,a[8+j]);
            if(int32_t(j)>=ntok) { y[i]=0;continue; }
            float soma=0;
            for(uint32_t tap=0;tap<4;++tap) {
                const int32_t local=int32_t(j)-int32_t(3-tap)*3;
                const float valor=local>=0 ? bf(x[uint64_t(local)*C+ch]) :
                    has ? bf(pool[(uint64_t(src)*C+ch)*L+off+uint32_t(9+local)]) : 0.0f;
                soma=__fadd_rn(soma,__fmul_rn(valor,bf(w[uint64_t(ch)*4+tap])));
            }
            soma=arredondar_bf16(soma);
            y[i]=gdn_rne(soma*sigmoid_triton(soma));
        }
    }
}
// Contratos de forma dos corpos existentes do caller PLE (14/15/18): a
// validacao numerica/controle continua nos validadores existentes.
__device__ uint32_t validar_ple_composto(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo) {
    const auto op=static_cast<Opcode>(t.opcode);
    switch(corpo) {
    case 13: return contrato_snapshot_ple(c,t);
    case 14: return op==Opcode::PUBLICAR_ESTADO && (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1 ||
                    parametro(c,t,Parametro::ENTRADA_ISOLADA)==2) ? 2 : 0;
    case 15: return (op==Opcode::PLE_HASH || op==Opcode::PLE_GATHER || op==Opcode::PLE_GATE) &&
                    parametro(c,t,Parametro::ENTRADA_ISOLADA)==1 ? 2 : 0;
    case 16: return contrato_bf16_ple(c,t);
    case 17: return contrato_gemm_ple(c,t);
    case 18:
        // PORTE-395 DEVICE-SERVE A4.3: a norma PLE a16 (entrada e saída F32) tem contrato inteiro próprio.
        if(norma_ple_a16_forma(c,t))return contrato_norma_ple_a16(c,t) ? 1 : 0;
        return op==Opcode::NORMA && !t.flags && t.acessos_quantidade==3 && t.quantidade==2560 &&
                    parametro(c,t,Parametro::GEMMA)==1 && parametro(c,t,Parametro::EPS_BITS)==0x358637bdu ? 2 : 0;
    case 19: return contrato_conv_ple_pool(c,t);
    default: return 0;
    }
}
// Faixa de corpos do composto U3 (GDN 3..12, PLE 13..19). Predicado unico
// para device; o HOST usa gdn_composto::corpo_u3 com os mesmos limites.
constexpr uint64_t CORPO_U3_PRIMEIRO=3,CORPO_U3_ULTIMO=19;
__device__ bool corpo_u3_composto(uint64_t corpo) {
    return corpo>=CORPO_U3_PRIMEIRO && corpo<=CORPO_U3_ULTIMO;
}
// Valida o contrato de uma tarefa da faixa GDN/PLE do composto U3 pelo CORPO e pela forma.
// @param c configuração de runtime com acessos e vínculos
// @param t tarefa a validar
// @param corpo CORPO da tarefa (3..19)
// @return 0 = DESCRITOR_INVALIDO; diferente de 0 = contrato aceito (alguns contratos devolvem a variante escolhida)
// @llmdoc No CORPO 4 a forma W8A16 vem antes da densa BF16; qualquer outra forma vai ao contrato da densa BF16, que
//   exige 2 + M acessos. No CORPO 6, fora a recorrência (ENTRADA_ISOLADA 7, antes do switch), ENTRADA_ISOLADA 2 e 3
//   é o G1, e o contrato dele recusa qualquer outro valor acima de 1.
__device__ uint32_t validar_gdn_composto(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo) {
    const auto* a=c.acessos+t.acessos_inicio;const auto op=static_cast<Opcode>(t.opcode);
    auto bf=[&](uint32_t i){return a[i].buffer<c.nbuffers && c.vinculos[a[i].buffer].dtype==uint32_t(TipoDado::BF16);};
    auto f32=[&](uint32_t i){return a[i].buffer<c.nbuffers && c.vinculos[a[i].buffer].dtype==uint32_t(TipoDado::F32);};
    // PORTE-395 INTEG: recorrência da F3-GDN (CORPOS 6/9/11 com ENTRADA_ISOLADA 7), antes das formas desses CORPOS.
    if(const uint32_t rec=gdn_rec_forma(c,t))return contrato_gdn_rec(c,t,rec);
    switch(corpo) {
    case 4:
        if(gdn_densa_w8a16_forma(c,t))return contrato_gdn_densa_w8a16(c,t);  // PORTE-395 INTEG: W8A16 (F3-GDN)
        return contrato_gemm_gdn_densa(c,t);  // PTPC/ba retirados; 3/5 no gfx950 agora são FLA/gates
    case 6:
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)>=2)return contrato_conv_prep_g1(c,t);
        return parametro(c,t,Parametro::ENTRADA_ISOLADA)==1 ? contrato_conv_gdn_r73(c,t) : contrato_conv_gdn_pool(c,t);
    case 10:
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==2)return contrato_publicar_gdn_g2(c,t);
        return parametro(c,t,Parametro::ENTRADA_ISOLADA)==1 ? contrato_publicar_gdn_r73(c,t) : contrato_publicar_gdn(c,t);
    case 7:
        // TAMANHO (T do passo) explicito escolhe o l2norm T1 tiled (1) ou T4 (4).
        if(const uint64_t tam=parametro(c,t,Parametro::TAMANHO);tam!=1 && tam!=4)return 0;
        if(op!=Opcode::GDN_PREPARAR || t.acessos_quantidade!=7 ||
           parametro(c,t,Parametro::HEADS_K)!=dimensoes_modelo::GDN_CABECAS_QK ||
           parametro(c,t,Parametro::HEADS_V)!=dimensoes_modelo::GDN_CABECAS_V || parametro(c,t,Parametro::DIM_K)!=128 ||
           parametro(c,t,Parametro::DIM_V)!=128)return 0;
        for(uint32_t i=0;i<7;++i)if(i<5 ? !bf(i) : !f32(i))return 0;
        for(uint32_t i=3;i<5;++i)if(!c.vinculos[a[i].buffer].imutavel)return 0;
        return 2;
    case 8:
        return op==Opcode::GDN_RECONSTRUIR && validar_reconstrucao_gdn(c,t);
    case 9:
        // U3b: T1 tiled records (ReplaySSM T1_TILED do Original) pela forma:
        // 15 acessos com checkpoint/records/cursor, TAMANHO=1, CAP16. O executor
        // so existe no gfx942; outro alvo nao chega aqui (binario U3 e gfx942).
        if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==15 && parametro(c,t,Parametro::TAMANHO)==1)
            return validar_gdn_t1_records(c,t);
        // PROF-GDN: FATIA do G2 (29 acessos, ENTRADA_ISOLADA 3; gdn_fatias_p3.h).
        if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==FATIA_ACESSOS &&
           parametro(c,t,Parametro::ENTRADA_ISOLADA)==FATIA_ENTRADA)return contrato_gdn_fatia(c,t);
        // G2 (R84): T4 fundido + saida BF16 mascarada + GDN_GATE (27 acessos, corpos_g2_r84.h).
        if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==G2_ACESSOS)return contrato_gdn_g2(c,t);
        // R67: T4 fundido (11 acessos): prep/gb das 4 linhas do request, estado do head e y/u por token.
        if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==11) {
            if(parametro(c,t,Parametro::TAMANHO)!=4 || parametro(c,t,Parametro::PARTES)!=4 ||
               parametro(c,t,Parametro::DIM_K)!=128 || parametro(c,t,Parametro::DIM_V)!=128 ||
               t.cabeca<0 || t.cabeca>=dimensoes_modelo::GDN_CABECAS_V || blockDim.x!=128)return 0;
            if(!gdn_span(c,a[0],1,TipoDado::F32,4*dimensoes_modelo::GDN_CANAIS_CONV) ||
               !gdn_span(c,a[1],1,TipoDado::F32,4*(2*dimensoes_modelo::GDN_CABECAS_V)) ||
               !gdn_span(c,a[2],3,TipoDado::F32,128*128))return 0;
            for(uint32_t i=3;i<11;++i)if(!gdn_span(c,a[i],2,TipoDado::F32,128))return 0;
            return 1;
        }
        // MACDECAY so em T4 (TAMANHO=4 explicito): T1 com o corpo T4 diverge do
        // ReplaySSM T1_TILED do Original e e recusado (prova GPU U3 R31).
        if(op!=Opcode::GDN_ATUALIZAR || t.acessos_quantidade!=8 || parametro(c,t,Parametro::TAMANHO)!=4 || parametro(c,t,Parametro::DIM_K)!=128 ||
           parametro(c,t,Parametro::DIM_V)!=128)return 0;
        for(uint32_t i=0;i<8;++i)if(!f32(i))return 0;
        return 2;
    case 11:
        // PROF-GDN: GATE do G2 por (request, head) (20 acessos, ENTRADA_ISOLADA 2; gdn_fatias_p3.h).
        if(op==Opcode::GDN_GATE && t.acessos_quantidade==GATE_P3_ACESSOS)return contrato_gdn_gate_p3(c,t);
        if(op!=Opcode::GDN_GATE || t.acessos_quantidade!=4 || t.quantidade!=128 ||
           parametro(c,t,Parametro::GEMMA) || !bf(0) || !bf(1) || !bf(2) || !bf(3) ||
           !c.vinculos[a[2].buffer].imutavel)return 0;
        return 2;
    case 12:
        if(op!=Opcode::COPIAR || t.acessos_quantidade!=2 || t.quantidade!=128*128 || !f32(0) || !f32(1))return 0;
        return 2;
    case 13: case 14: case 15: case 16: case 17: case 18: case 19:
        return validar_ple_composto(c,t,corpo);
    default: return 0;
    }
}
// U6 (CORPO 60..69): entrada/saida do target e controle MTP greedy na lista composta.
// R36 (D2): incluido so com o opt-in, para a closure default nao depender do header.
#include "saida_composta.h"
/** @llmdoc Valida a tarefa pelo contrato da forma; o publisher PLE a16 confere num_bonus vivo no dequeue. */
__device__ bool validar_tarefa(const ConfigRuntime& c, const TarefaGPU& t) {
    // R33: despacho unico por faixa de CORPO (faixas_corpo.h); cada faixa tem o
    // contrato da sua etapa e, sem a etapa compilada, e DESCRITOR_INVALIDO.
    // Nao ha predicado implicito CORPO>=3: a faixa HC (0..2) segue para os
    // contratos HC/genericos abaixo.
    switch(const uint64_t corpo=parametro(c,t,Parametro::CORPO);faixa_corpo(corpo)) {
    case FaixaCorpo::HC: break;
    case FaixaCorpo::GDN_PLE: {  // U3-GDN 3..12 / U3b-PLE 13..19
        const uint32_t r=validar_gdn_composto(c,t,corpo);
        if(r!=2)return r==1;
        break;  // 2: contrato de forma sobre um corpo existente (validado abaixo)
    }
    case FaixaCorpo::QSA:  // U4 20..39 (30..39 reservados: recusados pelo contrato)
        return qsa_composto::validar(c,t);
    case FaixaCorpo::MOE:  // U5 40..59
        return validar_moe_composto(c,t);
    case FaixaCorpo::SAIDA:  // U6 60..69
        return validar_saida_composta(c,t,corpo);
    default: return false;  // >=70: fora de qualquer faixa
    }
    // Corpo GEMM HC pedido (CORPO=2): contrato proprio; fora do contrato
    // e DESCRITOR_INVALIDO, nunca o GEMM generico em silencio.
    // PROF-TAREFA bit 1: os corpos abaixo (combine+norma, up+misturar, fatia/soma GSU) leem os acessos 0..2 dos slots do
    // descritor; o contrato confere os slots (prof_tarefa.h).
#define MK_PT_CONFERE(v) ((v) && ::megakernel::prof_tarefa::confere(c,t))
    // PORTE-395 INTEG: HC W8A16 da F3 (GEMM CORPO 2 com peso de 1 byte, NORMA CORPO 1 com resíduo F32) antes dos HC BF16.
    if(qsahc_hc_forma(c,t))return qsahc_hc_validar(c,t);
    // R72: combine + norma seguinte numa tarefa (HC_INJETAR, CORPO 1; hc_residual_rapido_r72.h).
    if(t.opcode==uint32_t(Opcode::HC_INJETAR) && parametro(c,t,Parametro::CORPO)==1)return MK_PT_CONFERE(validar_combine_norma(c,t));
    if(parametro(c,t,Parametro::CORPO)==2) {
        // PROF-FUSAO: up + HC_MISTURAR (contrato próprio em hc_up_misturar_fusao.h).
        if(t.opcode==uint32_t(Opcode::HC_MISTURAR))return MK_PT_CONFERE(validar_hc_up_misturar(c,t));
        // R72: up N32 (duas waves, um tile N16 cada; contrato próprio em gemm_hc_gsu_r72.h).
        if(t.opcode==uint32_t(Opcode::GEMM) && t.quantidade==32)return validar_gemm_hc_up32(c,t);
        // R72: fatia GSU / soma das fatias (contrato próprio em gemm_hc_gsu_r72.h).
        if(t.opcode==uint32_t(Opcode::GEMM_PARCIAL) || t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS))
            return MK_PT_CONFERE(validar_gemm_hc_gsu(c,t));
        return selecionar_gemm_hc_bf16(c,t);
    }
    // Corpo pedido pelo descritor sem contrato: DESCRITOR_INVALIDO, sem cair no
    // generico. Sem a arvore compilada o generico atende e o HOST registra
    // fallback_contrato (mk_atom_norma_hc_fallback_contrato).
    if(t.opcode==uint32_t(Opcode::NORMA) && (parametro(c,t,Parametro::CORPO)==1
       || parametro(c,t,Parametro::CORPO)==18
       ) &&
       !selecionar_norma_hc_bf16_tree(c,t,blockDim.x))return false;
    if(t.opcode==uint32_t(Opcode::PUBLICAR_ESTADO) && parametro(c,t,Parametro::ENTRADA_ISOLADA))
        return validar_publicacao_ple_caller(c,t);
    if(t.opcode==uint32_t(Opcode::GDN_RECONSTRUIR))return validar_reconstrucao_gdn(c,t);
    // PORTE-395 DEVICE-SERVE A4.3: conv PLE a16 (histórico BF16 gravado, que o laço genérico abaixo recusa).
    if(conv_ple_a16_forma(c,t))return contrato_conv_ple_a16(c,t);
    if(conv_ple_a16_m_forma(c,t))return contrato_conv_ple_a16_m(c,t);  // PORTE-395 DRAFT-M4: M tokens seguidos
    if(publicar_ple_a16_forma(c,t))return contrato_publicar_ple_a16(c,t);  // Aceite vivo; histórico a16 do prefixo
    // PORTE-395 ENGRAM-SERVE: gather sobre o nível quente (emb BF16 gravado, que o laço genérico abaixo recusa).
    if(ple_gather_engram_forma(c,t))return contrato_ple_gather_engram(c,t);
    const auto* a = c.acessos+t.acessos_inicio;
    for (uint32_t i=0; i<t.acessos_quantidade; ++i) {
        if (a[i].buffer >= c.nbuffers || a[i].modo < 1 || a[i].modo > 3) return false;
        const auto b=c.vinculos[a[i].buffer];
        // PLE usa IDs globais e span fisico de slots; a faixa virtual e validada pelo opcode.
        const bool ple_residente=static_cast<Opcode>(t.opcode)==Opcode::PLE_GATHER && i==1 &&
            a[i].modo==1 && inicio(a[i])==0 && ple_linhas::valido(b);
        if (!b.endereco || (!ple_residente &&
            (inicio(a[i]) > b.elementos || tamanho(a[i]) > b.elementos-inicio(a[i])))) return false;
        if ((a[i].modo&2) && (b.imutavel ||
            (b.dtype!=uint32_t(TipoDado::F32) && b.dtype!=uint32_t(TipoDado::I32) &&
             b.dtype!=uint32_t(TipoDado::I64)
             && !(b.dtype==uint32_t(TipoDado::BF16) && i==2 &&
                  t.opcode==uint32_t(Opcode::NORMA) && (t.quantidade==2560
                  ) &&
                  parametro(c,t,Parametro::GEMMA)==1 &&
                  c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16))
             && !(b.dtype==uint32_t(TipoDado::BF16) && i==3 &&
                  t.opcode==uint32_t(Opcode::GDN_GATE) && t.quantidade==128 &&
                  parametro(c,t,Parametro::GEMMA)==0 &&
                  c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16) &&
                  c.vinculos[a[1].buffer].dtype==uint32_t(TipoDado::BF16) &&
                  c.vinculos[a[2].buffer].dtype==uint32_t(TipoDado::BF16))
             && !(b.dtype==uint32_t(TipoDado::BF16) && parametro(c,t,Parametro::HC)==4 &&
                  ((t.opcode==uint32_t(Opcode::HC_MISTURAR) && i==0) ||
                   (t.opcode==uint32_t(Opcode::HC_INJETAR) && i>=3 && i%2==1) ||
                   (t.opcode==uint32_t(Opcode::HC_ATIVAR) && i==1 &&
                    c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16))))
             ))) return false;
    }
    const auto op=static_cast<Opcode>(t.opcode);
    if (implementado_ple(op)) return validar_ple(c,t);
    if (implementado_qsa(op)) return validar_qsa(c,t);
    if (implementado_moe(op)) return validar_moe(c,t);
    if (implementado_saida(op)) return validar_saida(c,t);
    if (op == Opcode::FIM) return t.acessos_quantidade == 0;
    if (op == Opcode::NORMA || op == Opcode::GDN_GATE) {
        float eps=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS,0x358637bdu)));
        uint32_t out=op == Opcode::NORMA ? 2 : 3;
        // Política nova e exclusiva do caller Indexer Gemma HIP no-quant.
        // Flag16 e as normas GDN/HC/DualTriton conservam o contrato anterior.
        if(t.flags==0x51434e17u) {
        if(op!=Opcode::NORMA || t.acessos_quantidade!=3 || t.quantidade!=128 ||
            parametro(c,t,Parametro::GEMMA)!=1 ||
            parametro(c,t,Parametro::EPS_BITS,0x358637bdu)!=0x358637bdu ||
            c.vinculos[a[0].buffer].dtype!=uint32_t(TipoDado::BF16) ||
            c.vinculos[a[1].buffer].dtype!=uint32_t(TipoDado::BF16) ||
            c.vinculos[a[2].buffer].dtype!=uint32_t(TipoDado::BF16))return false;
        }
        return t.acessos_quantidade == out+1 && t.quantidade <= 65536 &&
            parametro(c,t,Parametro::GEMMA) <= 1 && isfinite(eps) && eps > 0 &&
            faixa_float(c,a[0],1,t.quantidade) && faixa_float(c,a[1],1,t.quantidade) &&
            (out == 2 || faixa_float(c,a[2],1,t.quantidade)) && faixa_float(c,a[out],2,t.quantidade);
    }
    if (op == Opcode::CONVOLUCAO) {
        uint64_t kernel=parametro(c,t,Parametro::KERNEL), dilatacao=parametro(c,t,Parametro::DILATACAO), n=t.quantidade;
        if (t.acessos_quantidade!=4 || kernel<2 || kernel>32 || !dilatacao || dilatacao>32 || !n) return false;
        // ENTRADA_ISOLADA=1 habilita apenas a equacao BF16 literal, sem mudar ABI.
        uint64_t literal=parametro(c,t,Parametro::ENTRADA_ISOLADA);
        if(literal==2) {
            if(kernel!=4 || dilatacao!=3 || c.vinculos[a[0].buffer].dtype!=uint32_t(TipoDado::BF16) ||
               c.vinculos[a[1].buffer].dtype!=uint32_t(TipoDado::BF16))return false;
        } else
        if (literal>1 || (literal && (kernel!=4 || dilatacao!=1 ||
            c.vinculos[a[0].buffer].dtype!=uint32_t(TipoDado::BF16) ||
            c.vinculos[a[1].buffer].dtype!=uint32_t(TipoDado::BF16)))) return false;
        return faixa_float(c,a[0],1,n) && faixa_float(c,a[1],1,n*kernel) &&
            faixa_float(c,a[2],3,n*(kernel-1)*dilatacao) && faixa_float(c,a[3],2,n);
    }
    if (op == Opcode::GDN_PREPARAR) {
        uint64_t hk=parametro(c,t,Parametro::HEADS_K), hv=parametro(c,t,Parametro::HEADS_V),
            dk=parametro(c,t,Parametro::DIM_K), dv=parametro(c,t,Parametro::DIM_V);
        if (t.acessos_quantidade!=7 || !hk || hk>128 || !hv || hv>128 || hv%hk || !dk || dk>512 || !dv || dv>512) return false;
        uint64_t counts[]={2*hk*dk+hv*dv,hv,hv,hv,hv,2*hk*dk+hv*dv,2*hv};
        for (uint32_t i=0;i<7;++i) if (!faixa_float(c,a[i],i<5 ? 1 : 2,counts[i])) return false;
        if (c.vinculos[a[3].buffer].dtype==gguf_vinculos::PREFIXO)
            for (uint64_t h=0;h<hv;++h) {
                float coeficiente=ler_float(c,a[3],h);
                if (!(coeficiente<0.0f) || !isfinite(coeficiente)) return false;
            }
        return true;
    }
    if (op == Opcode::GDN_ATUALIZAR) {
        uint64_t dk=parametro(c,t,Parametro::DIM_K),dv=parametro(c,t,Parametro::DIM_V);
        if ((t.acessos_quantidade!=7 && t.acessos_quantidade!=8) || !dk || dk>512 || !dv || dv>512) return false;
        uint64_t counts[]={dk,dk,dv,1,1,dk*dv,dv};
        for (uint32_t i=0;i<7;++i) if (!faixa_float(c,a[i],i<5 ? 1 : i==5 ? 3 : 2,counts[i])) return false;
        if (t.acessos_quantidade==8 && (c.vinculos[a[7].buffer].dtype!=uint32_t(TipoDado::F32) || !faixa_float(c,a[7],2,dv))) return false;
        return true;
    }
    if (op == Opcode::GEMM_PARCIAL || op == Opcode::SOMAR_PARCIAIS) {
        uint64_t m=parametro(c,t,Parametro::M), n=parametro(c,t,Parametro::N), partes=parametro(c,t,Parametro::PARTES);
        if (!m || m>8 || !n || n>65536 || !partes || partes>128 || !t.quantidade || t.inicio>n || t.quantidade>n-t.inicio) return false;
        if (op == Opcode::GEMM_PARCIAL) {
            uint64_t k=parametro(c,t,Parametro::K),k0=parametro(c,t,Parametro::K_INICIO),nk=parametro(c,t,Parametro::K_QUANTIDADE);
            if (!k || k>65536 || !nk || k0>k || nk>k-k0 || t.acessos_quantidade!=1+2*m ||
                !faixa_float(c,a[0],1,(t.quantidade-1)*k+nk) || inicio(a[0])!=uint64_t(t.inicio)*k+k0) return false;
            for (uint32_t r=0;r<m;++r)
                if (!faixa_float(c,a[1+2*r],1,nk) || !faixa_float(c,a[2+2*r],2,t.quantidade)) return false;
        } else {
            if (t.acessos_quantidade!=m*(partes+1)) return false;
            for (uint32_t r=0;r<m;++r) for (uint32_t j=0;j<=partes;++j)
                if (!faixa_float(c,a[r*(partes+1)+j],j==partes ? 2 : 1,t.quantidade)) return false;
        }
        return true;
    }
    if (op == Opcode::HC_ATIVAR || op == Opcode::MLP_ATIVAR) {
        uint32_t out=op == Opcode::HC_ATIVAR ? 1 : 2;
        if (t.acessos_quantidade != out+1) return false;
        uint64_t hc=parametro(c,t,Parametro::HC);
        if (op == Opcode::HC_ATIVAR && (!hc || hc>64)) return false;
        for (uint32_t i=0;i<=out;++i)
            if (!faixa_float(c,a[i],i == out ? 2 : 1,tamanho(a[0]))) return false;
        return true;
    }
    if (op == Opcode::HC_MISTURAR || op == Opcode::HC_INJETAR) {
        uint64_t hc=parametro(c,t,Parametro::HC), n=t.quantidade;
        if (!hc || hc>64 || !n) return false;
        if (op == Opcode::HC_MISTURAR) {
            if (t.acessos_quantidade != 1+2*hc || !faixa_float(c,a[0],2,n)) return false;
            for (uint32_t i=1;i<t.acessos_quantidade;++i) if (!faixa_float(c,a[i],1,n)) return false;
        } else {
            if (t.acessos_quantidade != 2+2*hc || !faixa_float(c,a[0],1,n) || !faixa_float(c,a[1],1,hc)) return false;
            for (uint32_t h=0;h<hc;++h)
                if (!faixa_float(c,a[2+2*h],1,n) || !faixa_float(c,a[3+2*h],2,n)) return false;
        }
        return true;
    }
    if (op == Opcode::COPIAR || op == Opcode::SOMAR) {
        uint32_t n = op == Opcode::COPIAR ? 2 : 3;
        if (t.acessos_quantidade != n || !t.quantidade) return false;
        for (uint32_t i=0; i<n; ++i)
            if (tamanho(a[i]) != t.quantidade || a[i].modo != (i == n-1 ? 2u : 1u) ||
                c.vinculos[a[i].buffer].dtype != uint32_t(TipoDado::F32)) return false;
        return true;
    }
    if (op == Opcode::GEMM) {
        uint64_t m=parametro(c,t,Parametro::M), n=parametro(c,t,Parametro::N), k=parametro(c,t,Parametro::K);
        // Marker PTPC separado; defaults FP8=0/1 mantêm o contrato original.
        if(parametro(c,t,Parametro::FP8)==2) {
            if(t.acessos_quantidade<5)return false;
            bool draft=false;
            const uint64_t row0=draft?inicio(a[0])/k:0;
            if(!m || (m>4
                ) || !n || n%16 || !k || k%32 ||
                !((n==dimensoes_modelo::GDN_LINHA_PORTAS && k==dimensoes_modelo::OCULTO) ||
                  (n==dimensoes_modelo::OCULTO && k==dimensoes_modelo::GDN_DIM_V)
                ) ||
                t.quantidade!=16 || t.inicio%16 || t.inicio>=n ||
                t.acessos_quantidade!=4+m || gemm_expert(c,t) ||
                parametro(c,t,Parametro::ENTRADA_ISOLADA)>1)return false;
            uint64_t counts[]={m*k,n*k,m,n};
            for(uint32_t i=0;i<4;++i)if(a[i].modo!=1 || inicio(a[i])!=(i==0?row0*k:i==2?row0:0) ||
                tamanho(a[i])!=counts[i] || c.vinculos[a[i].buffer].dtype!=
                uint32_t(i<2?TipoDado::FP8:TipoDado::F32))return false;
            for(uint32_t r=0;r<m;++r)if(a[4+r].modo!=2 ||
                a[4+r].buffer!=a[4].buffer || inicio(a[4+r])!=(row0+r)*n+t.inicio ||
                tamanho(a[4+r])!=16 || c.vinculos[a[4+r].buffer].dtype!=uint32_t(TipoDado::F32))return false;
            return true;
        }
        bool quant=parametro(c,t,Parametro::FP8) != 0, expert=gemm_expert(c,t);
        uint64_t first_draft=0;
        uint32_t escala=expert ? 3 : 2, leituras=2+uint32_t(quant)+uint32_t(expert);
        if (!m || !n || !k || m>(expert ? 8u : 32u) || n>(expert ? 65536u : 1048576u) || k>65536 || !t.quantidade ||
            t.inicio>n || t.quantidade>n-t.inicio || t.acessos_quantidade != leituras+m) return false;
        if (a[0].modo!=1 || a[1].modo!=1 || !tipo_float(c.vinculos[a[0].buffer]) ||
            tamanho(a[0])!=m*k || inicio(a[1])!=uint64_t(t.inicio)*k || tamanho(a[1])!=uint64_t(t.quantidade)*k) return false;
        if (expert) {
            if (!quant || m!=1 || t.requisicao<0 || t.requisicao>=8 ||
                parametro(c,t,Parametro::SLOT)>63 || a[2].modo!=1 || tamanho(a[2])!=1 ||
                c.vinculos[a[2].buffer].dtype!=uint32_t(TipoDado::I64)) return false;
            int64_t id=reinterpret_cast<const int64_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])];
            if (!resolver_expert(c,a[1],id).endereco || !resolver_expert(c,a[escala],id).endereco) return false;
        }
        if (quant) {
            uint64_t cols=(k+127)/128, first=(t.inicio/128)*cols, count=((t.inicio+t.quantidade+127)/128-t.inicio/128)*cols;
            if ((c.vinculos[a[1].buffer].dtype!=uint32_t(TipoDado::FP8) &&
                 !gguf_vinculos::valido(c.vinculos[a[1].buffer])) || a[escala].modo!=1 ||
                c.vinculos[a[escala].buffer].dtype!=uint32_t(TipoDado::F32) ||
                inicio(a[escala])!=first || tamanho(a[escala])!=count) return false;
        } else if (!tipo_float(c.vinculos[a[1].buffer])) return false;
        for (uint32_t i=0; i<m; ++i)
            if (a[leituras+i].modo!=2 || a[leituras+i].buffer!=a[leituras].buffer ||
                c.vinculos[a[leituras+i].buffer].dtype!=uint32_t(TipoDado::F32) ||
                inicio(a[leituras+i])!=(first_draft+i)*n+t.inicio || tamanho(a[leituras+i])!=t.quantidade) return false;
        return true;
    }
    return false;
}
// R67: corpos com a mesma sequencia de operacoes por elemento (corpos_r67.h).
} // namespace megakernel::operadores
#include "corpos_r67.h"
namespace megakernel::operadores {
// DRAFT-ATT bit 1: a norma HC avulsa pelo corpo R72 (o mesmo de baixo), fora de linha. false = forma recusada pelo R72
// (o chamador segue a cadeia de sempre) ou sem o corpo R72 compilado.
__device__ __noinline__ bool draft_att_norma_direta(const ConfigRuntime& c,const TarefaGPU& t) {
    return hc_norma_rapida(c,t);
}
__device__ void executar(const ConfigRuntime& c, const TarefaGPU& t) {
    MK_DD_MARCA(0);  // DESPACHO-GFX950 (só medição)
    MK_DD_F(1,1); MK_DD_F(2,0);  // DESPACHO-DIRETO (só medição): executar depois do prólogo
    MK_DD_F(2,1);  // DESPACHO-DIRETO (só medição): fim dos testes X15
    // PROF-TAREFA bit 2 (despacho direto): os corpos HC pequenos do caminho crítico saem antes da cadeia de testes
    // abaixo (faixa, GDN/PLE/QSA/MoE/saída por opcode e CORPO, cada parametro() uma chamada com idas à LDS). Mesma
    // escolha: nenhum teste anterior aceita (GEMM_PARCIAL|SOMAR_PARCIAIS, CORPO 2), (HC_MISTURAR, CORPO 2) nem
    // (HC_INJETAR, CORPO 1) — CORPO 1/2 é a faixa HC, fora do switch GDN/PLE, e implementado_ple/qsa/moe/saida não
    // contêm esses opcodes; o contrato já foi conferido por validar_tarefa com a mesma seleção.
    {
        const uint32_t o=t.opcode;
        const uint64_t corpo=MK_PT_CORPO(c,t);
        // PORTE-395 INTEG: HC W8A16 da F3 (contrato em validar_tarefa pela mesma forma) antes dos corpos HC BF16.
        if(corpo<=2 && qsahc_hc_forma(c,t)) { qsahc_hc_executar(c,t); return; }
        if(corpo==2 && (o==uint32_t(Opcode::GEMM_PARCIAL) || o==uint32_t(Opcode::SOMAR_PARCIAIS))) {
            MK_DD_CHAMAR(executar_gemm_hc_gsu(c,t)); return;
        }
        if(corpo==2 && o==uint32_t(Opcode::HC_MISTURAR)) { MK_DD_CHAMAR(executar_hc_up_misturar(c,t)); return; }
        if(corpo==1 && o==uint32_t(Opcode::HC_INJETAR)) { executar_combine_norma(c,t); return; }
        // PROF-TAREFA bit 32 (despacho geral): as demais classes do caminho crítico pelo mesmo CORPO já lido, antes da
        // cadeia abaixo. Mesma escolha: na faixa GDN, nenhum teste anterior ao switch por CORPO aceita CORPO 4/6 (o
        // de GDN_RECONSTRUIR exige esse opcode; os de FATIA/GATE/G2/T4/rápido exigem CORPO 9/11), e os contratos de
        // CORPO 4 (GEMM) e 6 (CONVOLUCAO) fixam o opcode; na faixa MoE, o case MOE do switch por faixa é o primeiro.
        if(corpo==4) {
            // PORTE-395 INTEG: a densa W8A16 (F3-GDN) antes das formas BF16.
            if(gdn_densa_w8a16_forma(c,t)) { executar_gdn_densa_w8a16(c,t); return; }
            executar_gdn_densa_direta(c,t); return;
        }
        // PORTE-395 INTEG: a recorrência da F3-GDN (CORPOS 6/9/11 com ENTRADA_ISOLADA 7) antes das formas desses CORPOS
        // (o CORPO 6 desvia ENTRADA_ISOLADA ≥ 2 para o G1); o contrato já foi conferido por validar_tarefa.
        if(corpo==6 || corpo==9 || corpo==11)
            if(const uint32_t rec=gdn_rec_forma(c,t)) { executar_gdn_rec(c,t,rec); return; }
        if(corpo==6) {
            const uint64_t iso=parametro(c,t,Parametro::ENTRADA_ISOLADA);
            if(iso>=2) { executar_conv_prep_g1(c,t); return; }
            if(iso==1)executar_conv_gdn_r73(c,t); else executar_conv_gdn_pool(c,t);
            return;
        }
        if(corpo>=40 && corpo<=59) { MK_DD_CHAMAR(executar_moe_composto_direto(c,t,corpo)); return; }
        // DRAFT-ATT bit 1 (P2 DRAFT-ATT): o FIM (sentinela sem acessos, sem corpo) e a norma HC Gemma BF16 avulsa (NORMA
        // CORPO 1: hc_norm da 1a camada e do misturador final, 4 tarefas cada; a do meio é fundida no combine) saem antes
        // da cadeia de testes abaixo. No ATT dos drafts as duas passavam ~10 µs na cadeia (FIM 14 µs, norma 15 µs contra
        // 3,6 do combine+norma), em esperas de cargas dependentes das funções de seleção. Mesma escolha: nenhum teste
        // anterior aceita (NORMA, CORPO 1) nem FIM (faixa HC fora do switch GDN/PLE/QSA/MoE/saída; implementado_* não
        // contêm NORMA/FIM; no fim da cadeia o FIM não casa nenhum corpo); a norma passou por validar_tarefa com
        // selecionar_norma_hc_bf16_tree, que é a condição do corpo R72 abaixo; se hc_norma_rapida recusar a forma, segue
        // a cadeia de sempre. Mesmo corpo, mesmos bits.
        // Um teste composto e a norma numa função fora de linha, depois dos corpos diretos frequentes (GSU, up+mix,
        // combine, densa, conv, MoE): o despacho das tarefas do target só ganha esse teste nas classes restantes.
        if(o==uint32_t(Opcode::FIM) || (corpo==1 && o==uint32_t(Opcode::NORMA))) {
            if(o==uint32_t(Opcode::FIM) || draft_att_norma_direta(c,t)) return;
        }
    }
    const auto* a=c.acessos+t.acessos_inicio;
    const auto op=static_cast<Opcode>(t.opcode);
    // R33: despacho unico por faixa (mesma tabela de validar_tarefa). MoE e
    // saida tem executores proprios; HC e GDN/PLE seguem abaixo.
    const uint64_t corpo_pt=MK_PT_CORPO(c,t);
    FaixaCorpo faixa_pt;
    [[clang::always_inline]] faixa_pt=faixa_corpo(corpo_pt);
    switch(const uint64_t corpo=corpo_pt;faixa_pt) {
    // QSA (20..39) nao passa por aqui: os corpos qsa_*_corpo chamam
    // executar(); o scheduler (persistente.hip) despacha a faixa QSA direto
    // para qsa_composto::executar, sem ciclo executar->corpo QSA->executar.
    case FaixaCorpo::MOE: executar_moe_composto(c,t);return;
    case FaixaCorpo::SAIDA: if(executar_saida_composta(c,t,corpo))return; break;
    default: break;
    }
    if(op==Opcode::GDN_RECONSTRUIR) { executar_reconstrucao_gdn(c,t);return; }
    // PROF-GDN: FATIA (CORPO 9, 29 acessos, ENTRADA_ISOLADA 3) e GATE (CORPO 11, 20 acessos); contratos em
    // validar_gdn_composto. Antes dos ramos G2/R67.
    if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==FATIA_ACESSOS && parametro(c,t,Parametro::CORPO)==9 &&
       parametro(c,t,Parametro::ENTRADA_ISOLADA)==FATIA_ENTRADA) {
        executar_gdn_fatia(c,t);return;
    }
    if(op==Opcode::GDN_GATE && t.acessos_quantidade==GATE_P3_ACESSOS && parametro(c,t,Parametro::CORPO)==11) {
        executar_gdn_gate_p3(c,t);return;
    }
    // G2 (R84): CORPO 9 com 27 acessos (contrato em validar_gdn_composto).
    if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==G2_ACESSOS && parametro(c,t,Parametro::CORPO)==9) {
        executar_gdn_g2(c,t);return;
    }
    // R67: T4 fundido (CORPO 9, 11 acessos; contrato em validar_gdn_composto).
    if(op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==11 && parametro(c,t,Parametro::CORPO)==9) {
        executar_gdn_atualizar_t4_fundido(c,t);return;
    }
    // R67: MACDECAY T4 (CORPO 9, 8 acessos) pelo corpo com a mesma sequencia por elemento (corpos_r67.h).
    if(op==Opcode::GDN_ATUALIZAR && parametro(c,t,Parametro::CORPO)==9 && gdn_atualizar_rapido_forma(c,t)) {
        executar_gdn_atualizar_rapido(c,t);return;
    }
    switch(parametro(c,t,Parametro::CORPO)) {
    case 4:
        if(gdn_densa_w8a16_forma(c,t)) {executar_gdn_densa_w8a16(c,t);return;}  // PORTE-395 INTEG: W8A16 (F3-GDN)
        MK_DD_CHAMAR(executar_gemm_gdn_densa(c,t));return;  // densa BF16 lane16 (qkvzba/out)
    case 6:
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)>=2) {executar_conv_prep_g1(c,t);return;}
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==1)executar_conv_gdn_r73(c,t); else executar_conv_gdn_pool(c,t);return;
    case 10:
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==2) {executar_publicar_gdn_g2(c,t);return;}
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==1)executar_publicar_gdn_r73(c,t); else executar_publicar_gdn(c,t);return;
    case 12: executar_copiar_estado_r73(c,t);return;  // contrato de forma ja aceito (CORPO 12)
    case 13: executar_snapshot_ple(c,t);return;
    case 16: executar_bf16_ple(c,t);return;
    case 17: executar_gemm_ple(c,t);return;
    case 19: executar_conv_ple_pool(c,t);return;
    case 18: if(norma_ple_a16_forma(c,t)) {executar_norma_ple_a16(c,t);return;} break;  // PORTE-395 A4.3: norma a16
    // 14/15/18: publishers/hash/gather/gate/NORMA existentes abaixo (contrato ja validado)
    case 9: if(t.acessos_quantidade==15) {executar_gdn_t1_records(c,t);return;} break;  // T1 por forma
    default: break;  // 7/8/9/11/12: corpos existentes abaixo (contrato ja validado)
    }
    if (implementado_ple(op)) { executar_ple(c,t); return; }
    if (implementado_qsa(op)) { executar_qsa(c,t); return; }
    if (implementado_moe(op)) { executar_moe(c,t); return; }
    if (implementado_saida(op)) { executar_saida(c,t); return; }
    if (t.opcode==uint32_t(Opcode::HC_INJETAR) && parametro(c,t,Parametro::CORPO)==1) {
        executar_combine_norma(c,t); return;  // R72: contrato já conferido por validar_tarefa
    }
    if (t.opcode==uint32_t(Opcode::HC_MISTURAR) && parametro(c,t,Parametro::CORPO)==2) {
        executar_hc_up_misturar(c,t); return;  // PROF-FUSAO: contrato já conferido por validar_tarefa
    }
    // R72: mesma expressão por elemento; fora da forma BF16/HC4 o corpo de produção abaixo atende.
    if ((t.opcode==uint32_t(Opcode::HC_ATIVAR) || t.opcode==uint32_t(Opcode::HC_MISTURAR) ||
         t.opcode==uint32_t(Opcode::HC_INJETAR)) && hc_residual_rapido(c,t)) return;
    if (t.opcode==uint32_t(Opcode::GEMM) && t.quantidade==32 && parametro(c,t,Parametro::CORPO)==2) {
        executar_gemm_hc_up32(c,t); return;  // R72: contrato já conferido por validar_tarefa
    }
    // R72: contrato já conferido por validar_tarefa (CORPO 2 + opcode da fatia/soma).
    if ((t.opcode==uint32_t(Opcode::GEMM_PARCIAL) || t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS)) &&
        parametro(c,t,Parametro::CORPO)==2) {
        executar_gemm_hc_gsu(c,t); return;
    }
    if (selecionar_gemm_hc_bf16(c,t)) { executar_gemm_hc_bf16_rapido(c,t); return; }  // R67
    // Gemma BF16 PLE q1 M1–8 e q4 até32: cada thread representa duas lanes
    // da CTA Original de 256. Grid e scheduler permanecem inalterados.
    if (selecionar_norma_hc_bf16_tree(c,t,blockDim.x)) {
        if (hc_norma_rapida(c,t)) return;  // R72: mesma árvore, cargas empacotadas (hc_residual_rapido_r72.h)
        __shared__ float linhas_gemma[16];
        __shared__ float inversa_gemma;
        for (uint32_t metade=0;metade<2;++metade) {
            const uint32_t virtual_tid=threadIdx.x+128*metade;
            // LLIR Original: p0+p1, depois p2..p15, sem FMA.
            float parcial=0.0f;
            for (uint32_t j=0;j<16;++j) {
                const uint32_t i=8*virtual_tid+(j%8)+(j/8)*2048;
                const float x=i<2560 ? ler_float(c,a[0],i) : 0.0f;
                const float quadrado=__fmul_rn(x,x);
                parcial=j==0 ? quadrado : __fadd_rn(parcial,quadrado);
            }
            // DPP row_shr:8,4,2,1; somente a lane 15 será consumida.
            for (uint32_t d=8;d;d/=2) {
                const float anterior=__shfl_up(parcial,d,16);
                if ((threadIdx.x%16)>=d) parcial=__fadd_rn(parcial,anterior);
            }
            if ((threadIdx.x%16)==15)
                linhas_gemma[metade*8+threadIdx.x/16]=parcial;
        }
        __syncthreads();
        if (!threadIdx.x) {
            float waves[4];
            for (uint32_t w=0;w<4;++w) {
                const uint32_t b=4*w;
                // Lane63 após row_bcast15 e row_bcast31 no Original.
                waves[w]=__fadd_rn(
                    __fadd_rn(linhas_gemma[b+3],linhas_gemma[b+2]),
                    __fadd_rn(linhas_gemma[b+1],linhas_gemma[b]));
            }
            // LDS -> quad_perm [2,3,0,1], depois [1,0,3,2].
            const float total=__fadd_rn(__fadd_rn(waves[0],waves[2]),
                                       __fadd_rn(waves[1],waves[3]));
            const float media=__fdiv_rn(total,2560.0f);
            const float eps=__uint_as_float(0x358637bdu);
            inversa_gemma=__builtin_amdgcn_rsqf(__fadd_rn(eps,media));
        }
        __syncthreads();
        for (uint32_t i=threadIdx.x;i<2560;i+=blockDim.x) {
            const float affine=__fadd_rn(ler_float(c,a[1],i),1.0f);
            const float normalizado=__fmul_rn(ler_float(c,a[0],i),inversa_gemma);
            const float valor=__fmul_rn(normalizado,affine);
            reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])+i]=
                uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
        }
        return;
    }
    // Candidato privado Q/K DualRMSNorm, BF16 D256. Cache Triton:
    // uma wave64, quatro colunas contíguas/lane, ADD separado e rsq HW.
    // O opcode genérico e o cast truncado do indexer permanecem abaixo.
    if (op==Opcode::NORMA && t.flags==0x51434e16u && blockDim.x==128 &&
        t.quantidade==256 && a[0].buffer==0 && a[1].buffer==1 && a[2].buffer==2 &&
        parametro(c,t,Parametro::GEMMA)==1 &&
        parametro(c,t,Parametro::EPS_BITS)==0x358637bdu &&
        c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16) &&
        c.vinculos[a[1].buffer].dtype==uint32_t(TipoDado::BF16) &&
        c.vinculos[a[2].buffer].dtype==uint32_t(TipoDado::BF16) &&
        c.vinculos[0].elementos==256 && c.vinculos[1].elementos==256 &&
        c.vinculos[2].elementos==256 &&
        inicio(a[0])==0 && inicio(a[1])==0 && inicio(a[2])==0) {
        __shared__ float inversa_dual;
        float parcial=0.0f;
        if (threadIdx.x<64) {
            for (uint32_t j=0;j<4;++j) {
                // Original seleciona Q/K com cargas mascaradas e soma x+0.
                const float x=__fadd_rn(ler_float(c,a[0],4*threadIdx.x+j),0.0f);
                const float quadrado=__fmul_rn(x,x);
                parcial=j==0 ? quadrado : __fadd_rn(parcial,quadrado);
            }
        }
        // LLIR DPP row_shr8/4/2/1, row_bcast15 e row_bcast31.
        for (uint32_t d=8;d;d/=2) {
            const float anterior=__shfl_up(parcial,d,16);
            if ((threadIdx.x%16)>=d) parcial=__fadd_rn(anterior,parcial);
        }
        const float linha_anterior=__shfl(parcial,15,32);
        if ((threadIdx.x%32)>=16) parcial=__fadd_rn(linha_anterior,parcial);
        const float metade_anterior=__shfl(parcial,31,64);
        if (threadIdx.x==63) {
            const float soma=__fadd_rn(metade_anterior,parcial);
            const float media=__fdiv_rn(soma,256.0f);
            inversa_dual=__builtin_amdgcn_rsqf(__fadd_rn(
                __uint_as_float(0x358637bdu),media));
        }
        __syncthreads();
        for (uint32_t i=threadIdx.x;i<256;i+=blockDim.x) {
            const float affine=__fadd_rn(ler_float(c,a[1],i),1.0f);
            const float normalizado=__fmul_rn(
                __fadd_rn(ler_float(c,a[0],i),0.0f),inversa_dual);
            const float valor=__fmul_rn(affine,normalizado);
            reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])+i]=
                uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
        }
        return;
    }
    // R54 (D-R32-1): GDN_GATE BF16 (CORPO 11) na árvore do
    // _sigmoid_rmsnorm_kernel Triton Original (gated.py; LLIR/ISA do triton-cache:
    // blocked sizePerThread [1,2] x 64 lanes, uma wave64 por linha D128, sem FMA).
    // Lane l: x[2l]^2 + x[2l+1]^2; DPP row_shr 8/4/2/1 (bound_ctrl: 0 fora da linha
    // de 16); row_bcast15 (linhas 1/3) e row_bcast31; lane 63 = (R0+R1)+(R2+R3).
    // Média *1/128, +eps, v_rsq. normalized = RNE(rsq*x), affine = RNE(normalized*w),
    // sigmoid = 1/(1+exp2((0-g)*log2e)) IEEE, saída RNE(affine*sigmoid); NaN -> 0x7FFF.
    // Só a wave 0 trabalha (lane l escreve 2l e 2l+1), sem LDS nem barreira.
    if (op==Opcode::GDN_GATE && parametro(c,t,Parametro::CORPO)==11 && blockDim.x==128 &&
        t.quantidade==128 && c.vinculos[a[3].buffer].dtype==uint32_t(TipoDado::BF16)) {
        if (threadIdx.x<64) {
            const uint32_t l=threadIdx.x;
            const float x0=ler_float(c,a[0],2*l),x1=ler_float(c,a[0],2*l+1);
            float parcial=__fadd_rn(__fmul_rn(x0,x0),__fmul_rn(x1,x1));
            for (uint32_t d=8;d;d/=2) {
                const float anterior=__shfl_up(parcial,d,16);
                if ((l%16)>=d) parcial=__fadd_rn(anterior,parcial);
            }
            const float r0=__shfl(parcial,15,64),r1=__shfl(parcial,31,64);
            const float r2=__shfl(parcial,47,64),r3=__shfl(parcial,63,64);
            const float total=__fadd_rn(__fadd_rn(r0,r1),__fadd_rn(r2,r3));
            const float inversa=__builtin_amdgcn_rsqf(
                __fadd_rn(__fmul_rn(total,0.0078125f),__uint_as_float(0x358637bdu)));
            uint16_t* y=reinterpret_cast<uint16_t*>(c.vinculos[a[3].buffer].endereco)+inicio(a[3]);
            for (uint32_t j=0;j<2;++j) {
                const uint32_t i=2*l+j;
                const float normalizado=rne_bf16_triton(__fmul_rn(inversa,j ? x1 : x0));
                const float affine=rne_bf16_triton(__fmul_rn(normalizado,ler_float(c,a[2],i)));
                const float e=exp2f(__fmul_rn(__fsub_rn(0.0f,ler_float(c,a[1],i)),0x1.715476p+0f));
                const float valor=__fmul_rn(__fdiv_rn(1.0f,__fadd_rn(e,1.0f)),affine);
                y[i]=valor!=valor ? uint16_t(0x7fffu) : uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
            }
        }
        return;
    }
    if (op == Opcode::NORMA || op == Opcode::GDN_GATE) {
        // Quatro waves de 32 lanes. Todos participam das duas barreiras.
        __shared__ float reducoes[4];
        float soma=0;
        if (op == Opcode::NORMA && t.flags==0x51434e17u) {
            // R37 (D-R32-1): ordem da soma de quadrados do Original, aiter
            // fused_qk_rmsnorm_group_quant no-quant n=128 (validar() fixa n=128):
            // BlockSize 64 = WARP 64, thread_data_size 4, sem interleave. A lane l<32
            // acumula x[4l..4l+3] em ordem a partir de 0; wave_reduce DPP quad_perm
            // [1,0,3,2], [2,3,0,1], row_half_mirror, row_mirror (== xor 1,2,4,8 após
            // as etapas anteriores, pois a soma é comutativa), row_bcast15/31 e leitura
            // da lane 63: ((R0+R1)+(R2+R3)) com R2=R3=0 (lanes 32..63 sem dados).
            // A borboleta xor 1..16 em 32 lanes produz R0+R1 bit a bit; +0 é exato.
            if (threadIdx.x<32)
                for (uint32_t k=0;k<4;++k) {
                    const float x=ler_float(c,a[0],4*threadIdx.x+k);
                    soma+=x*x;
                }
            for (uint32_t d=1;d<=16;d*=2) soma+=__shfl_xor(soma,d,32);
            if (!threadIdx.x) {reducoes[0]=soma; reducoes[1]=0.0f; reducoes[2]=0.0f; reducoes[3]=0.0f;}
        } else
        {
            for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
                float x=ler_float(c,a[0],i); soma+=x*x;
            }
            for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
            if (!(threadIdx.x%32)) reducoes[threadIdx.x/32]=soma;
        }
        __syncthreads();
        if (!threadIdx.x) {
            float eps=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS,0x358637bdu)));
            reducoes[0]=rsqrtf(((reducoes[0]+reducoes[1])+(reducoes[2]+reducoes[3]))/t.quantidade+eps);
        }
        __syncthreads();
        bool gdn=op == Opcode::GDN_GATE, gemma=parametro(c,t,Parametro::GEMMA)!=0;
        for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            float w=ler_float(c,a[gdn ? 2 : 1],i);
            if(gdn && c.vinculos[a[3].buffer].dtype==uint32_t(TipoDado::BF16)) {
                // _sigmoid_rmsnorm_kernel: normalizado BF16, affine BF16, depois gate.
                float norm=arredondar_bf16(ler_float(c,a[0],i)*reducoes[0]);
                float affine=arredondar_bf16(norm*w);
                float gate=1.0f/(1.0f+exp2f(-ler_float(c,a[1],i)*0x1.715476p+0f));
                reinterpret_cast<uint16_t*>(c.vinculos[a[3].buffer].endereco)[inicio(a[3])+i]=
                    uint16_t(__float_as_uint(arredondar_bf16(affine*gate))>>16);
                continue;
            }
            float valor;
                valor=(ler_float(c,a[0],i)*reducoes[0])*(gemma ? 1.0f+w : w);
            if (!gdn && t.flags==0x51434e17u)
                // OPUS rm2: somente publicação no gfx942.
                reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])+i]=
                    uint16_t(__float_as_uint(valor)>>16);
            else
            if (!gdn && t.flags==0x51434e16u)
                reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])+i]=
                    uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
            else
            if (!gdn && c.vinculos[a[2].buffer].dtype==uint32_t(TipoDado::BF16))
                reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])+i]=
                    uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
            else
            // GDN F32: affine*tl.sigmoid(gate) do _sigmoid_rmsnorm_kernel (gated.py:284).
            saida_float(c,a[gdn ? 3 : 2])[i]=gdn ? valor*sigmoid_triton(ler_float(c,a[1],i)) : valor;
        }
    } else if (op == Opcode::CONVOLUCAO) {
        if(conv_ple_a16_forma(c,t)) { executar_conv_ple_a16(c,t); return; }  // PORTE-395 DEVICE-SERVE A4.3
        if(conv_ple_a16_m_forma(c,t)) { executar_conv_ple_a16_m(c,t); return; }  // PORTE-395 DRAFT-M4
        uint32_t kernel=parametro(c,t,Parametro::KERNEL), dilatacao=parametro(c,t,Parametro::DILATACAO);
        uint32_t janela=(kernel-1)*dilatacao;
        float* hist=saida_float(c,a[2]);
        for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            const uint64_t base_hist=uint64_t(i)*janela;
            float soma=0;
            for (uint32_t j=0;j<kernel;++j) {
                float valor=j==kernel-1 ? ler_float(c,a[0],i) : hist[base_hist+j*dilatacao];
                // Opt-in conv real: produto BF16 literal do donor 5bf0d.
                if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) {
                    soma+=arredondar_bf16(valor*ler_float(c,a[1],uint64_t(i)*kernel+j));
                } else {
                if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==2)
                    soma=__fadd_rn(soma,__fmul_rn(valor,ler_float(c,a[1],uint64_t(i)*kernel+j)));
                else
                soma+=valor*ler_float(c,a[1],uint64_t(i)*kernel+j);
                }
            }
            if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) {
                // SiLU literal upstream: llvm.exp2.f32((-acc)*log2(e)), depois divisao.
                float expoente=(0.0f-soma)*0x1.715476p+0f;
                saida_float(c,a[3])[i]=soma/(1.0f+exp2f(expoente));
            } else {
                if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==2)soma=arredondar_bf16(soma);
                // Original: causal_conv1d.py:1172 acc/(1+tl.exp(-acc)) e
                // ple.py:418-431 value*tl.sigmoid(value); ambos via exp2.
                saida_float(c,a[3])[i]=soma*sigmoid_triton(soma);
            }
            for (uint32_t j=0;j+1<janela;++j) hist[base_hist+j]=hist[base_hist+j+1];
            hist[base_hist+janela-1]=ler_float(c,a[0],i);
        }
    } else if (op == Opcode::GDN_PREPARAR) {
        uint32_t hk=parametro(c,t,Parametro::HEADS_K),hv=parametro(c,t,Parametro::HEADS_V),
            dk=parametro(c,t,Parametro::DIM_K),dv=parametro(c,t,Parametro::DIM_V);
        // U3b: forma T1 lida uma vez por tarefa (fora dos lacos por elemento).
        const bool l2norm_t1=parametro(c,t,Parametro::TAMANHO)==1;
        float* qkv=saida_float(c,a[5]);
        if (dk==128 && c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16)) {
            // ReplaySSM ATOM922 T4/BK128/BV64: dois elementos contíguos
            // por lane, DPP row_shr8/4/2/1 e broadcasts15/31 até lane63.
            // Candidato distinto do primitivo l2norm rsq; paridade pendente.
            uint32_t lane=threadIdx.x%64,grupo=threadIdx.x/64;
            for (uint32_t h=grupo;h<2*hk;h+=blockDim.x/64) {
                uint32_t j0=h*128+lane*2;
                float x0=ler_float(c,a[0],j0),x1=ler_float(c,a[0],j0+1);
                volatile float p0=x0*x0,p1=x1*x1;
                float soma=p0+p1;
                soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),280,15,15,true));
                soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),276,15,15,true));
                soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),274,15,15,true));
                soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),273,15,15,true));
                // Somente lanes31/63 do passo322 chegam ao readlane63 final;
                // mov_dpp nas demais linhas não participa do resultado.
                soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),322,10,15,true));
                soma+=__builtin_bit_cast(float,__hip_move_dpp(__builtin_bit_cast(int,soma),323,15,15,true));
                float divisor=__builtin_amdgcn_sqrtf(__shfl(soma,63,64)+1e-6f);
                for (uint32_t i=0;i<2;++i) {
                    uint32_t j=j0+i;
                    // SDK __fdiv_rn: divisão F32 round-to-nearest; não rsq*x.
                    // U3b: no composto o l2norm T1 tiled (1/sqrt arredondado e MUL) e
                    // escolhido pela forma (CORPO 7 com TAMANHO=1); T4 mantem a divisao.
                    volatile float normalizado;
                    if(l2norm_t1) {
                        volatile float reciproco=__fdiv_rn(1.0f,divisor);
                        normalizado=(i?x1:x0)*reciproco;
                    } else normalizado=__fdiv_rn(i?x1:x0,divisor);
                    qkv[j]=h<hk ? normalizado*0x1.6a09e6p-4f : normalizado;
                }
            }
        } else {
            uint32_t lane=threadIdx.x%32,wave=threadIdx.x/32;
            for (uint32_t h=wave;h<2*hk;h+=4) {
                float soma=0;
                for (uint32_t j=lane;j<dk;j+=32) { float v=ler_float(c,a[0],h*dk+j); soma+=v*v; }
                for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
                float divisor=sqrtf(__shfl(soma,0,32)+1e-6f);
                for (uint32_t j=lane;j<dk;j+=32) {
                    float v=ler_float(c,a[0],h*dk+j)/divisor;
                    qkv[h*dk+j]=h<hk ? v/sqrtf(float(dk)) : v;
                }
            }
        }
        for (uint32_t j=threadIdx.x;j<hv*dv;j+=blockDim.x) qkv[2*hk*dk+j]=ler_float(c,a[0],2*hk*dk+j);
        float* gb=saida_float(c,a[6]);
        for (uint32_t h=threadIdx.x;h<hv;h+=blockDim.x) {
            float v=ler_float(c,a[1],h)+ler_float(c,a[4],h);
            // GGUF F32 readonly conserva ssm_a=-exp(A_log) publicado pelo conversor.
            // O caminho canônico F32/BF16 continua recebendo A_log sem alteração.
            const auto& coeficiente=c.vinculos[a[3].buffer];
            float alog=ler_float(c,a[3],h);
            if (coeficiente.dtype==uint32_t(TipoDado::BF16)) {
                // ATOM922/Triton: exp2 com log2(e) F32, soma F32 antes de log.
                // log1p preservaria termos que a soma original arredonda.
                float sp;
                if (v>20.0f) sp=v;
                else {
                    // Original922: log2 ISA e recomposição ln2 com FMA final.
                    // O argumento 1+exp2 é >=1 para entradas finitas: não há
                    // normalização subnormal no log deste domínio softplus.
                    float base2=__builtin_amdgcn_logf(1.0f+exp2f(v*0x1.715476p+0f));
                    const float hi=__builtin_bit_cast(float,0x3f317217u);
                    const float lo=__builtin_bit_cast(float,0x3377d1cfu);
                    volatile float produto=base2*hi;
                    float resto=fmaf(base2,hi,-produto);
                    resto=fmaf(base2,lo,resto);
                    sp=fmaf(base2,hi,resto);
                }
                gb[h]=(0.0f-exp2f(alog*0x1.715476p+0f))*sp;
            } else {
                float sp=v>20.0f ? v : log1pf(expf(v));
                gb[h]=(coeficiente.dtype==gguf_vinculos::PREFIXO ? alog : -expf(alog))*sp;
            }
            // attention_gdn.py:59: beta_output=tl.sigmoid(b.to(f32)), forma exp2.
            float beta=sigmoid_triton(ler_float(c,a[2],h));
            // ATOM grava beta_output no dtype fisico de b, BF16 no Qwen real.
            gb[hv+h]=c.vinculos[a[2].buffer].dtype==uint32_t(TipoDado::BF16) ? arredondar_bf16(beta) : beta;
        }
    } else if (op == Opcode::GDN_ATUALIZAR) {
        uint32_t dk=parametro(c,t,Parametro::DIM_K),dv=parametro(c,t,Parametro::DIM_V);
        // Intervenção isolada: tl.exp Original baixa para exp2(g*log2(e)).
        float decay=exp2f(ler_float(c,a[3],0)*0x1.715476p+0f),beta=ler_float(c,a[4],0);
        float* estado=saida_float(c,a[5]);
        for (uint32_t j=threadIdx.x;j<dv;j+=blockDim.x) {
            // R38 (scratch): as tres arvores (predicao 32, produtos 128 e MAC
            // 32) somam em fluxo (ArvoreFluxo): cada folha chega na ordem
            // bitreversa e as somas pendentes ficam em registradores. Os
            // valores das folhas e cada soma da arvore sao os mesmos da area
            // volatile anterior (512 B/lane de scratch eliminados).
            // Com MAC a saida le o estado atualizado; os produtos da arvore
            // ficam mortos e nao sao calculados (y do MAC inalterado).
            const bool saida_mac=dk==128 && dv==128;
            float pred=0;
            if(dk==128 && dv==128) {
                // ReplaySSM T4/BV64 ISA B4SR: colunas locais0..23 usam
                // MUL r/FMA r+32;24..63 usam MUL r+32/FMA r.
                // Depois r+64/r+96 e XOR16..1; UPDATE permanece literal.
                const uint32_t primeiro_k=(j%64)<24 ? 0u : 32u;
                const uint32_t segundo_k=32u-primeiro_k;
                ArvoreFluxo<5> arvore_pred;
                for(uint32_t k=0;k<32;++k) {
                    const uint32_t r=indice_bitreverso<5>(k);
                    volatile float decaido=estado[uint64_t(r+primeiro_k)*dv+j]*decay;
                    volatile float primeiro=decaido*ler_float(c,a[1],r+primeiro_k);
                    decaido=estado[uint64_t(r+segundo_k)*dv+j]*decay;
                    float parcial=fmaf(decaido,ler_float(c,a[1],r+segundo_k),primeiro);
                    for(uint32_t i=r+64;i<128;i+=32) {
                        decaido=estado[uint64_t(i)*dv+j]*decay;
                        parcial=fmaf(decaido,ler_float(c,a[1],i),parcial);
                    }
                    arvore_pred.empurrar(k,parcial);
                }
                pred=arvore_pred.total;
            } else
            for (uint32_t i=0;i<dk;++i) pred+=estado[uint64_t(i)*dv+j]*decay*ler_float(c,a[1],i);
            float erro=(ler_float(c,a[2],j)-pred)*beta, y=0;
            // Candidato causal privado DK128: só a contração final muda.
            // Produtos F32 materializados sem FMA (mul_f32_isolado) e somados
            // na arvore estridada 64..1 em fluxo; linhas do UPDATE na ordem
            // bitreversa (cada linha i e independente das demais).
            // A árvore é uma hipótese testável, não o layout Triton comprovado.
            const bool arvore_saida=dk==128 && !saida_mac;
            ArvoreFluxo<7> arvore_produtos;
            for (uint32_t k=0;k<dk;++k) {
                const uint32_t i=arvore_saida ? indice_bitreverso<7>(k) : k;
                float novo;
                if(dk==128 && dv==128) {
                    // ReplaySSM: estado decaído F32 materializado antes da
                    // predição; UPDATE funde k*erro ao estado já arredondado.
                    volatile float decaido=estado[uint64_t(i)*dv+j]*decay;
                    novo=fmaf(ler_float(c,a[1],i),erro,decaido);
                } else
                novo=estado[uint64_t(i)*dv+j]*decay+ler_float(c,a[1],i)*erro;
                estado[uint64_t(i)*dv+j]=novo;
                if (dk==128) { if(arvore_saida) arvore_produtos.empurrar(k,mul_f32_isolado(novo,ler_float(c,a[0],i))); }
                else
                y+=novo*ler_float(c,a[0],i);
            }
            if(dk==128 && dv==128) {
                // ReplaySSM: MUL inicial + tres FMA por lane logica;
                // somente OUTPUT le o estado ja atualizado desta coluna.
                ArvoreFluxo<5> arvore_saida_mac;
                for(uint32_t k=0;k<32;++k) {
                    const uint32_t r=indice_bitreverso<5>(k);
                    float parcial=mul_f32_isolado(estado[uint64_t(r)*dv+j],ler_float(c,a[0],r));
                    for(uint32_t i=r+32;i<128;i+=32)
                        parcial=fmaf(estado[uint64_t(i)*dv+j],ler_float(c,a[0],i),parcial);
                    arvore_saida_mac.empurrar(k,parcial);
                }
                y=arvore_saida_mac.total;
            } else
            if (dk==128) y=arvore_produtos.total;
            saida_float(c,a[6])[j]=y;
            if (t.acessos_quantidade==8) saida_float(c,a[7])[j]=erro;
        }
    } else if (op == Opcode::GEMM_PARCIAL) {
        uint32_t m=parametro(c,t,Parametro::M), k=parametro(c,t,Parametro::K),
            k0=parametro(c,t,Parametro::K_INICIO), nk=parametro(c,t,Parametro::K_QUANTIDADE);
        uint32_t lane=threadIdx.x%16,grupo=threadIdx.x/16;
        const auto w=c.vinculos[a[0].buffer];
        for (uint32_t i=grupo;i<m*t.quantidade;i+=blockDim.x/16) {
            uint32_t r=i/t.quantidade,coluna=t.inicio+i%t.quantidade;
            float soma=0;
            for (uint32_t j=lane;j<nk;j+=16) soma=fmaf(ler_float(c,a[1+2*r],j),carregar(w,uint64_t(coluna)*k+k0+j),soma);
            for (uint32_t d=8;d;d/=2) soma+=__shfl_down(soma,d,16);
            if (!lane) saida_float(c,a[2+2*r])[i%t.quantidade]=soma;
        }
    } else if (op == Opcode::SOMAR_PARCIAIS) {
        uint32_t m=parametro(c,t,Parametro::M),p=parametro(c,t,Parametro::PARTES);
        for (uint32_t i=threadIdx.x;i<m*t.quantidade;i+=blockDim.x) {
            uint32_t r=i/t.quantidade,j=i%t.quantidade;
            float soma=0;
            for (uint32_t k=0;k<p;++k) soma+=ler_float(c,a[r*(p+1)+k],j);
            saida_float(c,a[r*(p+1)+p])[j]=soma;
        }
    } else if (op == Opcode::HC_ATIVAR || op == Opcode::MLP_ATIVAR) {
        bool hc=op == Opcode::HC_ATIVAR;
        uint32_t out=hc ? 1 : 2;
        float divisor=hc ? float(parametro(c,t,Parametro::HC)) : 1.0f;
        for (uint64_t i=threadIdx.x;i<tamanho(a[0]);i+=blockDim.x) {
            float x=ler_float(c,a[0],i)/divisor;
            if (hc && c.vinculos[a[0].buffer].dtype==uint32_t(TipoDado::BF16) &&
                c.vinculos[a[out].buffer].dtype==uint32_t(TipoDado::BF16)) {
                // Original scaled_silu: divisão -> BF16 -> F32, SiLU -> BF16.
                // tl.exp: exp2((0-x)*log2(e)); soma/divisão/produto separados.
                x=arredondar_bf16(x);
                const float expoente=(0.0f-x)*0x1.715476p+0f;
                const float gate=1.0f/(1.0f+exp2f(expoente));
                gravar_hc(c,a[out],i,x*gate);
                continue;
            }
            saida_float(c,a[out])[i]=(x*sigmoid(x))*(hc ? 1.0f : ler_float(c,a[1],i));
        }
    } else if (op == Opcode::HC_MISTURAR) {
        uint32_t hc=parametro(c,t,Parametro::HC);
        for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            float soma=0;
            // gated.py:43 _mix_gated_mean_kernel: total+=tl.sigmoid(gate)*normed.
            for (uint32_t h=0;h<hc;++h) soma+=ler_float(c,a[1+2*h],i)*sigmoid_triton(ler_float(c,a[2+2*h],i));
            gravar_hc(c,a[0],i,soma/hc);
        }
    } else if (op == Opcode::HC_INJETAR) {
        uint32_t hc=parametro(c,t,Parametro::HC);
        for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            float y=ler_float(c,a[0],i);
            for (uint32_t h=0;h<hc;++h) {
                float raw=ler_float(c,a[1],h)/hc;
                // ATOM922 faz raw/HC -> BF16 -> F32 antes do sigmoid.
                if(c.vinculos[a[1].buffer].dtype==uint32_t(TipoDado::BF16) &&
                   c.vinculos[a[3+2*h].buffer].dtype==uint32_t(TipoDado::BF16))
                    raw=arredondar_bf16(raw);
                // gated.py:78 _combine_inject_kernel: 2.0*tl.sigmoid(raw).
                float gate=2.0f*sigmoid_triton(raw);
                gravar_hc(c,a[3+2*h],i,ler_float(c,a[2+2*h],i)+y*gate);
            }
        }
    } else if (op == Opcode::COPIAR || op == Opcode::SOMAR) {
        uint32_t ultimo = op == Opcode::COPIAR ? 1 : 2;
        const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
        float* y=reinterpret_cast<float*>(c.vinculos[a[ultimo].buffer].endereco)+inicio(a[ultimo]);
        const float* z=ultimo == 2 ? reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]) : nullptr;
        for (uint32_t i=threadIdx.x; i<t.quantidade; i+=blockDim.x) y[i]=ultimo == 1 ? x[i] : x[i]+z[i];
    } else if (op == Opcode::GEMM) {
        uint32_t m=parametro(c,t,Parametro::M), k=parametro(c,t,Parametro::K);
        if(parametro(c,t,Parametro::FP8)==2) {
            __builtin_trap();
        }
        bool quant=parametro(c,t,Parametro::FP8) != 0, expert=gemm_expert(c,t);
        uint32_t escala_idx=expert ? 3 : 2, out=2+uint32_t(quant)+uint32_t(expert),
            lane=threadIdx.x%16, grupo=threadIdx.x/16;
        const auto x=c.vinculos[a[0].buffer];
        auto w=c.vinculos[a[1].buffer];
        VinculoGPU escala{};
        if (quant) escala=c.vinculos[a[escala_idx].buffer];
        if (expert) {
            int64_t id=reinterpret_cast<const int64_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])];
            w=resolver_expert(c,a[1],id);
            escala=resolver_expert(c,a[escala_idx],id);
        }
        for (uint32_t i=grupo; i<m*t.quantidade; i+=blockDim.x/16) {
            uint32_t r=i/t.quantidade, coluna=t.inicio+i%t.quantidade;
            float acum=0;
            for (uint32_t j=lane; j<k; j+=16) {
                float peso;
                if (gguf_vinculos::tipo(w.dtype)) peso=gguf_vinculos::carregar(w,uint64_t(coluna)*k+j);
                else if (quant) {
                    uint64_t idx=uint64_t(coluna)*k+j;
                    float valor=fp8(reinterpret_cast<const uint8_t*>(w.endereco)[idx]);
                    float s=reinterpret_cast<const float*>(escala.endereco)[(coluna/128)*((k+127)/128)+j/128];
                    peso=arredondar_bf16(valor*s);
                } else peso=carregar(w,uint64_t(coluna)*k+j);
                acum=fmaf(carregar(x,inicio(a[0])+uint64_t(r)*k+j),peso,acum);
            }
            for (uint32_t passo=8; passo; passo/=2) acum+=__shfl_down(acum,passo,16);
            if (!lane) reinterpret_cast<float*>(c.vinculos[a[out+r].buffer].endereco)[inicio(a[out+r])+i%t.quantidade]=acum;
        }
    }
}
/**
 * Despacho curto do decode M1 (PORTE-395 ICACHE): só as classes do decode, por chave exata, fora de linha e sem os
 * testes de forma das outras classes (HC/QSAHC, PLE a16, Engram, saída) no caminho.
 *
 * @param c configuração do runtime
 * @param t tarefa admitida por validar_tarefa
 * @return bool true = executada aqui; false = não é classe do decode M1 (o chamador segue para executar)
 * @llmdoc Classes: FIM (sentinela sem corpo); densa W8A16 da GDN (CORPO 4, gdn_densa_w8a16_forma); recorrência W8A16
 *   da GDN (CORPOS 6/9/11, gdn_rec_forma); MoE W8A16/W4A16 (CORPOS 40/43/45/46, moe_w8a16_forma antes de
 *   moe_w4a16_forma, como em moe_despacho_corpos.inc). Mesmos corpos e mesma ordem de testes que a cabeça de executar
 *   para essas chaves (PROF-TAREFA bit 32 e PORTE-395 INTEG): nenhum teste anterior de executar aceita essas chaves,
 *   e os corpos W8A16/W4A16 do MoE não tocam o latch EstadoU5 do despachante (a varredura de erro dele é vazia para
 *   eles; fica só a barreira final, que libera a LDS para a tarefa seguinte). Fora de linha para o código do decode
 *   ficar compacto, separado do executar de 133 KB, e contíguo aos corpos pela ordem dos símbolos da receita.
 */
__device__ __noinline__ bool executar_decode(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode==uint32_t(Opcode::FIM)) return true;
    const uint64_t corpo=MK_PT_CORPO(c,t);
    if(corpo==4) {
        if(gdn_densa_w8a16_forma(c,t)) { executar_gdn_densa_w8a16(c,t); return true; }
        return false;
    }
    if(corpo==6 || corpo==9 || corpo==11)
        if(const uint32_t rec=gdn_rec_forma(c,t)) { executar_gdn_rec(c,t,rec); return true; }
    if(corpo==40 || corpo==43 || corpo==45 || corpo==46) {
        if(moe_w8a16_forma(c,t)) { executar_moe_w8a16(c,t); __syncthreads(); return true; }
        if(moe_w4a16_forma(c,t)) { executar_moe_w4a16(c,t); __syncthreads(); return true; }
    }
    return false;
}
} // namespace megakernel::operadores
