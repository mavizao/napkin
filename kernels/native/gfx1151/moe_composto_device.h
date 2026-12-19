// U5-MoE do gfx1151: validação e despacho dos corpos da faixa CORPO 40..59 (grafo/abi.py CORPO_MOE_*) na lista
// composta do persistente. Incluído por operacoes.h fora de namespace; os contratos ficam entre os marcadores
// contratos-u5 (abaixo).
//
// Responsabilidades:
// - o span relocável u5_span, usado pelos contratos das formas W4A16 (moe_w4a16.h) e W8A16 (moe_w8a16.h);
// - validar_moe_composto: só as formas W8A16 (experts do MTP) e W4A16 (F3-MoE) têm contrato; qualquer outra forma
//   da faixa vira DESCRITOR_INVALIDO, porque o despachante do gfx1151 só tem corpo para essas duas (achado A8);
// - despachante executar_moe_composto(_direto) (texto em moe_despacho_corpos.inc) com o latch local EstadoU5 da
//   tarefa (zerado no prólogo e conferido no epílogo; qualquer latch vira ControleGPU.erro=DESCRITOR_INVALIDO);
// - o latch p3r_e que o laço do programa estático (mk_ld_moe e os resolvedores de despacho_r57.h) usa no MoE.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "constantes_producao.h"  // valores de produção do alvo (D-MI300-29)
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
#include "sc1_pesos.h"  // SC1-PESOS (OBVIOS3): W e escalas dos experts marcadas
#include "faixas_corpo.h"  // faixa de CORPO da lista composta
#include "dimensoes_modelo.h"  // dimensões do modelo servido (TOPK do EstadoU5)

// P3-ESCRITA2: o despachante executar_moe_composto é inlinado em executar() (que o laço R57 já inlina), sem o
// prólogo callee-saved de uma chamada por tarefa.
#define P3_MOE_DESPACHANTE __attribute__((always_inline))
namespace megakernel::operadores {
// <contratos-u5>
// Span relocável: buffer/modo/dtype/início/quantidade exatos; leitura de peso
// exige readonly; escrita exige mutável; elementos do binding exatos (0 = livre).
__device__ bool u5_span(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,TipoDado dt,
                        uint64_t ini,uint64_t n,uint64_t elementos,int32_t ro) {
    if(a.buffer>=c.nbuffers || a.modo!=modo)return false;
    const auto b=c.vinculos[a.buffer];
    if(!b.endereco || b.dtype!=uint32_t(dt) || inicio(a)!=ini || tamanho(a)!=n || !n ||
       ini>b.elementos || n>b.elementos-ini || b.imutavel>1)return false;
    if(elementos && b.elementos!=elementos)return false;
    if(ro==1 && b.imutavel!=1)return false;
    if((modo&2) && b.imutavel)return false;
    return true;
}
#if !defined(MK_MOE_COMPOSTO_CPU_TESTE)
#include "moe_w4a16.h"  // PORTE-395 INTEG: MoE W4A16 da F3-MoE (formas, contratos e corpos de 40/43/45/46)
#include "moe_w8a16.h"  // PORTE-395 MOE-W8: forma W8A16 INT8 por canal de 43/45 (experts do MTP)
#endif
// Corpo pedido sem contrato: false = DESCRITOR_INVALIDO (nunca o genérico).
// @param c configuração de runtime com acessos e vínculos
// @param t tarefa da faixa MOE
// @return true se a forma e o contrato do CORPO valem
// @llmdoc W8A16 e W4A16 primeiro; no gfx1151 (achado A8) qualquer outra forma é recusada, porque o despachante do
//   gfx1151 só tem corpo para essas duas.
__device__ bool validar_moe_composto(const ConfigRuntime& c,const TarefaGPU& t) {
#if !defined(MK_MOE_COMPOSTO_CPU_TESTE)
    if(moe_w8a16_forma(c,t))return contrato_moe_w8a16(c,t);  // PORTE-395 MOE-W8: antes da W4A16
    if(moe_w4a16_forma(c,t))return contrato_moe_w4a16(c,t);  // PORTE-395 INTEG
#endif
    // A8: no gfx1151 o despachante só tem corpo para as formas W8A16 e W4A16; as demais viram
    // DESCRITOR_INVALIDO aqui em vez de cair no ramo vazio de moe_despacho_corpos.inc.
    return false;
}
// </contratos-u5>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(MK_MOE_COMPOSTO_CPU_TESTE)
// LDS da tarefa (108 B): latch por linha do bloco bm (16) ou erro[0] nas tarefas
// de uma linha. Mantém o LDS estático do persistente <= 65536/7 (7 CTAs/CU, como U3).
struct EstadoU5 { uint32_t erro[16],status,ordem[dimensoes_modelo::TOPK]; };

// Latch do MoE no laço do programa estático (uma tarefa por vez na CTA).
__shared__ EstadoU5 p3r_e;
// Prólogo/epílogo uniformes da CTA128: latch local zerado; qualquer latch vira
// erro do child (o scheduler para todas as CTAs; dependentes não executam).
// PROF-TAREFA bit 32: o CORPO já lido na cabeça de executar() entra por argumento (sem reler a tabela da LDS).
__device__ P3_MOE_DESPACHANTE void executar_moe_composto_direto(const ConfigRuntime& c,const TarefaGPU& t,
                                                                uint64_t corpo_dado) {
#define MK_MOE_CORPO_DADO corpo_dado
    __shared__ EstadoU5 e;
    for(uint32_t i=threadIdx.x;i<16;i+=blockDim.x)e.erro[i]=0;
    if(!threadIdx.x)e.status=0;
    __syncthreads();
#include "moe_despacho_corpos.inc"
    __syncthreads();
    if(!threadIdx.x) {
        uint32_t falha=0;
        for(uint32_t i=0;i<16;++i)falha|=__atomic_load_n(e.erro+i,__ATOMIC_RELAXED);
        if(falha)atomicCAS(&c.controle->erro,0u,uint32_t(ErroRuntime::DESCRITOR_INVALIDO));
    }
    __syncthreads();  // e pode ser reutilizado pela proxima tarefa da CTA.
}
#undef MK_MOE_CORPO_DADO
__device__ P3_MOE_DESPACHANTE void executar_moe_composto(const ConfigRuntime& c,const TarefaGPU& t) {
    executar_moe_composto_direto(c,t,parametro(c,t,Parametro::CORPO));
}
#elif !defined(MK_MOE_COMPOSTO_CPU_TESTE)
__device__ void executar_moe_composto(const ConfigRuntime& c,const TarefaGPU& t) { (void)c;(void)t; }
#endif
} // namespace megakernel::operadores
