// Roteamento e redução MoE; GEMM/MLP e resolução do catálogo pertencem ao runtime.
//
// Responsabilidades:
//   - validar_moe: contrato das tarefas MOE_ROTEAR e MOE_REDUZIR genéricas (top-k e experts por parâmetro);
//   - executar_moe: softmax + top-k numa lane e redução por slot em ordem crescente de id com o compartilhado.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por operacoes.h fora de namespace; o teto de experts e a faixa dos ids são os do modelo
//   (dimensoes_modelo::EXPERTS).
#pragma once
#include "dimensoes_modelo.h"

namespace megakernel::operadores {
__device__ bool implementado_moe(Opcode op) {
    return op == Opcode::MOE_ROTEAR || op == Opcode::MOE_REDUZIR;
}
__device__ const int64_t* ids_moe(const ConfigRuntime& c, const AcessoGPU& a) {
    return reinterpret_cast<const int64_t*>(c.vinculos[a.buffer].endereco)+inicio(a);
}
__device__ bool faixa_ids_moe(const ConfigRuntime& c, const AcessoGPU& a, uint32_t modo, uint64_t n) {
    return a.modo == modo && tamanho(a) == n && n &&
        c.vinculos[a.buffer].dtype == uint32_t(TipoDado::I64);
}
__device__ bool validar_moe(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    uint64_t topk=parametro(c,t,Parametro::TOPK);
    if (!topk || topk>64) return false;
    if (static_cast<Opcode>(t.opcode) == Opcode::MOE_ROTEAR) {
        uint64_t experts=parametro(c,t,Parametro::EXPERTS);
        if (t.acessos_quantidade!=3 || !experts || experts>dimensoes_modelo::EXPERTS || topk>experts ||
            !faixa_float(c,a[0],1,experts) || !faixa_ids_moe(c,a[1],2,topk) ||
            !faixa_float(c,a[2],2,topk)) return false;
        for (uint32_t i=0;i<experts;++i) if (!isfinite(ler_float(c,a[0],i))) return false;
        return true;
    }
    if (static_cast<Opcode>(t.opcode) != Opcode::MOE_REDUZIR ||
        t.acessos_quantidade!=5+topk || !t.quantidade ||
        parametro(c,t,Parametro::ORDEM_EXPERT_CRESCENTE)!=1 ||
        !faixa_ids_moe(c,a[0],1,topk) || !faixa_float(c,a[1],1,topk) ||
        !faixa_float(c,a[2],1,t.quantidade) || !faixa_float(c,a[3],1,1) ||
        !faixa_float(c,a[4],2,t.quantidade)) return false;
    const auto* ids=ids_moe(c,a[0]);
    for (uint32_t s=0;s<topk;++s) {
        if (ids[s]<0 || ids[s]>=dimensoes_modelo::EXPERTS || !isfinite(ler_float(c,a[1],s)) ||
            ler_float(c,a[1],s)<0 || !faixa_float(c,a[5+s],1,t.quantidade)) return false;
        for (uint32_t j=0;j<s;++j) if (ids[s]==ids[j]) return false;
    }
    return isfinite(ler_float(c,a[3],0));
}
__device__ void executar_moe(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    uint32_t topk=parametro(c,t,Parametro::TOPK);
    if (static_cast<Opcode>(t.opcode) == Opcode::MOE_ROTEAR) {
        // Algoritmo inicial de correção: uma lane; vetor compartilhado pela CTA.
        // Calcular softmax completo preserva empates por underflow como a referência.
        MK_LDS_CORPO_F32(prob,0,dimensoes_modelo::EXPERTS);  // U3b: area LDS compartilhada no composto
        if (threadIdx.x) return;
        uint32_t experts=parametro(c,t,Parametro::EXPERTS);
        float maximo=ler_float(c,a[0],0),soma=0;
        for (uint32_t i=1;i<experts;++i) maximo=fmaxf(maximo,ler_float(c,a[0],i));
        for (uint32_t i=0;i<experts;++i) { prob[i]=expf(ler_float(c,a[0],i)-maximo); soma+=prob[i]; }
        for (uint32_t i=0;i<experts;++i) prob[i]/=soma;
        auto* ids=reinterpret_cast<int64_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
        auto* pesos=saida_float(c,a[2]);
        float selecionados=0;
        for (uint32_t s=0;s<topk;++s) {
            uint32_t melhor=0; float valor=-1;
            // Percurso crescente e comparação estrita escolhem menor id no empate.
            for (uint32_t i=0;i<experts;++i) if (prob[i]>valor) { melhor=i; valor=prob[i]; }
            ids[s]=melhor; pesos[s]=valor; selecionados+=valor; prob[melhor]=-1;
        }
        for (uint32_t s=0;s<topk;++s) pesos[s]/=selecionados;
    } else {
        const auto* ids=ids_moe(c,a[0]);
        // Ordenação local dos slots: os ids de saída mantêm a ordem do top-k.
        __shared__ uint32_t ordem[64];
        if (!threadIdx.x) {
            for (uint32_t s=0;s<topk;++s) {
                uint32_t j=s;
                while (j && ids[ordem[j-1]]>ids[s]) { ordem[j]=ordem[j-1]; --j; }
                ordem[j]=s;
            }
        }
        __syncthreads();
        float gate=sigmoid(ler_float(c,a[3],0));
        for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            float soma=0;
            for (uint32_t j=0;j<topk;++j) {
                uint32_t s=ordem[j];
                // Separar multiplicação de soma segue index_add_ da referência.
                // MOE-VOL: o mesmo produto F32 sem contração (mul_f32_isolado, R38), sem ida à memória privada.
                const float parcela=mul_f32_isolado(ler_float(c,a[5+s],i),ler_float(c,a[1],s));
                soma+=parcela;
            }
            const float compartilhada=mul_f32_isolado(ler_float(c,a[2],i),gate);
            saida_float(c,a[4])[i]=soma+compartilhada;
        }
    }
}
} // namespace megakernel::operadores
