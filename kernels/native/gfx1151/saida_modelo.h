// Entrada e greedy: incluído depois dos helpers comuns de operacoes.h.
#pragma once
namespace megakernel::operadores {
__device__ bool implementado_saida(Opcode op) {
    return op==Opcode::EMBEDDING || op==Opcode::ARGMAX_PARCIAL || op==Opcode::ARGMAX || op==Opcode::PUBLICAR_COMPRIMENTO;
}
__device__ bool saida_inteiro(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,uint64_t n) {
    return a.modo==modo && tamanho(a)==n && n && c.vinculos[a.buffer].dtype==uint32_t(TipoDado::I64);
}
__device__ bool validar_saida(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    auto op=static_cast<Opcode>(t.opcode);
    uint64_t m=parametro(c,t,Parametro::M),n=parametro(c,t,Parametro::N);
    if (op==Opcode::PUBLICAR_COMPRIMENTO) {
        if (t.acessos_quantidade!=1 || !m || m>8 || !saida_inteiro(c,a[0],3,m) || inicio(a[0])) return false;
        const auto* valores=reinterpret_cast<const int64_t*>(c.vinculos[a[0].buffer].endereco);
        for (uint64_t i=0;i<m;++i) if (valores[i]<0 || valores[i]==INT64_MAX) return false;
        return true;
    }
    if (op==Opcode::EMBEDDING) {
        uint64_t h=parametro(c,t,Parametro::HIDDEN),hc=parametro(c,t,Parametro::HC),vocab=parametro(c,t,Parametro::VOCAB);
        if (t.acessos_quantidade!=3 || !m || m>32 || !h || h>65536 || !hc || hc>64 || !vocab || vocab>1048576 ||
            !saida_inteiro(c,a[0],1,m) || inicio(a[0]) || !faixa_float(c,a[1],1,m*h) || inicio(a[1]) ||
            !c.vinculos[a[1].buffer].imutavel || c.vinculos[a[1].buffer].elementos!=vocab*h ||
            !faixa_float(c,a[2],2,m*hc*h) || inicio(a[2])) return false;
        const auto* tokens=reinterpret_cast<const int64_t*>(c.vinculos[a[0].buffer].endereco);
        for (uint64_t i=0;i<m;++i) if (tokens[i]<0 || uint64_t(tokens[i])>=vocab) return false;
        return true;
    }
    if (op==Opcode::ARGMAX_PARCIAL) {
        if (!m || m>32 || !n || n>1048576 || !t.quantidade || t.inicio>=n || t.quantidade>n-t.inicio || t.acessos_quantidade!=3*m) return false;
        for (uint64_t r=0;r<m;++r) {
            if (!faixa_float(c,a[3*r],1,t.quantidade) || inicio(a[3*r])!=r*n+t.inicio ||
                !faixa_float(c,a[3*r+1],2,1) || !saida_inteiro(c,a[3*r+2],2,1)) return false;
            // lm_head_argmax.py:30-45 inicia best=-inf e aceita +-inf nos logits;
            // NaN nunca vence lá (tl.max sem PropagateNan) e segue recusado aqui.
            for (uint64_t j=0;j<t.quantidade;++j) if (isnan(ler_float(c,a[3*r],j))) return false;
        }
        return true;
    }
    if (op==Opcode::ARGMAX) {
        uint64_t partes=parametro(c,t,Parametro::PARTES);
        if (t.acessos_quantidade!=3 || !m || m>32 || !n || n>1048576 || !partes || partes>65536 ||
            !faixa_float(c,a[0],1,m*partes) || !saida_inteiro(c,a[1],1,m*partes) || !saida_inteiro(c,a[2],2,m)) return false;
        const auto* ids=reinterpret_cast<const int64_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
        for (uint64_t j=0;j<m*partes;++j)
            if (isnan(ler_float(c,a[0],j)) || ids[j]<0 || uint64_t(ids[j])>=n) return false;
        return true;
    }
    return false;
}
__device__ bool melhor_argmax(float x,uint32_t id,float melhor,uint32_t indice) {
    return x>melhor || (x==melhor && id<indice);
}
__device__ void executar_saida(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    auto op=static_cast<Opcode>(t.opcode);
    uint32_t m=parametro(c,t,Parametro::M);
    if (op==Opcode::PUBLICAR_COMPRIMENTO) {
        auto* valores=reinterpret_cast<int64_t*>(c.vinculos[a[0].buffer].endereco);
        for (uint32_t i=threadIdx.x;i<m;i+=blockDim.x) ++valores[i];
        return;
    }
    if (op==Opcode::EMBEDDING) {
        uint64_t h=parametro(c,t,Parametro::HIDDEN),hc=parametro(c,t,Parametro::HC);
        const auto* tokens=reinterpret_cast<const int64_t*>(c.vinculos[a[0].buffer].endereco);
        for (uint64_t i=threadIdx.x;i<uint64_t(m)*hc*h;i+=blockDim.x)
            saida_float(c,a[2])[i]=carregar(c.vinculos[a[1].buffer],uint64_t(tokens[i/(hc*h)])*h+i%h);
        return;
    }
    uint32_t lane=threadIdx.x%32,wave=threadIdx.x/32;
    uint32_t partes=parametro(c,t,Parametro::PARTES);
    for (uint32_t r=wave;r<m;r+=blockDim.x/32) {
        float maior=-INFINITY;
        uint32_t indice=UINT32_MAX;
        uint32_t tamanho_local=op==Opcode::ARGMAX_PARCIAL ? t.quantidade : partes;
        for (uint32_t j=lane;j<tamanho_local;j+=32) {
            float valor=ler_float(c,a[op==Opcode::ARGMAX_PARCIAL ? 3*r : 0],op==Opcode::ARGMAX_PARCIAL ? j : uint64_t(r)*partes+j);
            uint32_t id=op==Opcode::ARGMAX_PARCIAL ? t.inicio+j : uint32_t(
                reinterpret_cast<const int64_t*>(c.vinculos[a[1].buffer].endereco)[inicio(a[1])+uint64_t(r)*partes+j]);
            if (melhor_argmax(valor,id,maior,indice)) { maior=valor; indice=id; }
        }
        for (uint32_t d=16;d;d/=2) {
            float outro=__shfl_down(maior,d,32);
            uint32_t id=__shfl_down(indice,d,32);
            if (lane+d<32 && melhor_argmax(outro,id,maior,indice)) { maior=outro; indice=id; }
        }
        if (!lane) {
            if (op==Opcode::ARGMAX_PARCIAL) {
                saida_float(c,a[3*r+1])[0]=maior;
                reinterpret_cast<int64_t*>(c.vinculos[a[3*r+2].buffer].endereco)[inicio(a[3*r+2])]=indice;
            } else reinterpret_cast<int64_t*>(c.vinculos[a[2].buffer].endereco)[inicio(a[2])+r]=indice;
        }
    }
}
} // namespace megakernel::operadores
