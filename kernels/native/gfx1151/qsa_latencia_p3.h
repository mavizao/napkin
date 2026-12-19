// P3-QSA: latência dos corpos QSA no caminho crítico (mesmos bits).
// Perfil por tarefa no t1 com contexto de 16k: os corpos curtos da cadeia QSA (score, seletor, pooling) são
// dominados por cargas globais dependentes em série (~2,5 us cada sob carga), não por cálculo:
//  - varredura de páginas da linha (erro 3 do caller): cada lane fazia `for(page=lane;...;page+=128)` com a
//    carga, o teste e um atomicOr de LDS por volta; o laço não sobrepõe as cargas (~8 latências em 16k);
//  - score da faixa: por volta de 32 grupos, a página física (tabela) e depois a chave (2 latências em série).
// Aqui: as cargas da varredura saem juntas (P3_VARREDURA_LOTE por lane) antes de qualquer teste; o predicado é
// o mesmo (alguma página usada < 0 ou >= páginas do pool), reduzido por __syncthreads_or.
// Incluído por operacoes_qsa.h dentro de megakernel::operadores.
#pragma once
constexpr uint32_t P3_VARREDURA_LOTE=8;
// true nesta lane se alguma das páginas [0,n) que ela cobre (page = lane + blockDim.x*k) está fora do pool.
// Mesmo conjunto de páginas e mesmo teste do laço serial por lane; só a ordem das cargas muda.
__device__ __forceinline__ bool p3_paginas_ruins(const int32_t* tabela,uint32_t n,uint64_t paginas) {
    bool ruim=false;
    for (uint32_t b=threadIdx.x;b<n;b+=P3_VARREDURA_LOTE*blockDim.x) {
        int32_t v[P3_VARREDURA_LOTE];
        // E-CORPOS (cond): lote cheio sai sem condição por carga (mesmas páginas, mesmo teste abaixo).
        if (b+(P3_VARREDURA_LOTE-1)*blockDim.x<n) {
#pragma unroll
            for (uint32_t k=0;k<P3_VARREDURA_LOTE;++k)v[k]=tabela[b+k*blockDim.x];
        } else
#pragma unroll
        for (uint32_t k=0;k<P3_VARREDURA_LOTE;++k) {
            const uint32_t pg=b+k*blockDim.x;
            v[k]=pg<n ? tabela[pg] : 0;
        }
#pragma unroll
        for (uint32_t k=0;k<P3_VARREDURA_LOTE;++k)
            ruim|=b+k*blockDim.x<n && (v[k]<0 || uint64_t(v[k])>=paginas);
    }
    return ruim;
}
