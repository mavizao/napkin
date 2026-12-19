// F2: tabela direta dos parâmetros da tarefa corrente na LDS.
//
// parametro() de operacoes.h faz busca linear em c.parametros, cada iteração uma carga global + vmcnt(0), e é
// chamado dezenas de vezes por tarefa (despacho de executar(), validadores, corpos). Aqui a thread 0 do CTA
// preenche, ao obter a tarefa, valor[id] e o bit id de `presente` com as cargas em lotes (até LOTE em voo) e
// parametro(c,t,...) da tarefa corrente (mesmo endereço &c.tarefas[tarefa]) vira uma leitura de LDS. Mesmos valores
// por construção: a tabela segue a ordem da lista e o PRIMEIRO id repetido vence, como a busca linear; id ausente
// devolve o padrão; id >= IDS (fora do enum) desliga a tabela para a tarefa (busca linear de antes). Qualquer outra
// tarefa (validação em lote) continua na busca linear. Funções puras host/device: tests/test_parametros_lds.py
// compara com a busca linear em listas aleatórias e nas listas reais.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include <cstdint>
#if defined(__HIPCC__) || defined(__HIP__)
#define MK_PAR_HD __host__ __device__
#else
#define MK_PAR_HD
#endif

namespace megakernel::parametros_lds {
constexpr uint32_t IDS=64;   // Parametro::CORPO = 51 é o maior id do enum (grafo_abi.h)
constexpr uint32_t LOTE=8;   // cargas de parâmetros em voo por vez

// lista[0..n) com campos id/valor_lo/valor_hi (ParametroGPU). Devolve false se algum id >= IDS.
template<class P>
MK_PAR_HD inline bool preencher(const P* lista,uint32_t n,uint64_t* valor,uint64_t& presente) {
    presente=0;
    for(uint32_t b=0;b<n;b+=LOTE) {
        P lote[LOTE];
        #pragma unroll
        for(uint32_t k=0;k<LOTE;++k)
            if(b+k<n)lote[k]=lista[b+k];
        #pragma unroll
        for(uint32_t k=0;k<LOTE;++k) {
            if(b+k>=n)break;
            const uint32_t id=lote[k].id;
            if(id>=IDS)return false;
            if(!((presente>>id)&1u)) {
                valor[id]=uint64_t(lote[k].valor_lo)|(uint64_t(lote[k].valor_hi)<<32);
                presente|=uint64_t(1)<<id;
            }
        }
    }
    return true;
}
MK_PAR_HD inline uint64_t consultar(const uint64_t* valor,uint64_t presente,uint32_t id,uint64_t padrao) {
    return id<IDS && ((presente>>id)&1u) ? valor[id] : padrao;
}
}  // namespace megakernel::parametros_lds
