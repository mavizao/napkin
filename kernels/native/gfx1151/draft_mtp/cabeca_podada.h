/**
 * Cabeça draft W8A16 restrita a uma lista explícita de 32768 IDs originais.
 *
 * Responsabilidades:
 * - conferir seleção ordenada, sem duplicatas e dentro do vocabulário;
 * - compactar uma vez pesos/escalas sem requantização (a cópia não é relida; a conferência por faixa só roda por
 *   requisição com draft_selecao_conferir=sim);
 * - reutilizar a cabeça INT8 existente e remapear o argmax ao ID original.
 *
 * @package megakernel.native.gfx1151.draft_mtp
 * @llmdoc A conta é f3s::cabeca_int8_topk<1,1>. O argmax é exato apenas dentro
 *   do subconjunto para essa conta, não necessariamente igual à cabeça completa
 *   ou a outra ordem W8A16. Full fica intocado. Exclusivo do draft, nunca target. Só a DLL inclui este arquivo
 *   (pelo mk395_host.cpp), e ela não compila corpo de device da cabeça podada em lote real (B7.4): a partição base
 *   comum + cauda e o banco compartilhado abaixo são descritores de host que ela monta para o programa de lote; o
 *   corpo que os consome fica no persistente, ligado pela propriedade do modelo (Qwen3.8-Flash-Next).
 */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <hip/hip_runtime.h>
#include "../f3_saida/cabeca_w8a16.h"
#include "../dimensoes_modelo.h"

namespace megakernel::draft_podado {
constexpr uint32_t VOCABULARIO_PODADO=32768;
constexpr uint32_t LARGURA_CABECA=dimensoes_modelo::OCULTO;
static_assert(LARGURA_CABECA % 16 == 0, "A1.4: OCULTO deve ser múltiplo de 16 bytes para cópia uint4");
constexpr uint32_t GRUPOS16_POR_LINHA = LARGURA_CABECA / 16;
constexpr uint32_t BASE_COMUM_ESTENDIDA = 2u * VOCABULARIO_PODADO;

/**
 * Descritor de partição da cabeça podada em lote real (B7.4): separa as linhas imutáveis compartilhadas entre todas
 * as V vagas (base comum, ex.: faixas 0..159 = 65.536 linhas) da cauda privada por prompt (ex.: faixas 160..170).
 *
 * @llmdoc B7.4: derivado sem literais de dimensão do modelo; apoia-se na separação física da A1.4
 *   (preparar_pesos_faixa) para eliminar cópias redundantes e compartilhar o ponteiro da base comum entre V vagas.
 */
struct ParticaoPodadaLote {
    uint32_t linhas_base_comum;
    uint32_t linhas_cauda;
    uint32_t faixas_base_comum;
    uint32_t faixas_cauda;
};

/**
 * Banco de ponteiros de device da cabeça podada particionada para uma vaga no lote real (B7.4).
 *
 * @llmdoc `pesos_base`, `escalas_base` e `mapa_base` apontam para o buffer único somente-leitura compartilhado entre
 *   todas as V vagas (M = V); `pesos_cauda`, `escalas_cauda` e `mapa_cauda` são privados da vaga (M = 1), atualizados
 *   por requisição via preparar_pesos_faixa (A1.4).
 */
struct BancoCabecaPodadaCompartilhada {
    const uint4* pesos_base;
    const float* escalas_base;
    const int32_t* mapa_base;
    uint32_t linhas_base;
    uint4* pesos_cauda;
    float* escalas_cauda;
    int32_t* mapa_cauda;
    uint32_t linhas_cauda;
};

/**
 * Calcula a partição base comum + cauda privada de uma cabeça podada de `n_total` linhas.
 *
 * @param n_total número total de linhas da cabeça podada (ex.: 32768, 36992, 49152, 65536, 69760)
 * @param partes_total número total de faixas da forma (80, 91, 120, 160 ou 171)
 * @param grid_base divisor de faixas da base comum (MK_ALVO_GRID_BASE = 40)
 * @param largura_estreita colunas por faixa estreita da cauda (U6_PODADA_ESTREITA = 384)
 * @return ParticaoPodadaLote partição validada em linhas e faixas
 * @throws std::runtime_error quando a geometria não fecha em fronteira inteira de faixa
 * @llmdoc B7.4: garante alinhamento em faixa inteira sem literais novos.
 */
inline ParticaoPodadaLote particionar_cabeca_podada(uint32_t n_total, uint32_t partes_total, uint32_t grid_base,
                                                    uint32_t largura_estreita) {
    if (!n_total || !partes_total || !grid_base || !largura_estreita)
        throw std::runtime_error("partição da cabeça podada: parâmetros nulos");
    const uint32_t faixas_base = (partes_total / grid_base) * grid_base;
    const uint32_t faixas_cauda = partes_total - faixas_base;
    const uint32_t linhas_cauda = faixas_cauda * largura_estreita;
    if (linhas_cauda > n_total)
        throw std::runtime_error("partição da cabeça podada: cauda excede total de linhas");
    const uint32_t linhas_base = n_total - linhas_cauda;
    if (linhas_base % 64u != 0u || linhas_cauda % 64u != 0u)
        throw std::runtime_error("partição da cabeça podada: fronteira desalinhada a 64 linhas");
    return ParticaoPodadaLote{linhas_base, linhas_cauda, faixas_base, faixas_cauda};
}

/**
 * Confere o mapa antes de copiar pesos ou lançar trabalho.
 * @param ids IDs originais ordenados, exatamente 32768 entradas
 * @param vocabulario tamanho do vocabulário completo
 * @return void
 * @throws std::runtime_error cardinalidade, ordem ou ID inválido
 * @llmdoc Ordem crescente preserva desempate pelo menor ID original. A política
 *   de seleção/inclusão dos especiais é externa e precisa acompanhar a lista.
 */
inline void validar_selecao(const std::vector<int32_t>& ids,uint32_t vocabulario) {
    if(ids.size()!=VOCABULARIO_PODADO || vocabulario<VOCABULARIO_PODADO || vocabulario>INT32_MAX)
        throw std::runtime_error("seleção draft fora de 32768 IDs/vocabulário");
    for(size_t i=0;i<ids.size();++i)
        if(ids[i]<0 || uint32_t(ids[i])>=vocabulario || (i && ids[i]<=ids[i-1]))
            throw std::runtime_error("seleção draft fora da ordem, repetida ou inválida");
}

/**
 * Compacta pesos INT8 e escalas da seleção validada no host.
 * @param pesos_completos INT8[V,2560] readonly
 * @param escalas_completas F32[V] readonly
 * @param ids mapa I32[32768] validado e imutável no device
 * @param pesos_podados destino INT8[32768,2560], sem alias com origem
 * @param escalas_podadas destino F32[32768], sem alias com origem
 * @return void
 * @llmdoc Preparação única fora do caminho quente. Copia bits sem requantizar;
 *   origem e mapa permanecem vivos até concluir o stream.
 */
__global__ void preparar_pesos(const uint8_t* __restrict__ pesos_completos,
                              const float* __restrict__ escalas_completas,
                              const int32_t* __restrict__ ids,
                              uint8_t* __restrict__ pesos_podados,
                              float* __restrict__ escalas_podadas) {
    const uint64_t passo=uint64_t(blockDim.x)*gridDim.x;
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
        i<uint64_t(VOCABULARIO_PODADO)*LARGURA_CABECA;i+=passo) {
        const uint32_t linha=uint32_t(i/LARGURA_CABECA);
        pesos_podados[i]=pesos_completos[uint64_t(uint32_t(ids[linha]))*LARGURA_CABECA+i%LARGURA_CABECA];
    }
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<VOCABULARIO_PODADO;i+=passo)
        escalas_podadas[i]=escalas_completas[uint32_t(ids[i])];
}

/**
 * Compacta uma faixa de `num_linhas` linhas de pesos INT8 (vetorizado em uint4 = 16 B) e escalas F32.
 *
 * @param pesos_completos INT8[V, OCULTO] readonly (alinhado a 16 B)
 * @param escalas_completas F32[V] readonly
 * @param ids_faixa mapa I32[num_linhas] com os IDs originais da faixa
 * @param num_linhas quantidade de linhas a copiar (ex.: CAUDA_TEXTO = 4224 por requisição, ou N na subida)
 * @param pesos_destino_faixa destino INT8[num_linhas, OCULTO] (alinhado a 16 B)
 * @param escalas_destino_faixa destino F32[num_linhas]
 * @return void
 * @llmdoc A1.4: reduz a cópia por requisição de 32.768 linhas escalares (83,88 MB) para apenas CAUDA_TEXTO linhas em
 *   transações uint4 de 16 B (10,81 MB, 7,76× menos bytes e 16× menos transações); bits idênticos (δ = 0).
 */
__global__ void preparar_pesos_faixa(const uint4* __restrict__ pesos_completos,
                                     const float* __restrict__ escalas_completas,
                                     const int32_t* __restrict__ ids_faixa,
                                     uint32_t num_linhas,
                                     uint4* __restrict__ pesos_destino_faixa,
                                     float* __restrict__ escalas_destino_faixa) {
    const uint64_t passo = uint64_t(blockDim.x) * gridDim.x;
    const uint64_t total_g = uint64_t(num_linhas) * GRUPOS16_POR_LINHA;
    for (uint64_t g = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < total_g; g += passo) {
        const uint32_t linha = uint32_t(g / GRUPOS16_POR_LINHA);
        const uint32_t col = uint32_t(g - uint64_t(linha) * GRUPOS16_POR_LINHA);
        const uint32_t id = uint32_t(ids_faixa[linha]);
        pesos_destino_faixa[g] = pesos_completos[uint64_t(id) * GRUPOS16_POR_LINHA + col];
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < num_linhas; i += passo) {
        escalas_destino_faixa[i] = escalas_completas[uint32_t(ids_faixa[i])];
    }
}

/**
 * Compacta uma única vez na subida a base comum compartilhada entre todas as V vagas usando preparar_pesos_faixa (A1.4).
 *
 * @param pesos_completos INT8[VOCABULARIO, OCULTO] readonly alinhado a 16 B
 * @param escalas_completas F32[VOCABULARIO] readonly
 * @param ids_base mapa I32[linhas_base] validado e imutável no device
 * @param linhas_base linhas da base comum (ex.: BASE_COMUM_ESTENDIDA = 65536)
 * @param pesos_base_dst destino compartilhado INT8[linhas_base, OCULTO] alinhado a 16 B
 * @param escalas_base_dst destino compartilhado F32[linhas_base]
 * @param blocos blocos HIP para a cópia
 * @param fluxo stream HIP
 * @return void
 * @throws std::runtime_error ponteiros/geometria inválidos ou erro HIP
 * @llmdoc B7.4: preserva integralmente preparar_pesos_faixa da A1.4 e elimina cópias redundantes entre vagas.
 */
inline void preparar_base_comum_compartilhada(const uint4* pesos_completos, const float* escalas_completas,
                                              const int32_t* ids_base, uint32_t linhas_base, uint4* pesos_base_dst,
                                              float* escalas_base_dst, uint32_t blocos, hipStream_t fluxo) {
    if (!pesos_completos || !escalas_completas || !ids_base || !pesos_base_dst || !escalas_base_dst || !linhas_base ||
        !blocos)
        throw std::runtime_error("base comum compartilhada da cabeça podada: argumentos inválidos");
    hipLaunchKernelGGL(preparar_pesos_faixa, dim3(blocos), dim3(256), 0, fluxo, pesos_completos, escalas_completas,
                       ids_base, linhas_base, pesos_base_dst, escalas_base_dst);
    if (hipGetLastError() != hipSuccess)
        throw std::runtime_error("HIP recusou preparar_base_comum_compartilhada");
}

/**
 * Confere uma faixa compactada de `num_linhas` linhas contra as linhas originais por igualdade de bits (uint4).
 *
 * @param pesos_completos INT8[V, OCULTO] original readonly (alinhado a 16 B)
 * @param bits_escalas_completas bits U32 das escalas F32[V]
 * @param ids_faixa mapa I32[num_linhas]
 * @param num_linhas quantidade de linhas a conferir
 * @param pesos_destino_faixa INT8[num_linhas, OCULTO] copiado (alinhado a 16 B)
 * @param bits_escalas_destino_faixa bits U32 das escalas F32[num_linhas]
 * @param divergencias U32[2] zerado pelo caller: grupos16 de peso e escalas divergentes
 * @return void
 * @llmdoc A1.4: executada só por requisição, sobre a cauda, quando draft_selecao_conferir=sim (diagnóstico opcional;
 *   a subida não confere a cópia).
 */
__global__ void conferir_compactacao_faixa(const uint4* __restrict__ pesos_completos,
                                           const uint32_t* __restrict__ bits_escalas_completas,
                                           const int32_t* __restrict__ ids_faixa,
                                           uint32_t num_linhas,
                                           const uint4* __restrict__ pesos_destino_faixa,
                                           const uint32_t* __restrict__ bits_escalas_destino_faixa,
                                           uint32_t* __restrict__ divergencias) {
    const uint64_t passo = uint64_t(blockDim.x) * gridDim.x;
    const uint64_t total_g = uint64_t(num_linhas) * GRUPOS16_POR_LINHA;
    uint32_t pesos_divergentes = 0, escalas_divergentes = 0;
    for (uint64_t g = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; g < total_g; g += passo) {
        const uint32_t linha = uint32_t(g / GRUPOS16_POR_LINHA);
        const uint32_t col = uint32_t(g - uint64_t(linha) * GRUPOS16_POR_LINHA);
        const uint4 a = pesos_completos[uint64_t(uint32_t(ids_faixa[linha])) * GRUPOS16_POR_LINHA + col];
        const uint4 b = pesos_destino_faixa[g];
        pesos_divergentes += uint32_t(a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w);
    }
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < num_linhas; i += passo) {
        escalas_divergentes += uint32_t(bits_escalas_completas[uint32_t(ids_faixa[i])] != bits_escalas_destino_faixa[i]);
    }
    if (pesos_divergentes) atomicAdd(&divergencias[0], pesos_divergentes);
    if (escalas_divergentes) atomicAdd(&divergencias[1], escalas_divergentes);
}

/**
 * Remapeia o resultado local ao vocabulário completo.
 * @param resultado argmax local [1] da cabeça existente
 * @param ids mapa I32[32768] imutável
 * @param saida ID original I32[1]
 * @param erro U32[1] zerado pelo caller
 * @return void
 * @llmdoc ID local inválido marca erro e -1; nunca escolhe outro token.
 */
__global__ void remapear_resultado(const f3s::ResultadoCabeca* resultado,const int32_t* ids,
                                  int32_t* saida,uint32_t* erro) {
    if(blockIdx.x || threadIdx.x) return;
    const uint32_t id=resultado[0].id;
    if(id>=VOCABULARIO_PODADO) { *erro=1;*saida=-1;return; }
    *saida=ids[id];
}

/**
 * Lança a conta M1 existente e o remapeamento, sem alocar memória.
 * @param pesos INT8[32768,2560] compactados
 * @param escalas F32[32768] compactadas
 * @param ativacao BF16[2560]
 * @param ids mapa I32[32768] validado
 * @param parciais trabalho ResultadoCabeca[blocos]
 * @param ticket contador U32[1] exclusivo
 * @param resultado resultado local [1] exclusivo
 * @param saida ID original I32[1]
 * @param erro U32[1] exclusivo
 * @param blocos 1..65535 blocos de 256 threads
 * @param fluxo stream HIP que ordena as operações
 * @return void
 * @throws std::runtime_error buffers/geometria inválidos ou HIP recusa enfileirar
 * @llmdoc Não sincroniza: caller espera o stream e confere erro antes de usar
 *   saida. Buffers/mapa permanecem imutáveis durante execução. Sem fallback.
 */
inline void lancar_cabeca(const uint8_t* pesos,const float* escalas,const uint16_t* ativacao,
                         const int32_t* ids,f3s::ResultadoCabeca* parciais,unsigned int* ticket,
                         f3s::ResultadoCabeca* resultado,int32_t* saida,uint32_t* erro,
                         uint32_t blocos,hipStream_t fluxo) {
    if(!pesos || !escalas || !ativacao || !ids || !parciais || !ticket || !resultado || !saida || !erro ||
       !blocos || blocos>65535) throw std::runtime_error("buffers/geometria da cabeça draft inválidos");
    if(hipMemsetAsync(ticket,0,sizeof(unsigned int),fluxo)!=hipSuccess ||
       hipMemsetAsync(erro,0,sizeof(uint32_t),fluxo)!=hipSuccess)
        throw std::runtime_error("HIP recusou zeragem da cabeça draft");
    hipLaunchKernelGGL((f3s::cabeca_int8_topk<1,1>),dim3(blocos),dim3(f3s::CAB_BLOCO),0,fluxo,
                      pesos,escalas,ativacao,int(VOCABULARIO_PODADO),parciais,ticket,resultado,nullptr);
    if(hipGetLastError()!=hipSuccess) throw std::runtime_error("HIP recusou cabeça draft podada");
    hipLaunchKernelGGL(remapear_resultado,dim3(1),dim3(1),0,fluxo,resultado,ids,saida,erro);
    if(hipGetLastError()!=hipSuccess) throw std::runtime_error("HIP recusou remapeamento draft");
}
}  // namespace megakernel::draft_podado
