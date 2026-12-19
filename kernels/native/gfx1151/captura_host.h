// Opções HOST da captura. Ponteiros são residentes da mesma sessão HIP.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "runtime_hip.h"
#include "mtp_capturado.h"
#include <cstddef>

namespace megakernel {
struct PedidoCaptura {
    uint64_t requisicoes;
    uint32_t lote_buffer, contexto_buffer, aceites_buffer, lote_max;
    // DEF-A3/HIP-A1: spin finito da captura; 0 = LIMITE_ESPERA_PADRAO.
    uint32_t flags, limite_espera;
};
// PORTE-395 F6: no gfx1151 o padrão é 100000 voltas de 4 µs = 0,4 s por espera (no CDNA, 500000 = 2 s). O WDDM só
// preempta compute em fronteira de thread group e o TDR padrão é 2 s: uma espera de 2 s num workgroup persistente
// encostava no TDR antes de o kernel sair com TIMEOUT_FILA/TIMEOUT_RESIDENCIA. O teto do opt-in continua 32000000.
inline constexpr uint32_t LIMITE_ESPERA_PADRAO=100000;
inline constexpr uint32_t LIMITE_ESPERA_MAXIMO=32000000u;
static_assert(sizeof(PedidoCaptura)==32);
static_assert(offsetof(PedidoCaptura,flags)==24);
static_assert(offsetof(PedidoCaptura,limite_espera)==28);
struct PassoGraph {
    uint64_t grafo, reservado;
    uint32_t tipo, etapa, indice, grid;
};
static_assert(sizeof(PassoGraph)==32);
struct IntervaloCaptura {uint64_t inicio, bytes;};
inline bool intervalo_captura_valido(IntervaloCaptura a) {
    return a.inicio && a.bytes && a.bytes<=UINT64_MAX-a.inicio;
}
inline bool intervalos_captura_separados(IntervaloCaptura a,IntervaloCaptura b) {
    return a.inicio<=b.inicio ? a.bytes<=b.inicio-a.inicio : b.bytes<=a.inicio-b.inicio;
}
inline const char* validar_alias_mtp(const mtp_capturado::FaixaEstado* faixas,uint32_t nf,
    const IntervaloCaptura* protegidos,uint32_t np) {
    if(!faixas || !nf || nf>10000 || (np && !protegidos))return "Tabela de intervalos MTP invalida";
    for(uint32_t i=0;i<np;++i)if(!intervalo_captura_valido(protegidos[i]))return "Intervalo protegido invalido";
    for(uint32_t i=0;i<nf;++i) {
        const auto& f=faixas[i];
        if(f.participante>3 || !f.bytes || f.bytes>UINT64_MAX/5)return "Faixa MTP invalida";
        IntervaloCaptura atual{reinterpret_cast<uint64_t>(f.atual),f.bytes},
            backup{reinterpret_cast<uint64_t>(f.checkpoints),5*f.bytes};
        if(!intervalo_captura_valido(atual) || !intervalo_captura_valido(backup))return "Intervalo MTP invalido";
        for(uint32_t j=0;j<np;++j)if(!intervalos_captura_separados(backup,protegidos[j]))
            return "Checkpoint MTP toca dados/metadata de outra faixa";
        for(uint32_t j=0;j<nf;++j)if(!intervalos_captura_separados(backup,
            {reinterpret_cast<uint64_t>(faixas[j].atual),faixas[j].bytes}))
            return "Checkpoint MTP toca estado de outra faixa";
        for(uint32_t j=0;j<i;++j) {
            const auto& outro=faixas[j];
            if(!intervalos_captura_separados(backup,{reinterpret_cast<uint64_t>(outro.checkpoints),5*outro.bytes}))
                return "Checkpoints MTP sobrepostos";
            if(f.participante<=1 && outro.participante<=1 && !intervalos_captura_separados(atual,
                {reinterpret_cast<uint64_t>(outro.atual),outro.bytes}))return "Restore MTP tem destinos sobrepostos";
        }
    }
    return nullptr;
}
/**
 * Contrato HOST do pedido de captura.
 *
 * @param p pedido
 * @param v vínculos da lista
 * @param nb quantidade de vínculos
 * @return bool flags 0 (a lista do MKG1 é fixa e roda pelo programa estático), limite_espera no teto e vínculos
 * @llmdoc requisicoes, lote_max e os buffers de lote/contexto/aceites são campos da ABI32 sem uso: o pedido zerado
 *   (PedidoCaptura{}) é o contrato do mk395_host. limite_espera 0 = LIMITE_ESPERA_PADRAO, teto 32000000.
 */
inline bool pedido_captura_valido(const PedidoCaptura& p,const VinculoGPU* v,uint32_t nb) {
    return p.limite_espera<=LIMITE_ESPERA_MAXIMO && !p.flags && v && nb;
}
/**
 * Limite de espera efetivo da captura.
 *
 * @param p pedido
 * @return uint32_t limite_espera do pedido ou LIMITE_ESPERA_PADRAO quando 0
 */
inline uint32_t limite_espera_captura(const PedidoCaptura& p) {
    return p.limite_espera ? p.limite_espera : LIMITE_ESPERA_PADRAO;
}
}
