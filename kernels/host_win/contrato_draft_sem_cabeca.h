/**
 * Compatibilidade HOST entre draft completo e o mesmo corpo sem cabeça.
 *
 * Responsabilidades: comparar metadados reais antes da carga e distinguir os
 * quatro caches QSA do conjunto completo de estados, que inclui scratch MoE.
 * @package megakernel.host_win
 * @llmdoc Sem HIP, pesos ou modelo. Não muda categoria, nomes, formas, estado ou
 * aritmética. A identidade dos endereços reais continua obrigatória na ligação.
 */
#pragma once
#include <algorithm>
#include <array>
#include <map>
#include "estado_vaga_qwen_hip.h"

namespace megakernel::host_win {
/** @llmdoc Identidades exatas dos quatro caches persistentes QSA do draft. */
inline constexpr std::array<const char*,4> NOMES_CACHES_QSA_DRAFT{{
    "mtp.self_attn.w8a16.k_cache","mtp.self_attn.w8a16.v_cache",
    "mtp.self_attn.w8a16.raw_key_cache","mtp.self_attn.w8a16.compressed_key_cache"}};

/**
 * Confere o corpo sem cabeça pelos dois manifestos reais antes de usar HIP.
 * @param completo manifesto completo preservado de referência
 * @param sem_cabeca manifesto do mesmo corpo sem sufixo head/argmax
 * @return size_t quantidade total de estados preservados, não só caches QSA
 * @throws std::runtime_error metadado duplicado, corpo/estado/cache divergente
 * @llmdoc IDs de buffers podem mudar por compactação. Categoria determina os
 * flags de ligação: estado é próprio/mutável; entrada é própria/readonly. Todos
 * os buffers restantes preservam nome/dtype/categoria/elementos/bytes exatos.
 */
inline size_t conferir_manifestos_draft_sem_cabeca(const std::vector<BufferManifesto>& completo,
                                                 const std::vector<BufferManifesto>& sem_cabeca) {
    std::map<std::string,const BufferManifesto*> esperados,recebidos;
    for(const auto& buffer:completo) {
        const bool removido=buffer.nome.rfind("global.lm_head.",0)==0 ||
            buffer.nome=="global.draft.d1.mtp.logits" ||
            buffer.nome.rfind("global.draft.d1.mtp.argmax.",0)==0;
        if(!removido && !esperados.emplace(buffer.nome,&buffer).second)
            throw std::runtime_error("duplicate name in the full draft body: "+buffer.nome);
    }
    for(const auto& buffer:sem_cabeca)
        if(!recebidos.emplace(buffer.nome,&buffer).second)
            throw std::runtime_error("duplicate name in the headless draft: "+buffer.nome);
    if(esperados.size()!=recebidos.size())
        throw std::runtime_error("headless draft does not preserve the cardinality of the full body");
    size_t estados=0;
    for(const auto& [nome,esperado]:esperados) {
        const auto it=recebidos.find(nome);
        if(it==recebidos.end() || esperado->dtype!=it->second->dtype ||
           esperado->categoria!=it->second->categoria || esperado->elementos!=it->second->elementos)
            throw std::runtime_error("headless draft changes body metadata: "+nome);
        if(esperado->categoria=="estado") ++estados;
    }
    for(const auto* nome:NOMES_CACHES_QSA_DRAFT) {
        const auto it=recebidos.find(nome);
        if(it==recebidos.end() || it->second->categoria!="estado" || it->second->dtype!="bf16")
            throw std::runtime_error("headless draft does not preserve the BF16 QSA cache: "+std::string(nome));
    }
    if(estados<NOMES_CACHES_QSA_DRAFT.size())
        throw std::runtime_error("headless draft does not preserve the full set of states");
    return estados;
}
} // namespace megakernel::host_win
