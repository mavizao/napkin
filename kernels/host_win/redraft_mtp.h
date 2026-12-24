/**
 * Re-draft avulso sobre tokens e resíduos verdadeiros do target M4.
 *
 * Responsabilidades:
 * - ligar um ExecutorServe real ao programa de prefixo QSA (M = 1, 2 ou 3) e exigir M exato;
 * - enfileirar a forma no lote do decode MTP, com as entradas gravadas por um kernel e o resíduo lido das linhas do
 *   verify na GPU; cerca e auditoria do dono do lote.
 *
 * @package megakernel.host_win
 * @llmdoc M=comprometidos-1. A âncora já foi calculada com hidden verdadeiro. Os quatro estados são os do draft M1. Em
 *   falha após escrita de KV a sessão encerra: não promete rollback.
 */
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "../native/gfx1151/dimensoes_modelo.h"

namespace megakernel::host_win {
constexpr uint32_t REDRAFT_LARGURA_HIDDEN=dimensoes_modelo::HC_LARGURA;
/** @llmdoc Maior forma do re-draft avulso: comprometidos − 1 de um verify M4. */
constexpr uint32_t REDRAFT_LINHAS_MAXIMAS=3;
/** @llmdoc Teto da escrita imediata de um lançamento enfileirado: lote::PALAVRAS_ESCRITA_MAXIMAS (8) palavras de 4 B. */
constexpr uint32_t ESCRITA_IMEDIATA_MTP_BYTES=32;

/**
 * @llmdoc Escrita imediata de um lançamento enfileirado: bytes HOST (múltiplo de 4, até ESCRITA_IMEDIATA_MTP_BYTES)
 *   para um buffer `entrada`; dados nulos com bytes 0 = escrita ausente (o kernel de entradas não grava nada nela).
 */
struct EscritaImediataMTP {
    uint32_t buffer=0;
    const void* dados=nullptr;
    uint32_t bytes=0;
};
/** @llmdoc Cópia device→device de um endereço GPU para um buffer `entrada`, na fila do lote, antes do lançamento. */
struct CopiaDispositivoMTP {
    uint32_t buffer=0;
    uint64_t origem=0;
    uint64_t bytes=0;
};

/**
 * Executor de uma forma previamente ligada ao KV real do draft.
 * @llmdoc Não publica GDN/PLE/posição HOST; não substitui M3 por M4.
 */
struct ExecutorRedraftMTP {
    /**
     * Destrói o adaptador sem executar o device.
     * @return void
     * @llmdoc Destrutor virtual para propriedade do caller.
     */
    virtual ~ExecutorRedraftMTP()=default;
    /**
     * Enfileira a forma exata no lote aberto do decode, sem esperar o dispositivo.
     * @param tokens IDs originais I32[quantidade], lidos nesta chamada
     * @param comprimentos posições antes do deslocamento RoPE +1, I32[quantidade], lidos nesta chamada
     * @param residuos endereço GPU dos resíduos F32[quantidade,10240] do target (linhas do verify), intacto na fila
     *   até o lançamento do re-draft
     * @param quantidade M exato da forma
     * @return void
     * @throws std::runtime_error forma divergente, origem nula ou enfileiramento recusado
     * @llmdoc As entradas vão por um kernel antes do grafo, com o resíduo copiado device→device. A cerca e a auditoria
     *   são do dono do lote.
     */
    virtual void enfileirar(const int32_t* tokens,const int32_t* comprimentos,uint64_t residuos,uint32_t quantidade)=0;
};

/**
 * Adaptador para o executor dedicado do re-draft.
 * @tparam Executor implementação com enfileirar_execucao_com_entradas(escritas,copia)
 * @llmdoc O template evita a dependência circular com modo_serve.h. Valida o manifesto do programa de prefixo e lança uma
 *   única forma. A identidade dos endereços dos estados entre executores é conferida pelo integrador HIP.
 */
template<class Executor>
class AdaptadorRedraftMTP final:public ExecutorRedraftMTP {
    Executor& executor_;
    uint32_t linhas_,tokens_=0,residuos_=0,comprimentos_=0;
    uint64_t capacidade_;
    int64_t vocabulario_;
public:
    /**
     * Liga as entradas de uma forma do re-draft.
     * @tparam Ligacoes coleção de registros Ligacao do manifesto
     * @param ligacoes manifesto vivo do programa de prefixo
     * @param executor executor HIP com quatro caches já compartilhados
     * @param linhas M real (1..REDRAFT_LINHAS_MAXIMAS), sem padding
     * @param contexto tokens por vaga (capacidade dos caches, múltiplo de 16)
     * @param vocabulario limite exclusivo dos IDs originais do checkpoint
     * @return adaptador pronto
     * @throws std::runtime_error manifesto, contexto ou forma incoerente
     * @llmdoc Só confere. A tabela de páginas é publicada pelo pool da QSA.
     */
    template<class Ligacoes>
    AdaptadorRedraftMTP(const Ligacoes& ligacoes,Executor& executor,uint32_t linhas,uint32_t contexto,int64_t vocabulario)
        :executor_(executor),linhas_(linhas),capacidade_(contexto),vocabulario_(vocabulario) {
        if(!linhas || linhas>REDRAFT_LINHAS_MAXIMAS || !contexto || contexto%16 || vocabulario<=0 || vocabulario>INT32_MAX)
            throw std::runtime_error("invalid re-draft shape/context/vocabulary");
        const auto exigir=[&](const char* nome,uint32_t tipo,uint64_t elementos) {
            uint32_t id=0;bool achou=false;
            for(const auto& ligacao:ligacoes) if(ligacao.nome==nome) {
                if(achou || ligacao.tipo!=tipo || ligacao.elementos!=elementos || ligacao.categoria!="entrada")
                    throw std::runtime_error("inconsistent re-draft binding: "+std::string(nome));
                id=ligacao.buffer;achou=true;
            }
            if(!achou) throw std::runtime_error("missing re-draft binding: "+std::string(nome));
            return id;
        };
        tokens_=exigir("global.argmax",4,linhas);
        residuos_=exigir("global.hyper_connection_mixer.hyper_input",1,uint64_t(linhas)*REDRAFT_LARGURA_HIDDEN);
        comprimentos_=exigir("global.draft.d1.qsa.comprimentos",4,linhas);
        (void)exigir("global.qsa.tabela",4,contexto/16);
        std::map<std::string,uint64_t> estados{
            {"mtp.self_attn.w8a16.k_cache",capacidade_*dimensoes_modelo::ATENCAO_CABECAS_KV*dimensoes_modelo::ATENCAO_DIM_CABECA},
            {"mtp.self_attn.w8a16.v_cache",capacidade_*dimensoes_modelo::ATENCAO_CABECAS_KV*dimensoes_modelo::ATENCAO_DIM_CABECA},
            {"mtp.self_attn.w8a16.raw_key_cache",capacidade_*dimensoes_modelo::INDEXADOR_DIM_CABECA},
            {"mtp.self_attn.w8a16.compressed_key_cache",capacidade_/4*dimensoes_modelo::INDEXADOR_DIM_CABECA}};
        for(const auto& ligacao:ligacoes) if(ligacao.categoria=="estado") {
            const auto esperado=estados.find(ligacao.nome);
            if(esperado==estados.end() || ligacao.tipo!=2 || ligacao.elementos!=esperado->second)
                throw std::runtime_error("state duplicated or outside the re-draft QSA contract");
            estados.erase(esperado);
        }
        if(!estados.empty()) throw std::runtime_error("re-draft without the four QSA caches");
    }
    /**
     * @copydoc ExecutorRedraftMTP::enfileirar
     * @llmdoc Tokens e comprimentos vão nos argumentos do kernel de entradas; o resíduo, pela cópia dele. Os três destinos
     *   são buffers distintos.
     */
    void enfileirar(const int32_t* tokens,const int32_t* comprimentos,uint64_t residuos,uint32_t quantidade) override {
        if(!tokens || !comprimentos || quantidade!=linhas_ || !residuos)
            throw std::runtime_error("mismatched exact shape of the re-draft adapter");
        conferir_entradas(tokens,comprimentos);
        const auto bytes=uint32_t(linhas_*sizeof(int32_t));
        const EscritaImediataMTP escritas[2]={{tokens_,tokens,bytes},{comprimentos_,comprimentos,bytes}};
        executor_.enfileirar_execucao_com_entradas(escritas,
            {residuos_,residuos,uint64_t(linhas_)*REDRAFT_LARGURA_HIDDEN*sizeof(float)});
    }
private:
    /**
     * Confere tokens e comprimentos de uma forma exata antes de qualquer escrita.
     * @param tokens IDs I32[linhas_]
     * @param comprimentos posições I32[linhas_]
     * @return void
     * @throws std::runtime_error token fora do vocabulário, posição fora da capacidade ou fora da ordem causal
     * @llmdoc Só HOST.
     */
    void conferir_entradas(const int32_t* tokens,const int32_t* comprimentos) const {
        for(uint32_t j=0;j<linhas_;++j)
            if(tokens[j]<0 || tokens[j]>=vocabulario_ || comprimentos[j]<0 ||
               uint64_t(comprimentos[j])+1>=capacidade_ ||
               (j && int64_t(comprimentos[j])!=int64_t(comprimentos[j-1])+1))
                throw std::runtime_error("re-draft outside the capacity or causal order");
    }
};

/**
 * Confere as entradas causais de um re-draft e devolve a forma exata registrada.
 * @param tokens IDs I32[quantidade]
 * @param comprimentos posições I32[quantidade]
 * @param quantidade linhas do re-draft (1..3)
 * @param executores adaptadores vivos indexados por M (1, 2 ou 3)
 * @return ExecutorRedraftMTP& forma exata de M = quantidade
 * @throws std::runtime_error quantidade fora de 1..3, entradas não causais ou forma exata ausente
 * @llmdoc Só HOST, antes de qualquer escrita; o re-draft fundido confere as entradas dele por aqui também.
 */
inline ExecutorRedraftMTP& conferir_redraft_mtp(const int32_t* tokens,const int32_t* comprimentos,size_t quantidade,
                                              const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
    if(!quantidade || quantidade>REDRAFT_LINHAS_MAXIMAS || !tokens || !comprimentos)
        throw std::runtime_error("inconsistent re-draft batch");
    for(size_t j=0;j<quantidade;++j)
        if(tokens[j]<0 || comprimentos[j]<1 ||
           (j && int64_t(comprimentos[j])!=int64_t(comprimentos[j-1])+1))
            throw std::runtime_error("non-causal re-draft inputs");
    const auto it=executores.find(uint32_t(quantidade));
    if(it==executores.end() || !it->second) throw std::runtime_error("exact-shape re-draft executor missing");
    return *it->second;
}

/**
 * Enfileira a forma exata do re-draft no lote aberto do decode, sem esperar o dispositivo.
 * @param tokens IDs I32[quantidade], lidos nesta chamada
 * @param comprimentos posições I32[quantidade], lidas nesta chamada
 * @param residuos endereço GPU dos resíduos F32[quantidade,10240] do target, intacto na fila até o re-draft
 * @param quantidade linhas do re-draft (1..3)
 * @param executores adaptadores vivos indexados por M (1, 2 ou 3)
 * @return void
 * @throws std::runtime_error entradas não causais, forma exata ausente ou enfileiramento recusado
 * @llmdoc A conclusão é do dono do lote.
 */
inline void enfileirar_redraft_mtp(const int32_t* tokens,const int32_t* comprimentos,uint64_t residuos,
                                   uint32_t quantidade,const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
    conferir_redraft_mtp(tokens,comprimentos,quantidade,executores).enfileirar(tokens,comprimentos,residuos,quantidade);
}
}  // namespace megakernel::host_win
