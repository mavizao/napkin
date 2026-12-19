/**
 * Re-draft em lote sobre tokens e resíduos verdadeiros do target M4.
 *
 * Responsabilidades:
 * - montar somente as linhas comprometidas que substituem o KV especulativo;
 * - transportar resíduos F32 por bits, sem cálculo do modelo na CPU;
 * - ligar um ExecutorServe real ao programa de prefixo QSA e exigir M exato;
 * - enfileirar a forma com as entradas gravadas por um kernel (resíduo GPU), no lote do decode MTP (resíduo das
 *   linhas do verify) e no do draft-prefill (resíduo do alvo); cerca e auditoria do dono do lote;
 * - aceitar as formas largas do draft-prefill (múltiplos de 8 até 64), com os mesmos bits por linha das janelas M8.
 *
 * @package megakernel.host_win
 * @llmdoc M=comprometidos-1 no re-draft. A âncora já foi calculada com hidden
 *   verdadeiro. O integrador liga os quatro estados ao mesmo endereço do draft
 *   M1; o programa redraft_mtp_395.py só executa até QSA_PREPARAR. Em falha após
 *   escrita de KV a sessão encerra, como no laço atual: não promete rollback.
 */
#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "../native/gfx1151/dimensoes_modelo.h"

namespace megakernel::host_win {
constexpr uint32_t REDRAFT_LARGURA_HIDDEN=dimensoes_modelo::HC_LARGURA;
/** @llmdoc Maior forma do prefixo de estado: o teto M ≤ 64 dos contratos da QSA e do HC W8A16 (qsahc_w8a16.h). */
constexpr uint32_t DRAFT_PREFILL_FORMA_MAXIMA=64;
/** @llmdoc Teto da escrita imediata de um lançamento enfileirado: lote::PALAVRAS_ESCRITA_MAXIMAS (8) palavras de 4 B. */
constexpr uint32_t ESCRITA_IMEDIATA_MTP_BYTES=32;

/**
 * Diz se M é forma exata do prefixo de estado.
 * @param linhas M pedido
 * @return bool true para 1..8 e para os múltiplos de 8 de 16 a DRAFT_PREFILL_FORMA_MAXIMA
 * @llmdoc Espelho de forma_redraft_valida (runtime/redraft_mtp_395.py). Forma larga (M = 8k > 8) só existe para o
 *   draft-prefill e reproduz os bits de k janelas M8 seguidas e alinhadas: no prefixo, embedding, normas, soma, norma
 *   HC e QSA_PREPARAR são por linha (a compressão lê as linhas anteriores do lote da entrada arredondada a BF16, os
 *   mesmos bits do cache); o FC W8A16 (CORPO 68) anda grupos de 4 linhas a partir de linhas múltiplas de 4, com a
 *   soma de cada linha fixada pelo grupo de 4; os GEMV W8A16 da entrada QSA, do down e do up do HC vão por WMMA em
 *   todo M de 5 a 64, com a mesma partição de K em trechos e a mesma ordem de soma por elemento (as linhas além de M
 *   no tile só repetem a última e não são gravadas). Única premissa de hardware: numa forma larga uma linha pode cair
 *   nas posições 8..15 do tile de 16 (na M8 ela fica em 0..7), e a v_wmma_f32_16x16x16_bf16 faz a mesma conta para
 *   toda posição do tile; a assinatura dos aceitos do decode confere isso na captura.
 */
inline bool forma_draft_prefill_valida(uint32_t linhas) {
    return (linhas>=1 && linhas<=8) || (linhas%8==0 && linhas>8 && linhas<=DRAFT_PREFILL_FORMA_MAXIMA);
}

/**
 * Entradas contíguas do lote de re-draft.
 * @llmdoc Tokens/comprimentos I32[M]; resíduos F32[M,10240]. Comprimentos são
 *   posições antes de ROPE_DESLOCAMENTO=1, iguais aos do draft M1.
 */
struct PlanoRedraftMTP {
    std::vector<int32_t> tokens,comprimentos;
    std::vector<float> residuos;
};

/**
 * Monta somente o prefixo comprometido a refazer.
 * @param entradas âncora e três propostas efetivamente entregues ao verify
 * @param residuos_alvo quatro resíduos F32[4,10240] do target
 * @param comprometidos quantidade publicada incluindo âncora (1..4)
 * @param posicao posição da âncora
 * @param contexto_maximo capacidade física da sequência
 * @param vocabulario limite exclusivo dos IDs originais
 * @return PlanoRedraftMTP lote com comprometidos-1 linhas
 * @throws std::runtime_error forma, token ou comprimento inválido
 * @llmdoc Linha j usa entradas[j+1], residuos_alvo[j], comprimento posicao+j.
 *   Nenhuma escrita em estado ocorre no preparo; memcpy preserva NaN e -0.
 */
inline PlanoRedraftMTP preparar_redraft_mtp(const std::vector<int64_t>& entradas,
                                          const std::vector<float>& residuos_alvo,
                                          int32_t comprometidos,int32_t posicao,
                                          int32_t contexto_maximo,int64_t vocabulario) {
    if(entradas.size()!=4 || residuos_alvo.size()!=4*REDRAFT_LARGURA_HIDDEN ||
       comprometidos<1 || comprometidos>4 || posicao<1 || contexto_maximo<1 ||
       int64_t(posicao)+4>contexto_maximo || vocabulario<=0)
        throw std::runtime_error("re-draft fora da forma target M4/contexto");
    for(const auto token:entradas)
        if(token<0 || token>=vocabulario || token>INT32_MAX)
            throw std::runtime_error("token de re-draft fora do vocabulário/I32");
    PlanoRedraftMTP plano;
    const size_t quantidade=size_t(comprometidos-1);
    plano.tokens.reserve(quantidade);plano.comprimentos.reserve(quantidade);
    for(size_t j=0;j<quantidade;++j) {
        plano.tokens.push_back(int32_t(entradas[j+1]));
        plano.comprimentos.push_back(posicao+int32_t(j));
    }
    plano.residuos.resize(quantidade*REDRAFT_LARGURA_HIDDEN);
    if(quantidade) std::memcpy(plano.residuos.data(),residuos_alvo.data(),plano.residuos.size()*sizeof(float));
    return plano;
}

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
 * @llmdoc Não publica GDN/PLE/posição HOST. A implementação termina o device
 *   antes de retornar; não substitui M3 por M4 nem executa fallback M1.
 */
struct ExecutorRedraftMTP {
    /**
     * Destrói o adaptador sem executar o device.
     * @return void
     * @llmdoc Destrutor virtual para propriedade do caller.
     */
    virtual ~ExecutorRedraftMTP()=default;
    /**
     * Executa uma forma exata já preparada.
     * @param plano entradas válidas preservadas até a conclusão
     * @return void
     * @throws std::runtime_error falha de forma, transporte ou execução
     * @llmdoc O programa grava somente os quatro caches QSA48 e temporários.
     */
    virtual void executar(const PlanoRedraftMTP& plano)=0;
    /**
     * Enfileira a forma exata no lote aberto do decode, sem esperar o dispositivo.
     * @param tokens IDs originais I32[quantidade], lidos nesta chamada
     * @param comprimentos posições antes do deslocamento RoPE +1, I32[quantidade], lidos nesta chamada
     * @param residuos endereço GPU dos resíduos F32[quantidade,10240] do target (linhas do verify), intacto na fila
     *   até o lançamento do re-draft
     * @param quantidade M exato da forma
     * @return void
     * @throws std::runtime_error executor sem lote assíncrono, forma divergente, origem nula ou enfileiramento recusado
     * @llmdoc Os mesmos bytes nos mesmos três buffers do executar (tokens, resíduo, comprimentos) e o mesmo
     *   programa; as entradas vão por um kernel antes do grafo (LOTE-PREPARO), com o resíduo copiado device→device
     *   em vez de ida e volta pelo HOST. A cerca e a auditoria são do dono do lote. O padrão recusa explicitamente.
     */
    virtual void enfileirar(const int32_t* tokens,const int32_t* comprimentos,uint64_t residuos,uint32_t quantidade) {
        (void)tokens;(void)comprimentos;(void)residuos;(void)quantidade;
        throw std::runtime_error("executor de re-draft sem enfileiramento em lote");
    }
};

/**
 * Adaptador para ExecutorServe ou executor compatível do host HIP.
 * @tparam Executor implementação com escrever(buffer,dados,bytes), executar(), enfileirar_escrita(buffer,dados,bytes),
 *   enfileirar_execucao() e enfileirar_execucao_com_entradas(escritas,copia); o enfileirar virtual instancia o
 *   enfileirar_com_copia junto com a classe
 * @llmdoc Template evita dependência circular com modo_serve.h. Valida o manifesto
 *   do programa de prefixo, escreve entradas reais e executa uma única forma.
 *   Identidade dos endereços dos estados entre executores é conferida pelo
 *   integrador HIP, pois ExecutorServe não expõe endereços de allocations.
 */
template<class Executor>
class AdaptadorRedraftMTP final:public ExecutorRedraftMTP {
    Executor& executor_;
    uint32_t linhas_,tokens_=0,residuos_=0,comprimentos_=0,tabela_=0;
    uint64_t capacidade_;
    int64_t vocabulario_;
public:
    /**
     * Liga entradas e inicializa tabela idêntica à do draft principal.
     * @tparam Ligacoes coleção de registros Ligacao do manifesto
     * @param ligacoes manifesto vivo do programa redraft_mtp_395.py
     * @param executor executor HIP com quatro caches já compartilhados
     * @param linhas M real (forma_draft_prefill_valida), sem padding
     * @param tabela tabela de páginas do draft principal
     * @param vocabulario limite exclusivo dos IDs originais do checkpoint
     * @return adaptador pronto
     * @throws std::runtime_error manifesto/tabela/forma incoerente
     * @llmdoc Toda validação antecede a escrita da tabela. Não zera estados.
     */
    template<class Ligacoes>
    AdaptadorRedraftMTP(const Ligacoes& ligacoes,Executor& executor,uint32_t linhas,
                       const std::vector<int32_t>& tabela,int64_t vocabulario)
        :executor_(executor),linhas_(linhas),capacidade_(uint64_t(tabela.size())*16),vocabulario_(vocabulario) {
        if(!forma_draft_prefill_valida(linhas) || tabela.empty() || vocabulario<=0 || vocabulario>INT32_MAX)
            throw std::runtime_error("forma/tabela/vocabulário de re-draft inválidos");
        for(const auto pagina:tabela) if(pagina<0) throw std::runtime_error("página negativa no re-draft");
        const auto exigir=[&](const char* nome,uint32_t tipo,uint64_t elementos) {
            uint32_t id=0;bool achou=false;
            for(const auto& ligacao:ligacoes) if(ligacao.nome==nome) {
                if(achou || ligacao.tipo!=tipo || ligacao.elementos!=elementos || ligacao.categoria!="entrada")
                    throw std::runtime_error("binding de re-draft incoerente: "+std::string(nome));
                id=ligacao.buffer;achou=true;
            }
            if(!achou) throw std::runtime_error("binding de re-draft ausente: "+std::string(nome));
            return id;
        };
        tokens_=exigir("global.argmax",4,linhas);
        residuos_=exigir("global.hyper_connection_mixer.hyper_input",1,uint64_t(linhas)*REDRAFT_LARGURA_HIDDEN);
        comprimentos_=exigir("global.draft.d1.qsa.comprimentos",4,linhas);
        tabela_=exigir("global.qsa.tabela",4,tabela.size());
        std::map<std::string,uint64_t> estados{
            {"mtp.self_attn.w8a16.k_cache",capacidade_*dimensoes_modelo::ATENCAO_CABECAS_KV*dimensoes_modelo::ATENCAO_DIM_CABECA},
            {"mtp.self_attn.w8a16.v_cache",capacidade_*dimensoes_modelo::ATENCAO_CABECAS_KV*dimensoes_modelo::ATENCAO_DIM_CABECA},
            {"mtp.self_attn.w8a16.raw_key_cache",capacidade_*dimensoes_modelo::INDEXADOR_DIM_CABECA},
            {"mtp.self_attn.w8a16.compressed_key_cache",capacidade_/4*dimensoes_modelo::INDEXADOR_DIM_CABECA}};
        for(const auto& ligacao:ligacoes) if(ligacao.categoria=="estado") {
            const auto esperado=estados.find(ligacao.nome);
            if(esperado==estados.end() || ligacao.tipo!=2 || ligacao.elementos!=esperado->second)
                throw std::runtime_error("estado duplicado ou fora do contrato QSA de re-draft");
            estados.erase(esperado);
        }
        if(!estados.empty()) throw std::runtime_error("re-draft sem os quatro caches QSA");
        executor_.escrever(tabela_,tabela.data(),tabela.size()*sizeof(int32_t));
    }
    /**
     * Escreve entradas e lança a forma exata do prefixo de estado.
     * @param plano lote causal de tamanho linhas_
     * @return void
     * @throws std::runtime_error lote inválido ou erro do executor HIP
     * @llmdoc Nenhum argmax é lido: re-draft publica KV, não propõe tokens.
     */
    void executar(const PlanoRedraftMTP& plano) override {
        if(plano.residuos.size()!=uint64_t(linhas_)*REDRAFT_LARGURA_HIDDEN)
            throw std::runtime_error("forma exata dos resíduos de re-draft divergente");
        executar_com_transporte(plano.tokens,plano.comprimentos,[&](uint32_t buffer,uint64_t bytes) {
            executor_.escrever(buffer,plano.residuos.data(),bytes);
        });
    }
    /**
     * @copydoc ExecutorRedraftMTP::enfileirar
     * @llmdoc Um comando (enfileirar_com_copia) no lugar das três cópias H2D (tokens, resíduo, comprimentos) que
     *   antes iam pelo stream nulo do lote; os bytes gravados e o programa são os mesmos.
     */
    void enfileirar(const int32_t* tokens,const int32_t* comprimentos,uint64_t residuos,uint32_t quantidade) override {
        if(!residuos) throw std::runtime_error("re-draft enfileirado sem resíduos");
        enfileirar_com_copia(tokens,comprimentos,quantidade,residuos);
    }
    /**
     * Executa entradas reais com transporte explícito do resíduo HOST ou dispositivo.
     * @tparam Transporte função síncrona (id do buffer destino, bytes exatos)
     * @param tokens IDs originais I32[M]
     * @param comprimentos posições antes do deslocamento RoPE +1
     * @param transportar cópia de bits para o buffer F32[M,10240] já alocado
     * @return void
     * @throws std::runtime_error forma, token, posição ou transporte recusado
     * @llmdoc Valida todas as entradas antes da primeira escrita. O transporte
     *   não calcula hiddens: no prefill HIP copia diretamente do resíduo alvo
     *   retido pela F2. executar só retorna com o dispositivo concluído.
     */
    template<class Transporte>
    void executar_com_transporte(const std::vector<int32_t>& tokens,
                                const std::vector<int32_t>& comprimentos,Transporte transportar) {
        if(tokens.size()!=linhas_ || comprimentos.size()!=linhas_)
            throw std::runtime_error("forma exata do adaptador re-draft divergente");
        conferir_entradas(tokens.data(),comprimentos.data());
        executor_.escrever(tokens_,tokens.data(),linhas_*sizeof(int32_t));
        transportar(residuos_,uint64_t(linhas_)*REDRAFT_LARGURA_HIDDEN*sizeof(float));
        executor_.escrever(comprimentos_,comprimentos.data(),linhas_*sizeof(int32_t));
        executor_.executar();
    }
    /**
     * Enfileira as mesmas escritas e o mesmo lançamento do executar_com_transporte, sem esperar o dispositivo.
     * @tparam Transporte função que enfileira a cópia (id do buffer destino, bytes exatos) no stream do lote
     * @param tokens IDs originais I32[quantidade], HOST estável até o lote concluir
     * @param comprimentos posições antes do deslocamento RoPE +1, HOST estável até o lote concluir
     * @param quantidade M da microjanela, igual à forma ligada
     * @param transportar cópia de bits para o buffer F32[M,10240] já alocado, enfileirada
     * @return void
     * @throws std::runtime_error forma, token, posição, transporte ou enfileiramento recusado
     * @llmdoc Valida antes da primeira cópia. Ordem idêntica à síncrona (tokens, resíduo, comprimentos, programa) no
     *   stream nulo, que o Executor usa para enfileirar_escrita e enfileirar_execucao; a conclusão é do lote.
     */
    template<class Transporte>
    void enfileirar_com_transporte(const int32_t* tokens,const int32_t* comprimentos,uint32_t quantidade,
                                  Transporte transportar) {
        if(!tokens || !comprimentos || quantidade!=linhas_)
            throw std::runtime_error("forma exata do adaptador re-draft divergente");
        conferir_entradas(tokens,comprimentos);
        executor_.enfileirar_escrita(tokens_,tokens,linhas_*sizeof(int32_t));
        transportar(residuos_,uint64_t(linhas_)*REDRAFT_LARGURA_HIDDEN*sizeof(float));
        executor_.enfileirar_escrita(comprimentos_,comprimentos,linhas_*sizeof(int32_t));
        executor_.enfileirar_execucao();
    }
    /**
     * Enfileira a forma exata com as entradas antes do lançamento: o resíduo sempre pela cópia do kernel de entradas;
     * tokens e comprimentos nos argumentos dele até 8 linhas, por cópia H2D enfileirada acima disso.
     * @param tokens IDs originais I32[quantidade]; lidos nesta chamada até 8 linhas, acima disso em memória HOST
     *   fixada e inalterada até o lote concluir
     * @param comprimentos posições antes do deslocamento RoPE +1, I32[quantidade], com a mesma regra de vida dos tokens
     * @param quantidade M da janela, igual à forma ligada
     * @param origem endereço GPU do resíduo F32[quantidade,10240], vivo até o lote concluir
     * @return void
     * @throws std::runtime_error forma, token, posição, origem nula ou enfileiramento recusado
     * @llmdoc Os mesmos bytes nos mesmos três buffers do enfileirar_com_transporte com cópia D2D (tokens, resíduo,
     *   comprimentos) e o mesmo programa depois deles, na mesma fila do lote; os três destinos são buffers distintos,
     *   então a ordem entre eles não é observável pelo programa. Até 8 linhas (re-draft do decode e janelas M1..M8) as
     *   duas escritas cabem nos argumentos do kernel (ESCRITA_IMEDIATA_MTP_BYTES). Nas formas largas do draft-prefill
     *   tokens e comprimentos vão por enfileirar_escrita (H2D no stream nulo do lote, da memória fixada do
     *   LoteDraftPrefillMTP) e o kernel de entradas leva só a cópia do resíduo, com as duas escritas ausentes. Valida
     *   antes de enfileirar.
     */
    void enfileirar_com_copia(const int32_t* tokens,const int32_t* comprimentos,uint32_t quantidade,uint64_t origem) {
        if(!tokens || !comprimentos || quantidade!=linhas_ || !origem)
            throw std::runtime_error("forma exata do adaptador re-draft divergente");
        conferir_entradas(tokens,comprimentos);
        const auto bytes=uint32_t(linhas_*sizeof(int32_t));
        const CopiaDispositivoMTP copia{residuos_,origem,uint64_t(linhas_)*REDRAFT_LARGURA_HIDDEN*sizeof(float)};
        if(bytes<=ESCRITA_IMEDIATA_MTP_BYTES) {
            const EscritaImediataMTP escritas[2]={{tokens_,tokens,bytes},{comprimentos_,comprimentos,bytes}};
            executor_.enfileirar_execucao_com_entradas(escritas,copia);
            return;
        }
        executor_.enfileirar_escrita(tokens_,tokens,bytes);
        executor_.enfileirar_escrita(comprimentos_,comprimentos,bytes);
        const EscritaImediataMTP ausentes[2]={};
        executor_.enfileirar_execucao_com_entradas(ausentes,copia);
    }
    /** @return uint32_t id do buffer F32[M,10240] do resíduo @llmdoc Para o integrador conferir o destino HC. */
    uint32_t buffer_residuos() const { return residuos_; }
private:
    /**
     * Confere tokens e comprimentos de uma forma exata antes de qualquer escrita.
     * @param tokens IDs I32[linhas_]
     * @param comprimentos posições I32[linhas_]
     * @return void
     * @throws std::runtime_error token fora do vocabulário, posição fora da capacidade ou fora da ordem causal
     * @llmdoc Só HOST; compartilhada pelos caminhos síncrono e enfileirado.
     */
    void conferir_entradas(const int32_t* tokens,const int32_t* comprimentos) const {
        for(uint32_t j=0;j<linhas_;++j)
            if(tokens[j]<0 || tokens[j]>=vocabulario_ || comprimentos[j]<0 ||
               uint64_t(comprimentos[j])+1>=capacidade_ ||
               (j && int64_t(comprimentos[j])!=int64_t(comprimentos[j-1])+1))
                throw std::runtime_error("re-draft fora da capacidade ou ordem causal");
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
 * @llmdoc Só HOST, antes de qualquer escrita; compartilhada pelos caminhos síncrono e em lote.
 */
inline ExecutorRedraftMTP& conferir_redraft_mtp(const int32_t* tokens,const int32_t* comprimentos,size_t quantidade,
                                              const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
    if(!quantidade || quantidade>3 || !tokens || !comprimentos) throw std::runtime_error("lote de re-draft inconsistente");
    for(size_t j=0;j<quantidade;++j)
        if(tokens[j]<0 || comprimentos[j]<1 ||
           (j && int64_t(comprimentos[j])!=int64_t(comprimentos[j-1])+1))
            throw std::runtime_error("entradas de re-draft não causais");
    const auto it=executores.find(uint32_t(quantidade));
    if(it==executores.end() || !it->second) throw std::runtime_error("executor de re-draft de forma exata ausente");
    return *it->second;
}

/**
 * Despacha a forma exata; M zero não altera estado nem exige executor.
 * @param plano entradas preparadas
 * @param executores adaptadores vivos indexados por M (1, 2 ou 3)
 * @return void
 * @throws std::runtime_error lote inconsistente ou forma exata ausente
 * @llmdoc Valida antes de executar. M3 não usa M4 com linha fictícia: o KV é mutável.
 */
inline void executar_redraft_mtp(const PlanoRedraftMTP& plano,
                               const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
    const size_t quantidade=plano.tokens.size();
    if(quantidade>3 || plano.comprimentos.size()!=quantidade ||
       plano.residuos.size()!=quantidade*REDRAFT_LARGURA_HIDDEN)
        throw std::runtime_error("lote de re-draft inconsistente");
    if(!quantidade) return;
    conferir_redraft_mtp(plano.tokens.data(),plano.comprimentos.data(),quantidade,executores).executar(plano);
}

/**
 * Enfileira a forma exata do re-draft no lote aberto do decode, sem esperar o dispositivo.
 * @param tokens IDs I32[quantidade] (memória fixada do lote; refeitos dela num relançamento)
 * @param comprimentos posições I32[quantidade] (memória fixada do lote)
 * @param residuos endereço GPU dos resíduos F32[quantidade,10240] do target, intacto na fila até o re-draft
 * @param quantidade linhas do re-draft (1..3)
 * @param executores adaptadores vivos indexados por M (1, 2 ou 3)
 * @return void
 * @throws std::runtime_error entradas não causais, forma exata ausente ou enfileiramento recusado
 * @llmdoc Mesmas conferências e mesma forma do executar_redraft_mtp; a conclusão é do dono do lote.
 */
inline void enfileirar_redraft_mtp(const int32_t* tokens,const int32_t* comprimentos,uint64_t residuos,
                                   uint32_t quantidade,const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
    conferir_redraft_mtp(tokens,comprimentos,quantidade,executores).enfileirar(tokens,comprimentos,residuos,quantidade);
}
}  // namespace megakernel::host_win
