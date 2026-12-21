/**
 * Microjanelas causais do draft sobre o resíduo verdadeiro do prefill alvo.
 *
 * Responsabilidades:
 * - cobrir cada token p>0 uma vez com hidden alvo p-1 e comprimento p-1;
 * - usar formas exatas de uma a oito linhas, sem padding nem rollback, e juntar janelas M8 seguidas nas formas largas
 *   registradas (múltiplos de 8 até 64), sem mexer na fronteira M1 nem na cauda;
 * - exigir todos os executores antes da primeira mutação do draft;
 * - enfileirar o bloco inteiro num lote ordenado, com uma cerca e uma auditoria no fim, e medir a parede HOST do
 *   envio e da conclusão em separado;
 * - refazer, num TIMEOUT relançável do lote, a partir da microjanela falha (regra única dos lotes MTP; a sessão a
 *   identifica pelo instantâneo LOTE-TF, sem reserva por forma);
 * - DRAFT-PREFILL-UNIDO: enfileirar os blocos da requisição (estacionados e pendente) num único lote, na mesma ordem
 *   causal, com uma cerca e uma auditoria por requisição em vez de uma por bloco;
 * - planejar uma chamada do alvo por sub-blocos de 2048 linhas (um plano por sub-bloco sobre o resíduo único da
 *   chamada), o que cobre do bloco de 2048 da produção ao resíduo de N linhas do executor M8B.
 *
 * @package megakernel.host_win
 * @llmdoc Planejamento HOST, não cálculo de modelo nem estimativa de duração.
 *   O alvo roda uma vez. Cada microjanela termina no dispositivo antes da
 *   próxima começar: no caminho síncrono pela volta ao HOST, no lote pela ordem
 *   do stream único (cópias e lançamentos na mesma fila). O cache raw/comprimido
 *   anterior continua vivo. A linha p=0 não tem hidden anterior e não executa
 *   draft. Na fronteira entre blocos só a primeira linha usa anterior HOST; as
 *   demais leem diretamente HC alvo GPU (no lote, por um kernel de entradas
 *   antes do grafo de cada janela, sem cópia HIP).
 */
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "carimbo_parede_HOST.h"
#include "redraft_mtp.h"
#include "../native/gfx1151/f3_qsahc/kv_fp8_e4m3fn.h"

namespace megakernel::host_win {
/** @llmdoc Faixa real de tokens; linha_hidden=-1 designa anterior do bloco. */
struct JanelaDraftPrefillMTP {
    uint32_t inicio=0,quantidade=0;
    int32_t primeiro_comprimento=0;
    int64_t linha_hidden=0;
};

/** @llmdoc Plano imutável durante a execução; tokens são IDs originais validados. */
struct PlanoDraftPrefillMTP {
    std::vector<int32_t> tokens;
    std::vector<JanelaDraftPrefillMTP> janelas;
};

/**
 * Planeja um bloco real de qualquer tamanho que caiba no contexto reservado.
 * @param tokens IDs do pedido completo do bloco, na ordem causal
 * @param posicao posição inicial do bloco na sequência
 * @param contexto_maximo capacidade lógica reservada (sem a reserva física RoPE)
 * @param vocabulario limite exclusivo dos IDs originais
 * @param formas_largas formas largas registradas (múltiplos de 8 de 16 a 64); vazio = só janelas M8
 * @return PlanoDraftPrefillMTP faixas exatas, incluindo cauda 1..7
 * @throws std::runtime_error token, posição, cardinalidade, contexto ou forma larga inválidos
 * @llmdoc Não acessa GPU e não inventa hidden para p0. Na fronteira posicao>0,
 *   isola a linha anterior HOST em M1 para manter as demais cópias D2D contíguas.
 *   O plano de referência é o de janelas M8 a partir do token 1 (comprimentos
 *   alinhados a 8 em relação ao início do bloco) mais a cauda 1..7. As formas
 *   largas só juntam janelas M8 inteiras e seguidas desse plano (a maior forma
 *   que cabe no que falta das janelas cheias, depois as menores e por fim M8):
 *   a fronteira M1 e a cauda ficam iguais, e cada linha cai no mesmo grupo de 4
 *   do FC e no mesmo grupo de compressão da QSA, então o KV sai com os mesmos
 *   bits (forma_draft_prefill_valida).
 */
inline PlanoDraftPrefillMTP planejar_draft_prefill_mtp(const std::vector<int64_t>& tokens,
                                                    int64_t posicao,int64_t contexto_maximo,
                                                    int64_t vocabulario,
                                                    const std::vector<uint32_t>& formas_largas={}) {
    if(tokens.empty() || tokens.size()>uint64_t(INT32_MAX) || posicao<0 ||
       contexto_maximo<1 || contexto_maximo>INT32_MAX || posicao>=contexto_maximo ||
       tokens.size()>uint64_t(contexto_maximo-posicao) || vocabulario<1 || vocabulario>INT32_MAX)
        throw std::runtime_error("draft-prefill block outside the context/I32");
    for(const auto forma:formas_largas)
        if(forma<=8 || !forma_draft_prefill_valida(forma))
            throw std::runtime_error("wide draft-prefill shape outside the multiples of 8 up to 64");
    PlanoDraftPrefillMTP plano;
    plano.tokens.reserve(tokens.size());
    for(const auto token:tokens) {
        if(token<0 || token>=vocabulario)
            throw std::runtime_error("draft-prefill token outside the vocabulary");
        plano.tokens.push_back(int32_t(token));
    }
    uint32_t inicio=1;
    if(posicao>0) plano.janelas.push_back({0,1,int32_t(posicao-1),-1});
    const auto linhas=uint32_t(plano.tokens.size()-1);
    const uint32_t fimCheias=1+linhas/8*8;
    while(inicio<fimCheias) {
        uint32_t quantidade=8;
        for(const auto forma:formas_largas)
            if(forma>quantidade && forma<=fimCheias-inicio) quantidade=forma;
        plano.janelas.push_back({inicio,quantidade,int32_t(posicao+inicio-1),int64_t(inicio)-1});
        inicio+=quantidade;
    }
    if(inicio<plano.tokens.size()) {
        const auto quantidade=uint32_t(plano.tokens.size()-inicio);
        plano.janelas.push_back({inicio,quantidade,int32_t(posicao+inicio-1),int64_t(inicio)-1});
    }
    return plano;
}

/** @llmdoc Linhas de cada sub-bloco do alvo; o draft-prefill planeja cada um como um bloco da produção. */
constexpr uint32_t LINHAS_SUBBLOCO_DRAFT_PREFILL=2048;

/**
 * Planos do draft-prefill de uma chamada do alvo, um por sub-bloco de 2048 linhas, sobre o resíduo único da chamada.
 * @llmdoc Com até 2048 linhas há um plano só, igual ao de planejar_draft_prefill_mtp. Na rota M8B (resíduo de N
 *   linhas), cada sub-bloco k tem o plano que o bloco k da produção teria, com a fronteira M1 lendo o hidden da última
 *   linha do sub-bloco anterior: assim o KV do draft sai com os mesmos bits. anteriores[k-1] guarda essa linha (HOST)
 *   e é preenchido depois do alvo, antes de o resíduo ser liberado.
 */
struct PlanoDraftPrefillSubblocosMTP {
    std::vector<PlanoDraftPrefillMTP> planos;        ///< um por sub-bloco, em ordem causal
    std::vector<uint32_t> linhasIniciais;            ///< primeira linha de cada sub-bloco no resíduo da chamada
    std::vector<std::vector<float>> anteriores;      ///< hidden alvo da linha linhasIniciais[k]−1, para k ≥ 1
    /**
     * Soma as microjanelas de todos os sub-blocos.
     * @return size_t janelas dos planos
     * @llmdoc Só para o registro `mtp prefill_grande`.
     */
    size_t janelas() const noexcept {
        size_t total=0;
        for(const auto& plano:planos) total+=plano.janelas.size();
        return total;
    }
};

/**
 * Planeja o draft-prefill de uma chamada do alvo por sub-blocos de 2048 linhas.
 * @param tokens IDs da chamada inteira, na ordem causal
 * @param posicao posição inicial da chamada
 * @param contexto_maximo capacidade lógica reservada
 * @param vocabulario limite exclusivo dos IDs originais
 * @param formas_largas formas largas registradas; vazio = só janelas M8
 * @return PlanoDraftPrefillSubblocosMTP um plano por sub-bloco, sem os anteriores (preenchidos depois do alvo)
 * @throws std::runtime_error os de planejar_draft_prefill_mtp
 * @llmdoc A partição é a do executor M8B: fatias de 2048 a partir da posição da chamada e a última com o que sobra.
 *   Um caminho só para 2k, 4k, 8k e 16k.
 */
inline PlanoDraftPrefillSubblocosMTP planejar_draft_prefill_subblocos_mtp(const std::vector<int64_t>& tokens,
    int64_t posicao,int64_t contexto_maximo,int64_t vocabulario,const std::vector<uint32_t>& formas_largas={}) {
    if(tokens.empty()) throw std::runtime_error("sub-block draft-prefill without tokens");
    PlanoDraftPrefillSubblocosMTP resultado;
    for(size_t inicio=0;inicio<tokens.size();inicio+=LINHAS_SUBBLOCO_DRAFT_PREFILL) {
        const size_t fim=std::min(tokens.size(),inicio+LINHAS_SUBBLOCO_DRAFT_PREFILL);
        const std::vector<int64_t> fatia(tokens.begin()+inicio,tokens.begin()+fim);
        resultado.planos.push_back(planejar_draft_prefill_mtp(fatia,posicao+int64_t(inicio),contexto_maximo,
                                                              vocabulario,formas_largas));
        resultado.linhasIniciais.push_back(uint32_t(inicio));
    }
    return resultado;
}

/** @llmdoc Fonte de bits F32[linhas,10240], sem conversão ou cálculo no HOST. */
struct FonteResiduoDraftMTP {
    uint64_t dispositivo=0;
    const float* hospedeiro=nullptr;
};

/** @llmdoc Intervalo de endereço real, sem posse de allocations. */
struct FaixaDraftPrefillMTP { uint64_t endereco=0,bytes=0; };
/** @llmdoc Fotografias HOST dos vínculos do prefixo, antes de qualquer escrita. */
struct LigacoesDraftPrefillMTP {
    uint32_t buffer_residuos=0;
    uint64_t endereco_residuos=0;
    std::vector<FaixaDraftPrefillMTP> faixas;
};

/**
 * Confere endereço e tamanho sem consultar o dispositivo.
 * @param endereco endereço real do binding
 * @param bytes tamanho em bytes
 * @return void
 * @throws std::runtime_error faixa vazia, desalinhada ou com overflow
 * @llmdoc Só metadados HOST: nenhum acesso aos valores da GPU.
 */
inline void conferir_faixa_draft_prefill(uint64_t endereco,uint64_t bytes) {
    if(!endereco || !bytes || endereco%alignof(float) || bytes>UINT64_MAX-endereco)
        throw std::runtime_error("invalid draft-prefill GPU range");
}

/**
 * Compara intervalos já conferidos.
 * @param a primeira faixa
 * @param b segunda faixa
 * @return bool há interseção
 * @llmdoc O fim exclusivo cabe em U64 por conferir_faixa_draft_prefill.
 */
inline bool sobrepoe_draft_prefill(const FaixaDraftPrefillMTP& a,const FaixaDraftPrefillMTP& b) {
    return a.endereco<b.endereco+b.bytes && b.endereco<a.endereco+a.bytes;
}

/**
 * Exige identidade dos quatro endereços QSA com o draft M1 de referência.
 * @tparam Ligacoes coleção de registros Ligacao do host
 * @param ligacoes manifesto do prefixo
 * @param enderecos endereços do prefixo por id
 * @param ligacoes_m1 manifesto do draft completo M1
 * @param enderecos_m1 endereços do draft completo M1 por id
 * @return LigacoesDraftPrefillMTP destino HC e faixas conferidos
 * @throws std::runtime_error estado sem par, endereço distinto ou alias indevido
 * @llmdoc Conferência uma vez na ligação, antes da primeira escrita de tabela.
 *   Mesmo nome/tipo/tamanho com allocation diferente é recusado. A validação
 *   nominal completa dos quatro estados/formas fica no AdaptadorRedraftMTP.
 */
template<class Ligacoes>
inline LigacoesDraftPrefillMTP conferir_ligacoes_draft_prefill(const Ligacoes& ligacoes,
                                                            const std::vector<uint64_t>& enderecos,
                                                            const Ligacoes& ligacoes_m1,
                                                            const std::vector<uint64_t>& enderecos_m1,
                                                            uint32_t paginasPool=0,
                                                            bool kvFp8=false) {
    LigacoesDraftPrefillMTP resultado;
    bool residuo=false;
    auto termina=[](const std::string& s,const char* suf)->bool {
        const size_t n=std::char_traits<char>::length(suf);
        return s.size()>=n && s.compare(s.size()-n,n,suf)==0;
    };
    for(const auto& ligacao:ligacoes) {
        const auto endereco=enderecos.at(ligacao.buffer);
        uint64_t bytesFisicos=ligacao.bytes;
        if(ligacao.categoria=="estado") {
            if(termina(ligacao.nome,".raw_key_cache") && bytesFisicos>dimensoes_modelo::QSA_ANEL_RAW_BYTES)
                bytesFisicos=dimensoes_modelo::QSA_ANEL_RAW_BYTES;
            else if(paginasPool>0u) {
                if(termina(ligacao.nome,".k_cache") || termina(ligacao.nome,".v_cache"))
                    bytesFisicos=kvFp8
                        ? f3_qsahc::kv_fp8_bytes_totais_banco(paginasPool)
                        : (uint64_t(paginasPool)*16ull*uint64_t(dimensoes_modelo::ATENCAO_DIM_KV)*2ull);
                else if(termina(ligacao.nome,".compressed_key_cache"))
                    bytesFisicos=uint64_t(paginasPool)*4ull*uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA)*2ull;
            }
        }
        conferir_faixa_draft_prefill(endereco,bytesFisicos);
        resultado.faixas.push_back({endereco,bytesFisicos});
        if(ligacao.nome=="global.hyper_connection_mixer.hyper_input") {
            if(residuo) throw std::runtime_error("duplicate draft-prefill residual");
            resultado.buffer_residuos=ligacao.buffer;resultado.endereco_residuos=endereco;residuo=true;
        }
        if(ligacao.categoria!="estado") continue;
        bool par=false;
        for(const auto& original:ligacoes_m1) if(original.nome==ligacao.nome) {
            if(par || original.categoria!="estado" || original.tipo!=ligacao.tipo ||
               original.elementos!=ligacao.elementos || original.bytes!=ligacao.bytes ||
               enderecos_m1.at(original.buffer)!=endereco)
                throw std::runtime_error("draft-prefill cache does not share the M1 address: "+ligacao.nome);
            par=true;
        }
        if(!par) throw std::runtime_error("draft-prefill cache without an M1 pair: "+ligacao.nome);
    }
    if(!residuo) throw std::runtime_error("draft-prefill without an HC destination");
    for(size_t i=0;i<resultado.faixas.size();++i)
        for(size_t j=i+1;j<resultado.faixas.size();++j)
            if(sobrepoe_draft_prefill(resultado.faixas[i],resultado.faixas[j]))
                throw std::runtime_error("overlapping draft-prefill prefix bindings");
    return resultado;
}

/** @llmdoc Executor síncrono de prefixo; nunca executa cabeça/MoE ou target. */
struct ExecutorDraftPrefillMTP {
    /** @return void @llmdoc Não possui nem libera estados GPU. */
    virtual ~ExecutorDraftPrefillMTP()=default;
    /**
     * Executa uma microjanela exata sobre os mesmos quatro caches do draft M1.
     * @param tokens IDs originais da faixa
     * @param comprimentos posições anteriores ao deslocamento RoPE +1
     * @param fonte resíduo real em exatamente uma origem HOST ou GPU
     * @return void
     * @throws std::runtime_error erro de contrato, cópia ou execução
     * @llmdoc Na volta o dispositivo concluiu; erro invalida a sessão do caller,
     *   sem tentar rollback dos caches parcialmente escritos.
     */
    virtual void executar(const std::vector<int32_t>& tokens,const std::vector<int32_t>& comprimentos,
                          const FonteResiduoDraftMTP& fonte)=0;
    /**
     * Enfileira uma microjanela no lote aberto, sem esperar o dispositivo.
     * @param tokens IDs originais I32[quantidade], em memória HOST estável até o lote concluir
     * @param comprimentos posições anteriores ao deslocamento RoPE +1, I32[quantidade], estáveis até o lote concluir
     * @param quantidade M exato da forma (forma_draft_prefill_valida)
     * @param fonte resíduo real em exatamente uma origem; a HOST também estável até o lote concluir
     * @return void
     * @throws std::runtime_error executor sem lote assíncrono, contrato ou enfileiramento recusado
     * @llmdoc Mesmas escritas e mesmo programa do executar, na mesma ordem, só que enfileirados: a conclusão e a
     *   auditoria ficam no LoteDraftPrefillMTP::concluir. O padrão recusa explicitamente.
     */
    virtual void enfileirar(const int32_t* tokens,const int32_t* comprimentos,uint32_t quantidade,
                            const FonteResiduoDraftMTP& fonte) {
        (void)tokens;(void)comprimentos;(void)quantidade;(void)fonte;
        throw std::runtime_error("draft-prefill executor without batch enqueueing");
    }
};

/** @llmdoc Cópias HOST estáveis do bloco (memória fixada do lote), vivas até LoteDraftPrefillMTP::concluir. */
struct VistaLoteDraftPrefillMTP {
    const int32_t* tokens=nullptr;        ///< I32[tokens do plano], mesma indexação de PlanoDraftPrefillMTP::tokens
    const int32_t* comprimentos=nullptr;  ///< I32[tokens do plano], comprimento da linha de cada token
    const float* anterior=nullptr;        ///< F32[10240] da fronteira; nulo em p0
};

/**
 * Resultado da conclusão de um lote de replays do draft-prefill ou do decode MTP.
 *
 * @llmdoc relancavel = true só num TIMEOUT que o dispositivo julgou relançável (mk_lote_concluir_recuperavel): os
 *   lançamentos antes de `lancamento` concluíram, ele e os seguintes não publicaram nada além das tarefas repetíveis
 *   do falho.
 */
struct FalhaLoteMTP {
    bool relancavel=false;
    uint32_t lancamento=0;   ///< ordinal do lançamento falho na ordem de enfileiramento
    uint32_t erro=0;         ///< ErroRuntime do lançamento falho
    uint32_t lancamentos=0;  ///< lançamentos que o dispositivo contou no lote
};

/** @llmdoc Relançamentos SEGUIDOS SEM AVANÇO por TIMEOUT de um mesmo lote: o mesmo limite do mk_replay síncrono. */
constexpr uint32_t RELANCAMENTOS_LOTE_MAXIMOS=3;

/**
 * Conclui um lote e, num TIMEOUT relançável, refaz a partir do lançamento falho até RELANCAMENTOS_LOTE_MAXIMOS
 * relançamentos seguidos sem avanço.
 *
 * @tparam Concluir função sem argumentos que fecha o lote aberto e devolve FalhaLoteMTP
 * @tparam Contar função sem argumentos que devolve os lançamentos que o HOST enfileirou no lote aberto
 * @tparam Descrever função (ordinal no lote) que devolve o nome do lançamento para o registro
 * @tparam Refazer função (ordinal no lote) que abre um lote novo e enfileira de novo o falho e os seguintes
 * @param dono complemento das mensagens de erro ("do decode MTP", "do draft-prefill")
 * @param nome nome do lote no registro
 * @param concluir fecha o lote
 * @param contar lançamentos do HOST no lote aberto
 * @param descrever nome do lançamento
 * @param refazer novo envio a partir do ordinal
 * @return void
 * @throws std::runtime_error erro não relançável (de concluir), contagem do dispositivo diferente da do HOST ou
 *   TIMEOUT que persiste depois de RELANCAMENTOS_LOTE_MAXIMOS relançamentos seguidos sem avanço
 * @llmdoc Regra única dos lotes MTP (decode e draft-prefill): os lançamentos anteriores à falha concluíram e ficam; o
 *   falho e os seguintes (pulados pelo latch, sem efeito além das tarefas repetíveis do falho) voltam num lote novo,
 *   na mesma ordem e com as mesmas entradas. Uma linha `RELANCAMENTO-TF lote=<nome> tentativa=<n>` por relançamento
 *   (`tentativa` conta o lote inteiro; `sem_avanco` conta os seguidos que o limite julga), terminada pelo carimbo
 *   `hora=… HOST_ns=…` (carimbo_parede_HOST), que casa o relançamento com os eventos do Windows e com os HOST_ns do
 *   perfil (FALHA-E3-DPU: a linha antiga não tinha hora). O carimbo só lê relógios, depois da cerca do lote.
 *   No lote justaposto da B4 esta é também a linha HOST de cada vaga depois de um RELANCAMENTO-RESIDENCIA do lote
 *   real (o coordenador traduz a falha para os ordinais de cada vaga e o laço dela passa por aqui).
 *   O limite vale para relançamentos seguidos SEM AVANÇO: o lote refeito que falha de novo no próprio lançamento 0
 *   (o mesmo que já tinha falhado) soma; o que falha num lançamento posterior concluiu pelo menos um e zera a conta.
 *   Antes o limite era do lote inteiro, e o draft-prefill unificado (4 blocos, ~140 lançamentos num lote, r101)
 *   morria com eventos de residência independentes e já recuperados (962: 13/140, 19/127, 20/108, 63/88). Continua
 *   finito: cada relançamento com avanço encurta o resto do lote em pelo menos um lançamento, e entre dois deles há
 *   no máximo RELANCAMENTOS_LOTE_MAXIMOS sem avanço.
 */
template<class Concluir,class Contar,class Descrever,class Refazer>
inline void concluir_lote_com_relancamento(const char* dono,const char* nome,Concluir concluir,Contar contar,
                                           Descrever descrever,Refazer refazer) {
    uint32_t semAvanco=0;
    for(uint32_t tentativa=1;;++tentativa) {
        const FalhaLoteMTP falha=concluir();
        if(!falha.relancavel) return;
        const size_t enfileirados=contar();
        if(falha.lancamentos!=enfileirados || falha.lancamento>=enfileirados)
            throw std::runtime_error(std::string("batch ")+dono+": device launches do not match the HOST stages");
        // O 1º concluir é o lote original: falhar no lançamento 0 dele não é relançamento repetido.
        semAvanco=(tentativa>1 && falha.lancamento==0) ? semAvanco+1 : 1;
        if(semAvanco>RELANCAMENTOS_LOTE_MAXIMOS)
            throw std::runtime_error(std::string("batch ")+dono+" "+nome+": TIMEOUT error="+std::to_string(falha.erro)+
                                     " persists after "+std::to_string(RELANCAMENTOS_LOTE_MAXIMOS)+
                                     " consecutive relaunches without progress");
        const std::string etapa=descrever(falha.lancamento);
        const std::string carimbo=carimbo_parede_HOST();
        std::fprintf(stderr,"RELAUNCH-TF batch=%s attempt=%u without_progress=%u launch=%u/%u stage=%s redo=%zu "
                     "error=%u %s\n",nome,tentativa,semAvanco,falha.lancamento,falha.lancamentos,etapa.c_str(),
                     enfileirados-falha.lancamento,falha.erro,carimbo.c_str());
        std::fflush(stderr);
        refazer(falha.lancamento);
    }
}

/** @llmdoc Fronteira do lote assíncrono: um início, N enfileiramentos ordenados, uma cerca e uma auditoria. */
struct LoteDraftPrefillMTP {
    /** @return void @llmdoc Destruição virtual; o dono conclui o lote antes. */
    virtual ~LoteDraftPrefillMTP()=default;
    /**
     * Copia as entradas do bloco para memória estável do lote e abre o lote no dispositivo.
     * @param tokens IDs do plano
     * @param comprimentos comprimento por token do plano (mesmo tamanho)
     * @param anterior hidden HOST da fronteira ou nulo
     * @return VistaLoteDraftPrefillMTP ponteiros estáveis até concluir
     * @throws std::runtime_error lote já aberto, capacidade excedida ou abertura recusada
     * @llmdoc Nenhum lançamento aqui; só cópia HOST e conferência única do latch.
     */
    virtual VistaLoteDraftPrefillMTP iniciar(const std::vector<int32_t>& tokens,
                                             const std::vector<int32_t>& comprimentos,const float* anterior)=0;
    /**
     * Copia as entradas de mais um bloco para o segmento seguinte da memória estável do lote já aberto.
     * @param tokens IDs do plano do bloco
     * @param comprimentos comprimento por token do plano (mesmo tamanho)
     * @param anterior hidden HOST da fronteira do bloco ou nulo
     * @return VistaLoteDraftPrefillMTP ponteiros estáveis até concluir, num segmento disjunto dos anteriores
     * @throws std::runtime_error lote fechado, segmentos esgotados, capacidade excedida ou lote sem anexação
     * @llmdoc DRAFT-PREFILL-UNIDO: nenhum lançamento e nenhuma chamada HIP; cada bloco tem o próprio segmento, então a
     *   cópia H2D da fronteira de um bloco nunca lê bytes reescritos por outro antes da cerca. O padrão recusa.
     */
    virtual VistaLoteDraftPrefillMTP anexar(const std::vector<int32_t>& tokens,
                                            const std::vector<int32_t>& comprimentos,const float* anterior) {
        (void)tokens;(void)comprimentos;(void)anterior;
        throw std::runtime_error("draft-prefill batch without appended blocks");
    }
    /**
     * Uma cerca e a auditoria do lote inteiro, com o TIMEOUT relançável devolvido em vez de lançado.
     * @return FalhaLoteMTP relancavel = false no lote concluído sem erro; true com o ordinal da microjanela a refazer
     *   quando o lote parou num TIMEOUT_FILA/TIMEOUT_RESIDENCIA relançável (latch rearmado, capturas válidas)
     * @throws std::runtime_error erro não relançável de qualquer microjanela (latch), controle/visitas do último
     *   lançamento de cada captura ou cerca
     * @llmdoc Sempre fecha o lote, também em erro; na volta o dispositivo concluiu tudo o que foi enfileirado. A regra
     *   de relançamento é a do replay síncrono (relancamento_seguro); refazer cabe a enfileirar_draft_prefill_mtp.
     */
    virtual FalhaLoteMTP concluir()=0;
    /** @return double intervalo GPU (hipEvent) do último lote concluído, em ms @llmdoc Medida, não estimativa. */
    virtual double ultimo_GPU_ms() const=0;
};

/**
 * Confere plano, fonte e formas antes de qualquer lançamento.
 * @param plano plano íntegro devolvido por planejar_draft_prefill_mtp
 * @param residuos_alvo endereço GPU F32[tokens.size(),10240], pré-HCfinal
 * @param anterior hidden alvo do último token do bloco anterior; nullptr em p0
 * @param executores formas exatas 1..8 e as formas largas registradas
 * @return void
 * @throws std::runtime_error plano/fonte adulterado, janela fora da grade M8 ou executor exato ausente
 * @llmdoc Só metadados HOST; compartilhada pelos caminhos síncrono e em lote. Além da causalidade, confere a grade
 *   de que dependem os bits do KV: fora da fronteira M1, toda janela começa num token 1 + 8k do bloco e tem M
 *   múltiplo de 8, menos a última, que pode ser a cauda 1..7.
 */
inline void conferir_plano_draft_prefill(const PlanoDraftPrefillMTP& plano,uint64_t residuos_alvo,
                                       const float* anterior,
                                       const std::map<uint32_t,ExecutorDraftPrefillMTP*>& executores) {
    const uint64_t bytes_linha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
    if(plano.tokens.empty() || !residuos_alvo || residuos_alvo%alignof(float) ||
       plano.tokens.size()>(std::numeric_limits<uint64_t>::max()-residuos_alvo)/bytes_linha)
        throw std::runtime_error("invalid draft-prefill target HC source");
    uint64_t proximo=plano.janelas.empty() ? 1 : plano.janelas.front().inicio;
    if(proximo>1) throw std::runtime_error("draft-prefill omite prefixo causal");
    int64_t comprimento_anterior=-1;
    for(size_t k=0;k<plano.janelas.size();++k) {
        const auto& janela=plano.janelas[k];
        const auto it=executores.find(janela.quantidade);
        const bool fronteira=janela.linha_hidden<0;
        const bool ultima=k+1==plano.janelas.size();
        if(janela.inicio!=proximo || !forma_draft_prefill_valida(janela.quantidade) ||
           uint64_t(janela.inicio)+janela.quantidade>plano.tokens.size() ||
           janela.linha_hidden!=int64_t(janela.inicio)-1 || janela.primeiro_comprimento<0 ||
           int64_t(janela.primeiro_comprimento)+janela.quantidade>INT32_MAX ||
           (comprimento_anterior>=0 && janela.primeiro_comprimento!=comprimento_anterior) ||
           (fronteira && (!anterior || janela.quantidade!=1)) ||
           (!fronteira && ((janela.inicio-1)%8 || (janela.quantidade%8 && !ultima))) ||
           it==executores.end() || !it->second)
            throw std::runtime_error("invalid draft-prefill causal window/source/exact shape");
        proximo+=janela.quantidade;
        comprimento_anterior=int64_t(janela.primeiro_comprimento)+janela.quantidade;
    }
    if(proximo!=plano.tokens.size()) throw std::runtime_error("draft-prefill omite cauda causal");
}

/**
 * Consome o resíduo HC alvo retido pela F2, sem recomputar as densas do alvo.
 * @param plano plano íntegro devolvido por planejar_draft_prefill_mtp
 * @param residuos_alvo endereço GPU F32[tokens.size(),10240], pré-HCfinal
 * @param anterior hidden alvo do último token do bloco anterior; nullptr em p0
 * @param executores formas exatas do plano (1..8 e formas largas), todas com cache/tabela do draft M1
 * @return void
 * @throws std::runtime_error plano/fonte adulterado ou executor exato ausente
 * @llmdoc Caminho síncrono (prova e perfil amostrado): cada microjanela volta
 *   ao HOST concluída. Pré-valida todas as faixas e formas antes de lançar. O
 *   caller mantém ResultadoPrefill.residuoHC vivo até o retorno e publica
 *   controles F2 antes de liberar_residuo_prefill; só então pode reutilizar a
 *   arena. Esta função não altera target KV, GDN, PLE, anterior ou posição HOST.
 */
inline void executar_draft_prefill_mtp(const PlanoDraftPrefillMTP& plano,uint64_t residuos_alvo,
                                     const float* anterior,
                                     const std::map<uint32_t,ExecutorDraftPrefillMTP*>& executores) {
    conferir_plano_draft_prefill(plano,residuos_alvo,anterior,executores);
    const uint64_t bytes_linha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
    for(const auto& janela:plano.janelas) {
        std::vector<int32_t> tokens(plano.tokens.begin()+janela.inicio,
                                    plano.tokens.begin()+janela.inicio+janela.quantidade);
        std::vector<int32_t> comprimentos(janela.quantidade);
        for(uint32_t j=0;j<janela.quantidade;++j) comprimentos[j]=janela.primeiro_comprimento+int32_t(j);
        FonteResiduoDraftMTP fonte;
        if(janela.linha_hidden<0) fonte.hospedeiro=anterior;
        else fonte.dispositivo=residuos_alvo+uint64_t(janela.linha_hidden)*bytes_linha;
        executores.at(janela.quantidade)->executar(tokens,comprimentos,fonte);
    }
}

/**
 * Parede HOST de um lote do draft-prefill, separada entre o envio e a conclusão.
 * @llmdoc Medida pelo relógio do HOST (steady_clock), não estimativa: envio_ms é o enfileiramento das microjanelas
 *   (chamadas HIP de kernel de entradas, cópia e lançamento), conclusao_ms é a cerca e a auditoria do mk_lote_concluir mais os
 *   reenvios dos relançamentos. Envio grande com conclusão curta = custo de submissão no HOST; o inverso = espera
 *   pelo dispositivo.
 */
struct TemposDraftPrefillMTP {
    double envio_ms=0;           ///< primeiro enfileiramento do bloco inteiro
    double conclusao_ms=0;       ///< conclusão(ões), incluindo reenvio e conclusão de cada relançamento
    uint32_t relancamentos=0;    ///< relançamentos por TIMEOUT relançável deste bloco
};

/**
 * Enfileira todas as microjanelas do bloco num lote, sem voltar ao HOST entre elas.
 * @param plano plano íntegro devolvido por planejar_draft_prefill_mtp
 * @param residuos_alvo endereço GPU F32[tokens.size(),10240], pré-HCfinal
 * @param anterior hidden alvo do último token do bloco anterior; nullptr em p0
 * @param executores formas exatas do plano (1..8 e formas largas) com enfileiramento sobre os caches do draft M1
 * @param lote lote do dispositivo (memória HOST estável, cerca e auditoria únicas)
 * @return TemposDraftPrefillMTP parede HOST do envio e da conclusão do bloco
 * @throws std::runtime_error plano inválido, enfileiramento recusado, erro não relançável de qualquer microjanela na
 *   conclusão ou TIMEOUT que persiste depois de RELANCAMENTOS_LOTE_MAXIMOS relançamentos
 * @llmdoc Mesmos programas, mesmas entradas e mesma ordem causal do caminho síncrono: a escrita das entradas de cada
 *   janela (um kernel de entradas; cópias HIP só na fronteira HOST) e o seu lançamento vão para o stream único do
 *   lote, então a janela k+1 só escreve as entradas depois de a janela k terminar de lê-las. Cada janela é exatamente um lançamento, então o ordinal do lote é a janela. Num TIMEOUT
 *   relançável (concluir_lote_com_relancamento) um lote novo recebe as mesmas entradas na memória fixada e refaz a
 *   janela falha e as seguintes: as anteriores concluíram e ficam. Em erro no enfileiramento o lote é concluído
 *   antes de relançar a causa original, para o dispositivo não ler memória HOST ou resíduo já liberados; a falha
 *   secundária da conclusão não substitui a causa. O caller mantém residuoHC e anterior vivos até o retorno. Os
 *   relógios só cercam as chamadas existentes: nenhuma cópia, lançamento ou ordem muda por causa deles.
 */
inline TemposDraftPrefillMTP enfileirar_draft_prefill_mtp(const PlanoDraftPrefillMTP& plano,uint64_t residuos_alvo,
                                       const float* anterior,
                                       const std::map<uint32_t,ExecutorDraftPrefillMTP*>& executores,
                                       LoteDraftPrefillMTP& lote) {
    conferir_plano_draft_prefill(plano,residuos_alvo,anterior,executores);
    const uint64_t bytes_linha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
    std::vector<int32_t> comprimentos(plano.tokens.size());
    for(const auto& janela:plano.janelas)
        for(uint32_t j=0;j<janela.quantidade;++j) comprimentos[janela.inicio+j]=janela.primeiro_comprimento+int32_t(j);
    size_t primeira=0;  // janela do plano que abre o lote aberto (ordinal 0 dele)
    /**
     * Abre um lote e enfileira as janelas a partir de uma delas, na ordem do plano.
     * @param inicio índice da primeira janela a enfileirar
     * @return void
     * @throws std::runtime_error abertura ou enfileiramento recusado (o lote já aberto é concluído antes)
     * @llmdoc Único caminho de envio, usado no primeiro envio e no refazer: as entradas vêm da memória fixada
     *   reescrita com os mesmos bytes do plano.
     */
    const auto enfileirar_desde=[&](size_t inicio) {
        const auto vista=lote.iniciar(plano.tokens,comprimentos,anterior);
        primeira=inicio;
        try {
            for(size_t k=inicio;k<plano.janelas.size();++k) {
                const auto& janela=plano.janelas[k];
                FonteResiduoDraftMTP fonte;
                if(janela.linha_hidden<0) fonte.hospedeiro=vista.anterior;
                else fonte.dispositivo=residuos_alvo+uint64_t(janela.linha_hidden)*bytes_linha;
                executores.at(janela.quantidade)->enfileirar(vista.tokens+janela.inicio,vista.comprimentos+janela.inicio,
                                                             janela.quantidade,fonte);
            }
        } catch(...) {
            try { (void)lote.concluir(); } catch(...) {}
            throw;
        }
    };
    TemposDraftPrefillMTP tempos;
    /**
     * Parede HOST desde um instante, em ms.
     * @param inicio instante do steady_clock
     * @return double milissegundos decorridos
     * @llmdoc Só relógio do HOST.
     */
    const auto ms_desde_inicio=[](std::chrono::steady_clock::time_point inicio) {
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inicio).count();
    };
    const auto inicioEnvio=std::chrono::steady_clock::now();
    enfileirar_desde(0);
    tempos.envio_ms=ms_desde_inicio(inicioEnvio);
    const auto inicioConclusao=std::chrono::steady_clock::now();
    concluir_lote_com_relancamento("of the draft-prefill","draft-prefill",
        [&] { return lote.concluir(); },
        [&] { return plano.janelas.size()-primeira; },
        [&](uint32_t ordinal) { return "janela_M"+std::to_string(plano.janelas.at(primeira+ordinal).quantidade); },
        [&](uint32_t ordinal) { ++tempos.relancamentos;enfileirar_desde(primeira+ordinal); });
    tempos.conclusao_ms=ms_desde_inicio(inicioConclusao);
    return tempos;
}

/** @llmdoc DRAFT-PREFILL-UNIDO: um bloco do lote único; plano, resíduo e anterior vivos até o retorno. */
struct BlocoDraftPrefillUnidoMTP {
    const PlanoDraftPrefillMTP* plano=nullptr;  ///< plano íntegro do bloco
    uint64_t residuo=0;                         ///< endereço GPU F32[tokens,10240] do resíduo HC alvo do bloco
    const float* anterior=nullptr;              ///< hidden alvo da fronteira; nulo em p0
};

/**
 * Acrescenta os sub-blocos de uma chamada do alvo à lista de blocos do draft-prefill, em ordem causal.
 * @param blocos lista que recebe um bloco por sub-bloco
 * @param planos planos por sub-bloco, com os anteriores já lidos
 * @param residuo endereço GPU F32[linhas,10240] do resíduo da chamada (cedido ou cópia estacionada)
 * @param anteriorPrimeiro hidden alvo da fronteira do primeiro sub-bloco; nulo em p0
 * @return void
 * @throws std::runtime_error planos sem linhas iniciais ou anteriores na quantidade dos sub-blocos
 * @llmdoc Os ponteiros apontam para dentro de planos, que precisa ficar vivo até o retorno do draft.
 */
inline void anexar_subblocos_draft_prefill(std::vector<BlocoDraftPrefillUnidoMTP>& blocos,
    const PlanoDraftPrefillSubblocosMTP& planos,uint64_t residuo,const float* anteriorPrimeiro) {
    if(planos.planos.empty() || planos.linhasIniciais.size()!=planos.planos.size() ||
       planos.anteriores.size()+1!=planos.planos.size())
        throw std::runtime_error("sub-block draft-prefill without complete initial or previous rows");
    const uint64_t bytes_linha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
    for(size_t k=0;k<planos.planos.size();++k)
        blocos.push_back({&planos.planos[k],residuo+uint64_t(planos.linhasIniciais[k])*bytes_linha,
                          k ? planos.anteriores[k-1].data() : anteriorPrimeiro});
}

/**
 * Enfileira os draft-prefill de vários blocos, em ordem causal, num único lote (uma cerca e uma auditoria).
 * @param blocos blocos na ordem causal da requisição
 * @param executores formas exatas dos planos com enfileiramento sobre os caches do draft M1
 * @param lote lote do dispositivo com anexação de blocos (LoteDraftPrefillMTP::anexar)
 * @return TemposDraftPrefillMTP parede HOST do envio e da conclusão do lote único
 * @throws std::runtime_error lista vazia, plano inválido, anexação ou enfileiramento recusado, erro não relançável na
 *   conclusão ou TIMEOUT que persiste depois de RELANCAMENTOS_LOTE_MAXIMOS relançamentos
 * @llmdoc Os mesmos lançamentos, com as mesmas entradas e na mesma ordem do laço de enfileirar_draft_prefill_mtp por
 *   bloco: entre os lotes por bloco não havia operação de dispositivo, e o stream único já ordena a janela k+1 depois
 *   da k também através da fronteira entre blocos. O que sai: a cerca, a auditoria e a abertura de cada bloco menos
 *   uma. Todos os planos são conferidos antes do primeiro lançamento. O ordinal do lote é a janela na ordem global
 *   (bloco, janela); num TIMEOUT relançável um lote novo recebe de novo as entradas do bloco da janela falha e dos
 *   seguintes (cada um no seu segmento) e refaz a janela falha e as seguintes; as anteriores concluíram e ficam.
 */
inline TemposDraftPrefillMTP enfileirar_drafts_prefill_unidos_mtp(const std::vector<BlocoDraftPrefillUnidoMTP>& blocos,
                                       const std::map<uint32_t,ExecutorDraftPrefillMTP*>& executores,
                                       LoteDraftPrefillMTP& lote) {
    if(blocos.empty()) throw std::runtime_error("joined draft-prefill without blocks");
    const uint64_t bytes_linha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
    std::vector<std::vector<int32_t>> comprimentos(blocos.size());
    std::vector<std::pair<size_t,size_t>> ordem;  // (bloco, janela) na ordem global do lote
    for(size_t b=0;b<blocos.size();++b) {
        const auto& bloco=blocos[b];
        if(!bloco.plano) throw std::runtime_error("joined draft-prefill with a block without a plan");
        conferir_plano_draft_prefill(*bloco.plano,bloco.residuo,bloco.anterior,executores);
        comprimentos[b].resize(bloco.plano->tokens.size());
        for(size_t k=0;k<bloco.plano->janelas.size();++k) {
            const auto& janela=bloco.plano->janelas[k];
            for(uint32_t j=0;j<janela.quantidade;++j)
                comprimentos[b][janela.inicio+j]=janela.primeiro_comprimento+int32_t(j);
            ordem.push_back({b,k});
        }
    }
    size_t primeira=0;  // ordinal global que abre o lote aberto (ordinal 0 dele)
    /**
     * Abre um lote, copia as entradas dos blocos a partir do da janela global `inicio` e enfileira desde ela.
     * @param inicio ordinal global da primeira janela a enfileirar
     * @return void
     * @throws std::runtime_error abertura, anexação ou enfileiramento recusado (o lote já aberto é concluído antes)
     * @llmdoc Único caminho de envio, usado no primeiro envio e no refazer, como em enfileirar_draft_prefill_mtp.
     */
    const auto enfileirar_desde=[&](size_t inicio) {
        const size_t primeiroBloco=ordem.at(inicio).first;
        std::vector<VistaLoteDraftPrefillMTP> vistas(blocos.size());
        vistas[primeiroBloco]=lote.iniciar(blocos[primeiroBloco].plano->tokens,comprimentos[primeiroBloco],
                                           blocos[primeiroBloco].anterior);
        primeira=inicio;
        try {
            for(size_t b=primeiroBloco+1;b<blocos.size();++b)
                vistas[b]=lote.anexar(blocos[b].plano->tokens,comprimentos[b],blocos[b].anterior);
            for(size_t g=inicio;g<ordem.size();++g) {
                const auto& bloco=blocos[ordem[g].first];
                const auto& vista=vistas[ordem[g].first];
                const auto& janela=bloco.plano->janelas[ordem[g].second];
                FonteResiduoDraftMTP fonte;
                if(janela.linha_hidden<0) fonte.hospedeiro=vista.anterior;
                else fonte.dispositivo=bloco.residuo+uint64_t(janela.linha_hidden)*bytes_linha;
                executores.at(janela.quantidade)->enfileirar(vista.tokens+janela.inicio,vista.comprimentos+janela.inicio,
                                                             janela.quantidade,fonte);
            }
        } catch(...) {
            try { (void)lote.concluir(); } catch(...) {}
            throw;
        }
    };
    TemposDraftPrefillMTP tempos;
    const auto inicioEnvio=std::chrono::steady_clock::now();
    enfileirar_desde(0);
    tempos.envio_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inicioEnvio).count();
    const auto inicioConclusao=std::chrono::steady_clock::now();
    concluir_lote_com_relancamento("of the draft-prefill","draft-prefill-unido",
        [&] { return lote.concluir(); },
        [&] { return ordem.size()-primeira; },
        [&](uint32_t ordinal) {
            const auto& [b,k]=ordem.at(primeira+ordinal);
            return "bloco"+std::to_string(b)+"_janela_M"+std::to_string(blocos[b].plano->janelas[k].quantidade);
        },
        [&](uint32_t ordinal) { ++tempos.relancamentos;enfileirar_desde(primeira+ordinal); });
    tempos.conclusao_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inicioConclusao).count();
    return tempos;
}
} // namespace megakernel::host_win
