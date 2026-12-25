/**
 * Laço de uma vaga do modo `serve_lote` dos Qwen, sem HIP.
 *
 * Responsabilidades:
 * - achar, no descritor ligado (estado_vaga_qwen_hip.h::Ligacao), os buffers que o host escreve ou lê por nome a cada
 *   passo (achar_buffers_serve) e os controles da GDN (ControlesGDN);
 * - prefill: cada linha `bloco` ou `passo` do prompt vai ao executor grande (ExecutorPrefillGrandeServe); o draft-prefill dos
 *   blocos intermediários fica estacionado e roda, em ordem causal, depois da resposta do último bloco
 *   (draft_prefill_bloco.h);
 * - a cada requisição nova (posição 0): páginas da QSA no pool, controle da GDN, contexto n-gram (EOS, EOS) e a zeragem
 *   dos estados, que o executor grande enfileira depois da frente da camada 0 do primeiro bloco;
 * - decode MTP (LoteDecodeMTP): enfileirar o passo (três drafts, verify com publicação, re-draft) em lotes de uma fila,
 *   com memória HOST fixada (AreaFixadaDecodeMTP) e uma cerca por lote; o hidden da âncora vai do verify para os drafts
 *   na GPU (HIDDEN-NA-GPU), os drafts do passo seguinte vão à GPU antes da resposta (DRAFTS-ANTECIPADOS), com as
 *   entradas do verify que não dependem deles (ENTRADAS-VERIFY-ANTECIPADAS), e com uma vaga o re-draft vai no mesmo
 *   lançamento desses drafts (REDRAFT-FUNDIDO);
 * - com uma vaga sozinha, o passo de T = 8 (Prompt Lookup, DFlash2 ou drafts neurais K = 7);
 * - geração por `passo` (log-probabilidades): o mesmo verify, sem drafts, com só a âncora comprometida;
 * - cauda guiada da cabeça podada (registrar_cabeca_texto): anotar os tokens do prompt e entregá-los ao host no primeiro
 *   `mtp`, antes de qualquer lançamento de drafts da requisição;
 * - KVPREFIXO: guardar, no último múltiplo de 2048 do prompt e perto do fim dele, os estados de sequência que não são
 *   indexados pela posição (GuardaPrefixoServe) e o estado HOST da posição, e abrir uma requisição seguinte a partir
 *   dele ou de um nó da árvore Radix (retomar_prefixo, retomar_prefixo_externo);
 * - VISAO-PREFILL: publicar, antes da primeira linha de uma requisição com imagens, a origem dos vetores e as posições
 *   do M-RoPE por slot e os vetores (PublicadorMultimodalServe), ligados aos executores do prefill até o `fim`.
 *
 * O protocolo de linhas é do lote (lote_justaposto.h); a parte HIP é dos executores (mk395_host.cpp e executor_*_hip.h).
 *
 * @package megakernel.host_win
 * @llmdoc Estados GPU são compartilhados por nome, tipo e elementos exatos entre as formas. LacoServeMTP exige target M1,
 *   verify M4 e draft M1. Engram usa contexto I64 [2] e inícios I32 [2] = [0,M]. Recusa limpa (RecusaProtocolo) só na
 *   linha que abriria uma requisição, antes de qualquer mudança de estado; toda outra divergência é exceção fatal, e o
 *   chamador encerra o processo.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include "../native/gfx1151/amostragem_estocastica_m16.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "laco_tokens.h"
#include "logprobs_host.h"
#include "estado_vaga_qwen_hip.h"
#include "draft_prefill_bloco.h"
#include "multimodal_requisicao.h"
#include "../native/gfx1151/prefill_grande/multimodal_prefill.h"
#include "marca_sequencia.h"
#include "lookup_draft.h"
#include "../native/gfx1151/dimensoes_modelo.h"

namespace megakernel::host_win {

constexpr uint32_t ENGRAM_CABECAS=uint32_t(dimensoes_modelo::ENGRAM_CABECAS), ENGRAM_LARGURA=uint32_t(dimensoes_modelo::ENGRAM_LARGURA);

/**
 * Recusa limpa de uma linha do protocolo: a validação falhou antes de qualquer mudança de estado do motor ou da GPU.
 * @llmdoc Só nasce de validações puras (leitura da linha, ordem e contexto, validar_forma e validar_linha_M8B do
 *   executor grande, validar_forma e validar_sequencia_M8B do plug E3) feitas com a requisição ainda fechada e sem
 *   nada pendente. O protocolo do lote a captura e responde `recusado_seq`; qualquer outra
 *   exceção continua fatal. Fora desse ponto ninguém a lança: se escapar até o main, é um runtime_error comum.
 */
class RecusaProtocolo final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * Erro de integração do HOST: uma camada chamou outra fora do contrato (por exemplo, a fachada NPU do lote chamada
 * por uma vaga que não é a dona da requisição NPU aberta, sessao_NPU_lote.h).
 * @llmdoc Sempre fatal: o validar_recusavel o deixa passar sem convertê-lo em RecusaProtocolo, então ele nunca vira
 *   `recusado`/`recusado_seq`, nem na primeira linha de uma requisição.
 */
class ErroIntegracao final : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

/**
 * Motivo da recusa em ASCII imprimível, numa linha só.
 * @param motivo texto da validação (UTF-8, pode ter acentos do português)
 * @return std::string motivo com letras acentuadas trocadas pela letra base, outros bytes fora do ASCII por `?` e
 *   controles por espaço
 * @llmdoc O condutor HTTP lê a resposta do protocolo como ASCII (real.py decodifica com "ascii"); um acento na
 *   resposta viraria erro de decodificação do lado dele.
 */
inline std::string motivo_ASCII_recusa(const std::string& motivo) {
    // Segundo byte das letras latinas de dois bytes iniciadas por 0xC3 (U+00C0..U+00FF), na ordem do Unicode.
    static constexpr char BASE_C3[65]="AAAAAAACEEEEIIIIDNOOOOOxOUUUUYTsaaaaaaaceeeeiiiidnooooo/ouuuuyty";
    std::string saida;
    for(size_t i=0;i<motivo.size();++i) {
        const unsigned char c=static_cast<unsigned char>(motivo[i]);
        if(c>=0x20 && c<0x7F) saida.push_back(char(c));
        else if(c<0x20 || c==0x7F) saida.push_back(' ');
        else if(c==0xC3 && i+1<motivo.size() && (static_cast<unsigned char>(motivo[i+1])&0xC0)==0x80) {
            saida.push_back(BASE_C3[static_cast<unsigned char>(motivo[i+1])-0x80]);
            ++i;
        } else if(c>=0xC0) {
            saida.push_back('?');
            while(i+1<motivo.size() && (static_cast<unsigned char>(motivo[i+1])&0xC0)==0x80) ++i;
        } else saida.push_back('?');
    }
    return saida;
}

/**
 * Publica a resposta `recusado <motivo>` no protocolo e a linha `recusa_protocolo` no stderr.
 * @param saida transporte do protocolo
 * @param motivo texto da validação que recusou
 * @return void
 * @throws std::runtime_error protocolo fechado (fprintf negativo ou fflush com erro)
 * @llmdoc Uma linha e um flush, como as demais respostas. A linha do stderr diz que a recusa saiu sem mudança de
 *   estado, para a prova e para o condutor.
 */
inline void responder_recusa(std::FILE* saida,const std::string& motivo) {
    const std::string texto=motivo_ASCII_recusa(motivo);
    std::fprintf(stderr,"recusa_protocolo estado=sem_mudanca motivo=\"%s\"\n",texto.c_str());
    std::fflush(stderr);
    if(std::fprintf(saida,"recusado %s\n",texto.c_str())<0 || std::fflush(saida))
        throw std::runtime_error("protocol closed while publishing the refusal");
}

/**
 * Roda validações puras e, se pedido, troca a falha delas por RecusaProtocolo.
 * @tparam Validacao callable sem argumentos que só lê a linha e metadados
 * @param recusavel verdadeiro só com a requisição fechada e nada pendente (nenhum estado mudou até aqui)
 * @param validacao as validações
 * @return void
 * @throws RecusaProtocolo falha de validação com recusavel verdadeiro
 * @throws ErroIntegracao erro de integração, com recusavel verdadeiro ou falso (nunca convertido)
 * @throws std::exception a falha original com recusavel falso
 * @llmdoc Quem chama garante que a validação não muda estado; aqui só se escolhe o tipo da exceção. ErroIntegracao
 *   atravessa sem conversão: erro de integração é fatal mesmo na primeira linha.
 */
template<class Validacao>
void validar_recusavel(bool recusavel,Validacao&& validacao) {
    if(!recusavel) { validacao(); return; }
    try { validacao(); }
    catch(const RecusaProtocolo&) { throw; }
    catch(const ErroIntegracao&) { throw; }
    catch(const std::exception& e) { throw RecusaProtocolo(e.what()); }
}

/** O prefixo guardado (KVPREFIXO) termina sempre no fim de uma página da QSA. */
constexpr int32_t SUBBLOCO_PREFIXO_GUARDADO=16;

/**
 * Maior deslocamento, além da posição da âncora p, que um passo MTP grava ou lê nos caches da QSA.
 * @llmdoc O verify M4 grava e lê o alvo em p..p+3 (comprimentos p+j, montar_entradas_verify); os drafts d1..d3 gravam e
 *   leem o draft em p−1..p+1 (comprimento p−1, enfileirar_drafts); o re-draft de k = n−1 linhas grava p..p+n−2; os
 *   drafts antecipados do passo seguinte, com a âncora em p' = p+n e n ≤ 4, gravam e leem o draft até p'+1 = p+5
 *   (antecipar_drafts_seguintes). Nenhum corpo da QSA lê posição acima do comprimento da linha, então o maior índice
 *   tocado no passo é p+5.
 */
constexpr uint32_t ZERAGEM_FOLGA_MTP=5;

/**
 * Alcance de uma requisição: as posições [0, alcance) dos caches da QSA que ela pode tocar.
 * @param total tokens do prompt declarados no `entrar`
 * @param maximo tokens de saída declarados no `entrar`
 * @param contexto tokens por vaga (capacidade dos caches)
 * @return uint32_t total + maximo + ZERAGEM_FOLGA_MTP arredondado para cima a 16 (a página da QSA); 0 quando isso
 *   alcança o contexto (a vaga usa o contexto inteiro)
 * @throws std::runtime_error total ou máximo nulos, contexto que não é múltiplo de 16 ou prompt e saída acima dele
 * @llmdoc As posições da requisição são 0..total+maximo−1; toda âncora de passo MTP é um token já gerado, logo
 *   p ≤ total+maximo−1 e o maior índice tocado é p+ZERAGEM_FOLGA_MTP < alcance. O laço confere essa conta a cada
 *   passo (LacoServeMTP::mtp e passo) e falha com erro explícito se o servidor passar dela.
 */
inline uint32_t calcular_alcance_zeragem(uint32_t total,uint32_t maximo,uint32_t contexto) {
    if(!total || !maximo || !contexto || contexto%QSA_TOKENS_PAGINA || uint64_t(total)+maximo>contexto)
        throw std::runtime_error("zeroing range with prompt, output or context outside the contract");
    const uint64_t bruto=uint64_t(total)+maximo+ZERAGEM_FOLGA_MTP;
    const uint64_t arredondado=(bruto+QSA_TOKENS_PAGINA-1)/QSA_TOKENS_PAGINA*QSA_TOKENS_PAGINA;
    return arredondado>=contexto ? 0u : uint32_t(arredondado);
}

/**
 * Lado do dispositivo do prefixo guardado (KVPREFIXO): banco com a cópia dos estados de sequência do alvo que não são
 * indexados pela posição.
 * @llmdoc Os caches da QSA (k, v, raw e compressed, do alvo e do draft) ficam fora: as linhas abaixo do prefixo não
 *   mudam depois de escritas e as de cima são reescritas pela requisição seguinte antes de qualquer leitura (os corpos
 *   da QSA só leem até o comprimento da linha). Entram os estados de recorrência da GDN (anel da conv, checkpoint,
 *   registros, erro e decaimento), o estado da conv do PLE e o rascunho do MoE do alvo, que mudam a cada linha.
 *   Implementada pelo GuardaPrefixoHIP.
 */
struct GuardaPrefixoServe {
    virtual ~GuardaPrefixoServe()=default;
    /**
     * Copia os estados vivos para o banco do prefixo, com o dispositivo parado antes e depois da cópia.
     * @return void
     * @throws std::runtime_error falha do dispositivo
     */
    virtual void guardar()=0;
    /**
     * Enfileira no fluxo nulo, sem esperar, a cópia de estados vivos de uma camada para o banco do prefixo.
     * @param camada índice da camada do alvo
     * @param PLE verdadeiro copia o histórico da PLE da camada; falso, os estados da recorrência
     * @param emEspera verdadeiro copia para o banco de espera, comum às vagas, que promover_espera leva ao da vaga
     * @return void
     * @throws std::runtime_error banco sem cópia por camada ou falha do dispositivo
     * @llmdoc Guarda no meio de uma linha: o executor do prefill grande a chama quando os estados estão na guarda. As
     *   cópias terminam com a cerca do próprio executar.
     */
    virtual void guardar_camada(uint32_t camada,bool PLE,bool emEspera) {
        (void)camada; (void)PLE; (void)emEspera;
        throw std::runtime_error("saved prefix bank without a per-layer copy");
    }
    /**
     * Copia o banco de espera para o banco da vaga e espera a cópia.
     * @return void
     * @throws std::runtime_error banco sem espera, espera sem estados desta vaga ou falha do dispositivo
     * @llmdoc A linha que passa pela fronteira de 2048 e pela guarda perto do fim guarda dois prefixos: o primeiro vai ao
     *   banco da vaga e à árvore Radix, e só então o segundo toma o lugar dele.
     */
    virtual void promover_espera() { throw std::runtime_error("saved prefix bank without a waiting copy"); }
    /**
     * Copia o banco do prefixo de volta para os estados vivos, antes do primeiro lançamento da requisição retomada.
     * @return void
     * @throws std::runtime_error banco nunca guardado ou falha do dispositivo
     */
    virtual void restaurar()=0;
};

/**
 * Recibo de uma guarda do prefixo no meio de uma linha do prefill grande.
 * @llmdoc O laço preenche `linhas`; o executar devolve o resto, e guardar_prefixo o consome junto com o hidden da linha
 *   G − 1.
 */
struct GuardaNoBlocoServe {
    uint32_t linhas=0;                                          ///< tokens da linha antes de G; 0 = sem guarda
    std::array<int64_t,2> contexto{};                           ///< contexto n-gram depois da linha G − 1
    std::vector<std::vector<std::array<int32_t,3>>> controles;  ///< ControlesGDN::Camada::estado em G
};

/**
 * Pedido das guardas do prefixo no meio de uma linha do prefill grande.
 * @llmdoc O laço preenche o banco e as linhas; o executar copia os estados de cada camada na passagem por cada guarda e
 *   devolve o que o HOST precisa para retomar dali: o contexto n-gram e os controles GDN depois de `linhas` tokens. Sem a
 *   fronteira, os estados do fim vão direto ao banco da vaga; com ela, ao de espera.
 */
struct GuardasNoBlocoServe {
    GuardaPrefixoServe* banco=nullptr;  ///< banco que recebe os estados
    GuardaNoBlocoServe fronteira;       ///< último múltiplo de 2048 do prompt, começo do último sub-bloco; opcional
    GuardaNoBlocoServe fim;             ///< guarda fina, perto do fim do prompt; obrigatória com a fronteira
};

/**
 * Pool paginado de KV da QSA comum às vagas, visto pelo laço (sem HIP).
 * @llmdoc Implementada por GerenciadorPoolPaginasQSA em pool_paginas_qsa_hip.h.
 */
struct PoolPaginasQSAServe {
    virtual ~PoolPaginasQSAServe()=default;
    virtual void preparar_vaga_fria(uint32_t vaga,uint32_t paginasAlcance)=0;
    virtual void preparar_vaga_prefixo_local(uint32_t vaga,uint32_t paginasAlcance)=0;
    virtual void liberar_vaga(uint32_t vaga)=0;
    virtual void fixar_prefixo_local(uint32_t vaga,uint32_t numPaginas)=0;
    virtual void soltar_prefixo_local(uint32_t vaga)=0;
    virtual const std::vector<int32_t>& tabela_vaga(uint32_t vaga) const=0;
};

/** Resultado de uma verificação adaptativa B1 T = 8 (100% δ = 0). */
struct ResultadoVerifyAdaptativoB1 {
    std::array<int32_t, 8> greedy{};
    std::array<int32_t, 8> saidas{};
    int32_t bonus = 0;          ///< 0..7 drafts aceitos
    int32_t comprometidos = 1;  ///< min(bonus + 1, limite_n) em 1..8
};

/**
 * Fronteira HOST sem HIP para o caminho adaptativo B1 (Prompt Lookup + drafts K ∈ {1, 7} + verify T = 8 δ = 0).
 * @llmdoc Mantém modo_serve.h livre de HIP (provas de CPU compilam intactas). Implementado por ExecutorAdaptativoB1HIP.
 */
struct ExecutorAdaptativoB1Serve {
    virtual ~ExecutorAdaptativoB1Serve() = default;
    /**
     * Enfileira o re-draft de n_redraft linhas (1..7) que mantém o KV causal do draft consistente.
     * @param tokens ids dos n_redraft tokens (copiados na chamada)
     * @param comprimentos posições KV de cada token (copiadas na chamada)
     * @param n_redraft quantidade de linhas (1..7)
     * @param hidden_gpu endereço GPU F32 [>=n_redraft][10240]
     * @return void
     * @llmdoc Não espera a GPU: o trabalho seguinte do passo entra atrás dele no mesmo fluxo. Entre duas chamadas tem de
     *   haver uma espera do fluxo (a do verify do passo), que libera o espelho fixado das entradas.
     */
    virtual void executar_redraft(const int32_t* tokens, const int32_t* comprimentos, int32_t n_redraft,
                                  uint64_t hidden_gpu) = 0;
    /**
     * Executa K ∈ {1, 7} passos especulativos neurais encadeados na GPU (1 hipGraph).
     * @param ancora token âncora
     * @param hidden_ancora_gpu endereço GPU F32[10240] (0 se hidden_ancora_host != nullptr)
     * @param hidden_ancora_host ponteiro HOST F32[10240] (usado somente quando hidden_ancora_gpu == 0)
     * @param comp_inicial posição KV do primeiro draft (posicao - 1)
     * @param k quantidade de drafts: 1 ou 7 (qualquer outro valor lança exceção)
     * @param saidas vetor destino de k tokens propostos
     * @param durante_gpu trabalho opcional de CPU executado entre o lançamento assíncrono e o hipStreamSynchronize
     * @return void
     */
    virtual void executar_drafts_k(int32_t ancora, uint64_t hidden_ancora_gpu, const float* hidden_ancora_host,
                                   int32_t comp_inicial, int32_t k, int32_t* saidas,
                                   const std::function<void()>& durante_gpu = {}) = 0;
    /**
     * Pré-aquece de forma síncrona e sem estado as páginas da tabela PLE para os 8 n-grams da âncora.
     * @param ancora token âncora
     * @param contexto_engram dois tokens anteriores à âncora
     * @return void
     */
    virtual void aquecer_engram_ancora(int32_t /*ancora*/, const std::array<int64_t, 2>& /*contexto_engram*/) {}
    /**
     * Executa verify T = 8 (V = 1, VALU δ = 0; com temperatura, o token é o do sorteio da posição) + publicação PLE/GDN +
     * re-draft das linhas aceitas + cópia da âncora.
     * @param tokens âncora + 7 propostas
     * @param contexto_engram dois tokens anteriores à âncora
     * @param posicao posição da âncora
     * @param controles_gdn controles {ini, w, modo, p} das 36 camadas GDN
     * @param limite_n máximo de tokens a comprometer (1..8)
     * @param destino_hidden_ancora endereço GPU de a4_.hidden (recebe linha comprometidos - 1 em [0])
     * @param amostragem configuração de amostragem estocástica da requisição (nullptr ou temperatura == 0 -> greedy δ = 0)
     * @return ResultadoVerifyAdaptativoB1 resultados validados
     * @llmdoc Volta com o re-draft e a cópia da âncora ainda na fila; concluir_pendente os espera.
     */
    virtual ResultadoVerifyAdaptativoB1 executar_verify_t8(
        const std::array<int64_t, 8>& tokens,
        const std::array<int64_t, 2>& contexto_engram,
        int32_t posicao,
        const std::vector<ControleGDN>& controles_gdn,
        int32_t limite_n,
        uint64_t destino_hidden_ancora,
        const megakernel::amostragem::ConfigAmostragemReq* amostragem = nullptr) = 0;
    /**
     * Espera o re-draft e a cópia da âncora que o último executar_verify_t8 deixou na fila.
     * @return void
     * @throws std::runtime_error erro HIP
     * @llmdoc Sem trabalho pendente não faz nada. O passo MTP seguinte não precisa dela (a fila já ordena); ela vale
     *   para o que não é passo MTP.
     */
    virtual void concluir_pendente() = 0;
};

/**
 * Fronteira HOST sem HIP para o proponente paralelo nativo DFlash2 (`T = 8` MXFP4 + cabeça podada + histerese
 * `DFlash2 ↔ MTP3` + captura contínua dos 5 taps HC + rewind SWA-2048).
 * @llmdoc Mantém `modo_serve.h` livre de HIP (testes CPU compilam intactos). Implementado por `ExecutorDFlash2HIP`.
 */
struct ExecutorDFlash2Serve {
    virtual ~ExecutorDFlash2Serve() = default;
    /** Reinicia estado lógico e cursor SWA-2048 para uma nova requisição aberta da posição 0. */
    virtual void resetar_requisicao() = 0;
    /** Encerra a requisição corrente preservando a janela válida do anel SWA-2048 para eventual retomada local. */
    virtual void encerrar_requisicao() = 0;
    /** Aplica rewind O(1) do anel SWA-2048 para `nova_pos` (multi-turn / retomada de prefixo / rejeição). */
    virtual bool recuar_swa(int32_t nova_pos) = 0;
    /** Informa se o DFlash2 está atualmente em modo ativo (`DFLASH2_ATIVO`). */
    virtual bool usar_dflash2() const = 0;
    /** Informa se o controlador pode ativar no passo atual (sonda imediata do Passo 1 ou `streak_alta >= 2`). */
    virtual bool pode_ativar_passo(int32_t streak_alta) const = 0;
    /** Ativa `DFLASH2_ATIVO` na sonda do Passo 1 ou por streak e descarrega taps pendentes no anel SWA. */
    virtual void ativar_por_streak() = 0;
    /** Retorna verdadeiro se o anel SWA-2048 + taps pendentes terminam exatamente em `pos_esperada` sem lacunas. */
    virtual bool contexto_alinhado(int32_t pos_esperada) const = 0;
    /** Sai de `DFLASH2_ATIVO` para `MTP3_AGUARDANDO` sem penalidade de backoff quando a vaga roda em `B2..B4`. */
    virtual void sair_ativo_sem_penalidade() = 0;
    /** Descarrega eventuais taps acumulados em `taps_prefill_dev_` antes de novo bloco de prefill. */
    virtual void descarregar_taps_pendentes() = 0;
    /** Injeta no anel SWA-2048 os `n_acc` (`1..8`) tokens comprometidos já capturados nos 5 taps HC pelo verify. */
    virtual void injetar_contexto_pos_verify(int32_t pos_ctx, int32_t n_acc) = 0;
    /** Semeia o anel SWA-2048 com até 2048 tokens da cauda do prefill já capturados nos 5 taps HC pelo prefill grande. */
    virtual void injetar_contexto_prefill(int32_t pos_inicio, int32_t n_tokens) = 0;
    /** Propõe 7 IDs via HIP Graph DFlash2 (`T = 8`, MXFP4 + cabeça podada Top-16 + CandidateSelector). */
    virtual void propor_bloco_t8(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
                                 const std::function<void()>& durante_gpu = {}) = 0;
    /** Atualiza a máquina de histerese após um passo DFlash2 com `tokens_comprometidos` (`1..8`). */
    virtual void registrar_passo_dflash2(int32_t tokens_comprometidos) = 0;
    /** Atualiza o cooldown de reabilitação da histerese após um passo MTP3 (`T = 4`). */
    virtual void registrar_passo_mtp3() = 0;
};

/**
 * Plano da gravação do slot posicao − 1 do KV do draft quando o Prompt Lookup B1 pula o d1.
 * @llmdoc A âncora usa sempre h(posicao − 1): com o hidden na GPU, a linha linhaAnteriorNaGPU_ do hidden do verify
 *   (linhaInicial + linhasRedraft); com o hidden no HOST, o anterior_. Lido por LacoServeMTP::gravar_slot_ancora_lookup.
 */
struct PlanoSlotAncoraLookup {
    bool hiddenNoHOST = false;   ///< hidden da âncora no anterior_: draft K = 1 com cópia H2D, proposta descartada
    bool redraftAvulso = false;  ///< o re-draft adiado vai avulso no lote, concluído antes da âncora
    int32_t linhasRedraft = 0;   ///< linhas do re-draft adiado no mesmo executar_redraft da âncora (antes dela)
    int32_t linhaInicial = 0;    ///< linha do hidden do verify da primeira linha desse executar_redraft
};

/**
 * Decide como gravar o slot da âncora no Prompt Lookup B1 a partir do estado do hidden e do re-draft adiado.
 *
 * @param linhaAnteriorNaGPU linha do hidden do verify com h(posicao − 1); negativa = hidden no HOST (anterior_)
 * @param redraftAdiado linhas do re-draft adiado (0 = nenhum)
 * @return PlanoSlotAncoraLookup plano da gravação
 * @llmdoc O re-draft adiado de k linhas usa as linhas 0..k − 1 do verify; ele só vai junto da âncora quando k é a
 *   linha da âncora (k = n − 1). Com mais de uma vaga o re-draft vai avulso, k = 0, e a âncora vai sozinha a partir da
 *   linha linhaAnteriorNaGPU, não da linha 0.
 */
inline PlanoSlotAncoraLookup planejar_slot_ancora_lookup(int32_t linhaAnteriorNaGPU,int32_t redraftAdiado) noexcept {
    PlanoSlotAncoraLookup p;
    if(linhaAnteriorNaGPU<0) {
        p.hiddenNoHOST=true;
        p.redraftAvulso=redraftAdiado>0;
        return p;
    }
    p.linhasRedraft=(redraftAdiado==linhaAnteriorNaGPU) ? redraftAdiado : 0;
    p.redraftAvulso=!p.linhasRedraft && redraftAdiado>0;
    p.linhaInicial=linhaAnteriorNaGPU-p.linhasRedraft;
    return p;
}

/**
 * Lado do device dos programas de uma vaga, implementado pelos executores HIP.
 *
 * @llmdoc Os métodos `enfileirar_*` só enfileiram na fila do lote do decode MTP; a conclusão é do LoteDecodeMTP. Cada
 *   executor implementa só o que o seu programa usa: todo padrão recusa com erro explícito.
 */
struct ExecutorServe {
    virtual ~ExecutorServe()=default;
    /**
     * Enfileira a escrita de uma entrada pequena do próximo lançamento do programa.
     *
     * @param buffer id do buffer no manifesto (nunca tabela de páginas da QSA)
     * @param dados bytes em memória HOST fixada, vivos e inalterados até a conclusão do lote
     * @param bytes tamanho
     * @return void
     * @throws std::runtime_error: executor sem lote ou escrita recusada
     */
    virtual void enfileirar_escrita(uint32_t buffer,const void* dados,uint64_t bytes) {
        (void)buffer;(void)dados;(void)bytes;throw std::runtime_error("executor without queued write");
    }
    /**
     * Zera um buffer inteiro do programa, podendo só enfileirar, desde que termine antes do próximo leitor do buffer.
     *
     * @param buffer id do buffer no manifesto
     * @return void
     * @throws std::runtime_error: executor sem zeragem ou falha do device
     */
    virtual void zerar(uint32_t buffer) { (void)buffer;throw std::runtime_error("executor without state zeroing"); }
    /**
     * Lê bytes do início de um buffer do programa, com a GPU parada.
     *
     * @param buffer id do buffer no manifesto
     * @param dados destino
     * @param bytes tamanho
     * @return void
     * @throws std::runtime_error: executor sem leitura síncrona ou leitura recusada
     */
    virtual void ler(uint32_t buffer,void* dados,uint64_t bytes) {
        (void)buffer;(void)dados;(void)bytes;throw std::runtime_error("executor without synchronous read");
    }
    /**
     * ENGRAM-FLUXO-DECODE: prepara o Engram de um bloco com a gravação enfileirada no stream do lote do decode, sem
     * parar a GPU.
     *
     * @param tokens tokens do bloco, na ordem da requisição
     * @param contexto dois tokens anteriores ao bloco
     * @return void
     * @throws std::runtime_error: executor sem gravação no fluxo, ou os de engram::preparar_passo_no_fluxo
     * @llmdoc Contrato do chamador: nenhum leitor do nível quente ou
     *   da tabela do passo em voo, e o lançamento que os lê vem depois, no mesmo stream (o verify do lote). Só o
     *   verificar_em_lote chama; executor sem implementação recusa (não há caminho alternativo silencioso).
     */
    virtual void preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
        (void)tokens;(void)contexto;
        throw std::runtime_error("executor without Engram in the batch stream");
    }
    /**
     * ENGRAM-ANTECIPADO: começa, sem esperar, a leitura das linhas Engram de um prefixo já conhecido do próximo bloco.
     *
     * @param tokens prefixo do bloco (1..4 tokens), na ordem da requisição
     * @param contexto dois tokens anteriores ao bloco (os mesmos do preparar_engram_bloco_no_fluxo seguinte)
     * @return void
     * @throws std::runtime_error: executor sem tabela Engram, forma do n-grama ou falha anterior da antecipação
     * @llmdoc Só leitura da tabela no HOST, sem tocar diretório, staging nem GPU: os bits do passo não dependem dela.
     *   Os ids de cada posição só dependem dela e das anteriores, então os do prefixo são os mesmos do bloco inteiro.
     */
    virtual void antecipar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
        (void)tokens;(void)contexto;throw std::runtime_error("executor without early Engram reads");
    }
    /**
     * Enfileira um lançamento do programa no lote aberto do dispositivo, sem cerca nem auditoria.
     *
     * @return void
     * @throws std::runtime_error: executor sem lote assíncrono ou lançamento recusado
     * @llmdoc As escritas, cópias e leituras enfileiradas antes estão na mesma fila, então o lançamento as vê
     *   concluídas. A cerca e a auditoria são do dono do lote (LoteDecodeMTP). O padrão recusa explicitamente.
     */
    virtual void enfileirar_execucao() { throw std::runtime_error("executor without queued execution"); }
    /**
     * Enfileira as entradas de um lançamento e o lançamento, com as entradas gravadas por um kernel na fila de
     * compute antes do programa.
     *
     * @param escritas duas escritas imediatas (bytes HOST múltiplos de 4, até ESCRITA_IMEDIATA_MTP_BYTES, lidos nesta
     *   chamada); dados nulos com bytes 0 = escrita ausente
     * @param copia cópia device→device de um endereço GPU (de qualquer programa) para um buffer `entrada` próprio;
     *   origem nula e 0 bytes = cópia ausente (só as escritas)
     * @return void
     * @throws std::runtime_error: executor sem lote assíncrono, destino fora do contrato ou lançamento recusado
     * @llmdoc Grava antes do programa, na mesma fila; o kernel de entradas roda na fila de compute, então a cópia não passa pela fila SDMA
     *   (que no HIP sobre PAL força uma espera da CPU a cada troca de motor). O padrão recusa explicitamente.
     */
    virtual void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) {
        (void)escritas;(void)copia;throw std::runtime_error("executor without queued execution with inputs");
    }
    /**
     * Enfileira até N escritas imediatas e M cópias D2D de vários buffers e o lançamento, numa tabela de entradas só.
     *
     * @param escritas ponteiro para n_escritas escritas imediatas
     * @param n_escritas quantidade de escritas imediatas
     * @param copias ponteiro para n_copias cópias D2D
     * @param n_copias quantidade de cópias D2D
     * @return void
     * @throws std::runtime_error se o executor não tem a tabela de entradas, a tabela passa da capacidade ou o
     *   lançamento é recusado
     */
    virtual void enfileirar_execucao_com_entradas_n(const EscritaImediataMTP* escritas,size_t n_escritas,
                                                    const CopiaDispositivoMTP* copias,size_t n_copias) {
        (void)escritas;(void)n_escritas;(void)copias;(void)n_copias;
        throw std::runtime_error("executor without the batch input table");
    }
    /**
     * Enfileira a dispersão das entradas pequenas do verify num lançamento de compute.
     *
     * @param buffers ids dos buffers de destino no manifesto deste executor
     * @param origens ponteiros de origem em memória fixada (vivos até conclusão do lote)
     * @param tamanhos tamanho em bytes de cada escrita (múltiplo de 4)
     * @return bool true quando a dispersão foi enfileirada
     * @throws std::runtime_error executor sem a dispersão, erro HIP ou contrato de destino violado
     */
    virtual bool enfileirar_dispersao_entradas(const std::vector<uint32_t>& buffers,
                                               const std::vector<const void*>& origens,
                                               const std::vector<uint64_t>& tamanhos) {
        (void)buffers;(void)origens;(void)tamanhos;throw std::runtime_error("executor without the input scatter launch");
    }
    /**
     * Enfileira a leitura device→HOST de um buffer do programa, na fila do lote.
     *
     * @param buffer id do buffer no manifesto (fora de peso)
     * @param destino memória HOST fixada do lote, viva até a conclusão
     * @param bytes tamanho, não maior que o buffer
     * @return void
     * @throws std::runtime_error: executor sem lote, buffer fora do contrato ou cópia recusada
     * @llmdoc Os bytes só valem depois da conclusão do lote; o chamador só os lê depois dela. O padrão recusa
     *   explicitamente.
     */
    virtual void enfileirar_leitura(uint32_t buffer,void* destino,uint64_t bytes) {
        (void)buffer;(void)destino;(void)bytes;throw std::runtime_error("executor without queued read");
    }
    /**
     * Endereço GPU de um buffer do programa, para servir de origem de uma cópia device→device enfileirada por outro
     * executor no mesmo lote.
     *
     * @param buffer id do buffer no manifesto (fora de peso)
     * @return uint64_t endereço GPU do buffer
     * @throws std::runtime_error: executor sem endereços de dispositivo, buffer inexistente ou peso
     * @llmdoc Só metadado HOST: não lê nem escreve o dispositivo. Quem usa o endereço responde pela ordem da fila (a
     *   cópia tem de vir depois do lançamento que escreve o buffer e antes do que o reescreve). O padrão recusa.
     */
    virtual uint64_t endereco_dispositivo(uint32_t buffer) const {
        (void)buffer;throw std::runtime_error("executor without a device address");
    }
    /**
     * Enfileira a publicação PLE do último target M4 no lote aberto.
     *
     * @param bonus comprometidos − 1 em memória HOST fixada viva até a conclusão; nulo publica com o `mtp.num_bonus`
     *   que o próprio verify gravou, o que só vale quando comprometidos = num_bonus + 1 (limite 4)
     * @return void
     * @throws std::runtime_error: executor sem publicador ou sem lote, bônus fora de 0..3 ou lançamento recusado
     * @llmdoc O buffer `mtp.num_bonus` do publicador é o mesmo endereço do verify. O padrão recusa.
     */
    virtual void enfileirar_publicacao_ple(const int32_t* bonus) {
        (void)bonus;throw std::runtime_error("executor without queued PLE publication");
    }
    /**
     * Indica se o executor suporta fundir `publicar_ple` no próprio grafo do verify (δ = 0, somente B1).
     *
     * @return bool verdadeiro se `definir_publicar_no_verify_proximo(true)` funde a publicação PLE no verify
     * @llmdoc Padrão falso; habilitado apenas em ExecutorVerifyLoteHIP<1> (e repassado em B1 pelo coordenador).
     */
    virtual bool suporta_publicacao_verify_fundida() const noexcept { return false; }
    /**
     * Seleciona se o próximo lançamento enfileirado do verify deve executar o grafo com `publicar_ple` fundido.
     *
     * @param ativo true usa o grafo com publicação PLE fundida no próximo lançamento; false usa o grafo sem publicação
     * @return void
     * @llmdoc Estado consumido uma única vez no próximo lançamento; no padrão é no-op.
     */
    virtual void definir_publicar_no_verify_proximo(bool ativo) noexcept { (void)ativo; }
    /**
     * Configura os parâmetros de amostragem estocástica para o próximo lançamento do verify (`inv_temp == 0` = greedy).
     *
     * @param params ponteiro para `n` entradas `ParamAmostragemDev` (1 por vaga do lançamento) ou `nullptr` (greedy)
     * @param n quantidade de vagas no lançamento
     * @return void
     * @llmdoc Padrão vazio; sobrescrito por `ExecutorVerifyLoteHIP<V>` e `ExecutorSequenciaLote`.
     */
    virtual void definir_amostragem_proximo(const megakernel::amostragem::ParamAmostragemDev* params, size_t n) noexcept {
        (void)params; (void)n;
    }
    /**
     * Lê os logits da âncora do último verify lançado com `ParamAmostragemDev::logits_inteiros`.
     *
     * @param destino `[elementos]` FP32 no HOST
     * @param elementos tokens do vocabulário
     * @return void
     * @throws std::runtime_error executor sem esse grafo, tamanho fora do contrato ou falha HIP na cópia
     * @llmdoc Só com o lote do verify concluído e antes de outro lançamento, que pode reusar a arena.
     */
    virtual void ler_logits_verify(float* destino,uint64_t elementos) {
        (void)destino;(void)elementos;
        throw std::runtime_error("executor without verify logits");
    }
    /**
     * Enfileira leitura D2H compacta de 36 B (`verify_argmax[4]`, `verify_bonus`, `verify_saidas[4]`) em uma cópia só.
     *
     * @param destino_36b ponteiro para `AreaFixadaDecodeMTP::verify_argmax` (9 int32 contíguos)
     * @return bool true se enfileirou a leitura única; false para usar as três leituras individuais
     * @throws std::runtime_error falha HIP no enfileiramento da leitura compacta
     * @llmdoc Reduz 3 chamadas `hipMemcpyAsync` D2H para 1 no caminho quente do verify B1, mantendo δ = 0.
     */
    virtual bool enfileirar_leitura_resumo_verify(void* destino_36b) {
        (void)destino_36b;
        return false;
    }
    /**
     * ABERTURA-ANTECIPADA: lança, atrás dos drafts já enfileirados, a parte do próximo verify que não lê o Engram (o
     * embedding e as camadas antes do PLE).
     *
     * @param ancora token da âncora
     * @param propostas endereço GPU I32 da proposta de cada draft, gravada por lançamentos que já estão na fila
     * @return bool true se a abertura foi para a fila; false se o executor não a separa do verify
     * @throws std::runtime_error abertura já na fila ou lançamento recusado
     * @llmdoc Contrato do chamador: comprimentos e controles GDN do verify já estão na fila, e o próximo lançamento do
     *   verify leva os mesmos tokens, ou a abertura é descartada (descartar_abertura_verify). A abertura grava o estado
     *   das camadas GDN antes do PLE como o verify gravaria.
     */
    virtual bool antecipar_abertura_verify(int32_t ancora,const std::array<uint64_t,3>& propostas) {
        (void)ancora;(void)propostas;
        return false;
    }
    /**
     * VERIFY-ADIANTADO: lança o resto do verify atrás da abertura, antes de o HOST conhecer as propostas.
     *
     * @param ancora token da âncora
     * @param propostas endereço GPU I32 de cada proposta, os mesmos da abertura
     * @param espelho_i64 endereço GPU de global.token_entrada.i64
     * @param amostragem sorteio do passo
     * @param resumo_36b memória fixada que recebe o resumo do verify
     * @return bool true se o verify foi para a fila; false se o executor não o adianta (nada foi lançado)
     * @throws std::runtime_error lançamento recusado
     * @llmdoc Só o Engram depende das propostas no HOST: a gravação dele vai na fila antes do PLE e espera, na GPU, a entrega
     *   (entregar_engram_adiado). Contrato do chamador: abertura do mesmo passo na fila, publicação do PLE no próprio verify,
     *   enviar a fila à GPU logo depois (LoteDecodeMTP::marcar_fim), e entregar ou desistir (desistir_engram_adiado) antes de
     *   esperar por qualquer coisa atrás dele, inclusive cópias do runtime a partir de memória não fixada.
     */
    virtual bool adiantar_verify(int32_t ancora,const std::array<uint64_t,3>& propostas,uint64_t espelho_i64,
                                 const megakernel::amostragem::ParamAmostragemDev& amostragem,void* resumo_36b) {
        (void)ancora;(void)propostas;(void)espelho_i64;(void)amostragem;(void)resumo_36b;
        return false;
    }
    /**
     * Lança a gravação do Engram de um bloco cujos tokens o HOST ainda não conhece.
     * @param tokens quantidade de tokens do bloco
     * @return void
     * @throws std::runtime_error executor sem Engram ou os de NivelQuente::abrir_adiada
     */
    virtual void abrir_engram_adiado(uint32_t tokens) {
        (void)tokens;
        throw std::runtime_error("executor without a deferred Engram write");
    }
    /**
     * Entrega os tokens do bloco à gravação adiada do Engram, e a GPU segue.
     * @param tokens tokens do bloco, na ordem da requisição
     * @param contexto dois tokens anteriores ao bloco
     * @return void
     * @throws std::runtime_error executor sem Engram ou os de engram::entregar_passo_adiado
     */
    virtual void entregar_engram_adiado(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
        (void)tokens;(void)contexto;
        throw std::runtime_error("executor without a deferred Engram write");
    }
    /** Solta a GPU de uma gravação adiada que não vai ter entrega; sem gravação aberta não faz nada. @return void */
    virtual void desistir_engram_adiado() noexcept {}
    /**
     * Diz, com o verify concluído, se a GPU desistiu de esperar a entrega do Engram.
     * @return bool verdadeiro quando o verify não vale: o PLE não foi publicado, e o passo tem de ser refeito
     */
    virtual bool engram_adiado_vencido() const noexcept { return false; }
    /**
     * Grava no fluxo do lote as linhas entregues depois do prazo, antes do verify refeito.
     * @return void
     * @throws std::runtime_error executor sem Engram ou falha HIP
     */
    virtual void regravar_engram_adiado() {
        throw std::runtime_error("executor without a deferred Engram write");
    }
    /** @return const uint32_t* marca de passo anulado na GPU, ou nullptr sem gravação adiada */
    virtual const uint32_t* engram_anulado_gpu() const noexcept { return nullptr; }
    /**
     * Esquece a abertura antecipada: o próximo verify lança a cadeia inteira.
     * @return int32_t camadas da abertura, a partir da 0: são as que o chamador acerta no controle da GDN
     * @llmdoc Só estado HOST; a abertura já lançada termina na fila.
     */
    virtual int32_t descartar_abertura_verify() noexcept { return 0; }
};

/** Buffers do programa que o laço escreve ou lê por nome. */
struct BuffersServe {
    const Ligacao* token=nullptr;      ///< global.token_entrada (I32 ou I64, M ou M + 1 elementos)
    const Ligacao* token_i64=nullptr;  ///< global.token_entrada.i64 (I64 [M]), opcional
    const Ligacao* argmax=nullptr;     ///< global.argmax (I32 [M])
    std::vector<const Ligacao*> comprimentos, tabelas, estados;
    const Ligacao *engram_ids=nullptr, *engram_slots=nullptr, *engram_quente=nullptr, *engram_escala=nullptr;
    const Ligacao *engram_contexto=nullptr;  ///< global.engram.contexto (I64 [2]), opcional: contexto B1 do PLE_HASH
    const Ligacao *engram_inicios=nullptr;   ///< global.engram.inicios (I32 [2]), opcional: [0,M] do PLE_HASH
    uint32_t M=0;
    /** @return bool o programa tem o gather Engram (os quatro buffers) */
    bool engram() const { return engram_ids!=nullptr; }
};

/**
 * Sufixo de um nome.
 *
 * @param nome nome do buffer
 * @param sufixo sufixo procurado
 * @return bool nome termina em sufixo
 */
inline bool termina_com(const std::string& nome,const std::string& sufixo) {
    return nome.size()>=sufixo.size() && nome.compare(nome.size()-sufixo.size(),sufixo.size(),sufixo)==0;
}

/**
 * Acha e confere os buffers do serve nas ligações do programa.
 *
 * @param ls ligações do programa (ordem dos ids)
 * @param M_esperado linhas da forma (1 ou 4), que o token I64 (ou, sem ele, o argmax) e o argmax precisam ter
 * @return BuffersServe
 * @throws std::runtime_error: buffer fixo ausente, repetido, com dtype/categoria/forma fora do serve ou Engram
 *   incompleto
 * @llmdoc Token, comprimentos, tabelas e Engram são `entrada` (readonly, escritos pelo host); argmax [M] fora de peso.
 */
inline BuffersServe achar_buffers_serve(const std::vector<Ligacao>& ls,uint32_t M_esperado) {
    BuffersServe r;
    auto unico=[&](const Ligacao*& alvo,const Ligacao& l) {
        if(alvo) throw std::runtime_error("serve buffer repeated in the manifest: "+l.nome);
        alvo=&l;
    };
    auto exigir=[](bool ok,const Ligacao& l,const char* o_que) {
        if(!ok) throw std::runtime_error("serve buffer outside the contract ("+std::string(o_que)+"): "+l.nome+" tipo="+
                                         std::to_string(l.tipo)+" elementos="+std::to_string(l.elementos)+" categoria="+l.categoria);
    };
    for(const auto& l:ls) {
        const bool entrada=l.categoria=="entrada";
        if(l.nome=="global.token_entrada") { unico(r.token,l); exigir(entrada && (l.tipo==4 || l.tipo==5),l,"I32 or I64 input"); }
        else if(l.nome=="global.token_entrada.i64") { unico(r.token_i64,l); exigir(entrada && l.tipo==5,l,"I64 input"); }
        else if(l.nome=="global.argmax") { unico(r.argmax,l); exigir(l.categoria!="peso" && l.tipo==4,l,"I32 outside weights"); }
        else if(l.nome=="global.engram.ids") { unico(r.engram_ids,l); exigir(entrada && l.tipo==5,l,"I64 input"); }
        else if(l.nome=="global.engram.slots") { unico(r.engram_slots,l); exigir(entrada && l.tipo==4,l,"I32 input"); }
        else if(l.nome=="global.engram.nivel_quente") {
            unico(r.engram_quente,l);
            exigir(entrada && l.tipo==3,l,"FP8 input");
        } else if(l.nome=="global.engram.escala") { unico(r.engram_escala,l); exigir(entrada && l.tipo==1 && l.elementos==1,l,"F32 input [1]"); }
        else if(l.nome=="global.engram.contexto") { unico(r.engram_contexto,l); exigir(entrada && l.tipo==5,l,"I64 input"); }
        else if(l.nome=="global.engram.inicios") { unico(r.engram_inicios,l); exigir(entrada && l.tipo==4,l,"I32 input"); }
        else if(termina_com(l.nome,".qsa.comprimentos")) { exigir(entrada && l.tipo==4,l,"I32 input"); r.comprimentos.push_back(&l); }
        else if(termina_com(l.nome,".qsa.tabela")) { exigir(entrada && l.tipo==4,l,"I32 input"); r.tabelas.push_back(&l); }
        if(l.categoria=="estado") r.estados.push_back(&l);
    }
    if(!r.token || !r.argmax) throw std::runtime_error("program without global.token_entrada or global.argmax in the manifest");
    const uint64_t m=r.token_i64 ? r.token_i64->elementos : r.argmax->elementos;
    if((m!=1 && m!=4) || m!=M_esperado || r.argmax->elementos!=m)
        throw std::runtime_error("program outside the expected serve shape M="+std::to_string(M_esperado)+": tokens="+
                                 std::to_string(m)+" argmax="+std::to_string(r.argmax->elementos));
    r.M=uint32_t(m);
    exigir(r.token->elementos==r.M || r.token->elementos==r.M+1,*r.token,"M or M + 1 elements");
    if(r.token_i64) exigir(r.token_i64->elementos==r.M,*r.token_i64,"M elements");
    for(const auto* c:r.comprimentos) exigir(c->elementos==r.M,*c,"M elements");
    const int engram=int(!!r.engram_ids)+int(!!r.engram_slots)+int(!!r.engram_quente)+int(!!r.engram_escala);
    if(engram && engram!=4) throw std::runtime_error("incomplete Engram in the manifest: ids, slots, nivel_quente and escala go together");
    if(engram) {
        exigir(r.engram_ids->elementos==uint64_t(ENGRAM_CABECAS)*r.M,*r.engram_ids,"16·M elements");
        exigir(r.engram_slots->elementos==uint64_t(ENGRAM_CABECAS)*r.M,*r.engram_slots,"16·M elements");
        exigir(r.engram_quente->elementos==uint64_t(ENGRAM_CABECAS)*r.M*ENGRAM_LARGURA,*r.engram_quente,"16·M rows of 160 bytes");
    }
    if(r.engram_contexto) exigir(r.engram_contexto->elementos==2,*r.engram_contexto,"B1: two context tokens");
    if(r.engram_inicios) exigir(r.engram_inicios->elementos==2,*r.engram_inicios,"B1: two sequence limits");
    return r;
}

/**
 * CAP da recorrência da GDN que o programa foi emitido para usar: os registros de k de cada camada GDN são
 * F32 [B][16][CAP][128], com B = elementos do controle da mesma camada / 4.
 *
 * @param ls ligações do programa
 * @return int32_t CAP (0 = programa sem GDN)
 * @throws std::runtime_error: registros de k sem o controle da camada, tamanho fora de [B][16][CAP][128] ou CAP
 *   diferente entre camadas
 * @llmdoc O controle que o host grava a cada passo (ControlesGDN, `controle_gdn_antes/depois`) só reproduz o anel do
 *   device com o mesmo CAP: com CAP diferente, o ini da segunda dobra aponta para registros já dobrados e o estado da
 *   GDN se perde. Por isso o CAP sai do programa, e um CAP pedido diferente é erro.
 */
inline int32_t cap_do_programa(const std::vector<Ligacao>& ls) {
    constexpr uint64_t CABECAS_K=dimensoes_modelo::GDN_CABECAS_QK, LARGURA_K=dimensoes_modelo::GDN_DIM_CABECA;
    const std::string suf=".rec.registros_k";
    int32_t cap=0;
    for(const auto& l:ls) {
        if(!termina_com(l.nome,suf)) continue;
        const std::string camada=l.nome.substr(0,l.nome.find('.'));
        const Ligacao* controle=nullptr;
        for(const auto& c:ls) if(c.nome==camada+".gdn.controle") controle=&c;
        if(!controle || controle->elementos%4 || !controle->elementos)
            throw std::runtime_error("k records without the layer's I32 [B][4] control: "+l.nome);
        const uint64_t b=controle->elementos/4, por_cap=b*CABECAS_K*LARGURA_K;
        if(l.elementos%por_cap || !l.elementos) throw std::runtime_error("k records outside [B][16][CAP][128]: "+l.nome);
        const int32_t c=int32_t(l.elementos/por_cap);
        if(cap && c!=cap) throw std::runtime_error("GDN CAP differs between layers: "+l.nome);
        cap=c;
    }
    return cap;
}

/** @llmdoc Resultado concluído do alvo (`argmax == -1` quando a cabeça foi omitida por `pularCabeca`); resíduo device permanece reservado até liberar_residuo. */
struct ResultadoBlocoPrefillGrandeServe {
    int32_t argmax;
    uint64_t residuoHC;
    uint32_t linhas;
};

/**
 * Fronteira HOST sem HIP entre os laços e o executor real de blocos externos.
 * @llmdoc O dono aloca os bancos antes do Engram e conserva pesos/estados/arena.
 *   Não é executor sintético nem fallback; cada implementação conclui o device
 *   antes de publicar controles e devolver o resíduo emprestado.
 */
struct ExecutorPrefillGrandeServe {
    /** @return void @llmdoc Destruição virtual sem lançar trabalho de dispositivo. */
    virtual ~ExecutorPrefillGrandeServe() = default;
    /** @return uint32_t maior bloco reservado @llmdoc Consulta de capacidade já alocada. */
    virtual uint32_t capacidade() const noexcept = 0;
    /**
     * Confere restrições estáticas adicionais antes de qualquer mutação do laço.
     * @param linhas M real já conferido contra capacidade e contexto
     * @param posicao posição absoluta já conferida contra o calendário da requisição
     * @return void
     * @throws std::exception forma não admitida pela receita declarada
     * @llmdoc O padrão não acrescenta restrição ao contrato GPU. Implementações
     *   com plug NPU conferem apenas metadados, sem SDK, alocação ou dispositivo.
     */
    virtual void validar_forma(uint32_t linhas, int64_t posicao) const { (void)linhas; (void)posicao; }
    /**
     * Diz quantos tokens de uma linha `bloco` vão na primeira chamada de executar.
     * @param linhas tokens da linha, já validados por validar_forma
     * @return uint32_t tokens da primeira chamada; o resto da linha vai em chamadas seguintes, na ordem
     * @llmdoc O padrão é a linha inteira numa chamada. Com a rota M8B, uma linha com o prefixo inteiro do prefill
     *   grande começa pela parte M8B e o resto (até 64 tokens) vai numa chamada legada.
     */
    virtual uint32_t linhas_primeira_chamada(uint32_t linhas) const { return linhas; }
    /**
     * Define a configuração de amostragem estocástica da requisição atual (`temperatura == 0` = greedy bit-exato).
     *
     * @param cfg configuração de amostragem
     * @return void
     */
    virtual void definir_amostragem(const megakernel::amostragem::ConfigAmostragemReq& cfg) noexcept { (void)cfg; }
    /**
     * Campo de log-probabilidades da última chamada de executar com cabeça.
     * @return const std::string& ` logprobs=<id>:<lp>,...` (montar_campo_logprobs), ou vazio sem `logprobs` na requisição
     * @llmdoc O padrão é sempre vazio: só o executor HIP lê os logits do alvo.
     */
    virtual const std::string& campo_logprobs() const noexcept { static const std::string vazio; return vazio; }
    /**
     * Executa um bloco sobre os estados já compartilhados com decode.
     * @param requisicao identidade da requisição ativa, base zero
     * @param tokens ids reais e completos
     * @param posicao primeira posição absoluta
     * @param controles controles autoritativos da forma alvo ativa
     * @param paginas espelho HOST autoritativo da tabela já escrita no device
     * @param contexto contexto n-gram comprometido após sucesso
     * @param proxima posição comprometida após sucesso
     * @param pularCabeca verdadeiro quando o chamador não consumirá o argmax deste bloco (omite finalHC + lm_head e devolve argmax = -1)
     * @return ResultadoBlocoPrefillGrandeServe alvo concluído com resíduo retido (`argmax == -1` se a cabeça foi omitida)
     * @throws std::runtime_error erro de identidade, ligação, HIP ou publicação
     * @llmdoc Em erro a sessão não pode ser reutilizada. Não zera estados nem
     *   altera calendário de requisição: o laço já fez a abertura necessária.
     */
    virtual ResultadoBlocoPrefillGrandeServe executar(uint64_t requisicao, const std::vector<int64_t>& tokens,
        int32_t posicao, ControlesGDN& controles, const std::vector<int32_t>& paginas,
        std::array<int64_t, 2>& contexto, int32_t& proxima, bool pularCabeca = false) = 0;
    /**
     * Transporta somente a última linha HC verdadeira para a fronteira MTP.
     * @param destino banco HOST existente com10240 floats
     * @param elementos capacidade em floats
     * @return void
     * @throws std::runtime_error resíduo ausente, capacidade ou leitura recusada
     * @llmdoc Transporte de bits após conclusão, sem cálculo de modelo no HOST.
     */
    virtual void ler_ultimo_hidden(float* destino, uint64_t elementos) = 0;
    /**
     * Transporta uma linha HC do resíduo cedido (hidden alvo da fronteira de um sub-bloco do draft-prefill).
     * @param linha linha base zero dentro da última chamada de executar
     * @param destino banco HOST existente com 10240 floats
     * @param elementos capacidade em floats
     * @return void
     * @throws std::runtime_error resíduo ausente, linha fora da chamada, capacidade ou leitura recusada
     * @llmdoc Transporte de bits após conclusão, sem cálculo de modelo no HOST.
     */
    virtual void ler_linha_hidden(uint32_t linha, float* destino, uint64_t elementos) = 0;
    /**
     * Copia o resíduo HC cedido inteiro para um banco próprio do chamador e espera a cópia terminar.
     * @param destino endereço GPU de um banco reservado antes do Engram, fora da arena do prefill
     * @param bytes tamanho exato do resíduo cedido (linhas·10240·4)
     * @return void
     * @throws std::runtime_error resíduo ausente, tamanho divergente, destino na arena ou cópia recusada
     * @llmdoc Transporte de bits sobre o alvo já concluído: depois do retorno o banco tem os mesmos bytes do
     *   resíduo e a arena pode ser reutilizada assim que o resíduo for liberado.
     */
    virtual void copiar_residuo(uint64_t destino, uint64_t bytes) = 0;
    /**
     * Agenda a zeragem da abertura para depois da frente da camada 0 do próximo bloco (prefill_zeragem=apos_entrada_camada0).
     * @param zeragem função do laço que enfileira a zeragem dos estados da requisição no fluxo nulo
     * @return void
     * @throws std::runtime_error executor sem a opção, função vazia ou zeragem já agendada
     * @llmdoc O próximo executar precisa executá-la exatamente uma vez antes do primeiro leitor dos estados; o
     *   padrão recusa, sem zerar no lugar do laço.
     */
    virtual void agendar_zeragem_abertura(std::function<void()> zeragem) {
        (void)zeragem;
        throw std::runtime_error("deferred opening zeroing not implemented in this executor");
    }
    /**
     * Liga (ou, com nulo, desliga) a entrada multimodal da requisição aberta para os próximos executar.
     * @param multimodal descritor de device da requisição, vivo até a próxima chamada; nulo = texto puro
     * @return void
     * @throws std::runtime_error executor sem entrada multimodal com descritor não nulo
     * @llmdoc O padrão aceita só o nulo: um executor que não passa o descritor ao nativo nunca recebe imagem.
     */
    virtual void definir_multimodal(const prefill_grande::EntradaMultimodalPrefill* multimodal) {
        if (multimodal) throw std::runtime_error("multimodal input not implemented in this large prefill executor");
    }
    /**
     * Pede que o próximo executar guarde o prefixo no meio da linha.
     * @param guardas pedido vivo até o retorno do executar, que o preenche
     * @return void
     * @throws std::runtime_error executor sem a guarda no meio da linha
     * @llmdoc Vale para um executar só. O padrão recusa, porque a linha teria de terminar na guarda.
     */
    virtual void definir_guarda_no_bloco(GuardasNoBlocoServe* guardas) {
        (void)guardas;
        throw std::runtime_error("prefix guard inside a line not implemented in this large prefill executor");
    }
    /**
     * Libera o resíduo depois de seus consumidores terminarem.
     * @return void
     * @throws std::runtime_error publicação ou consumidor ainda pendente
     * @llmdoc Não reutiliza arena nem encerra comando vivo implicitamente.
     */
    virtual void liberar_residuo() = 0;
};

/**
 * Fonte dos vetores de imagem de uma requisição.
 * @llmdoc `pixels` traz os `pixel_values` BF16 de cada imagem, que a torre de visão transforma nos vetores na
 *   publicação. As imagens da fonte `prefixo` (inteiras antes da base G reaproveitada) vêm primeiro e não trazem dado:
 *   nenhum executor lê vetor de slot antes de G, então as linhas delas ficam sem vetor e a torre só roda para as imagens
 *   de `pixels`, a partir da linha linhas_prefixo.
 */
struct FonteVetoresImagem {
    std::vector<uint16_t> pixels;  ///< BF16 [patches][1536] das imagens de `pixels`, na ordem do processador
    std::vector<std::array<uint32_t,3>> grades;  ///< image_grid_thw (1, 2h, 2w) de cada imagem dos `pixels`, em patches
    uint32_t linhas_prefixo=0;  ///< linhas de vetor das imagens `prefixo`, as primeiras da requisição (sem vetor)
};

/** O que a publicação de uma requisição faz com a fonte dos vetores (planejar_publicacao_vetores). */
struct PlanoPublicacaoVetores {
    bool torre=false;          ///< roda a torre sobre os pixels; falso quando todas as imagens são `prefixo`
    uint32_t linha_inicial=0;  ///< primeira linha de vetor escrita (as anteriores são das imagens `prefixo`)
    uint64_t patches=0;        ///< patches da torre (soma das grades), 0 sem torre
};

/**
 * Plano da publicação dos vetores de uma requisição, conferido antes de qualquer cópia.
 * @param fonte fonte dos vetores da requisição
 * @param linhas linhas de vetor declaradas (RequisicaoMultimodal::linhas_vetores)
 * @param valoresPorPatch valores de pixel por patch (ENTRADA_PATCH da torre)
 * @param patchesPorLinha patches por linha de vetor (PATCHES_POR_TOKEN da torre)
 * @return PlanoPublicacaoVetores torre e linha inicial, ou nada (requisição só com imagens `prefixo`)
 * @throws std::runtime_error sem fonte para linhas fora do prefixo ou pixels com outro número de linhas
 * @llmdoc Ponto único da conta da publicação (PublicadorMultimodalHIP::publicar), sem HIP. As linhas [0,
 *   linhas_prefixo) são das imagens inteiras antes da base G e ficam sem vetor; a torre escreve a partir de
 *   linhas_prefixo.
 */
inline PlanoPublicacaoVetores planejar_publicacao_vetores(const FonteVetoresImagem& fonte,uint32_t linhas,
                                                          uint64_t valoresPorPatch,uint64_t patchesPorLinha) {
    const uint32_t prefixo=fonte.linhas_prefixo;
    PlanoPublicacaoVetores plano;
    plano.torre=!fonte.pixels.empty();
    if(prefixo>linhas || plano.torre==(prefixo==linhas))
        throw std::runtime_error("image vector source outside the declared rows");
    plano.linha_inicial=prefixo;
    if(plano.torre) {
        for(const auto& g:fonte.grades) plano.patches+=uint64_t(g[0])*g[1]*g[2];
        if(plano.patches!=uint64_t(linhas-prefixo)*patchesPorLinha || fonte.pixels.size()!=plano.patches*valoresPorPatch)
            throw std::runtime_error("image pixels with another row count");
    }
    return plano;
}

/**
 * Torre de visão vista pelo laço, sem HIP: transforma pixels BF16 em vetores de imagem no dispositivo.
 * @llmdoc Implementada por host_win/torre_visao_serve_hip.h (TorreVisaoServeHIP, sobre o ExecutorTorreVisao da V1).
 */
struct TorreVisaoServe {
    virtual ~TorreVisaoServe()=default;
    /**
     * Gera os vetores de imagem de uma requisição e espera o dispositivo.
     * @param pixels BF16 [patches][1536] no host, na ordem do processador
     * @param grades image_grid_thw (1, h, w) de cada imagem, em patches
     * @param saida vetores BF16 [patches/4][OCULTO] no dispositivo (o banco da vaga)
     * @return void
     * @throws std::runtime_error grade fora do contrato da torre ou falha do dispositivo
     * @llmdoc Termina com os vetores prontos no dispositivo.
     */
    virtual void gerar(const std::vector<uint16_t>& pixels,const std::vector<std::array<uint32_t,3>>& grades,
                       uint16_t* saida)=0;
};

/**
 * Lado do dispositivo da entrada multimodal de uma vaga: bancos de origem e M-RoPE por slot e dos vetores.
 * @llmdoc Implementado por host_win/multimodal_hip.h (PublicadorMultimodalHIP). Sem HIP aqui, para o laço continuar
 *   testável na CPU.
 */
struct PublicadorMultimodalServe {
    virtual ~PublicadorMultimodalServe()=default;
    /**
     * Publica no dispositivo a origem e as posições do M-RoPE de cada slot e os vetores da requisição.
     * @param requisicao imagens e prompt da requisição (não vazia)
     * @param fonte fonte dos vetores, uma linha por token de imagem
     * @return prefill_grande::EntradaMultimodalPrefill descritor de device, válido até a próxima publicação
     * @throws std::runtime_error prompt acima do contexto reservado, vetores acima da reserva, fonte com outro número
     *   de linhas ou falha do dispositivo
     * @llmdoc Termina com o dispositivo concluído (o descritor já pode ser lido pelo prefill); o lote do decode está
     *   fechado quando o laço chama.
     */
    virtual prefill_grande::EntradaMultimodalPrefill publicar(const RequisicaoMultimodal& requisicao,
                                                             const FonteVetoresImagem& fonte)=0;
};

/**
 * Memória HOST fixada do decode MTP em lote: origens das escritas e destinos das leituras enfileiradas.
 *
 * @llmdoc Vive em memória fixada para as cópias da fila serem assíncronas de fato. Cada campo só é reescrito pelo HOST
 *   depois da conclusão do lote que o leu: os drafts reescrevem `draft_*` depois de concluído o lote anterior que os
 *   usou; `verify_*` só muda depois de concluído o lote dos drafts, que também cobre o re-draft adiado que lê
 *   `redraft_*` (o resíduo dele vem direto do hidden do verify na GPU).
 *   ENTRADAS-VERIFY-ANTECIPADAS: as entradas do verify que não dependem das propostas (`verify_comprimentos`,
 *   `verify_contexto`, `verify_inicios`, `verify_controles_gdn`) podem ser gravadas no fim do passo anterior, depois de
 *   concluído o lote do verify que as leu; a partir daí só são lidas até a conclusão do lote do verify seguinte. Se os
 *   drafts antecipados forem descartados, a regravação delas vem depois da conclusão de um lote que cobre as cópias
 *   antecipadas.
 */
struct AreaFixadaDecodeMTP {
    static constexpr size_t LINHAS_VERIFY=4, MAXIMO_TOKEN=8;
    static constexpr size_t MAXIMO_CONTROLES_GDN=64;          ///< controles {ini, w, modo, p} do verify (camadas × B)
    int32_t draft_token=0;                                    ///< âncora do primeiro draft da cadeia
    int32_t draft_comprimentos[3]{};                          ///< slot KV de cada draft
    int32_t draft_saidas[3]{};                                ///< token proposto por cada draft (leitura)
    int32_t verify_token_i32[MAXIMO_TOKEN]{};                 ///< global.token_entrada I32 (M ou M + 1 elementos)
    int64_t verify_espelho_i64[LINHAS_VERIFY]{};              ///< global.token_entrada.i64
    int32_t verify_comprimentos[LINHAS_VERIFY]{};             ///< comprimentos da QSA do verify
    int64_t verify_contexto[2]{};                             ///< global.engram.contexto
    int32_t verify_inicios[2]{};                              ///< global.engram.inicios
    int32_t verify_controles_gdn[MAXIMO_CONTROLES_GDN*4]{};   ///< controles GDN do verify, camada a camada (ordem de a.gdn)
    int32_t verify_argmax[LINHAS_VERIFY]{};                   ///< argmax das quatro linhas (leitura)
    int32_t verify_bonus=0;                                   ///< mtp.num_bonus (leitura)
    int32_t verify_saidas[LINHAS_VERIFY]{};                   ///< mtp.tokens (leitura)
    int32_t publicacao_bonus=0;                               ///< comprometidos − 1 da publicação após a conferência
    int32_t redraft_tokens[3]{};                              ///< tokens do re-draft
    int32_t redraft_comprimentos[3]{};                        ///< comprimentos do re-draft
    float draft_hidden[REDRAFT_LARGURA_HIDDEN]{};             ///< hidden alvo da âncora (entrada do primeiro draft)
};
static_assert(offsetof(AreaFixadaDecodeMTP,verify_bonus)==offsetof(AreaFixadaDecodeMTP,verify_argmax)+16u &&
              offsetof(AreaFixadaDecodeMTP,verify_saidas)==offsetof(AreaFixadaDecodeMTP,verify_argmax)+20u,
              "AreaFixadaDecodeMTP: the verify summary must be contiguous in 36 bytes");

/**
 * Fronteira do lote do decode MTP: uma abertura, lançamentos e cópias ordenados numa fila, uma cerca e uma auditoria.
 *
 * @llmdoc Escolha de configuração do host (sem cabeça draft externa, sem perfil amostrado), nunca fallback de erro.
 *   Os eventos e o latch da sessão pertencem ao lote enquanto ele está aberto; qualquer operação síncrona da sessão
 *   exige concluí-lo antes.
 */
struct LoteDecodeMTP {
    /** @return void @llmdoc Destruição virtual; o dono conclui o lote antes. */
    virtual ~LoteDecodeMTP()=default;
    /**
     * Abre o lote na fila do dispositivo.
     * @return void
     * @throws std::runtime_error lote já aberto, latch armado ou abertura recusada
     * @llmdoc Nenhum lançamento aqui; só a marca de início e a conferência única do latch.
     */
    virtual void iniciar()=0;
    /**
     * Informa o que foi lançado no lote aberto, antes de concluí-lo.
     * @param assinatura número que só depende das formas lançadas e de quantas vagas foram em cada uma
     * @return void
     * @llmdoc Só serve à previsão da espera: lotes de mesma assinatura duram quase o mesmo. O padrão ignora.
     */
    virtual void definir_trabalho(uint64_t assinatura) noexcept { (void)assinatura; }
    /**
     * Enfileira a marca do fim atrás do que já está na fila e envia tudo ao dispositivo.
     * @return void
     * @throws std::runtime_error lançamento ou envio recusado
     * @llmdoc VERIFY-ADIANTADO: o trabalho do próximo lote já está na fila antes de ele abrir, e a marca vai no mesmo envio. O
     *   próximo lote concluído ainda aberto a espera, no lugar de lançar outra. Contrato do chamador: nada mais entra na
     *   fila até essa conclusão, e um passo que sai por exceção antes dela chama esquecer_marca.
     */
    virtual void marcar_fim()=0;
    /** Esquece a marca de marcar_fim que nenhum lote esperou; sem marca não faz nada. @return void */
    virtual void esquecer_marca() noexcept=0;
    /**
     * Uma cerca e a auditoria do lote inteiro.
     * @return void
     * @throws std::runtime_error erro de qualquer lançamento do lote ou cerca
     * @llmdoc Sempre fecha o lote, também em erro; na volta o dispositivo concluiu tudo o que foi enfileirado.
     */
    virtual void concluir()=0;
    /**
     * Fecha o lote aberto (marca de fim e leituras da auditoria enfileiradas) e o envia ao dispositivo sem esperar.
     * @return void
     * @throws std::runtime_error lote fechado no HOST, já fechado no dispositivo ou fechamento recusado
     * @llmdoc DRAFTS-ANTECIPADOS: o lote continua aberto() até o concluir, que então só espera e audita; entre os dois
     *   nada mais é enfileirado nele.
     */
    virtual void fechar()=0;
    /** @return bool há lote aberto @llmdoc Só estado HOST. */
    virtual bool aberto() const=0;
    /** @return AreaFixadaDecodeMTP& memória fixada do decode @llmdoc Viva enquanto o lote existir. */
    virtual AreaFixadaDecodeMTP& area()=0;
};

/**
 * Laço MTP B1: três propostas M1, verificação M4 e publicação do prefixo.
 *
 * @llmdoc Os programas alvo M1/M4 compartilham somente estados de mesmo nome/tipo/forma. O draft tem KV próprio;
 *   cada comprimento é escrito separadamente (RoPE do draft acrescenta 1 no device). O histórico da conv PLE do
 *   verify é readonly: publicar_ple(n) é obrigatório antes de responder. ReplaySSM avança n, não num_bonus.
 *   As cópias dos resíduos são transporte de bits, nunca cálculo de modelo na CPU. O prefixo draft é refeito com
 *   os hiddens reais do alvo; os hiddens especulativos não viram estado publicado.
 *   Com LoteDecodeMTP registrado (escolha do host), o passo MTP vai em lotes numa fila só: os três drafts
 *   encadeados por cópias device→device (ou num lançamento do draft-passo-m1x3, com os drafts unidos registrados),
 *   uma cerca; o verify com a publicação PLE (quando n = num_bonus + 1 por
 *   construção) e as leituras do aceite, uma cerca; o re-draft fica enfileirado num lote aberto que o lote dos drafts
 *   seguintes conclui (a ordem da fila garante a causalidade do KV do draft); com os drafts unidos, esses drafts
 *   seguintes já entram no lote e ele é enviado antes da resposta (DRAFTS-ANTECIPADOS). Toda linha que não é `mtp` conclui o
 *   lote pendente antes de qualquer outra operação. Mesmos programas, entradas e ordem do caminho síncrono.
 *   No bloco grande, o draft-prefill roda depois de a resposta (argmax do alvo) ser publicada e antes da linha
 *   seguinte ser lida: a ordem das operações de dispositivo não muda, só a resposta sai antes do KV do draft.
 */
class LacoServeMTP {
    static constexpr size_t LARGURA_HIDDEN=dimensoes_modelo::HC_LARGURA;
    struct Alvo {
        const std::vector<Ligacao>& ls;
        ExecutorServe& ex;
        BuffersServe b;
        const Ligacao& hidden;
        ControlesGDN gdn;
    };
    const std::vector<Ligacao>& ld_;
    ExecutorServe& ed_;
    Alvo a1_,a4_;
    ExecutorPrefillGrandeServe* prefillGrande_ = nullptr;
    ExecutorDraftPrefillBlocoMTP* draftBloco_ = nullptr;
    /**
     * Draft-prefill de um bloco cujo argmax já foi devolvido e que roda logo depois da resposta publicada.
     * @llmdoc Só HOST: as linhas de cada sub-bloco de 2048 da chamada e o endereço do resíduo HC alvo. O resíduo
     *   continua cedido (liberar_residuo só depois do draft ou do estacionamento, que antes copia o resíduo) e
     *   anterior_ continua o hidden do bloco anterior até o draft consumi-lo ou o estacionamento guardá-lo; nenhuma
     *   operação de dispositivo acontece entre a resposta e concluir_draft_prefill_pendente ou
     *   estacionar_draft_prefill_pendente. Os anteriores dos sub-blocos k ≥ 1 são lidos do resíduo antes de ele ser
     *   liberado.
     */
    struct DraftPrefillPendente {
        bool ativo=false;
        bool pularCabeca=false;      ///< verdadeiro quando o bloco é intermediário do prompt (cabeça omitida)
        SubblocosDraftPrefillMTP subblocos;
        uint64_t residuo=0;          ///< endereço GPU F32[tokens,10240] do resíduo HC alvo
        int32_t posicao=0;           ///< posição inicial do bloco
        size_t tokens=0;             ///< tokens do bloco
    } draftPendente_;
    /**
     * Draft-prefill de um bloco intermediário do prompt, estacionado até a resposta do último bloco.
     * @llmdoc Só HOST: as linhas dos sub-blocos, a cópia do resíduo HC alvo num banco próprio (a arena do prefill já
     *   foi liberada para o bloco seguinte) e o hidden alvo do último token do bloco anterior (vazio em p0). O
     *   draft-prefill só escreve o KV causal do draft, que o alvo dos blocos seguintes não lê; por isso ele pode
     *   correr depois deles, na mesma ordem causal entre si, com as mesmas entradas.
     */
    struct DraftPrefillEstacionado {
        SubblocosDraftPrefillMTP subblocos;  ///< com os anteriores dos sub-blocos k ≥ 1 já lidos
        uint64_t residuo=0;                  ///< banco GPU F32[tokens,10240] com a cópia do resíduo HC alvo
        std::vector<float> anterior;         ///< hidden alvo do último token do bloco anterior; vazio em p0
        int32_t posicao=0;                   ///< posição inicial do bloco
    };
    std::vector<DraftPrefillEstacionado> estacionados_;  ///< em ordem causal; banco i para o i-ésimo estacionado
    std::vector<uint64_t> residuosEstacionados_;          ///< bancos GPU reservados antes do Engram (vazio: desligado)
    uint64_t bytesResiduoEstacionado_=0;                  ///< capacidade de cada banco
    /// VAGA-SOZINHA: falso faz estacionar_draft_prefill_pendente devolver false (o chamador conclui o draft antes da
    /// chamada seguinte, como sem banco). Só o lote justaposto o muda.
    bool estacionamentoLiberado_=true;
    std::map<uint32_t,ExecutorRedraftMTP*> executoresRedraft_;
    LoteDecodeMTP* loteDecode_ = nullptr;
    /**
     * Os três drafts do passo MTP num lançamento (programa draft-passo-m1x3: as passadas d1..d3 encadeadas no
     * dispositivo).
     * @llmdoc Os estados (KV do MTP e TRAB do MoE) são os do draft M1, aliasados pelo host: a d2 lê o argmax e o
     *   resíduo da d1 no próprio programa.
     */
    struct DraftsUnidos {
        const std::vector<Ligacao>& ls;
        ExecutorServe& ex;
        const Ligacao &entrada, &hidden;                    ///< argmax e resíduo do alvo (entradas da d1)
        std::array<const Ligacao*,3> comprimentos{}, saidas{};  ///< global.draft.dK.qsa.comprimentos e global.draft.dK
    };
    std::unique_ptr<DraftsUnidos> unidos_;
    /**
     * REDRAFT-FUNDIDO: os drafts unidos com o re-draft M=k do passo anterior no mesmo lançamento (programa
     * draft-passo-m1x3-r<k>: as tarefas do redraft-m<k> e as do draft-passo-m1x3, com as arestas do KV entre elas).
     * @llmdoc O resíduo do re-draft (linhas 0..k−1) e o hidden da âncora (linha k) não são copiados: os dois bindings
     *   de entrada apontam para as linhas do hidden do verify na GPU (host), intactas até o verify seguinte. Tokens e
     *   comprimentos do re-draft vão nas escritas imediatas do kernel de entradas; token e comprimentos dos drafts,
     *   como nos drafts unidos.
     */
    struct DraftsUnidosRedraft {
        const std::vector<Ligacao>& ls;
        ExecutorServe& ex;
        const Ligacao &entrada, &tokensRedraft, &comprimentosRedraft;  ///< argmax da d1; tokens e comprimentos do re-draft
        std::array<const Ligacao*,3> comprimentos{}, saidas{};          ///< global.draft.dK.qsa.comprimentos e global.draft.dK
    };
    std::map<uint32_t,std::unique_ptr<DraftsUnidosRedraft>> unidosRedraft_;  ///< por k = 1..3; vazio: re-draft avulso
    /**
     * REDRAFT-FUNDIDO: linhas do re-draft do último passo MTP ainda não enfileirado (0 = nenhum). Os tokens e
     * comprimentos dele estão em area.redraft_*; o hidden, nas linhas 0..k−1 do hidden do verify.
     * @llmdoc Consumido pelo lançamento juntado dos drafts seguintes (enfileirar_drafts) ou, antes de qualquer outro
     *   uso do lote, enfileirado avulso (liberar_redraft_adiado).
     */
    int32_t redraftAdiado_=0;
    const Ligacao &tokens_, &bonus_;
    int32_t contexto_maximo_, cap_, proxima_=0;
    int64_t vocab_, eos_;
    bool aberta_=false;            ///< há requisição aberta
    bool registroEncerrado_=false;  ///< a fase de registro terminou (encerrar_registro)
    std::array<int64_t,2> contexto_{};
    std::vector<float> anterior_=std::vector<float>(LARGURA_HIDDEN);
    /**
     * HIDDEN-NA-GPU: linha do hidden do verify (a4_.hidden, na GPU) que é o hidden alvo da próxima âncora; −1 quando
     * não há linha pendente na GPU: com a requisição aberta, o anterior_ do HOST vale; depois do `fim`, que descarta
     * a linha sem lê-la, o anterior_ fica obsoleto e só volta a valer quando o abrir o zera ou uma retomada
     * (retomar_prefixo, retomar_prefixo_externo) o sobrescreve.
     * @llmdoc Ligam a linha o mtp_em_lote com drafts unidos (n − 1, no lugar da leitura das quatro linhas para o HOST),
     *   o atender_passo_decode (linha 0) e o executar_passo_adaptativo_t8 (linha 0, onde o verify T = 8 copia a âncora
     *   seguinte). Leem a linha direto
     *   na GPU os drafts unidos do passo seguinte, o draft K = 7 do T = 8 neural e o slot da âncora do Prompt Lookup
     *   (gravar_slot_ancora_lookup); com −1 esses mesmos caminhos usam o anterior_, o que vale porque todos rodam
     *   numa linha `mtp`, que exige a requisição aberta. Qualquer outro consumidor do anterior_ chama antes
     *   materializar_anterior, que a lê da GPU com o lote fechado. O buffer só é reescrito pelo verify seguinte.
     */
    int32_t linhaAnteriorNaGPU_=-1;
    std::vector<float> logitsAncora_;  ///< logits da âncora do último `passo` da geração com log-probabilidades
    /**
     * CABECA-PODADA-DRAFT (conjunto guiado pelo texto): refaz a cauda da cabeça podada dos drafts unidos com os IDs do
     * prompt da requisição.
     * @llmdoc Chamado uma vez por requisição, no primeiro `mtp` (antes de qualquer lançamento de drafts dela), com os
     *   tokens das linhas do prompt. O host só enfileira a cópia no stream nulo e volta sem esperar; os drafts da
     *   requisição rodam depois dela, no mesmo stream.
     */
    std::function<void(const std::vector<int32_t>&)> cabecaTexto_;
    std::vector<int32_t> promptTexto_;  ///< tokens do prompt da requisição aberta, até o primeiro `mtp`
    bool cabecaTextoPendente_=false;    ///< a cauda da requisição aberta ainda não foi refeita
    /**
     * Anota tokens do prompt para a cauda guiada e para o histórico do Prompt Lookup.
     * @param tokens tokens validados da linha
     * @return void
     */
    void anotar_prompt(const std::vector<int64_t>& tokens) {
        if(cabecaTextoPendente_) for(const auto t:tokens) promptTexto_.push_back(int32_t(t));
        for(const auto t:tokens) historicoTokens_.push_back(int32_t(t));
    }
    /**
     * Refaz a cauda guiada no primeiro `mtp` da requisição.
     * @return void
     * @throws std::runtime_error os do callback do host (token fora do vocabulário ou HIP)
     */
    void preparar_cabeca_texto() {
        if(!cabecaTextoPendente_) return;
        cabecaTextoPendente_=false;
        cabecaTexto_(promptTexto_);
    }
    /**
     * DRAFTS-ANTECIPADOS: drafts unidos do passo seguinte já enfileirados (atrás do re-draft adiado) num lote fechado
     * e enviado à GPU antes da resposta, com as entradas do verify que não dependem das propostas atrás deles
     * (ENTRADAS-VERIFY-ANTECIPADAS).
     * @llmdoc Só antecipar_drafts_seguintes os liga e só o `mtp` com a mesma âncora e posição os consome
     *   (concluir_drafts); qualquer outra conclusão do lote (concluir_lote_decode) os descarta. Os slots do KV do draft
     *   que eles gravam são os que os drafts reais do mesmo comprimento regravam antes de ler.
     */
    struct DraftsAntecipados {
        bool ativos=false;
        int32_t ancora=0;        ///< âncora prevista (último id da resposta)
        int32_t posicao=0;       ///< posição prevista da âncora (proxima_ depois do passo)
        bool abertura=false;     ///< a abertura do verify também foi para a fila (ABERTURA-ANTECIPADA)
        std::array<uint64_t,3> propostas{};  ///< endereço GPU de cada proposta, com a abertura na fila
    } antecipados_;
    uint64_t requisicoes_=0;  ///< requisições abertas nesta troca; a última é a identidade passada ao prefill grande
    /**
     * Estado da abertura do bloco 1 na rota grande: a zeragem dos estados da requisição é adiada para depois da frente
     * da camada 0 do primeiro bloco; zeragemAdiadaPendente_ fica verdadeiro até ela executar.
     */
    bool zeragemAdiadaPendente_=false;
    /**
     * Alcance das posições da requisição: alcanceProximo_ é o que o `entrar` do lote declarou para a próxima abertura
     * da vaga (definir_alcance_zeragem) e alcanceAberto_ o da requisição aberta; 0 = o contexto inteiro.
     * @llmdoc O abrir e as retomadas consomem alcanceProximo_ (volta a 0) e o fim da requisição zera alcanceAberto_. O
     *   pool reserva as páginas [0, alcance/16) e todo passo confere que o maior índice que vai tocar fica abaixo dele.
     */
    uint32_t alcanceProximo_=0;
    uint32_t alcanceAberto_=0;
    /**
     * KVPREFIXO: estado HOST do prefixo guardado na posição G (fim ou meio de uma linha do prompt).
     * @llmdoc Junto com o banco do GuardaPrefixoServe, é tudo o que difere entre o estado vivo em G e o de uma
     *   requisição nova que calculasse os mesmos G ids com a mesma partição: controles GDN do alvo M1 (o executor grande
     *   os usa e o verify os copia), contexto n-gram do Engram, hidden alvo da linha G − 1 (anterior do draft-prefill do
     *   primeiro sub-bloco seguinte) e os ids (cauda guiada da cabeça podada e conferência por hash). A árvore Radix o
     *   compartilha entre vagas.
     */
public:
    struct PrefixoGuardado {
        int32_t posicao=0;                                          ///< G; 0 = nenhum prefixo válido
        std::vector<int32_t> ids;                                   ///< ids [0, G)
        AssinaturaMultimodal assinatura;                            ///< deslocamento do RoPE e imagens antes de G
        uint64_t fnv=0;                                             ///< fnv1a64_prefixo(ids, assinatura)
        std::array<int64_t,2> contexto{};                           ///< contexto n-gram depois da linha G − 1
        std::vector<float> anterior;                                ///< hidden alvo da linha G − 1
        std::vector<std::vector<std::array<int32_t,3>>> controles;  ///< ControlesGDN::Camada::estado do alvo M1
    };
private:
    PrefixoGuardado prefixo_;
    GuardaPrefixoServe* guardaPrefixo_=nullptr;
    GuardasNoBlocoServe guardasNoBloco_;         ///< guardas no meio da linha atendida, até o guardar_prefixo de cada uma
    bool fimEmEspera_=false;                     ///< os estados da guarda do fim estão no banco de espera
    PoolPaginasQSAServe* poolPaginas_=nullptr;   ///< pool paginado dos caches KV da QSA, comum às vagas
    uint32_t vagaPool_=0;                        ///< índice desta vaga no pool compartilhado
    /**
     * VISAO-PREFILL: entrada multimodal da requisição aberta (ou da que a primeira linha vai abrir).
     * @llmdoc multimodal_ vazio = texto puro (nenhum descritor nos executores). descritorMultimodal_ é o que os
     *   executores do prefill grande e do draft-prefill de bloco leem, vivo até limpar_multimodal (fim da requisição ou
     *   recusa da primeira linha).
     */
    PublicadorMultimodalServe* publicadorMultimodal_=nullptr;
    RequisicaoMultimodal multimodal_;
    prefill_grande::EntradaMultimodalPrefill descritorMultimodal_{};

    // Passos de uma vaga só (T = 8): Prompt Lookup e drafts K = 7.
    ExecutorAdaptativoB1Serve* adaptativoB1_=nullptr;
    // Proponente paralelo DFlash2 (dflash2_pesos=<dir>); nulo sem ele.
    ExecutorDFlash2Serve* dflash2B1_=nullptr;
    bool dflash2JanelaDraftPrefill_=false;
    int32_t lookupMinNgram_=7;
    int32_t lookupMinNgramLote_=7;
    int32_t adaptativoStreakLimiar_=3;
    bool passoSolo_=false;
    uint32_t totalRequisicao_=0;
    uint32_t maximoRequisicao_=0;
    megakernel::amostragem::ConfigAmostragemReq amostragem_{};
    std::vector<int32_t> historicoTokens_;
    int32_t streakAlta_=0;
    int32_t lookupCooldown_=0;

    /**
     * Comprimento mínimo efetivo do N-gram do Prompt Lookup em B1 solo: mantém `lookupMinNgram_` (7 por padrão) a frio e
     * reduz para `max(3, lookupMinNgram_ - 2)` durante streak de alta aceitação para religar T = 8 logo após um
     * campo variável/contador sem esperar 3 passos em T = 4, respeitando qualquer piso configurado em `3..8`.
     *
     * @return int32_t comprimento mínimo do N-gram no passo atual (`<= lookupMinNgram_`)
     * @llmdoc Nunca excede `lookupMinNgram_` quando `lote_lookup_min_ngram` é configurado em `3..6`.
     */
    int32_t min_ngram_lookup_b1() const noexcept {
        return (streakAlta_>=1) ? std::max<int32_t>(3,lookupMinNgram_-2) : lookupMinNgram_;
    }
    struct FilaVerificada {
        int32_t ancoraEsperada=-1;
        int32_t posicaoEsperada=-1;
        std::vector<int32_t> tokens;
        void limpar() { ancoraEsperada=-1; posicaoEsperada=-1; tokens.clear(); }
    } filaVerificada_;

    /**
     * Acha um binding nomeado com tipo e elementos exatos.
     * @param ls ligações do programa
     * @param nome nome do binding
     * @param tipo dtype esperado
     * @param n elementos esperados
     * @return const Ligacao& o binding único
     * @throws std::runtime_error binding ausente, repetido, peso ou com tipo/forma diferente
     * @llmdoc Exige identidade e forma; nunca aceita silenciosamente outro programa.
     */
    static const Ligacao& exigir(const std::vector<Ligacao>& ls,const std::string& nome,uint32_t tipo,uint64_t n) {
        const Ligacao* achado=nullptr;
        for(const auto& l:ls) if(l.nome==nome) {
            if(achado || l.tipo!=tipo || l.elementos!=n || l.categoria=="peso")
                throw std::runtime_error("MTP binding outside the contract: "+nome);
            achado=&l;
        }
        if(!achado) throw std::runtime_error("missing MTP binding: "+nome);
        return *achado;
    }
    /**
     * Confere um token contra o vocabulário.
     * @param token id
     * @return void
     * @throws std::runtime_error token fora de [0, vocabulário)
     * @llmdoc Valida token antes de qualquer escrita no estado.
     */
    void validar_token(int64_t token) const {
        if(token<0 || token>=vocab_) throw std::runtime_error("MTP token outside the vocabulary");
    }
    /**
     * Confere a escolha do alvo numa posição do verify.
     * @param token id escolhido pela GPU, ou `-1` quando o maior logit não é finito
     * @param posicao posição absoluta do token de entrada
     * @return void
     * @throws std::runtime_error logits não finitos, ou token fora de [0, vocabulário)
     * @llmdoc Roda antes de qualquer token do passo ser entregue ou de o estado avançar.
     */
    void validar_escolha(int64_t token,int32_t posicao) const {
        if(token==-1) throw std::runtime_error("MTP verify: non-finite logits at position "+std::to_string(posicao));
        validar_token(token);
    }
    /**
     * Enfileira a zeragem dos estados da requisição: alvo M1, verify M4 e draft, nessa ordem, cada banco uma vez.
     * @return void
     * @throws std::runtime_error: falha do executor ao zerar ou banco comum com tamanhos divergentes
     * @llmdoc O executor grande a chama na camada 0 do primeiro bloco (agendar_zeragem_abertura). Os caches k, v e
     *   comprimido da QSA ficam no pool paginado comum às vagas e à árvore Radix e nunca são zerados: os kernels da QSA
     *   param no comprimento da linha.
     */
    void zerar_estados_abertura() {
        std::map<uint64_t,uint64_t> vistos;
        const auto visitar=[&](ExecutorServe& ex,const Ligacao& e) {
            const auto [it,novo]=vistos.emplace(ex.endereco_dispositivo(e.buffer),e.bytes);
            if(!novo) {
                if(it->second!=e.bytes) throw std::runtime_error("state alias with a mismatched size: "+e.nome);
                return;
            }
            if(!termina_com(e.nome,".k_cache") && !termina_com(e.nome,".v_cache") &&
               !termina_com(e.nome,".compressed_key_cache")) ex.zerar(e.buffer);
        };
        for(auto* a:{&a1_,&a4_}) for(const auto* e:a->b.estados) visitar(a->ex,*e);
        for(const auto& l:ld_) if(l.categoria=="estado") visitar(ed_,l);
    }
    /**
     * Confere que o maior índice que um passo vai tocar fica abaixo do alcance declarado no `entrar`.
     * @param maiorPosicao maior posição que o passo grava ou lê nos caches da QSA
     * @param origem nome do passo em inglês, para a mensagem
     * @return void
     * @throws std::runtime_error índice no alcance ou acima dele (o servidor passou do total + máximo declarados)
     * @llmdoc O pool só reserva as páginas do alcance. Com alcance 0 a vaga tem o contexto inteiro e nada se confere.
     */
    void conferir_alcance(int64_t maiorPosicao,const char* origem) const {
        if(alcanceAberto_ && maiorPosicao>=int64_t(alcanceAberto_))
            throw std::runtime_error(std::string(origem)+" touches position "+std::to_string(maiorPosicao)+
                                     ", outside the request's declared range ("+std::to_string(alcanceAberto_)+")");
    }
    /**
     * Estado novo de requisição.
     *
     * @return void
     * @throws std::runtime_error: registro ainda aberto, páginas recusadas pelo pool ou zeragem já agendada
     * @llmdoc Caches quentes de pesos/Engram não são estados de sequência. A zeragem dos estados é agendada no executor
     *   grande, que a enfileira depois da frente da camada 0 do primeiro bloco, que não lê estados. Consome o alcance
     *   declarado no `entrar`.
     */
    void abrir() {
        if(!registroEncerrado_) throw std::runtime_error("request opened before the end of the registration phase");
        for(auto* a:{&a1_,&a4_}) a->gdn.preparar(a->ls,int32_t(a->b.M),cap_);
        poolPaginas_->preparar_vaga_fria(vagaPool_,alcance_paginas_proximo());
        alcanceAberto_=alcanceProximo_;
        alcanceProximo_=0;
        zeragemAdiadaPendente_=true;
        prefillGrande_->agendar_zeragem_abertura([this] {
            zerar_estados_abertura();
            zeragemAdiadaPendente_=false;
        });
        contexto_={eos_,eos_};proxima_=0;aberta_=true;++requisicoes_;
        std::fill(anterior_.begin(),anterior_.end(),0.0f);
        linhaAnteriorNaGPU_=-1;
        promptTexto_.clear();cabecaTextoPendente_=true;
        historicoTokens_.clear();
        filaVerificada_.limpar();
        streakAlta_=0;
        lookupCooldown_=0;
        if(dflash2B1_) dflash2B1_->resetar_requisicao();
    }
    /**
     * HIDDEN-NA-GPU: traz para o anterior_ do HOST a linha do hidden do verify que os drafts unidos copiariam na GPU.
     *
     * @return void
     * @throws std::runtime_error lote do decode aberto (a leitura síncrona exige a sessão sem lote) ou leitura recusada
     * @llmdoc Sem linha pendente na GPU não faz nada. Lê as linhas 0..linha do a4_.hidden e copia a última para o
     *   anterior_. Chamado antes de todo consumidor do anterior_ no HOST: linha que não é `mtp` nem `fim` (depois de
     *   concluir o lote pendente; o `fim` descarta a linha sem lê-la) e draft-prefill.
     */
    void materializar_anterior() {
        if(linhaAnteriorNaGPU_<0) return;
        if(loteDecode_->aberto()) throw std::runtime_error("anchor hidden on the GPU read with the decode batch open");
        std::vector<float> h(size_t(linhaAnteriorNaGPU_+1)*LARGURA_HIDDEN);
        a4_.ex.ler(a4_.hidden.buffer,h.data(),h.size()*sizeof(float));
        std::copy_n(h.data()+size_t(linhaAnteriorNaGPU_)*LARGURA_HIDDEN,LARGURA_HIDDEN,anterior_.begin());
        linhaAnteriorNaGPU_=-1;
    }
    /**
     * Copia o estado lógico ReplaySSM de uma forma para outra.
     * @param destino forma que recebe
     * @param origem forma de onde sai
     * @return void
     * @throws std::runtime_error controle do destino sem par na origem
     * @llmdoc Transfere apenas o estado lógico ReplaySSM entre formas, casando os controles por nome.
     */
    void sincronizar_gdn(Alvo& destino,const Alvo& origem) {
        for(auto& d:destino.gdn.camadas) {
            const std::string& nome=destino.ls[d.buffer].nome;
            const auto it=std::find_if(origem.gdn.camadas.begin(),origem.gdn.camadas.end(),[&](const auto& o) {
                return origem.ls[o.buffer].nome==nome;
            });
            if(it==origem.gdn.camadas.end()) throw std::runtime_error("MTP control without a pair: "+nome);
            d.estado=it->estado;
        }
    }
    /**
     * Confere as entradas do verify contra a forma, o contexto e o vocabulário.
     *
     * @param tokens âncora e as três propostas
     * @param posicao posição da âncora
     * @return void
     * @throws std::runtime_error: forma/contexto ou token fora do vocabulário
     * @llmdoc Só HOST, antes de qualquer escrita.
     */
    void conferir_bloco_alvo(const std::vector<int64_t>& tokens,int32_t posicao) const {
        if(tokens.size()!=a4_.b.M || posicao<0 || int64_t(posicao)+a4_.b.M>contexto_maximo_)
            throw std::runtime_error("target block beyond the shape/context");
        for(auto t:tokens) validar_token(t);
    }
    /**
     * Abre o lote do decode se fechado e enfileira nele; em erro no enfileiramento, conclui antes de relançar.
     *
     * @tparam Enfileirar função sem argumentos que só enfileira (escritas, cópias, leituras e lançamentos)
     * @param enfileirar trabalho a enfileirar
     * @return void
     * @throws std::runtime_error a causa original do enfileiramento, a abertura recusada ou o lote fechado com drafts
     *   antecipados ainda não consumidos nem descartados
     * @llmdoc A conclusão no erro garante que o dispositivo não leia memória fixada depois de o processo desenrolar;
     *   a falha secundária da conclusão não substitui a causa. Com drafts antecipados o lote já foi fechado: quem o
     *   conclui desliga antecipados_ antes.
     */
    template<class Enfileirar>
    void enfileirar_no_lote(Enfileirar enfileirar) {
        if(antecipados_.ativos) throw std::runtime_error("enqueue into an already closed decode batch with early drafts");
        if(!loteDecode_->aberto()) loteDecode_->iniciar();
        try { enfileirar(); }
        catch(...) {
            try { loteDecode_->concluir(); } catch(...) {}
            throw;
        }
    }
    /**
     * Enfileira a forma avulsa do re-draft no lote do decode.
     * @param linhas linhas do re-draft (1..3), com tokens e comprimentos já em area.redraft_*
     * @return void
     * @throws std::runtime_error entradas não causais ou enfileiramento recusado
     * @llmdoc Tokens e comprimentos vão nos argumentos do kernel de entradas; o resíduo é copiado na GPU das primeiras
     *   linhas do hidden do verify, que só o verify seguinte reescreve, depois na mesma fila.
     */
    void enfileirar_redraft_avulso(int32_t linhas) {
        const auto& area=loteDecode_->area();
        enfileirar_redraft_mtp(area.redraft_tokens,area.redraft_comprimentos,
                               a4_.ex.endereco_dispositivo(a4_.hidden.buffer),uint32_t(linhas),executoresRedraft_);
    }
    /**
     * REDRAFT-FUNDIDO: enfileira avulso, no lote do decode, o re-draft adiado que nenhum lançamento juntado consumiu.
     *
     * @return void
     * @throws std::runtime_error enfileiramento recusado (o lote é concluído antes de relançar, enfileirar_no_lote)
     * @llmdoc Sem re-draft adiado não faz nada. Chamada antes de qualquer outro uso do lote ou do KV do draft: no
     *   início de concluir_lote_decode e antes do slot da âncora do Prompt Lookup.
     */
    void liberar_redraft_adiado() {
        if(!redraftAdiado_) return;
        const int32_t k=redraftAdiado_;
        redraftAdiado_=0;
        enfileirar_no_lote([&] { enfileirar_redraft_avulso(k); });
    }
    /**
     * Enfileira os três drafts do passo no lote do decode, num lançamento, sem cerca.
     *
     * @param ancora token do primeiro draft (validado)
     * @param comprimento slot KV do primeiro draft; o draft j usa comprimento + j
     * @return void
     * @throws std::runtime_error comprimento fora do contexto, re-draft adiado que não termina na linha da âncora ou
     *   enfileiramento recusado (o lote já foi concluído por enfileirar_no_lote)
     * @llmdoc HIDDEN-NA-GPU: com a âncora numa linha do hidden do verify, o kernel de entradas do lançamento copia os
     *   40 960 bytes dela na fila de compute; sem linha na GPU (primeiro passo depois do prefill), o anterior_ vai da
     *   memória fixada. REDRAFT-FUNDIDO: com re-draft adiado de k linhas, o programa draft-passo-m1x3-r<k> leva o
     *   re-draft e os drafts num lançamento só; o resíduo do re-draft e o hidden da âncora são bindings nas linhas do
     *   hidden do verify, sem cópia. Se o lote já estava aberto (re-draft avulso do passo anterior), os drafts entram
     *   atrás dele na mesma fila.
     */
    void enfileirar_drafts(int32_t ancora,int32_t comprimento) {
        if(comprimento<0 || int64_t(comprimento)+3>contexto_maximo_)
            throw std::runtime_error("draft length outside the context");
        if(redraftAdiado_ && redraftAdiado_!=linhaAnteriorNaGPU_)
            throw std::logic_error("deferred re-draft that does not end at the anchor's verify line");
        auto& area=loteDecode_->area();
        area.draft_token=ancora;
        for(int32_t j=0;j<3;++j) area.draft_comprimentos[j]=comprimento+j;
        if(redraftAdiado_) {
            const uint32_t k=uint32_t(redraftAdiado_);
            redraftAdiado_=0;
            (void)conferir_redraft_mtp(area.redraft_tokens,area.redraft_comprimentos,k,executoresRedraft_);
            auto& v=*unidosRedraft_.at(k);
            const uint32_t bytes=k*uint32_t(sizeof(int32_t));
            enfileirar_no_lote([&] {
                v.ex.enfileirar_escrita(v.entrada.buffer,&area.draft_token,4);
                for(size_t j=0;j<3;++j) v.ex.enfileirar_escrita(v.comprimentos[j]->buffer,&area.draft_comprimentos[j],4);
                v.ex.enfileirar_execucao_com_entradas({{v.tokensRedraft.buffer,area.redraft_tokens,bytes},
                                                       {v.comprimentosRedraft.buffer,area.redraft_comprimentos,bytes}},{});
                for(size_t j=0;j<3;++j) v.ex.enfileirar_leitura(v.saidas[j]->buffer,&area.draft_saidas[j],4);
            });
            return;
        }
        auto& u=*unidos_;
        const bool hiddenNaGPU=linhaAnteriorNaGPU_>=0;
        if(!hiddenNaGPU) std::copy_n(anterior_.data(),LARGURA_HIDDEN,area.draft_hidden);  // primeiro passo após o prefill
        enfileirar_no_lote([&] {
            u.ex.enfileirar_escrita(u.entrada.buffer,&area.draft_token,4);
            if(!hiddenNaGPU) u.ex.enfileirar_escrita(u.hidden.buffer,area.draft_hidden,LARGURA_HIDDEN*4);
            for(size_t j=0;j<3;++j) u.ex.enfileirar_escrita(u.comprimentos[j]->buffer,&area.draft_comprimentos[j],4);
            if(hiddenNaGPU) {
                const uint64_t origem=a4_.ex.endereco_dispositivo(a4_.hidden.buffer)+
                                      uint64_t(linhaAnteriorNaGPU_)*LARGURA_HIDDEN*sizeof(float);
                u.ex.enfileirar_execucao_com_entradas({},{u.hidden.buffer,origem,LARGURA_HIDDEN*4});
            } else u.ex.enfileirar_execucao();
            for(size_t j=0;j<3;++j) u.ex.enfileirar_leitura(u.saidas[j]->buffer,&area.draft_saidas[j],4);
        });
    }
    /**
     * Endereço GPU da proposta de cada draft no programa que os lançou.
     *
     * @param redraft linhas do re-draft que foram no mesmo lançamento (0 = drafts unidos sem re-draft)
     * @return std::array<uint64_t,3> endereços I32, na ordem dos drafts
     * @throws std::runtime_error executor dos drafts sem endereços de dispositivo
     */
    std::array<uint64_t,3> enderecos_das_propostas(int32_t redraft) const {
        const auto ler=[](const auto& programa) {
            std::array<uint64_t,3> r{};
            for(size_t j=0;j<3;++j) r[j]=programa.ex.endereco_dispositivo(programa.saidas[j]->buffer);
            return r;
        };
        return redraft ? ler(*unidosRedraft_.at(uint32_t(redraft))) : ler(*unidos_);
    }
    /**
     * Conclui o lote com os drafts e confere as propostas.
     *
     * @return std::vector<int32_t> as três propostas, conferidas depois da cerca
     * @throws std::runtime_error falha do dispositivo ou proposta fora do vocabulário
     * @llmdoc Serve igual ao lote ainda aberto e ao lote já fechado por antecipar_drafts_seguintes (aí a conclusão só
     *   espera).
     */
    std::vector<int32_t> concluir_drafts() {
        loteDecode_->concluir();
        const auto& area=loteDecode_->area();
        std::vector<int32_t> ids(area.draft_saidas,area.draft_saidas+3);
        for(const auto id:ids) validar_token(id);
        return ids;
    }
    /**
     * Um token pelo prefill grande, com o draft dele em seguida (transição M1 do decode).
     *
     * @param token token da posição
     * @param posicao posição na requisição
     * @return int32_t argmax do target
     * @throws std::runtime_error: posição fora do alcance, lote pendente com erro ou falha do executor
     * @llmdoc O bloco de uma linha preserva o M-RoPE das imagens e os 5 taps HC do DFlash2.
     */
    int32_t passo(int32_t token,int32_t posicao) {
        concluir_lote_decode();
        conferir_alcance(posicao,"single-token step");
        const int32_t id=bloco_prefill_grande({int64_t(token)},posicao);
        concluir_draft_prefill_pendente();
        return id;
    }
    /**
     * Consome o alvo uma vez por chamada e deixa o draft-prefill do bloco pendente para depois da resposta.
     * @param tokens ids reais já conferidos
     * @param posicao posição inicial comprometida
     * @param pularCabeca verdadeiro nos blocos intermediários do prompt (omite finalHC + lm_head e devolve -1 se a cabeça foi pulada)
     * @return int32_t greedy da última posição target, ou -1 quando `pularCabeca` omitiu a cabeça
     * @throws std::runtime_error alvo ou resíduo fora do contrato, ou draft-prefill anterior ainda pendente
     * @llmdoc O argmax do alvo não depende do draft: o draft-prefill (KV causal do draft, consumido só pelo
     *   primeiro passo MTP) vai para concluir_draft_prefill_pendente, chamado logo depois de a resposta sair e antes de
     *   qualquer outra linha. No último bloco do prompt isso o tira do TTFT; nos intermediários, a linha seguinte o
     *   estaciona. O resíduo continua reservado até o draft terminar ou ser copiado pelo estacionamento.
     *   A linha vai em uma ou mais chamadas do alvo (linhas_primeira_chamada: a parte M8B e depois o resto). Antes de
     *   cada chamada seguinte, o draft pendente da anterior é estacionado ou, sem banco, concluído, porque a chamada
     *   seguinte reusa a arena. A resposta é o argmax da última chamada.
     */
    int32_t bloco_prefill_grande(const std::vector<int64_t>& tokens,int32_t posicao,bool pularCabeca=false) {
        if (draftPendente_.ativo) throw std::runtime_error("large MTP block with a previous draft-prefill pending");
        const size_t primeira = guardasNoBloco_.fim.linhas ? tokens.size()
                                                      : prefillGrande_->linhas_primeira_chamada(uint32_t(tokens.size()));
        if (!primeira || primeira > tokens.size()) throw std::runtime_error("invalid large MTP prefill line split");
        const auto paginas = poolPaginas_->tabela_vaga(vagaPool_);
        int32_t argmax = -1;
        for (size_t inicioParte = 0; inicioParte < tokens.size();) {
            const size_t fimParte = inicioParte ? tokens.size() : primeira;
            const bool pularCabecaParte = pularCabeca || (fimParte < tokens.size());
            if (inicioParte && !estacionar_draft_prefill_pendente()) concluir_draft_prefill_pendente();
            const std::vector<int64_t> parte(tokens.begin() + inicioParte, tokens.begin() + fimParte);
            const int32_t posicaoParte = posicao + int32_t(inicioParte);
            auto subblocos = planejar_subblocos_draft_prefill(parte,posicaoParte,contexto_maximo_,vocab_);
            if (dflash2B1_) dflash2B1_->descarregar_taps_pendentes();
            if (guardasNoBloco_.fim.linhas) {
                if (parte.size() != tokens.size()) throw std::runtime_error("prefix guard inside a line split in two calls");
                prefillGrande_->definir_guarda_no_bloco(&guardasNoBloco_);
            }
            const auto resultado = prefillGrande_->executar(requisicoes_ - 1,parte,posicaoParte,
                a1_.gdn,paginas,contexto_,proxima_,pularCabecaParte);
            if (resultado.linhas != parte.size() || !resultado.residuoHC)
                throw std::runtime_error("large MTP prefill residual outside the contract");
            if (!pularCabecaParte || resultado.argmax != -1) validar_token(resultado.argmax);
            if (dflash2B1_) {
                const int32_t tailLen = std::min<int32_t>(int32_t(parte.size()), 2048);
                const int32_t posTail = posicaoParte + int32_t(parte.size()) - tailLen;
                dflash2B1_->injetar_contexto_prefill(posTail, tailLen);
            }
            draftPendente_ = {true,pularCabecaParte,std::move(subblocos),resultado.residuoHC,posicaoParte,parte.size()};
            argmax = resultado.argmax;
            inicioParte = fimParte;
        }
        return argmax;
    }

    /**
     * Escolhe o primeiro sub-bloco `k_ini` da janela final do draft-prefill em prompts de chamada única desde
     * `posicao == 0` (`!pularCabeca`) quando DFlash2 está ativo em `B=1`.
     * @return size_t índice do primeiro sub-bloco a executar (`0` preserva todos os sub-blocos)
     * @llmdoc Ativa exclusivamente quando `posicao == 0 && !pularCabeca` (bloco único e final do prompt, sem abrir
     *   buracos no meio de prompts multi-bloco nem omitir o slot `posicao - 1` em retomadas `posicao > 0`). Os
     *   sub-blocos `k >= k_ini` (`ini = linhasIniciais[k_ini]`, múltiplo de 2048) gravam os slots
     *   `[ini - 1, totalTokens - 2]`, e logo **após** `enfileirar_bloco` as páginas `[0, ini / 16)` (slots
     *   `[0, ini - 1]`, inclusive o grupo de fronteira `[ini - 4 .. ini - 1]` cujo 4º slot foi tocado pela linha 0 de
     *   `k_ini`) recebem a sentinela NaN quieto `0x7fc07fc0u` (mapeada em `-INFINITY` por
     *   `draft_qsa_pontuar_lote_m16`). Isso preserva slots `[ini, totalTokens - 2]` íntegros no fim do prefill
     *   (`>= 511` grupos completos no prefill, que completam `>= 512 = GRUPOS_ORCAMENTO` grupos limpos logo após
     *   `draft_qsa_preparar` gravar o slot `totalTokens - 1` no 1º passo de decode).
     */
    size_t subbloco_inicial_janela_final_draft() const noexcept {
        if (draftPendente_.pularCabeca || draftPendente_.posicao != 0 || !dflash2JanelaDraftPrefill_ || !dflash2B1_ ||
            !multimodal_.vazia())
            return 0;
        const auto& iniciais = draftPendente_.subblocos.linhasIniciais;
        size_t k_ini = 0;
        for (size_t k = 1; k < iniciais.size(); ++k)
            if (draftPendente_.tokens >= size_t(iniciais[k]) + LINHAS_SUBBLOCO_DRAFT_PREFILL) k_ini = k;
        return k_ini;
    }

    /**
     * Lê do resíduo ainda cedido os hiddens das fronteiras dos sub-blocos k ≥ max(1, kInicio) do draft pendente.
     * @param kInicio primeiro sub-bloco que será executado (`0` lê todas as fronteiras `k >= 1`)
     * @return void
     * @throws std::runtime_error leitura recusada pelo executor
     * @llmdoc Uma linha de 40 KiB por sub-bloco executado além do primeiro, D2H com o alvo já concluído.
     */
    void ler_anteriores_subblocos_pendente(size_t kInicio = 0) {
        auto& subblocos = draftPendente_.subblocos;
        subblocos.anteriores.assign(subblocos.linhas.size() - 1, std::vector<float>(LARGURA_HIDDEN));
        for (size_t k = std::max<size_t>(1, kInicio); k < subblocos.linhas.size(); ++k)
            prefillGrande_->ler_linha_hidden(subblocos.linhasIniciais[k] - 1, subblocos.anteriores[k - 1].data(),
                                             LARGURA_HIDDEN);
    }
    /**
     * Fecha o bloco do alvo cujo resíduo já não tem consumidor: último hidden, resíduo e controles do verify.
     * @return void
     * @throws std::runtime_error leitura do último hidden ou liberação do resíduo recusadas
     */
    void fechar_bloco_prefill() {
        prefillGrande_->ler_ultimo_hidden(anterior_.data(),LARGURA_HIDDEN);
        prefillGrande_->liberar_residuo();
        sincronizar_gdn(a4_,a1_);
    }
public:
    /**
     * Executa, numa chamada e em ordem causal, os draft-prefill estacionados e o pendente, e fecha o bloco pendente.
     * @return void
     * @throws std::runtime_error executor de bloco, leitura do último hidden ou liberação do resíduo recusados
     * @llmdoc O protocolo do lote chama depois de publicar a resposta da linha, na thread da vaga e antes da linha
     *   seguinte: o draft-prefill de uma vaga nunca atravessa a linha de outra. O materializar_anterior do pendente vem
     *   antes do draft: ele lê o hidden do alvo (a4_), que nenhum draft-prefill escreve. Lista e pendente são esvaziados
     *   antes do lançamento: uma falha encerra o processo (protocolo estrito) sem segunda tentativa sobre caches
     *   parcialmente escritos. Sem nada a rodar, volta na hora.
     */
    void concluir_draft_prefill_pendente() {
        if (estacionados_.empty() && !draftPendente_.ativo) return;
        std::vector<DraftPrefillEstacionado> estacionados;
        estacionados.swap(estacionados_);
        const bool pendente = draftPendente_.ativo;
        size_t kIniPendente = 0;
        if (pendente) {
            kIniPendente = subbloco_inicial_janela_final_draft();
            if (kIniPendente == 0) materializar_anterior();
            ler_anteriores_subblocos_pendente(kIniPendente);
            draftPendente_.ativo = false;
        }
        std::vector<BlocoDraftPrefillMTP> blocos;
        for (const auto& estacionado : estacionados)
            anexar_subblocos_draft_prefill(blocos,estacionado.subblocos,estacionado.residuo,
                                           estacionado.posicao ? estacionado.anterior.data() : nullptr);
        if (pendente)
            anexar_subblocos_draft_prefill(blocos,draftPendente_.subblocos,draftPendente_.residuo,
                                           draftPendente_.posicao ? anterior_.data() : nullptr,kIniPendente);
        const uint32_t paginasOmitidas = kIniPendente ? draftPendente_.subblocos.linhasIniciais[kIniPendente] / 16u : 0u;
        draftBloco_->executar(blocos,0u,paginasOmitidas);
        if (pendente) fechar_bloco_prefill();
    }
private:

    /**
     * Estaciona o draft-prefill pendente de um bloco intermediário do prompt e libera a arena para o bloco seguinte.
     * @return bool true se estacionou; false sem pendente, sem banco livre ou com o estacionamento bloqueado pelo lote
     *   (liberar_estacionamento(false)); nos casos false o chamador conclui
     * @throws std::runtime_error resíduo maior que o banco, cópia, leitura do último hidden ou liberação recusadas
     * @llmdoc O draft-prefill de um bloco só escreve o KV causal do draft, lido pelos draft-prefill seguintes e pelo
     *   primeiro passo MTP; o alvo do bloco seguinte não o lê. Por isso ele sai do caminho entre blocos e roda depois
     *   da resposta do último bloco, fora do TTFT, na mesma ordem causal. Aqui: o resíduo HC cedido é copiado (D2D,
     *   cercado) para o banco do estacionado, o hidden anterior é guardado junto, e em seguida o bloco fecha
     *   (fechar_bloco_prefill). As entradas do draft são as mesmas, então o KV do draft sai com os mesmos bits.
     */
    bool estacionar_draft_prefill_pendente() {
        if (!estacionamentoLiberado_ || !draftPendente_.ativo ||
            estacionados_.size() >= residuosEstacionados_.size())
            return false;
        const uint64_t bytes = uint64_t(draftPendente_.tokens) * LARGURA_HIDDEN * sizeof(float);
        if (bytes > bytesResiduoEstacionado_)
            throw std::runtime_error("draft-prefill residual above the parking bank");
        materializar_anterior();
        ler_anteriores_subblocos_pendente();
        draftPendente_.ativo = false;
        DraftPrefillEstacionado estacionado;
        estacionado.residuo = residuosEstacionados_[estacionados_.size()];
        prefillGrande_->copiar_residuo(estacionado.residuo,bytes);
        if (draftPendente_.posicao) estacionado.anterior = anterior_;
        estacionado.subblocos = std::move(draftPendente_.subblocos);
        estacionado.posicao = draftPendente_.posicao;
        fechar_bloco_prefill();
        estacionados_.push_back(std::move(estacionado));
        return true;
    }

    /** Transição M1 que um passo MTP numa posição exigiria (nenhum dos dois motivos = segue em M4). */
    struct TransicaoM1 {
        bool cauda_contexto=false;  ///< a cauda física do contexto é menor que quatro
        bool anel_gdn=false;        ///< alguma camada da GDN tem w + 4 > CAP
        int32_t w=0;                ///< w da primeira camada que pede a transição pelo anel (registro)
    };
    /**
     * Confere se o passo MTP na posição exige a transição M1, sem mudar estado.
     * @param posicao posição da âncora
     * @return TransicaoM1 motivos da transição (a cauda tem precedência sobre o anel, como no mtp)
     * @llmdoc A cauda física menor que quatro usa explicitamente a forma M1, sem lançar fora do pool reservado. A troca
     *   T1→T4 não pode enfileirar w+4>CAP, nem em modo de dobra: consome pela forma Native M1 até a dobra já existente
     *   liberar o anel, preservando o calendário/estado do prefill M1. Lê só posição, contexto e o estado lógico da GDN
     *   do verify, que não mudam entre o fim de um passo e o começo do seguinte: mtp e antecipar_drafts_seguintes
     *   decidem igual.
     */
    TransicaoM1 transicao_m1(int32_t posicao) const {
        TransicaoM1 t;
        if(int64_t(posicao)+4>contexto_maximo_) { t.cauda_contexto=true;return t; }
        for(const auto& c:a4_.gdn.camadas) for(const auto& estado:c.estado) if(estado[1]+4>cap_) {
            t.anel_gdn=true;t.w=estado[1];return t;
        }
        return t;
    }
    /**
     * Gera propostas, verifica e publica n entradas; retorna n saídas, incluindo o bônus/corretivo.
     *
     * @param ancora último id gerado (ainda não consumido)
     * @param posicao posição da âncora
     * @param limite máximo de tokens a comprometer (1..4)
     * @return std::vector<int32_t> os n ids gerados
     * @throws std::runtime_error pedido fora do contexto, CORPO64 incoerente com o argmax ou âncora cujo passo tocaria
     *   posição fora do alcance (conferir_alcance com p + ZERAGEM_FOLGA_MTP)
     * @llmdoc As transições M1 (cauda do contexto, anel da GDN, transicao_m1) concluem antes o lote pendente.
     */
    std::vector<int32_t> mtp(int32_t ancora,int32_t posicao,int32_t limite) {
        if(posicao<1 || limite<1 || limite>4 || posicao>=contexto_maximo_)
            throw std::runtime_error("MTP request outside the context/limit");
        validar_token(ancora);
        conferir_alcance(int64_t(posicao)+ZERAGEM_FOLGA_MTP,"MTP step");
        const auto transicao=transicao_m1(posicao);
        if(!transicao.cauda_contexto && !transicao.anel_gdn) return mtp_em_lote(ancora,posicao,limite);
        std::fprintf(stderr,"mtp transition_m1 position=%d reason=%s w=%d cap=%d\n",posicao,
                     transicao.cauda_contexto ? "tail_context" : "ring_gdn",transicao.w,cap_);
        const int32_t id=passo(ancora,posicao);
        historicoTokens_.push_back(ancora);
        if(dflash2B1_ && !dflash2B1_->usar_dflash2()) dflash2B1_->registrar_passo_mtp3();
        return {id};
    }
    /**
     * Confere o CORPO64 do verify contra o argmax e as propostas e devolve o compromisso n.
     *
     * @param entradas âncora e as três propostas entregues ao verify
     * @param greedy argmax das quatro linhas, já no vocabulário
     * @param bonus num_bonus lido do verify
     * @param saidas mtp.tokens lido do verify
     * @param limite máximo de tokens a comprometer (1..4)
     * @return int32_t n comprometidos, âncora incluída
     * @throws std::runtime_error num_bonus fora de 0..3, prefixo ou tokens do CORPO64 divergentes do argmax
     * @llmdoc Conferência inteira do CORPO64, não sampler alternativo: qualquer discrepância encerra a sessão. A
     *   publicação PLE usa este n efetivo, inclusive com limite de geração menor que o prefixo aceito.
     */
    static int32_t conferir_CORPO64(const std::vector<int64_t>& entradas,const std::vector<int32_t>& greedy,int32_t bonus,
                                    const std::vector<int32_t>& saidas,int32_t limite) {
        if(bonus<0 || bonus>3) throw std::runtime_error("num_bonus outside 0..3");
        int32_t prefixo=0;
        while(prefixo<3 && entradas[size_t(prefixo+1)]==greedy[size_t(prefixo)]) ++prefixo;
        if(prefixo!=bonus) throw std::runtime_error("CORPO64 diverged from the greedy prefix");
        for(int32_t j=0;j<4;++j)
            if(saidas[size_t(j)]!=(j<=bonus?greedy[size_t(j)]:-1)) throw std::runtime_error("CORPO64 tokens differ");
        return std::min(bonus+1,limite);
    }
    /**
     * Avança o estado lógico do HOST depois de um verify M4: GDN, janela n-gram, histórico e posição.
     *
     * @param entradas âncora e propostas entregues ao verify
     * @param n linhas comprometidas, a partir da âncora
     * @return void
     * @throws std::runtime_error controle GDN sem par entre as formas
     * @llmdoc Comum ao passo MTP e ao `passo` da geração. Só estado do HOST: os bancos da GPU já foram gravados pelo verify,
     *   e a publicação do PLE usa o mesmo n.
     */
    void avancar_estado_verify(const std::vector<int64_t>& entradas,int32_t n) {
        a4_.gdn.depois(std::vector<int32_t>(a4_.gdn.camadas.empty() ? 0 : a4_.gdn.camadas[0].estado.size(),n));
        sincronizar_gdn(a1_,a4_);
        for(int32_t j=0;j<n;++j) {
            contexto_={contexto_[1],entradas[size_t(j)]};
            historicoTokens_.push_back(int32_t(entradas[size_t(j)]));
        }
        proxima_+=n;
    }
    /**
     * Fecha o passo MTP no HOST: estado lógico (GDN, janela n-gram, posição, histórico), registro e saídas.
     *
     * @param entradas âncora e propostas entregues ao verify
     * @param bonus num_bonus conferido
     * @param saidas mtp.tokens conferido
     * @param n comprometidos
     * @param posicao posição da âncora
     * @param limite limite pedido (só registro)
     * @return std::vector<int32_t> os n ids gerados
     * @throws std::runtime_error controle GDN sem par entre as formas
     * @llmdoc Só depois de o verify e a publicação estarem concluídos ou enfileirados na mesma fila do re-draft. O
     *   servidor lê a linha `mtp verificado` do stderr para a aceitação dos drafts.
     */
    std::vector<int32_t> fechar_passo_mtp(const std::vector<int64_t>& entradas,int32_t bonus,std::vector<int32_t> saidas,
                                         int32_t n,int32_t posicao,int32_t limite) {
        avancar_estado_verify(entradas,n);
        std::fprintf(stderr,"mtp verificado posicao=%d drafts_aceitos=%d comprometidos=%d limite=%d%s\n",posicao,bonus,n,
                     limite,marca_sequencia_stderr());
        saidas.resize(size_t(n));
        return saidas;
    }
    /** Entradas do verify que não dependem das propostas dos drafts (ENTRADAS-VERIFY-ANTECIPADAS). */
    struct EntradasVerify {
        int32_t comprimentos[AreaFixadaDecodeMTP::LINHAS_VERIFY]{};  ///< posicao + j, j < M
        int64_t contexto[2]{};                                        ///< os dois tokens anteriores à âncora
        int32_t inicios[2]{};                                         ///< {0, M}
        std::vector<int32_t> controles;                               ///< {ini, w, modo, p} de cada camada GDN, em ordem
    };
    /**
     * Calcula as entradas do verify que não dependem das propostas, para a âncora na posição dada.
     *
     * @param a forma do verify (a4_)
     * @param posicao posição da âncora
     * @return EntradasVerify comprimentos, contexto e inícios do Engram e controles GDN (depois de a.gdn.antes())
     * @throws std::runtime_error: forma maior que LINHAS_VERIFY, controles acima de MAXIMO_CONTROLES_GDN ou os de
     *   controle_gdn_antes
     * @llmdoc Os controles só dependem do estado lógico da GDN, que muda no fim do passo. Chama a.gdn.antes(): `atual`
     *   passa a ser o do passo desta posição.
     */
    EntradasVerify montar_entradas_verify(Alvo& a,int32_t posicao) {
        if(a.b.M>AreaFixadaDecodeMTP::LINHAS_VERIFY) throw std::runtime_error("verify larger than the pinned memory rows");
        EntradasVerify r;
        for(size_t j=0;j<a.b.M;++j) r.comprimentos[j]=posicao+int32_t(j);
        r.contexto[0]=contexto_[0];r.contexto[1]=contexto_[1];
        r.inicios[0]=0;r.inicios[1]=int32_t(a.b.M);
        a.gdn.antes();
        for(const auto& c:a.gdn.camadas) for(const auto& controle:c.atual) r.controles.insert(r.controles.end(),controle.begin(),controle.end());
        if(r.controles.size()>AreaFixadaDecodeMTP::MAXIMO_CONTROLES_GDN*4)
            throw std::runtime_error("verify GDN controls above the pinned memory");
        return r;
    }
    /**
     * Grava na memória fixada as entradas do verify que não dependem das propostas.
     *
     * @param a forma do verify (a4_)
     * @param posicao posição da âncora
     * @return void
     * @throws std::runtime_error: os de montar_entradas_verify
     * @llmdoc Só depois da conclusão do lote que leu esses campos (contrato da AreaFixadaDecodeMTP).
     */
    void preencher_entradas_verify(Alvo& a,int32_t posicao) {
        const auto e=montar_entradas_verify(a,posicao);
        auto& area=loteDecode_->area();
        std::copy_n(e.comprimentos,AreaFixadaDecodeMTP::LINHAS_VERIFY,area.verify_comprimentos);
        std::copy_n(e.contexto,2,area.verify_contexto);
        std::copy_n(e.inicios,2,area.verify_inicios);
        std::copy(e.controles.begin(),e.controles.end(),area.verify_controles_gdn);
    }
    /**
     * Enfileira, da memória fixada, as entradas do verify que não dependem das propostas.
     *
     * @param a forma do verify (a4_)
     * @return void
     * @throws std::runtime_error: enfileiramento recusado pelo executor
     * @llmdoc Contexto e inícios do Engram, comprimentos de cada QSA e o controle de cada camada GDN, num lançamento só
     *   que os dispersa; vale com o lote aberto e também depois do fechamento.
     */
    void enfileirar_entradas_verify(Alvo& a) {
        auto& area=loteDecode_->area();
        std::vector<uint32_t> buffers;
        std::vector<const void*> origens;
        std::vector<uint64_t> tamanhos;
        const size_t total=2+a.b.comprimentos.size()+a.gdn.camadas.size();
        buffers.reserve(total);origens.reserve(total);tamanhos.reserve(total);
        const auto anexar=[&](uint32_t buffer,const void* origem,uint64_t bytes) {
            buffers.push_back(buffer);origens.push_back(origem);tamanhos.push_back(bytes);
        };
        anexar(a.b.engram_contexto->buffer,area.verify_contexto,16);
        anexar(a.b.engram_inicios->buffer,area.verify_inicios,8);
        for(const auto* c:a.b.comprimentos) anexar(c->buffer,area.verify_comprimentos,AreaFixadaDecodeMTP::LINHAS_VERIFY*4);
        size_t deslocamento=0;
        for(const auto& c:a.gdn.camadas) {
            anexar(c.buffer,area.verify_controles_gdn+deslocamento,c.atual.size()*sizeof(ControleGDN));
            deslocamento+=c.atual.size()*4;
        }
        if(!a.ex.enfileirar_dispersao_entradas(buffers,origens,tamanhos))
            throw std::runtime_error("verify executor without the input scatter launch");
    }
    /**
     * Verify M4 em lote: Engram no fluxo do lote; entradas, lançamento, leituras do aceite e, quando o n já é
     * determinado pelo num_bonus, a publicação PLE numa fila só, com uma cerca.
     *
     * @param tokens âncora e as três propostas (validadas)
     * @param posicao posição da âncora
     * @param publicarNoVerify true quando n = num_bonus + 1 por construção (limite 4)
     * @param entradasAntecipadas true quando antecipar_drafts_seguintes já enfileirou comprimentos, contexto, inícios
     *   e controles GDN desta âncora (drafts antecipados consumidos)
     * @param logitsInteiros true quando o chamador vai ler os logits da âncora (ler_logits_verify)
     * @return void
     * @throws std::runtime_error: forma/contexto, Engram, enfileiramento recusado ou falha do dispositivo
     * @llmdoc Token e espelho I64 vão nos argumentos do kernel de entradas; as leituras de argmax, num_bonus e
     *   mtp.tokens vão para a fila antes da publicação avulsa, que grava só o histórico da conv PLE. O hidden fica na
     *   GPU (HIDDEN-NA-GPU). A gravação Engram vai no stream nulo antes do lançamento, sem parar a GPU
     *   (ENGRAM-FLUXO-DECODE): o lote dos drafts já concluiu e ninguém lê o nível quente em voo.
     */
    void verificar_em_lote(const std::vector<int64_t>& tokens,int32_t posicao,bool publicarNoVerify,bool entradasAntecipadas,
                           bool logitsInteiros) {
        Alvo& a=a4_;
        conferir_bloco_alvo(tokens,posicao);
        if(redraftAdiado_) throw std::runtime_error("verify with a deferred re-draft not consumed by the drafts");
        a.ex.preparar_engram_bloco_no_fluxo(tokens,contexto_);
        lancar_verify(tokens,posicao,publicarNoVerify,entradasAntecipadas,logitsInteiros);
    }
    /**
     * Lança o verify com o Engram já na fila e espera o fim do lote.
     *
     * @param tokens âncora e as três propostas (validadas)
     * @param posicao posição da âncora
     * @param publicarNoVerify true quando n = num_bonus + 1 por construção (limite 4)
     * @param entradasAntecipadas true quando as entradas que não dependem das propostas já estão na fila
     * @param logitsInteiros true quando o chamador vai ler os logits da âncora
     * @return void
     * @throws std::runtime_error: enfileiramento recusado ou falha do dispositivo
     */
    void lancar_verify(const std::vector<int64_t>& tokens,int32_t posicao,bool publicarNoVerify,bool entradasAntecipadas,
                       bool logitsInteiros) {
        Alvo& a=a4_;
        auto& area=loteDecode_->area();
        std::fill_n(area.verify_token_i32,AreaFixadaDecodeMTP::MAXIMO_TOKEN,0);
        for(size_t j=0;j<tokens.size();++j) { area.verify_token_i32[j]=int32_t(tokens[j]);area.verify_espelho_i64[j]=tokens[j]; }
        if(!entradasAntecipadas) preencher_entradas_verify(a,posicao);
        const bool publicacaoFundida=publicarNoVerify && a.ex.suporta_publicacao_verify_fundida();
        enfileirar_no_lote([&] {
            constexpr size_t LINHAS=AreaFixadaDecodeMTP::LINHAS_VERIFY;
            if(!entradasAntecipadas) enfileirar_entradas_verify(a);
            a.ex.definir_publicar_no_verify_proximo(publicacaoFundida);
            auto amostragem=megakernel::amostragem::montar_param_amostragem(amostragem_,uint64_t(posicao));
            amostragem.logits_inteiros=logitsInteiros ? 1u : 0u;
            a.ex.definir_amostragem_proximo(&amostragem,1u);
            a.ex.enfileirar_execucao_com_entradas(
                {{a.b.token->buffer,area.verify_token_i32,uint32_t(a.b.token->elementos*4)},
                 {a.b.token_i64->buffer,area.verify_espelho_i64,uint32_t(LINHAS*8)}},{});
            if(!a.ex.enfileirar_leitura_resumo_verify(area.verify_argmax)) {
                a.ex.enfileirar_leitura(a.b.argmax->buffer,area.verify_argmax,LINHAS*4);
                a.ex.enfileirar_leitura(bonus_.buffer,&area.verify_bonus,4);
                a.ex.enfileirar_leitura(tokens_.buffer,area.verify_saidas,LINHAS*4);
            }
            if(publicarNoVerify && !publicacaoFundida) a.ex.enfileirar_publicacao_ple(nullptr);
        });
        loteDecode_->concluir();
    }
    /** Solta a GPU da espera do Engram e esquece a marca do fim se o passo sair por exceção antes de esperar o verify. */
    struct DesistenciaEngram {
        ExecutorServe& ex;    ///< executor do verify
        LoteDecodeMTP& lote;  ///< lote do decode
        /** @llmdoc Depois da entrega e da conclusão do verify não faz nada. */
        ~DesistenciaEngram() { ex.desistir_engram_adiado();lote.esquecer_marca(); }
    };
    /**
     * VERIFY-ADIANTADO: lança o resto do verify do passo enquanto os drafts antecipados ainda rodam.
     *
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @return bool true se o verify foi para a fila, à espera do Engram
     * @throws std::runtime_error lançamento recusado
     * @llmdoc Tudo o que o verify lê já está na fila ou é conhecido, menos as linhas do Engram, que dependem das propostas. O
     *   lançamento do grafo custa mais ao HOST do que a abertura à GPU; adiantado, ele sai do caminho, e a GPU só para se
     *   a entrega do Engram demorar mais do que a abertura. A marca do fim leva tudo num envio só (LoteDecodeMTP::marcar_fim).
     */
    bool adiantar_verify_seguinte(int32_t ancora,int32_t posicao) {
        if(!a4_.ex.suporta_publicacao_verify_fundida()) return false;
        const auto amostragem=megakernel::amostragem::montar_param_amostragem(amostragem_,uint64_t(posicao));
        if(!a4_.ex.adiantar_verify(ancora,antecipados_.propostas,a4_.ex.endereco_dispositivo(a4_.b.token_i64->buffer),amostragem,
                                   loteDecode_->area().verify_argmax)) return false;
        try { loteDecode_->marcar_fim(); }
        catch(...) {
            a4_.ex.desistir_engram_adiado();
            throw;
        }
        return true;
    }
    /**
     * Entrega o Engram ao verify adiantado e espera o fim dele.
     *
     * @param tokens âncora e as três propostas
     * @param posicao posição da âncora
     * @return void
     * @throws std::runtime_error: forma/contexto, Engram ou falha do dispositivo
     * @llmdoc As leituras do aceite e a publicação do PLE já estão na fila. O lote dos drafts foi concluído pelo chamador.
     *   Se o HOST ficou parado e a GPU desistiu da espera, o verify é refeito. O KV e os registros da GDN são regravados nas
     *   mesmas posições; a dobra da GDN, que já entrou nos checkpoints, sai do controle (desfazer_dobra); e o PLE não foi
     *   publicado, porque a publicação lê a marca de passo anulado.
     */
    void concluir_verify_adiantado(const std::vector<int64_t>& tokens,int32_t posicao) {
        conferir_bloco_alvo(tokens,posicao);
        if(redraftAdiado_) throw std::runtime_error("verify with a deferred re-draft not consumed by the drafts");
        a4_.ex.entregar_engram_adiado(tokens,contexto_);
        enfileirar_no_lote([] {});
        loteDecode_->concluir();
        if(!a4_.ex.engram_adiado_vencido()) return;
        std::fprintf(stderr,"mtp verify repeated position=%d reason=engram_deadline%s\n",posicao,marca_sequencia_stderr());
        desfazer_dobra(std::numeric_limits<int32_t>::max());
        a4_.ex.regravar_engram_adiado();
        lancar_verify(tokens,posicao,true,false,false);
    }
    /**
     * Prompt Lookup com uma vaga: grava o slot posicao − 1 do KV do draft com a âncora e o hidden dela, no lugar do d1
     * que o Lookup pula, levando junto o re-draft adiado quando ele termina na linha da âncora.
     *
     * @param ancora último id gerado (token do slot posicao − 1)
     * @param posicao posição da âncora
     * @return void
     * @throws std::runtime_error falha HIP do executor adaptativo ou conclusão do lote recusada
     * @llmdoc O plano vem de planejar_slot_ancora_lookup. Com o hidden na GPU, o slot usa a linha
     *   linhaAnteriorNaGPU_ do hidden do verify (a mesma que o ramo neural copia), nunca a linha redraftAdiado_; o
     *   re-draft adiado que termina nessa linha vai no mesmo executar_redraft, e o de outro tamanho vai avulso no lote,
     *   que se conclui antes. Com o hidden no HOST, o anterior_ vai por H2D num draft K = 1 no slot posicao − 1, cuja
     *   proposta se descarta. O lote do decode tem de estar concluído na entrada. Muda só o KV do draft (e com ele a
     *   taxa de aceite); os tokens são o argmax do alvo. O re-draft fica na fila, antes do verify do mesmo passo.
     */
    void gravar_slot_ancora_lookup(int32_t ancora,int32_t posicao) {
        const auto plano=planejar_slot_ancora_lookup(linhaAnteriorNaGPU_,redraftAdiado_);
        if(plano.redraftAvulso) {
            liberar_redraft_adiado();
            loteDecode_->concluir();
        }
        if(plano.hiddenNoHOST) {
            int32_t descartado=ancora;
            adaptativoB1_->executar_drafts_k(ancora,0u,anterior_.data(),posicao-1,1,&descartado);
            return;
        }
        const auto& area=loteDecode_->area();
        int32_t rtoks[4]={};
        int32_t rcomps[4]={};
        for(int32_t j=0;j<plano.linhasRedraft;++j) {
            rtoks[j]=area.redraft_tokens[j];
            rcomps[j]=area.redraft_comprimentos[j];
        }
        rtoks[plano.linhasRedraft]=ancora;
        rcomps[plano.linhasRedraft]=posicao-1;
        const uint64_t hid_gpu=a4_.ex.endereco_dispositivo(a4_.hidden.buffer)+
                               uint64_t(plano.linhaInicial)*LARGURA_HIDDEN*sizeof(float);
        adaptativoB1_->executar_redraft(rtoks,rcomps,plano.linhasRedraft+1,hid_gpu);
        redraftAdiado_=0;
    }
    /**
     * Verifica se o passo atual em B1 solo atende todas as invariantes físicas para o verify adaptativo T = 8 (δ = 0).
     *
     * @param posicao posição da âncora
     * @param limite limite pedido pelo protocolo (precisa ser 4)
     * @param restantes_saida saída: limite máximo de tokens a comprometer (<= 8)
     * @return bool verdadeiro se o anel GDN (w <= 8 em cap = 16), contexto, alcance e saldo da requisição permitem T = 8
     * @llmdoc Nunca especula além de maximoRequisicao_ nem toca páginas fora de alcanceAberto_.
     */
    bool pode_adaptativo_t8(int32_t posicao,int32_t limite,int32_t& restantes_saida) const {
        if(!passoSolo_ || limite!=4 || cap_<16) return false;
        if(!maximoRequisicao_ || int64_t(posicao)+8>=int64_t(contexto_maximo_)) return false;
        if(alcanceAberto_ && int64_t(posicao)+9>=int64_t(alcanceAberto_)) return false;
        const int64_t rest=int64_t(totalRequisicao_)+int64_t(maximoRequisicao_)-1-int64_t(posicao);
        if(rest<6) return false;
        for(const auto& cam:a4_.gdn.camadas) {
            if(cam.estado.empty() || cam.estado[0][1]+8>cap_) return false;
        }
        restantes_saida=int32_t(std::min<int64_t>(8,rest));
        return true;
    }
    /**
     * Executa um passo adaptativo B1 com verify T = 8 (âncora + 7 propostas, VALU δ = 0) e bufferização transparente
     * de tokens excedentes em filaVerificada_.
     *
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @param limite limite do protocolo (4)
     * @param limite_t8 máximo a comprometer (6..8)
     * @param lk resultado pré-computado do Prompt Lookup (se encontrou, pula 100% os 7 drafts neurais!)
     * @param usar_dflash2 sem Lookup, propõe com o DFlash2 em vez dos drafts neurais
     * @return std::vector<int32_t> primeiros min(n, limite) tokens (excedentes ficam em filaVerificada_)
     * @throws std::runtime_error divergência CORPO64 ou falha HIP
     * @llmdoc Mantém 100% δ = 0 contra B1 verify-m4: atualiza Draft KV para todas as linhas aceitas, copia o hidden da
     *   próxima âncora para a4_.hidden[0] e deixa o estado do motor idêntico ao de um passo T = 4 normal.
     */
    std::vector<int32_t> executar_passo_adaptativo_t8(int32_t ancora,int32_t posicao,int32_t limite,int32_t limite_t8,
                                                      const ResultadoLookupDraft& lk,bool usar_dflash2) {
        if(antecipados_.ativos) concluir_lote_decode();
        if(loteDecode_->aberto()) loteDecode_->concluir();
        auto& area=loteDecode_->area();
        const uint64_t base_hid_a4=a4_.ex.endereco_dispositivo(a4_.hidden.buffer);

        // 1) Atualiza KV do draft para re-draft adiado e sobrepõe na CPU os controles GDN + aquecimento Engram da âncora.
        std::array<int32_t,7> props{};
        std::vector<ControleGDN> controles;
        controles.reserve(a4_.gdn.camadas.size());
        const auto preparar_cpu=[&]() {
            for(auto& cam:a4_.gdn.camadas) {
                const auto& e=cam.estado.at(0);
                if(e[1]+8>cap_) throw std::runtime_error("adaptive T=8 with w+8 > cap");
                const ControleGDN c={e[0],e[1],e[1]>0 ? 1 : 0,e[2]};
                cam.atual={c};
                controles.push_back(c);
            }
            adaptativoB1_->aquecer_engram_ancora(ancora,contexto_);
        };
        const bool usou_lookup=lk.encontrou && lk.quantidade>=7;
        const bool usou_dflash2=!usou_lookup && usar_dflash2;
        if(usou_lookup) {
            gravar_slot_ancora_lookup(ancora,posicao);
            for(int j=0;j<7;++j) props[size_t(j)]=lk.propostas[size_t(j)];
            preparar_cpu();
        } else if(usou_dflash2) {
            gravar_slot_ancora_lookup(ancora,posicao);
            dflash2B1_->propor_bloco_t8(ancora,posicao,props.data(),preparar_cpu);
        } else {
            if(redraftAdiado_>0) {
                adaptativoB1_->executar_redraft(area.redraft_tokens,area.redraft_comprimentos,redraftAdiado_,base_hid_a4);
                redraftAdiado_=0;
            }
            const uint64_t hid_anc_gpu=(linhaAnteriorNaGPU_>=0)
                ? (base_hid_a4+uint64_t(linhaAnteriorNaGPU_)*LARGURA_HIDDEN*sizeof(float))
                : 0u;
            adaptativoB1_->executar_drafts_k(ancora,hid_anc_gpu,hid_anc_gpu ? nullptr : anterior_.data(),
                                             posicao-1,7,props.data(),preparar_cpu);
        }
        for(int j=0;j<7;++j) validar_token(props[size_t(j)]);

        // 2) Monta o vetor de entradas T = 8 (controles GDN já calculados em paralelo com o draft).
        std::array<int64_t,8> entradas{};
        entradas[0]=ancora;
        for(int j=0;j<7;++j) entradas[size_t(j+1)]=props[size_t(j)];

        // 3) Executa verify T = 8 + publicação PLE/GDN + re-draft das (n-1) linhas aceitas + cópia da âncora para a4_.hidden[0].
        const auto res=adaptativoB1_->executar_verify_t8(entradas,contexto_,posicao,controles,limite_t8,base_hid_a4,
                                                         amostragem_.ativa() ? &amostragem_ : nullptr);

        // 4) Valida CORPO64 estrito nas 8 posições: maior logit em T = 0, sorteio da posição em T > 0.
        for(int j=0;j<8;++j) validar_escolha(res.greedy[size_t(j)],posicao+j);
        int32_t prefixo=0;
        while(prefixo<7 && entradas[size_t(prefixo+1)]==res.greedy[size_t(prefixo)]) ++prefixo;
        if(prefixo!=res.bonus) throw std::runtime_error("adaptive T=8 CORPO64 diverged from the verified prefix");
        for(int32_t j=0;j<8;++j)
            if(res.saidas[size_t(j)]!=(j<=res.bonus ? res.greedy[size_t(j)] : -1))
                throw std::runtime_error("tokens CORPO64 adaptive T=8 mismatch");
        const int32_t n=std::min(res.bonus+1,limite_t8);
        if(n!=res.comprometidos) throw std::runtime_error("adaptive T=8 committed count differs");

        // 5) Avança estado lógico HOST (GDN, contexto Engram, posição, histórico, hidden na GPU em linha 0).
        for(auto& cam:a4_.gdn.camadas) cam.estado[0]=controle_gdn_depois(cam.atual[0],n,8,cap_);
        sincronizar_gdn(a1_,a4_);
        for(int32_t j=0;j<n;++j) {
            contexto_={contexto_[1],entradas[size_t(j)]};
            historicoTokens_.push_back(int32_t(entradas[size_t(j)]));
        }
        proxima_+=n;
        linhaAnteriorNaGPU_=0;
        redraftAdiado_=0;

        if(usou_lookup) {
            lookupCooldown_=(res.bonus<=1) ? 1 : 0;
        } else if(lookupCooldown_>0) {
            --lookupCooldown_;
        }
        streakAlta_=(res.bonus>=5) ? (streakAlta_+1) : 0;
        if(dflash2B1_) {
            dflash2B1_->injetar_contexto_pos_verify(posicao,n);
            if(usou_dflash2) {
                dflash2B1_->registrar_passo_dflash2(n);
                if(!dflash2B1_->usar_dflash2()) streakAlta_=0;
            } else {
                dflash2B1_->registrar_passo_mtp3();
            }
        }

        std::fprintf(stderr,"mtp adaptativo_t8 posicao=%d origem=%s aceitos=%d comprometidos=%d limite_t8=%d%s\n",
                     posicao,usou_lookup ? "lookup" : (usou_dflash2 ? "dflash2" : "neural"),res.bonus,n,limite_t8,
                     marca_sequencia_stderr());

        // 6) Entrega os primeiros min(n, limite) tokens e guarda o excedente em filaVerificada_.
        const int32_t entregar=std::min(n,limite);
        std::vector<int32_t> ret(res.saidas.begin(),res.saidas.begin()+entregar);
        if(n>entregar) {
            filaVerificada_.ancoraEsperada=res.saidas[size_t(entregar-1)];
            filaVerificada_.posicaoEsperada=posicao+entregar;
            filaVerificada_.tokens.assign(res.saidas.begin()+entregar,res.saidas.begin()+n);
        } else {
            filaVerificada_.limpar();
            antecipar_drafts_seguintes(ret,limite);
        }
        return ret;
    }
    /**
     * Passo MTP em lote: drafts (uma cerca), verify com publicação (uma cerca) e re-draft enfileirado num lote que fica
     * aberto até o próximo uso do dispositivo.
     *
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @param limite máximo de tokens a comprometer (1..4)
     * @return std::vector<int32_t> os n ids gerados
     * @throws std::runtime_error falha de enfileiramento/conclusão, proposta fora do vocabulário ou CORPO64 incoerente
     * @llmdoc O HOST precisa das três propostas para o Engram do verify (ids calculados no HOST), por isso há uma
     *   cerca depois dos drafts. Com os drafts antecipados e uma vaga, o verify já está na fila atrás deles e só espera
     *   essa entrega na GPU (VERIFY-ADIANTADO). Com limite 4, n = num_bonus + 1 e a publicação vai no lote do verify, sem
     *   a escrita do bônus (o verify já gravou o mesmo valor no mesmo endereço); senão vai, com o bônus escrito da memória fixada, no
     *   lote do re-draft, depois da conferência. O re-draft (n − 1 linhas) fica adiado para o lançamento juntado dos
     *   drafts seguintes (REDRAFT-FUNDIDO, com uma vaga) ou enfileirado avulso: a resposta sai com ele em voo, os
     *   drafts do passo seguinte entram atrás dele na mesma fila, e qualquer linha que não é `mtp` o conclui antes.
     *   ENGRAM-ANTECIPADO: antes dos drafts, a leitura das linhas Engram da âncora começa no HOST (só leitura da
     *   tabela). DRAFTS-ANTECIPADOS: o `mtp` com a âncora e a posição previstas só conclui o lote já enviado; outra
     *   âncora o descarta. Com uma vaga, o passo de T = 8 (Prompt Lookup, DFlash2 ou drafts neurais) substitui este
     *   quando cabe (executar_passo_adaptativo_t8).
     */
    std::vector<int32_t> mtp_em_lote(int32_t ancora,int32_t posicao,int32_t limite) {
        auto& area=loteDecode_->area();

        // DFlash2 T = 8, Prompt Lookup de 7 ou drafts neurais T = 8 com uma vaga. O token de cada posição não depende dos
        // rascunhos, com ou sem temperatura.
        int32_t limite_t8=0;
        if(pode_adaptativo_t8(posicao,limite,limite_t8)) {
            const ResultadoLookupDraft lk7=(lookupCooldown_==0)
                ? buscar_lookup_ngram(historicoTokens_,ancora,7,min_ngram_lookup_b1(),8,vocab_)
                : ResultadoLookupDraft{};
            const bool tem_lk7=(lk7.encontrou && lk7.quantidade>=7);
            bool usar_df2=false;
            if(dflash2B1_) {
                if(!dflash2B1_->contexto_alinhado(posicao)) {
                    dflash2B1_->sair_ativo_sem_penalidade();
                } else {
                    if(!tem_lk7 && !dflash2B1_->usar_dflash2() && dflash2B1_->pode_ativar_passo(streakAlta_))
                        dflash2B1_->ativar_por_streak();
                    usar_df2=dflash2B1_->usar_dflash2();
                }
            }
            const bool usar_neural=!usar_df2 && (streakAlta_>=adaptativoStreakLimiar_);
            if(tem_lk7 || usar_df2 || usar_neural)
                return executar_passo_adaptativo_t8(ancora,posicao,limite,limite_t8,lk7,usar_df2);
        }

        // A abertura antecipada só serve ao verify desta vaga sozinha: se outra entrou no passo, os drafts são refeitos.
        const bool antecipados=antecipados_.ativos && antecipados_.ancora==ancora && antecipados_.posicao==posicao &&
                               (!antecipados_.abertura || passoSolo_);
        if(antecipados_.ativos && !antecipados) concluir_lote_decode();
        // Com a abertura na fila, o resto do verify vai atrás dela já: só o Engram espera as propostas no HOST.
        const bool adiantado=antecipados && antecipados_.abertura && limite==4 && adiantar_verify_seguinte(ancora,posicao);
        antecipados_={};
        const DesistenciaEngram desistencia{a4_.ex,*loteDecode_};
        if(!antecipados) a4_.ex.antecipar_engram_bloco({int64_t(ancora)},contexto_);

        // Prompt Lookup com uma vaga: pula os drafts sempre que há match N-gram exato.
        std::vector<int32_t> propostas;
        bool usouLookupPasso=false;
        const int32_t minNgramB1=min_ngram_lookup_b1();
        if(!antecipados && passoSolo_ && lookupCooldown_==0) {
            const auto lk3=buscar_lookup_ngram(historicoTokens_,ancora,3,minNgramB1,8,vocab_);
            if(lk3.encontrou && lk3.quantidade>=3) {
                if(loteDecode_->aberto()) loteDecode_->concluir();
                gravar_slot_ancora_lookup(ancora,posicao);
                propostas={lk3.propostas[0],lk3.propostas[1],lk3.propostas[2]};
                usouLookupPasso=true;
            }
        }
        if(propostas.empty()) {
            if(!antecipados) enfileirar_drafts(ancora,posicao-1);
            propostas=concluir_drafts();
            // Em lote B2..B4, só substitui propostas por Lookup com N-gram longo de altíssima confiança (N >= 7).
            if(!passoSolo_ && lookupCooldown_==0) {
                const auto lk3=buscar_lookup_ngram(historicoTokens_,ancora,3,lookupMinNgramLote_,8,vocab_);
                if(lk3.encontrou && lk3.quantidade>=3) {
                    propostas={lk3.propostas[0],lk3.propostas[1],lk3.propostas[2]};
                    usouLookupPasso=true;
                }
            }
        }
        const std::vector<int64_t> entradas{ancora,propostas[0],propostas[1],propostas[2]};
        const bool publicarNoVerify=limite==4;
        if(adiantado) concluir_verify_adiantado(entradas,posicao);
        else verificar_em_lote(entradas,posicao,publicarNoVerify,antecipados,false);
        const std::vector<int32_t> greedy(area.verify_argmax,area.verify_argmax+AreaFixadaDecodeMTP::LINHAS_VERIFY);
        for(size_t j=0;j<greedy.size();++j) validar_escolha(greedy[j],posicao+int32_t(j));
        const int32_t bonus=area.verify_bonus;
        std::vector<int32_t> saidas(area.verify_saidas,area.verify_saidas+AreaFixadaDecodeMTP::LINHAS_VERIFY);
        const int32_t n=conferir_CORPO64(entradas,greedy,bonus,saidas,limite);
        if(usouLookupPasso) lookupCooldown_=(bonus==0) ? 1 : 0;
        else if(lookupCooldown_>0) --lookupCooldown_;
        streakAlta_=(bonus==3) ? (streakAlta_+1) : 0;
        if(dflash2B1_) {
            if(!passoSolo_) dflash2B1_->sair_ativo_sem_penalidade();
            dflash2B1_->injetar_contexto_pos_verify(posicao,n);
            dflash2B1_->registrar_passo_mtp3();
        }
        linhaAnteriorNaGPU_=n-1;
        for(int32_t j=0;j<n-1;++j) {
            area.redraft_tokens[j]=int32_t(entradas[size_t(j+1)]);
            area.redraft_comprimentos[j]=posicao+j;
        }
        const bool adiar=n>1 && unidosRedraft_.count(uint32_t(n-1));
        const bool avulso=n>1 && !adiar;
        if(!publicarNoVerify || avulso) enfileirar_no_lote([&] {
            if(!publicarNoVerify) {
                area.publicacao_bonus=n-1;
                a4_.ex.enfileirar_publicacao_ple(&area.publicacao_bonus);
            }
            if(avulso) enfileirar_redraft_avulso(n-1);
        });
        if(adiar) redraftAdiado_=n-1;
        auto r=fechar_passo_mtp(entradas,bonus,std::move(saidas),n,posicao,limite);
        antecipar_drafts_seguintes(r,limite);
        return r;
    }
    /**
     * DRAFTS-ANTECIPADOS: enfileira os drafts do passo seguinte atrás do re-draft, fecha o lote e o envia à GPU antes de
     * a resposta sair; começa também a leitura Engram da âncora seguinte.
     *
     * @param gerados ids da resposta deste passo (o último é a âncora seguinte)
     * @param limite limite pedido neste passo
     * @return void
     * @throws std::runtime_error enfileiramento ou fechamento recusado (o lote é concluído antes de relançar)
     * @llmdoc A âncora (o último id gerado, que o condutor manda de volta) e a posição (proxima_) do passo seguinte já
     *   são conhecidas aqui, e os drafts dependem só delas, da linha n − 1 do hidden do verify (na GPU,
     *   HIDDEN-NA-GPU) e do KV do draft, que o re-draft deixa pronto antes deles na mesma fila: são o mesmo lançamento,
     *   com as mesmas entradas, que o mtp_em_lote seguinte enfileiraria. Só o `mtp` com essa âncora e posição os
     *   consome (concluir_drafts); qualquer outra conclusão os descarta (concluir_lote_decode), e os slots do KV do
     *   draft que eles gravaram (comprimento..comprimento+2, além do comprometido) são regravados pelo draft de mesmo
     *   comprimento antes de qualquer leitura. Não antecipa: sem a linha do verify na GPU, quando o passo seguinte seria
     *   transição M1 (transicao_m1), T = 8 ou Prompt Lookup, ou no fim provável da geração (limite < 4 todo
     *   comprometido, que no condutor zera o restante, ou EOS do n-gram na resposta), onde só gastaria GPU antes do
     *   `fim`.
     *   ENTRADAS-VERIFY-ANTECIPADAS: depois do fechamento, as entradas do verify desta âncora que não dependem das
     *   propostas (comprimentos, contexto e inícios do Engram, controles GDN) vão para a memória fixada e para a fila: a
     *   conclusão dos drafts não as espera, e a GPU as copia enquanto o HOST confere as propostas e prepara o Engram.
     *   Nenhum lançamento entre elas e o verify as lê ou escreve.
     *   ABERTURA-ANTECIPADA: com a vaga sozinha no passo, o embedding e as camadas do verify antes do PLE vão atrás
     *   dessas entradas, com as propostas copiadas na GPU: só o PLE lê o Engram, então a GPU as calcula enquanto o HOST
     *   acorda, confere as propostas e prepara o Engram. Ela vai para a placa no envio do verify adiantado
     *   (adiantar_verify_seguinte), que o `mtp` seguinte lança com os drafts ainda rodando. Com mais vagas não, porque o
     *   verify vai num programa conjunto e o Prompt Lookup pode trocar as propostas.
     */
    void antecipar_drafts_seguintes(const std::vector<int32_t>& gerados,int32_t limite) {
        if(linhaAnteriorNaGPU_<0 || gerados.empty()) return;
        if(limite<4 && int32_t(gerados.size())==limite) return;
        for(const auto id:gerados) if(id==eos_) return;
        const auto transicao=transicao_m1(proxima_);
        if(transicao.cauda_contexto || transicao.anel_gdn) return;
        const int32_t ancora=gerados.back(),posicao=proxima_;
        if(passoSolo_) {
            int32_t lim_t8=0;
            const bool quer_t8=pode_adaptativo_t8(posicao,4,lim_t8);
            const bool df2_prox=dflash2B1_ && dflash2B1_->contexto_alinhado(posicao) &&
                                (dflash2B1_->usar_dflash2() || dflash2B1_->pode_ativar_passo(streakAlta_));
            if(quer_t8 && (streakAlta_>=adaptativoStreakLimiar_ || df2_prox)) return;
            if(lookupCooldown_==0) {
                const int32_t minNgramLk=min_ngram_lookup_b1();
                const int32_t qtdMin=quer_t8 ? 7 : 3;
                const auto lk=buscar_lookup_ngram(historicoTokens_,ancora,qtdMin,minNgramLk,8,vocab_);
                if(lk.encontrou && lk.quantidade>=qtdMin) return;
            }
        }
        const int32_t redraft=redraftAdiado_;  // vai no mesmo lançamento dos drafts, que o zera
        enfileirar_drafts(ancora,posicao-1);
        bool abertura=false;
        std::array<uint64_t,3> propostas{};
        try {
            loteDecode_->fechar();
            preencher_entradas_verify(a4_,posicao);
            enfileirar_entradas_verify(a4_);
            if(passoSolo_) {
                propostas=enderecos_das_propostas(redraft);
                abertura=a4_.ex.antecipar_abertura_verify(ancora,propostas);
            }
        }
        catch(...) {
            try { loteDecode_->concluir(); } catch(...) {}
            throw;
        }
        antecipados_={true,ancora,posicao,abertura,propostas};
        a4_.ex.antecipar_engram_bloco({int64_t(ancora)},contexto_);
    }
public:
    /**
     * Registra o executor dos passos de uma vaga só: verify T = 8, drafts K = 7 e re-draft de 1 a 7 linhas.
     * @param ex executor, vivo durante o laço
     * @return void
     * @throws Não lança.
     */
    void registrar_adaptativo_b1(ExecutorAdaptativoB1Serve& ex) noexcept { adaptativoB1_=&ex; }
    /**
     * Registra o proponente paralelo nativo DFlash2 (MXFP4 + cabeça podada + histerese DFlash2 ↔ MTP3 + SWA-2048).
     * @param ex executor DFlash2 residente
     * @param janela_draft_prefill verdadeiro com uma vaga, para recortar o draft-prefill à janela final
     * @return void
     */
    void registrar_dflash2(ExecutorDFlash2Serve& ex,bool janela_draft_prefill) noexcept {
        dflash2B1_=&ex;
        dflash2JanelaDraftPrefill_=janela_draft_prefill;
    }
    /**
     * Configura os limiares do Prompt Lookup e do passo de T = 8.
     * @param min_ngram tamanho mínimo do n-grama com uma vaga (3 ou mais); com várias, nunca menor que 7
     * @param streak_limiar passos cheios seguidos antes do passo de T = 8 com drafts neurais
     * @return void
     */
    void configurar_lookup(int32_t min_ngram,int32_t streak_limiar) noexcept {
        lookupMinNgram_=std::max<int32_t>(3,min_ngram);
        lookupMinNgramLote_=std::max<int32_t>(lookupMinNgram_,7);
        adaptativoStreakLimiar_=std::max<int32_t>(0,streak_limiar);
    }
    /** Informa ao laço se o passo mtp_lote atual roda sozinho (B1, 1 vaga ativa) ou em lote (B2..B4). */
    void definir_passo_solo(bool solo) noexcept { passoSolo_=solo; }
    /** Informa os limites declarados no `entrar` (prompt total e max_tokens) para nunca especular além da saída. */
    void definir_limites_requisicao(uint32_t total,uint32_t maximo) noexcept {
        totalRequisicao_=total;
        maximoRequisicao_=maximo;
    }
    /**
     * Configura a amostragem estocástica da requisição atual, também no prefill grande.
     * @param cfg configuração de amostragem (`temperatura == 0` = greedy)
     * @return void
     * @throws Não lança.
     */
    void definir_amostragem(const megakernel::amostragem::ConfigAmostragemReq& cfg) noexcept {
        amostragem_=cfg;
        prefillGrande_->definir_amostragem(cfg);
    }
    /**
     * Monta a resposta `argmax` de uma linha atendida pelo prefill grande com a cabeça ligada.
     * @param id token devolvido
     * @return std::string `argmax <id>`, com ` logprobs=<id>:<lp>,...` no fim quando a requisição pediu
     * @throws std::runtime_error log-probabilidades pedidas e não calculadas pelo executor
     * @llmdoc Sem `logprobs` no `entrar`, a resposta é a de sempre, byte a byte.
     */
    std::string resposta_argmax_prefill(int32_t id) const {
        std::string resposta="argmax "+std::to_string(id);
        if(!amostragem_.logprobs) return resposta;
        const std::string& campo=prefillGrande_->campo_logprobs();
        if(campo.empty()) throw std::runtime_error("logprobs requested but not computed by the prefill executor");
        return resposta+campo;
    }
    /**
     * Liga os programas target M1, verify M4 e draft M1 ao laço.
     * @param l1 ligações do target M1
     * @param e1 executor do target M1
     * @param l4 ligações do verify M4
     * @param e4 executor do verify M4 (com o publicador PLE configurado)
     * @param ld ligações do draft M1
     * @param ed executor do draft M1
     * @param contexto contexto máximo da sequência
     * @param cap CAP da recorrência da GDN
     * @param vocab tamanho do vocabulário
     * @param eos token de fim de sequência
     * @throws std::runtime_error binding fora do contrato, CAP ou vocabulário incompatível
     * @llmdoc Exige três programas de formas fixas; o host HIP deve vincular estados alvo compartilhados.
     */
    LacoServeMTP(const std::vector<Ligacao>& l1,ExecutorServe& e1,const std::vector<Ligacao>& l4,ExecutorServe& e4,
                 const std::vector<Ligacao>& ld,ExecutorServe& ed,int32_t contexto,int32_t cap,int64_t vocab,int64_t eos)
        :ld_(ld),ed_(ed),
         a1_{l1,e1,achar_buffers_serve(l1,1),exigir(l1,"global.hyper_connection_mixer.hyper_input",1,LARGURA_HIDDEN),{}},
         a4_{l4,e4,achar_buffers_serve(l4,4),exigir(l4,"global.hyper_connection_mixer.hyper_input",1,4*LARGURA_HIDDEN),{}},
         tokens_(exigir(l4,"mtp.tokens",4,4)),bonus_(exigir(l4,"mtp.num_bonus",4,1)),
         contexto_maximo_(contexto),cap_(cap),vocab_(vocab),eos_(eos) {
        if(cap<8 || cap_do_programa(l1)!=cap || cap_do_programa(l4)!=cap || vocab<=0)
            throw std::runtime_error("CAP/vocabulary incompatible with MTP");
        validar_token(eos);
    }
    /**
     * Registra as formas exatas do re-draft sobre os caches do draft.
     * @param executores adaptadores vivos M1, M2 e M3
     * @return void
     * @throws std::runtime_error configuração tardia, forma ausente ou ponteiro nulo
     */
    void registrar_redraft(const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
        if (registroEncerrado_ || !executoresRedraft_.empty() || executores.size() != 3)
            throw std::runtime_error("redraft registration outside the initialization phase");
        for (uint32_t m=1;m<=3;++m)
            if (!executores.count(m) || !executores.at(m)) throw std::runtime_error("exact redraft shape missing");
        executoresRedraft_ = executores;
    }

    /**
     * Liga a rota alvo do prompt.
     * @param executor alvo externo com bancos previamente reservados
     * @return void
     * @throws std::runtime_error fase ou capacidade incompatível
     */
    void registrar_prefill_grande(ExecutorPrefillGrandeServe& executor) {
        if (registroEncerrado_ || prefillGrande_ || !executor.capacidade() || executor.capacidade()>uint32_t(contexto_maximo_))
            throw std::runtime_error("large MTP route incompatible with the context");
        prefillGrande_ = &executor;
    }

    /**
     * DRAFT-PREFILL-BLOCO: liga o executor do draft-prefill.
     * @param executor executor dos kernels de bloco do prefill sobre os pesos MTP, vivo durante o laço e ligado aos
     *   caches do draft M1 desta vaga
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido ou rota grande ausente
     */
    void registrar_draft_prefill_bloco(ExecutorDraftPrefillBlocoMTP& executor) {
        if (registroEncerrado_ || draftBloco_ || !prefillGrande_)
            throw std::runtime_error("draft-prefill block path registered outside the initialization phase");
        draftBloco_ = &executor;
    }

    /**
     * Liga os bancos onde os draft-prefill dos blocos intermediários do prompt ficam estacionados.
     * @param enderecos um banco GPU por draft-prefill estacionável, reservado antes do Engram
     * @param bytes capacidade de cada banco (≥ capacidade da rota grande · 10240 · 4)
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, rota grande ausente, banco nulo ou curto
     * @llmdoc Um contexto que cabe numa linha não reserva banco; com os bancos todos ocupados o draft-prefill de cada
     *   bloco roda entre os blocos.
     */
    void registrar_residuos_draft_estacionado(const std::vector<uint64_t>& enderecos,uint64_t bytes) {
        if (registroEncerrado_ || !prefillGrande_ || !residuosEstacionados_.empty() || enderecos.empty() ||
            bytes < uint64_t(prefillGrande_->capacidade()) * LARGURA_HIDDEN * sizeof(float))
            throw std::runtime_error("parked draft-prefill banks outside the initialization phase or too short");
        for (const uint64_t endereco : enderecos)
            if (!endereco || endereco % alignof(float)) throw std::runtime_error("null parked draft-prefill bank");
        residuosEstacionados_ = enderecos;
        bytesResiduoEstacionado_ = bytes;
    }

    /**
     * VAGA-SOZINHA: libera ou bloqueia o estacionamento do draft-prefill pendente neste laço.
     * @param liberado verdadeiro deixa estacionar_draft_prefill_pendente usar os bancos registrados; falso o faz
     *   devolver false, e o chamador conclui o draft antes da chamada seguinte, como sem banco livre
     * @return void
     * @llmdoc Só estado HOST, sem efeito de dispositivo. O lote registra os mesmos bancos em todos os laços e chama este
     *   método na tarefa de cada linha do prompt, antes de atendê-la, liberando só a vaga que está sozinha: assim um
     *   banco nunca recebe o resíduo de duas vagas.
     */
    void liberar_estacionamento(bool liberado) noexcept { estacionamentoLiberado_ = liberado; }

    /**
     * KVPREFIXO: liga o banco do prefixo guardado (reaproveitamento do KV do prefixo entre requisições da mesma troca).
     * @param guarda banco reservado antes do Engram, vivo durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido ou rota grande ausente
     */
    void registrar_guarda_prefixo(GuardaPrefixoServe& guarda) {
        if (registroEncerrado_ || guardaPrefixo_ || !prefillGrande_)
            throw std::runtime_error("prefix guard outside the initialization phase, repeated or without the large route");
        guardaPrefixo_ = &guarda;
    }

    /**
     * VISAO-PREFILL: liga o lado do dispositivo da entrada multimodal da vaga (imagem_linhas_max).
     * @param publicador bancos de origem, M-RoPE e vetores da vaga, vivos durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, sem rota grande ou sem o draft-prefill
     * @llmdoc Sem esta chamada definir_multimodal recusa toda imagem.
     */
    void registrar_multimodal(PublicadorMultimodalServe& publicador) {
        if (registroEncerrado_ || publicadorMultimodal_ || !prefillGrande_ || !draftBloco_)
            throw std::runtime_error("multimodal input outside the initialization phase, repeated, without the large route or without "
                                     "block draft-prefill");
        publicadorMultimodal_ = &publicador;
    }

    /**
     * VISAO-PREFILL: publica a entrada multimodal da requisição que a primeira linha do prompt vai abrir e a liga aos
     * executores do prefill grande e do draft-prefill de bloco.
     * @param requisicao imagens e prompt (vazia = texto puro: só desliga)
     * @param fonte pixels das imagens
     * @return void
     * @throws std::runtime_error requisição aberta, imagens desligadas nesta troca ou os do publicador
     * @llmdoc Chamado na tarefa da vaga, com o lote do decode fechado, antes da retomada do prefixo e da primeira linha.
     *   O descritor fica nos executores até limpar_multimodal; o draft-prefill adiado ou estacionado da requisição roda
     *   antes do `fim`, ainda com ele.
     */
    void definir_multimodal(RequisicaoMultimodal requisicao, const FonteVetoresImagem& fonte) {
        if (aberta_) throw std::runtime_error("multimodal input with the request open");
        limpar_multimodal();
        if (requisicao.vazia()) return;
        if (!publicadorMultimodal_) throw std::runtime_error("imagem in an exchange without imagem_linhas_max");
        descritorMultimodal_ = publicadorMultimodal_->publicar(requisicao, fonte);
        multimodal_ = std::move(requisicao);
        prefillGrande_->definir_multimodal(&descritorMultimodal_);
        draftBloco_->definir_multimodal(&descritorMultimodal_);
        std::fprintf(stderr,"multimodal published images=%zu rows_vectors=%u total=%u offset_rope=%lld%s\n",
                     multimodal_.imagens().size(),multimodal_.linhas_vetores(),multimodal_.total(),
                     (long long)multimodal_.deslocamento_rope(),marca_sequencia_stderr());
        std::fflush(stderr);
    }

    /**
     * VISAO-PREFILL: desliga a entrada multimodal dos executores e esquece a requisição.
     * @return void
     * @throws Não lança.
     * @llmdoc No `fim` (depois dos draft-prefill pendentes) e na recusa da primeira linha. Os bancos de device ficam
     *   com bytes velhos, que nenhum executor lê sem uma publicação nova. Desligar (descritor nulo) não lança em
     *   nenhum executor.
     */
    void limpar_multimodal() noexcept {
        prefillGrande_->definir_multimodal(nullptr);
        draftBloco_->definir_multimodal(nullptr);
        multimodal_ = RequisicaoMultimodal{};
        descritorMultimodal_ = {};
    }

    /**
     * KVPREFIXO: posição do prefixo guardado válido.
     * @return int32_t G, ou 0 sem prefixo válido
     * @llmdoc Só leitura; o condutor de texto confere a base da requisição contra ela.
     */
    int32_t posicao_prefixo_guardado() const noexcept { return prefixo_.posicao; }

    /**
     * KVPREFIXO: ids do prefixo guardado válido.
     * @return const std::vector<int32_t>& os G ids [0, G); vazio sem prefixo válido
     * @llmdoc Só leitura; o condutor de texto começa por eles a lista de ids da requisição retomada (a guarda
     *   seguinte guarda os ids desde 0).
     */
    const std::vector<int32_t>& ids_prefixo_guardado() const noexcept { return prefixo_.ids; }

    /**
     * KVPREFIXO: hash dos ids do prefixo guardado válido.
     * @return uint64_t fnv1a64_ids dos G ids; 0 sem prefixo válido
     * @llmdoc Só leitura; na sessão aberta (JUNCAO-KV-SESSAO) o condutor de texto confere contra ele o fnv do
     *   cabeçalho `requisicao <total> reaproveitar=G fnv=<hex>` antes de abrir a requisição, para recusar sem tocar
     *   estado algum.
     */
    uint64_t fnv_prefixo_guardado() const noexcept { return prefixo_.fnv; }

    /**
     * KVPREFIXO: descarta o prefixo guardado (a requisição que começa abaixo dele vai reescrever as suas linhas).
     * @return void
     * @llmdoc Só estado HOST; o banco do dispositivo fica com bytes velhos, que nenhuma retomada lê sem um guardar
     *   novo (retomar_prefixo exige posição e hash do prefixo válido).
     */
    void invalidar_prefixo() noexcept {
        prefixo_ = PrefixoGuardado{};
        poolPaginas_->soltar_prefixo_local(vagaPool_);
    }

    /**
     * KVPREFIXO: guarda o prefixo [0, G) logo depois da linha do prompt que termina em G.
     * @param posicao G, múltiplo de 16: a próxima posição do laço ou a guarda no meio da linha pendente
     * @param ids os G ids da requisição, na ordem
     * @return void
     * @throws std::runtime_error requisição fechada, posição fora do contrato, ids com outro tamanho, lote do decode
     *   aberto, draft pendente que não termina em G (nem passa por ela com a guarda no meio da linha) ou falha do
     *   dispositivo
     * @llmdoc Chamado pelo condutor de texto entre a resposta dessa linha e a leitura da linha seguinte, quando nenhuma
     *   operação de dispositivo da requisição está em voo (o executar volta cercado). O hash guardado é o
     *   fnv1a64_prefixo dos ids com a assinatura multimodal da requisição em G (igual ao fnv1a64_ids no texto puro),
     *   e a assinatura vai junto, para a retomada e a árvore Radix distinguirem imagens. O hidden da linha G − 1 vem do
     *   resíduo ainda cedido quando o draft-prefill da linha está pendente (linha intermediária, caminho do atender)
     *   ou do anterior_ já fechado pelo concluir (última linha do prompt, caminho do rodar). Nada muda na sequência de
     *   lançamentos da requisição atual: a cópia só lê os estados, com o dispositivo parado. Quando a linha passou por G
     *   (atender_bloco com guardaEm), o executar já copiou os estados para o banco e deixou contexto e controles
     *   em guardasNoBloco_: aqui só falta o hidden, lido do resíduo ainda cedido, então a chamada vem antes do
     *   draft-prefill da linha. Com duas guardas na linha, a da fronteira vem primeiro, e a do fim traz os estados do
     *   banco de espera para o da vaga; entre as duas, o chamador publica a primeira na árvore Radix.
     */
    void guardar_prefixo(int32_t posicao,const std::vector<int32_t>& ids) {
        const bool daFronteira=guardasNoBloco_.fronteira.linhas!=0;
        GuardaNoBlocoServe& pedida=daFronteira ? guardasNoBloco_.fronteira : guardasNoBloco_.fim;
        const bool noBloco=pedida.linhas!=0;
        const bool posicaoValida=noBloco
            ? draftPendente_.ativo && draftPendente_.posicao+int32_t(pedida.linhas)==posicao && posicao<proxima_
            : posicao==proxima_;
        if (!aberta_ || posicao<=0 || posicao%SUBBLOCO_PREFIXO_GUARDADO || !posicaoValida ||
            ids.size()!=size_t(posicao))
            throw std::runtime_error("prefix guard outside the contract (open request, position or ids)");
        if (loteDecode_->aberto()) throw std::runtime_error("prefix guard with the decode batch open");
        PrefixoGuardado novo;
        novo.anterior.assign(LARGURA_HIDDEN,0.0f);
        if (noBloco) {
            prefillGrande_->ler_linha_hidden(pedida.linhas-1,novo.anterior.data(),LARGURA_HIDDEN);
        } else if (draftPendente_.ativo) {
            if (draftPendente_.posicao+int32_t(draftPendente_.tokens)!=posicao || !draftPendente_.tokens)
                throw std::runtime_error("prefix guard with a pending draft-prefill that does not end at the saved position");
            prefillGrande_->ler_linha_hidden(uint32_t(draftPendente_.tokens-1),novo.anterior.data(),LARGURA_HIDDEN);
        } else {
            materializar_anterior();
            novo.anterior = anterior_;
        }
        if (!noBloco) guardaPrefixo_->guardar();
        else if (!daFronteira && fimEmEspera_) guardaPrefixo_->promover_espera();
        novo.posicao = posicao;
        novo.ids = ids;
        novo.assinatura = multimodal_.assinatura(uint32_t(posicao));
        novo.fnv = fnv1a64_prefixo(ids, novo.assinatura);
        if (noBloco) {
            novo.contexto = pedida.contexto;
            novo.controles = std::move(pedida.controles);
            pedida = GuardaNoBlocoServe{};
            fimEmEspera_ = daFronteira;
        } else {
            novo.contexto = contexto_;
            for (const auto& camada : a1_.gdn.camadas) novo.controles.push_back(camada.estado);
        }
        poolPaginas_->fixar_prefixo_local(vagaPool_,uint32_t(posicao/int32_t(QSA_TOKENS_PAGINA)));
        prefixo_ = std::move(novo);
        std::fprintf(stderr,"prefix_KV saved position=%d fnv=%016llx layers_GDN=%zu\n",posicao,
                     (unsigned long long)prefixo_.fnv,prefixo_.controles.size());
        std::fflush(stderr);
    }

    /**
     * Retorna os metadados HOST do prefixo guardado desta vaga (para publicação na árvore Radix compartilhada).
     * @return const PrefixoGuardado& snapshot HOST da vaga.
     * @throws Não lança.
     * @llmdoc Chamado logo após guardar_prefixo() quando a árvore Radix do lote está ativa.
     */
    const PrefixoGuardado& metadados_prefixo_guardado() const noexcept { return prefixo_; }

    /**
     * Abre a requisição a partir de um snapshot restaurado pela árvore Radix compartilhada (cross-vaga/multi-turno).
     * @param externo metadados HOST do nó restaurado (os bancos GPU da vaga já foram restaurados pelo Radix).
     * @return void
     * @throws std::runtime_error se o laço estiver aberto, com pendências ou com controles incompatíveis.
     * @llmdoc Idêntico a retomar_prefixo(), porém sem chamar guardaPrefixo_->restaurar() (os estados recorrentes e
     *   caches QSA alvo+draft já foram restaurados pela árvore Radix) e mantendo prefixo_ da vaga invalidado até
     *   a próxima guarda da própria vaga, para nunca depender de um banco local obsoleto.
     */
    void retomar_prefixo_externo(const PrefixoGuardado& externo) {
        if (!registroEncerrado_ || aberta_ || zeragemAdiadaPendente_ || draftPendente_.ativo || !estacionados_.empty())
            throw std::runtime_error("radix resume outside the contract (registration, open request or pending work)");
        if (!externo.posicao || externo.ids.size() != size_t(externo.posicao))
            throw std::runtime_error("radix resume with incomplete metadata");
        concluir_lote_decode();
        materializar_anterior();
        for (auto* a:{&a1_,&a4_}) a->gdn.preparar(a->ls,int32_t(a->b.M),cap_);
        if (a1_.gdn.camadas.size()!=externo.controles.size())
            throw std::runtime_error("radix GDN controls with another layer count");
        for (size_t i=0;i<externo.controles.size();++i) {
            if (a1_.gdn.camadas[i].estado.size()!=externo.controles[i].size())
                throw std::runtime_error("radix GDN controls with another request count");
            a1_.gdn.camadas[i].estado = externo.controles[i];
        }
        sincronizar_gdn(a4_,a1_);
        alcanceAberto_ = alcanceProximo_;
        alcanceProximo_ = 0;
        contexto_ = externo.contexto;
        proxima_ = externo.posicao;
        aberta_ = true;
        ++requisicoes_;
        anterior_ = externo.anterior;
        linhaAnteriorNaGPU_ = -1;
        cabecaTextoPendente_ = true;
        promptTexto_.assign(externo.ids.begin(),externo.ids.end());
        historicoTokens_.assign(externo.ids.begin(),externo.ids.end());
        filaVerificada_.limpar();
        streakAlta_=0;
        lookupCooldown_=0;
        if(dflash2B1_) dflash2B1_->resetar_requisicao();
        prefixo_ = PrefixoGuardado{};
        std::fprintf(stderr,"prefix_KV resumed_radix position=%d fnv=%016llx request=%llu\n",externo.posicao,
                     (unsigned long long)externo.fnv,(unsigned long long)(requisicoes_-1));
        std::fflush(stderr);
    }

    /**
     * KVPREFIXO: abre a requisição seguinte a partir do prefixo guardado, no lugar do abrir da posição 0.
     * @param posicao G pedido pelo cliente (linha `retomar`)
     * @param fnv fnv1a64_ids dos G ids do prompt da requisição, calculado pelo cliente
     * @return void
     * @throws std::runtime_error registro ainda aberto, requisição aberta, draft ou zeragem pendentes, prefixo
     *   ausente, posição ou hash diferentes do guardado, controles GDN de outra forma ou falha do dispositivo
     * @llmdoc O mesmo que abrir() faz, menos a zeragem dos estados: põe no alvo M1 os controles guardados e os copia
     *   para o verify, restaura o banco do dispositivo (GDN, conv, PLE e rascunho do MoE do alvo) e devolve o contexto
     *   n-gram, o hidden anterior, a próxima posição G e os ids (cauda guiada da cabeça podada). Os caches da QSA do
     *   alvo e do draft não são zerados: as linhas abaixo de G são as do prefixo; as de cima, de requisições anteriores,
     *   são reescritas antes de lidas. O rascunho do MoE do draft fica como está, como entre dois blocos de uma
     *   requisição. Consome o alcance do `entrar` só para a conferência dos passos (nada é zerado aqui).
     */
    void retomar_prefixo(int32_t posicao,uint64_t fnv) {
        if (!registroEncerrado_ || aberta_ || zeragemAdiadaPendente_ || draftPendente_.ativo || !estacionados_.empty())
            throw std::runtime_error("prefix resume outside the contract (registration, open request or pending work)");
        if (!prefixo_.posicao || posicao!=prefixo_.posicao || fnv!=prefixo_.fnv)
            throw std::runtime_error("resume outside the saved prefix: position or ids hash differ");
        concluir_lote_decode();
        materializar_anterior();
        for (auto* a:{&a1_,&a4_}) a->gdn.preparar(a->ls,int32_t(a->b.M),cap_);
        if (a1_.gdn.camadas.size()!=prefixo_.controles.size())
            throw std::runtime_error("saved GDN controls with another layer count");
        for (size_t i=0;i<prefixo_.controles.size();++i) {
            if (a1_.gdn.camadas[i].estado.size()!=prefixo_.controles[i].size())
                throw std::runtime_error("saved GDN controls with another request count");
            a1_.gdn.camadas[i].estado = prefixo_.controles[i];
        }
        sincronizar_gdn(a4_,a1_);
        poolPaginas_->preparar_vaga_prefixo_local(vagaPool_,alcanceProximo_/uint32_t(QSA_TOKENS_PAGINA));
        guardaPrefixo_->restaurar();
        alcanceAberto_ = alcanceProximo_;
        alcanceProximo_ = 0;
        contexto_ = prefixo_.contexto;
        proxima_ = posicao;
        aberta_ = true;
        ++requisicoes_;
        anterior_ = prefixo_.anterior;
        linhaAnteriorNaGPU_ = -1;
        cabecaTextoPendente_ = true;
        promptTexto_.assign(prefixo_.ids.begin(),prefixo_.ids.end());
        historicoTokens_.assign(prefixo_.ids.begin(),prefixo_.ids.end());
        filaVerificada_.limpar();
        streakAlta_=0;
        lookupCooldown_=0;
        if(dflash2B1_) dflash2B1_->recuar_swa(posicao);
        std::fprintf(stderr,"prefix_KV resumed position=%d fnv=%016llx request=%llu\n",posicao,
                     (unsigned long long)fnv,(unsigned long long)(requisicoes_-1));
        std::fflush(stderr);
    }

    /**
     * Declara o alcance da próxima requisição da vaga, a partir do `entrar` do lote.
     * @param total tokens do prompt declarados
     * @param maximo tokens de saída declarados
     * @return void
     * @throws std::runtime_error requisição aberta ou os de calcular_alcance_zeragem
     * @llmdoc Só estado HOST, como o `entrar`: nada toca o dispositivo. O abrir ou o retomar_prefixo seguinte consome
     *   o valor; uma recusa da primeira linha deixa o valor para o próximo `entrar`, que o reescreve. Quando o
     *   alcance chega ao contexto, fica 0 e a vaga usa o contexto inteiro.
     */
    void definir_alcance_zeragem(uint32_t total,uint32_t maximo) {
        if(aberta_) throw std::runtime_error("zeroing range declared with the request open");
        alcanceProximo_=calcular_alcance_zeragem(total,maximo,uint32_t(contexto_maximo_));
    }

    /**
     * Páginas lógicas correspondentes ao próximo alcance declarado (0 = contexto inteiro).
     * @return uint32_t páginas do próximo alcance (`alcanceProximo_ / 16`)
     */
    uint32_t alcance_paginas_proximo() const noexcept {
        return alcanceProximo_/uint32_t(QSA_TOKENS_PAGINA);
    }

    /**
     * Registra o pool paginado compartilhado de KV QSA para esta vaga.
     * @param pool instância gerenciadora do pool compartilhado
     * @param vaga índice da vaga no lote
     * @return void
     * @throws std::runtime_error fase tardia
     */
    void registrar_pool_paginas(PoolPaginasQSAServe& pool,uint32_t vaga) {
        if(registroEncerrado_) throw std::runtime_error("QSA page pool registered outside the initialization phase");
        poolPaginas_=&pool;
        vagaPool_=vaga;
    }

    /**
     * Liga o lote do decode MTP: drafts, verify com publicação e re-draft numa fila só.
     * @param lote lote do dispositivo com a memória fixada, vivo durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, lote repetido, entrada que o lote precisa escrever fora de `entrada`
     *   própria ou forma do verify fora da memória fixada e das escritas imediatas
     * @llmdoc As conferências de contrato saem aqui, antes do pronto, para nenhuma recusa aparecer no meio de uma
     *   requisição.
     */
    void registrar_lote_decode(LoteDecodeMTP& lote) {
        if(registroEncerrado_ || loteDecode_)
            throw std::runtime_error("MTP decode batch registered outside the initialization phase");
        const auto& b=a4_.b;
        if(!b.engram() || !b.token_i64 || !b.engram_contexto || !b.engram_inicios || b.token->tipo!=4 ||
           b.token->elementos*4>ESCRITA_IMEDIATA_MTP_BYTES || b.token->elementos>AreaFixadaDecodeMTP::MAXIMO_TOKEN ||
           b.token_i64->elementos*8>ESCRITA_IMEDIATA_MTP_BYTES || b.argmax->elementos!=AreaFixadaDecodeMTP::LINHAS_VERIFY)
            throw std::runtime_error("verify shape outside the batched decode pinned memory");
        std::vector<const Ligacao*> escritas{b.token,b.token_i64,b.engram_contexto,b.engram_inicios};
        escritas.insert(escritas.end(),b.comprimentos.begin(),b.comprimentos.end());
        exigir_entradas_proprias(escritas,"batched decode");
        loteDecode_ = &lote;
    }
    /**
     * Confere que toda ligação escrita pelo lote é `entrada` própria do programa.
     * @param ligacoes ligações escritas
     * @param dono começo da mensagem de erro
     * @return void
     * @throws std::runtime_error ligação de peso, estado, mapeada ou tabela de páginas da QSA
     */
    static void exigir_entradas_proprias(const std::vector<const Ligacao*>& ligacoes,const char* dono) {
        for(const auto* l:ligacoes)
            if(l->categoria!="entrada" || !l->proprio || termina_com(l->nome,".qsa.tabela"))
                throw std::runtime_error(std::string(dono)+" requires its own input: "+l->nome);
    }
    /**
     * Confere que um programa de drafts tem o mesmo conjunto de estados do draft M1.
     * @param ls ligações do programa
     * @param dono começo da mensagem de erro
     * @return void
     * @throws std::runtime_error estado sem par ou conjunto diferente
     * @llmdoc Por nome, tipo e forma; a identidade dos endereços (mesmo banco GPU) é do host.
     */
    void exigir_estados_do_draft(const std::vector<Ligacao>& ls,const char* dono) const {
        size_t estados=0;
        for(const auto& l:ls) if(l.categoria=="estado") {
            const auto par=std::find_if(ld_.begin(),ld_.end(),[&](const Ligacao& d) { return d.nome==l.nome; });
            if(par==ld_.end() || par->categoria!="estado" || par->tipo!=l.tipo || par->elementos!=l.elementos)
                throw std::runtime_error(std::string(dono)+" state without a pair in draft M1: "+l.nome);
            ++estados;
        }
        if(!estados || estados!=size_t(std::count_if(ld_.begin(),ld_.end(),
                                                      [](const Ligacao& l) { return l.categoria=="estado"; })))
            throw std::runtime_error(std::string(dono)+" does not preserve the draft M1 state set");
    }

    /**
     * Liga o programa dos três drafts num lançamento (draft-passo-m1x3) ao lote do decode.
     * @param ls ligações do draft-passo-m1x3, vivas durante o laço, com os estados aliasados aos do draft M1 pelo host
     * @param ex executor do draft-passo-m1x3
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, binding fora do contrato, entrada escrita pelo lote
     *   que não seja `entrada` própria, ou conjunto de estados diferente do draft M1
     * @llmdoc Escolha de configuração do host, não fallback: sem esta chamada cada draft é um lançamento do draft M1.
     *   Só o caminho em lote usa a forma unida (drafts_encadeados com quantidade 3); o draft individual (passo M1,
     *   bloco de prefill) continua no draft M1. Os estados são conferidos por nome, tipo e forma contra o draft M1; a
     *   identidade dos endereços é do host (mesmo banco GPU), como no re-draft.
     */
    /**
     * Liga a cauda guiada pelo texto da cabeça podada dos drafts unidos (CABECA-PODADA-DRAFT).
     * @param f callback do host que recebe os tokens do prompt e refaz a cauda
     * @return void
     * @throws std::runtime_error fora da fase de inicialização, função vazia ou registro repetido
     * @llmdoc O laço só anota os tokens das linhas do prompt da requisição e chama f uma vez, no primeiro `mtp`; quem
     *   decide o conjunto e copia os pesos é o host.
     */
    void registrar_cabeca_texto(std::function<void(const std::vector<int32_t>&)> f) {
        if(registroEncerrado_ || cabecaTexto_ || !f)
            throw std::runtime_error("guided draft head tail registered outside initialization");
        cabecaTexto_=std::move(f);
    }
    /**
     * Liga o programa dos três drafts num lançamento (draft-passo-m1x3).
     * @param ls ligações do draft-passo-m1x3, vivas durante o laço, com os estados aliasados aos do draft M1 pelo host
     * @param ex executor do draft-passo-m1x3
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, binding fora do contrato, entrada escrita pelo lote
     *   que não seja `entrada` própria, ou conjunto de estados diferente do draft M1
     */
    void registrar_drafts_unidos(const std::vector<Ligacao>& ls,ExecutorServe& ex) {
        if(registroEncerrado_ || unidos_)
            throw std::runtime_error("joined drafts registered outside the initialization phase");
        auto u=std::make_unique<DraftsUnidos>(DraftsUnidos{ls,ex,exigir(ls,"global.argmax",4,1),
            exigir(ls,"global.hyper_connection_mixer.hyper_input",1,LARGURA_HIDDEN)});
        for(size_t j=0;j<3;++j) {
            const std::string nome="global.draft.d"+std::to_string(j+1);
            u->comprimentos[j]=&exigir(ls,nome+".qsa.comprimentos",4,1);
            u->saidas[j]=&exigir(ls,nome,4,1);
        }
        std::vector<const Ligacao*> escritas{&u->entrada,&u->hidden};
        escritas.insert(escritas.end(),u->comprimentos.begin(),u->comprimentos.end());
        exigir_entradas_proprias(escritas,"joined drafts");
        exigir_estados_do_draft(ls,"joined drafts");
        unidos_=std::move(u);
    }

    /**
     * REDRAFT-FUNDIDO: liga o programa draft-passo-m1x3-r<k> (re-draft M=k e os três drafts num lançamento).
     * @param k linhas do re-draft (1..3)
     * @param ls ligações do programa, vivas durante o laço, com os estados aliasados aos do draft M1 e os bindings
     *   `global.redraft.hyper_input` (k linhas) e `global.hyper_connection_mixer.hyper_input` (1 linha) nas linhas
     *   0..k−1 e k do hidden do verify (host)
     * @param ex executor do programa
     * @return void
     * @throws std::runtime_error fase tardia, drafts unidos ou re-draft não registrados, k fora de 1..3 ou repetido,
     *   binding fora do contrato, entrada escrita pelo lote que não seja `entrada` própria, ou conjunto de estados
     *   diferente do draft M1
     * @llmdoc Só com uma vaga; com duas ou mais o re-draft vai avulso, para os drafts das vagas chegarem juntos ao
     *   programa conjunto. A identidade dos endereços (estados e as linhas do verify) é do host.
     */
    void registrar_drafts_unidos_redraft(uint32_t k,const std::vector<Ligacao>& ls,ExecutorServe& ex) {
        if(registroEncerrado_ || !unidos_ || executoresRedraft_.size()!=3 || k<1 || k>3 || unidosRedraft_.count(k))
            throw std::runtime_error("joined drafts with re-draft registered outside the initialization phase");
        const auto& hidden=exigir(ls,"global.hyper_connection_mixer.hyper_input",1,LARGURA_HIDDEN);
        const auto& residuo=exigir(ls,"global.redraft.hyper_input",1,uint64_t(k)*LARGURA_HIDDEN);
        if(hidden.categoria!="entrada" || residuo.categoria!="entrada")
            throw std::runtime_error("joined drafts with re-draft: hidden and residual must be inputs");
        auto v=std::make_unique<DraftsUnidosRedraft>(DraftsUnidosRedraft{ls,ex,exigir(ls,"global.argmax",4,1),
            exigir(ls,"global.redraft.argmax",4,k),exigir(ls,"global.redraft.qsa.comprimentos",4,k)});
        for(size_t j=0;j<3;++j) {
            const std::string nome="global.draft.d"+std::to_string(j+1);
            v->comprimentos[j]=&exigir(ls,nome+".qsa.comprimentos",4,1);
            v->saidas[j]=&exigir(ls,nome,4,1);
        }
        std::vector<const Ligacao*> escritas{&v->entrada,&v->tokensRedraft,&v->comprimentosRedraft};
        escritas.insert(escritas.end(),v->comprimentos.begin(),v->comprimentos.end());
        exigir_entradas_proprias(escritas,"joined drafts with re-draft");
        exigir_estados_do_draft(ls,"joined drafts with re-draft");
        unidosRedraft_.emplace(k,std::move(v));
    }

    /**
     * Conclui o lote pendente do decode (re-draft ou publicação adiados, ou drafts antecipados), se houver.
     * @return void
     * @throws std::runtime_error falha do dispositivo na cerca
     * @llmdoc Chamado antes de toda linha que não é `mtp`: nenhum lote fica aberto sem conclusão. Drafts antecipados
     *   que nenhum `mtp` consumiu são concluídos aqui junto com o pendente e descartados; com eles, o re-draft já foi no
     *   lançamento juntado (o lote está fechado e nada mais entra nele). Sem eles, o re-draft adiado entra antes,
     *   avulso (liberar_redraft_adiado). O re-draft e a cópia da âncora que o verify T = 8 deixa na fila também são
     *   esperados aqui (concluir_pendente).
     */
    void concluir_lote_decode() {
        if(adaptativoB1_) adaptativoB1_->concluir_pendente();
        if(antecipados_.ativos && redraftAdiado_)
            throw std::runtime_error("early drafts with a deferred re-draft outside the launch");
        if(!antecipados_.ativos) liberar_redraft_adiado();
        if(antecipados_.abertura) descartar_abertura();
        antecipados_={};
        if(loteDecode_->aberto()) loteDecode_->concluir();
    }

    /**
     * Desfaz no HOST a abertura antecipada que nenhum verify vai consumir (ABERTURA-ANTECIPADA).
     * @return void
     * @throws std::runtime_error controle GDN sem par entre as formas
     */
    void descartar_abertura() { desfazer_dobra(a4_.ex.descartar_abertura_verify()); }
    /**
     * Acerta o estado lógico da GDN depois de um lançamento do verify que não vai valer.
     * @param camadas camadas do modelo que o lançamento cobriu, a partir da 0
     * @return void
     * @throws std::runtime_error controle GDN sem par entre as formas
     * @llmdoc O lançamento grava registros e anel nas posições que o próximo passo regrava antes de ler, mas no modo de dobra
     *   (modo 1) ele já somou os w registros ao checkpoint das camadas GDN. O estado lógico dessas camadas passa ao de depois
     *   da dobra, sem token aceito: {(ini + w) mod cap, 0, p}. O passo seguinte lê o checkpoint com os mesmos bits que a
     *   dobra teria em registradores.
     */
    void desfazer_dobra(int32_t camadas) {
        for(auto& camada:a4_.gdn.camadas) {
            const std::string& nome=a4_.ls[camada.buffer].nome;  // L<LL>.gdn.controle
            if(std::stoi(nome.substr(1))>=camadas) continue;
            for(size_t b=0;b<camada.estado.size();++b) {
                const auto& c=camada.atual.at(b);
                if(c[2]==1) camada.estado[b]={(c[0]+c[1])%cap_,0,c[3]};
            }
        }
        sincronizar_gdn(a1_,a4_);
    }

    /**
     * Encerra a fase de registro, com a rota completa conferida; depois disto nenhum registro é aceito.
     *
     * @return void
     * @throws std::runtime_error: registro já encerrado ou peça obrigatória ausente
     */
    void encerrar_registro() {
        if(registroEncerrado_) throw std::runtime_error("MTP registration phase closed twice");
        if(!prefillGrande_ || !draftBloco_ || executoresRedraft_.empty() || !loteDecode_ || !unidos_ || !cabecaTexto_ ||
           !guardaPrefixo_ || !poolPaginas_ || !adaptativoB1_)
            throw std::runtime_error("incomplete MTP loop: a required executor was not registered");
        registroEncerrado_=true;
    }
    /**
     * Atende uma linha `bloco` do prompt, já lida pelo protocolo do lote.
     *
     * @param posicao posição inicial do bloco
     * @param tokens_i32 tokens lidos em int32_t
     * @param pularCabeca true quando ainda restam tokens do prompt após este bloco (pula finalHC + lm_head)
     * @param guardaEm tokens da linha antes da guarda do prefixo no meio dela; 0 = linha sem guarda no meio
     * @return std::string resposta `argmax <id>[ logprobs=...]` (ou `argmax omitido` quando `pularCabeca` pulou a cabeça)
     * @throws RecusaProtocolo linha que abriria uma requisição nova (requisição fechada) recusada pelas validações
     *   anteriores à abertura: ordem e contexto, validar_token e validar_forma do executor grande
     * @throws std::runtime_error linha fora da ordem ou do contexto com a requisição aberta, ou falha do dispositivo
     * @throws std::logic_error zeragem adiada da abertura que nunca executou
     * @llmdoc Recusa limpa: com a requisição fechada (aberta_ falso), o `fim` anterior já concluiu o draft-prefill
     *   pendente, os estacionados, o lote do decode e o hidden na GPU, então os drenos do começo não fazem nada e as
     *   validações até abrir() não mudam estado. Com a requisição aberta tudo continua fatal. O draft-prefill pendente
     *   do bloco anterior é estacionado, se há banco livre: assim ele só roda depois da resposta do último bloco, fora
     *   do TTFT.
     */
    std::string atender_bloco(int64_t posicao,const std::vector<int32_t>& tokens_i32,bool pularCabeca,uint32_t guardaEm,
                              uint32_t fronteiraEm) {
        const bool recusavel=preparar_linha_prompt(true);
        const std::vector<int64_t> tokens(tokens_i32.begin(),tokens_i32.end());
        validar_recusavel(recusavel,[&] {
            if(tokens.empty() || tokens.size()>prefillGrande_->capacidade())
                throw std::runtime_error("MTP block invalid or above the reservation");
            for(const auto token:tokens) validar_token(token);
            validar_posicao_prompt(posicao,tokens.size());
            // Com a guarda no meio, o executar confere a partição, que depende dela.
            if(!guardaEm) prefillGrande_->validar_forma(uint32_t(tokens.size()),posicao);
        });
        if((guardaEm || fronteiraEm) && (guardasNoBloco_.fim.linhas || guardasNoBloco_.fronteira.linhas ||
                                         guardaEm>=tokens.size() || fronteiraEm>=guardaEm))
            throw std::runtime_error("prefix guard inside a line outside the contract");
        if(!aberta_) abrir();
        anotar_prompt(tokens);
        guardasNoBloco_.fim.linhas=guardaEm;
        guardasNoBloco_.fronteira.linhas=fronteiraEm;
        guardasNoBloco_.banco=guardaPrefixo_;
        fimEmEspera_=false;
        const int32_t id=bloco_prefill_grande(tokens,int32_t(posicao),pularCabeca);
        if(!pularCabeca) return resposta_argmax_prefill(id);
        return id==-1 ? "argmax omitido" : "argmax "+std::to_string(id);
    }
    /**
     * Atende uma linha `passo` do prompt: o token que sobra na cauda, pelo prefill grande.
     * @param token token da posição
     * @param posicao posição na requisição
     * @return std::string resposta `argmax <id>[ logprobs=...]`
     * @throws RecusaProtocolo primeira linha de uma requisição fora da ordem, do contexto ou do vocabulário
     * @throws std::runtime_error linha fora da ordem com a requisição aberta ou falha do dispositivo
     * @llmdoc O bloco de uma linha preserva M-RoPE e os 5 taps HC, e só o prefill grande devolve logits.
     */
    std::string atender_passo(int32_t token,int32_t posicao) {
        const bool recusavel=preparar_linha_prompt(false);
        validar_recusavel(recusavel,[&] { validar_token(token);validar_posicao_prompt(posicao,1); });
        if(!aberta_) abrir();
        else conferir_alcance(posicao,"single-token step");
        const std::vector<int64_t> tokens{token};
        anotar_prompt(tokens);
        return resposta_argmax_prefill(bloco_prefill_grande(tokens,posicao));
    }
    /**
     * Atende uma linha `passo` da geração: um token por vez, com log-probabilidades se a requisição as pediu.
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @return std::string resposta `argmax <id>[ logprobs=...]`
     * @throws std::runtime_error requisição fechada, posição fora da ordem, logits não finitos ou falha do dispositivo
     * @llmdoc É o verify do passo MTP, com a âncora repetida no lugar das três propostas e só a linha dela comprometida:
     *   os kernels, a ordem das somas e o token são os do `mtp_lote`, qualquer que seja o número de tokens por passo. A
     *   âncora repetida pede os mesmos experts, então as linhas descartadas quase não leem pesos a mais. As propostas não
     *   passam pelos drafts, cujo KV fica sem os slots da geração; uma requisição que chega aqui não volta ao `mtp_lote`.
     *   Com log-probabilidades, uma leitura só da cabeça dá o token e os logits (grafo de logits inteiros). As transições
     *   M1 do mtp (cauda do contexto e anel da GDN) valem aqui também.
     */
    std::string atender_passo_decode(int32_t ancora,int32_t posicao) {
        if(!aberta_) throw std::runtime_error("generation step requires a prefill in the same request");
        concluir_draft_prefill_pendente();
        if(posicao!=proxima_ || posicao>=contexto_maximo_) throw std::runtime_error("position out of order in the generation step");
        validar_token(ancora);
        conferir_alcance(int64_t(posicao)+ZERAGEM_FOLGA_MTP,"generation step");
        const auto transicao=transicao_m1(posicao);
        if(transicao.cauda_contexto || transicao.anel_gdn) {
            const int32_t id=passo(ancora,posicao);
            historicoTokens_.push_back(ancora);
            return resposta_argmax_prefill(id);
        }
        concluir_lote_decode();
        a4_.ex.antecipar_engram_bloco({int64_t(ancora)},contexto_);
        const std::vector<int64_t> entradas(AreaFixadaDecodeMTP::LINHAS_VERIFY,int64_t(ancora));
        const bool comLogprobs=amostragem_.logprobs>0u;
        verificar_em_lote(entradas,posicao,false,false,comLogprobs);
        auto& area=loteDecode_->area();
        const std::vector<int32_t> greedy(area.verify_argmax,area.verify_argmax+AreaFixadaDecodeMTP::LINHAS_VERIFY);
        for(size_t j=0;j<greedy.size();++j) validar_escolha(greedy[j],posicao+int32_t(j));
        const std::vector<int32_t> saidas(area.verify_saidas,area.verify_saidas+AreaFixadaDecodeMTP::LINHAS_VERIFY);
        const int32_t n=conferir_CORPO64(entradas,greedy,area.verify_bonus,saidas,1);
        std::string resposta="argmax "+std::to_string(greedy[0]);
        if(comLogprobs) {
            logitsAncora_.resize(size_t(dimensoes_modelo::VOCABULARIO));
            a4_.ex.ler_logits_verify(logitsAncora_.data(),logitsAncora_.size());
            resposta+=montar_campo_logprobs(logitsAncora_.data(),logitsAncora_.size(),greedy[0],amostragem_.logprobs);
        }
        if(dflash2B1_) {
            dflash2B1_->sair_ativo_sem_penalidade();
            dflash2B1_->injetar_contexto_pos_verify(posicao,n);
        }
        linhaAnteriorNaGPU_=n-1;
        enfileirar_no_lote([&] {
            area.publicacao_bonus=n-1;
            a4_.ex.enfileirar_publicacao_ple(&area.publicacao_bonus);
        });
        avancar_estado_verify(entradas,n);
        return resposta;
    }
    /**
     * Atende um passo MTP da vaga.
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @param limite máximo de tokens a comprometer (1..4)
     * @return std::string ` <n> <ids...>`, os n ids gerados
     * @throws std::runtime_error requisição fechada, posição fora da ordem ou falha do dispositivo
     * @llmdoc Os tokens que um passo de T = 8 já verificou além do limite saem da fila, sem tocar o dispositivo.
     */
    std::string atender_mtp(int32_t ancora,int32_t posicao,int32_t limite) {
        if(!aberta_) throw std::runtime_error("MTP requires a prefill in the same request");
        concluir_draft_prefill_pendente();
        std::vector<int32_t> ids;
        auto& fila=filaVerificada_;
        if(!fila.tokens.empty() && ancora==fila.ancoraEsperada && posicao==fila.posicaoEsperada) {
            const auto fim=fila.tokens.begin()+ptrdiff_t(std::min<size_t>(size_t(limite),fila.tokens.size()));
            ids.assign(fila.tokens.begin(),fim);
            fila.tokens.erase(fila.tokens.begin(),fim);
            if(dflash2B1_ && !dflash2B1_->usar_dflash2()) dflash2B1_->registrar_passo_mtp3();
            if(fila.tokens.empty()) {
                fila.limpar();
                antecipar_drafts_seguintes(ids,limite);
            } else {
                fila.ancoraEsperada=ids.back();
                fila.posicaoEsperada=posicao+int32_t(ids.size());
            }
        } else {
            if(posicao!=proxima_) throw std::runtime_error("position out of order in MTP");
            preparar_cabeca_texto();
            ids=mtp(ancora,posicao,limite);
        }
        std::string r=" "+std::to_string(ids.size());
        for(const auto id:ids) r+=" "+std::to_string(id);
        return r;
    }
    /**
     * Fecha a requisição da vaga: conclui o que está pendente e devolve as páginas do KV ao pool.
     * @return void
     * @throws std::runtime_error falha do dispositivo na conclusão
     * @llmdoc O erro de um re-draft adiado aparece aqui, antes de confirmar o fim. A linha do hidden na GPU é
     *   descartada sem leitura: depois do fim o anterior_ não é lido antes de o abrir zerá-lo ou de uma retomada
     *   sobrescrevê-lo.
     */
    void atender_fim() {
        concluir_draft_prefill_pendente();
        concluir_lote_decode();
        linhaAnteriorNaGPU_=-1;
        aberta_=false;alcanceAberto_=0;totalRequisicao_=0;maximoRequisicao_=0;
        definir_amostragem({});
        poolPaginas_->liberar_vaga(vagaPool_);
        filaVerificada_.limpar();historicoTokens_.clear();streakAlta_=0;lookupCooldown_=0;
        if(dflash2B1_) dflash2B1_->encerrar_requisicao();
        limpar_multimodal();
    }

    /**
     * Dreno comum das linhas do prompt: draft-prefill pendente, lote do decode e hidden da âncora na GPU.
     * @param estacionar true deixa o draft-prefill pendente ir para o banco livre em vez de rodar já
     * @return bool a linha ainda pode ser recusada limpa (requisição fechada)
     * @throws std::logic_error zeragem adiada da abertura que nunca executou
     * @throws std::runtime_error falha do dispositivo nas conclusões
     */
    bool preparar_linha_prompt(bool estacionar) {
        if(zeragemAdiadaPendente_)
            throw std::logic_error("deferred opening zeroing not executed; request without a fresh state");
        const bool recusavel=!aberta_;
        if(!estacionar || !estacionar_draft_prefill_pendente()) concluir_draft_prefill_pendente();
        concluir_lote_decode();
        materializar_anterior();
        return recusavel;
    }
    /**
     * Confere a posição de uma linha do prompt: 0 abre, as demais seguem a anterior, dentro do contexto.
     * @param posicao primeira posição da linha
     * @param quantidade tokens da linha
     * @return void
     * @throws std::runtime_error posição fora da ordem ou linha além do contexto
     */
    void validar_posicao_prompt(int64_t posicao,size_t quantidade) const {
        if(posicao!=(aberta_ ? proxima_ : 0) || int64_t(quantidade)>int64_t(contexto_maximo_)-posicao)
            throw std::runtime_error("prompt line outside the context or the order");
    }
    /**
     * Diz se há requisição aberta (prefill começado e `fim` ainda não atendido).
     * @return bool
     * @llmdoc Só leitura, para o protocolo do lote justaposto validar um `mtp_lote` antes de executar qualquer vaga.
     */
    bool requisicao_aberta() const noexcept { return aberta_; }
};

/**
 * Destino aceito por escrita ou cópia enfileirada no lote.
 *
 * @param l ligação do destino
 * @return bool `entrada` própria do programa que não seja tabela de páginas da QSA
 * @llmdoc Contrato comum do ExecutorHIP (mk395_host.cpp) e dos executores dedicados M16 (executor_verify_m16_hip.h e
 *   executor_draft_m16_hip.h). A `entrada` própria é banco do programa por mk_alocar, nunca mapeado nem peso; a
 *   `.qsa.tabela` é gravada só pelo pool de páginas.
 */
inline bool destino_entrada_enfileiravel(const Ligacao& l) {
    return l.categoria=="entrada" && l.proprio && !termina_com(l.nome,".qsa.tabela");
}

/**
 * Confere uma escrita host→device enfileirada (`enfileirar_escrita`).
 *
 * @param l ligação do destino
 * @param dados origem no HOST
 * @param bytes bytes a gravar
 * @param prefixo começo da mensagem de erro, que diz o executor ("" no ExecutorHIP)
 * @return void
 * @throws std::runtime_error destino fora de destino_entrada_enfileiravel, dados nulos, bytes nulos ou maiores que o
 *   buffer
 */
inline void exigir_escrita_enfileirada(const Ligacao& l,const void* dados,uint64_t bytes,const char* prefixo) {
    if(!destino_entrada_enfileiravel(l) || !dados || !bytes || bytes>l.bytes)
        throw std::runtime_error(std::string(prefixo)+"queued write outside the contract: "+l.nome);
}

/**
 * Confere uma escrita imediata do pacote de entradas do lote (`enfileirar_execucao_com_entradas_n`).
 *
 * @param l ligação do destino
 * @param dados origem no HOST
 * @param bytes bytes a gravar
 * @param teto bytes que cabem numa escrita do pacote
 * @param prefixo começo da mensagem de erro, que diz o executor ("" no ExecutorHIP)
 * @return void
 * @throws std::runtime_error destino fora de destino_entrada_enfileiravel, dados nulos, bytes nulos, fora de palavras
 *   de 4 B, maiores que o teto ou que o buffer
 */
inline void exigir_escrita_imediata(const Ligacao& l,const void* dados,uint64_t bytes,uint64_t teto,const char* prefixo) {
    if(!destino_entrada_enfileiravel(l) || !dados || !bytes || bytes%4 || bytes>teto || bytes>l.bytes)
        throw std::runtime_error(std::string(prefixo)+"queued immediate write outside the contract: "+l.nome);
}

/**
 * Confere uma cópia de entrada do pacote de entradas do lote (`enfileirar_execucao_com_entradas_n`).
 *
 * @param d ligação do destino
 * @param origem endereço de dispositivo da origem
 * @param bytes bytes a copiar
 * @param prefixo começo da mensagem de erro, que diz o executor ("" no ExecutorHIP)
 * @return void
 * @throws std::runtime_error destino fora de destino_entrada_enfileiravel, origem nula, bytes nulos, fora de palavras
 *   de 4 B ou maiores que o buffer
 */
inline void exigir_copia_entrada(const Ligacao& d,uint64_t origem,uint64_t bytes,const char* prefixo) {
    if(!destino_entrada_enfileiravel(d) || !origem || !bytes || bytes%4 || bytes>d.bytes)
        throw std::runtime_error(std::string(prefixo)+"queued input copy outside the contract: "+d.nome);
}

/**
 * Confere o endereço de dispositivo entregue a quem monta uma cópia de entrada (`endereco_dispositivo`).
 *
 * @param l ligação do buffer
 * @param endereco endereço vinculado ao buffer
 * @param prefixo começo da mensagem de erro, que diz o executor ("" no ExecutorHIP)
 * @return uint64_t o próprio endereço
 * @throws std::runtime_error buffer peso ou endereço nulo
 * @llmdoc A origem de uma cópia de entrada nunca é peso.
 */
inline uint64_t exigir_endereco_dispositivo(const Ligacao& l,uint64_t endereco,const char* prefixo) {
    if(l.categoria=="peso" || !endereco)
        throw std::runtime_error(std::string(prefixo)+"device address outside the contract: "+l.nome);
    return endereco;
}

/**
 * Confere uma leitura device→HOST enfileirada (`enfileirar_leitura`).
 *
 * @param l ligação do buffer lido
 * @param destino memória do HOST que recebe os bytes
 * @param bytes bytes a ler
 * @param prefixo começo da mensagem de erro, que diz o executor ("" no ExecutorHIP)
 * @return void
 * @throws std::runtime_error buffer peso, destino nulo, bytes nulos ou maiores que o buffer
 */
inline void exigir_leitura_enfileirada(const Ligacao& l,const void* destino,uint64_t bytes,const char* prefixo) {
    if(l.categoria=="peso" || !destino || !bytes || bytes>l.bytes)
        throw std::runtime_error(std::string(prefixo)+"queued read outside the contract: "+l.nome);
}

}  // namespace megakernel::host_win
