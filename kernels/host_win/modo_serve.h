/**
 * PORTE-395 HOST-MODO-SERVE: laço do `mk395_host modo=serve` (M = 1/16/32/64, B1 greedy), sem HIP.
 *
 * Responsabilidades:
 * - achar, no descritor ligado (estado_vaga_qwen_hip.h::Ligacao), os buffers que o host escreve ou lê por nome a cada passo:
 *   o token de entrada (`global.token_entrada`, I32 ou I64, e o espelho I64 `global.token_entrada.i64`), o argmax da
 *   cabeça (`global.argmax`, I32 [M]), os comprimentos e as tabelas de páginas da QSA (sufixos `.qsa.comprimentos` e
 *   `.qsa.tabela`), os controles da GDN (sufixo `.controle`, ControlesGDN), a tabela do passo e o nível quente do
 *   Engram (`global.engram.ids|slots|nivel_quente|escala` e, opcionais, o contexto I64 [2] e os inícios I32 [2]
 *   do PLE_HASH caller em `global.engram.contexto|inicios`) e os estados (categoria `estado`);
 * - atender o protocolo de linha do orquestrador (`runtime/serve_395.py`, laco_tokens.h::ler_pedido):
 *   `passo <token> <posicao>` (M1) ou `bloco <posicao> <token0> ...` → `argmax <id final>`, `fim` → `fim`;
 * - recusar limpo (`recusado <motivo>`, RecusaProtocolo) a linha que abriria uma requisição e falha nas validações
 *   anteriores a qualquer mudança de estado; com a requisição aberta, toda falha continua fatal; o erro de integração
 *   (ErroIntegracao) é fatal também na linha que abriria a requisição;
 * - em cada passo, com a GPU parada: Engram (ids do token e dos dois anteriores → nível quente → tabela do passo),
 *   token de entrada, comprimentos da QSA e controles da GDN; lançar; ler o argmax, chamar o gancho
 *   `depois_do_passo` do executor (despejo na posição final) e avançar a GDN com M aceitos;
 * - a cada requisição nova (posição 0): zerar os estados do programa, o controle da GDN e o contexto n-gram (EOS, EOS);
 *   na rota grande com prefill_zeragem=apos_entrada_camada0, a zeragem dos estados vai ao executor grande, que a
 *   enfileira depois da frente da camada 0 do primeiro bloco; com lote_zeragem=alcance (lote, alcance declarado no
 *   `entrar`), os caches da QSA são zerados só nas páginas que a requisição pode tocar (calcular_alcance_zeragem) e
 *   cada passo confere que fica abaixo delas;
 * - no MTP com LoteDecodeMTP registrado: enfileirar o passo (drafts encadeados, verify com publicação, re-draft) em
 *   lotes de uma fila, com memória HOST fixada (AreaFixadaDecodeMTP) e uma cerca por lote; com os drafts unidos, o
 *   hidden da âncora vai do verify para os drafts por cópia na GPU (HIDDEN-NA-GPU), sem ida e volta pelo HOST, e os
 *   drafts do passo seguinte já vão à GPU antes da resposta, atrás do re-draft (DRAFTS-ANTECIPADOS); com os
 *   programas draft-passo-m1x3-r<k> registrados, o re-draft do passo vai no mesmo lançamento desses drafts
 *   (REDRAFT-FUNDIDO); as entradas do verify que não dependem das propostas vão à fila junto dos drafts antecipados
 *   (ENTRADAS-VERIFY-ANTECIPADAS), token e espelho do verify vão no kernel de entradas (ENTRADAS-IMEDIATAS-VERIFY) e
 *   a gravação Engram do verify vai na fila sem parar a GPU (ENGRAM-FLUXO-DECODE);
 * - na rota grande do MTP: estacionar o draft-prefill dos blocos intermediários do prompt (cópia do resíduo HC em
 *   banco próprio, cercada ou, com prefill_estacionamento=sem_espera, sem cerca do HOST) e rodá-los, em ordem causal,
 *   depois da resposta do último bloco; com o caminho de bloco registrado (registrar_draft_prefill_bloco,
 *   draft_prefill_caminho=bloco), estacionados e pendente vão pelos kernels de bloco do prefill numa chamada por
 *   conclusão (DRAFT-PREFILL-BLOCO, draft_prefill_bloco.h), em vez das microjanelas do persistente; no lote B4 cada
 *   vaga tem o seu laço e o seu executor de bloco;
 * - com a cauda guiada da cabeça podada registrada (registrar_cabeca_texto): anotar os tokens do prompt da requisição
 *   e entregá-los ao host no primeiro mtp/forcar, antes de qualquer lançamento de drafts dela;
 * - com a guarda do prefixo registrada (KVPREFIXO, registrar_guarda_prefixo): guardar, ao fim de uma linha do prompt
 *   que termina num múltiplo de 2048, os estados de sequência que não são indexados pela posição (GDN, conv, PLE e
 *   rascunho do MoE do alvo, pelo GuardaPrefixoServe) e o estado HOST da posição (controles GDN, contexto n-gram,
 *   hidden da linha anterior e ids), e abrir uma requisição seguinte a partir desse prefixo (retomar_prefixo) sem
 *   zerar os caches da QSA do alvo e do draft, cujas linhas abaixo do prefixo continuam válidas;
 * - com a entrada multimodal registrada (VISAO-PREFILL, registrar_multimodal): publicar, antes da primeira linha de
 *   uma requisição com imagens, a origem dos vetores e as posições do M-RoPE por slot e os vetores
 *   (PublicadorMultimodalServe), ligá-los aos executores do prefill grande e do draft-prefill de bloco até o `fim`, e
 *   guardar o prefixo com a assinatura multimodal no hash (fnv1a64_prefixo).
 *
 * A parte HIP (mk_escrever, hipMemset, captura única + mk_replay, mk_ler e o Engram sobre a tabela do checkpoint) é o
 * ExecutorServe do mk395_host.cpp; a prova de CPU (`prova_serve_cpu.cpp`) usa um executor sintético.
 *
 * @package megakernel.host_win
 * @llmdoc Cada forma mantém executor e entradas próprios. `continuar_de` transfere só estado HOST; estados GPU
 *   são compartilhados por nome, tipo e elementos exatos. M vem do token I64 quando presente: prefill pode recortar
 *   o argmax em I32 [1]. LacoServeMTP exige target M1, verify M4 e draft individual a16; seu publicador PLE separado
 *   é obrigatório. Engram B1 usa contexto I64 [2] e inícios I32 [2] = [0,M]. Tabelas de páginas são escritas uma vez
 *   por forma antes do primeiro replay, sem zerar estados. Toda divergência é exceção; o chamador encerra o processo.
 */
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <istream>
#include <map>
#include "../native/gfx1151/amostragem_estocastica_m16.h"
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "laco_tokens.h"
#include "estado_vaga_qwen_hip.h"
#include "planejamento_draft_prefill.h"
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
 *   nada pendente. O rodar (e o condutor de texto) a captura e responde `recusado <motivo>`; qualquer outra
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

/** Altura do sub-bloco do prefill grande: o prefixo guardado (KVPREFIXO) termina sempre num múltiplo dela. */
constexpr int32_t SUBBLOCO_PREFIXO_GUARDADO=2048;

/**
 * Hash FNV-1a de 64 bits dos ids de um prefixo, cada id em int32 little-endian (conferência do prefixo reaproveitado).
 * @param ids ids do prefixo, na ordem da requisição
 * @return uint64_t hash; o de uma lista vazia é a base do FNV-1a (0xcbf29ce484222325)
 * @llmdoc KVPREFIXO: o real.py calcula o mesmo hash (fnv1a64_ids de napkin/server/motor/prefixo_kv.py) sobre os
 *   mesmos ids e o manda na linha `retomar`. A chave do prefixo é a lista exata de ids, que o real.py compara inteira
 *   antes de pedir a retomada; o hash é a conferência do HOST de que o prefixo guardado é o mesmo do cliente.
 */
inline uint64_t fnv1a64_ids(const std::vector<int32_t>& ids) {
    uint64_t h=0xcbf29ce484222325ull;
    for(const int32_t id:ids) {
        const uint32_t v=static_cast<uint32_t>(id);
        for(int byte=0;byte<4;++byte) { h^=uint64_t((v>>(8*byte))&0xFFu); h*=0x100000001b3ull; }
    }
    return h;
}

/**
 * Maior deslocamento, além da posição da âncora p, que um passo MTP grava ou lê nos caches da QSA (lote_zeragem=alcance).
 * @llmdoc O verify M4 grava e lê o alvo em p..p+3 (comprimentos p+j, montar_entradas_verify); os drafts d1..d3 gravam e
 *   leem o draft em p−1..p+1 (comprimento p−1, enfileirar_drafts); o re-draft de k = n−1 linhas grava p..p+n−2; os
 *   drafts antecipados do passo seguinte, com a âncora em p' = p+n e n ≤ 4, gravam e leem o draft até p'+1 = p+5
 *   (antecipar_drafts_seguintes). Nenhum corpo da QSA lê posição acima do comprimento da linha (leitura registrada em
 *   DIFF-8K-262K-20261202/P1/LEIA-ME.txt), então o maior índice tocado no passo é p+5.
 */
constexpr uint32_t ZERAGEM_FOLGA_MTP=5;

/**
 * Alcance da zeragem limitada de uma requisição: as posições [0, alcance) dos caches da QSA que ela pode tocar.
 * @param total tokens do prompt declarados no `entrar`
 * @param maximo tokens de saída declarados no `entrar`
 * @param contexto tokens por vaga (capacidade dos caches)
 * @return uint32_t total + maximo + ZERAGEM_FOLGA_MTP arredondado para cima a 16 (a página da QSA); 0 quando isso
 *   alcança o contexto (a zeragem fica a de sempre, o buffer inteiro)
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
 *   da QSA só leem até o comprimento: laco_tokens.h, PaginasQSA::tabela_programa). Entram os estados de recorrência
 *   da GDN (anel da conv, checkpoint, registros, erro e decaimento), o estado da conv do PLE e o rascunho do MoE do
 *   alvo, que mudam a cada linha. No mk395_host é o GuardaPrefixoHIP; a prova de CPU usa um sintético.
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
     * Copia o banco do prefixo de volta para os estados vivos, antes do primeiro lançamento da requisição retomada.
     * @return void
     * @throws std::runtime_error banco nunca guardado ou falha do dispositivo
     */
    virtual void restaurar()=0;
};

/**
 * Interface abstrata (sem HIP) para o pool paginado compartilhado de KV QSA (Fase 3, δ = 0).
 * @llmdoc Implementada por GerenciadorPoolPaginasQSA em pool_paginas_qsa_hip.h; nula preserva o modo legado.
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
    double gpu_ms = 0.0;
};

/**
 * Fronteira HOST sem HIP para o caminho adaptativo B1 (Prompt Lookup + drafts K ∈ {1, 7} + verify T = 8 δ = 0).
 * @llmdoc Mantém modo_serve.h livre de HIP (provas de CPU compilam intactas). Implementado por ExecutorAdaptativoB1HIP.
 */
struct ExecutorAdaptativoB1Serve {
    virtual ~ExecutorAdaptativoB1Serve() = default;
    /**
     * Executa re-draft de n_redraft linhas (1..7) para manter o KV causal do draft consistente.
     * @param tokens ids dos n_redraft tokens
     * @param comprimentos posições KV de cada token
     * @param n_redraft quantidade de linhas (1..7)
     * @param hidden_gpu endereço GPU F32 [>=n_redraft][10240]
     * @return double tempo de GPU em ms
     */
    virtual double executar_redraft(const int32_t* tokens, const int32_t* comprimentos, int32_t n_redraft,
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
     * @return double tempo de GPU em ms
     */
    virtual double executar_drafts_k(int32_t ancora, uint64_t hidden_ancora_gpu, const float* hidden_ancora_host,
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
     * Executa verify T = 8 (V = 1, VALU δ = 0 em T = 0 ou rejection sampling exato em T > 0) + publicação PLE/GDN +
     * re-draft das linhas aceitas + cópia da âncora.
     * @param tokens âncora + 7 propostas
     * @param contexto_engram dois tokens anteriores à âncora
     * @param posicao posição da âncora
     * @param controles_gdn controles {ini, w, modo, p} das 36 camadas GDN
     * @param limite_n máximo de tokens a comprometer (1..8)
     * @param destino_hidden_ancora endereço GPU de a4_.hidden (recebe linha comprometidos - 1 em [0])
     * @param amostragem configuração de amostragem estocástica da requisição (nullptr ou temperatura == 0 -> greedy δ = 0)
     * @return ResultadoVerifyAdaptativoB1 resultados validados
     */
    virtual ResultadoVerifyAdaptativoB1 executar_verify_t8(
        const std::array<int64_t, 8>& tokens,
        const std::array<int64_t, 2>& contexto_engram,
        int32_t posicao,
        const std::vector<ControleGDN>& controles_gdn,
        int32_t limite_n,
        uint64_t destino_hidden_ancora,
        const megakernel::amostragem::ConfigAmostragemReq* amostragem = nullptr) = 0;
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
    /** Informa se o controlador está fora de cooldown e apto a ativar `DFLASH2_ATIVO` por streak. */
    virtual bool pode_ativar_por_streak() const = 0;
    /** Informa se o controlador pode ativar no passo atual (sonda imediata do Passo 1 ou `streak_alta >= 2`). */
    virtual bool pode_ativar_passo(int32_t streak_alta) const = 0;
    /** Ativa `DFLASH2_ATIVO` na sonda do Passo 1 ou por streak e descarrega taps pendentes no anel SWA. */
    virtual void ativar_por_streak() = 0;
    /** Retorna verdadeiro se há contexto aquecido (no anel SWA-2048 ou no buffer lazy de taps). */
    virtual bool tem_contexto() const = 0;
    /** Retorna verdadeiro se o anel SWA-2048 + taps pendentes terminam exatamente em `pos_esperada` sem lacunas. */
    virtual bool contexto_alinhado(int32_t pos_esperada) const = 0;
    /** Sai de `DFLASH2_ATIVO` para `MTP3_AGUARDANDO` sem penalidade de backoff quando a vaga roda em `B2..B4`. */
    virtual void sair_ativo_sem_penalidade() = 0;
    /** Registra uma lacuna de contexto sem captura dos 5 taps até `nova_pos`, saindo de `DFLASH2_ATIVO`. */
    virtual void notificar_lacuna_contexto(int32_t nova_pos) = 0;
    /** Descarrega eventuais taps acumulados em `taps_prefill_dev_` antes de novo bloco de prefill. */
    virtual void descarregar_taps_pendentes() = 0;
    /** Retorna a posição final válida atualmente aquecida no anel SWA-2048. */
    virtual int32_t pos_ctx_valido() const = 0;
    /** Injeta no anel SWA-2048 os `n_acc` (`1..8`) tokens comprometidos já capturados nos 5 taps HC pelo verify. */
    virtual void injetar_contexto_pos_verify(int32_t pos_ctx, int32_t n_acc) = 0;
    /** Semeia o anel SWA-2048 com até 2048 tokens da cauda do prefill já capturados nos 5 taps HC pelo prefill grande. */
    virtual void injetar_contexto_prefill(int32_t pos_inicio, int32_t n_tokens) = 0;
    /** Propõe 7 IDs via HIP Graph DFlash2 (`T = 8`, MXFP4 + cabeça podada Top-16 + CandidateSelector) e retorna ms GPU. */
    virtual double propor_bloco_t8(int32_t ancora_id, int32_t pos_bloco, int32_t* propostas_out,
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
 *   linha da âncora (programa fundido, k = n − 1). Com o re-draft fundido desligado (desacoplarRedraftDraftM16, a
 *   produção B4), k = 0 e a âncora vai sozinha a partir da linha linhaAnteriorNaGPU, não da linha 0.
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
 * Lado do device de um passo do serve (HIP no mk395_host, sintético na prova de CPU).
 *
 * @llmdoc Na volta de `executar` a GPU está parada, e as escritas seguintes não correm com nenhum lançamento. O `zerar`
 *   pode só enfileirar o trabalho no device, desde que ele termine antes do próximo lançamento ler o buffer (no
 *   mk395_host, cópia no stream nulo esperada pela cerca do `executar`). Os métodos `enfileirar_*` servem ao lote
 *   do decode MTP: só enfileiram na fila do lote, e a conclusão é do LoteDecodeMTP.
 */
struct ExecutorServe {
    virtual ~ExecutorServe()=default;
    /**
     * Escreve bytes no início de um buffer do programa.
     *
     * @param buffer id do buffer no manifesto
     * @param dados bytes
     * @param bytes tamanho
     * @return void
     * @throws std::runtime_error: escrita recusada
     */
    virtual void escrever(uint32_t buffer,const void* dados,uint64_t bytes)=0;
    /**
     * Escreve bytes no início de um buffer `entrada` do programa, podendo só enfileirar a cópia.
     *
     * @param buffer id do buffer no manifesto (nunca tabela de páginas da QSA)
     * @param dados bytes, vivos e inalterados até o próximo `executar` deste executor retornar
     * @param bytes tamanho
     * @return void
     * @throws std::runtime_error: escrita recusada
     * @llmdoc Contrato mais fraco que o `escrever`: a cópia só precisa terminar antes de o próximo `executar` ler o
     *   buffer (no mk395_host, hipMemcpyAsync no stream nulo esperado pela cerca do `executar`). O padrão escreve na
     *   hora, o que cumpre o contrato; os bytes gravados são os mesmos nos dois caminhos.
     */
    virtual void enfileirar_escrita(uint32_t buffer,const void* dados,uint64_t bytes) { escrever(buffer,dados,bytes); }
    /**
     * Zera um buffer inteiro do programa.
     *
     * @param buffer id do buffer no manifesto
     * @return void
     * @throws std::runtime_error: falha do device
     */
    virtual void zerar(uint32_t buffer)=0;
    /**
     * Zera só os primeiros bytes de um buffer do programa (zeragem da abertura limitada ao alcance da requisição).
     *
     * @param buffer id do buffer no manifesto
     * @param bytes bytes a zerar a partir do início, maior que zero, múltiplo de 256 e até o tamanho do buffer
     * @return void
     * @throws std::runtime_error: executor sem a zeragem parcial, bytes fora do contrato ou falha do device
     * @llmdoc Só a opção lote_zeragem=alcance chama (LacoServeMTP::zerar_estados_abertura, nos caches da QSA). Mesmo
     *   contrato de fila do `zerar`: pode só enfileirar, desde que termine antes do próximo lançamento ler o buffer.
     *   O padrão recusa com erro explícito, sem zerar o buffer inteiro no lugar.
     */
    virtual void zerar_inicio(uint32_t buffer,uint64_t bytes) {
        (void)buffer;(void)bytes;
        throw std::runtime_error("partial opening zeroing not implemented in this executor");
    }
    /**
     * Lê bytes do início de um buffer do programa.
     *
     * @param buffer id do buffer no manifesto
     * @param dados destino
     * @param bytes tamanho
     * @return void
     * @throws std::runtime_error: leitura recusada
     */
    virtual void ler(uint32_t buffer,void* dados,uint64_t bytes)=0;
    /**
     * Passo do Engram: ids n-gram do token, resolução no nível quente e tabela do passo nos buffers do Engram.
     *
     * @param token token do passo
     * @param contexto os dois tokens anteriores da requisição (o mais antigo primeiro; EOS antes do início)
     * @return void
     * @throws std::runtime_error: os de engram::preparar_passo
     */
    virtual void preparar_engram(int64_t token,const std::array<int64_t,2>& contexto)=0;
    /**
     * Prepara o Engram de um bloco contíguo com o contexto anterior à primeira posição.
     *
     * @param tokens tokens do bloco, na ordem da requisição
     * @param contexto dois tokens anteriores ao bloco
     * @return void
     * @throws std::runtime_error: executor sem implementação para blocos maiores que um token
     * @llmdoc O padrão preserva executores M1; o ExecutorHIP resolve o bloco inteiro antes do replay.
     */
    virtual void preparar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
        if(tokens.size()!=1) throw std::runtime_error("executor without block Engram");
        preparar_engram(tokens[0],contexto);
    }
    /**
     * ENGRAM-FLUXO-DECODE: prepara o Engram de um bloco com a gravação enfileirada no stream do lote do decode, sem
     * parar a GPU.
     *
     * @param tokens tokens do bloco, na ordem da requisição
     * @param contexto dois tokens anteriores ao bloco
     * @return void
     * @throws std::runtime_error: executor sem gravação no fluxo, ou os de engram::preparar_passo_no_fluxo
     * @llmdoc Mesmos ids, slots e bytes do preparar_engram_bloco; contrato do chamador: nenhum leitor do nível quente ou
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
     * @param contexto dois tokens anteriores ao bloco (os mesmos do preparar_engram_bloco seguinte)
     * @return void
     * @throws std::runtime_error: os do executor que antecipa (forma do n-grama ou falha anterior da antecipação)
     * @llmdoc Só leitura da tabela no HOST, sem tocar diretório, staging nem GPU: os bits do passo não dependem dela.
     *   Os ids de cada posição só dependem dela e das anteriores, então os do prefixo são os mesmos do bloco inteiro.
     *   Executor sem tabela em arquivo (provas na CPU) não tem o que antecipar: o padrão não faz nada.
     */
    virtual void antecipar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
        (void)tokens;(void)contexto;
    }
    /**
     * Um lançamento do programa (MKG1 + vínculos), até a GPU parar.
     *
     * @return void
     * @throws std::runtime_error: lançamento recusado ou com erro
     */
    virtual void executar()=0;
    /**
     * Publica a PLE do último target M4 e espera o dispositivo.
     *
     * @param comprometidos tokens comprometidos, âncora incluída (1..4)
     * @return void
     * @throws std::runtime_error: executor sem publicador, comprometidos fora de 1..4 ou falha do lançamento
     * @llmdoc Publica somente os primeiros comprometidos (âncora incluída) do último target M4. O padrão recusa.
     */
    virtual void publicar_ple(int32_t comprometidos) {
        (void)comprometidos;throw std::runtime_error("executor without PLE MTP publication");
    }
    /**
     * Enfileira um lançamento do programa no lote aberto do dispositivo, sem cerca nem auditoria.
     *
     * @return void
     * @throws std::runtime_error: executor sem lote assíncrono ou lançamento recusado
     * @llmdoc Mesmo programa do `executar`; as escritas, cópias e leituras enfileiradas antes estão na mesma fila,
     *   então o lançamento as vê concluídas. A cerca e a auditoria são do dono do lote (LoteDecodeMTP). O padrão
     *   recusa explicitamente.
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
     * @llmdoc Os mesmos bytes que enfileirar_escrita/enfileirar_copia gravariam, nos mesmos buffers, antes do mesmo
     *   programa e na mesma fila; o kernel de entradas roda na fila de compute, então a cópia não passa pela fila SDMA
     *   (que no HIP sobre PAL força uma espera da CPU a cada troca de motor). O padrão recusa explicitamente.
     */
    virtual void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) {
        (void)escritas;(void)copia;throw std::runtime_error("executor without queued execution with inputs");
    }
    /**
     * A1.3a: enfileira até N escritas imediatas (até 8) e M cópias D2D (até 4) no kernel mk_copias_lancamento.
     *
     * @param escritas ponteiro para n_escritas escritas imediatas
     * @param n_escritas quantidade de escritas imediatas
     * @param copias ponteiro para n_copias cópias D2D
     * @param n_copias quantidade de cópias D2D
     * @return void
     * @throws std::runtime_error se o executor só suporta 2 escritas + 1 cópia ou lançamento recusado
     * @llmdoc Mantém compatibilidade com mocks/executores antigos delegando para enfileirar_execucao_com_entradas
     *   quando n_escritas <= 2 && n_copias <= 1.
     */
    virtual void enfileirar_execucao_com_entradas_n(const EscritaImediataMTP* escritas,size_t n_escritas,
                                                    const CopiaDispositivoMTP* copias,size_t n_copias) {
        if(n_escritas>2 || n_copias>1)
            throw std::runtime_error("executor without the extended batch input table (A1.3a)");
        EscritaImediataMTP e2[2]={};
        for(size_t i=0;i<n_escritas;++i) e2[i]=escritas[i];
        CopiaDispositivoMTP c1=n_copias ? copias[0] : CopiaDispositivoMTP{};
        enfileirar_execucao_com_entradas(e2,c1);
    }
    /**
     * A1.3a: capacidade máxima de escritas imediatas e cópias D2D aceitas por enfileirar_execucao_com_entradas_n.
     * @return std::pair<size_t,size_t> {max_escritas, max_copias}
     * @llmdoc Padrão legado {2, 1}; ExecutorHIP sobrescreve com {MAX_ESCRITAS_LOTE, MAX_COPIAS_LOTE} ({8, 4}).
     */
    virtual std::pair<size_t,size_t> capacidade_entradas_lote() const noexcept { return {2,1}; }
    /**
     * Indica se este executor registra lançamentos na fila de replay do persistente.hsaco (LoteDecodeMTPHIP).
     * @return bool true em ExecutorHIP; false em executores dedicados hipGraph_t (verify/draft/redraft/publicar M16)
     * @llmdoc Permite ao CoordenadorLote traduzir exatamente o índice de um TIMEOUT_RESIDENCIA quando o lote mistura
     *   executores persistentes e dedicados.
     */
    virtual bool usa_lote_dispositivo() const noexcept { return true; }
    /**
     * A1.6d: indica se endereco_dispositivo() devolve endereços físicos reais de VRAM (para dedupe de zeragens).
     * @return bool true em ExecutorHIP / ExecutorSequenciaLote sobre HIP; false em executores sintéticos
     */
    virtual bool possui_enderecos_dispositivo() const noexcept { return false; }
    /**
     * A1.3b: enfileira a dispersão de entradas pequenas do verify via kernel compute único (opcional).
     *
     * @param buffers ids dos buffers de destino no manifesto deste executor
     * @param origens ponteiros de origem em memória fixada (vivos até conclusão do lote)
     * @param tamanhos tamanho em bytes de cada escrita (múltiplo de 4)
     * @return bool true se enfileirou via kernel de dispersão; false = chamador faz enfileirar_escrita individual
     * @throws std::runtime_error erro HIP ou contrato de destino violado
     * @llmdoc A1.3b: reduz ~50 hipMemcpyAsync H2D de 8–16 B por vaga para 1 lançamento leve na fila compute (δ = 0).
     */
    virtual bool enfileirar_dispersao_entradas(const std::vector<uint32_t>& buffers,
                                               const std::vector<const void*>& origens,
                                               const std::vector<uint64_t>& tamanhos) {
        (void)buffers;(void)origens;(void)tamanhos;return false;
    }
    /**
     * Enfileira a cópia device→device entre dois buffers do mesmo programa, na fila do lote.
     *
     * @param destino id do buffer `entrada` próprio que recebe os bytes
     * @param origem id do buffer de onde saem os bytes (fora de peso)
     * @param bytes tamanho, não maior que nenhum dos dois buffers
     * @return void
     * @throws std::runtime_error: executor sem lote, buffers fora do contrato ou cópia recusada
     * @llmdoc Transporte de bits entre lançamentos encadeados (saída de um forward vira entrada do seguinte), sem
     *   passar pelo HOST. O padrão recusa explicitamente.
     */
    virtual void enfileirar_copia(uint32_t destino,uint32_t origem,uint64_t bytes) {
        (void)destino;(void)origem;(void)bytes;throw std::runtime_error("executor without queued copy");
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
     *   que o próprio verify gravou, o que só vale quando comprometidos = num_bonus + 1 (limite 4, sem replay forçado)
     * @return void
     * @throws std::runtime_error: executor sem publicador ou sem lote, bônus fora de 0..3 ou lançamento recusado
     * @llmdoc O buffer `mtp.num_bonus` do publicador é o mesmo endereço do verify: com bonus nulo o publicador lê
     *   o valor que a escrita do `publicar_ple` gravaria, então os bits publicados são os mesmos. O padrão recusa.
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
     * Enfileira leitura D2H compacta de 36 B (`verify_argmax[4]`, `verify_bonus`, `verify_saidas[4]`) em uma cópia só.
     *
     * @param destino_36b ponteiro para `AreaFixadaDecodeMTP::verify_argmax` (9 int32 contíguos)
     * @return bool true se enfileirou a leitura única; false para cair nas 3 leituras individuais
     * @throws std::runtime_error falha HIP no enfileiramento da leitura compacta
     * @llmdoc Reduz 3 chamadas `hipMemcpyAsync` D2H para 1 no caminho quente do verify B1, mantendo δ = 0.
     */
    virtual bool enfileirar_leitura_resumo_verify(void* destino_36b) {
        (void)destino_36b;
        return false;
    }
    /**
     * Gancho depois de cada passo (argmax já lido, GPU parada): o ExecutorHIP despeja os buffers pedidos na conferência
     * (`despejo=`); o padrão não faz nada.
     *
     * @param posicao posição do token do passo na requisição
     * @return void
     * @throws std::runtime_error: leitura ou gravação do despejo recusada
     */
    virtual void depois_do_passo(int32_t posicao) { (void)posicao; }
    /**
     * Fecha somente a contagem HOST da abertura feita para uma rota externa.
     * @param posicao última posição concluída
     * @return void
     * @throws std::runtime_error erro de registro específico da implementação
     * @llmdoc Não lê buffers MKG1 antigos nem apresenta seu replay como se fosse
     *   o prefill externo. O padrão não tem telemetria de abertura para fechar.
     */
    virtual void depois_prefill_externo(int32_t posicao) { (void)posicao; }
    /**
     * Tempo de kernel do último lançamento (hipEvent do replay no executor HIP).
     *
     * @return double ms do último `executar` (0 no executor sintético, que não tem relógio de device)
     * @llmdoc Só leitura de um tempo já medido no device; o laço MTP o registra por fase, sem estimar nada.
     */
    virtual double ultimo_kernel_ms() const { return 0.0; }
};

/** Buffers do programa que o laço escreve ou lê por nome. */
struct BuffersServe {
    const Ligacao* token=nullptr;      ///< global.token_entrada (I32 ou I64, M ou M + 1 elementos)
    const Ligacao* token_i64=nullptr;  ///< global.token_entrada.i64 (I64 [M]), opcional
    const Ligacao* argmax=nullptr;     ///< global.argmax (I32 [M] ou recorte final [1])
    std::vector<const Ligacao*> comprimentos, tabelas, estados;
    const Ligacao *engram_ids=nullptr, *engram_slots=nullptr, *engram_quente=nullptr, *engram_escala=nullptr;
    const Ligacao *engram_contexto=nullptr;  ///< global.engram.contexto (I64 [2]), opcional: contexto B1 do PLE_HASH
    const Ligacao *engram_inicios=nullptr;   ///< global.engram.inicios (I32 [2]), opcional: [0,M] do PLE_HASH
    uint32_t M=0;
    /** @return bool o programa tem o gather Engram (os quatro buffers) */
    bool engram() const { return engram_ids!=nullptr; }
    /** @return uint64_t slots do nível quente (elementos FP8 / 160) */
    uint64_t slots_engram() const { return engram_quente ? engram_quente->elementos/ENGRAM_LARGURA : 0; }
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
 * Bytes do início de um estado que a zeragem limitada zera para um alcance.
 * @param l ligação de categoria `estado`
 * @param alcance posições [0, alcance) da requisição, múltiplo de 16 e menor que o contexto (calcular_alcance_zeragem)
 * @param contexto tokens por vaga
 * @return uint64_t 0 para um estado que não é indexado pela posição (vai inteiro, como sempre); para os caches da
 *   QSA, os bytes das páginas [0, alcance/16)
 * @throws std::runtime_error cache da QSA fora do leiaute paginado BF16 do contexto, ou alcance fora do contrato
 * @llmdoc Leiautes de f3_qsahc/qsahc_device.h (cabeçalho, página de 16 tokens, tabela identidade de
 *   PaginasQSA::tabela_programa): `k_cache` e `v_cache` [página][16][2][256], `raw_key_cache` [página][16][128] e
 *   `compressed_key_cache` [página][4][128], todos BF16; a posição t fica nos elementos [t·L, (t+1)·L) com L = 512,
 *   512, 128 e 32. Os demais estados (GDN, conv do PLE, rascunho do MoE) têm tamanho fixo e não são indexados pela
 *   posição. Com o alcance múltiplo de 16, os bytes são múltiplos de 1024 (página da comprimida).
 */
inline uint64_t bytes_zeragem_alcance(const Ligacao& l,uint32_t alcance,uint32_t contexto) {
    uint64_t porToken=0;
    const bool ehRaw=termina_com(l.nome,".raw_key_cache");
    if(termina_com(l.nome,".k_cache") || termina_com(l.nome,".v_cache")) porToken=dimensoes_modelo::ATENCAO_DIM_KV;
    else if(ehRaw) porToken=dimensoes_modelo::INDEXADOR_DIM_CABECA;
    else if(termina_com(l.nome,".compressed_key_cache")) porToken=32;
    else return 0;
    if(l.categoria!="estado" || l.tipo!=2 || l.elementos!=uint64_t(contexto)*porToken || l.bytes!=l.elementos*2)
        throw std::runtime_error("QSA cache outside the context's paged BF16 layout: "+l.nome);
    if(!alcance || alcance%QSA_TOKENS_PAGINA || alcance>=contexto)
        throw std::runtime_error("zeroing range outside the contract for "+l.nome);
    if(ehRaw) return std::min(l.bytes,dimensoes_modelo::QSA_ANEL_RAW_BYTES);
    return uint64_t(alcance)*porToken*2;
}

/**
 * Acha e confere os buffers do serve nas ligações do programa.
 *
 * @param ls ligações do programa (ordem dos ids)
 * @param M_esperado zero infere a forma; outro valor exige M e argmax com todas as linhas (target MTP)
 * @return BuffersServe
 * @throws std::runtime_error: buffer fixo ausente, repetido, com dtype/categoria/forma fora do serve ou Engram
 *   incompleto
 * @llmdoc M = elementos do token I64, se presente; senão elementos do argmax. Admite 1/4/16/32/64. Token,
 *   comprimentos, tabelas e Engram são `entrada` (readonly, escritos pelo host); argmax [M] ou [1] fora de peso.
 */
inline BuffersServe achar_buffers_serve(const std::vector<Ligacao>& ls,uint32_t M_esperado=0) {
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
            exigir(entrada && l.tipo==3 && l.elementos%ENGRAM_LARGURA==0,l,"FP8 input [S·160]");
        } else if(l.nome=="global.engram.escala") { unico(r.engram_escala,l); exigir(entrada && l.tipo==1 && l.elementos==1,l,"F32 input [1]"); }
        else if(l.nome=="global.engram.contexto") { unico(r.engram_contexto,l); exigir(entrada && l.tipo==5,l,"I64 input"); }
        else if(l.nome=="global.engram.inicios") { unico(r.engram_inicios,l); exigir(entrada && l.tipo==4,l,"I32 input"); }
        else if(termina_com(l.nome,".qsa.comprimentos")) { exigir(entrada && l.tipo==4,l,"I32 input"); r.comprimentos.push_back(&l); }
        else if(termina_com(l.nome,".qsa.tabela")) { exigir(entrada && l.tipo==4,l,"I32 input"); r.tabelas.push_back(&l); }
        if(l.categoria=="estado") r.estados.push_back(&l);
    }
    if(!r.token || !r.argmax) throw std::runtime_error("program without global.token_entrada or global.argmax in the manifest");
    const uint64_t m=r.token_i64 ? r.token_i64->elementos : r.argmax->elementos;
    if(m!=1 && m!=4 && m!=16 && m!=32 && m!=64)
        throw std::runtime_error("modo=serve admits M = 1, 4, 16, 32 or 64, got "+std::to_string(m));
    r.M=uint32_t(m);
    if(M_esperado && (r.M!=M_esperado || r.argmax->elementos!=r.M))
        throw std::runtime_error("argmax outside the expected serve shape: "+std::to_string(r.argmax->elementos));
    exigir(r.argmax->elementos==1 || r.argmax->elementos==r.M,*r.argmax,"1 or M elements");
    exigir(r.token->elementos==r.M || r.token->elementos==r.M+1,*r.token,"M or M + 1 elements");
    if(r.token_i64) exigir(r.token_i64->elementos==r.M,*r.token_i64,"M elements");
    for(const auto* c:r.comprimentos) exigir(c->elementos==r.M,*c,"M elements");
    const int engram=int(!!r.engram_ids)+int(!!r.engram_slots)+int(!!r.engram_quente)+int(!!r.engram_escala);
    if(engram && engram!=4) throw std::runtime_error("incomplete Engram in the manifest: ids, slots, nivel_quente and escala go together");
    if(engram) {
        exigir(r.engram_ids->elementos==uint64_t(ENGRAM_CABECAS)*r.M,*r.engram_ids,"16·M elements");
        exigir(r.engram_slots->elementos==uint64_t(ENGRAM_CABECAS)*r.M,*r.engram_slots,"16·M elements");
        exigir(r.slots_engram()>=uint64_t(ENGRAM_CABECAS)*r.M,*r.engram_quente,"S ≥ 16·M slots");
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
 *   GDN se perde (medido no PRIMEIRO-TOKEN: host com CAP 8 sobre o programa de CAP 16 diverge da F5 a partir da
 *   posição 15). Por isso o CAP sai do programa, e um CAP pedido diferente é erro.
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
     * Enfileira a mesma cópia do resíduo no fluxo nulo, sem esperar por ela (prefill_estacionamento=sem_espera).
     * @param destino endereço GPU de um banco reservado antes do Engram, fora da arena do prefill
     * @param bytes tamanho exato do resíduo cedido (linhas·10240·4)
     * @return void
     * @throws std::runtime_error resíduo ausente, tamanho divergente, destino na arena, cópia recusada ou executor
     *   sem a opção
     * @llmdoc O chamador só pode ler o banco depois de uma cerca do fluxo nulo (a do executar seguinte) e já deve
     *   ter lido o último hidden. O padrão recusa, sem trocar por cópia cercada.
     */
    virtual void copiar_residuo_sem_espera(uint64_t destino, uint64_t bytes) {
        (void)destino; (void)bytes;
        throw std::runtime_error("residual copy without wait not implemented in this executor");
    }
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
     * Libera o resíduo depois de seus consumidores terminarem.
     * @return void
     * @throws std::runtime_error publicação ou consumidor ainda pendente
     * @llmdoc Não reutiliza arena nem encerra comando vivo implicitamente.
     */
    virtual void liberar_residuo() = 0;
};

/**
 * Fonte dos vetores de imagem de uma requisição: uma das duas, nunca as duas juntas.
 * @llmdoc `ids` é a fonte de prova (VISAO-PREFILL): a linha k do vetor é a linha da tabela de embedding do ID ids[k],
 *   com a mesma desquantização do lookup, para provar que o caminho por vetor dá os bits do caminho por ID. `pixels` é
 *   a fonte do servidor (frente V2): os `pixel_values` BF16 de cada imagem, que a torre de visão (frente V1) transforma
 *   nos vetores na publicação. As imagens da fonte `prefixo` (inteiras antes da base G reaproveitada) vêm primeiro e
 *   não trazem dado: nenhum executor lê vetor de slot antes de G, então as linhas delas ficam sem vetor e a torre só
 *   roda para as imagens de `pixels`, a partir da linha linhas_prefixo.
 */
struct FonteVetoresImagem {
    std::vector<int64_t> ids;  ///< um ID por linha de vetor, na ordem das linhas (todas as imagens concatenadas)
    std::vector<uint16_t> pixels;  ///< BF16 [patches][1536] das imagens de `pixels`, na ordem do processador
    std::vector<std::array<uint32_t,3>> grades;  ///< image_grid_thw (1, 2h, 2w) de cada imagem dos `pixels`, em patches
    uint32_t linhas_prefixo=0;  ///< linhas de vetor das imagens `prefixo`, as primeiras da requisição (sem vetor)
};

/** O que a publicação de uma requisição faz com a fonte dos vetores (planejar_publicacao_vetores). */
struct PlanoPublicacaoVetores {
    bool torre=false;          ///< roda a torre sobre os pixels
    bool ids=false;            ///< materializa os vetores da fonte de prova `ids`
    uint32_t linha_inicial=0;  ///< primeira linha de vetor escrita (as anteriores são das imagens `prefixo`)
    uint64_t patches=0;        ///< patches da torre (soma das grades), 0 sem torre
};

/**
 * Plano da publicação dos vetores de uma requisição, conferido antes de qualquer cópia.
 * @param fonte fonte dos vetores da requisição
 * @param linhas linhas de vetor declaradas (RequisicaoMultimodal::linhas_vetores)
 * @param valoresPorPatch valores de pixel por patch (ENTRADA_PATCH da torre)
 * @param patchesPorLinha patches por linha de vetor (PATCHES_POR_TOKEN da torre)
 * @return PlanoPublicacaoVetores torre e linha inicial, ids, ou nada (requisição só com imagens `prefixo`)
 * @throws std::runtime_error fontes misturadas, sem fonte para linhas fora do prefixo, IDs ou pixels com outro número
 *   de linhas
 * @llmdoc Ponto único da conta da publicação (PublicadorMultimodalHIP::publicar), sem HIP, provado na CPU. As linhas
 *   [0, linhas_prefixo) são das imagens inteiras antes da base G e ficam sem vetor; a torre escreve a partir de
 *   linhas_prefixo. A fonte `ids` não convive com `prefixo` nem com `pixels`.
 */
inline PlanoPublicacaoVetores planejar_publicacao_vetores(const FonteVetoresImagem& fonte,uint32_t linhas,
                                                          uint64_t valoresPorPatch,uint64_t patchesPorLinha) {
    const bool porPixels=!fonte.pixels.empty(), porIds=!fonte.ids.empty();
    const uint32_t prefixo=fonte.linhas_prefixo;
    if((porPixels && porIds) || (porIds && prefixo) || prefixo>linhas || (!porPixels && !porIds && prefixo!=linhas))
        throw std::runtime_error("image vector source missing or mixed");
    PlanoPublicacaoVetores plano;
    plano.linha_inicial=prefixo;
    if(porPixels) {
        for(const auto& g:fonte.grades) plano.patches+=uint64_t(g[0])*g[1]*g[2];
        if(plano.patches!=uint64_t(linhas-prefixo)*patchesPorLinha || fonte.pixels.size()!=plano.patches*valoresPorPatch)
            throw std::runtime_error("image pixels with another row count");
        plano.torre=true;
    } else if(porIds) {
        if(fonte.ids.size()!=linhas) throw std::runtime_error("vector source with another row count");
        plano.ids=true;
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

/** Laço do serve: protocolo de linha sobre um ExecutorServe. */
class LacoServe {
public:
    /** Contagem da sessão.
     * @llmdoc recusada só é preenchida pelo rodar_serve_texto (mk395_host.cpp): a primeira linha da troca saiu como
     *   `recusado <motivo>` e nada foi executado; o fechamento E3 usa isso para aceitar a sessão sem comando consumido. */
    struct Contagem { uint64_t passos=0, requisicoes=0; bool recusada=false; };

    /**
     * Prepara o laço sobre um programa ligado.
     *
     * @param ligacoes ligações do programa (vivas enquanto o laço existir)
     * @param executor lado do device
     * @param contexto_maximo tokens reservados por requisição (prompt + gerados)
     * @param cap CAP da recorrência da GDN (o do programa, cap_do_programa, quando ele tem GDN)
     * @param vocabulario tamanho do vocabulário (o argmax tem de cair em [0, vocabulario))
     * @param eos_ple EOS do n-gram da PLE (text_config.eos_token_id)
     * @throws std::runtime_error: os de achar_buffers_serve e cap_do_programa, CAP diferente do programa, tabela da QSA
     *   menor que o contexto ou vocabulário vazio
     */
    LacoServe(const std::vector<Ligacao>& ligacoes,ExecutorServe& executor,int32_t contexto_maximo,int32_t cap,
              int64_t vocabulario,int64_t eos_ple)
        :ls_(ligacoes),ex_(executor),b_(achar_buffers_serve(ligacoes)),cap_(cap),contexto_maximo_(contexto_maximo),
         vocab_(vocabulario),eos_(eos_ple) {
        if(vocabulario<=0) throw std::runtime_error("empty vocabulary");
        const int32_t cap_programa=cap_do_programa(ligacoes);
        if(cap_programa && cap!=cap_programa)
            throw std::runtime_error("host GDN CAP ("+std::to_string(cap)+") differs from the program ("+
                                     std::to_string(cap_programa)+")");
        qsa_.preparar(contexto_maximo);
        for(const auto* t:b_.tabelas) (void)qsa_.tabela_programa(t->elementos,contexto_maximo-1);
        gdn_.preparar(ls_,int32_t(b_.M),cap_);
    }

    /** @return const BuffersServe& buffers achados no manifesto */
    const BuffersServe& buffers() const { return b_; }
    /** @return const ControlesGDN& controles da GDN (estado da requisição) */
    const ControlesGDN& controles() const { return gdn_; }
    /** @return Contagem passos e requisições atendidos */
    const Contagem& contagem() const { return n_; }

    /**
     * Liga a rota estática externa antes de abrir a primeira requisição.
     * @param executor dono dos bancos já reservados e do resíduo pendente
     * @return void
     * @throws std::runtime_error rota repetida, requisição aberta ou capacidade inválida
     * @llmdoc A seleção é explícita para linhas bloco; passos decode M1 continuam
     *   no programa MKG1 existente, sem fallback entre rotas após uma falha.
     */
    void registrar_prefill_grande(ExecutorPrefillGrandeServe& executor) {
        if (prefillGrande_ || aberta_ || tabelas_escritas_ || !executor.capacidade() ||
            executor.capacidade() > uint32_t(contexto_maximo_))
            throw std::runtime_error("large prefill route incompatible with the M1 loop");
        prefillGrande_ = &executor;
    }

    /**
     * Continua a requisição do laço ativo em outra forma do mesmo programa.
     *
     * @param origem laço ativo antes da troca de forma
     * @return void
     * @throws std::runtime_error: configuração da requisição ou controles GDN incompatíveis
     * @llmdoc Copia apenas estado HOST, pareado pelo nome da camada/controle. Buffers, T, tabelas e executor permanecem
     *   os desta forma; estados GPU já compartilhados pelo host não são escritos nem zerados. A contagem segue o ativo.
     */
    void continuar_de(const LacoServe& origem) {
        if(this==&origem) return;
        if(cap_!=origem.cap_ || contexto_maximo_!=origem.contexto_maximo_ || vocab_!=origem.vocab_ || eos_!=origem.eos_)
            throw std::runtime_error("serve shapes with different request configuration");
        if(gdn_.camadas.size()!=origem.gdn_.camadas.size())
            throw std::runtime_error("serve shapes with different GDN layers");
        // @llmdoc Indexar a origem uma vez evita varrer todas as ligações para cada par de camadas na troca.
        auto nome_controle=[](const std::vector<Ligacao>& ligacoes,uint32_t buffer)->const std::string& {
            for(const auto& l:ligacoes) if(l.buffer==buffer) return l.nome;
            throw std::runtime_error("GDN control without a binding");
        };
        std::map<std::string,const ControlesGDN::Camada*> fontes;
        for(const auto& c:origem.gdn_.camadas) {
            const auto& nome=nome_controle(origem.ls_,c.buffer);
            if(!fontes.emplace(nome,&c).second) throw std::runtime_error("GDN control repeated at the source: "+nome);
        }
        auto novas=gdn_.camadas;
        for(auto& destino:novas) {
            const auto it=fontes.find(nome_controle(ls_,destino.buffer));
            if(it==fontes.end() || it->second->estado.size()!=destino.estado.size())
                throw std::runtime_error("GDN control without a compatible pair across shapes");
            destino.estado=it->second->estado;
            destino.atual.clear();
        }
        gdn_.camadas.swap(novas);
        proxima_=origem.proxima_;contexto_=origem.contexto_;aberta_=origem.aberta_;n_=origem.n_;
    }

    /**
     * Atende uma linha do protocolo.
     *
     * @param linha linha sem o '\n' (um '\r' final é ignorado)
     * @return std::string resposta (`argmax <id>` ou `fim`)
     * @throws std::runtime_error: linha fora do protocolo, posição fora da ordem da requisição (0 abre, cada passo
     *   segue o anterior), além do contexto, ou argmax fora do vocabulário
     */
    std::string atender(std::string linha) {
        if(!linha.empty() && linha.back()=='\r') linha.pop_back();
        if(linha=="fim") { aberta_=false; return "fim"; }
        std::vector<int64_t> tokens;
        int64_t posicao=-1;
        const bool blocoGrande = prefillGrande_ && linha.compare(0,6,"bloco ")==0;
        if(linha.compare(0,6,"bloco ")==0) {
            const uint32_t limite = blocoGrande ? prefillGrande_->capacidade() : b_.M;
            std::istringstream entrada(linha.substr(6));
            if(!(entrada>>posicao)) throw std::runtime_error("line outside the serve protocol: "+linha);
            for(;;) {
                entrada>>std::ws;
                if(entrada.eof()) break;
                int64_t token=-1;
                if(!(entrada>>token) || tokens.size()>=limite)
                    throw std::runtime_error("line outside the serve protocol: "+linha);
                tokens.push_back(token);
            }
        } else {
            const PedidoPasso p=ler_pedido(linha);
            if(b_.M!=1) throw std::runtime_error("passo requires the M1 shape");
            posicao=p.posicao;tokens.push_back(p.token);
        }
        validar_bloco(tokens,posicao,blocoGrande || (gdnMxfp4_ && prefillGrande_ != nullptr));
        if(!aberta_) abrir_requisicao();
        if (blocoGrande || (gdnMxfp4_ && prefillGrande_ != nullptr))
            return "argmax " + std::to_string(passo_prefill_grande(tokens, int32_t(posicao)));
        return "argmax "+std::to_string(passo(tokens,int32_t(posicao)));
    }

    /**
     * Ativa desvio de `passo` M1 para `prefillGrande_` quando GDN MXFP4 está ativo (evita `persistente.hsaco` W8A16).
     *
     * @param ativo verdadeiro quando o residente carregou GDN em MXFP4
     * @return void
     * @llmdoc No modo padrão (`false`) o caminho M1 permanece inalterado.
     */
    void configurar_gdn_mxfp4(bool ativo) noexcept { gdnMxfp4_ = ativo; }

    /**
     * Atende linhas até o fim da entrada, uma resposta por linha.
     *
     * @param entrada fluxo das linhas do orquestrador
     * @param saida protocolo (cada resposta é seguida de fflush)
     * @return Contagem passos e requisições
     * @throws std::runtime_error: os de atender ou falha de escrita na saída
     */
    Contagem rodar(std::istream& entrada,std::FILE* saida) {
        std::string linha;
        while(std::getline(entrada,linha)) {
            const std::string r=atender(linha);
            if(std::fprintf(saida,"%s\n",r.c_str())<0 || std::fflush(saida)) throw std::runtime_error("protocol output closed");
        }
        return n_;
    }

private:
    const std::vector<Ligacao>& ls_;
    ExecutorServe& ex_;
    ExecutorPrefillGrandeServe* prefillGrande_ = nullptr;
    BuffersServe b_;
    PaginasQSA qsa_;
    ControlesGDN gdn_;
    int32_t cap_, contexto_maximo_, proxima_=0;
    int64_t vocab_, eos_;
    std::array<int64_t,2> contexto_{};
    bool aberta_=false, tabelas_escritas_=false, gdnMxfp4_=false;
    Contagem n_;

    /**
     * Requisição nova: estados compartilhados do programa zerados, GDN em (0, 0, 0), contexto n-gram (EOS, EOS).
     *
     * @return void
     * @throws std::runtime_error: falha do executor
     */
    void abrir_requisicao() {
        for(const auto* e:b_.estados) ex_.zerar(e->buffer);
        gdn_.preparar(ls_,int32_t(b_.M),cap_);
        contexto_={eos_,eos_};
        aberta_=true;proxima_=0;++n_.requisicoes;
    }

    /**
     * Inicializa entradas constantes desta forma uma única vez, inclusive quando a requisição veio de outra forma.
     *
     * @return void
     * @throws std::runtime_error: falha de escrita do executor
     * @llmdoc Não toca nos estados compartilhados; B1 usa inícios [0,M] e contexto Engram [2].
     */
    void preparar_forma() {
        if(!tabelas_escritas_) {
            for(const auto* t:b_.tabelas) {
                const auto v=qsa_.tabela_programa(t->elementos,contexto_maximo_-1);
                ex_.escrever(t->buffer,v.data(),v.size()*4);
            }
            if(b_.engram_inicios) { const int32_t v[2]={0,int32_t(b_.M)}; ex_.escrever(b_.engram_inicios->buffer,v,8); }
            tabelas_escritas_=true;
        }
    }

    /**
     * Confere o bloco inteiro antes de qualquer mutação HOST ou GPU.
     *
     * @param tokens tokens de entrada
     * @param posicao primeira posição do bloco
     * @param externo usa a capacidade da rota grande explicitamente registrada
     * @return void
     * @throws std::runtime_error: forma, vocabulário, ordem ou teto de contexto inválido
     * @llmdoc A soma usa I64 antes do recorte em I32; nem erros na posição final podem abrir/zerar a requisição.
     */
    void validar_bloco(const std::vector<int64_t>& tokens,int64_t posicao,bool externo=false) const {
        if(tokens.empty() || (externo ? !prefillGrande_ || tokens.size()>prefillGrande_->capacidade() : tokens.size()!=b_.M))
            throw std::runtime_error("bloco with a size different from the reserved route");
        for(const auto token:tokens)
            if(token<0 || token>=vocab_ || token>INT32_MAX)
                throw std::runtime_error("token "+std::to_string(token)+" outside the vocabulary or I32");
        if(posicao<0 || posicao>=contexto_maximo_ || int64_t(tokens.size())>int64_t(contexto_maximo_)-posicao)
            throw std::runtime_error("bloco beyond the reserved context");
        if(!aberta_ && posicao!=0)
            throw std::runtime_error("new request must start at position 0, got "+std::to_string(posicao));
        if(aberta_ && posicao!=proxima_)
            throw std::runtime_error("position "+std::to_string(posicao)+" out of order: expected "+std::to_string(proxima_));
        if(externo) prefillGrande_->validar_forma(uint32_t(tokens.size()),posicao);
    }

    /**
     * Executa a rota externa com o mesmo estado lógico usado pelo decode.
     * @param tokens bloco real já admitido
     * @param posicao primeira posição absoluta
     * @return int32_t argmax da última posição
     * @throws std::runtime_error rota, publicação ou argmax inválidos
     * @llmdoc Tabelas e abertura usam os owners do laço. O resultado só permite
     *   o decode seguinte depois da publicação HOST e liberação do resíduo.
     *   A linha vai em uma ou mais chamadas (linhas_primeira_chamada: na rota M8B, a parte M8B e depois o resto), cada
     *   uma com a mesma publicação e liberação; a resposta é o argmax da última.
     */
    int32_t passo_prefill_grande(const std::vector<int64_t>& tokens,int32_t posicao) {
        if (!prefillGrande_) throw std::runtime_error("large prefill executor missing");
        preparar_forma();
        const auto paginas = qsa_.tabela_programa(uint64_t((contexto_maximo_ + 15) / 16), contexto_maximo_ - 1);
        const size_t primeira = prefillGrande_->linhas_primeira_chamada(uint32_t(tokens.size()));
        if (!primeira || primeira > tokens.size()) throw std::runtime_error("invalid large prefill line split");
        int32_t argmax = -1;
        for (size_t inicio = 0; inicio < tokens.size();) {
            const size_t fim = inicio ? tokens.size() : primeira;
            const std::vector<int64_t> parte(tokens.begin() + inicio, tokens.begin() + fim);
            const auto resultado = prefillGrande_->executar(n_.requisicoes - 1,parte,posicao + int32_t(inicio),gdn_,
                                                            paginas,contexto_,proxima_);
            if (resultado.argmax < 0 || resultado.argmax >= vocab_ || resultado.linhas != parte.size())
                throw std::runtime_error("large prefill result outside the contract");
            prefillGrande_->liberar_residuo();
            ex_.depois_prefill_externo(proxima_ - 1);
            argmax = resultado.argmax;
            inicio = fim;
        }
        ++n_.passos;
        return argmax;
    }

    /**
     * Um bloco M = 1/16/32/64 com a GPU parada antes e depois.
     *
     * @param tokens tokens de entrada já validados
     * @param posicao primeira posição do bloco
     * @return int32_t argmax da última posição
     * @throws std::runtime_error: falha do executor ou argmax final fora do vocabulário
     * @llmdoc GDN usa T=M e aceitos=M; o helper mantém a dobra modo 2 com p+3. O gancho recebe a posição final.
     */
    int32_t passo(const std::vector<int64_t>& tokens,int32_t posicao) {
        if(gdnMxfp4_) throw std::runtime_error("passo M1 W8A16 forbidden with gdn_mxfp4=sim (requires prefill_grande)");
        preparar_forma();
        std::vector<int32_t> comp(b_.M);
        for(uint32_t i=0;i<b_.M;++i) comp[i]=posicao+int32_t(i);
        if(b_.engram()) ex_.preparar_engram_bloco(tokens,contexto_);
        if(b_.engram_contexto) ex_.escrever(b_.engram_contexto->buffer,contexto_.data(),16);
        if(b_.token->tipo==4) {
            std::vector<int32_t> t(static_cast<size_t>(b_.token->elementos),0);
            for(uint32_t i=0;i<b_.M;++i) t[i]=int32_t(tokens[i]);
            ex_.escrever(b_.token->buffer,t.data(),t.size()*4);
        } else {
            std::vector<int64_t> t(static_cast<size_t>(b_.token->elementos),0);
            for(uint32_t i=0;i<b_.M;++i) t[i]=tokens[i];
            ex_.escrever(b_.token->buffer,t.data(),t.size()*8);
        }
        if(b_.token_i64) ex_.escrever(b_.token_i64->buffer,tokens.data(),tokens.size()*8);
        for(const auto* c:b_.comprimentos) ex_.escrever(c->buffer,comp.data(),comp.size()*4);
        gdn_.antes();
        for(const auto& c:gdn_.camadas) ex_.escrever(c.buffer,c.atual.data(),c.atual.size()*sizeof(ControleGDN));
        ex_.executar();
        std::vector<int32_t> ids(static_cast<size_t>(b_.argmax->elementos),-1);
        ex_.ler(b_.argmax->buffer,ids.data(),ids.size()*4);
        const int32_t id=ids.back();
        if(id<0 || id>=vocab_) throw std::runtime_error("argmax "+std::to_string(id)+" outside the vocabulary");
        ex_.depois_do_passo(comp.back());
        gdn_.depois(std::vector<int32_t>(gdn_.camadas.empty() ? 0 : gdn_.camadas[0].estado.size(),int32_t(b_.M)));
        for(const auto token:tokens) contexto_={contexto_[1],token};
        proxima_=posicao+int32_t(b_.M);++n_.passos;
        return id;
    }
};

/**
 * Memória HOST fixada do decode MTP em lote: origens das escritas e destinos das leituras enfileiradas.
 *
 * @llmdoc Vive em memória fixada (hipHostMalloc no host HIP) para as cópias da fila serem assíncronas de fato. Cada
 *   campo só é reescrito pelo HOST depois da conclusão do lote que o leu: os drafts reescrevem `draft_*` depois de
 *   concluído o lote anterior que os usou; `verify_*` só muda depois de concluído o lote dos drafts, que também
 *   cobre o re-draft adiado que lê `redraft_*` (o resíduo dele vem direto do hidden do verify na GPU). No
 *   relançamento por TIMEOUT, o refazer lê daqui as mesmas entradas do lançamento falho (inclusive
 *   `draft_saidas`/`draft_residuos` do draft anterior, concluído), que continuam intactas até a conclusão.
 *   ENTRADAS-VERIFY-ANTECIPADAS: as entradas do verify que não dependem das propostas (`verify_comprimentos`,
 *   `verify_contexto`, `verify_inicios`, `verify_controles_gdn`) podem ser gravadas no fim do passo anterior, depois de
 *   concluído o lote do verify que as leu; a partir daí só são lidas (cópias antecipadas, conferência e refazer) até
 *   a conclusão do lote do verify seguinte. Se os drafts antecipados forem descartados, a próxima regravação delas
 *   vem depois de uma cerca que cobre as cópias antecipadas (conclusão de um lote aberto depois delas ou a cerca do
 *   device do Engram síncrono).
 */
struct AreaFixadaDecodeMTP {
    static constexpr size_t LINHAS_VERIFY=4, MAXIMO_TOKEN=8;
    static constexpr size_t MAXIMO_CONTROLES_GDN=64;          ///< controles {ini, w, modo, p} do verify (camadas × B)
    int32_t draft_token=0;                                    ///< âncora do primeiro draft da cadeia
    int32_t draft_comprimentos[3]{};                          ///< slot KV de cada draft
    int32_t draft_saidas[3]{};                                ///< token proposto por cada draft (leitura)
    float draft_residuos[2*REDRAFT_LARGURA_HIDDEN]{};         ///< resíduo do 1º e do 2º draft (leitura; hidden do refazer)
    int32_t verify_token_i32[MAXIMO_TOKEN]{};                 ///< global.token_entrada I32 (M ou M + 1 elementos)
    int64_t verify_token_i64[MAXIMO_TOKEN]{};                 ///< global.token_entrada I64 (M ou M + 1 elementos)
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
    float verify_hidden[LINHAS_VERIFY*REDRAFT_LARGURA_HIDDEN]{};  ///< hidden das quatro linhas do verify (leitura; não lida com HIDDEN-NA-GPU)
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
     * Uma cerca e a auditoria do lote inteiro, com o TIMEOUT relançável devolvido em vez de lançado.
     * @return FalhaLoteMTP relancavel = false no lote concluído sem erro; true com o ordinal do lançamento a
     *   refazer quando o lote parou num TIMEOUT_FILA/TIMEOUT_RESIDENCIA relançável (latch rearmado, capturas válidas)
     * @throws std::runtime_error erro não relançável de qualquer lançamento do lote (latch), controle/visitas do último
     *   lançamento de cada captura ou cerca
     * @llmdoc Sempre fecha o lote, também em erro; na volta o dispositivo concluiu tudo o que foi enfileirado. A regra
     *   de relançamento é a do replay síncrono (relancamento_seguro); refazer cabe ao dono das entradas.
     */
    virtual FalhaLoteMTP concluir()=0;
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
    /** @return double intervalo GPU (hipEvent) do último lote concluído, em ms @llmdoc Medida, não estimativa. */
    virtual double ultimo_GPU_ms() const=0;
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
    std::map<uint32_t,std::unique_ptr<Alvo>> formas_prefill_;  ///< estados GPU compartilhados, entradas privadas
    ExecutorPrefillGrandeServe* prefillGrande_ = nullptr;
    std::map<uint32_t,ExecutorDraftPrefillMTP*> executoresDraftPrefill_;
    std::vector<uint32_t> formasLargasDraftPrefill_;  ///< formas acima de M8 registradas; vazio = só janelas M8
    LoteDraftPrefillMTP* loteDraftPrefill_ = nullptr;  ///< nulo: draft-prefill síncrono por microjanela (prova/perfil)
    ExecutorDraftPrefillBlocoMTP* draftBloco_ = nullptr;  ///< DRAFT-PREFILL-BLOCO; nulo: caminho de microjanelas
    /**
     * Draft-prefill de um bloco grande cujo argmax já foi devolvido e que roda logo depois da resposta publicada.
     * @llmdoc Só HOST: o plano, o endereço do resíduo HC alvo retido pela F2 e os instantes do registro. O resíduo
     *   continua cedido (liberar_residuo só depois do draft ou do estacionamento, que antes copia o resíduo) e
     *   anterior_ continua o hidden do bloco anterior até o draft consumi-lo ou o estacionamento guardá-lo; nenhuma
     *   operação de dispositivo acontece entre a resposta e concluir_draft_prefill_pendente ou
     *   estacionar_draft_prefill_pendente. Os planos são um por sub-bloco de 2048 da chamada (um só no bloco legado);
     *   os anteriores dos sub-blocos k ≥ 1 são lidos do resíduo antes de ele ser liberado.
     */
    struct DraftPrefillPendente {
        bool ativo=false;
        bool pularCabeca=false;      ///< verdadeiro quando o bloco é intermediário do prompt (cabeça omitida)
        PlanoDraftPrefillSubblocosMTP planos;
        uint64_t residuo=0;          ///< endereço GPU F32[tokens,10240] do resíduo HC alvo
        int32_t posicao=0;           ///< posição inicial do bloco
        size_t tokens=0;             ///< tokens do bloco
        std::chrono::steady_clock::time_point inicio{};    ///< antes do alvo (parede_ms do registro)
        std::chrono::steady_clock::time_point resposta{};  ///< argmax pronto, antes da resposta ao protocolo
    } draftPendente_;
    /**
     * Draft-prefill de um bloco intermediário do prompt, estacionado até a resposta do último bloco.
     * @llmdoc Só HOST: o plano, a cópia do resíduo HC alvo num banco próprio (a arena do prefill já foi liberada para
     *   o bloco seguinte), o hidden alvo do último token do bloco anterior (vazio em p0) e os instantes do registro.
     *   O draft-prefill só escreve o KV causal do draft, que o alvo dos blocos seguintes não lê; por isso ele pode
     *   correr depois deles, na mesma ordem causal entre si, com as mesmas entradas.
     */
    struct DraftPrefillEstacionado {
        PlanoDraftPrefillSubblocosMTP planos;  ///< um por sub-bloco, com os anteriores dos sub-blocos k ≥ 1 já lidos
        uint64_t residuo=0;          ///< banco GPU F32[tokens,10240] com a cópia do resíduo HC alvo
        std::vector<float> anterior; ///< hidden alvo do último token do bloco anterior; vazio em p0
        int32_t posicao=0;           ///< posição inicial do bloco
        size_t tokens=0;             ///< tokens do bloco
        double estacionamento_ms=0;  ///< parede da cópia do resíduo, do último hidden e da liberação da arena
        std::chrono::steady_clock::time_point inicio{};    ///< antes do alvo (parede_ms do registro)
        std::chrono::steady_clock::time_point resposta{};  ///< argmax pronto, antes da resposta ao protocolo
    };
    std::vector<DraftPrefillEstacionado> estacionados_;  ///< em ordem causal; banco i para o i-ésimo estacionado
    std::vector<uint64_t> residuosEstacionados_;          ///< bancos GPU reservados antes do Engram (vazio: desligado)
    uint64_t bytesResiduoEstacionado_=0;                  ///< capacidade de cada banco
    /// VAGA-SOZINHA (DIFF-8K-262K P2): falso faz estacionar_draft_prefill_pendente devolver false (o chamador conclui
    /// o draft antes da chamada seguinte, como sem banco). Verdadeiro por padrão; só o lote justaposto o muda.
    bool estacionamentoLiberado_=true;
    std::map<uint32_t,ExecutorRedraftMTP*> executoresRedraft_;
    LoteDecodeMTP* loteDecode_ = nullptr;  ///< nulo: decode síncrono por lançamento (cabeça externa, perfil amostrado)
    /** Um lançamento do lote do decode, com o que o HOST precisa para enfileirá-lo de novo com as mesmas entradas. */
    struct EtapaLote {
        enum class Tipo { DRAFT, DRAFTS_UNIDOS, DRAFTS_UNIDOS_REDRAFT, VERIFY, PUBLICACAO_VERIFY, PUBLICACAO, REDRAFT };
        Tipo tipo=Tipo::DRAFT;
        int32_t indice=0;      ///< DRAFT: posição na cadeia
        int32_t quantidade=0;  ///< DRAFT: drafts da cadeia; DRAFTS_UNIDOS: 3; DRAFTS_UNIDOS_REDRAFT e REDRAFT: linhas do re-draft; VERIFY: linhas do hidden lidas (4 ou 0)
        bool entradasAntecipadas=false;  ///< VERIFY: comprimentos, contexto, inícios e controles GDN já enfileirados no passo anterior
        bool publicarNoVerifyFundido=false;  ///< VERIFY: publicação PLE fundida no próprio grafo do verify (B1, δ = 0)
    };
    /**
     * Os três drafts do passo MTP num lançamento (programa draft-passo-m1x3: as passadas d1..d3 encadeadas no
     * dispositivo), registrado por escolha do host; ausente, cada draft é um lançamento do draft M1.
     * @llmdoc Mesmas tarefas e parâmetros das três execuções do draft M1 (recorte do mesmo decode-m1-draft), sobre os
     *   mesmos estados (KV do MTP e TRAB do MoE aliasados pelo host): a d2 lê o argmax e o resíduo da d1 no próprio
     *   programa em vez das cópias device→device entre lançamentos.
     */
    struct DraftsUnidos {
        const std::vector<Ligacao>& ls;
        ExecutorServe& ex;
        const Ligacao &entrada, &hidden;                    ///< argmax e resíduo do alvo (entradas da d1)
        std::array<const Ligacao*,3> comprimentos{}, saidas{};  ///< global.draft.dK.qsa.comprimentos e global.draft.dK
    };
    std::unique_ptr<DraftsUnidos> unidos_;  ///< nulo: um lançamento do draft M1 por draft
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
     * @llmdoc Consumido pelo lançamento juntado dos drafts seguintes (drafts_encadeados) ou, antes de qualquer outro
     *   uso do lote, enfileirado avulso (liberar_redraft_adiado), na mesma posição da fila em que ia antes.
     */
    int32_t redraftAdiado_=0;
    int32_t redraftFundidoPasso_=0;  ///< k do re-draft consumido pelos drafts deste passo (registro `redraft_fundido`)
    std::vector<EtapaLote> etapas_;  ///< lançamentos do lote aberto, um por mk_replay_enfileirar, na mesma ordem
    uint32_t relancamentos_passo_=0;  ///< relançamentos por TIMEOUT desde o início do passo MTP (registro)
    const Ligacao &entrada_d_, &hidden_d_, &saida_d_, &residuo_d_, &comprimento_d_;
    const Ligacao &tokens_, &bonus_;
    PaginasQSA qsa_;
    int32_t contexto_maximo_, cap_, proxima_=0;
    int64_t vocab_, eos_;
    bool aberta_=false, tabelas_=false;
    std::array<int64_t,2> contexto_{};
    std::vector<float> anterior_=std::vector<float>(LARGURA_HIDDEN);
    /**
     * HIDDEN-NA-GPU: linha do hidden do verify (a4_.hidden, na GPU) que é o hidden alvo da próxima âncora; −1 quando
     * não há linha pendente na GPU: com a requisição aberta, o anterior_ do HOST vale; depois do `fim`, que descarta
     * a linha sem lê-la, o anterior_ fica obsoleto e só volta a valer quando o abrir o zera ou uma retomada
     * (retomar_prefixo, retomar_prefixo_externo) o sobrescreve.
     * @llmdoc Ligam a linha o mtp_em_lote com drafts unidos (n − 1, no lugar da leitura das quatro linhas para o HOST)
     *   e o executar_passo_adaptativo_t8 (linha 0, onde o verify T = 8 copia a âncora seguinte). Leem a linha direto
     *   na GPU os drafts unidos do passo seguinte, o draft K = 7 do T = 8 neural e o slot da âncora do Prompt Lookup
     *   (gravar_slot_ancora_lookup); com −1 esses mesmos caminhos usam o anterior_, o que vale porque todos rodam
     *   numa linha `mtp`, que exige a requisição aberta. Qualquer outro consumidor do anterior_ chama antes
     *   materializar_anterior, que a lê da GPU com o lote fechado. O buffer só é reescrito pelo verify seguinte.
     */
    int32_t linhaAnteriorNaGPU_=-1;
    /**
     * Instante HOST (ns do steady_clock) logo depois do flush da última resposta publicada pelo rodar; 0 antes dela.
     * @llmdoc Só instrumentação (carimbos do condutor de texto entre o TTFT e o primeiro mtp); não muda o protocolo.
     */
    uint64_t instanteResposta_=0;
    uint64_t recusas_=0;  ///< respostas `recusado` publicadas pelo rodar (RecusaProtocolo do atender)
    /**
     * CABECA-PODADA-DRAFT (conjunto guiado pelo texto): refaz a cauda da cabeça podada dos drafts unidos com os IDs do
     * prompt da requisição; vazio quando o host não liga draft_selecao_texto.
     * @llmdoc Chamado uma vez por requisição, no primeiro mtp/forcar (antes de qualquer lançamento de drafts dela),
     *   com os tokens das linhas bloco/passo anteriores. No caminho rápido (draft_selecao_texto_rapida=sim, padrão) o
     *   host só enfileira a cópia no stream nulo e volta sem esperar; os drafts da requisição rodam depois dela, no
     *   mesmo stream nulo (lançamento enfileirado) ou depois da cerca do stream nulo (executar síncrono). Com
     *   draft_selecao_texto_rapida=nao ou draft_selecao_conferir=sim, espera a GPU e confere a cópia.
     */
    std::function<void(const std::vector<int32_t>&)> cabecaTexto_;
    std::vector<int32_t> promptTexto_;  ///< tokens do prompt da requisição aberta, até o primeiro mtp/forcar
    bool cabecaTextoPendente_=false;    ///< a cauda da requisição aberta ainda não foi refeita
    /**
     * Anota tokens do prompt para a cauda guiada e para o histórico do Prompt Lookup (Frente G).
     * @param tokens tokens validados da linha
     * @return void
     */
    void anotar_prompt(const std::vector<int64_t>& tokens) {
        if(cabecaTextoPendente_) for(const auto t:tokens) promptTexto_.push_back(int32_t(t));
        for(const auto t:tokens) historicoTokens_.push_back(int32_t(t));
    }
    /**
     * Refaz a cauda guiada no primeiro mtp/forcar da requisição.
     * @return void
     * @throws std::runtime_error os do callback do host (token fora do vocabulário, divergência na cópia, HIP)
     */
    void preparar_cabeca_texto() {
        if(!cabecaTextoPendente_) return;
        cabecaTextoPendente_=false;
        cabecaTexto_(promptTexto_);
    }
    /**
     * HIDDEN-NA-GPU: endereço GPU de onde os drafts unidos do lote aberto copiam o hidden da âncora; 0 quando ele vai
     * da memória fixada (area.draft_hidden).
     * @llmdoc Fixado por drafts_encadeados antes do enfileiramento e lido por enfileirar_etapa, inclusive no refazer
     *   de um TIMEOUT relançável dentro da conclusão do lote dos drafts; zerado depois dela.
     */
    uint64_t origemHiddenUnidos_=0;
    /**
     * DRAFTS-ANTECIPADOS: drafts unidos do passo seguinte já enfileirados (atrás do re-draft adiado) num lote fechado
     * e enviado à GPU antes da resposta.
     * @llmdoc Só o mtp_em_lote os liga (antecipar_drafts_seguintes) e só a linha `mtp` com a mesma âncora e posição os
     *   consome (concluir_drafts); qualquer outra conclusão do lote (concluir_lote_decode) os audita e descarta. Os
     *   slots do KV do draft que eles gravam são os que os drafts reais do mesmo comprimento regravam antes de ler.
     */
    struct DraftsAntecipados {
        bool ativos=false;
        int32_t ancora=0;        ///< âncora prevista (último id da resposta)
        int32_t posicao=0;       ///< posição prevista da âncora (proxima_ depois do passo)
        bool pendente=false;     ///< o lote já tinha re-draft ou publicação adiados antes dos drafts (registro)
        bool entradasVerify=false;  ///< ENTRADAS-VERIFY-ANTECIPADAS: as entradas do verify desta âncora já estão na fila
    } antecipados_;
    LacoServe::Contagem contagem_;
    double engram_ms_=0;  ///< parede do preparo do Engram do último executar_alvo (relógio do host)
    /**
     * Estado da abertura do bloco 1 na rota grande: a zeragem dos estados da requisição é adiada para depois da frente
     * da camada 0 do primeiro bloco; zeragemAdiadaPendente_ fica verdadeiro até ela executar.
     */
    bool zeragemAdiadaPendente_=false;
    /**
     * Zeragem limitada ao alcance (lote_zeragem=alcance), desligada por padrão: alcanceProximo_ é o alcance que o
     * `entrar` do lote declarou para a próxima abertura da vaga (definir_alcance_zeragem) e alcanceAberto_ o da
     * requisição aberta; 0 = zeragem de sempre (buffers inteiros) e nenhuma conferência de posição.
     * @llmdoc O abrir e o retomar_prefixo consomem alcanceProximo_ (volta a 0) e o fim da requisição zera
     *   alcanceAberto_. Com o alcance aberto, os caches da QSA do alvo e do draft são zerados só nas páginas
     *   [0, alcance/16) e todo passo confere que o maior índice que vai tocar fica abaixo do alcance.
     */
    uint32_t alcanceProximo_=0;
    uint32_t alcanceAberto_=0;
    /**
     * KVPREFIXO: estado HOST do prefixo guardado na posição G (fim de uma linha do prompt, múltiplo de 2048).
     * @llmdoc Junto com o banco do GuardaPrefixoServe, é tudo o que difere entre o estado vivo em G e o de uma troca
     *   nova que calculasse os mesmos G ids com a mesma partição: controles GDN do alvo M1 (o executor grande os usa e
     *   os demais alvos os copiam), contexto n-gram do Engram, hidden alvo da linha G − 1 (anterior do draft-prefill
     *   do primeiro sub-bloco seguinte) e os ids (cauda guiada da cabeça podada e conferência por hash). posicao 0 =
     *   nenhum prefixo válido.
     */
    /** Estado HOST do prefixo guardado [0, G) (público para compartilhamento na árvore Radix). */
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
    GuardaPrefixoServe* guardaPrefixo_=nullptr;  ///< nulo: reaproveitamento do prefixo desligado
    PoolPaginasQSAServe* poolPaginas_=nullptr;   ///< nulo: caches KV QSA privados por vaga (legado)
    uint32_t vagaPool_=0;                        ///< índice desta vaga no pool compartilhado
    /**
     * VISAO-PREFILL: entrada multimodal da requisição aberta (ou da que a primeira linha vai abrir).
     * @llmdoc publicadorMultimodal_ nulo = imagens desligadas nesta troca. multimodal_ vazio = texto puro (nenhum
     *   descritor nos executores). descritorMultimodal_ é o que os executores do prefill grande e do draft-prefill de
     *   bloco leem, vivo até limpar_multimodal (fim da requisição ou recusa da primeira linha).
     */
    PublicadorMultimodalServe* publicadorMultimodal_=nullptr;
    RequisicaoMultimodal multimodal_;
    prefill_grande::EntradaMultimodalPrefill descritorMultimodal_{};

    // Frente G: Prompt Lookup Drafting + Adaptive-K por confiança (B1 T = 8, 100% δ = 0), sempre ligados com adaptativoB1_.
    ExecutorAdaptativoB1Serve* adaptativoB1_=nullptr;
    // Proponente paralelo nativo DFlash2 (opcional via dflash2_pesos=<dir>, zero overhead quando nulo).
    ExecutorDFlash2Serve* dflash2B1_=nullptr;
    bool dflash2TapsEmLote_=false;
    bool dflash2JanelaDraftPrefill_=false;
    int32_t lookupMinNgram_=7;
    int32_t lookupMinNgramLote_=7;
    int32_t adaptativoStreakLimiar_=3;
    bool passoSolo_=false;
    uint32_t totalRequisicao_=0;
    uint32_t maximoRequisicao_=0;
    megakernel::amostragem::ConfigAmostragemReq amostragem_{};
    int32_t posicaoVerifyAtual_=0;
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
    uint64_t statLookupHits_=0;
    uint64_t statLookupAceitos_=0;
    uint64_t statAdaptT8Passos_=0;
    uint64_t statAdaptT8Tokens_=0;

    /**
     * Parede do HOST desde um instante.
     * @param t0 instante inicial (steady_clock)
     * @return double ms desde t0
     * @llmdoc Relógio de parede do host (steady_clock): tempo medido no Windows, nunca estimado.
     */
    static double ms_desde(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    }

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
     * Escreve as tabelas de páginas da QSA de um programa.
     * @param ls ligações do programa
     * @param ex executor do programa
     * @return void
     * @throws std::runtime_error escrita recusada pelo executor
     * @llmdoc Tabelas de páginas são inicializadas uma vez por captura e nunca reescritas após admissão.
     */
    void iniciar_tabelas(const std::vector<Ligacao>& ls,ExecutorServe& ex) {
        for(const auto& l:ls) if(termina_com(l.nome,".qsa.tabela")) {
            const auto t=qsa_.tabela_programa(l.elementos,contexto_maximo_-1);
            ex.escrever(l.buffer,t.data(),t.size()*sizeof(int32_t));
        }
    }
    /**
     * Zera um estado na abertura: inteiro ou, com o alcance, só as páginas que a requisição pode tocar.
     * @param ex executor do programa dono do estado
     * @param l ligação de categoria `estado`
     * @param alcance 0 = buffer inteiro; senão o alcance da requisição (calcular_alcance_zeragem)
     * @return void
     * @throws std::runtime_error: os de bytes_zeragem_alcance e do executor
     * @llmdoc Estado que não é cache da QSA vai inteiro também com o alcance (bytes_zeragem_alcance devolve 0).
     */
    void zerar_estado_abertura(ExecutorServe& ex,const Ligacao& l,uint32_t alcance) {
        // Com pool paginado compartilhado, k_cache/v_cache/compressed_key_cache são compartilhados entre todas as
        // vagas e com a árvore Radix: nunca zerá-los (os kernels QSA param estritamente em comprimentos/contagem).
        if(poolPaginas_ && (termina_com(l.nome,".k_cache") || termina_com(l.nome,".v_cache") ||
                            termina_com(l.nome,".compressed_key_cache")))
            return;
        const uint64_t bytes=alcance ? bytes_zeragem_alcance(l,alcance,uint32_t(contexto_maximo_)) : 0;
        if(bytes) ex.zerar_inicio(l.buffer,bytes);
        else ex.zerar(l.buffer);
    }
    /**
     * Enfileira a zeragem dos estados da requisição: alvo M1, verify M4 e draft, nessa ordem.
     * @param alcance 0 = buffers inteiros (o de sempre); senão o alcance da requisição (lote_zeragem=alcance)
     * @return void
     * @throws std::runtime_error: falha do executor ao zerar ou cache da QSA fora do leiaute
     * @llmdoc As mesmas cópias da origem zerada que abrir sempre fez, nos mesmos buffers e na mesma ordem; chamada por
     *   abrir ou, adiada, pelo executor grande na camada 0 do primeiro bloco (prefill_zeragem=apos_entrada_camada0).
     *   Com o alcance, só os caches da QSA encolhem para as páginas [0, alcance/16): as de cima, que podem guardar
     *   linhas de uma requisição anterior da vaga, não são lidas por nenhum corpo da QSA antes de regravadas (os
     *   leitores param no comprimento da linha, como o retomar_prefixo já pressupõe).
     */
    void zerar_estados_abertura(uint32_t alcance) {
        if(a1_.ex.possui_enderecos_dispositivo() && a4_.ex.possui_enderecos_dispositivo() &&
           ed_.possui_enderecos_dispositivo()) {
            std::map<uint64_t,uint64_t> vistos;
            const auto visitar=[&](ExecutorServe& ex,const Ligacao& e) {
                const uint64_t end=ex.endereco_dispositivo(e.buffer);
                auto it=vistos.find(end);
                if(it!=vistos.end()) {
                    if(it->second!=e.bytes)
                        throw std::runtime_error("state alias with a mismatched size: "+e.nome);
                    return;
                }
                vistos.emplace(end,e.bytes);
                zerar_estado_abertura(ex,e,alcance);
            };
            for(auto* a:{&a1_,&a4_}) for(const auto* e:a->b.estados) visitar(a->ex,*e);
            for(const auto& l:ld_) if(l.categoria=="estado") visitar(ed_,l);
            return;
        }
        for(auto* a:{&a1_,&a4_}) for(const auto* e:a->b.estados) zerar_estado_abertura(a->ex,*e,alcance);
        for(const auto& l:ld_) if(l.categoria=="estado") zerar_estado_abertura(ed_,l,alcance);
    }
    /**
     * Confere, com a zeragem limitada, que o maior índice que um passo vai tocar fica abaixo do alcance.
     * @param maiorPosicao maior posição que o passo grava ou lê nos caches da QSA
     * @param origem nome do passo, para a mensagem
     * @return void
     * @throws std::runtime_error índice no alcance ou acima dele (o servidor passou do total + máximo declarados)
     * @llmdoc Sem alcance aberto não faz nada. Só HOST, antes de qualquer lançamento do passo.
     */
    void conferir_alcance(int64_t maiorPosicao,const char* origem) const {
        if(alcanceAberto_ && maiorPosicao>=int64_t(alcanceAberto_))
            throw std::runtime_error(std::string(origem)+" touches position "+std::to_string(maiorPosicao)+
                                     ", outside the request's zeroed range ("+std::to_string(alcanceAberto_)+
                                     ", lote_zeragem=alcance)");
    }
    /**
     * Estado novo de requisição.
     *
     * @return void
     * @param adiarZeragem true só na rota grande com prefill_zeragem=apos_entrada_camada0: a zeragem dos estados vai
     *   ao executor grande (agendar_zeragem_abertura) em vez de ser enfileirada aqui
     * @throws std::runtime_error: falha do executor ao zerar, ao agendar ou ao publicar as tabelas
     * @llmdoc Caches quentes de pesos/Engram não são estados de sequência. Sem publicar_tabelas antes (modos sem
     *   captura antecipada), publica aqui, ainda antes de qualquer captura. Adiada, a zeragem enfileira as mesmas
     *   cópias, na mesma ordem, no mesmo fluxo nulo; só passa para depois da frente da camada 0, que não lê estados.
     *   Consome o alcance declarado no `entrar` (lote_zeragem=alcance) e o leva por valor para a zeragem adiada.
     */
    void abrir(bool adiarZeragem=false) {
        for(auto* a:{&a1_,&a4_}) a->gdn.preparar(a->ls,int32_t(a->b.M),cap_);
        for(auto& [m,a]:formas_prefill_) a->gdn.preparar(a->ls,int32_t(m),cap_);
        const uint32_t alcance=alcanceProximo_;
        if(poolPaginas_) poolPaginas_->preparar_vaga_fria(vagaPool_,alcance/uint32_t(QSA_TOKENS_PAGINA));
        alcanceProximo_=0;
        alcanceAberto_=alcance;
        if(alcance)
            std::fprintf(stderr,"zeroing_range request=%llu range=%u pages=%u contexto=%d%s\n",
                         (unsigned long long)contagem_.requisicoes,alcance,alcance/uint32_t(QSA_TOKENS_PAGINA),
                         contexto_maximo_,marca_sequencia_stderr());
        if(adiarZeragem) {
            zeragemAdiadaPendente_=true;
            prefillGrande_->agendar_zeragem_abertura([this,alcance] {
                zerar_estados_abertura(alcance);
                zeragemAdiadaPendente_=false;
            });
        } else zerar_estados_abertura(alcance);
        if(!tabelas_) publicar_tabelas();
        contexto_={eos_,eos_};proxima_=0;aberta_=true;++contagem_.requisicoes;
        std::fill(anterior_.begin(),anterior_.end(),0.0f);
        linhaAnteriorNaGPU_=-1;
        promptTexto_.clear();cabecaTextoPendente_=bool(cabecaTexto_);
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
     * @llmdoc Sem linha pendente na GPU não faz nada. Lê as linhas 0..linha do a4_.hidden (o mesmo buffer e os mesmos
     *   bytes que a leitura do verify em lote traria para area.verify_hidden) e copia a última para o anterior_.
     *   Chamado antes de todo consumidor do anterior_ no HOST: linha que não é `mtp` nem `fim` (depois de concluir o
     *   lote pendente; o `fim` descarta a linha sem lê-la), transição M1, prefill em bloco e draft-prefill.
     */
    void materializar_anterior() {
        if(linhaAnteriorNaGPU_<0) return;
        if(loteDecode_ && loteDecode_->aberto())
            throw std::runtime_error("anchor hidden on the GPU read with the decode batch open");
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
     * Confere um bloco do target contra a forma e o contexto e devolve os comprimentos da QSA.
     *
     * @param a forma alvo (M1, M4 ou prefill)
     * @param tokens tokens do bloco, M exato
     * @param posicao posição do primeiro token
     * @return std::vector<int32_t> comprimento de cada linha (posicao + j)
     * @throws std::runtime_error: forma/contexto ou token fora do vocabulário
     * @llmdoc Só HOST, antes de qualquer escrita; compartilhada pelos caminhos síncrono e em lote.
     */
    std::vector<int32_t> conferir_bloco_alvo(const Alvo& a,const std::vector<int64_t>& tokens,int32_t posicao) const {
        if(tokens.size()!=a.b.M || posicao<0 || int64_t(posicao)+a.b.M>contexto_maximo_)
            throw std::runtime_error("target block beyond the shape/context");
        for(auto t:tokens) validar_token(t);
        std::vector<int32_t> comprimentos(a.b.M);
        for(size_t j=0;j<tokens.size();++j) comprimentos[j]=posicao+int32_t(j);
        return comprimentos;
    }
    /**
     * Prepara o Engram do bloco (ids n-gram, nível quente e tabela do passo) e mede a parede.
     *
     * @param a forma alvo
     * @param tokens tokens do bloco
     * @param noFluxo false: síncrono (GPU parada); true: ENGRAM-FLUXO-DECODE, gravação enfileirada no stream do lote
     * @return void
     * @throws std::runtime_error: os de ExecutorServe::preparar_engram_bloco ou preparar_engram_bloco_no_fluxo
     * @llmdoc Síncrono (o resolver impõe a GPU parada) nos caminhos fora do lote. No verify em lote (noFluxo) roda com o
     *   lote dos drafts concluído e antes de abrir o do verify: nenhum leitor do nível quente está em voo (os drafts e
     *   as cópias antecipadas do verify não o leem) e o verify lança depois, no mesmo stream. A parede vai para
     *   engram_ms_ (relógio do HOST).
     */
    void preparar_engram_alvo(Alvo& a,const std::vector<int64_t>& tokens,bool noFluxo) {
        const auto t_engram=std::chrono::steady_clock::now();
        if(a.b.engram()) {
            if(noFluxo) a.ex.preparar_engram_bloco_no_fluxo(tokens,contexto_);
            else a.ex.preparar_engram_bloco(tokens,contexto_);
        }
        engram_ms_=ms_desde(t_engram);
    }
    /**
     * Executa o target com tokens e contexto reais.
     *
     * @param a forma alvo (M1, M4 ou prefill)
     * @param tokens tokens do bloco, M exato
     * @param posicao posição do primeiro token
     * @return std::vector<int32_t> argmax de cada linha
     * @throws std::runtime_error: forma/contexto, token fora do vocabulário ou falha do executor
     * @llmdoc Não avança estado lógico nem publica PLE. Os controles GDN vão por enfileirar_escrita: `a.gdn` não muda
     *   entre `antes()` e o retorno do `executar`, então os dados vivem até a cerca que conclui as cópias.
     */
    std::vector<int32_t> executar_alvo(Alvo& a,const std::vector<int64_t>& tokens,int32_t posicao) {
        const auto comprimentos=conferir_bloco_alvo(a,tokens,posicao);
        preparar_engram_alvo(a,tokens,false);
        if(a.b.engram_contexto) a.ex.escrever(a.b.engram_contexto->buffer,contexto_.data(),16);
        if(a.b.engram_inicios) {
            const int32_t inicios[2]={0,int32_t(a.b.M)};
            a.ex.escrever(a.b.engram_inicios->buffer,inicios,sizeof inicios);
        }
        if(a.b.token->tipo==4) {
            std::vector<int32_t> t(size_t(a.b.token->elementos),0);
            std::copy(tokens.begin(),tokens.end(),t.begin());
            a.ex.escrever(a.b.token->buffer,t.data(),t.size()*4);
        } else {
            auto t=tokens;t.resize(size_t(a.b.token->elementos),0);
            a.ex.escrever(a.b.token->buffer,t.data(),t.size()*8);
        }
        if(a.b.token_i64) a.ex.escrever(a.b.token_i64->buffer,tokens.data(),tokens.size()*8);
        for(const auto* c:a.b.comprimentos) a.ex.escrever(c->buffer,comprimentos.data(),comprimentos.size()*4);
        a.gdn.antes();
        for(const auto& c:a.gdn.camadas) a.ex.enfileirar_escrita(c.buffer,c.atual.data(),c.atual.size()*sizeof(ControleGDN));
        a.ex.executar();
        std::vector<int32_t> ids(size_t(a.b.argmax->elementos),-1);
        a.ex.ler(a.b.argmax->buffer,ids.data(),ids.size()*4);
        for(auto id:ids) validar_token(id);
        return ids;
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
     *   a falha secundária da conclusão não substitui a causa (como enfileirar_draft_prefill_mtp). Com drafts
     *   antecipados o lote já foi fechado: quem o conclui desliga antecipados_ antes (o refazer de um TIMEOUT passa por
     *   aqui num lote novo).
     */
    template<class Enfileirar>
    void enfileirar_no_lote(Enfileirar enfileirar) {
        if(antecipados_.ativos) throw std::runtime_error("enqueue into an already closed decode batch with early drafts");
        if(!loteDecode_->aberto()) loteDecode_->iniciar();
        try { enfileirar(); }
        catch(...) {
            etapas_.clear();
            try { (void)loteDecode_->concluir(); } catch(...) {}
            throw;
        }
    }
    /**
     * Nome de uma etapa do lote, para o registro do relançamento.
     * @param e etapa
     * @return const char* nome curto
     * @llmdoc Só texto de registro.
     */
    static const char* nome_etapa(const EtapaLote& e) {
        switch(e.tipo) {
            case EtapaLote::Tipo::DRAFT: return "draft";
            case EtapaLote::Tipo::DRAFTS_UNIDOS: return "drafts_unidos";
            case EtapaLote::Tipo::DRAFTS_UNIDOS_REDRAFT: return "drafts_unidos_redraft";
            case EtapaLote::Tipo::VERIFY: return "verify";
            case EtapaLote::Tipo::PUBLICACAO_VERIFY: return "publicacao_verify";
            case EtapaLote::Tipo::PUBLICACAO: return "publicacao";
            case EtapaLote::Tipo::REDRAFT: return "redraft";
        }
        throw std::runtime_error("unknown batch stage");
    }
    /**
     * Enfileira uma etapa (entradas, um lançamento e as leituras dela) no lote aberto e a registra em etapas_.
     *
     * @param e etapa
     * @param reinicio true quando a etapa abre um refazer: um draft que não é o primeiro da cadeia recebe token e
     *   hidden da memória fixada (saída e resíduo do draft anterior, concluído) em vez das cópias D2D
     * @return void
     * @throws std::runtime_error enfileiramento recusado pelo executor
     * @llmdoc Único caminho de enfileiramento do decode em lote, usado no primeiro envio e no refazer, para as
     *   entradas e a ordem serem as mesmas: draft (token, hidden, comprimento, programa, saída e resíduo), drafts
     *   unidos (token e hidden da âncora, os três comprimentos, programa, as três saídas; o refazer relança o programa
     *   inteiro com as mesmas entradas da memória fixada, e cada passada regrava os mesmos slots do KV; com
     *   origemHiddenUnidos_ o hidden vem da linha do verify na GPU, pelo kernel de entradas antes do programa, e o
     *   refazer copia a mesma linha, intacta até o verify seguinte), verify
     *   (contexto, inícios, comprimentos e controles GDN da memória fixada, salvo com entradasAntecipadas, quando já
     *   estão na fila desde o passo anterior; token e espelho I64 como escritas imediatas do kernel de entradas quando
     *   cabem nele, senão por cópia; programa, argmax, num_bonus, mtp.tokens e
     *   as `quantidade` linhas do hidden: 4, ou 0 com HIDDEN-NA-GPU), publicação (bônus fixado ou o do verify) e
     *   re-draft (forma exata; tokens e comprimentos da memória
     *   fixada, resíduo copiado na GPU das primeiras linhas do hidden do verify, que só o verify seguinte reescreve,
     *   depois na mesma fila), drafts unidos com re-draft (REDRAFT-FUNDIDO: token e comprimentos dos drafts como nos
     *   drafts unidos, tokens e comprimentos do re-draft nas escritas imediatas do kernel de entradas, sem cópia: o
     *   resíduo do re-draft e o hidden da âncora são bindings nas linhas do hidden do verify; programa, as três saídas;
     *   o refazer relança o programa inteiro, e o re-draft regrava os mesmos slots com as mesmas entradas). A origem
     *   HOST das cópias é a memória fixada, que só muda depois da conclusão do lote que a leu (AreaFixadaDecodeMTP).
     */
    void enfileirar_etapa(const EtapaLote& e,bool reinicio) {
        auto& area=loteDecode_->area();
        switch(e.tipo) {
            case EtapaLote::Tipo::DRAFT: {
                const int32_t j=e.indice;
                if(!j) {
                    ed_.enfileirar_escrita(entrada_d_.buffer,&area.draft_token,4);
                    ed_.enfileirar_escrita(hidden_d_.buffer,area.draft_hidden,LARGURA_HIDDEN*4);
                } else if(reinicio) {
                    ed_.enfileirar_escrita(entrada_d_.buffer,&area.draft_saidas[j-1],4);
                    ed_.enfileirar_escrita(hidden_d_.buffer,area.draft_residuos+size_t(j-1)*LARGURA_HIDDEN,LARGURA_HIDDEN*4);
                } else {
                    ed_.enfileirar_copia(entrada_d_.buffer,saida_d_.buffer,4);
                    ed_.enfileirar_copia(hidden_d_.buffer,residuo_d_.buffer,LARGURA_HIDDEN*4);
                }
                ed_.enfileirar_escrita(comprimento_d_.buffer,&area.draft_comprimentos[j],4);
                ed_.enfileirar_execucao();
                ed_.enfileirar_leitura(saida_d_.buffer,&area.draft_saidas[j],4);
                if(j+1<e.quantidade)
                    ed_.enfileirar_leitura(residuo_d_.buffer,area.draft_residuos+size_t(j)*LARGURA_HIDDEN,LARGURA_HIDDEN*4);
                break;
            }
            case EtapaLote::Tipo::DRAFTS_UNIDOS: {
                auto& u=*unidos_;
                u.ex.enfileirar_escrita(u.entrada.buffer,&area.draft_token,4);
                if(!origemHiddenUnidos_) u.ex.enfileirar_escrita(u.hidden.buffer,area.draft_hidden,LARGURA_HIDDEN*4);
                for(size_t j=0;j<3;++j) u.ex.enfileirar_escrita(u.comprimentos[j]->buffer,&area.draft_comprimentos[j],4);
                if(origemHiddenUnidos_) {
                    const EscritaImediataMTP ausentes[2]={};
                    u.ex.enfileirar_execucao_com_entradas(ausentes,{u.hidden.buffer,origemHiddenUnidos_,LARGURA_HIDDEN*4});
                } else u.ex.enfileirar_execucao();
                for(size_t j=0;j<3;++j) u.ex.enfileirar_leitura(u.saidas[j]->buffer,&area.draft_saidas[j],4);
                break;
            }
            case EtapaLote::Tipo::DRAFTS_UNIDOS_REDRAFT: {
                const uint32_t k=uint32_t(e.quantidade);
                (void)conferir_redraft_mtp(area.redraft_tokens,area.redraft_comprimentos,k,executoresRedraft_);
                auto& v=*unidosRedraft_.at(k);
                v.ex.enfileirar_escrita(v.entrada.buffer,&area.draft_token,4);
                for(size_t j=0;j<3;++j) v.ex.enfileirar_escrita(v.comprimentos[j]->buffer,&area.draft_comprimentos[j],4);
                const uint32_t bytes=k*uint32_t(sizeof(int32_t));
                const EscritaImediataMTP escritas[2]={{v.tokensRedraft.buffer,area.redraft_tokens,bytes},
                                                      {v.comprimentosRedraft.buffer,area.redraft_comprimentos,bytes}};
                v.ex.enfileirar_execucao_com_entradas(escritas,CopiaDispositivoMTP{});
                for(size_t j=0;j<3;++j) v.ex.enfileirar_leitura(v.saidas[j]->buffer,&area.draft_saidas[j],4);
                break;
            }
            case EtapaLote::Tipo::VERIFY: {
                Alvo& a=a4_;
                const size_t linhas=AreaFixadaDecodeMTP::LINHAS_VERIFY,elementos=size_t(a.b.token->elementos);
                if(!e.entradasAntecipadas) enfileirar_entradas_verify(a);
                const bool i32=a.b.token->tipo==4;
                const uint64_t bytesToken=elementos*(i32 ? 4 : 8);
                const void* origemToken=i32 ? static_cast<const void*>(area.verify_token_i32) :
                                              static_cast<const void*>(area.verify_token_i64);
                a.ex.definir_publicar_no_verify_proximo(e.publicarNoVerifyFundido);
                const auto paramAm=megakernel::amostragem::montar_param_amostragem(amostragem_,uint64_t(posicaoVerifyAtual_));
                a.ex.definir_amostragem_proximo(&paramAm,1u);
                if(token_verify_imediato(a)) {
                    // ENTRADAS-IMEDIATAS-VERIFY: token e espelho nos argumentos do kernel de entradas, antes do grafo.
                    EscritaImediataMTP escritas[2]={{a.b.token->buffer,origemToken,uint32_t(bytesToken)},{}};
                    if(a.b.token_i64) escritas[1]={a.b.token_i64->buffer,area.verify_espelho_i64,uint32_t(linhas*8)};
                    a.ex.enfileirar_execucao_com_entradas(escritas,CopiaDispositivoMTP{});
                } else {
                    a.ex.enfileirar_escrita(a.b.token->buffer,origemToken,bytesToken);
                    if(a.b.token_i64) a.ex.enfileirar_escrita(a.b.token_i64->buffer,area.verify_espelho_i64,linhas*8);
                    a.ex.enfileirar_execucao();
                }
                if(!a.ex.enfileirar_leitura_resumo_verify(area.verify_argmax)) {
                    a.ex.enfileirar_leitura(a.b.argmax->buffer,area.verify_argmax,linhas*4);
                    a.ex.enfileirar_leitura(bonus_.buffer,&area.verify_bonus,4);
                    a.ex.enfileirar_leitura(tokens_.buffer,area.verify_saidas,linhas*4);
                }
                if(e.quantidade)
                    a.ex.enfileirar_leitura(a.hidden.buffer,area.verify_hidden,size_t(e.quantidade)*LARGURA_HIDDEN*sizeof(float));
                break;
            }
            case EtapaLote::Tipo::PUBLICACAO_VERIFY: a4_.ex.enfileirar_publicacao_ple(nullptr);break;
            case EtapaLote::Tipo::PUBLICACAO: a4_.ex.enfileirar_publicacao_ple(&area.publicacao_bonus);break;
            case EtapaLote::Tipo::REDRAFT:
                enfileirar_redraft_mtp(area.redraft_tokens,area.redraft_comprimentos,
                                       a4_.ex.endereco_dispositivo(a4_.hidden.buffer),uint32_t(e.quantidade),
                                       executoresRedraft_);
                break;
        }
        etapas_.push_back(e);
    }
    /**
     * Conclui o lote aberto e, num TIMEOUT relançável, refaz a partir do lançamento falho até RELANCAMENTOS_LOTE_MAXIMOS.
     *
     * @param nome nome do lote no registro (`drafts`, `verify`, `pendente`)
     * @return void
     * @throws std::runtime_error erro não relançável, contagem de lançamentos divergente das etapas ou TIMEOUT que
     *   persiste depois de RELANCAMENTOS_LOTE_MAXIMOS relançamentos
     * @llmdoc Regra única dos lotes MTP (concluir_lote_com_relancamento, a mesma do draft-prefill): as etapas
     *   anteriores à falha concluíram e ficam; a falha e as seguintes são enfileiradas de novo num lote novo, na mesma
     *   ordem e com as mesmas entradas (enfileirar_etapa). O re-draft pendente do passo anterior é uma etapa como as
     *   outras, então volta antes dos drafts. etapas_ termina vazio em qualquer saída.
     */
    void concluir_lote(const char* nome) {
        try {
            concluir_lote_com_relancamento("of the MTP decode",nome,
                [&] { return loteDecode_->concluir(); },
                [&] { return etapas_.size(); },
                [&](uint32_t lancamento) { return nome_etapa(etapas_.at(lancamento)); },
                [&](uint32_t lancamento) {
                    const std::vector<EtapaLote> refazer(etapas_.begin()+lancamento,etapas_.end());
                    etapas_.clear();
                    ++relancamentos_passo_;
                    enfileirar_no_lote([&] {
                        bool reinicio=true;
                        for(const auto& e:refazer) { enfileirar_etapa(e,reinicio);reinicio=false; }
                    });
                });
        } catch(...) { etapas_.clear();throw; }
        etapas_.clear();
    }
    /**
     * REDRAFT-FUNDIDO: enfileira avulso, no lote do decode, o re-draft adiado que nenhum lançamento juntado consumiu.
     *
     * @return void
     * @throws std::runtime_error enfileiramento recusado (o lote é concluído antes de relançar, enfileirar_no_lote)
     * @llmdoc Sem re-draft adiado não faz nada. A etapa é a REDRAFT de antes (forma exata, mesmas entradas da memória
     *   fixada e das linhas do hidden do verify), na mesma posição da fila: antes de qualquer outra etapa que use o
     *   lote ou o KV do draft. Chamada no início de concluir_lote_decode (sem drafts antecipados) e dos drafts que não
     *   usam o programa juntado; o verificar_em_lote recusa re-draft adiado.
     */
    void liberar_redraft_adiado() {
        if(!redraftAdiado_) return;
        const int32_t k=redraftAdiado_;
        redraftAdiado_=0;
        enfileirar_no_lote([&] { enfileirar_etapa({EtapaLote::Tipo::REDRAFT,0,k},false); });
    }
    /**
     * Drafts encadeados no lote do decode: a saída (token e resíduo) do draft j vira a entrada do draft j+1 por cópia
     * device→device, com uma cerca e uma auditoria no fim.
     *
     * @param token token do primeiro draft (validado)
     * @param hidden hidden alvo F32[10240] do primeiro draft no HOST; nulo = HIDDEN-NA-GPU, a linha
     *   linhaAnteriorNaGPU_ do hidden do verify, copiada na GPU (só com os drafts unidos e quantidade 3)
     * @param comprimento slot KV do primeiro draft; o draft j usa comprimento + j
     * @param quantidade drafts na cadeia (1..3)
     * @return std::vector<int32_t> token proposto por cada draft, conferidos depois da cerca
     * @throws std::runtime_error token/comprimento fora do contrato, hidden nulo sem linha do verify na GPU ou sem os
     *   drafts unidos, enfileiramento recusado, erro de qualquer draft na conclusão (latch, controle ou visitas) ou
     *   proposta fora do vocabulário
     * @llmdoc HIDDEN-NA-GPU: com hidden nulo, o kernel de entradas do lançamento unido copia na fila de compute os
     *   mesmos 40 960 bytes que a leitura do verify levaria ao HOST e a escrita H2D traria de volta (as duas iam pela
     *   fila SDMA, cada troca de motor com uma espera da CPU dentro do runtime); a linha volta a valer no HOST só pelo
     *   materializar_anterior. Mesmo programa, mesmas entradas e mesma ordem do draft síncrono: token, hidden e comprimento, depois o
     *   lançamento; o token e o resíduo seguintes são os bits que o caminho síncrono levaria ao HOST e traria de
     *   volta. Se o lote já estava aberto (re-draft adiado do passo anterior), os drafts entram atrás dele na mesma
     *   fila. A conferência das propostas vem depois da cerca: um id inválido do draft j já foi consumido pelo draft
     *   j+1 no dispositivo, e a sessão encerra pela exceção. O resíduo dos drafts que têm sucessor também vai para a
     *   memória fixada: num TIMEOUT relançável do draft j, o refazer o recebe de lá (concluir_lote). Com os drafts
     *   unidos registrados (registrar_drafts_unidos) e quantidade 3, a cadeia é um lançamento só do draft-passo-m1x3:
     *   sem as cópias device→device, as escritas de comprimento e as leituras de resíduo entre drafts, e as tarefas da
     *   d2 que só dependem do resíduo da d1 (norma e fc do hidden) já podem correr durante a cabeça da d1.
     *   DRAFTS-ANTECIPADOS: é enfileirar_drafts seguido de concluir_drafts; o passo MTP em lote pode fazer as duas
     *   metades em linhas diferentes do protocolo (antecipar_drafts_seguintes e mtp_em_lote).
     *   REDRAFT-FUNDIDO: com re-draft adiado de k linhas, hidden nulo com a âncora na linha k do verify e o programa
     *   draft-passo-m1x3-r<k> registrado, o re-draft e os três drafts são um lançamento só (enfileirar_drafts); senão o
     *   re-draft adiado vai avulso antes dos drafts (liberar_redraft_adiado), como antes.
     */
    std::vector<int32_t> drafts_encadeados(int32_t token,const float* hidden,int32_t comprimento,int32_t quantidade) {
        const bool unidos=enfileirar_drafts(token,hidden,comprimento,quantidade);
        return concluir_drafts(comprimento,quantidade,unidos);
    }
    /**
     * Primeira metade de drafts_encadeados: entradas na memória fixada e os drafts no lote do decode, sem cerca.
     *
     * @param token token do primeiro draft (validado)
     * @param hidden hidden alvo F32[10240] no HOST; nulo = HIDDEN-NA-GPU (linha linhaAnteriorNaGPU_ do verify)
     * @param comprimento slot KV do primeiro draft; o draft j usa comprimento + j
     * @param quantidade drafts na cadeia (1..3)
     * @return bool a cadeia foi como um lançamento dos drafts unidos
     * @throws std::runtime_error token/comprimento fora do contrato, hidden nulo sem linha do verify na GPU ou sem os
     *   drafts unidos, ou enfileiramento recusado (o lote já foi concluído por enfileirar_no_lote)
     * @llmdoc origemHiddenUnidos_ fica valendo até concluir_drafts (ou outra conclusão do lote), porque o refazer de
     *   um TIMEOUT relançável dentro da conclusão a lê; em erro aqui ela volta a 0.
     */
    bool enfileirar_drafts(int32_t token,const float* hidden,int32_t comprimento,int32_t quantidade) {
        validar_token(token);
        if(quantidade<1 || quantidade>3 || comprimento<0 || int64_t(comprimento)+quantidade>contexto_maximo_)
            throw std::runtime_error("draft length outside the context");
        auto& area=loteDecode_->area();
        const bool unidos=unidos_ && quantidade==3;
        // REDRAFT-FUNDIDO: o re-draft adiado vai no mesmo lançamento quando a âncora é a linha k do hidden do verify.
        const int32_t fundido=(unidos && !hidden && redraftAdiado_>0 && redraftAdiado_==linhaAnteriorNaGPU_ &&
                               unidosRedraft_.count(uint32_t(redraftAdiado_))) ? redraftAdiado_ : 0;
        redraftFundidoPasso_=fundido;
        if(!fundido) liberar_redraft_adiado();
        area.draft_token=token;
        if(fundido) origemHiddenUnidos_=0;
        else if(hidden) {
            if(linhaAnteriorNaGPU_>=0) throw std::runtime_error("HOST anchor hidden with the verify line on the GPU pending");
            std::copy_n(hidden,LARGURA_HIDDEN,area.draft_hidden);
            origemHiddenUnidos_=0;
        } else {
            if(!unidos || linhaAnteriorNaGPU_<0)
                throw std::runtime_error("anchor hidden on the GPU without joined drafts or without a verify line");
            origemHiddenUnidos_=a4_.ex.endereco_dispositivo(a4_.hidden.buffer)+
                                uint64_t(linhaAnteriorNaGPU_)*LARGURA_HIDDEN*sizeof(float);
        }
        for(int32_t j=0;j<quantidade;++j) area.draft_comprimentos[j]=comprimento+j;
        try {
            if(fundido) redraftAdiado_=0;
            enfileirar_no_lote([&] {
                if(fundido) enfileirar_etapa({EtapaLote::Tipo::DRAFTS_UNIDOS_REDRAFT,0,fundido},false);
                else if(unidos) enfileirar_etapa({EtapaLote::Tipo::DRAFTS_UNIDOS,0,3},false);
                else for(int32_t j=0;j<quantidade;++j) enfileirar_etapa({EtapaLote::Tipo::DRAFT,j,quantidade},false);
            });
        } catch(...) { origemHiddenUnidos_=0;throw; }
        return unidos;
    }
    /**
     * Segunda metade de drafts_encadeados: conclui o lote com os drafts e confere as propostas.
     *
     * @param comprimento slot KV do primeiro draft (o mesmo do enfileirar_drafts)
     * @param quantidade drafts na cadeia (o mesmo do enfileirar_drafts)
     * @param unidos o retorno do enfileirar_drafts
     * @return std::vector<int32_t> token proposto por cada draft, conferidos depois da cerca
     * @throws std::runtime_error erro de qualquer draft na conclusão (latch, controle ou visitas) ou proposta fora do
     *   vocabulário
     * @llmdoc Serve igual ao lote ainda aberto e ao lote já fechado por antecipar_drafts_seguintes (aí a conclusão só
     *   espera e audita). origemHiddenUnidos_ volta a 0 depois da conclusão, também em erro. REDRAFT-FUNDIDO: o
     *   executor do passo é o do programa juntado quando o enfileirar_drafts correspondente fundiu o re-draft
     *   (redraftFundidoPasso_, que só o enfileirar_drafts seguinte troca).
     */
    std::vector<int32_t> concluir_drafts(int32_t comprimento,int32_t quantidade,bool unidos) {
        auto& area=loteDecode_->area();
        try { concluir_lote("drafts"); }
        catch(...) { origemHiddenUnidos_=0;throw; }
        origemHiddenUnidos_=0;
        std::vector<int32_t> ids(area.draft_saidas,area.draft_saidas+quantidade);
        for(const auto id:ids) validar_token(id);
        const int32_t fundido=redraftFundidoPasso_;
        (fundido ? unidosRedraft_.at(uint32_t(fundido))->ex : unidos ? unidos_->ex : ed_).depois_do_passo(comprimento+quantidade-1);
        return ids;
    }
    /**
     * Um forward do draft: token e hidden externos, slot KV explícito, saída conferida.
     *
     * @param token token de entrada
     * @param hidden hidden alvo F32[10240]
     * @param comprimento slot KV
     * @param residuo destino do resíduo F32[10240] lido do dispositivo, ou nulo
     * @return int32_t token proposto
     * @throws std::runtime_error: token/comprimento fora do contrato, falha do executor ou resíduo pedido no lote
     * @llmdoc Com o lote do decode registrado, vai pela cadeia de um draft (mesma fila e mesmo stream do grafo do
     *   draft no passo MTP); o resíduo só volta ao HOST no caminho síncrono.
     */
    int32_t draft(int32_t token,const float* hidden,int32_t comprimento,std::vector<float>* residuo=nullptr) {
        if(loteDecode_) {
            if(residuo) throw std::runtime_error("batched draft does not return a residual to the HOST");
            return drafts_encadeados(token,hidden,comprimento,1)[0];
        }
        validar_token(token);
        if(comprimento<0 || comprimento>=contexto_maximo_) throw std::runtime_error("draft length outside the context");
        ed_.escrever(entrada_d_.buffer,&token,4);
        ed_.escrever(hidden_d_.buffer,hidden,LARGURA_HIDDEN*4);
        ed_.escrever(comprimento_d_.buffer,&comprimento,4);
        ed_.executar();
        int32_t id=-1;ed_.ler(saida_d_.buffer,&id,4);validar_token(id);
        if(residuo) { residuo->resize(LARGURA_HIDDEN);ed_.ler(residuo_d_.buffer,residuo->data(),LARGURA_HIDDEN*4); }
        ed_.depois_do_passo(comprimento);
        return id;
    }
    /**
     * Avança o estado lógico HOST (GDN, janela n-gram, posição) em n tokens.
     * @param a forma cujo controle GDN avança
     * @param tokens tokens do bloco (os n primeiros são consumidos)
     * @param n tokens comprometidos
     * @return void
     * @llmdoc Publica a janela n-gram e o estado lógico somente depois de o device concluir sem erro.
     */
    void avancar(Alvo& a,const std::vector<int64_t>& tokens,int32_t n) {
        a.gdn.depois(std::vector<int32_t>(a.gdn.camadas.empty()?0:a.gdn.camadas[0].estado.size(),n));
        for(int32_t j=0;j<n;++j) contexto_={contexto_[1],tokens[size_t(j)]};
        proxima_+=n;contagem_.passos+=uint64_t(n);
    }
    /**
     * Um passo M1 (prefill M1 ou transição M1 do decode).
     *
     * @param token token da posição
     * @param posicao posição na requisição
     * @return int32_t argmax do target
     * @throws std::runtime_error: token/posição fora do contrato (inclusive fora do alcance zerado, com
     *   lote_zeragem=alcance), lote pendente com erro ou falha do executor
     * @llmdoc Preserva o hidden alvo anterior para publicar a linha correspondente do draft. Conclui antes o lote
     *   pendente do decode (re-draft adiado): o replay síncrono do target exige a sessão sem lote aberto; depois traz
     *   para o HOST o hidden da âncora que tenha ficado na GPU (materializar_anterior, transição M1 no meio do MTP).
     */
    int32_t passo(int32_t token,int32_t posicao) {
        concluir_lote_decode();
        if(passo_pelo_prefill_grande()) {
            validar_token(token);
            if(posicao>=contexto_maximo_) throw std::runtime_error("passo beyond the context");
            conferir_alcance(posicao,"passo M1");
            const int32_t id=bloco_prefill_grande({int64_t(token)},posicao);
            concluir_draft_prefill_pendente();
            return id;
        }
        if(gdnMxfp4_) {
            throw std::runtime_error("passo M1 W8A16 forbidden with gdn_mxfp4=sim without prefill_grande");
        }
        materializar_anterior();
        validar_token(token);
        if(posicao>=contexto_maximo_) throw std::runtime_error("passo beyond the context");
        conferir_alcance(posicao,"passo M1");
        if(posicao>0) (void)draft(token,anterior_.data(),posicao-1);
        const auto ids=executar_alvo(a1_,{token},posicao);
        a1_.ex.ler(a1_.hidden.buffer,anterior_.data(),LARGURA_HIDDEN*4);
        a1_.ex.depois_do_passo(posicao);avancar(a1_,{token},1);sincronizar_gdn(a4_,a1_);
        if(dflash2B1_) dflash2B1_->notificar_lacuna_contexto(proxima_);
        return ids[0];
    }
    /**
     * Consome um bloco de prompt mantendo o KV causal do draft sobre hiddens verdadeiros do alvo.
     *
     * @param a forma de prefill registrada, com estados compartilhados
     * @param tokens ids validados do bloco
     * @param posicao posição inicial do bloco
     * @return int32_t argmax da última linha
     * @throws std::runtime_error falha no target, no transporte de hidden ou no draft
     * @llmdoc O target roda uma vez. O draft continua M1: a posição p usa hidden alvo p-1, inclusive na fronteira
     *   entre blocos. Não muda a aritmética do draft nem implementa re-draft M=n; só transporta bits do device.
     */
    int32_t bloco_prefill(Alvo& a,const std::vector<int64_t>& tokens,int32_t posicao) {
        materializar_anterior();
        sincronizar_gdn(a,a1_);
        const auto ids=executar_alvo(a,tokens,posicao);
        std::vector<float> h(tokens.size()*LARGURA_HIDDEN);
        a.ex.ler(a.hidden.buffer,h.data(),h.size()*sizeof(float));
        for(size_t j=0;j<tokens.size();++j) {
            const int32_t p=posicao+int32_t(j);
            if(p>0) (void)draft(int32_t(tokens[j]),j ? h.data()+(j-1)*LARGURA_HIDDEN : anterior_.data(),p-1);
        }
        std::copy_n(h.data()+(tokens.size()-1)*LARGURA_HIDDEN,LARGURA_HIDDEN,anterior_.begin());
        a.ex.depois_do_passo(posicao+int32_t(tokens.size())-1);
        avancar(a,tokens,int32_t(tokens.size()));
        sincronizar_gdn(a1_,a);sincronizar_gdn(a4_,a);
        return ids.back();
    }
    /**
     * Consome alvo grande uma vez e deixa o draft-prefill do bloco pendente para depois da resposta.
     * @param tokens ids reais já conferidos
     * @param posicao posição inicial comprometida
     * @param pularCabeca verdadeiro nos blocos intermediários do prompt (omite finalHC + lm_head e devolve -1 se a cabeça foi pulada)
     * @return int32_t greedy da última posição target, ou -1 quando `pularCabeca` omitiu a cabeça
     * @throws std::runtime_error alvo ou resíduo fora do contrato, ou draft-prefill anterior ainda pendente
     * @llmdoc O argmax do alvo não depende do draft: o draft-prefill (KV causal do draft, consumido só pelo
     *   primeiro passo MTP) vai para concluir_draft_prefill_pendente, que o rodar chama logo depois de publicar a
     *   resposta e o atender chama antes de qualquer outra linha. Nenhuma operação de dispositivo acontece entre os
     *   dois, então a sequência de cópias, lançamentos e leituras é a mesma de antes; só a resposta sai antes. No
     *   último bloco do prompt isso tira o draft-prefill do TTFT (o condutor recebe o primeiro token sem esperar o
     *   KV do draft); nos intermediários, o atender da linha seguinte o estaciona. O resíduo continua reservado até
     *   o draft terminar ou ser copiado pelo estacionamento. O plano junta as janelas M8 cheias nas formas largas
     *   registradas (planejar_draft_prefill_mtp), com os mesmos bits do KV do draft.
     *   A linha vai em uma ou mais chamadas do alvo (linhas_primeira_chamada: na rota M8B, a parte M8B e depois o
     *   resto legado). Antes de cada chamada seguinte, o draft pendente da anterior é estacionado ou, sem banco,
     *   concluído, porque a chamada seguinte reusa a arena. O plano do draft de cada chamada tem um plano por
     *   sub-bloco de 2048 (planejar_draft_prefill_subblocos_mtp); a resposta é o argmax da última chamada.
     */
    int32_t bloco_prefill_grande(const std::vector<int64_t>& tokens,int32_t posicao,bool pularCabeca=false) {
        if (!prefillGrande_) throw std::runtime_error("large MTP route not registered");
        if (draftPendente_.ativo) throw std::runtime_error("large MTP block with a previous draft-prefill pending");
        const size_t primeira = prefillGrande_->linhas_primeira_chamada(uint32_t(tokens.size()));
        if (!primeira || primeira > tokens.size()) throw std::runtime_error("invalid large MTP prefill line split");
        const auto paginas = poolPaginas_
            ? poolPaginas_->tabela_vaga(vagaPool_)
            : qsa_.tabela_programa(uint64_t((contexto_maximo_ + 15) / 16),contexto_maximo_ - 1);
        int32_t argmax = -1;
        for (size_t inicioParte = 0; inicioParte < tokens.size();) {
            const size_t fimParte = inicioParte ? tokens.size() : primeira;
            const bool pularCabecaParte = pularCabeca || (fimParte < tokens.size());
            if (inicioParte && !estacionar_draft_prefill_pendente()) concluir_draft_prefill_pendente();
            const std::vector<int64_t> parte(tokens.begin() + inicioParte, tokens.begin() + fimParte);
            const int32_t posicaoParte = posicao + int32_t(inicioParte);
            auto planos = planejar_draft_prefill_subblocos_mtp(parte,posicaoParte,contexto_maximo_,vocab_,
                                                               formasLargasDraftPrefill_);
            const auto inicio = std::chrono::steady_clock::now();
            if (dflash2B1_) dflash2B1_->descarregar_taps_pendentes();
            const auto resultado = prefillGrande_->executar(contagem_.requisicoes - 1,parte,posicaoParte,
                a1_.gdn,paginas,contexto_,proxima_,pularCabecaParte);
            if (resultado.linhas != parte.size() || !resultado.residuoHC)
                throw std::runtime_error("large MTP prefill residual outside the contract");
            if (pularCabecaParte) {
                if (resultado.argmax != -1) validar_token(resultado.argmax);
            } else {
                validar_token(resultado.argmax);
            }
            if (dflash2B1_) {
                const int32_t tailLen = std::min<int32_t>(int32_t(parte.size()), 2048);
                const int32_t posTail = posicaoParte + int32_t(parte.size()) - tailLen;
                dflash2B1_->injetar_contexto_prefill(posTail, tailLen);
            }
            draftPendente_.planos = std::move(planos);
            draftPendente_.residuo = resultado.residuoHC;
            draftPendente_.posicao = posicaoParte;
            draftPendente_.tokens = parte.size();
            draftPendente_.pularCabeca = pularCabecaParte;
            draftPendente_.inicio = inicio;
            draftPendente_.resposta = std::chrono::steady_clock::now();
            draftPendente_.ativo = true;
            argmax = resultado.argmax;
            inicioParte = fimParte;
        }
        if (!pularCabeca) validar_token(argmax);
        return argmax;
    }

    /**
     * Escolhe o primeiro sub-bloco `k_ini` da janela final do `draft_prefill_bloco` em prompts de chamada única desde
     * `posicao == 0` (`!pularCabeca`) quando DFlash2 está ativo em `B=1` com draft M16 dedicado.
     * @param planos planos por sub-bloco de 2048 da chamada atual
     * @param posicao posição inicial da chamada (`0` em prompt frio de chamada única)
     * @param totalTokens total de tokens da chamada
     * @param pularCabeca verdadeiro quando a chamada é um bloco intermediário do prompt
     * @return size_t índice do primeiro sub-bloco a executar (`0` preserva todos os sub-blocos)
     * @llmdoc Ativa exclusivamente quando `posicao == 0 && !pularCabeca` (bloco único e final do prompt, independente
     *   de `lote_estacionamento_sozinha` / `estacionados`, sem abrir buracos no meio de prompts multi-bloco nem omitir
     *   o slot `posicao - 1` em retomadas `posicao > 0`). Os sub-blocos `k >= k_ini` (`ini = linhasIniciais[k_ini]`,
     *   múltiplo de 2048) gravam os slots `[ini - 1, totalTokens - 2]`, e logo **após** `enfileirar_bloco` as páginas
     *   `[0, ini / 16)` (slots `[0, ini - 1]`, inclusive o grupo de fronteira `[ini - 4 .. ini - 1]` cujo 4º slot foi
     *   tocado pela linha 0 de `k_ini`) recebem a sentinela NaN quieto `0x7fc07fc0u` (mapeada em `-INFINITY` por
     *   `draft_qsa_pontuar_lote_m16`). Isso preserva slots `[ini, totalTokens - 2]` íntegros no fim do prefill
     *   (`>= 511` grupos completos no prefill, que completam `>= 512 = GRUPOS_ORCAMENTO` grupos limpos logo após
     *   `draft_qsa_preparar` gravar o slot `totalTokens - 1` no 1º passo de decode).
     */
    size_t subbloco_inicial_janela_final_draft(const PlanoDraftPrefillSubblocosMTP& planos, int32_t posicao,
                                               size_t totalTokens, bool pularCabeca) const noexcept {
        if (pularCabeca || posicao != 0 || !dflash2JanelaDraftPrefill_ || !dflash2B1_ || !draftBloco_ ||
            !multimodal_.vazia())
            return 0;
        size_t k_ini = 0;
        for (size_t k = 1; k < planos.linhasIniciais.size(); ++k) {
            const size_t ini = size_t(planos.linhasIniciais[k]);
            if (totalTokens >= ini + LINHAS_SUBBLOCO_DRAFT_PREFILL && (ini % 16u) == 0u)
                k_ini = k;
        }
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
        auto& planos = draftPendente_.planos;
        planos.anteriores.assign(planos.planos.size() - 1, std::vector<float>(LARGURA_HIDDEN));
        const size_t kMin = std::max<size_t>(1, kInicio);
        for (size_t k = kMin; k < planos.planos.size(); ++k)
            prefillGrande_->ler_linha_hidden(planos.linhasIniciais[k] - 1, planos.anteriores[k - 1].data(), LARGURA_HIDDEN);
    }
    /**
     * Executa o draft-prefill pendente do último bloco grande e fecha o bloco (último hidden, resíduo, GDN, contagem).
     * @return void
     * @throws std::runtime_error forma draft, enfileiramento, conclusão do lote (erro não relançável ou TIMEOUT
     *   persistente), leitura do último hidden ou liberação do resíduo recusados
     * @llmdoc DRAFT-PREFILL-UNIDO: no caminho em lote fora da prova, estacionados e pendente vão num lote só
     *   (concluir_drafts_unidos), com a mesma ordem e o mesmo fechamento. Fora dele, como antes:
     *   primeiro roda os draft-prefill estacionados (concluir_drafts_estacionados), na ordem dos blocos;
     *   depois o pendente, com o mesmo corpo e a mesma ordem que antes vinham no fim do bloco_prefill_grande: draft
     *   (prova, lote ou síncrono) com anterior_ = hidden do bloco anterior, depois ler_ultimo_hidden, liberar_residuo,
     *   depois_prefill_externo, sincronizar_gdn e contagem. Sem pendente, não faz mais nada. O pendente é desligado antes
     *   do draft: uma falha encerra o processo (protocolo estrito) sem segunda tentativa sobre caches parcialmente
     *   escritos. A linha `mtp prefill_grande` agora sai aqui: parede_ms continua do início do alvo ao fim do draft;
     *   resposta_ate_draft_ms é a parede entre o argmax pronto e o início do draft (a publicação da resposta);
     *   draft_envio_ms e draft_conclusao_ms (só no lote) separam o enfileiramento das microjanelas da cerca/auditoria.
     *   draft_GPU_ms é o hipEvent do lote como antes, sem garantia de cercar os lançamentos (ver mk395_host.cpp,
     *   conferir_zeragem: o evento do stream nulo não cerca a cópia).
     *   DRAFT-PREFILL-BLOCO: com o caminho de bloco registrado (o registro já recusa a prova), estacionados e pendente
     *   vão pelo mesmo concluir_drafts_unidos, que troca só o executor.
     */
    void concluir_draft_prefill_pendente() {
        if ((loteDraftPrefill_ || draftBloco_) &&
            (!estacionados_.empty() || draftPendente_.ativo)) {
            concluir_drafts_unidos();
            return;
        }
        concluir_drafts_estacionados();
        if (!draftPendente_.ativo) return;
        materializar_anterior();
        ler_anteriores_subblocos_pendente();
        draftPendente_.ativo = false;
        const auto& planos = draftPendente_.planos;
        const int32_t posicao = draftPendente_.posicao;
        const auto inicioDraft = std::chrono::steady_clock::now();
        const double respostaAteDraft =
            std::chrono::duration<double,std::milli>(inicioDraft - draftPendente_.resposta).count();
        const float* anterior = posicao ? anterior_.data() : nullptr;
        const TemposDraftPrefillMTP tempos = rodar_draft_prefill(planos,draftPendente_.residuo,anterior);
        const double draftParede = ms_desde(inicioDraft);
        const bool emLote = loteDraftPrefill_;
        prefillGrande_->ler_ultimo_hidden(anterior_.data(),LARGURA_HIDDEN);
        prefillGrande_->liberar_residuo();
        a1_.ex.depois_prefill_externo(proxima_ - 1);
        sincronizar_gdn(a4_,a1_);
        contagem_.passos += draftPendente_.tokens;
        registrar_draft_prefill(posicao,draftPendente_.tokens,planos.janelas(),draftPendente_.inicio,emLote,
                                "apos_resposta",respostaAteDraft,draftParede,0.0,tempos);
    }

    /**
     * DRAFT-PREFILL-UNIDO: roda os estacionados e o pendente num único lote, na ordem causal, e fecha o pendente.
     * @return void
     * @throws std::runtime_error os de enfileirar_drafts_prefill_unidos_mtp, leitura do último hidden ou liberação do
     *   resíduo recusadas
     * @llmdoc Só no caminho em lote fora da prova. Mesmos planos, resíduos, anteriores e ordem que
     *   concluir_drafts_estacionados seguido do draft do pendente; entre aqueles lotes não havia operação de
     *   dispositivo, então juntar tira só as cercas, auditorias e aberturas intermediárias. O materializar_anterior
     *   do pendente vem antes do lote: ele lê o hidden do alvo (a4_), que nenhum draft-prefill escreve. Depois da
     *   cerca única, o mesmo fechamento do pendente de antes (ler_ultimo_hidden, liberar_residuo,
     *   depois_prefill_externo, sincronizar_gdn, contagem). Lista e pendente são esvaziados antes do lote (protocolo
     *   estrito, sem segunda tentativa). Linhas `mtp prefill_grande` com draft=unido, uma por bloco: parede, envio,
     *   conclusão e relançamentos do lote único vão só na última; draft_GPU_ms é o do lote único em todas.
     *   DRAFT-PREFILL-BLOCO: com draftBloco_ registrado, os mesmos sub-blocos (plano, resíduo e anterior de cada um)
     *   vão a ExecutorDraftPrefillBlocoMTP::executar em vez do lote de microjanelas, e as linhas saem com
     *   draft_modo=bloco draft=bloco; o resto (ordem, esvaziamento e fechamento) é o mesmo.
     */
    void concluir_drafts_unidos() {
        std::vector<DraftPrefillEstacionado> estacionados;
        estacionados.swap(estacionados_);
        const bool pendente = draftPendente_.ativo;
        size_t kIniPendente = 0;
        if (pendente) {
            kIniPendente = subbloco_inicial_janela_final_draft(draftPendente_.planos, draftPendente_.posicao,
                                                               draftPendente_.tokens, draftPendente_.pularCabeca);
            if (kIniPendente == 0) materializar_anterior();
            ler_anteriores_subblocos_pendente(kIniPendente);
            draftPendente_.ativo = false;
        }
        const auto inicioDraft = std::chrono::steady_clock::now();
        std::vector<BlocoDraftPrefillUnidoMTP> blocos;
        for (const auto& estacionado : estacionados)
            anexar_subblocos_draft_prefill(blocos,estacionado.planos,estacionado.residuo,
                                           estacionado.posicao ? estacionado.anterior.data() : nullptr);
        uint32_t pagOmitIni = 0;
        uint32_t pagOmitFim = 0;
        if (pendente) {
            if (kIniPendente > 0) {
                const auto& pl = draftPendente_.planos;
                pagOmitIni = 0u;
                pagOmitFim = uint32_t(pl.linhasIniciais[kIniPendente] / 16u);
                const uint64_t bytesLinha = uint64_t(REDRAFT_LARGURA_HIDDEN) * sizeof(float);
                for (size_t k = kIniPendente; k < pl.planos.size(); ++k) {
                    blocos.push_back({&pl.planos[k],
                                      draftPendente_.residuo + uint64_t(pl.linhasIniciais[k]) * bytesLinha,
                                      pl.anteriores[k - 1].data()});
                }
            } else {
                anexar_subblocos_draft_prefill(blocos,draftPendente_.planos,draftPendente_.residuo,
                                               draftPendente_.posicao ? anterior_.data() : nullptr);
            }
        }
        const size_t entradas = estacionados.size() + (pendente ? 1 : 0);  ///< linhas `mtp prefill_grande` do lote
        const auto tempos = draftBloco_ ? draftBloco_->executar(blocos, pagOmitIni, pagOmitFim)
                          : enfileirar_drafts_prefill_unidos_mtp(blocos,executoresDraftPrefill_,*loteDraftPrefill_);
        const double draftParede = ms_desde(inicioDraft);
        const TemposDraftPrefillMTP semTempos;
        /**
         * Linha de um bloco do lote único.
         * @param indice posição do bloco no lote
         * @param posicao posição inicial do bloco
         * @param tokens tokens do bloco
         * @param microjanelas janelas do plano
         * @param inicio instante antes do alvo
         * @param resposta argmax pronto do bloco
         * @param estacionamento parede do estacionamento
         * @return void
         * @llmdoc Os totais do lote só na última linha.
         */
        const auto registrar = [&](size_t indice,int32_t posicao,size_t tokens,size_t microjanelas,
                                   std::chrono::steady_clock::time_point inicio,
                                   std::chrono::steady_clock::time_point resposta,double estacionamento) {
            const bool ultimo = indice+1 == entradas;
            registrar_draft_prefill(posicao,tokens,microjanelas,inicio,true,draftBloco_ ? "bloco" : "unido",
                std::chrono::duration<double,std::milli>(inicioDraft - resposta).count(),ultimo ? draftParede : 0.0,
                estacionamento,ultimo ? tempos : semTempos);
        };
        for (size_t i = 0; i < estacionados.size(); ++i)
            registrar(i,estacionados[i].posicao,estacionados[i].tokens,estacionados[i].planos.janelas(),
                      estacionados[i].inicio,estacionados[i].resposta,estacionados[i].estacionamento_ms);
        if (!pendente) return;
        prefillGrande_->ler_ultimo_hidden(anterior_.data(),LARGURA_HIDDEN);
        prefillGrande_->liberar_residuo();
        a1_.ex.depois_prefill_externo(proxima_ - 1);
        sincronizar_gdn(a4_,a1_);
        contagem_.passos += draftPendente_.tokens;
        registrar(estacionados.size(),draftPendente_.posicao,draftPendente_.tokens,draftPendente_.planos.janelas(),
                  draftPendente_.inicio,draftPendente_.resposta,0.0);
    }

    /**
     * Enfileira (lote) ou executa (síncrono) o draft-prefill de uma chamada do alvo, sub-bloco por sub-bloco, fora da prova.
     * @param planos planos por sub-bloco, com os anteriores dos sub-blocos k ≥ 1 já lidos
     * @param residuo endereço GPU F32[tokens,10240] do resíduo HC alvo (cedido ou cópia estacionada)
     * @param anterior hidden alvo do último token do bloco anterior; nullptr em p0
     * @return TemposDraftPrefillMTP parede HOST do envio e da conclusão somadas nos sub-blocos (zerada no síncrono)
     * @throws std::runtime_error os de anexar_subblocos_draft_prefill, enfileirar_draft_prefill_mtp ou
     *   executar_draft_prefill_mtp
     * @llmdoc Mesma escolha de antes entre o lote e o caminho por microjanela, um sub-bloco depois do outro, na ordem
     *   causal; com um sub-bloco é a chamada de antes. O chamador mantém resíduo e anteriores vivos até o retorno.
     */
    TemposDraftPrefillMTP rodar_draft_prefill(const PlanoDraftPrefillSubblocosMTP& planos,uint64_t residuo,
                                              const float* anterior) {
        std::vector<BlocoDraftPrefillUnidoMTP> blocos;
        anexar_subblocos_draft_prefill(blocos,planos,residuo,anterior);
        TemposDraftPrefillMTP tempos;
        for (const auto& bloco : blocos) {
            if (loteDraftPrefill_) {
                const auto parcial = enfileirar_draft_prefill_mtp(*bloco.plano,bloco.residuo,bloco.anterior,
                                                                  executoresDraftPrefill_,*loteDraftPrefill_);
                tempos.envio_ms += parcial.envio_ms;
                tempos.conclusao_ms += parcial.conclusao_ms;
                tempos.relancamentos += parcial.relancamentos;
            } else executar_draft_prefill_mtp(*bloco.plano,bloco.residuo,bloco.anterior,executoresDraftPrefill_);
        }
        return tempos;
    }

    /**
     * Escreve a linha `mtp prefill_grande` de um bloco cujo draft-prefill terminou.
     * @param posicao posição inicial do bloco
     * @param tokens tokens do bloco
     * @param microjanelas janelas do plano
     * @param inicio instante antes do alvo
     * @param emLote draft-prefill em lote ou pelo caminho de bloco (com envio, conclusão e hipEvent)
     * @param momento "apos_resposta" (logo depois da resposta do bloco), "estacionado" (depois do último bloco),
     *   "unido" (lote único) ou "bloco" (caminho de bloco)
     * @param respostaAteDraft parede entre o argmax pronto e o início do draft
     * @param draftParede parede do draft
     * @param estacionamento parede do estacionamento (0 quando não estacionado)
     * @param tempos envio, conclusão e relançamentos do lote
     * @return void
     * @llmdoc parede_ms é do início do alvo ao fim do draft; num estacionado ela inclui os blocos seguintes, e
     *   resposta_ate_draft_ms também. Só relógio do HOST e o hipEvent do lote, como antes; com o caminho de bloco
     *   (DRAFT-PREFILL-BLOCO) draft_modo=bloco e draft_GPU_ms é o par de eventos do executor de bloco.
     */
    void registrar_draft_prefill(int32_t posicao,size_t tokens,size_t microjanelas,
        std::chrono::steady_clock::time_point inicio,bool emLote,const char* momento,double respostaAteDraft,
        double draftParede,double estacionamento,const TemposDraftPrefillMTP& tempos) {
        char draftGPU[32] = "nao_medido", envio[32] = "nao_medido", conclusao[32] = "nao_medido";
        if (emLote) {
            std::snprintf(draftGPU,sizeof draftGPU,"%.6f",
                          draftBloco_ ? draftBloco_->ultimo_GPU_ms() : loteDraftPrefill_->ultimo_GPU_ms());
            std::snprintf(envio,sizeof envio,"%.6f",tempos.envio_ms);
            std::snprintf(conclusao,sizeof conclusao,"%.6f",tempos.conclusao_ms);
        }
        std::fprintf(stderr,"mtp prefill_grande position=%d tokens=%zu microwindows=%zu wall_ms=%.6f "
            "draft_mode=%s draft=%s response_to_draft_ms=%.6f draft_wall_ms=%.6f draft_send_ms=%s "
            "draft_completion_ms=%s draft_relaunches=%u draft_GPU_ms=%s parking_ms=%.6f\n",
            posicao,tokens,microjanelas,ms_desde(inicio),!emLote ? "synchronous" : draftBloco_ ? "block" : "batch",momento,
            respostaAteDraft,
            draftParede,envio,conclusao,tempos.relancamentos,draftGPU,estacionamento);
    }

    /**
     * Estaciona o draft-prefill pendente de um bloco intermediário do prompt e libera a arena para o bloco seguinte.
     * @return bool true se estacionou; false sem pendente, com prova ativa, sem banco livre ou com o estacionamento
     *   bloqueado pelo lote (liberar_estacionamento(false)); nos casos false o chamador conclui
     * @throws std::runtime_error resíduo maior que o banco, cópia, leitura do último hidden ou liberação recusadas
     * @llmdoc O draft-prefill de um bloco só escreve o KV causal do draft, lido pelos draft-prefill seguintes e pelo
     *   primeiro passo MTP; o alvo do bloco seguinte não o lê. Por isso ele sai do caminho entre blocos (≈330 ms de
     *   GPU e espera por bloco na 584) e roda depois da resposta do último bloco, fora do TTFT, na mesma ordem causal.
     *   Aqui: o resíduo HC cedido é copiado (D2D, cercado) para o banco do estacionado, o hidden anterior é guardado
     *   junto, e em seguida acontece o mesmo fechamento do bloco que o concluir faria depois do draft
     *   (ler_ultimo_hidden, liberar_residuo, depois_prefill_externo, sincronizar_gdn, contagem). As entradas do draft
     *   (plano, bytes do resíduo, anterior) são as mesmas, então o KV do draft e o decode saem com os mesmos bits.
     *   Instrumentação (só stderr): a linha estacionamento_partes decompõe a parede em materializar_anterior, cópia
     *   do resíduo (D2D + espera do stream nulo), último hidden (D2H) e fechamento; estacionamento_ms continua medindo
     *   da cópia ao fim, como antes. Com prefill_estacionamento=sem_espera, o último hidden é lido antes e a cópia
     *   vai sem cerca (copiar_residuo_sem_espera): o executar seguinte a segue no fluxo nulo e estacionamentoSemCerca_
     *   impede rodar estacionados antes da cerca dele. O hidden anterior é guardado antes do D2H nos dois caminhos.
     */
    bool estacionar_draft_prefill_pendente() {
        if (!estacionamentoLiberado_ || !draftPendente_.ativo ||
            estacionados_.size() >= residuosEstacionados_.size())
            return false;
        const uint64_t bytes = uint64_t(draftPendente_.tokens) * LARGURA_HIDDEN * sizeof(float);
        if (bytes > bytesResiduoEstacionado_)
            throw std::runtime_error("draft-prefill residual above the parking bank");
        const auto inicioAnterior = std::chrono::steady_clock::now();
        materializar_anterior();
        ler_anteriores_subblocos_pendente();
        const auto inicio = std::chrono::steady_clock::now();
        draftPendente_.ativo = false;
        DraftPrefillEstacionado estacionado;
        estacionado.residuo = residuosEstacionados_[estacionados_.size()];
        const auto inicioCopia = inicio;
        prefillGrande_->copiar_residuo(estacionado.residuo,bytes);
        const auto fimCopia = std::chrono::steady_clock::now();
        if (draftPendente_.posicao) estacionado.anterior = anterior_;
        const auto inicioHidden = std::chrono::steady_clock::now();
        prefillGrande_->ler_ultimo_hidden(anterior_.data(),LARGURA_HIDDEN);
        const auto fimHidden = std::chrono::steady_clock::now();
        const auto fimPartes = std::max(fimCopia, fimHidden);
        estacionado.planos = std::move(draftPendente_.planos);
        estacionado.posicao = draftPendente_.posicao;
        estacionado.tokens = draftPendente_.tokens;
        estacionado.inicio = draftPendente_.inicio;
        estacionado.resposta = draftPendente_.resposta;
        prefillGrande_->liberar_residuo();
        a1_.ex.depois_prefill_externo(proxima_ - 1);
        sincronizar_gdn(a4_,a1_);
        contagem_.passos += estacionado.tokens;
        estacionado.estacionamento_ms = ms_desde(inicio);
        const auto emMs = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double,std::milli>(b - a).count();
        };
        if (std::fprintf(stderr,"parking_parts position=%d previous_ms=%.6f copy_residual_ms=%.6f "
                "last_hidden_ms=%.6f close_ms=%.6f start_HOST_ns=%llu copy=fenced scope=wall_HOST_per_part\n",
                estacionado.posicao,emMs(inicioAnterior,inicio),emMs(inicioCopia,fimCopia),emMs(inicioHidden,fimHidden),
                emMs(fimPartes,std::chrono::steady_clock::now()),
                (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    inicioAnterior.time_since_epoch()).count()) < 0)
            throw std::runtime_error("parking_parts line cannot be published");
        estacionados_.push_back(std::move(estacionado));
        return true;
    }

    /**
     * Executa, em ordem causal, os draft-prefill estacionados e libera os bancos.
     * @return void
     * @throws std::runtime_error os de rodar_draft_prefill
     * @llmdoc Cada um com o próprio plano, a cópia do resíduo e o próprio anterior; nada de dispositivo entre eles
     *   além dos próprios lotes. A lista é esvaziada antes de rodar: uma falha encerra o processo (protocolo
     *   estrito) sem segunda tentativa sobre caches parcialmente escritos, como no pendente.
     */
    void concluir_drafts_estacionados() {
        if (estacionados_.empty()) return;
        std::vector<DraftPrefillEstacionado> estacionados;
        estacionados.swap(estacionados_);
        const bool emLote = loteDraftPrefill_ != nullptr;
        for (const auto& estacionado : estacionados) {
            const auto inicioDraft = std::chrono::steady_clock::now();
            const double respostaAteDraft =
                std::chrono::duration<double,std::milli>(inicioDraft - estacionado.resposta).count();
            const auto tempos = rodar_draft_prefill(estacionado.planos,estacionado.residuo,
                                                    estacionado.posicao ? estacionado.anterior.data() : nullptr);
            registrar_draft_prefill(estacionado.posicao,estacionado.tokens,estacionado.planos.janelas(),
                                    estacionado.inicio,emLote,"estacionado",respostaAteDraft,ms_desde(inicioDraft),
                                    estacionado.estacionamento_ms,tempos);
        }
    }

    /** Propostas e compromisso impostos de fora (replay forçado do contrato A16 contra o ouro F5 M4). */
    struct Forcado {
        std::array<int32_t,3> propostas{};  ///< d1..d3 do ouro, no lugar das propostas do draft na verificação
        int32_t comprometidos=0;             ///< n do ouro (aceitos + 1), no lugar de min(num_bonus + 1, limite)
        std::array<int32_t,4> greedy{};      ///< saída: argmax das quatro linhas da verificação
        std::array<int32_t,3> drafts{};      ///< saída: as propostas que o draft deste host fez (só registro)
        int32_t bonus=-1;                    ///< saída: num_bonus do CORPO64 sobre as propostas impostas
    };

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
     * @param forcado nullptr no serve; no replay forçado, as propostas e o n impostos (e as saídas do passo)
     * @return std::vector<int32_t> os n ids gerados
     * @throws std::runtime_error pedido fora do contexto, CORPO64 incoerente com o argmax, replay forçado que
     *   precisaria da transição M1 (o ouro é M4 em todos os passos) ou, com lote_zeragem=alcance, âncora cujo passo
     *   tocaria posição fora do alcance zerado (conferir_alcance com p + ZERAGEM_FOLGA_MTP)
     * @llmdoc Uma linha `mtp tempos` por passo no stderr (relógio do host e hipEvent, nada estimado), com
     *   `modo=sincrono` (mtp_sincrono) ou `modo=lote` (mtp_em_lote, com LoteDecodeMTP registrado). As transições M1
     *   (cauda do contexto, anel da GDN, transicao_m1) concluem antes o lote pendente. No replay forçado os drafts rodam
     *   igual (mantêm o KV causal do draft), mas a verificação recebe as propostas do ouro e o compromisso é o n do
     *   ouro: o estado segue o do ouro mesmo quando o argmax diverge num quase empate.
     */
    std::vector<int32_t> mtp(int32_t ancora,int32_t posicao,int32_t limite,Forcado* forcado=nullptr) {
        if(posicao<1 || limite<1 || limite>4 || posicao>=contexto_maximo_)
            throw std::runtime_error("MTP request outside the context/limit");
        validar_token(ancora);
        conferir_alcance(int64_t(posicao)+ZERAGEM_FOLGA_MTP,"passo MTP");
        const auto transicao=transicao_m1(posicao);
        if(transicao.cauda_contexto) {
            if(forcado) throw std::runtime_error("forced replay at the context tail (requires M4)");
            std::fprintf(stderr,"mtp transition_m1 position=%d reason=tail_context\n",posicao);
            const int32_t id=passo(ancora,posicao);
            historicoTokens_.push_back(ancora);
            if(dflash2B1_ && !dflash2B1_->usar_dflash2()) dflash2B1_->registrar_passo_mtp3();
            return {id};
        }
        if(transicao.anel_gdn) {
            if(forcado) throw std::runtime_error("forced replay requires M4, but the GDN ring asks for an M1 transition (w="+
                                                 std::to_string(transicao.w)+")");
            std::fprintf(stderr,"mtp transition_m1 position=%d reason=ring_gdn w=%d cap=%d\n",posicao,transicao.w,cap_);
            const int32_t id=passo(ancora,posicao);
            historicoTokens_.push_back(ancora);
            if(dflash2B1_ && !dflash2B1_->usar_dflash2()) dflash2B1_->registrar_passo_mtp3();
            return {id};
        }
        const auto t_passo=std::chrono::steady_clock::now();
        return loteDecode_ ? mtp_em_lote(ancora,posicao,limite,forcado,t_passo) :
                             mtp_sincrono(ancora,posicao,limite,forcado,t_passo);
    }
    /**
     * No replay forçado, registra as propostas do draft e as troca pelas impostas.
     *
     * @param entradas âncora e as três propostas do draft; sai com as propostas impostas
     * @param forcado nullptr no serve (nada muda)
     * @return void
     * @throws std::runtime_error proposta imposta fora do vocabulário ou n imposto fora de 1..4
     * @llmdoc Compartilhada pelos caminhos síncrono e em lote.
     */
    void aplicar_forcado(std::vector<int64_t>& entradas,Forcado* forcado) const {
        if(!forcado) return;
        for(int32_t j=0;j<3;++j) {
            forcado->drafts[size_t(j)]=int32_t(entradas[size_t(j+1)]);
            validar_token(forcado->propostas[size_t(j)]);
            entradas[size_t(j+1)]=forcado->propostas[size_t(j)];
        }
        if(forcado->comprometidos<1 || forcado->comprometidos>4) throw std::runtime_error("forced n outside 1..4");
    }
    /**
     * Confere o CORPO64 do verify contra o argmax e as propostas e devolve o compromisso n.
     *
     * @param entradas âncora e as três propostas entregues ao verify
     * @param greedy argmax das quatro linhas, já no vocabulário
     * @param bonus num_bonus lido do verify
     * @param saidas mtp.tokens lido do verify
     * @param limite máximo de tokens a comprometer (1..4)
     * @param forcado nullptr no serve; no replay forçado, o n imposto
     * @return int32_t n comprometidos, âncora incluída
     * @throws std::runtime_error num_bonus fora de 0..3, prefixo ou tokens do CORPO64 divergentes do argmax
     * @llmdoc Conferência inteira do CORPO64, não sampler alternativo: qualquer discrepância encerra a sessão. A
     *   publicação PLE usa este n efetivo, inclusive com limite de geração menor que o prefixo aceito.
     */
    int32_t conferir_CORPO64(const std::vector<int64_t>& entradas,const std::vector<int32_t>& greedy,int32_t bonus,
                             const std::vector<int32_t>& saidas,int32_t limite,const Forcado* forcado) const {
        if(bonus<0 || bonus>3) throw std::runtime_error("num_bonus outside 0..3");
        int32_t prefixo=0;
        while(prefixo<3 && entradas[size_t(prefixo+1)]==greedy[size_t(prefixo)]) ++prefixo;
        if(prefixo!=bonus) throw std::runtime_error("CORPO64 diverged from the greedy prefix");
        for(int32_t j=0;j<4;++j)
            if(saidas[size_t(j)]!=(j<=bonus?greedy[size_t(j)]:-1)) throw std::runtime_error("CORPO64 tokens differ");
        return forcado ? forcado->comprometidos : std::min(bonus+1,limite);
    }
    /**
     * Fecha o passo MTP no HOST: gancho do verify, estado lógico, registro e saídas.
     *
     * @param entradas âncora e propostas entregues ao verify
     * @param greedy argmax das quatro linhas
     * @param bonus num_bonus conferido
     * @param saidas mtp.tokens conferido
     * @param n comprometidos
     * @param posicao posição da âncora
     * @param limite limite pedido (só registro)
     * @param forcado nullptr no serve; no replay forçado recebe argmax e num_bonus
     * @return std::vector<int32_t> os n ids gerados (no replay forçado, os n primeiros argmax)
     * @throws std::runtime_error: os do gancho depois_do_passo do executor
     * @llmdoc Só depois de o verify e a publicação estarem concluídos ou enfileirados na mesma fila do re-draft.
     */
    std::vector<int32_t> fechar_passo_mtp(const std::vector<int64_t>& entradas,const std::vector<int32_t>& greedy,
                                         int32_t bonus,std::vector<int32_t> saidas,int32_t n,int32_t posicao,
                                         int32_t limite,Forcado* forcado) {
        a4_.ex.depois_do_passo(posicao);avancar(a4_,entradas,n);sincronizar_gdn(a1_,a4_);
        std::fprintf(stderr,"mtp verificado posicao=%d drafts_aceitos=%d comprometidos=%d limite=%d%s\n",posicao,bonus,n,
                     limite,marca_sequencia_stderr());
        if(forcado) {
            std::copy(greedy.begin(),greedy.end(),forcado->greedy.begin());
            forcado->bonus=bonus;
            saidas.assign(greedy.begin(),greedy.begin()+n);
            return saidas;
        }
        for(int32_t j=0;j<n;++j) historicoTokens_.push_back(int32_t(entradas[size_t(j)]));
        saidas.resize(size_t(n));return saidas;
    }
    /**
     * Passo MTP síncrono: cada lançamento conclui e é auditado antes do seguinte.
     *
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @param limite máximo de tokens a comprometer (1..4)
     * @param forcado nullptr no serve; no replay forçado, as propostas e o n impostos
     * @param t_passo início do passo (relógio do HOST)
     * @return std::vector<int32_t> os n ids gerados
     * @throws std::runtime_error falha de executor ou CORPO64 incoerente
     * @llmdoc Caminho sem LoteDecodeMTP (cabeça draft externa, perfil amostrado). Leituras D2H só do que tem
     *   consumidor: o resíduo do terceiro draft não é lido, e do hidden do verify só as n linhas comprometidas. A linha
     *   `mtp tempos` traz a parede e o hipEvent de cada draft, do verify e da publicação, e a parede do re-draft.
     */
    std::vector<int32_t> mtp_sincrono(int32_t ancora,int32_t posicao,int32_t limite,Forcado* forcado,
                                      std::chrono::steady_clock::time_point t_passo) {
        std::vector<int64_t> entradas{ancora};
        std::vector<float> hd=anterior_,novo;
        double draft_ms[3]={0,0,0},draft_kernel_ms[3]={0,0,0};
        for(int32_t j=0;j<3;++j) {
            const auto t0=std::chrono::steady_clock::now();
            // O resíduo do terceiro draft não alimenta nenhum forward: não é lido da GPU.
            entradas.push_back(draft(int32_t(entradas.back()),hd.data(),posicao-1+j,j<2 ? &novo : nullptr));
            if(j<2) hd.swap(novo);
            draft_ms[j]=ms_desde(t0);draft_kernel_ms[j]=ed_.ultimo_kernel_ms();
        }
        aplicar_forcado(entradas,forcado);
        const auto t_verify=std::chrono::steady_clock::now();
        const auto greedy=executar_alvo(a4_,entradas,posicao);
        const double verify_ms=ms_desde(t_verify),verify_kernel_ms=a4_.ex.ultimo_kernel_ms(),verify_engram_ms=engram_ms_;
        int32_t bonus=-1;std::vector<int32_t> saidas(4,-1);
        a4_.ex.ler(bonus_.buffer,&bonus,4);a4_.ex.ler(tokens_.buffer,saidas.data(),16);
        const int32_t n=conferir_CORPO64(entradas,greedy,bonus,saidas,limite,forcado);
        // Só as n primeiras linhas têm consumidor (re-draft lê n-1, a âncora seguinte lê a linha n-1); as demais
        // ficam zeradas no HOST, com a forma [4,10240] que preparar_redraft_mtp exige.
        std::vector<float> h(4*LARGURA_HIDDEN);
        a4_.ex.ler(a4_.hidden.buffer,h.data(),size_t(n)*LARGURA_HIDDEN*sizeof(float));
        const auto t_publicar=std::chrono::steady_clock::now();
        a4_.ex.publicar_ple(n);
        const double publicar_ms=ms_desde(t_publicar);
        const auto t_redraft=std::chrono::steady_clock::now();
        if (executoresRedraft_.empty()) {
            for(int32_t j=1;j<n;++j) (void)draft(int32_t(entradas[size_t(j)]),h.data()+size_t(j-1)*LARGURA_HIDDEN,posicao+j-1);
        } else {
            const auto plano = preparar_redraft_mtp(entradas,h,n,posicao,contexto_maximo_,vocab_);
            executar_redraft_mtp(plano,executoresRedraft_);
        }
        const double redraft_ms=ms_desde(t_redraft);
        std::copy_n(h.data()+size_t(n-1)*LARGURA_HIDDEN,LARGURA_HIDDEN,anterior_.begin());
        auto r=fechar_passo_mtp(entradas,greedy,bonus,std::move(saidas),n,posicao,limite,forcado);
        if(dflash2B1_) {
            dflash2B1_->notificar_lacuna_contexto(proxima_);
            if(!forcado) dflash2B1_->registrar_passo_mtp3();
        }
        std::fprintf(stderr,"mtp tempos posicao=%d aceitos=%d comprometidos=%d draft_ms=%.3f,%.3f,%.3f "
                     "draft_kernel_ms=%.3f,%.3f,%.3f verify_ms=%.3f verify_kernel_ms=%.3f verify_engram_ms=%.3f "
                     "publicar_ms=%.3f redraft_ms=%.3f redrafts=%d passo_ms=%.3f modo=sincrono%s\n",posicao,bonus,n,
                     draft_ms[0],draft_ms[1],draft_ms[2],draft_kernel_ms[0],draft_kernel_ms[1],draft_kernel_ms[2],
                     verify_ms,verify_kernel_ms,verify_engram_ms,publicar_ms,redraft_ms,n-1,ms_desde(t_passo),
                     marca_sequencia_stderr());
        return r;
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
     * @llmdoc Os mesmos valores que o verificar_em_lote de antes gravava: comprimentos = conferir_bloco_alvo (posicao +
     *   j), contexto_ e {0, M} e os controles de a.gdn.antes(), que só dependem do estado da GDN (muda no avancar).
     *   Chama a.gdn.antes(): `atual` passa a ser o do passo desta posição.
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
     * Enfileira, da memória fixada, as cópias das entradas do verify que não dependem das propostas.
     *
     * @param a forma do verify (a4_)
     * @return void
     * @throws std::runtime_error: enfileiramento recusado pelo executor
     * @llmdoc Contexto e inícios do Engram (quando o programa os tem), comprimentos de cada QSA e o controle de cada
     *   camada GDN, os mesmos bytes e destinos de antes; sem lançamento, então vale com o lote aberto e também depois
     *   do mk_lote_fechar (que só recusa lançamentos).
     */
    void enfileirar_entradas_verify(Alvo& a) {
        auto& area=loteDecode_->area();
        {
            std::vector<uint32_t> buffers;
            std::vector<const void*> origens;
            std::vector<uint64_t> tamanhos;
            const size_t total=2+a.b.comprimentos.size()+a.gdn.camadas.size();
            buffers.reserve(total);origens.reserve(total);tamanhos.reserve(total);
            if(a.b.engram_contexto) { buffers.push_back(a.b.engram_contexto->buffer);origens.push_back(area.verify_contexto);tamanhos.push_back(16); }
            if(a.b.engram_inicios) { buffers.push_back(a.b.engram_inicios->buffer);origens.push_back(area.verify_inicios);tamanhos.push_back(8); }
            for(const auto* c:a.b.comprimentos) {
                buffers.push_back(c->buffer);origens.push_back(area.verify_comprimentos);
                tamanhos.push_back(AreaFixadaDecodeMTP::LINHAS_VERIFY*4);
            }
            size_t deslocamento=0;
            for(const auto& c:a.gdn.camadas) {
                buffers.push_back(c.buffer);origens.push_back(area.verify_controles_gdn+deslocamento);
                tamanhos.push_back(c.atual.size()*sizeof(ControleGDN));
                deslocamento+=c.atual.size()*4;
            }
            if(a.ex.enfileirar_dispersao_entradas(buffers,origens,tamanhos)) return;
        }
        if(a.b.engram_contexto) a.ex.enfileirar_escrita(a.b.engram_contexto->buffer,area.verify_contexto,16);
        if(a.b.engram_inicios) a.ex.enfileirar_escrita(a.b.engram_inicios->buffer,area.verify_inicios,8);
        for(const auto* c:a.b.comprimentos)
            a.ex.enfileirar_escrita(c->buffer,area.verify_comprimentos,AreaFixadaDecodeMTP::LINHAS_VERIFY*4);
        size_t deslocamento=0;
        for(const auto& c:a.gdn.camadas) {
            a.ex.enfileirar_escrita(c.buffer,area.verify_controles_gdn+deslocamento,c.atual.size()*sizeof(ControleGDN));
            deslocamento+=c.atual.size()*4;
        }
    }
    /**
     * Diz se o token e o espelho I64 do verify cabem nas escritas imediatas do kernel de entradas.
     * @param a forma do verify (a4_)
     * @return bool token (M ou M + 1 elementos) e espelho até ESCRITA_IMEDIATA_MTP_BYTES cada
     * @llmdoc Decisão de forma (o verify de produção tem token I32 [5] = 20 B e espelho I64 [4] = 32 B), não de erro.
     */
    bool token_verify_imediato(const Alvo& a) const {
        const uint64_t bytesToken=a.b.token->elementos*(a.b.token->tipo==4 ? 4 : 8);
        return bytesToken<=ESCRITA_IMEDIATA_MTP_BYTES &&
               (!a.b.token_i64 || AreaFixadaDecodeMTP::LINHAS_VERIFY*8<=ESCRITA_IMEDIATA_MTP_BYTES);
    }
    /**
     * Verify M4 em lote: Engram no fluxo do lote; entradas, lançamento, leituras do aceite e, quando o n
     * já é determinado pelo num_bonus, a publicação PLE numa fila só, com uma cerca e uma auditoria.
     *
     * @param tokens âncora e as três propostas (validadas)
     * @param posicao posição da âncora
     * @param publicar_no_verify true quando n = num_bonus + 1 por construção (limite 4, sem replay forçado)
     * @param ler_hidden true lê as quatro linhas do hidden para area.verify_hidden; false (HIDDEN-NA-GPU) as deixa
     *   só na GPU, de onde os drafts unidos copiam a linha da âncora seguinte
     * @param entradas_antecipadas true quando antecipar_drafts_seguintes já enfileirou comprimentos, contexto, inícios
     *   e controles GDN desta âncora (drafts antecipados consumidos): são conferidos, não regravados nem copiados
     * @return void
     * @throws std::runtime_error: forma/contexto, Engram, entradas antecipadas divergentes, enfileiramento recusado ou
     *   erro do verify/publicação na conclusão (latch, controle ou visitas)
     * @llmdoc Mesmas entradas do executar_alvo, com origem na memória fixada; as leituras de argmax,
     *   num_bonus, mtp.tokens e (com ler_hidden) das quatro linhas do hidden vão para a fila antes da publicação, como
     *   no caminho síncrono (que as lê antes de publicar). O publicador grava só o histórico da conv PLE, nunca o hidden. Os
     *   controles da GDN saem de a.gdn.antes(), que só depende do estado (muda no avancar depois da cerca). Na volta o
     *   dispositivo concluiu tudo e a memória fixada traz as leituras. Um TIMEOUT relançável refaz o verify e/ou a
     *   publicação das mesmas origens (concluir_lote); a tabela Engram do passo continua a gravada antes do lote.
     *   ENGRAM-FLUXO-DECODE: a gravação Engram vai no stream nulo antes do lote, sem parar a GPU (o lote dos drafts já
     *   concluiu; ninguém lê o nível quente em voo).
     */
    void verificar_em_lote(const std::vector<int64_t>& tokens,int32_t posicao,bool publicar_no_verify,bool ler_hidden,
                           bool entradas_antecipadas) {
        Alvo& a=a4_;
        posicaoVerifyAtual_=posicao;
        (void)conferir_bloco_alvo(a,tokens,posicao);
        if(redraftAdiado_) throw std::runtime_error("verify with a deferred re-draft not consumed by the drafts");
        preparar_engram_alvo(a,tokens,true);
        auto& area=loteDecode_->area();
        std::fill_n(area.verify_token_i32,AreaFixadaDecodeMTP::MAXIMO_TOKEN,0);
        std::fill_n(area.verify_token_i64,AreaFixadaDecodeMTP::MAXIMO_TOKEN,0);
        for(size_t j=0;j<tokens.size();++j) {
            area.verify_token_i32[j]=int32_t(tokens[j]);area.verify_token_i64[j]=tokens[j];area.verify_espelho_i64[j]=tokens[j];
        }
        if(!entradas_antecipadas) preencher_entradas_verify(a,posicao);
        const bool pub_fundida=publicar_no_verify && a.ex.suporta_publicacao_verify_fundida();
        EtapaLote verify{EtapaLote::Tipo::VERIFY,0,ler_hidden ? int32_t(AreaFixadaDecodeMTP::LINHAS_VERIFY) : 0};
        verify.entradasAntecipadas=entradas_antecipadas;
        verify.publicarNoVerifyFundido=pub_fundida;
        enfileirar_no_lote([&] {
            enfileirar_etapa(verify,false);
            if(publicar_no_verify && !pub_fundida) enfileirar_etapa({EtapaLote::Tipo::PUBLICACAO_VERIFY},false);
        });
        concluir_lote("verify");
    }
    /**
     * Prompt Lookup B1: grava o slot posicao − 1 do KV do draft com a âncora e o hidden dela, no lugar do d1 que o
     * Lookup pula, levando junto o re-draft adiado quando ele termina na linha da âncora.
     *
     * @param ancora último id gerado (token do slot posicao − 1)
     * @param posicao posição da âncora
     * @param motivo nome da conclusão do lote aberto pelo re-draft adiado avulso (stderr e auditoria do lote)
     * @return double tempo de GPU em ms do lançamento que gravou o slot da âncora
     * @throws std::runtime_error falha HIP do executor adaptativo ou conclusão do lote recusada
     * @llmdoc O plano vem de planejar_slot_ancora_lookup. Com o hidden na GPU, o slot usa a linha
     *   linhaAnteriorNaGPU_ do hidden do verify (a mesma que o ramo neural copia), nunca a linha redraftAdiado_; o
     *   re-draft adiado que termina nessa linha vai no mesmo executar_redraft, e o de outro tamanho vai avulso no lote,
     *   que se conclui antes. Com o hidden no HOST, o anterior_ vai por H2D num draft K = 1 no slot posicao − 1, cuja
     *   proposta se descarta (o mesmo lançamento da parada baixa). O lote do decode tem de estar concluído na entrada.
     *   Muda só o KV do draft (e com ele a taxa de aceite); os tokens são o argmax do alvo.
     */
    double gravar_slot_ancora_lookup(int32_t ancora,int32_t posicao,const char* motivo) {
        const auto plano=planejar_slot_ancora_lookup(linhaAnteriorNaGPU_,redraftAdiado_);
        if(plano.redraftAvulso) {
            liberar_redraft_adiado();
            concluir_lote(motivo);
        }
        if(plano.hiddenNoHOST) {
            int32_t descartado=ancora;
            return adaptativoB1_->executar_drafts_k(ancora,0u,anterior_.data(),posicao-1,1,&descartado);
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
        const double ms=adaptativoB1_->executar_redraft(rtoks,rcomps,plano.linhasRedraft+1,hid_gpu);
        redraftAdiado_=0;
        return ms;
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
        if(!passoSolo_ || !adaptativoB1_ || limite!=4 || cap_<16) return false;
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
     * @param t_passo início do passo
     * @return std::vector<int32_t> primeiros min(n, limite) tokens (excedentes ficam em filaVerificada_)
     * @throws std::runtime_error divergência CORPO64 ou falha HIP
     * @llmdoc Mantém 100% δ = 0 contra B1 verify-m4: atualiza Draft KV para todas as linhas aceitas, copia o hidden da
     *   próxima âncora para a4_.hidden[0] e deixa o estado do motor idêntico ao de um passo T = 4 normal.
     */
    std::vector<int32_t> executar_passo_adaptativo_t8(int32_t ancora,int32_t posicao,int32_t limite,int32_t limite_t8,
                                                      const ResultadoLookupDraft& lk,
                                                      std::chrono::steady_clock::time_point t_passo,
                                                      bool usar_dflash2=false) {
        if(antecipados_.ativos) concluir_lote_decode();
        if(loteDecode_ && loteDecode_->aberto()) concluir_lote("pendente_adapt");
        auto& area=loteDecode_->area();
        const uint64_t base_hid_a4=a4_.ex.endereco_dispositivo(a4_.hidden.buffer);

        // 1) Atualiza KV do draft para re-draft adiado e sobrepõe na CPU os controles GDN + aquecimento Engram da âncora.
        const auto t_drafts=std::chrono::steady_clock::now();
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
        double drafts_gpu_ms=0.0;
        const bool usou_lookup=lk.encontrou && lk.quantidade>=7;
        const bool usou_dflash2=!usou_lookup && usar_dflash2 && dflash2B1_!=nullptr;
        if(usou_lookup) {
            drafts_gpu_ms=gravar_slot_ancora_lookup(ancora,posicao,"redraft_lk_t8");
            for(int j=0;j<7;++j) props[size_t(j)]=lk.propostas[size_t(j)];
            ++statLookupHits_;
            preparar_cpu();
        } else if(usou_dflash2) {
            drafts_gpu_ms=gravar_slot_ancora_lookup(ancora,posicao,"redraft_df2_t8");
            drafts_gpu_ms+=dflash2B1_->propor_bloco_t8(ancora,posicao,props.data(),preparar_cpu);
        } else {
            if(redraftAdiado_>0) {
                drafts_gpu_ms+=adaptativoB1_->executar_redraft(area.redraft_tokens,area.redraft_comprimentos,
                                                               redraftAdiado_,base_hid_a4);
                redraftAdiado_=0;
            }
            const uint64_t hid_anc_gpu=(linhaAnteriorNaGPU_>=0)
                ? (base_hid_a4+uint64_t(linhaAnteriorNaGPU_)*LARGURA_HIDDEN*sizeof(float))
                : 0u;
            drafts_gpu_ms+=adaptativoB1_->executar_drafts_k(ancora,hid_anc_gpu,
                                                            hid_anc_gpu ? nullptr : anterior_.data(),
                                                            posicao-1,7,props.data(),preparar_cpu);
        }
        for(int j=0;j<7;++j) validar_token(props[size_t(j)]);
        const double drafts_ms=ms_desde(t_drafts);

        // 2) Monta o vetor de entradas T = 8 (controles GDN já calculados em paralelo com o draft).
        std::array<int64_t,8> entradas{};
        entradas[0]=ancora;
        for(int j=0;j<7;++j) entradas[size_t(j+1)]=props[size_t(j)];

        // 3) Executa verify T = 8 + publicação PLE/GDN + re-draft das (n-1) linhas aceitas + cópia da âncora para a4_.hidden[0].
        const auto t_verify=std::chrono::steady_clock::now();
        const auto res=adaptativoB1_->executar_verify_t8(entradas,contexto_,posicao,controles,limite_t8,base_hid_a4,
                                                         amostragem_.ativa() ? &amostragem_ : nullptr);
        const double verify_ms=ms_desde(t_verify);

        // 4) Valida CORPO64 estrito nas 8 posições (greedy δ = 0 em T = 0; rejection sampling exato em T > 0).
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
        contagem_.passos+=uint64_t(n);
        linhaAnteriorNaGPU_=0;
        redraftAdiado_=0;

        ++statAdaptT8Passos_;
        statAdaptT8Tokens_+=uint64_t(n);
        if(usou_lookup) {
            statLookupAceitos_+=uint64_t(res.bonus);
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

        std::fprintf(stderr,"mtp adaptativo_t8 posicao=%d origem=%s aceitos=%d comprometidos=%d limite_t8=%d "
                     "drafts_ms=%.3f drafts_gpu_ms=%.3f verify_ms=%.3f verify_gpu_ms=%.3f passo_ms=%.3f%s\n",
                     posicao,usou_lookup ? "lookup" : (usou_dflash2 ? "dflash2" : "neural"),res.bonus,n,limite_t8,
                     drafts_ms,drafts_gpu_ms,verify_ms,res.gpu_ms,ms_desde(t_passo),marca_sequencia_stderr());

        // 6) Entrega os primeiros min(n, limite) tokens e guarda o excedente em filaVerificada_.
        const int32_t entregar=std::min(n,limite);
        std::vector<int32_t> ret(res.saidas.begin(),res.saidas.begin()+entregar);
        if(n>entregar) {
            filaVerificada_.ancoraEsperada=res.saidas[size_t(entregar-1)];
            filaVerificada_.posicaoEsperada=posicao+entregar;
            filaVerificada_.tokens.assign(res.saidas.begin()+entregar,res.saidas.begin()+n);
        } else {
            filaVerificada_.limpar();
            antecipar_drafts_seguintes(ret,limite,nullptr);
        }
        return ret;
    }
    /**
     * Passo MTP em lote: drafts encadeados (uma cerca), verify com publicação (uma cerca) e re-draft enfileirado num
     * lote que fica aberto até o próximo uso do dispositivo.
     *
     * @param ancora último id gerado
     * @param posicao posição da âncora
     * @param limite máximo de tokens a comprometer (1..4)
     * @param forcado nullptr no serve; no replay forçado, as propostas e o n impostos
     * @param t_passo início do passo (relógio do HOST)
     * @return std::vector<int32_t> os n ids gerados
     * @throws std::runtime_error falha de enfileiramento/conclusão, proposta fora do vocabulário ou CORPO64 incoerente
     * @llmdoc O HOST precisa das três propostas antes do verify (ids Engram calculados no HOST), por isso há uma
     *   cerca depois dos drafts. Com limite 4 e sem replay forçado, n = num_bonus + 1 e a publicação vai no lote do
     *   verify, sem a escrita do bônus (o verify já gravou o mesmo valor no mesmo endereço); senão vai, com o bônus
     *   escrito da memória fixada, no lote do re-draft, depois da conferência. O re-draft (n − 1 linhas, forma exata,
     *   resíduos copiados na GPU das linhas do hidden do verify) fica enfileirado e o lote aberto: a resposta sai com ele em
     *   voo, os drafts do passo seguinte entram atrás dele na mesma fila e a conclusão daquele lote o audita; qualquer
     *   linha que não é `mtp` conclui antes. Linha `mtp tempos` com modo=lote: parede e intervalo GPU (hipEvent) de cada
     *   lote; `pendente_anterior=1` diz que o lote dos drafts começou no re-draft (ou na publicação) do passo anterior
     *   e o seu intervalo GPU inclui a ida e volta do protocolo; `redraft_ms` é só a parede do enfileiramento;
     *   `relancamentos_tf` conta os relançamentos por TIMEOUT dos lotes deste passo (inclusive o do pendente
     *   anterior, concluído no lote dos drafts), e os intervalos GPU são então os do último lote de cada fase.
     *   ENGRAM-ANTECIPADO: antes dos drafts, a leitura das linhas Engram da âncora começa no HOST (só leitura da
     *   tabela); o preparar do verify lê as demais em paralelo e então resolve o passo como sempre.
     *   HIDDEN-NA-GPU: com os drafts unidos, o verify não lê o hidden para o HOST; linhaAnteriorNaGPU_ = n − 1 e os
     *   drafts do passo seguinte copiam essa linha na GPU (`hidden_ancora=GPU` na linha `mtp tempos`; o primeiro
     *   passo depois do prefill ou de uma transição M1 sai com `HOST`).
     *   DRAFTS-ANTECIPADOS: antes da resposta, antecipar_drafts_seguintes já enfileira os drafts do passo seguinte
     *   atrás do re-draft, fecha o lote e o envia; a linha `mtp` com a âncora e a posição previstas só conclui esse lote
     *   (`drafts_antecipados=1`; drafts_ms é então só a espera, e o intervalo GPU começa antes da linha), outra âncora o
     *   conclui e descarta antes do caminho de sempre. `antecipa_seguinte=1` diz que este passo antecipou o seguinte.
     *   REDRAFT-FUNDIDO: com o programa draft-passo-m1x3-r<n−1> registrado e o hidden na GPU, o re-draft não é
     *   enfileirado aqui: fica adiado (redraftAdiado_) e vai no lançamento dos drafts seguintes (antecipados ou não),
     *   ou avulso antes de qualquer outro uso do lote; `redraft_fundido` = linhas do re-draft que os drafts concluídos
     *   neste passo levaram, `redraft_adiado` = linhas que este passo adiou.
     *   ENTRADAS-VERIFY-ANTECIPADAS: com os drafts antecipados consumidos, as entradas do verify que não dependem das
     *   propostas já estão na fila desde o passo anterior (`entradas_verify=antecipadas`; senão `lote`).
     *   ENGRAM-FLUXO-DECODE: `engram_verify=fluxo`, a gravação Engram do verify vai na fila sem parar a GPU.
     */
    std::vector<int32_t> mtp_em_lote(int32_t ancora,int32_t posicao,int32_t limite,Forcado* forcado,
                                     std::chrono::steady_clock::time_point t_passo) {
        auto& area=loteDecode_->area();
        relancamentos_passo_=0;

        // Frente G + DFlash2 reativo por streak: ativa DFlash2 T=8, Prompt Lookup 7 ou neural T=8 em B=1 (greedy δ=0
        // em T=0 e rejection sampling exato em T>0).
        if(!forcado && adaptativoB1_ && passoSolo_) {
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
                if(tem_lk7 || usar_df2 || usar_neural) {
                    return executar_passo_adaptativo_t8(ancora,posicao,limite,limite_t8,lk7,t_passo,usar_df2);
                }
            }
        }

        // DRAFTS-ANTECIPADOS: os drafts desta âncora já estão na GPU desde o passo anterior; outra âncora os descarta.
        const bool antecipados=antecipados_.ativos && antecipados_.ancora==ancora && antecipados_.posicao==posicao;
        if(antecipados_.ativos && !antecipados) concluir_lote_decode();
        const bool pendenteAnterior=antecipados ? antecipados_.pendente : (loteDecode_->aberto() || redraftAdiado_>0);
        // ENTRADAS-VERIFY-ANTECIPADAS: só valem com os drafts antecipados desta âncora e posição consumidos aqui.
        const bool entradasAntecipadas=antecipados && antecipados_.entradasVerify;
        antecipados_={};
        // ENGRAM-ANTECIPADO: as linhas da âncora são lidas no HOST enquanto a GPU roda o re-draft e os drafts (com os
        // drafts antecipados, a leitura já começou em antecipar_drafts_seguintes).
        if(!antecipados && a4_.b.engram()) a4_.ex.antecipar_engram_bloco({int64_t(ancora)},contexto_);
        const auto t_drafts=std::chrono::steady_clock::now();
        const bool hiddenAncoraNaGPU=linhaAnteriorNaGPU_>=0;

        // Frente G: Prompt Lookup B1 (pula draft-passo-m1x3 sempre que houver match N-gram exato).
        // Com amostragem estocástica ativa, aplica o mesmo piso lookupMinNgramLote_ em B=1 e B=2..4 para
        // evitar divergência de limiar entre vaga solo e lote.
        std::vector<int32_t> propostas;
        bool usouLookupPasso=false;
        const int32_t minNgramB1=amostragem_.ativa() ? lookupMinNgramLote_ : min_ngram_lookup_b1();
        if(!forcado && !antecipados && passoSolo_ && adaptativoB1_ && lookupCooldown_==0) {
            const auto lk3=buscar_lookup_ngram(historicoTokens_,ancora,3,minNgramB1,8,vocab_);
            if(lk3.encontrou && lk3.quantidade>=3) {
                if(loteDecode_ && loteDecode_->aberto()) concluir_lote("pendente_lk3");
                (void)gravar_slot_ancora_lookup(ancora,posicao,"redraft_lk3");
                propostas={lk3.propostas[0],lk3.propostas[1],lk3.propostas[2]};
                usouLookupPasso=true;
                ++statLookupHits_;
            }
        }
        if(propostas.empty()) {
            propostas=antecipados ? concluir_drafts(posicao-1,3,unidos_!=nullptr) :
                drafts_encadeados(ancora,hiddenAncoraNaGPU ? nullptr : anterior_.data(),posicao-1,3);
            // Em lote B2..B4, só substitui propostas por Lookup com N-gram longo de altíssima confiança (N >= 7).
            if(!forcado && !passoSolo_ && adaptativoB1_ && lookupCooldown_==0) {
                const auto lk3=buscar_lookup_ngram(historicoTokens_,ancora,3,lookupMinNgramLote_,8,vocab_);
                if(lk3.encontrou && lk3.quantidade>=3) {
                    propostas={lk3.propostas[0],lk3.propostas[1],lk3.propostas[2]};
                    usouLookupPasso=true;
                    ++statLookupHits_;
                }
            }
        }
        const double drafts_ms=ms_desde(t_drafts),drafts_GPU_ms=loteDecode_->ultimo_GPU_ms();
        // REDRAFT-FUNDIDO: registro dos drafts concluídos aqui (o antecipar deste passo troca o valor do membro).
        const int32_t fundidoNoPasso=redraftFundidoPasso_;
        std::vector<int64_t> entradas{ancora,propostas[0],propostas[1],propostas[2]};
        aplicar_forcado(entradas,forcado);
        const bool publicarNoVerify=!forcado && limite==4;
        // HIDDEN-NA-GPU: com os drafts unidos, o hidden do verify fica na GPU e a linha n − 1 vai direto para eles.
        const bool hiddenNaGPU=unidos_!=nullptr;
        const auto t_verify=std::chrono::steady_clock::now();
        verificar_em_lote(entradas,posicao,publicarNoVerify,!hiddenNaGPU,entradasAntecipadas);
        const double verify_ms=ms_desde(t_verify),verify_GPU_ms=loteDecode_->ultimo_GPU_ms(),verify_engram_ms=engram_ms_;
        const std::vector<int32_t> greedy(area.verify_argmax,area.verify_argmax+AreaFixadaDecodeMTP::LINHAS_VERIFY);
        for(size_t j=0;j<greedy.size();++j) validar_escolha(greedy[j],posicao+int32_t(j));
        const int32_t bonus=area.verify_bonus;
        std::vector<int32_t> saidas(area.verify_saidas,area.verify_saidas+AreaFixadaDecodeMTP::LINHAS_VERIFY);
        const int32_t n=conferir_CORPO64(entradas,greedy,bonus,saidas,limite,forcado);
        if(usouLookupPasso) {
            statLookupAceitos_+=uint64_t(bonus);
            lookupCooldown_=(bonus==0) ? 1 : 0;
        } else if(lookupCooldown_>0) {
            --lookupCooldown_;
        }
        streakAlta_=(bonus==3) ? (streakAlta_+1) : 0;
        if(dflash2B1_) {
            if(!forcado && (passoSolo_ || dflash2TapsEmLote_)) {
                if(!passoSolo_) dflash2B1_->sair_ativo_sem_penalidade();
                dflash2B1_->injetar_contexto_pos_verify(posicao,n);
                dflash2B1_->registrar_passo_mtp3();
            } else {
                dflash2B1_->notificar_lacuna_contexto(posicao+n);
                if(!forcado) dflash2B1_->registrar_passo_mtp3();
            }
        }
        if(hiddenNaGPU) linhaAnteriorNaGPU_=n-1;
        else {
            std::copy_n(area.verify_hidden+size_t(n-1)*LARGURA_HIDDEN,LARGURA_HIDDEN,anterior_.begin());
            linhaAnteriorNaGPU_=-1;
        }
        const auto t_redraft=std::chrono::steady_clock::now();
        // REDRAFT-FUNDIDO: com o programa juntado de n − 1 linhas e a âncora seguinte na linha n − 1 do verify, o
        // re-draft fica adiado para o lançamento dos drafts seguintes (ou avulso, antes de outro uso do lote).
        const bool adiar=n>1 && hiddenNaGPU && unidosRedraft_.count(uint32_t(n-1));
        if(n>1) for(int32_t j=0;j<n-1;++j) {
            area.redraft_tokens[j]=int32_t(entradas[size_t(j+1)]);
            area.redraft_comprimentos[j]=posicao+j;
        }
        if(!publicarNoVerify || (n>1 && !adiar)) enfileirar_no_lote([&] {
            if(!publicarNoVerify) {
                area.publicacao_bonus=n-1;
                enfileirar_etapa({EtapaLote::Tipo::PUBLICACAO},false);
            }
            if(n>1 && !adiar) enfileirar_etapa({EtapaLote::Tipo::REDRAFT,0,n-1},false);
        });
        if(adiar) {
            (void)conferir_redraft_mtp(area.redraft_tokens,area.redraft_comprimentos,size_t(n-1),executoresRedraft_);
            redraftAdiado_=n-1;
        }
        const double redraft_ms=ms_desde(t_redraft);
        auto r=fechar_passo_mtp(entradas,greedy,bonus,std::move(saidas),n,posicao,limite,forcado);
        antecipar_drafts_seguintes(r,limite,forcado);
        std::fprintf(stderr,"mtp tempos posicao=%d aceitos=%d comprometidos=%d drafts_ms=%.3f drafts_lote_GPU_ms=%.3f "
                     "pendente_anterior=%d verify_ms=%.3f verify_lote_GPU_ms=%.3f verify_engram_ms=%.3f publicacao=%s "
                     "redraft_ms=%.3f redrafts=%d passo_ms=%.3f relancamentos_tf=%u hidden_ancora=%s "
                     "drafts_antecipados=%d antecipa_seguinte=%d redraft_fundido=%d redraft_adiado=%d "
                     "entradas_verify=%s engram_verify=fluxo token_verify=%s modo=lote%s\n",
                     posicao,bonus,n,drafts_ms,drafts_GPU_ms,pendenteAnterior ? 1 : 0,verify_ms,verify_GPU_ms,
                     verify_engram_ms,publicarNoVerify ? "lote_verify" : "lote_redraft",redraft_ms,n-1,ms_desde(t_passo),
                     relancamentos_passo_,hiddenAncoraNaGPU ? "GPU" : "HOST",antecipados ? 1 : 0,
                     antecipados_.ativos ? 1 : 0,fundidoNoPasso,adiar ? n-1 : 0,
                     entradasAntecipadas ? "antecipadas" : "lote",token_verify_imediato(a4_) ? "imediato" : "copia",
                     marca_sequencia_stderr());
        return r;
    }
    /**
     * DRAFTS-ANTECIPADOS: enfileira os drafts unidos do passo seguinte atrás do re-draft adiado, fecha o lote e o envia
     * à GPU antes de a resposta sair; começa também a leitura Engram da âncora seguinte.
     *
     * @param gerados ids da resposta deste passo (o último é a âncora seguinte)
     * @param limite limite pedido neste passo
     * @param forcado nullptr no serve; no replay forçado não antecipa
     * @return void
     * @throws std::runtime_error enfileiramento ou fechamento recusado (o lote é concluído antes de relançar)
     * @llmdoc A âncora (o último id gerado, que o condutor manda de volta) e a posição (proxima_) do passo seguinte já
     *   são conhecidas aqui, e os drafts dependem só delas, da linha n − 1 do hidden do verify (na GPU,
     *   HIDDEN-NA-GPU) e do KV do draft, que o re-draft adiado deixa pronto antes deles na mesma fila: são o mesmo
     *   lançamento, com as mesmas entradas, que o mtp_em_lote seguinte enfileiraria. Só a linha `mtp` com essa âncora e
     *   posição os consome (concluir_drafts); qualquer outra conclusão os audita e descarta (concluir_lote_decode), e os
     *   slots do KV do draft que eles gravaram (comprimento..comprimento+2, além do comprometido) são regravados pelo
     *   draft de mesmo comprimento antes de qualquer leitura, como os das propostas rejeitadas. Não antecipa: sem
     *   drafts unidos ou sem a linha do verify na GPU, no replay forçado, quando o passo seguinte seria transição M1
     *   (transicao_m1) ou no fim provável da geração (limite < 4 todo comprometido, que no condutor zera o restante, ou
     *   EOS do n-gram na resposta), onde só gastaria GPU antes da linha `fim`.
     *   ENTRADAS-VERIFY-ANTECIPADAS: depois do fechamento, as entradas do verify desta âncora que não dependem das
     *   propostas (comprimentos, contexto e inícios do Engram, controles GDN, todos já determinados pelo avancar deste
     *   passo) vão para a memória fixada e para a fila, atrás das leituras da auditoria: a conclusão dos drafts não as
     *   espera, e a GPU as copia enquanto o HOST confere as propostas e prepara o Engram. Nenhum lançamento entre elas
     *   e o verify as lê ou escreve (drafts e re-draft não tocam buffers do verify).
     */
    void antecipar_drafts_seguintes(const std::vector<int32_t>& gerados,int32_t limite,const Forcado* forcado) {
        if(forcado || !unidos_ || linhaAnteriorNaGPU_<0 || gerados.empty()) return;
        if(limite<4 && int32_t(gerados.size())==limite) return;
        for(const auto id:gerados) if(id==eos_) return;
        const auto transicao=transicao_m1(proxima_);
        if(transicao.cauda_contexto || transicao.anel_gdn) return;
        const int32_t ancora=gerados.back(),posicao=proxima_;
        // Frente G + DFlash2: se o próximo passo em B1 solo for usar T = 8 (DFlash2/streak) ou Lookup B1, não antecipa m1x3.
        if(passoSolo_ && adaptativoB1_) {
            int32_t lim_t8=0;
            const bool quer_t8=pode_adaptativo_t8(posicao,4,lim_t8);
            const bool df2_prox=dflash2B1_ && dflash2B1_->contexto_alinhado(posicao) &&
                                (dflash2B1_->usar_dflash2() || dflash2B1_->pode_ativar_passo(streakAlta_));
            if(quer_t8 && (streakAlta_>=adaptativoStreakLimiar_ || df2_prox)) return;
            if(lookupCooldown_==0) {
                const int32_t minNgramLk=quer_t8 ? min_ngram_lookup_b1()
                    : (amostragem_.ativa() ? lookupMinNgramLote_ : min_ngram_lookup_b1());
                const int32_t qtdMin=quer_t8 ? 7 : 3;
                const auto lk=buscar_lookup_ngram(historicoTokens_,ancora,qtdMin,minNgramLk,8,vocab_);
                if(lk.encontrou && lk.quantidade>=qtdMin) return;
            }
        }
        const bool pendente=loteDecode_->aberto() || redraftAdiado_>0;
        (void)enfileirar_drafts(ancora,nullptr,posicao-1,3);
        try {
            loteDecode_->fechar();
            // ENTRADAS-VERIFY-ANTECIPADAS: atrás das leituras da auditoria, fora da cerca dos drafts.
            preencher_entradas_verify(a4_,posicao);
            enfileirar_entradas_verify(a4_);
        }
        catch(...) {
            etapas_.clear();
            try { (void)loteDecode_->concluir(); } catch(...) {}
            origemHiddenUnidos_=0;
            throw;
        }
        antecipados_={true,ancora,posicao,pendente,true};
        if(a4_.b.engram()) a4_.ex.antecipar_engram_bloco({int64_t(ancora)},contexto_);
    }
public:
    /** Registra o executor adaptativo B1 (Frente G: verify T = 8 + drafts K = 7 + re-draft R ∈ {1..7}). */
    void registrar_adaptativo_b1(ExecutorAdaptativoB1Serve& ex) noexcept { adaptativoB1_=&ex; }
    /**
     * Registra o proponente paralelo nativo DFlash2 (MXFP4 + cabeça podada + histerese DFlash2 ↔ MTP3 + SWA-2048).
     * @param ex executor DFlash2 residente
     * @param taps_em_lote verdadeiro quando os executores verify J2..J4 que contêm a vaga 0 também capturam os 5 taps HC
     * @param janela_draft_prefill verdadeiro em B=1 com draft M16 para recortar `draft_prefill_bloco` à janela final
     */
    void registrar_dflash2(ExecutorDFlash2Serve& ex,bool taps_em_lote=false,bool janela_draft_prefill=false) noexcept {
        dflash2B1_=&ex;
        dflash2TapsEmLote_=taps_em_lote;
        dflash2JanelaDraftPrefill_=janela_draft_prefill;
    }
    /** Configura os limiares da Frente G (Prompt Lookup Drafting + Adaptive-K por confiança, sempre ativos com adaptativoB1_). */
    void configurar_frente_g(int32_t min_ngram,int32_t streak_limiar) noexcept {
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
    /** Configura a amostragem estocástica da requisição atual (repassando ao prefill grande). */
    void definir_amostragem(const megakernel::amostragem::ConfigAmostragemReq& cfg) noexcept {
        amostragem_=cfg;
        if(prefillGrande_) prefillGrande_->definir_amostragem(cfg);
    }
    /** @return bool requisições com `logprobs=<k>` aceitas nesta troca @llmdoc Os logits só saem do prefill grande. */
    bool aceita_logprobs() const noexcept { return prefillGrande_ != nullptr; }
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
         entrada_d_(exigir(ld,"global.argmax",4,1)),hidden_d_(exigir(ld,"global.hyper_connection_mixer.hyper_input",1,LARGURA_HIDDEN)),
         saida_d_(exigir(ld,"global.draft.d1",4,1)),
         residuo_d_(exigir(ld,"global.draft.d1.mtp.hyper_connection_mixer.hyper_input",1,LARGURA_HIDDEN)),
         comprimento_d_(exigir(ld,"global.draft.d1.qsa.comprimentos",4,1)),
         tokens_(exigir(l4,"mtp.tokens",4,4)),bonus_(exigir(l4,"mtp.num_bonus",4,1)),
         contexto_maximo_(contexto),cap_(cap),vocab_(vocab),eos_(eos) {
        if(cap<8 || cap_do_programa(l1)!=cap || cap_do_programa(l4)!=cap || vocab<=0)
            throw std::runtime_error("CAP/vocabulary incompatible with MTP");
        qsa_.preparar(contexto);validar_token(eos);
    }
    /**
     * Registra formas exatas do re-draft sobre os caches do draft principal.
     * @param executores mapas vivos M1/M2/M3 já admitidos pelo host HIP
     * @return void
     * @throws std::runtime_error configuração tardia, forma ausente ou ponteiro nulo
     * @llmdoc Não inventa custos nem usa M4 com padding para M2/M3.
     */
    void registrar_redraft(const std::map<uint32_t,ExecutorRedraftMTP*>& executores) {
        if (aberta_ || tabelas_ || !executoresRedraft_.empty() || executores.size() != 3)
            throw std::runtime_error("redraft registration outside the initialization phase");
        for (uint32_t m=1;m<=3;++m)
            if (!executores.count(m) || !executores.at(m)) throw std::runtime_error("exact redraft shape missing");
        executoresRedraft_ = executores;
    }

    /**
     * Liga a rota alvo grande, os oito prefixos causais do draft e as formas largas opcionais.
     * @param executor alvo externo com bancos previamente reservados
     * @param executores formas draft exatas M1..M8 sobre os mesmos caches, mais as formas largas (múltiplos de 8 de
     *   16 a 64) quando configuradas
     * @return void
     * @throws std::runtime_error fase, capacidade ou forma incompatível
     * @llmdoc Erro de uma forma não aciona fallback. A referência completa M1
     *   continua separada e não é substituída por estes prefixos de estado. As
     *   chaves acima de 8 viram formasLargasDraftPrefill_, que o planejador usa
     *   para juntar janelas M8 cheias; sem elas o plano é o de janelas M8.
     */
    void registrar_prefill_grande(ExecutorPrefillGrandeServe& executor,
        const std::map<uint32_t,ExecutorDraftPrefillMTP*>& executores) {
        if (aberta_ || tabelas_ || prefillGrande_ ||
            !executor.capacidade() || executor.capacidade()>uint32_t(contexto_maximo_))
            throw std::runtime_error("large MTP route incompatible with the context");
        for (uint32_t m=1;m<=8;++m)
            if (!executores.count(m) || !executores.at(m)) throw std::runtime_error("exact draft-prefill shape missing");
        std::vector<uint32_t> largas;
        for (const auto& [m,forma]:executores) {
            if (m<=8) continue;
            if (!forma_draft_prefill_valida(m) || !forma)
                throw std::runtime_error("wide draft-prefill shape outside the multiples of 8 up to 64");
            largas.push_back(m);
        }
        executoresDraftPrefill_ = executores;
        formasLargasDraftPrefill_ = std::move(largas);
        prefillGrande_ = &executor;
    }

    /**
     * Liga o lote assíncrono do draft-prefill às formas já registradas.
     * @param lote lote do dispositivo, vivo durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, lote repetido ou rota grande ainda não registrada
     * @llmdoc Escolha de configuração, não fallback: sem esta chamada o draft-prefill
     *   segue síncrono por microjanela (caminho da prova e do perfil395 amostrado).
     */
    void registrar_lote_draft_prefill(LoteDraftPrefillMTP& lote) {
        if (aberta_ || tabelas_ || loteDraftPrefill_ || !prefillGrande_ || executoresDraftPrefill_.size() < 8)
            throw std::runtime_error("draft-prefill batch registered outside the initialization phase");
        loteDraftPrefill_ = &lote;
    }

    /**
     * DRAFT-PREFILL-BLOCO: liga o executor do caminho de bloco (draft_prefill_caminho=bloco).
     * @param executor executor dos kernels de bloco do prefill sobre os pesos MTP, vivo durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, rota grande ausente ou prova draft-prefill ativa
     * @llmdoc Escolha de configuração, não fallback: sem esta chamada o draft-prefill segue nas microjanelas do
     *   persistente, exatamente como antes. Com ela, concluir_draft_prefill_pendente manda estacionados e pendente
     *   só ao caminho de bloco (concluir_drafts_unidos com o executor trocado). No lote B4, uma chamada por laço de
     *   vaga, com o executor ligado aos caches do draft M1 daquela vaga.
     */
    void registrar_draft_prefill_bloco(ExecutorDraftPrefillBlocoMTP& executor) {
        if (aberta_ || tabelas_ || draftBloco_ || !prefillGrande_)
            throw std::runtime_error("draft-prefill block path registered outside the initialization phase");
        draftBloco_ = &executor;
    }

    /**
     * Liga os bancos onde os draft-prefill dos blocos intermediários do prompt ficam estacionados.
     * @param enderecos um banco GPU por draft-prefill estacionável, reservado antes do Engram
     * @param bytes capacidade de cada banco (≥ capacidade da rota grande · 10240 · 4)
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, rota grande ausente, banco nulo ou curto
     * @llmdoc Escolha de configuração, não fallback: sem esta chamada (ou com os bancos todos ocupados) o
     *   draft-prefill de cada bloco roda entre os blocos, como antes.
     */
    void registrar_residuos_draft_estacionado(const std::vector<uint64_t>& enderecos,uint64_t bytes) {
        if (aberta_ || tabelas_ || !prefillGrande_ || !residuosEstacionados_.empty() || enderecos.empty() ||
            bytes < uint64_t(prefillGrande_->capacidade()) * LARGURA_HIDDEN * sizeof(float))
            throw std::runtime_error("parked draft-prefill banks outside the initialization phase or too short");
        for (const uint64_t endereco : enderecos)
            if (!endereco || endereco % alignof(float)) throw std::runtime_error("null parked draft-prefill bank");
        residuosEstacionados_ = enderecos;
        bytesResiduoEstacionado_ = bytes;
    }

    /**
     * VAGA-SOZINHA (DIFF-8K-262K P2): libera ou bloqueia o estacionamento do draft-prefill pendente neste laço.
     * @param liberado verdadeiro deixa estacionar_draft_prefill_pendente usar os bancos registrados; falso o faz
     *   devolver false, e o chamador conclui o draft antes da chamada seguinte, como sem banco livre
     * @return void
     * @llmdoc Só estado HOST, sem efeito de dispositivo, chamável a qualquer momento. O padrão é liberado e o
     *   condutor de texto da E3 nunca chama. O lote justaposto com lote_estacionamento_sozinha registra os mesmos
     *   bancos em todos os laços e chama este método na tarefa de cada linha do prompt, antes do atender, liberando só
     *   a vaga que está sozinha: assim um banco nunca recebe o resíduo de duas vagas.
     */
    void liberar_estacionamento(bool liberado) noexcept { estacionamentoLiberado_ = liberado; }

    /**
     * KVPREFIXO: liga o banco do prefixo guardado (reaproveitamento do KV do prefixo entre requisições da mesma troca).
     * @param guarda banco reservado antes do Engram, vivo durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido ou rota grande ausente
     * @llmdoc Escolha de configuração, desligada por padrão: sem esta chamada guardar_prefixo e retomar_prefixo
     *   recusam, e toda requisição começa na posição 0 com os estados zerados, como antes.
     */
    void registrar_guarda_prefixo(GuardaPrefixoServe& guarda) {
        if (aberta_ || tabelas_ || guardaPrefixo_ || !prefillGrande_)
            throw std::runtime_error("prefix guard outside the initialization phase, repeated or without the large route");
        guardaPrefixo_ = &guarda;
    }

    /**
     * VISAO-PREFILL: liga o lado do dispositivo da entrada multimodal da vaga (imagem_linhas_max).
     * @param publicador bancos de origem, M-RoPE e vetores da vaga, vivos durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, registro repetido, sem rota grande ou sem o draft-prefill de bloco
     * @llmdoc Sem esta chamada definir_multimodal recusa toda imagem e o laço é o de antes. Exige o caminho de bloco do
     *   draft-prefill: as microjanelas do persistente leem o embedding pelo ID e não recebem vetores.
     */
    void registrar_multimodal(PublicadorMultimodalServe& publicador) {
        if (aberta_ || tabelas_ || publicadorMultimodal_ || !prefillGrande_ || !draftBloco_)
            throw std::runtime_error("multimodal input outside the initialization phase, repeated, without the large route or without "
                                     "block draft-prefill");
        publicadorMultimodal_ = &publicador;
    }

    /** @return bool imagens aceitas nesta troca (publicador registrado) @llmdoc Só leitura, para o protocolo do lote. */
    bool aceita_multimodal() const noexcept { return publicadorMultimodal_ != nullptr; }

    /**
     * VISAO-PREFILL + DFLASH2: diz se o `passo` sem MTP vai pelo executor grande em vez do programa M1 do persistente.
     * @return bool verdadeiro com gdn_mxfp4, imagens ou `logprobs` na requisição aberta, ou DFlash2 registrado
     * @llmdoc O programa M1 do persistente lê o embedding pelo ID, gira em posição escalar e não grava os 5 taps HC:
     *   numa requisição com imagens a cauda M1 iria sem vetor e com o M-RoPE errado perto da última imagem, e com
     *   DFlash2 uma transição M1 abriria lacuna no anel SWA-2048. Com imagens, gdn_mxfp4 ou DFlash2, todo `passo`
     *   (tanto no prompt quanto nas transições M1 de anel GDN/cauda do decode) vai pelo prefill grande (bloco de 1
     *   linha), preservando M-RoPE e os 5 taps HC sem lacuna. Com `logprobs`, idem: só o prefill grande grava os logits.
     */
    bool passo_pelo_prefill_grande() const noexcept {
        return prefillGrande_ && (gdnMxfp4_ || !multimodal_.vazia() || dflash2B1_ != nullptr || amostragem_.logprobs);
    }

    /**
     * VISAO-PREFILL: publica a entrada multimodal da requisição que a primeira linha do prompt vai abrir e a liga aos
     * executores do prefill grande e do draft-prefill de bloco.
     * @param requisicao imagens e prompt (vazia = texto puro: só desliga)
     * @param fonte fonte dos vetores, uma linha por token de imagem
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
        if (prefillGrande_) prefillGrande_->definir_multimodal(nullptr);
        if (draftBloco_) draftBloco_->definir_multimodal(nullptr);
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
        if (poolPaginas_) poolPaginas_->soltar_prefixo_local(vagaPool_);
    }

    /**
     * KVPREFIXO: guarda o prefixo [0, G) logo depois da linha do prompt que termina em G.
     * @param posicao G, múltiplo de 2048 e igual à próxima posição do laço
     * @param ids os G ids da requisição, na ordem
     * @return void
     * @throws std::runtime_error guarda não registrada, requisição fechada, posição fora do contrato, ids com outro
     *   tamanho, lote do decode aberto, draft pendente que não termina em G ou falha do dispositivo
     * @llmdoc Chamado pelo condutor de texto entre a resposta dessa linha e a leitura da linha seguinte, quando nenhuma
     *   operação de dispositivo da requisição está em voo (o executar volta cercado). O hash guardado é o
     *   fnv1a64_prefixo dos ids com a assinatura multimodal da requisição em G (igual ao fnv1a64_ids no texto puro),
     *   e a assinatura vai junto, para a retomada e a árvore Radix distinguirem imagens. O hidden da linha G − 1 vem do
     *   resíduo ainda cedido quando o draft-prefill da linha está pendente (linha intermediária, caminho do atender)
     *   ou do anterior_ já fechado pelo concluir (última linha do prompt, caminho do rodar). Nada muda na sequência de
     *   lançamentos da requisição atual: a cópia só lê os estados, com o dispositivo parado.
     */
    void guardar_prefixo(int32_t posicao,const std::vector<int32_t>& ids) {
        if (!guardaPrefixo_ || !aberta_ || posicao<=0 || posicao%SUBBLOCO_PREFIXO_GUARDADO || posicao!=proxima_ ||
            ids.size()!=size_t(posicao))
            throw std::runtime_error("prefix guard outside the contract (registration, open request, position or ids)");
        if (loteDecode_ && loteDecode_->aberto()) throw std::runtime_error("prefix guard with the decode batch open");
        PrefixoGuardado novo;
        novo.anterior.assign(LARGURA_HIDDEN,0.0f);
        if (draftPendente_.ativo) {
            if (draftPendente_.posicao+int32_t(draftPendente_.tokens)!=posicao || !draftPendente_.tokens)
                throw std::runtime_error("prefix guard with a pending draft-prefill that does not end at the saved position");
            prefillGrande_->ler_linha_hidden(uint32_t(draftPendente_.tokens-1),novo.anterior.data(),LARGURA_HIDDEN);
        } else {
            materializar_anterior();
            novo.anterior = anterior_;
        }
        guardaPrefixo_->guardar();
        novo.posicao = posicao;
        novo.ids = ids;
        novo.assinatura = multimodal_.assinatura(uint32_t(posicao));
        novo.fnv = fnv1a64_prefixo(ids, novo.assinatura);
        novo.contexto = contexto_;
        for (const auto& camada : a1_.gdn.camadas) novo.controles.push_back(camada.estado);
        if (poolPaginas_) poolPaginas_->fixar_prefixo_local(vagaPool_,uint32_t(posicao/int32_t(QSA_TOKENS_PAGINA)));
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
        if (!guardaPrefixo_ || aberta_ || zeragemAdiadaPendente_ || draftPendente_.ativo || !estacionados_.empty())
            throw std::runtime_error("radix resume outside the contract (registration, open request or pending work)");
        if (!externo.posicao || externo.ids.size() != size_t(externo.posicao))
            throw std::runtime_error("radix resume with incomplete metadata");
        concluir_lote_decode();
        materializar_anterior();
        for (auto* a:{&a1_,&a4_}) a->gdn.preparar(a->ls,int32_t(a->b.M),cap_);
        for (auto& [m,a]:formas_prefill_) a->gdn.preparar(a->ls,int32_t(m),cap_);
        if (a1_.gdn.camadas.size()!=externo.controles.size())
            throw std::runtime_error("radix GDN controls with another layer count");
        for (size_t i=0;i<externo.controles.size();++i) {
            if (a1_.gdn.camadas[i].estado.size()!=externo.controles[i].size())
                throw std::runtime_error("radix GDN controls with another request count");
            a1_.gdn.camadas[i].estado = externo.controles[i];
        }
        sincronizar_gdn(a4_,a1_);
        for (auto& [m,a]:formas_prefill_) { (void)m; sincronizar_gdn(*a,a1_); }
        if (!tabelas_) publicar_tabelas();
        alcanceAberto_ = alcanceProximo_;
        alcanceProximo_ = 0;
        contexto_ = externo.contexto;
        proxima_ = externo.posicao;
        aberta_ = true;
        ++contagem_.requisicoes;
        anterior_ = externo.anterior;
        linhaAnteriorNaGPU_ = -1;
        cabecaTextoPendente_ = bool(cabecaTexto_);
        promptTexto_.clear();
        if (cabecaTextoPendente_) promptTexto_.assign(externo.ids.begin(),externo.ids.end());
        historicoTokens_.assign(externo.ids.begin(),externo.ids.end());
        filaVerificada_.limpar();
        streakAlta_=0;
        lookupCooldown_=0;
        if(dflash2B1_) dflash2B1_->resetar_requisicao();
        prefixo_ = PrefixoGuardado{};
        std::fprintf(stderr,"prefix_KV resumed_radix position=%d fnv=%016llx request=%llu\n",externo.posicao,
                     (unsigned long long)externo.fnv,(unsigned long long)(contagem_.requisicoes-1));
        std::fflush(stderr);
    }

    /**
     * KVPREFIXO: abre a requisição seguinte a partir do prefixo guardado, no lugar do abrir da posição 0.
     * @param posicao G pedido pelo cliente (linha `retomar`)
     * @param fnv fnv1a64_ids dos G ids do prompt da requisição, calculado pelo cliente
     * @return void
     * @throws std::runtime_error guarda não registrada, requisição aberta, draft ou zeragem pendentes, prefixo
     *   ausente, posição ou hash diferentes do guardado, controles GDN de outra forma ou falha do dispositivo
     * @llmdoc O mesmo que abrir() faz, menos a zeragem dos estados: prepara os controles de todas as formas, põe no
     *   alvo M1 os controles guardados e os copia para o verify e as formas de prefill, restaura o banco do
     *   dispositivo (GDN, conv, PLE e rascunho do MoE do alvo) e devolve o contexto n-gram, o hidden anterior, a
     *   próxima posição G e os ids (cauda guiada da cabeça podada). Os caches da QSA do alvo e do draft não são
     *   zerados: as linhas abaixo de G são as do prefixo; as de cima, de requisições anteriores, são reescritas antes
     *   de lidas. O rascunho do MoE do draft fica como está, como entre dois blocos de uma requisição. Com
     *   lote_zeragem=alcance, consome o alcance do `entrar` só para a conferência dos passos (nada é zerado aqui).
     */
    void retomar_prefixo(int32_t posicao,uint64_t fnv) {
        if (!guardaPrefixo_ || aberta_ || zeragemAdiadaPendente_ || draftPendente_.ativo || !estacionados_.empty())
            throw std::runtime_error("prefix resume outside the contract (registration, open request or pending work)");
        if (!prefixo_.posicao || posicao!=prefixo_.posicao || fnv!=prefixo_.fnv)
            throw std::runtime_error("resume outside the saved prefix: position or ids hash differ");
        concluir_lote_decode();
        materializar_anterior();
        for (auto* a:{&a1_,&a4_}) a->gdn.preparar(a->ls,int32_t(a->b.M),cap_);
        for (auto& [m,a]:formas_prefill_) a->gdn.preparar(a->ls,int32_t(m),cap_);
        if (a1_.gdn.camadas.size()!=prefixo_.controles.size())
            throw std::runtime_error("saved GDN controls with another layer count");
        for (size_t i=0;i<prefixo_.controles.size();++i) {
            if (a1_.gdn.camadas[i].estado.size()!=prefixo_.controles[i].size())
                throw std::runtime_error("saved GDN controls with another request count");
            a1_.gdn.camadas[i].estado = prefixo_.controles[i];
        }
        sincronizar_gdn(a4_,a1_);
        for (auto& [m,a]:formas_prefill_) { (void)m; sincronizar_gdn(*a,a1_); }
        if (poolPaginas_) poolPaginas_->preparar_vaga_prefixo_local(vagaPool_,alcanceProximo_/uint32_t(QSA_TOKENS_PAGINA));
        guardaPrefixo_->restaurar();
        if (!tabelas_) publicar_tabelas();
        alcanceAberto_ = alcanceProximo_;
        alcanceProximo_ = 0;
        contexto_ = prefixo_.contexto;
        proxima_ = posicao;
        aberta_ = true;
        ++contagem_.requisicoes;
        anterior_ = prefixo_.anterior;
        linhaAnteriorNaGPU_ = -1;
        cabecaTextoPendente_ = bool(cabecaTexto_);
        promptTexto_.clear();
        if (cabecaTextoPendente_) promptTexto_.assign(prefixo_.ids.begin(),prefixo_.ids.end());
        historicoTokens_.assign(prefixo_.ids.begin(),prefixo_.ids.end());
        filaVerificada_.limpar();
        streakAlta_=0;
        lookupCooldown_=0;
        if(dflash2B1_) dflash2B1_->recuar_swa(posicao);
        std::fprintf(stderr,"prefix_KV resumed position=%d fnv=%016llx request=%llu\n",posicao,
                     (unsigned long long)fnv,(unsigned long long)(contagem_.requisicoes-1));
        std::fflush(stderr);
    }

    /**
     * Declara o alcance da próxima requisição da vaga (lote_zeragem=alcance), a partir do `entrar` do lote.
     * @param total tokens do prompt declarados
     * @param maximo tokens de saída declarados
     * @return void
     * @throws std::runtime_error requisição aberta ou os de calcular_alcance_zeragem
     * @llmdoc Só estado HOST, como o `entrar`: nada toca o dispositivo. O abrir ou o retomar_prefixo seguinte consome
     *   o valor; uma recusa da primeira linha deixa o valor para o próximo `entrar`, que o reescreve. Quando o
     *   alcance chega ao contexto, fica 0 e a requisição zera os buffers inteiros, como sem a opção.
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
     * Registra o pool paginado compartilhado de KV QSA para esta vaga (Fase 3, δ = 0).
     * @param pool instância gerenciadora do pool compartilhado
     * @param vaga índice da vaga no lote
     * @return void
     * @throws std::runtime_error se chamado com requisição aberta ou após publicar_tabelas
     */
    void registrar_pool_paginas(PoolPaginasQSAServe& pool,uint32_t vaga) {
        if(aberta_ || tabelas_) throw std::runtime_error("QSA page pool registered outside the initialization phase");
        poolPaginas_=&pool;
        vagaPool_=vaga;
    }

    /**
     * Liga o lote do decode MTP: drafts encadeados, verify com publicação e re-draft adiado numa fila só.
     * @param lote lote do dispositivo com a memória fixada, vivo durante o laço
     * @return void
     * @throws std::runtime_error fase tardia, lote repetido, re-draft não registrado, entrada que o lote precisa
     *   escrever fora de `entrada` própria ou forma do verify maior que a memória fixada
     * @llmdoc Escolha de configuração, não fallback: sem esta chamada o decode segue síncrono por lançamento (cabeça
     *   draft externa e perfil amostrado exigem esse caminho). As conferências de contrato saem aqui, antes do pronto,
     *   para nenhuma recusa aparecer no meio de uma requisição.
     */
    void registrar_lote_decode(LoteDecodeMTP& lote) {
        if(aberta_ || tabelas_ || loteDecode_ || executoresRedraft_.size()!=3)
            throw std::runtime_error("MTP decode batch registered outside the initialization phase or without re-draft");
        std::vector<const Ligacao*> escritas{&entrada_d_,&hidden_d_,&comprimento_d_,a4_.b.token};
        for(const auto* opcional:{a4_.b.token_i64,a4_.b.engram_contexto,a4_.b.engram_inicios})
            if(opcional) escritas.push_back(opcional);
        escritas.insert(escritas.end(),a4_.b.comprimentos.begin(),a4_.b.comprimentos.end());
        for(const auto* l:escritas)
            if(l->categoria!="entrada" || !l->proprio || termina_com(l->nome,".qsa.tabela"))
                throw std::runtime_error("batched decode requires its own input: "+l->nome);
        if(a4_.b.M!=AreaFixadaDecodeMTP::LINHAS_VERIFY || a4_.b.token->elementos>AreaFixadaDecodeMTP::MAXIMO_TOKEN ||
           a4_.b.argmax->elementos!=AreaFixadaDecodeMTP::LINHAS_VERIFY)
            throw std::runtime_error("verify shape outside the batched decode pinned memory");
        loteDecode_ = &lote;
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
     * Liga a cauda guiada pelo texto da cabeça podada dos drafts unidos (CABECA-PODADA-DRAFT, draft_selecao_texto).
     * @param f callback do host que recebe os tokens do prompt e refaz a cauda (síncrono, com conferência)
     * @return void
     * @throws std::runtime_error fora da fase de inicialização, sem drafts unidos ou registro repetido
     * @llmdoc O laço só anota os tokens das linhas bloco/passo da requisição e chama f uma vez, no primeiro
     *   mtp/forcar; quem decide o conjunto e copia os pesos é o host.
     */
    void registrar_cabeca_texto(std::function<void(const std::vector<int32_t>&)> f) {
        if(aberta_ || !unidos_ || cabecaTexto_ || !f)
            throw std::runtime_error("guided draft head tail registered outside initialization or without joined drafts");
        cabecaTexto_=std::move(f);
    }
    void registrar_drafts_unidos(const std::vector<Ligacao>& ls,ExecutorServe& ex) {
        if(aberta_ || tabelas_ || unidos_)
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
        for(const auto* l:escritas)
            if(l->categoria!="entrada" || !l->proprio || termina_com(l->nome,".qsa.tabela"))
                throw std::runtime_error("joined drafts require their own input: "+l->nome);
        size_t estados=0;
        for(const auto& l:ls) if(l.categoria=="estado") {
            const auto par=std::find_if(ld_.begin(),ld_.end(),[&](const Ligacao& d) { return d.nome==l.nome; });
            if(par==ld_.end() || par->categoria!="estado" || par->tipo!=l.tipo || par->elementos!=l.elementos)
                throw std::runtime_error("joined drafts state without a pair in draft M1: "+l.nome);
            ++estados;
        }
        if(!estados || estados!=size_t(std::count_if(ld_.begin(),ld_.end(),
                                                      [](const Ligacao& l) { return l.categoria=="estado"; })))
            throw std::runtime_error("joined drafts do not preserve the draft M1 state set");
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
     * @llmdoc Escolha de configuração do host, não fallback: sem esta chamada o re-draft vai avulso. Os nomes dos
     *   bindings dos drafts são os do draft-passo-m1x3; os do re-draft, os de gerar_programas.py (RENOMEAR). A
     *   identidade dos endereços (estados e as linhas do verify) é do host, como nos drafts unidos.
     */
    void registrar_drafts_unidos_redraft(uint32_t k,const std::vector<Ligacao>& ls,ExecutorServe& ex) {
        if(aberta_ || tabelas_ || !unidos_ || executoresRedraft_.size()!=3 || k<1 || k>3 || unidosRedraft_.count(k))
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
        for(const auto* l:escritas)
            if(l->categoria!="entrada" || !l->proprio || termina_com(l->nome,".qsa.tabela"))
                throw std::runtime_error("joined drafts with re-draft require their own input: "+l->nome);
        size_t estados=0;
        for(const auto& l:ls) if(l.categoria=="estado") {
            const auto par=std::find_if(ld_.begin(),ld_.end(),[&](const Ligacao& d) { return d.nome==l.nome; });
            if(par==ld_.end() || par->categoria!="estado" || par->tipo!=l.tipo || par->elementos!=l.elementos)
                throw std::runtime_error("joined drafts with re-draft state without a pair in draft M1: "+l.nome);
            ++estados;
        }
        if(!estados || estados!=size_t(std::count_if(ld_.begin(),ld_.end(),
                                                      [](const Ligacao& l) { return l.categoria=="estado"; })))
            throw std::runtime_error("joined drafts with re-draft do not preserve the draft M1 state set");
        unidosRedraft_.emplace(k,std::move(v));
    }

    /**
     * Conclui o lote pendente do decode (re-draft ou publicação adiados), se houver.
     * @return void
     * @throws std::runtime_error erro não relançável de qualquer lançamento do lote (latch, controle ou visitas), cerca
     *   ou TIMEOUT persistente depois dos relançamentos
     * @llmdoc Chamado antes de toda linha que não é `mtp`, no início do passo M1 e pelo host depois do protocolo:
     *   nenhum lote fica aberto sem conclusão auditada. Um TIMEOUT relançável refaz o pendente (concluir_lote). Sem
     *   lote registrado ou aberto, não faz nada. DRAFTS-ANTECIPADOS: drafts antecipados que nenhuma linha `mtp`
     *   consumiu são concluídos e auditados aqui junto com o pendente e descartados (linha `mtp drafts_antecipados
     *   descartados` no stderr); origemHiddenUnidos_ volta a 0 depois. REDRAFT-FUNDIDO: sem drafts antecipados, o
     *   re-draft adiado entra antes, avulso (liberar_redraft_adiado), como se tivesse ido para a fila no fim do passo;
     *   com eles, o re-draft já foi no lançamento juntado (o lote está fechado e nada mais entra nele).
     */
    void concluir_lote_decode() {
        if(!loteDecode_) return;
        if(antecipados_.ativos && redraftAdiado_)
            throw std::runtime_error("early drafts with a deferred re-draft outside the launch");
        if(!antecipados_.ativos) liberar_redraft_adiado();
        if(!loteDecode_->aberto()) return;
        if(antecipados_.ativos)
            std::fprintf(stderr,"mtp drafts_early discarded anchor=%d position=%d\n",antecipados_.ancora,
                         antecipados_.posicao);
        antecipados_={};
        try { concluir_lote("pendente"); }
        catch(...) { origemHiddenUnidos_=0;throw; }
        origemHiddenUnidos_=0;
    }

    /**
     * Registra uma forma de prefill antes da primeira requisição.
     *
     * @param ls ligações vivas durante o laço, com estados GPU já compartilhados pelo host
     * @param ex executor da forma
     * @return void
     * @throws std::runtime_error forma, CAP, Engram, hidden ou estado incompatível
     * @llmdoc Só M16/M32/M64; nenhuma alocação GPU ou alteração de estado aqui. O host confere também endereços.
     */
    void registrar_prefill(const std::vector<Ligacao>& ls,ExecutorServe& ex) {
        const auto b=achar_buffers_serve(ls);
        if(aberta_ || tabelas_ || (b.M!=16 && b.M!=32 && b.M!=64) || formas_prefill_.count(b.M) ||
           cap_do_programa(ls)!=cap_ || b.engram()!=a1_.b.engram() || b.slots_engram()!=a1_.b.slots_engram() ||
           b.estados.size()!=a1_.b.estados.size())
            throw std::runtime_error("prefill shape incompatible with the MTP loop");
        for(const auto* e:b.estados) {
            const auto it=std::find_if(a1_.b.estados.begin(),a1_.b.estados.end(),[&](const Ligacao* l) { return l->nome==e->nome; });
            if(it==a1_.b.estados.end() || (*it)->tipo!=e->tipo || (*it)->elementos!=e->elementos || (*it)->bytes!=e->bytes)
                throw std::runtime_error("prefill state incompatible with MTP: "+e->nome);
        }
        formas_prefill_.emplace(b.M,std::make_unique<Alvo>(Alvo{ls,ex,b,
            exigir(ls,"global.hyper_connection_mixer.hyper_input",1,uint64_t(b.M)*LARGURA_HIDDEN),{}}));
    }
    /**
     * Escreve, uma única vez, as tabelas de páginas da QSA do target M1, do verify M4, do draft e das formas de prefill.
     *
     * @return void
     * @throws std::runtime_error: tabelas já publicadas, requisição aberta ou escrita recusada pelo executor
     * @llmdoc A tabela é a identidade do contexto máximo (PaginasQSA::tabela_programa), sem dado de requisição. O
     *   mk_capturar lê e congela as tabelas, então o host chama aqui depois de registrar todas as formas e antes de
     *   capturar; depois disso nenhum registro de forma é aceito (tabelas_). Não zera estados.
     */
    void publicar_tabelas() {
        if(tabelas_ || aberta_) throw std::runtime_error("MTP tables published outside the initialization phase");
        if(!poolPaginas_) {
            iniciar_tabelas(a1_.ls,a1_.ex);iniciar_tabelas(a4_.ls,a4_.ex);iniciar_tabelas(ld_,ed_);
            if(unidos_) iniciar_tabelas(unidos_->ls,unidos_->ex);
            for(auto& [k,v]:unidosRedraft_) { (void)k;iniciar_tabelas(v->ls,v->ex); }
            for(auto& [m,a]:formas_prefill_) { (void)m;iniciar_tabelas(a->ls,a->ex); }
        }
        tabelas_=true;
    }
    /**
     * Atende uma linha do protocolo.
     * @param linha `bloco`, `passo`, `mtp`, `forcar` ou `fim`
     * @return std::string resposta da linha
     * @throws RecusaProtocolo linha que abriria uma requisição nova (requisição fechada) recusada pelas validações
     *   anteriores à abertura: leitura da linha, ordem e contexto, validar_token e validar_forma do executor grande
     *   (com validar_linha_M8B e as validações do plug E3)
     * @throws std::runtime_error linha fora do protocolo, da ordem ou do contexto, ou falha do dispositivo
     * @llmdoc Recusa limpa: com a requisição fechada (aberta_ falso), o `fim` anterior já concluiu o draft-prefill
     *   pendente, os estacionados, o lote do decode e o hidden na GPU (ou nada aconteceu ainda na troca), então os
     *   drenos do começo não fazem nada e as validações até abrir() não mudam estado; a falha delas sai como
     *   RecusaProtocolo, que o rodar responde com `recusado <motivo>`. Com a requisição aberta tudo continua fatal.
     *   Protocolo estrito; exceções encerram processo sem publicar resposta parcial. Uma linha `bloco` com
     *   draft-prefill pendente de um bloco grande estaciona esse draft (estacionar_draft_prefill_pendente), se há
     *   banco livre: o modo texto chama atender sem o rodar nos blocos intermediários do prompt, então o draft deles
     *   só roda depois da resposta do último bloco, fora do TTFT. Qualquer outra linha (ou sem banco) começa pelos
     *   estacionados e pelo pendente (o rodar já os executa depois de publicar a resposta; aqui cobre quem chama
     *   atender sem o rodar). Toda linha que não é `mtp` conclui antes o lote pendente do decode,
     *   inclusive `fim`: o erro de um re-draft adiado aparece antes de confirmar o fim da requisição; e traz para o
     *   HOST o hidden da âncora que tenha ficado na GPU (materializar_anterior), menos o `fim`, que só descarta a
     *   linha pendente: depois dele o anterior_ não é lido antes de o abrir zerá-lo ou de uma retomada sobrescrevê-lo
     *   (retomar_prefixo e retomar_prefixo_externo). Com a zeragem adiada ainda não
     *   executada (o executar do primeiro bloco falhou antes da camada 0), qualquer linha é recusada com logic_error.
     */
    /**
     * A1.7b + Onda 9B P9.1: atende diretamente uma linha `bloco` já parseada pelo protocolo do lote, sem reconstruir
     * string nem instanciar um segundo std::istringstream, omitindo finalHC + lm_head em blocos intermediários.
     *
     * @param posicao posição inicial do bloco
     * @param tokens_i32 tokens já validados em int32_t
     * @param pularCabeca true quando ainda restam tokens do prompt após este bloco (pula finalHC + lm_head)
     * @return std::string resposta `argmax <id>[ logprobs=...]` (ou `argmax omitido` quando `pularCabeca` pulou a cabeça)
     * @throws RecusaProtocolo / std::runtime_error exatamente as mesmas validações de atender("bloco ...")
     * @llmdoc A1.7b: elimina o duplo parsing de até 8.192 inteiros por linha `bloco` no lote B4 (δ = 0). Nos blocos
     *   intermediários sem cabeça (`id == -1`), responde explicitamente `argmax omitido` sem fabricar token 0.
     */
    std::string atender_bloco_parseado(int64_t posicao,const std::vector<int32_t>& tokens_i32,bool pularCabeca=false) {
        if(zeragemAdiadaPendente_)
            throw std::logic_error("deferred opening zeroing not executed; request without a fresh state");
        const bool recusavel=!aberta_;
        if(!(prefillGrande_ && estacionar_draft_prefill_pendente()))
            concluir_draft_prefill_pendente();
        concluir_lote_decode();materializar_anterior();
        std::vector<int64_t> tokens;
        tokens.reserve(tokens_i32.size());
        validar_recusavel(recusavel,[&] {
            const size_t limiteCap=prefillGrande_ ? prefillGrande_->capacidade() : 64;
            if(tokens_i32.size()>limiteCap)
                throw std::runtime_error("MTP block invalid or above the reservation");
            for(const int32_t tk:tokens_i32) {
                validar_token(int64_t(tk));
                tokens.push_back(int64_t(tk));
            }
            if(prefillGrande_) {
                if(tokens.empty() || posicao<0 || posicao>=contexto_maximo_ ||
                   int64_t(tokens.size())>int64_t(contexto_maximo_)-posicao ||
                   (aberta_ ? posicao!=proxima_ : posicao!=0))
                    throw std::runtime_error("large MTP block outside the context or the order");
                prefillGrande_->validar_forma(uint32_t(tokens.size()),posicao);
            } else if(!formas_prefill_.count(uint32_t(tokens.size())) || posicao<0 || posicao>=contexto_maximo_ ||
                      int64_t(tokens.size())>int64_t(contexto_maximo_)-posicao ||
                      (aberta_ ? posicao!=proxima_ : posicao!=0))
                throw std::runtime_error("MTP block outside the shape, context or order");
        });
        if(prefillGrande_) {
            if(!aberta_) abrir(true);
            anotar_prompt(tokens);
            const int32_t id=bloco_prefill_grande(tokens,int32_t(posicao),pularCabeca);
            if(!pularCabeca) {
                validar_token(id);
                return resposta_argmax_prefill(id);
            }
            if(id==-1) return "argmax omitido";
            validar_token(id);
            return "argmax "+std::to_string(id);
        }
        const auto it=formas_prefill_.find(uint32_t(tokens.size()));
        if(!aberta_) abrir();
        anotar_prompt(tokens);
        return "argmax "+std::to_string(bloco_prefill(*it->second,tokens,int32_t(posicao)));
    }

    std::string atender(std::string linha) {
        if(!linha.empty() && linha.back()=='\r') linha.pop_back();
        if(zeragemAdiadaPendente_)
            throw std::logic_error("deferred opening zeroing not executed; request without a fresh state");
        const bool recusavel=!aberta_;  ///< antes dos drenos: com a requisição fechada eles não fazem nada
        if(!(linha.compare(0,6,"bloco ")==0 && prefillGrande_ && estacionar_draft_prefill_pendente()))
            concluir_draft_prefill_pendente();
        if(linha.compare(0,4,"mtp ")!=0) {
            concluir_lote_decode();
            if(linha=="fim") linhaAnteriorNaGPU_=-1;
            else materializar_anterior();
        }
        if(linha=="fim") {
            if(statLookupHits_ || statAdaptT8Passos_) {
                std::fprintf(stderr,"front_g_summary lookup_hits=%llu lookup_accepted=%llu adapt_t8_steps=%llu "
                             "adapt_t8_tokens=%llu%s\n",
                             (unsigned long long)statLookupHits_,(unsigned long long)statLookupAceitos_,
                             (unsigned long long)statAdaptT8Passos_,(unsigned long long)statAdaptT8Tokens_,
                             marca_sequencia_stderr());
                statLookupHits_=statLookupAceitos_=statAdaptT8Passos_=statAdaptT8Tokens_=0;
            }
            aberta_=false;alcanceAberto_=0;totalRequisicao_=0;maximoRequisicao_=0;
            definir_amostragem({});
            if(poolPaginas_) poolPaginas_->liberar_vaga(vagaPool_);
            filaVerificada_.limpar();historicoTokens_.clear();streakAlta_=0;lookupCooldown_=0;
            if(dflash2B1_) dflash2B1_->encerrar_requisicao();
            limpar_multimodal();
            return "fim";
        }
        if(linha.compare(0,6,"bloco ")==0) {
            int64_t posicao=-1;
            std::vector<int64_t> tokens;
            validar_recusavel(recusavel,[&] {
                std::istringstream entrada(linha.substr(6));
                if(!(entrada>>posicao)) throw std::runtime_error("MTP block without a position");
                for(;;) {
                    entrada>>std::ws;if(entrada.eof()) break;
                    int64_t token=-1;
                    if(!(entrada>>token) || tokens.size()>=(prefillGrande_ ? prefillGrande_->capacidade() : 64))
                        throw std::runtime_error("MTP block invalid or above the reservation");
                    validar_token(token);tokens.push_back(token);
                }
                if (prefillGrande_) {
                    if (tokens.empty() || posicao<0 || posicao>=contexto_maximo_ ||
                        int64_t(tokens.size())>int64_t(contexto_maximo_)-posicao ||
                        (aberta_ ? posicao!=proxima_ : posicao!=0))
                        throw std::runtime_error("large MTP block outside the context or the order");
                    prefillGrande_->validar_forma(uint32_t(tokens.size()),posicao);
                } else if(!formas_prefill_.count(uint32_t(tokens.size())) || posicao<0 || posicao>=contexto_maximo_ ||
                          int64_t(tokens.size())>int64_t(contexto_maximo_)-posicao ||
                          (aberta_ ? posicao!=proxima_ : posicao!=0))
                    throw std::runtime_error("MTP block outside the shape, context or order");
            });
            if (prefillGrande_) {
                if (!aberta_) abrir(true);
                anotar_prompt(tokens);
                return resposta_argmax_prefill(bloco_prefill_grande(tokens,int32_t(posicao)));
            }
            const auto it=formas_prefill_.find(uint32_t(tokens.size()));  // forma, contexto e ordem já conferidos
            if(!aberta_) abrir();
            anotar_prompt(tokens);
            return "argmax "+std::to_string(bloco_prefill(*it->second,tokens,int32_t(posicao)));
        }
        if(linha.compare(0,7,"forcar ")==0) {
            // Replay forçado (contrato A16 do verify): `forcar <âncora> <posição> <p1> <p2> <p3> <n>` →
            // `forcado <num_bonus> <g0> <g1> <g2> <g3> <d1> <d2> <d3>` (argmax das 4 linhas e propostas do draft).
            long long t=-1,p=-1,q[3]={-1,-1,-1},n=-1;char resto=0;
            validar_recusavel(recusavel,[&] {
                if(std::sscanf(linha.c_str(),"forcar %lld %lld %lld %lld %lld %lld %c",&t,&p,&q[0],&q[1],&q[2],&n,&resto)!=6 ||
                   t<0 || t>INT32_MAX || p<1 || p>INT32_MAX || n<1 || n>4 || q[0]<0 || q[1]<0 || q[2]<0 ||
                   q[0]>INT32_MAX || q[1]>INT32_MAX || q[2]>INT32_MAX)
                    throw std::runtime_error("forcar line outside the protocol");
                if(!aberta_) throw std::runtime_error("forcar requires an M1 prefill in the same request");
            });
            if(int32_t(p)!=proxima_) throw std::runtime_error("position out of order in forcar");
            Forcado f;f.propostas={int32_t(q[0]),int32_t(q[1]),int32_t(q[2])};f.comprometidos=int32_t(n);
            preparar_cabeca_texto();
            (void)mtp(int32_t(t),int32_t(p),4,&f);
            std::string r="forcado "+std::to_string(f.bonus);
            for(auto g:f.greedy) r+=" "+std::to_string(g);
            for(auto d:f.drafts) r+=" "+std::to_string(d);
            return r;
        }
        const bool pedido_mtp=linha.compare(0,4,"mtp ")==0;
        int32_t token=0,posicao=0,limite=0;
        validar_recusavel(recusavel,[&] {
            if(pedido_mtp) {
                long long t=-1,p=-1,l=-1;char resto=0;
                if(std::sscanf(linha.c_str(),"mtp %lld %lld %lld %c",&t,&p,&l,&resto)!=3 || t<0 || t>INT32_MAX ||
                   p<1 || p>INT32_MAX || l<1 || l>4) throw std::runtime_error("MTP line outside the protocol");
                token=int32_t(t);posicao=int32_t(p);limite=int32_t(l);
                if(!aberta_) throw std::runtime_error("MTP requires an M1 prefill in the same request");
            } else {
                const auto p=ler_pedido(linha);token=p.token;posicao=p.posicao;
                if(!aberta_ && posicao!=0) throw std::runtime_error("request must start at zero");
            }
        });
        if(!pedido_mtp && !aberta_) abrir();
        // Frente G: entrega imediata (<0,01 ms) dos tokens já verificados e comprometidos pelo passo adaptativo T = 8.
        if(pedido_mtp && !filaVerificada_.tokens.empty() && token==filaVerificada_.ancoraEsperada &&
           posicao==filaVerificada_.posicaoEsperada) {
            const size_t k=std::min<size_t>(size_t(limite),filaVerificada_.tokens.size());
            std::vector<int32_t> entregues(filaVerificada_.tokens.begin(),filaVerificada_.tokens.begin()+k);
            filaVerificada_.tokens.erase(filaVerificada_.tokens.begin(),filaVerificada_.tokens.begin()+k);
            if(dflash2B1_ && !dflash2B1_->usar_dflash2()) dflash2B1_->registrar_passo_mtp3();
            if(filaVerificada_.tokens.empty()) {
                filaVerificada_.limpar();
                antecipar_drafts_seguintes(entregues,limite,nullptr);
            } else {
                filaVerificada_.ancoraEsperada=entregues.back();
                filaVerificada_.posicaoEsperada=posicao+int32_t(k);
            }
            std::string r="aceitos "+std::to_string(entregues.size());
            for(auto id:entregues) r+=" "+std::to_string(id);
            return r;
        }
        if(posicao!=proxima_) throw std::runtime_error("position out of order in MTP");
        if(!pedido_mtp) {
            if(passo_pelo_prefill_grande()) {
                if(!aberta_) abrir(true);
                anotar_prompt({int64_t(token)});
                return resposta_argmax_prefill(bloco_prefill_grande({int64_t(token)},posicao));
            }
            anotar_prompt({int64_t(token)});return "argmax "+std::to_string(passo(token,posicao));
        }
        preparar_cabeca_texto();
        const auto ids=mtp(token,posicao,limite);
        std::string r="aceitos "+std::to_string(ids.size());for(auto id:ids) r+=" "+std::to_string(id);
        return r;
    }
    /**
     * Atende requisições sucessivas até EOF.
     * @param entrada fluxo do protocolo
     * @param saida destino das respostas
     * @return LacoServe::Contagem contagem acumulada
     * @throws std::runtime_error os de atender (menos RecusaProtocolo) ou protocolo fechado
     * @llmdoc RecusaProtocolo do atender (requisição fechada, nada mudou) vira a resposta `recusado <motivo>`,
     *   conta em recusas() e o laço segue para a linha seguinte: o estado é o mesmo de antes da linha, então a
     *   próxima requisição pode chegar. Um flush por resposta. Depois do flush, e antes de ler a linha seguinte, executa os draft-prefill
     *   estacionados dos blocos anteriores e o pendente do último bloco grande (concluir_draft_prefill_pendente): o
     *   condutor recebe o argmax (no último bloco do prompt, o primeiro token) sem esperar o KV do draft, e na volta do rodar não há draft-prefill pendente nem resíduo cedido (o fim do lote do prefill
     *   grande o confere). Uma falha desse draft encerra o processo depois de a resposta já publicada, como o
     *   re-draft adiado. Não conclui o lote pendente do decode no fim (o host chama concluir_lote_decode depois do
     *   protocolo): o modo texto chama rodar uma vez por linha, e o re-draft adiado tem de atravessar a resposta.
     */
    LacoServe::Contagem rodar(std::istream& entrada,std::FILE* saida) {
        std::string linha;
        while(std::getline(entrada,linha)) {
            std::string r;
            try { r=atender(linha); }
            catch(const RecusaProtocolo& recusa) {
                responder_recusa(saida,recusa.what());
                ++recusas_;
                continue;
            }
            if(std::fprintf(saida,"%s\n",r.c_str())<0 || std::fflush(saida)) throw std::runtime_error("MTP protocol closed");
            depois_da_resposta();
        }
        return contagem_;
    }
    /**
     * O que roda depois de a resposta de uma linha ser publicada: carimbo da resposta e draft-prefill pendente.
     * @return void
     * @throws std::runtime_error os de concluir_draft_prefill_pendente (fatal, com a resposta já publicada)
     * @llmdoc O rodar chama depois do flush de cada resposta; o protocolo do lote justaposto (lote_justaposto.h)
     *   publica a resposta da vaga ele mesmo e chama este método na thread da vaga, antes da linha seguinte, para o
     *   draft-prefill de uma vaga nunca atravessar a linha de outra.
     */
    void depois_da_resposta() {
        instanteResposta_=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
        concluir_draft_prefill_pendente();
    }
    /**
     * Diz se há requisição aberta (prefill começado e `fim` ainda não atendido).
     * @return bool
     * @llmdoc Só leitura, para o protocolo do lote justaposto validar um `mtp_lote` antes de executar qualquer vaga.
     */
    bool requisicao_aberta() const noexcept { return aberta_; }
    /**
     * Instante HOST da última resposta publicada pelo rodar.
     * @return uint64_t ns do steady_clock logo depois do flush da resposta; 0 antes da primeira
     * @llmdoc Lido pelo condutor de texto do mk395_host para separar a resposta do draft-prefill que o rodar executa
     *   depois dela (carimbos entre o TTFT e o primeiro mtp). Só leitura; não muda o protocolo.
     */
    uint64_t instante_resposta_ns() const noexcept { return instanteResposta_; }
    /**
     * Linhas recusadas pelo rodar desde a construção.
     * @return uint64_t quantidade de respostas `recusado` publicadas pelo rodar
     * @llmdoc O condutor de texto do mk395_host compara antes e depois de cada rodar para saber se a linha foi
     *   recusada (a requisição continua fechada e o prompt não avançou). Só leitura.
     */
    uint64_t recusas() const noexcept { return recusas_; }
    /**
     * Ativa desvio de `passo` M1 para `prefillGrande_` quando GDN MXFP4 está ativo.
     *
     * @param ativo verdadeiro quando o residente carregou GDN em MXFP4
     * @return void
     * @llmdoc Impede captura ou execução de `decode-m1-conferencia` W8A16 sobre bancos MXFP4.
     */
    void configurar_gdn_mxfp4(bool ativo) noexcept { gdnMxfp4_ = ativo; }
private:
    bool gdnMxfp4_=false;                 ///< Modo -fast: desvia passo M1 para prefillGrande_ (W4A16 na DLL)
};

/**
 * Destino aceito por escrita ou cópia enfileirada no lote.
 *
 * @param l ligação do destino
 * @return bool `entrada` própria do programa que não seja tabela de páginas da QSA
 * @llmdoc Contrato comum do ExecutorHIP (mk395_host.cpp) e dos executores dedicados M16 (executor_verify_m16_hip.h e
 *   executor_draft_m16_hip.h). A `entrada` própria é banco do programa por mk_alocar, nunca mapeado nem peso; a
 *   `.qsa.tabela` só passa pelo `escrever`, cujo mk_escrever confere o congelamento das tabelas de páginas.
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
 * Confere uma cópia device→device enfileirada entre dois buffers do programa (`enfileirar_copia`).
 *
 * @param d ligação do destino
 * @param destino id do buffer de destino
 * @param o ligação da origem
 * @param origem id do buffer de origem
 * @param bytes bytes a copiar
 * @param prefixo começo da mensagem de erro, que diz o executor ("" no ExecutorHIP)
 * @return void
 * @throws std::runtime_error destino fora de destino_entrada_enfileiravel, origem peso, destino igual à origem, bytes
 *   nulos ou maiores que algum dos dois buffers
 */
inline void exigir_copia_enfileirada(const Ligacao& d,uint32_t destino,const Ligacao& o,uint32_t origem,uint64_t bytes,
                                     const char* prefixo) {
    if(!destino_entrada_enfileiravel(d) || o.categoria=="peso" || destino==origem || !bytes || bytes>d.bytes ||
       bytes>o.bytes)
        throw std::runtime_error(std::string(prefixo)+"queued copy outside the contract: "+o.nome+" -> "+d.nome);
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
 * @llmdoc A origem de uma cópia de entrada nunca é peso (mesmo contrato do exigir_copia_enfileirada).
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
