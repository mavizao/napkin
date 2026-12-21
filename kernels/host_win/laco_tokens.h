/**
 * PORTE-395 HOST-SERVE: estado por passo do laço de tokens do primeiro serve M = 1 greedy (sem HIP).
 *
 * Responsabilidades:
 * - KV paginado da QSA do contrato §9.qsahc (página de 16 tokens, uma tabela só na sequência, TAMANHO 0): tabela de
 *   páginas I32 e comprimentos I32 [M] (posição do token novo) de cada passo;
 * - protocolo de linha com o orquestrador Python (`runtime/serve_395.py`): `passo <token> <posicao>` entra,
 *   `argmax <id>` sai; `fim` encerra a requisição;
 * - argmax da saída da cabeça (o FP32 do vencedor decide; empate fica com o menor id).
 *
 * B = 1 e páginas físicas na ordem lógica (a página lógica i é a física i): com uma requisição por vez o cache da QSA
 * é reservado para o contexto máximo na carga e nunca se fragmenta.
 *
 * @package megakernel.host_win
 * @llmdoc O controle da GDN de cada passo é o `ControlesGDN` de estado_vaga_qwen_hip.h (T = 1, aceitos = 1 no decode e no
 *   prefill token a token). Espelho em Python: `runtime/serve_395.py::sequencia_passos`.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int32_t QSA_TOKENS_PAGINA = 16;

/**
 * KV paginado da QSA de uma requisição (B = 1, sequência).
 *
 * @llmdoc `paginas_maximas` vem do contexto máximo da carga (32768 tokens → 2048 páginas).
 */
struct PaginasQSA {
    int32_t paginas_maximas = 0;
    /**
     * Reserva o cache para o contexto máximo.
     *
     * @param contexto_maximo tokens máximos da requisição (prompt + gerados)
     * @return void
     * @throws std::runtime_error: contexto não positivo
     */
    void preparar(int32_t contexto_maximo) {
        if(contexto_maximo<=0) throw std::runtime_error("non-positive QSA maximum context");
        paginas_maximas=(contexto_maximo+QSA_TOKENS_PAGINA-1)/QSA_TOKENS_PAGINA;
    }
    /**
     * Páginas da tabela no passo do token na posição `posicao` (contexto = posicao tokens no cache, M = 1).
     *
     * @param posicao posição do token novo (0-based)
     * @return int32_t ⌈(posicao + 1) / 16⌉
     * @throws std::runtime_error: posição fora do contexto reservado
     */
    int32_t paginas(int32_t posicao) const {
        if(posicao<0) throw std::runtime_error("negative position in the QSA");
        int32_t n=(posicao+1+QSA_TOKENS_PAGINA-1)/QSA_TOKENS_PAGINA;
        if(n>paginas_maximas) throw std::runtime_error("position "+std::to_string(posicao)+" beyond the reserved QSA context");
        return n;
    }
    /**
     * Tabela de páginas I32 do passo (gravar no `Lii.qsa.tabela` antes do lançamento).
     *
     * @param posicao posição do token novo
     * @return std::vector<int32_t> página física de cada página lógica
     * @throws std::runtime_error: como `paginas`
     */
    std::vector<int32_t> tabela(int32_t posicao) const {
        std::vector<int32_t> t(size_t(paginas(posicao)));
        for(size_t i=0;i<t.size();++i) t[i]=int32_t(i);
        return t;
    }
    /**
     * Tabela inteira do binding `Lii.qsa.tabela` de um programa emitido para o contexto máximo (identidade, gravada
     * uma vez por requisição).
     *
     * @param elementos elementos I32 do binding da tabela no manifesto
     * @param posicao_maxima última posição que a requisição vai usar
     * @return std::vector<int32_t> identidade com `elementos` páginas
     * @throws std::runtime_error: binding menor que as páginas da posição máxima
     * @llmdoc Os corpos da QSA leem o comprimento do device (`qsahc_device.h`: preparar usa comprimentos[m], pontuar
     *   tira os grupos de (comprimentos[m] + 1) / 4); as páginas além do comprimento não são lidas.
     */
    std::vector<int32_t> tabela_programa(uint64_t elementos,int32_t posicao_maxima) const {
        if(elementos<uint64_t(paginas(posicao_maxima))) throw std::runtime_error("program QSA table smaller than the requested context");
        std::vector<int32_t> t(static_cast<size_t>(elementos));
        for(size_t i=0;i<t.size();++i) t[i]=int32_t(i);
        return t;
    }
    /**
     * Comprimentos I32 [1] do passo (gravar no `Lii.qsa.comprimentos`).
     *
     * @param posicao posição do token novo
     * @return std::vector<int32_t> {posicao}
     * @throws std::runtime_error: como `paginas`
     */
    std::vector<int32_t> comprimentos(int32_t posicao) const {
        paginas(posicao);
        return {posicao};
    }
};

/**
 * Argmax dos logits FP32 da cabeça (empate: menor id, como o `torch.argmax` da referência).
 *
 * @param logits logits do passo
 * @param n vocabulário
 * @return int32_t id vencedor
 * @throws std::runtime_error: vocabulário vazio
 */
inline int32_t argmax_logits(const float* logits,size_t n) {
    if(!n) throw std::runtime_error("argmax over an empty vocabulary");
    size_t m=0;
    for(size_t i=1;i<n;++i) if(logits[i]>logits[m]) m=i;
    return int32_t(m);
}

/**
 * Pedido de passo lido do orquestrador (`passo <token> <posicao>` ou `fim`).
 *
 * @llmdoc `fim` = true encerra a requisição (o host zera o estado na próxima).
 */
struct PedidoPasso { bool fim=false; int32_t token=0, posicao=0; };

/**
 * Interpreta uma linha do protocolo do orquestrador.
 *
 * @param linha linha sem o '\n'
 * @return PedidoPasso pedido lido
 * @throws std::runtime_error: linha fora do protocolo
 */
inline PedidoPasso ler_pedido(const std::string& linha) {
    PedidoPasso p;
    if(linha=="fim") { p.fim=true; return p; }
    long long tok=-1,pos=-1; char resto=0;
    if(std::sscanf(linha.c_str(),"passo %lld %lld %c",&tok,&pos,&resto)!=2 || tok<0 || pos<0 || tok>INT32_MAX || pos>INT32_MAX)
        throw std::runtime_error("line outside the serve protocol: "+linha);
    p.token=int32_t(tok);p.posicao=int32_t(pos);
    return p;
}
