/**
 * Requisição multimodal no HOST do MK395: imagens declaradas no prompt, posições do M-RoPE por slot, origem dos
 * vetores e assinatura do prefixo reaproveitado (sem HIP, testável na CPU).
 *
 * Responsabilidades:
 * - guardar as imagens de uma requisição (slot inicial, grade T×H×W em tokens do LLM e hash do conteúdo) e conferi-las
 *   contra o tamanho do prompt;
 * - calcular as posições T, H e W do M-RoPE de cada slot do prompt como o `get_rope_index` da referência, deslocadas
 *   por requisição para o texto depois da última imagem ficar com as três posições iguais ao slot;
 * - dar a linha do vetor de imagem de cada slot (−1 no texto);
 * - dar a assinatura multimodal de um prefixo [0, G) e o hash FNV-1a do prefixo com ela (a chave do prefixo
 *   reaproveitado por vaga e da árvore Radix), igual ao hash só dos IDs quando não há imagem nem deslocamento.
 *
 * @package megakernel.host_win
 * @llmdoc Posições (modeling_qwen4_exp.py:2079-2170): o texto avança 1 por token com T = H = W; a imagem que começa na
 *   posição corrente c recebe T = c, H = c + linha e W = c + coluna (linha < H, coluna < W, em ordem de linha), e a
 *   posição corrente avança max(H, W) depois dela. A referência gira o decode por slot + rope_delta, com rope_delta =
 *   posição final − total. Aqui todas as posições do prompt são deslocadas por −rope_delta: a diferença entre as
 *   posições de quaisquer dois tokens (o que a atenção com RoPE enxerga) é a mesma da referência, e o texto depois da
 *   última imagem fica com posição = slot, o que o decode (persistente e verify) já faz. Custo: o KV do prompt depende
 *   do deslocamento da requisição inteira, então ele entra na assinatura do prefixo; dois prompts com as mesmas
 *   imagens antes de G mas deslocamentos diferentes não reaproveitam. O hash e a assinatura são o contrato com o
 *   servidor HTTP (fnv1a64_prefixo e, na fonte de prova `ids`, hash_fonte_ids; na fonte `pixels`, o CRC-32 dos pixels
 *   nos 32 bits baixos do hash, crc32_bytes), junto com a linha `imagem` do protocolo do lote (lote_justaposto.h).
 */
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "../native/gfx1151/visao/dimensoes_torre_visao.h"

namespace megakernel::host_win {

/** @llmdoc Tokens do texto que o prompt precisa ter depois da última imagem: o decode comprime o grupo de 4 tokens que
 *  começa até 3 slots antes do fim do prompt e gira pela posição do slot, que só vale para texto depois da última
 *  imagem. O template do modelo põe 6 (`<|vision_end|><|im_end|>\n<|im_start|>assistant\n`). */
constexpr uint32_t TEXTO_MINIMO_DEPOIS_DA_IMAGEM = 4;

/**
 * Tabela do CRC-32 IEEE refletido (polinômio 0xEDB88320), montada em tempo de compilação.
 * @return std::array<uint32_t,256> resto de cada byte
 * @throws Não lança.
 */
constexpr std::array<uint32_t,256> montar_tabela_crc32() {
    std::array<uint32_t,256> tabela{};
    for(uint32_t i=0;i<256;++i) {
        uint32_t c=i;
        for(int k=0;k<8;++k) c=(c&1u) ? 0xEDB88320u^(c>>1) : c>>1;
        tabela[i]=c;
    }
    return tabela;
}

/** @llmdoc Tabela única do crc32_bytes. */
inline constexpr std::array<uint32_t,256> TABELA_CRC32=montar_tabela_crc32();

/**
 * CRC-32 IEEE (o `zlib.crc32` do Python) de uma sequência de bytes.
 * @param dados bytes
 * @param n quantos
 * @return uint32_t CRC
 * @throws Não lança.
 * @llmdoc Fonte `pixels`: os 32 bits baixos do hash da imagem são o CRC-32 dos pixels BF16 que o servidor escreveu
 *   (motor/visao.py::_hash_conteudo), e o HOST os confere contra o CRC-32 dos bytes que leu da seção, então o hash que
 *   entra na assinatura e no fnv1a64_prefixo é função dos bytes lidos. Resposta conhecida: "123456789" → 0xCBF43926.
 */
inline uint32_t crc32_bytes(const uint8_t* dados,size_t n) {
    uint32_t c=0xFFFFFFFFu;
    for(size_t i=0;i<n;++i) c=TABELA_CRC32[(c^dados[i])&0xFFu]^(c>>8);
    return c^0xFFFFFFFFu;
}

/** @llmdoc Menor imagem que o servidor HTTP manda, em patches: a área mínima do processador (65.536 pixels,
 *  motor/visao.py::PIXELS_MINIMOS) dividida pela área do patch (256 pixels). */
constexpr uint64_t PATCHES_MINIMOS_IMAGEM_SERVIDOR=256;

/**
 * Teto das linhas preenchidas da atenção da torre para qualquer combinação de imagens do servidor que some até
 * `patches` patches.
 * @param patches patches da requisição (4·imagem_linhas_max)
 * @return uint64_t teto, múltiplo de TOKENS_ALINHAMENTO
 * @throws Não lança.
 * @llmdoc Argumento fechado. Cada imagem do servidor tem p patches com lados pares (p múltiplo de 4) e p ≥ m = 256, e
 *   a atenção preenche cada uma até o múltiplo de A = 128 acima: pad(p) = A·⌈p/A⌉. Em cada faixa (kA, (k+1)A] a
 *   razão pad(p)/p é máxima no menor p da faixa, e cai com k; como m é múltiplo de A, o máximo global é em p = m + 4:
 *   pad/p ≤ (m + A)/(m + 4) = 384/260 = 96/65. Então Σ pad(p_i) ≤ (96/65)·Σ p_i ≤ (96/65)·patches, e como a soma é
 *   múltipla de A, ela não passa de A·⌊⌊96·patches/65⌋/A⌋. O teto é atingido (com patches = 8192: 30 imagens de
 *   260 e uma de 392 dão 12.032), e a prova de CPU confere por busca exaustiva que nenhuma combinação o passa até
 *   16.384 patches. Imagens menores que m só chegam pelo protocolo cru e podem ser recusadas pela reserva.
 */
constexpr uint64_t preenchimento_atencao_maximo(uint64_t patches) {
    constexpr uint64_t A=uint64_t(torre_visao::TOKENS_ALINHAMENTO);
    constexpr uint64_t m=PATCHES_MINIMOS_IMAGEM_SERVIDOR;
    constexpr uint64_t passo=uint64_t(torre_visao::PATCHES_POR_TOKEN);
    static_assert(m%A==0, "a área mínima do servidor deixou de ser múltipla do alinhamento da atenção");
    return patches*(m+A)/(m+passo)/A*A;
}

/** Uma imagem do prompt, já na grade do LLM (depois do merge 2×2 da torre). */
struct ImagemRequisicao {
    uint32_t inicio=0;   ///< slot do primeiro token de imagem (o primeiro `<|image_pad|>`)
    uint32_t t=1;        ///< grade temporal (1 para imagem)
    uint32_t h=0;        ///< linhas da grade do LLM (grid_h / 2)
    uint32_t w=0;        ///< colunas da grade do LLM (grid_w / 2)
    uint64_t hash=0;     ///< hash do conteúdo da imagem, como o servidor o calcula
    /** @return uint32_t tokens da imagem (t·h·w) @llmdoc Sem estouro: conferir_imagens limita cada fator. */
    uint32_t tokens() const noexcept { return t*h*w; }
    /** @param o outra imagem @return bool campos iguais @llmdoc Igualdade de assinatura. */
    bool operator==(const ImagemRequisicao& o) const noexcept {
        return inicio==o.inicio && t==o.t && h==o.h && w==o.w && hash==o.hash;
    }
};

/**
 * Assinatura multimodal de um prefixo [0, G): o deslocamento do RoPE da requisição e as imagens que começam antes de G.
 * @llmdoc Vazia (deslocamento 0 e nenhuma imagem) num prompt de texto: o hash do prefixo é então o de sempre.
 */
struct AssinaturaMultimodal {
    int64_t deslocamentoRope=0;              ///< −rope_delta da requisição (0 sem imagem)
    std::vector<ImagemRequisicao> imagens;   ///< imagens com inicio < G, em ordem
    /** @return bool assinatura de texto puro @llmdoc Sem imagem e sem deslocamento. */
    bool vazia() const noexcept { return !deslocamentoRope && imagens.empty(); }
    /** @param o outra assinatura @return bool iguais @llmdoc Comparação exata. */
    bool operator==(const AssinaturaMultimodal& o) const noexcept {
        return deslocamentoRope==o.deslocamentoRope && imagens==o.imagens;
    }
};

/**
 * Diz se o prefixo [0, posicaoPai) guardado com a assinatura `pai` tem o mesmo KV que as mesmas linhas do prefixo de
 * assinatura `filho` (os IDs são conferidos à parte).
 * @param pai assinatura do prefixo mais curto
 * @param posicaoPai G do prefixo mais curto
 * @param filho assinatura do prefixo mais longo
 * @return bool mesmo deslocamento do RoPE e mesmas imagens começando antes de posicaoPai
 * @throws Não lança.
 * @llmdoc Usado pela árvore Radix para escolher o ancestral do qual um nó novo copia só o delta. No texto puro as duas
 *   são vazias e a resposta é verdadeira, como antes.
 */
inline bool assinatura_prefixa(const AssinaturaMultimodal& pai,uint32_t posicaoPai,const AssinaturaMultimodal& filho) {
    if(pai.deslocamentoRope!=filho.deslocamentoRope) return false;
    size_t k=0;
    for(const auto& imagem:filho.imagens) {
        if(imagem.inicio>=posicaoPai) break;
        if(k>=pai.imagens.size() || !(pai.imagens[k]==imagem)) return false;
        ++k;
    }
    return k==pai.imagens.size();
}

/**
 * Hash efetivo de uma imagem da fonte de prova `ids`: o hash declarado misturado aos IDs da fonte.
 * @param hashDeclarado hash da linha `imagem`
 * @param ids IDs da fonte, um por token de imagem, em ordem
 * @return uint64_t FNV-1a de 64 bits do hash declarado (uint64 little-endian) seguido dos IDs (int32 little-endian)
 * @throws Não lança.
 * @llmdoc Na fonte `ids` os vetores dependem só dos IDs, que o hash declarado não cobre: sem esta mistura, duas
 *   requisições com o mesmo hash e IDs de fonte diferentes compartilhariam o KV do prefixo. É este o hash que entra na
 *   assinatura e no fnv1a64_prefixo; o servidor que usa a fonte `ids` calcula o mesmo. A fonte da torre usará o hash
 *   do conteúdo da imagem, que o HTTP calcula.
 */
inline uint64_t hash_fonte_ids(uint64_t hashDeclarado,const std::vector<int64_t>& ids) {
    uint64_t h=0xcbf29ce484222325ull;
    /**
     * Acrescenta os n bytes little-endian de um valor ao hash.
     * @param valor valor sem sinal
     * @param bytes quantos bytes (4 ou 8)
     * @return void
     * @llmdoc FNV-1a byte a byte, o mesmo do fnv1a64_prefixo.
     */
    const auto somar=[&h](uint64_t valor,int bytes) {
        for(int b=0;b<bytes;++b) { h^=(valor>>(8*b))&0xFFu; h*=0x100000001b3ull; }
    };
    somar(hashDeclarado,8);
    for(const int64_t id:ids) somar(uint32_t(id),4);
    return h;
}

/**
 * Hash FNV-1a de 64 bits de um prefixo: os IDs (int32 little-endian) e, com assinatura não vazia, o marcador, o
 * deslocamento e as imagens.
 * @param ids IDs do prefixo [0, G)
 * @param assinatura assinatura multimodal do prefixo
 * @return uint64_t hash; igual a fnv1a64_ids(ids) com a assinatura vazia
 * @llmdoc Contrato com o servidor: depois dos bytes dos IDs, com a assinatura não vazia, entram os 4 bytes 0xFF
 *   (marcador, um ID impossível), o deslocamento em int64 little-endian e, por imagem em ordem, inicio, t, h e w em
 *   uint32 little-endian e o hash em uint64 little-endian, tudo no mesmo FNV-1a.
 */
inline uint64_t fnv1a64_prefixo(const std::vector<int32_t>& ids,const AssinaturaMultimodal& assinatura) {
    uint64_t h=0xcbf29ce484222325ull;
    /**
     * Acrescenta os n bytes little-endian de um valor ao hash.
     * @param valor valor sem sinal
     * @param bytes quantos bytes (4 ou 8)
     * @return void
     * @llmdoc FNV-1a byte a byte.
     */
    const auto somar=[&h](uint64_t valor,int bytes) {
        for(int b=0;b<bytes;++b) { h^=(valor>>(8*b))&0xFFu; h*=0x100000001b3ull; }
    };
    for(const int32_t id:ids) somar(uint32_t(id),4);
    if(assinatura.vazia()) return h;
    somar(0xFFFFFFFFull,4);
    somar(uint64_t(assinatura.deslocamentoRope),8);
    for(const auto& imagem:assinatura.imagens) {
        somar(imagem.inicio,4);somar(imagem.t,4);somar(imagem.h,4);somar(imagem.w,4);somar(imagem.hash,8);
    }
    return h;
}

/**
 * Imagens e prompt de uma requisição multimodal, com as contas que o HOST faz antes do prefill.
 * @llmdoc Montada pelo protocolo do lote (linhas `imagem` depois do `entrar`) e entregue ao laço da vaga na primeira
 *   linha do prompt. Só HOST; o dono HIP da vaga publica origem, posições e vetores no device.
 */
class RequisicaoMultimodal {
public:
    /**
     * Requisição vazia padrão (total zero), a da vaga livre.
     * @throws Não lança.
     * @llmdoc Não explícito para a vaga continuar inicializável por `Vaga{}`; acrescentar_imagem recusa total zero.
     */
    RequisicaoMultimodal() = default;

    /**
     * @param total tokens do prompt (o `<total>` do `entrar`)
     * @throws Não lança.
     * @llmdoc Sem imagens até acrescentar_imagem.
     */
    explicit RequisicaoMultimodal(uint32_t total) : total_(total) {}

    /** @return uint32_t tokens do prompt @llmdoc Só leitura. */
    uint32_t total() const noexcept { return total_; }
    /** @return const std::vector<ImagemRequisicao>& imagens em ordem @llmdoc Só leitura. */
    const std::vector<ImagemRequisicao>& imagens() const noexcept { return imagens_; }
    /** @return bool requisição sem imagem @llmdoc Texto puro: nada multimodal é publicado. */
    bool vazia() const noexcept { return imagens_.empty(); }
    /** @return uint32_t linhas de vetor de imagem (soma dos tokens das imagens) @llmdoc Só leitura. */
    uint32_t linhas_vetores() const noexcept {
        uint32_t soma=0;
        for(const auto& i:imagens_) soma+=i.tokens();
        return soma;
    }

    /**
     * Acrescenta uma imagem depois das já declaradas.
     * @param imagem imagem na grade do LLM
     * @return void
     * @throws std::runtime_error grade nula, vídeo (t ≠ 1), imagem que começa antes do fim da anterior, que passa do
     *   prompt ou que deixa menos de TEXTO_MINIMO_DEPOIS_DA_IMAGEM tokens de texto depois dela
     * @llmdoc Só valida e guarda; nada é calculado até o laço pedir as posições. Os limites de cada fator (até 2^15
     *   por eixo) evitam estouro em t·h·w.
     */
    void acrescentar_imagem(const ImagemRequisicao& imagem) {
        if(!total_) throw std::runtime_error("imagem numa requisição sem prompt declarado");
        if(imagem.t!=1) throw std::runtime_error("imagem com grade temporal diferente de 1 (vídeo fora do escopo)");
        if(!imagem.h || !imagem.w || imagem.h>32768u || imagem.w>32768u)
            throw std::runtime_error("imagem com grade fora de 1..32768 por eixo");
        const uint64_t fim=uint64_t(imagem.inicio)+uint64_t(imagem.h)*imagem.w;
        if(!imagens_.empty() && imagem.inicio<imagens_.back().inicio+imagens_.back().tokens())
            throw std::runtime_error("imagem sobreposta ou fora da ordem do prompt");
        if(fim+TEXTO_MINIMO_DEPOIS_DA_IMAGEM>total_)
            throw std::runtime_error("imagem passa do prompt ou sem "+std::to_string(TEXTO_MINIMO_DEPOIS_DA_IMAGEM)+
                                     " tokens de texto depois dela");
        imagens_.push_back(imagem);
    }

    /**
     * Deslocamento do RoPE da requisição: −rope_delta, somado às posições da referência.
     * @return int64_t total − posição final da referência (0 sem imagem; ≥ 0 com imagem)
     * @llmdoc Cada imagem avança a posição max(h, w) e ocupa h·w slots: deslocamento = Σ (h·w − max(h, w)).
     */
    int64_t deslocamento_rope() const noexcept {
        int64_t d=0;
        for(const auto& i:imagens_) d+=int64_t(i.tokens())-int64_t(std::max(i.h,i.w));
        return d;
    }

    /**
     * Posições T, H e W do M-RoPE de cada slot do prompt, já deslocadas.
     * @return std::vector<int32_t> [total][3]
     * @throws std::runtime_error posição acima de INT32_MAX
     * @llmdoc get_rope_index da referência mais deslocamento_rope(): texto (c, c, c) com c avançando 1; imagem
     *   (c, c + linha, c + coluna) e c += max(h, w) no fim. O último texto do prompt sai com as três iguais ao slot.
     */
    std::vector<int32_t> posicoes_rope() const {
        std::vector<int32_t> rope(size_t(total_)*3);
        const int64_t deslocamento=deslocamento_rope();
        int64_t corrente=0;
        uint32_t slot=0;
        /**
         * Grava as três posições de um slot.
         * @param t eixo T @param h eixo H @param w eixo W
         * @return void
         * @throws std::runtime_error posição fora de int32
         * @llmdoc Soma o deslocamento.
         */
        const auto gravar=[&](int64_t t,int64_t h,int64_t w) {
            const int64_t valores[3]={t+deslocamento,h+deslocamento,w+deslocamento};
            for(int e=0;e<3;++e) {
                if(valores[e]<0 || valores[e]>INT32_MAX) throw std::runtime_error("posição do M-RoPE fora de int32");
                rope[size_t(slot)*3+size_t(e)]=int32_t(valores[e]);
            }
            ++slot;
        };
        for(const auto& imagem:imagens_) {
            while(slot<imagem.inicio) { gravar(corrente,corrente,corrente);++corrente; }
            for(uint32_t linha=0;linha<imagem.h;++linha)
                for(uint32_t coluna=0;coluna<imagem.w;++coluna) gravar(corrente,corrente+linha,corrente+coluna);
            corrente+=std::max(imagem.h,imagem.w);
        }
        while(slot<total_) { gravar(corrente,corrente,corrente);++corrente; }
        return rope;
    }

    /**
     * Linha do vetor de imagem de cada slot do prompt.
     * @return std::vector<int32_t> [total]: −1 no texto; nas imagens, a linha na ordem das imagens e, dentro de cada
     *   uma, em ordem de linha da grade
     * @llmdoc A mesma ordem da saída da torre ([N_imagem, OCULTO] com as imagens concatenadas).
     */
    std::vector<int32_t> origens() const {
        std::vector<int32_t> origem(total_,-1);
        int32_t linha=0;
        for(const auto& imagem:imagens_)
            for(uint32_t k=0;k<imagem.tokens();++k) origem[imagem.inicio+k]=linha++;
        return origem;
    }

    /**
     * Assinatura multimodal do prefixo [0, G).
     * @param posicao G
     * @return AssinaturaMultimodal deslocamento da requisição e imagens com inicio < G (vazia sem imagem)
     * @llmdoc A imagem que cruza G entra inteira: o KV das linhas dela abaixo de G depende do conteúdo e da grade.
     */
    AssinaturaMultimodal assinatura(uint32_t posicao) const {
        AssinaturaMultimodal a;
        if(imagens_.empty()) return a;
        a.deslocamentoRope=deslocamento_rope();
        for(const auto& imagem:imagens_) if(imagem.inicio<posicao) a.imagens.push_back(imagem);
        return a;
    }

private:
    uint32_t total_=0;
    std::vector<ImagemRequisicao> imagens_;
};

/**
 * Confere a assinatura das imagens declaradas em [0, base) contra a do prefixo guardado que a requisição retoma.
 * @param requisicao imagens declaradas (inclusive as da fonte `prefixo`, que não trazem dado)
 * @param base G reaproveitado (0 = sem retomada: nada a conferir)
 * @param guardada assinatura do prefixo guardado (da vaga ou do nó Radix), nula se ele não existe
 * @return std::string vazio quando confere; senão o motivo da recusa
 * @throws Não lança.
 * @llmdoc Ponto único da conferência da primeira linha (ServeLoteJustapostoT::conferir_multimodal_primeira_linha),
 *   provado na CPU. É ela que garante que uma imagem `prefixo` (sem pixels) é a mesma que entrou no KV guardado: o hash
 *   declarado tem de ser o da assinatura guardada, que veio de uma imagem conferida quando o prefixo foi guardado.
 */
inline std::string conferir_assinatura_retomada(const RequisicaoMultimodal& requisicao,uint32_t base,
                                                const AssinaturaMultimodal* guardada) {
    if(!base) return {};
    if(!guardada || !(*guardada==requisicao.assinatura(base)))
        return "imagens declaradas diferentes das do prefixo reaproveitado";
    return {};
}

}  // namespace megakernel::host_win
