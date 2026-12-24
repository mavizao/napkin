/**
 * DRAFT-PREFILL-BLOCO: planejamento HOST do draft-prefill MTP, sem HIP.
 *
 * Responsabilidades:
 * - dividir uma chamada do alvo em sub-blocos de 2048 linhas e, em cada um, montar as linhas contíguas (token, hidden,
 *   comprimento) do draft;
 * - declarar o executor de bloco (a implementação HIP fica em draft_prefill_bloco_hip.h);
 * - resolver, por nome, tipo, categoria e elementos exatos, os vínculos da camada MTP no manifesto do re-draft M1;
 * - dimensionar a arena (linhas por sub-bloco e sub-blocos por chamada).
 *
 * @package megakernel.host_win
 * @llmdoc Só HOST e só metadados: nenhum acesso à GPU, nenhuma estimativa de duração. O KV do draft não decide a saída
 *   greedy, que é a do verify.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "redraft_mtp.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/f3_qsahc/kv_fp8_e4m3fn.h"
#include "../native/gfx1151/prefill_grande/multimodal_prefill.h"

namespace megakernel::host_win {

/** @llmdoc Linhas de cada sub-bloco do alvo; o draft-prefill trata cada um como um bloco. */
constexpr uint32_t LINHAS_SUBBLOCO_DRAFT_PREFILL=2048;

/**
 * Linhas do draft-prefill de um sub-bloco.
 * @llmdoc Linha r: token tokens[r] e comprimento primeiro_comprimento + r. Com fronteira, a linha 0 lê o hidden anterior
 *   HOST e a linha r ≥ 1 o resíduo r − 1; sem ela (posição 0), a linha r lê o resíduo r e o primeiro token do bloco não
 *   tem draft. Os IDs vão em I64 porque o embedding do prefill (prefill_grande::expandir_embedding) os lê assim. Sem
 *   linhas: bloco de um token em p0.
 */
struct LinhasDraftPrefillBlocoMTP {
    std::vector<int64_t> tokens;     ///< ID original de cada linha, na ordem causal
    int32_t primeiro_comprimento=0;  ///< comprimento (posição antes do deslocamento RoPE +1) da linha 0
    bool fronteira=false;            ///< linha 0 lê o hidden anterior HOST; a linha r ≥ 1 lê o resíduo r − 1
};

/**
 * Draft-prefill de uma chamada do alvo, dividido em sub-blocos de 2048 linhas sobre o resíduo único da chamada.
 * @llmdoc A fronteira do sub-bloco k ≥ 1 lê o hidden da última linha do sub-bloco anterior; anteriores[k-1] guarda essa
 *   linha (HOST) e é preenchido depois do alvo, antes de o resíduo ser liberado.
 */
struct SubblocosDraftPrefillMTP {
    std::vector<LinhasDraftPrefillBlocoMTP> linhas;  ///< um por sub-bloco, em ordem causal
    std::vector<uint32_t> linhasIniciais;            ///< primeira linha de cada sub-bloco no resíduo da chamada
    std::vector<std::vector<float>> anteriores;      ///< hidden alvo da linha linhasIniciais[k]−1, para k ≥ 1
};

/** Sub-bloco pronto para o executor; linhas, resíduo e anterior vivos até o retorno. */
struct BlocoDraftPrefillMTP {
    const LinhasDraftPrefillBlocoMTP* linhas=nullptr;  ///< linhas do sub-bloco
    uint64_t residuo=0;                                ///< endereço GPU F32[tokens,10240] do resíduo HC alvo do sub-bloco
    const float* anterior=nullptr;                     ///< hidden alvo da fronteira; nulo em p0
};

/**
 * Planeja o draft-prefill de uma chamada do alvo por sub-blocos de 2048 linhas.
 * @param tokens IDs da chamada inteira, na ordem causal
 * @param posicao posição inicial da chamada
 * @param contexto_maximo capacidade lógica reservada
 * @param vocabulario limite exclusivo dos IDs originais
 * @return SubblocosDraftPrefillMTP sub-blocos sem os anteriores (preenchidos depois do alvo)
 * @throws std::runtime_error token, posição, cardinalidade ou contexto inválidos
 * @llmdoc Só HOST. A partição é a do executor grande: fatias de 2048 a partir da posição da chamada e a última com o que
 *   sobra. Só a fatia da posição 0 não tem fronteira: o token 0 não tem hidden anterior.
 */
inline SubblocosDraftPrefillMTP planejar_subblocos_draft_prefill(const std::vector<int64_t>& tokens,int64_t posicao,
                                                                 int64_t contexto_maximo,int64_t vocabulario) {
    if(tokens.empty() || posicao<0 || contexto_maximo<1 || contexto_maximo>INT32_MAX || posicao>=contexto_maximo ||
       tokens.size()>uint64_t(contexto_maximo-posicao) || vocabulario<1 || vocabulario>INT32_MAX)
        throw std::runtime_error("draft-prefill block outside the context/I32");
    for(const auto token:tokens)
        if(token<0 || token>=vocabulario) throw std::runtime_error("draft-prefill token outside the vocabulary");
    SubblocosDraftPrefillMTP r;
    for(size_t inicio=0;inicio<tokens.size();inicio+=LINHAS_SUBBLOCO_DRAFT_PREFILL) {
        const size_t fim=std::min<size_t>(tokens.size(),inicio+LINHAS_SUBBLOCO_DRAFT_PREFILL);
        const int64_t primeira=posicao+int64_t(inicio);
        LinhasDraftPrefillBlocoMTP linhas;
        linhas.fronteira=primeira>0;
        linhas.primeiro_comprimento=linhas.fronteira ? int32_t(primeira-1) : 0;
        linhas.tokens.assign(tokens.begin()+ptrdiff_t(inicio+(linhas.fronteira ? 0u : 1u)),tokens.begin()+ptrdiff_t(fim));
        r.linhas.push_back(std::move(linhas));
        r.linhasIniciais.push_back(uint32_t(inicio));
    }
    return r;
}

/**
 * Acrescenta os sub-blocos de uma chamada do alvo à lista do executor, em ordem causal.
 * @param blocos lista que recebe um bloco por sub-bloco
 * @param subblocos sub-blocos com os anteriores já lidos
 * @param residuo endereço GPU F32[linhas,10240] do resíduo da chamada (cedido ou cópia estacionada)
 * @param anteriorPrimeiro hidden alvo da fronteira do primeiro sub-bloco; nulo em p0
 * @param kInicio primeiro sub-bloco acrescentado
 * @return void
 * @throws std::runtime_error sub-blocos sem linhas iniciais ou anteriores na quantidade certa, ou kInicio fora deles
 * @llmdoc Os ponteiros apontam para dentro de subblocos, que precisa ficar vivo até o retorno do draft.
 */
inline void anexar_subblocos_draft_prefill(std::vector<BlocoDraftPrefillMTP>& blocos,
    const SubblocosDraftPrefillMTP& subblocos,uint64_t residuo,const float* anteriorPrimeiro,size_t kInicio=0) {
    if(kInicio>=subblocos.linhas.size() || subblocos.linhasIniciais.size()!=subblocos.linhas.size() ||
       subblocos.anteriores.size()+1!=subblocos.linhas.size())
        throw std::runtime_error("sub-block draft-prefill without complete initial or previous rows");
    const uint64_t bytes_linha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
    for(size_t k=kInicio;k<subblocos.linhas.size();++k)
        blocos.push_back({&subblocos.linhas[k],residuo+uint64_t(subblocos.linhasIniciais[k])*bytes_linha,
                          k ? subblocos.anteriores[k-1].data() : anteriorPrimeiro});
}

/**
 * Executor do draft-prefill de bloco.
 * @llmdoc Calcula o KV do draft de cada sub-bloco com os kernels de bloco do prefill (GEMM WMMA W8A16, norma e mistura
 *   HC de bloco, preparação QSA de M linhas) sobre os pesos da camada MTP, escrevendo nos mesmos quatro caches do
 *   draft M1.
 */
struct ExecutorDraftPrefillBlocoMTP {
    /** @return void @llmdoc Destruição virtual; não possui caches nem resíduos. */
    virtual ~ExecutorDraftPrefillBlocoMTP()=default;
    /**
     * Calcula, em ordem causal, o KV do draft dos sub-blocos, marca opcionalmente páginas QSA omitidas após os
     * lançamentos e espera o dispositivo concluir.
     * @param blocos sub-blocos na ordem causal da requisição
     * @param paginasOmitidasInicio primeira página lógica de 16 tokens omitida a marcar após os sub-blocos (`0` padrão)
     * @param paginasOmitidasFim fim exclusivo das páginas lógicas omitidas (`<= paginasOmitidasInicio` não marca nada)
     * @return void
     * @throws std::runtime_error lista vazia, linhas inválidas, sub-bloco/páginas acima da capacidade, enfileiramento ou
     *   conclusão recusados
     * @llmdoc Uma espera por chamada. Quando `paginasOmitidasFim > paginasOmitidasInicio`, grava a sentinela NaN
     *   quieto `0x7fc07fc0u` (convertida em `-INFINITY` por `draft_qsa_pontuar_lote_m16`) **depois** de `enfileirar_bloco`
     *   no mesmo fluxo nulo, sobrescrevendo também o grupo de fronteira cujo último slot (`ini - 1`, `slot % 4 == 3`)
     *   foi tocado pela linha 0 do primeiro sub-bloco executado com os 3 raws anteriores omitidos. Em falha a sessão
     *   encerra (protocolo estrito): os caches podem estar parcialmente escritos e não há segunda tentativa.
     */
    virtual void executar(const std::vector<BlocoDraftPrefillMTP>& blocos,uint32_t paginasOmitidasInicio = 0,
                          uint32_t paginasOmitidasFim = 0)=0;
    /**
     * Liga (ou, com nulo, desliga) a entrada multimodal da requisição aberta para os próximos executar.
     * @param multimodal descritor de device da requisição, vivo até a próxima chamada; nulo = texto puro
     * @return void
     * @throws Não lança.
     * @llmdoc A linha r do draft (token do slot comprimento + 1) recebe o mesmo vetor que o alvo recebeu nesse slot e
     *   gira pelas posições T, H e W dele.
     */
    virtual void definir_multimodal(const prefill_grande::EntradaMultimodalPrefill* multimodal)=0;
};

/**
 * Endereços da camada MTP que o caminho de bloco usa, resolvidos no manifesto do re-draft M1.
 * @llmdoc Endereços emprestados (bancos do plano e estados do draft M1), como inteiros de 64 bits: nenhum é alocado ou
 *   copiado aqui, e o lado HIP os converte nos tipos dos kernels. As projeções são INT8[N][K] por canal com escala
 *   F32[N], o mesmo formato das camadas do alvo que os GEMMs de bloco já leem.
 */
struct VinculosDraftPrefillBlocoMTP {
    uint64_t normaEmbedding=0;   ///< mtp.pre_fc_norm_embedding [2560]
    bool normaEmbeddingF32=false;
    uint64_t normaHidden=0;      ///< mtp.pre_fc_norm_hidden [10240]
    bool normaHiddenF32=false;
    uint64_t fcEmbedding=0, escalaFcEmbedding=0;  ///< mtp.fc_embedding INT8[2560][2560] e F32[2560]
    uint64_t fcHidden=0, escalaFcHidden=0;        ///< mtp.fc_hidden INT8[2560][2560] e F32[2560]
    uint64_t normaHC=0;                           ///< mtp.hc_attn.norma_hc F32[10240]
    uint64_t baixoHC=0, escalaBaixoHC=0;          ///< mtp.hc_attn.hc_down INT8[324][10240] e F32[324]
    uint64_t cimaHC=0, escalaCimaHC=0;            ///< mtp.hc_attn.hc_up INT8[10240][320] e F32[10240]
    uint64_t embedding=0, escalaEmbedding=0;      ///< global.embed_tokens INT8[248320][2560] e F32[248320]
    uint64_t entradaQSA=0, escalaEntradaQSA=0;    ///< mtp.qsa.entrada INT8[N][K] (ou MXFP4 no modo=5)
    bool mxfp4=false;                             ///< true no modo=5: fc_embedding, fc_hidden e entradaQSA em MXFP4 N16×K32
    uint64_t qNorma=0, kNorma=0, iqNorma=0, ikNorma=0, frequencias=0;
    uint64_t tabela=0;            ///< global.qsa.tabela do re-draft, escrita com a tabela do draft M1
    uint64_t capacidadeTokens=0;  ///< 16 × entradas da tabela (os caches têm exatamente essa capacidade)
    uint64_t cacheK=0, cacheV=0, cacheRaw=0, cacheComp=0;
    uint64_t escalaK=0, escalaV=0; ///< escalas FP32 de cacheK/cacheV quando `kv_cache=fp8` (0 em BF16)
    float mscaleYarn=1.0f;         ///< fator de atenção YaRN em cos/sin rotacionados (1.0f = nativo δ = 0)
};

/**
 * Resolve, por nome, tipo, categoria e elementos exatos, os vínculos da camada MTP no manifesto de uma forma do re-draft.
 * @tparam Ligacoes coleção de registros Ligacao (nome, categoria, tipo, elementos, buffer)
 * @param ligacoes manifesto vivo de uma forma do re-draft (os estados já são os do draft M1)
 * @param enderecos endereços por id do mesmo manifesto
 * @return VinculosDraftPrefillBlocoMTP vínculos prontos para os kernels de bloco
 * @throws std::runtime_error vínculo ausente, repetido, com tipo, categoria ou tamanho divergente, endereço nulo ou
 *   caches fora da capacidade da tabela
 * @llmdoc Só metadados HOST. A identidade dos caches com o draft M1 já é exigida na ligação do re-draft (estados
 *   aliasados por nome).
 */
template <class Ligacoes>
inline VinculosDraftPrefillBlocoMTP resolver_draft_prefill_bloco(const Ligacoes& ligacoes,
                                                                 const std::vector<uint64_t>& enderecos,
                                                                 bool mxfp4 = false,
                                                                 uint32_t paginasPoolFp8 = 0u) {
    /**
     * Acha um vínculo único e devolve o registro.
     * @param nome nome exato no manifesto
     * @param categoria categoria exigida
     * @return const auto& registro único
     * @throws std::runtime_error ausente, repetido, com categoria divergente ou com endereço nulo
     * @llmdoc Só HOST.
     */
    const auto achar = [&](const std::string& nome, const char* categoria) -> const auto& {
        const typename Ligacoes::value_type* achado = nullptr;
        for (const auto& l : ligacoes) if (l.nome == nome) {
            if (achado || l.categoria != categoria || !enderecos.at(l.buffer))
                throw std::runtime_error("repeated or inconsistent block draft-prefill binding: " + nome);
            achado = &l;
        }
        if (!achado) throw std::runtime_error("missing block draft-prefill binding: " + nome);
        return *achado;
    };
    /**
     * Endereço de um vínculo com tipo e elementos exatos.
     * @param nome nome exato
     * @param categoria categoria exigida
     * @param tipo TipoDado exigido (1 F32, 2 BF16, 3 FP8/INT8, 4 I32)
     * @param elementos elementos exigidos
     * @return uint64_t endereço GPU
     * @throws std::runtime_error vínculo divergente
     * @llmdoc Só HOST.
     */
    const auto exigir = [&](const std::string& nome, const char* categoria, uint32_t tipo, uint64_t elementos) {
        const auto& l = achar(nome, categoria);
        if (l.tipo != tipo || l.elementos != elementos)
            throw std::runtime_error("block draft-prefill binding outside the contract: " + nome);
        return enderecos.at(l.buffer);
    };
    /**
     * Norma Gemma do prólogo, BF16 ou F32.
     * @param nome nome exato
     * @param elementos largura
     * @param f32 recebe verdadeiro quando o peso é F32
     * @return uint64_t endereço emprestado
     * @throws std::runtime_error tipo fora de BF16/F32 ou tamanho divergente
     * @llmdoc Só HOST; a primitiva draft_a16::norma_linha aceita os dois tipos.
     */
    const auto normaPrologo = [&](const std::string& nome, uint64_t elementos, bool& f32) {
        const auto& l = achar(nome, "peso");
        if ((l.tipo != 1 && l.tipo != 2) || l.elementos != elementos)
            throw std::runtime_error("block draft-prefill prologue norm outside the contract: " + nome);
        f32 = l.tipo == 1;
        return enderecos.at(l.buffer);
    };
    VinculosDraftPrefillBlocoMTP v;
    v.mxfp4 = mxfp4;
    const auto exigir_densa = [&](const std::string& base, uint64_t n, uint64_t k, uint64_t& w_out, uint64_t& e_out) {
        if (mxfp4) {
            w_out = exigir(base + ".peso", "peso", 3, n * (k / 2u));
            e_out = exigir(base + ".escala", "peso", 3, n * (k / 32u));
        } else {
            w_out = exigir(base + ".peso", "peso", 3, n * k);
            e_out = exigir(base + ".escala", "peso", 1, n);
        }
    };
    v.normaEmbedding = normaPrologo("mtp.pre_fc_norm_embedding", dimensoes_modelo::OCULTO, v.normaEmbeddingF32);
    v.normaHidden = normaPrologo("mtp.pre_fc_norm_hidden", dimensoes_modelo::HC_LARGURA, v.normaHiddenF32);
    exigir_densa("mtp.fc_embedding", dimensoes_modelo::OCULTO, dimensoes_modelo::OCULTO, v.fcEmbedding, v.escalaFcEmbedding);
    exigir_densa("mtp.fc_hidden", dimensoes_modelo::OCULTO, dimensoes_modelo::OCULTO, v.fcHidden, v.escalaFcHidden);
    v.normaHC = exigir("mtp.hc_attn.norma_hc", "peso", 1, dimensoes_modelo::HC_LARGURA);
    v.baixoHC = exigir("mtp.hc_attn.hc_down.peso", "peso", 3,
                       uint64_t(dimensoes_modelo::HC_LINHAS_BAIXO) * dimensoes_modelo::HC_LARGURA);
    v.escalaBaixoHC = exigir("mtp.hc_attn.hc_down.escala", "peso", 1, dimensoes_modelo::HC_LINHAS_BAIXO);
    v.cimaHC = exigir("mtp.hc_attn.hc_up.peso", "peso", 3, uint64_t(dimensoes_modelo::HC_LARGURA) * dimensoes_modelo::HC_POSTO);
    v.escalaCimaHC = exigir("mtp.hc_attn.hc_up.escala", "peso", 1, dimensoes_modelo::HC_LARGURA);
    v.embedding = exigir("global.embed_tokens.peso", "peso", 3,
                         uint64_t(dimensoes_modelo::VOCABULARIO) * dimensoes_modelo::OCULTO);
    v.escalaEmbedding = exigir("global.embed_tokens.escala", "peso", 1, dimensoes_modelo::VOCABULARIO);
    exigir_densa("mtp.qsa.entrada", dimensoes_modelo::ATENCAO_LINHAS_ENTRADA, dimensoes_modelo::OCULTO, v.entradaQSA, v.escalaEntradaQSA);
    v.qNorma = exigir("mtp.qsa.q_norm", "peso", 1, dimensoes_modelo::ATENCAO_DIM_CABECA);
    v.kNorma = exigir("mtp.qsa.k_norm", "peso", 1, dimensoes_modelo::ATENCAO_DIM_CABECA);
    v.iqNorma = exigir("mtp.qsa.iq_norm", "peso", 1, dimensoes_modelo::INDEXADOR_DIM_CABECA);
    v.ikNorma = exigir("mtp.qsa.ik_norm", "peso", 1, dimensoes_modelo::INDEXADOR_DIM_CABECA);
    v.frequencias = exigir("mtp.qsa.freq", "peso", 1, 32);
    const auto& tabela = achar("global.qsa.tabela", "entrada");
    if (tabela.tipo != 4 || !tabela.elementos)
        throw std::runtime_error("block draft-prefill table outside the contract");
    v.tabela = enderecos.at(tabela.buffer);
    v.capacidadeTokens = uint64_t(tabela.elementos) * 16;
    v.cacheK = exigir("mtp.self_attn.w8a16.k_cache", "estado", 2, v.capacidadeTokens * dimensoes_modelo::ATENCAO_DIM_KV);
    v.cacheV = exigir("mtp.self_attn.w8a16.v_cache", "estado", 2, v.capacidadeTokens * dimensoes_modelo::ATENCAO_DIM_KV);
    if (paginasPoolFp8 > 0u) {
        const uint64_t offEsc = f3_qsahc::kv_fp8_offset_escala_banco(paginasPoolFp8);
        v.escalaK = v.cacheK + offEsc;
        v.escalaV = v.cacheV + offEsc;
    }
    v.cacheRaw = exigir("mtp.self_attn.w8a16.raw_key_cache", "estado", 2,
                        v.capacidadeTokens * dimensoes_modelo::INDEXADOR_DIM_CABECA);
    v.cacheComp = exigir("mtp.self_attn.w8a16.compressed_key_cache", "estado", 2,
                         v.capacidadeTokens / 4 * dimensoes_modelo::INDEXADOR_DIM_CABECA);
    return v;
}

/**
 * Arena do caminho de bloco: deslocamentos de cada região para até `linhas` linhas por sub-bloco e `blocos` sub-blocos
 * por chamada.
 * @llmdoc Regiões que o fluxo único reaproveita depois do último leitor (ordem do stream):
 *   residuo = span nominal validado por conferir_entrada (F32[M,10240], não gravado nem lido pelo prólogo fundido em
 *   registradores) → Q BF16[M,ATENCAO_DIM] + IQ F32[M,INDEXADOR_C·INDEXADOR_DIM_CABECA] na preparação QSA;
 *   normado = norma do hidden BF16[M,10240] → normado HC BF16[M,10240];
 *   projecao = fc_hidden F32[4M,2560] → entrada QSA F32[M,13952].
 *   Demais: norma do embedding BF16[M,2560], fc_embedding F32[M,2560], mistura BF16[M,2560], HC baixo BF16[M,320],
 *   injeção F32[M,4], comprimentos I32[M], split-K do HC baixo (bytes do planejar_densa HC_BAIXO N324, calculados no
 *   lado HIP), IDs I64[blocos·linhas] e hiddens de fronteira F32[blocos·10240]. Cada região alinhada a 256 B.
 */
struct OrcamentoDraftPrefillBlocoMTP {
    uint32_t linhas = 0, blocos = 0;
    uint64_t residuo = 0, normado = 0, projecao = 0, normaEmbedding = 0, fcEmbedding = 0, mistura = 0, baixo = 0,
             injecao = 0, comprimentos = 0, temporariosHC = 0, bytesTemporariosHC = 0, tokens = 0, anteriores = 0;
    uint64_t bytes = 0;
};

/**
 * Linhas por sub-bloco do caminho de bloco para uma capacidade da rota grande.
 * @param capacidadeTokens maior chamada do alvo da rota grande (capacidade_tokens_prefill)
 * @return uint32_t min(capacidade, LINHAS_SUBBLOCO_DRAFT_PREFILL)
 * @throws std::runtime_error capacidade nula
 * @llmdoc O draft-prefill é planejado por sub-blocos de 2048 (planejar_subblocos_draft_prefill) e cada sub-bloco
 *   tem no máximo 2048 linhas de draft; a arena não cresce com o pedaço de 8192.
 */
inline uint32_t linhas_draft_prefill_bloco_por_capacidade(uint32_t capacidadeTokens) {
    if (!capacidadeTokens) throw std::runtime_error("block draft-prefill without capacity");
    return std::min(capacidadeTokens, LINHAS_SUBBLOCO_DRAFT_PREFILL);
}

/** @llmdoc Piso de sub-blocos por chamada. */
constexpr size_t SEGMENTOS_MINIMOS_DRAFT_PREFILL=4;

/**
 * Sub-blocos da maior chamada que o laço pode montar: os estacionados (um por banco) e o pendente.
 * @param capacidadeTokens maior chamada do alvo (prefill_pedaco_M8B)
 * @param estacionaveis bancos de estacionamento reservados
 * @return size_t max(SEGMENTOS_MINIMOS_DRAFT_PREFILL, (estacionaveis + 1) · ceil(capacidadeTokens / 2048))
 */
inline size_t segmentos_draft_prefill(uint32_t capacidadeTokens,size_t estacionaveis) noexcept {
    return std::max<size_t>(SEGMENTOS_MINIMOS_DRAFT_PREFILL,(estacionaveis+1)*
        ((size_t(capacidadeTokens)+LINHAS_SUBBLOCO_DRAFT_PREFILL-1)/LINHAS_SUBBLOCO_DRAFT_PREFILL));
}

/**
 * Dimensiona a arena do caminho de bloco.
 * @param linhas linhas por sub-bloco (linhas_draft_prefill_bloco_por_capacidade)
 * @param blocos maior quantidade de sub-blocos numa chamada (os mesmos segmentos do lote unido)
 * @param bytesTemporariosHC bytes alinhados dos parciais e contadores do HC baixo de `linhas` linhas
 * @return OrcamentoDraftPrefillBlocoMTP deslocamentos e total em bytes
 * @throws std::runtime_error linhas ou blocos fora do contrato
 * @llmdoc Conta de bytes, não estimativa de desempenho. Com 2048 linhas: ~306 MB mais 16 KB e 40 KB por sub-bloco.
 */
inline OrcamentoDraftPrefillBlocoMTP orcar_draft_prefill_bloco(uint32_t linhas, uint32_t blocos,
                                                               uint64_t bytesTemporariosHC) {
    if (!linhas || linhas > LINHAS_SUBBLOCO_DRAFT_PREFILL)
        throw std::runtime_error("block draft-prefill rows outside 1..2048");
    if (!blocos || blocos > 4096) throw std::runtime_error("block draft-prefill sub-blocks outside 1..4096");
    /**
     * Alinha uma extensão a 256 B.
     * @param bytes extensão
     * @return uint64_t múltiplo de 256
     * @llmdoc Só conta.
     */
    const auto alinhar = [](uint64_t bytes) { return (bytes + 255) / 256 * 256; };
    OrcamentoDraftPrefillBlocoMTP o;
    o.linhas = linhas; o.blocos = blocos;
    const uint64_t m = linhas;
    /**
     * Reserva uma região alinhada.
     * @param bytes extensão da região
     * @return uint64_t deslocamento da região
     * @llmdoc Só conta; não transborda com os limites acima.
     */
    const auto regiao = [&](uint64_t bytes) {
        const uint64_t deslocamento = o.bytes;
        o.bytes += alinhar(bytes);
        return deslocamento;
    };
    o.residuo = regiao(std::max(m * dimensoes_modelo::HC_LARGURA * 4, alinhar(m * dimensoes_modelo::ATENCAO_DIM * 2) +
                                m * (dimensoes_modelo::INDEXADOR_CABECAS * dimensoes_modelo::INDEXADOR_DIM_CABECA) * 4));
    o.normado = regiao(m * dimensoes_modelo::PASSO_NORMADO * 2);
    o.projecao = regiao(std::max(dimensoes_modelo::HC_RAMOS * m * dimensoes_modelo::OCULTO * 4,
                                 m * dimensoes_modelo::ATENCAO_LINHAS_ENTRADA * 4));
    o.normaEmbedding = regiao(m * dimensoes_modelo::OCULTO * 2);
    o.fcEmbedding = regiao(m * dimensoes_modelo::OCULTO * 4);
    o.mistura = regiao(m * dimensoes_modelo::OCULTO * 2);
    o.baixo = regiao(m * dimensoes_modelo::HC_POSTO * 2);
    o.injecao = regiao(m * dimensoes_modelo::HC_RAMOS * 4);
    o.comprimentos = regiao(m * 4);
    o.bytesTemporariosHC = bytesTemporariosHC;
    o.temporariosHC = regiao(bytesTemporariosHC);
    o.tokens = regiao(uint64_t(blocos) * m * 8);
    o.anteriores = regiao(uint64_t(blocos) * dimensoes_modelo::HC_LARGURA * 4);
    return o;
}

}  // namespace megakernel::host_win
