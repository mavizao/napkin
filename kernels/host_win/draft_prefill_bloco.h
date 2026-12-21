/**
 * DRAFT-PREFILL-BLOCO: planejamento HOST do caminho de bloco do draft-prefill MTP, sem HIP.
 *
 * Responsabilidades:
 * - traduzir o plano de microjanelas de um sub-bloco nas linhas contíguas (token, hidden, comprimento) que o caminho
 *   de bloco calcula de uma vez, com as mesmas condições causais do caminho de microjanelas;
 * - declarar o executor do caminho de bloco (a implementação HIP fica em draft_prefill_bloco_hip.h);
 * - resolver, por nome, tipo, categoria e elementos exatos, os vínculos da camada MTP no manifesto do re-draft M1;
 * - dimensionar a arena do caminho de bloco (linhas por sub-bloco e sub-blocos por chamada);
 * - ler a opção `draft_prefill_caminho=janelas|bloco` do HOST.
 *
 * @package megakernel.host_win
 * @llmdoc Origem: frente A do decode (decode-draft-prefill-m2048-r1, tarefa 1149), rebaseada na árvore do contexto
 *   de 262144 tokens (CONTEXTO-262K-r4, cópia DEC26-E01-262K) e portada sem mudança para a DLL de lote B4 adaptativa
 *   (E01-PORTE-B4-20261202, sobre a VAGAS-ADAPTATIVO ff9781e7), onde serve às vagas do lote e ao servir_mtp de uma
 *   vaga. Só HOST e só metadados: nenhum acesso à GPU, nenhuma estimativa de duração. O caminho de bloco é
 *   escolha de configuração, não fallback: sem a opção, o draft-prefill segue nas microjanelas do persistente. O KV do
 *   draft pode sair com bits diferentes dos das microjanelas (os GEMMs de bloco somam em outra ordem); a saída greedy
 *   é decidida pelo verify e não muda.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "planejamento_draft_prefill.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/f3_qsahc/kv_fp8_e4m3fn.h"
#include "../native/gfx1151/prefill_grande/multimodal_prefill.h"

namespace megakernel::host_win {

/**
 * Linhas do draft-prefill de um sub-bloco no caminho de bloco, na mesma correspondência das microjanelas do plano.
 * @llmdoc Linha r: token tokens[r], hidden da linha `inicio + r − 1` do resíduo do sub-bloco (com fronteira, a linha 0
 *   lê o hidden anterior HOST) e comprimento primeiro_comprimento + r. Os IDs vão em I64 porque o embedding do prefill
 *   (prefill_grande::expandir_embedding) os lê assim. Sem linhas: bloco de um token em p0 (não há draft).
 */
struct LinhasDraftPrefillBlocoMTP {
    std::vector<int64_t> tokens;     ///< ID original de cada linha, na ordem causal
    int32_t primeiro_comprimento=0;  ///< comprimento (posição antes do deslocamento RoPE +1) da linha 0
    bool fronteira=false;            ///< linha 0 lê o hidden anterior HOST; a linha r ≥ 1 lê o resíduo r − 1
};

/**
 * Traduz o plano de microjanelas de um sub-bloco nas linhas contíguas do caminho de bloco.
 * @param plano plano íntegro devolvido por planejar_draft_prefill_mtp (um sub-bloco)
 * @param anterior hidden alvo da linha anterior ao sub-bloco; nullptr em p0
 * @return LinhasDraftPrefillBlocoMTP mesmas linhas, na mesma ordem, que as janelas do plano cobrem
 * @throws std::runtime_error janela fora da ordem causal, fronteira sem anterior (ou fora da linha 0) ou plano que
 *   não cobre o sub-bloco até o último token
 * @llmdoc Só HOST, antes de qualquer lançamento. As mesmas condições causais de conferir_plano_draft_prefill, menos a
 *   grade M8 e as formas exatas, que só o caminho de microjanelas usa: aqui todas as linhas do sub-bloco vão num
 *   lançamento por operador, e cada operador é por linha (normas, soma, preparação QSA) ou um GEMM de bloco.
 */
inline LinhasDraftPrefillBlocoMTP linhas_draft_prefill_bloco(const PlanoDraftPrefillMTP& plano,const float* anterior) {
    LinhasDraftPrefillBlocoMTP linhas;
    if(plano.janelas.empty()) {
        if(plano.tokens.size()!=1 || anterior) throw std::runtime_error("block draft-prefill without windows outside p0");
        return linhas;
    }
    const auto& primeira=plano.janelas.front();
    linhas.fronteira=primeira.linha_hidden<0;
    if((linhas.fronteira && (!anterior || primeira.inicio!=0 || primeira.quantidade!=1)) ||
       (!linhas.fronteira && (anterior || primeira.inicio!=1)) || primeira.primeiro_comprimento<0)
        throw std::runtime_error("invalid block draft-prefill boundary");
    linhas.primeiro_comprimento=primeira.primeiro_comprimento;
    uint64_t proximo=primeira.inicio;
    for(size_t k=0;k<plano.janelas.size();++k) {
        const auto& janela=plano.janelas[k];
        if(janela.inicio!=proximo || !janela.quantidade || uint64_t(janela.inicio)+janela.quantidade>plano.tokens.size() ||
           janela.linha_hidden!=int64_t(janela.inicio)-1 || (k && janela.linha_hidden<0) ||
           int64_t(janela.primeiro_comprimento)!=int64_t(linhas.primeiro_comprimento)+(janela.inicio-primeira.inicio) ||
           int64_t(janela.primeiro_comprimento)+janela.quantidade>INT32_MAX)
            throw std::runtime_error("invalid block draft-prefill causal window");
        proximo+=janela.quantidade;
    }
    if(proximo!=plano.tokens.size()) throw std::runtime_error("block draft-prefill omits the causal tail");
    linhas.tokens.assign(plano.tokens.begin()+primeira.inicio,plano.tokens.end());
    return linhas;
}

/**
 * Executor do caminho de bloco do draft-prefill (draft_prefill_caminho=bloco).
 * @llmdoc Calcula o KV do draft de cada sub-bloco com os kernels de bloco do prefill (GEMM WMMA W8A16, norma e mistura
 *   HC de bloco, preparação QSA de M linhas) sobre os pesos da camada MTP, escrevendo nos mesmos quatro caches do
 *   draft M1. Não substitui o caminho de microjanelas nem cai nele: é escolha de configuração.
 */
struct ExecutorDraftPrefillBlocoMTP {
    /** @return void @llmdoc Destruição virtual; não possui caches nem resíduos. */
    virtual ~ExecutorDraftPrefillBlocoMTP()=default;
    /**
     * Calcula, em ordem causal, o KV do draft dos sub-blocos, marca opcionalmente páginas QSA omitidas após os
     * lançamentos e espera o dispositivo concluir.
     * @param blocos sub-blocos na ordem causal da requisição (plano, resíduo GPU e anterior HOST de cada um)
     * @param paginasOmitidasInicio primeira página lógica de 16 tokens omitida a marcar após os sub-blocos (`0` padrão)
     * @param paginasOmitidasFim fim exclusivo das páginas lógicas omitidas (`<= paginasOmitidasInicio` não marca nada)
     * @return TemposDraftPrefillMTP parede HOST do envio (cópias e lançamentos) e da conclusão (uma espera)
     * @throws std::runtime_error lista vazia, plano inválido, sub-bloco/páginas acima da capacidade, enfileiramento ou
     *   conclusão recusados
     * @llmdoc Uma espera por chamada. Quando `paginasOmitidasFim > paginasOmitidasInicio`, grava a sentinela NaN
     *   quieto `0x7fc07fc0u` (convertida em `-INFINITY` por `draft_qsa_pontuar_lote_m16`) **depois** de `enfileirar_bloco`
     *   no mesmo fluxo nulo, sobrescrevendo também o grupo de fronteira cujo último slot (`ini - 1`, `slot % 4 == 3`)
     *   foi tocado pela linha 0 do primeiro sub-bloco executado com os 3 raws anteriores omitidos. Em falha a sessão
     *   encerra (protocolo estrito): os caches podem estar parcialmente escritos e não há segunda tentativa.
     */
    virtual TemposDraftPrefillMTP executar(const std::vector<BlocoDraftPrefillUnidoMTP>& blocos,
                                           uint32_t paginasOmitidasInicio = 0,
                                           uint32_t paginasOmitidasFim = 0)=0;
    /** @return double intervalo GPU (hipEvent) da última chamada, em ms @llmdoc Medida, não estimativa. */
    virtual double ultimo_GPU_ms() const=0;
    /**
     * Liga (ou, com nulo, desliga) a entrada multimodal da requisição aberta para os próximos executar.
     * @param multimodal descritor de device da requisição, vivo até a próxima chamada; nulo = texto puro
     * @return void
     * @throws std::runtime_error executor sem entrada multimodal com descritor não nulo
     * @llmdoc O padrão aceita só o nulo. No executor HIP, a linha r do draft (token do slot comprimento + 1) recebe o
     *   mesmo vetor que o alvo recebeu nesse slot e gira pelas posições T, H e W dele.
     */
    virtual void definir_multimodal(const prefill_grande::EntradaMultimodalPrefill* multimodal) {
        if (multimodal) throw std::runtime_error("multimodal input not implemented in this draft-prefill executor");
    }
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
 * @llmdoc Só metadados HOST. Os nomes são os do emissor do re-draft (runtime/redraft_mtp_395.py) e os do manifesto
 *   C:\mk395\build\REDRAFT-FORMAS-r1\redraft-m1.tsv. A identidade dos caches com o draft M1 já é exigida na ligação
 *   do re-draft (estados aliasados por nome).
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
 * @llmdoc O draft-prefill é planejado por sub-blocos de 2048 (planejar_draft_prefill_subblocos_mtp) e cada sub-bloco
 *   tem no máximo 2048 linhas de draft; a arena não cresce com o pedaço de 8192.
 */
inline uint32_t linhas_draft_prefill_bloco_por_capacidade(uint32_t capacidadeTokens) {
    if (!capacidadeTokens) throw std::runtime_error("block draft-prefill without capacity");
    return std::min(capacidadeTokens, LINHAS_SUBBLOCO_DRAFT_PREFILL);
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
    o.normado = regiao(m * dimensoes_modelo::HC_LARGURA * 2);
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
