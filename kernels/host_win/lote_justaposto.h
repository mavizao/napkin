/**
 * Vistas por vaga, coordenador e protocolo do serve MTP com N vagas, sem HIP.
 *
 * Responsabilidades:
 * - sintetizar o descritor de um programa conjunto a partir da forma B1 (a parte 0 conserva os nomes do B1, a parte
 *   k >= 1 tem cada buffer privado com o nome `lote<k>.<nome B1>`, e são comuns os pesos e as entradas de
 *   ligacao_comum_ao_lote) e montar a vista de cada parte, o mapa buffer B1 → buffer do programa (vista_por_b1);
 * - coordenar N laços LacoServeMTP (um por vaga) com executores e lotes procuradores (ExecutorSequenciaLote,
 *   LoteSequenciaDecode): cada laço roda numa thread própria em revezamento (uma de cada vez), e cada lançamento vira um
 *   ponto de encontro (CoordenadorLote): os pendentes de mesma forma vão num lançamento só do programa conjunto das
 *   vagas deles, os demais vão sozinhos pelo executor B1 da vaga;
 * - segurar os drafts unidos enquanto a publicação e os re-drafts avulsos das outras vagas lançam, para os drafts das
 *   vagas chegarem juntos ao programa conjunto (CoordenadorLote::configurar_espera_drafts);
 * - atender o protocolo LOTE-MUX v1 (ServeLoteJustaposto): `entrar`, `imagem <s>`, `bloco <s>`, `passo <s>`,
 *   `mtp_lote`, `fim <s>` e a recusa limpa por vaga `recusado_seq`;
 * - prefixo por vaga: guardar o prefixo do último prompt no último múltiplo de 2048 e abrir a requisição seguinte da vaga
 *   a partir dele ou de um nó da árvore Radix (`entrar ... reaproveitar=<G> fnv=<hex>`);
 * - com a NPU no prefill (ganchos NPU do PlanoTextoLote): uma requisição NPU aberta por vez na sessão E3 única do lote.
 *
 * @package megakernel.host_win
 * @llmdoc O programa conjunto roda as partes num lançamento só, cada uma sobre buffers privados; todos os programas leem
 *   e gravam os mesmos bancos da vaga, e a ordem e as entradas de cada vaga não mudam. Toda divergência é exceção.
 */
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "modo_serve.h"
#include "../native/gfx1151/visao/dimensoes_torre_visao.h"

namespace megakernel::host_win {

/**
 * Diz se a ligação é comum às sequências do lote: peso, ou entrada constante que o host escreve igual para todas.
 *
 * @param l ligação
 * @return bool
 * @llmdoc O nível quente do Engram (cache de dono único no host; cada vaga lê pelos próprios slots) e a escala dele.
 *   Nenhum programa as grava. A cabeça podada do draft é privada (cauda refeita pelo prompt de cada vaga).
 */
inline bool ligacao_comum_ao_lote(const Ligacao& l) {
    if(l.categoria=="peso") return true;
    static const std::set<std::string> comuns={"global.engram.nivel_quente","global.engram.escala"};
    return l.categoria=="entrada" && comuns.count(l.nome)!=0;
}

/**
 * Índice da sequência e nome B1 de uma ligação de programa justaposto.
 *
 * @param nome nome no manifesto
 * @param nome_b1 recebe o nome sem o prefixo `lote<k>.` (ou o próprio nome na sequência 0)
 * @return uint32_t k (0 sem prefixo)
 * @throws std::runtime_error: prefixo `lote<k>.` com k = 0 ou não decimal
 * @llmdoc Só o primeiro componente conta: `lote1.L03.gdn.controle` é a sequência 1 de `L03.gdn.controle`.
 */
inline uint32_t sequencia_da_ligacao(const std::string& nome,std::string& nome_b1) {
    nome_b1=nome;
    if(nome.rfind("lote",0)!=0) return 0;
    const size_t ponto=nome.find('.');
    if(ponto==std::string::npos || ponto==4) return 0;
    for(size_t i=4;i<ponto;++i) if(nome[i]<'0' || nome[i]>'9') return 0;
    const uint32_t k=uint32_t(std::stoul(nome.substr(4,ponto-4)));
    if(!k) throw std::runtime_error("batch prefix with sequence 0: "+nome);
    nome_b1=nome.substr(ponto+1);
    return k;
}

/**
 * Nome de uma ligação B1 na sequência k de um programa justaposto.
 *
 * @param k sequência
 * @param nome_b1 nome no manifesto B1
 * @return std::string `nome_b1` na sequência 0, `lote<k>.nome_b1` nas demais
 * @llmdoc Inverso de sequencia_da_ligacao; as ligações comuns (ligacao_comum_ao_lote) não levam prefixo em nenhuma
 *   sequência, e quem chama decide isso antes.
 */
inline std::string nome_na_sequencia(uint32_t k,const std::string& nome_b1) {
    return k ? "lote"+std::to_string(k)+"."+nome_b1 : nome_b1;
}

/**
 * Sintetiza o descritor de uma forma justaposta `J<n>` (`n = 2, 3, 4`) diretamente a partir da forma B1.
 *
 * @param b1 ligações B1 já ligadas ao `Plano`
 * @param n número de sequências do conjunto (`2`, `3` ou `4`)
 * @return std::vector<Ligacao> ligações com ids `0..size-1` e prefixo `lote<k>.` nas ligações privadas
 * @throws std::invalid_argument se `n < 2` ou `b1` vazio
 * @llmdoc As ligações comuns vêm primeiro; `vista_por_b1` exige a bijeção com o B1.
 */
inline std::vector<Ligacao> sintetizar_juxtaposta_de_b1(const std::vector<Ligacao>& b1, uint32_t n) {
    if (n < 2u || b1.empty()) {
        throw std::invalid_argument("sintetizar_juxtaposta_de_b1: invalid n or empty B1");
    }
    std::vector<Ligacao> out;
    out.reserve(b1.size() * n);
    auto anexar = [&](Ligacao l) {
        l.buffer = uint32_t(out.size());
        out.push_back(std::move(l));
    };
    for (const auto& l : b1) {
        if (ligacao_comum_ao_lote(l)) anexar(l);
    }
    for (uint32_t k = 0u; k < n; ++k) {
        for (const auto& l : b1) {
            if (ligacao_comum_ao_lote(l)) continue;
            Ligacao copia = l;
            copia.nome = nome_na_sequencia(k, l.nome);
            anexar(std::move(copia));
        }
    }
    return out;
}

/**
 * Número de sequências do programa (1 = B1).
 *
 * @param ls ligações do programa
 * @return uint32_t N
 * @throws std::runtime_error: peso com prefixo de lote ou sequências fora de 1..N−1 contíguas
 */
inline uint32_t sequencias_do_lote(const std::vector<Ligacao>& ls) {
    std::set<uint32_t> ks;
    for(const auto& l:ls) {
        std::string b1;
        const uint32_t k=sequencia_da_ligacao(l.nome,b1);
        if(k && l.categoria=="peso") throw std::runtime_error("weight with a batch prefix: "+l.nome);
        if(k) {
            Ligacao b=l;
            b.nome=b1;
            if(ligacao_comum_ao_lote(b)) throw std::runtime_error("shared input with a per-sequence copy: "+l.nome);
        }
        if(k) ks.insert(k);
    }
    uint32_t esperado=1;
    for(uint32_t k:ks) if(k!=esperado++) throw std::runtime_error("batch sequences not contiguous in the manifest");
    return esperado;
}

/**
 * Vista de uma parte de um programa conjunto a partir do manifesto B1 da forma.
 * @llmdoc `b1_para_lote[i]` é o buffer do programa conjunto que faz o papel do buffer B1 i (mesmo nome B1, categoria,
 *   tipo e elementos). O coordenador traduz por ele as entradas de um lançamento conjunto.
 */
struct VistaB1 {
    uint32_t sequencia=0;
    std::vector<uint32_t> b1_para_lote;
};

/**
 * Monta a vista da parte k pelo manifesto B1 da forma.
 *
 * @param ls_lote ligações do programa de lote (ordem dos ids)
 * @param k sequência
 * @param ls_b1 ligações do B1 da forma da sequência k (ordem dos ids, ids 0..n−1)
 * @return VistaB1 mapa buffer B1 → buffer do lote
 * @throws std::runtime_error: B1 que já é lote, nome repetido no lote, ligação B1 sem par na sequência k, par com outra
 *   categoria, tipo ou elementos, ou ligação privada da sequência k que nenhuma ligação B1 cobre
 * @llmdoc A bijeção é exigida: toda ligação privada da sequência k tem um e um só B1 correspondente.
 */
inline VistaB1 vista_por_b1(const std::vector<Ligacao>& ls_lote,uint32_t k,const std::vector<Ligacao>& ls_b1) {
    if(sequencias_do_lote(ls_b1)!=1) throw std::runtime_error("the view's B1 manifest is already a batch manifest");
    std::map<std::string,const Ligacao*> por_nome;
    size_t privados_k=0;
    for(const auto& l:ls_lote) {
        if(!por_nome.emplace(l.nome,&l).second) throw std::runtime_error("repeated name in the batch program: "+l.nome);
        std::string b1;
        if(sequencia_da_ligacao(l.nome,b1)==k && !ligacao_comum_ao_lote(l)) ++privados_k;
    }
    VistaB1 v;
    v.sequencia=k;
    size_t privados_cobertos=0;
    for(size_t i=0;i<ls_b1.size();++i) {
        const auto& b=ls_b1[i];
        if(b.buffer!=i) throw std::runtime_error("B1 manifest out of id order: "+b.nome);
        const bool comum=ligacao_comum_ao_lote(b);
        const auto it=por_nome.find(comum ? b.nome : nome_na_sequencia(k,b.nome));
        if(it==por_nome.end())
            throw std::runtime_error("B1 binding without a pair in sequence "+std::to_string(k)+" of the batch: "+b.nome);
        const auto& l=*it->second;
        if(l.categoria!=b.categoria || l.tipo!=b.tipo || l.elementos!=b.elementos)
            throw std::runtime_error("binding of sequence "+std::to_string(k)+" differs from B1 at "+b.nome);
        if(!comum) ++privados_cobertos;
        v.b1_para_lote.push_back(l.buffer);
    }
    if(privados_cobertos!=privados_k)
        throw std::runtime_error("sequence "+std::to_string(k)+" of the batch has bindings that B1 does not cover ("+
                                 std::to_string(privados_k)+" privadas, "+std::to_string(privados_cobertos)+" cobertas)");
    return v;
}

/**
 * Confere um programa conjunto contra o B1 de cada parte.
 *
 * @param ls_lote ligações do programa de lote
 * @param b1 manifesto B1 de cada sequência, na ordem das sequências
 * @return std::vector<VistaB1> uma vista por sequência
 * @throws std::runtime_error: número de sequências diferente de b1.size(), os de vista_por_b1 ou buffer privado
 *   comum a duas sequências
 */
inline std::vector<VistaB1> conferir_lote_por_b1(const std::vector<Ligacao>& ls_lote,
                                                 const std::vector<const std::vector<Ligacao>*>& b1) {
    const uint32_t n=sequencias_do_lote(ls_lote);
    if(n!=b1.size()) throw std::runtime_error("batch with "+std::to_string(n)+" sequences and "+std::to_string(b1.size())+" B1");
    std::vector<VistaB1> r;
    std::set<uint32_t> privados;
    for(uint32_t k=0;k<n;++k) {
        r.push_back(vista_por_b1(ls_lote,k,*b1[k]));
        for(size_t i=0;i<b1[k]->size();++i)
            if(!ligacao_comum_ao_lote((*b1[k])[i]) && !privados.insert(r.back().b1_para_lote[i]).second)
                throw std::runtime_error("private buffer shared by two sequences: "+(*b1[k])[i].nome);
    }
    return r;
}

/**
 * Vistas de um programa conjunto cujas partes são as vagas dadas.
 *
 * @param ls_lote ligações do programa conjunto (a parte k é a sequência k dos nomes `lote<k>.`)
 * @param b1 manifesto B1 da forma, o mesmo para todas as partes
 * @param vagas vaga de cada parte, em ordem crescente
 * @return std::vector<VistaB1> uma vista por parte, com `sequencia` = vaga da parte
 * @throws std::runtime_error: vagas fora de ordem crescente ou os de conferir_lote_por_b1
 * @llmdoc O mapa buffer B1 → buffer do programa é o da parte k (conferir_lote_por_b1); a sequência da vista passa a ser
 *   a vaga, que é o que o coordenador usa como chave.
 */
inline std::vector<VistaB1> vistas_do_subconjunto(const std::vector<Ligacao>& ls_lote,const std::vector<Ligacao>& b1,
                                                  const std::vector<uint32_t>& vagas) {
    for(size_t k=1;k<vagas.size();++k)
        if(vagas[k]<=vagas[k-1]) throw std::runtime_error("joint program slots not in ascending order");
    auto vistas=conferir_lote_por_b1(ls_lote,std::vector<const std::vector<Ligacao>*>(vagas.size(),&b1));
    for(size_t k=0;k<vagas.size();++k) vistas[k].sequencia=vagas[k];
    return vistas;
}

/**
 * Subconjuntos de tamanho n das vagas 0..N−1, em ordem lexicográfica e com as vagas de cada um em ordem crescente.
 *
 * @param N vagas do lote
 * @param n tamanho do subconjunto (2..N−1)
 * @return std::vector<std::vector<uint32_t>> subconjuntos (6 pares e 4 trincas com N = 4)
 * @throws std::runtime_error: n fora de 2..N−1
 * @llmdoc Só a enumeração; a ordem crescente dentro do subconjunto é a ordem das partes que o coordenador exige.
 */
inline std::vector<std::vector<uint32_t>> subconjuntos_de_vagas(uint32_t N,uint32_t n) {
    if(n<2 || n>=N) throw std::runtime_error("slot subset outside 2..N−1");
    std::vector<std::vector<uint32_t>> r;
    std::vector<uint32_t> atual;
    const std::function<void(uint32_t)> descer=[&](uint32_t inicio) {
        if(atual.size()==n) { r.push_back(atual);return; }
        for(uint32_t s=inicio;s<N;++s) { atual.push_back(s);descer(s+1);atual.pop_back(); }
    };
    descer(0);
    return r;
}

class CoordenadorLote;

/**
 * Executor procurador de uma vaga numa forma: o laço da vaga fala com ele como com o executor B1.
 * @llmdoc O que não lança vai direto ao executor B1 da vaga; os lançamentos e a publicação PLE passam pelo coordenador,
 *   que decide o programa. A leitura síncrona exige o lote real fechado.
 */
class ExecutorSequenciaLote final : public ExecutorServe {
public:
    /**
     * @param coordenador dono
     * @param sequencia vaga
     * @param forma nome da forma B1
     * @param alias executor B1 da vaga nessa forma
     */
    ExecutorSequenciaLote(CoordenadorLote& coordenador,uint32_t sequencia,std::string forma,ExecutorServe& alias)
        :c_(coordenador),seq_(sequencia),forma_(std::move(forma)),alias_(alias) {}
    /**
     * Liga o publicador PLE (procurador da forma publicar da mesma vaga) a este procurador do verify.
     * @param publicador procurador do publicador
     * @param bonus buffer B1 `mtp.num_bonus` do publicador
     * @return void
     * @throws std::runtime_error publicador de outra vaga
     */
    void configurar_publicacao(ExecutorSequenciaLote& publicador,uint32_t bonus) {
        if(publicador.seq_!=seq_) throw std::runtime_error("publisher of another sequence");
        publicador_=&publicador;bonus_=bonus;
    }

    /** @copydoc ExecutorServe::enfileirar_escrita @llmdoc Direto ao executor B1. */
    void enfileirar_escrita(uint32_t buffer,const void* dados,uint64_t bytes) override { alias_.enfileirar_escrita(buffer,dados,bytes); }
    /** @copydoc ExecutorServe::zerar @llmdoc Direto ao executor B1: cópia enfileirada no fluxo nulo. */
    void zerar(uint32_t buffer) override { alias_.zerar(buffer); }
    void ler(uint32_t buffer,void* dados,uint64_t bytes) override;
    void ler_logits_verify(float* destino,uint64_t elementos) override;
    void preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override;
    /** @copydoc ExecutorServe::antecipar_engram_bloco @llmdoc Ao mesmo executor do preparo, que a espera. */
    void antecipar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        alias_.antecipar_engram_bloco(tokens,contexto);
    }
    void enfileirar_execucao() override;
    void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) override;
    /** @copydoc ExecutorServe::enfileirar_leitura @llmdoc Direto ao executor B1. */
    void enfileirar_leitura(uint32_t buffer,void* destino,uint64_t bytes) override { alias_.enfileirar_leitura(buffer,destino,bytes); }
    /** @copydoc ExecutorServe::endereco_dispositivo @llmdoc O banco da vaga, igual em todos os programas dela. */
    uint64_t endereco_dispositivo(uint32_t buffer) const override { return alias_.endereco_dispositivo(buffer); }
    /** @copydoc ExecutorServe::enfileirar_dispersao_entradas @llmdoc Direto ao executor B1. */
    bool enfileirar_dispersao_entradas(const std::vector<uint32_t>& buffers,const std::vector<const void*>& origens,
                                       const std::vector<uint64_t>& tamanhos) override {
        return alias_.enfileirar_dispersao_entradas(buffers,origens,tamanhos);
    }
    void enfileirar_publicacao_ple(const int32_t* bonus) override;
    bool suporta_publicacao_verify_fundida() const noexcept override;
    void definir_publicar_no_verify_proximo(bool ativo) noexcept override;
    void definir_amostragem_proximo(const megakernel::amostragem::ParamAmostragemDev* params,size_t n) noexcept override;
    bool enfileirar_leitura_resumo_verify(void* destino_36b) override;
    /**
     * @copydoc ExecutorServe::antecipar_abertura_verify
     * @llmdoc Direto ao executor B1, atrás do lote real já fechado: o laço só antecipa e só consome com esta vaga sozinha
     *   no passo, quando o verify também vai pelo B1.
     */
    bool antecipar_abertura_verify(int32_t ancora,const std::array<uint64_t,3>& propostas) override {
        return alias_.antecipar_abertura_verify(ancora,propostas);
    }
    bool adiantar_verify(int32_t ancora,const std::array<uint64_t,3>& propostas,uint64_t espelho_i64,
                         const megakernel::amostragem::ParamAmostragemDev& amostragem,void* resumo_36b) override;
    void entregar_engram_adiado(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override;
    /** @copydoc ExecutorServe::desistir_engram_adiado @llmdoc Direto ao executor B1. */
    void desistir_engram_adiado() noexcept override { alias_.desistir_engram_adiado(); }
    /** @copydoc ExecutorServe::engram_adiado_vencido @llmdoc Direto ao executor B1. */
    bool engram_adiado_vencido() const noexcept override { return alias_.engram_adiado_vencido(); }
    /** @copydoc ExecutorServe::regravar_engram_adiado @llmdoc Direto ao executor B1: a vaga está sozinha no passo. */
    void regravar_engram_adiado() override { alias_.regravar_engram_adiado(); }
    /** @copydoc ExecutorServe::descartar_abertura_verify @llmdoc Direto ao executor B1. */
    int32_t descartar_abertura_verify() noexcept override { return alias_.descartar_abertura_verify(); }

private:
    friend class CoordenadorLote;
    CoordenadorLote& c_;
    uint32_t seq_;
    std::string forma_;
    ExecutorServe& alias_;
    ExecutorSequenciaLote* publicador_=nullptr;
    uint32_t bonus_=0;
    megakernel::amostragem::ParamAmostragemDev amostragem_prox_{};
};

/**
 * Lote do decode procurador de uma vaga: o laço dela abre, fecha e conclui "o seu" lote; o coordenador reúne os lotes
 * das vagas no lote real único do dispositivo.
 * @llmdoc Cada vaga tem a própria memória fixada (AreaFixadaDecodeMTP), então as leituras e escritas enfileiradas de uma
 *   nunca reusam as da outra.
 */
class LoteSequenciaDecode final : public LoteDecodeMTP {
public:
    /**
     * @param coordenador dono
     * @param area memória fixada própria, viva enquanto o coordenador existir
     */
    LoteSequenciaDecode(CoordenadorLote& coordenador,AreaFixadaDecodeMTP& area):c_(coordenador),area_(area) {}
    void iniciar() override;
    void concluir() override;
    void fechar() override;
    void marcar_fim() override;
    void esquecer_marca() noexcept override;
    /** @return bool lote desta vaga aberto @llmdoc Só estado HOST do procurador. */
    bool aberto() const override { return aberto_; }
    /** @return AreaFixadaDecodeMTP& memória fixada desta vaga @llmdoc Viva enquanto o coordenador existir. */
    AreaFixadaDecodeMTP& area() override { return area_; }

private:
    friend class CoordenadorLote;
    CoordenadorLote& c_;
    AreaFixadaDecodeMTP& area_;
    bool aberto_=false, fechado_=false;
    bool no_real_=false;                    ///< tem trabalho no lote real aberto
};

/** Programa que lança a mesma forma de várias vagas num lançamento. */
struct ProgramaConjuntoLote {
    ExecutorServe* executor=nullptr;                       ///< executor real do programa de lote
    std::vector<std::pair<uint32_t,std::string>> partes;   ///< (sequência, forma B1) de cada parte, em ordem crescente de sequência
    std::vector<VistaB1> vistas;                           ///< por parte: buffer B1 → buffer do programa
};

/** Recursos do HOST real que o coordenador usa. */
struct RecursosLoteHost {
    std::function<void*(size_t)> alocar_fixada;      ///< memória HOST fixada, viva até o fim do processo
    engram::NivelQuente* quente=nullptr;             ///< nível quente do Engram, comum às vagas
};

/**
 * Coordenador do lote: revezamento das threads dos laços, encontro dos lançamentos e lote real único.
 *
 * @llmdoc Uma thread por vaga, uma de cada vez (a principal dá a vez e espera ela ceder): o estado HOST de cada laço só é
 *   tocado pela thread dele, e o dispositivo só por quem tem a vez. Pontos de cessão: lançamento, conclusão do lote e
 *   operação síncrona com o lote real aberto. Quando todas cedem, o coordenador resolve: os lançamentos pendentes de
 *   mesma forma vão num lançamento só do programa conjunto das vagas deles, com as entradas traduzidas pelas vistas, e os
 *   demais vão sozinhos pelo executor B1; sem lançamento pendente, o lote real é concluído — antes, as vagas com lote
 *   aberto e não fechado fora da conclusão concluem o próprio lote pelo laço delas (concluir_lote_decode injetado), para
 *   nenhum lote de vaga ficar dividido entre dois lotes reais.
 */
class CoordenadorLote {
public:
    /** Uma tarefa de uma rodada: o que a thread da sequência executa. */
    struct Tarefa { uint32_t seq=0; std::function<std::string()> f; };

    /**
     * @param sequencias N (1..4)
     * @param real lote do decode real (LoteDecodeMTPHIP), vivo enquanto o coordenador existir
     * @param recursos recursos do HOST
     * @throws std::runtime_error: N fora de 1..4 ou recurso ausente
     * @llmdoc Aloca a memória fixada de cada vaga e sobe as N threads (paradas até a primeira tarefa).
     */
    CoordenadorLote(uint32_t sequencias,LoteDecodeMTP& real,RecursosLoteHost recursos)
        :n_(sequencias),real_(real),rec_(std::move(recursos)),tabela_pendente_(sequencias,engram::NivelQuente::SEM_PASSO) {
        if(sequencias<1 || sequencias>4) throw std::runtime_error("juxtaposed batch with sequences outside 1..4");
        if(!rec_.alocar_fixada || !rec_.quente) throw std::runtime_error("juxtaposed batch without HOST resources");
        for(uint32_t s=0;s<n_;++s) {
            void* p=rec_.alocar_fixada(sizeof(AreaFixadaDecodeMTP));
            if(!p) throw std::runtime_error("pinned memory for the sequence rejected");
            areas_.push_back(new(p) AreaFixadaDecodeMTP());
            lotes_.push_back(std::make_unique<LoteSequenciaDecode>(*this,*areas_.back()));
        }
        for(uint32_t s=0;s<n_;++s) {
            fios_.push_back(std::make_unique<Fio>());
            fios_.back()->seq=s;
        }
        try {
            for(auto& f:fios_) f->t=std::thread([this,p=f.get()] { laco_fio(p); });
        } catch(...) {
            parar_fios();
            throw;
        }
    }
    /** @llmdoc Encerra as threads (nenhuma rodada em curso). A memória fixada é do alocador do HOST. */
    ~CoordenadorLote() { parar_fios(); }
    CoordenadorLote(const CoordenadorLote&)=delete;
    CoordenadorLote& operator=(const CoordenadorLote&)=delete;

    /**
     * Cria o procurador da sequência numa forma.
     * @param seq sequência
     * @param forma nome da forma B1
     * @param alias executor do B1 alias da sequência nessa forma
     * @return ExecutorSequenciaLote& procurador (dono: o coordenador)
     * @throws std::runtime_error: sequência fora do lote ou forma repetida na sequência
     */
    ExecutorSequenciaLote& forma(uint32_t seq,const std::string& forma,ExecutorServe& alias) {
        if(seq>=n_) throw std::runtime_error("sequence outside the batch");
        if(!formas_.emplace(std::make_pair(seq,forma),nullptr).second)
            throw std::runtime_error("repeated shape in sequence "+std::to_string(seq)+": "+forma);
        procuradores_.push_back(std::make_unique<ExecutorSequenciaLote>(*this,seq,forma,alias));
        formas_[{seq,forma}]=procuradores_.back().get();
        return *procuradores_.back();
    }
    /** @param seq sequência @return LoteSequenciaDecode& lote procurador da sequência @throws std::runtime_error fora do lote */
    LoteSequenciaDecode& lote(uint32_t seq) {
        if(seq>=n_) throw std::runtime_error("sequence outside the batch");
        return *lotes_[seq];
    }
    /**
     * Registra a conclusão do lote de uma sequência pelo laço dela (LacoServeMTP::concluir_lote_decode).
     * @param seq sequência
     * @param f conclusão
     * @return void
     * @throws std::runtime_error: sequência fora do lote ou função vazia
     * @llmdoc O coordenador a injeta quando precisa fechar o lote real e a sequência tem lote aberto e não fechado.
     */
    void registrar_conclusao(uint32_t seq,std::function<void()> f) {
        if(seq>=n_ || !f) throw std::runtime_error("invalid sequence completion");
        concluidores_[seq]=std::move(f);
    }
    /**
     * Registra um programa conjunto depois de conferir as vistas.
     * @param p programa, com executor, partes em ordem crescente de sequência e uma vista por parte
     * @return void
     * @throws std::runtime_error: executor nulo, partes fora de ordem, sequência sem procurador da forma, vista de
     *   outra sequência ou de tamanho diferente do B1 alias, ou chave repetida
     */
    void registrar_conjunto(ProgramaConjuntoLote p) {
        if(!p.executor || p.partes.size()<2 || p.partes.size()!=p.vistas.size())
            throw std::runtime_error("incomplete joint batch program");
        for(size_t i=0;i<p.partes.size();++i) {
            if((i && p.partes[i].first<=p.partes[i-1].first) || p.partes[i].first>=n_ || p.vistas[i].sequencia!=p.partes[i].first)
                throw std::runtime_error("joint program parts out of order");
            if(!formas_.count(p.partes[i]) || !formas_.at(p.partes[i]))
                throw std::runtime_error("joint program part without a proxy: "+p.partes[i].second);
        }
        if(!conjuntos_.emplace(p.partes,std::move(p)).second) throw std::runtime_error("repeated joint program");
    }
    /**
     * Configura a espera dos drafts: num encontro em que os lançamentos pendentes são só de formas de `aguardam` e de
     * `adiantam`, com pelo menos um de cada, vão só os de `adiantam`, e os de `aguardam` continuam parados até o encontro
     * seguinte.
     * @param aguardam formas seguradas (os drafts unidos podados)
     * @param adiantam formas que passam à frente (a publicação e os re-drafts avulsos)
     * @return void
     * @throws std::runtime_error conjunto vazio, forma nos dois conjuntos ou forma sem procurador em alguma vaga
     * @llmdoc Cada encontro com espera lança ao menos um pedido, e uma vaga faz no máximo publicação e re-draft antes dos
     *   drafts do mesmo passo: a espera termina em poucos encontros, com todas as vagas nos drafts ou com alguma noutra
     *   cessão. Os bits não mudam: cada vaga lança as mesmas etapas, na mesma ordem dela, sobre os próprios bancos.
     */
    void configurar_espera_drafts(std::set<std::string> aguardam,std::set<std::string> adiantam) {
        if(aguardam.empty() || adiantam.empty()) throw std::runtime_error("batch draft wait without shapes");
        for(const auto& f:aguardam) if(adiantam.count(f)) throw std::runtime_error("shape both waiting and advanced: "+f);
        for(uint32_t s=0;s<n_;++s) for(const auto* c:{&aguardam,&adiantam}) for(const auto& f:*c)
            if(!formas_.count({s,f}) || !formas_.at({s,f}))
                throw std::runtime_error("draft wait shape without a proxy: "+f);
        formas_aguardam_=std::move(aguardam);
        formas_adiantam_=std::move(adiantam);
    }
    /** @return uint32_t N @llmdoc Só leitura. */
    uint32_t sequencias() const noexcept { return n_; }
    /**
     * Diz se a rodada em curso tem uma vaga só.
     * @return bool verdadeiro com uma tarefa na rodada
     * @llmdoc Então o verify dela vai pelo executor B1 (lancar_sozinho): os programas conjuntos têm duas partes ou mais, e as
     *   conclusões injetadas das outras vagas não lançam verify.
     */
    bool rodada_sozinha() const noexcept { return rodadaSozinha_; }

    /**
     * Uma rodada: cada tarefa roda na thread da sua sequência, em revezamento, até todas terminarem.
     * @param tarefas no máximo uma por sequência
     * @return std::vector<std::string> resposta de cada tarefa, na ordem
     * @throws a primeira exceção de uma tarefa (as demais threads são desbloqueadas com exceção e terminam), a de uma
     *   tarefa injetada ou a de uma resolução (lançamento conjunto ou conclusão do lote real)
     * @llmdoc Nenhuma rodada aninhada. Uma RecusaProtocolo de tarefa sai como está (só acontece em rodada de uma
     *   sequência, antes de qualquer mudança de estado).
     */
    std::vector<std::string> rodar(const std::vector<Tarefa>& tarefas) {
        if(contexto_.c) throw std::logic_error("batch round inside a task");
        std::set<uint32_t> vistas;
        std::vector<std::shared_ptr<Resultado>> rs;
        for(const auto& t:tarefas)
            if(t.seq>=n_ || !vistas.insert(t.seq).second || !t.f) throw std::runtime_error("round with a repeated sequence or one outside the batch");
        rodadaSozinha_=tarefas.size()==1u;
        for(const auto& t:tarefas) rs.push_back(postar(t.seq,t.f));
        std::exception_ptr erro;
        try {
            for(;;) {
                for(bool andou=true;andou;) {
                    andou=false;
                    for(auto& f:fios_) if(f->ponto==Ponto::PRONTO) { dar_vez(*f);andou=true; }
                }
                if(algum_erro()) break;
                bool parado=false;
                for(auto& f:fios_) parado|=f->ponto==Ponto::LANCAMENTO || f->ponto==Ponto::CONCLUSAO || f->ponto==Ponto::EXIGE_FECHADO;
                if(!parado) break;
                resolver();
            }
        } catch(...) { erro=std::current_exception(); }
        abortar_parados();
        for(auto& f:fios_) if(f->ponto==Ponto::TERMINOU) f->ponto=Ponto::OCIOSO;
        if(!erro) for(const auto& r:rs) if(r->erro) { erro=r->erro;break; }
        if(!erro) for(const auto& r:injetadas_) if(r->erro) { erro=r->erro;break; }
        injetadas_.clear();
        if(erro) std::rethrow_exception(erro);
        std::vector<std::string> respostas;
        for(const auto& r:rs) respostas.push_back(r->resposta);
        return respostas;
    }

    /**
     * Garante o lote real fechado antes de uma operação síncrona (cedendo a vez se for preciso).
     * @return void
     * @throws std::logic_error: fora de rodada, ou lote real ainda aberto depois da cessão
     * @llmdoc Chamado pelos procuradores e pelo protocolo antes de linhas que não são `mtp`.
     */
    void exigir_lote_fechado() {
        if(!real_aberto_) return;
        ceder(Ponto::EXIGE_FECHADO);
        if(real_aberto_) throw std::logic_error("real batch still open after the handover");
    }

private:
    friend class ExecutorSequenciaLote;
    friend class LoteSequenciaDecode;
    /**
     * Acorda e recolhe todos os fios que chegaram a iniciar.
     * @return void
     * @llmdoc Também encerra a construção parcial antes de propagar a falha original de criação de uma thread.
     */
    void parar_fios() {
        {
            std::lock_guard<std::mutex> guarda(m_);
            for(auto& f:fios_) { f->sair=true;f->vez=true; }
        }
        cv_.notify_all();
        for(auto& f:fios_) if(f->t.joinable()) f->t.join();
    }

    enum class Ponto { OCIOSO, PRONTO, LANCAMENTO, CONCLUSAO, EXIGE_FECHADO, TERMINOU };
    /** Pedido de lançamento de um procurador, vivo enquanto a thread dele espera. */
    struct Pedido {
        ExecutorSequenciaLote* origem=nullptr;
        bool comEntradas=false;                ///< o lançamento leva escritas imediatas ou cópia
        EscritaImediataMTP escritas[2]{};
        CopiaDispositivoMTP copia{};
        std::exception_ptr erro;
    };
    /** Resultado de uma tarefa. */
    struct Resultado { std::string resposta; std::exception_ptr erro; };
    /** Thread de uma sequência. */
    struct Fio {
        uint32_t seq=0;
        std::thread t;
        Ponto ponto=Ponto::OCIOSO;
        bool vez=false, sair=false, abortar=false;
        std::function<std::string()> tarefa;
        std::shared_ptr<Resultado> resultado;
        Pedido* pedido=nullptr;
    };
    /**
     * Contexto da thread que está executando uma tarefa.
     * @llmdoc Sem inicializadores nos membros (o static inline dentro da classe exigiria a classe completa); o
     *   contexto_ começa nulo pela inicialização explícita abaixo.
     */
    struct ContextoFio { CoordenadorLote* c; Fio* f; };
    static inline thread_local ContextoFio contexto_{nullptr,nullptr};

    uint32_t n_;
    LoteDecodeMTP& real_;
    RecursosLoteHost rec_;
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<Fio>> fios_;
    std::string causa_="unknown cause";     ///< mensagem da última tarefa que falhou por conta própria, sob m_
    std::vector<AreaFixadaDecodeMTP*> areas_;
    std::vector<std::unique_ptr<LoteSequenciaDecode>> lotes_;
    std::vector<std::unique_ptr<ExecutorSequenciaLote>> procuradores_;
    std::map<std::pair<uint32_t,std::string>,ExecutorSequenciaLote*> formas_;
    std::map<std::vector<std::pair<uint32_t,std::string>>,ProgramaConjuntoLote> conjuntos_;
    std::map<uint32_t,std::function<void()>> concluidores_;
    std::vector<std::shared_ptr<Resultado>> injetadas_;
    std::vector<uint64_t> tabela_pendente_;  ///< por vaga: passo da tabela do Engram preparada e ainda não lançada, ou SEM_PASSO
    bool real_aberto_=false, real_fechado_=false;
    bool rodadaSozinha_=false;               ///< a rodada em curso tem uma tarefa só
    uint64_t trabalhoReal_=0;                ///< assinatura das formas lançadas no lote real (LoteDecodeMTP::definir_trabalho)
    std::set<std::string> formas_aguardam_;  ///< formas seguradas enquanto as de formas_adiantam_ lançam
    std::set<std::string> formas_adiantam_;  ///< formas que vão antes das seguradas

    /**
     * Corpo da thread de uma sequência: espera a vez, roda a tarefa, guarda o resultado e devolve a vez.
     * @param f fio da thread
     * @return void
     * @llmdoc Termina quando o destrutor pede saída. Grava a vaga na marca do stderr da thread (marca_sequencia.h):
     *   as linhas de métrica do laço e do prefill dessa vaga saem com ` seq=<s>`. A falha própria da tarefa fica em causa_,
     *   que as sequências abortadas por ela citam.
     */
    void laco_fio(Fio* f) {
        contexto_={this,f};
        sequencia_lote_stderr=int(f->seq);
        std::unique_lock<std::mutex> g(m_);
        for(;;) {
            cv_.wait(g,[&] { return f->vez || f->sair; });
            if(f->sair) return;
            auto tarefa=std::move(f->tarefa);
            auto res=f->resultado;
            const bool abortada=f->abortar;
            g.unlock();
            std::string r,causa;
            std::exception_ptr e;
            if(abortada) e=std::make_exception_ptr(std::runtime_error("juxtaposed batch: task aborted by another sequence's failure"));
            else {
                try { r=tarefa(); }
                catch(const std::exception& x) { e=std::current_exception();causa=x.what(); }
                catch(...) { e=std::current_exception();causa="non-standard exception"; }
            }
            g.lock();
            if(!causa.empty() && !f->abortar) causa_=std::move(causa);
            res->resposta=std::move(r);res->erro=e;
            f->ponto=Ponto::TERMINOU;f->vez=false;f->abortar=false;
            cv_.notify_all();
        }
    }
    /**
     * Posta uma tarefa na thread de uma sequência ociosa.
     * @param seq sequência
     * @param tarefa tarefa
     * @return std::shared_ptr<Resultado> resultado (preenchido ao terminar)
     * @throws std::logic_error: thread ocupada
     */
    std::shared_ptr<Resultado> postar(uint32_t seq,std::function<std::string()> tarefa) {
        Fio& f=*fios_[seq];
        if(f.ponto!=Ponto::OCIOSO && f.ponto!=Ponto::TERMINOU) throw std::logic_error("sequence thread busy");
        auto r=std::make_shared<Resultado>();
        f.tarefa=std::move(tarefa);f.resultado=r;f.ponto=Ponto::PRONTO;
        return r;
    }
    /**
     * Dá a vez a uma thread e espera ela ceder ou terminar.
     * @param f fio
     * @return void
     */
    void dar_vez(Fio& f) {
        std::unique_lock<std::mutex> g(m_);
        f.vez=true;
        cv_.notify_all();
        cv_.wait(g,[&] { return !f.vez; });
    }
    /**
     * Fio da tarefa em execução neste coordenador.
     * @return Fio& fio
     * @throws std::logic_error: chamada fora de uma rodada
     */
    Fio& fio_da_vez() const {
        if(contexto_.c!=this || !contexto_.f) throw std::logic_error("batch handover outside a round");
        return *contexto_.f;
    }
    /**
     * Cede a vez (dentro de uma tarefa) num ponto de encontro e espera a principal devolvê-la.
     * @param p ponto
     * @return void
     * @throws std::logic_error: fora de uma rodada
     * @throws std::runtime_error: rodada abortada por falha de outra vaga
     */
    void ceder(Ponto p) {
        Fio* f=&fio_da_vez();
        std::unique_lock<std::mutex> g(m_);
        if(f->abortar || f->sair) throw std::runtime_error("juxtaposed batch: round aborted by another sequence's failure: "+causa_);
        f->ponto=p;f->vez=false;
        cv_.notify_all();
        cv_.wait(g,[&] { return f->vez; });
        if(f->abortar || f->sair) throw std::runtime_error("juxtaposed batch: round aborted by another sequence's failure: "+causa_);
    }
    /** @return bool alguma tarefa (postada ou injetada) terminou com erro @llmdoc Só leitura. */
    bool algum_erro() const {
        for(const auto& f:fios_) if(f->ponto==Ponto::TERMINOU && f->resultado && f->resultado->erro) return true;
        return false;
    }
    /**
     * Desbloqueia com exceção as threads paradas num ponto de encontro (falha de outra sequência ou da resolução).
     * @return void
     */
    void abortar_parados() {
        for(bool algum=true;algum;) {
            algum=false;
            for(auto& f:fios_)
                if(f->ponto==Ponto::LANCAMENTO || f->ponto==Ponto::CONCLUSAO || f->ponto==Ponto::EXIGE_FECHADO || f->ponto==Ponto::PRONTO) {
                    f->abortar=true;f->ponto=Ponto::PRONTO;algum=true;
                    dar_vez(*f);
                }
        }
    }
    /**
     * Resolve os pontos de encontro quando todas as threads cederam (ver o cabeçalho da classe).
     * @return void
     * @throws std::runtime_error: falha da conclusão do lote real ou estado incoerente
     */
    void resolver() {
        std::vector<Fio*> lancamentos,fechamentos;
        for(auto& f:fios_) {
            if(f->ponto==Ponto::LANCAMENTO) lancamentos.push_back(f.get());
            else if(f->ponto==Ponto::CONCLUSAO || f->ponto==Ponto::EXIGE_FECHADO) fechamentos.push_back(f.get());
        }
        if(!lancamentos.empty()) {
            const auto prontos=lancaveis(lancamentos);
            lancar_agrupados(prontos);
            for(auto* f:prontos) f->ponto=Ponto::PRONTO;
            return;
        }
        if(fechamentos.empty()) return;
        if(real_aberto_) {
            bool injetou=false;
            for(uint32_t s=0;s<n_;++s) {
                auto& l=*lotes_[s];
                if(!l.no_real_ || l.fechado_) continue;
                Fio& f=*fios_[s];
                if(f.ponto==Ponto::CONCLUSAO) continue;
                if(f.ponto!=Ponto::OCIOSO && f.ponto!=Ponto::TERMINOU)
                    throw std::logic_error("sequence with an open batch stopped outside completion");
                const auto it=concluidores_.find(s);
                if(it==concluidores_.end()) throw std::logic_error("sequence with an open batch without a recorded completion");
                auto concluir=it->second;
                injetadas_.push_back(postar(s,[concluir] { concluir();return std::string(); }));
                injetou=true;
            }
            if(injetou) return;
            concluir_real();
        }
        for(auto* f:fechamentos) f->ponto=Ponto::PRONTO;
    }
    /**
     * Lançamentos pendentes que saem neste encontro, com a espera dos drafts (configurar_espera_drafts).
     * @param pendentes threads paradas em lançamento, em ordem crescente de vaga
     * @return std::vector<Fio*> só os das formas adiantadas, quando há seguradas e nenhuma outra; senão todos
     */
    std::vector<Fio*> lancaveis(const std::vector<Fio*>& pendentes) const {
        size_t segurados=0;
        std::vector<Fio*> adiantados;
        for(auto* f:pendentes) {
            const auto& forma=f->pedido->origem->forma_;
            if(formas_aguardam_.count(forma)) ++segurados;
            else if(formas_adiantam_.count(forma)) adiantados.push_back(f);
        }
        const bool esperar=segurados && !adiantados.empty() && segurados+adiantados.size()==pendentes.size();
        return esperar ? adiantados : pendentes;
    }
    /**
     * Lança os pendentes agrupados pela forma: cada grupo vai pelo programa conjunto registrado para as vagas dele, ou
     * cada lançamento do grupo sozinho pelo executor B1.
     * @param pendentes threads paradas em lançamento, em ordem crescente de vaga
     * @return void
     * @llmdoc Os grupos saem na ordem da primeira vaga de cada um e, dentro do grupo, em ordem crescente de vaga (a
     *   ordem das partes registradas). As exceções ficam nos pedidos. A ordem entre grupos não muda bits: cada vaga só lê
     *   e grava os próprios bancos e os comuns imutáveis.
     */
    void lancar_agrupados(const std::vector<Fio*>& pendentes) {
        std::vector<std::vector<Fio*>> grupos;
        for(auto* f:pendentes) {
            const auto it=std::find_if(grupos.begin(),grupos.end(),[&](const std::vector<Fio*>& g) {
                return g[0]->pedido->origem->forma_==f->pedido->origem->forma_;
            });
            if(it==grupos.end()) grupos.push_back({f});
            else it->push_back(f);
        }
        for(const auto& g:grupos) {
            // Mistura do FNV-1a de 64 bits: a ordem dos grupos e o tamanho de cada um entram na assinatura.
            trabalhoReal_=((trabalhoReal_^std::hash<std::string>{}(g[0]->pedido->origem->forma_))*1099511628211ull^g.size())*1099511628211ull;
            std::vector<std::pair<uint32_t,std::string>> chave;
            for(auto* f:g) chave.emplace_back(f->seq,f->pedido->origem->forma_);
            if(const auto it=conjuntos_.find(chave);it!=conjuntos_.end()) { lancar_conjunto(it->second,g);continue; }
            for(auto* f:g) lancar_sozinho(*f->pedido);
        }
    }
    /**
     * Lança um pedido sozinho pelo executor B1 da vaga, com as entradas originais (ids B1).
     * @param p pedido
     * @return void
     * @llmdoc A exceção do executor fica no pedido e a thread dona a relança.
     */
    void lancar_sozinho(Pedido& p) {
        try {
            auto& a=p.origem->alias_;
            const auto am=std::exchange(p.origem->amostragem_prox_,{});
            a.definir_amostragem_proximo(&am,1u);
            if(p.comEntradas) a.enfileirar_execucao_com_entradas(p.escritas,p.copia);
            else a.enfileirar_execucao();
        } catch(...) { p.erro=std::current_exception(); }
    }
    /**
     * Lança os pedidos de várias vagas num lançamento do programa conjunto.
     * @param p programa conjunto
     * @param pendentes threads paradas, na ordem das partes
     * @return void
     * @llmdoc As entradas de cada vaga são traduzidas pela vista dela (buffer B1 → buffer do programa) e vão todas na
     *   tabela de entradas do lançamento. Exceção vai a todos os pedidos.
     */
    void lancar_conjunto(ProgramaConjuntoLote& p,const std::vector<Fio*>& pendentes) {
        try {
            auto& ex=*p.executor;
            std::vector<megakernel::amostragem::ParamAmostragemDev> params_am;
            std::vector<EscritaImediataMTP> escritas;
            std::vector<CopiaDispositivoMTP> copias;
            for(size_t i=0;i<pendentes.size();++i) {
                const Pedido& q=*pendentes[i]->pedido;
                params_am.push_back(std::exchange(q.origem->amostragem_prox_,{}));
                const auto& mapa=p.vistas.at(i).b1_para_lote;
                for(const auto& w:q.escritas) if(w.dados || w.bytes) escritas.push_back({mapa.at(w.buffer),w.dados,w.bytes});
                if(q.copia.origem || q.copia.bytes) copias.push_back({mapa.at(q.copia.buffer),q.copia.origem,q.copia.bytes});
            }
            ex.definir_amostragem_proximo(params_am.data(),params_am.size());
            if(escritas.empty() && copias.empty()) ex.enfileirar_execucao();
            else ex.enfileirar_execucao_com_entradas_n(escritas.data(),escritas.size(),copias.data(),copias.size());
        } catch(...) {
            const auto e=std::current_exception();
            for(auto* f:pendentes) f->pedido->erro=e;
        }
    }
    /**
     * Conclui o lote real de todas as vagas com trabalho nele.
     * @return void
     * @throws std::runtime_error: erro do lote real
     */
    void concluir_real() {
        real_.definir_trabalho(std::exchange(trabalhoReal_,0u));
        real_.concluir();
        real_aberto_=real_fechado_=false;
        for(auto& l:lotes_) l->no_real_=false;
    }
    /**
     * Pedido de lançamento de um procurador: cede a vez até o encontro lançá-lo.
     * @param e procurador
     * @param escritas duas escritas imediatas, ou nulo sem entradas
     * @param copia cópia device→device, ou nulo sem entradas
     * @return void
     * @throws std::logic_error: lançamento fora do lote aberto da vaga ou fora de uma rodada
     * @throws a exceção do lançamento
     */
    void lancar(ExecutorSequenciaLote& e,const EscritaImediataMTP* escritas,const CopiaDispositivoMTP* copia) {
        const auto& l=*lotes_[e.seq_];
        if(!real_aberto_ || real_fechado_ || !l.aberto_ || !l.no_real_ || l.fechado_)
            throw std::logic_error("queued launch outside the open batch of sequence "+std::to_string(e.seq_));
        Pedido p;
        p.origem=&e;p.comEntradas=escritas!=nullptr;
        if(p.comEntradas) { p.escritas[0]=escritas[0];p.escritas[1]=escritas[1];p.copia=*copia; }
        Fio& f=fio_da_vez();
        f.pedido=&p;
        try { ceder(Ponto::LANCAMENTO); }
        catch(...) { f.pedido=nullptr;throw; }
        f.pedido=nullptr;
        if(p.erro) std::rethrow_exception(p.erro);
        marcar_tabela(e.seq_,engram::NivelQuente::SEM_PASSO);
    }
    /**
     * Registra a tabela do Engram pendente de uma vaga e protege do despejo as linhas da pendente mais antiga.
     * @param seq vaga
     * @param passo passo da tabela preparada, ou SEM_PASSO depois do lançamento que a lê
     * @return void
     * @llmdoc Depois do lançamento não há o que proteger: a gravação seguinte do nível quente entra atrás dele no mesmo
     *   stream.
     */
    void marcar_tabela(uint32_t seq,uint64_t passo) {
        tabela_pendente_[seq]=passo;
        rec_.quente->proteger_desde(*std::min_element(tabela_pendente_.begin(),tabela_pendente_.end()));
    }
    /**
     * Preparo do Engram com as linhas das tabelas pendentes protegidas do despejo.
     * @param seq vaga
     * @param preparar o preparo (no executor B1)
     * @return void
     * @throws std::runtime_error: os do preparo
     * @llmdoc O nível quente é um só para as vagas, e o lançamento conjunto lê as tabelas de todas depois do último
     *   preparo. Do preparo ao lançamento da vaga, as linhas usadas não perdem o slot (NivelQuente::proteger_desde); as
     *   mais antigas saem normalmente.
     */
    void preparar_engram_guardado(uint32_t seq,const std::function<void()>& preparar) {
        marcar_tabela(seq,rec_.quente->passo_atual()+1);
        preparar();
    }
};

inline void ExecutorSequenciaLote::ler(uint32_t buffer,void* dados,uint64_t bytes) {
    c_.exigir_lote_fechado();alias_.ler(buffer,dados,bytes);
}
/**
 * @copydoc ExecutorServe::ler_logits_verify
 * @llmdoc Só vale para o lançamento sozinho da vaga (o `passo`), que vai ao executor B1 dela.
 */
inline void ExecutorSequenciaLote::ler_logits_verify(float* destino,uint64_t elementos) {
    c_.exigir_lote_fechado();alias_.ler_logits_verify(destino,elementos);
}
inline void ExecutorSequenciaLote::preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
    c_.preparar_engram_guardado(seq_,[&] { alias_.preparar_engram_bloco_no_fluxo(tokens,contexto); });
}
/**
 * @copydoc ExecutorServe::adiantar_verify
 * @llmdoc Direto ao executor B1, só com a vaga sozinha na rodada e o lote real fechado: a conclusão dos drafts espera então o
 *   evento deles. Com o lote real aberto ela esperaria a fila inteira, que está parada até a entrega do Engram.
 */
inline bool ExecutorSequenciaLote::adiantar_verify(int32_t ancora,const std::array<uint64_t,3>& propostas,uint64_t espelho_i64,
                                                   const megakernel::amostragem::ParamAmostragemDev& amostragem,void* resumo_36b) {
    if(!c_.rodada_sozinha() || !c_.real_fechado_) return false;
    return alias_.adiantar_verify(ancora,propostas,espelho_i64,amostragem,resumo_36b);
}
/**
 * @copydoc ExecutorServe::entregar_engram_adiado
 * @llmdoc O verify que lê a tabela já está na fila atrás da gravação: depois da entrega não sobra tabela pendente a proteger.
 */
inline void ExecutorSequenciaLote::entregar_engram_adiado(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
    c_.preparar_engram_guardado(seq_,[&] { alias_.entregar_engram_adiado(tokens,contexto); });
    c_.marcar_tabela(seq_,engram::NivelQuente::SEM_PASSO);
}
inline void ExecutorSequenciaLote::enfileirar_execucao() { c_.lancar(*this,nullptr,nullptr); }
inline void ExecutorSequenciaLote::enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) {
    c_.lancar(*this,escritas,&copia);
}
/**
 * @copydoc ExecutorServe::enfileirar_publicacao_ple
 * @llmdoc O lançamento do publicador passa pelo encontro e vai num lançamento só quando as vagas publicam juntas.
 */
inline void ExecutorSequenciaLote::enfileirar_publicacao_ple(const int32_t* bonus) {
    if(!publicador_) throw std::runtime_error("queued PLE MTP publication without a publisher in the batch");
    if(bonus) {
        if(*bonus<0 || *bonus>3) throw std::runtime_error("queued PLE MTP publication with a bonus outside 0..3");
        publicador_->enfileirar_escrita(bonus_,bonus,4);
    }
    publicador_->enfileirar_execucao();
}
/**
 * @copydoc ExecutorServe::suporta_publicacao_verify_fundida
 * @llmdoc Só com a vaga sozinha na rodada: com mais, o lançamento pode ir a um programa conjunto no lugar do executor B1.
 */
inline bool ExecutorSequenciaLote::suporta_publicacao_verify_fundida() const noexcept {
    return c_.rodada_sozinha() && alias_.suporta_publicacao_verify_fundida();
}
/**
 * @copydoc ExecutorServe::definir_publicar_no_verify_proximo
 * @llmdoc Repassado ao executor B1 só com a vaga sozinha na rodada, quando o verify vai por ele.
 */
inline void ExecutorSequenciaLote::definir_publicar_no_verify_proximo(bool ativo) noexcept {
    if(c_.rodada_sozinha()) alias_.definir_publicar_no_verify_proximo(ativo);
}
/**
 * @copydoc ExecutorServe::definir_amostragem_proximo
 * @llmdoc Guarda o parâmetro da vaga para repasse ao executor B1 (sozinho) ou ao conjunto.
 */
inline void ExecutorSequenciaLote::definir_amostragem_proximo(const megakernel::amostragem::ParamAmostragemDev* params,
                                                              size_t n) noexcept {
    amostragem_prox_=(params && n>=1u) ? params[0] : megakernel::amostragem::ParamAmostragemDev{};
}
/**
 * @copydoc ExecutorServe::enfileirar_leitura_resumo_verify
 * @llmdoc Repassado ao executor B1 só com a vaga sozinha na rodada; com mais, devolve false para as três leituras padrão.
 */
inline bool ExecutorSequenciaLote::enfileirar_leitura_resumo_verify(void* destino_36b) {
    return c_.rodada_sozinha() && alias_.enfileirar_leitura_resumo_verify(destino_36b);
}

/**
 * @copydoc LoteDecodeMTP::iniciar
 * @llmdoc Com o lote real fechado e enviado (só lotes fechados nele), espera a conclusão dele; sem lote real aberto,
 *   abre um. A vaga passa a ter trabalho no lote real.
 */
inline void LoteSequenciaDecode::iniciar() {
    if(aberto_) throw std::runtime_error("sequence decode batch already open");
    if(c_.real_fechado_) c_.ceder(CoordenadorLote::Ponto::EXIGE_FECHADO);
    if(!c_.real_aberto_) { c_.real_.iniciar();c_.real_aberto_=true; }
    aberto_=true;fechado_=false;no_real_=true;
}
/**
 * @copydoc LoteDecodeMTP::concluir
 * @llmdoc Com trabalho no lote real aberto, cede até a conclusão dele.
 */
inline void LoteSequenciaDecode::concluir() {
    if(!aberto_) throw std::runtime_error("completion of a closed decode batch in the sequence");
    if(no_real_) c_.ceder(CoordenadorLote::Ponto::CONCLUSAO);
    if(no_real_) throw std::logic_error("sequence batch still open after completion");
    aberto_=fechado_=false;
}
/**
 * @copydoc LoteDecodeMTP::fechar
 * @llmdoc O lote real é fechado (enviado) quando todas as sequências com trabalho nele já fecharam o seu.
 */
inline void LoteSequenciaDecode::fechar() {
    if(!aberto_ || fechado_ || !no_real_) throw std::runtime_error("decode batch close outside the open one in the sequence");
    fechado_=true;
    if(!c_.real_aberto_ || c_.real_fechado_) return;
    for(auto& l:c_.lotes_) if(l->no_real_ && !l->fechado_) return;
    c_.real_.fechar();c_.real_fechado_=true;
}
/**
 * @copydoc LoteDecodeMTP::marcar_fim
 * @throws std::logic_error: outra vaga na rodada, que poderia lançar depois da marca
 * @llmdoc Direto ao lote real, só com a vaga sozinha na rodada.
 */
inline void LoteSequenciaDecode::marcar_fim() {
    if(!c_.rodada_sozinha()) throw std::logic_error("early end mark with another sequence in the round");
    c_.real_.marcar_fim();
}
/** @copydoc LoteDecodeMTP::esquecer_marca @llmdoc Só a vaga sozinha na rodada deixa marca: com mais, não há o que esquecer. */
inline void LoteSequenciaDecode::esquecer_marca() noexcept { c_.real_.esquecer_marca(); }
/**
 * Plano textual do lote: o que o protocolo sabe do prefill de cada vaga e os ganchos do HOST.
 * @llmdoc O prompt vai em linhas `bloco`, e a cauda de menos de 16 tokens em `passo` (tokens_linha). A linha que termina o
 *   prompt guarda o prefixo perto do fim dele, com o executor copiando os estados no meio da linha, e a volta da conversa
 *   recomeça dali (guarda_do_prompt). O último múltiplo de 2048 do prompt também fica guardado, para o pedido que divide só
 *   o começo: no fim da linha que termina nele ou no meio da linha final, que leva os blocos cheios e a cauda juntos para
 *   ler os pesos dos especialistas uma vez só (fronteira_na_linha). Todo gancho é obrigatório, menos os da NPU (os quatro
 *   juntos, só com a sessão E3) e os de imagem (ler_pixels e torre_visao, só com imagem_linhas_max).
 *   Ganchos Radix: o `entrar` aceito pela árvore fixa o nó (radix_fixar), e a fixação é solta (radix_soltar) logo depois
 *   do radix_restaurar da primeira linha ou na recusa que zera a vaga antes dele.
 */
struct PlanoTextoLote {
    uint32_t contexto=0;                                        ///< tokens por vaga: prompt mais saída
    uint32_t capacidade_bloco=0;                                ///< maior linha `bloco` do executor grande (4096 ou mais)
    std::function<void(uint32_t,uint32_t,uint32_t)> admitir;    ///< vaga, total, máximo
    /// Valida e reserva a capacidade do pool KV no `entrar` (vaga, total, máximo, base, radixExterno); a RecusaProtocolo
    /// `"pool_kv_cheio ..."` vira `recusado_seq`.
    std::function<void(uint32_t,uint32_t,uint32_t,uint32_t,bool)> verificar_pool_kv;
    /// Cancela a reserva de admissão e a fixação local da vaga em recusa antes da GPU ou no `fim`.
    std::function<void(uint32_t)> cancelar_reserva_pool_kv;
    std::function<void(uint32_t)> conferir_fim;                 ///< vaga: fim do lote do prefill grande dela
    uint32_t estacionamento_sozinha=0;                          ///< bancos do draft estacionado registrados nos laços
    std::function<void(uint32_t,uint32_t,uint32_t)> abrir_NPU;  ///< vaga, total, base: abre a requisição NPU da vaga
    std::function<void(uint32_t)> cancelar_NPU;                 ///< vaga: desfaz a abertura na recusa da primeira linha
    std::function<void(uint32_t)> concluir_NPU;                 ///< vaga: conclui a requisição NPU depois da linha que consome G
    std::function<std::optional<uint32_t>()> dono_NPU;          ///< vaga dona da requisição NPU aberta; sem valor = nenhuma
    std::function<bool(int32_t,uint64_t)> radix_fixar;          ///< fixa o nó (G, fnv) da árvore compartilhada, se existir
    std::function<void(int32_t,uint64_t)> radix_soltar;         ///< solta a fixação do nó (G, fnv)
    std::function<void(uint32_t,bool)> radix_guardar;           ///< publica snapshot da vaga na árvore compartilhada
    std::function<void(uint32_t)> radix_finalizar_draft;        ///< conclui a cópia do cache QSA draft da vaga
    std::function<std::vector<int32_t>(uint32_t,int32_t,uint64_t)> radix_restaurar; ///< restaura (G, fnv) na vaga e devolve ids
    /// Assinatura multimodal do nó (G, fnv) da árvore Radix; nula sem o nó.
    std::function<const AssinaturaMultimodal*(int32_t,uint64_t)> radix_assinatura;
    uint32_t imagem_linhas_max=0;                               ///< tokens de imagem por requisição; 0 = recusa imagem
    /// Copia os pixels BF16 de uma imagem da seção nomeada (nome, deslocamento, bytes).
    std::function<std::vector<uint16_t>(const std::string&,uint64_t,uint64_t)> ler_pixels;
    /// Dada a grade em patches (1, 2h, 2w) de cada imagem da requisição até aqui, devolve vazio quando a chamada cabe na
    /// memória reservada da torre, senão o motivo da recusa (TorreVisaoServeHIP::motivo_recusa).
    std::function<std::string(const std::vector<std::array<uint32_t,3>>&)> torre_visao;
    static constexpr uint32_t BLOCO=2048;           ///< sub-bloco cheio do prefill, o que a NPU recebe
    static constexpr uint32_t PAGINA=16;            ///< a guarda fina termina no fim de uma página da QSA
    static constexpr uint32_t CAUDA_MINIMA=16;      ///< cauda menor vai em `passo`
    static constexpr uint32_t SUBBLOCO_MINIMO=65;   ///< menor sub-bloco ao lado da guarda fina (RESTO_MAXIMO_M8B + 1)
    static constexpr uint32_t LINHA_COM_GUARDA=2*SUBBLOCO_MINIMO+PAGINA-1;  ///< menor linha final que sempre tem a guarda fina
    /**
     * Última posição em que o prompt guarda o prefixo.
     * @param total tokens do prompt
     * @param base prefixo reaproveitado
     * @return uint32_t guarda fina, a SUBBLOCO_MINIMO tokens ou mais do fim; sem lugar para ela, o último múltiplo de BLOCO
     *   do prompt (base múltipla de BLOCO) ou 0 (as outras: o prefixo da base continua valendo)
     * @throws Não lança.
     * @llmdoc Mesma conta de `guarda_do_prompt` do servidor. A volta da conversa repete o prompt menos os tokens que abrem a
     *   resposta, então recomeça da guarda fina.
     */
    static uint32_t guarda_do_prompt(uint32_t total,uint32_t base) noexcept {
        const uint32_t cheio=total/BLOCO*BLOCO,inicio=base%BLOCO ? base : cheio;
        const uint32_t fina=total<SUBBLOCO_MINIMO ? 0u : (total-SUBBLOCO_MINIMO)/PAGINA*PAGINA;
        if(fina>=inicio+SUBBLOCO_MINIMO) return fina;
        return base%BLOCO ? 0u : cheio;
    }
    /**
     * Tokens da próxima linha do prompt.
     * @param consumidos tokens do prompt já consumidos, menos que o total
     * @param total tokens do prompt
     * @param base prefixo reaproveitado
     * @return uint32_t tokens de uma linha `bloco`, ou 1 para um `passo`
     * @throws Não lança.
     * @llmdoc Mesma conta de `plano_prefill_reaproveitado` do servidor. Com base múltipla de BLOCO (ou 0), as linhas
     *   começam em múltiplos de BLOCO: o MoE decide a rota de cada especialista por segmento de BLOCO tokens, então o
     *   prompt dá os mesmos bits em qualquer divisão dessas. A cauda de LINHA_COM_GUARDA tokens ou mais vai na mesma linha
     *   dos blocos cheios que couberem; a menor vai sozinha, em `passo` abaixo de CAUDA_MINIMA. Com a base na guarda fina,
     *   as linhas vão cheias, e a penúltima cede BLOCO tokens quando a última ficaria sem lugar para a guarda.
     */
    uint32_t tokens_linha(uint32_t consumidos,uint32_t total,uint32_t base) const noexcept {
        const uint32_t cheio=total/BLOCO*BLOCO,resta=total-consumidos;
        if(base%BLOCO==0) {
            if(total-cheio>=LINHA_COM_GUARDA) return std::min(capacidade_bloco,resta);
            if(consumidos<cheio) return std::min(capacidade_bloco,cheio-consumidos);
            return resta<CAUDA_MINIMA ? 1u : resta;
        }
        if(resta<=capacidade_bloco) return resta;
        return resta-capacidade_bloco>=LINHA_COM_GUARDA ? capacidade_bloco : capacidade_bloco-BLOCO;
    }
    /**
     * Tokens da linha antes da guarda fina, quando a linha a tem no meio.
     * @param consumidos tokens do prompt antes da linha
     * @param linhas tokens da linha
     * @param total tokens do prompt
     * @param base prefixo reaproveitado
     * @return uint32_t 0 quando a linha não termina o prompt ou não tem lugar para a guarda
     * @throws Não lança.
     */
    static uint32_t guarda_na_linha(uint32_t consumidos,uint32_t linhas,uint32_t total,uint32_t base) noexcept {
        const uint32_t guarda=guarda_do_prompt(total,base);
        return consumidos+linhas==total && guarda<total && guarda>=consumidos+SUBBLOCO_MINIMO ? guarda-consumidos : 0u;
    }
    /**
     * Tokens da linha antes da última fronteira de BLOCO do prompt, quando a linha passa por ela e pela guarda fina.
     * @param consumidos tokens do prompt antes da linha
     * @param linhas tokens da linha
     * @param total tokens do prompt
     * @param base prefixo reaproveitado
     * @return uint32_t 0 quando a linha começa na fronteira ou depois dela, ou não tem as duas guardas
     * @throws Não lança.
     * @llmdoc Mesma conta de `fronteira_na_linha` do servidor. Só existe com base múltipla de BLOCO, e então a fronteira é o
     *   começo do último sub-bloco da linha, que o executor confere.
     */
    static uint32_t fronteira_na_linha(uint32_t consumidos,uint32_t linhas,uint32_t total,uint32_t base) noexcept {
        const uint32_t cheio=total/BLOCO*BLOCO;
        return base%BLOCO==0 && cheio>consumidos && guarda_na_linha(consumidos,linhas,total,base) ? cheio-consumidos : 0u;
    }
    /**
     * Fim dos sub-blocos cheios do prompt, os que a NPU recebe.
     * @param total tokens do prompt
     * @param base prefixo reaproveitado
     * @return uint32_t base mais BLOCO por sub-bloco cheio, pela partição do executor
     * @throws Não lança.
     * @llmdoc O último sub-bloco com menos de SUBBLOCO_MINIMO linhas toma linhas do cheio anterior
     *   (particionar_na_guarda_M8B), que deixa de ser cheio.
     */
    static uint32_t fim_blocos_cheios(uint32_t total,uint32_t base) noexcept {
        if(base%BLOCO==0) return total/BLOCO*BLOCO;
        if(!guarda_do_prompt(total,base)) return base;
        const uint32_t cheios=(total-base)/BLOCO,sobra=(total-base)%BLOCO;
        return base+(cheios-(cheios && sobra && sobra<SUBBLOCO_MINIMO ? 1u : 0u))*BLOCO;
    }
    /**
     * Confere que o plano está completo.
     * @return void
     * @throws std::runtime_error contexto, capacidade ou gancho ausente
     */
    void conferir() const {
        const size_t npu=size_t(bool(abrir_NPU))+size_t(bool(cancelar_NPU))+size_t(bool(concluir_NPU))+size_t(bool(dono_NPU));
        if(!contexto || capacidade_bloco<2*BLOCO || !admitir || !verificar_pool_kv ||
           !cancelar_reserva_pool_kv || !conferir_fim || !radix_fixar || !radix_soltar || !radix_guardar ||
           !radix_finalizar_draft || !radix_restaurar || !radix_assinatura || npu%4 ||
           (imagem_linhas_max && (!ler_pixels || !torre_visao)))
            throw std::runtime_error("incomplete batch text plan");
    }
};

/**
 * Lê os campos de reaproveitamento do `entrar` do lote com prefixo por vaga, sem tocar estado algum.
 * @param campos texto `reaproveitar=<G> fnv=<hex>` (um espaço entre os dois campos, nada mais)
 * @param base recebe G quando a sintaxe é válida
 * @param fnv recebe o hash dos G ids quando a sintaxe é válida
 * @return std::string vazio com a sintaxe válida; senão o motivo da recusa
 * @llmdoc Decimal sem sinal de até 9 dígitos, maior que zero e múltiplo de 16, e hexadecimal de 1 a 16 dígitos. A
 *   conferência contra o prefixo guardado da vaga é do atender_entrar.
 */
inline std::string ler_reaproveitamento_lote(const std::string& campos,uint64_t& base,uint64_t& fnv) {
    static const std::string sintaxe="entrar requires <total> <maximo> [reaproveitar=<G> fnv=<hex>]";
    const size_t espaco=campos.find(' ');
    if(espaco==std::string::npos || campos.rfind("reaproveitar=",0)!=0 || campos.compare(espaco+1,4,"fnv=")!=0)
        return sintaxe;
    const std::string decimal=campos.substr(13,espaco-13),hexa=campos.substr(espaco+5);
    if(decimal.empty() || decimal.size()>9 || decimal.find_first_not_of("0123456789")!=std::string::npos ||
       hexa.empty() || hexa.size()>16 || hexa.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)
        return sintaxe;
    base=std::stoull(decimal);
    fnv=std::stoull(hexa,nullptr,16);
    if(!base || base%PlanoTextoLote::PAGINA) return "reaproveitar requires a multiple of 16 greater than zero";
    return {};
}

/**
 * Protocolo LOTE-MUX v1 sobre o coordenador do lote.
 *
 * @llmdoc Linhas (servidor → motor) e respostas, `<s>` de 0 a N−1:
 *   - `entrar <s> <total> <maximo>` → `entrou <s>`: abre a vaga livre para um prompt de `<total>` tokens e até
 *     `<maximo>` de saída. Só estado HOST do protocolo; nada toca o dispositivo.
 *   - `entrar <s> <total> <maximo> reaproveitar=<G> fnv=<hex>` → `entrou <s>` abre a vaga a partir do prefixo [0, G) que
 *     ela guardou, ou de um nó da árvore Radix, conferido (posição e hash) antes de qualquer mudança (divergência =
 *     `recusado_seq`); a primeira linha retoma o prefixo antes de ser atendida. Sem `reaproveitar`, a primeira linha
 *     aceita descarta o prefixo anterior da vaga. A linha do prompt que termina na guarda G (último múltiplo de 2048,
 *     acima da base) ou passa pelas guardas do fim guarda o prefixo da vaga depois da resposta, antes da linha seguinte.
 *   - VISAO-PREFILL (só com imagem_linhas_max): `imagem <s> <inicio> <t> <h> <w> <hash> pixels <seção> <deslocamento>
 *     <bytes>`, que a torre de visão transforma em vetores, ou `... prefixo`, sem dado, para a imagem inteira antes da
 *     base G → `imagem <s> <linhas>`, entre o `entrar` e a primeira linha do prompt, uma por imagem em ordem de slot. A
 *     primeira linha do prompt confere, com a base G, a assinatura multimodal contra a do prefixo guardado, e leva as
 *     imagens ao laço (LacoServeMTP::definir_multimodal) antes da retomada. Recusa limpa (antes da primeira linha)
 *     devolve a vaga a livre; `imagem` depois da primeira linha é recusada sem mudar nada.
 *   - `bloco <s> <posição> <ids...>` → `argmax <s> <id|omitido>`: linha do prompt da vaga (`omitido` nos blocos
 *     intermediários, sem cabeça).
 *   - `passo <s> <id> <posição>` → `argmax <s> <id>`: cauda do prompt, pelo prefill grande, ou um token da geração, pelo
 *     verify do `mtp_lote` com uma linha comprometida.
 *   - log-probabilidades: com `logprobs=<k>` (1 a 20) no `entrar`, todo `argmax <s> <id>` da vaga termina em
 *     ` logprobs=<id>:<lp>,<id1>:<lp1>,...` (o token devolvido e os k mais prováveis, sem temperatura nem cortes); o
 *     condutor gera por `passo`, porque o `mtp_lote` não devolve logits.
 *   - `mtp_lote <s> <âncora> <posição> <limite> [...]` → `aceitos_lote <s> <n> <ids...> [...]`: um passo MTP de cada
 *     vaga listada, na ordem do pedido; os lançamentos compatíveis vão juntos.
 *   - `fim <s>` → `fim <s>`: só com o prompt inteiro consumido; fecha a requisição do laço e libera a vaga.
 *   Recusa limpa por vaga: `recusado_seq <s> <motivo>`, sem estado tocado (uma recusa na primeira linha do prompt devolve
 *   a vaga a livre). Linha sem vaga legível ou `mtp_lote` recusado inteiro: `recusado <motivo>`. Erro depois de o estado
 *   mudar é fatal. Antes de toda linha que não é `mtp_lote`, o lote real do decode é concluído. Depois da resposta de
 *   `bloco` e `passo`, o draft-prefill da vaga roda na thread dela, antes da linha seguinte: ele nunca atravessa a linha de
 *   outra vaga (a arena do prefill é comum).
 *   VAGA-SOZINHA: quando a vaga é a única aberta, as últimas linhas `bloco` intermediárias do prompt, tantas quantos os
 *   bancos, deixam o draft-prefill pendente; a linha seguinte da vaga o estaciona no banco comum, e a última roda
 *   estacionados e pendente numa chamada, depois do primeiro token. Um `entrar` aceito de outra vaga, ou o fim do
 *   protocolo, conclui antes, na thread da dona, o draft adiado (assentar_adiado).
 *   Com a NPU, o prefixo [base, G) de um prompt é uma requisição da sessão E3 única: a primeira linha do prompt com G
 *   acima da base a abre (ou recebe `recusado_seq` se outra vaga tem uma aberta), a recusa dessa linha a cancela e a
 *   resposta da linha que leva os consumidos a G ou além a conclui antes da linha seguinte.
 */
class ServeLoteJustaposto {
public:
    /**
     * @param coordenador coordenador com os procuradores e programas já registrados
     * @param lacos um laço por vaga, ligado aos procuradores dela
     * @param plano plano textual do lote
     * @throws std::runtime_error: número de laços diferente de N, laço nulo ou plano incompleto
     * @llmdoc Registra no coordenador a conclusão de cada vaga (concluir_lote_decode do laço).
     */
    ServeLoteJustaposto(CoordenadorLote& coordenador,std::vector<LacoServeMTP*> lacos,PlanoTextoLote plano)
        :c_(coordenador),lacos_(std::move(lacos)),plano_(std::move(plano)),vagas_(lacos_.size()) {
        if(lacos_.size()!=c_.sequencias()) throw std::runtime_error("batch with a loop count different from the sequences");
        plano_.conferir();
        for(uint32_t s=0;s<lacos_.size();++s) {
            if(!lacos_[s]) throw std::runtime_error("null loop in the batch");
            auto* l=lacos_[s];
            c_.registrar_conclusao(s,[l] { l->concluir_lote_decode(); });
        }
    }

    /**
     * Atende uma linha do protocolo LOTE-MUX v1.
     * @param linha linha sem '\n'
     * @param depois recebe a ação a rodar depois de a resposta ser publicada (vazia quando não há)
     * @return std::string resposta (inclusive `recusado_seq <s> <motivo>`)
     * @throws RecusaProtocolo: linha sem vaga legível ou `mtp_lote` recusado inteiro (vira `recusado <motivo>`)
     * @throws std::runtime_error: erro depois de o estado mudar ou falha do dispositivo (fatal)
     */
    std::string atender(std::string linha,std::function<void()>& depois) {
        depois=nullptr;
        if(!linha.empty() && linha.back()=='\r') linha.pop_back();
        const size_t espaco=linha.find(' ');
        const std::string comando=linha.substr(0,espaco);
        const std::string resto=espaco==std::string::npos ? std::string() : linha.substr(espaco+1);
        if(comando=="mtp_lote") return atender_mtp_lote(resto);
        if(comando!="entrar" && comando!="bloco" && comando!="passo" && comando!="fim" &&
           !(comando=="imagem" && plano_.imagem_linhas_max))
            throw RecusaProtocolo("line outside the batch protocol");
        std::istringstream e(resto);
        long long s=-1;
        if(!(e>>s) || s<0 || s>=(long long)lacos_.size()) throw RecusaProtocolo(comando+" without a batch slot");
        std::string argumentos;
        std::getline(e>>std::ws,argumentos);
        const uint32_t vaga=uint32_t(s);
        if(comando=="entrar") return atender_entrar(vaga,argumentos);
        if(comando=="imagem") return atender_imagem(vaga,argumentos);
        if(comando=="fim") return atender_fim(vaga,argumentos);
        return atender_prompt(vaga,comando,argumentos,depois);
    }
    /**
     * Atende linhas até EOF, uma resposta por linha (flush), com as recusas limpas e o draft-prefill depois da
     * resposta.
     * @param entrada fluxo do protocolo
     * @param saida destino das respostas
     * @return void
     * @throws std::runtime_error: os de atender (menos RecusaProtocolo) ou protocolo fechado
     */
    void rodar(std::istream& entrada,std::FILE* saida) {
        std::string linha;
        while(std::getline(entrada,linha)) {
            std::function<void()> depois;
            std::string r;
            try { r=atender(linha,depois); }
            catch(const RecusaProtocolo& recusa) { responder_recusa(saida,recusa.what());continue; }
            if(std::fprintf(saida,"%s\n",r.c_str())<0 || std::fflush(saida)) throw std::runtime_error("batch protocol closed");
            if(depois) depois();
        }
    }
    /**
     * Conclui o lote de todas as sequências (fim do protocolo, antes do fechamento do host).
     * @return void
     * @throws std::runtime_error: os de concluir_lote_decode e os de assentar_adiado
     * @llmdoc Um protocolo que fecha no meio do prompt da vaga sozinha deixaria o draft-prefill adiado sem rodar; antes do
     *   lote do decode, ele é concluído na thread da dona (assentar_adiado).
     */
    void concluir_tudo() {
        assentar_adiado(SEM_DONO);
        std::vector<CoordenadorLote::Tarefa> tarefas;
        for(uint32_t s=0;s<lacos_.size();++s) {
            auto* l=lacos_[s];
            tarefas.push_back({s,[l] { l->concluir_lote_decode();return std::string(); }});
        }
        c_.rodar(tarefas);
    }

private:
    /** Estado textual de uma vaga. */
    struct Vaga {
        bool aberta=false;        ///< `entrar` aceito e `fim` ainda não atendido
        uint32_t total=0;         ///< tokens do prompt
        uint32_t maximo=0;        ///< tokens de saída declarados (o servidor para a geração; aqui só a conta do contexto)
        uint32_t consumidos=0;    ///< tokens do prompt já atendidos (começa na base)
        uint32_t base=0;          ///< tokens reaproveitados do prefixo guardado (0 = recalcula desde 0)
        uint64_t fnv=0;           ///< fnv1a64_prefixo dos `base` ids, conferido no `entrar`
        bool radixExterno=false;  ///< a retomada vem da árvore Radix compartilhada
        bool radixFixado=false;   ///< o nó (base, fnv) está fixado na árvore por esta vaga, ainda sem restaurar
        std::vector<int32_t> ids; ///< ids do prompt desde a posição 0, para a guarda em G
        RequisicaoMultimodal multimodal;  ///< imagens das linhas `imagem` (vazia = texto puro)
        FonteVetoresImagem fonte;         ///< pixels das imagens, uma linha de vetor por token de imagem
    };
    /** Linha do prompt já lida e conferida contra o plano (validar_linha_prompt). */
    struct LinhaPrompt {
        uint32_t avancar=0;           ///< tokens do prompt que a linha consome
        std::vector<int32_t> tokens;  ///< ids de uma linha `bloco`, na ordem; vazio em `passo`
        PedidoPasso passo;            ///< token e posição de uma linha `passo`
    };
    CoordenadorLote& c_;
    std::vector<LacoServeMTP*> lacos_;
    PlanoTextoLote plano_;
    std::vector<Vaga> vagas_;
    static constexpr uint32_t SEM_DONO=UINT32_MAX;  ///< nenhuma vaga com draft-prefill adiado
    uint32_t donoAdiado_=SEM_DONO;  ///< vaga com draft-prefill adiado entre linhas (pendente ou estacionado)

    /**
     * VAGA-SOZINHA: diz se a vaga é a única aberta no lote.
     * @param vaga vaga
     * @return bool verdadeiro se nenhuma outra vaga tem `entrar` aceito e `fim` ainda não atendido
     * @llmdoc Só estado HOST do protocolo; decide, linha a linha, se a vaga pode estacionar e adiar o draft-prefill.
     */
    bool sozinha(uint32_t vaga) const noexcept {
        for(uint32_t s=0;s<vagas_.size();++s) if(s!=vaga && vagas_[s].aberta) return false;
        return true;
    }
    /**
     * VAGA-SOZINHA: conclui, na thread da dona, o draft-prefill adiado de outra vaga antes de a vaga nova entrar.
     * @param vaga vaga que acaba de ter o `entrar` aceito, ou SEM_DONO no fim do protocolo (concluir_tudo)
     * @return void
     * @throws std::runtime_error os de LacoServeMTP::concluir_draft_prefill_pendente (fatal)
     * @llmdoc Sem dono, ou com a própria vaga como dona, não faz nada. Senão conclui o draft da dona (estacionados e
     *   pendente numa chamada, na ordem causal), que libera a arena comum e o banco antes de qualquer linha da vaga nova. A
     *   dona segue o prompt dali em diante sem adiar, porque já não está sozinha.
     */
    void assentar_adiado(uint32_t vaga) {
        if(donoAdiado_==SEM_DONO || donoAdiado_==vaga) return;
        const uint32_t dona=donoAdiado_;
        auto* laco=lacos_[dona];
        donoAdiado_=SEM_DONO;
        c_.rodar({{dona,[this,laco,dona] {
            laco->concluir_draft_prefill_pendente();
            plano_.radix_finalizar_draft(dona);
            return std::string();
        }}});
    }
    /**
     * VAGA-SOZINHA: conta as linhas `bloco` que ainda faltam no prompt da vaga, pelo plano de validar_linha_prompt.
     * @param v vaga, com consumidos já avançado pela linha atendida
     * @return uint32_t linhas `bloco` que faltam até o fim do prompt; 0 se o prompt acabou ou se o resto inclui `passo`
     * @throws Nenhuma
     * @llmdoc Linhas de PlanoTextoLote::tokens_linha até o fim do prompt. Com cauda menor que 16, o resto vai em `passo`,
     *   que conclui estacionados e pendente antes do alvo dele: adiar não tiraria draft nenhum do TTFT e a conta devolve 0.
     */
    uint32_t linhas_bloco_restantes(const Vaga& v) const {
        uint32_t linhas=0;
        for(uint32_t c=v.consumidos;c<v.total;++linhas) {
            const uint32_t tokens=plano_.tokens_linha(c,v.total,v.base);
            if(tokens==1u) return 0;
            c+=tokens;
        }
        return linhas;
    }

    /**
     * Monta a recusa limpa de uma vaga e a registra no stderr.
     * @param vaga vaga
     * @param motivo motivo (vira ASCII de uma linha)
     * @return std::string `recusado_seq <s> <motivo>`
     */
    std::string recusar_vaga(uint32_t vaga,const std::string& motivo) {
        const std::string texto=motivo_ASCII_recusa(motivo);
        std::fprintf(stderr,"recusa_protocolo estado=sem_mudanca seq=%u motivo=\"%s\"\n",vaga,texto.c_str());
        std::fflush(stderr);
        return "recusado_seq "+std::to_string(vaga)+" "+texto;
    }
    /**
     * Solta a fixação do nó Radix que a vaga segura desde o `entrar`, se ainda segura.
     * @param v vaga
     * @return void
     * @throws std::logic_error os de radix_soltar (fixação fora de par, fatal)
     * @llmdoc Chamado logo depois do radix_restaurar da primeira linha e antes de cada recusa que zera a vaga
     *   (v=Vaga{}) na primeira linha; sem fixação não faz nada.
     */
    void soltar_radix(Vaga& v) {
        if(!v.radixFixado) return;
        v.radixFixado=false;
        plano_.radix_soltar(int32_t(v.base),v.fnv);
    }
    /**
     * Recusa uma linha anterior ao prefill e devolve a vaga a livre.
     * @param vaga vaga aberta, com nada consumido além da base e o laço fechado
     * @param motivo motivo da recusa
     * @return std::string `recusado_seq <s> <motivo>`
     * @throws std::logic_error os de radix_soltar
     * @llmdoc Só estado HOST: solta a reserva do pool KV e a fixação Radix antes de esquecer a vaga.
     */
    std::string recusar_primeira_linha(uint32_t vaga,const std::string& motivo) {
        plano_.cancelar_reserva_pool_kv(vaga);
        soltar_radix(vagas_[vaga]);
        vagas_[vaga]=Vaga{};
        return recusar_vaga(vaga,motivo);
    }
    /**
     * `entrar <s> <total> <maximo> [reaproveitar=<G> fnv=<hex>]`: abre a vaga, sem tocar o dispositivo.
     * @param vaga vaga
     * @param argumentos `<total> <maximo> [reaproveitar=<G> fnv=<hex>]` e os campos de amostragem
     * @return std::string `entrou <s>` ou `recusado_seq <s> <motivo>`
     * @throws std::runtime_error: os do gancho admitir que não são RecusaProtocolo e os de assentar_adiado (fatal)
     * @llmdoc Recusa limpa: argumentos malformados, vaga ocupada, total ou máximo menor que 1, total mais máximo acima
     *   do contexto da vaga, laço com requisição aberta ou recusa do pool KV. Com `reaproveitar`, também: G fora de 1 a
     *   total − 1, ou (G, fnv) que não é o prefixo guardado pela vaga nem um nó da árvore Radix. Aceito o `entrar`, e só
     *   então, o draft-prefill adiado de outra vaga sozinha é concluído na thread dela (assentar_adiado); a recusa não
     *   toca nada. O nó da árvore fica fixado (radix_fixar) até a primeira linha da vaga restaurá-lo, para nenhuma guarda
     *   de outra vaga despejá-lo antes.
     */
    std::string atender_entrar(uint32_t vaga,const std::string& argumentos) {
        long long total=-1,maximo=-1;
        uint64_t base=0,fnv=0;
        megakernel::amostragem::ConfigAmostragemReq cfg_am{};
        uint32_t masc_am=0u;
        std::istringstream iss(argumentos);
        std::string s_total,s_max,tok;
        if(!(iss>>s_total>>s_max))
            return recusar_vaga(vaga,"entrar requires <total> <maximo>");
        {
            char c_extra=0;
            if(std::sscanf((s_total+" "+s_max).c_str(),"%lld %lld %c",&total,&maximo,&c_extra)!=2)
                return recusar_vaga(vaga,"entrar requires <total> <maximo>");
        }
        std::vector<std::string> extras_reap;
        while(iss>>tok) {
            std::string erro_am;
            if(megakernel::amostragem::analisar_campo_amostragem(tok,cfg_am,masc_am,erro_am)) continue;
            if(!erro_am.empty()) return recusar_vaga(vaga,erro_am);
            extras_reap.push_back(tok);
        }
        if(!extras_reap.empty()) {
            if(extras_reap.size()!=2u)
                return recusar_vaga(vaga,"entrar requires <total> <maximo> [reaproveitar=<G> fnv=<hex>]");
            const std::string erro=ler_reaproveitamento_lote(extras_reap[0]+" "+extras_reap[1],base,fnv);
            if(!erro.empty()) return recusar_vaga(vaga,erro);
        }
        if(vagas_[vaga].aberta || lacos_[vaga]->requisicao_aberta()) return recusar_vaga(vaga,"slot occupied");
        if(total<1 || maximo<1 || total+maximo>(long long)plano_.contexto)
            return recusar_vaga(vaga,"prompt and output outside the slot context ("+std::to_string(plano_.contexto)+" tokens)");
        bool radixExterno=false;
        if(base) {
            const auto* laco=lacos_[vaga];
            if(base>=uint64_t(total)) return recusar_vaga(vaga,"reaproveitar outside 1 to total-1");
            const bool bateLocal = (base==uint64_t(laco->posicao_prefixo_guardado()) && fnv==laco->fnv_prefixo_guardado());
            if(!bateLocal) {
                if(plano_.radix_fixar(int32_t(base),fnv)) {
                    radixExterno=true;
                } else if(base!=uint64_t(laco->posicao_prefixo_guardado())) {
                    return recusar_vaga(vaga,"reaproveitar="+std::to_string(base)+" outside the saved prefix ("+
                                        std::to_string(laco->posicao_prefixo_guardado())+")");
                } else {
                    return recusar_vaga(vaga,"prefix ids fnv differs from the saved prefix");
                }
            }
        }
        try {
            plano_.verificar_pool_kv(vaga,uint32_t(total),uint32_t(maximo),uint32_t(base),radixExterno);
            plano_.admitir(vaga,uint32_t(total),uint32_t(maximo));
        } catch(const RecusaProtocolo& recusa) {
            plano_.cancelar_reserva_pool_kv(vaga);
            if(radixExterno) plano_.radix_soltar(int32_t(base),fnv);
            return recusar_vaga(vaga,recusa.what());
        }
        assentar_adiado(vaga);
        Vaga nova;
        nova.aberta=true;nova.total=uint32_t(total);nova.maximo=uint32_t(maximo);
        nova.consumidos=nova.base=uint32_t(base);nova.fnv=fnv;nova.radixExterno=nova.radixFixado=radixExterno;
        vagas_[vaga]=std::move(nova);
        lacos_[vaga]->definir_limites_requisicao(uint32_t(total),uint32_t(maximo));
        lacos_[vaga]->definir_amostragem(cfg_am);
        return "entrou "+std::to_string(vaga);
    }
    /**
     * VISAO-PREFILL: `imagem <s> <inicio> <t> <h> <w> <hash> <fonte> ...`: declara uma imagem do prompt da vaga.
     * @param vaga vaga
     * @param argumentos slot inicial, grade do LLM (t, h, w), hash hexadecimal do conteúdo (1 a 16 dígitos) e a fonte:
     *   `pixels <seção> <deslocamento> <bytes>` (atender_imagem_pixels), ou `prefixo`, sem dado, para a imagem que termina
     *   inteira antes da base G do `entrar` (o KV dela já está no prefixo reaproveitado, a torre não roda e a assinatura
     *   dela é conferida contra a do prefixo guardado na primeira linha). As imagens `prefixo` vêm antes de qualquer
     *   imagem com pixels
     * @return std::string `imagem <s> <linhas>` (linhas de vetor declaradas até aqui) ou `recusado_seq <s> <motivo>`
     * @throws RecusaProtocolo: linha `imagem` depois da primeira linha do prompt (nada muda; a requisição segue)
     * @llmdoc Só estado HOST do protocolo; nada toca o dispositivo (o laço publica na primeira linha do prompt). Aceita só
     *   entre o `entrar` e a primeira linha do prompt, em ordem de slot. Vaga livre: recusa sem mudar nada. Vaga aberta
     *   antes da primeira linha: a recusa devolve a vaga a livre (e solta a fixação Radix do `entrar`), para o servidor
     *   recomeçar a requisição. Depois da primeira linha a linha é recusada sem tocar a vaga nem o laço.
     */
    std::string atender_imagem(uint32_t vaga,const std::string& argumentos) {
        Vaga& v=vagas_[vaga];
        if(!v.aberta) return recusar_vaga(vaga,"image without entering the slot");
        if(v.consumidos!=v.base || lacos_[vaga]->requisicao_aberta())
            throw RecusaProtocolo("image after the first prompt line");
        const auto recusar=[&](const std::string& motivo) { return recusar_primeira_linha(vaga,motivo); };
        std::istringstream e(argumentos);
        long long inicio=-1,t=-1,h=-1,w=-1;
        std::string hash,fonte;
        if(!(e>>inicio>>t>>h>>w>>hash>>fonte) || inicio<0 || inicio>INT32_MAX || t<0 || t>INT32_MAX || h<0 ||
           h>INT32_MAX || w<0 || w>INT32_MAX || hash.empty() || hash.size()>16 ||
           hash.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)
            return recusar("imagem requires <inicio> <t> <h> <w> <hash hex> <fonte> ...");
        if(fonte=="pixels") return atender_imagem_pixels(vaga,uint32_t(inicio),uint32_t(t),uint32_t(h),uint32_t(w),
                                                         std::stoull(hash,nullptr,16),e,recusar);
        if(fonte=="prefixo") {
            // Imagem inteira antes da base G: sem dado; a assinatura confere com a do prefixo guardado na primeira linha.
            std::string sobra;
            if(e>>sobra) return recusar("imagem prefixo without fields after the source");
            if(!v.fonte.pixels.empty())
                return recusar("imagem prefixo after an image with vectors in the same request");
            if(uint64_t(inicio)+uint64_t(t)*uint64_t(h)*uint64_t(w)>uint64_t(v.base))
                return recusar("imagem prefixo outside the reused base ("+std::to_string(v.base)+")");
            ImagemRequisicao imagem;
            imagem.inicio=uint32_t(inicio);imagem.t=uint32_t(t);imagem.h=uint32_t(h);imagem.w=uint32_t(w);
            imagem.hash=std::stoull(hash,nullptr,16);
            if(!v.multimodal.total()) v.multimodal=RequisicaoMultimodal(v.total);
            try { v.multimodal.acrescentar_imagem(imagem); }
            catch(const std::exception& erro) { return recusar(erro.what()); }
            if(v.multimodal.linhas_vetores()>plano_.imagem_linhas_max)
                return recusar("image tokens above imagem_linhas_max ("+std::to_string(plano_.imagem_linhas_max)+")");
            v.fonte.linhas_prefixo=v.multimodal.linhas_vetores();
            return "imagem "+std::to_string(vaga)+" "+std::to_string(v.multimodal.linhas_vetores());
        }
        return recusar("unknown image vector source: "+fonte);
    }
    /**
     * VISAO-PREFILL: fonte `pixels <seção> <deslocamento> <bytes>` da linha `imagem` (contrato do servidor, frente V2).
     * @param vaga vaga, antes da primeira linha do prompt
     * @param inicio slot da imagem
     * @param t grade temporal
     * @param h linhas da grade do LLM
     * @param w colunas da grade do LLM
     * @param hash hash do conteúdo, calculado pelo servidor
     * @param e resto da linha, depois da palavra `pixels`
     * @param recusar recusa que devolve a vaga a livre (a do atender_imagem)
     * @tparam Recusar tipo da recusa
     * @return std::string `imagem <s> <linhas>` ou a recusa da vaga
     * @throws Não lança: toda falha vira recusa limpa
     * @llmdoc Antes de tudo confere o teto de patches por imagem da torre (4·h·w até PATCHES_MAXIMOS_IMAGEM, o
     *   max_pixels do processador) e depois a forma, a grade (acrescentar_imagem), os bytes (4·h·w·1536 valores BF16),
     *   o máximo de linhas e se a grade da requisição cabe na memória reservada da torre (gancho torre_visao); copia os
     *   pixels da seção pelo gancho ler_pixels antes de responder, como o contrato pede, confere o CRC-32 dos bytes
     *   lidos contra os 32 bits baixos do hash declarado (crc32_bytes) e registra no stderr a linha `image_pixels`. Com o
     *   CRC igual, o hash que entra na assinatura e no fnv1a64_prefixo é função dos bytes lidos. Guarda os pixels e a grade
     *   em patches (1, 2h, 2w) na fonte da vaga; a torre os transforma em vetores na publicação.
     */
    template<class Recusar>
    std::string atender_imagem_pixels(uint32_t vaga,uint32_t inicio,uint32_t t,uint32_t h,uint32_t w,uint64_t hash,
                                      std::istringstream& e,const Recusar& recusar) {
        Vaga& v=vagas_[vaga];
        const uint64_t patchesImagem=uint64_t(t)*h*w*uint64_t(torre_visao::PATCHES_POR_TOKEN);
        if(patchesImagem>uint64_t(torre_visao::PATCHES_MAXIMOS_IMAGEM))
            return recusar("image with "+std::to_string(patchesImagem)+" patches above the tower cap ("+
                           std::to_string(torre_visao::PATCHES_MAXIMOS_IMAGEM)+")");
        std::string secao,sobra;
        long long deslocamento=-1,bytes=-1;
        if(!(e>>secao>>deslocamento>>bytes) || deslocamento<0 || bytes<=0 || (e>>sobra))
            return recusar("imagem pixels requires <secao> <deslocamento> <bytes>");
        ImagemRequisicao imagem;
        imagem.inicio=inicio;imagem.t=t;imagem.h=h;imagem.w=w;imagem.hash=hash;
        if(!v.multimodal.total()) v.multimodal=RequisicaoMultimodal(v.total);
        try { v.multimodal.acrescentar_imagem(imagem); }
        catch(const std::exception& erro) { return recusar(erro.what()); }
        const uint64_t esperados=
            uint64_t(imagem.tokens())*uint64_t(torre_visao::PATCHES_POR_TOKEN)*uint64_t(torre_visao::ENTRADA_PATCH)*2;
        if(uint64_t(bytes)!=esperados)
            return recusar("image with "+std::to_string(bytes)+" bytes of pixels for "+std::to_string(esperados));
        if(v.multimodal.linhas_vetores()>plano_.imagem_linhas_max)
            return recusar("image tokens above imagem_linhas_max ("+std::to_string(plano_.imagem_linhas_max)+")");
        std::vector<std::array<uint32_t,3>> grades=v.fonte.grades;
        grades.push_back({1u,h*uint32_t(torre_visao::JUNCAO),w*uint32_t(torre_visao::JUNCAO)});
        if(const std::string motivo=plano_.torre_visao(grades);!motivo.empty()) return recusar(motivo);
        std::vector<uint16_t> pixels;
        try { pixels=plano_.ler_pixels(secao,uint64_t(deslocamento),uint64_t(bytes)); }
        catch(const std::exception& erro) { return recusar(erro.what()); }
        if(pixels.size()*2!=uint64_t(bytes)) return recusar("pixel section returned another size");
        const uint32_t crc=crc32_bytes(reinterpret_cast<const uint8_t*>(pixels.data()),size_t(bytes));
        std::fprintf(stderr,"image_pixels slot=%u start=%u h=%u w=%u section=%s offset=%lld bytes=%lld crc32=%08x\n",
                     vaga,inicio,h,w,secao.c_str(),deslocamento,bytes,crc);
        std::fflush(stderr);
        if(uint32_t(hash)!=crc) return recusar("image hash does not match the CRC-32 of the pixels read");
        v.fonte.pixels.insert(v.fonte.pixels.end(),pixels.begin(),pixels.end());
        v.fonte.grades=std::move(grades);
        return "imagem "+std::to_string(vaga)+" "+std::to_string(v.multimodal.linhas_vetores());
    }
    /**
     * VISAO-PREFILL: confere, sem tocar estado, a primeira linha de um prompt com prefixo reaproveitado.
     * @param vaga vaga da linha
     * @param primeiraLinha a linha é a primeira do prompt (as outras não conferem nada)
     * @return std::string vazio quando a linha pode seguir; senão o motivo da recusa
     * @throws std::runtime_error os do gancho radix_assinatura
     * @llmdoc Com a base G, a assinatura multimodal declarada pela requisição em [0, G) tem de ser a do prefixo
     *   guardado (o da vaga, ou o nó da árvore Radix): o hash do `entrar` já casou, e isto pega o servidor que
     *   declarasse imagens diferentes das que entraram no hash.
     */
    std::string conferir_multimodal_primeira_linha(uint32_t vaga,bool primeiraLinha) const {
        const Vaga& v=vagas_[vaga];
        if(!primeiraLinha || !v.base) return {};
        return conferir_assinatura_retomada(v.multimodal,v.base,
            v.radixExterno ? plano_.radix_assinatura(int32_t(v.base),v.fnv)
                           : &lacos_[vaga]->metadados_prefixo_guardado().assinatura);
    }
    /**
     * Lê e valida uma linha do prompt da vaga, sem executar.
     * @param v vaga
     * @param comando `bloco` ou `passo`
     * @param argumentos argumentos da linha (sem a vaga)
     * @return LinhaPrompt ids ou passo lidos e tokens do prompt que a linha consome
     * @throws std::runtime_error: linha fora do plano (recusável só na primeira linha do prompt)
     * @llmdoc As linhas são as de PlanoTextoLote::tokens_linha, na posição consumida, ou um pedaço inicial delas em múltiplos
     *   de 2048; depois do prompt só `passo` (sem avanço) e `mtp_lote`. A posição da primeira linha é a base da vaga.
     */
    LinhaPrompt validar_linha_prompt(const Vaga& v,const std::string& comando,const std::string& argumentos) const {
        LinhaPrompt linha;
        const uint32_t esperados=v.consumidos<v.total ? plano_.tokens_linha(v.consumidos,v.total,v.base) : 0u;
        if(comando=="passo") {
            linha.passo=ler_pedido(argumentos);
            if(!esperados) return linha;
            if(esperados!=1u) throw std::runtime_error("text prefix requires bloco");
            if(linha.passo.posicao!=int32_t(v.consumidos)) throw std::runtime_error("text tail out of order");
            linha.avancar=1;
            return linha;
        }
        if(!esperados) throw std::runtime_error("text generation requires passo or mtp_lote, without a new prompt");
        if(esperados==1u) throw std::runtime_error("short text tail requires passo");
        // Parser linear zero-alocação com std::from_chars (rejeita exatamente os mesmos casos inválidos).
        const char* p=argumentos.data();
        const char* const fim=p+argumentos.size();
        const auto pular_espacos=[&]() {
            while(p<fim && (*p==' ' || *p=='\t' || *p=='\r' || *p=='\n' || *p=='\v' || *p=='\f')) ++p;
        };
        const auto ler_i64=[&](int64_t& out)->bool {
            pular_espacos();
            if(p>=fim) return false;
            auto res=std::from_chars(p,fim,out);
            if(res.ec!=std::errc{} || res.ptr==p) return false;
            if(res.ptr<fim && *res.ptr!=' ' && *res.ptr!='\t' && *res.ptr!='\r' && *res.ptr!='\n' &&
               *res.ptr!='\v' && *res.ptr!='\f')
                return false;
            p=res.ptr;
            return true;
        };
        int64_t posicao=-1;
        if(!ler_i64(posicao) || posicao!=int64_t(v.consumidos))
            throw std::runtime_error("text block position outside the plan");
        linha.tokens.reserve(esperados);
        uint32_t lidos=0;
        for(;;) {
            pular_espacos();
            if(p>=fim) break;
            int64_t token=-1;
            if(!ler_i64(token) || token<0 || token>INT32_MAX || ++lidos>esperados)
                throw std::runtime_error("invalid text block");
            linha.tokens.push_back(int32_t(token));
        }
        const bool pedaco=lidos>=PlanoTextoLote::BLOCO && lidos<esperados && lidos%PlanoTextoLote::BLOCO==0u &&
            (v.consumidos+esperados<v.total || esperados-lidos>=PlanoTextoLote::LINHA_COM_GUARDA);
        if(lidos!=esperados && !pedaco)
            throw std::runtime_error("text bloco does not contain the "+std::to_string(esperados)+" tokens of the plan");
        linha.avancar=lidos;
        return linha;
    }
    /**
     * `bloco <s> ...` e `passo <s> ...`: linha do prompt (ou passo sem MTP) da vaga, com as outras paradas.
     * @param vaga vaga
     * @param comando `bloco` ou `passo`
     * @param argumentos argumentos sem a vaga
     * @param depois recebe o draft-prefill da vaga, a rodar depois da resposta
     * @return std::string `argmax <s> <id>` (`argmax <s> omitido` em bloco intermediário sem cabeça) ou `recusado_seq <s> <motivo>`
     * @throws std::runtime_error: erro fora da primeira linha do prompt ou falha do dispositivo (fatal)
     * @llmdoc Na tarefa da vaga, o laço conclui primeiro o lote do decode da própria vaga (concluir_lote_decode,
     *   idempotente), e só então exige o lote real fechado: exigir antes deixaria o fio da vaga em EXIGE_FECHADO com o
     *   lote dela aberto, estado que o resolver() recusa. A conclusão cede em CONCLUSAO e o resolver() injeta a conclusão
     *   registrada das outras vagas com lote aberto antes de concluir o lote real.
     *   Prefixo por vaga: na primeira linha de uma requisição com base G, feitas as validações, a tarefa retoma o prefixo
     *   (retomar_prefixo, ou a árvore Radix, cuja fixação é solta em seguida) antes de atender a linha, e uma recusa do laço
     *   depois disso é fatal; com base 0, a tarefa descarta o prefixo anterior (invalidar_prefixo) só depois de o laço
     *   aceitar a linha, e a recusa o deixa intacto. A linha `bloco` que termina na guarda G (acima da base) guarda o
     *   prefixo [0, G) na tarefa do `depois`, logo depois do draft-prefill da linha e antes da linha seguinte. A linha
     *   que tem a guarda fina no meio copia os estados durante o alvo; o `depois` completa o estado HOST antes do
     *   draft-prefill, que consome o resíduo, e publica o nó Radix depois dele. Se ela passa também pela última fronteira
     *   de 2048, o `depois` guarda e publica antes o prefixo da fronteira, que fica só na árvore.
     *   VAGA-SOZINHA: a tarefa da linha libera o estacionamento do laço só se a vaga é a única aberta. Nessa vaga, a linha
     *   `bloco` que não termina o prompt e cujas linhas `bloco` restantes cabem nos bancos deixa o draft pendente, e o
     *   `depois` só guarda o prefixo, se a linha termina em G (guardar_prefixo lê então o hidden G − 1 do resíduo cedido);
     *   a vaga vira a dona do draft adiado. A última linha roda estacionados e pendente numa chamada, depois de o primeiro
     *   token sair.
     *   NPU: na primeira linha validada de um prompt com G acima da base, recusa limpa se outra vaga é dona da requisição
     *   NPU aberta; senão abre a requisição antes da tarefa da vaga. A recusa do laço nessa linha cancela a abertura. Com
     *   os consumidos em G ou além, o `depois` conclui a requisição NPU antes do draft-prefill e da guarda do prefixo.
     */
    std::string atender_prompt(uint32_t vaga,const std::string& comando,const std::string& argumentos,
                               std::function<void()>& depois) {
        Vaga& v=vagas_[vaga];
        if(!v.aberta) return recusar_vaga(vaga,comando+" without entering the slot");
        const bool recusavel=v.consumidos==v.base && !lacos_[vaga]->requisicao_aberta();
        LinhaPrompt linha;
        try { linha=validar_linha_prompt(v,comando,argumentos); }
        catch(const std::exception& erro) {
            if(!recusavel) throw;
            return recusar_primeira_linha(vaga,erro.what());
        }
        if(const std::string motivo=conferir_multimodal_primeira_linha(vaga,recusavel);!motivo.empty())
            return recusar_primeira_linha(vaga,motivo);
        // VISAO-PREFILL: a primeira linha leva as imagens declaradas ao laço (publicação na tarefa da vaga).
        RequisicaoMultimodal multimodalLinha=recusavel ? std::move(v.multimodal) : RequisicaoMultimodal{};
        const FonteVetoresImagem fonteLinha=recusavel ? std::move(v.fonte) : FonteVetoresImagem{};
        const uint32_t fimNPU=PlanoTextoLote::fim_blocos_cheios(v.total,v.base);  ///< a NPU recebe [base, fimNPU)
        const bool abrirNPU=plano_.abrir_NPU && recusavel && fimNPU>v.base;
        if(abrirNPU) {
            const std::optional<uint32_t> dono=plano_.dono_NPU();
            if(dono && *dono!=vaga)
                return recusar_primeira_linha(vaga,"NPU prefix of slot "+std::to_string(*dono)+" in progress");
            plano_.abrir_NPU(vaga,fimNPU,v.base);
        }
        auto* laco=lacos_[vaga];
        const bool bloco=!linha.tokens.empty();
        const int64_t posicaoBloco=int64_t(v.consumidos);
        const bool pularCabeca=v.consumidos+linha.avancar<v.total;
        /// Tokens da linha antes da guarda fina, quando ela a tem no meio.
        const uint32_t guardaEm=bloco ? PlanoTextoLote::guarda_na_linha(v.consumidos,linha.avancar,v.total,v.base) : 0u;
        /// Tokens da linha antes da última fronteira de 2048 do prompt, quando ela passa pelas duas guardas.
        const uint32_t fronteiraEm=bloco ? PlanoTextoLote::fronteira_na_linha(v.consumidos,linha.avancar,v.total,v.base) : 0u;
        const auto atender_no_laco=[&] {
            return bloco ? laco->atender_bloco(posicaoBloco,linha.tokens,pularCabeca,guardaEm,fronteiraEm)
                 : linha.avancar ? laco->atender_passo(linha.passo.token,linha.passo.posicao)
                                 : laco->atender_passo_decode(linha.passo.token,linha.passo.posicao);
        };
        const bool retomar=recusavel && v.base;             ///< abre a requisição no prefixo guardado
        const bool retomarRadix=retomar && v.radixExterno;  ///< retomada pela árvore Radix
        const bool descartar=recusavel && !v.base;          ///< base 0: o prefixo anterior cai na aceitação
        const int32_t base=int32_t(v.base);
        const uint64_t fnv=v.fnv;
        const bool estacionar=sozinha(vaga);                ///< a vaga pode estacionar e adiar o draft-prefill
        std::vector<int32_t> idsRetomados;
        std::string r;
        try {
            r=c_.rodar({{vaga,[&]() -> std::string {
                laco->concluir_lote_decode();
                c_.exigir_lote_fechado();
                laco->liberar_estacionamento(estacionar);
                if(recusavel) laco->definir_multimodal(std::move(multimodalLinha),fonteLinha);
                if(retomar) {
                    if(retomarRadix) {
                        idsRetomados=plano_.radix_restaurar(vaga,base,fnv);
                        soltar_radix(vagas_[vaga]);
                    } else {
                        laco->retomar_prefixo(base,fnv);
                        idsRetomados=laco->ids_prefixo_guardado();
                    }
                    try { return atender_no_laco(); }
                    catch(const RecusaProtocolo& recusa) {
                        throw std::runtime_error(std::string("loop refusal after resuming the saved prefix: ")+
                                                 recusa.what());
                    }
                }
                std::string resposta=atender_no_laco();
                if(descartar) laco->invalidar_prefixo();
                return resposta;
            }}})[0];
        } catch(const RecusaProtocolo& recusa) {
            // O laço só recusa com a requisição fechada, antes de qualquer mudança de estado (validar_recusavel).
            laco->limpar_multimodal();
            if(abrirNPU) plano_.cancelar_NPU(vaga);
            return recusar_primeira_linha(vaga,recusa.what());
        }
        if(r.rfind("argmax ",0)!=0) throw std::runtime_error("prompt response outside the batch protocol: "+r);
        v.consumidos+=linha.avancar;
        const bool concluirNPU=plano_.dono_NPU && plano_.dono_NPU()==std::optional<uint32_t>(vaga) && v.consumidos>=fimNPU;
        if(retomar) v.ids=std::move(idsRetomados);
        v.ids.insert(v.ids.end(),linha.tokens.begin(),linha.tokens.end());
        // No máximo quatro fronteiras guardadas por requisição (passo = ceil((G - base)/2048/4) * 2048), para um prompt
        // longo não ocupar todos os slots da árvore Radix.
        const auto deveGuardarFronteira=[](uint32_t pos,uint32_t basePos,uint32_t guardaPos) noexcept -> bool {
            if(pos<=basePos || pos>guardaPos || (pos%2048u)!=0u) return false;
            if(pos==guardaPos) return true;
            const uint32_t blocos2k=(guardaPos-basePos)/2048u;
            const uint32_t passoTokens=std::max<uint32_t>(1u,(blocos2k+3u)/4u)*2048u;
            return ((pos-basePos)%passoTokens)==0u;
        };
        const bool guardar=guardaEm || (bloco && deveGuardarFronteira(v.consumidos,v.base,v.total/2048*2048));
        const uint32_t posGuarda=guardaEm ? uint32_t(posicaoBloco)+guardaEm : v.consumidos;
        std::vector<int32_t> idsGuarda;
        if(guardar) {
            if(v.ids.size()<posGuarda) throw std::runtime_error("slot ids shorter than the prefix guard");
            idsGuarda.assign(v.ids.begin(),v.ids.begin()+posGuarda);
        }
        const std::vector<int32_t> idsFronteira(v.ids.begin(),
            v.ids.begin()+(fronteiraEm ? ptrdiff_t(posicaoBloco)+ptrdiff_t(fronteiraEm) : 0));
        // VAGA-SOZINHA: na linha `bloco` que não termina o prompt da vaga sozinha, e só quando as linhas `bloco` que ainda
        // faltam cabem nos bancos (cada uma estaciona o draft da anterior), o draft-prefill fica pendente; o `depois` só
        // guarda o prefixo, se a linha termina em G, lendo o hidden G − 1 do resíduo ainda cedido (o caminho das linhas
        // intermediárias). Assim só as últimas linhas adiam e todo draft adiado roda depois do primeiro token.
        const uint32_t restantes=estacionar && bloco && v.consumidos<v.total ? linhas_bloco_restantes(v) : 0u;
        const bool adiar=restantes && restantes<=plano_.estacionamento_sozinha;
        if(adiar) {
            donoAdiado_=vaga;
            // Com o draft adiado, a requisição NPU que chegou a G conclui do mesmo jeito antes da linha seguinte.
            if(guardar || concluirNPU) depois=[this,laco,vaga,guardar,posGuarda,idsGuarda,concluirNPU] {
                if(concluirNPU) plano_.concluir_NPU(vaga);
                if(guardar) c_.rodar({{vaga,[this,laco,vaga,posGuarda,&idsGuarda] {
                    c_.exigir_lote_fechado();
                    laco->guardar_prefixo(int32_t(posGuarda),idsGuarda);
                    plano_.radix_guardar(vaga,false);
                    return std::string();
                }}});
            };
            return "argmax "+std::to_string(vaga)+r.substr(6);
        }
        if(donoAdiado_==vaga) donoAdiado_=SEM_DONO;  // a conclusão do draft abaixo leva estacionados e pendente
        depois=[this,laco,vaga,guardar,guardaNoMeio=guardaEm!=0,posGuarda,idsGuarda,idsFronteira,concluirNPU] {
            if(concluirNPU) plano_.concluir_NPU(vaga);
            c_.rodar({{vaga,[this,laco,vaga,guardar,guardaNoMeio,posGuarda,&idsGuarda,&idsFronteira] {
                if(guardaNoMeio) {
                    c_.exigir_lote_fechado();
                    if(!idsFronteira.empty()) {
                        laco->guardar_prefixo(int32_t(idsFronteira.size()),idsFronteira);
                        plano_.radix_guardar(vaga,false);
                    }
                    laco->guardar_prefixo(int32_t(posGuarda),idsGuarda);
                }
                laco->concluir_draft_prefill_pendente();
                plano_.radix_finalizar_draft(vaga);
                if(guardar) {
                    c_.exigir_lote_fechado();
                    if(!guardaNoMeio) laco->guardar_prefixo(int32_t(posGuarda),idsGuarda);
                    plano_.radix_guardar(vaga,true);
                }
                return std::string();
            }}});
        };
        return "argmax "+std::to_string(vaga)+r.substr(6);
    }
    /**
     * `fim <s>`: fecha a requisição da vaga (prompt inteiro consumido) e libera a vaga.
     * @param vaga vaga
     * @param argumentos vazio
     * @return std::string `fim <s>` ou `recusado_seq <s> <motivo>`
     * @throws std::runtime_error: falha do dispositivo ou do fim do lote do prefill (fatal)
     * @llmdoc Recusa limpa com argumentos a mais, vaga livre ou prompt incompleto. Na tarefa da vaga, a mesma ordem do
     *   atender_prompt: o laço conclui o lote do decode da própria vaga e só então se exige o lote real fechado; depois
     *   confere o fim do lote do prefill grande da vaga e o laço fecha a requisição. A vaga não pode ser dona da requisição
     *   NPU aberta: ela fecha no fim do prefixo, antes do decode, e a violação é fatal (std::logic_error).
     */
    std::string atender_fim(uint32_t vaga,const std::string& argumentos) {
        Vaga& v=vagas_[vaga];
        if(!argumentos.empty()) return recusar_vaga(vaga,"fim requires only the slot");
        if(!v.aberta) return recusar_vaga(vaga,"fim on a free slot");
        if(v.consumidos!=v.total) return recusar_vaga(vaga,"fim before consuming the prompt");
        if(plano_.dono_NPU && plano_.dono_NPU()==std::optional<uint32_t>(vaga))
            throw std::logic_error("fim of slot "+std::to_string(vaga)+" with its NPU request open");
        auto* laco=lacos_[vaga];
        c_.rodar({{vaga,[this,laco,vaga] {
            laco->concluir_lote_decode();
            c_.exigir_lote_fechado();
            plano_.conferir_fim(vaga);
            laco->atender_fim();
            return std::string();
        }}});
        plano_.cancelar_reserva_pool_kv(vaga);
        v=Vaga{};
        return "fim "+std::to_string(vaga);
    }
    /**
     * `mtp_lote <s> <âncora> <posição> <limite> [...]`: um passo MTP de cada vaga listada.
     * @param argumentos quádruplas
     * @return std::string `aceitos_lote <s> <n> <ids...> [...]`, na ordem do pedido
     * @throws RecusaProtocolo: linha malformada, vaga repetida ou fora do lote, vaga livre, com prompt incompleto ou
     *   sem requisição aberta (nada executado)
     * @throws std::runtime_error: falha de uma vaga depois do começo (fatal)
     */
    std::string atender_mtp_lote(const std::string& argumentos) {
        std::istringstream e(argumentos);
        std::vector<CoordenadorLote::Tarefa> tarefas;
        std::vector<uint32_t> ordem;
        std::set<long long> vistas;
        long long s,t,p,l;
        while(e>>s) {
            if(!(e>>t>>p>>l) || s<0 || s>=(long long)lacos_.size() || !vistas.insert(s).second || t<0 || t>INT32_MAX ||
               p<1 || p>INT32_MAX || l<1 || l>4)
                throw RecusaProtocolo("mtp_lote outside the protocol");
            const Vaga& v=vagas_[size_t(s)];
            if(!v.aberta || v.consumidos!=v.total || !lacos_[size_t(s)]->requisicao_aberta())
                throw RecusaProtocolo("mtp_lote with slot "+std::to_string(s)+" without a consumed prompt");
            auto* laco=lacos_[size_t(s)];
            tarefas.push_back({uint32_t(s),[laco,t,p,l] { return laco->atender_mtp(int32_t(t),int32_t(p),int32_t(l)); }});
            ordem.push_back(uint32_t(s));
        }
        if(!e.eof() || tarefas.empty()) throw RecusaProtocolo("mtp_lote outside the protocol");
        for(const auto vaga:ordem) lacos_[vaga]->definir_passo_solo(tarefas.size()==1u);
        const auto respostas=c_.rodar(tarefas);
        std::string r="aceitos_lote";
        for(size_t i=0;i<respostas.size();++i) r+=" "+std::to_string(ordem[i])+respostas[i];
        return r;
    }
};

}  // namespace megakernel::host_win
