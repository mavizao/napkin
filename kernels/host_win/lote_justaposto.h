/**
 * PORTE-395 LOTE JUSTAPOSTO (B2-J): vistas por sequência, plano de bancos e host do serve MTP com N sequências num
 * programa só, sem HIP (testável na CPU).
 *
 * Responsabilidades:
 * - reconhecer um programa de lote justaposto pelo manifesto (`runtime/programa_estatico_alvo.py::justapor_lote` ou a
 *   ferramenta `justapor_mkg1.py` da frente LOTE): a sequência 0 conserva os nomes do B1, a sequência k >= 1 tem cada
 *   buffer privado com o nome `lote<k>.<nome B1>`, e são comuns os pesos e as entradas de ligacao_comum_ao_lote;
 * - montar a vista de uma sequência pelos nomes (vista_da_sequencia, lote homogêneo) ou a partir do manifesto B1 da
 *   forma dela (vista_por_b1, que serve também ao lote heterogêneo do re-draft: a sequência 0 numa forma r<a> e a 1
 *   noutra r<b>), com o mapa buffer B1 → buffer do programa de lote;
 * - dar a chave do banco de cada ligação por (sequência, forma, nome B1) (banco_da_ligacao_lote): todo programa que
 *   toca a sequência k numa forma F (o justaposto J2, o heterogêneo e o B1 "alias" da sequência k) usa os mesmos
 *   bancos, então escrever, ler e lançar por qualquer um deles são os mesmos bytes;
 * - coordenar N laços LacoServeMTP (um por sequência, cada um sobre os manifestos B1) com executores e lotes
 *   procuradores (ExecutorSequenciaLote, LoteSequenciaDecode): cada laço roda numa thread própria em revezamento
 *   (uma de cada vez), e cada lançamento vira um ponto de encontro; dois lançamentos compatíveis vão num lançamento só
 *   do programa de lote registrado (CoordenadorLote), os demais vão sozinhos pelo B1 alias da sequência; com o
 *   agrupamento por forma (LOTE-PESOS-P6, lote_subconjuntos=j2j3), os pendentes são separados por forma e cada grupo
 *   procura o programa das vagas dele (J2, J3 ou J4);
 * - atender o protocolo LOTE-MUX v1 do residente (ServeLoteJustaposto, combinado com a frente D16): `entrar`,
 *   `imagem <s>` (VISAO-PREFILL), `bloco <s>`, `passo <s>`, `mtp_lote`, `fim <s>` e a recusa limpa por vaga
 *   `recusado_seq`;
 * - com o prefixo por vaga (VAGAS-ADAPTATIVO, opção lote_prefixo_reaproveitado=vaga): guardar em cada vaga o prefixo do
 *   último prompt no último múltiplo de 2048 e abrir a requisição seguinte da vaga a partir dele (`entrar ...
 *   reaproveitar=<G> fnv=<hex>`), com os métodos KVPREFIXO do LacoServeMTP da E17/E3, uma vaga por vez;
 * - com a espera dos drafts (LOTE-PESOS-P3, opção lote_drafts_juntos=sim): num encontro sem programa conjunto, deixar
 *   os drafts unidos podados parados enquanto a publicação e os re-drafts avulsos das outras vagas lançam sozinhos,
 *   para os drafts das vagas chegarem juntos ao programa conjunto (CoordenadorLote::configurar_espera_drafts);
 * - com a NPU no prefill (ganchos NPU do PlanoTextoLote, NPU-LOTE-B4): uma requisição NPU aberta por vez na sessão E3
 *   única do lote, aberta na primeira linha do prompt de uma vaga com guarda acima da base, cancelada na recusa dessa
 *   linha e concluída depois da resposta da linha que consome a guarda; a primeira linha de outra vaga enquanto ela
 *   está aberta recebe `recusado_seq`. Com uma vaga só ativa (programas B1), o caminho é o mesmo.
 *
 * @package megakernel.host_win
 * @llmdoc O programa justaposto roda as N sequências num lançamento só; cada tarefa é a tarefa B1 sobre buffers
 *   privados, então os bits de cada sequência são os do B1 por construção (laudo qualificar_justaposto.py da frente
 *   LOTE). O host não muda a ordem nem as entradas de nenhuma sequência: cada laço é o LacoServeMTP de produção, com as
 *   mesmas formas e as mesmas chamadas; o coordenador só escolhe QUAL programa executa um lançamento (J2, heterogêneo
 *   ou B1 alias), e todos leem e gravam os mesmos bancos da sequência. Toda divergência é exceção.
 */
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <cstring>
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
#include <vector>
#include "modo_serve.h"
#include "../native/gfx1151/visao/dimensoes_torre_visao.h"

namespace megakernel::host_win {

/**
 * Diz se a ligação é comum às sequências do lote: peso, ou entrada constante que o host escreve igual para todas.
 *
 * @param l ligação
 * @return bool
 * @llmdoc Mesma lista de runtime/programa_estatico_alvo.py::ENTRADAS_COMUNS_LOTE: o nível quente do Engram (16 GB,
 *   cache de dono único no host; cada sequência lê pelos próprios slots) e a escala dele. Nenhuma tarefa as grava
 *   (laudo qualificar_justaposto.py). A cabeça podada do draft é privada (cauda refeita pelo prompt de cada sequência).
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
 * @llmdoc Elimina arquivos `*-j<n>.mkg1`/`.tsv` e `plano-j*.tsv`, preservando bijeção exata com `vista_por_b1`.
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
 * Ligações de uma sequência na ordem do B1, com o nome do B1.
 *
 * @param ls ligações do programa (ordem dos ids)
 * @param k sequência (0..N−1)
 * @return std::vector<Ligacao> cópias com `nome` sem o prefixo; buffer, banco e contrato preservados
 * @throws std::runtime_error: k fora do lote ou buffer privado da sequência 0 sem cópia na sequência k
 * @llmdoc A ordem é a da sequência 0 (a do B1), trocando cada ligação privada pela cópia da sequência k; as comuns
 *   (ligacao_comum_ao_lote) entram como estão. A vista é um vetor próprio: quem guarda ponteiros dela (BuffersServe)
 *   a mantém viva. Só vale para lote homogêneo (todas as sequências na mesma forma); o heterogêneo usa vista_por_b1.
 */
inline std::vector<Ligacao> vista_da_sequencia(const std::vector<Ligacao>& ls,uint32_t k) {
    const uint32_t n=sequencias_do_lote(ls);
    if(k>=n) throw std::runtime_error("sequence "+std::to_string(k)+" outside the batch of "+std::to_string(n));
    std::map<std::string,const Ligacao*> copias;
    if(k) for(const auto& l:ls) {
        std::string b1;
        if(sequencia_da_ligacao(l.nome,b1)==k && !copias.emplace(b1,&l).second)
            throw std::runtime_error("repeated copy in sequence "+std::to_string(k)+": "+l.nome);
    }
    std::vector<Ligacao> r;
    for(const auto& l:ls) {
        std::string b1;
        if(sequencia_da_ligacao(l.nome,b1)) continue;
        if(!k || ligacao_comum_ao_lote(l)) { r.push_back(l); continue; }
        const auto c=copias.find(l.nome);
        if(c==copias.end()) throw std::runtime_error("buffer without a copy in sequence "+std::to_string(k)+": "+l.nome);
        Ligacao v=*c->second;
        v.nome=l.nome;
        r.push_back(v);
        copias.erase(c);
    }
    if(!copias.empty())
        throw std::runtime_error("copy without a B1 buffer in sequence "+std::to_string(k)+": "+copias.begin()->first);
    return r;
}

/**
 * Confere que as vistas de todas as sequências são isomorfas e disjuntas fora das ligações comuns.
 *
 * @param ls ligações do programa
 * @return uint32_t N
 * @throws std::runtime_error: vista com nome, categoria, tipo ou elementos divergentes da sequência 0, ligação comum
 *   com outro buffer ou ligação privada comum a duas sequências
 */
inline uint32_t conferir_lote_isomorfo(const std::vector<Ligacao>& ls) {
    const uint32_t n=sequencias_do_lote(ls);
    const auto v0=vista_da_sequencia(ls,0);
    std::set<uint32_t> privados;
    for(uint32_t k=0;k<n;++k) {
        const auto vk=k ? vista_da_sequencia(ls,k) : v0;
        if(vk.size()!=v0.size()) throw std::runtime_error("view of sequence "+std::to_string(k)+" with another size");
        for(size_t i=0;i<v0.size();++i) {
            const auto &a=v0[i],&b=vk[i];
            if(a.nome!=b.nome || a.categoria!=b.categoria || a.tipo!=b.tipo || a.elementos!=b.elementos)
                throw std::runtime_error("view of sequence "+std::to_string(k)+" differs at "+a.nome);
            if(ligacao_comum_ao_lote(a)) {
                if(a.buffer!=b.buffer) throw std::runtime_error("shared buffer with a copy in the sequence: "+a.nome);
            } else if(!privados.insert(b.buffer).second) {
                throw std::runtime_error("private buffer shared by two sequences: "+b.nome);
            }
        }
    }
    return n;
}

/**
 * Fatia disjunta de uma vaga dentro de um buffer empilhado do lote real (Frente 7, Trilha B).
 * @llmdoc Representa um vínculo privado da vaga como (buffer_pilha, deslocamento_bytes, tamanho_bytes) sem cópia.
 *   Quando tamanho_bytes == 0, o vínculo segue o mapeamento direto b1_para_lote da Trilha A.
 */
struct FatiaPilhaLote {
    uint32_t buffer_pilha=0;
    uint64_t deslocamento_bytes=0;
    uint64_t tamanho_bytes=0;
};

/**
 * Confere que um conjunto de fatias de pilha é alinhado a 16 B, cabe nos buffers e não se sobrepõe entre vagas.
 * @param fatias fatias privadas de todas as vagas
 * @param tamanhos_buffers tamanho em bytes de cada buffer da pilha
 * @return void
 * @throws std::runtime_error: buffer fora de faixa, alinhamento inválido, estouro ou sobreposição entre fatias
 * @llmdoc Contrato de inicialização da Frente 7 (B7.1–B7.4): substitui a unicidade de ID de buffer pela prova
 *   estática de disjunção de intervalos [deslocamento, deslocamento + tamanho) por buffer_pilha.
 */
inline void conferir_fatias_pilha_disjuntas(const std::vector<FatiaPilhaLote>& fatias,
                                            const std::vector<uint64_t>& tamanhos_buffers) {
    for(size_t i=0;i<fatias.size();++i) {
        const auto& a=fatias[i];
        if(a.tamanho_bytes==0) continue;
        if(a.buffer_pilha>=tamanhos_buffers.size())
            throw std::runtime_error("stack slice points to a nonexistent buffer");
        if((a.deslocamento_bytes & 15u)!=0)
            throw std::runtime_error("misaligned stack slice (requires a multiple of 16 B)");
        const uint64_t fim_a=a.deslocamento_bytes+a.tamanho_bytes;
        if(fim_a<a.deslocamento_bytes || fim_a>tamanhos_buffers[a.buffer_pilha])
            throw std::runtime_error("stack slice exceeds the buffer size");
        for(size_t j=i+1;j<fatias.size();++j) {
            const auto& b=fatias[j];
            if(b.tamanho_bytes==0 || b.buffer_pilha!=a.buffer_pilha) continue;
            const uint64_t fim_b=b.deslocamento_bytes+b.tamanho_bytes;
            if(a.deslocamento_bytes<fim_b && b.deslocamento_bytes<fim_a)
                throw std::runtime_error("overlap detected between stack slices in the same buffer");
        }
    }
}

/**
 * Vista de uma sequência de um programa de lote a partir do manifesto B1 da forma dela.
 * @llmdoc `b1_para_lote[i]` é o buffer do programa de lote que faz o papel do buffer B1 i (mesmo nome B1, categoria,
 *   tipo e elementos). É o que o coordenador usa para traduzir as entradas de um lançamento conjunto e o que o host usa
 *   para ligar o B1 alias da sequência aos bancos dela. Em programas da Frente 7 (Trilha B), `fatias_pilha[i]` guarda
 *   a fatia disjunta opcional dentro de um buffer empilhado (vazio na Trilha A).
 */
struct VistaB1 {
    uint32_t sequencia=0;
    std::vector<uint32_t> b1_para_lote;
    std::vector<FatiaPilhaLote> fatias_pilha;
};

/**
 * Resolve o endereço efetivo GPU de um vínculo B1 de uma vaga, considerando fatia empilhada opcional (F7).
 * @param vista vista B1 da vaga
 * @param idx_b1 índice do buffer no manifesto B1
 * @param enderecos_lote tabela de endereços base dos buffers do programa de lote
 * @return uint64_t endereço base da vaga (com deslocamento da fatia quando presente)
 * @throws std::out_of_range se índice ou buffer estiver fora dos limites
 * @llmdoc Sem cópia: na Trilha A (`fatias_pilha` vazio ou `tamanho_bytes == 0`) devolve `enderecos_lote[b1_para_lote[idx_b1]]`.
 */
inline uint64_t endereco_vinculo_vaga(const VistaB1& vista,size_t idx_b1,const std::vector<uint64_t>& enderecos_lote) {
    if(idx_b1<vista.fatias_pilha.size() && vista.fatias_pilha[idx_b1].tamanho_bytes>0) {
        const auto& f=vista.fatias_pilha[idx_b1];
        return enderecos_lote.at(f.buffer_pilha)+f.deslocamento_bytes;
    }
    return enderecos_lote.at(vista.b1_para_lote.at(idx_b1));
}

/**
 * Decide se um conjunto de vagas de re-draft é heterogêneo e deve desacoplar antes do tronco homogêneo B7.4.
 * @param formas_por_vaga forma de re-draft de cada vaga ativa (ex.: r1, r2, r3)
 * @return bool verdadeiro quando há ao menos 2 vagas e nem todas compartilham a mesma forma de re-draft
 * @throws Não lança.
 * @llmdoc Quando o modelo tem a cabeça podada do draft em lote real no persistente (`propriedades_modelo::LOTE_REAL_DRAFT`,
 *   ligada no Qwen3.8-Flash-Next e desligada no Qwen4-35B-A3B), vagas com re-draft heterogêneo rodam re-draft B1
 *   avulso até sincronizar o resíduo HC do último token aceito e então entram juntas no tronco homogêneo
 *   `draft-passo-m1x3-podada-j{V}`.
 */
inline bool desacoplar_redraft_heterogeneo(const std::vector<std::string>& formas_por_vaga) {
    if(formas_por_vaga.size()<2) return false;
    for(size_t i=1;i<formas_por_vaga.size();++i)
        if(formas_por_vaga[i]!=formas_por_vaga[0]) return true;
    return false;
}

/**
 * Monta a vista da sequência k pelo manifesto B1 da forma dela (lote homogêneo ou heterogêneo).
 *
 * @param ls_lote ligações do programa de lote (ordem dos ids)
 * @param k sequência
 * @param ls_b1 ligações do B1 da forma da sequência k (ordem dos ids, ids 0..n−1)
 * @return VistaB1 mapa buffer B1 → buffer do lote
 * @throws std::runtime_error: B1 que já é lote, nome repetido no lote, ligação B1 sem par na sequência k, par com outra
 *   categoria, tipo ou elementos, ou ligação privada da sequência k que nenhuma ligação B1 cobre (a parte k do lote é
 *   de outra forma)
 * @llmdoc Re-draft heterogêneo: no programa r1+r3 a sequência 0 casa com o B1 de draft-passo-m1x3-r1 e a 1 com o de
 *   draft-passo-m1x3-r3; a ordem trocada reprova pela cobertura (os elementos de `global.redraft.*` dependem de k). A
 *   bijeção é exigida: toda ligação privada da sequência k tem um e um só B1 correspondente.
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
 * Confere um programa de lote heterogêneo (ou homogêneo) contra o B1 de cada sequência.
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
 * Vistas de um programa conjunto homogêneo cujas partes são as vagas dadas (J2/J3 de um subconjunto, ou o J4).
 *
 * @param ls_lote ligações do programa conjunto (a parte k é a sequência k dos nomes `lote<k>.`)
 * @param b1 manifesto B1 da forma, o mesmo para todas as partes
 * @param vagas vaga de cada parte, em ordem crescente
 * @return std::vector<VistaB1> uma vista por parte, com `sequencia` = vaga da parte
 * @throws std::runtime_error: vagas fora de ordem crescente ou os de conferir_lote_por_b1
 * @llmdoc LOTE-PESOS-P6: o mapa buffer B1 → buffer do programa é o da parte k (conferir_lote_por_b1); só a sequência
 *   da vista passa a ser a vaga, que é o que o coordenador usa como chave (registrar_conjunto exige vistas[i].sequencia
 *   igual à vaga da parte i). Com vagas = 0..N−1 devolve exatamente conferir_lote_por_b1.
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
 * @llmdoc Só a enumeração (LOTE-PESOS-P6); a ordem crescente dentro do subconjunto é a ordem das partes que o
 *   coordenador exige.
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

/** Banco de uma ligação no plano do lote: chave única por memória e deslocamento em bytes dentro dela. */
struct BancoLote {
    std::string chave;
    uint64_t deslocamento=0;
};

/**
 * Banco de uma ligação (não peso) do serve MTP, por sequência, forma e nome B1.
 *
 * @param sequencia sequência dona (0 no B1 de produção)
 * @param forma nome da forma B1 (o do manifesto: decode-m1*, verify-m4, prefill-m*, publicar-m4, draft-passo-m1,
 *   draft-m1-sem-cabeca, draft-passo-m1x3*, draft-passo-m1x3-r<k>, redraft-m<M>)
 * @param nome_b1 nome B1 da ligação
 * @param categoria categoria da ligação (estado, entrada ou temporario)
 * @return BancoLote chave e deslocamento
 * @throws std::runtime_error: forma desconhecida ou r<k> com k fora de 1..3
 * @llmdoc As mesmas regras de compartilhamento do servir_mtp (mk395_host.cpp), escritas por nome para valer em
 *   qualquer programa: comuns (ligacao_comum_ao_lote) num banco só; estados das formas alvo por nome (M1, verify e
 *   prefill); estados das formas draft (draft M1, drafts unidos, r<k> e redraft-m<M>) por nome; o publicador é uma
 *   vista do verify (mesmo nome); no r<k> o resíduo `global.redraft.hyper_input` são as linhas 0..k−1 e o hidden da
 *   âncora a linha k do hidden do verify; a cabeça podada do r<k> é a dos drafts unidos; entradas e
 *   temporários das formas de prefill são um banco só para todas as sequências (o prefill de uma vaga roda com as
 *   outras paradas e o draft-prefill dela termina antes da linha seguinte); o resto é próprio da forma.
 *   Com sequência na chave, o J2, o heterogêneo e o B1 alias da sequência k caem nos mesmos bancos.
 */
inline BancoLote banco_da_ligacao_lote(uint32_t sequencia,const std::string& forma,const std::string& nome_b1,
                                       const std::string& categoria) {
    {
        Ligacao l;l.nome=nome_b1;l.categoria=categoria;
        if(ligacao_comum_ao_lote(l)) return {"comum:"+nome_b1,0};
    }
    const std::string s="s"+std::to_string(sequencia)+":";
    const auto comeca=[&](const char* p) { return forma.rfind(p,0)==0; };
    const bool alvo=comeca("decode-m1") || comeca("verify-m4") || comeca("prefill-m");
    const bool publicar=comeca("publicar");
    const bool unidos=comeca("draft-passo-m1x3");
    const bool draft=!unidos && (comeca("draft-passo-m1") || comeca("draft-m1") || comeca("redraft-m"));
    if(!alvo && !publicar && !unidos && !draft) throw std::runtime_error("unknown serve shape in the batch plan: "+forma);
    if(categoria=="estado") return {s+((alvo || publicar) ? "alvo:" : "draft:")+nome_b1,0};
    if(comeca("prefill-m")) return {"prefill:"+forma+":"+nome_b1,0};
    if(publicar) return {s+"verify-m4:"+nome_b1,0};
    if(unidos) {
        const size_t r=forma.rfind("-r");
        if(r!=std::string::npos && r+3==forma.size() && forma[r+2]>='0' && forma[r+2]<='9') {
            const uint64_t k=uint64_t(forma[r+2]-'0');
            if(k<1 || k>3) throw std::runtime_error("fused re-draft outside r1..r3: "+forma);
            const std::string hidden=s+"verify-m4:global.hyper_connection_mixer.hyper_input";
            if(nome_b1=="global.redraft.hyper_input") return {hidden,0};
            if(nome_b1=="global.hyper_connection_mixer.hyper_input") return {hidden,k*REDRAFT_LARGURA_HIDDEN*sizeof(float)};
        }
        if(nome_b1.rfind("global.draft.cabeca_podada.",0)==0) return {s+"unidos:"+nome_b1,0};
    }
    return {s+forma+":"+nome_b1,0};
}

class CoordenadorLote;

/**
 * Executor procurador de uma sequência numa forma: o laço da sequência k fala com ele como com o executor B1.
 * @llmdoc Tudo o que não lança vai direto ao executor do B1 alias da sequência (mesmos ids B1, bancos da sequência k);
 *   os lançamentos (executar, enfileirar_execucao e enfileirar_execucao_com_entradas) e a publicação PLE passam pelo
 *   coordenador, que decide o programa. As operações síncronas (escrever, ler, Engram síncrono) exigem o lote real
 *   fechado; a antecipação do Engram vai ao mesmo executor do preparo, que a espera.
 */
class ExecutorSequenciaLote final : public ExecutorServe {
public:
    /**
     * @param coordenador dono
     * @param sequencia sequência
     * @param forma nome da forma B1
     * @param alias executor do B1 alias da sequência nessa forma (ids B1)
     */
    ExecutorSequenciaLote(CoordenadorLote& coordenador,uint32_t sequencia,std::string forma,ExecutorServe& alias)
        :c_(coordenador),seq_(sequencia),forma_(std::move(forma)),alias_(alias) {}
    /**
     * Liga o publicador PLE (procurador da forma publicar da mesma sequência) a este procurador do verify.
     * @param publicador procurador do publicador
     * @param bonus buffer B1 `mtp.num_bonus` do publicador
     * @return void
     * @throws std::runtime_error publicador de outra sequência
     */
    void configurar_publicacao(ExecutorSequenciaLote& publicador,uint32_t bonus) {
        if(publicador.seq_!=seq_) throw std::runtime_error("publisher of another sequence");
        publicador_=&publicador;bonus_=bonus;
    }
    /** @return uint32_t sequência @llmdoc Só leitura. */
    uint32_t sequencia() const noexcept { return seq_; }
    /** @return const std::string& forma B1 @llmdoc Só leitura. */
    const std::string& forma() const noexcept { return forma_; }
    /** @return ExecutorServe& executor do B1 alias @llmdoc Só leitura do vínculo. */
    ExecutorServe& alias() noexcept { return alias_; }

    void escrever(uint32_t buffer,const void* dados,uint64_t bytes) override;
    /** @copydoc ExecutorServe::enfileirar_escrita @llmdoc Direto ao alias (os mesmos bancos do J2). */
    void enfileirar_escrita(uint32_t buffer,const void* dados,uint64_t bytes) override { alias_.enfileirar_escrita(buffer,dados,bytes); }
    /** @copydoc ExecutorServe::zerar @llmdoc Direto ao alias: cópia enfileirada no fluxo nulo. */
    void zerar(uint32_t buffer) override { alias_.zerar(buffer); }
    /** @copydoc ExecutorServe::zerar_inicio @llmdoc Direto ao alias, como o zerar (lote_zeragem=alcance). */
    void zerar_inicio(uint32_t buffer,uint64_t bytes) override { alias_.zerar_inicio(buffer,bytes); }
    void ler(uint32_t buffer,void* dados,uint64_t bytes) override;
    void preparar_engram(int64_t token,const std::array<int64_t,2>& contexto) override;
    void preparar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override;
    void preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override;
    /** @copydoc ExecutorServe::antecipar_engram_bloco @llmdoc Ao alias, o mesmo executor do preparo que a espera. */
    void antecipar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        alias_.antecipar_engram_bloco(tokens,contexto);
    }
    void executar() override;
    void publicar_ple(int32_t comprometidos) override;
    void enfileirar_execucao() override;
    void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) override;
    /** @copydoc ExecutorServe::enfileirar_copia @llmdoc Direto ao alias. */
    void enfileirar_copia(uint32_t destino,uint32_t origem,uint64_t bytes) override { alias_.enfileirar_copia(destino,origem,bytes); }
    /** @copydoc ExecutorServe::enfileirar_leitura @llmdoc Direto ao alias. */
    void enfileirar_leitura(uint32_t buffer,void* destino,uint64_t bytes) override { alias_.enfileirar_leitura(buffer,destino,bytes); }
    /** @copydoc ExecutorServe::endereco_dispositivo @llmdoc O banco da sequência, igual em todos os programas dela. */
    uint64_t endereco_dispositivo(uint32_t buffer) const override { return alias_.endereco_dispositivo(buffer); }
    /** @copydoc ExecutorServe::possui_enderecos_dispositivo @llmdoc Delegado ao alias real (A1.6d). */
    bool possui_enderecos_dispositivo() const noexcept override { return alias_.possui_enderecos_dispositivo(); }
    /** @copydoc ExecutorServe::enfileirar_dispersao_entradas @llmdoc Delegado ao alias real (A1.3b). */
    bool enfileirar_dispersao_entradas(const std::vector<uint32_t>& buffers,const std::vector<const void*>& origens,
                                       const std::vector<uint64_t>& tamanhos) override {
        return alias_.enfileirar_dispersao_entradas(buffers,origens,tamanhos);
    }
    void enfileirar_publicacao_ple(const int32_t* bonus) override;
    bool suporta_publicacao_verify_fundida() const noexcept override;
    void definir_publicar_no_verify_proximo(bool ativo) noexcept override;
    void definir_amostragem_proximo(const megakernel::amostragem::ParamAmostragemDev* params,size_t n) noexcept override;
    bool enfileirar_leitura_resumo_verify(void* destino_36b) override;
    /** @copydoc ExecutorServe::depois_do_passo @llmdoc Ao alias (despejo e registro do passo). */
    void depois_do_passo(int32_t posicao) override { alias_.depois_do_passo(posicao); }
    /** @copydoc ExecutorServe::depois_prefill_externo @llmdoc Ao alias. */
    void depois_prefill_externo(int32_t posicao) override { alias_.depois_prefill_externo(posicao); }
    /** @copydoc ExecutorServe::ultimo_kernel_ms @llmdoc O do programa que executou o último lançamento desta forma. */
    double ultimo_kernel_ms() const override { return kernel_ms_; }

private:
    friend class CoordenadorLote;
    CoordenadorLote& c_;
    uint32_t seq_;
    std::string forma_;
    ExecutorServe& alias_;
    ExecutorSequenciaLote* publicador_=nullptr;
    uint32_t bonus_=0;
    double kernel_ms_=0;
    megakernel::amostragem::ParamAmostragemDev amostragem_prox_{};
};

/**
 * Lote do decode procurador de uma sequência: o laço dela abre, fecha e conclui "o seu" lote; o coordenador reúne
 * os lotes das sequências no lote real único do dispositivo.
 * @llmdoc Cada sequência tem a própria memória fixada (AreaFixadaDecodeMTP), então as leituras e escritas
 *   enfileiradas de uma nunca reusam as da outra. O resultado da conclusão é o do lote real traduzido para os
 *   lançamentos desta sequência (ordinal próprio), para a regra de relançamento do laço continuar a mesma.
 */
class LoteSequenciaDecode final : public LoteDecodeMTP {
public:
    /**
     * @param coordenador dono
     * @param sequencia sequência
     * @param area memória fixada própria, viva enquanto o coordenador existir
     */
    LoteSequenciaDecode(CoordenadorLote& coordenador,uint32_t sequencia,AreaFixadaDecodeMTP& area)
        :c_(coordenador),seq_(sequencia),area_(area) {}
    void iniciar() override;
    FalhaLoteMTP concluir() override;
    void fechar() override;
    /** @return bool lote desta sequência aberto @llmdoc Só estado HOST do procurador. */
    bool aberto() const override { return aberto_; }
    double ultimo_GPU_ms() const override;
    /** @return AreaFixadaDecodeMTP& memória fixada desta sequência @llmdoc Viva enquanto o coordenador existir. */
    AreaFixadaDecodeMTP& area() override { return area_; }

private:
    friend class CoordenadorLote;
    CoordenadorLote& c_;
    uint32_t seq_;
    AreaFixadaDecodeMTP& area_;
    bool aberto_=false, fechado_=false;
    bool no_real_=false;                    ///< tem trabalho no lote real aberto
    std::vector<uint32_t> ordinais_;        ///< ordinal real de cada lançamento desta sequência no lote real
    std::vector<const std::string*> dedicados_;  ///< por índice de ordinais_: forma do lançamento dedicado, ou nulo no persistente
    std::optional<FalhaLoteMTP> cache_;     ///< resultado do lote real já concluído, ainda não entregue ao laço
};

/** Programa que lança várias sequências num lançamento: justaposto homogêneo ou heterogêneo. */
struct ProgramaConjuntoLote {
    ExecutorServe* executor=nullptr;                       ///< executor real do programa de lote
    std::vector<std::pair<uint32_t,std::string>> partes;   ///< (sequência, forma B1) de cada parte, em ordem crescente de sequência
    std::vector<VistaB1> vistas;                           ///< por parte: buffer B1 → buffer do programa
};

/** Recursos do HOST real que o coordenador usa (HIP no mk395_host, memória comum na prova de CPU). */
struct RecursosLoteHost {
    std::function<void*(size_t)> alocar_fixada;                       ///< memória HOST fixada, viva até o fim do processo
    std::function<void(uint64_t,uint64_t,uint64_t)> copiar_dispositivo;  ///< destino, origem, bytes: D2D no fluxo nulo
    std::function<uint64_t()> despejos_engram;                        ///< total de despejos do nível quente (vazio = sem guarda)
};

/**
 * Coordenador do lote justaposto: revezamento das threads dos laços, encontro dos lançamentos e lote real único.
 *
 * @llmdoc Uma thread por sequência, uma de cada vez (a principal dá a vez e espera ela ceder): o estado HOST de cada
 *   laço só é tocado pela thread dele, e o dispositivo só por quem tem a vez. Pontos de cessão: lançamento, conclusão
 *   do lote e operação síncrona com o lote real aberto. Quando todas cedem, o coordenador resolve: lançamentos de
 *   formas e tipo compatíveis com programa conjunto registrado vão num lançamento só (entradas traduzidas pelas
 *   vistas; as que não cabem no kernel de entradas vão antes, por escrita enfileirada da memória fixada do coordenador
 *   ou por cópia D2D); os demais vão sozinhos pelo B1 alias; sem lançamento pendente, o lote real é concluído — antes,
 *   as sequências com lote aberto e não fechado fora da conclusão concluem o próprio lote pelo laço delas
 *   (concluir_lote_decode injetado), para nenhum lote de sequência ficar dividido entre dois lotes reais.
 */
class CoordenadorLote {
public:
    /** Contagem dos lançamentos e conclusões, só registro. */
    struct Contagem { uint64_t conjuntos=0, sozinhos=0, sincronos=0, conclusoes_reais=0, injecoes=0, rodadas=0, esperas=0; };
    /** Uma tarefa de uma rodada: o que a thread da sequência executa. */
    struct Tarefa { uint32_t seq=0; std::function<std::string()> f; };

    /**
     * @param sequencias N
     * @param real lote do decode real (LoteDecodeMTPHIP), vivo enquanto o coordenador existir
     * @param recursos recursos do HOST
     * @throws std::runtime_error: N fora de 1..8 ou alocador fixado ausente
     * @llmdoc Aloca a memória fixada de cada sequência e a área de passagem das escritas que não cabem no kernel de
     *   entradas, e sobe as N threads (paradas até a primeira tarefa). Com N = 1 (o lote de uma vaga do modo -fast)
     *   nenhum encontro tem dois lançamentos, então todo lançamento vai sozinho pelo B1 alias da vaga.
     */
    CoordenadorLote(uint32_t sequencias,LoteDecodeMTP& real,RecursosLoteHost recursos)
        :n_(sequencias),real_(real),rec_(std::move(recursos)),engram_pendente_(sequencias,false) {
        if(sequencias<1 || sequencias>8) throw std::runtime_error("juxtaposed batch with sequences outside 1..8");
        if(!rec_.alocar_fixada || !rec_.copiar_dispositivo) throw std::runtime_error("juxtaposed batch without HOST resources");
        passagem_=static_cast<uint8_t*>(rec_.alocar_fixada(PASSAGEM_BYTES));
        if(!passagem_) throw std::runtime_error("pinned memory for the batch pass rejected");
        for(uint32_t s=0;s<n_;++s) {
            void* p=rec_.alocar_fixada(sizeof(AreaFixadaDecodeMTP));
            if(!p) throw std::runtime_error("pinned memory for the sequence rejected");
            areas_.push_back(new(p) AreaFixadaDecodeMTP());
            lotes_.push_back(std::make_unique<LoteSequenciaDecode>(*this,s,*areas_.back()));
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
     * Registra um programa conjunto (justaposto ou heterogêneo) depois de conferir as vistas.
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
     * LOTE-PESOS-P3 (lote_drafts_juntos=sim): liga a espera dos drafts — num encontro sem programa conjunto em que os
     * lançamentos pendentes são só de formas de `aguardam` e de `adiantam`, com pelo menos um de cada, vão sozinhos só
     * os de `adiantam`, e os de `aguardam` continuam parados no lançamento até o encontro seguinte.
     * @param aguardam formas seguradas (no B4: os drafts unidos podados)
     * @param adiantam formas que passam à frente (no B4: a publicação e os re-drafts avulsos redraft-m1..m3)
     * @param antes_de_agrupar true = aplica a espera antes do agrupamento por forma (Frente E: garante J4 homogêneo)
     * @return void
     * @throws std::runtime_error conjunto vazio, forma nos dois conjuntos ou forma sem procurador em alguma sequência
     * @llmdoc Sem esta chamada o resolver() é o de sempre. Cada encontro com espera lança ao menos um pedido, e uma vaga
     *   faz no máximo publicação e re-draft antes dos drafts do mesmo passo: a espera termina em poucos encontros, com
     *   todas as vagas nos drafts (programa conjunto) ou com algum lançamento de outra forma ou outra cessão (aí o
     *   encontro segue a regra de sempre e os segurados vão sozinhos). Os bits não mudam: cada vaga lança as mesmas
     *   etapas, na mesma ordem dela, sobre os próprios bancos; só muda a ordem entre vagas no fluxo comum. Com o
     *   agrupamento por forma (configurar_agrupamento_por_forma, LOTE-PESOS-P6) também ligado e antes_de_agrupar = false,
     *   o resolver() lança pelo lancar_agrupados antes desta regra, e a espera não age.
     */
    void configurar_espera_drafts(std::set<std::string> aguardam,std::set<std::string> adiantam,
                                  bool antes_de_agrupar=false) {
        if(aguardam.empty() || adiantam.empty()) throw std::runtime_error("batch draft wait without shapes");
        for(const auto& f:aguardam) if(adiantam.count(f)) throw std::runtime_error("shape both waiting and advanced: "+f);
        for(uint32_t s=0;s<n_;++s) for(const auto* c:{&aguardam,&adiantam}) for(const auto& f:*c)
            if(!formas_.count({s,f}) || !formas_.at({s,f}))
                throw std::runtime_error("draft wait shape without a proxy: "+f);
        formas_aguardam_=std::move(aguardam);
        formas_adiantam_=std::move(adiantam);
        espera_antes_de_agrupar_=antes_de_agrupar;
    }
    /**
     * Liga o agrupamento dos lançamentos pendentes pela forma (LOTE-PESOS-P6, lote_subconjuntos=j2j3).
     * @param ligado true agrupa; false mantém a resolução de antes (chave exata de todos os pendentes)
     * @return void
     * @throws std::logic_error: chamado com uma rodada em curso
     * @llmdoc Configuração da abertura, antes da primeira rodada. Ligado, cada resolução separa os lançamentos
     *   pendentes em grupos de mesma forma e mesmo tipo (síncrono ou não) e lança cada grupo pelo programa conjunto
     *   registrado para as vagas dele (J2, J3 ou J4), ou cada um sozinho pelo B1 alias se não houver; não espera
     *   nenhuma vaga. Desligado, o resolver() é o da ff9781e7.
     */
    void configurar_agrupamento_por_forma(bool ligado) {
        if(contexto_.c) throw std::logic_error("batch grouping configured inside a round");
        agrupar_por_forma_=ligado;
    }
    /** @return const Contagem& contagem @llmdoc Só leitura. */
    const Contagem& contagem() const noexcept { return contagem_; }
    /** @return uint32_t N @llmdoc Só leitura. */
    uint32_t sequencias() const noexcept { return n_; }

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
        for(const auto& t:tarefas) rs.push_back(postar(t.seq,t.f));
        ++contagem_.rodadas;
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
     * @throws std::runtime_error: fora de rodada com trabalho de outra sequência ainda aberto no lote real
     * @llmdoc Chamado pelos procuradores e pelo protocolo antes de linhas que não são `mtp`.
     */
    void exigir_lote_fechado() {
        if(!real_aberto_) return;
        ceder_ou_resolver(Ponto::EXIGE_FECHADO);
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

    static constexpr size_t PASSAGEM_BYTES=64*1024;
    enum class Ponto { OCIOSO, PRONTO, LANCAMENTO, CONCLUSAO, EXIGE_FECHADO, TERMINOU };
    enum class TipoLancamento { SINCRONO, LOTE, LOTE_ENTRADAS };
    /** Pedido de lançamento de um procurador, vivo enquanto a thread dele espera. */
    struct Pedido {
        TipoLancamento tipo=TipoLancamento::LOTE;
        ExecutorSequenciaLote* origem=nullptr;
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
    std::vector<bool> engram_pendente_;
    bool real_aberto_=false, real_fechado_=false;
    bool agrupar_por_forma_=false;          ///< LOTE-PESOS-P6: resolução por grupos de mesma forma
    bool espera_antes_de_agrupar_=false;    ///< Frente E: aplica espera dos drafts antes do agrupamento por forma
    uint32_t lancamentos_reais_=0;
    std::vector<uint32_t> disp_para_ordinal_;  ///< mapeia índice do replay persistente -> ordinal real do coordenador
    uint8_t* passagem_=nullptr;
    size_t passagem_usada_=0;
    Contagem contagem_;
    std::set<std::string> formas_aguardam_;  ///< LOTE-PESOS-P3: formas seguradas enquanto as de formas_adiantam_ lançam
    std::set<std::string> formas_adiantam_;  ///< LOTE-PESOS-P3: formas que vão sozinhas antes das seguradas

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
     * Cede a vez (dentro de uma tarefa) num ponto de encontro e espera a principal devolvê-la.
     * @param p ponto
     * @return void
     * @throws std::runtime_error: rodada abortada por falha de outra sequência
     */
    void ceder(Ponto p) {
        Fio* f=contexto_.f;
        std::unique_lock<std::mutex> g(m_);
        if(f->abortar || f->sair) throw std::runtime_error("juxtaposed batch: round aborted by another sequence's failure: "+causa_);
        f->ponto=p;f->vez=false;
        cv_.notify_all();
        cv_.wait(g,[&] { return f->vez; });
        if(f->abortar || f->sair) throw std::runtime_error("juxtaposed batch: round aborted by another sequence's failure: "+causa_);
    }
    /**
     * Cede dentro de uma tarefa deste coordenador; fora dela (thread do host, sem rodada) resolve na hora.
     * @param p ponto (CONCLUSAO ou EXIGE_FECHADO)
     * @return void
     * @throws std::logic_error: fora de rodada com lote aberto e não fechado de outra sequência
     */
    void ceder_ou_resolver(Ponto p) {
        if(contexto_.c==this && contexto_.f) { ceder(p);return; }
        if(!real_aberto_) return;
        for(auto& l:lotes_) if(l->no_real_ && !l->fechado_ && (p!=Ponto::CONCLUSAO || l.get()!=lote_corrente_direto_))
            throw std::logic_error("real batch with open work from another sequence outside a round");
        concluir_real();
    }
    LoteSequenciaDecode* lote_corrente_direto_=nullptr;  ///< lote que conclui fora de rodada (só durante a chamada)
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
        std::vector<Fio*> L,C,X;
        for(auto& f:fios_) {
            if(f->ponto==Ponto::LANCAMENTO) L.push_back(f.get());
            else if(f->ponto==Ponto::CONCLUSAO) C.push_back(f.get());
            else if(f->ponto==Ponto::EXIGE_FECHADO) X.push_back(f.get());
        }
        if(!L.empty()) {
            if(espera_antes_de_agrupar_ && L.size()>=2 && !formas_aguardam_.empty()) {
                size_t segurados=0;
                std::vector<Fio*> adiantados;
                for(auto* f:L) {
                    const auto& forma=f->pedido->origem->forma_;
                    if(formas_aguardam_.count(forma)) ++segurados;
                    else if(formas_adiantam_.count(forma)) adiantados.push_back(f);
                }
                if(segurados && !adiantados.empty() && segurados+adiantados.size()==L.size()) {
                    if(agrupar_por_forma_) lancar_agrupados(adiantados);
                    else for(auto* f:adiantados) lancar_sozinho(*f->pedido);
                    for(auto* f:adiantados) f->ponto=Ponto::PRONTO;
                    ++contagem_.esperas;
                    return;
                }
            }
            if(agrupar_por_forma_) {
                lancar_agrupados(L);
                for(auto* f:L) f->ponto=Ponto::PRONTO;
                return;
            }
            if(L.size()>=2) if(auto* p=achar_conjunto(L)) {
                lancar_conjunto(*p,L);
                for(auto* f:L) f->ponto=Ponto::PRONTO;
                return;
            }
            // LOTE-PESOS-P3: com a espera dos drafts ligada, os adiantados vão sozinhos e os segurados ficam parados.
            // Com o agrupamento por forma (P6) ligado junto, a resolução já saiu acima por lancar_agrupados e esta
            // regra não age.
            if(L.size()>=2 && !formas_aguardam_.empty()) {
                size_t segurados=0;
                std::vector<Fio*> adiantados;
                for(auto* f:L) {
                    const auto& forma=f->pedido->origem->forma_;
                    if(formas_aguardam_.count(forma)) ++segurados;
                    else if(formas_adiantam_.count(forma)) adiantados.push_back(f);
                }
                if(segurados && !adiantados.empty() && segurados+adiantados.size()==L.size()) {
                    for(auto* f:adiantados) { lancar_sozinho(*f->pedido);f->ponto=Ponto::PRONTO; }
                    ++contagem_.esperas;
                    return;
                }
            }
            for(auto* f:L) { lancar_sozinho(*f->pedido);f->ponto=Ponto::PRONTO; }
            return;
        }
        if(C.empty() && X.empty()) return;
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
                ++contagem_.injecoes;injetou=true;
            }
            if(injetou) return;
            concluir_real();
        }
        for(auto* f:C) f->ponto=Ponto::PRONTO;
        for(auto* f:X) f->ponto=Ponto::PRONTO;
    }
    /**
     * Programa conjunto para os lançamentos pendentes, se todos têm o mesmo tipo de execução.
     * @param L threads paradas em lançamento
     * @return ProgramaConjuntoLote* programa registrado para o conjunto (sequência, forma), ou nulo
     */
    ProgramaConjuntoLote* achar_conjunto(const std::vector<Fio*>& L) {
        const bool sincrono=L[0]->pedido->tipo==TipoLancamento::SINCRONO;
        std::vector<std::pair<uint32_t,std::string>> chave;
        for(auto* f:L) {
            if((f->pedido->tipo==TipoLancamento::SINCRONO)!=sincrono) return nullptr;
            chave.emplace_back(f->seq,f->pedido->origem->forma_);
        }
        const auto it=conjuntos_.find(chave);
        return it==conjuntos_.end() ? nullptr : &it->second;
    }
    /**
     * Lança os pendentes agrupados pela forma (LOTE-PESOS-P6): cada grupo de mesma forma e mesmo tipo vai pelo
     * programa conjunto registrado para as vagas dele, ou cada lançamento do grupo sozinho pelo B1 alias.
     * @param L threads paradas em lançamento, em ordem crescente de vaga
     * @return void
     * @llmdoc Os grupos saem na ordem da primeira vaga de cada um e, dentro do grupo, em ordem crescente de vaga
     *   (a ordem das partes registradas). A chave de cada grupo é achada por achar_conjunto, a mesma regra de antes
     *   aplicada ao subconjunto: com o J4 só, um grupo de quatro acha o J4 e os demais vão sozinhos, como antes. As
     *   exceções ficam nos pedidos (lancar_conjunto e lancar_sozinho), como no caminho sem agrupamento. A ordem entre
     *   grupos não muda bits: cada vaga só lê e grava os próprios bancos e os comuns imutáveis.
     */
    void lancar_agrupados(const std::vector<Fio*>& L) {
        std::vector<std::vector<Fio*>> grupos;
        for(auto* f:L) {
            const bool sincrono=f->pedido->tipo==TipoLancamento::SINCRONO;
            const auto it=std::find_if(grupos.begin(),grupos.end(),[&](const std::vector<Fio*>& g) {
                return g[0]->pedido->origem->forma_==f->pedido->origem->forma_ &&
                       (g[0]->pedido->tipo==TipoLancamento::SINCRONO)==sincrono;
            });
            if(it==grupos.end()) grupos.push_back({f});
            else it->push_back(f);
        }
        for(const auto& g:grupos) {
            if(g.size()>=2) if(auto* p=achar_conjunto(g)) { lancar_conjunto(*p,g);continue; }
            for(auto* f:g) lancar_sozinho(*f->pedido);
        }
    }
    /**
     * Anota um lançamento: ordinal real das sequências envolvidas (lote) ou fim das tabelas Engram pendentes (síncrono).
     * @param tipo tipo de execução
     * @param seqs sequências do lançamento
     * @param no_dispositivo true quando o executor enfileira no replay do persistente.hsaco (LoteDecodeMTPHIP)
     * @param forma forma B1 do lançamento (a da primeira parte, no programa conjunto), guardada no procurador
     * @return void
     * @llmdoc Cada sequência guarda, ao lado do ordinal, se o lançamento foi dedicado (dedicados_, com a forma) ou
     *   persistente (nulo), para traduzir_relancamento. Os vetores reaproveitam a capacidade entre lotes.
     */
    void anotar_lancamento(TipoLancamento tipo,const std::vector<uint32_t>& seqs,bool no_dispositivo,const std::string& forma) {
        if(tipo==TipoLancamento::SINCRONO) {
            for(auto s:seqs) engram_pendente_[s]=false;
            ++contagem_.sincronos;
            return;
        }
        const uint32_t r=lancamentos_reais_++;
        if(no_dispositivo) disp_para_ordinal_.push_back(r);
        for(auto s:seqs) {
            lotes_[s]->ordinais_.push_back(r);
            lotes_[s]->dedicados_.push_back(no_dispositivo ? nullptr : &forma);
        }
    }
    /**
     * Lança um pedido sozinho pelo B1 alias da sequência, com as entradas originais (ids B1).
     * @param p pedido
     * @return void
     * @llmdoc A exceção do executor fica no pedido e a thread dona a relança.
     */
    void lancar_sozinho(Pedido& p) {
        try {
            auto& a=p.origem->alias_;
            const auto am=p.origem->amostragem_prox_;
            p.origem->amostragem_prox_={};
            a.definir_amostragem_proximo(&am,1u);
            switch(p.tipo) {
                case TipoLancamento::SINCRONO: a.executar();break;
                case TipoLancamento::LOTE: a.enfileirar_execucao();break;
                case TipoLancamento::LOTE_ENTRADAS: a.enfileirar_execucao_com_entradas(p.escritas,p.copia);break;
            }
            p.origem->kernel_ms_=a.ultimo_kernel_ms();
            anotar_lancamento(p.tipo,{p.origem->seq_},a.usa_lote_dispositivo(),p.origem->forma_);
            ++contagem_.sozinhos;
        } catch(...) { p.erro=std::current_exception(); }
    }
    /**
     * Lança os pedidos de várias sequências num lançamento do programa conjunto.
     * @param p programa conjunto
     * @param L threads paradas, na ordem das partes
     * @return void
     * @llmdoc As entradas de cada sequência são traduzidas pela vista dela (buffer B1 → buffer do programa). Até duas
     *   escritas e uma cópia vão no kernel de entradas; as escritas a mais vão antes por enfileirar_escrita com os
     *   bytes na passagem fixada do coordenador (viva até a conclusão do lote real) e as cópias a mais por cópia D2D
     *   no fluxo nulo, também antes do lançamento: os mesmos bytes nos mesmos bancos. Exceção vai a todos os pedidos.
     */
    void lancar_conjunto(ProgramaConjuntoLote& p,const std::vector<Fio*>& L) {
        try {
            auto& ex=*p.executor;
            std::vector<megakernel::amostragem::ParamAmostragemDev> params_am(L.size());
            for(size_t i=0;i<L.size();++i) {
                params_am[i]=L[i]->pedido->origem->amostragem_prox_;
                L[i]->pedido->origem->amostragem_prox_={};
            }
            ex.definir_amostragem_proximo(params_am.data(),params_am.size());
            std::vector<EscritaImediataMTP> escritas;
            std::vector<CopiaDispositivoMTP> copias;
            std::vector<uint32_t> seqs;
            for(size_t i=0;i<L.size();++i) {
                const Pedido& q=*L[i]->pedido;
                const auto& mapa=p.vistas.at(i).b1_para_lote;
                seqs.push_back(L[i]->seq);
                for(const auto& w:q.escritas) if(w.dados || w.bytes) escritas.push_back({mapa.at(w.buffer),w.dados,w.bytes});
                if(q.copia.origem || q.copia.bytes) copias.push_back({mapa.at(q.copia.buffer),q.copia.origem,q.copia.bytes});
            }
            const TipoLancamento tipo=L[0]->pedido->tipo;
            if(tipo==TipoLancamento::SINCRONO) ex.executar();
            else {
                const auto [capEscritas,capCopias]=ex.capacidade_entradas_lote();
                const size_t nImed=std::min(escritas.size(),capEscritas);
                const size_t nCop=std::min(copias.size(),capCopias);
                // Valida toda a passagem alinhada antes da primeira escrita enfileirada.
                size_t fim=passagem_usada_;
                for(size_t i=nImed;i<escritas.size();++i) {
                    const uint64_t bytes=escritas[i].bytes;
                    if(!escritas[i].dados || !bytes || bytes>PASSAGEM_BYTES ||
                       (bytes+15)/16*16>PASSAGEM_BYTES-fim)
                        throw std::runtime_error("pinned batch pass exhausted or invalid write");
                    fim+=size_t((bytes+15)/16*16);
                }
                for(size_t i=nImed;i<escritas.size();++i) {
                    uint8_t* destino=passagem_+passagem_usada_;
                    std::memcpy(destino,escritas[i].dados,escritas[i].bytes);
                    passagem_usada_+=(escritas[i].bytes+15)/16*16;
                    ex.enfileirar_escrita(escritas[i].buffer,destino,escritas[i].bytes);
                }
                for(size_t i=nCop;i<copias.size();++i) {
                    rec_.copiar_dispositivo(ex.endereco_dispositivo(copias[i].buffer),copias[i].origem,copias[i].bytes);
                }
                if(!escritas.empty() || !copias.empty()) {
                    if(nImed>2 || nCop>1) {
                        ex.enfileirar_execucao_com_entradas_n(nImed ? escritas.data() : nullptr,nImed,
                                                              nCop ? copias.data() : nullptr,nCop);
                    } else {
                        EscritaImediataMTP imediatas[2]={};
                        for(size_t i=0;i<nImed;++i) imediatas[i]=escritas[i];
                        CopiaDispositivoMTP copia=nCop ? copias[0] : CopiaDispositivoMTP{};
                        ex.enfileirar_execucao_com_entradas(imediatas,copia);
                    }
                } else ex.enfileirar_execucao();
            }
            for(auto* f:L) f->pedido->origem->kernel_ms_=ex.ultimo_kernel_ms();
            anotar_lancamento(tipo,seqs,ex.usa_lote_dispositivo(),L[0]->pedido->origem->forma_);
            ++contagem_.conjuntos;
        } catch(...) {
            const auto e=std::current_exception();
            for(auto* f:L) f->pedido->erro=e;
        }
    }
    /**
     * Traduz um TIMEOUT relançável do lote real para os lançamentos de uma sequência.
     * @param l lote da sequência, com ordinais_ e dedicados_ do lote real que falhou
     * @param f falha do lote real
     * @param ord_falha ordinal real do lançamento persistente que falhou
     * @return FalhaLoteMTP {relancavel, j, erro, lançamentos dela}, com j no primeiro persistente dela de ordinal ≥
     *   ord_falha; sucesso quando ela não tem persistente com ordinal ≥ ord_falha
     * @throws std::runtime_error: lançamento dedicado da sequência depois do primeiro persistente dela pulado
     * @llmdoc O latch pula todo persistente a partir do falho (que só repete tarefas repetíveis), mas os dedicados não
     *   consultam o latch: rodam mesmo depois da falha. Cada vaga só lê e grava os próprios bancos, os comuns
     *   imutáveis (pesos e o nível quente do Engram, gravado só pelo HOST) e temporários que cada lançamento grava
     *   antes de ler; logo, o que um persistente pulado deixa de gravar só falta à mesma vaga. Um dedicado da vaga
     *   antes do primeiro persistente dela pulado rodou com as entradas certas e não se repete (o refazer começa nesse
     *   persistente); uma vaga só com dedicados a partir da falha concluiu tudo e recebe sucesso. Um dedicado da vaga
     *   depois de um persistente dela pulado rodou com entradas velhas, e refazer o repetiria (a publicação PLE
     *   dedicada desloca a janela no próprio lugar): erro fatal. Sem dedicados no lote, é a regra de antes (primeiro
     *   lançamento com ordinal ≥ ord_falha).
     */
    FalhaLoteMTP traduzir_relancamento(const LoteSequenciaDecode& l,const FalhaLoteMTP& f,uint32_t ord_falha) const {
        const uint32_t n=uint32_t(l.ordinais_.size());
        uint32_t j=0;
        while(j<n && (l.ordinais_[j]<ord_falha || l.dedicados_[j])) ++j;
        if(j==n) return {};
        for(uint32_t i=j+1;i<n;++i) if(l.dedicados_[i])
            throw std::runtime_error("real batch: TIMEOUT error="+std::to_string(f.erro)+" in the persistent launch of "
                                     "ordinal "+std::to_string(ord_falha)+" (replay "+std::to_string(f.lancamento)+
                                     ") cannot be relaunched in slot "+std::to_string(l.seq_)+": the dedicated executor of "
                                     "shape "+*l.dedicados_[i]+" launched at ordinal "+std::to_string(l.ordinais_[i])+
                                     " after the skipped persistent one at ordinal "+std::to_string(l.ordinais_[j])+
                                     " of the same slot, without checking the latch, and redoing it would repeat its effect");
        return {true,j,f.erro,n};
    }
    /**
     * Conclui o lote real e guarda em cada sequência com trabalho nele o resultado traduzido para os ordinais dela.
     * @return void
     * @throws std::runtime_error: erro não relançável do lote real, contagem do dispositivo diferente da do coordenador
     *   ou TIMEOUT relançável com lançamento dedicado de uma sequência depois de um persistente pulado dela
     *   (traduzir_relancamento)
     * @throws std::logic_error: resultado relançável anterior ainda não entregue (lote de sequência dividido)
     * @llmdoc Num TIMEOUT relançável no ordinal real r, cada sequência recebe o resultado de traduzir_relancamento:
     *   {relancavel, j, erro, lançamentos dela} a partir do primeiro persistente dela pulado pelo latch, ou sucesso se
     *   nenhum persistente dela foi pulado. A passagem fixada e as tabelas Engram pendentes são liberadas aqui.
     */
    void concluir_real() {
        const FalhaLoteMTP f=real_.concluir();
        real_aberto_=real_fechado_=false;
        ++contagem_.conclusoes_reais;
        uint32_t ord_falha=0;
        if(f.relancavel) {
            if(f.lancamentos!=disp_para_ordinal_.size() || f.lancamento>=disp_para_ordinal_.size())
                throw std::runtime_error("real batch: device launches do not match the coordinator's");
            ord_falha=disp_para_ordinal_[f.lancamento];
        }
        for(auto& l:lotes_) {
            if(!l->no_real_) continue;
            const FalhaLoteMTP r=f.relancavel ? traduzir_relancamento(*l,f,ord_falha) : FalhaLoteMTP{};
            if(l->cache_ && l->cache_->relancavel) throw std::logic_error("sequence batch relaunch split across two real batches");
            l->cache_=r;l->no_real_=false;l->ordinais_.clear();l->dedicados_.clear();
        }
        lancamentos_reais_=0;disp_para_ordinal_.clear();passagem_usada_=0;
        std::fill(engram_pendente_.begin(),engram_pendente_.end(),false);
    }
    /**
     * Pedido de lançamento de um procurador: cede a vez (em rodada) ou lança sozinho (fora dela).
     * @param e procurador
     * @param tipo tipo de execução
     * @param escritas escritas imediatas (LOTE_ENTRADAS) ou nulo
     * @param copia cópia (LOTE_ENTRADAS) ou nulo
     * @return void
     * @throws std::logic_error: lançamento enfileirado fora do lote aberto da sequência
     * @throws a exceção do lançamento
     */
    void lancar(ExecutorSequenciaLote& e,TipoLancamento tipo,const EscritaImediataMTP* escritas,const CopiaDispositivoMTP* copia) {
        if(tipo==TipoLancamento::SINCRONO) exigir_lote_fechado();
        else {
            const auto& l=*lotes_[e.seq_];
            if(!real_aberto_ || real_fechado_ || !l.aberto_ || !l.no_real_ || l.fechado_)
                throw std::logic_error("queued launch outside the open batch of sequence "+std::to_string(e.seq_));
        }
        Pedido p;
        p.tipo=tipo;p.origem=&e;
        if(escritas) { p.escritas[0]=escritas[0];p.escritas[1]=escritas[1]; }
        if(copia) p.copia=*copia;
        if(contexto_.c==this && contexto_.f) {
            contexto_.f->pedido=&p;
            try { ceder(Ponto::LANCAMENTO); }
            catch(...) { contexto_.f->pedido=nullptr;throw; }
            contexto_.f->pedido=nullptr;
        } else lancar_sozinho(p);
        if(p.erro) std::rethrow_exception(p.erro);
    }
    /**
     * Preparo do Engram com a guarda de despejo entre sequências.
     * @param seq sequência
     * @param preparar o preparo (no executor alias)
     * @return void
     * @throws std::runtime_error: despejo no nível quente durante o preparo com a tabela de outra sequência pendente
     * @llmdoc O nível quente é LRU de dono único: o preparo de uma sequência só despeja a cauda, e as linhas da tabela
     *   pendente de outra sequência estão na frente; com o nível de 100 M de linhas da produção nenhum preparo de
     *   decode chega lá. Mesmo assim um despejo com tabela alheia pendente encerra (exceção explícita), porque a linha
     *   despejada poderia ser lida pelo lançamento conjunto. Sem contador do HOST, a guarda não existe.
     */
    void preparar_engram_guardado(uint32_t seq,const std::function<void()>& preparar) {
        const uint64_t antes=rec_.despejos_engram ? rec_.despejos_engram() : 0;
        preparar();
        if(rec_.despejos_engram && rec_.despejos_engram()!=antes)
            for(uint32_t s=0;s<n_;++s) if(s!=seq && engram_pendente_[s])
                throw std::runtime_error("hot-tier dump with the Engram table of sequence "+std::to_string(s)+" pendente");
        engram_pendente_[seq]=true;
    }
};

inline void ExecutorSequenciaLote::escrever(uint32_t buffer,const void* dados,uint64_t bytes) {
    c_.exigir_lote_fechado();alias_.escrever(buffer,dados,bytes);
}
inline void ExecutorSequenciaLote::ler(uint32_t buffer,void* dados,uint64_t bytes) {
    c_.exigir_lote_fechado();alias_.ler(buffer,dados,bytes);
}
inline void ExecutorSequenciaLote::preparar_engram(int64_t token,const std::array<int64_t,2>& contexto) {
    c_.exigir_lote_fechado();
    c_.preparar_engram_guardado(seq_,[&] { alias_.preparar_engram(token,contexto); });
}
inline void ExecutorSequenciaLote::preparar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
    c_.exigir_lote_fechado();
    c_.preparar_engram_guardado(seq_,[&] { alias_.preparar_engram_bloco(tokens,contexto); });
}
inline void ExecutorSequenciaLote::preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) {
    c_.preparar_engram_guardado(seq_,[&] { alias_.preparar_engram_bloco_no_fluxo(tokens,contexto); });
}
inline void ExecutorSequenciaLote::executar() { c_.lancar(*this,CoordenadorLote::TipoLancamento::SINCRONO,nullptr,nullptr); }
inline void ExecutorSequenciaLote::enfileirar_execucao() { c_.lancar(*this,CoordenadorLote::TipoLancamento::LOTE,nullptr,nullptr); }
inline void ExecutorSequenciaLote::enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) {
    c_.lancar(*this,CoordenadorLote::TipoLancamento::LOTE_ENTRADAS,escritas,&copia);
}
/**
 * @copydoc ExecutorServe::publicar_ple
 * @llmdoc Igual ao ExecutorHIP::publicar_ple, com o publicador procurador: o lançamento dele passa pelo encontro e vai
 *   num lançamento só quando as duas sequências publicam juntas.
 */
inline void ExecutorSequenciaLote::publicar_ple(int32_t comprometidos) {
    if(!publicador_ || comprometidos<1 || comprometidos>4) throw std::runtime_error("invalid PLE MTP publication in the batch");
    const int32_t bonus=comprometidos-1;
    publicador_->escrever(bonus_,&bonus,4);publicador_->executar();publicador_->depois_do_passo(0);
}
/**
 * @copydoc ExecutorServe::enfileirar_publicacao_ple
 * @llmdoc Igual ao ExecutorHIP::enfileirar_publicacao_ple, com o publicador procurador.
 */
inline void ExecutorSequenciaLote::enfileirar_publicacao_ple(const int32_t* bonus) {
    if(!publicador_) throw std::runtime_error("queued PLE MTP publication without a publisher in the batch");
    if(bonus) {
        if(*bonus<0 || *bonus>3) throw std::runtime_error("queued PLE MTP publication with a bonus outside 0..3");
        publicador_->enfileirar_escrita(bonus_,bonus,4);
    }
    publicador_->enfileirar_execucao();publicador_->depois_do_passo(0);
}
/**
 * @copydoc ExecutorServe::suporta_publicacao_verify_fundida
 * @llmdoc Só em B1 (n_ == 1): em N >= 2 o lançamento pode ir a um programa conjunto J2/J3/J4 no lugar do alias.
 */
inline bool ExecutorSequenciaLote::suporta_publicacao_verify_fundida() const noexcept {
    return c_.sequencias()==1u && alias_.suporta_publicacao_verify_fundida();
}
/**
 * @copydoc ExecutorServe::definir_publicar_no_verify_proximo
 * @llmdoc Repassado ao alias somente em B1 (n_ == 1), onde todo lançamento vai direto ao alias.
 */
inline void ExecutorSequenciaLote::definir_publicar_no_verify_proximo(bool ativo) noexcept {
    if(c_.sequencias()==1u) alias_.definir_publicar_no_verify_proximo(ativo);
}
/**
 * @copydoc ExecutorServe::definir_amostragem_proximo
 * @llmdoc Guarda o parâmetro da vaga para repasse ao alias (sozinho) ou ao executor conjunto (lote B2..B4).
 */
inline void ExecutorSequenciaLote::definir_amostragem_proximo(const megakernel::amostragem::ParamAmostragemDev* params,
                                                              size_t n) noexcept {
    amostragem_prox_=(params && n>=1u) ? params[0] : megakernel::amostragem::ParamAmostragemDev{};
}
/**
 * @copydoc ExecutorServe::enfileirar_leitura_resumo_verify
 * @llmdoc Repassado ao alias somente em B1 (n_ == 1); em N >= 2 devolve false para as 3 leituras padrão.
 */
inline bool ExecutorSequenciaLote::enfileirar_leitura_resumo_verify(void* destino_36b) {
    return c_.sequencias()==1u && alias_.enfileirar_leitura_resumo_verify(destino_36b);
}

/**
 * @copydoc LoteDecodeMTP::iniciar
 * @llmdoc Com o lote real fechado e enviado (só lotes fechados nele), espera a conclusão dele; sem lote real aberto,
 *   abre um. A sequência passa a ter trabalho no lote real.
 */
inline void LoteSequenciaDecode::iniciar() {
    if(aberto_) throw std::runtime_error("sequence decode batch already open");
    if(cache_) throw std::logic_error("sequence batch with an undelivered result");
    if(c_.real_fechado_) c_.ceder_ou_resolver(CoordenadorLote::Ponto::EXIGE_FECHADO);
    if(!c_.real_aberto_) { c_.real_.iniciar();c_.real_aberto_=true; }
    aberto_=true;fechado_=false;no_real_=true;ordinais_.clear();dedicados_.clear();
}
/**
 * @copydoc LoteDecodeMTP::concluir
 * @llmdoc Com trabalho no lote real aberto, cede até a conclusão dele; depois entrega o resultado guardado.
 */
inline FalhaLoteMTP LoteSequenciaDecode::concluir() {
    if(!aberto_) throw std::runtime_error("completion of a closed decode batch in the sequence");
    if(no_real_) {
        if(!c_.real_aberto_) throw std::logic_error("sequence with work in a closed real batch");
        c_.lote_corrente_direto_=this;
        try { c_.ceder_ou_resolver(CoordenadorLote::Ponto::CONCLUSAO); }
        catch(...) { c_.lote_corrente_direto_=nullptr;throw; }
        c_.lote_corrente_direto_=nullptr;
    }
    if(!cache_) throw std::logic_error("sequence batch without a result after completion");
    const FalhaLoteMTP r=*cache_;
    cache_.reset();aberto_=fechado_=false;
    return r;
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
/** @return double intervalo GPU do último lote real concluído @llmdoc Do lote real inteiro (todas as sequências). */
inline double LoteSequenciaDecode::ultimo_GPU_ms() const { return c_.real_.ultimo_GPU_ms(); }

/**
 * Plano textual da troca em lote: o que o condutor de texto do HOST (mk395_host.cpp::rodar_serve_texto) sabe do
 * prefill, agora por vaga e com o tamanho do prompt vindo na linha `entrar`.
 * @llmdoc Sem o executor grande (capacidade_bloco 0) o prefixo é o de blocos de 2048 e a cauda vai em `passo`; com
 *   ele e o M8B (capacidade acima de 2048 e prefixo do prefill grande acima de 2048) o prefixo vai em linhas de
 *   min(capacidade, o que falta). A função prefixo_grande é a prefixo_grande_texto do HOST (não replicada aqui). Com
 *   prefixo_por_vaga (lote_prefixo_reaproveitado=vaga, VAGAS-ADAPTATIVO), a linha que cruzaria a guarda G (último
 *   múltiplo de 2048 do prompt) termina nela, a mesma regra do rodar_serve_texto da E17/E3 com o reaproveitamento
 *   ligado, e a vaga guarda o prefixo [0, G) depois da resposta dessa linha. Com estacionamento_sozinha
 *   (lote_estacionamento_sozinha, DIFF-8K-262K P2), o plano de linhas é o mesmo; muda só o momento do draft-prefill
 *   das linhas intermediárias da vaga sozinha (ServeLoteJustapostoT::atender_prompt).
 *   Ganchos NPU (NPU-LOTE-B4, opção ligada pela presença das opções NPU no argv da troca): os quatro vêm juntos, da
 *   sessão E3 única do lote (servir_lote_justaposto.h); vazios, o protocolo é o de antes e nenhuma linha toca a NPU.
 *   A decisão NPU ou GPU de cada linha continua só do executor (blocos de 2048 até G), então não depende da carga.
 *   Ganchos Radix (Frente F, árvore compartilhada de servir_lote_justaposto.h): vêm juntos ou todos vazios. O
 *   `entrar` aceito pela árvore fixa o nó (radix_fixar), e a fixação é solta (radix_soltar) logo depois do
 *   radix_restaurar da primeira linha ou na recusa que zera a vaga antes dele.
 */
struct PlanoTextoLote {
    uint32_t contexto=0;                                        ///< tokens por vaga: prompt mais saída
    uint32_t capacidade_bloco=0;                                ///< tokens da linha `bloco` do executor grande; 0 = sem executor grande
    std::function<uint32_t(uint32_t)> prefixo_grande;           ///< prefixo do prefill grande (M8B); vazio = sem M8B
    std::function<void(uint32_t,uint32_t,uint32_t)> admitir;    ///< vaga, total, máximo; RecusaProtocolo = recusa limpa
    /// Fase 2 (pool KV compartilhado): valida e reserva capacidade física no `entrar` antes de aceitar `entrou <s>`
    /// (vaga, total, máximo, base, radixExterno); RecusaProtocolo `"pool_kv_cheio ..."` vira `recusado_seq`.
    std::function<void(uint32_t,uint32_t,uint32_t,uint32_t,bool)> verificar_pool_kv;
    /// Fase 2 (pool KV compartilhado): cancela reserva de admissão e fixação local da vaga em recusa pré-GPU ou `fim`.
    std::function<void(uint32_t)> cancelar_reserva_pool_kv;
    std::function<void(uint32_t)> conferir_fim;                 ///< vaga: fim do lote do prefill grande dela (conferir_fim_lote)
    bool prefixo_por_vaga=false;                                ///< KVPREFIXO por vaga: `entrar ... reaproveitar=<G> fnv=<hex>` e guarda em G
    uint32_t estacionamento_sozinha=0;                          ///< bancos do draft estacionado registrados nos laços (vaga sozinha); 0 = desligado
    std::function<void(uint32_t,uint32_t,uint32_t)> abrir_NPU;  ///< vaga, total, base: abre a requisição NPU da vaga
    std::function<void(uint32_t)> cancelar_NPU;                 ///< vaga: desfaz a abertura na recusa da primeira linha
    std::function<void(uint32_t)> concluir_NPU;                 ///< vaga: conclui a requisição NPU depois da linha que consome G
    std::function<std::optional<uint32_t>()> dono_NPU;          ///< vaga dona da requisição NPU aberta; vazio = nenhuma
    std::function<bool(int32_t,uint64_t)> radix_fixar;          ///< Frente F: fixa o nó (G, fnv) da árvore compartilhada, se existir
    std::function<void(int32_t,uint64_t)> radix_soltar;         ///< Frente F: solta a fixação do nó (G, fnv)
    std::function<void(uint32_t,bool)> radix_guardar;           ///< Frente F: publica snapshot da vaga na árvore compartilhada
    std::function<void(uint32_t)> radix_finalizar_draft;        ///< Frente F: conclui cópia do cache QSA draft da vaga
    std::function<std::vector<int32_t>(uint32_t,int32_t,uint64_t)> radix_restaurar; ///< Frente F: restaura (G, fnv) na vaga e devolve ids
    /// VISAO-PREFILL: tokens de imagem por requisição aceitos nas linhas `imagem` (imagem_linhas_max); 0 = recusa imagem
    uint32_t imagem_linhas_max=0;
    /// VISAO-PREFILL: assinatura multimodal do nó (G, fnv) da árvore Radix (nula sem o nó); vazio sem a árvore
    std::function<const AssinaturaMultimodal*(int32_t,uint64_t)> radix_assinatura;
    /// VISAO-PREFILL: copia os pixels BF16 de uma imagem da seção nomeada (nome, deslocamento, bytes), a fonte `pixels`
    /// do servidor; vazio = fonte `pixels` indisponível nesta troca
    std::function<std::vector<uint16_t>(const std::string&,uint64_t,uint64_t)> ler_pixels;
    /// VISAO-PREFILL: torre de visão ligada aos laços (opção torre_visao), dada a grade em patches (1, 2h, 2w) de cada
    /// imagem da requisição até aqui: devolve vazio quando a chamada cabe na memória reservada da torre, senão o motivo
    /// da recusa (TorreVisaoServeHIP::motivo_recusa); vazio = sem torre, a fonte `pixels` é lida e recusada
    std::function<std::string(const std::vector<std::array<uint32_t,3>>&)> torre_visao;
};

/**
 * Lê os campos de reaproveitamento do `entrar` do lote com prefixo por vaga, sem tocar estado algum.
 * @param campos texto `reaproveitar=<G> fnv=<hex>` (um espaço entre os dois campos, nada mais)
 * @param base recebe G quando a sintaxe é válida
 * @param fnv recebe o hash dos G ids quando a sintaxe é válida
 * @return std::string vazio com a sintaxe válida; senão o motivo da recusa
 * @llmdoc Mesma sintaxe dos campos do cabeçalho `requisicao` da sessão aberta (ler_cabecalho_requisicao do
 *   mk395_host.cpp): decimal sem sinal de até 9 dígitos, maior que zero e múltiplo de 2048, e hexadecimal de 1 a 16
 *   dígitos. A conferência contra o prefixo guardado da vaga é do atender_entrar.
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
    if(!base || base%2048) return "reaproveitar requires a multiple of 2048 greater than zero";
    return {};
}

/**
 * VISAO-PREFILL: conferência multimodal de uma linha do prompt, sem tocar estado.
 * @param primeiraLinha a linha é a primeira do prompt (a requisição ainda pode ser recusada limpa)
 * @param requisicao imagens declaradas pela requisição (inclusive as da fonte `prefixo`)
 * @param base G reaproveitado (0 = sem retomada)
 * @param radixExterno a retomada vem da árvore Radix compartilhada, não do prefixo da própria vaga
 * @param radixAssinatura gancho PlanoTextoLote::radix_assinatura (vazio sem a árvore)
 * @param fnv hash do prefixo declarado no `entrar`
 * @param guardadaVaga assinatura do prefixo guardado pela vaga (usada sem radixExterno)
 * @return std::string vazio quando a linha pode seguir; senão o motivo da recusa
 * @throws std::runtime_error os do gancho radix_assinatura
 * @llmdoc Ponto único da fiação da conferência (ServeLoteJustapostoT::conferir_multimodal_primeira_linha), provado
 *   na CPU: só a primeira linha confere; sem base nada a conferir; com a árvore Radix a assinatura guardada vem do nó
 *   (G, fnv), e sem o gancho a linha é recusada; sem ela, vem do prefixo da vaga; a comparação é
 *   conferir_assinatura_retomada.
 */
inline std::string conferir_retomada_multimodal(bool primeiraLinha,const RequisicaoMultimodal& requisicao,uint32_t base,
        bool radixExterno,const std::function<const AssinaturaMultimodal*(int32_t,uint64_t)>& radixAssinatura,
        uint64_t fnv,const AssinaturaMultimodal& guardadaVaga) {
    if(!primeiraLinha || !base) return {};
    const AssinaturaMultimodal* guardada=&guardadaVaga;
    if(radixExterno) {
        if(!radixAssinatura) return "Radix prefix without a multimodal signature";
        guardada=radixAssinatura(int32_t(base),fnv);
    }
    return conferir_assinatura_retomada(requisicao,base,guardada);
}

/**
 * Protocolo LOTE-MUX v1 do residente (frente D16, `PROTOCOLO-LOTE-MUX-v1.md`) sobre o coordenador do lote.
 *
 * @tparam Laco laço de cada vaga: LacoServeMTP na DLL (ServeLoteJustaposto); a prova de CPU
 *   (prova_prefixo_lote_cpu.cpp) usa um laço de brinquedo com a mesma interface
 * @llmdoc Linhas (servidor → motor) e respostas, `<s>` de 0 a N−1:
 *   - `entrar <s> <total> <maximo>` → `entrou <s>`: abre a vaga livre para um prompt de `<total>` tokens e até
 *     `<maximo>` de saída. Só estado HOST do protocolo; nada toca o dispositivo.
 *   - Com o prefixo por vaga (PlanoTextoLote::prefixo_por_vaga, VAGAS-ADAPTATIVO): `entrar <s> <total> <maximo>
 *     reaproveitar=<G> fnv=<hex>` → `entrou <s>` abre a vaga a partir do prefixo [0, G) que ela guardou, conferido
 *     (posição e hash) contra o laço dela antes de qualquer mudança (divergência = `recusado_seq`); o prompt segue a
 *     partir de G e a primeira linha retoma o prefixo (LacoServeMTP::retomar_prefixo) antes de ser atendida. Sem
 *     `reaproveitar`, a primeira linha aceita descarta o prefixo anterior da vaga (invalidar_prefixo). Em toda
 *     requisição, a linha do prompt que termina na guarda G (último múltiplo de 2048, acima da base) guarda o prefixo
 *     da vaga (guardar_prefixo) depois da resposta, antes da linha seguinte. É a regra da sessão aberta da E17/E3
 *     (JUNCAO-KV-SESSAO), uma por vaga.
 *   - VISAO-PREFILL (PlanoTextoLote::imagem_linhas_max): `imagem <s> <inicio> <t> <h> <w> <hash> ids <id>...` (ou
 *     `... pixels <seção> <deslocamento> <bytes>`, que a torre de visão transforma em vetores, e, sem a torre ligada, é
 *     lida e recusada; ou `... prefixo`, sem dado, para a imagem inteira antes da base G) →
 *     `imagem <s> <linhas>`, entre o `entrar` e a primeira linha do prompt, uma por imagem em ordem de slot: declara a
 *     imagem (grade do LLM, hash do conteúdo) e a fonte dos vetores. A primeira linha do prompt confere, com a
 *     base G, a assinatura multimodal contra a do prefixo guardado, e leva as imagens ao laço
 *     (LacoServeMTP::definir_multimodal) na tarefa da vaga, antes da retomada; com imagens, toda linha do prompt
 *     (inclusive o `passo` da cauda) vai pelo prefill grande. Recusa limpa (antes da primeira linha) devolve a vaga a
 *     livre; `imagem` depois da primeira linha é recusada sem mudar nada; sem imagem_linhas_max a linha é fora do
 *     protocolo, como antes.
 *   - `bloco <s> <posição> <ids...>` → `argmax <s> <id|omitido>`: linha do prompt da vaga, no plano do condutor de texto
 *     (PlanoTextoLote); vai ao laço da vaga como `bloco` parseado (com `omitido` nos blocos intermediários sem cabeça).
 *   - `passo <s> <id> <posição>` → `argmax <s> <id>`: cauda M1 do prompt (ou passo sem MTP depois dele).
 *   - log-probabilidades: com `logprobs=<k>` (1 a 20) no `entrar`, todo `argmax <s> <id>` da vaga termina em
 *     ` logprobs=<id>:<lp>,<id1>:<lp1>,...` (o token devolvido e os k mais prováveis, sem temperatura nem cortes); o
 *     condutor gera por `passo`, porque o `mtp_lote` não devolve logits. Sem o campo, nada muda na vaga nem na resposta.
 *   - `mtp_lote <s> <âncora> <posição> <limite> [...]` → `aceitos_lote <s> <n> <ids...> [...]`: um passo MTP de cada
 *     vaga listada, cada uma com a semântica do `mtp` B1, na ordem do pedido; os lançamentos compatíveis vão juntos.
 *   - `fim <s>` → `fim <s>`: só com o prompt inteiro consumido; fecha a requisição do laço e libera a vaga.
 *   Recusa limpa por vaga: `recusado_seq <s> <motivo>`, sem estado tocado (a vaga livre continua livre; uma recusa na
 *   primeira linha do prompt devolve a vaga a livre, como antes do `entrar`). Linha sem vaga legível ou `mtp_lote`
 *   recusado inteiro: `recusado <motivo>` (nada executado, a troca segue). Erro depois de o estado mudar é fatal.
 *   Antes de toda linha que não é `mtp_lote`, o lote real do decode é concluído (prefill e passos síncronos não
 *   convivem com o lote aberto de outra vaga). Depois da resposta de `bloco` e `passo`, o draft-prefill da vaga roda na
 *   thread dela (LacoServeMTP::depois_da_resposta), antes da linha seguinte: o draft-prefill de uma vaga nunca
 *   atravessa a linha de outra (o banco do prefill é comum, banco_da_ligacao_lote).
 *   VAGA-SOZINHA (PlanoTextoLote::estacionamento_sozinha, DIFF-8K-262K P2, desligado por padrão): quando a vaga é a
 *   única aberta, as últimas linhas `bloco` intermediárias do prompt, tantas quantos os bancos, não rodam o
 *   draft-prefill no `depois` (só a guarda do prefixo, se a linha termina em G); o draft fica pendente e a linha
 *   seguinte da vaga o estaciona no banco comum (LacoServeMTP::estacionar_draft_prefill_pendente, liberado só para
 *   ela), e o `depois` da última linha roda estacionados e pendente num lote, depois do primeiro token. Um `entrar`
 *   aceito de outra vaga, ou o fim do protocolo (concluir_tudo), conclui antes, na thread da dona, o draft adiado
 *   (assentar_adiado): o resíduo pendente na arena comum e o banco nunca chegam a outra vaga.
 *   Com os ganchos NPU do PlanoTextoLote, o prefixo NPU [base, G) de um prompt é uma requisição da sessão E3 única: a
 *   primeira linha do prompt com G acima da base a abre (ou recebe `recusado_seq` se outra vaga tem uma aberta), a
 *   recusa dessa linha a cancela e a resposta da linha que leva os consumidos a G ou além a conclui antes da linha
 *   seguinte; o `fim` de uma vaga dona de requisição NPU aberta é fatal.
 */
template<class Laco>
class ServeLoteJustapostoT {
public:
    /**
     * @param coordenador coordenador com os procuradores e programas já registrados
     * @param lacos um laço por sequência, ligado aos procuradores dela
     * @param plano plano textual da troca
     * @throws std::runtime_error: número de laços diferente de N, laço nulo ou contexto zero
     * @llmdoc Registra no coordenador a conclusão de cada sequência (concluir_lote_decode do laço).
     */
    ServeLoteJustapostoT(CoordenadorLote& coordenador,std::vector<Laco*> lacos,PlanoTextoLote plano)
        :c_(coordenador),lacos_(std::move(lacos)),plano_(std::move(plano)),vagas_(lacos_.size()) {
        if(lacos_.size()!=c_.sequencias()) throw std::runtime_error("batch with a loop count different from the sequences");
        if(!plano_.contexto) throw std::runtime_error("batch text plan without a per-slot context");
        for(uint32_t s=0;s<lacos_.size();++s) {
            if(!lacos_[s]) throw std::runtime_error("null loop in the batch");
            auto* l=lacos_[s];
            c_.registrar_conclusao(s,[l] { l->concluir_lote_decode(); });
        }
    }
    /** @return uint64_t recusas por vaga (`recusado_seq`) publicadas @llmdoc Só leitura. */
    uint64_t recusas_vaga() const noexcept { return recusasVaga_; }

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
     * @return uint64_t linhas recusadas (`recusado` e `recusado_seq`)
     * @throws std::runtime_error: os de atender (menos RecusaProtocolo) ou protocolo fechado
     */
    uint64_t rodar(std::istream& entrada,std::FILE* saida) {
        std::string linha;
        uint64_t recusas=0;
        while(std::getline(entrada,linha)) {
            std::function<void()> depois;
            std::string r;
            const uint64_t antes=recusasVaga_;
            try { r=atender(linha,depois); }
            catch(const RecusaProtocolo& recusa) { responder_recusa(saida,recusa.what());++recusas;continue; }
            recusas+=recusasVaga_-antes;
            if(std::fprintf(saida,"%s\n",r.c_str())<0 || std::fflush(saida)) throw std::runtime_error("batch protocol closed");
            if(depois) depois();
        }
        return recusas;
    }
    /**
     * Conclui o lote de todas as sequências (fim do protocolo, antes do fechamento do host).
     * @return void
     * @throws std::runtime_error: os de concluir_lote_decode e os de assentar_adiado
     * @llmdoc VAGA-SOZINHA: um protocolo que fecha no meio do prompt da vaga sozinha deixaria o draft-prefill adiado
     *   (pendente na arena comum e estacionados nos bancos) sem rodar; antes do lote do decode, o draft adiado é
     *   concluído na thread da dona (assentar_adiado), e o fechamento parte do mesmo estado da produção, em que o
     *   `depois` de cada linha já tinha concluído o draft dela. Desligada, donoAdiado_ nunca tem dono e nada muda.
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
        uint32_t base=0;          ///< prefixo por vaga: tokens reaproveitados do prefixo guardado (0 = recalcula desde 0)
        uint64_t fnv=0;           ///< prefixo por vaga: fnv1a64_ids dos `base` ids, conferido no `entrar`
        bool radixExterno=false;  ///< Frente F: verdadeiro quando a retomada vem da árvore Radix compartilhada
        bool radixFixado=false;   ///< Frente F: o nó (base, fnv) está fixado na árvore por esta vaga, ainda sem restaurar
        std::vector<int32_t> ids; ///< prefixo por vaga: ids do prompt desde a posição 0, para a guarda em G
        RequisicaoMultimodal multimodal;  ///< VISAO-PREFILL: imagens das linhas `imagem` (vazia = texto puro)
        FonteVetoresImagem fonte;         ///< VISAO-PREFILL: fonte dos vetores, uma linha por token de imagem
    };
    CoordenadorLote& c_;
    std::vector<Laco*> lacos_;
    PlanoTextoLote plano_;
    std::vector<Vaga> vagas_;
    uint64_t recusasVaga_=0;
    static constexpr uint32_t SEM_DONO=UINT32_MAX;  ///< nenhuma vaga com draft-prefill adiado
    uint32_t donoAdiado_=SEM_DONO;  ///< VAGA-SOZINHA: vaga com draft-prefill adiado entre linhas (pendente ou estacionado)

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
     * @throws std::runtime_error os de LacoServeMTP::depois_da_resposta (fatal)
     * @llmdoc Sem dono, ou com a própria vaga como dona, não faz nada. Senão roda depois_da_resposta da dona
     *   (estacionados e pendente num lote, na ordem causal, como no `depois` da última linha), que libera a arena
     *   comum e o banco antes de qualquer linha da vaga nova. A dona segue o prompt dali em diante sem adiar, porque já
     *   não está sozinha.
     */
    void assentar_adiado(uint32_t vaga) {
        if(donoAdiado_==SEM_DONO || donoAdiado_==vaga) return;
        const uint32_t dona=donoAdiado_;
        auto* laco=lacos_[dona];
        donoAdiado_=SEM_DONO;
        c_.rodar({{dona,[this,laco,dona] {
            laco->depois_da_resposta();
            if(plano_.radix_finalizar_draft) plano_.radix_finalizar_draft(dona);
            return std::string();
        }}});
    }
    /**
     * VAGA-SOZINHA: conta as linhas `bloco` que ainda faltam no prompt da vaga, pelo plano de validar_linha_prompt.
     * @param v vaga, com consumidos já avançado pela linha atendida
     * @return uint32_t linhas `bloco` que faltam até o fim do prompt; 0 se o prompt acabou ou se o resto inclui `passo`
     * @throws Nenhuma (o prefixo_grande só é chamado quando existe, como em validar_linha_prompt)
     * @llmdoc Mesma conta de validar_linha_prompt: na rota grande, linhas de min(capacidade, fim − consumidos) até o
     *   prefixo (fim = G com o prefixo por vaga e antes dela; senão o prefixo); na rota de 2048, linhas de 2048. Quando
     *   o prefixo não é o prompt inteiro (cauda menor que 16 na rota grande, ou total fora de múltiplo de 2048 na rota
     *   de 2048), o resto vai em `passo` ou numa cauda que o plano do servidor não fixa: a linha `passo` conclui
     *   estacionados e pendente antes do alvo dela (LacoServeMTP::atender), então adiar não tiraria draft nenhum do
     *   TTFT e a conta devolve 0 (a vaga segue o caminho da produção).
     */
    uint32_t linhas_bloco_restantes(const Vaga& v) const {
        uint32_t prefixo=v.total/2048*2048;
        const uint32_t guarda=prefixo;
        const bool grande=plano_.capacidade_bloco>2048 && plano_.prefixo_grande && plano_.prefixo_grande(v.total)>2048;
        if(grande) prefixo=plano_.prefixo_grande(v.total);
        if(prefixo!=v.total) return 0;
        uint32_t linhas=0;
        for(uint32_t c=v.consumidos;c<prefixo;++linhas) {
            const uint32_t fim=plano_.prefixo_por_vaga && c<guarda ? guarda : prefixo;
            c+=grande ? std::min(plano_.capacidade_bloco,fim-c) : 2048u;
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
        ++recusasVaga_;
        return "recusado_seq "+std::to_string(vaga)+" "+texto;
    }
    /**
     * Frente F: solta a fixação do nó Radix que a vaga segura desde o `entrar`, se ainda segura.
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
     * Cancela eventual reserva de admissão/fixação local no pool KV compartilhado para a vaga.
     * @param vaga índice da vaga
     * @return void
     */
    void soltar_reserva_pool(uint32_t vaga) {
        if(plano_.cancelar_reserva_pool_kv) plano_.cancelar_reserva_pool_kv(vaga);
    }
    /**
     * `entrar <s> <total> <maximo> [reaproveitar=<G> fnv=<hex>]`: abre a vaga, sem tocar o dispositivo.
     * @param vaga vaga
     * @param argumentos `<total> <maximo>`, com o prefixo por vaga seguidos de `reaproveitar=<G> fnv=<hex>`
     * @return std::string `entrou <s>` ou `recusado_seq <s> <motivo>`
     * @throws std::runtime_error: os do gancho admitir que não são RecusaProtocolo e os de assentar_adiado (fatal)
     * @llmdoc Recusa limpa: argumentos malformados, vaga ocupada, total ou máximo menor que 1, total mais máximo acima
     *   do contexto da vaga, laço com requisição aberta ou recusa do gancho admitir do HOST. Com `reaproveitar`, também:
     *   prefixo por vaga desligado, G fora de 1 a total − 1, G diferente da posição guardada pelo laço da vaga ou fnv
     *   diferente do dela (só leitura do estado HOST do laço; nenhuma tarefa roda com a vaga livre). Sem
     *   `reaproveitar`, a linha é lida exatamente como antes do prefixo por vaga. Aceito o `entrar`, e só então, o
     *   draft-prefill adiado de outra vaga sozinha (VAGA-SOZINHA) é concluído na thread dela (assentar_adiado); a
     *   recusa não toca nada. Frente F: o `reaproveitar` que não bate com o prefixo local é aceito se a árvore Radix
     *   tem o nó, que fica fixado (radix_fixar) até a primeira linha da vaga restaurá-lo, para nenhuma guarda de outra
     *   vaga despejá-lo antes; a recusa do gancho admitir solta a fixação.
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
        if constexpr(std::is_same_v<Laco,LacoServeMTP>) {
            if(cfg_am.logprobs && !lacos_[vaga]->aceita_logprobs())
                return recusar_vaga(vaga,"logprobs unavailable in this exchange (no large prefill)");
        }
        if(!extras_reap.empty()) {
            if(!plano_.prefixo_por_vaga)
                return recusar_vaga(vaga,"prefix reuse unavailable in this exchange (no lote_prefixo_reaproveitado=vaga)");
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
                if(plano_.radix_fixar && plano_.radix_fixar(int32_t(base),fnv)) {
                    radixExterno=true;
                } else if(base!=uint64_t(laco->posicao_prefixo_guardado())) {
                    return recusar_vaga(vaga,"reaproveitar="+std::to_string(base)+" outside the saved prefix ("+
                                        std::to_string(laco->posicao_prefixo_guardado())+")");
                } else {
                    return recusar_vaga(vaga,"prefix ids fnv differs from the saved prefix");
                }
            }
        }
        if(plano_.verificar_pool_kv) {
            try { plano_.verificar_pool_kv(vaga,uint32_t(total),uint32_t(maximo),uint32_t(base),radixExterno); }
            catch(const RecusaProtocolo& recusa) {
                if(radixExterno) plano_.radix_soltar(int32_t(base),fnv);
                return recusar_vaga(vaga,recusa.what());
            }
        }
        if(plano_.admitir) {
            try { plano_.admitir(vaga,uint32_t(total),uint32_t(maximo)); }
            catch(const RecusaProtocolo& recusa) {
                soltar_reserva_pool(vaga);
                if(radixExterno) plano_.radix_soltar(int32_t(base),fnv);
                return recusar_vaga(vaga,recusa.what());
            }
        }
        assentar_adiado(vaga);
        Vaga nova;
        nova.aberta=true;nova.total=uint32_t(total);nova.maximo=uint32_t(maximo);
        nova.consumidos=nova.base=uint32_t(base);nova.fnv=fnv;nova.radixExterno=nova.radixFixado=radixExterno;
        vagas_[vaga]=std::move(nova);
        if constexpr(std::is_same_v<Laco,LacoServeMTP>) {
            lacos_[vaga]->definir_limites_requisicao(uint32_t(total),uint32_t(maximo));
            lacos_[vaga]->definir_amostragem(cfg_am);
        }
        return "entrou "+std::to_string(vaga);
    }
    /**
     * VISAO-PREFILL: `imagem <s> <inicio> <t> <h> <w> <hash> ids <id>...`: declara uma imagem do prompt da vaga.
     * @param vaga vaga
     * @param argumentos slot inicial, grade do LLM (t, h, w), hash hexadecimal do conteúdo (1 a 16 dígitos) e a fonte:
     *   `ids` e t·h·w IDs, um por linha de vetor; `pixels <seção> <deslocamento> <bytes>` (atender_imagem_pixels); ou
     *   `prefixo`, sem dado, para a imagem que termina inteira antes da base G do `entrar` (o turno seguinte de uma
     *   conversa: o KV dela já está no prefixo reaproveitado, a torre não roda e a assinatura dela é conferida contra
     *   a do prefixo guardado na primeira linha). As imagens `prefixo` vêm antes de qualquer imagem com vetores e não
     *   se misturam com a fonte `ids`
     * @return std::string `imagem <s> <linhas>` (linhas de vetor declaradas até aqui) ou `recusado_seq <s> <motivo>`
     * @throws RecusaProtocolo: linha `imagem` depois da primeira linha do prompt (nada muda; a requisição segue)
     * @llmdoc Só estado HOST do protocolo; nada toca o dispositivo (o laço publica na primeira linha do prompt). Só
     *   chega aqui numa troca com imagem_linhas_max (sem ela, o atender recusa a linha como antes, fora do protocolo).
     *   Aceita só entre o `entrar` e a primeira linha do prompt, em ordem de slot. A fonte `ids` é a de prova: o vetor
     *   da linha k é a linha da tabela de embedding do k-ésimo ID, com a desquantização do lookup (a torre de visão
     *   entra como outra fonte); o hash da imagem na assinatura e no hash do prefixo é hash_fonte_ids(hash, IDs), para
     *   fontes diferentes nunca compartilharem KV. Vaga livre: recusa sem mudar nada. Vaga aberta antes da primeira linha (nada consumido
     *   além da base e laço fechado): a recusa devolve a vaga a livre, como a recusa da primeira linha do prompt (e
     *   solta a fixação Radix do `entrar`), para o servidor recomeçar a requisição. Depois da primeira linha o laço já
     *   está aberto: a linha é recusada sem tocar a vaga nem o laço.
     */
    std::string atender_imagem(uint32_t vaga,const std::string& argumentos) {
        Vaga& v=vagas_[vaga];
        if(!v.aberta) return recusar_vaga(vaga,"image without entering the slot");
        if(v.consumidos!=v.base || lacos_[vaga]->requisicao_aberta())
            throw RecusaProtocolo("image after the first prompt line");
        /**
         * Recusa a linha e devolve a vaga a livre (só antes da primeira linha do prompt, com o laço fechado).
         * @param motivo motivo da recusa
         * @return std::string `recusado_seq <s> <motivo>`
         * @llmdoc Só estado HOST; solta a fixação Radix antes de esquecer a vaga.
         */
        const auto recusar=[&](const std::string& motivo) {
            soltar_reserva_pool(vaga);
            soltar_radix(v);
            v=Vaga{};
            return recusar_vaga(vaga,motivo);
        };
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
            if(!v.fonte.ids.empty() || !v.fonte.pixels.empty())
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
        if(fonte!="ids") return recusar("unknown image vector source: "+fonte);
        std::vector<int64_t> ids;
        for(long long id;e>>id;) {
            if(id<0 || id>=dimensoes_modelo::VOCABULARIO) return recusar("image vector ID outside the vocabulary");
            ids.push_back(id);
        }
        if(!e.eof()) return recusar("image with an unreadable ID in the ids source");
        if(!v.fonte.pixels.empty()) return recusar("ids and pixels sources mixed in the same request");
        if(v.fonte.linhas_prefixo) return recusar("ids and prefixo sources mixed in the same request");
        ImagemRequisicao imagem;
        imagem.inicio=uint32_t(inicio);imagem.t=uint32_t(t);imagem.h=uint32_t(h);imagem.w=uint32_t(w);
        imagem.hash=hash_fonte_ids(std::stoull(hash,nullptr,16),ids);  // os IDs da fonte entram na assinatura
        if(!v.multimodal.total()) v.multimodal=RequisicaoMultimodal(v.total);
        try { v.multimodal.acrescentar_imagem(imagem); }
        catch(const std::exception& erro) { return recusar(erro.what()); }
        if(ids.size()!=imagem.tokens())
            return recusar("image with "+std::to_string(ids.size())+" IDs for "+std::to_string(imagem.tokens())+
                           " tokens");
        if(v.multimodal.linhas_vetores()>plano_.imagem_linhas_max)
            return recusar("image tokens above imagem_linhas_max ("+std::to_string(plano_.imagem_linhas_max)+")");
        v.fonte.ids.insert(v.fonte.ids.end(),ids.begin(),ids.end());
        return "imagem "+std::to_string(vaga)+" "+std::to_string(v.multimodal.linhas_vetores());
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
     * @return std::string `imagem <s> <linhas>` com a torre ligada; senão a recusa da vaga
     * @throws Não lança: toda falha vira recusa limpa
     * @llmdoc Antes de tudo confere o teto de patches por imagem da torre (4·h·w até PATCHES_MAXIMOS_IMAGEM, o
     *   max_pixels do processador) e depois a forma, a grade (acrescentar_imagem), os bytes (4·h·w·1536 valores BF16),
     *   o máximo de linhas e se a grade da requisição cabe na memória reservada da torre (gancho torre_visao); copia os
     *   pixels da seção pelo gancho ler_pixels antes de responder, como o contrato pede, confere o CRC-32 dos bytes
     *   lidos contra os 32 bits baixos do hash declarado (crc32_bytes) e registra no stderr `imagem_pixels vaga=<s>
     *   inicio=<i> h=<h> w=<w> secao=<nome> deslocamento=<d> bytes=<n> crc32=<CRC-32 dos bytes>`. Com o CRC igual, o
     *   hash que entra na assinatura e no fnv1a64_prefixo é função dos bytes lidos (como hash_fonte_ids na fonte
     *   `ids`), e o fnv do `entrar`, que o servidor calcula com o mesmo hash, continua casando. Com a torre ligada,
     *   guarda os pixels e a grade em patches (1, 2h, 2w) na fonte da vaga; a torre os transforma em vetores na
     *   publicação. Sem ela, a requisição é recusada (`recusado_seq`, vaga livre), nunca servida sem a imagem.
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
        if(!v.fonte.ids.empty()) return recusar("ids and pixels sources mixed in the same request");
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
        if(plano_.torre_visao) {
            const std::string motivo=plano_.torre_visao(grades);
            if(!motivo.empty()) return recusar(motivo);
        }
        if(!plano_.ler_pixels) return recusar("pixels source unavailable in this exchange");
        std::vector<uint16_t> pixels;
        try { pixels=plano_.ler_pixels(secao,uint64_t(deslocamento),uint64_t(bytes)); }
        catch(const std::exception& erro) { return recusar(erro.what()); }
        if(pixels.size()*2!=uint64_t(bytes)) return recusar("pixel section returned another size");
        const uint32_t crc=crc32_bytes(reinterpret_cast<const uint8_t*>(pixels.data()),size_t(bytes));
        std::fprintf(stderr,"image_pixels slot=%u start=%u h=%u w=%u section=%s offset=%lld bytes=%lld crc32=%08x\n",
                     vaga,inicio,h,w,secao.c_str(),deslocamento,bytes,crc);
        std::fflush(stderr);
        if(uint32_t(hash)!=crc) return recusar("image hash does not match the CRC-32 of the pixels read");
        if(!plano_.torre_visao) return recusar("vision tower missing in this exchange (pixels read, image not served)");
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
     *   declarasse imagens diferentes das que entraram no hash. Nenhuma linha do prompt é recusada pela rota: com
     *   imagens, todo `bloco` e todo `passo` vão pelo prefill grande (LacoServeMTP::passo_pelo_prefill_grande). A
     *   fiação (só a primeira linha, a origem da assinatura guardada) é conferir_retomada_multimodal, provada na CPU.
     */
    std::string conferir_multimodal_primeira_linha(uint32_t vaga,bool primeiraLinha) const {
        if constexpr(std::is_same_v<Laco,LacoServeMTP>) {
            const Vaga& v=vagas_[vaga];
            return conferir_retomada_multimodal(primeiraLinha,v.multimodal,v.base,v.radixExterno,plano_.radix_assinatura,
                                                v.fnv,lacos_[vaga]->metadados_prefixo_guardado().assinatura);
        } else {
            (void)vaga;(void)primeiraLinha;
        }
        return {};
    }
    /**
     * Valida uma linha do prompt da vaga no plano do condutor de texto, sem executar.
     * @param v vaga
     * @param comando `bloco` ou `passo`
     * @param argumentos argumentos da linha (sem a vaga)
     * @param tokens recebe os ids de uma linha `bloco` (vazio em `passo`), na ordem
     * @return uint32_t tokens do prompt que a linha consome
     * @throws std::runtime_error: linha fora do plano (recusável só na primeira linha do prompt)
     * @llmdoc Mesmas regras de mk395_host.cpp::rodar_serve_texto para uma requisição: prefixo em linhas `bloco` na
     *   posição consumida (2048 tokens, ou min(capacidade, o que falta) com o M8B), cauda de 16 ou mais num `bloco` só
     *   com o executor grande, cauda menor em `passo` na posição consumida; depois do prompt só `passo` (sem avanço) e
     *   `mtp_lote`. A continuação textual por `bloco` depois do prompt (prefill_continuacao=GPU) fica fora do lote. Com
     *   o prefixo por vaga, a linha M8B que cruzaria a guarda (último múltiplo de 2048 do prompt) termina nela, como
     *   no rodar_serve_texto com o reaproveitamento ligado; a posição da primeira linha é a base da vaga.
     */
    uint32_t validar_linha_prompt(const Vaga& v,const std::string& comando,const std::string& argumentos,
                                  std::vector<int32_t>& tokens) const {
        tokens.clear();
        uint32_t prefixo=v.total/2048*2048;
        const uint32_t guarda=prefixo;
        uint32_t fimLinha=prefixo;
        uint32_t linhaPrefixo=2048;
        if(plano_.capacidade_bloco>2048 && plano_.prefixo_grande && plano_.prefixo_grande(v.total)>2048) {
            prefixo=plano_.prefixo_grande(v.total);
            fimLinha=plano_.prefixo_por_vaga && v.consumidos<guarda ? guarda : prefixo;
            linhaPrefixo=std::min(plano_.capacidade_bloco,fimLinha-std::min(v.consumidos,fimLinha));
        }
        if(comando=="passo") {
            const auto p=ler_pedido("passo "+argumentos);
            if(v.consumidos>=v.total) return 0;
            if(v.consumidos<prefixo) throw std::runtime_error("text prefix requires bloco");
            if(p.posicao!=int32_t(v.consumidos)) throw std::runtime_error("text tail out of order");
            return 1;
        }
        if(v.consumidos>=v.total) throw std::runtime_error("text generation requires passo or mtp_lote, without a new prompt");
        const bool prefixoLinha=v.consumidos<prefixo;
        if(!prefixoLinha && (!plano_.capacidade_bloco || v.consumidos!=prefixo))
            throw std::runtime_error("block tail requires an external executor and a complete prefix");
        const uint32_t esperados=prefixoLinha ? linhaPrefixo : v.total-prefixo;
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
        tokens.reserve(esperados);
        uint32_t lidos=0;
        for(;;) {
            pular_espacos();
            if(p>=fim) break;
            int64_t token=-1;
            if(!ler_i64(token) || token<0 || token>INT32_MAX || ++lidos>esperados)
                throw std::runtime_error("invalid text block");
            tokens.push_back(int32_t(token));
        }
        const uint32_t sobraLinha=fimLinha-std::min(v.consumidos+lidos,fimLinha);
        const bool subblocoAdaptativo=prefixoLinha && plano_.capacidade_bloco>2048 &&
            lidos>=2048u && lidos<esperados && (lidos%2048u)==0u &&
            (!plano_.prefixo_por_vaga || v.consumidos>=guarda || v.consumidos+lidos<=guarda) &&
            (sobraLinha==0u || sobraLinha>=16u);
        if(lidos!=esperados && !subblocoAdaptativo)
            throw std::runtime_error("text bloco does not contain the "+std::to_string(esperados)+" tokens of the plan");
        return lidos;
    }
    /**
     * `bloco <s> ...` e `passo <s> ...`: linha do prompt (ou passo sem MTP) da vaga, com as outras paradas.
     * @param vaga vaga
     * @param comando `bloco` ou `passo`
     * @param argumentos argumentos sem a vaga
     * @param depois recebe o draft-prefill da vaga, a rodar depois da resposta
     * @return std::string `argmax <s> <id>` (`argmax <s> omitido` em bloco intermediário sem cabeça) ou `recusado_seq <s> <motivo>`
     * @throws std::runtime_error: erro fora da primeira linha do prompt ou falha do dispositivo (fatal)
     * @llmdoc Na tarefa da vaga, o laço conclui primeiro o lote do decode da própria vaga
     *   (LacoServeMTP::concluir_lote_decode, idempotente: sem lote aberto não faz nada), como em atender_fim. Uma
     *   linha `passo` ou `bloco` depois de um `mtp_lote` da mesma vaga acha esse lote aberto e não fechado: a
     *   conclusão cede em CONCLUSAO e o resolver() injeta a conclusão registrada das outras vagas com lote aberto antes
     *   de concluir o lote real. Só então exige o lote real fechado: exigir antes deixaria o fio da vaga em
     *   EXIGE_FECHADO com o lote dela aberto, estado que o resolver() recusa ("sequência com lote aberto parada fora
     *   da conclusão"). Depois o laço atende a linha (cuja conclusão do lote do decode, LacoServeMTP::atender, não acha
     *   mais nada aberto). A recusa limpa não muda: o laço só recusa com a requisição fechada, quando o `fim` anterior
     *   já concluiu o lote do decode e o re-draft adiado, e a conclusão antecipada não faz nada.
     *   Prefixo por vaga (a ordem do rodar_serve_texto da E17/E3 com a sessão aberta): na primeira linha de uma
     *   requisição com base G, feitas as validações, a tarefa retoma o prefixo guardado (retomar_prefixo, que abre a
     *   requisição em G) antes de atender a linha, e uma recusa do laço depois disso é fatal; com base 0, a tarefa
     *   descarta o prefixo anterior (invalidar_prefixo) só depois de o laço aceitar a linha, e a recusa o deixa
     *   intacto. A linha `bloco` que termina na guarda G (acima da base) guarda o prefixo [0, G) na tarefa do
     *   `depois`, logo depois do draft-prefill da linha, com o lote real fechado e antes da linha seguinte.
     *   VAGA-SOZINHA (PlanoTextoLote::estacionamento_sozinha): a tarefa da linha libera o estacionamento do laço só se
     *   a vaga é a única aberta (liberar_estacionamento, antes do atender, que estaciona o draft pendente da linha
     *   anterior). Nessa vaga, a linha `bloco` que não termina o prompt e cujas linhas `bloco` restantes cabem nos
     *   bancos (linhas_bloco_restantes ≤ estacionamento_sozinha) deixa o draft pendente e o `depois` só guarda o
     *   prefixo, se a linha termina em G (guardar_prefixo com o draft pendente lê o hidden G − 1 do resíduo cedido);
     *   a vaga vira a dona do draft adiado. As linhas anteriores, e todas quando o prompt termina em `passo`, seguem o
     *   `depois` de sempre. A última linha volta ao `depois` de sempre: depois_da_resposta roda
     *   estacionados e pendente num lote, depois de o primeiro token sair. Desligada, nada disso é chamado.
     *   NPU (ganchos do PlanoTextoLote): na primeira linha validada de um prompt com G acima da base, recusa limpa se
     *   outra vaga é dona da requisição NPU aberta; senão abre a requisição (total e base) antes da tarefa da vaga. A
     *   recusa do laço nessa linha cancela a abertura antes do `recusado_seq`. Depois da resposta, com os consumidos
     *   em G ou além, o `depois` conclui a requisição NPU antes do draft-prefill da linha. Prompt com G até a base
     *   (menos de 2048 tokens, ou base igual a G) não abre nada: só cauda, só GPU. Com a VAGA-SOZINHA adiando o
     *   draft da linha, o `depois` ainda conclui a requisição NPU (antes da guarda do prefixo, se houver).
     *   Frente F: na retomada pela árvore Radix, a fixação do nó feita no `entrar` é solta logo depois do
     *   radix_restaurar, na tarefa da vaga; as recusas da primeira linha que zeram a vaga também a soltam (soltar_radix).
     */
    std::string atender_prompt(uint32_t vaga,const std::string& comando,const std::string& argumentos,
                               std::function<void()>& depois) {
        Vaga& v=vagas_[vaga];
        if(!v.aberta) return recusar_vaga(vaga,comando+" without entering the slot");
        const bool recusavel=v.consumidos==v.base && !lacos_[vaga]->requisicao_aberta();
        uint32_t avancar=0;
        std::vector<int32_t> tokens;
        try { avancar=validar_linha_prompt(v,comando,argumentos,tokens); }
        catch(const std::exception& erro) {
            if(!recusavel) throw;
            soltar_reserva_pool(vaga);
            soltar_radix(v);
            v=Vaga{};
            return recusar_vaga(vaga,erro.what());
        }
        {
            const std::string motivo=conferir_multimodal_primeira_linha(vaga,recusavel);
            if(!motivo.empty()) {
                soltar_reserva_pool(vaga);
                soltar_radix(v);
                v=Vaga{};
                return recusar_vaga(vaga,motivo);
            }
        }
        // VISAO-PREFILL: a primeira linha leva as imagens declaradas ao laço (publicação na tarefa da vaga).
        RequisicaoMultimodal multimodalLinha=recusavel ? std::move(v.multimodal) : RequisicaoMultimodal{};
        const FonteVetoresImagem fonteLinha=recusavel ? std::move(v.fonte) : FonteVetoresImagem{};
        const uint32_t guarda=v.total/2048*2048;
        const bool abrirNPU=plano_.abrir_NPU && recusavel && guarda>v.base;  ///< prefixo NPU [base, G) deste prompt
        if(abrirNPU) {
            const std::optional<uint32_t> dono=plano_.dono_NPU();
            if(dono && *dono!=vaga) {
                soltar_reserva_pool(vaga);
                soltar_radix(v);
                v=Vaga{};
                return recusar_vaga(vaga,"NPU prefix of slot "+std::to_string(*dono)+" in progress");
            }
            plano_.abrir_NPU(vaga,v.total,v.base);
        }
        auto* laco=lacos_[vaga];
        const bool blocoDireto=comando=="bloco";
        const bool pularCabecaBloco=blocoDireto && (v.consumidos+avancar<v.total);
        const int64_t posBloco=int64_t(v.consumidos);
        const std::string linhaB1=blocoDireto ? std::string() : (comando+" "+argumentos);
        const auto chamarLaco=[&](Laco* lp)->std::string {
            if constexpr(std::is_same_v<Laco,LacoServeMTP>) {
                if(blocoDireto) return lp->atender_bloco_parseado(posBloco,tokens,pularCabecaBloco);
            }
            return lp->atender(linhaB1.empty() ? (comando+" "+argumentos) : linhaB1);
        };
        const bool retomar=recusavel && v.base;                                 ///< abre a requisição no prefixo guardado
        const bool retomarRadix=retomar && v.radixExterno;                      ///< Frente F: retomada pela árvore Radix
        const bool descartar=recusavel && !v.base && plano_.prefixo_por_vaga;  ///< base 0: o prefixo anterior cai na aceitação
        const int32_t base=int32_t(v.base);
        const uint64_t fnv=v.fnv;
        const bool sozinhaLigada=plano_.estacionamento_sozinha!=0;  ///< VAGA-SOZINHA ligada nesta troca
        const bool estacionar=sozinhaLigada && sozinha(vaga);       ///< a vaga pode estacionar e adiar o draft-prefill
        std::vector<int32_t> idsRetomados;
        std::string r;
        try {
            r=c_.rodar({{vaga,[this,vaga,laco,&chamarLaco,retomar,retomarRadix,descartar,base,fnv,sozinhaLigada,estacionar,
                               &idsRetomados,recusavel,&multimodalLinha,&fonteLinha] {
                laco->concluir_lote_decode();
                c_.exigir_lote_fechado();
                if(sozinhaLigada) laco->liberar_estacionamento(estacionar);
                if constexpr(std::is_same_v<Laco,LacoServeMTP>) {
                    if(recusavel) laco->definir_multimodal(std::move(multimodalLinha),fonteLinha);
                }
                if(retomar) {
                    if(retomarRadix) {
                        idsRetomados=plano_.radix_restaurar(vaga,base,fnv);
                        soltar_radix(vagas_[vaga]);
                    } else {
                        laco->retomar_prefixo(base,fnv);
                        idsRetomados=laco->ids_prefixo_guardado();
                    }
                    try { return chamarLaco(laco); }
                    catch(const RecusaProtocolo& recusa) {
                        throw std::runtime_error(std::string("loop refusal after resuming the saved prefix: ")+
                                                 recusa.what());
                    }
                }
                std::string resposta=chamarLaco(laco);
                if(descartar) laco->invalidar_prefixo();
                return resposta;
            }}})[0];
        } catch(const RecusaProtocolo& recusa) {
            // O laço só recusa com a requisição fechada, antes de qualquer mudança de estado (validar_recusavel).
            if constexpr(std::is_same_v<Laco,LacoServeMTP>) laco->limpar_multimodal();
            if(abrirNPU) plano_.cancelar_NPU(vaga);
            soltar_reserva_pool(vaga);
            soltar_radix(v);
            v=Vaga{};
            return recusar_vaga(vaga,recusa.what());
        }
        if(r.rfind("argmax ",0)!=0) throw std::runtime_error("prompt response outside the batch protocol: "+r);
        v.consumidos+=avancar;
        const bool concluirNPU=plano_.dono_NPU && plano_.dono_NPU()==std::optional<uint32_t>(vaga) && v.consumidos>=guarda;
        bool guardar=false;
        uint32_t posGuarda=guarda;
        std::vector<int32_t> idsGuarda;
        if(plano_.prefixo_por_vaga) {
            if(retomar) v.ids=std::move(idsRetomados);
            v.ids.insert(v.ids.end(),tokens.begin(),tokens.end());
            // Limita os snapshots intermediários a <= 4 por requisição (passo = ceil((G - base)/2048/4) * 2048),
            // preservando 2048/4096/6144/8192 em prompts <= 8k sem inundar os 6 slots LRU do pool Radix em 131k+.
            auto deveGuardarFronteira=[](uint32_t pos,uint32_t basePos,uint32_t guardaPos) noexcept -> bool {
                if(pos<=basePos || pos>guardaPos || (pos%2048u)!=0u) return false;
                if(pos==guardaPos) return true;
                const uint32_t blocos2k=(guardaPos-basePos)/2048u;
                const uint32_t passoBlocos=std::max<uint32_t>(1u,(blocos2k+3u)/4u);
                const uint32_t passoTokens=passoBlocos*2048u;
                return ((pos-basePos)%passoTokens)==0u;
            };
            guardar=!tokens.empty() && deveGuardarFronteira(v.consumidos,v.base,guarda);
            if(guardar) {
                posGuarda=v.consumidos;
                if(v.ids.size()<posGuarda) throw std::runtime_error("slot ids shorter than the prefix guard");
                idsGuarda.assign(v.ids.begin(),v.ids.begin()+posGuarda);
            }
        }
        // VAGA-SOZINHA: na linha `bloco` que não termina o prompt da vaga sozinha, e só quando as linhas `bloco` que ainda
        // faltam cabem nos bancos (cada uma estaciona o draft da anterior), o draft-prefill fica pendente; o `depois` só
        // guarda o prefixo, se a linha termina em G, lendo o hidden G − 1 do resíduo ainda cedido (o caminho das linhas
        // intermediárias da E3). Assim só as últimas linhas adiam, todo draft adiado roda depois do primeiro token e
        // nenhuma linha une drafts antes do alvo por falta de banco; as anteriores seguem o `depois` da produção.
        const uint32_t restantes=estacionar && !tokens.empty() && v.consumidos<v.total ? linhas_bloco_restantes(v) : 0u;
        const bool adiar=restantes && restantes<=plano_.estacionamento_sozinha;
        if(adiar) {
            donoAdiado_=vaga;
            // Com o draft adiado, a requisição NPU que chegou a G conclui do mesmo jeito antes da linha seguinte.
            if(guardar || concluirNPU) depois=[this,laco,vaga,guardar,posGuarda,idsGuarda,concluirNPU] {
                if(concluirNPU) plano_.concluir_NPU(vaga);
                if(guardar) c_.rodar({{vaga,[this,laco,vaga,posGuarda,&idsGuarda] {
                    c_.exigir_lote_fechado();
                    laco->guardar_prefixo(int32_t(posGuarda),idsGuarda);
                    if(plano_.radix_guardar) plano_.radix_guardar(vaga,false);
                    return std::string();
                }}});
            };
            return "argmax "+std::to_string(vaga)+r.substr(6);
        }
        if(donoAdiado_==vaga) donoAdiado_=SEM_DONO;  // o depois_da_resposta abaixo conclui estacionados e pendente
        depois=[this,laco,vaga,guardar,posGuarda,idsGuarda,concluirNPU] {
            if(concluirNPU) plano_.concluir_NPU(vaga);
            c_.rodar({{vaga,[this,laco,vaga,guardar,posGuarda,&idsGuarda] {
                laco->depois_da_resposta();
                if(plano_.radix_finalizar_draft) plano_.radix_finalizar_draft(vaga);
                if(guardar) {
                    c_.exigir_lote_fechado();
                    laco->guardar_prefixo(int32_t(posGuarda),idsGuarda);
                    if(plano_.radix_guardar) plano_.radix_guardar(vaga,true);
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
     * @llmdoc Recusa limpa com argumentos a mais, vaga livre ou prompt incompleto (o fim antecipado fica para a v2,
     *   ver RESPOSTA-D15.md). Na tarefa da vaga, o laço conclui primeiro o lote do decode da própria vaga
     *   (LacoServeMTP::concluir_lote_decode, idempotente: sem lote aberto não faz nada). Com o lote da vaga aberto e
     *   não fechado depois do último `mtp_lote`, essa conclusão cede em CONCLUSAO e o resolver() injeta a conclusão
     *   registrada das outras vagas com lote aberto antes de concluir o lote real. Só então exige o lote real fechado:
     *   exigir antes deixaria o fio da vaga em EXIGE_FECHADO com o lote dela aberto, estado que o resolver() recusa
     *   ("sequência com lote aberto parada fora da conclusão"). Depois, a mesma ordem do condutor de texto: confere o
     *   fim do lote do prefill grande da vaga e então o laço atende `fim` (cuja conclusão do lote do decode não acha
     *   mais nada aberto). Com os ganchos NPU, a vaga não pode ser dona da requisição NPU aberta: ela fecha no fim do
     *   prefixo, antes do decode, e a violação é fatal (std::logic_error).
     */
    std::string atender_fim(uint32_t vaga,const std::string& argumentos) {
        Vaga& v=vagas_[vaga];
        if(!argumentos.empty()) return recusar_vaga(vaga,"fim requires only the slot");
        if(!v.aberta) return recusar_vaga(vaga,"fim on a free slot");
        if(v.consumidos!=v.total) return recusar_vaga(vaga,"fim before consuming the prompt");
        if(plano_.dono_NPU && plano_.dono_NPU()==std::optional<uint32_t>(vaga))
            throw std::logic_error("fim of slot "+std::to_string(vaga)+" with its NPU request open");
        auto* laco=lacos_[vaga];
        const auto conferir=plano_.conferir_fim;
        const std::string r=c_.rodar({{vaga,[this,laco,vaga,conferir] {
            laco->concluir_lote_decode();
            c_.exigir_lote_fechado();
            if(conferir) conferir(vaga);
            return laco->atender("fim");
        }}})[0];
        if(r!="fim") throw std::runtime_error("fim response outside the batch protocol: "+r);
        soltar_reserva_pool(vaga);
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
            const std::string pedido="mtp "+std::to_string(t)+" "+std::to_string(p)+" "+std::to_string(l);
            tarefas.push_back({uint32_t(s),[laco,pedido] { return laco->atender(pedido); }});
            ordem.push_back(uint32_t(s));
        }
        if(!e.eof() || tarefas.empty()) throw RecusaProtocolo("mtp_lote outside the protocol");
        if constexpr(std::is_same_v<Laco,LacoServeMTP>) {
            const bool solo=(tarefas.size()==1u);
            for(const auto vIdx:ordem) lacos_[vIdx]->definir_passo_solo(solo);
        }
        const auto respostas=c_.rodar(tarefas);
        std::string r="aceitos_lote";
        for(size_t i=0;i<respostas.size();++i) {
            if(respostas[i].rfind("aceitos ",0)!=0) throw std::runtime_error("MTP response outside the batch protocol");
            r+=" "+std::to_string(ordem[i])+respostas[i].substr(7);
        }
        return r;
    }
};

/** @llmdoc O protocolo do lote da DLL: um LacoServeMTP de produção por vaga (servir_lote_justaposto.h). */
using ServeLoteJustaposto=ServeLoteJustapostoT<LacoServeMTP>;

}  // namespace megakernel::host_win
